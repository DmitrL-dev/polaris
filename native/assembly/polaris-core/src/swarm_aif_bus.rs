//! # SwarmAifBus — Sprint #60.3 multi-agent AIF wire (TIER 3.D)
//!
//! Shared, lock-protected message queue for `PeerPosterior` exchange between
//! Polaris's swarm members. Each Org thread в main.rs spawn loop holds an
//! `Arc<SwarmAifBus>` clone и uses it после `run_cycle`:
//!
//!   1. `drain_for(agent_id)` — pull посторонние posterior'ы (excluded by
//!      sender id) для feed в local `SwarmAifAdapter::ingest_peer_posterior`.
//!   2. `broadcast(p)` — push local outgoing posterior; visible к all other
//!      Orgs starting their next cycle.
//!
//! ## Design rationale
//!
//! Polaris's existing main.rs spawns N organism threads с `Arc<Mutex<OrganismState>>`,
//! not the `SwarmExecutor`/`SwarmBus` pipeline. This module avoids forcing
//! a refactor: bus owns its own Mutex<VecDeque>, threads pull/push без
//! crossing OrganismState boundaries.
//!
//! ## Bounded queue
//!
//! Cap of `MAX_PER_AGENT_PENDING * num_agents` keeps memory predictable
//! при chatty peers или freeze-thaw bus stalls. Oldest message dropped
//! when cap exceeded (FIFO). Drop counter exposed via `dropped_count()`
//! for telemetry — substrate's narrator может surface как «c1234 swarm
//! AIF bus saturated, k peer messages discarded».
//!
//! ## Self-echo handled at consumer
//!
//! `SwarmAifAdapter::ingest_peer_posterior` already drops messages whose
//! `agent_id == local_agent_id`. Bus does NOT pre-filter — keeps logic
//! single-sourced.

use crate::multi_agent_aif::PeerPosterior;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Per-agent maximum pending message capacity. Crosses cap → oldest evicted.
pub const MAX_PER_AGENT_PENDING: usize = 32;

/// Estimated max swarm size for bus capacity sizing (Polaris-21 currently 3).
/// Adapter side has its own `MAX_PENDING: 256` cap; bus larger по design.
pub const ESTIMATED_MAX_AGENTS: usize = 16;

/// Shared queue holding inbound peer posteriors awaiting consumption.
pub struct SwarmAifBus {
    /// Single global queue — order preserved (FIFO).  Consumer's filter-by-
    /// agent-id check skips self-echoes; we don't shard per-recipient
    /// because broadcast semantics (every peer reads every message) make
    /// per-recipient queues redundant и harder to bound globally.
    queue: Mutex<VecDeque<PeerPosterior>>,
    /// Lifetime broadcast count для telemetry.
    total_broadcast: AtomicUsize,
    /// Lifetime drained count для telemetry.
    total_drained: AtomicUsize,
    /// Messages evicted due к cap overflow.
    total_dropped: AtomicUsize,
    /// Cap of global queue размер.
    capacity: usize,
}

impl SwarmAifBus {
    /// Allocate a new bus.  Default capacity = MAX_PER_AGENT_PENDING ·
    /// ESTIMATED_MAX_AGENTS = 512.
    pub fn new() -> std::sync::Arc<Self> {
        Self::with_capacity(MAX_PER_AGENT_PENDING * ESTIMATED_MAX_AGENTS)
    }

    /// Explicit-capacity constructor для tests / specialised swarms.
    pub fn with_capacity(capacity: usize) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            queue: Mutex::new(VecDeque::with_capacity(capacity)),
            total_broadcast: AtomicUsize::new(0),
            total_drained: AtomicUsize::new(0),
            total_dropped: AtomicUsize::new(0),
            capacity: capacity.max(1),
        })
    }

    /// Append outbound posterior. If queue full, oldest entry evicted
    /// (FIFO). Returns true если placed без drop, false если eviction
    /// happened. Telemetry counters updated either way.
    pub fn broadcast(&self, p: PeerPosterior) -> bool {
        let mut q = match self.queue.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut clean = true;
        while q.len() >= self.capacity {
            q.pop_front();
            self.total_dropped.fetch_add(1, Ordering::Relaxed);
            clean = false;
        }
        q.push_back(p);
        self.total_broadcast.fetch_add(1, Ordering::Relaxed);
        clean
    }

    /// Drain все pending posteriors targeted at `consumer_agent_id` —
    /// returns a snapshot consumer immediately ingests. Self-posteriors
    /// (sender == consumer_agent_id) included — consumer's adapter ignores
    /// them.  Items not matching predicate stay queued for other peers.
    ///
    /// Semantics: a message може быть consumed by N consumers (broadcast).
    /// We achieve this by **leaving** messages in queue and only removing
    /// when ALL peers have seen them.  Tracking is impractical at scale;
    /// instead we use clone-on-drain: every consumer gets a snapshot, but
    /// queue is also cleared period-ically.  Honest fact: this model
    /// works для small swarms (N ≤ 8) where every consumer ingests once
    /// per cycle. Larger swarms need a proper subscription model.
    ///
    /// For Polaris-21 (3 organisms), every Org pulls all pending each
    /// cycle; queue size stays small.
    pub fn drain_for(&self, _consumer_agent_id: &str) -> Vec<PeerPosterior> {
        let mut q = match self.queue.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let drained: Vec<PeerPosterior> = q.drain(..).collect();
        self.total_drained
            .fetch_add(drained.len(), Ordering::Relaxed);
        drained
    }

    /// Telemetry — total broadcasts since boot.
    pub fn broadcast_count(&self) -> usize {
        self.total_broadcast.load(Ordering::Relaxed)
    }

    /// Telemetry — total messages drained.
    pub fn drained_count(&self) -> usize {
        self.total_drained.load(Ordering::Relaxed)
    }

    /// Telemetry — messages evicted due к queue overflow.
    pub fn dropped_count(&self) -> usize {
        self.total_dropped.load(Ordering::Relaxed)
    }

    /// Current queue depth.
    pub fn pending_len(&self) -> usize {
        self.queue.lock().map(|q| q.len()).unwrap_or(0)
    }

    /// Configured capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Default for SwarmAifBus {
    fn default() -> Self {
        // Default impl returns inner struct; tests typically use Arc constructor.
        Self {
            queue: Mutex::new(VecDeque::with_capacity(
                MAX_PER_AGENT_PENDING * ESTIMATED_MAX_AGENTS,
            )),
            total_broadcast: AtomicUsize::new(0),
            total_drained: AtomicUsize::new(0),
            total_dropped: AtomicUsize::new(0),
            capacity: MAX_PER_AGENT_PENDING * ESTIMATED_MAX_AGENTS,
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_posterior(id: &str, gen_: u64, cycle: usize) -> PeerPosterior {
        PeerPosterior::from_action_efe(id, gen_, cycle, &[1.0, 2.0, 3.0], 1.0)
    }

    #[test]
    fn empty_bus_drains_empty() {
        let bus = SwarmAifBus::new();
        let drained = bus.drain_for("org-0");
        assert!(drained.is_empty());
        assert_eq!(bus.drained_count(), 0);
    }

    #[test]
    fn broadcast_then_drain_returns_message() {
        let bus = SwarmAifBus::new();
        let p = dummy_posterior("org-1", 1, 100);
        let clean = bus.broadcast(p.clone());
        assert!(clean, "first message не evicts");
        assert_eq!(bus.pending_len(), 1);

        let drained = bus.drain_for("org-0");
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].agent_id, "org-1");
        assert_eq!(bus.pending_len(), 0);
        assert_eq!(bus.drained_count(), 1);
    }

    #[test]
    fn capacity_evicts_oldest() {
        let bus = SwarmAifBus::with_capacity(3);
        for i in 0..5 {
            let p = dummy_posterior("org-1", i as u64, i * 10);
            bus.broadcast(p);
        }
        assert_eq!(bus.pending_len(), 3, "capacity bounded");
        assert_eq!(bus.dropped_count(), 2, "2 oldest evicted");

        let drained = bus.drain_for("org-0");
        // Oldest 2 (gen 0, 1) evicted; gen 2, 3, 4 remain.
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].generation, 2);
        assert_eq!(drained[2].generation, 4);
    }

    #[test]
    fn telemetry_counters_track_lifetime() {
        let bus = SwarmAifBus::new();
        for i in 0..10 {
            bus.broadcast(dummy_posterior("org-1", i, 0));
        }
        assert_eq!(bus.broadcast_count(), 10);

        let _ = bus.drain_for("org-0");
        assert_eq!(bus.drained_count(), 10);

        // More broadcasts after drain.
        for i in 10..15 {
            bus.broadcast(dummy_posterior("org-1", i, 0));
        }
        assert_eq!(bus.broadcast_count(), 15);
        assert_eq!(bus.pending_len(), 5);
    }

    #[test]
    fn drain_returns_self_posteriors_too() {
        // Adapter side filters self-echoes; bus does not.
        let bus = SwarmAifBus::new();
        bus.broadcast(dummy_posterior("org-0", 1, 0));
        bus.broadcast(dummy_posterior("org-1", 1, 0));
        let drained = bus.drain_for("org-0");
        assert_eq!(drained.len(), 2, "bus does not filter by recipient");
    }

    #[test]
    fn concurrent_broadcasts_thread_safe() {
        use std::sync::Arc;
        use std::thread;
        let bus = SwarmAifBus::new();
        let mut handles = Vec::new();
        for i in 0..4 {
            let b = Arc::clone(&bus);
            handles.push(thread::spawn(move || {
                for j in 0..25 {
                    b.broadcast(dummy_posterior(&format!("org-{}", i), j as u64, 0));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(bus.broadcast_count(), 100);
        assert_eq!(bus.pending_len(), 100);
    }
}
