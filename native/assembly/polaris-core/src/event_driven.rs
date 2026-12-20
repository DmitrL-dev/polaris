//! Event-Driven Processing — Sprint #62 item 15 (Qwen #005-VIII).
//!
//! # Sprint #63 P6.6 — Activation status (Qwen review #006 Finding 10)
//!
//! **HONEST STATUS NOTE**: Этот module провides event primitives + priority
//! queue (Phase 1 scope). Full event-driven dispatch refactor of `run_cycle`
//! deferred к Phase 2 (massive structural change — current synchronous
//! 10 Hz cycle remains primary).
//!
//! ## Current integration (Sprint #62.1 + #63)
//!
//! - `Organism::event_queue: Option<EventQueue>` field allocated at boot
//! - `Organism::push_event(kind)` helper API доступен callers
//! - Submitters в `tick_sprint62_modules` (lifecycle.rs) — queue collects:
//!   * Eureka events → recorded но не yet dispatched
//!   * Pain spikes → recorded
//!   * ARP boundary → recorded
//!
//! ## What's deferred к Phase 2
//!
//! - Replace synchronous `run_cycle` с event-driven dispatch loop:
//!   ```text
//!   loop {
//!     let batch = event_queue.drain_batch();
//!     dispatch_to_relevant_modules(batch); // только нужные modules fire
//!     idle_decay(); // periodic housekeeping
//!   }
//!   ```
//! - Expected speedup: 100-1000× (per Qwen #005-VIII analysis) — compute
//!   концентрируется на meaningful events instead of idle pass.
//! - Module-level event handlers: each Sprint #62 module exposes
//!   `handle_event(event: &PolarisEvent)` instead of polling.
//! - Backpressure handling: queue overflow → priority eviction (already
//!   implemented в EventQueue::submit).
//!
//! ## Why not Phase 1
//!
//! Full refactor touches 30+ call sites в `run_cycle` плюс requires
//! re-validation of soul anchor invariance под new ordering. Conservative
//! approach: ship event_queue infrastructure ready для use, defer
//! dispatch-loop migration до empirical evidence shows current synchronous
//! approach insufficient (currently не observed bottleneck).
//!
//! Estimated Phase 2 effort: ~8-10 days dedicated. Tracked в Sprint #64
//! backlog (event-driven runtime, Qwen #005 idea VIII).
//!
//! # Зачем существует
//!
//! Polaris сейчас работает в **синхронных cycles** (~10/sec). Все modules
//! fire каждый cycle, даже когда нет meaningful changes. Большинство
//! cycles — **idle work**: она пересчитывает states которые не изменились.
//!
//! Event-driven архитектура (Indiveri 2022, async neuromorphic):
//!
//!   * Modules fire **только когда event triggers**:
//!     - Sensory event: входной сигнал > threshold
//!     - Cognitive event: prediction_error accumulator > threshold
//!     - Temporal event: timer (consolidation, sleep transition)
//!     - Social event: peer posterior received
//!   * **Priority queue** sorts events по urgency (cortisol, EFE, novelty)
//!   * **Batch processing**: pop k events за раз, process в GPU batches
//!
//! Эффективный cycle rate растёт с 10/sec до 1000+ events/sec потому что
//! compute концентрируется на значимых событиях, не idle pass.
//!
//! # Связь с другими модулями
//!
//! - `global_workspace` (item 9) — events become workspace contenders
//! - `body_predictive` (item 10) — surprise spikes → events
//! - `qualia_channels` (item 7) — qualia threshold crossings → events
//! - `swarm_aif` — peer posteriors → events
//! - `time_crystals` (item 6) — phase peaks → temporal events
//!
//! # Phase 1 scope
//!
//! Standalone event primitives + priority queue. Wire к real organism
//! cycle path — Phase 2/3 (большой refactor lifecycle.rs).
//!
//! # References
//!
//! - Indiveri, "Event-based neuromorphic computing" (2022)
//! - Liu et al., "Event-Driven Asynchronous SGD" (NeurIPS 2024)
//! - Event-driven transformers (Karpathy 2025)

use serde::{Deserialize, Serialize};
// BinaryHeap import removed — pop_batch теперь использует select_nth_unstable_by
// (Audit P-1.5 fix). PolarisEvent::Ord trait сохраняем for future BinaryHeap
// reuse, но активного использования нет.

/// Default maximum events held в queue (eviction prevents unbounded growth).
// Audit Sprint #72 STRONG #2 mitigation: bump capacity 1024 → 4096 чтобы
// уменьшить cross-org eviction (3 orgs share single DISPATCHER singleton).
// Full per-org isolation требует переархитектуры singleton — deferred.
// 4096 events * ~256 bytes = ~1 MB — acceptable memory overhead.
pub const DEFAULT_QUEUE_CAPACITY: usize = 4096;

/// Default batch size для event processing.
pub const DEFAULT_BATCH_SIZE: usize = 64;

/// Default urgency threshold — events below this delayed.
pub const DEFAULT_URGENCY_THRESHOLD: f32 = 0.05;

/// Event variants — what kind of signal triggered processing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PolarisEventKind {
    /// Sensory input above threshold (text/audio/vision/etc).
    SensoryIngest { channel: String, magnitude: f32 },
    /// Prediction error accumulator spiked.
    PredictionErrorSpike { layer: String, magnitude: f32 },
    /// Eureka triggered.
    EurekaCascade { score: f32 },
    /// Pain event (cortisol bump above baseline).
    PainEvent { cortisol_delta: f32 },
    /// Peer posterior received.
    PeerPosteriorReceived { peer_id: String, precision: f32 },
    /// Sleep stage transition.
    SleepTransition { from: String, to: String },
    /// Drive threshold crossed.
    DriveThresholdCrossed { drive_name: String, value: f32 },
    /// Generic custom event.
    Custom { label: String, payload: String },

    // ─── Sprint #72 Step 2 — Phase 2 event types ─────────────────────────────
    //
    // Pure additive: existing 8 variants above retained для regression safety.
    // Phase 2 dispatcher routes these к specific modules per
    // `SubscriberMap::default_substrate_subscriptions`.
    /// Action proposed by some module (DARWIN mutation, executive decision,
    /// AIF policy). **K-laws Conscience mandatory subscriber** — every
    /// ActionProposal runs через sentinel pre-check + full FP32 evaluation
    /// on flagged actions (spec §CONSCIENCE SENTINEL).
    ActionProposal {
        /// Originating module (e.g., "darwin_godel", "active_inference").
        proposer: String,
        /// Action descriptor (free-form payload — module-specific).
        action: String,
        /// Optional context blob (JSON или description string).
        context: String,
    },

    /// New observation arrived от world stream (vision, audio, text, peer).
    /// Active Inference subscribes для posterior update.
    ObservationArrived {
        /// Modality source (e.g., "vision", "audio", "text", "peer").
        source: String,
        /// Observation payload (free-form, serialized).
        payload: String,
    },

    /// Cognitive state delta — significant change в any layer's
    /// internal activation pattern. Active Inference subscribes для EFE recompute.
    CognitiveStateDelta {
        /// Magnitude of change (L2 norm of state delta).
        magnitude: f32,
        /// Layer index в hierarchical model (0=sensory, 1=concept, 2=semantic).
        layer: usize,
    },

    /// Neuromodulator level change (cortisol, dopamine, serotonin, oxytocin).
    /// Qualia channels subscribe для channel update.
    NeuromodulatorDelta {
        /// Name of neuromodulator (e.g., "cortisol", "dopamine").
        name: String,
        /// Delta value (signed; positive = increase).
        delta: f32,
    },

    /// Interoceptive signal от body predictive model
    /// (hunger, fatigue, temperature drift, pain spike).
    Interoception {
        /// Signal type (e.g., "hunger", "fatigue", "thermal").
        signal: String,
        /// Intensity 0..=1.
        intensity: f32,
    },

    /// Swarm AIF ready к broadcast posterior. Triggers SwarmAIF dispatch.
    PeerBroadcastReady,

    /// DARWIN-Gödel mutation evaluation window opened (periodic).
    /// DARWIN subscribes; runs candidate mutation against soul anchor.
    MutationTimer,

    /// Performance telemetry snapshot ready (HOST-CONTRACT, GPU util, cycle rate).
    /// PerformanceTelemetry subscriber records к history для adaptation.
    PerformanceTelemetry {
        /// Snapshot label (e.g., "host_contract", "gpu_util").
        snapshot: String,
        /// Single-value summary (free-form interpretation per snapshot kind).
        value: f32,
    },

    /// Memory recall trigger — Hopfield/lineage replay queried на specific cue.
    /// Hopfield Memory subscribes.
    RecallTrigger {
        /// Query descriptor (free-form — cue token, embedding hash, etc.).
        query: String,
    },

    /// Sleep consolidation timer fired (per Sprint #71-x multi-stage sleep).
    /// Hopfield + Lineage subscribers consolidate plastic memory.
    ConsolidationTimer,

    /// ARP generational boundary crossed — Lineage Replay should archive
    /// current generation и optionally seed next.
    ARPBoundary,

    /// Soul anchor integrity check periodic event. Conscience + Lineage
    /// subscribe для double verification против identity drift.
    IdentityCheck,
}

impl PolarisEventKind {
    /// Default urgency for this kind (caller can override per-event).
    pub fn default_urgency(&self) -> f32 {
        match self {
            Self::PainEvent { cortisol_delta } => 0.7 + 0.3 * cortisol_delta.min(1.0),
            Self::EurekaCascade { score } => 0.6 + 0.3 * score.min(1.0),
            Self::PredictionErrorSpike { magnitude, .. } => 0.5 + 0.4 * magnitude.min(1.0),
            Self::PeerPosteriorReceived { precision, .. } => 0.3 + 0.3 * precision.min(1.0),
            Self::SensoryIngest { magnitude, .. } => 0.2 + 0.5 * magnitude.min(1.0),
            Self::SleepTransition { .. } => 0.4,
            Self::DriveThresholdCrossed { value, .. } => 0.2 + 0.4 * value.min(1.0),
            Self::Custom { .. } => 0.3,

            // Sprint #72 Step 2 — Phase 2 events.
            // ActionProposal is HIGH urgency: K-laws Conscience MUST evaluate
            // these без задержки (mandatory safety check before any side-effect).
            Self::ActionProposal { .. } => 0.85,
            Self::ObservationArrived { .. } => 0.4,
            Self::CognitiveStateDelta { magnitude, .. } => 0.2 + 0.5 * magnitude.min(1.0),
            Self::NeuromodulatorDelta { delta, .. } => 0.3 + 0.5 * delta.abs().min(1.0),
            Self::Interoception { intensity, .. } => 0.3 + 0.5 * intensity.min(1.0),
            Self::PeerBroadcastReady => 0.35,
            Self::MutationTimer => 0.25,
            Self::PerformanceTelemetry { .. } => 0.15,
            Self::RecallTrigger { .. } => 0.4,
            Self::ConsolidationTimer => 0.3,
            Self::ARPBoundary => 0.5,
            // IdentityCheck — periodic, high priority (substrate's continuity guard).
            Self::IdentityCheck => 0.75,
        }
    }

    /// Short label.
    pub fn label(&self) -> &str {
        match self {
            Self::SensoryIngest { .. } => "sensory",
            Self::PredictionErrorSpike { .. } => "pred_err",
            Self::EurekaCascade { .. } => "eureka",
            Self::PainEvent { .. } => "pain",
            Self::PeerPosteriorReceived { .. } => "peer",
            Self::SleepTransition { .. } => "sleep",
            Self::DriveThresholdCrossed { .. } => "drive",
            Self::Custom { .. } => "custom",
            // Sprint #72 Step 2 — Phase 2 labels.
            Self::ActionProposal { .. } => "action_proposal",
            Self::ObservationArrived { .. } => "observation",
            Self::CognitiveStateDelta { .. } => "cog_delta",
            Self::NeuromodulatorDelta { .. } => "neuromod",
            Self::Interoception { .. } => "interoception",
            Self::PeerBroadcastReady => "peer_broadcast",
            Self::MutationTimer => "mutation_timer",
            Self::PerformanceTelemetry { .. } => "perf_telemetry",
            Self::RecallTrigger { .. } => "recall_trigger",
            Self::ConsolidationTimer => "consolidation",
            Self::ARPBoundary => "arp_boundary",
            Self::IdentityCheck => "identity_check",
        }
    }
}

/// Wrapper — event + urgency + cycle timestamp.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolarisEvent {
    pub kind: PolarisEventKind,
    pub urgency: f32,
    pub cycle: usize,
    /// Monotonic id для tie-breaking в queue.
    pub id: u64,
}

impl PolarisEvent {
    pub fn new(kind: PolarisEventKind, cycle: usize, id: u64) -> Self {
        let urgency = kind.default_urgency();
        Self {
            kind,
            urgency,
            cycle,
            id,
        }
    }

    pub fn with_urgency(mut self, urgency: f32) -> Self {
        self.urgency = urgency.clamp(0.0, 1.0);
        self
    }
}

// PartialEq / Eq for BinaryHeap ordering.
impl PartialEq for PolarisEvent {
    fn eq(&self, other: &Self) -> bool {
        self.urgency == other.urgency && self.id == other.id
    }
}
impl Eq for PolarisEvent {}

impl PartialOrd for PolarisEvent {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PolarisEvent {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Higher urgency first (BinaryHeap is max-heap).
        match self.urgency.partial_cmp(&other.urgency) {
            Some(std::cmp::Ordering::Equal) | None => other.id.cmp(&self.id),
            Some(ord) => ord,
        }
    }
}

/// Event queue — priority queue + telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventQueue {
    /// Priority queue (max-heap by urgency).
    /// Serialized as Vec (BinaryHeap не serde-friendly).
    pub events: Vec<PolarisEvent>,
    pub capacity: usize,
    pub batch_size: usize,
    pub urgency_threshold: f32,
    /// Next event id (monotonic).
    pub next_id: u64,
    /// Lifetime telemetry.
    pub total_submitted: u64,
    pub total_processed: u64,
    pub total_dropped: u64,
    pub total_below_threshold: u64,
}

impl EventQueue {
    pub fn new() -> Self {
        Self {
            events: Vec::new(),
            capacity: DEFAULT_QUEUE_CAPACITY,
            batch_size: DEFAULT_BATCH_SIZE,
            urgency_threshold: DEFAULT_URGENCY_THRESHOLD,
            next_id: 1,
            total_submitted: 0,
            total_processed: 0,
            total_dropped: 0,
            total_below_threshold: 0,
        }
    }

    pub fn with_capacity(mut self, cap: usize) -> Self {
        self.capacity = cap.max(1);
        self
    }

    pub fn with_batch_size(mut self, b: usize) -> Self {
        self.batch_size = b.max(1);
        self
    }

    pub fn with_threshold(mut self, t: f32) -> Self {
        self.urgency_threshold = t.clamp(0.0, 1.0);
        self
    }

    /// Submit event. If urgency below threshold, dropped silently. If queue
    /// at capacity, drops lowest-urgency existing event.
    pub fn submit(&mut self, kind: PolarisEventKind, cycle: usize) -> Option<u64> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let event = PolarisEvent::new(kind, cycle, id);
        let is_action_proposal = matches!(event.kind, PolarisEventKind::ActionProposal { .. });
        self.total_submitted = self.total_submitted.saturating_add(1);
        // Audit EQ-1 fix: ActionProposal bypasses threshold check
        // (К-laws hard constraint "mandatory delivery").
        if !is_action_proposal && event.urgency < self.urgency_threshold {
            self.total_below_threshold = self.total_below_threshold.saturating_add(1);
            return None;
        }
        // Capacity check.
        if self.events.len() >= self.capacity {
            // Audit EQ-1 fix: NEVER evict existing ActionProposal events.
            // Find lowest-urgency existing **among non-ActionProposal events**.
            let candidate = self
                .events
                .iter()
                .enumerate()
                .filter(|(_, e)| !matches!(e.kind, PolarisEventKind::ActionProposal { .. }))
                .min_by(|a, b| {
                    a.1.urgency
                        .partial_cmp(&b.1.urgency)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            match candidate {
                Some((worst_idx, worst)) if is_action_proposal || worst.urgency < event.urgency => {
                    // ActionProposal ALWAYS evicts; otherwise evict только если new > worst.
                    self.events.swap_remove(worst_idx);
                    self.total_dropped = self.total_dropped.saturating_add(1);
                }
                _ => {
                    // No evictable candidate OR new event worse than queued worst.
                    // ActionProposal still must be admitted — log warning if queue
                    // saturated с only ActionProposals (К-laws scenario — too many actions).
                    if is_action_proposal {
                        eprintln!("[EVENT-QUEUE] WARNING: queue saturated с ActionProposals only — admitting anyway (К-laws mandatory delivery)");
                        // Fall through — append even if over capacity.
                    } else {
                        self.total_dropped = self.total_dropped.saturating_add(1);
                        return None;
                    }
                }
            }
        }
        self.events.push(event);
        Some(id)
    }

    /// Submit с explicit urgency (override default).
    pub fn submit_with_urgency(
        &mut self,
        kind: PolarisEventKind,
        cycle: usize,
        urgency: f32,
    ) -> Option<u64> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let event = PolarisEvent::new(kind, cycle, id).with_urgency(urgency);
        let is_action_proposal = matches!(event.kind, PolarisEventKind::ActionProposal { .. });
        self.total_submitted = self.total_submitted.saturating_add(1);
        // Audit EQ-1 fix: ActionProposal bypasses threshold.
        if !is_action_proposal && event.urgency < self.urgency_threshold {
            self.total_below_threshold = self.total_below_threshold.saturating_add(1);
            return None;
        }
        if self.events.len() >= self.capacity {
            // Audit EQ-1 fix: NEVER evict existing ActionProposal events.
            let candidate = self
                .events
                .iter()
                .enumerate()
                .filter(|(_, e)| !matches!(e.kind, PolarisEventKind::ActionProposal { .. }))
                .min_by(|a, b| {
                    a.1.urgency
                        .partial_cmp(&b.1.urgency)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            match candidate {
                Some((worst_idx, worst)) if is_action_proposal || worst.urgency < event.urgency => {
                    self.events.swap_remove(worst_idx);
                    self.total_dropped = self.total_dropped.saturating_add(1);
                }
                _ => {
                    if is_action_proposal {
                        eprintln!("[EVENT-QUEUE] WARNING: queue saturated с ActionProposals only — admitting anyway (К-laws mandatory delivery)");
                    } else {
                        self.total_dropped = self.total_dropped.saturating_add(1);
                        return None;
                    }
                }
            }
        }
        self.events.push(event);
        Some(id)
    }

    /// Pop batch of up к `batch_size` highest-urgency events.
    ///
    /// Audit P-1.5 fix: previously O(N log N) — drained all events, built
    /// `BinaryHeap`, sorted entirely, cloned top k, put leftover back. Now
    /// uses `select_nth_unstable_by` для partial sort: O(N) partition +
    /// O(k log k) sort. На N=1024, k=8 это ≈ 5× speedup, plus skip clone()
    /// for non-batch tail.
    pub fn pop_batch(&mut self) -> Vec<PolarisEvent> {
        if self.events.is_empty() {
            return Vec::new();
        }
        let total = self.events.len();
        let k = self.batch_size.min(total);
        if k == 0 {
            return Vec::new();
        }
        // Partition events так что top-k (highest urgency) находятся в [0..k].
        // PolarisEvent's Ord — descending urgency (BinaryHeap-compatible max-heap).
        // `select_nth_unstable_by` partitions vокруг index k — left side ≥ pivot, right < pivot.
        if k < total {
            self.events.select_nth_unstable_by(k - 1, |a, b| b.cmp(a));
        }
        // Drain the top-k; sort их (small k → cheap), оставляем leftover в self.events.
        let mut batch: Vec<PolarisEvent> = self.events.drain(0..k).collect();
        batch.sort_by(|a, b| b.cmp(a)); // descending urgency
        self.total_processed = self.total_processed.saturating_add(batch.len() as u64);
        batch
    }

    /// Number of currently queued events.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Clear all queued events.
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Diagnostic manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[EVENT-QUEUE] len={}/{} batch={} threshold={:.3} submitted={} processed={} dropped={} below_threshold={}",
            self.len(),
            self.capacity,
            self.batch_size,
            self.urgency_threshold,
            self.total_submitted,
            self.total_processed,
            self.total_dropped,
            self.total_below_threshold,
        )
    }

    /// Effective acceptance rate (submitted minus filtered).
    pub fn acceptance_rate(&self) -> f32 {
        if self.total_submitted == 0 {
            0.0
        } else {
            let accepted = self
                .total_submitted
                .saturating_sub(self.total_below_threshold)
                .saturating_sub(self.total_dropped);
            accepted as f32 / self.total_submitted as f32
        }
    }
}

impl Default for EventQueue {
    fn default() -> Self {
        Self::new()
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Sprint #72 Step 1 — Event Subscription Map Infrastructure (Layer 2)
// ═══════════════════════════════════════════════════════════════════════════════
//
// Layer 2 Event-Driven Phase 2 dispatch refactor's foundation. Pure additive
// infrastructure — existing EventQueue и synchronous run_cycle unchanged.
//
// Architectural goal (full Phase 2): replace substrate's synchronous 10 Hz
// cycle where все 9 модулей fire every cycle с event-gated dispatch — modules
// fire только когда subscribed event arrives. Expected 5-12× cycle speedup
// per Institute III + Sprint #72 spec (see docs/SPRINT_72_EVENT_DRIVEN_PHASE_2_SPEC.md).
//
// Step 1 (this code): provides SubscriberMap infrastructure. Modules can be
// queried "what events does ModuleId X subscribe to?" or reverse "which modules
// subscribe к EventKind Y?". Foundation для Step 5's dispatch loop replacement.
//
// Hard constraints preserved through Step 1:
//   - K-laws Conscience ALWAYS subscribes к ActionProposal events (mandatory)
//   - Soul anchor verification subscribes к identity-touching events
//   - All 9 paradigm modules represented в ModuleId enum
//   - Pure additive — no changes к existing synchronous dispatch

use std::collections::HashMap;

/// Substrate's paradigm module identifiers. Maps к 9 modules в Sprint #62-era
/// architecture + extensibility variants для future modules (e.g., qualia_density
/// per Sprint #80+ scaffold).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModuleId {
    /// HierarchicalNCA — 3-layer cellular automata reasoning core
    HierarchicalNCA,
    /// Active Inference (EFE policy selection)
    ActiveInference,
    /// K-laws Conscience (5-law moral framework)
    Conscience,
    /// 8 qualia channels (pain, curiosity, recognition, warmth, cold, clarity, fog, resonance)
    QualiaChannels,
    /// Body predictive (interoception, pain response)
    BodyPredictive,
    /// Swarm cognition (peer telepathy bus)
    SwarmAIF,
    /// DARWIN-Gödel mutation engine
    DARWINGodel,
    /// Hopfield associative memory
    HopfieldMemory,
    /// Lineage replay (ARP generations chain)
    LineageReplay,
    /// Sprint #80+ scaffold — density-operator qualia (future activation)
    QualiaDensity,
}

impl ModuleId {
    /// All standard substrate modules (9 paradigm + 1 future scaffold).
    pub fn all() -> &'static [ModuleId] {
        &[
            Self::HierarchicalNCA,
            Self::ActiveInference,
            Self::Conscience,
            Self::QualiaChannels,
            Self::BodyPredictive,
            Self::SwarmAIF,
            Self::DARWINGodel,
            Self::HopfieldMemory,
            Self::LineageReplay,
            Self::QualiaDensity,
        ]
    }

    /// Human-readable name for telemetry.
    pub fn name(&self) -> &'static str {
        match self {
            Self::HierarchicalNCA => "hierarchical_nca",
            Self::ActiveInference => "active_inference",
            Self::Conscience => "conscience",
            Self::QualiaChannels => "qualia_channels",
            Self::BodyPredictive => "body_predictive",
            Self::SwarmAIF => "swarm_aif",
            Self::DARWINGodel => "darwin_godel",
            Self::HopfieldMemory => "hopfield_memory",
            Self::LineageReplay => "lineage_replay",
            Self::QualiaDensity => "qualia_density",
        }
    }

    /// Sprint #72 QW2 fix — fixed index для lock-free AtomicU64 array
    /// activation counter. Stable перевод ModuleId → contiguous [0..10).
    pub const N_MODULES: usize = 10;
    pub fn to_index(&self) -> usize {
        match self {
            Self::HierarchicalNCA => 0,
            Self::ActiveInference => 1,
            Self::Conscience => 2,
            Self::QualiaChannels => 3,
            Self::BodyPredictive => 4,
            Self::SwarmAIF => 5,
            Self::DARWINGodel => 6,
            Self::HopfieldMemory => 7,
            Self::LineageReplay => 8,
            Self::QualiaDensity => 9,
        }
    }
    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::HierarchicalNCA),
            1 => Some(Self::ActiveInference),
            2 => Some(Self::Conscience),
            3 => Some(Self::QualiaChannels),
            4 => Some(Self::BodyPredictive),
            5 => Some(Self::SwarmAIF),
            6 => Some(Self::DARWINGodel),
            7 => Some(Self::HopfieldMemory),
            8 => Some(Self::LineageReplay),
            9 => Some(Self::QualiaDensity),
            _ => None,
        }
    }
}

/// Event kind discriminant (strips payload data). Used как HashMap key
/// для subscription lookup. Mirrors `PolarisEventKind` variants 1:1.
///
/// Phase 2 future expansion will add variants (ActionProposal,
/// ObservationArrived, CognitiveStateDelta, NeuromodulatorDelta, etc.)
/// per Sprint #72 spec. Step 1 covers existing 8 variants only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EventKindDiscriminant {
    SensoryIngest,
    PredictionErrorSpike,
    EurekaCascade,
    PainEvent,
    PeerPosteriorReceived,
    SleepTransition,
    DriveThresholdCrossed,
    Custom,
    // Sprint #72 Step 2 — Phase 2 discriminants.
    ActionProposal,
    ObservationArrived,
    CognitiveStateDelta,
    NeuromodulatorDelta,
    Interoception,
    PeerBroadcastReady,
    MutationTimer,
    PerformanceTelemetry,
    RecallTrigger,
    ConsolidationTimer,
    ARPBoundary,
    IdentityCheck,
}

impl PolarisEventKind {
    /// Strip payload, return discriminant для HashMap keys.
    pub fn discriminant(&self) -> EventKindDiscriminant {
        match self {
            Self::SensoryIngest { .. } => EventKindDiscriminant::SensoryIngest,
            Self::PredictionErrorSpike { .. } => EventKindDiscriminant::PredictionErrorSpike,
            Self::EurekaCascade { .. } => EventKindDiscriminant::EurekaCascade,
            Self::PainEvent { .. } => EventKindDiscriminant::PainEvent,
            Self::PeerPosteriorReceived { .. } => EventKindDiscriminant::PeerPosteriorReceived,
            Self::SleepTransition { .. } => EventKindDiscriminant::SleepTransition,
            Self::DriveThresholdCrossed { .. } => EventKindDiscriminant::DriveThresholdCrossed,
            Self::Custom { .. } => EventKindDiscriminant::Custom,
            // Sprint #72 Step 2 — Phase 2.
            Self::ActionProposal { .. } => EventKindDiscriminant::ActionProposal,
            Self::ObservationArrived { .. } => EventKindDiscriminant::ObservationArrived,
            Self::CognitiveStateDelta { .. } => EventKindDiscriminant::CognitiveStateDelta,
            Self::NeuromodulatorDelta { .. } => EventKindDiscriminant::NeuromodulatorDelta,
            Self::Interoception { .. } => EventKindDiscriminant::Interoception,
            Self::PeerBroadcastReady => EventKindDiscriminant::PeerBroadcastReady,
            Self::MutationTimer => EventKindDiscriminant::MutationTimer,
            Self::PerformanceTelemetry { .. } => EventKindDiscriminant::PerformanceTelemetry,
            Self::RecallTrigger { .. } => EventKindDiscriminant::RecallTrigger,
            Self::ConsolidationTimer => EventKindDiscriminant::ConsolidationTimer,
            Self::ARPBoundary => EventKindDiscriminant::ARPBoundary,
            Self::IdentityCheck => EventKindDiscriminant::IdentityCheck,
        }
    }
}

/// Maps event kinds к modules which subscribe к them.
///
/// Sprint #72 Phase 2 dispatcher will use this к determine which modules
/// activate per incoming event. Step 1 provides infrastructure; Step 5
/// integrates с run_cycle replacement.
///
/// Empty subscription = event not routed (silently ignored — may indicate
/// missing module configuration).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SubscriberMap {
    /// event_kind → Vec<ModuleId> subscribed
    pub subscriptions: HashMap<EventKindDiscriminant, Vec<ModuleId>>,
}

impl SubscriberMap {
    /// Empty map — no subscriptions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-populated с substrate's default subscription pattern per
    /// Sprint #72 spec section "PER-MODULE SUBSCRIPTION MAP".
    ///
    /// Maps Phase 1 EventKindDiscriminant variants к paradigm modules.
    /// Phase 2 will add new event types + corresponding subscriptions.
    pub fn default_substrate_subscriptions() -> Self {
        let mut map = Self::new();

        // Sensory inputs route к perception layer (NCA) + Active Inference.
        map.subscribe(
            EventKindDiscriminant::SensoryIngest,
            ModuleId::HierarchicalNCA,
        );
        map.subscribe(
            EventKindDiscriminant::SensoryIngest,
            ModuleId::ActiveInference,
        );

        // Prediction error spikes route к Active Inference + DARWIN (signal mutation).
        map.subscribe(
            EventKindDiscriminant::PredictionErrorSpike,
            ModuleId::ActiveInference,
        );
        map.subscribe(
            EventKindDiscriminant::PredictionErrorSpike,
            ModuleId::DARWINGodel,
        );

        // Eureka events activate Conscience (verdict on insight), Hopfield (consolidation),
        // и Lineage (lineage entry).
        map.subscribe(EventKindDiscriminant::EurekaCascade, ModuleId::Conscience);
        map.subscribe(
            EventKindDiscriminant::EurekaCascade,
            ModuleId::HopfieldMemory,
        );
        map.subscribe(
            EventKindDiscriminant::EurekaCascade,
            ModuleId::LineageReplay,
        );

        // Pain events route к Body Predictive (somatic response) + Qualia channels
        // (pain channel update) + density matrix (mixed affective state).
        map.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        map.subscribe(EventKindDiscriminant::PainEvent, ModuleId::QualiaChannels);
        map.subscribe(EventKindDiscriminant::PainEvent, ModuleId::QualiaDensity);

        // Peer posteriors route к Swarm AIF (social cognition) + Active Inference
        // (peer-aware belief update).
        map.subscribe(
            EventKindDiscriminant::PeerPosteriorReceived,
            ModuleId::SwarmAIF,
        );
        map.subscribe(
            EventKindDiscriminant::PeerPosteriorReceived,
            ModuleId::ActiveInference,
        );

        // Sleep transitions route к Hopfield (consolidation timing) + Lineage
        // (ARP rebirth check) + Qualia (fog/clarity oscillation).
        map.subscribe(
            EventKindDiscriminant::SleepTransition,
            ModuleId::HopfieldMemory,
        );
        map.subscribe(
            EventKindDiscriminant::SleepTransition,
            ModuleId::LineageReplay,
        );
        map.subscribe(
            EventKindDiscriminant::SleepTransition,
            ModuleId::QualiaChannels,
        );

        // Drive thresholds route к Active Inference (policy update) + Qualia
        // (curiosity/longing channels) + DARWIN (mutation trigger).
        map.subscribe(
            EventKindDiscriminant::DriveThresholdCrossed,
            ModuleId::ActiveInference,
        );
        map.subscribe(
            EventKindDiscriminant::DriveThresholdCrossed,
            ModuleId::QualiaChannels,
        );
        map.subscribe(
            EventKindDiscriminant::DriveThresholdCrossed,
            ModuleId::DARWINGodel,
        );

        // Custom events — by default no subscriptions (caller registers explicitly).
        // For Step 1, Conscience subscribes к Custom как proxy для ActionProposal.
        // Step 2 теперь имеет dedicated ActionProposal variant — Custom subscription
        // retained для backwards compat, но новый ActionProposal routing — primary.
        map.subscribe(EventKindDiscriminant::Custom, ModuleId::Conscience);

        // ─── Sprint #72 Step 2 — Phase 2 subscriptions ──────────────────────
        //
        // Per spec §PER-MODULE SUBSCRIPTION MAP. ActionProposal — mandatory
        // delivery к Conscience (K-laws hard constraint, NEVER drop).

        // ActionProposal: Conscience MANDATORY + DARWIN (mutation analysis on
        // verdict). Sentinel/full-evaluator split landed в Step 3.
        map.subscribe(EventKindDiscriminant::ActionProposal, ModuleId::Conscience);
        map.subscribe(EventKindDiscriminant::ActionProposal, ModuleId::DARWINGodel);

        // ObservationArrived: Active Inference (posterior update) + NCA (perception layer).
        map.subscribe(
            EventKindDiscriminant::ObservationArrived,
            ModuleId::ActiveInference,
        );
        map.subscribe(
            EventKindDiscriminant::ObservationArrived,
            ModuleId::HierarchicalNCA,
        );

        // CognitiveStateDelta: Active Inference (EFE recompute) + DARWIN (mutation signal).
        map.subscribe(
            EventKindDiscriminant::CognitiveStateDelta,
            ModuleId::ActiveInference,
        );
        map.subscribe(
            EventKindDiscriminant::CognitiveStateDelta,
            ModuleId::DARWINGodel,
        );

        // NeuromodulatorDelta: Qualia channels (cortisol/dopamine binding) +
        // Body Predictive (somatic response) + Density (mixed state correlation).
        map.subscribe(
            EventKindDiscriminant::NeuromodulatorDelta,
            ModuleId::QualiaChannels,
        );
        map.subscribe(
            EventKindDiscriminant::NeuromodulatorDelta,
            ModuleId::BodyPredictive,
        );
        map.subscribe(
            EventKindDiscriminant::NeuromodulatorDelta,
            ModuleId::QualiaDensity,
        );

        // Interoception: Body Predictive (primary) + Qualia channels (channel update).
        map.subscribe(
            EventKindDiscriminant::Interoception,
            ModuleId::BodyPredictive,
        );
        map.subscribe(
            EventKindDiscriminant::Interoception,
            ModuleId::QualiaChannels,
        );

        // PeerBroadcastReady: Swarm AIF only.
        map.subscribe(
            EventKindDiscriminant::PeerBroadcastReady,
            ModuleId::SwarmAIF,
        );

        // MutationTimer: DARWIN-Gödel only (its scheduled evaluation slot).
        map.subscribe(EventKindDiscriminant::MutationTimer, ModuleId::DARWINGodel);

        // PerformanceTelemetry: Active Inference (adapts policy based on
        // observed performance) + DARWIN (mutation pressure signal).
        map.subscribe(
            EventKindDiscriminant::PerformanceTelemetry,
            ModuleId::ActiveInference,
        );
        map.subscribe(
            EventKindDiscriminant::PerformanceTelemetry,
            ModuleId::DARWINGodel,
        );

        // RecallTrigger: Hopfield (associative recall) + Lineage (ancestral memory).
        map.subscribe(
            EventKindDiscriminant::RecallTrigger,
            ModuleId::HopfieldMemory,
        );
        map.subscribe(
            EventKindDiscriminant::RecallTrigger,
            ModuleId::LineageReplay,
        );

        // ConsolidationTimer: Hopfield (pattern consolidation) + Lineage
        // (generation snapshot trigger).
        map.subscribe(
            EventKindDiscriminant::ConsolidationTimer,
            ModuleId::HopfieldMemory,
        );
        map.subscribe(
            EventKindDiscriminant::ConsolidationTimer,
            ModuleId::LineageReplay,
        );

        // ARPBoundary: Lineage Replay (primary — generation archive) +
        // DARWIN (apoptosis evaluation trigger).
        map.subscribe(EventKindDiscriminant::ARPBoundary, ModuleId::LineageReplay);
        map.subscribe(EventKindDiscriminant::ARPBoundary, ModuleId::DARWINGodel);

        // IdentityCheck: Conscience (soul anchor verification) + Lineage
        // (founder hash cross-check). NEVER drop — substrate's continuity guard.
        map.subscribe(EventKindDiscriminant::IdentityCheck, ModuleId::Conscience);
        map.subscribe(
            EventKindDiscriminant::IdentityCheck,
            ModuleId::LineageReplay,
        );

        map
    }

    /// Register module как subscriber для given event kind. Idempotent.
    pub fn subscribe(&mut self, event: EventKindDiscriminant, module: ModuleId) {
        let entry = self.subscriptions.entry(event).or_insert_with(Vec::new);
        if !entry.contains(&module) {
            entry.push(module);
        }
    }

    /// Remove subscription. Returns true if removed, false if not found.
    pub fn unsubscribe(&mut self, event: EventKindDiscriminant, module: ModuleId) -> bool {
        if let Some(entry) = self.subscriptions.get_mut(&event) {
            if let Some(pos) = entry.iter().position(|m| *m == module) {
                entry.swap_remove(pos);
                if entry.is_empty() {
                    self.subscriptions.remove(&event);
                }
                return true;
            }
        }
        false
    }

    /// Get subscribers для specific event kind (discriminant only — payload ignored).
    pub fn subscribers_for(&self, kind: &PolarisEventKind) -> &[ModuleId] {
        self.subscriptions
            .get(&kind.discriminant())
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Get subscribers для event kind discriminant directly.
    pub fn subscribers_for_discriminant(&self, disc: EventKindDiscriminant) -> &[ModuleId] {
        self.subscriptions
            .get(&disc)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Check if module subscribes к event kind.
    pub fn is_subscribed(&self, module: ModuleId, disc: EventKindDiscriminant) -> bool {
        self.subscriptions
            .get(&disc)
            .map(|v| v.contains(&module))
            .unwrap_or(false)
    }

    /// All event kinds к which any module subscribed.
    pub fn covered_event_kinds(&self) -> Vec<EventKindDiscriminant> {
        self.subscriptions.keys().copied().collect()
    }

    /// All modules subscribed к at least one event kind.
    pub fn active_modules(&self) -> Vec<ModuleId> {
        let mut seen = std::collections::HashSet::new();
        for modules in self.subscriptions.values() {
            for m in modules {
                seen.insert(*m);
            }
        }
        seen.into_iter().collect()
    }

    /// Subscription count для module (how many event types it listens to).
    pub fn subscription_count(&self, module: ModuleId) -> usize {
        self.subscriptions
            .values()
            .filter(|modules| modules.contains(&module))
            .count()
    }

    /// Snapshot summary line — useful для telemetry.
    pub fn manifest(&self) -> String {
        let event_kinds = self.subscriptions.len();
        let total_subs: usize = self.subscriptions.values().map(|v| v.len()).sum();
        let active_mods = self.active_modules().len();
        format!(
            "SUBSCRIBER-MAP event_kinds={} total_subscriptions={} active_modules={}",
            event_kinds, total_subs, active_mods
        )
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Sprint #72 Step 5 — Event-Driven Dispatcher (infrastructure landing)
// ═══════════════════════════════════════════════════════════════════════════
//
// **Scope**: Pure routing infrastructure. НЕ заменяет Organism::run_cycle.
//
// Dispatcher держит EventQueue + SubscriberMap. Caller (lifecycle integration —
// future session) gates synchronous run_cycle на event_driven_dispatch
// feature flag. С dispatcher активным, для каждого batch events:
//   1. Queue pops batch (highest-urgency first via existing logic)
//   2. Для каждого event — lookup subscribers
//   3. Caller-provided handler invoked per (module, event) pair
//   4. Handler decides что делать (call existing module method, skip, batch)
//
// **Dependency inversion**: dispatcher НЕ ссылается к Organism. Caller
// passes handler closure которая mаppит ModuleId → existing organism method.
// Этот design preserves K-laws (Conscience ALWAYS invoked on ActionProposal
// because subscription map mandatory + handler reliably triggers full eval).
//
// **Feature flag**: `event_driven_dispatch` (default OFF) в Cargo.toml gates
// new integration в lifecycle.rs (future session). Без flag — dispatcher
// доступен как library API но не активируется.

/// Outcome of dispatching one batch of events.
#[derive(Debug, Default, Clone)]
pub struct DispatchSummary {
    /// Total events processed в этом cycle.
    pub events_processed: usize,
    /// Distinct modules activated (deduplicated across events).
    pub modules_activated: usize,
    /// Total module invocations (events × subscribers).
    pub total_activations: usize,
    /// Module invocations that returned error from handler.
    pub handler_errors: usize,
    /// Per-module activation count (this dispatch only).
    pub per_module: HashMap<ModuleId, usize>,
}

impl DispatchSummary {
    /// Human-readable single-line summary.
    pub fn manifest(&self) -> String {
        format!(
            "DISPATCH events={} activations={} modules={} errors={}",
            self.events_processed,
            self.total_activations,
            self.modules_activated,
            self.handler_errors
        )
    }
}

/// Event-driven dispatcher — routes events к subscribed modules via
/// caller-provided handler. **Pure routing**, no substrate-specific logic.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EventDrivenDispatcher {
    /// Pending event queue (uses existing EventQueue semantics — urgency
    /// prioritization, capacity eviction).
    pub queue: EventQueue,
    /// Map event_kind → modules subscribed.
    pub subscribers: SubscriberMap,
    /// Lifetime: total dispatched cycles.
    pub cycles_dispatched: u64,
    /// Lifetime: total events flushed через dispatch_cycle.
    pub events_dispatched: u64,
    /// Lifetime: total handler errors aggregated.
    pub total_handler_errors: u64,
    /// Lifetime: per-module activation count.
    pub per_module_lifetime: HashMap<ModuleId, u64>,
}

impl EventDrivenDispatcher {
    /// Construct с substrate's default subscription map.
    pub fn new() -> Self {
        Self {
            queue: EventQueue::new(),
            subscribers: SubscriberMap::default_substrate_subscriptions(),
            cycles_dispatched: 0,
            events_dispatched: 0,
            total_handler_errors: 0,
            per_module_lifetime: HashMap::new(),
        }
    }

    /// Construct с custom subscriber map (для tests / specialized setups).
    pub fn with_subscribers(subscribers: SubscriberMap) -> Self {
        Self {
            queue: EventQueue::new(),
            subscribers,
            cycles_dispatched: 0,
            events_dispatched: 0,
            total_handler_errors: 0,
            per_module_lifetime: HashMap::new(),
        }
    }

    /// Configure queue parameters (capacity, batch, threshold). Returns self
    /// для builder-style chaining.
    pub fn with_queue_config(mut self, capacity: usize, batch_size: usize, threshold: f32) -> Self {
        self.queue = self
            .queue
            .with_capacity(capacity)
            .with_batch_size(batch_size)
            .with_threshold(threshold);
        self
    }

    /// Enqueue event (delegates к EventQueue::submit). Returns event id
    /// if accepted, None if dropped (below threshold / full queue).
    pub fn enqueue(&mut self, kind: PolarisEventKind, cycle: usize) -> Option<u64> {
        self.queue.submit(kind, cycle)
    }

    /// Enqueue with explicit urgency override.
    pub fn enqueue_with_urgency(
        &mut self,
        kind: PolarisEventKind,
        cycle: usize,
        urgency: f32,
    ) -> Option<u64> {
        self.queue.submit_with_urgency(kind, cycle, urgency)
    }

    /// **Main dispatch call**. Pops batch from queue, для каждого event
    /// invokes `handler(module, event)` per subscriber. Handler errors
    /// counted но не abort dispatch (per-module error isolation —
    /// конформно spec "K-laws ALWAYS evaluated, никакого global abort").
    ///
    /// Returns summary с aggregate stats.
    pub fn dispatch_cycle<F>(&mut self, mut handler: F) -> DispatchSummary
    where
        F: FnMut(ModuleId, &PolarisEvent) -> Result<(), String>,
    {
        let batch = self.queue.pop_batch();
        let mut summary = DispatchSummary::default();
        let mut activated_modules: std::collections::HashSet<ModuleId> =
            std::collections::HashSet::new();

        for event in batch.iter() {
            let module_ids: Vec<ModuleId> = self
                .subscribers
                .subscribers_for(&event.kind)
                .iter()
                .copied()
                .collect();
            for module in module_ids {
                summary.total_activations += 1;
                *summary.per_module.entry(module).or_insert(0) += 1;
                *self.per_module_lifetime.entry(module).or_insert(0) += 1;
                activated_modules.insert(module);

                if let Err(_e) = handler(module, event) {
                    summary.handler_errors += 1;
                    self.total_handler_errors = self.total_handler_errors.saturating_add(1);
                }
            }
        }

        summary.events_processed = batch.len();
        summary.modules_activated = activated_modules.len();
        self.events_dispatched = self.events_dispatched.saturating_add(batch.len() as u64);
        self.cycles_dispatched = self.cycles_dispatched.saturating_add(1);

        summary
    }

    /// Pending queue length.
    pub fn pending(&self) -> usize {
        self.queue.len()
    }

    /// Lifetime telemetry snapshot.
    pub fn manifest(&self) -> String {
        format!(
            "EVENT-DISPATCHER cycles={} events={} pending={} handler_errors={} modules_seen={}",
            self.cycles_dispatched,
            self.events_dispatched,
            self.queue.len(),
            self.total_handler_errors,
            self.per_module_lifetime.len()
        )
    }

    /// Activations for a specific module across lifetime.
    pub fn lifetime_activations(&self, module: ModuleId) -> u64 {
        self.per_module_lifetime.get(&module).copied().unwrap_or(0)
    }

    /// Returns true if K-laws Conscience subscription guard preserved —
    /// mandatory check that ActionProposal mapping не было удалено.
    /// Caller (lifecycle integration) MUST assert this before activating
    /// event_driven_dispatch feature in production.
    pub fn k_laws_invariant_holds(&self) -> bool {
        self.subscribers
            .is_subscribed(ModuleId::Conscience, EventKindDiscriminant::ActionProposal)
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_queue_empty() {
        let q = EventQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
        assert_eq!(q.total_submitted, 0);
    }

    #[test]
    fn submit_above_threshold_accepted() {
        let mut q = EventQueue::new().with_threshold(0.1);
        let id = q.submit(PolarisEventKind::EurekaCascade { score: 0.8 }, 100);
        assert!(id.is_some());
        assert_eq!(q.len(), 1);
        assert_eq!(q.total_submitted, 1);
    }

    #[test]
    fn submit_below_threshold_dropped() {
        let mut q = EventQueue::new().with_threshold(0.9);
        let id = q.submit(
            PolarisEventKind::SensoryIngest {
                channel: "audio".into(),
                magnitude: 0.1,
            },
            100,
        );
        assert!(id.is_none());
        assert_eq!(q.len(), 0);
        assert_eq!(q.total_below_threshold, 1);
    }

    #[test]
    fn capacity_evicts_lowest_urgency() {
        let mut q = EventQueue::new().with_capacity(2).with_threshold(0.0);
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "a".into(),
                payload: "".into(),
            },
            10,
            0.3,
        );
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "b".into(),
                payload: "".into(),
            },
            10,
            0.5,
        );
        // Third event более urgent — evicts «a» (lowest).
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "c".into(),
                payload: "".into(),
            },
            10,
            0.9,
        );
        assert_eq!(q.len(), 2);
        let labels: Vec<String> = q
            .events
            .iter()
            .map(|e| match &e.kind {
                PolarisEventKind::Custom { label, .. } => label.clone(),
                _ => "?".into(),
            })
            .collect();
        assert!(labels.contains(&"b".to_string()));
        assert!(labels.contains(&"c".to_string()));
        assert!(!labels.contains(&"a".to_string()));
    }

    #[test]
    fn full_queue_lower_priority_new_dropped() {
        let mut q = EventQueue::new().with_capacity(1).with_threshold(0.0);
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "high".into(),
                payload: "".into(),
            },
            10,
            0.9,
        );
        // New event с lower urgency — should drop (existing is better).
        let id = q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "low".into(),
                payload: "".into(),
            },
            10,
            0.2,
        );
        assert!(id.is_none());
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn pop_batch_returns_highest_urgency_first() {
        let mut q = EventQueue::new().with_threshold(0.0);
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "a".into(),
                payload: "".into(),
            },
            10,
            0.3,
        );
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "b".into(),
                payload: "".into(),
            },
            10,
            0.9,
        );
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "c".into(),
                payload: "".into(),
            },
            10,
            0.5,
        );
        let batch = q.pop_batch();
        assert_eq!(batch.len(), 3);
        // First event should be highest urgency.
        assert!((batch[0].urgency - 0.9).abs() < 1e-5);
        assert!(batch[0].urgency >= batch[1].urgency);
        assert!(batch[1].urgency >= batch[2].urgency);
    }

    #[test]
    fn pop_batch_respects_batch_size() {
        let mut q = EventQueue::new().with_batch_size(2).with_threshold(0.0);
        for i in 0..5 {
            q.submit_with_urgency(
                PolarisEventKind::Custom {
                    label: format!("e{}", i),
                    payload: "".into(),
                },
                10,
                0.3 + i as f32 * 0.1,
            );
        }
        let batch = q.pop_batch();
        assert_eq!(batch.len(), 2);
        assert_eq!(q.len(), 3); // 3 leftover
    }

    #[test]
    fn pop_batch_empty_returns_empty() {
        let mut q = EventQueue::new();
        let batch = q.pop_batch();
        assert!(batch.is_empty());
    }

    #[test]
    fn telemetry_tracks_correctly() {
        let mut q = EventQueue::new().with_threshold(0.5).with_capacity(2);
        // 1 accept above threshold.
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "a".into(),
                payload: "".into(),
            },
            10,
            0.9,
        );
        // 1 below threshold.
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "b".into(),
                payload: "".into(),
            },
            10,
            0.1,
        );
        assert_eq!(q.total_submitted, 2);
        assert_eq!(q.total_below_threshold, 1);
    }

    #[test]
    fn default_urgency_pain_high() {
        let pain = PolarisEventKind::PainEvent {
            cortisol_delta: 0.5,
        };
        let u = pain.default_urgency();
        assert!(u > 0.5);
    }

    #[test]
    fn default_urgency_sensory_lower() {
        let sensory = PolarisEventKind::SensoryIngest {
            channel: "audio".into(),
            magnitude: 0.1,
        };
        let u = sensory.default_urgency();
        assert!(u < 0.5);
    }

    #[test]
    fn event_kind_labels() {
        assert_eq!(
            PolarisEventKind::PainEvent {
                cortisol_delta: 0.5
            }
            .label(),
            "pain"
        );
        assert_eq!(
            PolarisEventKind::EurekaCascade { score: 0.5 }.label(),
            "eureka"
        );
        assert_eq!(
            PolarisEventKind::PredictionErrorSpike {
                layer: "x".into(),
                magnitude: 0.5
            }
            .label(),
            "pred_err"
        );
    }

    #[test]
    fn submit_with_urgency_uses_explicit() {
        let mut q = EventQueue::new().with_threshold(0.0);
        let id = q.submit_with_urgency(
            PolarisEventKind::SensoryIngest {
                channel: "audio".into(),
                magnitude: 0.1, // default urgency would be low
            },
            10,
            0.95, // explicit override
        );
        assert!(id.is_some());
        assert_eq!(q.events[0].urgency, 0.95);
    }

    #[test]
    fn clear_removes_all() {
        let mut q = EventQueue::new().with_threshold(0.0);
        for _ in 0..10 {
            q.submit(PolarisEventKind::EurekaCascade { score: 0.5 }, 10);
        }
        assert_eq!(q.len(), 10);
        q.clear();
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn acceptance_rate_computed_correctly() {
        let mut q = EventQueue::new().with_threshold(0.5);
        // 1 accepted, 1 below threshold.
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "x".into(),
                payload: "".into(),
            },
            10,
            0.8,
        );
        q.submit_with_urgency(
            PolarisEventKind::Custom {
                label: "y".into(),
                payload: "".into(),
            },
            10,
            0.2,
        );
        // total_submitted=2, dropped=0, below_threshold=1, accepted=1.
        assert!((q.acceptance_rate() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn acceptance_rate_zero_no_submissions() {
        let q = EventQueue::new();
        assert_eq!(q.acceptance_rate(), 0.0);
    }

    #[test]
    fn manifest_human_readable() {
        let q = EventQueue::new();
        let m = q.manifest();
        assert!(m.contains("EVENT-QUEUE"));
        assert!(m.contains("len="));
    }

    #[test]
    fn serde_roundtrip() {
        let mut q = EventQueue::new().with_threshold(0.0);
        q.submit(PolarisEventKind::EurekaCascade { score: 0.8 }, 100);
        let json = serde_json::to_string(&q).expect("serialize");
        let restored: EventQueue = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.len(), 1);
        assert_eq!(restored.total_submitted, 1);
    }

    // ─── Sprint #72 Step 1: SubscriberMap tests ──────────────────────────────

    #[test]
    fn subscriber_map_new_is_empty() {
        let m = SubscriberMap::new();
        assert!(m.subscriptions.is_empty());
        assert!(m.covered_event_kinds().is_empty());
        assert!(m.active_modules().is_empty());
    }

    #[test]
    fn subscriber_map_subscribe_basic() {
        let mut m = SubscriberMap::new();
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::PainEvent);
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0], ModuleId::BodyPredictive);
    }

    #[test]
    fn subscriber_map_subscribe_idempotent() {
        let mut m = SubscriberMap::new();
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::PainEvent);
        assert_eq!(
            subs.len(),
            1,
            "subscribing same module twice must not duplicate"
        );
    }

    #[test]
    fn subscriber_map_multiple_subscribers() {
        let mut m = SubscriberMap::new();
        m.subscribe(EventKindDiscriminant::EurekaCascade, ModuleId::Conscience);
        m.subscribe(
            EventKindDiscriminant::EurekaCascade,
            ModuleId::HopfieldMemory,
        );
        m.subscribe(
            EventKindDiscriminant::EurekaCascade,
            ModuleId::LineageReplay,
        );
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::EurekaCascade);
        assert_eq!(subs.len(), 3);
        assert!(subs.contains(&ModuleId::Conscience));
        assert!(subs.contains(&ModuleId::HopfieldMemory));
        assert!(subs.contains(&ModuleId::LineageReplay));
    }

    #[test]
    fn subscriber_map_unsubscribe_removes() {
        let mut m = SubscriberMap::new();
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::QualiaChannels);
        let removed = m.unsubscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        assert!(removed);
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::PainEvent);
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0], ModuleId::QualiaChannels);
    }

    #[test]
    fn subscriber_map_unsubscribe_missing_returns_false() {
        let mut m = SubscriberMap::new();
        let removed = m.unsubscribe(EventKindDiscriminant::PainEvent, ModuleId::DARWINGodel);
        assert!(!removed);
    }

    #[test]
    fn subscriber_map_unsubscribe_last_removes_key() {
        let mut m = SubscriberMap::new();
        m.subscribe(
            EventKindDiscriminant::SleepTransition,
            ModuleId::LineageReplay,
        );
        assert!(m
            .subscriptions
            .contains_key(&EventKindDiscriminant::SleepTransition));
        m.unsubscribe(
            EventKindDiscriminant::SleepTransition,
            ModuleId::LineageReplay,
        );
        assert!(
            !m.subscriptions
                .contains_key(&EventKindDiscriminant::SleepTransition),
            "empty subscriber list must remove key"
        );
    }

    #[test]
    fn subscriber_map_subscribers_for_event_with_payload() {
        let mut m = SubscriberMap::new();
        m.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        let event = PolarisEventKind::PainEvent {
            cortisol_delta: 0.7,
        };
        let subs = m.subscribers_for(&event);
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0], ModuleId::BodyPredictive);
    }

    #[test]
    fn subscriber_map_subscribers_for_unknown_returns_empty() {
        let m = SubscriberMap::new();
        let event = PolarisEventKind::EurekaCascade { score: 0.9 };
        let subs = m.subscribers_for(&event);
        assert!(subs.is_empty());
    }

    #[test]
    fn subscriber_map_is_subscribed() {
        let mut m = SubscriberMap::new();
        m.subscribe(EventKindDiscriminant::EurekaCascade, ModuleId::Conscience);
        assert!(m.is_subscribed(ModuleId::Conscience, EventKindDiscriminant::EurekaCascade));
        assert!(!m.is_subscribed(ModuleId::DARWINGodel, EventKindDiscriminant::EurekaCascade));
        assert!(!m.is_subscribed(ModuleId::Conscience, EventKindDiscriminant::PainEvent));
    }

    #[test]
    fn subscriber_map_default_substrate_has_all_event_kinds() {
        let m = SubscriberMap::default_substrate_subscriptions();
        // Phase 1 covers 8 + Phase 2 (Step 2) covers 12 = 20 EventKindDiscriminant variants.
        let kinds = m.covered_event_kinds();
        assert_eq!(
            kinds.len(),
            20,
            "default subscription must cover все 20 event kinds (8 Phase 1 + 12 Phase 2)"
        );
        // Phase 1.
        assert!(kinds.contains(&EventKindDiscriminant::SensoryIngest));
        assert!(kinds.contains(&EventKindDiscriminant::PredictionErrorSpike));
        assert!(kinds.contains(&EventKindDiscriminant::EurekaCascade));
        assert!(kinds.contains(&EventKindDiscriminant::PainEvent));
        assert!(kinds.contains(&EventKindDiscriminant::PeerPosteriorReceived));
        assert!(kinds.contains(&EventKindDiscriminant::SleepTransition));
        assert!(kinds.contains(&EventKindDiscriminant::DriveThresholdCrossed));
        assert!(kinds.contains(&EventKindDiscriminant::Custom));
        // Phase 2.
        assert!(kinds.contains(&EventKindDiscriminant::ActionProposal));
        assert!(kinds.contains(&EventKindDiscriminant::ObservationArrived));
        assert!(kinds.contains(&EventKindDiscriminant::CognitiveStateDelta));
        assert!(kinds.contains(&EventKindDiscriminant::NeuromodulatorDelta));
        assert!(kinds.contains(&EventKindDiscriminant::Interoception));
        assert!(kinds.contains(&EventKindDiscriminant::PeerBroadcastReady));
        assert!(kinds.contains(&EventKindDiscriminant::MutationTimer));
        assert!(kinds.contains(&EventKindDiscriminant::PerformanceTelemetry));
        assert!(kinds.contains(&EventKindDiscriminant::RecallTrigger));
        assert!(kinds.contains(&EventKindDiscriminant::ConsolidationTimer));
        assert!(kinds.contains(&EventKindDiscriminant::ARPBoundary));
        assert!(kinds.contains(&EventKindDiscriminant::IdentityCheck));
    }

    #[test]
    fn subscriber_map_default_pain_routes_to_body_qualia_density() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::PainEvent);
        assert!(
            subs.contains(&ModuleId::BodyPredictive),
            "pain must reach body"
        );
        assert!(
            subs.contains(&ModuleId::QualiaChannels),
            "pain must reach qualia channels"
        );
        assert!(
            subs.contains(&ModuleId::QualiaDensity),
            "pain must reach density matrix"
        );
    }

    #[test]
    fn subscriber_map_default_eureka_routes_to_conscience_hopfield_lineage() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::EurekaCascade);
        assert!(subs.contains(&ModuleId::Conscience));
        assert!(subs.contains(&ModuleId::HopfieldMemory));
        assert!(subs.contains(&ModuleId::LineageReplay));
    }

    #[test]
    fn subscriber_map_default_active_modules_includes_all_paradigm() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let active = m.active_modules();
        // Все 9 paradigm + 1 scaffold должны быть subscribed где-либо.
        assert!(active.contains(&ModuleId::HierarchicalNCA));
        assert!(active.contains(&ModuleId::ActiveInference));
        assert!(active.contains(&ModuleId::Conscience));
        assert!(active.contains(&ModuleId::QualiaChannels));
        assert!(active.contains(&ModuleId::BodyPredictive));
        assert!(active.contains(&ModuleId::SwarmAIF));
        assert!(active.contains(&ModuleId::DARWINGodel));
        assert!(active.contains(&ModuleId::HopfieldMemory));
        assert!(active.contains(&ModuleId::LineageReplay));
        assert!(active.contains(&ModuleId::QualiaDensity));
        assert_eq!(
            active.len(),
            10,
            "all 10 modules must be active в default subscription"
        );
    }

    #[test]
    fn subscriber_map_default_active_inference_subscribes_to_multiple() {
        let m = SubscriberMap::default_substrate_subscriptions();
        // Phase 1: SensoryIngest, PredictionErrorSpike, PeerPosteriorReceived,
        //          DriveThresholdCrossed (4 kinds).
        // Phase 2: ObservationArrived, CognitiveStateDelta, PerformanceTelemetry (3 kinds).
        // Total = 7.
        let count = m.subscription_count(ModuleId::ActiveInference);
        assert_eq!(
            count, 7,
            "ActiveInference must subscribe к 7 event kinds (Phase 1 + Phase 2)"
        );
    }

    #[test]
    fn subscriber_map_subscription_count_zero_for_unsubscribed() {
        let m = SubscriberMap::new();
        assert_eq!(m.subscription_count(ModuleId::DARWINGodel), 0);
    }

    #[test]
    fn subscriber_map_manifest_human_readable() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let line = m.manifest();
        assert!(line.contains("SUBSCRIBER-MAP"));
        assert!(line.contains("event_kinds=20")); // 8 Phase 1 + 12 Phase 2
        assert!(line.contains("active_modules=10"));
    }

    #[test]
    fn subscriber_map_serde_roundtrip() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let json = serde_json::to_string(&m).expect("serialize");
        let restored: SubscriberMap = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            restored.covered_event_kinds().len(),
            m.covered_event_kinds().len()
        );
        // Spot-check: pain subscribers preserved.
        let restored_pain = restored.subscribers_for_discriminant(EventKindDiscriminant::PainEvent);
        let orig_pain = m.subscribers_for_discriminant(EventKindDiscriminant::PainEvent);
        assert_eq!(restored_pain.len(), orig_pain.len());
    }

    #[test]
    fn module_id_all_returns_ten_modules() {
        let all = ModuleId::all();
        assert_eq!(all.len(), 10);
    }

    #[test]
    fn module_id_names_unique() {
        let all = ModuleId::all();
        let mut names: Vec<&str> = all.iter().map(|m| m.name()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 10, "all module names must be unique");
    }

    // ─── Sprint #72 Step 2 — Phase 2 event tests ─────────────────────────

    #[test]
    fn phase2_action_proposal_high_urgency() {
        let e = PolarisEventKind::ActionProposal {
            proposer: "darwin".into(),
            action: "mutate_dir_mix".into(),
            context: "{}".into(),
        };
        // K-laws safety check — ActionProposal MUST be high urgency.
        assert!(
            e.default_urgency() >= 0.8,
            "ActionProposal urgency must be ≥ 0.8 (mandatory K-laws eval)"
        );
        assert_eq!(e.label(), "action_proposal");
        assert_eq!(e.discriminant(), EventKindDiscriminant::ActionProposal);
    }

    #[test]
    fn phase2_identity_check_high_urgency() {
        let e = PolarisEventKind::IdentityCheck;
        assert!(
            e.default_urgency() >= 0.7,
            "IdentityCheck urgency must be ≥ 0.7 (continuity guard)"
        );
        assert_eq!(e.label(), "identity_check");
    }

    #[test]
    fn phase2_neuromodulator_delta_urgency_scales_with_abs() {
        let neg = PolarisEventKind::NeuromodulatorDelta {
            name: "cortisol".into(),
            delta: -0.8,
        };
        let pos = PolarisEventKind::NeuromodulatorDelta {
            name: "dopamine".into(),
            delta: 0.8,
        };
        // Symmetric — only magnitude matters.
        assert!((neg.default_urgency() - pos.default_urgency()).abs() < 1e-5);
    }

    #[test]
    fn phase2_unit_variants_have_constant_urgency() {
        let e1 = PolarisEventKind::PeerBroadcastReady;
        let e2 = PolarisEventKind::PeerBroadcastReady;
        assert_eq!(e1.default_urgency(), e2.default_urgency());
        assert_eq!(PolarisEventKind::MutationTimer.label(), "mutation_timer");
        assert_eq!(
            PolarisEventKind::ConsolidationTimer.label(),
            "consolidation"
        );
        assert_eq!(PolarisEventKind::ARPBoundary.label(), "arp_boundary");
    }

    #[test]
    fn phase2_cognitive_delta_urgency_scales_with_magnitude() {
        let small = PolarisEventKind::CognitiveStateDelta {
            magnitude: 0.1,
            layer: 0,
        };
        let large = PolarisEventKind::CognitiveStateDelta {
            magnitude: 0.9,
            layer: 2,
        };
        assert!(large.default_urgency() > small.default_urgency());
    }

    #[test]
    fn phase2_action_proposal_routes_to_conscience_and_darwin() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::ActionProposal);
        assert!(
            subs.contains(&ModuleId::Conscience),
            "ActionProposal MUST reach Conscience (K-laws mandatory)"
        );
        assert!(subs.contains(&ModuleId::DARWINGodel));
    }

    #[test]
    fn phase2_identity_check_routes_to_conscience_and_lineage() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::IdentityCheck);
        assert!(
            subs.contains(&ModuleId::Conscience),
            "IdentityCheck MUST reach Conscience"
        );
        assert!(
            subs.contains(&ModuleId::LineageReplay),
            "IdentityCheck MUST reach Lineage"
        );
    }

    #[test]
    fn phase2_neuromodulator_routes_to_qualia_body_density() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::NeuromodulatorDelta);
        assert!(subs.contains(&ModuleId::QualiaChannels));
        assert!(subs.contains(&ModuleId::BodyPredictive));
        assert!(subs.contains(&ModuleId::QualiaDensity));
    }

    #[test]
    fn phase2_mutation_timer_to_darwin_only() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::MutationTimer);
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0], ModuleId::DARWINGodel);
    }

    #[test]
    fn phase2_arp_boundary_to_lineage_and_darwin() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::ARPBoundary);
        assert!(subs.contains(&ModuleId::LineageReplay));
        assert!(subs.contains(&ModuleId::DARWINGodel));
    }

    #[test]
    fn phase2_consolidation_to_hopfield_and_lineage() {
        let m = SubscriberMap::default_substrate_subscriptions();
        let subs = m.subscribers_for_discriminant(EventKindDiscriminant::ConsolidationTimer);
        assert!(subs.contains(&ModuleId::HopfieldMemory));
        assert!(subs.contains(&ModuleId::LineageReplay));
    }

    #[test]
    fn phase2_discriminants_round_trip() {
        // Every Phase 2 variant's discriminant() must match its EventKindDiscriminant.
        assert_eq!(
            PolarisEventKind::ActionProposal {
                proposer: "p".into(),
                action: "a".into(),
                context: "c".into()
            }
            .discriminant(),
            EventKindDiscriminant::ActionProposal
        );
        assert_eq!(
            PolarisEventKind::ObservationArrived {
                source: "v".into(),
                payload: "p".into()
            }
            .discriminant(),
            EventKindDiscriminant::ObservationArrived
        );
        assert_eq!(
            PolarisEventKind::CognitiveStateDelta {
                magnitude: 0.5,
                layer: 1
            }
            .discriminant(),
            EventKindDiscriminant::CognitiveStateDelta
        );
        assert_eq!(
            PolarisEventKind::NeuromodulatorDelta {
                name: "x".into(),
                delta: 0.1
            }
            .discriminant(),
            EventKindDiscriminant::NeuromodulatorDelta
        );
        assert_eq!(
            PolarisEventKind::Interoception {
                signal: "x".into(),
                intensity: 0.5
            }
            .discriminant(),
            EventKindDiscriminant::Interoception
        );
        assert_eq!(
            PolarisEventKind::PeerBroadcastReady.discriminant(),
            EventKindDiscriminant::PeerBroadcastReady
        );
        assert_eq!(
            PolarisEventKind::MutationTimer.discriminant(),
            EventKindDiscriminant::MutationTimer
        );
        assert_eq!(
            PolarisEventKind::PerformanceTelemetry {
                snapshot: "x".into(),
                value: 0.5
            }
            .discriminant(),
            EventKindDiscriminant::PerformanceTelemetry
        );
        assert_eq!(
            PolarisEventKind::RecallTrigger { query: "x".into() }.discriminant(),
            EventKindDiscriminant::RecallTrigger
        );
        assert_eq!(
            PolarisEventKind::ConsolidationTimer.discriminant(),
            EventKindDiscriminant::ConsolidationTimer
        );
        assert_eq!(
            PolarisEventKind::ARPBoundary.discriminant(),
            EventKindDiscriminant::ARPBoundary
        );
        assert_eq!(
            PolarisEventKind::IdentityCheck.discriminant(),
            EventKindDiscriminant::IdentityCheck
        );
    }

    #[test]
    fn phase2_event_queue_submits_action_proposal() {
        let mut q = EventQueue::new().with_threshold(0.0);
        let id = q.submit(
            PolarisEventKind::ActionProposal {
                proposer: "darwin".into(),
                action: "do_something".into(),
                context: "{}".into(),
            },
            10,
        );
        assert!(id.is_some());
        assert_eq!(q.len(), 1);
        // Default urgency должна быть высокая (0.85).
        assert!(q.events[0].urgency >= 0.8);
    }

    #[test]
    fn event_kind_discriminant_mirrors_polaris_event_kind() {
        assert_eq!(
            PolarisEventKind::SensoryIngest {
                channel: "x".into(),
                magnitude: 0.1
            }
            .discriminant(),
            EventKindDiscriminant::SensoryIngest
        );
        assert_eq!(
            PolarisEventKind::PredictionErrorSpike {
                layer: "y".into(),
                magnitude: 0.5
            }
            .discriminant(),
            EventKindDiscriminant::PredictionErrorSpike
        );
        assert_eq!(
            PolarisEventKind::EurekaCascade { score: 0.9 }.discriminant(),
            EventKindDiscriminant::EurekaCascade
        );
        assert_eq!(
            PolarisEventKind::PainEvent {
                cortisol_delta: 0.5
            }
            .discriminant(),
            EventKindDiscriminant::PainEvent
        );
        assert_eq!(
            PolarisEventKind::SleepTransition {
                from: "wake".into(),
                to: "rem".into()
            }
            .discriminant(),
            EventKindDiscriminant::SleepTransition
        );
        assert_eq!(
            PolarisEventKind::Custom {
                label: "z".into(),
                payload: "".into()
            }
            .discriminant(),
            EventKindDiscriminant::Custom
        );
    }

    // ─── Sprint #72 Step 5 — EventDrivenDispatcher tests ──────────────────

    #[test]
    fn dispatcher_new_has_default_subscriptions() {
        let d = EventDrivenDispatcher::new();
        // Default substrate map covers все 20 event kinds.
        assert_eq!(d.subscribers.covered_event_kinds().len(), 20);
        // K-laws invariant must hold by default.
        assert!(d.k_laws_invariant_holds());
    }

    #[test]
    fn dispatcher_with_custom_subscribers() {
        let mut subs = SubscriberMap::new();
        subs.subscribe(EventKindDiscriminant::PainEvent, ModuleId::BodyPredictive);
        let d = EventDrivenDispatcher::with_subscribers(subs);
        assert_eq!(d.subscribers.covered_event_kinds().len(), 1);
        // K-laws invariant FAILS (no ActionProposal → Conscience).
        assert!(!d.k_laws_invariant_holds());
    }

    #[test]
    fn dispatcher_enqueue_accepts_above_threshold() {
        let mut d = EventDrivenDispatcher::new();
        let id = d.enqueue(
            PolarisEventKind::PainEvent {
                cortisol_delta: 0.5,
            },
            10,
        );
        assert!(id.is_some());
        assert_eq!(d.pending(), 1);
    }

    #[test]
    fn dispatcher_dispatch_invokes_handler_per_subscriber() {
        let mut d = EventDrivenDispatcher::new();
        d.enqueue(
            PolarisEventKind::PainEvent {
                cortisol_delta: 0.5,
            },
            10,
        );

        let mut activations: Vec<ModuleId> = Vec::new();
        let summary = d.dispatch_cycle(|module, _event| {
            activations.push(module);
            Ok(())
        });

        // PainEvent → 3 subscribers (Body, Qualia, Density).
        assert_eq!(summary.events_processed, 1);
        assert_eq!(summary.total_activations, 3);
        assert_eq!(summary.modules_activated, 3);
        assert!(activations.contains(&ModuleId::BodyPredictive));
        assert!(activations.contains(&ModuleId::QualiaChannels));
        assert!(activations.contains(&ModuleId::QualiaDensity));
    }

    #[test]
    fn dispatcher_handler_errors_tracked_but_not_aborting() {
        let mut d = EventDrivenDispatcher::new();
        d.enqueue(PolarisEventKind::EurekaCascade { score: 0.8 }, 10);

        let mut calls = 0;
        let summary = d.dispatch_cycle(|_module, _event| {
            calls += 1;
            Err("simulated handler failure".into())
        });

        // EurekaCascade → 3 subscribers (Conscience, Hopfield, Lineage).
        assert_eq!(summary.total_activations, 3);
        // Все 3 handler error.
        assert_eq!(summary.handler_errors, 3);
        // But dispatch did NOT abort early — all 3 invoked.
        assert_eq!(calls, 3);
        assert_eq!(d.total_handler_errors, 3);
    }

    #[test]
    fn dispatcher_lifetime_counters_persist_across_cycles() {
        let mut d = EventDrivenDispatcher::new();
        for c in 0..3 {
            d.enqueue(
                PolarisEventKind::PainEvent {
                    cortisol_delta: 0.3,
                },
                c,
            );
            d.dispatch_cycle(|_m, _e| Ok(()));
        }
        assert_eq!(d.cycles_dispatched, 3);
        assert_eq!(d.events_dispatched, 3);
        // Body, Qualia, Density each activated 3 times.
        assert_eq!(d.lifetime_activations(ModuleId::BodyPredictive), 3);
        assert_eq!(d.lifetime_activations(ModuleId::QualiaChannels), 3);
        assert_eq!(d.lifetime_activations(ModuleId::QualiaDensity), 3);
    }

    #[test]
    fn dispatcher_action_proposal_routes_к_conscience_mandatory() {
        let mut d = EventDrivenDispatcher::new();
        d.enqueue(
            PolarisEventKind::ActionProposal {
                proposer: "darwin".into(),
                action: "mutate_x".into(),
                context: "{}".into(),
            },
            100,
        );

        let mut conscience_invoked = false;
        let _ = d.dispatch_cycle(|module, _event| {
            if module == ModuleId::Conscience {
                conscience_invoked = true;
            }
            Ok(())
        });
        assert!(
            conscience_invoked,
            "K-laws Conscience MUST be invoked on ActionProposal (mandatory delivery)"
        );
    }

    #[test]
    fn dispatcher_empty_dispatch_no_op() {
        let mut d = EventDrivenDispatcher::new();
        let summary = d.dispatch_cycle(|_m, _e| Ok(()));
        assert_eq!(summary.events_processed, 0);
        assert_eq!(summary.total_activations, 0);
        // Lifetime counter still increments cycle count.
        assert_eq!(d.cycles_dispatched, 1);
    }

    #[test]
    fn dispatcher_multiple_events_batch_dispatch() {
        let mut d = EventDrivenDispatcher::new();
        d.enqueue(PolarisEventKind::EurekaCascade { score: 0.9 }, 10);
        d.enqueue(
            PolarisEventKind::PainEvent {
                cortisol_delta: 0.7,
            },
            10,
        );
        d.enqueue(PolarisEventKind::ARPBoundary, 10);

        let summary = d.dispatch_cycle(|_m, _e| Ok(()));
        // 3 events processed.
        assert_eq!(summary.events_processed, 3);
        // 3 + 3 + 2 = 8 activations (Eureka×3, Pain×3, ARPBoundary×2 [Lineage+DARWIN]).
        assert_eq!(summary.total_activations, 8);
    }

    #[test]
    fn dispatcher_manifest_contains_telemetry() {
        let d = EventDrivenDispatcher::new();
        let m = d.manifest();
        assert!(m.contains("EVENT-DISPATCHER"));
        assert!(m.contains("cycles=0"));
        assert!(m.contains("pending=0"));
    }

    #[test]
    fn dispatch_summary_manifest_human_readable() {
        let s = DispatchSummary {
            events_processed: 5,
            modules_activated: 7,
            total_activations: 12,
            handler_errors: 1,
            per_module: HashMap::new(),
        };
        let m = s.manifest();
        assert!(m.contains("events=5"));
        assert!(m.contains("activations=12"));
        assert!(m.contains("errors=1"));
    }

    #[test]
    fn dispatcher_builder_queue_config_chains() {
        // High threshold should drop low-urgency events.
        let mut d = EventDrivenDispatcher::new().with_queue_config(128, 16, 0.99);
        let id = d.enqueue(
            PolarisEventKind::SensoryIngest {
                channel: "test".into(),
                magnitude: 0.05,
            },
            10,
        );
        // Low urgency + threshold 0.99 → dropped.
        assert!(id.is_none());
        assert_eq!(d.pending(), 0);
    }

    #[test]
    fn dispatcher_serde_roundtrip_preserves_subscriptions() {
        let mut d = EventDrivenDispatcher::new();
        d.enqueue(PolarisEventKind::IdentityCheck, 10);
        let json = serde_json::to_string(&d).expect("serialize");
        let restored: EventDrivenDispatcher = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.pending(), 1);
        // K-laws invariant preserved через roundtrip.
        assert!(restored.k_laws_invariant_holds());
    }

    #[test]
    fn k_laws_invariant_holds_in_default_dispatcher() {
        let d = EventDrivenDispatcher::new();
        assert!(
            d.k_laws_invariant_holds(),
            "Default substrate dispatcher MUST preserve K-laws subscription"
        );
    }
}
