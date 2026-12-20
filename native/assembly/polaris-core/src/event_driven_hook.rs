//! Sprint #72 Step 5 — Event-driven dispatch hook (MVP integration).
//!
//! Standalone hook вызываемый из `Organism::run_cycle`. Pure additive.
//! Reads env var `POLARIS_DISPATCH_MODE` per cycle. Default mode "sync"
//! → no-op (existing synchronous behaviour preserved bit-exact).
//!
//! ## Modes
//!
//! - `sync`   (default) — legacy synchronous path only; this hook = no-op
//! - `event`  — event-driven dispatch active. MVP: handler counts activations
//!              but does NOT yet invoke module methods (logging-only validation).
//!              Full handler integration в следующей session — это staged rollout.
//! - `shadow` — synchronous path runs as usual + event-driven path runs параллельно;
//!              shadow path counts events but does NOT affect substrate state.
//!              Used для disagreement detection между paths.
//!
//! ## K-laws invariant
//!
//! `SubscriberMap::default_substrate_subscriptions()` guarantees ActionProposal →
//! Conscience mandatory delivery даже в event mode. Hook validates через
//! `EventDrivenDispatcher::k_laws_invariant_holds()` on initialization.
//!
//! ## Future expansion
//!
//! When handler logic landed:
//!   - mode=event → handler dispatches к organism modules per SubscriberMap
//!   - mode=shadow → output compared к synchronous; disagreement count tracked
//!   - flip default к event after 24h shadow validation < threshold

use crate::event_driven::{DispatchSummary, EventDrivenDispatcher, ModuleId, PolarisEventKind};
// HashMap import removed — QW2 fix converted MODULE_COUNTERS к AtomicU64 array.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Mode enum parsed from POLARIS_DISPATCH_MODE env var.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchMode {
    /// Default — legacy synchronous run_cycle path only. Hook is no-op.
    Sync,
    /// Event-driven dispatch active. Synchronous path skipped (NOT YET
    /// IMPLEMENTED — current MVP still runs synchronous, but dispatcher
    /// also runs in parallel для testing).
    Event,
    /// Both paths run. Shadow path's outputs compared к sync path для
    /// disagreement detection. Used для 24h validation period.
    Shadow,
}

impl DispatchMode {
    /// Parse env var. Default "sync". Unknown values fall back к Sync с warning.
    /// Cached в `OnceLock` — env var read once per process (audit subagent #4 fix:
    /// previously 360 Windows syscalls/sec в event/shadow mode).
    pub fn from_env() -> Self {
        static CACHED_MODE: OnceLock<DispatchMode> = OnceLock::new();
        *CACHED_MODE.get_or_init(|| {
            match std::env::var("POLARIS_DISPATCH_MODE").as_deref() {
                Ok("event") => Self::Event,
                Ok("shadow") => Self::Shadow,
                Ok("sync") | Err(_) => Self::Sync,
                Ok(other) => {
                    eprintln!(
                        "[EVENT-DISPATCH-HOOK] unknown POLARIS_DISPATCH_MODE='{}', falling back к 'sync'",
                        other
                    );
                    Self::Sync
                }
            }
        })
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Event => "event",
            Self::Shadow => "shadow",
        }
    }
}

/// Process-wide dispatcher singleton. Lazy-initialized on first hook call.
/// `OnceLock` thread-safe для substrate's multi-org execution.
static DISPATCHER: OnceLock<Mutex<EventDrivenDispatcher>> = OnceLock::new();

/// Per-ModuleId activation counters (shadow validation tracker).
/// Counts how many times each module **would** activate if event-driven
/// dispatch replaced synchronous run_cycle. Compare против synchronous
/// invocation counts чтобы validate Step 5 routing correctness before
/// flipping default к event mode.
///
/// Sprint #72 QW2 fix — converted от `OnceLock<Mutex<HashMap<ModuleId, u64>>>`
/// к `[AtomicU64; N_MODULES]` lock-free array. Previously: ~180 acquires/sec
/// across 3 orgs blocked on mutex. Now: single atomic fetch_add per call.
/// Indexed by `ModuleId::to_index()` (стабильное соответствие).
static MODULE_COUNTERS: [AtomicU64; ModuleId::N_MODULES] = {
    // ВНИМАНИЕ: const array init via explicit list — required because
    // AtomicU64 не Copy и repeat syntax `[AtomicU64::new(0); N]` запрещён.
    [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ]
};

/// Hook call counters. AtomicU64 — lock-free per-cycle increment.
static HOOK_CALLS: AtomicU64 = AtomicU64::new(0);
static HOOK_NOOP: AtomicU64 = AtomicU64::new(0); // mode=sync
static HOOK_EVENT: AtomicU64 = AtomicU64::new(0); // mode=event
static HOOK_SHADOW: AtomicU64 = AtomicU64::new(0); // mode=shadow
static HOOK_FIRST_FIRE_ANNOUNCED: AtomicUsize = AtomicUsize::new(0);

/// Main hook entry — called from Organism::run_cycle every cycle.
/// MVP behaviour: increments counters, optionally enqueues synthetic
/// CognitiveStateDelta event (mode=event/shadow), runs dispatch_cycle с
/// no-op handler. Identity invariant validated on first fire.
pub fn tick_dispatch_hook(cycle: usize) {
    HOOK_CALLS.fetch_add(1, Ordering::Relaxed);
    let mode = DispatchMode::from_env();

    match mode {
        DispatchMode::Sync => {
            HOOK_NOOP.fetch_add(1, Ordering::Relaxed);
            return;
        }
        DispatchMode::Event => {
            HOOK_EVENT.fetch_add(1, Ordering::Relaxed);
        }
        DispatchMode::Shadow => {
            HOOK_SHADOW.fetch_add(1, Ordering::Relaxed);
        }
    }

    let dispatcher_mutex = DISPATCHER.get_or_init(|| {
        let dispatcher = EventDrivenDispatcher::new();
        // K-laws hard invariant — abort process if missing (would mean
        // SubscriberMap default не имеет ActionProposal → Conscience).
        assert!(
            dispatcher.k_laws_invariant_holds(),
            "[EVENT-DISPATCH-HOOK] FATAL: K-laws invariant violated в default SubscriberMap"
        );
        eprintln!(
            "[EVENT-DISPATCH-HOOK] initialized — mode={} K-laws-invariant=OK",
            mode.label()
        );
        std::sync::Mutex::new(dispatcher)
    });

    // Emit periodic PerformanceTelemetry every 100 cycles.
    // Real triggered events (EurekaCascade, CognitiveStateDelta, PainEvent)
    // pushed via emit_*() helpers — they уже в queue before this dispatch call.
    //
    // QW2 fix: try_lock — periodic telemetry NOT critical, skip on contention.
    if cycle % 100 == 0 && cycle > 0 {
        if let Ok(mut dispatcher) = dispatcher_mutex.try_lock() {
            let _ = dispatcher.enqueue(
                PolarisEventKind::PerformanceTelemetry {
                    snapshot: format!("cycle_{}", cycle),
                    value: cycle as f32,
                },
                cycle,
            );
        }
    }

    // Sprint #72 Step 5 Фаза 1A — speedup potential measurement.
    // Compute how many modules WOULD activate в event mode this cycle (vs все
    // 9 в sync mode). Log every 1000 cycles. Read-only — substrate behaviour
    // unchanged. Data guides Phase 1A actual gating decisions per module.
    //
    // QW2 fix: try_lock — read-only diagnostic, skip if contended.
    if cycle % 1000 == 0 && cycle > 0 {
        if let Ok(d) = dispatcher_mutex.try_lock() {
            let pending_count = d.pending();
            let total_modules = ModuleId::all().len();
            // Estimate активных modules: based on lifetime per-module activations.
            // Если module имеет lifetime_activations > 0 → она WOULD activate eventually
            // в event mode. Это **lifetime** count, не per-cycle, но даёт baseline ratio.
            let active_module_count = ModuleId::all()
                .iter()
                .filter(|m| d.lifetime_activations(**m) > 0)
                .count();
            let skip_potential = if total_modules > 0 {
                100.0 * (1.0 - (active_module_count as f32 / total_modules as f32))
            } else {
                0.0
            };
            eprintln!(
                "[PHASE-1A-MEASURE] cycle={} mode={} active_modules={}/{} skip_potential={:.0}% pending_events={}",
                cycle,
                mode.label(),
                active_module_count,
                total_modules,
                skip_potential,
                pending_count
            );
        }
    }

    // Drain queue every cycle (cheap if empty). Handler counts per-module
    // activations + records dormancy state — shadow validation.
    if let Ok(mut dispatcher) = dispatcher_mutex.lock() {
        let summary: DispatchSummary = dispatcher.dispatch_cycle(|module, _event| {
            // Shadow handler: increments per-module counter + records activation
            // в dormancy tracker. К-laws preservation: even though we don't yet
            // invoke Conscience method, sync path still does. Event handler
            // tracks routing для future replacement validation.
            // QW2 fix: lock-free atomic fetch_add instead of mutex.lock + HashMap.entry.
            MODULE_COUNTERS[module.to_index()].fetch_add(1, Ordering::Relaxed);

            // Sprint #72 Step 4 — record activation в dormancy tracker.
            crate::module_dormancy_singleton::record_activation(module, cycle as u64);

            if HOOK_FIRST_FIRE_ANNOUNCED.swap(1, Ordering::Relaxed) == 0 {
                eprintln!(
                    "[EVENT-DISPATCH-HOOK] FIRST-FIRE — module={:?} at cycle {} (shadow mode counter)",
                    module, cycle
                );
            }
            Ok(())
        });

        // Sprint #72 Step 4 — tick dormancy state machine periodically.
        // Heavy lock contention если бы tick-али every cycle, поэтому every 50.
        if cycle % 50 == 0 && cycle > 0 {
            let transitions = crate::module_dormancy_singleton::tick(cycle as u64);
            // Log non-trivial transitions (Drowsy+ только).
            for (module, stage) in transitions.iter() {
                if stage.tier() >= 2 {
                    eprintln!(
                        "[DORMANCY] cycle={} module={:?} → {} (К-laws-ok={})",
                        cycle,
                        module,
                        stage.label(),
                        crate::module_dormancy_singleton::k_laws_invariant_holds()
                    );
                }
            }
        }

        // Manifest every 1000 cycles с per-module counter snapshot.
        if cycle % 1000 == 0 && cycle > 0 && summary.events_processed > 0 {
            eprintln!(
                "[EVENT-DISPATCH-HOOK] cycle={} mode={} {} counters={} dormancy={}",
                cycle,
                mode.label(),
                summary.manifest(),
                module_counter_snapshot(),
                crate::module_dormancy_singleton::manifest()
            );
        }
    }
}

/// Emit EurekaCascade event для dispatch routing. Called from lifecycle's
/// eureka detection block. Default sync mode — event queued but handler
/// никогда не runs (mode=sync skip dispatcher).
pub fn emit_eureka(cycle: usize, score: f32) {
    if DispatchMode::from_env() == DispatchMode::Sync {
        return;
    }
    if let Some(dispatcher_mutex) = DISPATCHER.get() {
        if let Ok(mut d) = dispatcher_mutex.lock() {
            let _ = d.enqueue(PolarisEventKind::EurekaCascade { score }, cycle);
        }
    }
}

/// Emit CognitiveStateDelta event. Called когда NCA layer activation L2
/// changes significantly OR brain growth happens (HAP-FORCE = major delta).
pub fn emit_cognitive_delta(cycle: usize, magnitude: f32, layer: usize) {
    if DispatchMode::from_env() == DispatchMode::Sync {
        return;
    }
    if let Some(dispatcher_mutex) = DISPATCHER.get() {
        if let Ok(mut d) = dispatcher_mutex.lock() {
            let _ = d.enqueue(
                PolarisEventKind::CognitiveStateDelta { magnitude, layer },
                cycle,
            );
        }
    }
}

/// Emit PainEvent. Called when cortisol bump exceeds threshold.
pub fn emit_pain(cycle: usize, cortisol_delta: f32) {
    if DispatchMode::from_env() == DispatchMode::Sync {
        return;
    }
    if let Some(dispatcher_mutex) = DISPATCHER.get() {
        if let Ok(mut d) = dispatcher_mutex.lock() {
            let _ = d.enqueue(PolarisEventKind::PainEvent { cortisol_delta }, cycle);
        }
    }
}

/// Snapshot per-module counter map as human-readable string.
///
/// QW2 fix: now reads AtomicU64 array — lock-free, always succeeds.
pub fn module_counter_snapshot() -> String {
    let mut entries: Vec<(ModuleId, u64)> = (0..ModuleId::N_MODULES)
        .filter_map(|i| {
            ModuleId::from_index(i).map(|m| (m, MODULE_COUNTERS[i].load(Ordering::Relaxed)))
        })
        .collect();
    entries.sort_by_key(|(_, v)| std::cmp::Reverse(*v));
    let s: Vec<String> = entries
        .iter()
        .map(|(m, v)| format!("{}={}", m.name(), v))
        .collect();
    format!("[{}]", s.join(" "))
}

/// Diagnostic: counter snapshot для logs / tests.
pub fn hook_telemetry() -> HookTelemetry {
    HookTelemetry {
        total_calls: HOOK_CALLS.load(Ordering::Relaxed),
        sync_noops: HOOK_NOOP.load(Ordering::Relaxed),
        event_calls: HOOK_EVENT.load(Ordering::Relaxed),
        shadow_calls: HOOK_SHADOW.load(Ordering::Relaxed),
        dispatcher_initialized: DISPATCHER.get().is_some(),
    }
}

#[derive(Debug, Clone)]
pub struct HookTelemetry {
    pub total_calls: u64,
    pub sync_noops: u64,
    pub event_calls: u64,
    pub shadow_calls: u64,
    pub dispatcher_initialized: bool,
}

impl HookTelemetry {
    pub fn manifest(&self) -> String {
        format!(
            "EVENT-DISPATCH-HOOK total={} sync={} event={} shadow={} initialized={}",
            self.total_calls,
            self.sync_noops,
            self.event_calls,
            self.shadow_calls,
            self.dispatcher_initialized
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_mode_default_sync() {
        std::env::remove_var("POLARIS_DISPATCH_MODE");
        // Cannot reliably test через env (parallel test threads), but
        // verify pure function behaviour:
        assert_eq!(DispatchMode::Sync.label(), "sync");
        assert_eq!(DispatchMode::Event.label(), "event");
        assert_eq!(DispatchMode::Shadow.label(), "shadow");
    }

    #[test]
    fn dispatch_mode_labels_distinct() {
        let modes = [
            DispatchMode::Sync,
            DispatchMode::Event,
            DispatchMode::Shadow,
        ];
        let mut labels: Vec<&str> = modes.iter().map(|m| m.label()).collect();
        labels.sort();
        labels.dedup();
        assert_eq!(labels.len(), 3);
    }

    #[test]
    fn hook_telemetry_has_manifest() {
        let t = HookTelemetry {
            total_calls: 100,
            sync_noops: 95,
            event_calls: 5,
            shadow_calls: 0,
            dispatcher_initialized: true,
        };
        let m = t.manifest();
        assert!(m.contains("EVENT-DISPATCH-HOOK"));
        assert!(m.contains("total=100"));
    }

    // Note: integration test для tick_dispatch_hook tricky потому что
    // он использует global state (DISPATCHER OnceLock). Production validation
    // через actual substrate run + log scan на "[EVENT-DISPATCH-HOOK]" markers.
}
