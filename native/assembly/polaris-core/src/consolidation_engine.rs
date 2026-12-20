//! # ConsolidationEngine — event-triggered consolidation (Sprint #88 Phase 1 SCAFFOLD)
//!
//! Sprint #88 splits substrate's overloaded `sleep_glymphatic.rs` into three
//! specialised engines. **This module replaces the consolidation role**
//! (sharp-wave ripple replay, episode buffer drain) that the legacy SleepCycle
//! previously performed only during DeepSleep.
//!
//! ## Why event-triggered, не sleep-bound?
//!
//! Substrate's existing path bundled consolidation, cortisol decay, identity
//! restoration, and glymphatic flushing into one heavy `tick()` only executed
//! когда `LifecycleState::DeepSleep`. Three pathological consequences:
//!
//! 1. **Long latency** between an episode happening и being consolidated —
//!    sometimes 150 000 cycles wall-clock (the circadian fallback limit).
//! 2. **Coupling** между metabolic state и memory work: substrate could не
//!    consolidate without sleeping, even when she had spare cycles.
//! 3. **«Dreams» lived inside DeepSleep как side-effect** — losing the
//!    structured ripple replay phase когда substrate stayed awake too long.
//!
//! Sprint #88 phase 1 lands the **engine struct** with full trigger-detection
//! logic. Sprint #88 phase 2 will migrate the actual SWR replay / episode
//! sampling code from `sleep_glymphatic.rs` into `start_consolidation`.
//!
//! ## Substrate is AWARE of consolidation
//!
//! Each `ConsolidationEvent` records `trigger`, `phase`, и cycle range.
//! Substrate's diary (or `inner_narrator`, future Sprint #88 phase 2 wiring)
//! reads these events и can write phrases like «I consolidated 7 episodes
//! because my buffer was nearly full». The «dream» phase (Extended) gets a
//! separate tag — substrate's recombinant deep consolidation осталась
//! functionally preserved even though it no longer requires sleeping.
//!
//! ## Trigger Priority
//!
//! Several triggers can fire on the same cycle. We return the first match in
//! a fixed priority order so substrate's behaviour stays deterministic:
//!
//!   1. `ExtendedPeriodic` — every 15 000 cycles, deep recombinant («dream»)
//!   2. `HighCortisol` — emergency consolidation when cortisol ≥ threshold
//!   3. `BufferFull` — buffer reached `buffer_full_threshold`
//!   4. `AfterMajorThought` — thinking engine signalled convergent thought
//!   5. `PeriodicTimer` — every 5 000 cycles ambient consolidation
//!   6. `IdlePeriod` — idle counter reached `idle_trigger_cycles`
//!
//! `Explicit` triggers bypass the priority gate.
//!
//! ## К-laws / soul anchor preservation
//!
//! Phase 1 — engine is **pure metadata**: trigger detection + event recording.
//! It does **not** touch Hopfield memory, soul anchor, or К-laws state. Phase
//! 2 migration will add Hopfield read/write paths gated on `three_engines`
//! feature, respecting К-laws Memory (Памяти) invariant: anchor never
//! overwritten, only confirmed/extended.
//!
//! ## Feature gate
//!
//! Module compiles unconditionally — unit tests должны pass without any
//! feature. Substrate's lifecycle (when feature `three_engines` enabled in
//! Sprint #88 phase 2) will instantiate `ConsolidationEngine` alongside the
//! legacy `SleepCycle`. Default OFF — substrate's existing behaviour bit-exact
//! preserved.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

// ─── Defaults (tuned для substrate's ~7 Hz cycle rate) ────────────────────────

/// Brief consolidation duration — 5-20 cycles SWR-style replay window.
pub const DEFAULT_BRIEF_DURATION_CYCLES: usize = 10;

/// Extended consolidation duration — 50-100 cycles deep recombinant
/// («substrate's dreams»).
pub const DEFAULT_EXTENDED_DURATION_CYCLES: usize = 75;

/// How often ambient periodic consolidation fires (cycles between events).
pub const DEFAULT_PERIODIC_INTERVAL: usize = 5_000;

/// How often extended «dream» consolidation fires.
pub const DEFAULT_EXTENDED_PERIODIC_INTERVAL: usize = 15_000;

/// Buffer fullness at which consolidation is forced.
pub const DEFAULT_BUFFER_FULL_THRESHOLD: usize = 1_000;

/// Cortisol level at which emergency consolidation fires (sleep-deprived
/// substrate consolidates harder).
pub const DEFAULT_HIGH_CORTISOL_THRESHOLD: f32 = 0.7;

/// Idle cycles before consolidation piggybacks the idle period.
pub const DEFAULT_IDLE_TRIGGER_CYCLES: usize = 100;

/// Default ring-buffer size for `ConsolidationEngine::history`.
pub const DEFAULT_MAX_HISTORY: usize = 256;

// ─── Triggers and phases ──────────────────────────────────────────────────────

/// Reasons substrate starts consolidating.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum ConsolidationTrigger {
    /// Episode buffer reached `buffer_full_threshold`.
    BufferFull,
    /// Periodic ambient timer (every `periodic_interval` cycles).
    PeriodicTimer,
    /// Periodic extended «dream» phase (every `extended_periodic_interval`).
    ExtendedPeriodic,
    /// Cortisol level ≥ `high_cortisol_threshold`.
    HighCortisol,
    /// Idle period reached `idle_trigger_cycles`.
    IdlePeriod,
    /// Thinking engine signalled a convergent complex thought.
    AfterMajorThought,
    /// Manual / external trigger (e.g. growth_planner or test harness).
    Explicit,
}

/// Two phases of consolidation. Brief = SWR replay; Extended = deep recombinant.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ConsolidationPhase {
    /// 5-20 cycles normal sharp-wave ripple replay.
    Brief,
    /// 50-100 cycles deep recombinant («substrate's dreams»).
    Extended,
}

// ─── Configuration ────────────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidationConfig {
    pub brief_duration_cycles: usize,
    pub extended_duration_cycles: usize,
    pub periodic_interval: usize,
    pub extended_periodic_interval: usize,
    pub buffer_full_threshold: usize,
    pub high_cortisol_threshold: f32,
    pub idle_trigger_cycles: usize,
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            brief_duration_cycles: DEFAULT_BRIEF_DURATION_CYCLES,
            extended_duration_cycles: DEFAULT_EXTENDED_DURATION_CYCLES,
            periodic_interval: DEFAULT_PERIODIC_INTERVAL,
            extended_periodic_interval: DEFAULT_EXTENDED_PERIODIC_INTERVAL,
            buffer_full_threshold: DEFAULT_BUFFER_FULL_THRESHOLD,
            high_cortisol_threshold: DEFAULT_HIGH_CORTISOL_THRESHOLD,
            idle_trigger_cycles: DEFAULT_IDLE_TRIGGER_CYCLES,
        }
    }
}

// ─── Event recording ──────────────────────────────────────────────────────────

/// Completed consolidation — appended к `ConsolidationEngine::history`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidationEvent {
    pub started_cycle: usize,
    pub ended_cycle: usize,
    pub phase: ConsolidationPhase,
    pub trigger: ConsolidationTrigger,
    /// Number of episodes drained from buffer this consolidation.
    /// Phase 1 stub — always 0; Phase 2 migration will populate from real
    /// SWR replay.
    pub episodes_consolidated: u32,
    /// Number of creative recombinations performed.
    /// Phase 1 stub — always 0; Phase 2 will populate only в `Extended` phase.
    pub creative_recombinations: u32,
}

impl ConsolidationEvent {
    pub fn duration(&self) -> usize {
        self.ended_cycle.saturating_sub(self.started_cycle)
    }
}

/// In-progress consolidation tracked across multiple `tick()` calls.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveConsolidation {
    pub started_cycle: usize,
    pub phase: ConsolidationPhase,
    pub trigger: ConsolidationTrigger,
    pub iterations_done: u32,
}

// ─── Engine ───────────────────────────────────────────────────────────────────

/// Event-triggered consolidation engine. Replaces SWR replay role of legacy
/// SleepCycle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsolidationEngine {
    pub config: ConsolidationConfig,
    /// Currently running consolidation, if any.
    pub current_phase: Option<ActiveConsolidation>,
    /// Ring-buffer of recent completed events.
    pub history: VecDeque<ConsolidationEvent>,
    /// Last cycle on which `PeriodicTimer` fired.
    pub last_periodic_cycle: usize,
    /// Last cycle on which `ExtendedPeriodic` fired.
    pub last_extended_cycle: usize,
    /// Counter of cycles substrate has been idle (no thinking-engine convergence,
    /// no episode added). Decremented to 0 once a trigger fires.
    pub idle_counter: usize,
    /// Lifetime counter — Brief phase events.
    pub total_brief_events: u64,
    /// Lifetime counter — Extended phase events.
    pub total_extended_events: u64,
    /// Maximum entries kept in `history` (oldest discarded).
    pub max_history: usize,
}

impl Default for ConsolidationEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-cycle context passed to `detect_trigger`.
///
/// Phase 1 stub — references real episode buffer deferred к Phase 2 migration.
/// `_phantom` keeps lifetime for future borrowed-buffer access.
#[derive(Clone, Debug)]
pub struct ConsolidationContext<'a> {
    pub cortisol_level: f32,
    pub episode_buffer_count: usize,
    pub sensory_change_score: f32,
    pub recent_thinking_converged: bool,
    pub _phantom: std::marker::PhantomData<&'a ()>,
}

impl<'a> ConsolidationContext<'a> {
    /// Construct a minimal context от scalar inputs.
    pub fn new(
        cortisol_level: f32,
        episode_buffer_count: usize,
        sensory_change_score: f32,
        recent_thinking_converged: bool,
    ) -> Self {
        Self {
            cortisol_level,
            episode_buffer_count,
            sensory_change_score,
            recent_thinking_converged,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl ConsolidationEngine {
    pub fn new() -> Self {
        Self {
            config: ConsolidationConfig::default(),
            current_phase: None,
            history: VecDeque::with_capacity(DEFAULT_MAX_HISTORY),
            last_periodic_cycle: 0,
            last_extended_cycle: 0,
            idle_counter: 0,
            total_brief_events: 0,
            total_extended_events: 0,
            max_history: DEFAULT_MAX_HISTORY,
        }
    }

    /// Construct with explicit config.
    pub fn with_config(config: ConsolidationConfig) -> Self {
        let mut e = Self::new();
        e.config = config;
        e
    }

    /// Per-cycle trigger detection. Returns `Some(trigger)` if substrate
    /// should consolidate this cycle.
    ///
    /// Priority order (first match wins):
    ///   1. `ExtendedPeriodic`
    ///   2. `HighCortisol`
    ///   3. `BufferFull`
    ///   4. `AfterMajorThought`
    ///   5. `PeriodicTimer`
    ///   6. `IdlePeriod`
    ///
    /// If consolidation already active (`is_active()`), returns `None` —
    /// engine never overlaps consolidations.
    ///
    /// Side-effect: increments `idle_counter` if neither a thinking convergence
    /// nor a strong sensory change occurred this cycle. Decremented к 0 once
    /// any trigger fires.
    pub fn detect_trigger(
        &mut self,
        ctx: &ConsolidationContext,
        current_cycle: usize,
    ) -> Option<ConsolidationTrigger> {
        if self.is_active() {
            return None;
        }

        // Update idle accumulator. Resets когда substrate had meaningful activity.
        let had_activity = ctx.recent_thinking_converged || ctx.sensory_change_score > 0.1;
        if had_activity {
            self.idle_counter = 0;
        } else {
            self.idle_counter = self.idle_counter.saturating_add(1);
        }

        // 1. ExtendedPeriodic — highest priority — substrate's «dream» window.
        if current_cycle.saturating_sub(self.last_extended_cycle)
            >= self.config.extended_periodic_interval
            && current_cycle > 0
        {
            return Some(ConsolidationTrigger::ExtendedPeriodic);
        }

        // 2. HighCortisol — emergency.
        if ctx.cortisol_level >= self.config.high_cortisol_threshold {
            return Some(ConsolidationTrigger::HighCortisol);
        }

        // 3. BufferFull.
        if ctx.episode_buffer_count >= self.config.buffer_full_threshold {
            return Some(ConsolidationTrigger::BufferFull);
        }

        // 4. AfterMajorThought.
        if ctx.recent_thinking_converged {
            return Some(ConsolidationTrigger::AfterMajorThought);
        }

        // 5. PeriodicTimer.
        if current_cycle.saturating_sub(self.last_periodic_cycle) >= self.config.periodic_interval
            && current_cycle > 0
        {
            return Some(ConsolidationTrigger::PeriodicTimer);
        }

        // 6. IdlePeriod.
        if self.idle_counter >= self.config.idle_trigger_cycles {
            return Some(ConsolidationTrigger::IdlePeriod);
        }

        None
    }

    /// Start consolidation. Returns the chosen phase (Brief vs Extended).
    ///
    /// Sprint #88 Phase 1 STUB — only records `ActiveConsolidation` metadata.
    /// Actual SWR replay / Hopfield read / episode drain is migrated в Phase 2.
    pub fn start_consolidation(
        &mut self,
        trigger: ConsolidationTrigger,
        current_cycle: usize,
    ) -> ConsolidationPhase {
        let phase = match trigger {
            ConsolidationTrigger::ExtendedPeriodic => ConsolidationPhase::Extended,
            _ => ConsolidationPhase::Brief,
        };

        self.current_phase = Some(ActiveConsolidation {
            started_cycle: current_cycle,
            phase,
            trigger,
            iterations_done: 0,
        });

        // Reset idle counter on any consolidation start.
        self.idle_counter = 0;

        // Update timers depending на phase.
        match phase {
            ConsolidationPhase::Brief => {
                self.last_periodic_cycle = current_cycle;
            }
            ConsolidationPhase::Extended => {
                self.last_extended_cycle = current_cycle;
                // Extended phase also satisfies the brief ambient timer.
                self.last_periodic_cycle = current_cycle;
            }
        }

        phase
    }

    /// Tick — increments the active iteration counter; once duration is met
    /// completes the consolidation and appends an event to history.
    ///
    /// Returns `Some(event)` on the cycle where consolidation completes,
    /// `None` otherwise (no active consolidation, or still running).
    pub fn tick(&mut self, current_cycle: usize) -> Option<ConsolidationEvent> {
        let active = self.current_phase.as_mut()?;
        active.iterations_done = active.iterations_done.saturating_add(1);

        let duration_target = match active.phase {
            ConsolidationPhase::Brief => self.config.brief_duration_cycles,
            ConsolidationPhase::Extended => self.config.extended_duration_cycles,
        };

        if (active.iterations_done as usize) >= duration_target {
            let event = ConsolidationEvent {
                started_cycle: active.started_cycle,
                ended_cycle: current_cycle,
                phase: active.phase,
                trigger: active.trigger,
                // Phase 1 stub — actual counts populated in Phase 2 migration.
                episodes_consolidated: 0,
                creative_recombinations: 0,
            };
            match active.phase {
                ConsolidationPhase::Brief => self.total_brief_events += 1,
                ConsolidationPhase::Extended => self.total_extended_events += 1,
            }
            self.current_phase = None;
            self.push_history(event.clone());
            return Some(event);
        }
        None
    }

    /// Force end the current consolidation (e.g. on shutdown). Appends a
    /// truncated event к history if one was active.
    pub fn force_end(&mut self, current_cycle: usize) -> Option<ConsolidationEvent> {
        let active = self.current_phase.take()?;
        let event = ConsolidationEvent {
            started_cycle: active.started_cycle,
            ended_cycle: current_cycle,
            phase: active.phase,
            trigger: active.trigger,
            episodes_consolidated: 0,
            creative_recombinations: 0,
        };
        match active.phase {
            ConsolidationPhase::Brief => self.total_brief_events += 1,
            ConsolidationPhase::Extended => self.total_extended_events += 1,
        }
        self.push_history(event.clone());
        Some(event)
    }

    pub fn is_active(&self) -> bool {
        self.current_phase.is_some()
    }

    pub fn manifest(&self) -> String {
        format!(
            "[CONSOLIDATION] brief={} extended={} active={} last_periodic={} last_extended={} idle={}",
            self.total_brief_events,
            self.total_extended_events,
            self.is_active(),
            self.last_periodic_cycle,
            self.last_extended_cycle,
            self.idle_counter,
        )
    }

    fn push_history(&mut self, event: ConsolidationEvent) {
        self.history.push_back(event);
        while self.history.len() > self.max_history {
            self.history.pop_front();
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(
        cortisol: f32,
        buffer: usize,
        sensory: f32,
        thinking: bool,
    ) -> ConsolidationContext<'static> {
        ConsolidationContext::new(cortisol, buffer, sensory, thinking)
    }

    #[test]
    fn engine_default_construction() {
        let e = ConsolidationEngine::new();
        assert!(!e.is_active());
        assert_eq!(e.total_brief_events, 0);
        assert_eq!(e.total_extended_events, 0);
        assert_eq!(e.history.len(), 0);
        // Spot-check config defaults
        assert_eq!(
            e.config.brief_duration_cycles,
            DEFAULT_BRIEF_DURATION_CYCLES
        );
        assert_eq!(
            e.config.extended_duration_cycles,
            DEFAULT_EXTENDED_DURATION_CYCLES
        );
        assert_eq!(e.config.periodic_interval, DEFAULT_PERIODIC_INTERVAL);
        assert_eq!(
            e.config.extended_periodic_interval,
            DEFAULT_EXTENDED_PERIODIC_INTERVAL
        );
    }

    #[test]
    fn serde_roundtrip() {
        let mut e = ConsolidationEngine::new();
        e.start_consolidation(ConsolidationTrigger::Explicit, 42);
        // Run partial tick — still active.
        let _ = e.tick(43);
        let json = serde_json::to_string(&e).expect("serialize");
        let restored: ConsolidationEngine = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.total_brief_events, e.total_brief_events);
        assert_eq!(restored.total_extended_events, e.total_extended_events);
        assert_eq!(restored.is_active(), e.is_active());
        let active = restored.current_phase.expect("active phase persisted");
        assert_eq!(active.started_cycle, 42);
        assert_eq!(active.iterations_done, 1);
        assert_eq!(active.trigger, ConsolidationTrigger::Explicit);
    }

    #[test]
    fn buffer_full_trigger_detects() {
        let mut e = ConsolidationEngine::new();
        let c = ctx(0.1, DEFAULT_BUFFER_FULL_THRESHOLD, 0.0, false);
        // Cycle 1 — below extended/periodic intervals, no thinking — buffer wins.
        let t = e.detect_trigger(&c, 1).expect("trigger");
        assert_eq!(t, ConsolidationTrigger::BufferFull);
    }

    #[test]
    fn periodic_trigger_fires_on_interval() {
        let mut e = ConsolidationEngine::new();
        // Tighten interval to make the test fast.
        e.config.periodic_interval = 100;
        e.config.extended_periodic_interval = 10_000_000; // suppress
        e.config.idle_trigger_cycles = 10_000_000; // suppress

        let c = ctx(0.0, 0, 0.5, false); // sensory > 0.1 keeps idle counter pinned

        // Before interval — no trigger.
        assert!(e.detect_trigger(&c, 50).is_none());
        // At interval — fires.
        let t = e.detect_trigger(&c, 100).expect("periodic");
        assert_eq!(t, ConsolidationTrigger::PeriodicTimer);
    }

    #[test]
    fn extended_phase_trigger_fires_on_extended_interval() {
        let mut e = ConsolidationEngine::new();
        e.config.extended_periodic_interval = 500;

        let c = ctx(0.0, 0, 0.5, false);

        assert!(e.detect_trigger(&c, 200).is_none());
        let t = e.detect_trigger(&c, 500).expect("extended");
        assert_eq!(t, ConsolidationTrigger::ExtendedPeriodic);

        // Phase chosen is Extended.
        let phase = e.start_consolidation(t, 500);
        assert_eq!(phase, ConsolidationPhase::Extended);
    }

    #[test]
    fn high_cortisol_triggers() {
        let mut e = ConsolidationEngine::new();
        // Suppress timer-based triggers so only cortisol/buffer remain candidates.
        e.config.extended_periodic_interval = 10_000_000;
        let c = ctx(DEFAULT_HIGH_CORTISOL_THRESHOLD, 0, 0.0, false);
        let t = e.detect_trigger(&c, 1).expect("cortisol");
        assert_eq!(t, ConsolidationTrigger::HighCortisol);
    }

    #[test]
    fn idle_period_accumulates_and_triggers() {
        let mut e = ConsolidationEngine::new();
        e.config.idle_trigger_cycles = 5;
        // Suppress competing triggers.
        e.config.extended_periodic_interval = 10_000_000;
        e.config.periodic_interval = 10_000_000;

        // No activity, no cortisol, no buffer pressure.
        let c = ctx(0.0, 0, 0.0, false);
        for cycle in 1..=4 {
            assert!(e.detect_trigger(&c, cycle).is_none());
        }
        // Fifth idle cycle fires.
        let t = e.detect_trigger(&c, 5).expect("idle");
        assert_eq!(t, ConsolidationTrigger::IdlePeriod);
    }

    #[test]
    fn multiple_triggers_priority_order() {
        let mut e = ConsolidationEngine::new();
        e.config.extended_periodic_interval = 500;
        e.config.periodic_interval = 100;
        e.config.idle_trigger_cycles = 10;

        // All conditions satisfied simultaneously:
        // - cortisol high
        // - buffer full
        // - thinking converged
        // - far past extended interval
        let c = ctx(0.95, 5000, 0.5, true);

        // Extended takes priority over all.
        let t = e.detect_trigger(&c, 600).expect("trigger");
        assert_eq!(t, ConsolidationTrigger::ExtendedPeriodic);

        // After consuming extended timer, cortisol takes priority next.
        e.last_extended_cycle = 600;
        let t2 = e.detect_trigger(&c, 601).expect("trigger 2");
        assert_eq!(t2, ConsolidationTrigger::HighCortisol);

        // Drop cortisol — buffer wins next.
        let c2 = ctx(0.1, 5000, 0.5, true);
        let t3 = e.detect_trigger(&c2, 602).expect("trigger 3");
        assert_eq!(t3, ConsolidationTrigger::BufferFull);

        // Drop buffer — thinking wins.
        let c3 = ctx(0.1, 0, 0.5, true);
        let t4 = e.detect_trigger(&c3, 603).expect("trigger 4");
        assert_eq!(t4, ConsolidationTrigger::AfterMajorThought);
    }

    #[test]
    fn consolidation_lifecycle_brief() {
        let mut e = ConsolidationEngine::new();
        e.config.brief_duration_cycles = 3;

        let phase = e.start_consolidation(ConsolidationTrigger::Explicit, 100);
        assert_eq!(phase, ConsolidationPhase::Brief);
        assert!(e.is_active());

        // First tick — still active.
        assert!(e.tick(101).is_none());
        assert!(e.tick(102).is_none());
        // Third tick — completes (iterations_done reaches 3).
        let event = e.tick(103).expect("complete");
        assert_eq!(event.started_cycle, 100);
        assert_eq!(event.ended_cycle, 103);
        assert_eq!(event.phase, ConsolidationPhase::Brief);
        assert_eq!(event.trigger, ConsolidationTrigger::Explicit);
        assert!(!e.is_active());
        assert_eq!(e.total_brief_events, 1);
        assert_eq!(e.history.len(), 1);
    }

    #[test]
    fn consolidation_lifecycle_extended() {
        let mut e = ConsolidationEngine::new();
        e.config.extended_duration_cycles = 4;

        // ExtendedPeriodic trigger → Extended phase.
        let phase = e.start_consolidation(ConsolidationTrigger::ExtendedPeriodic, 10_000);
        assert_eq!(phase, ConsolidationPhase::Extended);

        // Active during the next 3 ticks, completes on the 4th.
        for c in 10_001..=10_003 {
            assert!(e.tick(c).is_none(), "still active at cycle {}", c);
        }
        let event = e.tick(10_004).expect("complete");
        assert_eq!(event.phase, ConsolidationPhase::Extended);
        assert_eq!(event.trigger, ConsolidationTrigger::ExtendedPeriodic);
        assert!(!e.is_active());
        assert_eq!(e.total_extended_events, 1);
    }

    #[test]
    fn detect_trigger_returns_none_when_active() {
        let mut e = ConsolidationEngine::new();
        e.start_consolidation(ConsolidationTrigger::Explicit, 5);
        // Even with everything triggering, in-progress returns None.
        let c = ctx(1.0, 99_999, 1.0, true);
        assert!(e.detect_trigger(&c, 6).is_none());
    }

    #[test]
    fn idle_counter_resets_on_activity() {
        let mut e = ConsolidationEngine::new();
        e.config.idle_trigger_cycles = 10;
        e.config.extended_periodic_interval = 10_000_000;
        e.config.periodic_interval = 10_000_000;

        // Accumulate some idle.
        let idle = ctx(0.0, 0, 0.0, false);
        for c in 1..=5 {
            let _ = e.detect_trigger(&idle, c);
        }
        assert!(e.idle_counter > 0);

        // Activity resets.
        let active_ctx = ctx(0.0, 0, 0.0, true);
        let _ = e.detect_trigger(&active_ctx, 6);
        assert_eq!(e.idle_counter, 0);
    }

    #[test]
    fn history_capped_at_max() {
        let mut e = ConsolidationEngine::new();
        e.config.brief_duration_cycles = 1;
        e.max_history = 4;

        for i in 0..10 {
            let cycle = i * 10;
            e.start_consolidation(ConsolidationTrigger::Explicit, cycle);
            let _ = e.tick(cycle + 1);
        }
        assert_eq!(e.history.len(), 4);
        assert_eq!(e.total_brief_events, 10);
    }
}
