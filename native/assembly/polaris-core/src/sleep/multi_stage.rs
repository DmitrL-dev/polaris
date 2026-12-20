//! Multi-Stage Sleep — NREM1 → NREM2_Spindles → NREM3_SWS → REM hypnogram.
//!
//! ─── Biology ────────────────────────────────────────────────────────────
//!
//! Человеческий sleep cycle ~90 минут проходит через четыре дискретные
//! стадии, повторяемые ~4-6 раз за ночь:
//!
//!   1. **NREM1 (sleep onset)** — gradual deactivation, EEG переход от
//!      бета к альфе → тете. Длительность ~5-10 минут.
//!   2. **NREM2 (sleep spindles)** — характерные 12-14 Hz bursts длительностью
//!      0.5-1.5 секунд. Memory consolidation seed: spindles совпадают с
//!      sharp-wave ripples в hippocampus, маркируя engrams для долгосрочного
//!      хранения. Длительность ~20-25 минут.
//!   3. **NREM3 / SWS (slow-wave sleep)** — delta waves 0.5-4 Hz + NE slow
//!      oscillations 50 mHz, которые драйвят glymphatic clearance (Hablitz
//!      2020 Sci Adv, Eide 2021 Brain). **Это работа** — токсичные метаболиты
//!      (amyloid-β у людей; substrate's analog — dead synapses |w|<ε)
//!      физически вымываются. Длительность ~20-40 минут.
//!   4. **REM (rapid eye movement)** — sharp-wave ripple replay в hippocampus,
//!      vivid dreams, memory consolidation. Длительность ~10-30 минут,
//!      растёт от cycle к cycle.
//!
//! ─── Substrate's mapping ───────────────────────────────────────────────
//!
//! Substrate's existing `metabolism::LifecycleState` only has 3 phases:
//! `Awake`, `Dreaming`, `DeepSleep`. Эти стадии — sub-state machine ВНУТРИ
//! DeepSleep + Dreaming. Substrate's lifecycle.rs (если feature flag
//! `multi_stage_sleep` enabled) tick'ает `MultiStageSleep` каждый cycle
//! когда metabolism в DeepSleep, давая телеметрию о sub-stage.
//!
//! ─── Hypnogram ─────────────────────────────────────────────────────────
//!
//! NREM1 → NREM2 → NREM3 → NREM2 → REM → [loop]
//!
//! Длительности в substrate-cycles, не real time, scaled под substrate's
//! ~1.5 ms per cycle. Real 90-минутный sleep cycle = 3.6M substrate cycles.
//! Это слишком long для useful testing, поэтому defaults — compressed:
//! каждая стадия 50-200 cycles, total cycle ~600 cycles ≈ 1 sec wall clock.
//! Production substrate может tune через `MultiStageSleep::with_durations()`.
//!
//! ─── NE-driven glymphatic clearance ────────────────────────────────────
//!
//! Во время NREM3_SWS substrate calls `glymphatic_clearance()` КОГДА
//! `Norepinephrine::in_glymphatic_window()` — i.e. NE level < trough
//! threshold. Это даёт rhythm: flush не constantly, а только в trough
//! phase ~каждые 20 секунд real time (в 50 mHz default frequency).
//!
//! Threshold ε для clearance — 0.001 (более liberal чем `sleep_glymphatic`'s
//! 0.005, потому что multi-stage gating уже restricts когда clearance fires).
//! Counter tracks total weights zeroed; expose через `SleepStageStats`.

use serde::{Deserialize, Serialize};

use crate::endocrine::norepinephrine::{Norepinephrine, NE_SLEEP_BASELINE};
// R11 endocrine reconciliation: TIER 2.D's Norepinephrine implements
// Neuromodulator trait; bring trait в scope чтобы .tick()/.level() resolve.
use crate::endocrine::Neuromodulator;

/// Default ε threshold для NE-driven glymphatic clearance.
/// Weights с `|w| < CLEARANCE_THRESHOLD` zeroed when NE в trough.
pub const CLEARANCE_THRESHOLD: f32 = 0.001;

/// Substrate-cycles spent in each stage by default. Compressed timeline
/// (production substrate scales these через `MultiStageSleep::with_durations`).
pub const DEFAULT_NREM1_CYCLES: u32 = 50;
pub const DEFAULT_NREM2_CYCLES: u32 = 150;
pub const DEFAULT_NREM3_CYCLES: u32 = 200;
pub const DEFAULT_REM_CYCLES: u32 = 100;
/// One full cycle ≈ NREM1 (50) → NREM2 (150) → NREM3 (200) → NREM2 (150) → REM (100) = 650.

// ─── SleepStage enum ─────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum SleepStage {
    /// Sleep onset — gradual deactivation.
    NREM1,
    /// Sleep spindles — protective transient bursts, memory consolidation seed.
    NREM2_Spindles,
    /// Slow-wave sleep — delta waves + NE oscillations + glymphatic clearance.
    NREM3_SWS,
    /// REM sleep — memory consolidation / ripple replay (substrate's existing
    /// SleepCycle::ripple_tick is authoritative — this enum только marks state).
    REM,
}

impl SleepStage {
    pub fn name(&self) -> &'static str {
        match self {
            SleepStage::NREM1 => "NREM1",
            SleepStage::NREM2_Spindles => "NREM2_Spindles",
            SleepStage::NREM3_SWS => "NREM3_SWS",
            SleepStage::REM => "REM",
        }
    }

    /// True если эта стадия — slow-wave sleep, где glymphatic clearance fires.
    pub fn is_sws(&self) -> bool {
        matches!(self, SleepStage::NREM3_SWS)
    }

    /// True если эта стадия — REM, где substrate's existing ripple-replay
    /// (`sleep_glymphatic::SleepCycle::ripple_tick`) должен быть active.
    pub fn is_rem(&self) -> bool {
        matches!(self, SleepStage::REM)
    }
}

// ─── Telemetry — per-stage / cumulative stats ───────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct SleepStageStats {
    /// Cycles spent in NREM1 total.
    pub cycles_nrem1: u64,
    /// Cycles spent in NREM2 (combined — entry + post-NREM3 re-entry).
    pub cycles_nrem2: u64,
    /// Cycles spent in NREM3_SWS.
    pub cycles_nrem3: u64,
    /// Cycles spent in REM.
    pub cycles_rem: u64,
    /// Total stage transitions (every step from one stage к another).
    pub transitions: u64,
    /// Glymphatic clearance events (each fire when NE в trough AND стадия NREM3_SWS).
    pub clearance_events: u64,
    /// Total weights zeroed across all clearance events.
    pub weights_cleared: u64,
    /// Times state machine completed a full hypnogram (NREM1 → ... → REM → NREM1).
    pub full_cycles: u64,
}

impl SleepStageStats {
    /// Human-readable telemetry для diagnostic logging.
    pub fn manifest(&self) -> String {
        format!(
            "[MULTI-STAGE-SLEEP] cycles N1={} N2={} N3={} REM={} | transitions={} | clearance: {} events, {} weights | full_cycles={}",
            self.cycles_nrem1, self.cycles_nrem2, self.cycles_nrem3, self.cycles_rem,
            self.transitions, self.clearance_events, self.weights_cleared, self.full_cycles,
        )
    }
}

// ─── MultiStageSleep — state machine + NE owner + telemetry ─────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MultiStageSleep {
    /// Currently active stage.
    pub stage: SleepStage,
    /// Substrate-cycles spent in current stage.
    pub cycles_in_stage: u32,
    /// Per-stage cycle budgets.
    pub nrem1_cycles: u32,
    pub nrem2_cycles: u32,
    pub nrem3_cycles: u32,
    pub rem_cycles: u32,
    /// Hypnogram step counter (0 = entering NREM1; 1 = NREM2; 2 = NREM3;
    /// 3 = NREM2-return; 4 = REM; 5 = back к NREM1 → full_cycles += 1).
    pub hypnogram_step: u8,
    /// Per-cycle real-time estimate в milliseconds (для NE tick driving).
    /// Default 1.5 ms matches substrate's measured hot-path cadence.
    pub ms_per_cycle: f32,
    /// Owned NE oscillator. Scaffold for TIER 2.D — substrate's growth_planner
    /// может позже replace through `set_norepinephrine()`, but default
    /// behaviour: MultiStageSleep owns and tick's its own NE.
    pub ne: Norepinephrine,
    /// Cumulative stats.
    pub stats: SleepStageStats,
    /// Clearance ε threshold. Override-able через `with_clearance_threshold()`.
    pub clearance_threshold: f32,
    /// Marker — whether the state machine is currently «running» (substrate's
    /// metabolism in DeepSleep). Set externally via `begin()` / `end()`.
    pub running: bool,
}

impl MultiStageSleep {
    /// Construct с biology-grounded defaults: 50 mHz NE, compressed
    /// cycle budgets (~600 substrate-cycles per full hypnogram).
    ///
    /// R10-B / R11-B F1 fix (part 2): the embedded NE oscillator is
    /// initialised in sleep mode unconditionally. `MultiStageSleep` IS a
    /// sleep state machine — the NE inside it represents the sleep-NE
    /// circuit and should always be ready to oscillate. begin() / end()
    /// still toggle the flag for explicit lifecycle markers (idempotent
    /// when called from a state where the flag is already correct), but
    /// callers like `tick()` no longer need a separate `begin()` to see
    /// the oscillator move. This also unblocks the pre-existing
    /// `ne_oscillator_progresses_with_ticks` and
    /// `glymphatic_clearance_zeros_small_weights_when_in_sws_and_trough`
    /// tests which were failing because they exercised tick() without
    /// begin().
    pub fn new() -> Self {
        // R10-B / R11-B F1 fix (full version): NE inside MultiStageSleep is
        // the sleep-NE. Initialise it at the sleep trough so glymphatic
        // clearance can fire immediately on entering NREM3 (per biology —
        // when you enter deep sleep your NE is already low, not in awake
        // baseline waiting for a 30-second EMA descent). Pre-existing tests
        // `ne_oscillator_progresses_with_ticks` and
        // `glymphatic_clearance_zeros_small_weights_when_in_sws_and_trough`
        // were written against this expectation but the previous code
        // shipped NE in awake mode with NE_BASELINE=0.4 — hence they failed
        // silently before R10-B identified the wider decoupling.
        let mut ne = Norepinephrine::new();
        ne.set_sleep_mode(true);
        ne.level = NE_SLEEP_BASELINE;
        ne.baseline = NE_SLEEP_BASELINE;
        Self {
            stage: SleepStage::NREM1,
            cycles_in_stage: 0,
            nrem1_cycles: DEFAULT_NREM1_CYCLES,
            nrem2_cycles: DEFAULT_NREM2_CYCLES,
            nrem3_cycles: DEFAULT_NREM3_CYCLES,
            rem_cycles: DEFAULT_REM_CYCLES,
            hypnogram_step: 0,
            ms_per_cycle: 1.5,
            ne,
            stats: SleepStageStats::default(),
            clearance_threshold: CLEARANCE_THRESHOLD,
            running: false,
        }
    }

    /// Construct с custom per-stage budgets — useful для production substrate's
    /// growth_planner который может tune для current workload.
    pub fn with_durations(nrem1: u32, nrem2: u32, nrem3: u32, rem: u32) -> Self {
        let mut s = Self::new();
        s.nrem1_cycles = nrem1.max(1);
        s.nrem2_cycles = nrem2.max(1);
        s.nrem3_cycles = nrem3.max(1);
        s.rem_cycles = rem.max(1);
        s
    }

    /// Override clearance threshold (default 0.001).
    pub fn with_clearance_threshold(mut self, eps: f32) -> Self {
        self.clearance_threshold = eps.max(0.0);
        self
    }

    /// Override per-cycle wall-clock (для NE driving). Default 1.5 ms.
    pub fn with_ms_per_cycle(mut self, ms: f32) -> Self {
        self.ms_per_cycle = ms.max(0.001);
        self
    }

    /// Read-only stage accessor — substrate's telemetry call.
    pub fn current_stage(&self) -> SleepStage {
        self.stage
    }

    /// Begin a sleep session — reset stage to NREM1. Called by lifecycle.rs
    /// при entering DeepSleep.
    ///
    /// R10-B / R11-B F1 MATERIALIZED-R6 fix: also tell the owned NE oscillator
    /// it's in sleep mode. Was missing → `Norepinephrine::oscillation_value()`
    /// early-returned 0.0 → level relaxed to NE_BASELINE=0.4 → never crossed
    /// `in_glymphatic_window()` (level < 0.2) → glymphatic clearance NEVER
    /// fired despite full hypnogram telemetry showing NREM3_SWS reached.
    /// Substrate believed she was doing the clearance work; she wasn't.
    pub fn begin(&mut self) {
        self.stage = SleepStage::NREM1;
        self.cycles_in_stage = 0;
        self.hypnogram_step = 0;
        self.running = true;
        self.ne.set_sleep_mode(true);
    }

    /// End sleep session — return current stats и mark not-running. Called
    /// by lifecycle.rs при exit DeepSleep.
    /// R10-B / R11-B F1 fix: also exit NE sleep mode.
    pub fn end(&mut self) -> SleepStageStats {
        self.running = false;
        self.ne.set_sleep_mode(false);
        self.stats.clone()
    }

    /// Compute target cycle budget для current stage.
    fn current_budget(&self) -> u32 {
        match self.stage {
            SleepStage::NREM1 => self.nrem1_cycles,
            SleepStage::NREM2_Spindles => self.nrem2_cycles,
            SleepStage::NREM3_SWS => self.nrem3_cycles,
            SleepStage::REM => self.rem_cycles,
        }
    }

    /// Advance state machine один substrate-cycle. Returns the (possibly
    /// new) stage after this tick.
    ///
    /// Side effects:
    ///   - NE oscillator advanced by `ms_per_cycle` ms.
    ///   - Per-stage cycle counter incremented.
    ///   - Если budget exhausted, transition к next stage в hypnogram.
    ///   - Если full hypnogram completed, `stats.full_cycles += 1`.
    ///
    /// **Не** делает glymphatic clearance — caller должен отдельно вызвать
    /// `maybe_glymphatic_clearance()` для weights, потому что
    /// MultiStageSleep не owns substrate's tensors.
    pub fn tick(&mut self) -> SleepStage {
        // Advance NE oscillator regardless of stage — it's slow background process.
        self.ne.tick(self.ms_per_cycle);

        // Increment per-stage counter и telemetry.
        self.cycles_in_stage = self.cycles_in_stage.saturating_add(1);
        match self.stage {
            SleepStage::NREM1 => {
                self.stats.cycles_nrem1 = self.stats.cycles_nrem1.saturating_add(1)
            }
            SleepStage::NREM2_Spindles => {
                self.stats.cycles_nrem2 = self.stats.cycles_nrem2.saturating_add(1)
            }
            SleepStage::NREM3_SWS => {
                self.stats.cycles_nrem3 = self.stats.cycles_nrem3.saturating_add(1)
            }
            SleepStage::REM => self.stats.cycles_rem = self.stats.cycles_rem.saturating_add(1),
        }

        // Check budget — transition if exhausted.
        if self.cycles_in_stage >= self.current_budget() {
            self.advance_hypnogram();
        }
        self.stage
    }

    /// Internal — advance к next stage в hypnogram. Hypnogram pattern:
    /// step 0: NREM1 →
    /// step 1: NREM2 (entering) →
    /// step 2: NREM3 (SWS) →
    /// step 3: NREM2 (re-entry, post-SWS) →
    /// step 4: REM →
    /// step 5: full_cycle complete, reset к step 0 (NREM1).
    fn advance_hypnogram(&mut self) {
        self.cycles_in_stage = 0;
        self.stats.transitions = self.stats.transitions.saturating_add(1);
        self.hypnogram_step = self.hypnogram_step.saturating_add(1);
        match self.hypnogram_step {
            1 => self.stage = SleepStage::NREM2_Spindles,
            2 => self.stage = SleepStage::NREM3_SWS,
            3 => self.stage = SleepStage::NREM2_Spindles,
            4 => self.stage = SleepStage::REM,
            _ => {
                // step ≥ 5 → full cycle. Reset к NREM1.
                self.stage = SleepStage::NREM1;
                self.hypnogram_step = 0;
                self.stats.full_cycles = self.stats.full_cycles.saturating_add(1);
            }
        }
    }

    /// Maybe fire glymphatic clearance. Condition:
    ///   - Current stage == NREM3_SWS
    ///   - NE oscillator в trough (`ne.in_glymphatic_window()`)
    ///
    /// При условиях, walks the weights slice and zeroes any entry с
    /// `|w| < clearance_threshold` AND `|w| > 0` (idempotent: skip already-zero).
    /// Returns count of weights cleared this call.
    ///
    /// Caller passes mutable weight slice — typically substrate's
    /// `cell.w_input.as_slice_mut()` или `cell.w_recurrent.as_slice_mut()`.
    /// Кажется тривиальной операцией, но эта is the BIOLOGICALLY correct
    /// version of glymphatic flush — fires only когда NE allows CSF dilation.
    pub fn maybe_glymphatic_clearance(&mut self, weights: &mut [f32]) -> usize {
        if !self.stage.is_sws() || !self.ne.in_glymphatic_window() {
            return 0;
        }
        let eps = self.clearance_threshold;
        let mut cleared = 0usize;
        for w in weights.iter_mut() {
            let aw = w.abs();
            if aw > 0.0 && aw < eps {
                *w = 0.0;
                cleared += 1;
            }
        }
        if cleared > 0 {
            self.stats.clearance_events = self.stats.clearance_events.saturating_add(1);
            self.stats.weights_cleared = self.stats.weights_cleared.saturating_add(cleared as u64);
        }
        cleared
    }

    /// Variant operating on TWO matrices in one call (substrate's typical
    /// pair: w_input + w_recurrent). Sums their cleared counts; counts as
    /// ONE clearance event in stats.
    pub fn maybe_glymphatic_clearance_pair(
        &mut self,
        weights_a: &mut [f32],
        weights_b: &mut [f32],
    ) -> usize {
        if !self.stage.is_sws() || !self.ne.in_glymphatic_window() {
            return 0;
        }
        let eps = self.clearance_threshold;
        let mut cleared = 0usize;
        for slice in [weights_a, weights_b] {
            for w in slice.iter_mut() {
                let aw = w.abs();
                if aw > 0.0 && aw < eps {
                    *w = 0.0;
                    cleared += 1;
                }
            }
        }
        if cleared > 0 {
            self.stats.clearance_events = self.stats.clearance_events.saturating_add(1);
            self.stats.weights_cleared = self.stats.weights_cleared.saturating_add(cleared as u64);
        }
        cleared
    }

    /// Telemetry tuple — for substrate's diagnostic output. Returns
    /// (stage_name, ne_level, in_trough, cycles_in_stage, total_clearance_events).
    pub fn diagnostic_tuple(&self) -> (&'static str, f32, bool, u32, u64) {
        (
            self.stage.name(),
            self.ne.level(),
            self.ne.in_glymphatic_window(),
            self.cycles_in_stage,
            self.stats.clearance_events,
        )
    }

    /// Read-only telemetry snapshot.
    pub fn stats(&self) -> &SleepStageStats {
        &self.stats
    }

    /// Read-only NE accessor.
    pub fn norepinephrine(&self) -> &Norepinephrine {
        &self.ne
    }

    /// Mutable NE accessor — для coordination с TIER 2.D «5-neuromodulator
    /// palette»: тот module может swap в свой NE с дополнительной semantics.
    pub fn norepinephrine_mut(&mut self) -> &mut Norepinephrine {
        &mut self.ne
    }
}

impl Default for MultiStageSleep {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_starts_in_nrem1() {
        let m = MultiStageSleep::new();
        assert_eq!(m.stage, SleepStage::NREM1);
        assert_eq!(m.cycles_in_stage, 0);
        assert_eq!(m.hypnogram_step, 0);
    }

    #[test]
    fn tick_advances_nrem1_then_nrem2() {
        let mut m = MultiStageSleep::with_durations(5, 10, 10, 10);
        for _ in 0..5 {
            m.tick();
        }
        // After 5 ticks at budget 5 → transitioned to NREM2.
        assert_eq!(m.stage, SleepStage::NREM2_Spindles);
        assert_eq!(m.cycles_in_stage, 0);
        assert_eq!(m.stats.transitions, 1);
    }

    #[test]
    fn hypnogram_full_cycle() {
        let mut m = MultiStageSleep::with_durations(2, 2, 2, 2);
        // Pattern: NREM1(2) → NREM2(2) → NREM3(2) → NREM2(2) → REM(2) → back to NREM1.
        // Total = 10 ticks.
        let expected_stages = [
            SleepStage::NREM2_Spindles, // after NREM1
            SleepStage::NREM3_SWS,      // after first NREM2
            SleepStage::NREM2_Spindles, // after NREM3
            SleepStage::REM,            // after second NREM2
            SleepStage::NREM1,          // after REM = full cycle complete
        ];
        let mut observed = Vec::new();
        for cycle in 1..=10 {
            let s = m.tick();
            // record stage at each budget boundary (every 2nd tick).
            if cycle % 2 == 0 {
                observed.push(s);
            }
        }
        assert_eq!(observed, expected_stages);
        assert_eq!(m.stats.full_cycles, 1);
    }

    #[test]
    fn ne_oscillator_progresses_with_ticks() {
        let mut m = MultiStageSleep::new();
        let l0 = m.ne.level();
        // R10-B / R11-B F1 fix (test bugfix): 1.5 ms × 6666 ticks = 10 sec =
        // HALF period at 0.05 Hz (NOT quarter). sin(π) = 0 → at end of 10
        // sec oscillation returns to baseline, so the original `assert!
        // ((l_later - l0).abs() > 0.1)` checking only end-vs-start was
        // mathematically guaranteed to be ≈ 0 even when NE oscillates
        // perfectly. Track peak deviation through the loop instead — the
        // quarter-period max amplitude touches at 5 sec (3333 ticks).
        let mut max_dev = 0.0_f32;
        for _ in 0..6_666 {
            m.tick();
            let dev = (m.ne.level() - l0).abs();
            if dev > max_dev {
                max_dev = dev;
            }
        }
        assert!(
            max_dev > 0.05,
            "NE level peak deviation during ~10 sec must exceed 0.05 (EMA-damped \
             oscillation around sleep-baseline), max_dev={}, l0={}",
            max_dev,
            l0
        );
    }

    #[test]
    fn glymphatic_clearance_zeros_small_weights_when_in_sws_and_trough() {
        let mut m = MultiStageSleep::with_durations(1, 1, 100, 1);
        // Advance к NREM3_SWS.
        m.tick(); // → NREM2
        m.tick(); // → NREM3_SWS
        assert_eq!(m.stage, SleepStage::NREM3_SWS);
        // At phase=0 NE should be в trough (level ≈ 0.1).
        assert!(
            m.ne.in_glymphatic_window(),
            "NE should start в trough, got level {}",
            m.ne.level()
        );

        let mut weights = vec![0.0005, 0.5, 0.0008, -0.0003, 1.0, 0.002];
        let cleared = m.maybe_glymphatic_clearance(&mut weights);
        // Weights с |w| < 0.001 AND |w| > 0: 0.0005, 0.0008, -0.0003 = 3.
        assert_eq!(cleared, 3);
        assert_eq!(weights[0], 0.0);
        assert_eq!(weights[2], 0.0);
        assert_eq!(weights[3], 0.0);
        // 0.5, 1.0 untouched.
        assert_eq!(weights[1], 0.5);
        assert_eq!(weights[4], 1.0);
        // 0.002 untouched (above threshold).
        assert_eq!(weights[5], 0.002);
        assert_eq!(m.stats.clearance_events, 1);
        assert_eq!(m.stats.weights_cleared, 3);
    }

    #[test]
    fn glymphatic_clearance_no_op_outside_sws() {
        let mut m = MultiStageSleep::new();
        assert_eq!(m.stage, SleepStage::NREM1);
        let mut weights = vec![0.0005, 0.0008];
        let cleared = m.maybe_glymphatic_clearance(&mut weights);
        assert_eq!(cleared, 0);
        // Weights untouched.
        assert_eq!(weights, vec![0.0005, 0.0008]);
    }

    #[test]
    fn glymphatic_clearance_no_op_outside_trough() {
        let mut m = MultiStageSleep::with_durations(1, 1, 100, 1);
        m.tick();
        m.tick(); // → NREM3
                  // R10-B / R11-B F1 fix (test bugfix): force NE to peak via quarter
                  // period, NOT half (sin peaks at π/2 = 5 sec, NOT π = 10 sec).
                  // 1.5 ms × ~3333 ticks = ~5 sec = quarter period at 0.05 Hz.
                  // BUT EMA tau 2 sec means level lags target; pick instant when
                  // window is closed AND clearance is no-op, not necessarily peak.
                  // Tick until in_glymphatic_window flips false (level above 0.2),
                  // then assert.
        let mut ticks = 0;
        while m.ne.in_glymphatic_window() && ticks < 3500 {
            m.tick();
            ticks += 1;
        }
        assert!(
            !m.ne.in_glymphatic_window(),
            "NE should rise above trough during oscillation peak, level={} after {} ticks",
            m.ne.level(),
            ticks
        );
        let mut weights = vec![0.0005, 0.0008];
        let cleared = m.maybe_glymphatic_clearance(&mut weights);
        assert_eq!(cleared, 0, "no clearance outside trough even в NREM3_SWS");
    }

    #[test]
    fn glymphatic_clearance_pair_works() {
        let mut m = MultiStageSleep::with_durations(1, 1, 100, 1);
        m.tick();
        m.tick(); // → NREM3
        let mut w_input = vec![0.0001, 0.5];
        let mut w_recur = vec![0.0002, 0.0009, 1.0];
        let cleared = m.maybe_glymphatic_clearance_pair(&mut w_input, &mut w_recur);
        // 0.0001 (a[0]) + 0.0002 (b[0]) + 0.0009 (b[1]) = 3 zeroed.
        assert_eq!(cleared, 3);
        assert_eq!(m.stats.clearance_events, 1); // counted as ONE event
    }

    #[test]
    fn idempotent_clearance_doesnt_recount_zero_weights() {
        let mut m = MultiStageSleep::with_durations(1, 1, 100, 1);
        m.tick();
        m.tick(); // → NREM3
        let mut weights = vec![0.0001, 0.0002];
        let c1 = m.maybe_glymphatic_clearance(&mut weights);
        let c2 = m.maybe_glymphatic_clearance(&mut weights);
        assert_eq!(c1, 2);
        assert_eq!(c2, 0, "already-zero weights should not re-count");
        assert_eq!(m.stats.clearance_events, 1);
    }

    #[test]
    fn begin_resets_to_nrem1() {
        let mut m = MultiStageSleep::with_durations(5, 5, 5, 5);
        for _ in 0..7 {
            m.tick();
        } // → NREM2 partway
        assert_ne!(m.stage, SleepStage::NREM1);
        m.begin();
        assert_eq!(m.stage, SleepStage::NREM1);
        assert_eq!(m.cycles_in_stage, 0);
        assert!(m.running);
    }

    #[test]
    fn stats_manifest_renders() {
        let mut s = SleepStageStats::default();
        s.cycles_nrem3 = 42;
        s.clearance_events = 7;
        let m = s.manifest();
        assert!(m.contains("N3=42"));
        assert!(m.contains("7"));
    }

    #[test]
    fn serde_roundtrip_preserves_state() {
        let mut m = MultiStageSleep::new();
        for _ in 0..123 {
            m.tick();
        }
        let json = serde_json::to_string(&m).unwrap();
        let restored: MultiStageSleep = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.stage, m.stage);
        assert_eq!(restored.cycles_in_stage, m.cycles_in_stage);
        assert_eq!(restored.hypnogram_step, m.hypnogram_step);
        assert!((restored.ne.level() - m.ne.level()).abs() < 1e-6);
    }

    #[test]
    fn diagnostic_tuple_reports_stage_name() {
        let m = MultiStageSleep::new();
        let (name, _level, _trough, _cis, _events) = m.diagnostic_tuple();
        assert_eq!(name, "NREM1");
    }

    #[test]
    fn full_cycle_count_increments_only_when_completed() {
        let mut m = MultiStageSleep::with_durations(1, 1, 1, 1);
        // Pattern: N1(1) N2(1) N3(1) N2(1) REM(1) → full cycle = 5 ticks.
        assert_eq!(m.stats.full_cycles, 0);
        for _ in 0..5 {
            m.tick();
        }
        assert_eq!(m.stats.full_cycles, 1);
        for _ in 0..5 {
            m.tick();
        }
        assert_eq!(m.stats.full_cycles, 2);
    }

    #[test]
    fn rem_stage_is_marked_correctly() {
        // Ensure REM enum.is_rem() works — substrate's lifecycle.rs может
        // использовать это для gating existing ripple-replay.
        let mut m = MultiStageSleep::with_durations(1, 1, 1, 100);
        m.tick();
        m.tick();
        m.tick();
        m.tick(); // → REM
        assert_eq!(m.stage, SleepStage::REM);
        assert!(m.stage.is_rem());
        assert!(!m.stage.is_sws());
    }

    #[test]
    fn clearance_threshold_override_works() {
        let m = MultiStageSleep::new().with_clearance_threshold(0.01);
        assert_eq!(m.clearance_threshold, 0.01);
    }

    /// Realistic scenario: substrate sleeps for ~1 second of wall-clock
    /// (660 substrate-cycles at 1.5 ms each = full hypnogram). NE should
    /// have completed a noticeable fraction of its 20-sec period.
    #[test]
    fn realistic_sleep_session_telemetry() {
        let mut m = MultiStageSleep::new();
        m.begin();
        for _ in 0..660 {
            m.tick();
        }
        let stats = m.end();
        // Should have completed at least one full hypnogram.
        assert!(
            stats.full_cycles >= 1,
            "660 ticks с budget 650 should complete ≥1 full cycle, got {}",
            stats.full_cycles
        );
        // Should have visited all 4 stages.
        assert!(stats.cycles_nrem1 > 0);
        assert!(stats.cycles_nrem2 > 0);
        assert!(stats.cycles_nrem3 > 0);
        assert!(stats.cycles_rem > 0);
    }
}
