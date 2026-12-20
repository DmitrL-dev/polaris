//! Norepinephrine (NE) — alertness / arousal / sleep-wake gating.
//!
//! Биологическая роль:
//!   - Locus coeruleus → diffuse cortical projection
//!   - Tonic LC firing определяет глобальный arousal level
//!     (Aston-Jones & Cohen, Annu Rev Neurosci 2005, «adaptive gain theory»)
//!   - Slow NE oscillations ~0.05 Hz управляют glymphatic CSF flow в sleep
//!     (Hauglund/Nedergaard, Cell 2025)
//!   - Phasic NE при novelty / unexpected uncertainty
//!     (Yu & Dayan 2005 — комплементарно с ACh)
//!   - NE drops в REM, восстанавливается в wake → driver wake-up
//!
//! Substrate analog:
//!   - `arousal()` ∈ [0, 1] — глобальный multiplier на cycle reactivity
//!   - `level()` — текущая NE концентрация
//!   - Slow oscillation ~0.05 Hz активна когда `oscillation_enabled` — это
//!     hook для TIER 2.C glymphatic scientist (он импортирует и читает
//!     `oscillation_phase()` чтобы driving CSF pulse).
//!   - В sleep wake transitions: NE arousal ниже threshold → gate sleep,
//!     NE arousal выше threshold → gate wake.
//!
//! ## COORDINATION с TIER 2.C
//!
//! TIER 2.C glymphatic scientist может ALSO нуждаться в NE для CSF flow
//! driving. Этот модуль предоставляет full neuromodulator interface +
//! explicit `oscillation_phase()` API чтобы 2.C scientist мог использовать
//! его через `polaris_core::endocrine::norepinephrine::Norepinephrine`
//! без duplication. Если 2.C scientist уже сделал свой scaffold —
//! reconcile через import не conflict.
//!
//! ## Calibration sources
//!
//! • Aston-Jones & Cohen 2005 — tonic LC firing rate ~1-3 Hz; phasic
//!   bursts ~10-20 Hz.
//! • Hauglund et al., Cell 2025 — NE oscillation period ~20 s (i.e. ~0.05 Hz)
//!   во время NREM sleep driving CSF.
//! • Phasic decay τ ~2 s (Sara, Nat Rev Neurosci 2009).

use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

use super::{clamp01, ema_relax, Neuromodulator};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Baseline tonic level — alert но relaxed. ~0.4.
pub const NE_BASELINE: f32 = 0.4;

/// Sleep baseline — substrate в DeepSleep тянет NE к этому уровню.
pub const NE_SLEEP_BASELINE: f32 = 0.1;

/// Phasic decay τ — ~2 s (Sara 2009).
pub const NE_PHASIC_TAU_MS: f32 = 2_000.0;

/// Tonic baseline shift τ — slow homeostatic adjustment (~30 s).
pub const NE_BASELINE_TAU_MS: f32 = 30_000.0;

/// Slow NE oscillation frequency — ~0.05 Hz (Hauglund 2025).
pub const NE_OSCILLATION_HZ: f32 = 0.05;

/// Amplitude oscillation contribution к level (peak-to-peak / 2).
pub const NE_OSCILLATION_AMPLITUDE: f32 = 0.15;

/// Novelty stimulation gain — phasic burst per unit novelty.
pub const NE_NOVELTY_GAIN: f32 = 0.4;

/// Sleep wake gate thresholds. NE arousal < `NE_SLEEP_GATE` permits sleep;
/// NE arousal > `NE_WAKE_GATE` permits wake.
pub const NE_SLEEP_GATE: f32 = 0.25;
pub const NE_WAKE_GATE: f32 = 0.35;

// ─── Norepinephrine state ────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Norepinephrine {
    /// Текущая концентрация в [0, 1]. Включает oscillation contribution
    /// если она enabled.
    pub level: f32,

    /// Tonic baseline — то к чему level relaxes между oscillation pulses.
    pub baseline: f32,

    /// Total elapsed time в ms — для phase tracking oscillation.
    #[serde(default)]
    pub elapsed_ms: f64,

    /// Эта substrate сейчас в sleep? Влияет на oscillation enabled
    /// и на target baseline. Set'ится externally через `set_sleep_mode`.
    #[serde(default)]
    pub in_sleep_mode: bool,

    /// Cumulative phasic count для telemetry.
    #[serde(default)]
    pub phasic_count: u64,
}

impl Default for Norepinephrine {
    fn default() -> Self {
        Self {
            level: NE_BASELINE,
            baseline: NE_BASELINE,
            elapsed_ms: 0.0,
            in_sleep_mode: false,
            phasic_count: 0,
        }
    }
}

impl Norepinephrine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Global arousal score в [0, 1]. Higher = substrate более alert,
    /// reactive, salience-sensitive. Используется external sites чтобы
    /// scale cycle reactivity (например в hot-path: skip cycles если
    /// arousal < 0.1, double-check predictions если arousal > 0.8).
    pub fn arousal(&self) -> f32 {
        self.level
    }

    /// Sleep gate check — true if NE достаточно low чтобы permit sleep entry.
    /// Используется sleep_glymphatic / metabolism transitions.
    pub fn permits_sleep(&self) -> bool {
        self.level < NE_SLEEP_GATE
    }

    /// Wake gate check — true if NE достаточно high чтобы permit wake exit.
    pub fn permits_wake(&self) -> bool {
        self.level > NE_WAKE_GATE
    }

    /// Текущая phase угол oscillation в [0, 2π). Используется TIER 2.C
    /// glymphatic scientist для CSF flow driving.
    pub fn oscillation_phase(&self) -> f32 {
        let period_ms = 1000.0 / NE_OSCILLATION_HZ as f64;
        let phase_norm = ((self.elapsed_ms % period_ms) / period_ms) as f32;
        phase_norm * TAU
    }

    /// Текущий oscillation contribution к level в [-amp, +amp].
    /// Используется внутренне в tick().
    fn oscillation_value(&self) -> f32 {
        if !self.in_sleep_mode {
            return 0.0;
        }
        NE_OSCILLATION_AMPLITUDE * self.oscillation_phase().sin()
    }

    /// Регистрирует novelty / unexpected uncertainty signal — phasic burst.
    /// `magnitude` ожидается в [0, 1].
    pub fn register_novelty(&mut self, magnitude: f32) {
        let m = clamp01(magnitude);
        self.level = clamp01(self.level + NE_NOVELTY_GAIN * m);
        if m > 0.0 {
            self.phasic_count = self.phasic_count.saturating_add(1);
        }
    }

    /// Set sleep mode flag — enables / disables oscillation и shifts target
    /// baseline. Вызывается из metabolism / lifecycle при state transitions.
    pub fn set_sleep_mode(&mut self, in_sleep: bool) {
        self.in_sleep_mode = in_sleep;
    }

    /// R11 endocrine reconciliation: TIER 2.C glymphatic gate API.
    /// True когда NE level в trough phase — CSF flow window open. Threshold
    /// matches TIER 2.C's NE_DEFAULT_TROUGH_THRESHOLD (0.2). substrate's
    /// sleep_glymphatic checks этот gate перед flushing weights (R10 R3 fix).
    #[inline]
    pub fn in_glymphatic_window(&self) -> bool {
        self.level < 0.2
    }

    /// TIER 2.C compatibility — alias для in_glymphatic_window с custom threshold.
    #[inline]
    pub fn is_trough(&self, threshold: f32) -> bool {
        self.level < threshold
    }
}

impl Neuromodulator for Norepinephrine {
    fn level(&self) -> f32 {
        self.level
    }

    fn baseline(&self) -> f32 {
        self.baseline
    }

    fn tick(&mut self, dt_ms: f32) {
        self.elapsed_ms += dt_ms as f64;

        // Drift baseline toward target depending on sleep mode.
        let target_baseline = if self.in_sleep_mode {
            NE_SLEEP_BASELINE
        } else {
            NE_BASELINE
        };
        self.baseline = ema_relax(self.baseline, target_baseline, dt_ms, NE_BASELINE_TAU_MS);

        // Relax level toward baseline + current oscillation contribution.
        let osc = self.oscillation_value();
        let target_level = clamp01(self.baseline + osc);
        self.level = clamp01(ema_relax(self.level, target_level, dt_ms, NE_PHASIC_TAU_MS));
    }

    fn stimulate(&mut self, amount: f32) {
        self.level = clamp01(self.level + amount);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ne_starts_at_baseline() {
        let ne = Norepinephrine::new();
        assert!((ne.level() - NE_BASELINE).abs() < 1e-6);
    }

    #[test]
    fn novelty_raises_level() {
        let mut ne = Norepinephrine::new();
        let before = ne.level();
        ne.register_novelty(0.7);
        assert!(ne.level() > before, "NE should rise after novelty");
    }

    #[test]
    fn sleep_mode_drifts_baseline_down() {
        let mut ne = Norepinephrine::new();
        ne.set_sleep_mode(true);
        let base_before = ne.baseline;
        // Run for 5τ_baseline ≈ 150 s of dt to relax baseline.
        for _ in 0..1500 {
            ne.tick(100.0);
        }
        assert!(
            ne.baseline < base_before,
            "Baseline should drift down в sleep mode, got {}",
            ne.baseline
        );
        assert!(
            (ne.baseline - NE_SLEEP_BASELINE).abs() < 0.05,
            "Baseline should approach sleep target, got {}",
            ne.baseline
        );
    }

    #[test]
    fn oscillation_active_only_in_sleep() {
        let mut ne = Norepinephrine::new();
        // Awake: oscillation should be zero.
        ne.set_sleep_mode(false);
        ne.elapsed_ms = 5_000.0;
        assert!((ne.oscillation_value() - 0.0).abs() < 1e-6);

        // Sleep: oscillation should be non-zero at appropriate phase.
        ne.set_sleep_mode(true);
        // At 5 s elapsed with period = 20 s, phase = 5/20 * 2π = π/2 → sin = 1.
        ne.elapsed_ms = 5_000.0;
        let osc = ne.oscillation_value();
        assert!(
            (osc - NE_OSCILLATION_AMPLITUDE).abs() < 1e-3,
            "Expected oscillation peak ≈ {} at quarter-period, got {}",
            NE_OSCILLATION_AMPLITUDE,
            osc
        );
    }

    #[test]
    fn oscillation_phase_completes_one_full_cycle() {
        let mut ne = Norepinephrine::new();
        let period_ms = 1000.0 / NE_OSCILLATION_HZ as f64;
        ne.elapsed_ms = 0.0;
        assert!((ne.oscillation_phase() - 0.0).abs() < 1e-3);
        ne.elapsed_ms = period_ms * 0.5;
        assert!((ne.oscillation_phase() - std::f32::consts::PI).abs() < 1e-3);
        ne.elapsed_ms = period_ms; // one full cycle = back to 0.
        assert!((ne.oscillation_phase() - 0.0).abs() < 1e-3);
    }

    #[test]
    fn sleep_and_wake_gates_consistent() {
        let mut ne = Norepinephrine::new();
        ne.level = 0.1;
        assert!(ne.permits_sleep());
        assert!(!ne.permits_wake());
        ne.level = 0.8;
        assert!(!ne.permits_sleep());
        assert!(ne.permits_wake());
    }

    #[test]
    fn arousal_tracks_level() {
        let mut ne = Norepinephrine::new();
        ne.level = 0.42;
        assert!((ne.arousal() - 0.42).abs() < 1e-6);
    }
}
