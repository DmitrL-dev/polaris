//! Serotonin (5-HT) — mood / patience / exploration-vs-exploitation balance.
//!
//! Биологическая роль:
//!   - Raphe nuclei → diffuse cortical / limbic projection
//!   - Low 5-HT → impulsive, exploration-biased behaviour (Cools et al.,
//!     Neuropsychopharmacology 2008)
//!   - High 5-HT → patient, exploitation-biased, delayed-reward tolerant
//!     (Miyazaki et al., Neuron 2014 — dorsal raphe 5-HT гасит discounting)
//!   - Phasic 5-HT при aversive prediction error (Cohen et al., Nature 2015)
//!
//! Substrate analog:
//!   - `exploitation_bias()` ∈ [0, 1] — multiplier применяемый к exploitation
//!     vs exploration choice (1.0 = full exploit, 0.0 = full explore).
//!     Используется в hypothalamus's drive selection и в dopamine's
//!     exploration_temperature.
//!   - Phasic dip при aversive surprise (cortisol surge)
//!   - Tonic baseline (~0.5) — neutral mood state
//!
//! ## Calibration sources
//!
//! • Cools, Roberts & Robbins, Trends Cogn Sci 2008 — tryptophan depletion
//!   shifts impulsivity / risk preference in ~30-60 min wall-clock.
//! • Miyazaki et al. 2014 — 5-HT activation extends willingness to wait
//!   for delayed reward by ~2x.
//! • Substrate tau (~10 s phasic) калиброван так чтобы 5-HT shift'ы
//!   были видны в ~100-cycle window — между «immediate reaction»
//!   (как ACh's 1.5 s) и «mood epoch» (~minute scale).

use serde::{Deserialize, Serialize};

use super::{clamp01, ema_relax, Neuromodulator};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Baseline tonic level — neutral mood. 0.5 — exactly midway между
/// «depressive / impulsive» (low) и «manic / overpatient» (high).
pub const SEROTONIN_BASELINE: f32 = 0.5;

/// Phasic decay τ — 5-HT возвращается к baseline после event в ~10 s.
/// Это медленнее ACh (~1.5 s) но быстрее cortisol's mood-window (~100 s).
pub const SEROTONIN_PHASIC_TAU_MS: f32 = 10_000.0;

/// Tonic homeostatic drift rate (per ms). Baseline slowly drifts к
/// long-term equilibrium 0.5 если что-то долго удерживает её в стороне
/// (например chronic cortisol → reduced baseline → depression analog).
pub const SEROTONIN_HOMEOSTATIC_DRIFT_PER_MS: f32 = 1e-7;

/// Aversive surprise → 5-HT phasic dip magnitude per unit prediction error.
pub const SEROTONIN_AVERSIVE_DIP: f32 = 0.2;

/// Reward → 5-HT phasic rise magnitude per unit reward.
pub const SEROTONIN_REWARD_RISE: f32 = 0.15;

// ─── Serotonin state ─────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Serotonin {
    /// Текущая концентрация в [0, 1].
    pub level: f32,

    /// Текущий tonic baseline. Может медленно drift'иться под влиянием
    /// chronic stress (decreases) или sustained positive reward (increases).
    pub baseline: f32,

    /// Long-term equilibrium baseline (~0.5). Сюда стремится `baseline`.
    pub equilibrium: f32,

    /// Cumulative count of phasic events — для telemetry.
    #[serde(default)]
    pub phasic_count: u64,
}

impl Default for Serotonin {
    fn default() -> Self {
        Self {
            level: SEROTONIN_BASELINE,
            baseline: SEROTONIN_BASELINE,
            equilibrium: SEROTONIN_BASELINE,
            phasic_count: 0,
        }
    }
}

impl Serotonin {
    pub fn new() -> Self {
        Self::default()
    }

    /// Exploitation bias в [0, 1]. Higher = больше готовности придерживаться
    /// текущей winning strategy, lower = больше готовности explore.
    ///
    /// Substrate's hypothalamus и dopamine path должны использовать это
    /// как multiplier на «stay-with-current-drive» vs «explore-other-drives».
    pub fn exploitation_bias(&self) -> f32 {
        self.level
    }

    /// Patience multiplier на acceptable delay для reward. При level = 0.5
    /// возвращает 1.0 (neutral). При level = 1.0 возвращает 2.0 (substrate
    /// willing to wait twice as long). При level = 0.0 возвращает 0.5
    /// (substrate impatient).
    pub fn patience(&self) -> f32 {
        0.5 + self.level * 1.5
    }

    /// Регистрирует aversive event (negative prediction outcome).
    /// `magnitude` ожидается в [0, 1].
    pub fn register_aversive(&mut self, magnitude: f32) {
        let m = clamp01(magnitude);
        self.level = clamp01(self.level - SEROTONIN_AVERSIVE_DIP * m);
        if m > 0.0 {
            self.phasic_count = self.phasic_count.saturating_add(1);
        }
    }

    /// Регистрирует rewarding event. `magnitude` ожидается в [0, 1].
    pub fn register_reward(&mut self, magnitude: f32) {
        let m = clamp01(magnitude);
        self.level = clamp01(self.level + SEROTONIN_REWARD_RISE * m);
        if m > 0.0 {
            self.phasic_count = self.phasic_count.saturating_add(1);
        }
    }

    /// Long-term homeostatic baseline shift. Вызывается опционально
    /// integrator'ом при sustained cortisol / sustained reward.
    /// `chronic_stress` ∈ [0, 1] — chronic cortisol level.
    pub fn drift_baseline(&mut self, chronic_stress: f32, dt_ms: f32) {
        let stress_target = (self.equilibrium - 0.2 * clamp01(chronic_stress)).max(0.1);
        let delta = (stress_target - self.baseline) * SEROTONIN_HOMEOSTATIC_DRIFT_PER_MS * dt_ms;
        self.baseline = clamp01(self.baseline + delta);
    }
}

impl Neuromodulator for Serotonin {
    fn level(&self) -> f32 {
        self.level
    }

    fn baseline(&self) -> f32 {
        self.baseline
    }

    fn tick(&mut self, dt_ms: f32) {
        self.level = clamp01(ema_relax(
            self.level,
            self.baseline,
            dt_ms,
            SEROTONIN_PHASIC_TAU_MS,
        ));
    }

    fn stimulate(&mut self, amount: f32) {
        self.level = clamp01(self.level + amount);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serotonin_starts_at_baseline() {
        let s = Serotonin::new();
        assert!((s.level() - SEROTONIN_BASELINE).abs() < 1e-6);
    }

    #[test]
    fn aversive_event_drops_level() {
        let mut s = Serotonin::new();
        let before = s.level();
        s.register_aversive(0.8);
        assert!(s.level() < before, "5-HT should drop after aversive event");
    }

    #[test]
    fn reward_raises_level() {
        let mut s = Serotonin::new();
        let before = s.level();
        s.register_reward(0.8);
        assert!(s.level() > before, "5-HT should rise after reward");
    }

    #[test]
    fn exploitation_bias_tracks_level() {
        let mut s = Serotonin::new();
        s.level = 0.2;
        assert!((s.exploitation_bias() - 0.2).abs() < 1e-6);
        s.level = 0.9;
        assert!((s.exploitation_bias() - 0.9).abs() < 1e-6);
    }

    #[test]
    fn patience_increases_monotonically() {
        let mut s = Serotonin::new();
        s.level = 0.0;
        let p_low = s.patience();
        s.level = 1.0;
        let p_high = s.patience();
        assert!(p_high > p_low);
        assert!((p_low - 0.5).abs() < 1e-6);
        assert!((p_high - 2.0).abs() < 1e-6);
    }

    #[test]
    fn tick_relaxes_to_baseline() {
        let mut s = Serotonin::new();
        s.stimulate(0.4);
        let high = s.level();
        assert!(high > s.baseline());
        // 5τ ≈ 50 s = 500 cycles at 100 ms each.
        for _ in 0..500 {
            s.tick(100.0);
        }
        assert!(
            (s.level() - s.baseline()).abs() < 0.02,
            "5-HT should relax close to baseline after 5τ, got {}",
            s.level()
        );
    }

    #[test]
    fn chronic_stress_drifts_baseline_down() {
        let mut s = Serotonin::new();
        let base_before = s.baseline;
        // Stress at 1.0 sustained для большого dt.
        // SEROTONIN_HOMEOSTATIC_DRIFT_PER_MS = 1e-7, target shift = -0.2.
        // С dt_ms=1e7 (~2.7 hours) delta ≈ -0.2.
        s.drift_baseline(1.0, 1e7);
        assert!(
            s.baseline < base_before,
            "Baseline should drift down под sustained stress"
        );
    }
}
