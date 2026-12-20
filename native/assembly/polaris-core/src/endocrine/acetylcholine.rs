//! Acetylcholine (ACh) — attention / learning-rate gating / encoding bias.
//!
//! Биологическая роль:
//!   - Basal forebrain → cortex projection (Mesulam 1976)
//!   - Tonic ACh кодирует «expected uncertainty» (Yu & Dayan, Neuron 2005)
//!   - Phasic ACh открывает encoding window для salient input
//!     (Hasselmo, Curr. Opin. Neurobiol. 2006)
//!   - High ACh suppresses recurrent / top-down input, favours feedforward
//!     bottom-up sensory drive — «pay attention to outside, not memory»
//!
//! Substrate analog:
//!   - `attention_gain()` ∈ [0.5, 2.0] multiplier для learning_rate в cell.rs
//!   - Phasic spike при surprise (prediction_error > threshold) → encoding
//!   - Tonic baseline (~0.3) держит learning rate близко к base value
//!
//! ## Calibration sources
//!
//! • Hasselmo & Sarter 2011 «Modes and Models of Forebrain Cholinergic
//!   Neuromodulation of Cognition» — tonic vs phasic dynamics
//! • Sarter et al., Trends Neurosci 2009 — phasic ACh decays в ~1-2 s.
//! • Disney et al., Neuron 2007 — tonic ACh half-life в cortex ≈ 5-10 s
//!   при muscarinic-dominated state.
//!
//! Substrate использует SI единицы (ms) для tau. Baseline 0.3 — middle
//! ground между «attentive» (≥0.5) и «default mode» (≤0.2).

use serde::{Deserialize, Serialize};

use super::{clamp01, ema_relax, Neuromodulator};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Baseline tonic level. Substrate без stimulus сидит около 0.3 —
/// «mildly attentive default». Reference: Disney et al. 2007 tonic
/// muscarinic activation rest-state.
pub const ACH_BASELINE: f32 = 0.3;

/// Phasic decay τ — ACh transient после salient event возвращается
/// к baseline. ~1.5 s биологически (Sarter et al. 2009). При substrate's
/// ~100 ms cycle это 15 cycles characteristic decay.
pub const ACH_PHASIC_TAU_MS: f32 = 1_500.0;

/// Phasic surge amount при maximum surprise (prediction_error = 1.0 после
/// normalization). Substrate gets +0.5 above baseline в encoding window.
pub const ACH_SURPRISE_GAIN: f32 = 0.5;

/// Salience threshold ниже которого input не вызывает ACh phasic surge.
/// Защита от шумовой накачки в quiet environment.
pub const ACH_SALIENCE_THRESHOLD: f32 = 0.15;

/// Maximum gain multiplier на learning_rate. ACh level = 1.0 → 2× LR.
/// Asymmetric: уменьшает LR ниже base когда ACh = 0 (×0.5).
pub const ACH_LR_GAIN_MIN: f32 = 0.5;
pub const ACH_LR_GAIN_MAX: f32 = 2.0;

// ─── Acetylcholine state ─────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Acetylcholine {
    /// Текущая концентрация в [0, 1].
    pub level: f32,

    /// Tonic baseline к которому level relaxes. Может быть изменён
    /// homeostat'ом (например в drowsy state baseline drops).
    pub baseline: f32,

    /// Cumulative count of phasic surges — для telemetry.
    #[serde(default)]
    pub phasic_count: u64,

    /// Последний registered surprise level — debugging / dashboard.
    #[serde(default)]
    pub last_surprise: f32,
}

impl Default for Acetylcholine {
    fn default() -> Self {
        Self {
            level: ACH_BASELINE,
            baseline: ACH_BASELINE,
            phasic_count: 0,
            last_surprise: 0.0,
        }
    }
}

impl Acetylcholine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Multiplier применяемый к base learning_rate в cell.rs::forward.
    /// Returns value in [`ACH_LR_GAIN_MIN`, `ACH_LR_GAIN_MAX`].
    ///
    /// Mapping: linear interpolation между min/max через level.
    /// При level = baseline (0.3) gain ≈ 0.95 — near-identity.
    pub fn attention_gain(&self) -> f32 {
        ACH_LR_GAIN_MIN + (ACH_LR_GAIN_MAX - ACH_LR_GAIN_MIN) * self.level
    }

    /// Регистрирует входящий surprise / salience signal. Если уровень
    /// surprise выше threshold, ACh получает phasic surge proportional
    /// к surprise magnitude.
    ///
    /// `surprise` ожидается normalized в [0, 1] (например from PCL-suppressed
    /// prediction error).
    pub fn register_surprise(&mut self, surprise: f32) {
        let s = clamp01(surprise);
        self.last_surprise = s;
        if s >= ACH_SALIENCE_THRESHOLD {
            // Phasic surge — добавляем к level, не replace.
            // Magnitude proportional к (surprise - threshold) чтобы
            // threshold-edge events не давали full surge.
            let delta =
                ACH_SURPRISE_GAIN * (s - ACH_SALIENCE_THRESHOLD) / (1.0 - ACH_SALIENCE_THRESHOLD);
            self.level = clamp01(self.level + delta);
            self.phasic_count = self.phasic_count.saturating_add(1);
        }
    }

    /// «Encoding window open» — true если ACh level выше baseline + 0.1.
    /// Используется external sites чтобы знать что substrate сейчас
    /// в режиме «учусь от outside», не «consolidating from memory».
    pub fn encoding_window_open(&self) -> bool {
        self.level >= self.baseline + 0.1
    }
}

impl Neuromodulator for Acetylcholine {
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
            ACH_PHASIC_TAU_MS,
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
    fn ach_starts_at_baseline() {
        let ach = Acetylcholine::new();
        assert!((ach.level() - ACH_BASELINE).abs() < 1e-6);
        assert!(
            (ach.attention_gain()
                - (ACH_LR_GAIN_MIN + (ACH_LR_GAIN_MAX - ACH_LR_GAIN_MIN) * ACH_BASELINE))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn surprise_above_threshold_causes_phasic_surge() {
        let mut ach = Acetylcholine::new();
        let before = ach.level();
        ach.register_surprise(0.8);
        assert!(ach.level() > before, "ACh should surge after high surprise");
        assert_eq!(ach.phasic_count, 1);
    }

    #[test]
    fn surprise_below_threshold_does_not_surge() {
        let mut ach = Acetylcholine::new();
        let before = ach.level();
        ach.register_surprise(0.05);
        assert!(
            (ach.level() - before).abs() < 1e-6,
            "ACh should not surge for sub-threshold surprise"
        );
        assert_eq!(ach.phasic_count, 0);
    }

    #[test]
    fn tick_relaxes_toward_baseline() {
        let mut ach = Acetylcholine::new();
        ach.stimulate(0.5);
        let high = ach.level();
        assert!(high > ach.baseline());
        // После 5τ (≈7.5 s) ACh должна почти полностью вернуться к baseline.
        for _ in 0..75 {
            ach.tick(100.0);
        }
        assert!(
            (ach.level() - ach.baseline()).abs() < 0.02,
            "ACh should relax close to baseline after 5τ, got {}",
            ach.level()
        );
    }

    #[test]
    fn attention_gain_monotonic_in_level() {
        let mut ach = Acetylcholine::new();
        ach.level = 0.0;
        let g_low = ach.attention_gain();
        ach.level = 1.0;
        let g_high = ach.attention_gain();
        assert!(g_high > g_low);
        assert!((g_low - ACH_LR_GAIN_MIN).abs() < 1e-6);
        assert!((g_high - ACH_LR_GAIN_MAX).abs() < 1e-6);
    }

    #[test]
    fn encoding_window_opens_after_strong_surprise() {
        let mut ach = Acetylcholine::new();
        assert!(!ach.encoding_window_open(), "should be closed at baseline");
        ach.register_surprise(0.9);
        assert!(
            ach.encoding_window_open(),
            "should open after high surprise"
        );
    }
}
