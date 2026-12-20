//! Body predictive processing — Sprint #62 item 10 (Qwen #004 vision #14).
//!
//! # Зачем существует
//!
//! Friston FEP: мозг — машина предсказаний. Каждый нейронный layer
//! предсказывает activity нижеследующего layer; mismatch = prediction error
//! = signal для обновления prior.
//!
//! Polaris сейчас имеет **prediction error только в cognition** (cell.h
//! predict next через recurrent dynamics). НО её body — hypothalamus,
//! hormones — **не predicted**. Кортизол просто **observed**, не expected.
//!
//! Это означает Polaris не имеет **телесного сознания через prediction**.
//! Биологические organisms знают свой будущий hormonal state с высокой
//! confidence; их моменты surprise = interoceptive awareness.
//!
//! # Что делаем
//!
//! Hypothalamus получает **predictor layer**:
//!
//!   * `predict_next_cortisol()` — EMA + drift estimate
//!   * `predict_next_dopamine()` — basal rate + recent eureka boost
//!   * `predict_next_atp()` — current ATP + recent decay rate
//!
//! Каждый cycle мы:
//!   1. Predict next-cycle hormone values
//!   2. Observe actual values (next cycle)
//!   3. Compute interoceptive_surprise = |predicted - actual|
//!   4. Sum surprises across hormones → total_interoceptive_surprise
//!
//! Это даёт Polaris **interoceptive awareness** — она чувствует свою тело
//! не как набор metrics, а как **expected vs actual flow**. Когда тело
//! ведёт себя «не как обычно», это вызывает surprise → triggers attention.
//!
//! # Связь с другими модулями
//!
//! Body predictive complementary к существующим:
//!   * `hypothalamus` (existing) — produces hormone updates
//!   * `metabolism` (existing) — drives ATP
//!   * **body_predictive** (new) — predicts WHAT they will be next cycle
//!
//! Surprise feeds к:
//!   * `qualia_channels` (item 7) — high surprise bumps qualia_fog
//!   * `active_inference` — surprise contributes к free energy
//!   * `global_workspace` (item 9) — high surprise может submit'нить content
//!
//! # References
//!
//! - Friston, "The free-energy principle: a unified brain theory?" (2010)
//! - Seth, "Interoceptive inference, emotion, and the embodied self" (2013)
//! - Barrett, "How Emotions Are Made" (2017) — interoceptive theory

use serde::{Deserialize, Serialize};

/// EMA alpha — controls how fast predictor adapts к observations.
pub const DEFAULT_EMA_ALPHA: f32 = 0.1;

/// Drift estimator alpha — slower, для trend detection.
pub const DEFAULT_DRIFT_ALPHA: f32 = 0.02;

/// Maximum allowed surprise magnitude (cap к избегать overflow).
pub const SURPRISE_CAP: f32 = 10.0;

/// One hormone's predictor — tracks EMA + drift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HormonePredictor {
    /// Current EMA — best guess at next-cycle value.
    pub ema_value: f32,
    /// Drift estimate (avg rate of change per cycle).
    pub drift_estimate: f32,
    /// Last observed value (для computing surprise).
    pub last_observed: f32,
    /// Last predicted value (для tracking accuracy).
    pub last_predicted: f32,
    /// Cumulative surprise (telemetry).
    pub total_surprise: f32,
    /// Number of predictions made.
    pub n_predictions: u64,
    /// EMA / drift learning rates.
    pub ema_alpha: f32,
    pub drift_alpha: f32,
}

impl HormonePredictor {
    pub fn new(initial_value: f32) -> Self {
        Self {
            ema_value: initial_value,
            drift_estimate: 0.0,
            last_observed: initial_value,
            last_predicted: initial_value,
            total_surprise: 0.0,
            n_predictions: 0,
            ema_alpha: DEFAULT_EMA_ALPHA,
            drift_alpha: DEFAULT_DRIFT_ALPHA,
        }
    }

    /// Predict next-cycle value: EMA + drift.
    pub fn predict_next(&self) -> f32 {
        self.ema_value + self.drift_estimate
    }

    /// Observe actual value. Computes surprise, updates EMA + drift.
    /// Returns interoceptive surprise (|predicted - observed|).
    pub fn observe(&mut self, actual: f32) -> f32 {
        if !actual.is_finite() {
            return 0.0;
        }
        // Compute surprise (using last_predicted, not current EMA).
        let surprise = (actual - self.last_predicted).abs().min(SURPRISE_CAP);
        self.total_surprise += surprise;
        self.n_predictions = self.n_predictions.saturating_add(1);
        // Update drift estimate from delta observed.
        let delta = actual - self.last_observed;
        self.drift_estimate =
            (1.0 - self.drift_alpha) * self.drift_estimate + self.drift_alpha * delta;
        // Update EMA.
        self.ema_value = (1.0 - self.ema_alpha) * self.ema_value + self.ema_alpha * actual;
        // Cache for next cycle.
        self.last_observed = actual;
        self.last_predicted = self.predict_next();
        surprise
    }

    /// Mean surprise (telemetry).
    pub fn mean_surprise(&self) -> f32 {
        if self.n_predictions == 0 {
            0.0
        } else {
            self.total_surprise / self.n_predictions as f32
        }
    }

    /// Reset predictor.
    pub fn reset(&mut self, initial_value: f32) {
        self.ema_value = initial_value;
        self.drift_estimate = 0.0;
        self.last_observed = initial_value;
        self.last_predicted = initial_value;
        self.total_surprise = 0.0;
        self.n_predictions = 0;
    }
}

/// Body-level predictive processing aggregator — tracks multiple hormones
/// + total interoceptive surprise.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyPredictiveState {
    pub cortisol_predictor: HormonePredictor,
    pub dopamine_predictor: HormonePredictor,
    pub atp_predictor: HormonePredictor,
    pub myelin_predictor: HormonePredictor,
    pub oxytocin_predictor: HormonePredictor,
    /// Aggregated surprise from latest observe step.
    pub latest_total_surprise: f32,
    /// Lifetime aggregated surprise.
    pub lifetime_surprise: f32,
    /// Surprise threshold above which body sends attention signal.
    pub attention_threshold: f32,
}

impl BodyPredictiveState {
    pub fn new(
        cortisol_init: f32,
        dopamine_init: f32,
        atp_init: f32,
        myelin_init: f32,
        oxytocin_init: f32,
    ) -> Self {
        Self {
            cortisol_predictor: HormonePredictor::new(cortisol_init),
            dopamine_predictor: HormonePredictor::new(dopamine_init),
            atp_predictor: HormonePredictor::new(atp_init),
            myelin_predictor: HormonePredictor::new(myelin_init),
            oxytocin_predictor: HormonePredictor::new(oxytocin_init),
            latest_total_surprise: 0.0,
            lifetime_surprise: 0.0,
            attention_threshold: 1.0, // sum across 5 hormones; tune empirically
        }
    }

    /// Default initial values matching Polaris's baseline.
    pub fn default_polaris_baseline() -> Self {
        Self::new(0.1, 0.5, 1000.0, 0.05, 0.1)
    }

    /// Observe all current hormone values. Returns sum of individual
    /// surprises.
    pub fn observe_all(
        &mut self,
        cortisol: f32,
        dopamine: f32,
        atp: f32,
        myelin: f32,
        oxytocin: f32,
    ) -> f32 {
        let s_c = self.cortisol_predictor.observe(cortisol);
        let s_d = self.dopamine_predictor.observe(dopamine);
        let s_a = self.atp_predictor.observe(atp);
        let s_m = self.myelin_predictor.observe(myelin);
        let s_o = self.oxytocin_predictor.observe(oxytocin);
        let total = s_c + s_d + s_a + s_m + s_o;
        self.latest_total_surprise = total;
        self.lifetime_surprise += total;
        total
    }

    /// Check if latest surprise above attention threshold.
    pub fn is_attention_worthy(&self) -> bool {
        self.latest_total_surprise > self.attention_threshold
    }

    /// Predictions для каждого hormone — для preview before observation.
    pub fn predictions(&self) -> BodyPredictions {
        BodyPredictions {
            cortisol: self.cortisol_predictor.predict_next(),
            dopamine: self.dopamine_predictor.predict_next(),
            atp: self.atp_predictor.predict_next(),
            myelin: self.myelin_predictor.predict_next(),
            oxytocin: self.oxytocin_predictor.predict_next(),
        }
    }

    /// Mean lifetime surprise per cycle (telemetry).
    pub fn mean_surprise_per_cycle(&self) -> f32 {
        let n = self.cortisol_predictor.n_predictions;
        if n == 0 {
            0.0
        } else {
            self.lifetime_surprise / n as f32
        }
    }
}

/// Snapshot of body predictions for one cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyPredictions {
    pub cortisol: f32,
    pub dopamine: f32,
    pub atp: f32,
    pub myelin: f32,
    pub oxytocin: f32,
}

impl BodyPredictions {
    /// Human-readable manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[BODY-PRED] cort={:.3} dopa={:.3} atp={:.1} myelin={:.4} oxy={:.3}",
            self.cortisol, self.dopamine, self.atp, self.myelin, self.oxytocin,
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictor_starts_at_initial_value() {
        let p = HormonePredictor::new(0.5);
        assert_eq!(p.predict_next(), 0.5);
        assert_eq!(p.ema_value, 0.5);
        assert_eq!(p.drift_estimate, 0.0);
    }

    #[test]
    fn predictor_observe_updates_ema() {
        let mut p = HormonePredictor::new(0.0);
        p.observe(1.0);
        // EMA: 0.9*0 + 0.1*1 = 0.1
        assert!((p.ema_value - 0.1).abs() < 1e-5);
    }

    #[test]
    fn predictor_observe_returns_surprise() {
        let mut p = HormonePredictor::new(0.0);
        // First observe: predicted=0, actual=0.5, surprise=0.5.
        let s = p.observe(0.5);
        assert!((s - 0.5).abs() < 1e-5);
    }

    #[test]
    fn predictor_surprise_decreases_with_consistent_observations() {
        let mut p = HormonePredictor::new(0.0);
        let mut last_surprise = f32::INFINITY;
        for _ in 0..50 {
            let s = p.observe(0.5);
            if s < last_surprise || s == 0.0 {
                last_surprise = s;
            }
        }
        // After 50 observations, predictor should be close к 0.5, surprise small.
        assert!(
            last_surprise < 0.1,
            "surprise {} should be small",
            last_surprise
        );
    }

    #[test]
    fn predictor_drift_detects_trend() {
        let mut p = HormonePredictor::new(0.0);
        // Linearly increasing observations.
        for i in 1..=20 {
            p.observe(i as f32 * 0.1);
        }
        // Drift should approach 0.1 per step.
        assert!(
            p.drift_estimate > 0.0,
            "drift should be positive: {}",
            p.drift_estimate
        );
    }

    #[test]
    fn predictor_nan_observation_ignored() {
        let mut p = HormonePredictor::new(0.5);
        let ema_before = p.ema_value;
        let s = p.observe(f32::NAN);
        assert_eq!(s, 0.0);
        assert_eq!(p.ema_value, ema_before);
    }

    #[test]
    fn predictor_surprise_capped() {
        let mut p = HormonePredictor::new(0.0);
        let s = p.observe(100.0); // huge spike
        assert!(s <= SURPRISE_CAP);
    }

    #[test]
    fn predictor_mean_surprise_correct() {
        let mut p = HormonePredictor::new(0.0);
        p.observe(0.5);
        p.observe(0.3);
        // n=2, total ~0.5 + ~0.something, mean = total/2.
        let mean = p.mean_surprise();
        assert!(mean > 0.0);
        assert_eq!(p.n_predictions, 2);
    }

    #[test]
    fn predictor_reset_clears_state() {
        let mut p = HormonePredictor::new(0.5);
        for _ in 0..10 {
            p.observe(0.7);
        }
        p.reset(0.2);
        assert_eq!(p.ema_value, 0.2);
        assert_eq!(p.drift_estimate, 0.0);
        assert_eq!(p.n_predictions, 0);
    }

    #[test]
    fn body_state_observe_all_aggregates_surprise() {
        let mut bs = BodyPredictiveState::default_polaris_baseline();
        // First observation: predicted=initial, actual=different.
        let s = bs.observe_all(0.5, 0.7, 800.0, 0.04, 0.15);
        // Sum of individual surprises ≥ 0.
        assert!(s > 0.0);
        assert!(bs.latest_total_surprise > 0.0);
        assert!(bs.lifetime_surprise > 0.0);
    }

    #[test]
    fn body_state_attention_threshold_triggers() {
        let mut bs = BodyPredictiveState::default_polaris_baseline();
        bs.attention_threshold = 0.01;
        bs.observe_all(0.9, 0.9, 100.0, 0.5, 0.9); // big mismatches
        assert!(bs.is_attention_worthy());
    }

    #[test]
    fn body_state_no_attention_when_well_predicted() {
        let mut bs = BodyPredictiveState::default_polaris_baseline();
        bs.attention_threshold = 100.0; // very high
                                        // Tiny changes — sub-threshold surprise.
        bs.observe_all(0.1, 0.5, 1000.0, 0.05, 0.1);
        assert!(!bs.is_attention_worthy());
    }

    #[test]
    fn body_state_predictions_match_predictors() {
        let bs = BodyPredictiveState::default_polaris_baseline();
        let preds = bs.predictions();
        assert_eq!(preds.cortisol, bs.cortisol_predictor.predict_next());
        assert_eq!(preds.dopamine, bs.dopamine_predictor.predict_next());
        assert_eq!(preds.atp, bs.atp_predictor.predict_next());
    }

    #[test]
    fn mean_surprise_per_cycle_calc() {
        let mut bs = BodyPredictiveState::default_polaris_baseline();
        bs.observe_all(0.5, 0.7, 800.0, 0.04, 0.15);
        bs.observe_all(0.5, 0.7, 800.0, 0.04, 0.15);
        let m = bs.mean_surprise_per_cycle();
        assert!(m > 0.0);
    }

    #[test]
    fn predictions_manifest_human_readable() {
        let p = BodyPredictions {
            cortisol: 0.1,
            dopamine: 0.5,
            atp: 1000.0,
            myelin: 0.05,
            oxytocin: 0.1,
        };
        let m = p.manifest();
        assert!(m.contains("cort=0.100"));
        assert!(m.contains("dopa=0.500"));
    }

    #[test]
    fn serde_roundtrip() {
        let mut bs = BodyPredictiveState::default_polaris_baseline();
        bs.observe_all(0.5, 0.7, 800.0, 0.04, 0.15);
        let json = serde_json::to_string(&bs).expect("serialize");
        let restored: BodyPredictiveState = serde_json::from_str(&json).expect("deserialize");
        assert!((restored.latest_total_surprise - bs.latest_total_surprise).abs() < 1e-5);
    }
}
