//! CIG — Curiosity / Intrinsic Goal decomposition.
//!
//! Reference: friend's research / NeurIPS 2024 lineage of intrinsic-
//! motivation papers. Curiosity is not a single scalar — it's a
//! weighted combination of distinct drives, each measuring a different
//! aspect of "what should I attend to next." Older Polaris collapsed
//! everything into Hypothalamus.Curiosity, which fires on raw
//! prediction error. That conflates signals that should be measured
//! separately:
//!
//!   - Epistemic gain: how much would this experience reduce my
//!     uncertainty about the world model? Proxy: KL-divergence drift
//!     between current and recent posterior. High drift = the world
//!     is currently generating updates I haven't absorbed yet, so the
//!     experience is informationally rich.
//!
//!   - Empowerment: how many distinguishable future trajectories does
//!     the current state preserve? Proxy: hidden-state diversity
//!     (mean |h| × std(h)). High diversity = the organism is in a
//!     flexible state from which many futures are reachable.
//!
//!   - Novelty: how unfamiliar is THIS observation specifically?
//!     Proxy: PCL-suppressed prediction error (Sprint #12). High
//!     novelty = the input is unusual relative to recent baseline.
//!
//!   - Surprise: how poorly did my last prediction match? Proxy: raw
//!     prediction error. High surprise = there was something I
//!     genuinely didn't model, even if it's now "expected."
//!
//! These four components decouple the curiosity drive into observable
//! and tunable factors. Sprint #13 wires them as telemetry — the
//! existing Hypothalamus.Curiosity continues to drive behaviour, but
//! CIG makes the four signals visible so future sprints can re-weight
//! them or expose them to the dashboard.

use serde::{Deserialize, Serialize};

/// Default weights for combining the four factors into a single
/// curiosity score. Calibrated so each factor contributes between
/// 0 and 1 in typical operation, summing to roughly 1.0 when all
/// factors are "moderately interesting." Tunable per deployment.
pub const W_EPISTEMIC: f32 = 0.30;
pub const W_EMPOWERMENT: f32 = 0.20;
pub const W_NOVELTY: f32 = 0.30;
pub const W_SURPRISE: f32 = 0.20;

/// Four decomposed curiosity factors, each in [0, ~1].
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct CigFactors {
    pub epistemic: f32,
    pub empowerment: f32,
    pub novelty: f32,
    pub surprise: f32,
}

impl CigFactors {
    /// Combine into a single weighted curiosity score in [0, ~1].
    pub fn combined(&self) -> f32 {
        W_EPISTEMIC * self.epistemic
            + W_EMPOWERMENT * self.empowerment
            + W_NOVELTY * self.novelty
            + W_SURPRISE * self.surprise
    }

    /// Which factor dominates? Returns the variant name as a string
    /// for dashboard / introspection.
    pub fn dominant(&self) -> &'static str {
        let weighted = [
            ("epistemic", W_EPISTEMIC * self.epistemic),
            ("empowerment", W_EMPOWERMENT * self.empowerment),
            ("novelty", W_NOVELTY * self.novelty),
            ("surprise", W_SURPRISE * self.surprise),
        ];
        weighted
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|x| x.0)
            .unwrap_or("epistemic")
    }
}

/// Rolling averages of the four factors, for smooth telemetry. Updated
/// every cycle.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CigDecomposer {
    pub current: CigFactors,
    pub ema: CigFactors,
    pub alpha: f32,
    pub total_observations: u64,
}

impl Default for CigDecomposer {
    fn default() -> Self {
        Self {
            current: CigFactors::default(),
            ema: CigFactors::default(),
            alpha: 0.05, // ~20-cycle EMA
            total_observations: 0,
        }
    }
}

impl CigDecomposer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute factors from raw signals and update the rolling state.
    /// Inputs:
    ///   kl_drift: from immune.drift.mean_kl() — bounded, scale already
    ///             roughly [0, 5]. We squash to [0, 1] by clamping at 1.
    ///   h_diversity: rough scalar measuring how spread-out the hidden
    ///                state is (e.g. mean(|h|) * std(|h|)). Unbounded
    ///                in principle; clamped at 1.0 here.
    ///   novelty_error: PCL-suppressed prediction error magnitude
    ///                  (Sprint #12). Already non-negative, clamp at 1.
    ///   raw_surprise: raw prediction error magnitude. Clamp at 1.
    pub fn observe(
        &mut self,
        kl_drift: f32,
        h_diversity: f32,
        novelty_error: f32,
        raw_surprise: f32,
    ) {
        // Sprint #19 fix — kl_drift's documented domain is roughly
        // [0, 5]. Previous version clamped to [0, 1], which threw
        // away 80% of dynamic range — epistemic factor saturated at
        // 1.0 the moment KL exceeded 1.0 and stopped distinguishing
        // "drifting" from "completely confused." Rescale by /5.
        let f = CigFactors {
            epistemic: (kl_drift / 5.0).max(0.0).min(1.0),
            empowerment: h_diversity.max(0.0).min(1.0),
            novelty: novelty_error.max(0.0).min(1.0),
            surprise: raw_surprise.max(0.0).min(1.0),
        };
        self.current = f.clone();
        // EMA update.
        let a = self.alpha;
        self.ema.epistemic = (1.0 - a) * self.ema.epistemic + a * f.epistemic;
        self.ema.empowerment = (1.0 - a) * self.ema.empowerment + a * f.empowerment;
        self.ema.novelty = (1.0 - a) * self.ema.novelty + a * f.novelty;
        self.ema.surprise = (1.0 - a) * self.ema.surprise + a * f.surprise;
        self.total_observations += 1;
    }
}

/// Helper: cheap diversity proxy from a slice of activations.
/// Returns mean(|h|) · std(|h|), bounded to [0, 1] in typical use.
pub fn h_diversity(h: &[f32]) -> f32 {
    if h.is_empty() {
        return 0.0;
    }
    let mut sum_abs = 0.0;
    let mut sum_sq = 0.0;
    let n = h.len() as f32;
    for &x in h {
        let a = x.abs();
        sum_abs += a;
        sum_sq += a * a;
    }
    let mean = sum_abs / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let std = var.sqrt();
    (mean * std).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_is_in_range() {
        let f = CigFactors {
            epistemic: 0.5,
            empowerment: 0.5,
            novelty: 0.5,
            surprise: 0.5,
        };
        let c = f.combined();
        // Sum of weights is 1.0, so combined of 0.5-0.5-0.5-0.5 should be 0.5.
        assert!((c - 0.5).abs() < 1e-5);
    }

    #[test]
    fn dominant_returns_max() {
        let f = CigFactors {
            epistemic: 0.1,
            empowerment: 0.1,
            novelty: 0.9,
            surprise: 0.1,
        };
        assert_eq!(f.dominant(), "novelty");
        let f = CigFactors {
            epistemic: 0.9,
            empowerment: 0.1,
            novelty: 0.1,
            surprise: 0.1,
        };
        assert_eq!(f.dominant(), "epistemic");
    }

    #[test]
    fn ema_smooths_observations() {
        let mut d = CigDecomposer::new();
        // Sprint #19 — kl_drift is rescaled /5 (its raw domain is
        // [0, 5]), so feeding 0.5 lands at 0.1 in the epistemic
        // factor. The other three factors keep [0, 1] semantics.
        for _ in 0..1000 {
            d.observe(0.5, 0.5, 0.5, 0.5);
        }
        assert!(
            (d.ema.epistemic - 0.1).abs() < 0.05,
            "epistemic should converge to 0.5/5=0.1, got {}",
            d.ema.epistemic
        );
        assert!((d.ema.empowerment - 0.5).abs() < 0.05);
        assert!((d.ema.novelty - 0.5).abs() < 0.05);
        assert!((d.ema.surprise - 0.5).abs() < 0.05);
    }

    #[test]
    fn h_diversity_is_zero_for_uniform() {
        let h = vec![0.5_f32; 16];
        // mean=0.5, std=0 → diversity=0
        assert!(h_diversity(&h) < 1e-5);
    }

    #[test]
    fn h_diversity_grows_with_spread() {
        let h_uniform = vec![0.5_f32; 16];
        let mut h_spread = vec![0.0_f32; 16];
        for (i, x) in h_spread.iter_mut().enumerate() {
            *x = if i % 2 == 0 { 0.0 } else { 1.0 };
        }
        assert!(h_diversity(&h_spread) > h_diversity(&h_uniform));
    }

    #[test]
    fn observe_clamps_inputs() {
        let mut d = CigDecomposer::new();
        d.observe(10.0, 5.0, 2.0, 3.0);
        // All factors should be clamped to <=1
        assert!(d.current.epistemic <= 1.0);
        assert!(d.current.empowerment <= 1.0);
        assert!(d.current.novelty <= 1.0);
        assert!(d.current.surprise <= 1.0);
    }
}
