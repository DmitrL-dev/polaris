//! Adaptive Linearity Injection — break activation saturation.
//!
//! Reference: NeurIPS 2024 / friend's research on nonlinear activation
//! recovery. Recurrent nets with tanh/ReLU activations can fall into
//! "saturated regimes" where the activation function operates entirely
//! in its flat region (|tanh| → 1 or ReLU all-zero). In that regime
//! the local gradient is near zero and learning halts — the
//! Polaris-specific failure mode that surfaces as anti-loop / metacog
//! stagnation alerts.
//!
//! The fix: blend a fractional pass-through identity into the
//! activation during stagnation, restoring gradient. As learning
//! resumes (no more anti-loop fires), taper the injection back to
//! zero. The injected term is "linear" in the sense that ∂h/∂x is
//! identity along that path, bypassing the saturated nonlinearity.
//!
//! In Polaris this hooks into the metacog.observe → anti_loop_reset
//! signal: every detected stagnation increases α, and a sliding
//! window of "no recent stagnations" decays it. The injector then
//! applies a blend to h_new before downstream consumers see it.
//!
//! Sprint #14 of the May 2026 mega-sprint.

use ndarray::Array1;
use serde::{Deserialize, Serialize};

/// How much α grows on each stagnation event. Saturates at α_cap.
pub const ALPHA_RISE_PER_STAGNATION: f32 = 0.05;

/// Per-cycle decay rate when no stagnation. 0.995 gives ~140-cycle
/// half-life — fast enough to fade once learning resumes, slow enough
/// that a transient single-cycle improvement doesn't immediately
/// abandon the injection.
pub const ALPHA_DECAY: f32 = 0.995;

/// Maximum injection strength. 0.30 is the upper bound where the
/// linear term contributes 30% of the post-blend h, preserving 70%
/// of the cell's nonlinear dynamics. Above this the cell stops being
/// recurrent in a meaningful sense.
pub const ALPHA_CAP: f32 = 0.30;

/// Below this α the injector is effectively off and inject() short-
/// circuits to a no-op. Saves the per-cycle blend cost when no
/// stagnation pressure is present.
pub const ALPHA_FLOOR: f32 = 0.005;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LinearityInjector {
    /// Current injection strength in [0, ALPHA_CAP].
    pub alpha: f32,
    pub rise_per_stag: f32,
    pub decay: f32,
    pub cap: f32,
    /// Lifetime stats.
    #[serde(default)]
    pub total_stagnations_seen: u64,
    #[serde(default)]
    pub total_injection_cycles: u64,
}

impl Default for LinearityInjector {
    fn default() -> Self {
        Self {
            alpha: 0.0,
            rise_per_stag: ALPHA_RISE_PER_STAGNATION,
            decay: ALPHA_DECAY,
            cap: ALPHA_CAP,
            total_stagnations_seen: 0,
            total_injection_cycles: 0,
        }
    }
}

impl LinearityInjector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Advance one cycle. If stagnation_detected fires, raise α; else
    /// decay it. Call this every cycle, BEFORE inject().
    pub fn tick(&mut self, stagnation_detected: bool) {
        if stagnation_detected {
            self.alpha = (self.alpha + self.rise_per_stag).min(self.cap);
            self.total_stagnations_seen += 1;
        } else {
            self.alpha = (self.alpha * self.decay).max(0.0);
        }
    }

    /// Apply the linearity injection to h_new in place.
    /// `raw_input_padded` must be the same length as h_new (caller
    /// pads input to d_model before forward pass — same vector can be
    /// passed here). When α is below ALPHA_FLOOR the call is a no-op
    /// and returns false; otherwise returns true.
    ///
    /// Blend formula:  h_blended = (1 - α) · h_new + α · raw
    pub fn inject(&mut self, h_new: &mut Array1<f32>, raw_input_padded: &Array1<f32>) -> bool {
        if self.alpha < ALPHA_FLOOR {
            return false;
        }
        let n = h_new.len().min(raw_input_padded.len());
        let one_minus = 1.0 - self.alpha;
        for i in 0..n {
            h_new[i] = one_minus * h_new[i] + self.alpha * raw_input_padded[i];
        }
        self.total_injection_cycles += 1;
        true
    }

    /// Force α to zero. Use after a successful structural rewrite
    /// (apoptosis, primitive application) to avoid carrying old
    /// stagnation pressure into the new architecture.
    pub fn reset(&mut self) {
        self.alpha = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_rises_on_stagnation() {
        let mut inj = LinearityInjector::new();
        for _ in 0..3 {
            inj.tick(true);
        }
        assert!(inj.alpha > 0.0);
        assert!(inj.alpha <= inj.cap);
    }

    #[test]
    fn alpha_caps() {
        let mut inj = LinearityInjector::new();
        for _ in 0..1000 {
            inj.tick(true);
        }
        assert!((inj.alpha - inj.cap).abs() < 1e-5);
    }

    #[test]
    fn alpha_decays_in_calm() {
        let mut inj = LinearityInjector::new();
        for _ in 0..10 {
            inj.tick(true);
        }
        let high = inj.alpha;
        for _ in 0..500 {
            inj.tick(false);
        }
        assert!(
            inj.alpha < high * 0.1,
            "decayed from {} to {}",
            high,
            inj.alpha
        );
    }

    #[test]
    fn inject_is_noop_when_alpha_low() {
        let mut inj = LinearityInjector::new();
        let mut h = Array1::from_vec(vec![0.5, 0.5, 0.5]);
        let raw = Array1::from_vec(vec![1.0, 1.0, 1.0]);
        assert!(!inj.inject(&mut h, &raw));
        assert_eq!(h[0], 0.5);
    }

    #[test]
    fn inject_blends_when_active() {
        let mut inj = LinearityInjector::new();
        for _ in 0..5 {
            inj.tick(true);
        }
        let mut h = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let raw = Array1::from_vec(vec![1.0, 1.0, 1.0]);
        inj.inject(&mut h, &raw);
        // h was 0; raw is 1; blend should equal alpha.
        assert!(
            (h[0] - inj.alpha).abs() < 1e-5,
            "h={} alpha={}",
            h[0],
            inj.alpha
        );
    }

    #[test]
    fn reset_clears_alpha() {
        let mut inj = LinearityInjector::new();
        for _ in 0..10 {
            inj.tick(true);
        }
        assert!(inj.alpha > 0.0);
        inj.reset();
        assert_eq!(inj.alpha, 0.0);
    }
}
