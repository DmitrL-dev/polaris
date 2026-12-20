//! PCL — Predictive-Coding Lateral spike suppression.
//!
//! Reference: NeurIPS 2024 / friend's research — Predictive-Coding
//! Lateral filter. Classic predictive coding produces a prediction-
//! error spike whenever the input changes, regardless of whether the
//! change was novel or merely repetitive. This pollutes the surprise
//! signal: every familiar input registers as "surprise = full
//! magnitude," and the downstream curiosity / eureka / drift
//! consumers get spammed with non-novelty.
//!
//! PCL adds a fast lateral baseline that approximates "what the
//! organism has been seeing lately." Novelty is what's *above* the
//! baseline. Mathematically:
//!
//!     baseline ← (1 - α) · baseline + α · |raw_error|
//!     suppressed_error = max(0, |raw_error| - β · baseline)
//!
//! With α small enough to track behavioural state changes (~50-cycle
//! time constant) and β just under 1.0 so true Dragon King errors
//! still pass through. The raw error is preserved for the immune
//! system's tail-statistics — those need the absolute distribution.
//! The suppressed signal feeds curiosity, eureka detection, and
//! drive-coupled reward.
//!
//! This module is small and standalone — no dependencies on the rest
//! of Polaris. Wired into Organism::run_cycle right after
//! prediction_error is computed.

use serde::{Deserialize, Serialize};

/// EMA blend factor for the baseline. 0.02 → ~50-cycle time constant.
pub const DEFAULT_BASELINE_ALPHA: f32 = 0.02;

/// Suppression strength. 0.9 means we subtract 90% of the baseline
/// magnitude from each raw error; the remaining 10% leaves headroom
/// for "real" surprise above what's already familiar. β = 1.0 would
/// make EVERY error look novel after a long quiet period; β = 0.0
/// disables PCL.
pub const DEFAULT_SUPPRESSION_BETA: f32 = 0.9;

/// Hard floor on the baseline so a single zero-error cycle can't
/// reset it to nothing and re-spike on the next cycle.
pub const BASELINE_FLOOR: f32 = 1e-4;

/// Cap on baseline so a divergent run doesn't push it to infinity and
/// then suppress everything.
pub const BASELINE_CEIL: f32 = 100.0;

/// Sprint #21 — number of cycles over which β ramps from 0 to its
/// configured value at startup. Calibrated to match the ~50-cycle
/// time constant of the baseline EMA (α=0.02), so by the time β is
/// fully active the baseline has acquired real signal.
pub const PRE_WARM_CYCLES: usize = 50;

/// PCL filter — one instance per organism.
///
/// Sprint #20 — every field carries `#[serde(default)]` so partial
/// snapshots from older organism versions deserialise into a sane
/// freshly-initialised state.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PclFilter {
    /// Rolling baseline of recent prediction-error magnitude.
    #[serde(default = "default_baseline")]
    pub baseline: f32,
    /// EMA blend factor.
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    /// Suppression strength.
    #[serde(default = "default_beta")]
    pub beta: f32,
    /// Total suppression events ever (raw > 0 but suppressed = 0).
    #[serde(default)]
    pub total_suppressions: u64,
    /// Total observations ever.
    #[serde(default)]
    pub total_observations: u64,
}

// Sprint #21 — baseline default is BASELINE_FLOOR; warm-up bias is
// handled via effective_beta() ramp instead of pre-warming baseline.
fn default_baseline() -> f32 {
    BASELINE_FLOOR
}
fn default_alpha() -> f32 {
    DEFAULT_BASELINE_ALPHA
}
fn default_beta() -> f32 {
    DEFAULT_SUPPRESSION_BETA
}

impl Default for PclFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl PclFilter {
    pub fn new() -> Self {
        // Sprint #21 fix (Bug-hunt #2) — pre-warm via β-ramp instead
        // of baseline-warming. Sprint #20 set baseline=0.5, but for
        // organisms whose typical |raw_error| is much smaller (~0.05),
        // β=0.9 × 0.5 = 0.45 hugely exceeds the signal and suppressed
        // = 0 for the first 50 cycles — sign-flipped warmup bias.
        // Now we start with baseline at the floor AND β=0, ramping β
        // up over the first PRE_WARM_CYCLES = 50 cycles. This keeps
        // novelty_error ≈ |raw_error| during warmup (no bias
        // either direction) and tightens the filter as the baseline
        // EMA acquires real signal.
        Self {
            baseline: BASELINE_FLOOR,
            alpha: DEFAULT_BASELINE_ALPHA,
            beta: DEFAULT_SUPPRESSION_BETA,
            total_suppressions: 0,
            total_observations: 0,
        }
    }

    /// Sprint #21 — effective β for the current observation count.
    /// Ramps linearly from 0 to `self.beta` over PRE_WARM_CYCLES,
    /// after which it's just `self.beta`.
    fn effective_beta(&self) -> f32 {
        if self.total_observations >= PRE_WARM_CYCLES as u64 {
            return self.beta;
        }
        let frac = self.total_observations as f32 / PRE_WARM_CYCLES as f32;
        self.beta * frac
    }

    /// Process one prediction error. Updates baseline and returns the
    /// PCL-suppressed error magnitude (≥ 0). Sign is dropped — PCL
    /// works on |error| because the surprise signal is direction-free.
    /// Caller can re-apply the original sign if needed.
    pub fn observe(&mut self, raw_error: f32) -> f32 {
        // Sprint #19 fix — guard against NaN / Inf inputs. A NaN
        // raw_error would propagate into baseline (rescued by max
        // floor) but the suppressed return would still be NaN,
        // contaminating CIG novelty, Hypothalamus prediction_error,
        // drive coupling, metabolism adenosine pressure, and more.
        // Treat non-finite as zero — no signal available this cycle.
        let mag = if raw_error.is_finite() {
            raw_error.abs()
        } else {
            0.0
        };
        // Update baseline first (so this cycle's reading contributes).
        self.baseline = ((1.0 - self.alpha) * self.baseline + self.alpha * mag)
            .max(BASELINE_FLOOR)
            .min(BASELINE_CEIL);
        // Sprint #21 — use effective_beta to ramp suppression up over
        // the first PRE_WARM_CYCLES, avoiding both warmup biases.
        let beta_eff = self.effective_beta();
        let suppressed = (mag - beta_eff * self.baseline).max(0.0);
        self.total_observations += 1;
        // Count this as a suppression if PCL knocked the signal down by
        // at least half — captures both fully-zeroed and merely-attenuated
        // events. Threshold 0.5 chosen so a 90%-suppressed steady-state
        // (typical) registers, while a barely-noisier-than-baseline
        // novelty event does not.
        if mag > BASELINE_FLOOR * 2.0 && suppressed < 0.5 * mag {
            self.total_suppressions += 1;
        }
        suppressed
    }

    /// Suppression rate over lifetime — 0..1. High values mean the
    /// organism is in a predictable regime; low values mean every
    /// event is novel (early life, post-rewrite, or genuine
    /// distributional shift).
    pub fn suppression_rate(&self) -> f32 {
        if self.total_observations == 0 {
            return 0.0;
        }
        self.total_suppressions as f32 / self.total_observations as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_tracks_input() {
        let mut f = PclFilter::new();
        for _ in 0..500 {
            f.observe(0.5);
        }
        // After many cycles of 0.5, baseline should be near 0.5.
        assert!(
            (f.baseline - 0.5).abs() < 0.05,
            "baseline {} should be ~0.5",
            f.baseline
        );
    }

    #[test]
    fn suppresses_steady_state() {
        let mut f = PclFilter::new();
        // Warm baseline up to 0.5.
        for _ in 0..500 {
            f.observe(0.5);
        }
        // A new 0.5 reading should suppress to roughly 0.5 - 0.9*0.5 = 0.05.
        let s = f.observe(0.5);
        assert!(
            s < 0.1,
            "steady-state suppressed should be near 0, got {}",
            s
        );
    }

    #[test]
    fn novelty_passes_through() {
        let mut f = PclFilter::new();
        for _ in 0..500 {
            f.observe(0.5);
        }
        // Sudden 5.0 spike — much bigger than baseline.
        let s = f.observe(5.0);
        // baseline rises by alpha * (5.0 - 0.5) = 0.09 → new baseline ~0.59
        // suppressed = 5.0 - 0.9 * 0.59 ≈ 4.47
        assert!(s > 4.0, "novelty {} should largely pass through", s);
    }

    #[test]
    fn suppression_rate_grows_in_calm() {
        let mut f = PclFilter::new();
        for _ in 0..1000 {
            f.observe(0.5);
        }
        // Most observations after the first ~50 should be suppressed
        // because raw == beta * baseline + tiny.
        assert!(
            f.suppression_rate() > 0.5,
            "calm regime should have high suppression rate, got {}",
            f.suppression_rate()
        );
    }

    #[test]
    fn baseline_does_not_diverge() {
        let mut f = PclFilter::new();
        for _ in 0..10_000 {
            f.observe(1e6);
        }
        assert!(f.baseline <= BASELINE_CEIL + 0.1);
    }
}
