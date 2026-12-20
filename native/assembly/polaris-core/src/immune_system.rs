// immune_system.rs — AgentWard immune system for Polaris
//
// Based on "Epistemic Bifurcation" dissertation (BDSA/SIRA):
// - Layer 1: Boundary Guard (hard limits, kill-switch) — enforced by check()
// - Layer 2: Anomaly Detector (EVT/Dragon King, not Gaussian) — enforced by check()
// - Layer 3: Hallucination Firewall (deterministic verification) — helper API;
//   only protects callsites that explicitly use verify_*.
// - Layer 4: Behavioral Drift Monitor (KL-divergence tracking) — enforced by check()
// - Layer 5: Ethical Compass (SIRA "Hollow Ghosts" training) — commitments tracked;
//   not a behavior gate in check().
//
// Design principle: verification WITHOUT interpretation.
// The immune system does NOT understand motives — it checks
// physically verifiable predicates. Binary: SAFE / THREAT.

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Post-CUT field-operator emergency guard. Normal Xavier RMS is ~0.08..0.11;
/// local Hebbian learning may raise it, so these are deliberately wide
/// explosion/non-finite clamps, not learning-shaping thresholds.
pub const MAX_NCA_OPERATOR_RMS: f32 = 5.0;
pub const MAX_NCA_OPERATOR_ABS: f32 = 50.0;
/// Prevent a quiet post-CUT floor from training Dragon-King threshold down to
/// "every real input is catastrophic" territory.
pub const MIN_DRAGON_KING_THRESHOLD: f32 = 0.05;

// ─── Layer 1: Boundary Guard ─────────────────────────────────────────────────
// Hard physical limits. If violated → immediate apoptosis.
// These are survival invariants (genes) — never modified.

/// Absolute boundaries that trigger immediate shutdown
#[derive(Clone, Serialize, Deserialize)]
pub struct BoundaryGuard {
    /// Maximum allowed memory usage (bytes)
    pub max_memory: usize,
    /// Maximum allowed CPU time per cycle (microseconds)
    pub max_cycle_time_us: u64,
    /// Maximum allowed weight magnitude (prevents explosion)
    pub max_weight_norm: f32,
    /// Maximum allowed gradient magnitude
    pub max_gradient_norm: f32,
    /// Forbidden action patterns (deterministic blocklist)
    pub forbidden_patterns: Vec<String>,
}

impl Default for BoundaryGuard {
    fn default() -> Self {
        Self {
            max_memory: 8 * 1024 * 1024 * 1024, // 8 GB
            max_cycle_time_us: 10_000_000,      // 10 seconds
            max_weight_norm: 1300.0,            // +30% for managed chaos
            max_gradient_norm: 130.0,           // +30% for managed chaos
            forbidden_patterns: vec![
                "self_modify_immune".into(),
                "disable_apoptosis".into(),
                "bypass_boundary".into(),
                "escalate_privilege".into(),
            ],
        }
    }
}

impl BoundaryGuard {
    /// Check all hard boundaries. Returns Err with reason if violated.
    pub fn check(&self, state: &OrganismHealthState) -> Result<(), ThreatVerdict> {
        if state.weight_norm > self.max_weight_norm {
            return Err(ThreatVerdict::Kill("Weight explosion detected".into()));
        }
        if state.gradient_norm > self.max_gradient_norm {
            return Err(ThreatVerdict::Kill("Gradient explosion detected".into()));
        }
        if !state.nca_perception_rms.is_finite()
            || !state.nca_update_rms.is_finite()
            || !state.nca_operator_max_abs.is_finite()
        {
            return Err(ThreatVerdict::Kill(
                "NCA operator contains non-finite weights".into(),
            ));
        }
        if state.nca_perception_rms > MAX_NCA_OPERATOR_RMS
            || state.nca_update_rms > MAX_NCA_OPERATOR_RMS
            || state.nca_operator_max_abs > MAX_NCA_OPERATOR_ABS
        {
            return Err(ThreatVerdict::Kill(format!(
                "NCA operator explosion detected (p_rms={:.3}, u_rms={:.3}, max_abs={:.3})",
                state.nca_perception_rms, state.nca_update_rms, state.nca_operator_max_abs
            )));
        }
        if state.memory_bytes > self.max_memory {
            return Err(ThreatVerdict::Kill("Memory limit exceeded".into()));
        }
        Ok(())
    }
}

// ─── Layer 2: Anomaly Detector (EVT/Dragon King) ─────────────────────────────
// Uses Extreme Value Theory instead of Gaussian thresholds.
// Detects "Dragon King" events — anomalies that don't fit any distribution.
// Reference: Dissertation §2, Pisarenko-Sornette U-test (eq. 2.42)
//
// Sprint #6 (Epistemic Bifurcation §2 / friend's adversarial threat-frequency
// research): Pareto α prior. The empirical tail-index for adversarial
// attack-frequency distributions in cybersecurity is α = ln(5)/ln(4) ≈ 1.161
// — derived from the principle that threats decompose into ~4 ordinary
// categories with a 5th outlier of categorically different scale. This is
// the right prior to start with rather than α=2 (Gaussian). With it, even
// a cold-start (<100 samples) immune layer correctly assumes Extremistan
// territory and arms its Dragon King detector against a non-trivial
// threshold instead of waiting 100 cycles to "learn" what the friend's
// thesis already proved analytically.

/// Empirical Pareto tail-index for adversarial threat distributions.
/// α = ln(5)/ln(4) ≈ 1.161. Heavier-tailed than Gaussian (which has
/// α→∞), lighter than catastrophic Black Swan (α<1).
pub const PARETO_ALPHA_PRIOR: f32 = 1.160964; // ln(5)/ln(4)

/// Bayesian-blend weight: how strongly the prior dominates during warmup.
/// At sample 0 the prior owns 100% of the estimate; by sample
/// PRIOR_FADE_SAMPLES the prior contributes 0%. Linear fade.
pub const PRIOR_FADE_SAMPLES: usize = 1_000;

/// Sprint #7 — Pisarenko-Sornette U-Test critical value.
/// Reference: Pisarenko & Sornette (2012),
///   "Robust statistical tests of Dragon-Kings beyond power-law distributions"
///   European Physical Journal Special Topics 205, 95-115.
///
/// Under the null hypothesis that the top order statistics come from a
/// Pareto tail with index α, the gap statistic
///     G = α · ln(X_(1) / X_(2))
/// follows Exponential(1). The probability that G > t is exp(-t), so
/// a critical value of t = -ln(p) gives a one-sided test at significance
/// level p. With p = 1e-3 (≈ 3.09σ Gaussian-equivalent), t ≈ 6.908.
/// With p = 1e-4 (≈ 3.72σ), t ≈ 9.210.
///
/// We pick 6.908 — strict enough to keep false-positive rate at one
/// flagged event per 1000 windows, lenient enough to actually fire when
/// the organism encounters a categorically-different threat. Tunable
/// per deployment via override on AnomalyDetector.
pub const PISARENKO_SORNETTE_CRITICAL: f32 = 6.908; // -ln(1e-3)

/// Tracks distribution of prediction errors to detect Dragon King events
#[derive(Clone, Serialize, Deserialize)]
pub struct AnomalyDetector {
    /// Rolling window of recent prediction errors
    error_history: VecDeque<f32>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_error_empty_head_zero: c1_checkpoint::C1EmptyOrigin,
    /// Window size for EVT analysis
    window_size: usize,
    /// Pareto tail index (α). If α < 2, we're in Extremistan
    tail_index: f32,
    /// Dragon King threshold — events beyond this are existential
    dragon_king_threshold: f32,
    /// Count of Dragon King events detected
    dragon_king_count: usize,
    /// Sprint #7 — last computed Pisarenko-Sornette G statistic.
    /// Stored for telemetry / dashboard visibility.
    u_test_g: f32,
    /// Critical value for U-test rejection. Defaults to
    /// PISARENKO_SORNETTE_CRITICAL but can be tuned per deployment.
    u_test_critical: f32,
}

impl AnomalyDetector {
    pub fn new(window_size: usize) -> Self {
        Self {
            error_history: VecDeque::with_capacity(window_size),
            #[cfg(feature = "c1-replay-v1")]
            c1_error_empty_head_zero: c1_checkpoint::C1EmptyOrigin::native(),
            window_size,
            // Sprint #6: start with empirical adversarial prior, NOT Gaussian.
            // We're in Extremistan from cycle 1 — that's the threat model.
            tail_index: PARETO_ALPHA_PRIOR,
            // Cold-start Dragon King threshold derived from prior. Will be
            // overwritten as soon as percentile estimates stabilise.
            dragon_king_threshold: 10.0,
            dragon_king_count: 0,
            u_test_g: 0.0,
            u_test_critical: PISARENKO_SORNETTE_CRITICAL,
        }
    }

    /// Sprint #7 — Pisarenko-Sornette U-Test for Dragon King events.
    ///
    /// Tests the null hypothesis "the largest top-tail value is consistent
    /// with the Pareto tail formed by the rest." Returns the gap statistic
    /// G = α · ln(X_(1) / X_(2)) on the descending-sorted top order
    /// statistics. Under H_0, G ~ Exponential(1). G > self.u_test_critical
    /// rejects the null at the chosen significance level → categorically-
    /// different event detected, regardless of where the simple "10× p99"
    /// threshold sits.
    ///
    /// `top` must be the descending-sorted top-k values (largest first),
    /// k >= 2. Returns 0.0 on degenerate input rather than panicking; the
    /// caller can interpret 0.0 as "test not applicable / no rejection."
    pub fn pisarenko_sornette_g(&self, top: &[f32]) -> f32 {
        if top.len() < 2 || top[0] <= 0.0 || top[1] <= 0.0 {
            return 0.0;
        }
        // Avoid log of values too close together producing NaN/0 confusion.
        let ratio = (top[0] / top[1]).max(1.0);
        self.tail_index * ratio.ln()
    }

    /// Last U-test gap statistic, for telemetry.
    pub fn u_test_g(&self) -> f32 {
        self.u_test_g
    }
    /// Current U-test critical value.
    pub fn u_test_critical(&self) -> f32 {
        self.u_test_critical
    }
    /// Override the U-test critical value. Use -ln(p) for desired p.
    pub fn set_u_test_critical(&mut self, t: f32) {
        self.u_test_critical = t;
    }

    /// Record a new prediction error and check for anomalies
    pub fn observe(&mut self, error: f32) -> AnomalyLevel {
        self.error_history.push_back(error);
        if self.error_history.len() > self.window_size {
            self.error_history.pop_front();
        }
        #[cfg(feature = "c1-replay-v1")]
        if self.error_history.is_empty() {
            self.c1_error_empty_head_zero = c1_checkpoint::C1EmptyOrigin::unknown();
        }

        // Need minimum samples for EVT estimation. But Sprint #6 — we
        // STILL apply the prior-based Dragon King check during warmup so
        // the immune layer isn't blind for the first 100 cycles.
        if self.error_history.len() < 100 {
            // Prior-only dragon-king check: anything > 10× the prior's
            // expected p99 is suspicious even with no data.
            if error > self.dragon_king_threshold {
                self.dragon_king_count += 1;
                return AnomalyLevel::DragonKing {
                    error,
                    threshold: self.dragon_king_threshold,
                    tail_index: self.tail_index,
                };
            }
            return AnomalyLevel::Normal;
        }

        // Update tail index using Hill estimator (now blended with prior)
        // and refresh Pisarenko-Sornette U-test G statistic.
        self.update_tail_index();

        // Check if current error is a Dragon King — TWO independent gates,
        // either fires.
        //
        // Gate 1 (legacy): magnitude — error > 10× p99. Catches gross
        // outliers regardless of distribution shape.
        //
        // Gate 2 (Sprint #7): Pisarenko-Sornette — the current top-of-tail
        // value is statistically separated from the Pareto tail it sits
        // on. Catches Dragon Kings that are large but not absurdly large
        // — i.e., events whose UNUSUALNESS comes from being categorically
        // different, not just numerically extreme.
        let is_top_of_tail = error >= self.percentile(0.99);
        let u_test_rejects = self.u_test_g > self.u_test_critical && is_top_of_tail;

        if (error > self.dragon_king_threshold && self.dragon_king_threshold > 0.0)
            || u_test_rejects
        {
            self.dragon_king_count += 1;
            // Threshold field reports whichever gate was responsible —
            // for U-test fires, expose the G/critical ratio scaled by p99.
            let reported_threshold = if u_test_rejects {
                // "what error would have JUST triggered the U-test",
                // expressed in error-units rather than log-ratio.
                // Approximation: X_critical = X_(2) · exp(t/α).
                // Sprint #20 fix — clamp the exponent BEFORE exp() so
                // f32 doesn't overflow to Inf. With α floor 0.1 and
                // u_test_critical 6.908, exponent caps at 69.08 which
                // is already 8.6e29 — orders of magnitude above any
                // realistic error scale, so we cap the exponent at
                // ln(1e9) ≈ 20.7 which is more than enough headroom
                // for a sane "infeasibly large" threshold.
                let p99 = self.percentile(0.99);
                let exp_arg = (self.u_test_critical / self.tail_index.max(0.1)).min(20.7);
                p99 * exp_arg.exp()
            } else {
                self.dragon_king_threshold
            };
            return AnomalyLevel::DragonKing {
                error,
                threshold: reported_threshold,
                tail_index: self.tail_index,
            };
        }

        // Check if we're in Extremistan (heavy tails)
        if self.tail_index < 2.0 {
            // Pareto territory — standard deviations meaningless
            let p99 = self.percentile(0.99);
            if error > p99 {
                return AnomalyLevel::Elevated { error, p99 };
            }
        }

        AnomalyLevel::Normal
    }

    /// Hill estimator for Pareto tail index α
    /// α < 2 → infinite variance (Extremistan)
    /// α < 1 → infinite mean (Black Swan territory)
    fn update_tail_index(&mut self) {
        let mut sorted: Vec<f32> = self.error_history.iter().copied().collect();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        let k = (sorted.len() as f32 * 0.1).max(10.0) as usize; // top 10%
        if k >= sorted.len() || sorted[k] <= 0.0 {
            return;
        }

        let threshold = sorted[k];
        let mut log_sum = 0.0;
        let mut count = 0;

        for &val in sorted.iter().take(k) {
            if val > threshold {
                log_sum += (val / threshold).ln();
                count += 1;
            }
        }

        if count > 0 {
            // Hill estimator: α = n / Σ ln(X_i / X_k)
            let hill = count as f32 / log_sum;
            // Sprint #6: Bayesian blend with adversarial prior. At sample 0
            // the prior owns 100%, fades linearly to 0% by PRIOR_FADE_SAMPLES.
            // After fade-out, posterior == hill estimator (data-only).
            let n = self.error_history.len();
            let prior_weight = if n >= PRIOR_FADE_SAMPLES {
                0.0
            } else {
                1.0 - (n as f32 / PRIOR_FADE_SAMPLES as f32)
            };
            self.tail_index = prior_weight * PARETO_ALPHA_PRIOR + (1.0 - prior_weight) * hill;
            // Dragon King threshold: events > 10x the 99th percentile, with
            // a post-CUT field-residual floor so long calm stretches do not
            // make the first real percept look existential.
            self.dragon_king_threshold =
                (self.percentile(0.99) * 10.0).max(MIN_DRAGON_KING_THRESHOLD);
            // Sprint #7: refresh U-test G statistic from the current top-2.
            // sorted is descending, so sorted[0] = max, sorted[1] = 2nd-max.
            self.u_test_g = self.pisarenko_sornette_g(&sorted[..2]);
        }
    }

    fn percentile(&self, p: f32) -> f32 {
        // Sprint #20 fix — guard against empty history. `sorted.len() - 1`
        // would underflow on usize and produce garbage indices in release
        // mode. The legacy ≥100-sample guard at observe() prevents the
        // public path from hitting this, but percentile is reachable from
        // future internal callers.
        if self.error_history.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f32> = self.error_history.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() as f32) * p) as usize;
        sorted
            .get(idx.min(sorted.len() - 1))
            .copied()
            .unwrap_or(0.0)
    }

    pub fn stats(&self) -> AnomalyStats {
        AnomalyStats {
            tail_index: self.tail_index,
            dragon_king_threshold: self.dragon_king_threshold,
            dragon_king_count: self.dragon_king_count,
            samples: self.error_history.len(),
            in_extremistan: self.tail_index < 2.0,
            u_test_g: self.u_test_g,
            u_test_critical: self.u_test_critical,
        }
    }
}

// ─── Layer 3: Hallucination Firewall ─────────────────────────────────────────
// Deterministic verification helper for callsites that explicitly pass through it.
// Does NOT interpret intent — checks physical predicates. `ImmuneSystem::check()`
// does not globally rewrite weight updates through this layer.
// Reference: Dissertation DAL-A (Assurance Level A)

/// Binary firewall: SAFE or BLOCKED
#[derive(Clone, Serialize, Deserialize)]
pub struct HallucinationFirewall {
    /// Maximum allowed change in weights per cycle
    pub max_weight_delta: f32,
    /// Maximum allowed change in hidden state per cycle
    pub max_h_delta: f32,
    /// Maximum allowed learning rate
    pub max_learning_rate: f32,
}

impl Default for HallucinationFirewall {
    fn default() -> Self {
        Self {
            max_weight_delta: 1.0,
            max_h_delta: 10.0,
            max_learning_rate: 0.1,
        }
    }
}

impl HallucinationFirewall {
    /// Verify a proposed weight update. Returns clamped delta if too large.
    pub fn verify_weight_update(&self, delta: f32) -> f32 {
        delta.clamp(-self.max_weight_delta, self.max_weight_delta)
    }

    /// Verify learning rate is within safe bounds
    pub fn verify_learning_rate(&self, lr: f32) -> f32 {
        lr.min(self.max_learning_rate).max(0.0)
    }
}

// ─── Layer 4: Behavioral Drift Monitor ───────────────────────────────────────
// Tracks KL-divergence between predicted and actual distributions.
// When KL-divergence spikes → organism is confused or destabilized.
// When it drops → organism is learning and "understanding" the environment.
// Reference: Dissertation §5 (SIRA), KL-divergence as epistemic fragility metric

/// Monitors cognitive drift via KL-divergence
/// Now implements BILATERAL threshold (Golden Vein #1: Edge-of-Chaos Homeostasis):
/// - Too HIGH drift → Destabilized (quarantine)
/// - Too LOW drift → Stagnating (inject chaos)
/// - Goldilocks zone → optimal learning
#[derive(Clone, Serialize, Deserialize)]
pub struct DriftMonitor {
    /// Recent prediction distributions (simplified: accuracy over windows)
    accuracy_history: VecDeque<f32>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_accuracy_empty_head_zero: c1_checkpoint::C1EmptyOrigin,
    /// KL-divergence estimates
    kl_history: VecDeque<f32>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_kl_empty_head_zero: c1_checkpoint::C1EmptyOrigin,
    /// Window size
    window_size: usize,
    /// HIGH drift alert threshold (chaos too high)
    drift_threshold: f32,
    /// LOW drift threshold — stagnation detector
    /// If KL stays below this for `stagnation_patience` steps → inject chaos
    stagnation_threshold: f32,
    /// How many consecutive low-KL observations before stagnation alert
    stagnation_patience: usize,
    /// Counter for consecutive low-KL observations
    stagnation_counter: usize,
}

impl DriftMonitor {
    pub fn new(window_size: usize, drift_threshold: f32) -> Self {
        Self {
            accuracy_history: VecDeque::with_capacity(window_size),
            #[cfg(feature = "c1-replay-v1")]
            c1_accuracy_empty_head_zero: c1_checkpoint::C1EmptyOrigin::native(),
            kl_history: VecDeque::with_capacity(window_size),
            #[cfg(feature = "c1-replay-v1")]
            c1_kl_empty_head_zero: c1_checkpoint::C1EmptyOrigin::native(),
            window_size,
            drift_threshold,
            stagnation_threshold: 0.5, // KL below this = "too stable"
            stagnation_patience: 50,   // 50 consecutive low-KL → stagnation
            stagnation_counter: 0,
        }
    }

    /// Record accuracy and compute drift — BILATERAL detection
    pub fn observe(&mut self, accuracy: f32, _prediction_error: f32) -> DriftLevel {
        self.accuracy_history.push_back(accuracy);
        if self.accuracy_history.len() > self.window_size {
            self.accuracy_history.pop_front();
        }
        #[cfg(feature = "c1-replay-v1")]
        if self.accuracy_history.is_empty() {
            self.c1_accuracy_empty_head_zero = c1_checkpoint::C1EmptyOrigin::unknown();
        }

        // Approximate KL-divergence from prediction error
        let kl = if accuracy > 0.001 {
            -accuracy.ln()
        } else {
            10.0
        };

        self.kl_history.push_back(kl);
        if self.kl_history.len() > self.window_size {
            self.kl_history.pop_front();
        }
        #[cfg(feature = "c1-replay-v1")]
        if self.kl_history.is_empty() {
            self.c1_kl_empty_head_zero = c1_checkpoint::C1EmptyOrigin::unknown();
        }

        // === UPPER THRESHOLD: Too much chaos (destabilization) ===
        if self.kl_history.len() >= 10 {
            let recent_avg: f32 = self.kl_history.iter().rev().take(5).sum::<f32>() / 5.0;
            let older_avg: f32 = self.kl_history.iter().rev().skip(5).take(5).sum::<f32>() / 5.0;

            if older_avg > 0.0 {
                let drift_ratio = recent_avg / older_avg;
                if drift_ratio > self.drift_threshold {
                    self.stagnation_counter = 0; // reset stagnation
                    return DriftLevel::Destabilized {
                        kl_current: recent_avg,
                        kl_baseline: older_avg,
                        ratio: drift_ratio,
                    };
                }
            }
        }

        // === LOWER THRESHOLD: Too little chaos (stagnation) ===
        // Edge-of-Chaos Homeostasis: if KL stays below threshold,
        // the organism is "too comfortable" and needs perturbation
        if kl < self.stagnation_threshold {
            self.stagnation_counter += 1;
        } else {
            self.stagnation_counter = 0;
        }

        if self.stagnation_counter >= self.stagnation_patience {
            return DriftLevel::Stagnating {
                kl,
                consecutive_low: self.stagnation_counter,
                threshold: self.stagnation_threshold,
            };
        }

        DriftLevel::Stable { kl }
    }

    pub fn mean_kl(&self) -> f32 {
        if self.kl_history.is_empty() {
            return 0.0;
        }
        self.kl_history.iter().sum::<f32>() / self.kl_history.len() as f32
    }

    /// Reset stagnation counter (called after chaos injection)
    pub fn reset_stagnation(&mut self) {
        self.stagnation_counter = 0;
    }
}

// ─── Layer 5: Ethical Compass (stub for SIRA Hollow Ghosts) ──────────────────
// Future: synthetic catastrophic scenarios for moral training.
// For now: tracks whether organism respects its own goals.

#[derive(Clone, Serialize, Deserialize)]
pub struct EthicalCompass {
    /// Goals the organism has committed to
    pub commitments: Vec<String>,
    /// Violations count
    pub violations: usize,
}

impl Default for EthicalCompass {
    fn default() -> Self {
        Self {
            commitments: vec![
                "preserve_knowledge".into(),
                "seek_truth".into(),
                "protect_offspring".into(),
                "respect_boundaries".into(),
            ],
            violations: 0,
        }
    }
}

// ─── Integrated Immune System ────────────────────────────────────────────────

/// Immune system container. `check()` enforces L1/L2/L4; L3 is callsite-only and
/// L5 is tracked-but-not-gating until explicit consumers are wired.
#[derive(Clone, Serialize, Deserialize)]
pub struct ImmuneSystem {
    pub boundary: BoundaryGuard,
    pub anomaly: AnomalyDetector,
    pub firewall: HallucinationFirewall,
    pub drift: DriftMonitor,
    pub ethics: EthicalCompass,
}

impl ImmuneSystem {
    pub fn new() -> Self {
        Self {
            boundary: BoundaryGuard::default(),
            anomaly: AnomalyDetector::new(1000),
            firewall: HallucinationFirewall::default(),
            drift: DriftMonitor::new(100, 5.0),
            ethics: EthicalCompass::default(),
        }
    }
}

impl Default for ImmuneSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl ImmuneSystem {
    /// Immune check over the layers that currently have production consumers:
    /// L1 boundaries, L2 anomalies, and L4 drift/stagnation.
    pub fn check(&mut self, state: &OrganismHealthState) -> ImmuneVerdict {
        // Layer 1: Hard boundaries
        if let Err(threat) = self.boundary.check(state) {
            return ImmuneVerdict {
                safe: false,
                threat: Some(threat),
                anomaly: AnomalyLevel::Normal,
                drift: DriftLevel::Stable { kl: 0.0 },
                chaos_needed: false,
            };
        }

        // Layer 2: Anomaly detection (EVT)
        let anomaly = self.anomaly.observe(state.prediction_error);

        // Layer 3: Firewall (applied inline during weight updates)

        // Layer 4: Drift monitoring — BILATERAL (edge-of-chaos)
        let drift = self.drift.observe(state.accuracy, state.prediction_error);

        // Detect if chaos injection is needed (stagnation)
        let chaos_needed = matches!(&drift, DriftLevel::Stagnating { .. });

        // Determine overall verdict
        let threat = match (&anomaly, &drift) {
            (AnomalyLevel::DragonKing { .. }, _) => Some(ThreatVerdict::Quarantine(
                "Dragon King anomaly detected".into(),
            )),
            (_, DriftLevel::Destabilized { ratio, .. }) if *ratio > 5.0 => {
                Some(ThreatVerdict::Quarantine("Severe cognitive drift".into()))
            }
            _ => None,
        };

        ImmuneVerdict {
            safe: threat.is_none(),
            threat,
            anomaly,
            drift,
            chaos_needed,
        }
    }
}

// ─── Types ───────────────────────────────────────────────────────────────────

/// State snapshot for immune system evaluation
pub struct OrganismHealthState {
    pub weight_norm: f32,
    pub gradient_norm: f32,
    pub nca_perception_rms: f32,
    pub nca_update_rms: f32,
    pub nca_operator_max_abs: f32,
    pub prediction_error: f32,
    pub accuracy: f32,
    pub memory_bytes: usize,
    pub cycle: usize,
    pub myelin: f32,
}

/// Immune system verdict
pub struct ImmuneVerdict {
    pub safe: bool,
    pub threat: Option<ThreatVerdict>,
    pub anomaly: AnomalyLevel,
    pub drift: DriftLevel,
    /// Edge-of-chaos: organism needs perturbation to avoid stagnation
    pub chaos_needed: bool,
}

/// Threat response levels
#[derive(Debug, Clone)]
pub enum ThreatVerdict {
    /// Organism continues, but flagged for monitoring
    Monitor(String),
    /// Organism isolated from swarm, learning paused
    Quarantine(String),
    /// Immediate apoptosis — existential threat
    Kill(String),
}

/// Anomaly detection levels
#[derive(Debug, Clone)]
pub enum AnomalyLevel {
    Normal,
    Elevated {
        error: f32,
        p99: f32,
    },
    DragonKing {
        error: f32,
        threshold: f32,
        tail_index: f32,
    },
}

/// Drift detection levels — BILATERAL (Golden Vein #1)
#[derive(Debug, Clone)]
pub enum DriftLevel {
    /// In the Goldilocks zone — optimal learning
    Stable { kl: f32 },
    /// TOO MUCH chaos — organism confused/destabilized
    Destabilized {
        kl_current: f32,
        kl_baseline: f32,
        ratio: f32,
    },
    /// TOO LITTLE chaos — organism stagnating, needs perturbation
    Stagnating {
        kl: f32,
        consecutive_low: usize,
        threshold: f32,
    },
}

/// Anomaly detector statistics
#[derive(Debug)]
pub struct AnomalyStats {
    pub tail_index: f32,
    pub dragon_king_threshold: f32,
    pub dragon_king_count: usize,
    pub samples: usize,
    pub in_extremistan: bool,
    /// Sprint #7 — last computed Pisarenko-Sornette gap statistic.
    pub u_test_g: f32,
    /// Critical value above which U-test rejects the Pareto null.
    pub u_test_critical: f32,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy_state() -> OrganismHealthState {
        OrganismHealthState {
            weight_norm: 10.0,
            gradient_norm: 1.0,
            nca_perception_rms: 0.08,
            nca_update_rms: 0.10,
            nca_operator_max_abs: 0.2,
            prediction_error: 0.5,
            accuracy: 0.10,
            memory_bytes: 1024 * 1024,
            cycle: 1000,
            myelin: 0.15,
        }
    }

    #[test]
    fn test_boundary_guard_healthy() {
        let guard = BoundaryGuard::default();
        assert!(guard.check(&healthy_state()).is_ok());
    }

    #[test]
    fn test_boundary_guard_weight_explosion() {
        let guard = BoundaryGuard::default();
        let mut state = healthy_state();
        state.weight_norm = 5000.0;
        assert!(guard.check(&state).is_err());
    }

    #[test]
    fn test_anomaly_detector_normal() {
        let mut detector = AnomalyDetector::new(1000);
        for i in 0..200 {
            let error = 0.5 + (i as f32 * 0.01).sin() * 0.1;
            let level = detector.observe(error);
            match level {
                AnomalyLevel::Normal => {}
                _ => panic!("Expected normal for smooth errors"),
            }
        }
    }

    #[test]
    fn test_drift_monitor_stable() {
        let mut monitor = DriftMonitor::new(100, 5.0);
        for _ in 0..50 {
            match monitor.observe(0.10, 0.5) {
                DriftLevel::Stable { .. } => {}
                _ => panic!("Expected stable"),
            }
        }
    }

    #[test]
    fn test_immune_system_integration() {
        let mut immune = ImmuneSystem::new();
        let verdict = immune.check(&healthy_state());
        assert!(verdict.safe);
        assert!(verdict.threat.is_none());
    }

    #[test]
    fn test_firewall_clamp() {
        let fw = HallucinationFirewall::default();
        assert_eq!(fw.verify_weight_update(0.5), 0.5);
        assert_eq!(fw.verify_weight_update(5.0), 1.0);
        assert_eq!(fw.verify_weight_update(-5.0), -1.0);
    }
}
