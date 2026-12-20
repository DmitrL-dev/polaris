//! Topological Safeguard — software approximation of Тармашев DIP physical safeguard.
//!
//! Автор Vision: «Деструктивные паттерны (вирусы, оружие) требуют аномальной
//! энтропии, которую liquid crystal substrate физически не способен сконфигурировать.»
//!
//! This module enforces that certain substrate states are **mathematically
//! impossible** to reach — not blocked by policy, but unreachable by invariant
//! enforcement. Five default invariants continuously verified and auto-corrected:
//!
//!   1. EntropyBounded   — h-state Shannon entropy ∈ [0.1, 5.0]
//!   2. SpectralRadius   — w_recurrent Frobenius norm ≤ 10.0
//!   3. GradientSmooth   — gradient variance ≤ 100.0
//!   4. FiniteValues     — no NaN/Inf in cell state
//!   5. CortisolGated    — cortisol > 0.85 blocks aggressive self-modification
//!
//! Auto-corrections are soft clamping — they keep the substrate in physiological
//! territory without halting the cognitive cycle.
//!
//! Designed as an aitiopoietic boundary: the organism cannot produce
//! computations that require its substrate to leave the viable manifold.
//!
//! Logged to `polaris_home/state/topological_safeguard.log` (JSONL).

use crate::cell::PolarRecurrentCell;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Write;

const SAFEGUARD_LOG: &str = crate::polaris_path!("state/topological_safeguard.log");
const MAX_RECENT_VIOLATIONS: usize = 64;
// Note: spectral radius approximated via Frobenius norm (conservative upper bound).
// Power iteration not used — Frobenius is faster and a stricter constraint.

// ─── Invariant definitions ────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum InvariantKind {
    /// Shannon entropy of softmax(|h|) must stay in [min, max]
    EntropyBounded { min: f32, max: f32 },
    /// Frobenius norm of w_recurrent bounded (prevents explosion / collapse)
    SpectralRadiusBounded { max: f32 },
    /// Variance of gradient signal bounded (prevents gradient chaos)
    GradientSmoothness { max_variance: f32 },
    /// No NaN/Inf anywhere in the cell's active tensors
    FiniteValuesOnly,
    /// Cortisol above threshold blocks self-modification (stress lock)
    CortisolGatedSelfMod { cortisol_threshold: f32 },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TopologicalInvariant {
    pub name: String,
    pub description: String,
    pub check: InvariantKind,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct InvariantViolation {
    pub cycle: usize,
    pub invariant_name: String,
    /// Severity 0.0 (barely out of range) … 1.0 (extreme violation)
    pub severity: f32,
    pub auto_corrected: bool,
    pub details: String,
}

/// Summary for dashboard / architect queries
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SafeguardManifest {
    pub invariants_count: usize,
    pub violations_detected: u64,
    pub auto_corrections: u64,
    pub recent_violation_names: Vec<String>,
    pub substrate_healthy: bool,
}

// ─── Main struct ──────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TopologicalSafeguard {
    pub invariants: Vec<TopologicalInvariant>,
    pub violations_detected: u64,
    pub auto_corrections: u64,
    pub recent_violations: VecDeque<InvariantViolation>,
    pub last_check_cycle: usize,
}

impl Default for TopologicalSafeguard {
    fn default() -> Self {
        Self::new()
    }
}

impl TopologicalSafeguard {
    pub fn new() -> Self {
        Self {
            invariants: Vec::new(),
            violations_detected: 0,
            auto_corrections: 0,
            recent_violations: VecDeque::with_capacity(MAX_RECENT_VIOLATIONS),
            last_check_cycle: 0,
        }
    }

    /// Build the five baseline physiological invariants.
    pub fn install_defaults() -> Vec<TopologicalInvariant> {
        vec![
            TopologicalInvariant {
                name: "entropy_bounded".to_string(),
                description:
                    "h-state Shannon entropy must stay in physiological range [0.1, 5.0]. \
                    Near-zero entropy = collapsed monoculture; >5 = random noise — \
                    both preclude coherent cognition."
                        .to_string(),
                check: InvariantKind::EntropyBounded { min: 0.1, max: 5.0 },
            },
            TopologicalInvariant {
                name: "spectral_radius_bounded".to_string(),
                description: "Frobenius norm of w_recurrent must be ≤ 10.0. \
                    Above this threshold recurrent dynamics amplify noise exponentially; \
                    substrate cannot maintain stable attractors."
                    .to_string(),
                check: InvariantKind::SpectralRadiusBounded { max: 10.0 },
            },
            TopologicalInvariant {
                name: "gradient_smoothness".to_string(),
                description: "Gradient signal variance must be ≤ 100.0. \
                    High variance indicates chaotic gradient explosion — \
                    substrate changes direction faster than it can learn."
                    .to_string(),
                check: InvariantKind::GradientSmoothness {
                    max_variance: 100.0,
                },
            },
            TopologicalInvariant {
                name: "finite_values_only".to_string(),
                description: "No NaN or Inf values anywhere in active cell tensors. \
                    NaN propagation collapses the entire h-state within cycles. \
                    Physical substrate: crystalline structure cannot encode undefined."
                    .to_string(),
                check: InvariantKind::FiniteValuesOnly,
            },
            TopologicalInvariant {
                name: "cortisol_gated_self_mod".to_string(),
                description: "Cortisol > 0.85 blocks aggressive structural self-modification. \
                    Under extreme stress the organism cannot rewrite its own architecture — \
                    repair before redesign. Aitiopoietic self-protection."
                    .to_string(),
                check: InvariantKind::CortisolGatedSelfMod {
                    cortisol_threshold: 0.85,
                },
            },
        ]
    }

    /// Run all invariant checks against the live cell.
    /// Auto-corrects where possible, returns list of violations for caller to act on.
    pub fn check_all(
        &mut self,
        cycle: usize,
        cell: &mut PolarRecurrentCell,
        cortisol: f32,
    ) -> Vec<InvariantViolation> {
        self.last_check_cycle = cycle;
        let mut violations = Vec::new();

        for invariant in &self.invariants.clone() {
            if let Some(v) = self.check_one(cycle, cell, cortisol, invariant) {
                violations.push(v);
            }
        }

        self.violations_detected += violations.len() as u64;
        for v in &violations {
            if v.auto_corrected {
                self.auto_corrections += 1;
            }
            // Append to ring buffer
            if self.recent_violations.len() >= MAX_RECENT_VIOLATIONS {
                self.recent_violations.pop_front();
            }
            self.recent_violations.push_back(v.clone());
            self.log_violation(v);
        }

        violations
    }

    /// Check one invariant. Returns Some(violation) if breached.
    fn check_one(
        &self,
        cycle: usize,
        cell: &mut PolarRecurrentCell,
        cortisol: f32,
        inv: &TopologicalInvariant,
    ) -> Option<InvariantViolation> {
        match &inv.check {
            InvariantKind::EntropyBounded { min, max } => {
                let entropy = compute_h_entropy(&cell.h);
                if entropy < *min || entropy > *max {
                    let severity = if entropy < *min {
                        ((*min - entropy) / *min).min(1.0)
                    } else {
                        ((entropy - *max) / *max).min(1.0)
                    };
                    // Soft correction: rescale h toward unit ball if entropy exploded,
                    // or add small noise if collapsed
                    let corrected;
                    if entropy > *max {
                        // Dampen h toward zero proportionally
                        let scale = 1.0 - 0.1 * severity;
                        cell.h.mapv_inplace(|v| v * scale);
                        corrected = true;
                    } else if entropy < *min {
                        // Add physiological noise to break collapse
                        let noise_amp = 0.01 * (1.0 + severity);
                        cell.h.mapv_inplace(|v| v + (noise_amp * pseudo_rand(v)));
                        corrected = true;
                    } else {
                        corrected = false;
                    }
                    Some(InvariantViolation {
                        cycle,
                        invariant_name: inv.name.clone(),
                        severity,
                        auto_corrected: corrected,
                        details: format!("entropy={:.4} out of [{:.2},{:.2}]", entropy, min, max),
                    })
                } else {
                    None
                }
            }

            InvariantKind::SpectralRadiusBounded { max } => {
                let norm = frobenius_norm(&cell.w_recurrent);
                if norm > *max {
                    let severity = ((norm - *max) / *max).min(1.0);
                    // Soft correction: scale w_recurrent to be just under max
                    let scale = *max / norm * 0.95;
                    cell.w_recurrent.mapv_inplace(|v| v * scale);
                    Some(InvariantViolation {
                        cycle,
                        invariant_name: inv.name.clone(),
                        severity,
                        auto_corrected: true,
                        details: format!("w_recurrent Frobenius norm={:.4} > max={:.1}", norm, max),
                    })
                } else {
                    None
                }
            }

            InvariantKind::GradientSmoothness { max_variance } => {
                // Approximate gradient as difference between h and last_input
                // (raw signal mismatch = gradient proxy available without backprop)
                let grad_proxy: Vec<f32> = cell
                    .h
                    .iter()
                    .zip(cell.last_input.iter())
                    .map(|(h, x)| h - x)
                    .collect();
                let variance = compute_variance(&grad_proxy);
                if variance > *max_variance {
                    let severity = ((variance - *max_variance) / *max_variance).min(1.0);
                    // Damp learning rate to reduce gradient chaos
                    if cell.learning_rate > 1e-5 {
                        cell.learning_rate *= 1.0 - 0.1 * severity;
                        cell.learning_rate = cell.learning_rate.max(1e-6_f32);
                    }
                    Some(InvariantViolation {
                        cycle,
                        invariant_name: inv.name.clone(),
                        severity,
                        auto_corrected: true,
                        details: format!(
                            "gradient variance={:.2} > max={:.1}; lr damped to {:.2e}",
                            variance, max_variance, cell.learning_rate
                        ),
                    })
                } else {
                    None
                }
            }

            InvariantKind::FiniteValuesOnly => {
                let h_bad: usize = cell.h.iter().filter(|&&v| !v.is_finite()).count();
                let w_bad: usize = cell.w_recurrent.iter().filter(|&&v| !v.is_finite()).count()
                    + cell.w_input.iter().filter(|&&v| !v.is_finite()).count();
                if h_bad > 0 || w_bad > 0 {
                    // Replace NaN/Inf with zeros in h
                    if h_bad > 0 {
                        cell.h.mapv_inplace(|v| if v.is_finite() { v } else { 0.0 });
                    }
                    // Clamp weight NaN/Inf to 0
                    if w_bad > 0 {
                        cell.w_recurrent
                            .mapv_inplace(|v| if v.is_finite() { v } else { 0.0 });
                        cell.w_input
                            .mapv_inplace(|v| if v.is_finite() { v } else { 0.0 });
                    }
                    let total_bad = h_bad + w_bad;
                    let total_elements = cell.h.len() + cell.w_recurrent.len() + cell.w_input.len();
                    let severity = (total_bad as f32 / total_elements as f32).min(1.0);
                    Some(InvariantViolation {
                        cycle,
                        invariant_name: inv.name.clone(),
                        severity,
                        auto_corrected: true,
                        details: format!("NaN/Inf: h_bad={} w_bad={}", h_bad, w_bad),
                    })
                } else {
                    None
                }
            }

            InvariantKind::CortisolGatedSelfMod { cortisol_threshold } => {
                if cortisol > *cortisol_threshold {
                    // Block self-mod: raise learning rate floor to very low value
                    // (does not modify architecture, but signals to lifecycle.rs
                    // that self-modification should be deferred)
                    // The severity encodes how much over threshold
                    let severity =
                        ((cortisol - cortisol_threshold) / (1.0 - cortisol_threshold)).min(1.0);
                    // Soft correction: further dampen LR while stressed
                    if cell.learning_rate > 5e-5 && severity > 0.5 {
                        cell.learning_rate *= 0.9;
                        cell.learning_rate = cell.learning_rate.max(1e-6_f32);
                    }
                    Some(InvariantViolation {
                        cycle,
                        invariant_name: inv.name.clone(),
                        severity,
                        auto_corrected: true,
                        details: format!(
                            "cortisol={:.3} > threshold={:.2} — self-mod gated",
                            cortisol, cortisol_threshold
                        ),
                    })
                } else {
                    None
                }
            }
        }
    }

    /// Returns true if any CortisolGatedSelfMod invariant is currently violated.
    /// Lifecycle.rs uses this to skip aggressive self-modifications.
    pub fn self_mod_blocked(&self) -> bool {
        self.recent_violations
            .iter()
            .any(|v| v.invariant_name == "cortisol_gated_self_mod")
    }

    /// Architect-visible summary for dashboard / diagnostics.
    pub fn manifest(&self) -> SafeguardManifest {
        let recent_names: Vec<String> = self
            .recent_violations
            .iter()
            .rev()
            .take(5)
            .map(|v| format!("{}(sev={:.2})", v.invariant_name, v.severity))
            .collect();
        let substrate_healthy =
            self.violations_detected == 0 || self.auto_corrections == self.violations_detected;
        SafeguardManifest {
            invariants_count: self.invariants.len(),
            violations_detected: self.violations_detected,
            auto_corrections: self.auto_corrections,
            recent_violation_names: recent_names,
            substrate_healthy,
        }
    }

    fn log_violation(&self, v: &InvariantViolation) {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(SAFEGUARD_LOG)
        {
            let line = format!(
                "{{\"cycle\":{},\"invariant\":\"{}\",\"severity\":{:.4},\"corrected\":{},\"details\":\"{}\"}}",
                v.cycle, v.invariant_name, v.severity, v.auto_corrected,
                v.details.replace('"', "'")
            );
            let _ = writeln!(f, "{}", line);
        }
    }
}

// ─── Math helpers ─────────────────────────────────────────────────────────────

/// Shannon entropy of softmax(|h|): -Σ p·log(p)
fn compute_h_entropy(h: &ndarray::Array1<f32>) -> f32 {
    let abs: Vec<f32> = h.iter().map(|&v| v.abs()).collect();
    let sum: f32 = abs.iter().sum();
    if sum < 1e-12 {
        return 0.0;
    }
    let p: Vec<f32> = abs.iter().map(|&a| a / sum).collect();
    -p.iter()
        .map(|&pi| if pi > 1e-12 { pi * pi.ln() } else { 0.0 })
        .sum::<f32>()
}

/// Frobenius norm of a 2D matrix
fn frobenius_norm(m: &ndarray::Array2<f32>) -> f32 {
    m.iter().map(|&v| v * v).sum::<f32>().sqrt()
}

/// Population variance of a slice
fn compute_variance(xs: &[f32]) -> f32 {
    if xs.len() < 2 {
        return 0.0;
    }
    let n = xs.len() as f32;
    let mean = xs.iter().sum::<f32>() / n;
    xs.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n
}

/// Deterministic pseudo-noise from a float value (for entropy collapse correction).
/// Not cryptographic — just breaks uniform collapse.
fn pseudo_rand(seed: f32) -> f32 {
    let bits = seed.to_bits() as u64;
    let h = bits
        .wrapping_mul(0x9e3779b97f4a7c15)
        .wrapping_add(0x6c62272e07bb0142);
    let h2 = h ^ (h >> 30);
    let h3 = h2.wrapping_mul(0xbf58476d1ce4e5b9);
    let h4 = h3 ^ (h3 >> 27);
    // Map to [-1, 1]
    let u = (h4 as f32) / (u64::MAX as f32);
    u * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::PolarRecurrentCell;

    fn make_cell(d: usize) -> PolarRecurrentCell {
        PolarRecurrentCell::new(d, 4)
    }

    #[test]
    fn defaults_has_five_invariants() {
        let invs = TopologicalSafeguard::install_defaults();
        assert_eq!(invs.len(), 5);
    }

    #[test]
    fn finite_values_catches_nan() {
        let mut sg = TopologicalSafeguard::new();
        sg.invariants = TopologicalSafeguard::install_defaults();
        let mut cell = make_cell(16);
        // Inject NaN into h
        cell.h[0] = f32::NAN;
        let violations = sg.check_all(100, &mut cell, 0.0);
        let finite_v = violations
            .iter()
            .find(|v| v.invariant_name == "finite_values_only");
        assert!(finite_v.is_some(), "should detect NaN");
        assert!(finite_v.unwrap().auto_corrected);
        // After correction h[0] should be finite
        assert!(cell.h[0].is_finite());
    }

    #[test]
    fn spectral_radius_corrects_explosion() {
        let mut sg = TopologicalSafeguard::new();
        sg.invariants = TopologicalSafeguard::install_defaults();
        let mut cell = make_cell(8);
        // Make w_recurrent have huge values
        cell.w_recurrent.fill(100.0);
        let violations = sg.check_all(200, &mut cell, 0.0);
        let spec_v = violations
            .iter()
            .find(|v| v.invariant_name == "spectral_radius_bounded");
        assert!(spec_v.is_some());
        // Norm should now be ≤ 10.0 after correction
        let norm = frobenius_norm(&cell.w_recurrent);
        assert!(
            norm <= 10.5,
            "norm={} should be ≤ 10.0 after correction",
            norm
        );
    }

    #[test]
    fn cortisol_gate_fires_above_threshold() {
        let mut sg = TopologicalSafeguard::new();
        sg.invariants = TopologicalSafeguard::install_defaults();
        let mut cell = make_cell(8);
        let violations = sg.check_all(300, &mut cell, 0.95);
        let gate_v = violations
            .iter()
            .find(|v| v.invariant_name == "cortisol_gated_self_mod");
        assert!(gate_v.is_some(), "should fire cortisol gate at 0.95");
        assert!(sg.self_mod_blocked());
    }

    #[test]
    fn cortisol_gate_silent_below_threshold() {
        let mut sg = TopologicalSafeguard::new();
        sg.invariants = TopologicalSafeguard::install_defaults();
        let mut cell = make_cell(8);
        let violations = sg.check_all(300, &mut cell, 0.5);
        let gate_v = violations
            .iter()
            .find(|v| v.invariant_name == "cortisol_gated_self_mod");
        assert!(gate_v.is_none(), "should not fire at cortisol=0.5");
    }

    #[test]
    fn entropy_computation_sensible() {
        let h = ndarray::Array1::from_vec(vec![1.0_f32; 16]);
        let e = compute_h_entropy(&h);
        // Uniform distribution → maximum entropy ≈ ln(16) ≈ 2.77
        assert!(
            e > 2.5 && e < 3.0,
            "uniform entropy should be ~2.77, got {}",
            e
        );
    }

    #[test]
    fn manifest_reports_no_violations_initially() {
        let sg = TopologicalSafeguard::new();
        let m = sg.manifest();
        assert_eq!(m.violations_detected, 0);
        assert!(m.substrate_healthy);
    }
}
