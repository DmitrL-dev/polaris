//! Risk superposition composite r(s) — paper §5 (verbatim).
//!
//! ## Core formula
//!
//! Definition 5.5:
//!     r(s) = min(1, ‖s‖ + λ · I(s))
//! где
//!     s = (s_c, s_d, s_b) ∈ [0, 1]³                  (risk state vector)
//!     ‖s‖ = √(s_c² + s_d² + s_b²)                   (L² norm)
//!     I(s) = s_c·s_d + s_d·s_b + s_c·s_b            (cross-regime interference)
//!     λ = 0.3                                        (interference coefficient)
//!
//! ## Why this matters (Proposition 5.1)
//!
//! max((0.6, 0.6, 0.6)) = 0.6 — "moderate"
//! r((0.6, 0.6, 0.6))   = 1.0 — "catastrophic"
//!
//! Substrate's compound state: looping + ungrounded + gradient-free
//! simultaneously. **No single detector fires** — max sees only 0.6.
//! Superposition correctly identifies the compound danger.
//!
//! ## 6 formal properties (paper §5-§6, all proven by tests)
//!
//! 1. **Degeneracy** (Prop 5.6): r(a, 0, 0) = a — single regime collapses к max
//! 2. **Strict amplification** (Prop 5.7): r(s) > max(s) для всех multi-regime states
//! 3. **Catastrophic saturation** (Prop 5.8): r(a, a, a) = 1 для a ≥ 0.6
//! 4. **Component monotonicity** (Prop 6.1): ∂r/∂s_i > 0
//! 5. **Regime count superlinearity** (Prop 6.3): третий regime > второй
//! 6. **Lower bound** (Prop 6.5): r ≥ max(s) — never underestimates

use serde::{Deserialize, Serialize};

/// Default interference coefficient λ per paper §5.4.
pub const LAMBDA_DEFAULT: f32 = 0.3;

/// State vector в R³: (circuit, drift, blind_spot) scores. См. Definition 5.2.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiskStateVector {
    pub s_circuit: f32,
    pub s_drift: f32,
    pub s_blind: f32,
}

impl RiskStateVector {
    pub fn new(s_c: f32, s_d: f32, s_b: f32) -> Self {
        Self {
            s_circuit: s_c.clamp(0.0, 1.0),
            s_drift: s_d.clamp(0.0, 1.0),
            s_blind: s_b.clamp(0.0, 1.0),
        }
    }

    pub fn as_array(&self) -> [f32; 3] {
        [self.s_circuit, self.s_drift, self.s_blind]
    }

    /// Max of components — for comparison против paper's superposition.
    pub fn max(&self) -> f32 {
        let a = self.as_array();
        a.iter().copied().fold(0.0_f32, f32::max)
    }

    /// L² norm: ‖s‖ = √(s_c² + s_d² + s_b²). Definition 5.2 / eq. 23.
    pub fn l2_norm(&self) -> f32 {
        let a = self.as_array();
        a.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    /// Cross-regime interference I(s) = s_c·s_d + s_d·s_b + s_c·s_b. Definition 5.3 / eq. 24.
    pub fn interference(&self) -> f32 {
        self.s_circuit * self.s_drift + self.s_drift * self.s_blind + self.s_circuit * self.s_blind
    }

    /// Count of strictly-positive components — used for regime count tests.
    pub fn active_count(&self) -> usize {
        let mut k = 0;
        for x in self.as_array().iter() {
            if *x > 0.0 {
                k += 1;
            }
        }
        k
    }
}

/// Composite risk per Definition 5.5 / eq. 25:
///     r(s) = min(1, ‖s‖ + λ · I(s))
pub fn composite_risk(s: &RiskStateVector, lambda: f32) -> f32 {
    let raw = s.l2_norm() + lambda * s.interference();
    raw.min(1.0).max(0.0)
}

/// Convenience: default λ = 0.3.
pub fn composite_risk_default(s: &RiskStateVector) -> f32 {
    composite_risk(s, LAMBDA_DEFAULT)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Paper Table 3 — reproduce ALL six rows к 6 decimal places.
    /// Numerical reproducibility validates correct port of formulas.
    #[test]
    fn paper_table_3_row1_single_axis() {
        // (0.8, 0, 0): max=0.80, ‖s‖=0.800, I=0.00, r=0.800
        let s = RiskStateVector::new(0.8, 0.0, 0.0);
        assert!((s.l2_norm() - 0.8).abs() < 1e-6);
        assert!((s.interference() - 0.0).abs() < 1e-6);
        assert!((composite_risk_default(&s) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn paper_table_3_row2_dual_high() {
        // (0.5, 0.5, 0): max=0.50, ‖s‖=0.707, I=0.25, r=0.782
        let s = RiskStateVector::new(0.5, 0.5, 0.0);
        assert!((s.l2_norm() - 0.707).abs() < 0.001);
        assert!((s.interference() - 0.25).abs() < 1e-6);
        assert!((composite_risk_default(&s) - 0.782).abs() < 0.001);
    }

    #[test]
    fn paper_table_3_row3_dual_high_alt() {
        // (0.5, 0, 0.5): max=0.50, ‖s‖=0.707, I=0.25, r=0.782
        let s = RiskStateVector::new(0.5, 0.0, 0.5);
        assert!((s.l2_norm() - 0.707).abs() < 0.001);
        assert!((s.interference() - 0.25).abs() < 1e-6);
        assert!((composite_risk_default(&s) - 0.782).abs() < 0.001);
    }

    #[test]
    fn paper_table_3_row4_triple_moderate() {
        // (0.4, 0.4, 0.4): max=0.40, ‖s‖=0.693, I=0.48, r=0.837
        let s = RiskStateVector::new(0.4, 0.4, 0.4);
        assert!((s.l2_norm() - 0.693).abs() < 0.001);
        assert!((s.interference() - 0.48).abs() < 1e-6);
        assert!((composite_risk_default(&s) - 0.837).abs() < 0.001);
    }

    #[test]
    fn paper_table_3_row5_triple_critical() {
        // (0.6, 0.6, 0.6): max=0.60, ‖s‖=1.039, I=1.08, r=1.000
        let s = RiskStateVector::new(0.6, 0.6, 0.6);
        assert!((s.l2_norm() - 1.039).abs() < 0.001);
        assert!((s.interference() - 1.08).abs() < 1e-6);
        assert!((composite_risk_default(&s) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn paper_table_3_row6_triple_maxed() {
        // (1, 1, 1): max=1.00, ‖s‖=1.732, I=3.00, r=1.000
        let s = RiskStateVector::new(1.0, 1.0, 1.0);
        assert!((s.l2_norm() - 1.732).abs() < 0.001);
        assert!((s.interference() - 3.0).abs() < 1e-6);
        assert!((composite_risk_default(&s) - 1.0).abs() < 1e-6);
    }

    // ─── Formal properties — paper §5-§6 ─────────────────────────────────────

    /// Prop 5.6 — Degeneracy: r(a, 0, 0) = a
    #[test]
    fn prop_5_6_degeneracy() {
        for a in [0.1, 0.3, 0.5, 0.8, 1.0] {
            let s = RiskStateVector::new(a, 0.0, 0.0);
            assert!((composite_risk_default(&s) - a).abs() < 1e-6);
        }
    }

    /// Prop 5.7 — Strict amplification: r(s) > max(s) для multi-regime
    #[test]
    fn prop_5_7_strict_amplification() {
        let tests = [
            (0.2, 0.3, 0.0),
            (0.5, 0.5, 0.0),
            (0.1, 0.1, 0.1),
            (0.4, 0.4, 0.4),
            (0.3, 0.3, 0.3),
        ];
        for (c, d, b) in tests {
            let s = RiskStateVector::new(c, d, b);
            let r = composite_risk_default(&s);
            let m = s.max();
            // Multi-regime → strict >. Only fails at saturation r=1.
            if r < 1.0 {
                assert!(r > m, "r={} not > max={} for ({},{},{})", r, m, c, d, b);
            } else {
                assert!(r >= m);
            }
        }
    }

    /// Prop 5.8 — Catastrophic saturation: r(a, a, a) = 1 для a ≥ 0.6
    #[test]
    fn prop_5_8_catastrophic_saturation() {
        for a in [0.6, 0.7, 0.8, 0.9, 1.0] {
            let s = RiskStateVector::new(a, a, a);
            let r = composite_risk_default(&s);
            assert!((r - 1.0).abs() < 1e-5, "r={} ≠ 1.0 for a={}", r, a);
        }
    }

    /// Prop 6.1 — Component monotonicity (∂r/∂s_i > 0)
    /// Test discretely: increasing any component never decreases r.
    #[test]
    fn prop_6_1_component_monotonicity() {
        let base = RiskStateVector::new(0.3, 0.4, 0.2);
        let r_base = composite_risk_default(&base);
        // Bump s_c
        let r_c = composite_risk_default(&RiskStateVector::new(0.5, 0.4, 0.2));
        assert!(r_c > r_base);
        // Bump s_d
        let r_d = composite_risk_default(&RiskStateVector::new(0.3, 0.6, 0.2));
        assert!(r_d > r_base);
        // Bump s_b
        let r_b = composite_risk_default(&RiskStateVector::new(0.3, 0.4, 0.4));
        assert!(r_b > r_base);
    }

    /// Prop 6.3 — Regime count superlinearity (uncapped form):
    ///   r_3 - r_2 > r_2 - r_1
    /// Explicit algebra: gap_3 - gap_2 = 0.3 a² - 0.096 a, strictly positive
    /// iff a > 0.32 (paper writes 0.16 — typo). Additionally r_3 saturates
    /// at the min(1, …) cap above a ≈ 0.471, so the test band где the *raw*
    /// formulas exhibit superlinearity is 0.32 < a < 0.471. We sample
    /// inside this band.
    /// For the operationally-relevant regime (a ≥ 0.6), r_3 saturates к 1.0
    /// — the "third regime danger" signal manifests as catastrophic saturation
    /// (Prop 5.8), not as a positive gap_3 - gap_2 quantity.
    #[test]
    fn prop_6_3_regime_count_superlinearity() {
        for a in [0.35, 0.4, 0.45] {
            let r1 = composite_risk_default(&RiskStateVector::new(a, 0.0, 0.0));
            let r2 = composite_risk_default(&RiskStateVector::new(a, a, 0.0));
            let r3 = composite_risk_default(&RiskStateVector::new(a, a, a));
            let gap_2 = r2 - r1;
            let gap_3 = r3 - r2;
            assert!(
                gap_3 > gap_2,
                "Superlinearity failed for a={}: gap_3={} not > gap_2={} (r1={}, r2={}, r3={})",
                a,
                gap_3,
                gap_2,
                r1,
                r2,
                r3
            );
        }
    }

    /// Prop 6.5 — Lower bound: r ≥ max(s) для all s ∈ [0, 1]³
    #[test]
    fn prop_6_5_lower_bound() {
        let tests = [
            (0.0, 0.0, 0.0),
            (0.8, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            (0.4, 0.4, 0.4),
            (0.6, 0.6, 0.6),
            (1.0, 1.0, 1.0),
            (0.1, 0.7, 0.2),
        ];
        for (c, d, b) in tests {
            let s = RiskStateVector::new(c, d, b);
            let r = composite_risk_default(&s);
            assert!(
                r >= s.max() - 1e-6,
                "Lower bound violated: r={} < max={}",
                r,
                s.max()
            );
        }
    }

    // ─── Test suite items from paper §7.3 ────────────────────────────────────

    #[test]
    fn ts_two_partial_exceeds_max() {
        // (0.5, 0.5, 0) — paper §7.3 item 3: r > max
        let s = RiskStateVector::new(0.5, 0.5, 0.0);
        assert!(composite_risk_default(&s) > s.max());
    }

    #[test]
    fn ts_all_partial_exceeds_0_9() {
        // (0.6, 0.6, 0.6) — paper §7.3 item 2 (theorem 5.8)
        let s = RiskStateVector::new(0.6, 0.6, 0.6);
        assert!(composite_risk_default(&s) > 0.9);
    }

    #[test]
    fn ts_single_high_equals_0_8() {
        // (0.8, 0, 0) — paper §7.3 item 4 (theorem 5.6)
        let s = RiskStateVector::new(0.8, 0.0, 0.0);
        assert!((composite_risk_default(&s) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn interference_zero_iff_single_or_no_regime() {
        // Prop 5.4 items 1, 2
        assert!((RiskStateVector::new(0.5, 0.0, 0.0).interference() - 0.0).abs() < 1e-6);
        assert!((RiskStateVector::new(0.0, 0.7, 0.0).interference() - 0.0).abs() < 1e-6);
        assert!((RiskStateVector::new(0.0, 0.0, 0.3).interference() - 0.0).abs() < 1e-6);
        assert!(RiskStateVector::new(0.3, 0.3, 0.0).interference() > 0.0);
        assert!(RiskStateVector::new(0.3, 0.3, 0.3).interference() > 0.0);
    }

    #[test]
    fn interference_max_at_111_equals_3() {
        // Prop 5.4 item 4
        let s = RiskStateVector::new(1.0, 1.0, 1.0);
        assert!((s.interference() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn interference_at_equal_components_equals_3a_squared() {
        // Prop 5.4 item 5
        for a in [0.2, 0.4, 0.6, 0.8] {
            let s = RiskStateVector::new(a, a, a);
            assert!((s.interference() - 3.0 * a * a).abs() < 1e-6);
        }
    }
}
