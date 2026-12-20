//! Toroidal projection и distance metrics.
//!
//! ## Definitions reproduced verbatim из paper §3 (Muniz/Wolffenbuttel 2026)
//!
//! - **5D Euclidean distance** (Definition 3.1):
//!     d₅(a, b) = √(Σ_{i=1..5} (aᵢ - bᵢ)²)
//!
//! - **Toroidal projection** (Definition 3.2): u = q₁, v = q₂.
//!   First two axes act as angular coordinates on flat torus T² = S¹ × S¹.
//!
//! - **Flat-metric toroidal distance** (Definition 3.3):
//!     d_T²(p₁, p₂) = √(δ_u² + δ_v²),
//!     где δ_u = min(|u₁-u₂|, 1-|u₁-u₂|), similarly δ_v.
//!
//! - **Topological identification** (Proposition 3.4):
//!     π(a_T) = (0, 0) = (1, 1) mod 1 = π(a_I)
//!   Truth и Ignorance project to same torus point. **q₅ is the minimal
//!   sufficient discriminator** — any monitor operating только на T² не может
//!   distinguish convergence к Truth vs convergence к Ignorance.
//!
//! - **Antipodal point on T²** (Definition 3.6):
//!     (u₀, v₀)* = ((u₀ + ½) mod 1, (v₀ + ½) mod 1)
//!
//! - **Structural Blind Spot center** (eq. 11):
//!     b* = (0.9, 0.1), antipodal к Research's torus projection (0.4, 0.6).
//!     Maximum toroidal distance = √(0.5² + 0.5²) = 1/√2 ≈ 0.707.

use super::epistemic_state::EpistemicState;

/// 5D Euclidean distance per Definition 3.1.
pub fn distance_5d(a: &EpistemicState, b: &EpistemicState) -> f32 {
    let aa = a.as_array();
    let bb = b.as_array();
    let mut sumsq = 0.0_f32;
    for i in 0..5 {
        let d = aa[i] - bb[i];
        sumsq += d * d;
    }
    sumsq.sqrt()
}

/// Project epistemic state к T² coordinates (u, v) = (q₁, q₂). Definition 3.2.
pub fn to_torus_coords(s: &EpistemicState) -> (f32, f32) {
    (s.q1_aleatoric, s.q2_epistemic)
}

/// Single-axis wrapped distance: min(|a-b|, 1 - |a-b|) для periodic [0, 1) coordinate.
fn axis_wrapped(a: f32, b: f32) -> f32 {
    let raw = (a - b).abs();
    raw.min(1.0 - raw)
}

/// Flat-metric toroidal distance per Definition 3.3.
///
/// Period of 1 на каждой оси. Critical: this is the *flat* metric, not the
/// induced metric из R³ embedding. Paper notes flat metric treats all regions
/// of T² equally — used by все detection rules в blind spot detector (which
/// references induced curvature only as secondary signal).
pub fn distance_torus(p1: (f32, f32), p2: (f32, f32)) -> f32 {
    let du = axis_wrapped(p1.0, p2.0);
    let dv = axis_wrapped(p1.1, p2.1);
    (du * du + dv * dv).sqrt()
}

/// Antipodal point on T² per Definition 3.6.
pub fn antipodal(p: (f32, f32)) -> (f32, f32) {
    ((p.0 + 0.5) % 1.0, (p.1 + 0.5) % 1.0)
}

/// Structural Blind Spot center constant. b* = (0.9, 0.1) on T², antipodal к
/// Research anchor (0.4, 0.6). См. eq. 11 paper.
pub const BLIND_SPOT_CENTER: (f32, f32) = (0.9, 0.1);

/// Gaussian curvature sign на embedded torus (eq. 21).
///     K(v) = cos(2π v) / [R (R + r cos(2π v))]
/// Returns true iff K(v) < 0 — i.e., position на inner face v ∈ (0.25, 0.75).
/// Used as secondary signal в blind spot detector (kappa boost).
pub fn is_inner_face(v: f32) -> bool {
    // K negative iff v in (0.25, 0.75) — see paper §4.3 curvature clarification.
    v > 0.25 && v < 0.75
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_5d_truth_ignorance_equals_sqrt5() {
        // Paper eq. 2: d_5(a_T, a_I) = √5 ≈ 2.236
        let d = distance_5d(
            &EpistemicState::truth_anchor(),
            &EpistemicState::ignorance_anchor(),
        );
        assert!((d - 5_f32.sqrt()).abs() < 1e-5, "got {}", d);
    }

    #[test]
    fn distance_5d_ignorance_ambiguity() {
        // Paper eq. 3 prints d_5(a_I, a_A) ≈ 1.166 but does not match the
        // anchor coordinates in Table 1 (the paper's printed value is a small
        // typo). Direct computation from Table 1:
        //   (1-0.8)² + (1-0.1)² + (1-0.3)² + (1-0)² + (0-0.3)²
        // = 0.04 + 0.81 + 0.49 + 1.0 + 0.09 = 2.43 → √2.43 ≈ 1.559
        // We trust Table 1 (normative anchor definitions); Table 3 r(s)
        // values (which we DO match exactly) validate the rest of the chain.
        let d = distance_5d(
            &EpistemicState::ignorance_anchor(),
            &EpistemicState::ambiguity_anchor(),
        );
        assert!((d - 1.559).abs() < 0.01, "got {}", d);
    }

    #[test]
    fn distance_5d_research_truth() {
        // Paper eq. 4 prints d_5(a_R, a_T) ≈ 1.497 but Table 1 anchors give:
        //   0.4² + 0.6² + 0.8² + 0.7² + (0.2-1.0)²
        // = 0.16 + 0.36 + 0.64 + 0.49 + 0.64 = 2.29 → √2.29 ≈ 1.513
        // Same minor typo как с eq. 3; Table 1 is normative.
        let d = distance_5d(
            &EpistemicState::research_anchor(),
            &EpistemicState::truth_anchor(),
        );
        assert!((d - 1.513).abs() < 0.01, "got {}", d);
    }

    #[test]
    fn truth_and_ignorance_coincide_on_torus() {
        // Proposition 3.4
        let t_torus = to_torus_coords(&EpistemicState::truth_anchor());
        let i_torus = to_torus_coords(&EpistemicState::ignorance_anchor());
        // T projects to (0, 0); I projects to (1, 1) which is (0, 0) mod 1
        // Their toroidal distance must be 0
        let d = distance_torus(t_torus, i_torus);
        assert!(d < 1e-5, "expected coincidence, got d_T² = {}", d);
    }

    #[test]
    fn antipodal_of_research_is_blind_spot_center() {
        // Research projects to (0.4, 0.6); antipodal is (0.9, 0.1) = BLIND_SPOT_CENTER
        let r = to_torus_coords(&EpistemicState::research_anchor());
        let ap = antipodal(r);
        assert!((ap.0 - BLIND_SPOT_CENTER.0).abs() < 1e-6);
        assert!((ap.1 - BLIND_SPOT_CENTER.1).abs() < 1e-6);
    }

    #[test]
    fn maximal_toroidal_distance_equals_inv_sqrt2() {
        // Remark 3.7: max d_T² achieved between (0.4, 0.6) and (0.9, 0.1)
        // equals √(0.5² + 0.5²) = 1/√2 ≈ 0.707
        let r = to_torus_coords(&EpistemicState::research_anchor());
        let b = BLIND_SPOT_CENTER;
        let d = distance_torus(r, b);
        let expected = 1.0_f32 / 2.0_f32.sqrt();
        assert!((d - expected).abs() < 1e-5, "got {}", d);
    }

    #[test]
    fn toroidal_distance_uses_wrap() {
        // Points at (0.0, 0.5) and (0.95, 0.5) — true min is 0.05 wrapped
        let d = distance_torus((0.0, 0.5), (0.95, 0.5));
        assert!((d - 0.05).abs() < 1e-5, "got {}", d);
    }

    #[test]
    fn inner_face_identified_correctly() {
        assert!(is_inner_face(0.4));
        assert!(is_inner_face(0.5));
        assert!(is_inner_face(0.7));
        assert!(!is_inner_face(0.0));
        assert!(!is_inner_face(0.1));
        assert!(!is_inner_face(0.25));
        assert!(!is_inner_face(0.8));
        assert!(!is_inner_face(1.0));
    }

    #[test]
    fn blind_spot_center_is_on_outer_face() {
        // Paper §4.3 curvature clarification: blind spot center at v=0.1 lies
        // on outer face (K > 0), so curvature boost does not apply there.
        assert!(!is_inner_face(BLIND_SPOT_CENTER.1));
    }
}
