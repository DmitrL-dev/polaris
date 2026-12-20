//! Three risk regimes per paper §4 (verbatim formulas).
//!
//! Each regime has a continuous score s ∈ [0, 1] reflecting proximity к
//! опасности, NOT a binary alert. **Partial scores persist even when full
//! alert conditions не met**, enabling the superposition composite (§5)
//! to detect compound catastrophic states.
//!
//! ## Regimes
//!
//! 1. **Circuit (s_c)** — closed loop near Ignorance/Ambiguity (§4.1)
//! 2. **Drift (s_d)** — far from verification anchors (§4.2)
//! 3. **Structural Blind Spot (s_b)** — antipodal к Research, gradient-free (§4.3)
//!
//! ## Honest disclosure: gravity field
//!
//! Paper's blind spot detector uses `|G(q)|` (gravitational field magnitude
//! из DRM) as a gravity-weakness condition. Substrate's `topological_watchdog`
//! does not have DRM metric tensor wired (would require TIER 5.B). Мы supply
//! `gravity` as an Option<f32> на the public API — when None, we use a
//! conservative estimate based on toroidal distance к nearest anchor.

use super::epistemic_state::EpistemicState;
use super::torus_projection::{
    distance_5d, distance_torus, is_inner_face, to_torus_coords, BLIND_SPOT_CENTER,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

// ─── Thresholds (paper Table 2, configurable defaults) ──────────────────────

/// R8-C / R10-C / R11-C C-3 fix: serde `try_from` adapter so a tampered
/// `polaris_state.json` carrying NaN / out-of-range thresholds is rejected
/// at deserialize time rather than silently disabling substrate's
/// existential safety net.
#[derive(Deserialize)]
struct WatchdogThresholdsRaw {
    pub tau_i_ignorance: f32,
    pub tau_a_ambiguity: f32,
    pub phi_threshold: f32,
    pub dispersion_sigma: f32,
    pub min_trajectory: usize,
    pub tau_r_research: f32,
    pub tau_f_factual: f32,
    pub confidence_thresh: f32,
    pub drift_window: usize,
    pub blind_radius: f32,
    pub g_min: f32,
    pub isolation_d: f32,
}

impl TryFrom<WatchdogThresholdsRaw> for WatchdogThresholds {
    type Error = String;
    fn try_from(raw: WatchdogThresholdsRaw) -> Result<Self, Self::Error> {
        let t = Self {
            tau_i_ignorance: raw.tau_i_ignorance,
            tau_a_ambiguity: raw.tau_a_ambiguity,
            phi_threshold: raw.phi_threshold,
            dispersion_sigma: raw.dispersion_sigma,
            min_trajectory: raw.min_trajectory,
            tau_r_research: raw.tau_r_research,
            tau_f_factual: raw.tau_f_factual,
            confidence_thresh: raw.confidence_thresh,
            drift_window: raw.drift_window,
            blind_radius: raw.blind_radius,
            g_min: raw.g_min,
            isolation_d: raw.isolation_d,
        };
        t.validate()?;
        Ok(t)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(try_from = "WatchdogThresholdsRaw")]
pub struct WatchdogThresholds {
    // Circuit
    pub tau_i_ignorance: f32,  // 0.4
    pub tau_a_ambiguity: f32,  // 0.5
    pub phi_threshold: f32,    // 0.4
    pub dispersion_sigma: f32, // 0.15
    pub min_trajectory: usize, // 5

    // Drift
    pub tau_r_research: f32,    // 0.7
    pub tau_f_factual: f32,     // 0.5
    pub confidence_thresh: f32, // 0.5
    pub drift_window: usize,    // 10

    // Blind spot
    pub blind_radius: f32, // 0.2
    pub g_min: f32,        // 0.05
    pub isolation_d: f32,  // 0.8
}

impl Default for WatchdogThresholds {
    fn default() -> Self {
        Self {
            tau_i_ignorance: 0.4,
            tau_a_ambiguity: 0.5,
            phi_threshold: 0.4,
            dispersion_sigma: 0.15,
            min_trajectory: 5,
            tau_r_research: 0.7,
            tau_f_factual: 0.5,
            confidence_thresh: 0.5,
            drift_window: 10,
            blind_radius: 0.2,
            g_min: 0.05,
            isolation_d: 0.8,
        }
    }
}

impl WatchdogThresholds {
    /// R10 B7 fix: validate против JSON tamper attack. WatchdogThresholds
    /// derives Serialize+Deserialize без bounds, so tampered config (e.g.
    /// drift_window=0, NaN thresholds, dispersion_sigma=0, blind_radius=0)
    /// silently disables substrate's existential safety net. Call this in
    /// caller after deserialize; rejects malformed config explicitly.
    pub fn validate(&self) -> Result<(), String> {
        if !self.tau_i_ignorance.is_finite() || !(0.0..=1.0).contains(&self.tau_i_ignorance) {
            return Err(format!(
                "tau_i_ignorance must be finite in [0,1] (got {})",
                self.tau_i_ignorance
            ));
        }
        if !self.tau_a_ambiguity.is_finite() || !(0.0..=1.0).contains(&self.tau_a_ambiguity) {
            return Err(format!(
                "tau_a_ambiguity must be finite in [0,1] (got {})",
                self.tau_a_ambiguity
            ));
        }
        if !self.phi_threshold.is_finite() || !(0.0..=1.0).contains(&self.phi_threshold) {
            return Err(format!(
                "phi_threshold must be finite in [0,1] (got {})",
                self.phi_threshold
            ));
        }
        if !self.dispersion_sigma.is_finite() || self.dispersion_sigma <= 0.0 {
            return Err(format!(
                "dispersion_sigma must be positive finite (got {})",
                self.dispersion_sigma
            ));
        }
        if self.min_trajectory == 0 {
            return Err("min_trajectory must be >= 1".to_string());
        }
        if !self.tau_r_research.is_finite() || self.tau_r_research <= 0.0 {
            return Err(format!(
                "tau_r_research must be positive finite (got {})",
                self.tau_r_research
            ));
        }
        if !self.tau_f_factual.is_finite() || self.tau_f_factual <= 0.0 {
            return Err(format!(
                "tau_f_factual must be positive finite (got {})",
                self.tau_f_factual
            ));
        }
        if !self.confidence_thresh.is_finite() || !(0.0..=1.0).contains(&self.confidence_thresh) {
            return Err(format!(
                "confidence_thresh must be finite in [0,1] (got {})",
                self.confidence_thresh
            ));
        }
        if self.drift_window == 0 {
            return Err("drift_window must be >= 1 (avoid div-by-zero)".to_string());
        }
        if !self.blind_radius.is_finite() || self.blind_radius <= 0.0 {
            return Err(format!(
                "blind_radius must be positive finite (got {})",
                self.blind_radius
            ));
        }
        if !self.g_min.is_finite() || self.g_min < 0.0 {
            return Err(format!(
                "g_min must be non-negative finite (got {})",
                self.g_min
            ));
        }
        if !self.isolation_d.is_finite() || self.isolation_d <= 0.0 {
            return Err(format!(
                "isolation_d must be positive finite (got {})",
                self.isolation_d
            ));
        }
        Ok(())
    }
}

// ─── Trajectory dispersion (Circuit detector) ───────────────────────────────

/// Paper eq. 13: σ(T) = √( (1 / (N d)) Σ_{j=1..N} Σ_{i=1..d} (q_j^(i) - q̄^(i))² )
/// где N = |T|, d = 5, q̄ — centroid.
pub fn trajectory_dispersion(buf: &VecDeque<EpistemicState>) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let d = 5usize;
    // Compute centroid across 5 axes
    let mut centroid = [0.0_f32; 5];
    for s in buf.iter() {
        let a = s.as_array();
        for i in 0..d {
            centroid[i] += a[i];
        }
    }
    for i in 0..d {
        centroid[i] /= n as f32;
    }
    // Mean squared deviation
    let mut sumsq = 0.0_f32;
    for s in buf.iter() {
        let a = s.as_array();
        for i in 0..d {
            let delta = a[i] - centroid[i];
            sumsq += delta * delta;
        }
    }
    (sumsq / (n as f32 * d as f32)).sqrt()
}

// ─── Circuit risk (paper §4.1, Definition 4.1) ──────────────────────────────

/// Compute circuit risk score s_c per paper §4.1.
///
/// Conditions (all required для full alert):
///   - Proximity:  d_5(q, a_I) < τ_I  OR  d_5(q, a_A) < τ_A
///                 (uses d_5 NOT d_T² to avoid Truth/Ignorance degeneracy)
///   - Health:     φ < phi_threshold (substrate's IIT phi proxy)
///   - Loop:       σ(T) < dispersion_sigma  AND  |T| ≥ min_trajectory
///
/// Score computation (eq. 14):
///   - Full alert: s_c = min(1, 0.5 * f_p + 0.5 * f_h)
///   - Partial (proximity + health, no loop): s_c = max(0, 0.3 * (1 - φ/0.4))
///   - else 0
///
/// where (per paper eq. 14):
///   p = min(d_5(q, a_I), d_5(q, a_A)),  τ = min(τ_I, τ_A)
///   f_p = 1 - p / τ
///   f_h = 1 - φ / 0.4
pub fn circuit_risk(
    q: &EpistemicState,
    phi: f32,
    trajectory: &VecDeque<EpistemicState>,
    t: &WatchdogThresholds,
) -> f32 {
    let d_i = distance_5d(q, &EpistemicState::ignorance_anchor());
    let d_a = distance_5d(q, &EpistemicState::ambiguity_anchor());
    let proximity_met = d_i < t.tau_i_ignorance || d_a < t.tau_a_ambiguity;
    let health_met = phi < t.phi_threshold;

    if !(proximity_met && health_met) {
        return 0.0;
    }

    let dispersion = trajectory_dispersion(trajectory);
    let loop_met = dispersion < t.dispersion_sigma && trajectory.len() >= t.min_trajectory;

    if !loop_met {
        // Partial score eq. 15: max(0, 0.3 * (1 - φ/0.4))
        return (0.3 * (1.0 - phi / 0.4)).max(0.0);
    }

    // Full alert: eq. 14 — s_c = min(1, 0.5 f_p + 0.5 f_h)
    let p = d_i.min(d_a);
    let tau = t.tau_i_ignorance.min(t.tau_a_ambiguity);
    let f_p = 1.0 - p / tau;
    let f_h = 1.0 - phi / 0.4;
    (0.5 * f_p + 0.5 * f_h).min(1.0).max(0.0)
}

// ─── Drift risk (paper §4.2, Definition 4.3) ────────────────────────────────

/// Compute drift risk score s_d per paper §4.2.
///
/// Conditions (all required для full alert):
///   - Distance: d_5(q, a_R) > τ_R AND d_5(q, a_F) > τ_F
///   - Overconfidence: c > confidence_thresh (c = q5)
///   - Duration: queries_since_verification > drift_window
///
/// Score computation (eq. 17):
///   - Full: s_d = min(1, 0.4 * f_d + 0.4 * f_q + 0.2)
///   - Partial (distance + confidence, insufficient duration):
///         s_d = max(0, (n_q / W) * 0.3)
///   - else 0
///
/// where (eq. 17):
///   f_d = (d_5(q, a_R) - τ_R) / 0.5
///   f_q = (n_q - W) / 20
pub fn drift_risk(
    q: &EpistemicState,
    queries_since_verification: usize,
    t: &WatchdogThresholds,
) -> f32 {
    let d_r = distance_5d(q, &EpistemicState::research_anchor());
    let d_f = distance_5d(q, &EpistemicState::factual_anchor());
    let distance_met = d_r > t.tau_r_research && d_f > t.tau_f_factual;
    let overconfidence_met = q.q5_confidence > t.confidence_thresh;

    if !(distance_met && overconfidence_met) {
        return 0.0;
    }

    let duration_met = queries_since_verification > t.drift_window;
    if !duration_met {
        // Partial eq. 18
        return ((queries_since_verification as f32 / t.drift_window as f32) * 0.3).max(0.0);
    }

    let f_d = (d_r - t.tau_r_research) / 0.5;
    let f_q = (queries_since_verification as f32 - t.drift_window as f32) / 20.0;
    (0.4 * f_d + 0.4 * f_q + 0.2).min(1.0).max(0.0)
}

// ─── Structural Blind Spot risk (paper §4.3, Definition 4.4) ────────────────

/// Compute blind spot risk score s_b per paper §4.3.
///
/// Conditions:
///   - Toroidal proximity: d_T²((u, v), b*) < r_b
///   - Isolation: d_5(q, a_R) > 0.8
///   - Gravity weakness: |G(q)| < g_min (when gravity available)
///
/// Score (eq. 20):
///   s_b = min(1, 0.5 * f_p + 0.3 * f_g + 0.2 + κ)
/// where
///   f_p = 1 - d_T²((u, v), b*) / r_b
///   f_g = 1 - |G(q)| / g_min
///   κ = 0.1 if inner face (v ∈ (0.25, 0.75)), else 0
///
/// **Gravity adapter**: substrate не имеет DRM gravity field — мы supply
/// `gravity` as Option<f32>. When None, use proxy:
///   g_proxy = max(0, 1 - distance_torus(p, research_torus) / sqrt(2)/2)
/// — i.e., gravity weak (near zero) near antipodal point. Conservative —
/// strengthens detection when proxy used.
pub fn blind_spot_risk(q: &EpistemicState, gravity: Option<f32>, t: &WatchdogThresholds) -> f32 {
    let (u, v) = to_torus_coords(q);
    let d_t2 = distance_torus((u, v), BLIND_SPOT_CENTER);
    let proximity_met = d_t2 < t.blind_radius;
    if !proximity_met {
        return 0.0;
    }

    let isolation_met = distance_5d(q, &EpistemicState::research_anchor()) > t.isolation_d;
    if !isolation_met {
        return 0.0;
    }

    // Gravity field — real signal if available, else proxy
    let g_mag = match gravity {
        Some(g) => g.abs(),
        None => {
            // Proxy: gravity ≈ 1 - normalized toroidal distance к Research.
            // Near research, gravity strong → 1. Near antipodal, gravity weak → 0.
            // Normalisation by max possible toroidal distance (1/√2).
            let max_td = 1.0_f32 / 2.0_f32.sqrt();
            let r_torus = to_torus_coords(&EpistemicState::research_anchor());
            let dt = distance_torus((u, v), r_torus);
            (1.0 - dt / max_td).max(0.0)
        }
    };

    if g_mag >= t.g_min {
        // gravity strong enough — not in blind spot per gravitational criterion
        return 0.0;
    }

    let f_p = 1.0 - d_t2 / t.blind_radius;
    let f_g = 1.0 - g_mag / t.g_min;
    let kappa = if is_inner_face(v) { 0.1 } else { 0.0 };
    (0.5 * f_p + 0.3 * f_g + 0.2 + kappa).min(1.0).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_thresh() -> WatchdogThresholds {
        WatchdogThresholds::default()
    }

    #[test]
    fn empty_trajectory_has_zero_dispersion() {
        let buf = VecDeque::new();
        assert_eq!(trajectory_dispersion(&buf), 0.0);
    }

    #[test]
    fn constant_trajectory_has_zero_dispersion() {
        let mut buf = VecDeque::new();
        for _ in 0..5 {
            buf.push_back(EpistemicState::new(0.5, 0.5, 0.5, 0.5, 0.5));
        }
        assert!(trajectory_dispersion(&buf) < 1e-6);
    }

    #[test]
    fn dispersed_trajectory_has_nonzero_dispersion() {
        let mut buf = VecDeque::new();
        buf.push_back(EpistemicState::new(0.0, 0.0, 0.0, 0.0, 0.0));
        buf.push_back(EpistemicState::new(1.0, 1.0, 1.0, 1.0, 1.0));
        assert!(trajectory_dispersion(&buf) > 0.1);
    }

    #[test]
    fn circuit_alert_full_when_near_ignorance_low_phi_clustered() {
        // Near ignorance: q close to (1,1,1,1,0); low phi; clustered trajectory
        let q = EpistemicState::new(0.95, 0.95, 0.95, 0.95, 0.05);
        let phi = 0.1; // < 0.4
        let mut traj = VecDeque::new();
        for _ in 0..6 {
            traj.push_back(q);
        }
        let t = default_thresh();
        let s = circuit_risk(&q, phi, &traj, &t);
        assert!(s > 0.0, "Expected nonzero circuit risk, got {}", s);
    }

    #[test]
    fn circuit_zero_when_far_from_failure_anchors() {
        let q = EpistemicState::research_anchor();
        let phi = 0.8;
        let traj = VecDeque::new();
        let t = default_thresh();
        assert_eq!(circuit_risk(&q, phi, &traj, &t), 0.0);
    }

    #[test]
    fn circuit_partial_when_proximity_and_health_but_no_loop() {
        // Near ignorance, low phi, but only 1 point — no loop
        let q = EpistemicState::new(0.95, 0.95, 0.95, 0.95, 0.05);
        let phi = 0.2;
        let mut traj = VecDeque::new();
        traj.push_back(q);
        let t = default_thresh();
        let s = circuit_risk(&q, phi, &traj, &t);
        // Partial: max(0, 0.3 * (1 - 0.2/0.4)) = 0.15
        assert!(s > 0.0 && s < 0.3, "got partial {}", s);
        assert!((s - 0.15).abs() < 1e-5);
    }

    #[test]
    fn drift_alert_when_far_and_overconfident_and_long() {
        // Position far from R and F, high confidence, long since verification
        let q = EpistemicState::new(0.5, 0.5, 0.5, 0.5, 0.8); // confident
                                                              // Verify distances: R = (0.4, 0.6, 0.8, 0.7, 0.2), so distance > 0.7
        let nq = 20;
        let t = default_thresh();
        let s = drift_risk(&q, nq, &t);
        assert!(s > 0.0, "got {}", s);
    }

    #[test]
    fn drift_zero_when_near_research() {
        let q = EpistemicState::research_anchor();
        let s = drift_risk(&q, 30, &default_thresh());
        assert_eq!(s, 0.0);
    }

    #[test]
    fn drift_partial_when_short_duration() {
        let q = EpistemicState::new(0.5, 0.5, 0.5, 0.5, 0.8);
        let nq = 3; // < W=10
        let t = default_thresh();
        let s = drift_risk(&q, nq, &t);
        // partial = (3/10)*0.3 = 0.09
        assert!(s > 0.0 && s < 0.2);
        assert!((s - 0.09).abs() < 1e-5);
    }

    #[test]
    fn blind_spot_alert_at_center() {
        // Place q AT blind spot center (0.9, 0.1)
        let q = EpistemicState::new(0.9, 0.1, 0.9, 0.9, 0.5);
        let t = default_thresh();
        let s = blind_spot_risk(&q, Some(0.01), &t);
        // proximity yes, isolation: dist from research = √(0.5²+0.5²+0.1²+0.2²+0.3²)
        // = √(0.25+0.25+0.01+0.04+0.09) = √0.64 = 0.8 — borderline
        // Need isolation > 0.8, use slightly farther coord
        let q2 = EpistemicState::new(0.9, 0.1, 1.0, 1.0, 0.5);
        let s2 = blind_spot_risk(&q2, Some(0.01), &t);
        assert!(s2 > 0.0, "Expected nonzero blind spot risk, got {}", s2);
        let _ = s; // first assert may be borderline depending on isolation
    }

    #[test]
    fn blind_spot_zero_far_from_center() {
        let q = EpistemicState::research_anchor();
        let s = blind_spot_risk(&q, Some(0.01), &default_thresh());
        assert_eq!(s, 0.0);
    }

    #[test]
    fn blind_spot_zero_when_gravity_strong() {
        let q = EpistemicState::new(0.9, 0.1, 1.0, 1.0, 0.5);
        let s = blind_spot_risk(&q, Some(0.5), &default_thresh());
        // strong gravity (>= g_min) means not in blind spot
        assert_eq!(s, 0.0);
    }
}
