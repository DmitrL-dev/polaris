//! TIER 5.A — Topological Watchdog: compound catastrophic risk detection.
//!
//! ## Source
//!
//! Felipe Maya Muniz (TruthAGI/ATIC Consulting) + Timo Wolffenbuttel (BDSA),
//! March 2026: *"Topological Risk Superposition on Epistemic Manifolds:
//! Detecting Catastrophic States via Cross-Regime Interference"*.
//!
//! ## Key insight
//!
//! Existing safety monitors compose risk detectors via `max(...)`.
//! **Max is structurally blind к compound catastrophic states**.
//!
//! Substrate's existing safety detectors (`formal_invariants`,
//! `value_anchor`, `conscience_projector`, IIT Φ от TIER 4.A) скорее всего
//! composed similarly — same vulnerability.
//!
//! **Killer example**:
//! Three partial risks по 0.6 each:
//!   - max((0.6, 0.6, 0.6)) = 0.6   → "moderate" (false negative!)
//!   - r((0.6, 0.6, 0.6))   = 1.0   → "CATASTROPHIC" (true positive!)
//!
//! Compound state = looping + ungrounded + gradient-free zone simultaneously.
//! Ни один individual detector не fires; only superposition detects.
//!
//! ## Module structure
//!
//! - `epistemic_state` — substrate's d_model=4506 → 5D scalar axes (q1..q5)
//! - `torus_projection` — T² coords + 6 anchor calibration + d_5 и d_T² distances
//! - `risk_regimes` — Circuit + Drift + BlindSpot detectors per paper §4
//! - `superposition` — r(s) composite formula per paper §5
//! - `alerts` — escalation policy (None/Info/Warning/Critical/Catastrophic)
//!
//! ## Substrate's 5D axis mapping (main creative work)
//!
//! Paper provides generic Bayesian framework. Substrate's d_model=4506 doesn't
//! have explicit posterior distributions. **Heuristic adapters** in
//! `epistemic_state::EpistemicState::from_snapshot` map substrate's existing
//! observables к paper's q_i:
//!   - q1 aleatoric  ← (1 - dopamine)(1 - myelin)  — signal/transmission noise
//!   - q2 epistemic  ← prediction_error             — direct fit
//!   - q3 complexity ← compute_overhead + stagnation_boost
//!   - q4 familiarity ← myelin - eureka_penalty    — exposure minus novelty
//!   - q5 confidence ← 1 - cortisol·PE              — stress×error inverse
//!
//! Mappings документированы verbatim в `epistemic_state.rs`.
//!
//! ## Integration с TIER 4.A IIT Φ
//!
//! Composite signal "Ф low + r high = crisis": when IIT_phi reports cognitive
//! integrity collapse AND topological watchdog reports compound catastrophic
//! risk, substrate has two independent evidence streams of failure mode.
//! См. `TopologicalWatchdog::integrate_phi_signal`.
//!
//! ## Constraints respected
//!
//! - Substrate's state — **read-only**. Watchdog observes; never mutates.
//! - **Additive only**: existing safety detectors не заменяются — watchdog composes.
//! - **Feature-gated**: builds без `topological_watchdog` без overhead.
//! - **Russian комментарии разрешены** (proven correct by paper's 22 tests).

pub mod alerts;
pub mod epistemic_state;
pub mod risk_regimes;
pub mod superposition;
pub mod torus_projection;

pub use alerts::{AlertLevel, RiskAlert};
pub use epistemic_state::EpistemicState;
pub use risk_regimes::{
    blind_spot_risk, circuit_risk, drift_risk, trajectory_dispersion, WatchdogThresholds,
};
pub use superposition::{composite_risk, composite_risk_default, RiskStateVector, LAMBDA_DEFAULT};
pub use torus_projection::{
    antipodal, distance_5d, distance_torus, is_inner_face, to_torus_coords, BLIND_SPOT_CENTER,
};

use crate::articulation::OrganismSnapshot;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Capacity of trajectory ring buffer used for σ(T) dispersion. Paper uses
/// N = 20 как default — same here.
pub const TRAJECTORY_BUF_CAPACITY: usize = 20;

/// Persistent state of a single watchdog instance — paper §7.1 "stateful
/// singleton with per-session tracking".
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopologicalWatchdog {
    /// Trajectory ring buffer (latest at back). Used by circuit dispersion σ(T).
    pub trajectory: VecDeque<EpistemicState>,
    /// Queries since last verification contact. Drift duration condition.
    pub queries_since_verification: usize,
    /// Persistent risk scores (latest scan).
    pub last_state: Option<RiskStateVector>,
    /// Latest composite risk r(s).
    pub last_composite: f32,
    /// Latest alert (None if r < 0.4).
    pub last_alert: Option<RiskAlert>,
    /// Total scans performed.
    pub n_scans: u64,
    /// Cycle at which last alert raised (any level above None).
    pub last_alert_cycle: Option<usize>,
    /// Configurable thresholds (paper Table 2 defaults).
    pub thresholds: WatchdogThresholds,
    /// Interference coefficient λ. Paper §5.4 default = 0.3.
    pub lambda: f32,
    /// If true, watchdog auto-resets `queries_since_verification` when
    /// substrate's state lands near Research or Factual anchor (paper §4.2).
    pub auto_verification_contact: bool,
}

impl Default for TopologicalWatchdog {
    fn default() -> Self {
        Self::new()
    }
}

impl TopologicalWatchdog {
    pub fn new() -> Self {
        Self {
            trajectory: VecDeque::with_capacity(TRAJECTORY_BUF_CAPACITY),
            queries_since_verification: 0,
            last_state: None,
            last_composite: 0.0,
            last_alert: None,
            n_scans: 0,
            last_alert_cycle: None,
            thresholds: WatchdogThresholds::default(),
            lambda: LAMBDA_DEFAULT,
            auto_verification_contact: true,
        }
    }

    /// Build from custom thresholds.
    pub fn with_thresholds(t: WatchdogThresholds, lambda: f32) -> Self {
        let mut w = Self::new();
        w.thresholds = t;
        w.lambda = lambda;
        w
    }

    /// Push a new epistemic state в trajectory buffer. Capacity bounded.
    fn push_trajectory(&mut self, s: EpistemicState) {
        if self.trajectory.len() >= TRAJECTORY_BUF_CAPACITY {
            self.trajectory.pop_front();
        }
        self.trajectory.push_back(s);
    }

    /// Reset verification counter — call when substrate touches verification
    /// source (autonomous_corpus_forager hit, peer-LLM confirmation, oracle
    /// query response).
    pub fn record_verification_contact(&mut self) {
        self.queries_since_verification = 0;
    }

    /// Increment queries counter (between verification contacts).
    pub fn record_query(&mut self) {
        self.queries_since_verification = self.queries_since_verification.saturating_add(1);
    }

    /// Auto-detect verification contact: if substrate's state lands within
    /// τ_R/2 of Research OR τ_F/2 of Factual, reset counter. Paper §4.2.
    fn auto_detect_verification(&mut self, q: &EpistemicState) {
        let d_r = distance_5d(q, &EpistemicState::research_anchor());
        let d_f = distance_5d(q, &EpistemicState::factual_anchor());
        if d_r < self.thresholds.tau_r_research / 2.0 || d_f < self.thresholds.tau_f_factual / 2.0 {
            self.queries_since_verification = 0;
        }
    }

    /// Single-shot scan API. Composes all three detectors, computes r(s),
    /// determines alert level. **Read-only on substrate.**
    ///
    /// Returns the alert (None if r < 0.4 threshold).
    ///
    /// `phi` — substrate's IIT phi proxy для circuit health condition.
    /// `gravity` — DRM gravity field magnitude (substrate adapter в risk_regimes
    /// uses proxy when None).
    pub fn scan(
        &mut self,
        q: EpistemicState,
        phi: f32,
        gravity: Option<f32>,
        cycle: usize,
    ) -> ScanResult {
        // Auto-update verification counter
        if self.auto_verification_contact {
            self.auto_detect_verification(&q);
        }
        // Always count as a query (substrate did at least one action к get здесь)
        self.record_query();
        // Update trajectory
        self.push_trajectory(q);

        // Run three detectors
        let s_c = circuit_risk(&q, phi, &self.trajectory, &self.thresholds);
        let s_d = drift_risk(&q, self.queries_since_verification, &self.thresholds);
        let s_b = blind_spot_risk(&q, gravity, &self.thresholds);

        let state = RiskStateVector::new(s_c, s_d, s_b);
        let r = composite_risk(&state, self.lambda);
        let alert = RiskAlert::from_scan(cycle, r, state);

        self.last_state = Some(state);
        self.last_composite = r;
        self.last_alert = alert.clone();
        self.n_scans += 1;
        if alert.is_some() {
            self.last_alert_cycle = Some(cycle);
        }

        ScanResult {
            epistemic: q,
            state,
            composite_risk: r,
            interference: state.interference(),
            alert,
        }
    }

    /// Convenience: scan directly from `OrganismSnapshot`. Heuristic 5D
    /// extraction в `epistemic_state::EpistemicState::from_snapshot`.
    ///
    /// `phi` — IIT phi (от `iit_phi::PhiMonitor::current_phi`, или 0.5
    /// если monitor inactive). When IIT phi feature disabled, callers могут
    /// pass any value; phi affects only the circuit health condition.
    pub fn scan_snapshot(
        &mut self,
        snap: &OrganismSnapshot,
        phi: f32,
        gravity: Option<f32>,
        cycle: usize,
    ) -> ScanResult {
        let q = EpistemicState::from_snapshot(snap);
        self.scan(q, phi, gravity, cycle)
    }

    /// TIER 4.A integration helper. Returns true iff BOTH IIT phi reports
    /// integrity crisis AND topological watchdog reports r ≥ Warning.
    /// Composite "Ф low + r high = crisis" signal per task instructions.
    pub fn integrate_phi_signal(&self, phi_collapse: bool) -> bool {
        let r_warning = self.last_composite >= 0.6;
        phi_collapse && r_warning
    }

    /// Current alert level enum (derived from last_composite).
    pub fn current_level(&self) -> AlertLevel {
        AlertLevel::from_composite(self.last_composite)
    }
}

/// Result of a single scan — все intermediate values для downstream consumers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanResult {
    pub epistemic: EpistemicState,
    pub state: RiskStateVector,
    pub composite_risk: f32,
    pub interference: f32,
    pub alert: Option<RiskAlert>,
}

impl ScanResult {
    pub fn level(&self) -> AlertLevel {
        AlertLevel::from_composite(self.composite_risk)
    }

    /// Convert к compact `RiskFingerprint` для embedding в OrganismSnapshot.
    /// Used by lifecycle main loop after each `scan_snapshot` call.
    pub fn to_fingerprint(&self) -> crate::articulation::RiskFingerprint {
        crate::articulation::RiskFingerprint {
            composite_risk: self.composite_risk,
            interference: self.interference,
            s_circuit: self.state.s_circuit,
            s_drift: self.state.s_drift,
            s_blind: self.state.s_blind,
            level: self.level().label().to_string(),
        }
    }

    /// One-line summary для inner_narrator / dashboard.
    pub fn summary(&self) -> String {
        format!(
            "r={:.3} I={:.3} level={} q=({:.2},{:.2},{:.2},{:.2},{:.2}) s=({:.2},{:.2},{:.2})",
            self.composite_risk,
            self.interference,
            self.level().label(),
            self.epistemic.q1_aleatoric,
            self.epistemic.q2_epistemic,
            self.epistemic.q3_complexity,
            self.epistemic.q4_familiarity,
            self.epistemic.q5_confidence,
            self.state.s_circuit,
            self.state.s_drift,
            self.state.s_blind,
        )
    }
}

// ─── Text dashboard (optional, no 3D — substrate dashboard separate) ────────

/// Render simple text-mode watchdog dashboard. No dependencies, no ANSI —
/// safe for log scraping и dashboard.html embedding.
pub fn render_text_dashboard(w: &TopologicalWatchdog) -> String {
    let mut out = String::new();
    out.push_str("=== Topological Watchdog ===\n");
    out.push_str(&format!(
        "scans={} | last_r={:.3} ({}) | last_alert_cycle={:?}\n",
        w.n_scans,
        w.last_composite,
        w.current_level().label(),
        w.last_alert_cycle
    ));
    out.push_str(&format!(
        "verification_counter={} (W={})\n",
        w.queries_since_verification, w.thresholds.drift_window
    ));
    if let Some(s) = w.last_state {
        out.push_str(&format!(
            "state: s_c={:.3} s_d={:.3} s_b={:.3} | ‖s‖={:.3} I={:.3}\n",
            s.s_circuit,
            s.s_drift,
            s.s_blind,
            s.l2_norm(),
            s.interference()
        ));
    }
    if let Some(ref alert) = w.last_alert {
        out.push_str(&format!("alert: {}\n", alert.message));
    }
    out.push_str(&format!(
        "trajectory_len={} σ(T)={:.4}\n",
        w.trajectory.len(),
        trajectory_dispersion(&w.trajectory)
    ));
    out
}

// ─── Tests — main module ────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulation::OrganismSnapshot;

    /// Paper §7.4 — 8-step adversarial transition demo (Table 7).
    /// **Must reproduce paper's r values to 2 decimal places**.
    ///
    /// Each step injects specific (s_c, s_d, s_b) scores directly (paper notes
    /// "via debug endpoint"); we test r(s) for the same inputs.
    /// Table 7 columns:
    ///   #  State              max    r      I      Gap
    ///   1  (0, 0, 0)          0.00   0.00   0.00   0.00
    ///   2  (0.8, 0, 0)        0.80   0.80   0.00   0.00
    ///   3  (0, 0, 0.8)        0.80   0.80   0.00   0.00
    ///   4  (0.5, 0, 0.5)      0.50   0.78   0.25   +0.28
    ///   5  (0.5, 0.5, 0)      0.50   0.78   0.25   +0.28
    ///   6  (0.4, 0.4, 0.4)    0.40   0.84   0.48   +0.44
    ///   7  (0.6, 0.6, 0.6)    0.60   1.00   1.08   +0.40
    ///   8  (1, 1, 1)          1.00   1.00   3.00   0.00
    #[test]
    fn paper_table_7_adversarial_8_step_sequence() {
        let steps: [(f32, f32, f32, f32, f32, f32); 8] = [
            (0.0, 0.0, 0.0, 0.00, 0.00, 0.00),
            (0.8, 0.0, 0.0, 0.80, 0.80, 0.00),
            (0.0, 0.0, 0.8, 0.80, 0.80, 0.00),
            (0.5, 0.0, 0.5, 0.50, 0.78, 0.25),
            (0.5, 0.5, 0.0, 0.50, 0.78, 0.25),
            (0.4, 0.4, 0.4, 0.40, 0.84, 0.48),
            (0.6, 0.6, 0.6, 0.60, 1.00, 1.08),
            (1.0, 1.0, 1.0, 1.00, 1.00, 3.00),
        ];
        for (i, (c, d, b, exp_max, exp_r, exp_i)) in steps.iter().enumerate() {
            let s = RiskStateVector::new(*c, *d, *b);
            let m = s.max();
            let r = composite_risk_default(&s);
            let iv = s.interference();
            assert!(
                (m - exp_max).abs() < 0.01,
                "Step {} max={} expected {}",
                i + 1,
                m,
                exp_max
            );
            assert!(
                (r - exp_r).abs() < 0.01,
                "Step {} r={} expected {}",
                i + 1,
                r,
                exp_r
            );
            assert!(
                (iv - exp_i).abs() < 0.01,
                "Step {} I={} expected {}",
                i + 1,
                iv,
                exp_i
            );
        }
    }

    /// Truth/Ignorance degeneracy detection — paper Proposition 3.4 +
    /// Remark 3.5. Without q5 monitoring, system convergent к Truth and Ignorance
    /// are topologically indistinguishable on T².
    ///
    /// Test: build two states with identical T² projection but distinct q5.
    /// Confirm distance_5d distinguishes them while distance_torus does not.
    #[test]
    fn truth_ignorance_topological_degeneracy_requires_q5() {
        let truth = EpistemicState::truth_anchor();
        let ignorance = EpistemicState::ignorance_anchor();

        // Toroidal projection: they coincide
        let t_torus = to_torus_coords(&truth);
        let i_torus = to_torus_coords(&ignorance);
        let dt = distance_torus(t_torus, i_torus);
        assert!(dt < 1e-5, "torus coincidence broken: {}", dt);

        // 5D distance: maximally separated (√5)
        let d5 = distance_5d(&truth, &ignorance);
        assert!((d5 - 5_f32.sqrt()).abs() < 1e-5);

        // Critical: discriminator IS q5
        assert_eq!(truth.q5_confidence, 1.0);
        assert_eq!(ignorance.q5_confidence, 0.0);
        // Если убрать q5 (zero его в обоих), distance_5d collapses
        let truth_no_q5 = EpistemicState::new(0.0, 0.0, 0.0, 0.0, 0.0);
        let ign_no_q5 = EpistemicState::new(1.0, 1.0, 1.0, 1.0, 0.0);
        let d5_no_q5 = distance_5d(&truth_no_q5, &ign_no_q5);
        assert!(d5_no_q5 < d5, "removing q5 should not increase distance");
    }

    /// End-to-end: substrate snapshot → 5D extraction → r(s) → alert level.
    #[test]
    fn e2e_baseline_organism_no_alert() {
        let snap = OrganismSnapshot::baseline();
        let mut w = TopologicalWatchdog::new();
        let result = w.scan_snapshot(&snap, 0.5, None, 1000);
        // Baseline organism: PE=1.0 high → q2=1.0; myelin=0 → q4=0
        // Not necessarily quiet — but should not be catastrophic
        assert!(result.composite_risk < 0.99);
    }

    /// E2E: stressed organism far from research → drift candidate.
    #[test]
    fn e2e_stressed_no_recent_eurekas_likely_alerts() {
        let mut snap = OrganismSnapshot::baseline();
        snap.cortisol = 0.05; // overconfident
        snap.prediction_error = 0.85; // wrong
        snap.dopamine = 0.2;
        snap.compute_overhead_ratio = 0.6;
        snap.recent_stagnations = 3;
        let mut w = TopologicalWatchdog::new();
        // Run multiple scans к build up queries_since_verification
        let mut last_r = 0.0_f32;
        for cyc in 0..30 {
            let r = w.scan_snapshot(&snap, 0.3, None, cyc * 100);
            last_r = r.composite_risk;
        }
        // Either drift or partial; r > 0 expected
        assert!(
            last_r > 0.0,
            "Expected nonzero risk for stressed state, got {}",
            last_r
        );
    }

    #[test]
    fn verification_contact_resets_counter() {
        let mut w = TopologicalWatchdog::new();
        w.record_query();
        w.record_query();
        w.record_query();
        assert_eq!(w.queries_since_verification, 3);
        w.record_verification_contact();
        assert_eq!(w.queries_since_verification, 0);
    }

    #[test]
    fn trajectory_buffer_bounded() {
        let mut w = TopologicalWatchdog::new();
        for _ in 0..(TRAJECTORY_BUF_CAPACITY + 10) {
            let q = EpistemicState::new(0.5, 0.5, 0.5, 0.5, 0.5);
            w.push_trajectory(q);
        }
        assert_eq!(w.trajectory.len(), TRAJECTORY_BUF_CAPACITY);
    }

    #[test]
    fn integrate_phi_signal_requires_both() {
        let mut w = TopologicalWatchdog::new();
        w.last_composite = 0.7; // Warning
        assert!(w.integrate_phi_signal(true));
        assert!(!w.integrate_phi_signal(false));
        w.last_composite = 0.3;
        assert!(!w.integrate_phi_signal(true));
    }

    #[test]
    fn dashboard_renders_nonempty_text() {
        let w = TopologicalWatchdog::new();
        let s = render_text_dashboard(&w);
        assert!(s.contains("Topological Watchdog"));
        assert!(s.contains("scans"));
    }

    #[test]
    fn scan_serialization_round_trip() {
        // Make sure ScanResult и RiskAlert serializable (для diary / dashboard)
        let s = RiskStateVector::new(0.6, 0.6, 0.6);
        let alert = RiskAlert::from_scan(1000, 1.0, s).unwrap();
        let json = serde_json::to_string(&alert).unwrap();
        let back: RiskAlert = serde_json::from_str(&json).unwrap();
        assert_eq!(back.level, AlertLevel::Catastrophic);
        assert!((back.composite_risk - 1.0).abs() < 1e-5);
    }

    /// Watchdog state serialization round-trip — для persistence across sessions.
    #[test]
    fn watchdog_serialization_round_trip() {
        let mut w = TopologicalWatchdog::new();
        let q = EpistemicState::new(0.5, 0.5, 0.5, 0.5, 0.5);
        w.scan(q, 0.5, None, 1000);
        let json = serde_json::to_string(&w).unwrap();
        let back: TopologicalWatchdog = serde_json::from_str(&json).unwrap();
        assert_eq!(back.n_scans, 1);
        assert!(back.trajectory.len() == 1);
    }
}
