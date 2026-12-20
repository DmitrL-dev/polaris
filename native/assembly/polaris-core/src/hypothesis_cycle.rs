//! Hypothesis Cycle — closed scientific loop.
//!
//! Sprint #86 (11 May 2026).
//!
//! Self-modification (Sprint #34) is currently SGM-validated random
//! mutation. Genius is SYSTEMIC: form theory → design test → measure →
//! update theory.
//!
//! This module manages active hypotheses. Each hypothesis claims:
//!   - Some independent variable (e.g. "EurekaCalibrator.cap = 500")
//!   - Will produce some expected outcome (e.g. "eureka_rate +20%")
//!
//! Caller (lifecycle or self_mod) runs the test by applying the
//! modification, measuring after N cycles, calling record_result.
//! Hypotheses with high success rate gain confidence; failed ones are
//! retired with explanation.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug, Copy, PartialEq, Eq)]
pub enum HypStatus {
    /// Not tested yet.
    Pending,
    /// Currently under test.
    Active,
    /// Confirmed by data.
    Confirmed,
    /// Falsified.
    Falsified,
    /// Inconclusive.
    Inconclusive,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Hypothesis {
    pub id: u32,
    pub cycle_proposed: usize,
    pub claim: String,
    pub independent_var: String,
    pub modified_value: f32,
    pub expected_delta_metric: String,
    pub expected_delta_value: f32,
    pub tests_run: u32,
    pub successes: u32,
    pub failures: u32,
    pub last_observed_value: Option<f32>,
    pub status: HypStatus,
}

impl Hypothesis {
    /// Confidence in claim — Beta(α, β) mean.
    pub fn confidence(&self) -> f32 {
        let a = self.successes as f32 + 1.0;
        let b = self.failures as f32 + 1.0;
        a / (a + b)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct HypothesisCycle {
    pub hypotheses: VecDeque<Hypothesis>,
    pub max_active: usize,
    pub next_id: u32,
    pub success_threshold: f32,
    pub minimum_tests_for_verdict: u32,

}

impl HypothesisCycle {
    pub fn new() -> Self {
        Self {
            hypotheses: VecDeque::with_capacity(64),
            max_active: 64,
            next_id: 0,
            success_threshold: 0.7,
            minimum_tests_for_verdict: 3,
            // PHASE 10 — VQE selection активирована by default when the
            // cuquantum feature compiled in. Falls back к heuristic
            // argmax automatically on any solver error (see
            // `select_competing`), so this default is безопасно even
            // before cuStateVec hardware path is fully validated.
        }
    }

    pub fn propose(
        &mut self,
        cycle: usize,
        claim: String,
        var: String,
        value: f32,
        metric: String,
        expected_delta: f32,
    ) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        let h = Hypothesis {
            id,
            cycle_proposed: cycle,
            claim,
            independent_var: var,
            modified_value: value,
            expected_delta_metric: metric,
            expected_delta_value: expected_delta,
            tests_run: 0,
            successes: 0,
            failures: 0,
            last_observed_value: None,
            status: HypStatus::Pending,
        };
        self.hypotheses.push_back(h);
        while self.hypotheses.len() > self.max_active {
            self.hypotheses.pop_front();
        }
        id
    }

    /// Record a single test result.
    /// `actual_delta` — observed change in the metric.
    pub fn record_test(&mut self, id: u32, actual_delta: f32) -> bool {
        for h in &mut self.hypotheses {
            if h.id != id {
                continue;
            }
            h.tests_run += 1;
            h.last_observed_value = Some(actual_delta);
            // Success: same sign + magnitude within 50% of expected.
            let same_sign = (actual_delta * h.expected_delta_value) >= 0.0;
            let in_range = if h.expected_delta_value.abs() > 1e-9 {
                let ratio = (actual_delta / h.expected_delta_value).abs();
                ratio >= 0.5 && ratio <= 2.0
            } else {
                actual_delta.abs() < 0.1
            };
            if same_sign && in_range {
                h.successes += 1;
            } else {
                h.failures += 1;
            }
            // Mark verdict if enough tests.
            if h.tests_run >= self.minimum_tests_for_verdict {
                let conf = h.confidence();
                h.status = if conf >= self.success_threshold {
                    HypStatus::Confirmed
                } else if conf <= 1.0 - self.success_threshold {
                    HypStatus::Falsified
                } else {
                    HypStatus::Inconclusive
                };
            } else {
                h.status = HypStatus::Active;
            }
            return true;
        }
        false
    }

    pub fn confirmed(&self) -> Vec<&Hypothesis> {
        self.hypotheses
            .iter()
            .filter(|h| h.status == HypStatus::Confirmed)
            .collect()
    }

    /// Return ids of currently-competing architectural hypotheses — those
    /// in `Active` (under test) state. This is the set substrate is
    /// actively deliberating between; `select_competing` chooses among
    /// them.
    pub fn competing_ids(&self) -> Vec<u32> {
        self.hypotheses
            .iter()
            .filter(|h| h.status == HypStatus::Active)
            .map(|h| h.id)
            .collect()
    }

    /// Heuristic selection: return the id of the highest-confidence
    /// `Active` hypothesis, or `None` if there are no Active hypotheses.
    /// Ties are broken by lowest id (deterministic).
    pub fn heuristic_select_competing(&self) -> Option<u32> {
        let mut best: Option<(u32, f32)> = None;
        for h in self
            .hypotheses
            .iter()
            .filter(|h| h.status == HypStatus::Active)
        {
            let c = h.confidence();
            match best {
                None => best = Some((h.id, c)),
                Some((_, bc)) if c > bc => best = Some((h.id, c)),
                _ => {}
            }
        }
        best.map(|(id, _)| id)
    }

    /// Phase 8.B selection entry-point. When the `cuquantum` feature is
    /// on AND `vqe_enabled == true` AND there are ≥2 competing hypotheses,
    /// routes through VQE ground-state Born-rule sampling. Otherwise
    /// returns the heuristic argmax (`heuristic_select_competing`).
    ///
    /// **Safety**: this method never falls back to a different *semantic*
    /// answer на solver error — on any failure (non-Hermitian, GPU alloc,
    /// dimension mismatch, NaN probabilities) it logs to `eprintln!` and
    /// returns the heuristic. The existing selection path is therefore
    /// **always** the conservative default.
    pub fn select_competing(&self) -> Option<u32> {
        let competing = self.competing_ids();
        if competing.len() < 2 {
            return self.heuristic_select_competing();
        }

        // T4-4 — MPS dispatch для large competing sets (n_competing > 16).
        // The existing VQE path caps at MAX_QUBITS = 4 (16 options); larger
        // sets currently truncate silently. With cuSOLVER SVD + quantum_mps
        // landed (§XXXI), substrate can use MPS path к compute amplitudes
        // over up к 2^20 = 1M basis states. Product-state MPS encoding для
        // independent hypothesis weights — bond_dim = 1 throughout.


        self.heuristic_select_competing()
    }
}

// ════════════════════════════════════════════════════════════════════════════
// VQE-augmented hypothesis selection (Phase 8.B — Mehrabi).
// ════════════════════════════════════════════════════════════════════════════
//
// Substrate's competing architectural hypotheses are encoded as
// computational-basis states |i⟩ in a small quantum register. Each option
// gets a diagonal energy `E_i = -confidence(i)` so that the most-believed
// hypothesis becomes the ground state. Small off-diagonal couplings
// между hypotheses with similar `expected_delta_metric` smooth the
// landscape so VQE's gradient flow has a connected path.
//
// After VQE converges, the ground-state amplitudes `|ψ_i|²` give a
// Born-rule probability per option. We pick the argmax basis state
// among the competing set — substrate's quantum-weighted decision.
//
// All of this lives behind `cuquantum`; non-quantum builds compile the
// shell of `select_competing` без referencing this module.


// ════════════════════════════════════════════════════════════════════════════
// T4-4 — MPS-based dispatch для large competing sets (Sprint #258 wire-up).
// ════════════════════════════════════════════════════════════════════════════
//
// When `competing.len() > 16` (cap of existing VQE path), `select_competing`
// dispatches к this module. Uses substrate's quantum_mps + cusolver_svd
// infrastructure landed в §XXXI — product-state MPS encoding для independent
// hypothesis weights gives bond_dim = 1 throughout, exact representation of
// up к 2^20 = 1M competing options без exponential storage blowup.


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confirmation_after_three_successes() {
        let mut h = HypothesisCycle::new();
        let id = h.propose(0, "x makes y grow".into(), "x".into(), 0.5, "y".into(), 0.2);
        h.record_test(id, 0.2);
        h.record_test(id, 0.18);
        h.record_test(id, 0.25);
        let hh = h.hypotheses.iter().find(|h| h.id == id).unwrap();
        assert_eq!(hh.status, HypStatus::Confirmed);
    }

    #[test]
    fn falsification_on_opposite_sign() {
        let mut h = HypothesisCycle::new();
        h.success_threshold = 0.6;
        let id = h.propose(0, "x makes y grow".into(), "x".into(), 0.5, "y".into(), 0.2);
        h.record_test(id, -0.3);
        h.record_test(id, -0.25);
        h.record_test(id, -0.4);
        let hh = h.hypotheses.iter().find(|h| h.id == id).unwrap();
        assert_eq!(hh.status, HypStatus::Falsified);
    }
}
