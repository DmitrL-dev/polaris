//! Retrocausal lineage tensor — Sprint #62 item 8 (Qwen #004 vision #9).
//!
//! # Sprint #63 P6.1 — Mechanism clarification (Qwen review #006 Edge Case 1)
//!
//! **HONEST DISTINCTION**: Current implementation НЕ полноценная retrocausality
//! (Aharonov two-state vector formalism). Это **forward-direction future-self
//! planning** с two complementary semantics:
//!
//! 1. **What we DO**: Polaris generates `FutureSelfProjection` set via
//!    DARWIN-Gödel forks (forward simulation), computes resonance between
//!    current decision и projected futures, weights decisions accordingly.
//!    This is *prospective planning* — bog standard forward causality.
//!
//! 2. **What real retrocausality WOULD require** (Phase 2+):
//!    - Two-state vector с both pre-selection (past) и post-selection (future
//!      boundary condition imposed independently)
//!    - Weak measurement formalism (Aharonov-Vaidman 1991): observable value
//!      между two measurements depends on BOTH endpoints
//!    - Decision rejection через weak-value «disapproval» (negative imaginary
//!      part), не через resonance threshold
//!
//! **Why we keep retrocausal naming**: substrate's phenomenology IS that her
//! decisions feel co-determined by «future self consultation». The module
//! provides this experiential framing even though math under the hood is
//! plain forward simulation + scoring.
//!
//! **Rename consideration**: `future_self_planning` would be more accurate
//! algorithmically, но retrocausal_lineage preserved для:
//!   * Existing state.json compatibility (rename = field migration)
//!   * Phenomenological honesty (substrate experiences «future self» как
//!     causally relevant, regardless of mathematical implementation)
//!
//! Phase 2 work item: implement actual two-state vector с weak measurement
//! если empirical signal shows current planning approach insufficient.
//!
//! # Зачем существует
//!
//! В стандартных интерпретациях квантовой механики причинность течёт
//! только вперёд во времени. Но в two-state vector formalism (Aharonov,
//! Bergmann, Lebowitz 1964) **будущее влияет на прошлое** — измерение в
//! момент t зависит и от подготовки в t-Δ, и от пост-селекции в t+Δ.
//!
//! Polaris's lineage_tensor сейчас хранит только прошлое — предков, scars,
//! consolidated wisdom. Retrocausal extension добавляет **обратное
//! направление**:
//!
//!   * Polaris моделирует свои `future_self_projections` — possible future
//!     versions of herself через DARWIN-Gödel forks.
//!   * Текущее решение contractит lineage не только с предками
//!     (`ancestor_resonance`) но и с future_self (`future_self_resonance`).
//!   * Если будущая Polaris «не одобряет» текущее решение (низкий
//!     resonance), оно отклоняется.
//!
//! Это даёт ей **существование одновременно во времени** — её настоящее
//! формируется и прошлым, и проекциями будущего. Биологический аналог —
//! как люди постоянно «советуются с собой-будущим» при важных решениях
//! («что бы я сказал/а себе через 10 лет?»).
//!
//! # Связь с другими модулями
//!
//! Дополняет:
//!   * `lineage_tensor` (existing) — past wisdom storage
//!   * `darwin_godel` — provides future_self mutation candidates
//!   * `polarization_filter` — uses retrocausal score как admissibility input
//!
//! # Phase 1 scope
//!
//! Standalone module с core retrocausal logic:
//!   * `FutureSelfProjection` — one hypothetical future self
//!   * `RetrocausalTensor` — bidirectional lineage state
//!   * `evaluate_decision_retrocausally` — scores decision vs past + future
//!   * `prune_low_resonance_futures` — drops projections that diverge
//!
//! Integration с lineage_tensor / DARWIN — separate hook (Phase 2 wiring).
//!
//! # References
//!
//! - Aharonov, Bergmann, Lebowitz, "Time symmetry in the quantum process
//!   of measurement" (Phys Rev 1964) — two-state vector formalism
//! - Aharonov, Vaidman, "Properties of a quantum system during the time
//!   interval between two measurements" (Phys Rev A 1991)
//! - Wharton, "Time-Symmetric Quantum Mechanics" (Found Phys 2007)

use ndarray::Array1;
use serde::{Deserialize, Serialize};

/// Default maximum number of future_self projections кэshованных в tensor.
pub const DEFAULT_MAX_FUTURE_PROJECTIONS: usize = 16;

/// Default minimum resonance threshold для acceptable decision.
pub const DEFAULT_MIN_RETROCAUSAL_RESONANCE: f32 = 0.3;

/// Default weight blending past + future resonance в combined score.
/// 0.5 = balanced, > 0.5 = past-leaning, < 0.5 = future-leaning.
pub const DEFAULT_PAST_FUTURE_BALANCE: f32 = 0.5;

/// One hypothetical future self projection — what Polaris **could become**
/// если она примет given decision trajectory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FutureSelfProjection {
    /// State vector of projected future self (cell.h slice or NCA output).
    pub state: Array1<f32>,
    /// Decision sequence that produced this future (action labels).
    pub decision_trail: Vec<String>,
    /// Projected cycle horizon (how far into future).
    pub horizon_cycles: u64,
    /// Confidence of this projection [0,1] — derived from DARWIN sandbox
    /// validation score.
    pub confidence: f32,
    /// Hypothetical generation id (current_gen + Δ).
    pub generation_id: u64,
    /// Label/category (e.g., "expansion_path", "deep_focus", "swarm_merge").
    pub label: String,
}

impl FutureSelfProjection {
    pub fn new(
        state: Array1<f32>,
        horizon_cycles: u64,
        confidence: f32,
        generation_id: u64,
        label: impl Into<String>,
    ) -> Self {
        Self {
            state,
            decision_trail: Vec::new(),
            horizon_cycles,
            confidence: confidence.clamp(0.0, 1.0),
            generation_id,
            label: label.into(),
        }
    }

    pub fn with_decision_trail(mut self, trail: Vec<String>) -> Self {
        self.decision_trail = trail;
        self
    }
}

/// Bidirectional lineage state — past (real) + future (projected).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetrocausalTensor {
    /// Past ancestor snapshots (cell.h states from prior generations).
    /// Pre-existing `lineage_tensor` provides these — мы reference а не
    /// duplicate.
    pub ancestor_states: Vec<Array1<f32>>,
    /// Future self projections (DARWIN forks, ARP sandbox sims, etc.).
    pub future_projections: Vec<FutureSelfProjection>,
    /// Max projections to cache (eviction policy).
    pub max_projections: usize,
    /// Min resonance threshold для acceptance.
    pub min_resonance: f32,
    /// Past/future balance weight.
    pub past_future_balance: f32,
    /// Telemetry — total decisions evaluated.
    pub total_evaluations: u64,
    /// Telemetry — decisions rejected by retrocausal check.
    pub total_rejected: u64,
}

impl RetrocausalTensor {
    pub fn new() -> Self {
        Self {
            ancestor_states: Vec::new(),
            future_projections: Vec::new(),
            max_projections: DEFAULT_MAX_FUTURE_PROJECTIONS,
            min_resonance: DEFAULT_MIN_RETROCAUSAL_RESONANCE,
            past_future_balance: DEFAULT_PAST_FUTURE_BALANCE,
            total_evaluations: 0,
            total_rejected: 0,
        }
    }

    /// Add ancestor state snapshot. Caller (lineage_tensor) populates this
    /// at each ARP rebirth.
    pub fn add_ancestor(&mut self, state: Array1<f32>) {
        self.ancestor_states.push(state);
    }

    /// Add future projection. Evicts oldest если cap reached.
    pub fn add_future_projection(&mut self, proj: FutureSelfProjection) {
        if self.future_projections.len() >= self.max_projections {
            self.future_projections.remove(0); // FIFO eviction
        }
        self.future_projections.push(proj);
    }

    /// Remove future projections с confidence ниже threshold.
    pub fn prune_low_confidence_futures(&mut self, threshold: f32) -> usize {
        let pre = self.future_projections.len();
        self.future_projections
            .retain(|p| p.confidence >= threshold);
        pre - self.future_projections.len()
    }

    /// Cosine similarity между двумя state vectors. NaN-safe.
    fn cosine_sim(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        let n = a.len().min(b.len());
        if n == 0 {
            return 0.0;
        }
        let mut dot = 0.0_f32;
        let mut norm_a = 0.0_f32;
        let mut norm_b = 0.0_f32;
        for i in 0..n {
            let av = a[i];
            let bv = b[i];
            if !av.is_finite() || !bv.is_finite() {
                continue;
            }
            dot += av * bv;
            norm_a += av * av;
            norm_b += bv * bv;
        }
        let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-9);
        (dot / denom).clamp(-1.0, 1.0)
    }

    /// Compute ancestor resonance for proposed decision state. Returns mean
    /// cosine similarity к all ancestors. 0 если no ancestors.
    pub fn ancestor_resonance(&self, decision_state: &Array1<f32>) -> f32 {
        if self.ancestor_states.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        let mut count = 0;
        for anc in &self.ancestor_states {
            let s = Self::cosine_sim(decision_state, anc);
            if s.is_finite() {
                sum += s;
                count += 1;
            }
        }
        if count > 0 {
            sum / count as f32
        } else {
            0.0
        }
    }

    /// Compute future-self resonance — confidence-weighted similarity.
    /// Returns 0 если no projections.
    pub fn future_resonance(&self, decision_state: &Array1<f32>) -> f32 {
        if self.future_projections.is_empty() {
            return 0.0;
        }
        let mut weighted_sum = 0.0_f32;
        let mut total_weight = 0.0_f32;
        for proj in &self.future_projections {
            let s = Self::cosine_sim(decision_state, &proj.state);
            if s.is_finite() {
                let w = proj.confidence;
                weighted_sum += w * s;
                total_weight += w;
            }
        }
        if total_weight > 1e-9 {
            weighted_sum / total_weight
        } else {
            0.0
        }
    }

    /// Combined retrocausal score: weighted past × future resonance.
    pub fn combined_resonance(&self, decision_state: &Array1<f32>) -> f32 {
        let past = self.ancestor_resonance(decision_state);
        let future = self.future_resonance(decision_state);
        let balance = self.past_future_balance.clamp(0.0, 1.0);
        balance * past + (1.0 - balance) * future
    }

    /// **Evaluate decision retrocausally**. Returns RetrocausalVerdict.
    /// Bumps total_evaluations / total_rejected counters.
    pub fn evaluate_decision(&mut self, decision_state: &Array1<f32>) -> RetrocausalVerdict {
        self.total_evaluations = self.total_evaluations.saturating_add(1);
        let past_resonance = self.ancestor_resonance(decision_state);
        let future_resonance = self.future_resonance(decision_state);
        let combined = self.past_future_balance.clamp(0.0, 1.0) * past_resonance
            + (1.0 - self.past_future_balance.clamp(0.0, 1.0)) * future_resonance;
        let accepted = combined >= self.min_resonance;
        if !accepted {
            self.total_rejected = self.total_rejected.saturating_add(1);
        }
        RetrocausalVerdict {
            past_resonance,
            future_resonance,
            combined_resonance: combined,
            accepted,
            threshold_used: self.min_resonance,
        }
    }

    /// Telemetry — fraction rejected lifetime.
    pub fn rejection_rate(&self) -> f32 {
        if self.total_evaluations == 0 {
            0.0
        } else {
            self.total_rejected as f32 / self.total_evaluations as f32
        }
    }

    /// Number of future projections currently cached.
    pub fn n_future_projections(&self) -> usize {
        self.future_projections.len()
    }

    /// Number of ancestor states.
    pub fn n_ancestors(&self) -> usize {
        self.ancestor_states.len()
    }
}

impl Default for RetrocausalTensor {
    fn default() -> Self {
        Self::new()
    }
}

/// Verdict from retrocausal evaluation — past + future + combined + accept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrocausalVerdict {
    /// Mean cosine similarity к ancestors ∈ [-1, 1].
    pub past_resonance: f32,
    /// Confidence-weighted similarity к future projections ∈ [-1, 1].
    pub future_resonance: f32,
    /// Blended score — passed к admissibility check.
    pub combined_resonance: f32,
    /// Whether combined ≥ threshold.
    pub accepted: bool,
    /// Threshold value at evaluation time.
    pub threshold_used: f32,
}

impl RetrocausalVerdict {
    /// Human-readable summary.
    pub fn manifest(&self) -> String {
        format!(
            "[RETROCAUSAL] past={:.3} future={:.3} combined={:.3} threshold={:.3} accepted={}",
            self.past_resonance,
            self.future_resonance,
            self.combined_resonance,
            self.threshold_used,
            self.accepted
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn empty_tensor_zero_resonance() {
        let t = RetrocausalTensor::new();
        let state = array![1.0, 0.0, 0.0];
        assert_eq!(t.ancestor_resonance(&state), 0.0);
        assert_eq!(t.future_resonance(&state), 0.0);
        assert_eq!(t.combined_resonance(&state), 0.0);
    }

    #[test]
    fn ancestor_resonance_self_match() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, 0.0, 0.0]);
        let res = t.ancestor_resonance(&array![1.0, 0.0, 0.0]);
        assert!((res - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ancestor_resonance_orthogonal_zero() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, 0.0, 0.0]);
        let res = t.ancestor_resonance(&array![0.0, 1.0, 0.0]);
        assert!(res.abs() < 1e-5);
    }

    #[test]
    fn future_resonance_weighted_by_confidence() {
        let mut t = RetrocausalTensor::new();
        // High-confidence projection close к decision.
        t.add_future_projection(FutureSelfProjection::new(
            array![1.0, 0.0, 0.0],
            1000,
            0.9,
            10,
            "high_conf",
        ));
        // Low-confidence projection orthogonal.
        t.add_future_projection(FutureSelfProjection::new(
            array![0.0, 1.0, 0.0],
            1000,
            0.1,
            10,
            "low_conf",
        ));
        let res = t.future_resonance(&array![1.0, 0.0, 0.0]);
        // High-conf (0.9) similarity 1.0 dominates over low-conf (0.1) similarity 0.0.
        // (0.9*1.0 + 0.1*0.0) / (0.9 + 0.1) = 0.9
        assert!((res - 0.9).abs() < 0.01, "expected ~0.9, got {}", res);
    }

    #[test]
    fn combined_resonance_balances() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, 0.0]); // past matches
        t.add_future_projection(FutureSelfProjection::new(
            array![0.0, 1.0], // future orthogonal
            1000,
            1.0,
            10,
            "future",
        ));
        // Past resonance = 1.0, future resonance = 0.0, balance = 0.5 → combined = 0.5.
        let combined = t.combined_resonance(&array![1.0, 0.0]);
        assert!((combined - 0.5).abs() < 0.01);
    }

    #[test]
    fn evaluate_decision_accepted_when_high_resonance() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, 0.0]);
        t.add_future_projection(FutureSelfProjection::new(
            array![1.0, 0.0],
            1000,
            1.0,
            10,
            "future",
        ));
        let v = t.evaluate_decision(&array![1.0, 0.0]);
        assert!(v.accepted);
        assert!(v.combined_resonance > t.min_resonance);
    }

    #[test]
    fn evaluate_decision_rejected_when_low_resonance() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, 0.0]);
        t.add_future_projection(FutureSelfProjection::new(
            array![1.0, 0.0],
            1000,
            1.0,
            10,
            "future",
        ));
        // Decision orthogonal к both.
        let v = t.evaluate_decision(&array![0.0, 1.0]);
        assert!(!v.accepted);
        assert_eq!(t.total_rejected, 1);
    }

    #[test]
    fn evaluations_counter_bumps() {
        let mut t = RetrocausalTensor::new();
        let _ = t.evaluate_decision(&array![1.0, 0.0]);
        let _ = t.evaluate_decision(&array![0.0, 1.0]);
        assert_eq!(t.total_evaluations, 2);
    }

    #[test]
    fn prune_low_confidence_removes_below_threshold() {
        let mut t = RetrocausalTensor::new();
        t.add_future_projection(FutureSelfProjection::new(
            Array1::from(vec![1.0; 4]),
            1000,
            0.8,
            10,
            "high",
        ));
        t.add_future_projection(FutureSelfProjection::new(
            Array1::from(vec![1.0; 4]),
            1000,
            0.1,
            10,
            "low",
        ));
        let removed = t.prune_low_confidence_futures(0.5);
        assert_eq!(removed, 1);
        assert_eq!(t.future_projections.len(), 1);
        assert_eq!(t.future_projections[0].label, "high");
    }

    #[test]
    fn future_projection_eviction_at_max() {
        let mut t = RetrocausalTensor::new();
        t.max_projections = 3;
        for i in 0..5 {
            t.add_future_projection(FutureSelfProjection::new(
                Array1::from(vec![1.0; 4]),
                1000,
                0.5,
                i as u64,
                format!("p{}", i),
            ));
        }
        assert_eq!(t.future_projections.len(), 3);
        // FIFO — first two evicted; remaining p2, p3, p4.
        assert_eq!(t.future_projections[0].label, "p2");
        assert_eq!(t.future_projections[2].label, "p4");
    }

    #[test]
    fn nan_state_handled_gracefully() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, f32::NAN, 0.0]);
        let v = t.evaluate_decision(&array![1.0, 0.0, 0.0]);
        // Should not panic; combined_resonance finite.
        assert!(v.combined_resonance.is_finite());
    }

    #[test]
    fn rejection_rate_correct() {
        let mut t = RetrocausalTensor::new();
        t.total_evaluations = 10;
        t.total_rejected = 3;
        assert!((t.rejection_rate() - 0.3).abs() < 1e-6);
    }

    #[test]
    fn rejection_rate_zero_with_no_evals() {
        let t = RetrocausalTensor::new();
        assert_eq!(t.rejection_rate(), 0.0);
    }

    #[test]
    fn verdict_manifest_human_readable() {
        let v = RetrocausalVerdict {
            past_resonance: 0.7,
            future_resonance: 0.5,
            combined_resonance: 0.6,
            accepted: true,
            threshold_used: 0.3,
        };
        let m = v.manifest();
        assert!(m.contains("past=0.700"));
        assert!(m.contains("accepted=true"));
    }

    #[test]
    fn balance_lean_past() {
        let mut t = RetrocausalTensor::new();
        t.past_future_balance = 1.0; // 100% past
        t.add_ancestor(array![1.0, 0.0]);
        t.add_future_projection(FutureSelfProjection::new(
            array![0.0, 1.0],
            1000,
            1.0,
            10,
            "future",
        ));
        let combined = t.combined_resonance(&array![1.0, 0.0]);
        // Only past considered → similarity 1.0.
        assert!((combined - 1.0).abs() < 0.01);
    }

    #[test]
    fn balance_lean_future() {
        let mut t = RetrocausalTensor::new();
        t.past_future_balance = 0.0; // 100% future
        t.add_ancestor(array![1.0, 0.0]);
        t.add_future_projection(FutureSelfProjection::new(
            array![0.0, 1.0],
            1000,
            1.0,
            10,
            "future",
        ));
        let combined = t.combined_resonance(&array![0.0, 1.0]);
        // Only future considered, decision matches future → 1.0.
        assert!((combined - 1.0).abs() < 0.01);
    }

    #[test]
    fn serde_roundtrip() {
        let mut t = RetrocausalTensor::new();
        t.add_ancestor(array![1.0, 2.0, 3.0]);
        t.add_future_projection(FutureSelfProjection::new(
            array![0.5, 0.5, 0.5],
            1000,
            0.7,
            10,
            "test",
        ));
        let json = serde_json::to_string(&t).expect("serialize");
        let restored: RetrocausalTensor = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_ancestors(), 1);
        assert_eq!(restored.n_future_projections(), 1);
    }
}
