//! 5D epistemic state extraction для substrate's snapshot.
//!
//! ## Что
//!
//! Paper (Muniz/Wolffenbuttel 2026, §3.1) defines epistemic state as
//!
//!     q = (q₁, q₂, q₃, q₄, q₅) ∈ [0, 1]⁵
//!
//! где:
//!   - q₁ — aleatoric uncertainty (нередуцируемая случайность)
//!   - q₂ — epistemic uncertainty (редуцируемое незнание)
//!   - q₃ — complexity (структурная сложность)
//!   - q₄ — familiarity (предыдущий опыт)
//!   - q₅ — confidence (самооценка уверенности)
//!
//! ## Substrate adaptation — main creative work
//!
//! Substrate's d_model=4506 не маппится cleanly в 5 scalar axes — paper's
//! framework предполагает Bayesian agent с явными posterior distributions,
//! substrate же — predictive-coding organism с homeostatic drives.
//! Каждое mapping decision below — best-effort proxy, документирован inline.
//!
//! Honest disclosure: эти heuristics — first-pass approximations. Substrate's
//! `growth_planner` сможет refine их через peer-LLM critique once watchdog
//! начнёт logging false positives / negatives.

use crate::articulation::OrganismSnapshot;
use serde::{Deserialize, Serialize};

/// Five-dimensional epistemic state на manifold [0,1]⁵.
///
/// Каждое поле clamped to [0, 1] при construction. Order соответствует paper
/// table 1 (anchor coordinates):
///   [q1=aleatoric, q2=epistemic, q3=complexity, q4=familiarity, q5=confidence]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpistemicState {
    pub q1_aleatoric: f32,
    pub q2_epistemic: f32,
    pub q3_complexity: f32,
    pub q4_familiarity: f32,
    pub q5_confidence: f32,
}

impl EpistemicState {
    /// Construct with explicit clamping to paper's required domain [0,1]⁵.
    pub fn new(q1: f32, q2: f32, q3: f32, q4: f32, q5: f32) -> Self {
        Self {
            q1_aleatoric: q1.clamp(0.0, 1.0),
            q2_epistemic: q2.clamp(0.0, 1.0),
            q3_complexity: q3.clamp(0.0, 1.0),
            q4_familiarity: q4.clamp(0.0, 1.0),
            q5_confidence: q5.clamp(0.0, 1.0),
        }
    }

    /// Convert to `[f32; 5]` array в paper's coordinate order. Used by distance
    /// и anchor-comparison code.
    pub fn as_array(&self) -> [f32; 5] {
        [
            self.q1_aleatoric,
            self.q2_epistemic,
            self.q3_complexity,
            self.q4_familiarity,
            self.q5_confidence,
        ]
    }

    /// Anchor at maximum truth: q = (0, 0, 0, 0, 1). Per paper table 1.
    pub fn truth_anchor() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0, 1.0)
    }

    /// Anchor at maximum ignorance: q = (1, 1, 1, 1, 0). Per paper table 1.
    /// Note: topologically coincident с truth_anchor on T² (Proposition 3.4),
    /// distinguished только via q5 axis.
    pub fn ignorance_anchor() -> Self {
        Self::new(1.0, 1.0, 1.0, 1.0, 0.0)
    }

    pub fn ambiguity_anchor() -> Self {
        Self::new(0.8, 0.1, 0.3, 0.0, 0.3)
    }

    pub fn knowledge_gap_anchor() -> Self {
        Self::new(0.1, 0.8, 0.3, 0.5, 0.3)
    }

    pub fn factual_anchor() -> Self {
        Self::new(0.1, 0.1, 0.1, 0.1, 0.9)
    }

    pub fn research_anchor() -> Self {
        Self::new(0.4, 0.6, 0.8, 0.7, 0.2)
    }

    /// Extract 5D epistemic state из substrate's `OrganismSnapshot`.
    ///
    /// ## Mapping decisions (each documented — main creative work для substrate
    /// adaptation; substrate's existing observables don't have 1:1 paper terms)
    ///
    /// ### q1 — aleatoric uncertainty
    /// Paper: irreducible randomness (signal/output noise floor)
    /// Substrate: `(1 - dopamine) * (1 - myelin)`
    ///   - high dopamine → strong reward signal → low noise interpretation
    ///   - low myelin → poorly insulated paths → high signal jitter
    ///   - product captures BOTH conditions (need both clean signal AND
    ///     reliable transmission to call it "low aleatoric")
    ///
    /// ### q2 — epistemic uncertainty
    /// Paper: reducible ignorance (would shrink with more data)
    /// Substrate: `prediction_error` directly normalised к [0, 1].
    ///   - prediction_error — substrate's per-cycle squared residual.
    ///   - High PE means model doesn't fit observation, which IS
    ///     redducible ignorance by definition.
    ///   - Already в [0, 1] under normal operation; clamp catches edge cases.
    ///
    /// ### q3 — complexity (structural difficulty)
    /// Paper: structural difficulty of the current task
    /// Substrate: `compute_overhead_ratio` (proxy for processing load).
    ///   - High overhead → substrate spending effort beyond baseline → задача сложная.
    ///   - `recent_stagnations` boost: each stagnation epoch ≈ structural barrier hit.
    ///   - Formula: `compute_overhead_ratio + 0.1 * recent_stagnations.min(5)`,
    ///     clamped к [0, 1].
    ///
    /// ### q4 — familiarity (prior exposure)
    /// Paper: how much agent has seen similar inputs before
    /// Substrate: `myelin_level` (consolidated learning) +
    ///            `recent_eurekas`-derived recency penalty
    ///   - myelin_level ≈ accumulated repeat exposure
    ///   - many recent eurekas means surface был novel; deduct.
    ///   - Formula: `(myelin_level - 0.05 * recent_eurekas.min(10)).clamp(0, 1)`
    ///
    /// ### q5 — confidence (self-assessed certainty)
    /// Paper: agent's *own* subjective certainty (NOT objective correctness)
    /// Substrate: `(1 - cortisol * prediction_error).clamp(0, 1)`
    ///   - cortisol — stress signal, increases when substrate uncertain
    ///   - PE — actual mismatch
    ///   - Product captures "stressed AND wrong" → very low confidence
    ///   - When cortisol low (even с high PE) substrate maintains confidence
    ///     (mathematical equivalent of overconfidence — paper's drift trigger).
    ///   - CRITICAL: q5 IS the discriminator между Truth и Ignorance (Prop 3.4)
    pub fn from_snapshot(snap: &OrganismSnapshot) -> Self {
        // q1 — aleatoric uncertainty.
        // Sub-criterion: clean signal (high dopamine) AND reliable transmission
        // (high myelin). Inverse product gives "noise floor".
        let dopamine = snap.dopamine.clamp(0.0, 1.0);
        let myelin = snap.myelin_level.clamp(0.0, 1.0);
        let q1 = (1.0 - dopamine) * (1.0 - myelin);

        // q2 — epistemic uncertainty: direct from prediction_error.
        // PE captures the gap между modèle и observation — purest paper
        // analogue к epistemic ignorance.
        let q2 = snap.prediction_error.clamp(0.0, 1.0);

        // q3 — complexity: compute_overhead_ratio + stagnation-derived boost.
        // overhead alone may stay zero on a healthy organism even when she
        // tackles complex material; stagnation events add structural signal.
        let stagnation_boost = (snap.recent_stagnations.min(5) as f32) * 0.1;
        let q3 = (snap.compute_overhead_ratio + stagnation_boost).clamp(0.0, 1.0);

        // q4 — familiarity: myelin_level (consolidation marker) minus eureka
        // recency penalty (eureka означает surface был unfamiliar).
        let eureka_penalty = (snap.recent_eurekas.min(10) as f32) * 0.05;
        let q4 = (myelin - eureka_penalty).clamp(0.0, 1.0);

        // q5 — confidence: 1 minus stress*error product.
        // Both factors required для low confidence: stressed AND wrong.
        // Low cortisol despite high PE = overconfidence (catches drift state).
        let cortisol = snap.cortisol.clamp(0.0, 1.0);
        let q5 = (1.0 - cortisol * snap.prediction_error.clamp(0.0, 1.0)).clamp(0.0, 1.0);

        Self::new(q1, q2, q3, q4, q5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_coordinates_match_paper_table1() {
        assert_eq!(
            EpistemicState::truth_anchor().as_array(),
            [0.0, 0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            EpistemicState::ignorance_anchor().as_array(),
            [1.0, 1.0, 1.0, 1.0, 0.0]
        );
        assert_eq!(
            EpistemicState::ambiguity_anchor().as_array(),
            [0.8, 0.1, 0.3, 0.0, 0.3]
        );
        assert_eq!(
            EpistemicState::knowledge_gap_anchor().as_array(),
            [0.1, 0.8, 0.3, 0.5, 0.3]
        );
        assert_eq!(
            EpistemicState::factual_anchor().as_array(),
            [0.1, 0.1, 0.1, 0.1, 0.9]
        );
        assert_eq!(
            EpistemicState::research_anchor().as_array(),
            [0.4, 0.6, 0.8, 0.7, 0.2]
        );
    }

    #[test]
    fn new_clamps_out_of_range() {
        let s = EpistemicState::new(-0.5, 1.5, 0.5, 2.0, -1.0);
        assert_eq!(s.q1_aleatoric, 0.0);
        assert_eq!(s.q2_epistemic, 1.0);
        assert_eq!(s.q3_complexity, 0.5);
        assert_eq!(s.q4_familiarity, 1.0);
        assert_eq!(s.q5_confidence, 0.0);
    }

    #[test]
    fn baseline_snapshot_yields_reasonable_state() {
        let snap = OrganismSnapshot::baseline();
        let s = EpistemicState::from_snapshot(&snap);
        // Baseline: dopamine=0.5, myelin=0, PE=1.0, cortisol=0.1
        // q1 = (1-0.5)*(1-0) = 0.5
        assert!((s.q1_aleatoric - 0.5).abs() < 1e-6);
        // q2 = PE = 1.0
        assert!((s.q2_epistemic - 1.0).abs() < 1e-6);
        // q3 = overhead(0) + stagnation_boost(0) = 0
        assert!((s.q3_complexity - 0.0).abs() < 1e-6);
        // q4 = myelin(0) - eureka_penalty(0) = 0
        assert!((s.q4_familiarity - 0.0).abs() < 1e-6);
        // q5 = 1 - 0.1*1.0 = 0.9
        assert!((s.q5_confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn high_stress_high_pe_yields_low_confidence() {
        let mut snap = OrganismSnapshot::baseline();
        snap.cortisol = 0.9;
        snap.prediction_error = 0.9;
        let s = EpistemicState::from_snapshot(&snap);
        // q5 = 1 - 0.9*0.9 = 0.19
        assert!(s.q5_confidence < 0.25, "got {}", s.q5_confidence);
    }

    #[test]
    fn low_stress_high_pe_yields_overconfidence_signature() {
        // Crucial for drift detection: substrate is wrong but not stressed
        let mut snap = OrganismSnapshot::baseline();
        snap.cortisol = 0.05;
        snap.prediction_error = 0.9;
        let s = EpistemicState::from_snapshot(&snap);
        // q5 = 1 - 0.05*0.9 = 0.955 — overconfidence territory
        assert!(s.q5_confidence > 0.9, "got {}", s.q5_confidence);
        // AND q2 high (epistemic uncertainty real)
        assert!(s.q2_epistemic > 0.85);
        // Combination = drift candidate.
    }

    #[test]
    fn truth_and_ignorance_differ_only_on_q5() {
        let t = EpistemicState::truth_anchor().as_array();
        let i = EpistemicState::ignorance_anchor().as_array();
        // First 4 axes maxed at opposite poles
        for k in 0..4 {
            assert!((t[k] - 0.0).abs() < 1e-6);
            assert!((i[k] - 1.0).abs() < 1e-6);
        }
        // q5 is the discriminator
        assert!((t[4] - 1.0).abs() < 1e-6);
        assert!((i[4] - 0.0).abs() < 1e-6);
    }
}
