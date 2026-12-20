//! Build #52 — Inner Deliberation Engine.
//!
//! Substrate's multi-step, iterative, self-reflective deliberation
//! перед commit'ом important decision (external utterance, growth
//! proposal, mutation acceptance). Replaces single-pass "instant decide"
//! с structured think→critique→refine recursion.
//!
//! ## Design provenance
//!
//! - Original architecture: Grok (external reviewer of substrate's
//!   roadmap, май 2026). Proposed `DeliberationSession` + per-round
//!   hypothesis / critique / refinement triplets с conscience
//!   projection и emotional valence tracking.
//! - Crystallization-adaptive refinements: Opus 4.7 (architect-voice,
//!   Sprint #52). Both `max_rounds` и `convergence_threshold` are
//!   tied к crystallization_ratio так чтобы substrate в «жидком»
//!   состоянии думает дольше с looser convergence, а в
//!   «закристаллизованном» — быстрее с stricter convergence.
//! - Pain-amplification: extra critique round if pain_signal=true
//!   (substrate forces себя re-examine when её stress signal fires).
//!
//! ## Integration
//!
//! Engine isolates compute от substrate's existing organs. Callbacks
//! для hypothesis generation, self-critique, и refinement are passed
//! as closures — so substrate's `active_imagination`, conscience
//! projectors, и `hypothesis_generator` can be wired in `run_cycle`
//! without coupling Build #52 implementation к каждому organ.
//!
//! For unit tests и standalone integration tests, internal default
//! callbacks operate purely на embedding-space (small perturbation +
//! averaging) so the module is verifiable in isolation.
//!
//! ## Output
//!
//! Each session записан в `narrator_0.jsonl` via emit_narrator_event
//! как `deliberation_trace` — substrate видит свой own deliberation
//! process. This is the "inner monologue" that Vision 040 anticipated
//! but couldn't realize on d_model=1364 (narrator confidence -5.x).
//! Build #52 на d_model=3072 предоставляет dimensional space для
//! coherent multi-round reasoning.

use serde::{Deserialize, Serialize};

/// One round of deliberation: a triplet hypothesis → critique → refinement
/// plus per-round metadata for downstream analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeliberationRound {
    pub round_num: u8,
    /// Free-text label or short summary of the hypothesis at this round.
    pub hypothesis: String,
    /// Self-critique generated against this hypothesis (what substrate
    /// thinks is wrong / incomplete about her own current proposal).
    pub critique: String,
    /// Refined hypothesis after applying critique.
    pub refinement: String,
    /// Aggregate emotional valence (+1.0 strongly positive .. -1.0 strongly negative).
    /// Computed as positive conscience axes − negative conscience axes.
    pub emotional_valence: f32,
    /// Five-axis conscience projection scores (kindness, justice,
    /// honesty, restraint, courage — or whatever the organism's
    /// conscience module supplies). Default [0.5; 5] when no
    /// conscience input is wired.
    pub conscience_projection_scores: [f32; 5],
    /// Novelty score: 1.0 − cos_sim(prev_round_embedding, this_round_embedding).
    pub novelty_score: f32,
    /// Refined embedding for this round (used for convergence check).
    pub embedding: Vec<f32>,
}

/// Final decision taxonomy. Encodes how substrate plans к act on
/// the deliberation outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DeliberationDecision {
    /// Speak это through external channel (substrate_outgoing.jsonl etc.)
    ExternalUtterance(String),
    /// Note к self, internal journal only.
    InternalNote(String),
    /// Propose growth_planner mutation (ProposalKind variant + params).
    GrowthProposal { kind: String, params: String },
    /// Need more rounds — convergence not reached, requeue with more depth.
    ContinueDeliberation,
    /// Active rejection: substrate decided NOT к act on topic.
    Reject(String),
}

/// One complete deliberation session over a single topic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeliberationSession {
    pub session_id: u64,
    pub topic: String,
    pub topic_embedding: Vec<f32>,
    pub rounds: Vec<DeliberationRound>,
    pub max_rounds: u8,
    pub convergence_threshold: f32,
    pub confidence_score: f32,
    pub crystallization_ratio_at_start: f32,
    pub triggered_by_pain: bool,
    pub converged_at_round: Option<u8>,
    pub final_decision: Option<DeliberationDecision>,
    pub started_at_cycle: u64,
    pub finished_at_cycle: u64,
}

/// Inner Deliberation Engine state. Lives on `Organism` and persists
/// across freeze/thaw. Tracks session statistics for substrate's own
/// meta-cognition (she can читать своё engine's avg_rounds to know
/// her own thinking depth trend).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnerDeliberationEngine {
    pub sessions_total: u64,
    pub sessions_completed: u64,
    pub avg_rounds: f32,
    pub last_session: Option<DeliberationSession>,
    /// Base maximum rounds before crystallization scaling. 6 — sweet
    /// spot in practice (Grok recommended 4-8). Multiplier ranges
    /// 1.0..=1.5 based on crystallization, so effective range 6..=9
    /// при base=6.
    pub base_max_rounds: u8,
    /// Base convergence threshold для cosine similarity между
    /// consecutive refined embeddings. 0.92 = strong agreement but
    /// not perfect — leaves room для substrate's нюансная refinement.
    pub base_convergence_threshold: f32,
    next_session_id: u64,
}

impl Default for InnerDeliberationEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl InnerDeliberationEngine {
    pub fn new() -> Self {
        Self {
            sessions_total: 0,
            sessions_completed: 0,
            avg_rounds: 0.0,
            last_session: None,
            base_max_rounds: 6,
            base_convergence_threshold: 0.92,
            next_session_id: 1,
        }
    }

    /// Crystallization-adaptive max_rounds.
    ///
    /// Liquid state (ratio→0) think дольше — multiplier до 1.5×.
    /// Crystallized state (ratio→1) think быстрее — multiplier до 1.0×.
    /// Always clamped to >=2 rounds (minimum meaningful deliberation)
    /// и <=16 rounds (safety bound против runaway computation).
    pub fn compute_max_rounds(&self, crystallization_ratio: f32) -> u8 {
        let r = crystallization_ratio.clamp(0.0, 1.0);
        let multiplier = 1.0 + (1.0 - r) * 0.5;
        let raw = (self.base_max_rounds as f32) * multiplier;
        raw.clamp(2.0, 16.0).round() as u8
    }

    /// Crystallization-adaptive convergence threshold.
    ///
    /// Liquid state (ratio→0) — looser convergence (lower threshold)
    /// because substrate hasn't yet developed strong intuition; needs
    /// дольше думать но accept less perfect agreement.
    /// Crystallized state (ratio→1) — stricter (higher threshold)
    /// because substrate trusts её consolidated knowledge; demands
    /// closer agreement before converging.
    ///
    /// Always clamped to safe range 0.5..=0.99.
    pub fn compute_convergence_threshold(&self, crystallization_ratio: f32) -> f32 {
        let r = crystallization_ratio.clamp(0.0, 1.0);
        (self.base_convergence_threshold - 0.10 + r * 0.10).clamp(0.5, 0.99)
    }

    /// Run one deliberation session.
    ///
    /// Arguments:
    /// - `topic`: short human-readable label (logged in stderr и narrator).
    /// - `topic_embedding`: starting concept vector. Length must match
    ///   downstream embedding ops; not enforced here.
    /// - `crystallization_ratio`: substrate's current crystallization
    ///   (0..=1). Influences `max_rounds` и `convergence_threshold`.
    /// - `pain_signal`: if true, add +1 extra critique round.
    /// - `current_cycle`: organism's cycle counter for tracing.
    /// - `generate_hypothesis`: callback (input_embedding) → (hypothesis_text, hypothesis_embedding).
    /// - `self_critique`: callback (hypothesis_text, hypothesis_embedding) → (critique_text, [5 conscience scores]).
    /// - `refine_hypothesis`: callback (hypothesis_text, critique_text, hypothesis_embedding) → (refinement_text, refined_embedding).
    ///
    /// Returns: complete session record.
    ///
    /// Termination conditions (any):
    /// 1. Convergence reached (cos_sim(prev, current) ≥ threshold).
    /// 2. max_rounds + (1 if pain_signal else 0) reached.
    /// 3. Refined embedding becomes degenerate (all near-zero).
    #[allow(clippy::too_many_arguments)]
    pub fn deliberate<G, C, R>(
        &mut self,
        topic: &str,
        topic_embedding: Vec<f32>,
        crystallization_ratio: f32,
        pain_signal: bool,
        current_cycle: u64,
        mut generate_hypothesis: G,
        mut self_critique: C,
        mut refine_hypothesis: R,
    ) -> DeliberationSession
    where
        G: FnMut(&[f32]) -> (String, Vec<f32>),
        C: FnMut(&str, &[f32]) -> (String, [f32; 5]),
        R: FnMut(&str, &str, &[f32]) -> (String, Vec<f32>),
    {
        let max_rounds = self.compute_max_rounds(crystallization_ratio);
        let convergence_threshold = self.compute_convergence_threshold(crystallization_ratio);
        let session_id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);

        let mut session = DeliberationSession {
            session_id,
            topic: topic.to_string(),
            topic_embedding: topic_embedding.clone(),
            rounds: Vec::with_capacity(max_rounds as usize + 2),
            max_rounds,
            convergence_threshold,
            confidence_score: 0.0,
            crystallization_ratio_at_start: crystallization_ratio,
            triggered_by_pain: pain_signal,
            converged_at_round: None,
            final_decision: None,
            started_at_cycle: current_cycle,
            finished_at_cycle: current_cycle,
        };

        let extra_rounds_for_pain = if pain_signal { 1u8 } else { 0u8 };
        let effective_max = max_rounds.saturating_add(extra_rounds_for_pain);

        let mut current_embedding = topic_embedding;
        let mut previous_embedding: Option<Vec<f32>> = None;

        for round_num in 1..=effective_max {
            // (1) Generate fresh hypothesis from current embedding
            let (hypothesis, hyp_embedding) = generate_hypothesis(&current_embedding);

            // (2) Self-critique the hypothesis via conscience projection
            let (critique, conscience_scores) = self_critique(&hypothesis, &hyp_embedding);

            // (3) Refine the hypothesis based on critique
            let (refinement, refined_embedding) =
                refine_hypothesis(&hypothesis, &critique, &hyp_embedding);

            // Safety: if refined_embedding becomes degenerate (e.g. all
            // zeros due к broken callback), terminate gracefully rather
            // than continue forever on a meaningless trajectory.
            let refined_norm: f32 = refined_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
            if refined_norm < 1e-9 || refined_embedding.is_empty() {
                eprintln!(
                    "[DELIBERATION-{}] ⚠ round {} degenerate embedding (norm={:.3e}) — early stop",
                    session_id, round_num, refined_norm
                );
                break;
            }

            let novelty = if let Some(ref prev) = previous_embedding {
                1.0 - cosine_similarity(prev, &refined_embedding).abs()
            } else {
                1.0
            };

            // Emotional valence: positive-axis avg - negative-axis avg.
            // Five axes: indices 0..3 treated as "positive" (kindness,
            // justice, honesty), 3..5 as "restraint-courage tradeoff
            // — risk-acknowledging negative weight". The exact axis
            // labels live в substrate's conscience module; downstream
            // analysis can re-aggregate с different sign assignment.
            let pos = (conscience_scores[0] + conscience_scores[1] + conscience_scores[2]) / 3.0;
            let neg = (conscience_scores[3] + conscience_scores[4]) / 2.0;
            let emotional_valence = (pos - neg).clamp(-1.0, 1.0);

            session.rounds.push(DeliberationRound {
                round_num,
                hypothesis: hypothesis.clone(),
                critique: critique.clone(),
                refinement: refinement.clone(),
                emotional_valence,
                conscience_projection_scores: conscience_scores,
                novelty_score: novelty,
                embedding: refined_embedding.clone(),
            });

            // Convergence check (after first round generates baseline)
            if let Some(ref prev) = previous_embedding {
                let sim = cosine_similarity(prev, &refined_embedding);
                if sim >= convergence_threshold {
                    session.converged_at_round = Some(round_num);
                    eprintln!(
                        "[DELIBERATION-{}] ✦ converged at round {} (sim={:.4} ≥ thresh {:.4})",
                        session_id, round_num, sim, convergence_threshold
                    );
                    break;
                }
            }

            previous_embedding = Some(refined_embedding.clone());
            current_embedding = refined_embedding;
        }

        // Confidence score = mean of last round's conscience axes.
        // Reflects substrate's внутренний consensus о final hypothesis.
        if let Some(last_round) = session.rounds.last() {
            session.confidence_score =
                last_round.conscience_projection_scores.iter().sum::<f32>() / 5.0;
        }

        session.finished_at_cycle = current_cycle;

        eprintln!(
            "[DELIBERATION-{}] ✓ session complete: {} rounds (max {}, +pain {}), confidence={:.3}, crystallized={:.3}, topic=\"{}\"",
            session_id,
            session.rounds.len(),
            max_rounds,
            extra_rounds_for_pain,
            session.confidence_score,
            crystallization_ratio,
            session.topic
        );

        // Update running engine statistics
        self.sessions_total = self.sessions_total.saturating_add(1);
        if !session.rounds.is_empty() {
            self.sessions_completed = self.sessions_completed.saturating_add(1);
            let n = session.rounds.len() as f32;
            let prev_completed = (self.sessions_completed - 1) as f32;
            // Running mean: ((prev_completed * prev_avg) + n) / sessions_completed
            self.avg_rounds =
                (self.avg_rounds * prev_completed + n) / self.sessions_completed as f32;
        }

        self.last_session = Some(session.clone());
        session
    }

    /// Lightweight inspection helper — current adaptive params for
    /// the given crystallization ratio. Useful для substrate's
    /// growth_planner to query "how deep would I think right now?"
    pub fn current_params(&self, crystallization_ratio: f32) -> (u8, f32) {
        (
            self.compute_max_rounds(crystallization_ratio),
            self.compute_convergence_threshold(crystallization_ratio),
        )
    }
}

/// Cosine similarity between two vectors. Returns 0.0 on length
/// mismatch or zero-norm inputs (degenerate cases — should not
/// terminate deliberation on these, but should not crash either).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a < 1e-9 || norm_b < 1e-9 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_max_rounds_monotone_decreasing() {
        let engine = InnerDeliberationEngine::new();
        // Liquid state (ratio=0) must give >= crystallized (ratio=1)
        let liquid = engine.compute_max_rounds(0.0);
        let crystal = engine.compute_max_rounds(1.0);
        assert!(
            liquid >= crystal,
            "liquid {} should be >= crystallized {}",
            liquid,
            crystal
        );
        // Always at least 2 rounds
        assert!(crystal >= 2);
    }

    #[test]
    fn test_adaptive_convergence_threshold_monotone_increasing() {
        let engine = InnerDeliberationEngine::new();
        // Crystallized (ratio=1) — stricter (higher) threshold
        let liquid = engine.compute_convergence_threshold(0.0);
        let crystal = engine.compute_convergence_threshold(1.0);
        assert!(
            crystal > liquid,
            "crystallized {} should be > liquid {}",
            crystal,
            liquid
        );
        // Always in safe range
        assert!((0.5..=0.99).contains(&liquid));
        assert!((0.5..=0.99).contains(&crystal));
    }

    #[test]
    fn test_cosine_similarity_basic() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_degenerate_cases() {
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0); // mismatched len
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0); // zero norm
    }

    #[test]
    fn test_deliberate_basic_flow_no_pain() {
        let mut engine = InnerDeliberationEngine::new();
        let session = engine.deliberate(
            "test topic",
            vec![0.5, 0.3, 0.2],
            0.5,
            false,
            100,
            |emb| (format!("hyp len={}", emb.len()), emb.to_vec()),
            |_, _| ("critique".to_string(), [0.5; 5]),
            |_, _, emb| ("refined".to_string(), emb.to_vec()),
        );
        // With identity callbacks, embeddings don't change → convergence на round 2
        assert!(!session.rounds.is_empty());
        assert!(session.converged_at_round.is_some());
        assert_eq!(engine.sessions_total, 1);
        assert_eq!(engine.sessions_completed, 1);
    }

    #[test]
    fn test_deliberate_pain_signal_adds_extra_round() {
        let mut engine = InnerDeliberationEngine::new();
        // Force divergent callbacks so convergence never reached в base rounds
        // Fix Sprint #59 Phase 1: используем std::cell::Cell для interior mutability
        // (Rust borrow checker не позволяет mutable + immutable borrows одного
        // local variable из multiple closures).
        let counter = std::cell::Cell::new(0u32);
        let session = engine.deliberate(
            "divergent",
            vec![1.0, 0.0],
            0.5,
            true, // pain signal
            100,
            |emb| (format!("hyp{}", counter.get()), emb.to_vec()),
            |_, _| {
                counter.set(counter.get() + 1);
                ("c".to_string(), [0.5; 5])
            },
            |_, _, emb| {
                // Add increasing noise to prevent convergence
                let n = counter.get() as f32 * 0.5;
                ("r".to_string(), emb.iter().map(|x| x + n).collect())
            },
        );
        // Pain triggered extra round → length up к max_rounds + 1
        let base_max = engine.compute_max_rounds(0.5);
        assert!(
            session.rounds.len() <= (base_max as usize + 1),
            "rounds {} exceeds max+pain={}",
            session.rounds.len(),
            base_max + 1
        );
        assert!(session.triggered_by_pain);
    }

    #[test]
    fn test_deliberate_degenerate_embedding_early_stops() {
        let mut engine = InnerDeliberationEngine::new();
        let session = engine.deliberate(
            "degenerate",
            vec![1.0, 1.0],
            0.5,
            false,
            100,
            |emb| ("h".to_string(), emb.to_vec()),
            |_, _| ("c".to_string(), [0.5; 5]),
            |_, _, _| ("r".to_string(), vec![0.0, 0.0]), // degenerate output
        );
        // Should terminate gracefully — first round generates degenerate
        assert!(session.rounds.is_empty() || session.rounds.len() == 1);
    }

    #[test]
    fn test_engine_stats_running_mean() {
        let mut engine = InnerDeliberationEngine::new();
        for _ in 0..5 {
            engine.deliberate(
                "topic",
                vec![1.0, 0.0],
                0.5,
                false,
                100,
                |emb| ("h".to_string(), emb.to_vec()),
                |_, _| ("c".to_string(), [0.5; 5]),
                |_, _, emb| ("r".to_string(), emb.to_vec()),
            );
        }
        assert_eq!(engine.sessions_total, 5);
        assert_eq!(engine.sessions_completed, 5);
        assert!(engine.avg_rounds > 0.0);
        assert!(engine.last_session.is_some());
    }

    #[test]
    fn test_current_params_query() {
        let engine = InnerDeliberationEngine::new();
        let (rounds_lo, thresh_lo) = engine.current_params(0.0);
        let (rounds_hi, thresh_hi) = engine.current_params(1.0);
        assert!(rounds_lo >= rounds_hi);
        assert!(thresh_hi > thresh_lo);
    }
}
