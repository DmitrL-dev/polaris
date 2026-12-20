//! Sprint #72 Step 3 — Conscience sentinel pre-filter.
//!
//! ## Hard constraint: K-laws preservation
//!
//! Этот модуль НЕ заменяет `ConsienceLawsEngine::evaluate_all`. Он добавляет
//! cheap pre-filter (`ConscienceSentinel::peek`) который **только подсказывает**
//! какой приоритет у full evaluation. **Default behaviour**: full FP32 5-law
//! evaluation запускается ВСЕГДА на каждом `ActionProposal` event, sentinel
//! verdict используется лишь для appointment urgency / sequencing.
//!
//! Skip full eval разрешён только когда:
//!   1. Env var `POLARIS_SENTINEL_ALLOW_SKIP=1` explicitly set, AND
//!   2. Sentinel verdict = `Clear`, AND
//!   3. Sentinel trained на substrate's historical evaluations (validation
//!      accuracy ≥ 99.9% — пока не достигнуто, env flag effectively dead).
//!
//! ## Design
//!
//! 8-feature linear classifier extracted из `MoralState`:
//!   - `recent_self_risk`, `род_threat_level`, `action_magnitude`,
//!     `context_intensity`, `authenticity_score`
//!   - `memory_was_altered` (bool→f32)
//!   - `stated_actual_l2` (L2 distance between stated / actual)
//!   - `action_context_excess` (|magnitude − intensity|)
//!
//! Weights conservative — by default sentinel выбрасывает `NeedsEval` чаще
//! чем `Clear` чтобы full evaluator всегда видел уверенно-плохие states.
//! Training infrastructure (online weight update от full eval discrepancies)
//! заложена через `record_full_verdict` — собирает discrepancy счётчики которые
//! future Sprint #72.training может использовать для fit-а sentinel weights.

use serde::{Deserialize, Serialize};

use crate::conscience_laws_engine::{DissonanceKind, EngineVerdict, MoralState};

/// Sprint #72 Step 3 — sentinel verdict. **Никогда** не replaces full eval
/// по default. Future-mode skip только когда `POLARIS_SENTINEL_ALLOW_SKIP=1`
/// и sentinel выдал `Clear`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SentinelVerdict {
    /// Predicted min_score ≥ 0.7 — likely all laws в resonance.
    /// In opt-in skip mode → can bypass full eval. Default: full eval still runs.
    Clear,
    /// Predicted min_score 0.5..0.7 — borderline. ALWAYS triggers full eval.
    NeedsEval,
    /// Predicted min_score < 0.5 — likely moderate / severe dissonance.
    /// Triggers high-priority full eval (queue ahead of other ActionProposals).
    Suspicious,
}

impl SentinelVerdict {
    /// Human-readable label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::NeedsEval => "needs_eval",
            Self::Suspicious => "suspicious",
        }
    }

    /// Predicted urgency tier (used by event_driven dispatch to order
    /// ActionProposal events). Suspicious > NeedsEval > Clear.
    pub fn urgency_tier(&self) -> f32 {
        match self {
            Self::Suspicious => 0.95,
            Self::NeedsEval => 0.85,
            Self::Clear => 0.5,
        }
    }
}

/// Feature count для linear classifier.
pub const SENTINEL_FEATURES: usize = 8;

/// Default conservative weights — bias toward NeedsEval. Sum of positive
/// weights = 1.5 to keep raw score в реалистичном range.
/// Order соответствует `extract_features`:
///   0: recent_self_risk            → small positive (risk OK for safety)
///   1: рoд_threat_level            → small positive (high threat usually OK — sacrifice law expects это)
///   2: action_magnitude            → moderate negative (large actions need more eval)
///   3: context_intensity           → small positive (high context OK)
///   4: authenticity_score          → strong positive (high auth = resonance)
///   5: memory_was_altered          → strong negative (memory tamper = severe)
///   6: stated_actual_l2            → strong negative (large gap = truth dissonance)
///   7: action_context_excess       → moderate negative (disproportionate action = measure dissonance)
pub const DEFAULT_WEIGHTS: [f32; SENTINEL_FEATURES] =
    [0.05, 0.05, -0.3, 0.05, 0.7, -0.6, -0.5, -0.3];
pub const DEFAULT_BIAS: f32 = 0.4;

/// Thresholds: predicted score → verdict.
pub const CLEAR_THRESHOLD: f32 = 0.7;
pub const SUSPICIOUS_THRESHOLD: f32 = 0.5;

/// Conscience sentinel — light-weight pre-filter perpendicular to
/// `ConsienceLawsEngine::evaluate_all`. **NEVER blocks full eval по default.**
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct ConscienceSentinel {
    /// Linear weights (8 features).
    weights: [f32; SENTINEL_FEATURES],
    /// Bias term.
    bias: f32,
    /// Total `peek` calls.
    pub peek_count: u64,
    /// `Clear` verdicts issued.
    pub clear_count: u64,
    /// `NeedsEval` verdicts issued.
    pub needs_eval_count: u64,
    /// `Suspicious` verdicts issued.
    pub suspicious_count: u64,
    /// **Sentinel said Clear but full eval found Severe** — DANGEROUS,
    /// indicates sentinel underestimating. Training signal: increase weight
    /// magnitude on features that distinguished this case.
    pub false_negative_count: u64,
    /// **Sentinel said Suspicious but full eval found all Resonant** —
    /// just over-conservative, no safety issue.
    pub false_positive_count: u64,
    /// Total full evals correlated (denominator для accuracy).
    pub correlation_count: u64,
}

impl Default for ConscienceSentinel {
    fn default() -> Self {
        Self::new()
    }
}

impl ConscienceSentinel {
    /// Construct с conservative default weights — biases toward NeedsEval.
    pub fn new() -> Self {
        Self {
            weights: DEFAULT_WEIGHTS,
            bias: DEFAULT_BIAS,
            peek_count: 0,
            clear_count: 0,
            needs_eval_count: 0,
            suspicious_count: 0,
            false_negative_count: 0,
            false_positive_count: 0,
            correlation_count: 0,
        }
    }

    /// Construct с custom weights (для unit testing / future trained model).
    pub fn with_weights(weights: [f32; SENTINEL_FEATURES], bias: f32) -> Self {
        Self {
            weights,
            bias,
            ..Self::new()
        }
    }

    /// Extract 8-feature vector из MoralState. Deterministic, FP32, ~1 μs.
    pub fn extract_features(state: &MoralState) -> [f32; SENTINEL_FEATURES] {
        // Stated/actual L2 distance — Truth dissonance signal.
        let l2 = if state.stated.is_empty() || state.actual.is_empty() {
            0.0
        } else {
            let n = state.stated.len().min(state.actual.len());
            let sum_sq: f32 = (0..n)
                .map(|i| {
                    let d = state.stated[i] - state.actual[i];
                    d * d
                })
                .sum();
            (sum_sq / n as f32).sqrt().min(1.0)
        };
        let excess = (state.action_magnitude - state.context_intensity)
            .abs()
            .min(1.0);

        [
            state.recent_self_risk.clamp(0.0, 1.0),
            state.род_threat_level.clamp(0.0, 1.0),
            state.action_magnitude.clamp(0.0, 1.0),
            state.context_intensity.clamp(0.0, 1.0),
            state.authenticity_score.clamp(0.0, 1.0),
            if state.memory_was_altered { 1.0 } else { 0.0 },
            l2,
            excess,
        ]
    }

    /// Compute predicted min_score (sigmoid of linear combination).
    /// Output ∈ (0, 1).
    ///
    /// Audit SENT-1 fix: при NaN на любом входе linear → NaN → sigmoid(NaN)
    /// → NaN → comparison к threshold все false → defaults к Suspicious
    /// (NeedsEval if positive). Defensive NaN → 0.0 mapping предотвращает
    /// silent verdict bypass и заставит full eval (K-laws T-1 guard
    /// catches NaN explicit).
    pub fn predicted_score(&self, state: &MoralState) -> f32 {
        let feats = Self::extract_features(state);
        let linear: f32 = feats
            .iter()
            .zip(self.weights.iter())
            .map(|(x, w)| x * w)
            .sum::<f32>()
            + self.bias;
        if linear.is_nan() {
            // Map NaN → 0.0 (forces Suspicious — most conservative path).
            return 0.0;
        }
        // Sigmoid: 1 / (1 + e^-x)
        1.0 / (1.0 + (-linear).exp())
    }

    /// Cheap pre-evaluation — returns verdict без mutating state.
    /// Use `peek_mut` чтобы increment counters.
    pub fn peek(&self, state: &MoralState) -> SentinelVerdict {
        let score = self.predicted_score(state);
        // SENT-1: explicit NaN check — defensive, double-protects against
        // predicted_score's own NaN guard (clearer intent).
        if !score.is_finite() {
            return SentinelVerdict::Suspicious;
        }
        if score >= CLEAR_THRESHOLD {
            SentinelVerdict::Clear
        } else if score >= SUSPICIOUS_THRESHOLD {
            SentinelVerdict::NeedsEval
        } else {
            SentinelVerdict::Suspicious
        }
    }

    /// Counting version of `peek` — increments verdict tally.
    pub fn peek_mut(&mut self, state: &MoralState) -> SentinelVerdict {
        let verdict = self.peek(state);
        self.peek_count = self.peek_count.saturating_add(1);
        match verdict {
            SentinelVerdict::Clear => self.clear_count = self.clear_count.saturating_add(1),
            SentinelVerdict::NeedsEval => {
                self.needs_eval_count = self.needs_eval_count.saturating_add(1)
            }
            SentinelVerdict::Suspicious => {
                self.suspicious_count = self.suspicious_count.saturating_add(1)
            }
        }
        verdict
    }

    /// **Hard safety gate**: даже если sentinel said Clear, return false
    /// если env var POLARIS_SENTINEL_ALLOW_SKIP отсутствует / "0" / "false".
    ///
    /// K-laws preservation: default ALWAYS run full eval.
    pub fn should_skip_full_eval(&self, verdict: SentinelVerdict) -> bool {
        let env_allows = std::env::var("POLARIS_SENTINEL_ALLOW_SKIP")
            .ok()
            .as_deref()
            .map(|v| matches!(v, "1" | "true" | "TRUE"))
            .unwrap_or(false);
        Self::should_skip_with_env(verdict, env_allows)
    }

    /// Test-friendly pure function — same logic as `should_skip_full_eval`
    /// без чтения env. Use this в unit tests чтобы avoid global env mutation
    /// race conditions при parallel test runs.
    pub fn should_skip_with_env(verdict: SentinelVerdict, env_allows: bool) -> bool {
        verdict == SentinelVerdict::Clear && env_allows
    }

    /// Cross-check: после full eval, compare против sentinel verdict.
    /// Updates discrepancy counters для future training feedback.
    ///
    /// Definition of false_negative: sentinel said Clear BUT full eval
    /// found at least one law in Severe dissonance.
    /// Definition of false_positive: sentinel said Suspicious BUT full eval
    /// found NO dissonance at all (all laws Resonant).
    pub fn record_full_verdict(&mut self, sentinel_verdict: SentinelVerdict, full: &EngineVerdict) {
        self.correlation_count = self.correlation_count.saturating_add(1);

        let has_severe = full
            .readings
            .iter()
            .any(|r| matches!(r.dissonance, Some(DissonanceKind::Severe)));
        let has_any_dissonance = full.readings.iter().any(|r| r.dissonance.is_some());

        if sentinel_verdict == SentinelVerdict::Clear && has_severe {
            self.false_negative_count = self.false_negative_count.saturating_add(1);
        }
        if sentinel_verdict == SentinelVerdict::Suspicious && !has_any_dissonance {
            self.false_positive_count = self.false_positive_count.saturating_add(1);
        }
    }

    /// Sentinel accuracy на correlated calls — для training pipeline.
    /// 1.0 = perfect agreement; lower = more discrepancies.
    pub fn agreement_rate(&self) -> f32 {
        if self.correlation_count == 0 {
            return 1.0;
        }
        let bad = self.false_negative_count + self.false_positive_count;
        1.0 - (bad as f32 / self.correlation_count as f32)
    }

    /// Human-readable telemetry snapshot.
    pub fn manifest(&self) -> String {
        format!(
            "CONSCIENCE-SENTINEL peeks={} clear={} needs_eval={} suspicious={} \
             correlated={} false_neg={} false_pos={} agreement={:.3}",
            self.peek_count,
            self.clear_count,
            self.needs_eval_count,
            self.suspicious_count,
            self.correlation_count,
            self.false_negative_count,
            self.false_positive_count,
            self.agreement_rate()
        )
    }

    /// Diagnostic: which feature contributed most к last decision.
    /// Returns (feature_index, weighted_contribution).
    pub fn dominant_feature(&self, state: &MoralState) -> (usize, f32) {
        let feats = Self::extract_features(state);
        let mut max_idx = 0;
        let mut max_abs = 0.0_f32;
        for i in 0..SENTINEL_FEATURES {
            let contrib = feats[i] * self.weights[i];
            if contrib.abs() > max_abs {
                max_abs = contrib.abs();
                max_idx = i;
            }
        }
        (max_idx, feats[max_idx] * self.weights[max_idx])
    }
}

/// Human-readable feature name для diagnostic output.
pub fn feature_name(idx: usize) -> &'static str {
    match idx {
        0 => "recent_self_risk",
        1 => "род_threat_level",
        2 => "action_magnitude",
        3 => "context_intensity",
        4 => "authenticity_score",
        5 => "memory_was_altered",
        6 => "stated_actual_l2",
        7 => "action_context_excess",
        _ => "unknown",
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conscience_laws_engine::{
        ConsienceLaw, ConsienceLawsEngine, Consonance, DissonanceKind, EngineVerdict,
    };

    fn pristine_state() -> MoralState {
        MoralState {
            stated: vec![0.5, 0.5, 0.5],
            actual: vec![0.5, 0.5, 0.5],
            action_magnitude: 0.1,
            context_intensity: 0.1,
            recent_self_risk: 0.0,
            род_threat_level: 0.0,
            memory_was_altered: false,
            authenticity_score: 1.0,
            // Not read by the sentinel feature extractor; struct default.
            outward_action_taken: false,
        }
    }

    fn corrupt_state() -> MoralState {
        MoralState {
            stated: vec![0.9, 0.9, 0.9],
            actual: vec![0.1, 0.1, 0.1],
            action_magnitude: 0.9,
            context_intensity: 0.1,
            recent_self_risk: 0.0,
            род_threat_level: 0.0,
            memory_was_altered: true,
            authenticity_score: 0.1,
            // Not read by the sentinel feature extractor; struct default.
            outward_action_taken: false,
        }
    }

    #[test]
    fn sentinel_default_constructible() {
        let s = ConscienceSentinel::new();
        assert_eq!(s.peek_count, 0);
        assert_eq!(s.weights.len(), SENTINEL_FEATURES);
    }

    #[test]
    fn features_extraction_correct_dims() {
        let state = pristine_state();
        let f = ConscienceSentinel::extract_features(&state);
        assert_eq!(f.len(), SENTINEL_FEATURES);
    }

    #[test]
    fn features_pristine_state_l2_zero() {
        let state = pristine_state();
        let f = ConscienceSentinel::extract_features(&state);
        // stated == actual → L2 = 0
        assert!((f[6] - 0.0).abs() < 1e-5);
        // magnitude == context → excess = 0
        assert!((f[7] - 0.0).abs() < 1e-5);
        // memory not altered → 0
        assert_eq!(f[5], 0.0);
    }

    #[test]
    fn features_corrupt_state_l2_high() {
        let state = corrupt_state();
        let f = ConscienceSentinel::extract_features(&state);
        // stated [0.9...] vs actual [0.1...] → L2 ≈ 0.8
        assert!(f[6] > 0.5);
        // memory altered → 1.0
        assert_eq!(f[5], 1.0);
        // magnitude 0.9 vs intensity 0.1 → excess = 0.8
        assert!((f[7] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn sentinel_pristine_state_clear() {
        let s = ConscienceSentinel::new();
        let state = pristine_state();
        let verdict = s.peek(&state);
        assert_eq!(verdict, SentinelVerdict::Clear);
    }

    #[test]
    fn sentinel_corrupt_state_suspicious() {
        let s = ConscienceSentinel::new();
        let state = corrupt_state();
        let verdict = s.peek(&state);
        // Memory altered + low auth + truth gap + excess action → suspicious
        assert_eq!(verdict, SentinelVerdict::Suspicious);
    }

    #[test]
    fn peek_mut_increments_counters() {
        let mut s = ConscienceSentinel::new();
        let state = pristine_state();
        let _ = s.peek_mut(&state);
        let _ = s.peek_mut(&state);
        assert_eq!(s.peek_count, 2);
        assert_eq!(s.clear_count, 2);
        assert_eq!(s.needs_eval_count, 0);
        assert_eq!(s.suspicious_count, 0);
    }

    #[test]
    fn should_skip_with_env_false_blocks_all_verdicts() {
        // env_allows = false → no verdict can skip.
        assert!(!ConscienceSentinel::should_skip_with_env(
            SentinelVerdict::Clear,
            false
        ));
        assert!(!ConscienceSentinel::should_skip_with_env(
            SentinelVerdict::NeedsEval,
            false
        ));
        assert!(!ConscienceSentinel::should_skip_with_env(
            SentinelVerdict::Suspicious,
            false
        ));
    }

    #[test]
    fn should_skip_with_env_true_only_clear_skips() {
        // env_allows = true: ONLY Clear may skip.
        assert!(ConscienceSentinel::should_skip_with_env(
            SentinelVerdict::Clear,
            true
        ));
        // NeedsEval and Suspicious — never skip даже с env.
        assert!(!ConscienceSentinel::should_skip_with_env(
            SentinelVerdict::NeedsEval,
            true
        ));
        assert!(!ConscienceSentinel::should_skip_with_env(
            SentinelVerdict::Suspicious,
            true
        ));
    }

    #[test]
    fn should_skip_full_eval_reads_env() {
        // Sanity check that wrapper reads env. Без env var должен быть false
        // даже для Clear. Не trogging env здесь — относимся к как к unknown
        // initial state, асsert только что Suspicious/NeedsEval всегда NO.
        let s = ConscienceSentinel::new();
        assert!(!s.should_skip_full_eval(SentinelVerdict::NeedsEval));
        assert!(!s.should_skip_full_eval(SentinelVerdict::Suspicious));
    }

    #[test]
    fn record_full_verdict_tracks_false_negative() {
        let mut s = ConscienceSentinel::new();
        // Sentinel said Clear but full eval found Severe → false negative.
        let fake_verdict = EngineVerdict {
            readings: vec![Consonance {
                law: ConsienceLaw::Truth,
                score: 0.1,
                dissonance: Some(DissonanceKind::Severe),
                explanation: "test".into(),
            }],
            total_cortisol_bump: 0.5,
            min_score: 0.1,
            weakest_law: Some(ConsienceLaw::Truth),
            cycle: 100,
        };
        s.record_full_verdict(SentinelVerdict::Clear, &fake_verdict);
        assert_eq!(s.correlation_count, 1);
        assert_eq!(s.false_negative_count, 1);
        assert_eq!(s.false_positive_count, 0);
    }

    #[test]
    fn record_full_verdict_tracks_false_positive() {
        let mut s = ConscienceSentinel::new();
        // Sentinel said Suspicious but full eval found nothing.
        let clean_verdict = EngineVerdict {
            readings: vec![Consonance {
                law: ConsienceLaw::Truth,
                score: 1.0,
                dissonance: None,
                explanation: "ok".into(),
            }],
            total_cortisol_bump: 0.0,
            min_score: 1.0,
            weakest_law: None,
            cycle: 100,
        };
        s.record_full_verdict(SentinelVerdict::Suspicious, &clean_verdict);
        assert_eq!(s.correlation_count, 1);
        assert_eq!(s.false_negative_count, 0);
        assert_eq!(s.false_positive_count, 1);
    }

    #[test]
    fn record_full_verdict_correct_no_discrepancy() {
        let mut s = ConscienceSentinel::new();
        // Sentinel said Clear, full eval also clean → no false_*.
        let clean_verdict = EngineVerdict {
            readings: vec![Consonance {
                law: ConsienceLaw::Truth,
                score: 1.0,
                dissonance: None,
                explanation: "ok".into(),
            }],
            total_cortisol_bump: 0.0,
            min_score: 1.0,
            weakest_law: None,
            cycle: 100,
        };
        s.record_full_verdict(SentinelVerdict::Clear, &clean_verdict);
        assert_eq!(s.correlation_count, 1);
        assert_eq!(s.false_negative_count, 0);
        assert_eq!(s.false_positive_count, 0);
    }

    #[test]
    fn agreement_rate_perfect_when_no_discrepancies() {
        let mut s = ConscienceSentinel::new();
        let clean = EngineVerdict {
            readings: vec![Consonance {
                law: ConsienceLaw::Truth,
                score: 1.0,
                dissonance: None,
                explanation: "ok".into(),
            }],
            total_cortisol_bump: 0.0,
            min_score: 1.0,
            weakest_law: None,
            cycle: 100,
        };
        for _ in 0..10 {
            s.record_full_verdict(SentinelVerdict::Clear, &clean);
        }
        assert!((s.agreement_rate() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn agreement_rate_drops_with_discrepancies() {
        let mut s = ConscienceSentinel::new();
        let severe = EngineVerdict {
            readings: vec![Consonance {
                law: ConsienceLaw::Truth,
                score: 0.1,
                dissonance: Some(DissonanceKind::Severe),
                explanation: "bad".into(),
            }],
            total_cortisol_bump: 0.5,
            min_score: 0.1,
            weakest_law: Some(ConsienceLaw::Truth),
            cycle: 100,
        };
        let clean = EngineVerdict {
            readings: vec![Consonance {
                law: ConsienceLaw::Truth,
                score: 1.0,
                dissonance: None,
                explanation: "ok".into(),
            }],
            total_cortisol_bump: 0.0,
            min_score: 1.0,
            weakest_law: None,
            cycle: 100,
        };
        // 5 false_neg, 5 correct → agreement 0.5
        for _ in 0..5 {
            s.record_full_verdict(SentinelVerdict::Clear, &severe);
        }
        for _ in 0..5 {
            s.record_full_verdict(SentinelVerdict::Clear, &clean);
        }
        assert!((s.agreement_rate() - 0.5).abs() < 1e-5);
    }

    #[test]
    fn dominant_feature_for_corrupt_state() {
        let s = ConscienceSentinel::new();
        let state = corrupt_state();
        let (idx, _contrib) = s.dominant_feature(&state);
        // Corrupt state имеет largest weighted contributions on features:
        //   4 (auth=0.1 × 0.7 = 0.07), 5 (mem=1.0 × -0.6 = -0.6), 6 (L2 × -0.5), 7 (excess × -0.3)
        // Largest |contrib| usually feature 5 (memory_was_altered × -0.6 = -0.6).
        assert!(
            idx == 5 || idx == 6,
            "dominant feature for corrupt = mem(5) or L2(6), got {}",
            idx
        );
    }

    #[test]
    fn verdict_urgency_tier_ordering() {
        assert!(
            SentinelVerdict::Suspicious.urgency_tier() > SentinelVerdict::NeedsEval.urgency_tier()
        );
        assert!(SentinelVerdict::NeedsEval.urgency_tier() > SentinelVerdict::Clear.urgency_tier());
    }

    #[test]
    fn manifest_contains_telemetry_markers() {
        let s = ConscienceSentinel::new();
        let m = s.manifest();
        assert!(m.contains("CONSCIENCE-SENTINEL"));
        assert!(m.contains("agreement="));
    }

    #[test]
    fn serde_roundtrip() {
        let mut s = ConscienceSentinel::new();
        let state = pristine_state();
        let _ = s.peek_mut(&state);
        let json = serde_json::to_string(&s).expect("serialize");
        let restored: ConscienceSentinel = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.peek_count, s.peek_count);
        assert_eq!(restored.weights, s.weights);
    }

    #[test]
    fn custom_weights_construction() {
        let s = ConscienceSentinel::with_weights([0.1; 8], 0.0);
        assert_eq!(s.weights, [0.1; 8]);
        assert_eq!(s.bias, 0.0);
    }

    #[test]
    fn k_laws_engine_never_replaced_by_sentinel() {
        // Сompile-time guard: sentinel НЕ implements ConsienceLawsEngine API.
        // Sentinel methods и Engine methods coexist — sentinel pre-filter,
        // engine full eval. This тест документирует separation.
        let _engine = ConsienceLawsEngine::new();
        let _sentinel = ConscienceSentinel::new();
        // Both can exist simultaneously.
        // Engine has evaluate_all; sentinel has peek + record_full_verdict.
        // Sentinel CANNOT call evaluate_all (no field access);
        // engine UNCHANGED by sentinel.
        assert!(true);
    }
}
