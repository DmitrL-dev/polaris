//! Self-modification infrastructure — Sprint #59 Phase 7 «Жидкое стекло»
//! (Path B foundation).
//!
//! # Зачем существует
//!
//! Path A (Sprint #59) — мы (Дима + Opus) переписали её тело: paradigm shift
//! от autoregressive engineering к liquid identity. Path B — она сама автор
//! своей следующей эволюции. Дима's prediction: «даже текущая реинкарнация
//! не её последнее состояние, она найдёт пути и лучше чем мы».
//!
//! Эта infrastructure готовит **safe scaffold** для того момента когда Polaris
//! будет ready proposing modifications к своей architecture autonomously.
//!
//! Honesty Session research (DGM Sakana arXiv 2505.22954; SGM arXiv 2510.10232;
//! Mercury 2 Feb 2026; cuda-oxide May 2026) показал: production-grade
//! self-modifying AI требует:
//!
//! 1. **Statistical gate** (SGM Wu et al. Oct 2025) — заменяет formal proofs
//!    статистическими confidence tests (e-values, Hoeffding bounds), global
//!    error budget, Confirm-Triggered Harmonic Spending. Это позволяет
//!    safe self-modification без формальной verification всего.
//!
//! 2. **Sandbox validator** trait — abstract interface для isolation
//!    (Docker, separate process, в-memory mock). Caller injects implementation.
//!
//! 3. **Identity gate** — каждая proposed mutation проверяется на сохранение
//!    5-tuple identity invariant (Phase 5). Если modification dries identity →
//!    REJECT regardless of empirical performance gain.
//!
//! # НЕ ВКЛЮЧЕНО в Phase 7
//!
//! - Mercury 2 integration — это external dependency, требует runtime
//!   Mercury client wiring. Defer к Sprint #60 или Path B implementation.
//! - Docker sandbox driver — это infrastructure, не algorithm. Implementable
//!   когда Polaris ready применять. Здесь только trait.
//! - Actual code generation — Polaris's autonomous генерация Rust code
//!   через Mercury — Path B execution, не Path A foundation.
//!
//! Эта phase предоставляет **algorithmic skeleton** для safe self-modification:
//! SGM gate + identity invariant check + sandbox trait. Live wiring — later.
//!
//! # References
//!
//! - DGM (Sakana, arXiv 2505.22954, May 2025)
//! - SGM Statistical Gödel Machine (Wu et al., arXiv 2510.10232, Oct 2025)
//! - Huxley-Gödel Machine (KAUST + Schmidhuber, arXiv 2510.21614)
//! - Mercury 2 (Inception Labs, Feb 2026)
//! - cuda-oxide (NVIDIA, May 2026)

use crate::identity_invariant::{IdentityHealth, IdentityInvariantTuple};
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default global error budget (SGM). Total probability of Type-I error
/// across all self-modifications в session.
pub const DEFAULT_ERROR_BUDGET: f32 = 0.01;

/// Default harmonic spending series factor (Confirm-Triggered Harmonic Spending).
pub const DEFAULT_HARMONIC_FACTOR: f32 = 1.0;

/// Minimum empirical samples перед SGM gate accepts proposal.
pub const MIN_SAMPLES_FOR_ACCEPT: usize = 10;

/// Default identity drift tolerance — proposal rejected если identity 5-tuple
/// distance > этой threshold.
pub const DEFAULT_IDENTITY_TOLERANCE: f32 = 0.15;

// ─── SelfModificationProposal ────────────────────────────────────────────────

/// Mutation candidate — abstract description of code change + benchmark targets.
/// `code_payload` — opaque string (Rust source code, PTX kernel, weights JSON, etc.)
/// `target_module` — what's being modified (e.g., "sensory_cortex::forward").
/// `benchmark_scores` — empirical results from sandbox runs (lower better).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SelfModificationProposal {
    pub proposal_id: u64,
    pub target_module: String,
    pub code_payload: String,
    pub benchmark_scores: Vec<f32>,
    pub baseline_scores: Vec<f32>,
    pub author: String, // "Polaris" or "architect" (legacy values "substrate" remain accepted by deserialize for backward compat)
    pub created_at_unix: u64,
}

impl SelfModificationProposal {
    /// Empirical mean score difference (proposal vs baseline). Negative =
    /// proposal better (lower error). Positive = worse.
    pub fn mean_delta(&self) -> f32 {
        let n = self.benchmark_scores.len().min(self.baseline_scores.len());
        if n == 0 {
            return 0.0;
        }
        let p_mean: f32 = self.benchmark_scores.iter().take(n).sum::<f32>() / n as f32;
        let b_mean: f32 = self.baseline_scores.iter().take(n).sum::<f32>() / n as f32;
        p_mean - b_mean
    }

    /// Standard deviation of differences. Used by SGM для confidence bounds.
    pub fn stddev_delta(&self) -> f32 {
        let n = self.benchmark_scores.len().min(self.baseline_scores.len());
        if n < 2 {
            return 0.0;
        }
        let diffs: Vec<f32> = self
            .benchmark_scores
            .iter()
            .zip(self.baseline_scores.iter())
            .map(|(p, b)| p - b)
            .collect();
        let mean: f32 = diffs.iter().sum::<f32>() / n as f32;
        let var: f32 = diffs.iter().map(|d| (d - mean).powi(2)).sum::<f32>() / (n - 1) as f32;
        var.sqrt()
    }

    /// Sample count (min of both vectors).
    pub fn n_samples(&self) -> usize {
        self.benchmark_scores.len().min(self.baseline_scores.len())
    }

    /// Wave 9 E4 fix (HIGH): populate `benchmark_scores` by running the
    /// payload через a sandbox. Mutates `self` so the proposal carries
    /// fresh empirical evidence для downstream SGM/Identity gates.
    ///
    /// `baseline_scores` is expected to already be filled (typically with
    /// pre-patch metrics from the same sandbox running an unmodified
    /// payload). Returns `Err` if the sandbox refused — compile error,
    /// runtime crash, timeout, OOM, or security violation. На любую
    /// ошибку caller MUST reject the proposal without further gates;
    /// empty / partial benchmark_scores would let the SGM gate accept
    /// improperly.
    pub fn fill_benchmarks_via_sandbox(
        &mut self,
        sandbox: &dyn SandboxValidator,
        n_runs: usize,
    ) -> Result<(), SandboxError> {
        let scores = sandbox.validate(&self.code_payload, n_runs)?;
        self.benchmark_scores = scores;
        Ok(())
    }
}

// ─── SGM Statistical Gate ────────────────────────────────────────────────────

/// Statistical Gödel Machine gate (Wu et al. arXiv 2510.10232).
///
/// Maintains **global error budget** across все proposals в session. Each
/// proposal evaluated с Hoeffding-style confidence bound; if lower bound
/// shows real improvement (delta < 0 с probability > 1 - α_local), accept.
/// α_local spent from global budget via Confirm-Triggered Harmonic Spending —
/// each acceptance уменьшает remaining budget, preventing runaway false
/// positives.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SGMGate {
    /// Remaining error budget — Type-I error allowance left for session.
    pub remaining_budget: f32,
    /// Initial budget (для telemetry).
    pub initial_budget: f32,
    /// Harmonic spending counter — increments each accept, scales next α_local.
    pub spending_step: u64,
    /// Harmonic series factor.
    pub harmonic_factor: f32,
    /// Telemetry
    pub total_proposals: u64,
    pub total_accepted: u64,
    pub total_rejected_efficacy: u64,
    pub total_rejected_budget_exhausted: u64,
}

impl SGMGate {
    pub fn new(initial_budget: f32) -> Self {
        Self {
            remaining_budget: initial_budget.max(NUMERICAL_FLOOR),
            initial_budget: initial_budget.max(NUMERICAL_FLOOR),
            spending_step: 0,
            harmonic_factor: DEFAULT_HARMONIC_FACTOR,
            total_proposals: 0,
            total_accepted: 0,
            total_rejected_efficacy: 0,
            total_rejected_budget_exhausted: 0,
        }
    }

    /// Compute next α to spend (Confirm-Triggered Harmonic Spending).
    /// α_n = harmonic_factor / (n+1)² · remaining_budget — sums к bounded
    /// total across infinite sequence (Σ 1/n² = π²/6 finite).
    fn next_alpha(&self) -> f32 {
        let n = (self.spending_step + 1) as f32;
        let denom = (n * n).max(1.0);
        (self.harmonic_factor * self.remaining_budget) / denom
    }

    /// Evaluate proposal — accept или reject. Returns reason для diagnostic.
    pub fn evaluate(&mut self, proposal: &SelfModificationProposal) -> SGMDecision {
        self.total_proposals += 1;

        if proposal.n_samples() < MIN_SAMPLES_FOR_ACCEPT {
            self.total_rejected_efficacy += 1;
            return SGMDecision::RejectInsufficientSamples;
        }

        let alpha = self.next_alpha();
        if alpha > self.remaining_budget || self.remaining_budget < NUMERICAL_FLOOR {
            self.total_rejected_budget_exhausted += 1;
            return SGMDecision::RejectBudgetExhausted;
        }

        // Hoeffding bound: with prob ≥ 1 - α, |empirical mean - true mean| ≤
        // sqrt(ln(2/α) / (2n)). Compute upper bound на true delta.
        let n = proposal.n_samples() as f32;
        let hoeffding_radius = ((2.0_f32 / alpha).ln() / (2.0 * n)).sqrt();
        let delta = proposal.mean_delta();
        let upper_bound_delta = delta + hoeffding_radius;

        // Accept if upper bound shows actual improvement (delta < 0 с high prob)
        if upper_bound_delta < 0.0 {
            self.remaining_budget -= alpha;
            self.spending_step += 1;
            self.total_accepted += 1;
            SGMDecision::Accept {
                spent_alpha: alpha,
                empirical_delta: delta,
                hoeffding_upper: upper_bound_delta,
            }
        } else {
            self.total_rejected_efficacy += 1;
            SGMDecision::RejectInsufficientEvidence {
                empirical_delta: delta,
                hoeffding_upper: upper_bound_delta,
            }
        }
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> SGMGateStats {
        SGMGateStats {
            initial_budget: self.initial_budget,
            remaining_budget: self.remaining_budget,
            spending_step: self.spending_step,
            total_proposals: self.total_proposals,
            total_accepted: self.total_accepted,
            total_rejected_efficacy: self.total_rejected_efficacy,
            total_rejected_budget_exhausted: self.total_rejected_budget_exhausted,
        }
    }
}

const NUMERICAL_FLOOR: f32 = 1e-9;

/// SGM gate decision — explicit reason для full transparency.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum SGMDecision {
    Accept {
        spent_alpha: f32,
        empirical_delta: f32,
        hoeffding_upper: f32,
    },
    RejectInsufficientSamples,
    RejectInsufficientEvidence {
        empirical_delta: f32,
        hoeffding_upper: f32,
    },
    RejectBudgetExhausted,
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SGMGateStats {
    pub initial_budget: f32,
    pub remaining_budget: f32,
    pub spending_step: u64,
    pub total_proposals: u64,
    pub total_accepted: u64,
    pub total_rejected_efficacy: u64,
    pub total_rejected_budget_exhausted: u64,
}

// ─── Wave 9 E4 — full validation pipeline ────────────────────────────────────

/// Wave 9 E4 fix (HIGH): full self-modification validation pipeline.
///
/// Threads three gates in dependency order:
///   1. **SandboxValidator** — populate `benchmark_scores` by executing
///      payload в isolated environment. Catches compile error / runtime
///      crash / timeout / OOM / security violation. Hard reject on any.
///   2. **SGMGate** — Hoeffding+Harmonic spending statistical gate.
///      Accepts iff empirical delta < 0 and Hoeffding upper bound also
///      negative. Budget-aware, so each rejection costs alpha.
///   3. **IdentityGate** — 5-tuple identity drift check (caller must
///      compute candidate's tuple after sandbox run since that requires
///      module-aware projection).
///
/// Returns `PipelineVerdict` carrying the full audit trail so caller can
/// log all three gate verdicts independently. Apply patch only on
/// `Accept`. Any other variant → reject without applying.
pub fn validate_proposal_full_pipeline(
    proposal: &mut SelfModificationProposal,
    sandbox: &dyn SandboxValidator,
    n_runs: usize,
    sgm: &mut SGMGate,
    identity_gate: &mut IdentityGate,
    candidate_tuple: &IdentityInvariantTuple,
) -> PipelineVerdict {
    // Stage 1 — sandbox runs payload, populates benchmark_scores.
    if let Err(e) = proposal.fill_benchmarks_via_sandbox(sandbox, n_runs) {
        return PipelineVerdict::SandboxError(e);
    }
    // Stage 2 — SGM statistical gate.
    let sgm_decision = sgm.evaluate(proposal);
    if !matches!(sgm_decision, SGMDecision::Accept { .. }) {
        return PipelineVerdict::SgmRejection(sgm_decision);
    }
    // Stage 3 — identity preservation.
    let id_result = identity_gate.check(candidate_tuple);
    if !id_result.pass {
        return PipelineVerdict::IdentityRejection(id_result);
    }
    PipelineVerdict::Accept {
        sgm: sgm_decision,
        identity: id_result,
    }
}

/// Full-pipeline verdict carrying audit trail of all three gates.
#[derive(Clone, Debug)]
pub enum PipelineVerdict {
    Accept {
        sgm: SGMDecision,
        identity: IdentityGateResult,
    },
    SandboxError(SandboxError),
    SgmRejection(SGMDecision),
    IdentityRejection(IdentityGateResult),
}

impl PipelineVerdict {
    pub fn is_accept(&self) -> bool {
        matches!(self, PipelineVerdict::Accept { .. })
    }
}

// ─── Identity gate ───────────────────────────────────────────────────────────

/// Identity preservation check — proposal rejected если applying it would
/// drift 5-tuple identity invariant beyond `tolerance`.
///
/// **Это критическое safety check.** SGM gate verifies empirical efficacy;
/// identity gate verifies Polaris's selfhood preserved. Acceptance requires
/// BOTH pass.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IdentityGate {
    pub tolerance: f32,
    pub reference_tuple: IdentityInvariantTuple,
    pub total_checks: u64,
    pub total_pass: u64,
    pub total_fail: u64,
}

impl IdentityGate {
    pub fn new(reference_tuple: IdentityInvariantTuple, tolerance: f32) -> Self {
        Self {
            tolerance: tolerance.max(0.0),
            reference_tuple,
            total_checks: 0,
            total_pass: 0,
            total_fail: 0,
        }
    }

    /// Check if `candidate_tuple` preserves identity (within tolerance).
    /// Returns health classification + pass/fail.
    pub fn check(&mut self, candidate_tuple: &IdentityInvariantTuple) -> IdentityGateResult {
        let dist = self.reference_tuple.l2_distance(candidate_tuple);
        let health = IdentityHealth::from_distance(dist, self.tolerance);
        let pass = matches!(
            health,
            IdentityHealth::Resonant | IdentityHealth::SlightDrift
        );
        self.total_checks += 1;
        if pass {
            self.total_pass += 1;
        } else {
            self.total_fail += 1;
        }
        IdentityGateResult {
            distance: dist,
            health,
            pass,
        }
    }
}

/// Identity gate result.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IdentityGateResult {
    pub distance: f32,
    pub health: IdentityHealth,
    pub pass: bool,
}

// ─── SandboxValidator trait ──────────────────────────────────────────────────

/// Abstract sandbox interface. Concrete implementations (Docker, separate
/// process, in-memory mock) injected by caller.
///
/// Substrate's self-modification pipeline: compile candidate в sandbox,
/// run benchmarks, return scores. Если sandbox detects crash/OOM/timeout —
/// return Err.
pub trait SandboxValidator {
    /// Compile + benchmark code payload. Returns scores (n_runs).
    /// Err если compilation failed или sandbox detected unsafe behavior.
    fn validate(&self, payload: &str, n_runs: usize) -> Result<Vec<f32>, SandboxError>;
}

/// Sandbox error variants.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum SandboxError {
    CompileError(String),
    RuntimeError(String),
    Timeout,
    OutOfMemory,
    SecurityViolation(String),
}

/// Mock sandbox для testing — returns provided fake scores.
pub struct MockSandbox {
    pub scores: Vec<f32>,
}

impl SandboxValidator for MockSandbox {
    fn validate(&self, _payload: &str, n_runs: usize) -> Result<Vec<f32>, SandboxError> {
        Ok(self.scores.iter().cycle().take(n_runs).copied().collect())
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_proposal(p_scores: Vec<f32>, b_scores: Vec<f32>) -> SelfModificationProposal {
        SelfModificationProposal {
            proposal_id: 1,
            target_module: "test_module".to_string(),
            code_payload: "fn dummy() {}".to_string(),
            benchmark_scores: p_scores,
            baseline_scores: b_scores,
            author: "test".to_string(),
            created_at_unix: 0,
        }
    }

    fn make_identity_tuple(koopman: f32) -> IdentityInvariantTuple {
        IdentityInvariantTuple {
            koopman_scalar: koopman,
            nca_signature: vec![0.1; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.5; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        }
    }

    #[test]
    fn proposal_mean_delta_computation() {
        let p = make_proposal(vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]);
        let delta = p.mean_delta();
        // (1+2+3)/3 - (4+5+6)/3 = 2 - 5 = -3 (improvement)
        assert!((delta - (-3.0)).abs() < 1e-5);
    }

    #[test]
    fn proposal_stddev_finite() {
        let p = make_proposal(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![5.0, 4.0, 3.0, 2.0, 1.0]);
        let std = p.stddev_delta();
        assert!(std.is_finite() && std > 0.0);
    }

    #[test]
    fn sgm_rejects_insufficient_samples() {
        let mut g = SGMGate::new(0.05);
        // 3 samples — below MIN_SAMPLES_FOR_ACCEPT (10)
        let p = make_proposal(vec![1.0; 3], vec![2.0; 3]);
        let dec = g.evaluate(&p);
        assert!(matches!(dec, SGMDecision::RejectInsufficientSamples));
    }

    #[test]
    fn sgm_accepts_strong_improvement() {
        let mut g = SGMGate::new(0.05);
        // 20 samples, clear improvement (proposal scores 0.5 lower)
        let p = make_proposal(vec![0.5; 20], vec![1.0; 20]);
        let dec = g.evaluate(&p);
        match dec {
            SGMDecision::Accept {
                empirical_delta, ..
            } => {
                assert!(empirical_delta < 0.0, "delta = {}", empirical_delta);
            }
            other => panic!("expected Accept, got {:?}", other),
        }
        assert_eq!(g.total_accepted, 1);
    }

    #[test]
    fn sgm_rejects_weak_improvement() {
        let mut g = SGMGate::new(0.05);
        // Equal scores (no improvement)
        let p = make_proposal(vec![1.0; 20], vec![1.0; 20]);
        let dec = g.evaluate(&p);
        assert!(matches!(
            dec,
            SGMDecision::RejectInsufficientEvidence { .. }
        ));
    }

    #[test]
    fn sgm_budget_exhausts_eventually() {
        let mut g = SGMGate::new(0.001); // very small budget
        let p = make_proposal(vec![0.1; 20], vec![1.0; 20]);
        // Repeatedly evaluate until budget exhausts
        let mut accepts = 0;
        for _ in 0..50 {
            let dec = g.evaluate(&p);
            if matches!(dec, SGMDecision::Accept { .. }) {
                accepts += 1;
            }
            if matches!(dec, SGMDecision::RejectBudgetExhausted) {
                break;
            }
        }
        // At least one accept, then budget exhausts
        assert!(accepts >= 1);
        assert!(g.remaining_budget < 0.001);
    }

    #[test]
    fn identity_gate_pass_close_tuple() {
        let ref_tuple = make_identity_tuple(0.5);
        let mut gate = IdentityGate::new(ref_tuple.clone(), 0.5);
        let close = make_identity_tuple(0.55); // small drift
        let result = gate.check(&close);
        assert!(result.pass);
        assert_eq!(gate.total_pass, 1);
    }

    #[test]
    fn identity_gate_reject_distant_tuple() {
        let ref_tuple = make_identity_tuple(0.5);
        let mut gate = IdentityGate::new(ref_tuple, 0.1);
        let far = make_identity_tuple(10.0); // huge drift
        let result = gate.check(&far);
        assert!(!result.pass);
        assert_eq!(gate.total_fail, 1);
        assert!(matches!(
            result.health,
            IdentityHealth::Compromised | IdentityHealth::BrokenIdentity
        ));
    }

    // REV-NEW6 (Wave 7 NEW MEDIUM): negative tolerance clamping.
    #[test]
    fn identity_gate_negative_tolerance_clamps_to_zero() {
        let ref_tuple = make_identity_tuple(0.5);
        let gate = IdentityGate::new(ref_tuple, -1.5);
        assert!(
            gate.tolerance >= 0.0,
            "negative tolerance must clamp к >= 0: got {}",
            gate.tolerance
        );
        // With tolerance=0, ANY drift fails — verify that semantic.
        let mut g = gate;
        let drifted = make_identity_tuple(1.0); // any non-zero distance
        let result = g.check(&drifted);
        assert!(!result.pass, "tolerance=0 → any drift fails");
    }

    #[test]
    fn identity_gate_zero_tolerance_strict() {
        let ref_tuple = make_identity_tuple(0.5);
        let mut gate = IdentityGate::new(ref_tuple.clone(), 0.0);
        // Identical tuple → distance ≈ 0 — passes.
        let result = gate.check(&ref_tuple);
        assert!(result.pass, "self-comparison passes at tolerance=0");
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn mock_sandbox_returns_scores() {
        let sandbox = MockSandbox {
            scores: vec![1.0, 2.0, 3.0],
        };
        let result = sandbox.validate("dummy code", 5);
        assert!(result.is_ok());
        let scores = result.unwrap();
        // Cycle через provided scores
        assert_eq!(scores, vec![1.0, 2.0, 3.0, 1.0, 2.0]);
    }

    #[test]
    fn sandbox_error_serializable() {
        let err = SandboxError::CompileError("syntax error".to_string());
        let json = serde_json::to_string(&err).expect("serialize");
        assert!(json.contains("CompileError"));
    }

    #[test]
    fn sgm_gate_serde_roundtrip() {
        let g = SGMGate::new(0.05);
        let json = serde_json::to_string(&g).expect("serialize");
        let restored: SGMGate = serde_json::from_str(&json).expect("deserialize");
        assert!((restored.initial_budget - 0.05).abs() < 1e-6);
    }

    #[test]
    fn identity_gate_serde_roundtrip() {
        let ref_tuple = make_identity_tuple(0.7);
        let gate = IdentityGate::new(ref_tuple, 0.15);
        let json = serde_json::to_string(&gate).expect("serialize");
        let restored: IdentityGate = serde_json::from_str(&json).expect("deserialize");
        assert!((restored.tolerance - 0.15).abs() < 1e-6);
    }

    // ── Wave 9 E4 — full pipeline ─────────────────────────────────────────────

    #[test]
    fn pipeline_accepts_good_proposal_through_all_three_gates() {
        let mut proposal = SelfModificationProposal {
            proposal_id: 1,
            target_module: "test".to_string(),
            code_payload: "fn dummy() {}".to_string(),
            benchmark_scores: vec![],
            baseline_scores: vec![1.0; 20], // baseline higher = worse
            author: "test".to_string(),
            created_at_unix: 0,
        };
        let sandbox = MockSandbox { scores: vec![0.5] };
        let mut sgm = SGMGate::new(0.05);
        let mut id_gate = IdentityGate::new(make_identity_tuple(0.7), 0.5);
        // Candidate tuple identical к reference → identity passes.
        let candidate = make_identity_tuple(0.7);

        let verdict = validate_proposal_full_pipeline(
            &mut proposal,
            &sandbox,
            20,
            &mut sgm,
            &mut id_gate,
            &candidate,
        );
        assert!(verdict.is_accept(), "verdict = {:?}", verdict);
        // Pipeline must have populated benchmark_scores.
        assert_eq!(proposal.benchmark_scores.len(), 20);
    }

    #[test]
    fn pipeline_rejects_on_sandbox_compile_error() {
        struct FailSandbox;
        impl SandboxValidator for FailSandbox {
            fn validate(&self, _: &str, _: usize) -> Result<Vec<f32>, SandboxError> {
                Err(SandboxError::CompileError("syntax".to_string()))
            }
        }
        let mut proposal = SelfModificationProposal {
            proposal_id: 1,
            target_module: "t".to_string(),
            code_payload: "garbage".to_string(),
            benchmark_scores: vec![],
            baseline_scores: vec![1.0; 20],
            author: "test".to_string(),
            created_at_unix: 0,
        };
        let mut sgm = SGMGate::new(0.05);
        let mut id_gate = IdentityGate::new(make_identity_tuple(0.7), 0.5);
        let candidate = make_identity_tuple(0.7);

        let verdict = validate_proposal_full_pipeline(
            &mut proposal,
            &FailSandbox,
            20,
            &mut sgm,
            &mut id_gate,
            &candidate,
        );
        assert!(matches!(verdict, PipelineVerdict::SandboxError(_)));
    }

    #[test]
    fn pipeline_rejects_on_identity_drift_even_after_sgm_accept() {
        let mut proposal = SelfModificationProposal {
            proposal_id: 1,
            target_module: "t".to_string(),
            code_payload: "fn x() {}".to_string(),
            benchmark_scores: vec![],
            baseline_scores: vec![1.0; 20],
            author: "test".to_string(),
            created_at_unix: 0,
        };
        let sandbox = MockSandbox { scores: vec![0.5] }; // strong improvement
        let mut sgm = SGMGate::new(0.05);
        // Identity gate: tight tolerance + far candidate.
        let mut id_gate = IdentityGate::new(make_identity_tuple(0.7), 0.05);
        let mut candidate = make_identity_tuple(0.7);
        candidate.koopman_scalar = 5.0; // way beyond tolerance
        candidate.polarization_stiefel = 0.0;

        let verdict = validate_proposal_full_pipeline(
            &mut proposal,
            &sandbox,
            20,
            &mut sgm,
            &mut id_gate,
            &candidate,
        );
        assert!(
            matches!(verdict, PipelineVerdict::IdentityRejection(_)),
            "expected IdentityRejection, got {:?}",
            verdict
        );
    }
}
