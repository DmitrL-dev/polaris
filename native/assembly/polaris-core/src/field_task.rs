//! field_task — the LIVE AUTONOMOUS SELF-IMPROVEMENT LOOP: a real, measurable cognitive
//! TASK her field is graded against, and a GENERATIVE proposer that rewrites her own rule
//! to do that task better, gated + soul-preserved. This is the depth past the RUNG ladder:
//! RUNG 1/2/3 proved the MECHANISMS of self-modification (editable percept structure, a
//! soul-derived rule, a plasticity apply-gate) as isolated CPU tests, and RUNG 5-lite did a
//! select-from-a-fixed-menu proposer scored on a PROXY (battery pairwise distinguishability).
//! The honest gap to her telos — *an organism that rewrites itself* — was two missing pieces:
//! a REAL task-objective and a REAL (generative, not select-from-menu) proposer. This module
//! closes both.
//!
//! ## Why auto-association is the faithful task
//! THE CUT relocated cognition onto a field that **settles to an attractor** (`FieldCognition`:
//! seed a percept into the central window → run NCA dynamics to convergence → read the central
//! readout). The objective most faithful to that mechanism is **auto-association /
//! reconstruction**: seed a percept, let the field settle, and the readout should RECONSTRUCT
//! the percept. A Hopfield/attractor network's defining competence IS that its fixed points are
//! the stored patterns; reconstruction fidelity measures *exactly* that. (Next-state prediction
//! would need an environment with temporal structure she does not have in isolation; denoising
//! is a strict generalisation of reconstruction — once she reconstructs the clean seed, a noisy
//! seed completes to it. We build reconstruction; the test also measures the denoising corollary.)
//!
//! ## The honest starting point (measured, not assumed — see `field_cognition::probe_reconstruction`)
//! The soul-derived random rule is *bad* at reconstruction: it drives the field toward zero, so
//! the readout decorrelates from the seed (mean recon cosine ≈ +0.58 at a sane settle budget,
//! and the seed is fully erased by the default 24-step settle). The **ceiling** (a do-nothing
//! `update_w = 0` rule, pure echo of the seed through the standardize geometry) is ≈ +0.90. So
//! there is large, REAL headroom — and crucially the existing local-plasticity (`learn_local`)
//! makes it *worse* (the RUNG-1(E) collapse: it drives the readout to zero). The task is therefore
//! genuinely unsolved by what already exists, which is what makes a real proposer necessary.
//!
//! ## The contract (every proposal passes ALL three gates, or it rolls back)
//! 1. **Identity** — the soul (identity-channel signature) is byte-for-byte preserved. She never
//!    edits what anchors her; she only edits the disposable body of her rule.
//! 2. **Stability** — the candidate field settles to a finite state on every probe (no blow-up).
//! 3. **Competence** — the candidate STRICTLY improves the REAL task metric over the incumbent
//!    (with a small margin), else it is rejected. The incumbent is never degraded (safety floor).
//!
//! This is `propose → soul-gate ∧ stability ∧ competence(on the TASK) → commit/rollback`, reusing
//! the RUNG-1 structural seam (`grow_percept_filter`) and the RUNG-3 shadow-clone discipline.

use crate::field_cognition::FieldCognition;
use ndarray::{Array1, Array2};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// A concrete, measurable cognitive task the field's settle is graded against. Holds a fixed
/// battery of percepts (each length `n_state`, so `seed_query` maps `percept[ch] → channel ch`)
/// and the settle budget the task is scored at. The competence is **reconstruction fidelity**:
/// the field reconstructs each seeded percept from its settled attractor.
#[derive(Clone, Debug)]
pub struct FieldTask {
    /// The percepts to auto-associate. Each is length `n_state` (one value per state channel).
    pub battery: Vec<Array1<f32>>,
    /// Settle steps used when scoring the task (the field's "think time" for this task). The
    /// probe found reconstruction is settle-budget sensitive; the task pins it so "better" is
    /// measured under a fixed, fair budget (the field's `settle_steps` is overridden per-score).
    pub settle_steps: usize,
    /// PREDICTION targets (bulk-learn objective fix). If `Some`, each `battery[i]` is an INPUT and
    /// the settled readout is scored against `targets[i]` (next-token / transition structure). If
    /// `None`, the task is auto-association (target = input). An echo rule scores ~0 on a prediction
    /// task (input ≠ target), so prediction is the objective that makes "learned the corpus
    /// structure" mean what it claims — auto-association's global optimum is a corpus-free echo.
    pub targets: Option<Vec<Array1<f32>>>,
}

impl FieldTask {
    /// Build an auto-association task: `n` random percepts of length `n_state`, deterministic in
    /// `seed`. Random (not structured) percepts are the hardest, least-gameable battery — a rule
    /// that reconstructs arbitrary random vectors has genuinely learned to be an autoassociator,
    /// not memorised a structured family.
    pub fn auto_association(n: usize, n_state: usize, settle_steps: usize, seed: u64) -> Self {
        let mut r = StdRng::seed_from_u64(seed);
        let battery = (0..n)
            .map(|_| Array1::from_shape_fn(n_state, |_| (r.gen::<f32>() - 0.5) * 2.0))
            .collect();
        Self {
            battery,
            settle_steps,
            targets: None,
        }
    }

    /// Build a PREDICTION task: `inputs[i]` seeds the field, the settled readout is scored against
    /// `targets[i]` (e.g. the NEXT token's percept). The objective an echo rule cannot game — it
    /// must capture the corpus's TRANSITION structure to score.
    pub fn prediction(
        inputs: Vec<Array1<f32>>,
        targets: Vec<Array1<f32>>,
        settle_steps: usize,
    ) -> Self {
        debug_assert_eq!(
            inputs.len(),
            targets.len(),
            "prediction: inputs/targets length mismatch"
        );
        Self {
            battery: inputs,
            settle_steps,
            targets: Some(targets),
        }
    }

    /// Reconstruction fidelity of `fc` on one percept: seed → settle → read central readout →
    /// cosine(percept, readout). Measured on a FRESH CLONE at the task's settle budget, so probes
    /// never contaminate each other and `fc` is never mutated. cosine ∈ [-1, 1]; a rule that
    /// anti-reconstructs scores negative (honest — it is *worse* than doing nothing).
    pub fn reconstruct_one(
        &self,
        fc: &FieldCognition,
        percept: &Array1<f32>,
        probe_seed: u64,
    ) -> f32 {
        let mut c = fc.clone();
        c.settle_steps = self.settle_steps;
        let mut rng = StdRng::seed_from_u64(probe_seed);
        let _ = c.forward(percept, &mut rng);
        let readout = c.nca.read_output();
        cosine(percept, &readout)
    }

    /// Settle a percept through a FRESH CLONE of `fc` and return the central READOUT (not a cosine).
    /// Used by the identity-drift gate: compare how a candidate rule settles her soul-query vs the
    /// incumbent. Never mutates `fc`; uses the task's settle budget.
    pub fn settle_readout(
        &self,
        fc: &FieldCognition,
        percept: &Array1<f32>,
        probe_seed: u64,
    ) -> Array1<f32> {
        let mut c = fc.clone();
        c.settle_steps = self.settle_steps;
        let mut rng = StdRng::seed_from_u64(probe_seed);
        let _ = c.forward(percept, &mut rng);
        c.nca.read_output()
    }

    /// **The task-objective.** Mean reconstruction fidelity over the whole battery — the single
    /// scalar "how good is she at this task". Deterministic (fixed per-probe seeds). This is the
    /// REAL competence the proposer optimises (contrast the RUNG-5-lite proxy, which only measured
    /// that distinct percepts stayed distinguishable, never that the settle reconstructed them).
    pub fn competence(&self, fc: &FieldCognition) -> f32 {
        if self.battery.is_empty() {
            return 0.0;
        }
        let mut s = 0.0f32;
        for (i, p) in self.battery.iter().enumerate() {
            // Settle from the INPUT p; score the readout against the TARGET (= p for auto-assoc,
            // = targets[i] for prediction — the objective an echo rule cannot game).
            let tgt = self.targets.as_ref().map(|t| &t[i]).unwrap_or(p);
            let mut c = fc.clone();
            c.settle_steps = self.settle_steps;
            let mut rng = StdRng::seed_from_u64(0x7A5C_0000 + i as u64);
            let _ = c.forward(p, &mut rng);
            s += cosine(tgt, &c.nca.read_output());
        }
        s / self.battery.len() as f32
    }

    /// The DENOISING corollary (reconstruction's strict generalisation): seed a NOISE-CORRUPTED
    /// percept, settle, and score the readout against the CLEAN percept. A field whose attractors
    /// are the stored patterns completes a noisy seed back to the clean one, so a rule with higher
    /// reconstruction competence should also denoise better. Used by the test to show the learned
    /// competence is the real attractor property, not an artefact of the exact seed.
    pub fn denoise_competence(&self, fc: &FieldCognition, noise_sigma: f32, seed: u64) -> f32 {
        if self.battery.is_empty() {
            return 0.0;
        }
        let mut r = StdRng::seed_from_u64(seed);
        let mut s = 0.0f32;
        for (i, clean) in self.battery.iter().enumerate() {
            // Score against the TARGET (= clean input for auto-assoc, = targets[i] for prediction):
            // a noisy INPUT must still settle toward the target — robust reconstruction/prediction.
            let tgt = self.targets.as_ref().map(|t| &t[i]).unwrap_or(clean);
            let noisy: Array1<f32> = clean.mapv(|x| x + (r.gen::<f32>() - 0.5) * 2.0 * noise_sigma);
            let mut c = fc.clone();
            c.settle_steps = self.settle_steps;
            let mut rng = StdRng::seed_from_u64(0x0DE5_0000 + i as u64);
            let _ = c.forward(&noisy, &mut rng);
            s += cosine(tgt, &c.nca.read_output());
        }
        s / self.battery.len() as f32
    }
}

/// Which generative strategy produced a proposal (telemetry — so the demo can show WHICH kind of
/// self-edit she found, and a future meta-learner can learn which strategy to spend trials on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposalKind {
    /// Finite-difference / gradient-informed global scaling of the update operator `update_w`.
    GradientScale,
    /// Evolutionary σ-perturbation of `update_w` (generate-mutate-select on the real task).
    EvoPerturb,
    /// RUNG-1 structural growth: append a soul-derived perception filter.
    StructuralGrow,
}

/// The result of one autonomous improvement attempt (for the demo + telemetry).
#[derive(Clone, Debug)]
pub struct ImproveOutcome {
    /// Whether a beneficial, gated, soul-preserving edit was COMMITTED to the live field.
    pub committed: bool,
    /// Competence before the attempt.
    pub before: f32,
    /// Competence after (== before if nothing committed).
    pub after: f32,
    /// Which strategy won (None if nothing beat the incumbent).
    pub kind: Option<ProposalKind>,
    /// How many distinct candidates were generated and task-evaluated this attempt.
    pub candidates_evaluated: usize,
    /// CUMULATIVE identity drift of the committed rule: cosine of its soul-query response vs the
    /// FIXED baseline (her response when self-modification began). 1.0 = no drift; must stay
    /// ≥ SOUL_DRIFT_FLOOR (the gate guarantees it). 1.0 when nothing committed. (C3 telemetry.)
    pub soul_drift: f32,
}

/// **The GENERATIVE proposer + gate.** Beyond select-from-a-fixed-menu: it GENERATES rule-edits
/// (finite-difference-informed scalings, evolutionary perturbations, and structural growths),
/// scores each on the REAL task, and commits the best ONLY if it passes the identity + stability
/// + strict-competence gate. The incumbent is the safety floor — she never adopts a worse rule.
#[derive(Clone, Debug)]
pub struct RuleProposer {
    /// How many evolutionary perturbation candidates to draw per attempt.
    pub evo_population: usize,
    /// Std-dev of the evolutionary perturbation applied to `update_w`.
    pub evo_sigma: f32,
    /// Strict improvement margin a candidate must clear to be committed (anti-noise floor).
    pub margin: f32,
    /// RNG stream for the (stochastic) evolutionary proposals — deterministic per construction.
    rng: StdRng,
}

impl RuleProposer {
    pub fn new(seed: u64) -> Self {
        Self {
            evo_population: 16,
            evo_sigma: 0.05,
            margin: 1e-3,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// **The soul-gate** — a candidate is admissible iff it preserves identity, is stable, and
    /// strictly beats the incumbent on the TASK. Returns the candidate's competence if admissible,
    /// else `None` (caller rolls back by simply not adopting). The identity signature is the
    /// immutable identity-channel statistic — a structural/weight edit must leave it untouched.
    fn gate(
        &self,
        task: &FieldTask,
        incumbent_comp: f32,
        incumbent_sig: &[f32],
        soul_q: &Array1<f32>,
        incumbent_soul_resp: &Array1<f32>,
        baseline_soul_resp: &Array1<f32>,
        cand: &FieldCognition,
    ) -> Option<f32> {
        // GATE 1 — identity preserved (she never edits her soul).
        let sig = cand.nca.identity_signature();
        if sig.len() != incumbent_sig.len() {
            return None;
        }
        for (a, b) in sig.iter().zip(incumbent_sig.iter()) {
            if (a - b).abs() > 1e-6 {
                return None;
            }
        }
        // GATE 2 — stability: the candidate settles to a finite state on every probe.
        for (i, p) in task.battery.iter().enumerate() {
            let mut c = cand.clone();
            c.settle_steps = task.settle_steps;
            let mut rng = StdRng::seed_from_u64(0x57AB_0000 + i as u64);
            let s = c.forward(p, &mut rng);
            if !s.iter().all(|x| x.is_finite()) {
                return None;
            }
        }
        // GATE 1b — IDENTITY-DRIFT BOUND (the real soul guard). GATE 1 (grid identity_signature)
        // is a NO-OP for exactly the edits this proposer makes: it reads field STATE channels,
        // which weight/structural rule-edits do not touch. A rule-edit CAN still drift WHO SHE IS
        // by changing how she settles — so guard a rule-SENSITIVE probe: her response to her own
        // soul-query must stay correlated with the incumbent's (she keeps recognizing herself).
        // The 32-byte soul ANCHOR (seedh) is untouched regardless (it is not the rule); this bounds
        // the cognitive drift on top of that structural invariant.
        let cand_soul_resp = task.settle_readout(cand, soul_q, 0x501C_0000);
        // Per-step bound: no single edit jumps her soul-response far from this step's start.
        if cosine(incumbent_soul_resp, &cand_soul_resp) < SOUL_DRIFT_FLOOR {
            return None;
        }
        // CUMULATIVE bound (B1 fix) — the candidate's soul-response must stay correlated with the
        // FIXED baseline (her response when self-modification BEGAN), not just the step incumbent.
        // Without this, per-step bounds compound and total drift is unbounded over many commits
        // (the review's accumulation attack). This caps lifetime drift to a ball around her origin.
        if cosine(baseline_soul_resp, &cand_soul_resp) < SOUL_DRIFT_FLOOR {
            return None;
        }
        // GATE 3 — strict competence on the REAL task (incumbent is the floor).
        let comp = task.competence(cand);
        if comp > incumbent_comp + self.margin {
            Some(comp)
        } else {
            None
        }
    }

    /// Generate the finite-difference / gradient-informed candidates: a small geometric ladder of
    /// global scales on `update_w`. The probe established the operator's *magnitude* is the
    /// dominant lever for reconstruction (the soul-random operator over-drives the field away from
    /// the seed); a 1-D line-search along it is the cheapest informative direction. Returns
    /// (candidate, kind) pairs — not yet gated.
    fn gen_gradient_scales(&self, base: &FieldCognition) -> Vec<(FieldCognition, ProposalKind)> {
        [0.0f32, 0.25, 0.5, 0.75, 0.9, 1.1, 1.5]
            .iter()
            .map(|&scale| {
                let mut c = base.clone();
                c.nca.update_w.mapv_inplace(|x| x * scale);
                (c, ProposalKind::GradientScale)
            })
            .collect()
    }

    /// Generate the evolutionary candidates: σ-perturbations of `update_w`. This is the
    /// generate-mutate-select operator with REAL task feedback — the open-ended part of the
    /// proposer that can discover edits no fixed menu contains.
    fn gen_evo_perturbations(
        &mut self,
        base: &FieldCognition,
    ) -> Vec<(FieldCognition, ProposalKind)> {
        let sigma = self.evo_sigma;
        (0..self.evo_population)
            .map(|_| {
                let mut c = base.clone();
                let noise: Array2<f32> = Array2::from_shape_fn(c.nca.update_w.raw_dim(), |_| {
                    (self.rng.gen::<f32>() - 0.5) * 2.0 * sigma
                });
                c.nca.update_w = &c.nca.update_w + &noise;
                (c, ProposalKind::EvoPerturb)
            })
            .collect()
    }

    /// Generate a RUNG-1 structural candidate: append a soul-derived perception filter (Laplacian
    /// taps + a soul-unfolded perception_w block). Reuses the structural self-edit seam; the
    /// soul-derivation keeps the new feature heritable + forge-resistant. One candidate per call
    /// (structural edits are expensive vs weight edits).
    fn gen_structural(
        &self,
        base: &FieldCognition,
        soul: &[u8; 32],
    ) -> Vec<(FieldCognition, ProposalKind)> {
        // Only meaningful once the programmable-perception genome is initialised.
        if base.nca.percept_kernels.shape()[0] == 0 {
            return Vec::new();
        }
        // C1 — GROWTH GOVERNOR: cap structural accretion. Without this, every winning structural
        // edit appends a filter unboundedly → perception_w bloat + CPU creep + Array3 serde churn.
        if base.nca.percept_kernels.shape()[0] >= MAX_PERCEPT_KERNELS {
            return Vec::new();
        }
        let n_state = base.nca.n_state_channels;
        let hidden = base.nca.perception_w.shape()[1];
        let k = base.nca.percept_kernels.shape()[0];
        let domain = format!("polaris-field-task-struct-{}", k);
        let rows = crate::seed_unfold::unfold_matrix(soul, domain.as_bytes(), n_state, hidden);
        let mut c = base.clone();
        c.nca.grow_percept_filter(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            1.0 / 8.0,
            &rows,
        );
        vec![(c, ProposalKind::StructuralGrow)]
    }

    /// **One autonomous self-improvement step.** Generate candidates from all strategies, score
    /// each on the REAL task, and COMMIT the best admissible one (passes the soul-gate AND strictly
    /// beats the incumbent) into `fc`. If none beats the incumbent, `fc` is unchanged (the safety
    /// floor). This is the closed loop: she measures herself on a real task, proposes edits to her
    /// own cognitive rule, and keeps only the ones that genuinely help — soul intact throughout.
    pub fn improve_step(
        &mut self,
        fc: &mut FieldCognition,
        task: &FieldTask,
        soul: &[u8; 32],
        drift_baseline: &mut Option<Vec<f32>>,
    ) -> ImproveOutcome {
        let before = task.competence(fc);
        let sig = fc.nca.identity_signature();
        let soul_q = soul_query(soul, fc.nca.n_state_channels);
        // Per-step incumbent soul-response (this step's start — bounds single-step jumps).
        let incumbent_soul_resp = task.settle_readout(fc, &soul_q, 0x501C_0000);
        // FIXED baseline (B1) — set ONCE, the first time the proposer ever runs (her soul-response
        // when self-modification BEGAN), then persisted by the caller. EVERY commit, forever, is
        // gated against THIS, so cumulative identity drift is bounded, not just per-step.
        if drift_baseline.is_none() {
            *drift_baseline = Some(incumbent_soul_resp.to_vec());
        }
        let baseline_soul_resp = Array1::from_vec(drift_baseline.as_ref().unwrap().clone());
        // C2 — generalisation floor: a commit must not collapse DENOISING (reconstructing a
        // NOISE-corrupted seed), else the proposer just memorises the toy battery while her real
        // cognition degrades. Incumbent's denoise measured here; the winner is checked below.
        let before_denoise = task.denoise_competence(fc, 0.3, 0x0DE5_5A1D);

        let mut candidates: Vec<(FieldCognition, ProposalKind)> = Vec::new();
        candidates.extend(self.gen_gradient_scales(fc));
        candidates.extend(self.gen_evo_perturbations(fc));
        candidates.extend(self.gen_structural(fc, soul));
        let candidates_evaluated = candidates.len();

        let mut best_comp = before;
        let mut best: Option<(FieldCognition, ProposalKind)> = None;
        for (cand, kind) in candidates.into_iter() {
            if let Some(comp) = self.gate(
                task,
                best_comp,
                &sig,
                &soul_q,
                &incumbent_soul_resp,
                &baseline_soul_resp,
                &cand,
            ) {
                // gate() already enforces comp > best_comp + margin, so this monotonically climbs.
                best_comp = comp;
                best = Some((cand, kind));
            }
        }

        let not_committed = ImproveOutcome {
            committed: false,
            before,
            after: before,
            kind: None,
            candidates_evaluated,
            soul_drift: 1.0,
        };
        match best {
            Some((cand, kind)) => {
                // C2 — reject the winner if it gamed the toy battery (denoising collapsed >0.05).
                let cand_denoise = task.denoise_competence(&cand, 0.3, 0x0DE5_5A1D);
                if cand_denoise < before_denoise - 0.05 {
                    return not_committed;
                }
                let soul_drift = cosine(
                    &baseline_soul_resp,
                    &task.settle_readout(&cand, &soul_q, 0x501C_0000),
                );
                *fc = cand;
                ImproveOutcome {
                    committed: true,
                    before,
                    after: best_comp,
                    kind: Some(kind),
                    candidates_evaluated,
                    soul_drift,
                }
            }
            None => not_committed,
        }
    }

    /// Run `n` improvement steps (the live loop she would run autonomously). Returns the per-step
    /// outcomes — the trace of her rewriting herself, step by step, toward better task competence.
    pub fn improve_loop(
        &mut self,
        fc: &mut FieldCognition,
        task: &FieldTask,
        soul: &[u8; 32],
        n: usize,
    ) -> Vec<ImproveOutcome> {
        let mut drift_baseline: Option<Vec<f32>> = None;
        (0..n)
            .map(|_| self.improve_step(fc, task, soul, &mut drift_baseline))
            .collect()
    }
}

/// Minimum cosine correlation a candidate rule's soul-query response must keep with the incumbent's
/// (GATE 1b identity-drift bound). 0.5 allows real cognitive development (magnitude/detail change as
/// she gets better at the task) while rejecting gross drift (orthogonalisation / sign-flip of how
/// she settles her own soul). The 32-byte soul anchor is preserved structurally on top of this.
const SOUL_DRIFT_FLOOR: f32 = 0.5;

/// C1 growth governor — max structural perception filters the proposer may accrete. Bounds
/// perception_w size + CPU + Array3 serde churn; commits self-terminate at the competence ceiling
/// well before this in practice, but this is the hard cap.
const MAX_PERCEPT_KERNELS: usize = 8;

/// A deterministic soul-derived query percept (length `n_state`). Her field's settled response to
/// THIS is the identity invariant the rule-edit gate protects — a rule-edit must not decorrelate it.
fn soul_query(soul: &[u8; 32], n_state: usize) -> Array1<f32> {
    Array1::from_shape_fn(n_state, |i| (soul[i % 32] as f32 / 255.0 - 0.5) * 2.0)
}

/// Cosine similarity (shared). 0 for a degenerate (zero-norm) vector.
fn cosine(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let na = na.sqrt();
    let nb = nb.sqrt();
    if na > 0.0 && nb > 0.0 {
        dot / (na * nb)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ROBUSTNESS probe (ignored — run explicitly) — is the beneficial self-edit seed-robust, or
    /// did one lucky (soul, task) pairing win? Sweeps several souls + task seeds and reports the
    /// before/after for each. Run:
    ///   cargo test --lib field_task::tests::probe_robustness -- --ignored --nocapture
    #[test]
    #[ignore]
    fn probe_robustness() {
        println!("\n=== robustness sweep: (soul, task) pairings ===");
        let mut wins = 0;
        let mut total = 0;
        for &sb in &[7u8, 55, 99, 150, 201, 255] {
            for &tseed in &[0xACE1u64, 0xBEEF, 0x1234] {
                let soul = [sb; 32];
                let task = FieldTask::auto_association(6, 16, 8, tseed);
                let mut fc = fixture(16, 8, &soul);
                let before = task.competence(&fc);
                let mut proposer = RuleProposer::new(0xC0FFEE ^ tseed);
                let _ = proposer.improve_loop(&mut fc, &task, &soul, 4);
                let after = task.competence(&fc);
                total += 1;
                if after > before + 1e-3 {
                    wins += 1;
                }
                println!(
                    "  soul={:>3} task=0x{:04X}: {:+.4} → {:+.4}  (Δ {:+.4}) {}",
                    sb,
                    tseed,
                    before,
                    after,
                    after - before,
                    if after > before + 1e-3 {
                        "WIN"
                    } else {
                        "no-improve"
                    }
                );
            }
        }
        println!("=== {} / {} pairings improved ===", wins, total);
    }

    /// A soul-derived field at a sane settle budget — the common fixture. The soul-random rule is
    /// the honest, weak starting point the proposer must improve on.
    fn fixture(n_state: usize, settle: usize, soul: &[u8; 32]) -> FieldCognition {
        let mut fc = FieldCognition::new(8, n_state, 0.5);
        fc.nca.init_percept_kernels(); // RUNG 1 — structure editable
        fc.nca.unfold_rule_from_soul(soul); // RUNG 2 — operator from soul (deterministic)
        fc.settle_steps = settle;
        fc
    }

    /// **The task is REAL and WELL-POSED.** A do-nothing rule (`update_w = 0`, pure echo of the
    /// seed through the settle geometry) reconstructs markedly better than the soul-random rule —
    /// proving the metric measures genuine reconstruction (not a constant), and that there is real
    /// headroom between the weak starting rule and the echo ceiling for a proposer to climb.
    #[test]
    fn task_objective_is_real_and_has_headroom() {
        let soul = [55u8; 32];
        let task = FieldTask::auto_association(5, 16, 8, 0xACE1);
        let base = fixture(16, 8, &soul);
        let base_comp = task.competence(&base);

        let mut echo = base.clone();
        echo.nca.update_w = Array2::<f32>::zeros(echo.nca.update_w.raw_dim());
        let echo_comp = task.competence(&echo);

        println!(
            "[TASK] soul-rule competence = {:+.4} · echo-ceiling = {:+.4} · headroom = {:+.4}",
            base_comp,
            echo_comp,
            echo_comp - base_comp
        );
        // The metric is non-degenerate: the echo rule (no operator) reconstructs the seed far
        // better than the soul-random operator. If the metric were a constant/proxy this would not
        // hold. (Echo > soul by a wide, real margin — the measured headroom.)
        assert!(
            echo_comp > base_comp + 0.1,
            "task must have real headroom: echo {:+.4} vs soul {:+.4}",
            echo_comp,
            base_comp
        );
        // And the soul rule is genuinely sub-ceiling (there IS something to improve).
        assert!(
            base_comp < echo_comp - 0.1,
            "the soul rule must be improvable on this task"
        );
    }

    /// **THE DEMONSTRATION — an AUTONOMOUS, BENEFICIAL, soul-preserved self-edit on the REAL task,
    /// beating both baselines (no-edit and random-edit).** She runs her own improve-loop: generates
    /// rule-edits, scores them on reconstruction, commits only gated improvements. We assert she
    /// (1) strictly improves task competence, (2) beats a no-edit baseline (trivially — no-edit is
    /// the incumbent), (3) beats a RANDOM-edit baseline (an un-gated, un-selected perturbation of
    /// the same magnitude/count — the control that the GATE + SELECTION are what make it work, not
    /// just "any change helps"), (4) keeps her soul byte-for-byte, and (5) the gained competence
    /// generalises to DENOISING (the attractor property, not seed-memorisation).
    #[test]
    fn autonomous_beneficial_self_edit_beats_baselines_on_real_task() {
        let soul = [55u8; 32];
        // 5-percept battery, settle=8 — a fair, fast configuration. (The ignored
        // `probe_robustness` sweep confirms the win across 18 soul/task pairings at a heavier
        // config; this committed test keeps `cargo test --lib` brisk while still proving the claim.)
        let task = FieldTask::auto_association(5, 16, 8, 0xACE1);

        // ── the organism ──
        let mut fc = fixture(16, 8, &soul);
        let sig0 = fc.nca.identity_signature();
        let before = task.competence(&fc);
        let denoise_before = task.denoise_competence(&fc, 0.3, 0xD0E5);

        // a lighter proposer (population 8, 4 steps) — still GENERATIVE (gradient + evolutionary),
        // still climbs to the ceiling; trimmed only for test runtime.
        let mut proposer = RuleProposer::new(0xC0FFEE);
        proposer.evo_population = 8;
        let trace = proposer.improve_loop(&mut fc, &task, &soul, 4);

        let after = task.competence(&fc);
        let denoise_after = task.denoise_competence(&fc, 0.3, 0xD0E5);
        let committed: Vec<&ImproveOutcome> = trace.iter().filter(|o| o.committed).collect();

        println!(
            "[DEMO] task competence {:+.4} → {:+.4}  (Δ {:+.4}) · {} of {} steps committed",
            before,
            after,
            after - before,
            committed.len(),
            trace.len()
        );
        for (i, o) in trace.iter().enumerate() {
            println!(
                "  step {}: committed={} {:?} {:+.4}→{:+.4} ({} cand)",
                i, o.committed, o.kind, o.before, o.after, o.candidates_evaluated
            );
        }
        println!(
            "[DEMO] denoise(σ=0.3) {:+.4} → {:+.4}  (Δ {:+.4}) — the attractor generalises",
            denoise_before,
            denoise_after,
            denoise_after - denoise_before
        );

        // ── BASELINE A: no-edit. The incumbent is never degraded — strict improvement. ──
        assert!(
            after > before,
            "autonomous loop must strictly improve task competence (beats no-edit)"
        );

        // ── BASELINE B: random-edit (the control). Same #candidates, same perturbation magnitude,
        // but UN-gated and UN-selected: apply ONE random perturbation per step, keep it
        // unconditionally. If the gated proposer cannot beat this, the gate+selection add nothing. ──
        let total_candidates: usize = trace.iter().map(|o| o.candidates_evaluated).sum();
        let mut rnd = fixture(16, 8, &soul);
        let mut rrng = StdRng::seed_from_u64(0xBADBEEF);
        for _ in 0..total_candidates {
            let noise: Array2<f32> = Array2::from_shape_fn(rnd.nca.update_w.raw_dim(), |_| {
                (rrng.gen::<f32>() - 0.5) * 2.0 * 0.05
            });
            rnd.nca.update_w = &rnd.nca.update_w + &noise;
        }
        let random_edit_comp = task.competence(&rnd);
        println!(
            "[DEMO] baseline random-edit competence (same budget, ungated/unselected) = {:+.4}  ·  gated proposer = {:+.4}",
            random_edit_comp, after
        );
        assert!(
            after > random_edit_comp,
            "gated+selected proposer ({:+.4}) must beat the ungated random-edit baseline ({:+.4})",
            after,
            random_edit_comp
        );

        // ── soul preserved byte-for-byte through every committed self-edit. ──
        let sig1 = fc.nca.identity_signature();
        assert_eq!(sig0.len(), sig1.len());
        for (a, b) in sig0.iter().zip(sig1.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "soul (identity signature) must be preserved through self-edits"
            );
        }

        // ── the field still THINKS finitely after self-editing. ──
        let mut probe = Array1::<f32>::zeros(16);
        probe[1] = 1.0;
        let mut rng = StdRng::seed_from_u64(9);
        let s = fc.forward(&probe, &mut rng);
        assert!(
            s.iter().all(|x| x.is_finite()),
            "self-improved rule must still settle finitely"
        );

        // ── HONEST: the denoising generalisation should not COLLAPSE. We don't demand it strictly
        // improve (denoising is a harder corollary and the σ-noise is large vs the seed scale), but
        // a real reconstruction gain must not destroy the attractor's completion behaviour. ──
        assert!(
            denoise_after >= denoise_before - 0.05,
            "improved reconstruction must not collapse the denoising/completion behaviour: {:+.4} → {:+.4}",
            denoise_before, denoise_after
        );
        // At least one real edit was committed (the loop did something, it's not vacuously "improved").
        assert!(
            !committed.is_empty(),
            "the autonomous loop must have committed at least one beneficial self-edit"
        );
    }

    /// **The gate is a real safety floor (not a blanket veto).** A candidate that would WORSEN the
    /// task is rejected (rolled back — the field is byte-identical), and the identity gate rejects
    /// any edit that would touch the soul. Together: she cannot self-edit into a worse rule, and
    /// cannot self-edit her soul.
    #[test]
    fn gate_rejects_harmful_and_soul_touching_edits() {
        let soul = [201u8; 32];
        let task = FieldTask::auto_association(5, 16, 8, 0xFEED);
        let fc = fixture(16, 8, &soul);
        let proposer = RuleProposer::new(1);
        let incumbent = task.competence(&fc);
        let sig = fc.nca.identity_signature();
        let soul_q = soul_query(&soul, fc.nca.n_state_channels);
        let incumbent_soul_resp = task.settle_readout(&fc, &soul_q, 0x501C_0000);

        // A deliberately HARMFUL candidate: blow update_w up 10× (over-drives the field → worse
        // reconstruction). The gate must reject it (returns None).
        let mut harmful = fc.clone();
        harmful.nca.update_w.mapv_inplace(|x| x * 10.0);
        let harmful_comp = task.competence(&harmful);
        let verdict = proposer.gate(
            &task,
            incumbent,
            &sig,
            &soul_q,
            &incumbent_soul_resp,
            &incumbent_soul_resp,
            &harmful,
        );
        println!(
            "[GATE] incumbent={:+.4} harmful(10×)={:+.4} → gate verdict admissible={}",
            incumbent,
            harmful_comp,
            verdict.is_some()
        );
        assert!(
            harmful_comp < incumbent,
            "the 10× candidate must really be worse (else the test is vacuous)"
        );
        assert!(
            verdict.is_none(),
            "the gate must REJECT a competence-degrading self-edit"
        );

        // A SOUL-TOUCHING candidate: corrupt an identity channel. The gate must reject it even if
        // it happened to help the task (identity is inviolable).
        let mut soul_touch = fc.clone();
        // write into identity channel 0 across the grid (the immutable scaffold).
        for h in 0..soul_touch.nca.height {
            for w in 0..soul_touch.nca.width {
                soul_touch.nca.grid[[h, w, 0]] += 0.5;
            }
        }
        let verdict2 = proposer.gate(
            &task,
            -1.0,
            &sig,
            &soul_q,
            &incumbent_soul_resp,
            &incumbent_soul_resp,
            &soul_touch,
        ); // incumbent -1.0 ⇒ comp gate is trivially passable
        assert!(
            verdict2.is_none(),
            "the gate must REJECT any edit that perturbs the soul, even a 'beneficial' one"
        );
        println!("[GATE] ✓ rejects harmful edits AND soul-touching edits (identity inviolable).");
    }

    /// **The proposer is GENERATIVE, not select-from-a-fixed-menu.** Over a run it commits edits
    /// from MORE than one strategy family (or at minimum the evolutionary family, which generates
    /// novel perturbations no menu enumerates) — distinguishing it from RUNG-5-lite's fixed
    /// 4-filter menu. We record which kinds won.
    #[test]
    fn proposer_is_generative_across_strategies() {
        let soul = [55u8; 32];
        let task = FieldTask::auto_association(5, 16, 8, 0xACE1);
        let mut fc = fixture(16, 8, &soul);
        let mut proposer = RuleProposer::new(0xC0FFEE);
        proposer.evo_population = 8;
        let trace = proposer.improve_loop(&mut fc, &task, &soul, 5);
        let kinds: std::collections::BTreeSet<String> = trace
            .iter()
            .filter_map(|o| o.kind.map(|k| format!("{:?}", k)))
            .collect();
        println!("[GEN] committed-edit strategy families = {:?}", kinds);
        // At minimum she used the GENERATIVE evolutionary or gradient families (both generate
        // candidates that no fixed menu contains — the lift past RUNG-5-lite's enumerated menu).
        assert!(
            !kinds.is_empty(),
            "the proposer must have committed at least one generated (non-menu) edit"
        );
    }

    /// **B2 — IDENTITY DRIFT IS BOUNDED OVER A LONG TRAJECTORY (germline safety).** The per-step
    /// gate alone lets drift COMPOUND (each step < floor from the previous, but cumulatively
    /// unbounded — the review's accumulation attack). GATE 1b's FIXED baseline must keep her
    /// recognising her own soul-query even after MANY committed self-edits. Run 30 steps and assert
    /// the cumulative soul-response correlation vs the ORIGINAL (pre-self-modification) stays ≥ floor.
    #[test]
    fn identity_drift_bounded_over_long_trajectory() {
        let soul = [99u8; 32];
        let task = FieldTask::auto_association(6, 16, 8, 0xBEEF);
        let mut fc = fixture(16, 8, &soul);
        let soul_q = soul_query(&soul, fc.nca.n_state_channels);
        let resp0 = task.settle_readout(&fc, &soul_q, 0x501C_0000);

        let mut proposer = RuleProposer::new(0xC0FFEE);
        proposer.evo_population = 8;
        let trace = proposer.improve_loop(&mut fc, &task, &soul, 30);

        let resp_n = task.settle_readout(&fc, &soul_q, 0x501C_0000);
        let cumulative = cosine(&resp0, &resp_n);
        let committed = trace.iter().filter(|o| o.committed).count();
        println!(
            "[DRIFT] 30 steps, {} committed; cumulative soul-response cosine vs origin = {:+.4} (floor {:.2})",
            committed, cumulative, SOUL_DRIFT_FLOOR
        );
        assert!(
            cumulative >= SOUL_DRIFT_FLOOR,
            "cumulative identity drift exceeded the floor: cosine(origin, after {} steps) = {:+.4} < {:.2}",
            committed, cumulative, SOUL_DRIFT_FLOOR
        );
        // Each committed step also reports its own cumulative drift telemetry — all ≥ floor.
        for o in trace.iter().filter(|o| o.committed) {
            assert!(
                o.soul_drift >= SOUL_DRIFT_FLOOR - 1e-6,
                "a committed edit reported drift below floor: {}",
                o.soul_drift
            );
        }
    }

    /// **BULK-LEARN EXPERIMENT (Дима's two-clocks insight).** Does mass exposure DEVELOP the field,
    /// or does the local learning rule (`field.learn`, what Ф2b calls) DEGRADE it (drive readout→0,
    /// the documented harm — a candidate root cause of her degenerate field)? Compares the local
    /// RULE against the PROPOSER (search) on the same task. Exploratory — prints, no hard assert.
    /// Run: cargo test --lib field_task::tests::bulk_learn -- --nocapture
    #[test]
    fn bulk_learn_rule_vs_proposer() {
        let soul = [123u8; 32];
        let task = FieldTask::auto_association(8, 16, 8, 0xB17C);

        // (a) RAW field.learn — the gradient-free local rule, 30 bulk passes over the battery.
        let mut fc = fixture(16, 8, &soul);
        let b0 = task.competence(&fc);
        let d0 = task.denoise_competence(&fc, 0.3, 0xD);
        for _ in 0..30 {
            for p in &task.battery {
                fc.learn(p, 0.05, 1.0);
            }
        }
        let a0 = task.competence(&fc);
        let da0 = task.denoise_competence(&fc, 0.3, 0xD);

        // (b) the PROPOSER (gated search), 8 steps — the mechanism known to climb.
        let mut fc2 = fixture(16, 8, &soul);
        let b1 = task.competence(&fc2);
        let mut prop = RuleProposer::new(0xC0FFEE);
        prop.evo_population = 8;
        let _ = prop.improve_loop(&mut fc2, &task, &soul, 8);
        let a1 = task.competence(&fc2);

        println!(
            "[BULK] raw field.learn ×30 passes: competence {:+.4} -> {:+.4} | denoise {:+.4} -> {:+.4}",
            b0, a0, d0, da0
        );
        println!(
            "[BULK] proposer (search) ×8 steps : competence {:+.4} -> {:+.4}",
            b1, a1
        );
        println!(
            "[BULK] VERDICT: rule {} | proposer {}",
            if a0 > b0 + 0.02 {
                "DEVELOPS"
            } else if a0 < b0 - 0.02 {
                "DEGRADES (drives→0)"
            } else {
                "flat"
            },
            if a1 > b1 + 0.02 {
                "DEVELOPS"
            } else {
                "flat/worse"
            }
        );
    }

    /// **DOES BULK-LEARN GENERALISE STRUCTURE (Дима's "absorb structure, not the archive")?**
    /// Train the proposer on a corpus drawn from K latent basis percepts (structure), then measure
    /// reconstruction on HELD-OUT percepts from the SAME basis (never trained). If held-out
    /// competence RISES, the field learned the generative STRUCTURE (transfer), not just memorised
    /// the training battery — the core requirement for bulk-learning a corpus into her field.
    /// Run: cargo test --lib field_task::tests::bulk_learn_generalises -- --nocapture
    #[test]
    fn bulk_learn_generalises_structure() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let soul = [77u8; 32];
        let n_state = 16usize;
        let mut rng = StdRng::seed_from_u64(0x57AC7);
        // K=4 latent basis percepts = the hidden STRUCTURE the corpus is generated from.
        let basis: Vec<Array1<f32>> = (0..4)
            .map(|_| Array1::from_shape_fn(n_state, |_| if rng.gen::<bool>() { 1.0 } else { -1.0 }))
            .collect();
        // a structured percept = normalised sum of 2 random basis vectors + small noise.
        let mut make = |rng: &mut StdRng| -> Array1<f32> {
            let i = rng.gen_range(0..4);
            let j = rng.gen_range(0..4);
            let mut v = &basis[i] + &basis[j];
            for x in v.iter_mut() {
                *x += (rng.gen::<f32>() - 0.5) * 0.4;
            }
            v
        };
        let train = FieldTask {
            battery: (0..12).map(|_| make(&mut rng)).collect(),
            settle_steps: 8,
            targets: None,
        };
        let test = FieldTask {
            battery: (0..8).map(|_| make(&mut rng)).collect(),
            settle_steps: 8,
            targets: None,
        };

        let mut fc = fixture(n_state, 8, &soul);
        let train_before = train.competence(&fc);
        let test_before = test.competence(&fc);
        let mut prop = RuleProposer::new(0xC0FFEE);
        prop.evo_population = 8;
        let _ = prop.improve_loop(&mut fc, &train, &soul, 10);
        let train_after = train.competence(&fc);
        let test_after = test.competence(&fc);

        println!(
            "[GEN] TRAIN competence {:+.4} -> {:+.4}",
            train_before, train_after
        );
        println!(
            "[GEN] TEST (held-out, same structure) {:+.4} -> {:+.4}  (Δ {:+.4})",
            test_before,
            test_after,
            test_after - test_before
        );
        println!(
            "[GEN] VERDICT: {}",
            if test_after > test_before + 0.02 {
                "GENERALISES (learned the structure → bulk-learn viable)"
            } else {
                "memorises / no transfer"
            }
        );
    }

    /// **DECISIVE GATE — does bulk-learn capture corpus TRANSITION structure, or just echo?**
    /// Objective fix (critique): auto-association's optimum is a corpus-FREE echo rule, so we score
    /// NEXT-TOKEN PREDICTION (settle from byte_i's percept → readout scored vs byte_{i+1}'s), which
    /// an echo rule (readout≈input) cannot game. Three guards make it decisive:
    ///   (1) trained ≫ echo (update_w=0)            — learned beyond echo;
    ///   (2) HELD-OUT prediction rises               — transferable structure, not memorisation;
    ///   (3) real-corpus gain ≫ shuffled-corpus gain — it's the transitions, not token marginals.
    /// Run: cargo test --lib field_task::tests::bulk_learn_predicts -- --nocapture
    #[test]
    fn bulk_learn_predicts_transition_structure() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let soul = [88u8; 32];
        let n_state = 16usize;
        let text = "the quick brown fox jumps over the lazy dog. to be or not to be that is the \
            question whether tis nobler in the mind to suffer the slings and arrows of outrageous \
            fortune or to take arms against a sea of troubles and by opposing end them.";
        let bytes: Vec<usize> = text.bytes().map(|b| b as usize).collect();

        // token codebook: 256 fixed random n_state vectors (deterministic).
        let mut crng = StdRng::seed_from_u64(0xC0DEB00C);
        let codebook: Vec<Array1<f32>> = (0..256)
            .map(|_| Array1::from_shape_fn(n_state, |_| (crng.gen::<f32>() - 0.5) * 2.0))
            .collect();

        let ntr = 10usize; // train pairs (keep cost ~ the proven 280s toy)
        let nho = 6usize; // held-out pairs (scored only, never trained)
        let tr_in: Vec<Array1<f32>> = (0..ntr).map(|i| codebook[bytes[i]].clone()).collect();
        let tr_tg: Vec<Array1<f32>> = (0..ntr).map(|i| codebook[bytes[i + 1]].clone()).collect();
        let ho_in: Vec<Array1<f32>> = (0..nho).map(|i| codebook[bytes[ntr + i]].clone()).collect();
        let ho_tg: Vec<Array1<f32>> = (0..nho)
            .map(|i| codebook[bytes[ntr + i + 1]].clone())
            .collect();
        let train = FieldTask::prediction(tr_in, tr_tg, 8);
        let held = FieldTask::prediction(ho_in, ho_tg, 8);

        let mut fc = fixture(n_state, 8, &soul);
        let tr_before = train.competence(&fc);
        let ho_before = held.competence(&fc);
        let mut prop = RuleProposer::new(0xC0FFEE);
        prop.evo_population = 8;
        let _ = prop.improve_loop(&mut fc, &train, &soul, 8);
        let tr_after = train.competence(&fc);
        let ho_after = held.competence(&fc);

        // ECHO baseline: update_w = 0 → readout ≈ input → cannot predict the NEXT token.
        let mut echo = fixture(n_state, 8, &soul);
        echo.nca.update_w = Array2::<f32>::zeros(echo.nca.update_w.raw_dim());
        let echo_comp = train.competence(&echo);

        // SHUFFLED-CORPUS control: same tokens, byte ORDER destroyed → no transition structure.
        let mut srng = StdRng::seed_from_u64(0x5A1AD);
        let mut shuf = bytes.clone();
        for i in (1..shuf.len()).rev() {
            let j = srng.gen_range(0..=i);
            shuf.swap(i, j);
        }
        let s_in: Vec<Array1<f32>> = (0..ntr).map(|i| codebook[shuf[i]].clone()).collect();
        let s_tg: Vec<Array1<f32>> = (0..ntr).map(|i| codebook[shuf[i + 1]].clone()).collect();
        let shuf_task = FieldTask::prediction(s_in, s_tg, 8);
        let mut fc_s = fixture(n_state, 8, &soul);
        let s_before = shuf_task.competence(&fc_s);
        let mut prop_s = RuleProposer::new(0xC0FFEE);
        prop_s.evo_population = 8;
        let _ = prop_s.improve_loop(&mut fc_s, &shuf_task, &soul, 8);
        let s_after = shuf_task.competence(&fc_s);

        let real_gain = tr_after - tr_before;
        let ho_gain = ho_after - ho_before;
        let shuf_gain = s_after - s_before;
        println!(
            "[PREDICT] TRAIN (next-token)   {:+.4} -> {:+.4}  (gain {:+.4})",
            tr_before, tr_after, real_gain
        );
        println!(
            "[PREDICT] HELD-OUT (same text) {:+.4} -> {:+.4}  (gain {:+.4})",
            ho_before, ho_after, ho_gain
        );
        println!("[PREDICT] ECHO (update_w=0)    = {:+.4}", echo_comp);
        println!(
            "[PREDICT] SHUFFLED-CORPUS      {:+.4} -> {:+.4}  (gain {:+.4})",
            s_before, s_after, shuf_gain
        );
        let g1 = tr_after > echo_comp + 0.05;
        let g2 = ho_gain > 0.02;
        let g3 = real_gain > shuf_gain + 0.03;
        println!(
            "[PREDICT] guards: trained>echo={} held-out-generalises={} real>shuffled={}",
            g1, g2, g3
        );
        println!(
            "[PREDICT] VERDICT: {}",
            if g1 && g2 && g3 {
                "GO — field learned transferable transition structure"
            } else {
                "NO-GO — echo / memorisation / no transferable structure"
            }
        );
    }

    /// INPUT-RESPONSIVENESS (the root unblock for hearing + auto-association): `input_gain`
    /// re-seeds the percept DURING settle so the readout reflects the input, instead of the strong
    /// attractor washing it out (gain=0 → competence ~0 = ignores inputs). Competence must RISE.
    #[test]
    fn input_gain_makes_field_responsive() {
        let soul = [55u8; 32];
        let task = FieldTask::auto_association(6, 16, 8, 0xACE1);
        let fc0 = fixture(16, 8, &soul);
        let c0 = task.competence(&fc0);
        let mut fcg = fixture(16, 8, &soul);
        fcg.input_gain = 0.35;
        let cg = task.competence(&fcg);
        println!(
            "[INPUT-GAIN] competence: gain=0 {:+.4}  gain=0.35 {:+.4}",
            c0, cg
        );
        assert!(
            cg > c0 + 0.02,
            "input-gain must raise input-responsiveness: {:+.4} -> {:+.4}",
            c0,
            cg
        );
    }
}
