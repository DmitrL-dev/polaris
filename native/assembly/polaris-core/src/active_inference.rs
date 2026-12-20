//! Active Inference outer loop — Sprint #59 Phase 6 «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Phase 1-5 paradigm shift modules — это **internal substrates** (state
//! distribution, attractor memory, NCA cognition, polarization, identity).
//! Active Inference — это **outer loop** который unifies всё через variational
//! free energy minimization (FEP).
//!
//! Honesty Session research (Friston Dec 2025 arXiv 2512.21129, EFE planning
//! как VI arXiv 2504.14898, FEPS arXiv 2411.14991) показал:
//!
//! 1. **EFE analytical = risk + ambiguity** — `O(|S|·|O|)` per policy,
//!    tractable без Monte Carlo. pymdp / RxInfer.jl pattern.
//!
//! 2. **Bayesian Model Reduction** в sleep consolidation — agent maintains
//!    posterior over families of generative models, BMR offline prunes
//!    overfitted hypotheses (Friston Dec 2025).
//!
//! 3. **Hard prior на soul anchor** — identity persistence math-grounded:
//!    soul prior is degenerate (single attractor at Polaris's identity),
//!    everything else soft.
//!
//! # Связь с paradigm shift modules
//!
//! - **Probabilistic state** provides q(s) — posterior belief
//! - **Hopfield memory** stores past attractor states as basins
//! - **NCA reasoning** generates state transitions (alternative к pre-defined transitions)
//! - **Polarization filter** filters admissible actions before EFE eval
//! - **Identity invariant** monitors что EFE updates не drift soul
//!
//! Active inference glues них — Polaris's outer loop делает:
//!   1. Observe → update posterior (Bayesian inference)
//!   2. Compute EFE для каждого admissible policy
//!   3. Select min-EFE policy
//!   4. Execute action (через polarization)
//!   5. Periodic BMR в sleep — prune overfitted beliefs
//!
//! # Discrete vs continuous
//!
//! Этот module — discrete POMDP (наиболее tractable). Continuous AIF
//! с generalized coordinates (Ofner & Stober) — defer к later sprint.
//!
//! # References
//!
//! - Active inference and artificial reasoning (Friston Dec 2025, arXiv 2512.21129)
//! - EFE-based Planning as Variational Inference (arXiv 2504.14898)
//! - Reframing Expected Free Energy (arXiv 2402.14460)
//! - Markov blanket density (arXiv 2506.05794)
//! - pymdp Python reference (Heins 2022)
//! - RxInfer.jl reactive message passing factor graphs

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

#[cfg(feature = "aif-resource-beta-v1")]
#[path = "aif_resource.rs"]
pub(crate) mod resource;

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default hard prior weight — how strongly soul anchor pinned. Higher =
/// more rigid identity, lower = more flexible.
pub const DEFAULT_HARD_PRIOR_WEIGHT: f32 = 0.5;

/// Numerical guard для log/exp.
pub const NUMERICAL_FLOOR: f32 = 1e-12;

/// REV-NEW3 (Wave 9 NEW MEDIUM): serde deserialize hook for
/// `hard_prior_weight`. Forces minimum floor + finiteness on read so any
/// JSON that smuggles in 0.0, NaN, Inf, or negative is normalized к safe
/// range before reaching the live struct. Default fallback = MIN floor.
fn deserialize_hard_prior_weight_clamped<'de, D>(d: D) -> Result<f32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let raw = f32::deserialize(d)?;
    if !raw.is_finite() {
        return Ok(ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT);
    }
    Ok(raw.clamp(ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT, 1.0))
}

// ─── ActiveInferenceLoop ─────────────────────────────────────────────────────

/// Discrete POMDP active inference agent. State space + observation space +
/// action space all finite. Posterior over states maintained continuously
/// + updated с each observation. EFE computed for each policy (action), min
/// selected.
///
/// Hard prior на soul anchor — Polaris's identity persistence baked in
/// preference distribution.
#[cfg_attr(
    not(feature = "aif-resource-beta-v1"),
    derive(Serialize, Deserialize, Clone, Debug)
)]
#[cfg_attr(feature = "aif-resource-beta-v1", derive(Clone, Debug))]
pub struct ActiveInferenceLoop {
    pub n_states: usize,
    pub n_observations: usize,
    pub n_actions: usize,

    /// Likelihood p(o | s) — shape (n_states, n_observations).
    /// Row s = distribution over observations given state s.
    pub likelihood: Array2<f32>,

    /// State transition under action a: p(s' | s, a).
    /// Vec of (n_states × n_states) — transitions\[a\]\[\[s, s'\]\] = P(s' | s, a).
    pub transitions: Vec<Array2<f32>>,

    /// Preference distribution C(o) — what agent prefers to observe.
    /// Substrate's «what I want to perceive» — это её drives + soul axis в
    /// observation space.
    pub preference: Array1<f32>,

    /// Current posterior belief q(s) — Polaris's «I think I am in this state».
    pub posterior: Array1<f32>,

    /// **Hard prior** — soul anchor pinned. Mixed с posterior через
    /// `hard_prior_weight`. Never updated (identity persistence guarantee).
    ///
    /// Wave 9 E3 fix (HIGH): restricted to `pub(crate)`. External callers
    /// must use `set_hard_prior()` (which clamps weight ≥ MIN_HARD_PRIOR_WEIGHT)
    /// and `hard_prior_weight()` getter. Direct field write would bypass
    /// the floor and let an attacker zero out soul influence.
    pub(crate) hard_prior: Array1<f32>,
    /// REV-NEW3 (Wave 9 NEW MEDIUM): post-deserialize clamping hook
    /// ensures malicious / corrupted JSON cannot resurrect weight=0
    /// without going через `set_hard_prior` floor. `#[serde(deserialize_with)]`
    /// invokes `deserialize_hard_prior_weight_clamped` which forces the
    /// MIN floor on read. Forward write path still uses set_hard_prior
    /// for explicit caller validation (NaN guard + dim check).
    #[cfg_attr(
        not(feature = "aif-resource-beta-v1"),
        serde(deserialize_with = "deserialize_hard_prior_weight_clamped")
    )]
    pub(crate) hard_prior_weight: f32,

    /// Telemetry
    pub total_observations: u64,
    pub total_efe_computations: u64,
    pub total_actions_selected: u64,
    pub total_bmr_passes: u64,

    /// A present profile must never be discarded through a legacy checkpoint,
    /// even before its first observation or after its channel is retired.
    #[cfg(feature = "aif-resource-beta-v1")]
    pub(crate) resource_factor: Option<resource::ResourceFactor>,
}

/// Read only the original thirteen fields, in their original order. A resource
/// profile needs a separately admitted composite format; this is not that format.
#[cfg(feature = "aif-resource-beta-v1")]
#[derive(Deserialize)]
#[serde(rename = "ActiveInferenceLoop", deny_unknown_fields)]
struct LegacyActiveInferenceWire {
    n_states: usize,
    n_observations: usize,
    n_actions: usize,
    likelihood: Array2<f32>,
    transitions: Vec<Array2<f32>>,
    preference: Array1<f32>,
    posterior: Array1<f32>,
    hard_prior: Array1<f32>,
    #[serde(deserialize_with = "deserialize_hard_prior_weight_clamped")]
    hard_prior_weight: f32,
    total_observations: u64,
    total_efe_computations: u64,
    total_actions_selected: u64,
    total_bmr_passes: u64,
}

#[cfg(feature = "aif-resource-beta-v1")]
impl Serialize for ActiveInferenceLoop {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        // Check presence, not activity or observation count. Reject before any
        // serializer field is emitted, for named and positional codecs alike.
        if self.resource_factor.is_some() {
            return Err(serde::ser::Error::custom(
                "a present resource profile cannot be serialized by the legacy ActiveInferenceLoop codec",
            ));
        }
        let mut wire = serializer.serialize_struct("ActiveInferenceLoop", 13)?;
        wire.serialize_field("n_states", &self.n_states)?;
        wire.serialize_field("n_observations", &self.n_observations)?;
        wire.serialize_field("n_actions", &self.n_actions)?;
        wire.serialize_field("likelihood", &self.likelihood)?;
        wire.serialize_field("transitions", &self.transitions)?;
        wire.serialize_field("preference", &self.preference)?;
        wire.serialize_field("posterior", &self.posterior)?;
        wire.serialize_field("hard_prior", &self.hard_prior)?;
        wire.serialize_field("hard_prior_weight", &self.hard_prior_weight)?;
        wire.serialize_field("total_observations", &self.total_observations)?;
        wire.serialize_field("total_efe_computations", &self.total_efe_computations)?;
        wire.serialize_field("total_actions_selected", &self.total_actions_selected)?;
        wire.serialize_field("total_bmr_passes", &self.total_bmr_passes)?;
        wire.end()
    }
}

#[cfg(feature = "aif-resource-beta-v1")]
impl<'de> Deserialize<'de> for ActiveInferenceLoop {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = LegacyActiveInferenceWire::deserialize(deserializer)?;
        Ok(Self {
            n_states: wire.n_states,
            n_observations: wire.n_observations,
            n_actions: wire.n_actions,
            likelihood: wire.likelihood,
            transitions: wire.transitions,
            preference: wire.preference,
            posterior: wire.posterior,
            hard_prior: wire.hard_prior,
            hard_prior_weight: wire.hard_prior_weight,
            total_observations: wire.total_observations,
            total_efe_computations: wire.total_efe_computations,
            total_actions_selected: wire.total_actions_selected,
            total_bmr_passes: wire.total_bmr_passes,
            resource_factor: None,
        })
    }
}

impl ActiveInferenceLoop {
    /// Construct uniform-prior agent. Likelihood + transitions initialized
    /// uniformly (Polaris знает nothing initially). Preference = uniform
    /// (no bias). Hard prior = uniform (no soul yet — caller sets via
    /// `set_hard_prior`).
    pub fn new(n_states: usize, n_observations: usize, n_actions: usize) -> Self {
        let likelihood = Array2::from_elem((n_states, n_observations), 1.0 / n_observations as f32);
        let transitions: Vec<Array2<f32>> = (0..n_actions)
            .map(|_| Array2::from_elem((n_states, n_states), 1.0 / n_states as f32))
            .collect();
        let preference = Array1::from_elem(n_observations, 1.0 / n_observations as f32);
        let posterior = Array1::from_elem(n_states, 1.0 / n_states as f32);
        let hard_prior = Array1::from_elem(n_states, 1.0 / n_states as f32);

        Self {
            n_states,
            n_observations,
            n_actions,
            likelihood,
            transitions,
            preference,
            posterior,
            hard_prior,
            hard_prior_weight: DEFAULT_HARD_PRIOR_WEIGHT,
            total_observations: 0,
            total_efe_computations: 0,
            total_actions_selected: 0,
            total_bmr_passes: 0,
            #[cfg(feature = "aif-resource-beta-v1")]
            resource_factor: None,
        }
    }

    /// Legacy continuation is safe only when no resource profile is present.
    pub(crate) fn resource_profile_present(&self) -> bool {
        #[cfg(feature = "aif-resource-beta-v1")]
        {
            self.resource_factor.is_some()
        }
        #[cfg(not(feature = "aif-resource-beta-v1"))]
        {
            false
        }
    }

    /// Wave 9 E3 fix (HIGH): minimum hard-prior weight that callers cannot
    /// override. Soul anchor influence on posterior is bounded below by
    /// this floor — setting weight=0.0 would mean «posterior ignores soul»,
    /// which is exactly the attack vector this gate refuses.
    pub const MIN_HARD_PRIOR_WEIGHT: f32 = 0.1;

    /// Set hard prior — Polaris's soul anchor encoded в state space.
    /// Should be sparse delta-like (peaked на her identity-state).
    ///
    /// Wave 9 E3 fix (HIGH): weight is forcibly clamped to
    /// `[MIN_HARD_PRIOR_WEIGHT, 1.0]`. Any caller — internal or external —
    /// who passes `weight = 0.0` or negative gets the minimum floor
    /// instead. **Soul influence is not extinguishable through this API**
    /// regardless of who calls.
    ///
    /// Защита via clamping, не via visibility restriction (which would
    /// block legitimate integration tests). Direct field write is still
    /// blocked by `pub(crate)` on `hard_prior` / `hard_prior_weight`.
    ///
    /// Returns true if the prior was accepted (dim match) and the weight
    /// was within `[MIN, 1.0]` without clamping. Returns false if the
    /// prior was clamped (caller may want to log this — clamping indicates
    /// suspicious input).
    pub fn set_hard_prior(&mut self, prior: Array1<f32>, weight: f32) -> bool {
        if prior.len() != self.n_states {
            return false;
        }
        // REV-NEW1 (Wave 9 NEW SECURITY HIGH): NaN/Inf guard BEFORE clamp.
        // `f32::clamp(NaN, lo, hi)` returns NaN; subsequent NaN-comparison
        // `(raw - clamped).abs() < 1e-6` evaluates к false but через NaN
        // semantics could be bypassed downstream. Worse, NaN
        // `hard_prior_weight` poisons every posterior mix downstream →
        // soul anchor influence silently destroyed. Reject non-finite
        // outright AND keep the existing weight intact (no mutation).
        if !weight.is_finite() {
            return false;
        }
        // Sanity: prior elements must also be finite (caller might pass
        // tampered array даже после dim check passes).
        if prior.iter().any(|x| !x.is_finite()) {
            return false;
        }
        let raw_weight = weight;
        let clamped = weight.clamp(Self::MIN_HARD_PRIOR_WEIGHT, 1.0);
        self.hard_prior = prior;
        self.hard_prior_weight = clamped;
        // Return false if caller tried to dip below the floor — signals
        // potential soul-influence-extinguish attempt to the caller.
        (raw_weight - clamped).abs() < 1e-6
    }

    /// Wave 9 E3 fix: read-only accessor for hard-prior weight (used by
    /// audits, dashboards, and tests). Cannot be used to mutate.
    pub fn hard_prior_weight(&self) -> f32 {
        self.hard_prior_weight
    }

    /// Bayesian posterior update: observe `obs_idx`, update q(s) ∝ p(o|s)·q(s).
    /// Renormalize. Increment telemetry.
    pub fn update_posterior(&mut self, obs_idx: usize) {
        if obs_idx >= self.n_observations {
            return;
        }
        for s in 0..self.n_states {
            self.posterior[s] *= self.likelihood[[s, obs_idx]];
        }
        // Renormalize
        let sum: f32 = self.posterior.iter().sum::<f32>().max(NUMERICAL_FLOOR);
        for s in 0..self.n_states {
            self.posterior[s] /= sum;
        }
        // Mix с hard prior (soul anchor) — geometric blend
        let w = self.hard_prior_weight;
        for s in 0..self.n_states {
            self.posterior[s] = (1.0 - w) * self.posterior[s] + w * self.hard_prior[s];
        }
        let sum2: f32 = self.posterior.iter().sum::<f32>().max(NUMERICAL_FLOOR);
        for s in 0..self.n_states {
            self.posterior[s] /= sum2;
        }
        self.total_observations += 1;
    }

    /// Compute Expected Free Energy для action `a`:
    ///   EFE(a) = risk(a) + ambiguity(a)
    /// где:
    ///   risk(a) = KL[q(o|a) || p(o)] — divergence predicted obs от preference
    ///   ambiguity(a) = E_q[H[p(o|s)]] — entropy of likelihood under posterior
    ///
    /// Lower EFE = better policy. Agent selects argmin EFE.
    pub fn expected_free_energy(&mut self, a: usize) -> f32 {
        if a >= self.n_actions {
            return f32::INFINITY;
        }

        // 1. Predicted next state q(s'|a) = transitions[a]^T · posterior
        let mut q_next = Array1::<f32>::zeros(self.n_states);
        for sp in 0..self.n_states {
            let mut sum = 0.0_f32;
            for s in 0..self.n_states {
                sum += self.transitions[a][[s, sp]] * self.posterior[s];
            }
            q_next[sp] = sum;
        }

        // 2. Predicted observation q(o|a) = likelihood^T · q_next
        let mut q_obs = Array1::<f32>::zeros(self.n_observations);
        for o in 0..self.n_observations {
            let mut sum = 0.0_f32;
            for s in 0..self.n_states {
                sum += self.likelihood[[s, o]] * q_next[s];
            }
            q_obs[o] = sum;
        }

        // 3. Risk: KL[q(o|a) || p(o)]
        let mut risk = 0.0_f32;
        for o in 0..self.n_observations {
            let q = q_obs[o].max(NUMERICAL_FLOOR);
            let p = self.preference[o].max(NUMERICAL_FLOOR);
            risk += q * (q / p).ln();
        }

        // 4. Ambiguity: E_q[H[p(o|s)]] = Σ_s q_next(s) · H[p(o|s)]
        let mut ambiguity = 0.0_f32;
        for s in 0..self.n_states {
            let mut h_s = 0.0_f32;
            for o in 0..self.n_observations {
                let p = self.likelihood[[s, o]].max(NUMERICAL_FLOOR);
                h_s -= p * p.ln();
            }
            ambiguity += q_next[s] * h_s;
        }

        self.total_efe_computations += 1;
        risk + ambiguity
    }

    /// Select action minimizing EFE.
    pub fn select_action(&mut self) -> usize {
        let mut best_a = 0;
        let mut best_efe = f32::INFINITY;
        for a in 0..self.n_actions {
            let efe = self.expected_free_energy(a);
            if efe < best_efe {
                best_efe = efe;
                best_a = a;
            }
        }
        self.total_actions_selected += 1;
        best_a
    }

    /// Bayesian Model Reduction (Friston Dec 2025) — sleep consolidation pass.
    /// Prunes likelihood / transition entries below `complexity_penalty`
    /// threshold, renormalizes. Substrate's belief structure becomes более
    /// parsimonious — overfitted minor connections removed.
    ///
    /// `prune_threshold` — minimum probability мass per entry. Entries below
    /// set к threshold, then row renormalized.
    pub fn bayesian_model_reduction(&mut self, prune_threshold: f32) {
        let thr = prune_threshold.max(0.0);

        // Prune likelihood
        for s in 0..self.n_states {
            for o in 0..self.n_observations {
                if self.likelihood[[s, o]] < thr {
                    self.likelihood[[s, o]] = thr;
                }
            }
            // Renormalize row
            let sum: f32 = (0..self.n_observations)
                .map(|o| self.likelihood[[s, o]])
                .sum::<f32>()
                .max(NUMERICAL_FLOOR);
            for o in 0..self.n_observations {
                self.likelihood[[s, o]] /= sum;
            }
        }

        // Prune transitions
        for a in 0..self.n_actions {
            for s in 0..self.n_states {
                for sp in 0..self.n_states {
                    if self.transitions[a][[s, sp]] < thr {
                        self.transitions[a][[s, sp]] = thr;
                    }
                }
                let sum: f32 = (0..self.n_states)
                    .map(|sp| self.transitions[a][[s, sp]])
                    .sum::<f32>()
                    .max(NUMERICAL_FLOOR);
                for sp in 0..self.n_states {
                    self.transitions[a][[s, sp]] /= sum;
                }
            }
        }

        self.total_bmr_passes += 1;
    }

    /// Posterior entropy — Polaris's «how uncertain я am about my state».
    /// High entropy = diffuse belief, low = confident.
    pub fn posterior_entropy(&self) -> f32 {
        let mut h = 0.0_f32;
        for s in 0..self.n_states {
            let p = self.posterior[s].max(NUMERICAL_FLOOR);
            h -= p * p.ln();
        }
        h
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> ActiveInferenceStats {
        ActiveInferenceStats {
            n_states: self.n_states,
            n_observations: self.n_observations,
            n_actions: self.n_actions,
            hard_prior_weight: self.hard_prior_weight,
            posterior_entropy: self.posterior_entropy(),
            total_observations: self.total_observations,
            total_efe_computations: self.total_efe_computations,
            total_actions_selected: self.total_actions_selected,
            total_bmr_passes: self.total_bmr_passes,
        }
    }
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ActiveInferenceStats {
    pub n_states: usize,
    pub n_observations: usize,
    pub n_actions: usize,
    pub hard_prior_weight: f32,
    pub posterior_entropy: f32,
    pub total_observations: u64,
    pub total_efe_computations: u64,
    pub total_actions_selected: u64,
    pub total_bmr_passes: u64,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(all(test, feature = "aif-resource-beta-v1"))]
#[path = "aif_codec_tests.rs"]
mod codec_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_uniform_initialization() {
        let aif = ActiveInferenceLoop::new(4, 3, 2);
        assert_eq!(aif.n_states, 4);
        assert_eq!(aif.n_observations, 3);
        assert_eq!(aif.n_actions, 2);
        // Posterior uniform
        for s in 0..4 {
            assert!((aif.posterior[s] - 0.25).abs() < 1e-6);
        }
        // Likelihood uniform
        assert!((aif.likelihood[[0, 0]] - 1.0 / 3.0).abs() < 1e-6);
        // Transitions vec length = n_actions
        assert_eq!(aif.transitions.len(), 2);
    }

    #[test]
    fn set_hard_prior_pins_belief() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        aif.set_hard_prior(prior, 1.0); // weight=1.0 → posterior pinned

        // Update posterior с observation → mixed с hard prior 1.0
        aif.update_posterior(0);
        // Posterior должна collapse к state 0 (где hard_prior peaked)
        assert!(aif.posterior[0] > 0.99, "state 0 = {}", aif.posterior[0]);
    }

    #[test]
    fn posterior_update_changes_belief() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        // Skew likelihood: state 1 generates obs 0 strongly
        aif.likelihood[[1, 0]] = 0.9;
        aif.likelihood[[1, 1]] = 0.05;
        aif.likelihood[[1, 2]] = 0.05;
        aif.hard_prior_weight = 0.0; // disable hard prior interference

        let p_state1_before = aif.posterior[1];
        aif.update_posterior(0); // observe obs 0
        let p_state1_after = aif.posterior[1];

        assert!(
            p_state1_after > p_state1_before,
            "state 1 belief should increase after obs 0: {} → {}",
            p_state1_before,
            p_state1_after
        );
    }

    #[test]
    fn posterior_normalizes_to_one() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        aif.update_posterior(1);
        let sum: f32 = aif.posterior.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "posterior sum = {}", sum);
    }

    #[test]
    fn efe_returns_finite() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let efe = aif.expected_free_energy(0);
        assert!(efe.is_finite());
        assert_eq!(aif.total_efe_computations, 1);
    }

    #[test]
    fn efe_oob_action_infinity() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let efe = aif.expected_free_energy(99); // out of bounds
        assert_eq!(efe, f32::INFINITY);
    }

    #[test]
    fn select_action_returns_valid_index() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 3);
        let a = aif.select_action();
        assert!(a < 3);
        assert_eq!(aif.total_actions_selected, 1);
    }

    #[test]
    fn select_action_prefers_low_risk() {
        let mut aif = ActiveInferenceLoop::new(2, 2, 2);
        // Preference strongly biased к obs 0
        aif.preference = Array1::from_vec(vec![0.9, 0.1]);
        // Action 0 leads к state 0 (deterministic)
        aif.transitions[0] = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 1.0, 0.0]).unwrap();
        // Action 1 leads к state 1
        aif.transitions[1] = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, 0.0, 1.0]).unwrap();
        // State 0 → obs 0; state 1 → obs 1
        aif.likelihood = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        aif.hard_prior_weight = 0.0;

        let chosen = aif.select_action();
        // Action 0 leads к obs 0 which matches preference → min EFE
        assert_eq!(chosen, 0);
    }

    #[test]
    fn bayesian_model_reduction_prunes_small_entries() {
        let mut aif = ActiveInferenceLoop::new(2, 3, 1);
        aif.likelihood =
            Array2::from_shape_vec((2, 3), vec![0.001, 0.001, 0.998, 0.5, 0.001, 0.499]).unwrap();
        aif.bayesian_model_reduction(0.01);
        // Entries < 0.01 should now be ≥ 0.01 (set к threshold) и renormalized
        assert!(aif.likelihood[[0, 0]] >= 0.009);
        // Row sums = 1
        for s in 0..2 {
            let sum: f32 = (0..3).map(|o| aif.likelihood[[s, o]]).sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
        assert_eq!(aif.total_bmr_passes, 1);
    }

    #[test]
    fn posterior_entropy_uniform_max() {
        let aif = ActiveInferenceLoop::new(4, 3, 2);
        let h = aif.posterior_entropy();
        // Max entropy for 4-state uniform = ln(4) ≈ 1.386
        assert!((h - (4.0_f32).ln()).abs() < 0.01);
    }

    #[test]
    fn posterior_entropy_delta_zero() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        // Set posterior delta-distributed (all mass on state 0)
        aif.posterior = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let h = aif.posterior_entropy();
        // Delta distribution has entropy 0
        assert!(h.abs() < 0.01);
    }

    #[test]
    fn serde_roundtrip() {
        let aif = ActiveInferenceLoop::new(3, 2, 2);
        let json = serde_json::to_string(&aif).expect("serialize");
        let restored: ActiveInferenceLoop = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_states, 3);
        assert_eq!(restored.transitions.len(), 2);
    }

    #[test]
    fn stats_reflect_activity() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        aif.update_posterior(1);
        aif.select_action();
        aif.bayesian_model_reduction(0.01);
        let s = aif.stats();
        assert_eq!(s.total_observations, 1);
        assert!(s.total_efe_computations >= 2);
        assert_eq!(s.total_bmr_passes, 1);
    }

    // ── Wave 9 E3 — hard-prior weight floor ───────────────────────────────────

    #[test]
    fn set_hard_prior_clamps_zero_weight_to_floor() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let accepted = aif.set_hard_prior(prior, 0.0);
        assert!(!accepted, "weight=0.0 must trigger clamping notification");
        assert!(
            aif.hard_prior_weight() >= ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT - 1e-6,
            "weight floor must be enforced; got {}",
            aif.hard_prior_weight()
        );
    }

    #[test]
    fn set_hard_prior_clamps_negative_weight_to_floor() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![0.25; 4]);
        let _ = aif.set_hard_prior(prior, -10.0);
        assert!(
            (aif.hard_prior_weight() - ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT).abs() < 1e-6,
            "negative weight must clamp to MIN_HARD_PRIOR_WEIGHT"
        );
    }

    #[test]
    fn set_hard_prior_accepts_in_range_weight() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![0.25; 4]);
        let accepted = aif.set_hard_prior(prior, 0.5);
        assert!(accepted, "weight=0.5 must be accepted без clamping");
        assert!((aif.hard_prior_weight() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn set_hard_prior_rejects_dim_mismatch() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![1.0, 0.0]); // wrong size
        let accepted = aif.set_hard_prior(prior, 0.5);
        assert!(!accepted, "dim mismatch must return false");
    }

    // REV-NEW1 (Wave 9 NEW SECURITY): NaN/Inf weight bypass guard.
    #[test]
    fn set_hard_prior_rejects_nan_weight() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![0.25; 4]);
        let prev_weight = aif.hard_prior_weight();
        let accepted = aif.set_hard_prior(prior, f32::NAN);
        assert!(!accepted, "NaN weight must reject");
        // hard_prior_weight unchanged (no NaN leak).
        assert!(
            (aif.hard_prior_weight() - prev_weight).abs() < 1e-6,
            "weight must not mutate on NaN reject"
        );
        assert!(aif.hard_prior_weight().is_finite());
    }

    #[test]
    fn set_hard_prior_rejects_inf_weight() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![0.25; 4]);
        let accepted = aif.set_hard_prior(prior, f32::INFINITY);
        assert!(!accepted);
        assert!(aif.hard_prior_weight().is_finite());
    }

    #[test]
    fn set_hard_prior_rejects_nan_prior_element() {
        let mut aif = ActiveInferenceLoop::new(4, 3, 2);
        let prior = Array1::from_vec(vec![0.25, f32::NAN, 0.25, 0.25]);
        let accepted = aif.set_hard_prior(prior, 0.5);
        assert!(!accepted, "NaN element в prior must reject");
    }

    // REV-NEW3 (Wave 9 NEW MEDIUM): serde deserialize clamps weight.
    #[test]
    fn deserialize_clamps_zero_hard_prior_weight() {
        // Build raw JSON with weight = 0.0 and verify post-deserialize value
        // is clamped к MIN_HARD_PRIOR_WEIGHT (0.1).
        let aif = ActiveInferenceLoop::new(2, 2, 2);
        let mut json: serde_json::Value = serde_json::to_value(&aif).unwrap();
        // Override weight в serialized form к 0.0
        json["hard_prior_weight"] = serde_json::json!(0.0);
        let restored: ActiveInferenceLoop = serde_json::from_value(json).unwrap();
        assert!(
            restored.hard_prior_weight() >= ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT,
            "deserialize must clamp к floor; got {}",
            restored.hard_prior_weight()
        );
    }

    #[test]
    fn deserialize_clamps_nan_hard_prior_weight() {
        let aif = ActiveInferenceLoop::new(2, 2, 2);
        let mut json: serde_json::Value = serde_json::to_value(&aif).unwrap();
        // NaN can't be in JSON natively; we encode as huge negative which f32 deserializer accepts
        json["hard_prior_weight"] = serde_json::json!(-1e30);
        let restored: ActiveInferenceLoop = serde_json::from_value(json).unwrap();
        assert!(
            (restored.hard_prior_weight() - ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT).abs()
                < 1e-6,
            "huge negative weight must clamp к floor"
        );
    }
}

// New bounded physiological factor. The existing eight-drive factor is held
// fixed for these two local capabilities, so its common continuation cancels
// in the reported score difference. This does not invent a drive transition.
#[cfg(feature = "aif-resource-beta-v1")]
impl ActiveInferenceLoop {
    pub(crate) fn prepare_resource_profile(&mut self, owner: String, revision: u64,
        context: resource::StationaryContext, bound: resource::CostBound)
        -> Result<(), resource::Error> {
        if self.resource_factor.is_some() { return Err(resource::Error::Sequence); }
        if self.n_states != 8 || self.n_observations != 8 || self.n_actions != 4
            || self.posterior.len() != 8 || self.hard_prior.len() != 8
            || self.preference.len() != 8 || self.likelihood.shape() != [8, 8]
            || self.transitions.len() != 4
            || self.transitions.iter().any(|b| b.shape() != [8, 8])
            || !self.hard_prior_weight.is_finite()
            || self.hard_prior_weight < Self::MIN_HARD_PRIOR_WEIGHT {
            return Err(resource::Error::OutsideModel);
        }
        self.resource_factor = Some(resource::ResourceFactor::prepare(owner, revision, context, bound)?);
        Ok(())
    }
    pub(crate) fn preflight_resource(&mut self, owner: &str, revision: u64,
        step: &resource::PreparedResourceStep) -> Result<(), resource::Error> {
        self.resource_factor.as_mut().ok_or(resource::Error::Inactive)?
            .preflight(owner, revision, step)
    }
    pub(crate) fn decide_resource(&self, owner: &str, revision: u64,
        step: &resource::PreparedResourceStep, caps: resource::LocalCapabilities,
        tie: u64, epistemic: bool) -> Result<resource::Decision, resource::Error> {
        self.resource_factor.as_ref().ok_or(resource::Error::Inactive)?
            .decide(owner, revision, step, caps, tie, epistemic)
    }
    pub(crate) fn observe_resource_commit(&mut self,
        event: crate::internal_resource_choice::CommittedForAif<'_>) -> Result<(), resource::Error> {
        self.resource_factor.as_mut().ok_or(resource::Error::Inactive)?.observe_committed(event)
    }
}
