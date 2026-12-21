//! SOURCE_ONLY / NOT_RUN: an explicit, default-off borrowed native episode.
//!
//! This is an in-memory research seam, not production activation or a restore
//! boundary. It neither constructs nor clones an Organism, Metabolism or AIF.
//! One step calls the unchanged native run_cycle exactly once, then uses the
//! qualified resource chooser, mechanics and sealed AIF feedback on that owner.
//! Native side effects/RNG remain native and are not checkpointed or replayed.
//! Admission does not make an arbitrary native outcome fit the binary model:
//! unsupported post-native physiology is preserved and retires the episode.

use super::{Provider, ResourceView, SessionConfig, StationaryLaw, EpistemicMode,
    LocalPortCue, SENSOR_SCHEMA, MECHANICS_SCHEMA, MAX_ROWS, validate_aif};
use super::super::{Controller, Error, Need, Choice, Report, ChannelKind, Pending,
    PerceptInputVariant, ResourcePerceptMetadata, EXPERIENCE_CAPACITY,
    observe_context, validate_context};
use super::super::mechanics::{ATTEMPT_COST_TICKS, MAX_PORTION_TICKS};
use crate::active_inference::{ActiveInferenceLoop, resource::{CostBound, Decision,
    LocalCapabilities, PreparedResourceStep, ResourceFactor, StationaryContext, Support}};
use crate::field_action_session::ExperienceChoiceReason;
use crate::lifecycle::{CycleResult, EvalResult, Organism};
use ndarray::Array1;

#[cfg(feature = "native-owner-repair-v1")]
#[path = "native_owner_repair.rs"]
pub mod paid_repair;

#[cfg(feature = "native-postrepair-memory-v1")]
#[path = "native_postrepair_memory.rs"]
pub mod postrepair;

#[derive(Clone, Copy)]
enum ResourceStepDomain {
    FullBatch,
    #[cfg(feature = "native-nonabsorbing-continuation-v1")]
    Nonabsorbing,
}

/// Declared private-provider assumptions, never chooser/percept features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceLaw { Blocked, FullPass, Scarce, Permeable }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature="native-resource-restart-v1",derive(serde::Serialize,serde::Deserialize))]
#[cfg_attr(feature="native-resource-restart-v1",serde(deny_unknown_fields))]
pub enum ResourceEpistemicMode { Eta1, Eta0 }

/// All seeds, the stationary binding and cost limits are explicit. No defaults,
/// owner-derived seeds, time seeds, hidden fixtures or initialization of AIF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceOwnerConfig {
    pub binding_id: [u8; 32],
    pub epoch: u64,
    pub channel_seed: u64,
    pub environment_seed: u64,
    pub law: ResourceLaw,
    pub mode: ResourceEpistemicMode,
    pub max_paid_attempts: u64,
    pub minimum_post_attempt_atp_ticks: u64,
}
impl ResourceOwnerConfig {
    fn private_config(self) -> SessionConfig {
        SessionConfig { binding_id: self.binding_id, epoch: self.epoch,
            channel_seed: self.channel_seed, environment_seed: self.environment_seed,
            law: match self.law { ResourceLaw::Blocked => StationaryLaw::Blocked,
                ResourceLaw::FullPass => StationaryLaw::FullPass,
                ResourceLaw::Scarce => StationaryLaw::Scarce,
                ResourceLaw::Permeable => StationaryLaw::Permeable },
            mode: match self.mode { ResourceEpistemicMode::Eta1 => EpistemicMode::Eta1,
                ResourceEpistemicMode::Eta0 => EpistemicMode::Eta0 },
            cost_bound: CostBound { max_paid_attempts: self.max_paid_attempts,
                minimum_post_attempt_atp_ticks: self.minimum_post_attempt_atp_ticks } }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature="native-resource-restart-v1",derive(serde::Serialize,serde::Deserialize))]
#[cfg_attr(feature="native-resource-restart-v1",serde(deny_unknown_fields))]
pub enum ResourceSupport { PriorOnly, Observed { successes: u64, failures: u64 } }

/// A copy of a qualified decision, with no world reserve, seed or provider draw.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature="native-resource-restart-v1",derive(serde::Serialize,serde::Deserialize))]
#[cfg_attr(feature="native-resource-restart-v1",serde(deny_unknown_fields))]
pub struct ResourceDecisionReadout {
    pub action: super::super::Action,
    pub reason: ExperienceChoiceReason,
    pub score: f64,
    pub support: ResourceSupport,
    pub predicted_success: f64,
    pub extrinsic_request_minus_idle: f64,
    pub parameter_information_nats: f64,
    pub total_request_minus_idle: f64,
    pub epistemic_coefficient: f64,
}
impl From<Decision> for ResourceDecisionReadout {
    fn from(d: Decision) -> Self {
        Self { action: d.action, reason: d.reason, score: d.score,
            support: match d.support { Support::PriorOnly => ResourceSupport::PriorOnly,
                Support::Observed { successes, failures } =>
                    ResourceSupport::Observed { successes, failures } },
            predicted_success: d.predicted_success,
            extrinsic_request_minus_idle: d.extrinsic_request_minus_idle,
            parameter_information_nats: d.parameter_information_nats,
            total_request_minus_idle: d.total_request_minus_idle,
            epistemic_coefficient: d.epistemic_coefficient }
    }
}

/// Read-only queries at one identical actual POST-native boundary, all using
/// the same copied policy cursor, certificate and factor prefix. These are not
/// alternative outcomes, another forward, or matched whole-owner trajectories.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature="native-resource-restart-v1",derive(serde::Serialize,serde::Deserialize))]
#[cfg_attr(feature="native-resource-restart-v1",serde(deny_unknown_fields))]
pub struct ResourceDecisionControls {
    pub cycle: usize,
    pub revision_before: u64,
    pub actual_mode: ResourceEpistemicMode,
    pub eta1: ResourceDecisionReadout,
    pub eta0: ResourceDecisionReadout,
    pub eta1_sham: ResourceDecisionReadout,
    pub frozen_prior: ResourceDecisionReadout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceOwnerStatus {
    pub owner_cycle: usize,
    pub metabolism_cycle: usize,
    pub atp_bits: u32,
    pub capacity_bits: u32,
    pub committed_resource_rows: usize,
    pub factor_observations: Option<usize>,
    pub policy_draws: u64,
    pub environment_draws: u64,
    pub pending_choice: bool,
    pub pending_feedback: bool,
    pub mechanics_poisoned: bool,
    pub retired: bool,
}

#[derive(Debug)]
pub struct ResourceOwnerStep {
    /// Exact native return, including its pre-resource ATP snapshot. Never
    /// rewrite this result to make the later resource effect look native.
    pub native: CycleResult,
    pub input: ResourcePerceptMetadata,
    pub resource: Report,
    pub controls: ResourceDecisionControls,
    pub support_after: ResourceSupport,
}

#[derive(Debug)]
pub struct ResourceOwnerStepError {
    pub error: Error,
    /// None means refusal before native execution: no owner/RNG/state change.
    /// Some preserves the completed native return; this episode is retired.
    pub native: Option<CycleResult>,
    /// A real row may exist even when its subsequent sealed AIF delivery fails.
    /// Presence alone does not claim feedback completion; inspect status.
    pub committed_resource: Option<Report>,
    /// Genuine mechanics receipt retained before row commitment, if that stage
    /// failed. This is distinct from both a committed row and AIF feedback.
    pub observed_uncommitted_resource: Option<super::super::Receipt>,
    pub controls: Option<ResourceDecisionControls>,
    pub status: ResourceOwnerStatus,
}

/// Exclusive actual-owner borrow. There is no owner replacement, into_parts,
/// mutable owner/controller/provider getter, checkpoint, restore or Clone API.
/// Dropping it does not remove the real AIF profile or reopen legacy codecs.
/// Rust custody holds for this borrow only, not arbitrary preexisting replicas.
///
/// ```compile_fail
/// use polaris_core::{resource_owner_session::{ResourceOwnerSession, ResourceOwnerConfig}, lifecycle::Organism};
/// fn owner_cannot_change(org: &mut Organism, config: ResourceOwnerConfig) {
///     let session = ResourceOwnerSession::attach_existing(org, config).unwrap();
///     org.metabolism.drain(1.0);
///     let _ = session.status();
/// }
/// ```
pub struct ResourceOwnerSession<'a> {
    owner: &'a mut Organism,
    config: SessionConfig,
    controller: Controller,
    provider: Provider,
    // Genuine empty factor immediately after admission. Default episodes use it
    // only as a passive control; the opt-in postrepair view may choose from it.
    initial_factor: ResourceFactor,
    // Set before entering native code, clear only after all postconditions.
    // If a caller catches an unwind, this latch still prevents continuation.
    retired: bool,
    frozen_controls: Option<ResourceDecisionControls>,
}

impl<'a> ResourceOwnerSession<'a> {
    /// Attach only to an already existing, shape-valid owner with a compatible
    /// existing AIF and no resource profile. No constructor/init/run is hidden
    /// here. After validation, the ONLY owner mutation is first profile admission.
    pub fn attach_existing(owner: &'a mut Organism, config: ResourceOwnerConfig)
        -> Result<Self, Error> {
        let config = config.private_config();
        validate_aif(owner.active_inference.as_ref().ok_or(Error::AifUnknown)?)?;
        let mut controller = Controller::activate_existing(owner, config.channel_seed)?;
        validate_owner_field(owner)?;
        // This verifies actual shape/cycles, initial finite field and percept
        // boundary before installing a profile. It consumes no draws or effects.
        controller.resource_percept_before_run_cycle(owner)?;
        let context = owner_view(owner, &config)?.stationary_context();
        let provider = Provider::new(config.law, config.environment_seed);
        controller.prepare_aif_component(
            owner.active_inference.as_mut().ok_or(Error::AifUnknown)?, context,
            config.cost_bound)?;
        let initial_factor = owner.active_inference.as_ref().ok_or(Error::AifUnknown)?
            .resource_factor.as_ref().ok_or(Error::AifUnknown)?.clone();
        Ok(Self { owner, config, controller, provider, initial_factor, retired: false,
            frozen_controls: None })
    }

    pub fn status(&self) -> ResourceOwnerStatus {
        ResourceOwnerStatus { owner_cycle: self.owner.cycle,
            metabolism_cycle: self.owner.metabolism.cycle,
            atp_bits: self.owner.metabolism.atp.to_bits(),
            capacity_bits: self.owner.metabolism.atp_max.to_bits(),
            committed_resource_rows: self.controller.rows.len(),
            factor_observations: self.owner.active_inference.as_ref()
                .and_then(|a| a.resource_factor.as_ref()).map(|f| f.observation_count()),
            policy_draws: self.controller.rng.draw_count(), environment_draws: self.provider.count,
            pending_choice: self.controller.pending.is_some(),
            pending_feedback: self.controller.aif_step.is_some(),
            mechanics_poisoned: self.controller.world.poison().is_some(),
            retired: self.retired || self.controller.retired || self.controller.world.poison().is_some() }
    }

    /// Caller supplies ordinary ambient input/evaluation, never a condition,
    /// resource choice, receipt or replacement owner. Input is privately copied
    /// and the existing percept encoder prepares the actual native call's input.
    /// UNKNOWN before native leaves state/cursors untouched. Any failure after
    /// native preserves its progress and monotonically retires this episode.
    pub fn step<F>(&mut self, ambient: &Array1<f32>, variant: PerceptInputVariant,
        evaluate: F) -> Result<ResourceOwnerStep, ResourceOwnerStepError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        self.step_with_capabilities(ambient, variant, evaluate,
            LocalCapabilities { idle: true, absorption: true })
    }

    // Only the owning damaged wrapper exposes this fixed, narrower authority.
    #[cfg(feature="native-damaged-idle-v1")]
    fn step_damaged_idle<F>(&mut self, ambient: &Array1<f32>, variant: PerceptInputVariant,
        evaluate: F) -> Result<ResourceOwnerStep, ResourceOwnerStepError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        self.step_with_capabilities(ambient, variant, evaluate,
            LocalCapabilities { idle: true, absorption: false })
    }

    fn step_with_capabilities<F>(&mut self, ambient: &Array1<f32>, variant: PerceptInputVariant,
        evaluate: F, capabilities: LocalCapabilities) -> Result<ResourceOwnerStep, ResourceOwnerStepError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        self.step_in_domain(ambient, variant, evaluate, capabilities, ResourceStepDomain::FullBatch)
    }

    // Separate singleton authority; callers cannot supply wider capabilities.
    #[cfg(feature = "native-nonabsorbing-continuation-v1")]
    fn step_nonabsorbing<F>(&mut self, ambient: &Array1<f32>, variant: PerceptInputVariant,
        evaluate: F) -> Result<ResourceOwnerStep, ResourceOwnerStepError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        self.step_in_domain(ambient, variant, evaluate,
            LocalCapabilities { idle: true, absorption: false }, ResourceStepDomain::Nonabsorbing)
    }

    fn step_in_domain<F>(&mut self, ambient: &Array1<f32>, variant: PerceptInputVariant,
        evaluate: F, capabilities: LocalCapabilities, domain: ResourceStepDomain)
        -> Result<ResourceOwnerStep, ResourceOwnerStepError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        let prepared = match domain {
            ResourceStepDomain::FullBatch => self.prepare_input(ambient, variant),
            #[cfg(feature = "native-nonabsorbing-continuation-v1")]
            ResourceStepDomain::Nonabsorbing => self.prepare_nonabsorbing_input(ambient, variant),
        };
        let (input, metadata) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => return Err(self.failure(error, None, None)),
        };
        self.retired = true;
        let native = self.owner.run_cycle(&input, evaluate);
        let result = match domain {
            ResourceStepDomain::FullBatch => self.finish_native(&native, metadata.next_cycle, capabilities),
            #[cfg(feature = "native-nonabsorbing-continuation-v1")]
            ResourceStepDomain::Nonabsorbing => self.finish_nonabsorbing_native(&native, metadata.next_cycle),
        };
        match result {
            Ok((resource, controls, support_after)) => {
                self.retired = false;
                Ok(ResourceOwnerStep { native, input: metadata, resource, controls, support_after })
            }
            Err(error) => {
                self.controller.retired = true;
                Err(self.failure(error, Some(native), Some(metadata.next_cycle)))
            }
        }
    }

    fn prepare_input(&self, ambient: &Array1<f32>, variant: PerceptInputVariant)
        -> Result<(Array1<f32>, ResourcePerceptMetadata), Error> {
        if self.retired { return Err(Error::Retired); }
        let (_, _, paid) = self.validate_quiescent()?;
        if self.controller.rows.len() >= MAX_ROWS
            || paid >= self.config.cost_bound.max_paid_attempts { return Err(Error::AifUnknown); }
        if ambient.len() != self.owner.cell.d_model { return Err(Error::Shape); }
        let percept = self.controller.resource_percept_before_run_cycle(self.owner)?;
        let metadata = percept.metadata();
        // The private reserve cannot replenish during native execution. Refuse
        // known depletion now, before spending any native cycle or RNG draw.
        if self.controller.world.reserve_ticks() < MAX_PORTION_TICKS
            || self.controller.world.reserve_ticks() % MAX_PORTION_TICKS != 0 {
            return Err(Error::AifUnknown);
        }
        // Conservative entry floor, not a forecast of native recharge/drain.
        // Even if native might recharge, this episode will not advance from a
        // currently unaffordable/floor-breaking boundary. Actual post-native
        // physiology must still independently earn its mechanics certificate.
        if metadata.need.atp_ticks.checked_sub(ATTEMPT_COST_TICKS)
            .is_none_or(|atp| atp < self.config.cost_bound.minimum_post_attempt_atp_ticks) {
            return Err(Error::AifUnknown);
        }
        let mut input = Vec::new();
        input.try_reserve_exact(ambient.len()).map_err(|_| Error::Allocation)?;
        input.extend(ambient.iter().copied());
        percept.encode_into(&mut input, variant)?;
        Ok((Array1::from_vec(input), metadata))
    }

    #[cfg(feature = "native-nonabsorbing-continuation-v1")]
    fn prepare_nonabsorbing_input(&self, ambient: &Array1<f32>, variant: PerceptInputVariant)
        -> Result<(Array1<f32>, ResourcePerceptMetadata), Error> {
        if self.retired { return Err(Error::Retired); }
        let (_, _, paid) = self.validate_quiescent()?;
        if self.controller.rows.len() >= MAX_ROWS
            || paid > self.config.cost_bound.max_paid_attempts { return Err(Error::AifUnknown); }
        if ambient.len() != self.owner.cell.d_model { return Err(Error::Shape); }
        let percept = self.controller.resource_percept_before_run_cycle(self.owner)?;
        let metadata = percept.metadata();
        if metadata.need.atp_ticks < self.config.cost_bound.minimum_post_attempt_atp_ticks {
            return Err(Error::AifUnknown);
        }
        let mut input = Vec::new();
        input.try_reserve_exact(ambient.len()).map_err(|_| Error::Allocation)?;
        input.extend(ambient.iter().copied());
        percept.encode_into(&mut input, variant)?;
        Ok((Array1::from_vec(input), metadata))
    }

    fn validate_quiescent(&self) -> Result<(u64, u64, u64), Error> {
        let c = &self.controller;
        c.check_owner(self.owner)?;
        validate_owner_field(self.owner)?;
        if c.retired || c.world.poison().is_some() { return Err(Error::Retired); }
        if c.pending.is_some() || c.aif_step.is_some() { return Err(Error::Pending); }
        if !c.aif_profile_present { return Err(Error::AifUnknown); }
        if c.rows.len() > MAX_ROWS || c.rows.len() > EXPERIENCE_CAPACITY
            || c.world.revision() != c.rows.len() as u64
            || c.rng.draw_count() != 3 * c.rows.len() as u64
            || self.provider.count != c.rows.len() as u64
            || c.last_choice_cycle != self.owner.cycle
            || self.owner.cycle.checked_sub(c.activated_cycle) != Some(c.rows.len()) {
            return Err(Error::Mismatch);
        }
        let aif = self.owner.active_inference.as_ref().ok_or(Error::AifUnknown)?;
        validate_live_aif(aif)?;
        let context = owner_view(self.owner, &self.config)?.stationary_context();
        aif.resource_factor.as_ref().ok_or(Error::AifUnknown)?
            .validate_owner_boundary(&c.owner_key, c.world.revision(), &context,
                self.config.cost_bound).map_err(|_| Error::AifUnknown)
    }

    fn finish_native(&mut self, native: &CycleResult, next_cycle: usize,
        capabilities: LocalCapabilities)
        -> Result<(Report, ResourceDecisionControls, ResourceSupport), Error> {
        validate_native_advance(next_cycle, self.owner.cycle,
            self.owner.metabolism.cycle, native.cycle)?;
        validate_owner_field(self.owner)?;
        let context = owner_view(self.owner, &self.config)?.stationary_context();
        let (choice, controls) = freeze_owner_choice(&mut self.controller, self.owner,
            context, self.config.mode, &self.initial_factor, capabilities)?;
        self.finish_frozen_resource(native, next_cycle, choice, controls)
    }

    #[cfg(feature = "native-nonabsorbing-continuation-v1")]
    fn finish_nonabsorbing_native(&mut self, native: &CycleResult, next_cycle: usize)
        -> Result<(Report, ResourceDecisionControls, ResourceSupport), Error> {
        validate_native_advance(next_cycle, self.owner.cycle,
            self.owner.metabolism.cycle, native.cycle)?;
        validate_owner_field(self.owner)?;
        let context = owner_view(self.owner, &self.config)?.stationary_context();
        let (choice, controls) = freeze_owner_choice_nonabsorbing(&mut self.controller, self.owner,
            context, self.config.mode, &self.initial_factor)?;
        self.finish_frozen_resource(native, next_cycle, choice, controls)
    }

    // Both default and explicit one-step policy research use the identical
    // already-frozen choice, mechanics and mandatory sealed feedback path.
    fn finish_frozen_resource(&mut self, native: &CycleResult, next_cycle: usize,
        choice: Choice, controls: ResourceDecisionControls)
        -> Result<(Report, ResourceDecisionControls, ResourceSupport), Error> {
        self.frozen_controls = Some(controls.clone());
        // No owner mutation may intervene between actual-field freeze and
        // mechanics. A read-only evidence observer is permitted in the opt-in
        // research route. Recheck the field before the private provider draw.
        let pending = self.controller.pending.as_ref().ok_or(Error::NoPending)?;
        let current = observe_context(self.owner, pending.choice.need)?;
        if !same_context_bits(&current, &pending.context)
            || self.provider.count != self.controller.rows.len() as u64 {
            return Err(Error::Mismatch);
        }
        let condition = self.provider.next_condition()?;
        let resource = self.controller.apply_aif_component(&mut self.owner.metabolism,
            self.owner.active_inference.as_mut().ok_or(Error::AifUnknown)?, &choice, condition)?;
        // Mechanics must not add a second cycle; its receipt and sealed update
        // are separate from the unchanged native CycleResult above.
        validate_native_advance(next_cycle, self.owner.cycle,
            self.owner.metabolism.cycle, native.cycle)?;
        let (successes, failures, _) = self.validate_quiescent()?;
        self.controller.resource_percept_before_run_cycle(self.owner)?;
        let support_after = if successes + failures == 0 { ResourceSupport::PriorOnly }
            else { ResourceSupport::Observed { successes, failures } };
        Ok((resource, controls, support_after))
    }

    fn failure(&self, error: Error, native: Option<CycleResult>, current_cycle: Option<usize>)
        -> ResourceOwnerStepError {
        let committed_resource = self.controller.rows.last()
            .filter(|row| Some(row.choice.cycle) == current_cycle)
            .map(|row| Report { channel: row.choice.channel(), choice: row.choice.clone(),
                actual: row.actual, actual_net_ticks: row.net.0,
                memory_len: self.controller.rows.len() });
        let controls = self.frozen_controls.as_ref()
            .filter(|c| Some(c.cycle) == current_cycle).cloned();
        let observed_uncommitted_resource = self.controller.pending.as_ref()
            .filter(|pending| Some(pending.choice.cycle) == current_cycle)
            .and_then(|pending| pending.observed);
        ResourceOwnerStepError { error, native, committed_resource,
            observed_uncommitted_resource, controls, status: self.status() }
    }
}

fn owner_view(owner: &Organism, config: &SessionConfig) -> Result<ResourceView, Error> {
    Ok(ResourceView { sensor_schema: SENSOR_SCHEMA, source_schema: u64::from(MECHANICS_SCHEMA),
        binding_id: config.binding_id, epoch: config.epoch, cycle: owner.metabolism.cycle,
        cue: LocalPortCue::FiniteLocalPortV1, need: Need::observe(&owner.metabolism)? })
}

// Native dynamics read identity as well as state channels. The retained choice
// context intentionally uses only32 state channels, so it cannot replace this
// full-grid admission check. Read-only before attachment/native and after native.
fn validate_all_field_values(grid: &ndarray::Array3<f32>) -> Result<(), Error> {
    if grid.iter().any(|value| !value.is_finite()) { return Err(Error::NonFinite); }
    Ok(())
}
fn validate_owner_field(owner: &Organism) -> Result<(), Error> {
    let field = owner.field_heart.as_ref().ok_or(Error::Shape)?;
    validate_all_field_values(&field.nca.grid)
}

fn validate_native_advance(expected: usize, owner: usize, metabolism: usize, reported: usize)
    -> Result<(), Error> {
    if owner != expected || metabolism != expected || reported != expected { return Err(Error::Cycle); }
    Ok(())
}

fn same_context_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn validate_live_aif(aif: &ActiveInferenceLoop) -> Result<(), Error> {
    if aif.n_states != 8 || aif.n_observations != 8 || aif.n_actions != 4
        || aif.likelihood.shape() != [8, 8] || aif.transitions.len() != 4
        || aif.transitions.iter().any(|t| t.shape() != [8, 8])
        || aif.preference.len() != 8 || aif.posterior.len() != 8 || aif.hard_prior.len() != 8
        || !aif.hard_prior_weight.is_finite()
        || aif.hard_prior_weight < ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT
        || aif.hard_prior_weight > 1.0
        || aif.likelihood.iter().chain(aif.transitions.iter().flat_map(|t| t.iter()))
            .chain(aif.preference.iter()).chain(aif.posterior.iter()).chain(aif.hard_prior.iter())
            .any(|v| !v.is_finite()) { return Err(Error::AifUnknown); }
    Ok(())
}

/// Owner-specific observation/admission wrapper. The qualified component
/// zero-field chooser is unchanged. Here the same qualified AIF decision logic
/// receives its actual mechanics certificate, while the retained field context
/// is observed from the real owner, never replaced with a synthetic zero field.
/// Retaining it establishes next-percept consistency, not field-causal choice.
fn freeze_owner_choice(c: &mut Controller, owner: &mut Organism,
    context: StationaryContext, mode: EpistemicMode, initial_factor: &ResourceFactor,
    capabilities: LocalCapabilities)
    -> Result<(Choice, ResourceDecisionControls), Error> {
    freeze_owner_choice_selected_with_capabilities(c, owner, context, mode, initial_factor,
        capabilities, ResourceStepDomain::FullBatch,
        |eta1, eta0, _prior| {
            let d = if mode == EpistemicMode::Eta1 { eta1 } else { eta0 };
            Ok((d.action, d.reason, Some(d.score)))
        })
}

#[cfg(feature = "native-nonabsorbing-continuation-v1")]
fn freeze_owner_choice_nonabsorbing(c: &mut Controller, owner: &mut Organism,
    context: StationaryContext, mode: EpistemicMode, initial_factor: &ResourceFactor)
    -> Result<(Choice, ResourceDecisionControls), Error> {
    freeze_owner_choice_selected_with_capabilities(c, owner, context, mode, initial_factor,
        LocalCapabilities { idle: true, absorption: false }, ResourceStepDomain::Nonabsorbing,
        |eta1, eta0, _prior| {
            let d = if mode == EpistemicMode::Eta1 { eta1 } else { eta0 };
            Ok((d.action, d.reason, Some(d.score)))
        })
}

// Private selector seam, after shared admission and before Pending is published.
// Public callers cannot supply an arbitrary selector or rewrite a pending action.
#[cfg(feature = "native-postrepair-memory-v1")]
fn freeze_owner_choice_selected<S>(c: &mut Controller, owner: &mut Organism,
    context: StationaryContext, mode: EpistemicMode, initial_factor: &ResourceFactor,
    select: S) -> Result<(Choice, ResourceDecisionControls), Error>
where S: FnOnce(&Decision, &Decision, &Decision)
    -> Result<(super::super::Action, ExperienceChoiceReason, Option<f64>), Error> {
    freeze_owner_choice_selected_with_capabilities(c, owner, context, mode, initial_factor,
        LocalCapabilities { idle: true, absorption: true }, ResourceStepDomain::FullBatch, select)
}

fn freeze_owner_choice_selected_with_capabilities<S>(c: &mut Controller, owner: &mut Organism,
    context: StationaryContext, mode: EpistemicMode, initial_factor: &ResourceFactor,
    capabilities: LocalCapabilities, domain: ResourceStepDomain, select: S)
    -> Result<(Choice, ResourceDecisionControls), Error>
where S: FnOnce(&Decision, &Decision, &Decision)
    -> Result<(super::super::Action, ExperienceChoiceReason, Option<f64>), Error> {
    c.check_owner(owner)?;
    if c.retired || c.world.poison().is_some() { return Err(Error::Retired); }
    if c.pending.is_some() || c.aif_step.is_some() { return Err(Error::Pending); }
    if !c.aif_profile_present { return Err(Error::AifUnknown); }
    if c.rows.len() >= MAX_ROWS || c.rows.len() >= EXPERIENCE_CAPACITY { return Err(Error::Capacity); }
    if c.last_choice_cycle.checked_add(1) != Some(owner.cycle) { return Err(Error::Cycle); }
    if c.world.revision() != c.rows.len() as u64 { return Err(Error::Mismatch); }
    if c.rng.draw_count() != 3 * c.rows.len() as u64 { return Err(Error::Rng); }
    let need = Need::observe(&owner.metabolism)?;
    let row_context = observe_context(owner, need)?;
    validate_context(&row_context, need)?;
    let certificate = match domain {
        ResourceStepDomain::FullBatch => c.world.full_batch_certificate(&owner.metabolism, c.world.revision())
            .map_err(|_| Error::AifUnknown)?.into(),
        #[cfg(feature = "native-nonabsorbing-continuation-v1")]
        ResourceStepDomain::Nonabsorbing => c.world.nonabsorbing_certificate(&owner.metabolism, c.world.revision())
            .map_err(|_| Error::AifUnknown)?.into(),
    };
    let step = PreparedResourceStep { context, certificate };
    let aif = owner.active_inference.as_mut().ok_or(Error::AifUnknown)?;
    validate_live_aif(aif)?;
    aif.preflight_resource(&c.owner_key, c.world.revision(), &step).map_err(|_| Error::AifUnknown)?;
    c.rows.try_reserve(1).map_err(|_| Error::Allocation)?;
    // One private cursor copy, one draw triple, and three read-only decisions.
    // Only the actual frozen choice publishes that cursor; controls add no draw.
    let mut rng = c.rng.clone();
    let draws = rng.next_choice()?;
    let decide = |epistemic| aif.decide_resource(&c.owner_key, c.world.revision(), &step,
        capabilities, draws.tie, epistemic)
        .map_err(|_| Error::AifUnknown);
    let eta1 = decide(true)?;
    let eta0 = decide(false)?;
    let sham = decide(true)?;
    if eta1 != sham { return Err(Error::Mismatch); }
    let frozen_prior = aif.resource_factor.as_ref().ok_or(Error::AifUnknown)?
        .previous_model_control(initial_factor, &c.owner_key, c.world.revision(), &step,
            capabilities, draws.tie)
        .map_err(|_| Error::AifUnknown)?;
    let (action, reason, score) = select(&eta1, &eta0, &frozen_prior)?;
    if match action {
        super::super::Action::Idle => !capabilities.idle,
        super::super::Action::RequestLocalAbsorption => !capabilities.absorption,
    } { return Err(Error::AifUnknown); }
    let choice = Choice { channel: ChannelKind::AifBetaResourceV1,
        sequence: c.rows.len() as u64 + 1, cycle: owner.cycle,
        action, reason, score, need };
    let controls = ResourceDecisionControls { cycle: owner.cycle,
        revision_before: c.world.revision(),
        actual_mode: if mode == EpistemicMode::Eta1 { ResourceEpistemicMode::Eta1 }
            else { ResourceEpistemicMode::Eta0 },
        eta1: eta1.into(), eta0: eta0.into(), eta1_sham: sham.into(),
        frozen_prior: frozen_prior.into() };
    c.pending = Some(Pending { choice: choice.clone(), context: row_context, draws,
        memory_revision: c.rows.len() as u64, atp_bits: owner.metabolism.atp.to_bits(),
        capacity_bits: owner.metabolism.atp_max.to_bits(), world_revision: c.world.revision(),
        reserve_before: c.world.reserve_ticks(), dissipated_before: c.world.dissipated_ticks(),
        observed: None });
    c.aif_step = Some(step);
    c.rng = rng;
    c.last_choice_cycle = owner.cycle;
    Ok((choice, controls))
}

// Source fixtures only: no owner construction, native execution or test run is
// authorized by their presence. They are deliberately pure boundary predicates.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_exact_native_cycle_is_admitted() {
        assert_eq!(validate_native_advance(12, 12, 12, 12), Ok(()));
        for (owner, metabolism, reported) in [(11, 12, 12), (13, 12, 12),
            (12, 11, 12), (12, 13, 12), (12, 12, 11), (12, 12, 13)] {
            assert_eq!(validate_native_advance(12, owner, metabolism, reported), Err(Error::Cycle));
        }
    }

    #[test]
    fn identity_and_state_nonfinite_values_are_refused() {
        let mut grid = ndarray::Array3::<f32>::zeros((24, 24, 36));
        assert_eq!(validate_all_field_values(&grid), Ok(()));
        for channel in [0, 3, 4, 35] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                grid[[23, 23, channel]] = value;
                assert_eq!(validate_all_field_values(&grid), Err(Error::NonFinite));
                grid[[23, 23, channel]] = 0.0;
            }
        }
        assert_eq!(validate_all_field_values(&grid), Ok(()));
    }

    #[test]
    fn retained_context_requires_exact_actual_bits() {
        assert!(same_context_bits(&[0.25, -0.0], &[0.25, -0.0]));
        assert!(!same_context_bits(&[0.25, -0.0], &[0.25, 0.0]));
        assert!(!same_context_bits(&[0.25, -0.0], &[0.0, 0.0]));
        assert!(!same_context_bits(&[0.25], &[0.25, 0.0]));
    }
}
