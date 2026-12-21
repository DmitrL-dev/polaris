//! Source-only, component-owned stationary resource episode.
//! No Organism construction, native tick, owner adoption or legacy migration.
//! Replay establishes bounded component consistency, not authenticated lineage.
//! Replaying one checkpoint twice can fork components; anti-fork/exclusive
//! custody and native owner lineage remain separate, unimplemented gates.

// The optional borrowed-owner API shares only this module's private provider
// and sealed stationary view. It does not use component construction/replay.
#[cfg(feature = "native-resource-episode-v1")]
#[path = "resource_owner_session.rs"]
pub mod resource_owner_session;

#[cfg(feature = "paid-endpoint-v1")]
#[path = "paid_endpoint.rs"]
pub mod paid_endpoint;

#[cfg(feature = "native-nonabsorbing-continuation-v1")]
#[path = "nonabsorbing_component_checks.rs"]
mod nonabsorbing_component_checks;

/// Explicit technical component qualification. Constructs no Organism/native life.
#[cfg(feature = "native-nonabsorbing-continuation-v1")]
pub fn run_nonabsorbing_component_checks() -> Result<serde_json::Value, String> {
    nonabsorbing_component_checks::run()
}

use super::{ChannelKind, Choice, Controller, Error, InternalResourceV1, Metabolism,
    Need, PolicyRng, Recipe, Report, RetainedPending, Row, TransferCondition,
    EXPERIENCE_CAPACITY};

#[cfg(feature = "native-resource-restart-v1")]
#[path = "native_restart_history.rs"]
pub(in crate::internal_resource_choice) mod restart_history;
use crate::active_inference::{ActiveInferenceLoop, resource::{CostBound, Decision,
    LocalCapabilities, PreparedResourceStep, ResourceFactor, StationaryContext}};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;

const SESSION_SCHEMA: u32 = 1;
const MODEL_SCHEMA: u32 = 1;
const MECHANICS_SCHEMA: u32 = 1;
const SENSOR_SCHEMA: u64 = 1;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_ROWS: usize = 64;
const ENGINE: &str = "ChaCha12Rng/rand_chacha-0.3.1/rand_core-0.6.4/next_u64";
const PROVIDER_DOMAIN: &str = "polaris-resource-provider-v1";
const PROVIDER_STREAM: u64 = u64::from_le_bytes(*b"ResEnvV1");
const SESSION_CHANNEL: &str = "resource_session_v1";

/// Predeclared experimental assumptions. These are private provider inputs,
/// never sensor arguments to the chooser. Diagnostic endpoints are not research
/// estimates of the historical ecology. The learned parameter denotes conditional
/// full-transfer probability only inside the certified, nondepleted domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum StationaryLaw { Blocked, FullPass, Scarce, Permeable }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum EpistemicMode { Eta1, Eta0 }

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SessionConfig {
    pub binding_id: [u8; 32],
    pub epoch: u64,
    pub channel_seed: u64,
    pub environment_seed: u64,
    pub law: StationaryLaw,
    pub mode: EpistemicMode,
    pub cost_bound: CostBound,
}

/// External expected component binding. This is data, not custody authority or
/// a signature; coherent replacement of the whole packet is not authenticated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SessionBinding {
    pub binding_id: [u8; 32],
    pub epoch: u64,
    pub completed_cycle: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum LocalPortCue { FiniteLocalPortV1 }

/// Read-only current local mechanics. Private fields and no Deserialize seal
/// construction to this module. No law, seed, draw, future availability, private
/// provider state or whole-world observation is exposed here.
#[derive(Debug, Serialize)]
pub struct ResourceView {
    sensor_schema: u64,
    source_schema: u64,
    binding_id: [u8; 32],
    epoch: u64,
    cycle: usize,
    cue: LocalPortCue,
    need: Need,
}
impl ResourceView {
    pub fn sensor_schema(&self) -> u64 { self.sensor_schema }
    pub fn source_schema(&self) -> u64 { self.source_schema }
    pub fn binding_id(&self) -> [u8; 32] { self.binding_id }
    pub fn epoch(&self) -> u64 { self.epoch }
    pub fn cycle(&self) -> usize { self.cycle }
    pub fn cue(&self) -> LocalPortCue { self.cue }
    pub fn need(&self) -> Need { self.need }
    fn stationary_context(&self) -> StationaryContext {
        StationaryContext::from_session_view(self)
    }
}

/// A read-only copy of the frozen result. Mutating this copy cannot replace the
/// actual pending choice; commit accepts no choice or environmental condition.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PreparedChoice {
    pub(crate) choice: Choice,
    pub(crate) decision: Decision,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderRecipe { engine: String, domain: String, stream: u64, seed: u64, count: u64 }

struct Provider { law: StationaryLaw, rng: ChaCha12Rng, seed: u64, count: u64 }
impl Provider {
    fn new(law: StationaryLaw, seed: u64) -> Self {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        // A distinct object with the same seed is not a distinct stream. Select
        // the fixed provider domain before its FIRST draw; policy StdRng and
        // both explicitly supplied master seeds remain unchanged.
        rng.set_stream(PROVIDER_STREAM);
        Self { law, rng, seed, count: 0 }
    }
    fn recipe(&self) -> ProviderRecipe {
        ProviderRecipe { engine: ENGINE.into(), domain: PROVIDER_DOMAIN.into(),
            stream: self.rng.get_stream(), seed: self.seed, count: self.count }
    }
    fn next_condition(&mut self) -> Result<TransferCondition, Error> {
        if self.count >= MAX_ROWS as u64 { return Err(Error::Rng); }
        // Exactly one environment draw AFTER freezing the action, even for
        // Idle and endpoint laws. Integer thresholds avoid floating ambiguity.
        let draw = self.rng.next_u64();
        self.count += 1;
        let available = match self.law {
            StationaryLaw::Blocked => false,
            StationaryLaw::FullPass => true,
            StationaryLaw::Scarce => u128::from(draw) * 20 < (1_u128 << 64),
            StationaryLaw::Permeable => draw < (1_u64 << 62),
        };
        Ok(if available { TransferCondition::Available } else { TransferCondition::Blocked })
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InitialState {
    metabolism: Value,
    legacy_aif: Value,
    channel_rng: Recipe,
    provider_rng: ProviderRecipe,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ControllerState {
    schema: u32,
    channel: String,
    owner_key: String,
    activated_cycle: usize,
    last_choice_cycle: usize,
    rows: Vec<Row>,
    rng: Recipe,
    pending: RetainedPending,
    retired: bool,
    world: super::mechanics::WorldCheckpoint,
    aif_profile_present: bool,
    aif_step_present: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderState { schema: u32, law: StationaryLaw, rng: ProviderRecipe }

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CurrentState {
    metabolism: Value,
    legacy_aif: Value,
    // Required even at prefix zero; serde decode leaves the factor inactive.
    resource_factor: ResourceFactor,
    controller: ControllerState,
    provider: ProviderState,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionCheckpoint {
    schema: u32,
    mechanics_schema: u32,
    model_schema: u32,
    binding: SessionBinding,
    config: SessionConfig,
    initial: InitialState,
    current: CurrentState,
}

/// Non-Clone ownership boundary. No borrowed/replaced controller, metabolism,
/// AIF, condition or receipt can be supplied to prepare/commit/step.
pub(crate) struct ResourceSession {
    config: SessionConfig,
    initial: InitialState,
    metabolism: Metabolism,
    aif: ActiveInferenceLoop,
    controller: Controller,
    provider: Provider,
}

impl ResourceSession {
    pub(crate) fn new_component(config: SessionConfig, metabolism: Metabolism,
        aif: ActiveInferenceLoop) -> Result<Self, Error> {
        if aif.resource_profile_present() { return Err(Error::IncompatibleCheckpoint); }
        Need::observe(&metabolism)?;
        validate_aif(&aif)?;
        let initial_metabolism = to_value(&metabolism)?;
        let initial_aif = to_value(&aif)?;
        // This also rejects non-finite physiological values outside ATP: JSON
        // null/default/clamping must never become a silent component reset.
        let _: Metabolism = decode_complete(&initial_metabolism)?;
        let _: ActiveInferenceLoop = decode_complete(&initial_aif)?;
        let provider = Provider::new(config.law, config.environment_seed);
        let rng = PolicyRng::new(config.channel_seed);
        let initial = InitialState { metabolism: initial_metabolism,
            legacy_aif: initial_aif, channel_rng: rng.recipe(), provider_rng: provider.recipe() };
        let owner_key = component_key(config.binding_id);
        let controller = Controller { owner_key, activated_cycle: metabolism.cycle,
            last_choice_cycle: metabolism.cycle, rows: Vec::new(), rng,
            pending: None, retired: false,
            world: InternalResourceV1::new(&metabolism).map_err(|_| Error::Mechanical)?,
            #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None,
            aif_profile_present: false, aif_step: None };
        let mut session = Self { config, initial, metabolism, aif, controller, provider };
        let context = session.view()?.stationary_context();
        session.controller.prepare_aif_component(&mut session.aif, context,
            session.config.cost_bound)?;
        Ok(session)
    }

    pub(crate) fn view(&self) -> Result<ResourceView, Error> {
        Ok(ResourceView { sensor_schema: SENSOR_SCHEMA,
            source_schema: u64::from(MECHANICS_SCHEMA), binding_id: self.config.binding_id,
            epoch: self.config.epoch, cycle: self.metabolism.cycle,
            cue: LocalPortCue::FiniteLocalPortV1, need: Need::observe(&self.metabolism)? })
    }

    pub(crate) fn prepare(&mut self) -> Result<PreparedChoice, Error> {
        self.require_quiescent()?;
        let context = self.view()?.stationary_context();
        let previous_cycle = self.metabolism.cycle;
        self.metabolism.cycle = previous_cycle.checked_add(1).ok_or(Error::Cycle)?;
        let result = self.controller.choose_aif_component_with_epistemic(
            &self.metabolism, &mut self.aif, context, capabilities(),
            self.config.mode == EpistemicMode::Eta1);
        match result {
            Ok((choice, decision)) => Ok(PreparedChoice { choice, decision }),
            Err(error) => {
                // No policy/environment draw or effect is published on UNKNOWN.
                // The only metadata change was this component fixture boundary.
                self.metabolism.cycle = previous_cycle;
                Err(error)
            }
        }
    }

    pub(crate) fn commit(&mut self) -> Result<Report, Error> {
        if self.controller.retired { return Err(Error::Retired); }
        let choice = self.controller.pending.as_ref().ok_or(Error::NoPending)?.choice.clone();
        if self.controller.aif_step.is_none()
            || self.provider.count != self.controller.rows.len() as u64 {
            return Err(Error::Mismatch);
        }
        let condition = self.provider.next_condition()?;
        let result = self.controller.apply_aif_component(&mut self.metabolism,
            &mut self.aif, &choice, condition);
        if result.is_err() {
            // A consumed environment draw or possible physical effect is never
            // retried, reset or reported as an untouched quiescent continuation.
            self.controller.retired = true;
        }
        result
    }

    pub(crate) fn step(&mut self) -> Result<(Report, Decision), Error> {
        let prepared = self.prepare()?;
        Ok((self.commit()?, prepared.decision))
    }

    /// eta=1, eta=0, identical eta=1 sham at the same next prospective query.
    /// Uses a copied policy cursor and a disposable physiology clone; no draw,
    /// reservation, native tick, environmental effect or learning is published.
    #[cfg(test)]
    pub(crate) fn next_choice_controls(&self) -> Result<(Decision, Decision, Decision), Error> {
        self.require_quiescent()?;
        if self.controller.rows.len() >= MAX_ROWS { return Err(Error::Capacity); }
        let mut probe = self.metabolism.clone();
        probe.cycle = probe.cycle.checked_add(1).ok_or(Error::Cycle)?;
        let step = PreparedResourceStep { context: self.view()?.stationary_context(),
            certificate: self.controller.world.full_batch_certificate(&probe,
                self.controller.world.revision()).map_err(|_| Error::AifUnknown)?.into() };
        let draws = self.controller.rng.clone().next_choice()?;
        let decide = |epistemic| self.aif.decide_resource(&self.controller.owner_key,
            self.controller.world.revision(), &step, capabilities(), draws.tie, epistemic)
            .map_err(|_| Error::AifUnknown);
        Ok((decide(true)?, decide(false)?, decide(true)?))
    }

    #[cfg(test)]
    pub(crate) fn metabolism(&self) -> &Metabolism { &self.metabolism }
    #[cfg(test)]
    pub(crate) fn active_inference(&self) -> &ActiveInferenceLoop { &self.aif }
    #[cfg(test)]
    pub(crate) fn committed_count(&self) -> usize { self.controller.rows.len() }
    pub(crate) fn policy_draw_count(&self) -> u64 { self.controller.rng.draw_count() }
    #[cfg(test)]
    pub(crate) fn environment_draw_count(&self) -> u64 { self.provider.count }
    pub(crate) fn restore_binding(&self) -> SessionBinding {
        SessionBinding { binding_id: self.config.binding_id, epoch: self.config.epoch,
            completed_cycle: self.metabolism.cycle }
    }

    fn require_quiescent(&self) -> Result<(), Error> {
        let c = &self.controller;
        if c.retired || c.world.poison().is_some() { return Err(Error::Retired); }
        if c.pending.is_some() || c.aif_step.is_some() { return Err(Error::Pending); }
        if !c.aif_profile_present || !self.aif.resource_factor.as_ref().is_some_and(|f| f.active()) {
            return Err(Error::AifUnknown);
        }
        if c.rows.len() > MAX_ROWS || c.rows.len() > EXPERIENCE_CAPACITY
            || c.world.revision() != c.rows.len() as u64
            || c.rng.draw_count() != 3 * c.rows.len() as u64
            || self.provider.count != c.rows.len() as u64
            || c.last_choice_cycle != self.metabolism.cycle
            || self.metabolism.cycle.checked_sub(c.activated_cycle) != Some(c.rows.len()) {
            return Err(Error::Mismatch);
        }
        #[cfg(feature="native-repair-boundary-v1")]
        if c.boundary_debits.is_some() {super::resource_percept::observe_component(c,&self.metabolism)?;}
        Ok(())
    }

    fn checkpoint_data(&self) -> Result<SessionCheckpoint, Error> {
        self.require_quiescent()?;
        // The legacy packet cannot carry endpoint custody or repair debits.
        #[cfg(feature="native-repair-boundary-v1")]
        if self.controller.boundary_debits.is_some() {return Err(Error::IncompatibleCheckpoint);}
        let c = &self.controller;
        let factor = self.aif.resource_factor.as_ref().ok_or(Error::AifUnknown)?.clone();
        // Only a private CLONE is stripped for the unchanged legacy codec. The
        // real AIF and the REQUIRED separately stored factor remain intact.
        let mut legacy_aif = self.aif.clone();
        legacy_aif.resource_factor = None;
        Ok(SessionCheckpoint { schema: SESSION_SCHEMA, mechanics_schema: MECHANICS_SCHEMA,
            model_schema: MODEL_SCHEMA, binding: self.restore_binding(), config: self.config.clone(),
            initial: self.initial.clone(), current: CurrentState {
                metabolism: to_value(&self.metabolism)?, legacy_aif: to_value(&legacy_aif)?,
                resource_factor: factor, controller: ControllerState {
                    schema: SESSION_SCHEMA, channel: SESSION_CHANNEL.into(),
                    owner_key: c.owner_key.clone(), activated_cycle: c.activated_cycle,
                    last_choice_cycle: c.last_choice_cycle, rows: c.rows.clone(), rng: c.rng.recipe(),
                    pending: RetainedPending::Idle, retired: c.retired,
                    world: c.world.checkpoint(&self.metabolism),
                    aif_profile_present: c.aif_profile_present, aif_step_present: c.aif_step.is_some() },
                provider: ProviderState { schema: SESSION_SCHEMA,
                    law: self.provider.law, rng: self.provider.recipe() } } })
    }

    pub(crate) fn checkpoint_json(&self) -> Result<Vec<u8>, Error> {
        let bytes = encode(&self.checkpoint_data()?)?;
        if bytes.len() > MAX_BYTES { return Err(Error::Capacity); }
        Ok(bytes)
    }

    /// No live object is modified. An inactive decoded factor is never installed
    /// or manually reactivated. Genuine replay reconstructs the active model,
    /// world and both cursors, and publication occurs only after a FULL compare.
    #[cfg(test)]
    pub(crate) fn restore_json(bytes: &[u8], expected: SessionBinding) -> Result<Self, Error> {
        if bytes.is_empty() || bytes.len() > MAX_BYTES { return Err(Error::IncompatibleCheckpoint); }
        let data: SessionCheckpoint = serde_json::from_slice(bytes)
            .map_err(|_| Error::IncompatibleCheckpoint)?;
        let c = &data.current.controller;
        if data.schema != SESSION_SCHEMA || data.mechanics_schema != MECHANICS_SCHEMA
            || data.model_schema != MODEL_SCHEMA || data.binding != expected
            || data.config.binding_id != expected.binding_id || data.config.epoch != expected.epoch
            || c.schema != SESSION_SCHEMA || c.channel != SESSION_CHANNEL
            || c.rows.len() > MAX_ROWS || c.rows.len() > EXPERIENCE_CAPACITY
            || c.owner_key != component_key(expected.binding_id)
            || c.last_choice_cycle != expected.completed_cycle
            || data.current.provider.schema != SESSION_SCHEMA
            || data.current.provider.law != data.config.law
            || data.current.resource_factor.active() || !c.aif_profile_present {
            return Err(Error::IncompatibleCheckpoint);
        }
        if c.retired || c.world.poison.is_some() { return Err(Error::Retired); }
        if !matches!(c.pending, RetainedPending::Idle) || c.aif_step_present { return Err(Error::Pending); }
        let initial_m: Metabolism = decode_complete(&data.initial.metabolism)?;
        let initial_aif: ActiveInferenceLoop = decode_complete(&data.initial.legacy_aif)?;
        let current_m: Metabolism = decode_complete(&data.current.metabolism)?;
        let current_aif: ActiveInferenceLoop = decode_complete(&data.current.legacy_aif)?;
        Need::observe(&initial_m)?;
        Need::observe(&current_m)?;
        validate_aif(&initial_aif)?;
        validate_aif(&current_aif)?;
        if initial_m.cycle != c.activated_cycle || current_m.cycle != expected.completed_cycle
            || current_m.cycle.checked_sub(initial_m.cycle) != Some(c.rows.len())
            || data.initial.channel_rng.count() != 0
            || data.initial.provider_rng.count != 0
            || c.rng.count() != 3 * c.rows.len() as u64
            || data.current.provider.rng.count != c.rows.len() as u64 {
            return Err(Error::IncompatibleCheckpoint);
        }
        let current_view = ResourceView { sensor_schema: SENSOR_SCHEMA,
            source_schema: u64::from(MECHANICS_SCHEMA), binding_id: expected.binding_id,
            epoch: expected.epoch, cycle: current_m.cycle,
            cue: LocalPortCue::FiniteLocalPortV1, need: Need::observe(&current_m)? };
        data.current.resource_factor.validate_session_snapshot(&c.owner_key,
            &current_view.stationary_context(), data.config.cost_bound, c.rows.len() as u64)
            .map_err(|_| Error::IncompatibleCheckpoint)?;
        // This fresh construction belongs ONLY to disposable verification. Its
        // original recipes are checked before any row replay; no seed inference.
        let mut replay = Self::new_component(data.config.clone(), initial_m, initial_aif)?;
        if encode(&replay.initial)? != encode(&data.initial)? { return Err(Error::Rng); }
        for row in &c.rows {
            if row.choice.channel != ChannelKind::AifBetaResourceV1 { return Err(Error::IncompatibleCheckpoint); }
            let prepared = replay.prepare()?;
            if encode(&prepared.choice)? != encode(&row.choice)? { return Err(Error::IncompatibleCheckpoint); }
            let actual = replay.commit()?;
            if actual.actual != row.actual || actual.actual_net_ticks != row.net.0 {
                return Err(Error::IncompatibleCheckpoint);
            }
            let replayed_row = replay.controller.rows.last().ok_or(Error::Mismatch)?;
            if encode(replayed_row)? != encode(row)? { return Err(Error::IncompatibleCheckpoint); }
        }
        // Includes every Metabolism field, every legacy AIF matrix/counter,
        // complete factor evidence/bounds/context, rows, world ledger, original
        // and current recipes, schemas, binding, cycle and quiescence flags.
        if encode(&replay.checkpoint_data()?)? != encode(&data)? {
            return Err(Error::IncompatibleCheckpoint);
        }
        Ok(replay)
    }
}

fn capabilities() -> LocalCapabilities { LocalCapabilities { idle: true, absorption: true } }

fn component_key(id: [u8; 32]) -> String {
    let mut key = String::from("resource-session-component:");
    for byte in id { use std::fmt::Write; write!(&mut key, "{byte:02x}").expect("String write"); }
    key
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|_| Error::IncompatibleCheckpoint)
}

fn to_value<T: Serialize>(value: &T) -> Result<Value, Error> {
    serde_json::to_value(value).map_err(|_| Error::IncompatibleCheckpoint)
}

/// Canonical value equality rejects absent defaulted physiological fields,
/// ignored unknown fields, old-AIF clamping and any lossy decode. The actual
/// original structs remain the codec authority; no subset snapshot is invented.
fn decode_complete<T: DeserializeOwned + Serialize>(value: &Value) -> Result<T, Error> {
    let decoded: T = serde_json::from_value(value.clone()).map_err(|_| Error::IncompatibleCheckpoint)?;
    if encode(&to_value(&decoded)?)? != encode(value)? { return Err(Error::IncompatibleCheckpoint); }
    Ok(decoded)
}

fn validate_aif(aif: &ActiveInferenceLoop) -> Result<(), Error> {
    if aif.resource_profile_present() || aif.n_states != 8 || aif.n_observations != 8
        || aif.n_actions != 4 || aif.likelihood.shape() != [8, 8]
        || aif.transitions.len() != 4 || aif.transitions.iter().any(|t| t.shape() != [8, 8])
        || aif.preference.len() != 8 || aif.posterior.len() != 8 || aif.hard_prior.len() != 8
        || !aif.hard_prior_weight.is_finite()
        || aif.hard_prior_weight < ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT
        || aif.hard_prior_weight > 1.0
        || aif.likelihood.iter().chain(aif.transitions.iter().flat_map(|t| t.iter()))
            .chain(aif.preference.iter()).chain(aif.posterior.iter()).chain(aif.hard_prior.iter())
            .any(|v| !v.is_finite()) {
        return Err(Error::IncompatibleCheckpoint);
    }
    Ok(())
}

#[cfg(test)]
#[path = "resource_session_tests.rs"]
mod tests;
