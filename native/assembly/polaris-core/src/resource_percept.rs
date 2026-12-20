//! SOURCE_ONLY / NOT_RUN: experimental, explicit opt-in on the existing channel.
//! This read-only boundary prepares ordinary input; it does not run a forward,
//! create an EffectivePerceptReceipt, learn, choose, or change retained state.
//! The lifecycle's real forward must still supply its own exact learning receipt.

use super::{Action, Controller, Error, Need, NetEnergy, Organism, Metabolism,
    ATTEMPT_COST_TICKS, MAX_PORTION_TICKS, MAX_NET_TICKS, MAX_TICKS,
    FIELD_LEN, EXPERIENCE_CAPACITY, energy_value, observe_context, ticks,
    validate_context};
use serde::Serialize;

pub const RESOURCE_PERCEPT_CONTRACT: &str = "internal_resource_percept_v1";
const AMBIENT_CHANNELS: usize = 18;
const SEED_CHANNELS: usize = 32;
const SIGNAL_SCALE: f64 = 0.125;

/// Exact observed physical scalars. There is deliberately no outcome reason,
/// hidden reserve/condition, expected action, policy draw, schedule or owner key.
/// No caller constructor or Deserialize: this is projected from a committed row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ObservedConsequence {
    action: Action,
    cost_ticks: u64,
    received_ticks: u64,
    net_ticks: i64,
}
impl ObservedConsequence {
    pub fn action(self) -> Action { self.action }
    pub fn cost_ticks(self) -> u64 { self.cost_ticks }
    pub fn received_ticks(self) -> u64 { self.received_ticks }
    pub fn net_ticks(self) -> i64 { self.net_ticks }
}

/// Validation/audit metadata, never extra numerical percept features. Exact
/// ticks survive here even when the explicitly lossy f32 input cannot retain them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ResourcePerceptMetadata {
    pub contract: &'static str,
    pub completed_cycle: usize,
    pub next_cycle: usize,
    pub committed_revision: u64,
    pub need: Need,
    pub previous: Option<ObservedConsequence>,
}

/// Private wire scalars, never a public ObservedConsequence constructor.
#[cfg(feature="native-resource-restart-v1")]
#[derive(Clone,Copy,PartialEq,Eq,Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedConsequence {
    action:Action,
    cost_ticks:u64,
    received_ticks:u64,
    net_ticks:i64,
}
#[cfg(feature="native-resource-restart-v1")]
impl RecordedConsequence {
    fn capture(o:ObservedConsequence)->Self {Self {action:o.action,cost_ticks:o.cost_ticks,
        received_ticks:o.received_ticks,net_ticks:o.net_ticks}}
}

/// Input-boundary data only. Caller binds the expected values to its complete
/// operation/runtime journal; this DTO neither observes nor advances an owner.
#[cfg(feature="native-resource-restart-v1")]
#[derive(Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct RecordedMetadata {
    contract:String,
    completed_cycle:usize,
    next_cycle:usize,
    committed_revision:u64,
    need:Need,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    previous:Option<RecordedConsequence>,
}
#[cfg(feature="native-resource-restart-v1")]
impl RecordedMetadata {
    pub(in crate::internal_resource_choice) fn capture(m:&ResourcePerceptMetadata)->Self {
        Self {contract:m.contract.into(),completed_cycle:m.completed_cycle,next_cycle:m.next_cycle,
            committed_revision:m.committed_revision,need:m.need,
            previous:m.previous.map(RecordedConsequence::capture)}
    }
    pub(in crate::internal_resource_choice) fn restore(self,expected_completed:usize,
        expected_next:usize,expected_revision:u64,input_atp_bits:u32,input_capacity_bits:u32,
        previous:Option<&super::Receipt>)->Result<ResourcePerceptMetadata,Error> {
        if self.contract!=RESOURCE_PERCEPT_CONTRACT {return Err(Error::IncompatibleCheckpoint);}
        if self.completed_cycle!=expected_completed || self.next_cycle!=expected_next
            || expected_completed.checked_add(1)!=Some(expected_next) {return Err(Error::Cycle);}
        if self.committed_revision!=expected_revision {return Err(Error::Mismatch);}
        validate_need(self.need)?;
        if self.need.atp_ticks!=ticks(f32::from_bits(input_atp_bits))?
            || self.need.capacity_ticks!=ticks(f32::from_bits(input_capacity_bits))? {return Err(Error::Energy);}
        let observed=match (expected_revision,previous,self.previous) {
            (0,None,None)=>None,
            (revision,Some(r),Some(recorded)) if revision>0=>{
                if r.cycle!=expected_completed || r.revision_after!=revision
                    || r.revision_before.checked_add(1)!=Some(revision) {return Err(Error::Mismatch);}
                // Current input ATP may include a lawful intervening repair debit.
                // Do not replace this historical receipt or equate its ATP to current Need.
                let actual=ObservedConsequence {action:r.action,cost_ticks:r.actual_cost_ticks,
                    received_ticks:r.actual_received_ticks,net_ticks:NetEnergy::from_receipt(r)?.0};
                validate_observed(actual)?;
                if RecordedConsequence::capture(actual)!=recorded {return Err(Error::Mismatch);}
                Some(actual)
            },
            _=>return Err(Error::Mismatch),
        };
        Ok(ResourcePerceptMetadata {contract:RESOURCE_PERCEPT_CONTRACT,
            completed_cycle:expected_completed,next_cycle:expected_next,
            committed_revision:expected_revision,need:self.need,previous:observed})
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerceptInputVariant {
    /// Preserve the caller's complete original ambient input, bit for bit.
    AmbientBaseline,
    CoupledV1,
    /// Identical arithmetic and bits to CoupledV1; no extra world or RNG query.
    ExactCoupledShamV1,
}

/// A transient read-only borrow of the supplied actual organism and controller.
/// Mutable operations on either are excluded while this view is still in use.
/// This is neither an ownership certificate nor a native-forward receipt. It
/// inherits the channel's owner-key check; same-key replicas require the existing
/// atomic restore/custody boundary, which this source-only API does not establish.
///
/// The adapter must encode immediately before its next ordinary run_cycle and
/// revalidate its retained boundary if it stores input for later. A copied Vec
/// is ordinary data and deliberately carries no authority or freshness claim.
/// ```compile_fail
/// use polaris_core::{internal_resource_choice::{Controller, PerceptInputVariant}, lifecycle::Organism};
/// fn no_owner_change(c: &Controller, org: &mut Organism, input: &mut [f32]) {
///     let percept = c.resource_percept_before_run_cycle(org).unwrap();
///     org.metabolism.drain(1.0);
///     percept.encode_into(input, PerceptInputVariant::CoupledV1).unwrap();
/// }
/// ```
pub struct ResourcePercept<'a> {
    _controller: &'a Controller,
    organism: &'a Organism,
    metadata: ResourcePerceptMetadata,
}
impl ResourcePercept<'_> {
    pub fn current_need(&self) -> Need { self.metadata.need }
    pub fn previous_observed(&self) -> Option<ObservedConsequence> { self.metadata.previous }
    pub fn metadata(&self) -> ResourcePerceptMetadata { self.metadata }

    /// Preserve input[0..18] and input[32..] exactly. Only paired channels 18..32
    /// are assigned, after all validation succeeds; a refusal leaves input intact.
    /// No clipping, sanitization, alternate need normalization, or gain adjustment.
    pub fn encode_into(&self, input: &mut [f32], variant: PerceptInputVariant)
        -> Result<(), Error> {
        encode_values(input, self.organism.cell.d_model, self.metadata, variant)
    }
}

impl Controller {
    /// Observe at the quiescent completed boundary, before the NEXT native call.
    /// Never accept pending evidence, replay caller receipts, or convert a stale
    /// last row to absence. Absence is valid only at exact unused activation.
    pub fn resource_percept_before_run_cycle<'a>(&'a self, org: &'a Organism)
        -> Result<ResourcePercept<'a>, Error> {
        self.check_owner(org)?; // actual shape, key and organism/metabolism cycle
        let metadata = observe_component(self, &org.metabolism)?;
        let current_context = observe_context(org, metadata.need)?;
        validate_current_context(self, &current_context, metadata.need)?;
        Ok(ResourcePercept { _controller: self, organism: org, metadata })
    }
}

// Shared pure checks for component fixtures; not a public observation/import API.
pub(super) fn observe_component(c: &Controller, m: &Metabolism) -> Result<ResourcePerceptMetadata, Error> {
    if c.retired { return Err(Error::Retired); }
    if c.pending.is_some() { return Err(Error::Pending); }
    #[cfg(feature="native-repair-boundary-v1")]
    if c.aif_step.is_some() { return Err(Error::Pending); }
    if c.world.poison().is_some() { return Err(Error::Retired); }
    if c.rows.len() > EXPERIENCE_CAPACITY { return Err(Error::Capacity); }
    if m.cycle != c.last_choice_cycle || c.activated_cycle > m.cycle {
        return Err(Error::Cycle);
    }
    let revision = c.rows.len() as u64;
    if c.world.revision() != revision { return Err(Error::Mismatch); }
    if c.rng.draw_count() != 3 * revision { return Err(Error::Rng); }
    let need = Need::observe(m)?;
    let recorded_atp=c.rows.last().map(|r|r.actual.atp_after_bits).unwrap_or(m.atp.to_bits());
    #[cfg(feature="native-repair-boundary-v1")]
    let expected_atp=c.repair_boundary_atp()?.unwrap_or(recorded_atp);
    #[cfg(not(feature="native-repair-boundary-v1"))]
    let expected_atp=recorded_atp;
    if expected_atp!=m.atp.to_bits() { return Err(Error::Mismatch); }
    let world = c.world.checkpoint(m); // validation only; never passed to encoder
    if world.first_cycle != c.activated_cycle { return Err(Error::Mismatch); }
    let previous = match c.rows.last() {
        None => {
            if m.cycle != c.activated_cycle || world.last_cycle.is_some()
                || world.reserve_ticks != super::mechanics::INITIAL_RESERVE_TICKS
                || world.dissipated_ticks != 0 {
                return Err(Error::Mismatch);
            }
            None
        }
        Some(last) => {
            let r = &last.actual;
            if last.choice.cycle != m.cycle || r.cycle != m.cycle
                || m.cycle <= c.activated_cycle || world.last_cycle != Some(m.cycle) {
                return Err(Error::Cycle);
            }
            if last.choice.sequence != revision || r.revision_after != revision
                || r.revision_before.checked_add(1) != Some(revision)
                || r.action != last.choice.action
                || energy_value(last.choice.need.capacity_ticks)?.to_bits() != m.atp_max.to_bits()
                || ticks(f32::from_bits(r.atp_before_bits))? != last.choice.need.atp_ticks
                || r.reserve_after_ticks != world.reserve_ticks
                || r.dissipated_after_ticks != world.dissipated_ticks
                || r.reserve_before_ticks.checked_sub(r.actual_received_ticks)
                    != Some(r.reserve_after_ticks)
                || r.dissipated_before_ticks.checked_add(r.actual_cost_ticks)
                    != Some(r.dissipated_after_ticks) {
                return Err(Error::Mismatch);
            }
            validate_need(last.choice.need)?;
            validate_context(&last.context, last.choice.need)?;
            let net = NetEnergy::from_receipt(r)?;
            if net != last.net { return Err(Error::Mismatch); }
            let observed = ObservedConsequence { action: r.action,
                cost_ticks: r.actual_cost_ticks, received_ticks: r.actual_received_ticks,
                net_ticks: net.0 };
            validate_observed(observed)?;
            let expected_cost = if r.action == Action::RequestLocalAbsorption
                && last.choice.need.atp_ticks >= ATTEMPT_COST_TICKS {
                ATTEMPT_COST_TICKS
            } else { 0 };
            if observed.cost_ticks != expected_cost { return Err(Error::Mismatch); }
            Some(observed)
        }
    };
    Ok(ResourcePerceptMetadata { contract: RESOURCE_PERCEPT_CONTRACT,
        completed_cycle: m.cycle, next_cycle: m.cycle.checked_add(1).ok_or(Error::Cycle)?,
        committed_revision: revision, need, previous })
}

fn validate_current_context(c: &Controller, current: &[f64], need: Need) -> Result<(), Error> {
    validate_context(current, need)?;
    if let Some(last) = c.rows.last() {
        // Need changed through actual mechanics; only compare retained field terms.
        if !current[..FIELD_LEN].iter().zip(&last.context[..FIELD_LEN])
            .all(|(a, b)| a.to_bits() == b.to_bits()) {
            return Err(Error::Mismatch);
        }
    }
    Ok(())
}

fn validate_need(need: Need) -> Result<(), Error> {
    if need.capacity_ticks > MAX_TICKS || need.atp_ticks > need.capacity_ticks
        || need.capacity_ticks.checked_sub(need.atp_ticks) != Some(need.deficit_ticks)
        || need.desired_net_ticks != (need.deficit_ticks as i64).min(MAX_NET_TICKS) {
        return Err(Error::Energy);
    }
    Ok(())
}

fn validate_observed(o: ObservedConsequence) -> Result<(), Error> {
    if (o.cost_ticks != 0 && o.cost_ticks != ATTEMPT_COST_TICKS)
        || o.received_ticks > MAX_PORTION_TICKS
        || o.net_ticks != o.received_ticks as i64 - o.cost_ticks as i64
        || !(-(ATTEMPT_COST_TICKS as i64)..=MAX_NET_TICKS).contains(&o.net_ticks)
        || (o.action == Action::Idle && (o.cost_ticks != 0 || o.received_ticks != 0))
        || (o.cost_ticks == 0 && o.received_ticks != 0) {
        return Err(Error::Mismatch);
    }
    Ok(())
}

fn encode_values(input: &mut [f32], expected_dim: usize, metadata: ResourcePerceptMetadata,
    variant: PerceptInputVariant) -> Result<(), Error> {
    if input.len() != expected_dim || expected_dim < SEED_CHANNELS { return Err(Error::Shape); }
    if input.iter().any(|value| !value.is_finite()) { return Err(Error::NonFinite); }
    validate_need(metadata.need)?;
    let need = metadata.need.coordinates(); // unchanged ATP/capacity and deficit/2048
    let (received, cost, net, action, present) = match metadata.previous {
        None => (0.0, 0.0, 0.0, 0.0, 0.0),
        Some(o) => {
            validate_observed(o)?;
            (o.received_ticks as f64 / MAX_PORTION_TICKS as f64,
                o.cost_ticks as f64 / ATTEMPT_COST_TICKS as f64,
                o.net_ticks as f64 / MAX_PORTION_TICKS as f64,
                match o.action { Action::Idle => 0.0, Action::RequestLocalAbsorption => 1.0 },
                1.0)
        }
    };
    // Order is part of v1: ATP fraction, deficit/2048, received/10, cost/1,
    // net/10, prior action, prior presence. Counter metadata never enters here.
    let coordinates = [need[0], need[1], received, cost, net, action, present];
    if coordinates.iter().any(|value| !value.is_finite() || value.abs() > 1.0) {
        return Err(Error::NonFinite);
    }
    if variant == PerceptInputVariant::AmbientBaseline { return Ok(()); }
    // Coupled and exact sham deliberately use this one arithmetic path.
    for (index, value) in coordinates.into_iter().enumerate() {
        let readout = (value * SIGNAL_SCALE) as f32; // explicit lossy f64 -> f32
        input[AMBIENT_CHANNELS + 2 * index] = readout;
        input[AMBIENT_CHANNELS + 2 * index + 1] = -readout;
    }
    Ok(())
}

#[cfg(test)]
#[path = "resource_percept_tests.rs"]
mod tests;
