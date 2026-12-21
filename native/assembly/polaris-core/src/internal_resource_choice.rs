//! New opt-in internal channel, SOURCE_ONLY / NOT_RUN. No lifecycle hook.
//! Legacy field access is read-only after the caller's real run_cycle.
//! The default-off observable adapter borrows an actual native-cycle collector.
//! This module never constructs an Organism or issues Original/outward receipts.

#[path = "resource_choice_mechanics.rs"]
pub(crate) mod mechanics;
#[path = "resource_choice_rng.rs"]
pub(crate) mod policy_rng;
#[cfg(feature = "native-repair-boundary-v1")]
#[path = "resource_boundary_debit.rs"]
mod boundary_debit;
#[path = "resource_percept.rs"]
mod resource_percept;
#[cfg(feature = "resource-session-v1")]
#[path = "resource_session.rs"]
pub mod resource_session;
pub use resource_percept::{ObservedConsequence, PerceptInputVariant, ResourcePercept,
    ResourcePerceptMetadata, RESOURCE_PERCEPT_CONTRACT};

use crate::field_action_experience::{query_numeric_rows, NumericRowView, EXPERIENCE_CAPACITY};
use crate::field_action_session::{Action as QueryAction, ExperienceChoiceReason,
    EXPERIENCE_EXPLORATION_THRESHOLD};
use crate::lifecycle::Organism;
use crate::metabolism::Metabolism;
use mechanics::{InternalResourceV1, FixedRequest, ATTEMPT_COST_TICKS,
    MAX_PORTION_TICKS, TICKS_PER_ENERGY};
use policy_rng::{Draws, PolicyRng, Recipe};
use serde::{Deserialize, Serialize};
pub use mechanics::{Action, Outcome, TransferCondition, Receipt};

pub const CHANNEL: &str = "internal_resource_choice_v1";
const FIELD_LEN: usize = 24 * 24 * 32;
const CONTEXT_LEN: usize = FIELD_LEN + 2;
const MAX_TICKS: u64 = 2048 * TICKS_PER_ENERGY;
const MAX_NET_TICKS: i64 = (MAX_PORTION_TICKS - ATTEMPT_COST_TICKS) as i64;
const SCHEMA: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape, Energy, NonFinite, OwnerMismatch, Cycle, Pending, NoPending,
    Capacity, Allocation, Query, Rng, Mismatch, Mechanical, Retired,
    MissingCheckpoint, IncompatibleCheckpoint,
    #[cfg(feature = "aif-resource-beta-v1")]
    AifUnknown,
}

/// Exact physical need, also included quantitatively in context and goal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Need {
    pub atp_ticks: u64,
    pub capacity_ticks: u64,
    pub deficit_ticks: u64,
    pub desired_net_ticks: i64,
}
impl Need {
    pub(crate) fn observe(m: &Metabolism) -> Result<Self, Error> {
        let atp_ticks = ticks(m.atp)?;
        let capacity_ticks = ticks(m.atp_max)?;
        if atp_ticks > capacity_ticks { return Err(Error::Energy); }
        let deficit_ticks = capacity_ticks - atp_ticks;
        Ok(Self { atp_ticks, capacity_ticks, deficit_ticks,
            desired_net_ticks: (deficit_ticks as i64).min(MAX_NET_TICKS) })
    }
    pub(crate) fn coordinates(self) -> [f64; 2] {
        [if self.capacity_ticks == 0 { 0.0 }
            else { self.atp_ticks as f64 / self.capacity_ticks as f64 },
            self.deficit_ticks as f64 / MAX_TICKS as f64]
    }
}

/// Exact actual signed net transfer, never a position or a choice reward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
struct NetEnergy(i64);
impl NetEnergy {
    fn from_receipt(r: &Receipt) -> Result<Self, Error> {
        if r.actual_received_ticks > MAX_PORTION_TICKS || r.actual_cost_ticks > ATTEMPT_COST_TICKS {
            return Err(Error::Mismatch);
        }
        let net = r.actual_received_ticks as i64 - r.actual_cost_ticks as i64;
        let observed = ticks(f32::from_bits(r.atp_after_bits))? as i64
            - ticks(f32::from_bits(r.atp_before_bits))? as i64;
        if net != observed || !(-(ATTEMPT_COST_TICKS as i64)..=MAX_NET_TICKS).contains(&net) {
            return Err(Error::Mismatch);
        }
        Ok(Self(net))
    }
    fn units(self) -> f64 { self.0 as f64 / TICKS_PER_ENERGY as f64 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelKind {
    #[serde(rename = "internal_resource_choice_v1")]
    InternalResourceChoiceV1,
    #[cfg(feature = "aif-resource-beta-v1")]
    #[serde(rename = "aif_beta_resource_v1")]
    AifBetaResourceV1,
}

/// Public decision contains no exact field, RNG seed, or hidden condition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    pub channel: ChannelKind,
    pub sequence: u64,
    pub cycle: usize,
    pub action: Action,
    pub reason: ExperienceChoiceReason,
    #[serde(deserialize_with = "required_option")]
    pub score: Option<f64>,
    pub need: Need,
}
impl Choice { pub fn channel(&self) -> &'static str {
    match self.channel {
        ChannelKind::InternalResourceChoiceV1 => CHANNEL,
        #[cfg(feature = "aif-resource-beta-v1")]
        ChannelKind::AifBetaResourceV1 => "aif_beta_resource_v1",
    }
} }

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Report {
    pub channel: &'static str,
    pub choice: Choice,
    pub actual: Receipt,
    pub actual_net_ticks: i64,
    pub memory_len: usize,
}

/// Read-only counterfactual decisions, not alternative outcomes/trajectories.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecisionControls {
    pub channel: &'static str,
    pub sequence: u64,
    pub memory_off_action: Action,
    pub memory_off_reason: ExperienceChoiceReason,
    pub sham_action: Action,
    pub sham_reason: ExperienceChoiceReason,
    pub sham_score: Option<f64>,
    pub sham_definition: &'static str,
}

// These types intentionally lack Debug: a public report must not dump memory.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row { choice: Choice, context: Vec<f64>, draws: Draws, actual: Receipt, net: NetEnergy }
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pending {
    choice: Choice, context: Vec<f64>, draws: Draws, memory_revision: u64,
    atp_bits: u32, capacity_bits: u32, world_revision: u64,
    reserve_before: u64, dissipated_before: u64,
    #[serde(deserialize_with = "required_option")]
    observed: Option<Receipt>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "phase", content = "data", deny_unknown_fields)]
enum RetainedPending { Idle, Chosen(Pending) }

/// Private data only. Future serialization belongs inside one bounded atomic
/// owner+world+channel envelope; this type confers no restore/custody authority.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    schema: u32, channel: String, owner_key: String, activated_cycle: usize,
    last_choice_cycle: usize, rows: Vec<Row>, rng: Recipe, pending: RetainedPending,
    retired: bool, world: mechanics::WorldCheckpoint,
}

pub struct Controller {
    owner_key: String, activated_cycle: usize, last_choice_cycle: usize,
    rows: Vec<Row>, rng: PolicyRng, pending: Option<Pending>, retired: bool,
    world: InternalResourceV1,
    #[cfg(feature = "native-repair-boundary-v1")]
    boundary_debits: Option<boundary_debit::Ledger>,
    // Fixed at construction; deliberately absent from the legacy checkpoint.
    // In-memory opt-in custody, deliberately absent from every legacy codec.
    #[cfg(feature = "aif-resource-beta-v1")]
    aif_profile_present: bool,
    #[cfg(feature = "aif-resource-beta-v1")]
    aif_step: Option<crate::active_inference::resource::PreparedResourceStep>,
}

/// Non-Clone, linear capability for this exact borrowed owner and controller.
/// No owner parameter on apply: another matching copy cannot be substituted.
/// Dropping the step retains pending evidence/draws; the controller stays blocked.
/// ```compile_fail
/// use polaris_core::{internal_resource_choice::{Controller, TransferCondition}, lifecycle::Organism};
/// fn cannot_swap(c: &mut Controller, a: &mut Organism, b: &mut Organism) {
///     let step = c.choose_after_run_cycle(a).unwrap();
///     step.apply(b, TransferCondition::Blocked); // no substitute-owner argument
/// }
/// ```
/// ```compile_fail
/// use polaris_core::{internal_resource_choice::{Controller, TransferCondition}, lifecycle::Organism};
/// fn cannot_repeat(c: &mut Controller, a: &mut Organism) {
///     let step = c.choose_after_run_cycle(a).unwrap();
///     step.apply(TransferCondition::Blocked);
///     step.apply(TransferCondition::Blocked); // consumed on first apply
/// }
/// ```
/// ```compile_fail
/// use polaris_core::{internal_resource_choice::{Controller, TransferCondition}, lifecycle::Organism};
/// fn cannot_mutate_while_pending(c: &mut Controller, a: &mut Organism) {
///     let step = c.choose_after_run_cycle(a).unwrap();
///     a.metabolism.drain(1.0); // owner exclusively borrowed by pending step
///     step.apply(TransferCondition::Blocked);
/// }
/// ```
#[must_use = "dropping a frozen step leaves the channel pending and unusable"]
pub struct PendingStep<'a> {
    controller: &'a mut Controller,
    org: &'a mut Organism,
    choice: Choice,
}
impl PendingStep<'_> {
    pub fn choice(&self) -> &Choice { &self.choice }
    pub fn decision_controls(&self) -> Result<DecisionControls, Error> {
        let p = self.controller.pending.as_ref().ok_or(Error::NoPending)?;
        decision_controls(&self.controller.rows, p)
    }
    pub fn apply(self, condition: TransferCondition) -> Result<Report, Error> {
        self.controller.apply_and_commit(self.org, &self.choice, condition)
    }
    pub fn checkpoint_data(&self) -> Result<Checkpoint, Error> {
        self.controller.checkpoint_data(self.org)
    }
}

impl Controller {
    /// Explicit one-time opt-in for an existing owner. NEVER called on restore.
    /// The seed is a required new-channel input, not an inferred organism seed.
    pub fn activate_existing(org: &Organism, explicit_channel_seed: u64) -> Result<Self, Error> {
        if org.active_inference.as_ref().is_some_and(|a| a.resource_profile_present()) {
            return Err(Error::IncompatibleCheckpoint);
        }
        check_shape(org)?;
        Need::observe(&org.metabolism)?;
        Ok(Self { owner_key: org.soul.pubkey_hex(), activated_cycle: org.cycle,
            last_choice_cycle: org.cycle, rows: Vec::new(),
            rng: PolicyRng::new(explicit_channel_seed), pending: None, retired: false,
            world: InternalResourceV1::new(&org.metabolism).map_err(|_| Error::Mechanical)?,
            #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None,
            #[cfg(feature = "aif-resource-beta-v1")] aif_profile_present: false,
            #[cfg(feature = "aif-resource-beta-v1")] aif_step: None })
    }

    /// Call immediately after the actual run_cycle. No forward, tick or seed.
    /// The hidden condition has no path into this signature or retrieval.
    pub fn choose_after_run_cycle<'a>(&'a mut self, org: &'a mut Organism)
        -> Result<PendingStep<'a>, Error> {
        self.check_owner(org)?;
        self.reject_present_aif(org.active_inference.as_ref())?;
        if self.retired { return Err(Error::Retired); }
        if self.pending.is_some() { return Err(Error::Pending); }
        if self.rows.len() >= EXPERIENCE_CAPACITY { return Err(Error::Capacity); }
        if org.cycle <= self.last_choice_cycle { return Err(Error::Cycle); }
        if self.world.poison().is_some() || self.world.revision() != self.rows.len() as u64 {
            return Err(Error::Mismatch);
        }
        if self.rng.draw_count() != 3 * self.rows.len() as u64 { return Err(Error::Rng); }
        let need = Need::observe(&org.metabolism)?;
        let context = observe_context(org, need)?;
        self.rows.try_reserve(1).map_err(|_| Error::Allocation)?;
        // Prepare on a private RNG copy. Failed admission consumes no draw;
        // successful admission commits exactly the three draws, every branch.
        let mut rng = self.rng.clone();
        let draws = rng.next_choice()?;
        let (action, reason, score) = select(&self.rows, &context, need, draws)?;
        let choice = Choice { channel: ChannelKind::InternalResourceChoiceV1, sequence: self.rows.len() as u64 + 1, cycle: org.cycle,
            action, reason, score, need };
        self.pending = Some(Pending { choice: choice.clone(), context, draws,
            memory_revision: self.rows.len() as u64,
            atp_bits: org.metabolism.atp.to_bits(), capacity_bits: org.metabolism.atp_max.to_bits(),
            world_revision: self.world.revision(), reserve_before: self.world.reserve_ticks(),
            dissipated_before: self.world.dissipated_ticks(), observed: None });
        self.rng = rng;
        self.last_choice_cycle = org.cycle;
        Ok(PendingStep { controller: self, org, choice })
    }

    /// Only this path can append an experience. The outcome is obtained from
    /// actual mechanics under one exclusive call, never supplied by a caller.
    /// Host code supplies the hidden condition only after choice is frozen.
    fn apply_and_commit(&mut self, org: &mut Organism, choice: &Choice,
        condition: TransferCondition) -> Result<Report, Error> {
        self.check_owner(org)?;
        if self.retired { return Err(Error::Retired); }
        let p = self.pending.as_ref().ok_or(Error::NoPending)?;
        // V2 holds the same exclusive owner borrow from its single frozen
        // post-native observation through effect; it does not re-read the field.
        let reobserve = true;
        if reobserve && observe_context(org, p.choice.need)? != p.context {
            return Err(Error::Mismatch);
        }
        // The legacy owner entry has no admitted sensor/custody path yet.
        self.reject_present_aif(org.active_inference.as_ref())?;
        self.apply_pending_mechanics(&mut org.metabolism, choice, condition)
    }

    // Component-only seam for source fixtures, never an external receipt import.
    fn apply_pending_mechanics(&mut self, m: &mut Metabolism, choice: &Choice,
        condition: TransferCondition) -> Result<Report, Error> {
        if self.retired { return Err(Error::Retired); }
        let p = self.pending.as_ref().ok_or(Error::NoPending)?;
        if p.choice != *choice || p.observed.is_some()
            || p.memory_revision != self.rows.len() as u64
            || m.cycle != p.choice.cycle || m.atp.to_bits() != p.atp_bits
            || m.atp_max.to_bits() != p.capacity_bits
            || self.world.revision() != p.world_revision
            || self.world.reserve_ticks() != p.reserve_before
            || self.world.dissipated_ticks() != p.dissipated_before {
            return Err(Error::Mismatch);
        }
        // Set the observable in-flight latch before the actual effect. An unwind
        // cannot make this channel silently retry a partially completed action.
        // Any post-effect error retires this channel. It cannot retry the effect.
        let result = self.world.apply(m, FixedRequest {
            expected_revision: p.world_revision, cycle: p.choice.cycle, action: p.choice.action,
        }, condition);
        let actual = match result {
            Ok(actual) => actual,
            Err(_) => { self.retired = true; return Err(Error::Mechanical); }
        };
        self.pending.as_mut().ok_or(Error::NoPending)?.observed = Some(actual);
        let p = self.pending.as_ref().ok_or(Error::NoPending)?;
        let valid = validate_actual(p, &actual, m, &self.world);
        let net = match valid {
            Ok(net) => net,
            Err(error) => { self.retired = true; return Err(error); }
        };
        if self.rows.capacity() <= self.rows.len() {
            self.retired = true;
            return Err(Error::Allocation);
        }
        // All fallible work is over. Context moves; no clone/allocation here.
        let p = self.pending.take().ok_or(Error::NoPending)?;
        let report = Report { channel: p.choice.channel(), choice: p.choice.clone(), actual,
            actual_net_ticks: net.0, memory_len: self.rows.len() + 1 };
        self.rows.push(Row { choice: p.choice, context: p.context, draws: p.draws, actual, net });
        Ok(report)
    }

    pub fn committed_count(&self) -> usize { self.rows.len() }

    /// Monotonic failure retirement. Preserve all pending/rows/draws/world data.
    pub fn retire_after_harness_failure(&mut self) { self.retired = true; }

    /// Bind a particular source-admitted run without exposing the RNG seed.
    pub fn validate_harness_binding(&self, activated_cycle: usize, explicit_seed: u64,
        completed_cycle: usize) -> Result<(), Error> {
        if self.retired || self.pending.is_some() || self.activated_cycle != activated_cycle
            || self.last_choice_cycle != completed_cycle || !self.rng.matches_seed(explicit_seed)
            || self.rng.draw_count() != 3 * self.rows.len() as u64
            || completed_cycle.checked_sub(activated_cycle) != Some(self.rows.len())
            || self.rows.iter().enumerate().any(|(index, row)|
                activated_cycle.checked_add(index + 1) != Some(row.choice.cycle)) {
            return Err(Error::IncompatibleCheckpoint);
        }
        Ok(())
    }

    fn check_owner(&self, org: &Organism) -> Result<(), Error> {
        check_shape(org)?;
        if org.soul.pubkey_hex() != self.owner_key { return Err(Error::OwnerMismatch); }
        Ok(())
    }

    /// Diagnostic data extraction, including an invalid post-native body. Export
    /// does not imply owner/shape validity or permission to resume; strict checks
    /// remain on choose/apply/restore. The paired envelope preserves actual data.
    pub fn checkpoint_data(&self, org: &Organism) -> Result<Checkpoint, Error> {
        self.reject_present_aif(org.active_inference.as_ref())?;
        self.checkpoint_component(&org.metabolism)
    }

    fn reject_present_aif(&self, aif: Option<&crate::active_inference::ActiveInferenceLoop>)
        -> Result<(), Error> {
        if aif.is_some_and(|a| a.resource_profile_present()) {
            return Err(Error::IncompatibleCheckpoint);
        }
        #[cfg(feature = "aif-resource-beta-v1")]
        if self.aif_profile_present || self.aif_step.is_some()
            || self.rows.iter().any(|r| r.choice.channel == ChannelKind::AifBetaResourceV1) {
            return Err(Error::IncompatibleCheckpoint);
        }
        Ok(())
    }

    fn checkpoint_component(&self, m: &Metabolism) -> Result<Checkpoint, Error> {
        self.reject_present_aif(None)?;
        Ok(Checkpoint { schema: SCHEMA, channel: CHANNEL.into(), owner_key: self.owner_key.clone(),
            activated_cycle: self.activated_cycle, last_choice_cycle: self.last_choice_cycle,
            rows: self.rows.clone(), rng: self.rng.recipe(),
            pending: match &self.pending { None => RetainedPending::Idle,
                Some(p) => RetainedPending::Chosen(p.clone()) },
            retired: self.retired, world: self.world.checkpoint(m) })
    }

    /// Resume only a validated idle channel from the same atomic owner payload.
    /// Caller supplies the owner decoded from that composite envelope. Validation
    /// proves data consistency, not history authenticity or Original authority.
    /// Borrowing data retains pending/retired evidence intact on refusal.
    pub fn restore(org: &Organism, data: Option<&Checkpoint>) -> Result<Self, Error> {
        // Presence is checked before shape/history, including a zero-row profile.
        if org.active_inference.as_ref().is_some_and(|a| a.resource_profile_present()) {
            return Err(Error::IncompatibleCheckpoint);
        }
        check_shape(org)?;
        let data = data.ok_or(Error::MissingCheckpoint)?;
        let restored = Self::restore_component_data(&org.soul.pubkey_hex(), &org.metabolism, data)?;
        if let Some(last) = data.rows.last() {
            if last.choice.cycle == org.cycle {
                let current = observe_context(org, Need::observe(&org.metabolism)?)?;
                if !current[..FIELD_LEN].iter().zip(&last.context[..FIELD_LEN])
                    .all(|(a, b)| a.to_bits() == b.to_bits()) {
                    return Err(Error::IncompatibleCheckpoint);
                }
            }
        }
        Ok(restored)
    }

    // No owner constructors: this seam validates exact component/history data.
    // The external composite decoder owns bounded bytes and atomic publication.
    fn restore_component_data(owner_key: &str, m: &Metabolism, data: &Checkpoint)
        -> Result<Self, Error> {
        if data.schema != SCHEMA || data.channel != CHANNEL || data.rows.len() > EXPERIENCE_CAPACITY
            || data.owner_key != owner_key || data.activated_cycle > m.cycle
            || data.last_choice_cycle != m.cycle {
            return Err(Error::IncompatibleCheckpoint);
        }
        if data.retired || data.world.poison.is_some() { return Err(Error::Retired); }
        if !matches!(data.pending, RetainedPending::Idle) { return Err(Error::Pending); }
        if data.rng.count() != 3 * data.rows.len() as u64 { return Err(Error::Rng); }
        let world = InternalResourceV1::restore_component(data.world.clone(), m)
            .map_err(|_| Error::IncompatibleCheckpoint)?;
        let rng = validate_history(data)?;
        let last = data.rows.last();
        let last_cycle = last.map(|r| r.choice.cycle);
        if data.last_choice_cycle != last_cycle.unwrap_or(data.activated_cycle)
            || data.world.first_cycle != data.activated_cycle
            || data.world.last_cycle != last_cycle || data.world.revision != data.rows.len() as u64
            || data.world.reserve_ticks != last.map(|r| r.actual.reserve_after_ticks)
                .unwrap_or(mechanics::INITIAL_RESERVE_TICKS)
            || data.world.dissipated_ticks != last.map(|r| r.actual.dissipated_after_ticks).unwrap_or(0) {
            return Err(Error::IncompatibleCheckpoint);
        }
        if let Some(last) = last {
            if last.choice.cycle == m.cycle && (last.actual.atp_after_bits != m.atp.to_bits()
                || energy_value(last.choice.need.capacity_ticks)?.to_bits() != m.atp_max.to_bits()) {
                return Err(Error::IncompatibleCheckpoint);
            }
        }
        Ok(Self { owner_key: data.owner_key.clone(), activated_cycle: data.activated_cycle,
            last_choice_cycle: data.last_choice_cycle, rows: data.rows.clone(), rng,
            pending: None, retired: false, world,
            #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None,
            #[cfg(feature = "aif-resource-beta-v1")] aif_profile_present: false,
            #[cfg(feature = "aif-resource-beta-v1")] aif_step: None })
    }

}

/// Full deterministic verification on disposable components, never on the owner.
/// Before-row ledgers are chained from prior verified receipts. This does not
/// introduce a live fresh world or refill the restored resource allocation.
fn validate_history(data: &Checkpoint) -> Result<PolicyRng, Error> {
    let mut rng = PolicyRng::start_recipe(&data.rng)?;
    let mut reserve = mechanics::INITIAL_RESERVE_TICKS;
    let mut dissipated = 0;
    let mut last_cycle = None;
    for (index, row) in data.rows.iter().enumerate() {
        if row.choice.channel != ChannelKind::InternalResourceChoiceV1
            || row.choice.sequence != index as u64 + 1 || row.choice.cycle <= data.activated_cycle
            || last_cycle.is_some_and(|c| row.choice.cycle <= c)
            || row.choice.cycle > data.world.metabolism_cycle {
            return Err(Error::IncompatibleCheckpoint);
        }
        let mut probe = Metabolism::new(f32::from_bits(row.actual.atp_before_bits),
            energy_value(row.choice.need.capacity_ticks)?);
        probe.cycle = row.choice.cycle;
        if Need::observe(&probe)? != row.choice.need { return Err(Error::IncompatibleCheckpoint); }
        validate_context(&row.context, row.choice.need)?;
        let draws = rng.next_choice()?;
        if draws != row.draws { return Err(Error::Rng); }
        let (action, reason, score) = select(&data.rows[..index], &row.context, row.choice.need, draws)?;
        if row.choice.action != action || row.choice.reason != reason
            || row.choice.score.map(f64::to_bits) != score.map(f64::to_bits) {
            return Err(Error::IncompatibleCheckpoint);
        }
        let before = mechanics::WorldCheckpoint { schema_version: 1, reserve_ticks: reserve,
            dissipated_ticks: dissipated, revision: index as u64, first_cycle: data.activated_cycle,
            last_cycle, poison: None, metabolism_atp_bits: probe.atp.to_bits(),
            metabolism_capacity_bits: probe.atp_max.to_bits(), metabolism_cycle: probe.cycle };
        let mut replay = InternalResourceV1::restore_component(before, &probe)
            .map_err(|_| Error::IncompatibleCheckpoint)?;
        let condition = if row.actual.outcome == Outcome::Blocked { TransferCondition::Blocked }
            else { TransferCondition::Available };
        let actual = replay.apply(&mut probe, FixedRequest { expected_revision: index as u64,
            cycle: row.choice.cycle, action: row.choice.action }, condition)
            .map_err(|_| Error::IncompatibleCheckpoint)?;
        if actual != row.actual || NetEnergy::from_receipt(&actual)? != row.net {
            return Err(Error::IncompatibleCheckpoint);
        }
        reserve = actual.reserve_after_ticks;
        dissipated = actual.dissipated_after_ticks;
        last_cycle = Some(row.choice.cycle);
    }
    if rng.recipe() != data.rng { return Err(Error::Rng); }
    Ok(rng)
}

fn validate_context(context: &[f64], need: Need) -> Result<(), Error> {
    if context.len() != CONTEXT_LEN { return Err(Error::Shape); }
    let mut squared = 0.0_f64;
    for &value in &context[..FIELD_LEN] {
        if !value.is_finite() { return Err(Error::NonFinite); }
        squared += value * value;
    }
    // Same fixed roundoff allowance as the existing normalized-context validator.
    if !squared.is_finite() || squared > 1.0 + 1.0e-10 { return Err(Error::NonFinite); }
    if !context[FIELD_LEN..].iter().zip(need.coordinates())
        .all(|(actual, expected)| actual.to_bits() == expected.to_bits()) {
        return Err(Error::IncompatibleCheckpoint);
    }
    Ok(())
}

fn energy_value(value: u64) -> Result<f32, Error> {
    if value > MAX_TICKS { return Err(Error::Energy); }
    let energy = (value as f64 / TICKS_PER_ENERGY as f64) as f32;
    if ticks(energy)? != value { return Err(Error::Energy); }
    Ok(energy)
}

fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where D: serde::Deserializer<'de>, T: Deserialize<'de> {
    Option::<T>::deserialize(deserializer)
}

fn decision_controls(rows: &[Row], pending: &Pending) -> Result<DecisionControls, Error> {
    if pending.choice.channel != ChannelKind::InternalResourceChoiceV1
        || rows.iter().any(|r| r.choice.channel != ChannelKind::InternalResourceChoiceV1) {
        return Err(Error::Mismatch);
    }
    let (off, off_reason, _) = select(&[], &pending.context, pending.choice.need, pending.draws)?;
    let (sham, sham_reason, sham_score) = select(rows, &pending.context,
        pending.choice.need, pending.draws)?;
    if sham != pending.choice.action || sham_reason != pending.choice.reason
        || sham_score.map(f64::to_bits) != pending.choice.score.map(f64::to_bits) {
        return Err(Error::Mismatch);
    }
    Ok(DecisionControls { channel: CHANNEL, sequence: pending.choice.sequence,
        memory_off_action: off, memory_off_reason: off_reason,
        sham_action: sham, sham_reason, sham_score,
        sham_definition: "identical_rows_context_need_draws" })
}

fn select(rows: &[Row], context: &[f64], need: Need, draws: Draws)
    -> Result<(Action, ExperienceChoiceReason, Option<f64>), Error> {
    let babble = if draws.babble & 1 == 0 { Action::Idle } else { Action::RequestLocalAbsorption };
    if rows.is_empty() { return Ok((babble, ExperienceChoiceReason::NoExperience, None)); }
    if draws.explore < EXPERIENCE_EXPLORATION_THRESHOLD {
        return Ok((babble, ExperienceChoiceReason::Exploration, None));
    }
    let result = query_numeric_rows(context, NetEnergy(need.desired_net_ticks).units(), 6.0, 10.0,
        rows.iter().map(|r| NumericRowView { context: &r.context,
            action: match r.choice.action { Action::Idle => QueryAction::A,
                Action::RequestLocalAbsorption => QueryAction::B },
            outcome: r.net.units() }), draws.tie)
        .map_err(|_| Error::Query)?.ok_or(Error::Query)?;
    Ok((match result.action() { QueryAction::A => Action::Idle,
        QueryAction::B => Action::RequestLocalAbsorption }, ExperienceChoiceReason::Memory,
        Some(result.distance())))
}

fn ticks(value: f32) -> Result<u64, Error> {
    if !value.is_finite() || value.is_sign_negative() || value > 2048.0 { return Err(Error::Energy); }
    let scaled = f64::from(value) * TICKS_PER_ENERGY as f64;
    if scaled.fract() != 0.0 { return Err(Error::Energy); }
    Ok(scaled as u64)
}

fn check_shape(org: &Organism) -> Result<(), Error> {
    let f = org.field_heart.as_ref().ok_or(Error::Shape)?;
    let n = &f.nca;
    if (n.height, n.width, n.n_identity_channels, n.n_goal_channels, n.n_state_channels)
        != (24, 24, 4, 0, 32) || n.grid.shape() != [24, 24, 36]
        || f.settle_steps != 24 || org.cell.d_model != 1024 { return Err(Error::Shape); }
    if org.cycle != org.metabolism.cycle { return Err(Error::Cycle); }
    Ok(())
}

fn observe_context(org: &Organism, need: Need) -> Result<Vec<f64>, Error> {
    check_shape(org)?;
    if Need::observe(&org.metabolism)? != need { return Err(Error::Mismatch); }
    let n = &org.field_heart.as_ref().ok_or(Error::Shape)?.nca;
    let mut context = Vec::new();
    context.try_reserve_exact(CONTEXT_LEN).map_err(|_| Error::Allocation)?;
    let mut squared = 0.0_f64;
    for y in 0..24 { for x in 0..24 { for c in 0..32 {
        let value = f64::from(n.grid[[y, x, c + 4]]);
        if !value.is_finite() { return Err(Error::NonFinite); }
        context.push(value);
        squared += value * value;
    } } }
    let divisor = squared.sqrt().max(1.0);
    if !divisor.is_finite() { return Err(Error::NonFinite); }
    for value in &mut context { *value /= divisor; }
    context.extend_from_slice(&need.coordinates());
    Ok(context)
}

fn validate_actual(p: &Pending, r: &Receipt, m: &Metabolism, world: &InternalResourceV1)
    -> Result<NetEnergy, Error> {
    if r.cycle != p.choice.cycle || m.cycle != r.cycle || r.action != p.choice.action
        || r.revision_before != p.world_revision
        || r.revision_after != p.world_revision.checked_add(1).ok_or(Error::Mismatch)?
        || world.revision() != r.revision_after || world.poison().is_some()
        || r.atp_before_bits != p.atp_bits || r.atp_after_bits != m.atp.to_bits()
        || m.atp_max.to_bits() != p.capacity_bits
        || r.reserve_before_ticks != p.reserve_before || r.reserve_after_ticks != world.reserve_ticks()
        || r.dissipated_before_ticks != p.dissipated_before
        || r.dissipated_after_ticks != world.dissipated_ticks()
        || r.actual_cost_ticks > ATTEMPT_COST_TICKS || r.actual_received_ticks > MAX_PORTION_TICKS
        || r.reserve_before_ticks.checked_sub(r.actual_received_ticks) != Some(r.reserve_after_ticks)
        || r.dissipated_before_ticks.checked_add(r.actual_cost_ticks) != Some(r.dissipated_after_ticks) {
        return Err(Error::Mismatch);
    }
    let affordable = p.choice.need.atp_ticks >= ATTEMPT_COST_TICKS;
    let pays = r.action == Action::RequestLocalAbsorption && affordable;
    if r.actual_cost_ticks != if pays { ATTEMPT_COST_TICKS } else { 0 }
        || (r.outcome != Outcome::Absorbed && r.actual_received_ticks != 0)
        || (r.outcome == Outcome::Absorbed && (!pays || r.actual_received_ticks == 0))
        || (r.action == Action::Idle && r.outcome != Outcome::Idle)
        || (r.action == Action::RequestLocalAbsorption && r.outcome == Outcome::Idle)
        || (r.outcome == Outcome::InsufficientCost && affordable)
        || (!affordable && r.action != Action::Idle && r.outcome != Outcome::InsufficientCost)
        || ticks(m.atp)? > p.choice.need.capacity_ticks {
        return Err(Error::Mismatch);
    }
    NetEnergy::from_receipt(r)
}

#[cfg(test)]
#[path = "resource_choice_tests.rs"]
mod tests;



// The only constructor of this witness is after real controller commit below.
// Its private fields prevent an imported/fabricated Receipt from training AIF.
#[cfg(feature = "aif-resource-beta-v1")]
pub(crate) struct CommittedForAif<'a> {
    owner: &'a str, sequence: u64, need: Need,
    step: &'a crate::active_inference::resource::PreparedResourceStep,
    actual: &'a Receipt,
}
#[cfg(feature = "aif-resource-beta-v1")]
impl<'a> CommittedForAif<'a> {
    pub(crate) fn parts(self) -> (&'a str, u64, Need,
        &'a crate::active_inference::resource::PreparedResourceStep, &'a Receipt) {
        (self.owner, self.sequence, self.need, self.step, self.actual)
    }
}

#[cfg(feature = "aif-resource-beta-v1")]
impl Controller {
    // Crate-private component admission only. No production context constructor,
    // owner activation, reset, checkpoint migration, or native cycle is added.
    pub(crate) fn prepare_aif_component(&mut self,
        aif: &mut crate::active_inference::ActiveInferenceLoop,
        context: crate::active_inference::resource::StationaryContext,
        bound: crate::active_inference::resource::CostBound) -> Result<(), Error> {
        if self.retired { return Err(Error::Retired); }
        if self.pending.is_some() || self.aif_step.is_some() { return Err(Error::Pending); }
        if self.aif_profile_present || aif.resource_profile_present()
            || self.world.revision() != self.rows.len() as u64 {
            return Err(Error::Mismatch);
        }
        aif.prepare_resource_profile(self.owner_key.clone(), self.world.revision(), context, bound)
            .map_err(|_| Error::AifUnknown)?;
        self.aif_profile_present = true;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn choose_aif_component(&mut self, m: &Metabolism,
        aif: &mut crate::active_inference::ActiveInferenceLoop,
        context: crate::active_inference::resource::StationaryContext,
        caps: crate::active_inference::resource::LocalCapabilities)
        -> Result<(Choice, crate::active_inference::resource::Decision), Error> {
        self.choose_aif_component_with_epistemic(m, aif, context, caps, true)
    }

    // Same chooser and mechanics for the declared eta=0 component control.
    fn choose_aif_component_with_epistemic(&mut self, m: &Metabolism,
        aif: &mut crate::active_inference::ActiveInferenceLoop,
        context: crate::active_inference::resource::StationaryContext,
        caps: crate::active_inference::resource::LocalCapabilities, epistemic: bool)
        -> Result<(Choice, crate::active_inference::resource::Decision), Error> {
        if self.retired { return Err(Error::Retired); }
        if self.pending.is_some() || self.aif_step.is_some() { return Err(Error::Pending); }
        if !self.aif_profile_present { return Err(Error::AifUnknown); }
        if self.rows.len() >= EXPERIENCE_CAPACITY { return Err(Error::Capacity); }
        if m.cycle <= self.last_choice_cycle { return Err(Error::Cycle); }
        if self.world.poison().is_some() || self.world.revision() != self.rows.len() as u64 {
            return Err(Error::Mismatch);
        }
        if self.rng.draw_count() != 3 * self.rows.len() as u64 { return Err(Error::Rng); }
        let need = Need::observe(m)?;
        let step = crate::active_inference::resource::PreparedResourceStep { context,
            certificate: self.world.full_batch_certificate(m, self.world.revision())
                .map_err(|_| Error::AifUnknown)?.into() };
        aif.preflight_resource(&self.owner_key, self.world.revision(), &step)
            .map_err(|_| Error::AifUnknown)?;
        self.rows.try_reserve(1).map_err(|_| Error::Allocation)?;
        // This component route makes no field observation or field-causal claim.
        let mut row_context = Vec::new();
        row_context.try_reserve_exact(CONTEXT_LEN).map_err(|_| Error::Allocation)?;
        row_context.resize(FIELD_LEN, 0.0);
        row_context.extend_from_slice(&need.coordinates());
        let mut rng = self.rng.clone();
        let draws = rng.next_choice()?;
        let decision = aif.decide_resource(&self.owner_key, self.world.revision(), &step,
            caps, draws.tie, epistemic).map_err(|_| Error::AifUnknown)?;
        let choice = Choice { channel: ChannelKind::AifBetaResourceV1,
            sequence: self.rows.len() as u64 + 1, cycle: m.cycle,
            action: decision.action, reason: decision.reason, score: Some(decision.score), need };
        self.pending = Some(Pending { choice: choice.clone(), context: row_context, draws,
            memory_revision: self.rows.len() as u64, atp_bits: m.atp.to_bits(),
            capacity_bits: m.atp_max.to_bits(), world_revision: self.world.revision(),
            reserve_before: self.world.reserve_ticks(), dissipated_before: self.world.dissipated_ticks(),
            observed: None });
        self.aif_step = Some(step);
        self.rng = rng;
        self.last_choice_cycle = m.cycle;
        Ok((choice, decision))
    }

    pub(crate) fn apply_aif_component(&mut self, m: &mut Metabolism,
        aif: &mut crate::active_inference::ActiveInferenceLoop, choice: &Choice,
        condition: TransferCondition) -> Result<Report, Error> {
        if self.retired { return Err(Error::Retired); }
        if !self.aif_profile_present || choice.channel != ChannelKind::AifBetaResourceV1
            || self.aif_step.is_none() { return Err(Error::Mismatch); }
        // Detect a missing/replaced/stale model before spending when possible.
        aif.preflight_resource(&self.owner_key, self.world.revision(),
            self.aif_step.as_ref().ok_or(Error::NoPending)?)
            .map_err(|_| Error::AifUnknown)?;
        // No alternate effect implementation: use the exact archived commit.
        let report = self.apply_pending_mechanics(m, choice, condition)?;
        self.deliver_aif_commit(aif, &report)?;
        Ok(report)
    }

    fn deliver_aif_commit(&mut self, aif: &mut crate::active_inference::ActiveInferenceLoop,
        report: &Report) -> Result<(), Error> {
        if self.retired { return Err(Error::Retired); }
        let result = (|| {
            if !self.aif_profile_present || self.pending.is_some() { return Err(Error::Mismatch); }
            let step = self.aif_step.as_ref().ok_or(Error::NoPending)?;
            let row = self.rows.last().ok_or(Error::Mismatch)?;
            if row.choice.channel != ChannelKind::AifBetaResourceV1
                || row.choice != report.choice || row.actual != report.actual
                || row.net.0 != report.actual_net_ticks || report.memory_len != self.rows.len()
                || report.channel != row.choice.channel() || row.actual.revision_after != self.world.revision() {
                return Err(Error::Mismatch);
            }
            aif.observe_resource_commit(CommittedForAif { owner: &self.owner_key,
                sequence: row.choice.sequence, need: row.choice.need, step, actual: &row.actual })
                .map_err(|_| Error::AifUnknown)
        })();
        if let Err(error) = result {
            // Preserve the real mechanical row and certificate. Never retry ATP
            // or silently mark learning as completed after a failed feedback.
            self.retired = true;
            return Err(error);
        }
        self.aif_step = None;
        Ok(())
    }
}

#[cfg(all(test, feature = "aif-resource-beta-v1"))]
#[path = "aif_feedback_tests.rs"]
mod aif_feedback_tests;
