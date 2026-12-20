//! Opt-in, source-only finite local resource mechanics. See CONTRACT.md.
//! No policy, reward, time progression, I/O, persistence, or organism construction.

use crate::metabolism::Metabolism;
use serde::{Deserialize, Serialize};

pub const TICKS_PER_ENERGY: u64 = 1 << 24;
pub const INITIAL_RESERVE_TICKS: u64 = 20 * TICKS_PER_ENERGY;
pub const MAX_PORTION_TICKS: u64 = 10 * TICKS_PER_ENERGY;
pub const ATTEMPT_COST_TICKS: u64 = TICKS_PER_ENERGY;
pub const MAX_SUPPORTED_ATP: f32 = 2048.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    Idle = 0,
    RequestLocalAbsorption = 1,
}

impl TryFrom<u8> for Action {
    type Error = Error;
    fn try_from(value: u8) -> Result<Self, Error> {
        match value {
            0 => Ok(Self::Idle),
            1 => Ok(Self::RequestLocalAbsorption),
            _ => Err(Error::InvalidAction),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum TransferCondition {
    Available,
    Blocked,
}

/// The caller fixes this value before consulting the hidden transfer condition.
#[derive(Clone, Copy, Debug)]
pub struct FixedRequest {
    pub expected_revision: u64,
    pub cycle: usize,
    pub action: Action,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Outcome {
    Idle,
    InsufficientCost,
    Blocked,
    ReserveExhausted,
    NoRepresentableCredit,
    Absorbed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidAction,
    UnsupportedAtp,
    InvalidLedger,
    CycleMismatch,
    DuplicateOrOlderCycle,
    RevisionMismatch,
    Overflow,
    PreparationFailed,
    PostconditionViolation,
    Poisoned,
    InvalidCheckpoint,
    CheckpointMetabolismMismatch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CommitStage {
    Drain,
    Recharge,
    Balance,
    #[cfg(feature = "paid-endpoint-v1")]
    InjectedAfterCost,
}

/// A failed commit may have changed ATP. This is evidence of that uncertainty,
/// never a successful receipt or a claim that the pre-call state was restored.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoisonRecord {
    pub stage: CommitStage,
    pub atp_before_bits: u32,
    pub expected_atp_bits: u32,
    pub observed_atp_bits: u32,
    pub reserve_before_ticks: u64,
    pub dissipated_before_ticks: u64,
}

/// Plain internal mechanical evidence; no signature or outward trust semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub cycle: usize,
    pub revision_before: u64,
    pub revision_after: u64,
    pub action: Action,
    pub outcome: Outcome,
    pub atp_before_bits: u32,
    pub atp_after_bits: u32,
    pub actual_cost_ticks: u64,
    pub actual_received_ticks: u64,
    pub reserve_before_ticks: u64,
    pub reserve_after_ticks: u64,
    pub dissipated_before_ticks: u64,
    pub dissipated_after_ticks: u64,
}

/// A pure proof of the exact Idle 0 / Request -1 or +9 component domain.
/// Only the actual world can issue it, using the same transfer preparation as
/// `apply`. It carries no hidden transfer condition and has no wire constructor.
#[cfg(feature = "aif-resource-beta-v1")]
#[derive(Clone, Debug)]
pub(crate) struct BinaryCertificate {
    cycle: usize,
    revision: u64,
    atp_before_bits: u32,
    capacity_bits: u32,
    drained_bits: u32,
    full_after_bits: u32,
    atp_ticks: u64,
    capacity_ticks: u64,
    drained_ticks: u64,
    full_after_ticks: u64,
    reserve_before_ticks: u64,
    dissipated_before_ticks: u64,
    total_before_ticks: u64,
}

#[cfg(feature = "aif-resource-beta-v1")]
impl BinaryCertificate {
    pub(crate) fn revision(&self) -> u64 { self.revision }
    pub(crate) fn atp_ticks(&self) -> u64 { self.atp_ticks }
    pub(crate) fn capacity_ticks(&self) -> u64 { self.capacity_ticks }

    /// Compare the entire actual mechanical receipt, not only its net reward.
    /// This validates evidence; it neither imports nor applies an effect.
    pub(crate) fn validate_receipt(&self, receipt: &Receipt) -> Result<(), Error> {
        let (after_bits, after_ticks, cost, received) = match (receipt.action, receipt.outcome) {
            (Action::Idle, Outcome::Idle) =>
                (self.atp_before_bits, self.atp_ticks, 0, 0),
            (Action::RequestLocalAbsorption, Outcome::Blocked) =>
                (self.drained_bits, self.drained_ticks, ATTEMPT_COST_TICKS, 0),
            (Action::RequestLocalAbsorption, Outcome::Absorbed) =>
                (self.full_after_bits, self.full_after_ticks, ATTEMPT_COST_TICKS, MAX_PORTION_TICKS),
            _ => return Err(Error::PostconditionViolation),
        };
        let expected = Receipt {
            cycle: self.cycle,
            revision_before: self.revision,
            revision_after: self.revision.checked_add(1).ok_or(Error::Overflow)?,
            action: receipt.action,
            outcome: receipt.outcome,
            atp_before_bits: self.atp_before_bits,
            atp_after_bits: after_bits,
            actual_cost_ticks: cost,
            actual_received_ticks: received,
            reserve_before_ticks: self.reserve_before_ticks,
            reserve_after_ticks: self.reserve_before_ticks.checked_sub(received)
                .ok_or(Error::PostconditionViolation)?,
            dissipated_before_ticks: self.dissipated_before_ticks,
            dissipated_after_ticks: self.dissipated_before_ticks.checked_add(cost)
                .ok_or(Error::Overflow)?,
        };
        if *receipt != expected
            || energy_ticks(f32::from_bits(self.capacity_bits))? != self.capacity_ticks
            || after_ticks > self.capacity_ticks
            || total(after_ticks, expected.reserve_after_ticks, expected.dissipated_after_ticks)?
                != self.total_before_ticks {
            return Err(Error::PostconditionViolation);
        }
        Ok(())
    }
}

/// World-issued proof of one exact Idle effect, never a Request capability.
/// No wire constructor or public fields can mint evidence from imported data.
#[cfg(feature = "native-nonabsorbing-continuation-v1")]
#[derive(Clone, Debug)]
pub(crate) struct NonabsorbingCertificate {
    cycle: usize,
    revision: u64,
    atp_before_bits: u32,
    capacity_bits: u32,
    atp_ticks: u64,
    capacity_ticks: u64,
    reserve_before_ticks: u64,
    dissipated_before_ticks: u64,
    total_before_ticks: u64,
}

#[cfg(feature = "native-nonabsorbing-continuation-v1")]
impl NonabsorbingCertificate {
    pub(crate) fn revision(&self) -> u64 { self.revision }
    pub(crate) fn atp_ticks(&self) -> u64 { self.atp_ticks }
    pub(crate) fn capacity_ticks(&self) -> u64 { self.capacity_ticks }
    pub(crate) fn validate_receipt(&self, receipt: &Receipt) -> Result<(), Error> {
        let expected = Receipt {
            cycle: self.cycle,
            revision_before: self.revision,
            revision_after: self.revision.checked_add(1).ok_or(Error::Overflow)?,
            action: Action::Idle, outcome: Outcome::Idle,
            atp_before_bits: self.atp_before_bits, atp_after_bits: self.atp_before_bits,
            actual_cost_ticks: 0, actual_received_ticks: 0,
            reserve_before_ticks: self.reserve_before_ticks,
            reserve_after_ticks: self.reserve_before_ticks,
            dissipated_before_ticks: self.dissipated_before_ticks,
            dissipated_after_ticks: self.dissipated_before_ticks,
        };
        if *receipt != expected
            || energy_ticks(f32::from_bits(self.atp_before_bits))? != self.atp_ticks
            || energy_ticks(f32::from_bits(self.capacity_bits))? != self.capacity_ticks
            || self.atp_ticks > self.capacity_ticks
            || total(self.atp_ticks, self.reserve_before_ticks, self.dissipated_before_ticks)?
                != self.total_before_ticks {
            return Err(Error::PostconditionViolation);
        }
        Ok(())
    }
}

/// Component-only snapshot data; neither authenticated nor an owner envelope.
/// All fields are required. No default, fresh-world fallback, or replenishment.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldCheckpoint {
    pub schema_version: u32,
    pub reserve_ticks: u64,
    pub dissipated_ticks: u64,
    pub revision: u64,
    pub first_cycle: usize,
    #[serde(deserialize_with = "required_option")]
    pub last_cycle: Option<usize>,
    #[serde(deserialize_with = "required_option")]
    pub poison: Option<PoisonRecord>,
    pub metabolism_atp_bits: u32,
    pub metabolism_capacity_bits: u32,
    pub metabolism_cycle: usize,
}

// deserialize_with makes absence an error even for Option fields; explicit
// null is still the legitimate serialized representation of None.
fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where D: serde::Deserializer<'de>, T: Deserialize<'de> {
    Option::<T>::deserialize(deserializer)
}

/// Deliberately not Clone/Serialize: persistence and whole-owner integration are
/// separate work. Construct once for each explicitly budgeted test environment.
pub struct InternalResourceV1 {
    reserve_ticks: u64,
    dissipated_ticks: u64,
    revision: u64,
    first_cycle: usize,
    last_cycle: Option<usize>,
    poison: Option<PoisonRecord>,
}

impl InternalResourceV1 {
    pub fn new(metabolism: &Metabolism) -> Result<Self, Error> {
        validate_metabolism(metabolism)?;
        Ok(Self {
            reserve_ticks: INITIAL_RESERVE_TICKS,
            dissipated_ticks: 0,
            revision: 0,
            first_cycle: metabolism.cycle,
            last_cycle: None,
            poison: None,
        })
    }

    pub fn reserve_ticks(&self) -> u64 { self.reserve_ticks }
    pub fn dissipated_ticks(&self) -> u64 { self.dissipated_ticks }
    pub fn revision(&self) -> u64 { self.revision }
    pub fn poison(&self) -> Option<PoisonRecord> { self.poison }

    /// Pure singleton-Idle admission at this actual world's next cycle.
    /// Full-batch Request certification is an independent unchanged method.
    #[cfg(feature = "native-nonabsorbing-continuation-v1")]
    pub(crate) fn nonabsorbing_certificate(&self, metabolism: &Metabolism,
        expected_revision: u64) -> Result<NonabsorbingCertificate, Error> {
        if self.poison.is_some() { return Err(Error::Poisoned); }
        let (before, capacity) = validate_metabolism(metabolism)?;
        if metabolism.cycle < self.first_cycle { return Err(Error::CycleMismatch); }
        if self.last_cycle.is_some_and(|last| metabolism.cycle <= last) {
            return Err(Error::DuplicateOrOlderCycle);
        }
        if expected_revision != self.revision { return Err(Error::RevisionMismatch); }
        self.revision.checked_add(1).ok_or(Error::Overflow)?;
        if self.reserve_ticks > INITIAL_RESERVE_TICKS
            || self.dissipated_ticks % ATTEMPT_COST_TICKS != 0 {
            return Err(Error::InvalidLedger);
        }
        let paid_attempts = self.dissipated_ticks / ATTEMPT_COST_TICKS;
        if paid_attempts > self.revision
            || u128::from(INITIAL_RESERVE_TICKS - self.reserve_ticks)
                > u128::from(paid_attempts) * u128::from(MAX_PORTION_TICKS) {
            return Err(Error::InvalidLedger);
        }
        match (self.revision, self.last_cycle) {
            (0, None) if self.reserve_ticks == INITIAL_RESERVE_TICKS
                && self.dissipated_ticks == 0 => {}
            (revision, Some(last)) if revision > 0 && last >= self.first_cycle => {
                let available_slots = (last as u128) - (self.first_cycle as u128) + 1;
                if u128::from(revision) > available_slots { return Err(Error::InvalidLedger); }
            }
            _ => return Err(Error::InvalidLedger),
        }
        Ok(NonabsorbingCertificate { cycle: metabolism.cycle, revision: self.revision,
            atp_before_bits: metabolism.atp.to_bits(), capacity_bits: metabolism.atp_max.to_bits(),
            atp_ticks: before, capacity_ticks: capacity,
            reserve_before_ticks: self.reserve_ticks, dissipated_before_ticks: self.dissipated_ticks,
            total_before_ticks: total(before, self.reserve_ticks, self.dissipated_ticks)? })
    }

    /// Admit only an exact full-batch binary domain before action selection.
    /// This never consults TransferCondition, advances a cycle, or changes ATP.
    #[cfg(feature = "aif-resource-beta-v1")]
    pub(crate) fn full_batch_certificate(&self, metabolism: &Metabolism,
        expected_revision: u64) -> Result<BinaryCertificate, Error> {
        if self.poison.is_some() { return Err(Error::Poisoned); }
        let (before, capacity) = validate_metabolism(metabolism)?;
        if metabolism.cycle < self.first_cycle { return Err(Error::CycleMismatch); }
        if self.last_cycle.is_some_and(|last| metabolism.cycle <= last) {
            return Err(Error::DuplicateOrOlderCycle);
        }
        if expected_revision != self.revision { return Err(Error::RevisionMismatch); }
        self.revision.checked_add(1).ok_or(Error::Overflow)?;

        // Check the actual world's historical ledger before narrowing the
        // domain. A legal partial-credit world is still outside this model.
        if self.reserve_ticks > INITIAL_RESERVE_TICKS
            || self.dissipated_ticks % ATTEMPT_COST_TICKS != 0 {
            return Err(Error::InvalidLedger);
        }
        let paid_attempts = self.dissipated_ticks / ATTEMPT_COST_TICKS;
        if paid_attempts > self.revision
            || u128::from(INITIAL_RESERVE_TICKS - self.reserve_ticks)
                > u128::from(paid_attempts) * u128::from(MAX_PORTION_TICKS) {
            return Err(Error::InvalidLedger);
        }
        match (self.revision, self.last_cycle) {
            (0, None) if self.reserve_ticks == INITIAL_RESERVE_TICKS
                && self.dissipated_ticks == 0 => {}
            (revision, Some(last)) if revision > 0 && last >= self.first_cycle => {
                let available_slots = (last as u128) - (self.first_cycle as u128) + 1;
                if u128::from(revision) > available_slots { return Err(Error::InvalidLedger); }
            }
            _ => return Err(Error::InvalidLedger),
        }
        if before < ATTEMPT_COST_TICKS
            || !(MAX_PORTION_TICKS..=INITIAL_RESERVE_TICKS).contains(&self.reserve_ticks)
            || self.reserve_ticks % MAX_PORTION_TICKS != 0 {
            return Err(Error::PreparationFailed);
        }

        let drained = (metabolism.atp - 1.0_f32).max(0.0);
        let drained_ticks = energy_ticks(drained)?;
        if before.checked_sub(drained_ticks) != Some(ATTEMPT_COST_TICKS) {
            return Err(Error::PreparationFailed);
        }
        // Reuse exactly the bounded f32 preparation that the real apply path
        // uses. Nominal headroom alone does not establish exact ten-unit credit.
        let (_, full_after) = prepare_transfer(
            drained, drained_ticks, metabolism.atp_max, capacity,
            self.reserve_ticks.min(MAX_PORTION_TICKS),
        )?;
        let full_after_ticks = energy_ticks(full_after)?;
        if full_after_ticks.checked_sub(drained_ticks) != Some(MAX_PORTION_TICKS)
            || full_after_ticks > capacity {
            return Err(Error::PreparationFailed);
        }
        let total_before = total(before, self.reserve_ticks, self.dissipated_ticks)?;
        let paid_dissipated = self.dissipated_ticks.checked_add(ATTEMPT_COST_TICKS)
            .ok_or(Error::Overflow)?;
        if total(drained_ticks, self.reserve_ticks, paid_dissipated)? != total_before
            || total(full_after_ticks, self.reserve_ticks - MAX_PORTION_TICKS, paid_dissipated)?
                != total_before {
            return Err(Error::PreparationFailed);
        }
        Ok(BinaryCertificate {
            cycle: metabolism.cycle,
            revision: self.revision,
            atp_before_bits: metabolism.atp.to_bits(),
            capacity_bits: metabolism.atp_max.to_bits(),
            drained_bits: drained.to_bits(),
            full_after_bits: full_after.to_bits(),
            atp_ticks: before,
            capacity_ticks: capacity,
            drained_ticks,
            full_after_ticks,
            reserve_before_ticks: self.reserve_ticks,
            dissipated_before_ticks: self.dissipated_ticks,
            total_before_ticks: total_before,
        })
    }

    /// Infallible export also preserves diagnostic evidence after poison, even
    /// if the unexpected observed ATP no longer belongs to the valid domain.
    /// Caller must couple this data with the whole owner atomically; this method
    /// does not write, authenticate, persist, or promise restorability.
    pub fn checkpoint(&self, metabolism: &Metabolism) -> WorldCheckpoint {
        WorldCheckpoint {
            schema_version: 1,
            reserve_ticks: self.reserve_ticks,
            dissipated_ticks: self.dissipated_ticks,
            revision: self.revision,
            first_cycle: self.first_cycle,
            last_cycle: self.last_cycle,
            poison: self.poison,
            metabolism_atp_bits: metabolism.atp.to_bits(),
            metabolism_capacity_bits: metabolism.atp_max.to_bits(),
            metabolism_cycle: metabolism.cycle,
        }
    }

    /// Component-only restoration for future pure qualification. It neither
    /// mutates Metabolism nor proves owner identity, authenticity, freshness,
    /// history, or atomicity. Production restore must remain closed until the
    /// existing whole-owner checkpoint mechanism binds owner, world and channel.
    /// Poisoned snapshots are retained as evidence and can never resume here.
    pub fn restore_component(snapshot: WorldCheckpoint, metabolism: &Metabolism)
        -> Result<Self, Error> {
        if snapshot.schema_version != 1 { return Err(Error::InvalidCheckpoint); }
        if snapshot.poison.is_some() { return Err(Error::Poisoned); }
        let (atp, _) = validate_metabolism(metabolism)?;
        if snapshot.metabolism_atp_bits != metabolism.atp.to_bits()
            || snapshot.metabolism_capacity_bits != metabolism.atp_max.to_bits()
            || snapshot.metabolism_cycle != metabolism.cycle {
            return Err(Error::CheckpointMetabolismMismatch);
        }
        if snapshot.reserve_ticks > INITIAL_RESERVE_TICKS
            || snapshot.dissipated_ticks % ATTEMPT_COST_TICKS != 0
            || snapshot.first_cycle > snapshot.metabolism_cycle {
            return Err(Error::InvalidCheckpoint);
        }
        let attempts = snapshot.dissipated_ticks / ATTEMPT_COST_TICKS;
        if attempts > snapshot.revision
            || u128::from(INITIAL_RESERVE_TICKS - snapshot.reserve_ticks)
                > u128::from(attempts) * u128::from(MAX_PORTION_TICKS) {
            return Err(Error::InvalidCheckpoint);
        }
        match (snapshot.revision, snapshot.last_cycle) {
            (0, None) if snapshot.reserve_ticks == INITIAL_RESERVE_TICKS
                && snapshot.dissipated_ticks == 0 => {}
            (revision, Some(last)) if revision > 0
                && last >= snapshot.first_cycle && last <= snapshot.metabolism_cycle => {
                // Widen before adding one; a maximal usize cycle remains safe.
                let available_slots = (last as u128) - (snapshot.first_cycle as u128) + 1;
                if u128::from(revision) > available_slots {
                    return Err(Error::InvalidCheckpoint);
                }
            }
            _ => return Err(Error::InvalidCheckpoint),
        }
        total(atp, snapshot.reserve_ticks, snapshot.dissipated_ticks)?;
        Ok(Self {
            reserve_ticks: snapshot.reserve_ticks,
            dissipated_ticks: snapshot.dissipated_ticks,
            revision: snapshot.revision,
            first_cycle: snapshot.first_cycle,
            last_cycle: snapshot.last_cycle,
            poison: snapshot.poison,
        })
    }

    /// One exclusive mutable commit, with no callbacks or intervening world code.
    /// `condition` is evaluated only after the supplied action is fixed and an
    /// affordable attempt prepared. The caller must separately enforce blindness
    /// at action selection; this mechanical API contains no chooser.
    pub fn apply(
        &mut self,
        metabolism: &mut Metabolism,
        request: FixedRequest,
        condition: TransferCondition,
    ) -> Result<Receipt, Error> {
        self.apply_inner(metabolism, request, condition, false)
    }

    /// Qualification-only interruption after actual debit/readback/accounting,
    /// before any transfer. No reset/recovery capability is conferred.
    #[cfg(feature = "paid-endpoint-v1")]
    pub(crate) fn apply_interrupted_after_cost(&mut self, metabolism: &mut Metabolism,
        request: FixedRequest, condition: TransferCondition) -> Result<Receipt, Error> {
        self.apply_inner(metabolism, request, condition, true)
    }

    fn apply_inner(&mut self, metabolism: &mut Metabolism, request: FixedRequest,
        condition: TransferCondition, _interrupt_after_cost: bool) -> Result<Receipt, Error> {
        if self.poison.is_some() { return Err(Error::Poisoned); }
        let (before, capacity) = validate_metabolism(metabolism)?;
        if self.reserve_ticks > INITIAL_RESERVE_TICKS {
            return Err(Error::InvalidLedger);
        }
        if request.cycle != metabolism.cycle || request.cycle < self.first_cycle {
            return Err(Error::CycleMismatch);
        }
        if self.last_cycle.is_some_and(|last| request.cycle <= last) {
            return Err(Error::DuplicateOrOlderCycle);
        }
        if request.expected_revision != self.revision {
            return Err(Error::RevisionMismatch);
        }
        let next_revision = self.revision.checked_add(1).ok_or(Error::Overflow)?;
        let total_before = total(before, self.reserve_ticks, self.dissipated_ticks)?;
        let before_bits = metabolism.atp.to_bits();
        let max_bits = metabolism.atp_max.to_bits();
        let reserve_before = self.reserve_ticks;
        let dissipated_before = self.dissipated_ticks;

        // Preparation is pure. In particular, unsupported arithmetic cannot
        // consume ATP and then discover that the transfer cannot be represented.
        let (cost, drained, amount, predicted, outcome) = match request.action {
            Action::Idle => (0, metabolism.atp, 0.0, metabolism.atp, Outcome::Idle),
            Action::RequestLocalAbsorption if before < ATTEMPT_COST_TICKS =>
                (0, metabolism.atp, 0.0, metabolism.atp, Outcome::InsufficientCost),
            Action::RequestLocalAbsorption => {
                let drained = (metabolism.atp - 1.0_f32).max(0.0);
                let drained_ticks = energy_ticks(drained)?;
                if before.checked_sub(drained_ticks) != Some(ATTEMPT_COST_TICKS) {
                    return Err(Error::PreparationFailed);
                }
                let (amount, predicted, outcome) = match condition {
                    TransferCondition::Blocked => (0.0, drained, Outcome::Blocked),
                    TransferCondition::Available if self.reserve_ticks == 0 =>
                        (0.0, drained, Outcome::ReserveExhausted),
                    TransferCondition::Available => {
                        let (amount, predicted) = prepare_transfer(
                            drained, drained_ticks, metabolism.atp_max, capacity,
                            self.reserve_ticks.min(MAX_PORTION_TICKS),
                        )?;
                        let outcome = if predicted == drained {
                            Outcome::NoRepresentableCredit
                        } else { Outcome::Absorbed };
                        (amount, predicted, outcome)
                    }
                };
                (ATTEMPT_COST_TICKS, drained, amount, predicted, outcome)
            }
        };
        let drained_ticks = energy_ticks(drained)?;
        let predicted_ticks = energy_ticks(predicted)?;
        let predicted_credit = predicted_ticks.checked_sub(drained_ticks)
            .ok_or(Error::PreparationFailed)?;
        if predicted_credit > MAX_PORTION_TICKS || predicted_credit > reserve_before {
            return Err(Error::PreparationFailed);
        }
        let planned_dissipated = dissipated_before.checked_add(cost).ok_or(Error::Overflow)?;
        if total(predicted_ticks, reserve_before - predicted_credit, planned_dissipated)?
            != total_before {
            return Err(Error::PreparationFailed);
        }

        let mut actual_cost = 0;
        let mut actual_received = 0;
        if cost != 0 {
            metabolism.drain(1.0);
            let observed = readback(metabolism, drained, max_bits, request.cycle);
            let Some(observed_ticks) = observed else {
                return Err(self.mark_poison(CommitStage::Drain, before_bits, drained,
                    metabolism.atp, reserve_before, dissipated_before));
            };
            // Read actual ATP, not a nominal transfer. Preparation proved these
            // exact integer differences and bounds before any mutation.
            actual_cost = before - observed_ticks;
            self.dissipated_ticks = dissipated_before + actual_cost;
            #[cfg(feature = "paid-endpoint-v1")]
            if _interrupt_after_cost {
                return Err(self.mark_poison(CommitStage::InjectedAfterCost, before_bits,
                    drained, metabolism.atp, reserve_before, dissipated_before));
            }
        }
        if amount > 0.0 {
            metabolism.recharge(amount);
            let observed = readback(metabolism, predicted, max_bits, request.cycle);
            let Some(observed_ticks) = observed else {
                return Err(self.mark_poison(CommitStage::Recharge, before_bits, predicted,
                    metabolism.atp, reserve_before, dissipated_before));
            };
            actual_received = observed_ticks - drained_ticks;
            self.reserve_ticks = reserve_before - actual_received;
        }
        let Some(after) = readback(metabolism, predicted, max_bits, request.cycle) else {
            return Err(self.mark_poison(CommitStage::Balance, before_bits, predicted,
                metabolism.atp, reserve_before, dissipated_before));
        };
        if total(after, self.reserve_ticks, self.dissipated_ticks) != Ok(total_before) {
            return Err(self.mark_poison(CommitStage::Balance, before_bits, predicted,
                metabolism.atp, reserve_before, dissipated_before));
        }
        let revision_before = self.revision;
        self.revision = next_revision;
        self.last_cycle = Some(request.cycle);
        Ok(Receipt {
            cycle: request.cycle, revision_before, revision_after: self.revision,
            action: request.action, outcome, atp_before_bits: before_bits,
            atp_after_bits: metabolism.atp.to_bits(), actual_cost_ticks: actual_cost,
            actual_received_ticks: actual_received, reserve_before_ticks: reserve_before,
            reserve_after_ticks: self.reserve_ticks, dissipated_before_ticks: dissipated_before,
            dissipated_after_ticks: self.dissipated_ticks,
        })
    }

    fn mark_poison(&mut self, stage: CommitStage, before_bits: u32, expected: f32,
        observed: f32, reserve_before: u64, dissipated_before: u64) -> Error {
        self.poison = Some(PoisonRecord {
            stage, atp_before_bits: before_bits, expected_atp_bits: expected.to_bits(),
            observed_atp_bits: observed.to_bits(), reserve_before_ticks: reserve_before,
            dissipated_before_ticks: dissipated_before,
        });
        Error::PostconditionViolation
    }
}

fn total(atp: u64, reserve: u64, dissipated: u64) -> Result<u64, Error> {
    atp.checked_add(reserve).and_then(|value| value.checked_add(dissipated))
        .ok_or(Error::Overflow)
}

fn readback(metabolism: &Metabolism, expected: f32, max_bits: u32, cycle: usize)
    -> Option<u64> {
    if metabolism.atp.to_bits() != expected.to_bits()
        || metabolism.atp_max.to_bits() != max_bits || metabolism.cycle != cycle {
        return None;
    }
    energy_ticks(metabolism.atp).ok()
}

fn validate_metabolism(metabolism: &Metabolism) -> Result<(u64, u64), Error> {
    let atp = energy_ticks(metabolism.atp)?;
    let capacity = energy_ticks(metabolism.atp_max)?;
    if atp > capacity { return Err(Error::UnsupportedAtp); }
    Ok((atp, capacity))
}

/// f32 -> f64 and scaling by 2^24 are exact. Valid values are <= 2^35 ticks.
fn energy_ticks(value: f32) -> Result<u64, Error> {
    if !value.is_finite() || value.is_sign_negative() || value > MAX_SUPPORTED_ATP {
        return Err(Error::UnsupportedAtp);
    }
    let scaled = f64::from(value) * TICKS_PER_ENERGY as f64;
    if scaled.fract() != 0.0 { return Err(Error::UnsupportedAtp); }
    Ok(scaled as u64)
}

fn prepare_transfer(after_cost: f32, after_ticks: u64, atp_max: f32,
    capacity_ticks: u64, budget: u64) -> Result<(f32, f32), Error> {
    let ceiling = capacity_ticks.min(after_ticks + budget);
    // Exact binary rational conversion, followed by at most one downward f32
    // step: the resulting endpoint never exceeds the permitted integer ceiling.
    let mut endpoint = (ceiling as f64 / TICKS_PER_ENERGY as f64) as f32;
    if energy_ticks(endpoint)? > ceiling {
        endpoint = f32::from_bits(endpoint.to_bits() - 1);
    }
    let difference = energy_ticks(endpoint)?.checked_sub(after_ticks)
        .ok_or(Error::PreparationFailed)?;
    if difference == 0 { return Ok((0.0, after_cost)); }
    let mut amount = (difference as f64 / TICKS_PER_ENERGY as f64) as f32;
    // Rounding the endpoint difference can push the sum upward at a tie. Test
    // that argument and its immediate predecessor, never an unbounded search.
    // A predecessor is <= the exact endpoint difference; therefore its exact
    // sum is <= the representable endpoint, and round-to-nearest cannot exceed
    // that endpoint. Every result is still checked instead of assumed.
    for candidate in 0..2 {
        let predicted = (after_cost + amount).min(atp_max);
        let predicted_ticks = energy_ticks(predicted)?;
        if predicted_ticks >= after_ticks && predicted_ticks <= ceiling {
            return Ok((amount, predicted));
        }
        if candidate == 0 && amount > 0.0 {
            amount = f32::from_bits(amount.to_bits() - 1);
        }
    }
    Err(Error::PreparationFailed)
}


#[cfg(test)]
#[path = "resource_choice_mechanics_original_tests.rs"]
mod original_mechanics_tests;

#[cfg(all(test, feature = "aif-resource-beta-v1"))]
#[path = "resource_choice_mechanics_certificate_tests.rs"]
mod certificate_tests;

#[cfg(test)]
#[path = "resource_choice_mechanics_checkpoint_tests.rs"]
mod checkpoint_tests;
