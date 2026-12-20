//! NORC1: one owned repair choice from genuine stationary binary receipts.
//! No field-benefit claim, imported receipt, hidden-law query, or owner clone.
use super::*;
use crate::internal_resource_choice::{Action, Receipt};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature="native-resource-restart-v1")]
#[path="native_owned_repair_restart.rs"]
pub(in crate::internal_resource_choice) mod restart;

const DECISION_ID: u64 = 501;
const REPAIR_ID: u64 = 701;
const ACTION_ID: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum NativeOwnedRepairAction { Repair, ContinueDamaged }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeOwnedRepairError {
    Boundary(NativeRepairError), NoExperience, OutsideModel, AlreadyChosen, ObserverFailed,
}
impl From<NativeRepairError> for NativeOwnedRepairError {
    fn from(error: NativeRepairError) -> Self { Self::Boundary(error) }
}

#[derive(Clone, Copy, Debug, Serialize)]
enum Stage { Frozen, Completed, ObserverFailed, ExecutionFailed }

#[derive(Serialize)]
struct RepairBoundary {
    receipt: NativeRepairReceipt,
    counts: [u64; 3],
    owner_cycle: usize,
    world_revision: u64,
    policy_draws: u64,
    provider_draws: u64,
}

#[derive(Serialize)]
pub(super) struct OwnedRepairChoice {
    decision_id: u64,
    repair_id: u64,
    action_id: u64,
    owner: [u8; 32],
    world: [u8; 32],
    custody: u64,
    damaged_generation: u64,
    owner_cycle: usize,
    world_revision: u64,
    source_operation_id: u64,
    source_receipt: Receipt,
    counts: [u64; 3],
    action: NativeOwnedRepairAction,
    always_repair_control: NativeOwnedRepairAction,
    never_repair_control: NativeOwnedRepairAction,
    stage: Stage,
    repair_boundary: Option<RepairBoundary>,
    failure: Option<String>,
}

impl<'a> NativePaidOwner<'a> {
    /// One-shot opt-in rule for the declared stationary deterministic binary
    /// family. The caller supplies observations, never a repair decision/law.
    /// The callback receives evidence only, before any payment or native call.
    pub fn choose_owned_repair<F>(&mut self, ambient: &Array1<f32>,
        variant: PerceptInputVariant, evaluate: F,
        observer: &mut dyn FnMut(Value) -> Result<(), String>)
        -> Result<(), NativeOwnedRepairError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        if self.owned_repair_choice.is_some() { return Err(NativeOwnedRepairError::AlreadyChosen); }
        if self.endpoint.is_some() { return Err(NativeRepairError::Healthy.into()); }
        let generation = self.damaged.ok_or(NativeRepairError::Revoked)?;
        self.quiescent()?;
        if self.repairs.iter().any(|r| !r.terminal()) { return Err(NativeRepairError::Competing.into()); }
        if self.repairs.iter().any(|r| r.id == REPAIR_ID)
            || self.operations.iter().any(|o| o.id == ACTION_ID) {
            return Err(NativeRepairError::Duplicate.into());
        }
        if self.operations.len() == self.operation_limit { return Err(NativeRepairError::Capacity.into()); }
        let counts = self.session.validate_quiescent().map_err(|_| NativeRepairError::Uncertain)?;
        let mut first = None;
        let (mut successes, mut failures) = (0u64, 0u64);
        for operation in &self.operations {
            if operation.stage != OperationStage::Delivered { return Err(NativeRepairError::Uncertain.into()); }
            let report = operation.report.as_ref().ok_or(NativeRepairError::Uncertain)?;
            let receipt = report.resource.actual;
            let row = self.session.controller.rows.get(receipt.revision_before as usize)
                .ok_or(NativeRepairError::Uncertain)?;
            if row.actual != receipt || row.choice != report.resource.choice {
                return Err(NativeRepairError::Uncertain.into());
            }
            if receipt.action != Action::RequestLocalAbsorption { continue; }
            if receipt.actual_cost_ticks != TICKS_PER_ENERGY { return Err(NativeOwnedRepairError::OutsideModel); }
            match receipt.actual_received_ticks {
                0 => failures += 1,
                n if n == 10 * TICKS_PER_ENERGY => successes += 1,
                _ => return Err(NativeOwnedRepairError::OutsideModel),
            }
            if first.is_none() { first = Some((operation.id, receipt)); }
        }
        if counts != (successes, failures, successes + failures) {
            return Err(NativeRepairError::Uncertain.into());
        }
        let (source_operation_id, source_receipt) = first.ok_or(NativeOwnedRepairError::NoExperience)?;
        if successes != 0 && failures != 0 { return Err(NativeOwnedRepairError::OutsideModel); }
        let action = if source_receipt.actual_received_ticks == 0 {
            NativeOwnedRepairAction::ContinueDamaged
        } else { NativeOwnedRepairAction::Repair };
        self.owned_repair_choice = Some(OwnedRepairChoice {
            decision_id: DECISION_ID, repair_id: REPAIR_ID, action_id: ACTION_ID,
            owner: self.owner, world: self.world, custody: self.custody,
            damaged_generation: generation, owner_cycle: self.session.owner.cycle,
            world_revision: self.session.controller.world.revision(),
            source_operation_id, source_receipt, counts: [counts.0, counts.1, counts.2], action,
            always_repair_control: NativeOwnedRepairAction::Repair,
            never_repair_control: NativeOwnedRepairAction::ContinueDamaged,
            stage: Stage::Frozen, repair_boundary: None, failure: None,
        });
        // Fail closed even if serialization or the observer unwinds. The
        // callback has no mutable owner access and cannot release this latch.
        self.session.retired = true;
        self.session.controller.retired = true;
        let observed = catch_unwind(AssertUnwindSafe(|| {
            let value = serde_json::to_value(self.owned_repair_choice.as_ref().expect("latched"))
                .map_err(|e| e.to_string())?;
            observer(value)
        }));
        let observer_error = match observed {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(error),
            Err(_) => Some("observer panic; decision retained".into()),
        };
        if let Some(error) = observer_error {
            let record = self.owned_repair_choice.as_mut().expect("latched");
            record.stage = Stage::ObserverFailed;
            record.failure = Some(error);
            return Err(NativeOwnedRepairError::ObserverFailed);
        }
        self.session.retired = false;
        self.session.controller.retired = false;
        let executed = catch_unwind(AssertUnwindSafe(|| -> Result<(), NativeRepairError> {
            match action {
                NativeOwnedRepairAction::ContinueDamaged =>
                    self.step_damaged_idle(ACTION_ID, ambient, variant, evaluate, NativeDispatchCut::None),
                NativeOwnedRepairAction::Repair => {
                    let intent = self.repair_intent()?;
                    let receipt = self.repair(REPAIR_ID, intent, NativeRepairCut::None)?;
                    let after = self.session.validate_quiescent().map_err(|_| NativeRepairError::Uncertain)?;
                    // Record the real repair boundary before a fallible native
                    // action; repair itself must not count as Request learning.
                    let record = self.owned_repair_choice.as_mut().expect("latched");
                    record.repair_boundary = Some(RepairBoundary {
                        receipt: receipt.clone(), counts: [after.0, after.1, after.2],
                        owner_cycle: self.session.owner.cycle,
                        world_revision: self.session.controller.world.revision(),
                        policy_draws: self.session.controller.rng.draw_count(),
                        provider_draws: self.session.provider.count,
                    });
                    if receipt.stage != NativeRepairStage::Activated || receipt.paid_ticks != PRICE
                        || receipt.creations != 1 || after != counts
                        || self.session.owner.cycle != record.owner_cycle
                        || self.session.controller.world.revision() != record.world_revision {
                        return Err(NativeRepairError::Uncertain);
                    }
                    self.step(self.token()?, ACTION_ID, ambient, variant, evaluate, NativeDispatchCut::None)
                }
            }
        }));
        let result = match executed { Ok(result) => result, Err(_) => Err(NativeRepairError::Uncertain) };
        let record = self.owned_repair_choice.as_mut().expect("latched");
        match result {
            Ok(()) => { record.stage = Stage::Completed; Ok(()) },
            Err(error) => {
                record.stage = Stage::ExecutionFailed;
                record.failure = Some(format!("{error:?}; effects retained, no retry"));
                self.session.retired = true;
                self.session.controller.retired = true;
                Err(NativeOwnedRepairError::Boundary(error))
            },
        }
    }
}
