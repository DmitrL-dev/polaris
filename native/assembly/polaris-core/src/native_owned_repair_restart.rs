//! Private data mapping only. Joint admission validates identities/journals/latches.
//! Wire decoding neither chooses an action nor issues execution authority.
use super::{NativeOwnedRepairAction,OwnedRepairChoice,RepairBoundary,Stage};
use crate::internal_resource_choice::Receipt;
use crate::internal_resource_choice::resource_session::resource_owner_session::paid_repair::restart::records::RepairReceiptData;
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) enum ActionData { Repair,ContinueDamaged }
impl ActionData {
    fn capture(action:NativeOwnedRepairAction)->Self {match action {
        NativeOwnedRepairAction::Repair=>Self::Repair,
        NativeOwnedRepairAction::ContinueDamaged=>Self::ContinueDamaged,
    }}
    fn restore(self)->NativeOwnedRepairAction {match self {
        Self::Repair=>NativeOwnedRepairAction::Repair,
        Self::ContinueDamaged=>NativeOwnedRepairAction::ContinueDamaged,
    }}
}

#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) enum StageData { Frozen,Completed,ObserverFailed,ExecutionFailed }
impl StageData {
    fn capture(stage:Stage)->Self {match stage {
        Stage::Frozen=>Self::Frozen,Stage::Completed=>Self::Completed,
        Stage::ObserverFailed=>Self::ObserverFailed,Stage::ExecutionFailed=>Self::ExecutionFailed,
    }}
    fn restore(self)->Stage {match self {
        Self::Frozen=>Stage::Frozen,Self::Completed=>Stage::Completed,
        Self::ObserverFailed=>Stage::ObserverFailed,Self::ExecutionFailed=>Stage::ExecutionFailed,
    }}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct BoundaryData {
    pub(in crate::internal_resource_choice) receipt:RepairReceiptData,
    pub(in crate::internal_resource_choice) counts:[u64;3],
    pub(in crate::internal_resource_choice) owner_cycle:usize,
    pub(in crate::internal_resource_choice) world_revision:u64,
    pub(in crate::internal_resource_choice) policy_draws:u64,
    pub(in crate::internal_resource_choice) provider_draws:u64,
}
impl BoundaryData {
    fn capture(boundary:&RepairBoundary)->Self {Self {
        receipt:RepairReceiptData::capture(&boundary.receipt),counts:boundary.counts,
        owner_cycle:boundary.owner_cycle,world_revision:boundary.world_revision,
        policy_draws:boundary.policy_draws,provider_draws:boundary.provider_draws,
    }}
    fn restore(self,permit:&super::super::restart::ResumePermit)->Result<RepairBoundary,String>{
        Ok(RepairBoundary {receipt:self.receipt.restore(permit)?,counts:self.counts,
            owner_cycle:self.owner_cycle,world_revision:self.world_revision,
            policy_draws:self.policy_draws,provider_draws:self.provider_draws})
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct OwnedChoiceData {
    pub(in crate::internal_resource_choice) decision_id:u64,
    pub(in crate::internal_resource_choice) repair_id:u64,
    pub(in crate::internal_resource_choice) action_id:u64,
    pub(in crate::internal_resource_choice) owner:[u8;32],
    pub(in crate::internal_resource_choice) world:[u8;32],
    pub(in crate::internal_resource_choice) custody:u64,
    pub(in crate::internal_resource_choice) damaged_generation:u64,
    pub(in crate::internal_resource_choice) owner_cycle:usize,
    pub(in crate::internal_resource_choice) world_revision:u64,
    pub(in crate::internal_resource_choice) source_operation_id:u64,
    pub(in crate::internal_resource_choice) source_receipt:Receipt,
    pub(in crate::internal_resource_choice) counts:[u64;3],
    pub(in crate::internal_resource_choice) action:ActionData,
    pub(in crate::internal_resource_choice) always_repair_control:ActionData,
    pub(in crate::internal_resource_choice) never_repair_control:ActionData,
    pub(in crate::internal_resource_choice) stage:StageData,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) repair_boundary:Option<BoundaryData>,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) failure:Option<String>,
}
impl OwnedChoiceData {
    pub(in crate::internal_resource_choice::resource_session::resource_owner_session::paid_repair) fn capture(choice:&OwnedRepairChoice)->Result<Self,String>{
        Ok(Self {decision_id:choice.decision_id,repair_id:choice.repair_id,action_id:choice.action_id,
            owner:choice.owner,world:choice.world,custody:choice.custody,
            damaged_generation:choice.damaged_generation,owner_cycle:choice.owner_cycle,
            world_revision:choice.world_revision,source_operation_id:choice.source_operation_id,
            source_receipt:choice.source_receipt,counts:choice.counts,action:ActionData::capture(choice.action),
            always_repair_control:ActionData::capture(choice.always_repair_control),
            never_repair_control:ActionData::capture(choice.never_repair_control),
            stage:StageData::capture(choice.stage),
            repair_boundary:choice.repair_boundary.as_ref().map(BoundaryData::capture),failure:choice.failure.clone()})
    }
    pub(in crate::internal_resource_choice::resource_session::resource_owner_session::paid_repair) fn restore(self,permit:&super::super::restart::ResumePermit)
        ->Result<OwnedRepairChoice,String>{
        let repair_boundary=self.repair_boundary.map(|b|b.restore(permit)).transpose()?;
        Ok(OwnedRepairChoice {decision_id:self.decision_id,repair_id:self.repair_id,action_id:self.action_id,
            owner:self.owner,world:self.world,custody:self.custody,damaged_generation:self.damaged_generation,
            owner_cycle:self.owner_cycle,world_revision:self.world_revision,
            source_operation_id:self.source_operation_id,source_receipt:self.source_receipt,counts:self.counts,
            action:self.action.restore(),always_repair_control:self.always_repair_control.restore(),
            never_repair_control:self.never_repair_control.restore(),stage:self.stage.restore(),
            repair_boundary,failure:self.failure})
    }
}
