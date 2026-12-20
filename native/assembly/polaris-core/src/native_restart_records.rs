//! Private journal DTO mapping. Admission/installation belongs to the joint owner.
//! Native tokens/intents/receipts remain non-deserializable execution types.
use super::ResumePermit;
use super::super::{NativePaidOwner,NativeEndpointToken,NativeRepairIntent,NativeRepairReceipt,
    NativeRepairStage,Endpoint,Repair,Operation,OperationStage};
use super::super::owned_choice::restart::OwnedChoiceData;
use crate::internal_resource_choice::{Choice,Receipt,Report};
use crate::internal_resource_choice::resource_percept::RecordedMetadata;
use crate::internal_resource_choice::resource_session::resource_owner_session::{
    ResourceOwnerStep,ResourceDecisionControls,ResourceSupport};
use crate::lifecycle::CycleResult;
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct TokenData {
    pub(in crate::internal_resource_choice) owner:[u8;32],
    pub(in crate::internal_resource_choice) world:[u8;32],
    pub(in crate::internal_resource_choice) custody:u64,
    pub(in crate::internal_resource_choice) slot:u64,
    pub(in crate::internal_resource_choice) generation:u64,
}
impl TokenData {
    pub(in crate::internal_resource_choice) fn capture(t:&NativeEndpointToken)->Self {
        Self {owner:t.owner,world:t.world,custody:t.custody,slot:t.slot,generation:t.generation}
    }
    pub(in crate::internal_resource_choice) fn restore(self,permit:&ResumePermit)->Result<NativeEndpointToken,String>{
        permit.check_identity(self.owner,self.world,self.custody)?;
        Ok(NativeEndpointToken {owner:self.owner,world:self.world,custody:self.custody,slot:self.slot,generation:self.generation})
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct IntentData {
    pub(in crate::internal_resource_choice) owner:[u8;32],
    pub(in crate::internal_resource_choice) world:[u8;32],
    pub(in crate::internal_resource_choice) custody:u64,
    pub(in crate::internal_resource_choice) old:u64,
    pub(in crate::internal_resource_choice) new:u64,
    pub(in crate::internal_resource_choice) price_ticks:u64,
}
impl IntentData {
    pub(in crate::internal_resource_choice) fn capture(i:&NativeRepairIntent)->Self {
        Self {owner:i.owner,world:i.world,custody:i.custody,old:i.old,new:i.new,price_ticks:i.price_ticks}
    }
    pub(in crate::internal_resource_choice) fn restore(self,permit:&ResumePermit)->Result<NativeRepairIntent,String>{
        permit.check_identity(self.owner,self.world,self.custody)?;
        Ok(NativeRepairIntent {owner:self.owner,world:self.world,custody:self.custody,
            old:self.old,new:self.new,price_ticks:self.price_ticks})
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) enum RepairStageData { Prepared,Paid,ConstructedInactive,Activated,DeclinedUnpaid }
impl RepairStageData {
    fn capture(s:NativeRepairStage)->Self {match s {
        NativeRepairStage::Prepared=>Self::Prepared,NativeRepairStage::Paid=>Self::Paid,
        NativeRepairStage::ConstructedInactive=>Self::ConstructedInactive,
        NativeRepairStage::Activated=>Self::Activated,NativeRepairStage::DeclinedUnpaid=>Self::DeclinedUnpaid,
    }}
    fn restore(self)->NativeRepairStage {match self {
        Self::Prepared=>NativeRepairStage::Prepared,Self::Paid=>NativeRepairStage::Paid,
        Self::ConstructedInactive=>NativeRepairStage::ConstructedInactive,
        Self::Activated=>NativeRepairStage::Activated,Self::DeclinedUnpaid=>NativeRepairStage::DeclinedUnpaid,
    }}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct RepairReceiptData {
    pub(in crate::internal_resource_choice) id:u64,
    pub(in crate::internal_resource_choice) intent:IntentData,
    pub(in crate::internal_resource_choice) stage:RepairStageData,
    pub(in crate::internal_resource_choice) paid_ticks:u64,
    pub(in crate::internal_resource_choice) creations:u64,
}
impl RepairReceiptData {
    pub(in crate::internal_resource_choice) fn capture(r:&NativeRepairReceipt)->Self {
        Self {id:r.id,intent:IntentData::capture(&r.intent),stage:RepairStageData::capture(r.stage),
            paid_ticks:r.paid_ticks,creations:r.creations}
    }
    pub(in crate::internal_resource_choice) fn restore(self,permit:&ResumePermit)->Result<NativeRepairReceipt,String>{
        Ok(NativeRepairReceipt {id:self.id,intent:self.intent.restore(permit)?,stage:self.stage.restore(),
            paid_ticks:self.paid_ticks,creations:self.creations})
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct EndpointData {
    pub(in crate::internal_resource_choice) token:TokenData,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) repair_id:Option<u64>,
}
impl EndpointData {
    fn capture(e:&Endpoint)->Self {Self {token:TokenData::capture(&e.token),repair_id:e.repair_id}}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct RepairData {
    pub(in crate::internal_resource_choice) id:u64,
    pub(in crate::internal_resource_choice) intent:IntentData,
    pub(in crate::internal_resource_choice) stage:RepairStageData,
    pub(in crate::internal_resource_choice) paid_ticks:u64,
    pub(in crate::internal_resource_choice) creations:u64,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) object:Option<EndpointData>,
    pub(in crate::internal_resource_choice) stages:Vec<RepairStageData>,
}
impl RepairData {
    fn capture(r:&Repair)->Self {Self {id:r.id,intent:IntentData::capture(&r.intent),
        stage:RepairStageData::capture(r.stage),paid_ticks:r.paid_ticks,creations:r.creations,
        object:r.object.as_ref().map(EndpointData::capture),stages:r.stages.iter().copied().map(RepairStageData::capture).collect()}}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct ReportData {
    pub(in crate::internal_resource_choice) channel:String,
    pub(in crate::internal_resource_choice) choice:Choice,
    pub(in crate::internal_resource_choice) actual:Receipt,
    pub(in crate::internal_resource_choice) actual_net_ticks:i64,
    pub(in crate::internal_resource_choice) memory_len:usize,
}
impl ReportData {
    fn capture(r:&Report)->Self {Self {channel:r.channel.into(),choice:r.choice.clone(),actual:r.actual,
        actual_net_ticks:r.actual_net_ticks,memory_len:r.memory_len}}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct StepData {
    pub(in crate::internal_resource_choice) native:CycleResult,
    pub(in crate::internal_resource_choice) input:RecordedMetadata,
    pub(in crate::internal_resource_choice) resource:ReportData,
    pub(in crate::internal_resource_choice) controls:ResourceDecisionControls,
    pub(in crate::internal_resource_choice) support_after:ResourceSupport,
}
impl StepData {
    fn capture(s:&ResourceOwnerStep)->Self {Self {native:s.native.clone(),input:RecordedMetadata::capture(&s.input),
        resource:ReportData::capture(&s.resource),controls:s.controls.clone(),support_after:s.support_after}}
}

#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) enum OperationStageData { InFlight,CompletedUndelivered,Delivered,Uncertain }
impl OperationStageData {
    fn capture(s:OperationStage)->Self {match s {OperationStage::InFlight=>Self::InFlight,
        OperationStage::CompletedUndelivered=>Self::CompletedUndelivered,
        OperationStage::Delivered=>Self::Delivered,OperationStage::Uncertain=>Self::Uncertain}}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct OperationData {
    pub(in crate::internal_resource_choice) id:u64,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) token:Option<TokenData>,
    pub(in crate::internal_resource_choice) stage:OperationStageData,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) damaged_generation:Option<u64>,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) report:Option<StepData>,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) failure:Option<String>,
}
impl OperationData {
    fn capture(o:&Operation)->Result<Self,String>{
        if o.failure.is_some(){return Err("clean restart capture refuses operation failure".into());}
        Ok(Self {id:o.id,token:o.token.as_ref().map(TokenData::capture),stage:OperationStageData::capture(o.stage),
            damaged_generation:o.damaged_generation,report:o.report.as_ref().map(StepData::capture),failure:None})
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::internal_resource_choice) struct Records {
    pub(in crate::internal_resource_choice) owner:[u8;32],
    pub(in crate::internal_resource_choice) world:[u8;32],
    pub(in crate::internal_resource_choice) custody:u64,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) endpoint:Option<EndpointData>,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) damaged:Option<u64>,
    pub(in crate::internal_resource_choice) repairs:Vec<RepairData>,
    pub(in crate::internal_resource_choice) operations:Vec<OperationData>,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) pending:Option<usize>,
    pub(in crate::internal_resource_choice) operation_limit:usize,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) owned_repair_choice:Option<OwnedChoiceData>,
    pub(in crate::internal_resource_choice) session_retired:bool,
    #[serde(deserialize_with="crate::internal_resource_choice::required_option")]
    pub(in crate::internal_resource_choice) frozen_controls:Option<ResourceDecisionControls>,
}
impl Records {
    pub(in crate::internal_resource_choice) fn capture(o:&NativePaidOwner<'_>)->Result<Self,String>{
        let operations=o.operations.iter().map(OperationData::capture).collect::<Result<Vec<_>,_>>()?;
        let owned_repair_choice=o.owned_repair_choice.as_ref().map(OwnedChoiceData::capture).transpose()?;
        Ok(Self {owner:o.owner,world:o.world,custody:o.custody,endpoint:o.endpoint.as_ref().map(EndpointData::capture),
            damaged:o.damaged,repairs:o.repairs.iter().map(RepairData::capture).collect(),operations,pending:o.pending,
            operation_limit:o.operation_limit,owned_repair_choice,session_retired:o.session.retired,
            frozen_controls:o.session.frozen_controls.clone()})
    }
}
