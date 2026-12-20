//! Cross-journal admission. No actor, world transition or learner is replayed.
use super::*;
use super::records::*;
use crate::internal_resource_choice::{Action,Receipt,NetEnergy,ticks};
use super::super::owned_choice::restart::{ActionData,StageData};

fn need(ok:bool,why:&str)->Result<(),String>{if ok {Ok(())}else{Err(why.into())}}
fn counts(rows:&[crate::internal_resource_choice::Row])->[u64;3] {
    let (mut successes,mut failures)=(0,0);
    for row in rows {
        if row.actual.action==Action::RequestLocalAbsorption {
            if row.actual.actual_received_ticks==0 {failures+=1;}else{successes+=1;}
        }
    }[successes,failures,successes+failures]
}
fn support(c:[u64;3])->ResourceSupport {
    if c[2]==0 {ResourceSupport::PriorOnly}
    else {ResourceSupport::Observed {successes:c[0],failures:c[1]}}
}
fn token(t:&TokenData,r:&Records,generation:u64)->Result<(),String>{
    need((t.owner,t.world,t.custody,t.slot,t.generation)==(r.owner,r.world,r.custody,0,generation),
        "historical endpoint identity/generation mismatch")
}
fn input(data:&StepData,index:usize,h:&HistoryBoundary,capacity:u32)->Result<ResourcePerceptMetadata,String>{
    // A small private copy lets admission validate a consuming DTO without
    // minting an action capability or changing the original journal.
    let bytes=cbor(&data.input)?;
    let dto:crate::internal_resource_choice::resource_percept::RecordedMetadata=
        ciborium::from_reader(bytes.as_slice()).map_err(fail)?;
    let completed=h.initial_cycle().checked_add(index).ok_or("input clock overflow")?;
    dto.restore(completed,completed.checked_add(1).ok_or("input clock overflow")?,index as u64,
        h.input_atp_bits(index).map_err(fail)?,capacity,
        index.checked_sub(1).map(|j|&h.rows()[j].actual)).map_err(fail)
}
fn readout(d:&ResourceDecisionReadout,expected:ResourceSupport)->Result<(),String>{
    need(d.support==expected && [d.score,d.predicted_success,d.extrinsic_request_minus_idle,
        d.parameter_information_nats,d.total_request_minus_idle,d.epistemic_coefficient]
        .iter().all(|x|x.is_finite()),"decision readout support or finite-value mismatch")
}
pub(super) fn validate_records(r:&Records,h:&HistoryBoundary,org:&Organism)->Result<(),String>{
    validate_admitted_records(r,h,org,None)
}
#[cfg(feature="native-local-settlement-v1")]
pub(super) fn validate_completed_records(r:&Records,h:&HistoryBoundary,org:&Organism)->Result<(),String>{
    let last=r.operations.len().checked_sub(1).ok_or("completed capture has no operation")?;
    validate_admitted_records(r,h,org,Some(last))
}
fn validate_admitted_records(r:&Records,h:&HistoryBoundary,org:&Organism,last_completed:Option<usize>)->Result<(),String>{
    h.validate_owner(org).map_err(fail)?;
    let (world,_,custody)=h.binding();
    need((r.owner,r.world,r.custody)==(digest(h.owner_key().as_bytes()),world,custody),
        "joint owner/world/custody mismatch")?;
    need(!r.session_retired && r.pending==last_completed,"delivery pending or retired owner mismatch")?;
    need(matches!(r.operation_limit,8|18) && r.operations.len()<=r.operation_limit
        && r.operations.len()==h.rows().len() && r.repairs.len()<=CAPACITY,
        "operation/repair journal capacity or coverage mismatch")?;
    let mut generation=0;let mut paid=Vec::new();let mut last_repair=None;
    for (i,repair) in r.repairs.iter().enumerate() {
        let intent=&repair.intent;
        need(!r.repairs[..i].iter().any(|x|x.id==repair.id),"duplicate repair id")?;
        need((intent.owner,intent.world,intent.custody)==(r.owner,r.world,r.custody)
            && intent.old==generation && intent.old.checked_add(1)==Some(intent.new)
            && intent.price_ticks==PRICE && repair.object.is_none(),"repair intent/object mismatch")?;
        match repair.stage {
            RepairStageData::Activated=>{
                need(repair.paid_ticks==PRICE && repair.creations==1
                    && repair.stages==[RepairStageData::Prepared,RepairStageData::Paid,
                        RepairStageData::ConstructedInactive,RepairStageData::Activated],
                    "activated repair was not paid/constructed exactly once")?;
                need(h.paid_revision(repair.id).is_some(),"repair missing historical debit")?;
                paid.push(crate::internal_resource_choice::boundary_debit::PaidRepairData {
                    id:repair.id,old:intent.old,new:intent.new,paid_ticks:repair.paid_ticks});
                generation=intent.new;last_repair=Some(repair.id);
            },
            RepairStageData::DeclinedUnpaid=>need(repair.paid_ticks==0 && repair.creations==0
                && repair.stages==[RepairStageData::Prepared,RepairStageData::DeclinedUnpaid],
                "declined repair contains payment/creation")?,
            _=>return Err("unfinished repair cannot be clean-resumed".into()),
        }
    }
    need(same(&paid,&h.paid_repairs())?,"repair journal and independent debit witnesses disagree")?;
    match (&r.endpoint,r.damaged) {
        (Some(endpoint),None)=>{
            token(&endpoint.token,r,generation)?;
            need(endpoint.repair_id==last_repair,"endpoint repair provenance mismatch")?;
        },
        (None,Some(damaged))=>need(damaged==generation,"damaged endpoint generation mismatch")?,
        _=>return Err("exactly one healthy or damaged endpoint state required".into()),
    }
    let capacity=org.metabolism.atp_max.to_bits();
    let capacity_ticks=ticks(f32::from_bits(capacity)).map_err(fail)?;
    for (i,op) in r.operations.iter().enumerate() {
        need(!r.operations[..i].iter().any(|x|x.id==op.id),"duplicate operation id")?;
        let expected_stage=if Some(i)==last_completed {OperationStageData::CompletedUndelivered}
            else {OperationStageData::Delivered};
        need(op.stage==expected_stage && op.failure.is_none(),
            "operation stage/failure outside admitted completed boundary")?;
        let report=op.report.as_ref().ok_or("delivered operation missing full report")?;
        let row=&h.rows()[i];let actual=&report.resource;
        let op_generation=r.repairs.iter().filter(|x|x.stage==RepairStageData::Activated
            && h.paid_revision(x.id).is_some_and(|rev|rev<=i as u64))
            .map(|x|x.intent.new).last().unwrap_or(0);
        match (&op.token,op.damaged_generation) {
            (Some(t),None)=>token(t,r,op_generation)?,
            (None,Some(g))=>need(g==op_generation && row.actual.action==Action::Idle,
                "damaged executor issued non-idle or wrong-generation action")?,
            _=>return Err("operation endpoint provenance missing/ambiguous".into()),
        }
        need(actual.choice==row.choice && actual.actual==row.actual
            && actual.actual_net_ticks==NetEnergy::from_receipt(&row.actual).map_err(fail)?.0
            && actual.channel==row.choice.channel() && actual.memory_len==i+1,
            "operation report differs from committed resource row")?;
        // This version supports constant native capacity. Variable-capacity
        // trajectories require a separately recorded capacity boundary contract.
        need(row.choice.need.capacity_ticks==capacity_ticks,"changing native capacity unsupported")?;
        let _=input(report,i,h,capacity)?;
        need(report.native.cycle==row.actual.cycle
            && report.native.atp.to_bits()==row.actual.atp_before_bits
            && [report.native.score,report.native.dopamine,report.native.cortisol,
                report.native.prediction_error,report.native.myelin_level].iter().all(|x|x.is_finite()),
            "native return/resource input boundary mismatch")?;
        let before=support(counts(&h.rows()[..i]));
        let controls=&report.controls;
        need(controls.cycle==row.actual.cycle && controls.revision_before==i as u64
            && controls.actual_mode==h.expected_mode() && controls.eta1==controls.eta1_sham,
            "frozen controls boundary/mode/sham mismatch")?;
        readout(&controls.eta1,before)?;readout(&controls.eta0,before)?;
        readout(&controls.eta1_sham,before)?;readout(&controls.frozen_prior,ResourceSupport::PriorOnly)?;
        let selected=match controls.actual_mode {ResourceEpistemicMode::Eta1=>&controls.eta1,
            ResourceEpistemicMode::Eta0=>&controls.eta0};
        need(selected.action==row.choice.action && selected.reason==row.choice.reason
            && row.choice.score.map(f64::to_bits)==Some(selected.score.to_bits()),
            "actual choice differs from frozen selected decision")?;
        need(report.support_after==support(counts(&h.rows()[..=i])),"post-step support mismatch")?;
    }
    let last_controls=r.operations.last().and_then(|o|o.report.as_ref()).map(|s|&s.controls);
    need(r.frozen_controls.as_ref()==last_controls,"session frozen controls not last completed controls")?;
    validate_latch(r,h)
}

fn validate_latch(r:&Records,h:&HistoryBoundary)->Result<(),String>{
    let Some(latch)=&r.owned_repair_choice else {return Ok(());};
    let n=usize::try_from(latch.world_revision).map_err(|_|"owned decision revision overflow")?;
    need(n<h.rows().len() && (latch.owner,latch.world,latch.custody)==(r.owner,r.world,r.custody)
        && latch.owner_cycle==h.initial_cycle().checked_add(n).ok_or("decision clock overflow")?
        && (latch.decision_id,latch.repair_id,latch.action_id)==(501,701,2)
        && matches!(latch.stage,StageData::Completed) && latch.failure.is_none()
        && matches!(latch.always_repair_control,ActionData::Repair)
        && matches!(latch.never_repair_control,ActionData::ContinueDamaged),
        "owned decision binding/stage/control mismatch")?;
    let expected=counts(&h.rows()[..n]);
    need(latch.counts==expected && expected[2]>0 && (expected[0]==0 || expected[1]==0),
        "owned decision lacks stationary binary evidence")?;
    let source=r.operations[..n].iter().find(|o|o.report.as_ref().is_some_and(|s|
        s.resource.actual.action==Action::RequestLocalAbsorption)).ok_or("missing owned source receipt")?;
    need(latch.source_operation_id==source.id
        && latch.source_receipt==source.report.as_ref().unwrap().resource.actual,
        "owned decision source is not first actual Request receipt")?;
    let action=&r.operations[n];
    need(action.id==latch.action_id,"owned decision action missing at its boundary")?;
    match (&latch.action,&latch.repair_boundary) {
        (ActionData::Repair,Some(boundary))=>{
            need(expected[0]>0 && expected[1]==0,"repair not selected by acquired evidence")?;
            let repair=r.repairs.iter().find(|x|x.id==latch.repair_id).ok_or("owned repair missing")?;
            need(repair.stage==RepairStageData::Activated && h.paid_revision(repair.id)==Some(n as u64)
                && repair.intent.old==latch.damaged_generation
                && boundary.receipt.id==repair.id && same(&boundary.receipt.intent,&repair.intent)?
                && boundary.receipt.stage==repair.stage && boundary.receipt.paid_ticks==repair.paid_ticks
                && boundary.receipt.creations==repair.creations
                && boundary.counts==expected && boundary.owner_cycle==latch.owner_cycle
                && boundary.world_revision==n as u64 && boundary.policy_draws==3*n as u64
                && boundary.provider_draws==n as u64,
                "owned repair boundary changed experience or lacks paid provenance")?;
            need(action.token.as_ref().is_some_and(|t|t.generation==repair.intent.new)
                && action.damaged_generation.is_none(),"owned action not through repaired endpoint")?;
        },
        (ActionData::ContinueDamaged,None)=>{
            need(expected[0]==0 && expected[1]>0
                && !r.repairs.iter().any(|x|x.id==latch.repair_id)
                && action.token.is_none() && action.damaged_generation==Some(latch.damaged_generation)
                && action.report.as_ref().unwrap().resource.actual.action==Action::Idle,
                "continue-damaged latch changed endpoint or action")?;
        },
        _=>return Err("owned choice and paid boundary disagree".into()),
    }Ok(())
}

pub(super) struct Restored {
    pub owner:[u8;32],pub world:[u8;32],pub custody:u64,
    pub endpoint:Option<Endpoint>,pub damaged:Option<u64>,pub repairs:Vec<Repair>,
    pub operations:Vec<Operation>,pub operation_limit:usize,
    pub owned_repair_choice:Option<super::super::owned_choice::OwnedRepairChoice>,
    pub frozen_controls:Option<ResourceDecisionControls>,
}
pub(super) fn restore_records(r:Records,h:&HistoryBoundary,capacity:u32,permit:&ResumePermit)->Result<Restored,String>{
    permit.check_identity(r.owner,r.world,r.custody)?;
    let endpoint=r.endpoint.map(|e|Ok::<_,String>(Endpoint {token:e.token.restore(permit)?,repair_id:e.repair_id})).transpose()?;
    let mut operations=Vec::new();operations.try_reserve_exact(r.operation_limit).map_err(fail)?;
    for (i,op) in r.operations.into_iter().enumerate() {
        let step=op.report.ok_or("missing report at install")?;
        let metadata=input(&step,i,h,capacity)?;
        let report=Report {channel:step.resource.choice.channel(),choice:step.resource.choice,
            actual:step.resource.actual,actual_net_ticks:step.resource.actual_net_ticks,memory_len:step.resource.memory_len};
        operations.push(Operation {id:op.id,token:op.token.map(|t|t.restore(permit)).transpose()?,
            stage:OperationStage::Delivered,damaged_generation:op.damaged_generation,
            report:Some(ResourceOwnerStep {native:step.native,input:metadata,resource:report,
                controls:step.controls,support_after:step.support_after}),failure:None});
    }
    let mut repairs=Vec::new();repairs.try_reserve_exact(CAPACITY).map_err(fail)?;
    for repair in r.repairs {
        let stage=match repair.stage {RepairStageData::Activated=>NativeRepairStage::Activated,
            RepairStageData::DeclinedUnpaid=>NativeRepairStage::DeclinedUnpaid,
            _=>return Err("unfinished repair at install".into())};
        let stages=repair.stages.into_iter().map(|s|match s {
            RepairStageData::Prepared=>NativeRepairStage::Prepared,
            RepairStageData::Paid=>NativeRepairStage::Paid,
            RepairStageData::ConstructedInactive=>NativeRepairStage::ConstructedInactive,
            RepairStageData::Activated=>NativeRepairStage::Activated,
            RepairStageData::DeclinedUnpaid=>NativeRepairStage::DeclinedUnpaid}).collect();
        repairs.push(Repair {id:repair.id,intent:repair.intent.restore(permit)?,stage,
            paid_ticks:repair.paid_ticks,creations:repair.creations,object:None,stages});
    }
    Ok(Restored {owner:r.owner,world:r.world,custody:r.custody,endpoint,damaged:r.damaged,
        repairs,operations,operation_limit:r.operation_limit,
        owned_repair_choice:r.owned_repair_choice.map(|c|c.restore(permit)).transpose()?,
        frozen_controls:r.frozen_controls})
}
