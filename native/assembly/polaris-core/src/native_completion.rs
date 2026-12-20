//! Same-key native completion continuity; reconciliation never issues an owner.
//! Raw ambient causality uses the trusted closed writer and durable Request;
//! StepData itself does not contain a second copy or digest of that raw input.
use super::*;
use native_restart_authority_v1::{Completion,CompletionValidation,Invocation,Reconciliation};

/// Durable READY data only. HEAD is still dirty; this is not publication.
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct ReadyCompletion {
    pub operation:u64,
    pub transaction:u64,
    pub candidate_revision:u64,
    pub payload_sha256:[u8;32],
    pub result_sha256:[u8;32],
    pub request_sha256:[u8;32],
}

fn validate_transition(before_bytes:&[u8],intent:&Invocation,candidate_bytes:&[u8],candidate:Head,
    result_sha256:[u8;32],restart_profile:&RestartProfile)->Result<settlement::SavedResult,String> {
    let request=invocation::decode_request_profile(&intent.request,restart_profile)?;
    if request.operation!=intent.native_operation || request.origin_epoch!=intent.origin_epoch
        || intent.before.pending_operation.is_some() || candidate.world!=intent.before.world
        || candidate.revision!=intent.before.revision.checked_add(1).ok_or("completion revision overflow")?
        || candidate.last_operation!=intent.transaction || candidate.pending_operation.is_some() {
        return Err("completion intent/request/head binding mismatch".into());
    }
    let before=decode_admitted_profile(before_bytes,intent.before,false,restart_profile)?;
    let after=decode_admitted_profile(candidate_bytes,candidate,true,restart_profile)?;
    if let RestartProfile::UsedHead(expected)=restart_profile {
        let before_head=HeadSidecar::capture(&before.org,expected,[0;32]).map_err(fail)?;
        let after_head=HeadSidecar::capture(&after.org,expected,[0;32]).map_err(fail)?;
        let a=before_head.witness(&before.org,expected,[0;32]).map_err(fail)?;
        let b=after_head.witness(&after.org,expected,[0;32]).map_err(fail)?;
        if a["head_sha256"]!=b["head_sha256"] {return Err("completion used head changed".into());}
    }
    let n=before.records.operations.len();
    if before.completed || before.records.pending.is_some() || !after.completed || after.records.pending!=Some(n)
        || after.records.operations.len()!=n.checked_add(1).ok_or("operation overflow")?
        || before.epoch!=intent.origin_epoch || after.epoch!=before.epoch
        || request.ambient_bits.len()!=before.org.cell.d_model || after.org.cell.d_model!=before.org.cell.d_model
        || after.org.metabolism.atp_max.to_bits()!=before.org.metabolism.atp_max.to_bits()
        || (before.records.owner,before.records.world,before.records.custody)!=(after.records.owner,after.records.world,after.records.custody)
        || before.records.world!=intent.before.world || before.records.operation_limit!=after.records.operation_limit
        || !same(&before.records.endpoint,&after.records.endpoint)? || before.records.damaged!=after.records.damaged
        || !same(&before.records.repairs,&after.records.repairs)?
        || !same(&before.records.owned_repair_choice,&after.records.owned_repair_choice)? {
        return Err("completion before/after identity/epoch/journal boundary mismatch".into());
    }
    let endpoint=before.records.endpoint.as_ref().ok_or("completion request needs original endpoint")?;
    if request.token!=endpoint.token {return Err("completion original request token mismatch".into());}
    for(old,new)in before.records.operations.iter().zip(&after.records.operations) {
        if !same(old,new)? {return Err("completion old operations prefix mismatch".into());}
    }
    after.history.validate_extension_from(&before.history).map_err(fail)?;
    let last=&after.records.operations[n];
    if last.id!=request.operation || last.token!=Some(request.token)
        || last.stage!=records::OperationStageData::CompletedUndelivered || last.failure.is_some() {
        return Err("completion last operation/token/stage mismatch".into());
    }
    let report=last.report.as_ref().ok_or("completion lacks exact final StepData")?;
    let metadata_bytes=cbor(&report.input)?;
    let metadata:crate::internal_resource_choice::resource_percept::RecordedMetadata=
        ciborium::from_reader(metadata_bytes.as_slice()).map_err(fail)?;
    metadata.restore(before.org.cycle,before.org.cycle.checked_add(1).ok_or("completion clock overflow")?,n as u64,
        before.org.metabolism.atp.to_bits(),before.org.metabolism.atp_max.to_bits(),
        before.history.rows().last().map(|row|&row.actual)).map_err(fail)?;
    match request.evaluator {
        invocation::EvaluationRecipe::ZeroScoreNset1V1=>{
            if report.native.score.to_bits()!=0.0f32.to_bits() || report.native.event_type!="NSET1" {
                return Err("completion closed evaluator result mismatch".into());
            }
        },
    }
    let result=settlement::result_data(&after,candidate,request.operation)?;
    if result.result_sha256!=result_sha256 {return Err("completion canonical result hash mismatch".into());}
    Ok(result)
}
#[cfg(feature="native-completion-qualification-v1")]
fn semantic_controls(before:&[u8],intent:&Invocation,candidate:&[u8],head:Head,result:[u8;32],restart_profile:&RestartProfile)->Result<Value,String> {
    validate_transition(before,intent,candidate,head,result,restart_profile)?;
    let mut wrong=result;wrong[0]^=1;
    if validate_transition(before,intent,candidate,head,wrong,restart_profile).is_ok(){return Err("wrong result hash control accepted".into());}
    {
        let mut request=invocation::decode_request_profile(&intent.request,restart_profile)?;request.build.source.push('x');
        let mut changed=intent.clone();changed.request=cbor(&request)?;
        if validate_transition(before,&changed,candidate,head,result,restart_profile).is_ok(){return Err("wrong Request Build control accepted".into());}
    }
    if validate_transition(candidate,intent,candidate,head,result,restart_profile).is_ok(){return Err("candidate-as-before control accepted".into());}
    {
        let mut envelope:Envelope=ciborium::from_reader(candidate).map_err(fail)?;
        if envelope.records.operations.len()<2 {return Err("old-score control needs nonempty before history".into());}
        let old=envelope.records.operations[0].report.as_mut().ok_or("old report absent")?;
        old.native.score=if old.native.score==0.125{0.25}else{0.125};
        let changed=cbor(&envelope)?;drop(envelope);
        let changed_head=Head{payload_size:changed.len() as u64,payload_sha256:digest(&changed),..head};
        drop(decode_admitted_profile(&changed,changed_head,true,restart_profile)?);
        match validate_transition(before,intent,&changed,changed_head,result,restart_profile) {
            Err(error) if error=="completion old operations prefix mismatch"=>{},
            _=>return Err("old-score control not refused by exact historical prefix".into()),
        }
    }
    let mut controls=json!({"original_candidate":true,"wrong_result_hash_rejected":true,"wrong_request_build_rejected":true,
        "candidate_as_before_rejected":true,"old_score_internal_valid":true,"old_score_prefix_rejected":true});
    if let RestartProfile::UsedHead(expected)=restart_profile {
        // Coherent alternate P passes candidate admission; transition rejects it.
        let mut prepared=decode_admitted_profile(candidate,head,true,restart_profile)?;
        let decoder=prepared.org.field_decoder.as_mut().ok_or("head-change control lacks decoder")?;
        let old=decoder.p[(0,0)];
        decoder.p[(0,0)]=if old==0.0 {1.0}else{0.0};
        let mut envelope:Envelope=ciborium::from_reader(candidate).map_err(fail)?;
        envelope.used_head=Some(HeadSidecar::capture(&prepared.org,expected,envelope.owner_sha256).map_err(fail)?);
        let changed=cbor(&envelope)?;
        let changed_head=Head{payload_size:changed.len() as u64,payload_sha256:digest(&changed),..head};
        drop(decode_admitted_profile(&changed,changed_head,true,restart_profile)?);
        match validate_transition(before,intent,&changed,changed_head,result,restart_profile) {
            Err(error) if error=="completion used head changed"=>{},
            _=>return Err("consistent changed head not rejected by transition invariant".into()),
        }
        controls["consistent_head_change_internal_valid"]=json!(true);
        controls["consistent_head_change_transition_rejected"]=json!(true);
    }
    Ok(controls)
}
fn head_value(head:Head)->Value {json!({"world":head.world,"revision":head.revision,"last_operation":head.last_operation,
    "pending_operation":head.pending_operation,"payload_size":head.payload_size,"payload_sha256":head.payload_sha256})}
fn prepare_then<F>(owner:&mut FencedOwner<'_>,token:FencedToken,operation:u64,ambient:&Array1<f32>,
    variant:PerceptInputVariant,recipe:invocation::EvaluationRecipe,after_ready:F,qualify:bool)
    ->Result<ReadyCompletion,String>
where F:FnOnce(&FencedOwner<'_>,&Value)->Result<(),String> {
    owner.operation_preflight(token,operation)?;
    let before=owner.lease.payload().map_err(fail)?;
    let intent=invocation::complete_step(owner,token,operation,ambient,variant,recipe,|_,_|Ok(()))?;
    let bytes=settlement::completed_bytes(owner)?;
    let head=Head{revision:intent.before.revision.checked_add(1).ok_or("completion revision overflow")?,last_operation:intent.transaction,
        pending_operation:None,payload_size:bytes.len() as u64,payload_sha256:digest(&bytes),..intent.before};
    let prepared=decode_admitted_profile(&bytes,head,true,&owner.restart_profile)?;
    let result=settlement::result_data(&prepared,head,operation)?;drop(prepared);
    validate_transition(&before,&intent,&bytes,head,result.result_sha256,&owner.restart_profile)?;
    #[cfg(feature="native-completion-qualification-v1")]
    let controls=if qualify {semantic_controls(&before,&intent,&bytes,head,result.result_sha256,&owner.restart_profile)?}else{Value::Null};
    #[cfg(not(feature="native-completion-qualification-v1"))]
    let controls={let _=qualify;Value::Null};
    let ready=owner.lease.prepare_completion(&intent,&bytes,result.result_sha256).map_err(fail)?;
    if ready.before!=intent.before || ready.candidate!=head || ready.transaction!=intent.transaction
        || ready.native_operation!=operation || ready.origin_epoch!=intent.origin_epoch
        || ready.request_sha256!=digest(&intent.request) || ready.result_sha256!=result.result_sha256 {
        return Err("durable native completion marker binding mismatch".into());
    }
    let observation=json!({"ready":true,"operation":operation,"transaction":intent.transaction,
        "before_head":head_value(ready.before),"candidate_head":head_value(ready.candidate),
        "payload_sha256":head.payload_sha256,"result_sha256":ready.result_sha256,
        "request_sha256":ready.request_sha256,"semantic_controls":controls});
    after_ready(owner,&observation)?;
    Ok(ReadyCompletion {operation:ready.native_operation,transaction:ready.transaction,
        candidate_revision:ready.candidate.revision,payload_sha256:ready.candidate.payload_sha256,
        result_sha256:ready.result_sha256,request_sha256:ready.request_sha256})
}
fn published(ready:Completion)->settlement::Published {
    settlement::Published{operation:ready.native_operation,revision:ready.candidate.revision,transaction:ready.transaction,
        payload_sha256:ready.candidate.payload_sha256,result_sha256:ready.result_sha256}
}
pub fn prepare_step(owner:&mut FencedOwner<'_>,token:FencedToken,operation:u64,ambient:&Array1<f32>,
    variant:PerceptInputVariant,recipe:invocation::EvaluationRecipe)->Result<ReadyCompletion,String> {
    prepare_then(owner,token,operation,ambient,variant,recipe,|_,_|Ok(()),false)
}
#[cfg(feature="native-completion-qualification-v1")]
pub fn qualify_prepare_step<F>(owner:&mut FencedOwner<'_>,token:FencedToken,operation:u64,ambient:&Array1<f32>,
    variant:PerceptInputVariant,recipe:invocation::EvaluationRecipe,after_ready:F)->Result<ReadyCompletion,String>
where F:FnOnce(&FencedOwner<'_>,&Value)->Result<(),String> {
    prepare_then(owner,token,operation,ambient,variant,recipe,after_ready,true)
}
pub fn reconcile(path:&Path,world:[u8;32],transaction:u64)->Result<Option<settlement::Published>,String> {
    reconcile_profile(path,world,transaction,&RestartProfile::Ordinary)
}
pub fn reconcile_used_head(path:&Path,world:[u8;32],transaction:u64,expected:&ExpectedBinding)
    ->Result<Option<settlement::Published>,String> {
    reconcile_profile(path,world,transaction,&RestartProfile::UsedHead(expected.clone()))
}
fn reconcile_profile(path:&Path,world:[u8;32],transaction:u64,restart_profile:&RestartProfile)
    ->Result<Option<settlement::Published>,String> {
    profile()?;let mut semantic_error=None;
    let outcome=native_restart_authority_v1::reconcile_completion(path,world,transaction,|input:CompletionValidation<'_>|{
        validate_transition(input.before_payload,input.invocation,input.candidate_payload,
            input.completion.candidate,input.completion.result_sha256,restart_profile).map(|_|()).map_err(|error|{
                semantic_error=Some(error);native_restart_authority_v1::Error::Corrupt("native completion continuity validator")
            })
    });
    match outcome {Ok(Reconciliation::Unknown{..})=>Ok(None),Ok(Reconciliation::Committed(receipt))=>Ok(Some(published(receipt))),
        Err(error)=>Err(semantic_error.unwrap_or_else(||fail(error)))}
}
