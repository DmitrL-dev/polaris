//! Completed native result publication, local settlement, and data-only lookup.
//! A completed payload keeps its pending stage until an independently bound
//! settlement is checked. No mechanics, RNG, or feedback is replayed here.
use super::*;
use native_restart_authority_v1::Settlement;

#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct Published {
    pub operation:u64,pub revision:u64,pub transaction:u64,
    pub payload_sha256:[u8;32],pub result_sha256:[u8;32],
}

/// Serialized historical StepData, not an endpoint, percept, or active owner.
/// Its bytes and provenance stay the same across later leases/operations.
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct SavedResult {
    pub world:[u8;32],pub operation:u64,pub revision:u64,pub transaction:u64,
    pub source_epoch:u64,pub payload_sha256:[u8;32],pub result_sha256:[u8;32],
    #[serde(with="wire::bytes")] pub result_cbor:Vec<u8>,
}

pub(super) fn result_data(p:&Prepared,head:Head,operation:u64)->Result<SavedResult,String> {
    if !p.completed {return Err("result lookup requires original completed schema".into());}
    let last=p.records.operations.len().checked_sub(1).ok_or("completed result absent")?;
    let op=&p.records.operations[last];
    if p.records.pending!=Some(last) || op.id!=operation
        || op.stage!=records::OperationStageData::CompletedUndelivered || op.failure.is_some() {
        return Err("completed result operation/phase mismatch".into());
    }
    let bytes=cbor(op.report.as_ref().ok_or("completed result has no report")?)?;
    Ok(SavedResult {world:p.records.world,operation,revision:head.revision,
        transaction:head.last_operation,source_epoch:p.epoch,payload_sha256:head.payload_sha256,
        result_sha256:digest(&bytes),result_cbor:bytes})
}

fn binding_matches(binding:&Settlement,result:&SavedResult,head:Head)->Result<(),String> {
    if binding.head!=head || binding.operation!=result.operation
        || binding.result_sha256!=result.result_sha256 {
        return Err("local settlement does not bind this completed native result".into());
    }Ok(())
}

pub(super) fn completed_bytes(owner:&FencedOwner<'_>)->Result<Vec<u8>,String> {
    let history=owner.inner.restart_completed_history_data().map_err(fail)?;
    let records=records::Records::capture(&owner.inner)?;
    validation::validate_completed_records(&records,&history,owner.inner.session.owner)?;
    encode_admitted_profile(&owner.inner,owner.epoch,history,records,true,&owner.restart_profile)
}

/// One real ordinary native step. After successful publication this owning
/// callback remains action-poisoned; it can export observations, then close.
/// The completed native pending is never temporarily cleared for serialization.
pub fn publish_step<F>(owner:&mut FencedOwner<'_>,token:FencedToken,operation:u64,
    ambient:&Array1<f32>,variant:PerceptInputVariant,evaluate:F)->Result<Published,String>
where F:Fn(&Array1<f32>)->EvalResult {
    owner.operation_preflight(token,operation)?;
    let transaction=owner.begin()?;
    match owner.inner.step(token.token,operation,ambient,variant,evaluate,
        NativeDispatchCut::AfterCompletedEffectAndFeedback) {
        Err(NativeRepairError::Interrupted)=>{},
        Err(error)=>return Err(fail(error)),
        Ok(())=>return Err("completed-step boundary did not retain pending".into()),
    }
    publish_pending(owner,operation,transaction)
}

// Both admitted action routes use the same complete-state validation and
// publication. This helper neither enters native nor clears delivery pending.
pub(super) fn publish_pending(owner:&mut FencedOwner<'_>,operation:u64,transaction:u64)
    ->Result<Published,String> {
    let bytes=completed_bytes(owner)?;
    // Validate data before committing; actual live native stage stays pending.
    // The store Head supplied to decode describes the upcoming clean publication.
    let before=owner.lease.head();
    let head=Head {revision:before.revision.checked_add(1).ok_or("revision overflow")?,
        last_operation:transaction,pending_operation:None,payload_size:bytes.len() as u64,
        payload_sha256:digest(&bytes),..before};
    let prepared=decode_admitted_profile(&bytes,head,true,&owner.restart_profile)?;
    let result=result_data(&prepared,head,operation)?;
    owner.lease.publish(transaction,&bytes).map_err(fail)?;
    if owner.lease.head()!=head {return Err("published native result/head mismatch".into());}
    // Do not clear owner.poisoned or native pending: settlement is still absent.
    Ok(Published {operation,revision:head.revision,transaction,
        payload_sha256:head.payload_sha256,result_sha256:result.result_sha256})
}

fn settle_current_then<F>(path:&Path,world:[u8;32],operation:u64,restart_profile:&RestartProfile,before_return:F)
    ->Result<SavedResult,String> where F:FnOnce()->Result<(),String> {
    profile()?;
    let mut lease=Lease::open_existing(path,world).map_err(fail)?;
    let head=lease.head();let bytes=lease.payload().map_err(fail)?;
    let prepared=decode_admitted_profile(&bytes,head,true,restart_profile)?;
    let result=result_data(&prepared,head,operation)?;
    let receipt=lease.settle_completed(head,operation,result.result_sha256).map_err(fail)?;
    binding_matches(&receipt,&result,head)?;
    // A local-settlement record is durable before returning. It is not a
    // consumer acknowledgment. A failure here leaves the same result queryable.
    before_return()?;
    Ok(result)
}

/// Delivery-only local settlement. Decode constructs no active resource owner,
/// ResumePermit or endpoint. Repeat result retrieval is a separate interface.
pub fn settle_current(path:&Path,world:[u8;32],operation:u64)->Result<SavedResult,String> {
    settle_current_then(path,world,operation,&RestartProfile::Ordinary,||Ok(()))
}

#[cfg(feature="native-settlement-qualification-v1")]
pub fn qualify_settle_before_return<F>(path:&Path,world:[u8;32],operation:u64,cut:F)
    ->Result<SavedResult,String> where F:FnOnce()->Result<(),String> {
    settle_current_then(path,world,operation,&RestartProfile::Ordinary,cut)
}

fn lookup_lease(lease:&mut Lease,operation:u64,restart_profile:&RestartProfile)->Result<SavedResult,String> {
    let receipt=lease.settlement(operation).map_err(fail)?.ok_or("no durable settlement for result")?;
    let bytes=lease.completed_payload(receipt.head).map_err(fail)?;
    let prepared=decode_admitted_profile(&bytes,receipt.head,true,restart_profile)?;
    let result=result_data(&prepared,receipt.head,operation)?;
    binding_matches(&receipt,&result,receipt.head)?;
    Ok(result)
}

pub fn lookup(path:&Path,world:[u8;32],operation:u64)->Result<SavedResult,String> {
    profile()?;
    let mut lease=Lease::open_existing(path,world).map_err(fail)?;
    lookup_lease(&mut lease,operation,&RestartProfile::Ordinary)
}

/// Read an earlier result under the already-held owner lease. It does not
/// consult/rewrite the current native stage, result, or action authority.
pub fn lookup_owned(owner:&mut FencedOwner<'_>,operation:u64)->Result<SavedResult,String> {
    lookup_lease(&mut owner.lease,operation,&owner.restart_profile)
}

/// Explicit active continuation, distinct from settlement and result lookup.
/// The original completed DTO is kept pending through decode and full admission.
/// Only the exact bound settlement allows the two delivery metadata changes.
pub fn with_existing_action<R,F>(path:&Path,world:[u8;32],f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    with_existing_action_profile(path,world,RestartProfile::Ordinary,f)
}
pub fn with_existing_action_used_head<R,F>(path:&Path,world:[u8;32],expected:ExpectedBinding,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    with_existing_action_profile(path,world,RestartProfile::UsedHead(expected),f)
}
fn with_existing_action_profile<R,F>(path:&Path,world:[u8;32],restart_profile:RestartProfile,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    profile()?;
    let mut lease=Lease::open_existing(path,world).map_err(fail)?;
    let head=lease.head();let bytes=lease.payload().map_err(fail)?;
    let mut prepared=decode_admitted_profile(&bytes,head,true,&restart_profile)?;
    if prepared.completed {
        let last=prepared.records.pending.ok_or("completed native index missing")?;
        let operation=prepared.records.operations[last].id;
        let result=result_data(&prepared,head,operation)?;
        let receipt=lease.settlement(operation).map_err(fail)?
            .ok_or("native action resume refused before local settlement")?;
        binding_matches(&receipt,&result,head)?;
        // This is the explicit, validated settlement projection, not a decoder
        // default. No observation, report, factor, or native row changes here.
        prepared.records.operations[last].stage=records::OperationStageData::Delivered;
        prepared.records.pending=None;
        prepared.completed=false;
        validation::validate_records(&prepared.records,&prepared.history,&prepared.org)?;
    }
    with_prepared(lease,prepared,f)
}

#[cfg(feature="native-settlement-qualification-v1")]
pub fn completed_boundary(owner:&FencedOwner<'_>)->Result<Value,String> {
    let h=owner.inner.restart_completed_history_data().map_err(fail)?;
    let r=records::Records::capture(&owner.inner)?;
    validation::validate_completed_records(&r,&h,owner.inner.session.owner)?;
    super::qualification::observe_profile(&owner.inner,&h,&r,&owner.restart_profile)
}

pub fn settle_current_used_head(path:&Path,world:[u8;32],operation:u64,expected:&ExpectedBinding)->Result<SavedResult,String> {
    settle_current_then(path,world,operation,&RestartProfile::UsedHead(expected.clone()),||Ok(()))
}
pub fn lookup_used_head(path:&Path,world:[u8;32],operation:u64,expected:&ExpectedBinding)->Result<SavedResult,String> {
    profile()?;let mut lease=Lease::open_existing(path,world).map_err(fail)?;
    lookup_lease(&mut lease,operation,&RestartProfile::UsedHead(expected.clone()))
}
#[cfg(feature="native-settlement-qualification-v1")]
pub fn qualify_settle_before_return_used_head<F>(path:&Path,world:[u8;32],operation:u64,
    expected:&ExpectedBinding,cut:F)->Result<SavedResult,String> where F:FnOnce()->Result<(),String> {
    settle_current_then(path,world,operation,&RestartProfile::UsedHead(expected.clone()),cut)
}
