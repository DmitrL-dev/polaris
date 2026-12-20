//! A pinned, same-owner transition of the existing NRLFP1B parent. No import API.
use super::*;
pub(super) const OLD_SCHEMA:&str="nrlfp1b-owned-lfp-life-v1";
pub(super) const SCHEMA:&str="nrparent1-metered-continuation-v1";
pub(super) const OPERATION:u64=u64::MAX-4;
const AT:usize=240;
const PAYLOAD:&str="4b665d20040326ec7e8d1f6eed8c2a6f14c9d09df59cc6a30aad05b358c7be09";
const BODY:&str="371d2888c735a467c64d61bea4df2835443714ea678e87ad00f2161ecef3c8bf";
const HISTORY:&str="649008415cbfd5e4cfee47831be9d2aacd67734ddf918ee0e54a33d396b6f592";

#[derive(Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Boundary {
    after_cycle:usize,
    previous_payload:[u8;32],
    previous_body:[u8;32],
    previous_history:[u8;32],
    work_before_boundary:String,
}
impl Boundary {
    fn fixed()->Result<Self,String>{Ok(Self{after_cycle:AT,previous_payload:unhex(PAYLOAD)?,
        previous_body:unhex(BODY)?,previous_history:unhex(HISTORY)?,work_before_boundary:"unmeasured".into()})}
    pub(super) fn validate(&self,ctx:&Ctx,cycle:usize)->Result<(),String>{
        require(ctx.is_parent()&&cycle>=AT&&*self==Self::fixed()?,"parent legacy boundary")
    }
    pub(super) fn includes(&self,cycle:usize)->bool{cycle<=self.after_cycle}
    pub(super) fn event(&self,ctx:&Ctx,cycle:usize,bytes:&[u8],v:&Value)->Result<(),String>{
        self.validate(ctx,cycle.max(AT))?;
        require(v["identity"]==hex(&ctx.identity()),"parent event identity")?;
        for key in ["compute_work","compute_cost","compute_denied","perception","niche_after","action_budget","tariff_ticks"]{
            require(v.get(key).is_none(),"metered field in unmeasured parent prefix")?;
        }
        if cycle==AT {
            require(digest(bytes)==self.previous_history&&v["body_sha256"]==hex(&self.previous_body),"parent prefix pin")?;
        }
        Ok(())
    }
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyImage {
    schema:String,identity:[u8;32],generation:u64,cycle:usize,
    body_sha256:[u8;32],body_bytes:usize,history_sha256:[u8;32],
    endpoint:port::Endpoint,request_cost:f32,received:f32,repair_cost:f32,
}
fn request()->Vec<u8>{b"NPBRIDGE1 same owner; after240; unmeasured prefix; prospective tariff1/2048; funded0".to_vec()}
fn candidate(ctx:&Ctx,raw:&[u8])->Result<Image,String>{
    require(ctx.is_parent()&&digest(raw)==unhex(PAYLOAD)?,"parent payload pin/context")?;
    wire::bounded_cbor(raw)?;
    let old:LegacyImage=ciborium::from_reader(raw).map_err(|e|e.to_string())?;
    require(crate::bounded_cbor::encode_raw(&old,MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())?==raw,"legacy exact roundtrip")?;
    require(old.schema==OLD_SCHEMA&&old.identity==ctx.identity()&&old.cycle==AT&&old.generation==13
        &&old.body_sha256==unhex(BODY)?&&old.history_sha256==unhex(HISTORY)?
        &&old.request_cost==70.0&&old.repair_cost==34.0&&old.received==304.0,"legacy state pin")?;
    old.endpoint.validate(ctx.identity(),old.generation).map_err(|e|format!("legacy endpoint {e:?}"))?;
    // Endpoint::validate rejects pending; do not bypass its private state.
    require(!old.endpoint.damaged,"parent port readiness")?;
    let old_token=old.endpoint.token().map_err(|e|format!("legacy token {e:?}"))?;
    let mut next=Image{schema:SCHEMA.into(),identity:old.identity,generation:old.generation+1,cycle:old.cycle,
        body_sha256:old.body_sha256,body_bytes:old.body_bytes,history_sha256:old.history_sha256,
        endpoint:old.endpoint,request_cost:old.request_cost,received:old.received,repair_cost:old.repair_cost,
        base_cost:240.0,compute_cost:0.0,work:Work::default(),denials:0,tariff_ticks:1,
        perception:None,niche:None,tariff_change:None,budget_policy:None,legacy_prefix:Some(Boundary::fixed()?)};
    next.endpoint.enter_epoch(next.generation).map_err(|e|format!("bridge epoch {e:?}"))?;
    require(next.endpoint.check(old_token)==Err(port::Error::Revoked),"bridge retained old token")?;
    let next=Image::decode(ctx,&next.encode()?)?;
    let state=State::decode(ctx,&next)?;
    require(!state.dead&&state.owner.metabolism.atp==20.0&&state.owner.stakes_cycle_guard.is_owned_ready(),"parent live readiness")?;
    Ok(next)
}
pub(super) fn validate_candidate(ctx:&Ctx,v:&CompletionValidation<'_>)->Result<(),String>{
    require(v.invocation.native_operation==OPERATION&&v.invocation.transaction==254
        &&v.invocation.origin_epoch==14&&v.invocation.request==request(),"bridge intent")?;
    let next=candidate(ctx,v.before_payload)?;
    require(next.encode()?==v.candidate_payload&&digest(v.candidate_payload)==v.completion.result_sha256,"bridge candidate/result")
}
fn clean_lease(ctx:&Ctx)->Result<(Lease,Vec<u8>),String>{
    require(ctx.is_parent(),"bridge parent context")?;
    let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("bridge open: {e}"))?;
    require(lease.head().revision==253&&lease.head().last_operation==253,"bridge requires original revision253")?;
    let raw=lease.payload().map_err(|e|e.to_string())?;Ok((lease,raw))
}
pub(super) fn preview(ctx:&Ctx)->Result<Value,String>{
    let(mut lease,raw)=clean_lease(ctx)?;
    let next=candidate(ctx,&raw)?;let encoded=next.encode()?;
    let mut bad=encoded.clone();bad.push(0);
    require(Image::decode(ctx,&bad).is_err(),"trailing image accepted")?;
    let mut changed=Image::decode(ctx,&encoded)?;
    changed.legacy_prefix.as_mut().ok_or("marker")?.previous_history[0]^=1;
    require(Image::decode(ctx,&changed.encode()?).is_err(),"changed marker accepted")?;
    changed.legacy_prefix=None;
    require(Image::decode(ctx,&changed.encode()?).is_err(),"missing marker accepted")?;
    require(Image::decode(&Ctx::new("life")?,&encoded).is_err(),"parent accepted as child")?;
    let mut wrong=raw.clone();wrong.push(0);
    require(candidate(ctx,&wrong).is_err(),"wrong legacy payload accepted")?;
    require(lease.payload().map_err(|e|e.to_string())?==raw&&lease.head().revision==253,"preview changed owner")?;
    let state=State::decode(ctx,&next)?;
    let resident=Resident{lease:Some(lease),image:next,state:Some(state),poisoned:false};
    Ok(json!({"status":"NPBRIDGE_PREVIEW_PASS","candidate_image_hex":hex(&encoded),
        "candidate":resident.summary(ctx)?,"published_revision":253,"candidate_epoch":14,
        "refusals":["trailing image","changed marker","missing marker","child context","wrong legacy payload"],
        "native_calls":0,"new_births":0,"commits":0,"funded_atp":0}))
}
pub(super) fn begin(ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
    require(expected==AT,"bridge expected cycle240")?;
    let(mut lease,raw)=clean_lease(ctx)?;
    let next=candidate(ctx,&raw)?;
    let intent=lease.begin_invocation(253,254,OPERATION,next.generation,&request()).map_err(|e|format!("bridge begin: {e}"))?;
    crash_at(crash,AT,"upgrade_after_begin");
    finish(ctx,lease,intent,next,crash,"bridge")
}
pub(super) fn resume(ctx:&Ctx,lease:Lease,intent:Invocation,raw:&[u8],crash:&Crash)->Result<Value,String>{
    require(intent.native_operation==OPERATION&&intent.transaction==254&&intent.origin_epoch==14
        &&intent.request==request()&&lease.head().revision==253,"bridge resume intent")?;
    let next=candidate(ctx,raw)?;finish(ctx,lease,intent,next,crash,"bridge_redo")
}
fn finish(ctx:&Ctx,lease:Lease,intent:Invocation,next:Image,crash:&Crash,kind:&str)->Result<Value,String>{
    let payload=next.encode()?;let result=digest(&payload);
    let state=State::decode(ctx,&next)?;
    // The payload remains old until prepare/reconcile. This in-memory candidate has no separate authority.
    let mut resident=Resident{lease:Some(lease),image:Image::decode(ctx,&payload)?,state:Some(state),poisoned:false};
    resident.commit_image(ctx,&intent,next,payload,result,crash,AT,"upgrade_after_prepare")?;
    let record=json!({"kind":kind,"family":"parent_bridge","transaction":254,"after":resident.summary(ctx)?,
        "native_calls":0,"new_births":0,"funded_atp":0,"body_unchanged":true,"old_token_revoked":true});
    json_new(&ctx.root.join("parent_bridge_00000240.json"),&record)?;Ok(record)
}
