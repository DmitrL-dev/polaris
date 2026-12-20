//! NRLIN1: a child of the NRLFP1B resident. At birth it reads its parent's last published body (read-only: the
//! whole event chain from the parent's genesis is checked, the body is rebuilt to the address the last event names;
//! the parent's lease, store and authority are never opened), takes the parent's law weights and is born with
//! 0.2 * parent + 0.8 * innate prior (RLINE3B's safe share; RLINE2: full inheritance from this parent is a trap).
//! A fresh organism, fresh world seeds, the parent's world law (0.65, dries to 0.10 at the child's cycle 120).
//! Everything else is NRLFP1B.
//! NRLFP1B: NRLFP1 born again in a new namespace, its world index chosen by the preregistered rule (the first
//! k whose stand reference life reaches cycle 150; k = 0). Nothing else changes.
//! NRLFP1: the NRLEARN2 resident whose controller forgets only the value (RDRIFT4 LFP, eps 0.003; RCOMP2's
//! budget-ready form) and whose world dries up: from cycle 120 the rich regime pays 0.10 instead of 0.65 (a law of
//! this resident's world keyed on the cycle; the world image in the body is unchanged). Everything else is NRLEARN2.
//! NRLEARN2: NRLEARN1 with the body hashed fewer times (store_hashed; load by the whole address).
//! NRLEARN1: the NRSENSE4B resident whose controller is the NLEARN1 value learner (decide first, repair
//! only to Request), everything else unchanged. NRSENSE4B: (NRSENSE3C; epoch entry also runs inside the completion protocol and can be
//! recovered; recovery itself can be interrupted and recovered again): private, canonical, persistent native owner with a regime sense, the innate
//! reader and paid self-repair, which survives a crash between its action and publication.
//! Derived from NRSENSE2 (same mechanics, controller, body codec, chunk store, endpoint and
//! order of actions). Each cycle now runs inside the authority's invocation protocol:
//! begin_invocation -> step -> body chunks -> event (atomic, names the body) -> next image
//! -> prepare_completion -> reconcile_completion. The event is the resident's commit point.
//! Recovery after a crash, in a new process:
//!   prepared completion   -> reconcile with this resident's validator;
//!   event present         -> roll forward: the stored body must rebuild to the address the
//!                            event names, the event must chain, the image is rebuilt from it;
//!   no event              -> redo the step from the last published body in the same
//!                            transaction; nothing durable recorded its effects.
//! The body carries wall-time measurements, so a redo yields the same mechanics with
//! different body bytes; this is why the event, not the body, is the commit point.
//! Two fixed roots only: a pilot and the declared life. No owner/token/data import API.
use super::*;
use native_restart_authority_v1::{reconcile_completion, resume_unprepared, CompletionValidation, Error as LeaseError,
    Invocation, Lease, Reconciliation, MAX_PAYLOAD_BYTES};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::fs::{self,File,OpenOptions};
use std::io::{Read,Write};
use std::path::{Path,PathBuf};
#[path="resident_endpoint.rs"] mod port;
#[path="restart_wire.rs"] mod wire;
#[path="stakes_chunk_store.rs"] mod chunks;
const PILOT_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrlin1_001/pilot_work";
const LIFE_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrlin1_001/native_work";
const SCHEMA:&str="nrlin1-owned-lfp-child-v1";
const WORLD_INDEX:u32=0;
const GENESIS:&[u8]=b"NRLIN1 birth: ATP60 reserve100";
const PARENT_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrlfp1b_001/native_work";
const PARENT_GENESIS:&[u8]=b"NRLFP1 birth: ATP60 reserve100";
const ALPHA:f64=0.2;
const CUE_Q:f64=0.8;
const EPS:f64=0.003;
const T_CHANGE:usize=120;
const P_RICH_AFTER:f64=0.10;
const P_POOR_AFTER:f64=0.0;
const CRASH_POINTS:[&str;6]=["after_begin","after_body","after_event","after_prepare","enter_after_begin","enter_after_prepare"];
fn require(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(s.into())}}
fn digest(b:&[u8])->[u8;32]{Sha256::digest(b).into()}
fn hex(b:&[u8])->String{b.iter().map(|v|format!("{v:02x}")).collect()}
fn unhex(s:&str)->Result<[u8;32],String>{
    require(s.len()==64,"hex length")?;let mut out=[0u8;32];
    for (i,o) in out.iter_mut().enumerate(){*o=u8::from_str_radix(&s[2*i..2*i+2],16).map_err(|e|e.to_string())?;}
    Ok(out)
}
fn read(p:&Path,cap:usize)->Result<Vec<u8>,String>{
    let f=File::open(p).map_err(|e|e.to_string())?;
    require(f.metadata().map_err(|e|e.to_string())?.len()<=cap as u64,"file cap")?;
    let mut b=Vec::new();f.take(cap as u64+1).read_to_end(&mut b).map_err(|e|e.to_string())?;
    require(b.len()<=cap,"file growth")?;Ok(b)
}
fn write_new(p:&Path,b:&[u8])->Result<(),String>{
    let mut f=OpenOptions::new().create_new(true).write(true).open(p).map_err(|e|e.to_string())?;
    f.write_all(b).and_then(|_|f.sync_all()).map_err(|e|e.to_string())?;
    File::open(p.parent().ok_or("parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
/// Written to tmp/ and renamed into place: the final name never holds a partial event.
fn write_atomic(ctx:&Ctx,p:&Path,b:&[u8])->Result<(),String>{
    let name=p.file_name().ok_or("name")?.to_string_lossy().into_owned();
    let tmp=ctx.root.join("tmp").join(format!("{name}.{}.tmp",std::process::id()));
    write_new(&tmp,b)?;
    require(!p.exists(),"atomic target already exists")?;
    fs::rename(&tmp,p).map_err(|e|e.to_string())?;
    File::open(p.parent().ok_or("parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
fn json_new(p:&Path,v:&Value)->Result<(),String>{write_new(p,&serde_json::to_vec_pretty(v).map_err(|e|e.to_string())?)}
type Crash=Option<(usize,String)>;
/// Test-only hard stop at a declared point: no destructors, no flush, like a killed process.
fn crash_at(crash:&Crash,cycle:usize,point:&str){
    if let Some((c,p))=crash { if *c==cycle&&p==point {
        eprintln!("NRLFP1_INJECTED_CRASH cycle={cycle} point={point}");std::process::abort();
    }}
}

/// One of the two fixed roots, with its declared seeds: first 8 bytes of
/// SHA256("NRLIN1|<kind>-<stream>|<WORLD_INDEX>") as little-endian u64.
struct Ctx{kind:&'static str,root:PathBuf}
impl Ctx {
    fn new(kind:&str)->Result<Self,String>{
        match kind {
            "pilot"=>Ok(Self{kind:"pilot",root:PathBuf::from(PILOT_ROOT)}),
            "life"=>Ok(Self{kind:"life",root:PathBuf::from(LIFE_ROOT)}),
            _=>Err("kind must be pilot or life".into()),
        }
    }
    fn seed(&self,stream:&str)->u64{
        let d=digest(format!("NRLIN1|{}-{}|{}",self.kind,stream,WORLD_INDEX).as_bytes());
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
    fn identity(&self)->[u8;32]{digest(format!("{SCHEMA}|{}|one-funded-birth",self.root.display()).as_bytes())}
    fn store(&self)->PathBuf{self.root.join("store")}
    fn event_path(&self,cycle:usize)->PathBuf{self.root.join(format!("events/{cycle:08}.json"))}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    schema:String,identity:[u8;32],generation:u64,cycle:usize,
    body_sha256:[u8;32],body_bytes:usize,history_sha256:[u8;32],
    endpoint:port::Endpoint,request_cost:f32,received:f32,repair_cost:f32,
}
impl Image {
    fn encode(&self)->Result<Vec<u8>,String>{
        crate::bounded_cbor::encode_raw(self,MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())
    }
    fn decode(ctx:&Ctx,b:&[u8])->Result<Self,String>{
        wire::bounded_cbor(b)?;
        let e:Self=ciborium::from_reader(b).map_err(|e|e.to_string())?;
        require(e.schema==SCHEMA&&e.identity==ctx.identity(),"resident identity/schema")?;
        e.endpoint.validate(ctx.identity(),e.generation).map_err(|e|format!("endpoint data {e:?}"))?;
        require(e.request_cost==e.endpoint.requests as f32 && e.repair_cost==e.endpoint.generation as f32*port::PRICE
            && e.received.is_finite()&&e.received>=0.0,"cumulative ledger")?;
        Ok(e)
    }
    fn verify_history(&self,ctx:&Ctx)->Result<(),String>{
        let mut previous=digest(GENESIS);
        let(mut requests,mut repair,mut received)=(0.0,0.0,0.0);
        for cycle in 1..=self.cycle {
            let b=read(&ctx.event_path(cycle),1024*1024)?;
            let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
            require(v["cycle"]==cycle&&v["previous_sha256"]==hex(&previous),"history chain")?;
            requests+=v["request_cost"].as_f64().ok_or("request cost")? as f32;
            repair+=v["repair_cost"].as_f64().ok_or("repair cost")? as f32;
            received+=v["received"].as_f64().ok_or("received")? as f32;
            previous=digest(&b);
        }
        require(previous==self.history_sha256&&requests==self.request_cost&&repair==self.repair_cost&&received==self.received,"history totals")
    }
}
/// The one rule for the image after a cycle, used by the ordinary step, the roll-forward
/// and the reconcile validator alike: everything comes from the previous image and the event.
fn next_image(ctx:&Ctx,prev:&Image,event:&[u8])->Result<Image,String>{
    let v:Value=serde_json::from_slice(event).map_err(|e|e.to_string())?;
    require(v["cycle"]==prev.cycle+1&&v["previous_sha256"]==hex(&prev.history_sha256)&&v["epoch"]==prev.generation,
        "event binds the previous image")?;
    let endpoint:port::Endpoint=serde_json::from_value(v["endpoint_after"].clone()).map_err(|e|e.to_string())?;
    let image=Image{schema:SCHEMA.into(),identity:ctx.identity(),generation:prev.generation,cycle:prev.cycle+1,
        body_sha256:unhex(v["body_sha256"].as_str().ok_or("event body")?)?,
        body_bytes:v["body_bytes"].as_u64().ok_or("event body bytes")? as usize,history_sha256:digest(event),endpoint,
        request_cost:prev.request_cost+v["request_cost"].as_f64().ok_or("request cost")? as f32,
        received:prev.received+v["received"].as_f64().ok_or("received")? as f32,
        repair_cost:prev.repair_cost+v["repair_cost"].as_f64().ok_or("repair cost")? as f32};
    image.endpoint.validate(ctx.identity(),image.generation).map_err(|e|format!("endpoint boundary: {e:?}"))?;
    Ok(image)
}
/// The one rule for the image after an epoch entry: the same image with the next generation,
/// the endpoint entered into it and the previous process token revoked.
fn entered_image(ctx:&Ctx,prev:&Image)->Result<Image,String>{
    let mut next=Image::decode(ctx,&prev.encode()?)?;
    let old=next.endpoint.token().ok();
    next.generation=next.generation.checked_add(1).ok_or("epoch overflow")?;
    next.endpoint.enter_epoch(next.generation).map_err(|e|format!("epoch: {e:?}"))?;
    if let Some(t)=old {require(next.endpoint.check(t)==Err(port::Error::Revoked),"old process token accepted")?;}
    next.endpoint.validate(ctx.identity(),next.generation).map_err(|e|format!("endpoint epoch: {e:?}"))?;
    Ok(next)
}
/// Reconcile validator. An epoch entry (native operation 0) must be exactly entered_image(before).
/// A cycle: the candidate image is exactly next_image(before, event) and its body
/// rebuilds from the store to the address the event names.
fn validate_candidate(ctx:&Ctx,v:&CompletionValidation<'_>)->Result<(),String>{
    let before=Image::decode(ctx,v.before_payload)?;
    let candidate=Image::decode(ctx,v.candidate_payload)?;
    if v.invocation.native_operation==0 {
        require(entered_image(ctx,&before)?.encode()?==v.candidate_payload,"candidate equals the entered image")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,
            "entry result and epoch")?;
        return Ok(());
    }
    let event=read(&ctx.event_path(before.cycle+1),1024*1024)?;
    require(digest(&event)==v.completion.result_sha256,"completion result names the event")?;
    let expected=next_image(ctx,&before,&event)?;
    require(expected.encode()?==v.candidate_payload,"candidate image equals the image from the event")?;
    require(v.invocation.native_operation==candidate.cycle as u64&&v.invocation.origin_epoch==candidate.generation,
        "invocation binds the cycle and epoch")?;
    chunks::load(&ctx.root,candidate.body_sha256,candidate.body_bytes)?;
    Ok(())
}
fn reconcile(ctx:&Ctx,transaction:u64)->Result<Reconciliation,String>{
    reconcile_completion(&ctx.store(),ctx.identity(),transaction,|v|validate_candidate(ctx,&v)
        .map_err(|_|LeaseError::Corrupt("resident candidate validation")))
        .map_err(|e|format!("reconcile: {e}"))
}

fn learning(c:&mut Controller)->Result<&mut resident_lfp_learner::LfpController,String>{
    match c { Controller::LearningLfp(s)=>Ok(s), _=>Err("forgetting learner missing".into()) }
}
/// Compact view: counters, ledger, posterior summary and one digest of all beliefs and weights.
fn sense_view(c:&Controller)->Result<Value,String>{
    match c {
        Controller::LearningLfp(s)=>{
            let mut h=Sha256::new();
            for v in s.b.iter().chain(s.w.iter()) {h.update(v.to_bits().to_le_bytes());}
            let(p,q,hz)=s.posterior();
            Ok(json!({"eps":s.eps,"updates":s.updates,"cue_draws":s.cue_draws,"cue_q":s.cue_q,"cur":s.cur,"cued":s.cued,"obs":s.obs,
                "reserve":s.reserve,"took":s.took,"posterior":{"p":p,"q":q,"h_mode":hz},"state_sha256":hex(&h.finalize())}))
        },
        _=>Err("value learner missing".into()),
    }
}
fn learn_decision(c:&Controller,cycle:usize)->Value{
    match c { Controller::LearningLfp(s)=>json!(s.last_decision.as_ref().filter(|d|d.cycle==cycle)), _=>Value::Null }
}

struct State{owner:Organism,world:World,controller:Controller,cycle:usize,dead:bool}
impl State {
    fn from_body(ctx:&Ctx,image:&Image)->Result<Self,String>{
        let b=chunks::load(&ctx.root,image.body_sha256,image.body_bytes)?;
        let(owner,world,controller,cycle,dead)=checkpoint_body::restore_parts(&b)?;
        require(cycle==image.cycle&&owner.metabolism.atp==60.0-cycle as f32-image.request_cost-image.repair_cost+image.received,
            "owner/history energy balance")?;
        let updates=match &controller {Controller::LearningLfp(s)=>s.updates,_=>return Err("forgetting learner missing".into())};
        require(updates==image.endpoint.requests,"request/experience count")?;
        Ok(Self{owner,world,controller,cycle,dead})
    }
    fn decode(ctx:&Ctx,image:&Image)->Result<Self,String>{
        image.verify_history(ctx)?;
        Self::from_body(ctx,image)
    }
    fn encode(&mut self)->Result<Vec<u8>,String>{
        // Inert private codec view; no copied world/controller can escape or act.
        let world=World{config:self.world.config,
            rng:self.world.rng.clone(),rich:self.world.rich,reserve:self.world.reserve,draws:self.world.draws};
        let controller=self.controller.clone();
        let session=StakesLifeSession{owner:&mut self.owner,world,controller,cycle:self.cycle,dead:self.dead,poisoned:false};
        checkpoint_body::encode_session(&session)
    }
}
struct Resident{lease:Option<Lease>,image:Image,state:Option<State>,poisoned:bool}
impl Resident {
    fn load(ctx:&Ctx)->Result<Self,String>{
        let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("open: {e}"))?;
        let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
        let state=State::decode(ctx,&image)?;
        Ok(Self{lease:Some(lease),image,state:Some(state),poisoned:false})
    }
    fn lease(&mut self)->Result<&mut Lease,String>{self.lease.as_mut().ok_or("lease consumed".into())}
    /// Epoch entry inside its own invocation: prepare the entered image, reconcile, reopen.
    fn enter(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale expected cycle")?;
        require(!self.state.as_ref().ok_or("state")?.dead,"dead history cannot be restarted")?;
        let before=self.summary(ctx)?;let old=self.image.endpoint.token().is_ok();
        let next=entered_image(ctx,&self.image)?;
        let payload=next.encode()?;
        let request=format!("NRLIN1 enter epoch {}",next.generation);
        let generation=next.generation;
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,generation,request.as_bytes()).map_err(|e|format!("begin entry: {e}"))?;
        crash_at(crash,expected,"enter_after_begin");
        let result=digest(&payload);
        self.commit_image(ctx,&intent,next,payload,result,crash,expected,"enter_after_prepare")?;
        let entry=json!({"before":before,"after":self.summary(ctx)?,"native_calls":0,"new_births":0,
            "old_process_token_revoked":old,"body_unchanged":true});
        json_new(&ctx.root.join(format!("entry_{:08}.json",self.image.generation)),&entry)?;Ok(entry)
    }
    fn summary(&self,ctx:&Ctx)->Result<Value,String>{
        let s=self.state.as_ref().ok_or("state consumed; fail closed")?;
        Ok(json!({"identity":hex(&ctx.identity()),"kind":ctx.kind,"cycle":s.cycle,"generation":self.image.generation,
            "revision":self.lease.as_ref().map(|l|l.head().revision),"dead":s.dead,"atp":s.owner.metabolism.atp,
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "reserve":s.world.reserve,"world_draws":s.world.draws,"body_sha256":hex(&self.image.body_sha256),
            "body_bytes":self.image.body_bytes,"history_sha256":hex(&self.image.history_sha256),
            "request_cost":self.image.request_cost,"repair_cost":self.image.repair_cost,"received":self.image.received,
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "sense":sense_view(&s.controller)?,"endpoint":self.image.endpoint,"new_births":0}))
    }
    /// One cycle of the life inside a fresh invocation.
    fn step(&mut self,ctx:&Ctx,crash:&Crash)->Result<Value,String>{
        require(!self.poisoned,"poisoned resident")?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead&&s.owner.stakes_cycle_guard.is_owned_ready(),"dead/not ready")?;
        // Validate before marking a new operation or changing any world/native state.
        checkpoint_body::admission(&s.owner)?;
        let cycle=s.cycle+1;
        self.poisoned=true;
        let(generation,request)=(self.image.generation,format!("NRLIN1 cycle {cycle}"));
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,cycle as u64,generation,request.as_bytes())
            .map_err(|e|format!("begin invocation: {e}"))?;
        crash_at(crash,cycle,"after_begin");
        let(event,bytes)=self.advance(ctx,crash,tx)?;
        self.commit(ctx,&intent,&bytes,crash)?;
        self.poisoned=false;Ok(event)
    }
    /// The step itself: world and cue draws, native cycle, repair or decision, body to the store,
    /// then the event (the resident's commit point). Leaves the lease dirty.
    fn advance(&mut self,ctx:&Ctx,crash:&Crash,tx:u64)->Result<(Value,Vec<u8>),String>{
        let mut s=self.state.take().ok_or("state consumed")?;
        s.cycle+=1;
        let rich=s.world.rich;let outcome_draw=s.world.uniform();let switch_draw=s.world.uniform();
        // The sense organ's draw happens every cycle, whatever follows.
        let(cue,cue_draw)=learning(&mut s.controller)?.sense(rich);
        let atp_before=s.owner.metabolism.atp;
        s.owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRLIN1".into()});
        let atp_after_native=s.owner.metabolism.atp;
        require(atp_after_native==(atp_before-1.0).max(0.0),"unexpected native ATP event; retain dirty history")?;
        let before_learning=sense_view(&s.controller)?;
        let reserve_before=s.world.reserve;
        // The world's law at this cycle: from T_CHANGE on the wealth has dried up.
        let(p_rich_now,p_poor_now)=if s.cycle>=T_CHANGE{(P_RICH_AFTER,P_POOR_AFTER)}else{(s.world.config.p_rich,s.world.config.p_poor)};
        let(mut action,mut request_cost,mut repair_cost,mut received)=("Idle",0.0,0.0,0.0_f32);
        let mut repair:Option<port::RepairReceipt>=None;let mut token=None;
        let generation_before=self.image.endpoint.generation;
        if s.owner.is_alive() {
            // RTP1 intent rule: the learner decides first; a worn port is repaired only to Request.
            let act=learning(&mut s.controller)?.act(s.cycle,cue,s.owner.metabolism.atp,self.image.endpoint.damaged);
            if act==resident_learner::LearnAct::Repair {
                require(self.image.endpoint.wants_repair(s.owner.metabolism.atp),"repair intent outside the port rule")?;
                action="Repair";
                let r=self.image.endpoint.repair(s.cycle as u64,&mut s.owner.metabolism.atp,port::Cut::None)
                    .map_err(|e|format!("repair: {e:?}"))?;
                repair_cost=r.paid;repair=Some(r);
            } else if act==resident_learner::LearnAct::Request {
                require(!self.image.endpoint.damaged&&s.owner.metabolism.atp-COST>=MIN_POST_ATTEMPT,"request intent")?;
                action="Request";
                let t=self.image.endpoint.token().map_err(|e|format!("token: {e:?}"))?;
                self.image.endpoint.begin_request(t,s.cycle as u64).map_err(|e|format!("dispatch: {e:?}"))?;
                token=Some(t);s.owner.metabolism.drain(COST);request_cost=COST;
                let p=if rich{p_rich_now}else{p_poor_now};
                if outcome_draw<p&&s.world.reserve>0.0 {
                    received=s.world.reserve.min(PORTION);s.world.reserve-=received;s.owner.metabolism.recharge(received);
                }
                s.controller.observe(s.cycle,received);
                self.image.endpoint.finish_request(s.cycle as u64).map_err(|e|format!("complete: {e:?}"))?;
            }
        }
        let after_learning=sense_view(&s.controller)?;
        if action!="Request" {require(before_learning["updates"]==after_learning["updates"],"only a Request adds experience")?;}
        let reserve_after_effect=s.world.reserve;
        s.world.reserve=(s.world.reserve+s.world.config.regen).min(s.world.config.reserve_max);
        if switch_draw<1.0/s.world.config.mean_dwell{s.world.rich=!rich;}
        s.dead=!s.owner.is_alive();
        require(s.owner.metabolism.atp==60.0-s.cycle as f32-self.image.request_cost-request_cost
            -self.image.repair_cost-repair_cost+self.image.received+received,"energy ledger")?;
        let body=s.encode()?;let body_hash=digest(&body);
        let(stored,_,_)=chunks::store_hashed(&ctx.root,&body,body_hash)?;
        require(stored==body_hash,"stored body address")?;
        crash_at(crash,s.cycle,"after_body");
        let event=json!({"cycle":s.cycle,"identity":hex(&ctx.identity()),"epoch":self.image.generation,
            "operation":tx,"previous_sha256":hex(&self.image.history_sha256),"action":action,
            "atp_before_native":atp_before,"atp_after_native":atp_after_native,"atp_after_effect":s.owner.metabolism.atp,
            "base_cost":atp_before-atp_after_native,"request_cost":request_cost,"repair_cost":repair_cost,"received":received,
            "reserve_before":reserve_before,"reserve_after_effect":reserve_after_effect,"reserve_after_regen":s.world.reserve,
            "rich":rich,"p_rich_now":p_rich_now,"p_poor_now":p_poor_now,"outcome_draw":outcome_draw,"switch_draw":switch_draw,"cue":cue,"cue_draw":cue_draw,"dead":s.dead,
            "endpoint_generation_before":generation_before,"endpoint_after":self.image.endpoint,"token":token,"repair":repair,
            "learning_before":before_learning,"learning_after":after_learning,"decision":learn_decision(&s.controller,s.cycle),
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "body_sha256":hex(&body_hash),"body_bytes":body.len()});
        let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
        write_atomic(ctx,&ctx.event_path(s.cycle),&bytes)?;
        crash_at(crash,s.cycle,"after_event");
        self.state=Some(s);
        Ok((event,bytes))
    }
    /// Prepare the image the event leads to, release the lease, reconcile, reopen.
    fn commit(&mut self,ctx:&Ctx,intent:&Invocation,event:&[u8],crash:&Crash)->Result<(),String>{
        let next=next_image(ctx,&self.image,event)?;
        let payload=next.encode()?;
        let cycle=next.cycle;
        self.commit_image(ctx,intent,next,payload,digest(event),crash,cycle,"after_prepare")
    }
    fn commit_image(&mut self,ctx:&Ctx,intent:&Invocation,next:Image,payload:Vec<u8>,result:[u8;32],crash:&Crash,
        crash_cycle:usize,point:&str)->Result<(),String>{
        let mut lease=self.lease.take().ok_or("lease consumed")?;
        lease.prepare_completion(intent,&payload,result).map_err(|e|format!("prepare: {e}"))?;
        drop(lease);
        crash_at(crash,crash_cycle,point);
        match reconcile(ctx,intent.transaction)? {
            Reconciliation::Committed(_)=>{},
            Reconciliation::Unknown{..}=>return Err("prepared completion not found".into()),
        }
        let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("reopen: {e}"))?;
        require(lease.payload().map_err(|e|e.to_string())?==payload,"published image differs")?;
        self.image=next;self.lease=Some(lease);Ok(())
    }
}
fn profile_summary(owner:&Organism)->Value {
    json!({"force_hap_once":owner.force_hap_once,"forced_d_model_target":owner.forced_d_model_target,
        "force_rtl_test":owner.force_rtl_test,"probabilistic_state_present":owner.probabilistic_state.is_some(),
        "world_surface_present":owner.world_surface.is_some(),"drive_reward_coupling":owner.drive_reward_coupling})
}
/// The parent's last published body, verified: the whole event chain from its genesis, the body rebuilt to the
/// address its last event names. Read-only: the parent's lease, store and authority are never opened.
fn parent_weights()->Result<(Vec<f64>,Value),String>{
    let root=PathBuf::from(PARENT_ROOT);
    let names=listing(&root.join("events"))?;
    require(!names.is_empty(),"parent has no events")?;
    let mut previous=hex(&digest(PARENT_GENESIS));
    let mut last=Value::Null;
    for(i,n) in names.iter().enumerate(){
        let b=read(&root.join("events").join(n),1024*1024)?;
        let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
        require(v["cycle"].as_u64()==Some(i as u64+1)&&v["previous_sha256"].as_str()==Some(previous.as_str()),"parent event chain")?;
        previous=hex(&digest(&b));
        last=v;
    }
    let body_hash=unhex(last["body_sha256"].as_str().ok_or("parent body")?)?;
    let body_bytes=last["body_bytes"].as_u64().ok_or("parent body bytes")? as usize;
    let b=chunks::load(&root,body_hash,body_bytes)?;
    let(_owner,_world,controller,cycle,dead)=checkpoint_body::restore_parts(&b)?;
    require(Some(cycle as u64)==last["cycle"].as_u64(),"parent body cycle")?;
    let s=match &controller {Controller::LearningLfp(s)=>s,_=>return Err("parent forgetting learner missing".into())};
    let(p,q,h)=s.posterior();
    let mut hw=Sha256::new();
    for x in &s.w {hw.update(x.to_bits().to_le_bytes());}
    Ok((s.w.clone(),json!({"parent_root":PARENT_ROOT,"parent_cycle":cycle,"parent_dead":dead,"parent_body_sha256":hex(&body_hash),
        "parent_last_event_sha256":previous,"parent_w_sha256":hex(&hw.finalize()),"parent_posterior":{"p":p,"q":q,"h_mode":h}})))
}
fn init(ctx:&Ctx)->Result<Value,String>{
    require(!ctx.store().exists(),"namespace already exists; no replacement birth")?;
    let(world_seed,explore_seed,cue_seed,native_seed)=(ctx.seed("world"),ctx.seed("explore"),ctx.seed("cue"),ctx.seed("native"));
    let(parent_w,parent)=parent_weights()?;
    let prior=resident_lfp_learner::inherited_prior(&parent_w,ALPHA);
    let born_p=resident_lfp_learner::total(prior.iter().enumerate().map(|(i,w)|w*resident_learner::law(i).0));
    let mut hp=Sha256::new();
    for x in &prior {hp.update(x.to_bits().to_le_bytes());}
    let prior_sha=hex(&hp.finalize());
    json_new(&ctx.root.join("BIRTH_START.json"),&json!({"new_owners":1,"funded_atp":60,
        "initial_world_reserve":100,"world_seed":world_seed,"exploration_seed":explore_seed,"cue_seed":cue_seed,
        "native_seed":native_seed,"cue_q":CUE_Q,"eps":EPS,"t_change":T_CHANGE,"p_rich_after":P_RICH_AFTER,"p_poor_after":P_POOR_AFTER,"seed_replacement":false,"kind":ctx.kind,"version":"NRLIN1","world_index":WORLD_INDEX,"parent":parent,"alpha":ALPHA,"born_p":born_p,"prior_sha256":prior_sha,
        "purpose":"child of the NRLFP1B resident, born with 0.2 of its parent's law weights, in the parent's world law, surviving crashes in its step, its epoch entry and its recovery",
        "fresh_external_directives":false}))?;
    for n in ["chunks","manifests","events","tmp","recoveries"]{fs::create_dir(ctx.root.join(n)).map_err(|e|e.to_string())?;}
    let mut owner=Organism::new(1024,4,60.0,1500.0);
    // A fresh resident has no external architect growth/RTL command pending.
    owner.force_hap_once=false;
    owner.forced_d_model_target=None;
    owner.force_rtl_test=false;
    require(owner.init_field_heart_if_needed()&&owner.init_active_inference_if_needed(),"birth field/AIF")?;
    let config=StakesWorldConfig{seed:world_seed,p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:3.0};
    let session=StakesLifeSession::attach_learning_lfp_with_prior(&mut owner,config,EPS,CUE_Q,cue_seed,native_seed,prior)
        .map_err(|e|format!("birth attach {e:?}"))?;
    let body=checkpoint_body::encode_session(&session)?;
    let(hash,_,_)=chunks::store(&ctx.root,&body)?;
    let image=Image{schema:SCHEMA.into(),identity:ctx.identity(),generation:0,cycle:0,body_sha256:hash,body_bytes:body.len(),
        history_sha256:digest(GENESIS),endpoint:port::Endpoint::new(ctx.identity()),
        request_cost:0.0,received:0.0,repair_cost:0.0};
    let lease=Lease::bootstrap(&ctx.store(),ctx.identity(),&image.encode()?).map_err(|e|e.to_string())?;
    let result=json!({"status":"RESIDENT_BORN","new_births":1,"cycle":0,"atp":60,"revision":lease.head().revision,
        "body_sha256":hex(&hash),"body_bytes":body.len()});
    json_new(&ctx.root.join("BIRTH_DONE.json"),&result)?;Ok(result)
}
fn named_bodies(ctx:&Ctx,through:usize)->Result<Vec<String>,String>{
    let birth:Value=serde_json::from_slice(&read(&ctx.root.join("BIRTH_DONE.json"),1024*1024)?).map_err(|e|e.to_string())?;
    let mut out=vec![birth["body_sha256"].as_str().ok_or("birth body")?.to_string()];
    for c in 1..=through {
        let v:Value=serde_json::from_slice(&read(&ctx.event_path(c),1024*1024)?).map_err(|e|e.to_string())?;
        out.push(v["body_sha256"].as_str().ok_or("event body")?.to_string());
    }
    Ok(out)
}
fn listing(dir:&Path)->Result<Vec<String>,String>{
    let mut v:Vec<String>=fs::read_dir(dir).map_err(|e|e.to_string())?
        .map(|e|e.map(|e|e.file_name().to_string_lossy().into_owned()).map_err(|e|e.to_string())).collect::<Result<_,_>>()?;
    v.sort();Ok(v)
}
/// Recovery in a new process. Never invents state: it completes exactly one pending cycle.
fn recover(ctx:&Ctx,crash:&Crash)->Result<Value,String>{
    let tx=match Lease::open_existing(&ctx.store(),ctx.identity()) {
        Ok(_)=>return Ok(json!({"status":"CLEAN_NOTHING_TO_RECOVER"})),
        Err(LeaseError::Dirty{operation,..})=>operation,
        Err(e)=>return Err(format!("open: {e}")),
    };
    let tmp_before=listing(&ctx.root.join("tmp"))?;
    if let Reconciliation::Committed(c)=reconcile(ctx,tx)? {
        let resident=Resident::load(ctx)?;
        let after=resident.summary(ctx)?;
        let(kind,family,cycle)=if c.native_operation==0 {("enter_reconciled","enter",resident.image.cycle as u64)}
            else {("reconciled","step",c.native_operation)};
        let record=json!({"kind":kind,"family":family,"transaction":tx,"cycle":cycle,"after":after,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let(mut lease,intent)=resume_unprepared(&ctx.store(),ctx.identity(),tx).map_err(|e|format!("resume: {e}"))?;
    let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
    let state=State::decode(ctx,&image)?;
    if intent.native_operation==0 {
        // An interrupted epoch entry: nothing but the image changes; enter again in this transaction.
        let at=image.cycle;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=entered_image(ctx,&resident.image)?;
        require(intent.origin_epoch==next.generation,"entry intent binds the next epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        resident.commit_image(ctx,&intent,next,payload,result,crash,at,"enter_after_prepare")?;
        let record=json!({"kind":"enter_redo","family":"enter","transaction":tx,"cycle":at,"after":resident.summary(ctx)?,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let cycle=image.cycle+1;
    require(intent.native_operation==cycle as u64&&intent.origin_epoch==image.generation&&!state.dead,
        "intent binds the next cycle of a living resident")?;
    let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
    let event_path=ctx.event_path(cycle);
    let(kind,orphans)=if event_path.exists() {
        // Roll forward: the event is durable evidence of this cycle's effects; its body must exist.
        let bytes=read(&event_path,1024*1024)?;
        let v:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
        require(v["operation"]==tx,"event names the pending transaction")?;
        let next=next_image(ctx,&resident.image,&bytes)?;
        let state=State::from_body(ctx,&next)?;
        resident.state=Some(state);
        resident.commit(ctx,&intent,&bytes,crash)?;
        ("roll_forward",Vec::<String>::new())
    } else {
        // Redo: nothing durable recorded this cycle's effects; any body the crashed attempt
        // stored is named by no event and is recorded here, never deleted.
        let named=named_bodies(ctx,resident.image.cycle)?;
        let mut listed:Vec<String>=Vec::new();
        for n in listing(&ctx.root.join("recoveries"))? {
            let r:Value=serde_json::from_slice(&read(&ctx.root.join("recoveries").join(n),1024*1024)?).map_err(|e|e.to_string())?;
            for o in r["orphan_manifests"].as_array().ok_or("recovery orphans")? {listed.push(o.as_str().ok_or("orphan")?.to_string());}
        }
        // Only what this recovery found: orphans an earlier recovery already listed are not repeated.
        let orphans:Vec<String>=listing(&ctx.root.join("manifests"))?.into_iter()
            .map(|n|n.trim_end_matches(".json").to_string()).filter(|b|!named.contains(b)&&!listed.contains(b)).collect();
        let(_,bytes)=resident.advance(ctx,crash,tx)?;
        resident.commit(ctx,&intent,&bytes,crash)?;
        ("redo",orphans)
    };
    let record=json!({"kind":kind,"family":"step","transaction":tx,"cycle":cycle,"after":resident.summary(ctx)?,
        "tmp_leftovers":tmp_before,"orphan_manifests":orphans,"new_births":0});
    json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;Ok(record)
}
/// Only canonical CLI operations are public; no owner/token/data import API.
/// args: <pilot|life> init | status | recover | recover-crash <cycle> <point> | run <expected> <count>
///       | run-crash <expected> <count> <cycle> <point>
pub fn resident_lin_cli(args:&[String])->Result<Value,String>{
    let usage="usage: nrlin1 <pilot|life> init | status | recover | recover-crash cycle point | run expected count | run-crash expected count cycle point";
    let ctx=Ctx::new(args.first().ok_or(usage)?)?;
    require(fs::canonicalize(&ctx.root).map_err(|e|e.to_string())?==ctx.root,"canonical root")?;
    let num=|i:usize|->Result<usize,String>{args.get(i).ok_or(usage.to_string())?.parse().map_err(|e|format!("{e}"))};
    match args.get(1).map(String::as_str).unwrap_or("") {
        "init"=>init(&ctx),
        "status"=>Resident::load(&ctx)?.summary(&ctx),
        "recover"=>recover(&ctx,&None),
        "recover-crash"=>{
            let point=args.get(3).ok_or(usage)?.clone();
            require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
            recover(&ctx,&Some((num(2)?,point)))
        },
        mode@("run"|"run-crash")=>{
            let(expected,count)=(num(2)?,num(3)?);
            require((1..=128).contains(&count),"run count outside1..128")?;
            let crash:Crash=if mode=="run-crash" {
                let point=args.get(5).ok_or(usage)?.clone();
                require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
                Some((num(4)?,point))
            } else {None};
            let mut resident=Resident::load(&ctx)?;let entry=resident.enter(&ctx,expected,&crash)?;
            let lock=std::process::Command::new(std::env::current_exe().map_err(|e|e.to_string())?)
                .args([ctx.kind,"status"]).output().map_err(|e|e.to_string())?;
            require(!lock.status.success()&&String::from_utf8_lossy(&lock.stderr).contains("Locked"),"second process exclusion")?;
            let mut executed=0;
            for _ in 0..count {
                if resident.state.as_ref().ok_or("state")?.dead{break;}
                let event=resident.step(&ctx,&crash)?;println!("{}",json!({"event":event}));executed+=1;
            }
            let out=json!({"status":"RESIDENT_SAVED","entry":entry,"after":resident.summary(&ctx)?,"native_cycles":executed,
                "new_births":0,"second_process_locked":true});
            json_new(&ctx.root.join(format!("exit_{:08}.json",resident.image.generation)),&out)?;Ok(out)
        },
        _=>Err(usage.into()),
    }
}
