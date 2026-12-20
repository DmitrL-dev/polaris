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
//! NRCOMPUTE1 adds a prepaid deterministic compute ledger to the NRLIN1 mechanics.
use super::*;
use super::niche_state::NicheImage;
use super::compute_units::{Work,admit};
use super::paid_perception_ledger::{Ledger as PerceptionLedger,Event as PerceptionEvent,LOOK_PRICE_TICKS};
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
#[path="stakes_orphan_inventory.rs"] mod orphan_inventory;
#[path="stakes_tariff_transition.rs"] mod tariff_transition;
#[path="stakes_action_budget_transition.rs"] mod action_budget_transition;
#[path="stakes_budget_codec_qualification.rs"] mod budget_codec_qualification;
#[path="stakes_parent_bridge.rs"] mod parent_bridge;
const PILOT_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrcompute1_001/pilot_work";
const LIFE_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrcompute1_001/native_work";
const DENIED_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrcompute1_001/denied_work";
const SCHEMA:&str="nrcompute1-prepaid-lfp-child-v1";
const WORLD_INDEX:u32=0;
const GENESIS:&[u8]=b"NRCOMPUTE1 birth: ATP60 reserve100";
const PARENT_ROOT:&str="/nonexistent/polaris-fixtures/20261029/nrlfp1b_001/native_work";
const PARENT_GENESIS:&[u8]=b"NRLFP1 birth: ATP60 reserve100";
const ALPHA:f64=0.2;
const CUE_Q:f64=0.8;
const EPS:f64=0.003;
const T_CHANGE:usize=120;
const P_RICH_AFTER:f64=0.10;
const P_POOR_AFTER:f64=0.0;
const UPGRADE_OPERATION:u64=u64::MAX;
const NICHE_OPERATION:u64=u64::MAX-1;
const TARIFF_OPERATION:u64=u64::MAX-2;
const BUDGET_OPERATION:u64=u64::MAX-3;
const CRASH_POINTS:[&str;15]=["after_begin","after_compute","after_body","after_event","after_prepare","enter_after_begin","enter_after_prepare",
    "upgrade_after_begin","upgrade_after_prepare","after_perception","after_look","recovery_after_commit","recovery_after_inventory",
    "after_b_request_body","after_b_request_event"];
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
    if let Some((c,p))=crash { if (*c==cycle||(*c==0&&point=="after_look"))&&p==point {
        eprintln!("NRLFP1_INJECTED_CRASH cycle={cycle} point={point}");std::process::abort();
    }}
}

/// Target a real, already chosen B Request with a positive resource receipt.
/// Cycle0 means its first occurrence in this bounded invocation. No policy/RNG call.
fn crash_b_request(crash:&Crash,cycle:usize,point:&str,event:&Value,bytes:&[u8]){
    if let Some((c,p))=crash { if (*c==0||*c==cycle)&&p==point
        &&event["action"]=="Request"&&event["niche_meta"]["source"]==1
        &&event["received"].as_f64().map_or(false,|x|x>0.0) {
        eprintln!("NNICHE1_FAULT_WITNESS {}",json!({"point":point,"event_sha256":hex(&digest(bytes)),"event":event}));
        eprintln!("NRLFP1_INJECTED_CRASH cycle={cycle} point={point}");
        std::process::abort();
    }}
}

/// One of the three fixed roots, with its declared seeds: first 8 bytes of
/// SHA256("NRCOMPUTE1|<kind>-<stream>|<WORLD_INDEX>") as little-endian u64.
struct Ctx{kind:&'static str,root:PathBuf}
impl Ctx {
    fn new(kind:&str)->Result<Self,String>{
        match kind {
            "pilot"=>Ok(Self{kind:"pilot",root:PathBuf::from(PILOT_ROOT)}),
            "life"=>Ok(Self{kind:"life",root:PathBuf::from(LIFE_ROOT)}),
            "denied"=>Ok(Self{kind:"denied",root:PathBuf::from(DENIED_ROOT)}),
            "parent"=>Ok(Self{kind:"parent",root:PathBuf::from(PARENT_ROOT)}),
            _=>Err("kind must be pilot, life, denied or parent".into()),
        }
    }
    fn seed(&self,stream:&str)->u64{
        let d=digest(format!("NRCOMPUTE1|{}-{}|{}",self.kind,stream,WORLD_INDEX).as_bytes());
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
    fn is_parent(&self)->bool{self.kind=="parent"&&self.root==Path::new(PARENT_ROOT)}
    fn schema(&self)->&'static str{if self.is_parent(){parent_bridge::SCHEMA}else{SCHEMA}}
    fn genesis(&self)->&'static [u8]{if self.is_parent(){PARENT_GENESIS}else{GENESIS}}
    fn identity(&self)->[u8;32]{
        let schema=if self.is_parent(){parent_bridge::OLD_SCHEMA}else{SCHEMA};
        digest(format!("{schema}|{}|one-funded-birth",self.root.display()).as_bytes())
    }
    fn store(&self)->PathBuf{self.root.join("store")}
    fn tariff(&self)->u32{match self.kind{"pilot"=>0,"life"|"parent"=>1,"denied"=>32768,_=>unreachable!()}}
    fn event_path(&self,cycle:usize)->PathBuf{self.root.join(format!("events/{cycle:08}.json"))}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    schema:String,identity:[u8;32],generation:u64,cycle:usize,
    body_sha256:[u8;32],body_bytes:usize,history_sha256:[u8;32],
    endpoint:port::Endpoint,request_cost:f32,received:f32,repair_cost:f32,
    base_cost:f32,compute_cost:f32,work:Work,denials:u64,tariff_ticks:u32,
    #[serde(default,skip_serializing_if="Option::is_none")]
    perception:Option<PerceptionLedger>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    niche:Option<NicheImage>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    tariff_change:Option<tariff_transition::Change>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    budget_policy:Option<action_budget_transition::Change>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    legacy_prefix:Option<parent_bridge::Boundary>,
}
impl Image {
    fn compute_passes(&self)->Result<u64,String>{
        self.work.passes().checked_add(self.perception.as_ref().map_or(0,|p|p.forecast_passes))
            .and_then(|n|n.checked_add(self.niche.as_ref().map_or(0,|n|n.forecast_passes())))
            .ok_or("total compute passes overflow".into())
    }
    fn tariff_at(&self,cycle:usize)->u32{self.tariff_change.as_ref().map_or(self.tariff_ticks,|t|t.at(cycle))}
    fn look_cost(&self)->Result<f32,String>{Ok(self.perception.as_ref().map_or(Ok(0.0),|p|p.look_cost())?
        +self.niche.as_ref().map_or(Ok(0.0),|n|n.look_cost())?)}
    fn extra_cost(&self)->f32{self.niche.as_ref().map_or(0.0,|n|n.extra_cost())}
    fn encode(&self)->Result<Vec<u8>,String>{
        crate::bounded_cbor::encode_raw(self,MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())
    }
    fn decode(ctx:&Ctx,b:&[u8])->Result<Self,String>{
        wire::bounded_cbor(b)?;
        let e:Self=ciborium::from_reader(b).map_err(|e|e.to_string())?;
        require(e.schema==ctx.schema()&&e.identity==ctx.identity(),"resident identity/schema")?;
        require(e.legacy_prefix.is_some()==ctx.is_parent(),"parent marker/context required")?;
        if let Some(b)=&e.legacy_prefix {b.validate(ctx,e.cycle)?;
            require(e.generation>=14&&e.tariff_ticks==1&&e.tariff_change.is_none(),"parent prospective metering")?;
        }
        e.endpoint.validate(ctx.identity(),e.generation).map_err(|e|format!("endpoint data {e:?}"))?;
        let(b_request,b_repair,_)=e.niche.as_ref().map_or((0.0,0.0,0.0),|n|n.b_costs());
        if let Some(n)=&e.niche {
            require(cfg!(feature="native-resident-niche-v1")&&e.perception.is_some(),"niche feature/paid perception required")?;
            n.validate(ctx.identity(),e.generation,e.cycle,n.a_reserve())?;
        }
        require(e.request_cost==e.endpoint.requests as f32+b_request && e.repair_cost==e.endpoint.generation as f32*port::PRICE+b_repair
            && e.received.is_finite()&&e.received>=0.0,"cumulative ledger")?;
        if let Some(p)=&e.perception {
            require(cfg!(feature="native-resident-paid-look-v1"),"paid perception feature required")?;
            p.validate(e.cycle)?;
        }
        if let Some(c)=&e.budget_policy {c.validate(e.cycle,e.tariff_ticks,e.perception.is_some(),e.niche.is_some())?;}
        let forecast_cost=if e.tariff_change.is_none(){
            e.perception.as_ref().map_or(Ok(0.0),|p|p.forecast_cost(e.tariff_ticks))?
            +e.niche.as_ref().map_or(Ok(0.0),|n|n.forecast_cost(e.tariff_ticks))?
        }else{0.0};
        let expected_cost=if let Some(t)=&e.tariff_change {
            t.validate(e.cycle,ctx.tariff(),e.tariff_ticks)?;t.cost(e.compute_passes()?)?
        }else{require(e.tariff_ticks==ctx.tariff(),"legacy tariff changed")?;e.work.price(e.tariff_ticks)?+forecast_cost};
        require(e.compute_cost==expected_cost
            &&e.base_cost.is_finite()&&e.base_cost>=0.0&&e.base_cost<=e.cycle as f32
            &&e.denials<=e.cycle as u64,"compute/base ledger")?;
        Ok(e)
    }
    fn verify_history(&self,ctx:&Ctx)->Result<(),String>{
        let mut previous=digest(ctx.genesis());
        let mut all_passes=0u64;
        let(mut requests,mut repair,mut received)=(0.0,0.0,0.0);
        let(mut base,mut compute,mut work,mut denials)=(0.0,0.0,Work::default(),0u64);
        let mut perception=self.perception.as_ref().map(|p|PerceptionLedger::new(p.activated_after,p.previous_history,p.previous_body));
        let mut extra=0.0;let mut last_niche:Option<NicheImage>=None;let mut niche_opening=None;
        for cycle in 1..=self.cycle {
            let tariff=self.tariff_at(cycle);
            let b=read(&ctx.event_path(cycle),1024*1024)?;
            let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
            require(v["cycle"]==cycle&&v["previous_sha256"]==hex(&previous),"history chain")?;
            if !self.budget_policy.as_ref().is_some_and(|c|c.active(cycle)) {
                require(v.get("action_budget").is_none(),"action budget event before activation")?;
            }
            requests+=v["request_cost"].as_f64().ok_or("request cost")? as f32;
            repair+=v["repair_cost"].as_f64().ok_or("repair cost")? as f32;
            received+=v["received"].as_f64().ok_or("received")? as f32;
            if let Some(prefix)=self.legacy_prefix.as_ref().filter(|p|p.includes(cycle)) {
                prefix.event(ctx,cycle,&b,&v)?;
                base+=v["base_cost"].as_f64().ok_or("parent base cost")? as f32;
                previous=digest(&b);
                if let Some(p)=&perception {if cycle==p.activated_after {
                    require(previous==p.previous_history&&v["body_sha256"]==hex(&p.previous_body),"parent perception boundary")?;
                }}
                if let Some(n)=&self.niche {let(at,body,history)=n.activation();if cycle==at {
                    require(previous==history&&v["body_sha256"]==hex(&body),"parent niche boundary")?;
                    niche_opening=Some(v["reserve_after_regen"].as_f64().ok_or("parent niche reserve")? as f32);
                }}
                if let Some(c)=&self.budget_policy {if cycle==c.activated_after {
                    c.boundary(cycle,unhex(v["body_sha256"].as_str().ok_or("parent budget body")?)?,previous)?;
                }}
                continue;
            }
            let w:Work=serde_json::from_value(v["compute_work"].clone()).map_err(|e|e.to_string())?;
            let charge=v["compute_cost"].as_f64().ok_or("compute cost")? as f32;
            let forecast_cost=if let Some(p)=perception.as_mut() {
                if cycle<=p.activated_after {
                    require(v["perception"].is_null(),"perception predates activation")?;
                    if cycle==p.activated_after {
                        require(digest(&b)==p.previous_history&&v["body_sha256"]==hex(&p.previous_body),"activation boundary changed")?;
                    }
                    0.0
                }else{
                    let e=perception_event(&v,w)?;
                    let price=e.forecast_cost(tariff)?;
                    *p=p.advance(&e,cycle)?;price
                }
            }else{require(v["perception"].is_null(),"unactivated perception event")?;0.0};
            let b_forecast=niche_event(&v,w,tariff)?;
            if let Some(n)=&self.niche {
                let(at,body,history)=n.activation();
                if cycle<=at {
                    require(v["niche_after"].is_null(),"niche predates activation")?;
                    if cycle==at{require(digest(&b)==history&&v["body_sha256"]==hex(&body),"niche prefix boundary")?;
                        niche_opening=Some(v["reserve_after_regen"].as_f64().ok_or("niche opening A")? as f32);}
                }else{
                    if last_niche.is_none(){last_niche=Some(NicheImage::activate(ctx.identity(),v["epoch"].as_u64().ok_or("niche epoch")?,
                        at,niche_opening.ok_or("niche prefix missing")?,body,history)?);}
                    check_budget_event(self.budget_policy.as_ref(),last_niche.as_ref(),cycle,tariff,&v)?;
                    let after:NicheImage=serde_json::from_value(v["niche_after"].clone()).map_err(|e|e.to_string())?;
                    require(after.activation()==n.activation(),"niche activation changed")?;
                    after.validate(ctx.identity(),v["epoch"].as_u64().ok_or("event epoch")?,cycle,
                        v["reserve_after_regen"].as_f64().ok_or("A reserve")? as f32)?;
                    if let Some(before)=&last_niche{after.check_transition(before,&v)?;}
                    extra+=v["niche_meta"]["search_cost"].as_f64().ok_or("search cost")? as f32
                        +v["niche_meta"]["move_cost"].as_f64().ok_or("move cost")? as f32;
                    last_niche=Some(after);
                }
            }else{require(v["niche_after"].is_null(),"unactivated niche")?;}
            require(v["tariff_ticks"]==tariff&&charge==w.price(tariff)?+forecast_cost+b_forecast,"history compute tariff")?;
            let a_passes=if v["perception"].is_null(){0}else{v["perception"]["forecast_passes"].as_u64().ok_or("A passes")?};
            let b_passes=if v["niche_meta"].is_null(){0}else{v["niche_meta"]["perception"]["forecast_passes"].as_u64().ok_or("B passes")?};
            all_passes=all_passes.checked_add(w.passes()).and_then(|n|n.checked_add(a_passes))
                .and_then(|n|n.checked_add(b_passes)).ok_or("history work overflow")?;
            base+=v["base_cost"].as_f64().ok_or("base cost")? as f32;
            compute+=charge;work=work.add(w);
            denials+=u64::from(v["compute_denied"].as_bool().ok_or("denied")?);
            previous=digest(&b);
            if let Some(c)=&self.budget_policy {if cycle==c.activated_after {
                c.boundary(cycle,unhex(v["body_sha256"].as_str().ok_or("budget body")?)?,previous)?;
            }}
            if let Some(t)=&self.tariff_change {if cycle==t.activated_after {
                t.boundary(cycle,all_passes,unhex(v["body_sha256"].as_str().ok_or("tariff body")?)?,previous,compute)?;
            }}
        }
        if let Some(n)=&self.niche {
            if let Some(last)=&last_niche{require(last.same_data_ignoring_epoch(n)?,"niche final history/data")?;}
            else {
                let(at,body,history)=n.activation();
                let expected=NicheImage::activate(ctx.identity(),self.generation,at,niche_opening.ok_or("niche prefix missing")?,body,history)?;
                require(expected.same_data_ignoring_epoch(n)?,"fresh niche differs from activation")?;
            }
        }
        require(extra==self.extra_cost(),"history Search/Move costs")?;
        require(previous==self.history_sha256&&requests==self.request_cost&&repair==self.repair_cost&&received==self.received
            &&base==self.base_cost&&compute==self.compute_cost&&work==self.work&&denials==self.denials
            &&perception==self.perception,"history totals")
    }
}
fn perception_event(v:&Value,work:Work)->Result<PerceptionEvent,String>{
    let work=if v["niche_meta"].is_null(){work}else{serde_json::from_value(v["niche_meta"]["a_work"].clone()).map_err(|e|e.to_string())?};
    let e:PerceptionEvent=serde_json::from_value(v["perception"].clone()).map_err(|e|format!("perception event: {e}"))?;
    let cue=if v["cue"].is_null(){None}else{Some(v["cue"].as_bool().ok_or("cue")?)};
    let draw=if v["cue_draw"].is_null(){None}else{Some(v["cue_draw"].as_f64().ok_or("cue draw")?)};
    e.check_signal(cue,draw,v["compute_denied"].as_bool().ok_or("denied")?,work)?;
    if v["niche_meta"].is_null(){require(v["look_cost"].as_f64()==Some(f64::from(e.look_cost()?)),"look price mismatch")?;}
    Ok(e)
}
fn niche_event(v:&Value,total_work:Work,tariff:u32)->Result<f32,String>{
    if v["niche_meta"].is_null(){require(v["niche_after"].is_null(),"missing niche event")?;return Ok(0.0)}
    require(!v["niche_after"].is_null(),"missing niche state")?;
    let m=&v["niche_meta"];
    let a:Work=serde_json::from_value(m["a_work"].clone()).map_err(|e|e.to_string())?;
    let b:Work=serde_json::from_value(m["work"].clone()).map_err(|e|e.to_string())?;
    require(a.add(b)==total_work,"source work sum")?;
    let mut actual=b;let choices=m["choice_passes"].as_u64().ok_or("choice work")?;
    require(choices<=1&&m["choice_paid"].as_bool()==Some(choices==1),"choice charge")?;
    actual.decision=actual.decision.checked_sub(choices).ok_or("choice work underflow")?;
    let e:PerceptionEvent=serde_json::from_value(m["perception"].clone()).map_err(|e|e.to_string())?;
    let cue=if m["cue"].is_null(){None}else{Some(m["cue"].as_bool().ok_or("B cue")?)};
    let draw=if m["cue_draw"].is_null(){None}else{Some(m["cue_draw"].as_f64().ok_or("B draw")?)};
    e.check_signal(cue,draw,e.status==Some(paid_perception::Status::ComputeDenied),actual)?;
    let forecast=e.forecast_cost(tariff)?;
    require(m["compute_cost"].as_f64()==Some(f64::from(b.price(tariff)?+forecast)),"B computation charge")?;
    require(v["look_cost"].as_f64()==Some(f64::from(perception_event(v,total_work)?.look_cost()?+e.look_cost()?)),"sum Look cost")?;
    Ok(forecast)
}
fn budget_plan(change:Option<&action_budget_transition::Change>,niche:Option<&NicheImage>,cycle:usize,tariff:u32)->Result<Option<Value>,String>{
    if !change.is_some_and(|c|c.active(cycle)){return Ok(None);}
    require(tariff==1,"action budget tariff")?;
    let n=niche.ok_or("action budget niche missing")?;
    Ok(Some(json!({"version":1,"after_a_ticks":n.mandatory_after_a_ticks(tariff)?,"after_b_ticks":tariff})))
}
fn check_budget_event(change:Option<&action_budget_transition::Change>,niche:Option<&NicheImage>,cycle:usize,tariff:u32,event:&Value)->Result<(),String>{
    match budget_plan(change,niche,cycle,tariff)? {
        Some(expected)=>require(event.get("action_budget")==Some(&expected),"action budget event/remaining work mismatch"),
        None=>require(event.get("action_budget").is_none(),"unactivated action budget event"),
    }
}
/// The one rule for the image after a cycle, used by the ordinary step, the roll-forward
/// and the reconcile validator alike: everything comes from the previous image and the event.
fn next_image(ctx:&Ctx,prev:&Image,event:&[u8])->Result<Image,String>{
    let v:Value=serde_json::from_slice(event).map_err(|e|e.to_string())?;
    require(v["cycle"]==prev.cycle+1&&v["previous_sha256"]==hex(&prev.history_sha256)&&v["epoch"]==prev.generation,
        "event binds the previous image")?;
    let endpoint:port::Endpoint=serde_json::from_value(v["endpoint_after"].clone()).map_err(|e|e.to_string())?;
    let event_work:Work=serde_json::from_value(v["compute_work"].clone()).map_err(|e|e.to_string())?;
    let perception=match &prev.perception {
        Some(p)=>Some(p.advance(&perception_event(&v,event_work)?,prev.cycle+1)?),
        None=>{require(v["perception"].is_null(),"perception activation required")?;None},
    };
    niche_event(&v,event_work,prev.tariff_ticks)?;
    check_budget_event(prev.budget_policy.as_ref(),prev.niche.as_ref(),prev.cycle+1,prev.tariff_ticks,&v)?;
    let niche=if let Some(before)=&prev.niche {
        let after:NicheImage=serde_json::from_value(v["niche_after"].clone()).map_err(|e|e.to_string())?;
        after.check_transition(before,&v)?;Some(after)
    }else{require(v["niche_after"].is_null(),"niche activation required")?;None};
    let image=Image{schema:ctx.schema().into(),identity:ctx.identity(),generation:prev.generation,cycle:prev.cycle+1,
        body_sha256:unhex(v["body_sha256"].as_str().ok_or("event body")?)?,
        body_bytes:v["body_bytes"].as_u64().ok_or("event body bytes")? as usize,history_sha256:digest(event),endpoint,
        request_cost:prev.request_cost+v["request_cost"].as_f64().ok_or("request cost")? as f32,
        received:prev.received+v["received"].as_f64().ok_or("received")? as f32,
        repair_cost:prev.repair_cost+v["repair_cost"].as_f64().ok_or("repair cost")? as f32,
        base_cost:prev.base_cost+v["base_cost"].as_f64().ok_or("base cost")? as f32,
        compute_cost:prev.compute_cost+v["compute_cost"].as_f64().ok_or("compute cost")? as f32,
        work:prev.work.add(event_work),
        denials:prev.denials+u64::from(v["compute_denied"].as_bool().ok_or("denied")?),tariff_ticks:prev.tariff_ticks,perception,niche,tariff_change:prev.tariff_change.clone(),budget_policy:prev.budget_policy.clone(),legacy_prefix:prev.legacy_prefix.clone()};
    require(v["tariff_ticks"]==prev.tariff_ticks,"event tariff")?;
    let _=Image::decode(ctx,&image.encode()?)?;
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
    if let Some(n)=&mut next.niche{n.enter_epoch(next.generation)?;}
    if let Some(t)=old {require(next.endpoint.check(t)==Err(port::Error::Revoked),"old process token accepted")?;}
    next.endpoint.validate(ctx.identity(),next.generation).map_err(|e|format!("endpoint epoch: {e:?}"))?;
    Ok(next)
}
fn upgrade_request(cycle:usize)->Vec<u8>{format!("NRLOOK1 activate after cycle {cycle}; look price {LOOK_PRICE_TICKS}/2048").into_bytes()}
fn budget_request(cycle:usize)->Vec<u8>{format!("NBUDGET1 activate after cycle {cycle}; request-only income; reserve both mandatory sources; floor4096").into_bytes()}
fn budgeted_image(ctx:&Ctx,prev:&Image)->Result<Image,String>{
    require(prev.budget_policy.is_none()&&prev.perception.is_some()&&prev.niche.is_some()&&prev.tariff_ticks==1,"action budget activation gate")?;
    let state=State::from_body(ctx,prev)?;require(!state.dead,"dead history cannot change action budget")?;
    let mut next=entered_image(ctx,prev)?;
    next.budget_policy=Some(action_budget_transition::Change::new(prev.cycle,prev.body_sha256,prev.history_sha256)?);
    Image::decode(ctx,&next.encode()?)
}
fn tariff_request(cycle:usize)->Vec<u8>{format!("NTARIFF1 activate after cycle {cycle}; old0 new1 denominator2048; prefix retained").into_bytes()}
fn tariff_image(ctx:&Ctx,prev:&Image)->Result<Image,String>{
    require(ctx.kind=="pilot"&&prev.tariff_ticks==0&&prev.tariff_change.is_none()&&prev.niche.is_some(),"tariff activation gate")?;
    let state=State::from_body(ctx,prev)?;require(!state.dead,"dead history cannot change tariff")?;
    let mut next=entered_image(ctx,prev)?;
    next.tariff_change=Some(tariff_transition::Change::new(prev.cycle,prev.compute_passes()?,prev.body_sha256,prev.history_sha256)?);
    next.tariff_ticks=1;
    Image::decode(ctx,&next.encode()?)
}
fn niche_request(cycle:usize)->Vec<u8>{format!("NNICHE1 activate after cycle {cycle}; B opening0; shared inflow3").into_bytes()}
fn niched_image(ctx:&Ctx,prev:&Image)->Result<Image,String>{
    require(cfg!(feature="native-resident-niche-v1")&&prev.niche.is_none()&&prev.perception.is_some(),"niche activation gate")?;
    let state=State::from_body(ctx,prev)?;require(!state.dead,"dead history cannot change ecology")?;
    let mut next=entered_image(ctx,prev)?;
    next.niche=Some(NicheImage::activate(ctx.identity(),next.generation,prev.cycle,state.world.reserve,prev.body_sha256,prev.history_sha256)?);
    Image::decode(ctx,&next.encode()?)
}
fn upgraded_image(ctx:&Ctx,prev:&Image)->Result<Image,String>{
    require(cfg!(feature="native-resident-paid-look-v1"),"paid perception feature required")?;
    require(prev.perception.is_none()&&prev.cycle>0,"already activated or no life history")?;
    let mut next=entered_image(ctx,prev)?;
    next.perception=Some(PerceptionLedger::new(prev.cycle,prev.history_sha256,prev.body_sha256));
    Image::decode(ctx,&next.encode()?)
}
/// Reconcile validator. An epoch entry (native operation 0) must be exactly entered_image(before).
/// A cycle: the candidate image is exactly next_image(before, event) and its body
/// rebuilds from the store to the address the event names.
fn validate_candidate(ctx:&Ctx,v:&CompletionValidation<'_>)->Result<(),String>{
    if v.invocation.native_operation==parent_bridge::OPERATION {return parent_bridge::validate_candidate(ctx,v);}
    let before=Image::decode(ctx,v.before_payload)?;
    let candidate=Image::decode(ctx,v.candidate_payload)?;
    if v.invocation.native_operation==BUDGET_OPERATION {
        require(v.invocation.request==budget_request(before.cycle),"action budget request mismatch")?;
        require(budgeted_image(ctx,&before)?.encode()?==v.candidate_payload,"candidate equals action budget activation")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,"action budget result/epoch")?;
        return Ok(());
    }
    if v.invocation.native_operation==TARIFF_OPERATION {
        require(v.invocation.request==tariff_request(before.cycle),"tariff request mismatch")?;
        require(tariff_image(ctx,&before)?.encode()?==v.candidate_payload,"candidate equals tariff activation")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,"tariff result/epoch")?;
        return Ok(());
    }
    if v.invocation.native_operation==NICHE_OPERATION {
        require(v.invocation.request==niche_request(before.cycle),"niche request mismatch")?;
        require(niched_image(ctx,&before)?.encode()?==v.candidate_payload,"candidate equals niche activation")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,"niche result/epoch")?;
        return Ok(());
    }
    if v.invocation.native_operation==UPGRADE_OPERATION {
        require(v.invocation.request==upgrade_request(before.cycle),"upgrade request mismatch")?;
        require(upgraded_image(ctx,&before)?.encode()?==v.candidate_payload,"candidate equals activated image")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,"upgrade result/epoch")?;
        chunks::load(&ctx.root,candidate.body_sha256,candidate.body_bytes)?;
        return Ok(());
    }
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
        let(owner,world,controller,cycle,dead)=if let Some(p)=&image.perception{
            let expected=(p.activated_after as u64).checked_add(p.looks).ok_or("cue count overflow")?;
            checkpoint_body::restore_parts_lfp_cues(&b,expected)?
        }else{checkpoint_body::restore_parts(&b)?};
        require(cycle==image.cycle&&owner.metabolism.atp==60.0-image.base_cost-image.request_cost-image.repair_cost-image.compute_cost-image.look_cost()?-image.extra_cost()+image.received,
            "owner/history energy balance")?;
        let updates=match &controller {Controller::LearningLfp(s)=>s.updates,_=>return Err("forgetting learner missing".into())};
        require(updates==image.endpoint.requests,"request/experience count")?;
        if let Some(n)=&image.niche{n.validate(ctx.identity(),image.generation,cycle,world.reserve)?;}
        Ok(Self{owner,world,controller,cycle,dead})
    }
    fn decode(ctx:&Ctx,image:&Image)->Result<Self,String>{
        image.verify_history(ctx)?;
        Self::from_body(ctx,image)
    }
    fn encode(&mut self,expected_lfp_cues:Option<u64>)->Result<Vec<u8>,String>{
        // Inert private codec view; no copied world/controller can escape or act.
        let world=World{config:self.world.config,
            rng:self.world.rng.clone(),rich:self.world.rich,reserve:self.world.reserve,draws:self.world.draws};
        let controller=self.controller.clone();
        let session=StakesLifeSession{owner:&mut self.owner,world,controller,cycle:self.cycle,dead:self.dead,poisoned:false};
        match expected_lfp_cues {Some(n)=>checkpoint_body::encode_session_lfp_cues(&session,n),None=>checkpoint_body::encode_session(&session)}
    }
}
struct Resident{lease:Option<Lease>,image:Image,state:Option<State>,poisoned:bool}
impl Resident {
    fn load(ctx:&Ctx)->Result<Self,String>{
        let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("open: {e}"))?;
        let raw=lease.payload().map_err(|e|e.to_string())?;
        let image=Image::decode(ctx,&raw)?;
        require(image.encode()?==raw,"image must roundtrip exactly")?;
        let state=State::decode(ctx,&image)?;
        Ok(Self{lease:Some(lease),image,state:Some(state),poisoned:false})
    }
    fn lease(&mut self)->Result<&mut Lease,String>{self.lease.as_mut().ok_or("lease consumed".into())}
    fn budget_upgrade(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale action budget activation cycle")?;
        let before=self.summary(ctx)?;let next=budgeted_image(ctx,&self.image)?;
        let payload=next.encode()?;let generation=next.generation;
        let lease=self.lease()?;let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,BUDGET_OPERATION,generation,&budget_request(expected)).map_err(|e|format!("action budget begin {e}"))?;
        crash_at(crash,expected,"upgrade_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,expected,"upgrade_after_prepare")?;
        let result=json!({"before":before,"after":self.summary(ctx)?,"native_cycles":0,"new_births":0,
            "body_unchanged":true,"policy_transition":"NBUDGET1","funded_atp":0});
        json_new(&ctx.root.join(format!("budget_activation_{expected:08}.json")),&result)?;Ok(result)
    }
    fn tariff_upgrade(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale tariff activation cycle")?;
        let before=self.summary(ctx)?;let next=tariff_image(ctx,&self.image)?;
        let payload=next.encode()?;let generation=next.generation;
        let lease=self.lease()?;let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,TARIFF_OPERATION,generation,&tariff_request(expected)).map_err(|e|format!("tariff begin {e}"))?;
        crash_at(crash,expected,"upgrade_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,expected,"upgrade_after_prepare")?;
        let result=json!({"before":before,"after":self.summary(ctx)?,"native_cycles":0,"new_births":0,"body_unchanged":true,
            "transition":"NTARIFF1","funded_atp":0,"old_process_token_revoked":true});
        json_new(&ctx.root.join(format!("tariff_activation_{expected:08}.json")),&result)?;Ok(result)
    }
    fn niche_upgrade(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale niche activation cycle")?;
        let before=self.summary(ctx)?;let next=niched_image(ctx,&self.image)?;
        let payload=next.encode()?;let generation=next.generation;
        let lease=self.lease()?;let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,NICHE_OPERATION,generation,&niche_request(expected)).map_err(|e|format!("niche begin {e}"))?;
        crash_at(crash,expected,"upgrade_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,expected,"upgrade_after_prepare")?;
        let result=json!({"before":before,"after":self.summary(ctx)?,"native_cycles":0,"new_births":0,"body_unchanged":true,
            "ecology_transition":"NNICHE1","funded_atp":0,"B_opening_resource":0});
        json_new(&ctx.root.join(format!("niche_activation_{expected:08}.json")),&result)?;Ok(result)
    }
    fn upgrade(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale expected activation cycle")?;
        let state=self.state.as_ref().ok_or("state")?;
        require(!state.dead&&state.owner.stakes_cycle_guard.is_owned_ready(),"dead/not ready")?;
        let before=self.summary(ctx)?;
        let next=upgraded_image(ctx,&self.image)?;
        let payload=next.encode()?;let generation=next.generation;
        let lease=self.lease()?;let h=lease.head();
        let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,UPGRADE_OPERATION,generation,&upgrade_request(expected))
            .map_err(|e|format!("begin activation: {e}"))?;
        crash_at(crash,expected,"upgrade_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,expected,"upgrade_after_prepare")?;
        let result=json!({"before":before,"after":self.summary(ctx)?,"native_cycles":0,"new_births":0,
            "body_unchanged":true,"old_process_token_revoked":true,"logical_activation":1});
        json_new(&ctx.root.join(format!("activation_{expected:08}.json")),&result)?;Ok(result)
    }
    /// Epoch entry inside its own invocation: prepare the entered image, reconcile, reopen.
    fn enter(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale expected cycle")?;
        require(!self.state.as_ref().ok_or("state")?.dead,"dead history cannot be restarted")?;
        let before=self.summary(ctx)?;let old=self.image.endpoint.token().is_ok();
        let next=entered_image(ctx,&self.image)?;
        let payload=next.encode()?;
        let request=format!("NRCOMPUTE1 enter epoch {}",next.generation);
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
        let mut out=json!({"identity":hex(&ctx.identity()),"kind":ctx.kind,"cycle":s.cycle,"generation":self.image.generation,
            "revision":self.lease.as_ref().map(|l|l.head().revision),"dead":s.dead,"atp":s.owner.metabolism.atp,
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "reserve":s.world.reserve,"world_draws":s.world.draws,"body_sha256":hex(&self.image.body_sha256),
            "body_bytes":self.image.body_bytes,"history_sha256":hex(&self.image.history_sha256),
            "request_cost":self.image.request_cost,"repair_cost":self.image.repair_cost,"received":self.image.received,
            "base_cost":self.image.base_cost,"compute_cost":self.image.compute_cost,"compute_work":self.image.work,
            "compute_denials":self.image.denials,"tariff_ticks":self.image.tariff_ticks,
            "perception":self.image.perception,"look_cost":self.image.look_cost()?,"image_roundtrip_verified":true,
            "niche":self.image.niche.as_ref().map(|n|n.view()),"extra_cost":self.image.extra_cost(),
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "sense":sense_view(&s.controller)?,"endpoint":self.image.endpoint,"new_births":0});
        if let Some(t)=&self.image.tariff_change {out["tariff_change"]=serde_json::to_value(t).map_err(|e|e.to_string())?;}
        if let Some(c)=&self.image.budget_policy {out["budget_policy"]=serde_json::to_value(c).map_err(|e|e.to_string())?;}
        if let Some(p)=&self.image.legacy_prefix {out["legacy_prefix"]=serde_json::to_value(p).map_err(|e|e.to_string())?;}
        Ok(out)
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
        let(generation,request)=(self.image.generation,format!("NRCOMPUTE1 cycle {cycle}"));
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
        let tariff=self.image.tariff_ticks;
        s.cycle+=1;
        let rich=s.world.rich;let outcome_draw=s.world.uniform();let switch_draw=s.world.uniform();
        let paid_mode=self.image.perception.is_some();
        // The legacy prefix draws every cycle; the activated path draws only after payment.
        let(mut cue,mut cue_draw)=if paid_mode {(None,None)}else{
            let(c,d)=learning(&mut s.controller)?.sense(rich);(Some(c),Some(d))
        };
        let atp_before=s.owner.metabolism.atp;
        s.owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRCOMPUTE1".into()});
        let atp_after_native=s.owner.metabolism.atp;
        require(atp_after_native==(atp_before-1.0).max(0.0),"unexpected native ATP event; retain dirty history")?;
        let before_learning=sense_view(&s.controller)?;
        let reserve_before=s.world.reserve;
        // The world's law at this cycle: from T_CHANGE on the wealth has dried up.
        let(p_rich_now,p_poor_now)=if s.cycle>=T_CHANGE{(P_RICH_AFTER,P_POOR_AFTER)}else{(s.world.config.p_rich,s.world.config.p_poor)};
        let(mut action,mut request_cost,mut repair_cost,mut received)=("Idle",0.0,0.0,0.0_f32);
        let mut repair:Option<port::RepairReceipt>=None;let mut token=None;
        let generation_before=self.image.endpoint.generation;
        let(mut compute_cost,mut compute_work,mut compute_denied)=(0.0,Work::default(),false);
        let mut compute_planned=Work::default();
        let mut perception=paid_mode.then(PerceptionEvent::inactive);
        // Snapshot data is materialized only under this resident's existing exclusive Lease.
        // Deserializing it does not create another owner or another action authority.
        let mut niche=self.image.niche.as_ref().map(|n|NicheImage::decode(&n.encode()?,ctx.identity(),self.image.generation,s.cycle-1,s.world.reserve)).transpose()?;
        let mut niche_tick=None;let mut niche_meta=Value::Null;
        let budget_metadata=budget_plan(self.image.budget_policy.as_ref(),niche.as_ref(),s.cycle,tariff)?;
        let protected=budget_metadata.is_some();
        let after_a_ticks=budget_metadata.as_ref().map_or(0,|v|v["after_a_ticks"].as_u64().expect("typed budget plan"));
        let(mut niche_extra,mut b_look_cost)=(0.0,0.0);
        if s.owner.is_alive() {
            // RTP1 intent rule: the learner decides first; a worn port is repaired only to Request.
            let mut act=if paid_mode {
                let out=if protected {
                    paid_perception::step_with_income_contract(learning(&mut s.controller)?,s.cycle,&mut s.owner.metabolism.atp,
                        self.image.endpoint.damaged,tariff,LOOK_PRICE_TICKS,None,
                        paid_perception::IncomeContract::NresRequestOnlyV1{mandatory_after_ticks:after_a_ticks},||rich)?
                }else{paid_perception::step(learning(&mut s.controller)?,s.cycle,&mut s.owner.metabolism.atp,
                    self.image.endpoint.damaged,tariff,LOOK_PRICE_TICKS,||rich)?};
                compute_cost=out.compute_ticks as f32/2048.0;compute_work=out.work;
                compute_denied=out.status==paid_perception::Status::ComputeDenied;
                cue=out.cue;cue_draw=out.cue_draw;
                perception=Some(PerceptionEvent::from_outcome(&out));
                crash_at(crash,s.cycle,"after_perception");
                if out.status==paid_perception::Status::Look {crash_at(crash,s.cycle,"after_look");}
                out.action
            }else{
                compute_planned=learning(&mut s.controller)?.planned_work(s.cycle);
                if let Some(price)=admit(s.owner.metabolism.atp,compute_planned,tariff)? {
                s.owner.metabolism.atp-=price;compute_cost=price;
                let(act,work)=learning(&mut s.controller)?.act_metered(s.cycle,cue.ok_or("legacy cue")?,s.owner.metabolism.atp,self.image.endpoint.damaged);
                require(work==compute_planned,"planned work differs from execution")?;compute_work=work;
                act
                }else{compute_denied=true;resident_learner::LearnAct::Idle}
            };
            crash_at(crash,s.cycle,"after_compute");
            if let Some(n)=&mut niche {
                let a_work=compute_work;
                let a_gain=learning(&mut s.controller)?.last_decision.as_ref().filter(|d|d.cycle==s.cycle).map_or(0.0,|d|d.gain);
                let updates=learning(&mut s.controller)?.updates;
                let mut tick=n.begin_with_budget(ctx.identity(),self.image.generation,s.cycle,&mut s.owner.metabolism.atp,tariff,
                    act,a_gain,updates,self.image.endpoint.damaged,!compute_denied,protected)?;
                tick.metadata["a_work"]=serde_json::to_value(a_work).map_err(|e|e.to_string())?;
                compute_work=compute_work.add(tick.work);compute_cost+=tick.compute_cost;
                b_look_cost=tick.look_cost;niche_extra=tick.search_cost+tick.move_cost;
                action=tick.action;
                act=if tick.source==0 {match tick.action{"Request"=>resident_learner::LearnAct::Request,"Repair"=>resident_learner::LearnAct::Repair,_=>resident_learner::LearnAct::Idle}}
                    else{resident_learner::LearnAct::Idle};
                request_cost+=tick.request_cost;repair_cost+=tick.repair_cost;received+=tick.received;
                if tick.received>0.0{s.owner.metabolism.recharge(tick.received);}
                niche_tick=Some(tick);
            }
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
        if let Some(n)=&mut niche {
            if let Some(tick)=niche_tick {
                niche_meta=n.finish(ctx.identity(),self.image.generation,s.cycle,tick,s.world.reserve)?;
            }else{
                niche_meta=n.inactive_event()?;
                n.advance_unacted(ctx.identity(),self.image.generation,s.cycle,s.world.reserve)?;
            }
            s.world.reserve=n.a_reserve();
        }else{s.world.reserve=(s.world.reserve+s.world.config.regen).min(s.world.config.reserve_max);}
        if switch_draw<1.0/s.world.config.mean_dwell{s.world.rich=!rich;}
        s.dead=!s.owner.is_alive();
        let base_cost=atp_before-atp_after_native;
        let look_cost=perception.as_ref().map_or(Ok(0.0),|p|p.look_cost())?+b_look_cost;
        require(s.owner.metabolism.atp==60.0-self.image.base_cost-base_cost-self.image.request_cost-request_cost
            -self.image.repair_cost-repair_cost-self.image.compute_cost-compute_cost-self.image.look_cost()?-look_cost-self.image.extra_cost()-niche_extra
            +self.image.received+received,"energy ledger")?;
        if compute_denied {require(before_learning==after_learning,"denied computation changed learning")?;}
        let expected_cues=if let Some(p)=&self.image.perception {
            Some((p.activated_after as u64).checked_add(p.looks).and_then(|n|n.checked_add(u64::from(cue.is_some()))).ok_or("cue count overflow")?)
        }else{None};
        let body=s.encode(expected_cues)?;let body_hash=digest(&body);
        let(stored,_,_)=chunks::store_hashed(&ctx.root,&body,body_hash)?;
        require(stored==body_hash,"stored body address")?;
        crash_at(crash,s.cycle,"after_body");
        let mut event=json!({"cycle":s.cycle,"identity":hex(&ctx.identity()),"epoch":self.image.generation,
            "operation":tx,"previous_sha256":hex(&self.image.history_sha256),"action":action,
            "atp_before_native":atp_before,"atp_after_native":atp_after_native,"atp_after_effect":s.owner.metabolism.atp,
            "base_cost":atp_before-atp_after_native,"request_cost":request_cost,"repair_cost":repair_cost,"received":received,
            "compute_cost":compute_cost,"compute_work":compute_work,
            "compute_planned":if paid_mode{Value::Null}else{serde_json::to_value(compute_planned).map_err(|e|e.to_string())?},
            "compute_denied":compute_denied,"tariff_ticks":tariff,
            "perception":perception,"look_cost":look_cost,"niche_meta":niche_meta,"niche_after":niche,
            "reserve_before":reserve_before,"reserve_after_effect":reserve_after_effect,"reserve_after_regen":s.world.reserve,
            "rich":rich,"p_rich_now":p_rich_now,"p_poor_now":p_poor_now,"outcome_draw":outcome_draw,"switch_draw":switch_draw,"cue":cue,"cue_draw":cue_draw,"dead":s.dead,
            "endpoint_generation_before":generation_before,"endpoint_after":self.image.endpoint,"token":token,"repair":repair,
            "learning_before":before_learning,"learning_after":after_learning,"decision":learn_decision(&s.controller,s.cycle),
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "body_sha256":hex(&body_hash),"body_bytes":body.len()});
        if let Some(metadata)=budget_metadata {event["action_budget"]=metadata;}
        let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
        crash_b_request(crash,s.cycle,"after_b_request_body",&event,&bytes);
        write_atomic(ctx,&ctx.event_path(s.cycle),&bytes)?;
        crash_at(crash,s.cycle,"after_event");
        crash_b_request(crash,s.cycle,"after_b_request_event",&event,&bytes);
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
    require(!ctx.is_parent(),"parent is an existing history; no init")?;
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
        "native_seed":native_seed,"cue_q":CUE_Q,"eps":EPS,"t_change":T_CHANGE,"p_rich_after":P_RICH_AFTER,"p_poor_after":P_POOR_AFTER,"seed_replacement":false,"kind":ctx.kind,"version":"NRCOMPUTE1","world_index":WORLD_INDEX,"parent":parent,"alpha":ALPHA,"born_p":born_p,"prior_sha256":prior_sha,
        "purpose":"prepaid work accounting and restart qualification; conditional tariff, no claim of natural compute price or usefulness of NCA",
        "compute_spec":"CU-v1-prepaid","tariff_ticks":ctx.tariff(),"tariff_denominator":2048,"run_version":"NRCOMPUTE1",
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
        request_cost:0.0,received:0.0,repair_cost:0.0,base_cost:0.0,compute_cost:0.0,work:Work::default(),denials:0,tariff_ticks:ctx.tariff(),perception:None,niche:None,tariff_change:None,budget_policy:None,legacy_prefix:None};
    let lease=Lease::bootstrap(&ctx.store(),ctx.identity(),&image.encode()?).map_err(|e|e.to_string())?;
    let result=json!({"status":"RESIDENT_BORN","new_births":1,"cycle":0,"atp":60,"revision":lease.head().revision,
        "body_sha256":hex(&hash),"body_bytes":body.len()});
    json_new(&ctx.root.join("BIRTH_DONE.json"),&result)?;Ok(result)
}
fn listing(dir:&Path)->Result<Vec<String>,String>{
    let mut v:Vec<String>=fs::read_dir(dir).map_err(|e|e.to_string())?
        .map(|e|e.map(|e|e.file_name().to_string_lossy().into_owned()).map_err(|e|e.to_string())).collect::<Result<_,_>>()?;
    v.sort();Ok(v)
}
/// Recovery in a new process. Never invents state: it completes exactly one pending cycle.
fn recover(ctx:&Ctx,crash:&Crash)->Result<Value,String>{
    let tx=match Lease::open_existing(&ctx.store(),ctx.identity()) {
        Ok(mut lease)=>{
            // HEAD can already be clean when the recovery process died before writing its inventory.
            // Retain this exact Lease during discovery/publication; no action or state commit occurs.
            let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
            let state=State::decode(ctx,&image)?;
            let orphans=orphan_inventory::collect(&ctx.root,image.cycle,wire::MAX_BYTES)?;
            if orphans.is_empty(){return Ok(json!({"status":"CLEAN_NOTHING_TO_RECOVER"}));}
            let h=lease.head();let at=image.cycle;
            crash_at(crash,at,"recovery_after_inventory");
            let resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
            let encoded=serde_json::to_vec(&orphans).map_err(|e|e.to_string())?;
            let record=json!({"kind":"late_orphan_inventory","family":"inventory","transaction":h.last_operation,
                "cycle":at,"head_revision":h.revision,"after":resident.summary(ctx)?,
                "tmp_leftovers":listing(&ctx.root.join("tmp"))?,"orphan_manifests":orphans,"new_births":0,
                "native_calls":0,"discovery_only":true,"producer_transaction_not_inferred":true});
            let path=ctx.root.join(format!("recoveries/inventory_t{:010}_{}.json",h.last_operation,hex(&digest(&encoded))));
            write_atomic(ctx,&path,&serde_json::to_vec_pretty(&record).map_err(|e|e.to_string())?)?;
            return Ok(record);
        },
        Err(LeaseError::Dirty{operation,..})=>operation,
        Err(e)=>return Err(format!("open: {e}")),
    };
    let tmp_before=listing(&ctx.root.join("tmp"))?;
    if let Reconciliation::Committed(c)=reconcile(ctx,tx)? {
        let resident=Resident::load(ctx)?;
        let after=resident.summary(ctx)?;
        let(kind,family,cycle)=if c.native_operation==parent_bridge::OPERATION {("bridge_reconciled","parent_bridge",resident.image.cycle as u64)}
            else if c.native_operation==BUDGET_OPERATION {("budget_reconciled","budget",resident.image.cycle as u64)}
            else if c.native_operation==TARIFF_OPERATION {("tariff_reconciled","tariff",resident.image.cycle as u64)}
            else if c.native_operation==NICHE_OPERATION {("niche_reconciled","niche",resident.image.cycle as u64)}
            else if c.native_operation==UPGRADE_OPERATION {("upgrade_reconciled","upgrade",resident.image.cycle as u64)}
            else if c.native_operation==0 {("enter_reconciled","enter",resident.image.cycle as u64)}
            else {("reconciled","step",c.native_operation)};
        crash_at(crash,cycle as usize,"recovery_after_commit");
        let orphans=orphan_inventory::collect(&ctx.root,resident.image.cycle,wire::MAX_BYTES)?;
        crash_at(crash,cycle as usize,"recovery_after_inventory");
        let record=json!({"kind":kind,"family":family,"transaction":tx,"cycle":cycle,"after":after,
            "tmp_leftovers":tmp_before,"orphan_manifests":orphans,"new_births":0,"producer_transaction_not_inferred":true});
        write_atomic(ctx,&ctx.root.join(format!("recoveries/t{tx:010}.json")),&serde_json::to_vec_pretty(&record).map_err(|e|e.to_string())?)?;return Ok(record);
    }
    let(mut lease,intent)=resume_unprepared(&ctx.store(),ctx.identity(),tx).map_err(|e|format!("resume: {e}"))?;
    let raw=lease.payload().map_err(|e|e.to_string())?;
    if intent.native_operation==parent_bridge::OPERATION {return parent_bridge::resume(ctx,lease,intent,&raw,crash);}
    let image=Image::decode(ctx,&raw)?;
    let state=State::decode(ctx,&image)?;
    if intent.native_operation==BUDGET_OPERATION {
        let at=image.cycle;require(!state.dead&&intent.request==budget_request(at),"action budget activation intent")?;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=budgeted_image(ctx,&resident.image)?;require(intent.origin_epoch==next.generation,"action budget activation epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        resident.commit_image(ctx,&intent,next,payload,result,crash,at,"upgrade_after_prepare")?;
        let record=json!({"kind":"budget_redo","family":"budget","transaction":tx,"cycle":at,"after":resident.summary(ctx)?,"native_calls":0,"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    if intent.native_operation==TARIFF_OPERATION {
        let at=image.cycle;require(!state.dead&&intent.request==tariff_request(at),"tariff activation intent")?;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=tariff_image(ctx,&resident.image)?;require(intent.origin_epoch==next.generation,"tariff activation epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        resident.commit_image(ctx,&intent,next,payload,result,crash,at,"upgrade_after_prepare")?;
        let record=json!({"kind":"tariff_redo","family":"tariff","transaction":tx,"cycle":at,"after":resident.summary(ctx)?,"native_calls":0,"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    if intent.native_operation==NICHE_OPERATION {
        let at=image.cycle;require(!state.dead&&intent.request==niche_request(at),"niche activation intent")?;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=niched_image(ctx,&resident.image)?;require(intent.origin_epoch==next.generation,"niche activation epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        resident.commit_image(ctx,&intent,next,payload,result,crash,at,"upgrade_after_prepare")?;
        let record=json!({"kind":"niche_redo","family":"niche","transaction":tx,"cycle":at,"after":resident.summary(ctx)?,"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    if intent.native_operation==UPGRADE_OPERATION {
        let at=image.cycle;
        require(!state.dead&&intent.request==upgrade_request(at),"activation must bind a living history")?;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=upgraded_image(ctx,&resident.image)?;
        require(intent.origin_epoch==next.generation,"activation epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        resident.commit_image(ctx,&intent,next,payload,result,crash,at,"upgrade_after_prepare")?;
        let record=json!({"kind":"upgrade_redo","family":"upgrade","transaction":tx,"cycle":at,"after":resident.summary(ctx)?,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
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
    let kind=if event_path.exists() {
        // Roll forward: the event is durable evidence of this cycle's effects; its body must exist.
        let bytes=read(&event_path,1024*1024)?;
        let v:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
        require(v["operation"]==tx,"event names the pending transaction")?;
        let next=next_image(ctx,&resident.image,&bytes)?;
        let state=State::from_body(ctx,&next)?;
        resident.state=Some(state);
        resident.commit(ctx,&intent,&bytes,crash)?;
        "roll_forward"
    } else {
        // Redo from the last published body; classify stored versions after commit,
        // so interrupted recovery never relies on a lost in-memory orphan list.
        let(_,bytes)=resident.advance(ctx,crash,tx)?;
        resident.commit(ctx,&intent,&bytes,crash)?;
        "redo"
    };
    crash_at(crash,cycle,"recovery_after_commit");
    let orphans=orphan_inventory::collect(&ctx.root,resident.image.cycle,wire::MAX_BYTES)?;
    crash_at(crash,cycle,"recovery_after_inventory");
    let record=json!({"kind":kind,"family":"step","transaction":tx,"cycle":cycle,"after":resident.summary(ctx)?,
        "tmp_leftovers":tmp_before,"orphan_manifests":orphans,"new_births":0,"producer_transaction_not_inferred":true});
    write_atomic(ctx,&ctx.root.join(format!("recoveries/t{tx:010}.json")),&serde_json::to_vec_pretty(&record).map_err(|e|e.to_string())?)?;Ok(record)
}
/// Only canonical CLI operations are public; no owner/token/data import API.
/// args: <pilot|life> init | status | recover | recover-crash <cycle> <point> | run <expected> <count>
///       | run-crash <expected> <count> <cycle> <point>
pub fn resident_compute_cli(args:&[String])->Result<Value,String>{
    let usage="usage: nrcompute1 <pilot|life|denied> init | status | recover | recover-crash cycle point | upgrade expected | upgrade-crash expected point | run expected count | run-crash expected count cycle point";
    let ctx=Ctx::new(args.first().ok_or(usage)?)?;
    require(fs::canonicalize(&ctx.root).map_err(|e|e.to_string())?==ctx.root,"canonical root")?;
    let num=|i:usize|->Result<usize,String>{args.get(i).ok_or(usage.to_string())?.parse().map_err(|e|format!("{e}"))};
    match args.get(1).map(String::as_str).unwrap_or("") {
        "init"=>{require(!cfg!(feature="native-resident-paid-look-v1"),"update-only build: no new births")?;init(&ctx)},
        "status"=>Resident::load(&ctx)?.summary(&ctx),
        "bridge-preview"=>parent_bridge::preview(&ctx),
        mode@("bridge"|"bridge-crash")=>{
            let expected=num(2)?;
            let crash=if mode=="bridge-crash"{let point=args.get(3).ok_or(usage)?.clone();
                require(["upgrade_after_begin","upgrade_after_prepare"].contains(&point.as_str()),"bridge crash point")?;
                Some((expected,point))}else{None};
            parent_bridge::begin(&ctx,expected,&crash)
        },
        mode@("budget-codec-export"|"budget-codec-load")=>{
            let resident=Resident::load(&ctx)?;
            budget_codec_qualification::run(&ctx,&resident.image,mode=="budget-codec-export")
        },
        "budget-preview"=>{
            let r=Resident::load(&ctx)?;let original=r.image.encode()?;
            let next=budgeted_image(&ctx,&r.image)?;next.verify_history(&ctx)?;
            require(r.image.encode()?==original,"action budget preview changed original")?;
            Ok(json!({"status":"BUDGET_PREVIEW_PASS","before":r.summary(&ctx)?,"policy":next.budget_policy,
                "body_unchanged":next.body_sha256==r.image.body_sha256,"native_calls":0,"new_births":0,"commits":0}))
        },
        mode@("budget-upgrade"|"budget-upgrade-crash")=>{
            let expected=num(2)?;
            let crash=if mode=="budget-upgrade-crash"{let point=args.get(3).ok_or(usage)?.clone();
                require(["upgrade_after_begin","upgrade_after_prepare"].contains(&point.as_str()),"action budget crash point")?;Some((expected,point))}else{None};
            Resident::load(&ctx)?.budget_upgrade(&ctx,expected,&crash)
        },
        "tariff-preview"=>{
            let resident=Resident::load(&ctx)?;let original=resident.image.encode()?;
            let candidate=tariff_image(&ctx,&resident.image)?;candidate.verify_history(&ctx)?;
            let mut bad=Image::decode(&ctx,&candidate.encode()?)?;
            bad.tariff_change.as_mut().ok_or("change")?.previous_history[0]^=1;
            let reason=bad.verify_history(&ctx).err().ok_or("changed tariff boundary accepted")?;
            require(reason=="tariff boundary differs from history","unrelated tariff fixture refusal")?;
            require(resident.image.encode()?==original,"preview changed image")?;
            Ok(json!({"status":"TARIFF_PREVIEW_PASS","before":resident.summary(&ctx)?,"change":candidate.tariff_change,
                "history_corruption_refusal":reason,"body_unchanged":candidate.body_sha256==resident.image.body_sha256,
                "native_cycles":0,"new_births":0,"commits":0}))
        },
        mode@("tariff-upgrade"|"tariff-upgrade-crash")=>{
            let expected=num(2)?;
            let crash=if mode=="tariff-upgrade-crash"{let point=args.get(3).ok_or(usage)?.clone();
                require(["upgrade_after_begin","upgrade_after_prepare"].contains(&point.as_str()),"tariff crash point")?;Some((expected,point))}else{None};
            Resident::load(&ctx)?.tariff_upgrade(&ctx,expected,&crash)
        },
        "niche-preview"=>{
            require(cfg!(feature="native-resident-niche-v1"),"niche feature required")?;
            let resident=Resident::load(&ctx)?;let original=resident.image.encode()?;
            let candidate=niched_image(&ctx,&resident.image)?;candidate.verify_history(&ctx)?;
            let mut value=serde_json::to_value(&candidate).map_err(|e|e.to_string())?;
            let beliefs=value.pointer_mut("/niche/b/controller/LearningLfp/b").and_then(Value::as_array_mut).ok_or("B belief fixture")?;
            require(beliefs.first()==Some(&json!(0.5_f64.to_bits())),"initial belief fixture")?;
            beliefs[0]=json!(0.25_f64.to_bits());
            let altered:Image=serde_json::from_value(value).map_err(|e|e.to_string())?;
            let altered=Image::decode(&ctx,&altered.encode()?)?;
            let reason=altered.verify_history(&ctx).err().ok_or("unearned belief accepted")?;
            require(reason=="fresh niche differs from activation","fixture failed for unrelated reason")?;
            require(resident.image.encode()?==original,"preview mutated original")?;
            Ok(json!({"status":"NICHE_PREVIEW_PASS","before":resident.summary(&ctx)?,"prospective_niche":candidate.niche.as_ref().map(|n|n.view()),
                "original_image_roundtrip_exact":true,"initial_state_verified":true,"structural_validation_accepts_fixture":true,
                "history_validation_rejects_fixture":reason,"native_cycles":0,"new_births":0,"commits":0}))
        },
        mode@("niche-upgrade"|"niche-upgrade-crash")=>{
            require(cfg!(feature="native-resident-niche-v1"),"niche feature required")?;
            let expected=num(2)?;
            let crash=if mode=="niche-upgrade-crash"{let point=args.get(3).ok_or(usage)?.clone();
                require(["upgrade_after_begin","upgrade_after_prepare"].contains(&point.as_str()),"niche crash point")?;Some((expected,point))}else{None};
            Resident::load(&ctx)?.niche_upgrade(&ctx,expected,&crash)
        },
        #[cfg(feature="native-resident-paid-look-v1")]
        "codec-check"=>{
            let r=Resident::load(&ctx)?;let s=r.state.as_ref().ok_or("state")?;
            let p=r.image.perception.as_ref().ok_or("activation required")?;
            checkpoint_data::DataImage::cue_fixtures(&s.world,&s.controller,s.cycle,s.dead,p.activated_after as u64+p.looks)
        },
        mode@("upgrade"|"upgrade-crash")=>{
            require(cfg!(feature="native-resident-paid-look-v1"),"paid perception feature required")?;
            let expected=num(2)?;
            let crash=if mode=="upgrade-crash" {
                let point=args.get(3).ok_or(usage)?.clone();
                require(["upgrade_after_begin","upgrade_after_prepare"].contains(&point.as_str()),"unknown upgrade crash point")?;
                Some((expected,point))
            }else{None};
            Resident::load(&ctx)?.upgrade(&ctx,expected,&crash)
        },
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
