//! RESIDENT2: private, canonical, persistent native owner with paid self-repair.
use super::*;
use native_restart_authority_v1::{Lease, MAX_PAYLOAD_BYTES};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::fs::{self,File,OpenOptions};
use std::io::{Read,Write};
use std::path::{Path,PathBuf};
#[path="resident_endpoint.rs"] mod port;
#[path="restart_wire.rs"] mod wire;
const ROOT:&str="/nonexistent/polaris-fixtures/20261028/resident2_001/native_work";
const SCHEMA:&str="resident2-owned-stakes-life-v1";
fn require(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(s.into())}}
fn digest(b:&[u8])->[u8;32]{Sha256::digest(b).into()}
fn hex(b:&[u8])->String{b.iter().map(|v|format!("{v:02x}")).collect()}
fn identity()->[u8;32]{digest(format!("{SCHEMA}|{ROOT}|one-funded-birth").as_bytes())}
fn store()->PathBuf{Path::new(ROOT).join("store")}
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
fn json_new(p:&Path,v:&Value)->Result<(),String>{write_new(p,&serde_json::to_vec_pretty(v).map_err(|e|e.to_string())?)}
fn body_path(hash:[u8;32])->PathBuf{Path::new(ROOT).join("bodies").join(format!("{}.cbor",hex(&hash)))}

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
    fn decode(b:&[u8])->Result<Self,String>{
        wire::bounded_cbor(b)?;
        let e:Self=ciborium::from_reader(b).map_err(|e|e.to_string())?;
        require(e.schema==SCHEMA&&e.identity==identity(),"resident identity/schema")?;
        e.endpoint.validate(identity(),e.generation).map_err(|e|format!("endpoint data {e:?}"))?;
        require(e.request_cost==e.endpoint.requests as f32 && e.repair_cost==e.endpoint.generation as f32*port::PRICE
            && e.received.is_finite()&&e.received>=0.0,"cumulative ledger")?;
        Ok(e)
    }
    fn verify_history(&self)->Result<(),String>{
        let mut previous=digest(b"RESIDENT2 birth: ATP60 reserve100");
        let(mut requests,mut repair,mut received)=(0.0,0.0,0.0);
        for cycle in 1..=self.cycle {
            let b=read(&Path::new(ROOT).join(format!("events/{cycle:08}.json")),1024*1024)?;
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
struct State{owner:Organism,world:World,controller:Controller,cycle:usize,dead:bool}
impl State {
    fn decode(image:&Image)->Result<Self,String>{
        image.verify_history()?;
        let b=read(&body_path(image.body_sha256),128*1024*1024)?;
        require(b.len()==image.body_bytes&&digest(&b)==image.body_sha256,"body digest/length")?;
        let(owner,world,controller,cycle,dead)=checkpoint_body::restore_parts(&b)?;
        require(cycle==image.cycle&&owner.metabolism.atp==60.0-cycle as f32-image.request_cost-image.repair_cost+image.received,
            "owner/history energy balance")?;
        require(controller.learning_state().ok_or("T missing")?.updates==image.endpoint.requests,"request/experience count")?;
        Ok(Self{owner,world,controller,cycle,dead})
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
struct Resident{lease:Lease,image:Image,state:Option<State>,poisoned:bool}
impl Resident {
    fn load()->Result<Self,String>{
        let mut lease=Lease::open_existing(&store(),identity()).map_err(|e|format!("open: {e}"))?;
        let image=Image::decode(&lease.payload().map_err(|e|e.to_string())?)?;
        let state=State::decode(&image)?;
        Ok(Self{lease,image,state:Some(state),poisoned:false})
    }
    fn enter(&mut self,expected:usize)->Result<Value,String>{
        require(self.image.cycle==expected,"stale expected cycle")?;
        require(!self.state.as_ref().ok_or("state")?.dead,"dead history cannot be restarted")?;
        let before=self.summary()?;let old=self.image.endpoint.token().ok();
        self.image.generation=self.image.generation.checked_add(1).ok_or("epoch overflow")?;
        self.image.endpoint.enter_epoch(self.image.generation).map_err(|e|format!("epoch: {e:?}"))?;
        if let Some(t)=old {require(self.image.endpoint.check(t)==Err(port::Error::Revoked),"old process token accepted")?;}
        let h=self.lease.head();let op=h.last_operation.checked_add(1).ok_or("op overflow")?;
        self.lease.begin(h.revision,op).map_err(|e|e.to_string())?;
        self.lease.publish(op,&self.image.encode()?).map_err(|e|e.to_string())?;
        let entry=json!({"before":before,"after":self.summary()?,"native_calls":0,"new_births":0,
            "old_process_token_revoked":old.is_some(),"body_unchanged":true});
        json_new(&Path::new(ROOT).join(format!("entry_{:08}.json",self.image.generation)),&entry)?;Ok(entry)
    }
    fn summary(&self)->Result<Value,String>{
        let s=self.state.as_ref().ok_or("state consumed; fail closed")?;
        Ok(json!({"identity":hex(&identity()),"cycle":s.cycle,"generation":self.image.generation,
            "revision":self.lease.head().revision,"dead":s.dead,"atp":s.owner.metabolism.atp,
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "reserve":s.world.reserve,"world_draws":s.world.draws,"body_sha256":hex(&self.image.body_sha256),
            "body_bytes":self.image.body_bytes,"history_sha256":hex(&self.image.history_sha256),
            "request_cost":self.image.request_cost,"repair_cost":self.image.repair_cost,"received":self.image.received,
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "learning":s.controller.learning_state(),"endpoint":self.image.endpoint,"new_births":0}))
    }
    fn step(&mut self)->Result<Value,String>{
        require(!self.poisoned,"poisoned resident")?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead&&s.owner.stakes_cycle_guard.is_owned_ready(),"dead/not ready")?;
        // Validate before marking a new operation or changing any world/native state.
        // Pending external directives must fail here, not after their effects.
        checkpoint_body::admission(&s.owner)?;
        self.poisoned=true;
        let h=self.lease.head();let op=h.last_operation.checked_add(1).ok_or("op overflow")?;
        self.lease.begin(h.revision,op).map_err(|e|e.to_string())?;
        let mut s=self.state.take().ok_or("state consumed")?;
        s.cycle+=1;
        let rich=s.world.rich;let outcome_draw=s.world.uniform();let switch_draw=s.world.uniform();
        let atp_before=s.owner.metabolism.atp;
        s.owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"RESIDENT2".into()});
        let atp_after_native=s.owner.metabolism.atp;
        require(atp_after_native==(atp_before-1.0).max(0.0),"unexpected native ATP event; retain dirty history")?;
        let before_learning=serde_json::to_value(s.controller.learning_state()).map_err(|e|e.to_string())?;
        let reserve_before=s.world.reserve;
        let(mut action,mut request_cost,mut repair_cost,mut received)=("Idle",0.0,0.0,0.0_f32);
        let mut repair:Option<port::RepairReceipt>=None;let mut token=None;
        let generation_before=self.image.endpoint.generation;
        if s.owner.is_alive() {
            if self.image.endpoint.wants_repair(s.owner.metabolism.atp) {
                action="Repair";
                let r=self.image.endpoint.repair(s.cycle as u64,&mut s.owner.metabolism.atp,port::Cut::None)
                    .map_err(|e|format!("repair: {e:?}"))?;
                repair_cost=r.paid;repair=Some(r);
            } else if !self.image.endpoint.damaged && s.controller.decide(s.cycle)
                && s.owner.metabolism.atp-COST>=MIN_POST_ATTEMPT {
                action="Request";
                let t=self.image.endpoint.token().map_err(|e|format!("token: {e:?}"))?;
                self.image.endpoint.begin_request(t,s.cycle as u64).map_err(|e|format!("dispatch: {e:?}"))?;
                token=Some(t);s.owner.metabolism.drain(COST);request_cost=COST;
                let p=if rich{s.world.config.p_rich}else{s.world.config.p_poor};
                if outcome_draw<p&&s.world.reserve>0.0 {
                    received=s.world.reserve.min(PORTION);s.world.reserve-=received;s.owner.metabolism.recharge(received);
                }
                // Delivery and learning are inside the same dirty transaction. A crash
                // before publication cannot turn this genuine receipt into a new sample.
                s.controller.observe(s.cycle,received);
                self.image.endpoint.finish_request(s.cycle as u64).map_err(|e|format!("complete: {e:?}"))?;
            }
        }
        let after_learning=serde_json::to_value(s.controller.learning_state()).map_err(|e|e.to_string())?;
        if action=="Repair" {require(before_learning==after_learning,"repair changed Request experience")?;}
        let reserve_after_effect=s.world.reserve;
        s.world.reserve=(s.world.reserve+s.world.config.regen).min(s.world.config.reserve_max);
        if switch_draw<1.0/s.world.config.mean_dwell{s.world.rich=!rich;}
        s.dead=!s.owner.is_alive();
        let event=json!({"cycle":s.cycle,"identity":hex(&identity()),"epoch":self.image.generation,
            "operation":op,"previous_sha256":hex(&self.image.history_sha256),"action":action,
            "atp_before_native":atp_before,"atp_after_native":atp_after_native,"atp_after_effect":s.owner.metabolism.atp,
            "base_cost":atp_before-atp_after_native,"request_cost":request_cost,"repair_cost":repair_cost,"received":received,
            "reserve_before":reserve_before,"reserve_after_effect":reserve_after_effect,"reserve_after_regen":s.world.reserve,
            "rich":rich,"outcome_draw":outcome_draw,"switch_draw":switch_draw,"dead":s.dead,
            "endpoint_generation_before":generation_before,"endpoint_after":self.image.endpoint,"token":token,"repair":repair,
            "learning_before":before_learning,"learning_after":after_learning,"decision":s.controller.learning_decision(s.cycle),
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner)});
        let audit=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
        write_new(&Path::new(ROOT).join(format!("events/{:08}.json",s.cycle)),&audit)?;
        // The immutable event is actual-effect evidence, not permission to replay.
        let body=s.encode()?;let body_hash=digest(&body);
        write_new(&body_path(body_hash),&body)?;
        self.image.cycle=s.cycle;self.image.body_sha256=body_hash;self.image.body_bytes=body.len();
        self.image.history_sha256=digest(&audit);self.image.request_cost+=request_cost;
        self.image.repair_cost+=repair_cost;self.image.received+=received;
        self.image.endpoint.validate(identity(),self.image.generation).map_err(|e|format!("endpoint boundary: {e:?}"))?;
        require(s.owner.metabolism.atp==60.0-s.cycle as f32-self.image.request_cost-self.image.repair_cost+self.image.received,"energy ledger")?;
        self.lease.publish(op,&self.image.encode()?).map_err(|e|e.to_string())?;
        self.state=Some(s);self.poisoned=false;Ok(event)
    }
}
fn profile_summary(owner:&Organism)->Value {
    json!({"force_hap_once":owner.force_hap_once,"forced_d_model_target":owner.forced_d_model_target,
        "force_rtl_test":owner.force_rtl_test,"probabilistic_state_present":owner.probabilistic_state.is_some(),
        "world_surface_present":owner.world_surface.is_some(),"drive_reward_coupling":owner.drive_reward_coupling})
}
// Fixed historical data-only rejection probe. No Lease, live owner or imported
// action authority escapes; this is never a resume path for RESIDENT1.
fn legacy_profile_check()->Result<Value,String>{
    const HASH:&str="abb7cbbe19d926594d8036f9c55ebe416d9c48f70ff7a0e893da9fc74d6fb860";
    let p=Path::new("/nonexistent/polaris-fixtures/20261028/resident1_001/native_work/bodies")
        .join(format!("{HASH}.cbor"));
    let bytes=read(&p,128*1024*1024)?;
    require(hex(&digest(&bytes))==HASH,"legacy qualification body pin")?;
    let rejection=match checkpoint_body::restore_parts(&bytes) {
        Ok(_)=>return Err("legacy external directive unexpectedly admitted".into()),
        Err(reason)=>reason,
    };
    require(rejection=="external architect directives require a separate execution profile",
        "legacy qualification failed for a different reason")?;
    Ok(json!({"status":"LEGACY_DIRECTIVE_REJECTED","body_cycle":100,"body_sha256":HASH,
        "reason":rejection,"new_births":0,"native_calls":0,"action_authority_granted":false}))
}
fn init()->Result<Value,String>{
    require(!store().exists(),"namespace already exists; no replacement birth")?;
    json_new(&Path::new(ROOT).join("BIRTH_START.json"),&json!({"new_owners":1,"funded_atp":60,
        "initial_world_reserve":100,"world_seed":"5245534944454e31","native_seed":"52455349444e4131",
        "exploration_seed":"5245534944455831","seed_replacement":false,"old_LIVE001_untouched":true,"old_RESIDENT1_untouched":true,
        "version":"RESIDENT2","purpose":"engineering qualification of repaired profile",
        "fresh_external_directives":false}))?;
    for n in ["bodies","events"]{fs::create_dir(Path::new(ROOT).join(n)).map_err(|e|e.to_string())?;}
    let mut owner=Organism::new(1024,4,60.0,1500.0);
    // A fresh resident has no external architect growth/RTL command pending.
    // Only fresh construction sets these defaults; loading never clears them.
    owner.force_hap_once=false;
    owner.forced_d_model_target=None;
    owner.force_rtl_test=false;
    require(owner.init_field_heart_if_needed()&&owner.init_active_inference_if_needed(),"birth field/AIF")?;
    let config=StakesWorldConfig{seed:0x5245534944454e31,p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:3.0};
    let session=StakesLifeSession::attach_continuity(&mut owner,config,
        StakesPolicy::TemporalProbe{learn:true,exploration_seed:0x5245534944455831},0x52455349444e4131)
        .map_err(|e|format!("birth attach {e:?}"))?;
    let body=checkpoint_body::encode_session(&session)?;let hash=digest(&body);write_new(&body_path(hash),&body)?;
    let image=Image{schema:SCHEMA.into(),identity:identity(),generation:0,cycle:0,body_sha256:hash,body_bytes:body.len(),
        history_sha256:digest(b"RESIDENT2 birth: ATP60 reserve100"),endpoint:port::Endpoint::new(identity()),
        request_cost:0.0,received:0.0,repair_cost:0.0};
    let lease=Lease::bootstrap(&store(),identity(),&image.encode()?).map_err(|e|e.to_string())?;
    let result=json!({"status":"RESIDENT_BORN","new_births":1,"cycle":0,"atp":60,"revision":lease.head().revision,"body_sha256":hex(&hash)});
    json_new(&Path::new(ROOT).join("BIRTH_DONE.json"),&result)?;Ok(result)
}
/// Only canonical CLI operations are public; no owner/token/data import API.
pub fn resident_cli(mode:&str,expected:usize,count:usize)->Result<Value,String>{
    require(fs::canonicalize(ROOT).map_err(|e|e.to_string())?==Path::new(ROOT),"canonical root")?;
    match mode {
        "legacy-profile-check"=>legacy_profile_check(),
        "init"=>init(),
        "status"=>Resident::load()?.summary(),
        "run"=>{
            require((1..=128).contains(&count),"run count outside1..128")?;
            let mut resident=Resident::load()?;let entry=resident.enter(expected)?;
            let lock=std::process::Command::new(std::env::current_exe().map_err(|e|e.to_string())?).arg("status").output().map_err(|e|e.to_string())?;
            require(!lock.status.success()&&String::from_utf8_lossy(&lock.stderr).contains("Locked"),"second process exclusion")?;
            let mut executed=0;
            for _ in 0..count {
                if resident.state.as_ref().ok_or("state")?.dead{break;}
                let event=resident.step()?;println!("{}",json!({"event":event}));executed+=1;
            }
            let out=json!({"status":"RESIDENT_SAVED","entry":entry,"after":resident.summary()?,"native_cycles":executed,
                "new_births":0,"second_process_locked":true});
            json_new(&Path::new(ROOT).join(format!("exit_{:08}.json",resident.image.generation)),&out)?;Ok(out)
        },
        _=>Err("usage: resident2 init | status | run expected_cycle count".into()),
    }
}
