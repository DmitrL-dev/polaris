//! Inert native niche extension. Loading it never acquires a Lease or executes an action.
//! Kept outside the legacy body codec so its A-world/controller prefix remains untouched.
use super::{checkpoint_data::DataImage,Controller,World,StakesWorldConfig,resident_lfp_learner};
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use serde::{Serialize,Deserialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
#[path="niche_endpoint.rs"] mod endpoint;
#[path="niche_search.rs"] mod search;
#[path="niche_supply.rs"] mod supply;
use crate::restart_wire as wire;
#[path="stakes_niche_actions.rs"] mod actions;
fn require(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(s.into())}}
fn seed(owner:[u8;32],stream:&[u8])->u64{
 let mut h=Sha256::new();h.update(b"NNICHE1/");h.update(stream);h.update(owner);
 let bytes=h.finalize();u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"))
}
fn config(owner:[u8;32])->StakesWorldConfig{StakesWorldConfig{
 seed:seed(owner,b"world-B"),p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:0.0}}

/// This serializable value must be pinned by the existing owner's published Image.
/// It cannot be restored into a live resident by itself.
#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NicheImage {
 version:u8,activated_after:usize,previous_body:[u8;32],previous_history:[u8;32],
 supply:supply::Supply,b:DataImage,discovery:search::Discovery,
 b_looks:u64,search_cost:f32,request_cost:f32,repair_cost:f32,
 selected:u8,moves:u64,move_cost:f32,received:f32,forecast_passes:u64,
}
impl NicheImage {
 pub fn activate(owner:[u8;32],epoch:u64,cycle:usize,a:f32,body:[u8;32],history:[u8;32])->Result<Self,String>{
  require(cycle>0&&a.is_finite()&&(0.0..=100.0).contains(&a)&&a.fract()==0.0,"activation boundary")?;
  // Fresh environment stream only. No Organism, ATP, endpoint or initial resource grant.
  let cfg=config(owner);
  let mut world=World{config:cfg,rng:ChaCha12Rng::seed_from_u64(cfg.seed),rich:false,reserve:0.0,draws:0};
  world.rich=world.uniform()<0.5;
  let mut learner=resident_lfp_learner::LfpController::new(0.003,0.8,seed(owner,b"cue-B"));
  learner.reserve=0.0;
  let b=DataImage::capture_lfp_cues(&world,&Controller::LearningLfp(Box::new(learner)),0,false,Some(0))?;
  let out=Self{version:1,activated_after:cycle,previous_body:body,previous_history:history,
   supply:supply::Supply::admit(a as u64,100,cycle as u64).map_err(str::to_string)?,b,
   discovery:search::Discovery::new(owner,epoch),b_looks:0,search_cost:0.0,request_cost:0.0,repair_cost:0.0,
   selected:0,moves:0,move_cost:0.0,received:0.0,forecast_passes:0};
  out.validate(owner,epoch,cycle,a)?;Ok(out)
 }
 pub fn validate(&self,owner:[u8;32],epoch:u64,cycle:usize,a:f32)->Result<(),String>{
  require(self.version==1&&self.activated_after>0&&cycle>=self.activated_after,"niche version/clock")?;
  self.supply.validate(cycle as u64,self.activated_after as u64).map_err(str::to_string)?;
  require(a.is_finite()&&a==self.supply.a as f32,"A reserve differs from shared ledger")?;
  self.discovery.validate(owner,epoch).map_err(|e|format!("discovery {e:?}"))?;
  let (_,_,_,opened)=self.discovery.accounting();
  require(!self.discovery.pending()&&self.selected<=1&&(self.selected==0||opened)
   &&self.moves<=(cycle-self.activated_after) as u64&&self.move_cost==self.moves as f32
   &&self.received.is_finite()&&self.received>=0.0
   &&self.forecast_passes%super::paid_perception::FORECAST_PASSES==0
   &&self.forecast_passes/super::paid_perception::FORECAST_PASSES<=(cycle-self.activated_after) as u64,
   "published niche action/cognition counters")?;
  let(world,controller,age,dead)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
  require(age==cycle-self.activated_after&&!dead&&world.config==config(owner)
   &&world.reserve==self.supply.b as f32,"B world/age/ledger")?;
  let learner=match controller{Controller::LearningLfp(l)=>l,_=>return Err("B learner type".into())};
  let(paid,requests,repairs,_)=self.discovery.accounting();
  require(learner.eps==0.003&&learner.cue_q==0.8&&learner.cue_seed==seed(owner,b"cue-B")
   &&learner.updates==requests&&self.search_cost==paid&&self.request_cost==requests as f32
   &&self.repair_cost==repairs as f32*endpoint::PRICE,"B experience/cost ledger")?;
  Ok(())
 }
 /// No-action environment transition for the future native adapter. A draws/learner
 /// stay in the legacy body; B consumes two draws on EVERY tick, even undiscovered.
 /// No hidden-mode/outcome value is returned to a policy.
 pub fn advance_unacted(&mut self,owner:[u8;32],epoch:u64,next:usize,a_after_effect:f32)->Result<f32,String>{
  let previous=next.checked_sub(1).ok_or("zero next cycle")?;
  self.validate(owner,epoch,previous,self.supply.a as f32)?;
  require(a_after_effect.is_finite()&&a_after_effect.fract()==0.0&&a_after_effect>=0.0
   &&a_after_effect<=self.supply.a as f32,"A effect must remove existing resource")?;
  let(mut world,controller,age,_)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
  let old=world.rich;let _outcome=world.uniform();let switch=world.uniform();
  if switch<1.0/world.config.mean_dwell{world.rich=!old;}
  // Inert accounting copy; no endpoint or owner authority is cloned.
  let mut supply=self.supply.clone();
  supply.withdraw(0,supply.a-a_after_effect as u64).map_err(str::to_string)?;
  supply.advance(next as u64,3).map_err(str::to_string)?;
  supply.validate(next as u64,self.activated_after as u64).map_err(str::to_string)?;
  world.reserve=supply.b as f32;
  let b=DataImage::capture_lfp_cues(&world,&controller,age+1,false,Some(self.b_looks))?;
  self.supply=supply;self.b=b;Ok(self.supply.a as f32)
 }
 pub fn encode(&self)->Result<Vec<u8>,String>{crate::bounded_cbor::encode_raw(self,1024*1024).map_err(|e|e.to_string())}
 pub fn decode(bytes:&[u8],owner:[u8;32],epoch:u64,cycle:usize,a:f32)->Result<Self,String>{
  require(bytes.len()<=1024*1024,"niche byte cap")?;
  wire::bounded_cbor(bytes)?;
  let image:Self=ciborium::from_reader(bytes).map_err(|e|format!("niche CBOR: {e}"))?;
  image.validate(owner,epoch,cycle,a)?;require(image.encode()?==bytes,"niche canonical encoding")?;Ok(image)
 }
}

/// Component runner linked against actual core modules. It creates inert test-world data
/// only; no canonical path, owner constructor, Lease or native run_cycle is called.
#[cfg(feature = "native-resident-niche-v1")]
pub fn niche_state_qualification()->Result<Value,String>{
 let owner=[0x4e;32];let mut n=NicheImage::activate(owner,14,66,100.,[1;32],[2;32])?;
 let initial=n.encode()?;
 require(n.supply.b==0&&n.discovery.accounting()==(0.,0,0,false),"free discovery/resource")?;
 require(NicheImage::decode(&initial,[0;32],14,66,100.).is_err(),"wrong owner accepted")?;
 require(NicheImage::decode(&initial,owner,15,66,100.).is_err(),"wrong epoch accepted")?;
 require(NicheImage::decode(&initial,owner,14,67,100.).is_err(),"wrong cycle accepted")?;
 let mut restarts=0;
 for cycle in 67..=74 {
  let a_before=n.supply.a as f32;
  let a_after=if cycle==69{a_before-10.0}else{a_before};
  let before=n.encode()?;
  let mut resumed=NicheImage::decode(&before,owner,14,cycle-1,a_before)?;
  n.advance_unacted(owner,14,cycle,a_after)?;
  resumed.advance_unacted(owner,14,cycle,a_after)?;
  require(n.encode()?==resumed.encode()?,"post-restart B RNG/state differs")?;restarts+=1;
 }
 require(n.supply.a==100&&n.supply.b==14&&n.supply.inflow==24&&n.supply.taken==10,"shared supply arithmetic")?;
 let good=n.encode()?;
 for wrong in [74,76]{
  require(n.advance_unacted(owner,14,wrong,100.).is_err(),"stale/skipped tick accepted")?;
  require(n.encode()?==good,"rejected tick mutated state")?;
 }
 let mut changed=serde_json::to_value(&n).map_err(|e|e.to_string())?;
 changed["supply"]["b"]=json!(15);
 let bad: NicheImage=serde_json::from_value(changed).map_err(|e|e.to_string())?;
 require(bad.validate(owner,14,74,100.).is_err(),"forged resource accepted")?;
 let mut changed=serde_json::to_value(&n).map_err(|e|e.to_string())?;
 changed["b"]["world"]["rng"]["word_position"][0]=json!(999);
 let bad:NicheImage=serde_json::from_value(changed).map_err(|e|e.to_string())?;
 require(bad.validate(owner,14,74,100.).is_err(),"wrong RNG position accepted")?;
 let mut changed=serde_json::to_value(&n).map_err(|e|e.to_string())?;
 changed["request_cost"]=json!(1.0);
 let bad:NicheImage=serde_json::from_value(changed).map_err(|e|e.to_string())?;
 require(bad.validate(owner,14,74,100.).is_err(),"invented Request accepted")?;
 require(NicheImage::decode(&good[..good.len()-1],owner,14,74,100.).is_err(),"truncated CBOR accepted")?;
 require(n.encode()?==good,"checks mutated good state")?;
 Ok(json!({"status":"NICHE_STATE_COMPONENT_PASS","roundtrip_continuations":restarts,
  "negative_controls":9,"b_initial_resource":0,"a_final":100,"b_final":14,"inflow":24,
  "taken":10,"native_calls":0,"organism_births":0,"native_integration":"NOT_RUN",
  "scope":"actual core DataImage + CBOR + B RNG and shared supply; no canonical owner"}))
}
