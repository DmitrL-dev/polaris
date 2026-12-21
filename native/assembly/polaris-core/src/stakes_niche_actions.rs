//! Source-specific paid effects. The caller must already hold the canonical Lease.
//! No public action import or owner constructor is provided here.
use super::*;
use super::super::{compute_units::Work,paid_perception,paid_perception_ledger::{Event,LOOK_PRICE_TICKS},
 resident_learner::LearnAct};

pub(crate) struct Tick {
 pub action:&'static str,pub source:u8,pub received:f32,pub request_cost:f32,pub repair_cost:f32,
 pub search_cost:f32,pub move_cost:f32,pub compute_cost:f32,pub work:Work,
 pub look_cost:f32,pub metadata:Value,
 world:World,controller:Controller,age:usize,
}
impl NicheImage {
 pub fn a_reserve(&self)->f32{self.supply.a as f32}
 pub fn activation(&self)->(usize,[u8;32],[u8;32]){(self.activated_after,self.previous_body,self.previous_history)}
 pub fn extra_cost(&self)->f32{self.search_cost+self.move_cost}
 pub fn b_costs(&self)->(f32,f32,f32){(self.request_cost,self.repair_cost,self.received)}
 pub fn look_cost(&self)->Result<f32,String>{Work{decision:self.b_looks,..Work::default()}.price(LOOK_PRICE_TICKS)}
 pub fn forecast_passes(&self)->u64{self.forecast_passes}
 pub fn forecast_cost(&self,tariff:u32)->Result<f32,String>{Work{decision:self.forecast_passes,..Work::default()}.price(tariff)}
 pub fn enter_epoch(&mut self,next:u64)->Result<(),String>{self.discovery.enter_epoch(next).map_err(|e|format!("B epoch {e:?}"))}

 /// Full reserve for the next one/two ticks, before any hoped-for reward. Both
 /// heads may buy Look; 20 law passes/head/tick bounds fresh cognition. B may
 /// additionally need to catch up its previously dormant clock after Search.
 fn reserve(fixed:f32,ticks:u64,lag:u64,tariff:u32)->Result<f32,String>{
  let passes=ticks.checked_mul(40).and_then(|x|x.checked_add(lag)).ok_or("reserve overflow")?;
  Ok(fixed+ticks as f32+Work{decision:passes,..Work::default()}.price(tariff)?)
 }
 #[cfg(test)]
 pub fn begin(&mut self,owner:[u8;32],epoch:u64,cycle:usize,atp:&mut f32,tariff:u32,
  a_action:LearnAct,a_gain:f64,a_updates:u64,a_damaged:bool,a_available:bool)->Result<Tick,String>{
  self.begin_with_budget(owner,epoch,cycle,atp,tariff,a_action,a_gain,a_updates,a_damaged,a_available,false)
 }
 /// Mandatory B preparation/forecast/decision plus the shared choice, before A spends on Look.
 pub fn mandatory_after_a_ticks(&self,tariff:u32)->Result<u64,String>{
  let mut ticks=u64::from(tariff); // one shared choice pass
  if self.discovery.accounting().3 {
   let(_,controller,age,_)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
   let learner=match &controller{Controller::LearningLfp(c)=>c,_=>return Err("B learner".into())};
   ticks=ticks.checked_add(paid_perception::mandatory_compute_ticks(learner,age.checked_add(1).ok_or("B age overflow")?,tariff)?)
    .ok_or("remaining source budget overflow")?;
  }
  Ok(ticks)
 }
 pub fn begin_with_budget(&mut self,owner:[u8;32],epoch:u64,cycle:usize,atp:&mut f32,tariff:u32,
  a_action:LearnAct,a_gain:f64,a_updates:u64,a_damaged:bool,a_available:bool,protected:bool)->Result<Tick,String>{
  let previous=cycle.checked_sub(1).ok_or("zero tick")?;
  self.validate(owner,epoch,previous,self.a_reserve())?;
  require(atp.is_finite()&&*atp>=0.0&&a_gain.is_finite(),"niche input")?;
  let(mut world,mut controller,age,_)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
  let rich=world.rich;let draw=world.uniform();let switch=world.uniform();
  if switch<1.0/world.config.mean_dwell{world.rich=!rich;}
  let opened=self.discovery.accounting().3;
  let mut event=Event::inactive();let(mut cue,mut cue_draw)=(None,None);
  let(mut work,mut compute,mut b_gain,mut b_action)=(Work::default(),0.0,0.0,LearnAct::Idle);
  let b_damaged=if opened{self.discovery.endpoint().map_err(|e|format!("B endpoint {e:?}"))?.damaged}else{false};
  if opened&&*atp>0.0 {
   let learner=match &mut controller{Controller::LearningLfp(c)=>c,_=>return Err("B learner".into())};
   let out=if protected {
    paid_perception::step_with_income_contract(learner,age+1,atp,b_damaged,tariff,LOOK_PRICE_TICKS,
     Some(self.supply.b as f64),paid_perception::IncomeContract::NresRequestOnlyV1{mandatory_after_ticks:u64::from(tariff)},||rich)?
   }else{paid_perception::step_with_reserve(learner,age+1,atp,b_damaged,tariff,LOOK_PRICE_TICKS,
    Some(self.supply.b as f64),||rich)?};
   compute=out.compute_ticks as f32/2048.0;work=out.work;b_action=out.action;
   b_gain=learner.last_decision.as_ref().filter(|d|d.cycle==age+1).map_or(0.0,|d|d.gain);
   cue=out.cue;cue_draw=out.cue_draw;event=Event::from_outcome(&out);
   self.b_looks+=u64::from(cue.is_some());self.forecast_passes+=out.forecast_passes;
  }
  let(mut action,mut source)=("Idle",self.selected);
  let(mut request_cost,mut repair_cost,mut received,mut search_cost,mut move_cost)=(0.,0.,0.,0.,0.);
  let mut receipt=Value::Null;
  let choice=Work{decision:1,..Work::default()};let choice_price=choice.price(tariff)?;
  let choice_paid=a_available&&*atp>=choice_price&&*atp>0.0;
  if choice_paid {
   *atp-=choice_price;compute+=choice_price;work=work.add(choice);
   if !opened&&a_action==LearnAct::Idle&&a_gain<=2.0&&a_updates>=4
      &&*atp>=Self::reserve(7.0,2,age as u64+1,tariff)? {
    let r=self.discovery.search(cycle as u64,atp,search::Cut::None).map_err(|e|format!("Search {e:?}"))?;
    receipt=serde_json::to_value(r).map_err(|e|e.to_string())?;
    search_cost=2.0;self.search_cost+=search_cost;action="Search";source=1;
   }else{
    let (current,other,dest_damaged)=if self.selected==0{(a_gain,b_gain,b_damaged)}else{(b_gain,a_gain,a_damaged)};
    let reserve=if dest_damaged{Self::reserve(7.0,2,0,tariff)?}else{Self::reserve(4.0,1,0,tariff)?};
    if opened&&other>2.0&&other>current+1.0&&*atp>=reserve {
     *atp-=1.0;self.moves+=1;self.move_cost+=1.0;self.selected=1-self.selected;
     move_cost=1.0;action="Move";source=self.selected;
    }else{
     let selected_action=if self.selected==0{a_action}else{b_action};
     action=match selected_action{
      LearnAct::Request if *atp>=2.0=>"Request",
      LearnAct::Repair if *atp>=5.0=>"Repair",
      _=>"Idle"
     };
     if self.selected==1&&action=="Request"{
      let e=self.discovery.endpoint().map_err(|e|format!("B endpoint {e:?}"))?;
      let token=e.token().map_err(|e|format!("B token {e:?}"))?;
      e.begin_request(token,cycle as u64).map_err(|e|format!("B dispatch {e:?}"))?;
      *atp-=1.0;request_cost=1.0;
      if draw<if rich{world.config.p_rich}else{world.config.p_poor}{
       received=self.supply.withdraw(1,10).map_err(str::to_string)? as f32;
      }
      world.reserve=self.supply.b as f32;
      controller.observe(age+1,received);
      e.finish_request(cycle as u64).map_err(|e|format!("B completion {e:?}"))?;
      self.request_cost+=request_cost;self.received+=received;
      receipt=json!({"token":token,"received":received,"request_id":cycle});
     }else if self.selected==1&&action=="Repair"{
      let r=self.discovery.endpoint().map_err(|e|format!("B endpoint {e:?}"))?
       .repair(cycle as u64,atp,endpoint::Cut::None).map_err(|e|format!("B repair {e:?}"))?;
      repair_cost=r.paid;self.repair_cost+=repair_cost;receipt=serde_json::to_value(r).map_err(|e|e.to_string())?;
     }
    }
   }
  }
  let look_cost=event.look_cost()?;
  let metadata=json!({"action":action,"source":source,"selected_after":self.selected,
   "perception":event,"cue":cue,"cue_draw":cue_draw,"work":work,"compute_cost":compute,
   "choice_paid":choice_paid,"choice_passes":u64::from(choice_paid),"a_available":a_available,"a_gain":a_gain,"b_gain":b_gain,
   "search_cost":search_cost,"move_cost":move_cost,"request_cost":request_cost,"repair_cost":repair_cost,
   "received":received,"receipt":receipt,"rich":rich,"outcome_draw":draw,"switch_draw":switch});
  Ok(Tick{action,source,received,request_cost,repair_cost,search_cost,move_cost,compute_cost:compute,work,
   look_cost,metadata,world,controller,age:age+1})
 }
 pub fn finish(&mut self,owner:[u8;32],epoch:u64,cycle:usize,mut tick:Tick,a_after_effect:f32)->Result<Value,String>{
  require(a_after_effect.is_finite()&&a_after_effect>=0.0&&a_after_effect.fract()==0.0
   &&a_after_effect<=self.supply.a as f32,"A withdrawal ledger")?;
  self.supply.withdraw(0,self.supply.a-a_after_effect as u64).map_err(str::to_string)?;
  self.supply.advance(cycle as u64,3).map_err(str::to_string)?;
  tick.world.reserve=self.supply.b as f32;
  self.b=DataImage::capture_lfp_cues(&tick.world,&tick.controller,tick.age,false,Some(self.b_looks))?;
  self.validate(owner,epoch,cycle,self.a_reserve())?;Ok(tick.metadata)
 }
 pub fn view(&self)->Value{json!({"version":self.version,"activated_after":self.activated_after,
  "age":self.supply.tick-self.activated_after as u64,"selected":self.selected,"opened":self.discovery.accounting().3,
  "reserve_a":self.supply.a,"reserve_b":self.supply.b,"inflow":self.supply.inflow,"taken":self.supply.taken,"spill":self.supply.spill,
  "search_cost":self.search_cost,"moves":self.moves,"move_cost":self.move_cost,"request_cost":self.request_cost,
  "repair_cost":self.repair_cost,"received":self.received,"looks":self.b_looks,"forecast_passes":self.forecast_passes})}
 pub fn same_data_ignoring_epoch(&self,other:&Self)->Result<bool,String>{
  let normalize=|s:&Self|->Result<Value,String>{
   let mut v=serde_json::to_value(s).map_err(|e|e.to_string())?;
   v["discovery"]["epoch"]=json!(0);
   if !v["discovery"]["endpoint"].is_null(){v["discovery"]["endpoint"]["epoch"]=json!(0);}
   Ok(v)
  };
  Ok(normalize(self)?==normalize(other)?)
 }
 pub fn inactive_event(&self)->Result<Value,String>{
  let(mut w,_,_,_)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
  let rich=w.rich;let draw=w.uniform();let switch=w.uniform();
  Ok(json!({"action":"Idle","source":self.selected,"selected_after":self.selected,"perception":Event::inactive(),
   "cue":null,"cue_draw":null,"work":Work::default(),"a_work":Work::default(),"compute_cost":0.0,
   "choice_paid":false,"choice_passes":0,"a_available":false,"a_gain":0.0,"b_gain":0.0,
   "search_cost":0.0,"move_cost":0.0,"request_cost":0.0,"repair_cost":0.0,"received":0.0,
   "receipt":null,"rich":rich,"outcome_draw":draw,"switch_draw":switch}))
 }
 pub fn check_transition(&self,before:&Self,event:&Value)->Result<(),String>{
  let m=&event["niche_meta"];
  require(self.activation()==before.activation()&&before.supply.tick.checked_add(1)==Some(self.supply.tick),"niche continuity")?;
  require(event["action"]==m["action"]&&m["selected_after"]==self.selected,"niche action/selection")?;
  let source=m["source"].as_u64().ok_or("source")?;require(source<=1,"unknown source")?;
  let amount=|key:&str|->Result<f32,String>{let x=m[key].as_f64().ok_or("niche amount")? as f32;
   require(x.is_finite()&&x>=0.0,"niche amount range")?;Ok(x)};
  require(self.search_cost==before.search_cost+amount("search_cost")?&&self.move_cost==before.move_cost+amount("move_cost")?
   &&self.request_cost==before.request_cost+amount("request_cost")?&&self.repair_cost==before.repair_cost+amount("repair_cost")?
   &&self.received==before.received+amount("received")?,"niche cumulative action costs")?;
  let act=m["action"].as_str().ok_or("action")?;
  require(["Idle","Request","Repair","Search","Move"].contains(&act),"unknown niche action")?;
  let target=match act{"Search"=>1,"Move"=>self.selected,_=>before.selected};
  require(source==u64::from(target),"action source differs from paid routing")?;
  require(amount("search_cost")?==if act=="Search"{2.0}else{0.0}
   &&amount("move_cost")?==if act=="Move"{1.0}else{0.0},"Search/Move fixed prices")?;
  require(self.moves==before.moves+u64::from(act=="Move")
   &&self.selected==if act=="Move"{1-before.selected}else{before.selected},"source movement")?;
  if act=="Search"{require(!before.discovery.accounting().3&&self.discovery.accounting().3,"duplicate Search construction")?;}
  else{require(before.discovery.accounting().3==self.discovery.accounting().3,"unpaid discovery")?;}
  let expected_b_request=if source==1&&act=="Request"{1.0}else{0.0};
  let expected_b_repair=if source==1&&act=="Repair"{2.0}else{0.0};
  require(amount("request_cost")?==expected_b_request&&amount("repair_cost")?==expected_b_repair,"B effect prices")?;
  let received=event["received"].as_f64().ok_or("total received")? as f32;
  require(received.is_finite()&&(0.0..=10.0).contains(&received)&&received.fract()==0.0,"resource amount")?;
  if act!="Request"{require(received==0.0,"resource without Request")?;}
  let mut supply=before.supply.clone();
  let taken=supply.withdraw(source as u8,received as u64).map_err(str::to_string)?;
  require(taken==received as u64,"overspent resource")?;
  supply.advance(self.supply.tick,3).map_err(str::to_string)?;
  require(supply==self.supply,"resource ledger transition")?;
  let(mut old,_,_,_)=before.b.restore_data_lfp_cues(Some(before.b_looks))?;
  let(new,_,_,_)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
  let rich=old.rich;let draw=old.uniform();let switch=old.uniform();
  if switch<1.0/old.config.mean_dwell{old.rich=!rich;}
  require(m["rich"]==rich&&m["outcome_draw"].as_f64()==Some(draw)&&m["switch_draw"].as_f64()==Some(switch)
   &&new.rich==old.rich&&new.draws==old.draws&&new.rng.get_word_pos()==old.rng.get_word_pos(),"B environment continuation")?;
  let expected=if expected_b_request==1.0&&draw<if rich{old.config.p_rich}else{old.config.p_poor}{before.supply.b.min(10) as f32}else{0.0};
  require(amount("received")?==expected&&(source==0||received==expected),"B physical receipt")?;
  let e:Event=serde_json::from_value(m["perception"].clone()).map_err(|e|e.to_string())?;
  e.validate()?;
  require(self.b_looks==before.b_looks+u64::from(e.status==Some(paid_perception::Status::Look))
   &&self.forecast_passes==before.forecast_passes+e.forecast_passes,"B perception ledger")?;
  Ok(())
 }
}

/// Data-only qualification. Never calls begin/dispatch/observe/finish or acquires authority.
impl NicheImage {
 pub fn qualify_budget_plan(&self)->Result<Value,String>{
  let before=self.encode()?;
  let planned=self.mandatory_after_a_ticks(1)?;
  let opened=self.discovery.accounting().3;
  if !opened {
   require(planned==1&&self.encode()?==before,"closed B budget plan")?;
   return Ok(json!({"opened":false,"planned_after_a_ticks":planned,"perception_calls":0}));
  }
  let(world,mut controller,age,_)=self.b.restore_data_lfp_cues(Some(self.b_looks))?;
  let learner=match &mut controller{Controller::LearningLfp(c)=>c,_=>return Err("B learner".into())};
  let cur=learner.cur;let updates=learner.updates;let draws=learner.cue_draws;
  // Synthetic spending balance belongs only to this discarded data probe.
  let mut diagnostic_atp=100.0_f32;
  let out=paid_perception::step_with_income_contract(learner,age.checked_add(1).ok_or("age overflow")?,
   &mut diagnostic_atp,false,1,LOOK_PRICE_TICKS,Some(self.supply.b as f64),
   paid_perception::IncomeContract::NresRequestOnlyV1{mandatory_after_ticks:1},||world.rich)?;
  let cue_passes=if out.cue.is_some(){2+u64::from(learner.eps!=0.0)}else{0};
  let actual_mandatory=out.compute_ticks.checked_sub(cue_passes).ok_or("cue work larger than total")?;
  require(planned==actual_mandatory+1,"B mandatory reservation differs from metered work")?;
  require(learner.updates==updates,"data probe manufactured a receipt update")?;
  require(self.encode()?==before,"planner or probe changed source data")?;
  Ok(json!({"opened":true,"age":age,"learner_cur":cur,"planned_after_a_ticks":planned,
   "metered_mandatory_b_ticks":actual_mandatory,"shared_choice_ticks":1,"perception_calls":1,
   "probe_compute_ticks":out.compute_ticks,"probe_look_ticks":out.look_ticks,
   "probe_atp_after":diagnostic_atp,"probe_cue_draws":learner.cue_draws-draws,
   "source_data_unchanged":true,"receipt_updates":0,"authority_acquired":false}))
 }
}
