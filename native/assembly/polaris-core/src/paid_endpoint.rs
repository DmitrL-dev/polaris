//! Opt-in, component-only paid endpoint replacement. The live ResourceSession
//! is never cloned, restored or replaced. No native Organism adoption API.
//! Faults are logical call-boundary interruptions, NOT power/process durability.
use super::*;
use crate::internal_resource_choice::{Action, mechanics::{FixedRequest, TICKS_PER_ENERGY}};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature="postrepair-memory-v1")]
#[path="postrepair_memory.rs"]
pub mod postrepair_memory;

#[cfg(feature="native-repair-boundary-v1")]
#[path="native_repair_boundary.rs"]
pub mod native_repair_boundary;

#[cfg(feature="native-resource-restart-v1")]
#[path="native_restart_history_checks.rs"]
mod restart_history_checks;
/// Technical fixture qualification; no native owner or restore authority.
#[cfg(feature="native-resource-restart-v1")]
pub fn run_restart_history_checks()->Result<Value,String> {restart_history_checks::run()}

// Only the checked private repair path constructs this consumed capability.
// No public constructor, Clone, Serialize or Deserialize.
#[cfg(feature="native-repair-boundary-v1")]
pub(in crate::internal_resource_choice) struct RepairAuthorization {
    owner_key:String, world:[u8;32], custody:u64, epoch:u64,
    id:u64, old:u64, new:u64,
}
#[cfg(feature="native-repair-boundary-v1")]
impl RepairAuthorization {
    #[cfg(feature="native-owner-repair-v1")]
    pub(in crate::internal_resource_choice) fn from_native(
        permit:super::resource_owner_session::paid_repair::NativeRepairAuthorization)->Self {
        let (owner_key,world,custody,epoch,id,old,new)=permit.into_parts();
        Self {owner_key,world,custody,epoch,id,old,new}
    }
    pub(in crate::internal_resource_choice) fn into_parts(self)
        ->(String,[u8;32],u64,u64,u64,u64,u64) {
        (self.owner_key,self.world,self.custody,self.epoch,self.id,self.old,self.new)
    }
}

const PRICE: u64 = 2 * TICKS_PER_ENERGY;
const MAX_OPERATIONS: usize = 8;
const MAX_REPAIRS: usize = 8;
static NEXT_CUSTODY: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Token { owner: [u8;32], world: [u8;32], slot: u64, generation: u64, custody:u64 }
// Not Clone/Deserialize: a constructed executor exists in exactly one location.
#[derive(Debug, Serialize)]
struct Endpoint { token: Token, repair_id: Option<u64> }
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct Intent { owner: [u8;32], world: [u8;32], slot: u64, old: u64, new: u64,
    price_ticks: u64, funding: &'static str, construction: &'static str }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
enum Stage { Prepared, Paid, ConstructedInactive, Activated, DeclinedUnpaid, FailedPaid }
impl Stage { fn terminal(self)->bool { matches!(self, Self::Activated|Self::DeclinedUnpaid|Self::FailedPaid) } }
#[derive(Debug, Serialize)]
struct Repair { id: u64, intent: Intent, stage: Stage, paid_ticks: u64,
    object: Option<Endpoint>, stages: Vec<Stage>, creations: u64 }
// Separate type. No conversion to Receipt or CommittedForAif exists.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct RepairReceipt { id: u64, intent: Intent, stage: Stage, paid_ticks: u64, creations: u64 }
impl Repair { fn receipt(&self)->RepairReceipt { RepairReceipt { id:self.id,
    intent:self.intent.clone(), stage:self.stage, paid_ticks:self.paid_ticks, creations:self.creations } } }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RepairFault { None, AfterPaid, AfterConstructed, AfterActivated, FailPaid }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActionFault { None, BeforePrepare, AfterCost, AfterEffect, AfterLearner }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
enum OperationStage { AdmittedNoEffect, InFlight, Committed, Learned, Delivered, Cancelled, Uncertain }
#[derive(Serialize)]
struct Operation { id:u64, token:Token, stage:OperationStage, report:Option<Report>,
    learner_accepted:bool, delivered:bool }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault { Revoked, Pending, Duplicate, IntentConflict, Healthy, Competing,
    Capacity, InvalidIntent, Interrupted, Uncertain, Unknown, Mechanical, Learning, WrongEvidence }
type R<T> = Result<T, Fault>;
enum Evidence<'a> { Request { id:u64, token:Token, actual:&'a super::super::Receipt }, Repair(&'a RepairReceipt) }

// Continuous owner. All authority-changing methods require exclusive &mut self.
// This object and its journal must survive; there is no deserialization/import.
struct Owner {
    owner:[u8;32], world:[u8;32], custody:u64, session:ResourceSession,
    endpoint:Option<Endpoint>, damaged:Option<u64>, pending:Option<usize>,
    operations:Vec<Operation>, repairs:Vec<Repair>, repair_dissipated_ticks:u64,
    initial_total_ticks:u64, events:Vec<Value>, calls:Vec<Value>,
    operation_limit:usize, compact_trace:bool,
}
impl Owner {
    fn new(case:u8, atp:f32)->Self {
        Self::new_config(case,atp,StationaryLaw::FullPass,MAX_OPERATIONS,false)
    }
    fn new_config(case:u8,atp:f32,law:StationaryLaw,operation_limit:usize,compact_trace:bool)->Self {
        assert!(operation_limit>0 && operation_limit<=EXPERIENCE_CAPACITY);
        let owner=[case;32]; let world=[case.wrapping_add(64);32];
        let custody=NEXT_CUSTODY.fetch_update(Ordering::Relaxed,Ordering::Relaxed,|x|x.checked_add(1)).unwrap();
        let session=ResourceSession::new_component(SessionConfig { binding_id:owner, epoch:1,
            channel_seed:73, environment_seed:73, law,
            mode:EpistemicMode::Eta1, cost_bound:CostBound { max_paid_attempts:32,
                minimum_post_attempt_atp_ticks:TICKS_PER_ENERGY } },
            Metabolism::new(atp,256.0), ActiveInferenceLoop::new(8,8,4)).unwrap();
        let initial_total_ticks=ticks(atp)+session.controller.world.reserve_ticks();
        let mut result=Self { owner,world,custody,session,endpoint:Some(Endpoint { token:Token {owner,world,slot:0,generation:0,custody},
            repair_id:None }),damaged:None,pending:None,operations:Vec::with_capacity(operation_limit),
            repairs:Vec::with_capacity(MAX_REPAIRS),repair_dissipated_ticks:0,initial_total_ticks,
            events:Vec::new(), calls:Vec::new(),operation_limit,compact_trace };
        #[cfg(feature="native-repair-boundary-v1")]
        result.session.controller.bind_repair_boundary(&result.session.metabolism,
            world,custody,result.session.config.epoch).unwrap();
        result.event("initial"); result
    }
    fn token(&self)->R<Token> { self.endpoint.as_ref().map(|x|x.token).ok_or(Fault::Revoked) }
    fn factor(&self)->Value {
        let f=self.session.aif.resource_factor.as_ref().unwrap();
        json!({"wire":f,"active":f.active()})
    }
    fn state(&self)->Value {
        let c=&self.session.controller; let w=&c.world;
        let atp=ticks(self.session.metabolism.atp);
        let sum=atp+w.reserve_ticks()+w.dissipated_ticks()+self.repair_dissipated_ticks;
        let rows=if self.compact_trace {
            #[cfg(feature="postrepair-memory-v1")]
            { postrepair_memory::compact_rows(&c.rows) }
            #[cfg(not(feature="postrepair-memory-v1"))]
            { unreachable!("compact trace is opt-in only") }
        } else { serde_json::to_value(&c.rows).unwrap() };
        let mut state=json!({"owner":self.owner,"world":self.world,"custody":self.custody,"metabolism":self.session.metabolism,
            "atp_ticks":atp,"reserve_ticks":w.reserve_ticks(),"request_dissipated_ticks":w.dissipated_ticks(),
            "repair_dissipated_ticks":self.repair_dissipated_ticks,"total_ticks":sum,
            "initial_total_ticks":self.initial_total_ticks,"world_revision":w.revision(),"poison":w.poison(),
            "endpoint":self.endpoint,"damaged_generation":self.damaged,"pending":self.pending,
            "controller_pending":c.pending.is_some(),"aif_step":c.aif_step.is_some(),"retired":c.retired,
            "request_rows":rows,"policy_rng":c.rng.recipe(),"provider_rng":self.session.provider.recipe(),
            "factor":self.factor(),"operations":self.operations,"repairs":self.repairs});
        #[cfg(feature="native-repair-boundary-v1")]
        {state["boundary_debits"]=json!(c.boundary_debits);}
        if self.compact_trace {state["operation_limit"]=json!(self.operation_limit);state["trace_mode"]=json!("compact_context_sha256_le_f64");}
        state
    }
    fn event(&mut self, label:&str) {
        if self.compact_trace { return; }
        let s=self.state(); assert_eq!(s["total_ticks"],s["initial_total_ticks"],"resource conservation");
        self.events.push(json!({"event":label,"ordinal":self.events.len(),"state":s}));
    }
    fn call<T>(&mut self,method:&str,args:Value,before:Value,result:&R<T>) {
        if self.compact_trace { return; }
        self.calls.push(json!({"method":method,"args":args,"result_ok":result.is_ok(),
            "error":result.as_ref().err().map(|e|format!("{e:?}")),"before":before,"after":self.state()}));
    }
    fn check_token(&self, t:Token)->R<()> {
        if self.endpoint.as_ref().map(|x|x.token)!=Some(t) { return Err(Fault::Revoked); }
        Ok(())
    }
    fn damage(&mut self)->R<()> {
        let old=self.endpoint.take().ok_or(Fault::Revoked)?;
        self.damaged=Some(old.token.generation); // old executor dropped, only identity retained
        self.event("damage"); Ok(())
    }
    fn dispatch(&mut self, t:Token, id:u64, fault:ActionFault)->R<()> {
        if self.compact_trace { return self.dispatch_inner(t,id,fault); }
        let before=self.state(); let result=self.dispatch_inner(t,id,fault);
        self.call("dispatch",json!({"token":t,"id":id,"fault":format!("{fault:?}")}),before,&result); result
    }
    fn dispatch_inner(&mut self, t:Token, id:u64, fault:ActionFault)->R<()> {
        self.check_token(t)?; // before admission, RNG, cycle or any physiological effect
        if self.pending.is_some() { return Err(Fault::Pending); }
        if self.operations.iter().any(|o|o.id==id) { return Err(Fault::Duplicate); }
        if self.operations.len()==self.operation_limit { return Err(Fault::Capacity); }
        self.session.require_quiescent().map_err(|_|Fault::Uncertain)?;
        let i=self.operations.len();
        self.operations.push(Operation {id,token:t,stage:OperationStage::AdmittedNoEffect,
            report:None,learner_accepted:false,delivered:false}); self.pending=Some(i);
        if fault==ActionFault::BeforePrepare { self.event("interrupted_before_prepare"); return Err(Fault::Interrupted); }
        // No retries after this boundary. Any unforeseen error retains the owner obligation.
        self.operations[i].stage=OperationStage::InFlight;
        let prepared=self.session.prepare().map_err(|_|Fault::Mechanical)?;
        let condition=self.session.provider.next_condition().map_err(|_|Fault::Mechanical)?;
        if fault==ActionFault::AfterCost {
            let result=self.session.controller.world.apply_interrupted_after_cost(
                &mut self.session.metabolism,FixedRequest { expected_revision:prepared.choice.sequence-1,
                    cycle:prepared.choice.cycle, action:prepared.choice.action },condition);
            self.session.controller.retired=true;
            self.operations[i].stage=OperationStage::Uncertain;
            assert!(result.is_err()); self.event("interrupted_after_real_cost"); return Err(Fault::Uncertain);
        }
        let report=self.session.controller.apply_pending_mechanics(&mut self.session.metabolism,
            &prepared.choice,condition).map_err(|_|Fault::Mechanical)?;
        // Canonical journal publication after the exact existing mechanics/readback commit.
        self.operations[i].report=Some(report); self.operations[i].stage=OperationStage::Committed;
        if fault==ActionFault::AfterEffect { self.event("interrupted_after_effect"); return Err(Fault::Interrupted); }
        self.learn(i)?;
        if fault==ActionFault::AfterLearner { self.event("interrupted_after_learner"); return Err(Fault::Interrupted); }
        self.settle(id)?; self.event("request_delivered"); Ok(())
    }
    fn learn(&mut self,i:usize)->R<()> {
        if self.operations[i].learner_accepted { return Ok(()); }
        let report=self.operations[i].report.as_ref().ok_or(Fault::Uncertain)?;
        self.session.controller.deliver_aif_commit(&mut self.session.aif,report).map_err(|_|Fault::Learning)?;
        // Nonfallible journal publication, under the same exclusive owner borrow.
        // There is no supported injected crash between these lines; not OS-atomic persistence.
        self.operations[i].learner_accepted=true;
        self.operations[i].stage=OperationStage::Learned; Ok(())
    }
    fn settle(&mut self,id:u64)->R<Option<Report>> {
        if self.compact_trace { return self.settle_inner(id); }
        let before=self.state(); let result=self.settle_inner(id);
        self.call("settle",json!({"id":id}),before,&result); result
    }
    fn settle_inner(&mut self,id:u64)->R<Option<Report>> {
        let i=self.operations.iter().position(|o|o.id==id).ok_or(Fault::Unknown)?;
        if self.operations[i].delivered { return Ok(self.operations[i].report.clone()); }
        if self.pending!=Some(i) { return Err(Fault::Pending); }
        match self.operations[i].stage {
            OperationStage::AdmittedNoEffect=>{
                // No prepare, cycle or RNG has occurred. Preserve cancellation identity.
                self.operations[i].stage=OperationStage::Cancelled;
            },
            OperationStage::Committed|OperationStage::Learned=>{
                self.learn(i)?; self.operations[i].stage=OperationStage::Delivered;
            },
            _=>return Err(Fault::Uncertain),
        }
        self.operations[i].delivered=true; self.pending=None;
        Ok(self.operations[i].report.clone())
    }
    fn history(&self,id:u64)->R<Option<Report>> {
        self.operations.iter().find(|o|o.id==id).map(|o|o.report.clone()).ok_or(Fault::Unknown)
    }
    fn observe_history(&mut self,evidence:Evidence<'_>)->R<Option<Report>> {
        let args=match &evidence {
            Evidence::Repair(r)=>json!({"kind":"Repair","repair":r}),
            Evidence::Request{id,token,actual}=>json!({"kind":"Request","id":id,"token":token,"actual":actual}),
        };
        let before=self.state(); let result=self.observe_history_inner(evidence);
        self.call("observe_history",args,before,&result); result
    }
    fn observe_history_inner(&mut self,evidence:Evidence<'_>)->R<Option<Report>> {
        match evidence {
            Evidence::Repair(r)=>{ let _=r.id; Err(Fault::WrongEvidence) },
            Evidence::Request {id,token,actual}=>{
                let o=self.operations.iter().find(|o|o.id==id).ok_or(Fault::WrongEvidence)?;
                if o.token!=token || o.report.as_ref().map(|r|r.actual)!=Some(*actual) { return Err(Fault::WrongEvidence); }
                self.settle(id)
            }
        }
    }
    fn intent(&self)->Intent {
        let old=self.damaged.unwrap_or(0);
        Intent {owner:self.owner,world:self.world,slot:0,old,new:old+1,price_ticks:PRICE,
            funding:"existing-owner-atp",construction:"resource-endpoint-v1"}
    }
    fn repair(&mut self,id:u64,intent:Intent,fault:RepairFault)->R<RepairReceipt> {
        // The invariant is enforced on every return, including rejected/paid failures.
        let before=self.state(); let args=json!({"id":id,"intent":intent,"fault":format!("{fault:?}")});
        let factor=self.factor(); let result=self.repair_inner(id,intent,fault);
        assert_eq!(factor,self.factor(),"repair changed acquired ResourceFactor");
        self.call("repair",args,before,&result); result
    }
    fn repair_inner(&mut self,id:u64,intent:Intent,fault:RepairFault)->R<RepairReceipt> {
        let found=self.repairs.iter().position(|r|r.id==id);
        if let Some(i)=found {
            if self.repairs[i].intent!=intent { return Err(Fault::IntentConflict); }
            if self.repairs[i].stage.terminal() { return Ok(self.repairs[i].receipt()); }
        }
        if self.pending.is_some() { return Err(Fault::Pending); }
        self.session.require_quiescent().map_err(|_|Fault::Uncertain)?;
        if self.endpoint.is_some() { return Err(Fault::Healthy); }
        if self.damaged.is_none() || intent!=self.intent() { return Err(Fault::InvalidIntent); }
        if self.repairs.iter().any(|r|r.id!=id&&!r.stage.terminal()) { return Err(Fault::Competing); }
        let i=if let Some(i)=found { i } else {
            if self.repairs.len()==MAX_REPAIRS { return Err(Fault::Capacity); }
            let mut stages=Vec::with_capacity(4); stages.push(Stage::Prepared);
            self.repairs.push(Repair {id,intent,stage:Stage::Prepared,paid_ticks:0,object:None,stages,creations:0});
            self.repairs.len()-1
        };
        if self.repairs[i].stage==Stage::Prepared {
            let before=ticks(self.session.metabolism.atp);
            if before<PRICE {
                self.repairs[i].stage=Stage::DeclinedUnpaid; self.repairs[i].stages.push(Stage::DeclinedUnpaid);
                self.event("repair_declined_unpaid"); return Ok(self.repairs[i].receipt());
            }
            let after=self.session.metabolism.atp-2.0;
            if before.checked_sub(ticks(after))!=Some(PRICE) { return Err(Fault::InvalidIntent); }
            let new_dissipation=self.repair_dissipated_ticks.checked_add(PRICE).ok_or(Fault::Capacity)?;
            // No allocation/callback/fallible work between debit and journal publication.
            #[cfg(not(feature="native-repair-boundary-v1"))]
            {
                self.session.metabolism.drain(2.0);
                self.repair_dissipated_ticks=new_dissipation;
                self.repairs[i].paid_ticks=PRICE; self.repairs[i].stage=Stage::Paid;
                self.repairs[i].stages.push(Stage::Paid);
            }
            #[cfg(feature="native-repair-boundary-v1")]
            {
                let a=RepairAuthorization {owner_key:self.session.controller.owner_key.clone(),
                    world:self.world,custody:self.custody,epoch:self.session.config.epoch,
                    id,old:self.repairs[i].intent.old,new:self.repairs[i].intent.new};
                let payment=self.session.controller.pay_repair_boundary(&mut self.session.metabolism,a);
                // Preserve a real debit even if its readback caused retirement.
                if self.session.controller.boundary_payment_recorded(id) {
                    self.repair_dissipated_ticks=self.session.controller.boundary_paid_ticks();
                    self.repairs[i].paid_ticks=PRICE; self.repairs[i].stage=Stage::Paid;
                    self.repairs[i].stages.push(Stage::Paid);
                }
                payment.map_err(|_|Fault::Uncertain)?;
                assert_eq!(self.repair_dissipated_ticks,new_dissipation);
            }
            assert_eq!(ticks(self.session.metabolism.atp),before-PRICE);
            self.event("repair_paid");
            if fault==RepairFault::AfterPaid { return Err(Fault::Interrupted); }
        }
        if self.repairs[i].stage==Stage::Paid {
            if fault==RepairFault::FailPaid {
                self.repairs[i].stage=Stage::FailedPaid; self.repairs[i].stages.push(Stage::FailedPaid);
                self.event("repair_failed_paid"); return Ok(self.repairs[i].receipt());
            }
            let token=Token {owner:self.owner,world:self.world,slot:0,generation:self.repairs[i].intent.new,custody:self.custody};
            self.repairs[i].object=Some(Endpoint {token,repair_id:Some(id)});
            self.repairs[i].creations+=1; self.repairs[i].stage=Stage::ConstructedInactive;
            self.repairs[i].stages.push(Stage::ConstructedInactive);
            self.event("repair_constructed_inactive");
            if fault==RepairFault::AfterConstructed { return Err(Fault::Interrupted); }
        }
        if self.repairs[i].stage==Stage::ConstructedInactive {
            assert!(self.endpoint.is_none()); assert_eq!(self.repairs[i].paid_ticks,PRICE);
            self.endpoint=self.repairs[i].object.take(); self.repairs[i].stage=Stage::Activated;
            self.repairs[i].stages.push(Stage::Activated); self.damaged=None;
            self.event("repair_activated");
            if fault==RepairFault::AfterActivated { return Err(Fault::Interrupted); }
        }
        Ok(self.repairs[i].receipt())
    }
}
fn ticks(atp:f32)->u64 { assert!(atp.is_finite()&&atp>=0.0); (f64::from(atp)*TICKS_PER_ENERGY as f64) as u64 }
fn rejected_unchanged<T:std::fmt::Debug>(o:&mut Owner,expected:Fault,f:impl FnOnce(&mut Owner)->R<T>) {
    let before=o.state(); assert_eq!(f(o).unwrap_err(),expected); assert_eq!(before,o.state());
}
fn prefix(o:&mut Owner)->Token {
    let t=o.token().unwrap(); o.dispatch(t,1,ActionFault::None).unwrap();
    let r=o.history(1).unwrap().unwrap(); assert_eq!(r.actual.action,Action::RequestLocalAbsorption);
    assert_eq!(r.actual.actual_cost_ticks,TICKS_PER_ENERGY);
    assert_eq!(r.actual.actual_received_ticks,10*TICKS_PER_ENERGY); t
}
fn completed(o:&mut Owner,name:&str)->Value { o.event("case_end"); json!({"case":name,"events":o.events,"calls":o.calls,"final":o.state()}) }

/// Finite, predeclared engineering qualification. Output is raw evidence as well
/// as assertions. It does not assert useful acquired behavior or native repair.
pub fn qualification()->Value {
    let mut cases=Vec::new();
    // T1: ordinary real resource session, no legal repair while healthy.
    let mut o=Owner::new(1,128.0); prefix(&mut o); let intent=o.intent();
    rejected_unchanged(&mut o,Fault::Healthy,|o|o.repair(10,intent,RepairFault::None));
    cases.push(completed(&mut o,"T1_sham"));

    // T2/T10: saved genuine history, actual new executor and finite source transfer.
    let mut o=Owner::new(2,128.0); let old=prefix(&mut o); let history=o.history(1).unwrap();
    o.damage().unwrap(); let before=o.state();
    assert_eq!(o.history(1).unwrap(),history); assert_eq!(o.settle(1).unwrap(),history); assert_eq!(before,o.state());
    rejected_unchanged(&mut o,Fault::Revoked,|o|o.dispatch(old,2,ActionFault::None));
    let intent=o.intent(); let factor=o.factor(); let r=o.repair(10,intent.clone(),RepairFault::None).unwrap();
    assert_eq!(r.stage,Stage::Activated); assert_eq!(factor,o.factor());
    rejected_unchanged(&mut o,Fault::WrongEvidence,|o|o.observe_history(Evidence::Repair(&r)));
    let actual=history.as_ref().unwrap().actual;
    let before=o.state(); o.observe_history(Evidence::Request {id:1,token:old,actual:&actual}).unwrap();
    assert_eq!(before,o.state());
    let mut forged=actual; forged.cycle+=1;
    rejected_unchanged(&mut o,Fault::WrongEvidence,|o|o.observe_history(Evidence::Request {id:1,token:old,actual:&forged}));
    rejected_unchanged(&mut o,Fault::Revoked,|o|o.dispatch(old,2,ActionFault::None));
    let new=o.token().unwrap(); assert_eq!(new.generation,old.generation+1);
    rejected_unchanged(&mut o,Fault::Duplicate,|o|o.dispatch(new,1,ActionFault::None));
    o.dispatch(new,2,ActionFault::None).unwrap(); let r2=o.history(2).unwrap().unwrap();
    assert_eq!(r2.actual.actual_cost_ticks,TICKS_PER_ENERGY); assert_eq!(r2.actual.actual_received_ticks,10*TICKS_PER_ENERGY);
    assert_eq!(r2.actual.reserve_after_ticks,0); assert_eq!(o.session.metabolism.atp,144.0);
    let after=o.state(); o.settle(2).unwrap(); assert_eq!(after,o.state()); assert_eq!(o.history(1).unwrap(),history);
    cases.push(completed(&mut o,"T2_T10_real_effect"));

    for (case,fault,name) in [(3,ActionFault::AfterEffect,"T3_lost_effect_confirmation"),
        (4,ActionFault::AfterLearner,"T4_lost_learning_confirmation")] {
        let mut o=Owner::new(case,128.0); let t=o.token().unwrap();
        assert_eq!(o.dispatch(t,1,fault),Err(Fault::Interrupted)); o.damage().unwrap();
        let intent=o.intent(); rejected_unchanged(&mut o,Fault::Pending,|o|o.repair(10,intent.clone(),RepairFault::None));
        let before_atp=o.session.metabolism.atp; let before_draws=o.session.policy_draw_count();
        let before_factor=o.factor(); o.settle(1).unwrap();
        assert_eq!(o.session.metabolism.atp,before_atp); assert_eq!(o.session.policy_draw_count(),before_draws);
        if fault==ActionFault::AfterLearner { assert_eq!(before_factor,o.factor()); }
        assert_eq!(o.session.aif.resource_factor.as_ref().unwrap().observation_count(),1);
        let after=o.state(); o.settle(1).unwrap(); assert_eq!(after,o.state()); o.event("settlement_complete");
        o.repair(10,intent,RepairFault::None).unwrap(); cases.push(completed(&mut o,name));
    }
    // T5: genuine ATP debit in existing mechanics, poison and retained pending.
    let mut o=Owner::new(5,128.0); let t=o.token().unwrap();
    assert_eq!(o.dispatch(t,1,ActionFault::AfterCost),Err(Fault::Uncertain)); o.damage().unwrap();
    assert_eq!(o.session.metabolism.atp,127.0); assert!(o.session.controller.world.poison().is_some());
    let intent=o.intent(); rejected_unchanged(&mut o,Fault::Pending,|o|o.repair(10,intent,RepairFault::None));
    rejected_unchanged(&mut o,Fault::Uncertain,|o|o.settle(1));
    rejected_unchanged(&mut o,Fault::Revoked,|o|o.dispatch(t,1,ActionFault::None));
    assert_eq!(o.session.aif.resource_factor.as_ref().unwrap().observation_count(),0);
    cases.push(completed(&mut o,"T5_partial_poison_blocked"));

    // Provably pre-prepare interruption: cancellation preserves its operation id.
    let mut o=Owner::new(6,128.0); let t=o.token().unwrap();
    assert_eq!(o.dispatch(t,1,ActionFault::BeforePrepare),Err(Fault::Interrupted)); o.damage().unwrap();
    o.settle(1).unwrap(); assert_eq!(o.session.metabolism.atp,128.0); assert_eq!(o.session.policy_draw_count(),0);
    let intent=o.intent(); o.repair(10,intent,RepairFault::None).unwrap();
    let t=o.token().unwrap(); rejected_unchanged(&mut o,Fault::Duplicate,|o|o.dispatch(t,1,ActionFault::None));
    cases.push(completed(&mut o,"T5b_no_effect_cancellation"));

    let mut o=Owner::new(7,1.0); o.damage().unwrap(); let intent=o.intent();
    let r=o.repair(10,intent.clone(),RepairFault::None).unwrap(); assert_eq!(r.stage,Stage::DeclinedUnpaid);
    let before=o.state(); assert_eq!(o.repair(10,intent.clone(),RepairFault::None).unwrap(),r); assert_eq!(before,o.state());
    let mut changed=intent; changed.price_ticks+=1;
    rejected_unchanged(&mut o,Fault::IntentConflict,|o|o.repair(10,changed,RepairFault::None));
    assert_eq!(o.repair_dissipated_ticks,0); cases.push(completed(&mut o,"T6_insufficient_conflict"));

    for (case,fault,name) in [(8,RepairFault::AfterPaid,"T7_after_paid"),
        (9,RepairFault::AfterConstructed,"T7_after_constructed"),
        (10,RepairFault::AfterActivated,"T7_after_activated")] {
        let mut o=Owner::new(case,128.0); let old=prefix(&mut o); o.damage().unwrap(); let intent=o.intent();
        assert_eq!(o.repair(10,intent.clone(),fault),Err(Fault::Interrupted));
        let error=if fault==RepairFault::AfterActivated {Fault::Healthy}else{Fault::Competing};
        rejected_unchanged(&mut o,error,|o|o.repair(11,intent.clone(),RepairFault::None));
        rejected_unchanged(&mut o,Fault::Revoked,|o|o.dispatch(old,2,ActionFault::None));
        if fault==RepairFault::AfterConstructed {
            let inactive=o.repairs[0].object.as_ref().unwrap().token;
            rejected_unchanged(&mut o,Fault::Revoked,|o|o.dispatch(inactive,2,ActionFault::None));
        }
        let r=o.repair(10,intent.clone(),RepairFault::None).unwrap(); assert_eq!(r.stage,Stage::Activated);
        assert_eq!(o.repair_dissipated_ticks,PRICE); assert_eq!(o.repairs[0].creations,1);
        let before=o.state(); assert_eq!(o.repair(10,intent,RepairFault::None).unwrap(),r); assert_eq!(before,o.state());
        cases.push(completed(&mut o,name));
    }
    let mut o=Owner::new(11,128.0); prefix(&mut o); o.damage().unwrap(); let intent=o.intent();
    let r=o.repair(10,intent.clone(),RepairFault::FailPaid).unwrap(); assert_eq!(r.stage,Stage::FailedPaid);
    assert_eq!(o.repair_dissipated_ticks,PRICE); assert!(o.endpoint.is_none());
    let before=o.state(); assert_eq!(o.repair(10,intent.clone(),RepairFault::None).unwrap(),r); assert_eq!(before,o.state());
    let r=o.repair(11,intent,RepairFault::None).unwrap(); assert_eq!(r.stage,Stage::Activated);
    assert_eq!(o.repair_dissipated_ticks,2*PRICE); cases.push(completed(&mut o,"T8_paid_failure_new_attempt"));
    // Same descriptive identities in a different component do not transfer custody.
    let mut o=Owner::new(12,128.0); let other=Owner::new(12,128.0); let foreign=other.token().unwrap();
    rejected_unchanged(&mut o,Fault::Revoked,|o|o.dispatch(foreign,1,ActionFault::None));
    cases.push(completed(&mut o,"T9_custody_is_not_serialized_identity"));
    json!({"schema":"paid-endpoint-qualification/1","status":"COMPONENT_ASSERTIONS_PASSED",
        "extra_initializations":[other.events[0]["state"]],"component_initializations":13,
        "case_count":cases.len(),"cases":cases,"repair_price_ticks":PRICE,"ticks_per_energy":TICKS_PER_ENERGY,
        "scope":"logical faults; continuous in-memory component owner; not process crash or native Organism",
        "organism_births":0,"learned_behavior_claim":false})
}
