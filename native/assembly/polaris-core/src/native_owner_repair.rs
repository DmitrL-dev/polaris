//! Opt-in logical executor repair on one exclusively borrowed native owner.
//! No native replacement, mutable owner export, checkpoint import, or Clone.
//! Logical interruption points are in-memory, not OS/process crash durability.
use super::*;
use super::super::paid_endpoint::RepairAuthorization;
use crate::internal_resource_choice::mechanics::TICKS_PER_ENERGY;
use serde::Serialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::sync::atomic::{AtomicU64,Ordering};

#[cfg(feature="native-owned-repair-choice-v1")]
#[path="native_owned_repair_choice.rs"]
mod owned_choice;
#[cfg(feature="native-owned-repair-choice-v1")]
pub use owned_choice::{NativeOwnedRepairAction,NativeOwnedRepairError};

#[cfg(feature="native-resource-restart-v1")]
#[path="native_restart_joint.rs"]
pub mod restart;

const PRICE:u64=2*TICKS_PER_ENERGY;
const CAPACITY:usize=8;
static NEXT_CUSTODY:AtomicU64=AtomicU64::new(1);

#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize)]
pub struct NativeEndpointToken {owner:[u8;32],world:[u8;32],custody:u64,slot:u64,generation:u64}
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct NativeRepairIntent {owner:[u8;32],world:[u8;32],custody:u64,old:u64,new:u64,price_ticks:u64}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize)]
pub enum NativeRepairStage {Prepared,Paid,ConstructedInactive,Activated,DeclinedUnpaid}
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct NativeRepairReceipt {id:u64,intent:NativeRepairIntent,stage:NativeRepairStage,paid_ticks:u64,creations:u64}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum NativeRepairError {Revoked,Pending,Duplicate,Unknown,Healthy,InvalidIntent,IntentConflict,Competing,Capacity,Uncertain,Interrupted}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum NativeRepairCut {None,AfterPaid,AfterConstructed}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum NativeDispatchCut {None,AfterCompletedEffectAndFeedback}

#[derive(Debug,Serialize)]
struct Endpoint {token:NativeEndpointToken,repair_id:Option<u64>}
#[derive(Debug,Serialize)]
struct Repair {id:u64,intent:NativeRepairIntent,stage:NativeRepairStage,paid_ticks:u64,
    creations:u64,object:Option<Endpoint>,stages:Vec<NativeRepairStage>}
impl Repair {
    fn terminal(&self)->bool {matches!(self.stage,NativeRepairStage::Activated|NativeRepairStage::DeclinedUnpaid)}
    fn receipt(&self)->NativeRepairReceipt {NativeRepairReceipt {id:self.id,intent:self.intent.clone(),
        stage:self.stage,paid_ticks:self.paid_ticks,creations:self.creations}}
}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize)]
enum OperationStage {InFlight,CompletedUndelivered,Delivered,Uncertain}
struct Operation {id:u64,token:Option<NativeEndpointToken>,stage:OperationStage,
    #[cfg(feature="native-damaged-idle-v1")]
    damaged_generation:Option<u64>,
    report:Option<ResourceOwnerStep>,failure:Option<ResourceOwnerStepError>}

// Only NativePaidOwner::repair constructs this opaque consumed capability,
// after its same-owner quiescence and intent checks. Data snapshots cannot mint it.
pub(in crate::internal_resource_choice) struct NativeRepairAuthorization {
    owner_key:String,world:[u8;32],custody:u64,epoch:u64,id:u64,old:u64,new:u64,
}
impl NativeRepairAuthorization {
    pub(in crate::internal_resource_choice) fn into_parts(self)->(String,[u8;32],u64,u64,u64,u64,u64) {
        (self.owner_key,self.world,self.custody,self.epoch,self.id,self.old,self.new)
    }
}

/// Owns the borrowed session. No mutable session/owner getter or into_parts:
/// callers cannot bypass endpoint validation through ResourceOwnerSession::step.
pub struct NativePaidOwner<'a> {
    session:ResourceOwnerSession<'a>,owner:[u8;32],world:[u8;32],custody:u64,
    endpoint:Option<Endpoint>,damaged:Option<u64>,repairs:Vec<Repair>,
    operations:Vec<Operation>,pending:Option<usize>,operation_limit:usize,
    #[cfg(feature="native-owned-repair-choice-v1")]
    owned_repair_choice:Option<owned_choice::OwnedRepairChoice>,
}
impl<'a> NativePaidOwner<'a> {
    /// One member of a future joint envelope, never a standalone owner restore.
    /// Reads the actual separate repair journal and all completed resource rows.
    #[cfg(feature="native-resource-restart-v1")]
    pub(in crate::internal_resource_choice) fn restart_history_data(&self)
        ->Result<super::super::restart_history::HistoryBoundary,NativeRepairError> {
        self.quiescent()?;
        if self.operations.iter().any(|o|o.stage!=OperationStage::Delivered
            || o.failure.is_some() || o.report.is_none())
            || self.repairs.iter().any(|r|!r.terminal()) {
            return Err(NativeRepairError::Uncertain);
        }
        self.restart_history_payload()
    }

    /// A separate private completed-after-feedback capture. It never changes
    /// the live native delivery stage or bypasses controller/AIF admission.
    #[cfg(feature="native-local-settlement-v1")]
    pub(in crate::internal_resource_choice) fn restart_completed_history_data(&self)
        ->Result<super::super::restart_history::HistoryBoundary,NativeRepairError> {
        let last=self.operations.len().checked_sub(1).ok_or(NativeRepairError::Pending)?;
        if self.pending!=Some(last) || self.session.retired
            || self.repairs.iter().any(|r|!r.terminal())
            || self.operations.iter().enumerate().any(|(i,o)|
                o.stage!=(if i==last {OperationStage::CompletedUndelivered}else{OperationStage::Delivered})
                || o.failure.is_some() || o.report.is_none()) {
            return Err(NativeRepairError::Uncertain);
        }
        self.session.validate_quiescent().map_err(|_|NativeRepairError::Uncertain)?;
        self.session.controller.resource_percept_before_run_cycle(self.session.owner)
            .map_err(|_|NativeRepairError::Uncertain)?;
        self.restart_history_payload()
    }

    #[cfg(feature="native-resource-restart-v1")]
    fn restart_history_payload(&self)
        ->Result<super::super::restart_history::HistoryBoundary,NativeRepairError> {
        let mut paid=Vec::new();
        for r in &self.repairs {
            if (r.intent.owner,r.intent.world,r.intent.custody)!=(self.owner,self.world,self.custody) {
                return Err(NativeRepairError::InvalidIntent);
            }
            match r.stage {
                NativeRepairStage::Activated if r.paid_ticks==PRICE && r.creations==1=>
                    paid.push(crate::internal_resource_choice::boundary_debit::PaidRepairData {
                        id:r.id,old:r.intent.old,new:r.intent.new,paid_ticks:r.paid_ticks}),
                NativeRepairStage::DeclinedUnpaid if r.paid_ticks==0 && r.creations==0=>{},
                _=>return Err(NativeRepairError::Uncertain),
            }
        }
        let s=&self.session;
        let factor=s.owner.active_inference.as_ref().and_then(|a|a.resource_factor.as_ref())
            .ok_or(NativeRepairError::Uncertain)?;
        super::super::restart_history::HistoryBoundary::capture(&s.controller,&s.owner.metabolism,
            &s.config,self.custody,&s.provider,factor,&s.initial_factor,paid)
            .map_err(|_|NativeRepairError::Uncertain)
    }

    /// The caller constructs the one real Organism explicitly. No hidden birth.
    pub fn attach_existing(owner:&'a mut Organism,config:ResourceOwnerConfig)->Result<Self,Error> {
        Self::attach_with_limit(owner,config,CAPACITY)
    }
    #[cfg(feature="native-postrepair-memory-v1")]
    pub fn attach_postrepair_existing(owner:&'a mut Organism,config:ResourceOwnerConfig)->Result<Self,Error> {
        Self::attach_with_limit(owner,config,18)
    }
    fn attach_with_limit(owner:&'a mut Organism,config:ResourceOwnerConfig,operation_limit:usize)->Result<Self,Error> {
        let mut repairs=Vec::new();repairs.try_reserve_exact(CAPACITY).map_err(|_|Error::Allocation)?;
        let mut operations=Vec::new();operations.try_reserve_exact(operation_limit).map_err(|_|Error::Allocation)?;
        let custody=NEXT_CUSTODY.fetch_update(Ordering::Relaxed,Ordering::Relaxed,|x|x.checked_add(1))
            .map_err(|_|Error::Capacity)?;
        let mut session=ResourceOwnerSession::attach_existing(owner,config)?;
        let key:[u8;32]=Sha256::digest(session.controller.owner_key.as_bytes()).into();
        let world=config.binding_id;
        session.controller.bind_repair_boundary(&session.owner.metabolism,world,custody,config.epoch)?;
        let token=NativeEndpointToken {owner:key,world,custody,slot:0,generation:0};
        Ok(Self {session,owner:key,world,custody,endpoint:Some(Endpoint {token,repair_id:None}),
            damaged:None,repairs,operations,pending:None,operation_limit,
            #[cfg(feature="native-owned-repair-choice-v1")]
            owned_repair_choice:None})
    }
    pub fn token(&self)->Result<NativeEndpointToken,NativeRepairError> {
        self.endpoint.as_ref().map(|e|e.token).ok_or(NativeRepairError::Revoked)
    }
    fn check_token(&self,token:NativeEndpointToken)->Result<(),NativeRepairError> {
        if self.endpoint.as_ref().map(|e|e.token)!=Some(token) {return Err(NativeRepairError::Revoked);}
        Ok(())
    }
    pub fn damage(&mut self)->Result<(),NativeRepairError> {
        let old=self.endpoint.take().ok_or(NativeRepairError::Revoked)?;
        self.damaged=Some(old.token.generation);Ok(())
    }
    pub fn repair_intent(&self)->Result<NativeRepairIntent,NativeRepairError> {
        let old=self.damaged.ok_or(NativeRepairError::Healthy)?;
        Ok(NativeRepairIntent {owner:self.owner,world:self.world,custody:self.custody,
            old,new:old.checked_add(1).ok_or(NativeRepairError::Capacity)?,price_ticks:PRICE})
    }
    /// A rejected old/inactive token changes nothing, before native or RNG.
    /// Any uncertainty after native entry retains the operation and never retries it.
    pub fn step<F>(&mut self,token:NativeEndpointToken,id:u64,ambient:&Array1<f32>,
        variant:PerceptInputVariant,evaluate:F,cut:NativeDispatchCut)->Result<(),NativeRepairError>
    where F:Fn(&Array1<f32>)->EvalResult {
        let i=self.begin_operation(token,id)?;
        let result=self.session.step(ambient,variant,evaluate);
        self.finish_operation(i,id,result,cut)
    }
    /// Explicit same-endpoint continuation restricted to the singleton Idle domain.
    #[cfg(feature="native-nonabsorbing-continuation-v1")]
    pub fn step_nonabsorbing<F>(&mut self,token:NativeEndpointToken,id:u64,ambient:&Array1<f32>,
        variant:PerceptInputVariant,evaluate:F,cut:NativeDispatchCut)->Result<(),NativeRepairError>
    where F:Fn(&Array1<f32>)->EvalResult {
        let i=self.begin_operation(token,id)?;
        let result=self.session.step_nonabsorbing(ambient,variant,evaluate);
        self.finish_operation(i,id,result,cut)
    }
    fn begin_operation(&mut self,token:NativeEndpointToken,id:u64)->Result<usize,NativeRepairError> {
        self.check_token(token)?;
        if self.pending.is_some() {return Err(NativeRepairError::Pending);}
        if self.operations.iter().any(|o|o.id==id) {return Err(NativeRepairError::Duplicate);}
        if self.operations.len()==self.operation_limit {return Err(NativeRepairError::Capacity);}
        self.quiescent()?;
        let i=self.operations.len();
        self.operations.push(Operation {id,token:Some(token),stage:OperationStage::InFlight,
            #[cfg(feature="native-damaged-idle-v1")]
            damaged_generation:None,
            report:None,failure:None});
        self.pending=Some(i);
        Ok(i)
    }
    /// A separate authority on this exclusive owner borrow, not an endpoint.
    /// Keeps the damaged generation and the ordinary native/receipt pipeline.
    /// The generic full-batch admission is deliberately unchanged.
    #[cfg(feature="native-damaged-idle-v1")]
    pub fn step_damaged_idle<F>(&mut self,id:u64,ambient:&Array1<f32>,
        variant:PerceptInputVariant,evaluate:F,cut:NativeDispatchCut)->Result<(),NativeRepairError>
    where F:Fn(&Array1<f32>)->EvalResult {
        if self.endpoint.is_some() {return Err(NativeRepairError::Healthy);}
        let generation=self.damaged.ok_or(NativeRepairError::Revoked)?;
        if self.pending.is_some() {return Err(NativeRepairError::Pending);}
        if self.repairs.iter().any(|r|!r.terminal()) {return Err(NativeRepairError::Competing);}
        if self.operations.iter().any(|o|o.id==id) {return Err(NativeRepairError::Duplicate);}
        if self.operations.len()==self.operation_limit {return Err(NativeRepairError::Capacity);}
        self.quiescent()?;
        let i=self.operations.len();
        self.operations.push(Operation {id,token:None,damaged_generation:Some(generation),
            stage:OperationStage::InFlight,report:None,failure:None});
        self.pending=Some(i);
        let result=self.session.step_damaged_idle(ambient,variant,evaluate);
        self.finish_operation(i,id,result,cut)
    }
    fn finish_operation(&mut self,i:usize,id:u64,result:Result<ResourceOwnerStep,ResourceOwnerStepError>,
        cut:NativeDispatchCut)->Result<(),NativeRepairError> {
        match result {
            Ok(report)=>{
                self.operations[i].report=Some(report);
                self.operations[i].stage=OperationStage::CompletedUndelivered;
                if cut==NativeDispatchCut::AfterCompletedEffectAndFeedback {return Err(NativeRepairError::Interrupted);}
                self.settle(id)
            },
            Err(failure)=>{
                self.operations[i].failure=Some(failure);
                self.operations[i].stage=OperationStage::Uncertain;
                Err(NativeRepairError::Uncertain)
            },
        }
    }
    #[cfg(feature="native-postrepair-memory-v1")]
    pub fn step_postrepair_view<F>(&mut self,token:NativeEndpointToken,id:u64,
        ambient:&Array1<f32>,variant:PerceptInputVariant,evaluate:F,
        view:super::postrepair::NativePolicyView,
        observer:&mut dyn FnMut(Value)->Result<(),Error>)->Result<(),NativeRepairError>
    where F:Fn(&Array1<f32>)->EvalResult {
        self.check_token(token)?;
        if self.pending.is_some() {return Err(NativeRepairError::Pending);}
        let repair_id=self.endpoint.as_ref().and_then(|e|e.repair_id).ok_or(NativeRepairError::Healthy)?;
        let repair=self.repairs.iter().find(|r|r.id==repair_id).ok_or(NativeRepairError::Uncertain)?;
        if repair.stage!=NativeRepairStage::Activated || repair.paid_ticks!=PRICE {
            return Err(NativeRepairError::Uncertain);
        }
        // Only the first operation through this new generation can use a view.
        if self.operations.iter().any(|o|o.token==Some(token)) {return Err(NativeRepairError::Duplicate);}
        let i=self.begin_operation(token,id)?;
        let result=self.session.step_policy_view(ambient,variant,evaluate,view,observer);
        self.finish_operation(i,id,result,NativeDispatchCut::None)
    }
    #[cfg(feature="native-postrepair-memory-v1")]
    pub fn report_json(&self,id:u64)->Option<Value> {self.history(id).map(report_value)}
    /// Delivers an already completed native result, without native/AIF execution.
    /// This is NOT recovery of an unfinished native mechanics/feedback operation.
    pub fn settle(&mut self,id:u64)->Result<(),NativeRepairError> {
        let i=self.operations.iter().position(|o|o.id==id).ok_or(NativeRepairError::Unknown)?;
        if self.operations[i].stage==OperationStage::Delivered {return Ok(());}
        if self.pending!=Some(i) {return Err(NativeRepairError::Pending);}
        if self.operations[i].stage!=OperationStage::CompletedUndelivered {return Err(NativeRepairError::Uncertain);}
        self.operations[i].stage=OperationStage::Delivered;self.pending=None;Ok(())
    }
    pub fn history(&self,id:u64)->Option<&ResourceOwnerStep> {
        self.operations.iter().find(|o|o.id==id).and_then(|o|o.report.as_ref())
    }
    fn quiescent(&self)->Result<(),NativeRepairError> {
        if self.pending.is_some() {return Err(NativeRepairError::Pending);}
        if self.session.retired {return Err(NativeRepairError::Uncertain);}
        self.session.validate_quiescent().map_err(|_|NativeRepairError::Uncertain)?;
        self.session.controller.resource_percept_before_run_cycle(self.session.owner)
            .map_err(|_|NativeRepairError::Uncertain)?;
        Ok(())
    }
    pub fn candidate_token(&self,id:u64)->Option<NativeEndpointToken> {
        self.repairs.iter().find(|r|r.id==id).and_then(|r|r.object.as_ref()).map(|e|e.token)
    }
    pub fn repair(&mut self,id:u64,intent:NativeRepairIntent,cut:NativeRepairCut)
        ->Result<NativeRepairReceipt,NativeRepairError> {
        let found=self.repairs.iter().position(|r|r.id==id);
        if let Some(i)=found {
            if self.repairs[i].intent!=intent {return Err(NativeRepairError::IntentConflict);}
            if self.repairs[i].terminal() {return Ok(self.repairs[i].receipt());}
        }
        self.quiescent()?;
        if self.endpoint.is_some() {return Err(NativeRepairError::Healthy);}
        if intent!=self.repair_intent()? {return Err(NativeRepairError::InvalidIntent);}
        if self.repairs.iter().any(|r|r.id!=id&&!r.terminal()) {return Err(NativeRepairError::Competing);}
        let i=if let Some(i)=found {i} else {
            if self.repairs.len()==CAPACITY {return Err(NativeRepairError::Capacity);}
            let mut stages=Vec::with_capacity(4);stages.push(NativeRepairStage::Prepared);
            self.repairs.push(Repair {id,intent,stage:NativeRepairStage::Prepared,paid_ticks:0,
                creations:0,object:None,stages});self.repairs.len()-1
        };
        if self.repairs[i].stage==NativeRepairStage::Prepared {
            let need=Need::observe(&self.session.owner.metabolism).map_err(|_|NativeRepairError::Uncertain)?;
            if need.atp_ticks<PRICE {
                self.repairs[i].stage=NativeRepairStage::DeclinedUnpaid;
                self.repairs[i].stages.push(NativeRepairStage::DeclinedUnpaid);
                return Ok(self.repairs[i].receipt());
            }
            let permit=NativeRepairAuthorization {owner_key:self.session.controller.owner_key.clone(),
                world:self.world,custody:self.custody,epoch:self.session.config.epoch,id,
                old:self.repairs[i].intent.old,new:self.repairs[i].intent.new};
            let result=self.session.controller.pay_repair_boundary(&mut self.session.owner.metabolism,
                RepairAuthorization::from_native(permit));
            // A real debit remains visible even if its readback retired the owner.
            if self.session.controller.boundary_payment_recorded(id) {
                self.repairs[i].paid_ticks=PRICE;self.repairs[i].stage=NativeRepairStage::Paid;
                self.repairs[i].stages.push(NativeRepairStage::Paid);
            }
            if result.is_err() {self.session.retired=true;return Err(NativeRepairError::Uncertain);}
            if cut==NativeRepairCut::AfterPaid {return Err(NativeRepairError::Interrupted);}
        }
        if self.repairs[i].stage==NativeRepairStage::Paid {
            let token=NativeEndpointToken {owner:self.owner,world:self.world,custody:self.custody,slot:0,
                generation:self.repairs[i].intent.new};
            self.repairs[i].object=Some(Endpoint {token,repair_id:Some(id)});
            self.repairs[i].creations+=1;self.repairs[i].stage=NativeRepairStage::ConstructedInactive;
            self.repairs[i].stages.push(NativeRepairStage::ConstructedInactive);
            if cut==NativeRepairCut::AfterConstructed {return Err(NativeRepairError::Interrupted);}
        }
        if self.repairs[i].stage==NativeRepairStage::ConstructedInactive {
            assert!(self.endpoint.is_none());assert_eq!(self.repairs[i].paid_ticks,PRICE);
            self.endpoint=self.repairs[i].object.take();self.damaged=None;
            self.repairs[i].stage=NativeRepairStage::Activated;
            self.repairs[i].stages.push(NativeRepairStage::Activated);
        }
        Ok(self.repairs[i].receipt())
    }
    /// Read-only evidence; raw grid/weights are exact bits, not a full checkpoint.
    /// Does not cover hidden native RNG, caches, other organs or process state.
    pub fn audit_snapshot(&self)->Value {
        let s=&self.session;let c=&s.controller;let org=&s.owner;
        let field=org.field_heart.as_ref().map(|f|json!({
            "grid_shape":f.nca.grid.shape(),"grid_bits":f.nca.grid.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "perception_shape":f.nca.perception_w.shape(),"perception_bits":f.nca.perception_w.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "update_shape":f.nca.update_w.shape(),"update_bits":f.nca.update_w.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "settle_steps":f.settle_steps,"input_gain_bits":f.input_gain.to_bits()}));
        let factor=org.active_inference.as_ref().and_then(|a|a.resource_factor.as_ref())
            .map(|f|json!({"wire":f,"active":f.active()}));
        // Explicit borrowed observation, not the forbidden legacy checkpoint
        // codec and not a removable/cloneable authority or model import.
        let aif=org.active_inference.as_ref().map(|a|json!({
            "n_states":a.n_states,"n_observations":a.n_observations,"n_actions":a.n_actions,
            "likelihood":a.likelihood,"transitions":a.transitions,"preference":a.preference,
            "posterior":a.posterior,"hard_prior":a.hard_prior,"hard_prior_weight":a.hard_prior_weight,
            "total_observations":a.total_observations,"total_efe_computations":a.total_efe_computations,
            "total_actions_selected":a.total_actions_selected,"total_bmr_passes":a.total_bmr_passes}));
        let percept=match c.resource_percept_before_run_cycle(org) {
            Ok(p)=>json!({"ok":p.metadata()}),Err(e)=>json!({"error":format!("{e:?}")})};
        let value=json!({"owner":self.owner,"owner_key":c.owner_key,"world":self.world,"custody":self.custody,
            "owner_cycle":org.cycle,"metabolism":org.metabolism,"field":field,
            "aif_readonly_projection":aif,"factor":factor,
            "rows":c.rows,"world_ledger":c.world.checkpoint(&org.metabolism),
            "policy_rng":c.rng.recipe(),"provider_rng":s.provider.recipe(),
            "controller_pending":c.pending.is_some(),"feedback_pending":c.aif_step.is_some(),
            "controller_retired":c.retired,"session_retired":s.retired,
            "boundary_debits":c.boundary_debits,"percept":percept,
            "endpoint":self.endpoint,"damaged":self.damaged,"repairs":self.repairs,
            "pending_operation":self.pending,"operations":self.operations.iter().map(|o|operation_value(o)).collect::<Vec<_>>()});
        #[cfg(feature="native-owned-repair-choice-v1")]
        {
            let mut value=value;
            value["owned_repair_choice"]=json!(self.owned_repair_choice.as_ref());
            value
        }
        #[cfg(not(feature="native-owned-repair-choice-v1"))]
        value
    }
}
fn operation_value(o:&Operation)->Value {
    let value=json!({
                "id":o.id,"token":o.token,"stage":o.stage,
                "report":o.report.as_ref().map(report_value),
                "failure":o.failure.as_ref().map(|e|json!({"error":format!("{:?}",e.error),
                    "native":e.native,"committed_resource":e.committed_resource,
                    "observed_uncommitted_resource":e.observed_uncommitted_resource}))});
    #[cfg(feature="native-damaged-idle-v1")]
    {
        let mut value=value;
        value["authority"]=match (o.token,o.damaged_generation) {
            (Some(token),None)=>json!({"kind":"Endpoint","token":token}),
            (None,Some(generation))=>json!({"kind":"DamagedIdle","generation":generation}),
            _=>unreachable!("operation authority must have exactly one owner"),
        };
        value
    }
    #[cfg(not(feature="native-damaged-idle-v1"))]
    value
}
fn support_value(s:ResourceSupport)->Value {match s {
    ResourceSupport::PriorOnly=>json!({"kind":"PriorOnly"}),
    ResourceSupport::Observed {successes,failures}=>json!({"kind":"Observed","successes":successes,"failures":failures})}}
fn decision_value(d:&ResourceDecisionReadout)->Value {json!({"action":d.action,"reason":d.reason,
    "score":d.score,"support":support_value(d.support),"predicted_success":d.predicted_success,
    "extrinsic_request_minus_idle":d.extrinsic_request_minus_idle,
    "parameter_information_nats":d.parameter_information_nats,
    "total_request_minus_idle":d.total_request_minus_idle,"eta":d.epistemic_coefficient})}
fn report_value(r:&ResourceOwnerStep)->Value {let c=&r.controls;json!({
    "native":r.native,"input":r.input,"resource":r.resource,
    "support_after":support_value(r.support_after),"controls":{"cycle":c.cycle,
        "revision_before":c.revision_before,"actual_mode":format!("{:?}",c.actual_mode),
        "eta1":decision_value(&c.eta1),"eta0":decision_value(&c.eta0),
        "eta1_sham":decision_value(&c.eta1_sham),"frozen_prior":decision_value(&c.frozen_prior)}})}
