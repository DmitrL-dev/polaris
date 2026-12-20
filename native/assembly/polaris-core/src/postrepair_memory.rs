//! Finite policy intervention; no owner/world/learner replacement.
use super::*;
use crate::active_inference::resource::Support;
use crate::field_action_session::ExperienceChoiceReason;
use crate::internal_resource_choice::{Pending, FIELD_LEN, CONTEXT_LEN};
use sha2::{Digest,Sha256};
#[derive(Clone,Copy)]
enum PolicyView<'a>{Acquired,FrozenPrior(&'a ResourceFactor),ConstantRequest,ConstantIdle}
impl PolicyView<'_>{fn name(self)->&'static str{match self{Self::Acquired=>"Acquired",Self::FrozenPrior(_)=>"FrozenPrior",Self::ConstantRequest=>"ConstantRequest",Self::ConstantIdle=>"ConstantIdle"}}}
fn model_trace(d:&Decision)->Value{
    let (support,successes,failures)=match d.support{Support::PriorOnly=>("PriorOnly",0,0),Support::Observed{successes,failures}=>("Observed",successes,failures)};
    json!({"support":support,"successes":successes,"failures":failures,"predicted_success":d.predicted_success,"score":d.score,"extrinsic_request_minus_idle":d.extrinsic_request_minus_idle,"parameter_information_nats":d.parameter_information_nats,"total_request_minus_idle":d.total_request_minus_idle,"epistemic_coefficient":d.epistemic_coefficient})
}
// Compression affects diagnostic serialization only, not the actual history.
pub(super) fn compact_rows(rows:&[Row])->Value{
    Value::Array(rows.iter().map(|r|{
        let mut digest=Sha256::new();for value in &r.context{digest.update(value.to_bits().to_le_bytes());}
        json!({"choice":r.choice,"draws":r.draws,"actual":r.actual,"net":r.net,"context":{"length":r.context.len(),"sha256_le_f64":format!("{:x}",digest.finalize()),"field_all_positive_zero":r.context.len()==CONTEXT_LEN&&r.context[..FIELD_LEN].iter().all(|x|x.to_bits()==0),"need_tail":r.context.get(FIELD_LEN..)}})
    }).collect())
}
impl Controller{
    // Guard equals the existing component chooser. Prior numeric selection sees
    // initial counts; live factor provides identity/prefix/budget admission only.
    fn choose_postrepair_view(&mut self,m:&Metabolism,aif:&mut ActiveInferenceLoop,context:StationaryContext,caps:LocalCapabilities,view:PolicyView<'_>)->Result<(Choice,Value),Error>{
        if self.retired{return Err(Error::Retired);}
        if self.pending.is_some()||self.aif_step.is_some(){return Err(Error::Pending);}
        if !self.aif_profile_present{return Err(Error::AifUnknown);}
        if self.rows.len()>=EXPERIENCE_CAPACITY{return Err(Error::Capacity);}
        if m.cycle<=self.last_choice_cycle{return Err(Error::Cycle);}
        if self.world.poison().is_some()||self.world.revision()!=self.rows.len() as u64{return Err(Error::Mismatch);}
        if self.rng.draw_count()!=3*self.rows.len() as u64{return Err(Error::Rng);}
        let need=Need::observe(m)?;
        let step=PreparedResourceStep{context,certificate:self.world.full_batch_certificate(m,self.world.revision()).map_err(|_|Error::AifUnknown)?.into()};
        aif.preflight_resource(&self.owner_key,self.world.revision(),&step).map_err(|_|Error::AifUnknown)?;
        self.rows.try_reserve(1).map_err(|_|Error::Allocation)?;
        let mut row_context=Vec::new();row_context.try_reserve_exact(CONTEXT_LEN).map_err(|_|Error::Allocation)?;
        row_context.resize(FIELD_LEN,0.0);row_context.extend_from_slice(&need.coordinates());
        let mut rng=self.rng.clone();let draws=rng.next_choice()?;
        let decision=match view{
            PolicyView::Acquired=>Some(aif.decide_resource(&self.owner_key,self.world.revision(),&step,caps,draws.tie,true).map_err(|_|Error::AifUnknown)?),
            PolicyView::FrozenPrior(prior)=>{
                if prior.observation_count()!=0{return Err(Error::AifUnknown);}
                let live=aif.resource_factor.as_ref().ok_or(Error::AifUnknown)?;
                let d=live.previous_model_control(prior,&self.owner_key,self.world.revision(),&step,caps,draws.tie).map_err(|_|Error::AifUnknown)?;
                if d.support!=Support::PriorOnly{return Err(Error::AifUnknown);}
                Some(d)
            },PolicyView::ConstantRequest|PolicyView::ConstantIdle=>None,
        };
        let(action,reason,score)=if let Some(d)=&decision{(d.action,d.reason,Some(d.score))}else{match view{
            PolicyView::ConstantRequest if caps.absorption=>(Action::RequestLocalAbsorption,ExperienceChoiceReason::PostRepairConstantRequest,None),
            PolicyView::ConstantIdle if caps.idle=>(Action::Idle,ExperienceChoiceReason::PostRepairConstantIdle,None),_=>return Err(Error::AifUnknown),
        }};
        let choice=Choice{channel:ChannelKind::AifBetaResourceV1,sequence:self.rows.len() as u64+1,cycle:m.cycle,action,reason,score,need};
        let trace=json!({"policy_mode":view.name(),"choice":choice,"draws":draws,"capabilities":{"idle":caps.idle,"absorption":caps.absorption},"model":decision.as_ref().map(model_trace),"selection_boundary":"before_provider_draw_and_effect"});
        self.pending=Some(Pending{choice:choice.clone(),context:row_context,draws,memory_revision:self.rows.len() as u64,atp_bits:m.atp.to_bits(),capacity_bits:m.atp_max.to_bits(),world_revision:self.world.revision(),reserve_before:self.world.reserve_ticks(),dissipated_before:self.world.dissipated_ticks(),observed:None});
        self.aif_step=Some(step);self.rng=rng;self.last_choice_cycle=m.cycle;Ok((choice,trace))
    }
}
impl ResourceSession{
    fn prepare_postrepair_view(&mut self,view:PolicyView<'_>)->Result<(Choice,Value),Error>{
        self.require_quiescent()?;let context=self.view()?.stationary_context();let previous_cycle=self.metabolism.cycle;
        self.metabolism.cycle=previous_cycle.checked_add(1).ok_or(Error::Cycle)?;
        let result=self.controller.choose_postrepair_view(&self.metabolism,&mut self.aif,context,capabilities(),view);
        if result.is_err(){self.metabolism.cycle=previous_cycle;}result
    }
}
impl Owner{
    fn dispatch_postrepair_view(&mut self,t:Token,id:u64,view:PolicyView<'_>,trace:&mut Value)->R<()>{
        self.check_token(t)?;if self.pending.is_some(){return Err(Fault::Pending);}
        if self.operations.iter().any(|o|o.id==id){return Err(Fault::Duplicate);}
        if self.operations.len()==self.operation_limit{return Err(Fault::Capacity);}
        self.session.require_quiescent().map_err(|_|Fault::Uncertain)?;
        trace["pre_choice"]=self.state();let i=self.operations.len();
        self.operations.push(Operation{id,token:t,stage:OperationStage::InFlight,report:None,learner_accepted:false,delivered:false});self.pending=Some(i);
        let(choice,selection)=self.session.prepare_postrepair_view(view).map_err(|_|Fault::Mechanical)?;
        trace["selection"]=selection;trace["published"]=self.state();
        // No provider result or action rewrite enters the chooser.
        let condition=self.session.provider.next_condition().map_err(|_|Fault::Mechanical)?;
        let report=self.session.controller.apply_pending_mechanics(&mut self.session.metabolism,&choice,condition).map_err(|_|Fault::Mechanical)?;
        self.operations[i].report=Some(report);self.operations[i].stage=OperationStage::Committed;
        trace["after_effect"]=self.state();self.learn(i)?;self.settle(id)?;
        trace["after_feedback"]=self.state();Ok(())
    }
    fn reject_prior_probe(&mut self,label:&str,prior:&ResourceFactor)->(Value,bool){
        let before=self.state();let result=self.session.prepare_postrepair_view(PolicyView::FrozenPrior(prior));
        let after=self.state();let passed=result.is_err()&&before==after;
        (json!({"kind":label,"presented_prior":{"wire":prior,"active":prior.active()},"result_ok":result.is_ok(),"error":result.err().map(|e|format!("{e:?}")),"before":before,"after":after}),passed)
    }
}
fn run_case(mut owner:Owner,prior:&ResourceFactor,peer_prior:&ResourceFactor,law_name:&str,arm:&str,acquisition:usize)->Value{
    let mut trace=json!({"law":law_name,"arm":arm,"acquisition_planned":acquisition,"initial":owner.state(),"prior_capture":{"wire":prior,"active":prior.active()},"admission_controls":[],"evaluation":{},"error":null,"stage":"acquisition"});
    let result=(||->R<()>{
        let old_token=owner.token()?;for id in 1..=acquisition{owner.dispatch(old_token,id as u64,ActionFault::None)?;}
        trace["acquired"]=owner.state();trace["stage"]=json!("damage_or_sham");
        if arm!="S-A"{owner.damage()?;}trace["after_damage"]=owner.state();
        if arm.starts_with("R-"){
            trace["stage"]=json!("repair");let intent=owner.intent();let receipt=owner.repair(1,intent,RepairFault::None)?;
            trace["repair_receipt"]=json!(receipt);if receipt.stage!=Stage::Activated{return Err(Fault::Uncertain);}
        }
        trace["after_repair"]=owner.state();trace["stage"]=json!("prior_admission_controls");
        let inactive:ResourceFactor=serde_json::from_value(serde_json::to_value(prior).unwrap()).unwrap();
        let nonempty=owner.session.aif.resource_factor.as_ref().unwrap().clone();let mut probes=Vec::new();
        for(label,candidate)in[("foreign_initial_prior",peer_prior),("inactive_wire_prior",&inactive),("nonempty_acquired_as_prior",&nonempty)]{
            let(probe,passed)=owner.reject_prior_probe(label,candidate);probes.push(probe);trace["admission_controls"]=json!(probes);
            if !passed{return Err(Fault::Uncertain);}
        }
        trace["stage"]=json!("first_evaluation");
        if arm=="D"{
            let before=owner.state();let refused=owner.dispatch(old_token,acquisition as u64+1,ActionFault::None);let after=owner.state();
            trace["evaluation"]=json!({"kind":"revoked_attempt","presented_token":old_token,"before":before,"after":after,"result_ok":refused.is_ok(),"error":refused.as_ref().err().map(|e|format!("{e:?}"))});
            if refused!=Err(Fault::Revoked)||before!=after{return Err(Fault::Uncertain);}
        }else{
            let view=match arm{"R-A"|"S-A"=>PolicyView::Acquired,"R-P"=>PolicyView::FrozenPrior(prior),"R-Q"=>PolicyView::ConstantRequest,"R-I"=>PolicyView::ConstantIdle,_=>return Err(Fault::Unknown)};
            let token=owner.token()?;trace["evaluation"]=json!({"kind":"actual_first_choice","token":token});
            owner.dispatch_postrepair_view(token,acquisition as u64+1,view,&mut trace["evaluation"])?;
        }Ok(())
    })();
    trace["result_ok"]=json!(result.is_ok());trace["error"]=json!(result.err().map(|e|format!("{e:?}")));trace["final"]=owner.state();
    if trace["result_ok"]==true{trace["stage"]=json!("completed");}trace
}
pub fn run()->Value{
    // Prior DATA carries no Owner/Endpoint/Provider/Metabolism authority.
    let mut fixtures=Vec::new();
    for(law,label,n)in[(StationaryLaw::Blocked,"B",17),(StationaryLaw::FullPass,"G",1)]{
        for arm in["R-A","R-P","R-Q","R-I","S-A","D"]{
            let owner=Owner::new_config(100+fixtures.len() as u8,128.0,law,18,true);
            let prior=owner.session.aif.resource_factor.as_ref().unwrap().clone();fixtures.push((owner,prior,label,arm,n));
        }
    }
    let peer_priors:Vec<ResourceFactor>=fixtures.iter().map(|f|f.1.clone()).collect();let mut cases=Vec::new();
    for(index,(owner,prior,law,arm,n))in fixtures.into_iter().enumerate(){cases.push(run_case(owner,&prior,&peer_priors[(index+1)%12],law,arm,n));}
    json!({"schema":"postrepair-memory/1","protocol":"POSTREPAIR1","scope":"finite_component_first_choice_live_owner_logical_journal","ticks_per_energy":TICKS_PER_ENERGY,"initializations":12,"organism_births":0,"nca_forwards":0,"nca_updates":0,"policy_seed":73,"provider_seed":73,"metric_A_delta_energy":0.5,"cases":cases})
}
