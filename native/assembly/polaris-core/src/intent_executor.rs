//! Intent model transition. Only the caller's checked native Lease publishes it.
use super::{graph,port};
use serde_json::Value;
pub const PROFILE:&str="nintent1-explicit-maintenance-v1";
pub const TIMED_PROFILE:&str=graph::TIMED_PROFILE;
#[derive(Clone,Copy)]
pub struct Authority {pub identity:[u8;32],pub epoch:u64,pub operation:u64}
#[derive(serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Execution {
    pub profile:String,pub id:u64,pub proposal:Option<graph::IntentAttempt>,
    pub endpoint_before:Value,pub endpoint_after:Value,pub fee:f32,
    pub repair:Option<port::RepairReceipt>,pub hm_before_service:Option<String>,pub hm_after_service:Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub think_v1:Option<super::native_think::Execution>,
}
fn need(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(format!("INTENT_EXECUTOR: {s}"))}}
fn val<T:serde::Serialize>(x:&T)->Value {serde_json::to_value(x).unwrap()}
#[cfg(test)]
pub fn cycle(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    cycle_timed(g,ep,auth,incoming,phase,false)
}
pub fn cycle_timed(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>,receipt_first:bool)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    let clock=g.clock_profile();
    cycle_with_clock(g,ep,auth,incoming,phase,receipt_first,clock)
}
pub fn cycle_with_clock(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>,receipt_first:bool,
    clock:Option<super::temporal::ClockPolicy>)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    cycle_context(g,ep,auth,incoming,phase,receipt_first,clock,None)
}
// Internal imaginary rollout: fixed valuation end, no native receipt or publishing callback.
pub fn cycle_model_until(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,end:usize)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    g.reject_environment_model()?;
    let clock=g.clock_profile();
    cycle_context(g,ep,auth,None,&mut |_,_,_|Ok(()),true,clock,Some(end))
}
fn cycle_context(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>,receipt_first:bool,
    clock:Option<super::temporal::ClockPolicy>,model_end:Option<usize>)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    cycle_environment_context(g,ep,auth,incoming,phase,receipt_first,clock,model_end,None)
}
pub fn cycle_cenv(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>,
    clock:Option<super::temporal::ClockPolicy>,environment:&graph::EnvironmentSpec)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    cycle_environment_context(g,ep,auth,incoming,phase,true,clock,None,Some(environment))
}
fn cycle_environment_context(g:&mut graph::GraphLife,ep:&mut port::Endpoint,auth:Authority,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>,receipt_first:bool,
    clock:Option<super::temporal::ClockPolicy>,model_end:Option<usize>,environment:Option<&graph::EnvironmentSpec>)
    ->Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    g.check_environment_context(environment)?;
    need(!receipt_first || g.supports_receipt_timing(),"timed profile requires HMix child")?;
    ep.check_operation(auth.operation).map_err(|e|format!("operation {e:?}"))?;
    ep.validate(auth.identity,auth.epoch).map_err(|e|format!("authority {e:?}"))?;
    let end=g.horizon_for(clock)?;
    need(!g.dead() && g.t()<model_end.unwrap_or(end) && model_end.map_or(true,|h|h<=end),"terminal graph")?;
    need(g.atp().is_finite() && g.atp()>=0.0 && g.atp()<=200.0 && (g.atp()*2.0).fract()==0.0,"unsupported ATP grid")?;
    let before=val(ep);let view=graph::ExecutorView{uses:ep.uses};
    let can_service=ep.wants_repair((g.atp()-1.0).max(0.0) as f32);
    let(mut begun,mut maintain)=(false,false);
    let mut gate=|p:&graph::IntentProposal|->Result<(),String> {
        match p.kind {
            graph::IntentKind::Maintain=>{need(can_service && p.action=="Idle","service admission")?;maintain=true;Ok(())},
            graph::IntentKind::Request=>{
                if p.action=="Idle" {return Ok(());}
                let token=ep.token().map_err(|e|format!("endpoint {e:?}"))?;
                ep.begin_request(token,auth.operation).map_err(|e|format!("request {e:?}"))?;
                begun=true;Ok(())
            }
        }
    };
    let(step,consumption,proposal)=g.cycle_intent_environment_context(view,&mut gate,receipt_first,incoming,clock,model_end,environment)?;
    drop(gate);
    if begun {ep.finish_request(auth.operation).map_err(|e|format!("finish {e:?}"))?;}
    let hm_before=g.receipt_hm_hash()?;
    let(mut fee,mut repair)=(0.0,None);
    if maintain {
        need(!begun && step.action=="Idle","exclusive service")?;
        let initial=g.atp() as f32;let mut atp=initial;
        need(ep.repair(auth.operation,&mut atp,port::Cut::AfterPaid)==Err(port::Error::Interrupted),"paid stage")?;
        need(initial-atp==port::PRICE,"one payment")?;
        g.charge_service_fee(port::PRICE as f64)?;
        need(g.atp()==atp as f64 && g.receipt_hm_hash()?==hm_before,"fee does not teach")?;
        phase(g,ep,ep.repairs.last().ok_or("repair missing")?)?;
        need(ep.repair(auth.operation,&mut atp,port::Cut::AfterConstructed)==Err(port::Error::Interrupted),"constructed stage")?;
        need(g.atp()==atp as f64,"no second charge")?;
        phase(g,ep,ep.repairs.last().ok_or("repair missing")?)?;
        let r=ep.repair(auth.operation,&mut atp,port::Cut::None).map_err(|e|format!("activate {e:?}"))?;
        need(r.stage==port::Stage::Activated && r.paid==port::PRICE && r.created==1 && g.atp()==atp as f64,"one activation")?;
        phase(g,ep,&r)?;fee=port::PRICE;repair=Some(r);
    }
    let hm_after=g.receipt_hm_hash()?;need(hm_before==hm_after,"service cannot teach")?;
    Ok((g.service_view(step.action),consumption,Execution{profile:if receipt_first{TIMED_PROFILE}else{PROFILE}.into(),id:auth.operation,proposal,
        endpoint_before:before,endpoint_after:val(ep),fee,repair,hm_before_service:hm_before,hm_after_service:hm_after,think_v1:None}))
}
