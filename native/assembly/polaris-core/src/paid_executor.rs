//! A private model transaction. Only the caller's completed Lease can publish it.
use super::{graph,port};
use serde::{Serialize,Deserialize};
use serde_json::Value;
pub(super) const PROFILE:&str="nrepair1-paid-model-executor-v1";
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Execution {
    pub profile:String,pub id:u64,pub mode:String,pub proposal:Option<graph::DispatchAttempt>,
    pub endpoint_before:Value,pub endpoint_after:Value,pub fee:f32,
    pub repair:Option<port::RepairReceipt>,
    pub hm_before_service:Option<String>,pub hm_after_service:Option<String>,
}
#[cfg(test)]
fn need(v:bool,s:&str)->Result<(),String>{if v{Ok(())}else{Err(format!("PAID_EXECUTOR: {s}"))}}
#[cfg(test)]
fn value(e:&port::Endpoint)->Value {serde_json::to_value(e).expect("endpoint serializer")}
#[cfg(test)]
pub(super) fn cycle(g:&mut graph::GraphLife,ep:&mut port::Endpoint,id:u64,
    incoming:Option<(&graph::ReceiptAnchor,&[u8],&graph::OutcomeReceipt)>,
    phase:&mut dyn FnMut(&graph::GraphLife,&port::Endpoint,&port::RepairReceipt)->Result<(),String>)
    -> Result<(graph::GraphStep,Option<graph::ReceiptConsumption>,Execution),String> {
    let before=value(ep);
    let maintenance=ep.wants_repair((g.atp()-1.0).max(0.0) as f32);
    let mut begun=false;
    let mut gate=|a:&str|->Result<(),String>{
        if maintenance {return Err("MAINTENANCE_SELECTED".into());}
        if a=="Idle" {return Ok(());}
        let token=ep.token().map_err(|e|format!("endpoint {e:?}"))?;
        ep.begin_request(token,id).map_err(|e|format!("endpoint {e:?}"))?;
        begun=true;Ok(())
    };
    let (step,consumption,attempt)=if let Some((anchor,event,receipt))=incoming {
        let(s,r,a)=g.cycle_from_receipt_gated(anchor,event,receipt,&mut gate)?;(s,Some(r),a)
    }else{let(s,a)=g.cycle_gated(&mut gate);(s,None,a)};
    drop(gate);
    if begun {ep.finish_request(id).map_err(|e|format!("finish {e:?}"))?;}
    let hm_before=g.receipt_hm_hash()?;
    let (mode,fee,repair)=if maintenance {
        need(!begun && step.action=="Idle" && attempt.as_ref().is_some_and(|p|!p.admitted),"maintenance exclusivity")?;
        let initial=g.atp() as f32;let mut atp=initial;
        need(ep.repair(id,&mut atp,port::Cut::AfterPaid)==Err(port::Error::Interrupted),"paid stage")?;
        need(initial-atp==port::PRICE,"one payment")?;
        g.charge_service_fee(port::PRICE as f64)?;
        need(g.atp()==atp as f64 && g.receipt_hm_hash()?==hm_before,"fee does not teach")?;
        phase(g,ep,ep.repairs.last().ok_or("repair missing")?)?;
        need(ep.repair(id,&mut atp,port::Cut::AfterConstructed)==Err(port::Error::Interrupted),"constructed stage")?;
        need(g.atp()==atp as f64,"no second charge")?;
        phase(g,ep,ep.repairs.last().ok_or("repair missing")?)?;
        let r=ep.repair(id,&mut atp,port::Cut::None).map_err(|e|format!("activate {e:?}"))?;
        need(r.stage==port::Stage::Activated && r.paid==port::PRICE && r.created==1 && g.atp()==atp as f64,"one activation")?;
        phase(g,ep,&r)?;
        ("Repair",port::PRICE,Some(r))
    } else if begun {("Request",0.0,None)}
    else if attempt.as_ref().is_some_and(|p|!p.admitted) {("Refused",0.0,None)}
    else {("Idle",0.0,None)};
    let hm_after=g.receipt_hm_hash()?;need(hm_before==hm_after,"service cannot update learner")?;
    let step=g.service_view(step.action);
    Ok((step,consumption,Execution{profile:PROFILE.into(),id,mode:mode.into(),proposal:attempt,
        endpoint_before:before,endpoint_after:value(ep),fee,repair,
        hm_before_service:hm_before,hm_after_service:hm_after}))
}
