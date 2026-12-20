//! Read-only endpoint transition validation. Copies here are data, not capabilities.
use super::{paid,port};
use serde_json::Value;
fn need(v:bool,s:&str)->Result<(),String>{if v{Ok(())}else{Err(format!("EXECUTION_BINDING: {s}"))}}
pub(super) fn check(before:&port::Endpoint,after:&port::Endpoint,event:&Value)->Result<(),String>{
 let x:paid::Execution=serde_json::from_value(event["execution_v1"].clone()).map_err(|e|e.to_string())?;
 need(x.profile==paid::PROFILE && event["operation"]==x.id,"profile/operation")?;
 need(x.endpoint_before==serde_json::to_value(before).map_err(|e|e.to_string())?
   && x.endpoint_after==serde_json::to_value(after).map_err(|e|e.to_string())?,"endpoint binding")?;
 need(x.hm_before_service==x.hm_after_service,"service learner unchanged")?;
 if !event["receipt_consumption"].is_null(){
  need(serde_json::to_value(&x.hm_after_service).unwrap()==event["receipt_consumption"]["hm_after_sha256"],"consumption learner binding")?;
 }
 let mut expected:port::Endpoint=serde_json::from_value(x.endpoint_before.clone()).map_err(|e|e.to_string())?;
 let action=event["action"].as_str().ok_or("execution action")?;
 match x.mode.as_str(){
  "Repair"=>{
   need(action=="Idle" && x.fee==port::PRICE,"repair action/fee")?;
   let p=x.proposal.as_ref().ok_or("repair proposal")?;
   need(!p.admitted && p.error.as_deref()==Some("MAINTENANCE_SELECTED"),"maintenance admission")?;
   let mut atp=event["atp_after_native"].as_f64().ok_or("repair ATP")? as f32;
   need(expected.wants_repair(atp),"repair local policy")?;
   let r=expected.repair(x.id,&mut atp,port::Cut::None).map_err(|e|format!("repair transition {e:?}"))?;
   need(Some(r)==x.repair && event["atp_after_effect"]==atp,"repair record/price")?;
  },
  "Request"=>{
   let p=x.proposal.as_ref().ok_or("request proposal")?;
   need(p.admitted && p.error.is_none() && p.proposed==action && action!="Idle" && x.fee==0.0 && x.repair.is_none(),"request admission")?;
   let t=expected.token().map_err(|e|format!("token {e:?}"))?;
   expected.begin_request(t,x.id).map_err(|e|format!("begin {e:?}"))?;
   expected.finish_request(x.id).map_err(|e|format!("finish {e:?}"))?;
  },
  "Refused"=>{
   let p=x.proposal.as_ref().ok_or("refused proposal")?;
   need(action=="Idle" && !p.admitted && x.fee==0.0 && x.repair.is_none(),"refused effect")?;
   let result=expected.token().and_then(|t|expected.begin_request(t,x.id));
   let error=result.err().ok_or("unexpected refusal of a valid endpoint")?;
   need(p.error==Some(format!("endpoint {error:?}")),"exact refusal")?;
  },
  "Idle"=>{
   need(x.fee==0.0 && x.repair.is_none(),"idle financial state")?;
   need(if action=="DeadAtBase" {x.proposal.is_none()}else{
    action=="Idle" && x.proposal.as_ref().is_some_and(|p|p.admitted && p.proposed=="Idle" && p.error.is_none())
   },"idle action")?;
  },
  _=>return Err("unknown executor mode".into()),
 }
 need(serde_json::to_value(&expected).unwrap()==x.endpoint_after,"exact endpoint transition")
}
