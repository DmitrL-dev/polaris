//! Validate recorded intent effects, not the truth of the policy's source estimates.
use super::{budget,graph,intent_executor,port};
use serde_json::Value;
fn need(v:bool,s:&str)->Result<(),String>{if v{Ok(())}else{Err(format!("INTENT_BINDING: {s}"))}}
fn number(v:&Value)->Result<f64,String>{let n=v.as_f64().ok_or("ATP missing")?;
    need(n.is_finite() && (0.0..=200.0).contains(&n) && (n*2.0).fract()==0.0,"ATP grid")?;Ok(n)}
pub(super) fn check(before:&port::Endpoint,after:&port::Endpoint,event:&Value)->Result<(),String>{
    check_with_clock(before,after,event,None)
}
pub(super) fn check_with_clock(before:&port::Endpoint,after:&port::Endpoint,event:&Value,clock:Option<super::temporal::ClockPolicy>)->Result<(),String>{
    let t=u32::try_from(event["cycle"].as_u64().ok_or("cycle missing")?).map_err(|_|"cycle overflow")?;
    let prior=t.checked_sub(1).ok_or("cycle zero")?;
    let end=match clock {
        None=>{need(t<=400 && event["continuation_v1"].is_null(),"legacy event clock")?;400},
        Some(c@super::temporal::ClockPolicy::Rolling399After400{})=>{
            need(t>400 && event["continuation_v1"]["clock"]==serde_json::to_value(c).map_err(|e|e.to_string())?,"continued event clock")?;
            c.valuation_end(prior)?
        },
        _=>return Err("unsupported intent validation clock".into()),
    };
    let x:intent_executor::Execution=serde_json::from_value(event["execution_v1"].clone()).map_err(|e|e.to_string())?;
    need((x.profile==intent_executor::PROFILE || x.profile==intent_executor::TIMED_PROFILE) && event["operation"]==x.id,"profile/operation")?;
    need(x.endpoint_before==serde_json::to_value(before).map_err(|e|e.to_string())?
        && x.endpoint_after==serde_json::to_value(after).map_err(|e|e.to_string())?,"endpoint binding")?;
    need(x.hm_before_service==x.hm_after_service,"service learner unchanged")?;
    if !event["receipt_consumption"].is_null(){
        need(serde_json::to_value(&x.hm_after_service).unwrap()==event["receipt_consumption"]["hm_after_sha256"],"receipt learner binding")?;
    }
    let pre=number(&event["atp_before_native"])?;
    let post=number(&event["atp_after_native"])?;
    let final_atp=number(&event["atp_after_effect"])?;
    need(post==(pre-1.0).max(0.0),"native base")?;
    need(event["base_cost"]==pre-post && event["graph_net"]==final_atp-post,"event ledger")?;
    let mut expected:port::Endpoint=serde_json::from_value(x.endpoint_before.clone()).map_err(|e|e.to_string())?;
    expected.check_operation(x.id).map_err(|e|format!("operation {e:?}"))?;
    let action=event["action"].as_str().ok_or("action missing")?;
    if x.think_v1.is_some() {
        return super::native_think::check_effect(before,after,event,&x,pre,post,final_atp);
    }
    need(action!="Think","Think requires explicit execution kind")?;
    if let Some(p)=x.proposal.as_ref(){
        need(post>0.0 && action!="DeadAtBase","decision requires living post-base state")?;
        if let Some(q)=p.proposal.quote.as_ref(){
            let d=u32::try_from(q.move_cost_half).map_err(|_|"distance overflow")?;
            let ready=u32::try_from(q.harvest_tick).map_err(|_|"quote horizon overflow")?;
            let priced=budget::route_quote_until(end,prior,(pre*2.0) as u32,before.uses,d,ready)?;
            need(*q==priced,"quote arithmetic on previous ATP/wear")?;
        }
        if p.admitted {
            need(p.error.is_none() && p.proposal.action==action,"admitted action")?;
            match p.proposal.kind {
                graph::IntentKind::Maintain=>{
                    need(action=="Idle" && x.fee==port::PRICE && expected.wants_repair(post as f32),"maintain admission/fee")?;
                    let mut atp=post as f32;
                    let r=expected.repair(x.id,&mut atp,port::Cut::None).map_err(|e|format!("repair {e:?}"))?;
                    need(Some(r)==x.repair && final_atp==atp as f64,"one repair/charge")?;
                },
                graph::IntentKind::Request=>{
                    need(x.fee==0.0 && x.repair.is_none(),"request cannot repair")?;
                    if action=="Idle" {need(final_atp==post,"idle has no resource effect")?;}
                    else {
                        let token=expected.token().map_err(|e|format!("token {e:?}"))?;
                        expected.begin_request(token,x.id).map_err(|e|format!("request {e:?}"))?;
                        expected.finish_request(x.id).map_err(|e|format!("finish {e:?}"))?;
                    }
                },
            }
        } else {
            need(action=="Idle" && final_atp==post && x.fee==0.0 && x.repair.is_none(),"refusal cannot act or charge")?;
            let error=match p.proposal.kind {
                graph::IntentKind::Maintain=>{
                    need(!expected.wants_repair(post as f32) || p.proposal.action!="Idle","unexpected service refusal")?;
                    "INTENT_EXECUTOR: service admission".to_string()
                },
                graph::IntentKind::Request=>{
                    need(p.proposal.action!="Idle","Idle cannot be refused")?;
                    match expected.token(){Err(e)=>format!("endpoint {e:?}"),Ok(t)=>{
                        let e=expected.begin_request(t,x.id).err().ok_or("unexpected request refusal")?;
                        format!("request {e:?}")
                    }}
                },
            };
            need(p.error.as_deref()==Some(error.as_str()),"exact refusal")?;
        }
    } else {
        need(action=="DeadAtBase" && post==0.0 && final_atp==0.0 && x.fee==0.0 && x.repair.is_none(),"no proposal only at death")?;
    }
    need(serde_json::to_value(&expected).unwrap()==x.endpoint_after,"exact endpoint transition")
}
