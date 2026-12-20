//! NRESTH1 actual component history validation; no Organism/native/restore authority.
use super::*;
use super::super::restart_history::HistoryBoundary;
use crate::internal_resource_choice::boundary_debit::PaidRepairData;
use sha2::{Digest,Sha256};
use std::collections::BTreeMap;
use std::fs::{File,OpenOptions};
use std::io::Write;

const POSITIVES:[&str;5]=["initial","request","repair_without_learning","second_request","blocked_request"];
const CORRUPTIONS:[(&str,&str);26]=[
    ("evidence_need","request"),("evidence_receipt","request"),("receipt_cost","request"),
    ("factor_counts","request"),("factor_cursor","request"),("nonempty_prior","request"),
    ("world_reserve","request"),("world_dissipated","request"),("policy_seed","request"),
    ("policy_count","request"),("policy_draw","request"),("provider_stream","request"),
    ("provider_count","request"),("debit_world","repair_without_learning"),
    ("debit_custody","repair_without_learning"),("debit_epoch","repair_without_learning"),
    ("debit_price","repair_without_learning"),("duplicate_debit","repair_without_learning"),
    ("debit_before","repair_without_learning"),("missing_current_debit","repair_without_learning"),
    ("missing_historical_debit","second_request"),("independent_repair_witness","repair_without_learning"),
    ("missing_prior","request"),("context_norm","request"),("receipt_atp","request"),
    ("final_atp","request"),
];
fn require(ok:bool,message:&str)->Result<(),String>{if ok{Ok(())}else{Err(message.into())}}
fn error(e:impl std::fmt::Debug)->String{format!("{e:?}")}
fn cbor(v:&Value)->Result<Vec<u8>,String>{let mut b=Vec::new();ciborium::into_writer(v,&mut b).map_err(error)?;Ok(b)}
fn bytes_record(bytes:&[u8])->Value {json!({"bytes":bytes.len(),"sha256":format!("{:x}",Sha256::digest(bytes)),
    "hex":bytes.iter().map(|b|format!("{b:02x}")).collect::<String>()})}
struct Saved { file:File,rows:Vec<Value> }
impl Saved {
    fn push(&mut self,row:Value)->Result<(),String>{
        serde_json::to_writer(&mut self.file,&row).map_err(error)?;self.file.write_all(b"\n").map_err(error)?;
        self.file.flush().map_err(error)?;self.file.sync_data().map_err(error)?;self.rows.push(row);Ok(())
    }
}
fn fixture(case:u8,law:StationaryLaw)->Result<(Owner,ResourceFactor),String>{
    let owner=[case;32];let world=owner;let custody=u64::from(case);
    let session=ResourceSession::new_component(SessionConfig{binding_id:owner,epoch:1,channel_seed:73,
        environment_seed:73,law,mode:EpistemicMode::Eta1,cost_bound:CostBound{max_paid_attempts:32,
            minimum_post_attempt_atp_ticks:TICKS_PER_ENERGY}},Metabolism::new(128.0,256.0),
        ActiveInferenceLoop::new(8,8,4)).map_err(error)?;
    let initial=session.aif.resource_factor.as_ref().ok_or("missing initial factor")?.clone();
    let initial_total_ticks=ticks(128.0)+session.controller.world.reserve_ticks();
    let mut o=Owner{owner,world,custody,session,endpoint:Some(Endpoint{token:Token{owner,world,custody,slot:0,generation:0},
        repair_id:None}),damaged:None,pending:None,operations:Vec::with_capacity(MAX_OPERATIONS),
        repairs:Vec::with_capacity(MAX_REPAIRS),repair_dissipated_ticks:0,initial_total_ticks,
        events:Vec::new(),calls:Vec::new(),operation_limit:MAX_OPERATIONS,compact_trace:false};
    o.session.controller.bind_repair_boundary(&o.session.metabolism,world,custody,o.session.config.epoch).map_err(error)?;
    o.event("initial");Ok((o,initial))
}
fn capture(o:&Owner,initial:&ResourceFactor)->Result<HistoryBoundary,Error>{
    // Independent witness: copy the actual separate repair journal, never ledger entries.
    let paid=o.repairs.iter().filter(|r|r.paid_ticks>0).map(|r|PaidRepairData{id:r.id,
        old:r.intent.old,new:r.intent.new,paid_ticks:r.paid_ticks}).collect();
    HistoryBoundary::capture(&o.session.controller,&o.session.metabolism,&o.session.config,o.custody,
        &o.session.provider,o.session.aif.resource_factor.as_ref().ok_or(Error::AifUnknown)?,initial,paid)
}
fn positive(saved:&mut Saved,name:&str,o:&Owner,initial:&ResourceFactor)->Result<Value,String>{
    let before=o.state();let result=capture(o,initial);let unchanged=o.state()==before;
    let wire=match result {Ok(w)=>w,Err(e)=>{saved.push(json!({"case":name,"status":"FAIL","packet":null,
        "capture_error":format!("{e:?}"),"live_unchanged":unchanged}))?;return Err(error(e));}};
    let bytes=wire.encode().map_err(error)?;let decoded=HistoryBoundary::decode(&bytes).map_err(error)?;
    let same=bytes==decoded.encode().map_err(error)?;
    let packet=serde_json::to_value(&decoded).map_err(error)?;
    // Establish clean JSON Value transport before any targeted mutation uses this packet.
    let transport=cbor(&packet)?;let transported=HistoryBoundary::decode(&transport).map_err(error)?;
    let transport_same=transported.encode().map_err(error)?==bytes;
    saved.push(json!({"case":name,"status":if same&&unchanged&&transport_same{"PASS"}else{"FAIL"},
        "packet":packet,"cbor":bytes_record(&bytes),"value_transport_cbor":bytes_record(&transport),
        "roundtrip_bytes_equal":same,"value_transport_roundtrip_equal":transport_same,"live_unchanged":unchanged}))?;
    require(same&&unchanged&&transport_same,"positive exact roundtrip/live/Value transport differs")?;Ok(packet)
}
fn bump(v:&mut Value,path:&str)->Result<(),String>{
    let n=v.pointer(path).and_then(Value::as_u64).ok_or_else(||format!("missing unsigned mutation path {path}"))?;
    *v.pointer_mut(path).unwrap()=json!(n.checked_add(1).ok_or("mutation overflow")?);Ok(())
}
fn alter(v:&mut Value,name:&str)->Result<(),String>{
    let path=match name {
        "evidence_need"=>"/factor/evidence/0/need/atp_ticks",
        "evidence_receipt"=>"/factor/evidence/0/receipt/actual_cost_ticks",
        "receipt_cost"=>"/rows/0/actual/actual_cost_ticks","factor_counts"=>"/factor/successes",
        "factor_cursor"=>"/factor/last_revision","world_reserve"=>"/world/reserve_ticks",
        "world_dissipated"=>"/world/dissipated_ticks","policy_seed"=>"/policy/seed",
        "policy_count"=>"/policy/count","policy_draw"=>"/rows/0/draws/tie",
        "provider_stream"=>"/provider/stream","provider_count"=>"/provider/count",
        "debit_world"=>"/debits/world/0","debit_custody"=>"/debits/custody",
        "debit_epoch"=>"/debits/epoch","debit_price"=>"/debits/entries/0/price_ticks",
        "debit_before"=>"/debits/entries/0/before_bits",
        "independent_repair_witness"=>"/paid_repairs/0/paid_ticks",
        "receipt_atp"=>"/rows/0/actual/atp_after_bits","final_atp"=>"/world/metabolism_atp_bits",
        _=>"",
    };
    if !path.is_empty(){return bump(v,path);}
    match name {
        "nonempty_prior"=>v["initial_factor"]=v["factor"].clone(),
        "missing_prior"=>{require(v.as_object_mut().unwrap().remove("initial_factor").is_some(),"prior absent before mutation")?;},
        "context_norm"=>{*v.pointer_mut("/rows/0/context/0").ok_or("context absent")?=json!(2.0);},
        "missing_current_debit"|"missing_historical_debit"=>{let a=v["debits"]["entries"].as_array_mut().ok_or("debit array absent")?;
            require(a.len()==1,"expected exactly one genuine debit")?;a.clear();},
        "duplicate_debit"=>{let debit=v["debits"]["entries"][0].clone();let paid=v["paid_repairs"][0].clone();
            v["debits"]["entries"].as_array_mut().ok_or("debits absent")?.push(debit);
            v["paid_repairs"].as_array_mut().ok_or("repair witnesses absent")?.push(paid);},
        _=>return Err(format!("unknown mutation {name}")),
    };Ok(())
}
pub(super) fn run()->Result<Value,String>{
    let file=OpenOptions::new().write(true).create_new(true).open("history_cases.jsonl").map_err(error)?;
    let mut saved=Saved{file,rows:Vec::new()};let mut packets=BTreeMap::new();
    let (mut good,prior)=fixture(1,StationaryLaw::FullPass)?;
    packets.insert("initial",positive(&mut saved,"initial",&good,&prior)?);
    let old=good.token().map_err(error)?;good.dispatch(old,1,ActionFault::None).map_err(error)?;
    packets.insert("request",positive(&mut saved,"request",&good,&prior)?);
    let before=good.state();let legacy_aif=serde_json::to_vec(&good.session.aif).is_err();
    let legacy_session=good.session.checkpoint_json().is_err();let unchanged=before==good.state();
    saved.push(json!({"case":"legacy_guards_retained","status":if legacy_aif&&legacy_session&&unchanged{"PASS"}else{"FAIL"},
        "legacy_aif_refused":legacy_aif,"legacy_session_refused":legacy_session,"live_unchanged":unchanged}))?;
    require(legacy_aif&&legacy_session&&unchanged,"legacy guards weakened")?;
    good.damage().map_err(error)?;let factor_before=good.factor();
    let receipt=good.repair(701,good.intent(),RepairFault::None).map_err(error)?;
    require(receipt.stage==Stage::Activated&&receipt.paid_ticks==PRICE,"repair did not actually activate/pay")?;
    require(good.factor()==factor_before,"repair altered acquired factor")?;
    packets.insert("repair_without_learning",positive(&mut saved,"repair_without_learning",&good,&prior)?);
    good.dispatch(good.token().map_err(error)?,2,ActionFault::None).map_err(error)?;
    packets.insert("second_request",positive(&mut saved,"second_request",&good,&prior)?);
    let (mut blocked,blocked_prior)=fixture(2,StationaryLaw::Blocked)?;
    blocked.dispatch(blocked.token().map_err(error)?,1,ActionFault::None).map_err(error)?;
    packets.insert("blocked_request",positive(&mut saved,"blocked_request",&blocked,&blocked_prior)?);
    for (name,base) in CORRUPTIONS {
        let original=packets.get(base).ok_or("missing declared positive base")?;
        let mut packet=original.clone();alter(&mut packet,name)?;require(packet!=*original,"mutation was a no-op")?;
        let bytes=cbor(&packet)?;let result=HistoryBoundary::decode(&bytes);let refused=result.is_err();
        let observed_error=result.err().map(|e|format!("{e:?}"));
        saved.push(json!({"case":name,"base":base,"status":if refused{"PASS"}else{"FAIL"},
            "refused":refused,"error":observed_error,"packet":packet,"cbor":bytes_record(&bytes)}))?;
        require(refused,&format!("corruption accepted: {name}"))?;
    }
    let (mut pending,pending_prior)=fixture(3,StationaryLaw::FullPass)?;
    let result=pending.dispatch(pending.token().map_err(error)?,1,ActionFault::AfterEffect);
    require(result==Err(Fault::Interrupted),"pending fixture did not stop after genuine effect")?;
    let before=pending.state();let result=capture(&pending,&pending_prior);let refused=matches!(&result,Err(Error::Pending));
    let unchanged=before==pending.state();let observed_error=result.err().map(|e|format!("{e:?}"));
    saved.push(json!({"case":"pending_capture_refused","status":if refused&&unchanged{"PASS"}else{"FAIL"},
        "refused":refused,"error":observed_error,"live_unchanged":unchanged,"before":before,"after":pending.state()}))?;
    require(refused&&unchanged,"pending capture changed/admitted incomplete live boundary")?;
    let mut names:Vec<&str>=POSITIVES.to_vec();names.extend(CORRUPTIONS.iter().map(|(n,_)|*n));
    names.extend(["legacy_guards_retained","pending_capture_refused"]);
    let mut actual:Vec<_>=saved.rows.iter().filter_map(|r|r["case"].as_str()).collect();let mut expected=names.clone();
    actual.sort_unstable();expected.sort_unstable();require(actual==expected,"exact named check coverage differs")?;
    Ok(json!({"protocol":"NRESTH1","status":"COMPONENT_HISTORY_CHECKS_COMPLETED","checks":saved.rows,
        "declared_check_names":names,"component_fixtures":3,"native_calls":0,"nca_calls":0,
        "organism_initializations":0,"organism_births":0,"restore_authority":false,
        "scope":"actual component receipts and private history data validation only; no native state restore, factor activation or custody import"}))
}
