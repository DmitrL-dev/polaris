//! NRGRAPH10 (nrgraph_v10/PROTOCOL_RU.md): the native Agent-1 lineage. The world is the AG1-E* open world (G3, one
//! poisonous kind); generation 1 is the AG1-E* parent (B9E with a passive filter, b05 reports); the child is AG1-E5's
//! HMix (a joint belief over the poison and the hazard of change, its own VOI gate and confidence label) in the ABA
//! world: the poison swaps kind at tp and back at tp + 100. A copy of NRGRAPH8 (nrgraph_v8/core/stakes_resident_fheir.rs)
//! with its own roots, schema, territory and minds; its header:
//! NRGRAPH8 (nrgraph_v8/PROTOCOL_RU.md): a native lineage with culture. The world is NRGRAPH6's (G3, a poison of one
//! kind invisible to inspection, switching kind between generations with p 0.2). Generation 1 is B9E with a passive
//! filter; the heir is the RGRAPH31 filter heir: the parent's final snapshot, posterior and sensor dossier, plus the
//! culture of the population (the transition and the pooled sensor dossier RGRAPH31 learned on 2048 lineages). A copy
//! of NRGRAPH6 (nrgraph_v6/core/stakes_resident_heir.rs) with its own roots, schema, territory and minds; its header:
//! NRGRAPH6 (nrgraph_v6/PROTOCOL_RU.md): a native lineage in the open world: G3 with a poison the template lacks and an
//! inspection blind to it; between the generations the poison switches kind with p 0.2. Every generation is B9E
//! (calibrated, experience over a later inspection); the heir also resets an inherited "poisonous" when an inherited
//! "safe" is refuted by experience (RGRAPH28 HR). A copy of NRGRAPH3 (nrgraph_v3/core/stakes_resident_graph3.rs) with
//! its own roots, schema, world and minds; its header:
//! NRGRAPH3 (nrgraph_v3/PROTOCOL_RU.md): a native lineage. Each generation is a resident with its own body and the B10R
//! mind; a child is born only from a finished parent history and inherits the parent's final snapshot, calibrated.
//! The heritage is never stored: at every load of a child the parent's image is checked against the provenance bound
//! into the genesis of the child's history, and the parent's life (its own parent first) is replayed in full.
//! Derived from NRGRAPH2 (nrgraph_v2/core/stakes_resident_graph2.rs), whose header follows.
//! NRGRAPH2 (nrgraph_v2/PROTOCOL_RU.md): a native resident that lives in the RGRAPH world G2 with cultivation and
//! decides with the B10R mind (one-step rollout over 32 sampled maps with racing, B9 eta 0.25 as base; RGRAPH16/21).
//! A copy of NRGRAPH1 (nrgraph_v1/core/stakes_resident_graph.rs) with its own roots, schema and mind.
//! Derived from NRSENSE4B (stakes_resident_sense.rs): the same
//! authority protocol, crash points, recovery (reconcile / roll-forward / redo), epochs and body. The body keeps the
//! organism and the stakes world/controller as inert parts. NGCP1 stores the full graph world and acquired mind
//! in a hash-bound checkpoint named by the event. Legacy events still replay; existing parent-provenance validation
//! is retained. A present but invalid checkpoint fails closed, never falls back to a fresh/replayed learner.
//! Energy: the organism is born with 40 ATP; each cycle its native run_cycle takes the base 1 (floor 0), the graph
//! cycle runs, and the organism is moved to the graph's ATP by drain/recharge. Image invariant:
//! ATP = 40 - sum(base) + sum(graph net).
use super::*;
use native_restart_authority_v1::{reconcile_completion, resume_unprepared, CompletionValidation, Error as LeaseError,
    Invocation, Lease, Reconciliation, MAX_PAYLOAD_BYTES};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::fs::{self,File,OpenOptions};
use std::io::{Read,Write};
use std::path::{Path,PathBuf};
#[path="resident_endpoint.rs"] mod port;
use crate::restart_wire as wire;
#[path="stakes_chunk_store.rs"] mod chunks;
#[path="nrgraph10_graph.rs"] mod graph;
#[path="receipt_history.rs"] mod receipt_history;
#[path="event_capture.rs"] mod event_capture;
#[path="paid_executor.rs"] mod paid;
#[path="intent_executor.rs"] mod intent_executor;
#[path="execution_budget.rs"] mod budget;
#[path="continuity_time.rs"] mod temporal;
#[path="intent_validation.rs"] mod intent_validation;
#[path="research_funding.rs"] mod research_funding;
#[path="execution_validation.rs"] mod execution_validation;
#[path="self2_work.rs"] mod self2_work;
#[path="native_think.rs"] mod native_think;
#[path="native_think_plan.rs"] mod native_think_plan;
#[path="cenv_io_ledger.rs"] mod cenv_io;
include!("think_writer.inc.rs");
include!("think_window.inc.rs");
include!("think_work.inc.rs");
const ROOT_BASE:&str="/nonexistent/polaris-fixtures/20261103/nrgraph10_001";
const SCHEMA:&str="nrgraph10-agent1-life-v1";
const GENESIS:&[u8]=b"NRGRAPH10 birth: ATP40 graph G3 Agent-1 lineage (HMix child, ABA world)";
/// The territory rule of the protocol (out/index/INDEX.json).
const TERRITORY:&str="NRGRAPH10|lineage";
const TERRITORY_INDEX:usize=1392;
/// NPLIFE1 (polaris_program/native_policy_life_v1/PROTOCOL_RU.md): one funded owner on its own territory, born with the
/// stand heritage and the accepted policy nt2. The four earlier kinds keep their root, territory and birth.
const PCHILD2_ROOT:&str="/nonexistent/polaris-fixtures/20261107/nplife1_001/pchild2_work";
const PCHILD2_INDEX:usize=65536;
/// NSLIFE1 (polaris_program/native_self_life_v1/PROTOCOL_RU.md): one funded owner born with the base policy that
/// re-evaluates its own policy by imagination inside the native step (NSELF1 rule).
const SCHILD_ROOT:&str="/nonexistent/polaris-fixtures/20261107/nslife1_001/schild_work";
const SCHILD_INDEX:usize=65536;
/// NLINEAGE1 (polaris_program/native_lineage_v1/PROTOCOL_RU.md): a three-generation native lineage on territory 65536.
/// lg2 is born with the stand heritage and the base policy; lg3 is born from lg2's finished history with lg2's snapshot and
/// poison belief (NBHERIT1). Both re-evaluate their policy by full-belief imagination inside the native step (NSWAP1 Self2).
const LG2_ROOT:&str="/nonexistent/polaris-fixtures/20261107/nlineage1_001/lg2_work2";
const LG3_ROOT:&str="/nonexistent/polaris-fixtures/20261107/nlineage1_001/lg3_work2";
const LINEAGE_INDEX:usize=65536;
const ASTRA_ROOT:&str="/nonexistent/polaris-fixtures/20261114/lifecore1_001/owner";
const ASTRA_GRANT:&str="LIFECORE1-START-001";
#[cfg(test)]
#[path="life_run_admission.rs"] mod run_admission;
/// (kind, generation, parent kind): the lineage g1 -> g2 and the pilot child of g1.
const KINDS:[(&str,usize,Option<&str>);9]=[("g1",1,None),("g2",2,Some("g1")),("pchild",2,Some("g1")),("mchild",2,Some("g1")),("pchild2",2,None),("schild",2,None),("lg2",2,None),("lg3",3,Some("lg2")),("astra1",3,Some("lg2"))];
const START_ATP:f32=40.0;
const CUE_Q:f64=0.8;
const CRASH_POINTS:[&str;13]=["after_begin","after_body","after_event","after_prepare","after_head","enter_after_begin","enter_after_prepare","repair_after_paid","repair_after_constructed","maintain_after_prepare","work_after_begin","work_after_compute","work_after_prepare"];
fn require(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(s.into())}}
fn digest(b:&[u8])->[u8;32]{Sha256::digest(b).into()}
fn hex(b:&[u8])->String{b.iter().map(|v|format!("{v:02x}")).collect()}
fn unhex(s:&str)->Result<[u8;32],String>{
    require(s.len()==64 && s.bytes().all(|c|c.is_ascii_hexdigit()),"hex length/syntax")?;let mut out=[0u8;32];
    for (i,o) in out.iter_mut().enumerate(){*o=u8::from_str_radix(&s[2*i..2*i+2],16).map_err(|e|e.to_string())?;}
    Ok(out)
}
fn read(p:&Path,cap:usize)->Result<Vec<u8>,String>{
    let f=File::open(p).map_err(|e|e.to_string())?;
    require(f.metadata().map_err(|e|e.to_string())?.len()<=cap as u64,"file cap")?;
    let mut b=Vec::new();f.take(cap as u64+1).read_to_end(&mut b).map_err(|e|e.to_string())?;
    require(b.len()<=cap,"file growth")?;Ok(b)
}
fn write_new(p:&Path,b:&[u8])->Result<(),String>{
    cenv_before_write(p,b.len())?;
    let mut f=OpenOptions::new().create_new(true).write(true).open(p).map_err(|e|e.to_string())?;
    f.write_all(b).and_then(|_|f.sync_all()).map_err(|e|e.to_string())?;
    File::open(p.parent().ok_or("parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
/// Written to tmp/ and renamed into place: the final name never holds a partial event.
fn write_atomic(ctx:&Ctx,p:&Path,b:&[u8])->Result<(),String>{
    let name=p.file_name().ok_or("name")?.to_string_lossy().into_owned();
    let tmp=ctx.root.join("tmp").join(format!("{name}.{}.tmp",std::process::id()));
    write_new(&tmp,b)?;
    require(!p.exists(),"atomic target already exists")?;
    fs::rename(&tmp,p).map_err(|e|e.to_string())?;
    File::open(p.parent().ok_or("parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
fn json_new(p:&Path,v:&Value)->Result<(),String>{write_new(p,&serde_json::to_vec_pretty(v).map_err(|e|e.to_string())?)}
type Crash=Option<(usize,String)>;
/// Test-only hard stop at a declared point: no destructors, no flush, like a killed process.
fn crash_at(crash:&Crash,cycle:usize,point:&str){
    if let Some((c,p))=crash { if (*c==cycle || *c==0)&&p==point {
        eprintln!("NRGRAPH10_INJECTED_CRASH cycle={cycle} point={point}");std::process::abort();
    }}
}

/// One of the fixed roots with its territory label and index.
struct Ctx{kind:&'static str,root:PathBuf,
    #[cfg(test)] qualification:Option<CenvQualificationCtx>,
}
impl Ctx {
    fn new(kind:&str)->Result<Self,String>{
        let k=KINDS.iter().find(|x|x.0==kind).ok_or("kind must be g1, g2, pchild, mchild, pchild2, schild, lg2 or lg3 or astra1")?;
        let root=if k.0=="astra1" {PathBuf::from(ASTRA_ROOT)} else if k.0=="pchild2" {PathBuf::from(PCHILD2_ROOT)} else if k.0=="schild" {PathBuf::from(SCHILD_ROOT)} else if k.0=="lg2" {PathBuf::from(LG2_ROOT)} else if k.0=="lg3" {PathBuf::from(LG3_ROOT)} else {PathBuf::from(format!("{ROOT_BASE}/{}_work",k.0))};
        Ok(Self{kind:k.0,root,#[cfg(test)] qualification:None})
    }
    fn label(&self)->&'static str{TERRITORY}
    fn index(&self)->usize{if self.kind=="pchild2" {PCHILD2_INDEX} else if self.kind=="schild" {SCHILD_INDEX} else if self.kind=="lg2"||self.is_heir() {LINEAGE_INDEX} else {TERRITORY_INDEX}}
    fn is_heir(&self)->bool{self.kind=="lg3"||self.kind=="astra1"}
    fn generation(&self)->usize{KINDS.iter().find(|x|x.0==self.kind).map_or(1,|x|x.1)}
    fn parent(&self)->Option<Ctx>{
        #[cfg(test)] if self.qualification.is_some(){return if self.kind=="astra1" {
            Some(cenv_qualification_ctx("lg2").expect("isolated historical parent"))
        }else{None};}
        KINDS.iter().find(|x|x.0==self.kind).and_then(|x|x.2).map(|p|Ctx::new(p).expect("parent kind"))
    }
    fn seed(&self,stream:&str)->u64{
        let d=digest(format!("NRGRAPH10|{}-{}|0",self.kind,stream).as_bytes());
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
    fn identity(&self)->[u8;32]{
        #[cfg(test)] if let Some(q)=&self.qualification{return q.historical_identity;}
        digest(format!("{SCHEMA}|{}|one-funded-birth",self.root.display()).as_bytes())
    }
    // Production has one identity. An isolated test imports historical data into a distinct Lease.
    fn authority_identity(&self)->[u8;32]{
        #[cfg(test)] if let Some(q)=&self.qualification{return q.authority_identity;}
        self.identity()
    }
    fn cenv_purpose(&self)->graph::EnvironmentPurpose{
        #[cfg(test)] if self.qualification.is_some(){return graph::EnvironmentPurpose::Qualification;}
        graph::EnvironmentPurpose::Native
    }
    fn cenv_source_revision(&self)->u64{
        #[cfg(test)] if self.qualification.is_some(){return 1;}
        454
    }
    fn store(&self)->PathBuf{self.root.join("store")}
    fn event_path(&self,cycle:usize)->PathBuf{self.root.join(format!("events/{cycle:08}.json"))}
}

include!("image_types.inc.rs");
include!("image_think.inc.rs");
include!("cenv_contract.inc.rs");
include!("cenv_disk.inc.rs");
include!("cenv_recovery.inc.rs");
#[cfg(test)]
include!("cenv_qualification_tests.inc.rs");
#[cfg(test)]
include!("cenv_saved_pair_probe.inc.rs");
#[cfg(test)]
include!("cenv_saved_pair_fixture.inc.rs");
impl Image {
    fn encode(&self)->Result<Vec<u8>,String>{
        crate::bounded_cbor::encode_raw(self,MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())
    }
    fn decode(ctx:&Ctx,b:&[u8])->Result<Self,String>{
        wire::bounded_cbor(b)?;
        let e:Self=ciborium::from_reader(b).map_err(|e|e.to_string())?;
        require(e.schema==SCHEMA&&e.identity==ctx.identity(),"resident identity/schema")?;
        e.endpoint.validate(ctx.identity(),e.generation).map_err(|e|format!("endpoint data {e:?}"))?;
        require(e.base_cost.is_finite()&&e.base_cost>=0.0&&e.graph_net.is_finite(),"cumulative ledger")?;
        e.validate_capture()?;
        e.validate_thinking()?;
        e.validate_think_window(ctx)?;
        require(e.executor_profile_v1.as_deref().map_or(true,|p|p==paid::PROFILE || p==intent_executor::PROFILE || p==intent_executor::TIMED_PROFILE),"executor profile")?;
        e.validate_continuation(ctx)?;
        e.validate_cenv(ctx)?;
        if ctx.kind=="mchild"||ctx.kind=="pchild2"||ctx.kind=="schild"||ctx.kind=="lg2"||ctx.is_heir() {
            require(matches!(e.executor_profile_v1.as_deref(),Some(intent_executor::PROFILE)|Some(intent_executor::TIMED_PROFILE))
                && e.birth_graph_checkpoint_v1.is_some(),"funded owner requires intent profile and initial graph")?;
        }
        Ok(e)
    }
    fn verify_history(&self,ctx:&Ctx)->Result<(),String>{
        let mut previous=digest(&genesis(ctx)?);
        let(mut base,mut net)=(0.0f32,0.0f32);
        let mut receipt_required=false;
        for cycle in 1..=self.cycle {
            let b=self.event_bytes(ctx,cycle)?;
            let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
            require(v["cycle"]==cycle&&v["previous_sha256"]==hex(&previous),"history chain")?;
            receipt_required=receipt_history::check_link(&v,&hex(&ctx.identity()),cycle,&hex(&previous),receipt_required)?;
            base+=v["base_cost"].as_f64().ok_or("base cost")? as f32;
            net+=v["graph_net"].as_f64().ok_or("graph net")? as f32;
            previous=digest(&b);
        }
        require(previous==self.history_sha256&&base==self.base_cost&&net==self.graph_net,"history totals")
    }
}
/// The one rule for the image after a cycle: everything comes from the previous image and the event.
fn next_image(ctx:&Ctx,prev:&Image,event:&[u8])->Result<Image,String>{next_image_version(ctx,prev,event,true)}
fn next_image_version(ctx:&Ctx,prev:&Image,event:&[u8],capture:bool)->Result<Image,String>{
    let v:Value=serde_json::from_slice(event).map_err(|e|e.to_string())?;
    require(prev.cycle<prev.authorized_end(),"event exceeds authorized window")?;
    prev.check_event_context(&v)?;
    require(v["cycle"]==prev.cycle+1&&v["previous_sha256"]==hex(&prev.history_sha256)&&v["epoch"]==prev.generation,
        "event binds the previous image")?;
    let prior_receipt=if prev.cycle==0 {false}else{
        let old:Value=serde_json::from_slice(&prev.event_bytes(ctx,prev.cycle)?).map_err(|e|e.to_string())?;
        !old["receipt_consumption"].is_null()
    };
    receipt_history::check_link(&v,&hex(&ctx.identity()),prev.cycle+1,&hex(&prev.history_sha256),prior_receipt)?;
    let endpoint:port::Endpoint=serde_json::from_value(v["endpoint_after"].clone()).map_err(|e|e.to_string())?;
    let image=Image{schema:SCHEMA.into(),identity:ctx.identity(),generation:prev.generation,cycle:prev.cycle+1,
        body_sha256:unhex(v["body_sha256"].as_str().ok_or("event body")?)?,
        body_bytes:v["body_bytes"].as_u64().ok_or("event body bytes")? as usize,history_sha256:digest(event),endpoint,
        base_cost:prev.base_cost+v["base_cost"].as_f64().ok_or("base cost")? as f32,
        graph_net:prev.graph_net+v["graph_net"].as_f64().ok_or("graph net")? as f32,
        committed_event_v1:if capture {Some(event_capture::Capture::new(event)?)}else{None},
        executor_profile_v1:if v["execution_v1"].is_null(){None}else{
            Some(v["execution_v1"]["profile"].as_str().ok_or("executor profile missing")?.into())},
        birth_graph_checkpoint_v1:prev.birth_graph_checkpoint_v1.clone(),continuation_v1:prev.continuation_v1.clone(),
        thinking_v1:prev.next_thinking(&v)?,thinking_window_v1:prev.thinking_window_v1.clone(),cenv_v1:prev.cenv_v1.clone()};
    require(prev.executor_profile_v1.is_none() || image.executor_profile_v1.is_some(),"executor profile downgrade")?;
    require(prev.executor_profile_v1.as_deref()!=Some(intent_executor::PROFILE)
        || image.executor_profile_v1.as_deref()==Some(intent_executor::PROFILE),"intent profile downgrade")?;
    require((prev.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE))
        ==(image.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE)),"timing change requires explicit entry migration")?;
    match image.executor_profile_v1.as_deref() {
        None=>{},
        Some(p) if p==paid::PROFILE=>execution_validation::check(&prev.endpoint,&image.endpoint,&v)?,
        Some(p) if p==intent_executor::PROFILE || p==intent_executor::TIMED_PROFILE=>intent_validation::check_with_clock(&prev.endpoint,&image.endpoint,&v,prev.clock())?,
        _=>return Err("unknown executor profile".into()),
    }
    image.endpoint.validate(ctx.identity(),image.generation).map_err(|e|format!("endpoint boundary: {e:?}"))?;
    image.validate_thinking()?;
    image.validate_think_window(ctx)?;
    image.validate_cenv(ctx)?;
    if prev.cenv_v1.is_some(){cenv_validate_saved_event(ctx,prev,event)?;}
    if !v["execution_v1"]["think_v1"].is_null() {
        let old=prev.event_bytes(ctx,prev.cycle)?;
        let old_value:Value=serde_json::from_slice(&old).map_err(|e|e.to_string())?;
        let prior=load_graph_checkpoint(ctx,&old_value)?;
        let next=load_graph_checkpoint(ctx,&v)?;
        let anchor=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
            cycle:prev.cycle,current_epoch:prev.generation,history_sha256:hex(&prev.history_sha256),body_sha256:hex(&prev.body_sha256)};
        native_think::validate_graph(&prior,&next,&anchor,&old,&v)?;
    }
    Ok(image)
}
/// The one rule for the image after an epoch entry: the same image with the next generation,
/// the endpoint entered into it and the previous process token revoked.
fn entered_image(ctx:&Ctx,prev:&Image)->Result<Image,String>{
    let mut next=Image::decode(ctx,&prev.encode()?)?;
    let old=next.endpoint.token().ok();
    next.generation=next.generation.checked_add(1).ok_or("epoch overflow")?;
    next.endpoint.enter_epoch(next.generation).map_err(|e|format!("epoch: {e:?}"))?;
    if let Some(t)=old {require(next.endpoint.check(t)==Err(port::Error::Revoked),"old process token accepted")?;}
    next.endpoint.validate(ctx.identity(),next.generation).map_err(|e|format!("endpoint epoch: {e:?}"))?;
    Ok(next)
}
/// Reconcile validator. An epoch entry (native operation 0) must be exactly entered_image(before).
/// A cycle: the candidate image is exactly next_image(before, event) and its body
/// rebuilds from the store to the address the event names.
fn validate_candidate(ctx:&Ctx,v:&CompletionValidation<'_>)->Result<(),String>{
    let before=Image::decode(ctx,v.before_payload)?;
    let candidate=Image::decode(ctx,v.candidate_payload)?;
    if let Some(r)=ThinkWork::parse(&v.invocation.request)? {
        require(v.invocation.native_operation==0 && v.invocation.origin_epoch==before.generation
            && digest(v.candidate_payload)==v.completion.result_sha256,"Think work operation/epoch/result")?;
        return r.validate_result(&before,&candidate);
    }
    if let Some(r)=native_think::Settlement::parse(&v.invocation.request)? {
        require(v.invocation.native_operation==0 && v.invocation.origin_epoch==before.generation,
            "Think settlement operation/epoch")?;
        let expected=before.settled_thinking(&r)?;
        require(expected.encode()?==v.candidate_payload && candidate.generation==before.generation
            && digest(v.candidate_payload)==v.completion.result_sha256,"exact Think settlement Image")?;
        return Ok(());
    }
    if v.invocation.native_operation==0 {
        if let Some(c)=cenv_from_request(&v.invocation.request)? {
            validate_cenv_head(ctx,&before,v.invocation.before,&c)?;
        }
        if let Some(w)=thinking_from_request(&v.invocation.request)? {
            validate_thinking_head(ctx,&before,v.invocation.before,&w)?;
        }
        if let Some(c)=continuation_from_request(&v.invocation.request)? {
            validate_continuation_head(ctx,&before,v.invocation.before,&c)?;
        }
        require(entered_image_request(ctx,&before,&v.invocation.request)?.encode()?==v.candidate_payload,"candidate equals the entered image")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,
            "entry result and epoch")?;
        return Ok(());
    }
    let event=candidate.event_bytes(ctx,before.cycle+1)?;
    let event_kind:Value=serde_json::from_slice(&event).map_err(|e|e.to_string())?;
    require(event_kind.get("scope").is_none(),"synthetic event cannot become native completion")?;
    let is_think=validate_think_completion(ctx,&before,v.invocation,&event_kind)?;
    before.check_think_dispatch(is_think)?;
    require(digest(&event)==v.completion.result_sha256,"completion result names the event")?;
    let expected=next_image_version(ctx,&before,&event,candidate.committed_event_v1.is_some())?;
    if let Some(profile)=candidate.executor_profile_v1.as_deref().filter(|_|!is_think){
        require(v.invocation.request==execution_request_for(&before,profile)?,"execution request binding")?;
    }
    require(expected.encode()?==v.candidate_payload,"candidate image equals the image from the event")?;
    require(v.invocation.native_operation==candidate.cycle as u64&&v.invocation.origin_epoch==candidate.generation,
        "invocation binds the cycle and epoch")?;
    chunks::load(&ctx.root,candidate.body_sha256,candidate.body_bytes)?;
    let event_value:Value=serde_json::from_slice(&event).map_err(|e|e.to_string())?;
    if !event_value["graph_checkpoint"].is_null() {let _=load_graph_checkpoint(ctx,&event_value)?;}
    Ok(())
}
fn reconcile(ctx:&Ctx,transaction:u64)->Result<Reconciliation,String>{
    let mut resource_error=None;
    let result=reconcile_completion(&ctx.store(),ctx.authority_identity(),transaction,|v|{
        validate_candidate(ctx,&v).map_err(|_|LeaseError::Corrupt("resident candidate validation"))?;
        // Missing/invalid READY never reaches this point and never reserves a write.
        cenv_reserve_reconcile().map_err(|e|{
            resource_error=Some(e);
            LeaseError::Corrupt("resident reconciliation callback refused")
        })
    });
    // The authority callback has one error type; a resource refusal is not corruption.
    if let Some(e)=resource_error{return Err(format!("CENV1 reconciliation write refused: {e}"));}
    result.map_err(|e|format!("reconcile: {e}"))
}

fn graph_view(s:&graph::GraphStep)->Value{
    json!({"t_atp":s.atp,"dead":s.dead,"trace":format!("{:016x}",s.trace),"node":s.node,"harvests":s.harvests,
        "toxic_harvests":s.toxic_harvests,"inspects":s.inspects,"cultivations":s.cultivations,"moves":s.moves,
        "decisions":s.decisions,"overrides":s.overrides})
}

/// The body codec's per-cycle contract (world draws 2c+1, one cue draw per cycle): the inert stakes world and sense
/// organ are pulled exactly as in NRSENSE4B and the values discarded (AMENDMENT_001 A1-1).
fn inert_draws(world:&mut World,controller:&mut Controller)->Result<(),String>{
    let rich=world.rich;let _=world.uniform();let _=world.uniform();
    match controller {Controller::Sensing(s)=>{let _=s.sense(rich);Ok(())},_=>Err("sensing controller missing".into())}
}
/// The genesis of this history: the fixed text and the provenance record written at birth (NRGRAPH10).
fn genesis(ctx:&Ctx)->Result<Vec<u8>,String>{
    let provenance=read(&ctx.root.join("PROVENANCE.json"),64*1024)?;
    funding_history_check(ctx,&provenance)?;
    let mut g=GENESIS.to_vec();g.push(b'|');g.extend(provenance);Ok(g)
}
/// The parent's history, verified and replayed in full (its own parent first); it must be finished.
fn finished_parent(p:&Ctx)->Result<(Image,State),String>{
    let mut lease=Lease::open_existing(&p.store(),p.authority_identity()).map_err(|e|format!("parent open: {e}"))?;
    let image=Image::decode(p,&lease.payload().map_err(|e|e.to_string())?)?;
    drop(lease);
    let s=State::decode(p,&image)?;
    require(s.dead||s.cycle==400,"parent history finished")?;
    Ok((image,s))
}
/// The graph life at birth: generation 1 naive; a child with the heritage derived from its parent's recorded life,
/// after checking the parent against the provenance bound into this history.
fn birth_glife(ctx:&Ctx)->Result<graph::GraphLife,String>{
    if ctx.is_heir() {
        // NLINEAGE1: lg2's finished snapshot and its own poison belief (NBHERIT1), after the provenance check.
        let p=ctx.parent().ok_or("lg3 parent")?;
        let prov:Value=serde_json::from_slice(&read(&ctx.root.join("PROVENANCE.json"),64*1024)?).map_err(|e|e.to_string())?;
        let(image,s)=finished_parent(&p)?;
        require(prov["parent"]["identity"]==hex(&p.identity())&&prov["parent"]["history_sha256"]==hex(&image.history_sha256)
            &&prov["parent"]["cycle"]==json!(image.cycle),"parent provenance")?;
        return Ok(graph::GraphLife::birth(TERRITORY,ctx.index(),ctx.generation(),Some(&s.glife.heritage_with_belief())));
    }
    if ctx.kind=="schild"||ctx.kind=="lg2" {
        // NSLIFE1: the stand heritage and the base policy; the owner changes its policy itself.
        return Ok(graph::GraphLife::birth(TERRITORY,ctx.index(),ctx.generation(),graph::stand_heritage(TERRITORY,ctx.index(),ctx.generation()).as_ref()));
    }
    if ctx.kind=="pchild2" {
        let mut g=graph::GraphLife::birth(TERRITORY,ctx.index(),ctx.generation(),graph::stand_heritage(TERRITORY,ctx.index(),ctx.generation()).as_ref());
        g.set_policy_nt2();
        return Ok(g);
    }
    let heritage=match ctx.parent() {
        None=>None,
        Some(p)=>{
            let prov:Value=serde_json::from_slice(&read(&ctx.root.join("PROVENANCE.json"),64*1024)?).map_err(|e|e.to_string())?;
            let(image,s)=finished_parent(&p)?;
            require(prov["parent"]["identity"]==hex(&p.identity())&&prov["parent"]["history_sha256"]==hex(&image.history_sha256)
                &&prov["parent"]["cycle"]==json!(image.cycle),"parent provenance")?;
            Some(s.glife.heritage())
        }
    };
    Ok(graph::GraphLife::birth(TERRITORY,TERRITORY_INDEX,ctx.generation(),heritage.as_ref()))
}
/// Gate 4 (NRGRAPH10): a forged parent record must fail both the parent check and the history chain.
fn tamper_check(ctx:&Ctx)->Result<Value,String>{
    let p=ctx.parent().ok_or("tamper-check needs a child")?;
    let raw=read(&ctx.root.join("PROVENANCE.json"),64*1024)?;
    let mut prov:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
    let h=prov["parent"]["history_sha256"].as_str().ok_or("parent sha")?.to_string();
    prov["parent"]["history_sha256"]=json!(format!("{}{}",if h.starts_with('0'){"1"}else{"0"},&h[1..]));
    let(image,_)=finished_parent(&p)?;
    let parent_rejects=prov["parent"]["history_sha256"]!=hex(&image.history_sha256);
    let mut forged=GENESIS.to_vec();forged.push(b'|');forged.extend(serde_json::to_vec(&prov).map_err(|e|e.to_string())?);
    let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|format!("open: {e}"))?;
    let own=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;drop(lease);
    require(own.cycle>0,"tamper-check needs at least one cycle")?;
    let first:Value=serde_json::from_slice(&read(&ctx.event_path(1),1024*1024)?).map_err(|e|e.to_string())?;
    let chain_rejects=first["previous_sha256"]!=hex(&digest(&forged))&&first["previous_sha256"]==hex(&digest(&genesis(ctx)?));
    let genuine_ok=birth_glife(ctx).is_ok();
    require(parent_rejects&&chain_rejects&&genuine_ok,"tamper not detected")?;
    Ok(json!({"status":"TAMPER_DETECTED","parent_check_rejects_forged":parent_rejects,"history_chain_rejects_forged":chain_rejects,
        "genuine_record_accepted":genuine_ok}))
}
fn graph_binding(ctx:&Ctx,event:&Value)->Result<graph::GraphBinding,String>{
    require(event["identity"]==hex(&ctx.identity()),"graph event owner binding")?;
    Ok(graph::GraphBinding{identity:hex(&ctx.identity()),cycle:event["cycle"].as_u64().ok_or("graph cycle")? as usize,
        previous_history_sha256:event["previous_sha256"].as_str().ok_or("graph history binding")?.into(),
        body_sha256:event["body_sha256"].as_str().ok_or("graph body binding")?.into()})
}
fn load_graph_snapshot(ctx:&Ctx,event:&Value)->Result<graph::GraphLife,String>{
    let reference=&event["graph_checkpoint"];
    require(reference["schema"]=="polaris-graph-checkpoint-v1","graph checkpoint reference schema")?;
    let size=reference["bytes"].as_u64().ok_or("graph checkpoint bytes")?;
    require(size<=graph::GRAPH_CK_MAX as u64,"graph checkpoint size")?;
    let sha=reference["sha256"].as_str().ok_or("graph checkpoint sha")?;
    let bytes=chunks::load(&ctx.root,unhex(sha)?,size as usize)?;
    let life=graph::GraphLife::checkpoint_decode_timed(&bytes,&graph_binding(ctx,event)?,sha,
        event["execution_v1"]["profile"]==intent_executor::TIMED_PROFILE)?;
    require(graph_view(&life.now())==event["graph"],"graph checkpoint event summary")?;
    Ok(life)
}
fn load_graph_checkpoint(ctx:&Ctx,event:&Value)->Result<graph::GraphLife,String>{
    let life=load_graph_snapshot(ctx,event)?;
    if !event["receipt_consumption"].is_null() {
        let cycle=event["cycle"].as_u64().ok_or("receipt consumer cycle")? as usize;
        require(cycle>1,"receipt has a predecessor")?;
        let previous=read(&ctx.event_path(cycle-1),1024*1024)?;
        require(event["previous_sha256"]==hex(&digest(&previous)),"receipt predecessor history")?;
        let p:Value=serde_json::from_slice(&previous).map_err(|e|e.to_string())?;
        let prior=load_graph_snapshot(ctx,&p)?;
        let anchor=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
            cycle:cycle-1,current_epoch:event["epoch"].as_u64().ok_or("receipt consumer epoch")?,
            history_sha256:hex(&digest(&previous)),body_sha256:p["body_sha256"].as_str().ok_or("receipt predecessor body")?.into()};
        let record:graph::ReceiptConsumption=serde_json::from_value(event["receipt_consumption"].clone()).map_err(|e|e.to_string())?;
        life.validate_consumption(&prior,&anchor,&previous,&record)?;
    }
    Ok(life)
}
struct State{owner:Organism,world:World,controller:Controller,cycle:usize,dead:bool,glife:graph::GraphLife,graph_restore_mode:&'static str}
impl State {
    /// The organism from the body, the graph life replayed from the events: each replayed cycle must give the
    /// recorded action, graph ATP and trace (the twin at every load).
    fn from_body(ctx:&Ctx,image:&Image)->Result<Self,String>{
        let b=chunks::load(&ctx.root,image.body_sha256,image.body_bytes)?;
        let(owner,world,controller,cycle,dead)=checkpoint_body::restore_parts(&b)?;
        require(cycle==image.cycle&&owner.metabolism.atp==START_ATP-image.base_cost+image.graph_net,"owner/history energy balance")?;
        // Keep the original parent/provenance validation. A legacy parent can still require its own replay.
        let mut glife=birth_glife(ctx)?;
        let last=if cycle==0 {Value::Null}else{serde_json::from_slice(&image.event_bytes(ctx,cycle)?).map_err(|e|e.to_string())?};
        if image.cenv_v1.is_some(){require(!last["graph_checkpoint"].is_null(),"CENV1 cannot reconstruct a missing canonical graph")?;}
        let graph_restore_mode;
        if cycle==0 && image.birth_graph_checkpoint_v1.is_some() {
            let initial=image.birth_graph_checkpoint_v1.as_ref().ok_or("initial graph")?;
            require(initial.binding.identity==hex(&ctx.identity()) && initial.binding.cycle==0
                && initial.binding.body_sha256==hex(&image.body_sha256)
                && initial.binding.previous_history_sha256==hex(&image.history_sha256),"initial graph binding")?;
            let data=chunks::load(&ctx.root,initial.sha256,initial.bytes)?;
            let restored=graph::GraphLife::checkpoint_decode(&data,&initial.binding,&hex(&initial.sha256))?;
            require(restored.checkpoint_witness()?==glife.checkpoint_witness()?,"initial graph matches recorded parent provenance")?;
            glife=restored;graph_restore_mode="birth_snapshot";
        } else if !last["graph_checkpoint"].is_null() {
            require(last["body_sha256"]==hex(&image.body_sha256)&&last["cycle"]==image.cycle,"checkpoint binds published body/cycle")?;
            glife=load_graph_checkpoint(ctx,&last)?;
            graph_restore_mode="snapshot";
        } else {
            for c in 1..=cycle {
                let v:Value=serde_json::from_slice(&read(&ctx.event_path(c),1024*1024)?).map_err(|e|e.to_string())?;
                let st=glife.cycle();
                require(v["action"]==st.action.as_str()&&v["graph"]["t_atp"]==json!(st.atp)&&v["graph"]["trace"]==format!("{:016x}",st.trace),
                    "graph replay twin")?;
            }
            graph_restore_mode="legacy_replay";
        }
        require(glife.t()==cycle||glife.dead(),"graph replay length")?;
        image.check_graph_context(&glife)?;
        if !dead {require(owner.metabolism.atp as f64==glife.atp(),"organism equals graph ATP")?;}
        Ok(Self{owner,world,controller,cycle,dead,glife,graph_restore_mode})
    }
    fn decode(ctx:&Ctx,image:&Image)->Result<Self,String>{
        image.verify_history(ctx)?;
        Self::from_body(ctx,image)
    }
    fn encode(&mut self)->Result<Vec<u8>,String>{
        // Inert private codec view; no copied world/controller can escape or act.
        let world=World{config:self.world.config,
            rng:self.world.rng.clone(),rich:self.world.rich,reserve:self.world.reserve,draws:self.world.draws};
        let controller=self.controller.clone();
        let session=StakesLifeSession{owner:&mut self.owner,world,controller,cycle:self.cycle,dead:self.dead,poisoned:false};
        checkpoint_body::encode_session(&session)
    }
}
struct Resident{lease:Option<Lease>,image:Image,state:Option<State>,poisoned:bool}
impl Resident {
    fn load(ctx:&Ctx)->Result<Self,String>{
        let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|format!("open: {e}"))?;
        let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
        let state=State::decode(ctx,&image)?;
        Ok(Self{lease:Some(lease),image,state:Some(state),poisoned:false})
    }
    fn lease(&mut self)->Result<&mut Lease,String>{self.lease.as_mut().ok_or("lease consumed".into())}
    /// Epoch entry inside its own invocation: prepare the entered image, reconcile, reopen.
    fn enter(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        self.enter_mode(ctx,expected,crash,false)
    }
    fn enter_mode(&mut self,ctx:&Ctx,expected:usize,crash:&Crash,migrate:bool)->Result<Value,String>{
        self.image.check_executable()?;
        require(self.image.cycle==expected,"stale expected cycle")?;
        require(!self.state.as_ref().ok_or("state")?.dead,"dead history cannot be restarted")?;
        let operation=self.lease.as_ref().ok_or("lease")?.head().last_operation.checked_add(1).ok_or("operation overflow")?;
        let disk=cenv_admit_image(ctx,&self.image,operation,"epoch-entry")?;
        let _=self.incoming_receipt(ctx)?;
        let lease=self.lease.as_mut().ok_or("lease consumed")?;
        materialize_committed_event(ctx,lease,&self.image)?;
        let before=self.summary(ctx)?;let old=self.image.endpoint.token().is_ok();
        let request=entry_request(&self.image,migrate)?;
        let next=entered_image_request(ctx,&self.image,request.as_bytes())?;
        let payload=next.encode()?;
        let generation=next.generation;
        cenv_reserve_authority_write(request.as_bytes())?;
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,generation,request.as_bytes()).map_err(|e|format!("begin entry: {e}"))?;
        crash_at(crash,expected,"enter_after_begin");
        let result=digest(&payload);
        self.commit_image(ctx,&intent,next,payload,result,crash,expected,"enter_after_prepare")?;
        let entry=json!({"before":before,"after":self.summary(ctx)?,"native_calls":0,"new_births":0,
            "old_process_token_revoked":old,"body_unchanged":true,"timing_migration":migrate,
            "executor_profile":self.image.executor_profile_v1,"request":request});
        json_new(&ctx.root.join(format!("entry_{:08}.json",self.image.generation)),&entry)?;
        if let Some(d)=disk{d.finish()?;} Ok(entry)
    }
    fn summary(&self,ctx:&Ctx)->Result<Value,String>{
        let s=self.state.as_ref().ok_or("state consumed; fail closed")?;
        let mut view=json!({"identity":hex(&ctx.identity()),"kind":ctx.kind,"cycle":s.cycle,"generation":self.image.generation,
            "revision":self.lease.as_ref().map(|l|l.head().revision),"dead":s.dead,"atp":s.owner.metabolism.atp,
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),"body_sha256":hex(&self.image.body_sha256),
            "body_bytes":self.image.body_bytes,"history_sha256":hex(&self.image.history_sha256),
            "base_cost":self.image.base_cost,"graph_net":self.image.graph_net,"territory":{"label":ctx.label(),"index":ctx.index()},
            "graph":graph_view(&s.glife.now()),"graph_restore_mode":s.graph_restore_mode,
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "endpoint":self.image.endpoint,"new_births":0});
        if ctx.kind=="astra1" {
            view["mind"]=json!({"schema":"NSWAP1-Self2-generation3","flags":s.glife.lineage_flags(),"hm_sha256":s.glife.receipt_hm_hash()?});
            let end=self.image.authorized_end();
            view["life_budget"]=json!({"horizon":end,"remaining_ticks":end.saturating_sub(s.cycle),"state":if s.dead {"DEAD"} else if s.cycle>=end {"HORIZON_REACHED"} else {"READY"}});
            if let Some(c)=&self.image.continuation_v1 {view["continuation_v1"]=json!(c);}
            if let Some(c)=&self.image.cenv_v1 {view["cenv_v1"]=json!({"context_sha256":c.hash()?,
                "activation_id":c.environment.activation_id,"profile":c.environment.profile,
                "through":c.through,"active":s.glife.has_environment(),"new_births":0});}
            if let Some(w)=&self.image.thinking_window_v1 {view["thinking_window_v1"]=json!(w);}
            if let Some(t)=&self.image.thinking_v1 {view["thinking_v1"]=json!({"job":t.job.id,"reserved":t.job.reserved,
                "limit":t.job.limit,"work":t.job.work,"paid_fee_half":t.paid_fee_half,"pending":t.job.pending(),
                "attempts":t.job.attempts,"retained":t.job.retained(),"recommendation_applied":false});
                let prior=if let Some(w)=&self.image.thinking_window_v1 {w.archived_image(ctx)?}else{None};
                let old_fee=prior.as_ref().and_then(|i|i.thinking_v1.as_ref()).map_or(0,|s|s.paid_fee_half);
                view["thinking_total_paid_fee_half"]=json!(old_fee.checked_add(t.paid_fee_half).ok_or("total fee overflow")?);
            }
        }
        Ok(view)
    }
    /// One cycle of the life inside a fresh invocation.
    fn step(&mut self,ctx:&Ctx,crash:&Crash)->Result<Value,String>{
        self.step_request(ctx,crash,None)
    }
    fn step_admission(&self,ctx:&Ctx)->Result<(),String>{
        require(!self.poisoned,"poisoned resident")?;
        self.image.check_executable()?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead&&s.owner.stakes_cycle_guard.is_owned_ready(),"dead/not ready")?;
        checkpoint_body::admission(&s.owner)?;
        self.image.check_run(s.cycle,1,s.dead)?;
        self.image.check_graph_context(&s.glife)?;
        let _=self.incoming_receipt(ctx)?; // Reject invalid evidence before beginning an invocation.
        Ok(())
    }
    fn step_request(&mut self,ctx:&Ctx,crash:&Crash,think_request:Option<Vec<u8>>)->Result<Value,String>{
        self.step_admission(ctx)?;
        self.image.check_think_dispatch(think_request.is_some())?;
        let cycle=self.image.cycle+1;
        let operation=self.lease.as_ref().ok_or("lease")?.head().last_operation.checked_add(1).ok_or("operation overflow")?;
        let disk=cenv_admit_image(ctx,&self.image,operation,"native-step")?;
        self.poisoned=true;
        let(generation,request)=(self.image.generation,think_request.unwrap_or_else(||execution_request(&self.image)));
        cenv_reserve_authority_write(&request)?;
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,cycle as u64,generation,&request)
            .map_err(|e|format!("begin invocation: {e}"))?;
        crash_at(crash,cycle,"after_begin");
        let(event,bytes)=self.advance(ctx,crash,tx)?;
        self.commit(ctx,&intent,&bytes,crash)?;
        self.poisoned=false;
        if let Some(d)=disk{d.finish()?;} Ok(event)
    }
    /// Provisional model transition under the current dirty Lease. READY retains the exact result;
    /// publication of HEAD accepts it. Before that, no outside service or device is affected.
    fn advance(&mut self,ctx:&Ctx,crash:&Crash,tx:u64)->Result<(Value,Vec<u8>),String>{
        self.image.check_executable()?;
        self.image.check_run(self.image.cycle,1,self.state.as_ref().ok_or("state")?.dead)?;
        let expected_payload=self.image.encode()?;
        let expected_request=execution_request(&self.image);
        let lease=self.lease()?;
        require(lease.head().pending_operation==Some(tx),"executor requires the active pending Lease")?;
        require(lease.payload().map_err(|e|e.to_string())?==expected_payload,"executor exact predecessor")?;
        let intent=lease.invocation(tx).map_err(|e|e.to_string())?.ok_or("executor intent")?;
        require(intent.native_operation==self.image.cycle as u64+1 && intent.origin_epoch==self.image.generation,
            "executor invocation cycle/epoch")?;
        let planned_think=restore_think_plan(ctx,&self.image,&self.state.as_ref().ok_or("state")?.glife,&intent)?;
        self.image.check_think_dispatch(planned_think.is_some())?;
        require(planned_think.is_some() || intent.request==expected_request,
            "not a bound native invocation; no implicit migration of pending work")?;
        let think_plan=planned_think.as_ref().map(|(p,_)|p.clone());
        let incoming=self.incoming_receipt(ctx)?;

        let mut s=self.state.take().ok_or("state consumed")?;
        s.cycle+=1;
        inert_draws(&mut s.world,&mut s.controller)?;
        let atp_before=s.owner.metabolism.atp;
        #[cfg(test)] cenv_qualification_mark(ctx,"native_run_cycle",s.cycle,tx)?;
        s.owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRGRAPH10".into()});
        let atp_after_native=s.owner.metabolism.atp;
        require(atp_after_native==(atp_before-1.0).max(0.0),"unexpected native ATP event; retain dirty history")?;
        // Deserialized endpoint is model data. The Lease checked above is the authority.
        let mut endpoint:port::Endpoint=serde_json::from_value(serde_json::to_value(&self.image.endpoint).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        let epoch=self.image.generation;let history=self.image.history_sha256;let cycle=s.cycle;
        let mut deliberation=Vec::new();
        require(incoming.is_some() || self.image.cycle==0,"live continuation requires bound receipt")?;
        // LIFELOOP1: later evaluations must be included in the previous checkpoint; incoming receipts bind all policy flags.
        if ctx.kind=="schild"&&cycle==1 {let _=nself_evaluate(&mut s.glife,&endpoint,ctx.identity(),epoch,tx,ctx.index(),cycle);}
        // NLINEAGE1: the lineage owners re-evaluate by full-belief imagination (NSWAP1 Self2; lg3 with its own seeds).
        // Tick 1 here, before acting (no receipt yet); ticks 26, 51, ... at the end of the previous step, below (writer5).
        if self.image.thinking_v1.is_none()&&(ctx.kind=="lg2"||ctx.is_heir())&&cycle==1 {runtime_evaluate(ctx,&mut s.glife,&endpoint,epoch,tx,cycle,&mut deliberation);}
        let active_policy=s.glife.lineage_flags();
        let authority=intent_executor::Authority{identity:ctx.identity(),epoch,operation:tx};
        let(st,receipt_consumption,execution)=if let Some((plan,next))=planned_think {
            s.glife=next;let mut st=s.glife.now();st.action="Think".into();
            (st,plan.execution.interval.receipt.clone(),plan.execution(&endpoint)?)
        }else if let Some(spec)=self.image.cenv_environment(){
            #[cfg(test)] cenv_qualification_mark(ctx,"graph_cycle_cenv",s.cycle,tx)?;
            intent_executor::cycle_cenv(&mut s.glife,&mut endpoint,authority,
                incoming.as_ref().map(|(a,e,r)|(a,e.as_slice(),r)),
                &mut |g,ep,r|record_repair_phase(ctx,cycle,tx,epoch,history,g,ep,r,crash),self.image.clock(),spec)?
        }else{
            intent_executor::cycle_with_clock(&mut s.glife,&mut endpoint,authority,
                incoming.as_ref().map(|(a,e,r)|(a,e.as_slice(),r)),
                &mut |g,ep,r|record_repair_phase(ctx,cycle,tx,epoch,history,g,ep,r,crash),
                self.image.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),self.image.clock())?
        };
        endpoint.validate(ctx.identity(),epoch).map_err(|e|format!("executor completed state {e:?}"))?;
        require(s.glife.t()==s.cycle,"graph cycle follows the native cycle")?;
        let target=st.atp.max(0.0) as f32;
        require(target as f64==st.atp.max(0.0),"graph ATP exact in f32")?;
        let net=target-atp_after_native;
        if net<0.0 {s.owner.metabolism.drain(-net);} else if net>0.0 {s.owner.metabolism.recharge(net);}
        require(s.owner.metabolism.atp==target,"organism moved to the graph ATP")?;
        s.dead=!s.owner.is_alive();
        require(s.dead==st.dead,"native and graph death agree")?;
        let base_cost=atp_before-atp_after_native;
        require(s.owner.metabolism.atp==START_ATP-(self.image.base_cost+base_cost)+(self.image.graph_net+net),"energy ledger")?;
        // NLINEAGE1 writer5 (поправка 1): the re-evaluation for tick cycle + 1 of a living lineage owner, after this tick's
        // execution and before its body and graph checkpoint are encoded, so the receipt of this step binds the revised
        // policy. The state and Endpoint here are those the dry life sees before tick cycle + 1.
        if ctx.kind=="schild"&&!s.dead&&cycle%25==0&&cycle<400 {let _=nself_evaluate(&mut s.glife,&endpoint,ctx.identity(),epoch,tx,ctx.index(),cycle+1);}
        if self.image.thinking_v1.is_none()&&(ctx.kind=="lg2"||ctx.is_heir())&&!s.dead&&cycle%25==0&&(cycle<400 || self.image.continuation_v1.is_some()) {runtime_evaluate(ctx,&mut s.glife,&endpoint,epoch,tx,cycle+1,&mut deliberation);}
        let body=s.encode()?;let body_hash=digest(&body);
        let(stored,_,_)=chunks::store_hashed_guarded(&ctx.root,&body,body_hash,&mut cenv_before_write)?;
        require(stored==body_hash,"stored body address")?;
        let graph_binding=graph::GraphBinding{identity:hex(&ctx.identity()),cycle:s.cycle,
            previous_history_sha256:hex(&self.image.history_sha256),body_sha256:hex(&body_hash)};
        let graph_body=s.glife.checkpoint_encode_timed(&graph_binding,execution.profile==intent_executor::TIMED_PROFILE)?;
        let graph_hash=digest(&graph_body);
        let(graph_stored,_,_)=chunks::store_hashed_guarded(&ctx.root,&graph_body,graph_hash,&mut cenv_before_write)?;
        require(graph_stored==graph_hash,"stored graph address")?;
        #[cfg(test)] if self.image.cenv_v1.is_some(){cenv_capsule_order_point(ctx,s.cycle,"graph_published",json!({"body_sha256":hex(&body_hash),"graph_sha256":hex(&graph_hash)}))?;}
        if self.image.cenv_v1.is_none(){crash_at(crash,s.cycle,"after_body");}
        let mut event=json!({"cycle":s.cycle,"identity":hex(&ctx.identity()),"epoch":self.image.generation,
            "operation":tx,"previous_sha256":hex(&self.image.history_sha256),"action":st.action,
            "atp_before_native":atp_before,"atp_after_native":atp_after_native,"atp_after_effect":s.owner.metabolism.atp,
            "base_cost":base_cost,"graph_net":net,"graph":graph_view(&st),"dead":s.dead,
            "endpoint_after":endpoint,"execution_v1":execution,
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "body_sha256":hex(&body_hash),"body_bytes":body.len(),
            "graph_checkpoint":{"schema":"polaris-graph-checkpoint-v1","sha256":hex(&graph_hash),"bytes":graph_body.len()},
            "receipt_consumption":receipt_consumption});
        if ctx.kind=="astra1" {event["deliberation"]=json!(deliberation);event["active_policy"]=json!(active_policy);event["next_policy"]=json!(s.glife.lineage_flags());}
        if let Some(plan)=&think_plan {event["think_plan_v1"]=plan.reference()?;}
        self.image.continuation_event(&mut event)?;
        if self.image.cenv_v1.is_some(){event["environment_v1"]=serde_json::to_value(
            s.glife.environment_transition().ok_or("CENV1 missing physical transition")?).map_err(|e|e.to_string())?;}
        let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
        if self.image.cenv_v1.is_some(){
            cenv_save_result(ctx,&self.image,&intent,&bytes)?;
            crash_at(crash,s.cycle,"after_body");
        }
        // Provisional bytes only; commit publishes the same Lease payload before the event projection.
        self.state=Some(s);
        Ok((event,bytes))
    }
    fn incoming_receipt(&self,ctx:&Ctx)->Result<Option<(graph::ReceiptAnchor,Vec<u8>,graph::OutcomeReceipt)>,String>{
        if self.image.cycle==0 {return Ok(None);}
        let state=self.state.as_ref().ok_or("receipt state missing")?;
        require(!state.dead&&state.glife.t()<=self.image.authorized_end(),"receipt requires a living in-horizon owner")?;
        let event=self.image.event_bytes(ctx,self.image.cycle)?;
        let anchor=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
            cycle:self.image.cycle,current_epoch:self.image.generation,history_sha256:hex(&self.image.history_sha256),body_sha256:hex(&self.image.body_sha256)};
        let receipt=state.glife.receipt_from_committed(&anchor,&event)?;
        Ok(Some((anchor,event,receipt)))
    }
    /// Prepare the image the event leads to, release the lease, reconcile, reopen.
    fn commit(&mut self,ctx:&Ctx,intent:&Invocation,event:&[u8],crash:&Crash)->Result<(),String>{
        let next=next_image(ctx,&self.image,event)?;
        let payload=next.encode()?;
        let cycle=next.cycle;
        let v:Value=serde_json::from_slice(event).map_err(|e|e.to_string())?;
        let point=if v["execution_v1"]["proposal"]["proposal"]["kind"]=="Maintain"
            && crash.as_ref().is_some_and(|(_,p)|p=="maintain_after_prepare") {"maintain_after_prepare"}else{"after_prepare"};
        self.commit_image(ctx,intent,next,payload,digest(event),crash,cycle,point)
    }
    fn commit_image(&mut self,ctx:&Ctx,intent:&Invocation,next:Image,payload:Vec<u8>,result:[u8;32],crash:&Crash,
        crash_cycle:usize,point:&str)->Result<(),String>{
        cenv_reserve_completion(payload.len())?;
        let mut lease=self.lease.take().ok_or("lease consumed")?;
        lease.prepare_completion(intent,&payload,result).map_err(|e|format!("prepare: {e}"))?;
        drop(lease);
        crash_at(crash,crash_cycle,point);
        match reconcile(ctx,intent.transaction)? {
            Reconciliation::Committed(_)=>{},
            Reconciliation::Unknown{..}=>return Err("prepared completion not found".into()),
        }
        if intent.native_operation!=0 {crash_at(crash,crash_cycle,"after_head");}
        let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|format!("reopen: {e}"))?;
        require(lease.payload().map_err(|e|e.to_string())?==payload,"published image differs")?;
        materialize_committed_event(ctx,&mut lease,&next)?;
        if intent.native_operation!=0 {crash_at(crash,crash_cycle,"after_event");}
        self.image=next;self.lease=Some(lease);Ok(())
    }
}
fn profile_summary(owner:&Organism)->Value {
    json!({"force_hap_once":owner.force_hap_once,"forced_d_model_target":owner.forced_d_model_target,
        "force_rtl_test":owner.force_rtl_test,"probabilistic_state_present":owner.probabilistic_state.is_some(),
        "world_surface_present":owner.world_surface.is_some(),"drive_reward_coupling":owner.drive_reward_coupling})
}
fn birth_owner()->Result<Organism,String>{
    let mut owner=Organism::new(1024,4,START_ATP,1500.0);
    // A fresh resident has no external architect growth/RTL command pending.
    owner.force_hap_once=false;
    owner.forced_d_model_target=None;
    owner.force_rtl_test=false;
    require(owner.init_field_heart_if_needed()&&owner.init_active_inference_if_needed(),"birth field/AIF")?;
    Ok(owner)
}
fn init(ctx:&Ctx)->Result<Value,String>{
    require(!ctx.store().exists(),"namespace already exists; no replacement birth")?;
    let funding=funding_record(ctx)?;
    // NRGRAPH10: provenance first — the parent's finished history (or none), bound into the genesis of this history.
    let parent=match ctx.parent() {
        None if ctx.kind=="schild"=>json!({"source":"stand_heritage","label":TERRITORY,"index":ctx.index(),"generation":ctx.generation(),"policy":"base, self-evaluation by imagination every 25 ticks (NSELF1)"}),
        None if ctx.kind=="lg2"=>json!({"source":"stand_heritage","label":TERRITORY,"index":ctx.index(),"generation":ctx.generation(),"policy":"base, self-evaluation by full-belief imagination every 25 ticks (NSWAP1 Self2)"}),
        None if ctx.kind=="pchild2"=>json!({"source":"stand_heritage","label":TERRITORY,"index":ctx.index(),"generation":ctx.generation(),"policy":"nt2: NoNeed + TwoLeg"}),
        None=>Value::Null,
        Some(p) if ctx.is_heir()=>{let(image,s)=finished_parent(&p)?;json!({"kind":p.kind,"identity":hex(&p.identity()),
            "history_sha256":hex(&image.history_sha256),"cycle":image.cycle,"dead":s.dead,"trace":format!("{:016x}",s.glife.now().trace),
            "heritage":"snapshot and poison belief (NBHERIT1)","policy":"base, self-evaluation by full-belief imagination every 25 ticks (NSWAP1 Self2, generation-3 seeds)"})},
        Some(p)=>{let(image,s)=finished_parent(&p)?;json!({"kind":p.kind,"identity":hex(&p.identity()),
            "history_sha256":hex(&image.history_sha256),"cycle":image.cycle,"dead":s.dead,"trace":format!("{:016x}",s.glife.now().trace)})},
    };
    json_new(&ctx.root.join("PROVENANCE.json"),&json!({"version":"NRGRAPH10","kind":ctx.kind,"generation":ctx.generation(),
        "territory":{"label":TERRITORY,"index":ctx.index()},"parent":parent,"research_funding":funding}))?;
    let(world_seed,explore_seed,cue_seed,native_seed)=(ctx.seed("world"),ctx.seed("explore"),ctx.seed("cue"),ctx.seed("native"));
    json_new(&ctx.root.join("BIRTH_START.json"),&json!({"new_owners":1,"funded_atp":START_ATP,
        "territory":{"label":ctx.label(),"index":ctx.index(),"family":"G3_seasons","unannounced":"poison of one kind, invisible to inspection, switching kind between generations with p 0.2","cultivation":true},
        "agent":"g1: B9E (calibrated, experience over a later inspection) with a passive filter, b05 reports (AG1-E* parent_life_n); g2 and pchild: AG1-E5 HMix (the parent's final snapshot and posterior, hazard h uniform on {0, 1/800, 1/200, 1/50}, its own VOI gate and the label known-safe iff p < EAT and voi <= ASK) in the ABA world (the poison swaps kind at tp and back at tp + 100)","generation":ctx.generation(),"inert_stakes_world_seed":world_seed,"inert_exploration_seed":explore_seed,
        "inert_cue_seed":cue_seed,"native_seed":native_seed,"seed_replacement":false,"kind":ctx.kind,"version":"NRGRAPH10",
        "purpose":"the native Agent-1: in a world that changes and changes back, the child notices its own surprise, pays for its own inspection, changes its decision and learns how fast its world changes; the heritage is re-derived from the parent's recorded life at every load",
        "fresh_external_directives":false,"research_funding":funding}))?;
    for n in ["chunks","manifests","events","tmp","recoveries"]{fs::create_dir(ctx.root.join(n)).map_err(|e|e.to_string())?;}
    let mut owner=birth_owner()?;
    let config=StakesWorldConfig{seed:world_seed,p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:3.0};
    let session=StakesLifeSession::attach_sensing(&mut owner,config,CUE_Q,cue_seed,explore_seed,native_seed)
        .map_err(|e|format!("birth attach {e:?}"))?;
    let body=checkpoint_body::encode_session(&session)?;
    let(hash,_,_)=chunks::store(&ctx.root,&body)?;
    let initial_graph=if ctx.kind=="mchild"||ctx.kind=="pchild2"||ctx.kind=="schild"||ctx.kind=="lg2"||ctx.is_heir() {
        let g=birth_glife(ctx)?;
        let binding=graph::GraphBinding{identity:hex(&ctx.identity()),cycle:0,
            previous_history_sha256:hex(&digest(&genesis(ctx)?)),body_sha256:hex(&hash)};
        let bytes=g.checkpoint_encode(&binding)?;let(h,_,_)=chunks::store(&ctx.root,&bytes)?;
        Some(InitialGraph{sha256:h,bytes:bytes.len(),binding})
    }else{None};
    let image=Image{schema:SCHEMA.into(),identity:ctx.identity(),generation:0,cycle:0,body_sha256:hash,body_bytes:body.len(),
        history_sha256:digest(&genesis(ctx)?),endpoint:port::Endpoint::new(ctx.identity()),base_cost:0.0,graph_net:0.0,committed_event_v1:None,
        executor_profile_v1:if ctx.kind=="mchild" {Some(intent_executor::PROFILE.into())} else if ctx.kind=="pchild2"||ctx.kind=="schild"||ctx.kind=="lg2"||ctx.is_heir() {Some(intent_executor::TIMED_PROFILE.into())} else {None},
        birth_graph_checkpoint_v1:initial_graph,continuation_v1:None,thinking_v1:None,thinking_window_v1:None,cenv_v1:None};
    let lease=Lease::bootstrap(&ctx.store(),ctx.authority_identity(),&image.encode()?).map_err(|e|e.to_string())?;
    let result=json!({"status":"RESIDENT_BORN","new_births":1,"cycle":0,"atp":START_ATP,"revision":lease.head().revision,
        "body_sha256":hex(&hash),"body_bytes":body.len(),"research_funding":funding,
        "initial_graph":image.birth_graph_checkpoint_v1});
    json_new(&ctx.root.join("BIRTH_DONE.json"),&result)?;Ok(result)
}
/// Read-only gate: the graph life with an in-memory organism (no store, no lease, nothing written) for up to
/// `count` cycles, against the stand's own life on the same territory.
fn preview(ctx:&Ctx,count:usize)->Result<Value,String>{
    // The same organism the resident gets: birth, the inert stakes session attached, through the body codec.
    let mut born=birth_owner()?;
    let config=StakesWorldConfig{seed:ctx.seed("world"),p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:3.0};
    let session=StakesLifeSession::attach_sensing(&mut born,config,CUE_Q,ctx.seed("cue"),ctx.seed("explore"),ctx.seed("native"))
        .map_err(|e|format!("preview attach {e:?}"))?;
    let body=checkpoint_body::encode_session(&session)?;
    drop(session);
    let(mut owner,mut world,mut controller,_,_)=checkpoint_body::restore_parts(&body)?;
    let mut glife=graph::GraphLife::birth(TERRITORY,TERRITORY_INDEX,ctx.generation(),
        graph::stand_heritage(TERRITORY,TERRITORY_INDEX,ctx.generation()).as_ref());
    let(mut base,mut net_sum)=(0.0f32,0.0f32);
    let mut executed=0;
    let mut codec_checks=0;
    // The body through the codec in memory (A1-2): what the resident commits must restore at this cycle.
    let mut round_trip=|owner:&mut Organism,world:&World,controller:&Controller,c:usize|->Result<(),String>{
        let atp=owner.metabolism.atp;
        let copy=World{config:world.config,rng:world.rng.clone(),rich:world.rich,reserve:world.reserve,draws:world.draws};
        let session=StakesLifeSession{owner,world:copy,controller:controller.clone(),cycle:c,dead:false,poisoned:false};
        let b=checkpoint_body::encode_session(&session)?;
        let(o,_,_,cycle,_)=checkpoint_body::restore_parts(&b)?;
        require(cycle==c&&o.metabolism.atp==atp,"preview body codec round trip")?;
        codec_checks+=1;Ok(())
    };
    for c in 1..=count {
        if glife.dead()||!owner.is_alive(){break;}
        inert_draws(&mut world,&mut controller)?;
        let atp_before=owner.metabolism.atp;
        owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRGRAPH10".into()});
        let after=owner.metabolism.atp;
        require(after==(atp_before-1.0).max(0.0),"preview native base")?;
        let st=glife.cycle();
        require(glife.t()==c,"preview graph cycle")?;
        let target=st.atp.max(0.0) as f32;
        let net=target-after;
        if net<0.0 {owner.metabolism.drain(-net);} else if net>0.0 {owner.metabolism.recharge(net);}
        require(owner.metabolism.atp==target&&owner.is_alive()!=st.dead,"preview energy and death")?;
        base+=atp_before-after;net_sum+=net;
        require(owner.metabolism.atp==START_ATP-base+net_sum,"preview ledger")?;
        executed=c;
        if c%50==0&&owner.is_alive() {round_trip(&mut owner,&world,&controller,c)?;}
    }
    if executed%50!=0&&owner.is_alive() {round_trip(&mut owner,&world,&controller,executed)?;}
    let(surv,trace,harvests,cults)=graph::stand_life(TERRITORY,TERRITORY_INDEX,ctx.generation());
    let g=glife.now();
    // A full life (dead, or every cycle of the horizon) must equal the stand's life; a partial run only must not fail.
    let full=glife.dead()||executed==400;
    let same=g.trace==trace&&glife.surv()==surv&&g.harvests==harvests&&g.cultivations==cults;
    let status=if !full {"NRGRAPH10_PREVIEW_PARTIAL"} else if same {"NRGRAPH10_PREVIEW_PASS"} else {"NRGRAPH10_PREVIEW_MISMATCH"};
    Ok(json!({"status":status,"graph_surv":glife.surv(),
        "territory":{"label":ctx.label(),"index":ctx.index()},"cycles":executed,"graph":graph_view(&g),
        "stand":{"surv":surv,"trace":format!("{trace:016x}"),"harvests":harvests,"cultivations":cults},
        "native_calls":executed,"codec_round_trips":codec_checks,"new_births":0,"commits":0}))
}
fn named_manifests(ctx:&Ctx,through:usize)->Result<Vec<String>,String>{
    let birth:Value=serde_json::from_slice(&read(&ctx.root.join("BIRTH_DONE.json"),1024*1024)?).map_err(|e|e.to_string())?;
    let mut out=vec![birth["body_sha256"].as_str().ok_or("birth body")?.to_string()];
    for c in 1..=through {
        let v:Value=serde_json::from_slice(&read(&ctx.event_path(c),1024*1024)?).map_err(|e|e.to_string())?;
        out.push(v["body_sha256"].as_str().ok_or("event body")?.to_string());
        if !v["graph_checkpoint"].is_null() {
            out.push(v["graph_checkpoint"]["sha256"].as_str().ok_or("event graph checkpoint")?.to_string());
        }
    }
    Ok(out)
}
fn listing(dir:&Path)->Result<Vec<String>,String>{
    let mut v:Vec<String>=fs::read_dir(dir).map_err(|e|e.to_string())?
        .map(|e|e.map(|e|e.file_name().to_string_lossy().into_owned()).map_err(|e|e.to_string())).collect::<Result<_,_>>()?;
    v.sort();Ok(v)
}
/// Recovery in a new process. Never invents state: it completes exactly one pending cycle.
fn recover(ctx:&Ctx,crash:&Crash)->Result<Value,String>{
    if let Some(result)=recover_cenv(ctx,crash)? {return Ok(result);}
    let tx=match Lease::open_existing(&ctx.store(),ctx.authority_identity()) {
        Ok(mut lease)=>{
            let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
            image.check_executable()?;
            let delivered=materialize_committed_event(ctx,&mut lease,&image)?;
            let record=json!({"status":if delivered {"COMMITTED_EVENT_MATERIALIZED"}else{"CLEAN_NOTHING_TO_RECOVER"},
                "cycle":image.cycle,"transaction":lease.head().last_operation,"native_calls":0,"new_births":0,
                "orphan_manifests":Vec::<String>::new(),"tmp_leftovers":listing(&ctx.root.join("tmp"))?});
            if delivered {json_new(&ctx.root.join(format!("recoveries/event_t{:010}.json",lease.head().last_operation)),&record)?;}
            return Ok(record);
        },

        Err(LeaseError::Dirty{operation,..})=>operation,
        Err(e)=>return Err(format!("open: {e}")),
    };
    let tmp_before=listing(&ctx.root.join("tmp"))?;
    continuation_recovery_guard(ctx,tx)?;
    if let Reconciliation::Committed(c)=reconcile(ctx,tx)? {
        let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|e.to_string())?;
        let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
        let request=lease.invocation(tx).map_err(|e|e.to_string())?.ok_or("reconciled invocation")?.request;
        materialize_committed_event(ctx,&mut lease,&image)?;
        drop(lease);
        let resident=Resident::load(ctx)?;

        let after=resident.summary(ctx)?;
        let(kind,family,cycle)=if c.native_operation==0 && ThinkWork::parse(&request)?.is_some() {("think_work_reconciled","think_work",resident.image.cycle as u64)}
            else if c.native_operation==0 && native_think::Settlement::parse(&request)?.is_some() {("think_settlement_reconciled","think_settlement",resident.image.cycle as u64)}
            else if c.native_operation==0 {("enter_reconciled","enter",resident.image.cycle as u64)}
            else {("reconciled","step",c.native_operation)};
        let record=json!({"kind":kind,"family":family,"transaction":tx,"cycle":cycle,"after":after,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0,"native_calls":0,"cursor_advance_calls":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let(mut lease,intent)=resume_unprepared(&ctx.store(),ctx.authority_identity(),tx).map_err(|e|format!("resume: {e}"))?;
    let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
    let state=State::decode(ctx,&image)?;
    if intent.native_operation==0 {
        if let Some(r)=ThinkWork::parse(&intent.request)? {
            require(intent.origin_epoch==image.generation,"work recovery epoch")?;
            let at=image.cycle;let cap=r.proposal.cap;
            let next=r.settled(&image,None)?; // Unknown computation becomes LOST. Never retry Cursor::advance.
            let payload=next.encode()?;
            let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
            resident.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,at,"work_after_prepare")?;
            let record=json!({"kind":"think_work_lost","family":"think_work","transaction":tx,"cycle":at,
                "lost_bounds":[0,cap],"after":resident.summary(ctx)?,"native_calls":0,"cursor_advance_calls":0,
                "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
            json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
        }
        if let Some(r)=native_think::Settlement::parse(&intent.request)? {
            require(intent.origin_epoch==image.generation,"settlement recovery epoch")?;
            let at=image.cycle;
            let next=image.settled_thinking(&r)?;
            let payload=next.encode()?;
            let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
            resident.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,at,"enter_after_prepare")?;
            let record=json!({"kind":"think_settlement_recovered","family":"think_settlement","transaction":tx,
                "cycle":at,"after":resident.summary(ctx)?,"native_calls":0,"cursor_advance_calls":0,
                "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
            json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
        }
        // An interrupted epoch entry: nothing but the image changes; enter again in this transaction.
        let at=image.cycle;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=entered_image_request(ctx,&resident.image,&intent.request)?;
        require(intent.origin_epoch==next.generation,"entry intent binds the next epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        resident.commit_image(ctx,&intent,next,payload,result,crash,at,"enter_after_prepare")?;
        let record=json!({"kind":"enter_redo","family":"enter","transaction":tx,"cycle":at,"after":resident.summary(ctx)?,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let cycle=image.cycle+1;
    require(intent.native_operation==cycle as u64&&intent.origin_epoch==image.generation&&!state.dead,
        "intent binds the next cycle of a living resident")?;
    let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
    let event_path=ctx.event_path(cycle);
    let mut adopted_pair:Option<[String;2]>=None;
    let(kind,orphans)=if event_path.exists() {
        // Roll forward: the event is durable evidence of this cycle's effects; its body must exist.
        let bytes=read(&event_path,1024*1024)?;
        let v:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
        require(v["operation"]==tx,"event names the pending transaction")?;
        let next=next_image(ctx,&resident.image,&bytes)?;
        let state=State::from_body(ctx,&next)?;
        resident.state=Some(state);
        resident.commit(ctx,&intent,&bytes,crash)?;
        ("roll_forward",Vec::<String>::new())
    } else {
        // Redo: nothing durable recorded this cycle's effects; any body the crashed attempt
        // stored is named by no event and is recorded here, never deleted.
        let named=named_manifests(ctx,resident.image.cycle)?;
        let mut listed:Vec<String>=Vec::new();
        for n in listing(&ctx.root.join("recoveries"))? {
            let r:Value=serde_json::from_slice(&read(&ctx.root.join("recoveries").join(n),1024*1024)?).map_err(|e|e.to_string())?;
            for o in r["orphan_manifests"].as_array().ok_or("recovery orphans")? {listed.push(o.as_str().ok_or("orphan")?.to_string());}
        }
        let orphans:Vec<String>=listing(&ctx.root.join("manifests"))?.into_iter()
            .map(|n|n.trim_end_matches(".json").to_string()).filter(|b|!named.contains(b)&&!listed.contains(b)).collect();
        // RECOVER-A1: old owners retain their exact recovery path. Astra may adopt one saved result.
        let orphans=if ctx.kind=="astra1" {exclude_initial_graph(&resident.image,orphans)} else {orphans};
        if ctx.kind=="astra1" {validate_adoption_invocation(&resident.image,&intent)?;}
        let adopted=if ctx.kind=="astra1" {resident.adopt_saved_invocation(ctx,&intent,&orphans)?} else {None};
        if let Some((bytes,pair))=adopted {
            resident.commit(ctx,&intent,&bytes,crash)?;
            adopted_pair=Some(pair.clone());
            ("redo_adopted",orphans.into_iter().filter(|o|!pair.contains(o)).collect::<Vec<_>>())
        } else {
            let(_,bytes)=resident.advance(ctx,crash,tx)?;
            resident.commit(ctx,&intent,&bytes,crash)?;
            ("redo",orphans)
        }
    };
    let mut record=json!({"kind":kind,"family":"step","transaction":tx,"cycle":cycle,"after":resident.summary(ctx)?,
        "tmp_leftovers":tmp_before,"orphan_manifests":orphans,"new_births":0});
    if let Some(pair)=adopted_pair {record["adopted"]=json!(pair);record["native_calls"]=json!(0);}
    json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;Ok(record)
}
include!("orphan_adoption.inc.rs");
#[cfg(feature="astra-continuity-proof")]
include!("think_probe.inc.rs");
#[cfg(feature="astra-continuity-proof")]
include!("retention_probe.inc.rs");
#[cfg(feature="astra-continuity-proof")]
include!("retention_legacy_window.inc.rs");
#[cfg(feature="astra-saved-recovery-proof")]
include!("saved_adoption_probe.inc.rs");
/// Only canonical CLI operations are public; no owner/token/data import API.
/// args: <g1|g2|pchild|mchild> init | status | preview <count> | recover | recover-crash <cycle> <point> | run <expected> <count>
///       | run-crash <expected> <count> <cycle> <point>
pub fn resident_a1_cli(args:&[String])->Result<Value,String>{
    if args.first().map(String::as_str)==Some("dry-qualify") {return dry_qualify(args);}
    if args.first().map(String::as_str)==Some("heritage-check") {return heritage_check();}
    if args.first().map(String::as_str)==Some("lineage-heritage-check") {return lineage_heritage_check();}
    if args.first().map(String::as_str)==Some("dry-qualify-lineage") {return dry_qualify_lineage(args);}
    let usage="usage: nrgraph10 <g1|g2|pchild|mchild> init | status | preview count | recover | recover-crash cycle point | run expected count | run-crash expected count cycle point";
    let ctx=Ctx::new(args.first().ok_or(usage)?)?;
    let num=|i:usize|->Result<usize,String>{args.get(i).ok_or(usage.to_string())?.parse().map_err(|e|format!("{e}"))};
    if args.get(1).map(String::as_str)==Some("plan") {return runtime_plan(&ctx);}
    if args.get(1).map(String::as_str)==Some("forecast") {return runtime_forecast(&ctx,Path::new(args.get(2).ok_or("forecast output directory")?));}
    if args.get(1).map(String::as_str)==Some("verify-forecast") {return runtime_verify_forecast(Path::new(args.get(2).ok_or("forecast directory")?),Path::new(args.get(3).ok_or("expected forecast")?));}
    if args.get(1).map(String::as_str)==Some("preview") {
        require(ctx.kind!="astra1","unfunded native preview disabled for astra1")?;
        let count=num(2)?;
        require((1..=400).contains(&count),"preview count outside 1..400")?;
        return preview(&ctx,count);
    }
    require(fs::canonicalize(&ctx.root).map_err(|e|e.to_string())?==ctx.root,"canonical root")?;
    match args.get(1).map(String::as_str).unwrap_or("") {
        "init"=>init(&ctx),
        "status"=>Resident::load(&ctx)?.summary(&ctx),
        "plan-run"=>{let resident=Resident::load(&ctx)?;let state=resident.state.as_ref().ok_or("state")?;resident.image.check_run(num(2)?,num(3)?,state.dead)?;Ok(json!({"status":"ADMITTED_WITHOUT_EXECUTION","native_calls":0,"new_births":0}))},
        "continuation-plan"=>continuation_plan(&ctx),
        "cenv-enter"=>Resident::load(&ctx)?.enter_cenv(&ctx,Path::new(args.get(2).ok_or("CENV1 approval path")?)),
        "cenv-verify"=>cenv_verify_committed(&ctx),
        "cenv-enter-crash"=>Err("CENV1 entry fault injection requires an isolated qualification harness".into()),
        mode@("cenv-run"|"cenv-run-crash")=>{
            let(expected,count)=(num(2)?,num(3)?);
            let mut r=Resident::load(&ctx)?;
            require(r.image.cenv_v1.is_some(),"CENV1 requires separate arming")?;
            let s=r.state.as_ref().ok_or("state")?;
            r.image.check_run(expected,count,s.dead)?;
            require(count>0 && count<=cenv_batch_limit(&ctx,&r.image)?,"CENV1 batch exceeds disk/window admission")?;
            let crash=if mode=="cenv-run-crash"{
                require(expected==436 && count==1,"CENV1 fixed one-tick crash stage")?;
                Some((437,"after_body".into()))
            }else{
                if expected==436 {
                    require(count==1,"CENV1 first stage is exactly one ordinary tick")?;
                }else{
                    require(expected>=437,"CENV1 invalid first stage")?;
                    cenv_check_post437_storage(&ctx,&r.image)?;
                }
                None
            };
            r.enter(&ctx,expected,&None)?;
            require(count<=cenv_batch_limit(&ctx,&r.image)?,"CENV1 disk changed during epoch entry")?;
            let mut executed=0;
            for _ in 0..count {
                if r.state.as_ref().ok_or("state")?.dead{break;}
                let e=r.step(&ctx,&crash)?;executed+=1;
                println!("{}",json!({"cycle":e["cycle"],"action":e["action"],"atp":e["atp_after_effect"],"dead":e["dead"]}));
            }
            Ok(json!({"status":"CENV1_SAVED","after":r.summary(&ctx)?,"native_cycles":executed,"new_births":0,"external_atp":0}))
        },
        "think-plan"=>thinking_plan(&ctx),
        "retention-plan"=>{
            let r=Resident::load(&ctx)?;let h=r.lease.as_ref().ok_or("lease")?.head();
            Ok(json!({"status":"NOT_AUTHORIZED","proposal":retention_proposal(&ctx,&r.image,h,executable_digest()?)?,
                "native_calls":0,"new_births":0,"recommendation_applied":false}))
        },
        "think-enter"=>Resident::load(&ctx)?.enter_thinking(&ctx,&None),
        #[cfg(feature="astra-continuity-proof")]
        "think-probe"=>thinking_probe(&ctx,Path::new(args.get(2).ok_or(usage)?)),
        #[cfg(feature="astra-continuity-proof")]
        "retention-probe"=>retention_probe(&ctx,Path::new(args.get(2).ok_or(usage)?)),
        mode@("think-step"|"think-step-crash")=>{
            let mut r=Resident::load(&ctx)?;let expected=num(2)?;let cap=num(3)? as u64;
            require(expected==r.image.cycle,"Think expected cycle")?;r.image.check_think_dispatch(true)?;
            let w=r.image.thinking_window_v1.as_ref().ok_or("Think window")?;
            require(cap==w.atoms,"Think fixed cap")?;
            let crash=if mode=="think-step-crash"{Some((expected+1,"after_body".into()))}else{None};
            r.enter(&ctx,expected,&None)?;
            let event=r.think_step(&ctx,cap,&crash)?;
            Ok(json!({"status":"THINK_INTERVAL_SAVED","event":event,"after":r.summary(&ctx)?,"native_calls":1,"new_births":0}))
        },
        mode@("think-work"|"think-work-crash")=>{
            let mut r=Resident::load(&ctx)?;let expected=num(2)?;
            require(expected==r.image.cycle,"work expected cycle")?;ThinkWork::new(&r.image)?;
            let crash=if mode=="think-work-crash"{Some((expected,"work_after_prepare".into()))}else{None};
            r.enter(&ctx,expected,&None)?;r.work_thinking(&ctx,&crash)
        },
        "continuation-enter"=>Resident::load(&ctx)?.enter_continuation(&ctx,&None),
        "continuation-enter-crash"=>Resident::load(&ctx)?.enter_continuation(&ctx,&Some((400,"enter_after_prepare".into()))),
        #[cfg(feature="astra-continuity-proof")]
        "continuation-probe"=>continuation_probe(&ctx,Path::new(args.get(2).ok_or(usage)?)),
        "timing-contract-check"=>timing_contract_check(&ctx),
        mode@("timing-migrate"|"timing-migrate-crash")=>{
            let expected=num(2)?;
            let crash=if mode=="timing-migrate-crash"{Some((expected,"enter_after_prepare".into()))}else{None};
            Resident::load(&ctx)?.enter_mode(&ctx,expected,&crash,true)
        },
        "tamper-check"=>tamper_check(&ctx),
        "recover"=>recover(&ctx,&None),
        "recover-crash"=>{
            let point=args.get(3).ok_or(usage)?.clone();
            require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
            recover(&ctx,&Some((num(2)?,point)))
        },
        #[cfg(feature="astra-saved-recovery-proof")]
        "saved-adoption-probe"=>saved_adoption_probe(&ctx,Path::new(args.get(2).ok_or(usage)?)),
        mode@("run"|"run-crash")=>{
            let(expected,count)=(num(2)?,num(3)?);
            require((1..=128).contains(&count),"run count outside1..128")?;
            let crash:Crash=if mode=="run-crash" {
                let point=args.get(5).ok_or(usage)?.clone();
                require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
                Some((num(4)?,point))
            } else {None};
            let mut resident=Resident::load(&ctx)?;
            require(resident.image.cenv_v1.is_none(),"CENV1 requires cenv-run resource admission")?;
            let state=resident.state.as_ref().ok_or("state")?;
            resident.image.check_run(expected,count,state.dead)?;
            resident.image.check_think_dispatch(false)?;
            let entry=resident.enter(&ctx,expected,&crash)?;
            let lock=std::process::Command::new(std::env::current_exe().map_err(|e|e.to_string())?)
                .args([ctx.kind,"status"]).output().map_err(|e|e.to_string())?;
            require(!lock.status.success()&&String::from_utf8_lossy(&lock.stderr).contains("Locked"),"second process exclusion")?;
            let mut executed=0;
            for _ in 0..count {
                if resident.state.as_ref().ok_or("state")?.dead{break;}
                let event=resident.step(&ctx,&crash)?;println!("{}",json!({"event":event}));executed+=1;
            }
            let out=json!({"status":"RESIDENT_SAVED","entry":entry,"after":resident.summary(&ctx)?,"native_cycles":executed,
                "new_births":0,"second_process_locked":true});
            json_new(&ctx.root.join(format!("exit_{:08}.json",resident.image.generation)),&out)?;Ok(out)
        },
        _=>Err(usage.into()),
    }
}

include!("captured_event.inc.rs");

include!("repair_trace.inc.rs");
include!("birth_funding.inc.rs");

include!("timing_migration.inc.rs");

/// NTRANSFER1 (polaris_program/native_transfer_v1/PROTOCOL_RU.md): in-core qualification of the dry transition without
/// any owner, Lease, store or grant. One life of territory world k from birth (stand heritage, fresh Endpoint), each cycle
/// `intent_executor::cycle_timed` with no incoming receipt (as NDRY1), optionally with `set_policy_nt2`. The summary has
/// the shape of the dry experiments' life objects.
fn dry_life_nt2(k:usize,policy:bool)->Value{
    let h=graph::stand_heritage(TERRITORY,k,2);
    let mut g=graph::GraphLife::birth(TERRITORY,k,2,h.as_ref());
    if policy {g.set_policy_nt2();}
    let mut ep=port::Endpoint::new([0;32]);
    let(mut op,mut repairs,mut fees,mut min_atp,mut error)=(0u64,0u32,0.0f64,g.atp(),None::<String>);
    let mut actions=std::collections::BTreeMap::<String,u32>::new();
    while !g.dead()&&g.t()<400 {
        op+=1;
        let auth=intent_executor::Authority{identity:[0;32],epoch:0,operation:op};
        match intent_executor::cycle_timed(&mut g,&mut ep,auth,None,&mut |_,_,_|Ok(()),true) {
            Ok((s,_,x))=>{
                if x.repair.is_some(){repairs+=1;fees+=f64::from(x.fee);}
                min_atp=min_atp.min(g.atp());
                *actions.entry(if x.repair.is_some(){"Maintain".to_string()}else{s.action.clone()}).or_default()+=1;
            }
            Err(e)=>{error=Some(e);break;}
        }
    }
    let v=serde_json::to_value(&g).unwrap_or(Value::Null);
    let sim=&v["life"]["Child"]["sim"];
    let now=g.now();
    json!({"k":k,"t":g.t(),"surv":g.surv(),"dead":g.dead(),"alive_at_400":!g.dead()&&g.t()==400,"end_atp":g.atp(),"min_atp":min_atp,
        "income":sim["income"],"spent":sim["spent"],"repairs":repairs,"repair_fees":fees,"harvests":now.harvests,"toxic_harvests":now.toxic_harvests,
        "inspects":now.inspects,"cultivations":now.cultivations,"moves":now.moves,"actions":actions,"error":error})
}

/// `dry-qualify <policy|base> SAVED_LIVES.jsonl <field|-> NEW_OUTPUT.jsonl`: every world of the saved file, compared
/// with its saved life object (`field` of the line, or `-` for the line itself without `all4_positive`). Read-only on
/// the input; the output file must not exist. Six worker threads by world; each life depends only on k.
fn dry_qualify(args:&[String])->Result<Value,String>{
    let usage="usage: dry-qualify <policy|base> SAVED_LIVES.jsonl <field|-> NEW_OUTPUT.jsonl";
    require(args.len()==5,usage)?;
    let mode=args[1].clone();let policy=match args[1].as_str(){"policy"=>true,"base"=>false,"self"=>false,_=>return Err(usage.into())};
    let selfmode=mode=="self";
    let text=fs::read_to_string(&args[2]).map_err(|e|e.to_string())?;
    let field=args[3].clone();
    let mut saved=Vec::new();
    for line in text.lines() {
        let v:Value=serde_json::from_str(line).map_err(|e|e.to_string())?;
        if mode=="self"&&v["set"]!="holdout8" {continue;}
        let k=v["k"].as_u64().ok_or("saved line without k")? as usize;
        let mut life=if field=="-" {v.clone()} else {v[field.as_str()].clone()};
        if let Some(o)=life.as_object_mut(){o.remove("all4_positive");}
        require(life.is_object(),"saved life object missing")?;
        saved.push((k,life));
    }
    let mut out=OpenOptions::new().write(true).create_new(true).open(&args[4]).map_err(|e|e.to_string())?;
    let ks:Vec<usize>=saved.iter().map(|x|x.0).collect();
    let mut lives:Vec<(usize,Value)>=std::thread::scope(|s|{
        let hs:Vec<_>=(0..6).map(|i|{let ks=&ks;s.spawn(move||ks.iter().skip(i).step_by(6).map(|&k|(k,if selfmode {dry_life_self(k)} else {dry_life_nt2(k,policy)})).collect::<Vec<_>>())}).collect();
        hs.into_iter().flat_map(|h|h.join().unwrap_or_default()).collect()
    });
    lives.sort_by_key(|x|x.0);
    let mut mismatches=0usize;let mut errors=0usize;let mut first=Value::Null;
    for (k,saved_life) in &saved {
        let mine=&lives.iter().find(|x|x.0==*k).ok_or("missing life")?.1;
        if !mine["error"].is_null(){errors+=1;}
        let same=mine==saved_life;
        if !same{mismatches+=1;if first.is_null(){first=json!({"k":k,"core":mine,"saved":saved_life});}}
        writeln!(out,"{}",json!({"k":k,"same":same,"core":mine})).map_err(|e|e.to_string())?;
    }
    out.sync_all().map_err(|e|e.to_string())?;
    Ok(json!({"status":if mismatches==0&&errors==0&&lives.len()==saved.len(){"DRY_QUALIFY_EXACT"}else{"DRY_QUALIFY_MISMATCH"},
        "mode":args[1],"worlds":saved.len(),"mismatches":mismatches,"errors":errors,"first_mismatch":first,
        "native_steps":0,"new_births":0,"owners_touched":0}))
}

/// NPLIFE1 blocking check (read-only): the stand heritage of territory 1392, generation 2, equals the heritage of the
/// finished native g1 (its recorded life replayed by `finished_parent`). Writes nothing.
fn heritage_check()->Result<Value,String>{
    let p=Ctx::new("g1")?;
    let(image,s)=finished_parent(&p)?;
    let native=s.glife.heritage().to_json();
    let stand=graph::stand_heritage(TERRITORY,TERRITORY_INDEX,2).ok_or("stand heritage missing")?.to_json();
    let same=native==stand;
    Ok(json!({"status":if same {"HERITAGE_EQUAL"} else {"HERITAGE_DIFFERS"},"territory_index":TERRITORY_INDEX,
        "g1_cycle":image.cycle,"g1_dead":s.dead,"native_sha256":hex(&digest(native.to_string().as_bytes())),
        "stand_sha256":hex(&digest(stand.to_string().as_bytes())),"native_steps":0,"owners_written":0}))
}

/// NSLIFE1: NSELF1's self-evaluation (native_self_policy_v1/PROTOCOL_RU.md), the same rule: 8 variants (need gate, TwoLeg,
/// B4) × 6 worlds imagined from the agent's own knowledge; U = ticks + ATP/1000; switch to the first best variant if it
/// beats the current one by more than 1 tick. Imagined lives run on copies (graph, Endpoint) with no repair phase:
/// nothing is written, no native RNG is drawn.
fn nself_evaluate(g:&mut graph::GraphLife,ep:&port::Endpoint,identity:[u8;32],epoch:u64,op:u64,k:usize,t:usize)->Option<Value>{
    let current=g.policy_flags();
    let mut means:Vec<([bool;3],f64)>=Vec::new();
    for i in 0..8usize {
        let cfg=[i&1!=0,i&2!=0,i&4!=0];
        let mut sum=0.0;
        for j in 0..6usize {
            let mut img=g.imagine(&format!("NSELF1|imagine|{TERRITORY}|{k}|{t}|{j}"),cfg);
            let mut ep2:port::Endpoint=serde_json::from_value(serde_json::to_value(ep).ok()?).ok()?;
            let mut o=op;
            while !img.dead()&&img.t()<400 {
                o+=1;
                let auth=intent_executor::Authority{identity,epoch,operation:o};
                if intent_executor::cycle_timed(&mut img,&mut ep2,auth,None,&mut |_,_,_|Ok(()),true).is_err() {break;}
            }
            sum+=img.surv() as f64+img.atp().max(0.0)/1000.0;
        }
        means.push((cfg,sum/6.0));
    }
    let cur=means.iter().find(|m|m.0==current)?.1;
    let best=means.iter().cloned().fold(None::<([bool;3],f64)>,|b,m|match b {Some(x) if x.1>=m.1=>Some(x),_=>Some(m)})?;
    if best.1>cur+1.0&&best.0!=current {
        g.set_flags(best.0);
        Some(json!({"t":t,"from":current,"to":best.0,"u_current":cur,"u_best":best.1}))
    } else {None}
}

/// NSLIFE1 q3: the in-core self life (NSELF1's Self arm) with the summary of the dry experiments.
fn dry_life_self(k:usize)->Value{
    let h=graph::stand_heritage(TERRITORY,k,2);
    let mut g=graph::GraphLife::birth(TERRITORY,k,2,h.as_ref());
    g.set_flags([true,false,false]);
    let mut ep=port::Endpoint::new([0;32]);
    let(mut op,mut repairs,mut fees,mut min_atp,mut error)=(0u64,0u32,0.0f64,g.atp(),None::<String>);
    let mut actions=std::collections::BTreeMap::<String,u32>::new();
    while !g.dead()&&g.t()<400 {
        let t=g.t()+1;
        if (t-1)%25==0 {let _=nself_evaluate(&mut g,&ep,[0;32],0,op,k,t);}
        op+=1;
        let auth=intent_executor::Authority{identity:[0;32],epoch:0,operation:op};
        match intent_executor::cycle_timed(&mut g,&mut ep,auth,None,&mut |_,_,_|Ok(()),true) {
            Ok((s,_,x))=>{
                if x.repair.is_some(){repairs+=1;fees+=f64::from(x.fee);}
                min_atp=min_atp.min(g.atp());
                *actions.entry(if x.repair.is_some(){"Maintain".to_string()}else{s.action.clone()}).or_default()+=1;
            }
            Err(e)=>{error=Some(e);break;}
        }
    }
    let v=serde_json::to_value(&g).unwrap_or(Value::Null);
    let sim=&v["life"]["Child"]["sim"];
    let now=g.now();
    json!({"k":k,"t":g.t(),"surv":g.surv(),"dead":g.dead(),"alive_at_400":!g.dead()&&g.t()==400,"end_atp":g.atp(),"min_atp":min_atp,
        "income":sim["income"],"spent":sim["spent"],"repairs":repairs,"repair_fees":fees,"harvests":now.harvests,"toxic_harvests":now.toxic_harvests,
        "inspects":now.inspects,"cultivations":now.cultivations,"moves":now.moves,"actions":actions,"error":error})
}

/// NLINEAGE1: NSWAP1 Self2 self-evaluation (native_swap_imagine_v1/PROTOCOL_RU.md) for the lineage owners: 8 variants
/// (need gate, TwoLeg, BeliefCult) × 6 worlds imagined from the own full belief with the own Markov swaps; U = ticks +
/// ATP/1000; switch to the first best variant if it beats the current one by more than 1 tick. Imagined lives run on
/// copies (graph, Endpoint) with no repair phase: nothing is written, no native RNG is drawn. lg3 uses NINHERIT1's
/// generation-3 seeds.
fn nl_evaluate_counted(g:&mut graph::GraphLife,ep:&port::Endpoint,identity:[u8;32],epoch:u64,op:u64,k:usize,t:usize,gen3:bool,ticks:&mut u64)->Option<Value>{
    let end=g.temporal_horizon().expect("validated Self2 clock");
    let current=g.lineage_flags();
    let mut means:Vec<([bool;3],f64)>=Vec::new();
    for i in 0..8usize {
        let cfg=[i&1!=0,i&2!=0,i&4!=0];
        let mut sum=0.0;
        for j in 0..6usize {
            let(is,ss)=if gen3 {(format!("NINHERIT1|imagine|{TERRITORY}|{k}|g3|{t}|{j}"),format!("NINHERIT1|swaps|{TERRITORY}|{k}|g3|{t}|{j}"))}
                else {(format!("NSWAP1|imagine|{TERRITORY}|{k}|{t}|{j}"),format!("NSWAP1|swaps|{TERRITORY}|{k}|{t}|{j}"))};
            let(mut img,h)=g.imagine_full(&is,cfg);
            let draws=graph::nl1_draws(&ss,end);
            let mut di=0usize;
            let mut ep2:port::Endpoint=serde_json::from_value(serde_json::to_value(ep).ok()?).ok()?;
            let mut o=op;
            while !img.dead()&&img.t()<end {
                if h>0.0 {let d=draws[di];di+=1;if d<h {img.swap_imagined_poison();}}
                o+=1;
                *ticks+=1;
                let auth=intent_executor::Authority{identity,epoch,operation:o};
                if let Err(e)=intent_executor::cycle_model_until(&mut img,&mut ep2,auth,end) {
                    assert!(g.clock_profile().is_none(),"continued Self2 transition failed: {e}");break;
                }
            }
            sum+=img.surv() as f64+img.atp().max(0.0)/1000.0;
        }
        means.push((cfg,sum/6.0));
    }
    let cur=means.iter().find(|m|m.0==current)?.1;
    let best=means.iter().cloned().fold(None::<([bool;3],f64)>,|b,m|match b {Some(x) if x.1>=m.1=>Some(x),_=>Some(m)})?;
    if best.1>cur+1.0&&best.0!=current {
        g.set_lineage_flags(best.0);
        Some(json!({"t":t,"from":current,"to":best.0,"u_current":cur,"u_best":best.1}))
    } else {None}
}

/// NLINEAGE1: one in-core lineage life of world k (heritage `her`, base policy, Self2 self-evaluation; `gen3` picks the
/// generation-3 seeds), with the summary and the policy log of the dry experiments (NBHERIT1's `lineage_life`).
fn lineage_life_core(k:usize,her:Option<&graph::Heritage>,gen3:bool)->(Value,Value,graph::GraphLife){
    let mut g=graph::GraphLife::birth(TERRITORY,k,if gen3 {3} else {2},her);
    let init=[true,false,false];
    g.set_lineage_flags(init);
    let mut ticks=0u64;
    let mut ep=port::Endpoint::new([0;32]);
    let(mut op,mut repairs,mut fees,mut min_atp,mut error)=(0u64,0u32,0.0f64,g.atp(),None::<String>);
    let mut actions=std::collections::BTreeMap::<String,u32>::new();
    let mut switches=Vec::new();
    while !g.dead()&&g.t()<400 {
        let t=g.t()+1;
        if (t-1)%25==0 {if let Some(s)=nl_evaluate_counted(&mut g,&ep,[0;32],0,op,k,t,gen3,&mut ticks){switches.push(s);}}
        op+=1;
        let auth=intent_executor::Authority{identity:[0;32],epoch:0,operation:op};
        match intent_executor::cycle_timed(&mut g,&mut ep,auth,None,&mut |_,_,_|Ok(()),true) {
            Ok((s,_,x))=>{
                if x.repair.is_some(){repairs+=1;fees+=f64::from(x.fee);}
                min_atp=min_atp.min(g.atp());
                *actions.entry(if x.repair.is_some(){"Maintain".to_string()}else{s.action.clone()}).or_default()+=1;
            }
            Err(e)=>{error=Some(e);break;}
        }
    }
    let v=serde_json::to_value(&g).unwrap_or(Value::Null);
    let sim=&v["life"]["Child"]["sim"];
    let now=g.now();
    let summary=json!({"k":k,"t":g.t(),"surv":g.surv(),"dead":g.dead(),"alive_at_400":!g.dead()&&g.t()==400,"end_atp":g.atp(),"min_atp":min_atp,
        "income":sim["income"],"spent":sim["spent"],"repairs":repairs,"repair_fees":fees,"harvests":now.harvests,"toxic_harvests":now.toxic_harvests,
        "inspects":now.inspects,"cultivations":now.cultivations,"moves":now.moves,"actions":actions,"error":error});
    let log=json!({"init_flags":init,"final_flags":g.lineage_flags(),"switches":switches,"imagined_ticks":ticks});
    (summary,log,g)
}

/// `dry-qualify-lineage NBHERIT1_LIVES.jsonl NEW_OUTPUT.jsonl`: for every saved world, the in-core generation 2 (stand
/// heritage) and generation 3 (generation 2's `heritage_with_belief`) against NBHERIT1's `gen2`, `gen2_log`,
/// `fresh_belief`, `fresh_belief_log`. Read-only on the input; the output must not exist. Six worker threads by world.
fn dry_qualify_lineage(args:&[String])->Result<Value,String>{
    let usage="usage: dry-qualify-lineage NBHERIT1_LIVES.jsonl NEW_OUTPUT.jsonl";
    require(args.len()==3,usage)?;
    let text=fs::read_to_string(&args[1]).map_err(|e|e.to_string())?;
    let mut saved=Vec::new();
    for line in text.lines() {
        let v:Value=serde_json::from_str(line).map_err(|e|e.to_string())?;
        let k=v["k"].as_u64().ok_or("saved line without k")? as usize;
        require(v["gen2"].is_object()&&v["fresh_belief"].is_object(),"saved lives missing")?;
        saved.push((k,v));
    }
    let mut out=OpenOptions::new().write(true).create_new(true).open(&args[2]).map_err(|e|e.to_string())?;
    let ks:Vec<usize>=saved.iter().map(|x|x.0).collect();
    let mut lives:Vec<(usize,Value)>=std::thread::scope(|s|{
        let hs:Vec<_>=(0..6).map(|i|{let ks=&ks;s.spawn(move||ks.iter().skip(i).step_by(6).map(|&k|{
            let(s2,l2,g2)=lineage_life_core(k,graph::stand_heritage(TERRITORY,k,2).as_ref(),false);
            let(s3,l3,_)=lineage_life_core(k,Some(&g2.heritage_with_belief()),true);
            (k,json!({"gen2":s2,"gen2_log":l2,"fresh_belief":s3,"fresh_belief_log":l3}))
        }).collect::<Vec<_>>())}).collect();
        hs.into_iter().flat_map(|h|h.join().unwrap_or_default()).collect()
    });
    lives.sort_by_key(|x|x.0);
    let mut mismatches=0usize;let mut errors=0usize;let mut first=Value::Null;
    for (k,v) in &saved {
        let mine=&lives.iter().find(|x|x.0==*k).ok_or("missing life")?.1;
        if !mine["gen2"]["error"].is_null()||!mine["fresh_belief"]["error"].is_null(){errors+=1;}
        let same=["gen2","gen2_log","fresh_belief","fresh_belief_log"].iter().all(|f|mine[*f]==v[*f]);
        if !same{mismatches+=1;if first.is_null(){first=json!({"k":k,"core":mine});}}
        writeln!(out,"{}",json!({"k":k,"same":same,"core":mine})).map_err(|e|e.to_string())?;
    }
    out.sync_all().map_err(|e|e.to_string())?;
    Ok(json!({"status":if mismatches==0&&errors==0&&lives.len()==saved.len(){"DRY_QUALIFY_EXACT"}else{"DRY_QUALIFY_MISMATCH"},
        "mode":"lineage","worlds":saved.len(),"mismatches":mismatches,"errors":errors,"first_mismatch":first,
        "native_steps":0,"new_births":0,"owners_touched":0}))
}

/// NLINEAGE1 blocking check (read-only): the heritage with belief of the finished native lg2 equals that of the in-core
/// dry generation 2 of the same territory. Writes nothing.
fn lineage_heritage_check()->Result<Value,String>{
    let p=Ctx::new("lg2")?;
    let(image,s)=finished_parent(&p)?;
    let native=s.glife.heritage_with_belief().to_json();
    let(_,_,g2)=lineage_life_core(LINEAGE_INDEX,graph::stand_heritage(TERRITORY,LINEAGE_INDEX,2).as_ref(),false);
    let dry=g2.heritage_with_belief().to_json();
    let same=native==dry;
    Ok(json!({"status":if same {"LINEAGE_HERITAGE_EQUAL"} else {"LINEAGE_HERITAGE_DIFFERS"},"territory_index":LINEAGE_INDEX,
        "lg2_cycle":image.cycle,"lg2_dead":s.dead,"lg2_belief_marginal":s.glife.belief_marginal(),
        "native_sha256":hex(&digest(native.to_string().as_bytes())),"dry_sha256":hex(&digest(dry.to_string().as_bytes())),
        "native_steps":0,"owners_written":0}))
}

include!("life_runtime.inc.rs");
include!("continuation_contract.inc.rs");
#[cfg(feature="astra-continuity-proof")]
include!("continuation_probe.inc.rs");

#[cfg(test)]
include!("node9_resident_test.inc.rs");

#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
#[path = "body_trajectory.rs"]
mod body_trajectory;

#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
#[path = "memory_map.rs"]
mod memory_map;

#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
#[path = "hungry.rs"]
mod hungry;

#[cfg(test)]
#[path = "resident_contract_tests.rs"]
mod resident_contract_tests;
