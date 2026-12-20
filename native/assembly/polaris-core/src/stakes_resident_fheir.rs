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
//! organism and the stakes world/controller as inert parts; the graph world and mind are not stored but replayed from
//! the events at every load, and every replayed cycle must give the recorded action, ATP and trace.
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
#[path="restart_wire.rs"] mod wire;
#[path="stakes_chunk_store.rs"] mod chunks;
#[path="nrgraph8_graph.rs"] mod graph;
const ROOT_BASE:&str="/nonexistent/polaris-fixtures/20261031/nrgraph8_001";
const SCHEMA:&str="nrgraph8-culture-life-v1";
const GENESIS:&[u8]=b"NRGRAPH8 birth: ATP40 graph G3 open-world lineage with culture (RGRAPH31 filter heir)";
/// The territory rule of the protocol (out/index/INDEX.json).
const TERRITORY:&str="NRGRAPH8|lineage";
const TERRITORY_INDEX:usize=33;
/// (kind, generation, parent kind): the lineage g1 -> g2 and the pilot child of g1.
const KINDS:[(&str,usize,Option<&str>);3]=[("g1",1,None),("g2",2,Some("g1")),("pchild",2,Some("g1"))];
const START_ATP:f32=40.0;
const CUE_Q:f64=0.8;
const CRASH_POINTS:[&str;6]=["after_begin","after_body","after_event","after_prepare","enter_after_begin","enter_after_prepare"];
fn require(b:bool,s:&str)->Result<(),String>{if b{Ok(())}else{Err(s.into())}}
fn digest(b:&[u8])->[u8;32]{Sha256::digest(b).into()}
fn hex(b:&[u8])->String{b.iter().map(|v|format!("{v:02x}")).collect()}
fn unhex(s:&str)->Result<[u8;32],String>{
    require(s.len()==64,"hex length")?;let mut out=[0u8;32];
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
    if let Some((c,p))=crash { if *c==cycle&&p==point {
        eprintln!("NRGRAPH8_INJECTED_CRASH cycle={cycle} point={point}");std::process::abort();
    }}
}

/// One of the two fixed roots with its territory label and index.
struct Ctx{kind:&'static str,root:PathBuf}
impl Ctx {
    fn new(kind:&str)->Result<Self,String>{
        let k=KINDS.iter().find(|x|x.0==kind).ok_or("kind must be g1, g2 or pchild")?;
        Ok(Self{kind:k.0,root:PathBuf::from(format!("{ROOT_BASE}/{}_work",k.0))})
    }
    fn label(&self)->&'static str{TERRITORY}
    fn index(&self)->usize{TERRITORY_INDEX}
    fn generation(&self)->usize{KINDS.iter().find(|x|x.0==self.kind).map_or(1,|x|x.1)}
    fn parent(&self)->Option<Ctx>{KINDS.iter().find(|x|x.0==self.kind).and_then(|x|x.2).map(|p|Ctx::new(p).expect("parent kind"))}
    fn seed(&self,stream:&str)->u64{
        let d=digest(format!("NRGRAPH8|{}-{}|0",self.kind,stream).as_bytes());
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
    fn identity(&self)->[u8;32]{digest(format!("{SCHEMA}|{}|one-funded-birth",self.root.display()).as_bytes())}
    fn store(&self)->PathBuf{self.root.join("store")}
    fn event_path(&self,cycle:usize)->PathBuf{self.root.join(format!("events/{cycle:08}.json"))}
}

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    schema:String,identity:[u8;32],generation:u64,cycle:usize,
    body_sha256:[u8;32],body_bytes:usize,history_sha256:[u8;32],
    endpoint:port::Endpoint,base_cost:f32,graph_net:f32,
}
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
        Ok(e)
    }
    fn verify_history(&self,ctx:&Ctx)->Result<(),String>{
        let mut previous=digest(&genesis(ctx)?);
        let(mut base,mut net)=(0.0f32,0.0f32);
        for cycle in 1..=self.cycle {
            let b=read(&ctx.event_path(cycle),1024*1024)?;
            let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
            require(v["cycle"]==cycle&&v["previous_sha256"]==hex(&previous),"history chain")?;
            base+=v["base_cost"].as_f64().ok_or("base cost")? as f32;
            net+=v["graph_net"].as_f64().ok_or("graph net")? as f32;
            previous=digest(&b);
        }
        require(previous==self.history_sha256&&base==self.base_cost&&net==self.graph_net,"history totals")
    }
}
/// The one rule for the image after a cycle: everything comes from the previous image and the event.
fn next_image(ctx:&Ctx,prev:&Image,event:&[u8])->Result<Image,String>{
    let v:Value=serde_json::from_slice(event).map_err(|e|e.to_string())?;
    require(v["cycle"]==prev.cycle+1&&v["previous_sha256"]==hex(&prev.history_sha256)&&v["epoch"]==prev.generation,
        "event binds the previous image")?;
    let endpoint:port::Endpoint=serde_json::from_value(v["endpoint_after"].clone()).map_err(|e|e.to_string())?;
    let image=Image{schema:SCHEMA.into(),identity:ctx.identity(),generation:prev.generation,cycle:prev.cycle+1,
        body_sha256:unhex(v["body_sha256"].as_str().ok_or("event body")?)?,
        body_bytes:v["body_bytes"].as_u64().ok_or("event body bytes")? as usize,history_sha256:digest(event),endpoint,
        base_cost:prev.base_cost+v["base_cost"].as_f64().ok_or("base cost")? as f32,
        graph_net:prev.graph_net+v["graph_net"].as_f64().ok_or("graph net")? as f32};
    image.endpoint.validate(ctx.identity(),image.generation).map_err(|e|format!("endpoint boundary: {e:?}"))?;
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
    if v.invocation.native_operation==0 {
        require(entered_image(ctx,&before)?.encode()?==v.candidate_payload,"candidate equals the entered image")?;
        require(digest(v.candidate_payload)==v.completion.result_sha256&&v.invocation.origin_epoch==candidate.generation,
            "entry result and epoch")?;
        return Ok(());
    }
    let event=read(&ctx.event_path(before.cycle+1),1024*1024)?;
    require(digest(&event)==v.completion.result_sha256,"completion result names the event")?;
    let expected=next_image(ctx,&before,&event)?;
    require(expected.encode()?==v.candidate_payload,"candidate image equals the image from the event")?;
    require(v.invocation.native_operation==candidate.cycle as u64&&v.invocation.origin_epoch==candidate.generation,
        "invocation binds the cycle and epoch")?;
    chunks::load(&ctx.root,candidate.body_sha256,candidate.body_bytes)?;
    Ok(())
}
fn reconcile(ctx:&Ctx,transaction:u64)->Result<Reconciliation,String>{
    reconcile_completion(&ctx.store(),ctx.identity(),transaction,|v|validate_candidate(ctx,&v)
        .map_err(|_|LeaseError::Corrupt("resident candidate validation")))
        .map_err(|e|format!("reconcile: {e}"))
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
/// The genesis of this history: the fixed text and the provenance record written at birth (NRGRAPH8).
fn genesis(ctx:&Ctx)->Result<Vec<u8>,String>{
    let mut g=GENESIS.to_vec();g.push(b'|');g.extend(read(&ctx.root.join("PROVENANCE.json"),64*1024)?);Ok(g)
}
/// The parent's history, verified and replayed in full (its own parent first); it must be finished.
fn finished_parent(p:&Ctx)->Result<(Image,State),String>{
    let mut lease=Lease::open_existing(&p.store(),p.identity()).map_err(|e|format!("parent open: {e}"))?;
    let image=Image::decode(p,&lease.payload().map_err(|e|e.to_string())?)?;
    drop(lease);
    let s=State::decode(p,&image)?;
    require(s.dead||s.cycle==400,"parent history finished")?;
    Ok((image,s))
}
/// The graph life at birth: generation 1 naive; a child with the heritage derived from its parent's recorded life,
/// after checking the parent against the provenance bound into this history.
fn birth_glife(ctx:&Ctx)->Result<graph::GraphLife,String>{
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
/// Gate 4 (NRGRAPH8): a forged parent record must fail both the parent check and the history chain.
fn tamper_check(ctx:&Ctx)->Result<Value,String>{
    let p=ctx.parent().ok_or("tamper-check needs a child")?;
    let raw=read(&ctx.root.join("PROVENANCE.json"),64*1024)?;
    let mut prov:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
    let h=prov["parent"]["history_sha256"].as_str().ok_or("parent sha")?.to_string();
    prov["parent"]["history_sha256"]=json!(format!("{}{}",if h.starts_with('0'){"1"}else{"0"},&h[1..]));
    let(image,_)=finished_parent(&p)?;
    let parent_rejects=prov["parent"]["history_sha256"]!=hex(&image.history_sha256);
    let mut forged=GENESIS.to_vec();forged.push(b'|');forged.extend(serde_json::to_vec(&prov).map_err(|e|e.to_string())?);
    let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("open: {e}"))?;
    let own=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;drop(lease);
    require(own.cycle>0,"tamper-check needs at least one cycle")?;
    let first:Value=serde_json::from_slice(&read(&ctx.event_path(1),1024*1024)?).map_err(|e|e.to_string())?;
    let chain_rejects=first["previous_sha256"]!=hex(&digest(&forged))&&first["previous_sha256"]==hex(&digest(&genesis(ctx)?));
    let genuine_ok=birth_glife(ctx).is_ok();
    require(parent_rejects&&chain_rejects&&genuine_ok,"tamper not detected")?;
    Ok(json!({"status":"TAMPER_DETECTED","parent_check_rejects_forged":parent_rejects,"history_chain_rejects_forged":chain_rejects,
        "genuine_record_accepted":genuine_ok}))
}
struct State{owner:Organism,world:World,controller:Controller,cycle:usize,dead:bool,glife:graph::GraphLife}
impl State {
    /// The organism from the body, the graph life replayed from the events: each replayed cycle must give the
    /// recorded action, graph ATP and trace (the twin at every load).
    fn from_body(ctx:&Ctx,image:&Image)->Result<Self,String>{
        let b=chunks::load(&ctx.root,image.body_sha256,image.body_bytes)?;
        let(owner,world,controller,cycle,dead)=checkpoint_body::restore_parts(&b)?;
        require(cycle==image.cycle&&owner.metabolism.atp==START_ATP-image.base_cost+image.graph_net,"owner/history energy balance")?;
        let mut glife=birth_glife(ctx)?;
        for c in 1..=cycle {
            let v:Value=serde_json::from_slice(&read(&ctx.event_path(c),1024*1024)?).map_err(|e|e.to_string())?;
            let st=glife.cycle();
            require(v["action"]==st.action.as_str()&&v["graph"]["t_atp"]==json!(st.atp)&&v["graph"]["trace"]==format!("{:016x}",st.trace),
                "graph replay twin")?;
        }
        require(glife.t()==cycle||glife.dead(),"graph replay length")?;
        if !dead {require(owner.metabolism.atp as f64==glife.atp(),"organism equals graph ATP")?;}
        Ok(Self{owner,world,controller,cycle,dead,glife})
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
        let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("open: {e}"))?;
        let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
        let state=State::decode(ctx,&image)?;
        Ok(Self{lease:Some(lease),image,state:Some(state),poisoned:false})
    }
    fn lease(&mut self)->Result<&mut Lease,String>{self.lease.as_mut().ok_or("lease consumed".into())}
    /// Epoch entry inside its own invocation: prepare the entered image, reconcile, reopen.
    fn enter(&mut self,ctx:&Ctx,expected:usize,crash:&Crash)->Result<Value,String>{
        require(self.image.cycle==expected,"stale expected cycle")?;
        require(!self.state.as_ref().ok_or("state")?.dead,"dead history cannot be restarted")?;
        let before=self.summary(ctx)?;let old=self.image.endpoint.token().is_ok();
        let next=entered_image(ctx,&self.image)?;
        let payload=next.encode()?;
        let request=format!("NRGRAPH8 enter epoch {}",next.generation);
        let generation=next.generation;
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,generation,request.as_bytes()).map_err(|e|format!("begin entry: {e}"))?;
        crash_at(crash,expected,"enter_after_begin");
        let result=digest(&payload);
        self.commit_image(ctx,&intent,next,payload,result,crash,expected,"enter_after_prepare")?;
        let entry=json!({"before":before,"after":self.summary(ctx)?,"native_calls":0,"new_births":0,
            "old_process_token_revoked":old,"body_unchanged":true});
        json_new(&ctx.root.join(format!("entry_{:08}.json",self.image.generation)),&entry)?;Ok(entry)
    }
    fn summary(&self,ctx:&Ctx)->Result<Value,String>{
        let s=self.state.as_ref().ok_or("state consumed; fail closed")?;
        Ok(json!({"identity":hex(&ctx.identity()),"kind":ctx.kind,"cycle":s.cycle,"generation":self.image.generation,
            "revision":self.lease.as_ref().map(|l|l.head().revision),"dead":s.dead,"atp":s.owner.metabolism.atp,
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),"body_sha256":hex(&self.image.body_sha256),
            "body_bytes":self.image.body_bytes,"history_sha256":hex(&self.image.history_sha256),
            "base_cost":self.image.base_cost,"graph_net":self.image.graph_net,"territory":{"label":ctx.label(),"index":ctx.index()},
            "graph":graph_view(&s.glife.now()),
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "endpoint":self.image.endpoint,"new_births":0}))
    }
    /// One cycle of the life inside a fresh invocation.
    fn step(&mut self,ctx:&Ctx,crash:&Crash)->Result<Value,String>{
        require(!self.poisoned,"poisoned resident")?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead&&s.owner.stakes_cycle_guard.is_owned_ready(),"dead/not ready")?;
        checkpoint_body::admission(&s.owner)?;
        let cycle=s.cycle+1;
        self.poisoned=true;
        let(generation,request)=(self.image.generation,format!("NRGRAPH8 cycle {cycle}"));
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,cycle as u64,generation,request.as_bytes())
            .map_err(|e|format!("begin invocation: {e}"))?;
        crash_at(crash,cycle,"after_begin");
        let(event,bytes)=self.advance(ctx,crash,tx)?;
        self.commit(ctx,&intent,&bytes,crash)?;
        self.poisoned=false;Ok(event)
    }
    /// The step itself: the native cycle (base cost), the graph cycle, the organism moved to the graph's ATP,
    /// the body to the store, then the event (the resident's commit point). Leaves the lease dirty.
    fn advance(&mut self,ctx:&Ctx,crash:&Crash,tx:u64)->Result<(Value,Vec<u8>),String>{
        let mut s=self.state.take().ok_or("state consumed")?;
        s.cycle+=1;
        inert_draws(&mut s.world,&mut s.controller)?;
        let atp_before=s.owner.metabolism.atp;
        s.owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRGRAPH8".into()});
        let atp_after_native=s.owner.metabolism.atp;
        require(atp_after_native==(atp_before-1.0).max(0.0),"unexpected native ATP event; retain dirty history")?;
        let st=s.glife.cycle();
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
        let body=s.encode()?;let body_hash=digest(&body);
        let(stored,_,_)=chunks::store(&ctx.root,&body)?;
        require(stored==body_hash,"stored body address")?;
        crash_at(crash,s.cycle,"after_body");
        let event=json!({"cycle":s.cycle,"identity":hex(&ctx.identity()),"epoch":self.image.generation,
            "operation":tx,"previous_sha256":hex(&self.image.history_sha256),"action":st.action,
            "atp_before_native":atp_before,"atp_after_native":atp_after_native,"atp_after_effect":s.owner.metabolism.atp,
            "base_cost":base_cost,"graph_net":net,"graph":graph_view(&st),"dead":s.dead,
            "endpoint_after":self.image.endpoint,
            "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
            "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
            "body_sha256":hex(&body_hash),"body_bytes":body.len()});
        let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
        write_atomic(ctx,&ctx.event_path(s.cycle),&bytes)?;
        crash_at(crash,s.cycle,"after_event");
        self.state=Some(s);
        Ok((event,bytes))
    }
    /// Prepare the image the event leads to, release the lease, reconcile, reopen.
    fn commit(&mut self,ctx:&Ctx,intent:&Invocation,event:&[u8],crash:&Crash)->Result<(),String>{
        let next=next_image(ctx,&self.image,event)?;
        let payload=next.encode()?;
        let cycle=next.cycle;
        self.commit_image(ctx,intent,next,payload,digest(event),crash,cycle,"after_prepare")
    }
    fn commit_image(&mut self,ctx:&Ctx,intent:&Invocation,next:Image,payload:Vec<u8>,result:[u8;32],crash:&Crash,
        crash_cycle:usize,point:&str)->Result<(),String>{
        let mut lease=self.lease.take().ok_or("lease consumed")?;
        lease.prepare_completion(intent,&payload,result).map_err(|e|format!("prepare: {e}"))?;
        drop(lease);
        crash_at(crash,crash_cycle,point);
        match reconcile(ctx,intent.transaction)? {
            Reconciliation::Committed(_)=>{},
            Reconciliation::Unknown{..}=>return Err("prepared completion not found".into()),
        }
        let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("reopen: {e}"))?;
        require(lease.payload().map_err(|e|e.to_string())?==payload,"published image differs")?;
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
    // NRGRAPH8: provenance first — the parent's finished history (or none), bound into the genesis of this history.
    let parent=match ctx.parent() {
        None=>Value::Null,
        Some(p)=>{let(image,s)=finished_parent(&p)?;json!({"kind":p.kind,"identity":hex(&p.identity()),
            "history_sha256":hex(&image.history_sha256),"cycle":image.cycle,"dead":s.dead,"trace":format!("{:016x}",s.glife.now().trace)})},
    };
    json_new(&ctx.root.join("PROVENANCE.json"),&json!({"version":"NRGRAPH8","kind":ctx.kind,"generation":ctx.generation(),
        "territory":{"label":TERRITORY,"index":TERRITORY_INDEX},"parent":parent}))?;
    let(world_seed,explore_seed,cue_seed,native_seed)=(ctx.seed("world"),ctx.seed("explore"),ctx.seed("cue"),ctx.seed("native"));
    json_new(&ctx.root.join("BIRTH_START.json"),&json!({"new_owners":1,"funded_atp":START_ATP,
        "territory":{"label":ctx.label(),"index":ctx.index(),"family":"G3_seasons","unannounced":"poison of one kind, invisible to inspection, switching kind between generations with p 0.2","cultivation":true},
        "agent":"g1: B9E (calibrated, experience over a later inspection) with a passive filter; g2 and pchild: the RGRAPH31 filter heir (the parent's final snapshot, posterior and sensor dossier) with the culture: transition h 0.2 both kinds flip, pooled sensor dossier 0 false alarms, 6620 correct safe, 5002 misses, 0 correct poisonous (rgraph_v31/out/RGRAPH31.json ca4165ac)","generation":ctx.generation(),"inert_stakes_world_seed":world_seed,"inert_exploration_seed":explore_seed,
        "inert_cue_seed":cue_seed,"native_seed":native_seed,"seed_replacement":false,"kind":ctx.kind,"version":"NRGRAPH8",
        "purpose":"a native lineage with culture: the child inherits its parent's knowledge and the population's knowledge of whom to trust; the heritage is re-derived from the parent's recorded life at every load",
        "fresh_external_directives":false}))?;
    for n in ["chunks","manifests","events","tmp","recoveries"]{fs::create_dir(ctx.root.join(n)).map_err(|e|e.to_string())?;}
    let mut owner=birth_owner()?;
    let config=StakesWorldConfig{seed:world_seed,p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:3.0};
    let session=StakesLifeSession::attach_sensing(&mut owner,config,CUE_Q,cue_seed,explore_seed,native_seed)
        .map_err(|e|format!("birth attach {e:?}"))?;
    let body=checkpoint_body::encode_session(&session)?;
    let(hash,_,_)=chunks::store(&ctx.root,&body)?;
    let image=Image{schema:SCHEMA.into(),identity:ctx.identity(),generation:0,cycle:0,body_sha256:hash,body_bytes:body.len(),
        history_sha256:digest(&genesis(ctx)?),endpoint:port::Endpoint::new(ctx.identity()),base_cost:0.0,graph_net:0.0};
    let lease=Lease::bootstrap(&ctx.store(),ctx.identity(),&image.encode()?).map_err(|e|e.to_string())?;
    let result=json!({"status":"RESIDENT_BORN","new_births":1,"cycle":0,"atp":START_ATP,"revision":lease.head().revision,
        "body_sha256":hex(&hash),"body_bytes":body.len()});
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
        owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRGRAPH8".into()});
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
    let status=if !full {"NRGRAPH8_PREVIEW_PARTIAL"} else if same {"NRGRAPH8_PREVIEW_PASS"} else {"NRGRAPH8_PREVIEW_MISMATCH"};
    Ok(json!({"status":status,"graph_surv":glife.surv(),
        "territory":{"label":ctx.label(),"index":ctx.index()},"cycles":executed,"graph":graph_view(&g),
        "stand":{"surv":surv,"trace":format!("{trace:016x}"),"harvests":harvests,"cultivations":cults},
        "native_calls":executed,"codec_round_trips":codec_checks,"new_births":0,"commits":0}))
}
fn named_bodies(ctx:&Ctx,through:usize)->Result<Vec<String>,String>{
    let birth:Value=serde_json::from_slice(&read(&ctx.root.join("BIRTH_DONE.json"),1024*1024)?).map_err(|e|e.to_string())?;
    let mut out=vec![birth["body_sha256"].as_str().ok_or("birth body")?.to_string()];
    for c in 1..=through {
        let v:Value=serde_json::from_slice(&read(&ctx.event_path(c),1024*1024)?).map_err(|e|e.to_string())?;
        out.push(v["body_sha256"].as_str().ok_or("event body")?.to_string());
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
    let tx=match Lease::open_existing(&ctx.store(),ctx.identity()) {
        Ok(_)=>return Ok(json!({"status":"CLEAN_NOTHING_TO_RECOVER"})),
        Err(LeaseError::Dirty{operation,..})=>operation,
        Err(e)=>return Err(format!("open: {e}")),
    };
    let tmp_before=listing(&ctx.root.join("tmp"))?;
    if let Reconciliation::Committed(c)=reconcile(ctx,tx)? {
        let resident=Resident::load(ctx)?;
        let after=resident.summary(ctx)?;
        let(kind,family,cycle)=if c.native_operation==0 {("enter_reconciled","enter",resident.image.cycle as u64)}
            else {("reconciled","step",c.native_operation)};
        let record=json!({"kind":kind,"family":family,"transaction":tx,"cycle":cycle,"after":after,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let(mut lease,intent)=resume_unprepared(&ctx.store(),ctx.identity(),tx).map_err(|e|format!("resume: {e}"))?;
    let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
    let state=State::decode(ctx,&image)?;
    if intent.native_operation==0 {
        // An interrupted epoch entry: nothing but the image changes; enter again in this transaction.
        let at=image.cycle;
        let mut resident=Resident{lease:Some(lease),image,state:Some(state),poisoned:false};
        let next=entered_image(ctx,&resident.image)?;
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
        let named=named_bodies(ctx,resident.image.cycle)?;
        let mut listed:Vec<String>=Vec::new();
        for n in listing(&ctx.root.join("recoveries"))? {
            let r:Value=serde_json::from_slice(&read(&ctx.root.join("recoveries").join(n),1024*1024)?).map_err(|e|e.to_string())?;
            for o in r["orphan_manifests"].as_array().ok_or("recovery orphans")? {listed.push(o.as_str().ok_or("orphan")?.to_string());}
        }
        let orphans:Vec<String>=listing(&ctx.root.join("manifests"))?.into_iter()
            .map(|n|n.trim_end_matches(".json").to_string()).filter(|b|!named.contains(b)&&!listed.contains(b)).collect();
        let(_,bytes)=resident.advance(ctx,crash,tx)?;
        resident.commit(ctx,&intent,&bytes,crash)?;
        ("redo",orphans)
    };
    let record=json!({"kind":kind,"family":"step","transaction":tx,"cycle":cycle,"after":resident.summary(ctx)?,
        "tmp_leftovers":tmp_before,"orphan_manifests":orphans,"new_births":0});
    json_new(&ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;Ok(record)
}
/// Only canonical CLI operations are public; no owner/token/data import API.
/// args: <g1|g2|pchild> init | status | preview <count> | recover | recover-crash <cycle> <point> | run <expected> <count>
///       | run-crash <expected> <count> <cycle> <point>
pub fn resident_fheir_cli(args:&[String])->Result<Value,String>{
    let usage="usage: nrgraph8 <g1|g2|pchild> init | status | preview count | recover | recover-crash cycle point | run expected count | run-crash expected count cycle point";
    let ctx=Ctx::new(args.first().ok_or(usage)?)?;
    let num=|i:usize|->Result<usize,String>{args.get(i).ok_or(usage.to_string())?.parse().map_err(|e|format!("{e}"))};
    if args.get(1).map(String::as_str)==Some("preview") {
        let count=num(2)?;
        require((1..=400).contains(&count),"preview count outside 1..400")?;
        return preview(&ctx,count);
    }
    require(fs::canonicalize(&ctx.root).map_err(|e|e.to_string())?==ctx.root,"canonical root")?;
    match args.get(1).map(String::as_str).unwrap_or("") {
        "init"=>init(&ctx),
        "status"=>Resident::load(&ctx)?.summary(&ctx),
        "tamper-check"=>tamper_check(&ctx),
        "recover"=>recover(&ctx,&None),
        "recover-crash"=>{
            let point=args.get(3).ok_or(usage)?.clone();
            require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
            recover(&ctx,&Some((num(2)?,point)))
        },
        mode@("run"|"run-crash")=>{
            let(expected,count)=(num(2)?,num(3)?);
            require((1..=128).contains(&count),"run count outside1..128")?;
            let crash:Crash=if mode=="run-crash" {
                let point=args.get(5).ok_or(usage)?.clone();
                require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
                Some((num(4)?,point))
            } else {None};
            let mut resident=Resident::load(&ctx)?;let entry=resident.enter(&ctx,expected,&crash)?;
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
