//! NRGRAPH7 (nrgraph_v7/PROTOCOL_RU.md): a native pair of agnostic residents (internal family G1, unknown poison
//! beliefs, no "exactly one" coupling) in G2 with shared memory: the shared memory splits the cost of not knowing the
//! family (RGRAPH33R). A copy of NRGRAPH4 (nrgraph_v4/core/stakes_resident_pair.rs) with its own roots, schema,
//! genesis, territory and minds; its header:
//! NRGRAPH4 (nrgraph_v4/PROTOCOL_RU.md): two native residents with shared memory. Each member is an organism with its
//! own body, root, lease and history; one process holds both leases. The pair lives the stand's `life2` (Com) by
//! half-cycles: a half-cycle of member j is one full invocation on j's lease (the NRGRAPH2 protocol), and its event
//! binds the partner's history head at that moment (`partner_cycle`, `partner_head`). The partner's knowledge is
//! never stored: at every load both histories are verified and the pair's graph life is replayed from both in the
//! order of half-cycles, with the twin at every half-cycle and the partner binding checked before it.
//! Derived from NRGRAPH3 (nrgraph_v3/core/stakes_resident_graph3.rs): the same authority protocol, crash points,
//! recovery (reconcile / roll-forward / redo), epochs, body and energy rule (ATP = 40 - sum(base) + sum(graph net)).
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
#[path="nrgraph7_graph.rs"] mod graph;
const ROOT_BASE:&str="/nonexistent/polaris-fixtures/20261031/nrgraph7_001";
const SCHEMA:&str="nrgraph7-agnostic-pair-life-v1";
const GENESIS:&[u8]=b"NRGRAPH7 birth: ATP40 graph G2 agnostic pair";
/// The territory rule of the protocol (out/index/INDEX.json).
const TERRITORY:&str="NRGRAPH7|pair";
const TERRITORY_INDEX:usize=44;
/// (kind, agent index in the pair, partner kind): the pair a + b and the pilot pair pa + pb.
const KINDS:[(&str,usize,&str);4]=[("a",0,"b"),("b",1,"a"),("pa",0,"pb"),("pb",1,"pa")];
/// (pair name, member 0, member 1).
const PAIRS:[(&str,&str,&str);2]=[("ab","a","b"),("p","pa","pb")];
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
/// (member kind, cycle, point).
type Crash=Option<(String,usize,String)>;
/// Test-only hard stop at a declared point: no destructors, no flush, like a killed process.
fn crash_at(crash:&Crash,kind:&str,cycle:usize,point:&str){
    if let Some((k,c,p))=crash { if k==kind&&*c==cycle&&p==point {
        eprintln!("NRGRAPH7_INJECTED_CRASH kind={kind} cycle={cycle} point={point}");std::process::abort();
    }}
}

/// One member's fixed root.
struct Ctx{kind:&'static str,agent:usize,partner:&'static str,root:PathBuf}
impl Ctx {
    fn new(kind:&str)->Result<Self,String>{
        let k=KINDS.iter().find(|x|x.0==kind).ok_or("kind must be a, b, pa or pb")?;
        Ok(Self{kind:k.0,agent:k.1,partner:k.2,root:PathBuf::from(format!("{ROOT_BASE}/{}_work",k.0))})
    }
    fn seed(&self,stream:&str)->u64{
        let d=digest(format!("NRGRAPH7|{}-{}|0",self.kind,stream).as_bytes());
        u64::from_le_bytes(d[..8].try_into().expect("8 bytes"))
    }
    fn identity(&self)->[u8;32]{digest(format!("{SCHEMA}|{}|one-funded-birth",self.root.display()).as_bytes())}
    fn store(&self)->PathBuf{self.root.join("store")}
    fn event_path(&self,cycle:usize)->PathBuf{self.root.join(format!("events/{cycle:08}.json"))}
}
fn pair_ctx(name:&str)->Result<[Ctx;2],String>{
    let p=PAIRS.iter().find(|x|x.0==name).ok_or("pair must be ab or p")?;
    let c=[Ctx::new(p.1)?,Ctx::new(p.2)?];
    require(c[0].agent==0&&c[1].agent==1&&c[0].partner==c[1].kind&&c[1].partner==c[0].kind,"pair members")?;
    Ok(c)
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

fn graph_view(s:&graph::PairStep)->Value{
    json!({"t_atp":s.atp,"dead":s.dead,"trace":format!("{:016x}",s.trace),"node":s.node,"harvests":s.harvests,
        "toxic_harvests":s.toxic_harvests,"inspects":s.inspects,"cultivations":s.cultivations,"moves":s.moves})
}

/// The body codec's per-cycle contract (world draws 2c+1, one cue draw per cycle): the inert stakes world and sense
/// organ are pulled exactly as in NRSENSE4B and the values discarded (NRGRAPH1 AMENDMENT_001 A1-1).
fn inert_draws(world:&mut World,controller:&mut Controller)->Result<(),String>{
    let rich=world.rich;let _=world.uniform();let _=world.uniform();
    match controller {Controller::Sensing(s)=>{let _=s.sense(rich);Ok(())},_=>Err("sensing controller missing".into())}
}
/// The genesis of a member's history: the fixed text and the pair record written at birth.
fn genesis(ctx:&Ctx)->Result<Vec<u8>,String>{
    let mut g=GENESIS.to_vec();g.push(b'|');g.extend(read(&ctx.root.join("PAIR.json"),64*1024)?);Ok(g)
}
/// A recorded event of member j; `over` replaces one (member, cycle) in memory (the tamper check).
fn event_bytes(ctx:&Ctx,cycle:usize,over:&Option<(usize,usize,Vec<u8>)>)->Result<Vec<u8>,String>{
    match over {
        Some((j,c,b)) if *j==ctx.agent&&*c==cycle=>Ok(b.clone()),
        _=>read(&ctx.event_path(cycle),1024*1024),
    }
}
/// Both histories replayed into the pair's graph life in the order of half-cycles. Before each half-cycle of member
/// j its event must name the partner's history replayed so far (cycle and head); the half-cycle must give the recorded
/// action, graph ATP and trace. Stops where the recorded histories end; both must be used up exactly.
fn replay(ctx:[&Ctx;2],images:[&Image;2],over:&Option<(usize,usize,Vec<u8>)>)->Result<graph::Pair,String>{
    let mut life=graph::Pair::birth(TERRITORY,TERRITORY_INDEX);
    let mut used=[0usize;2];
    let mut head=[digest(&genesis(ctx[0])?),digest(&genesis(ctx[1])?)];
    while let Some((j,t))=life.next() {
        if used[j]==images[j].cycle {break;}
        let o=1-j;
        let b=event_bytes(ctx[j],used[j]+1,over)?;
        let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
        require(v["cycle"]==t&&t==used[j]+1&&v["agent"]==j,"half-cycle order")?;
        require(v["partner_cycle"]==used[o]&&v["partner_head"]==hex(&head[o]),"partner binding")?;
        let st=life.half();
        require(st.agent==j&&st.t==t&&v["action"]==st.action.as_str()&&v["graph"]["t_atp"]==json!(st.atp)
            &&v["graph"]["trace"]==format!("{:016x}",st.trace),"pair replay twin")?;
        head[j]=digest(&b);used[j]+=1;
    }
    require(used[0]==images[0].cycle&&used[1]==images[1].cycle,"pair histories used up")?;
    require(head[0]==images[0].history_sha256&&head[1]==images[1].history_sha256,"pair heads")?;
    Ok(life)
}

/// A member's organism and its inert stakes parts, restored from the body the image names.
struct Body{owner:Organism,world:World,controller:Controller,cycle:usize,dead:bool}
impl Body {
    fn from_image(ctx:&Ctx,image:&Image)->Result<Self,String>{
        let b=chunks::load(&ctx.root,image.body_sha256,image.body_bytes)?;
        let(owner,world,controller,cycle,dead)=checkpoint_body::restore_parts(&b)?;
        require(cycle==image.cycle&&owner.metabolism.atp==START_ATP-image.base_cost+image.graph_net,"owner/history energy balance")?;
        Ok(Self{owner,world,controller,cycle,dead})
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
/// Each body equals its member of the replayed pair: death, and the ATP of the living.
fn check_bodies(bodies:[&Body;2],life:&graph::Pair)->Result<(),String>{
    for (j,b) in bodies.iter().enumerate() {
        require(b.dead==life.dead(j),"native and graph death agree")?;
        if !b.dead {require(b.owner.metabolism.atp as f64==life.atp(j),"organism equals graph ATP")?;}
    }
    Ok(())
}

/// One member: its root, lease, image and body.
struct Member{ctx:Ctx,lease:Option<Lease>,image:Image,body:Option<Body>}
impl Member {
    fn open(ctx:Ctx)->Result<Self,String>{
        let mut lease=Lease::open_existing(&ctx.store(),ctx.identity()).map_err(|e|format!("open {}: {e}",ctx.kind))?;
        let image=Image::decode(&ctx,&lease.payload().map_err(|e|e.to_string())?)?;
        image.verify_history(&ctx)?;
        let body=Body::from_image(&ctx,&image)?;
        Ok(Self{ctx,lease:Some(lease),image,body:Some(body)})
    }
    fn lease(&mut self)->Result<&mut Lease,String>{self.lease.as_mut().ok_or("lease consumed".into())}
    fn summary(&self,life:&graph::Pair)->Result<Value,String>{
        let b=self.body.as_ref().ok_or("body consumed; fail closed")?;
        let ctx=&self.ctx;
        Ok(json!({"identity":hex(&ctx.identity()),"kind":ctx.kind,"agent":ctx.agent,"cycle":b.cycle,"generation":self.image.generation,
            "revision":self.lease.as_ref().map(|l|l.head().revision),"dead":b.dead,"atp":b.owner.metabolism.atp,
            "d_model":b.owner.cell.d_model,"profile":profile_summary(&b.owner),"body_sha256":hex(&self.image.body_sha256),
            "body_bytes":self.image.body_bytes,"history_sha256":hex(&self.image.history_sha256),
            "base_cost":self.image.base_cost,"graph_net":self.image.graph_net,"territory":{"label":TERRITORY,"index":TERRITORY_INDEX},
            "graph":graph_view(&life.now(ctx.agent)),"graph_surv":life.surv(ctx.agent),
            "native_rng_words":b.owner.stakes_native_rng.as_ref().ok_or("entropy")?.get_word_pos().to_string(),
            "endpoint":self.image.endpoint,"new_births":0}))
    }
    /// Epoch entry inside its own invocation: prepare the entered image, reconcile, reopen.
    fn enter(&mut self,expected:usize,crash:&Crash,life:&graph::Pair)->Result<Value,String>{
        require(self.image.cycle==expected,"stale expected cycle")?;
        require(!self.body.as_ref().ok_or("body")?.dead,"dead history cannot be restarted")?;
        let before=self.summary(life)?;let old=self.image.endpoint.token().is_ok();
        let next=entered_image(&self.ctx,&self.image)?;
        let payload=next.encode()?;
        let request=format!("NRGRAPH7 {} enter epoch {}",self.ctx.kind,next.generation);
        let generation=next.generation;
        let lease=self.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,generation,request.as_bytes()).map_err(|e|format!("begin entry: {e}"))?;
        crash_at(crash,self.ctx.kind,expected,"enter_after_begin");
        let result=digest(&payload);
        self.commit_image(&intent,next,payload,result,crash,expected,"enter_after_prepare")?;
        let entry=json!({"before":before,"after":self.summary(life)?,"native_calls":0,"new_births":0,
            "old_process_token_revoked":old,"body_unchanged":true});
        json_new(&self.ctx.root.join(format!("entry_{:08}.json",self.image.generation)),&entry)?;Ok(entry)
    }
    /// Prepare the image the event leads to, release the lease, reconcile, reopen.
    fn commit(&mut self,intent:&Invocation,event:&[u8],crash:&Crash)->Result<(),String>{
        let next=next_image(&self.ctx,&self.image,event)?;
        let payload=next.encode()?;
        let cycle=next.cycle;
        self.commit_image(intent,next,payload,digest(event),crash,cycle,"after_prepare")
    }
    fn commit_image(&mut self,intent:&Invocation,next:Image,payload:Vec<u8>,result:[u8;32],crash:&Crash,
        crash_cycle:usize,point:&str)->Result<(),String>{
        let mut lease=self.lease.take().ok_or("lease consumed")?;
        lease.prepare_completion(intent,&payload,result).map_err(|e|format!("prepare: {e}"))?;
        drop(lease);
        crash_at(crash,self.ctx.kind,crash_cycle,point);
        match reconcile(&self.ctx,intent.transaction)? {
            Reconciliation::Committed(_)=>{},
            Reconciliation::Unknown{..}=>return Err("prepared completion not found".into()),
        }
        let mut lease=Lease::open_existing(&self.ctx.store(),self.ctx.identity()).map_err(|e|format!("reopen: {e}"))?;
        require(lease.payload().map_err(|e|e.to_string())?==payload,"published image differs")?;
        self.image=next;self.lease=Some(lease);Ok(())
    }
}

/// The step of member `mem` in the pair's next half-cycle: the native cycle (base cost), the graph half-cycle, the
/// organism moved to the graph's ATP, the body to the store, then the event bound to the partner's head (the
/// member's commit point). Leaves the member's lease dirty.
fn advance(mem:&mut Member,life:&mut graph::Pair,crash:&Crash,tx:u64,partner:(usize,[u8;32]))->Result<(Value,Vec<u8>),String>{
    let mut s=mem.body.take().ok_or("body consumed")?;
    let ctx=&mem.ctx;
    s.cycle+=1;
    inert_draws(&mut s.world,&mut s.controller)?;
    let atp_before=s.owner.metabolism.atp;
    s.owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRGRAPH7".into()});
    let atp_after_native=s.owner.metabolism.atp;
    require(atp_after_native==(atp_before-1.0).max(0.0),"unexpected native ATP event; retain dirty history")?;
    let st=life.half();
    require(st.agent==ctx.agent&&st.t==s.cycle,"the pair's half-cycle is this member's cycle")?;
    let target=st.atp.max(0.0) as f32;
    require(target as f64==st.atp.max(0.0),"graph ATP exact in f32")?;
    let net=target-atp_after_native;
    if net<0.0 {s.owner.metabolism.drain(-net);} else if net>0.0 {s.owner.metabolism.recharge(net);}
    require(s.owner.metabolism.atp==target,"organism moved to the graph ATP")?;
    s.dead=!s.owner.is_alive();
    require(s.dead==st.dead,"native and graph death agree")?;
    let base_cost=atp_before-atp_after_native;
    require(s.owner.metabolism.atp==START_ATP-(mem.image.base_cost+base_cost)+(mem.image.graph_net+net),"energy ledger")?;
    let body=s.encode()?;let body_hash=digest(&body);
    let(stored,_,_)=chunks::store(&ctx.root,&body)?;
    require(stored==body_hash,"stored body address")?;
    crash_at(crash,ctx.kind,s.cycle,"after_body");
    let event=json!({"cycle":s.cycle,"identity":hex(&ctx.identity()),"kind":ctx.kind,"agent":ctx.agent,"epoch":mem.image.generation,
        "operation":tx,"previous_sha256":hex(&mem.image.history_sha256),
        "partner_kind":ctx.partner,"partner_cycle":partner.0,"partner_head":hex(&partner.1),"action":st.action,
        "atp_before_native":atp_before,"atp_after_native":atp_after_native,"atp_after_effect":s.owner.metabolism.atp,
        "base_cost":base_cost,"graph_net":net,"graph":graph_view(&st),"dead":s.dead,
        "endpoint_after":mem.image.endpoint,
        "native_rng_words":s.owner.stakes_native_rng.as_ref().ok_or("RNG")?.get_word_pos().to_string(),
        "d_model":s.owner.cell.d_model,"profile":profile_summary(&s.owner),
        "body_sha256":hex(&body_hash),"body_bytes":body.len()});
    let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
    write_atomic(ctx,&ctx.event_path(s.cycle),&bytes)?;
    crash_at(crash,ctx.kind,s.cycle,"after_event");
    mem.body=Some(s);
    Ok((event,bytes))
}

/// The pair in one process: both members and the graph life replayed from both histories.
struct Pair{m:[Member;2],life:graph::Pair,poisoned:bool}
impl Pair {
    fn load(name:&str)->Result<Self,String>{
        let[c0,c1]=pair_ctx(name)?;
        let(m0,m1)=(Member::open(c0)?,Member::open(c1)?);
        let life=replay([&m0.ctx,&m1.ctx],[&m0.image,&m1.image],&None)?;
        check_bodies([m0.body.as_ref().ok_or("body")?,m1.body.as_ref().ok_or("body")?],&life)?;
        Ok(Self{m:[m0,m1],life,poisoned:false})
    }
    fn summary(&self)->Result<Value,String>{
        let next=self.life.next().map(|(j,t)|json!({"agent":j,"kind":self.m[j].ctx.kind,"cycle":t}));
        Ok(json!({"pair":[self.m[0].summary(&self.life)?,self.m[1].summary(&self.life)?],"next":next,"done":self.life.done(),
            "territory":{"label":TERRITORY,"index":TERRITORY_INDEX},"coop":"Com"}))
    }
    /// The pair's next half-cycle inside a fresh invocation on its member's lease.
    fn half(&mut self,crash:&Crash)->Result<Value,String>{
        require(!self.poisoned,"poisoned pair")?;
        let(j,t)=self.life.next().ok_or("the pair's life is over")?;
        let o=1-j;
        let partner=(self.m[o].image.cycle,self.m[o].image.history_sha256);
        let(m,life)=(&mut self.m,&mut self.life);
        let mem=&mut m[j];
        {
            let b=mem.body.as_ref().ok_or("body")?;
            require(!b.dead&&b.owner.stakes_cycle_guard.is_owned_ready(),"dead/not ready")?;
            checkpoint_body::admission(&b.owner)?;
            require(b.cycle+1==t,"member cycle equals the pair cycle")?;
        }
        self.poisoned=true;
        let(generation,request)=(mem.image.generation,format!("NRGRAPH7 {} cycle {t}",mem.ctx.kind));
        let lease=mem.lease()?;
        let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,t as u64,generation,request.as_bytes())
            .map_err(|e|format!("begin invocation: {e}"))?;
        crash_at(crash,mem.ctx.kind,t,"after_begin");
        let(event,bytes)=advance(mem,life,crash,tx,partner)?;
        mem.commit(&intent,&bytes,crash)?;
        self.poisoned=false;Ok(event)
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
fn stakes_config(ctx:&Ctx)->StakesWorldConfig{
    StakesWorldConfig{seed:ctx.seed("world"),p_rich:0.65,p_poor:0.0,mean_dwell:40.0,reserve_max:100.0,regen:3.0}
}
/// The birth of the pair: both members at once, each with its pair record bound into the genesis of its history.
fn init(name:&str)->Result<Value,String>{
    let ctx=pair_ctx(name)?;
    for c in &ctx {require(!c.store().exists(),"namespace already exists; no replacement birth")?;}
    let mut out=Vec::new();
    for (j,c) in ctx.iter().enumerate() {
        let p=&ctx[1-j];
        json_new(&c.root.join("PAIR.json"),&json!({"version":"NRGRAPH7","kind":c.kind,"agent":c.agent,
            "partner":{"kind":p.kind,"identity":hex(&p.identity())},"territory":{"label":TERRITORY,"index":TERRITORY_INDEX},"coop":"Com"}))?;
        let(explore_seed,cue_seed,native_seed)=(c.seed("explore"),c.seed("cue"),c.seed("native"));
        json_new(&c.root.join("BIRTH_START.json"),&json!({"new_owners":1,"funded_atp":START_ATP,
            "territory":{"label":TERRITORY,"index":TERRITORY_INDEX,"family":"G2_toxic","cultivation":true},
            "agent":"B9A agnostic (internal family G1, unknown poison beliefs, no coupling; calibrated; eta 0.25, expected need per agent of the pair) with shared memory (Com) with the partner",
            "inert_stakes_world_seed":c.seed("world"),"inert_exploration_seed":explore_seed,"inert_cue_seed":cue_seed,
            "native_seed":native_seed,"seed_replacement":false,"kind":c.kind,"partner":p.kind,"version":"NRGRAPH7",
            "purpose":"two agnostic native residents in one world: the shared memory splits the cost of not knowing the family (RGRAPH33R); each half-cycle binds the partner\x27s recorded history",
            "fresh_external_directives":false}))?;
        for n in ["chunks","manifests","events","tmp","recoveries"]{fs::create_dir(c.root.join(n)).map_err(|e|e.to_string())?;}
        let mut owner=birth_owner()?;
        let session=StakesLifeSession::attach_sensing(&mut owner,stakes_config(c),CUE_Q,cue_seed,explore_seed,native_seed)
            .map_err(|e|format!("birth attach {e:?}"))?;
        let body=checkpoint_body::encode_session(&session)?;
        let(hash,_,_)=chunks::store(&c.root,&body)?;
        let image=Image{schema:SCHEMA.into(),identity:c.identity(),generation:0,cycle:0,body_sha256:hash,body_bytes:body.len(),
            history_sha256:digest(&genesis(c)?),endpoint:port::Endpoint::new(c.identity()),base_cost:0.0,graph_net:0.0};
        let lease=Lease::bootstrap(&c.store(),c.identity(),&image.encode()?).map_err(|e|e.to_string())?;
        let result=json!({"status":"RESIDENT_BORN","kind":c.kind,"new_births":1,"cycle":0,"atp":START_ATP,"revision":lease.head().revision,
            "body_sha256":hex(&hash),"body_bytes":body.len()});
        json_new(&c.root.join("BIRTH_DONE.json"),&result)?;out.push(result);
    }
    Ok(json!({"status":"PAIR_BORN","members":out}))
}
/// The body through the codec in memory: what the resident commits must restore at this cycle.
fn round_trip(owner:&mut Organism,world:&World,controller:&Controller,c:usize)->Result<(),String>{
    let atp=owner.metabolism.atp;
    let copy=World{config:world.config,rng:world.rng.clone(),rich:world.rich,reserve:world.reserve,draws:world.draws};
    let session=StakesLifeSession{owner,world:copy,controller:controller.clone(),cycle:c,dead:false,poisoned:false};
    let b=checkpoint_body::encode_session(&session)?;
    let(o,_,_,cycle,_)=checkpoint_body::restore_parts(&b)?;
    require(cycle==c&&o.metabolism.atp==atp,"preview body codec round trip")
}
/// Read-only gate: the pair's life with two in-memory organisms (no store, no lease, nothing written) through cycle
/// `count`, against the stand's own pair on the same territory.
fn preview(name:&str,count:usize)->Result<Value,String>{
    let ctx=pair_ctx(name)?;
    let mut org=Vec::new();
    for c in &ctx {
        // The same organism the resident gets: birth, the inert stakes session attached, through the body codec.
        let mut born=birth_owner()?;
        let session=StakesLifeSession::attach_sensing(&mut born,stakes_config(c),CUE_Q,c.seed("cue"),c.seed("explore"),c.seed("native"))
            .map_err(|e|format!("preview attach {e:?}"))?;
        let body=checkpoint_body::encode_session(&session)?;
        drop(session);
        let(owner,world,controller,_,_)=checkpoint_body::restore_parts(&body)?;
        org.push((owner,world,controller));
    }
    let mut life=graph::Pair::birth(TERRITORY,TERRITORY_INDEX);
    let(mut base,mut net_sum)=([0.0f32;2],[0.0f32;2]);
    let(mut halves,mut codec_checks)=(0usize,0usize);
    while let Some((j,t))=life.next() {
        if t>count {break;}
        let(owner,world,controller)=&mut org[j];
        require(owner.is_alive(),"preview member alive at its half-cycle")?;
        inert_draws(world,controller)?;
        let atp_before=owner.metabolism.atp;
        owner.run_cycle(&Array1::zeros(1024), |_|EvalResult{score:0.0,event_type:"NRGRAPH7".into()});
        let after=owner.metabolism.atp;
        require(after==(atp_before-1.0).max(0.0),"preview native base")?;
        let st=life.half();
        require(st.agent==j&&st.t==t,"preview half-cycle")?;
        let target=st.atp.max(0.0) as f32;
        let net=target-after;
        if net<0.0 {owner.metabolism.drain(-net);} else if net>0.0 {owner.metabolism.recharge(net);}
        require(owner.metabolism.atp==target&&owner.is_alive()!=st.dead,"preview energy and death")?;
        base[j]+=atp_before-after;net_sum[j]+=net;
        require(owner.metabolism.atp==START_ATP-base[j]+net_sum[j],"preview ledger")?;
        halves+=1;
        if t%50==0&&owner.is_alive() {round_trip(owner,world,controller,t)?;codec_checks+=1;}
    }
    let stand=graph::stand_pair_lives(TERRITORY,TERRITORY_INDEX);
    // A full life (the pair's life over) must equal the stand's pair; a partial run only must not fail.
    let full=life.done();
    let same=(0..2).all(|j|{let g=life.now(j);g.trace==stand[j].1&&life.surv(j)==stand[j].0&&g.harvests==stand[j].2&&g.cultivations==stand[j].3});
    let status=if !full {"NRGRAPH7_PREVIEW_PARTIAL"} else if same {"NRGRAPH7_PREVIEW_PASS"} else {"NRGRAPH7_PREVIEW_MISMATCH"};
    let members:Vec<Value>=(0..2).map(|j|json!({"kind":ctx[j].kind,"graph_surv":life.surv(j),"graph":graph_view(&life.now(j)),
        "stand":{"surv":stand[j].0,"trace":format!("{:016x}",stand[j].1),"harvests":stand[j].2,"cultivations":stand[j].3},
        "ledger":{"base":base[j],"net":net_sum[j]}})).collect();
    Ok(json!({"status":status,"territory":{"label":TERRITORY,"index":TERRITORY_INDEX},"members":members,
        "half_cycles":halves,"codec_round_trips":codec_checks,"new_births":0,"commits":0}))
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
/// Recovery in a new process. Never invents state: it completes exactly one pending half-cycle (or epoch entry) of
/// the one member in flight, with the clean partner opened and the pair replayed from both histories.
fn recover(name:&str)->Result<Value,String>{
    let ctx=pair_ctx(name)?;
    let mut dirty=Vec::new();
    for c in &ctx {
        match Lease::open_existing(&c.store(),c.identity()) {
            Ok(_)=>{},
            Err(LeaseError::Dirty{operation,..})=>dirty.push((c.agent,operation)),
            Err(e)=>return Err(format!("open {}: {e}",c.kind)),
        }
    }
    if dirty.is_empty() {return Ok(json!({"status":"CLEAN_NOTHING_TO_RECOVER"}));}
    require(dirty.len()==1,"at most one member in flight")?;
    let(j,tx)=dirty[0];
    let o=1-j;
    let tmp_before=listing(&ctx[j].root.join("tmp"))?;
    if let Reconciliation::Committed(c)=reconcile(&ctx[j],tx)? {
        let pair=Pair::load(name)?;
        let(kind,family,cycle)=if c.native_operation==0 {("enter_reconciled","enter",pair.m[j].image.cycle as u64)}
            else {("reconciled","step",c.native_operation)};
        let record=json!({"kind":kind,"family":family,"member":pair.m[j].ctx.kind,"transaction":tx,"cycle":cycle,"after":pair.summary()?,
            "tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&pair.m[j].ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let[c0,c1]=ctx;
    let mut cs=[Some(c0),Some(c1)];
    let(cj,co)=(cs[j].take().ok_or("ctx")?,cs[o].take().ok_or("ctx")?);
    let(mut lease,intent)=resume_unprepared(&cj.store(),cj.identity(),tx).map_err(|e|format!("resume: {e}"))?;
    let image=Image::decode(&cj,&lease.payload().map_err(|e|e.to_string())?)?;
    image.verify_history(&cj)?;
    let body=Body::from_image(&cj,&image)?;
    let mj=Member{ctx:cj,lease:Some(lease),image,body:Some(body)};
    let mo=Member::open(co)?;
    let m=if j==0 {[mj,mo]} else {[mo,mj]};
    let life=replay([&m[0].ctx,&m[1].ctx],[&m[0].image,&m[1].image],&None)?;
    check_bodies([m[0].body.as_ref().ok_or("body")?,m[1].body.as_ref().ok_or("body")?],&life)?;
    let mut pair=Pair{m,life,poisoned:false};
    if intent.native_operation==0 {
        // An interrupted epoch entry: nothing but the image changes; enter again in this transaction.
        let at=pair.m[j].image.cycle;
        let next=entered_image(&pair.m[j].ctx,&pair.m[j].image)?;
        require(intent.origin_epoch==next.generation,"entry intent binds the next epoch")?;
        let payload=next.encode()?;let result=digest(&payload);
        pair.m[j].commit_image(&intent,next,payload,result,&None,at,"enter_after_prepare")?;
        let record=json!({"kind":"enter_redo","family":"enter","member":pair.m[j].ctx.kind,"transaction":tx,"cycle":at,
            "after":pair.summary()?,"tmp_leftovers":tmp_before,"orphan_manifests":Vec::<String>::new(),"new_births":0});
        json_new(&pair.m[j].ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;return Ok(record);
    }
    let cycle=pair.m[j].image.cycle+1;
    require(intent.native_operation==cycle as u64&&intent.origin_epoch==pair.m[j].image.generation
        &&!pair.m[j].body.as_ref().ok_or("body")?.dead,"intent binds the next cycle of a living member")?;
    require(pair.life.next()==Some((j,cycle)),"the member in flight owns the pair's next half-cycle")?;
    let partner=(pair.m[o].image.cycle,pair.m[o].image.history_sha256);
    let event_path=pair.m[j].ctx.event_path(cycle);
    let(kind,orphans)=if event_path.exists() {
        // Roll forward: the event is durable evidence of this half-cycle's effects; its body must exist.
        let bytes=read(&event_path,1024*1024)?;
        let v:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
        require(v["operation"]==tx,"event names the pending transaction")?;
        require(v["agent"]==j&&v["partner_cycle"]==partner.0&&v["partner_head"]==hex(&partner.1),"partner binding")?;
        let next=next_image(&pair.m[j].ctx,&pair.m[j].image,&bytes)?;
        let body=Body::from_image(&pair.m[j].ctx,&next)?;
        let st=pair.life.half();
        require(st.agent==j&&st.t==cycle&&v["action"]==st.action.as_str()&&v["graph"]["t_atp"]==json!(st.atp)
            &&v["graph"]["trace"]==format!("{:016x}",st.trace),"pair replay twin")?;
        pair.m[j].body=Some(body);
        check_bodies([pair.m[0].body.as_ref().ok_or("body")?,pair.m[1].body.as_ref().ok_or("body")?],&pair.life)?;
        pair.m[j].commit(&intent,&bytes,&None)?;
        ("roll_forward",Vec::<String>::new())
    } else {
        // Redo: nothing durable recorded this half-cycle's effects; any body the crashed attempt
        // stored is named by no event and is recorded here, never deleted.
        let mc=&pair.m[j].ctx;
        let named=named_bodies(mc,pair.m[j].image.cycle)?;
        let mut listed:Vec<String>=Vec::new();
        for n in listing(&mc.root.join("recoveries"))? {
            let r:Value=serde_json::from_slice(&read(&mc.root.join("recoveries").join(n),1024*1024)?).map_err(|e|e.to_string())?;
            for x in r["orphan_manifests"].as_array().ok_or("recovery orphans")? {listed.push(x.as_str().ok_or("orphan")?.to_string());}
        }
        let orphans:Vec<String>=listing(&mc.root.join("manifests"))?.into_iter()
            .map(|n|n.trim_end_matches(".json").to_string()).filter(|b|!named.contains(b)&&!listed.contains(b)).collect();
        let(m,life)=(&mut pair.m,&mut pair.life);
        let(_,bytes)=advance(&mut m[j],life,&None,tx,partner)?;
        m[j].commit(&intent,&bytes,&None)?;
        ("redo",orphans)
    };
    let record=json!({"kind":kind,"family":"step","member":pair.m[j].ctx.kind,"transaction":tx,"cycle":cycle,"after":pair.summary()?,
        "tmp_leftovers":tmp_before,"orphan_manifests":orphans,"new_births":0});
    json_new(&pair.m[j].ctx.root.join(format!("recoveries/t{tx:010}.json")),&record)?;Ok(record)
}
/// Gate 4 (NRGRAPH7): a forged partner binding must fail the pair replay (the partner check) and the member's own
/// history chain; the genuine pair is accepted. The forgery is made in memory.
fn tamper_check(name:&str)->Result<Value,String>{
    let pair=Pair::load(name)?;
    let(a,b)=(&pair.m[0],&pair.m[1]);
    require(a.image.cycle>=2&&b.image.cycle>=1,"tamper-check needs member 0's cycles 1-2 and member 1's cycle 1")?;
    // Cycle 1 is odd: member 1 moves first, then member 0, whose event binds member 1's first event.
    let b1=read(&b.ctx.event_path(1),1024*1024)?;
    let a1=read(&a.ctx.event_path(1),1024*1024)?;
    let mut v:Value=serde_json::from_slice(&a1).map_err(|e|e.to_string())?;
    let h=v["partner_head"].as_str().ok_or("partner head")?.to_string();
    require(h==hex(&digest(&b1))&&v["partner_cycle"]==1,"genuine binding names member 1's first event")?;
    v["partner_head"]=json!(format!("{}{}",if h.starts_with('0'){"1"}else{"0"},&h[1..]));
    let forged=serde_json::to_vec_pretty(&v).map_err(|e|e.to_string())?;
    let binding_rejects=match replay([&a.ctx,&b.ctx],[&a.image,&b.image],&Some((0,1,forged.clone()))) {
        Err(e)=>e=="partner binding",
        Ok(_)=>false,
    };
    let a2:Value=serde_json::from_slice(&read(&a.ctx.event_path(2),1024*1024)?).map_err(|e|e.to_string())?;
    let chain_rejects=a2["previous_sha256"]!=hex(&digest(&forged))&&a2["previous_sha256"]==hex(&digest(&a1));
    let genuine_ok=replay([&a.ctx,&b.ctx],[&a.image,&b.image],&None).is_ok();
    require(binding_rejects&&chain_rejects&&genuine_ok,"tamper not detected")?;
    Ok(json!({"status":"TAMPER_DETECTED","partner_binding_rejects_forged":binding_rejects,"history_chain_rejects_forged":chain_rejects,
        "genuine_pair_accepted":genuine_ok}))
}
/// Only canonical CLI operations are public; no owner/token/data import API.
/// args: <ab|p> init | status | preview <count> | recover | tamper-check | run <cycle0> <cycle1> <count>
///       | run-crash <cycle0> <cycle1> <count> <kind> <cycle> <point>
pub fn resident_pair7_cli(args:&[String])->Result<Value,String>{
    let usage="usage: nrgraph7 <ab|p> init | status | preview count | recover | tamper-check | run cycle0 cycle1 count | run-crash cycle0 cycle1 count kind cycle point";
    let name=args.first().ok_or(usage)?.clone();
    let ctx=pair_ctx(&name)?;
    let num=|i:usize|->Result<usize,String>{args.get(i).ok_or(usage.to_string())?.parse().map_err(|e|format!("{e}"))};
    if args.get(1).map(String::as_str)==Some("preview") {
        let count=num(2)?;
        require((1..=400).contains(&count),"preview count outside 1..400")?;
        return preview(&name,count);
    }
    for c in &ctx {require(fs::canonicalize(&c.root).map_err(|e|e.to_string())?==c.root,"canonical root")?;}
    match args.get(1).map(String::as_str).unwrap_or("") {
        "init"=>init(&name),
        "status"=>Pair::load(&name)?.summary(),
        "tamper-check"=>tamper_check(&name),
        "recover"=>recover(&name),
        mode@("run"|"run-crash")=>{
            let(e0,e1,count)=(num(2)?,num(3)?,num(4)?);
            require((1..=128).contains(&count),"run count outside 1..128")?;
            let crash:Crash=if mode=="run-crash" {
                let kind=args.get(5).ok_or(usage)?.clone();
                require(ctx.iter().any(|c|c.kind==kind),"crash kind is not a member of this pair")?;
                let point=args.get(7).ok_or(usage)?.clone();
                require(CRASH_POINTS.contains(&point.as_str()),"unknown crash point")?;
                Some((kind,num(6)?,point))
            } else {None};
            let mut pair=Pair::load(&name)?;
            require(pair.m[0].image.cycle==e0&&pair.m[1].image.cycle==e1,"stale expected cycles")?;
            let mut entries=Vec::new();
            for j in 0..2 {
                if pair.m[j].body.as_ref().ok_or("body")?.dead {continue;}
                let at=pair.m[j].image.cycle;
                let(m,life)=(&mut pair.m,&pair.life);
                entries.push(m[j].enter(at,&crash,life)?);
            }
            let lock=std::process::Command::new(std::env::current_exe().map_err(|e|e.to_string())?)
                .args([name.as_str(),"status"]).output().map_err(|e|e.to_string())?;
            require(!lock.status.success()&&String::from_utf8_lossy(&lock.stderr).contains("Locked"),"second process exclusion")?;
            let mut halves=0;
            if let Some((_,t0))=pair.life.next() {
                while let Some((_,t))=pair.life.next() {
                    if t>=t0+count {break;}
                    let event=pair.half(&crash)?;println!("{}",json!({"event":event}));halves+=1;
                }
            }
            let out=json!({"status":"PAIR_SAVED","entries":entries,"after":pair.summary()?,"half_cycles":halves,
                "new_births":0,"second_process_locked":true});
            json_new(&pair.m[0].ctx.root.join(format!("exit_{:08}_{:08}.json",pair.m[0].image.generation,pair.m[1].image.generation)),&out)?;
            Ok(out)
        },
        _=>Err(usage.into()),
    }
}
