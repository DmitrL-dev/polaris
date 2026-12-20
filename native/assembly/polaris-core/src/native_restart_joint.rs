//! Joint, quiescent native handoff under one canonical live store Lease.
//! Dirty execution is never replayed or rolled back by this interface.
use super::*;
use native_restart_authority_v1::{Lease, Head, MAX_PAYLOAD_BYTES};
use serde::{Deserialize, Serialize};
use std::path::Path;
use crate::persistence::PersistedState;
use crate::persistence_v2;
use crate::internal_resource_choice::resource_session::restart_history::HistoryBoundary;

#[path="restart_wire.rs"] mod wire;
#[path="native_restart_records.rs"] pub(in crate::internal_resource_choice) mod records;
#[path="native_restart_validation.rs"] mod validation;
#[cfg(feature="native-joint-restart-qualification-v1")]
#[path="native_restart_qualification.rs"]
pub mod qualification;
#[cfg(feature="native-joint-restart-qualification-v1")]
#[path="native_codec_qualification.rs"]
pub mod codec_qualification;
#[cfg(feature="native-local-settlement-v1")]
#[path="native_settlement.rs"]
pub mod settlement;
#[cfg(feature="native-invocation-v1")]
#[path="native_invocation.rs"]
pub mod invocation;
#[cfg(feature="native-completion-v1")]
#[path="native_completion.rs"]
pub mod completion;

use crate::persistence_voice::{ExpectedBinding, joint_head::HeadSidecar};

// Trusted in-memory contract, never reconstructed from payload data.
#[derive(Clone)]
enum RestartProfile { Ordinary, UsedHead(ExpectedBinding) }
impl RestartProfile {
    fn schema(&self,completed:bool)->&'static str {
        match (self,completed) {
            (Self::Ordinary,false)=>SCHEMA,
            (Self::UsedHead(_),false)=>USED_HEAD_SCHEMA,
            #[cfg(feature="native-local-settlement-v1")]
            (Self::Ordinary,true)=>COMPLETED_SCHEMA,
            #[cfg(feature="native-local-settlement-v1")]
            (Self::UsedHead(_),true)=>USED_HEAD_COMPLETED_SCHEMA,
            #[cfg(not(feature="native-local-settlement-v1"))]
            (_,true)=>"unsupported-completed-profile",
        }
    }
    fn binding_digest(&self)->Option<[u8;32]> {
        match self {Self::Ordinary=>None,Self::UsedHead(expected)=>Some(expected.digest())}
    }
}
const USED_HEAD_SCHEMA:&str="polaris.native-resource.used-head-joint-restart.v1";
#[cfg(feature="native-local-settlement-v1")]
const USED_HEAD_COMPLETED_SCHEMA:&str="polaris.native-resource.used-head-completed-restart.v1";
const SCHEMA:&str="polaris.native-resource.joint-restart.v1";
#[cfg(feature="native-local-settlement-v1")]
const COMPLETED_SCHEMA:&str="polaris.native-resource.completed-restart.v1";
fn fail(e:impl std::fmt::Debug)->String {format!("native joint restart: {e:?}")}
fn digest(bytes:&[u8])->[u8;32] {Sha256::digest(bytes).into()}
fn cbor<T:Serialize>(value:&T)->Result<Vec<u8>,String> {
    let mut bytes=Vec::new();ciborium::into_writer(value,&mut bytes).map_err(fail)?;Ok(bytes)
}
fn same<A:Serialize,B:Serialize>(a:&A,b:&B)->Result<bool,String>{Ok(cbor(a)?==cbor(b)?)}

/// Not serializable or constructible by callers. Re-activation only binds the
/// two exact, already validated inactive factors; it adds no observation.
pub(crate) struct ResumePermit<'a> {
    lease:&'a Lease,head:Head,owner:[u8;32],world:[u8;32],custody:u64,
    factors:[[u8;32];2],
}
impl ResumePermit<'_> {
    pub(in crate::internal_resource_choice) fn check_identity(&self,owner:[u8;32],world:[u8;32],custody:u64)->Result<(),String>{
        if self.lease.is_poisoned() || self.lease.head()!=self.head
            || self.head.pending_operation.is_some() || self.head.world!=world
            || (owner,world,custody)!=(self.owner,self.world,self.custody) {
            return Err("resume permit identity or live Lease mismatch".into());
        }Ok(())
    }
    pub(crate) fn allows_factor(&self,bytes:&[u8])->bool {
        self.check_identity(self.owner,self.world,self.custody).is_ok()
            && self.factors.contains(&digest(bytes))
    }
}

#[derive(Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
struct Build {source:String,features:String,target:String,rustc:String,
    #[cfg(feature="native-local-settlement-v1")]
    settlement_store_source:String,
}
#[cfg(feature="native-local-settlement-v1")]
fn settlement_store_source()->String {
    // The standalone path dependency is outside this assembly's Git root.
    // Bind its production source too; core Git receipts alone do not cover it.
    let sources:&[&[u8]]=&[
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../authority/Cargo.toml")),
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../authority/Cargo.lock")),
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../authority/src/lib.rs")),
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../authority/src/settlement.rs")),
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../authority/src/invocation.rs")),
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../authority/src/completion.rs")),
    ];
    let mut h=Sha256::new();h.update(b"POLARIS-NATIVE-COMPLETION-STORE-SOURCE-V1\0");
    for source in sources {h.update((source.len() as u64).to_le_bytes());h.update(source);}
    h.finalize().iter().map(|b|format!("{b:02x}")).collect()
}
fn build()->Build {Build {
    source:env!("POLARIS_BUILD_SOURCE_RECEIPTS_SHA256").into(),
    features:env!("POLARIS_BUILD_ENABLED_FEATURES_HEX").into(),
    target:env!("POLARIS_BUILD_TARGET_HEX").into(),
    rustc:env!("POLARIS_BUILD_RUSTC_VERSION_VERBOSE_HEX").into(),
    #[cfg(feature="native-local-settlement-v1")]
    settlement_store_source:settlement_store_source(),
}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    schema:String,build:Build,fencing_epoch:u64,
    #[serde(with="wire::bytes")] owner_bytes:Vec<u8>,owner_sha256:[u8;32],
    runtime:crate::lifecycle::restart::RuntimeSidecar,
    tags:crate::synaptic_tagging::TaggerSnapshot,
    sensor:crate::substrate_sensor::SensorSnapshot,
    field:crate::field_cognition::restart::FieldRuntimeV1,
    #[serde(with="wire::bytes")] history_bytes:Vec<u8>,
    records:records::Records,
    #[serde(default,skip_serializing_if="Option::is_none")]
    used_head:Option<HeadSidecar>,
}
fn profile()->Result<(),String> {
    if cfg!(feature="cuda-kernels") || cfg!(feature="gpu") {
        return Err("joint native restart requires CPU profile".into());
    }
    if std::env::vars_os().any(|(k,_)|k.to_string_lossy().starts_with("POLARIS_")) {
        return Err("ordinary native runtime required; POLARIS selectors refused".into());
    }Ok(())
}
fn sensor_link(sensor:&crate::substrate_sensor::SubstrateSensor,org:&Organism)->Result<(),String>{
    let context=crate::lifecycle::field_cost_context(org.cell.d_model,org.field_heart.as_ref(),1);
    if sensor.total_cycles!=org.cycle as u64 {return Err("sensor/owner clock mismatch".into());}
    match sensor.completed_receipts().back() {
        Some(r) if r.cycle==org.cycle as u64 && r.exit_context==context=>Ok(()),
        None if org.cycle==0=>Ok(()),
        _=>Err("sensor/owner exit boundary mismatch".into()),
    }
}
fn encode(inner:&NativePaidOwner<'_>,epoch:u64)->Result<Vec<u8>,String> {
    encode_profile(inner,epoch,&RestartProfile::Ordinary)
}
fn encode_profile(inner:&NativePaidOwner<'_>,epoch:u64,restart_profile:&RestartProfile)->Result<Vec<u8>,String> {
    profile()?;if epoch==0 {return Err("zero fencing epoch".into());}
    let history=inner.restart_history_data().map_err(fail)?;
    let records=records::Records::capture(inner)?;
    let org=&*inner.session.owner;
    validation::validate_records(&records,&history,org)?;
    encode_admitted_profile(inner,epoch,history,records,false,restart_profile)
}
fn encode_admitted_profile(inner:&NativePaidOwner<'_>,epoch:u64,history:HistoryBoundary,
    records:records::Records,completed:bool,restart_profile:&RestartProfile)->Result<Vec<u8>,String> {
    profile()?;if epoch==0 {return Err("zero fencing epoch".into());}
    let org=&*inner.session.owner;
    match restart_profile {
        RestartProfile::Ordinary if org.field_decoder.is_some()=>return Err("ordinary joint profile refuses used head".into()),
        RestartProfile::UsedHead(_) if org.field_decoder.is_none()=>return Err("used head joint profile requires head".into()),
        _=>{},
    }
    // Serialization-only projection: original live owner and old supported_owner
    // admission remain untouched. This copy never issues a capability.
    let runtime=match restart_profile {RestartProfile::Ordinary=>crate::lifecycle::restart::export(org)?,
        RestartProfile::UsedHead(expected)=>crate::lifecycle::restart::export_used_head(org,expected)?};
    // Admission above inspected the original, including custom-cloned organ flags.
    let mut copy=org.clone();
    copy.field_decoder=None;
    let tags=org.cell.tagger.export_snapshot(org.cell.d_model,org.cycle)?;
    sensor_link(&org.substrate_sensor,org)?;
    let sensor=org.substrate_sensor.export_snapshot()?;
    let field=crate::field_cognition::restart::FieldRuntimeV1::export(
        org.field_heart.as_ref().ok_or("missing ordinary field")?)?;
    // Only the private codec copy loses the factor. The mandatory history
    // carries its exact data; generic checkpoint guards remain unchanged.
    let aif=copy.active_inference.as_mut().ok_or("missing active inference")?;
    if aif.resource_factor.take().is_none(){return Err("missing live resource factor".into());}
    let owner_bytes=persistence_v2::encode_state_bounded(&PersistedState {organism:copy,
        placenta_fed_count:0,placenta_assimilated:0,placenta_rejected:0},MAX_PAYLOAD_BYTES)?;
    let owner_sha256=digest(&owner_bytes);
    let used_head=match restart_profile {
        RestartProfile::Ordinary=>None,
        RestartProfile::UsedHead(expected)=>Some(HeadSidecar::capture(org,expected,owner_sha256).map_err(fail)?),
    };
    let envelope=Envelope {schema:restart_profile.schema(completed).into(),build:build(),fencing_epoch:epoch,
        owner_sha256,owner_bytes,runtime,tags,sensor,field,
        history_bytes:history.encode().map_err(fail)?,records,used_head};
    let bytes=encode_envelope_bounded(&envelope,MAX_PAYLOAD_BYTES)?;
    wire::bounded_cbor(&bytes)?;Ok(bytes)
}
fn encode_envelope_bounded(envelope:&Envelope,limit:usize)->Result<Vec<u8>,String>{
    crate::bounded_cbor::encode_raw(envelope,limit).map_err(fail)
}

struct Prepared {org:Organism,history:HistoryBoundary,records:records::Records,epoch:u64,completed:bool,restart_profile:RestartProfile}
fn decode(bytes:&[u8],head:Head)->Result<Prepared,String> {
    decode_admitted(bytes,head,false)
}
fn decode_admitted(bytes:&[u8],head:Head,allow_completed:bool)->Result<Prepared,String> {
    decode_admitted_profile(bytes,head,allow_completed,&RestartProfile::Ordinary)
}
fn decode_admitted_profile(bytes:&[u8],head:Head,allow_completed:bool,
    restart_profile:&RestartProfile)->Result<Prepared,String> {
    profile()?;
    if bytes.len()>MAX_PAYLOAD_BYTES || digest(bytes)!=head.payload_sha256
        || bytes.len() as u64!=head.payload_size || head.pending_operation.is_some() {
        return Err("payload/live clean HEAD mismatch".into());
    }
    wire::bounded_cbor(bytes)?;
    let e:Envelope=ciborium::from_reader(bytes).map_err(fail)?;
    #[cfg(feature="native-local-settlement-v1")]
    let completed=allow_completed && e.schema==restart_profile.schema(true);
    #[cfg(not(feature="native-local-settlement-v1"))]
    let completed={let _=allow_completed;false};
    if (e.schema!=restart_profile.schema(false) && !completed) || e.build!=build() || e.fencing_epoch==0
        || e.records.world!=head.world || digest(&e.owner_bytes)!=e.owner_sha256
        || e.owner_bytes.len()<24 || &e.owner_bytes[..8]!=b"POLARSv2"
        || u32::from_le_bytes(e.owner_bytes[12..16].try_into().unwrap())!=2 {
        return Err("joint schema/build/owner binding mismatch".into());
    }
    if matches!(restart_profile,RestartProfile::Ordinary)!=e.used_head.is_none() {
        return Err("joint used head/profile mismatch".into());
    }
    wire::bounded_cbor(&e.owner_bytes[24..])?;
    let (state,_)=persistence_v2::decode_state(&e.owner_bytes)?;
    if state.placenta_fed_count!=0 || state.placenta_assimilated!=0 || state.placenta_rejected!=0 {
        return Err("unsupported placenta state".into());
    }
    let mut org=state.organism;
    if org.active_inference.as_ref().ok_or("missing decoded AIF")?.resource_factor.is_some() {
        return Err("factor duplicated in legacy owner payload".into());
    }
    let history=HistoryBoundary::decode(&e.history_bytes).map_err(fail)?;
    history.validate_owner(&org).map_err(fail)?;
    if completed {
        #[cfg(feature="native-local-settlement-v1")]
        validation::validate_completed_records(&e.records,&history,&org)?;
    } else {validation::validate_records(&e.records,&history,&org)?;}
    crate::lifecycle::restart::validate(&e.runtime,&org)?;
    let tags=crate::synaptic_tagging::SynapticTagger::restore_snapshot(e.tags,org.cell.d_model,org.cycle)?;
    let sensor=crate::substrate_sensor::SubstrateSensor::restore_snapshot(e.sensor)?;
    sensor_link(&sensor,&org)?;
    e.field.validate_for(org.field_heart.as_ref().ok_or("missing decoded field")?)?;
    // All installation is private and follows joint validation. No native
    // step, repair, action dispatch or learner delivery occurs during load.
    crate::lifecycle::restart::restore(&e.runtime,&mut org)?;
    org.cell.tagger=tags;org.substrate_sensor=sensor;
    e.field.restore_into(org.field_heart.as_mut().ok_or("missing decoded field")?)?;
    // Every joint owner/history/runtime/field check precedes head preparation
    // and installation; ResumePermit is created only in with_prepared below.
    if let RestartProfile::UsedHead(expected)=restart_profile {
        if org.field_decoder.is_some(){return Err("used head duplicated in owner payload".into());}
        let head=e.used_head.as_ref().ok_or("used head sidecar required")?
            .prepare(&org,expected,e.owner_sha256).map_err(fail)?;
        org.field_decoder=Some(head);
    }
    Ok(Prepared {org,history,records:e.records,epoch:e.fencing_epoch,completed,restart_profile:restart_profile.clone()})
}

/// A historical token is not a live endpoint right. This wrapper additionally
/// fences it to one open generation; no public constructor or Deserialize.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct FencedToken {epoch:u64,token:NativeEndpointToken}

/// The only public mutable surface during the owning callback. It never lends
/// out the Organism, session, Lease, or an unfenced endpoint capability.
pub struct FencedOwner<'a> {inner:NativePaidOwner<'a>,lease:Lease,epoch:u64,poisoned:bool,restart_profile:RestartProfile}
impl FencedOwner<'_> {
    fn live(&self)->Result<(),String> {
        if self.poisoned || self.lease.is_poisoned() || self.lease.head().pending_operation.is_some() {
            return Err("dirty/poisoned native owner; automatic continuation refused".into());
        }Ok(())
    }
    fn check_token(&self,token:FencedToken)->Result<(),String> {
        self.live()?;
        if token.epoch!=self.epoch {return Err("revoked fencing epoch".into());}
        self.inner.check_token(token.token).map_err(fail)
    }
    fn begin(&mut self)->Result<u64,String> {
        self.live()?;
        if matches!(&self.restart_profile,RestartProfile::UsedHead(_)) {
            let _=encode_profile(&self.inner,self.epoch,&self.restart_profile)?;
        }
        let h=self.lease.head();
        let transaction=h.last_operation.checked_add(1).ok_or("store transaction overflow")?;
        // Poison first: a failed begin or caller-caught panic cannot reopen
        // this in-memory owner. The on-disk authority resolves its own HEAD.
        self.poisoned=true;
        self.lease.begin(h.revision,transaction).map_err(fail)?;Ok(transaction)
    }
    fn publish(&mut self,transaction:u64)->Result<(),String>{
        let bytes=encode_profile(&self.inner,self.epoch,&self.restart_profile)?;
        self.lease.publish(transaction,&bytes).map_err(fail)?;
        self.poisoned=false;Ok(())
    }
    pub fn token(&self)->Result<FencedToken,String> {
        self.live()?;Ok(FencedToken {epoch:self.epoch,token:self.inner.token().map_err(fail)?})
    }
    pub fn audit_snapshot(&self)->Value {json!({"fencing_epoch":self.epoch,
        "dirty":self.poisoned || self.lease.head().pending_operation.is_some(),
        "store_revision":self.lease.head().revision,"native":self.inner.audit_snapshot()})}
    fn operation_preflight(&self,token:FencedToken,id:u64)->Result<(),String>{
        self.check_token(token)?;
        if self.inner.operations.iter().any(|o|o.id==id){return Err("duplicate native operation".into());}
        if self.inner.operations.len()>=self.inner.operation_limit{return Err("native operation capacity".into());}
        self.inner.quiescent().map_err(fail)?;
        // Head/profile compatibility is checked before any durable begin/native effect.
        if matches!(&self.restart_profile,RestartProfile::UsedHead(_)) {
            let _=encode_profile(&self.inner,self.epoch,&self.restart_profile)?;
        }
        Ok(())
    }
    pub fn step<F>(&mut self,token:FencedToken,id:u64,ambient:&Array1<f32>,
        variant:PerceptInputVariant,evaluate:F)->Result<(),String>
    where F:Fn(&Array1<f32>)->EvalResult {
        self.operation_preflight(token,id)?;let transaction=self.begin()?;
        self.inner.step(token.token,id,ambient,variant,evaluate,NativeDispatchCut::None).map_err(fail)?;
        self.publish(transaction)
    }
    pub fn step_nonabsorbing<F>(&mut self,token:FencedToken,id:u64,ambient:&Array1<f32>,
        variant:PerceptInputVariant,evaluate:F)->Result<(),String>
    where F:Fn(&Array1<f32>)->EvalResult {
        self.operation_preflight(token,id)?;let transaction=self.begin()?;
        self.inner.step_nonabsorbing(token.token,id,ambient,variant,evaluate,NativeDispatchCut::None).map_err(fail)?;
        self.publish(transaction)
    }
    pub fn damage(&mut self,token:FencedToken)->Result<(),String>{
        self.check_token(token)?;self.inner.quiescent().map_err(fail)?;
        let transaction=self.begin()?;self.inner.damage().map_err(fail)?;self.publish(transaction)
    }
    pub fn choose_owned_repair<F>(&mut self,ambient:&Array1<f32>,variant:PerceptInputVariant,
        evaluate:F,observer:&mut dyn FnMut(Value)->Result<(),String>)->Result<(),String>
    where F:Fn(&Array1<f32>)->EvalResult {
        self.live()?;
        if self.inner.owned_repair_choice.is_some(){return Err("owned repair already chosen".into());}
        if self.inner.endpoint.is_some(){return Err("endpoint is healthy".into());}
        self.inner.quiescent().map_err(fail)?;
        let transaction=self.begin()?;
        self.inner.choose_owned_repair(ambient,variant,evaluate,observer).map_err(fail)?;
        self.publish(transaction)
    }
}

/// New initialization is explicit and consumes the caller's sole owned value.
/// Failed bootstrap is not a resume candidate and never recreates the namespace.
pub fn with_new<R,F>(path:&Path,org:Organism,config:ResourceOwnerConfig,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    with_new_profile(path,org,config,RestartProfile::Ordinary,f)
}
pub fn with_new_used_head<R,F>(path:&Path,org:Organism,config:ResourceOwnerConfig,
    expected:ExpectedBinding,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    with_new_profile(path,org,config,RestartProfile::UsedHead(expected),f)
}
fn with_new_profile<R,F>(path:&Path,mut org:Organism,config:ResourceOwnerConfig,
    restart_profile:RestartProfile,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    profile()?;
    // Validate the trusted head contract before creating a store namespace.
    match &restart_profile {
        RestartProfile::Ordinary if org.field_decoder.is_some()=>return Err("ordinary joint profile refuses used head".into()),
        RestartProfile::UsedHead(expected)=>{HeadSidecar::capture(&org,expected,[0;32]).map_err(fail)?;},
        _=>{},
    }
    let mut lease=Lease::bootstrap(path,config.binding_id,b"NREST1_BOOTSTRAP_PENDING").map_err(fail)?;
    let h=lease.head();let transaction=h.last_operation.checked_add(1).ok_or("store transaction overflow")?;
    lease.begin(h.revision,transaction).map_err(fail)?;
    let inner=NativePaidOwner::attach_existing(&mut org,config).map_err(fail)?;
    let mut owner=FencedOwner {inner,lease,epoch:1,poisoned:true,restart_profile};
    owner.publish(transaction)?;
    f(&mut owner)
}

/// Planned complete-boundary handoff. Locked/dirty namespaces refuse before
/// decoding or issuing active state. Each successful reopen publishes a new
/// fencing epoch before exposing any action method to the callback.
pub fn with_existing<R,F>(path:&Path,world:[u8;32],f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    with_existing_profile(path,world,RestartProfile::Ordinary,f)
}
pub fn with_existing_used_head<R,F>(path:&Path,world:[u8;32],expected:ExpectedBinding,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    with_existing_profile(path,world,RestartProfile::UsedHead(expected),f)
}
fn with_existing_profile<R,F>(path:&Path,world:[u8;32],restart_profile:RestartProfile,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    profile()?;
    let mut lease=Lease::open_existing(path,world).map_err(fail)?;
    let bytes=lease.payload().map_err(fail)?;
    let prepared=decode_admitted_profile(&bytes,lease.head(),false,&restart_profile)?;
    with_prepared(lease,prepared,f)
}
fn with_prepared<R,F>(lease:Lease,prepared:Prepared,f:F)->Result<R,String>
where F:for<'a> FnOnce(&mut FencedOwner<'a>)->Result<R,String> {
    let Prepared {mut org,history,records,epoch,completed,restart_profile}=prepared;
    if completed {return Err("unsettled completed DTO cannot issue native authority".into());}
    validation::validate_records(&records,&history,&org)?;
    let epoch=epoch.checked_add(1).ok_or("fencing epoch overflow")?;
    let factor_bytes=history.factor_bytes().map_err(fail)?;
    let permit=ResumePermit {lease:&lease,head:lease.head(),owner:records.owner,
        world:records.world,custody:records.custody,
        factors:[digest(&factor_bytes[0]),digest(&factor_bytes[1])]};
    let restored=validation::restore_records(records,&history,org.metabolism.atp_max.to_bits(),&permit)?;
    let (config,controller,provider,factor,initial_factor)=history.into_native_parts(&org,&permit).map_err(fail)?;
    org.active_inference.as_mut().ok_or("missing AIF at install")?.resource_factor=Some(factor);
    let session=ResourceOwnerSession {owner:&mut org,config,controller,provider,initial_factor,
        retired:false,frozen_controls:restored.frozen_controls};
    session.validate_quiescent().map_err(fail)?;
    let inner=NativePaidOwner {session,owner:restored.owner,world:restored.world,custody:restored.custody,
        endpoint:restored.endpoint,damaged:restored.damaged,repairs:restored.repairs,
        operations:restored.operations,pending:None,operation_limit:restored.operation_limit,
        owned_repair_choice:restored.owned_repair_choice};
    inner.quiescent().map_err(fail)?;
    drop(permit);
    let mut owner=FencedOwner {inner,lease,epoch,poisoned:false,restart_profile};
    let transaction=owner.begin()?;owner.publish(transaction)?;
    f(&mut owner)
}

impl FencedOwner<'_> {
    pub fn used_head_witness(&self)->Result<Value,String> {
        let expected=match &self.restart_profile {RestartProfile::UsedHead(e)=>e,
            RestartProfile::Ordinary=>return Err("used head witness requires explicit profile".into())};
        #[cfg(feature="native-local-settlement-v1")]
        let bytes=if self.inner.pending.is_some(){settlement::completed_bytes(self)?}
            else{encode_profile(&self.inner,self.epoch,&self.restart_profile)?};
        #[cfg(not(feature="native-local-settlement-v1"))]
        let bytes=encode_profile(&self.inner,self.epoch,&self.restart_profile)?;
        let envelope:Envelope=ciborium::from_reader(bytes.as_slice()).map_err(fail)?;
        envelope.used_head.as_ref().ok_or("used head sidecar required")?
            .witness(self.inner.session.owner,expected,envelope.owner_sha256).map_err(fail)
    }
}

impl FencedOwner<'_> {
    /// Bounded read-only decoder probes; no field forward, fit or native call.
    pub fn used_head_outputs(&self,probes:&[Array1<f32>])->Result<Value,String> {
        let expected=match &self.restart_profile {RestartProfile::UsedHead(e)=>e,
            RestartProfile::Ordinary=>return Err("used head outputs require explicit profile".into())};
        let mut value=used_head_outputs_for_org(self.inner.session.owner,expected,probes)?;
        value["binding"]=self.used_head_witness()?;
        Ok(value)
    }
}
fn used_head_outputs_for_org(org:&Organism,expected:&ExpectedBinding,probes:&[Array1<f32>])->Result<Value,String> {
        crate::lifecycle::restart::export_used_head(org,expected)?;
        let sidecar=HeadSidecar::capture(org,expected,[0;32]).map_err(fail)?;
        let binding=sidecar.witness(org,expected,[0;32]).map_err(fail)?;
        let head=org.field_decoder.as_ref().ok_or("used head absent")?;
        if probes.is_empty() || probes.len()>8 || head.readout_dim>8192
            || probes.iter().any(|p|p.len()!=head.readout_dim || p.iter().any(|x|!x.is_finite())) {
            return Err("used head probes must be 1..8 finite exact-dimension vectors".into());
        }
        let bits=|a:&Array1<f32>|a.iter().map(|x|x.to_bits()).collect::<Vec<_>>();
        let mut outputs=Vec::with_capacity(probes.len());
        for probe in probes {
            let raw=head.p.dot(probe);
            let q=head.project(probe);
            let scores=head.decode_primitives(&q,head.vocab.primitives.nrows());
            let top8=head.decode_primitives(&q,8);
            let (primitives,coherence)=head.decode_phrase(probe,8,4);
            let text=crate::field_decoder::FieldDecoder::realize_ru(&primitives);
            outputs.push(json!({"input_bits":bits(probe),"raw_q_bits":bits(&raw),
                "normalized_q_bits":bits(&q),"scores":scores.iter().map(|(i,s)|json!([i,s.to_bits()])).collect::<Vec<_>>(),
                "top8":top8.iter().map(|(i,s)|json!([i,s.to_bits()])).collect::<Vec<_>>(),
                "primitives":primitives.iter().map(|p|format!("{p:?}")).collect::<Vec<_>>(),
                "coherence_bits":coherence.to_bits(),"text":text}));
        }
        Ok(json!({"binding":binding,"p_bits":head.p.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "vocabulary_primitives_bits":head.vocab.primitives.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "vocabulary_cleanup_bits":head.vocab.cleanup.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            "outputs":outputs}))
}
