// CENV1: explicit operator context. Data, entitlement and entropy have separate provenance.
const CENV_REQUEST: &[u8] = b"CENV1 entry ";
const CENV_SOURCE_BODY: &str = "b4ad8921c6bcddbc1f0709deedb410d1ef217ee5b0f6a6aede011dcae061ec1b";
const CENV_SOURCE_EVENT: &str = "b4974f42327eb658a9c5c7434e60115076546e3a11a14b793b4b2eae34f5db7b";
const CENV_SOURCE_PAYLOAD: &str = "1d5454fec955b32fe64f2ae414556339dbcffce3785888af7b0741efec0148b4";
const CENV_SOURCE_GRAPH: &str = "a2b9669052f44b6d11b15b4dabce0c044623d176492d572b866167af4e49c3d4";
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CenvEntropyRecord {
    purpose:graph::EnvironmentPurpose,
    schema:String,identity:String,source_cycle:usize,source_event_sha256:String,source_body_sha256:String,
    profile:String,probability_numerator:u32,probability_denominator:u32,nonce_hex:String,
    first_source_freeze_sha256:String,first_executable_sha256:String,
}
// Pure validation: no Lease, file writes, RNG construction or draws.
// The native context always passes Native, never a value supplied by the record.
fn cenv_decode_entropy_record(bytes:&[u8],environment:&graph::EnvironmentSpec,
    expected:graph::EnvironmentPurpose)->Result<CenvEntropyRecord,String>{
    require(!bytes.is_empty() && bytes.len()<=4096,"CENV1 entropy size")?;
    let e:CenvEntropyRecord=serde_json::from_slice(bytes).map_err(|x|x.to_string())?;
    require(e.schema=="polaris-cenv1-entropy-v2" && e.purpose==expected,"CENV1 entropy purpose/schema")?;
    environment.validate_purpose(expected)?;
    require(e.identity==environment.identity && e.source_cycle==environment.anchor_cycle
        && e.source_event_sha256==environment.anchor_event_sha256
        && e.source_body_sha256==environment.anchor_body_sha256
        && e.profile==environment.profile && e.probability_numerator==environment.probability_numerator
        && e.probability_denominator==environment.probability_denominator
        && environment.entropy_record_sha256==hex(&digest(bytes)),"CENV1 immutable entropy binding")?;
    let _=unhex(&e.nonce_hex)?;
    require(unhex(&e.first_source_freeze_sha256)?!=[0;32] && unhex(&e.first_executable_sha256)?!=[0;32],
        "CENV1 first freeze provenance")?;
    Ok(e)
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CenvContext {
    schema:String,identity:[u8;32],source_cycle:usize,source_epoch:u64,source_revision:u64,source_operation:u64,
    source_payload_sha256:[u8;32],source_body_sha256:[u8;32],source_history_sha256:[u8;32],source_graph_sha256:[u8;32],
    environment:graph::EnvironmentSpec,entropy_record_bytes:Vec<u8>,through:usize,
    executable_sha256:[u8;32],qualification_sha256:[u8;32],decision_id:String,approved:bool,
    new_births:u32,external_atp:u32,disk_step_cap_bytes:u64,missing_result_recompute_limit:u32,
}
impl CenvContext {
    fn validate(&self,ctx:&Ctx)->Result<(),String>{
        require(ctx.kind=="astra1" && self.schema=="polaris-cenv1-context-v1" && self.identity==ctx.identity(),"CENV1 owner/schema")?;
        require(self.source_cycle==436 && self.source_epoch==16 && self.source_revision==ctx.cenv_source_revision() && self.source_operation==454
            && self.source_payload_sha256==unhex(CENV_SOURCE_PAYLOAD)? && self.source_body_sha256==unhex(CENV_SOURCE_BODY)?
            && self.source_history_sha256==unhex(CENV_SOURCE_EVENT)? && self.source_graph_sha256==unhex(CENV_SOURCE_GRAPH)?,"CENV1 pinned source")?;
        require(self.through==836 && self.new_births==0 && self.external_atp==0 && self.missing_result_recompute_limit==1,
            "CENV1 fixed window/tariff")?;
        require(self.approved && self.executable_sha256!=[0;32] && self.qualification_sha256!=[0;32]
            && !self.decision_id.is_empty() && self.decision_id.len()<=128
            && self.decision_id.bytes().all(|b|b.is_ascii_alphanumeric()||b"-_.:".contains(&b)),"CENV1 approval/qualification")?;
        let e=cenv_decode_entropy_record(&self.entropy_record_bytes,&self.environment,ctx.cenv_purpose())?;
        require(e.identity==hex(&self.identity) && e.source_cycle==436
            && e.source_event_sha256==CENV_SOURCE_EVENT && e.source_body_sha256==CENV_SOURCE_BODY
            && e.profile==graph::CENV_PROFILE && e.probability_numerator==1 && e.probability_denominator==200,
            "CENV1 entropy anchor/law")?;
        cenv_validate_storage_contract(self.disk_step_cap_bytes)?;
        Ok(())
    }
    fn hash(&self)->Result<String,String>{Ok(hex(&digest(&self2_work::cbor(self)?)))}
    fn require_executable(&self)->Result<(),String>{require(self.executable_sha256==executable_digest()?,"CENV1 unapproved executable")}
    fn request(&self)->Result<Vec<u8>,String>{let mut b=CENV_REQUEST.to_vec();b.extend(self2_work::cbor(self)?);
        require(b.len()<=32768,"CENV1 request cap")?;Ok(b)}
}
fn cenv_from_request(request:&[u8])->Result<Option<CenvContext>,String>{
    let Some(raw)=request.strip_prefix(CENV_REQUEST) else{return Ok(None)};
    require(raw.len()<=32768,"CENV1 entry request bound")?;
    let c:CenvContext=self2_work::decode(raw)?;
    require(c.request()?==request,"CENV1 canonical request")?;Ok(Some(c))
}
fn validate_cenv_head(ctx:&Ctx,before:&Image,head:native_restart_authority_v1::Head,c:&CenvContext)->Result<(),String>{
    c.validate(ctx)?;
    require(before.cenv_v1.is_none(),"CENV1 ALREADY_ENTERED")?;
    require(before.cycle==c.source_cycle && before.generation==c.source_epoch && head.pending_operation.is_none()
        && head.world==ctx.authority_identity() && head.revision==c.source_revision && head.last_operation==c.source_operation
        && head.payload_sha256==c.source_payload_sha256 && digest(&before.encode()?)==c.source_payload_sha256
        && head.payload_size==before.encode()?.len() as u64 && before.body_sha256==c.source_body_sha256
        && before.history_sha256==c.source_history_sha256,"CENV1 exact source HEAD/Image")?;
    require(before.endpoint.validate(c.identity,before.generation).is_ok() && before.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE)
        && before.continuation_v1.is_some(),"CENV1 endpoint/profile")?;
    cenv_require_retained_think(before)?;
    Ok(())
}
fn cenv_entered(ctx:&Ctx,before:&Image,c:&CenvContext)->Result<Image,String>{
    c.validate(ctx)?;
    require(before.cenv_v1.is_none() && before.cycle==c.source_cycle && before.generation==c.source_epoch
        && digest(&before.encode()?)==c.source_payload_sha256,"CENV1 entry source/repeat")?;
    let mut next=entered_image(ctx,before)?;
    next.cenv_v1=Some(c.clone());
    next.validate_cenv(ctx)?;
    Ok(next)
}
fn cenv_require_retained_think(image:&Image)->Result<(),String>{
    let w=image.thinking_window_v1.as_ref().ok_or("CENV1 lost historical Think window")?;
    let s=image.thinking_v1.as_ref().ok_or("CENV1 lost historical Think")?;
    require(w.schema=="nthret1-window-v1" && w.through==436 && s.job.pending().is_none()
        && s.job.retained().is_some() && s.job.work.total()==7236 && s.paid_fee_half==1
        && s.job.attempts.len()==1,"CENV1 requires unchanged settled NTHRET1")
}
impl Image {
    fn validate_cenv(&self,ctx:&Ctx)->Result<(),String>{
        if let Some(c)=&self.cenv_v1 {
            c.validate(ctx)?;
            require(self.cycle>=c.source_cycle && self.cycle<=c.through && self.generation>c.source_epoch
                && self.continuation_v1.is_some() && self.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),"CENV1 Image range/profile")?;
            cenv_require_retained_think(self)?;
            // Compare all retained bytes with the actual pinned predecessor, not only a work counter.
            let path=ctx.store().join("payloads").join(format!("r{}_o{}_{}.payload",c.source_revision,c.source_operation,hex(&c.source_payload_sha256)));
            let bytes=read(&path,MAX_PAYLOAD_BYTES)?;
            require(digest(&bytes)==c.source_payload_sha256,"CENV1 lost source payload archive")?;
            wire::bounded_cbor(&bytes)?;
            let source:Image=self2_work::decode(&bytes)?;
            require(source.cenv_v1.is_none() && source.cycle==436 && source.identity==self.identity
                && self2_work::cbor(&source.thinking_v1)?==self2_work::cbor(&self.thinking_v1)?
                && self2_work::cbor(&source.thinking_window_v1)?==self2_work::cbor(&self.thinking_window_v1)?
                && self2_work::cbor(&source.continuation_v1)?==self2_work::cbor(&self.continuation_v1)?
                && self2_work::cbor(&source.birth_graph_checkpoint_v1)?==self2_work::cbor(&self.birth_graph_checkpoint_v1)?,
                "CENV1 changed historical thought/window/continuation/birth graph")?;
            if self.cycle==436 {require(self.body_sha256==c.source_body_sha256 && self.history_sha256==c.source_history_sha256,"CENV1 Armed changed history/body")?;}
        }
        Ok(())
    }
    fn cenv_environment(&self)->Option<&graph::EnvironmentSpec>{self.cenv_v1.as_ref().map(|c|&c.environment)}
}
impl Resident {
    fn enter_cenv(&mut self,ctx:&Ctx,approval:&Path)->Result<Value,String>{
        let c:CenvContext=serde_json::from_slice(&read(approval,32768)?).map_err(|e|e.to_string())?;
        let h=self.lease.as_ref().ok_or("lease consumed")?.head();
        validate_cenv_head(ctx,&self.image,h,&c)?;c.require_executable()?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead && s.glife.t()==436 && !s.glife.has_environment(),"CENV1 living legacy source")?;
        s.glife.check_environment_context(Some(&c.environment))?;
        let (_,old,_) = self.incoming_receipt(ctx)?.ok_or("CENV1 source receipt")?;
        let e:Value=serde_json::from_slice(&old).map_err(|e|e.to_string())?;
        require(e["graph_checkpoint"]["sha256"]==hex(&c.source_graph_sha256),"CENV1 source graph pin")?;
        let disk=cenv_admit_entry(ctx,&c)?;
        let next=cenv_entered(ctx,&self.image,&c)?;
        let payload=next.encode()?;let request=c.request()?;let generation=next.generation;
        let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        cenv_reserve_authority_write(&request)?;
        let intent=self.lease()?.begin_invocation(h.revision,tx,0,generation,&request).map_err(|e|e.to_string())?;
        self.poisoned=true;
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),&None,436,"enter_after_prepare")?;
        self.poisoned=false;
        disk.finish()?;
        Ok(json!({"status":"CENV1_ARMED","cycle":436,"context_sha256":c.hash()?,"native_calls":0,
            "environment_draws":0,"new_births":0,"external_atp":0,
            "counter_source":"by_construction_not_instrumented"}))
    }
}
include!("cenv_contract_tests.inc.rs");
