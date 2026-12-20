// NTHLIVE1: a concrete owner-approved continuation, not a grant of new energy or a new world.
const THINK_APPROVAL:&str="/nonexistent/polaris-fixtures/20261115/native_think_runtime1_001/OWNER_APPROVAL.json";
const THINK_ENTRY_PREFIX:&[u8]=b"NTHLIVE1 entry ";
const RETENTION_APPROVAL:&str="/nonexistent/polaris-fixtures/20261115/native_retention1_001/OWNER_APPROVAL.json";
const RETENTION_ENTRY_PREFIX:&[u8]=b"NTHRET1 entry ";
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct ThinkingWindow {
    schema:String,identity:[u8;32],source_cycle:usize,source_epoch:u64,source_revision:u64,source_operation:u64,
    source_payload:[u8;32],source_body:[u8;32],source_history:[u8;32],source_graph:String,prior_continuation:String,
    through:usize,fee_half:u32,atoms:u64,external_atp:u32,new_births:u32,
    executable:[u8;32],decision_id:String,approved:bool,
    #[serde(default,skip_serializing_if="Option::is_none")]
    prior_thinking_sha:Option<String>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    prior_window_sha:Option<String>,
}
impl ThinkingWindow {
    fn mode(&self)->Option<native_think::WorkMode>{
        if self.schema=="nthret1-window-v1" {Some(native_think::WorkMode::StopOnRetentionV1)}else{None}
    }
    fn validate(&self,ctx:&Ctx)->Result<(),String>{
        require(ctx.kind=="astra1" && self.identity==ctx.identity(),"Think window owner")?;
        match self.schema.as_str() {
            "nthlive1-window-v1"=>require(self.source_cycle==432 && self.through==434 && self.atoms==3
                && self.prior_thinking_sha.is_none() && self.prior_window_sha.is_none(),"legacy Think scope")?,
            "nthret1-window-v1"=>{
                require(self.source_cycle==434 && self.through==436 && self.atoms==8000 && self.source_epoch==12
                    && self.source_revision==447 && self.source_operation==447,"retention window scope")?;
                unhex(self.prior_thinking_sha.as_deref().ok_or("missing archived Think")?)?;
                unhex(self.prior_window_sha.as_deref().ok_or("missing archived window")?)?;
            },
            _=>return Err("Think window schema".into()),
        }
        require(self.fee_half==1
            && self.external_atp==0 && self.new_births==0 && self.source_epoch>0,"Think window fixed scope")?;
        require(self.executable!=[0;32] && self.approved && !self.decision_id.is_empty() && self.decision_id.len()<=128
            && self.decision_id.bytes().all(|c|c.is_ascii_alphanumeric()||b"-_.:".contains(&c)),"Think window not approved")?;
        unhex(&self.source_graph)?;unhex(&self.prior_continuation)?;Ok(())
    }
    fn hash(&self)->Result<String,String>{Ok(hex(&digest(&self2_work::cbor(self)?)))}
    fn request(&self)->Result<Vec<u8>,String>{
        let mut b=if self.mode().is_some(){RETENTION_ENTRY_PREFIX.to_vec()}else{THINK_ENTRY_PREFIX.to_vec()};
        b.extend(serde_json::to_vec(self).map_err(|e|e.to_string())?);
        require(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"Think entry size")?;Ok(b)
    }
    fn require_executable(&self)->Result<(),String>{require(self.executable==executable_digest()?,"unapproved Think executable")}

    // The actual predecessor payload remains the archive. No copied authority or reset accounting.
    fn check_prior(&self,before:&Image)->Result<(),String>{
        let old=before.thinking_window_v1.as_ref().ok_or("missing prior window")?;
        let s=before.thinking_v1.as_ref().ok_or("missing prior thought")?;
        require(old.schema=="nthlive1-window-v1" && old.through==self.source_cycle
            && Some(old.hash()?)==self.prior_window_sha
            && Some(hex(&digest(&self2_work::cbor(s)?)))==self.prior_thinking_sha,
            "archived thought/window hash")?;
        require(s.job.pending().is_none() && s.job.reserved==s.job.limit && s.job.limit==3
            && s.job.work.total()==3 && s.paid_fee_half==1 && s.job.retained().is_none(),
            "prior job must be settled and exhausted; no refunds")
    }
    fn archived_image(&self,ctx:&Ctx)->Result<Option<Image>,String>{
        if self.mode().is_none(){return Ok(None);}
        let p=ctx.store().join("payloads").join(format!("r{}_o{}_{}.payload",self.source_revision,self.source_operation,hex(&self.source_payload)));
        let b=read(&p,MAX_PAYLOAD_BYTES)?;
        require(digest(&b)==self.source_payload,"archived payload hash")?;
        wire::bounded_cbor(&b)?;
        let raw:Image=ciborium::from_reader(b.as_slice()).map_err(|e|e.to_string())?;
        require(raw.thinking_window_v1.as_ref().map(|w|w.schema.as_str())==Some("nthlive1-window-v1"),
            "archive must be nonrecursive legacy window")?;
        let before=Image::decode(ctx,&b)?;
        require(before.cycle==self.source_cycle && before.generation==self.source_epoch
            && before.body_sha256==self.source_body && before.history_sha256==self.source_history,
            "archive source anchor")?;
        let event:Value=serde_json::from_slice(&before.event_bytes(ctx,before.cycle)?).map_err(|e|e.to_string())?;
        require(event["graph_checkpoint"]["sha256"]==self.source_graph,"archive Graph source")?;
        self.check_prior(&before)?;Ok(Some(before))
    }
}
fn thinking_from_request(b:&[u8])->Result<Option<ThinkingWindow>,String>{
    let Some(raw)=b.strip_prefix(THINK_ENTRY_PREFIX).or_else(||b.strip_prefix(RETENTION_ENTRY_PREFIX)) else{return Ok(None)};
    require(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"Think entry size")?;
    let w:ThinkingWindow=serde_json::from_slice(raw).map_err(|e|e.to_string())?;
    require(w.request()?==b,"noncanonical Think entry")?;Ok(Some(w))
}
fn validate_thinking_source(ctx:&Ctx,before:&Image,w:&ThinkingWindow)->Result<(),String>{
    w.validate(ctx)?;
    if w.mode().is_some(){w.check_prior(before)?;}else{
        require(before.thinking_window_v1.is_none() && before.thinking_v1.is_none(),"legacy Think repeat")?;
    }
    require(before.cycle==w.source_cycle
        && before.generation==w.source_epoch && before.body_sha256==w.source_body
        && before.history_sha256==w.source_history && digest(&before.encode()?)==w.source_payload,
        "Think entry source/repeat")?;
    let c=before.continuation_v1.as_ref().ok_or("Think requires old continuation")?;
    require((w.mode().is_some() || c.through==w.source_cycle) && c.hash()?==w.prior_continuation
        && before.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),"Think prior continuation/profile")?;
    let old:Value=serde_json::from_slice(&before.event_bytes(ctx,before.cycle)?).map_err(|e|e.to_string())?;
    require(old["graph_checkpoint"]["sha256"]==w.source_graph,"Think source Graph")
}
fn validate_thinking_head(ctx:&Ctx,before:&Image,h:native_restart_authority_v1::Head,w:&ThinkingWindow)->Result<(),String>{
    validate_thinking_source(ctx,before,w)?;
    require(h.world==w.identity && h.pending_operation.is_none() && h.revision==w.source_revision
        && h.last_operation==w.source_operation && h.payload_sha256==w.source_payload
        && h.payload_size==before.encode()?.len() as u64,"Think entry HEAD")
}
fn thinking_entered(ctx:&Ctx,before:&Image,w:&ThinkingWindow)->Result<Image,String>{
    validate_thinking_source(ctx,before,w)?;
    let mut n=entered_image(ctx,before)?;
    let old=before.event_bytes(ctx,before.cycle)?;
    let v:Value=serde_json::from_slice(&old).map_err(|e|e.to_string())?;
    let g=load_graph_checkpoint(ctx,&v)?;
    let binding=self2_work::cursor::Binding{identity:ctx.identity(),epoch:n.generation,
        operation:w.source_operation.checked_add(1).ok_or("Think entry operation overflow")?,
        index:ctx.index(),for_cycle:before.cycle+1,generation3:ctx.is_heir(),
        source_event:hex(&before.history_sha256),source_body:hex(&before.body_sha256),source_graph:w.source_graph.clone(),
        previous_history:v["previous_sha256"].as_str().ok_or("Think predecessor history")?.into(),
        endpoint_sha:hex(&digest(&serde_json::to_vec(&n.endpoint).map_err(|e|e.to_string())?))};
    let ep:port::Endpoint=self2_work::decode(&self2_work::cbor(&n.endpoint)?)?;
    let cursor=self2_work::cursor::Cursor::new(g,ep,binding.clone())?;
    let job=self2_work::job::Job::new(binding,cursor.encode()?,w.atoms)?;
    n.thinking_v1=Some(native_think::State::new(job,native_think::Terms{fee_half:w.fee_half,max_atoms_per_interval:w.atoms})?);
    n.thinking_window_v1=Some(w.clone());n.validate_thinking()?;n.validate_think_window(ctx)?;n.validate_continuation(ctx)?;
    Ok(n)
}
impl Image {
    fn validate_think_window(&self,ctx:&Ctx)->Result<(),String>{
        match (&self.thinking_window_v1,&self.thinking_v1) {
            (None,None)=>Ok(()),
            (Some(w),Some(s))=>{
                w.validate(ctx)?;
                let c=self.continuation_v1.as_ref().ok_or("Think lost prior continuation")?;
                if w.mode().is_some(){
                    let archive=w.archived_image(ctx)?.ok_or("archive")?;
                    require(archive.continuation_v1.as_ref()==self.continuation_v1.as_ref(),"changed prior continuation")?;
                }else{require(s.job.retained().is_none(),"legacy window cannot contain Retained")?;}
                require(c.hash()?==w.prior_continuation && (w.mode().is_some() || c.through==w.source_cycle)
                    && self.cycle>=w.source_cycle && (self.cycle<=w.through || self.cenv_v1.is_some()) && self.generation>w.source_epoch,
                    "Think window lineage/time/epoch")?;
                require(s.terms.fee_half==w.fee_half && s.terms.max_atoms_per_interval==w.atoms
                    && s.job.limit==w.atoms && s.job.binding().source_event==hex(&w.source_history)
                    && s.job.binding().source_body==hex(&w.source_body) && s.job.binding().source_graph==w.source_graph
                    && Some(s.job.binding().epoch)==w.source_epoch.checked_add(1)
                    && Some(s.job.binding().operation)==w.source_operation.checked_add(1),
                    "Think job/window terms/source")?;
                if self.cycle==w.source_cycle {require(self.body_sha256==w.source_body && self.history_sha256==w.source_history
                    && s.job.attempts.is_empty() && s.job.work.total()==0,"Think entry changed body/history/work")?;}
                Ok(())
            },
            _=>Err("Think state/window must be present together".into()),
        }
    }
    fn check_think_dispatch(&self,think:bool)->Result<(),String>{
        if self.cenv_v1.is_some(){
            cenv_require_retained_think(self)?;
            return require(!think,"CENV1 new Think is HOLD");
        }
        if let Some(w)=&self.thinking_window_v1 {
            let s=self.thinking_v1.as_ref().ok_or("Think state")?;
            if self.cycle==w.source_cycle {
                if w.mode().is_some(){require(s.job.restore_cursor()?.retention_proof()?.is_none(),"retain before any new paid interval")?;}
                require(think && s.job.attempts.is_empty(),"qualification requires first paid Think")
            }else{
                require(self.cycle==w.source_cycle+1 && !think && s.job.pending().is_none()
                    && s.job.attempts.len()==1,"qualification requires settled Think before ordinary continuation")
            }
        }else{require(!think,"Think not opted in")}
    }
}
fn thinking_proposal(ctx:&Ctx,before:&Image,h:native_restart_authority_v1::Head,binary:[u8;32])->Result<ThinkingWindow,String>{
    require(ctx.kind=="astra1" && before.cycle==432 && before.thinking_v1.is_none() && before.thinking_window_v1.is_none(),"Think proposal source")?;
    let old:Value=serde_json::from_slice(&before.event_bytes(ctx,432)?).map_err(|e|e.to_string())?;
    let c=before.continuation_v1.as_ref().ok_or("previous continuation")?;
    Ok(ThinkingWindow{schema:"nthlive1-window-v1".into(),identity:ctx.identity(),source_cycle:432,source_epoch:before.generation,
        source_revision:h.revision,source_operation:h.last_operation,source_payload:h.payload_sha256,
        source_body:before.body_sha256,source_history:before.history_sha256,
        source_graph:old["graph_checkpoint"]["sha256"].as_str().ok_or("source Graph")?.into(),prior_continuation:c.hash()?,
        through:434,fee_half:1,atoms:3,external_atp:0,new_births:0,executable:binary,decision_id:String::new(),approved:false,
        prior_thinking_sha:None,prior_window_sha:None})
}
fn retention_proposal(ctx:&Ctx,before:&Image,h:native_restart_authority_v1::Head,binary:[u8;32])->Result<ThinkingWindow,String>{
    require(ctx.kind=="astra1" && before.cycle==434 && before.generation==12 && h.revision==447
        && h.last_operation==447 && h.pending_operation.is_none(),"retention proposal requires current434")?;
    let prior=before.thinking_v1.as_ref().ok_or("old thought")?;
    let old_window=before.thinking_window_v1.as_ref().ok_or("old window")?;
    let old:Value=serde_json::from_slice(&before.event_bytes(ctx,434)?).map_err(|e|e.to_string())?;
    let w=ThinkingWindow{schema:"nthret1-window-v1".into(),identity:ctx.identity(),source_cycle:434,
        source_epoch:before.generation,source_revision:h.revision,source_operation:h.last_operation,
        source_payload:h.payload_sha256,source_body:before.body_sha256,source_history:before.history_sha256,
        source_graph:old["graph_checkpoint"]["sha256"].as_str().ok_or("source graph")?.into(),
        prior_continuation:before.continuation_v1.as_ref().ok_or("prior continuation")?.hash()?,
        through:436,fee_half:1,atoms:8000,external_atp:0,new_births:0,executable:binary,decision_id:String::new(),approved:false,
        prior_thinking_sha:Some(hex(&digest(&self2_work::cbor(prior)?))),prior_window_sha:Some(old_window.hash()?)};
    w.check_prior(before)?;Ok(w)
}
fn thinking_plan(ctx:&Ctx)->Result<Value,String>{
    let r=Resident::load(ctx)?;let h=r.lease.as_ref().ok_or("lease")?.head();
    Ok(json!({"status":"NOT_AUTHORIZED","proposal":thinking_proposal(ctx,&r.image,h,executable_digest()?)?,
        "native_calls":0,"new_births":0,"scope":"one paid Think, one bounded work attempt, one ordinary step; no recommendation application"}))
}
impl Resident {
    fn enter_thinking(&mut self,ctx:&Ctx,crash:&Crash)->Result<Value,String>{
        let approval=if self.image.cycle==434 {RETENTION_APPROVAL}else{THINK_APPROVAL};
        let w:ThinkingWindow=serde_json::from_slice(&read(Path::new(approval),16384)?).map_err(|e|e.to_string())?;
        let h=self.lease.as_ref().ok_or("lease")?.head();
        validate_thinking_head(ctx,&self.image,h,&w)?;w.require_executable()?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead && s.glife.t()==w.source_cycle && s.owner.stakes_cycle_guard.is_owned_ready(),"Think entry living state")?;
        checkpoint_body::admission(&s.owner)?;let _=self.incoming_receipt(ctx)?;
        let before=self.summary(ctx)?;let next=thinking_entered(ctx,&self.image,&w)?;
        let request=w.request()?;let payload=next.encode()?;let epoch=next.generation;
        let lease=self.lease()?;let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,epoch,&request).map_err(|e|e.to_string())?;
        crash_at(crash,w.source_cycle,"enter_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,w.source_cycle,"enter_after_prepare")?;
        let result=json!({"status":"THINK_WINDOW_ENTERED","before":before,"after":self.summary(ctx)?,
            "native_calls":0,"new_births":0,"external_atp":0,"context_sha256":w.hash()?});
        json_new(&ctx.root.join(format!("entry_{:08}.json",self.image.generation)),&result)?;Ok(result)
    }
}
