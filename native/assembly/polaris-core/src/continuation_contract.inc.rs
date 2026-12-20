// LIFECONT1: an operator-approved window for the existing owner; no fresh funds or world.
const CONTINUATION_SCHEMA:&str="lifecont1-window-v1";
const CONTINUATION_REQUEST:&[u8]=b"LIFECONT1 entry ";
const CONTINUATION_APPROVAL:&str="/nonexistent/polaris-fixtures/20261114/lifecont1_003/OWNER_APPROVAL.json";
include!("continuation_type.inc.rs");
impl Continuation {
    fn validate(&self,ctx:&Ctx)->Result<(),String>{
        require(ctx.kind=="astra1" && self.schema==CONTINUATION_SCHEMA && self.identity==ctx.identity(),"continuation owner/schema")?;
        require(self.source_cycle==400 && self.through==432 && self.clock==temporal::ClockPolicy::Rolling399After400{}
            && self.external_atp==0 && self.new_births==0,"continuation scope")?;
        require(self.approved && !self.decision_id.is_empty() && self.decision_id.len()<=128
            && self.decision_id.bytes().all(|c|c.is_ascii_alphanumeric() || b"-_.:".contains(&c))
            && self.executable_sha256!=[0;32],"continuation not approved")?;
        Ok(())
    }
    fn hash(&self)->Result<String,String>{Ok(hex(&digest(&serde_json::to_vec(self).map_err(|e|e.to_string())?)))}
    fn request(&self)->Result<Vec<u8>,String>{
        let mut b=CONTINUATION_REQUEST.to_vec();b.extend(serde_json::to_vec(self).map_err(|e|e.to_string())?);Ok(b)
    }
}
fn continuation_from_request(request:&[u8])->Result<Option<Continuation>,String>{
    if let Some(raw)=request.strip_prefix(CONTINUATION_REQUEST){
        let c:Continuation=serde_json::from_slice(raw).map_err(|e|e.to_string())?;
        require(c.request()?==request,"noncanonical continuation request")?;Ok(Some(c))
    }else{Ok(None)}
}
fn executable_digest()->Result<[u8;32],String>{
    let p=std::env::current_exe().map_err(|e|e.to_string())?;
    Ok(digest(&read(&p,128*1024*1024)?))
}
fn require_executable(c:&Continuation)->Result<(),String>{
    require(c.executable_sha256==executable_digest()?,"unapproved continuation executable")
}
fn validate_continuation_head(ctx:&Ctx,before:&Image,head:native_restart_authority_v1::Head,c:&Continuation)->Result<(),String>{
    c.validate(ctx)?;
    require(before.continuation_v1.is_none() && before.cycle==c.source_cycle && before.generation==c.source_epoch
        && before.body_sha256==c.source_body_sha256 && before.history_sha256==c.source_history_sha256
        && digest(&before.encode()?)==c.source_payload_sha256,"continuation source image conflict/repeat")?;
    require(head.world==c.identity && head.pending_operation.is_none() && head.revision==c.source_revision
        && head.last_operation==c.source_operation && head.payload_sha256==c.source_payload_sha256
        && head.payload_size==before.encode()?.len() as u64,"continuation HEAD conflict")?;
    require(before.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),"continuation requires receipt-first profile")
}
fn continuation_entered(ctx:&Ctx,before:&Image,c:&Continuation)->Result<Image,String>{
    c.validate(ctx)?;
    require(before.continuation_v1.is_none() && before.cycle==c.source_cycle && before.generation==c.source_epoch
        && before.body_sha256==c.source_body_sha256 && before.history_sha256==c.source_history_sha256
        && digest(&before.encode()?)==c.source_payload_sha256,"continuation source image conflict/repeat")?;
    let mut next=entered_image(ctx,before)?;
    next.continuation_v1=Some(c.clone());
    next.validate_continuation(ctx)?;Ok(next)
}
impl Image {
    fn authorized_end(&self)->usize{
        self.cenv_v1.as_ref().map_or_else(||self.thinking_window_v1.as_ref().map_or_else(
            ||self.continuation_v1.as_ref().map_or(400,|c|c.through),|w|w.through),|c|c.through)
    }
    fn clock(&self)->Option<temporal::ClockPolicy>{self.continuation_v1.as_ref().map(|c|c.clock)}
    fn validate_continuation(&self,ctx:&Ctx)->Result<(),String>{
        if let Some(c)=&self.continuation_v1 {
            c.validate(ctx)?;
            require(self.cycle>=c.source_cycle && self.cycle<=self.authorized_end() && self.generation>c.source_epoch
                && self.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE),"continuation image clock/epoch")?;
            if self.cycle==c.source_cycle {
                require(self.body_sha256==c.source_body_sha256 && self.history_sha256==c.source_history_sha256,"entry changed body/history")?;
            }
        }else{require(self.cycle<=400,"missing continuation context after400")?;}
        Ok(())
    }
    fn check_graph_context(&self,g:&graph::GraphLife)->Result<(),String>{
        let expected=if self.cycle<=400 {None}else{self.clock()};
        require(g.clock_profile()==expected,"graph/Image continuation conflict")?;
        g.horizon_for(self.clock())?;
        g.check_environment_context(self.cenv_environment())
    }
    fn check_executable(&self)->Result<(),String>{
        if let Some(c)=&self.cenv_v1 {return c.require_executable();}
        if let Some(w)=&self.thinking_window_v1 {return w.require_executable();}
        require(self.thinking_v1.is_none(),"Think state without authorized window")?;
        if let Some(c)=&self.continuation_v1 {require_executable(c)?;} Ok(())
    }
    fn check_run(&self,expected:usize,count:usize,dead:bool)->Result<(),String>{
        let cv=|x|u32::try_from(x).map_err(|_|"native run value exceeds u32".to_string());
        temporal::check_run_bounds(cv(self.cycle)?,cv(expected)?,cv(count)?,dead,cv(self.authorized_end())?).map_err(str::to_string)
    }
    fn continuation_event(&self,event:&mut Value)->Result<(),String>{
        if let Some(c)=&self.continuation_v1 {event["continuation_v1"]=json!({"context_sha256":c.hash()?,"clock":c.clock});}
        if let Some(w)=&self.thinking_window_v1 {event["thinking_window_v1"]=json!({"context_sha256":w.hash()?,"purpose":"qualified_paid_think"});}
        if let Some(c)=&self.cenv_v1 {event["cenv_context_v1"]=json!({"context_sha256":c.hash()?,"activation_id":c.environment.activation_id});}
        Ok(())
    }
    fn check_event_context(&self,event:&Value)->Result<(),String>{
        let mut expected=json!({});self.continuation_event(&mut expected)?;
        require(event["continuation_v1"]==expected["continuation_v1"] && event["thinking_window_v1"]==expected["thinking_window_v1"]
            && event["cenv_context_v1"]==expected["cenv_context_v1"],"event continuation binding")?;
        match &self.cenv_v1 {
            Some(c)=>{
                let t:graph::EnvironmentTransition=serde_json::from_value(event["environment_v1"].clone()).map_err(|e|e.to_string())?;
                require(t.activation_id==c.environment.activation_id && t.cycle==self.cycle+1
                    && t.draw_index==(self.cycle-c.source_cycle) as u64,"event environment sequence")?;
                require(event["execution_v1"]["think_v1"].is_null() && event["think_plan_v1"].is_null(),"CENV1 Think is HOLD")
            },
            None=>require(event["environment_v1"].is_null(),"environment without CENV1 context"),
        }
    }
}
fn continuation_plan(ctx:&Ctx)->Result<Value,String>{
    let r=Resident::load(ctx)?;
    let h=r.lease.as_ref().ok_or("lease")?.head();
    let c=continuation_proposal(ctx,&r.image,h,executable_digest()?)?;
    Ok(json!({"status":"NOT_AUTHORIZED","proposal":c,"native_calls":0,"new_births":0,
        "required":"owner decision for this executable and exact saved anchor; no file created by plan"}))
}
fn continuation_proposal(ctx:&Ctx,before:&Image,h:native_restart_authority_v1::Head,binary:[u8;32])->Result<Continuation,String>{
    require(ctx.kind=="astra1" && before.cycle==400 && before.continuation_v1.is_none(),"proposal requires original400")?;
    Ok(Continuation{schema:CONTINUATION_SCHEMA.into(),identity:ctx.identity(),source_cycle:before.cycle,
        source_epoch:before.generation,source_revision:h.revision,source_operation:h.last_operation,
        source_payload_sha256:h.payload_sha256,source_body_sha256:before.body_sha256,source_history_sha256:before.history_sha256,
        through:432,clock:temporal::ClockPolicy::Rolling399After400{},external_atp:0,new_births:0,
        executable_sha256:binary,decision_id:String::new(),approved:false})
}
impl Resident {
    fn enter_continuation(&mut self,ctx:&Ctx,crash:&Crash)->Result<Value,String>{
        let c:Continuation=serde_json::from_slice(&read(Path::new(CONTINUATION_APPROVAL),16384)?).map_err(|e|e.to_string())?;
        let h=self.lease.as_ref().ok_or("lease consumed")?.head();
        validate_continuation_head(ctx,&self.image,h,&c)?;
        require_executable(&c)?;
        let s=self.state.as_ref().ok_or("state")?;
        require(!s.dead && s.glife.t()==400 && s.glife.clock_profile().is_none(),"continuation living state")?;
        // The source receipt remains exactly the old full state. No learning here.
        let _=self.incoming_receipt(ctx)?;
        let before=self.summary(ctx)?;
        let request=c.request()?;
        let next=continuation_entered(ctx,&self.image,&c)?;
        let payload=next.encode()?;let generation=next.generation;
        let lease=self.lease()?;
        let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,generation,&request).map_err(|e|e.to_string())?;
        crash_at(crash,400,"enter_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,400,"enter_after_prepare")?;
        let result=json!({"status":"CONTINUATION_ENTERED","before":before,"after":self.summary(ctx)?,
            "native_calls":0,"new_births":0,"external_atp":0,"context_sha256":c.hash()?});
        json_new(&ctx.root.join(format!("entry_{:08}.json",self.image.generation)),&result)?;Ok(result)
    }
}
// Check the durable pending request before recovery can mutate HEAD or retry a step.
fn continuation_recovery_guard(ctx:&Ctx,tx:u64)->Result<(),String>{
    let inspect=native_restart_authority_v1::inspect_invocation(&ctx.store(),ctx.authority_identity(),tx).map_err(|e|e.to_string())?;
    let i=inspect.invocation.ok_or("pending invocation missing")?;
    let h=i.before;
    let p=ctx.store().join("payloads").join(format!("r{}_o{}_{}.payload",h.revision,h.last_operation,hex(&h.payload_sha256)));
    let b=read(&p,MAX_PAYLOAD_BYTES)?;
    require(digest(&b)==h.payload_sha256 && b.len() as u64==h.payload_size,"pending source payload")?;
    let before=Image::decode(ctx,&b)?;
    if let Some(c)=cenv_from_request(&i.request)? {
        require(i.native_operation==0,"CENV1 entry operation")?;
        validate_cenv_head(ctx,&before,h,&c)?;c.require_executable()?;return Ok(());
    }
    if let Some(w)=thinking_from_request(&i.request)? {
        require(i.native_operation==0,"Think entry operation")?;
        validate_thinking_head(ctx,&before,h,&w)?;w.require_executable()?;return Ok(());
    }
    before.check_executable()?;
    if let Some(c)=continuation_from_request(&i.request)? {
        require(i.native_operation==0,"continuation entry operation")?;
        validate_continuation_head(ctx,&before,h,&c)?;require_executable(&c)?;
    }
    Ok(())
}
