// The durable Work request is written BEFORE Cursor::advance. READY decides Completed versus LOST.
const THINK_WORK_PREFIX:&[u8]=b"NTHLIVE1 work ";
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct ThinkWork {schema:String,before_image:[u8;32],epoch:u64,proposal:self2_work::job::Proposal,
    #[serde(default,skip_serializing_if="Option::is_none")]
    mode:Option<native_think::WorkMode>,
}
impl ThinkWork {
    fn new(before:&Image)->Result<Self,String>{
        require(before.cenv_v1.is_none(),"CENV1 new Think work is HOLD")?;
        let s=before.thinking_v1.as_ref().ok_or("work without Think state")?;
        let w=before.thinking_window_v1.as_ref().ok_or("work without window")?;
        require(before.cycle==w.source_cycle+1 && s.job.attempts.len()==1,"work outside paid qualification interval")?;
        let proposal=s.job.pending().ok_or("no queued paid work")?.proposal.clone();
        Ok(Self{schema:"nthlive1-work-v1".into(),before_image:digest(&before.encode()?),epoch:before.generation,proposal,mode:w.mode()})
    }
    fn bytes(&self)->Result<Vec<u8>,String>{
        let mut b=THINK_WORK_PREFIX.to_vec();b.extend(self2_work::cbor(self)?);
        require(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"work request size")?;Ok(b)
    }
    fn parse(b:&[u8])->Result<Option<Self>,String>{
        let Some(raw)=b.strip_prefix(THINK_WORK_PREFIX) else{return Ok(None)};
        require(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"work request size")?;
        let r:Self=self2_work::decode(raw)?;
        require(r.schema=="nthlive1-work-v1" && r.bytes()?==b,"work request canonical/schema")?;Ok(Some(r))
    }
    fn validate(&self,before:&Image)->Result<(),String>{require(Self::new(before)?.bytes()?==self.bytes()?,"work exact source/proposal/epoch")}
    fn settled(&self,before:&Image,output:Option<Vec<u8>>)->Result<Image,String>{
        self.validate(before)?;
        let s=before.thinking_v1.as_ref().ok_or("Think state")?;
        let mut r=native_think::Settlement::new(s,hex(&self.before_image),output)?;r.mode=self.mode.clone();
        require(r.proposal==self.proposal,"work proposal conflict")?;
        before.settled_thinking(&r)
    }
    fn validate_result(&self,before:&Image,after:&Image)->Result<(),String>{
        self.validate(before)?;
        let s=after.thinking_v1.as_ref().ok_or("work result state")?;
        let disposition=&s.job.attempts.last().ok_or("missing work result")?.disposition;
        let output=match disposition {
            self2_work::job::Disposition::Completed{..}=>Some(s.job.cursor.clone()),
            self2_work::job::Disposition::Lost{..}=>None,
            _=>return Err("work result still pending".into()),
        };
        require(self.settled(before,output)?.encode()?==after.encode()?,"work changed unrelated Image fields")
    }
}
impl Resident {
    fn work_thinking(&mut self,ctx:&Ctx,crash:&Crash)->Result<Value,String>{
        require(!self.poisoned,"poisoned resident")?;self.image.check_executable()?;
        let r=ThinkWork::new(&self.image)?;let request=r.bytes()?;
        let epoch=self.image.generation;let cycle=self.image.cycle;
        let lease=self.lease()?;let h=lease.head();let tx=h.last_operation.checked_add(1).ok_or("op overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,epoch,&request).map_err(|e|e.to_string())?;
        self.poisoned=true;crash_at(crash,cycle,"work_after_begin");
        let mut c=self.image.thinking_v1.as_ref().ok_or("Think state")?.job.restore_cursor()?;
        let used=match r.mode {
            None=>c.advance(r.proposal.cap)?,
            Some(native_think::WorkMode::StopOnRetentionV1)=>c.advance_until_retention(r.proposal.cap)?.0,
        };
        require(used>0 && used<=r.proposal.cap,"worker allowance")?;
        crash_at(crash,cycle,"work_after_compute");
        let next=r.settled(&self.image,Some(c.encode()?))?;let payload=next.encode()?;
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,cycle,"work_after_prepare")?;
        self.poisoned=false;
        Ok(json!({"status":"PAID_THINK_WORK_COMMITTED","transaction":tx,"used":used,"after":self.summary(ctx)?,
            "native_calls":0,"new_births":0,"recommendation_applied":false}))
    }
}
