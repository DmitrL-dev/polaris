// NSETTLE1: the current canonical HEAD and its opaque payload remain the authority.
impl Image {
    fn capture_binding(&self) -> (String,String,String) {
        (hex(&self.identity),hex(&self.history_sha256),hex(&self.body_sha256))
    }
    fn validate_capture(&self) -> Result<(),String> {
        if let Some(c)=&self.committed_event_v1 {
            let (identity,history,body)=self.capture_binding();
            c.validate(&event_capture::Binding {identity:&identity,cycle:self.cycle,
                epoch:self.generation,history:&history,body:&body,body_bytes:self.body_bytes})?;
        }
        Ok(())
    }
    fn event_bytes(&self,ctx:&Ctx,cycle:usize) -> Result<Vec<u8>,String> {
        if cycle==self.cycle {
            if let Some(c)=&self.committed_event_v1 {
                let(identity,history,body)=self.capture_binding();
                return c.event_bytes(&ctx.event_path(cycle),&event_capture::Binding {
                    identity:&identity,cycle,epoch:self.generation,history:&history,
                    body:&body,body_bytes:self.body_bytes});
            }
        }
        read(&ctx.event_path(cycle),event_capture::MAX_EVENT)
    }
}

// Keep orphan files as evidence. Only this event projection uses collision suffixes;
// capsule/authority publication retain their existing contracts. The caller holds
// the exact exclusive Lease. No organism RNG is consumed to choose a file name.
fn write_captured_event_atomic(ctx:&Ctx,p:&Path,b:&[u8])->Result<(),String>{
    require(!p.exists(),"event target already exists")?;
    let name=p.file_name().ok_or("event filename")?.to_string_lossy();
    for slot in 0..64u32 {
        let suffix=if slot==0 {String::new()}else{format!(".{slot}")};
        let tmp=ctx.root.join("tmp").join(format!("{name}.{}{suffix}.tmp",std::process::id()));
        match fs::symlink_metadata(&tmp) {
            Ok(_)=>continue,
            Err(e) if e.kind()==std::io::ErrorKind::NotFound=>{},
            Err(e)=>return Err(format!("event temporary path: {e}")),
        }
        // Reserve via the existing ledger before create_new. A race or partial
        // write propagates its error; it is never retried here or refunded.
        write_new(&tmp,b)?;
        #[cfg(test)] cenv_qualification_tests::continuation_event_cut(ctx,p,&tmp)?;
        require(!p.exists(),"event target already exists")?;
        fs::rename(&tmp,p).map_err(|e|e.to_string())?;
        File::open(p.parent().ok_or("event parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;
        return Ok(());
    }
    Err("event temporary namespace exhausted; retained evidence requires review".into())
}

/// Complete a missing event materialization under a live, clean, exact Lease.
/// No native cycle, model effect, payment or learner update is performed here.
fn materialize_committed_event(ctx:&Ctx,lease:&mut Lease,image:&Image) -> Result<bool,String> {
    if image.committed_event_v1.is_none() { return Ok(false); }
    require(lease.head().pending_operation.is_none(),"event delivery needs completed HEAD")?;
    require(lease.payload().map_err(|e|e.to_string())?==image.encode()?,"event delivery exact leased image")?;
    let path=ctx.event_path(image.cycle);
    let bytes=image.event_bytes(ctx,image.cycle)?;
    if fs::symlink_metadata(&path).is_ok() { return Ok(false); }
    // Validate the retained complete history using the last event in the payload,
    // as well as every referenced body/graph byte, before creating the projection.
    image.verify_history(ctx)?;
    chunks::load(&ctx.root,image.body_sha256,image.body_bytes)?;
    let event:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
    let _=load_graph_checkpoint(ctx,&event)?;
    write_captured_event_atomic(ctx,&path,&bytes)?;
    require(read(&path,event_capture::MAX_EVENT)?==bytes,"delivered event byte equality")?;
    Ok(true)
}
