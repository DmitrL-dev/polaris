// NTHWR1: the existing native writer and orphan reader share one durable dispatch plan.
fn restore_think_plan(ctx:&Ctx,image:&Image,prior:&graph::GraphLife,intent:&Invocation)
    ->Result<Option<(native_think_plan::Plan,graph::GraphLife)>,String>{
    let Some(p)=native_think_plan::Plan::parse(&intent.request)? else{return Ok(None)};
    require(ctx.kind=="astra1" && image.cycle>0 && intent.native_operation==image.cycle as u64+1
        && intent.origin_epoch==image.generation,"Think invocation source")?;
    require(intent.before.payload_sha256==digest(&image.encode()?) && intent.before.world==image.identity,
        "Think invocation exact predecessor")?;
    let old=image.event_bytes(ctx,image.cycle)?;
    let anchor=graph::ReceiptAnchor{identity:hex(&image.identity),lineage:ctx.label().into(),territory_index:ctx.index(),
        cycle:image.cycle,current_epoch:image.generation,history_sha256:hex(&image.history_sha256),body_sha256:hex(&image.body_sha256)};
    let next=p.restore(&image.encode()?,image.thinking_v1.as_ref().ok_or("Think not enabled")?,prior,
        &image.endpoint,&anchor,&old,intent.transaction)?;
    Ok(Some((p,next)))
}
fn validate_think_completion(ctx:&Ctx,before:&Image,intent:&Invocation,event:&Value)->Result<bool,String>{
    let Some(_)=native_think_plan::Plan::parse(&intent.request)? else {
        return require(event["execution_v1"]["think_v1"].is_null() && event["think_plan_v1"].is_null(),
            "Think event lacks durable dispatch").map(|_|false);
    };
    let old:Value=serde_json::from_slice(&before.event_bytes(ctx,before.cycle)?).map_err(|e|e.to_string())?;
    let prior=load_graph_checkpoint(ctx,&old)?;
    let (plan,planned)=restore_think_plan(ctx,before,&prior,intent)?.ok_or("Think plan missing")?;
    let saved=load_graph_checkpoint(ctx,event)?;
    plan.check_event(&before.endpoint,&planned,&saved,event)?;Ok(true)
}
impl Resident {
    // CLI dispatch is restricted by the separately approved window and exact source state.
    fn think_step(&mut self,ctx:&Ctx,cap:u64,crash:&Crash)->Result<Value,String>{
        self.step_admission(ctx)?;
        let h=self.lease.as_ref().ok_or("lease")?.head();
        require(h.pending_operation.is_none(),"pending invocation")?;
        let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        let s=self.state.as_ref().ok_or("state")?;
        let (anchor,old,_)=self.incoming_receipt(ctx)?.ok_or("Think requires prior receipt")?;
        let plan=native_think_plan::Plan::prepare(&self.image.encode()?,self.image.thinking_v1.as_ref().ok_or("Think not enabled")?,
            &s.glife,&self.image.endpoint,&anchor,&old,tx,cap)?;
        self.step_request(ctx,crash,Some(plan.bytes()?))
    }
    #[cfg(test)]
    fn settle_thinking(&mut self,ctx:&Ctx,receipt:&native_think::Settlement,crash:&Crash)->Result<(),String>{
        self.image.check_executable()?;
        require(!self.poisoned,"poisoned resident")?;
        let next=self.image.settled_thinking(receipt)?;
        let request=receipt.bytes()?;let payload=next.encode()?;let cycle=self.image.cycle;let epoch=self.image.generation;
        let lease=self.lease()?;let h=lease.head();
        let tx=h.last_operation.checked_add(1).ok_or("operation overflow")?;
        let intent=lease.begin_invocation(h.revision,tx,0,epoch,&request).map_err(|e|e.to_string())?;
        self.poisoned=true;
        crash_at(crash,cycle,"enter_after_begin");
        self.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,cycle,"enter_after_prepare")?;
        self.poisoned=false;Ok(())
    }
}
