// This command only constructs private values from saved data. It never gets an execution Lease after load.
fn think_refusal<T>(r:Result<T,String>,name:&str,rows:&mut Vec<Value>)->Result<(),String>{
    let error=r.err().ok_or_else(||format!("Think control accepted: {name}"))?;
    rows.push(json!({"case":name,"rejection":error}));Ok(())
}
fn thinking_probe(ctx:&Ctx,out:&Path)->Result<Value,String>{
    require(ctx.kind=="astra1" && !out.starts_with(&ctx.root) && !Path::new(THINK_APPROVAL).exists(),"read-only Think probe namespace/approval")?;
    fs::create_dir(out).map_err(|e|e.to_string())?;
    let mut r=Resident::load(ctx)?;let h=r.lease.as_ref().ok_or("lease")?.head();
    let original=r.image.encode()?;drop(r.lease.take());
    require(r.image.cycle==432 && r.image.generation==8 && h.revision==440 && h.last_operation==440,"fixed source432")?;
    let g=&r.state.as_ref().ok_or("state")?.glife;
    require(g.atp()==200.0 && !g.dead(),"saved live source200")?;
    let mut old_images=0;
    for p in fs::read_dir(ctx.store().join("payloads")).map_err(|e|e.to_string())? {
        let p=p.map_err(|e|e.to_string())?.path();if p.extension().and_then(|s|s.to_str())!=Some("payload"){continue;}
        let b=read(&p,MAX_PAYLOAD_BYTES)?;let i=Image::decode(ctx,&b)?;
        require(i.thinking_window_v1.is_none() && i.thinking_v1.is_none() && i.encode()?==b,"historical Image changed")?;
        old_images+=1;
    }
    require(old_images==441,"historical payload inventory")?;
    let proposal=thinking_proposal(ctx,&r.image,h,executable_digest()?)?;
    json_new(&out.join("PROPOSAL_NOT_AUTHORIZED.json"),&json!(proposal))?;
    let mut controls=Vec::new();
    think_refusal(validate_thinking_head(ctx,&r.image,h,&proposal),"unapproved",&mut controls)?;
    let mut w=proposal.clone();w.approved=true;w.decision_id="PRIVATE_FIXTURE_NO_OWNER_APPROVAL".into();
    validate_thinking_head(ctx,&r.image,h,&w)?;w.require_executable()?;
    for name in ["owner","body","history","payload","epoch","revision","operation","graph","prior_continuation","through","fee","atoms"] {
        let mut bad=w.clone();match name {
            "owner"=>bad.identity=[0;32],"body"=>bad.source_body=[0;32],"history"=>bad.source_history=[0;32],
            "payload"=>bad.source_payload=[0;32],"epoch"=>bad.source_epoch+=1,"revision"=>bad.source_revision+=1,
            "operation"=>bad.source_operation+=1,"graph"=>bad.source_graph="00".repeat(32),
            "prior_continuation"=>bad.prior_continuation="00".repeat(32),"through"=>bad.through+=1,
            "fee"=>bad.fee_half+=1,_=>bad.atoms+=1,
        }
        think_refusal(validate_thinking_head(ctx,&r.image,h,&bad),name,&mut controls)?;
    }
    let mut wrong=w.clone();wrong.executable=[0x31;32];think_refusal(wrong.require_executable(),"executable",&mut controls)?;
    let request=w.request()?;require(thinking_from_request(&request)?==Some(w.clone()),"entry wire")?;
    let entered=thinking_entered(ctx,&r.image,&w)?;
    let mut projected=Image::decode(ctx,&entered.encode()?)?;
    projected.thinking_v1=None;projected.thinking_window_v1=None;
    require(projected.encode()?==entered_image(ctx,&r.image)?.encode()?,"entry changed other Image fields")?;
    let old_token=r.image.endpoint.token().map_err(|e|format!("old token {e:?}"))?;
    require(entered.endpoint.check(old_token)==Err(port::Error::Revoked),"entry did not revoke old token")?;
    think_refusal(thinking_entered(ctx,&entered,&w),"repeat_entry",&mut controls)?;
    let mut unknown:Value=serde_json::to_value(&w).map_err(|e|e.to_string())?;unknown["unknown"]=json!(true);
    let mut unknown_bytes=THINK_ENTRY_PREFIX.to_vec();unknown_bytes.extend(serde_json::to_vec(&unknown).map_err(|e|e.to_string())?);
    think_refusal(thinking_from_request(&unknown_bytes),"unknown_entry_field",&mut controls)?;
    entered.check_run(432,2,false)?;
    think_refusal(entered.check_run(432,3,false),"window_end",&mut controls)?;
    think_refusal(entered.check_think_dispatch(false),"ordinary_before_Think",&mut controls)?;
    let entered_again=entered_image(ctx,&entered)?;entered_again.validate_think_window(ctx)?;
    require(entered_again.thinking_v1==entered.thinking_v1,"ordinary epoch entry changed thought")?;
    let old=r.image.event_bytes(ctx,432)?;
    let a=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
        cycle:432,current_epoch:entered_again.generation,history_sha256:hex(&r.image.history_sha256),body_sha256:hex(&r.image.body_sha256)};
    let plan=native_think_plan::Plan::prepare(&entered_again.encode()?,entered_again.thinking_v1.as_ref().ok_or("state")?,
        g,&entered_again.endpoint,&a,&old,h.last_operation+3,3)?;
    let nextg=plan.restore(&entered_again.encode()?,entered_again.thinking_v1.as_ref().ok_or("state")?,g,&entered_again.endpoint,&a,&old,h.last_operation+3)?;
    let mut st=nextg.now();st.action="Think".into();
    let binding=graph::GraphBinding{identity:hex(&ctx.identity()),cycle:433,previous_history_sha256:hex(&r.image.history_sha256),body_sha256:hex(&r.image.body_sha256)};
    let gb=nextg.checkpoint_encode_timed(&binding,true)?;
    let mut event=json!({"scope":"SYNTHETIC_IMAGE_GRAPH_ONLY_NO_NATIVE_BODY","identity":hex(&ctx.identity()),"cycle":433,
        "epoch":entered_again.generation,"operation":h.last_operation+3,"previous_sha256":hex(&r.image.history_sha256),"action":"Think",
        "atp_before_native":200.0,"atp_after_native":199.0,"atp_after_effect":198.5,"base_cost":1.0,"graph_net":-0.5,"dead":false,
        "body_sha256":hex(&r.image.body_sha256),"body_bytes":r.image.body_bytes,"graph":graph_view(&st),
        "graph_checkpoint":{"schema":"polaris-graph-checkpoint-v1","sha256":hex(&digest(&gb)),"bytes":gb.len()},
        "endpoint_after":entered_again.endpoint,"execution_v1":plan.execution(&entered_again.endpoint)?,
        "receipt_consumption":plan.execution.interval.receipt,"think_plan_v1":plan.reference()?,
        "deliberation":[],"active_policy":g.lineage_flags(),"next_policy":nextg.lineage_flags()});
    entered_again.continuation_event(&mut event)?;entered_again.check_event_context(&event)?;
    plan.check_event(&entered_again.endpoint,&nextg,&nextg,&event)?;
    intent_validation::check_with_clock(&entered_again.endpoint,&entered_again.endpoint,&event,entered_again.clock())?;
    let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
    let mut paid=Image::decode(ctx,&entered_again.encode()?)?;
    paid.thinking_v1=entered_again.next_thinking(&event)?;paid.cycle=433;paid.history_sha256=digest(&bytes);
    paid.committed_event_v1=Some(event_capture::Capture::new(&bytes)?);paid.base_cost+=1.0;paid.graph_net-=0.5;
    let paid=Image::decode(ctx,&paid.encode()?)?;
    think_refusal(paid.check_think_dispatch(false),"ordinary_before_settlement",&mut controls)?;
    think_refusal(paid.check_think_dispatch(true),"second_Think",&mut controls)?;
    let work=ThinkWork::new(&paid)?;let workbytes=work.bytes()?;
    let work=ThinkWork::parse(&workbytes)?.ok_or("work parse")?;work.validate(&paid)?;
    let mut cursor=paid.thinking_v1.as_ref().ok_or("state")?.job.restore_cursor()?;
    let used=cursor.advance(work.proposal.cap)?;require(used==3,"fixed work3")?;
    let completed=work.settled(&paid,Some(cursor.encode()?))?;work.validate_result(&paid,&completed)?;
    let lost=work.settled(&paid,None)?;work.validate_result(&paid,&lost)?;
    completed.check_think_dispatch(false)?;lost.check_think_dispatch(false)?;
    for (name,next) in [("completed",&completed),("lost",&lost)] {
        let mut projection=Image::decode(ctx,&next.encode()?)?;projection.thinking_v1=paid.thinking_v1.clone();
        require(projection.encode()?==paid.encode()?,"settlement changed body/world/ATP/epoch")?;
        think_refusal(ThinkWork::new(next),&format!("work_repeat_{name}"),&mut controls)?;
        think_refusal(work.settled(next,None),&format!("work_stale_{name}"),&mut controls)?;
    }
    let mut bad=Image::decode(ctx,&completed.encode()?)?;bad.graph_net-=0.5;
    think_refusal(work.validate_result(&paid,&bad),"work_changed_ledger",&mut controls)?;
    let mut bad=work.clone();bad.epoch+=1;think_refusal(bad.validate(&paid),"work_wrong_epoch",&mut controls)?;
    let mut bad=work.clone();bad.proposal.cap+=1;think_refusal(bad.validate(&paid),"work_wrong_cap",&mut controls)?;
    let mut trailing=workbytes.clone();trailing.push(0);think_refusal(ThinkWork::parse(&trailing),"work_trailing",&mut controls)?;
    let mut missing=Image::decode(ctx,&entered.encode()?)?;missing.thinking_window_v1=None;
    think_refusal(Image::decode(ctx,&missing.encode()?),"missing_window",&mut controls)?;
    let mut missing=Image::decode(ctx,&entered.encode()?)?;missing.thinking_v1=None;
    think_refusal(Image::decode(ctx,&missing.encode()?),"missing_state",&mut controls)?;
    require(controls.len()==30,"fixed negative control inventory")?;
    require(original==r.image.encode()? && r.lease.is_none() && !Path::new(THINK_APPROVAL).exists(),"probe affected owner/approval")?;
    json_new(&out.join("SYNTHETIC_THINK433.json"),&event)?;
    json_new(&out.join("CONTROLS.json"),&json!(controls))?;
    json_new(&out.join("WORK_COMPLETED_STATE.json"),&json!(completed.thinking_v1))?;
    json_new(&out.join("WORK_LOST_STATE.json"),&json!(lost.thinking_v1))?;
    let result=json!({"status":"NTHLIVE1_READONLY_CONTRACT_PASS","legacy_images":old_images,"controls":controls.len(),
        "entry_changes_only_epoch_window_and_empty_job":true,"old_token_revoked":true,"old_continuation_preserved":true,
        "work_used":used,"completed_work":completed.thinking_v1.as_ref().ok_or("state")?.job.work,
        "lost_work":lost.thinking_v1.as_ref().ok_or("state")?.job.work,"lost_bounds":[0,3],
        "paid_fee_half":lost.thinking_v1.as_ref().ok_or("state")?.paid_fee_half,
        "native_calls":0,"new_births":0,"production_commits":0,"source_cycle":432,"source_atp":200.0,
        "scope":"real full native types on saved values; synthetic future body; no execution/recovery qualification",
        "not_run":["production entry","Think body433","actual native after_body crash","native worker READY crash","ordinary434"]});
    json_new(&out.join("RESULT.json"),&result)?;Ok(result)
}
