// This command only constructs private values from saved data. It never gets an execution Lease after load.
fn retention_probe(ctx:&Ctx,out:&Path)->Result<Value,String>{
    require(ctx.kind=="astra1" && !out.starts_with(&ctx.root) && !Path::new(RETENTION_APPROVAL).exists(),"read-only Think probe namespace/approval")?;
    fs::create_dir(out).map_err(|e|e.to_string())?;
    let mut r=Resident::load(ctx)?;let h=r.lease.as_ref().ok_or("lease")?.head();
    let original=r.image.encode()?;drop(r.lease.take());
    require(r.image.cycle==434 && r.image.generation==12 && h.revision==447 && h.last_operation==447,"fixed source434")?;
    let g=&r.state.as_ref().ok_or("state")?.glife;
    require(g.atp()==197.0 && !g.dead(),"saved live source197")?;
    let mut old_images=0;
    for p in fs::read_dir(ctx.store().join("payloads")).map_err(|e|e.to_string())? {
        let p=p.map_err(|e|e.to_string())?.path();if p.extension().and_then(|s|s.to_str())!=Some("payload"){continue;}
        let b=read(&p,MAX_PAYLOAD_BYTES)?;let i=Image::decode(ctx,&b)?;
        require(i.encode()?==b,"historical Image changed")?;
        old_images+=1;
    }
    require(old_images==448,"historical payload inventory")?;
    let mut legacy_work=0;let mut legacy_pending=None;
    for tx in 441..=447 {
        let i=native_restart_authority_v1::inspect_invocation(&ctx.store(),ctx.identity(),tx)
            .map_err(|e|e.to_string())?.invocation.ok_or("legacy invocation missing")?;
        if let Some(work)=ThinkWork::parse(&i.request)? {
            require(work.mode.is_none() && work.bytes()?==i.request,"legacy Work byte exact")?;
            let b=i.before;
            let path=ctx.store().join("payloads").join(format!("r{}_o{}_{}.payload",b.revision,b.last_operation,hex(&b.payload_sha256)));
            let bytes=read(&path,MAX_PAYLOAD_BYTES)?;
            require(digest(&bytes)==b.payload_sha256,"legacy Work source hash")?;
            let old=Image::decode(ctx,&bytes)?;work.validate(&old)?;
            let lost=work.settled(&old,None)?;work.validate_result(&old,&lost)?;
            require(lost.thinking_v1.as_ref().ok_or("state")?.job.retained().is_none(),"legacy work silently retained")?;
            let settlement=native_think::Settlement::new(old.thinking_v1.as_ref().ok_or("state")?,hex(&digest(&bytes)),None)?;
            let wire=settlement.bytes()?;
            require(native_think::Settlement::parse(&wire)?.ok_or("legacy settlement parse")?.bytes()?==wire
                && old.settled_thinking(&settlement)?.encode()?==lost.encode()?,"legacy settlement path")?;
            legacy_work+=1;
            legacy_pending=Some(old);
        }
    }
    require(legacy_work==1,"saved native Work inventory")?;
    let proposal=retention_proposal(ctx,&r.image,h,executable_digest()?)?;
    json_new(&out.join("PROPOSAL_NOT_AUTHORIZED.json"),&json!(proposal))?;
    let mut controls=Vec::new();
    think_refusal(validate_thinking_head(ctx,&r.image,h,&proposal),"unapproved",&mut controls)?;
    let mut w=proposal.clone();w.approved=true;w.decision_id="PRIVATE_FIXTURE_NO_OWNER_APPROVAL".into();
    validate_thinking_head(ctx,&r.image,h,&w)?;w.require_executable()?;
    let pending=legacy_pending.as_ref().ok_or("legacy pending fixture")?;
    let mut pending_window=w.clone();
    pending_window.prior_thinking_sha=Some(hex(&digest(&self2_work::cbor(pending.thinking_v1.as_ref().ok_or("state")?)?)));
    pending_window.prior_window_sha=Some(pending.thinking_window_v1.as_ref().ok_or("window")?.hash()?);
    think_refusal(pending_window.check_prior(pending),"cannot_archive_pending_job",&mut controls)?;
    let legacy_window=r.image.thinking_window_v1.as_ref().ok_or("old window")?;
    let legacy_bytes=self2_work::cbor(legacy_window)?;
    let old_reader:LegacyRetentionWindow=self2_work::decode(&legacy_bytes)?;
    require(self2_work::cbor(&old_reader)?==legacy_bytes,"legacy window codec exact")?;
    think_refusal(self2_work::decode::<LegacyRetentionWindow>(&self2_work::cbor(&w)?),"old_window_reader_refuses_new",&mut controls)?;
    for name in ["owner","body","history","payload","epoch","revision","operation","graph","prior_continuation","through","fee","atoms","archive_state","archive_window"] {
        let mut bad=w.clone();match name {
            "owner"=>bad.identity=[0;32],"body"=>bad.source_body=[0;32],"history"=>bad.source_history=[0;32],
            "payload"=>bad.source_payload=[0;32],"epoch"=>bad.source_epoch+=1,"revision"=>bad.source_revision+=1,
            "operation"=>bad.source_operation+=1,"graph"=>bad.source_graph="00".repeat(32),
            "prior_continuation"=>bad.prior_continuation="00".repeat(32),"through"=>bad.through+=1,
            "fee"=>bad.fee_half+=1,"atoms"=>bad.atoms+=1,
            "archive_state"=>bad.prior_thinking_sha=Some("00".repeat(32)),_=>bad.prior_window_sha=Some("00".repeat(32)),
        }
        think_refusal(validate_thinking_head(ctx,&r.image,h,&bad),name,&mut controls)?;
    }
    let mut wrong=w.clone();wrong.executable=[0x31;32];think_refusal(wrong.require_executable(),"executable",&mut controls)?;
    let request=w.request()?;require(thinking_from_request(&request)?==Some(w.clone()),"entry wire")?;
    let entered=thinking_entered(ctx,&r.image,&w)?;
    let archived=w.archived_image(ctx)?.ok_or("archived image missing")?;
    require(archived.encode()?==original,"entire prior Image archive exact")?;
    require(entered.thinking_v1.as_ref().ok_or("state")?.job.work.total()==0,"new source invented old work")?;
    let mut projected=Image::decode(ctx,&entered.encode()?)?;
    projected.thinking_v1=r.image.thinking_v1.clone();projected.thinking_window_v1=r.image.thinking_window_v1.clone();
    require(projected.encode()?==entered_image(ctx,&r.image)?.encode()?,"entry changed other Image fields")?;
    let old_token=r.image.endpoint.token().map_err(|e|format!("old token {e:?}"))?;
    require(entered.endpoint.check(old_token)==Err(port::Error::Revoked),"entry did not revoke old token")?;
    think_refusal(thinking_entered(ctx,&entered,&w),"repeat_entry",&mut controls)?;
    let mut unknown:Value=serde_json::to_value(&w).map_err(|e|e.to_string())?;unknown["unknown"]=json!(true);
    let mut unknown_bytes=THINK_ENTRY_PREFIX.to_vec();unknown_bytes.extend(serde_json::to_vec(&unknown).map_err(|e|e.to_string())?);
    think_refusal(thinking_from_request(&unknown_bytes),"unknown_entry_field",&mut controls)?;
    entered.check_run(434,2,false)?;
    think_refusal(entered.check_run(434,3,false),"window_end",&mut controls)?;
    think_refusal(entered.check_think_dispatch(false),"ordinary_before_Think",&mut controls)?;
    let entered_again=entered_image(ctx,&entered)?;entered_again.validate_think_window(ctx)?;
    require(entered_again.thinking_v1==entered.thinking_v1,"ordinary epoch entry changed thought")?;
    let old=r.image.event_bytes(ctx,434)?;
    let a=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
        cycle:434,current_epoch:entered_again.generation,history_sha256:hex(&r.image.history_sha256),body_sha256:hex(&r.image.body_sha256)};
    let plan=native_think_plan::Plan::prepare(&entered_again.encode()?,entered_again.thinking_v1.as_ref().ok_or("state")?,
        g,&entered_again.endpoint,&a,&old,h.last_operation+3,8000)?;
    let nextg=plan.restore(&entered_again.encode()?,entered_again.thinking_v1.as_ref().ok_or("state")?,g,&entered_again.endpoint,&a,&old,h.last_operation+3)?;
    let mut st=nextg.now();st.action="Think".into();
    let binding=graph::GraphBinding{identity:hex(&ctx.identity()),cycle:435,previous_history_sha256:hex(&r.image.history_sha256),body_sha256:hex(&r.image.body_sha256)};
    let gb=nextg.checkpoint_encode_timed(&binding,true)?;
    let mut event=json!({"scope":"SYNTHETIC_IMAGE_GRAPH_ONLY_NO_NATIVE_BODY","identity":hex(&ctx.identity()),"cycle":435,
        "epoch":entered_again.generation,"operation":h.last_operation+3,"previous_sha256":hex(&r.image.history_sha256),"action":"Think",
        "atp_before_native":197.0,"atp_after_native":196.0,"atp_after_effect":195.5,"base_cost":1.0,"graph_net":-0.5,"dead":false,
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
    paid.thinking_v1=entered_again.next_thinking(&event)?;paid.cycle=435;paid.history_sha256=digest(&bytes);
    paid.committed_event_v1=Some(event_capture::Capture::new(&bytes)?);paid.base_cost+=1.0;paid.graph_net-=0.5;
    let paid=Image::decode(ctx,&paid.encode()?)?;
    think_refusal(paid.check_think_dispatch(false),"ordinary_before_settlement",&mut controls)?;
    think_refusal(paid.check_think_dispatch(true),"second_Think",&mut controls)?;
    let work=ThinkWork::new(&paid)?;let workbytes=work.bytes()?;
    let work=ThinkWork::parse(&workbytes)?.ok_or("work parse")?;work.validate(&paid)?;
    require(work.mode==Some(native_think::WorkMode::StopOnRetentionV1),"missing durable mode")?;
    let mut no_mode=work.clone();no_mode.mode=None;
    think_refusal(no_mode.validate(&paid),"legacy_work_in_retaining_window",&mut controls)?;
    let mut invalid_mode=serde_json::to_value(&work).map_err(|e|e.to_string())?;
    invalid_mode["mode"]=json!("UnknownMode");
    let mut invalid_bytes=THINK_WORK_PREFIX.to_vec();invalid_bytes.extend(self2_work::cbor(&invalid_mode)?);
    think_refusal(ThinkWork::parse(&invalid_bytes),"unknown_work_mode",&mut controls)?;
    let mut cursor=paid.thinking_v1.as_ref().ok_or("state")?.job.restore_cursor()?;
    let (used,proof)=cursor.advance_until_retention(work.proposal.cap)?;require(used>0 && used<=8000,"fixed bounded work")?;
    let completed=work.settled(&paid,Some(cursor.encode()?))?;work.validate_result(&paid,&completed)?;
    let lost=work.settled(&paid,None)?;work.validate_result(&paid,&lost)?;
    let repeated=Image::decode(ctx,&completed.encode()?)?;
    work.validate_result(&paid,&repeated)?;
    require(repeated.encode()?==completed.encode()? && repeated.thinking_v1==completed.thinking_v1,
        "READY replay changes result")?;
    let legacy_settlement=native_think::Settlement::new(paid.thinking_v1.as_ref().ok_or("state")?,hex(&digest(&paid.encode()?)),Some(cursor.encode()?))?;
    think_refusal(paid.settled_thinking(&legacy_settlement),"legacy_settlement_cannot_hide_closure",&mut controls)?;
    let mut retaining_settlement=legacy_settlement.clone();retaining_settlement.mode=work.mode.clone();
    require(paid.settled_thinking(&retaining_settlement)?.encode()?==completed.encode()?,"retaining direct settlement")?;
    // Work is the small durable request. A large cursor is saved as Image/READY, never required inline.
    let settlement_wire=retaining_settlement.bytes();
    let settlement_wire_bytes=settlement_wire.as_ref().ok().map(Vec::len);
    if let Ok(bytes)=&settlement_wire {
        let restored=native_think::Settlement::parse(bytes)?.ok_or("settlement parse")?;
        require(paid.settled_thinking(&restored)?.encode()?==completed.encode()?,"settlement roundtrip")?;
    }
    if let Some(p)=&proof {
        let job=&completed.thinking_v1.as_ref().ok_or("state")?.job;
        require(job.retained()==Some(p) && cursor.result().is_none(),"Retained/full Outcome conflict")?;
        let mut corrupt=p.clone();corrupt.source.epoch+=1;
        think_refusal(job.retain(&corrupt),"foreign_certificate",&mut controls)?;
        let mut corrupt=p.clone();corrupt.work.model_attempt+=1;
        think_refusal(job.retain(&corrupt),"altered_certificate",&mut controls)?;
        think_refusal(job.reserve(&job.proposal(1)),"reservation_after_retention",&mut controls)?;
    }
    let old_fee=archived.thinking_v1.as_ref().ok_or("archive state")?.paid_fee_half;
    require(old_fee==1 && completed.thinking_v1.as_ref().ok_or("state")?.paid_fee_half==1
        && lost.thinking_v1.as_ref().ok_or("state")?.paid_fee_half==1,"historical/new paid fees")?;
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
    
    require(original==r.image.encode()? && r.lease.is_none() && !Path::new(RETENTION_APPROVAL).exists(),"probe affected owner/approval")?;
    json_new(&out.join("SYNTHETIC_THINK435.json"),&event)?;
    json_new(&out.join("CONTROLS.json"),&json!(controls))?;
    json_new(&out.join("WORK_COMPLETED_STATE.json"),&json!(completed.thinking_v1))?;
    json_new(&out.join("WORK_LOST_STATE.json"),&json!(lost.thinking_v1))?;
    for (name,image) in [("ENTERED",&entered),("PAID_SYNTHETIC",&paid),("COMPLETED",&completed),("LOST",&lost)] {
        let bytes=image.encode()?;require(Image::decode(ctx,&bytes)?.encode()?==bytes,"full Image roundtrip")?;
        fs::write(out.join(format!("{name}.cbor")),&bytes).map_err(|e|e.to_string())?;
    }
    fs::write(out.join("WORK_REQUEST.bin"),&workbytes).map_err(|e|e.to_string())?;
    fs::write(out.join("CURSOR.cbor"),cursor.encode()?).map_err(|e|e.to_string())?;
    json_new(&out.join("CERTIFICATE.json"),&json!(proof))?;
    json_new(&out.join("MODEL_ROWS.json"),&json!(cursor.completed_samples()))?;
    json_new(&out.join("MODEL_MEANS_BITS.json"),&json!(cursor.completed_means_bits()))?;
    let result=json!({"status":"NTHRET1_READONLY_CONTRACT_PASS","legacy_images":old_images,"controls":controls.len(),
        "entry_changes_only_epoch_window_and_empty_job":true,"old_token_revoked":true,"old_continuation_preserved":true,
        "prior_image_archived_byte_exact":true,"prior_paid_fee_half":old_fee,"total_paid_fee_half":old_fee+1,
        "retention":if proof.is_some(){"RETAIN_PROVEN"}else{"LIMIT_REACHED"},"legacy_work_requests":legacy_work,
        "work_request_bytes":workbytes.len(),"entry_request_bytes":request.len(),"settlement_wire_bytes":settlement_wire_bytes,
        "settlement_wire_error":settlement_wire.err(),"full_image_bytes":completed.encode()?.len(),
        "model_attempts":cursor.work().model_attempt,"ready_repeat_byte_exact":true,"ready_repeat_advances":0,
        "work_used":used,"completed_work":completed.thinking_v1.as_ref().ok_or("state")?.job.work,
        "lost_work":lost.thinking_v1.as_ref().ok_or("state")?.job.work,"lost_bounds":[0,8000],
        "paid_fee_half":lost.thinking_v1.as_ref().ok_or("state")?.paid_fee_half,
        "native_calls":0,"new_births":0,"production_commits":0,"source_cycle":434,"source_atp":197.0,
        "scope":"full native types on saved/private values plus one bounded model-only computation; synthetic future body; no native execution/crash qualification",
        "not_run":["production entry","Think body435","actual native after_body crash","native worker READY crash","ordinary436"]});
    json_new(&out.join("RESULT.json"),&result)?;Ok(result)
}
