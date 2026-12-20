// Body + graph alone do not preserve the full event/endpoint/learner result.
// Save exact event bytes before disk-read validation. Only a validated Lease may accept them.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct CenvSavedResult {
    schema:String,identity:[u8;32],transaction:u64,native_operation:u64,epoch:u64,
    before_revision:u64,before_operation:u64,before_payload:[u8;32],request_sha256:[u8;32],
    context_sha256:String,event_sha256:[u8;32],event:Vec<u8>,
}
fn cenv_result_path(ctx:&Ctx,transaction:u64)->PathBuf{ctx.root.join("cenv_results_v1").join(format!("t{transaction:010}.cbor"))}
// In-memory checks only: no chunk, graph, body or predecessor-event reads.
fn cenv_check_saved_event_envelope(ctx:&Ctx,before:&Image,bytes:&[u8])->Result<Value,String>{
    require(bytes.len()<=1024*1024,"CENV1 event cap")?;
    before.cenv_v1.as_ref().ok_or("CENV1 event requires context")?;
    let event:Value=serde_json::from_slice(bytes).map_err(|e|e.to_string())?;
    before.check_event_context(&event)?;
    require(event["cycle"]==before.cycle+1 && event["identity"]==hex(&ctx.identity())
        && event["epoch"]==before.generation && event["previous_sha256"]==hex(&before.history_sha256)
        && event.get("scope").is_none(),"CENV1 event source")?;
    Ok(event)
}
fn cenv_validate_saved_event(ctx:&Ctx,before:&Image,bytes:&[u8])->Result<(),String>{
    let event=cenv_check_saved_event_envelope(ctx,before,bytes)?;
    let c=before.cenv_v1.as_ref().ok_or("CENV1 event requires context")?;
    #[cfg(test)] cenv_capsule_order_point(ctx,before.cycle+1,"full_validation",Value::Null)?;
    let old:Value=serde_json::from_slice(&before.event_bytes(ctx,before.cycle)?).map_err(|e|e.to_string())?;
    let prior=load_graph_checkpoint(ctx,&old)?;let after=load_graph_checkpoint(ctx,&event)?;
    let record:graph::EnvironmentTransition=serde_json::from_value(event["environment_v1"].clone()).map_err(|e|e.to_string())?;
    after.validate_environment_successor(&prior,&c.environment,&record)?;
    require(event["active_policy"]==json!(prior.lineage_flags()) && event["next_policy"]==json!(after.lineage_flags())
        && after.lineage_flags()==prior.lineage_flags() && event["deliberation"]==json!([]),"CENV1 policy/Think preservation")?;
    let size=usize::try_from(event["body_bytes"].as_u64().ok_or("CENV1 body size")?).map_err(|e|e.to_string())?;
    let body=chunks::load(&ctx.root,unhex(event["body_sha256"].as_str().ok_or("CENV1 body hash")?)?,size)?;
    let(owner,_,_,cycle,dead)=checkpoint_body::restore_parts(&body)?;
    let atp=START_ATP-before.base_cost+before.graph_net;
    let native=(atp-1.0).max(0.0);let base=atp-native;
    let target=after.atp().max(0.0) as f32;let net=target-native;
    require(cycle==before.cycle+1 && dead==after.dead() && owner.is_alive()!=dead
        && owner.metabolism.atp==target && target as f64==after.atp().max(0.0)
        && event["dead"]==dead && event["atp_before_native"]==json!(atp)
        && event["atp_after_native"]==json!(native) && event["atp_after_effect"]==json!(target)
        && event["base_cost"]==json!(base) && event["graph_net"]==json!(net),"CENV1 body/ledger result")?;
    Ok(())
}
fn cenv_save_result(ctx:&Ctx,before:&Image,intent:&Invocation,event:&[u8])->Result<(),String>{
    cenv_check_saved_event_envelope(ctx,before,event)?;
    let c=before.cenv_v1.as_ref().ok_or("CENV1 context")?;
    require(intent.before.payload_sha256==digest(&before.encode()?) && intent.request==execution_request(before)
        && intent.native_operation==before.cycle as u64+1 && intent.origin_epoch==before.generation,"CENV1 result invocation")?;
    let r=CenvSavedResult{schema:"cenv1-saved-result-v1".into(),identity:ctx.identity(),transaction:intent.transaction,
        native_operation:intent.native_operation,epoch:intent.origin_epoch,before_revision:intent.before.revision,
        before_operation:intent.before.last_operation,before_payload:intent.before.payload_sha256,
        request_sha256:digest(&intent.request),context_sha256:c.hash()?,event_sha256:digest(event),event:event.to_vec()};
    let dir=ctx.root.join("cenv_results_v1");fs::create_dir_all(&dir).map_err(|e|e.to_string())?;
    require(fs::canonicalize(&dir).map_err(|e|e.to_string())?==dir,"CENV1 canonical result directory")?;
    File::open(&ctx.root).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;
    let bytes=self2_work::cbor(&r)?;
    require(bytes.len()<=2*1024*1024,"CENV1 result capsule cap")?;
    #[cfg(test)] cenv_capsule_order_point(ctx,before.cycle+1,"before_capsule",Value::Null)?;
    write_atomic(ctx,&cenv_result_path(ctx,intent.transaction),&bytes)?;
    #[cfg(test)] cenv_capsule_order_point(ctx,before.cycle+1,"after_capsule",Value::Null)?;
    cenv_validate_saved_event(ctx,before,event)
}
fn cenv_load_result(ctx:&Ctx,before:&Image,intent:&Invocation)->Result<Vec<u8>,String>{
    let path=cenv_result_path(ctx,intent.transaction);
    match fs::symlink_metadata(&path){
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>return Err(
            "CENV1_BLOCKED_MISSING_RESULT: pending retained; native/graph/learner recompute unqualified".into()),
        _=>{},
    }
    cenv_read_present_result(ctx,before,intent,&path).map_err(|e|format!(
        "CENV1_BLOCKED_INVALID_RESULT: capsule/pending retained; no overwrite or recompute: {e}"))
}
fn cenv_read_present_result(ctx:&Ctx,before:&Image,intent:&Invocation,path:&Path)->Result<Vec<u8>,String>{
    require(fs::symlink_metadata(path).map_err(|e|e.to_string())?.is_file(),"CENV1 regular result file")?;
    let bytes=read(path,2*1024*1024)?;
    let r:CenvSavedResult=self2_work::decode(&bytes)?;
    let c=before.cenv_v1.as_ref().ok_or("CENV1 context")?;
    require(r.schema=="cenv1-saved-result-v1" && r.identity==ctx.identity() && r.transaction==intent.transaction
        && r.native_operation==intent.native_operation && r.native_operation==before.cycle as u64+1
        && r.epoch==before.generation && r.epoch==intent.origin_epoch
        && r.before_revision==intent.before.revision && r.before_operation==intent.before.last_operation
        && r.before_payload==intent.before.payload_sha256 && r.before_payload==digest(&before.encode()?)
        && r.request_sha256==digest(&intent.request) && intent.request==execution_request(before)
        && r.context_sha256==c.hash()? && r.event_sha256==digest(&r.event),"CENV1 result capsule binding")?;
    let event:Value=serde_json::from_slice(&r.event).map_err(|e|e.to_string())?;
    require(event["operation"]==intent.transaction,"CENV1 event transaction")?;
    cenv_validate_saved_event(ctx,before,&r.event)?;Ok(r.event)
}
// Returns None only for a legacy owner/request. No CENV1 path falls through to legacy redo.
fn recover_cenv(ctx:&Ctx,crash:&Crash)->Result<Option<Value>,String>{
    let tx=match Lease::open_existing(&ctx.store(),ctx.authority_identity()){
        Ok(mut lease)=>{
            let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
            if image.cenv_v1.is_none(){return Ok(None);}
            require(crash.is_none(),"CENV1 recovery fault injection requires an isolated qualification harness")?;
            image.check_executable()?;
            let missing=!ctx.event_path(image.cycle).exists();
            let disk=if missing{cenv_admit_image(ctx,&image,lease.head().last_operation,"clean-event-materialization")?}else{None};
            let delivered=materialize_committed_event(ctx,&mut lease,&image)?;
            if let Some(d)=disk{d.finish()?;}
            return Ok(Some(json!({"status":if delivered{"CENV1_EVENT_MATERIALIZED"}else{"CENV1_CLEAN"},
                "cycle":image.cycle,"native_calls":0,"environment_transition_calls":0,"learner_update_calls":0,
                "counter_source":"by_construction_not_instrumented"})));
        },
        Err(LeaseError::Dirty{operation,..})=>operation,
        Err(e)=>return Err(format!("open: {e}")),
    };
    let inspect=native_restart_authority_v1::inspect_invocation(&ctx.store(),ctx.authority_identity(),tx).map_err(|e|e.to_string())?;
    let intent=inspect.invocation.ok_or("CENV1/legacy pending invocation missing; retain dirty store")?;
    let h=intent.before;
    let path=ctx.store().join("payloads").join(format!("r{}_o{}_{}.payload",h.revision,h.last_operation,hex(&h.payload_sha256)));
    let bytes=read(&path,MAX_PAYLOAD_BYTES)?;
    require(digest(&bytes)==h.payload_sha256 && bytes.len() as u64==h.payload_size,"pending predecessor payload")?;
    let before=Image::decode(ctx,&bytes)?;
    let entering=cenv_from_request(&intent.request)?;
    let Some(context)=entering.as_ref().or(before.cenv_v1.as_ref()) else{return Ok(None)};
    require(crash.is_none(),"CENV1 recovery fault injection requires an isolated qualification harness")?;
    continuation_recovery_guard(ctx,tx)?;
    // Open the existing operation ledger without writing a new attempt record.
    let disk=cenv_admit(ctx,context,tx,before.cycle,"recovery")?;
    let mode=if let Reconciliation::Committed(_)=reconcile(ctx,tx)? {
        "READY_ADOPTED"
    }else{
        let(mut lease,actual)=resume_unprepared(&ctx.store(),ctx.authority_identity(),tx).map_err(|e|e.to_string())?;
        require(actual==intent && lease.payload().map_err(|e|e.to_string())?==bytes,"CENV1 recovery predecessor changed")?;
        // A missing result is a read-only refusal; do not restore an organism merely to discover it.
        let saved=if intent.native_operation==0{None}else{Some(cenv_load_result(ctx,&before,&intent)?)};
        let state=State::decode(ctx,&before)?;
        let mut r=Resident{lease:Some(lease),image:before,state:Some(state),poisoned:false};
        if intent.native_operation==0 {
            let next=entered_image_request(ctx,&r.image,&intent.request)?;
            require(intent.origin_epoch==next.generation,"CENV1 metadata recovery epoch")?;
            let payload=next.encode()?;let cycle=next.cycle;
            r.commit_image(ctx,&intent,next,payload.clone(),digest(&payload),crash,cycle,"enter_after_prepare")?;
            "METADATA_ADOPTED"
        }else{
            let event=saved.ok_or("CENV1 missing prevalidated saved result")?;
            let next=next_image(ctx,&r.image,&event)?;
            r.state=Some(State::from_body(ctx,&next)?);
            r.commit(ctx,&intent,&event,crash)?;
            "COMPLETE_RESULT_ADOPTED"
        }
    };
    let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|e.to_string())?;
    let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
    image.check_executable()?;materialize_committed_event(ctx,&mut lease,&image)?;
    let result=json!({"schema":"cenv1-recovery-v1","status":mode,"transaction":tx,"cycle":image.cycle,
        "history_sha256":hex(&image.history_sha256),"body_sha256":hex(&image.body_sha256),
        "native_calls":0,"environment_transition_calls":0,"learner_update_calls":0,"new_births":0,
        "counter_source":"by_construction_not_instrumented"});
    let path=ctx.root.join("recoveries").join(format!("cenv_t{tx:010}.json"));
    if path.exists(){let old:Value=serde_json::from_slice(&read(&path,CENV_FILE_CAP)?).map_err(|e|e.to_string())?;
        require(old==result,"CENV1 recovery report conflict")?;
    }else{json_new(&path,&result)?;}
    disk.finish()?;Ok(Some(result))
}
fn cenv_verify_committed(ctx:&Ctx)->Result<Value,String>{
    let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|e.to_string())?;
    let image=Image::decode(ctx,&lease.payload().map_err(|e|e.to_string())?)?;
    let context=image.cenv_v1.as_ref().ok_or("no CENV1 committed context")?;
    image.verify_history(ctx)?;
    let anchor_bytes=image.event_bytes(ctx,436)?;
    require(digest(&anchor_bytes)==context.source_history_sha256,"CENV1 reader anchor")?;
    let anchor:Value=serde_json::from_slice(&anchor_bytes).map_err(|e|e.to_string())?;
    let base=load_graph_checkpoint(ctx,&anchor)?;
    let mut records=Vec::new();
    for cycle in 437..=image.cycle {
        let event:Value=serde_json::from_slice(&image.event_bytes(ctx,cycle)?).map_err(|e|e.to_string())?;
        require(event["cenv_context_v1"]["context_sha256"]==context.hash()?
            && event["cenv_context_v1"]["activation_id"]==context.environment.activation_id,
            "CENV1 reader context/event conflict")?;
        let r:graph::EnvironmentTransition=serde_json::from_value(event["environment_v1"].clone()).map_err(|e|e.to_string())?;
        let g=load_graph_checkpoint(ctx,&event)?;
        g.check_environment_context(Some(&context.environment))?;
        require(g.environment_transition()==Some(&r),"CENV1 reader graph/event conflict")?;
        records.push(r);
    }
    // Loop length comes only from clean HEAD; no option to request or display a future draw.
    base.verify_environment_prefix(&context.environment,&records)?;
    Ok(json!({"status":"CENV1_COMMITTED_PREFIX_VERIFIED","through":image.cycle,"draws":records.len(),
        "head_revision":lease.head().revision,"native_calls":0,"future_draws_requested":0,
        "scope":"saved-prefix reader; shares pinned Uniforms implementation, not an independent RNG implementation"}))
}
