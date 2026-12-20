// Prospective learner timing. No native effect, receipt replay, funding or world reset.
fn entry_request(before:&Image,migrate:bool)->Result<String,String>{
    let epoch=before.generation.checked_add(1).ok_or("epoch overflow")?;
    Ok(if migrate {format!("NHTNATIVE1 migrate cycle {} epoch {} history {} profile {}",
        before.cycle,epoch,hex(&before.history_sha256),intent_executor::TIMED_PROFILE)}
        else{format!("NRGRAPH10 enter epoch {epoch}")})
}
fn entered_image_request(ctx:&Ctx,before:&Image,request:&[u8])->Result<Image,String>{
    if let Some(c)=cenv_from_request(request)? {return cenv_entered(ctx,before,&c);}
    if before.cenv_v1.is_some(){require(request==entry_request(before,false)?.as_bytes(),"CENV1 migration/Think entry is HOLD")?;}
    if let Some(w)=thinking_from_request(request)? {return thinking_entered(ctx,before,&w);}
    if let Some(c)=continuation_from_request(request)? {return continuation_entered(ctx,before,&c);}
    let ordinary=entry_request(before,false)?;
    let migration=entry_request(before,true)?;
    let migrate=request==migration.as_bytes();
    require(migrate || request==ordinary.as_bytes(),"unknown entry request")?;
    if migrate {
        require(ctx.kind=="mchild" && before.cycle>0,"timing migration requires existing HMix child")?;
        require(before.executor_profile_v1.as_deref()==Some(intent_executor::PROFILE),"timing migration requires legacy intent profile; no repeat")?;
        before.endpoint.validate(ctx.identity(),before.generation).map_err(|e|format!("timing pending/authority {e:?}"))?;
    }
    let mut next=entered_image(ctx,before)?;
    if migrate {next.executor_profile_v1=Some(intent_executor::TIMED_PROFILE.into());}
    Ok(next)
}
fn timing_contract_check(ctx:&Ctx)->Result<Value,String>{
    let r=Resident::load(ctx)?;
    require(ctx.kind=="mchild" && r.image.cycle==32,"fixed timing qualification input")?;
    let before=r.image.encode()?;
    let request=entry_request(&r.image,true)?;
    let next=entered_image_request(ctx,&r.image,request.as_bytes())?;
    let plain=entered_image(ctx,&r.image)?;
    let mut projected=Image::decode(ctx,&next.encode()?)?;
    projected.executor_profile_v1=r.image.executor_profile_v1.clone();
    require(projected.encode()?==plain.encode()?,"migration changes only profile beyond ordinary entry")?;
    require(next.body_sha256==r.image.body_sha256 && next.history_sha256==r.image.history_sha256
        && next.base_cost==r.image.base_cost && next.graph_net==r.image.graph_net && next.cycle==r.image.cycle,
        "migration preserves body/history/ledger/time")?;
    require(entered_image_request(ctx,&next,entry_request(&next,true)?.as_bytes()).is_err(),"repeated migration accepted")?;
    require(entered_image_request(ctx,&r.image,b"unknown").is_err(),"unknown request accepted")?;
    let mut bad=Image::decode(ctx,&before)?;
    bad.executor_profile_v1=Some("unknown-timing-profile".into());
    require(Image::decode(ctx,&bad.encode()?).is_err(),"unknown profile accepted")?;
    let normal=entered_image_request(ctx,&next,entry_request(&next,false)?.as_bytes())?;
    require(normal.executor_profile_v1==next.executor_profile_v1,"restart lost timing profile")?;
    let state=&r.state.as_ref().ok_or("state")?.glife;
    require(state.supports_receipt_timing(),"not HMix child")?;
    let event:Value=serde_json::from_slice(&r.image.event_bytes(ctx,32)?).map_err(|e|e.to_string())?;
    let binding=graph_binding(ctx,&event)?;
    let old=state.checkpoint_encode(&binding)?;
    let new=state.checkpoint_encode_timed(&binding,true)?;
    require(hex(&digest(&old))==event["graph_checkpoint"]["sha256"],"old mechanism changed")?;
    require(graph::GraphLife::checkpoint_decode(&new,&binding,&hex(&digest(&new))).is_err(),"new mechanism accepted as old")?;
    require(graph::GraphLife::checkpoint_decode_timed(&old,&binding,&hex(&digest(&old)),true).is_err(),"old mechanism accepted as new")?;
    let restored=graph::GraphLife::checkpoint_decode_timed(&new,&binding,&hex(&digest(&new)),true)?;
    require(restored.checkpoint_witness()?==state.checkpoint_witness()?,"new encoding changed state")?;
    require(before==r.image.encode()?,"read-only controls mutated image")?;
    require(execution_request_for(&r.image,intent_executor::PROFILE)?
        !=execution_request_for(&r.image,intent_executor::TIMED_PROFILE)?,"execution request does not bind timing")?;
    Ok(json!({"status":"TIMING_CONTRACT_PASS","source_cycle":32,"native_calls":0,"new_births":0,
        "migration_only_profile_plus_epoch":true,"restart_retains_profile":true,
        "repeat_refused":true,"unknown_request_refused":true,"unknown_profile_refused":true,
        "codec_cross_profile_refused":2,"full_state_preserved":true,"old_graph_exact":true,
        "execution_request_binds_profile":true,"candidate_profile":intent_executor::TIMED_PROFILE}))
}
