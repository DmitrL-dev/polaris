// Private, model-only qualification. No native step, commit, entry or repair record writer.
fn continuity_refusal<T>(r:Result<T,String>,name:&str)->Result<Value,String>{
    let e=r.err().ok_or_else(||format!("missing refusal: {name}"))?;
    Ok(json!({"case":name,"status":"PASS","refusal":e}))
}
fn continuity_graph_corruption(bytes:&[u8],binding:&graph::GraphBinding,profile:Option<&str>)->Result<(),String>{
    let mut v:ciborium::Value=ciborium::from_reader(bytes).map_err(|e|e.to_string())?;
    let ciborium::Value::Map(root)=&mut v else{return Err("CBOR root".into())};
    let (_,state)=root.iter_mut().find(|(k,_)|k.as_text()==Some("state")).ok_or("CBOR state")?;
    let ciborium::Value::Map(state)=state else{return Err("CBOR state map".into())};
    state.retain(|(k,_)|k.as_text()!=Some("clock_v1"));
    if let Some(p)=profile {state.push((ciborium::Value::Text("clock_v1".into()),ciborium::Value::Map(vec![
        (ciborium::Value::Text("profile".into()),ciborium::Value::Text(p.into()))])));}
    let mut b=Vec::new();ciborium::ser::into_writer(&v,&mut b).map_err(|e|e.to_string())?;
    graph::GraphLife::checkpoint_decode_timed(&b,binding,&hex(&digest(&b)),true).map(|_|())
}
struct ContinuityShadow {g:graph::GraphLife,image:Image,event:Vec<u8>,op:u64}
fn shadow_step(ctx:&Ctx,s:&mut ContinuityShadow,restart:bool)->Result<(Value,Vec<u8>),String>{
    let cycle=s.g.t()+1;
    s.image.check_run(s.g.t(),1,s.g.dead())?;
    s.image.check_graph_context(&s.g)?;
    let anchor=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
        cycle:s.image.cycle,current_epoch:s.image.generation,history_sha256:hex(&s.image.history_sha256),body_sha256:hex(&s.image.body_sha256)};
    let receipt=s.g.receipt_from_committed(&anchor,&s.event)?;
    let before=s.g.atp();let flags=s.g.lineage_flags();
    let mut endpoint:port::Endpoint=serde_json::from_value(json!(s.image.endpoint)).map_err(|e|e.to_string())?;
    s.op+=1;
    let auth=intent_executor::Authority{identity:ctx.identity(),epoch:s.image.generation,operation:s.op};
    let prior_binding=graph_binding(ctx,&serde_json::from_slice::<Value>(&s.event).map_err(|e|e.to_string())?)?;
    let prior_bytes=s.g.checkpoint_encode_timed(&prior_binding,true)?;
    let prior=graph::GraphLife::checkpoint_decode_timed(&prior_bytes,&prior_binding,&hex(&digest(&prior_bytes)),true)?;
    let(st,consumption,execution)=intent_executor::cycle_with_clock(&mut s.g,&mut endpoint,auth,
        Some((&anchor,&s.event,&receipt)),&mut |_,_,_|Ok(()),true,s.image.clock())?;
    let mut deliberation=Vec::new();
    if !s.g.dead() && cycle%25==0 {runtime_evaluate(ctx,&mut s.g,&endpoint,s.image.generation,s.op,cycle+1,&mut deliberation);}
    s.g.validate_consumption(&prior,&anchor,&s.event,consumption.as_ref().ok_or("missing consumption")?)?;
    let synthetic_body=digest(format!("LIFECONT1:MODEL_ONLY:NO_NATIVE_BODY:{cycle}").as_bytes());
    let binding=graph::GraphBinding{identity:hex(&ctx.identity()),cycle,
        previous_history_sha256:hex(&s.image.history_sha256),body_sha256:hex(&synthetic_body)};
    let graph_bytes=s.g.checkpoint_encode_timed(&binding,true)?;
    let native=(before-1.0).max(0.0);let after=s.g.atp().max(0.0);
    let mut event=json!({"scope":"SYNTHETIC_MODEL_ONLY_NO_NATIVE_BODY","cycle":cycle,"identity":hex(&ctx.identity()),
        "epoch":s.image.generation,"operation":s.op,"previous_sha256":hex(&s.image.history_sha256),
        "action":st.action,"atp_before_native":before,"atp_after_native":native,"atp_after_effect":after,
        "base_cost":before-native,"graph_net":after-native,"graph":graph_view(&st),"dead":s.g.dead(),
        "endpoint_after":endpoint,"execution_v1":execution,"body_sha256":hex(&synthetic_body),"body_bytes":0,
        "graph_checkpoint":{"schema":"polaris-graph-checkpoint-v1","sha256":hex(&digest(&graph_bytes)),"bytes":graph_bytes.len()},
        "receipt_consumption":consumption,"deliberation":deliberation,"active_policy":flags,"next_policy":s.g.lineage_flags()});
    s.image.continuation_event(&mut event)?;
    let bytes=serde_json::to_vec_pretty(&event).map_err(|e|e.to_string())?;
    s.image=next_image(ctx,&s.image,&bytes)?;
    s.event=bytes;
    if restart {
        s.image=Image::decode(ctx,&s.image.encode()?)?;
        s.g=graph::GraphLife::checkpoint_decode_timed(&graph_bytes,&binding,&hex(&digest(&graph_bytes)),true)?;
        s.image.check_graph_context(&s.g)?;
    }
    Ok((event,graph_bytes))
}
fn continuation_probe(ctx:&Ctx,out:&Path)->Result<Value,String>{
    require(ctx.kind=="astra1" && !out.starts_with(&ctx.root),"continuity probe namespace")?;
    fs::create_dir(out).map_err(|e|e.to_string())?;
    let mut resident=Resident::load(ctx)?;
    let h=resident.lease.as_ref().ok_or("lease")?.head();
    let original=resident.image.encode()?;
    require(digest(&original)==h.payload_sha256 && resident.image.cycle==400,"original Image byte exact/current400")?;
    drop(resident.lease.take());
    let state=resident.state.as_ref().ok_or("state")?;
    require(!state.dead && state.glife.atp()==198.0 && state.glife.clock_profile().is_none(),"fixed alive198 input")?;
    let mut historical=Vec::new();
    for cycle in 1..=400 {
        let b=resident.image.event_bytes(ctx,cycle)?;
        let v:Value=serde_json::from_slice(&b).map_err(|e|e.to_string())?;
        let g=load_graph_snapshot(ctx,&v)?;
        let binding=graph_binding(ctx,&v)?;
        let bytes=g.checkpoint_encode_timed(&binding,true)?;
        require(hex(&digest(&bytes))==v["graph_checkpoint"]["sha256"] && bytes.len()==v["graph_checkpoint"]["bytes"].as_u64().ok_or("size")? as usize,"old graph byte exact")?;
        historical.push(json!({"cycle":cycle,"sha256":hex(&digest(&bytes)),"bytes":bytes.len()}));
    }
    json_new(&out.join("HISTORICAL_GRAPH_CODECS.json"),&json!(historical))?;
    let source_event=resident.image.event_bytes(ctx,400)?;
    let source_v:Value=serde_json::from_slice(&source_event).map_err(|e|e.to_string())?;
    let source_binding=graph_binding(ctx,&source_v)?;
    let source_graph=state.glife.checkpoint_encode_timed(&source_binding,true)?;
    let proposal=continuation_proposal(ctx,&resident.image,h,[0x31;32])?;
    let mut controls=vec![continuity_refusal(validate_continuation_head(ctx,&resident.image,h,&proposal),"unapproved_proposal")?];
    // This fixture is never written to OWNER_APPROVAL and is never used with a Lease.
    let mut fixture=proposal;fixture.approved=true;fixture.decision_id="MODEL_FIXTURE_NOT_OPERATOR_AUTHORITY".into();
    validate_continuation_head(ctx,&resident.image,h,&fixture)?;
    controls.push(continuity_refusal(require_executable(&fixture),"wrong_executable")?);
    for field in ["identity","body","history","revision","payload","epoch","through"] {
        let mut c=fixture.clone();
        match field {"identity"=>c.identity=[0;32],"body"=>c.source_body_sha256=[0;32],"history"=>c.source_history_sha256=[0;32],
            "revision"=>c.source_revision+=1,"payload"=>c.source_payload_sha256=[0;32],"epoch"=>c.source_epoch+=1,_=>c.through+=1}
        controls.push(continuity_refusal(validate_continuation_head(ctx,&resident.image,h,&c),field)?);
    }
    let request=fixture.request()?;
    let entered=entered_image_request(ctx,&resident.image,&request)?;
    let mut projected=Image::decode(ctx,&entered.encode()?)?;projected.continuation_v1=None;
    require(projected.encode()?==entered_image(ctx,&resident.image)?.encode()?,"entry differs beyond ordinary epoch/context")?;
    require(entered.body_sha256==resident.image.body_sha256 && entered.history_sha256==resident.image.history_sha256
        && entered.base_cost==resident.image.base_cost && entered.graph_net==resident.image.graph_net
        && entered.cycle==400 && entered.endpoint.damaged==resident.image.endpoint.damaged
        && entered.endpoint.uses==resident.image.endpoint.uses,"entry resets physical state/debt")?;
    controls.push(continuity_refusal(entered_image_request(ctx,&entered,&request),"repeated_entry")?);
    let mut bad_json=serde_json::to_value(&fixture).map_err(|e|e.to_string())?;bad_json["extra"]=json!(true);
    let mut bad_request=CONTINUATION_REQUEST.to_vec();bad_request.extend(serde_json::to_vec(&bad_json).map_err(|e|e.to_string())?);
    controls.push(continuity_refusal(continuation_from_request(&bad_request),"unknown_entry_field")?);
    controls.push(continuity_refusal(continuity_graph_corruption(&source_graph,&source_binding,Some("rolling399_after400")),"premature_clock400")?);
    require(execution_request(&entered)!=execution_request(&resident.image),"request lost continuation context")?;
    for (expected,count) in [(400,33),(usize::MAX,1),(400,usize::MAX)] {
        controls.push(continuity_refusal(entered.check_run(expected,count,false),&format!("admission_{expected}_{count}"))?);
    }
    entered.check_run(400,32,false)?;
    let mut boundary=Image::decode(ctx,&entered.encode()?)?;boundary.cycle=432;
    controls.push(continuity_refusal(boundary.check_run(432,1,false),"end432")?);
    // Reject a changed source before any dynamic state is advanced.
    let anchor=graph::ReceiptAnchor{identity:hex(&ctx.identity()),lineage:ctx.label().into(),territory_index:ctx.index(),
        cycle:400,current_epoch:entered.generation,history_sha256:hex(&entered.history_sha256),body_sha256:hex(&entered.body_sha256)};
    let mut damaged=source_event.clone();damaged[0]^=1;
    controls.push(continuity_refusal(state.glife.receipt_from_committed(&anchor,&damaged),"corrupt_source_receipt")?);
    let mut shadows=Vec::new();
    for _ in 0..2 {shadows.push(ContinuityShadow{g:graph::GraphLife::checkpoint_decode_timed(&source_graph,&source_binding,&hex(&digest(&source_graph)),true)?,
        image:Image::decode(ctx,&entered.encode()?)?,event:source_event.clone(),op:h.last_operation+1});}
    let mut rows=Vec::new();
    for _ in 0..32 {
        if shadows[0].g.dead(){break;}
        let(a,gb)=shadow_step(ctx,&mut shadows[0],false)?;
        let(b,gb2)=shadow_step(ctx,&mut shadows[1],true)?;
        require(a==b && gb==gb2 && shadows[0].image.encode()?==shadows[1].image.encode()?
            && shadows[0].g.checkpoint_witness()?==shadows[1].g.checkpoint_witness()?,"model restart divergence")?;
        if shadows[0].g.t()==401 {
            let binding=graph_binding(ctx,&a)?;
            let ep_before:port::Endpoint=serde_json::from_value(a["execution_v1"]["endpoint_before"].clone()).map_err(|e|e.to_string())?;
            let ep_after:port::Endpoint=serde_json::from_value(a["endpoint_after"].clone()).map_err(|e|e.to_string())?;
            controls.push(continuity_refusal(intent_validation::check(&ep_before,&ep_after,&a),"legacy_quote_validator401")?);
            let mut bad=a.clone();bad["continuation_v1"]["clock"]=json!({"profile":"fixed400"});
            controls.push(continuity_refusal(intent_validation::check_with_clock(&ep_before,&ep_after,&bad,fixture.clock.into()),"mismatched_quote_clock401")?);
            if !a["execution_v1"]["proposal"]["proposal"]["quote"].is_null(){
                let mut bad=a.clone();let q=&mut bad["execution_v1"]["proposal"]["proposal"]["quote"];
                q["funded"]=json!(!q["funded"].as_bool().ok_or("funded flag")?);
                controls.push(continuity_refusal(intent_validation::check_with_clock(&ep_before,&ep_after,&bad,fixture.clock.into()),"changed_quote_arithmetic401")?);
            }else{return Err("fixed401 quote counterexample absent".into());}
            controls.push(continuity_refusal(continuity_graph_corruption(&gb,&binding,None),"dropped_clock401")?);
            controls.push(continuity_refusal(continuity_graph_corruption(&gb,&binding,Some("unknown")),"unknown_clock401")?);
            controls.push(continuity_refusal(continuity_graph_corruption(&gb,&binding,Some("fixed400")),"fixed_clock401")?);
            let mut wrong=Image::decode(ctx,&shadows[0].image.encode()?)?;wrong.continuation_v1=None;
            controls.push(continuity_refusal(Image::decode(ctx,&wrong.encode()?),"missing_image_context401")?);
        }
        rows.push(a);
    }
    require(!rows.is_empty() && (shadows[0].g.t()==432 || shadows[0].g.dead()),"incomplete model window")?;
    require(original==resident.image.encode()? && resident.lease.is_none(),"probe changed source/acquired lease")?;
    json_new(&out.join("MODEL_ONLY_ROWS.json"),&json!(rows))?;
    json_new(&out.join("CONTROLS.json"),&json!(controls))?;
    let result=json!({"status":"CONTINUITY_CANDIDATE_PASS","historical_graphs_exact":400,"historical_image_exact":true,
        "entry_only_epoch_and_context":true,"model_rows":rows.len(),"model_replicas":2,"controls":controls.len(),
        "model_terminal_cycle":shadows[0].g.t(),"model_dead":shadows[0].g.dead(),"model_atp":shadows[0].g.atp(),
        "native_calls":0,"new_births":0,"production_commits":0,"external_atp":0,
        "scope":"private saved-state graph continuations; synthetic future body references; not a native life, recovery commit, or learning benefit",
        "not_run":["actual continuation entry","native401","native after_body discovery/reconcile","old executable reads new checkpoint"]});
    json_new(&out.join("RESULT.json"),&result)?;Ok(result)
}
