// Compiled only with astra-saved-recovery-proof. This command never receives an execution Lease.
fn probe_predecessor(ctx:&Ctx,tx:u64)->Result<Resident,String>{
    let inspected=native_restart_authority_v1::inspect_invocation(&ctx.store(),ctx.identity(),tx)
        .map_err(|e|format!("inspect retained intent: {e}"))?;
    let intent=inspected.invocation.ok_or("retained invocation missing")?;
    let h=intent.before;
    let p=ctx.store().join("payloads").join(format!("r{}_o{}_{}.payload",h.revision,h.last_operation,hex(&h.payload_sha256)));
    let bytes=read(&p,MAX_PAYLOAD_BYTES)?;
    require(bytes.len() as u64==h.payload_size && digest(&bytes)==h.payload_sha256,"saved predecessor payload")?;
    let image=Image::decode(ctx,&bytes)?;
    require(intent.transaction==tx,"saved invocation binding")?;
    validate_adoption_invocation(&image,&intent)?;
    let state=State::decode(ctx,&image)?;
    Ok(Resident{lease:None,image,state:Some(state),poisoned:false})
}
fn probe_error<T>(r:Result<T,String>,name:&str,expected:&str)->Result<Value,String>{
    let err=r.err().ok_or_else(||format!("negative accepted: {name}"))?;
    require(err==expected,&format!("wrong refusal for {name}: {err}"))?;
    Ok(json!({"case":name,"status":"PASS","refusal":err}))
}
fn saved_adoption_probe(ctx:&Ctx,out:&Path)->Result<Value,String>{
    require(ctx.kind=="astra1" && !out.starts_with(&ctx.root),"probe namespace")?;
    fs::create_dir(out).map_err(|e|e.to_string())?;
    let mut cases=Vec::new();
    for t in [1usize,5,6,25,26,129,400] {
        let expected_bytes=read(&ctx.event_path(t),1024*1024)?;
        let expected:Value=serde_json::from_slice(&expected_bytes).map_err(|e|e.to_string())?;
        let tx=expected["operation"].as_u64().ok_or("operation")?;
        let pair=[expected["body_sha256"].as_str().ok_or("body")?.to_string(),
            expected["graph_checkpoint"]["sha256"].as_str().ok_or("graph")?.to_string()];
        let mut baseline=probe_predecessor(ctx,tx)?;
        require(baseline.lease.is_none() && baseline.image.cycle+1==t,"probe has no Lease; cycle")?;
        let mut reverse=probe_predecessor(ctx,tx)?;
        let (actual,adopted)=baseline.adopt_saved_orphan(ctx,tx,&pair)?.ok_or("no adoption")?;
        json_new(&out.join(format!("t{t:04}_ACTUAL.json")),&serde_json::from_slice::<Value>(&actual).map_err(|e|e.to_string())?)?;
        require(adopted==pair && actual==expected_bytes,&format!("t={t}: complete saved event differs"))?;
        let (other,other_pair)=reverse.adopt_saved_orphan(ctx,tx,&[pair[1].clone(),pair[0].clone()])?.ok_or("reverse no adoption")?;
        require(other==actual && other_pair==adopted,"pair order changed result")?;
        require(baseline.lease.is_none() && reverse.lease.is_none(),"probe acquired Lease")?;
        let record=json!({"cycle":t,"transaction":tx,"status":"PASS","event_sha256":hex(&digest(&actual)),
            "full_event_byte_equal":true,"reversed_pair_byte_equal":true,"pair":adopted,
            "native_calls":0,"production_commits":0,"new_births":0});
        json_new(&out.join(format!("t{t:04}_CHECK.json")),&record)?;cases.push(record);
    }
    // Fixed t=6 has a genuine preceding receipt and a non-Idle effect after repair.
    let expected:Value=serde_json::from_slice(&read(&ctx.event_path(6),1024*1024)?).map_err(|e|e.to_string())?;
    let tx=expected["operation"].as_u64().ok_or("operation")?;
    let mut prior=probe_predecessor(ctx,tx)?;
    let b=expected["body_sha256"].as_str().ok_or("body")?.to_string();
    let g=expected["graph_checkpoint"]["sha256"].as_str().ok_or("graph")?.to_string();
    let gb=chunks::load(&ctx.root,unhex(&g)?,orphan_length(ctx,&g)?)?;
    let gs=vec![(g.clone(),gb.clone())];let addresses=vec![b.clone(),g.clone()];
    let id=hex(&ctx.identity());let history=hex(&prior.image.history_sha256);
    let timed=prior.image.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE);
    let mut controls=Vec::new();
    let unresolved="RECOVER_A1: orphan evidence unresolved; no native retry";
    controls.push(probe_error(select_adoption_pair(&"00".repeat(32),6,&history,timed,&gs,&addresses),"foreign_owner",unresolved)?);
    controls.push(probe_error(select_adoption_pair(&id,6,&"00".repeat(32),timed,&gs,&addresses),"wrong_predecessor",unresolved)?);
    controls.push(probe_error(select_adoption_pair(&id,7,&history,timed,&gs,&addresses),"wrong_cycle",unresolved)?);
    controls.push(probe_error(select_adoption_pair(&id,6,&history,timed,&gs,&[g.clone()]),"missing_body_reference",unresolved)?);
    controls.push(probe_error(select_adoption_pair(&id,6,&history,timed,&gs,&[b.clone(),g.clone(),"11".repeat(32)]),
        "unaccounted_orphan","RECOVER_A1: unaccounted orphan evidence")?);
    let mut corrupted=gb.clone();corrupted[0]^=1;
    controls.push(probe_error(select_adoption_pair(&id,6,&history,timed,&[(g.clone(),corrupted)],&addresses),"corrupt_graph",unresolved)?);
    let binding=graph::GraphBinding{identity:id.clone(),cycle:6,previous_history_sha256:history.clone(),body_sha256:b.clone()};
    let graph=graph::GraphLife::checkpoint_decode_timed(&gb,&binding,&g,timed)?;
    let alternative_body="00".repeat(32);
    let alternative=graph.checkpoint_encode_timed(&graph::GraphBinding{body_sha256:alternative_body.clone(),..binding},timed)?;
    let alternate_hash=hex(&digest(&alternative));
    controls.push(probe_error(select_adoption_pair(&id,6,&history,timed,
        &[(g.clone(),gb),(alternate_hash.clone(),alternative)],
        &[b.clone(),g.clone(),alternative_body,alternate_hash]),"ambiguous_pairs","RECOVER_A1: multiple bound orphan pairs")?);
    require(select_adoption_pair(&id,6,&history,timed,&[],&[])?.is_none(),"empty set is not absence")?;
    controls.push(json!({"case":"empty_candidates","status":"PASS","result":"NONE; not a proof of external NOT_APPLIED"}));
    let initial=hex(&prior.image.birth_graph_checkpoint_v1.as_ref().ok_or("initial graph")?.sha256);
    require(exclude_initial_graph(&prior.image,vec![initial,b.clone(),g.clone()])==addresses,"birth graph treated as orphan")?;
    controls.push(json!({"case":"initial_graph_is_referenced","status":"PASS"}));
    let mut altered=native_restart_authority_v1::inspect_invocation(&ctx.store(),ctx.identity(),tx)
        .map_err(|e|e.to_string())?.invocation.ok_or("retained invocation missing")?;
    altered.request[0]^=1;
    controls.push(probe_error(validate_adoption_invocation(&prior.image,&altered),"wrong_invocation_request",
        "not an NINATIVE1 invocation; no implicit migration of pending work")?);
    let state=prior.state.as_mut().ok_or("state")?;
    let mut f=state.glife.lineage_flags();let old=f;f[0]=!f[0];state.glife.set_lineage_flags(f);
    require(state.glife.lineage_flags()!=old,"late mutation inert")?;
    controls.push(probe_error(prior.adopt_saved_orphan(ctx,tx,&addresses),"late_policy_mutation","OUTCOME_RECEIPT: full pending state binding")?);
    require(cases.len()==7 && controls.len()==11,"fixed case/control inventory")?;
    let result=json!({"status":"SAVED_ADOPTION_PROBE_PASS","saved_cases":cases,"controls":controls,
        "native_calls":0,"production_commits":0,"new_births":0,
        "scope":"existing LIFECORE1 bodies and authenticated invocations; in-memory graph replay; no actual crash, recovery commit or new native continuation",
        "zero_call_evidence":"probe calls adopt_saved_orphan directly on Resident with lease=None; it never invokes advance, run_cycle, init or commit"});
    json_new(&out.join("RESULT.json"),&result)?;Ok(result)
}
