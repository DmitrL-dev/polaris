// LIFECORE1: one explicit funded owner; no new learning rule or owner-token import.
fn runtime_plan(ctx:&Ctx)->Result<Value,String>{
    require(ctx.kind=="astra1","runtime plan requires astra1")?;
    let p=ctx.parent().ok_or("native parent missing")?;
    Ok(json!({"schema":"lifecore1-plan-v1","kind":ctx.kind,"identity":hex(&ctx.identity()),"root":ctx.root,
        "grant_id":ASTRA_GRANT,"initial_external_atp":40,"horizon":400,"native_births_executed":0,
        "territory":{"label":ctx.label(),"index":ctx.index()},"generation":ctx.generation(),
        "parent":{"kind":p.kind,"root":p.root,"identity":hex(&p.identity())},
        "profile":"NLINEAGE1 lg3 / NSWAP1 Self2; same learned heritage and graph seeds",
        "repair":"existing paid intent executor; 2 ATP per replacement; no learner update from repair",
        "native_seed":ctx.seed("native"),"funding_state":"not created by plan",
        "planning_price":"model transitions counted in events; actual CPU/wall/RSS in recorder; no invented ATP tariff"}))
}

fn runtime_evaluate(ctx:&Ctx,g:&mut graph::GraphLife,ep:&port::Endpoint,epoch:u64,op:u64,t:usize,log:&mut Vec<Value>){
    let mut ticks=0;
    let change=nl_evaluate_counted(g,ep,ctx.identity(),epoch,op,ctx.index(),t,ctx.is_heir(),&mut ticks);
    if ctx.kind=="astra1" {log.push(json!({"for_cycle":t,"model_transitions":ticks,"change":change,
        "policy_after":g.lineage_flags(),"framework":"fixed researcher-provided eight-policy menu"}));}
}

/// Read an authenticated native parent, predict one known graph world without birthing a native child.
/// This creates no Lease, body, grant, endpoint capability or new production history.
fn runtime_forecast(ctx:&Ctx,out:&Path)->Result<Value,String>{
    require(ctx.kind=="astra1","forecast requires astra1")?;
    let parent=ctx.parent().ok_or("parent")?;
    let(image,state)=finished_parent(&parent)?;
    fs::create_dir(out).map_err(|e|e.to_string())?;
    let mut g=graph::GraphLife::birth(ctx.label(),ctx.index(),ctx.generation(),Some(&state.glife.heritage_with_belief()));
    require(g.lineage_flags()==[true,false,false],"unexpected inherited policy")?;
    let mut ep=port::Endpoint::new(ctx.identity());
    let mut file=OpenOptions::new().write(true).create_new(true).open(out.join("TICKS.jsonl")).map_err(|e|e.to_string())?;
    let(mut op,mut ticks,mut repairs,mut fees)=(0u64,0u64,0u64,0.0f64);
    let mut changes=Vec::new();
    while !g.dead()&&g.t()<400 {
        let t=g.t()+1;
        if (t-1)%25==0 {if let Some(c)=nl_evaluate_counted(&mut g,&ep,ctx.identity(),0,op,ctx.index(),t,true,&mut ticks){changes.push(c);}}
        let flags=g.lineage_flags();let atp_before=g.atp();op+=1;
        let auth=intent_executor::Authority{identity:ctx.identity(),epoch:0,operation:op};
        let(s,_,x)=intent_executor::cycle_timed(&mut g,&mut ep,auth,None,&mut |_,_,_|Ok(()),true)?;
        let maintain=x.repair.is_some();repairs+=u64::from(maintain);fees+=f64::from(x.fee);
        let row=json!({"cycle":t,"action":s.action,"atp_before":atp_before,"atp_after":g.atp(),"flags":flags,"maintain":maintain});
        writeln!(file,"{row}").map_err(|e|e.to_string())?;
    }
    file.sync_all().map_err(|e|e.to_string())?;
    let result=json!({"status":"FORECAST_ONLY","k":ctx.index(),"cycle":g.t(),"dead":g.dead(),"atp":g.atp(),
        "repairs":repairs,"repair_fees":fees,"inspects":g.now().inspects,"harvests":g.now().harvests,
        "model_transitions":ticks,"policy_changes":changes,"native_births":0,"native_run_cycle":0,"graph_simulated_lives":1,"fresh_worlds":0,
        "source_parent":{"identity":hex(&parent.identity()),"cycle":image.cycle,"history_sha256":hex(&image.history_sha256)},
        "interpretation":"known-world integration prediction, not fresh scientific evidence"});
    json_new(&out.join("RESULT.json"),&result)?;Ok(result)
}

fn runtime_verify_forecast(out:&Path,expected:&Path)->Result<Value,String>{
    let actual=read(&out.join("TICKS.jsonl"),1024*1024)?;
    let prior=read(expected,1024*1024)?;
    let rows=|b:&[u8]|->Result<Vec<Value>,String>{b.split(|x|*x==b'\n').filter(|x|!x.is_empty()).map(|x|serde_json::from_slice(x).map_err(|e|e.to_string())).collect()};
    let(a,b)=(rows(&actual)?,rows(&prior)?);
    require(a.len()==400&&a==b,"prepared forecast differs from accepted native lineage prediction")?;
    Ok(json!({"status":"FORECAST_EXACT","matched_rows":a.len(),"expected_sha256":hex(&digest(&prior)),"actual_sha256":hex(&digest(&actual)),"comparison":"all saved row fields, no tolerance"}))
}
