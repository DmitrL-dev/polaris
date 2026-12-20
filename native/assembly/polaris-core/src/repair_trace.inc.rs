// NREPAIR1: the only authority remains the live Lease; phase records are evidence only.
fn execution_request(image:&Image)->Vec<u8>{
    execution_request_for(image,if image.executor_profile_v1.as_deref()==Some(intent_executor::TIMED_PROFILE){intent_executor::TIMED_PROFILE}else{intent_executor::PROFILE}).expect("validated execution profile")
}
fn execution_request_for(image:&Image,profile:&str)->Result<Vec<u8>,String>{
    let atp=START_ATP-image.base_cost+image.graph_net;
    let mut request=match profile {
        paid::PROFILE=>Ok(format!("NREPAIR1 cycle {} repair {}",image.cycle+1,image.endpoint.wants_repair((atp-1.0).max(0.0))).into_bytes()),
        intent_executor::PROFILE|intent_executor::TIMED_PROFILE=>Ok(format!("NINATIVE1 cycle {} profile {} endpoint {} atp_bits {}",image.cycle+1,
            profile,hex(&digest(&serde_json::to_vec(&image.endpoint).map_err(|e|e.to_string())?)),atp.to_bits()).into_bytes()),
        _=>Err::<Vec<u8>,String>("unknown execution request profile".into()),
    }?;
    if let Some(c)=&image.continuation_v1 {request.extend_from_slice(format!(" continuation {}",c.hash()?).as_bytes());}
    if let Some(w)=&image.thinking_window_v1 {request.extend_from_slice(format!(" thinking {}",w.hash()?).as_bytes());}
    if let Some(c)=&image.cenv_v1 {request.extend_from_slice(format!(" cenv {}",c.hash()?).as_bytes());}
    Ok(request)
}
fn record_repair_phase(ctx:&Ctx,cycle:usize,tx:u64,epoch:u64,source:[u8;32],g:&graph::GraphLife,
    endpoint:&port::Endpoint,r:&port::RepairReceipt,crash:&Crash)->Result<(),String>{
    require(r.id==tx,"repair uses the same lease operation")?;
    let dir=ctx.root.join("repair_attempts");
    match fs::create_dir(&dir){
        Ok(())=>{fs::File::open(&ctx.root).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;},
        Err(e) if e.kind()==std::io::ErrorKind::AlreadyExists=>{
            require(fs::symlink_metadata(&dir).map_err(|e|e.to_string())?.is_dir(),"repair audit directory")?;
        },
        Err(e)=>return Err(e.to_string()),
    }
    let ns=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e|e.to_string())?.as_nanos();
    let stage=format!("{:?}",r.stage);
    json_new(&dir.join(format!("t{tx}_pid{}_ns{ns}_{stage}.json",std::process::id())),&json!({
        "schema":"nrepair1-provisional-phase-v1","canonical":false,"identity":hex(&ctx.identity()),
        "cycle":cycle,"transaction":tx,"epoch":epoch,"source_history_sha256":hex(&source),
        "unix_time_ns":ns.to_string(),"display_timezone":"UTC+10","repair":r,"endpoint":endpoint,
        "graph_atp":g.atp(),"hm_sha256":g.receipt_hm_hash()?,
        "meaning":"in-memory model phase; accepted only if the same Lease publishes HEAD; never an action permit"}))?;
    let point=match r.stage {port::Stage::Paid=>"repair_after_paid",port::Stage::Constructed=>"repair_after_constructed",_=>"repair_activated"};
    if let Some((at,p))=crash {
        if (*at==0 || *at==cycle) && p==point {
            eprintln!("NRGRAPH10_INJECTED_CRASH cycle={cycle} point={point}");std::process::abort();
        }
    }
    Ok(())
}
