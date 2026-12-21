// Entire file is included only under cfg(test). No production CLI or deserialization creates this capability.
struct CenvQualificationCtx { historical_identity:[u8;32], authority_identity:[u8;32] }
// Enabled only for the explicit isolated order qualification. No production CLI switch.
fn cenv_capsule_order_point(ctx:&Ctx,cycle:usize,point:&str,pair:Value)->Result<(),String>{
    if ctx.qualification.is_none(){return Ok(());}
    cenv_qualification_tests::continuation_writer_fault(ctx,cycle,point)?;
    let cut=match std::env::var("CENV_CAPSULE_ORDER_CUT"){
        Ok(s)=>s,Err(std::env::VarError::NotPresent)=>return Ok(()),Err(e)=>return Err(e.to_string()),
    };
    require(matches!(cut.as_str(),"before_capsule"|"after_capsule") && cycle==437,"capsule order qualification bound")?;
    static START:std::sync::OnceLock<std::time::Instant>=std::sync::OnceLock::new();
    let elapsed=START.get_or_init(std::time::Instant::now).elapsed().as_nanos().to_string();
    let unix=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e|e.to_string())?.as_nanos().to_string();
    eprintln!("CENV_CAPSULE_ORDER {}",json!({"point":point,"cycle":cycle,"unix_ns":unix,
        "elapsed_ns":elapsed,"pair":pair,"authority_identity":hex(&ctx.authority_identity())}));
    if point==cut{crash_at(&Some((cycle,point.into())),cycle,point);}
    Ok(())
}
fn cenv_qualification_ctx(kind:&str)->Result<Ctx,String>{
    require(matches!(kind,"astra1"|"lg2"),"qualification kind")?;
    require(!Path::new("/nonexistent/polaris-fixtures").exists() && !Path::new("/Users").exists(),"qualification requires private filesystem")?;
    let mut ctx=Ctx::new(kind)?;
    ctx.root=PathBuf::from(format!("/work/owners/{kind}"));
    require(fs::canonicalize(&ctx.root).map_err(|e|e.to_string())?==ctx.root,"qualification canonical root")?;
    // The export changes the fixture path. Bind history to the original seed
    // metadata before opening any test lease under the isolated root.
    let seed=read(&ctx.root.join("SEED.json"),4096)?;
    let expected=match kind {
        "lg2"=>"ad30f38246f92fc8d24a35f04d735f857e99dc0faa55c0eb0202a6d2edf82ae6",
        "astra1"=>"b3a9dbff030cce84f58b62c3065f071991ce14163688a84d1d9cc18aa09e9f9d",
        _=>return Err("qualification kind".into()),
    };
    require(hex(&digest(&seed))==expected,"qualification seed metadata")?;
    let meta:Value=serde_json::from_slice(&seed).map_err(|e|e.to_string())?;
    let historical_identity=unhex(meta["identity"].as_str().ok_or("seed identity")?)?;
    let authority_identity=digest(format!("CENV1-QUALIFICATION-LEASE-v1|{}|{}",ctx.root.display(),hex(&historical_identity)).as_bytes());
    require(authority_identity!=historical_identity,"qualification authority separation")?;
    ctx.qualification=Some(CenvQualificationCtx{historical_identity,authority_identity});Ok(ctx)
}
fn cenv_qualification_mark(ctx:&Ctx,call:&str,cycle:usize,transaction:u64)->Result<(),String>{
    if ctx.qualification.is_none(){return Ok(());}
    require(ctx.kind=="astra1" && cycle==437,"qualification current action bound")?;
    let mut f=OpenOptions::new().create(true).append(true).open("/work/CALLS.jsonl").map_err(|e|e.to_string())?;
    writeln!(f,"{}",json!({"call":call,"cycle":cycle,"transaction":transaction,
        "authority_identity":hex(&ctx.authority_identity())})).map_err(|e|e.to_string())?;
    f.sync_all().map_err(|e|e.to_string())?;
    File::open("/work").and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
mod cenv_qualification_tests {
    use super::*;
    fn context(ctx:&Ctx)->Result<CenvContext,String>{
        let exe=executable_digest()?;
        let freeze=digest(&read(Path::new("/control/SOURCE_FREEZE.sha256"),128*1024)?);
        let entropy=CenvEntropyRecord{purpose:graph::EnvironmentPurpose::Qualification,
            schema:"polaris-cenv1-entropy-v2".into(),identity:hex(&ctx.identity()),source_cycle:436,
            source_event_sha256:CENV_SOURCE_EVENT.into(),source_body_sha256:CENV_SOURCE_BODY.into(),
            profile:graph::CENV_PROFILE.into(),probability_numerator:1,probability_denominator:200,
            nonce_hex:"31".repeat(32),first_source_freeze_sha256:hex(&freeze),first_executable_sha256:hex(&exe)};
        let raw=serde_json::to_vec(&entropy).map_err(|e|e.to_string())?;
        let mut environment=graph::EnvironmentSpec{schema:"polaris-cenv1-environment-spec-v2".into(),
            purpose:graph::EnvironmentPurpose::Qualification,profile:graph::CENV_PROFILE.into(),
            identity:hex(&ctx.identity()),anchor_cycle:436,anchor_event_sha256:CENV_SOURCE_EVENT.into(),
            anchor_body_sha256:CENV_SOURCE_BODY.into(),entropy_record_sha256:hex(&digest(&raw)),
            activation_id:String::new(),probability_numerator:1,probability_denominator:200};
        environment.activation_id=hex(&environment.digest()?);
        Ok(CenvContext{schema:"polaris-cenv1-context-v1".into(),identity:ctx.identity(),source_cycle:436,source_epoch:16,
            source_revision:1,source_operation:454,source_payload_sha256:unhex(CENV_SOURCE_PAYLOAD)?,
            source_body_sha256:unhex(CENV_SOURCE_BODY)?,source_history_sha256:unhex(CENV_SOURCE_EVENT)?,
            source_graph_sha256:unhex(CENV_SOURCE_GRAPH)?,environment,entropy_record_bytes:raw,through:836,
            executable_sha256:exe,qualification_sha256:freeze,decision_id:"ISOLATED-CENV1-RECOVERY-001".into(),
            approved:true,new_births:0,external_atp:0,disk_step_cap_bytes:CENV_STEP_CAP,missing_result_recompute_limit:1})
    }
    fn bootstrap(ctx:&Ctx)->Result<(),String>{
        require(!ctx.store().exists(),"qualification never reuses authority namespace")?;
        let raw=read(&ctx.root.join("SEED.payload"),MAX_PAYLOAD_BYTES)?;
        let meta:Value=serde_json::from_slice(&read(&ctx.root.join("SEED.json"),4096)?).map_err(|e|e.to_string())?;
        require(meta["payload_sha256"]==hex(&digest(&raw)) && meta["identity"]==hex(&ctx.identity()),"qualification seed binding")?;
        if ctx.kind=="astra1"{require(hex(&digest(&raw))==CENV_SOURCE_PAYLOAD && meta["operation"]==454,"pinned Image436")?;}
        let operation=meta["operation"].as_u64().ok_or("historical operation")?;
        let mut lease=Lease::bootstrap(&ctx.store(),ctx.authority_identity(),&raw).map_err(|e|e.to_string())?;
        lease.begin(0,operation).map_err(|e|e.to_string())?;
        lease.publish(operation,&raw).map_err(|e|e.to_string())?;
        require(lease.head().revision==1 && lease.payload().map_err(|e|e.to_string())?==raw,"opaque data import")?;
        drop(lease);
        for entry in fs::read_dir(ctx.root.join("archive_payloads")).map_err(|e|e.to_string())?{
            let entry=entry.map_err(|e|e.to_string())?;require(entry.file_type().map_err(|e|e.to_string())?.is_file(),"regular archive")?;
            let bytes=read(&entry.path(),MAX_PAYLOAD_BYTES)?;
            let dest=ctx.store().join("payloads").join(entry.file_name());
            if dest.exists(){require(read(&dest,MAX_PAYLOAD_BYTES)?==bytes,"archive collision")?;}else{write_new(&dest,&bytes)?;}
        }
        File::open(ctx.store().join("payloads")).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;
        assert!(matches!(Lease::open_existing(&ctx.store(),ctx.identity()),Err(LeaseError::WrongWorld)));
        let image=Image::decode(ctx,&raw)?;image.verify_history(ctx)?;
        require(image.encode()?==raw,"historical Image changed during import")?;Ok(())
    }
    fn counts()->Result<(),String>{
        let raw=read(Path::new("/work/CALLS.jsonl"),16384)?;
        let rows:Vec<Value>=raw.split(|x|*x==b'\n').filter(|x|!x.is_empty())
            .map(serde_json::from_slice).collect::<Result<_,_>>().map_err(|e|e.to_string())?;
        require(rows.len()==2 && rows[0]["call"]=="native_run_cycle" && rows[1]["call"]=="graph_cycle_cenv"
            && rows.iter().all(|x|x["cycle"]==437 && x["transaction"]==456),"current action called more than once")
    }
    fn reserved(ctx:&Ctx,c:&CenvContext)->Result<u64,String>{
        let binding=cenv_io::Binding{identity:hex(&ctx.identity()),operation:456,context_sha256:c.hash()?,cap_bytes:CENV_STEP_CAP};
        Ok(cenv_io::Ledger::load(&ctx.root.join("cenv_io_v2/t0000000456"),binding,true)?.reserved())
    }
    include!("cenv_continuation_checks.inc.rs");
    #[test]
    #[ignore = "explicit isolated fixture only; never the production owner"]
    fn cenv_full_recovery_phase()->Result<(),String>{
        let ctx=cenv_qualification_ctx("astra1")?;
        let phase=std::env::var("CENV_QUAL_PHASE").map_err(|e|e.to_string())?;
        match phase.as_str(){
            "bootstrap"=>{
                bootstrap(&cenv_qualification_ctx("lg2")?)?;bootstrap(&ctx)?;
                let c=context(&ctx)?;c.validate(&ctx)?;
                let native=Ctx::new("astra1")?;
                assert!(c.validate(&native).is_err());
                let mut retag=c.clone();retag.source_revision=454;
                assert!(retag.validate(&native).is_err());
                json_new(Path::new("/work/QUALIFICATION_CONTEXT.json"),&serde_json::to_value(&c).map_err(|e|e.to_string())?)?;
                let mut resident=Resident::load(&ctx)?;
                require(resident.image.cycle==436 && resident.state.as_ref().ok_or("state")?.owner.metabolism.atp==194.0,"saved ATP/cycle")?;
                let armed=resident.enter_cenv(&ctx,Path::new("/work/QUALIFICATION_CONTEXT.json"))?;
                // An armed environment must reject a Think settlement before opening an invocation.
                let before=resident.image.encode()?;
                let invalid=native_think::Settlement{
                    schema:"polaris-native-think-settlement-v1".into(),
                    before_image_sha:hex(&digest(&before)),before_state_sha:String::new(),
                    proposal:self2_work::job::Proposal{job:String::new(),attempt:1,cursor_sha:String::new(),cap:1},
                    output:None,mode:None,
                };
                assert_eq!(resident.settle_thinking(&ctx,&invalid,&None).unwrap_err(),
                           "CENV1 new Think settlement is HOLD");
                assert_eq!(resident.image.encode()?,before);
                assert!(!resident.poisoned);
                require(resident.image.cycle==436 && resident.image.generation==17 && !Path::new("/work/CALLS.jsonl").exists(),"entry ran action")?;
                println!("QUALIFICATION_RESULT {}",json!({"phase":phase,"status":"PASS","armed":armed,
                    "authority_identity":hex(&ctx.authority_identity()),"historical_identity":hex(&ctx.identity()),
                    "historical_bytes_preserved":true,"native_domain_open":"WrongWorld"}));
            },
            "cut"=>{
                let mut resident=Resident::load(&ctx)?;
                require(resident.image.cycle==436 && resident.image.cenv_v1.is_some(),"qualified predecessor")?;
                resident.step(&ctx,&Some((437,"after_body".into())))?;
                return Err("declared abort did not occur".into());
            },
            "cut_before_capsule"|"cut_after_capsule"=>{
                let point=phase.strip_prefix("cut_").ok_or("cut phase")?;
                require(std::env::var("CENV_CAPSULE_ORDER_CUT").map_err(|e|e.to_string())?==point,"explicit order cut")?;
                let mut resident=Resident::load(&ctx)?;
                require(resident.image.cycle==436 && resident.image.cenv_v1.is_some(),"qualified predecessor")?;
                resident.step(&ctx,&None)?;
                return Err("declared capsule-order abort did not occur".into());
            },
            "validate_capsule"=>{
                counts()?;
                let(mut lease,intent)=resume_unprepared(&ctx.store(),ctx.authority_identity(),456).map_err(|e|e.to_string())?;
                let before=Image::decode(&ctx,&lease.payload().map_err(|e|e.to_string())?)?;
                require(before.cycle==436 && intent.native_operation==437,"capsule validation predecessor")?;
                let event=cenv_load_result(&ctx,&before,&intent)?;
                let e:Value=serde_json::from_slice(&event).map_err(|e|e.to_string())?;
                counts()?;
                println!("QUALIFICATION_RESULT {}",json!({"phase":phase,"status":"PASS",
                    "event_sha256":hex(&digest(&event)),"body_sha256":e["body_sha256"],
                    "graph_sha256":e["graph_checkpoint"]["sha256"],"commit_calls":0}));
            },
            "missing"|"invalid"=>{
                counts()?;
                let c=context(&ctx)?;let before=reserved(&ctx,&c)?;
                let error=recover_cenv(&ctx,&None).expect_err("unavailable result must refuse");
                let prefix=if phase=="missing"{"CENV1_BLOCKED_MISSING_RESULT:"}else{"CENV1_BLOCKED_INVALID_RESULT:"};
                require(error.starts_with(prefix),&format!("unexpected refusal: {error}"))?;
                require(reserved(&ctx,&c)?==before,"refusal charged/reset ledger")?;counts()?;
                println!("QUALIFICATION_RESULT {}",json!({"phase":phase,"status":"PASS","error":error,"reserved_bytes":before}));
            },
            "adopt"|"adopt_stale"|"clean"=>{
                counts()?;
                // Fixture-only write, outside the operation meter; its storage/CPU is recorded by the outer runner.
                // Same PID as recovery: a mistaken call to the capsule writer would collide here.
                let stale=if phase=="adopt_stale"{
                    let p=ctx.root.join("tmp").join(format!("t0000000456.cbor.{}.tmp",std::process::id()));
                    write_new(&p,b"CENV1_STALE_CAPSULE_TMP_FIXTURE")?;Some(p)
                }else{None};
                let c=context(&ctx)?;let before=reserved(&ctx,&c)?;
                let result=recover_cenv(&ctx,&None)?.ok_or("not CENV1")?;
                require(result["status"]==if phase=="clean"{"CENV1_CLEAN"}else{"COMPLETE_RESULT_ADOPTED"},"recovery mode")?;
                if let Some(p)=&stale{require(read(p,128)?.as_slice()==b"CENV1_STALE_CAPSULE_TMP_FIXTURE","stale capsule tmp changed")?;}
                let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|e.to_string())?;
                let image=Image::decode(&ctx,&lease.payload().map_err(|e|e.to_string())?)?;
                require(image.cycle==437 && lease.head().last_operation==456,"accepted cycle/operation")?;
                let capsule:CenvSavedResult=self2_work::decode(&read(&cenv_result_path(&ctx,456),2*1024*1024)?)?;
                let event=read(&ctx.event_path(437),1024*1024)?;
                require(event==capsule.event && image.history_sha256==digest(&event),"accepted different event")?;
                let e:Value=serde_json::from_slice(&event).map_err(|e|e.to_string())?;
                require(e["body_sha256"]==hex(&image.body_sha256),"accepted different body")?;
                let _=load_graph_checkpoint(&ctx,&e)?;image.verify_history(&ctx)?;
                let after=reserved(&ctx,&c)?;
                require(after>=before && (phase!="clean"||after==before),"lost/repeated I/O reservations")?;counts()?;
                println!("QUALIFICATION_RESULT {}",json!({"phase":phase,"status":"PASS","recovery":result,
                    "reserved_before":before,"reserved_after":after,"body":e["body_sha256"],"graph":e["graph_checkpoint"],
                    "event_sha256":hex(&digest(&event)),"current_native_calls":1,"current_graph_calls":1,
                    "stale_capsule_tmp":stale.map(|p|p.display().to_string()),
                    "counter_source":"fsynced current-call entry markers, not internal learner update instrumentation"}));
            },
            _=>return Err("unknown qualification phase".into()),
        } Ok(())
    }
}
