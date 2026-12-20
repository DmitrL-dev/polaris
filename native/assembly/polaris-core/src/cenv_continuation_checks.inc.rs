// Included inside the existing private qualification test module, never production.
// Fixture fault writes are outside the operation meter; the outer recorder must
// inventory them and charge their real disk/CPU cost separately.
fn narrow_phase()->Result<Option<String>,String>{
    match std::env::var("CENV_CONTINUATION_PHASE") {
        Ok(s)=>{require(matches!(s.as_str(),"event_cut"|"event_deliver"|"writer_invalid"|"invalid_recovery"),"unknown narrow phase")?;Ok(Some(s))},
        Err(std::env::VarError::NotPresent)=>Ok(None),
        Err(e)=>Err(e.to_string()),
    }
}
fn fixture_save(name:&str,b:&[u8])->Result<(),String>{
    require(!name.is_empty() && name.bytes().all(|x|x.is_ascii_alphanumeric()||b"_.-".contains(&x)),"fixture name")?;
    let path=Path::new("/work").join(format!("NARROW_{name}"));
    let mut f=OpenOptions::new().create_new(true).write(true).open(&path).map_err(|e|e.to_string())?;
    f.write_all(b).and_then(|_|f.sync_all()).map_err(|e|e.to_string())?;
    File::open("/work").and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
fn fixture_json(name:&str,v:Value)->Result<(),String>{
    fixture_save(name,&serde_json::to_vec(&v).map_err(|e|e.to_string())?)
}
pub(super) fn continuation_event_cut(ctx:&Ctx,p:&Path,tmp:&Path)->Result<(),String>{
    if ctx.qualification.is_none() || narrow_phase()?.as_deref()!=Some("event_cut"){return Ok(());}
    require(ctx.kind=="astra1" && p==ctx.event_path(437),"event cut target")?;
    fixture_json("EVENT_CUT.json",json!({"tmp":tmp,"target":p,"tmp_sha256":hex(&digest(&read(tmp,event_capture::MAX_EVENT)?)),
        "point":"after_event_tmp_sync_before_rename","scope":"private qualification"}))?;
    std::process::abort()
}
pub(super) fn continuation_writer_fault(ctx:&Ctx,cycle:usize,point:&str)->Result<(),String>{
    if ctx.qualification.is_none() || narrow_phase()?.as_deref()!=Some("writer_invalid") || point!="after_capsule"{return Ok(());}
    require(ctx.kind=="astra1" && cycle==437,"writer fault bound")?;
    let cap=CenvSavedResult::decode_for_narrow_test(ctx)?;
    let e:Value=serde_json::from_slice(&cap.event).map_err(|e|e.to_string())?;
    let body=e["body_sha256"].as_str().ok_or("body sha")?;
    let _=unhex(body)?;
    require(body!=CENV_SOURCE_BODY,"fault must not touch source body")?;
    let size=usize::try_from(e["body_bytes"].as_u64().ok_or("body bytes")?).map_err(|e|e.to_string())?;
    // Prove the exact body is readable before fault injection.
    let _=chunks::load(&ctx.root,unhex(body)?,size)?;
    let name=format!("{body}.json");
    let before:Vec<String>=serde_json::from_slice(&read(Path::new("/work/NARROW_MANIFESTS_BEFORE.json"),4*1024*1024)?).map_err(|e|e.to_string())?;
    require(!before.contains(&name),"fault target belongs to historical input")?;
    let path=ctx.root.join("manifests").join(&name);
    require(fs::symlink_metadata(&path).map_err(|e|e.to_string())?.is_file(),"regular new manifest")?;
    let original=read(&path,4*1024*1024)?;
    require(!original.is_empty(),"empty body manifest")?;
    fixture_save("BODY_MANIFEST_ORIGINAL.json",&original)?;
    let mut corrupt=original.clone();corrupt[0]^=1;
    fixture_json("WRITER_FAULT.json",json!({"path":path,"before_sha256":hex(&digest(&original)),
        "after_sha256":hex(&digest(&corrupt)),"fault":"new body manifest first byte XOR01 after durable capsule"}))?;
    let mut f=OpenOptions::new().write(true).truncate(true).open(&path).map_err(|e|e.to_string())?;
    f.write_all(&corrupt).and_then(|_|f.sync_all()).map_err(|e|e.to_string())?;
    File::open(path.parent().ok_or("manifest parent")?).and_then(|f|f.sync_all()).map_err(|e|e.to_string())
}
impl CenvSavedResult {
    fn decode_for_narrow_test(ctx:&Ctx)->Result<Self,String>{
        self2_work::decode(&read(&cenv_result_path(ctx,456),2*1024*1024)?)
    }
}
#[test]
#[ignore = "two explicit private continuation fixtures only; no live owner"]
fn cenv_continuation_narrow_phase()->Result<(),String>{
    let ctx=cenv_qualification_ctx("astra1")?;
    require(std::env::var_os("CENV_CAPSULE_ORDER_CUT").is_none(),"old cut control forbidden")?;
    let phase=narrow_phase()?.ok_or("explicit narrow phase required")?;
    match phase.as_str(){
        "event_cut"=>{
            let mut r=Resident::load(&ctx)?;
            require(r.image.cycle==436 && r.image.cenv_v1.is_some(),"armed436")?;
            r.image.check_run(436,1,false)?;
            r.step(&ctx,&None)?;
            return Err("event delivery cut not reached".into());
        },
        "event_deliver"=>{
            counts()?;
            let c=context(&ctx)?;
            let before=reserved(&ctx,&c)?;
            let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|e.to_string())?;
            let head=lease.head();let payload=lease.payload().map_err(|e|e.to_string())?;
            let image=Image::decode(&ctx,&payload)?;
            require(head.pending_operation.is_none() && head.last_operation==456 && image.cycle==437
                && !ctx.event_path(437).exists(),"committed head with undelivered event")?;
            let expected=image.event_bytes(&ctx,437)?;drop(lease);
            let cut:Value=serde_json::from_slice(&read(Path::new("/work/NARROW_EVENT_CUT.json"),16384)?).map_err(|e|e.to_string())?;
            let old=PathBuf::from(cut["tmp"].as_str().ok_or("old tmp")?);
            require(old.parent()==Some(ctx.root.join("tmp").as_path()) && old.file_name().ok_or("tmp filename")?.to_string_lossy().starts_with("00000437.json."),"old tmp namespace")?;
            let old_bytes=read(&old,event_capture::MAX_EVENT)?;
            require(old_bytes==expected && cut["tmp_sha256"]==hex(&digest(&old_bytes)),"cut tmp exact event")?;
            // Force both legacy and .1 collisions in the recovery process's PID.
            let paths=[ctx.root.join("tmp").join(format!("00000437.json.{}.tmp",std::process::id())),
                ctx.root.join("tmp").join(format!("00000437.json.{}.1.tmp",std::process::id()))];
            let marker=b"CENV1_NARROW_STALE_EVENT_FIXTURE";
            for p in &paths {if p!=&old {write_new(p,marker)?;}}
            let result=recover_cenv(&ctx,&None)?.ok_or("CENV1 required")?;
            require(result["status"]=="CENV1_EVENT_MATERIALIZED","event recovery status")?;
            require(read(&ctx.event_path(437),event_capture::MAX_EVENT)?==expected && read(&old,event_capture::MAX_EVENT)?==old_bytes,"event/stale bytes changed")?;
            for p in &paths {if p!=&old {require(read(p,128)?.as_slice()==marker,"collision fixture changed")?;}}
            let after=reserved(&ctx,&c)?;require(after>before,"event write was not reserved")?;
            let selected=format!("tmp/00000437.json.{}.2.tmp",std::process::id());
            let result2=recover_cenv(&ctx,&None)?.ok_or("CENV1 clean")?;
            require(result2["status"]=="CENV1_CLEAN" && reserved(&ctx,&c)?==after,"clean repeated cost")?;
            let mut lease=Lease::open_existing(&ctx.store(),ctx.authority_identity()).map_err(|e|e.to_string())?;
            require(lease.head()==head && lease.payload().map_err(|e|e.to_string())?==payload,"delivery changed committed state")?;
            let image=Image::decode(&ctx,&payload)?;
            require(cenv_check_post437_storage(&ctx,&image).is_err(),"missing storage gate admitted")?;
            image.verify_history(&ctx)?;counts()?;
            fixture_json("EVENT_DELIVERY_RESULT.json",json!({"status":"PASS","event_sha256":hex(&digest(&expected)),
                "expected_new_scope":selected,"reserved_before":before,"reserved_after":after,
                "old_cut_tmp":old,"collision_paths":paths,"no_new_native_or_graph":true,
                "scope_validation":"outer reader must require exactly this one new ledger reservation"}))?;
        },
        "writer_invalid"=>{
            let mut names=Vec::new();
            for e in fs::read_dir(ctx.root.join("manifests")).map_err(|e|e.to_string())?{
                let e=e.map_err(|e|e.to_string())?;names.push(e.file_name().to_string_lossy().into_owned());
            }names.sort();fixture_save("MANIFESTS_BEFORE.json",&serde_json::to_vec(&names).map_err(|e|e.to_string())?)?;
            let mut r=Resident::load(&ctx)?;require(r.image.cycle==436,"writer predecessor")?;
            let payload=r.image.encode()?;
            let error=r.step(&ctx,&None).expect_err("full validation must fail after fault");
            require(Path::new("/work/NARROW_WRITER_FAULT.json").exists(),"fault did not happen")?;
            require(r.poisoned && r.image.encode()?==payload,"writer accepted failed state")?;
            let rejection=r.step(&ctx,&None).expect_err("poisoned writer must reject next step");
            require(rejection=="poisoned resident","unexpected second-step failure")?;
            let head=r.lease.as_ref().ok_or("writer lost lease")?.head();
            require(head.pending_operation==Some(456) && head.last_operation==455,"wrong dirty transaction")?;
            let cap=CenvSavedResult::decode_for_narrow_test(&ctx)?;
            require(cap.transaction==456 && cap.native_operation==437 && cap.event_sha256==digest(&cap.event),"retained capsule binding")?;
            require(!ctx.event_path(437).exists(),"failed writer published event")?;
            counts()?;
            fixture_json("WRITER_RESULT.json",json!({"status":"PASS","error":error,"next_step_error":rejection,
                "capsule_sha256":hex(&digest(&read(&cenv_result_path(&ctx,456),2*1024*1024)?)),
                "reserved_bytes":reserved(&ctx,&context(&ctx)?)?,"pending":456,"last_operation":455}))?;
        },
        "invalid_recovery"=>{
            counts()?;let c=context(&ctx)?;let before=reserved(&ctx,&c)?;
            let error=recover_cenv(&ctx,&None).expect_err("invalid capsule body must block");
            require(error.starts_with("CENV1_BLOCKED_INVALID_RESULT:") && reserved(&ctx,&c)?==before,"invalid recovery changed reserve or reason")?;
            require(!ctx.event_path(437).exists(),"invalid recovery published event")?;counts()?;
            fixture_json("INVALID_RECOVERY_RESULT.json",json!({"status":"PASS","error":error,"reserved_bytes":before}))?;
        },
        _=>return Err("unexpected phase".into()),
    }
    println!("QUALIFICATION_RESULT {}",json!({"phase":phase,"status":"PASS","native_total_for_this_fixture":1,"graph_total_for_this_fixture":1}));
    Ok(())
}
