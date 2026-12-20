// Durable accumulated byte reservations, not a physical disk reservation or measured growth.
// Qualification must also bound recorder/stdout and verify the 1 GiB filesystem margin.
const CENV_GIB:u64=1024*1024*1024;
const CENV_STEP_CAP:u64=CENV_GIB;
const CENV_FILE_CAP:usize=4*1024*1024;
struct CenvMeter {root:PathBuf,ledger:cenv_io::Ledger}
static CENV_METER:std::sync::Mutex<Option<CenvMeter>>=std::sync::Mutex::new(None);
struct CenvDiskGuard {_lock:File}
impl Drop for CenvDiskGuard {
    fn drop(&mut self){if let Ok(mut m)=CENV_METER.lock(){*m=None;}}
}
fn cenv_validate_storage_contract(cap:u64)->Result<(),String>{
    require(cap==CENV_STEP_CAP,"CENV1 operation byte reservation cap")
}
fn cenv_free(root:&Path)->Result<u64,String>{
    let s=fs2::statvfs(root).map_err(|e|e.to_string())?;
    require(s.allocation_granularity()>0 && s.allocation_granularity()<=4096,"CENV1 unqualified allocation granularity")?;
    Ok(s.available_space())
}
fn cenv_memory_admission()->Result<(),String>{
    // This runtime profile is qualified only on Linux; other platforms must qualify their own probe.
    let b=read(Path::new("/proc/meminfo"),16384)?;
    let s=std::str::from_utf8(&b).map_err(|e|e.to_string())?;
    let value=|key:&str|->Result<u64,String>{
        let row=s.lines().find(|l|l.starts_with(key)).ok_or("CENV1 memory probe field")?;
        let words:Vec<_>=row.split_whitespace().collect();
        require(words.len()==3 && words[2]=="kB","CENV1 memory probe units")?;
        words[1].parse::<u64>().map_err(|e|e.to_string())
    };
    let total=value("MemTotal:")?;let available=value("MemAvailable:")?;
    require(total>0 && available<=total && available>=total/5+u64::from(total%5!=0),"CENV1 memory below20pct")
}
fn cenv_before_write(path:&Path,bytes:usize)->Result<(),String>{
    let mut meter=CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?;
    let Some(m)=meter.as_mut() else{return Ok(())};
    require(path.starts_with(&m.root) && bytes<=CENV_FILE_CAP
        && !path.components().any(|c|matches!(c,std::path::Component::ParentDir)),"CENV1 write outside root/file cap")?;
    let scope=path.strip_prefix(&m.root).map_err(|e|e.to_string())?.to_string_lossy().into_owned();
    cenv_charge(m,bytes as u64,1,&scope)
}
fn cenv_charge(m:&mut CenvMeter,bytes:u64,files:u64,scope:&str)->Result<(),String>{
    let amount=m.ledger.additional(bytes,files)?;
    require(cenv_free(&m.root)?>=10*CENV_GIB+CENV_GIB+amount,"CENV1 disk floor/margin before write")?;
    // No filesystem capacity is promised here: an unrelated writer can still cause ENOSPC.
    // Publication precedes the caller's data write, so a process crash cannot refund the grant.
    m.ledger.reserve(bytes,files,scope)
}
fn cenv_reserve_authority_write(request:&[u8])->Result<(),String>{
    require(request.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"authority request cap")?;
    let mut meter=CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?;
    if let Some(m)=meter.as_mut(){
        // Invocation + dirty/history HEAD. Head/control records in the separately pinned authority are fixed size.
        cenv_charge(m,(native_restart_authority_v1::MAX_INVOCATION_BYTES+65536) as u64,8,"authority invocation")?;
    } Ok(())
}
fn cenv_reserve_completion(payload:usize)->Result<(),String>{
    require(payload<=MAX_PAYLOAD_BYTES,"authority payload cap")?;
    let mut meter=CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?;
    if let Some(m)=meter.as_mut(){cenv_charge(m,payload as u64+65536,8,"authority completion")?;} Ok(())
}
fn cenv_reserve_reconcile()->Result<(),String>{
    let mut meter=CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?;
    if let Some(m)=meter.as_mut(){cenv_charge(m,65536,8,"validated READY reconciliation")?;} Ok(())
}
fn cenv_admit(ctx:&Ctx,c:&CenvContext,operation:u64,cycle:usize,purpose:&str)->Result<CenvDiskGuard,String>{
    c.validate(ctx)?;cenv_memory_admission()?;
    require(cenv_free(&ctx.root)?>=12*CENV_GIB,"CENV1 start disk below12GiB")?;
    require(CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?.is_none(),"nested CENV1 disk grant")?;
    require(matches!(purpose,"arming"|"epoch-entry"|"native-step"|"recovery"|"clean-event-materialization"),"CENV1 I/O purpose")?;
    let dir=ctx.root.join("cenv_io_v2");
    // Only the first administrative entry may bootstrap the permanent namespace/lock.
    // Recovery never manufactures a replacement journal or grants itself a fresh budget.
    if purpose=="arming" && !dir.exists(){
        fs::create_dir(&dir).map_err(|e|e.to_string())?;
        File::open(&ctx.root).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;
    }
    require(fs::canonicalize(&dir).map_err(|e|e.to_string())?==dir,"CENV1 canonical I/O directory")?;
    let lock_path=dir.join("LOCK");
    let lock=match fs::symlink_metadata(&lock_path){
        Ok(m)=>{
            require(m.is_file() && !m.file_type().is_symlink(),"CENV1 regular I/O lock")?;
            OpenOptions::new().read(true).write(true).open(&lock_path).map_err(|e|e.to_string())?
        },
        Err(e) if e.kind()==std::io::ErrorKind::NotFound && purpose=="arming"=>{
            let f=OpenOptions::new().create_new(true).read(true).write(true).open(&lock_path).map_err(|e|e.to_string())?;
            f.sync_all().map_err(|e|e.to_string())?;
            File::open(&dir).and_then(|f|f.sync_all()).map_err(|e|e.to_string())?;f
        },
        Err(e)=>return Err(format!("CENV1 permanent I/O lock unavailable: {e}")),
    };
    fs2::FileExt::try_lock_exclusive(&lock).map_err(|e|format!("CENV1 I/O Locked: {e}"))?;
    require(cycle>=c.source_cycle && cycle<=c.through,"CENV1 I/O cycle")?;
    let binding=cenv_io::Binding{identity:hex(&ctx.identity()),operation,context_sha256:c.hash()?,cap_bytes:c.disk_step_cap_bytes};
    let existing=matches!(purpose,"recovery"|"clean-event-materialization");
    let ledger=cenv_io::Ledger::load(&dir.join(format!("t{operation:010}")),binding,existing)?;
    *CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?=Some(CenvMeter{root:ctx.root.clone(),ledger});
    Ok(CenvDiskGuard{_lock:lock})
}
impl CenvDiskGuard {
    fn finish(self)->Result<(),String>{
        let m=CENV_METER.lock().map_err(|_|"CENV1 disk meter poisoned")?;
        let m=m.as_ref().ok_or("CENV1 missing meter")?;
        require(m.ledger.reserved()<=CENV_STEP_CAP,"CENV1 accumulated byte cap")
    }
}
fn cenv_admit_entry(ctx:&Ctx,c:&CenvContext)->Result<CenvDiskGuard,String>{
    cenv_admit(ctx,c,c.source_operation.checked_add(1).ok_or("operation overflow")?,436,"arming")
}
fn cenv_admit_image(ctx:&Ctx,image:&Image,operation:u64,purpose:&str)->Result<Option<CenvDiskGuard>,String>{
    image.cenv_v1.as_ref().map(|c|cenv_admit(ctx,c,operation,image.cycle,purpose)).transpose()
}
fn cenv_batch_limit(ctx:&Ctx,image:&Image)->Result<usize,String>{
    let c=image.cenv_v1.as_ref().ok_or("CENV1 context required")?;
    let free=cenv_free(&ctx.root)?;
    let n=free.saturating_sub(11*CENV_GIB)/c.disk_step_cap_bytes;
    Ok(128.min(c.through.saturating_sub(image.cycle)).min(usize::try_from(n).unwrap_or(usize::MAX)))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CenvStorageReview437 {
    schema:String,context_sha256:String,executable_sha256:String,qualification_sha256:String,
    event437_sha256:String,owner_allocated_before:u64,owner_allocated_after:u64,
    disk_free_before:u64,disk_free_after:u64,measurement_manifest_sha256:String,
    includes_tmp_and_recovery:bool,complete_attempt_accounting:bool,accepted:bool,
}
fn cenv_check_post437_storage(ctx:&Ctx,image:&Image)->Result<(),String>{
    let c=image.cenv_v1.as_ref().ok_or("CENV1 context")?;
    let r:CenvStorageReview437=serde_json::from_slice(&read(&ctx.root.join("CENV1_STORAGE437_REVIEW.json"),16384)?).map_err(|e|e.to_string())?;
    require(r.schema=="cenv1-storage437-review-v1" && r.context_sha256==c.hash()?
        && r.executable_sha256==hex(&c.executable_sha256) && r.qualification_sha256==hex(&c.qualification_sha256)
        && r.event437_sha256==hex(&digest(&image.event_bytes(ctx,437)?))
        && r.includes_tmp_and_recovery && r.complete_attempt_accounting && r.accepted
        && unhex(&r.measurement_manifest_sha256)?!=[0;32],"CENV1 missing/invalid post437 storage review")?;
    require(r.owner_allocated_after>=r.owner_allocated_before
        && r.owner_allocated_after-r.owner_allocated_before<=c.disk_step_cap_bytes
        && r.disk_free_before>=12*CENV_GIB && r.disk_free_after>=10*CENV_GIB,"CENV1 post437 storage cap/floor")
}
