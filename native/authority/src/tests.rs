use super::*;
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const WORLD: [u8;32]=[7;32];
static CASE: AtomicU64=AtomicU64::new(0);
fn case(name: &str) -> PathBuf {
    let root=PathBuf::from(std::env::var_os("POLARIS_AUTHORITY_TEST_ROOT").expect("explicit retained fixture root required"));
    assert!(root.is_absolute());let root=root.canonicalize().unwrap();
    let results=Path::new(env!("CARGO_MANIFEST_DIR")).join("results").canonicalize().unwrap();
    assert!(root.starts_with(results) && root.is_dir(),"fixtures must remain under namespace results");
    for _ in 0..100 {
        let p=root.join(format!("{name}_{}_{}",std::process::id(),CASE.fetch_add(1,Ordering::SeqCst)));
        match fs::create_dir(&p) {Ok(())=>return p,Err(e) if e.kind()==io::ErrorKind::AlreadyExists=>continue,
            Err(e)=>panic!("fixture create: {e}")}
    }
    panic!("no new fixture namespace; previous artifacts retained")
}
fn files(path: &Path) -> BTreeMap<PathBuf,Vec<u8>> {
    fn visit(base: &Path,p: &Path,out: &mut BTreeMap<PathBuf,Vec<u8>>) {
        for entry in fs::read_dir(p).unwrap() {
            let p=entry.unwrap().path();if p.is_dir(){visit(base,&p,out)}else{out.insert(p.strip_prefix(base).unwrap().into(),fs::read(p).unwrap());}
        }
    }
    let mut out=BTreeMap::new();visit(path,path,&mut out);out
}
fn child(case: &Path, store: &Path, mode: &str, wanted: i32) {
    let stdout=case.join(format!("child_{mode}.stdout.log"));let stderr=case.join(format!("child_{mode}.stderr.log"));
    let argv=["--exact","tests::child_entry","--ignored","--nocapture"];
    write_new(&case.join(format!("child_{mode}.START.txt")),format!("exe={}\nargs={argv:?}\nmode={mode}\nstore={}\n",
        std::env::current_exe().unwrap().display(),store.display()).as_bytes()).unwrap();
    let mut process=Command::new(std::env::current_exe().unwrap()).args(argv)
        .env("POLARIS_AUTHORITY_CHILD_MODE",mode).env("POLARIS_AUTHORITY_CHILD_STORE",store)
        .stdout(Stdio::from(OpenOptions::new().write(true).create_new(true).open(&stdout).unwrap()))
        .stderr(Stdio::from(OpenOptions::new().write(true).create_new(true).open(&stderr).unwrap())).spawn().unwrap();
    let began=Instant::now();let status=loop {
        if let Some(status)=process.try_wait().unwrap(){break status;}
        if began.elapsed()>Duration::from_secs(5) {
            process.kill().unwrap();let status=process.wait().unwrap();
            write_new(&case.join(format!("child_{mode}.DONE.txt")),format!("TIMEOUT\nstatus={status}\nwall={:?}\n",began.elapsed()).as_bytes()).unwrap();
            panic!("child timeout; logs and all partial files retained")
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    write_new(&case.join(format!("child_{mode}.DONE.txt")),format!("exit={:?}\nwall={:?}\n",status.code(),began.elapsed()).as_bytes()).unwrap();
    assert_eq!(status.code(),Some(wanted),"child logs retained at {}",case.display());
}

#[test]
fn clean_roundtrip_preserves_payloads_history_and_lock_inode() {
    let c=case("clean");let p=c.join("store");let mut lease=Lease::bootstrap(&p,WORLD,b"old bytes").unwrap();
    let old=lease.head();let old_payload=p.join("payloads").join(old.payload_name());
    let old_control=fs::read(p.join("HEAD")).unwrap();
    #[cfg(unix)]let inode={use std::os::unix::fs::MetadataExt;fs::metadata(p.join("LOCK")).unwrap().ino()};
    lease.begin(0,10).unwrap();assert_eq!(lease.head().pending_operation,Some(10));
    assert_eq!(lease.payload().unwrap(),b"old bytes");lease.publish(10,b"new bytes").unwrap();
    assert_eq!(lease.head().revision,1);assert_eq!(lease.head().last_operation,10);
    assert_eq!(fs::read(&old_payload).unwrap(),b"old bytes");
    assert_eq!(fs::read(p.join("history").join(old.control_name())).unwrap(),old_control);
    assert_eq!(fs::read_dir(p.join("history")).unwrap().count(),3);drop(lease);
    let mut reopened=Lease::open_existing(&p,WORLD).unwrap();assert_eq!(reopened.payload().unwrap(),b"new bytes");
    #[cfg(unix)]{use std::os::unix::fs::MetadataExt;assert_eq!(fs::metadata(p.join("LOCK")).unwrap().ino(),inode);}
}

#[test]
fn another_live_process_cannot_acquire_the_lease() {
    let c=case("lock");let p=c.join("store");let mut lease=Lease::bootstrap(&p,WORLD,b"initial").unwrap();
    let before=files(&p);child(&c,&p,"locked",0);assert_eq!(files(&p),before);
    assert_eq!(lease.payload().unwrap(),b"initial");
    assert!(fs::read_to_string(c.join("child_locked.stdout.log")).unwrap().contains("LOCK_REFUSED"));
}

#[test]
fn process_exit_after_dirty_refuses_reopen_without_reset() {
    let c=case("dirty_exit");let p=c.join("store");drop(Lease::bootstrap(&p,WORLD,b"previous").unwrap());
    child(&c,&p,"dirty_exit",23);let before=files(&p);
    assert!(matches!(Lease::open_existing(&p,WORLD),Err(Error::Dirty {revision:0,operation:10})));
    assert_eq!(files(&p),before);assert_eq!(fs::read(p.join("payloads").join(read_head(&p).unwrap().payload_name())).unwrap(),b"previous");
}

#[test]
fn process_exit_after_durable_commit_reads_latest_without_replaying() {
    let c=case("commit_exit");let p=c.join("store");drop(Lease::bootstrap(&p,WORLD,b"previous").unwrap());
    child(&c,&p,"commit_exit",24);
    let mut lease=Lease::open_existing(&p,WORLD).unwrap();assert_eq!(lease.head().revision,1);
    assert_eq!(lease.head().last_operation,10);assert_eq!(lease.payload().unwrap(),b"committed before response");
    let before=files(&p);assert!(matches!(lease.begin(1,10),Err(Error::NonmonotoneOperation)));assert_eq!(files(&p),before);
}

#[test]
fn stale_duplicate_wrong_operation_and_oversize_reject_without_mutation() {
    let c=case("validation");let p=c.join("store");let mut lease=Lease::bootstrap(&p,WORLD,b"old").unwrap();
    let before=files(&p);assert!(matches!(lease.begin(1,10),Err(Error::StaleRevision {..})));
    assert!(matches!(lease.begin(0,0),Err(Error::NonmonotoneOperation)));
    assert!(matches!(lease.publish(10,b"none"),Err(Error::NoBegin)));assert_eq!(files(&p),before);
    lease.begin(0,10).unwrap();let dirty=files(&p);
    assert!(matches!(lease.publish(11,b"wrong"),Err(Error::WrongOperation)));
    assert!(matches!(lease.publish(10,&vec![0;MAX_PAYLOAD_BYTES+1]),Err(Error::PayloadTooLarge)));
    assert_eq!(files(&p),dirty);lease.publish(10,b"new").unwrap();
    let clean=files(&p);assert!(matches!(lease.begin(0,11),Err(Error::StaleRevision {..})));
    assert!(matches!(lease.begin(1,10),Err(Error::NonmonotoneOperation)));assert_eq!(files(&p),clean);
}

#[test]
fn missing_corrupt_head_payload_hash_and_world_never_bootstrap() {
    for mode in ["missing_head","corrupt_head","missing_payload","wrong_hash","wrong_world"] {
        let c=case(mode);let p=c.join("store");let lease=Lease::bootstrap(&p,WORLD,b"original").unwrap();let head=lease.head();drop(lease);
        match mode {
            "missing_head"=>fs::rename(p.join("HEAD"),p.join("HEAD.preserved")).unwrap(),
            "corrupt_head"=>{fs::rename(p.join("HEAD"),p.join("HEAD.preserved")).unwrap();write_new(&p.join("HEAD"),b"bad head").unwrap();},
            "missing_payload"=>{let f=p.join("payloads").join(head.payload_name());fs::rename(&f,f.with_extension("preserved")).unwrap();},
            "wrong_hash"=>{let f=p.join("payloads").join(head.payload_name());fs::rename(&f,f.with_extension("preserved")).unwrap();write_new(&f,b"modified").unwrap();},
            _=>{},
        }
        let before=files(&p);assert!(Lease::open_existing(&p,if mode=="wrong_world"{[8;32]}else{WORLD}).is_err());
        assert!(matches!(Lease::bootstrap(&p,WORLD,b"reset"),Err(Error::NamespaceExists)));assert_eq!(files(&p),before);
        let absent=c.join("absent");assert!(Lease::open_existing(&absent,WORLD).is_err());assert!(!absent.exists());
    }
}

#[test]
fn orphan_temporary_file_is_never_a_committed_pointer() {
    let c=case("orphan");let p=c.join("store");drop(Lease::bootstrap(&p,WORLD,b"current").unwrap());
    write_new(&p.join("future.head.tmp"),b"uncommitted orphan").unwrap();let before=files(&p);
    let mut lease=Lease::open_existing(&p,WORLD).unwrap();assert_eq!(lease.payload().unwrap(),b"current");drop(lease);assert_eq!(files(&p),before);
    fs::rename(p.join("HEAD"),p.join("HEAD.preserved")).unwrap();let missing=files(&p);
    assert!(matches!(Lease::open_existing(&p,WORLD),Err(Error::Missing("HEAD"))));assert_eq!(files(&p),missing);
}

#[test]
fn corrupt_saved_state_before_begin_poisons_without_admission() {
    for mode in ["head","payload"] {
        let c=case(mode);let p=c.join("store");let mut lease=Lease::bootstrap(&p,WORLD,b"original").unwrap();
        if mode=="head" {
            fs::rename(p.join("HEAD"),p.join("HEAD.preserved")).unwrap();
            let changed=Head {revision:1,last_operation:10,..lease.head()};
            write_new(&p.join("HEAD"),&changed.encode()).unwrap();
        } else {
            let path=p.join("payloads").join(lease.head().payload_name());
            fs::rename(&path,path.with_extension("preserved")).unwrap();write_new(&path,b"modified").unwrap();
        }
        let before=files(&p);
        if mode=="head" {assert!(matches!(lease.begin(0,10),Err(Error::Corrupt("HEAD changed while leased"))));}
        else {assert!(matches!(lease.begin(0,10),Err(Error::Corrupt("payload digest/length"))));}
        assert!(lease.is_poisoned());assert!(matches!(lease.begin(0,11),Err(Error::Poisoned)));
        assert!(matches!(lease.publish(10,b"no admission"),Err(Error::Poisoned)));
        assert_eq!(files(&p),before);assert_eq!(fs::read_dir(p.join("history")).unwrap().count(),1);
    }
}

#[test]
fn actual_io_failure_poisons_live_lease_and_cannot_retry() {
    let c=case("io_poison");let p=c.join("store");let mut lease=Lease::bootstrap(&p,WORLD,b"old").unwrap();
    let pending=Head {pending_operation:Some(10),..lease.head()};
    write_new(&p.join("history").join(pending.control_name()),b"preserved preexisting stage").unwrap();
    let before=files(&p);assert!(matches!(lease.begin(0,10),Err(Error::Io {..})));
    assert!(lease.is_poisoned());assert!(matches!(lease.begin(0,11),Err(Error::Poisoned)));
    assert!(matches!(lease.publish(10,b"must not write"),Err(Error::Poisoned)));assert_eq!(files(&p),before);
}

#[test]
#[ignore = "invoked only by a bounded parent subprocess with explicit fixture mode"]
fn child_entry() {
    let mode=std::env::var("POLARIS_AUTHORITY_CHILD_MODE").expect("child mode");
    let p=PathBuf::from(std::env::var_os("POLARIS_AUTHORITY_CHILD_STORE").expect("child store"));
    if mode=="locked" {assert!(matches!(Lease::open_existing(&p,WORLD),Err(Error::Locked)));println!("LOCK_REFUSED");return;}
    let mut lease=Lease::open_existing(&p,WORLD).unwrap();lease.begin(0,10).unwrap();
    if mode=="dirty_exit" {std::process::exit(23);}
    assert_eq!(mode,"commit_exit");lease.publish(10,b"committed before response").unwrap();
    // Deliberate process::exit without Drop, not SIGKILL or a power-loss experiment.
    std::process::exit(24);
}
