use super::*;
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const WORLD: [u8; 32] = [19; 32];
const REQUEST: &[u8] = b"fixture-only/request-v1;owner=A;generation=1;input=001122;eval=fixed";
static CASE: AtomicU64 = AtomicU64::new(0);

fn case(name: &str) -> PathBuf {
    let root = PathBuf::from(std::env::var_os("POLARIS_AUTHORITY_TEST_ROOT").unwrap()).canonicalize().unwrap();
    assert!(root.starts_with(Path::new(env!("CARGO_MANIFEST_DIR")).join("results").canonicalize().unwrap()));
    let p = root.join(format!("invocation_{name}_{}_{}", std::process::id(), CASE.fetch_add(1, Ordering::SeqCst)));
    fs::create_dir(&p).unwrap(); p
}

fn files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(root: &Path, p: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(p).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() { visit(root, &p, out); }
            else { out.insert(p.strip_prefix(root).unwrap().to_path_buf(), fs::read(p).unwrap()); }
        }
    }
    let mut out = BTreeMap::new(); visit(root, root, &mut out); out
}

fn start(p: &Path) -> Lease { Lease::bootstrap(p, WORLD, b"old owner; no effects yet").unwrap() }

fn begun(p: &Path) -> (Lease, Invocation) {
    let mut lease = start(p);
    let record = lease.begin_invocation(0, 10, 101, 3, REQUEST).unwrap();
    (lease, record)
}

#[test]
fn roundtrip_preserves_exact_request_before_mock_effect_and_publication() {
    let c = case("roundtrip"); let p = c.join("store"); let mut lease = start(&p);
    let before = lease.head(); let mut calls = 0;
    let record = lease.begin_invocation(0, 10, 101, 3, REQUEST).unwrap();
    assert_eq!(record, Invocation { before, transaction: 10, native_operation: 101, origin_epoch: 3, request: REQUEST.to_vec() });
    assert_eq!(lease.invocation(10).unwrap(), Some(record.clone()));
    assert_eq!(read_record(&p, 10).unwrap(), Some(record.clone()));
    assert_eq!(lease.head(), Head { pending_operation: Some(10), ..before });
    assert_eq!(calls, 0); calls += 1; // Explicit fake-effect sentinel, not native.
    lease.publish(10, b"mock completed payload").unwrap();
    assert_eq!(calls, 1); drop(lease);
    let snap = files(&p);
    assert_eq!(inspect_invocation(&p, WORLD, 10).unwrap().invocation, Some(record));
    assert_eq!(files(&p), snap);
}

#[test]
fn distinct_native_ids_and_input_bits_are_retained() {
    let c = case("distinct"); let mut seen = Vec::new();
    for (i, id, request) in [(0, 101, &[0, 0, 128, 63][..]), (1, 202, &[1, 0, 128, 63][..])] {
        let p = c.join(format!("store{i}")); let mut lease = start(&p);
        lease.begin_invocation(0, 10, id, 3, request).unwrap(); drop(lease);
        let result = inspect_invocation(&p, WORLD, 10).unwrap().invocation.unwrap();
        assert_eq!((result.transaction, result.native_operation, result.request.as_slice()), (10, id, request));
        seen.push(result);
    }
    assert_ne!(seen[0], seen[1]);
}

#[test]
fn invalid_sizes_epoch_and_revision_do_not_dirty_or_call_mock_effect() {
    let c = case("invalid"); let p = c.join("store"); let mut lease = start(&p); let snap = files(&p);
    let mut calls = 0;
    for (revision, epoch, input) in [(0, 3, vec![]), (0, 3, vec![0; MAX_INVOCATION_BYTES + 1]),
                                    (0, 0, REQUEST.to_vec()), (1, 3, REQUEST.to_vec())] {
        if lease.begin_invocation(revision, 10, 101, epoch, &input).is_ok() { calls += 1; }
        assert_eq!(files(&p), snap);
    }
    assert_eq!(calls, 0);
    let max = vec![0x57; MAX_INVOCATION_BYTES];
    let r = lease.begin_invocation(0, 10, 101, 3, &max).unwrap();
    assert_eq!(r.request, max);
    assert_eq!(fs::metadata(path(&p, 10)).unwrap().len(), (OVERHEAD + MAX_INVOCATION_BYTES) as u64);
}

#[test]
fn repeated_or_conflicting_begin_never_returns_second_effect_admission() {
    let c = case("repeat"); let p = c.join("store"); let (mut lease, _) = begun(&p); let snap = files(&p);
    let mut calls = 1; // One prior mock effect is assumed; no native invoked.
    for (id, epoch, input) in [(101, 3, REQUEST), (202, 3, REQUEST), (101, 4, &b"changed"[..])] {
        if lease.begin_invocation(0, 10, id, epoch, input).is_ok() { calls += 1; }
        assert_eq!(files(&p), snap);
    }
    assert_eq!(calls, 1); drop(lease);
    assert!(matches!(Lease::open_existing(&p, WORLD), Err(Error::Dirty { operation: 10, .. })));
    assert_eq!(files(&p), snap);
}

#[test]
fn corruption_namespace_world_and_transaction_mismatch_fail_closed() {
    let c = case("corrupt");
    for mode in ["torn", "checksum", "namespace", "transaction"] {
        let p = c.join(mode); let (lease, _) = begun(&p); drop(lease);
        let file = path(&p, 10); let original = fs::read(&file).unwrap();
        write_new(&p.join("intent.original"), &original).unwrap();
        let mut bad = original;
        match mode {
            "torn" => { bad.truncate(20); },
            "checksum" => { bad[PREFIX] ^= 1; },
            "namespace" => {
                bad[12] ^= 1; let digest = hash(&bad[..bad.len() - 32]);
                let end = bad.len(); bad[end - 32..].copy_from_slice(&digest);
            },
            "transaction" => {
                bad[153..161].copy_from_slice(&11u64.to_le_bytes());
                let digest = hash(&bad[..bad.len() - 32]); let end = bad.len(); bad[end - 32..].copy_from_slice(&digest);
            },
            _ => unreachable!(),
        }
        fs::write(&file, bad).unwrap(); let snap = files(&p);
        assert!(inspect_invocation(&p, WORLD, 10).is_err());
        assert_eq!(files(&p), snap);
        assert!(matches!(Lease::open_existing(&p, WORLD), Err(Error::Dirty { .. })));
    }
    let p = c.join("wrongworld"); let (lease, _) = begun(&p); drop(lease); let snap = files(&p);
    assert!(matches!(inspect_invocation(&p, [20; 32], 10), Err(Error::WrongWorld)));
    assert_eq!(files(&p), snap);
}

#[test]
fn write_failure_keeps_dirty_poisoned_and_zero_mock_effects() {
    let c = case("write_failure"); let p = c.join("store"); let mut lease = start(&p);
    fs::create_dir(path(&p, 10)).unwrap(); // Deterministic create_new failure, no permission assumption.
    let mut calls = 0;
    if lease.begin_invocation(0, 10, 101, 3, REQUEST).is_ok() { calls += 1; }
    assert_eq!(calls, 0); assert!(lease.is_poisoned());
    assert_eq!(read_head(&p).unwrap().pending_operation, Some(10));
    assert!(matches!(lease.publish(10, b"must not publish"), Err(Error::Poisoned)));
    let snap = files(&p); drop(lease);
    assert!(inspect_invocation(&p, WORLD, 10).is_err());
    assert!(matches!(Lease::open_existing(&p, WORLD), Err(Error::Dirty { .. })));
    assert_eq!(files(&p), snap);
}

#[test]
fn missing_record_never_clears_dirty_or_proves_not_applied() {
    let c = case("missing"); let p = c.join("store"); let mut lease = start(&p);
    lease.begin(0, 10).unwrap(); drop(lease); let snap = files(&p);
    let observed = inspect_invocation(&p, WORLD, 10).unwrap();
    assert!(observed.invocation.is_none()); assert_eq!(observed.current.pending_operation, Some(10));
    assert!(matches!(Lease::open_existing(&p, WORLD), Err(Error::Dirty { .. })));
    assert_eq!(files(&p), snap);
}

#[test]
fn inspection_obeys_existing_os_lock() {
    let c = case("locked"); let p = c.join("store"); let (lease, r) = begun(&p); let snap = files(&p);
    assert!(matches!(inspect_invocation(&p, WORLD, 10), Err(Error::Locked)));
    assert_eq!(files(&p), snap); drop(lease);
    assert_eq!(inspect_invocation(&p, WORLD, 10).unwrap().invocation, Some(r));
}

fn child(c: &Path, p: &Path, mode: &str, wanted: i32) {
    let argv = ["--exact", "invocation::tests::child_entry", "--ignored", "--nocapture"];
    write_new(&c.join(format!("{mode}.START.txt")), format!("exe={}\nargs={argv:?}\nstore={}\nmode={mode}\n", std::env::current_exe().unwrap().display(), p.display()).as_bytes()).unwrap();
    let mut process = Command::new(std::env::current_exe().unwrap()).args(argv)
        .env("POLARIS_INVOCATION_CHILD_MODE", mode).env("POLARIS_INVOCATION_CHILD_STORE", p)
        .stdout(Stdio::from(OpenOptions::new().write(true).create_new(true).open(c.join(format!("{mode}.stdout.log"))).unwrap()))
        .stderr(Stdio::from(OpenOptions::new().write(true).create_new(true).open(c.join(format!("{mode}.stderr.log"))).unwrap()))
        .spawn().unwrap();
    let began = Instant::now();
    let status = loop {
        if let Some(status) = process.try_wait().unwrap() { break status; }
        if began.elapsed() > Duration::from_secs(5) {
            process.kill().unwrap(); let status = process.wait().unwrap();
            write_new(&c.join(format!("{mode}.DONE.txt")), format!("TIMEOUT exit={status} wall={:?}\n", began.elapsed()).as_bytes()).unwrap();
            panic!("child timeout; artifacts retained");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    write_new(&c.join(format!("{mode}.DONE.txt")), format!("exit={:?}\nwall={:?}\n", status.code(), began.elapsed()).as_bytes()).unwrap();
    assert_eq!(status.code(), Some(wanted));
}

#[test]
fn process_cuts_retain_identity_when_written_and_never_resume_effect() {
    for (mode, exit) in [("dirty", 41), ("intent", 42), ("effect", 43)] {
        let c = case(mode); let p = c.join("store"); drop(start(&p)); child(&c, &p, mode, exit);
        let snap = files(&p); let inspected = inspect_invocation(&p, WORLD, 10).unwrap();
        assert_eq!(inspected.current.pending_operation, Some(10));
        assert_eq!(inspected.invocation.is_some(), mode != "dirty");
        if let Some(record) = inspected.invocation { assert_eq!((record.native_operation, record.origin_epoch, record.request.as_slice()), (101, 3, REQUEST)); }
        assert_eq!(p.join("mock_effect.applied").exists(), mode == "effect");
        if mode == "effect" { assert_eq!(fs::read(p.join("mock_effect.applied")).unwrap(), b"one fake effect; cost=1; NOT A NATIVE RECEIPT"); }
        assert!(matches!(Lease::open_existing(&p, WORLD), Err(Error::Dirty { .. })));
        inspect_invocation(&p, WORLD, 10).unwrap();
        assert_eq!(files(&p), snap);
    }
}

#[test]
#[ignore = "subprocess entry explicitly invoked by process-cut test"]
fn child_entry() {
    let mode = std::env::var("POLARIS_INVOCATION_CHILD_MODE").unwrap();
    let p = PathBuf::from(std::env::var_os("POLARIS_INVOCATION_CHILD_STORE").unwrap());
    let mut lease = Lease::open_existing(&p, WORLD).unwrap();
    if mode == "dirty" {
        lease.begin_invocation_after_dirty(0, 10, 101, 3, REQUEST, || std::process::exit(41)).unwrap();
        panic!("cut returned");
    }
    lease.begin_invocation(0, 10, 101, 3, REQUEST).unwrap();
    if mode == "intent" { std::process::exit(42); }
    assert_eq!(mode, "effect");
    write_new(&p.join("mock_effect.applied"), b"one fake effect; cost=1; NOT A NATIVE RECEIPT").unwrap();
    sync_directory(&p).unwrap(); std::process::exit(43);
}

#[test]
fn old_intent_read_under_new_dirty_head_does_not_regress_history() {
    let c = case("historical"); let p = c.join("store"); let (mut lease, r) = begun(&p);
    lease.publish(10, b"completed first invocation").unwrap(); drop(lease);
    let mut lease = Lease::open_existing(&p, WORLD).unwrap();
    lease.begin_invocation(1, 20, 202, 4, b"new input").unwrap(); let snap = files(&p); let head = lease.head();
    assert_eq!(lease.invocation(10).unwrap(), Some(r.clone())); assert_eq!(lease.head(), head);
    assert_eq!(files(&p), snap); drop(lease);
    assert_eq!(inspect_invocation(&p, WORLD, 10).unwrap().invocation, Some(r));
    assert_eq!(files(&p), snap);
}

#[test]
fn prior_payload_corruption_rejects_intent_as_restore_authority() {
    let c = case("payload"); let p = c.join("store"); let (lease, r) = begun(&p); drop(lease);
    let payload = p.join("payloads").join(r.before.payload_name());
    let good = fs::read(&payload).unwrap(); write_new(&p.join("payload.original"), &good).unwrap();
    let mut bad = good; bad[0] ^= 1; fs::write(payload, bad).unwrap(); let snap = files(&p);
    assert!(inspect_invocation(&p, WORLD, 10).is_err());
    assert_eq!(files(&p), snap);
}

#[test]
fn advertised_unbounded_length_is_rejected_before_request_allocation() {
    let c = case("huge_length"); let p = c.join("store"); let (lease, _) = begun(&p); drop(lease);
    let file = path(&p, 10); let mut bad = fs::read(&file).unwrap();
    write_new(&p.join("intent.original"), &bad).unwrap();
    bad[177..185].copy_from_slice(&u64::MAX.to_le_bytes());
    let end = bad.len(); let digest = hash(&bad[..end - 32]); bad[end - 32..].copy_from_slice(&digest);
    fs::write(file, bad).unwrap(); let snap = files(&p);
    assert!(matches!(inspect_invocation(&p, WORLD, 10), Err(Error::InvalidInvocation("request length")) | Err(Error::InvalidInvocation("length overflow"))));
    assert_eq!(files(&p), snap);
}
