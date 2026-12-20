use super::*;
use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const WORLD: [u8; 32] = [17; 32];
const NATIVE_OPERATION: u64 = 41;
const COMPLETED: &[u8] = b"opaque completed native payload; report=41; mechanics=done; feedback=sealed";
const RESULT: &[u8] = b"completed result for native operation 41";
static CASE: AtomicU64 = AtomicU64::new(0);

fn case(name: &str) -> PathBuf {
    let root = PathBuf::from(std::env::var_os("POLARIS_AUTHORITY_TEST_ROOT").expect("explicit retained fixture root"));
    let root = root.canonicalize().unwrap();
    let results = Path::new(env!("CARGO_MANIFEST_DIR")).join("results").canonicalize().unwrap();
    assert!(root.starts_with(results) && root.is_dir(), "fixtures stay under authority/results");
    for _ in 0..100 {
        let path = root.join(format!("settlement_{name}_{}_{}", std::process::id(), CASE.fetch_add(1, Ordering::SeqCst)));
        match fs::create_dir(&path) {
            Ok(()) => return path,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => panic!("fixture create: {error}"),
        }
    }
    panic!("fresh fixture unavailable; all previous files retained")
}

fn files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(base: &Path, here: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(here).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() { visit(base, &path, out); }
            else { out.insert(path.strip_prefix(base).unwrap().to_path_buf(), fs::read(path).unwrap()); }
        }
    }
    let mut out = BTreeMap::new();
    visit(root, root, &mut out);
    out
}

fn completed(store: &Path) -> (Lease, Head) {
    let mut lease = Lease::bootstrap(store, WORLD, b"bootstrap, not completed").unwrap();
    lease.begin(0, 10).unwrap();
    lease.publish(10, COMPLETED).unwrap();
    let head = lease.head();
    assert_eq!(head.pending_operation, None);
    (lease, head)
}

fn assert_binding(binding: &Settlement, head: Head) {
    assert_eq!(binding.head, head);
    assert_eq!(binding.operation, NATIVE_OPERATION);
    assert_eq!(binding.result_sha256, hash(RESULT));
}

fn child(case: &Path, store: &Path, mode: &str, wanted: i32) {
    let argv = ["--exact", "settlement_tests::child_entry", "--ignored", "--nocapture"];
    write_new(&case.join(format!("child_{mode}.START.txt")),
              format!("exe={}\nargs={argv:?}\nmode={mode}\nstore={}\n", std::env::current_exe().unwrap().display(), store.display()).as_bytes()).unwrap();
    let mut process = Command::new(std::env::current_exe().unwrap()).args(argv)
        .env("POLARIS_SETTLEMENT_CHILD_MODE", mode).env("POLARIS_SETTLEMENT_CHILD_STORE", store)
        .stdout(Stdio::from(OpenOptions::new().write(true).create_new(true).open(case.join(format!("child_{mode}.stdout.log"))).unwrap()))
        .stderr(Stdio::from(OpenOptions::new().write(true).create_new(true).open(case.join(format!("child_{mode}.stderr.log"))).unwrap()))
        .spawn().unwrap();
    let start = Instant::now();
    let status = loop {
        if let Some(status) = process.try_wait().unwrap() { break status; }
        if start.elapsed() > Duration::from_secs(5) {
            process.kill().unwrap();
            let status = process.wait().unwrap();
            write_new(&case.join(format!("child_{mode}.DONE.txt")), format!("TIMEOUT\nstatus={status}\nwall={:?}\n", start.elapsed()).as_bytes()).unwrap();
            panic!("child timeout; logs and partial fixtures preserved")
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    write_new(&case.join(format!("child_{mode}.DONE.txt")), format!("exit={:?}\nwall={:?}\n", status.code(), start.elapsed()).as_bytes()).unwrap();
    assert_eq!(status.code(), Some(wanted), "child artifacts: {}", case.display());
}

#[test]
fn process_exit_after_publish_before_ack_and_after_ack_before_return() {
    for (mode, exit) in [("published", 31), ("acknowledged", 32)] {
        let c = case(mode);
        let store = c.join("store");
        drop(Lease::bootstrap(&store, WORLD, b"bootstrap, not completed").unwrap());
        child(&c, &store, mode, exit);
        let mut lease = Lease::open_existing(&store, WORLD).unwrap();
        let head = lease.head();
        assert_eq!((head.revision, head.last_operation, head.pending_operation), (1, 10, None));
        assert_eq!(lease.completed_payload(head).unwrap(), COMPLETED);
        let before = files(&store);
        let previous = lease.settlement(NATIVE_OPERATION).unwrap();
        assert_eq!(previous.is_some(), mode == "acknowledged");
        assert_eq!(files(&store), before, "lookup is read-only");
        if let Some(binding) = previous { assert_binding(&binding, head); }
        let binding = lease.settle_completed(head, NATIVE_OPERATION, hash(RESULT)).unwrap();
        assert_binding(&binding, head);
        let after = files(&store);
        if mode == "acknowledged" { assert_eq!(after, before, "repeat writes nothing"); }
        else {
            let mut expected = before;
            expected.insert(PathBuf::from("settlement_o41.ack"), fs::read(store.join("settlement_o41.ack")).unwrap());
            assert_eq!(after, expected, "only ACK is added");
        }
        assert_eq!(fs::metadata(store.join("settlement_o41.ack")).unwrap().len(), 225);
        assert_eq!(lease.head(), head);
    }
}

#[test]
fn old_binding_lookup_and_exact_repeat_survive_reopen_new_operation_and_dirty_head() {
    let c = case("old_binding"); let store = c.join("store");
    let (mut lease, old) = completed(&store);
    assert_binding(&lease.settle_completed(old, NATIVE_OPERATION, hash(RESULT)).unwrap(), old);
    drop(lease);
    let mut lease = Lease::open_existing(&store, WORLD).unwrap();
    let clean = files(&store);
    assert_binding(&lease.settlement(NATIVE_OPERATION).unwrap().unwrap(), old);
    assert_eq!(files(&store), clean);
    lease.begin(1, 20).unwrap(); lease.publish(20, b"later completed opaque payload").unwrap();
    lease.begin(2, 30).unwrap();
    let dirty_head = lease.head(); let before = files(&store);
    assert_binding(&lease.settlement(NATIVE_OPERATION).unwrap().unwrap(), old);
    assert_binding(&lease.settle_completed(old, NATIVE_OPERATION, hash(RESULT)).unwrap(), old);
    assert_eq!(lease.completed_payload(old).unwrap(), COMPLETED);
    assert_eq!(lease.head(), dirty_head); assert_eq!(files(&store), before);
    drop(lease);
    assert!(matches!(Lease::open_existing(&store, WORLD), Err(Error::Dirty { revision: 2, operation: 30 })));
    assert_eq!(files(&store), before, "lookup/repeat never cleans dirty HEAD");
}

#[test]
fn first_settlement_requires_current_clean_nonbootstrap_publication() {
    for mode in ["bootstrap", "later_clean", "later_dirty"] {
        let c = case(mode); let store = c.join("store");
        let mut lease = Lease::bootstrap(&store, WORLD, b"initial").unwrap();
        let mut supplied = lease.head();
        if mode != "bootstrap" {
            lease.begin(0, 10).unwrap(); lease.publish(10, COMPLETED).unwrap(); supplied = lease.head();
            lease.begin(1, 20).unwrap();
            if mode == "later_clean" { lease.publish(20, b"newer publication").unwrap(); }
        }
        let before = files(&store); let head = lease.head();
        assert!(lease.settle_completed(supplied, NATIVE_OPERATION, hash(RESULT)).is_err());
        assert_eq!(lease.head(), head); assert_eq!(files(&store), before);
        assert!(!store.join("settlement_o41.ack").exists());
    }
}

#[test]
fn conflicting_result_world_revision_and_payload_head_never_overwrite() {
    for mode in ["result", "world", "revision", "payload", "pending"] {
        let c = case(mode); let store = c.join("store"); let (mut lease, head) = completed(&store);
        lease.settle_completed(head, NATIVE_OPERATION, hash(RESULT)).unwrap();
        let mut supplied = head; let mut result = hash(RESULT);
        match mode {
            "result" => result = hash(b"conflicting result"),
            "world" => supplied.world = [99; 32],
            "revision" => supplied.revision += 1,
            "payload" => supplied.payload_sha256 = [99; 32],
            "pending" => supplied.pending_operation = Some(20),
            _ => unreachable!(),
        }
        let before = files(&store);
        assert!(lease.settle_completed(supplied, NATIVE_OPERATION, result).is_err());
        assert_eq!(files(&store), before); assert_eq!(lease.head(), head);
    }
}

#[test]
fn copied_ack_rejects_foreign_canonical_path_or_world() {
    for foreign_world in [false, true] {
        let c = case("foreign_ack"); let source = c.join("source"); let target = c.join("target");
        let (mut origin, head) = completed(&source);
        origin.settle_completed(head, NATIVE_OPERATION, hash(RESULT)).unwrap();
        let mut recipient = Lease::bootstrap(&target, if foreign_world { [18; 32] } else { WORLD }, b"bootstrap, not completed").unwrap();
        recipient.begin(0, 10).unwrap(); recipient.publish(10, COMPLETED).unwrap();
        write_new(&target.join("settlement_o41.ack"), &fs::read(source.join("settlement_o41.ack")).unwrap()).unwrap();
        let before = files(&target);
        assert!(recipient.settlement(NATIVE_OPERATION).is_err());
        assert_eq!(files(&target), before);
    }
}

#[test]
fn torn_or_checksum_corrupt_ack_never_overwrites_or_admits() {
    for mode in ["torn", "checksum"] {
        let c = case(mode); let store = c.join("store"); let (mut lease, head) = completed(&store);
        lease.settle_completed(head, NATIVE_OPERATION, hash(RESULT)).unwrap();
        let ack = store.join("settlement_o41.ack"); let mut bytes = fs::read(&ack).unwrap();
        fs::rename(&ack, store.join("settlement_o41.ack.preserved")).unwrap();
        if mode == "torn" { bytes.truncate(224); } else { bytes[224] ^= 1; }
        write_new(&ack, &bytes).unwrap();
        let before = files(&store);
        assert!(lease.settlement(NATIVE_OPERATION).is_err());
        assert_eq!(files(&store), before);
    }
}

#[test]
fn corrupt_historical_completed_payload_rejects_lookup_and_retrieval() {
    for mode in ["lookup", "payload"] {
        let c = case(mode); let store = c.join("store"); let (mut lease, old) = completed(&store);
        lease.settle_completed(old, NATIVE_OPERATION, hash(RESULT)).unwrap();
        lease.begin(1, 20).unwrap(); lease.publish(20, b"current valid payload").unwrap();
        let historical = store.join("payloads").join(old.payload_name());
        fs::rename(&historical, historical.with_extension("preserved")).unwrap();
        let mut changed = COMPLETED.to_vec(); changed[0] ^= 1; write_new(&historical, &changed).unwrap();
        let before = files(&store);
        if mode == "lookup" { assert!(lease.settlement(NATIVE_OPERATION).is_err()); }
        else { assert!(lease.completed_payload(old).is_err()); }
        assert_eq!(files(&store), before);
    }
}

#[test]
#[ignore = "invoked only by a bounded parent subprocess with explicit settlement mode"]
fn child_entry() {
    let mode = std::env::var("POLARIS_SETTLEMENT_CHILD_MODE").expect("child mode");
    let store = PathBuf::from(std::env::var_os("POLARIS_SETTLEMENT_CHILD_STORE").expect("child store"));
    let mut lease = Lease::open_existing(&store, WORLD).unwrap();
    lease.begin(0, 10).unwrap(); lease.publish(10, COMPLETED).unwrap(); let head = lease.head();
    if mode == "published" { std::process::exit(31); }
    assert_eq!(mode, "acknowledged");
    lease.settle_completed(head, NATIVE_OPERATION, hash(RESULT)).unwrap();
    // The simulated crash is after durable ACK but before responding to the caller.
    // process::exit skips Drop; it is not SIGKILL or a power-loss experiment.
    std::process::exit(32);
}
