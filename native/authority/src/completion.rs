//! Durable completed-payload bindings. Opaque bytes require caller validation.
use super::*;
use std::os::unix::ffi::OsStrExt;
const MAGIC: &[u8; 8] = b"NCOMP001";
const SIZE: usize = 386;
const CHECKSUM: usize = SIZE - 32;
/// Descriptive receipt, never a Lease, action token or consumer ACK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Completion {
    pub before: Head,
    pub transaction: u64,
    pub native_operation: u64,
    pub origin_epoch: u64,
    pub request_sha256: [u8; 32],
    pub candidate: Head,
    pub result_sha256: [u8; 32],
}
pub struct CompletionValidation<'a> {
    pub before_payload: &'a [u8],
    pub invocation: &'a Invocation,
    pub candidate_payload: &'a [u8],
    pub completion: &'a Completion,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconciliation {
    /// Missing marker never means NOT_APPLIED.
    Unknown { current: Head },
    Committed(Completion),
}
macro_rules! cut {
    ($point:literal) => {{ #[cfg(test)] crate::completion_tests::cut($point); }};
}
fn marker(root: &Path, transaction: u64) -> PathBuf {
    root.join(format!("completion_t{transaction}.ready"))
}
fn namespace(root: &Path) -> [u8; 32] {
    let mut h = Sha256::new(); h.update(b"POLARIS-COMPLETION-NAMESPACE-V1\0");
    let bytes = root.as_os_str().as_bytes(); h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes); h.finalize().into()
}
fn exact_file(path: &Path, expected: &[u8]) -> Result<bool, Error> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(io_at("open completion control", error)),
    };
    if file.metadata().map_err(|e| io_at("completion control metadata", e))?.len() != expected.len() as u64 {
        return Err(Error::Corrupt("completion control length/conflict"));
    }
    let mut bytes = vec![0; expected.len()];
    file.read_exact(&mut bytes).map_err(|e| io_at("read completion control", e))?;
    if bytes != expected { return Err(Error::Corrupt("completion control conflict")); }
    Ok(true)
}
fn ensure_exact(path: &Path, expected: &[u8]) -> Result<(), Error> {
    if exact_file(path, expected)? {
        File::open(path).and_then(|f| f.sync_all()).map_err(|e| io_at("resync exact completion control", e))
    } else { write_new(path, expected) }
}
impl Completion {
    fn validate(&self) -> Result<(), Error> {
        if self.before.pending_operation.is_some() || self.origin_epoch == 0
            || self.transaction <= self.before.last_operation
            || self.before.revision.checked_add(1) != Some(self.candidate.revision)
            || self.candidate.world != self.before.world || self.candidate.last_operation != self.transaction
            || self.candidate.pending_operation.is_some() || self.candidate.payload_size > MAX_PAYLOAD_BYTES as u64 {
            return Err(Error::Corrupt("completion phase/world/transaction/bounds"));
        } Ok(())
    }
    fn encode(&self, root: &Path) -> Result<[u8; SIZE], Error> {
        self.validate()?; let mut b = [0; SIZE];
        b[..8].copy_from_slice(MAGIC); b[8..12].copy_from_slice(&1u32.to_le_bytes());
        b[12..16].copy_from_slice(&(SIZE as u32).to_le_bytes()); b[16..48].copy_from_slice(&namespace(root));
        b[48..157].copy_from_slice(&self.before.encode());
        b[157..165].copy_from_slice(&self.transaction.to_le_bytes());
        b[165..173].copy_from_slice(&self.native_operation.to_le_bytes());
        b[173..181].copy_from_slice(&self.origin_epoch.to_le_bytes());
        b[181..213].copy_from_slice(&self.request_sha256);
        b[213..322].copy_from_slice(&self.candidate.encode()); b[322..354].copy_from_slice(&self.result_sha256);
        let checksum = hash(&b[..CHECKSUM]); b[CHECKSUM..].copy_from_slice(&checksum); Ok(b)
    }
    fn read(root: &Path, transaction: u64) -> Result<Option<Self>, Error> {
        let mut file = match File::open(marker(root, transaction)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io_at("open completion marker", error)),
        };
        if file.metadata().map_err(|e| io_at("completion marker metadata", e))?.len() != SIZE as u64 {
            return Err(Error::Corrupt("completion marker length"));
        }
        let mut b = [0; SIZE]; file.read_exact(&mut b).map_err(|e| io_at("read completion marker", e))?;
        if &b[..8] != MAGIC || b[8..12] != 1u32.to_le_bytes() || b[12..16] != (SIZE as u32).to_le_bytes()
            || b[16..48] != namespace(root) || b[CHECKSUM..] != hash(&b[..CHECKSUM]) {
            return Err(Error::Corrupt("completion marker magic/version/namespace/checksum"));
        }
        let value = Self { before: Head::decode(b[48..157].try_into().unwrap())?,
            transaction: u64::from_le_bytes(b[157..165].try_into().unwrap()),
            native_operation: u64::from_le_bytes(b[165..173].try_into().unwrap()),
            origin_epoch: u64::from_le_bytes(b[173..181].try_into().unwrap()),
            request_sha256: b[181..213].try_into().unwrap(),
            candidate: Head::decode(b[213..322].try_into().unwrap())?, result_sha256: b[322..354].try_into().unwrap() };
        value.validate()?;
        if value.transaction != transaction { return Err(Error::Corrupt("completion marker transaction")); }
        Ok(Some(value))
    }
    fn binds(&self, intent: &Invocation) -> Result<(), Error> {
        if self.before != intent.before || self.transaction != intent.transaction
            || self.native_operation != intent.native_operation || self.origin_epoch != intent.origin_epoch
            || self.request_sha256 != hash(&intent.request) {
            return Err(Error::Corrupt("completion intent/before/request binding"));
        } Ok(())
    }
}
impl Lease {
    /// Persist post-state + READY, without publishing HEAD; this Lease stays poisoned.
    pub fn prepare_completion(&mut self, intent: &Invocation, payload: &[u8], result_sha256: [u8; 32])
        -> Result<Completion, Error> {
        if self.poisoned { return Err(Error::Poisoned); }
        if payload.len() > MAX_PAYLOAD_BYTES { return Err(Error::PayloadTooLarge); }
        // Any subsequent disk uncertainty permanently poisons this live Lease.
        self.poisoned = true;
        let dirty = Head { pending_operation: Some(intent.transaction), ..intent.before };
        if self.head != dirty || read_head(&self.root)? != dirty {
            return Err(Error::Corrupt("completion requires exact dirty parent"));
        }
        let actual = invocation::checked_record(&self.root, self.head, intent.transaction)?
            .ok_or(Error::Missing("invocation"))?;
        if actual != *intent { return Err(Error::Corrupt("completion original invocation differs")); }
        let receipt = Completion { before: intent.before, transaction: intent.transaction,
            native_operation: intent.native_operation, origin_epoch: intent.origin_epoch,
            request_sha256: hash(&intent.request), candidate: Head {
                revision: intent.before.revision.checked_add(1).ok_or(Error::RevisionOverflow)?,
                last_operation: intent.transaction, pending_operation: None,
                payload_size: payload.len() as u64, payload_sha256: hash(payload), ..intent.before }, result_sha256 };
        let bytes = receipt.encode(&self.root)?;
        self.poisoned = true;
        write_new(&self.root.join("payloads").join(receipt.candidate.payload_name()), payload)?;
        sync_directory(&self.root.join("payloads"))?; cut!("payload");
        write_new(&marker(&self.root, intent.transaction), &bytes)?;
        sync_directory(&self.root)?; cut!("marker");
        Ok(receipt)
    }
}
/// Data-only validator runs while permanent LOCK is retained. No Lease escapes.
pub fn reconcile_completion<F>(path: &Path, world: [u8; 32], transaction: u64, validate: F)
    -> Result<Reconciliation, Error>
where F: FnOnce(CompletionValidation<'_>) -> Result<(), Error> {
    let root = fs::canonicalize(path).map_err(|e| io_at("canonical completion namespace", e))?;
    let lock = OpenOptions::new().read(true).write(true).open(root.join("LOCK"))
        .map_err(|e| io_at("open completion permanent lock", e))?; acquire(&lock)?;
    let current = read_head(&root)?;
    if current.world != world { return Err(Error::WrongWorld); }
    read_payload(&root, current)?;
    // Internal holder never escapes; public open_existing still rejects dirty.
    let mut holder = Lease { root, _lock: lock, head: current, poisoned: false };
    let Some(receipt) = Completion::read(&holder.root, transaction)? else {
        return Ok(Reconciliation::Unknown { current });
    };
    let intent = holder.invocation(transaction)?.ok_or(Error::Missing("invocation"))?;
    receipt.binds(&intent)?;
    let dirty = Head { pending_operation: Some(transaction), ..receipt.before };
    let advancing = current == dirty;
    let later_pending_on_candidate = current.pending_operation.is_some()
        && (Head { pending_operation: None, ..current }) == receipt.candidate;
    let historical = later_pending_on_candidate
        || (current.revision > receipt.candidate.revision && current.last_operation > transaction);
    if !advancing && current != receipt.candidate && !historical {
        return Err(Error::Corrupt("completion current HEAD is not exact parent/candidate/history"));
    }
    let clean_bytes = receipt.candidate.encode();
    let history = holder.root.join("history").join(receipt.candidate.control_name());
    let temporary = holder.root.join(format!("{}.tmp", receipt.candidate.control_name()));
    let history_present = exact_file(&history, &clean_bytes)?;
    if !advancing && !history_present { return Err(Error::Missing("completed history")); }
    let temporary_present = exact_file(&temporary, &clean_bytes)?;
    let before_payload = read_payload(&holder.root, receipt.before)?;
    let candidate_payload = read_payload(&holder.root, receipt.candidate)?;
    validate(CompletionValidation { before_payload: &before_payload, invocation: &intent,
        candidate_payload: &candidate_payload, completion: &receipt })?;
    if read_head(&holder.root)? != current { return Err(Error::Corrupt("HEAD changed during completion validator")); }
    // Recheck every bound byte after the mandatory data-only validator.
    if Completion::read(&holder.root, transaction)? != Some(receipt)
        || holder.invocation(transaction)?.as_ref() != Some(&intent)
        || read_payload(&holder.root, receipt.before)? != before_payload
        || read_payload(&holder.root, receipt.candidate)? != candidate_payload
        || exact_file(&history, &clean_bytes)? != history_present
        || exact_file(&temporary, &clean_bytes)? != temporary_present {
        return Err(Error::Corrupt("completion inputs changed during validator"));
    }
    if advancing {
        ensure_exact(&history, &clean_bytes)?; sync_directory(&holder.root.join("history"))?; cut!("history");
        ensure_exact(&temporary, &clean_bytes)?;
        fs::rename(&temporary, holder.root.join("HEAD")).map_err(|e| io_at("completion HEAD rename", e))?;
        sync_directory(&holder.root)?; cut!("head");
    }
    Ok(Reconciliation::Committed(receipt))
}

/// RRECOV1 opt-in: re-acquire a dirty invocation that was never prepared, under the same
/// permanent lock and checks as an ordinary open. Allowed only when HEAD is dirty with exactly
/// this transaction, its retained intent binds that dirty parent, and no completion marker
/// exists. The returned Lease is that same dirty phase: it may only prepare_completion for the
/// returned invocation. Nothing is rolled back, reset or cleared. Only for callers whose action
/// has no effect outside their own durable store before prepare_completion; they must prove it.
pub fn resume_unprepared(path: &Path, world: [u8; 32], transaction: u64) -> Result<(Lease, Invocation), Error> {
    let root = fs::canonicalize(path).map_err(|e| io_at("canonical resume namespace", e))?;
    let lock = OpenOptions::new().read(true).write(true).open(root.join("LOCK"))
        .map_err(|e| io_at("open resume permanent lock", e))?;
    acquire(&lock)?;
    let head = read_head(&root)?;
    if head.world != world { return Err(Error::WrongWorld); }
    read_payload(&root, head)?;
    if head.pending_operation != Some(transaction) {
        return Err(Error::Corrupt("resume requires exactly this pending transaction"));
    }
    let intent = invocation::checked_record(&root, head, transaction)?.ok_or(Error::Missing("invocation"))?;
    if (Head { pending_operation: Some(transaction), ..intent.before }) != head {
        return Err(Error::Corrupt("resume intent does not bind the dirty parent"));
    }
    if Completion::read(&root, transaction)?.is_some() {
        return Err(Error::Corrupt("a prepared completion is reconciled, never resumed"));
    }
    Ok((Lease { root, _lock: lock, head, poisoned: false }, intent))
}
