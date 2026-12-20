//! Durable invocation identity, never an effect receipt or an action capability.
//! Native callers must validate/encode their complete request before this gate.
use super::*;
use std::os::unix::ffi::OsStrExt;

pub const MAX_INVOCATION_BYTES: usize = 64 * 1024;
const MAGIC: &[u8; 8] = b"NINTN001";
const PREFIX: usize = 185;
const OVERHEAD: usize = PREFIX + 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invocation {
    pub before: Head,
    pub transaction: u64,
    pub native_operation: u64,
    pub origin_epoch: u64,
    /// Exact caller bytes: the component neither interprets nor executes them.
    pub request: Vec<u8>,
}

/// Descriptive observation under a temporary OS lock. No Lease is returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvocationInspection {
    pub current: Head,
    /// None means only that this record was not found, never NOT_APPLIED.
    pub invocation: Option<Invocation>,
}

fn namespace(root: &Path) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"POLARIS-INVOCATION-NAMESPACE-V1\0");
    let b = root.as_os_str().as_bytes();
    h.update((b.len() as u64).to_le_bytes());
    h.update(b);
    h.finalize().into()
}

fn path(root: &Path, transaction: u64) -> PathBuf {
    root.join(format!("invocation_t{transaction}.intent"))
}

fn validate(before: Head, transaction: u64, epoch: u64, size: usize) -> Result<usize, Error> {
    if before.pending_operation.is_some() || transaction <= before.last_operation || epoch == 0 {
        return Err(Error::InvalidInvocation("phase/transaction/origin epoch"));
    }
    if size == 0 || size > MAX_INVOCATION_BYTES {
        return Err(Error::InvalidInvocation("request length"));
    }
    size.checked_add(OVERHEAD).ok_or(Error::InvalidInvocation("encoded length overflow"))
}

impl Invocation {
    fn encode(&self, root: &Path) -> Result<Vec<u8>, Error> {
        let size = validate(self.before, self.transaction, self.origin_epoch, self.request.len())?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|_| Error::InvalidInvocation("allocation"))?;
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&namespace(root));
        bytes.extend_from_slice(&self.before.encode());
        bytes.extend_from_slice(&self.transaction.to_le_bytes());
        bytes.extend_from_slice(&self.native_operation.to_le_bytes());
        bytes.extend_from_slice(&self.origin_epoch.to_le_bytes());
        bytes.extend_from_slice(&(self.request.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&self.request);
        let digest = hash(&bytes);
        bytes.extend_from_slice(&digest);
        Ok(bytes)
    }
}

fn read_record(root: &Path, transaction: u64) -> Result<Option<Invocation>, Error> {
    let mut f = match File::open(path(root, transaction)) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_at("open invocation", e)),
    };
    let size = f.metadata().map_err(|e| io_at("invocation metadata", e))?.len();
    if !(OVERHEAD as u64..=(OVERHEAD + MAX_INVOCATION_BYTES) as u64).contains(&size) {
        return Err(Error::InvalidInvocation("record length"));
    }
    let mut prefix = [0u8; PREFIX];
    f.read_exact(&mut prefix).map_err(|e| io_at("read invocation prefix", e))?;
    if &prefix[..8] != MAGIC || prefix[8..12] != 1u32.to_le_bytes()
        || prefix[12..44] != namespace(root) {
        return Err(Error::InvalidInvocation("version/namespace"));
    }
    let before = Head::decode(prefix[44..153].try_into().unwrap())?;
    let stored_transaction = u64::from_le_bytes(prefix[153..161].try_into().unwrap());
    let native_operation = u64::from_le_bytes(prefix[161..169].try_into().unwrap());
    let origin_epoch = u64::from_le_bytes(prefix[169..177].try_into().unwrap());
    let length64 = u64::from_le_bytes(prefix[177..185].try_into().unwrap());
    let length = usize::try_from(length64).map_err(|_| Error::InvalidInvocation("length overflow"))?;
    if validate(before, stored_transaction, origin_epoch, length)? as u64 != size
        || stored_transaction != transaction {
        return Err(Error::InvalidInvocation("length/transaction binding"));
    }
    // The on-disk size and all bounds were checked before allocating request.
    let mut request = Vec::new();
    request.try_reserve_exact(length).map_err(|_| Error::InvalidInvocation("allocation"))?;
    request.resize(length, 0);
    f.read_exact(&mut request).map_err(|e| io_at("read invocation request", e))?;
    let mut checksum = [0u8; 32];
    f.read_exact(&mut checksum).map_err(|e| io_at("read invocation checksum", e))?;
    let mut h = Sha256::new(); h.update(prefix); h.update(&request);
    let expected: [u8; 32] = h.finalize().into();
    if checksum != expected { return Err(Error::InvalidInvocation("checksum")); }
    Ok(Some(Invocation { before, transaction, native_operation, origin_epoch, request }))
}

fn historical_head(root: &Path, name: &str) -> Result<Head, Error> {
    let mut f = File::open(root.join("history").join(name)).map_err(|e| io_at("invocation history", e))?;
    if f.metadata().map_err(|e| io_at("invocation history metadata", e))?.len() != HEAD_BYTES as u64 {
        return Err(Error::InvalidInvocation("history length"));
    }
    let mut bytes = [0u8; HEAD_BYTES];
    f.read_exact(&mut bytes).map_err(|e| io_at("read invocation history", e))?;
    Head::decode(&bytes)
}

pub(super) fn checked_record(root: &Path, current: Head, transaction: u64) -> Result<Option<Invocation>, Error> {
    let Some(record) = read_record(root, transaction)? else { return Ok(None); };
    let before = record.before;
    if before.world != current.world || historical_head(root, &before.control_name())? != before {
        return Err(Error::InvalidInvocation("prior history/world binding"));
    }
    read_payload(root, before)?;
    let dirty = Head { pending_operation: Some(transaction), ..before };
    if current != dirty {
        // A retained intent at an older revision must have a real corresponding
        // publication. Neither arbitrary files nor a future id establish this.
        let revision = before.revision.checked_add(1).ok_or(Error::RevisionOverflow)?;
        let name = format!("r{revision}_o{transaction}_p0_clean.head");
        let completed = historical_head(root, &name)?;
        if completed.world != current.world || completed.revision != revision
            || completed.last_operation != transaction || completed.pending_operation.is_some()
            || current.revision < revision || current.last_operation < transaction {
            return Err(Error::InvalidInvocation("publication binding"));
        }
        read_payload(root, completed)?;
    }
    Ok(Some(record))
}

impl Lease {
    /// First dirty the store, then durably bind the invocation before returning.
    /// Any error after begin retains pending and poisons this Lease. Never retry
    /// the action or treat this data as a native/world execution capability.
    pub fn begin_invocation(&mut self, expected_revision: u64, transaction: u64,
        native_operation: u64, origin_epoch: u64, request: &[u8]) -> Result<Invocation, Error> {
        self.begin_invocation_after_dirty(expected_revision, transaction, native_operation,
            origin_epoch, request, || {})
    }

    fn begin_invocation_after_dirty<F: FnOnce()>(&mut self, expected_revision: u64,
        transaction: u64, native_operation: u64, origin_epoch: u64, request: &[u8], cut: F)
        -> Result<Invocation, Error> {
        validate(self.head, transaction, origin_epoch, request.len())?;
        let record = Invocation { before: self.head, transaction, native_operation,
            origin_epoch, request: request.to_vec() };
        let bytes = record.encode(&self.root)?;
        self.begin(expected_revision, transaction)?;
        self.poisoned = true;
        cut();
        write_new(&path(&self.root, transaction), &bytes)?;
        sync_directory(&self.root)?;
        // Same live Lease and still dirty: only the caller's existing authority
        // can execute; inspection/reopen never reconstructs that authority.
        self.poisoned = false;
        Ok(record)
    }

    /// Historical data only, including while a newer operation is pending.
    pub fn invocation(&mut self, transaction: u64) -> Result<Option<Invocation>, Error> {
        let result = (|| {
            if self.poisoned { return Err(Error::Poisoned); }
            if read_head(&self.root)? != self.head { return Err(Error::Corrupt("HEAD changed while reading intent")); }
            checked_record(&self.root, self.head, transaction)
        })();
        if result.is_err() { self.poisoned = true; }
        result
    }
}

/// Read intent under the permanent exclusive lock even if HEAD is dirty.
/// The lock is released before return; this never returns a live Lease/owner.
pub fn inspect_invocation(path: &Path, world: [u8; 32], transaction: u64)
    -> Result<InvocationInspection, Error> {
    let root = fs::canonicalize(path).map_err(|e| io_at("canonical invocation namespace", e))?;
    let lock = OpenOptions::new().read(true).write(true).open(root.join("LOCK"))
        .map_err(|e| io_at("open invocation permanent lock", e))?;
    acquire(&lock)?;
    let current = read_head(&root)?;
    if current.world != world { return Err(Error::WrongWorld); }
    read_payload(&root, current)?;
    let invocation = checked_record(&root, current, transaction)?;
    Ok(InvocationInspection { current, invocation })
}

#[cfg(test)]
#[path = "invocation_tests.rs"]
mod tests;
