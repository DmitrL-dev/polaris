//! Cooperating-process authority for one canonical local store, not native authority.
//! No rollback/cloned-directory/hostile-filesystem or power-loss guarantee is made.
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"NRSTR001";
const VERSION: u32 = 1;
const HEAD_BYTES: usize = 109;

#[derive(Debug)]
pub enum Error {
    Locked,
    NamespaceExists,
    Missing(&'static str),
    Corrupt(&'static str),
    WrongWorld,
    Dirty { revision: u64, operation: u64 },
    StaleRevision { expected: u64, actual: u64 },
    NonmonotoneOperation,
    RevisionOverflow,
    NoBegin,
    WrongOperation,
    Poisoned,
    PayloadTooLarge,
    InvalidInvocation(&'static str),
    Io { stage: &'static str, error: io::Error },
}

#[cfg(test)]
mod tests;
mod settlement;
pub use settlement::Settlement;
#[cfg(test)]
mod settlement_tests;
mod invocation;
pub use invocation::{inspect_invocation, Invocation, InvocationInspection, MAX_INVOCATION_BYTES};
mod completion;
pub use completion::{reconcile_completion, resume_unprepared, Completion, CompletionValidation, Reconciliation};
#[cfg(test)]
mod completion_tests;
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for Error {}
fn io_at(stage: &'static str, error: io::Error) -> Error { Error::Io { stage, error } }
fn hash(bytes: &[u8]) -> [u8; 32] { Sha256::digest(bytes).into() }
fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }
fn sync_directory(path: &Path) -> Result<(), Error> {
    File::open(path).and_then(|f| f.sync_all()).map_err(|e| io_at("directory sync", e))
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let mut file=OpenOptions::new().write(true).create_new(true).open(path)
        .map_err(|e| io_at("create immutable/new file", e))?;
    file.write_all(bytes).map_err(|e| io_at("write new file", e))?;
    file.sync_all().map_err(|e| io_at("sync new file", e))
}

/// Descriptive data only. Copying this structure grants no Lease or native rights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub world: [u8; 32],
    pub revision: u64,
    pub last_operation: u64,
    pub pending_operation: Option<u64>,
    pub payload_size: u64,
    pub payload_sha256: [u8; 32],
}
impl Head {
    fn encode(self) -> [u8; HEAD_BYTES] {
        let mut b=[0u8; HEAD_BYTES];b[..8].copy_from_slice(MAGIC);
        b[8..12].copy_from_slice(&VERSION.to_le_bytes());b[12..44].copy_from_slice(&self.world);
        b[44..52].copy_from_slice(&self.revision.to_le_bytes());
        b[52..60].copy_from_slice(&self.last_operation.to_le_bytes());
        b[60]=u8::from(self.pending_operation.is_some());
        b[61..69].copy_from_slice(&self.pending_operation.unwrap_or(0).to_le_bytes());
        b[69..77].copy_from_slice(&self.payload_size.to_le_bytes());b[77..109].copy_from_slice(&self.payload_sha256);b
    }
    fn decode(b: &[u8; HEAD_BYTES]) -> Result<Self, Error> {
        if &b[..8]!=MAGIC || u32::from_le_bytes(b[8..12].try_into().unwrap())!=VERSION { return Err(Error::Corrupt("head magic/version")); }
        let revision=u64::from_le_bytes(b[44..52].try_into().unwrap());
        let last_operation=u64::from_le_bytes(b[52..60].try_into().unwrap());
        let pending=u64::from_le_bytes(b[61..69].try_into().unwrap());
        let pending_operation=match (b[60],pending) {
            (0,0)=>None,(1,n) if n>last_operation=>Some(n),_=>return Err(Error::Corrupt("head phase/operation")),
        };
        let payload_size=u64::from_le_bytes(b[69..77].try_into().unwrap());
        if payload_size>MAX_PAYLOAD_BYTES as u64 || last_operation<revision
            || (revision==0)!=(last_operation==0) {return Err(Error::Corrupt("head bounds"));}
        Ok(Self {world:b[12..44].try_into().unwrap(),revision,last_operation,pending_operation,
            payload_size,payload_sha256:b[77..109].try_into().unwrap()})
    }
    fn payload_name(self) -> String {
        format!("r{}_o{}_{}.payload",self.revision,self.last_operation,hex(&self.payload_sha256))
    }
    fn control_name(self) -> String {
        format!("r{}_o{}_p{}_{}.head",self.revision,self.last_operation,
            self.pending_operation.unwrap_or(0),if self.pending_operation.is_some(){"dirty"}else{"clean"})
    }
}

fn read_head(root: &Path) -> Result<Head, Error> {
    let mut file=File::open(root.join("HEAD")).map_err(|e| if e.kind()==io::ErrorKind::NotFound {
        Error::Missing("HEAD") } else {io_at("open HEAD",e)})?;
    if file.metadata().map_err(|e|io_at("HEAD metadata",e))?.len()!=HEAD_BYTES as u64 {return Err(Error::Corrupt("head length"));}
    let mut bytes=[0u8;HEAD_BYTES];file.read_exact(&mut bytes).map_err(|e|io_at("read HEAD",e))?;Head::decode(&bytes)
}
fn read_payload(root: &Path, head: Head) -> Result<Vec<u8>, Error> {
    let file=File::open(root.join("payloads").join(head.payload_name())).map_err(|e| if e.kind()==io::ErrorKind::NotFound {
        Error::Missing("payload") } else {io_at("open payload",e)})?;
    if file.metadata().map_err(|e|io_at("payload metadata",e))?.len()!=head.payload_size {return Err(Error::Corrupt("payload length"));}
    let mut bytes=Vec::new();file.take(MAX_PAYLOAD_BYTES as u64+1).read_to_end(&mut bytes).map_err(|e|io_at("read payload",e))?;
    if bytes.len() as u64!=head.payload_size || hash(&bytes)!=head.payload_sha256 {return Err(Error::Corrupt("payload digest/length"));}
    Ok(bytes)
}
fn acquire(file: &File) -> Result<(), Error> {
    match file.try_lock() {Ok(())=>Ok(()),Err(TryLockError::WouldBlock)=>Err(Error::Locked),
        Err(TryLockError::Error(e))=>Err(io_at("exclusive OS lock",e))}
}
fn persist_head(root: &Path, head: Head) -> Result<(), Error> {
    let bytes=head.encode();let name=head.control_name();
    // Immutable historical control records are distinct from the authoritative pointer.
    write_new(&root.join("history").join(&name),&bytes)?;sync_directory(&root.join("history"))?;
    let temporary=root.join(format!("{name}.tmp"));write_new(&temporary,&bytes)?;
    fs::rename(&temporary,root.join("HEAD")).map_err(|e|io_at("atomic HEAD rename",e))?;
    sync_directory(root)
}

/// A single live OS lock. No Clone/Deserialize, file export, unlock or reset API.
/// Drop/exit releases the OS lock; the permanent LOCK inode is never replaced.
pub struct Lease { root: PathBuf, _lock: File, head: Head, poisoned: bool }
impl Lease {
    /// Explicit new namespace only. Partial failure leaves all created files in place.
    pub fn bootstrap(path: &Path, world: [u8;32], initial: &[u8]) -> Result<Self, Error> {
        if initial.len()>MAX_PAYLOAD_BYTES {return Err(Error::PayloadTooLarge);}
        fs::create_dir(path).map_err(|e|if e.kind()==io::ErrorKind::AlreadyExists {Error::NamespaceExists}else{io_at("create namespace",e)})?;
        let root=fs::canonicalize(path).map_err(|e|io_at("canonical namespace",e))?;
        let lock=OpenOptions::new().read(true).write(true).create_new(true).open(root.join("LOCK"))
            .map_err(|e|io_at("create permanent lock",e))?;
        acquire(&lock)?;lock.sync_all().map_err(|e|io_at("sync permanent lock",e))?;
        fs::create_dir(root.join("payloads")).map_err(|e|io_at("create payload directory",e))?;
        fs::create_dir(root.join("history")).map_err(|e|io_at("create history directory",e))?;sync_directory(&root)?;
        let head=Head {world,revision:0,last_operation:0,pending_operation:None,
            payload_size:initial.len() as u64,payload_sha256:hash(initial)};
        write_new(&root.join("payloads").join(head.payload_name()),initial)?;sync_directory(&root.join("payloads"))?;
        persist_head(&root,head)?;sync_directory(root.parent().ok_or(Error::Corrupt("namespace parent"))?)?;
        Ok(Self {root,_lock:lock,head,poisoned:false})
    }
    /// Never creates anything and never accepts temporary files as a committed head.
    pub fn open_existing(path: &Path, expected_world: [u8;32]) -> Result<Self, Error> {
        let root=fs::canonicalize(path).map_err(|e|io_at("canonical existing namespace",e))?;
        let lock=OpenOptions::new().read(true).write(true).open(root.join("LOCK"))
            .map_err(|e|io_at("open existing permanent lock",e))?;acquire(&lock)?;
        let head=read_head(&root)?;if head.world!=expected_world {return Err(Error::WrongWorld);}
        read_payload(&root,head)?;
        if let Some(operation)=head.pending_operation {return Err(Error::Dirty {revision:head.revision,operation});}
        Ok(Self {root,_lock:lock,head,poisoned:false})
    }
    pub fn head(&self) -> Head {self.head}
    pub fn is_poisoned(&self) -> bool {self.poisoned}
    pub fn payload(&mut self) -> Result<Vec<u8>, Error> {
        if self.poisoned {return Err(Error::Poisoned);}
        match read_payload(&self.root,self.head) {Ok(bytes)=>Ok(bytes),Err(error)=>{self.poisoned=true;Err(error)}}
    }
    /// Operation is this store's monotone transaction-id, not a native action/repair id.
    /// Native identities belong unchanged inside a future opaque payload.
    /// Ok acknowledges durable dirty control before the cooperating caller's action.
    /// It grants no native/kernel capability. Any I/O uncertainty poisons this Lease.
    pub fn begin(&mut self, expected_revision: u64, operation: u64) -> Result<(), Error> {
        if self.poisoned {return Err(Error::Poisoned);}
        if let Some(operation)=self.head.pending_operation {return Err(Error::Dirty {revision:self.head.revision,operation});}
        if expected_revision!=self.head.revision {return Err(Error::StaleRevision {expected:expected_revision,actual:self.head.revision});}
        if operation<=self.head.last_operation {return Err(Error::NonmonotoneOperation);}
        self.head.revision.checked_add(1).ok_or(Error::RevisionOverflow)?;
        // Validate only current control/data under the still-held OS lock. Do not
        // grant action admission from a cached head whose saved bytes have changed.
        self.poisoned=true;
        if read_head(&self.root)?!=self.head {return Err(Error::Corrupt("HEAD changed while leased"));}
        read_payload(&self.root,self.head)?;
        let dirty=Head {pending_operation:Some(operation),..self.head};
        persist_head(&self.root,dirty)?;self.head=dirty;self.poisoned=false;Ok(())
    }
    /// Publish once under this same still-held lock. An error may follow HEAD rename;
    /// never retry in this Lease. A new open reads the actual committed pointer.
    pub fn publish(&mut self, operation: u64, bytes: &[u8]) -> Result<(), Error> {
        if self.poisoned {return Err(Error::Poisoned);}
        let pending=self.head.pending_operation.ok_or(Error::NoBegin)?;
        if operation!=pending {return Err(Error::WrongOperation);}
        if bytes.len()>MAX_PAYLOAD_BYTES {return Err(Error::PayloadTooLarge);}
        let clean=Head {revision:self.head.revision.checked_add(1).ok_or(Error::RevisionOverflow)?,
            last_operation:operation,pending_operation:None,payload_size:bytes.len() as u64,payload_sha256:hash(bytes),..self.head};
        self.poisoned=true;
        write_new(&self.root.join("payloads").join(clean.payload_name()),bytes)?;sync_directory(&self.root.join("payloads"))?;
        persist_head(&self.root,clean)?;self.head=clean;self.poisoned=false;Ok(())
    }
}
