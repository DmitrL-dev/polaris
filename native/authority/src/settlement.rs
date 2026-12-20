//! Immutable local-settlement bindings under the existing canonical-store Lease.
//! This layer cannot assert native CompletedUndelivered semantics or consumer ACK.
//! Its caller must validate the complete native snapshot before first settlement.
use super::*;
use std::os::unix::ffi::OsStrExt;

const SETTLEMENT_MAGIC: &[u8; 8] = b"NSACK001";
const SETTLEMENT_VERSION: u32 = 1;
const RECORD_BYTES: usize = 225;
const CHECKSUM_OFFSET: usize = RECORD_BYTES - 32;

/// Historical data, not an action token or restore permit. No endpoint is issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settlement {
    pub head: Head,
    pub operation: u64,
    pub result_sha256: [u8; 32],
}

fn namespace(root: &Path) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"POLARIS-LOCAL-SETTLEMENT-NAMESPACE-V1\0");
    let bytes = root.as_os_str().as_bytes();
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
    h.finalize().into()
}

impl Settlement {
    fn encode(self, root: &Path) -> [u8; RECORD_BYTES] {
        let mut bytes = [0u8; RECORD_BYTES];
        bytes[..8].copy_from_slice(SETTLEMENT_MAGIC);
        bytes[8..12].copy_from_slice(&SETTLEMENT_VERSION.to_le_bytes());
        bytes[12..44].copy_from_slice(&namespace(root));
        bytes[44..153].copy_from_slice(&self.head.encode());
        bytes[153..161].copy_from_slice(&self.operation.to_le_bytes());
        bytes[161..193].copy_from_slice(&self.result_sha256);
        let checksum = hash(&bytes[..CHECKSUM_OFFSET]);
        bytes[CHECKSUM_OFFSET..].copy_from_slice(&checksum);
        bytes
    }

    fn decode(bytes: &[u8; RECORD_BYTES], root: &Path) -> Result<Self, Error> {
        if &bytes[..8] != SETTLEMENT_MAGIC
            || u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != SETTLEMENT_VERSION
            || bytes[12..44] != namespace(root)
            || bytes[CHECKSUM_OFFSET..] != hash(&bytes[..CHECKSUM_OFFSET])
        {
            return Err(Error::Corrupt("settlement version/namespace/checksum"));
        }
        let head = Head::decode(bytes[44..153].try_into().unwrap())?;
        if head.pending_operation.is_some() || head.revision == 0 {
            return Err(Error::Corrupt("settlement requires published clean payload"));
        }
        Ok(Self {
            head,
            operation: u64::from_le_bytes(bytes[153..161].try_into().unwrap()),
            result_sha256: bytes[161..193].try_into().unwrap(),
        })
    }
}

impl Lease {
    fn settlement_path(&self, operation: u64) -> PathBuf {
        self.root.join(format!("settlement_o{operation}.ack"))
    }

    // Reading a previous result while this same Lease has begun a later
    // transaction is allowed. It cannot clear that transaction or mint rights.
    // Opening a dirty store is still refused by the original open_existing.
    fn settlement_live(&self) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        if read_head(&self.root)? != self.head {
            return Err(Error::Corrupt("HEAD changed while reading settlement"));
        }
        Ok(())
    }

    fn checked_history_payload(&self, head: Head) -> Result<Vec<u8>, Error> {
        self.settlement_live()?;
        if head.world != self.head.world {
            return Err(Error::WrongWorld);
        }
        if head.pending_operation.is_some() || head.revision == 0
            || head.revision > self.head.revision
            || head.last_operation > self.head.last_operation
        {
            return Err(Error::Corrupt("settlement unpublished/future/dirty history"));
        }
        // A content hash alone is not historical publication. Bind the exact
        // retained clean control record as well as its complete retained bytes.
        let path = self.root.join("history").join(head.control_name());
        let mut file = File::open(path).map_err(|e| io_at("open completed history", e))?;
        if file.metadata().map_err(|e| io_at("completed history metadata", e))?.len()
            != HEAD_BYTES as u64
        {
            return Err(Error::Corrupt("completed history length"));
        }
        let mut bytes = [0u8; HEAD_BYTES];
        file.read_exact(&mut bytes).map_err(|e| io_at("read completed history", e))?;
        if Head::decode(&bytes)? != head {
            return Err(Error::Corrupt("completed history binding"));
        }
        read_payload(&self.root, head)
    }

    fn read_settlement(&self, operation: u64) -> Result<Option<Settlement>, Error> {
        self.settlement_live()?;
        let mut file = match File::open(self.settlement_path(operation)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io_at("open settlement", error)),
        };
        if file.metadata().map_err(|e| io_at("settlement metadata", e))?.len()
            != RECORD_BYTES as u64
        {
            return Err(Error::Corrupt("settlement length"));
        }
        let mut bytes = [0u8; RECORD_BYTES];
        file.read_exact(&mut bytes).map_err(|e| io_at("read settlement", e))?;
        let receipt = Settlement::decode(&bytes, &self.root)?;
        if receipt.operation != operation {
            return Err(Error::Corrupt("settlement operation binding"));
        }
        self.checked_history_payload(receipt.head)?;
        Ok(Some(receipt))
    }

    /// Return an immutable past binding. Neither HEAD nor pending is changed.
    /// Corruption poisons this live Lease, rather than granting continuation.
    pub fn settlement(&mut self, operation: u64) -> Result<Option<Settlement>, Error> {
        let result = self.read_settlement(operation);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Read the exact retained payload for native validation/result lookup.
    /// This does not deserialize a native owner or authorize action replay.
    pub fn completed_payload(&mut self, head: Head) -> Result<Vec<u8>, Error> {
        let result = self.checked_history_payload(head);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Caller has validated its current completed native result against `head`.
    /// Persist a compact local settlement, then return; this is not consumer ACK.
    /// Exact repeats may refer to a past operation and never regress HEAD.
    /// Unknown write durability poisons this Lease. Reopen must read actual bytes;
    /// a torn/conflicting record is preserved and never overwritten or retried.
    pub fn settle_completed(
        &mut self, head: Head, operation: u64, result_sha256: [u8; 32],
    ) -> Result<Settlement, Error> {
        let requested = Settlement { head, operation, result_sha256 };
        let result = (|| {
            self.settlement_live()?;
            if let Some(existing) = self.read_settlement(operation)? {
                if existing != requested {
                    return Err(Error::Corrupt("conflicting settlement binding"));
                }
                return Ok(existing);
            }
            // No retroactive first settlement of some other historical payload.
            // A prior current payload may only be repeated after its record exists.
            if head != self.head || head.pending_operation.is_some() || head.revision == 0 {
                return Err(Error::Corrupt("first settlement requires current published payload"));
            }
            self.checked_history_payload(head)?;
            self.poisoned = true;
            write_new(&self.settlement_path(operation), &requested.encode(&self.root))?;
            sync_directory(&self.root)?;
            self.poisoned = false;
            Ok(requested)
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
}
