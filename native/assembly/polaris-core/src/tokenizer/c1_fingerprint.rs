//! Bounded logical raw-state fingerprint for the retained original tokenizer.
//! No reconstruction: opaque hasher/table/allocation internals remain in the
//! original, immutably borrowed object. This stream is not a portable snapshot.
use super::BPETokenizer;
use sha2::{Digest, Sha256};

const TOKENIZER_DOMAIN: &[u8] = b"Polaris/C1/tokenizer-state/v1\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FingerprintFault {
    EncodedBytesLimit,
    LengthOverflow,
    StateChanged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1Fingerprint {
    pub(crate) digest: [u8; 32],
    pub(crate) encoded_bytes: u64,
}

/// Incremental SHA-256; no heap image, normalization, serde, RNG or native call.
/// The ceiling bounds this stream only, not total resident memory or attempt cost.
pub(crate) struct C1RawHasher {
    hash: Sha256,
    used: u64,
    limit: u64,
}

impl C1RawHasher {
    pub(crate) fn new(limit: u64) -> Self {
        Self { hash: Sha256::new(), used: 0, limit }
    }

    fn require(&self, bytes: u64) -> Result<(), C1FingerprintFault> {
        let end = self.used.checked_add(bytes).ok_or(C1FingerprintFault::LengthOverflow)?;
        if end > self.limit { return Err(C1FingerprintFault::EncodedBytesLimit); }
        Ok(())
    }

    /// Lower-bound work guard before iterating a container. Per-item writes
    /// still check their exact length. This does not reserve or allocate bytes.
    pub(crate) fn ensure_items(
        &self, count: usize, minimum_bytes: u64,
    ) -> Result<(), C1FingerprintFault> {
        let count = u64::try_from(count).map_err(|_| C1FingerprintFault::LengthOverflow)?;
        self.require(count.checked_mul(minimum_bytes).ok_or(C1FingerprintFault::LengthOverflow)?)
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) -> Result<(), C1FingerprintFault> {
        let count = u64::try_from(value.len()).map_err(|_| C1FingerprintFault::LengthOverflow)?;
        self.require(count)?;
        self.hash.update(value);
        self.used += count;
        Ok(())
    }

    pub(crate) fn tag(&mut self, value: u8) -> Result<(), C1FingerprintFault> {
        self.bytes(&[value])
    }

    pub(crate) fn usize(&mut self, value: usize) -> Result<(), C1FingerprintFault> {
        let value = u64::try_from(value).map_err(|_| C1FingerprintFault::LengthOverflow)?;
        self.bytes(&value.to_le_bytes())
    }

    pub(crate) fn isize(&mut self, value: isize) -> Result<(), C1FingerprintFault> {
        let value = i64::try_from(value).map_err(|_| C1FingerprintFault::LengthOverflow)?;
        self.bytes(&value.to_le_bytes())
    }

    pub(crate) fn f32(&mut self, value: f32) -> Result<(), C1FingerprintFault> {
        self.bytes(&value.to_bits().to_le_bytes())
    }

    pub(crate) fn option_usize(&mut self, value: Option<usize>) -> Result<(), C1FingerprintFault> {
        match value {
            None => self.tag(0),
            Some(value) => { self.tag(1)?; self.usize(value) }
        }
    }

    pub(crate) fn string(&mut self, value: &String) -> Result<(), C1FingerprintFault> {
        self.usize(value.len())?;
        self.usize(value.capacity())?;
        self.bytes(value.as_bytes())
    }

    pub(crate) fn finish(self) -> C1Fingerprint {
        C1Fingerprint { digest: self.hash.finalize().into(), encoded_bytes: self.used }
    }
}

/// Every native field is destructured without `..`: a future field addition
/// must be reviewed at compilation. Current evidence is source/parse-only.
pub(crate) fn append_tokenizer(
    source: &BPETokenizer, out: &mut C1RawHasher,
) -> Result<(), C1FingerprintFault> {
    let BPETokenizer { vocab, merges, token_to_id, pad_id, bos_id, eos_id, unk_id } = source;
    out.bytes(TOKENIZER_DOMAIN)?;
    out.tag(1)?;
    out.usize(vocab.len())?;
    out.usize(vocab.capacity())?;
    out.ensure_items(vocab.len(), 16)?;
    for token in vocab { out.string(token)?; }
    out.tag(2)?;
    out.usize(merges.len())?;
    out.usize(merges.capacity())?;
    out.ensure_items(merges.len(), 32)?;
    for (left, right) in merges { out.string(left)?; out.string(right)?; }
    out.tag(3)?;
    out.usize(token_to_id.len())?;
    out.usize(token_to_id.capacity())?;
    out.ensure_items(token_to_id.len(), 24)?;
    // Original iteration order; never sort, rebuild or replace the map.
    // Opaque RandomState/table metadata are RETAINED, not encoded here.
    for (token, id) in token_to_id { out.string(token)?; out.usize(*id)?; }
    out.tag(4)?; out.usize(*pad_id)?;
    out.tag(5)?; out.usize(*bos_id)?;
    out.tag(6)?; out.usize(*eos_id)?;
    out.tag(7)?; out.usize(*unk_id)?;
    Ok(())
}

#[cfg(test)]
mod tests;
