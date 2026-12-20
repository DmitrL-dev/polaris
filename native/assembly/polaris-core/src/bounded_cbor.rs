//! One output Vec for bounded CBOR, optionally preceded by a 24-byte header.
//! Limits cover encoded length, not allocator capacity or process RSS. These
//! data-only APIs perform no file publication, restoration or authority grant.
use serde::Serialize;
use std::io::{self, Write};

pub const PREFIX_LEN: usize = 24;

/// Arithmetic-only planning, before any reserve or extension. Also exercised
/// with virtual lengths that cannot safely be materialized as slices.
fn checked_end(current: usize, incoming: usize, limit: usize) -> io::Result<usize> {
    let end = current.checked_add(incoming)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "encoded length overflow"))?;
    if end > limit {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "encoded length exceeds limit"));
    }
    Ok(end)
}

fn growth_target(end: usize, capacity: usize, limit: usize) -> usize {
    end.max(capacity.checked_mul(2).unwrap_or(limit).min(limit))
}

pub struct BoundedBuffer {
    bytes: Vec<u8>,
    limit: usize,
    prefix_len: usize,
    poisoned: bool,
}

impl BoundedBuffer {
    /// Empty raw writer; construction allocates no output storage.
    pub fn new(limit: usize) -> Self {
        Self { bytes: Vec::new(), limit, prefix_len: 0, poisoned: false }
    }

    /// Reject a too-small complete-wire limit before allocating the prefix.
    /// The caller supplies existing magic/schema/format bytes unchanged.
    pub fn with_prefix(prefix: [u8; PREFIX_LEN], limit: usize) -> io::Result<Self> {
        checked_end(0, PREFIX_LEN, limit)?;
        let mut out = Self::new(limit);
        out.write_all(&prefix)?;
        out.prefix_len = PREFIX_LEN;
        Ok(out)
    }

    fn live(&self) -> io::Result<()> {
        if self.poisoned {
            Err(io::Error::new(io::ErrorKind::Other, "bounded writer poisoned"))
        } else { Ok(()) }
    }

    fn reserve_for(&mut self, incoming: usize) -> io::Result<()> {
        self.live()?;
        let end = match checked_end(self.bytes.len(), incoming, self.limit) {
            Ok(end) => end,
            Err(error) => { self.poisoned = true; return Err(error); }
        };
        if end > self.bytes.capacity() {
            let requested = growth_target(end, self.bytes.capacity(), self.limit);
            if let Err(error) = self.bytes.try_reserve_exact(requested - self.bytes.len()) {
                self.poisoned = true;
                return Err(io::Error::new(io::ErrorKind::OutOfMemory, error));
            }
        }
        Ok(())
    }

    /// Return the original output allocation only after successful raw writing.
    pub fn finish_raw(self) -> io::Result<Vec<u8>> {
        self.live()?;
        if self.prefix_len != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "framed writer requires finish_header"));
        }
        Ok(self.bytes)
    }

    /// Patch only bytes16..24 after success. No second payload Vec or copy.
    pub fn finish_header(mut self) -> io::Result<Vec<u8>> {
        self.live()?;
        if self.prefix_len != PREFIX_LEN {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "raw writer has no header"));
        }
        let size = self.bytes.len().checked_sub(PREFIX_LEN)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing initialized prefix"))?;
        let size = u64::try_from(size)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "payload length exceeds u64"))?;
        self.bytes[16..24].copy_from_slice(&size.to_le_bytes());
        Ok(self.bytes)
    }
}

impl Write for BoundedBuffer {
    fn write(&mut self, incoming: &[u8]) -> io::Result<usize> {
        self.reserve_for(incoming.len())?;
        self.bytes.extend_from_slice(incoming);
        Ok(incoming.len())
    }
    fn write_all(&mut self, incoming: &[u8]) -> io::Result<()> {
        // The default implementation skips write() for an empty slice.
        // Preserve the poison refusal even for that explicit call.
        self.write(incoming).map(|_| ())
    }
    fn flush(&mut self) -> io::Result<()> { self.live() }
}

fn serialize_into<T: Serialize + ?Sized>(value: &T, out: &mut BoundedBuffer) -> io::Result<()> {
    // Exactly one invocation: no preliminary sizing serialization/context.
    let result = ciborium::into_writer(value, &mut *out);
    if result.is_err() { out.poisoned = true; }
    result.map_err(|error| io::Error::new(io::ErrorKind::InvalidData, format!("CBOR serialization failed: {error}")))
}

pub fn encode_raw<T: Serialize + ?Sized>(value: &T, limit: usize) -> io::Result<Vec<u8>> {
    let mut out = BoundedBuffer::new(limit);
    serialize_into(value, &mut out)?;
    out.finish_raw()
}

pub fn encode_framed<T: Serialize + ?Sized>(value: &T, prefix: [u8; PREFIX_LEN], limit: usize) -> io::Result<Vec<u8>> {
    let mut out = BoundedBuffer::with_prefix(prefix, limit)?;
    serialize_into(value, &mut out)?;
    out.finish_header()
}

#[cfg(test)]
mod tests;
