//! Source-only C1 value image for AttractorMemory. This is one checkpoint
//! section, not authority to restore or run an organism.

use super::{Attractor, AttractorMemory, PqIndex};

const MAGIC: &[u8; 8] = b"C1ATM001";
const MAX_IMAGE_BYTES: usize = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1AttractorCheckpointError {
    Budget,
    Overflow,
    Allocation,
    LengthMismatch,
    ForeignSection,
    Wire,
    Truncated,
    Utf8,
    Nonfinite,
    Unsupported,
    Shape,
    CapacityMismatch,
    CanonicalMismatch,
    BaselineMismatch,
}

/// Owned canonical bytes only; neither Clone nor Deserialize is implemented.
pub(crate) struct C1AttractorImage {
    bytes: Vec<u8>,
}

trait Sink {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1AttractorCheckpointError>;
}

struct Count {
    len: usize,
    limit: usize,
}

impl Sink for Count {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1AttractorCheckpointError> {
        let next = self.len.checked_add(bytes.len()).ok_or(C1AttractorCheckpointError::Overflow)?;
        if next > self.limit {
            return Err(C1AttractorCheckpointError::Budget);
        }
        self.len = next;
        Ok(())
    }
}

struct Buffer {
    bytes: Vec<u8>,
    expected: usize,
}

impl Sink for Buffer {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1AttractorCheckpointError> {
        let next = self.bytes.len().checked_add(bytes.len())
            .ok_or(C1AttractorCheckpointError::Overflow)?;
        if next > self.expected || next > self.bytes.capacity() {
            return Err(C1AttractorCheckpointError::LengthMismatch);
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
}

struct BaselineCompare<'a> {
    expected: &'a [u8],
    cursor: usize,
}

impl Sink for BaselineCompare<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1AttractorCheckpointError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1AttractorCheckpointError::Overflow)?;
        if self.expected.get(self.cursor..end) != Some(bytes) {
            return Err(C1AttractorCheckpointError::BaselineMismatch);
        }
        self.cursor = end;
        Ok(())
    }
}

struct Slice<'out> { target: &'out mut [u8], cursor: usize }
impl Sink for Slice<'_> {
    fn append(&mut self, bytes: &[u8]) -> std::result::Result<(), C1AttractorCheckpointError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1AttractorCheckpointError::Overflow)?;
        self.target.get_mut(self.cursor..end).ok_or(C1AttractorCheckpointError::LengthMismatch)?.copy_from_slice(bytes);
        self.cursor = end;
        Ok(())
    }
}

impl C1AttractorImage {
    /// Raw saved Vec controls only; not image validity or owner authority.
    pub(crate) fn saved_control_parts(&self) -> (&[u8], usize, usize) {
        let Self { bytes } = self;
        (bytes.as_slice(), bytes.capacity(), bytes.as_ptr() as usize)
    }

    /// Current declared bytes only; no capture, allocation or owner authority.
    pub(crate) fn current_image_bytes(value: &AttractorMemory) -> std::result::Result<usize, C1AttractorCheckpointError> {
        let mut count = Count { len: 0, limit: MAX_IMAGE_BYTES };
        emit_image(&mut count, value)?;
        Ok(count.len)
    }

    pub(crate) fn current_image_into(value: &AttractorMemory, output: &mut [u8])
        -> std::result::Result<(), C1AttractorCheckpointError>
    {
        let bytes = Self::current_image_bytes(value)?;
        if output.len() != bytes { return Err(C1AttractorCheckpointError::LengthMismatch); }
        let mut sink = Slice { target: output, cursor: 0 };
        emit_image(&mut sink, value)?;
        if sink.cursor != sink.target.len() { return Err(C1AttractorCheckpointError::LengthMismatch); }
        Ok(())
    }


    /// The grant comes from the remaining shared checkpoint/RSS allowance.
    pub(crate) fn capture(
        memory: &AttractorMemory,
        limit: usize,
    ) -> Result<Self, C1AttractorCheckpointError> {
        if limit > MAX_IMAGE_BYTES {
            return Err(C1AttractorCheckpointError::Budget);
        }
        let mut count = Count { len: 0, limit };
        emit_image(&mut count, memory)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count.len).map_err(|_| C1AttractorCheckpointError::Allocation)?;
        if bytes.capacity() > limit {
            return Err(C1AttractorCheckpointError::Budget);
        }
        let mut buffer = Buffer { bytes, expected: count.len };
        emit_image(&mut buffer, memory)?;
        if buffer.bytes.len() != count.len {
            return Err(C1AttractorCheckpointError::LengthMismatch);
        }
        Ok(Self { bytes: buffer.bytes })
    }

    /// Compare current declared values with this retained image without copying.
    /// This is not an owner, restore-occurrence, or whole-state verdict.
    pub(crate) fn matches_declared_values(&self, memory: &AttractorMemory) -> Result<(), C1AttractorCheckpointError> {
        let mut compare = BaselineCompare { expected: &self.bytes, cursor: 0 };
        emit_image(&mut compare, memory)?;
        if compare.cursor != self.bytes.len() {
            return Err(C1AttractorCheckpointError::BaselineMismatch);
        }
        Ok(())
    }

    pub(crate) fn canonical_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Actual image Vec capacity, excluding allocator metadata.
    pub(crate) fn allocated_heap_bytes(&self) -> usize {
        self.bytes.capacity()
    }
}

fn label<S: Sink>(out: &mut S, tag: u8, name: &str) -> Result<(), C1AttractorCheckpointError> {
    let len = u16::try_from(name.len()).map_err(|_| C1AttractorCheckpointError::Overflow)?;
    out.append(&[tag])?;
    out.append(&len.to_le_bytes())?;
    out.append(name.as_bytes())
}

fn raw_len<S: Sink>(out: &mut S, len: usize) -> Result<(), C1AttractorCheckpointError> {
    let value = u64::try_from(len).map_err(|_| C1AttractorCheckpointError::Overflow)?;
    out.append(&value.to_le_bytes())
}

fn vec_header<S: Sink>(
    out: &mut S,
    tag: u8,
    len: usize,
    capacity: usize,
) -> Result<(), C1AttractorCheckpointError> {
    out.append(&[tag])?;
    raw_len(out, len)?;
    raw_len(out, capacity)
}

fn emit_usize<S: Sink>(out: &mut S, value: usize) -> Result<(), C1AttractorCheckpointError> {
    out.append(&[2])?;
    raw_len(out, value)
}

fn emit_u64<S: Sink>(out: &mut S, value: u64) -> Result<(), C1AttractorCheckpointError> {
    out.append(&[3])?;
    out.append(&value.to_le_bytes())
}

fn emit_f32<S: Sink>(out: &mut S, value: f32) -> Result<(), C1AttractorCheckpointError> {
    out.append(&[4])?;
    out.append(&value.to_bits().to_le_bytes())
}

fn emit_f32_vec<S: Sink>(out: &mut S, value: &Vec<f32>) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 6, value.len(), value.capacity())?;
    for number in value {
        out.append(&number.to_bits().to_le_bytes())?;
    }
    Ok(())
}

fn emit_string<S: Sink>(out: &mut S, value: &String) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 11, value.len(), value.capacity())?;
    out.append(value.as_bytes())
}

fn emit_string_vec<S: Sink>(
    out: &mut S,
    value: &Vec<String>,
) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 13, value.len(), value.capacity())?;
    for string in value {
        emit_string(out, string)?;
    }
    Ok(())
}

fn emit_u8_vec<S: Sink>(out: &mut S, value: &Vec<u8>) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 17, value.len(), value.capacity())?;
    out.append(value)
}

fn emit_f32_vec_vec<S: Sink>(
    out: &mut S,
    value: &Vec<Vec<f32>>,
) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 15, value.len(), value.capacity())?;
    for row in value {
        emit_f32_vec(out, row)?;
    }
    Ok(())
}

fn emit_u8_vec_vec<S: Sink>(
    out: &mut S,
    value: &Vec<Vec<u8>>,
) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 16, value.len(), value.capacity())?;
    for row in value {
        emit_u8_vec(out, row)?;
    }
    Ok(())
}

fn emit_attractor<S: Sink>(out: &mut S, value: &Attractor) -> Result<(), C1AttractorCheckpointError> {
    let Attractor {
        id, name, embedding, strength, formed_cycle, last_activated_cycle,
        activation_count, distortion_count, source_concepts, emotional_charge,
        identity_anchor,
    } = value;
    label(out, 112, "Attractor")?;
    label(out, 113, "id")?;
    emit_u64(out, *id)?;
    label(out, 113, "name")?;
    emit_string(out, name)?;
    label(out, 113, "embedding")?;
    emit_f32_vec(out, embedding)?;
    label(out, 113, "strength")?;
    emit_f32(out, *strength)?;
    label(out, 113, "formed_cycle")?;
    emit_usize(out, *formed_cycle)?;
    label(out, 113, "last_activated_cycle")?;
    emit_usize(out, *last_activated_cycle)?;
    label(out, 113, "activation_count")?;
    emit_u64(out, *activation_count)?;
    label(out, 113, "distortion_count")?;
    emit_u64(out, *distortion_count)?;
    label(out, 113, "source_concepts")?;
    emit_string_vec(out, source_concepts)?;
    label(out, 113, "emotional_charge")?;
    emit_f32(out, *emotional_charge)?;
    label(out, 113, "identity_anchor")?;
    emit_f32_vec(out, identity_anchor)?;
    out.append(&[114])
}

fn emit_attractor_vec<S: Sink>(
    out: &mut S,
    value: &Vec<Attractor>,
) -> Result<(), C1AttractorCheckpointError> {
    vec_header(out, 12, value.len(), value.capacity())?;
    for attractor in value {
        emit_attractor(out, attractor)?;
    }
    Ok(())
}

fn emit_pq<S: Sink>(out: &mut S, value: &PqIndex) -> Result<(), C1AttractorCheckpointError> {
    let PqIndex { d_model, m, k, d_sub, codebook, codes, trained_iterations } = value;
    label(out, 112, "PqIndex")?;
    label(out, 113, "d_model")?;
    emit_usize(out, *d_model)?;
    label(out, 113, "m")?;
    emit_usize(out, *m)?;
    label(out, 113, "k")?;
    emit_usize(out, *k)?;
    label(out, 113, "d_sub")?;
    emit_usize(out, *d_sub)?;
    label(out, 113, "codebook")?;
    emit_f32_vec_vec(out, codebook)?;
    label(out, 113, "codes")?;
    emit_u8_vec_vec(out, codes)?;
    label(out, 113, "trained_iterations")?;
    emit_usize(out, *trained_iterations)?;
    out.append(&[114])
}

fn emit_option_pq<S: Sink>(
    out: &mut S,
    value: &Option<PqIndex>,
) -> Result<(), C1AttractorCheckpointError> {
    out.append(&[14])?;
    match value {
        None => out.append(&[0]),
        Some(pq) => {
            out.append(&[1])?;
            emit_pq(out, pq)
        }
    }
}

fn emit_image<S: Sink>(out: &mut S, value: &AttractorMemory) -> Result<(), C1AttractorCheckpointError> {
    let AttractorMemory {
        attractors, max_attractors, similarity_threshold, distortion_rate,
        strength_growth, strength_decay, next_id, total_distortions,
        total_new_attractors, total_evictions, total_identity_protections,
        safe_distortion_max, identity_drift_max, noise_floor, pq_index,
    } = value;
    out.append(MAGIC)?;
    label(out, 112, "AttractorMemory")?;
    label(out, 113, "attractors")?;
    emit_attractor_vec(out, attractors)?;
    label(out, 113, "max_attractors")?;
    emit_usize(out, *max_attractors)?;
    label(out, 113, "similarity_threshold")?;
    emit_f32(out, *similarity_threshold)?;
    label(out, 113, "distortion_rate")?;
    emit_f32(out, *distortion_rate)?;
    label(out, 113, "strength_growth")?;
    emit_f32(out, *strength_growth)?;
    label(out, 113, "strength_decay")?;
    emit_f32(out, *strength_decay)?;
    label(out, 113, "next_id")?;
    emit_u64(out, *next_id)?;
    label(out, 113, "total_distortions")?;
    emit_u64(out, *total_distortions)?;
    label(out, 113, "total_new_attractors")?;
    emit_u64(out, *total_new_attractors)?;
    label(out, 113, "total_evictions")?;
    emit_u64(out, *total_evictions)?;
    label(out, 113, "total_identity_protections")?;
    emit_u64(out, *total_identity_protections)?;
    label(out, 113, "safe_distortion_max")?;
    emit_f32(out, *safe_distortion_max)?;
    label(out, 113, "identity_drift_max")?;
    emit_f32(out, *identity_drift_max)?;
    label(out, 113, "noise_floor")?;
    emit_f32(out, *noise_floor)?;
    label(out, 113, "pq_index")?;
    emit_option_pq(out, pq_index)?;
    out.append(&[114])
}

#[cfg(test)]
mod tests;

pub(crate) mod restore;
