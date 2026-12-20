//! Caller-owned saved/live declared provenance readback with separate identities.
//! This is an observation, not a checkpoint, owner export, or branch permit.
use super::*;

const HEADER_BYTES: usize = 80;
const IDENTITY_WORDS: usize = 4;
const LIMIT: usize = 200_000_000;
type Result<T> = std::result::Result<T, C1ProvenanceControlError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ProvenanceControlError {
    Replay(C1ReplayError),
    Cycle,
    Budget,
    Overflow,
    LengthMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1ProvenanceControlSizes {
    pub(crate) bytes: usize,
    pub(crate) identity_words: usize,
    pub(crate) saved_image_bytes: usize,
    pub(crate) live_image_bytes: usize,
}

pub(crate) struct C1ProvenanceControlFrame<'out> {
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
    pub(crate) saved_image: &'out [u8],
    pub(crate) live_image: &'out [u8],
}

struct Plan {
    sizes: C1ProvenanceControlSizes,
    header: [u8; HEADER_BYTES],
    saved: Image,
    live: Image,
    identities: [usize; IDENTITY_WORDS],
}

fn reason(status: Option<FieldProvenanceStatus>) -> Option<&'static str> {
    match status {
        Some(FieldProvenanceStatus::Unsupported(text))
        | Some(FieldProvenanceStatus::Invalid(text))
        | Some(FieldProvenanceStatus::UntrackedChange(text)) => Some(text),
        None | Some(FieldProvenanceStatus::Missing)
        | Some(FieldProvenanceStatus::Unbound)
        | Some(FieldProvenanceStatus::Current) => None,
    }
}

fn layout(saved_len: usize, live_len: usize) -> Result<C1ProvenanceControlSizes> {
    let bytes = HEADER_BYTES.checked_add(saved_len)
        .and_then(|n| n.checked_add(live_len))
        .ok_or(C1ProvenanceControlError::Overflow)?;
    let total = IDENTITY_WORDS.checked_mul(std::mem::size_of::<usize>())
        .and_then(|n| n.checked_add(bytes))
        .ok_or(C1ProvenanceControlError::Overflow)?;
    if total > LIMIT { return Err(C1ProvenanceControlError::Budget); }
    Ok(C1ProvenanceControlSizes {
        bytes, identity_words: IDENTITY_WORDS,
        saved_image_bytes: saved_len, live_image_bytes: live_len,
    })
}

fn plan(anchor: &C1ReplayAnchor, target: &LiveFieldProvenance, cycle: usize) -> Result<Plan> {
    if !(93..=95).contains(&cycle) { return Err(C1ProvenanceControlError::Cycle); }
    let live = anchor.inspect_current(target).map_err(C1ProvenanceControlError::Replay)?;
    // Explicit bindings cover all three anchor and eight native fields. The
    // phantom is a type marker, not a serializable runtime byte.
    let C1ReplayAnchor { marker, image: saved, _single_thread } = anchor;
    let Image { pending_first_birth: saved_pending, owner_present: saved_owner,
        origin: saved_origin, expected: saved_expected, latest: saved_latest,
        fault: saved_fault, sequence: saved_sequence, in_flight: saved_in_flight } = *saved;
    let LiveFieldProvenance { pending_first_birth: live_pending, owner: live_owner,
        origin: live_origin, expected: live_expected, latest: live_latest,
        fault: live_fault, sequence: live_sequence, in_flight: live_in_flight } = target;
    let _ = (_single_thread, saved_origin, saved_expected, saved_latest, saved_sequence,
        live_pending, live_origin, live_expected, live_latest, live_fault,
        live_sequence, live_in_flight);
    if saved_pending { return Err(C1ProvenanceControlError::Replay(C1ReplayError::PendingBirth)); }
    if saved_in_flight.is_some() { return Err(C1ProvenanceControlError::Replay(C1ReplayError::InFlight)); }
    if saved_owner != marker.is_some() {
        return Err(C1ProvenanceControlError::Replay(C1ReplayError::BaselineMismatch));
    }
    if cycle == 93 && *saved != live {
        return Err(C1ProvenanceControlError::Replay(C1ReplayError::BaselineMismatch));
    }
    let mut saved_count = CurrentCount { bytes: 0 };
    emit_current_image(*saved, &mut saved_count).map_err(C1ProvenanceControlError::Replay)?;
    let mut live_count = CurrentCount { bytes: 0 };
    emit_current_image(live, &mut live_count).map_err(C1ProvenanceControlError::Replay)?;
    let sizes = layout(saved_count.bytes, live_count.bytes)?;
    let saved_reason = reason(saved_fault);
    let live_reason = reason(*live_fault);
    let mut flags = 0u64;
    if marker.is_some() { flags |= 1; }
    if live_owner.is_some() { flags |= 2; }
    if saved_reason.is_some() { flags |= 4; }
    if live_reason.is_some() { flags |= 8; }
    let identities = [
        marker.as_ref().map_or(0, |arc| Arc::as_ptr(arc) as usize),
        live_owner.as_ref().map_or(0, |arc| Arc::as_ptr(arc) as usize),
        saved_reason.map_or(0, |text| text.as_ptr() as usize),
        live_reason.map_or(0, |text| text.as_ptr() as usize),
    ];
    let counts = [
        marker.as_ref().map_or(0, Arc::strong_count),
        marker.as_ref().map_or(0, Arc::weak_count),
        live_owner.as_ref().map_or(0, Arc::strong_count),
        live_owner.as_ref().map_or(0, Arc::weak_count),
    ];
    let values = [
        3u64,
        u64::try_from(cycle).map_err(|_| C1ProvenanceControlError::Overflow)?,
        u64::try_from(sizes.saved_image_bytes).map_err(|_| C1ProvenanceControlError::Overflow)?,
        u64::try_from(sizes.live_image_bytes).map_err(|_| C1ProvenanceControlError::Overflow)?,
        flags,
        u64::try_from(counts[0]).map_err(|_| C1ProvenanceControlError::Overflow)?,
        u64::try_from(counts[1]).map_err(|_| C1ProvenanceControlError::Overflow)?,
        u64::try_from(counts[2]).map_err(|_| C1ProvenanceControlError::Overflow)?,
        u64::try_from(counts[3]).map_err(|_| C1ProvenanceControlError::Overflow)?,
    ];
    let mut header = [0u8; HEADER_BYTES];
    header[..8].copy_from_slice(b"C1PVC001");
    for (index, value) in values.into_iter().enumerate() {
        let start = 8 + index * 8;
        header[start..start + 8].copy_from_slice(&value.to_le_bytes());
    }
    Ok(Plan { sizes, header, saved: *saved, live, identities })
}

impl C1ReplayAnchor {
    pub(crate) fn current_control_sizes(&self, target: &LiveFieldProvenance,
        cycle: usize) -> Result<C1ProvenanceControlSizes>
    {
        Ok(plan(self, target, cycle)?.sizes)
    }

    pub(crate) fn current_control_frame<'out>(&self, target: &LiveFieldProvenance,
        cycle: usize, output: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1ProvenanceControlFrame<'out>>
    {
        let plan = plan(self, target, cycle)?;
        if output.len() != plan.sizes.bytes || identities.len() != plan.sizes.identity_words {
            return Err(C1ProvenanceControlError::LengthMismatch);
        }
        let saved_end = HEADER_BYTES + plan.sizes.saved_image_bytes;
        let mut saved_sink = CurrentSlice { target: &mut output[HEADER_BYTES..saved_end], cursor: 0 };
        emit_current_image(plan.saved, &mut saved_sink).map_err(C1ProvenanceControlError::Replay)?;
        if saved_sink.cursor != saved_sink.target.len() { return Err(C1ProvenanceControlError::LengthMismatch); }
        let mut live_sink = CurrentSlice { target: &mut output[saved_end..], cursor: 0 };
        emit_current_image(plan.live, &mut live_sink).map_err(C1ProvenanceControlError::Replay)?;
        if live_sink.cursor != live_sink.target.len() { return Err(C1ProvenanceControlError::LengthMismatch); }
        identities.copy_from_slice(&plan.identities);
        output[..HEADER_BYTES].copy_from_slice(&plan.header);
        let bytes: &'out [u8] = output;
        Ok(C1ProvenanceControlFrame {
            bytes, identities,
            saved_image: &bytes[HEADER_BYTES..saved_end],
            live_image: &bytes[saved_end..],
        })
    }
}

#[cfg(test)]
mod tests;
