//! Borrowed readback of the saved Sleep values and original storage controls.
//! This frame is an observation, not restore authority or a branch permit.
use super::*;

const HEADER_BYTES: usize = 176;
const FIXED_IDENTITIES: usize = 14;
const IDENTITIES_PER_WITNESS: usize = 4;
const PRESENCE_PER_WITNESS: usize = 2;
const OUTPUT_LIMIT: usize = 200_000_000;
const MAX_IDENTITIES: usize = FIXED_IDENTITIES + IDENTITIES_PER_WITNESS * MAX_PREFIX;
type Result<T> = std::result::Result<T, C1SleepControlError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SleepControlError {
    Sleep(C1SleepFault),
    Overflow,
    Budget,
    LengthMismatch,
    SavedMismatch,
    MetadataMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1SleepControlSizes {
    pub(crate) bytes: usize,
    pub(crate) identity_words: usize,
    pub(crate) saved_wire_bytes: usize,
    pub(crate) witness_count: usize,
}

pub(crate) struct C1SleepControlFrame<'out> {
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
    pub(crate) typed_prefix: &'out [u8],
    pub(crate) saved_wire: &'out [u8],
    pub(crate) witness_presence: &'out [u8],
}

struct Plan<'saved> {
    sizes: C1SleepControlSizes,
    header: [u8; HEADER_BYTES],
    prefix: [u8; EPISODES_OFFSET],
    wire: &'saved [u8],
    presence: [u8; PRESENCE_PER_WITNESS * MAX_PREFIX],
    identities: [usize; MAX_IDENTITIES],
}

fn layout(wire_len: usize, witness_count: usize) -> Result<C1SleepControlSizes> {
    let presence = witness_count.checked_mul(PRESENCE_PER_WITNESS)
        .ok_or(C1SleepControlError::Overflow)?;
    let identity_words = witness_count.checked_mul(IDENTITIES_PER_WITNESS)
        .and_then(|n| n.checked_add(FIXED_IDENTITIES))
        .ok_or(C1SleepControlError::Overflow)?;
    let bytes = HEADER_BYTES.checked_add(EPISODES_OFFSET)
        .and_then(|n| n.checked_add(wire_len))
        .and_then(|n| n.checked_add(presence))
        .ok_or(C1SleepControlError::Overflow)?;
    let total = identity_words.checked_mul(std::mem::size_of::<usize>())
        .and_then(|n| n.checked_add(bytes))
        .ok_or(C1SleepControlError::Overflow)?;
    if total > OUTPUT_LIMIT { return Err(C1SleepControlError::Budget); }
    Ok(C1SleepControlSizes { bytes, identity_words,
        saved_wire_bytes: wire_len, witness_count })
}

fn state_tag(value: StateValue) -> u8 {
    match value {
        StateValue::Absent => 0,
        StateValue::Awake => 1,
        StateValue::Dreaming => 2,
        StateValue::DeepSleep => 3,
    }
}

fn checked_word(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| C1SleepControlError::Overflow)
}

fn plan<'saved>(saved: &'saved C1SleepCheckpoint, live: &SleepCycle,
    last_slot: &Option<LifecycleState>, cycle: usize) -> Result<Plan<'saved>>
{
    saved.inspect_current(live, last_slot, cycle).map_err(C1SleepControlError::Sleep)?;
    if cycle == 93 {
        saved.verify_declared_c93(live, last_slot, cycle)
            .map_err(C1SleepControlError::Sleep)?;
    }
    let C1SleepCheckpoint { anchor, owner, last_slot: saved_last_slot,
        queue_slot, allocation: saved_allocation, first: saved_first,
        capacity, initial_len, log, last, wire, prefix_owners, heap_bytes } = saved;
    let SleepCycle { log: native_log, awake_episodes: queue, c1_owner } = live;
    let _ = native_log;
    let LogValues { counts, downscale } = *log;
    let [synapses, eligibility, sigma, ripples, start, end] = counts;
    let last_tag = state_tag(*last);
    let _ = (owner, saved_last_slot, queue_slot, saved_allocation, saved_first);
    if wire.len() > wire.capacity() || prefix_owners.len() > prefix_owners.capacity()
        || wire.len() < EPISODES_OFFSET || prefix_owners.len() > MAX_PREFIX
    { return Err(C1SleepControlError::MetadataMismatch); }
    let computed_heap = heap_total(wire.capacity(), prefix_owners.capacity())
        .map_err(C1SleepControlError::Sleep)?;
    if computed_heap != *heap_bytes { return Err(C1SleepControlError::MetadataMismatch); }
    if computed_heap > MAX_HEAP { return Err(C1SleepControlError::Budget); }

    let mut prefix = [0u8; EPISODES_OFFSET];
    let mut sink = Slice { target: &mut prefix, cursor: 0 };
    sink.put(MAGIC).map_err(C1SleepControlError::Sleep)?;
    for value in [64, 3, 7, 5, *initial_len, *capacity] {
        word(&mut sink, value).map_err(C1SleepControlError::Sleep)?;
    }
    sink.put(&[last_tag, 1]).map_err(C1SleepControlError::Sleep)?;
    for value in [synapses, eligibility, sigma, ripples] {
        word(&mut sink, value).map_err(C1SleepControlError::Sleep)?;
    }
    sink.put(&downscale.to_le_bytes()).map_err(C1SleepControlError::Sleep)?;
    word(&mut sink, start).map_err(C1SleepControlError::Sleep)?;
    word(&mut sink, end).map_err(C1SleepControlError::Sleep)?;
    if sink.cursor != EPISODES_OFFSET { return Err(C1SleepControlError::MetadataMismatch); }
    if prefix.as_slice() != &wire[..EPISODES_OFFSET] {
        return Err(C1SleepControlError::SavedMismatch);
    }

    let sizes = layout(wire.len(), prefix_owners.len())?;
    let mut presence = [0u8; PRESENCE_PER_WITNESS * MAX_PREFIX];
    let mut identities = [0usize; MAX_IDENTITIES];
    let live_first = queue.front().map(|ep| ep as *const ReplayEpisode);
    identities[..FIXED_IDENTITIES].copy_from_slice(&[
        Arc::as_ptr(anchor) as usize,
        Arc::as_ptr(&c1_owner.0) as usize,
        *owner as usize,
        live as *const SleepCycle as usize,
        *saved_last_slot as usize,
        last_slot as *const Option<LifecycleState> as usize,
        *queue_slot as usize,
        queue as *const VecDeque<ReplayEpisode> as usize,
        *saved_allocation as usize,
        allocation(queue) as usize,
        saved_first.map_or(0, |ptr| ptr as usize),
        live_first.map_or(0, |ptr| ptr as usize),
        wire.as_ptr() as usize,
        prefix_owners.as_ptr() as usize,
    ]);
    for (index, (saved_owner, ep)) in prefix_owners.iter()
        .zip(queue.iter().take(*initial_len)).enumerate()
    {
        let PrefixOwner { event, input } = *saved_owner;
        let live_input = ep.input_snapshot.as_ref().map(|values| values.as_ptr());
        presence[2 * index] = u8::from(input.is_some());
        presence[2 * index + 1] = u8::from(live_input.is_some());
        let offset = FIXED_IDENTITIES + IDENTITIES_PER_WITNESS * index;
        identities[offset..offset + IDENTITIES_PER_WITNESS].copy_from_slice(&[
            event as usize,
            input.map_or(0, |ptr| ptr as usize),
            ep.event_type.as_ptr() as usize,
            live_input.map_or(0, |ptr| ptr as usize),
        ]);
    }
    let mut header = [0u8; HEADER_BYTES];
    let words: [u64; 21] = [
        7u64, checked_word(cycle)?, checked_word(wire.len())?,
        checked_word(wire.capacity())?, checked_word(prefix_owners.len())?,
        checked_word(prefix_owners.capacity())?, checked_word(*heap_bytes)?,
        checked_word(computed_heap)?, checked_word(*capacity)?,
        checked_word(*initial_len)?, u64::from(saved_first.is_some()),
        checked_word(Arc::strong_count(anchor))?, checked_word(Arc::weak_count(anchor))?,
        checked_word(Arc::strong_count(&c1_owner.0))?,
        checked_word(Arc::weak_count(&c1_owner.0))?,
        checked_word(queue.len())?, checked_word(queue.capacity())?,
        u64::from(live_first.is_some()), checked_word(EPISODES_OFFSET)?,
        checked_word(sizes.witness_count * 2)?, checked_word(sizes.identity_words)?,
    ];
    header[..8].copy_from_slice(b"C1SLC001");
    for (index, value) in words.iter().enumerate() {
        let start = 8 + 8 * index;
        header[start..start + 8].copy_from_slice(&value.to_le_bytes());
    }
    Ok(Plan { sizes, header, prefix, wire, presence, identities })
}

impl C1SleepCheckpoint {
    pub(crate) fn current_control_sizes(&self, live: &SleepCycle,
        last_slot: &Option<LifecycleState>, cycle: usize) -> Result<C1SleepControlSizes>
    {
        Ok(plan(self, live, last_slot, cycle)?.sizes)
    }

    pub(crate) fn current_control_frame<'out>(&self, live: &SleepCycle,
        last_slot: &Option<LifecycleState>, cycle: usize, output: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<C1SleepControlFrame<'out>>
    {
        let plan = plan(self, live, last_slot, cycle)?;
        if output.len() != plan.sizes.bytes || identities.len() != plan.sizes.identity_words {
            return Err(C1SleepControlError::LengthMismatch);
        }
        let prefix_end = HEADER_BYTES + EPISODES_OFFSET;
        let wire_end = prefix_end + plan.sizes.saved_wire_bytes;
        output[HEADER_BYTES..prefix_end].copy_from_slice(&plan.prefix);
        output[prefix_end..wire_end].copy_from_slice(plan.wire);
        output[wire_end..].copy_from_slice(&plan.presence[..2 * plan.sizes.witness_count]);
        identities.copy_from_slice(&plan.identities[..plan.sizes.identity_words]);
        output[..HEADER_BYTES].copy_from_slice(&plan.header);
        let bytes: &'out [u8] = output;
        Ok(C1SleepControlFrame { bytes, identities,
            typed_prefix: &bytes[HEADER_BYTES..prefix_end],
            saved_wire: &bytes[prefix_end..wire_end],
            witness_presence: &bytes[wire_end..] })
    }
}

#[cfg(test)]
mod tests;
