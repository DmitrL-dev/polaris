//! C93 sleep values and original-prefix preservation for the two C1 suffix cycles.
//! No native replay, RNG, restart, Organism constructor or branch permission.
//! Ring-head preservation requires the pinned std and exclusive append-only path;
//! an empty deque's hidden head cannot be attested through public slice methods.
use crate::metabolism::LifecycleState;
use crate::sleep_glymphatic::{ReplayEpisode, SleepCycle, SleepWorkLog};
use std::collections::VecDeque;

const MAGIC: &[u8; 8] = b"C1SLP001";
const MAX_PREFIX: usize = 93;
const MAX_SUFFIX: usize = 2;
const NATIVE_LIMIT: usize = 1000;
const MAX_HEAP: usize = 200_000_000;
const EPISODES_OFFSET: usize = 56 + 1 + 52;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SleepFault {
    Platform, CaptureCycle, RestoreCycle, Owner, Capacity, Allocation,
    PrefixLength, PrefixValues, PrefixOwner, Suffix, Image, Budget,
}

#[derive(Clone, Copy)]
enum StateValue { Absent, Awake, Dreaming, DeepSleep }
impl StateValue {
    fn capture(value: &Option<LifecycleState>) -> Self {
        match value {
            None => Self::Absent,
            Some(LifecycleState::Awake) => Self::Awake,
            Some(LifecycleState::Dreaming) => Self::Dreaming,
            Some(LifecycleState::DeepSleep) => Self::DeepSleep,
        }
    }
    fn tag(self) -> u8 {
        match self { Self::Absent => 0, Self::Awake => 1, Self::Dreaming => 2, Self::DeepSleep => 3 }
    }
    fn native(self) -> Option<LifecycleState> {
        match self { Self::Absent => None, Self::Awake => Some(LifecycleState::Awake),
            Self::Dreaming => Some(LifecycleState::Dreaming), Self::DeepSleep => Some(LifecycleState::DeepSleep) }
    }
}

#[derive(Clone, Copy)]
struct LogValues { counts: [usize; 6], downscale: u32 }
impl LogValues {
    fn capture(log: &SleepWorkLog) -> Self {
        let SleepWorkLog { synapses_pruned, eligibility_resets, sigma_clears,
            ripples_replayed, downscale_total, sleep_start_cycle, sleep_end_cycle } = log;
        Self { counts: [*synapses_pruned, *eligibility_resets, *sigma_clears,
            *ripples_replayed, *sleep_start_cycle, *sleep_end_cycle], downscale: downscale_total.to_bits() }
    }
    fn emit(self, sink: &mut impl Sink) -> Result<(), C1SleepFault> {
        for count in &self.counts[..4] { word(sink, *count)?; }
        sink.put(&self.downscale.to_le_bytes())?;
        word(sink, self.counts[4])?;
        word(sink, self.counts[5])
    }
    fn write(self, log: &mut SleepWorkLog) {
        let SleepWorkLog { synapses_pruned, eligibility_resets, sigma_clears,
            ripples_replayed, downscale_total, sleep_start_cycle, sleep_end_cycle } = log;
        *synapses_pruned = self.counts[0]; *eligibility_resets = self.counts[1];
        *sigma_clears = self.counts[2]; *ripples_replayed = self.counts[3];
        *downscale_total = f32::from_bits(self.downscale);
        *sleep_start_cycle = self.counts[4]; *sleep_end_cycle = self.counts[5];
    }
}

trait Sink { fn put(&mut self, bytes: &[u8]) -> Result<(), C1SleepFault>; }
struct Count { total: usize, limit: usize }
impl Sink for Count {
    fn put(&mut self, bytes: &[u8]) -> Result<(), C1SleepFault> {
        self.total = self.total.checked_add(bytes.len()).ok_or(C1SleepFault::Budget)?;
        if self.total > self.limit { return Err(C1SleepFault::Budget); }
        Ok(())
    }
}
struct Fill<'a> { target: &'a mut Vec<u8>, limit: usize }
impl Sink for Fill<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<(), C1SleepFault> {
        let end = self.target.len().checked_add(bytes.len()).ok_or(C1SleepFault::Budget)?;
        if end > self.limit || end > self.target.capacity() { return Err(C1SleepFault::Budget); }
        self.target.extend_from_slice(bytes);
        Ok(())
    }
}
struct Compare<'a> { expected: &'a [u8], cursor: usize }
impl Sink for Compare<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<(), C1SleepFault> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1SleepFault::PrefixValues)?;
        if self.expected.get(self.cursor..end) != Some(bytes) { return Err(C1SleepFault::PrefixValues); }
        self.cursor = end;
        Ok(())
    }
}
fn word(sink: &mut impl Sink, value: usize) -> Result<(), C1SleepFault> {
    sink.put(&u64::try_from(value).map_err(|_| C1SleepFault::Platform)?.to_le_bytes())
}

fn emit_episode(ep: &ReplayEpisode, sink: &mut impl Sink) -> Result<(), C1SleepFault> {
    let ReplayEpisode { cycle, h_hash, event_type, valence, input_snapshot } = ep;
    word(sink, *cycle)?;
    sink.put(&h_hash.to_le_bytes())?;
    word(sink, event_type.len())?;
    word(sink, event_type.capacity())?;
    sink.put(event_type.as_bytes())?;
    sink.put(&valence.to_bits().to_le_bytes())?;
    match input_snapshot {
        None => sink.put(&[0]),
        Some(input) => {
            sink.put(&[1])?;
            word(sink, input.len())?;
            word(sink, input.capacity())?;
            for value in input { sink.put(&value.to_bits().to_le_bytes())?; }
            Ok(())
        }
    }
}
fn emit_image(live: &SleepCycle, last: &Option<LifecycleState>, sink: &mut impl Sink)
    -> Result<(), C1SleepFault> {
    let SleepCycle { log, awake_episodes } = live;
    sink.put(MAGIC)?;
    for count in [64, 2, 7, 5, awake_episodes.len(), awake_episodes.capacity()] { word(sink, count)?; }
    sink.put(&[StateValue::capture(last).tag()])?;
    LogValues::capture(log).emit(sink)?;
    for ep in awake_episodes { emit_episode(ep, sink)?; }
    Ok(())
}

#[derive(Clone, Copy)]
struct PrefixOwner { event: *const u8, input: Option<*const f32> }
impl PrefixOwner {
    fn capture(ep: &ReplayEpisode) -> Self {
        Self { event: ep.event_type.as_ptr(), input: ep.input_snapshot.as_ref().map(|v| v.as_ptr()) }
    }
    fn matches(self, ep: &ReplayEpisode) -> bool {
        self.event == ep.event_type.as_ptr() && self.input == ep.input_snapshot.as_ref().map(|v| v.as_ptr())
    }
}
fn allocation(queue: &VecDeque<ReplayEpisode>) -> *const ReplayEpisode {
    // Pinned slice_ranges starts the second slice at allocation zero, including
    // empty queues. This is not an assertion about an unqualified compiled std.
    queue.as_slices().1.as_ptr()
}
fn check_platform() -> Result<(), C1SleepFault> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1SleepFault::Platform);
    }
    Ok(())
}
fn heap_total(wire_capacity: usize, witness_capacity: usize) -> Result<usize, C1SleepFault> {
    witness_capacity.checked_mul(std::mem::size_of::<PrefixOwner>())
        .and_then(|n| n.checked_add(wire_capacity)).ok_or(C1SleepFault::Budget)
}

pub(super) struct C1SleepCheckpoint {
    owner: *const SleepCycle,
    last_slot: *const Option<LifecycleState>,
    queue_slot: *const VecDeque<ReplayEpisode>,
    allocation: *const ReplayEpisode,
    first: Option<*const ReplayEpisode>,
    capacity: usize,
    initial_len: usize,
    log: LogValues,
    last: StateValue,
    wire: Vec<u8>,
    prefix_owners: Vec<PrefixOwner>,
    heap_bytes: usize,
}
pub(super) struct C1StagedSleepRestore<'a> { checkpoint: &'a C1SleepCheckpoint }
pub(super) struct C1BoundSleepRestore<'a> {
    live: &'a mut SleepCycle, last_slot: &'a mut Option<LifecycleState>,
    initial_len: usize, log: LogValues, last: StateValue,
}
/// Named storage only; no new heap or wire scratch is required by prepare.
pub(super) fn named_stage_bytes() -> usize { std::mem::size_of::<C1StagedSleepRestore<'static>>() }

impl C1SleepCheckpoint {
    pub(super) fn capture_at_c93(live: &SleepCycle, last: &Option<LifecycleState>,
        root_cycle: usize, heap_grant: usize) -> Result<Self, C1SleepFault> {
        check_platform()?;
        if root_cycle != 93 { return Err(C1SleepFault::CaptureCycle); }
        let SleepCycle { log, awake_episodes: queue } = live;
        if queue.len() > MAX_PREFIX { return Err(C1SleepFault::PrefixLength); }
        let future_len = queue.len().checked_add(MAX_SUFFIX).ok_or(C1SleepFault::Capacity)?;
        if future_len > NATIVE_LIMIT || future_len > queue.capacity() { return Err(C1SleepFault::Capacity); }
        if heap_grant > MAX_HEAP { return Err(C1SleepFault::Budget); }
        let witness_request = heap_total(0, queue.len())?;
        let image_grant = heap_grant.checked_sub(witness_request).ok_or(C1SleepFault::Budget)?;
        let mut count = Count { total: 0, limit: image_grant };
        emit_image(live, last, &mut count)?;
        let mut wire = Vec::new();
        wire.try_reserve_exact(count.total).map_err(|_| C1SleepFault::Budget)?;
        // Allocation may exceed the requested capacity. Check before the second
        // request and before filling; outer RSS enforcement is still necessary.
        if heap_total(wire.capacity(), queue.len())? > heap_grant { return Err(C1SleepFault::Budget); }
        let mut prefix_owners = Vec::new();
        prefix_owners.try_reserve_exact(queue.len()).map_err(|_| C1SleepFault::Budget)?;
        let heap_bytes = heap_total(wire.capacity(), prefix_owners.capacity())?;
        if heap_bytes > heap_grant { return Err(C1SleepFault::Budget); }
        emit_image(live, last, &mut Fill { target: &mut wire, limit: count.total })?;
        if wire.len() != count.total || wire.len() < EPISODES_OFFSET { return Err(C1SleepFault::Image); }
        for ep in queue { prefix_owners.push(PrefixOwner::capture(ep)); }
        Ok(Self { owner: live, last_slot: last, queue_slot: queue,
            allocation: allocation(queue), first: queue.front().map(|ep| ep as *const ReplayEpisode),
            capacity: queue.capacity(), initial_len: queue.len(), log: LogValues::capture(log),
            last: StateValue::capture(last), wire, prefix_owners, heap_bytes })
    }
    pub(super) fn canonical_bytes(&self) -> &[u8] { &self.wire }
    pub(super) fn allocated_heap_bytes(&self) -> usize { self.heap_bytes }
    pub(super) fn prepare_restore(&self, section: &[u8]) -> Result<C1StagedSleepRestore<'_>, C1SleepFault> {
        check_platform()?;
        if section != self.canonical_bytes() { return Err(C1SleepFault::Image); }
        Ok(C1StagedSleepRestore { checkpoint: self })
    }
    fn check_prefix(&self, live: &SleepCycle, last: &Option<LifecycleState>, root_cycle: usize)
        -> Result<(), C1SleepFault> {
        check_platform()?;
        if !std::ptr::eq(self.owner, live) || !std::ptr::eq(self.last_slot, last)
            || !std::ptr::eq(self.queue_slot, &live.awake_episodes) { return Err(C1SleepFault::Owner); }
        if root_cycle != 95 { return Err(C1SleepFault::RestoreCycle); }
        let queue = &live.awake_episodes;
        if queue.capacity() != self.capacity { return Err(C1SleepFault::Capacity); }
        if allocation(queue) != self.allocation { return Err(C1SleepFault::Allocation); }
        if queue.len() < self.initial_len || queue.len() - self.initial_len > MAX_SUFFIX {
            return Err(C1SleepFault::Suffix);
        }
        if let Some(first) = self.first {
            if queue.front().map(|ep| ep as *const ReplayEpisode) != Some(first) { return Err(C1SleepFault::PrefixOwner); }
        }
        let mut compare = Compare { expected: &self.wire[EPISODES_OFFSET..], cursor: 0 };
        for (ep, witness) in queue.iter().take(self.initial_len).zip(&self.prefix_owners) {
            if !witness.matches(ep) { return Err(C1SleepFault::PrefixOwner); }
            emit_episode(ep, &mut compare)?;
        }
        if compare.cursor != compare.expected.len() { return Err(C1SleepFault::PrefixValues); }
        let mut previous = 93;
        for ep in queue.iter().skip(self.initial_len) {
            if !(94..=95).contains(&ep.cycle) || ep.cycle <= previous { return Err(C1SleepFault::Suffix); }
            previous = ep.cycle;
        }
        Ok(())
    }
}
impl C1StagedSleepRestore<'_> {
    pub(super) fn bind_to<'a>(self, live: &'a mut SleepCycle,
        last_slot: &'a mut Option<LifecycleState>, root_cycle: usize)
        -> Result<C1BoundSleepRestore<'a>, C1SleepFault> {
        self.checkpoint.check_prefix(live, last_slot, root_cycle)?;
        Ok(C1BoundSleepRestore { live, last_slot, initial_len: self.checkpoint.initial_len,
            log: self.checkpoint.log, last: self.checkpoint.last })
    }
}
impl C1BoundSleepRestore<'_> {
    /// Validation is complete. Preserve every original episode/allocation;
    /// discard only the suffix tail. Pinned truncate leaves ring head intact.
    /// Interrupted commit is terminal through the outer preparation guard.
    pub(super) fn commit_sleep_only(self) {
        self.live.awake_episodes.truncate(self.initial_len);
        self.log.write(&mut self.live.log);
        *self.last_slot = self.last.native();
    }
}

#[cfg(test)]
mod tests;
