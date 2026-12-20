//! Bounded retention/undo and checked reuse of the original BPTT queue at C94/C95.
//! NOT_ADOPTED source proposal; local reuse does not open the common controller.
//! Source proposal: not a whole Cell binder, controller, RNG closure or sham.
//! No Array/queue clone: evicted snapshots keep ownership of their allocations.
//! Physical queue witnesses depend on the separately pinned std implementation.

use super::{ForwardSnapshot, PolarRecurrentCell};
use super::c1_values::{array_image_bytes, emit_array, C1CellValueFault};
use ndarray::Array1;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::mem::size_of;

#[cfg(feature = "c1-cell-transaction-v1")]
mod control_frame;
#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) use control_frame::{C1BpttControlFrame, C1BpttControlIdentities};

const MAX_SNAPSHOTS: usize = 5;
const MAX_PUSHES: usize = 4;
const MAX_BRANCHES: usize = 8;
const MAX_ARRAY_CAPACITY: usize = 1024;
const SNAPSHOT_IMAGE_MAX: usize = 4 * (49 + 4 * MAX_ARRAY_CAPACITY);
const RETENTION_RESERVE: usize = MAX_PUSHES * 4 * MAX_ARRAY_CAPACITY * 4;
const HEADER_BYTES: usize = 32;
const MAX_HEAP_GRANT: usize = 500_000_000;
const MAX_CHECKPOINT_GRANT: usize = 200_000_000;
type Result<T> = std::result::Result<T, C1BpttFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1BpttFault {
    Platform, CaptureCycle, Cycle, Phase, Owner, MissingSlot, AlreadyArmed,
    Borrowed, RouteClosed, Overflow, Grant, Allocation, Capacity, Limit,
    Length, ArrayBound, Image, Pointer, Record, PushBound, ClearForbidden,
    InterruptedMutation, AbandonedRewind, InterruptedCommit,
    Value(C1CellValueFault),
}
impl From<C1CellValueFault> for C1BpttFault {
    fn from(value: C1CellValueFault) -> Self { Self::Value(value) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Ready, Active, Complete, Prepared, Restored, Poisoned }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin { Initial(usize), Appended(usize) }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Witness {
    pointers: [usize; 4], start: usize, end: usize, storage_bytes: usize,
}
struct PushRecord {
    before_len: usize, appended: Witness,
    evicted: Option<ForwardSnapshot>, evicted_origin: Option<Origin>,
}

/// This is an additional experiment-control field, not one of native Cell29.
/// Clone/serde never transfer replay authority to a sandbox or replacement.
/// Original replacement is detected by the separate retained route at barriers.
#[derive(Default)]
pub(super) struct C1BpttSlot { state: Option<RefCell<Box<State>>> }
impl Clone for C1BpttSlot {
    fn clone(&self) -> Self { Self::default() }
}

struct State {
    owner: usize, slot: usize, queue_slot: usize, allocation: usize,
    capacity: usize, limit: usize,
    initial_head: Option<usize>, expected_head: Option<usize>,
    initial_len: usize, expected_len: usize,
    initial: [Option<Witness>; MAX_SNAPSHOTS],
    expected: [Option<Origin>; MAX_SNAPSHOTS],
    records: [Option<PushRecord>; MAX_PUSHES], used: usize,
    arena: Vec<u8>, baseline_bytes: usize, retained_bytes: usize,
    phase: Phase, completed_cycle: usize, active_cycle: usize,
    first_fault: Option<C1BpttFault>,
}

/// Same-process identities and immutable C93 control values. No heap clone,
/// address dereference, serialization authority or native payload replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadyWitness {
    allocation: usize, capacity: usize, limit: usize, head: Option<usize>, len: usize,
    initial: [Option<Witness>; MAX_SNAPSHOTS],
    arena_pointer: usize, arena_len: usize, arena_capacity: usize, baseline_bytes: usize,
}
impl ReadyWitness {
    fn read(state: &State) -> Self {
        Self { allocation: state.allocation, capacity: state.capacity, limit: state.limit,
            head: state.initial_head, len: state.initial_len, initial: state.initial,
            arena_pointer: state.arena.as_ptr() as usize, arena_len: state.arena.len(),
            arena_capacity: state.arena.capacity(), baseline_bytes: state.baseline_bytes }
    }
    fn check_retained(&self, state: &State) -> Result<()> {
        let mut current = Self::read(state);
        let learned_head = current.head; current.head = self.head;
        if current != *self { return Err(C1BpttFault::Image); }
        if state.used > MAX_PUSHES || state.expected_len > MAX_SNAPSHOTS
            || state.expected_len > self.capacity || state.expected_len > self.limit {
            return Err(C1BpttFault::Record);
        }
        if state.expected[state.expected_len..].iter().any(Option::is_some) {
            return Err(C1BpttFault::Record);
        }
        // Bytes outside each completed witness were zero at capture and have
        // no legitimate writer. Reject corruption before retirement can erase it.
        for index in 0..MAX_PUSHES {
            let start = plus(self.baseline_bytes, times(index, SNAPSHOT_IMAGE_MAX)?)?;
            let end = plus(start, SNAPSHOT_IMAGE_MAX)?;
            let written_end = match &state.records[index] {
                Some(record) if index < state.used => {
                    if record.appended.start != start || record.appended.end < start
                        || record.appended.end > end { return Err(C1BpttFault::Image); }
                    record.appended.end
                },
                None if index >= state.used => start,
                _ => return Err(C1BpttFault::Record),
            };
            if state.arena.get(written_end..end).ok_or(C1BpttFault::Image)?
                .iter().any(|&byte| byte != 0) { return Err(C1BpttFault::Image); }
        }
        match self.head {
            Some(head) if learned_head != Some(head) => return Err(C1BpttFault::Pointer),
            None if state.used == 0 && learned_head.is_some() => return Err(C1BpttFault::Pointer),
            None if state.used != 0 && !matches!(learned_head, Some(head) if head < self.capacity) =>
                return Err(C1BpttFault::Pointer),
            _ => {},
        }
        if state.expected_head.is_none() != (self.head.is_none() && state.used == 0)
            || matches!(state.expected_head, Some(head) if head >= self.capacity) {
            return Err(C1BpttFault::Pointer);
        }
        Ok(())
    }
    fn check_restored(&self, state: &State, queue: &VecDeque<ForwardSnapshot>,
        limit: usize, ids: (usize, usize, usize), image: &[u8]) -> Result<()>
    {
        self.check_at_baseline(state, queue, limit, ids, image, Phase::Restored, 95)
    }
    fn check_ready(&self, state: &State, queue: &VecDeque<ForwardSnapshot>,
        limit: usize, ids: (usize, usize, usize), image: &[u8]) -> Result<()>
    {
        self.check_at_baseline(state, queue, limit, ids, image, Phase::Ready, 93)
    }
    fn check_at_baseline(&self, state: &State, queue: &VecDeque<ForwardSnapshot>,
        limit: usize, ids: (usize, usize, usize), image: &[u8],
        expected_phase: Phase, expected_completed: usize) -> Result<()>
    {
        if let Some(fault) = state.first_fault { return Err(fault); }
        self.check_retained(state)?;
        if state.phase != expected_phase || state.completed_cycle != expected_completed || state.active_cycle != 0 {
            return Err(C1BpttFault::Phase);
        }
        if state.initial_head != self.head || state.expected_head != self.head
            || state.expected_len != self.len || state.used != 0 || state.retained_bytes != 0 {
            return Err(C1BpttFault::Record);
        }
        for index in 0..MAX_SNAPSHOTS {
            let expected = if index < self.len { Some(Origin::Initial(index)) } else { None };
            if state.expected[index] != expected { return Err(C1BpttFault::Record); }
        }
        if image.len() != self.baseline_bytes
            || state.arena.get(..self.baseline_bytes) != Some(image)
            || state.arena.get(self.baseline_bytes..).ok_or(C1BpttFault::Image)?.iter().any(|&byte| byte != 0) {
            return Err(C1BpttFault::Image);
        }
        state.check_queue(queue, limit, ids)?;
        state.check_log()
    }
}

/// Only a fully completed queue commit may produce Consumed. Mutating route
/// operations close their entry before validation; errors cannot mint reuse.
/// A restored observation instead leaves closure to its enclosing common guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RouteState { Usable, Consumed, Closed }

/// Requested storage, not allocator overhead, transient stack or RSS.
/// Retention reserve conservatively charges memory that native eviction would
/// have freed; it can overlap original state. Never subtract it as an RSS credit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1BpttNeeds {
    pub(crate) baseline_image_bytes: usize,
    pub(crate) arena_bytes: usize,
    pub(crate) state_box_bytes: usize,
    pub(crate) retained_payload_reserve_bytes: usize,
    pub(crate) baseline_heap_request: usize,
    pub(crate) route_inline_bytes: usize,
    pub(crate) additional_cell_slot_inline_bytes: usize,
    pub(crate) bound_inline_bytes: usize,
    pub(crate) checkpoint_storage_request: usize,
    pub(crate) original_queue_slot_bytes: usize,
    pub(crate) original_payload_storage_bytes: usize,
}

/// No Clone/default/serde/unconditional reset. The future controller must retain
/// the original Cell exclusively in its original slot. Integer addresses are
/// identity witnesses only. Local rearm is not a whole-Cell or attempt grant.
pub(crate) struct C1BpttRoute {
    owner: usize, slot: usize, state: usize,
    image: Vec<u8>, needs: C1BpttNeeds, route_state: RouteState,
    ready: ReadyWitness, branch_ordinal: usize,
}
pub(crate) struct C1BoundBpttRewind<'a> {
    route: &'a mut C1BpttRoute,
    state: &'a mut State,
    queue: &'a mut VecDeque<ForwardSnapshot>,
    committing: bool, committed: bool,
}

fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(C1BpttFault::Overflow)
}
fn times(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(C1BpttFault::Overflow)
}
fn arrays(snapshot: &ForwardSnapshot) -> [&Array1<f32>; 4] {
    let ForwardSnapshot { input_mixed, gate, candidate, h_prev } = snapshot;
    [input_mixed, gate, candidate, h_prev]
}
fn descriptor(snapshot: &ForwardSnapshot) -> Result<(usize, usize, [usize; 4])> {
    let mut image = 0; let mut storage = 0; let mut pointers = [0; 4];
    for (index, array) in arrays(snapshot).into_iter().enumerate() {
        let layout = array.c1_storage_layout().map_err(C1CellValueFault::from)?;
        if array.len() > MAX_ARRAY_CAPACITY || layout.capacity > MAX_ARRAY_CAPACITY {
            return Err(C1BpttFault::ArrayBound);
        }
        image = plus(image, array_image_bytes(array)?)?;
        storage = plus(storage, layout.storage_bytes)?;
        pointers[index] = array.as_ptr() as usize;
    }
    if image > SNAPSHOT_IMAGE_MAX { return Err(C1BpttFault::Image); }
    Ok((image, storage, pointers))
}
fn emit_snapshot(snapshot: &ForwardSnapshot,
    mut put: impl FnMut(&[u8]) -> std::result::Result<(), C1CellValueFault>) -> Result<()>
{
    for array in arrays(snapshot) {
        emit_array(array, array.c1_storage_layout().map_err(C1CellValueFault::from)?, &mut put)?;
    }
    Ok(())
}
fn save_witness(snapshot: &ForwardSnapshot, arena: &mut [u8], start: usize) -> Result<Witness> {
    let (length, storage_bytes, pointers) = descriptor(snapshot)?;
    let end = plus(start, length)?;
    if end > arena.len() { return Err(C1BpttFault::Image); }
    let mut cursor = start;
    emit_snapshot(snapshot, |bytes| {
        let next = cursor.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
        arena.get_mut(cursor..next).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(bytes);
        cursor = next; Ok(())
    })?;
    if cursor != end { return Err(C1BpttFault::Image); }
    Ok(Witness { pointers, start, end, storage_bytes })
}
fn check_witness(snapshot: &ForwardSnapshot, saved: Witness, arena: &[u8]) -> Result<()> {
    let (length, storage, pointers) = descriptor(snapshot)?;
    if pointers != saved.pointers { return Err(C1BpttFault::Pointer); }
    if storage != saved.storage_bytes || plus(saved.start, length)? != saved.end {
        return Err(C1BpttFault::Image);
    }
    let mut cursor = saved.start;
    emit_snapshot(snapshot, |bytes| {
        let next = cursor.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
        if arena.get(cursor..next) != Some(bytes) { return Err(C1CellValueFault::Image); }
        cursor = next; Ok(())
    })?;
    if cursor != saved.end { return Err(C1BpttFault::Image); }
    Ok(())
}
fn zero_bytes(length: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| C1BpttFault::Allocation)?;
    if bytes.capacity() != length { return Err(C1BpttFault::Capacity); }
    bytes.resize(length, 0); Ok(bytes)
}
fn identities(cell: &PolarRecurrentCell) -> (usize, usize, usize) {
    (cell as *const PolarRecurrentCell as usize,
     &cell.c1_bptt as *const C1BpttSlot as usize,
     &cell.bptt_history as *const VecDeque<ForwardSnapshot> as usize)
}
fn buffer(queue: &VecDeque<ForwardSnapshot>) -> usize {
    // Pinned std slice_ranges makes the second range start at allocation zero.
    // This is not a portable VecDeque API guarantee. No pointer dereference.
    queue.as_slices().1.as_ptr() as usize
}
fn head(queue: &VecDeque<ForwardSnapshot>) -> Result<Option<usize>> {
    // Pinned std returns (0..0, 0..0) for an EMPTY queue: its head is
    // unobservable through as_slices, and must not be invented as zero.
    if queue.is_empty() { return Ok(None); }
    let base = buffer(queue);
    let first = queue.as_slices().0.as_ptr() as usize;
    let offset = first.checked_sub(base).ok_or(C1BpttFault::Pointer)?;
    let size = size_of::<ForwardSnapshot>();
    if size == 0 || offset % size != 0 || offset / size >= queue.capacity() {
        return Err(C1BpttFault::Pointer);
    }
    Ok(Some(offset / size))
}
fn room_for_four(mut length: usize, capacity: usize, limit: usize) -> Result<()> {
    if limit > MAX_SNAPSHOTS { return Err(C1BpttFault::Limit); }
    if length > limit { return Err(C1BpttFault::Length); }
    for _ in 0..MAX_PUSHES {
        if length >= capacity { return Err(C1BpttFault::Capacity); }
        length += 1;
        if length > limit { length -= 1; }
    }
    Ok(())
}

pub(crate) fn checkpoint_needs(cell: &PolarRecurrentCell) -> Result<C1BpttNeeds> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1BpttFault::Platform);
    }
    let queue = &cell.bptt_history;
    room_for_four(queue.len(), queue.capacity(), cell.bptt_k)?;
    head(queue)?;
    let mut baseline_image_bytes = HEADER_BYTES;
    let mut original_payload_storage_bytes = 0;
    for snapshot in queue {
        let (image, storage, _) = descriptor(snapshot)?;
        baseline_image_bytes = plus(baseline_image_bytes, image)?;
        original_payload_storage_bytes = plus(original_payload_storage_bytes, storage)?;
    }
    let arena_bytes = plus(baseline_image_bytes, times(MAX_PUSHES, SNAPSHOT_IMAGE_MAX)?)?;
    let state_box_bytes = size_of::<State>();
    let route_inline_bytes = size_of::<C1BpttRoute>();
    let additional_cell_slot_inline_bytes = size_of::<C1BpttSlot>();
    let baseline_heap_request = plus(plus(arena_bytes, baseline_image_bytes)?,
        plus(state_box_bytes, RETENTION_RESERVE)?)?;
    let checkpoint_storage_request = plus(baseline_heap_request,
        plus(route_inline_bytes, additional_cell_slot_inline_bytes)?)?;
    Ok(C1BpttNeeds { baseline_image_bytes, arena_bytes, state_box_bytes,
        retained_payload_reserve_bytes: RETENTION_RESERVE, baseline_heap_request,
        route_inline_bytes, additional_cell_slot_inline_bytes,
        bound_inline_bytes: size_of::<C1BoundBpttRewind<'static>>(),
        checkpoint_storage_request,
        original_queue_slot_bytes: times(queue.capacity(), size_of::<ForwardSnapshot>())?,
        original_payload_storage_bytes })
}

impl State {
    fn fail<T>(&mut self, fault: C1BpttFault) -> Result<T> {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = Phase::Poisoned; Err(first)
    }
    fn guarded<T>(&mut self, operation: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        match operation(self) { Ok(value) => Ok(value), Err(fault) => self.fail(fault) }
    }
    fn witness(&self, origin: Origin) -> Result<Witness> {
        match origin {
            Origin::Initial(index) => self.initial.get(index).copied().flatten().ok_or(C1BpttFault::Record),
            Origin::Appended(index) => self.records.get(index).and_then(Option::as_ref)
                .map(|record| record.appended).ok_or(C1BpttFault::Record),
        }
    }
    fn check_queue(&self, queue: &VecDeque<ForwardSnapshot>, limit: usize,
        ids: (usize, usize, usize)) -> Result<()>
    {
        if ids != (self.owner, self.slot, self.queue_slot) { return Err(C1BpttFault::Owner); }
        if limit != self.limit { return Err(C1BpttFault::Limit); }
        if queue.capacity() != self.capacity { return Err(C1BpttFault::Capacity); }
        let observed_head = head(queue)?;
        if buffer(queue) != self.allocation
            || (observed_head.is_some() && observed_head != self.expected_head) {
            return Err(C1BpttFault::Pointer);
        }
        if queue.len() != self.expected_len { return Err(C1BpttFault::Length); }
        for (index, snapshot) in queue.iter().enumerate() {
            check_witness(snapshot, self.witness(self.expected[index].ok_or(C1BpttFault::Record)?)?, &self.arena)?;
        }
        Ok(())
    }
    fn check_log(&self) -> Result<()> {
        let mut retained = 0;
        for index in 0..self.used {
            let record = self.records[index].as_ref().ok_or(C1BpttFault::Record)?;
            match (&record.evicted, record.evicted_origin) {
                (Some(snapshot), Some(origin)) => {
                    let witness = self.witness(origin)?;
                    check_witness(snapshot, witness, &self.arena)?;
                    retained = plus(retained, witness.storage_bytes)?;
                }
                (None, None) => {},
                _ => return Err(C1BpttFault::Record),
            }
        }
        if retained != self.retained_bytes || retained > RETENTION_RESERVE {
            return Err(C1BpttFault::Record);
        }
        Ok(())
    }
    fn push(&mut self, queue: &mut VecDeque<ForwardSnapshot>, limit: usize,
        ids: (usize, usize, usize), snapshot: ForwardSnapshot) -> Result<()>
    {
        if self.phase != Phase::Active { return Err(C1BpttFault::Phase); }
        self.check_queue(queue, limit, ids)?; self.check_log()?;
        if self.used >= MAX_PUSHES { return Err(C1BpttFault::PushBound); }
        if queue.len() >= queue.capacity() { return Err(C1BpttFault::Capacity); }
        let index = self.used;
        let start = plus(self.baseline_bytes, times(index, SNAPSHOT_IMAGE_MAX)?)?;
        let appended = save_witness(&snapshot, &mut self.arena, start)?;
        let before_len = self.expected_len;
        let popped = before_len + 1 > self.limit;
        let evicted_origin = if popped {
            Some(if before_len == 0 { Origin::Appended(index) }
                else { self.expected[0].ok_or(C1BpttFault::Record)? })
        } else { None };
        let evicted_storage = match evicted_origin {
            Some(Origin::Appended(i)) if i == index => appended.storage_bytes,
            Some(origin) => self.witness(origin)?.storage_bytes,
            None => 0,
        };
        let retained = plus(self.retained_bytes, evicted_storage)?;
        if retained > RETENTION_RESERVE { return Err(C1BpttFault::Grant); }
        let mut expected = [None; MAX_SNAPSHOTS + 1];
        expected[..before_len].copy_from_slice(&self.expected[..before_len]);
        expected[before_len] = Some(Origin::Appended(index));
        let after_len = before_len + 1 - usize::from(popped);
        if popped { expected.copy_within(1..before_len + 1, 0); }
        // Admission checks and image writes precede native mutation. Head and
        // resulting-state observations below can still fail; that is terminal.
        self.phase = Phase::Poisoned;
        self.first_fault = Some(C1BpttFault::InterruptedMutation);
        queue.push_back(snapshot);
        // A first push makes an initially empty head observable before native
        // eviction. This read does not reorder either native mutation.
        let observed = head(queue)?.ok_or(C1BpttFault::Pointer)?;
        if let Some(expected) = self.expected_head {
            if observed != expected { return Err(C1BpttFault::Pointer); }
        } else {
            self.initial_head = Some(observed); self.expected_head = Some(observed);
        }
        let evicted = if queue.len() > limit { queue.pop_front() } else { None };
        self.records[index] = Some(PushRecord { before_len, appended, evicted, evicted_origin });
        self.expected = [None; MAX_SNAPSHOTS];
        self.expected[..after_len].copy_from_slice(&expected[..after_len]);
        self.expected_len = after_len;
        if popped { self.expected_head = self.expected_head.map(|head| (head + 1) % self.capacity); }
        self.retained_bytes = retained; self.used += 1;
        self.check_queue(queue, limit, ids)?; self.check_log()?;
        self.first_fault = None; self.phase = Phase::Active; Ok(())
    }
    fn check_inverse(&self) -> Result<()> {
        let mut logical = [None; MAX_SNAPSHOTS + 1];
        logical[..self.expected_len].copy_from_slice(&self.expected[..self.expected_len]);
        let mut length = self.expected_len; let mut head = self.expected_head;
        for index in (0..self.used).rev() {
            let record = self.records[index].as_ref().ok_or(C1BpttFault::Record)?;
            if let Some(origin) = record.evicted_origin {
                if length >= self.capacity || length >= logical.len() { return Err(C1BpttFault::Capacity); }
                logical.copy_within(0..length, 1); logical[0] = Some(origin); length += 1;
                head = head.map(|head| if head == 0 { self.capacity - 1 } else { head - 1 });
            }
            if length == 0 || logical[length - 1] != Some(Origin::Appended(index)) {
                return Err(C1BpttFault::Record);
            }
            length -= 1; logical[length] = None;
            if length != record.before_len { return Err(C1BpttFault::Record); }
        }
        if length != self.initial_len || head != self.initial_head { return Err(C1BpttFault::Record); }
        for (index, origin) in logical[..length].iter().enumerate() {
            if *origin != Some(Origin::Initial(index)) { return Err(C1BpttFault::Record); }
        }
        Ok(())
    }
}

impl C1BpttRoute {
    pub(crate) fn capture_at_c93(cell: &mut PolarRecurrentCell, cycle: usize,
        heap_grant: usize, checkpoint_grant: usize) -> Result<Self>
    {
        if let Some(slot) = cell.c1_bptt.state.as_mut() {
            return slot.get_mut().fail(C1BpttFault::AlreadyArmed);
        }
        if cycle != 93 { return Err(C1BpttFault::CaptureCycle); }
        let needs = checkpoint_needs(cell)?;
        if heap_grant > MAX_HEAP_GRANT || checkpoint_grant > MAX_CHECKPOINT_GRANT
            || needs.baseline_heap_request > heap_grant
            || needs.checkpoint_storage_request > checkpoint_grant { return Err(C1BpttFault::Grant); }
        let (owner, slot, queue_slot) = identities(cell);
        let queue = &cell.bptt_history;
        let mut arena = zero_bytes(needs.arena_bytes)?;
        let mut image = zero_bytes(needs.baseline_image_bytes)?;
        arena[..8].copy_from_slice(b"C1BPT001");
        for (index, value) in [cell.bptt_k, queue.capacity(), queue.len()].into_iter().enumerate() {
            arena[8 + 8 * index..16 + 8 * index].copy_from_slice(&(value as u64).to_le_bytes());
        }
        let mut initial = [None; MAX_SNAPSHOTS];
        let mut expected = [None; MAX_SNAPSHOTS]; let mut cursor = HEADER_BYTES;
        for (index, snapshot) in queue.iter().enumerate() {
            let witness = save_witness(snapshot, &mut arena, cursor)?;
            cursor = witness.end; initial[index] = Some(witness); expected[index] = Some(Origin::Initial(index));
        }
        if cursor != image.len() { return Err(C1BpttFault::Image); }
        image.copy_from_slice(&arena[..cursor]);
        let initial_head = head(queue)?;
        // Box allocation can abort; this is terminal, not permission to retry a seed.
        let state = Box::new(State {
            owner, slot, queue_slot, allocation: buffer(queue), capacity: queue.capacity(),
            limit: cell.bptt_k, initial_head, expected_head: initial_head,
            initial_len: queue.len(), expected_len: queue.len(), initial, expected,
            records: std::array::from_fn(|_| None), used: 0, arena, baseline_bytes: cursor,
            retained_bytes: 0, phase: Phase::Ready, completed_cycle: 93, active_cycle: 0, first_fault: None,
        });
        let address = &*state as *const State as usize;
        state.check_queue(queue, cell.bptt_k, (owner, slot, queue_slot))?;
        let ready = ReadyWitness::read(&state);
        cell.c1_bptt.state = Some(RefCell::new(state));
        Ok(Self { owner, slot, state: address, image, needs,
            route_state: RouteState::Usable, ready, branch_ordinal: 0 })
    }
    pub(crate) fn needs(&self) -> C1BpttNeeds { self.needs }
    pub(crate) fn canonical_bytes(&self) -> &[u8] { &self.image }

    #[cfg(feature = "c1-cell-transaction-v1")]
    fn inspect_current<'a>(&self, cell: &'a PolarRecurrentCell,
        boundary: super::c1_transaction::C1CellReadBoundary, expected_ordinal: usize)
        -> Result<std::cell::RefMut<'a, Box<State>>>
    {
        use super::c1_transaction::C1CellReadBoundary;
        if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
            return Err(C1BpttFault::Platform);
        }
        if cell as *const PolarRecurrentCell as usize != self.owner { return Err(C1BpttFault::Owner); }
        if expected_ordinal >= MAX_BRANCHES || self.branch_ordinal != expected_ordinal {
            return Err(C1BpttFault::Cycle);
        }
        let (route, phase, completed) = match boundary {
            C1CellReadBoundary::Ready93 => (RouteState::Usable, Phase::Ready, 93),
            C1CellReadBoundary::Restored93 => (RouteState::Consumed, Phase::Restored, 95),
            C1CellReadBoundary::Ready94 => (RouteState::Usable, Phase::Ready, 94),
            C1CellReadBoundary::Complete95 => (RouteState::Usable, Phase::Complete, 95),
        };
        if self.route_state != route { return Err(C1BpttFault::RouteClosed); }
        let ids = identities(cell);
        if (ids.0, ids.1) != (self.owner, self.slot) { return Err(C1BpttFault::Owner); }
        let slot = cell.c1_bptt.state.as_ref().ok_or(C1BpttFault::MissingSlot)?;
        let boxed = slot.try_borrow_mut().map_err(|_| C1BpttFault::Borrowed)?;
        if &**boxed as *const State as usize != self.state { return Err(C1BpttFault::Owner); }
        if let Some(fault) = boxed.first_fault { return Err(fault); }
        if boxed.phase != phase || boxed.completed_cycle != completed || boxed.active_cycle != 0 {
            return Err(C1BpttFault::Phase);
        }
        // Validate journal bounds before check_log indexes any records.
        self.ready.check_retained(&boxed)?;
        if boxed.arena.get(..boxed.baseline_bytes) != Some(self.image.as_slice()) {
            return Err(C1BpttFault::Image);
        }
        boxed.check_queue(&cell.bptt_history, cell.bptt_k, ids)?;
        boxed.check_log()?;
        Ok(boxed)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    fn current_queue_bytes(queue: &VecDeque<ForwardSnapshot>) -> Result<usize> {
        if queue.len() > MAX_SNAPSHOTS { return Err(C1BpttFault::Length); }
        let mut bytes = HEADER_BYTES;
        for snapshot in queue { bytes = plus(bytes, descriptor(snapshot)?.0)?; }
        if bytes > MAX_CHECKPOINT_GRANT { return Err(C1BpttFault::Grant); }
        Ok(bytes)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(super) fn current_image_bytes(&self, cell: &PolarRecurrentCell,
        boundary: super::c1_transaction::C1CellReadBoundary, expected_ordinal: usize) -> Result<usize>
    {
        // Exclusive RefCell bookkeeping is temporary; State payload is unchanged.
        let _state = self.inspect_current(cell, boundary, expected_ordinal)?;
        Self::current_queue_bytes(&cell.bptt_history)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(super) fn current_image_into(&self, cell: &PolarRecurrentCell,
        boundary: super::c1_transaction::C1CellReadBoundary, expected_ordinal: usize,
        output: &mut [u8]) -> Result<()>
    {
        let _state = self.inspect_current(cell, boundary, expected_ordinal)?;
        let bytes = Self::current_queue_bytes(&cell.bptt_history)?;
        if output.len() != bytes { return Err(C1BpttFault::Image); }
        output[..8].copy_from_slice(b"C1BPT001");
        for (index, value) in [cell.bptt_k, cell.bptt_history.capacity(),
            cell.bptt_history.len()].into_iter().enumerate() {
            output[8 + 8 * index..16 + 8 * index].copy_from_slice(&(value as u64).to_le_bytes());
        }
        let mut cursor = HEADER_BYTES;
        for snapshot in &cell.bptt_history {
            emit_snapshot(snapshot, |chunk| {
                let end = cursor.checked_add(chunk.len()).ok_or(C1CellValueFault::Overflow)?;
                output.get_mut(cursor..end).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(chunk);
                cursor = end; Ok(())
            })?;
        }
        if cursor != output.len() { return Err(C1BpttFault::Image); }
        Ok(())
    }

    fn access<T>(&mut self, cell: &PolarRecurrentCell,
        operation: impl FnOnce(&mut State) -> Result<T>) -> Result<T>
    {
        let previous = self.route_state; self.route_state = RouteState::Closed;
        if previous != RouteState::Usable { return Err(C1BpttFault::RouteClosed); }
        let result = (|| {
            let ids = identities(cell);
            if (ids.0, ids.1) != (self.owner, self.slot) { return Err(C1BpttFault::Owner); }
            let slot = cell.c1_bptt.state.as_ref().ok_or(C1BpttFault::MissingSlot)?;
            let mut boxed = slot.try_borrow_mut().map_err(|_| C1BpttFault::Borrowed)?;
            if &**boxed as *const State as usize != self.state { return Err(C1BpttFault::Owner); }
            boxed.guarded(|state| {
                self.ready.check_retained(state)?;
                if state.arena.get(..state.baseline_bytes) != Some(self.image.as_slice()) {
                    return Err(C1BpttFault::Image);
                }
                state.check_queue(&cell.bptt_history, cell.bptt_k, ids)?;
                state.check_log()?; operation(state)
            })
        })();
        if result.is_ok() { self.route_state = RouteState::Usable; }
        result
    }
    /// Exactly two barriers, but zero through four total finite snapshot pushes.
    /// This is an admitted implementation bound, not a claim about native counts.
    pub(crate) fn begin_cycle(&mut self, cell: &PolarRecurrentCell, cycle: usize) -> Result<()> {
        self.access(cell, |state| {
            if state.phase != Phase::Ready { return Err(C1BpttFault::Phase); }
            if !(94..=95).contains(&cycle) || state.completed_cycle + 1 != cycle { return Err(C1BpttFault::Cycle); }
            state.active_cycle = cycle; state.phase = Phase::Active; Ok(())
        })
    }
    pub(crate) fn finish_cycle(&mut self, cell: &PolarRecurrentCell, cycle: usize) -> Result<()> {
        self.access(cell, |state| {
            if state.phase != Phase::Active { return Err(C1BpttFault::Phase); }
            if state.active_cycle != cycle { return Err(C1BpttFault::Cycle); }
            state.completed_cycle = cycle; state.active_cycle = 0;
            state.phase = if cycle == 95 { Phase::Complete } else { Phase::Ready }; Ok(())
        })
    }
    /// Inspect the consumed leaf without rearming or poisoning its state.
    /// The temporary exclusive RefCell borrow rejects outstanding aliases; its
    /// bookkeeping is released by Drop on return/error/unwind. No borrow escapes.
    /// The enclosing observation guard must latch failures for the attempt.
    pub(crate) fn verify_restored_c93(&self, cell: &PolarRecurrentCell,
        cycle: usize, retired_branch: usize) -> Result<()>
    {
        if self.route_state != RouteState::Consumed { return Err(C1BpttFault::RouteClosed); }
        if cycle != 93 || self.branch_ordinal >= MAX_BRANCHES
            || self.branch_ordinal != retired_branch { return Err(C1BpttFault::Cycle); }
        let ids = identities(cell);
        if (ids.0, ids.1) != (self.owner, self.slot) { return Err(C1BpttFault::Owner); }
        let slot = cell.c1_bptt.state.as_ref().ok_or(C1BpttFault::MissingSlot)?;
        let boxed = slot.try_borrow_mut().map_err(|_| C1BpttFault::Borrowed)?;
        if &**boxed as *const State as usize != self.state { return Err(C1BpttFault::Owner); }
        self.ready.check_restored(&**boxed, &cell.bptt_history, cell.bptt_k, ids, &self.image)
    }

    /// Inspect a Ready leaf using the caller's expected branch. The exclusive
    /// RefCell borrow has temporary bookkeeping only; no State payload is written.
    /// Outstanding aliases are rejected. The common observer must latch errors.
    pub(crate) fn verify_ready_c93(&self, cell: &PolarRecurrentCell,
        cycle: usize, expected_branch: usize) -> Result<()>
    {
        if self.route_state != RouteState::Usable { return Err(C1BpttFault::RouteClosed); }
        if cycle != 93 || expected_branch >= MAX_BRANCHES
            || self.branch_ordinal != expected_branch { return Err(C1BpttFault::Cycle); }
        let ids = identities(cell);
        if (ids.0, ids.1) != (self.owner, self.slot) { return Err(C1BpttFault::Owner); }
        let slot = cell.c1_bptt.state.as_ref().ok_or(C1BpttFault::MissingSlot)?;
        let boxed = slot.try_borrow_mut().map_err(|_| C1BpttFault::Borrowed)?;
        if &**boxed as *const State as usize != self.state { return Err(C1BpttFault::Owner); }
        self.ready.check_ready(&**boxed, &cell.bptt_history, cell.bptt_k, ids, &self.image)
    }

    /// Check a consumed, restored leaf before allowing its next numbered suffix.
    /// The caller still needs the common controller's all-component grant.
    /// No capture, allocation, queue write, fault reset or ledger rollback.
    pub(crate) fn rearm_bptt_only(&mut self, cell: &mut PolarRecurrentCell,
        cycle: usize, next_branch: usize) -> Result<()>
    {
        let previous = self.route_state; self.route_state = RouteState::Closed;
        if previous != RouteState::Consumed { return Err(C1BpttFault::RouteClosed); }
        let ids = identities(cell);
        if (ids.0, ids.1) != (self.owner, self.slot) { return Err(C1BpttFault::Owner); }
        let slot = cell.c1_bptt.state.as_mut().ok_or(C1BpttFault::MissingSlot)?;
        let state = slot.get_mut();
        if &**state as *const State as usize != self.state { return Err(C1BpttFault::Owner); }
        state.guarded(|state| {
            if cycle != 93 || next_branch >= MAX_BRANCHES
                || self.branch_ordinal.checked_add(1) != Some(next_branch) {
                return Err(C1BpttFault::Cycle);
            }
            self.ready.check_restored(state, &cell.bptt_history, cell.bptt_k, ids, &self.image)?;
            // All checks precede these two leaf-local control writes.
            state.completed_cycle = 93; state.phase = Phase::Ready; Ok(())
        })?;
        self.branch_ordinal = next_branch;
        self.route_state = RouteState::Usable; Ok(())
    }

    pub(crate) fn prepare_rewind<'a>(&'a mut self, cell: &'a mut PolarRecurrentCell,
        cycle: usize, section: &[u8]) -> Result<C1BoundBpttRewind<'a>>
    {
        let owner = cell as *const PolarRecurrentCell as usize;
        let limit = cell.bptt_k;
        self.prepare_rewind_parts(owner, &mut cell.c1_bptt, &mut cell.bptt_history,
            limit, cycle, section)
    }

    /// Borrow disjoint fields after the common binder has separated Cell29.
    /// The slot and queue identities are obtained from those actual references.
    pub(super) fn prepare_rewind_parts<'a>(&'a mut self, owner: usize,
        slot: &'a mut C1BpttSlot, queue: &'a mut VecDeque<ForwardSnapshot>,
        limit: usize, cycle: usize, section: &[u8]) -> Result<C1BoundBpttRewind<'a>>
    {
        // Latch closure before any borrowing/check; all errors are terminal.
        let previous = self.route_state; self.route_state = RouteState::Closed;
        if previous != RouteState::Usable { return Err(C1BpttFault::RouteClosed); }
        let ids = (owner, slot as *const C1BpttSlot as usize,
            queue as *const VecDeque<ForwardSnapshot> as usize);
        if (ids.0, ids.1) != (self.owner, self.slot) { return Err(C1BpttFault::Owner); }
        let boxed = slot.state.as_mut().ok_or(C1BpttFault::MissingSlot)?.get_mut();
        if &**boxed as *const State as usize != self.state { return Err(C1BpttFault::Owner); }
        let state: &mut State = boxed.as_mut();
        state.guarded(|state| {
            self.ready.check_retained(state)?;
            if cycle != 95 || state.completed_cycle != 95 { return Err(C1BpttFault::Cycle); }
            if state.phase != Phase::Complete { return Err(C1BpttFault::Phase); }
            if section != self.image.as_slice()
                || state.arena.get(..state.baseline_bytes) != Some(section) { return Err(C1BpttFault::Image); }
            state.check_queue(queue, limit, ids)?; state.check_log()?; state.check_inverse()?;
            state.phase = Phase::Prepared; Ok(())
        })?;
        Ok(C1BoundBpttRewind { route: self, state, queue, committing: false, committed: false })
    }
}

impl C1BoundBpttRewind<'_> {
    /// Queue commit and retirement of its consumed control journal. The other
    /// 28 native fields and the common Cell/controller grant remain outside it.
    pub(crate) fn commit_queue_only(mut self) -> Result<()> {
        self.committing = true;
        self.state.phase = Phase::Poisoned;
        self.state.first_fault = Some(C1BpttFault::InterruptedCommit);
        for index in (0..self.state.used).rev() {
            let record = self.state.records[index].take().ok_or(C1BpttFault::Record)?;
            // Reverse native push-before-pop, including limit=0 empty queues.
            if let Some(snapshot) = record.evicted { self.queue.push_front(snapshot); }
            let appended = self.queue.pop_back().ok_or(C1BpttFault::Record)?;
            check_witness(&appended, record.appended, &self.state.arena)?;
            drop(appended);
        }
        self.state.expected = [None; MAX_SNAPSHOTS];
        for index in 0..self.state.initial_len { self.state.expected[index] = Some(Origin::Initial(index)); }
        self.state.expected_len = self.state.initial_len; self.state.expected_head = self.state.initial_head;
        self.state.check_queue(self.queue, self.state.limit,
            (self.state.owner, self.state.slot, self.state.queue_slot))?;
        // All owned records were checked and consumed by the completed inverse.
        // Do not hide an unconsumed record, repair native payload or clear faults
        // on an error path. The sentinel remains armed until all writes finish.
        if self.state.records.iter().any(Option::is_some) { return Err(C1BpttFault::Record); }
        self.state.arena.get_mut(self.state.baseline_bytes..)
            .ok_or(C1BpttFault::Image)?.fill(0);
        self.state.used = 0;
        self.state.initial_head = self.route.ready.head;
        self.state.expected_head = self.route.ready.head;
        self.state.retained_bytes = 0;
        self.state.first_fault = None; self.state.phase = Phase::Restored;
        self.committed = true;
        // Consumed permits only checked local rearm; it cannot run a cycle.
        self.route.route_state = RouteState::Consumed; Ok(())
    }
}
impl Drop for C1BoundBpttRewind<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.route.route_state = RouteState::Closed;
            let fault = if self.committing { C1BpttFault::InterruptedCommit } else { C1BpttFault::AbandonedRewind };
            let _: Result<()> = self.state.fail(fault);
        }
    }
}

/// Native finite-forward hook. Unarmed cells preserve the native sequence.
/// The caller's panic on Err is terminal; no failed branch may continue.
pub(super) fn native_push(cell: &mut PolarRecurrentCell, snapshot: ForwardSnapshot) -> Result<()> {
    let ids = identities(cell); let limit = cell.bptt_k;
    match cell.c1_bptt.state.as_mut() {
        None => {
            cell.bptt_history.push_back(snapshot);
            if cell.bptt_history.len() > limit { cell.bptt_history.pop_front(); }
            Ok(())
        }
        Some(slot) => slot.get_mut().guarded(|state| state.push(&mut cell.bptt_history, limit, ids, snapshot)),
    }
}
pub(super) fn before_native_clear(cell: &mut PolarRecurrentCell) -> Result<()> {
    match cell.c1_bptt.state.as_mut() {
        None => Ok(()),
        Some(slot) => slot.get_mut().fail(C1BpttFault::ClearForbidden),
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod replay_tests;
