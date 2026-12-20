//! Declared BPTT controls only. No restore, native cycle or whole-state authority.
//! Canonical bytes exclude raw addresses; identities are same-process data.
use super::*;
use crate::cell::c1_transaction::C1CellReadBoundary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1BpttControlIdentities {
    pub(crate) route_owner: usize,
    pub(crate) route_slot: usize,
    pub(crate) route_state_address: usize,
    pub(crate) state_owner: usize,
    pub(crate) state_slot: usize,
    pub(crate) state_queue_slot: usize,
    pub(crate) state_allocation: usize,
    pub(crate) image_pointer: usize,
    pub(crate) arena_pointer: usize,
    pub(crate) ready_allocation: usize,
    pub(crate) ready_arena_pointer: usize,
    pub(crate) initial: [Option<[usize; 4]>; MAX_SNAPSHOTS],
    pub(crate) ready_initial: [Option<[usize; 4]>; MAX_SNAPSHOTS],
    pub(crate) appended: [Option<[usize; 4]>; MAX_PUSHES],
    pub(crate) evicted: [Option<[usize; 4]>; MAX_PUSHES],
}

pub(crate) struct C1BpttControlFrame<'out> {
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: C1BpttControlIdentities,
}

trait Sink {
    fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault>;
    fn position(&self) -> usize;
}
struct Count { length: usize }
impl Sink for Count {
    fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault> {
        let end = self.length.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
        if end > MAX_CHECKPOINT_GRANT { return Err(C1CellValueFault::Grant); }
        self.length = end; Ok(())
    }
    fn position(&self) -> usize { self.length }
}
struct Slice<'out> { output: &'out mut [u8], cursor: usize }
impl Sink for Slice<'_> {
    fn put(&mut self, bytes: &[u8]) -> std::result::Result<(), C1CellValueFault> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1CellValueFault::Overflow)?;
        if end > MAX_CHECKPOINT_GRANT { return Err(C1CellValueFault::Grant); }
        self.output.get_mut(self.cursor..end).ok_or(C1CellValueFault::ImageLayout)?.copy_from_slice(bytes);
        self.cursor = end; Ok(())
    }
    fn position(&self) -> usize { self.cursor }
}
fn word(sink: &mut impl Sink, value: usize) -> Result<()> {
    sink.put(&(value as u64).to_le_bytes())?; Ok(())
}
fn optional_word(sink: &mut impl Sink, value: Option<usize>) -> Result<()> {
    match value {
        None => sink.put(&[0])?,
        Some(value) => { sink.put(&[1])?; word(sink, value)?; },
    } Ok(())
}
fn witness(sink: &mut impl Sink, value: &Witness) -> Result<()> {
    let Witness { pointers: _, start, end, storage_bytes } = value;
    for value in [*start, *end, *storage_bytes] { word(sink, value)?; } Ok(())
}
fn witness_pointers(value: Witness) -> [usize; 4] {
    let Witness { pointers, start: _, end: _, storage_bytes: _ } = value; pointers
}
fn initial(sink: &mut impl Sink, values: &[Option<Witness>; MAX_SNAPSHOTS]) -> Result<()> {
    for value in values {
        match value {
            None => sink.put(&[0])?,
            Some(value) => { sink.put(&[1])?; witness(sink, value)?; },
        }
    } Ok(())
}
fn origin(sink: &mut impl Sink, value: Option<Origin>) -> Result<()> {
    match value {
        None => sink.put(&[0])?,
        Some(value) => {
            sink.put(&[1])?;
            match value {
                Origin::Initial(index) => { sink.put(&[1])?; word(sink, index)?; },
                Origin::Appended(index) => { sink.put(&[2])?; word(sink, index)?; },
            }
        },
    } Ok(())
}
fn record(sink: &mut impl Sink, value: &PushRecord) -> Result<()> {
    let PushRecord { before_len, appended, evicted, evicted_origin } = value;
    word(sink, *before_len)?; witness(sink, appended)?;
    match evicted {
        None => sink.put(&[0])?,
        Some(snapshot) => {
            let length = descriptor(snapshot)?.0;
            sink.put(&[1])?; word(sink, length)?;
            let start = sink.position();
            emit_snapshot(snapshot, |bytes| sink.put(bytes))?;
            if sink.position().checked_sub(start) != Some(length) { return Err(C1BpttFault::Image); }
        },
    }
    origin(sink, *evicted_origin)
}
fn needs(sink: &mut impl Sink, value: &C1BpttNeeds) -> Result<()> {
    let C1BpttNeeds { baseline_image_bytes, arena_bytes, state_box_bytes,
        retained_payload_reserve_bytes, baseline_heap_request, route_inline_bytes,
        additional_cell_slot_inline_bytes, bound_inline_bytes, checkpoint_storage_request,
        original_queue_slot_bytes, original_payload_storage_bytes } = value;
    for value in [*baseline_image_bytes, *arena_bytes, *state_box_bytes,
        *retained_payload_reserve_bytes, *baseline_heap_request, *route_inline_bytes,
        *additional_cell_slot_inline_bytes, *bound_inline_bytes, *checkpoint_storage_request,
        *original_queue_slot_bytes, *original_payload_storage_bytes] { word(sink, value)?; }
    Ok(())
}
fn ready(sink: &mut impl Sink, value: &ReadyWitness) -> Result<()> {
    let ReadyWitness { allocation: _, capacity, limit, head, len, initial: values,
        arena_pointer: _, arena_len, arena_capacity, baseline_bytes } = value;
    word(sink, *capacity)?; word(sink, *limit)?; optional_word(sink, *head)?; word(sink, *len)?;
    initial(sink, values)?;
    for value in [*arena_len, *arena_capacity, *baseline_bytes] { word(sink, value)?; }
    Ok(())
}
fn emit(route: &C1BpttRoute, value: &State, sink: &mut impl Sink) -> Result<()> {
    let State { owner: _, slot: _, queue_slot: _, allocation: _, capacity, limit,
        initial_head, expected_head, initial_len, expected_len, initial: values,
        expected, records, used, arena, baseline_bytes, retained_bytes,
        phase, completed_cycle, active_cycle, first_fault } = value;
    let C1BpttRoute { owner: _, slot: _, state: _, image, needs: request,
        route_state, ready: saved_ready, branch_ordinal } = route;
    if let Some(fault) = first_fault { return Err(*fault); }
    sink.put(b"C1BPC001")?; sink.put(&3u64.to_le_bytes())?;
    sink.put(&[1])?; // Accepted inspect_current proved the native Slot is Some.
    word(sink, *capacity)?; word(sink, *limit)?;
    optional_word(sink, *initial_head)?; optional_word(sink, *expected_head)?;
    word(sink, *initial_len)?; word(sink, *expected_len)?;
    initial(sink, values)?;
    for value in expected { origin(sink, *value)?; }
    for value in records {
        match value {
            None => sink.put(&[0])?,
            Some(value) => { sink.put(&[1])?; record(sink, value)?; },
        }
    }
    word(sink, *used)?; word(sink, arena.len())?; word(sink, arena.capacity())?; sink.put(arena)?;
    word(sink, *baseline_bytes)?; word(sink, *retained_bytes)?;
    sink.put(&[match phase {
        Phase::Ready => 1, Phase::Active => 2, Phase::Complete => 3,
        Phase::Prepared => 4, Phase::Restored => 5, Phase::Poisoned => 6,
    }])?;
    word(sink, *completed_cycle)?; word(sink, *active_cycle)?;
    sink.put(&[0])?; // Raw stored fault is None at this accepted boundary only.
    word(sink, image.len())?; word(sink, image.capacity())?; sink.put(image)?;
    needs(sink, request)?;
    sink.put(&[match route_state {
        RouteState::Usable => 1, RouteState::Consumed => 2, RouteState::Closed => 3,
    }])?;
    ready(sink, saved_ready)?; word(sink, *branch_ordinal)
}
fn identities(route: &C1BpttRoute, value: &State) -> C1BpttControlIdentities {
    C1BpttControlIdentities {
        route_owner: route.owner, route_slot: route.slot, route_state_address: route.state,
        state_owner: value.owner, state_slot: value.slot, state_queue_slot: value.queue_slot,
        state_allocation: value.allocation, image_pointer: route.image.as_ptr() as usize,
        arena_pointer: value.arena.as_ptr() as usize, ready_allocation: route.ready.allocation,
        ready_arena_pointer: route.ready.arena_pointer,
        initial: value.initial.map(|value| value.map(witness_pointers)),
        ready_initial: route.ready.initial.map(|value| value.map(witness_pointers)),
        appended: std::array::from_fn(|i| value.records[i].as_ref().map(|r| r.appended.pointers)),
        evicted: std::array::from_fn(|i| value.records[i].as_ref().and_then(|r|
            r.evicted.as_ref().map(|s| arrays(s).map(|a| a.as_ptr() as usize)))),
    }
}
impl C1BpttRoute {
    pub(in crate::cell) fn current_control_frame_bytes(&self, cell: &PolarRecurrentCell,
        boundary: C1CellReadBoundary, expected_ordinal: usize) -> Result<usize>
    {
        let state = self.inspect_current(cell, boundary, expected_ordinal)?;
        let mut count = Count { length: 0 }; emit(self, &state, &mut count)?;
        Ok(count.length)
    }
    pub(in crate::cell) fn current_control_frame<'out>(&self, cell: &PolarRecurrentCell,
        boundary: C1CellReadBoundary, expected_ordinal: usize, output: &'out mut [u8])
        -> Result<C1BpttControlFrame<'out>>
    {
        let state = self.inspect_current(cell, boundary, expected_ordinal)?;
        let mut count = Count { length: 0 }; emit(self, &state, &mut count)?;
        if output.len() != count.length { return Err(C1BpttFault::Image); }
        let identities = identities(self, &state);
        let end = {
            let mut slice = Slice { output: &mut *output, cursor: 0 }; emit(self, &state, &mut slice)?;
            slice.cursor
        };
        if end != output.len() { return Err(C1BpttFault::Image); }
        Ok(C1BpttControlFrame { bytes: output, identities })
    }
}
