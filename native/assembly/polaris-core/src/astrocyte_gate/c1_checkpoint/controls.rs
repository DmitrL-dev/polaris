//! Caller-owned observation of the saved Astro control graph and live metadata.
//! Pointer words describe this process only; neither lane grants replay authority.
use super::*;

const HEADER_BYTES: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1AstroControlSizes {
    pub(crate) bytes: usize,
    pub(crate) identity_words: usize,
}

pub(crate) struct C1AstroControlFrame<'out> {
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

pub(super) trait ControlSink {
    fn put(&mut self, bytes: &[u8]) -> Result<()>;
    fn identity(&mut self, pointer: usize) -> Result<()>;
}

struct Count { bytes: usize, identities: usize }
impl ControlSink for Count {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.bytes = add(self.bytes, bytes.len())?; Ok(())
    }
    fn identity(&mut self, _pointer: usize) -> Result<()> {
        self.identities = add(self.identities, 1)?; Ok(())
    }
}

struct Fill<'out> {
    bytes: &'out mut [u8], identities: &'out mut [usize],
    byte_cursor: usize, identity_cursor: usize,
}
impl ControlSink for Fill<'_> {
    fn put(&mut self, part: &[u8]) -> Result<()> {
        let end = add(self.byte_cursor, part.len())?;
        self.bytes.get_mut(self.byte_cursor..end).ok_or(C1AstroFault::Capacity)?
            .copy_from_slice(part);
        self.byte_cursor = end; Ok(())
    }
    fn identity(&mut self, pointer: usize) -> Result<()> {
        let slot = self.identities.get_mut(self.identity_cursor).ok_or(C1AstroFault::Capacity)?;
        *slot = pointer;
        self.identity_cursor = add(self.identity_cursor, 1)?; Ok(())
    }
}

pub(super) fn put_usize(sink: &mut impl ControlSink, value: usize) -> Result<()> {
    sink.put(&u64::try_from(value).map_err(|_| C1AstroFault::Overflow)?.to_le_bytes())
}
fn put_u64(sink: &mut impl ControlSink, value: u64) -> Result<()> {
    sink.put(&value.to_le_bytes())
}
pub(super) fn put_bool(sink: &mut impl ControlSink, value: bool) -> Result<()> {
    sink.put(&[u8::from(value)])
}
fn put_option_bool(sink: &mut impl ControlSink, value: Option<bool>) -> Result<()> {
    sink.put(&[match value { None => 0, Some(false) => 1, Some(true) => 2 }])
}
pub(super) fn put_option_usize(sink: &mut impl ControlSink, value: Option<usize>) -> Result<()> {
    match value {
        None => sink.put(&[0]),
        Some(value) => { sink.put(&[1])?; put_usize(sink, value) }
    }
}
pub(super) fn put_origin(sink: &mut impl ControlSink, value: Origin) -> Result<()> {
    match value {
        Origin::Initial(index) => { sink.put(&[0])?; put_usize(sink, index) },
        Origin::Appended(index) => { sink.put(&[1])?; put_usize(sink, index) },
    }
}
fn put_phase(sink: &mut impl ControlSink, value: Phase) -> Result<()> {
    let tag = match value {
        Phase::Ready => 0, Phase::Active => 1, Phase::Updating => 2,
        Phase::Pushed => 3, Phase::Growing => 4, Phase::Complete => 5,
        Phase::Prepared => 6, Phase::Restored => 7, Phase::Poisoned => 8,
    };
    sink.put(&[tag])
}
fn put_fault(sink: &mut impl ControlSink, value: Option<C1AstroFault>) -> Result<()> {
    let Some(value) = value else { return sink.put(&[0]); };
    let tag = match value {
        C1AstroFault::Platform => 0, C1AstroFault::Cycle => 1,
        C1AstroFault::Phase => 2, C1AstroFault::Owner => 3,
        C1AstroFault::Alias => 4, C1AstroFault::AlreadyArmed => 5,
        C1AstroFault::UnroutedWrite => 6, C1AstroFault::Presence => 7,
        C1AstroFault::Width => 8, C1AstroFault::Capacity => 9,
        C1AstroFault::Pointer => 10, C1AstroFault::Image => 11,
        C1AstroFault::Record => 12, C1AstroFault::Order => 13,
        C1AstroFault::Overflow => 14, C1AstroFault::Grant => 15,
        C1AstroFault::Allocation => 16, C1AstroFault::ArrayLayout => 17,
        C1AstroFault::InterruptedWrite => 18,
        C1AstroFault::AbandonedRestore => 19,
        C1AstroFault::InterruptedCommit => 20,
        C1AstroFault::InterruptedRearm => 21,
    };
    sink.put(&[1, tag])
}

pub(super) fn put_vec<T, S, F>(sink: &mut S, value: &Vec<T>, mut element: F) -> Result<()>
where S: ControlSink, F: FnMut(&mut S, &T) -> Result<()>
{
    put_usize(sink, value.len())?; put_usize(sink, value.capacity())?;
    sink.identity(value.as_ptr() as usize)?;
    for item in value { element(sink, item)?; }
    Ok(())
}

pub(super) fn put_witness(sink: &mut impl ControlSink, witness: Witness) -> Result<()> {
    let Witness { pointer, start, end, storage } = witness;
    sink.identity(pointer)?;
    put_usize(sink, start)?; put_usize(sink, end)?; put_usize(sink, storage)
}
pub(super) fn put_optional_witness(sink: &mut impl ControlSink, value: Option<Witness>) -> Result<()> {
    match value { None => sink.put(&[0]), Some(w) => { sink.put(&[1])?; put_witness(sink, w) } }
}
pub(super) fn put_needs(sink: &mut impl ControlSink, needs: &C1AstroNeeds) -> Result<()> {
    let C1AstroNeeds { image_bytes, arena_bytes, scratch_shadow_bytes,
        current_frame_buffer_bytes, typed_vectors_bytes, witness_vectors_bytes,
        retained_payload_reserve, heap_request, checkpoint_request,
        bound_inline_bytes, original_queue_slots_bytes, original_payload_bytes,
        native_suffix_array_storage_bound } = *needs;
    for value in [image_bytes, arena_bytes, scratch_shadow_bytes,
        current_frame_buffer_bytes, typed_vectors_bytes, witness_vectors_bytes,
        retained_payload_reserve, heap_request, checkpoint_request,
        bound_inline_bytes, original_queue_slots_bytes, original_payload_bytes,
        native_suffix_array_storage_bound] { put_usize(sink, value)?; }
    Ok(())
}
fn put_scalars(sink: &mut impl ControlSink, scalars: Scalars) -> Result<()> {
    let Scalars { floats: [a, b, c], sizes: [window, minimum], stats: [growth, pairs] } = scalars;
    for bits in [a, b, c] { sink.put(&bits.to_le_bytes())?; }
    put_usize(sink, window)?; put_usize(sink, minimum)?;
    put_u64(sink, growth)?; put_u64(sink, pairs)
}
fn put_bitmap(sink: &mut impl ControlSink, bitmap: &Vec<bool>) -> Result<()> {
    put_vec(sink, bitmap, |sink, bit| put_bool(sink, *bit))
}
fn put_record(sink: &mut impl ControlSink, record: &Record) -> Result<()> {
    let Record { before_len, appended, evicted_origin, evicted } = record;
    put_usize(sink, *before_len)?; put_witness(sink, *appended)?;
    match evicted_origin {
        None => sink.put(&[0])?,
        Some(origin) => { sink.put(&[1])?; put_origin(sink, *origin)?; }
    }
    match evicted {
        None => sink.put(&[0]),
        Some(bitmap) => { sink.put(&[1])?; put_bitmap(sink, bitmap) }
    }
}
fn put_baseline(sink: &mut impl ControlSink, baseline: &AstroBaseline) -> Result<()> {
    let AstroBaseline { owner, anchor, calcium_ptr, counts_ptr,
        calcium_cap, counts_cap, calcium, counts, scalars, queue_buffer,
        queue_cap, initial_head, expected_head, initial, expected, inverse,
        records, used, pending } = baseline;
    sink.identity(*owner)?; sink.identity(Arc::as_ptr(anchor) as usize)?;
    put_usize(sink, Arc::strong_count(anchor))?; put_usize(sink, Arc::weak_count(anchor))?;
    sink.identity(*calcium_ptr)?; sink.identity(*counts_ptr)?;
    put_usize(sink, *calcium_cap)?; put_usize(sink, *counts_cap)?;
    put_vec(sink, calcium, |sink, bits| sink.put(&bits.to_le_bytes()))?;
    put_vec(sink, counts, |sink, value| put_usize(sink, *value))?;
    put_scalars(sink, *scalars)?;
    sink.identity(*queue_buffer)?; put_usize(sink, *queue_cap)?;
    put_option_usize(sink, *initial_head)?; put_option_usize(sink, *expected_head)?;
    put_vec(sink, initial, |sink, witness| put_witness(sink, *witness))?;
    put_vec(sink, expected, |sink, origin| put_origin(sink, *origin))?;
    put_vec(sink, inverse, |sink, origin| put_origin(sink, *origin))?;
    for record in [&records[0], &records[1]] {
        match record {
            None => sink.put(&[0])?,
            Some(record) => { sink.put(&[1])?; put_record(sink, record)?; }
        }
    }
    put_usize(sink, *used)?;
    match pending {
        None => sink.put(&[0]),
        Some(record) => { sink.put(&[1])?; put_record(sink, record) }
    }
}

fn put_array(sink: &mut impl ControlSink, value: &Array1<f32>) -> Result<()> {
    emit_array(value, |part| sink.put(part))
}
fn put_saved_last(sink: &mut impl ControlSink,
    retained: &Option<Option<Array1<f32>>>) -> Result<()>
{
    match retained {
        None => sink.put(&[0]),
        Some(None) => sink.put(&[1]),
        Some(Some(value)) => {
            sink.put(&[2])?; sink.identity(value.as_ptr() as usize)?;
            put_array(sink, value)
        }
    }
}

fn put_live(sink: &mut impl ControlSink, gate: &Option<AstrocyteGate>,
    last: &Option<Array1<f32>>) -> Result<()>
{
    sink.identity(gate as *const _ as usize)?;
    sink.identity(last as *const _ as usize)?;
    match gate {
        None => sink.put(&[0])?,
        Some(g) => {
            sink.put(&[1])?; sink.identity(g as *const AstrocyteGate as usize)?;
            let AstrocyteGate { calcium, ap_counts, ap_history, ca_decay,
                ap_threshold, ap_window, ap_min_count, ca_permission,
                total_growth_cycles, total_pair_updates, c1_owner } = g;
            let C1AstroOwner { identity, armed } = c1_owner;
            sink.identity(Arc::as_ptr(identity) as usize)?;
            put_usize(sink, Arc::strong_count(identity))?;
            put_usize(sink, Arc::weak_count(identity))?; put_bool(sink, *armed)?;
            for (len, cap, ptr) in [(calcium.len(), calcium.capacity(), calcium.as_ptr() as usize),
                (ap_counts.len(), ap_counts.capacity(), ap_counts.as_ptr() as usize)] {
                put_usize(sink, len)?; put_usize(sink, cap)?; sink.identity(ptr)?;
            }
            put_usize(sink, ap_history.len())?; put_usize(sink, ap_history.capacity())?;
            sink.identity(buffer(ap_history))?; put_option_usize(sink, head(ap_history)?)?;
            for bitmap in ap_history {
                put_usize(sink, bitmap.len())?; put_usize(sink, bitmap.capacity())?;
                sink.identity(bitmap.as_ptr() as usize)?;
            }
            put_scalars(sink, Scalars {
                floats: [ca_decay.to_bits(), ap_threshold.to_bits(), ca_permission.to_bits()],
                sizes: [*ap_window, *ap_min_count],
                stats: [*total_growth_cycles, *total_pair_updates],
            })?;
        }
    }
    match last {
        None => sink.put(&[0]),
        Some(value) => { sink.put(&[1])?; sink.identity(value.as_ptr() as usize)?; put_array(sink, value) }
    }
}

fn emit_graph(s: &C1AstroPairCheckpoint, gate: &Option<AstrocyteGate>,
    last: &Option<Array1<f32>>, sink: &mut impl ControlSink) -> Result<()>
{
    let C1AstroPairCheckpoint { slots, astro, image, arena, needs,
        scratch_shadow, ready, original_last, current_last, retained_last,
        last_writes, phase, completed, active, awake, wrote_this_cycle,
        updated_this_cycle, grew_this_cycle, first_fault, branch_ordinal } = s;
    for slot in slots { sink.identity(*slot)?; }
    match astro {
        None => sink.put(&[0])?,
        Some(baseline) => { sink.put(&[1])?; put_baseline(sink, baseline)?; }
    }
    put_vec(sink, image, |sink, byte| sink.put(&[*byte]))?;
    put_vec(sink, arena, |sink, byte| sink.put(&[*byte]))?;
    put_needs(sink, needs)?;
    put_vec(sink, scratch_shadow, |sink, byte| sink.put(&[*byte]))?;
    ready.emit_control(sink)?;
    put_optional_witness(sink, *original_last)?;
    put_optional_witness(sink, *current_last)?;
    put_saved_last(sink, retained_last)?;
    put_usize(sink, *last_writes)?; put_phase(sink, *phase)?;
    put_usize(sink, *completed)?; put_usize(sink, *active)?;
    put_option_bool(sink, *awake)?;
    for flag in [*wrote_this_cycle, *updated_this_cycle, *grew_this_cycle] {
        put_bool(sink, flag)?;
    }
    put_fault(sink, *first_fault)?; put_usize(sink, *branch_ordinal)?;
    put_live(sink, gate, last)
}

fn layout(payload: usize, identity_words: usize) -> Result<C1AstroControlSizes> {
    let bytes = add(HEADER_BYTES, payload)?;
    let total = add(bytes, mul(identity_words, size_of::<usize>())?)?;
    if total > IMAGE_LIMIT { return Err(C1AstroFault::Grant); }
    Ok(C1AstroControlSizes { bytes, identity_words })
}
fn header_words(cycle: usize, expected_branch: usize,
    sizes: C1AstroControlSizes) -> Result<[u64; 5]>
{
    Ok([7, u64::try_from(cycle).map_err(|_| C1AstroFault::Overflow)?,
        u64::try_from(expected_branch).map_err(|_| C1AstroFault::Overflow)?,
        u64::try_from(sizes.bytes).map_err(|_| C1AstroFault::Overflow)?,
        u64::try_from(sizes.identity_words).map_err(|_| C1AstroFault::Overflow)?])
}
fn preflight(s: &C1AstroPairCheckpoint, gate: &Option<AstrocyteGate>,
    last: &Option<Array1<f32>>, cycle: usize, expected_branch: usize)
    -> Result<C1AstroControlSizes>
{
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1AstroFault::Platform);
    }
    if !matches!((s.phase, s.completed, s.active, cycle),
        (Phase::Ready, 93, 0, 93) | (Phase::Ready, 94, 0, 94) |
        (Phase::Complete, 95, 0, 95) | (Phase::Restored, 95, 0, 93)) {
        return Err(C1AstroFault::Cycle);
    }
    if expected_branch >= MAX_BRANCHES || s.branch_ordinal != expected_branch {
        return Err(C1AstroFault::Order);
    }
    s.validate(gate, last)?;
    if cycle == 93 {
        if s.phase == Phase::Ready { s.verify_ready_c93(gate, last, cycle, expected_branch)?; }
        else { s.verify_restored_c93(gate, last, cycle, expected_branch)?; }
    }
    let mut count = Count { bytes: 0, identities: 0 };
    emit_graph(s, gate, last, &mut count)?;
    let sizes = layout(count.bytes, count.identities)?;
    header_words(cycle, expected_branch, sizes)?;
    Ok(sizes)
}

impl C1AstroPairCheckpoint {
    pub(crate) fn current_control_sizes(&mut self, gate: &Option<AstrocyteGate>,
        last: &Option<Array1<f32>>, cycle: usize, expected_branch: usize)
        -> Result<C1AstroControlSizes>
    {
        self.guarded(|s| preflight(s, gate, last, cycle, expected_branch))
    }

    pub(crate) fn current_control_frame<'out>(&mut self, gate: &Option<AstrocyteGate>,
        last: &Option<Array1<f32>>, cycle: usize, expected_branch: usize,
        output: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AstroControlFrame<'out>>
    {
        self.guarded(|s| {
            let sizes = preflight(s, gate, last, cycle, expected_branch)?;
            if output.len() != sizes.bytes || identities.len() != sizes.identity_words {
                return Err(C1AstroFault::Capacity);
            }
            let words = header_words(cycle, expected_branch, sizes)?;
            let mut fill = Fill { bytes: &mut output[HEADER_BYTES..], identities: &mut *identities,
                byte_cursor: 0, identity_cursor: 0 };
            emit_graph(s, gate, last, &mut fill)?;
            if fill.byte_cursor != fill.bytes.len() || fill.identity_cursor != fill.identities.len() {
                return Err(C1AstroFault::Capacity);
            }
            drop(fill);
            output[..8].copy_from_slice(b"C1AGC001");
            for (index, value) in words.iter().enumerate() {
                let start = 8 + 8 * index;
                output[start..start + 8].copy_from_slice(&value.to_le_bytes());
            }
            Ok(C1AstroControlFrame { bytes: output, identities })
        })
    }
}

#[cfg(test)]
mod tests;
