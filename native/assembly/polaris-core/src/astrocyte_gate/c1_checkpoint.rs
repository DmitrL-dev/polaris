//! Source proposal for the paired C93 AstrocyteGate / last_awake_h leaf.
//! Not compiled, not a whole-state controller, and not permission to run C1.
//! The original owners stay in place. Evictions and the first overwritten
//! last-awake array retain ownership; wire bytes cannot manufacture owners.

use super::AstrocyteGate;
use ndarray::Array1;
use std::collections::VecDeque;
use std::mem::size_of;
use std::sync::Arc;

mod ready;
use ready::ReadyControl;
mod controls;
pub(crate) use controls::{C1AstroControlFrame, C1AstroControlSizes};

const WIDTH: usize = 1024;
const PUSHES: usize = 2;
const MAX_BRANCHES: usize = 8;
const BITMAP_IMAGE_MAX: usize = 16 + WIDTH;
const ARRAY_IMAGE_MAX: usize = 49 + 4 * WIDTH;
const IMAGE_LIMIT: usize = 200_000_000;
const HEAP_LIMIT: usize = 500_000_000;
type Result<T> = std::result::Result<T, C1AstroFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1AstroFault {
    Platform, Cycle, Phase, Owner, Alias, AlreadyArmed, UnroutedWrite,
    Presence, Width, Capacity, Pointer, Image, Record, Order, Overflow,
    Grant, Allocation, ArrayLayout, InterruptedWrite, AbandonedRestore,
    InterruptedCommit, InterruptedRearm,
}

/// Clone/serde of native state cannot transfer replay authority. The retained
/// anchor keeps the original allocation alive, preventing address reuse here.
#[derive(Debug)]
pub(super) struct C1AstroOwner { identity: Arc<()>, armed: bool }
impl Default for C1AstroOwner {
    fn default() -> Self { Self { identity: Arc::new(()), armed: false } }
}
impl Clone for C1AstroOwner { fn clone(&self) -> Self { Self::default() } }
impl C1AstroOwner {
    pub(super) fn is_armed(&self) -> bool { self.armed }
    pub(super) fn reject_unrouted(&self) -> Result<()> {
        if self.armed { Err(C1AstroFault::UnroutedWrite) } else { Ok(()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Ready, Active, Updating, Pushed, Growing, Complete, Prepared, Restored, Poisoned }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin { Initial(usize), Appended(usize) }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Witness { pointer: usize, start: usize, end: usize, storage: usize }
struct Record {
    before_len: usize, appended: Witness, evicted_origin: Option<Origin>,
    evicted: Option<Vec<bool>>,
}
#[derive(Clone, Copy)]
struct Scalars { floats: [u32; 3], sizes: [usize; 2], stats: [u64; 2] }
impl Scalars {
    fn read(g: &AstrocyteGate) -> Self {
        Self { floats: [g.ca_decay.to_bits(), g.ap_threshold.to_bits(), g.ca_permission.to_bits()],
            sizes: [g.ap_window, g.ap_min_count], stats: [g.total_growth_cycles, g.total_pair_updates] }
    }
    fn write(self, g: &mut AstrocyteGate) {
        g.ca_decay = f32::from_bits(self.floats[0]); g.ap_threshold = f32::from_bits(self.floats[1]);
        g.ca_permission = f32::from_bits(self.floats[2]);
        g.ap_window = self.sizes[0]; g.ap_min_count = self.sizes[1];
        g.total_growth_cycles = self.stats[0]; g.total_pair_updates = self.stats[1];
    }
}
struct AstroBaseline {
    owner: usize, anchor: Arc<()>, calcium_ptr: usize, counts_ptr: usize,
    calcium_cap: usize, counts_cap: usize, calcium: Vec<u32>, counts: Vec<usize>,
    scalars: Scalars, queue_buffer: usize, queue_cap: usize,
    initial_head: Option<usize>, expected_head: Option<usize>,
    initial: Vec<Witness>, expected: Vec<Origin>, inverse: Vec<Origin>,
    records: [Option<Record>; PUSHES], used: usize, pending: Option<Record>,
}

/// Explicit requests in bytes. These are not measured RSS, allocator overhead,
/// the native organism, transient stack, or the other checkpoint components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1AstroNeeds {
    pub(crate) image_bytes: usize,
    pub(crate) arena_bytes: usize,
    pub(crate) scratch_shadow_bytes: usize,
    // Reserved caller-owned export storage; it is not inside the checkpoint.
    pub(crate) current_frame_buffer_bytes: usize,
    pub(crate) typed_vectors_bytes: usize,
    pub(crate) witness_vectors_bytes: usize,
    pub(crate) retained_payload_reserve: usize,
    pub(crate) heap_request: usize,
    pub(crate) checkpoint_request: usize,
    pub(crate) bound_inline_bytes: usize,
    pub(crate) original_queue_slots_bytes: usize,
    pub(crate) original_payload_bytes: usize,
    pub(crate) native_suffix_array_storage_bound: usize,
}

/// Addressed leaf with bounded reuse after successful restore; no Clone/serde.
/// The eight-branch bound is per checkpoint, not global source-start authority.
/// An absent gate has no native armed anchor; external ownership stays required.
/// The caller must exclusively retain both original Option slots throughout.
pub(crate) struct C1AstroPairCheckpoint {
    slots: [usize; 2], astro: Option<AstroBaseline>,
    image: Vec<u8>, arena: Vec<u8>, needs: C1AstroNeeds,
    scratch_shadow: Vec<u8>, ready: ReadyControl,
    original_last: Option<Witness>, current_last: Option<Witness>,
    // None = no overwrite; Some(None) = the original value really was None.
    retained_last: Option<Option<Array1<f32>>>, last_writes: usize,
    phase: Phase, completed: usize, active: usize, awake: Option<bool>,
    wrote_this_cycle: bool, updated_this_cycle: bool, grew_this_cycle: bool,
    first_fault: Option<C1AstroFault>,
    branch_ordinal: usize,
}
pub(crate) struct C1BoundAstroRestore<'a> {
    checkpoint: &'a mut C1AstroPairCheckpoint,
    gate: &'a mut Option<AstrocyteGate>, last: &'a mut Option<Array1<f32>>,
    committing: bool, committed: bool,
}

fn add(a: usize, b: usize) -> Result<usize> { a.checked_add(b).ok_or(C1AstroFault::Overflow) }
fn mul(a: usize, b: usize) -> Result<usize> { a.checked_mul(b).ok_or(C1AstroFault::Overflow) }
fn vector<T>(capacity: usize) -> Result<Vec<T>> {
    let mut v = Vec::new(); v.try_reserve_exact(capacity).map_err(|_| C1AstroFault::Allocation)?;
    if v.capacity() != capacity { return Err(C1AstroFault::Capacity); } Ok(v)
}
fn bytes(length: usize) -> Result<Vec<u8>> { let mut v = vector(length)?; v.resize(length, 0); Ok(v) }
fn slot_ids(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> [usize; 2] {
    [gate as *const _ as usize, last as *const _ as usize]
}
fn buffer(queue: &VecDeque<Vec<bool>>) -> usize {
    // Conditional on the pinned std slice_ranges implementation. This is NOT
    // a portable VecDeque guarantee. Native/toolchain qualification stays open.
    queue.as_slices().1.as_ptr() as usize
}
fn head(queue: &VecDeque<Vec<bool>>) -> Result<Option<usize>> {
    if queue.is_empty() { return Ok(None); }
    let offset = (queue.as_slices().0.as_ptr() as usize).checked_sub(buffer(queue))
        .ok_or(C1AstroFault::Pointer)?;
    let unit = size_of::<Vec<bool>>();
    if unit == 0 || offset % unit != 0 || offset / unit >= queue.capacity() {
        return Err(C1AstroFault::Pointer);
    }
    Ok(Some(offset / unit))
}
fn room(mut len: usize, cap: usize, window: usize) -> Result<()> {
    // Also admits len > window. Native update evicts one entry, not all excess.
    for _ in 0..PUSHES {
        if len >= cap { return Err(C1AstroFault::Capacity); }
        len = add(len, 1)?; if len > window { len -= 1; }
    } Ok(())
}
fn emit_bitmap(value: &Vec<bool>, mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    put(&(value.len() as u64).to_le_bytes())?; put(&(value.capacity() as u64).to_le_bytes())?;
    for bit in value { put(&[u8::from(*bit)])?; } Ok(())
}
fn emit_array(value: &Array1<f32>, mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    let layout = value.c1_storage_layout().map_err(|_| C1AstroFault::ArrayLayout)?;
    put(&[1])?; put(&(value.shape()[0] as u64).to_le_bytes())?;
    put(&(value.strides()[0] as i64).to_le_bytes())?;
    for n in [layout.backing_len, layout.capacity, layout.logical_offset, value.len()] {
        put(&(n as u64).to_le_bytes())?;
    }
    for x in value { put(&x.to_bits().to_le_bytes())?; } Ok(())
}
fn emit_pair(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>,
    mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()>
{
    put(b"C1AGP001")?; put(&1u16.to_le_bytes())?; put(&64u16.to_le_bytes())?;
    put(&93u64.to_le_bytes())?;
    emit_pair_values(gate, last, put)
}
fn emit_live_frame(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>, cycle: usize,
    mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()>
{
    put(b"C1AGF001")?; put(&1u16.to_le_bytes())?; put(&64u16.to_le_bytes())?;
    put(&(cycle as u64).to_le_bytes())?;
    emit_pair_values(gate, last, put)
}
fn emit_pair_values(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>,
    mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()>
{
    put(&[u8::from(gate.is_some())])?;
    if let Some(g) = gate {
        put(&(g.calcium.len() as u64).to_le_bytes())?; put(&(g.calcium.capacity() as u64).to_le_bytes())?;
        for x in &g.calcium { put(&x.to_bits().to_le_bytes())?; }
        put(&(g.ap_counts.len() as u64).to_le_bytes())?; put(&(g.ap_counts.capacity() as u64).to_le_bytes())?;
        for x in &g.ap_counts { put(&(*x as u64).to_le_bytes())?; }
        put(&(g.ap_history.len() as u64).to_le_bytes())?; put(&(g.ap_history.capacity() as u64).to_le_bytes())?;
        for bitmap in &g.ap_history { emit_bitmap(bitmap, &mut put)?; }
        let s = Scalars::read(g);
        for x in s.floats { put(&x.to_le_bytes())?; }
        for x in s.sizes { put(&(x as u64).to_le_bytes())?; }
        for x in s.stats { put(&x.to_le_bytes())?; }
    }
    put(&[u8::from(last.is_some())])?;
    if let Some(value) = last { emit_array(value, &mut put)?; } Ok(())
}
fn write_image(arena: &mut [u8], start: usize,
    emit: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>) -> Result<usize>
{
    let mut cursor = start;
    emit(&mut |part| {
        let next = add(cursor, part.len())?;
        arena.get_mut(cursor..next).ok_or(C1AstroFault::Image)?.copy_from_slice(part);
        cursor = next; Ok(())
    })?; Ok(cursor)
}
fn check_image(arena: &[u8], witness: Witness,
    emit: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>) -> Result<()>
{
    let mut cursor = witness.start;
    emit(&mut |part| {
        let next = add(cursor, part.len())?;
        if arena.get(cursor..next) != Some(part) { return Err(C1AstroFault::Image); }
        cursor = next; Ok(())
    })?;
    if cursor != witness.end { return Err(C1AstroFault::Image); } Ok(())
}
fn bitmap_witness(value: &Vec<bool>, arena: &mut [u8], start: usize) -> Result<Witness> {
    let end = write_image(arena, start, |put| emit_bitmap(value, put))?;
    Ok(Witness { pointer: value.as_ptr() as usize, start, end, storage: mul(value.capacity(), size_of::<bool>())? })
}
fn array_witness(value: &Array1<f32>, arena: &mut [u8], start: usize) -> Result<Witness> {
    let layout = value.c1_storage_layout().map_err(|_| C1AstroFault::ArrayLayout)?;
    let end = write_image(arena, start, |put| emit_array(value, put))?;
    Ok(Witness { pointer: value.as_ptr() as usize, start, end, storage: layout.storage_bytes })
}
fn check_bitmap(value: &Vec<bool>, witness: Witness, arena: &[u8]) -> Result<()> {
    if witness.pointer != value.as_ptr() as usize || witness.storage != mul(value.capacity(), size_of::<bool>())? {
        return Err(C1AstroFault::Pointer);
    }
    check_image(arena, witness, |put| emit_bitmap(value, put))
}
fn check_last(value: &Option<Array1<f32>>, witness: Option<Witness>, arena: &[u8]) -> Result<()> {
    match (value, witness) {
        (None, None) => Ok(()),
        (Some(value), Some(w)) => {
            let layout = value.c1_storage_layout().map_err(|_| C1AstroFault::ArrayLayout)?;
            if w.pointer != value.as_ptr() as usize || w.storage != layout.storage_bytes { return Err(C1AstroFault::Pointer); }
            check_image(arena, w, |put| emit_array(value, put))
        },
        _ => Err(C1AstroFault::Presence),
    }
}

pub(crate) fn checkpoint_needs(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Result<C1AstroNeeds> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) { return Err(C1AstroFault::Platform); }
    let mut image_bytes = 0;
    emit_pair(gate, last, |part| { image_bytes = add(image_bytes, part.len())?; Ok(()) })?;
    let mut typed_vectors_bytes = 0; let mut witness_vectors_bytes = 0;
    let mut retained_payload_reserve = 0; let mut original_queue_slots_bytes = 0; let mut original_payload_bytes = 0;
    if let Some(g) = gate {
        if g.calcium.len() > WIDTH || g.ap_counts.len() > WIDTH { return Err(C1AstroFault::Width); }
        if g.c1_owner.armed { return Err(C1AstroFault::AlreadyArmed); }
        if Arc::strong_count(&g.c1_owner.identity) != 1 || Arc::weak_count(&g.c1_owner.identity) != 0 { return Err(C1AstroFault::Alias); }
        room(g.ap_history.len(), g.ap_history.capacity(), g.ap_window)?; head(&g.ap_history)?;
        typed_vectors_bytes = add(mul(g.calcium.len(), 4)?, mul(g.ap_counts.len(), size_of::<usize>())?)?;
        witness_vectors_bytes = add(mul(g.ap_history.len(), size_of::<Witness>())?,
            mul(mul(add(g.ap_history.len(), PUSHES)?, 2)?, size_of::<Origin>())?)?;
        original_queue_slots_bytes = mul(g.ap_history.capacity(), size_of::<Vec<bool>>())?;
        original_payload_bytes = add(mul(g.calcium.capacity(), 4)?, mul(g.ap_counts.capacity(), size_of::<usize>())?)?;
        for (i, bitmap) in g.ap_history.iter().enumerate() {
            if bitmap.len() > WIDTH { return Err(C1AstroFault::Width); }
            let storage = mul(bitmap.capacity(), size_of::<bool>())?;
            original_payload_bytes = add(original_payload_bytes, storage)?;
            if i < PUSHES { retained_payload_reserve = add(retained_payload_reserve, storage)?; }
        }
        // Window zero can evict a newly appended entry in each cycle.
        retained_payload_reserve = add(retained_payload_reserve, mul(PUSHES * WIDTH, size_of::<bool>())?)?;
    }
    if let Some(value) = last {
        if value.len() > WIDTH { return Err(C1AstroFault::Width); }
        let storage = value.c1_storage_layout().map_err(|_| C1AstroFault::ArrayLayout)?.storage_bytes;
        original_payload_bytes = add(original_payload_bytes, storage)?;
        retained_payload_reserve = add(retained_payload_reserve, storage)?;
    }
    let arena_bytes = add(image_bytes, PUSHES * (BITMAP_IMAGE_MAX + ARRAY_IMAGE_MAX))?;
    let scratch_shadow_bytes = PUSHES * (BITMAP_IMAGE_MAX + ARRAY_IMAGE_MAX);
    let current_frame_buffer_bytes = add(image_bytes, add(mul(PUSHES, BITMAP_IMAGE_MAX)?, ARRAY_IMAGE_MAX)?)?;
    // Keep the external output reservation in the peak request. It must not
    // disappear merely because successful observation no longer writes self.
    let heap_request = add(add(add(add(add(image_bytes, arena_bytes)?, add(typed_vectors_bytes, witness_vectors_bytes)?)?, retained_payload_reserve)?, current_frame_buffer_bytes)?, scratch_shadow_bytes)?;
    let checkpoint_request = add(heap_request, size_of::<C1AstroPairCheckpoint>())?;
    if checkpoint_request > IMAGE_LIMIT || heap_request > HEAP_LIMIT { return Err(C1AstroFault::Grant); }
    Ok(C1AstroNeeds { image_bytes, arena_bytes, scratch_shadow_bytes, current_frame_buffer_bytes, typed_vectors_bytes, witness_vectors_bytes,
        retained_payload_reserve, heap_request, checkpoint_request,
        bound_inline_bytes: size_of::<C1BoundAstroRestore<'static>>(), original_queue_slots_bytes,
        original_payload_bytes, native_suffix_array_storage_bound: WIDTH * 4 })
}

impl AstroBaseline {
    fn check_saved_values(&self, image: &[u8], arena: &[u8]) -> Result<()> {
        let mut cursor = 21usize;
        let mut put = |part: &[u8]| -> Result<()> {
            let next = add(cursor, part.len())?;
            if image.get(cursor..next) != Some(part) { return Err(C1AstroFault::Image); }
            cursor = next; Ok(())
        };
        for n in [self.calcium.len(), self.calcium_cap] { put(&(n as u64).to_le_bytes())?; }
        for x in &self.calcium { put(&x.to_le_bytes())?; }
        for n in [self.counts.len(), self.counts_cap] { put(&(n as u64).to_le_bytes())?; }
        for x in &self.counts { put(&(*x as u64).to_le_bytes())?; }
        for n in [self.initial.len(), self.queue_cap] { put(&(n as u64).to_le_bytes())?; }
        for w in &self.initial { put(arena.get(w.start..w.end).ok_or(C1AstroFault::Image)?)?; }
        for x in self.scalars.floats { put(&x.to_le_bytes())?; }
        for x in self.scalars.sizes { put(&(x as u64).to_le_bytes())?; }
        for x in self.scalars.stats { put(&x.to_le_bytes())?; }
        // The next byte is the separately validated last-awake presence tag.
        if cursor >= image.len() { return Err(C1AstroFault::Image); } Ok(())
    }
    fn witness(&self, origin: Origin) -> Result<Witness> {
        match origin {
            Origin::Initial(i) => self.initial.get(i).copied().ok_or(C1AstroFault::Record),
            Origin::Appended(i) => self.records.get(i).and_then(Option::as_ref).map(|r| r.appended)
                .or_else(|| if i == self.used { self.pending.as_ref().map(|r| r.appended) } else { None })
                .ok_or(C1AstroFault::Record),
        }
    }
    fn check_owner(&self, g: &AstrocyteGate) -> Result<()> {
        if self.owner != g as *const _ as usize || !g.c1_owner.armed || !Arc::ptr_eq(&self.anchor, &g.c1_owner.identity) {
            return Err(C1AstroFault::Owner);
        }
        if Arc::strong_count(&self.anchor) != 2 || Arc::weak_count(&self.anchor) != 0 { return Err(C1AstroFault::Alias); }
        if g.calcium.as_ptr() as usize != self.calcium_ptr || g.ap_counts.as_ptr() as usize != self.counts_ptr
            || g.calcium.len() != self.calcium.len() || g.ap_counts.len() != self.counts.len()
            || g.calcium.capacity() != self.calcium_cap || g.ap_counts.capacity() != self.counts_cap {
            return Err(C1AstroFault::Pointer);
        }
        let current = Scalars::read(g);
        if current.floats != self.scalars.floats || current.sizes != self.scalars.sizes { return Err(C1AstroFault::Image); }
        Ok(())
    }
    fn check_queue(&self, g: &AstrocyteGate, arena: &[u8]) -> Result<()> {
        self.check_owner(g)?;
        if g.ap_history.capacity() != self.queue_cap || buffer(&g.ap_history) != self.queue_buffer { return Err(C1AstroFault::Pointer); }
        let observed = head(&g.ap_history)?;
        if observed.is_some() && observed != self.expected_head { return Err(C1AstroFault::Pointer); }
        if g.ap_history.len() != self.expected.len() { return Err(C1AstroFault::Record); }
        for (value, origin) in g.ap_history.iter().zip(&self.expected) { check_bitmap(value, self.witness(*origin)?, arena)?; }
        Ok(())
    }
    fn check_log(&self, arena: &[u8], retention_limit: usize) -> Result<()> {
        if self.used > PUSHES { return Err(C1AstroFault::Record); }
        let mut retained = 0;
        for record in self.records[..self.used].iter() {
            let record = record.as_ref().ok_or(C1AstroFault::Record)?;
            match (&record.evicted, record.evicted_origin) {
                (None, None) => {},
                (Some(value), Some(origin)) => {
                    let w = self.witness(origin)?; check_bitmap(value, w, arena)?; retained = add(retained, w.storage)?;
                },
                _ => return Err(C1AstroFault::Record),
            }
        }
        if retained > retention_limit { return Err(C1AstroFault::Grant); } Ok(())
    }
    fn check_inverse(&mut self) -> Result<()> {
        self.inverse.clear(); self.inverse.extend_from_slice(&self.expected);
        let mut current_head = self.expected_head;
        for i in (0..self.used).rev() {
            let record = self.records[i].as_ref().ok_or(C1AstroFault::Record)?;
            if let Some(origin) = record.evicted_origin {
                if self.inverse.len() >= self.queue_cap || self.inverse.len() >= self.inverse.capacity() { return Err(C1AstroFault::Capacity); }
                self.inverse.insert(0, origin);
                current_head = current_head.map(|h| if h == 0 { self.queue_cap - 1 } else { h - 1 });
            }
            if self.inverse.pop() != Some(Origin::Appended(i)) || self.inverse.len() != record.before_len { return Err(C1AstroFault::Record); }
        }
        if current_head != self.initial_head || self.inverse.len() != self.initial.len()
            || self.inverse.iter().enumerate().any(|(i, origin)| *origin != Origin::Initial(i)) { return Err(C1AstroFault::Record); }
        Ok(())
    }
}

impl C1AstroPairCheckpoint {
    pub(crate) fn capture_at_c93(gate: &mut Option<AstrocyteGate>, last: &Option<Array1<f32>>,
        cycle: usize, heap_grant: usize, checkpoint_grant: usize) -> Result<Self>
    {
        if cycle != 93 { return Err(C1AstroFault::Cycle); }
        let needs = checkpoint_needs(gate, last)?;
        if heap_grant > HEAP_LIMIT || checkpoint_grant > IMAGE_LIMIT || needs.heap_request > heap_grant
            || needs.checkpoint_request > checkpoint_grant { return Err(C1AstroFault::Grant); }
        let slots = slot_ids(gate, last); let mut image = bytes(needs.image_bytes)?;
        let end = write_image(&mut image, 0, |put| emit_pair(gate, last, put))?;
        if end != image.len() { return Err(C1AstroFault::Image); }
        let mut arena = bytes(needs.arena_bytes)?; arena[..image.len()].copy_from_slice(&image);
        let scratch_shadow = bytes(needs.scratch_shadow_bytes)?;
        let mut cursor = 21;
        let astro = if let Some(g) = gate.as_ref() {
            let mut calcium = vector(g.calcium.len())?; calcium.extend(g.calcium.iter().map(|x| x.to_bits()));
            let mut counts = vector(g.ap_counts.len())?; counts.extend_from_slice(&g.ap_counts);
            let mut initial = vector(g.ap_history.len())?;
            let mut expected = vector(add(g.ap_history.len(), PUSHES)?)?;
            let inverse = vector(add(g.ap_history.len(), PUSHES)?)?;
            cursor = add(cursor, add(48, add(mul(g.calcium.len(), 4)?, mul(g.ap_counts.len(), 8)?)?)?)?;
            for (i, value) in g.ap_history.iter().enumerate() {
                let w = bitmap_witness(value, &mut arena, cursor)?; cursor = w.end;
                initial.push(w); expected.push(Origin::Initial(i));
            }
            cursor = add(cursor, 44)?;
            let initial_head = head(&g.ap_history)?;
            Some(AstroBaseline { owner: g as *const _ as usize, anchor: Arc::clone(&g.c1_owner.identity),
                calcium_ptr: g.calcium.as_ptr() as usize, counts_ptr: g.ap_counts.as_ptr() as usize,
                calcium_cap: g.calcium.capacity(), counts_cap: g.ap_counts.capacity(), calcium, counts,
                scalars: Scalars::read(g), queue_buffer: buffer(&g.ap_history), queue_cap: g.ap_history.capacity(),
                initial_head, expected_head: initial_head, initial, expected, inverse,
                records: [None, None], used: 0, pending: None })
        } else { None };
        cursor = add(cursor, 1)?;
        let original_last = match last {
            Some(value) => { let w = array_witness(value, &mut arena, cursor)?; cursor = w.end; Some(w) },
            None => None,
        };
        if cursor != image.len() || arena.get(..cursor) != Some(image.as_slice()) { return Err(C1AstroFault::Image); }
        let ready = ReadyControl::capture(slots, needs, &image, &arena, &scratch_shadow, &astro, original_last);
        // Last capture write, after every local allocation/check. A later outer
        // component failure is terminal; dropping this object does not unarm.
        if let Some(g) = gate { g.c1_owner.armed = true; }
        Ok(Self { slots, astro, image, arena, needs, scratch_shadow, ready, original_last, current_last: original_last,
            retained_last: None, last_writes: 0, phase: Phase::Ready, completed: 93, active: 0,
            awake: None, wrote_this_cycle: false, updated_this_cycle: false, grew_this_cycle: false, first_fault: None,
            branch_ordinal: 0 })
    }
    pub(crate) fn needs(&self) -> C1AstroNeeds { self.needs }
    pub(crate) fn canonical_bytes(&self) -> &[u8] { &self.image }
    /// Inspect a completed inverse without changing its retired controls or
    /// scratch bytes. The enclosing common guard must latch any error. Equal
    /// declared values do not prove hidden storage or complete C93_ready state.
    pub(crate) fn verify_restored_c93(&self, gate: &Option<AstrocyteGate>,
        last: &Option<Array1<f32>>, cycle: usize, retired_branch: usize) -> Result<()>
    {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != Phase::Restored || self.completed != 95 || self.active != 0 || cycle != 93 {
            return Err(C1AstroFault::Cycle);
        }
        if self.branch_ordinal >= MAX_BRANCHES || self.branch_ordinal != retired_branch {
            return Err(C1AstroFault::Order);
        }
        // Reject spent records before validate can slice records[..used].
        let awake = self.awake.ok_or(C1AstroFault::Order)?;
        if self.retained_last.is_some() || self.last_writes > PUSHES { return Err(C1AstroFault::Record); }
        if self.wrote_this_cycle != awake || self.updated_this_cycle != (awake && gate.is_some()) {
            return Err(C1AstroFault::Order);
        }
        if let Some(a) = &self.astro {
            if a.used != 0 || a.pending.is_some() || a.records.iter().any(Option::is_some)
                || a.expected.len() != a.initial.len() || a.inverse.len() != a.initial.len()
                || a.expected.iter().enumerate().any(|(i, origin)| *origin != Origin::Initial(i))
                || a.inverse.iter().enumerate().any(|(i, origin)| *origin != Origin::Initial(i))
                || a.expected_head != a.initial_head { return Err(C1AstroFault::Record); }
        }
        for (buffer, length) in [(&self.image, self.needs.image_bytes), (&self.arena, self.needs.arena_bytes),
            (&self.scratch_shadow, self.needs.scratch_shadow_bytes)] {
            if buffer.len() != length || buffer.capacity() != length { return Err(C1AstroFault::Capacity); }
        }
        self.validate(gate, last)?;
        check_last(last, self.original_last, &self.arena)?;
        let baseline = Witness { pointer: 0, start: 0, end: self.image.len(), storage: 0 };
        check_image(&self.image, baseline, |put| emit_pair(gate, last, put))
    }

    /// Reuse only this restored leaf and its original owners. This is not a
    /// permit for the common Retained/controller or a reset of external costs.
    pub(crate) fn rearm_pair_only(&mut self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>,
        cycle: usize, next_branch: usize) -> Result<()>
    {
        self.guarded(|s| {
            s.verify_restored_c93(gate, last, cycle, s.branch_ordinal)?;
            let expected_branch = s.branch_ordinal.checked_add(1).ok_or(C1AstroFault::Overflow)?;
            if next_branch != expected_branch || next_branch >= MAX_BRANCHES { return Err(C1AstroFault::Order); }
            if s.scratch_shadow.iter().any(|byte| *byte != 0) { return Err(C1AstroFault::Image); }
            // Successful commit consumed the records and retired both scratch
            // copies. Do not clear a real first fault or rebase the witness.
            s.phase = Phase::Poisoned; s.first_fault = Some(C1AstroFault::InterruptedRearm);
            if let Some(a) = &mut s.astro {
                let captured_head = s.ready.captured_head()?;
                a.inverse.clear(); a.initial_head = captured_head; a.expected_head = captured_head;
            }
            s.completed = 93;
            s.last_writes = 0;
            s.awake = None;
            s.wrote_this_cycle = false;
            s.updated_this_cycle = false;
            s.grew_this_cycle = false;
            s.check_ready_values(gate, last)?;
            s.branch_ordinal = next_branch;
            s.first_fault = None;
            s.phase = Phase::Ready;
            Ok(())
        })
    }
    /// Current addressed values into reserved caller-owned output. Success
    /// does not mutate checkpoint controls; an error remains terminal. This
    /// does not export full C1State or classify the caller's buffer as observer-only.
    pub(crate) fn current_frame<'out>(&mut self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>,
        cycle: usize, output: &'out mut [u8]) -> Result<&'out [u8]>
    {
        let end = self.guarded(|s| {
            if !matches!((s.phase, s.completed, s.active, cycle),
                (Phase::Ready, 93, 0, 93) | (Phase::Ready, 94, 0, 94) |
                (Phase::Complete, 95, 0, 95) | (Phase::Restored, 95, 0, 93)) {
                return Err(C1AstroFault::Cycle);
            }
            s.validate(gate, last)?;
            if cycle == 93 {
                if s.phase == Phase::Ready { s.verify_ready_c93(gate, last, cycle, s.branch_ordinal)?; }
                else { s.verify_restored_c93(gate, last, cycle, s.branch_ordinal)?; }
                let baseline = Witness { pointer: 0, start: 0, end: s.image.len(), storage: 0 };
                check_image(&s.image, baseline, |put| emit_pair(gate, last, put))?;
            }
            if output.len() != s.needs.current_frame_buffer_bytes {
                return Err(C1AstroFault::Capacity);
            }
            let mut measured = 0;
            emit_live_frame(gate, last, cycle, |part| { measured = add(measured, part.len())?; Ok(()) })?;
            if measured > output.len() { return Err(C1AstroFault::Capacity); }
            write_image(output, 0, |put| emit_live_frame(gate, last, cycle, put))
        })?;
        Ok(&output[..end])
    }
    fn fail<T>(&mut self, fault: C1AstroFault) -> Result<T> {
        let first = *self.first_fault.get_or_insert(fault); self.phase = Phase::Poisoned; Err(first)
    }
    fn guarded<T>(&mut self, action: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        match action(self) { Ok(v) => Ok(v), Err(fault) => self.fail(fault) }
    }
    fn validate(&self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Result<()> {
        self.check_control_storage()?; self.check_scratch()?;
        if self.slots != slot_ids(gate, last) { return Err(C1AstroFault::Owner); }
        if self.arena.get(..self.image.len()) != Some(self.image.as_slice()) { return Err(C1AstroFault::Image); }
        let last_retained = if self.retained_last.is_some() { self.original_last.map_or(0, |w| w.storage) } else { 0 };
        let ring_retention = self.needs.retained_payload_reserve.checked_sub(last_retained).ok_or(C1AstroFault::Grant)?;
        match (&self.astro, gate) {
            (None, None) => {},
            (Some(saved), Some(g)) => {
                saved.check_saved_values(&self.image, &self.arena)?;
                saved.check_queue(g, &self.arena)?; saved.check_log(&self.arena, ring_retention)?;
            },
            _ => return Err(C1AstroFault::Presence),
        }
        check_last(last, self.current_last, &self.arena)?;
        if let Some(retained) = &self.retained_last { check_last(retained, self.original_last, &self.arena)?; }
        Ok(())
    }
    pub(crate) fn begin_cycle(&mut self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>, cycle: usize) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Ready || !(94..=95).contains(&cycle) || s.completed + 1 != cycle { return Err(C1AstroFault::Cycle); }
            if s.completed == 93 { s.verify_ready_c93(gate, last, 93, s.branch_ordinal)?; }
            s.validate(gate, last)?; s.active = cycle; s.awake = None; s.wrote_this_cycle = false;
            s.updated_this_cycle = false; s.grew_this_cycle = false; s.phase = Phase::Active; Ok(())
        })
    }
    /// Must receive the existing pre-tick predicate, not recompute sleep state.
    pub(crate) fn record_awake(&mut self, cycle: usize, awake: bool) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Active || s.active != cycle || s.awake.is_some() { return Err(C1AstroFault::Order); }
            s.awake = Some(awake); Ok(())
        })
    }
    /// Replaces exactly the existing post-Curie/pre-blend assignment. It must
    /// not also leave the native assignment in place. Only the first old value
    /// is retained, even if both suffix cycles are awake.
    pub(crate) fn write_last(&mut self, gate: &Option<AstrocyteGate>, last: &mut Option<Array1<f32>>,
        cycle: usize, h: &Array1<f32>) -> Result<()>
    {
        self.guarded(|s| {
            if s.phase != Phase::Active || s.active != cycle || s.awake != Some(true)
                || s.wrote_this_cycle || s.last_writes >= PUSHES { return Err(C1AstroFault::Order); }
            s.validate(gate, last)?;
            let layout = h.c1_storage_layout().map_err(|_| C1AstroFault::ArrayLayout)?;
            if h.len() > WIDTH || layout.storage_bytes > s.needs.native_suffix_array_storage_bound { return Err(C1AstroFault::Width); }
            s.phase = Phase::Poisoned; s.first_fault = Some(C1AstroFault::InterruptedWrite);
            let new_value = h.clone(); // exactly the native assignment's one clone
            let storage = new_value.c1_storage_layout().map_err(|_| C1AstroFault::ArrayLayout)?.storage_bytes;
            if storage > s.needs.native_suffix_array_storage_bound { return Err(C1AstroFault::Grant); }
            let start = add(s.image.len(), add(PUSHES * BITMAP_IMAGE_MAX, s.last_writes * ARRAY_IMAGE_MAX)?)?;
            let w = array_witness(&new_value, &mut s.arena, start)?;
            s.record_scratch(start, w.end, ARRAY_IMAGE_MAX)?;
            let old = std::mem::replace(last, Some(new_value));
            if s.retained_last.is_none() { s.retained_last = Some(old); } else { drop(old); }
            s.current_last = Some(w); s.last_writes += 1; s.wrote_this_cycle = true;
            s.validate(gate, last)?; s.first_fault = None; s.phase = Phase::Active; Ok(())
        })
    }
    pub(super) fn before_update(&mut self, g: &AstrocyteGate) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Active || s.awake != Some(true) || !s.wrote_this_cycle || s.updated_this_cycle { return Err(C1AstroFault::Order); }
            let a = s.astro.as_ref().ok_or(C1AstroFault::Presence)?;
            a.check_queue(g, &s.arena)?; a.check_log(&s.arena, s.needs.retained_payload_reserve)?;
            if a.used >= PUSHES || a.pending.is_some() || g.ap_history.len() >= g.ap_history.capacity() { return Err(C1AstroFault::Capacity); }
            s.phase = Phase::Updating; Ok(())
        })
    }
    pub(super) fn before_push(&mut self, g: &AstrocyteGate, value: &Vec<bool>) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Updating { return Err(C1AstroFault::Order); }
            s.check_control_storage()?; s.check_scratch()?;
            let a = s.astro.as_mut().ok_or(C1AstroFault::Presence)?; a.check_queue(g, &s.arena)?;
            if value.len() > WIDTH || value.capacity() > WIDTH || a.pending.is_some() { return Err(C1AstroFault::Width); }
            let start = add(s.image.len(), a.used * BITMAP_IMAGE_MAX)?;
            s.phase = Phase::Poisoned; s.first_fault = Some(C1AstroFault::InterruptedWrite);
            let appended = bitmap_witness(value, &mut s.arena, start)?;
            let before_len = a.expected.len();
            let evicted_origin = if add(before_len, 1)? > a.scalars.sizes[0] {
                Some(if before_len == 0 { Origin::Appended(a.used) } else { a.expected[0] })
            } else { None };
            a.pending = Some(Record { before_len, appended, evicted_origin, evicted: None });
            s.record_scratch(start, appended.end, BITMAP_IMAGE_MAX)?;
            s.first_fault = None; s.phase = Phase::Updating; Ok(())
        })
    }
    pub(super) fn after_push(&mut self, g: &AstrocyteGate) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Updating { return Err(C1AstroFault::Order); }
            let a = s.astro.as_mut().ok_or(C1AstroFault::Presence)?; a.check_owner(g)?;
            let record = a.pending.as_ref().ok_or(C1AstroFault::Record)?;
            if g.ap_history.capacity() != a.queue_cap || buffer(&g.ap_history) != a.queue_buffer
                || g.ap_history.len() != add(record.before_len, 1)? { return Err(C1AstroFault::Pointer); }
            let observed = head(&g.ap_history)?.ok_or(C1AstroFault::Pointer)?;
            if let Some(expected) = a.expected_head { if observed != expected { return Err(C1AstroFault::Pointer); } }
            else { a.initial_head = Some(observed); a.expected_head = Some(observed); }
            check_bitmap(g.ap_history.back().ok_or(C1AstroFault::Record)?, record.appended, &s.arena)?;
            s.phase = Phase::Pushed; Ok(())
        })
    }
    pub(super) fn after_pop(&mut self, g: &AstrocyteGate, evicted: Option<Vec<bool>>) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Pushed { return Err(C1AstroFault::Order); }
            let a = s.astro.as_mut().ok_or(C1AstroFault::Presence)?;
            let mut record = a.pending.take().ok_or(C1AstroFault::Record)?;
            if record.evicted_origin.is_some() != evicted.is_some() { return Err(C1AstroFault::Record); }
            a.expected.push(Origin::Appended(a.used));
            if record.evicted_origin.is_some() {
                if a.expected.remove(0) != record.evicted_origin.ok_or(C1AstroFault::Record)? { return Err(C1AstroFault::Record); }
                a.expected_head = a.expected_head.map(|h| (h + 1) % a.queue_cap);
            }
            record.evicted = evicted; a.records[a.used] = Some(record); a.used += 1;
            a.check_queue(g, &s.arena)?; a.check_log(&s.arena, s.needs.retained_payload_reserve)?;
            s.updated_this_cycle = true; s.phase = Phase::Active; Ok(())
        })
    }
    /// Only the existing post-tick DeepSleep/modulo-5 site may call this wrapper.
    /// Native myelin/cache writes must also be covered by the common Cell binder.
    pub(super) fn before_growth(&mut self, g: &AstrocyteGate) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Active || s.active != 95 || s.awake.is_none() || s.grew_this_cycle
                || (s.awake == Some(true) && !s.updated_this_cycle) { return Err(C1AstroFault::Order); }
            s.astro.as_ref().ok_or(C1AstroFault::Presence)?.check_queue(g, &s.arena)?;
            s.phase = Phase::Growing; Ok(())
        })
    }
    pub(super) fn after_growth(&mut self, g: &AstrocyteGate) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Growing { return Err(C1AstroFault::Order); }
            s.astro.as_ref().ok_or(C1AstroFault::Presence)?.check_queue(g, &s.arena)?;
            s.grew_this_cycle = true; s.phase = Phase::Active; Ok(())
        })
    }
    pub(crate) fn finish_cycle(&mut self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>, cycle: usize) -> Result<()> {
        self.guarded(|s| {
            if s.phase != Phase::Active || s.active != cycle { return Err(C1AstroFault::Order); }
            let awake = s.awake.ok_or(C1AstroFault::Order)?;
            if s.wrote_this_cycle != awake || s.updated_this_cycle != (awake && gate.is_some()) { return Err(C1AstroFault::Order); }
            s.validate(gate, last)?; s.completed = cycle; s.active = 0;
            s.phase = if cycle == 95 { Phase::Complete } else { Phase::Ready }; Ok(())
        })
    }
    /// All leaf checks, including symbolic reversal of the full origin sequence,
    /// precede payload mutation. Common binder checks must also finish first.
    pub(crate) fn prepare_restore<'a>(&'a mut self, gate: &'a mut Option<AstrocyteGate>,
        last: &'a mut Option<Array1<f32>>, cycle: usize, section: &[u8]) -> Result<C1BoundAstroRestore<'a>>
    {
        self.guarded(|s| {
            if s.phase != Phase::Complete || cycle != 95 || s.completed != 95 { return Err(C1AstroFault::Cycle); }
            if section != s.image.as_slice() { return Err(C1AstroFault::Image); }
            s.validate(gate, last)?;
            if (s.last_writes == 0) != s.retained_last.is_none() { return Err(C1AstroFault::Record); }
            if let Some(a) = s.astro.as_mut() { if a.pending.is_some() { return Err(C1AstroFault::Record); } a.check_inverse()?; }
            s.phase = Phase::Prepared; Ok(())
        })?;
        Ok(C1BoundAstroRestore { checkpoint: self, gate, last, committing: false, committed: false })
    }
}

impl C1BoundAstroRestore<'_> {
    pub(crate) fn commit_pair_only(mut self) -> Result<()> {
        self.committing = true;
        let s = &mut *self.checkpoint; s.phase = Phase::Poisoned; s.first_fault = Some(C1AstroFault::InterruptedCommit);
        if let (Some(a), Some(g)) = (s.astro.as_mut(), self.gate.as_mut()) {
            for i in (0..a.used).rev() {
                let record = a.records[i].take().ok_or(C1AstroFault::Record)?;
                // Exact inverse of native push-back, then optional pop-front.
                if let Some(value) = record.evicted { g.ap_history.push_front(value); }
                let appended = g.ap_history.pop_back().ok_or(C1AstroFault::Record)?;
                check_bitmap(&appended, record.appended, &s.arena)?; drop(appended);
            }
            a.expected.clear(); for i in 0..a.initial.len() { a.expected.push(Origin::Initial(i)); }
            a.expected_head = a.initial_head; a.used = 0;
            for (target, bits) in g.calcium.iter_mut().zip(&a.calcium) { *target = f32::from_bits(*bits); }
            g.ap_counts.copy_from_slice(&a.counts); a.scalars.write(g);
            a.check_queue(g, &s.arena)?;
        }
        if let Some(original) = s.retained_last.take() { *self.last = original; }
        s.current_last = s.original_last;
        s.validate(self.gate, self.last)?;
        let all = Witness { pointer: 0, start: 0, end: s.image.len(), storage: 0 };
        check_image(&s.image, all, |put| emit_pair(self.gate, self.last, put))?;
        s.retire_scratch()?;
        s.first_fault = None; s.phase = Phase::Restored; self.committed = true;
        // Owner stays armed. Only checked bounded leaf rearm may follow success;
        // the common Retained state and external first fault/spend stay separate.
        Ok(())
    }
}
impl Drop for C1BoundAstroRestore<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let fault = if self.committing { C1AstroFault::InterruptedCommit } else { C1AstroFault::AbandonedRestore };
            let _: Result<()> = self.checkpoint.fail(fault);
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod frames_tests;

#[cfg(test)]
mod replay_tests;

#[cfg(test)]
mod ready_tests;
