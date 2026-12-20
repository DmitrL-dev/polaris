//! Typed baseline for all five native Tagger fields. Source proposal only.
//! Conditional on the reviewed std/hashbrown/Global allocation and clone paths.
//! Not a whole checkpoint, binary attestation, owner proof, or C1 admission API.

use super::{Capture, SynapticTagger, Tag, TagReason, MAX_ACTIVE_TAGS};
use std::mem::{align_of, size_of};

const MAGIC: &[u8; 8] = b"C1TAG001";
const HEADER_BYTES: usize = 73;
const RECORD_BYTES: usize = 29;
const MAX_BUCKETS: usize = 131_072;
const MAX_FULL_CAPACITY: usize = 114_688;
const GROUP_BYTES: usize = 8;
const MAX_HEAP_GRANT: usize = 500_000_000;
const MAX_IMAGE_GRANT: usize = 200_000_000;
type Result<T> = std::result::Result<T, C1TaggerFault>;

/// This marker bounds allocation only under the documented source assumptions.
/// It is private and skipped by serde. A native Clone preserves it; clear does
/// not upgrade it. It does not certify prefix history: Cell serde skips Tagger
/// altogether and can create a new empty native Tagger through Default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum C1TaggerOrigin {
    #[default]
    Unproven,
    NativeBounded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1TaggerFault {
    Platform, Configuration, Origin, Shape, Overflow, Grant, Allocation,
    Capacity, Image, LogicalMismatch, CaptureCycle, RestoreCycle, Owner,
}

/// Allocation requests, excluding allocator overhead, RSS, stack and inline
/// owner storage. These are subtotals of the outer ledger, never extra limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1TaggerNeeds {
    pub(crate) table_request_bound: usize,
    pub(crate) capture_vector_request: usize,
    pub(crate) image_bytes: usize,
    pub(crate) baseline_request_bound: usize,
    pub(crate) staging_request_bound: usize,
}

/// Private immutable baseline. The outer retained original must keep the source
/// in the same slot and exclusively own its lifecycle. Pointer equality alone
/// does not establish that ownership; these pointers are never dereferenced.
pub(crate) struct C1TaggerCheckpoint {
    owner: *const SynapticTagger,
    value: SynapticTagger,
    image: Vec<u8>,
    needs: C1TaggerNeeds,
}

pub(crate) struct C1StagedTagger {
    owner: *const SynapticTagger,
    value: SynapticTagger,
    heap_request_bound: usize,
}

/// Exclusive target borrow acquired only after all local checks. The outer
/// whole-state transaction must finish every other check before calling commit.
pub(crate) struct C1BoundTagger<'a> {
    target: &'a mut SynapticTagger,
    value: SynapticTagger,
}

fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(C1TaggerFault::Overflow)
}

fn times(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(C1TaggerFault::Overflow)
}

/// A conditional history bound, NOT an inference from public map capacity.
/// Native entry adds at most one, with new_items <= 50000 after eviction.
/// Reallocation requires new_items > full_capacity/2, so requested capacity
/// <= 100000 and capacity_to_buckets <= 131072. At that size all subsequent
/// reservations can rehash in place. Global must return the requested slice
/// length; an oversized returned slice would invalidate this argument.
pub(crate) fn checkpoint_needs(source: &SynapticTagger) -> Result<C1TaggerNeeds> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1TaggerFault::Platform);
    }
    if MAX_ACTIVE_TAGS != 50_000 { return Err(C1TaggerFault::Configuration); }
    if source.c1_origin != C1TaggerOrigin::NativeBounded {
        return Err(C1TaggerFault::Origin);
    }
    if source.tags.len() > MAX_ACTIVE_TAGS || source.tags.capacity() > MAX_FULL_CAPACITY
        || source.last_captures.len() > MAX_ACTIVE_TAGS
    {
        return Err(C1TaggerFault::Shape);
    }
    let element = size_of::<((usize, usize), Tag)>();
    let alignment = align_of::<((usize, usize), Tag)>().max(GROUP_BYTES);
    let raw = times(MAX_BUCKETS, element)?;
    let aligned = plus(raw, alignment - 1)? & !(alignment - 1);
    let table_request_bound = plus(aligned, MAX_BUCKETS + GROUP_BYTES)?;
    let capture_vector_request = times(source.last_captures.capacity(), size_of::<Capture>())?;
    let image_bytes = plus(HEADER_BYTES,
        times(plus(source.tags.len(), source.last_captures.len())?, RECORD_BYTES)?)?;
    let staging_request_bound = plus(table_request_bound, capture_vector_request)?;
    let baseline_request_bound = plus(staging_request_bound, image_bytes)?;
    Ok(C1TaggerNeeds { table_request_bound, capture_vector_request, image_bytes,
        baseline_request_bound, staging_request_bound })
}

fn reason_code(reason: &TagReason) -> u8 {
    match reason {
        TagReason::EligibilitySurprise => 0,
        TagReason::Eureka => 1,
        TagReason::Pain => 2,
        TagReason::Manual => 3,
    }
}

/// One encoding implementation for capture and allocation-free comparison.
/// All native fields and all nested Tag/Capture fields are named exhaustively.
/// Map traversal order is operational; no sorting or semantic float conversion.
fn emit(source: &SynapticTagger, mut put: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    let SynapticTagger { tags, total_tagged, total_captured, total_evaporated,
        last_captures, c1_origin } = source;
    put(MAGIC)?;
    put(&[match c1_origin { C1TaggerOrigin::Unproven => 0, C1TaggerOrigin::NativeBounded => 1 }])?;
    put(&(MAX_ACTIVE_TAGS as u64).to_le_bytes())?;
    put(&(tags.len() as u64).to_le_bytes())?;
    put(&(tags.capacity() as u64).to_le_bytes())?;
    put(&total_tagged.to_le_bytes())?;
    put(&total_captured.to_le_bytes())?;
    put(&total_evaporated.to_le_bytes())?;
    put(&(last_captures.len() as u64).to_le_bytes())?;
    put(&(last_captures.capacity() as u64).to_le_bytes())?;
    for ((i, j), tag) in tags {
        let Tag { intensity, set_cycle, reason } = tag;
        put(&(*i as u64).to_le_bytes())?;
        put(&(*j as u64).to_le_bytes())?;
        put(&intensity.to_bits().to_le_bytes())?;
        put(&(*set_cycle as u64).to_le_bytes())?;
        put(&[reason_code(reason)])?;
    }
    for capture in last_captures {
        let Capture { i, j, reason, strength, captured_cycle } = capture;
        put(&(*i as u64).to_le_bytes())?;
        put(&(*j as u64).to_le_bytes())?;
        put(&strength.to_bits().to_le_bytes())?;
        put(&(*captured_cycle as u64).to_le_bytes())?;
        put(&[reason_code(reason)])?;
    }
    Ok(())
}

fn image_into(source: &SynapticTagger, target: &mut [u8]) -> Result<()> {
    let mut cursor = 0;
    emit(source, |bytes| {
        let end = plus(cursor, bytes.len())?;
        target.get_mut(cursor..end).ok_or(C1TaggerFault::Image)?.copy_from_slice(bytes);
        cursor = end;
        Ok(())
    })?;
    if cursor != target.len() { return Err(C1TaggerFault::Image); }
    Ok(())
}

fn matches_image(source: &SynapticTagger, expected: &[u8]) -> Result<()> {
    let mut cursor = 0;
    emit(source, |bytes| {
        let end = plus(cursor, bytes.len())?;
        if expected.get(cursor..end) != Some(bytes) { return Err(C1TaggerFault::Image); }
        cursor = end;
        Ok(())
    })?;
    if cursor != expected.len() { return Err(C1TaggerFault::Image); }
    Ok(())
}

fn exact_capture_vector(source: &[Capture], capacity: usize) -> Result<Vec<Capture>> {
    if capacity < source.len() { return Err(C1TaggerFault::Shape); }
    let mut result = Vec::new();
    result.try_reserve_exact(capacity).map_err(|_| C1TaggerFault::Allocation)?;
    if result.capacity() != capacity { return Err(C1TaggerFault::Capacity); }
    // Capture has only fixed values; this loop performs no nested allocation.
    for value in source {
        let Capture { i, j, reason, strength, captured_cycle } = value;
        result.push(Capture { i: *i, j: *j, reason: reason.clone(),
            strength: f32::from_bits(strength.to_bits()), captured_cycle: *captured_cycle });
    }
    Ok(result)
}

/// Called only after a checked local grant. HashMap Clone uses infallible
/// allocation: panic/OOM/abort is terminal, not a recoverable error promise.
/// Public order/capacity/image checks do not prove hidden controls/hash keys;
/// the reviewed implementation and later binary qualification remain required.
fn copy_value(source: &SynapticTagger, expected: &[u8]) -> Result<SynapticTagger> {
    let SynapticTagger { tags, total_tagged, total_captured, total_evaporated,
        last_captures, c1_origin } = source;
    let copied_captures = exact_capture_vector(last_captures, last_captures.capacity())?;
    let result = SynapticTagger { tags: tags.clone(), total_tagged: *total_tagged,
        total_captured: *total_captured, total_evaporated: *total_evaporated,
        last_captures: copied_captures, c1_origin: *c1_origin };
    matches_image(&result, expected).map_err(|_| C1TaggerFault::LogicalMismatch)?;
    Ok(result)
}

impl C1TaggerCheckpoint {
    pub(crate) fn capture_at_c93(source: &SynapticTagger, actual_cycle: usize,
        heap_grant: usize, image_grant: usize) -> Result<Self>
    {
        if actual_cycle != 93 { return Err(C1TaggerFault::CaptureCycle); }
        let needs = checkpoint_needs(source)?;
        if heap_grant > MAX_HEAP_GRANT || image_grant > MAX_IMAGE_GRANT
            || needs.baseline_request_bound > heap_grant || needs.image_bytes > image_grant
        {
            return Err(C1TaggerFault::Grant);
        }
        let mut image = Vec::new();
        image.try_reserve_exact(needs.image_bytes).map_err(|_| C1TaggerFault::Allocation)?;
        if image.capacity() != needs.image_bytes { return Err(C1TaggerFault::Capacity); }
        image.resize(needs.image_bytes, 0);
        image_into(source, &mut image)?;
        let value = copy_value(source, &image)?;
        Ok(Self { owner: source, value, image, needs })
    }

    pub(crate) fn canonical_bytes(&self) -> &[u8] { &self.image }

    pub(crate) fn needs(&self) -> C1TaggerNeeds { self.needs }

    /// Current declared map/capture values, not a new retained owner or grant.
    pub(crate) fn current_image_bytes(&self, source: &SynapticTagger) -> Result<usize> {
        if !std::ptr::eq(self.owner, source) { return Err(C1TaggerFault::Owner); }
        let bytes = checkpoint_needs(source)?.image_bytes;
        if bytes > MAX_IMAGE_GRANT { return Err(C1TaggerFault::Grant); }
        Ok(bytes)
    }

    pub(crate) fn current_image_into(&self, source: &SynapticTagger,
        output: &mut [u8]) -> Result<()>
    {
        let bytes = self.current_image_bytes(source)?;
        if output.len() != bytes { return Err(C1TaggerFault::Image); }
        image_into(source, output)
    }

    /// Disk bytes can only select this retained baseline; there is no decoder
    /// constructing a replacement map, no reseeding and no previous-branch copy.
    pub(crate) fn prepare_restore(&self, expected: &[u8], heap_grant: usize) -> Result<C1StagedTagger> {
        if expected != self.image.as_slice() { return Err(C1TaggerFault::Image); }
        if heap_grant > MAX_HEAP_GRANT || self.needs.staging_request_bound > heap_grant {
            return Err(C1TaggerFault::Grant);
        }
        let actual = checkpoint_needs(&self.value)?;
        if actual != self.needs { return Err(C1TaggerFault::LogicalMismatch); }
        let value = copy_value(&self.value, &self.image)?;
        Ok(C1StagedTagger { owner: self.owner, value,
            heap_request_bound: self.needs.staging_request_bound })
    }

    /// Full logical section comparison for an outer sham. Hidden table state
    /// and the full organism/driver/runtime still need their separate contract.
    pub(crate) fn matches_current(&self, source: &SynapticTagger) -> Result<()> {
        checkpoint_needs(source)?;
        matches_image(source, &self.image)
    }
}

impl C1StagedTagger {
    pub(crate) fn heap_request_bound(&self) -> usize { self.heap_request_bound }

    pub(crate) fn bind_to(self, target: &mut SynapticTagger, actual_cycle: usize)
        -> Result<C1BoundTagger<'_>>
    {
        if actual_cycle != 95 { return Err(C1TaggerFault::RestoreCycle); }
        if !std::ptr::eq(self.owner, target) { return Err(C1TaggerFault::Owner); }
        checkpoint_needs(target)?;
        Ok(C1BoundTagger { target, value: self.value })
    }
}

impl C1BoundTagger<'_> {
    /// No remaining local validation and no source constructor. Old fixed-value
    /// map/vector storage drops here; allocator failure is terminal. The outer
    /// transaction is responsible for all-section validation before this call.
    pub(crate) fn commit(self) { *self.target = self.value; }
}

#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) mod control_frame;

#[cfg(test)]
mod tests;
