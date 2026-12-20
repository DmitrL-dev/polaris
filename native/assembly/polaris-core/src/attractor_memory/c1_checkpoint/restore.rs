//! Staged, bounded value restore. The retained owner decides which slot may be bound.

use super::*;
use std::marker::PhantomData;
use std::mem::size_of;
use std::rc::Rc;

const MAX_STAGE_BYTES: usize = 500_000_000;
type Error = C1AttractorCheckpointError;
type Result<T> = std::result::Result<T, Error>;

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
    charged: usize,
    grant: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], grant: usize) -> Self {
        Self { bytes, position: 0, charged: 0, grant }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(count).ok_or(Error::Overflow)?;
        let part = self.bytes.get(self.position..end).ok_or(Error::Truncated)?;
        self.position = end;
        Ok(part)
    }

    fn expect(&mut self, bytes: &[u8]) -> Result<()> {
        if self.take(bytes.len())? != bytes { return Err(Error::Wire); }
        Ok(())
    }

    fn byte(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }

    fn raw_u64(&mut self) -> Result<u64> {
        let raw: [u8; 8] = self.take(8)?.try_into().map_err(|_| Error::Truncated)?;
        Ok(u64::from_le_bytes(raw))
    }

    fn raw_usize(&mut self) -> Result<usize> {
        usize::try_from(self.raw_u64()?).map_err(|_| Error::Overflow)
    }

    fn label(&mut self, tag: u8, expected: &str) -> Result<()> {
        if self.byte()? != tag { return Err(Error::Wire); }
        let raw: [u8; 2] = self.take(2)?.try_into().map_err(|_| Error::Truncated)?;
        if usize::from(u16::from_le_bytes(raw)) != expected.len() { return Err(Error::Wire); }
        self.expect(expected.as_bytes())
    }

    fn end(&mut self) -> Result<()> { self.expect(&[114]) }

    fn eof(&self) -> Result<()> {
        if self.position != self.bytes.len() { return Err(Error::Wire); }
        Ok(())
    }

    fn usize(&mut self) -> Result<usize> { self.expect(&[2])?; self.raw_usize() }
    fn u64(&mut self) -> Result<u64> { self.expect(&[3])?; self.raw_u64() }

    fn raw_f32(&mut self) -> Result<f32> {
        let raw: [u8; 4] = self.take(4)?.try_into().map_err(|_| Error::Truncated)?;
        let value = f32::from_bits(u32::from_le_bytes(raw));
        if !value.is_finite() { return Err(Error::Nonfinite); }
        Ok(value)
    }

    fn f32(&mut self) -> Result<f32> { self.expect(&[4])?; self.raw_f32() }

    fn header<T>(&mut self, tag: u8) -> Result<(usize, usize)> {
        self.expect(&[tag])?;
        let len = self.raw_usize()?;
        let capacity = self.raw_usize()?;
        if capacity < len { return Err(Error::Shape); }
        let charge = capacity.checked_mul(size_of::<T>()).ok_or(Error::Overflow)?;
        self.charged = self.charged.checked_add(charge).ok_or(Error::Overflow)?;
        if self.charged > self.grant { return Err(Error::Budget); }
        Ok((len, capacity))
    }
}

fn scan_f32_vec(input: &mut Reader<'_>) -> Result<usize> {
    let (len, _) = input.header::<f32>(6)?;
    for _ in 0..len { input.raw_f32()?; }
    Ok(len)
}

fn scan_string(input: &mut Reader<'_>, max_len: Option<usize>) -> Result<()> {
    let (len, _) = input.header::<u8>(11)?;
    if max_len.is_some_and(|max| len > max) { return Err(Error::Shape); }
    std::str::from_utf8(input.take(len)?).map_err(|_| Error::Utf8)?;
    Ok(())
}

fn scan_string_vec(input: &mut Reader<'_>) -> Result<()> {
    let (len, _) = input.header::<String>(13)?;
    for _ in 0..len { scan_string(input, None)?; }
    Ok(())
}

fn scan_u8_vec(input: &mut Reader<'_>, width: usize, k: usize) -> Result<()> {
    let (len, _) = input.header::<u8>(17)?;
    if len != width { return Err(Error::Shape); }
    if input.take(len)?.iter().any(|&code| usize::from(code) >= k) { return Err(Error::Shape); }
    Ok(())
}

fn scan_attractor(input: &mut Reader<'_>) -> Result<()> {
    input.label(112, "Attractor")?;
    input.label(113, "id")?; input.u64()?;
    input.label(113, "name")?; scan_string(input, Some(1024))?;
    input.label(113, "embedding")?; scan_f32_vec(input)?;
    input.label(113, "strength")?; input.f32()?;
    input.label(113, "formed_cycle")?; input.usize()?;
    input.label(113, "last_activated_cycle")?; input.usize()?;
    input.label(113, "activation_count")?; input.u64()?;
    input.label(113, "distortion_count")?; input.u64()?;
    input.label(113, "source_concepts")?; scan_string_vec(input)?;
    input.label(113, "emotional_charge")?; input.f32()?;
    input.label(113, "identity_anchor")?; scan_f32_vec(input)?;
    input.end()
}

fn scan_attractors(input: &mut Reader<'_>) -> Result<usize> {
    let (len, _) = input.header::<Attractor>(12)?;
    if len > 256 { return Err(Error::Unsupported); }
    for _ in 0..len { scan_attractor(input)?; }
    Ok(len)
}

fn scan_pq(input: &mut Reader<'_>, attractor_count: usize) -> Result<()> {
    input.label(112, "PqIndex")?;
    input.label(113, "d_model")?; let d_model = input.usize()?;
    input.label(113, "m")?; let m = input.usize()?;
    input.label(113, "k")?; let k = input.usize()?;
    input.label(113, "d_sub")?; let d_sub = input.usize()?;
    if m == 0 || !(1..=256).contains(&k) || d_sub == 0 { return Err(Error::Shape); }
    if m.checked_mul(d_sub).ok_or(Error::Overflow)? != d_model { return Err(Error::Shape); }
    let row_width = k.checked_mul(d_sub).ok_or(Error::Overflow)?;
    input.label(113, "codebook")?;
    let (rows, _) = input.header::<Vec<f32>>(15)?;
    if rows != m { return Err(Error::Shape); }
    for _ in 0..rows {
        if scan_f32_vec(input)? != row_width { return Err(Error::Shape); }
    }
    input.label(113, "codes")?;
    let (rows, _) = input.header::<Vec<u8>>(16)?;
    if rows != attractor_count { return Err(Error::Shape); }
    for _ in 0..rows { scan_u8_vec(input, m, k)?; }
    input.label(113, "trained_iterations")?; input.usize()?;
    input.end()
}

fn scan_option_pq(input: &mut Reader<'_>, attractor_count: usize) -> Result<()> {
    input.expect(&[14])?;
    match input.byte()? {
        0 => Ok(()),
        1 => scan_pq(input, attractor_count),
        _ => Err(Error::Wire),
    }
}

fn scan_memory(input: &mut Reader<'_>) -> Result<()> {
    input.expect(MAGIC)?;
    input.label(112, "AttractorMemory")?;
    input.label(113, "attractors")?; let count = scan_attractors(input)?;
    input.label(113, "max_attractors")?; let max_attractors = input.usize()?;
    if max_attractors > 256 || count > max_attractors { return Err(Error::Shape); }
    input.label(113, "similarity_threshold")?; input.f32()?;
    input.label(113, "distortion_rate")?; input.f32()?;
    input.label(113, "strength_growth")?; input.f32()?;
    input.label(113, "strength_decay")?; input.f32()?;
    input.label(113, "next_id")?; input.u64()?;
    input.label(113, "total_distortions")?; input.u64()?;
    input.label(113, "total_new_attractors")?; input.u64()?;
    input.label(113, "total_evictions")?; input.u64()?;
    input.label(113, "total_identity_protections")?; input.u64()?;
    input.label(113, "safe_distortion_max")?; input.f32()?;
    input.label(113, "identity_drift_max")?; input.f32()?;
    input.label(113, "noise_floor")?; input.f32()?;
    input.label(113, "pq_index")?; scan_option_pq(input, count)?;
    input.end()?;
    input.eof()
}

struct Heap { used: usize, grant: usize }

impl Heap {
    fn vec<T>(&mut self, capacity: usize) -> Result<Vec<T>> {
        let requested = capacity.checked_mul(size_of::<T>()).ok_or(Error::Overflow)?;
        if self.used.checked_add(requested).ok_or(Error::Overflow)? > self.grant { return Err(Error::Budget); }
        let mut value = Vec::new();
        value.try_reserve_exact(capacity).map_err(|_| Error::Allocation)?;
        if value.capacity() != capacity { return Err(Error::CapacityMismatch); }
        let actual = value.capacity().checked_mul(size_of::<T>()).ok_or(Error::Overflow)?;
        self.used = self.used.checked_add(actual).ok_or(Error::Overflow)?;
        if self.used > self.grant { return Err(Error::Budget); }
        Ok(value)
    }

    fn string(&mut self, capacity: usize) -> Result<String> {
        let mut value = String::new();
        if self.used.checked_add(capacity).ok_or(Error::Overflow)? > self.grant { return Err(Error::Budget); }
        value.try_reserve_exact(capacity).map_err(|_| Error::Allocation)?;
        if value.capacity() != capacity { return Err(Error::CapacityMismatch); }
        self.used = self.used.checked_add(value.capacity()).ok_or(Error::Overflow)?;
        if self.used > self.grant { return Err(Error::Budget); }
        Ok(value)
    }
}

fn build_f32_vec(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Vec<f32>> {
    let (len, cap) = input.header::<f32>(6)?;
    let mut values = heap.vec::<f32>(cap)?;
    for _ in 0..len { values.push(input.raw_f32()?); }
    Ok(values)
}

fn build_string(input: &mut Reader<'_>, heap: &mut Heap) -> Result<String> {
    let (len, cap) = input.header::<u8>(11)?;
    let text = std::str::from_utf8(input.take(len)?).map_err(|_| Error::Utf8)?;
    let mut value = heap.string(cap)?;
    value.push_str(text);
    Ok(value)
}

fn build_string_vec(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Vec<String>> {
    let (len, cap) = input.header::<String>(13)?;
    let mut values = heap.vec::<String>(cap)?;
    for _ in 0..len { values.push(build_string(input, heap)?); }
    Ok(values)
}

fn build_u8_vec(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Vec<u8>> {
    let (len, cap) = input.header::<u8>(17)?;
    let bytes = input.take(len)?;
    let mut values = heap.vec::<u8>(cap)?;
    values.extend_from_slice(bytes);
    Ok(values)
}

fn build_attractor(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Attractor> {
    input.label(112, "Attractor")?;
    input.label(113, "id")?; let id = input.u64()?;
    input.label(113, "name")?; let name = build_string(input, heap)?;
    input.label(113, "embedding")?; let embedding = build_f32_vec(input, heap)?;
    input.label(113, "strength")?; let strength = input.f32()?;
    input.label(113, "formed_cycle")?; let formed_cycle = input.usize()?;
    input.label(113, "last_activated_cycle")?; let last_activated_cycle = input.usize()?;
    input.label(113, "activation_count")?; let activation_count = input.u64()?;
    input.label(113, "distortion_count")?; let distortion_count = input.u64()?;
    input.label(113, "source_concepts")?; let source_concepts = build_string_vec(input, heap)?;
    input.label(113, "emotional_charge")?; let emotional_charge = input.f32()?;
    input.label(113, "identity_anchor")?; let identity_anchor = build_f32_vec(input, heap)?;
    input.end()?;
    Ok(Attractor { id, name, embedding, strength, formed_cycle, last_activated_cycle,
        activation_count, distortion_count, source_concepts, emotional_charge, identity_anchor })
}

fn build_attractors(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Vec<Attractor>> {
    let (len, cap) = input.header::<Attractor>(12)?;
    let mut values = heap.vec::<Attractor>(cap)?;
    for _ in 0..len { values.push(build_attractor(input, heap)?); }
    Ok(values)
}

fn build_f32_vec_vec(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Vec<Vec<f32>>> {
    let (len, cap) = input.header::<Vec<f32>>(15)?;
    let mut values = heap.vec::<Vec<f32>>(cap)?;
    for _ in 0..len { values.push(build_f32_vec(input, heap)?); }
    Ok(values)
}

fn build_u8_vec_vec(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Vec<Vec<u8>>> {
    let (len, cap) = input.header::<Vec<u8>>(16)?;
    let mut values = heap.vec::<Vec<u8>>(cap)?;
    for _ in 0..len { values.push(build_u8_vec(input, heap)?); }
    Ok(values)
}

fn build_pq(input: &mut Reader<'_>, heap: &mut Heap) -> Result<PqIndex> {
    input.label(112, "PqIndex")?;
    input.label(113, "d_model")?; let d_model = input.usize()?;
    input.label(113, "m")?; let m = input.usize()?;
    input.label(113, "k")?; let k = input.usize()?;
    input.label(113, "d_sub")?; let d_sub = input.usize()?;
    input.label(113, "codebook")?; let codebook = build_f32_vec_vec(input, heap)?;
    input.label(113, "codes")?; let codes = build_u8_vec_vec(input, heap)?;
    input.label(113, "trained_iterations")?; let trained_iterations = input.usize()?;
    input.end()?;
    Ok(PqIndex { d_model, m, k, d_sub, codebook, codes, trained_iterations })
}

fn build_option_pq(input: &mut Reader<'_>, heap: &mut Heap) -> Result<Option<PqIndex>> {
    input.expect(&[14])?;
    match input.byte()? {
        0 => Ok(None),
        1 => Ok(Some(build_pq(input, heap)?)),
        _ => Err(Error::Wire),
    }
}

fn build_memory(input: &mut Reader<'_>, heap: &mut Heap) -> Result<AttractorMemory> {
    input.expect(MAGIC)?;
    input.label(112, "AttractorMemory")?;
    input.label(113, "attractors")?; let attractors = build_attractors(input, heap)?;
    input.label(113, "max_attractors")?; let max_attractors = input.usize()?;
    input.label(113, "similarity_threshold")?; let similarity_threshold = input.f32()?;
    input.label(113, "distortion_rate")?; let distortion_rate = input.f32()?;
    input.label(113, "strength_growth")?; let strength_growth = input.f32()?;
    input.label(113, "strength_decay")?; let strength_decay = input.f32()?;
    input.label(113, "next_id")?; let next_id = input.u64()?;
    input.label(113, "total_distortions")?; let total_distortions = input.u64()?;
    input.label(113, "total_new_attractors")?; let total_new_attractors = input.u64()?;
    input.label(113, "total_evictions")?; let total_evictions = input.u64()?;
    input.label(113, "total_identity_protections")?; let total_identity_protections = input.u64()?;
    input.label(113, "safe_distortion_max")?; let safe_distortion_max = input.f32()?;
    input.label(113, "identity_drift_max")?; let identity_drift_max = input.f32()?;
    input.label(113, "noise_floor")?; let noise_floor = input.f32()?;
    input.label(113, "pq_index")?; let pq_index = build_option_pq(input, heap)?;
    input.end()?;
    input.eof()?;
    Ok(AttractorMemory { attractors, max_attractors, similarity_threshold, distortion_rate,
        strength_growth, strength_decay, next_id, total_distortions, total_new_attractors,
        total_evictions, total_identity_protections, safe_distortion_max, identity_drift_max,
        noise_floor, pq_index })
}

struct Compare<'a> { expected: &'a [u8], position: usize }

impl Sink for Compare<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let end = self.position.checked_add(bytes.len()).ok_or(Error::Overflow)?;
        if self.expected.get(self.position..end) != Some(bytes) { return Err(Error::CanonicalMismatch); }
        self.position = end;
        Ok(())
    }
}

pub(crate) struct C1AttractorRestore<'image> {
    image: &'image C1AttractorImage,
    values: AttractorMemory,
    allocated_heap_bytes: usize,
    _single_thread: PhantomData<Rc<()>>,
}

impl C1AttractorImage {
    pub(crate) fn prepare_restore<'image>(
        &'image self,
        section: &[u8],
        heap_grant: usize,
    ) -> Result<C1AttractorRestore<'image>> {
        if section != self.canonical_bytes() { return Err(Error::ForeignSection); }
        if heap_grant > MAX_STAGE_BYTES { return Err(Error::Budget); }
        if section.len() > MAX_IMAGE_BYTES { return Err(Error::Budget); }
        let mut scan = Reader::new(section, heap_grant);
        scan_memory(&mut scan)?;
        let mut heap = Heap { used: 0, grant: heap_grant };
        let mut build = Reader::new(section, heap_grant);
        let values = build_memory(&mut build, &mut heap)?;
        let mut compare = Compare { expected: self.canonical_bytes(), position: 0 };
        emit_image(&mut compare, &values)?;
        if compare.position != section.len() { return Err(Error::CanonicalMismatch); }
        Ok(C1AttractorRestore { image: self, values, allocated_heap_bytes: heap.used,
            _single_thread: PhantomData })
    }
}

impl<'image> C1AttractorRestore<'image> {
    pub(crate) fn allocated_heap_bytes(&self) -> usize { self.allocated_heap_bytes }

    /// Binding has no identity claim; the retained-owner wrapper must select the target.
    pub(crate) fn bind_to<'target>(self, target: &'target mut AttractorMemory)
        -> C1BoundAttractorRestore<'image, 'target> {
        C1BoundAttractorRestore { target, image: self.image, values: self.values,
            _single_thread: PhantomData }
    }
}

pub(crate) struct C1BoundAttractorRestore<'image, 'target> {
    target: &'target mut AttractorMemory,
    image: &'image C1AttractorImage,
    values: AttractorMemory,
    _single_thread: PhantomData<Rc<()>>,
}

impl C1BoundAttractorRestore<'_, '_> {
    /// The sole write occurs after all fallible parsing, allocation and comparison.
    pub(crate) fn commit(self) {
        let _retained_image = self.image;
        *self.target = self.values;
    }
}
