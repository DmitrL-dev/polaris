//! Exact declared ImmuneSystem state; source proposal, native checks NOT_RUN.
//! No constructor/Clone/serde, clock, RNG, immune check, or reset in restoration.
//! VecDeque head reconstruction is conditional on the pinned bundled std.
use super::{AnomalyDetector, BoundaryGuard, DriftMonitor, EthicalCompass,
    HallucinationFirewall, ImmuneSystem};
use std::collections::VecDeque;
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
const MAGIC: &[u8; 8] = b"C1IMM001";
type Result<T> = std::result::Result<T, C1ImmuneFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ImmuneFault {
    Platform, Cycle, Owner, UnknownEmptyHead, Head, Overflow, Grant,
    Allocation, Capacity, Image, Values,
}

/// An allocated empty deque has no public observable head. Native construction
/// witnesses zero; deserialization cannot. A native push/pop leaving it empty
/// revokes the witness. Whole-owner Clone builds a new head-zero deque under the
/// pinned std, whereas the checkpoint copies the witness bit explicitly.
pub(super) struct C1EmptyOrigin(bool);
impl C1EmptyOrigin {
    pub(super) fn native() -> Self { Self(true) }
    pub(super) fn unknown() -> Self { Self(false) }
}
impl Default for C1EmptyOrigin { fn default() -> Self { Self::unknown() } }
impl Clone for C1EmptyOrigin { fn clone(&self) -> Self { Self::native() } }

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1ImmuneNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}
pub(crate) struct C1ImmuneCheckpoint {
    owner: *const ImmuneSystem,
    values: ImmuneSystem,
    bytes: Vec<u8>,
    heap_request: usize,
}
pub(crate) struct C1StagedImmune<'a> {
    baseline: &'a C1ImmuneCheckpoint,
    values: ImmuneSystem,
    heap_request: usize,
}
pub(crate) struct C1BoundImmuneRestore<'a> {
    baseline: &'a C1ImmuneCheckpoint,
    target: &'a mut ImmuneSystem,
    values: ImmuneSystem,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1ImmuneFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1ImmuneFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1ImmuneFault::Platform);
    }
    Ok(())
}
fn head(queue: &VecDeque<f32>, origin: &C1EmptyOrigin) -> Result<usize> {
    if queue.is_empty() {
        return if queue.capacity() == 0 || origin.0 { Ok(0) }
            else { Err(C1ImmuneFault::UnknownEmptyHead) };
    }
    let (first, second) = queue.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1ImmuneFault::Head)?;
    let width = size_of::<f32>();
    if offset % width != 0 || offset / width >= queue.capacity() {
        return Err(C1ImmuneFault::Head);
    }
    Ok(offset / width)
}

enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1ImmuneFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) { return Err(C1ImmuneFault::Image); }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1ImmuneFault::Overflow)?.to_le_bytes())
    }
    fn float(&mut self, value: f32) -> Result<()> { self.put(&value.to_bits().to_le_bytes()) }
    fn strings(&mut self, values: &Vec<String>) -> Result<()> {
        self.word(values.len())?; self.word(values.capacity())?;
        for value in values {
            self.word(value.len())?; self.word(value.capacity())?; self.put(value.as_bytes())?;
        }
        Ok(())
    }
    fn queue(&mut self, values: &VecDeque<f32>, origin: &C1EmptyOrigin) -> Result<()> {
        self.word(values.len())?; self.word(values.capacity())?; self.word(head(values, origin)?)?;
        for &value in values { self.float(value)?; }
        self.put(&[u8::from(origin.0)])
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode {
            Mode::Count => self.position, Mode::Write(out) => out.len(),
            Mode::Compare(input) => input.len(),
        };
        if self.position != length { return Err(C1ImmuneFault::Image); }
        Ok(length)
    }
}

/// Exhaustive destructuring is intentional: additions require an explicit wire
/// decision. Spare bytes, allocator metadata and allocation addresses are not
/// serialized. Declared values/capacities/deque heads are; owner has its own lane.
fn encode(value: &ImmuneSystem, mode: Mode<'_>) -> Result<usize> {
    let ImmuneSystem { boundary, anomaly, firewall, drift, ethics } = value;
    let BoundaryGuard { max_memory, max_cycle_time_us, max_weight_norm,
        max_gradient_norm, forbidden_patterns } = boundary;
    let AnomalyDetector { error_history, c1_error_empty_head_zero, window_size,
        tail_index, dragon_king_threshold, dragon_king_count, u_test_g, u_test_critical } = anomaly;
    let HallucinationFirewall { max_weight_delta, max_h_delta, max_learning_rate } = firewall;
    let DriftMonitor { accuracy_history, c1_accuracy_empty_head_zero,
        kl_history, c1_kl_empty_head_zero, window_size: drift_window,
        drift_threshold, stagnation_threshold, stagnation_patience, stagnation_counter } = drift;
    let EthicalCompass { commitments, violations } = ethics;
    let mut out = Wire { mode, position: 0 };
    out.put(MAGIC)?; out.word(64)?; out.word(5)?;
    out.word(5)?;
    out.word(*max_memory)?; out.put(&max_cycle_time_us.to_le_bytes())?;
    out.float(*max_weight_norm)?; out.float(*max_gradient_norm)?;
    out.strings(forbidden_patterns)?;
    out.word(8)?;
    out.queue(error_history, c1_error_empty_head_zero)?;
    out.word(*window_size)?; out.float(*tail_index)?; out.float(*dragon_king_threshold)?;
    out.word(*dragon_king_count)?; out.float(*u_test_g)?; out.float(*u_test_critical)?;
    out.word(3)?;
    out.float(*max_weight_delta)?; out.float(*max_h_delta)?; out.float(*max_learning_rate)?;
    out.word(9)?;
    out.queue(accuracy_history, c1_accuracy_empty_head_zero)?;
    out.queue(kl_history, c1_kl_empty_head_zero)?;
    out.word(*drift_window)?; out.float(*drift_threshold)?; out.float(*stagnation_threshold)?;
    out.word(*stagnation_patience)?; out.word(*stagnation_counter)?;
    out.word(2)?; out.strings(commitments)?; out.word(*violations)?;
    out.finish()
}
fn strings_heap(values: &Vec<String>) -> Result<usize> {
    let mut result = allocation::<String>(values.capacity())?;
    for value in values { result = add(result, value.capacity())?; }
    Ok(result)
}
fn owned_heap(value: &ImmuneSystem) -> Result<usize> {
    let mut result = strings_heap(&value.boundary.forbidden_patterns)?;
    result = add(result, allocation::<f32>(value.anomaly.error_history.capacity())?)?;
    result = add(result, allocation::<f32>(value.drift.accuracy_history.capacity())?)?;
    result = add(result, allocation::<f32>(value.drift.kl_history.capacity())?)?;
    add(result, strings_heap(&value.ethics.commitments)?)
}
pub(crate) fn checkpoint_needs(live: &ImmuneSystem) -> Result<C1ImmuneNeeds> {
    platform()?;
    let image_bytes = encode(live, Mode::Count)?;
    Ok(C1ImmuneNeeds { heap_request: add(owned_heap(live)?, image_bytes)?, image_bytes })
}
fn exact_buffer<T>(capacity: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(capacity).map_err(|_| C1ImmuneFault::Allocation)?;
    if result.capacity() != capacity { return Err(C1ImmuneFault::Capacity); }
    Ok(result)
}
fn copy_strings(source: &Vec<String>) -> Result<Vec<String>> {
    let mut values = exact_buffer::<String>(source.capacity())?;
    for source in source {
        let mut value = String::new();
        value.try_reserve_exact(source.capacity()).map_err(|_| C1ImmuneFault::Allocation)?;
        if value.capacity() != source.capacity() { return Err(C1ImmuneFault::Capacity); }
        value.push_str(source);
        values.push(value);
    }
    Ok(values)
}
fn copy_queue(source: &VecDeque<f32>, origin: &C1EmptyOrigin) -> Result<VecDeque<f32>> {
    let original_head = head(source, origin)?;
    let mut result = VecDeque::new();
    result.try_reserve_exact(source.capacity()).map_err(|_| C1ImmuneFault::Allocation)?;
    if result.capacity() != source.capacity() { return Err(C1ImmuneFault::Capacity); }
    for _ in 0..original_head { result.push_back(0.0); result.pop_front(); }
    for &value in source { result.push_back(value); }
    if head(&result, origin)? != original_head { return Err(C1ImmuneFault::Head); }
    Ok(result)
}
fn copy_values(source: &ImmuneSystem, grant: usize) -> Result<ImmuneSystem> {
    platform()?; encode(source, Mode::Count)?;
    if grant > LIMIT || owned_heap(source)? > grant { return Err(C1ImmuneFault::Grant); }
    let ImmuneSystem { boundary, anomaly, firewall, drift, ethics } = source;
    let BoundaryGuard { max_memory, max_cycle_time_us, max_weight_norm,
        max_gradient_norm, forbidden_patterns } = boundary;
    let AnomalyDetector { error_history, c1_error_empty_head_zero, window_size,
        tail_index, dragon_king_threshold, dragon_king_count, u_test_g, u_test_critical } = anomaly;
    let HallucinationFirewall { max_weight_delta, max_h_delta, max_learning_rate } = firewall;
    let DriftMonitor { accuracy_history, c1_accuracy_empty_head_zero,
        kl_history, c1_kl_empty_head_zero, window_size: drift_window,
        drift_threshold, stagnation_threshold, stagnation_patience, stagnation_counter } = drift;
    let EthicalCompass { commitments, violations } = ethics;
    Ok(ImmuneSystem {
        boundary: BoundaryGuard { max_memory: *max_memory, max_cycle_time_us: *max_cycle_time_us,
            max_weight_norm: *max_weight_norm, max_gradient_norm: *max_gradient_norm,
            forbidden_patterns: copy_strings(forbidden_patterns)? },
        anomaly: AnomalyDetector { error_history: copy_queue(error_history, c1_error_empty_head_zero)?,
            c1_error_empty_head_zero: C1EmptyOrigin(c1_error_empty_head_zero.0),
            window_size: *window_size, tail_index: *tail_index, dragon_king_threshold: *dragon_king_threshold,
            dragon_king_count: *dragon_king_count, u_test_g: *u_test_g, u_test_critical: *u_test_critical },
        firewall: HallucinationFirewall { max_weight_delta: *max_weight_delta,
            max_h_delta: *max_h_delta, max_learning_rate: *max_learning_rate },
        drift: DriftMonitor { accuracy_history: copy_queue(accuracy_history, c1_accuracy_empty_head_zero)?,
            c1_accuracy_empty_head_zero: C1EmptyOrigin(c1_accuracy_empty_head_zero.0),
            kl_history: copy_queue(kl_history, c1_kl_empty_head_zero)?,
            c1_kl_empty_head_zero: C1EmptyOrigin(c1_kl_empty_head_zero.0),
            window_size: *drift_window, drift_threshold: *drift_threshold,
            stagnation_threshold: *stagnation_threshold, stagnation_patience: *stagnation_patience,
            stagnation_counter: *stagnation_counter },
        ethics: EthicalCompass { commitments: copy_strings(commitments)?, violations: *violations },
    })
}

impl C1ImmuneCheckpoint {
    pub(crate) fn capture_at_c93(live: &ImmuneSystem, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1ImmuneFault::Cycle); }
        let needs = checkpoint_needs(live)?;
        if grant > LIMIT || needs.heap_request > grant { return Err(C1ImmuneFault::Grant); }
        let values = copy_values(live, owned_heap(live)?)?;
        let mut bytes = exact_buffer::<u8>(needs.image_bytes)?;
        bytes.resize(needs.image_bytes, 0);
        encode(live, Mode::Write(&mut bytes))?;
        encode(&values, Mode::Compare(&bytes))?;
        Ok(Self { owner: live as *const ImmuneSystem, values, bytes,
            heap_request: needs.heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    fn check_owner(&self, live: &ImmuneSystem) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live as *const ImmuneSystem) { return Err(C1ImmuneFault::Owner); }
        Ok(())
    }
    fn check_saved(&self) -> Result<()> {
        platform()?;
        encode(&self.values, Mode::Compare(&self.bytes))?;
        if self.bytes.len() != self.bytes.capacity()
            || add(owned_heap(&self.values)?, self.bytes.capacity())? != self.heap_request {
            return Err(C1ImmuneFault::Values);
        }
        Ok(())
    }
    pub(crate) fn image_bytes(&self) -> Result<usize> { self.check_saved()?; Ok(self.bytes.len()) }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.check_saved()?;
        encode(&self.values, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, live: &ImmuneSystem) -> Result<usize> {
        self.check_owner(live)?; owned_heap(live)?;
        encode(live, Mode::Count)
    }
    pub(crate) fn current_image<'out>(&self, live: &ImmuneSystem, out: &'out mut [u8])
        -> Result<&'out [u8]>
    {
        self.current_image_bytes(live)?;
        encode(live, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &ImmuneSystem) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'out>(&self, live: &ImmuneSystem, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != 1 {
            return Err(C1ImmuneFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1IMFR01")?; header.word(self.heap_request)?;
        header.word(current)?; header.word(saved)?; header.finish()?;
        let (now, before) = values.split_at_mut(current);
        encode(live, Mode::Write(now))?;
        encode(&self.values, Mode::Write(before))?;
        identities[0] = live as *const ImmuneSystem as usize;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &ImmuneSystem, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1ImmuneFault::Cycle); }
        self.check_owner(live)?; self.check_saved()?; owned_heap(live)?;
        encode(live, Mode::Compare(&self.bytes))?; Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedImmune<'_>> {
        self.check_saved()?;
        if section != self.bytes.as_slice() { return Err(C1ImmuneFault::Image); }
        let heap_request = owned_heap(&self.values)?;
        let values = copy_values(&self.values, grant)?;
        encode(&values, Mode::Compare(&self.bytes))?;
        Ok(C1StagedImmune { baseline: self, values, heap_request })
    }
}
impl<'a> C1StagedImmune<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut ImmuneSystem, cycle: usize)
        -> Result<C1BoundImmuneRestore<'a>>
    {
        if cycle != 95 { return Err(C1ImmuneFault::Cycle); }
        self.baseline.check_owner(target)?; self.baseline.check_saved()?;
        owned_heap(target)?; encode(target, Mode::Count)?;
        Ok(C1BoundImmuneRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundImmuneRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.target)?; self.baseline.check_saved()?;
        owned_heap(self.target)?; encode(self.target, Mode::Count)?;
        encode(&self.values, Mode::Compare(&self.baseline.bytes))?;
        // Move only already allocated typed state. No native writers or new
        // allocations here. Common caller restores the organism cycle last.
        *self.target = self.values;
        encode(self.target, Mode::Compare(&self.baseline.bytes))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
