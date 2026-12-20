//! MetaCog rewind with its opaque observer retained in the original owner.
//! The observer and pending samples are sealed before C93_ready; attempting a
//! write latches a fault and panics before the clock, callback, drain or write.
//! Mutable cognition is copied exactly. No map/hasher is cloned or rebuilt.
//! Source proposal: field privacy, native purity and full C1 remain unqualified.
use super::MetaCog;
use std::collections::VecDeque;
use std::mem::size_of;

mod observer;

const LIMIT: usize = 200_000_000;
const MAGIC: &[u8; 8] = b"C1MCO001";
type Result<T> = std::result::Result<T, C1MetaCogFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1MetaCogFault {
    Platform, Cycle, Owner, AlreadySealed, Seal, ObserverWrite,
    UnknownEmptyHead, Head, Overflow, Grant, Allocation, Capacity, Image, Values,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Unsealed, Sealed, Violated }

/// This field is private in MetaCog and serde(skip). A whole-object clone is a
/// different owner and cannot inherit this seal. VecDeque::clone gives an empty
/// cloned queue head zero under the pinned std contract; this is not copy proof.
pub(super) struct C1MetaControl {
    phase: Phase,
    owner: usize,
    empty_actions_head_zero: bool,
}
impl Default for C1MetaControl {
    fn default() -> Self {
        Self { phase: Phase::Unsealed, owner: 0, empty_actions_head_zero: false }
    }
}
impl Clone for C1MetaControl {
    fn clone(&self) -> Self { Self::native() }
}
impl C1MetaControl {
    pub(super) fn native() -> Self {
        Self { phase: Phase::Unsealed, owner: 0, empty_actions_head_zero: true }
    }
}

impl MetaCog {
    /// A forbidden observation is never silently disabled. Native caller must
    /// stop this attempt; the original violation remains after caught unwind.
    pub(super) fn c1_before_observer_write(&mut self) {
        if self.c1_control.phase != Phase::Unsealed {
            self.c1_control.phase = Phase::Violated;
            panic!("C1_METACOG_OBSERVER_WRITE_AFTER_SEAL");
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1MetaCogNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}

struct MutableState {
    confidence: f32, negative_streak: usize, anti_loop_threshold: usize,
    stagnation_cycles: usize, recent_actions: VecDeque<u64>, history_size: usize,
    total_cycles: usize, total_eurekas: usize, empty_head_zero: bool,
}
#[derive(Clone, Copy)]
struct MutableView<'a> {
    confidence: f32, negative_streak: usize, anti_loop_threshold: usize,
    stagnation_cycles: usize, recent_actions: &'a VecDeque<u64>, history_size: usize,
    total_cycles: usize, total_eurekas: usize, empty_head_zero: bool,
}
fn view(live: &MetaCog) -> MutableView<'_> {
    let MetaCog { confidence, negative_streak, anti_loop_threshold, stagnation_cycles,
        recent_actions, history_size, total_cycles, total_eurekas,
        performance_observer: _, pending_samples: _, c1_control } = live;
    MutableView { confidence: *confidence, negative_streak: *negative_streak,
        anti_loop_threshold: *anti_loop_threshold, stagnation_cycles: *stagnation_cycles,
        recent_actions, history_size: *history_size, total_cycles: *total_cycles,
        total_eurekas: *total_eurekas, empty_head_zero: c1_control.empty_actions_head_zero }
}
impl MutableState {
    fn view(&self) -> MutableView<'_> {
        MutableView { confidence: self.confidence, negative_streak: self.negative_streak,
            anti_loop_threshold: self.anti_loop_threshold, stagnation_cycles: self.stagnation_cycles,
            recent_actions: &self.recent_actions, history_size: self.history_size,
            total_cycles: self.total_cycles, total_eurekas: self.total_eurekas,
            empty_head_zero: self.empty_head_zero }
    }
}

pub(crate) struct C1MetaCogCheckpoint {
    owner: *const MetaCog,
    saved: MutableState,
    observer_image: Vec<u8>,
    observer_identities: Vec<usize>,
    heap_request: usize,
}
pub(crate) struct C1StagedMetaCog<'a> {
    baseline: &'a C1MetaCogCheckpoint,
    values: MutableState,
    heap_request: usize,
}
pub(crate) struct C1BoundMetaCogRestore<'a> {
    baseline: &'a C1MetaCogCheckpoint,
    target: &'a mut MetaCog,
    values: MutableState,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1MetaCogFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1MetaCogFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1MetaCogFault::Platform);
    }
    Ok(())
}
fn head(queue: &VecDeque<u64>, known_empty: bool) -> Result<usize> {
    if queue.is_empty() {
        return if queue.capacity() == 0 || known_empty { Ok(0) }
            else { Err(C1MetaCogFault::UnknownEmptyHead) };
    }
    let (first, second) = queue.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1MetaCogFault::Head)?;
    let width = size_of::<u64>();
    if offset % width != 0 || offset / width >= queue.capacity() { return Err(C1MetaCogFault::Head); }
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
                .ok_or(C1MetaCogFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) { return Err(C1MetaCogFault::Image); }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1MetaCogFault::Overflow)?.to_le_bytes())
    }
    fn string(&mut self, value: &String) -> Result<()> {
        self.word(value.len())?; self.word(value.capacity())?; self.put(value.as_bytes())
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode {
            Mode::Count => self.position, Mode::Write(out) => out.len(),
            Mode::Compare(input) => input.len(),
        };
        if self.position != length { return Err(C1MetaCogFault::Image); }
        Ok(length)
    }
}
fn encode_mutable(value: MutableView<'_>, out: &mut Wire<'_>) -> Result<()> {
    out.put(MAGIC)?; out.word(64)?; out.word(11)?;
    out.put(&value.confidence.to_bits().to_le_bytes())?;
    out.word(value.negative_streak)?; out.word(value.anti_loop_threshold)?;
    out.word(value.stagnation_cycles)?;
    out.word(value.recent_actions.len())?; out.word(value.recent_actions.capacity())?;
    out.word(head(value.recent_actions, value.empty_head_zero)?)?;
    for action in value.recent_actions { out.put(&action.to_le_bytes())?; }
    out.word(value.history_size)?; out.word(value.total_cycles)?; out.word(value.total_eurekas)?;
    // The admitted image is C93_ready (sealed), not the pre-instrumentation state.
    // Original control owner is observed in the separate identity lane.
    out.put(&[1, u8::from(value.empty_head_zero)])?;
    Ok(())
}
fn mutable_bytes(value: MutableView<'_>) -> Result<usize> {
    let mut out = Wire { mode: Mode::Count, position: 0 };
    encode_mutable(value, &mut out)?; out.finish()
}
fn observer_bytes(live: &MetaCog, mode: Mode<'_>) -> Result<usize> {
    let mut out = Wire { mode, position: 0 };
    observer::encode_retained(live, &mut out)?; out.finish()
}
fn observer_identity_words(live: &MetaCog) -> Result<usize> {
    let mut count = 0;
    observer::visit_identities(live, &mut |_| { count = add(count, 1)?; Ok(()) })?;
    allocation::<usize>(count)?;
    Ok(count)
}
fn mutable_heap(value: MutableView<'_>) -> Result<usize> { allocation::<u64>(value.recent_actions.capacity()) }
fn require_unsealed(live: &MetaCog) -> Result<()> {
    platform()?;
    if live.c1_control.phase != Phase::Unsealed || live.c1_control.owner != 0 {
        return Err(C1MetaCogFault::AlreadySealed);
    }
    Ok(())
}
pub(crate) fn checkpoint_needs(live: &MetaCog) -> Result<C1MetaCogNeeds> {
    require_unsealed(live)?;
    let mutable = view(live);
    let retained_bytes = observer_bytes(live, Mode::Count)?;
    let identity_bytes = allocation::<usize>(observer_identity_words(live)?)?;
    let heap_request = add(mutable_heap(mutable)?, add(retained_bytes, identity_bytes)?)?;
    Ok(C1MetaCogNeeds { heap_request, image_bytes: add(mutable_bytes(mutable)?, retained_bytes)? })
}
fn same_mutable(a: MutableView<'_>, b: MutableView<'_>) -> Result<bool> {
    let ah = head(a.recent_actions, a.empty_head_zero)?;
    let bh = head(b.recent_actions, b.empty_head_zero)?;
    Ok(a.confidence.to_bits() == b.confidence.to_bits()
        && a.negative_streak == b.negative_streak && a.anti_loop_threshold == b.anti_loop_threshold
        && a.stagnation_cycles == b.stagnation_cycles
        && a.recent_actions.len() == b.recent_actions.len()
        && a.recent_actions.capacity() == b.recent_actions.capacity() && ah == bh
        && a.recent_actions.iter().eq(b.recent_actions.iter())
        && a.history_size == b.history_size && a.total_cycles == b.total_cycles
        && a.total_eurekas == b.total_eurekas && a.empty_head_zero == b.empty_head_zero)
}
fn copy_mutable(source: MutableView<'_>, grant: usize) -> Result<MutableState> {
    platform()?; mutable_bytes(source)?;
    let needed = mutable_heap(source)?;
    if grant > LIMIT || needed > grant { return Err(C1MetaCogFault::Grant); }
    let original_head = head(source.recent_actions, source.empty_head_zero)?;
    let mut recent_actions = VecDeque::new();
    recent_actions.try_reserve_exact(source.recent_actions.capacity()).map_err(|_| C1MetaCogFault::Allocation)?;
    if recent_actions.capacity() != source.recent_actions.capacity() { return Err(C1MetaCogFault::Capacity); }
    for _ in 0..original_head { recent_actions.push_back(0); recent_actions.pop_front(); }
    for &action in source.recent_actions { recent_actions.push_back(action); }
    let result = MutableState { confidence: source.confidence, negative_streak: source.negative_streak,
        anti_loop_threshold: source.anti_loop_threshold, stagnation_cycles: source.stagnation_cycles,
        recent_actions, history_size: source.history_size, total_cycles: source.total_cycles,
        total_eurekas: source.total_eurekas, empty_head_zero: source.empty_head_zero };
    if !same_mutable(source, result.view())? { return Err(C1MetaCogFault::Values); }
    Ok(result)
}
fn exact_buffer<T>(capacity: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(capacity).map_err(|_| C1MetaCogFault::Allocation)?;
    if result.capacity() != capacity { return Err(C1MetaCogFault::Capacity); }
    Ok(result)
}

impl C1MetaCogCheckpoint {
    pub(crate) fn capture_at_c93(live: &mut MetaCog, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1MetaCogFault::Cycle); }
        let needs = checkpoint_needs(live)?;
        if grant > LIMIT || needs.heap_request > grant { return Err(C1MetaCogFault::Grant); }
        let owner = live as *const MetaCog;
        let saved = copy_mutable(view(live), mutable_heap(view(live))?)?;
        let retained_bytes = observer_bytes(live, Mode::Count)?;
        let words = observer_identity_words(live)?;
        let mut observer_image = exact_buffer::<u8>(retained_bytes)?;
        observer_image.resize(retained_bytes, 0);
        observer_bytes(live, Mode::Write(&mut observer_image))?;
        let mut observer_identities = exact_buffer::<usize>(words)?;
        observer::visit_identities(live, &mut |address| {
            if observer_identities.len() >= words { return Err(C1MetaCogFault::Image); }
            observer_identities.push(address); Ok(())
        })?;
        if observer_identities.len() != words || !same_mutable(saved.view(), view(live))? {
            return Err(C1MetaCogFault::Values);
        }
        let result = Self { owner, saved, observer_image, observer_identities,
            heap_request: needs.heap_request };
        // Arm only after every fallible allocation and source check. Later outer
        // capture failure still terminates the attempt; there is no unseal path.
        live.c1_control.owner = owner as usize;
        live.c1_control.phase = Phase::Sealed;
        Ok(result)
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    fn check_seal(&self, live: &MetaCog) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live) || live.c1_control.owner != self.owner as usize {
            return Err(C1MetaCogFault::Owner);
        }
        match live.c1_control.phase {
            Phase::Sealed => Ok(()), Phase::Violated => Err(C1MetaCogFault::ObserverWrite),
            Phase::Unsealed => Err(C1MetaCogFault::Seal),
        }
    }
    fn check_retained(&self, live: &MetaCog) -> Result<()> {
        self.check_seal(live)?;
        observer_bytes(live, Mode::Compare(&self.observer_image))?;
        let mut position = 0;
        observer::visit_identities(live, &mut |address| {
            if self.observer_identities.get(position) != Some(&address) { return Err(C1MetaCogFault::Values); }
            position = add(position, 1)?; Ok(())
        })?;
        if position != self.observer_identities.len() { return Err(C1MetaCogFault::Values); }
        Ok(())
    }
    pub(crate) fn image_bytes(&self) -> Result<usize> {
        add(mutable_bytes(self.saved.view())?, self.observer_image.len())
    }
    fn encode_saved(&self, mode: Mode<'_>) -> Result<usize> {
        let mut out = Wire { mode, position: 0 };
        encode_mutable(self.saved.view(), &mut out)?; out.put(&self.observer_image)?; out.finish()
    }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.encode_saved(Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, live: &MetaCog) -> Result<usize> {
        self.check_retained(live)?;
        add(mutable_bytes(view(live))?, self.observer_image.len())
    }
    fn encode_current(&self, live: &MetaCog, mode: Mode<'_>) -> Result<usize> {
        self.check_retained(live)?;
        let mut out = Wire { mode, position: 0 };
        encode_mutable(view(live), &mut out)?;
        observer::encode_retained(live, &mut out)?; out.finish()
    }
    pub(crate) fn current_image<'out>(&self, live: &MetaCog, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.encode_current(live, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &MetaCog) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame_identity_words(&self, live: &MetaCog) -> Result<usize> {
        self.check_retained(live)?;
        add(1, self.observer_identities.len())
    }
    pub(crate) fn current_frame<'out>(&self, live: &MetaCog, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)?
            || identities.len() != self.current_frame_identity_words(live)? {
            return Err(C1MetaCogFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1MCFR01")?; header.word(self.heap_request)?;
        header.word(current)?; header.word(saved)?; header.finish()?;
        let (now, before) = values.split_at_mut(current);
        self.encode_current(live, Mode::Write(now))?;
        self.encode_saved(Mode::Write(before))?;
        identities[0] = live as *const MetaCog as usize;
        let mut position = 1;
        observer::visit_identities(live, &mut |address| {
            *identities.get_mut(position).ok_or(C1MetaCogFault::Image)? = address;
            position = add(position, 1)?; Ok(())
        })?;
        if position != identities.len() { return Err(C1MetaCogFault::Image); }
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &MetaCog, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1MetaCogFault::Cycle); }
        self.matches(live)
    }
    fn matches(&self, live: &MetaCog) -> Result<()> {
        self.check_retained(live)?;
        if !same_mutable(self.saved.view(), view(live))? { return Err(C1MetaCogFault::Values); }
        Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedMetaCog<'_>> {
        self.encode_saved(Mode::Compare(section))?;
        let values = copy_mutable(self.saved.view(), grant)?;
        let heap_request = mutable_heap(values.view())?;
        Ok(C1StagedMetaCog { baseline: self, values, heap_request })
    }
}
impl<'a> C1StagedMetaCog<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut MetaCog, cycle: usize) -> Result<C1BoundMetaCogRestore<'a>> {
        if cycle != 95 { return Err(C1MetaCogFault::Cycle); }
        self.baseline.check_retained(target)?;
        mutable_bytes(view(target))?; mutable_heap(view(target))?;
        Ok(C1BoundMetaCogRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundMetaCogRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_retained(self.target)?;
        mutable_bytes(view(self.target))?; mutable_heap(view(self.target))?;
        if !same_mutable(self.baseline.saved.view(), self.values.view())? { return Err(C1MetaCogFault::Values); }
        let MutableState { confidence, negative_streak, anti_loop_threshold, stagnation_cycles,
            recent_actions, history_size, total_cycles, total_eurekas, empty_head_zero } = self.values;
        self.target.confidence = confidence;
        self.target.negative_streak = negative_streak;
        self.target.anti_loop_threshold = anti_loop_threshold;
        self.target.stagnation_cycles = stagnation_cycles;
        self.target.recent_actions = recent_actions;
        self.target.history_size = history_size;
        self.target.total_cycles = total_cycles;
        self.target.total_eurekas = total_eurekas;
        self.target.c1_control.empty_actions_head_zero = empty_head_zero;
        // Observer, pending vector and their opaque allocations/hasher remain
        // in this exact original owner. No unseal, drop, clone or replacement.
        self.baseline.matches(self.target)
    }
}

#[cfg(test)]
mod tests;
