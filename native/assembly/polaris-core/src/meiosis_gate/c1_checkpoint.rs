//! Option<MeiosisGate> rewind; source proposal, native qualification NOT_RUN.
//! Restores presence, histories and status without evaluating replication gates.
//! Deque origin/head claims are conditional on the pinned bundled std.
use super::{GateStatus, MeiosisGate, MyelinJump};
use std::collections::VecDeque;
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
const MAGIC: &[u8; 8] = b"C1MEI001";
type Result<T> = std::result::Result<T, C1MeiosisFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1MeiosisFault {
    Platform, Cycle, Owner, UnknownEmptyHead, Head, Overflow, Grant,
    Allocation, Capacity, Image, Values,
}

/// Native construction, whole-owner clone and completed native clear produce
/// head zero in the pinned std. Deserialization has no such witness. Typed
/// checkpoint copying preserves this bit explicitly, never through Clone.
pub(super) struct C1EmptyOrigin(bool);
impl C1EmptyOrigin {
    pub(super) fn native() -> Self { Self(true) }
    pub(super) fn unknown() -> Self { Self(false) }
}
impl Default for C1EmptyOrigin { fn default() -> Self { Self::unknown() } }
impl Clone for C1EmptyOrigin { fn clone(&self) -> Self { Self::native() } }

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1MeiosisNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}
pub(crate) struct C1MeiosisCheckpoint {
    owner: *const Option<MeiosisGate>,
    values: Option<MeiosisGate>,
    bytes: Vec<u8>,
    heap_request: usize,
}
pub(crate) struct C1StagedMeiosis<'a> {
    baseline: &'a C1MeiosisCheckpoint,
    values: Option<MeiosisGate>,
    heap_request: usize,
}
pub(crate) struct C1BoundMeiosisRestore<'a> {
    baseline: &'a C1MeiosisCheckpoint,
    target: &'a mut Option<MeiosisGate>,
    values: Option<MeiosisGate>,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1MeiosisFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1MeiosisFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1MeiosisFault::Platform);
    }
    Ok(())
}
fn head<T>(queue: &VecDeque<T>, origin: &C1EmptyOrigin) -> Result<usize> {
    if queue.is_empty() {
        return if queue.capacity() == 0 || origin.0 { Ok(0) }
            else { Err(C1MeiosisFault::UnknownEmptyHead) };
    }
    let (first, second) = queue.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1MeiosisFault::Head)?;
    let width = size_of::<T>();
    if width == 0 || offset % width != 0 || offset / width >= queue.capacity() {
        return Err(C1MeiosisFault::Head);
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
                .ok_or(C1MeiosisFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) { return Err(C1MeiosisFault::Image); }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1MeiosisFault::Overflow)?.to_le_bytes())
    }
    fn float(&mut self, value: f32) -> Result<()> { self.put(&value.to_bits().to_le_bytes()) }
    fn string(&mut self, value: &String) -> Result<()> {
        self.word(value.len())?; self.word(value.capacity())?; self.put(value.as_bytes())
    }
    fn queue_header<T>(&mut self, value: &VecDeque<T>, origin: &C1EmptyOrigin) -> Result<()> {
        self.word(value.len())?; self.word(value.capacity())?; self.word(head(value, origin)?)?;
        self.put(&[u8::from(origin.0)])
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode {
            Mode::Count => self.position, Mode::Write(out) => out.len(),
            Mode::Compare(input) => input.len(),
        };
        if self.position != length { return Err(C1MeiosisFault::Image); }
        Ok(length)
    }
}

fn status(value: &GateStatus, out: &mut Wire<'_>) -> Result<()> {
    match value {
        GateStatus::Closed { reason } => {
            out.put(&[0])?; out.word(1)?; out.string(reason)
        },
        GateStatus::Open { silence_cycles, plateau_hypotheses, myelin } => {
            out.put(&[1])?; out.word(3)?; out.word(*silence_cycles)?;
            out.word(*plateau_hypotheses)?; out.float(*myelin)
        },
    }
}
fn jump(value: &MyelinJump, out: &mut Wire<'_>) -> Result<()> {
    let MyelinJump { cycle, from_myelin, to_myelin, delta } = value;
    out.word(4)?; out.word(*cycle)?;
    out.float(*from_myelin)?; out.float(*to_myelin)?; out.float(*delta)
}
fn encode(value: &Option<MeiosisGate>, mode: Mode<'_>) -> Result<usize> {
    let mut out = Wire { mode, position: 0 };
    out.put(MAGIC)?; out.word(64)?; out.word(2)?;
    match value {
        None => out.put(&[0])?,
        Some(gate) => {
            let MeiosisGate { quarantine_silence_cycles, total_quarantine_events,
                myelin_at_hypothesis, c1_myelin_empty_head_zero,
                recent_jumps, c1_jumps_empty_head_zero, last_cycle,
                last_myelin, last_status, gate_open_count } = gate;
            out.put(&[1])?; out.word(10)?;
            out.word(*quarantine_silence_cycles)?;
            out.put(&total_quarantine_events.to_le_bytes())?;
            out.queue_header(myelin_at_hypothesis, c1_myelin_empty_head_zero)?;
            for &(cycle, myelin) in myelin_at_hypothesis { out.word(cycle)?; out.float(myelin)?; }
            out.queue_header(recent_jumps, c1_jumps_empty_head_zero)?;
            for value in recent_jumps { jump(value, &mut out)?; }
            out.word(*last_cycle)?; out.float(*last_myelin)?; status(last_status, &mut out)?;
            out.put(&gate_open_count.to_le_bytes())?;
        },
    }
    out.finish()
}
fn owned_heap(value: &Option<MeiosisGate>) -> Result<usize> {
    match value {
        None => Ok(0),
        Some(gate) => {
            let queues = add(allocation::<(usize, f32)>(gate.myelin_at_hypothesis.capacity())?,
                allocation::<MyelinJump>(gate.recent_jumps.capacity())?)?;
            let reason = match &gate.last_status {
                GateStatus::Closed { reason } => reason.capacity(),
                GateStatus::Open { silence_cycles: _, plateau_hypotheses: _, myelin: _ } => 0,
            };
            add(queues, reason)
        },
    }
}
pub(crate) fn checkpoint_needs(live: &Option<MeiosisGate>) -> Result<C1MeiosisNeeds> {
    platform()?;
    let image_bytes = encode(live, Mode::Count)?;
    Ok(C1MeiosisNeeds { heap_request: add(owned_heap(live)?, image_bytes)?, image_bytes })
}
fn exact_buffer<T>(capacity: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(capacity).map_err(|_| C1MeiosisFault::Allocation)?;
    if result.capacity() != capacity { return Err(C1MeiosisFault::Capacity); }
    Ok(result)
}
fn copy_status(source: &GateStatus) -> Result<GateStatus> {
    match source {
        GateStatus::Closed { reason } => {
            let mut value = String::new();
            value.try_reserve_exact(reason.capacity()).map_err(|_| C1MeiosisFault::Allocation)?;
            if value.capacity() != reason.capacity() { return Err(C1MeiosisFault::Capacity); }
            value.push_str(reason);
            Ok(GateStatus::Closed { reason: value })
        },
        GateStatus::Open { silence_cycles, plateau_hypotheses, myelin } => {
            Ok(GateStatus::Open { silence_cycles: *silence_cycles,
                plateau_hypotheses: *plateau_hypotheses, myelin: *myelin })
        },
    }
}
fn copy_jump(source: &MyelinJump) -> MyelinJump {
    let MyelinJump { cycle, from_myelin, to_myelin, delta } = source;
    MyelinJump { cycle: *cycle, from_myelin: *from_myelin, to_myelin: *to_myelin, delta: *delta }
}
/// Only instantiated for the two concrete scalar-only element types above.
/// Temporary head-advance elements use field copies; no native writer or Clone.
fn copy_queue<T>(source: &VecDeque<T>, origin: &C1EmptyOrigin,
    mut element: impl FnMut(&T) -> T) -> Result<VecDeque<T>>
{
    let original_head = head(source, origin)?;
    let mut result = VecDeque::new();
    result.try_reserve_exact(source.capacity()).map_err(|_| C1MeiosisFault::Allocation)?;
    if result.capacity() != source.capacity() { return Err(C1MeiosisFault::Capacity); }
    if original_head != 0 {
        let first = source.front().ok_or(C1MeiosisFault::Head)?;
        for _ in 0..original_head { result.push_back(element(first)); result.pop_front(); }
    }
    for value in source { result.push_back(element(value)); }
    if head(&result, origin)? != original_head { return Err(C1MeiosisFault::Head); }
    Ok(result)
}
fn copy_values(source: &Option<MeiosisGate>, grant: usize) -> Result<Option<MeiosisGate>> {
    platform()?; encode(source, Mode::Count)?;
    if grant > LIMIT || owned_heap(source)? > grant { return Err(C1MeiosisFault::Grant); }
    match source {
        None => Ok(None),
        Some(gate) => {
            let MeiosisGate { quarantine_silence_cycles, total_quarantine_events,
                myelin_at_hypothesis, c1_myelin_empty_head_zero,
                recent_jumps, c1_jumps_empty_head_zero, last_cycle,
                last_myelin, last_status, gate_open_count } = gate;
            Ok(Some(MeiosisGate {
                quarantine_silence_cycles: *quarantine_silence_cycles,
                total_quarantine_events: *total_quarantine_events,
                myelin_at_hypothesis: copy_queue(myelin_at_hypothesis, c1_myelin_empty_head_zero,
                    |&(cycle, myelin)| (cycle, myelin))?,
                c1_myelin_empty_head_zero: C1EmptyOrigin(c1_myelin_empty_head_zero.0),
                recent_jumps: copy_queue(recent_jumps, c1_jumps_empty_head_zero, copy_jump)?,
                c1_jumps_empty_head_zero: C1EmptyOrigin(c1_jumps_empty_head_zero.0),
                last_cycle: *last_cycle, last_myelin: *last_myelin,
                last_status: copy_status(last_status)?, gate_open_count: *gate_open_count,
            }))
        },
    }
}

impl C1MeiosisCheckpoint {
    pub(crate) fn capture_at_c93(live: &Option<MeiosisGate>, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1MeiosisFault::Cycle); }
        let needs = checkpoint_needs(live)?;
        if grant > LIMIT || needs.heap_request > grant { return Err(C1MeiosisFault::Grant); }
        let values = copy_values(live, owned_heap(live)?)?;
        let mut bytes = exact_buffer::<u8>(needs.image_bytes)?;
        bytes.resize(needs.image_bytes, 0);
        encode(live, Mode::Write(&mut bytes))?;
        encode(&values, Mode::Compare(&bytes))?;
        Ok(Self { owner: live as *const Option<MeiosisGate>, values, bytes,
            heap_request: needs.heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    fn check_owner(&self, live: &Option<MeiosisGate>) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live as *const Option<MeiosisGate>) { return Err(C1MeiosisFault::Owner); }
        Ok(())
    }
    fn check_saved(&self) -> Result<()> {
        platform()?;
        encode(&self.values, Mode::Compare(&self.bytes))?;
        if self.bytes.len() != self.bytes.capacity()
            || add(owned_heap(&self.values)?, self.bytes.capacity())? != self.heap_request {
            return Err(C1MeiosisFault::Values);
        }
        Ok(())
    }
    pub(crate) fn image_bytes(&self) -> Result<usize> { self.check_saved()?; Ok(self.bytes.len()) }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.check_saved()?; encode(&self.values, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, live: &Option<MeiosisGate>) -> Result<usize> {
        self.check_owner(live)?; owned_heap(live)?; encode(live, Mode::Count)
    }
    pub(crate) fn current_image<'out>(&self, live: &Option<MeiosisGate>, out: &'out mut [u8])
        -> Result<&'out [u8]>
    {
        self.current_image_bytes(live)?; encode(live, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &Option<MeiosisGate>) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'out>(&self, live: &Option<MeiosisGate>, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        let current = self.current_image_bytes(live)?; let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != 1 {
            return Err(C1MeiosisFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1MEFR01")?; header.word(self.heap_request)?;
        header.word(current)?; header.word(saved)?; header.finish()?;
        let (now, before) = values.split_at_mut(current);
        encode(live, Mode::Write(now))?; encode(&self.values, Mode::Write(before))?;
        identities[0] = live as *const Option<MeiosisGate> as usize;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &Option<MeiosisGate>, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1MeiosisFault::Cycle); }
        self.check_owner(live)?; self.check_saved()?; owned_heap(live)?;
        encode(live, Mode::Compare(&self.bytes))?; Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedMeiosis<'_>> {
        self.check_saved()?;
        if section != self.bytes.as_slice() { return Err(C1MeiosisFault::Image); }
        let heap_request = owned_heap(&self.values)?;
        let values = copy_values(&self.values, grant)?;
        encode(&values, Mode::Compare(&self.bytes))?;
        Ok(C1StagedMeiosis { baseline: self, values, heap_request })
    }
}
impl<'a> C1StagedMeiosis<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut Option<MeiosisGate>, cycle: usize)
        -> Result<C1BoundMeiosisRestore<'a>>
    {
        if cycle != 95 { return Err(C1MeiosisFault::Cycle); }
        self.baseline.check_owner(target)?; self.baseline.check_saved()?;
        owned_heap(target)?; encode(target, Mode::Count)?;
        Ok(C1BoundMeiosisRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundMeiosisRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.target)?; self.baseline.check_saved()?;
        owned_heap(self.target)?; encode(self.target, Mode::Count)?;
        encode(&self.values, Mode::Compare(&self.baseline.bytes))?;
        // Presence and all declared fields move together; no evaluation, reset,
        // birth or new allocation. The common caller restores cycle last.
        *self.target = self.values;
        encode(self.target, Mode::Compare(&self.baseline.bytes))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
