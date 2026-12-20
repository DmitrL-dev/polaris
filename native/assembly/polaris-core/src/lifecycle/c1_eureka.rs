//! Eureka pair checkpoint source candidate; native qualification NOT_RUN.
//! Values/capacities/heads are conditional on pinned std; no birth authority.
use super::EurekaCalibrator;
use std::collections::VecDeque;
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
type Result<T> = std::result::Result<T, C1EurekaFault>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1EurekaFault {
    Platform, Cycle, Owner, UnknownEmptyHead, Head, Overflow, Grant,
    Allocation, Capacity, Image, Values,
}
/// Knowledge of an empty head, not a replacement for observing a nonempty head.
/// Whole-owner Clone gets a new head-zero deque in the pinned std. Typed
/// checkpoint copy preserves the Option literally instead of invoking Clone.
#[derive(Debug)]
pub(super) struct C1EurekaOrigin(Option<usize>);
impl C1EurekaOrigin {
    pub(super) fn native() -> Self { Self(Some(0)) }
    pub(super) fn unknown() -> Self { Self(None) }
    pub(super) fn track_last_pop<T>(&mut self, queue: &VecDeque<T>) {
        if queue.len() == 1 {
            self.0 = observed_head(queue).ok().and_then(|h| h.checked_add(1))
                .map(|next| next % queue.capacity());
        }
    }
}
impl Default for C1EurekaOrigin { fn default() -> Self { Self::unknown() } }
impl Clone for C1EurekaOrigin { fn clone(&self) -> Self { Self::native() } }
#[derive(Clone, Copy, Debug)]
pub(crate) struct C1EurekaNeeds { pub(crate) heap_request: usize, pub(crate) image_bytes: usize }
struct Values { cal: EurekaCalibrator, cycles: VecDeque<usize>, origin: C1EurekaOrigin }
pub(crate) struct C1EurekaCheckpoint {
    owners: [usize; 3], values: Values, bytes: Vec<u8>, heap_request: usize,
}
pub(crate) struct C1StagedEureka<'a> {
    baseline: &'a C1EurekaCheckpoint, values: Values, heap_request: usize,
}
pub(crate) struct C1BoundEurekaRestore<'a> {
    baseline: &'a C1EurekaCheckpoint, cal: &'a mut EurekaCalibrator,
    cycles: &'a mut VecDeque<usize>, origin: &'a mut C1EurekaOrigin, values: Values,
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1EurekaFault::Overflow)
}
fn allocation<T>(capacity: usize) -> Result<usize> {
    capacity.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1EurekaFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1EurekaFault::Platform);
    }
    Ok(())
}
fn identities(cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin) -> [usize; 3] {
    [cal as *const EurekaCalibrator as usize, cycles as *const VecDeque<usize> as usize,
        origin as *const C1EurekaOrigin as usize]
}
fn observed_head<T>(queue: &VecDeque<T>) -> Result<usize> {
    platform()?;
    if queue.is_empty() { return Err(C1EurekaFault::Head); }
    let (first, second) = queue.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1EurekaFault::Head)?;
    let width = size_of::<T>();
    if width == 0 || offset % width != 0 || offset / width >= queue.capacity() {
        return Err(C1EurekaFault::Head);
    }
    Ok(offset / width)
}
fn head<T>(queue: &VecDeque<T>, origin: &C1EurekaOrigin) -> Result<usize> {
    if let Some(h) = origin.0 {
        if (queue.capacity() == 0 && h != 0) || (queue.capacity() != 0 && h >= queue.capacity()) {
            return Err(C1EurekaFault::Head);
        }
    }
    if !queue.is_empty() { return observed_head(queue); }
    if queue.capacity() == 0 { return Ok(0); }
    origin.0.ok_or(C1EurekaFault::UnknownEmptyHead)
}
enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1EurekaFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => if input.get(self.position..end) != Some(bytes) {
                return Err(C1EurekaFault::Image);
            },
        }
        self.position = end; Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1EurekaFault::Overflow)?.to_le_bytes())
    }
    fn origin(&mut self, origin: &C1EurekaOrigin) -> Result<()> {
        match origin.0 { None => self.put(&[0]), Some(h) => { self.put(&[1])?; self.word(h) } }
    }
    fn queue<T>(&mut self, queue: &VecDeque<T>, origin: &C1EurekaOrigin) -> Result<()> {
        self.word(queue.len())?; self.word(queue.capacity())?;
        self.word(head(queue, origin)?)?; self.origin(origin)
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode { Mode::Count => self.position,
            Mode::Write(out) => out.len(), Mode::Compare(input) => input.len() };
        if self.position != length { return Err(C1EurekaFault::Image); }
        Ok(length)
    }
}
fn encode(cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin,
    mode: Mode<'_>) -> Result<usize>
{
    let EurekaCalibrator { recent, cap, c1_recent_origin } = cal;
    let mut out = Wire { mode, position: 0 };
    out.put(b"C1EUR001")?; out.word(64)?; out.word(3)?;
    out.word(*cap)?; out.queue(recent, c1_recent_origin)?;
    for &value in recent { out.put(&value.to_bits().to_le_bytes())?; }
    out.queue(cycles, origin)?;
    for &value in cycles { out.word(value)?; }
    out.finish()
}
fn heap(cal: &EurekaCalibrator, cycles: &VecDeque<usize>) -> Result<usize> {
    add(allocation::<f32>(cal.recent.capacity())?, allocation::<usize>(cycles.capacity())?)
}
pub(crate) fn checkpoint_needs(cal: &EurekaCalibrator, cycles: &VecDeque<usize>,
    origin: &C1EurekaOrigin) -> Result<C1EurekaNeeds>
{
    platform()?; let image_bytes = encode(cal, cycles, origin, Mode::Count)?;
    Ok(C1EurekaNeeds { heap_request: add(heap(cal, cycles)?, image_bytes)?, image_bytes })
}
fn exact_buffer<T>(capacity: usize) -> Result<Vec<T>> {
    let mut out = Vec::new(); out.try_reserve_exact(capacity).map_err(|_| C1EurekaFault::Allocation)?;
    if out.capacity() != capacity { return Err(C1EurekaFault::Capacity); }
    Ok(out)
}
/// Concrete scalar queues only. Dummy advancement also supports known nonzero
/// empty heads without reading a nonexistent element or mutating the source.
fn copy_queue<T: Copy>(source: &VecDeque<T>, origin: &C1EurekaOrigin, dummy: T) -> Result<VecDeque<T>> {
    let h = head(source, origin)?;
    let mut out = VecDeque::new();
    out.try_reserve_exact(source.capacity()).map_err(|_| C1EurekaFault::Allocation)?;
    if out.capacity() != source.capacity() { return Err(C1EurekaFault::Capacity); }
    for _ in 0..h { out.push_back(dummy); out.pop_front(); }
    for &value in source { out.push_back(value); }
    if head(&out, origin)? != h { return Err(C1EurekaFault::Head); }
    Ok(out)
}
fn copy_values(cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin,
    grant: usize) -> Result<Values>
{
    platform()?; encode(cal, cycles, origin, Mode::Count)?;
    if grant > LIMIT || heap(cal, cycles)? > grant { return Err(C1EurekaFault::Grant); }
    let EurekaCalibrator { recent, cap, c1_recent_origin } = cal;
    Ok(Values {
        cal: EurekaCalibrator { recent: copy_queue(recent, c1_recent_origin, 0.0)?, cap: *cap,
            c1_recent_origin: C1EurekaOrigin(c1_recent_origin.0) },
        cycles: copy_queue(cycles, origin, 0)?, origin: C1EurekaOrigin(origin.0),
    })
}
impl C1EurekaCheckpoint {
    pub(crate) fn capture_at_c93(cal: &EurekaCalibrator, cycles: &VecDeque<usize>,
        origin: &C1EurekaOrigin, cycle: usize, grant: usize) -> Result<Self>
    {
        if cycle != 93 { return Err(C1EurekaFault::Cycle); }
        let needs = checkpoint_needs(cal, cycles, origin)?;
        if grant > LIMIT || needs.heap_request > grant { return Err(C1EurekaFault::Grant); }
        let values = copy_values(cal, cycles, origin, heap(cal, cycles)?)?;
        let mut bytes = exact_buffer::<u8>(needs.image_bytes)?; bytes.resize(needs.image_bytes, 0);
        encode(cal, cycles, origin, Mode::Write(&mut bytes))?;
        encode(&values.cal, &values.cycles, &values.origin, Mode::Compare(&bytes))?;
        Ok(Self { owners: identities(cal, cycles, origin), values, bytes, heap_request: needs.heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    fn check_owner(&self, cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin) -> Result<()> {
        platform()?;
        if self.owners != identities(cal, cycles, origin) { return Err(C1EurekaFault::Owner); }
        Ok(())
    }
    fn check_saved(&self) -> Result<()> {
        platform()?;
        encode(&self.values.cal, &self.values.cycles, &self.values.origin, Mode::Compare(&self.bytes))?;
        if self.bytes.capacity() != self.bytes.len()
            || add(heap(&self.values.cal, &self.values.cycles)?, self.bytes.capacity())? != self.heap_request {
            return Err(C1EurekaFault::Values);
        }
        Ok(())
    }
    pub(crate) fn image_bytes(&self) -> Result<usize> { self.check_saved()?; Ok(self.bytes.len()) }
    pub(crate) fn canonical_bytes<'a>(&self, out: &'a mut [u8]) -> Result<&'a [u8]> {
        self.check_saved()?;
        encode(&self.values.cal, &self.values.cycles, &self.values.origin, Mode::Write(out))?; Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin) -> Result<usize> {
        self.check_owner(cal, cycles, origin)?; heap(cal, cycles)?; encode(cal, cycles, origin, Mode::Count)
    }
    pub(crate) fn current_frame_bytes(&self, cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin) -> Result<usize> {
        add(32, add(self.current_image_bytes(cal, cycles, origin)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'a>(&self, cal: &EurekaCalibrator, cycles: &VecDeque<usize>,
        origin: &C1EurekaOrigin, out: &'a mut [u8], ids: &'a mut [usize]) -> Result<(&'a [u8], &'a [usize])>
    {
        let now = self.current_image_bytes(cal, cycles, origin)?; let saved = self.image_bytes()?;
        if out.len() != add(32, add(now, saved)?)? || ids.len() != 3 { return Err(C1EurekaFault::Image); }
        let (header, rest) = out.split_at_mut(32);
        let mut wire = Wire { mode: Mode::Write(header), position: 0 };
        wire.put(b"C1EUFR01")?; wire.word(self.heap_request)?; wire.word(now)?; wire.word(saved)?; wire.finish()?;
        let (current, baseline) = rest.split_at_mut(now);
        encode(cal, cycles, origin, Mode::Write(current))?;
        encode(&self.values.cal, &self.values.cycles, &self.values.origin, Mode::Write(baseline))?;
        ids.copy_from_slice(&identities(cal, cycles, origin)); Ok((out, ids))
    }
    pub(crate) fn verify_c93(&self, cal: &EurekaCalibrator, cycles: &VecDeque<usize>, origin: &C1EurekaOrigin, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1EurekaFault::Cycle); }
        self.check_owner(cal, cycles, origin)?; self.check_saved()?; heap(cal, cycles)?;
        encode(cal, cycles, origin, Mode::Compare(&self.bytes))?; Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedEureka<'_>> {
        self.check_saved()?;
        if section != self.bytes.as_slice() { return Err(C1EurekaFault::Image); }
        let h = heap(&self.values.cal, &self.values.cycles)?;
        let values = copy_values(&self.values.cal, &self.values.cycles, &self.values.origin, grant)?;
        encode(&values.cal, &values.cycles, &values.origin, Mode::Compare(&self.bytes))?;
        Ok(C1StagedEureka { baseline: self, values, heap_request: h })
    }
}
impl<'a> C1StagedEureka<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, cal: &'a mut EurekaCalibrator, cycles: &'a mut VecDeque<usize>,
        origin: &'a mut C1EurekaOrigin, cycle: usize) -> Result<C1BoundEurekaRestore<'a>>
    {
        if cycle != 95 { return Err(C1EurekaFault::Cycle); }
        self.baseline.check_owner(cal, cycles, origin)?; self.baseline.check_saved()?;
        heap(cal, cycles)?; encode(cal, cycles, origin, Mode::Count)?;
        Ok(C1BoundEurekaRestore { baseline: self.baseline, cal, cycles, origin, values: self.values })
    }
}
impl C1BoundEurekaRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.cal, self.cycles, self.origin)?; self.baseline.check_saved()?;
        heap(self.cal, self.cycles)?; encode(self.cal, self.cycles, self.origin, Mode::Count)?;
        encode(&self.values.cal, &self.values.cycles, &self.values.origin, Mode::Compare(&self.baseline.bytes))?;
        *self.cal = self.values.cal; *self.cycles = self.values.cycles; *self.origin = self.values.origin;
        encode(self.cal, self.cycles, self.origin, Mode::Compare(&self.baseline.bytes))?; Ok(())
    }
}
#[cfg(test)]
mod tests;
