//! Exact CEP values in the retained original. Check deque geometry before use.
use super::{CepMeasurement, CompressionEfficiency};
use std::collections::VecDeque;
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
type Result<T> = std::result::Result<T, C1CepFault>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1CepFault {
    Platform, Cycle, Owner, UnknownEmptyHead, Head, Overflow, Grant,
    Allocation, Capacity, Image, Values,
}

/// Only empty-head knowledge. Native measure's push followed by pop at len>1000
/// cannot empty the queue. A new emptying/replacement writer needs an origin audit.
/// The Option is retained literally by checkpoint copies, never via Clone.
pub(super) struct C1CepOrigin(Option<usize>);
impl C1CepOrigin {
    pub(super) fn native() -> Self { Self(Some(0)) }
}
impl Default for C1CepOrigin { fn default() -> Self { Self(None) } }
impl Clone for C1CepOrigin {
    // Pinned std VecDeque::clone creates contiguous head-zero storage. This
    // metadata carries no old pointer, checkpoint or right to resume a birth.
    fn clone(&self) -> Self { Self::native() }
}

pub(crate) struct C1CepNeeds { pub(crate) heap_request: usize, pub(crate) image_bytes: usize }
struct Values {
    history: VecDeque<CepMeasurement>,
    best_efficiency: u32,
    sum_eff: u32,
    n_measurements: u64,
    origin: Option<usize>,
}
struct View<'a> {
    history: &'a VecDeque<CepMeasurement>,
    best_efficiency: u32,
    sum_eff: u32,
    n_measurements: u64,
    origin: Option<usize>,
}
fn view(live: &CompressionEfficiency) -> View<'_> {
    let CompressionEfficiency { history, best_efficiency, sum_eff, n_measurements,
        c1_history_origin } = live;
    View { history, best_efficiency: best_efficiency.to_bits(), sum_eff: sum_eff.to_bits(),
        n_measurements: *n_measurements, origin: c1_history_origin.0 }
}
impl Values {
    fn view(&self) -> View<'_> {
        View { history: &self.history, best_efficiency: self.best_efficiency,
            sum_eff: self.sum_eff, n_measurements: self.n_measurements, origin: self.origin }
    }
}

pub(crate) struct C1CepCheckpoint {
    owner: usize,
    saved: Values,
    bytes: Vec<u8>,
    heap_request: usize,
}
pub(crate) struct C1StagedCep<'a> {
    baseline: &'a C1CepCheckpoint,
    values: Values,
    heap_request: usize,
}
pub(crate) struct C1BoundCepRestore<'a> {
    baseline: &'a C1CepCheckpoint,
    target: &'a mut CompressionEfficiency,
    values: Values,
}

fn platform() -> Result<()> {
    if !cfg!(all(any(target_arch = "aarch64", target_arch = "x86_64"),
                 target_pointer_width = "64", target_endian = "little")) {
        return Err(C1CepFault::Platform);
    }
    // as_slices() promises logical order, but the address of an empty slice
    // and the layout of a clone are implementation details of the standard library.
    static COMPATIBLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let compatible = COMPATIBLE.get_or_init(|| {
        let mut q = VecDeque::with_capacity(7);
        if q.capacity() != 7 { return false; }
        let sample = CepMeasurement {cycle:0,model_bits:0.,prediction_bits:0.,
            baseline_bits:0.,efficiency:0.,active_synapses:0};
        for index in 0..7 {
            q.push_back(sample.clone());
            if slice_head(&q).ok() != Some(index) { return false; }
            q.pop_front();
        }
        q.extend(std::iter::repeat_n(sample, 7));
        for index in 0..7 {
            if slice_head(&q).ok() != Some(index) || slice_head(&q.clone()).ok() != Some(0) {
                return false;
            }
            q.rotate_left(1);
        }
        true
    });
    if *compatible { Ok(()) } else { Err(C1CepFault::Platform) }
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1CepFault::Overflow)
}
fn allocation<T>(capacity: usize) -> Result<usize> {
    capacity.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1CepFault::Overflow)
}
fn heap(history: &VecDeque<CepMeasurement>) -> Result<usize> {
    allocation::<CepMeasurement>(history.capacity())
}
fn observed_head(history: &VecDeque<CepMeasurement>) -> Result<usize> {
    platform()?;
    slice_head(history)
}
fn slice_head(history: &VecDeque<CepMeasurement>) -> Result<usize> {
    if history.is_empty() { return Err(C1CepFault::Head); }
    let (first, second) = history.as_slices();
    let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
        .ok_or(C1CepFault::Head)?;
    let width = size_of::<CepMeasurement>();
    if width == 0 || offset % width != 0 || offset / width >= history.capacity() {
        return Err(C1CepFault::Head);
    }
    Ok(offset / width)
}
fn head(history: &VecDeque<CepMeasurement>, origin: Option<usize>) -> Result<usize> {
    if let Some(value) = origin {
        if (history.capacity() == 0 && value != 0)
            || (history.capacity() != 0 && value >= history.capacity()) {
            return Err(C1CepFault::Head);
        }
    }
    if !history.is_empty() { return observed_head(history); }
    if history.capacity() == 0 { return Ok(0); }
    origin.ok_or(C1CepFault::UnknownEmptyHead)
}
enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1CepFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => if input.get(self.position..end) != Some(bytes) {
                return Err(C1CepFault::Image);
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1CepFault::Overflow)?.to_le_bytes())
    }
    fn finish(self) -> Result<usize> {
        let expected = match self.mode { Mode::Count => self.position,
            Mode::Write(out) => out.len(), Mode::Compare(input) => input.len() };
        if self.position != expected { return Err(C1CepFault::Image); }
        Ok(expected)
    }
}
fn encode(source: &View<'_>, mode: Mode<'_>) -> Result<usize> {
    platform()?;
    let h = head(source.history, source.origin)?;
    let mut out = Wire { mode, position: 0 };
    out.put(b"C1CEP001")?; out.word(64)?; out.word(4)?; out.word(6)?;
    out.word(source.history.len())?; out.word(source.history.capacity())?; out.word(h)?;
    match source.origin {
        None => out.put(&[0])?,
        Some(value) => { out.put(&[1])?; out.word(value)?; },
    }
    out.put(&source.best_efficiency.to_le_bytes())?;
    out.put(&source.sum_eff.to_le_bytes())?;
    out.put(&source.n_measurements.to_le_bytes())?;
    for value in source.history {
        let CepMeasurement { cycle, model_bits, prediction_bits, baseline_bits,
            efficiency, active_synapses } = value;
        out.word(*cycle)?;
        out.put(&model_bits.to_bits().to_le_bytes())?;
        out.put(&prediction_bits.to_bits().to_le_bytes())?;
        out.put(&baseline_bits.to_bits().to_le_bytes())?;
        out.put(&efficiency.to_bits().to_le_bytes())?;
        out.word(*active_synapses)?;
    }
    out.finish()
}
fn copy_measurement(source: &CepMeasurement) -> CepMeasurement {
    let CepMeasurement { cycle, model_bits, prediction_bits, baseline_bits,
        efficiency, active_synapses } = source;
    CepMeasurement { cycle: *cycle, model_bits: f32::from_bits(model_bits.to_bits()),
        prediction_bits: f32::from_bits(prediction_bits.to_bits()),
        baseline_bits: f32::from_bits(baseline_bits.to_bits()),
        efficiency: f32::from_bits(efficiency.to_bits()), active_synapses: *active_synapses }
}
fn dummy() -> CepMeasurement {
    CepMeasurement { cycle: 0, model_bits: 0.0, prediction_bits: 0.0,
        baseline_bits: 0.0, efficiency: 0.0, active_synapses: 0 }
}
fn copy_values(source: View<'_>, grant: usize) -> Result<Values> {
    platform()?; encode(&source, Mode::Count)?;
    let requested = heap(source.history)?;
    if grant > LIMIT || requested > grant { return Err(C1CepFault::Grant); }
    let expected_head = head(source.history, source.origin)?;
    let mut history = VecDeque::new();
    history.try_reserve_exact(source.history.capacity()).map_err(|_| C1CepFault::Allocation)?;
    if history.capacity() != source.history.capacity() { return Err(C1CepFault::Capacity); }
    // Advance only owned scratch, including a known nonzero empty head. No
    // source getter/Clone/serde/default or numeric reconstruction is involved.
    for _ in 0..expected_head { history.push_back(dummy()); history.pop_front(); }
    for value in source.history { history.push_back(copy_measurement(value)); }
    if head(&history, source.origin)? != expected_head { return Err(C1CepFault::Head); }
    Ok(Values { history, best_efficiency: source.best_efficiency, sum_eff: source.sum_eff,
        n_measurements: source.n_measurements, origin: source.origin })
}
fn exact_bytes(length: usize) -> Result<Vec<u8>> {
    allocation::<u8>(length)?;
    let mut out = Vec::new();
    out.try_reserve_exact(length).map_err(|_| C1CepFault::Allocation)?;
    if out.capacity() != length { return Err(C1CepFault::Capacity); }
    out.resize(length, 0);
    Ok(out)
}
pub(crate) fn checkpoint_needs(live: &CompressionEfficiency) -> Result<C1CepNeeds> {
    let image_bytes = encode(&view(live), Mode::Count)?;
    Ok(C1CepNeeds { heap_request: add(heap(&live.history)?, image_bytes)?, image_bytes })
}
/// Named local reservation, not an actual native stack or RSS measurement.
pub(crate) fn scratch_inline_bytes() -> Result<usize> {
    add(allocation::<View<'static>>(4)?,
        add(allocation::<Values>(2)?, allocation::<CepMeasurement>(2)?)?)
}
impl C1CepCheckpoint {
    pub(crate) fn capture_at_c93(live: &CompressionEfficiency, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1CepFault::Cycle); }
        let needs = checkpoint_needs(live)?;
        if grant > LIMIT || needs.heap_request > grant { return Err(C1CepFault::Grant); }
        let saved = copy_values(view(live), heap(&live.history)?)?;
        let mut bytes = exact_bytes(needs.image_bytes)?;
        encode(&view(live), Mode::Write(&mut bytes))?;
        encode(&saved.view(), Mode::Compare(&bytes))?;
        Ok(Self { owner: live as *const CompressionEfficiency as usize,
            saved, bytes, heap_request: needs.heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    fn check_owner(&self, live: &CompressionEfficiency) -> Result<()> {
        platform()?;
        if self.owner != live as *const CompressionEfficiency as usize { return Err(C1CepFault::Owner); }
        Ok(())
    }
    fn check_saved(&self) -> Result<()> {
        encode(&self.saved.view(), Mode::Compare(&self.bytes))?;
        if self.bytes.capacity() != self.bytes.len()
            || add(heap(&self.saved.history)?, self.bytes.capacity())? != self.heap_request {
            return Err(C1CepFault::Values);
        }
        Ok(())
    }
    pub(crate) fn image_bytes(&self) -> Result<usize> { self.check_saved()?; Ok(self.bytes.len()) }
    pub(crate) fn canonical_bytes<'o>(&self, out: &'o mut [u8]) -> Result<&'o [u8]> {
        self.check_saved()?;
        encode(&self.saved.view(), Mode::Write(out))?;
        Ok(out)
    }
    pub(crate) fn current_image_bytes(&self, live: &CompressionEfficiency) -> Result<usize> {
        self.check_owner(live)?; heap(&live.history)?;
        encode(&view(live), Mode::Count)
    }
    pub(crate) fn current_frame_bytes(&self, live: &CompressionEfficiency) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'o>(&self, live: &CompressionEfficiency, out: &'o mut [u8],
        identities: &'o mut [usize]) -> Result<(&'o [u8], &'o [usize])>
    {
        let now = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(now, saved)?)? || identities.len() != 1 { return Err(C1CepFault::Image); }
        let (header, images) = out.split_at_mut(32);
        let mut wire = Wire { mode: Mode::Write(header), position: 0 };
        wire.put(b"C1CPFR01")?; wire.word(self.heap_request)?; wire.word(now)?; wire.word(saved)?;
        wire.finish()?;
        let (current, baseline) = images.split_at_mut(now);
        encode(&view(live), Mode::Write(current))?;
        encode(&self.saved.view(), Mode::Write(baseline))?;
        identities[0] = live as *const CompressionEfficiency as usize;
        Ok((out, identities))
    }
    fn matches(&self, live: &CompressionEfficiency) -> Result<()> {
        self.check_owner(live)?; self.check_saved()?; heap(&live.history)?;
        encode(&view(live), Mode::Compare(&self.bytes))?;
        Ok(())
    }
    pub(crate) fn verify_c93(&self, live: &CompressionEfficiency, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1CepFault::Cycle); }
        self.matches(live)
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedCep<'_>> {
        self.check_saved()?;
        if section != self.bytes.as_slice() { return Err(C1CepFault::Image); }
        let values = copy_values(self.saved.view(), grant)?;
        encode(&values.view(), Mode::Compare(&self.bytes))?;
        let heap_request = heap(&values.history)?;
        Ok(C1StagedCep { baseline: self, values, heap_request })
    }
}
impl<'a> C1StagedCep<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut CompressionEfficiency, cycle: usize) -> Result<C1BoundCepRestore<'a>> {
        if cycle != 95 { return Err(C1CepFault::Cycle); }
        self.baseline.check_owner(target)?; self.baseline.check_saved()?;
        self.baseline.current_image_bytes(target)?;
        Ok(C1BoundCepRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundCepRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        let Self { baseline, target, values } = self;
        baseline.check_owner(target)?; baseline.check_saved()?;
        baseline.current_image_bytes(target)?;
        encode(&values.view(), Mode::Compare(&baseline.bytes))?;
        let Values { history, best_efficiency, sum_eff, n_measurements, origin } = values;
        target.history = history;
        target.best_efficiency = f32::from_bits(best_efficiency);
        target.sum_eff = f32::from_bits(sum_eff);
        target.n_measurements = n_measurements;
        target.c1_history_origin = C1CepOrigin(origin);
        // No allocation/callback/native getter after the first value write.
        // A fresh comparison failure is terminal through outer preparation.
        baseline.matches(target)
    }
}

#[cfg(test)]
mod tests;
