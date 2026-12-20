//! Staged restoration of one field value section, not a full checkpoint loader.
//! Only an in-process image captured earlier can authorize the same section bytes.
//! The caller must separately retain the original Organism and provenance anchor.
use super::*;
use ndarray::{Array1, Array2, Array3};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::mem::size_of;
use std::rc::Rc;

const MAX_STAGE_BYTES: usize = 500_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FieldRestoreError {
    ForeignSection, Wire, Truncated, Overflow, Budget, Allocation,
    Shape, Nonfinite, ActiveOwner, Unsupported, CanonicalMismatch,
}
type Error = C1FieldRestoreError;
type Result<T> = std::result::Result<T, Error>;

/// Payload only. No FieldCognition constructor, new owner or new Organism.
struct FieldValues {
    nca: NCAReasoning,
    settle_steps: usize,
    input_gain: f32,
    forward_model: ForwardModelTelemetry,
}

/// Single-use staging; borrowing the image does not bind a target object identity.
/// A full controller must validate every section before committing any section.
pub(crate) struct C1FieldRestore<'image> {
    values: FieldValues,
    _image: &'image C1FieldImage,
    allocated_heap_bytes: usize,
    _same_thread: PhantomData<Rc<()>>,
}

impl C1FieldImage {
    /// The grant comes from remaining RSS capacity, including the still-live old
    /// field and image. It is not an extra 500 MB allowance or a complete RSS bound.
    pub(crate) fn prepare_restore<'image>(
        &'image self, section: &[u8], heap_grant: usize,
    ) -> Result<C1FieldRestore<'image>> {
        if section != self.canonical_bytes() {
            return Err(Error::ForeignSection);
        }
        if heap_grant > MAX_STAGE_BYTES || section.len() > MAX_IMAGE_BYTES {
            return Err(Error::Budget);
        }
        if cfg!(any(feature = "gpu", feature = "cuda-kernels")) {
            return Err(Error::Unsupported);
        }
        let mut reader = Reader::new(section, heap_grant);
        reader.expect(MAGIC)?;
        let view = read_fieldcognition(&mut reader)?;
        reader.finish()?;
        validate_layout(&view)?;
        // The complete wire and all numeric/shape/size checks precede allocations.
        let mut heap = Heap { used: 0, limit: heap_grant };
        let values = build_fieldcognition(view, &mut heap)?;
        let mut compare = Compare { expected: self.canonical_bytes(), position: 0 };
        emit_prepared(&mut compare, &values).map_err(|_| Error::CanonicalMismatch)?;
        if compare.position != compare.expected.len() {
            return Err(Error::CanonicalMismatch);
        }
        Ok(C1FieldRestore { values, _image: self, allocated_heap_bytes: heap.used,
                           _same_thread: PhantomData })
    }
}

/// A prepared image plus an exclusive borrow of the actual target slot.
/// No getter exposes the target; safe callers cannot replace it after preflight.
pub(crate) struct C1BoundFieldRestore<'image, 'target> {
    staged: C1FieldRestore<'image>,
    target: &'target mut FieldCognition,
}

impl<'image> C1FieldRestore<'image> {
    /// Element capacities only; the outer controller still owes the total RSS guard.
    pub(crate) fn allocated_heap_bytes(&self) -> usize { self.allocated_heap_bytes }

    /// Binding is fallible, committing the already-bound value moves is not.
    /// The retained Organism wrapper, not this local method, chooses the target.
    pub(crate) fn bind_to<'target>(
        self, target: &'target mut FieldCognition,
    ) -> Result<C1BoundFieldRestore<'image, 'target>> {
        if target.action_owner.is_bound() { return Err(Error::ActiveOwner); }
        Ok(C1BoundFieldRestore { staged: self, target })
    }

    /// Low-level convenience retained for component fixtures. This does not
    /// certify original-Organism identity or authorize a following run_cycle.
    pub(crate) fn commit_into(self, target: &mut FieldCognition) -> Result<()> {
        self.bind_to(target)?.commit();
        Ok(())
    }
}

impl C1BoundFieldRestore<'_, '_> {
    /// All checks and allocations have completed and the target is exclusively
    /// borrowed. No fallible operation or authority-slot write follows.
    pub(crate) fn commit(self) {
        let FieldValues { nca, settle_steps, input_gain, forward_model } = self.staged.values;
        self.target.nca = nca;
        self.target.settle_steps = settle_steps;
        self.target.input_gain = input_gain;
        self.target.forward_model = forward_model;
    }
}

struct Compare<'a> { expected: &'a [u8], position: usize }
impl Sink for Compare<'_> {
    fn append(&mut self, bytes: &[u8]) -> std::result::Result<(), C1FieldExportError> {
        let end = self.position.checked_add(bytes.len()).ok_or(C1FieldExportError::Overflow)?;
        if self.expected.get(self.position..end) != Some(bytes) {
            return Err(C1FieldExportError::LengthMismatch);
        }
        self.position = end;
        Ok(())
    }
}

struct Reader<'a> { bytes: &'a [u8], position: usize, requested: usize, limit: usize }
impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], limit: usize) -> Self {
        Self { bytes, position: 0, requested: 0, limit }
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(len).ok_or(Error::Overflow)?;
        let bytes = self.bytes.get(self.position..end).ok_or(Error::Truncated)?;
        self.position = end;
        Ok(bytes)
    }
    fn expect(&mut self, bytes: &[u8]) -> Result<()> {
        if self.take(bytes.len())? != bytes { return Err(Error::Wire); }
        Ok(())
    }
    fn byte(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn raw_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn raw_len(&mut self) -> Result<usize> {
        usize::try_from(self.raw_u64()?).map_err(|_| Error::Overflow)
    }
    fn charge(&mut self, bytes: usize) -> Result<()> {
        let next = self.requested.checked_add(bytes).ok_or(Error::Overflow)?;
        if next > self.limit { return Err(Error::Budget); }
        self.requested = next;
        Ok(())
    }
    fn label(&mut self, tag: u8, name: &str) -> Result<()> {
        self.expect(&[tag])?;
        let len = u16::try_from(name.len()).map_err(|_| Error::Overflow)?;
        self.expect(&len.to_le_bytes())?;
        self.expect(name.as_bytes())
    }
    fn boolean(&mut self) -> Result<bool> {
        self.expect(&[1])?;
        match self.byte()? { 0 => Ok(false), 1 => Ok(true), _ => Err(Error::Wire) }
    }
    fn usize(&mut self) -> Result<usize> { self.expect(&[2])?; self.raw_len() }
    fn u64(&mut self) -> Result<u64> { self.expect(&[3])?; self.raw_u64() }
    fn f32(&mut self) -> Result<f32> {
        self.expect(&[4])?;
        let b = self.take(4)?;
        let value = f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if !value.is_finite() { return Err(Error::Nonfinite); }
        Ok(value)
    }
    fn option<T>(&mut self, read: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
        self.expect(&[5])?;
        match self.byte()? { 0 => Ok(None), 1 => Ok(Some(read(self)?)), _ => Err(Error::Wire) }
    }
    fn f32_vec(&mut self) -> Result<RawF32<'a>> {
        self.expect(&[6])?;
        let count = self.raw_len()?;
        let size = checked_bytes::<f32>(count)?;
        let raw = RawF32 { bytes: self.take(size)? };
        raw.finite()?;
        self.charge(size)?;
        Ok(raw)
    }
    fn u64_vec(&mut self) -> Result<RawU64<'a>> {
        self.expect(&[8])?;
        let count = self.raw_len()?;
        let size = checked_bytes::<u64>(count)?;
        let raw = RawU64 { bytes: self.take(size)? };
        self.charge(size)?;
        Ok(raw)
    }
    fn array<const N: usize>(&mut self) -> Result<ArrayWire<'a, N>> {
        if !(1..=3).contains(&N) { return Err(Error::Shape); }
        self.expect(&[7, N as u8, 1, 1])?;
        let mut dims = [0; N];
        let mut nonzero_product = 1usize;
        for dim in &mut dims {
            *dim = self.raw_len()?;
            if *dim != 0 {
                nonzero_product = nonzero_product.checked_mul(*dim).ok_or(Error::Overflow)?;
            }
        }
        // ndarray 0.16.1 checks this even when another dimension is zero.
        if nonzero_product > isize::MAX as usize { return Err(Error::Overflow); }
        let mut elements = 1usize;
        for dim in dims { elements = elements.checked_mul(dim).ok_or(Error::Overflow)?; }
        if self.raw_len()? != elements { return Err(Error::Shape); }
        let size = checked_bytes::<f32>(elements)?;
        let raw = RawF32 { bytes: self.take(size)? };
        raw.finite()?;
        self.charge(size)?;
        Ok(ArrayWire { dims, raw })
    }
    fn queue(&mut self) -> Result<QueueWire<'a>> {
        self.expect(&[9])?;
        let count = self.raw_len()?;
        let start = self.position;
        // The smallest encoded rank-one array is 20 bytes, including empty ones.
        if count > (self.bytes.len() - start) / 20 { return Err(Error::Truncated); }
        self.charge(checked_bytes::<Array1<f32>>(count)?)?;
        for _ in 0..count { self.array::<1>()?; }
        Ok(QueueWire { count, encoded: &self.bytes[start..self.position] })
    }
    fn absent_owner(&mut self) -> Result<()> { self.expect(&[10, 0]) }
    fn finish(&self) -> Result<()> {
        if self.position != self.bytes.len() { return Err(Error::Wire); }
        Ok(())
    }
}

fn checked_bytes<T>(count: usize) -> Result<usize> {
    let bytes = count.checked_mul(size_of::<T>()).ok_or(Error::Overflow)?;
    if bytes > isize::MAX as usize { return Err(Error::Overflow); }
    Ok(bytes)
}

struct Heap { used: usize, limit: usize }
impl Heap {
    fn ensure(&self, bytes: usize) -> Result<usize> {
        let next = self.used.checked_add(bytes).ok_or(Error::Overflow)?;
        if next > self.limit { return Err(Error::Budget); }
        Ok(next)
    }
    fn charge(&mut self, bytes: usize) -> Result<()> { self.used = self.ensure(bytes)?; Ok(()) }
    fn vec<T>(&mut self, count: usize) -> Result<Vec<T>> {
        self.ensure(checked_bytes::<T>(count)?)?;
        let mut out = Vec::new();
        out.try_reserve_exact(count).map_err(|_| Error::Allocation)?;
        self.charge(checked_bytes::<T>(out.capacity())?)?;
        Ok(out)
    }
}

struct RawF32<'a> { bytes: &'a [u8] }
impl RawF32<'_> {
    fn finite(&self) -> Result<()> {
        for b in self.bytes.chunks_exact(4) {
            if !f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])).is_finite() {
                return Err(Error::Nonfinite);
            }
        }
        Ok(())
    }
    fn into_values(self, heap: &mut Heap) -> Result<Vec<f32>> {
        let mut out = heap.vec::<f32>(self.bytes.len() / 4)?;
        for b in self.bytes.chunks_exact(4) {
            out.push(f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        }
        Ok(out)
    }
}
struct RawU64<'a> { bytes: &'a [u8] }
impl RawU64<'_> {
    fn into_values(self, heap: &mut Heap) -> Result<Vec<u64>> {
        let mut out = heap.vec::<u64>(self.bytes.len() / 8)?;
        for b in self.bytes.chunks_exact(8) {
            out.push(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]));
        }
        Ok(out)
    }
}
struct ArrayWire<'a, const N: usize> { dims: [usize; N], raw: RawF32<'a> }
impl ArrayWire<'_, 1> {
    fn into_values(self, heap: &mut Heap) -> Result<Array1<f32>> {
        Array1::from_shape_vec(self.dims[0], self.raw.into_values(heap)?).map_err(|_| Error::Shape)
    }
}
impl ArrayWire<'_, 2> {
    fn into_values(self, heap: &mut Heap) -> Result<Array2<f32>> {
        Array2::from_shape_vec((self.dims[0], self.dims[1]), self.raw.into_values(heap)?).map_err(|_| Error::Shape)
    }
}
impl ArrayWire<'_, 3> {
    fn into_values(self, heap: &mut Heap) -> Result<Array3<f32>> {
        Array3::from_shape_vec((self.dims[0], self.dims[1], self.dims[2]), self.raw.into_values(heap)?).map_err(|_| Error::Shape)
    }
}
struct QueueWire<'a> { count: usize, encoded: &'a [u8] }
impl QueueWire<'_> {
    fn into_values(self, heap: &mut Heap) -> Result<VecDeque<Array1<f32>>> {
        heap.ensure(checked_bytes::<Array1<f32>>(self.count)?)?;
        let mut out = VecDeque::new();
        out.try_reserve_exact(self.count).map_err(|_| Error::Allocation)?;
        heap.charge(checked_bytes::<Array1<f32>>(out.capacity())?)?;
        // A second bounded traversal of previously validated immutable bytes.
        let mut reader = Reader::new(self.encoded, heap.limit);
        for _ in 0..self.count { out.push_back(reader.array::<1>()?.into_values(heap)?); }
        reader.finish()?;
        Ok(out)
    }
}

fn validate_layout(v: &FieldCognitionView<'_>) -> Result<()> {
    if !(1..=256).contains(&v.settle_steps) || v.nca.frozen_fire_rolls.is_some() {
        return Err(Error::Unsupported);
    }
    let n = &v.nca;
    if n.height == 0 || n.width == 0 || n.n_state_channels == 0 { return Err(Error::Shape); }
    n.height.checked_mul(n.width).and_then(|x| x.checked_mul(n.n_state_channels)).ok_or(Error::Overflow)?;
    let channels = n.n_identity_channels.checked_add(n.n_goal_channels)
        .and_then(|x| x.checked_add(n.n_state_channels)).ok_or(Error::Overflow)?;
    if n.grid.dims != [n.height, n.width, channels] || !(0.0..=1.0).contains(&n.firing_rate) {
        return Err(Error::Shape);
    }
    let kernels = n.percept_kernels.dims[0];
    let rows = if kernels == 0 {
        if !n.percept_scales.bytes.is_empty() { return Err(Error::Shape); }
        n.n_state_channels.checked_mul(3).ok_or(Error::Overflow)?
    } else {
        if n.percept_kernels.dims[1..] != [3, 3] || n.percept_scales.bytes.len() / 4 != kernels {
            return Err(Error::Shape);
        }
        kernels.checked_mul(n.n_state_channels).ok_or(Error::Overflow)?
    };
    let hidden = n.perception_w.dims[1];
    if hidden == 0 || n.perception_w.dims[0] != rows || n.update_w.dims != [hidden, n.n_state_channels] {
        return Err(Error::Shape);
    }
    // Preserve native conditional semantics; no invented requirement that a
    // positive gain implies Some, or that a dormant operator must be reshaped.
    if n.compose_gain > 0.0 {
        if let Some(c) = &n.compose {
            if c.wa.dims != [rows, c.rank] || c.wb.dims != [rows, c.rank] ||
                c.wout.dims != [c.rank, n.n_state_channels] { return Err(Error::Shape); }
        }
    }
    Ok(())
}

struct FieldCognitionView<'a> {
    nca: NCAReasoningView<'a>,
    settle_steps: usize,
    input_gain: f32,
    forward_model: ForwardModelTelemetryView<'a>,
    action_owner: (),
}

fn read_fieldcognition<'a>(r: &mut Reader<'a>) -> Result<FieldCognitionView<'a>> {
    r.label(112, "FieldCognition")?;
    r.label(113, "nca")?;
    let nca = read_ncareasoning(r)?;
    r.label(113, "settle_steps")?;
    let settle_steps = r.usize()?;
    r.label(113, "input_gain")?;
    let input_gain = r.f32()?;
    r.label(113, "forward_model")?;
    let forward_model = read_forwardmodeltelemetry(r)?;
    r.label(113, "action_owner")?;
    let action_owner = r.absent_owner()?;
    r.expect(&[114])?;
    Ok(FieldCognitionView {
        nca,
        settle_steps,
        input_gain,
        forward_model,
        action_owner,
    })
}

fn build_fieldcognition(value: FieldCognitionView<'_>, heap: &mut Heap) -> Result<FieldValues> {
    let FieldCognitionView {
        nca,
        settle_steps,
        input_gain,
        forward_model,
        action_owner: (),
    } = value;
    Ok(FieldValues {
        nca: build_ncareasoning(nca, heap)?,
        settle_steps: settle_steps,
        input_gain: input_gain,
        forward_model: build_forwardmodeltelemetry(forward_model, heap)?,
    })
}

struct NCAReasoningView<'a> {
    grid: ArrayWire<'a, 3>,
    height: usize,
    width: usize,
    n_identity_channels: usize,
    n_state_channels: usize,
    n_goal_channels: usize,
    perception_w: ArrayWire<'a, 2>,
    update_w: ArrayWire<'a, 2>,
    compose_gain: f32,
    compose: Option<ComposeOperatorView<'a>>,
    frozen_fire_rolls: Option<RawF32<'a>>,
    firing_rate: f32,
    leak_rate: f32,
    tanh_bound: bool,
    gate_enabled: bool,
    gate_logit: RawF32<'a>,
    standardize: bool,
    norm_target: f32,
    standardize_meanonly: bool,
    anchor_beta: f32,
    soul_seed: f32,
    total_steps: u64,
    total_resets: u64,
    total_convergences: u64,
    total_goal_changes: u64,
    gpu_seeds: Option<RawU64<'a>>,
    gpu_disabled: bool,
    gpu_steps_taken: u64,
    cpu_steps_taken: u64,
    last_settle_residual: f32,
    last_settle_residual_rms: f32,
    last_stabilizer_report: StabilizerReport,
    percept_kernels: ArrayWire<'a, 3>,
    percept_scales: RawF32<'a>,
}

fn read_ncareasoning<'a>(r: &mut Reader<'a>) -> Result<NCAReasoningView<'a>> {
    r.label(112, "NCAReasoning")?;
    r.label(113, "grid")?;
    let grid = r.array::<3>()?;
    r.label(113, "height")?;
    let height = r.usize()?;
    r.label(113, "width")?;
    let width = r.usize()?;
    r.label(113, "n_identity_channels")?;
    let n_identity_channels = r.usize()?;
    r.label(113, "n_state_channels")?;
    let n_state_channels = r.usize()?;
    r.label(113, "n_goal_channels")?;
    let n_goal_channels = r.usize()?;
    r.label(113, "perception_w")?;
    let perception_w = r.array::<2>()?;
    r.label(113, "update_w")?;
    let update_w = r.array::<2>()?;
    r.label(113, "compose_gain")?;
    let compose_gain = r.f32()?;
    r.label(113, "compose")?;
    let compose = r.option(|r| Ok(read_composeoperator(r)?))?;
    r.label(113, "frozen_fire_rolls")?;
    let frozen_fire_rolls = r.option(|r| Ok(r.f32_vec()?))?;
    r.label(113, "firing_rate")?;
    let firing_rate = r.f32()?;
    r.label(113, "leak_rate")?;
    let leak_rate = r.f32()?;
    r.label(113, "tanh_bound")?;
    let tanh_bound = r.boolean()?;
    r.label(113, "gate_enabled")?;
    let gate_enabled = r.boolean()?;
    r.label(113, "gate_logit")?;
    let gate_logit = r.f32_vec()?;
    r.label(113, "standardize")?;
    let standardize = r.boolean()?;
    r.label(113, "norm_target")?;
    let norm_target = r.f32()?;
    r.label(113, "standardize_meanonly")?;
    let standardize_meanonly = r.boolean()?;
    r.label(113, "anchor_beta")?;
    let anchor_beta = r.f32()?;
    r.label(113, "soul_seed")?;
    let soul_seed = r.f32()?;
    r.label(113, "total_steps")?;
    let total_steps = r.u64()?;
    r.label(113, "total_resets")?;
    let total_resets = r.u64()?;
    r.label(113, "total_convergences")?;
    let total_convergences = r.u64()?;
    r.label(113, "total_goal_changes")?;
    let total_goal_changes = r.u64()?;
    r.label(113, "gpu_seeds")?;
    let gpu_seeds = r.option(|r| Ok(r.u64_vec()?))?;
    r.label(113, "gpu_disabled")?;
    let gpu_disabled = r.boolean()?;
    r.label(113, "gpu_steps_taken")?;
    let gpu_steps_taken = r.u64()?;
    r.label(113, "cpu_steps_taken")?;
    let cpu_steps_taken = r.u64()?;
    r.label(113, "last_settle_residual")?;
    let last_settle_residual = r.f32()?;
    r.label(113, "last_settle_residual_rms")?;
    let last_settle_residual_rms = r.f32()?;
    r.label(113, "last_stabilizer_report")?;
    let last_stabilizer_report = read_stabilizerreport(r)?;
    r.label(113, "percept_kernels")?;
    let percept_kernels = r.array::<3>()?;
    r.label(113, "percept_scales")?;
    let percept_scales = r.f32_vec()?;
    r.expect(&[114])?;
    Ok(NCAReasoningView {
        grid,
        height,
        width,
        n_identity_channels,
        n_state_channels,
        n_goal_channels,
        perception_w,
        update_w,
        compose_gain,
        compose,
        frozen_fire_rolls,
        firing_rate,
        leak_rate,
        tanh_bound,
        gate_enabled,
        gate_logit,
        standardize,
        norm_target,
        standardize_meanonly,
        anchor_beta,
        soul_seed,
        total_steps,
        total_resets,
        total_convergences,
        total_goal_changes,
        gpu_seeds,
        gpu_disabled,
        gpu_steps_taken,
        cpu_steps_taken,
        last_settle_residual,
        last_settle_residual_rms,
        last_stabilizer_report,
        percept_kernels,
        percept_scales,
    })
}

fn build_ncareasoning(value: NCAReasoningView<'_>, heap: &mut Heap) -> Result<NCAReasoning> {
    let NCAReasoningView {
        grid,
        height,
        width,
        n_identity_channels,
        n_state_channels,
        n_goal_channels,
        perception_w,
        update_w,
        compose_gain,
        compose,
        frozen_fire_rolls,
        firing_rate,
        leak_rate,
        tanh_bound,
        gate_enabled,
        gate_logit,
        standardize,
        norm_target,
        standardize_meanonly,
        anchor_beta,
        soul_seed,
        total_steps,
        total_resets,
        total_convergences,
        total_goal_changes,
        gpu_seeds,
        gpu_disabled,
        gpu_steps_taken,
        cpu_steps_taken,
        last_settle_residual,
        last_settle_residual_rms,
        last_stabilizer_report,
        percept_kernels,
        percept_scales,
    } = value;
    Ok(NCAReasoning {
        grid: grid.into_values(heap)?,
        height: height,
        width: width,
        n_identity_channels: n_identity_channels,
        n_state_channels: n_state_channels,
        n_goal_channels: n_goal_channels,
        perception_w: perception_w.into_values(heap)?,
        update_w: update_w.into_values(heap)?,
        compose_gain: compose_gain,
        compose: compose.map(|value| -> Result<_> { Ok(build_composeoperator(value, heap)?) }).transpose()?,
        frozen_fire_rolls: frozen_fire_rolls.map(|value| -> Result<_> { Ok(value.into_values(heap)?) }).transpose()?,
        firing_rate: firing_rate,
        leak_rate: leak_rate,
        tanh_bound: tanh_bound,
        gate_enabled: gate_enabled,
        gate_logit: gate_logit.into_values(heap)?,
        standardize: standardize,
        norm_target: norm_target,
        standardize_meanonly: standardize_meanonly,
        anchor_beta: anchor_beta,
        soul_seed: soul_seed,
        total_steps: total_steps,
        total_resets: total_resets,
        total_convergences: total_convergences,
        total_goal_changes: total_goal_changes,
        gpu_seeds: gpu_seeds.map(|value| -> Result<_> { Ok(value.into_values(heap)?) }).transpose()?,
        gpu_disabled: gpu_disabled,
        gpu_steps_taken: gpu_steps_taken,
        cpu_steps_taken: cpu_steps_taken,
        last_settle_residual: last_settle_residual,
        last_settle_residual_rms: last_settle_residual_rms,
        last_stabilizer_report: last_stabilizer_report,
        percept_kernels: percept_kernels.into_values(heap)?,
        percept_scales: percept_scales.into_values(heap)?,
    })
}

struct ComposeOperatorView<'a> {
    wa: ArrayWire<'a, 2>,
    wb: ArrayWire<'a, 2>,
    wout: ArrayWire<'a, 2>,
    rank: usize,
}

fn read_composeoperator<'a>(r: &mut Reader<'a>) -> Result<ComposeOperatorView<'a>> {
    r.label(112, "ComposeOperator")?;
    r.label(113, "wa")?;
    let wa = r.array::<2>()?;
    r.label(113, "wb")?;
    let wb = r.array::<2>()?;
    r.label(113, "wout")?;
    let wout = r.array::<2>()?;
    r.label(113, "rank")?;
    let rank = r.usize()?;
    r.expect(&[114])?;
    Ok(ComposeOperatorView {
        wa,
        wb,
        wout,
        rank,
    })
}

fn build_composeoperator(value: ComposeOperatorView<'_>, heap: &mut Heap) -> Result<ComposeOperator> {
    let ComposeOperatorView {
        wa,
        wb,
        wout,
        rank,
    } = value;
    Ok(ComposeOperator {
        wa: wa.into_values(heap)?,
        wb: wb.into_values(heap)?,
        wout: wout.into_values(heap)?,
        rank: rank,
    })
}

struct ForwardModelTelemetryView<'a> {
    next_prediction: Option<ArrayWire<'a, 1>>,
    actual_history: QueueWire<'a>,
    connected_err: Option<f32>,
    shuffled_err: Option<f32>,
    prediction_rms: f32,
    samples: usize,
    shadow_seed: u64,
    ticks: usize,
}

fn read_forwardmodeltelemetry<'a>(r: &mut Reader<'a>) -> Result<ForwardModelTelemetryView<'a>> {
    r.label(112, "ForwardModelTelemetry")?;
    r.label(113, "next_prediction")?;
    let next_prediction = r.option(|r| Ok(r.array::<1>()?))?;
    r.label(113, "actual_history")?;
    let actual_history = r.queue()?;
    r.label(113, "connected_err")?;
    let connected_err = r.option(|r| Ok(r.f32()?))?;
    r.label(113, "shuffled_err")?;
    let shuffled_err = r.option(|r| Ok(r.f32()?))?;
    r.label(113, "prediction_rms")?;
    let prediction_rms = r.f32()?;
    r.label(113, "samples")?;
    let samples = r.usize()?;
    r.label(113, "shadow_seed")?;
    let shadow_seed = r.u64()?;
    r.label(113, "ticks")?;
    let ticks = r.usize()?;
    r.expect(&[114])?;
    Ok(ForwardModelTelemetryView {
        next_prediction,
        actual_history,
        connected_err,
        shuffled_err,
        prediction_rms,
        samples,
        shadow_seed,
        ticks,
    })
}

fn build_forwardmodeltelemetry(value: ForwardModelTelemetryView<'_>, heap: &mut Heap) -> Result<ForwardModelTelemetry> {
    let ForwardModelTelemetryView {
        next_prediction,
        actual_history,
        connected_err,
        shuffled_err,
        prediction_rms,
        samples,
        shadow_seed,
        ticks,
    } = value;
    Ok(ForwardModelTelemetry {
        next_prediction: next_prediction.map(|value| -> Result<_> { Ok(value.into_values(heap)?) }).transpose()?,
        actual_history: actual_history.into_values(heap)?,
        connected_err: connected_err.map(|value| -> Result<_> { Ok(value) }).transpose()?,
        shuffled_err: shuffled_err.map(|value| -> Result<_> { Ok(value) }).transpose()?,
        prediction_rms: prediction_rms,
        samples: samples,
        shadow_seed: shadow_seed,
        ticks: ticks,
    })
}

fn read_stabilizerreport<'a>(r: &mut Reader<'a>) -> Result<StabilizerReport> {
    r.label(112, "StabilizerReport")?;
    r.label(113, "nonfinite_input_values")?;
    let nonfinite_input_values = r.usize()?;
    r.label(113, "stable_fallback_channels")?;
    let stable_fallback_channels = r.usize()?;
    r.label(113, "nonfinite_output_values")?;
    let nonfinite_output_values = r.usize()?;
    r.label(113, "invalid_norm_target")?;
    let invalid_norm_target = r.boolean()?;
    r.expect(&[114])?;
    Ok(StabilizerReport {
        nonfinite_input_values,
        stable_fallback_channels,
        nonfinite_output_values,
        invalid_norm_target,
    })
}

fn emit_prepared<S: Sink>(out: &mut S, value: &FieldValues) -> std::result::Result<(), C1FieldExportError> {
    let FieldValues { nca, settle_steps, input_gain, forward_model } = value;
    out.append(MAGIC)?;
    label(out, 112, "FieldCognition")?;
    label(out, 113, "nca")?;
    emit_ncareasoning(out, nca)?;
    label(out, 113, "settle_steps")?;
    emit_usize(out, *settle_steps)?;
    label(out, 113, "input_gain")?;
    emit_f32(out, *input_gain)?;
    label(out, 113, "forward_model")?;
    emit_forwardmodeltelemetry(out, forward_model)?;
    label(out, 113, "action_owner")?;
    out.append(&[10, 0])?;
    out.append(&[114])
}

#[cfg(test)]
mod tests;
