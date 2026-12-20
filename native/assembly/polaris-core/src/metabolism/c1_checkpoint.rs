//! Addressed C93 values on the same retained Metabolism object.
//! No constructor, tick, RNG, whole-organism receipt, or branch/rearm authority.
use super::{Hormones, LifecycleState, Metabolism};

const MAGIC: &[u8; 8] = b"C1MET001";
pub(crate) const IMAGE_BYTES: usize = 117;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1MetabolismFault {
    Platform,
    CaptureCycle,
    RestoreCycle,
    BaselineCycle,
    BaselineMismatch,
    Owner,
    ImageMismatch,
    ImageLayout,
}

#[derive(Clone, Copy)]
enum StateValue { Awake, Dreaming, DeepSleep }

impl StateValue {
    fn capture(state: &LifecycleState) -> Self {
        // Exhaustive witness: a new native variant requires an explicit policy.
        match state {
            LifecycleState::Awake => Self::Awake,
            LifecycleState::Dreaming => Self::Dreaming,
            LifecycleState::DeepSleep => Self::DeepSleep,
        }
    }
    fn tag(self) -> u8 {
        match self { Self::Awake => 0, Self::Dreaming => 1, Self::DeepSleep => 2 }
    }
    fn native(self) -> LifecycleState {
        match self {
            Self::Awake => LifecycleState::Awake,
            Self::Dreaming => LifecycleState::Dreaming,
            Self::DeepSleep => LifecycleState::DeepSleep,
        }
    }
}

#[derive(Clone, Copy)]
struct HormoneValues {
    dopamine: u32,
    cortisol: u32,
    curiosity_tau: u32,
    myelin_growth_rate: u32,
    oxytocin: u32,
    gpu_baseline_temp_c: u32,
}

impl HormoneValues {
    fn capture(live: &Hormones) -> Self {
        let Hormones { dopamine, cortisol, curiosity_tau, myelin_growth_rate,
            oxytocin, gpu_baseline_temp_c } = live;
        Self { dopamine: dopamine.to_bits(), cortisol: cortisol.to_bits(),
            curiosity_tau: curiosity_tau.to_bits(), myelin_growth_rate: myelin_growth_rate.to_bits(),
            oxytocin: oxytocin.to_bits(), gpu_baseline_temp_c: gpu_baseline_temp_c.to_bits() }
    }
    fn append(self, writer: &mut ImageWriter) -> Result<(), C1MetabolismFault> {
        writer.put(&self.dopamine.to_le_bytes())?;
        writer.put(&self.cortisol.to_le_bytes())?;
        writer.put(&self.curiosity_tau.to_le_bytes())?;
        writer.put(&self.myelin_growth_rate.to_le_bytes())?;
        writer.put(&self.oxytocin.to_le_bytes())?;
        writer.put(&self.gpu_baseline_temp_c.to_le_bytes())
    }
}

#[derive(Clone, Copy)]
struct Values {
    atp: u32,
    atp_max: u32,
    state: StateValue,
    hormones: HormoneValues,
    cycle: usize,
    sleep_threshold: u32,
    wake_threshold: u32,
    cognitive_time_ns: u64,
    overhead_time_ns: u64,
    adenosine: u32,
    last_deep_sleep_cycle: usize,
    pred_err_baseline: u32,
    pred_err_band: u32,
}

impl Values {
    fn capture(live: &Metabolism) -> Self {
        // No `..`: all 13 native fields, including profiling and serde defaults.
        let Metabolism { atp, atp_max, state, hormones, cycle, sleep_threshold,
            wake_threshold, cognitive_time_ns, overhead_time_ns, adenosine,
            last_deep_sleep_cycle, pred_err_baseline, pred_err_band } = live;
        Self { atp: atp.to_bits(), atp_max: atp_max.to_bits(),
            state: StateValue::capture(state), hormones: HormoneValues::capture(hormones),
            cycle: *cycle, sleep_threshold: sleep_threshold.to_bits(),
            wake_threshold: wake_threshold.to_bits(), cognitive_time_ns: *cognitive_time_ns,
            overhead_time_ns: *overhead_time_ns, adenosine: adenosine.to_bits(),
            last_deep_sleep_cycle: *last_deep_sleep_cycle,
            pred_err_baseline: pred_err_baseline.to_bits(), pred_err_band: pred_err_band.to_bits() }
    }

    fn image(self) -> Result<[u8; IMAGE_BYTES], C1MetabolismFault> {
        let mut writer = ImageWriter { bytes: [0; IMAGE_BYTES], cursor: 0 };
        writer.put(MAGIC)?;
        writer.put(&64u64.to_le_bytes())?;
        writer.put(&13u64.to_le_bytes())?;
        writer.put(&6u64.to_le_bytes())?;
        writer.put(&self.atp.to_le_bytes())?;
        writer.put(&self.atp_max.to_le_bytes())?;
        writer.put(&[self.state.tag()])?;
        self.hormones.append(&mut writer)?;
        writer.usize(self.cycle)?;
        writer.put(&self.sleep_threshold.to_le_bytes())?;
        writer.put(&self.wake_threshold.to_le_bytes())?;
        writer.put(&self.cognitive_time_ns.to_le_bytes())?;
        writer.put(&self.overhead_time_ns.to_le_bytes())?;
        writer.put(&self.adenosine.to_le_bytes())?;
        writer.usize(self.last_deep_sleep_cycle)?;
        writer.put(&self.pred_err_baseline.to_le_bytes())?;
        writer.put(&self.pred_err_band.to_le_bytes())?;
        if writer.cursor != IMAGE_BYTES { return Err(C1MetabolismFault::ImageLayout); }
        Ok(writer.bytes)
    }
}

struct ImageWriter { bytes: [u8; IMAGE_BYTES], cursor: usize }
impl ImageWriter {
    fn put(&mut self, source: &[u8]) -> Result<(), C1MetabolismFault> {
        let end = self.cursor.checked_add(source.len()).ok_or(C1MetabolismFault::ImageLayout)?;
        let target = self.bytes.get_mut(self.cursor..end).ok_or(C1MetabolismFault::ImageLayout)?;
        target.copy_from_slice(source);
        self.cursor = end;
        Ok(())
    }
    fn usize(&mut self, value: usize) -> Result<(), C1MetabolismFault> {
        let value = u64::try_from(value).map_err(|_| C1MetabolismFault::ImageLayout)?;
        self.put(&value.to_le_bytes())
    }
}

struct HormoneTargets<'a> {
    dopamine: &'a mut f32,
    cortisol: &'a mut f32,
    curiosity_tau: &'a mut f32,
    myelin_growth_rate: &'a mut f32,
    oxytocin: &'a mut f32,
    gpu_baseline_temp_c: &'a mut f32,
}

impl<'a> HormoneTargets<'a> {
    fn bind(live: &'a mut Hormones) -> Self {
        let Hormones { dopamine, cortisol, curiosity_tau, myelin_growth_rate,
            oxytocin, gpu_baseline_temp_c } = live;
        Self { dopamine, cortisol, curiosity_tau, myelin_growth_rate, oxytocin, gpu_baseline_temp_c }
    }
    fn write(self, saved: HormoneValues) {
        *self.dopamine = f32::from_bits(saved.dopamine);
        *self.cortisol = f32::from_bits(saved.cortisol);
        *self.curiosity_tau = f32::from_bits(saved.curiosity_tau);
        *self.myelin_growth_rate = f32::from_bits(saved.myelin_growth_rate);
        *self.oxytocin = f32::from_bits(saved.oxytocin);
        *self.gpu_baseline_temp_c = f32::from_bits(saved.gpu_baseline_temp_c);
    }
}

struct Targets<'a> {
    atp: &'a mut f32,
    atp_max: &'a mut f32,
    state: &'a mut LifecycleState,
    hormones: HormoneTargets<'a>,
    cycle: &'a mut usize,
    sleep_threshold: &'a mut f32,
    wake_threshold: &'a mut f32,
    cognitive_time_ns: &'a mut u64,
    overhead_time_ns: &'a mut u64,
    adenosine: &'a mut f32,
    last_deep_sleep_cycle: &'a mut usize,
    pred_err_baseline: &'a mut f32,
    pred_err_band: &'a mut f32,
}

impl<'a> Targets<'a> {
    fn bind(live: &'a mut Metabolism) -> Self {
        let Metabolism { atp, atp_max, state, hormones, cycle, sleep_threshold,
            wake_threshold, cognitive_time_ns, overhead_time_ns, adenosine,
            last_deep_sleep_cycle, pred_err_baseline, pred_err_band } = live;
        Self { atp, atp_max, state, hormones: HormoneTargets::bind(hormones), cycle,
            sleep_threshold, wake_threshold, cognitive_time_ns, overhead_time_ns,
            adenosine, last_deep_sleep_cycle, pred_err_baseline, pred_err_band }
    }
    fn write_values_then_cycle(self, saved: Values) {
        *self.atp = f32::from_bits(saved.atp);
        *self.atp_max = f32::from_bits(saved.atp_max);
        *self.state = saved.state.native();
        self.hormones.write(saved.hormones);
        *self.sleep_threshold = f32::from_bits(saved.sleep_threshold);
        *self.wake_threshold = f32::from_bits(saved.wake_threshold);
        *self.cognitive_time_ns = saved.cognitive_time_ns;
        *self.overhead_time_ns = saved.overhead_time_ns;
        *self.adenosine = f32::from_bits(saved.adenosine);
        *self.last_deep_sleep_cycle = saved.last_deep_sleep_cycle;
        *self.pred_err_baseline = f32::from_bits(saved.pred_err_baseline);
        *self.pred_err_band = f32::from_bits(saved.pred_err_band);
        // Last local native write; the outer Organism.cycle is still written later.
        *self.cycle = saved.cycle;
    }
}

pub(crate) struct C1MetabolismCheckpoint {
    original: *const Metabolism,
    saved: Values,
}
pub(crate) struct C1StagedMetabolismRestore {
    original: *const Metabolism,
    saved: Values,
}
pub(crate) struct C1BoundMetabolismRestore<'a> {
    targets: Targets<'a>,
    saved: Values,
}

fn check_platform() -> Result<(), C1MetabolismFault> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1MetabolismFault::Platform);
    }
    Ok(())
}

/// Named typed staging plus one comparison image, not a stack/RSS measurement.
pub(crate) fn named_stage_and_scratch_bytes() -> Result<usize, C1MetabolismFault> {
    std::mem::size_of::<C1StagedMetabolismRestore>().checked_add(IMAGE_BYTES)
        .ok_or(C1MetabolismFault::ImageLayout)
}

impl C1MetabolismCheckpoint {
    /// The supplied root cycle is checked by the retained owner's caller too.
    /// Pointer identity is process-local and never included in canonical bytes.
    pub(crate) fn capture_at_c93(live: &Metabolism, organism_cycle: usize)
        -> Result<Self, C1MetabolismFault> {
        check_platform()?;
        if organism_cycle != 93 || live.cycle != 93 {
            return Err(C1MetabolismFault::CaptureCycle);
        }
        Ok(Self { original: live as *const Metabolism, saved: Values::capture(live) })
    }
    pub(crate) fn canonical_bytes(&self) -> Result<[u8; IMAGE_BYTES], C1MetabolismFault> {
        self.saved.image()
    }
    /// Fresh fixed values, not the saved C93 image or cycle admission. In
    /// particular, the native metabolism counter is neither clamped nor inferred
    /// from an Organism cycle supplied by another layer.
    pub(crate) fn current_fixed_bytes(&self, live: &Metabolism)
        -> Result<[u8; IMAGE_BYTES], C1MetabolismFault> {
        check_platform()?;
        if self.original != live as *const Metabolism { return Err(C1MetabolismFault::Owner); }
        Values::capture(live).image()
    }

    /// Pure comparison on the captured owner. The common Retained caller supplies
    /// its actual root cycle and owns terminal failure; this helper grants nothing.
    pub(crate) fn verify_fixed_c93(&self, live: &Metabolism, organism_cycle: usize)
        -> Result<(), C1MetabolismFault> {
        check_platform()?;
        if self.original != live as *const Metabolism { return Err(C1MetabolismFault::Owner); }
        if organism_cycle != 93 || live.cycle != 93 {
            return Err(C1MetabolismFault::BaselineCycle);
        }
        if Values::capture(live).image()? != self.saved.image()? {
            return Err(C1MetabolismFault::BaselineMismatch);
        }
        Ok(())
    }

    /// Validate exact retained bytes before borrowing any native target. This is
    /// not a general deserializer: untrusted bytes cannot produce native values.
    pub(crate) fn prepare_restore(&self, section: &[u8])
        -> Result<C1StagedMetabolismRestore, C1MetabolismFault> {
        check_platform()?;
        if section != &self.canonical_bytes()?[..] { return Err(C1MetabolismFault::ImageMismatch); }
        Ok(C1StagedMetabolismRestore { original: self.original, saved: self.saved })
    }
}

impl C1StagedMetabolismRestore {
    pub(crate) fn bind_to<'a>(self, live: &'a mut Metabolism, organism_cycle: usize)
        -> Result<C1BoundMetabolismRestore<'a>, C1MetabolismFault> {
        check_platform()?;
        if self.original != &*live as *const Metabolism { return Err(C1MetabolismFault::Owner); }
        if organism_cycle != 95 || live.cycle != 95 { return Err(C1MetabolismFault::RestoreCycle); }
        Ok(C1BoundMetabolismRestore { targets: Targets::bind(live), saved: self.saved })
    }
}

impl C1BoundMetabolismRestore<'_> {
    /// Infallible fixed writes after all addressed checks. No functional getter,
    /// tick, constructor, allocation, reset, or permission to run another branch.
    pub(crate) fn commit_metabolism_only(self) {
        self.targets.write_values_then_cycle(self.saved);
    }
}

#[cfg(test)]
mod tests;
