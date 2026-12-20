//! Addressed PCL/CIG/linearity values on the retained original owners.
//! This section never observes, injects, ticks, constructs an Organism or rearms a route.
use crate::curiosity_decomposition::{CigDecomposer, CigFactors};
use crate::linearity_injector::LinearityInjector;
use crate::pcl_filter::PclFilter;

const MAGIC: &[u8; 8] = b"C1FBK001";
pub(super) const IMAGE_BYTES: usize = 160;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FeedbackFault {
    Platform, CaptureCycle, RestoreCycle, BaselineCycle, BaselineMismatch,
    Owner, ImageMismatch, ImageLayout,
}

struct Writer { bytes: [u8; IMAGE_BYTES], cursor: usize }
impl Writer {
    fn put(&mut self, source: &[u8]) -> Result<(), C1FeedbackFault> {
        let end = self.cursor.checked_add(source.len()).ok_or(C1FeedbackFault::ImageLayout)?;
        self.bytes.get_mut(self.cursor..end).ok_or(C1FeedbackFault::ImageLayout)?
            .copy_from_slice(source);
        self.cursor = end;
        Ok(())
    }
}

trait Scalar: Sized {
    type Bits: Copy;
    fn capture(value: &Self) -> Self::Bits;
    fn native(bits: Self::Bits) -> Self;
    fn append(bits: Self::Bits, writer: &mut Writer) -> Result<(), C1FeedbackFault>;
}
impl Scalar for f32 {
    type Bits = u32;
    fn capture(value: &Self) -> u32 { value.to_bits() }
    fn native(bits: u32) -> Self { f32::from_bits(bits) }
    fn append(bits: u32, writer: &mut Writer) -> Result<(), C1FeedbackFault> {
        writer.put(&bits.to_le_bytes())
    }
}
impl Scalar for u64 {
    type Bits = u64;
    fn capture(value: &Self) -> u64 { *value }
    fn native(bits: u64) -> Self { bits }
    fn append(bits: u64, writer: &mut Writer) -> Result<(), C1FeedbackFault> {
        writer.put(&bits.to_le_bytes())
    }
}

// Explicit native field declarations, not reflection or serde. Both native
// patterns omit `..`; future added fields must be accounted for before compiling.
macro_rules! fixed_values {
    ($raw:ident, $targets:ident, $native:ident { $($field:ident: $ty:ty,)* }) => {
        #[derive(Clone, Copy)]
        struct $raw { $($field: <$ty as Scalar>::Bits,)* }
        struct $targets<'a> { $($field: &'a mut $ty,)* }
        impl $raw {
            fn capture(live: &$native) -> Self {
                let $native { $($field,)* } = live;
                Self { $($field: <$ty as Scalar>::capture($field),)* }
            }
            fn append(self, writer: &mut Writer) -> Result<(), C1FeedbackFault> {
                $(<$ty as Scalar>::append(self.$field, writer)?;)*
                Ok(())
            }
        }
        impl<'a> $targets<'a> {
            fn bind(live: &'a mut $native) -> Self {
                let $native { $($field,)* } = live;
                Self { $($field,)* }
            }
            fn write(self, saved: $raw) {
                $(*self.$field = <$ty as Scalar>::native(saved.$field);)*
            }
        }
    };
}

fixed_values!(PclValues, PclTargets, PclFilter {
    baseline: f32,
    alpha: f32,
    beta: f32,
    total_suppressions: u64,
    total_observations: u64,
});
fixed_values!(FactorValues, FactorTargets, CigFactors {
    epistemic: f32,
    empowerment: f32,
    novelty: f32,
    surprise: f32,
});
fixed_values!(LinearityValues, LinearityTargets, LinearityInjector {
    alpha: f32,
    rise_per_stag: f32,
    decay: f32,
    cap: f32,
    total_stagnations_seen: u64,
    total_injection_cycles: u64,
});

#[derive(Clone, Copy)]
struct CigValues {
    current: FactorValues,
    ema: FactorValues,
    alpha: u32,
    total_observations: u64,
}
impl CigValues {
    fn capture(live: &CigDecomposer) -> Self {
        let CigDecomposer { current, ema, alpha, total_observations } = live;
        Self { current: FactorValues::capture(current), ema: FactorValues::capture(ema),
            alpha: alpha.to_bits(), total_observations: *total_observations }
    }
    fn append(self, writer: &mut Writer) -> Result<(), C1FeedbackFault> {
        self.current.append(writer)?;
        self.ema.append(writer)?;
        writer.put(&self.alpha.to_le_bytes())?;
        writer.put(&self.total_observations.to_le_bytes())
    }
}
struct CigTargets<'a> {
    current: FactorTargets<'a>, ema: FactorTargets<'a>, alpha: &'a mut f32,
    total_observations: &'a mut u64,
}
impl<'a> CigTargets<'a> {
    fn bind(live: &'a mut CigDecomposer) -> Self {
        let CigDecomposer { current, ema, alpha, total_observations } = live;
        Self { current: FactorTargets::bind(current), ema: FactorTargets::bind(ema),
            alpha, total_observations }
    }
    fn write(self, saved: CigValues) {
        self.current.write(saved.current);
        self.ema.write(saved.ema);
        *self.alpha = f32::from_bits(saved.alpha);
        *self.total_observations = saved.total_observations;
    }
}

#[derive(Clone, Copy)]
struct Values { pcl: PclValues, cig: CigValues, linearity: LinearityValues }
impl Values {
    fn capture(pcl: &PclFilter, cig: &CigDecomposer, linearity: &LinearityInjector) -> Self {
        Self { pcl: PclValues::capture(pcl), cig: CigValues::capture(cig),
            linearity: LinearityValues::capture(linearity) }
    }
    fn image(self) -> Result<[u8; IMAGE_BYTES], C1FeedbackFault> {
        let mut writer = Writer { bytes: [0; IMAGE_BYTES], cursor: 0 };
        writer.put(MAGIC)?;
        // width, owners, PCL fields, CIG fields, linearity fields, factor fields.
        for count in [64u64, 3, 5, 4, 6, 4] { writer.put(&count.to_le_bytes())?; }
        self.pcl.append(&mut writer)?;
        self.cig.append(&mut writer)?;
        self.linearity.append(&mut writer)?;
        if writer.cursor != IMAGE_BYTES { return Err(C1FeedbackFault::ImageLayout); }
        Ok(writer.bytes)
    }
}

#[derive(Clone, Copy)]
struct Owners { pcl: *const PclFilter, cig: *const CigDecomposer, linearity: *const LinearityInjector }
impl Owners {
    fn capture(pcl: &PclFilter, cig: &CigDecomposer, linearity: &LinearityInjector) -> Self {
        Self { pcl: pcl as *const PclFilter, cig: cig as *const CigDecomposer,
            linearity: linearity as *const LinearityInjector }
    }
    fn matches(self, pcl: &PclFilter, cig: &CigDecomposer, linearity: &LinearityInjector) -> bool {
        self.pcl == pcl as *const PclFilter && self.cig == cig as *const CigDecomposer
            && self.linearity == linearity as *const LinearityInjector
    }
}
pub(super) struct C1FeedbackCheckpoint { original: Owners, saved: Values }
pub(super) struct C1StagedFeedbackRestore { original: Owners, saved: Values }
pub(super) struct C1BoundFeedbackRestore<'a> {
    pcl: PclTargets<'a>, cig: CigTargets<'a>, linearity: LinearityTargets<'a>, saved: Values,
}

fn check_platform() -> Result<(), C1FeedbackFault> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1FeedbackFault::Platform);
    }
    Ok(())
}
/// Named storage only, not an ABI/stack/RSS observation.
pub(super) fn named_stage_and_scratch_bytes() -> Result<usize, C1FeedbackFault> {
    std::mem::size_of::<C1StagedFeedbackRestore>().checked_add(IMAGE_BYTES)
        .ok_or(C1FeedbackFault::ImageLayout)
}
impl C1FeedbackCheckpoint {
    /// Retained checks the original Organism and supplies its actual root cycle.
    pub(super) fn capture_at_c93(pcl: &PclFilter, cig: &CigDecomposer,
        linearity: &LinearityInjector, organism_cycle: usize) -> Result<Self, C1FeedbackFault> {
        check_platform()?;
        if organism_cycle != 93 { return Err(C1FeedbackFault::CaptureCycle); }
        Ok(Self { original: Owners::capture(pcl, cig, linearity), saved: Values::capture(pcl, cig, linearity) })
    }
    pub(super) fn canonical_bytes(&self) -> Result<[u8; IMAGE_BYTES], C1FeedbackFault> {
        self.saved.image()
    }
    /// Fresh values on all three captured owners. Root cycle metadata belongs
    /// to Retained; this unchanged fixed wire layout does not contain that label.
    pub(super) fn current_fixed_bytes(&self, pcl: &PclFilter, cig: &CigDecomposer,
        linearity: &LinearityInjector) -> Result<[u8; IMAGE_BYTES], C1FeedbackFault> {
        check_platform()?;
        if !self.original.matches(pcl, cig, linearity) { return Err(C1FeedbackFault::Owner); }
        Values::capture(pcl, cig, linearity).image()
    }

    /// Compare all declared values on the captured three owners without observing
    /// or injecting feedback. Retained supplies its actual root cycle.
    pub(super) fn verify_fixed_c93(&self, pcl: &PclFilter, cig: &CigDecomposer,
        linearity: &LinearityInjector, organism_cycle: usize) -> Result<(), C1FeedbackFault> {
        check_platform()?;
        if !self.original.matches(pcl, cig, linearity) { return Err(C1FeedbackFault::Owner); }
        if organism_cycle != 93 { return Err(C1FeedbackFault::BaselineCycle); }
        if Values::capture(pcl, cig, linearity).image()? != self.saved.image()? {
            return Err(C1FeedbackFault::BaselineMismatch);
        }
        Ok(())
    }

    pub(super) fn prepare_restore(&self, section: &[u8]) -> Result<C1StagedFeedbackRestore, C1FeedbackFault> {
        check_platform()?;
        if section != &self.canonical_bytes()?[..] { return Err(C1FeedbackFault::ImageMismatch); }
        Ok(C1StagedFeedbackRestore { original: self.original, saved: self.saved })
    }
}
impl C1StagedFeedbackRestore {
    pub(super) fn bind_to<'a>(self, pcl: &'a mut PclFilter, cig: &'a mut CigDecomposer,
        linearity: &'a mut LinearityInjector, organism_cycle: usize)
        -> Result<C1BoundFeedbackRestore<'a>, C1FeedbackFault> {
        check_platform()?;
        if !self.original.matches(pcl, cig, linearity) { return Err(C1FeedbackFault::Owner); }
        if organism_cycle != 95 { return Err(C1FeedbackFault::RestoreCycle); }
        Ok(C1BoundFeedbackRestore { pcl: PclTargets::bind(pcl), cig: CigTargets::bind(cig),
            linearity: LinearityTargets::bind(linearity), saved: self.saved })
    }
}
impl C1BoundFeedbackRestore<'_> {
    /// Fixed assignments only, after every addressed bind. No branch authority.
    pub(super) fn commit_feedback_only(self) {
        self.pcl.write(self.saved.pcl);
        self.cig.write(self.saved.cig);
        self.linearity.write(self.saved.linearity);
    }
}

#[cfg(test)]
mod tests;
