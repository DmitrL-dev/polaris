//! Supply addressed words to the unchanged native CPU convergence loop.
//! This covers one primary forward, not lifecycle entropy or checkpoint closure.
//! RngCore violations panic before returning a substitute word. The caller must
//! terminate the attempt; it must not resume run_cycle after catching a panic.

use super::{draw, FireAddress};
use crate::field_cognition::{FieldForwardConfig, FieldPerceptShape, FieldSettler};
use crate::nca_reasoning::NCAReasoning;
use ndarray::Array1;
use rand::RngCore;
use super::secondary::{C1SecondaryRoute, Parent, SecondaryFault};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum C1NativeError {
    State,
    Profile,
    Geometry,
    Schedule,
    EmptySeed,
    FrozenMask,
    TraceBudget,
    Allocation,
    Layout(String),
    CounterOverflow,
    ConsumptionMismatch,
    MissingSecondary,
    Secondary(SecondaryFault),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Fresh,
    CycleAdmitted,
    Armed,
    Running,
    Poisoned,
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FireRecord {
    pub(crate) address: FireAddress,
    pub(crate) word: u32,
    pub(crate) float_bits: u32,
}

impl FireRecord {
    /// Explicit wire layout; Rust's struct size/padding is not the file layout.
    pub(crate) fn encode(&self) -> [u8; 36] {
        let mut out = [0u8; 36];
        out[0..8].copy_from_slice(&self.address.cycle.to_le_bytes());
        out[8..12].copy_from_slice(&self.address.micro.to_le_bytes());
        out[12..16].copy_from_slice(&self.address.segment.to_le_bytes());
        out[16..20].copy_from_slice(&self.address.settle.to_le_bytes());
        out[20..28].copy_from_slice(&self.address.cell.to_le_bytes());
        out[28..32].copy_from_slice(&self.word.to_le_bytes());
        out[32..36].copy_from_slice(&self.float_bits.to_le_bytes());
        out
    }
}

/// One-use primary-forward adapter. The future branch runner must own and admit
/// exactly one instance per cycle. Creating a second instance is not prevented
/// here and must never be interpreted as permission for another forward.
pub(crate) struct C1PrimaryForward {
    cycle: u64,
    frozen_shape: FieldPerceptShape,
    trace_budget_bytes: usize,
    phase: Phase,
    config: Option<FieldForwardConfig>,
    segments: usize,
    per_segment: usize,
    calls: usize,
    next_call: usize,
    records: Vec<FireRecord>,
    secondary: Option<C1SecondaryRoute>,
}

impl C1PrimaryForward {
    /// trace_budget_bytes is a reservation from the runner's remaining memory
    /// budget, not an additional allowance over the C1 RSS cap.
    pub(crate) fn new(
        cycle: u64,
        frozen_shape: FieldPerceptShape,
        trace_budget_bytes: usize,
    ) -> Result<Self, C1NativeError> {
        if !(94..=95).contains(&cycle) {
            return Err(C1NativeError::Schedule);
        }
        if frozen_shape.height == 0 || frozen_shape.width == 0 || frozen_shape.state_channels == 0 {
            return Err(C1NativeError::Geometry);
        }
        if trace_budget_bytes > 500_000_000 {
            return Err(C1NativeError::TraceBudget);
        }
        Ok(Self {
            cycle,
            frozen_shape,
            trace_budget_bytes,
            phase: Phase::Fresh,
            config: None,
            segments: 0,
            per_segment: 0,
            calls: 0,
            next_call: 0,
            records: Vec::new(),
            secondary: None,
        })
    }

    /// Whole-cycle caller explicitly reserves both journals from one RSS allowance.
    /// The primary-only constructor remains a standalone primitive, not C1 admission.
    pub(crate) fn new_registered(cycle: u64, shape: FieldPerceptShape,
        primary_budget: usize, secondary_budget: usize) -> Result<Self, C1NativeError>
    {
        if primary_budget.checked_add(secondary_budget).ok_or(C1NativeError::TraceBudget)? > 500_000_000 {
            return Err(C1NativeError::TraceBudget);
        }
        let mut value = Self::new(cycle, shape, primary_budget)?;
        value.secondary = Some(C1SecondaryRoute::new(cycle, shape, secondary_budget).map_err(C1NativeError::Secondary)?);
        Ok(value)
    }

    pub(crate) fn secondary(&self) -> Result<&C1SecondaryRoute, C1NativeError> {
        self.secondary.as_ref().ok_or(C1NativeError::MissingSecondary)
    }

    pub(crate) fn admit_registered_cycle(&mut self, cycle: u64, shape: FieldPerceptShape) -> Result<(), C1NativeError> {
        if self.secondary.is_none() {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::MissingSecondary);
        }
        self.admit_cycle(cycle, shape)?;
        if let Err(fault) = self.secondary()?.admit(cycle, shape) {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::Secondary(fault));
        }
        Ok(())
    }

    pub(crate) fn check_registered_cycle_finished(&mut self, cycle: u64) -> Result<(), C1NativeError> {
        self.check_cycle_finished(cycle)?;
        let result = self.secondary().and_then(|route| {
            route.finish_cycle(cycle).map_err(C1NativeError::Secondary)?;
            route.validate_finished(cycle, self.records.len()).map_err(C1NativeError::Secondary)
        });
        if result.is_err() { self.phase = Phase::Poisoned; }
        result
    }

    pub(crate) fn ensure_fresh(&mut self) -> Result<(), C1NativeError> {
        if self.phase != Phase::Fresh {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::State);
        }
        Ok(())
    }

    /// Reserve this one-use token at lifecycle entry, before organism mutation.
    /// Admission does not begin a forward; FieldCognition performs that transition.
    pub(crate) fn admit_cycle(
        &mut self,
        expected_cycle: u64,
        expected_shape: FieldPerceptShape,
    ) -> Result<(), C1NativeError> {
        self.ensure_fresh()?;
        self.phase = Phase::Poisoned;
        if self.cycle != expected_cycle {
            return Err(C1NativeError::Schedule);
        }
        if self.frozen_shape != expected_shape {
            return Err(C1NativeError::Geometry);
        }
        self.phase = Phase::CycleAdmitted;
        Ok(())
    }

    /// Standalone fixtures may begin from Fresh. Lifecycle must first admit.
    pub(crate) fn begin_forward(&mut self) -> Result<(), C1NativeError> {
        if self.phase != Phase::Fresh && self.phase != Phase::CycleAdmitted {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::State);
        }
        self.phase = Phase::Armed;
        Ok(())
    }

    /// A skipped, incomplete or wrong-cycle forward cannot produce a valid return.
    pub(crate) fn check_cycle_finished(&mut self, actual_cycle: u64) -> Result<(), C1NativeError> {
        if self.cycle != actual_cycle {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::Schedule);
        }
        if self.phase != Phase::Finished {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::State);
        }
        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<(), C1NativeError> {
        if self.phase != Phase::Running || self.next_call != self.calls {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::State);
        }
        if let Some(route) = self.secondary.as_ref() {
            if let Err(fault) = route.primary_finish() {
                self.phase = Phase::Poisoned;
                return Err(C1NativeError::Secondary(fault));
            }
        }
        self.phase = Phase::Finished;
        Ok(())
    }

    pub(crate) fn records(&self) -> &[FireRecord] {
        &self.records
    }

    pub(crate) fn completed(&self) -> bool {
        self.phase == Phase::Finished
    }

    pub(crate) fn config(&self) -> Option<FieldForwardConfig> {
        self.config
    }
}

impl FieldSettler for C1PrimaryForward {
    type Error = C1NativeError;

    fn prepare(
        &mut self,
        nca: &NCAReasoning,
        config: FieldForwardConfig,
        shape: FieldPerceptShape,
        seed: &Array1<f32>,
    ) -> Result<(), Self::Error> {
        if self.phase == Phase::Fresh {
            self.begin_forward()?;
        }
        if self.phase != Phase::Armed {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::State);
        }
        // Any subsequent early return, including allocation failure, is terminal.
        self.phase = Phase::Poisoned;
        if cfg!(any(feature = "gpu", feature = "cuda-kernels")) {
            return Err(C1NativeError::Profile);
        }
        if shape != self.frozen_shape
            || shape.height != nca.height
            || shape.width != nca.width
            || shape.state_channels != nca.n_state_channels
        {
            return Err(C1NativeError::Geometry);
        }
        if nca.frozen_fire_rolls.is_some() {
            return Err(C1NativeError::FrozenMask);
        }
        nca.validate_cpu_layout()
            .map_err(|e| C1NativeError::Layout(format!("{e}")))?;
        if seed.is_empty() {
            return Err(C1NativeError::EmptySeed);
        }
        let gain = f32::from_bits(config.effective_input_gain_bits);
        if !gain.is_finite()
            || !(1..=256).contains(&config.effective_settle_steps)
            || !(1..=256).contains(&config.effective_microcycles)
        {
            return Err(C1NativeError::Schedule);
        }
        let cells = shape
            .height
            .checked_mul(shape.width)
            .ok_or(C1NativeError::Geometry)?;
        self.segments = if gain > 0.0 { 5 } else { 1 };
        self.per_segment = if gain > 0.0 {
            (config.effective_settle_steps / 5).max(1)
        } else {
            config.effective_settle_steps
        };
        self.calls = config.effective_microcycles * self.segments;
        let records = cells
            .checked_mul(self.calls)
            .and_then(|n| n.checked_mul(self.per_segment))
            .ok_or(C1NativeError::TraceBudget)?;
        let bytes = records
            .checked_mul(std::mem::size_of::<FireRecord>())
            .ok_or(C1NativeError::TraceBudget)?;
        if bytes > self.trace_budget_bytes {
            return Err(C1NativeError::TraceBudget);
        }
        self.records
            .try_reserve_exact(records)
            .map_err(|_| C1NativeError::Allocation)?;
        if self.records.capacity().checked_mul(std::mem::size_of::<FireRecord>())
            .ok_or(C1NativeError::TraceBudget)? > self.trace_budget_bytes {
            return Err(C1NativeError::TraceBudget);
        }
        self.config = Some(config);
        if let Some(route) = self.secondary.as_ref() {
            route.primary_begin(config).map_err(C1NativeError::Secondary)?;
        }
        self.phase = Phase::Running;
        Ok(())
    }

    fn settle(
        &mut self,
        nca: &mut NCAReasoning,
        micro: usize,
        segment: usize,
        max_steps: usize,
    ) -> Result<(), Self::Error> {
        if self.phase != Phase::Running {
            self.phase = Phase::Poisoned;
            return Err(C1NativeError::State);
        }
        self.phase = Phase::Poisoned;
        if self.next_call >= self.calls
            || micro != self.next_call / self.segments
            || segment != self.next_call % self.segments
            || max_steps != self.per_segment
        {
            return Err(C1NativeError::Schedule);
        }
        let shape = self.frozen_shape;
        if nca.height != shape.height
            || nca.width != shape.width
            || nca.n_state_channels != shape.state_channels
        {
            return Err(C1NativeError::Geometry);
        }
        if nca.frozen_fire_rolls.is_some() {
            return Err(C1NativeError::FrozenMask);
        }
        nca.validate_cpu_layout()
            .map_err(|e| C1NativeError::Layout(format!("{e}")))?;
        let before_steps = nca.total_steps;
        before_steps
            .checked_add(max_steps as u64)
            .ok_or(C1NativeError::CounterOverflow)?;
        nca.total_convergences
            .checked_add(1)
            .ok_or(C1NativeError::CounterOverflow)?;
        let cells = shape.height * shape.width; // checked at prepare, shape locked above
        let mut rng = SegmentRng {
            cycle: self.cycle,
            micro: micro as u32,
            segment: segment as u32,
            cells,
            max_draws: max_steps * cells,
            used: 0,
            records: &mut self.records,
        };
        // Preserve native layout guards, snapshot/read order, step/CPU counters,
        // clamp, residual arithmetic, convergence threshold and early stopping.
        let steps = nca.run_until_convergence(&mut rng, max_steps);
        let used = rng.used;
        drop(rng);
        if steps == 0
            || steps > max_steps
            || used != steps * cells
            || nca.total_steps != before_steps + steps as u64
        {
            return Err(C1NativeError::ConsumptionMismatch);
        }
        self.next_call += 1;
        self.phase = Phase::Running;
        Ok(())
    }

    fn refresh_prediction(&mut self, field: &mut crate::field_cognition::FieldCognition) -> Result<(), Self::Error> {
        if let Some(route) = self.secondary.as_ref() {
            if self.phase != Phase::Running || self.next_call != self.calls {
                self.phase = Phase::Poisoned;
                return Err(C1NativeError::State);
            }
            self.phase = Phase::Poisoned;
            route.primary_words(self.records.len()).map_err(C1NativeError::Secondary)?;
            field.c1_refresh_prediction(route, Parent::Primary).map_err(C1NativeError::Secondary)?;
            self.phase = Phase::Running;
        } else {
            // Standalone primary-only primitive. Actual lifecycle rejects this
            // token in admit_registered_cycle before any organism mutation.
            field.refresh_forward_prediction();
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RngAdapterViolation {
    ExcessWord,
    UnsupportedMethod,
    InvalidAddress,
}

struct SegmentRng<'a> {
    cycle: u64,
    micro: u32,
    segment: u32,
    cells: usize,
    max_draws: usize,
    used: usize,
    records: &'a mut Vec<FireRecord>,
}

impl RngCore for SegmentRng<'_> {
    fn next_u32(&mut self) -> u32 {
        if self.used >= self.max_draws {
            std::panic::panic_any(RngAdapterViolation::ExcessWord);
        }
        let address = FireAddress::new(
            self.cycle,
            self.micro,
            self.segment,
            (self.used / self.cells) as u32,
            (self.used % self.cells) as u64,
            self.cells as u64,
        )
        .unwrap_or_else(|_| std::panic::panic_any(RngAdapterViolation::InvalidAddress));
        let result = draw(&address);
        self.records.push(FireRecord {
            address,
            word: result.word,
            float_bits: result.uniform().to_bits(),
        });
        self.used += 1;
        result.word
    }

    fn next_u64(&mut self) -> u64 {
        std::panic::panic_any(RngAdapterViolation::UnsupportedMethod)
    }

    fn fill_bytes(&mut self, _dest: &mut [u8]) {
        std::panic::panic_any(RngAdapterViolation::UnsupportedMethod)
    }

    fn try_fill_bytes(&mut self, _dest: &mut [u8]) -> Result<(), rand::Error> {
        std::panic::panic_any(RngAdapterViolation::UnsupportedMethod)
    }
}

#[cfg(test)]
mod tests;

mod readback;
pub(crate) use readback::C1PrimaryReadbackFault;
