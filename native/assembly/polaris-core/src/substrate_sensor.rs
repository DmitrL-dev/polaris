//! Bounded wall-time accounting for substrate phases and completed cycles.
//!
//! Invocation latency, amortized completed-cycle phase cost, and whole-cycle wall
//! time are distinct. Wall time includes scheduling delays; it is not process CPU
//! time or energy. The historical `compute_overhead_ratio` name is retained for
//! callers, but reports only relative slowdown against a comparable observed best.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

const HISTORY_LEN: usize = 1000;
const PHASE_COUNT: usize = 12;
const MAX_KERNELS: usize = 64;
const MAX_KERNEL_NAME_BYTES: usize = 128;
const HOT_PATH_THRESHOLD_NS: u64 = 100_000;

/// Non-overlapping top-level spans. Kernel subspans never enter their sum.
/// New variants are appended to preserve historical serialized discriminants.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CyclePhase {
    Forward,
    BptBackward,
    LocalPlasticity,
    PredictiveCoding,
    Consolidation,
    SelfModCheck,
    IO,
    /// External evaluator wall time, not hypothalamus integration.
    Drive,
    Conscience,
    Other,
    /// The actual CPU field forward, distinct from residual dense forward.
    FieldForward,
    /// Actual CPU field learning, including its competence gate when used.
    FieldLearning,
}

impl CyclePhase {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Forward => "Forward",
            Self::BptBackward => "BptBackward",
            Self::LocalPlasticity => "LocalPlasticity",
            Self::PredictiveCoding => "PredictiveCoding",
            Self::Consolidation => "Consolidation",
            Self::SelfModCheck => "SelfModCheck",
            Self::IO => "IO",
            Self::Drive => "Drive",
            Self::Conscience => "Conscience",
            Self::Other => "Other",
            Self::FieldForward => "FieldForward",
            Self::FieldLearning => "FieldLearning",
        }
    }

    pub fn all() -> [Self; PHASE_COUNT] {
        [
            Self::Forward,
            Self::BptBackward,
            Self::LocalPlasticity,
            Self::PredictiveCoding,
            Self::Consolidation,
            Self::SelfModCheck,
            Self::IO,
            Self::Drive,
            Self::Conscience,
            Self::Other,
            Self::FieldForward,
            Self::FieldLearning,
        ]
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Per-invocation latency distribution. It is never a cycle-cost baseline.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PhaseStats {
    samples: VecDeque<u64>,
    pub total_ns: u64,
    pub n_samples: u64,
}

impl PhaseStats {
    pub fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(HISTORY_LEN),
            total_ns: 0,
            n_samples: 0,
        }
    }
    pub fn record(&mut self, ns: u64) {
        self.samples.push_back(ns);
        if self.samples.len() > HISTORY_LEN {
            self.samples.pop_front();
        }
        self.total_ns = self.total_ns.saturating_add(ns);
        self.n_samples = self.n_samples.saturating_add(1);
    }
    pub fn mean_ns(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        // A rolling sum can exceed u64 even though each measurement does not.
        self.samples.iter().map(|&n| n as u128).sum::<u128>() as f64 / self.samples.len() as f64
    }
    pub fn p99_ns(&self) -> u64 {
        percentile99(self.samples.iter().copied())
    }
    pub fn lifetime_mean_ns(&self) -> f64 {
        if self.n_samples == 0 {
            0.0
        } else {
            self.total_ns as f64 / self.n_samples as f64
        }
    }
}
impl Default for PhaseStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Cheap execution shape/mode identity, excluding learned weight/grid bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "native-resource-restart-v1", derive(Serialize,Deserialize))]
pub struct FieldCostContext {
    pub dimensions: [usize; 5], // height, width, state, identity, goal channels
    pub grid_shape: (usize, usize, usize),
    pub percept_filter_shape: (usize, usize, usize),
    pub perception_shape: (usize, usize),
    pub update_shape: (usize, usize),
    pub settle_steps: usize,
    pub microcycles: usize,
    pub input_gain_bits: u32,
    pub firing_rate_bits: u32,
    pub standardize: bool,
    pub norm_target_bits: u32,
    pub anchor_beta_bits: u32,
    /// NCA reset generation detects same-shape resurrection without weight hashes.
    pub reset_generation: u64,
    pub standardize_meanonly: bool,
    pub composition_shapes: Option<[(usize, usize); 3]>,
    pub composition_gain_bits: u32,
    pub frozen_firing: bool,
    pub gate_enabled: bool,
    pub tanh_bound: bool,
    pub leak_rate_bits: u32,
    /// Effective runtime CPU parallel/read selectors; thread profile is external.
    pub parallel_step: bool,
    pub parallel_read: bool,
    /// A transient text-gain execution must not masquerade as ordinary forward.
    pub text_blended: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "native-resource-restart-v1", derive(Serialize,Deserialize))]
pub struct CostContext {
    pub dense_model_dim: usize,
    pub field: Option<FieldCostContext>,
    /// Caller-owned fixed backend/thread profile. Change this when that profile changes.
    pub execution_profile: u64,
}

/// One finalized receipt. Mixed-configuration costs remain visible here but are
/// excluded from the comparable rolling window and observed best.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "native-resource-restart-v1", derive(Serialize,Deserialize,PartialEq))]
pub struct CycleCostReceipt {
    pub cycle: u64,
    pub epoch: u64,
    pub entry_context: CostContext,
    pub exit_context: CostContext,
    /// Last actual field-forward configuration, including temporary restored gain.
    pub field_forward_context: Option<CostContext>,
    pub mixed_configuration: bool,
    pub comparable: bool,
    pub invalid_wall_envelope: bool,
    pub measurement_saturated: bool,
    pub phase_ns: [u64; PHASE_COUNT],
    pub phase_calls: [u64; PHASE_COUNT],
    pub instrumented_wall_ns: u64,
    pub whole_wall_ns: Option<u64>,
    /// None for manual/overlapping spans exceeding the wall envelope.
    pub uninstrumented_wall_ns: Option<u64>,
    /// Named subspans; not added again to instrumented_wall_ns.
    pub kernel_ns: Vec<(String, u64)>,
}
impl CycleCostReceipt {
    pub fn phase_ns(&self, phase: CyclePhase) -> u64 {
        self.phase_ns[phase.index()]
    }
    pub fn phase_calls(&self, phase: CyclePhase) -> u64 {
        self.phase_calls[phase.index()]
    }
}

#[derive(Clone, Default)]
struct RuntimeCosts {
    pending_ns: [u64; PHASE_COUNT],
    pending_saturated: bool,
    pending_calls: [u64; PHASE_COUNT],
    pending_kernels: HashMap<String, u64>,
    active: Option<CostContext>,
    last_observed: Option<CostContext>,
    field_forward_context: Option<CostContext>,
    mixed: bool,
    context: Option<CostContext>,
    epoch: u64,
    epoch_exhausted: bool,
    raw: VecDeque<CycleCostReceipt>,
    comparable: VecDeque<CycleCostReceipt>,
    phase_sums: [u128; PHASE_COUNT],
    kernel_sums: HashMap<String, u128>,
    total_sum: u128,
    abandoned_cycles: u64,
    dropped_kernel_calls: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Bottleneck {
    pub dominant_phase: CyclePhase,
    /// Share of instrumented wall time, amortized across comparable completed cycles.
    pub dominance_fraction: f32,
    /// p99 of completed per-cycle totals for this phase (including absent=zero).
    /// Use invocation_stats() for explicitly per-call latency distributions.
    pub p99_us: f64,
    pub is_hot: bool,
    pub suggested_primitive: Option<String>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct SubstrateSensor {
    // Keep the historical serialized field order; runtime accounting is skipped.
    phases: HashMap<CyclePhase, PhaseStats>,
    pub total_cycles: u64,
    /// Best positive instrumented phase-wall sum in the current configuration epoch.
    /// An observed comparison point, never a theoretical/removable-cost bound.
    pub best_cycle_ns: u64,
    #[serde(default)]
    pub kernel_stats: HashMap<String, PhaseStats>,
    #[serde(skip)]
    runtime: RuntimeCosts,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_observer: Option<c1_replay::C1FrozenSensor>,
}

impl SubstrateSensor {
    pub fn new() -> Self {
        Self {
            phases: CyclePhase::all()
                .into_iter()
                .map(|p| (p, PhaseStats::new()))
                .collect(),
            total_cycles: 0,
            best_cycle_ns: u64::MAX,
            kernel_stats: HashMap::new(),
            runtime: RuntimeCosts::default(),
            #[cfg(feature = "c1-replay-v1")]
            c1_observer: None,
        }
    }

    /// Begin a macro-cycle with its current actual configuration. A prior unfinished
    /// cycle (e.g. unwind) is discarded, never silently merged into the next one.
    pub fn begin_cycle(&mut self, context: CostContext) {
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record(c1_replay::C1SensorEvent::BeginCycle(context.clone())) {
            return;
        }
        if self.runtime.active.is_some()
            || self.runtime.pending_calls.iter().any(|&n| n != 0)
            || !self.runtime.pending_kernels.is_empty()
        {
            self.runtime.abandoned_cycles = self.runtime.abandoned_cycles.saturating_add(1);
        }
        self.clear_pending();
        if self.runtime.context.as_ref() != Some(&context) {
            self.reset_comparison(context.clone());
        }
        self.runtime.active = Some(context.clone());
        self.runtime.last_observed = Some(context);
    }

    /// Check actual execution settings and exit shape. Transient changes remain
    /// mixed even if the entry configuration is restored before finalization.
    pub fn observe_context(&mut self, context: CostContext) {
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record(c1_replay::C1SensorEvent::ObserveContext(context.clone())) {
            return;
        }
        if self.runtime.active.is_none() {
            self.runtime.active = Some(self.runtime.context.clone().unwrap_or_default());
        }
        if self.runtime.active.as_ref() != Some(&context) {
            self.runtime.mixed = true;
        }
        self.runtime.last_observed = Some(context);
    }

    /// Capture the actual completed forward settings separately from the exit
    /// context, which can already have restored a temporary gain.
    pub fn observe_field_forward_context(&mut self, context: CostContext) {
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record(c1_replay::C1SensorEvent::ObserveFieldForward(context.clone())) {
            return;
        }
        self.observe_context(context.clone());
        self.runtime.field_forward_context = Some(context);
    }

    fn clear_pending(&mut self) {
        self.runtime.pending_ns = [0; PHASE_COUNT];
        self.runtime.pending_saturated = false;
        self.runtime.pending_calls = [0; PHASE_COUNT];
        self.runtime.pending_kernels.clear();
        self.runtime.active = None;
        self.runtime.last_observed = None;
        self.runtime.field_forward_context = None;
        self.runtime.mixed = false;
    }

    fn reset_comparison(&mut self, context: CostContext) {
        self.runtime.epoch_exhausted |= self.runtime.epoch == u64::MAX;
        self.runtime.epoch = self.runtime.epoch.saturating_add(1);
        self.runtime.context = Some(context);
        self.runtime.comparable.clear();
        self.runtime.phase_sums = [0; PHASE_COUNT];
        self.runtime.kernel_sums.clear();
        self.runtime.total_sum = 0;
        self.best_cycle_ns = u64::MAX;
    }

    pub fn context_epoch(&self) -> u64 {
        self.runtime.epoch
    }
    pub fn comparable_cycle_count(&self) -> usize {
        if self.runtime.mixed {
            0
        } else {
            self.runtime.comparable.len()
        }
    }
    pub fn slowdown_is_valid(&self) -> bool {
        !self.runtime.mixed
            && self.runtime.comparable.len() >= 2
            && self
                .runtime
                .comparable
                .back()
                .map(|r| r.instrumented_wall_ns > 0)
                .unwrap_or(false)
            && self.best_cycle_ns != u64::MAX
            && !self.runtime.epoch_exhausted
    }
    pub fn completed_receipts(&self) -> &VecDeque<CycleCostReceipt> {
        &self.runtime.raw
    }
    pub fn last_completed(&self) -> Option<&CycleCostReceipt> {
        self.runtime.raw.back()
    }
    pub fn abandoned_cycle_count(&self) -> u64 {
        self.runtime.abandoned_cycles
    }
    pub fn dropped_kernel_call_count(&self) -> u64 {
        self.runtime.dropped_kernel_calls
    }
    pub fn invocation_stats(&self, phase: CyclePhase) -> Option<&PhaseStats> {
        self.phases.get(&phase)
    }

    /// Invocation statistics are separate from the completed, amortized kernel view.
    /// At most MAX_KERNELS distinct bounded names are admitted during this run.
    pub fn record_kernel(&mut self, name: &str, ns: u64) {
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record_kernel(name, ns) {
            return;
        }
        if name.len() > MAX_KERNEL_NAME_BYTES
            || (!self.kernel_stats.contains_key(name) && self.kernel_stats.len() >= MAX_KERNELS)
            || (!self.runtime.pending_kernels.contains_key(name)
                && self.runtime.pending_kernels.len() >= MAX_KERNELS)
        {
            self.runtime.dropped_kernel_calls = self.runtime.dropped_kernel_calls.saturating_add(1);
            return;
        }
        self.kernel_stats
            .entry(name.to_owned())
            .or_default()
            .record(ns);
        let total = self
            .runtime
            .pending_kernels
            .entry(name.to_owned())
            .or_default();
        self.runtime.pending_saturated |= total.checked_add(ns).is_none();
        *total = total.saturating_add(ns);
    }

    pub fn kernel_scope(&mut self, name: &'static str) -> KernelScopeGuard<'_> {
        KernelScopeGuard {
            name,
            start: Instant::now(),
            sensor: self,
        }
    }
    pub fn dominant_kernel(&self) -> Option<(String, f64, f32)> {
        self.kernel_breakdown().into_iter().next()
    }
    /// Amortized kernel wall totals over the same completed comparable window.
    pub fn kernel_breakdown(&self) -> Vec<(String, f64, f32)> {
        let count = self.comparable_cycle_count();
        if count == 0 {
            return Vec::new();
        }
        let total: u128 = self.runtime.kernel_sums.values().sum();
        let mut out: Vec<_> = self
            .runtime
            .kernel_sums
            .iter()
            .map(|(name, &sum)| {
                (
                    name.clone(),
                    sum as f64 / count as f64,
                    if total == 0 {
                        0.0
                    } else {
                        (sum as f64 / total as f64) as f32
                    },
                )
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Safe exclusive borrowing prevents a guard from escaping or its sensor moving.
    /// ```compile_fail
    /// use polaris_core::substrate_sensor::{SubstrateSensor, CyclePhase};
    /// let guard = { let mut sensor = Box::new(SubstrateSensor::new());
    ///     sensor.scope(CyclePhase::Forward) };
    /// drop(guard);
    /// ```
    pub fn scope(&mut self, phase: CyclePhase) -> ScopeGuard<'_> {
        ScopeGuard {
            phase,
            start: Instant::now(),
            sensor: self,
        }
    }
    /// Every invocation contributes to the pending cycle; absent phases remain zero.
    pub fn record(&mut self, phase: CyclePhase, ns: u64) {
        #[cfg(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")))]
        let ns = crate::body_replay::phase(phase.index(), ns);
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record(c1_replay::C1SensorEvent::Phase { phase, ns }) {
            return;
        }
        self.phases.entry(phase).or_default().record(ns);
        let index = phase.index();
        self.runtime.pending_saturated |= self.runtime.pending_ns[index].checked_add(ns).is_none()
            || self.runtime.pending_calls[index] == u64::MAX;
        self.runtime.pending_ns[index] = self.runtime.pending_ns[index].saturating_add(ns);
        self.runtime.pending_calls[index] = self.runtime.pending_calls[index].saturating_add(1);
    }

    /// Compatibility finalizer for callers without a whole-cycle wall envelope.
    /// Each call explicitly completes a cycle, including an empty one. Unscoped
    /// callers assert one implicit configuration; lifecycle always supplies a key.
    pub fn end_cycle(&mut self) {
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record(c1_replay::C1SensorEvent::EndCycle) {
            return;
        }
        self.finish_cycle(None);
    }

    /// Whole wall time includes the caller's complete tail and result construction.
    /// Manual finalization is deliberately omitted on unwind; begin_cycle discards
    /// any interrupted pending sample. This does not measure independent process CPU.
    pub fn end_cycle_with_wall(&mut self, wall_ns: u64, exit_context: CostContext) {
        #[cfg(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")))]
        let wall_ns = crate::body_replay::wall(self.total_cycles + 1, wall_ns);
        #[cfg(feature = "c1-replay-v1")]
        if self.c1_record(c1_replay::C1SensorEvent::EndCycleWithWall { wall_ns, exit_context: exit_context.clone() }) {
            return;
        }
        self.observe_context(exit_context);
        self.finish_cycle(Some(wall_ns));
    }

    fn finish_cycle(&mut self, whole_wall_ns: Option<u64>) {
        let entry = self
            .runtime
            .active
            .clone()
            .or_else(|| self.runtime.context.clone())
            .unwrap_or_default();
        let exit = self
            .runtime
            .last_observed
            .clone()
            .unwrap_or_else(|| entry.clone());
        if self.runtime.context.is_none() {
            self.reset_comparison(entry.clone());
        }
        let mixed = self.runtime.mixed || entry != exit;
        let phase_ns = self.runtime.pending_ns;
        let phase_calls = self.runtime.pending_calls;
        let wide_total: u128 = phase_ns.iter().map(|&ns| ns as u128).sum();
        let instrumented_wall_ns = wide_total.min(u64::MAX as u128) as u64;
        let measurement_saturated = self.runtime.pending_saturated || wide_total > u64::MAX as u128;
        let uninstrumented_wall_ns =
            whole_wall_ns.and_then(|wall| wall.checked_sub(instrumented_wall_ns));
        let invalid_wall_envelope = whole_wall_ns.is_some() && uninstrumented_wall_ns.is_none();
        // Invalid receipts remain diagnostic only and close the comparison window.
        if mixed || invalid_wall_envelope || measurement_saturated {
            self.reset_comparison(exit.clone());
        }
        self.total_cycles = self.total_cycles.saturating_add(1);
        let receipt = CycleCostReceipt {
            cycle: self.total_cycles,
            epoch: self.runtime.epoch,
            entry_context: entry,
            exit_context: exit,
            field_forward_context: self.runtime.field_forward_context.clone(),
            mixed_configuration: mixed,
            comparable: !mixed
                && !invalid_wall_envelope
                && !measurement_saturated
                && !self.runtime.epoch_exhausted,
            invalid_wall_envelope,
            measurement_saturated,
            phase_ns,
            phase_calls,
            instrumented_wall_ns,
            whole_wall_ns,
            uninstrumented_wall_ns,
            kernel_ns: self
                .runtime
                .pending_kernels
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect(),
        };
        if receipt.comparable {
            if instrumented_wall_ns > 0 {
                self.best_cycle_ns = self.best_cycle_ns.min(instrumented_wall_ns);
            }
            for (sum, &ns) in self.runtime.phase_sums.iter_mut().zip(&phase_ns) {
                *sum += ns as u128;
            }
            self.runtime.total_sum += instrumented_wall_ns as u128;
            for (name, ns) in &receipt.kernel_ns {
                *self.runtime.kernel_sums.entry(name.clone()).or_default() += *ns as u128;
            }
            self.runtime.comparable.push_back(receipt.clone());
            if self.runtime.comparable.len() > HISTORY_LEN {
                let old = self.runtime.comparable.pop_front().unwrap();
                for (sum, ns) in self.runtime.phase_sums.iter_mut().zip(old.phase_ns) {
                    *sum -= ns as u128;
                }
                self.runtime.total_sum -= old.instrumented_wall_ns as u128;
                for (name, ns) in old.kernel_ns {
                    if let Some(sum) = self.runtime.kernel_sums.get_mut(&name) {
                        *sum -= ns as u128;
                    }
                }
            }
        }
        self.runtime.raw.push_back(receipt);
        if self.runtime.raw.len() > HISTORY_LEN {
            self.runtime.raw.pop_front();
        }
        self.clear_pending();
    }

    /// Relative slowdown of the completed comparable mean against its observed best.
    /// It establishes neither removable overhead nor energy/learning benefit.
    /// Pending invocations and legacy deserialized invocation history never enter it.
    pub fn compute_overhead_ratio(&self) -> f32 {
        if !self.slowdown_is_valid() {
            return 0.0;
        }
        let mean = self.runtime.total_sum as f64 / self.runtime.comparable.len() as f64;
        if mean <= 0.0 {
            0.0
        } else {
            ((mean - self.best_cycle_ns as f64).max(0.0) / mean) as f32
        }
    }
    pub fn breakdown(&self) -> Vec<(CyclePhase, f64, f32)> {
        let count = self.comparable_cycle_count();
        let total: u128 = if count == 0 {
            0
        } else {
            self.runtime.phase_sums.iter().sum()
        };
        let mut out: Vec<_> = CyclePhase::all()
            .into_iter()
            .map(|phase| {
                let sum = self.runtime.phase_sums[phase.index()];
                (
                    phase,
                    if count == 0 {
                        0.0
                    } else {
                        sum as f64 / count as f64
                    },
                    if total == 0 {
                        0.0
                    } else {
                        (sum as f64 / total as f64) as f32
                    },
                )
            })
            .collect();
        out.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.index().cmp(&b.0.index()))
        });
        out
    }
    pub fn bottleneck(&self) -> Bottleneck {
        let (phase, mean, fraction) = self.breakdown().into_iter().next().unwrap();
        let phase = if mean == 0.0 {
            CyclePhase::Other
        } else {
            phase
        };
        let p99_us = if self.comparable_cycle_count() == 0 {
            0.0
        } else {
            percentile99(self.runtime.comparable.iter().map(|r| r.phase_ns(phase))) as f64 / 1000.0
        };
        let suggested = match phase {
            CyclePhase::Forward => Some("fused_forward_error".to_owned()),
            CyclePhase::PredictiveCoding => Some("predictive_coding_core".to_owned()),
            CyclePhase::BptBackward => Some("warp_reduce_sum_global".to_owned()),
            _ => None,
        };
        Bottleneck {
            dominant_phase: phase,
            dominance_fraction: fraction,
            p99_us,
            is_hot: mean > HOT_PATH_THRESHOLD_NS as f64,
            suggested_primitive: suggested,
        }
    }
    pub fn as_drive_input(&self) -> f32 {
        let bn = self.bottleneck();
        (self.compute_overhead_ratio()
            + if bn.is_hot { 0.2 } else { 0.0 }
            + bn.dominance_fraction * 0.3)
            .clamp(0.0, 1.0)
    }
    pub fn manifest(&self) -> String {
        let bn = self.bottleneck();
        let mut s = format!("=== SUBSTRATE SENSOR ===\nCycles observed: {}\nContext epoch: {} ({} comparable cycles)\n",
            self.total_cycles, self.context_epoch(), self.comparable_cycle_count());
        if self.comparable_cycle_count() > 0 && self.best_cycle_ns != u64::MAX {
            s.push_str(&format!(
                "Best observed instrumented cycle wall: {:.1} µs\n",
                self.best_cycle_ns as f64 / 1000.0
            ));
        }
        s.push_str(&format!(
            "Relative slowdown proxy: {:.2} (valid={})\n",
            self.compute_overhead_ratio(),
            self.slowdown_is_valid()
        ));
        if let Some(last) = self.last_completed() {
            s.push_str(&format!("Last instrumented wall: {} ns; whole wall: {:?} ns; uninstrumented remainder: {:?} ns; mixed={}\n",
                last.instrumented_wall_ns, last.whole_wall_ns, last.uninstrumented_wall_ns, last.mixed_configuration));
        }
        s.push_str(&format!(
            "Bottleneck: {} ({:.1}% of instrumented wall, per-cycle p99={:.1}µs)\n",
            bn.dominant_phase.name(),
            bn.dominance_fraction * 100.0,
            bn.p99_us
        ));
        if let Some(p) = bn.suggested_primitive {
            s.push_str(&format!("Suggested HPC primitive: {}\n", p));
        }
        s.push_str("Amortized completed-cycle phase wall:\n");
        for (phase, mean, frac) in self.breakdown().iter().take(5) {
            s.push_str(&format!(
                "  {:>17}: {:>6.1}µs ({:>4.1}%)\n",
                phase.name(),
                mean / 1000.0,
                frac * 100.0
            ));
        }
        s
    }
}
impl Default for SubstrateSensor {
    fn default() -> Self {
        Self::new()
    }
}

fn percentile99(values: impl Iterator<Item = u64>) -> u64 {
    let mut sorted: Vec<u64> = values.collect();
    if sorted.is_empty() {
        return 0;
    }
    sorted.sort_unstable();
    let index = (sorted.len() * 99).div_ceil(100).saturating_sub(1);
    sorted[index]
}

pub fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

pub struct ScopeGuard<'a> {
    phase: CyclePhase,
    start: Instant,
    sensor: &'a mut SubstrateSensor,
}
impl Drop for ScopeGuard<'_> {
    fn drop(&mut self) {
        self.sensor.record(self.phase, elapsed_ns(self.start));
    }
}
pub struct KernelScopeGuard<'a> {
    name: &'static str,
    start: Instant,
    sensor: &'a mut SubstrateSensor,
}
impl Drop for KernelScopeGuard<'_> {
    fn drop(&mut self) {
        self.sensor.record_kernel(self.name, elapsed_ns(self.start));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::sleep;
    use std::time::Duration;

    #[test]
    fn new_sensor_has_no_data() {
        let s = SubstrateSensor::new();
        assert_eq!(s.total_cycles, 0);
        assert_eq!(s.compute_overhead_ratio(), 0.0);
    }

    #[test]
    fn record_phase_accumulates() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 1000);
        s.record(CyclePhase::Forward, 2000);
        let stats = s.phases.get(&CyclePhase::Forward).unwrap();
        assert_eq!(stats.mean_ns(), 1500.0);
        assert_eq!(stats.n_samples, 2);
    }

    #[test]
    fn scope_guard_records_elapsed() {
        let mut s = SubstrateSensor::new();
        {
            let _g = s.scope(CyclePhase::Forward);
            sleep(Duration::from_millis(2));
        }
        let stats = s.phases.get(&CyclePhase::Forward).unwrap();
        assert!(stats.n_samples >= 1);
        assert!(
            stats.mean_ns() > 1_000_000.0,
            "Expected >1ms mean, got {}",
            stats.mean_ns()
        );
    }

    #[test]
    fn bottleneck_finds_dominant_phase() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 1000);
        s.record(CyclePhase::PredictiveCoding, 100);
        s.record(CyclePhase::Drive, 50);
        s.end_cycle();
        let bn = s.bottleneck();
        assert_eq!(bn.dominant_phase, CyclePhase::Forward);
        assert!(bn.dominance_fraction > 0.7);
    }

    #[test]
    fn bottleneck_suggests_hpc_primitive() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 1_000_000);
        s.end_cycle();
        let bn = s.bottleneck();
        assert!(bn.is_hot);
        assert_eq!(
            bn.suggested_primitive,
            Some("fused_forward_error".to_string())
        );
    }

    #[test]
    fn end_cycle_updates_best() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 5000);
        s.end_cycle();
        let first_best = s.best_cycle_ns;
        s.record(CyclePhase::Forward, 1000);
        s.end_cycle();
        assert!(
            s.best_cycle_ns < first_best,
            "Best should update on faster cycle"
        );
    }

    #[test]
    fn compute_overhead_increases_when_slowing_down() {
        let mut s = SubstrateSensor::new();
        // Establish a "best" baseline by simulating fast cycle
        s.record(CyclePhase::Forward, 100);
        s.end_cycle();
        // Now slow down
        for _ in 0..10 {
            s.record(CyclePhase::Forward, 1000);
            s.end_cycle();
        }
        let overhead = s.compute_overhead_ratio();
        assert!(
            overhead > 0.8,
            "Overhead should be high after slowing 10×, got {}",
            overhead
        );
    }

    #[test]
    fn drive_input_is_in_unit_range() {
        let mut s = SubstrateSensor::new();
        for _ in 0..100 {
            s.record(CyclePhase::Forward, 5_000_000); // very hot
            s.end_cycle();
        }
        let input = s.as_drive_input();
        assert!(
            input >= 0.0 && input <= 1.0,
            "Drive input should be in [0,1], got {}",
            input
        );
        assert!(input > 0.1, "Hot path should produce positive drive input");
    }

    #[test]
    fn breakdown_is_sorted_by_mean() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 100);
        s.record(CyclePhase::PredictiveCoding, 1000);
        s.record(CyclePhase::Drive, 500);
        s.end_cycle();
        let bd = s.breakdown();
        // First entry should be the slowest
        assert_eq!(bd[0].0, CyclePhase::PredictiveCoding);
    }

    #[test]
    fn manifest_renders_with_no_data() {
        let s = SubstrateSensor::new();
        let m = s.manifest();
        assert!(m.contains("SUBSTRATE SENSOR"));
    }

    #[test]
    fn manifest_describes_bottleneck() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 200_000);
        s.end_cycle();
        let m = s.manifest();
        assert!(m.contains("Forward"));
        assert!(m.contains("fused_forward_error"));
    }
    fn context(dim: usize) -> CostContext {
        CostContext {
            dense_model_dim: dim,
            ..CostContext::default()
        }
    }

    #[test]
    fn repeated_rare_and_empty_cycles_have_exact_completed_totals() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 10);
        s.record(CyclePhase::Forward, 20);
        s.record(CyclePhase::Consolidation, 1000);
        s.end_cycle();
        assert_eq!(s.last_completed().unwrap().instrumented_wall_ns, 1030);
        assert_eq!(
            s.last_completed().unwrap().phase_calls(CyclePhase::Forward),
            2
        );
        s.record(CyclePhase::Forward, 10);
        s.end_cycle();
        assert_eq!(s.last_completed().unwrap().instrumented_wall_ns, 10);
        assert_eq!(
            s.last_completed()
                .unwrap()
                .phase_ns(CyclePhase::Consolidation),
            0
        );
        s.end_cycle();
        assert_eq!(s.last_completed().unwrap().instrumented_wall_ns, 0);
        assert_eq!(
            s.last_completed().unwrap().phase_calls(CyclePhase::Forward),
            0
        );
        assert!(!s.slowdown_is_valid());
        assert_eq!(s.total_cycles, 3);
        assert_eq!(
            s.invocation_stats(CyclePhase::Forward).unwrap().n_samples,
            3
        );
    }

    #[test]
    fn pending_work_cannot_leak_to_cycle_consumers() {
        let mut s = SubstrateSensor::new();
        s.record(CyclePhase::Forward, 10);
        s.record_kernel("forward", 7);
        assert!(s.last_completed().is_none());
        assert_eq!(s.bottleneck().dominance_fraction, 0.0);
        assert!(s.dominant_kernel().is_none());
        s.end_cycle();
        let before = s.breakdown();
        let kernel_before = s.kernel_breakdown();
        s.record(CyclePhase::Consolidation, 9999);
        s.record_kernel("slow", 9999);
        assert_eq!(s.breakdown(), before);
        assert_eq!(s.kernel_breakdown(), kernel_before);
        assert_eq!(s.best_cycle_ns, 10);
        s.end_cycle();
        assert_eq!(s.bottleneck().dominant_phase, CyclePhase::Consolidation);
    }

    #[test]
    fn changed_context_resets_and_returning_to_old_context_does_not_reuse_it() {
        let mut s = SubstrateSensor::new();
        for (ctx, duration) in [(1, 10), (1, 100), (2, 1000), (2, 2000), (1, 500)] {
            let old_epoch = s.context_epoch();
            s.begin_cycle(context(ctx));
            if ctx == 2 && duration == 1000 {
                assert!(s.context_epoch() > old_epoch);
                assert_eq!(s.compute_overhead_ratio(), 0.0);
                assert_eq!(s.best_cycle_ns, u64::MAX);
            }
            s.record(CyclePhase::Forward, duration);
            s.end_cycle();
            if duration == 100 {
                assert!(s.compute_overhead_ratio() > 0.8);
            }
            if duration == 1000 {
                assert_eq!(s.best_cycle_ns, 1000);
            }
            if duration == 2000 {
                assert!(s.slowdown_is_valid());
            }
        }
        assert_eq!(s.best_cycle_ns, 500);
        assert_eq!(s.context_epoch(), 3);
        assert_eq!(s.comparable_cycle_count(), 1);
        assert_eq!(s.completed_receipts().len(), 5);
    }

    #[test]
    fn mixed_configuration_abstains_immediately_and_retains_raw_receipt() {
        let mut s = SubstrateSensor::new();
        for duration in [10, 100] {
            s.begin_cycle(context(1));
            s.record(CyclePhase::Forward, duration);
            s.end_cycle_with_wall(duration + 20, context(1));
        }
        assert!(s.slowdown_is_valid());
        s.begin_cycle(context(1));
        s.record(CyclePhase::Forward, 50);
        s.observe_field_forward_context(context(2));
        assert!(!s.slowdown_is_valid());
        assert_eq!(s.as_drive_input(), 0.0);
        assert!(s
            .breakdown()
            .iter()
            .all(|(_, mean, fraction)| *mean == 0.0 && *fraction == 0.0));
        // A transient change restored before return must still be mixed.
        s.end_cycle_with_wall(80, context(1));
        let receipt = s.last_completed().unwrap();
        assert!(receipt.mixed_configuration);
        assert_eq!(receipt.field_forward_context, Some(context(2)));
        assert!(!receipt.comparable);
        assert_eq!(receipt.instrumented_wall_ns, 50);
        assert_eq!(receipt.whole_wall_ns, Some(80));
        assert_eq!(receipt.uninstrumented_wall_ns, Some(30));
        assert_eq!(s.best_cycle_ns, u64::MAX);
        assert_eq!(s.comparable_cycle_count(), 0);
    }

    #[test]
    fn invalid_envelope_and_saturated_measurements_are_diagnostic_only() {
        let mut s = SubstrateSensor::new();
        s.begin_cycle(context(1));
        s.record(CyclePhase::Forward, 20);
        s.end_cycle_with_wall(10, context(1));
        assert!(s.last_completed().unwrap().invalid_wall_envelope);
        assert!(!s.last_completed().unwrap().comparable);
        s.begin_cycle(context(1));
        s.record(CyclePhase::Forward, u64::MAX);
        s.record(CyclePhase::Forward, 1);
        s.end_cycle();
        assert_eq!(s.last_completed().unwrap().instrumented_wall_ns, u64::MAX);
        assert!(s.last_completed().unwrap().measurement_saturated);
        assert!(!s.last_completed().unwrap().comparable);
        assert_eq!(s.compute_overhead_ratio(), 0.0);
        let stats = s.invocation_stats(CyclePhase::Forward).unwrap();
        assert_eq!(stats.total_ns, u64::MAX);
        assert!(stats.mean_ns().is_finite());
    }

    #[test]
    fn counters_saturate_without_wraparound() {
        let mut stats = PhaseStats::new();
        stats.n_samples = u64::MAX;
        stats.record(u64::MAX);
        stats.record(u64::MAX);
        assert_eq!(stats.n_samples, u64::MAX);
        assert_eq!(stats.total_ns, u64::MAX);
        assert_eq!(stats.mean_ns(), u64::MAX as f64);
        let mut s = SubstrateSensor::new();
        s.total_cycles = u64::MAX;
        s.runtime.epoch = u64::MAX;
        s.begin_cycle(context(1));
        s.record(CyclePhase::Forward, 1);
        s.end_cycle();
        assert_eq!(s.total_cycles, u64::MAX);
        assert_eq!(s.context_epoch(), u64::MAX);
        assert!(!s.last_completed().unwrap().comparable);
    }

    #[test]
    fn rings_and_kernel_names_remain_bounded() {
        let mut s = SubstrateSensor::new();
        for i in 0..HISTORY_LEN + 20 {
            s.record(CyclePhase::Forward, i as u64 + 1);
            s.end_cycle();
        }
        assert_eq!(s.completed_receipts().len(), HISTORY_LEN);
        assert_eq!(s.comparable_cycle_count(), HISTORY_LEN);
        assert_eq!(
            s.invocation_stats(CyclePhase::Forward)
                .unwrap()
                .samples
                .len(),
            HISTORY_LEN
        );
        let forward = s
            .breakdown()
            .into_iter()
            .find(|(p, _, _)| *p == CyclePhase::Forward)
            .unwrap();
        assert_eq!(forward.1, (21.0 + 1020.0) / 2.0);
        for i in 0..MAX_KERNELS + 7 {
            s.record_kernel(&format!("kernel-{i}"), 1);
        }
        assert_eq!(s.kernel_stats.len(), MAX_KERNELS);
        assert_eq!(s.dropped_kernel_call_count(), 7);
    }

    #[test]
    fn restart_discards_interrupted_pending_cycle_and_guard_records_on_unwind() {
        let mut s = SubstrateSensor::new();
        s.begin_cycle(context(1));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = s.scope(CyclePhase::Forward);
            panic!("test unwind");
        }));
        assert!(result.is_err());
        assert_eq!(
            s.invocation_stats(CyclePhase::Forward).unwrap().n_samples,
            1
        );
        s.begin_cycle(context(1));
        assert_eq!(s.abandoned_cycle_count(), 1);
        s.end_cycle();
        assert_eq!(
            s.last_completed().unwrap().phase_calls(CyclePhase::Forward),
            0
        );
    }

    #[test]
    fn legacy_json_invocations_are_not_a_cycle_baseline() {
        let json = r#"{"phases":{"Forward":{"samples":[10,20],"total_ns":30,"n_samples":2}},"total_cycles":17,"best_cycle_ns":5,"kernel_stats":{}}"#;
        let mut restored: SubstrateSensor = serde_json::from_str(json).unwrap();
        assert_eq!(
            restored
                .invocation_stats(CyclePhase::Forward)
                .unwrap()
                .n_samples,
            2
        );
        assert_eq!(restored.comparable_cycle_count(), 0);
        assert_eq!(restored.compute_overhead_ratio(), 0.0);
        restored.record(CyclePhase::FieldForward, 100);
        restored.end_cycle();
        assert_eq!(restored.best_cycle_ns, 100);
        assert_eq!(
            restored
                .last_completed()
                .unwrap()
                .phase_ns(CyclePhase::Forward),
            0
        );
        let saved = serde_json::to_value(&restored).unwrap();
        let object = saved.as_object().unwrap();
        assert_eq!(object.len(), 4);
        assert!(!object.contains_key("runtime"));
    }

    #[test]
    fn actual_ad799ef_json_and_bincode_fixtures_start_uncalibrated() {
        let json = include_bytes!("../tests/fixtures/sensor_ad799ef.json");
        let binary = include_bytes!("../tests/fixtures/sensor_ad799ef.bincode");
        let from_json: SubstrateSensor = serde_json::from_slice(json).unwrap();
        let (from_binary, read): (SubstrateSensor, usize) =
            bincode::serde::decode_from_slice(binary, bincode::config::standard()).unwrap();
        assert_eq!(read, binary.len());
        for mut sensor in [from_json, from_binary] {
            assert_eq!(sensor.total_cycles, 1);
            assert_eq!(sensor.best_cycle_ns, 20); // historical last-invocation bug
            assert_eq!(
                sensor
                    .invocation_stats(CyclePhase::Forward)
                    .unwrap()
                    .mean_ns(),
                15.0
            );
            assert_eq!(sensor.comparable_cycle_count(), 0);
            assert_eq!(sensor.compute_overhead_ratio(), 0.0);
            sensor.record(CyclePhase::Forward, 100);
            sensor.end_cycle();
            assert_eq!(sensor.best_cycle_ns, 100);
            assert_eq!(sensor.last_completed().unwrap().instrumented_wall_ns, 100);
        }
    }
}

#[cfg(feature = "native-resource-restart-v1")]
#[path="substrate_sensor_restart.rs"]
mod restart;
#[cfg(feature = "native-resource-restart-v1")]
pub(crate) use restart::SensorSnapshot;
#[cfg(all(test, feature = "native-resource-restart-v1"))]
pub(crate) use restart::restart_fixtures;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_replay;
