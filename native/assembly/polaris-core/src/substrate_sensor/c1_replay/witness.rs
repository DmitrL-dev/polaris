//! Raw-value SHA256 witness, not a full checkpoint or proof of object identity.
//! Preserves current map iteration and VecDeque logical order without rebuilding
//! containers. Hasher seed, capacity, allocation identity and unsafe transients
//! are outside this witness. No sensor getter or RNG is invoked.
use super::super::{CostContext, CycleCostReceipt, FieldCostContext, PhaseStats, SubstrateSensor};
use sha2::{Digest, Sha256};

struct Sink(Sha256);
impl Sink {
    fn u8(&mut self, x: u8) {
        self.0.update([x]);
    }
    fn boolean(&mut self, x: bool) {
        self.u8(u8::from(x));
    }
    fn u32(&mut self, x: u32) {
        self.0.update(x.to_le_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.0.update(x.to_le_bytes());
    }
    fn u128(&mut self, x: u128) {
        self.0.update(x.to_le_bytes());
    }
    fn size(&mut self, x: usize) {
        self.u64(u64::try_from(x).expect("C1 target usize exceeds u64"));
    }
    fn text(&mut self, x: &str) {
        self.size(x.len());
        self.0.update(x.as_bytes());
    }
    fn opt_u64(&mut self, x: Option<u64>) {
        self.boolean(x.is_some());
        if let Some(v) = x {
            self.u64(v);
        }
    }
    fn opt_context(&mut self, x: &Option<CostContext>) {
        self.boolean(x.is_some());
        if let Some(v) = x {
            self.context(v);
        }
    }
    fn phase(&mut self, x: &PhaseStats) {
        self.size(x.samples.len());
        for &n in &x.samples {
            self.u64(n);
        }
        self.u64(x.total_ns);
        self.u64(x.n_samples);
    }
    fn context(&mut self, x: &CostContext) {
        self.size(x.dense_model_dim);
        self.boolean(x.field.is_some());
        if let Some(f) = &x.field {
            self.field(f);
        }
        self.u64(x.execution_profile);
    }
    fn field(&mut self, x: &FieldCostContext) {
        for n in x.dimensions {
            self.size(n);
        }
        for (a, b, c) in [x.grid_shape, x.percept_filter_shape] {
            self.size(a);
            self.size(b);
            self.size(c);
        }
        for (a, b) in [x.perception_shape, x.update_shape] {
            self.size(a);
            self.size(b);
        }
        self.size(x.settle_steps);
        self.size(x.microcycles);
        self.u32(x.input_gain_bits);
        self.u32(x.firing_rate_bits);
        self.boolean(x.standardize);
        self.u32(x.norm_target_bits);
        self.u32(x.anchor_beta_bits);
        self.u64(x.reset_generation);
        self.boolean(x.standardize_meanonly);
        self.boolean(x.composition_shapes.is_some());
        if let Some(shapes) = x.composition_shapes {
            for (a, b) in shapes {
                self.size(a);
                self.size(b);
            }
        }
        self.u32(x.composition_gain_bits);
        self.boolean(x.frozen_firing);
        self.boolean(x.gate_enabled);
        self.boolean(x.tanh_bound);
        self.u32(x.leak_rate_bits);
        self.boolean(x.parallel_step);
        self.boolean(x.parallel_read);
        self.boolean(x.text_blended);
    }
    fn receipt(&mut self, x: &CycleCostReceipt) {
        self.u64(x.cycle);
        self.u64(x.epoch);
        self.context(&x.entry_context);
        self.context(&x.exit_context);
        self.opt_context(&x.field_forward_context);
        self.boolean(x.mixed_configuration);
        self.boolean(x.comparable);
        self.boolean(x.invalid_wall_envelope);
        self.boolean(x.measurement_saturated);
        for n in x.phase_ns {
            self.u64(n);
        }
        for n in x.phase_calls {
            self.u64(n);
        }
        self.u64(x.instrumented_wall_ns);
        self.opt_u64(x.whole_wall_ns);
        self.opt_u64(x.uninstrumented_wall_ns);
        self.size(x.kernel_ns.len());
        for (name, ns) in &x.kernel_ns {
            self.text(name);
            self.u64(*ns);
        }
    }
}

pub(super) fn functional_values(sensor: &SubstrateSensor) -> [u8; 32] {
    let mut s = Sink(Sha256::new());
    s.0.update(b"Polaris/C1/sensor-raw-value-witness/v1\0");
    s.size(sensor.phases.len());
    for (phase, stats) in &sensor.phases {
        s.size(phase.index());
        s.phase(stats);
    }
    s.u64(sensor.total_cycles);
    s.u64(sensor.best_cycle_ns);
    s.size(sensor.kernel_stats.len());
    for (name, stats) in &sensor.kernel_stats {
        s.text(name);
        s.phase(stats);
    }
    let r = &sensor.runtime;
    for n in r.pending_ns {
        s.u64(n);
    }
    s.boolean(r.pending_saturated);
    for n in r.pending_calls {
        s.u64(n);
    }
    s.size(r.pending_kernels.len());
    for (name, ns) in &r.pending_kernels {
        s.text(name);
        s.u64(*ns);
    }
    s.opt_context(&r.active);
    s.opt_context(&r.last_observed);
    s.opt_context(&r.field_forward_context);
    s.boolean(r.mixed);
    s.opt_context(&r.context);
    s.u64(r.epoch);
    s.boolean(r.epoch_exhausted);
    s.size(r.raw.len());
    for receipt in &r.raw {
        s.receipt(receipt);
    }
    s.size(r.comparable.len());
    for receipt in &r.comparable {
        s.receipt(receipt);
    }
    for n in r.phase_sums {
        s.u128(n);
    }
    s.size(r.kernel_sums.len());
    for (name, ns) in &r.kernel_sums {
        s.text(name);
        s.u128(*ns);
    }
    s.u128(r.total_sum);
    s.u64(r.abandoned_cycles);
    s.u64(r.dropped_kernel_calls);
    s.0.finalize().into()
}
