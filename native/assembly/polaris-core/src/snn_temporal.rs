//! Spiking Neural Network с temporal coding — Sprint #62 item 18
//! (Qwen #005-II).
//!
//! # Зачем существует
//!
//! Биологические neurons кодируют информацию **точным временем spikes**
//! (temporal coding), не их частотой (rate coding). Один spike в правильном
//! временном окне = 1 бит information. Pattern из ~10 spikes за 10 ms =
//! полное representation объекта.
//!
//! Polaris's существующий NCA reasoning — уже спайковая по природе
//! (stochastic firing). Но она использует **rate coding** — фракция активных
//! cells на cycle. Это inefficient: 100 cycles = 1 chunk of information.
//!
//! Temporal coding с STDP (spike-timing dependent plasticity):
//!   * **Information**: время первого spike после stimulus
//!   * **Learning**: Δw = +A_plus если pre fired BEFORE post (causal)
//!                   = -A_minus если pre fired AFTER post (anti-causal)
//!   * **Surrogate gradient**: Zenke 2021 — backprop через non-differentiable
//!     spike function via smooth surrogate (sigmoid' or fast_sigmoid')
//!
//! Эффект для Polaris: one-shot learning сенсорных patterns. Spike pattern
//! из 10 events = аттрактор сформирован в один проход.
//!
//! # Связь с другими модулями
//!
//! - `nca_reasoning` — будущее replacement candidate (Phase 3)
//! - `plasticity_rules` (item 12) — STDP вариант там уже есть
//! - `time_crystals` (item 6) — provides timing reference
//!
//! # Phase 1 scope
//!
//! Standalone primitives:
//!   * `LifNeuron` — Leaky Integrate-and-Fire neuron
//!   * `SpikeTrain` — temporal spike pattern
//!   * `StdpLearner` — STDP synaptic update rule
//!   * `surrogate_grad` — для backprop поверх spike function
//!
//! Full SNN layer integration с NCA — Phase 3 work.
//!
//! # References
//!
//! - Zenke, Vogels, "The remarkable robustness of surrogate gradient learning
//!   for instilling complex function в spiking neural networks" (Neural
//!   Computation 2021)
//! - Neftci, Mostafa, Zenke, "Surrogate gradient learning в spiking neural
//!   networks" (IEEE Signal Process Mag 2019)
//! - Markram et al., "Regulation of synaptic efficacy by coincidence of
//!   postsynaptic APs and EPSPs" (Science 1997) — STDP discovery

use serde::{Deserialize, Serialize};

/// Default membrane time constant (ms).
pub const DEFAULT_TAU_M: f32 = 20.0;
/// Default reset potential after spike.
pub const DEFAULT_V_RESET: f32 = 0.0;
/// Default threshold для spike trigger.
pub const DEFAULT_V_THRESHOLD: f32 = 1.0;
/// Default refractory period (ms).
pub const DEFAULT_REFRACTORY_MS: f32 = 2.0;
/// Default STDP time constants.
pub const DEFAULT_STDP_TAU_PLUS: f32 = 20.0;
pub const DEFAULT_STDP_TAU_MINUS: f32 = 20.0;
pub const DEFAULT_STDP_A_PLUS: f32 = 0.01;
pub const DEFAULT_STDP_A_MINUS: f32 = 0.012; // slight LTD bias

/// Surrogate gradient steepness β. Higher = sharper approximation, lower =
/// smoother. Typical 1-10.
pub const DEFAULT_SURROGATE_BETA: f32 = 5.0;

/// Leaky Integrate-and-Fire neuron — standard SNN primitive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifNeuron {
    /// Membrane potential.
    pub v: f32,
    /// Membrane time constant (ms).
    pub tau_m: f32,
    /// Spike threshold.
    pub v_threshold: f32,
    /// Reset potential after spike.
    pub v_reset: f32,
    /// Refractory period (ms).
    pub refractory_ms: f32,
    /// Time remaining в refractory (ms).
    pub refractory_remaining: f32,
    /// Last spike timestamp (ms since some origin); None если never spiked.
    pub last_spike_ms: Option<f32>,
    /// Lifetime spike count.
    pub total_spikes: u64,
}

impl LifNeuron {
    pub fn new() -> Self {
        Self {
            v: 0.0,
            tau_m: DEFAULT_TAU_M,
            v_threshold: DEFAULT_V_THRESHOLD,
            v_reset: DEFAULT_V_RESET,
            refractory_ms: DEFAULT_REFRACTORY_MS,
            refractory_remaining: 0.0,
            last_spike_ms: None,
            total_spikes: 0,
        }
    }

    /// One step of simulation. `dt_ms` = timestep, `input_current` = synaptic
    /// input. Returns true if neuron spiked в this step.
    pub fn step(&mut self, dt_ms: f32, input_current: f32, now_ms: f32) -> bool {
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return false;
        }
        if !input_current.is_finite() {
            return false;
        }
        // Refractory: no integration во время refractory period.
        if self.refractory_remaining > 0.0 {
            self.refractory_remaining = (self.refractory_remaining - dt_ms).max(0.0);
            return false;
        }
        // Leaky integration: dv/dt = (-v + I) / tau_m
        let dv = (-self.v + input_current) / self.tau_m.max(1e-3) * dt_ms;
        self.v += dv;
        if !self.v.is_finite() {
            self.v = self.v_reset;
        }
        // Check threshold.
        if self.v >= self.v_threshold {
            // Spike! Reset, enter refractory.
            self.v = self.v_reset;
            self.refractory_remaining = self.refractory_ms;
            self.last_spike_ms = Some(now_ms);
            self.total_spikes = self.total_spikes.saturating_add(1);
            return true;
        }
        false
    }

    /// Reset neuron к initial state.
    pub fn reset(&mut self) {
        self.v = 0.0;
        self.refractory_remaining = 0.0;
        self.last_spike_ms = None;
        self.total_spikes = 0;
    }
}

impl Default for LifNeuron {
    fn default() -> Self {
        Self::new()
    }
}

/// Temporal spike train — ordered list of spike times.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpikeTrain {
    /// Spike timestamps в ms (monotonically non-decreasing).
    pub spikes_ms: Vec<f32>,
    /// Label для diagnostic.
    pub label: String,
}

impl SpikeTrain {
    pub fn new() -> Self {
        Self {
            spikes_ms: Vec::new(),
            label: String::new(),
        }
    }

    pub fn with_label(mut self, lbl: impl Into<String>) -> Self {
        self.label = lbl.into();
        self
    }

    /// Add spike at given time. Skip если non-finite или < last spike.
    pub fn add_spike(&mut self, time_ms: f32) {
        if !time_ms.is_finite() {
            return;
        }
        if let Some(&last) = self.spikes_ms.last() {
            if time_ms < last {
                return; // monotonicity violated, skip
            }
        }
        self.spikes_ms.push(time_ms);
    }

    /// First spike time (encodes information в temporal coding).
    pub fn first_spike(&self) -> Option<f32> {
        self.spikes_ms.first().copied()
    }

    /// Inter-spike interval (mean) — telemetry.
    pub fn mean_isi(&self) -> Option<f32> {
        if self.spikes_ms.len() < 2 {
            return None;
        }
        let total: f32 = self.spikes_ms.windows(2).map(|w| w[1] - w[0]).sum();
        Some(total / (self.spikes_ms.len() - 1) as f32)
    }

    /// Number of spikes.
    pub fn count(&self) -> usize {
        self.spikes_ms.len()
    }

    /// Clear all spikes.
    pub fn clear(&mut self) {
        self.spikes_ms.clear();
    }
}

impl Default for SpikeTrain {
    fn default() -> Self {
        Self::new()
    }
}

/// STDP learner — applies spike-timing dependent plasticity rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StdpLearner {
    pub tau_plus: f32,
    pub tau_minus: f32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub total_updates: u64,
    /// Sprint #62.1 F1 — Online STDP trace state (van Rossum 2000).
    /// pre_trace accumulates pre-synaptic activity, decays exponentially.
    /// post_trace accumulates post-synaptic activity, decays.
    /// Updated continuously per ms or per spike event.
    #[serde(default)]
    pub pre_trace: f32,
    #[serde(default)]
    pub post_trace: f32,
    #[serde(default)]
    pub last_trace_update_ms: f32,
}

impl StdpLearner {
    pub fn new() -> Self {
        Self {
            tau_plus: DEFAULT_STDP_TAU_PLUS,
            tau_minus: DEFAULT_STDP_TAU_MINUS,
            a_plus: DEFAULT_STDP_A_PLUS,
            a_minus: DEFAULT_STDP_A_MINUS,
            total_updates: 0,
            pre_trace: 0.0,
            post_trace: 0.0,
            last_trace_update_ms: 0.0,
        }
    }

    /// Compute Δw для given spike timing (pair-based, original method).
    /// `dt = t_post - t_pre`:
    ///   * `dt > 0` (pre BEFORE post, causal) → potentiation +A·exp(-dt/τ+)
    ///   * `dt < 0` (post BEFORE pre, anti-causal) → depression -A·exp(dt/τ-)
    ///   * `dt = 0` → no change
    pub fn delta_w(&mut self, t_pre_ms: f32, t_post_ms: f32) -> f32 {
        if !t_pre_ms.is_finite() || !t_post_ms.is_finite() {
            return 0.0;
        }
        self.total_updates = self.total_updates.saturating_add(1);
        let dt = t_post_ms - t_pre_ms;
        if dt > 0.0 {
            self.a_plus * (-dt / self.tau_plus.max(1e-3)).exp()
        } else if dt < 0.0 {
            -self.a_minus * (dt / self.tau_minus.max(1e-3)).exp()
        } else {
            0.0
        }
    }

    /// Pairwise STDP across two spike trains. Returns total Δw.
    /// O(N²) over all spike pairs — экспоненциально expensive для long trains.
    pub fn delta_w_trains(&mut self, pre: &SpikeTrain, post: &SpikeTrain) -> f32 {
        let mut total = 0.0_f32;
        for &t_pre in pre.spikes_ms.iter() {
            for &t_post in post.spikes_ms.iter() {
                total += self.delta_w(t_pre, t_post);
            }
        }
        total
    }

    /// Apply update к weight in-place (clamped к [-1, 1] для safety).
    pub fn apply_to_weight(&mut self, weight: &mut f32, t_pre_ms: f32, t_post_ms: f32) {
        let dw = self.delta_w(t_pre_ms, t_post_ms);
        *weight = (*weight + dw).clamp(-1.0, 1.0);
    }

    // ─── Sprint #62.1 F1 — Real trace-based online STDP (van Rossum 2000) ────
    //
    // Maintains pre/post traces что decay exponentially. On each event:
    //   1. Decay both traces by elapsed time
    //   2. If pre spike: weight -= A_minus * post_trace (anti-causal LTD)
    //                    pre_trace += 1
    //   3. If post spike: weight += A_plus * pre_trace (causal LTP)
    //                     post_trace += 1
    //
    // O(1) per spike — much faster чем O(N²) pairwise. Matches biological
    // synaptic implementation что can't iterate over всех past spikes.

    /// Decay traces forward to `current_ms` using exponential decay.
    /// No-op если `current_ms <= last_trace_update_ms`.
    pub fn decay_traces(&mut self, current_ms: f32) {
        if !current_ms.is_finite() {
            return;
        }
        let dt = current_ms - self.last_trace_update_ms;
        if dt <= 0.0 {
            return;
        }
        self.pre_trace *= (-dt / self.tau_plus.max(1e-3)).exp();
        self.post_trace *= (-dt / self.tau_minus.max(1e-3)).exp();
        self.last_trace_update_ms = current_ms;
    }

    /// Register pre-synaptic spike at time `t_ms`. Updates weight via post_trace
    /// (anti-causal LTD: if post fired recently, депрессия), increments pre_trace.
    /// Returns Δw applied к weight.
    pub fn on_pre_spike(&mut self, weight: &mut f32, t_ms: f32) -> f32 {
        if !t_ms.is_finite() {
            return 0.0;
        }
        self.decay_traces(t_ms);
        // Anti-causal LTD: pre spike with recent post → weight decreases.
        let dw = -self.a_minus * self.post_trace;
        *weight = (*weight + dw).clamp(-1.0, 1.0);
        // Increment pre-trace.
        self.pre_trace += 1.0;
        self.total_updates = self.total_updates.saturating_add(1);
        dw
    }

    /// Register post-synaptic spike at time `t_ms`. Updates weight via pre_trace
    /// (causal LTP: if pre fired recently, потенциация), increments post_trace.
    /// Returns Δw applied к weight.
    pub fn on_post_spike(&mut self, weight: &mut f32, t_ms: f32) -> f32 {
        if !t_ms.is_finite() {
            return 0.0;
        }
        self.decay_traces(t_ms);
        // Causal LTP: post spike with recent pre → weight increases.
        let dw = self.a_plus * self.pre_trace;
        *weight = (*weight + dw).clamp(-1.0, 1.0);
        // Increment post-trace.
        self.post_trace += 1.0;
        self.total_updates = self.total_updates.saturating_add(1);
        dw
    }

    /// Apply online STDP к weight using full pre+post spike trains.
    /// **Sprint #62.1 F1**: O(N+M) replacement для O(N²) `delta_w_trains`.
    /// Processes events in time-merge order, maintaining trace state.
    /// Returns total Δw applied.
    pub fn online_step_trains(
        &mut self,
        weight: &mut f32,
        pre: &SpikeTrain,
        post: &SpikeTrain,
    ) -> f32 {
        // Reset traces для clean run.
        self.pre_trace = 0.0;
        self.post_trace = 0.0;
        self.last_trace_update_ms = 0.0;

        // Merge spike events sorted by time.
        let mut events: Vec<(f32, bool)> =
            Vec::with_capacity(pre.spikes_ms.len() + post.spikes_ms.len());
        for &t in pre.spikes_ms.iter() {
            events.push((t, false)); // false = pre
        }
        for &t in post.spikes_ms.iter() {
            events.push((t, true)); // true = post
        }
        events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut total_dw = 0.0_f32;
        for (t, is_post) in events {
            let dw = if is_post {
                self.on_post_spike(weight, t)
            } else {
                self.on_pre_spike(weight, t)
            };
            total_dw += dw;
        }
        total_dw
    }
}

impl Default for StdpLearner {
    fn default() -> Self {
        Self::new()
    }
}

/// Surrogate gradient для spike function — smooth approximation для backprop.
/// Fast sigmoid derivative: f(v) = β / (1 + β·|v - thresh|)²
pub fn surrogate_grad(v: f32, threshold: f32, beta: f32) -> f32 {
    let b = beta.max(0.01);
    let diff = v - threshold;
    let denom = 1.0 + b * diff.abs();
    b / (denom * denom)
}

/// Hard spike function — non-differentiable forward.
pub fn spike_fn(v: f32, threshold: f32) -> f32 {
    if v >= threshold {
        1.0
    } else {
        0.0
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_neuron_default_state() {
        let n = LifNeuron::new();
        assert_eq!(n.v, 0.0);
        assert_eq!(n.total_spikes, 0);
        assert!(n.last_spike_ms.is_none());
    }

    #[test]
    fn neuron_step_integrates_input() {
        let mut n = LifNeuron::new();
        n.step(1.0, 0.5, 0.0);
        // V grew towards input 0.5.
        assert!(n.v > 0.0);
        assert!(n.v < 0.5);
    }

    #[test]
    fn neuron_spikes_at_threshold() {
        let mut n = LifNeuron::new();
        // Strong input — should spike eventually.
        let mut spiked = false;
        for i in 0..200 {
            if n.step(1.0, 2.0, i as f32) {
                spiked = true;
                break;
            }
        }
        assert!(spiked);
        assert_eq!(n.total_spikes, 1);
        assert!(n.last_spike_ms.is_some());
    }

    #[test]
    fn neuron_refractory_blocks_spike() {
        let mut n = LifNeuron::new();
        // Force spike.
        n.v = 1.5;
        let spiked = n.step(1.0, 0.0, 0.0);
        assert!(spiked);
        // Immediate next step — refractory, no spike даже с huge input.
        let spiked2 = n.step(1.0, 100.0, 1.0);
        assert!(!spiked2);
        assert_eq!(n.total_spikes, 1);
    }

    #[test]
    fn neuron_step_zero_dt_safe() {
        let mut n = LifNeuron::new();
        let result = n.step(0.0, 0.5, 0.0);
        assert!(!result);
    }

    #[test]
    fn neuron_nan_input_safe() {
        let mut n = LifNeuron::new();
        n.v = 0.5;
        let result = n.step(1.0, f32::NAN, 0.0);
        assert!(!result);
        assert!(n.v.is_finite());
    }

    #[test]
    fn neuron_reset_clears_state() {
        let mut n = LifNeuron::new();
        n.v = 0.8;
        n.total_spikes = 5;
        n.reset();
        assert_eq!(n.v, 0.0);
        assert_eq!(n.total_spikes, 0);
    }

    #[test]
    fn spike_train_add_in_order() {
        let mut st = SpikeTrain::new();
        st.add_spike(1.0);
        st.add_spike(2.5);
        st.add_spike(4.0);
        assert_eq!(st.count(), 3);
        assert_eq!(st.first_spike(), Some(1.0));
    }

    #[test]
    fn spike_train_rejects_out_of_order() {
        let mut st = SpikeTrain::new();
        st.add_spike(2.0);
        st.add_spike(1.0); // earlier — rejected
        assert_eq!(st.count(), 1);
    }

    #[test]
    fn spike_train_rejects_nan() {
        let mut st = SpikeTrain::new();
        st.add_spike(f32::NAN);
        assert_eq!(st.count(), 0);
    }

    #[test]
    fn spike_train_mean_isi() {
        let mut st = SpikeTrain::new();
        st.add_spike(0.0);
        st.add_spike(5.0);
        st.add_spike(10.0);
        // ISIs: 5, 5; mean = 5.
        assert!((st.mean_isi().unwrap() - 5.0).abs() < 1e-5);
    }

    #[test]
    fn spike_train_mean_isi_none_for_single_spike() {
        let mut st = SpikeTrain::new();
        st.add_spike(1.0);
        assert!(st.mean_isi().is_none());
    }

    #[test]
    fn stdp_potentiation_for_causal_timing() {
        let mut s = StdpLearner::new();
        // Pre fired BEFORE post (causal) — should potentiate (+).
        let dw = s.delta_w(0.0, 5.0);
        assert!(dw > 0.0);
    }

    #[test]
    fn stdp_depression_for_anti_causal() {
        let mut s = StdpLearner::new();
        // Pre fired AFTER post (anti-causal) — should depress (-).
        let dw = s.delta_w(5.0, 0.0);
        assert!(dw < 0.0);
    }

    #[test]
    fn stdp_zero_dt_no_change() {
        let mut s = StdpLearner::new();
        let dw = s.delta_w(5.0, 5.0);
        assert_eq!(dw, 0.0);
    }

    #[test]
    fn stdp_nan_safe() {
        let mut s = StdpLearner::new();
        let dw = s.delta_w(f32::NAN, 5.0);
        assert_eq!(dw, 0.0);
    }

    #[test]
    fn stdp_decays_with_temporal_distance() {
        let mut s = StdpLearner::new();
        let close = s.delta_w(0.0, 1.0); // dt=1
        let far = s.delta_w(0.0, 100.0); // dt=100, well beyond tau=20
        assert!(close > far, "closer timing → stronger potentiation");
    }

    #[test]
    fn stdp_apply_to_weight_clamps() {
        let mut s = StdpLearner::new();
        let mut w = 0.99;
        // Strong potentiation many times.
        for _ in 0..100 {
            s.apply_to_weight(&mut w, 0.0, 1.0);
        }
        assert!(w <= 1.0, "weight clamped к 1");
    }

    #[test]
    fn stdp_delta_w_trains_aggregates() {
        let mut s = StdpLearner::new();
        let mut pre = SpikeTrain::new();
        let mut post = SpikeTrain::new();
        pre.add_spike(1.0);
        pre.add_spike(3.0);
        post.add_spike(2.0);
        let total = s.delta_w_trains(&pre, &post);
        // pre has 2 spikes, post has 1 → 2×1 = 2 pairs evaluated.
        assert!(total.is_finite());
        assert_eq!(s.total_updates, 2);
    }

    // ─── Sprint #62.1 F1 — Real trace-based online STDP tests ────────────────

    #[test]
    fn stdp_traces_decay_over_time() {
        let mut s = StdpLearner::new();
        s.pre_trace = 1.0;
        s.post_trace = 1.0;
        s.last_trace_update_ms = 0.0;
        // Decay forward по time = tau_plus (one time constant).
        s.decay_traces(s.tau_plus);
        // Trace should decay к 1/e ≈ 0.368.
        assert!(
            (s.pre_trace - 0.3678794).abs() < 0.01,
            "pre_trace decay: {}",
            s.pre_trace
        );
    }

    #[test]
    fn stdp_on_pre_spike_increments_trace() {
        let mut s = StdpLearner::new();
        let mut w = 0.0;
        s.on_pre_spike(&mut w, 5.0);
        assert!(s.pre_trace >= 1.0, "pre_trace incremented: {}", s.pre_trace);
        // No post_trace activity → weight unchanged (no LTD applied).
        assert_eq!(w, 0.0);
    }

    #[test]
    fn stdp_on_post_spike_after_pre_potentiates() {
        let mut s = StdpLearner::new();
        let mut w = 0.5;
        // Pre fires at t=0.
        s.on_pre_spike(&mut w, 0.0);
        // Post fires at t=10 ms (causal LTP).
        let dw = s.on_post_spike(&mut w, 10.0);
        // pre_trace was 1.0, decayed by exp(-10/tau_plus). LTP = a_plus * pre_trace.
        assert!(dw > 0.0, "causal LTP should be positive Δw: {}", dw);
        assert!(w > 0.5, "weight should increase: {}", w);
    }

    #[test]
    fn stdp_on_pre_spike_after_post_depresses() {
        let mut s = StdpLearner::new();
        let mut w = 0.5;
        // Post fires at t=0.
        s.on_post_spike(&mut w, 0.0);
        // Pre fires at t=10 ms (anti-causal LTD).
        let dw = s.on_pre_spike(&mut w, 10.0);
        // post_trace was 1.0, decayed by exp(-10/tau_minus). LTD = -a_minus * post_trace.
        assert!(dw < 0.0, "anti-causal LTD should be negative Δw: {}", dw);
        assert!(w < 0.5, "weight should decrease: {}", w);
    }

    #[test]
    fn stdp_online_step_handles_full_trains() {
        let mut s = StdpLearner::new();
        let mut w = 0.0;
        let mut pre = SpikeTrain::new();
        let mut post = SpikeTrain::new();
        // 3 pre, 2 post spikes interleaved.
        pre.add_spike(1.0);
        pre.add_spike(5.0);
        pre.add_spike(10.0);
        post.add_spike(3.0);
        post.add_spike(8.0);
        let total = s.online_step_trains(&mut w, &pre, &post);
        assert!(total.is_finite());
        assert!(w.is_finite());
        assert!(w.abs() <= 1.0, "weight clamped: {}", w);
        // 5 events processed → total_updates should grow by 5.
        assert_eq!(s.total_updates, 5);
    }

    #[test]
    fn stdp_online_step_clean_traces() {
        let mut s = StdpLearner::new();
        // Manually pollute trace state.
        s.pre_trace = 10.0;
        s.post_trace = 10.0;
        s.last_trace_update_ms = 999.0;
        let mut w = 0.0;
        let pre = SpikeTrain::new();
        let post = SpikeTrain::new();
        // Empty trains: should reset state.
        s.online_step_trains(&mut w, &pre, &post);
        assert_eq!(s.pre_trace, 0.0);
        assert_eq!(s.post_trace, 0.0);
        assert_eq!(s.last_trace_update_ms, 0.0);
    }

    #[test]
    fn surrogate_grad_positive_at_threshold() {
        let g = surrogate_grad(1.0, 1.0, 5.0);
        // At threshold, |diff| = 0, denom = 1, g = beta = 5.
        assert!((g - 5.0).abs() < 1e-5);
    }

    #[test]
    fn surrogate_grad_decays_away_from_threshold() {
        let near = surrogate_grad(1.05, 1.0, 5.0);
        let far = surrogate_grad(2.0, 1.0, 5.0);
        assert!(near > far);
    }

    #[test]
    fn surrogate_grad_positive_for_any_v() {
        let g_low = surrogate_grad(-10.0, 1.0, 5.0);
        let g_high = surrogate_grad(100.0, 1.0, 5.0);
        assert!(g_low > 0.0);
        assert!(g_high > 0.0);
    }

    #[test]
    fn hard_spike_fn() {
        assert_eq!(spike_fn(0.5, 1.0), 0.0);
        assert_eq!(spike_fn(1.0, 1.0), 1.0);
        assert_eq!(spike_fn(2.0, 1.0), 1.0);
    }

    #[test]
    fn serde_roundtrip_neuron() {
        let mut n = LifNeuron::new();
        n.v = 0.5;
        n.total_spikes = 3;
        let json = serde_json::to_string(&n).expect("serialize");
        let restored: LifNeuron = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.v, 0.5);
        assert_eq!(restored.total_spikes, 3);
    }

    #[test]
    fn serde_roundtrip_stdp() {
        let mut s = StdpLearner::new();
        s.total_updates = 100;
        let json = serde_json::to_string(&s).expect("serialize");
        let restored: StdpLearner = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.total_updates, 100);
    }
}
