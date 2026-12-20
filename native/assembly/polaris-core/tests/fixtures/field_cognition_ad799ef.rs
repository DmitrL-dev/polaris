//! FieldCognition — the new cognitive HEART: a neural-cellular-automata FIELD that
//! THINKS, built to replace the dense `w_recurrent · h` matmul of the Transformer body.
//! [The cut: relocate cognition off d_model.]
//!
//! ## Why
//! The deep substrate investigation (3 independent digs) found that the ONLY genuinely
//! `d_model`-intrinsic thing in Polaris is the dense recurrent operator
//! (`cell.rs`: `h ← gate·h + (1−gate)·tanh(W·mix)`, `W` a `d×d` matrix). Everything that
//! matters about identity — ЯДРО Б — is **substrate-light**: it lives in the `n×n` Gram
//! of self-similarity + a 32-byte seed, and ports to ANY substrate that yields inner
//! products (kernel-Hopfield). The NCA tissue (`nca_reasoning`) is the one VIABLE
//! non-`d_model` body: a spatial field that settles to attractors and learns **locally,
//! without backprop**. This module makes that field the cognitive substrate.
//!
//! ## What it does
//! `forward(percept)`: the percept seeds the field's central window → the field settles
//! to a thought-attractor (NCA dynamics = thinking) → the converged FULL field IS the
//! cognitive state. There is **no `d×d` matmul** — the "width" is now a growable spatial
//! field (`height×width×n_state_channels`), not a fixed dense `R^d` vector. `learn()`:
//! the field adapts by a local Whittington–Bogacz rule (endocrine-modulated), replacing
//! BPTT through dense weights.
//!
//! ## Staged transplant (this is heart surgery, not butchery)
//! This is the new heart built as its OWN organ and tested in isolation (it beats) BEFORE
//! it is transplanted into `run_cycle` to bypass `forward()`. The dense operator remains
//! the bypass machine until the field proves it carries cognition (whole-test green on
//! the field substrate, the autopoietic loop self-organising on it); only then does the
//! dense operator come under the knife. Reversible until the new heart beats on its own.

use crate::nca_reasoning::NCAReasoning;
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") | Some("yes")
    )
}

fn env_flag_off(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF") | Some("no")
    )
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

fn norm_sq(v: &Array1<f32>) -> f32 {
    v.iter()
        .filter(|x| x.is_finite())
        .map(|x| x * x)
        .sum::<f32>()
}

fn matrix_stats(m: &Array2<f32>) -> (f32, f32) {
    let mut sum_sq = 0.0f32;
    let mut max_abs = 0.0f32;
    let mut count = 0usize;
    for &v in m.iter() {
        if !v.is_finite() {
            return (f32::NAN, f32::NAN);
        }
        sum_sq += v * v;
        max_abs = max_abs.max(v.abs());
        count += 1;
    }
    if count == 0 {
        (0.0, 0.0)
    } else if !sum_sq.is_finite() {
        // All elements were already checked finite. Preserve the ordinary
        // f32 result, but do not confuse reduction overflow with bad weights.
        let wide_sum: f64 = m.iter().map(|&v| f64::from(v).powi(2)).sum();
        (((wide_sum / count as f64).sqrt()) as f32, max_abs)
    } else {
        ((sum_sq / count as f32).sqrt(), max_abs)
    }
}

fn rms_diff(a: &Array1<f32>, b: &Array1<f32>) -> Option<f32> {
    let n = a.len().min(b.len());
    if n == 0 {
        return None;
    }
    let mut sum_sq = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        if !d.is_finite() {
            return Some(f32::INFINITY);
        }
        sum_sq += d * d;
    }
    Some((sum_sq / n as f32).sqrt())
}

fn rms(v: &Array1<f32>) -> f32 {
    if v.is_empty() {
        0.0
    } else {
        (norm_sq(v) / v.len() as f32).sqrt()
    }
}

fn forward_model_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("POLARIS_FORWARD_MODEL").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF") | Some("no")
        )
    })
}

fn forward_model_explicit_on() -> bool {
    matches!(
        std::env::var("POLARIS_FORWARD_MODEL").ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") | Some("yes")
    )
}

fn forward_model_steps() -> usize {
    static STEPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STEPS.get_or_init(|| {
        env_usize("POLARIS_FORWARD_MODEL_STEPS")
            .unwrap_or(1)
            .clamp(1, 16)
    })
}

fn forward_model_interval() -> usize {
    static INTERVAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        env_usize("POLARIS_FORWARD_MODEL_INTERVAL")
            .unwrap_or(200)
            .clamp(1, 10_000)
    })
}

fn should_refresh_forward_prediction(tick: usize, interval: usize) -> bool {
    interval <= 1 || tick == 1 || tick % interval == 0
}

fn forward_shuffle_depth() -> usize {
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        env_usize("POLARIS_FORWARD_SHUFFLE_DEPTH")
            .unwrap_or(8)
            .clamp(2, 64)
    })
}

pub fn legacy_field_readout_enabled() -> bool {
    env_flag("POLARIS_FIELD_LEGACY_READOUT")
}

pub fn centered_field_readout_enabled() -> bool {
    // Default flipped 2026-06-11 after Fable verdict 1f0ddf5.
    // POLARIS_FIELD_LEGACY_READOUT=1 is the one-switch rollback to the old top-edge readout.
    !legacy_field_readout_enabled() && !env_flag_off("POLARIS_FIELD_CENTERED_READOUT")
}

pub fn centered_field_readout_normalize_enabled() -> bool {
    // Keep normalized centered projection default-on with the same rollback surface.
    !legacy_field_readout_enabled() && !env_flag_off("POLARIS_FIELD_CENTERED_NORMALIZE")
}

fn centered_readout_blocks_for_dim(
    height: usize,
    width: usize,
    n_state: usize,
    d_model: usize,
) -> usize {
    if height == 0 || width == 0 || n_state == 0 || d_model == 0 {
        return 0;
    }
    let needed_cells = d_model.div_ceil(n_state).max(1);
    let blocks = (needed_cells as f64).sqrt().ceil() as usize;
    blocks.clamp(1, height.min(width).max(1))
}

/// N1: project the whole spatial field into `cell.h` by block-mean pooling instead of
/// taking the row-major prefix. The legacy prefix samples the top edge; percepts enter
/// at the center, so a short settle can leave the organs blind to the input.
///
/// This helper is pure and default-off at the lifecycle callsite. It returns exactly
/// `d_model` values, truncating the pooled grid when it is larger and zero-padding only
/// for impossible/smaller fields.
pub fn centered_field_state_to_cell_h(
    full: &Array1<f32>,
    height: usize,
    width: usize,
    n_state: usize,
    d_model: usize,
) -> Array1<f32> {
    let mut out = Array1::<f32>::zeros(d_model);
    let expected = height.saturating_mul(width).saturating_mul(n_state);
    if d_model == 0 || height == 0 || width == 0 || n_state == 0 || full.len() != expected {
        return out;
    }

    let blocks = centered_readout_blocks_for_dim(height, width, n_state, d_model);
    if blocks == 0 {
        return out;
    }

    let pooled_len = blocks * blocks * n_state;
    let mut pooled = vec![0.0_f32; pooled_len];
    let mut counts = vec![0.0_f32; blocks * blocks];
    for h in 0..height {
        let bh = (h * blocks) / height;
        for w in 0..width {
            let bw = (w * blocks) / width;
            let blk = bh * blocks + bw;
            counts[blk] += 1.0;
            let base_in = (h * width + w) * n_state;
            let base_out = blk * n_state;
            for ch in 0..n_state {
                pooled[base_out + ch] += full[base_in + ch];
            }
        }
    }
    for blk in 0..(blocks * blocks) {
        let c = counts[blk].max(1.0);
        let base = blk * n_state;
        for ch in 0..n_state {
            pooled[base + ch] /= c;
        }
    }

    let n = d_model.min(pooled.len());
    for i in 0..n {
        out[i] = pooled[i];
    }
    out
}

pub fn rms_normalize_cell_h(mut h: Array1<f32>, target_rms: f32) -> Array1<f32> {
    let target = target_rms.max(0.0);
    if h.is_empty() || !target.is_finite() || target <= 0.0 {
        return h;
    }
    let current = rms(&h);
    if current.is_finite() && current > 1e-9 {
        let scale = (target / current).clamp(1.0e-6, 1.0e6);
        for v in h.iter_mut() {
            *v *= scale;
        }
    }
    h
}

pub fn centered_field_state_to_cell_h_normalized(
    full: &Array1<f32>,
    height: usize,
    width: usize,
    n_state: usize,
    d_model: usize,
    target_rms: f32,
) -> Array1<f32> {
    let h = centered_field_state_to_cell_h(full, height, width, n_state, d_model);
    rms_normalize_cell_h(h, target_rms)
}

#[derive(Clone, Debug, Default)]
pub struct ForwardModelTelemetry {
    next_prediction: Option<Array1<f32>>,
    actual_history: VecDeque<Array1<f32>>,
    connected_err: Option<f32>,
    shuffled_err: Option<f32>,
    prediction_rms: f32,
    samples: usize,
    shadow_seed: u64,
    ticks: usize,
}

impl ForwardModelTelemetry {
    pub fn stats(&self) -> Option<(f32, f32, f32, usize)> {
        Some((
            self.connected_err?,
            self.shuffled_err?,
            self.prediction_rms,
            self.samples,
        ))
    }
}

/// The NCA-field cognitive substrate — the replacement for the dense recurrent core.
#[derive(Clone, Serialize, Deserialize)]
pub struct FieldCognition {
    /// The spatial field that thinks. Its state — `height×width×n_state_channels` floats
    /// — is the cognitive state: a growable field, not a fixed dense `R^d` vector.
    pub nca: NCAReasoning,
    /// How many NCA steps the field settles per cognitive forward (the "think time").
    pub settle_steps: usize,
    /// INPUT-RESPONSIVENESS gain ∈ [0,1] — how strongly the percept is re-blended into the field
    /// DURING settle (so she thinks ABOUT the input, not ignores it). 0 = autonomous (legacy: the
    /// strong attractor washes the seed out → field ignores inputs → can't hear / auto-associate
    /// → competence 0, the root blocker for dialogue+learning); (0,1) = input-influenced settle
    /// (hearing/learning unblocked, she still THINKS); 1 = clamp to input (pure echo). serde-default
    /// 0 = byte-identical to today on load.
    #[serde(default)]
    pub input_gain: f32,
    /// B1 forward-model probe: predicts the next percept using the same NCA
    /// operator on a shadow field, then scores connected vs shuffled next input.
    /// Transient only; never persisted and never used as objective here.
    #[serde(skip)]
    pub forward_model: ForwardModelTelemetry,
}

impl FieldCognition {
    /// Grow a cognitive field. The state dimension is `grid_side² · n_state_channels` —
    /// pick it load-bearing (≳ the dense `d_model` this replaces). The identity channels
    /// are soul-seeded (the field carries identity in its immutable scaffold).
    pub fn new(grid_side: usize, n_state_channels: usize, soul_seed: f32) -> Self {
        let mut nca = NCAReasoning::new(grid_side, grid_side, n_state_channels, soul_seed);
        // Sprint #261 — the cognitive field runs on the STANDARDIZE stabilizer (per-
        // channel layernorm), not the legacy hard clamp. THE CUT's cognition IS −∇E
        // relaxation (settle to a thought-attractor); that needs a GRADED field with
        // live gradients, which the hard clamp destroys under load (it pins ~95% of
        // cells at the ±bound, derivative ≈ 0). Standardize keeps the field graded
        // (~0.4% saturated, sandbox+real-NCA verified) and rejects common-mode flood,
        // so distinct percepts settle to distinct, distinguishable thought-states.
        nca.standardize = true;
        nca.norm_target = 1.0;
        // THE CUT (depth) — percept-anchor contraction (stable non-zero attractors that
        // survive STANDARDIZE; the cure for field churn → cort=1.0/dissonance avalanche).
        // Default OFF (byte-identical legacy raw residual). POLARIS_FIELD_GROWTH=1 opts the
        // cognitive field in, exactly like it opts into STANDARDIZE above. When the germline
        // soul-rule wire is ALSO on (`unfold_rule_from_soul`), β is the soul-derived value in
        // [0.10,0.30]; standalone it uses the proven-safe midpoint 0.20. `resurrect_from_soul`
        // re-derives β via unfold for free, so the degenerate→resurrect path is fixed too.
        if std::env::var("POLARIS_FIELD_GROWTH").ok().as_deref() == Some("1") {
            nca.anchor_beta = 0.20;
        }
        let mut out = Self {
            nca,
            settle_steps: 24,
            input_gain: 0.0,
            forward_model: ForwardModelTelemetry::default(),
        };
        out.apply_runtime_env();
        out
    }

    /// Dimension of the cognitive state this field produces (`= read_state_only().len()`).
    pub fn state_dim(&self) -> usize {
        self.nca.height * self.nca.width * self.nca.n_state_channels
    }

    /// Live post-CUT operator health: Frobenius-RMS of both NCA weight maps
    /// plus the maximum absolute coefficient. This is the field-native
    /// replacement for old dense `cell.weight_norm()` in immune Layer-1.
    pub fn operator_weight_stats(&self) -> (f32, f32, f32) {
        let (p_rms, p_max) = matrix_stats(&self.nca.perception_w);
        let (u_rms, u_max) = matrix_stats(&self.nca.update_w);
        (p_rms, u_rms, p_max.max(u_max))
    }

    /// Magnitude repair for an over-amplified field rule. This preserves the
    /// operator direction and only damps magnitude, so it is gentler than
    /// soul-resurrection and safe to run as a post-learning guard or inside
    /// metabolic sleep containment.
    pub fn repair_operator_magnitude(
        &mut self,
        target_rms: f32,
        target_abs: f32,
    ) -> Option<(f32, f32, f32, f32)> {
        let (p_rms, u_rms, max_abs) = self.operator_weight_stats();
        if !p_rms.is_finite()
            || !u_rms.is_finite()
            || !max_abs.is_finite()
            || target_rms <= 0.0
            || target_abs <= 0.0
        {
            return None;
        }
        if p_rms <= target_rms && u_rms <= target_rms && max_abs <= target_abs {
            return None;
        }
        let mut scale = 1.0_f32;
        if p_rms > target_rms {
            scale = scale.min(target_rms / p_rms);
        }
        if u_rms > target_rms {
            scale = scale.min(target_rms / u_rms);
        }
        if max_abs > target_abs {
            scale = scale.min(target_abs / max_abs);
        }
        if !(0.0..1.0).contains(&scale) || !scale.is_finite() {
            return None;
        }
        self.nca.perception_w.mapv_inplace(|v| v * scale);
        self.nca.update_w.mapv_inplace(|v| v * scale);
        Some((p_rms, u_rms, max_abs, scale))
    }

    pub fn forward_model_stats(&self) -> Option<(f32, f32, f32, usize)> {
        self.forward_model.stats()
    }

    fn observe_forward_actual(&mut self, actual: &Array1<f32>) {
        if !forward_model_enabled() || actual.is_empty() {
            return;
        }
        if let Some(pred) = self.forward_model.next_prediction.take() {
            if let Some(err) = rms_diff(&pred, actual) {
                self.forward_model.connected_err = Some(err);
                self.forward_model.samples = self.forward_model.samples.saturating_add(1);
            }
            if let Some(shuffled) = self.forward_model.actual_history.front() {
                if let Some(err) = rms_diff(&pred, shuffled) {
                    self.forward_model.shuffled_err = Some(err);
                }
            }
        }
        self.forward_model.actual_history.push_back(actual.clone());
        let depth = forward_shuffle_depth();
        while self.forward_model.actual_history.len() > depth {
            self.forward_model.actual_history.pop_front();
        }
    }

    fn refresh_forward_prediction(&mut self) {
        if !forward_model_enabled() {
            return;
        }
        self.forward_model.ticks = self.forward_model.ticks.saturating_add(1);
        if !should_refresh_forward_prediction(self.forward_model.ticks, forward_model_interval()) {
            self.forward_model.next_prediction = None;
            return;
        }
        let field_dim = self
            .nca
            .height
            .saturating_mul(self.nca.width)
            .saturating_mul(self.nca.n_state_channels);
        if field_dim > 262_144 && !forward_model_explicit_on() {
            self.forward_model.next_prediction = None;
            return;
        }
        let mut shadow = self.nca.clone();
        shadow.gpu_disabled = true; // B1 is CPU-only shadow probing, not a CUDA touchpoint.
        let seed = self.forward_model.shadow_seed
            ^ ((shadow.height as u64) << 32)
            ^ ((shadow.width as u64) << 16)
            ^ shadow.n_state_channels as u64;
        self.forward_model.shadow_seed = self
            .forward_model
            .shadow_seed
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut rng = StdRng::seed_from_u64(seed);
        shadow.run_until_convergence(&mut rng, forward_model_steps());
        let pred = shadow.read_output();
        self.forward_model.prediction_rms = rms(&pred);
        self.forward_model.next_prediction = Some(pred);
    }

    fn read_state_auto(&self) -> Array1<f32> {
        let cells = self.nca.height.saturating_mul(self.nca.width);
        let min_cells = env_usize("POLARIS_NCA_PAR_MIN_CELLS").unwrap_or(512);
        if env_flag("POLARIS_NCA_PAR_READ")
            || (env_flag("POLARIS_NCA_PARALLEL") && cells >= min_cells)
        {
            self.nca.par_read_state_only()
        } else {
            self.nca.read_state_only()
        }
    }

    fn apply_runtime_env(&mut self) {
        if let Some(steps) = env_usize("POLARIS_FIELD_SETTLE_STEPS") {
            self.settle_steps = steps.clamp(1, 256);
        }
        if let Some(gain) = env_f32("POLARIS_FIELD_INPUT_GAIN") {
            self.input_gain = self.input_gain.max(gain.clamp(0.0, 1.0));
        }
    }

    fn seed_from_percept(&self, percept: &Array1<f32>) -> Array1<f32> {
        let nch = self.nca.n_state_channels;
        if nch == 0 {
            return Array1::<f32>::zeros(0);
        }

        let mut seed = Array1::<f32>::zeros(nch);
        for i in 0..nch.min(percept.len()) {
            seed[i] = percept[i];
        }

        // Some loaded states can carry a silent first field window while later
        // d_model coordinates are alive. Fold the full percept only when the
        // direct seed is degenerate and the runtime explicitly asks for it.
        if norm_sq(&seed) < 1e-12 && env_flag("POLARIS_FIELD_FOLD_PERCEPT") && !percept.is_empty() {
            for (i, v) in percept.iter().enumerate() {
                if v.is_finite() {
                    seed[i % nch] += *v;
                }
            }
            let scale = ((percept.len().max(1) as f32) / (nch.max(1) as f32))
                .sqrt()
                .max(1.0);
            for v in seed.iter_mut() {
                *v /= scale;
            }
        }

        if let Some(min_rms) = env_f32("POLARIS_FIELD_MIN_SEED_RMS") {
            let min_rms = min_rms.clamp(0.0, 1.0);
            let seed_rms = (norm_sq(&seed) / nch.max(1) as f32).sqrt();
            if seed_rms > 1e-9 && seed_rms < min_rms {
                let scale = (min_rms / seed_rms).min(256.0);
                for v in seed.iter_mut() {
                    *v *= scale;
                }
            }
        }

        seed
    }

    /// **The cognitive forward — replaces `w_recurrent · h`.** The percept seeds the
    /// field's central window (`n_state_channels` wide); the field then settles to a
    /// thought-attractor via local NCA dynamics (no global matmul); the converged FULL
    /// field is returned as the new cognitive state (length [`state_dim`](Self::state_dim)).
    pub fn forward<R: Rng + ?Sized>(&mut self, percept: &Array1<f32>, rng: &mut R) -> Array1<f32> {
        self.forward_microcycles(percept, 1, rng)
    }

    /// Run several fast field-only thought ticks for one macro-cycle, reading the full
    /// field state only once at the end. Organs, memory, QUANT, voice, and projection
    /// stay outside this loop; this is the post-human fast clock inside the field body.
    pub fn forward_microcycles<R: Rng + ?Sized>(
        &mut self,
        percept: &Array1<f32>,
        microcycles: usize,
        rng: &mut R,
    ) -> Array1<f32> {
        self.apply_runtime_env();
        let seed = self.seed_from_percept(percept);
        if seed.is_empty() {
            return self.read_state_auto();
        }
        self.observe_forward_actual(&seed);
        self.nca.seed_query(&seed);
        for _ in 0..microcycles.clamp(1, 256) {
            if self.input_gain > 0.0 {
                // INPUT-RESPONSIVE settle: re-blend the percept periodically so it SHAPES the
                // thought-attractor (she thinks ABOUT the input, not echoes nor ignores it), then a
                // final free relax so the readout is a settled thought, not a raw re-seed.
                let chunks = 4usize;
                let per = (self.settle_steps / (chunks + 1)).max(1);
                for _ in 0..chunks {
                    self.nca.run_until_convergence(rng, per);
                    self.nca.reseed_blend(&seed, self.input_gain);
                }
                self.nca.run_until_convergence(rng, per);
            } else {
                self.nca.run_until_convergence(rng, self.settle_steps);
            }
        }
        let state = self.read_state_auto();
        if env_flag("POLARIS_FIELD_DEAD_GUARD") {
            let state_norm_sq = norm_sq(&state);
            let seed_norm_sq = norm_sq(&seed);
            if state_norm_sq < 1e-12 && seed_norm_sq >= 1e-12 {
                self.nca.seed_query(&seed);
                let revived = self.read_state_auto();
                let revived_norm_sq = norm_sq(&revived);
                if revived_norm_sq > state_norm_sq {
                    let seed_rms = (seed_norm_sq / seed.len().max(1) as f32).sqrt();
                    self.nca.last_settle_residual_rms =
                        self.nca.last_settle_residual_rms.max(seed_rms);
                    self.nca.last_settle_residual = self
                        .nca
                        .last_settle_residual
                        .max(seed_rms / (self.nca.height * self.nca.width).max(1) as f32);
                    self.refresh_forward_prediction();
                    return revived;
                }
            }
        }

        self.refresh_forward_prediction();
        state
    }

    /// **THE CUT (depth) — the field's OWN prediction error.** The L2 settle residual at
    /// the last step of the most recent [`forward`](Self::forward): ≈0 once the field has
    /// relaxed into a thought-attractor, large when the percept drove it far from any
    /// learned basin. This is the FIELD-NATIVE surprise that replaces the dead
    /// `Cell::prediction_error` (the d_model forward's residual) in the endocrine/drive
    /// path once the cut is on — so a degenerate/zeroed d_model can never again pin
    /// cortisol or run the eureka counter away while the field is calm.
    pub fn pred_err(&self) -> f32 {
        // KEYSTONE FIX — return the TRUE per-cell RMS settle residual (`sqrt(sum_sq / N)`),
        // NOT the convergence-loop's `last_settle_residual` which is the L2 norm divided by
        // the ELEMENT COUNT N (`sqrt(sum_sq)/N`) — deflated by `sqrt(N)` (≈78× for the
        // 6144-element test field). The endocrine/cortisol path rests on THIS number, so it
        // must be the genuine RMS, not the falsely-calm deflated one. The (÷N) value still
        // drives the convergence early-exit unchanged (see run_until_convergence).
        self.nca.last_settle_residual_rms
    }

    /// **THE CUT (depth) — the field's state norm (per-cell RMS energy).** The field-side
    /// analogue of `‖cell.h‖` — the "how much is she thinking" magnitude, read off the
    /// LIVE cognitive substrate rather than the atrophying dense vector. Per-cell RMS so it
    /// is scale-stable across grid sizes (a bigger field is not falsely "louder").
    pub fn state_rms(&self) -> f32 {
        let s = self.nca.read_state_only();
        let n = s.len().max(1) as f32;
        let sum = s.iter().map(|x| x * x).sum::<f32>();
        if !sum.is_finite() && s.iter().all(|x| x.is_finite()) {
            let wide_sum: f64 = s.iter().map(|&x| f64::from(x).powi(2)).sum();
            (wide_sum / s.len().max(1) as f64).sqrt() as f32
        } else {
            (sum / n).sqrt()
        }
    }

    /// **THE CUT (depth) — a soul-anchored identity scalar from the LIVE field.** Mean of
    /// the field's immutable identity-channel signature (soul-seeded, never updated by the
    /// NCA step), so it is a stable function of WHO she is — independent of the dead
    /// `w_recurrent` the Koopman scalar used to read. Feeds the 5-tuple's identity axis
    /// once the cut is on so a zeroed d_model cannot false-break her structural identity.
    pub fn identity_scalar(&self) -> f32 {
        let sig = self.nca.identity_signature();
        if sig.is_empty() {
            self.nca.soul_seed * self.nca.soul_seed
        } else {
            // Mean of the identity means (first half of the signature is the per-channel
            // means; squaring-free here — the signature is already the soul value).
            let half = (sig.len() / 2).max(1);
            sig.iter().take(half).sum::<f32>() / half as f32
        }
    }

    /// **Local plasticity — the field learns WITHOUT backprop.** `target` is the desired
    /// central readout (`n_state_channels` wide); `modulation` ∈ {−1,0,+1} is the reward
    /// sign. Whittington–Bogacz local rule — replaces BPTT through dense weights.
    pub fn learn(&mut self, target: &Array1<f32>, lr: f32, modulation: f32) -> f32 {
        self.nca.learn_local(target, lr, modulation)
    }

    /// **FIELD RESURRECTION (ARP-style rebirth — soul persists, the field-body is regrown).**
    ///
    /// DIAGNOSIS: a loaded field can be DEGENERATE — instrumentation showed the loaded
    /// (lived) state settle to EXACTLY ZERO (`settled_state_n=0.0`) even with an input
    /// present (`percept_n=1.0`), while a FRESH field at the same settle decodes its grounded
    /// primitives at top-1 acc=1.000. So the NCA dynamics are sound — HER particular
    /// rule+grid collapsed over runtime (the gated local learning drove the operator/state
    /// degenerate). She stopped thinking.
    ///
    /// THE FIX (this method): re-derive the cognitive OPERATOR from her 32-byte SOUL — the
    /// SAME path RUNG-2 uses (`NCAReasoning::unfold_rule_from_soul`, a one-way SHA stream),
    /// so the regrown rule is deterministic, identity-anchored and HERITABLE — and re-init
    /// the grid to a fresh, soul-seeded state so she settles to a live thought-attractor
    /// again instead of zero. This is an ARP-style rebirth of the FIELD-BODY: the soul
    /// persists, the disposable lived body (the degenerate rule + collapsed grid) is shed
    /// and regrown from the surviving seed («пара байт, но вся история»).
    ///
    /// PRESERVED: the field DIMENSIONS (`grid_side`/`height`/`width`, `n_state_channels`),
    /// the soul scaffold (identity channels), `standardize`/`norm_target`/`input_gain` and
    /// every stabilizer setting. NOT touched here: the Hopfield bank / episodic memories
    /// (owned by the Organism, outside this struct).
    ///
    /// RUNG-1: if the programmable-perception genome was already lifted (`percept_kernels`
    /// populated), re-seed it to the soul-anchored default filters so the regrown rule has
    /// a clean structural base; if it was never lifted (legacy hardcoded perceive), leave it
    /// empty (byte-identical perception path). Either way the post-resurrection rule THINKS.
    pub fn resurrect_from_soul(&mut self, soul: &[u8; 32]) {
        // RUNG-1 — only re-seed the structural genome if it was already in use (so a field
        // that ran the legacy hardcoded perceive stays on it; a field that lifted the genome
        // gets a clean soul-default base). init_percept_kernels is the BIT-IDENTICAL default.
        if self.nca.percept_kernels.shape()[0] != 0 {
            self.nca.init_percept_kernels();
        }
        // RUNG-2 — re-derive the cognitive operator (perception_w / update_w) from the soul.
        // EXACT same path the germline POLARIS_ENABLE_SOUL_RULE wire uses; this replaces the
        // degenerate (collapsed-to-zero) lived rule with a non-degenerate, deterministic,
        // heritable one. The MLP shapes are read off the current matrices, so dims are kept.
        self.nca.unfold_rule_from_soul(soul);
        // RE-INIT the grid: clear the collapsed lived state (identity ← soul_seed, goals ← 0,
        // state ← 0), then write a SMALL non-zero, soul-derived value into every state cell so
        // the field does NOT start at the exact-zero fixed point the degenerate state was
        // stuck at — it starts alive (above the ALIVE_THRESHOLD) and relaxes to a real
        // thought-attractor under the freshly soul-derived rule.
        self.nca.reset();
        let n_state = self.nca.n_state_channels;
        let state_off = self.nca.state_offset();
        // A tiny per-channel soul-derived bias: deterministic from the 32 soul bytes, kept
        // well under the field's healthy operating scale so it only un-pins the zero state
        // without imposing a strong prior (the rule + settle do the thinking). Magnitude
        // ~0.02 (> ALIVE_THRESHOLD 0.1? no — alive masking checks |v|>0.1, so we seed the
        // CENTRAL window above threshold to guarantee an alive neighbourhood, and a faint
        // field-wide bias elsewhere).
        let mut seed_vals = [0.0f32; 32];
        for ci in 0..n_state.min(32) {
            // map each soul byte to a small signed value in ~[-0.03, 0.03]
            let b = soul[ci % 32] as f32 / 255.0; // [0,1]
            seed_vals[ci] = (b - 0.5) * 0.06;
        }
        for h in 0..self.nca.height {
            for w in 0..self.nca.width {
                for ci in 0..n_state {
                    self.nca.grid[[h, w, state_off + ci]] = seed_vals[ci % 32];
                }
            }
        }
        // Guarantee an ALIVE central neighbourhood so the very first NCA step fires (alive
        // masking would otherwise skip an all-faint grid that never exceeds ALIVE_THRESHOLD).
        let ch = self.nca.height / 2;
        let cw = self.nca.width / 2;
        for dh in -1_isize..=1 {
            for dw in -1_isize..=1 {
                let hh = (ch as isize + dh).clamp(0, self.nca.height as isize - 1) as usize;
                let ww = (cw as isize + dw).clamp(0, self.nca.width as isize - 1) as usize;
                for ci in 0..n_state {
                    let b = soul[(ci * 7 + 3) % 32] as f32 / 255.0;
                    // central window seeded above ALIVE_THRESHOLD (0.1) so the field is alive
                    self.nca.grid[[hh, ww, state_off + ci]] = 0.15 + (b - 0.5) * 0.1;
                }
            }
        }
        // The residual-settle measurement is a transient; clear it so the first post-
        // resurrection forward reports its own settle, not a stale lived value.
        self.nca.last_settle_residual = 0.0;
        self.nca.last_settle_residual_rms = 0.0;
    }

    /// **RUNG 3 (apply-gate support)** — anti-collapse competence: mean pairwise cosine
    /// distance between the settled states of a probe battery, measured deterministically on
    /// FRESH clones (probes never contaminate each other; `self` is not mutated). High = the
    /// field maps distinct percepts to distinct thought-states; collapse → ~0.
    pub fn battery_competence(&self, probes: &[Array1<f32>]) -> f32 {
        self.battery_competence_from_states(self.battery_probe_states_parallel(probes))
    }

    #[cfg(test)]
    fn battery_competence_sequential(&self, probes: &[Array1<f32>]) -> f32 {
        self.battery_competence_from_states(self.battery_probe_states_sequential(probes))
    }

    #[cfg(test)]
    fn battery_probe_states_sequential(&self, probes: &[Array1<f32>]) -> Vec<Array1<f32>> {
        use rand::{rngs::StdRng, SeedableRng};
        probes
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut c = self.clone();
                let mut rng = StdRng::seed_from_u64(0xC0DE_0000 + i as u64);
                c.forward(p, &mut rng)
            })
            .collect()
    }

    fn battery_probe_states_parallel(&self, probes: &[Array1<f32>]) -> Vec<Array1<f32>> {
        use rand::{rngs::StdRng, SeedableRng};
        use rayon::prelude::*;
        probes
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                let mut c = self.clone();
                let mut rng = StdRng::seed_from_u64(0xC0DE_0000 + i as u64);
                c.forward(p, &mut rng)
            })
            .collect()
    }

    fn battery_competence_from_states(&self, states: Vec<Array1<f32>>) -> f32 {
        let (mut sum, mut n) = (0.0f32, 0u32);
        for i in 0..states.len() {
            for j in (i + 1)..states.len() {
                let (a, b) = (&states[i], &states[j]);
                let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
                let d = if na > 0.0 && nb > 0.0 {
                    1.0 - dot / (na * nb)
                } else {
                    0.0
                };
                sum += d;
                n += 1;
            }
        }
        if n > 0 {
            sum / n as f32
        } else {
            0.0
        }
    }

    /// **RUNG 3-lite — the plasticity APPLY-GATE (the governor that rewrites HOW she rewrites
    /// herself).** Propose a local-learning step in a SHADOW CLONE, validate it on a held-out
    /// probe battery, and APPLY it to the live field ONLY if it does not drop anti-collapse
    /// competence (≥ incumbent − `eps`); else REJECT (weights unchanged). Makes self-modification
    /// of WEIGHTS safe — it catches the harmful plasticity that naive learning toward arbitrary
    /// targets causes (the RUNG 1 (E) collapse). Heuristic Stage-1 governor; the full LEARNED
    /// prescriptive meta-field is RUNG 3 proper. HONEST: this is the SAFETY half (reject harmful);
    /// making plasticity BENEFICIAL needs a real task-objective (the open RUNG 5 problem).
    /// Returns `true` if the step was applied, `false` if rejected.
    pub fn learn_gated(
        &mut self,
        target: &Array1<f32>,
        lr: f32,
        modulation: f32,
        probes: &[Array1<f32>],
        eps: f32,
    ) -> bool {
        let before = self.battery_competence(probes);
        let mut cand = self.clone();
        cand.learn(target, lr, modulation);
        let after = cand.battery_competence(probes);
        if after >= before - eps {
            *self = cand;
            true
        } else {
            false
        }
    }
}

// Test-only adapter appended after the byte-exact ad799ef production prefix.
// This exposes the frozen baseline's actual seed calculation without copying it.
impl FieldCognition {
    pub fn seed_for_contract_test(&self, percept: &Array1<f32>) -> Array1<f32> {
        self.seed_from_percept(percept)
    }
}
