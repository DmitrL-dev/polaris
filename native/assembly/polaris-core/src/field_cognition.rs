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

/// One shared field-forward body; the native adapter retains its existing RNG.
/// The C1 adapter may reject an unsupported schedule before primary seeding.
pub(crate) trait FieldSettler {
    type Error;

    fn refresh_prediction(&mut self, field: &mut FieldCognition) -> Result<(), Self::Error> {
        field.refresh_forward_prediction();
        Ok(())
    }

    fn prepare(
        &mut self,
        _nca: &NCAReasoning,
        _config: FieldForwardConfig,
        _shape: FieldPerceptShape,
        _seed: &Array1<f32>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn settle(
        &mut self,
        nca: &mut NCAReasoning,
        micro: usize,
        segment: usize,
        max_steps: usize,
    ) -> Result<(), Self::Error>;
}

struct NativeFieldSettler<'a, R: Rng + ?Sized> {
    rng: &'a mut R,
}

impl<R: Rng + ?Sized> FieldSettler for NativeFieldSettler<'_, R> {
    type Error = std::convert::Infallible;

    fn settle(
        &mut self,
        nca: &mut NCAReasoning,
        _micro: usize,
        _segment: usize,
        max_steps: usize,
    ) -> Result<(), Self::Error> {
        nca.run_until_convergence(self.rng, max_steps);
        Ok(())
    }
}

/// Version of the intentional lifecycle target change: learn and remember the
/// exact seed used by this forward, including hearing, folding and minimum RMS.
pub const EFFECTIVE_PERCEPT_LEARNING_CONTRACT: &str = "effective-percept-v1";

/// Origin of the encoded input on the hearing channel, not a truth/trust claim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeardPerceptSource {
    #[default]
    None,
    ExternalHeard,
    InjectedCausalProbe,
}

/// Additional sources blended into the caller's percept for this forward.
/// Reafference remains self-generated feedback even when heard text is present.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FieldPerceptSources {
    pub heard: HeardPerceptSource,
    pub reafferent: bool,
    pub text_blended: bool,
}

/// Forward settings after runtime overrides and transient hearing gain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldForwardConfig {
    pub effective_settle_steps: usize,
    pub effective_input_gain_bits: u32,
    pub effective_microcycles: usize,
}

/// Representation shape of the field that produced a percept receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldPerceptShape {
    pub height: usize,
    pub width: usize,
    pub state_channels: usize,
}

/// An incompatible target field; no learning or probe write is allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldPerceptShapeMismatch {
    pub observed: FieldPerceptShape,
    pub target: FieldPerceptShape,
}

/// Owned, transient receipt for one forward. The private seed can only be
/// obtained from the real seed calculation; consumers must not reconstruct it
/// from caller input or keep a mutable "last percept" slot across cycles.
#[derive(Debug)]
pub struct EffectivePerceptReceipt {
    seed: Array1<f32>,
    sources: FieldPerceptSources,
    config: FieldForwardConfig,
    shape: FieldPerceptShape,
}

impl EffectivePerceptReceipt {
    pub fn seed(&self) -> &Array1<f32> {
        &self.seed
    }

    pub fn sources(&self) -> FieldPerceptSources {
        self.sources
    }

    pub fn learning_contract(&self) -> &'static str {
        EFFECTIVE_PERCEPT_LEARNING_CONTRACT
    }

    pub fn config(&self) -> FieldForwardConfig {
        self.config
    }

    pub fn shape(&self) -> FieldPerceptShape {
        self.shape
    }
}

/// The settled state and the exact percept that seeded that state.
#[derive(Debug)]
pub struct FieldForward {
    pub state: Array1<f32>,
    pub percept: EffectivePerceptReceipt,
}

// ─── RESEARCH FLAGS (RM-2 G0 check; all default OFF → behaviour unchanged) ─────────────────────
/// POLARIS_RESEARCH_CRN_COMPETENCE=1: battery_competence settles every probe with ONE common seed
/// (0xC0DE_0000), so the value measures percept discrimination instead of RNG diversity.
pub fn research_crn_competence_enabled() -> bool {
    *RESEARCH_CRN_COMPETENCE_CACHE.get_or_init(|| env_flag("POLARIS_RESEARCH_CRN_COMPETENCE"))
}
/// POLARIS_RESEARCH_GATE_FROM_START=1: learn_field_percept learns only through learn_gated, and only
/// once the probe battery holds >= 2 percepts (no ungated warm-up).
pub fn research_gate_from_start_enabled() -> bool {
    *RESEARCH_GATE_FROM_START_CACHE.get_or_init(|| env_flag("POLARIS_RESEARCH_GATE_FROM_START"))
}
/// POLARIS_RESEARCH_FIELD_STEP_CAP=<rho in (0,1]>: FieldCognition::learn scales the change of
/// perception_w and update_w so that ||dW||_F <= rho * ||W||_F per step.
pub fn research_field_step_cap() -> Option<f32> {
    *RESEARCH_FIELD_STEP_CAP_CACHE.get_or_init(|| {
        std::env::var("POLARIS_RESEARCH_FIELD_STEP_CAP").ok().and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|r| r.is_finite() && *r > 0.0 && *r <= 1.0)
    })
}
fn research_cap_relative_step(before: &Array2<f32>, after: &mut Array2<f32>, rho: f32) {
    let nb = before.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    let nd = before.iter().zip(after.iter()).map(|(a, b)| { let d = (*b - *a) as f64; d * d }).sum::<f64>().sqrt();
    if nb > 0.0 && nd > rho as f64 * nb {
        let k = (rho as f64 * nb / nd) as f32;
        for (a, b) in before.iter().zip(after.iter_mut()) { *b = *a + (*b - *a) * k; }
    }
}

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
    *FORWARD_MODEL_ENABLED_CACHE.get_or_init(|| {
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
    *FORWARD_MODEL_STEPS_CACHE.get_or_init(|| {
        env_usize("POLARIS_FORWARD_MODEL_STEPS")
            .unwrap_or(1)
            .clamp(1, 16)
    })
}

fn forward_model_interval() -> usize {
    *FORWARD_MODEL_INTERVAL_CACHE.get_or_init(|| {
        env_usize("POLARIS_FORWARD_MODEL_INTERVAL")
            .unwrap_or(200)
            .clamp(1, 10_000)
    })
}

fn should_refresh_forward_prediction(tick: usize, interval: usize) -> bool {
    interval <= 1 || tick == 1 || tick % interval == 0
}

fn forward_shuffle_depth() -> usize {
    *FORWARD_SHUFFLE_DEPTH_CACHE.get_or_init(|| {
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

#[derive(Clone, Debug, Default, Serialize)]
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
    /// Execution authority is neither cloned nor persisted; learned session data lives in its owner.
    #[serde(skip)]
    action_owner: crate::field_action_session::ActionOwnerSlot,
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
            action_owner: Default::default(),
        };
        out.apply_runtime_env();
        out
    }

    /// Pure assembly of existing parts. No RNG, runtime selectors or hidden initialization.
    /// An assembled field has no action-session authority, including when its bytes match another.
    pub fn from_parts(nca: NCAReasoning, settle_steps: usize, input_gain: f32,
                      forward_model: ForwardModelTelemetry) -> Self {
        Self { nca, settle_steps, input_gain, forward_model, action_owner: Default::default() }
    }

    pub(crate) fn action_owner(&self) -> &crate::field_action_session::ActionOwnerSlot {
        &self.action_owner
    }
    pub(crate) fn action_owner_mut(&mut self) -> &mut crate::field_action_session::ActionOwnerSlot {
        &mut self.action_owner
    }

    /// Effective cached selectors, not an inference from today's environment strings.
    pub(crate) fn action_forward_model_descriptor(&self) -> [u64; 5] {
        [u64::from(forward_model_enabled()), u64::from(forward_model_explicit_on()),
         forward_model_steps() as u64, forward_model_interval() as u64,
         forward_shuffle_depth() as u64]
    }

    /// Bound the logical telemetry copied by the isolated action-session snapshot.
    pub(crate) fn action_telemetry_is_bounded(&self) -> bool {
        self.forward_model.actual_history.len() <= 64
            && self.forward_model.actual_history.iter().all(|x| x.len() == 32 && x.iter().all(|v| v.is_finite()))
            && self.forward_model.next_prediction.as_ref().map_or(true, |x| x.len() == 32 && x.iter().all(|v| v.is_finite()))
    }

    /// Copy only logical telemetry elements after the action-session admission bounds.
    pub(crate) fn action_telemetry_copy(&self) -> ForwardModelTelemetry {
        let t = &self.forward_model;
        ForwardModelTelemetry {
            next_prediction: t.next_prediction.as_ref().map(|x| Array1::from_iter(x.iter().copied())),
            actual_history: t.actual_history.iter().map(|x| Array1::from_iter(x.iter().copied())).collect(),
            connected_err: t.connected_err, shuffled_err: t.shuffled_err,
            prediction_rms: t.prediction_rms, samples: t.samples,
            shadow_seed: t.shadow_seed, ticks: t.ticks,
        }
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
        // Safety repair remains available, but ends authority before its first operator write.
        self.action_owner.revoke();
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

    pub(crate) fn refresh_forward_prediction(&mut self) {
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
        self.forward_microcycles_with_receipt(
            percept,
            microcycles,
            FieldPerceptSources::default(),
            rng,
        )
        .state
    }

    /// Return the exact post-preprocessing seed alongside the forward result.
    /// Seed arithmetic, finite handling and RNG consumption match `forward`;
    /// receipt creation neither sanitizes nor recomputes the seed.
    pub fn forward_microcycles_with_receipt<R: Rng + ?Sized>(
        &mut self,
        percept: &Array1<f32>,
        microcycles: usize,
        sources: FieldPerceptSources,
        rng: &mut R,
    ) -> FieldForward {
        match self.forward_with_settler(
            percept, microcycles, sources, &mut NativeFieldSettler { rng },
        ) {
            Ok(result) => result,
            Err(never) => match never {},
        }
    }

    /// Research-only primary RNG seam, not a closed Organism/C1 runner.
    #[cfg(feature = "c1-replay-v1")]
    pub(crate) fn forward_c1_with_receipt(
        &mut self,
        percept: &Array1<f32>,
        microcycles: usize,
        sources: FieldPerceptSources,
        replay: &mut crate::c1_replay_rng::native::C1PrimaryForward,
    ) -> Result<FieldForward, crate::c1_replay_rng::native::C1NativeError> {
        replay.begin_forward()?;
        let result = self.forward_with_settler(percept, microcycles, sources, replay)?;
        replay.finish()?;
        Ok(result)
    }

    fn forward_with_settler<S: FieldSettler>(
        &mut self,
        percept: &Array1<f32>,
        microcycles: usize,
        sources: FieldPerceptSources,
        settler: &mut S,
    ) -> Result<FieldForward, S::Error> {
        self.apply_runtime_env();
        let seed = self.seed_from_percept(percept);
        let config = FieldForwardConfig {
            effective_settle_steps: self.settle_steps,
            effective_input_gain_bits: self.input_gain.to_bits(),
            effective_microcycles: microcycles.clamp(1, 256),
        };
        let shape = FieldPerceptShape {
            height: self.nca.height,
            width: self.nca.width,
            state_channels: self.nca.n_state_channels,
        };
        // OLDCUE_OBSERVER_BEGIN
        // OLDCUE_OBSERVER_END
        settler.prepare(&self.nca, config, shape, &seed)?;
        if seed.is_empty() {
            return Ok(FieldForward {
                state: self.read_state_auto(),
                percept: EffectivePerceptReceipt {
                    seed,
                    sources,
                    config,
                    shape,
                },
            });
        }
        self.observe_forward_actual(&seed);
        self.nca.seed_query(&seed);
        // OLDCUE_OBSERVER_BEGIN
        // OLDCUE_OBSERVER_END
        for micro in 0..microcycles.clamp(1, 256) {
            if self.input_gain > 0.0 {
                // INPUT-RESPONSIVE settle: re-blend the percept periodically so it SHAPES the
                // thought-attractor (she thinks ABOUT the input, not echoes nor ignores it), then a
                // final free relax so the readout is a settled thought, not a raw re-seed.
                let chunks = 4usize;
                let per = (self.settle_steps / (chunks + 1)).max(1);
                for segment in 0..chunks {
                    settler.settle(&mut self.nca, micro, segment, per)?;
                    self.nca.reseed_blend(&seed, self.input_gain);
                    // OLDCUE_OBSERVER_BEGIN
                    // OLDCUE_OBSERVER_END
                }
                settler.settle(&mut self.nca, micro, chunks, per)?;
            } else {
                settler.settle(&mut self.nca, micro, 0, self.settle_steps)?;
            }
        }
        let state = self.read_state_auto();
        // OLDCUE_OBSERVER_BEGIN
        // OLDCUE_OBSERVER_END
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
                    settler.refresh_prediction(self)?;
                    return Ok(FieldForward {
                        state: revived,
                        percept: EffectivePerceptReceipt {
                            seed,
                            sources,
                            config,
                            shape,
                        },
                    });
                }
            }
        }

        settler.refresh_prediction(self)?;
        Ok(FieldForward {
            state,
            percept: EffectivePerceptReceipt {
                seed,
                sources,
                config,
                shape,
            },
        })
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
        // No reconstruction was evaluated: do not report a fabricated zero loss.
        if self.action_owner.is_bound() { return f32::NAN; }
        match research_field_step_cap() {
            None => self.nca.learn_local(target, lr, modulation),
            Some(rho) => {
                // RESEARCH (default off): cap the relative operator step.
                let (p0, u0) = (self.nca.perception_w.clone(), self.nca.update_w.clone());
                let loss = self.nca.learn_local(target, lr, modulation);
                research_cap_relative_step(&p0, &mut self.nca.perception_w, rho);
                research_cap_relative_step(&u0, &mut self.nca.update_w, rho);
                loss
            }
        }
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
        self.action_owner.revoke();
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
                // RESEARCH (default off): one common seed for all probes.
                let seed = if research_crn_competence_enabled() { 0xC0DE_0000 } else { 0xC0DE_0000 + i as u64 };
                let mut rng = StdRng::seed_from_u64(seed);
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
        self.learn_gated_with(target, lr, modulation, probes, eps,
            |field, probes, _candidate| field.battery_competence(probes))
    }

    pub(crate) fn learn_gated_with<F>(
        &mut self,
        target: &Array1<f32>,
        lr: f32,
        modulation: f32,
        probes: &[Array1<f32>],
        eps: f32,
        mut competence: F,
    ) -> bool
    where F: FnMut(&FieldCognition, &[Array1<f32>], bool) -> f32,
    {
        if self.action_owner.is_bound() { return false; }
        let before = competence(self, probes, false);
        let mut cand = self.clone();
        cand.learn(target, lr, modulation);
        let after = competence(&cand, probes, true);
        if after >= before - eps {
            *self = cand;
            true
        } else {
            false
        }
    }
}

#[cfg(feature = "c1-replay-v1")]
mod c1_secondary;

#[cfg(all(test, feature = "c1-replay-v1"))]
mod c1_secondary_component;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn test_field_with_static_center_seed(side: usize, n_state: usize) -> FieldCognition {
        let mut fc = FieldCognition::new(side, n_state, 0.5);
        fc.nca.perception_w.fill(0.0);
        fc.nca.update_w.fill(0.0);
        fc.nca.standardize = false;
        fc.nca.anchor_beta = 0.0;
        fc.nca.firing_rate = 1.0;
        fc.nca.reset();
        fc.settle_steps = 1;
        fc.input_gain = 0.0;
        fc
    }

    #[test]
    fn repair_operator_magnitude_damps_only_over_limit_weights() {
        let mut fc = FieldCognition::new(4, 8, 0.5);

        assert!(fc.repair_operator_magnitude(10.0, 100.0).is_none());

        fc.nca.perception_w.fill(2.0);
        fc.nca.update_w.fill(8.0);
        let repair = fc
            .repair_operator_magnitude(4.0, 20.0)
            .expect("over-limit operator should be damped");
        assert!(
            repair.3 > 0.0 && repair.3 < 1.0,
            "repair scale must damp, got {}",
            repair.3
        );
        let (p_rms, u_rms, max_abs) = fc.operator_weight_stats();
        assert!(p_rms <= 4.0 + 1e-5, "p_rms after repair={p_rms}");
        assert!(u_rms <= 4.0 + 1e-5, "u_rms after repair={u_rms}");
        assert!(max_abs <= 20.0 + 1e-5, "max_abs after repair={max_abs}");
    }

    fn legacy_prefix(full: &Array1<f32>, d_model: usize) -> Array1<f32> {
        Array1::from_vec(full.iter().take(d_model).copied().collect())
    }

    fn rms_between(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        rms_diff(a, b).unwrap_or(f32::INFINITY)
    }

    #[test]
    fn n1_legacy_cell_h_projection_misses_central_percept() {
        let side = 24;
        let n_state = 16;
        let d_model = 256;
        let base = test_field_with_static_center_seed(side, n_state);

        let mut a = base.clone();
        let mut b = base;
        let mut pa = Array1::<f32>::zeros(n_state);
        let mut pb = Array1::<f32>::zeros(n_state);
        pa[0] = 1.0;
        pb[1] = 1.0;

        let mut rng_a = StdRng::seed_from_u64(0xA11CE);
        let mut rng_b = StdRng::seed_from_u64(0xA11CE);
        let state_a = a.forward(&pa, &mut rng_a);
        let state_b = b.forward(&pb, &mut rng_b);

        let legacy_a = legacy_prefix(&state_a, d_model);
        let legacy_b = legacy_prefix(&state_b, d_model);
        let center_a = a.nca.read_output();
        let center_b = b.nca.read_output();
        let pooled_a = centered_field_state_to_cell_h(&state_a, side, side, n_state, d_model);
        let pooled_b = centered_field_state_to_cell_h(&state_b, side, side, n_state, d_model);

        let legacy_rms = rms_between(&legacy_a, &legacy_b);
        let center_rms = rms_between(&center_a, &center_b);
        let pooled_rms = rms_between(&pooled_a, &pooled_b);
        println!(
            "[N1] legacy_cell_h_rms={:.6} center_read_output_rms={:.6} centered_pool_rms={:.6}",
            legacy_rms, center_rms, pooled_rms
        );

        assert!(
            legacy_rms < 1e-8,
            "legacy top-edge cell.h projection should miss the central percept, got rms={legacy_rms}"
        );
        assert!(
            center_rms > 0.05,
            "central read_output should see the percept difference, got rms={center_rms}"
        );
        assert!(
            pooled_rms > 0.005,
            "centered block-pool projection should carry the percept into cell.h, got rms={pooled_rms}"
        );
    }

    #[test]
    fn n1_centered_projection_preserves_nca_identity_signature() {
        let side = 24;
        let n_state = 16;
        let d_model = 256;
        let mut fc = test_field_with_static_center_seed(side, n_state);
        let tuple_before = crate::identity_invariant::compute_tuple(
            Some(&fc.nca),
            None,
            None,
            None,
            0.5,
            None,
            None,
        );

        let mut percept = Array1::<f32>::zeros(n_state);
        percept[3] = 1.0;
        let mut rng = StdRng::seed_from_u64(0x1D);
        let state = fc.forward(&percept, &mut rng);
        let projected = centered_field_state_to_cell_h(&state, side, side, n_state, d_model);
        assert_eq!(projected.len(), d_model);
        assert!(projected.iter().all(|v| v.is_finite()));

        let tuple_after = crate::identity_invariant::compute_tuple(
            Some(&fc.nca),
            None,
            None,
            None,
            0.5,
            None,
            None,
        );
        let stable_dist = tuple_before.l2_distance_stable(&tuple_after);
        println!("[N1] centered_projection_identity_stable_dist={stable_dist:.8}");
        assert!(
            stable_dist < 1e-6,
            "centered projection must not move the NCA identity scaffold, stable_dist={stable_dist}"
        );
    }

    fn n1_dynamic_parametric_field(side: usize, n_state: usize) -> FieldCognition {
        let mut fc = FieldCognition::new(side, n_state, 0.5);
        let soul = [
            0x50, 0x4f, 0x4c, 0x41, 0x52, 0x49, 0x53, 0x5f, 0x4e, 0x31, 0x5f, 0x43, 0x4f, 0x4e,
            0x45, 0x5f, 0x54, 0x45, 0x53, 0x54, 0x5f, 0x32, 0x30, 0x32, 0x36, 0x30, 0x36, 0x31,
            0x31, 0x21, 0x21, 0x21,
        ];
        fc.nca.unfold_rule_from_soul(&soul);
        fc.nca.gpu_disabled = true;
        fc.nca.firing_rate = 1.0;
        fc.nca.standardize = true;
        fc.nca.norm_target = 1.0;
        fc.nca.reset();
        fc.input_gain = 0.0;
        fc
    }

    fn n1_signed_width_percepts(n_state: usize, width: usize) -> (Array1<f32>, Array1<f32>) {
        let active = width.clamp(1, n_state.max(1));
        let mut pa = Array1::<f32>::zeros(n_state);
        let mut pb = Array1::<f32>::zeros(n_state);
        for ch in 0..active {
            pa[ch] = 1.0;
            pb[ch] = -1.0;
        }
        (pa, pb)
    }

    fn n1_settle_state(
        base: &FieldCognition,
        percept: &Array1<f32>,
        steps: usize,
        rng_seed: u64,
        forced_steps: bool,
    ) -> (Array1<f32>, Array1<f32>) {
        let mut fc = base.clone();
        fc.nca.reset();
        fc.nca.seed_query(percept);
        let mut rng = StdRng::seed_from_u64(rng_seed);
        if forced_steps {
            for _ in 0..steps {
                fc.nca.step(&mut rng);
            }
        } else {
            fc.nca.run_until_convergence(&mut rng, steps);
        }
        (fc.nca.read_state_only(), fc.nca.read_output())
    }

    #[test]
    fn n1_parametric_cell_h_input_cone() {
        let settle_steps = [2_usize, 5, 10, 20];
        let live_widths = [1_usize, 8, 32];
        let proxy_widths = [1_usize, 8, 16];
        let mut rows = Vec::new();

        println!(
            "[N1-PARAM] mode side n_state d_model steps width legacy_cell_h_rms center_readout_rms centered_pool_rms legacy/center"
        );

        for &(mode, side, n_state, d_model, forced, widths) in &[
            (
                "live44",
                44_usize,
                32_usize,
                3718_usize,
                false,
                &live_widths[..],
            ),
            (
                "forced16",
                16_usize,
                16_usize,
                256_usize,
                true,
                &proxy_widths[..],
            ),
        ] {
            let base = n1_dynamic_parametric_field(side, n_state);
            for &steps in &settle_steps {
                for &width in widths {
                    let (pa, pb) = n1_signed_width_percepts(n_state, width);
                    let seed = 0xA11C_E000 + steps as u64 + (side as u64) * 17;
                    let (state_a, center_a) = n1_settle_state(&base, &pa, steps, seed, forced);
                    let (state_b, center_b) = n1_settle_state(&base, &pb, steps, seed, forced);

                    let legacy_a = legacy_prefix(&state_a, d_model);
                    let legacy_b = legacy_prefix(&state_b, d_model);
                    let pooled_a =
                        centered_field_state_to_cell_h(&state_a, side, side, n_state, d_model);
                    let pooled_b =
                        centered_field_state_to_cell_h(&state_b, side, side, n_state, d_model);

                    let legacy_rms = rms_between(&legacy_a, &legacy_b);
                    let center_rms = rms_between(&center_a, &center_b);
                    let pooled_rms = rms_between(&pooled_a, &pooled_b);
                    let ratio = legacy_rms / center_rms.max(1e-12);
                    println!(
                        "[N1-PARAM] {:>8} {:>4} {:>7} {:>7} {:>5} {:>5} {:>17.8} {:>18.8} {:>17.8} {:>13.6}",
                        mode,
                        side,
                        n_state,
                        d_model,
                        steps,
                        width,
                        legacy_rms,
                        center_rms,
                        pooled_rms,
                        ratio
                    );
                    rows.push((steps, width, legacy_rms, center_rms, pooled_rms));
                }
            }
        }

        assert_eq!(
            rows.len(),
            settle_steps.len() * (live_widths.len() + proxy_widths.len())
        );
        assert!(rows.iter().all(|(_, _, legacy, center, pooled)| {
            legacy.is_finite() && center.is_finite() && pooled.is_finite()
        }));
        assert!(
            rows.iter().any(|(_, _, _, center, _)| *center > 1e-6),
            "central readout must see at least one seed contrast"
        );
    }

    #[derive(Clone, Copy)]
    struct F20Metrics {
        input_rms: f32,
        mean_h_rms: f32,
        action_magnitude: f32,
        sharp_max: f32,
        sharp_entropy: f32,
        axis5_cov_trace: f32,
    }

    fn f20_softmax_sharpness(h: &Array1<f32>) -> (f32, f32) {
        let n = h.len().min(64);
        if n == 0 {
            return (0.0, 0.0);
        }
        let max_logit = h.iter().take(n).copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = Vec::with_capacity(n);
        let mut sum = 0.0_f32;
        for &v in h.iter().take(n) {
            let w = (v - max_logit).exp();
            weights.push(w);
            sum += w;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return (0.0, 0.0);
        }
        let mut max_p = 0.0_f32;
        let mut entropy = 0.0_f32;
        for w in weights {
            let p = (w / sum).clamp(1e-12, 1.0);
            max_p = max_p.max(p);
            entropy -= p * p.ln();
        }
        (max_p, entropy / (n as f32).ln().max(1e-6))
    }

    fn f20_metrics(a: &Array1<f32>, b: &Array1<f32>) -> F20Metrics {
        let input_rms = rms_between(a, b);
        let ar = rms(a);
        let br = rms(b);
        let (amax, aent) = f20_softmax_sharpness(a);
        let (bmax, bent) = f20_softmax_sharpness(b);
        let mean_h_rms = 0.5 * (ar + br);
        F20Metrics {
            input_rms,
            mean_h_rms,
            action_magnitude: mean_h_rms,
            sharp_max: 0.5 * (amax + bmax),
            sharp_entropy: 0.5 * (aent + bent),
            axis5_cov_trace: mean_h_rms * mean_h_rms,
        }
    }

    fn f20_closer_to_legacy(value: f32, legacy: f32, raw: f32) -> bool {
        (value - legacy).abs() <= (raw - legacy).abs()
    }

    #[test]
    fn f20_normalized_centered_readout_keeps_signal_without_norm_shock() {
        let side = 44;
        let n_state = 32;
        let d_model = 3718;
        let width = 32;
        let steps = 2;
        let base = n1_dynamic_parametric_field(side, n_state);
        let (pa, pb) = n1_signed_width_percepts(n_state, width);
        let seed = 0xF20C_E000;
        let (state_a, _) = n1_settle_state(&base, &pa, steps, seed, false);
        let (state_b, _) = n1_settle_state(&base, &pb, steps, seed, false);

        let legacy_a = legacy_prefix(&state_a, d_model);
        let legacy_b = legacy_prefix(&state_b, d_model);
        let raw_a = centered_field_state_to_cell_h(&state_a, side, side, n_state, d_model);
        let raw_b = centered_field_state_to_cell_h(&state_b, side, side, n_state, d_model);
        let target_rms = 0.5 * (rms(&legacy_a) + rms(&legacy_b));
        let norm_a = centered_field_state_to_cell_h_normalized(
            &state_a, side, side, n_state, d_model, target_rms,
        );
        let norm_b = centered_field_state_to_cell_h_normalized(
            &state_b, side, side, n_state, d_model, target_rms,
        );

        let legacy = f20_metrics(&legacy_a, &legacy_b);
        let raw = f20_metrics(&raw_a, &raw_b);
        let norm = f20_metrics(&norm_a, &norm_b);
        println!("[F2.0] mode input_rms mean_h_rms action_mag sharp_max sharp_entropy axis5_cov");
        println!(
            "[F2.0] legacy {:>9.6} {:>10.6} {:>10.6} {:>9.6} {:>13.6} {:>9.6}",
            legacy.input_rms,
            legacy.mean_h_rms,
            legacy.action_magnitude,
            legacy.sharp_max,
            legacy.sharp_entropy,
            legacy.axis5_cov_trace
        );
        println!(
            "[F2.0] raw    {:>9.6} {:>10.6} {:>10.6} {:>9.6} {:>13.6} {:>9.6}",
            raw.input_rms,
            raw.mean_h_rms,
            raw.action_magnitude,
            raw.sharp_max,
            raw.sharp_entropy,
            raw.axis5_cov_trace
        );
        println!(
            "[F2.0] norm   {:>9.6} {:>10.6} {:>10.6} {:>9.6} {:>13.6} {:>9.6}",
            norm.input_rms,
            norm.mean_h_rms,
            norm.action_magnitude,
            norm.sharp_max,
            norm.sharp_entropy,
            norm.axis5_cov_trace
        );

        assert!(
            norm.input_rms > legacy.input_rms * 1.05,
            "normalized centered readout must keep a nonzero input signal above legacy"
        );
        assert!(
            norm.input_rms > 0.0 && norm.mean_h_rms.is_finite(),
            "normalized centered readout must remain live and finite"
        );
        assert!(
            (norm.mean_h_rms - target_rms).abs() < 1e-5,
            "normalized RMS must match legacy-scale target: norm={} target={}",
            norm.mean_h_rms,
            target_rms
        );
        assert!(f20_closer_to_legacy(
            norm.action_magnitude,
            legacy.action_magnitude,
            raw.action_magnitude
        ));
        assert!(f20_closer_to_legacy(
            norm.axis5_cov_trace,
            legacy.axis5_cov_trace,
            raw.axis5_cov_trace
        ));
        assert!(
            norm.sharp_max <= raw.sharp_max.max(legacy.sharp_max) * 1.05,
            "normalized logits must not sharpen toward argmax"
        );
        assert!(
            norm.sharp_entropy >= raw.sharp_entropy.min(legacy.sharp_entropy) - 0.01,
            "normalized logits must not lose attention entropy"
        );
    }

    /// The new heart BEATS: the field produces a load-bearing, non-trivial cognitive
    /// state that RESPONDS to the percept (it settled to a thought, not noise/zeros), and
    /// the local learning rule moves it. This is the in-isolation falsifier before the
    /// transplant — if the field could not carry+evolve a state, there is no new heart.
    #[test]
    fn field_heart_beats_carries_and_responds() {
        // 12×12×32 = 4608-dim cognitive field — already load-bearing vs a 1024–3380 d_model.
        let mut fc = FieldCognition::new(12, 32, 0.5);
        assert_eq!(fc.state_dim(), 12 * 12 * 32);
        assert!(fc.state_dim() >= 4000, "field must be load-bearing");

        let mut rng = StdRng::seed_from_u64(0x00C0_FFEE);
        let mut percept = Array1::<f32>::zeros(64);
        percept[3] = 1.0;
        percept[7] = 0.5;

        // forward: the field thinks and yields a settled state.
        let s = fc.forward(&percept, &mut rng);
        assert_eq!(s.len(), fc.state_dim());
        let energy: f32 = s.iter().map(|x| x * x).sum();
        assert!(
            energy > 1e-6,
            "field state must be non-trivial — it settled to a thought"
        );

        // it RESPONDS to input: a strong percept yields a different field than a null one.
        let null = Array1::<f32>::zeros(64);
        let s_null = fc.forward(&null, &mut rng);
        let diff: f32 = s
            .iter()
            .zip(s_null.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            diff > 1e-4,
            "the field must RESPOND to the percept (state changed with input)"
        );

        // local learning moves the field (the new plasticity is live, no backprop).
        let target = Array1::<f32>::from_elem(fc.nca.n_state_channels, 0.3);
        let _ = fc.forward(&percept, &mut rng);
        let before = fc.nca.read_output();
        for _ in 0..5 {
            let _ = fc.forward(&percept, &mut rng);
            fc.learn(&target, 0.05, 1.0);
        }
        let after = fc.nca.read_output();
        let moved: f32 = before
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            moved > 1e-5,
            "local learning must move the field toward the target"
        );
    }

    /// Sprint #261 — with the STANDARDIZE stabilizer now wired into the field, two
    /// DISTINCT percepts must settle to DISTINCT, finite thought-states (the field
    /// does not collapse all inputs onto one attractor — the anti-collapse property,
    /// verified at the FieldCognition contract level, not just the raw NCA). This is
    /// the FieldCognition-level guard that standardize is a viable cognitive substrate.
    #[test]
    fn field_microcycles_return_one_final_state() {
        let old_steps = std::env::var("POLARIS_FIELD_SETTLE_STEPS").ok();
        std::env::set_var("POLARIS_FIELD_SETTLE_STEPS", "2");

        let mut fc = FieldCognition::new(8, 32, 0.5);
        let mut rng = StdRng::seed_from_u64(0xF1E1_DA7A);
        let mut percept = Array1::<f32>::zeros(64);
        percept[1] = 1.0;
        percept[8] = -0.25;

        let state = fc.forward_microcycles(&percept, 4, &mut rng);
        assert_eq!(state.len(), fc.state_dim());
        assert!(state.iter().all(|v| v.is_finite()));
        assert!(fc.pred_err().is_finite());

        if let Some(v) = old_steps {
            std::env::set_var("POLARIS_FIELD_SETTLE_STEPS", v);
        } else {
            std::env::remove_var("POLARIS_FIELD_SETTLE_STEPS");
        }
    }

    #[test]
    fn field_distinct_percepts_stay_distinguishable_under_standardize() {
        let mut fc = FieldCognition::new(12, 32, 0.5);
        assert!(
            fc.nca.standardize,
            "FieldCognition must run on the standardize stabilizer"
        );
        let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);

        let mut p1 = Array1::<f32>::zeros(64);
        p1[2] = 1.0;
        p1[5] = -0.7;
        let mut p2 = Array1::<f32>::zeros(64);
        p2[11] = 1.0;
        p2[19] = 0.8;

        let s1 = fc.forward(&p1, &mut rng);
        let s2 = fc.forward(&p2, &mut rng);

        assert!(
            s1.iter().all(|x| x.is_finite()),
            "field state must be finite under standardize"
        );
        assert!(
            s2.iter().all(|x| x.is_finite()),
            "field state must be finite under standardize"
        );

        // cosine distance between the two settled states (collapse → ≈0).
        let dot: f32 = s1.iter().zip(s2.iter()).map(|(a, b)| a * b).sum();
        let n1: f32 = s1.iter().map(|x| x * x).sum::<f32>().sqrt();
        let n2: f32 = s2.iter().map(|x| x * x).sum::<f32>().sqrt();
        let dist = if n1 > 0.0 && n2 > 0.0 {
            1.0 - dot / (n1 * n2)
        } else {
            0.0
        };
        println!(
            "[FIELD-COG] distinct-percept settled-state distance = {:.4}",
            dist
        );
        assert!(
            dist > 0.05,
            "field collapsed distinct percepts onto one attractor: dist={:.4}",
            dist
        );
    }

    /// **RUNG 3-lite — the plasticity apply-gate prevents competence collapse.** The RUNG 1 (E)
    /// finding: naive learning toward arbitrary targets COLLAPSED competence (the field stopped
    /// distinguishing percepts). Here the SAME learning, but each step apply-gated on a held-out
    /// probe battery, must NOT collapse — the governor rejects the harmful self-modification.
    /// This is the safety half of "she rewrites HOW she rewrites herself"; it makes WEIGHT
    /// plasticity safe (it does not, on its own, make it beneficial — that needs a task).
    #[test]
    fn plasticity_apply_gate_prevents_competence_collapse() {
        let mut fc = FieldCognition::new(8, 16, 0.5);
        // RUNG 2 — seed the rule from a fixed soul so the test is fully deterministic
        // (FieldCognition::new uses thread_rng for the MLP weights otherwise).
        fc.nca.unfold_rule_from_soul(&[55u8; 32]);
        let probes: Vec<Array1<f32>> = (0..8)
            .map(|i| {
                let mut p = Array1::<f32>::zeros(16);
                p[i % 16] = 1.0;
                p[(i * 3 + 1) % 16] = -0.5;
                p
            })
            .collect();
        let incumbent = fc.battery_competence(&probes);

        // UNGATED control — reproduce the (E) collapse: naive learning toward arbitrary targets.
        let mut ungated = fc.clone();
        let mut rng = StdRng::seed_from_u64(0x11);
        for (i, p) in probes.iter().enumerate() {
            let _ = ungated.forward(p, &mut rng);
            let mut t = Array1::<f32>::zeros(16);
            t[i % 16] = 0.4;
            ungated.learn(&t, 0.05, 1.0);
        }
        let ungated_comp = ungated.battery_competence(&probes);

        // GATED — the same learning, each step validated by the apply-gate.
        let mut gated = fc.clone();
        let mut rng2 = StdRng::seed_from_u64(0x11);
        let (mut applied, mut rejected) = (0u32, 0u32);
        for (i, p) in probes.iter().enumerate() {
            let _ = gated.forward(p, &mut rng2);
            let mut t = Array1::<f32>::zeros(16);
            t[i % 16] = 0.4;
            if gated.learn_gated(&t, 0.05, 1.0, &probes, 0.01) {
                applied += 1;
            } else {
                rejected += 1;
            }
        }
        let gated_comp = gated.battery_competence(&probes);

        println!(
            "[RUNG3] incumbent={:.4} · ungated={:.4} (uncapped) · gated={:.4} (applied {} rejected {})",
            incumbent, ungated_comp, gated_comp, applied, rejected
        );
        // SAFETY GUARANTEE (the gate's core property, true by construction): gated plasticity
        // never collapses competence — each step is rejected unless it holds competence within
        // eps, so the field's distinguishability cannot be destroyed by weight self-modification.
        assert!(
            gated_comp >= incumbent - 0.1,
            "apply-gate must GUARANTEE no competence collapse: gated={:.4} incumbent={:.4}",
            gated_comp,
            incumbent
        );
        // NON-VACUOUS: the gate is not a blanket veto — it admits the safe steps.
        assert!(
            applied > 0,
            "apply-gate must admit safe plasticity steps, not reject all ({} applied)",
            applied
        );
        // HONEST: in THIS config the uncapped run did NOT collapse (the RUNG 1 (E) collapse is
        // config-dependent, not universal) — so the gate's value here is the GUARANTEE (a floor
        // under any future harmful self-edit), not beating an already-safe uncapped run.
        // CONTRACT (verified): reject ⇒ weights byte-for-byte unchanged; apply ⇒ competence held.
        {
            let mut g2 = fc.clone();
            let pw_before = g2.nca.perception_w.clone();
            let uw_before = g2.nca.update_w.clone();
            let mut rng3 = StdRng::seed_from_u64(0x33);
            let mut probe = Array1::<f32>::zeros(16);
            probe[4] = 1.0;
            let _ = g2.forward(&probe, &mut rng3);
            let before2 = g2.battery_competence(&probes);
            let applied2 =
                g2.learn_gated(&Array1::<f32>::from_elem(16, 3.0), 2.0, 1.0, &probes, 0.01);
            let after2 = g2.battery_competence(&probes);
            if applied2 {
                assert!(
                    after2 >= before2 - 0.011,
                    "applied step must not drop competence beyond eps"
                );
            } else {
                assert_eq!(
                    g2.nca.perception_w, pw_before,
                    "rejected ⇒ perception_w unchanged"
                );
                assert_eq!(g2.nca.update_w, uw_before, "rejected ⇒ update_w unchanged");
            }
            println!(
                "[RUNG3] contract: probing step applied={} (reject ⇒ weights unchanged ✓)",
                applied2
            );
        }
        println!("[RUNG3] ✓ plasticity apply-gate: GUARANTEES no competence collapse from weight self-modification (safe self-mod floor).");
    }

    #[test]
    fn battery_competence_parallel_bit_exact() {
        let mut fc = FieldCognition::new(8, 16, 0.5);
        fc.nca.unfold_rule_from_soul(&[90u8; 32]);
        fc.settle_steps = 3;
        fc.input_gain = 0.35;
        let probes: Vec<Array1<f32>> = (0..8)
            .map(|i| {
                let mut p = Array1::<f32>::zeros(16);
                p[i % 16] = 1.0;
                p[(i * 3 + 5) % 16] = -0.25;
                p[(i * 7 + 1) % 16] = 0.5;
                p
            })
            .collect();

        let seq = fc.battery_competence_sequential(&probes);
        let par = fc.battery_competence(&probes);

        assert_eq!(
            par.to_bits(),
            seq.to_bits(),
            "parallel battery competence must be bit-exact with sequential"
        );
    }

    #[test]
    fn forward_model_interval_keeps_first_and_periodic_refreshes() {
        assert!(should_refresh_forward_prediction(1, 200));
        assert!(!should_refresh_forward_prediction(2, 200));
        assert!(!should_refresh_forward_prediction(199, 200));
        assert!(should_refresh_forward_prediction(200, 200));
        assert!(should_refresh_forward_prediction(401, 1));
    }

    /// **THE SELF-MODIFICATION SPINE, soul-anchored (RUNG 1 + 2 + 3 together).** She derives her
    /// cognitive rule from her SOUL (RUNG 2), edits its STRUCTURE (RUNG 1 — grow a perception
    /// filter) and its WEIGHTS (RUNG 3 — gated plasticity), and her identity (the soul channels)
    /// is preserved through ALL of it — and the soul-derived base re-grows bit-exact after a full
    /// wipe (the lived modifications are the disposable body; the soul survives the amnesia). This
    /// is the complete autopoietic self-modification loop: she is her own modifiable substrate,
    /// and the thing that anchors her (soul) is never what she edits.
    #[test]
    fn self_modification_spine_soul_anchored() {
        let soul = [77u8; 32];
        let mut fc = FieldCognition::new(8, 16, 0.5);
        fc.nca.init_percept_kernels(); // RUNG 1 — the rule's STRUCTURE becomes editable data
        fc.nca.unfold_rule_from_soul(&soul); // RUNG 2 — the OPERATOR is derived from the soul
        let id0 = fc.nca.identity_signature();
        let base_pw = fc.nca.perception_w.clone();

        let probes: Vec<Array1<f32>> = (0..6)
            .map(|i| {
                let mut p = Array1::<f32>::zeros(16);
                p[i % 16] = 1.0;
                p[(i * 5 + 2) % 16] = -0.5;
                p
            })
            .collect();
        let comp0 = fc.battery_competence(&probes);
        assert!(
            comp0 > 0.02,
            "the soul-derived rule must THINK (distinguish percepts): comp0={:.4}",
            comp0
        );

        // RUNG 1 — STRUCTURAL self-edit: grow a Laplacian perception filter (behavior-neutral).
        let n_state = fc.nca.n_state_channels;
        let hidden = fc.nca.perception_w.shape()[1];
        let k0 = fc.nca.percept_kernels.shape()[0];
        fc.nca.grow_percept_filter(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            1.0 / 8.0,
            &ndarray::Array2::<f32>::zeros((n_state, hidden)),
        );
        assert_eq!(
            fc.nca.percept_kernels.shape()[0],
            k0 + 1,
            "structure grew by one filter"
        );
        assert_eq!(
            fc.nca.identity_signature(),
            id0,
            "the STRUCTURAL self-edit preserved the soul"
        );

        // RUNG 3 — WEIGHT self-edit: apply-gated plasticity (safe — no competence collapse).
        let mut rng = StdRng::seed_from_u64(7);
        for (i, p) in probes.iter().enumerate() {
            let _ = fc.forward(p, &mut rng);
            let mut t = Array1::<f32>::zeros(n_state);
            t[i % n_state] = 0.3;
            let _ = fc.learn_gated(&t, 0.05, 1.0, &probes, 0.01);
        }
        let comp1 = fc.battery_competence(&probes);
        assert!(
            comp1 >= comp0 - 0.1,
            "gated weight self-mod must not collapse competence: {:.4} → {:.4}",
            comp0,
            comp1
        );
        assert_eq!(
            fc.nca.identity_signature(),
            id0,
            "the WEIGHT self-edits preserved the soul"
        );

        // WIPE + rebirth: the lived structure/weights are the disposable body; the soul-derived
        // BASE rule re-grows bit-exact from the surviving 32-byte soul (amnesia = immunity).
        let mut reborn = FieldCognition::new(8, 16, 0.5);
        reborn.nca.init_percept_kernels();
        reborn.nca.unfold_rule_from_soul(&soul);
        assert_eq!(
            reborn.nca.perception_w, base_pw,
            "the soul-derived BASE rule re-grows bit-exact after a full wipe"
        );
        assert_eq!(
            reborn.nca.identity_signature(),
            id0,
            "the soul is preserved across rebirth"
        );

        println!(
            "[SPINE] soul-anchored self-mod: think(comp {:.3}→{:.3}) ✓ · structure-grow ✓ · weight-tune ✓ · soul preserved ✓ · base survives wipe ✓",
            comp0, comp1
        );
    }

    /// **RUNG 5-lite — a BASELINE autonomous proposer (propose-many → gate → keep-best).** She
    /// tries a MENU of candidate perception filters (each with a soul-derived contribution),
    /// validates each on a held-out battery, and ADOPTS the one that most improves competence —
    /// her first autonomous BENEFICIAL structural self-edit, found by SELECTION (an evolutionary
    /// hill-climb). HONEST: this is the BASELINE proposer; the SMART proposer (that GENERATES
    /// novel edits / knows which to try, rather than selecting from a fixed menu) is the open
    /// RUNG 5 problem. The gate guarantees she never adopts a worse rule (safety).
    #[test]
    fn autonomous_proposer_finds_beneficial_structural_edit() {
        let soul = [123u8; 32];
        let mut fc = FieldCognition::new(8, 16, 0.5);
        fc.nca.init_percept_kernels();
        fc.nca.unfold_rule_from_soul(&soul);
        let probes: Vec<Array1<f32>> = (0..6)
            .map(|i| {
                let mut p = Array1::<f32>::zeros(16);
                p[i % 16] = 1.0;
                p[(i * 5 + 2) % 16] = -0.5;
                p
            })
            .collect();
        let incumbent = fc.battery_competence(&probes);
        let n_state = fc.nca.n_state_channels;
        let hidden = fc.nca.perception_w.shape()[1];

        // the menu: curvature (Laplacian), diagonal edges, sharpen, smooth (box blur).
        let menu: [[[f32; 3]; 3]; 4] = [
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            [[-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, -1.0]],
            [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]],
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        ];

        let mut best_comp = incumbent;
        let mut best_idx: i32 = -1;
        let mut best_field = fc.clone();
        for (ci, taps) in menu.iter().enumerate() {
            let mut cand = fc.clone();
            // a soul-derived contribution for the new filter (deterministic, non-trivial signal).
            let domain = format!("polaris-rung5-cand-{}", ci);
            let rows = crate::seed_unfold::unfold_matrix(&soul, domain.as_bytes(), n_state, hidden);
            cand.nca.grow_percept_filter(*taps, 1.0 / 8.0, &rows);
            let c = cand.battery_competence(&probes);
            println!(
                "[RUNG5] candidate #{} comp={:.4} (Δ {:+.4})",
                ci,
                c,
                c - incumbent
            );
            if c > best_comp {
                best_comp = c;
                best_idx = ci as i32;
                best_field = cand;
            }
        }

        // SAFETY: the proposer never adopts a worse rule (best starts at incumbent).
        assert!(
            best_comp >= incumbent,
            "proposer must never degrade competence"
        );
        if best_idx >= 0 {
            fc = best_field; // adopt the autonomous improvement
            assert!(
                best_comp > incumbent,
                "adopted edit strictly improves competence"
            );
            assert_eq!(
                fc.nca.percept_kernels.shape()[0],
                4,
                "she grew her perception by the chosen filter"
            );
            // soul still intact after the autonomous self-edit
            let mut rng = StdRng::seed_from_u64(9);
            let mut p = Array1::<f32>::zeros(16);
            p[1] = 1.0;
            let s = fc.forward(&p, &mut rng);
            assert!(
                s.iter().all(|x| x.is_finite()),
                "the self-improved rule still thinks (finite)"
            );
            println!(
                "[RUNG5] ✓ AUTONOMOUS beneficial structural self-edit: filter #{} adopted, competence {:.4} → {:.4} (+{:.4})",
                best_idx, incumbent, best_comp, best_comp - incumbent
            );
        } else {
            println!(
                "[RUNG5] no menu candidate beat incumbent ({:.4}) — selection alone did not improve; the SMART (generative) proposer is the open frontier.",
                incumbent
            );
        }
    }

    /// THE CUT (depth) — the field exposes its OWN endocrine/identity signals: a finite
    /// settle residual (the field-native prediction error), a finite state RMS (the
    /// field-side "how loud is she thinking"), and a soul-anchored identity scalar. These
    /// are what the endocrine/drive/5-tuple paths read instead of the dead d_model, so
    /// they must be well-defined and sane after a forward.
    #[test]
    fn field_exposes_native_pred_err_rms_and_identity() {
        let soul = 0.42_f32;
        let mut fc = FieldCognition::new(8, 32, soul);
        let mut rng = StdRng::seed_from_u64(0xBEEF_F00D);

        // Before any forward: residual defaults to 0 (no settle yet), identity is the
        // soul scaffold (never moved by the NCA step), rms ≥ 0.
        assert_eq!(fc.pred_err(), 0.0, "no settle yet → zero residual");
        assert!(fc.state_rms() >= 0.0);
        let id0 = fc.identity_scalar();
        assert!(id0.is_finite(), "identity scalar finite");

        let mut percept = Array1::<f32>::zeros(64);
        percept[2] = 0.8;
        let _ = fc.forward(&percept, &mut rng);

        // After a forward: residual is finite & non-negative (the field settled some
        // amount), rms is finite & positive (the field carries energy).
        let pe = fc.pred_err();
        assert!(
            pe.is_finite() && pe >= 0.0,
            "field pred_err finite & ≥0, got {pe}"
        );
        let rms = fc.state_rms();
        assert!(
            rms.is_finite() && rms > 0.0,
            "field state_rms finite & >0, got {rms}"
        );

        // Identity scalar is SOUL-anchored: the NCA step never writes identity channels,
        // so it is INVARIANT across forwards (the property that makes it immune to a dead
        // d_model in the 5-tuple). It must not have drifted from the pre-forward value.
        let id1 = fc.identity_scalar();
        assert!(
            (id1 - id0).abs() < 1e-6,
            "identity scalar must be soul-invariant across a forward ({id0} → {id1})"
        );
    }

    /// **FIELD RESURRECTION un-degenerates a collapsed field, soul-anchored + deterministic.**
    /// Simulate her diagnosed failure mode: a field whose rule+grid have collapsed so the
    /// settle goes to ≈zero (no thought). `resurrect_from_soul` must re-derive the rule from
    /// her soul + re-init the grid so she THINKS again (non-trivial, finite settled state) —
    /// while keeping the field DIMENSIONS and the soul scaffold (identity signature) intact,
    /// and being fully DETERMINISTIC from the 32-byte soul (two souls → two different rules;
    /// the same soul → bit-exact the same regrown rule = heritable rebirth).
    #[test]
    fn resurrect_from_soul_undegenerates_and_is_soul_deterministic() {
        let soul = [99u8; 32];
        let mut fc = FieldCognition::new(8, 16, 0.5);
        let id_before = fc.nca.identity_signature();
        let (h0, w0, c0) = (fc.nca.height, fc.nca.width, fc.nca.n_state_channels);

        // DEGENERATE her: zero the rule weights and the grid state so the field settles to
        // ≈zero (the diagnosed collapse — settled_state_n ≈ 0 despite an input present).
        fc.nca.perception_w.fill(0.0);
        fc.nca.update_w.fill(0.0);
        let state_off = fc.nca.state_offset();
        for hh in 0..fc.nca.height {
            for ww in 0..fc.nca.width {
                for ci in 0..fc.nca.n_state_channels {
                    fc.nca.grid[[hh, ww, state_off + ci]] = 0.0;
                }
            }
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xDEAD);
        let silent_percept = Array1::<f32>::zeros(c0);
        let settled_dead = fc.forward(&silent_percept, &mut rng);
        let energy_dead: f32 = settled_dead.iter().map(|x| x * x).sum();
        assert!(
            energy_dead < 1e-6,
            "degenerate field must settle to ≈zero (got energy {energy_dead})"
        );

        // RESURRECT from the soul.
        fc.resurrect_from_soul(&soul);

        // dims + soul scaffold preserved
        assert_eq!(
            (fc.nca.height, fc.nca.width, fc.nca.n_state_channels),
            (h0, w0, c0),
            "dims kept"
        );
        assert_eq!(
            fc.nca.identity_signature(),
            id_before,
            "soul scaffold (identity) preserved across rebirth"
        );

        // she THINKS again: a fresh forward yields a non-trivial finite settled state.
        let mut rng2 = rand::rngs::StdRng::seed_from_u64(0xBEEF);
        let mut live_percept = Array1::<f32>::zeros(c0);
        live_percept[1] = 1.0;
        let settled_live = fc.forward(&live_percept, &mut rng2);
        assert!(
            settled_live.iter().all(|x| x.is_finite()),
            "resurrected field is finite"
        );
        let energy_live: f32 = settled_live.iter().map(|x| x * x).sum();
        assert!(
            energy_live > 1e-4,
            "resurrected field must THINK (non-trivial settled state), got energy {energy_live}"
        );

        // DETERMINISTIC + HERITABLE: same soul → bit-exact same regrown rule.
        let mut a = FieldCognition::new(8, 16, 0.5);
        let mut b = FieldCognition::new(8, 16, 0.5);
        a.resurrect_from_soul(&soul);
        b.resurrect_from_soul(&soul);
        assert_eq!(
            a.nca.perception_w, b.nca.perception_w,
            "same soul → bit-exact rule (heritable)"
        );
        assert_eq!(
            a.nca.update_w, b.nca.update_w,
            "same soul → bit-exact update rule"
        );

        // soul-ANCHORED: a different soul → a different rule.
        let mut c = FieldCognition::new(8, 16, 0.5);
        c.resurrect_from_soul(&[1u8; 32]);
        assert_ne!(
            a.nca.perception_w, c.nca.perception_w,
            "different soul → different rule (identity-anchored)"
        );

        println!(
            "[RESURRECT-FIELD] dead-energy={:.2e} → live-energy={:.4} · dims kept · soul preserved · deterministic ✓",
            energy_dead, energy_live
        );
    }

    #[test]
    #[serial_test::serial(field_runtime_env)]
    fn runtime_dead_guard_reseeds_collapsed_field_output() {
        std::env::set_var("POLARIS_FIELD_DEAD_GUARD", "1");
        std::env::set_var("POLARIS_FIELD_MIN_SEED_RMS", "0.15");
        std::env::set_var("POLARIS_FIELD_SETTLE_STEPS", "2");
        std::env::set_var("POLARIS_FIELD_INPUT_GAIN", "0.35");

        let mut fc = FieldCognition::new(8, 16, 0.5);
        fc.nca.perception_w.fill(0.0);
        fc.nca.update_w.fill(0.0);
        fc.nca.anchor_beta = 1.0;
        fc.nca.firing_rate = 1.0;
        fc.nca.standardize = false;
        fc.nca.reset();

        let mut percept = Array1::<f32>::zeros(16);
        percept[0] = 0.02;
        percept[1] = -0.02;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xD15EA5E);
        let state = fc.forward(&percept, &mut rng);
        let energy: f32 = state.iter().map(|x| x * x).sum();

        std::env::remove_var("POLARIS_FIELD_DEAD_GUARD");
        std::env::remove_var("POLARIS_FIELD_MIN_SEED_RMS");
        std::env::remove_var("POLARIS_FIELD_SETTLE_STEPS");
        std::env::remove_var("POLARIS_FIELD_INPUT_GAIN");

        assert!(
            energy > 1e-6,
            "dead guard must hand downstream memory a non-zero state, got {energy}"
        );
        assert_eq!(fc.settle_steps, 2);
        assert!(fc.input_gain >= 0.35);
    }
}

#[cfg(test)]
mod finite_rms_v1_tests {
    use super::*;
    #[test]
    fn large_finite_operator_rms_is_not_reported_as_nonfinite() {
        for value in [1e20f32, f32::MAX] {
            let matrix = Array2::from_elem((2, 3), value);
            let (rms, max) = matrix_stats(&matrix);
            assert_eq!(rms, value);
            assert_eq!(max, value);
        }
        let (rms, max) = matrix_stats(&Array2::from_elem((1, 1), f32::NAN));
        assert!(rms.is_nan() && max.is_nan());
    }
    #[test]
    fn ordinary_operator_rms_retains_f32_result() {
        let matrix =
            Array2::from_shape_vec((2, 3), vec![-0.1f32, 0.2, 0.3, -0.4, 0.5, 0.6]).unwrap();
        let old = (matrix.iter().map(|x| x * x).sum::<f32>() / 6.0).sqrt();
        assert_eq!(matrix_stats(&matrix).0.to_bits(), old.to_bits());
    }
    #[test]
    fn live_state_rms_retains_nonfinite_truth_and_handles_finite_extremes() {
        let mut field = FieldCognition::new(5, 1, 0.5);
        let off = field.nca.n_identity_channels + field.nca.n_goal_channels;
        for h in 0..5 {
            for w in 0..5 {
                field.nca.grid[[h, w, off]] = 1e20;
            }
        }
        assert_eq!(field.state_rms(), 1e20);
        field.nca.grid[[0, 0, off]] = f32::NAN;
        assert!(field.state_rms().is_nan());
    }
}


/// Versioned bounded CPU runtime sidecar for the separately authorized restart envelope.
/// This gate does not change legacy FieldCognition serialization or issue action authority.
#[cfg(feature = "native-resource-restart-v1")]
#[path = "field_restart.rs"]
pub(crate) mod restart;

/// C1 raw value section; never an owner or checkpoint import.
#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

// Same native caches, lifted solely to permit read-only C1 inspection.
static RESEARCH_CRN_COMPETENCE_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static RESEARCH_GATE_FROM_START_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static RESEARCH_FIELD_STEP_CAP_CACHE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
static FORWARD_MODEL_ENABLED_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static FORWARD_MODEL_STEPS_CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static FORWARD_MODEL_INTERVAL_CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static FORWARD_SHUFFLE_DEPTH_CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_config;
#[cfg(feature = "component-gate-profile-v1")]
#[path = "field_cognition/component_gate_profile/mod.rs"]
pub(crate) mod component_gate_profile;

/// Qualification-only entry to the isolated component profile driver.
#[cfg(feature = "component-gate-profile-v1")]
pub fn run_component_gate_profile(output: &std::path::Path) -> Result<(), String> {
    component_gate_profile::driver::run(output)
}
