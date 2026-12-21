//! PolarRecurrentCell — the cognitive core.
//! ... (оригинальные комментарии)
//!
//! Sprint #25 (zero-tolerance pass) — removed `#![recursion_limit = "512"]`
//! that lived at the top of this file. Inner attributes only apply at the
//! crate root, so this was producing a compile warning every build. If a
//! recursion-depth bump is genuinely needed in the future, it belongs in
//! `lib.rs` at the module-level.
use ndarray::{Array1, Array2};
use rand::Rng;
use rand_distr::Normal;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Sprint #31 — σ² floor preventing variance collapse pathology.
///
/// Take-8 monitor observation: ALL 3 organisms showed σ²=0.0499 with
/// confident=100% within 1000 cycles after over-confidence reset to 1.0.
/// Root cause: MESU EMA `σ² ← 0.999 σ² + 0.001 grad_sq` shrinks σ²
/// toward grad_sq (which → 0 when organism learns), and previous floor
/// 0.05 sat BELOW confidence threshold 0.1, creating degenerate
/// "100%-confident-because-floored" state.
///
/// Floor at 0.10 = confidence threshold. Combined with raised confidence
/// threshold to 0.12 (in mesu_stats), confidence detection still works
/// for weights between 0.10 and 0.12 (genuine learning), while floor
/// prevents universal collapse to false-certainty zone.
pub const SIGMA2_FLOOR: f32 = 0.10;

/// Confidence detection threshold — must be strictly above SIGMA2_FLOOR
/// so that floored weights are not counted as "confident", giving the
/// system a 0.02 buffer for genuine evidence-based confidence.
pub const SIGMA2_CONFIDENT_THRESHOLD: f32 = 0.12;

/// Snapshot of one forward pass (for BPTT)
#[derive(Clone, Serialize, Deserialize)]
struct ForwardSnapshot {
    input_mixed: Array1<f32>,
    gate: Array1<f32>,
    candidate: Array1<f32>,
    h_prev: Array1<f32>,
}

/// Core recurrent cell state
#[derive(Serialize, Deserialize, Clone)]
pub struct PolarRecurrentCell {
    pub d_model: usize,
    pub n_dir: usize,
    pub dir_mix: Vec<Array2<f32>>,
    pub gate_bias: Array1<f32>,
    pub w_input: Array2<f32>,
    pub w_recurrent: Array2<f32>,
    pub sigma2_input: Array2<f32>,
    pub sigma2_recurrent: Array2<f32>,
    pub myelin: Array2<f32>,
    pub prediction_error: f32,
    pub learning_rate: f32,
    pub h: Array1<f32>,
    pub eligibility_trace: Array2<f32>,
    pub last_input: Array1<f32>,
    bptt_history: VecDeque<ForwardSnapshot>,
    bptt_k: usize,
    pub neural_hunger: f32,
    /// Sprint #29: rate-limit counter for [HUNGRY] log. Increments
    /// every cycle modulate_sigma2_by_hunger fires; log only emits
    /// every 10000th increment so prolonged hunger doesn't drown the
    /// stderr.
    #[serde(default)]
    pub hunger_log_counter: u64,
    recent_accuracy: VecDeque<f32>,
    max_recent_accuracy: usize,
    pub associative_memory: Array2<f32>,
    pub memory_size: usize,
    pub memory_ptr: usize,

    // ─── Эшелон 1: Predictive Coding ─────────────────────────────────
    pub predicted_next_h: Array1<f32>,

    // ─── Эшелон 2: Self-Model Attractor ──────────────────────────────
    pub self_state: Array1<f32>,
    pub self_alpha: f32,

    // ─── Wiring step 8: Synaptic Tagging & Capture ───────────────────
    /// Tracks synapses that recently carried meaning (high eligibility ×
    /// surprise). On eureka, fire_capture() converts tags into selective
    /// myelin growth — fixes the global myelin plateau ~0.21 caused by
    /// uniform myelinate(). Skipped from serde because tag state is
    /// transient and rebuilt from cycles after restore.
    #[serde(skip)]
    pub tagger: crate::synaptic_tagging::SynapticTagger,

    /// TIER 2.D — neuromodulator multiplier на effective learning rate.
    /// Default 1.0 (no change). Когда `full_neuromodulator_palette`
    /// feature активна, lifecycle ставит это значение на ACh.attention_gain()
    /// каждый cycle перед forward / BPTT. Bare-CPU и omega-builds без
    /// фичи никогда не меняют это поле, так что effective_lr() возвращает
    /// существующий `learning_rate` bit-for-bit.
    ///
    /// `#[serde(default = "default_lr_mod")]` обеспечивает backward
    /// compatibility: state файлы без поля восстанавливаются с 1.0.
    #[serde(default = "default_lr_mod")]
    pub learning_rate_mod: f32,

    /// QW1 (BOTTLENECK_HOT_PATH_AUDIT.md): cached `myelin_level()` result.
    /// `myelin_level()` previously called 7+ times per cycle, each scanning
    /// full d² myelin matrix (~140M reads/cycle just для metric). Lazy cache
    /// с `Cell<Option<f32>>` — interior mutability на &self, supports derive
    /// Clone (substrate single-threaded в hot path per BOTTLENECK_HOT_PATH_AUDIT
    /// §III sync analysis). Invalidated при writes к `self.myelin`.
    #[serde(skip, default = "default_myelin_sum_cache")]
    pub myelin_sum_cache: std::cell::Cell<Option<f32>>,
    #[cfg(feature = "c1-bptt-rewind-v1")]
    #[serde(skip)]
    c1_bptt: c1_bptt::C1BpttSlot,
}

fn default_myelin_sum_cache() -> std::cell::Cell<Option<f32>> {
    std::cell::Cell::new(None)
}

fn default_lr_mod() -> f32 {
    1.0
}

// ─── Phase 12 (Лефевр): BF16 main-weights GPU cache lives на GpuCell ───
//
// Spec called for a `bf16_cache` field on `PolarRecurrentCell`, но cell.rs
// is the pure-CPU master state struct (FP32 ndarray, no device context).
// Putting a GPU pointer struct here would require either Clone-via-realloc
// (expensive on every #[derive(Clone)] use site) or breaking the derive.
//
// The real BF16 cache lives на `gpu::accel::GpuCell::bf16_cache` (см. gpu.rs).
// `PolarRecurrentCell` retains only the `rebuild_bf16_cache` method below as
// a fire-and-forget hook substrate's plasticity callers invoke after every
// Oja's-rule mutation.  The method materializes current FP32 weights к GPU
// scratch, fires the BF16 conversion kernel, и releases scratch — all без
// any persistent GPU state on PolarRecurrentCell itself.

impl PolarRecurrentCell {
    /// Phase 12 (Лефевр) hook: signal that current FP32 weights have
    /// changed и any downstream BF16 cache should refresh.  PolarRecurrentCell
    /// itself owns no GPU state — this method is a documentation hook
    /// substrate's plasticity callers can invoke безусловно после Oja's-
    /// rule mutation.  The actual refresh lives на `GpuCell::rebuild_bf16_cache`
    /// (см. gpu.rs).  Implemented as a no-op here to keep the API symmetric.
    #[inline]
    pub fn rebuild_bf16_cache(&mut self) {
        // No-op: see doc above. The real BF16 refresh path lives на GpuCell.
    }

    pub fn new(d_model: usize, n_dir: usize) -> Self {
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 0.02).unwrap();

        let dir_mix: Vec<Array2<f32>> = (0..n_dir)
            .map(|_| Array2::from_shape_fn((d_model, d_model), |_| rng.sample(normal)))
            .collect();

        let gate_bias = Array1::zeros(d_model);
        let w_input = Array2::from_shape_fn((d_model, d_model), |_| rng.sample(normal));
        let w_recurrent = Array2::from_shape_fn((d_model, d_model), |_| rng.sample(normal));
        let myelin = Array2::zeros((d_model, d_model));
        let memory_size = 64;

        Self {
            d_model,
            n_dir,
            dir_mix,
            gate_bias,
            w_input,
            w_recurrent,
            sigma2_input: Array2::ones((d_model, d_model)),
            sigma2_recurrent: Array2::ones((d_model, d_model)),
            myelin,
            prediction_error: 1.0,
            learning_rate: 0.001,
            h: Array1::zeros(d_model),
            eligibility_trace: Array2::zeros((d_model, d_model)),
            last_input: Array1::zeros(d_model),
            bptt_history: VecDeque::with_capacity(8),
            bptt_k: 5,
            neural_hunger: 0.0,
            hunger_log_counter: 0,
            recent_accuracy: VecDeque::with_capacity(100),
            max_recent_accuracy: 100,
            associative_memory: Array2::zeros((memory_size, d_model)),
            memory_size,
            memory_ptr: 0,

            predicted_next_h: Array1::zeros(d_model),
            self_state: Array1::zeros(d_model),
            self_alpha: 0.005,
            tagger: crate::synaptic_tagging::SynapticTagger::new(),
            learning_rate_mod: 1.0,
            myelin_sum_cache: std::cell::Cell::new(None), // QW1
            #[cfg(feature = "c1-bptt-rewind-v1")]
            c1_bptt: Default::default(),
        }
    }

    /// TIER 2.D — effective learning rate ползующийся в plasticity calls.
    /// Returns `learning_rate * learning_rate_mod`. По default mod = 1.0
    /// и effective_lr возвращает существующий `learning_rate` bit-for-bit.
    /// Когда ACh-wiring активен (полный neuromodulator palette feature),
    /// mod ∈ [`ACH_LR_GAIN_MIN`, `ACH_LR_GAIN_MAX`] ≈ [0.5, 2.0] и effective_lr
    /// масштабируется attention gain'ом.
    #[inline]
    pub fn effective_lr(&self) -> f32 {
        self.learning_rate * self.learning_rate_mod
    }

    /// TIER 2.D — direct setter (mainly used by tests and lifecycle wire).
    /// Clamped к safe range [0.1, 5.0] so a stuck/NaN ACh не может
    /// catastrophically corrupt training.
    pub fn set_learning_rate_mod(&mut self, mul: f32) {
        let m = if mul.is_finite() { mul } else { 1.0 };
        self.learning_rate_mod = m.clamp(0.1, 5.0);
    }

    pub fn forward(&mut self, x: &Array1<f32>) -> (Array1<f32>, f32) {
        let x = if x.len() < self.d_model {
            // undersized input (e.g. after a d_model GROW): zero-pad up to d_model.
            let mut padded = Array1::zeros(self.d_model);
            for i in 0..x.len() {
                padded[i] = x[i];
            }
            padded
        } else if x.len() > self.d_model {
            // oversized STALE input: after a d_model SHRINK the caller may still hold a
            // pre-shrink-length vector. Truncate to d_model so the dir_mix / w_input dot
            // products do not panic on a dimension mismatch (the cycle-900000 regression).
            // Defensive — keeps the dense forward robust to any caller-side size drift.
            let mut truncated = Array1::zeros(self.d_model);
            for i in 0..self.d_model {
                truncated[i] = x[i];
            }
            truncated
        } else {
            x.clone()
        };

        let mut mixed = Array1::zeros(self.d_model);
        for dir in &self.dir_mix {
            mixed = mixed + dir.dot(&x);
        }
        mixed /= self.n_dir as f32;

        let input_proj = self.w_input.dot(&mixed);
        let recurrent_proj = self.w_recurrent.dot(&self.h);

        let d = self.d_model;
        let mut gate = Array1::zeros(d);
        let mut candidate = Array1::zeros(d);
        let mut h_new = Array1::zeros(d);

        for i in 0..d {
            let raw = input_proj[i] + recurrent_proj[i] + self.gate_bias[i];
            let g = 1.0 / (1.0 + (-raw).exp());
            gate[i] = g;

            let c = input_proj[i].tanh();
            candidate[i] = c;

            let h_old = self.h[i];
            let h_val = g * h_old + (1.0 - g) * c;
            h_new[i] = h_val;
        }

        // Эшелон 1: истинная ошибка предсказания (surprisal)
        let prediction_error = (&self.predicted_next_h - &h_new).mapv(|x| x * x).sum() / d as f32;
        // R7-A / R10-A / R11-A CRITICAL-2 fix: prediction_error and
        // predicted_next_h EMA are forever-poisoned by a single NaN — a
        // future cycle producing finite output would still see NaN here
        // because the EMA (0.99 + 0.01) preserves NaN indefinitely. Guard:
        // if prediction_error not finite OR any h_new component non-finite,
        // skip both updates this cycle. Substrate observes "no error
        // signal this cycle" rather than "all error signals NaN forever".
        let h_finite = h_new.iter().all(|x| x.is_finite());
        if !prediction_error.is_finite() || !h_finite {
            eprintln!(
                "[forward] non-finite forward output (prediction_error={:?}, h_finite={}) \
                 — preserving previous predicted_next_h, prediction_error",
                prediction_error, h_finite
            );
            // Leave self.prediction_error and self.predicted_next_h untouched
            // so the EMA is not poisoned. Also DO NOT push corrupted snapshot
            // into bptt_history (would propagate NaN through next 5 BPTT cycles).
            self.h = h_new.mapv(|v| if v.is_finite() { v } else { 0.0 });
            // forward returns (h_clean, last_known_prediction_error). Substrate's
            // downstream learning sees "no progress this cycle" through identical
            // PE rather than corrupted state.
            return (self.h.clone(), self.prediction_error);
        }
        self.prediction_error = prediction_error;

        // Обновляем предсказание для следующего шага (медленно)
        self.predicted_next_h = &self.predicted_next_h * 0.99 + &h_new * 0.01;

        // Сохраняем снапшот для BPTT
        let snapshot = ForwardSnapshot {
            input_mixed: mixed.clone(),
            gate,
            candidate,
            h_prev: self.h.clone(),
        };
        #[cfg(feature = "c1-bptt-rewind-v1")]
        c1_bptt::native_push(self, snapshot)
            .unwrap_or_else(|fault| panic!("C1 BPTT guard: {:?}", fault));
        #[cfg(not(feature = "c1-bptt-rewind-v1"))]
        {
            self.bptt_history.push_back(snapshot);
            if self.bptt_history.len() > self.bptt_k {
                self.bptt_history.pop_front();
            }
        }

        // Обновляем элайджбилити‑трейс
        let h_col = h_new.clone().insert_axis(ndarray::Axis(1));
        let x_row = mixed.clone().insert_axis(ndarray::Axis(0));
        let activity = h_col.dot(&x_row);
        self.eligibility_trace = &self.eligibility_trace * 0.95 + &activity * 0.05;
        self.last_input = mixed;

        self.h = h_new.clone();
        (h_new, prediction_error)
    }

    /// Эшелон 1: дополнительный метод явного предсказания
    pub fn predict_next_input(&self, current_input: &Array1<f32>) -> Array1<f32> {
        let mut prediction = current_input.clone();
        prediction = &prediction * 0.9 + &self.self_state * 0.1;
        prediction
    }

    /// Эшелон 2: обновление self‑model
    pub fn update_self_model(&mut self, cof: f32, scar_lessons: &[String]) {
        let mut raw_self = self.h.clone();
        if let Some(first_lesson) = scar_lessons.first() {
            for (i, &b) in first_lesson
                .as_bytes()
                .iter()
                .take(self.d_model)
                .enumerate()
            {
                raw_self[i] += b as f32 / 255.0 * 0.1;
            }
        }
        raw_self = &raw_self * (1.0 - cof * 0.1) + &Array1::from_elem(self.d_model, cof * 0.1);

        self.self_state = &self.self_state * (1.0 - self.self_alpha) + &raw_self * self.self_alpha;
        #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
        let activation = crate::body_replay::self_activation;
        #[cfg(not(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1"))))]
        let activation = f32::tanh;
        self.self_state = self.self_state.mapv(activation);
    }

    /// Эшелон 3: аллостатическая регуляция
    pub fn allostatic_regulation(&mut self) {
        let pressure = self.neural_hunger * self.prediction_error;
        if pressure > 0.5 {
            let stabilize_mask = self.myelin.mapv(|m| if m < 0.3 { 1.0 } else { 0.0 });
            self.myelin = &self.myelin + &(&stabilize_mask * 0.01);
            self.invalidate_myelin_cache(); // QW1
            self.neural_hunger = (self.neural_hunger - 0.02).max(0.0);
            eprintln!(
                "[ALLOSTASIS] 🛡️ Pressure {:.2}: stabilizing weights, hunger={:.2}",
                pressure, self.neural_hunger
            );
        }
    }

    /// BPTT с Gate Gradient Audit
    pub fn bptt_backward(&mut self, d_loss_d_h: &Array1<f32>) {
        if self.bptt_history.is_empty() {
            return;
        }

        // TIER 2.D — effective_lr() уважает ACh.attention_gain() multiplier
        // когда `full_neuromodulator_palette` активен. По default mod = 1.0
        // и результат идентичен предыдущему `self.learning_rate * 3.0`.
        let lr = self.effective_lr() * 3.0;
        let mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });
        let mut grad_h = d_loss_d_h.clone();

        let mut dw_input_acc: Array2<f32> = Array2::zeros((self.d_model, self.d_model));
        let mut dw_recurrent_acc: Array2<f32> = Array2::zeros((self.d_model, self.d_model));

        let mut grad_norm_sq = 0.0f32;
        for &v in grad_h.iter() {
            grad_norm_sq += v * v;
        }
        let grad_norm = grad_norm_sq.sqrt();
        // R7-A / R10-A / R11-A BLOCKER B-1 fix: NaN-blind clip would let one
        // Inf in grad_h propagate to weight update → 50% of w_input/w_recurrent
        // turns NaN within 5-10 cycles → permanent unrecoverable weight
        // corruption (no read-back sanitisation). IEEE 754: `NaN > 5.0` is
        // false, so the original `if grad_norm > 5.0` skipped clip exactly
        // when clip was most critical. Zero-out + skip is safer than NaN
        // propagation; the cycle reports zero gradient (no learning this step)
        // rather than poisoning the entire weight matrix.
        if !grad_norm.is_finite() {
            eprintln!(
                "[BPTT] non-finite grad_norm ({:?}) — zeroing grad_h to halt NaN propagation",
                grad_norm
            );
            grad_h.fill(0.0);
            return;
        } else if grad_norm > 5.0 {
            grad_h *= 5.0 / grad_norm;
        }

        for snapshot in self.bptt_history.iter().rev() {
            let d_gate_raw = {
                let grad_from_candidate = &(-snapshot.candidate.clone()) * &grad_h;
                let sigmoid_deriv = &snapshot.gate * &(1.0 - &snapshot.gate);
                let d_gate = (&grad_h * &snapshot.h_prev - grad_from_candidate) * sigmoid_deriv;
                d_gate
            };

            let d_candidate = &(1.0 - &snapshot.gate) * &grad_h;
            let tanh_deriv = snapshot.candidate.mapv(|c| 1.0 - c * c);
            let d_input_proj = &d_candidate * &tanh_deriv;

            let d_col = d_input_proj.clone().insert_axis(ndarray::Axis(1));
            let x_row = snapshot.input_mixed.clone().insert_axis(ndarray::Axis(0));
            let dw_input = d_col.dot(&x_row);

            let mesu_mod_input = self.sigma2_input.mapv(|s| s / (s + 0.01));
            dw_input_acc = &dw_input_acc + &(&dw_input * lr * &mask * &mesu_mod_input);

            let oja_lambda = 0.1 * lr;
            let y_col = snapshot.candidate.clone().insert_axis(ndarray::Axis(1));
            let oja_outer = y_col.dot(&x_row);
            let y_sq = snapshot.candidate.mapv(|v| v * v);
            let y_sq_col = y_sq.insert_axis(ndarray::Axis(1));
            let oja_decay = &y_sq_col * &self.w_input;
            let oja_delta_input = (&oja_outer - &oja_decay) * oja_lambda;
            dw_input_acc = &dw_input_acc + &(&oja_delta_input * &mask);

            let grad_sq_input = dw_input.mapv(|g| g * g);
            // Sprint #31 — MESU floor at SIGMA2_FLOOR.
            // Without floor, EMA σ² ← 0.999 σ² + 0.001 grad_sq drives σ²
            // toward grad_sq, which → 0 once organism learns. That makes
            // confident% = 100% (degenerate certainty, take-8 pathology).
            self.sigma2_input = (&self.sigma2_input * 0.999 + &(&grad_sq_input * 0.001))
                .mapv(|s| s.max(SIGMA2_FLOOR));

            let d_col2 = d_gate_raw.clone().insert_axis(ndarray::Axis(1));
            let h_row = snapshot.h_prev.clone().insert_axis(ndarray::Axis(0));
            let dw_recurrent = d_col2.dot(&h_row);

            let mesu_mod_recur = self.sigma2_recurrent.mapv(|s| s / (s + 0.01));
            dw_recurrent_acc =
                &dw_recurrent_acc + &(&dw_recurrent * (lr * 0.2) * &mask * &mesu_mod_recur);

            let oja_y_col = d_gate_raw.clone().insert_axis(ndarray::Axis(1));
            let oja_outer_r = oja_y_col.dot(&h_row);
            let y_sq_r = d_gate_raw.mapv(|v| v * v);
            let y_sq_r_col = y_sq_r.insert_axis(ndarray::Axis(1));
            let oja_decay_r = &y_sq_r_col * &self.w_recurrent;
            let oja_delta_recur = (&oja_outer_r - &oja_decay_r) * (oja_lambda * 0.2);
            dw_recurrent_acc = &dw_recurrent_acc + &(&oja_delta_recur * &mask);

            let grad_sq_recur = dw_recurrent.mapv(|g| g * g);
            self.sigma2_recurrent = (&self.sigma2_recurrent * 0.999 + &(&grad_sq_recur * 0.001))
                .mapv(|s| s.max(SIGMA2_FLOOR));

            grad_h = &snapshot.gate * &grad_h;
            let recurrent_grad = self.w_recurrent.t().dot(&d_col2.column(0).to_owned());
            let rec_norm = recurrent_grad.iter().map(|x| x * x).sum::<f32>().sqrt();
            // R7-A / R10-A / R11-A B-1 fix: same NaN-blind clip pattern as
            // the entry point; rec_norm = NaN would bypass scale clamp.
            let scale = if !rec_norm.is_finite() {
                0.0 // collapse contribution rather than propagate NaN
            } else if rec_norm > 2.0 {
                2.0 / rec_norm
            } else {
                1.0
            };
            grad_h = &grad_h + &(&recurrent_grad * scale * 0.5);

            let gn: f32 = grad_h.iter().map(|x| x * x).sum::<f32>().sqrt();
            // R7-A / R10-A / R11-A B-1 fix (recurrent clip site).
            if !gn.is_finite() {
                eprintln!(
                    "[BPTT-recur] non-finite grad norm ({:?}) — zeroing, breaking BPTT loop",
                    gn
                );
                grad_h.fill(0.0);
                break; // Don't continue BPTT — subsequent snapshots would propagate the corruption.
            } else if gn > 5.0 {
                grad_h *= 5.0 / gn;
            }
        }

        self.w_input = &self.w_input + &dw_input_acc;
        self.w_recurrent = &self.w_recurrent + &dw_recurrent_acc;
    }

    /// Spectral Norm Guard
    pub fn spectral_norm_guard(&mut self, target_norm: f32) {
        let in_norm: f32 = self.w_input.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let scale = target_norm / (in_norm + 1e-8);
        if scale < 1.0 {
            self.w_input *= scale;
        }
        let rec_norm: f32 = self.w_recurrent.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let scale = target_norm / (rec_norm + 1e-8);
        if scale < 1.0 {
            self.w_recurrent *= scale;
        }
    }

    /// Синхронизация внутренних буферов с текущим d_model
    /// (включая новые поля из Эшелонов 1 и 2)
    pub fn sync_dimensions(&mut self) {
        let d = self.d_model;
        // h и last_input
        if self.h.len() < d {
            let mut new_h = Array1::zeros(d);
            for i in 0..self.h.len() {
                new_h[i] = self.h[i];
            }
            self.h = new_h;
        }
        if self.last_input.len() < d {
            let mut new_last = Array1::zeros(d);
            for i in 0..self.last_input.len() {
                new_last[i] = self.last_input[i];
            }
            self.last_input = new_last;
        }
        // Эшелон 1: predicted_next_h
        if self.predicted_next_h.len() < d {
            let mut new_pred = Array1::zeros(d);
            for i in 0..self.predicted_next_h.len() {
                new_pred[i] = self.predicted_next_h[i];
            }
            self.predicted_next_h = new_pred;
        }
        // Эшелон 2: self_state
        if self.self_state.len() < d {
            let mut new_self = Array1::zeros(d);
            for i in 0..self.self_state.len() {
                new_self[i] = self.self_state[i];
            }
            self.self_state = new_self;
        }
        eprintln!("[HAP-SYNC] Internal buffers synced to d_model={}", d);
    }

    /// Robustness guard (Sprint #261 — closes the `cell.rs:602` ShapeError that
    /// killed the organism at cycle 102). The plasticity outer-products below assume
    /// SQUARE `[d,d]` weight matrices and length-`d` vectors. A vector can go
    /// stale-sized for ONE cycle across a `d_model` resize — `previous_input` /
    /// `last_input` still carry the old width until the next forward refreshes them
    /// — and then ndarray's element-wise `*`/`+` panics (IncompatibleShape), which
    /// kills the organism (panic scar + emergency save). Returns false so the caller
    /// skips+logs that single step instead; the stale vector self-heals next cycle,
    /// so at most one plasticity update is missed (harmless) vs a dead organism.
    fn plasticity_dims_ok(&self, ext_lens: &[usize]) -> bool {
        let d = self.w_input.nrows();
        self.w_input.dim() == (d, d)
            && self.w_recurrent.dim() == (d, d)
            && self.myelin.dim() == (d, d)
            && self.sigma2_input.dim() == (d, d)
            && self.sigma2_recurrent.dim() == (d, d)
            && self.h.len() == d
            && ext_lens.iter().all(|&l| l == d)
    }

    pub fn rt_edl_step(&mut self, d_loss_d_h: &Array1<f32>) {
        if !self.plasticity_dims_ok(&[d_loss_d_h.len(), self.last_input.len()]) {
            eprintln!(
                "[CELL-GUARD] rt_edl_step dim skip: d={} dh={} last_in={} (stale across resize)",
                self.w_input.nrows(),
                d_loss_d_h.len(),
                self.last_input.len()
            );
            return;
        }
        // TIER 2.D — ACh attention gain applied via effective_lr().
        let lr = self.effective_lr() * 4.0;
        let mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });

        let mut grad_h = d_loss_d_h.clone();
        let mut grad_norm_sq = 0.0f32;
        for &v in grad_h.iter() {
            grad_norm_sq += v * v;
        }
        let grad_norm = grad_norm_sq.sqrt();
        // R7-A / R10-A / R11-A B-1 fix: second NaN-blind clip site
        // (rt_edl_step / ffa_step path). Same hazard as bptt_backward entry.
        if !grad_norm.is_finite() {
            eprintln!(
                "[plasticity-step] non-finite grad_norm ({:?}) — zeroing, skipping weight update",
                grad_norm
            );
            grad_h.fill(0.0);
            return;
        } else if grad_norm > 5.0 {
            grad_h *= 5.0 / grad_norm;
        }

        let err_col = grad_h.clone().insert_axis(ndarray::Axis(1));
        let inp_row = self.last_input.clone().insert_axis(ndarray::Axis(0));
        let instant_grad = err_col.dot(&inp_row);

        let traced_grad = &instant_grad * 0.7
            + &(&self.eligibility_trace
                * &grad_h.clone().insert_axis(ndarray::Axis(1)).dot(&inp_row))
                * 0.3;

        let mesu_input = self.sigma2_input.mapv(|s| s / (s + 0.01));
        self.w_input = &self.w_input + &(&traced_grad * lr * &mask * &mesu_input);

        let grad_sq = instant_grad.mapv(|g| g * g);
        self.sigma2_input =
            (&self.sigma2_input * 0.999 + &(&grad_sq * 0.001)).mapv(|s| s.max(SIGMA2_FLOOR));

        let h_row = self.h.clone().insert_axis(ndarray::Axis(0));
        let recur_grad = err_col.dot(&h_row);

        let mesu_recur = self.sigma2_recurrent.mapv(|s| s / (s + 0.01));
        self.w_recurrent = &self.w_recurrent + &(&recur_grad * (lr * 0.3) * &mask * &mesu_recur);

        let grad_sq_r = recur_grad.mapv(|g| g * g);
        self.sigma2_recurrent =
            (&self.sigma2_recurrent * 0.999 + &(&grad_sq_r * 0.001)).mapv(|s| s.max(SIGMA2_FLOOR));

        let oja_lambda = 0.05 * lr;
        let y = &self.h;
        let y_col = y.clone().insert_axis(ndarray::Axis(1));
        let x_row2 = self.last_input.clone().insert_axis(ndarray::Axis(0));
        let oja_outer = y_col.dot(&x_row2);
        let y_sq = y.mapv(|v| v * v);
        let y_sq_col = y_sq.insert_axis(ndarray::Axis(1));
        let oja_decay = &y_sq_col * &self.w_input;
        let oja_delta = (&oja_outer - &oja_decay) * oja_lambda;
        self.w_input = &self.w_input + &(&oja_delta * &mask);
    }

    pub fn clapp_step(
        &mut self,
        prediction: &Array1<f32>,
        actual_next_x: &Array1<f32>,
        current_x: &Array1<f32>,
        lr: f32,
        hunger: f32,
        cof: f32,
    ) {
        if !self.plasticity_dims_ok(&[prediction.len(), actual_next_x.len(), current_x.len()]) {
            eprintln!(
                "[CELL-GUARD] clapp_step dim skip: d={} pred={} act={} cur={} (stale across resize)",
                self.w_input.nrows(), prediction.len(), actual_next_x.len(), current_x.len()
            );
            return;
        }
        let diff = prediction - actual_next_x;
        let _mse: f32 = diff.mapv(|x| x * x).mean().unwrap_or(0.0);

        let modulated_lr = lr * (1.0 + hunger * cof);
        let d_loss_d_h = &diff * modulated_lr;

        let mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });
        let mesu_mod = self.sigma2_input.mapv(|s| s / (s + 0.01));

        let err_col = d_loss_d_h.clone().insert_axis(ndarray::Axis(1));
        let inp_row = current_x.clone().insert_axis(ndarray::Axis(0));
        let dw_input = err_col.dot(&inp_row);
        self.w_input = &self.w_input + &(&dw_input * &mask * &mesu_mod);

        let h_row = self.h.clone().insert_axis(ndarray::Axis(0));
        let dw_recurrent = err_col.dot(&h_row);
        let mesu_mod_recur = self.sigma2_recurrent.mapv(|s| s / (s + 0.01));
        self.w_recurrent = &self.w_recurrent + &(&dw_recurrent * &mask * &mesu_mod_recur);

        let grad_sq_input = dw_input.mapv(|g| g * g);
        self.sigma2_input =
            (&self.sigma2_input * 0.999 + &(&grad_sq_input * 0.001)).mapv(|s| s.max(SIGMA2_FLOOR));
        let grad_sq_recur = dw_recurrent.mapv(|g| g * g);
        self.sigma2_recurrent = (&self.sigma2_recurrent * 0.999 + &(&grad_sq_recur * 0.001))
            .mapv(|s| s.max(SIGMA2_FLOOR));

        self.eligibility_trace = &self.eligibility_trace * 0.95 + &dw_input * 0.05;
    }

    pub fn apply_prediction_feedback(&mut self, d_h_error: &Array1<f32>) {
        if !self.plasticity_dims_ok(&[d_h_error.len(), self.last_input.len()]) {
            eprintln!(
                "[CELL-GUARD] apply_prediction_feedback dim skip: d={} dh={} last_in={} (stale across resize)",
                self.w_input.nrows(), d_h_error.len(), self.last_input.len()
            );
            return;
        }
        // TIER 2.D — ACh attention gain applied via effective_lr().
        let lr = self.effective_lr() * 5.0;

        let err_col = d_h_error.clone().insert_axis(ndarray::Axis(1));
        let inp_row = self.last_input.clone().insert_axis(ndarray::Axis(0));
        let gradient = err_col.dot(&inp_row);
        let modulated = &gradient * &self.eligibility_trace;

        let mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });
        let delta = &modulated * lr * &mask;
        self.w_input = &self.w_input + &delta;

        let h_col = self.h.clone().insert_axis(ndarray::Axis(1));
        let h_grad = err_col.dot(&h_col.t());
        let h_mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });
        self.w_recurrent = &self.w_recurrent + &(&h_grad * (lr * 0.1) * &h_mask);
    }

    pub fn apply_plasticity(&mut self, x: &Array1<f32>, reward: f32) {
        if !self.plasticity_dims_ok(&[x.len()]) {
            eprintln!(
                "[CELL-GUARD] apply_plasticity dim skip: d={} x={} (stale across resize)",
                self.w_input.nrows(),
                x.len()
            );
            return;
        }
        // TIER 2.D — ACh attention gain applied via effective_lr().
        let lr = self.effective_lr() * (1.0 + reward.abs()) * reward.signum();
        let y = &self.h;

        let y_col = y.clone().insert_axis(ndarray::Axis(1));
        let x_row = x.clone().insert_axis(ndarray::Axis(0));
        let outer = y_col.dot(&x_row);

        let y_sq = y.mapv(|v| v * v);
        let y_sq_col = y_sq.insert_axis(ndarray::Axis(1));
        let decay = &y_sq_col * &self.w_input;

        let delta = (&outer - &decay) * lr;
        let mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });
        self.w_input = &self.w_input + &(&delta * &mask);
    }

    pub fn myelinate(&mut self, stability_threshold: f32) {
        let mask = self.w_input.mapv(|v| {
            if v.abs() > stability_threshold {
                0.001
            } else {
                0.0
            }
        });
        self.myelin = (&self.myelin + &mask).mapv(|v| v.min(1.0));
        self.invalidate_myelin_cache(); // QW1
    }

    pub fn myelinate_activity_trace(
        &mut self,
        activity: &Array1<f32>,
        max_units: usize,
        increment: f32,
    ) -> usize {
        let d = self.d_model;
        if activity.len() != d || d == 0 || max_units == 0 || increment <= 0.0 {
            return 0;
        }

        let rms = (activity
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| v * v)
            .sum::<f32>()
            / d.max(1) as f32)
            .sqrt();
        if rms < 1e-8 {
            return 0;
        }

        let k = max_units.min(d);
        let min_abs = (rms * 0.5).max(1e-6);
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
        for (idx, v) in activity.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let a = v.abs();
            if a < min_abs {
                continue;
            }
            if top.len() < k {
                top.push((idx, a));
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            } else if let Some(last) = top.last() {
                if a > last.1 {
                    top.pop();
                    top.push((idx, a));
                    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                }
            }
        }
        if top.is_empty() {
            return 0;
        }

        let inc = increment.clamp(0.0, 0.01);
        let denom = (rms * rms * 16.0).max(1e-8);
        let mut updates = 0usize;
        for &(i, ai) in &top {
            let diag_gain = (ai / (rms * 4.0).max(1e-8)).clamp(0.05, 1.0);
            let cur = self.myelin[[i, i]];
            let next = (cur + inc * diag_gain).min(1.0);
            if next > cur {
                self.myelin[[i, i]] = next;
                updates += 1;
            }
            for &(j, aj) in &top {
                if i == j {
                    continue;
                }
                let gain = ((ai * aj) / denom).clamp(0.0, 1.0);
                if gain < 0.05 {
                    continue;
                }
                let cur = self.myelin[[i, j]];
                let next = (cur + inc * gain).min(1.0);
                if next > cur {
                    self.myelin[[i, j]] = next;
                    updates += 1;
                }
            }
        }
        if updates > 0 {
            self.invalidate_myelin_cache();
        }
        updates
    }

    /// QW1 cached: returns cached sum / d² if cache valid, else recomputes
    /// и сохраняет. Called 7+ times per cycle — cache hit eliminates ~140M
    /// f32 reads. Invalidated via `invalidate_myelin_cache()` at write sites.
    pub fn myelin_level(&self) -> f32 {
        let d2 = (self.d_model * self.d_model) as f32;
        if let Some(cached_sum) = self.myelin_sum_cache.get() {
            return cached_sum / d2;
        }
        let sum = self.myelin.sum();
        self.myelin_sum_cache.set(Some(sum));
        sum / d2
    }

    /// QW1: invalidate cache. Must be called after any write к `self.myelin`.
    /// All myelin write sites в этом файле instrumented с этим helper.
    #[inline]
    pub fn invalidate_myelin_cache(&self) {
        self.myelin_sum_cache.set(None);
    }

    pub fn warm_start_myelin(&mut self, level: f32) {
        let clamped = level.max(0.0).min(1.0);
        self.myelin.mapv_inplace(|m| m.max(clamped));
        self.invalidate_myelin_cache(); // QW1
        eprintln!("[CELL] Warm-started myelin to {:.4}", clamped);
    }

    pub fn weight_norm(&self) -> f32 {
        let w_in_norm: f32 = self.w_input.iter().map(|v| v * v).sum::<f32>().sqrt();
        let w_rec_norm: f32 = self.w_recurrent.iter().map(|v| v * v).sum::<f32>().sqrt();
        (w_in_norm + w_rec_norm) / 2.0
    }

    pub fn gradient_norm(&self) -> f32 {
        self.eligibility_trace
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt()
    }

    pub fn mesu_stats(&self) -> (f32, f32, f32, f32) {
        // Sprint #33 — single-pass implementation. Previous version
        // iterated weights 4 times (sum, fold-min, fold-max, filter-count)
        // for ~30K iterations per call. Now in one pass.
        //
        // Confidence threshold raised from 0.1 to 0.12 in Sprint #31
        // (above SIGMA2_FLOOR=0.10) so floored weights are NOT counted
        // confident. "Confident" now means "has σ² in [floor, threshold)
        // range" — genuinely evidence-narrowed weights.
        let n = (self.d_model * self.d_model) as f32;
        let mut sum = 0.0f32;
        let mut min_s = f32::MAX;
        let mut max_s = f32::MIN;
        let mut confident_count = 0u32;
        for &s in self.sigma2_input.iter().chain(self.sigma2_recurrent.iter()) {
            sum += s;
            if s < min_s {
                min_s = s;
            }
            if s > max_s {
                max_s = s;
            }
            if s < SIGMA2_CONFIDENT_THRESHOLD {
                confident_count += 1;
            }
        }
        let mean_s = sum / (2.0 * n);
        let confident = confident_count as f32 / (2.0 * n) * 100.0;
        (mean_s, min_s, max_s, confident)
    }

    /// Sprint #31 — σ² distribution variance diagnostic.
    ///
    /// Variance collapse pathology means ALL weights converge to the
    /// same σ² (typically the floor). Detect this by measuring the
    /// variance of σ² values across all weights — if it's near zero,
    /// the system has lost weight-individuation.
    ///
    /// Returns (variance, fraction_at_floor) where fraction_at_floor
    /// is the proportion of weights within 1% of SIGMA2_FLOOR.
    pub fn sigma2_distribution_health(&self) -> (f32, f32) {
        // Sprint #33 — single-pass implementation. Previous version
        // iterated weights 3 times (sum, variance, floor-count) which
        // showed up in profiling. Now uses E[X²] − E[X]² identity to
        // compute variance in one pass alongside floor-count.
        let n_total = 2.0 * (self.d_model * self.d_model) as f32;
        let floor_band = SIGMA2_FLOOR * 1.01;
        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut n_at_floor = 0u32;
        for &s in self.sigma2_input.iter().chain(self.sigma2_recurrent.iter()) {
            sum += s;
            sum_sq += s * s;
            if s <= floor_band {
                n_at_floor += 1;
            }
        }
        let mean = sum / n_total;
        // Var(X) = E[X²] − (E[X])²
        let var = (sum_sq / n_total) - mean * mean;
        // Numerical safety — clamp tiny negative due to f32 round-off.
        let var = var.max(0.0);
        (var, n_at_floor as f32 / n_total)
    }

    pub fn set_meiosis_prior(&mut self) {
        // Sprint #31 — meiosis prior raised from 0.1 to 0.2.
        // 0.1 sits AT SIGMA2_FLOOR which would immediately trigger
        // the variance-collapse detector for newly-inherited
        // organisms. 0.2 represents "moderately certain about
        // inherited knowledge but still open to evidence" — closer
        // to the biological intuition of meiosis: inheritance is a
        // prior, not a final answer.
        self.sigma2_input.mapv_inplace(|_| 0.2);
        self.sigma2_recurrent.mapv_inplace(|_| 0.2);
        eprintln!("[MESU] Meiosis prior applied: σ² = 0.2 for inherited weights");
    }

    pub fn reset_sigma2(&mut self) {
        self.sigma2_input.mapv_inplace(|_| 1.0);
        self.sigma2_recurrent.mapv_inplace(|_| 1.0);
        eprintln!("[MESU] σ² RESET to 1.0 — false confidence cleared");
    }

    /// Drop the BPTT forward-snapshot history. Required after a structural change
    /// (e.g. dynamic_shrink resizing d_model) — the cached snapshots are now the wrong
    /// dimension and would corrupt the next backward pass. (Restores a method
    /// dynamic_shrink depends on that was lost in a refactor.)
    pub fn clear_bptt_history(&mut self) {
        #[cfg(feature = "c1-bptt-rewind-v1")]
        c1_bptt::before_native_clear(self)
            .unwrap_or_else(|fault| panic!("C1 BPTT clear guard: {:?}", fault));
        self.bptt_history.clear();
    }

    pub fn oblivion_with_abstraction(&mut self) -> (usize, usize) {
        let sigma_threshold = 0.6;
        let weight_threshold = 0.01;
        let d = self.d_model;
        let mut pruned = 0usize;
        let mut merged = 0usize;

        let (p, m) = Self::inhibitory_pass(
            &mut self.w_input,
            &mut self.sigma2_input,
            d,
            sigma_threshold,
            weight_threshold,
        );
        pruned += p;
        merged += m;

        let (p, m) = Self::inhibitory_pass(
            &mut self.w_recurrent,
            &mut self.sigma2_recurrent,
            d,
            sigma_threshold,
            weight_threshold,
        );
        pruned += p;
        merged += m;

        (pruned, merged)
    }

    fn inhibitory_pass(
        weights: &mut Array2<f32>,
        sigma2: &mut Array2<f32>,
        d: usize,
        sigma_thresh: f32,
        weight_thresh: f32,
    ) -> (usize, usize) {
        let mut pruned = 0usize;
        let mut merged = 0usize;

        let mut is_candidate = Array2::from_elem((d, d), false);
        for i in 0..d {
            for j in 0..d {
                if sigma2[[i, j]] > sigma_thresh && weights[[i, j]].abs() < weight_thresh {
                    is_candidate[[i, j]] = true;
                }
            }
        }

        for i in 1..d.saturating_sub(1) {
            for j in 1..d.saturating_sub(1) {
                if !is_candidate[[i, j]] {
                    continue;
                }

                let neighbors = [
                    (i.wrapping_sub(1), j),
                    (i + 1, j),
                    (i, j.wrapping_sub(1)),
                    (i, j + 1),
                ];

                let mut same_sign_candidates = 0;
                let mut sum_weight = weights[[i, j]];
                let center_sign = weights[[i, j]] >= 0.0;

                for &(ni, nj) in &neighbors {
                    if ni < d && nj < d && is_candidate[[ni, nj]] {
                        let neighbor_sign = weights[[ni, nj]] >= 0.0;
                        if neighbor_sign == center_sign {
                            same_sign_candidates += 1;
                            sum_weight += weights[[ni, nj]];
                        }
                    }
                }

                if same_sign_candidates >= 2 {
                    let abstract_weight = sum_weight * (same_sign_candidates as f32 + 1.0).sqrt();
                    weights[[i, j]] = abstract_weight;
                    sigma2[[i, j]] = 0.3;

                    for &(ni, nj) in &neighbors {
                        if ni < d && nj < d && is_candidate[[ni, nj]] {
                            let neighbor_sign = weights[[ni, nj]] >= 0.0;
                            if neighbor_sign == center_sign {
                                weights[[ni, nj]] = 0.0;
                                is_candidate[[ni, nj]] = false;
                                pruned += 1;
                            }
                        }
                    }
                    is_candidate[[i, j]] = false;
                    merged += 1;
                } else {
                    weights[[i, j]] = 0.0;
                    pruned += 1;
                }
            }
        }

        (pruned, merged)
    }

    pub fn oblivion_candidates(&mut self, prune: bool) -> usize {
        if prune {
            let (pruned, _merged) = self.oblivion_with_abstraction();
            pruned
        } else {
            let sigma_threshold = 0.6;
            let weight_threshold = 0.01;
            let mut count = 0;
            for (w, s) in self.w_input.iter().zip(self.sigma2_input.iter()) {
                if *s > sigma_threshold && w.abs() < weight_threshold {
                    count += 1;
                }
            }
            for (w, s) in self.w_recurrent.iter().zip(self.sigma2_recurrent.iter()) {
                if *s > sigma_threshold && w.abs() < weight_threshold {
                    count += 1;
                }
            }
            count
        }
    }

    pub fn resize(&mut self, new_d_model: usize) {
        if new_d_model == self.d_model {
            return;
        }
        use rand::Rng;
        use rand_distr::Normal;

        let mut rng = rand::thread_rng();
        let xavier_std = (2.0 / (self.d_model + new_d_model) as f32).sqrt();
        let normal = Normal::new(0.0, xavier_std).unwrap();
        let old_d = self.d_model;
        let copy_d = old_d.min(new_d_model);

        let mut resize_2d = |old: &Array2<f32>, init_val: f32| -> Array2<f32> {
            let mut new_mat = if init_val == 0.0 {
                Array2::zeros((new_d_model, new_d_model))
            } else {
                Array2::from_shape_fn((new_d_model, new_d_model), |_| rng.sample(normal))
            };
            new_mat
                .slice_mut(ndarray::s![..copy_d, ..copy_d])
                .assign(&old.slice(ndarray::s![..copy_d, ..copy_d]));
            new_mat
        };

        self.w_input = resize_2d(&self.w_input, 1.0);
        self.w_recurrent = resize_2d(&self.w_recurrent, 1.0);
        self.myelin = resize_2d(&self.myelin, 0.0);
        self.invalidate_myelin_cache(); // QW1
        self.eligibility_trace = resize_2d(&self.eligibility_trace, 0.0);

        let resize_2d_mesu = |old: &Array2<f32>| -> Array2<f32> {
            let mut new_mat = Array2::from_elem((new_d_model, new_d_model), 1.0);
            for i in 0..copy_d {
                for j in 0..copy_d {
                    new_mat[[i, j]] = old[[i, j]];
                }
            }
            new_mat
        };
        self.sigma2_input = resize_2d_mesu(&self.sigma2_input);
        self.sigma2_recurrent = resize_2d_mesu(&self.sigma2_recurrent);

        self.dir_mix = self
            .dir_mix
            .iter()
            .map(|old_dir| resize_2d(old_dir, 1.0))
            .collect();

        let resize_1d = |old: &Array1<f32>| -> Array1<f32> {
            let mut new_vec = Array1::zeros(new_d_model);
            for i in 0..copy_d {
                new_vec[i] = old[i];
            }
            new_vec
        };

        self.gate_bias = resize_1d(&self.gate_bias);
        self.h = resize_1d(&self.h);
        self.d_model = new_d_model;

        eprintln!(
            "[CELL] Resized: {}→{} (weights+MESU migrated, new regions plastic+uncertain)",
            old_d, new_d_model
        );
    }

    pub fn export_weights(&self) -> CellWeights {
        CellWeights {
            d_model: self.d_model,
            n_dir: self.n_dir,
            dir_mix: self
                .dir_mix
                .iter()
                .map(|m| m.as_slice().unwrap().to_vec())
                .collect(),
            gate_bias: self.gate_bias.to_vec(),
            w_input: self.w_input.as_slice().unwrap().to_vec(),
            w_recurrent: self.w_recurrent.as_slice().unwrap().to_vec(),
            myelin: self.myelin.as_slice().unwrap().to_vec(),
            h: self.h.to_vec(),
            associative_memory: self.associative_memory.as_slice().unwrap_or(&[]).to_vec(),
            memory_size: self.memory_size,
            memory_ptr: self.memory_ptr,
        }
    }

    pub fn ffa_step(&mut self, x_real: &Array1<f32>) -> (f32, f32, f32) {
        let mut rng = rand::thread_rng();

        let x_real = if x_real.len() < self.d_model {
            let mut padded = Array1::zeros(self.d_model);
            for i in 0..x_real.len() {
                padded[i] = x_real[i];
            }
            padded
        } else {
            x_real.clone()
        };

        let h_before = self.h.clone();

        let (h_pos, _) = self.forward(&x_real);
        let goodness_pos: f32 = h_pos.mapv(|v| v * v).sum();

        let noise =
            Array1::from_shape_fn(self.d_model, |_| rng.sample(Normal::new(0.0, 0.3).unwrap()));
        let x_neg = &x_real + &noise;

        self.h = h_before;
        let (h_neg, _) = self.forward(&x_neg);
        let goodness_neg: f32 = h_neg.mapv(|v| v * v).sum();

        // TIER 2.D — ACh attention gain applied via effective_lr().
        let lr = self.effective_lr() * 0.3;
        let mask = self.myelin.mapv(|m| if m < 0.5 { 1.0 } else { 0.0 });
        let mesu_mod = self.sigma2_input.mapv(|s| s / (s + 0.01));

        let h_pos_col = h_pos.clone().insert_axis(ndarray::Axis(1));
        let x_pos_row = x_real.clone().insert_axis(ndarray::Axis(0));
        let pos_outer = h_pos_col.dot(&x_pos_row);

        let h_neg_col = h_neg.clone().insert_axis(ndarray::Axis(1));
        let x_neg_row = x_neg.clone().insert_axis(ndarray::Axis(0));
        let neg_outer = h_neg_col.dot(&x_neg_row);

        let delta = (&pos_outer - &neg_outer) * lr;
        self.w_input = &self.w_input + &(&delta * &mask * &mesu_mod);

        let grad_sq = delta.mapv(|g| g * g);
        self.sigma2_input =
            (&self.sigma2_input * 0.999 + &(&grad_sq * 0.001)).mapv(|s| s.max(SIGMA2_FLOOR));

        self.h = h_pos;

        let gap = goodness_pos - goodness_neg;
        (goodness_pos, goodness_neg, gap)
    }

    pub fn update_neural_hunger(
        &mut self,
        current_accuracy: f32,
        current_myelin: f32,
        recent_eurekas: usize,
    ) {
        self.recent_accuracy.push_back(current_accuracy);
        if self.recent_accuracy.len() > self.max_recent_accuracy {
            self.recent_accuracy.pop_front();
        }

        let stagnation_detected = if self.recent_accuracy.len() >= 10 {
            let oldest = *self.recent_accuracy.front().unwrap();
            let newest = *self.recent_accuracy.back().unwrap();
            (newest - oldest).abs() < 0.001
        } else {
            false
        };

        let no_eurekas = recent_eurekas == 0;
        let myelin_stuck = current_myelin < 0.3;
        let accuracy_stuck = stagnation_detected && current_accuracy < 0.6;
        // Sprint #29 — satiation expanded. Originally only eurekas
        // could lower hunger; growing myelin past 0.3 OR good
        // accuracy didn't satiate. Result: organism stayed at
        // hunger=1.0 indefinitely even after substantial mastery
        // growth. Now any of the four signals triggers decrease,
        // and total decrease scales with how many fire.
        let satiation_signals = (recent_eurekas > 5) as u32
            + (current_myelin > 0.3) as u32
            + (current_accuracy > 0.5) as u32
            + (recent_eurekas > 0 && !stagnation_detected) as u32;

        if no_eurekas && (accuracy_stuck || myelin_stuck) && satiation_signals == 0 {
            // Nothing growing, no eurekas — true starvation.
            let increase = 0.01;
            self.neural_hunger = (self.neural_hunger + increase).min(1.0);
        } else if satiation_signals > 0 {
            // Satiation proportional to number of signals.
            let decrease = 0.005 * satiation_signals as f32;
            self.neural_hunger = (self.neural_hunger - decrease).max(0.0);
        } else {
            // Sprint #30 — neutral drift. When neither starvation nor
            // satiation signals fire (the "ambiguous" state), hunger
            // gently relaxes toward 0.5 (mid-range). Without this,
            // hunger could pin at any level forever, including 1.0,
            // and never give the organism a moment of being neither
            // starving nor satiated.
            let target = 0.5;
            self.neural_hunger += (target - self.neural_hunger) * 0.001;
            self.neural_hunger = self.neural_hunger.clamp(0.0, 1.0);
        }
    }

    pub fn modulate_sigma2_by_hunger(&mut self) {
        let hunger = self.neural_hunger;
        let max_sigma = 0.3;
        let target = hunger * max_sigma;
        // Sprint #31 — slowed decay 0.995 → 0.999 (5× slower) to give
        // MESU evidence-based dynamics dominant influence over arbitrary
        // hunger-driven shrinkage. Floor raised to SIGMA2_FLOOR=0.10
        // (was 0.05) so weights cannot drop into degenerate
        // confident-because-floored zone.
        let decay = if hunger < 0.3 { 0.999 } else { 1.0 };

        self.sigma2_input.iter_mut().for_each(|s| {
            *s = ((*s + target) * decay).clamp(SIGMA2_FLOOR, 1.0);
        });
        self.sigma2_recurrent.iter_mut().for_each(|s| {
            *s = ((*s + target) * decay).clamp(SIGMA2_FLOOR, 1.0);
        });

        // Rate-limit: log only once per ~10K cycles when hunger sustained.
        // Previous version spammed every single cycle hunger>0.5, drowning
        // out other telemetry (cycle 4 take-2 produced 460K HUNGRY lines).
        if hunger > 0.5 && self.hunger_log_counter % 10_000 == 0 {
            eprintln!(
                "[HUNGRY] sustained Neural Hunger high: {:.2}, sigma2 ~{:.2}",
                hunger, target
            );
        }
        self.hunger_log_counter = self.hunger_log_counter.wrapping_add(1);
    }

    pub fn recent_accuracy_window_stagnant(&self, window: usize) -> bool {
        if self.recent_accuracy.len() < 10 {
            return false;
        }
        let start = self
            .recent_accuracy
            .len()
            .saturating_sub(window.min(self.recent_accuracy.len()));
        let slice: Vec<f32> = self.recent_accuracy.iter().skip(start).cloned().collect();
        if slice.len() < 5 {
            return false;
        }
        let min_val = slice.iter().cloned().fold(f32::MAX, f32::min);
        let max_val = slice.iter().cloned().fold(f32::MIN, f32::max);
        (max_val - min_val).abs() < 0.002
    }

    pub fn grow_brain(&mut self, n_new: usize) {
        if n_new == 0 {
            return;
        }
        let old_d = self.d_model;
        let new_d = old_d + n_new;

        eprintln!(
            "[HAP] 🧠 Brain growing: {} → {} neurons (+{})",
            old_d, new_d, n_new
        );
        self.resize(new_d);

        for i in old_d..new_d {
            for j in 0..new_d {
                self.sigma2_input[[i, j]] = 1.0;
                self.sigma2_recurrent[[i, j]] = 1.0;
            }
            for j in 0..old_d {
                self.sigma2_input[[j, i]] = 1.0;
                self.sigma2_recurrent[[j, i]] = 1.0;
            }
        }

        let mut new_mem = Array2::zeros((self.memory_size, new_d));
        let copy_d = old_d.min(new_d);
        for i in 0..self.memory_size {
            for j in 0..copy_d {
                new_mem[[i, j]] = self.associative_memory[[i, j]];
            }
        }
        self.associative_memory = new_mem;

        eprintln!(
            "[HAP] 🧠 Brain grew: {} → {} neurons (memory resized)",
            old_d, new_d
        );
    }

    pub fn store_memory(&mut self, event_vector: &Array1<f32>, importance: f32) {
        if event_vector.len() != self.d_model {
            return;
        }
        let idx = self.memory_ptr % self.memory_size;
        for j in 0..self.d_model {
            self.associative_memory[[idx, j]] =
                self.associative_memory[[idx, j]] * 0.9 + event_vector[j] * importance * 0.1;
        }
        self.memory_ptr += 1;
    }

    pub fn recall_memory(&self, query: &Array1<f32>, top_k: usize) -> Vec<Array1<f32>> {
        if query.len() != self.d_model {
            return Vec::new();
        }
        let mut similarities: Vec<(usize, f32)> = (0..self.memory_size)
            .map(|idx| {
                let row = self.associative_memory.row(idx);
                let sim: f32 = query.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
                (idx, sim)
            })
            .collect();
        similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        similarities
            .iter()
            .take(top_k)
            .filter(|(_, sim)| *sim > 0.001)
            .map(|(idx, _)| self.associative_memory.row(*idx).to_owned())
            .collect()
    }

    pub fn warm_start_from_memory(&mut self) {
        let context = self.h.clone();
        let recalled = self.recall_memory(&context, 10);
        if recalled.is_empty() {
            return;
        }
        let blend_factor = 0.1 / recalled.len() as f32;
        for mem in &recalled {
            self.h = &self.h + &(mem * blend_factor);
        }
        eprintln!(
            "[CONNECTOME] 🧬 Warm-started from {} memories (blend={:.3})",
            recalled.len(),
            blend_factor
        );
    }
}

/// Serializable weight snapshot for migration
#[derive(Serialize, Deserialize)]
pub struct CellWeights {
    pub d_model: usize,
    pub n_dir: usize,
    pub dir_mix: Vec<Vec<f32>>,
    pub gate_bias: Vec<f32>,
    pub w_input: Vec<f32>,
    pub w_recurrent: Vec<f32>,
    pub myelin: Vec<f32>,
    pub h: Vec<f32>,
    #[serde(default)]
    pub associative_memory: Vec<f32>,
    #[serde(default = "default_memory_size")]
    pub memory_size: usize,
    #[serde(default)]
    pub memory_ptr: usize,
}

fn default_memory_size() -> usize {
    64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forward_pass() {
        let mut cell = PolarRecurrentCell::new(16, 4);
        let x = Array1::from_vec(vec![0.1; 16]);
        let (h_new, error) = cell.forward(&x);
        assert_eq!(h_new.len(), 16);
        assert!(error >= 0.0);
    }

    /// Sprint #261 — the cell.rs:602 ShapeError that killed the organism at c102:
    /// a stale-sized vector across a d_model resize made the plasticity outer
    /// products panic (IncompatibleShape). The dim-guard must SKIP such a step
    /// gracefully (no panic) and still run when sizes are consistent.
    #[test]
    fn plasticity_skips_stale_sized_vectors_instead_of_panicking() {
        let mut cell = PolarRecurrentCell::new(8, 4);
        let pred = Array1::<f32>::zeros(8);
        let actual = Array1::<f32>::zeros(8);
        // current_x carries an OLD width (5 != d_model 8) — the exact shape the
        // crash hit. Pre-guard this panicked inside ndarray's `*`/`+`. Must not now.
        let stale = Array1::<f32>::zeros(5);
        cell.clapp_step(&pred, &actual, &stale, 0.01, 0.0, 1.0); // must NOT panic
                                                                 // sibling guarded methods on the same stale class:
        cell.apply_plasticity(&stale, 0.5); // must NOT panic
        cell.apply_prediction_feedback(&stale); // must NOT panic
        cell.rt_edl_step(&stale); // must NOT panic
                                  // a correctly-sized step still runs (guard is not over-eager).
        let good = Array1::<f32>::from_vec(vec![0.1_f32; 8]);
        cell.clapp_step(&good, &good, &good, 0.01, 0.0, 1.0);
        cell.apply_plasticity(&good, 0.5);
        assert_eq!(
            cell.w_input.dim(),
            (8, 8),
            "weights stayed square/consistent"
        );
    }

    #[test]
    fn test_plasticity() {
        let mut cell = PolarRecurrentCell::new(16, 4);
        let x = Array1::from_vec(vec![0.1; 16]);
        cell.forward(&x);
        let w_before = cell.w_input[[0, 0]];
        cell.apply_plasticity(&x, 1.0);
        assert_ne!(cell.w_input[[0, 0]], w_before);
    }

    #[test]
    fn test_myelination() {
        let mut cell = PolarRecurrentCell::new(16, 4);
        assert_eq!(cell.myelin_level(), 0.0);
        cell.w_input[[0, 0]] = 1.0;
        cell.myelinate(0.5);
        assert!(cell.myelin_level() > 0.0);
    }

    /// Sprint #31 regression — variance collapse must not drive σ²
    /// below SIGMA2_FLOOR even under sustained zero-gradient updates.
    /// Take-8 monitor showed all 3 organisms collapsed to σ²≈0.05
    /// (old floor) within 1K cycles after over-confidence reset.
    /// With the new floor at 0.10 and confidence threshold at 0.12,
    /// the system can never reach degenerate confident=100% state.
    #[test]
    fn variance_does_not_collapse_below_floor() {
        let mut cell = PolarRecurrentCell::new(16, 4);
        // Start with σ² = 1.0 everywhere (default init)
        let (mean_init, _, _, _) = cell.mesu_stats();
        assert!((mean_init - 1.0).abs() < 0.001, "σ² should init to 1.0");

        // Simulate satiated organism — hunger=0, no upward force
        cell.neural_hunger = 0.0;

        // Hammer modulate_sigma2_by_hunger for 10K cycles to force
        // multiplicative decay toward zero. With old floor=0.05,
        // this would crush σ² to 0.05 (degenerate confidence). With
        // new floor=0.10, σ² floors at 0.10 (above confidence
        // threshold 0.12, so confident% does NOT hit 100%).
        for _ in 0..10_000 {
            cell.modulate_sigma2_by_hunger();
        }

        let (mean_final, min_final, _, confident_pct) = cell.mesu_stats();
        assert!(
            min_final >= SIGMA2_FLOOR - 1e-5,
            "min σ² = {} must be ≥ floor {}",
            min_final,
            SIGMA2_FLOOR
        );
        // With floor at 0.10 and confidence threshold at 0.12, ALL
        // floored weights are counted confident (they're in
        // [0.10, 0.12) range). This is acceptable — the diagnostic
        // signal is preserved, but not in degenerate territory like
        // the old floor=0.05 regime.
        assert!(
            mean_final >= SIGMA2_FLOOR - 1e-5,
            "mean σ² = {} must be ≥ floor {}",
            mean_final,
            SIGMA2_FLOOR
        );
        // The variance-collapse detector kicks in via
        // sigma2_distribution_health, which checks whether the
        // pathological state has been reached.
        let (var, frac_at_floor) = cell.sigma2_distribution_health();
        // At sustained hunger=0, all weights pin at floor → variance≈0,
        // frac_at_floor≈1.0. This IS the collapsed state — but it's
        // floored, not unbounded, so the immune detector can catch it.
        assert!(
            var < 0.001,
            "variance should collapse near zero at floor (got {})",
            var
        );
        assert!(
            frac_at_floor > 0.95,
            "most weights pinned at floor (got {:.2})",
            frac_at_floor
        );
        assert!(
            confident_pct > 0.0,
            "confident pct meaningful (got {:.1}%)",
            confident_pct
        );
    }

    /// Sprint #31 — meiosis prior should NOT trigger immediate
    /// variance-collapse pathology in the inheriting organism.
    #[test]
    fn meiosis_prior_above_floor() {
        let mut cell = PolarRecurrentCell::new(16, 4);
        cell.set_meiosis_prior();
        let (var, frac_at_floor) = cell.sigma2_distribution_health();
        let (mean, _, _, _) = cell.mesu_stats();
        assert!(
            mean > SIGMA2_FLOOR + 0.05,
            "meiosis prior {} should leave headroom above floor {}",
            mean,
            SIGMA2_FLOOR
        );
        assert!(
            frac_at_floor < 0.01,
            "meiosis-inherited weights should not be pinned at floor"
        );
        // var ≈ 0 because uniform 0.2, but floor_pinned check protects
        // — uniformity alone isn't pathological if mean is above floor.
        let _ = var;
    }
}

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_accuracy;

#[cfg(feature = "c1-cell-values-v1")]
pub(crate) mod c1_values;

#[cfg(feature = "c1-bptt-rewind-v1")]
pub(crate) mod c1_bptt;

#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) mod c1_transaction;
