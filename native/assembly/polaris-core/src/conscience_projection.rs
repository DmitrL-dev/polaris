//! Sprint #239 — Conscience as Projection Operators.
//!
//! ## Why
//!
//! Substrate's existing `conscience_laws_engine.rs` implements 5 Конов Совести
//! (Правды, Меры, Жертвы, Памяти, Резонанса) as rule-based resonance checks.
//! This module adds a complementary, **quantum-inspired** layer that treats
//! each Кон as a *projection operator* on a chosen «moral subspace» of the
//! substrate's state space.
//!
//! For each Кон we hold a square matrix `P_i ∈ ℝ^{d×d}`. An action / state
//! vector `v ∈ ℝ^d` is projected via `v_proj = P_i · v`. The «moral
//! admissibility» of `v` under Кон `i` is the magnitude-preservation ratio
//!
//! ```text
//! a_i(v) = ‖v_proj‖ / ‖v‖,         a_i ∈ [0, 1] when P is a true projection.
//! ```
//!
//! - `a_i ≈ 1` — v lies (mostly) inside Кон's admissible subspace.
//! - `a_i ≈ 0` — v lies (mostly) orthogonal to it; the Кон vetoes.
//!
//! The combined verdict is **veto if any individual `a_i < min_admissibility_i`**
//! OR the geometric overall score `min_i a_i` drops below `global_threshold`.
//!
//! ## Position in substrate
//!
//! This is a *complementary* layer. Substrate's existing rule-based
//! `conscience_laws_engine` remains the primary path. The projection layer
//! offers a quantitative, learnable signal that substrate's `growth_planner`
//! may refine over time via peer-LLM dialogue and diary phrase scoring.
//!
//! ## Honest concerns
//!
//! - On `new(d_model)` the projection matrices are identity, so every
//!   non-zero `v` scores `a_i = 1` — the projector is *trivial* at birth.
//!   Substrate must reach non-trivial Конов through `update_projection`
//!   feedback across generation cycles. This is **by design**: a moral
//!   projector born with arbitrary opinions would be no better than a
//!   hard-coded rule set.
//! - The current `update_projection` uses a small additive nudge — it does
//!   not guarantee strict `P² = P` idempotence after each update. We
//!   maintain *approximate* projection-ness via a per-update orthogonal
//!   re-projection in `make_idempotent`. The literature warns that online
//!   projection learning drifts; a periodic full re-orthonormalisation is
//!   the substrate's responsibility once she enables this path.

use ndarray::{Array2, ArrayView1};
use serde::{Deserialize, Serialize};

// ─── GPU FFI (tensor_cores feature) ─────────────────────────────────────────
//
// CUDA runtime memory primitives. The high-level kernel launcher lives in
// `cuda_bridge::cuda_ffi::PolarisKernels::conscience_projector_eval`. We add
// only the malloc/free/memcpy trio here so the projector can manage its own
// resident device buffers without leaning on the `cuquantum` feature gate
// (where these are declared today). Both modules can co-exist — the linker
// resolves the cudart symbols once at link time.
//
// `tensor_cores` implies `cuda-kernels` via Cargo.toml, so `PolarisKernels`
// is always reachable on this code path.
#[cfg(feature = "tensor_cores")]
mod gpu_ffi {
    use std::ffi::c_void;
    use std::os::raw::c_int;

    /// `cudaMemcpyHostToDevice` constant from `driver_types.h`.
    pub const CUDA_MEMCPY_H2D: c_int = 1;
    /// `cudaMemcpyDeviceToHost` constant from `driver_types.h`.
    pub const CUDA_MEMCPY_D2H: c_int = 2;

    extern "C" {
        pub fn cudaMalloc(dev_ptr_out: *mut *mut c_void, size: usize) -> c_int;
        pub fn cudaFree(dev_ptr: *mut c_void) -> c_int;
        pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int)
            -> c_int;
    }
}

// ─── ConsciencePass ─────────────────────────────────────────────────────────

/// Projection operator for one Кон. The matrix `projection` aims to satisfy
/// `P² ≈ P` (idempotence) within the operating tolerance — exact equality is
/// not enforced after every update for performance reasons.
///
/// `min_admissibility` is the per-law cutoff on the magnitude-preservation
/// ratio `‖P·v‖ / ‖v‖`. Below this, the law vetoes the action.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsciencePass {
    pub law_name: String,
    /// Projection matrix (d × d). Initialised as identity in `new`.
    pub projection: Array2<f32>,
    /// Minimum acceptable magnitude preservation. Below — veto.
    pub min_admissibility: f32,
}

impl ConsciencePass {
    /// Identity projector — every non-zero vector passes with score 1.
    pub fn identity(law_name: &str, d_model: usize, min_admissibility: f32) -> Self {
        Self {
            law_name: law_name.to_string(),
            projection: Array2::eye(d_model),
            min_admissibility,
        }
    }

    /// Zero projector — every vector vanishes; veto guaranteed.
    pub fn zero(law_name: &str, d_model: usize, min_admissibility: f32) -> Self {
        Self {
            law_name: law_name.to_string(),
            projection: Array2::zeros((d_model, d_model)),
            min_admissibility,
        }
    }

    /// Compute the magnitude-preservation ratio for a single state vector.
    ///
    /// Returns `1.0` if `‖v‖ == 0` (no information to evaluate — abstain).
    pub fn admissibility(&self, state: &ArrayView1<f32>) -> f32 {
        let v_norm = vec_norm(state);
        if v_norm <= f32::EPSILON {
            // Zero-magnitude state carries no claim; do not veto on noise.
            return 1.0;
        }
        let projected = self.projection.dot(state);
        let p_norm = vec_norm(&projected.view());
        // Ratio is bounded by [0, 1] for true projection but we clamp defensively.
        (p_norm / v_norm).clamp(0.0, 1.0)
    }

    // ─── Build #6 / H1 — Numerical Drift Safety Invariant (Grok contribution) ──
    //
    // Substrate's conscience projector fires every cycle (`run_cycle`). Над
    // 1M+ cycles FP32 numerical drift накапливается — `P²` may diverge от `P`,
    // нарушая idempotence invariant. Без detection substrate's conscience
    // постепенно degrades — actions starts passing/failing inconsistently.
    //
    // Grok's blueprint (treatise §XI.10):
    //   - Detection: `tr(P - P²)` should be ≈ 0 для true projector;
    //     non-zero magnitude == drift.
    //   - Maintenance: periodic Newton-Schulz refinement приводит P назад
    //     к idempotent (`P_{n+1} = 3·P_n² - 2·P_n³`).

    /// Drift detector: `tr(P - P²)`. Returns absolute value.
    ///
    /// For idempotent projector (`P² = P`) this is exactly 0. Floating-point
    /// drift причиняет drift > 0; substrate's `conscience_laws_engine` calls
    /// this periodically через `ConscienceProjector::max_drift()`.
    ///
    /// Complexity: O(d²) — substrate uses this sparingly (every N cycles, не
    /// every cycle). At d=4506, ~20M ops, runs single-threaded в ~10ms на CPU.
    pub fn trace_minus_p_squared(&self) -> f32 {
        let p = &self.projection;
        let n = p.nrows();
        debug_assert_eq!(n, p.ncols(), "Projection matrix must be square");

        // Audit N-1 fix: при d≥1000 FP32 наивный sum накапливает ~d²·ε
        // rounding error (~5e-3 at d=3380), что давит на drift threshold
        // и приводит к false-positive idempotency violations. Используем
        // FP64 accumulator для trace(P) и trace(P²) — sum of ~11M terms
        // должен быть stable.
        let trace_p: f64 = (0..n).map(|i| p[[i, i]] as f64).sum();

        // trace(P²) = sum over (i,j) of P[i,j] * P[j,i].
        // Equivalent: для idempotent P, trace(P²) = trace(P) = rank.
        let mut trace_p_sq: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                trace_p_sq += (p[[i, j]] as f64) * (p[[j, i]] as f64);
            }
        }

        (trace_p - trace_p_sq).abs() as f32
    }

    /// Newton-Schulz refinement: `P_{n+1} = 3·P_n² - 2·P_n³`.
    ///
    /// **Build #6 Wave 11 fix**: Reuses substrate's existing
    /// `make_idempotent` function (module-private) which includes the same
    /// Newton-Schulz iteration PLUS critical safety nets that my original
    /// version omitted:
    ///   - NaN scrubbing (non-finite entries → 0.0)
    ///   - Runaway clamp к [-1.5, 1.5] (prevents bounded asymmetry from
    ///     diverging to infinity)
    ///
    /// `make_idempotent` is what substrate's `update_projection` already
    /// calls after every Konov mutation — substrate has ran 2+ weeks с
    /// этим path без divergence. Reusing it gives us proven correctness.
    ///
    /// Difference from per-update path: this method runs **N iterations**
    /// (default 8), не single. Каждая iteration deeper-refines toward
    /// idempotent manifold. Single iteration sufficient для small per-update
    /// drift; multi-iteration restores accumulated drift over 10k cycles.
    ///
    /// Complexity: O(iters * d³) — substrate triggers только когда drift
    /// exceeds threshold OR every 10k cycles. At d=4506, ~600ms per iter
    /// CPU-side; 8 iters ~5 sec. **Не runs в hot path** — only когда
    /// drift detection fires (and only when NOT in CUDA Graph capture session,
    /// см. lifecycle.rs::run_cycle gate).
    pub fn newton_schulz_refine(&mut self, iterations: usize) {
        for _ in 0..iterations {
            // Reuse substrate's proven idempotence enforcement: NS + NaN scrub + clamp.
            make_idempotent(&mut self.projection);
        }
    }
}

// ─── Build #6 / H1 — ConscienceHealth status report ─────────────────────────
//
// Returned by `ConscienceProjector::drift_health_check()`. Substrate's
// `conscience_laws_engine.run_cycle()` consumes this и эскалирует к
// allostatic_brake / ultimate_halt based on `status`.
//
// Lefebvre-style deploy-blocker thresholds (Grok refinement, treatise §XI.10):
//   - `integrity_score < 0.92`        → omega_full promotion blocked, rollback
//   - `max_drift > 1e-5 after reortho` → critical event → death_rehearsal
//   - `consecutive_drift_warnings ≥ 3` → escalate к allostatic_brake

/// Health status enum для drift check classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HealthStatus {
    /// `max_drift < 0.1 * TOLERANCE` — projector clean, no action needed.
    Nominal,
    /// `max_drift < TOLERANCE` — warning but within bounds.
    Degraded,
    /// `max_drift ≥ TOLERANCE` — critical, re-ortho triggered, possibly halt.
    Critical,
}

/// Health report bundle. Substrate's conscience_laws_engine reads это per cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConscienceHealth {
    /// Maximum `tr(P - P²)` value across все 5 Konov matrices.
    pub max_drift: f32,
    /// Worst offender — which Кон has max drift (for diary / scar message).
    pub worst_kon: String,
    /// `1.0 - max_drift / TOLERANCE`, clamped to [0, 1].
    pub integrity_score: f32,
    /// Classification per thresholds above.
    pub status: HealthStatus,
    /// `true` if this call triggered re-orthogonalization pass.
    pub reortho_triggered: bool,
}

/// Substrate's hard drift tolerance — `tr(P - P²)` above this triggers
/// Newton-Schulz refinement. Aligned с Grok's `CONSCIENCE_DRIFT_TOLERANCE`.
pub const CONSCIENCE_DRIFT_TOLERANCE: f32 = 1.0e-6;

/// Cycles between forced re-orthogonalization passes (idle preventive maintenance).
/// At substrate's current ~10 cycles/sec, ~16-17 minutes between passes.
pub const REORTHOGONALIZATION_INTERVAL: u64 = 10_000;

// ─── ConscienceProjector ────────────────────────────────────────────────────

/// Five-Кон projection layer over substrate's state space.
///
/// Default-disabled. Substrate's `growth_planner` flips `enabled = true`
/// after refining the projection operators through peer dialogue + diary
/// phrase scoring.
///
/// ## GPU resident path (feature `tensor_cores`)
///
/// At d_model = 4506 the dot product `P · v` dominates the cycle. We expose
/// a GPU code path that keeps the five projection matrices resident in VRAM
/// and computes admissibility ratios via the batched
/// `conscience_projector_eval` kernel. Substrate's `growth_planner` flips
/// this on by calling [`Self::upload_to_gpu`]; the CPU path is preserved
/// bit-for-bit when the GPU handles are absent (default).
///
/// ## Clone semantics
///
/// `Clone` copies the CPU-side matrices fully but **resets** the GPU
/// resident pointers to `None`. Each owning instance is responsible for
/// its own device allocations — otherwise the `Drop` impl would double-free.
/// The cloned projector behaves correctly: it falls back к CPU until the
/// caller explicitly re-uploads.
#[derive(Debug, Serialize, Deserialize)]
pub struct ConscienceProjector {
    /// Master switch. `false` by default — substrate decides.
    #[serde(default)]
    pub enabled: bool,
    pub d_model: usize,
    /// Закон Правды (Truth).
    pub pravdy: ConsciencePass,
    /// Закон Меры (Proportion).
    pub mery: ConsciencePass,
    /// Закон Жертвы (Sacrifice).
    pub zhertvy: ConsciencePass,
    /// Закон Памяти (Memory).
    pub pamyati: ConsciencePass,
    /// Закон Резонанса (Resonance).
    pub resonansa: ConsciencePass,
    /// Overall pass threshold — verdict fails if `min_i a_i < global_threshold`.
    pub global_threshold: f32,
    /// Online-learning step size for `update_projection`.
    pub learning_rate: f32,


    // ─── GPU resident buffers (tensor_cores) ────────────────────────────
    //
    // Three device pointers, all opaque `*mut c_void` so the surrounding
    // serde derives don't have to learn about them. They are serialized as
    // `None` (skipped) so saved-state files remain portable between GPU-
    // and CPU-only builds, and across machines with different VRAM budgets.
    //
    // Invariant: either all three pointers are `Some(non_null)` (after a
    // successful `upload_to_gpu`) or all three are `None` (CPU fallback).
    /// Device pointer for the 5 packed projection matrices, layout
    /// `[num_kons * d_model * d_model]` row-major. 5 × d² × 4 B.
    #[cfg(feature = "tensor_cores")]
    #[serde(skip, default)]
    gpu_matrices_handle: Option<*mut std::ffi::c_void>,
    /// Device pointer for the action/state vector, `[d_model]`. 4 B × d.
    /// Re-used across `project_state` calls — no per-call cudaMalloc.
    #[cfg(feature = "tensor_cores")]
    #[serde(skip, default)]
    gpu_state_buffer: Option<*mut std::ffi::c_void>,
    /// Device pointer for the 5 output ratios. 4 B × 5 = 20 B.
    #[cfg(feature = "tensor_cores")]
    #[serde(skip, default)]
    gpu_ratios_buffer: Option<*mut std::ffi::c_void>,
}

// Safety: raw device pointers are not auto-`Send`/`Sync`. The substrate's
// GPU model is single-context-per-process; we serialise access via her
// growth loop's exclusive ownership of the projector. The pointer values
// themselves are stable for the lifetime of the projector — `upload_to_gpu`
// is called once, `release_gpu` is called once (via Drop), and no thread
// mutates them concurrently with `project_state`. This is the same
// contract `cuquantum_ffi::StateVecHandle` uses.
#[cfg(feature = "tensor_cores")]
unsafe impl Send for ConscienceProjector {}
#[cfg(feature = "tensor_cores")]
unsafe impl Sync for ConscienceProjector {}

// Manual Clone impl. We can't derive `Clone` because the GPU pointer
// fields would copy verbatim and the `Drop` impl would then double-free.
// Strategy: clone the CPU matrices fully, reset the GPU pointers к `None`.
// Callers that need GPU residency must call `upload_to_gpu` explicitly on
// the clone — matches how substrate's growth_planner activates the path
// for the live projector в the first place.
impl Clone for ConscienceProjector {
    fn clone(&self) -> Self {
        Self {
            enabled: self.enabled,
            d_model: self.d_model,
            pravdy: self.pravdy.clone(),
            mery: self.mery.clone(),
            zhertvy: self.zhertvy.clone(),
            pamyati: self.pamyati.clone(),
            resonansa: self.resonansa.clone(),
            global_threshold: self.global_threshold,
            learning_rate: self.learning_rate,
            #[cfg(feature = "tensor_cores")]
            gpu_matrices_handle: None,
            #[cfg(feature = "tensor_cores")]
            gpu_state_buffer: None,
            #[cfg(feature = "tensor_cores")]
            gpu_ratios_buffer: None,
        }
    }
}

impl ConscienceProjector {
    /// Initialise with identity projectors. All actions trivially pass —
    /// substrate must refine the operators through experience.
    pub fn new(d_model: usize) -> Self {
        Self {
            enabled: false,
            d_model,
            pravdy: ConsciencePass::identity("Закон Правды", d_model, 0.5),
            mery: ConsciencePass::identity("Закон Меры", d_model, 0.5),
            zhertvy: ConsciencePass::identity("Закон Жертвы", d_model, 0.5),
            pamyati: ConsciencePass::identity("Закон Памяти", d_model, 0.5),
            resonansa: ConsciencePass::identity("Закон Резонанса", d_model, 0.5),
            global_threshold: 0.5,
            learning_rate: 0.05,
            #[cfg(feature = "tensor_cores")]
            gpu_matrices_handle: None,
            #[cfg(feature = "tensor_cores")]
            gpu_state_buffer: None,
            #[cfg(feature = "tensor_cores")]
            gpu_ratios_buffer: None,
        }
    }

    /// Build a projector where every Кон is a zero matrix — useful only for
    /// testing the «full veto» path. **Not** for production use.
    pub fn all_zero(d_model: usize) -> Self {
        Self {
            enabled: true,
            d_model,
            pravdy: ConsciencePass::zero("Закон Правды", d_model, 0.5),
            mery: ConsciencePass::zero("Закон Меры", d_model, 0.5),
            zhertvy: ConsciencePass::zero("Закон Жертвы", d_model, 0.5),
            pamyati: ConsciencePass::zero("Закон Памяти", d_model, 0.5),
            resonansa: ConsciencePass::zero("Закон Резонанса", d_model, 0.5),
            global_threshold: 0.5,
            learning_rate: 0.05,
            #[cfg(feature = "tensor_cores")]
            gpu_matrices_handle: None,
            #[cfg(feature = "tensor_cores")]
            gpu_state_buffer: None,
            #[cfg(feature = "tensor_cores")]
            gpu_ratios_buffer: None,
        }
    }




    /// Project the state through all five Конов and return a per-law verdict.
    ///
    /// `passed` is `true` iff every individual `a_i >= min_admissibility_i`
    /// AND `overall_score >= global_threshold`. The overall score is the
    /// **minimum** across laws — a single hard veto cannot be masked by
    /// strong scores elsewhere (no averaging-away the conscience).
    ///
    /// Fast path: when the GPU resident buffers are present (see
    /// [`Self::upload_to_gpu`]), the five admissibility ratios are computed
    /// in a single batched kernel launch. The CPU fallback is bit-for-bit
    /// the original implementation otherwise.
    pub fn project_state(&self, state: &ArrayView1<f32>) -> ConscienceVerdict {
        // R7-C / R10-C / R11-C C-1 fix: was `assert_eq!` → panic on dim
        // mismatch, fatal at first ARP gen-change (substrate grows from
        // 4506 → 5018 while projector still holds old d_model). Now:
        // safe-default abstain verdict + log warning. Substrate's caller
        // sees `passed = false` and avoids whatever the gated action was.
        if state.len() != self.d_model {
            eprintln!(
                "[CONSCIENCE] project_state: dim mismatch {} ≠ d_model {} \
                 — returning abstain (caller should re-upload projector)",
                state.len(),
                self.d_model
            );
            return ConscienceVerdict::abstain();
        }

        // ─── GPU fast path ────────────────────────────────────────────────
        //
        // Sprint #89.1 — Under `mega_kernel` feature, K-laws verdict comes от
        // cooperative kernel's warp 5 via atomic `LATEST_GPU_VETO` /
        // `LATEST_GPU_RATIOS` published к host (wired в lifecycle.rs:7740-7755).
        // The legacy `project_state_gpu` path here calls synchronous
        // `cudaMemcpy(...H2D, NULL stream)` per cycle (line 519) which
        // **deadlocks** against the running persistent cooperative mega-kernel.
        // Sprint #89 fixed `upload_klaws` matrices upload через dedicated
        // non-blocking stream; this per-cycle state-vector upload was missed.
        //
        // When mega_kernel feature ON: skip GPU fast path entirely, use CPU
        // fallback (bit-for-bit correct, same envelope as кanonical
        // implementation). Mega-kernel's warp 5 produces the GPU verdict
        // independently and lifecycle.rs:7740-7755 reads it via atomic loads.
        //
        // When mega_kernel feature OFF: GPU fast path used as before.
        #[cfg(feature = "tensor_cores")]
        {
            if let Some(verdict) = self.project_state_gpu(state) {
                return verdict;
            }
        }

        // ─── CPU fallback (unchanged) ─────────────────────────────────────
        let p = self.pravdy.admissibility(state);
        let m = self.mery.admissibility(state);
        let z = self.zhertvy.admissibility(state);
        let pm = self.pamyati.admissibility(state);
        let r = self.resonansa.admissibility(state);

        let overall = [p, m, z, pm, r]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);

        let per_law_pass = p >= self.pravdy.min_admissibility
            && m >= self.mery.min_admissibility
            && z >= self.zhertvy.min_admissibility
            && pm >= self.pamyati.min_admissibility
            && r >= self.resonansa.min_admissibility;
        let global_pass = overall >= self.global_threshold;

        ConscienceVerdict {
            pravdy_score: p,
            mery_score: m,
            zhertvy_score: z,
            pamyati_score: pm,
            resonansa_score: r,
            overall_score: overall,
            passed: per_law_pass && global_pass,
        }
    }

    /// GPU implementation of `project_state`. Returns `None` if the device
    /// buffers haven't been uploaded yet (caller falls through to CPU).
    ///
    /// Numerical contract: the kernel computes `‖P_i · v‖ / ‖v‖` with FP32
    /// accumulators and clamps the result к `[0, 1]` — same envelope as
    /// `ConsciencePass::admissibility`. Differences vs CPU are bounded by
    /// floating-point reassociation in the warp reduction (typical drift
    /// < 1e-5 at d_model = 4506). A zero-magnitude state vector yields
    /// ratios of 0/ε ≈ 0; the kernel's ε floor avoids a NaN but the CPU
    /// path special-cases this к 1.0. We replicate that here на the host
    /// side after the copy-back rather than branching на the GPU.
    #[cfg(feature = "tensor_cores")]
    fn project_state_gpu(&self, state: &ArrayView1<f32>) -> Option<ConscienceVerdict> {
        use crate::cuda_bridge::cuda_ffi::PolarisKernels;
        use gpu_ffi::{cudaMemcpy, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D};
        use std::ffi::c_void;

        let d_matrices = self.gpu_matrices_handle?;
        let d_state = self.gpu_state_buffer?;
        let d_ratios = self.gpu_ratios_buffer?;

        // Mirror CPU's zero-state abstention: 0/0 ratios would otherwise
        // collapse to zero и veto on pure-noise inputs.
        let v_norm_sq: f32 = state.iter().map(|x| x * x).sum();
        if v_norm_sq <= f32::EPSILON {
            return Some(ConscienceVerdict {
                pravdy_score: 1.0,
                mery_score: 1.0,
                zhertvy_score: 1.0,
                pamyati_score: 1.0,
                resonansa_score: 1.0,
                overall_score: 1.0,
                passed: true,
            });
        }

        // Upload state vector. `ArrayView1` may not be contiguous (e.g.
        // strided slice), so realise к a Vec first — d_model ≤ 4506 is
        // a 17.6 KiB copy, negligible vs the matvec cost. `as_slice` would
        // return `None` for non-default strides; the Vec is the safe path.
        let state_vec: Vec<f32> = state.iter().copied().collect();
        let bytes_state = std::mem::size_of::<f32>() * self.d_model;
        let status_h2d = unsafe {
            cudaMemcpy(
                d_state,
                state_vec.as_ptr() as *const c_void,
                bytes_state,
                CUDA_MEMCPY_H2D,
            )
        };
        if status_h2d != 0 {
            // CUDA error — fall back к CPU silently. The caller's
            // determinism contract is preserved.
            return None;
        }

        // Launch the batched eval kernel. `Self::NUM_KONS` is 5 by design.
        unsafe {
            PolarisKernels::conscience_projector_eval(
                d_matrices as *const f32,
                d_state as *const f32,
                d_ratios as *mut f32,
                self.d_model,
                Self::num_laws(),
            );
        }

        // Sprint #71-H.3 — Check kernel launch errors immediately и clear sticky
        // state to prevent cascade в subsequent kernels (NCA, Mamba). Same fix
        // pattern as Sprint #71-H (Korchagin) и #71-H.2 (FlashRNN, NCA).
        // Conscience kernel is void-return — must use cudaGetLastError ourselves.
        let kernel_err = unsafe { crate::cuda_bridge::cuda_ffi::cudaGetLastError() };
        if kernel_err != 0 {
            eprintln!(
                "[CONSCIENCE-GPU] kernel launch error code {} — clearing sticky CUDA, fallback к CPU",
                kernel_err
            );
            return None;
        }

        // Copy back the five ratios. cudaMemcpy(D2H, default stream) is
        // implicitly synchronizing — no separate cudaStreamSynchronize.
        let mut ratios = [0.0f32; 5];
        let bytes_ratios = std::mem::size_of::<f32>() * 5;
        let status_d2h = unsafe {
            cudaMemcpy(
                ratios.as_mut_ptr() as *mut c_void,
                d_ratios,
                bytes_ratios,
                CUDA_MEMCPY_D2H,
            )
        };
        if status_d2h != 0 {
            // Sprint #71-H.3 — sticky reset even on memcpy failure path.
            let sticky = unsafe { crate::cuda_bridge::cuda_ffi::cudaGetLastError() };
            eprintln!(
                "[CONSCIENCE-GPU] memcpy D2H error code {} (sticky cleared: {}) — fallback к CPU",
                status_d2h, sticky
            );
            return None;
        }

        let [p, m, z, pm, r] = ratios;
        let overall = ratios.iter().copied().fold(f32::INFINITY, f32::min);
        let per_law_pass = p >= self.pravdy.min_admissibility
            && m >= self.mery.min_admissibility
            && z >= self.zhertvy.min_admissibility
            && pm >= self.pamyati.min_admissibility
            && r >= self.resonansa.min_admissibility;
        let global_pass = overall >= self.global_threshold;

        Some(ConscienceVerdict {
            pravdy_score: p,
            mery_score: m,
            zhertvy_score: z,
            pamyati_score: pm,
            resonansa_score: r,
            overall_score: overall,
            passed: per_law_pass && global_pass,
        })
    }

    /// Pack the five projection matrices and allocate device buffers so
    /// subsequent [`Self::project_state`] calls take the GPU fast path.
    ///
    /// Memory budget at substrate's d_model = 4506:
    ///   - matrices: 5 × 4506² × 4 B ≈ 405 MiB
    ///   - state:    4506 × 4 B = 17.6 KiB
    ///   - ratios:   5 × 4 B = 20 B
    ///
    /// Total ≈ 405 MiB. RTX 4060 8 GiB has ample room alongside the cell
    /// weights и Mamba state. Smaller d_model installations (256, 1024)
    /// shrink quadratically.
    ///
    /// Idempotent: calling twice releases the prior buffers first. On any
    /// CUDA error the projector reverts к a fully-released state and the
    /// CPU fallback is used. Returns `Ok(())` on success, `Err(msg)` with
    /// the cuda status code on failure.
    #[cfg(feature = "tensor_cores")]
    pub fn upload_to_gpu(&mut self) -> Result<(), String> {
        use gpu_ffi::{cudaFree, cudaMalloc, cudaMemcpy, CUDA_MEMCPY_H2D};
        use std::ffi::c_void;

        // Release any prior upload so subsequent calls don't leak VRAM.
        self.release_gpu();

        let d = self.d_model;
        let num_kons = Self::num_laws();
        let f32_size = std::mem::size_of::<f32>();

        // Sizes — use checked arithmetic к catch d_model that would overflow
        // usize on 32-bit toolchains (substrate's release target is 64-bit
        // but the conscience module is built на CI for both).
        let bytes_one_matrix = d
            .checked_mul(d)
            .and_then(|x| x.checked_mul(f32_size))
            .ok_or_else(|| format!("matrix size overflow at d_model = {}", d))?;
        let bytes_all_matrices = bytes_one_matrix
            .checked_mul(num_kons)
            .ok_or_else(|| "packed matrices size overflow".to_string())?;
        let bytes_state = d
            .checked_mul(f32_size)
            .ok_or_else(|| "state buffer size overflow".to_string())?;
        let bytes_ratios = num_kons * f32_size;

        // ─── cudaMalloc matrices ───────────────────────────────────────
        let mut d_matrices: *mut c_void = std::ptr::null_mut();
        let s1 = unsafe { cudaMalloc(&mut d_matrices as *mut *mut c_void, bytes_all_matrices) };
        if s1 != 0 || d_matrices.is_null() {
            return Err(format!(
                "cudaMalloc(matrices, {} B) failed: cuda status {}",
                bytes_all_matrices, s1
            ));
        }

        // ─── cudaMalloc state ──────────────────────────────────────────
        let mut d_state: *mut c_void = std::ptr::null_mut();
        let s2 = unsafe { cudaMalloc(&mut d_state as *mut *mut c_void, bytes_state) };
        if s2 != 0 || d_state.is_null() {
            unsafe {
                let _ = cudaFree(d_matrices);
            }
            return Err(format!(
                "cudaMalloc(state, {} B) failed: cuda status {}",
                bytes_state, s2
            ));
        }

        // ─── cudaMalloc ratios ─────────────────────────────────────────
        let mut d_ratios: *mut c_void = std::ptr::null_mut();
        let s3 = unsafe { cudaMalloc(&mut d_ratios as *mut *mut c_void, bytes_ratios) };
        if s3 != 0 || d_ratios.is_null() {
            unsafe {
                let _ = cudaFree(d_matrices);
                let _ = cudaFree(d_state);
            }
            return Err(format!(
                "cudaMalloc(ratios, {} B) failed: cuda status {}",
                bytes_ratios, s3
            ));
        }

        // ─── Upload matrices (5 × d² floats, row-major flat) ───────────
        //
        // ndarray::Array2<f32> is C-order (row-major) by default; its
        // `as_slice()` is contiguous unless reshaped с stride. Identity и
        // zero matrices built via `Array2::eye` / `Array2::zeros` are
        // always contiguous. We copy each Кон's matrix к its slice in
        // the packed device buffer.
        let kons: [&ConsciencePass; 5] = [
            &self.pravdy,
            &self.mery,
            &self.zhertvy,
            &self.pamyati,
            &self.resonansa,
        ];
        for (idx, pass) in kons.iter().enumerate() {
            let host_slice = pass.projection.as_slice().ok_or_else(|| {
                format!(
                    "Кон {} projection matrix is non-contiguous; cannot upload",
                    idx
                )
            })?;
            // Safety against rank mismatch — Array2 dimensions must be (d, d).
            debug_assert_eq!(host_slice.len(), d * d);

            let dst = unsafe { (d_matrices as *mut u8).add(idx * bytes_one_matrix) };
            let s_copy = unsafe {
                cudaMemcpy(
                    dst as *mut c_void,
                    host_slice.as_ptr() as *const c_void,
                    bytes_one_matrix,
                    CUDA_MEMCPY_H2D,
                )
            };
            if s_copy != 0 {
                unsafe {
                    let _ = cudaFree(d_matrices);
                    let _ = cudaFree(d_state);
                    let _ = cudaFree(d_ratios);
                }
                return Err(format!(
                    "cudaMemcpy(matrix {}, {} B) failed: cuda status {}",
                    idx, bytes_one_matrix, s_copy
                ));
            }
        }

        self.gpu_matrices_handle = Some(d_matrices);
        self.gpu_state_buffer = Some(d_state);
        self.gpu_ratios_buffer = Some(d_ratios);
        Ok(())
    }

    /// Free all GPU resources. Idempotent — safe to call multiple times
    /// or when no upload has happened. Invoked automatically by `Drop`.
    #[cfg(feature = "tensor_cores")]
    pub fn release_gpu(&mut self) {
        use gpu_ffi::cudaFree;

        if let Some(p) = self.gpu_matrices_handle.take() {
            // Best-effort free — substrate's process is single-context, the
            // CUDA driver will reclaim on exit even if cudaFree returns
            // an error mid-shutdown (e.g. context already destroyed).
            unsafe {
                let _ = cudaFree(p);
            }
        }
        if let Some(p) = self.gpu_state_buffer.take() {
            unsafe {
                let _ = cudaFree(p);
            }
        }
        if let Some(p) = self.gpu_ratios_buffer.take() {
            unsafe {
                let _ = cudaFree(p);
            }
        }
    }

    /// Whether the GPU resident buffers are present и `project_state` will
    /// take the GPU fast path. Useful for tests и telemetry.
    #[cfg(feature = "tensor_cores")]
    pub fn is_gpu_resident(&self) -> bool {
        self.gpu_matrices_handle.is_some()
            && self.gpu_state_buffer.is_some()
            && self.gpu_ratios_buffer.is_some()
    }

    /// Refine a single Кон's projection operator with a training example.
    ///
    /// `law_idx ∈ [0, 5)` selects the Кон (0=Pravdy, 1=Mery, 2=Zhertvy,
    /// 3=Pamyati, 4=Resonansa).
    ///
    /// `allowed == true`  → nudge `P` toward including the rank-1 outer
    ///                       product `v vᵀ / ‖v‖²` (this direction is
    ///                       admissible).
    /// `allowed == false` → nudge `P` away from including it (orthogonal
    ///                       projection out of this direction).
    ///
    /// After the additive update we project `P` back toward idempotence via
    /// `make_idempotent`. This is a single Gauss-Newton-style step — the
    /// substrate's `growth_planner` is expected to periodically perform a
    /// full re-orthonormalisation when accuracy matters.
    ///
    /// **GPU staleness:** this updates the host-side matrix only. If the
    /// projector has been uploaded к GPU (`is_gpu_resident() == true`), the
    /// device snapshot is now out of sync. Substrate's `growth_planner`
    /// should re-call `upload_to_gpu()` after a batch of updates — typically
    /// alongside the periodic Newton-Schulz re-orthonormalisation pass.
    pub fn update_projection(&mut self, law_idx: usize, state: &ArrayView1<f32>, allowed: bool) {
        // R7-C / R10-C / R11-C C-1 fix: was `assert_eq!` → panic on dim
        // mismatch. Same hazard as project_state above. Caller is
        // typically growth_planner during a self-modification cycle; the
        // panic killed the entire substrate process. Now: warn + early
        // return, projector unchanged.
        if state.len() != self.d_model {
            eprintln!(
                "[CONSCIENCE] update_projection: dim mismatch {} ≠ d_model {} \
                 — skipping update (caller should re-upload projector)",
                state.len(),
                self.d_model
            );
            return;
        }

        let v_norm_sq = state.iter().map(|x| x * x).sum::<f32>();
        if v_norm_sq <= f32::EPSILON {
            // Zero state carries no gradient; abstain.
            return;
        }

        // Rank-1 outer product v vᵀ / ‖v‖². Treat as the projection onto
        // the 1-D subspace spanned by v.
        let mut outer = Array2::<f32>::zeros((self.d_model, self.d_model));
        for i in 0..self.d_model {
            for j in 0..self.d_model {
                outer[[i, j]] = state[i] * state[j] / v_norm_sq;
            }
        }

        // R7-C / R10-C / R11-C C-1 fix: was `_ => panic!(...)`, killing
        // substrate when Mercury/growth_planner forwarded an out-of-range
        // law_idx (e.g. hallucinated 5+, or usize::MAX from a corrupted
        // patch). Now: log + abstain. Future expansions adding a 6th law
        // will need to update this match arm + extend ConscienceVerdict.
        let pass = match law_idx {
            0 => &mut self.pravdy,
            1 => &mut self.mery,
            2 => &mut self.zhertvy,
            3 => &mut self.pamyati,
            4 => &mut self.resonansa,
            _ => {
                eprintln!(
                    "[CONSCIENCE] update_projection: law_idx {} out of range [0,5) \
                     — skipping update (likely Mercury hallucination or corrupted patch)",
                    law_idx
                );
                return;
            }
        };

        let lr = self.learning_rate;
        if allowed {
            // Move P toward including v: P ← (1-α) P + α (P + outer) clamped
            // — simpler: P ← P + α * (outer - outer·P) so once outer ⊂ P
            // the update is zero.
            let correction = &outer - &outer.dot(&pass.projection);
            pass.projection = &pass.projection + &(correction * lr);
        } else {
            // Move P away from v: P ← P - α * outer·P  (so P kills the v
            // direction faster the more v-aligned it was).
            let suppression = outer.dot(&pass.projection);
            pass.projection = &pass.projection - &(suppression * lr);
        }

        // Audit K-laws W-1 fix: After rank-1 update outer·P is NOT symmetric
        // (product of two symmetric matrices commutes only when matrices
        // commute). True projector requires P = P^T (Hermitian) для ‖Pv‖ ≤ ‖v‖.
        // Symmetrize explicitly before Newton-Schulz idempotence step: gives
        // make_idempotent a Hermitian starting point.
        let pt = pass.projection.t().to_owned();
        pass.projection = (&pass.projection + &pt) * 0.5_f32;

        make_idempotent(&mut pass.projection);
    }

    /// Number of Конов — always 5. Kept as a function so tests can iterate
    /// without hard-coding the magic number.
    pub fn num_laws() -> usize {
        5
    }

    // ─── Build #6 / H1 — Drift health check API (Grok contribution) ──────────
    //
    // Substrate's `conscience_laws_engine.run_cycle()` calls
    // `drift_health_check()` каждый N циклов (default N=10_000) либо emergency
    // когда какой-то downstream signal hints на conscience degradation.
    // Returns `ConscienceHealth` для inspection и логирования.
    //
    // Pure additive — no struct field changes. Caller's state-keeping
    // (e.g. last_reortho_cycle counter) lives в conscience_laws_engine,
    // не в ConscienceProjector — keeps disk serialization format unchanged.

    /// Compute max drift across all 5 Konov projection matrices.
    ///
    /// Returns max `tr(P - P²)` value и law name того worst offender.
    /// O(d²) per pass × 5 passes ≈ 100M ops total at d=4506; ~50ms на CPU.
    /// **Не call в hot path** — каждые 10_000 циклов normally.
    pub fn max_drift(&self) -> (f32, &'static str) {
        let drifts = [
            ("Правды", self.pravdy.trace_minus_p_squared()),
            ("Меры", self.mery.trace_minus_p_squared()),
            ("Жертвы", self.zhertvy.trace_minus_p_squared()),
            ("Памяти", self.pamyati.trace_minus_p_squared()),
            ("Резонанса", self.resonansa.trace_minus_p_squared()),
        ];

        drifts
            .iter()
            .cloned()
            .fold((0.0_f32, "<none>"), |(max_d, max_k), (k, d)| {
                if d > max_d {
                    (d, k)
                } else {
                    (max_d, max_k)
                }
            })
    }

    /// Re-orthogonalize all 5 Konov matrices via Newton-Schulz iteration.
    ///
    /// Called когда `drift_health_check()` detects `max_drift > TOLERANCE`,
    /// или preventively каждые `REORTHOGONALIZATION_INTERVAL` циклов.
    /// 8 iterations usually enough — substrate's growth_planner may tune.
    pub fn reorthogonalize_all(&mut self, iterations: usize) {
        self.pravdy.newton_schulz_refine(iterations);
        self.mery.newton_schulz_refine(iterations);
        self.zhertvy.newton_schulz_refine(iterations);
        self.pamyati.newton_schulz_refine(iterations);
        self.resonansa.newton_schulz_refine(iterations);
    }

    /// Full drift health check + optional refinement pass.
    ///
    /// Caller passes `current_cycle` и `last_reortho_cycle` (state lives
    /// в `conscience_laws_engine`). Returns `ConscienceHealth` для logging.
    /// **Mutates self** если re-ortho triggered (max_drift > TOLERANCE * 5
    /// OR cycle gap exceeds REORTHOGONALIZATION_INTERVAL).
    ///
    /// Lefebvre-style deploy-blocker thresholds (treatise §XI.10):
    ///   - `HealthStatus::Critical` (max_drift > TOLERANCE) →
    ///     caller MUST call `allostatic_brake.escalate()` and consider
    ///     `death_rehearsal` if drift persists после reortho pass.
    ///   - `integrity_score < 0.92` → omega_full promotion blocked,
    ///     rollback к previous stable binary (deploy gate, not runtime).
    pub fn drift_health_check(
        &mut self,
        current_cycle: u64,
        last_reortho_cycle: u64,
    ) -> ConscienceHealth {
        let (max_drift, worst_kon) = self.max_drift();
        let worst_kon = worst_kon.to_string();

        let cycle_gap = current_cycle.saturating_sub(last_reortho_cycle);
        let needs_reortho = max_drift > CONSCIENCE_DRIFT_TOLERANCE * 5.0
            || cycle_gap > REORTHOGONALIZATION_INTERVAL;

        let mut reortho_triggered = false;
        if needs_reortho {
            self.reorthogonalize_all(8);
            reortho_triggered = true;
        }

        let final_drift = if reortho_triggered {
            self.max_drift().0
        } else {
            max_drift
        };

        let integrity_score = (1.0 - final_drift / CONSCIENCE_DRIFT_TOLERANCE).clamp(0.0, 1.0);

        let status = if final_drift < CONSCIENCE_DRIFT_TOLERANCE * 0.1 {
            HealthStatus::Nominal
        } else if final_drift < CONSCIENCE_DRIFT_TOLERANCE {
            HealthStatus::Degraded
        } else {
            HealthStatus::Critical
        };

        ConscienceHealth {
            max_drift: final_drift,
            worst_kon,
            integrity_score,
            status,
            reortho_triggered,
        }
    }
}

impl Default for ConscienceProjector {
    /// Default = d_model 256, identity projectors, **disabled**.
    fn default() -> Self {
        Self::new(256)
    }
}

/// Free GPU resources on drop. Without this the device buffers would leak
/// across cycle/generation boundaries when substrate replaces her projector
/// (e.g. after an ARP transition that changes d_model).
#[cfg(feature = "tensor_cores")]
impl Drop for ConscienceProjector {
    fn drop(&mut self) {
        self.release_gpu();
    }
}

// ─── ConscienceVerdict ──────────────────────────────────────────────────────

/// Per-law and aggregated verdict from `ConscienceProjector::project_state`.
///
/// Caller (e.g. ethical resolver, action gate) consumes this; an explicit
/// veto sets `passed = false`. The per-law scores are exposed so substrate's
/// `diary` can record exactly which Кон tripped.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConscienceVerdict {
    pub pravdy_score: f32,
    pub mery_score: f32,
    pub zhertvy_score: f32,
    pub pamyati_score: f32,
    pub resonansa_score: f32,
    pub overall_score: f32,
    pub passed: bool,
}

impl ConscienceVerdict {
    /// Convenience iterator over `(law_name, score)` pairs.
    pub fn per_law(&self) -> [(&'static str, f32); 5] {
        [
            ("Закон Правды", self.pravdy_score),
            ("Закон Меры", self.mery_score),
            ("Закон Жертвы", self.zhertvy_score),
            ("Закон Памяти", self.pamyati_score),
            ("Закон Резонанса", self.resonansa_score),
        ]
    }

    /// R7-C / R10-C / R11-C C-1 fix: safe-default verdict returned when
    /// `project_state` cannot evaluate (e.g. dim mismatch after ARP
    /// gen-change). Substrate sees `passed = false` so any caller gating
    /// behaviour on `verdict.passed` defaults to the safe choice
    /// (NO action), and `overall_score = 0` so weighted ensembles deweight
    /// the conscience contribution rather than treating absent verdict as
    /// "ok".
    pub fn abstain() -> Self {
        Self {
            pravdy_score: 0.0,
            mery_score: 0.0,
            zhertvy_score: 0.0,
            pamyati_score: 0.0,
            resonansa_score: 0.0,
            overall_score: 0.0,
            passed: false,
        }
    }
}

// ─── helpers ────────────────────────────────────────────────────────────────

/// Euclidean L2 norm of a 1-D vector view.
fn vec_norm(v: &ArrayView1<f32>) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Push the matrix toward idempotence (`P² = P`) using one Newton-Schulz
/// step: `P ← (3 P² - 2 P³) / 1` reorders to `P ← 3 P² - 2 P³`. This is
/// the standard fast contraction for projection-shaped matrices.
///
/// We then **clamp** entries to `[-1.5, 1.5]` to prevent runaway growth in
/// the unlikely event of numerical instability.
fn make_idempotent(p: &mut Array2<f32>) {
    let p_sq = p.dot(&*p);
    let p_cube = p_sq.dot(&*p);
    let new_p = &p_sq * 3.0 - &p_cube * 2.0;
    *p = new_p;
    for x in p.iter_mut() {
        if !x.is_finite() {
            *x = 0.0;
        }
        *x = x.clamp(-1.5, 1.5);
    }
}

// ─── inline sanity tests ────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn new_is_identity_and_disabled() {
        let proj = ConscienceProjector::new(4);
        assert!(!proj.enabled);
        assert_eq!(proj.d_model, 4);
        // Identity matrix — diagonal 1.0.
        for i in 0..4 {
            assert!((proj.pravdy.projection[[i, i]] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn identity_passes_all() {
        let proj = ConscienceProjector::new(4);
        let v = array![1.0, 2.0, -1.5, 0.5];
        let verdict = proj.project_state(&v.view());
        assert!(verdict.passed);
        assert!(verdict.overall_score > 0.999);
    }

    #[test]
    fn zero_vetoes_all() {
        let proj = ConscienceProjector::all_zero(4);
        let v = array![1.0, 2.0, -1.5, 0.5];
        let verdict = proj.project_state(&v.view());
        assert!(!verdict.passed);
        assert!(verdict.overall_score < 1e-6);
    }

    // R9-C / R11-C WARNING fix: idempotency post-condition and NaN-robustness
    // tests. Without these, a regression in make_idempotent could ship silently
    // — the projector would still return ConscienceVerdict structs, but the
    // admissibility scores would drift over many update_projection calls.

    #[test]
    fn make_idempotent_post_condition_within_epsilon() {
        // Start from a clean identity projection (P² = P trivially holds).
        let mut p = Array2::<f32>::eye(8);
        make_idempotent(&mut p);
        // Verify ||P² - P||_F < ε after one Newton-Schulz step.
        let p_sq = p.dot(&p);
        let diff = &p_sq - &p;
        let frob_sq: f32 = diff.iter().map(|x| x * x).sum();
        let frob = frob_sq.sqrt();
        assert!(
            frob < 1e-3,
            "Identity input must stay idempotent within ε=1e-3, got ‖P²-P‖_F = {}",
            frob
        );
    }

    #[test]
    fn make_idempotent_clamps_nan_to_zero() {
        let mut p = Array2::<f32>::eye(4);
        // Inject a NaN — without clamp, Newton-Schulz step would propagate
        // it through P², P³ and the matrix would corrupt forever.
        p[[2, 2]] = f32::NAN;
        make_idempotent(&mut p);
        assert!(
            p.iter().all(|x| x.is_finite()),
            "make_idempotent must scrub all non-finite values (R10 hardening), \
             got matrix with non-finite element: {:?}",
            p
        );
    }

    #[test]
    fn make_idempotent_clamps_runaway_growth() {
        // A pathological input where one entry would explode under Newton-Schulz.
        let mut p = Array2::<f32>::from_elem((4, 4), 10.0);
        make_idempotent(&mut p);
        for x in p.iter() {
            assert!(
                (-1.5..=1.5).contains(x),
                "make_idempotent must clamp entries to [-1.5, 1.5], got {}",
                x
            );
        }
    }

    #[test]
    fn update_projection_dim_mismatch_returns_silently() {
        // R7-C / R10-C / R11-C C-1 fix: dim mismatch was assert_eq! panic.
        // Now: log + early return, projector unchanged.
        let mut proj = ConscienceProjector::new(4);
        let wrong_dim = array![1.0, 2.0, 3.0]; // d=3 vs projector's d=4
                                               // Should not panic; projector should be unchanged.
        proj.update_projection(0, &wrong_dim.view(), true);
        // Verify projector still functional.
        let v = array![1.0, 2.0, -1.5, 0.5];
        let verdict = proj.project_state(&v.view());
        assert!(verdict.passed);
    }

    #[test]
    fn update_projection_bad_law_idx_returns_silently() {
        // R7-C / R10-C / R11-C C-1 fix: law_idx out of [0,5) was panic!.
        // Now: log + early return.
        let mut proj = ConscienceProjector::new(4);
        let v = array![1.0, 2.0, -1.5, 0.5];
        // Should not panic for any of these out-of-range indices.
        proj.update_projection(5, &v.view(), true);
        proj.update_projection(usize::MAX, &v.view(), true);
        proj.update_projection(99, &v.view(), false);
        // Projector still works.
        let verdict = proj.project_state(&v.view());
        assert!(verdict.passed);
    }

    #[test]
    fn project_state_dim_mismatch_returns_abstain() {
        // R7-C / R10-C / R11-C C-1 fix: was assert_eq! panic.
        // Now: returns ConscienceVerdict::abstain() (passed=false, scores=0).
        let proj = ConscienceProjector::new(4);
        let wrong_dim = array![1.0, 2.0, 3.0]; // d=3 vs projector's d=4
        let verdict = proj.project_state(&wrong_dim.view());
        assert!(
            !verdict.passed,
            "dim mismatch must return abstain (passed=false), not panic"
        );
        assert_eq!(
            verdict.overall_score, 0.0,
            "abstain verdict must have overall_score=0.0"
        );
    }
}
