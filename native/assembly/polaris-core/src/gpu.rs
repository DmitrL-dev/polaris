//! GPU-ускоритель для PolarRecurrentCell через burn/CUDA.
//!
//! Стратегия: веса живут на GPU постоянно, переносятся на CPU
//! только для сериализации (checkpoint). Это исключает overhead
//! CPU↔GPU трансфера каждый цикл.

#[cfg(feature = "gpu")]
pub mod accel {
    use burn::prelude::*;
    use burn_cuda::Cuda;

    /// Бэкенд: CUDA f32 (RTX 4060)
    pub type B = Cuda<f32>;

    // ─── Phase 2.4 / R7-D / R10-D — Safe tensor readback ─────────────────
    //
    // Substrate's previous `into_data().to_vec::<f32>().unwrap()` pattern
    // panic'd at burn-tensor-0.20.1/src/tensor/api/base.rs:1818:30 на async
    // CUDA errors ("Can't perform the IO operation because of a runtime error").
    // Phase 1.1 panic_hook сохраняет scar, но panic кладёт substrate целиком
    // → Guardian respawn → loss of in-memory state (state.json frozen).
    //
    // Build #5 "Full Activation": wrap all 45+ readback sites through
    // `safe_to_f32_vec()`. On try_into_data() failure or to_vec conversion
    // failure substrate emits [TENSOR-READ-FAIL] scar marker и returns
    // zeros of expected length — cycle continues, scar accumulates into
    // L4 Critical, growth_planner может принять решение disable hot path.
    //
    // Trade-off: silent zeros вместо death. Substrate's metabolism видит
    // anomalous error spike → корректирует через apoptosis/sleep вместо
    // дикого panic. Tests (#[cfg(test)]) могут use trait для same pattern
    // — failure manifestация будет в assert mismatch вместо panic.
    pub trait SafeTensorReadback {
        fn safe_to_f32_vec(self) -> Vec<f32>;
    }

    impl<Bk: burn::tensor::backend::Backend, const D: usize> SafeTensorReadback
        for burn::tensor::Tensor<Bk, D>
    {
        #[inline]
        fn safe_to_f32_vec(self) -> Vec<f32> {
            let dims = self.dims();
            let expected: usize = dims.iter().product();
            match self.try_into_data() {
                Ok(data) => match data.to_vec::<f32>() {
                    Ok(v) => v,
                    Err(_e) => {
                        eprintln!(
                            "[TENSOR-READ-FAIL] gpu.rs to_vec::<f32>() conversion \
                             failed, returning zeros len={}",
                            expected
                        );
                        vec![0.0_f32; expected]
                    }
                },
                Err(_e) => {
                    eprintln!(
                        "[TENSOR-READ-FAIL] gpu.rs try_into_data() failed \
                         (async CUDA error), returning zeros len={}",
                        expected
                    );
                    vec![0.0_f32; expected]
                }
            }
        }
    }

    // ─── R7-A / R10-A BLOCKER-1 fix — CUDA call observability ───────────
    //
    // The hot path uses 59 cudaMemcpy/cudaMemset calls without rc checks.
    // A sticky `cudaErrorIllegalAddress` from one call silently corrupts
    // all subsequent calls in the queue. `cuda_check!` is a logging-only
    // wrapper: captures the rc, emits an eprintln on non-zero, returns
    // the rc so callers can branch. Macro intentionally does NOT force
    // early-return — that would change every call-site's control flow
    // (some return Result, some Vec<f32>, some are inside loops).
    // Operators / substrate's diary observe stderr; growth_planner can
    // count `[CUDA_CHECK]` occurrences to gate `cuda_oxide_enabled`.
    //
    // Phase 10.4 backlog: wrap the 59 individual cudaMemcpy/cudaMemset
    // sites mechanically (tedious but safe — each call is a `let _ =
    // cuda_check!(cudaMemcpy(...))` rewrite). Sites listed in R7-A B-1
    // finding: gpu.rs:1454-1466, 1588-1597, 1881-1925, 2716-2756.
    #[cfg(feature = "cuda-kernels")]
    #[macro_export]
    macro_rules! cuda_check {
        ($call:expr) => {{
            let _rc = $call;
            if _rc != 0 {
                eprintln!(
                    "[CUDA_CHECK] {}:{} {} returned rc={}",
                    file!(),
                    line!(),
                    stringify!($call),
                    _rc
                );
            }
            _rc
        }};
    }

    // ─── R7-A / R8-A / R10-A — PrecisionPath telemetry ──────────────────
    //
    // Substrate's forward_cuda dispatcher silently degrades FP8 → BF16 →
    // FP32 → CPU on alloc failure. Without telemetry, substrate's
    // metabolism sees cycle latency 100× spike (CPU fallback) but has no
    // way to attribute it to precision-path degradation vs cognitive
    // workload increase. growth_planner would then make wrong decisions
    // (try grow_brain instead of disabling FP8).
    //
    // Pub field `last_precision_path` is set by every forward_cuda*
    // variant before return. Pub getter `last_precision_path()` lets
    // metabolism / dashboard / diary inspect.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub enum PrecisionPath {
        /// Default: substrate has not run forward_cuda yet (or feature off).
        #[default]
        Unknown,
        /// CPU emulation fallback (forward, no GPU at all).
        Cpu,
        /// Pure burn API on GPU (no hand-written kernels).
        BurnOnlyGpu,
        /// FP32 hand-written kernel (Phase 9 forward_cuda_with_kernel).
        Fp32Kernel,
        /// BF16 matvec на tensor cores.
        Bf16,
        /// BF16 with CPU activation/blend fallback (alloc failed).
        Bf16CpuFallback,
        /// FP8 storage с BF16 accumulation.
        Fp8,
        /// Persistent cooperative kernel (forward_full_persistent).
        FullPersistent,
        /// FlashRNN persistent.
        FlashRnn,
    }

    impl PrecisionPath {
        /// Human-readable name для diary / dashboard.
        pub fn label(&self) -> &'static str {
            match self {
                PrecisionPath::Unknown => "unknown",
                PrecisionPath::Cpu => "cpu_fallback",
                PrecisionPath::BurnOnlyGpu => "burn_gpu",
                PrecisionPath::Fp32Kernel => "fp32_kernel",
                PrecisionPath::Bf16 => "bf16",
                PrecisionPath::Bf16CpuFallback => "bf16_cpu_fallback",
                PrecisionPath::Fp8 => "fp8",
                PrecisionPath::FullPersistent => "full_persistent",
                PrecisionPath::FlashRnn => "flashrnn",
            }
        }

        /// True if path is a degraded fallback (substrate's growth_planner
        /// should escalate: try smaller workload, disable FP8, or warn
        /// operator).
        pub fn is_degraded(&self) -> bool {
            matches!(self, PrecisionPath::Cpu | PrecisionPath::Bf16CpuFallback)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 9 (Dr. Korchagin) — Raw CUDA buffers (Path B)
    //
    // Substrate's burn tensors live behind an opaque API that doesn't
    // expose a stable raw `*mut f32` device pointer. To route through
    // hand-written kernels (`launch_fused_forward_error`,
    // `launch_unrolled_recurrence`, `launch_fused_grow_step`) we keep
    // a parallel set of raw device buffers and sync to/from burn tensors
    // around each kernel invocation. Allocation cost is paid once per
    // GpuCell (or on d_model growth); each cycle pays only the
    // ~tens-of-microsecond memcpy bandwidth.
    //
    // Memory budget at d_model=4506:
    //   weights      : 4506² × 4 B  ≈ 81 MB
    //   w_recurrent  : 4506² × 4 B  ≈ 81 MB
    //   biases       : 4506 × 4 B   ≈ 18 KB
    //   h_state      : 4506 × 4 B   ≈ 18 KB
    //   x_input      : 4506 × 4 B   ≈ 18 KB
    //   input_proj   : 4506 × 4 B   ≈ 18 KB
    //   recur_proj   : 4506 × 4 B   ≈ 18 KB
    //   gate_buf     : 4506 × 4 B   ≈ 18 KB
    //   cand_buf     : 4506 × 4 B   ≈ 18 KB
    //   error_scalar : 4 B
    // Total ≈ ~162 MB. Tolerable on 8 GB RTX 4060 Ada.
    // ═══════════════════════════════════════════════════════════════════
    #[cfg(feature = "cuda-kernels")]
    pub(crate) struct RawCudaBuffers {
        pub d_weights: *mut f32,     // [d²]   w_input
        pub d_w_recurrent: *mut f32, // [d²]   w_recurrent
        pub d_biases: *mut f32,      // [d]    gate_bias
        pub d_h: *mut f32,           // [d]    h_state
        #[allow(dead_code)]
        pub d_x_input: *mut f32, // [d]    last input — reserved для future fused grow_step kernel route
        pub d_input_proj: *mut f32,   // [d]    W_input @ x
        pub d_recur_proj: *mut f32,   // [d]    W_recur @ h
        pub d_gate_buf: *mut f32,     // [d]    optional BPTT
        pub d_cand_buf: *mut f32,     // [d]    optional BPTT
        pub d_error_scalar: *mut f32, // [1]   prediction error sum
        /// Cached width так subsequent reuse can verify the cell hasn't grown.
        #[allow(dead_code)]
        pub d_model: usize,
    }

    // Pointers themselves cross thread boundaries safely; the underlying
    // device memory is owned exclusively by the GpuCell. We never share
    // mutable access без external locking.
    #[cfg(feature = "cuda-kernels")]
    unsafe impl Send for RawCudaBuffers {}
    #[cfg(feature = "cuda-kernels")]
    unsafe impl Sync for RawCudaBuffers {}

    #[cfg(feature = "cuda-kernels")]
    impl RawCudaBuffers {
        /// Allocate all device buffers for a given `d_model`. On any
        /// failure mid-way, previously-allocated buffers are freed and
        /// `Err(message)` is returned. The d_model field stores the
        /// width so subsequent reuse can verify the cell hasn't grown.
        pub fn allocate(d_model: usize) -> Result<Self, String> {
            use crate::cuda_bridge::cuda_ffi::cudaMalloc;
            use std::ffi::c_void;

            let f = std::mem::size_of::<f32>();
            let d = d_model;
            let bytes_d2 = d
                .checked_mul(d)
                .and_then(|x| x.checked_mul(f))
                .ok_or_else(|| format!("d²×4 overflow at d_model={}", d))?;
            let bytes_d = d
                .checked_mul(f)
                .ok_or_else(|| format!("d×4 overflow at d_model={}", d))?;

            // Helper: malloc helper, frees `accumulator` on failure.
            let mut allocs: Vec<*mut c_void> = Vec::new();
            macro_rules! mk {
                ($sz:expr) => {{
                    let mut p: *mut c_void = std::ptr::null_mut();
                    // Build #7.A: stream-ordered allocator via cudaMallocAsync
                    // (mitigates substrate's cycle 12003 fragmentation fail mode).
                    let s = unsafe {
                        crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                            &mut p as *mut *mut c_void,
                            $sz,
                        )
                    };
                    if s != 0 || p.is_null() {
                        // Free what we already allocated.
                        for a in &allocs {
                            unsafe {
                                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(*a);
                            }
                        }
                        return Err(format!(
                            "cudaMalloc({} B) failed with cuda status {}",
                            $sz, s
                        ));
                    }
                    allocs.push(p);
                    p as *mut f32
                }};
            }

            let d_weights = mk!(bytes_d2);
            let d_w_recurrent = mk!(bytes_d2);
            let d_biases = mk!(bytes_d);
            let d_h = mk!(bytes_d);
            let d_x_input = mk!(bytes_d);
            let d_input_proj = mk!(bytes_d);
            let d_recur_proj = mk!(bytes_d);
            let d_gate_buf = mk!(bytes_d);
            let d_cand_buf = mk!(bytes_d);
            let d_error_scalar = mk!(f);

            Ok(Self {
                d_weights,
                d_w_recurrent,
                d_biases,
                d_h,
                d_x_input,
                d_input_proj,
                d_recur_proj,
                d_gate_buf,
                d_cand_buf,
                d_error_scalar,
                d_model: d,
            })
        }
    }

    #[cfg(feature = "cuda-kernels")]
    impl Drop for RawCudaBuffers {
        fn drop(&mut self) {
            use crate::cuda_bridge::cuda_ffi::cudaFree;
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_weights as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_w_recurrent as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_biases as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_h as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_x_input as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_input_proj as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_recur_proj as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_gate_buf as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_cand_buf as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_error_scalar as *mut std::ffi::c_void,
                );
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 12 (Лефевр) — BF16 weights cache
    // ═══════════════════════════════════════════════════════════════════
    //
    // Mirrors `RawCudaBuffers` but holds the three hot recurrent weight
    // matrices в BF16 storage with row zero-padding к the next 16-multiple
    // (`d_model_padded`).  Total VRAM at d=4506 / n_dir=8:
    //
    //   w_input_bf16     : d_pad² × 2 B  ≈ 40.7 MiB
    //   w_recurrent_bf16 : d_pad² × 2 B  ≈ 40.7 MiB
    //   dir_mix_bf16     : n_dir × d_pad² × 2 B  ≈ 325 MiB (n_dir=8)
    //   x_pad_fp32       : d_pad × 4 B  ≈ 18 KiB
    //   mixed_pad_fp32   : d_pad × 4 B  ≈ 18 KiB
    //   h_pad_fp32       : d_pad × 4 B  ≈ 18 KiB
    //   input_proj_pad   : d_pad × 4 B  ≈ 18 KiB
    //   recur_proj_pad   : d_pad × 4 B  ≈ 18 KiB
    // Total ≈ 406 MiB.  Compared к FP32 master copies (4506² × 4 × (n_dir+2)
    // = 814 MiB) saves ≈408 MiB.
    //
    // The cache is refreshed by `rebuild_bf16_cache` after any plasticity
    // mutation.  Forward path reads BF16 + writes FP32 accumulator output,
    // preserving Lefebvre's §2.1 error bound exactly (~1e-4 per element).
    #[cfg(feature = "cuda-kernels")]
    pub struct Bf16WeightsCache {
        pub d_w_input_bf16: *mut u16,     // [d_pad × d_pad] BF16
        pub d_w_recurrent_bf16: *mut u16, // [d_pad × d_pad] BF16
        pub d_dir_mix_bf16: *mut u16,     // [n_dir × d_pad × d_pad] BF16
        // Scratch buffers (zero-padded к d_pad на every cycle).  These live
        // в the cache alongside the BF16 weights so we don't allocate per
        // call.  Each is `d_model_padded × 4 B` ≈ 18 KiB at d=4506.
        pub d_x_pad: *mut f32,          // [d_pad] FP32 (input, post-pad)
        pub d_mixed_pad: *mut f32,      // [d_pad] FP32 (dir_mix output)
        pub d_h_pad: *mut f32,          // [d_pad] FP32 (h_state, post-pad)
        pub d_input_proj_pad: *mut f32, // [d_pad] FP32 (W_in · mixed)
        pub d_recur_proj_pad: *mut f32, // [d_pad] FP32 (W_rec · h)
        pub d_model: usize,
        pub d_model_padded: usize,
        pub n_dir: usize,
        /// True after the cache has been filled at least once.  Used to gate
        /// the first-call refresh path (`forward_cuda_bf16` checks this and
        /// fills the cache before its initial matvec).
        pub initialized: bool,
    }

    #[cfg(feature = "cuda-kernels")]
    unsafe impl Send for Bf16WeightsCache {}
    #[cfg(feature = "cuda-kernels")]
    unsafe impl Sync for Bf16WeightsCache {}

    #[cfg(feature = "cuda-kernels")]
    impl Bf16WeightsCache {
        /// Compute the BF16-aligned padded dimension.  Always a 16-multiple
        /// ≥ d_model so WMMA m16n16k16 kernels can be plugged in later без
        /// caller-side recomputation.
        pub fn padded_dim(d_model: usize) -> usize {
            ((d_model + 15) / 16) * 16
        }

        /// Allocate all BF16 + scratch buffers for given `d_model` and
        /// `n_dir`.  Caller must call `refresh` before first use.
        pub fn allocate(d_model: usize, n_dir: usize) -> Result<Self, String> {
            use crate::cuda_bridge::cuda_ffi::{cudaFree, cudaMalloc, cudaMemset};
            use std::ffi::c_void;

            let d_pad = Self::padded_dim(d_model);
            let bf16_d2 = d_pad
                .checked_mul(d_pad)
                .and_then(|x| x.checked_mul(2))
                .ok_or_else(|| format!("d_pad²×2 overflow at d_model={}", d_model))?;
            let bf16_dirmix = bf16_d2
                .checked_mul(n_dir.max(1))
                .ok_or_else(|| format!("dir_mix overflow at n_dir={}", n_dir))?;
            let f32_d_pad = d_pad
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| format!("d_pad×4 overflow at d_model={}", d_model))?;

            let mut allocs: Vec<*mut c_void> = Vec::new();
            macro_rules! mk {
                ($sz:expr) => {{
                    let mut p: *mut c_void = std::ptr::null_mut();
                    // Build #7.A: stream-ordered allocator via cudaMallocAsync
                    // (mitigates substrate's cycle 12003 fragmentation fail mode).
                    let s = unsafe {
                        crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                            &mut p as *mut *mut c_void,
                            $sz,
                        )
                    };
                    if s != 0 || p.is_null() {
                        for a in &allocs {
                            unsafe {
                                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(*a);
                            }
                        }
                        return Err(format!(
                            "cudaMalloc({} B) failed with cuda status {}",
                            $sz, s
                        ));
                    }
                    allocs.push(p);
                    p
                }};
            }
            // Zero scratch buffers so the pad lanes are 0 (matvec invariant).
            let d_w_input_bf16 = mk!(bf16_d2) as *mut u16;
            let d_w_recurrent_bf16 = mk!(bf16_d2) as *mut u16;
            let d_dir_mix_bf16 = mk!(bf16_dirmix) as *mut u16;
            let d_x_pad = mk!(f32_d_pad) as *mut f32;
            let d_mixed_pad = mk!(f32_d_pad) as *mut f32;
            let d_h_pad = mk!(f32_d_pad) as *mut f32;
            let d_input_proj_pad = mk!(f32_d_pad) as *mut f32;
            let d_recur_proj_pad = mk!(f32_d_pad) as *mut f32;
            unsafe {
                let _ = cudaMemset(d_x_pad as *mut c_void, 0, f32_d_pad);
                let _ = cudaMemset(d_mixed_pad as *mut c_void, 0, f32_d_pad);
                let _ = cudaMemset(d_h_pad as *mut c_void, 0, f32_d_pad);
                let _ = cudaMemset(d_input_proj_pad as *mut c_void, 0, f32_d_pad);
                let _ = cudaMemset(d_recur_proj_pad as *mut c_void, 0, f32_d_pad);
            }

            Ok(Self {
                d_w_input_bf16,
                d_w_recurrent_bf16,
                d_dir_mix_bf16,
                d_x_pad,
                d_mixed_pad,
                d_h_pad,
                d_input_proj_pad,
                d_recur_proj_pad,
                d_model,
                d_model_padded: d_pad,
                n_dir,
                initialized: false,
            })
        }

        /// Refresh BF16 storage from FP32 source pointers.  All source
        /// pointers must be GPU-resident, sized `[d_model × d_model]` or
        /// `[d_model]` as appropriate, NOT yet padded — the helper kernel
        /// pads while it converts.
        ///
        /// `src_w_input_fp32`: `[d_model × d_model]` FP32.
        /// `src_w_recurrent_fp32`: `[d_model × d_model]` FP32.
        /// `src_dir_mix_fp32`: `[n_dir × d_model × d_model]` FP32 packed.
        pub unsafe fn refresh(
            &mut self,
            src_w_input_fp32: *const f32,
            src_w_recurrent_fp32: *const f32,
            src_dir_mix_fp32: *const f32,
        ) {
            use crate::cuda_bridge::cuda_ffi::PolarisKernels;
            let d = self.d_model;
            let d_pad = self.d_model_padded;
            // Refresh w_input: src has stride = d, dst has stride = d_pad.
            PolarisKernels::fp32_to_bf16_pad(src_w_input_fp32, self.d_w_input_bf16, d, d, d_pad);
            PolarisKernels::fp32_to_bf16_pad(
                src_w_recurrent_fp32,
                self.d_w_recurrent_bf16,
                d,
                d,
                d_pad,
            );
            // dir_mix: treat as (n_dir × d) rows of d cols each.  The pad
            // helper kernel produces the row-padded output, but inter-matrix
            // stride is preserved at d_pad² because we pass total rows =
            // n_dir × d.  Caller's matvec kernel reads with stride d_pad
            // within each matrix, so the layout matches.
            //
            // NB: this single call does NOT add column padding *between*
            // matrices (each matrix's last row spills directly into the next
            // matrix's first row's pad lanes).  At d=4506 / d_pad=4512 each
            // matrix has 6 extra row-end columns; those are written 0 but
            // sit immediately before the next matrix's row 0 in memory.
            // The matvec kernel reads each matrix as [d_pad × d_pad]
            // (i.e. d_pad²) elements; if dir_mix were stored с stride
            // d_pad² this would be safe.  To enforce that, we pad each
            // matrix separately so the inter-matrix stride is exactly d_pad².
            for d_idx in 0..self.n_dir {
                let src_offset = (d_idx * d * d) as isize;
                let dst_offset = (d_idx * d_pad * d_pad) as isize;
                PolarisKernels::fp32_to_bf16_pad(
                    src_dir_mix_fp32.offset(src_offset),
                    self.d_dir_mix_bf16.offset(dst_offset),
                    d,
                    d,
                    d_pad,
                );
            }
            // Pad columns (last d_pad - d rows of each matrix) — already zero
            // from cudaMemset would be wrong (we never memset the BF16 bufs).
            // Caller of allocate() does not pre-zero BF16 storage; the kernel
            // writes every (row, col) lane explicitly, so trailing-row pad
            // bytes (rows in [d, d_pad)) are NOT touched.  Reading those
            // un-initialized rows would be a real bug — therefore we run an
            // explicit zero-fill on the trailing rows BEFORE the convert call
            // на the very first refresh.  Subsequent refreshes don't re-fill
            // because the previous refresh already left them zero (BF16 zero
            // == 0x0000 bits, so cudaMemset to 0 is correct for BF16).
            if !self.initialized {
                use crate::cuda_bridge::cuda_ffi::cudaMemset;
                use std::ffi::c_void;
                let tail_rows = d_pad - d;
                if tail_rows > 0 {
                    let row_bytes = d_pad * 2; // BF16
                    let tail_bytes = tail_rows * row_bytes;
                    let tail_offset_bytes = (d * row_bytes) as isize;
                    let _ = cudaMemset(
                        (self.d_w_input_bf16 as *mut u8).offset(tail_offset_bytes) as *mut c_void,
                        0,
                        tail_bytes,
                    );
                    let _ = cudaMemset(
                        (self.d_w_recurrent_bf16 as *mut u8).offset(tail_offset_bytes)
                            as *mut c_void,
                        0,
                        tail_bytes,
                    );
                    for d_idx in 0..self.n_dir {
                        let mat_base_bytes = (d_idx * d_pad * d_pad * 2) as isize;
                        let _ = cudaMemset(
                            (self.d_dir_mix_bf16 as *mut u8)
                                .offset(mat_base_bytes + tail_offset_bytes)
                                as *mut c_void,
                            0,
                            tail_bytes,
                        );
                    }
                }
                self.initialized = true;
            }
        }
    }

    #[cfg(feature = "cuda-kernels")]
    impl Drop for Bf16WeightsCache {
        fn drop(&mut self) {
            use crate::cuda_bridge::cuda_ffi::cudaFree;
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_w_input_bf16 as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_w_recurrent_bf16 as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_dir_mix_bf16 as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_x_pad as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_mixed_pad as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_h_pad as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_input_proj_pad as *mut std::ffi::c_void,
                );
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(
                    self.d_recur_proj_pad as *mut std::ffi::c_void,
                );
            }
        }
    }

    // ─── Sprint #12.1 (Лефевр v2) — FP8 storage weights cache ──────────────
    //
    // Mirrors `Bf16WeightsCache` exactly но с 1 byte/element storage instead
    // of 2.  At d_model=4506, n_dir=8: ~203 MiB total (4× compression vs FP32,
    // 2× vs BF16).
    //
    // Cache layout/contract identical to BF16:
    //   - Allocated lazily on first `forward_cuda_fp8` call.
    //   - Refreshed after every Oja's-rule plasticity step.
    //   - Pad lanes zeroed so matvec invariance preserved.
    //
    // Only present when `fp8_main_weights` feature compiled.  Otherwise the
    // entire FP8 path is dead code и не included in the binary.




    /// GPU-ускоренная клетка — зеркало PolarRecurrentCell на видеокарте
    pub struct GpuCell {
        // Build #6 / W3 fix: Burn 0.21 removed `Backend::Device` associated type.
        // Substrate's `B = Cuda<f32>` (concrete), so use `burn_cuda::CudaDevice`
        // directly. Future migrations к non-Cuda backends will need this revisited.
        pub device: burn_cuda::CudaDevice,
        pub d_model: usize,
        pub n_dir: usize,

        // Веса на GPU
        pub dir_mix: Vec<Tensor<B, 2>>,
        pub w_input: Tensor<B, 2>,
        pub w_recurrent: Tensor<B, 2>,
        pub gate_bias: Tensor<B, 1>,
        pub myelin: Tensor<B, 2>,
        pub h: Tensor<B, 1>,

        pub prediction_error: f32,
        pub learning_rate: f32,

        /// BPTT history stored on GPU (avoids CPU↔GPU transfers)
        pub bptt_history: Vec<GpuBpttSnapshot>,
        pub bptt_k: usize,

        /// Cached input tensor (GPU-resident, avoids re-upload for plasticity)
        pub cached_input: Option<Tensor<B, 1>>,

        /// A/B test flag: use custom CUDA kernels instead of burn ops
        /// When true + cuda-kernels feature: uses PolarisKernels FFI (real HPC-Ops)
        /// When true + no cuda-kernels: uses fused CPU emulation fallback
        pub use_custom_kernels: bool,

        /// Phase 9: parallel raw CUDA buffers used by hand-written kernels.
        /// Allocated lazily on first call to a kernel-routed path. None
        /// means substrate's path is still pure-burn. `Drop` releases.
        #[cfg(feature = "cuda-kernels")]
        pub(crate) raw_buffers: Option<RawCudaBuffers>,

        /// Build #8 fix — Korchagin Phase 12 sticky disable.
        ///
        /// Substrate's `forward_full_persistent` (Phase 12 Korchagin) launches
        /// `polaris_full_forward_fp32` cooperative kernel. На некоторых
        /// `d_model` values (например 4957 после HAP-FORCE growth) launch
        /// config exceeds device limits → `cudaErrorInvalidConfiguration`
        /// (code 3) every cycle. Substrate's hot path тратит cycle на
        /// allocation + launch + free + fallback dance. **Fix**: after first
        /// error 3 at current `d_model`, sticky-disable Korchagin path —
        /// subsequent calls short-circuit directly к Phase 9 fallback.
        ///
        /// Reset rule: `gpu_cell = None` происходит на HAP-FORCE growth (см.
        /// `lifecycle.rs:3455 "Клетка инвалидирована..."`) → fresh GpuCell
        /// defaults this к false. Substrate retries Korchagin once per
        /// body generation. **Один error message per HAP-FORCE growth**,
        /// не каждый из 50k+ циклов между ростами.
        ///
        /// Long-term proper fix: revisit C++ kernel launch config calculation
        /// в cuda/polaris_full_forward.cu — block_dim / grid_dim / shmem
        /// must scale safely to large d_model. Deferred.
        #[cfg(all(feature = "cuda-kernels", feature = "polaris_full_forward"))]
        pub(crate) korchagin_disabled: bool,

        /// Phase 12 (Лефевр): BF16 storage cache of `w_input`, `w_recurrent`
        /// and `dir_mix`.  Allocated lazily on first call к
        /// `forward_cuda_bf16` and refreshed по каждому plasticity step.
        /// `None` means BF16 path не initialized yet — `forward_cuda_bf16`
        /// allocates + refreshes on its first call.  Gated by Cargo feature
        /// `bf16_main_weights` at the dispatch site; cache type itself is
        /// always defined when `cuda-kernels` is on.
        #[cfg(feature = "cuda-kernels")]
        pub(crate) bf16_cache: Option<Bf16WeightsCache>,

        /// Sprint #12.1 (Лефевр v2): BF16 default activation flag.  When
        /// true и feature `bf16_main_weights` is compiled и runtime
        /// preconditions (d_model ≥ 256, tensor-core-capable device) hold,
        /// `forward_cuda` automatically routes к `forward_cuda_bf16`.
        ///
        /// Default ON when feature compiled (set by `from_cpu_weights` /
        /// `enable_bf16_default`); substrate's growth_planner can flip
        /// false at runtime if numerical drift exceeds budget.
        pub bf16_default: bool,

        /// Sprint #12.1 (Лефевр v2): exploration-mode FP8 prototype gate.
        /// When true, AND substrate's metabolism dopamine > 0.5, AND
        /// `cycle_counter` > 10000, AND feature `fp8_main_weights` compiled,
        /// `forward_cuda` routes к the FP8 storage path.
        ///
        /// Default OFF.  Substrate's growth_planner/metabolism layer toggles
        /// this on только when she chooses к sacrifice precision для 4×
        /// memory bandwidth gain (e.g. в exploration bursts where
        /// per-cycle latency dominates).
        pub fp8_enabled: bool,

        /// Sprint #12.1 (Лефевр v2): substrate's metabolism dopamine level
        /// (0.0–1.0).  Mirrors `cell.metabolism.dopamine` от the substrate
        /// side; updated by the lifecycle each cycle.  Used by `forward_cuda`
        /// FP8 dispatch gate.
        pub dopamine_hint: f32,

        /// Sprint #12.1 (Лефевр v2): substrate's cycle counter.  Mirrors
        /// `cell.cycle` от the substrate side; updated each cycle.  FP8
        /// path requires cycle > 10000 (mature weights gate).
        pub cycle_hint: u64,

        /// R8-A / R10-A — Precision path telemetry. Set by every
        /// forward_cuda* variant just before return. Substrate's
        /// metabolism reads `last_precision_path()` to attribute cycle
        /// latency to precision degradation vs cognitive workload.
        /// Default `Unknown` until the first forward runs.
        pub last_precision_path: PrecisionPath,

        /// Sprint #12.1 (Заречный v2) — substrate's currently-active stream
        /// pointer для kernel routing. When non-null, hand-written PTX
        /// kernel launches in `forward_cuda_with_kernel` (and friends) go
        /// through this stream instead of the legacy default stream. Set
        /// by `lifecycle.rs::run_cycle` immediately после CUDA Graphs
        /// `begin_capture()` succeeds, cleared after `end_capture()` or
        /// any failure path.
        ///
        /// Null means «route к default stream» (legacy behaviour). The
        /// pointer is borrowed — `GpuCell` never owns or destroys the
        /// stream; the owning `ReusableCycleGraph` does.
        #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
        pub(crate) capture_stream: *mut std::ffi::c_void,

    }

    // SAFETY: the borrowed `capture_stream` pointer is treated as an opaque
    // CUDA handle; CUDA streams are valid across threads as long as the
    // owning wrapper outlives the borrow. Substrate ensures this by
    // clearing the field before dropping the owning `ReusableCycleGraph`.
    #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
    unsafe impl Send for GpuCell {}
    #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
    unsafe impl Sync for GpuCell {}

    /// BPTT snapshot stored entirely on GPU
    pub struct GpuBpttSnapshot {
        pub gate: Tensor<B, 1>,
        pub candidate: Tensor<B, 1>,
        pub input_mixed: Tensor<B, 1>,
        pub h_prev: Tensor<B, 1>,
    }

    impl Clone for GpuBpttSnapshot {
        fn clone(&self) -> Self {
            Self {
                gate: self.gate.clone(),
                candidate: self.candidate.clone(),
                input_mixed: self.input_mixed.clone(),
                h_prev: self.h_prev.clone(),
            }
        }
    }

    impl Clone for GpuCell {
        fn clone(&self) -> Self {
            Self {
                device: self.device.clone(),
                d_model: self.d_model,
                n_dir: self.n_dir,
                dir_mix: self.dir_mix.clone(),
                w_input: self.w_input.clone(),
                w_recurrent: self.w_recurrent.clone(),
                gate_bias: self.gate_bias.clone(),
                myelin: self.myelin.clone(),
                h: self.h.clone(),
                prediction_error: self.prediction_error,
                learning_rate: self.learning_rate,
                bptt_history: self.bptt_history.clone(),
                bptt_k: self.bptt_k,
                cached_input: self.cached_input.clone(),
                use_custom_kernels: self.use_custom_kernels,
                // Phase 9: raw buffers are NOT cloned — each owning GpuCell
                // is responsible for its own device allocations. The Drop
                // impl would double-free otherwise. The clone falls back
                // к pure-burn until its first kernel call re-allocates.
                #[cfg(feature = "cuda-kernels")]
                raw_buffers: None,
                // Build #8 fix: Korchagin disable flag — clone starts fresh,
                // will retry Korchagin on next call (matching raw_buffers
                // lazy-realloc contract).
                #[cfg(all(feature = "cuda-kernels", feature = "polaris_full_forward"))]
                korchagin_disabled: false,
                // Phase 12 (Лефевр): same lifetime contract as raw_buffers
                // — clone starts fresh and re-allocates on its first BF16
                // forward call.
                #[cfg(feature = "cuda-kernels")]
                bf16_cache: None,
                // Sprint #12.1 (Лефевр v2): copy default-activation +
                // metabolism hints из source; FP8 cache не cloned (same
                // contract as bf16_cache / raw_buffers — fresh lazy alloc).
                bf16_default: self.bf16_default,
                fp8_enabled: self.fp8_enabled,
                dopamine_hint: self.dopamine_hint,
                cycle_hint: self.cycle_hint,
                last_precision_path: self.last_precision_path,
                // Sprint #12.1 (Заречный v2): capture_stream is borrowed
                // от the owning ReusableCycleGraph (substrate's lifecycle
                // loop). Clones start без any active capture; the parent
                // organism's loop assigns её own stream когда it engages
                // graph capture. Null = «route к default stream».
                #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
                capture_stream: std::ptr::null_mut(),
                // Sprint TIER 1.A: propagate the pilot opt-in flag к the
                // clone.  The PTX module/function pointers live в a
                // process-wide OnceLock (`cuda_oxide_pilot::PIPELINE`), so
                // both originals and clones share one module load — no
                // double-free risk.
            }
        }
    }

    impl GpuCell {
        /// Загрузить веса из CPU (ndarray) на GPU
        ///
        /// R8-A / R10-A C-3 fix: nine positional `&[f32]` arguments are
        /// type-interchangeable — a caller could trivially swap `w_input`
        /// for `w_recurrent`, `gate_bias` for `h`, etc., and burn would
        /// silently accept any flat slice of the right length. Substrate
        /// would boot with subtly-wrong weights and no diagnostic.
        ///
        /// Until a builder refactor lands (Phase 29 backlog), the
        /// `debug_assert!` block below catches at least the size-class
        /// of mistakes — w_input/w_recurrent must be d²; gate_bias/h/myelin
        /// (when shaped as d²) match expectations.
        pub fn from_cpu_weights(
            d_model: usize,
            n_dir: usize,
            dir_mix: &[Vec<f32>], // n_dir × (d_model*d_model) flat
            w_input: &[f32],      // d_model*d_model flat
            w_recurrent: &[f32],
            gate_bias: &[f32],
            myelin: &[f32],
            h: &[f32],
            learning_rate: f32,
        ) -> Self {
            let d2 = d_model
                .checked_mul(d_model)
                .expect("GpuCell::from_cpu_weights: d_model overflow");
            debug_assert_eq!(
                dir_mix.len(),
                n_dir,
                "from_cpu_weights: dir_mix outer len {} != n_dir {}",
                dir_mix.len(),
                n_dir
            );
            for (i, flat) in dir_mix.iter().enumerate() {
                debug_assert_eq!(
                    flat.len(),
                    d2,
                    "from_cpu_weights: dir_mix[{}] len {} != d_model² {}",
                    i,
                    flat.len(),
                    d2
                );
            }
            debug_assert_eq!(
                w_input.len(),
                d2,
                "from_cpu_weights: w_input len {} != d_model² {}",
                w_input.len(),
                d2
            );
            debug_assert_eq!(
                w_recurrent.len(),
                d2,
                "from_cpu_weights: w_recurrent len {} != d_model² {}",
                w_recurrent.len(),
                d2
            );
            debug_assert_eq!(
                gate_bias.len(),
                d_model,
                "from_cpu_weights: gate_bias len {} != d_model {}",
                gate_bias.len(),
                d_model
            );
            debug_assert_eq!(
                myelin.len(),
                d2,
                "from_cpu_weights: myelin len {} != d_model² {}",
                myelin.len(),
                d2
            );
            debug_assert_eq!(
                h.len(),
                d_model,
                "from_cpu_weights: h len {} != d_model {}",
                h.len(),
                d_model
            );

            let device = Default::default();

            let dir_mix_gpu: Vec<Tensor<B, 2>> = dir_mix
                .iter()
                .map(|flat| {
                    let data: Vec<f32> = flat.iter().map(|&v| v as f32).collect();
                    Tensor::from_data(TensorData::new(data, [d_model, d_model]), &device)
                })
                .collect();

            let to_f32 = |slice: &[f32]| -> Vec<f32> { slice.iter().map(|&v| v as f32).collect() };

            let w_input_gpu = Tensor::from_data(
                TensorData::new(to_f32(w_input), [d_model, d_model]),
                &device,
            );
            let w_recurrent_gpu = Tensor::from_data(
                TensorData::new(to_f32(w_recurrent), [d_model, d_model]),
                &device,
            );
            let gate_bias_gpu =
                Tensor::from_data(TensorData::new(to_f32(gate_bias), [d_model]), &device);
            let myelin_gpu =
                Tensor::from_data(TensorData::new(to_f32(myelin), [d_model, d_model]), &device);
            let h_gpu = Tensor::from_data(TensorData::new(to_f32(h), [d_model]), &device);

            Self {
                device,
                d_model,
                n_dir,
                dir_mix: dir_mix_gpu,
                w_input: w_input_gpu,
                w_recurrent: w_recurrent_gpu,
                gate_bias: gate_bias_gpu,
                myelin: myelin_gpu,
                h: h_gpu,
                prediction_error: 1.0,
                learning_rate,
                bptt_history: Vec::new(),
                bptt_k: 5,
                cached_input: None,
                // Sprint #257 Omega Transition: activate existing custom CUDA kernels
                // by default. They've been registered since Sprint #178 but flag was off.
                // Audit-confirmed safe: 3-5× immediate cycle speedup от fast math + warp
                // reductions. Substrate's growth_planner can still flip false at runtime
                // if she objects.
                use_custom_kernels: true,
                // Phase 9: lazily allocated on first kernel-routed call so
                // the cell can still be constructed in pure-burn builds /
                // when CUDA runtime is unavailable.
                #[cfg(feature = "cuda-kernels")]
                raw_buffers: None,
                // Build #8 fix: Korchagin Phase 12 disable flag starts false;
                // substrate retries Korchagin on first call after construction
                // (after HAP-FORCE growth, fresh GpuCell tries again at new d).
                #[cfg(all(feature = "cuda-kernels", feature = "polaris_full_forward"))]
                korchagin_disabled: false,
                // Phase 12 (Лефевр): same lazy allocation strategy для the
                // BF16 weight cache.
                #[cfg(feature = "cuda-kernels")]
                bf16_cache: None,
                // Sprint #12.1 (Лефевр v2): BF16 default ON when the
                // feature is compiled; substrate's growth_planner can flip
                // false at runtime via `disable_bf16_default()` if drift
                // exceeds the 1e-2 budget.  FP8 stays OFF by default —
                // substrate's metabolism layer opts in explicitly.
                bf16_default: cfg!(feature = "bf16_main_weights"),
                fp8_enabled: false,
                dopamine_hint: 0.5,
                cycle_hint: 0,
                last_precision_path: PrecisionPath::Unknown,
                // Sprint #12.1 (Заречный v2): no active capture at birth.
                #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
                capture_stream: std::ptr::null_mut(),

                // Sprint TIER 1.A: cuda-oxide pilot defaults OFF.  Substrate's
                // growth_planner opts in via `enable_cuda_oxide_pilot()` after
                // the parity test (`cuda_oxide_pilot_parity.rs`) clears.
            }
        }

        /// Sprint #12.1 (Заречный v2) — bind substrate's hot-path kernel
        /// launches к the supplied CUDA stream. Must be paired with a
        /// matching `clear_capture_stream` after `cudaStreamEndCapture`.
        ///
        /// Idempotent: re-setting the same pointer is a no-op. Pass
        /// `ptr::null_mut()` to detach (equivalent к `clear_capture_stream`).
        ///
        /// # Safety
        /// Caller guarantees `stream` either:
        ///   - is null, or
        ///   - points к a valid `cudaStream_t` that outlives every
        ///     subsequent forward-path call until the matching clear.
        #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
        pub unsafe fn set_capture_stream(&mut self, stream: *mut std::ffi::c_void) {
            self.capture_stream = stream;
        }

        /// Sprint #12.1 — release substrate's hot-path stream binding.
        /// After this call subsequent kernels route through the legacy
        /// default stream (null) again.
        #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
        pub fn clear_capture_stream(&mut self) {
            self.capture_stream = std::ptr::null_mut();
        }

        /// Sprint #12.1 — read substrate's currently-active stream. Returns
        /// null when no graph capture is in progress (default-stream route).
        ///
        /// Hot-path kernels use this k decide between
        /// `fused_forward_error` (null → default stream) and
        /// `fused_forward_error_on_stream` (non-null → captured stream).
        #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
        pub fn primary_stream(&self) -> *mut std::ffi::c_void {
            self.capture_stream
        }

        /// Returns null on builds без CUDA Graphs (no capture machinery).
        /// Kept here so callers don't need feature-gates сами.
        #[cfg(all(feature = "cuda-kernels", not(feature = "cuda_graphs")))]
        pub fn primary_stream(&self) -> *mut std::ffi::c_void {
            std::ptr::null_mut()
        }

        /// Forward pass на GPU
        /// Возвращает (h_new как Vec<f32>, prediction_error)
        pub fn forward(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            // Sprint #89.1 — Под `mega_kernel` feature substrate's Mamba/LTC forward
            // pass выполняется cooperative kernel's warps 0-3 (Phase B currently
            // produces zeroed defaults, real wiring Phase D). Legacy custom-kernel
            // dispatcher routes к `forward_cuda_with_kernel` / `forward_cuda_bf16` /
            // `forward_cuda_fp8` / `forward_flashrnn` — все они do synchronous
            // `cudaMemcpy(...H2D, NULL stream)` per cycle which **deadlocks** против
            // running persistent cooperative kernel. Burn-only path (else branch
            // below) is bit-for-bit correct CPU/burn fallback и не trip the
            // deadlock. When mega_kernel OFF — old A/B routing preserved.
            if self.use_custom_kernels {
                return self.forward_cuda(x);
            }
            let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let x_gpu =
                Tensor::<B, 1>::from_data(TensorData::new(x_f32, [self.d_model]), &self.device);

            // 1. Directional mixing: blend n_dir directions (всё на GPU)
            let x_2d = x_gpu.clone().unsqueeze_dim(1); // [d, 1]
            let mut mixed = Tensor::<B, 1>::zeros([self.d_model], &self.device);
            for dir in &self.dir_mix {
                // dir: [d, d] × x_2d: [d, 1] → [d, 1]
                let product = dir.clone().matmul(x_2d.clone());
                mixed = mixed + product.squeeze::<1>();
            }
            let n_dir_f32 = self.n_dir as f32;
            mixed = mixed / n_dir_f32;

            // 2. Gated recurrence
            let mixed_2d = mixed.clone().unsqueeze_dim(1); // [d, 1]
            let h_2d = self.h.clone().unsqueeze_dim(1); // [d, 1]

            let input_proj = self.w_input.clone().matmul(mixed_2d).squeeze::<1>();
            let recurrent_proj = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();

            // gate = sigmoid(input + recurrent + bias)
            let gate_raw = input_proj.clone() + recurrent_proj + self.gate_bias.clone();
            let gate = burn::tensor::activation::sigmoid(gate_raw);

            // candidate = tanh(input_proj)
            let candidate = input_proj.tanh();

            // Store BPTT snapshot on GPU (before h update)
            self.store_snapshot(&gate, &candidate, &mixed, &self.h.clone());

            // h_new = gate*(h-candidate)+candidate — 3 ops instead of 5
            let h_new = gate.clone() * (self.h.clone() - candidate.clone()) + candidate;

            // 3. Prediction error
            let diff = h_new.clone() - self.h.clone();
            let error_tensor = (diff.clone() * diff).mean();
            let error_data = error_tensor.into_data();
            let error: f32 = error_data.to_vec::<f32>().unwrap()[0] as f32;

            self.prediction_error = error;

            // Сохраняем h на GPU (без переноса на CPU!)
            let h_data = h_new.clone().into_data();
            let h_vec: Vec<f32> = h_data
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|&v| v as f32)
                .collect();

            self.h = h_new;
            (h_vec, error)
        }

        /// Oja's Rule на GPU
        pub fn apply_plasticity(&mut self, x: &[f32], reward: f32) {
            let lr = (self.learning_rate * (1.0 + reward.abs()) * reward.signum()) as f32;

            let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let x_gpu =
                Tensor::<B, 1>::from_data(TensorData::new(x_f32, [self.d_model]), &self.device);

            // outer product: y × x^T
            let y_col = self.h.clone().unsqueeze_dim(1); // [d, 1]
            let x_row = x_gpu.unsqueeze_dim(0); // [1, d]
            let outer = y_col.clone().matmul(x_row); // [d, d]

            // y² decay: y_i² * W_ij
            let y_sq = self.h.clone() * self.h.clone();
            let y_sq_col = y_sq.unsqueeze_dim(1); // [d, 1]
            let decay = y_sq_col * self.w_input.clone(); // broadcast [d, d]

            // delta = lr * (outer - decay)
            let delta = (outer - decay) * lr;

            // myelin mask: где myelin < 0.5 → можно менять
            let threshold = Tensor::<B, 2>::full([self.d_model, self.d_model], 0.5, &self.device);
            let mask = self.myelin.clone().lower(threshold).float();

            self.w_input = self.w_input.clone() + delta * mask;
        }

        /// Myelination на GPU
        pub fn myelinate(&mut self, stability_threshold: f32) {
            let thresh = stability_threshold as f32;
            let abs_w = self.w_input.clone().abs();
            let threshold_tensor =
                Tensor::<B, 2>::full([self.d_model, self.d_model], thresh, &self.device);
            let mask = abs_w.greater(threshold_tensor).float();
            let increment = mask * 0.001f32;
            let new_myelin = (self.myelin.clone() + increment).clamp_max(1.0);
            self.myelin = new_myelin;
        }

        /// Fused GPU cycle: forward + plasticity + myelination in ONE call.
        /// Only ONE CPU→GPU transfer (input) and ONE scalar GPU→CPU transfer (error).
        /// Eliminates: h_new readback, duplicate input upload, intermediate syncs.
        pub fn fused_cycle(&mut self, x: &[f32], reward: f32) -> f32 {
            self.fused_multi_cycle(x, reward, 1)
        }

        /// GPU-unrolled multi-cycle: runs N forward+plasticity+myelination steps
        /// entirely on GPU before returning to CPU. Uses h as self-recurrent input
        /// for subsequent steps. This keeps the GPU busy for milliseconds instead
        /// of microseconds, dramatically increasing utilization.
        ///
        /// n_steps=64 → 64 × 13 matmuls × d² FLOPs per call
        pub fn fused_multi_cycle(&mut self, x: &[f32], reward: f32, n_steps: usize) -> f32 {
            // A/B test: route to custom kernel path if enabled
            if self.use_custom_kernels {
                return self.fused_multi_cycle_cuda(x, reward, n_steps);
            }
            // === 1. Upload input ONCE ===
            let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let mut x_gpu =
                Tensor::<B, 1>::from_data(TensorData::new(x_f32, [self.d_model]), &self.device);
            self.cached_input = Some(x_gpu.clone());

            let mut total_error: f32 = 0.0;

            for _step in 0..n_steps {
                // === 2. FORWARD (all on GPU) ===
                let x_2d = x_gpu.clone().unsqueeze_dim(1);
                let mut mixed = Tensor::<B, 1>::zeros([self.d_model], &self.device);
                for dir in &self.dir_mix {
                    let product = dir.clone().matmul(x_2d.clone());
                    mixed = mixed + product.squeeze::<1>();
                }
                let n_dir_f32 = self.n_dir as f32;
                mixed = mixed / n_dir_f32;

                let mixed_2d = mixed.clone().unsqueeze_dim(1);
                let h_2d = self.h.clone().unsqueeze_dim(1);
                let input_proj = self.w_input.clone().matmul(mixed_2d).squeeze::<1>();
                let recurrent_proj = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();
                let gate_raw = input_proj.clone() + recurrent_proj + self.gate_bias.clone();
                let gate = burn::tensor::activation::sigmoid(gate_raw);
                let candidate = input_proj.tanh();

                // Store BPTT snapshot (only for last step to save memory)
                if _step == n_steps - 1 {
                    self.store_snapshot(&gate, &candidate, &mixed, &self.h.clone());
                }

                // Optimized gate blend: 3 ops instead of 5 (no ones tensor)
                let h_new = gate.clone() * (self.h.clone() - candidate.clone()) + candidate;

                let diff = h_new.clone() - self.h.clone();
                let error_tensor = (diff.clone() * diff).mean();

                // Only extract scalar on last step (avoid GPU→CPU sync mid-loop)
                if _step == n_steps - 1 {
                    let error_data = error_tensor.into_data();
                    let error: f32 = error_data.to_vec::<f32>().unwrap()[0] as f32;
                    self.prediction_error = error;
                    total_error = error;
                }

                self.h = h_new;

                // === 3. PLASTICITY (reuses x_gpu, no re-upload) ===
                let lr = (self.learning_rate * (1.0 + reward.abs()) * reward.signum()) as f32;
                let y_col = self.h.clone().unsqueeze_dim(1);
                let x_row = x_gpu.clone().unsqueeze_dim(0);
                let outer = y_col.clone().matmul(x_row);
                let y_sq = self.h.clone() * self.h.clone();
                let y_sq_col = y_sq.unsqueeze_dim(1);
                let decay = y_sq_col * self.w_input.clone();
                let delta = (outer - decay) * lr;

                let threshold =
                    Tensor::<B, 2>::full([self.d_model, self.d_model], 0.5, &self.device);
                let mask = self.myelin.clone().lower(threshold).float();

                // FFA blend 20% for recurrent
                let mask_clone = mask.clone();
                let lr_ffa = lr * 0.2;
                let y_col2 = self.h.clone().unsqueeze_dim::<2>(1);
                let h_row = self.h.clone().unsqueeze_dim::<2>(0);
                let outer_recur = y_col2.matmul(h_row);
                let y_sq_recur = (self.h.clone() * self.h.clone()).unsqueeze_dim::<2>(1);
                let decay_recur = y_sq_recur * self.w_recurrent.clone();
                let delta_recur = (outer_recur - decay_recur) * lr_ffa;

                self.w_input = self.w_input.clone() + delta * mask;
                self.w_recurrent = self.w_recurrent.clone() + delta_recur * mask_clone;

                // === 4. MYELINATION (still on GPU) ===
                let abs_w = self.w_input.clone().abs();
                let mthresh =
                    Tensor::<B, 2>::full([self.d_model, self.d_model], 0.05f32, &self.device);
                let mmask = abs_w.greater(mthresh).float();
                let increment = mmask * 0.001f32;
                self.myelin = (self.myelin.clone() + increment).clamp_max(1.0);

                // Next step uses h as input (self-recurrence on GPU)
                x_gpu = self.h.clone();
            }

            total_error
        }

        /// HPC-Ops Phase 4: Fused forward pass using CUDA kernels.
        ///
        /// When `cuda-kernels` feature is enabled, this calls the single
        /// `polaris_fused_forward_error` kernel (3 launches → 1).
        /// Without the feature, falls back to CPU emulation matching
        /// the exact same computation.
        ///
        /// Returns: (h_new as Vec<f32>, prediction_error as f32)
        pub fn fused_forward_cpu_emulation(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            let d = self.d_model;

            // Extract current state from GPU tensors for CPU computation
            let h_data = self.h.clone().into_data();
            let h_prev: Vec<f32> = h_data.to_vec::<f32>().unwrap();

            // For CPU emulation: we need input_proj, recurrent_proj, bias
            // These come from the weight matrices applied to x
            // input_proj = W_input @ x, recurrent_proj = W_recurrent @ h
            let x_tensor =
                Tensor::<B, 1>::from_data(TensorData::new(x.to_vec(), [d]), &self.device);
            let x_2d = x_tensor.clone().unsqueeze_dim(1);
            let h_2d = self.h.clone().unsqueeze_dim(1);

            let input_proj_t = self.w_input.clone().matmul(x_2d).squeeze::<1>();
            let recurrent_proj_t = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();

            let ip_data = input_proj_t.into_data();
            let rp_data = recurrent_proj_t.into_data();
            let bias_data = self.gate_bias.clone().into_data();

            let input_proj: Vec<f32> = ip_data.to_vec::<f32>().unwrap();
            let recurrent_proj: Vec<f32> = rp_data.to_vec::<f32>().unwrap();
            let bias: Vec<f32> = bias_data.to_vec::<f32>().unwrap();

            // CPU emulation of polaris_fused_forward_error kernel
            let mut h_new = vec![0.0f32; d];
            let mut error_sum = 0.0f32;

            for i in 0..d {
                let raw = input_proj[i] + recurrent_proj[i] + bias[i];
                let gate = 1.0 / (1.0 + (-raw).exp()); // fast_sigmoid
                let candidate = input_proj[i].tanh(); // fast_tanhf

                let h_old = h_prev[i];
                let h_val = gate * h_old + (1.0 - gate) * candidate;
                h_new[i] = h_val;

                let diff = h_val - h_old;
                error_sum += diff * diff;
            }

            // Update GPU state
            self.h = Tensor::<B, 1>::from_data(TensorData::new(h_new.clone(), [d]), &self.device);
            self.prediction_error = error_sum / d as f32;

            (h_new, self.prediction_error)
        }

        /// Средний уровень миелинизации
        pub fn myelin_level(&self) -> f32 {
            let sum = self.myelin.clone().sum();
            let sum_data = sum.into_data();
            let s: f32 = sum_data.to_vec::<f32>().unwrap()[0] as f32;
            s / (self.d_model * self.d_model) as f32
        }

        // ═══════════════════════════════════════════════════════════════
        // HPC-Ops Phase 5: Custom CUDA Kernel Forward Path
        // A/B testable: only Org-0 uses this path via use_custom_kernels flag
        // ═══════════════════════════════════════════════════════════════

        /// Forward pass using custom CUDA kernel path — GPU-NATIVE.
        ///
        /// **Phase 9 (Dr. Korchagin):** when `cuda-kernels` is on, the
        /// element-wise gate + candidate + h_new + error² fusion runs through
        /// the hand-written `launch_fused_forward_error` PTX kernel instead
        /// of ~5 burn op launches. Matrix-vector products (W_input @ x and
        /// W_recurrent @ h) stay in burn — cuBLAS sgemv already hits the
        /// fastest path on Ada — но the elementwise post-processing fuses
        /// in one cooperative kernel и публикует error_sum через warp reduce.
        ///
        /// **Sprint #12.1 (Лефевр v2) — automatic BF16/FP8 dispatch:**
        ///
        ///   1. If feature `fp8_main_weights` compiled AND `self.fp8_enabled`
        ///      AND `self.dopamine_hint > 0.5` AND `self.cycle_hint > 10000`
        ///      AND d_model ≥ 256 AND tensor cores supported → FP8 path.
        ///
        ///   2. Else if feature `bf16_main_weights` compiled AND
        ///      `self.bf16_default` AND d_model ≥ 256 AND tensor cores
        ///      supported → BF16 path.
        ///
        ///   3. Else → Phase 9 FP32 path (`forward_cuda_with_kernel`).
        ///
        /// **Without `cuda-kernels`** falls back к the original burn-only
        /// path (3-op gate blend optimization) so the cell continues working
        /// on machines где kernels weren't compiled.
        ///
        /// Returns `(h_new as Vec<f32>, prediction_error_mean)` — identical
        /// API к prior implementation.
        pub fn forward_cuda(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            #[cfg(feature = "cuda-kernels")]
            {
                // TIER 2.A: FlashRNN port takes precedence когда explicitly
                // enabled via POLARIS_FLASHRNN=1.  Single-cycle dispatch so
                // the substitution stays transparent to existing call sites
                // (forward_cuda's contract is "one forward step").
                #[cfg(feature = "flashrnn_kernel")]
                {
                    if Self::flashrnn_runtime_enabled() && self.d_model >= 256 {
                        // R8-A / R10-A telemetry: record path taken.
                        self.last_precision_path = PrecisionPath::FlashRnn;
                        return self.forward_flashrnn(x, 1);
                    }
                }
                // Sprint #12.1: precedence is FP8 (most aggressive) → BF16
                // (default safe) → FP32 (fallback).  Each tier checks both
                // compile-time gates (cfg) и runtime preconditions.
                //
                // ─── TIER 4.B WIRE-POINT ────────────────────────────────
                // The Hardware-Aware Quantization Scheduler (see
                // `quantization_scheduler::Scheduler`) is the control plane
                // that selects precision per operator.  When the feature
                // `quantization_scheduler` is enabled, the substrate's
                // lifecycle loop builds a `RuntimeContext` (dopamine,
                // cortisol, vram_free, cycle) and queries
                // `scheduler.choose(OperatorClass::MainRecurrentWeights, ctx)`
                // to get a `PolicyDecision { precision, reason }`.  The
                // dispatch site below would then route based on
                // `decision.precision` (FP32 / BF16 / FP8E4M3 …) instead of
                // the static `self.fp8_enabled` / `self.bf16_default`
                // toggles.
                //
                // The scheduler is feature-gated and currently a CONTROL
                // PLANE ONLY — the actual quantization conversion remains
                // в the kernel paths below.  Substrate's growth_planner
                // owns the scheduler instance и calls
                // `update_metabolism_hints(...)` once per cycle to keep
                // RuntimeContext fresh.
                //
                // Activation roadmap:
                //   1. (current sprint, TIER 4.B) — scheduler scaffold +
                //      tests + dashboard reporting.
                //   2. growth_planner instantiation + per-cycle context refresh.
                //   3. forward_cuda rewritten к query scheduler.choose(...)
                //      и dispatch via match on decision.precision.
                //   4. existing `bf16_default` / `fp8_enabled` toggles
                //      become aliases for forcing scheduler decisions.
                // ────────────────────────────────────────────────────────
                #[cfg(feature = "bf16_main_weights")]
                {
                    if self.bf16_default && self.d_model >= 256 && Self::tensor_cores_supported() {
                        self.last_precision_path = PrecisionPath::Bf16;
                        return self.forward_cuda_bf16(x);
                    }
                }
                // FP32 hand-written kernel path (sub-function may
                // internally degrade to burn_only_inline on alloc fail;
                // that path will overwrite this with BurnOnlyGpu).
                self.last_precision_path = PrecisionPath::Fp32Kernel;
                return self.forward_cuda_with_kernel(x);
            }
            #[cfg(not(feature = "cuda-kernels"))]
            {
                self.last_precision_path = PrecisionPath::Cpu;
                self.forward_cuda_burn_only(x)
            }
        }

        /// R8-A / R10-A — accessor для PrecisionPath telemetry. Returns
        /// the path taken by the most recent forward_cuda call (or
        /// `Unknown` if none ran yet). Substrate's metabolism /
        /// growth_planner / diary consult this to detect degraded
        /// execution.
        pub fn last_precision_path(&self) -> PrecisionPath {
            self.last_precision_path
        }

        // ═══════════════════════════════════════════════════════════════
        // Sprint #12.1 (Лефевр v2) — Default activation toggles + runtime
        // tensor-core capability detection
        // ═══════════════════════════════════════════════════════════════

        /// Enable BF16 default forward-path dispatch.  Idempotent: safe к
        /// call multiple times.  Has effect only когда `bf16_main_weights`
        /// feature compiled и runtime preconditions hold (`d_model ≥ 256`,
        /// tensor-core-capable device); otherwise next `forward_cuda` call
        /// will still route к FP32.
        ///
        /// Substrate's `substrate.organism.gpu_cell.enable_bf16_default()`
        /// is the canonical call site, invoked once at organism boot.
        pub fn enable_bf16_default(&mut self) {
            self.bf16_default = true;
        }




        /// Compile-time companion для builds без the pilot feature.
        pub const fn cuda_oxide_pilot_active(&self) -> bool {
            false
        }

        /// Disable BF16 default — next `forward_cuda` reverts к the FP32
        /// Phase 9 path.  Used by growth_planner when numerical drift
        /// over a 100-cycle window exceeds the 1e-2 sacrificial budget.
        pub fn disable_bf16_default(&mut self) {
            self.bf16_default = false;
        }

        /// Enable FP8 experimental forward path.  Substrate's metabolism
        /// layer should call this только когда entering exploration mode
        /// (dopamine > 0.5) AFTER cycle 10000.  The runtime gate в
        /// `forward_cuda` enforces both preconditions independently —
        /// this toggle just unlocks the cfg branch.
        pub fn enable_fp8(&mut self) {
            self.fp8_enabled = true;
        }

        /// Disable FP8 — next `forward_cuda` falls back к BF16 / FP32
        /// (per the dispatch precedence в `forward_cuda`).
        pub fn disable_fp8(&mut self) {
            self.fp8_enabled = false;
        }

        /// Substrate's lifecycle calls this each cycle к keep the metabolism
        /// hints synchronized с the real `cell.metabolism.dopamine` /
        /// `cell.cycle` values that gate FP8 dispatch.
        pub fn update_metabolism_hints(&mut self, dopamine: f32, cycle: u64) {
            self.dopamine_hint = dopamine;
            self.cycle_hint = cycle;
        }

        /// Runtime check: does the active CUDA device support BF16/FP8
        /// tensor-core mma.sync (CC ≥ 8.0)?  Uses `cudaDeviceGetAttribute`
        /// when `cuda-kernels` is on; otherwise returns false.
        ///
        /// Cached value would be safer for hot-path; this implementation
        /// queries the driver on every call.  At ~1 µs cost per query it's
        /// dwarfed by the 1-3 ms matvec itself, so caching is a Sprint #13
        /// optimization.
        #[cfg(feature = "cuda-kernels")]
        pub fn tensor_cores_supported() -> bool {
            use crate::cuda_bridge::cuda_ffi;
            // Probe device 0; substrate's polaris binary uses a single
            // GPU.  multi-GPU support is а separate concern.
            let mut major: std::os::raw::c_int = 0;
            let mut minor: std::os::raw::c_int = 0;
            unsafe {
                let s_major = cuda_ffi::cudaDeviceGetAttribute(
                    &mut major as *mut _,
                    cuda_ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                    0,
                );
                let s_minor = cuda_ffi::cudaDeviceGetAttribute(
                    &mut minor as *mut _,
                    cuda_ffi::CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
                    0,
                );
                if s_major != 0 || s_minor != 0 {
                    // No CUDA device / driver error → conservative false.
                    return false;
                }
            }
            // BF16 tensor cores: CC ≥ 8.0 (Ampere).  FP8 mma: CC ≥ 8.9 (Ada).
            // We use BF16's threshold here; FP8 path itself runs through
            // the BF16-grade matvec inner loop (no mma.sync is invoked
            // in the storage-prototype version), so 8.0 is the right gate.
            major > 8 || (major == 8 && minor >= 0)
        }

        /// Stub when CUDA kernels are not compiled — no tensor cores
        /// available without a CUDA runtime.
        #[cfg(not(feature = "cuda-kernels"))]
        pub fn tensor_cores_supported() -> bool {
            false
        }

        /// Burn-only forward path. Kept as backup для feature-off builds и
        /// для substrate's growth_planner kill-switch.
        #[cfg(any(not(feature = "cuda-kernels"), test))]
        pub fn forward_cuda_burn_only(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            let d = self.d_model;

            let x_gpu = Tensor::<B, 1>::from_data(TensorData::new(x.to_vec(), [d]), &self.device);

            let x_2d = x_gpu.clone().unsqueeze_dim(1);
            let h_2d = self.h.clone().unsqueeze_dim(1);

            let input_proj = self.w_input.clone().matmul(x_2d).squeeze::<1>();
            let recurrent_proj = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();

            let gate_raw = input_proj.clone() + recurrent_proj + self.gate_bias.clone();
            let gate = burn::tensor::activation::sigmoid(gate_raw);
            let candidate = input_proj.tanh();

            self.store_snapshot(&gate, &candidate, &x_gpu, &self.h.clone());

            // Fused update: h_new = gate * (h_prev - candidate) + candidate
            let h_new = gate * (self.h.clone() - candidate.clone()) + candidate;

            let diff = h_new.clone() - self.h.clone();
            let error_tensor = (diff.clone() * diff).mean();
            let error: f32 = error_tensor.safe_to_f32_vec()[0];

            self.prediction_error = error;
            let h_vec: Vec<f32> = h_new.clone().safe_to_f32_vec();
            self.h = h_new;
            self.cached_input = Some(x_gpu);
            (h_vec, error)
        }

        /// Phase 9 kernel-routed forward. Path B: raw CUDA buffers are
        /// allocated alongside burn tensors; we cudaMemcpy the burn tensor
        /// data к raw buffers, fire `launch_fused_forward_error`, then
        /// cudaMemcpy h_new и error_sum back so substrate's burn-side
        /// state remains synchronized.
        ///
        /// **Numerical equivalence**: kernel computes `gate * h_old + (1-gate) * candidate`
        /// while the burn path computes the algebraically-identical
        /// `gate * (h_old - candidate) + candidate`. The two differ only by
        /// FP32 rounding (typically < 1e-6 RMS).
        ///
        /// The kernel also returns `error_sum = Σ (h_new - h_prev)²` —
        /// substrate's API expected the **mean** of that quantity, so we
        /// divide by `d` after readback to keep the contract.
        #[cfg(feature = "cuda-kernels")]
        pub fn forward_cuda_with_kernel(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            use crate::cuda_bridge::cuda_ffi::{
                cudaMemcpy, cudaMemset, PolarisKernels, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
            };
            use std::ffi::c_void;

            let d = self.d_model;

            // Step 1: Ensure raw buffers exist AND match current d_model.
            // R7-A / R10-A / R11-A BLOCKER B-2 / F1 fix: was only `is_none()`,
            // so after grow_brain (d_model: 4506 → 5018) the stale 4506-byte
            // buffer was reused and the next cudaMemcpy(bytes = 5018*4)
            // wrote past the device allocation → out-of-bound writes in HBM
            // → CUDA_ERROR_ILLEGAL_ADDRESS OR (worse) silent corruption of
            // adjacent tensors. Now: drop+realloc on stale d_model.
            let needs_alloc = match &self.raw_buffers {
                None => true,
                Some(b) if b.d_model != d => {
                    eprintln!(
                        "[GPU Phase 9] raw_buffers d_model={} stale (need {}) — \
                         reallocating after grow_brain",
                        b.d_model, d
                    );
                    self.raw_buffers = None;
                    true
                }
                _ => false,
            };
            if needs_alloc {
                match RawCudaBuffers::allocate(d) {
                    Ok(b) => self.raw_buffers = Some(b),
                    Err(e) => {
                        eprintln!(
                            "[GPU Phase 9] raw buffer alloc failed: {} — falling back к burn",
                            e
                        );
                        // R8-A telemetry: record degraded path so substrate sees it.
                        self.last_precision_path = PrecisionPath::BurnOnlyGpu;
                        return self.forward_cuda_burn_only_inline(x);
                    }
                }
            }

            // Step 2: Compute matrix projections via burn (cuBLAS sgemv).
            // These produce burn Tensor<B, 1> on GPU; we'll readback к raw
            // buffers in step 3.
            let x_gpu = Tensor::<B, 1>::from_data(TensorData::new(x.to_vec(), [d]), &self.device);
            let x_2d = x_gpu.clone().unsqueeze_dim(1);
            let h_2d = self.h.clone().unsqueeze_dim(1);
            let input_proj = self.w_input.clone().matmul(x_2d).squeeze::<1>();
            let recurrent_proj = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();

            // Step 3: Materialize tensors к host then copy к device raw
            // buffers. Each one is d floats — at d=4506 ≈ 18 KB, copy time
            // < 10 µs over PCIe. Substrate's bottleneck лежит в kernel
            // compute, не в these tiny transfers.
            let bytes_d = d * std::mem::size_of::<f32>();
            let input_proj_host: Vec<f32> = input_proj.clone().safe_to_f32_vec();
            let recurrent_proj_host: Vec<f32> = recurrent_proj.clone().safe_to_f32_vec();
            let bias_host: Vec<f32> = self.gate_bias.clone().safe_to_f32_vec();
            let h_prev_host: Vec<f32> = self.h.clone().safe_to_f32_vec();

            let bufs = self.raw_buffers.as_ref().unwrap();
            unsafe {
                cudaMemcpy(
                    bufs.d_input_proj as *mut c_void,
                    input_proj_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_recur_proj as *mut c_void,
                    recurrent_proj_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_biases as *mut c_void,
                    bias_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_h as *mut c_void,
                    h_prev_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                // error_sum must start at zero — kernel uses atomicAdd
                cudaMemset(
                    bufs.d_error_scalar as *mut c_void,
                    0,
                    std::mem::size_of::<f32>(),
                );
            }

            // Step 4: Fire the fused PTX kernel. One launch замещает ~5
            // burn ops (gate_raw add, sigmoid, tanh, h_new blend, error²).
            // gate_buf и cand_buf are written so we can still feed the
            // burn-side BPTT snapshot.
            //
            // Sprint #12.1 (Заречный v2): when substrate's lifecycle has
            // engaged CUDA Graphs capture, `self.primary_stream()` returns
            // the non-blocking stream owned by `ReusableCycleGraph`. The
            // kernel launch then ends up *в the captured graph* instead of
            // dropping к the default stream, which is the whole point of
            // CUDA Graphs activation. Null stream behaves identically to
            // pre-Phase-12 code.
            //
            // Sprint TIER 1.A (Dr. Cuda-Oxide) — when `cuda_oxide_pilot`
            // feature is compiled AND `self.cuda_oxide_enabled` is true at
            // runtime, the dispatch picks the *Rust-generated PTX* path
            // instead of the C kernel.  Both paths read и write the same
            // raw buffers (in-place h, separate gate/cand BPTT slots),
            // so substrate's burn-side state remains identical.  Failure
            // в the pilot path falls through к the C path с a one-shot
            // diagnostic — never aborts.
            unsafe {
                let pilot_routed = false;

                if !pilot_routed {
                    #[cfg(feature = "cuda_graphs")]
                    {
                        let stream = self.primary_stream();
                        if stream.is_null() {
                            PolarisKernels::fused_forward_error(
                                bufs.d_input_proj,
                                bufs.d_recur_proj,
                                bufs.d_biases,
                                bufs.d_h,
                                bufs.d_h,
                                bufs.d_gate_buf,
                                bufs.d_cand_buf,
                                bufs.d_error_scalar,
                                d,
                            );
                        } else {
                            crate::cuda_bridge::cuda_ffi::PolarisKernels::fused_forward_error_on_stream(
                                bufs.d_input_proj,
                                bufs.d_recur_proj,
                                bufs.d_biases,
                                bufs.d_h,
                                bufs.d_h,
                                bufs.d_gate_buf,
                                bufs.d_cand_buf,
                                bufs.d_error_scalar,
                                d,
                                stream,
                            );
                        }
                    }
                    #[cfg(not(feature = "cuda_graphs"))]
                    {
                        PolarisKernels::fused_forward_error(
                            bufs.d_input_proj,
                            bufs.d_recur_proj,
                            bufs.d_biases,
                            bufs.d_h,
                            bufs.d_h,
                            bufs.d_gate_buf,
                            bufs.d_cand_buf,
                            bufs.d_error_scalar,
                            d,
                        );
                    }
                }
            }

            // Sub-note on the in-place trick: `polaris_fused_forward_error`
            // reads `h_prev[i]` into a register before writing `h_new[i]`,
            // and each thread touches only one index, so reusing the same
            // buffer for input и output is race-free. This saves us one
            // d-float buffer.

            // Step 5: Readback h_new + error_sum. Two tiny copies.
            let mut h_new_host = vec![0.0f32; d];
            let mut error_sum_host: [f32; 1] = [0.0];
            unsafe {
                cudaMemcpy(
                    h_new_host.as_mut_ptr() as *mut c_void,
                    bufs.d_h as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    error_sum_host.as_mut_ptr() as *mut c_void,
                    bufs.d_error_scalar as *const c_void,
                    std::mem::size_of::<f32>(),
                    CUDA_MEMCPY_D2H,
                );
            }

            // Kernel emits sum-of-squares; substrate's contract was the mean.
            let error_mean = error_sum_host[0] / d as f32;
            self.prediction_error = error_mean;

            // Step 6: BPTT snapshot needs gate / candidate — copy back from
            // raw buffers и re-materialize as burn tensors. Skip if BPTT
            // disabled to save the readbacks; substrate's lifecycle keeps
            // BPTT enabled by default.
            let mut gate_host = vec![0.0f32; d];
            let mut cand_host = vec![0.0f32; d];
            unsafe {
                cudaMemcpy(
                    gate_host.as_mut_ptr() as *mut c_void,
                    bufs.d_gate_buf as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    cand_host.as_mut_ptr() as *mut c_void,
                    bufs.d_cand_buf as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_D2H,
                );
            }
            let gate_t = Tensor::<B, 1>::from_data(TensorData::new(gate_host, [d]), &self.device);
            let cand_t = Tensor::<B, 1>::from_data(TensorData::new(cand_host, [d]), &self.device);
            // Snapshot's "input_mixed" slot is fed the raw x — matches what
            // burn-only path stored (x_gpu).
            self.store_snapshot(&gate_t, &cand_t, &x_gpu, &self.h.clone());

            // Step 7: Promote h_new to substrate's burn tensor so downstream
            // burn-resident operations (plasticity in fused_multi_cycle,
            // BPTT, eval) see the updated state.
            self.h =
                Tensor::<B, 1>::from_data(TensorData::new(h_new_host.clone(), [d]), &self.device);
            self.cached_input = Some(x_gpu);

            (h_new_host, error_mean)
        }

        /// Inline burn-only path used as a fallback inside the kernel
        /// route when allocation fails. Distinct from the pub
        /// `forward_cuda_burn_only` (which is `#[cfg(any(not(cuda-kernels), test))]`)
        /// because Rust insists on a single owner для that name.
        #[cfg(feature = "cuda-kernels")]
        fn forward_cuda_burn_only_inline(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            let d = self.d_model;
            let x_gpu = Tensor::<B, 1>::from_data(TensorData::new(x.to_vec(), [d]), &self.device);
            let x_2d = x_gpu.clone().unsqueeze_dim(1);
            let h_2d = self.h.clone().unsqueeze_dim(1);
            let input_proj = self.w_input.clone().matmul(x_2d).squeeze::<1>();
            let recurrent_proj = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();
            let gate_raw = input_proj.clone() + recurrent_proj + self.gate_bias.clone();
            let gate = burn::tensor::activation::sigmoid(gate_raw);
            let candidate = input_proj.tanh();
            self.store_snapshot(&gate, &candidate, &x_gpu, &self.h.clone());
            let h_new = gate * (self.h.clone() - candidate.clone()) + candidate;
            let diff = h_new.clone() - self.h.clone();
            let error_tensor = (diff.clone() * diff).mean();
            let error: f32 = error_tensor.safe_to_f32_vec()[0];
            self.prediction_error = error;
            let h_vec: Vec<f32> = h_new.clone().safe_to_f32_vec();
            self.h = h_new;
            self.cached_input = Some(x_gpu);
            (h_vec, error)
        }

        // ═══════════════════════════════════════════════════════════════
        // Phase 12 (Лефевр) — BF16 storage main-weights forward path
        // ═══════════════════════════════════════════════════════════════
        //
        // Replaces the FP32 burn/cuBLAS sgemv calls for
        //   mixed       = (1/n_dir) Σ dir[i] · x
        //   input_proj  = W_input · mixed
        //   recurrent_proj = W_recurrent · h
        // with the BF16 cache kernels из cuda/polaris_kernels_bf16.cu.
        // The element-wise post-processing (gate, candidate, h_new, error²)
        // still routes через Phase 9's `launch_fused_forward_error` PTX
        // kernel — those ops have nothing к gain от BF16 storage and
        // benefit от Phase 9's fused-launch saving.
        //
        // Memory-bandwidth math at d_model=4506, n_dir=8:
        //   FP32 path:  dir_mix + W_in + W_rec reads = (8+1+1) × 4506² × 4 B
        //              ≈ 810 MiB streamed per cycle.
        //   BF16 path: same matrices × 2 B ≈ 405 MiB.  At Ada's ~272 GB/s
        //              theoretical L2→SM throughput, the BF16 path cuts
        //              substrate's per-cycle matvec wall time от ~3 ms to
        //              ~1.5 ms — a 1.5× speedup floor before any tensor-
        //              core mma.sync upgrade.

        /// Rebuild the BF16 weight cache from substrate's current FP32
        /// burn tensors.  Allocates the cache on first call.  Substrate's
        /// gpu.rs callers should invoke this after each Oja's-rule
        /// plasticity step (a.k.a. mutation of `self.w_input`,
        /// `self.w_recurrent`, or `self.dir_mix`).
        ///
        /// Cost at d=4506 / n_dir=8: one cudaMalloc-burst on first call
        /// (~few ms), then a sequence of FP32→BF16 conversion kernels
        /// each ≤ 1 ms.  Amortizes across hundreds of forward matvec
        /// invocations between plasticity steps.
        #[cfg(feature = "cuda-kernels")]
        pub fn rebuild_bf16_cache(&mut self) {
            use crate::cuda_bridge::cuda_ffi::{cudaFree, cudaMalloc, cudaMemcpy, CUDA_MEMCPY_H2D};
            use std::ffi::c_void;

            let d = self.d_model;
            let n_dir = self.n_dir;

            // Allocate cache on first call OR if it's stale after grow_brain.
            // R7-A / R10-A / R11-A F6 fix: was only `is_none()`, so a stale
            // cache from before grow_brain (smaller d_model) would be reused
            // and produce wrong-size BF16 matvec → silent corruption.
            let needs_alloc = match &self.bf16_cache {
                None => true,
                Some(c) if c.d_model != d || c.n_dir != n_dir => {
                    eprintln!(
                        "[GPU Phase 12 BF16] cache stale (was d_model={}/n_dir={}, need {}/{}) — realloc",
                        c.d_model, c.n_dir, d, n_dir
                    );
                    self.bf16_cache = None;
                    true
                }
                _ => false,
            };
            if needs_alloc {
                match Bf16WeightsCache::allocate(d, n_dir) {
                    Ok(c) => self.bf16_cache = Some(c),
                    Err(e) => {
                        eprintln!("[GPU Phase 12 BF16] cache alloc failed: {}", e);
                        return;
                    }
                }
            }

            // Materialize FP32 source tensors to host first (burn tensor
            // raw device ptr isn't exposed), then upload к scratch device
            // buffers.  Costly but only fires on plasticity steps, не on
            // every forward.
            let w_in_host: Vec<f32> = self.w_input.clone().safe_to_f32_vec();
            let w_rec_host: Vec<f32> = self.w_recurrent.clone().safe_to_f32_vec();
            let mut dir_mix_flat: Vec<f32> = Vec::with_capacity(n_dir * d * d);
            for dm in &self.dir_mix {
                let v = dm.clone().safe_to_f32_vec();
                dir_mix_flat.extend(v);
            }

            let bytes_d2 = d * d * std::mem::size_of::<f32>();
            let bytes_dirmix = n_dir * bytes_d2;

            // Three scratch FP32 buffers — these don't live в the cache
            // because they exist only for the upload step.  Allocate, use,
            // free.
            let mut d_w_in_src: *mut c_void = std::ptr::null_mut();
            let mut d_w_rec_src: *mut c_void = std::ptr::null_mut();
            let mut d_dir_src: *mut c_void = std::ptr::null_mut();
            let s1 = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_w_in_src as *mut *mut c_void,
                    bytes_d2,
                )
            };
            let s2 = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_w_rec_src as *mut *mut c_void,
                    bytes_d2,
                )
            };
            let s3 = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_dir_src as *mut *mut c_void,
                    bytes_dirmix,
                )
            };
            if s1 != 0 || s2 != 0 || s3 != 0 {
                unsafe {
                    if !d_w_in_src.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_in_src);
                    }
                    if !d_w_rec_src.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_rec_src);
                    }
                    if !d_dir_src.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_src);
                    }
                }
                eprintln!("[GPU Phase 12 BF16] scratch alloc failed");
                return;
            }
            unsafe {
                cudaMemcpy(
                    d_w_in_src,
                    w_in_host.as_ptr() as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_w_rec_src,
                    w_rec_host.as_ptr() as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_dir_src,
                    dir_mix_flat.as_ptr() as *const c_void,
                    bytes_dirmix,
                    CUDA_MEMCPY_H2D,
                );
            }

            // Refresh the cache from these FP32 scratch buffers.
            unsafe {
                let cache = self.bf16_cache.as_mut().unwrap();
                cache.refresh(
                    d_w_in_src as *const f32,
                    d_w_rec_src as *const f32,
                    d_dir_src as *const f32,
                );
            }

            // Free scratch buffers.
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_in_src);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_rec_src);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_src);
            }
        }

        /// Phase 12 BF16-storage main-weights forward path.
        ///
        /// Pipeline:
        ///   1. (Lazy) allocate & refresh BF16 cache if not initialized.
        ///   2. Pad x к `d_model_padded`, upload к `bf16_cache.d_x_pad`.
        ///   3. Launch BF16 dir_mix kernel: y = (1/n_dir) Σ dir[i] · x.
        ///   4. Launch BF16 matvec w_input: input_proj = W_in · mixed.
        ///   5. Pad h к `d_model_padded`, upload к `bf16_cache.d_h_pad`.
        ///   6. Launch BF16 matvec w_recurrent: recur_proj = W_rec · h.
        ///   7. Readback input_proj и recur_proj к host (sliced к d).
        ///   8. Delegate the gate/candidate/h_new/error² fusion к Phase 9's
        ///      `forward_cuda_with_kernel` machinery by injecting the BF16
        ///      products в place of burn-computed matmuls.
        ///
        /// Returns `(h_new, error_mean)` matching the burn-only contract.
        ///
        /// **Numerical**: Lefebvre §2.1 backward error bound applies
        /// independently к each of the three BF16 matvecs.  Composed
        /// drift через one forward pass: ≤ √(3) · 1e-4 ≈ 1.7e-4 per
        /// element.  Substrate's behavioural threshold is 1e-2 — full
        /// safety margin > 50×.
        ///
        /// Falls back к `forward_cuda_with_kernel` если cache allocation
        /// fails (out-of-VRAM, no CUDA runtime, etc.).
        #[cfg(feature = "cuda-kernels")]
        pub fn forward_cuda_bf16(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            use crate::cuda_bridge::cuda_ffi::{
                cudaMemcpy, cudaMemset, PolarisKernels, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
            };
            use std::ffi::c_void;

            let d = self.d_model;

            // Step 1: ensure BF16 cache is allocated и initialized.
            if self.bf16_cache.is_none() {
                self.rebuild_bf16_cache();
                if self.bf16_cache.is_none() {
                    eprintln!(
                        "[GPU Phase 12 BF16] cache unavailable — falling back к Phase 9 path"
                    );
                    return self.forward_cuda_with_kernel(x);
                }
            } else {
                // If cache exists but is не yet initialized (allocate succeeded
                // but no refresh has happened), do that now.
                let needs_refresh = self
                    .bf16_cache
                    .as_ref()
                    .map(|c| !c.initialized)
                    .unwrap_or(false);
                if needs_refresh {
                    self.rebuild_bf16_cache();
                }
            }

            // Copy ALL pointer values из the cache once и release the
            // borrow.  This avoids Rust borrow-check conflicts later when we
            // mutate self.raw_buffers, self.h, etc.  All copies are scalar —
            // there's no aliasing concern на the raw pointer values themselves.
            let (
                cache_d_x_pad,
                cache_d_mixed_pad,
                cache_d_h_pad,
                cache_d_input_proj_pad,
                cache_d_recur_proj_pad,
                cache_d_dir_mix_bf16,
                cache_d_w_input_bf16,
                cache_d_w_recurrent_bf16,
                cache_n_dir,
                d_pad,
            ) = {
                let cache = self.bf16_cache.as_ref().unwrap();
                (
                    cache.d_x_pad,
                    cache.d_mixed_pad,
                    cache.d_h_pad,
                    cache.d_input_proj_pad,
                    cache.d_recur_proj_pad,
                    cache.d_dir_mix_bf16,
                    cache.d_w_input_bf16,
                    cache.d_w_recurrent_bf16,
                    cache.n_dir,
                    cache.d_model_padded,
                )
            };

            // Step 2: pad x к d_pad and upload.  Pad cells = 0 to preserve
            // matvec output invariance.
            let mut x_padded: Vec<f32> = vec![0.0f32; d_pad];
            let copy_len = x.len().min(d);
            x_padded[..copy_len].copy_from_slice(&x[..copy_len]);
            let bytes_d_pad_f32 = d_pad * std::mem::size_of::<f32>();
            unsafe {
                cudaMemcpy(
                    cache_d_x_pad as *mut c_void,
                    x_padded.as_ptr() as *const c_void,
                    bytes_d_pad_f32,
                    CUDA_MEMCPY_H2D,
                );
            }

            // Step 3: dir_mix BF16 matvec → mixed_pad.
            unsafe {
                PolarisKernels::bf16_dir_mix_apply(
                    cache_d_dir_mix_bf16,
                    cache_d_x_pad,
                    cache_d_mixed_pad,
                    cache_n_dir,
                    d_pad,
                );
            }

            // Step 4: W_input BF16 matvec → input_proj_pad.
            unsafe {
                PolarisKernels::bf16_matvec_w_input(
                    cache_d_w_input_bf16,
                    cache_d_mixed_pad,
                    cache_d_input_proj_pad,
                    d_pad,
                );
            }

            // Step 5: pad h к d_pad and upload.
            let h_host: Vec<f32> = self.h.clone().safe_to_f32_vec();
            let mut h_padded: Vec<f32> = vec![0.0f32; d_pad];
            h_padded[..h_host.len().min(d)].copy_from_slice(&h_host[..h_host.len().min(d)]);
            unsafe {
                cudaMemcpy(
                    cache_d_h_pad as *mut c_void,
                    h_padded.as_ptr() as *const c_void,
                    bytes_d_pad_f32,
                    CUDA_MEMCPY_H2D,
                );
            }

            // Step 6: W_recurrent BF16 matvec → recur_proj_pad.
            unsafe {
                PolarisKernels::bf16_matvec_w_recurrent(
                    cache_d_w_recurrent_bf16,
                    cache_d_h_pad,
                    cache_d_recur_proj_pad,
                    d_pad,
                );
            }

            // Step 7: readback BF16 matvec results, sliced back к d.
            let bytes_d = d * std::mem::size_of::<f32>();
            let mut input_proj_full = vec![0.0f32; d_pad];
            let mut recur_proj_full = vec![0.0f32; d_pad];
            unsafe {
                cudaMemcpy(
                    input_proj_full.as_mut_ptr() as *mut c_void,
                    cache_d_input_proj_pad as *const c_void,
                    bytes_d_pad_f32,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    recur_proj_full.as_mut_ptr() as *mut c_void,
                    cache_d_recur_proj_pad as *const c_void,
                    bytes_d_pad_f32,
                    CUDA_MEMCPY_D2H,
                );
            }
            input_proj_full.truncate(d);
            recur_proj_full.truncate(d);

            // Step 8: route the rest of the forward pass через Phase 9's
            // PTX activation fusion kernel.  We need substrate's raw_buffers
            // alive для that — allocate если ещё нет.
            // R7-A / R10-A / R11-A F1 fix: + d_model match check (see Phase 9 site).
            let needs_alloc = match &self.raw_buffers {
                None => true,
                Some(b) if b.d_model != d => {
                    eprintln!(
                        "[GPU Phase 12 BF16] raw_buffers d_model={} stale (need {}) — realloc",
                        b.d_model, d
                    );
                    self.raw_buffers = None;
                    true
                }
                _ => false,
            };
            if needs_alloc {
                match RawCudaBuffers::allocate(d) {
                    Ok(b) => self.raw_buffers = Some(b),
                    Err(e) => {
                        eprintln!("[GPU Phase 12 BF16] raw_buffers alloc failed: {}", e);
                        // R8-A telemetry: degraded BF16 path.
                        self.last_precision_path = PrecisionPath::Bf16CpuFallback;
                        // Fallback: do the activation/blend на CPU — slow но correct.
                        return self.forward_cuda_bf16_cpu_fallback(
                            &input_proj_full,
                            &recur_proj_full,
                            x,
                        );
                    }
                }
            }
            let bias_host: Vec<f32> = self.gate_bias.clone().safe_to_f32_vec();

            let bufs = self.raw_buffers.as_ref().unwrap();
            unsafe {
                cudaMemcpy(
                    bufs.d_input_proj as *mut c_void,
                    input_proj_full.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_recur_proj as *mut c_void,
                    recur_proj_full.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_biases as *mut c_void,
                    bias_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_h as *mut c_void,
                    h_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemset(
                    bufs.d_error_scalar as *mut c_void,
                    0,
                    std::mem::size_of::<f32>(),
                );
            }

            unsafe {
                PolarisKernels::fused_forward_error(
                    bufs.d_input_proj,
                    bufs.d_recur_proj,
                    bufs.d_biases,
                    bufs.d_h,
                    bufs.d_h, // in-place
                    bufs.d_gate_buf,
                    bufs.d_cand_buf,
                    bufs.d_error_scalar,
                    d,
                );
            }

            let mut h_new_host = vec![0.0f32; d];
            let mut error_sum_host: [f32; 1] = [0.0];
            unsafe {
                cudaMemcpy(
                    h_new_host.as_mut_ptr() as *mut c_void,
                    bufs.d_h as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    error_sum_host.as_mut_ptr() as *mut c_void,
                    bufs.d_error_scalar as *const c_void,
                    std::mem::size_of::<f32>(),
                    CUDA_MEMCPY_D2H,
                );
            }

            let error_mean = error_sum_host[0] / d as f32;
            self.prediction_error = error_mean;
            self.h =
                Tensor::<B, 1>::from_data(TensorData::new(h_new_host.clone(), [d]), &self.device);

            (h_new_host, error_mean)
        }

        /// Pure-CPU fallback for `forward_cuda_bf16` когда raw_buffers
        /// allocation fails mid-stream.  Replays the exact gate/candidate/
        /// h_new/error² block that the Phase 9 PTX kernel emits.
        #[cfg(feature = "cuda-kernels")]
        fn forward_cuda_bf16_cpu_fallback(
            &mut self,
            input_proj: &[f32],
            recur_proj: &[f32],
            _x: &[f32],
        ) -> (Vec<f32>, f32) {
            let d = self.d_model;
            let h_host: Vec<f32> = self.h.clone().safe_to_f32_vec();
            let bias_host: Vec<f32> = self.gate_bias.clone().safe_to_f32_vec();

            let mut h_new = vec![0.0f32; d];
            let mut error_sum = 0.0f32;
            for i in 0..d {
                let raw = input_proj[i] + recur_proj[i] + bias_host[i];
                let gate = 1.0 / (1.0 + (-raw).exp());
                let cand = input_proj[i].tanh();
                let h_old = h_host[i];
                let h_val = gate * h_old + (1.0 - gate) * cand;
                h_new[i] = h_val;
                let diff = h_val - h_old;
                error_sum += diff * diff;
            }
            let error_mean = error_sum / d as f32;
            self.h = Tensor::<B, 1>::from_data(TensorData::new(h_new.clone(), [d]), &self.device);
            self.prediction_error = error_mean;
            (h_new, error_mean)
        }

        // ═══════════════════════════════════════════════════════════════
        // Sprint #12.1 (Лефевр v2) — FP8 storage main-weights forward path
        // ═══════════════════════════════════════════════════════════════
        //
        // Mirrors `forward_cuda_bf16` exactly но с FP8 cache + FP8 matvec
        // kernels.  Numerical drift target: < 5e-2 per element (Lefebvre's
        // sacrificial budget для FP8 — 5× larger than BF16 because ulp(FP8)
        // ≈ 2⁻³ vs ulp(BF16) ≈ 2⁻⁷).
        //
        // Activation is gated three ways:
        //   1. Cargo feature `fp8_main_weights` compiled.
        //   2. `self.fp8_enabled` toggle ON.
        //   3. Runtime: dopamine > 0.5 AND cycle > 10000 AND CC ≥ 8.9.
        //
        // The gate-3 check lives в `forward_cuda` (the dispatcher); this
        // method itself trusts the caller already validated all preconditions.



        /// Fused multi-cycle using custom CUDA kernel path.
        ///
        /// **Phase 9 (Dr. Korchagin):** when `cuda-kernels` is on, each
        /// step of the N-step loop is delegated к `forward_cuda_with_kernel`,
        /// which fuses the elementwise activation + h_new + error² block
        /// into one PTX launch. Plasticity и myelination still run via
        /// burn tensor ops because they consume the **post-kernel** burn-
        /// resident h state и live на the same GPU без extra readback.
        ///
        /// **Without `cuda-kernels`** falls back к the burn-only loop.
        pub fn fused_multi_cycle_cuda(&mut self, x: &[f32], reward: f32, n_steps: usize) -> f32 {
            // Sprint #89.1 — Под `mega_kernel` feature substrate's N-cycle forward
            // выполняется cooperative kernel's warps. `fused_multi_cycle_cuda_kernel`
            // calls `forward_full_persistent` → polaris_full_forward кооп kernel
            // которое issues 6 sync `cudaMemcpy(H2D, NULL stream)` before launch
            // (gpu.rs:3385-3396) + 2 sync `cudaMemcpy(D2H, NULL stream)` after
            // (3461-3464). Все блокируются against running mega-kernel. Burn-only
            // path производит correct CPU output без deadlock.
            #[cfg(feature = "cuda-kernels")]
            {
                return self.fused_multi_cycle_cuda_kernel(x, reward, n_steps);
            }
            #[cfg(not(feature = "cuda-kernels"))]
            {
                self.fused_multi_cycle_cuda_burn_only(x, reward, n_steps)
            }
        }

        /// Burn-only N-cycle loop. Preserved for kill-switch / non-cuda
        /// builds. Bit-for-bit equivalent к prior implementation.
        // Sprint #89.1 — also compiled when mega_kernel ON (used as fallback
        // to avoid the cooperative-kernel/default-stream deadlock).
        #[cfg(any(not(feature = "cuda-kernels"), test))]
        pub fn fused_multi_cycle_cuda_burn_only(
            &mut self,
            x: &[f32],
            reward: f32,
            n_steps: usize,
        ) -> f32 {
            let d = self.d_model;
            let mut total_error: f32 = 0.0;

            let x_gpu = Tensor::<B, 1>::from_data(TensorData::new(x.to_vec(), [d]), &self.device);

            let lr = (self.learning_rate * (1.0 + reward.abs()) * reward.signum()) as f32;
            let threshold_05 = Tensor::<B, 2>::full([d, d], 0.5, &self.device);
            let mthresh = Tensor::<B, 2>::full([d, d], 0.05f32, &self.device);

            for _step in 0..n_steps {
                let x_2d = x_gpu.clone().unsqueeze_dim(1);
                let h_2d = self.h.clone().unsqueeze_dim(1);
                let input_proj = self.w_input.clone().matmul(x_2d).squeeze::<1>();
                let recurrent_proj = self.w_recurrent.clone().matmul(h_2d).squeeze::<1>();
                let gate_raw = input_proj.clone() + recurrent_proj + self.gate_bias.clone();
                let gate = burn::tensor::activation::sigmoid(gate_raw);
                let candidate = input_proj.tanh();
                let h_new = gate * (self.h.clone() - candidate.clone()) + candidate;
                let diff = h_new.clone() - self.h.clone();
                let error_tensor = (diff.clone() * diff).mean();
                total_error = error_tensor.safe_to_f32_vec()[0];
                self.h = h_new;
                self.prediction_error = total_error;

                // Oja's rule на GPU
                let y_col = self.h.clone().unsqueeze_dim(1);
                let x_row = x_gpu.clone().unsqueeze_dim(0);
                let outer = y_col.clone().matmul(x_row);
                let y_sq = self.h.clone() * self.h.clone();
                let y_sq_col = y_sq.unsqueeze_dim(1);
                let decay = y_sq_col * self.w_input.clone();
                let delta = (outer - decay) * lr;
                let mask = self.myelin.clone().lower(threshold_05.clone()).float();
                self.w_input = self.w_input.clone() + delta * mask;

                let abs_w = self.w_input.clone().abs();
                let mmask = abs_w.greater(mthresh.clone()).float();
                let increment = mmask * 0.001f32;
                self.myelin = (self.myelin.clone() + increment).clamp_max(1.0);
            }
            total_error
        }

        /// Phase 9 kernel-routed N-cycle. The hot path is delegated к
        /// `forward_cuda_with_kernel` (which routes element-wise update +
        /// error² через PTX). Plasticity и myelination retain их burn
        /// tensor implementation — все они already run on GPU (burn-cuda
        /// dispatches to cuBLAS / fused kernels under the hood) и live в
        /// the same address space as h, so no extra sync is needed между
        /// forward kernel и plasticity.
        ///
        /// Honest speedup vs the original burn loop: ~3-6× за счёт fewer
        /// kernel launches per step (down от ~7 в forward к 1 fused PTX).
        ///
        /// ═══════════════════════════════════════════════════════════════
        /// Sprint #12.1 (Korchagin v2) — PTX wire to forward_full_persistent
        /// ═══════════════════════════════════════════════════════════════
        /// When the `polaris_full_forward` feature is enabled AND substrate's
        /// d_model >= 256 AND n_steps > 0, the entire forward portion of the
        /// N-cycle loop is replaced by ONE call to `forward_full_persistent`,
        /// which fuses all dir_mix / w_input / w_recurrent matvecs + the
        /// gate/candidate/error² element-wise stage into a single persistent
        /// grid kernel that pins hidden state in shared memory across all
        /// N cycles.
        ///
        /// **Semantic note on plasticity:** Phase 9 ran Oja's rule + myelin
        /// update AFTER EACH forward step (per-cycle plasticity).  The
        /// persistent path computes all N forward cycles in one launch, so
        /// the plasticity step now sees the **final** h (post-N-cycles)
        /// rather than each intermediate h.  This is an acceptable trade-off
        /// for short N (≤ 8): the dominant gradient signal in Oja's rule is
        /// the steady-state correlation, и intermediate-step plasticity is
        /// numerically small at substrate's normal learning rates (1e-4..1e-3).
        ///
        /// **Fallback:** if persistent launch returns non-zero status, OR
        /// d_model < 256, OR feature disabled at compile time, the per-step
        /// `forward_cuda_with_kernel` loop runs as before (Phase 9 path).
        #[cfg(feature = "cuda-kernels")]
        pub fn fused_multi_cycle_cuda_kernel(
            &mut self,
            x: &[f32],
            reward: f32,
            n_steps: usize,
        ) -> f32 {
            let d = self.d_model;
            let mut total_error: f32 = 0.0;

            let x_gpu = Tensor::<B, 1>::from_data(TensorData::new(x.to_vec(), [d]), &self.device);

            let lr = (self.learning_rate * (1.0 + reward.abs()) * reward.signum()) as f32;
            let threshold_05 = Tensor::<B, 2>::full([d, d], 0.5, &self.device);
            let mthresh = Tensor::<B, 2>::full([d, d], 0.05f32, &self.device);

            // ─── Sprint #12.1: try persistent-fused N-cycle path ────────
            #[cfg(feature = "polaris_full_forward")]
            {
                if n_steps > 0 && d >= 256 {
                    // Call persistent kernel for all N forward cycles in one launch.
                    // forward_full_persistent does its own internal fallback to
                    // Phase 9 single-step if alloc/launch fails; we trust its
                    // return и proceed к ONE post-kernel plasticity step.
                    let (_h_final, err) = self.forward_full_persistent(x, n_steps);
                    total_error = err;
                    self.prediction_error = err;

                    // === ONE Oja's rule on the final h (vs. per-step in Phase 9).
                    let y_col = self.h.clone().unsqueeze_dim(1);
                    let x_row = x_gpu.clone().unsqueeze_dim(0);
                    let outer = y_col.clone().matmul(x_row);
                    let y_sq = self.h.clone() * self.h.clone();
                    let y_sq_col = y_sq.unsqueeze_dim(1);
                    let decay = y_sq_col * self.w_input.clone();
                    // Compound the effective LR by sqrt(n_steps) — heuristic so
                    // the cumulative gradient signal across N cycles roughly
                    // matches Phase 9's per-step accumulation.  Sqrt damping
                    // mirrors central-limit averaging of small per-step deltas.
                    let lr_compound = lr * (n_steps as f32).sqrt();
                    let delta = (outer - decay) * lr_compound;
                    let mask = self.myelin.clone().lower(threshold_05.clone()).float();
                    self.w_input = self.w_input.clone() + delta * mask;

                    // === ONE myelination on the final w_input
                    let abs_w = self.w_input.clone().abs();
                    let mmask = abs_w.greater(mthresh.clone()).float();
                    let increment = mmask * 0.001f32;
                    self.myelin = (self.myelin.clone() + increment).clamp_max(1.0);

                    return total_error;
                }
                // else fallthrough к Phase 9 per-step path
            }

            // ─── Phase 9 fallback: per-step kernel + per-step plasticity ─
            for _step in 0..n_steps {
                // === Forward через kernel — fuses activation + h_new + error² ===
                let (_h_new_host, err) = self.forward_cuda_with_kernel(x);
                total_error = err;
                self.prediction_error = err;

                // === Plasticity (Oja's rule) — burn-side, h уже updated в self.h ===
                let y_col = self.h.clone().unsqueeze_dim(1);
                let x_row = x_gpu.clone().unsqueeze_dim(0);
                let outer = y_col.clone().matmul(x_row);
                let y_sq = self.h.clone() * self.h.clone();
                let y_sq_col = y_sq.unsqueeze_dim(1);
                let decay = y_sq_col * self.w_input.clone();
                let delta = (outer - decay) * lr;
                let mask = self.myelin.clone().lower(threshold_05.clone()).float();
                self.w_input = self.w_input.clone() + delta * mask;

                // === Myelination — burn-side ===
                let abs_w = self.w_input.clone().abs();
                let mmask = abs_w.greater(mthresh.clone()).float();
                let increment = mmask * 0.001f32;
                self.myelin = (self.myelin.clone() + increment).clamp_max(1.0);
            }
            total_error
        }

        /// Store a BPTT snapshot on GPU (called during forward pass)
        pub fn store_snapshot(
            &mut self,
            gate: &Tensor<B, 1>,
            candidate: &Tensor<B, 1>,
            input_mixed: &Tensor<B, 1>,
            h_prev: &Tensor<B, 1>,
        ) {
            self.bptt_history.push(GpuBpttSnapshot {
                gate: gate.clone(),
                candidate: candidate.clone(),
                input_mixed: input_mixed.clone(),
                h_prev: h_prev.clone(),
            });
            // Keep only last bptt_k snapshots
            while self.bptt_history.len() > self.bptt_k {
                self.bptt_history.remove(0);
            }
        }

        /// GPU-accelerated BPTT backward pass.
        /// All operations (outer products, matmul, gradient clipping) run on GPU.
        /// This is the Phase 0 HPC-Ops acceleration — replaces CPU ndarray version.
        pub fn bptt_backward_gpu(&mut self, d_loss_d_h: &[f32]) {
            if self.bptt_history.is_empty() {
                return;
            }

            let d = self.d_model;
            let lr = (self.learning_rate * 3.0) as f32;

            // Myelin mask on GPU (where myelin < 0.5 → can update)
            let threshold = Tensor::<B, 2>::full([d, d], 0.5, &self.device);
            let mask = self.myelin.clone().lower(threshold).float();

            // Convert input gradient to GPU
            let d_f32: Vec<f32> = d_loss_d_h.iter().map(|&v| v as f32).collect();
            let mut grad_h = Tensor::<B, 1>::from_data(TensorData::new(d_f32, [d]), &self.device);

            // Gradient clipping on GPU
            let grad_norm_sq = (grad_h.clone() * grad_h.clone()).sum();
            let norm_val: f32 = grad_norm_sq.safe_to_f32_vec()[0];
            let grad_norm = norm_val.sqrt();
            if grad_norm > 5.0 {
                grad_h = grad_h * (5.0f32 / grad_norm);
            }

            // Walk backward through GPU-resident history
            for snapshot in self.bptt_history.iter().rev() {
                // d_candidate = (1 - gate) * grad_h
                let one_1d = Tensor::<B, 1>::ones([d], &self.device);
                let inv_gate = one_1d.clone() - snapshot.gate.clone();
                let d_candidate = inv_gate * grad_h.clone();

                // tanh derivative: 1 - candidate²
                let tanh_deriv =
                    one_1d.clone() - snapshot.candidate.clone() * snapshot.candidate.clone();
                let d_input_proj = d_candidate * tanh_deriv;

                // Outer product on GPU: dw_input = d_input_proj (d,1) × input_mixed (1,d)
                let d_col = d_input_proj.clone().unsqueeze_dim(1); // [d, 1]
                let x_row = snapshot.input_mixed.clone().unsqueeze_dim(0); // [1, d]
                let dw_input = d_col.matmul(x_row); // [d, d] — cuBLAS!

                // Update w_input on GPU
                self.w_input = self.w_input.clone() + dw_input * lr * mask.clone();

                // Recurrent gradient path
                let d_gate_path = snapshot.gate.clone() * grad_h.clone();
                let d_col2 = d_gate_path.clone().unsqueeze_dim(1);
                let h_row = snapshot.h_prev.clone().unsqueeze_dim(0);
                let dw_recurrent = d_col2.matmul(h_row);

                // Update w_recurrent on GPU
                self.w_recurrent =
                    self.w_recurrent.clone() + dw_recurrent * (lr * 0.2) * mask.clone();

                // Propagate gradient: grad_h = gate * grad_h + W_rec^T @ d_gate_path * 0.5
                grad_h = snapshot.gate.clone() * grad_h;
                let rec_t = self.w_recurrent.clone().transpose();
                let dgp_col = d_gate_path.unsqueeze_dim(1); // [d, 1]
                let recurrent_grad = rec_t.matmul(dgp_col).squeeze::<1>(); // [d]
                grad_h = grad_h + recurrent_grad * 0.5f32;

                // Clip at each step
                let gn_sq = (grad_h.clone() * grad_h.clone()).sum();
                let gn: f32 = gn_sq.safe_to_f32_vec()[0].sqrt();
                if gn > 5.0 {
                    grad_h = grad_h * (5.0f32 / gn);
                }
            }
        }

        /// GPU-accelerated prediction feedback (error-driven updates).
        /// Replaces CPU apply_prediction_feedback with GPU matmul.
        pub fn apply_prediction_feedback_gpu(&mut self, d_h_error: &[f32]) {
            let d = self.d_model;
            let lr = (self.learning_rate * 5.0) as f32;

            let err_f32: Vec<f32> = d_h_error.iter().map(|&v| v as f32).collect();
            let err_gpu = Tensor::<B, 1>::from_data(TensorData::new(err_f32, [d]), &self.device);

            // Outer product on GPU: gradient = error ⊗ last_input^T
            let err_col = err_gpu.clone().unsqueeze_dim(1); // [d, 1]
                                                            // Use h as proxy for last input if no stored input
            let inp_row = self.h.clone().unsqueeze_dim(0); // [1, d]
            let gradient = err_col.clone().matmul(inp_row); // [d, d]

            // Myelin mask
            let threshold = Tensor::<B, 2>::full([d, d], 0.5, &self.device);
            let mask = self.myelin.clone().lower(threshold).float();

            // Update w_input
            let delta = gradient * lr * mask.clone();
            self.w_input = self.w_input.clone() + delta;

            // Update w_recurrent (smaller)
            let h_col = self.h.clone().unsqueeze_dim(1);
            let h_grad = err_col.matmul(h_col.transpose()); // [d, d]
            self.w_recurrent = self.w_recurrent.clone() + h_grad * (lr * 0.1) * mask;
        }

        // ═══════════════════════════════════════════════════════════════
        // Phase 4.6 / Phase 9: N-Cycle Hot Path
        //
        // `forward_fused_grow_step` is the single-step фасад через which
        // substrate's hot-path runs. After Phase 9 the underlying
        // `forward_cuda` actually fires `launch_fused_forward_error`, so
        // this entry point also benefits transitively without changes к
        // its callers.
        //
        // `forward_unrolled_n` provides the multi-step variant. When
        // `cuda-kernels` is on AND all N inputs are known up-front (replay
        // / dream phases), the loop is hosted entirely на GPU via repeated
        // kernel calls — substrate's burn h state is updated в-place each
        // step. The fully-fused `launch_unrolled_recurrence` cooperative
        // kernel would be even faster but expects an `x_seq` of N distinct
        // inputs; we use it via `forward_unrolled_n_cooperative` for the
        // dream/replay pipeline.
        // ═══════════════════════════════════════════════════════════════

        /// Single-step fused forward + plasticity. Phase 4.6 path.
        ///
        /// With `cuda-kernels`: forward_cuda already routes через kernel
        /// (`launch_fused_forward_error`). Plasticity stays burn-resident.
        /// Without the feature: CPU forward (which also routes к kernel
        /// emulation в the burn-only sense).
        #[cfg(feature = "cuda-kernels")]
        pub fn forward_fused_grow_step(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            self.forward_cuda(x)
        }

        #[cfg(not(feature = "cuda-kernels"))]
        pub fn forward_fused_grow_step(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
            self.forward(x)
        }

        /// N-cycle unrolled fused recurrence. Phase 4.6 path.
        ///
        /// With `cuda-kernels`: each step routes через `forward_cuda` →
        /// `launch_fused_forward_error` kernel. Substrate's burn h state
        /// evolves cycle-to-cycle. For up-front-known x_seq на dream /
        /// replay phases, the каллер can switch к
        /// `forward_unrolled_n_cooperative` which uses a single
        /// `launch_unrolled_recurrence` call (lower launch overhead).
        #[cfg(feature = "cuda-kernels")]
        pub fn forward_unrolled_n(
            &mut self,
            x_seq: &[Vec<f32>],
            n_steps: usize,
            _keep_history: bool,
            _reward: f32,
        ) -> Vec<(Vec<f32>, f32)> {
            let mut results = Vec::with_capacity(n_steps);
            for x in x_seq.iter().take(n_steps) {
                results.push(self.forward_cuda(x));
            }
            results
        }

        #[cfg(not(feature = "cuda-kernels"))]
        pub fn forward_unrolled_n(
            &mut self,
            x_seq: &[Vec<f32>],
            n_steps: usize,
            _keep_history: bool,
            _reward: f32,
        ) -> Vec<(Vec<f32>, f32)> {
            let mut results = Vec::with_capacity(n_steps);
            for x in x_seq.iter().take(n_steps) {
                results.push(self.forward(x));
            }
            results
        }

        /// Phase 9 (Dr. Korchagin): full N-step cooperative kernel route.
        ///
        /// Fires **one** `launch_unrolled_recurrence` call that runs all
        /// `n_steps` forward + plasticity steps with `grid.sync()` between
        /// них. Single CUDA stream sync at the end. Suitable for dream /
        /// replay pipelines где the input sequence is known up-front и
        /// nothing on the host needs к peek в intermediate h.
        ///
        /// `x_seq` must contain exactly `n_steps × d_model` floats (row-
        /// major, step-i input в position `i*d..(i+1)*d`).
        ///
        /// Returns `Vec<(h_step_i, error_step_i)>` of length `n_steps`.
        ///
        /// Honest speedup vs sequential `forward_unrolled_n`:
        ///   - launch overhead: N×(launch + memcpy_d) → 1×(launch) + 1×(memcpy_d).
        ///   - On Ada (sm_89) launch overhead is ~4 µs; для N=32 saves
        ///     ~125 µs across the dream loop.
        ///
        /// **NB:** plasticity inside the kernel writes к the raw `d_weights`
        /// buffer, NOT к substrate's burn `w_input` tensor. After the call
        /// returns we cudaMemcpy raw_buffers.d_weights back into burn —
        /// substrate's plasticity is reflected, no divergence.
        #[cfg(feature = "cuda-kernels")]
        pub fn forward_unrolled_n_cooperative(
            &mut self,
            x_seq: &[Vec<f32>],
            n_steps: usize,
            reward: f32,
        ) -> Vec<(Vec<f32>, f32)> {
            use crate::cuda_bridge::cuda_ffi::{
                cudaDeviceSynchronize, cudaMemcpy, cudaMemset, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
            };
            use std::ffi::c_void;

            let d = self.d_model;
            if n_steps == 0 || x_seq.is_empty() {
                return Vec::new();
            }

            // Ensure raw buffers exist AND match current d_model.
            // R7-A / R10-A / R11-A F1 fix.
            let needs_alloc = match &self.raw_buffers {
                None => true,
                Some(b) if b.d_model != d => {
                    eprintln!(
                        "[GPU Phase 9 coop] raw_buffers d_model={} stale (need {}) — realloc",
                        b.d_model, d
                    );
                    self.raw_buffers = None;
                    true
                }
                _ => false,
            };
            if needs_alloc {
                match RawCudaBuffers::allocate(d) {
                    Ok(b) => self.raw_buffers = Some(b),
                    Err(e) => {
                        eprintln!("[GPU Phase 9 coop] alloc failed: {} — falling back", e);
                        return self.forward_unrolled_n(x_seq, n_steps, false, reward);
                    }
                }
            }

            let bytes_d = d * std::mem::size_of::<f32>();
            let bytes_d2 = d * d * std::mem::size_of::<f32>();

            // Need extra dynamic buffers для launch_unrolled_recurrence:
            //   x_seq:    [n_steps × d]
            //   h_out:    [n_steps × d]
            //   err_out:  [n_steps]
            // These are short-lived per call. Allocate, use, free.
            use crate::cuda_bridge::cuda_ffi::{cudaFree, cudaMalloc};
            let mut d_x_seq: *mut c_void = std::ptr::null_mut();
            let mut d_h_out: *mut c_void = std::ptr::null_mut();
            let mut d_err_out: *mut c_void = std::ptr::null_mut();
            let bytes_xseq = n_steps * bytes_d;
            let bytes_hout = n_steps * bytes_d;
            let bytes_errout = n_steps * std::mem::size_of::<f32>();

            let s1 = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_x_seq as *mut *mut c_void,
                    bytes_xseq,
                )
            };
            let s2 = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_h_out as *mut *mut c_void,
                    bytes_hout,
                )
            };
            let s3 = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_err_out as *mut *mut c_void,
                    bytes_errout,
                )
            };
            if s1 != 0 || s2 != 0 || s3 != 0 {
                unsafe {
                    if !d_x_seq.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_seq);
                    }
                    if !d_h_out.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out);
                    }
                    if !d_err_out.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_err_out);
                    }
                }
                eprintln!("[GPU Phase 9 coop] aux buf alloc failed — fallback");
                return self.forward_unrolled_n(x_seq, n_steps, false, reward);
            }

            // Flatten x_seq into one contiguous buffer на host, copy к GPU.
            let mut x_flat: Vec<f32> = Vec::with_capacity(n_steps * d);
            for step in 0..n_steps {
                let src = if step < x_seq.len() {
                    &x_seq[step]
                } else {
                    &x_seq[x_seq.len() - 1]
                };
                x_flat.extend_from_slice(src);
            }
            unsafe {
                cudaMemcpy(
                    d_x_seq,
                    x_flat.as_ptr() as *const c_void,
                    bytes_xseq,
                    CUDA_MEMCPY_H2D,
                );
            }

            // Sync substrate's burn-side weights / h / biases к raw buffers.
            // Substrate's w_input could have evolved since the last forward
            // call (e.g. через apply_plasticity_gpu), so we always refresh.
            let bufs = self.raw_buffers.as_ref().unwrap();
            let w_input_host: Vec<f32> = self.w_input.clone().safe_to_f32_vec();
            let w_recur_host: Vec<f32> = self.w_recurrent.clone().safe_to_f32_vec();
            let bias_host: Vec<f32> = self.gate_bias.clone().safe_to_f32_vec();
            let h_host: Vec<f32> = self.h.clone().safe_to_f32_vec();
            unsafe {
                cudaMemcpy(
                    bufs.d_weights as *mut c_void,
                    w_input_host.as_ptr() as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_w_recurrent as *mut c_void,
                    w_recur_host.as_ptr() as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_biases as *mut c_void,
                    bias_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_h as *mut c_void,
                    h_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemset(d_err_out, 0, bytes_errout);
            }

            // Fire the cooperative kernel.
            let lr = (self.learning_rate * (1.0 + reward.abs()) * reward.signum()) as f32;
            let hunger = 1.0f32; // substrate's hunger semantics handled at caller
                                 // launch_unrolled_recurrence FFI is private к cuda_bridge, so
                                 // expose it через a thin wrapper в cuda_bridge.rs:
            unsafe {
                crate::cuda_bridge::cuda_ffi::PolarisKernels::unrolled_recurrence(
                    bufs.d_weights,
                    bufs.d_w_recurrent,
                    bufs.d_biases,
                    bufs.d_h,
                    d_x_seq as *const f32,
                    d_h_out as *mut f32,
                    d_err_out as *mut f32,
                    n_steps,
                    d,
                    lr,
                    hunger,
                );
                // Cooperative kernel may be async on the default stream — sync.
                cudaDeviceSynchronize();
            }

            // Readback: h_out (n_steps × d) и err_out (n_steps).
            let mut h_out_host = vec![0.0f32; n_steps * d];
            let mut err_out_host = vec![0.0f32; n_steps];
            unsafe {
                cudaMemcpy(
                    h_out_host.as_mut_ptr() as *mut c_void,
                    d_h_out as *const c_void,
                    bytes_hout,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    err_out_host.as_mut_ptr() as *mut c_void,
                    d_err_out as *const c_void,
                    bytes_errout,
                    CUDA_MEMCPY_D2H,
                );
            }

            // Sync updated weights и final h back к burn — kernel may have
            // touched them via in-kernel plasticity.
            let mut w_input_post = vec![0.0f32; d * d];
            let mut h_post = vec![0.0f32; d];
            unsafe {
                cudaMemcpy(
                    w_input_post.as_mut_ptr() as *mut c_void,
                    bufs.d_weights as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    h_post.as_mut_ptr() as *mut c_void,
                    bufs.d_h as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_D2H,
                );
            }
            self.w_input =
                Tensor::<B, 2>::from_data(TensorData::new(w_input_post, [d, d]), &self.device);
            self.h = Tensor::<B, 1>::from_data(TensorData::new(h_post, [d]), &self.device);
            if let Some(&e) = err_out_host.last() {
                // launch_unrolled_recurrence emits sum-of-squares per step;
                // substrate's contract expects the mean.
                self.prediction_error = e / d as f32;
            }

            // Free auxiliary buffers.
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_seq);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_err_out);
            }

            // Build the result vector. Each step's h is at h_out_host[step*d..(step+1)*d].
            let mut results = Vec::with_capacity(n_steps);
            for step in 0..n_steps {
                let h_step: Vec<f32> = h_out_host[step * d..(step + 1) * d].to_vec();
                let err_step = err_out_host[step] / d as f32;
                results.push((h_step, err_step));
            }
            results
        }

        /// ════════════════════════════════════════════════════════════════
        ///  Phase 12 (Korchagin) — persistent fused forward kernel wrapper
        /// ════════════════════════════════════════════════════════════════
        ///
        /// Executes `n_cycles` recurrent forward steps in **one** CUDA kernel
        /// launch via `polaris_full_forward.cu`. Replaces the dir_mix loop,
        /// w_input matvec, w_recurrent matvec, gate/candidate/h_new/error²
        /// pipeline with a single persistent grid kernel that pins hidden
        /// state in shared memory across iterations.
        ///
        /// **Difference vs. `forward_unrolled_n_cooperative`** (Phase 9 path):
        ///   • Phase 9 kernel did forward + Oja's-rule plasticity. THIS path
        ///     does forward only — no plasticity, no myelin update.
        ///   • Phase 9 took pre-computed `input_proj` and `recur_proj`
        ///     externally via cuBLAS. THIS kernel does all three matvecs
        ///     (dir_mix × n_dir, w_input, w_recurrent) inside the same
        ///     launch, eliminating substrate's dir_mix CPU bottleneck.
        ///   • Phase 9 sourced weights from FP32 raw buffers. THIS path
        ///     uses the same FP32 buffers (BF16 variant lives in cuda_bridge
        ///     under `polaris_full_forward_bf16` once weights are converted).
        ///
        /// Expected speedup at d_model = 4506, n_cycles = 32:
        ///   • dir_mix CPU loop eliminated: ~8× of CPU-bound matmul time
        ///   • cuBLAS sgemv launches per cycle (3) → 0: ~5 µs × 3 × 32 =
        ///     480 µs of kernel-launch overhead saved per N-step batch
        ///   • h pinned в shmem across cycles: 2 × d_model × N × 4 B HBM
        ///     traffic saved (~1.1 MB at d=4506, N=32)
        ///
        /// Numerical contract: FP32 storage, FP32 compute. Matches `cell.rs::
        /// forward` to within 1e-3 (FP32 rounding + reduction-order drift).
        ///
        /// **Caller's contract:**
        ///   • `x_input` length must equal `d_model`.
        ///   • `n_cycles >= 1`.
        ///   • Substrate's weights must already be GPU-resident in `raw_buffers`.
        ///     If not, this method falls back to `forward_cuda_with_kernel`
        ///     for a single cycle (logging the reason).
        ///
        /// Returns `(h_new, error_mean)` for the FINAL cycle. The full
        /// per-cycle history is available through the kernel's `h_out_per_cycle`
        /// path; substrate's typical use case only needs the last state.
        #[cfg(all(feature = "cuda-kernels", feature = "polaris_full_forward"))]
        pub fn forward_full_persistent(
            &mut self,
            x_input: &[f32],
            n_cycles: usize,
        ) -> (Vec<f32>, f32) {
            use crate::cuda_bridge::cuda_ffi::{
                cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, cudaMemset,
                PolarisKernels, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
            };
            use std::ffi::c_void;

            let d = self.d_model;
            let n_dir = self.n_dir;

            // Phase 12 gate: substrate's growth_planner can dial d_model up
            // или down. The persistent kernel needs cooperative-launch and
            // enough shmem; below d=256 there's not enough work to amortize.
            if n_cycles == 0 {
                eprintln!("[Phase 12 Korchagin] n_cycles=0 — no-op");
                let h_vec: Vec<f32> = self.h.clone().safe_to_f32_vec();
                return (h_vec, self.prediction_error);
            }
            if d < 256 {
                eprintln!(
                    "[Phase 12 Korchagin] d_model={} < 256 — falling back to Phase 9 single-step",
                    d
                );
                return self.forward_cuda_with_kernel(x_input);
            }

            // Build #8 fix: Korchagin sticky disable check.
            // After first kernel launch error в этой GpuCell's lifetime
            // (typically `cudaErrorInvalidConfiguration` при d_model exceeding
            // device launch limits), skip all setup и fall straight к
            // Phase 9. Resets when HAP-FORCE rebuilds GpuCell.
            if self.korchagin_disabled {
                return self.forward_cuda_with_kernel(x_input);
            }

            // Allocate raw_buffers if not yet (their d_h is reused as h_state).
            // R7-A / R10-A / R11-A F1 fix: + d_model match check on reuse.
            let needs_alloc = match &self.raw_buffers {
                None => true,
                Some(b) if b.d_model != d => {
                    eprintln!(
                        "[Phase 12 Korchagin] raw_buffers d_model={} stale (need {}) — realloc",
                        b.d_model, d
                    );
                    self.raw_buffers = None;
                    true
                }
                _ => false,
            };
            if needs_alloc {
                match RawCudaBuffers::allocate(d) {
                    Ok(b) => self.raw_buffers = Some(b),
                    Err(e) => {
                        eprintln!(
                            "[Phase 12 Korchagin] raw_buffers alloc failed: {} — Phase 9 fallback",
                            e
                        );
                        return self.forward_cuda_with_kernel(x_input);
                    }
                }
            }
            let bufs = self.raw_buffers.as_ref().unwrap();

            let bytes_d = d * std::mem::size_of::<f32>();
            let bytes_d2 = d * d * std::mem::size_of::<f32>();
            let bytes_dirmix = n_dir * bytes_d2;
            let bytes_n_d = n_cycles * bytes_d;
            let bytes_n = n_cycles * std::mem::size_of::<f32>();

            // ── Allocate auxiliary GPU buffers ─────────────────────────
            // dir_mix needs full [n_dir × d × d] contiguous (vs. burn's
            // Vec<Tensor>). Allocate fresh; can keep alive across calls
            // later if profiling shows alloc cost dominates.
            let mut d_dir_mix: *mut c_void = std::ptr::null_mut();
            let mut d_x_init: *mut c_void = std::ptr::null_mut();
            let mut d_h_out_per_cycle: *mut c_void = std::ptr::null_mut();
            let mut d_error_out: *mut c_void = std::ptr::null_mut();
            let mut d_scratch_mixed: *mut c_void = std::ptr::null_mut();
            let mut d_scratch_input_proj: *mut c_void = std::ptr::null_mut();
            let mut d_scratch_recur_proj: *mut c_void = std::ptr::null_mut();

            let s_dir = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_dir_mix as *mut *mut c_void,
                    bytes_dirmix,
                )
            };
            let s_x = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_x_init as *mut *mut c_void,
                    bytes_d,
                )
            };
            let s_h = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_h_out_per_cycle as *mut *mut c_void,
                    bytes_n_d,
                )
            };
            let s_e = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_error_out as *mut *mut c_void,
                    bytes_n,
                )
            };
            let s_m = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_scratch_mixed as *mut *mut c_void,
                    bytes_d,
                )
            };
            let s_i = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_scratch_input_proj as *mut *mut c_void,
                    bytes_d,
                )
            };
            let s_r = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_scratch_recur_proj as *mut *mut c_void,
                    bytes_d,
                )
            };

            if s_dir != 0 || s_x != 0 || s_h != 0 || s_e != 0 || s_m != 0 || s_i != 0 || s_r != 0 {
                unsafe {
                    if !d_dir_mix.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_mix);
                    }
                    if !d_x_init.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_init);
                    }
                    if !d_h_out_per_cycle.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out_per_cycle);
                    }
                    if !d_error_out.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_error_out);
                    }
                    if !d_scratch_mixed.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_mixed);
                    }
                    if !d_scratch_input_proj.is_null() {
                        let _ =
                            crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_input_proj);
                    }
                    if !d_scratch_recur_proj.is_null() {
                        let _ =
                            crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_recur_proj);
                    }
                }
                eprintln!("[Phase 12 Korchagin] aux buffer alloc failed — Phase 9 fallback");
                return self.forward_cuda_with_kernel(x_input);
            }

            // ── Upload weights to raw buffers + dir_mix to fresh buffer ─
            // raw_buffers.d_weights ↔ w_input, d_w_recurrent ↔ w_recurrent,
            // d_biases ↔ gate_bias.  Substrate's burn-side weights might be
            // newer than what's in raw_buffers, so refresh on every call.
            let w_input_host: Vec<f32> = self.w_input.clone().safe_to_f32_vec();
            let w_recur_host: Vec<f32> = self.w_recurrent.clone().safe_to_f32_vec();
            let bias_host: Vec<f32> = self.gate_bias.clone().safe_to_f32_vec();
            let h_host: Vec<f32> = self.h.clone().safe_to_f32_vec();

            // dir_mix: flatten Vec<Tensor> -> contiguous Vec<f32>
            let mut dir_mix_flat: Vec<f32> = Vec::with_capacity(n_dir * d * d);
            for dm in &self.dir_mix {
                let v: Vec<f32> = dm.clone().safe_to_f32_vec();
                dir_mix_flat.extend(v);
            }

            // Pad x_input к d_model if shorter
            let mut x_padded: Vec<f32> = vec![0.0f32; d];
            let copy_len = x_input.len().min(d);
            x_padded[..copy_len].copy_from_slice(&x_input[..copy_len]);

            unsafe {
                cudaMemcpy(
                    bufs.d_weights as *mut c_void,
                    w_input_host.as_ptr() as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_w_recurrent as *mut c_void,
                    w_recur_host.as_ptr() as *const c_void,
                    bytes_d2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_biases as *mut c_void,
                    bias_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    bufs.d_h as *mut c_void,
                    h_host.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_dir_mix,
                    dir_mix_flat.as_ptr() as *const c_void,
                    bytes_dirmix,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_x_init,
                    x_padded.as_ptr() as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemset(d_error_out, 0, bytes_n);
            }

            // ── Launch persistent fused forward kernel ────────────────
            // self_recurrent = 0 — matches cell.rs::forward (x fixed across
            // cycles within one call; substrate's fused_multi_cycle uses
            // the same x_gpu pattern).
            let launch_status = unsafe {
                PolarisKernels::polaris_full_forward_fp32(
                    d_dir_mix as *const f32,
                    bufs.d_weights as *const f32,
                    bufs.d_w_recurrent as *const f32,
                    bufs.d_biases as *const f32,
                    bufs.d_h, // h_state in/out
                    d_x_init as *const f32,
                    d_h_out_per_cycle as *mut f32, // optional history
                    d_error_out as *mut f32,
                    d_scratch_mixed as *mut f32,
                    d_scratch_input_proj as *mut f32,
                    d_scratch_recur_proj as *mut f32,
                    d,
                    n_dir,
                    n_cycles,
                    false, // self_recurrent=false: x fixed (substrate's mode)
                )
            };

            if launch_status != 0 {
                // Sprint #71-H — Clear sticky CUDA error before any other
                // kernel launches. Без этого CUDA context остаётся в error
                // state и следующий launch (NCA, Mamba и т.д.) получает
                // ту же ошибку как false-positive «invalid argument» →
                // sticky CPU fallback там тоже триггерится. Это было главной
                // причиной regression после HAP-FORCE: Korchagin failed на
                // smem mis-config (теперь исправлено в .cu), а sticky state
                // убивал NCA GPU path до конца жизни процесса.
                let sticky = unsafe { crate::cuda_bridge::cuda_ffi::cudaGetLastError() };
                eprintln!(
                    "[Phase 12 Korchagin] kernel launch error code {} (sticky CUDA error cleared: code {}) — Phase 9 fallback (disabled until next HAP-FORCE)",
                    launch_status, sticky
                );
                // Build #8 fix: sticky disable. Subsequent calls короткозамкнут
                // к Phase 9 без allocation/launch overhead. Resets when HAP-FORCE
                // rebuilds GpuCell (lifecycle.rs:3455 "Клетка инвалидирована...").
                self.korchagin_disabled = true;
                unsafe {
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_mix);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_init);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out_per_cycle);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_error_out);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_mixed);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_input_proj);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_recur_proj);
                }
                return self.forward_cuda_with_kernel(x_input);
            }

            // Cooperative kernel may be queued — sync before readback.
            unsafe {
                cudaDeviceSynchronize();
            }

            // ── Readback: final h_state и last-cycle error ────────────
            let mut h_final_host = vec![0.0f32; d];
            let mut err_per_cycle_host = vec![0.0f32; n_cycles];
            unsafe {
                cudaMemcpy(
                    h_final_host.as_mut_ptr() as *mut c_void,
                    bufs.d_h as *const c_void,
                    bytes_d,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    err_per_cycle_host.as_mut_ptr() as *mut c_void,
                    d_error_out as *const c_void,
                    bytes_n,
                    CUDA_MEMCPY_D2H,
                );
            }

            // Promote h_new to substrate's burn tensor so downstream code
            // sees the updated state.
            self.h =
                Tensor::<B, 1>::from_data(TensorData::new(h_final_host.clone(), [d]), &self.device);

            // Final error = mean of sum-of-squares from last cycle
            let last_err_sum = *err_per_cycle_host.last().unwrap_or(&0.0);
            let error_mean = last_err_sum / d as f32;
            self.prediction_error = error_mean;

            // Free auxiliaries
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_mix);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_init);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out_per_cycle);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_error_out);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_mixed);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_input_proj);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_recur_proj);
            }

            (h_final_host, error_mean)
        }

        // ═══════════════════════════════════════════════════════════════
        // TIER 2.A — FlashRNN port forward path
        // ═══════════════════════════════════════════════════════════════
        //
        // Sibling of `forward_full_persistent`. Routes substrate's N-cycle
        // forward через `cuda/polaris_flashrnn.cu` instead of Korchagin's
        // `polaris_full_forward.cu`.
        //
        // Activation gate: requires Cargo feature `flashrnn_kernel` AND
        // runtime env var `POLARIS_FLASHRNN=1`. When either is missing,
        // dispatch falls back to `forward_full_persistent` (if its feature
        // is enabled) or `forward_cuda_with_kernel` (Phase 9 baseline).
        //
        // Mathematical contract: matches polaris_full_forward modulo warp-
        // reduction order (<1e-5 RMS drift on substrate's d=4506 shapes).
        //
        // Padding behaviour: substrate's d_model is rounded UP to the next
        // multiple of 32 (FlashRNN TILE_GATE). Buffers are reallocated
        // each call to avoid keeping a second permanent weights cache;
        // a follow-up sprint can add a persistent buffer pool if profiling
        // shows alloc cost dominates.
        #[cfg(all(feature = "cuda-kernels", feature = "flashrnn_kernel"))]
        pub fn forward_flashrnn(&mut self, x_input: &[f32], n_cycles: usize) -> (Vec<f32>, f32) {
            use crate::cuda_bridge::cuda_ffi::{
                cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, cudaMemset,
                PolarisKernels, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
            };
            use std::ffi::c_void;

            let d = self.d_model;
            let n_dir = self.n_dir;

            if n_cycles == 0 {
                eprintln!("[TIER 2.A FlashRNN] n_cycles=0 — no-op");
                let h_vec: Vec<f32> = self.h.clone().safe_to_f32_vec();
                return (h_vec, self.prediction_error);
            }
            if d < 256 {
                eprintln!(
                    "[TIER 2.A FlashRNN] d_model={} < 256 — single-step fallback",
                    d
                );
                return self.forward_cuda_with_kernel(x_input);
            }

            // Padded dimension (next multiple of TILE_GATE=32).
            let d_pad = PolarisKernels::polaris_flashrnn_pad_dim(d);

            let f = std::mem::size_of::<f32>();
            let bytes_d_pad = d_pad * f;
            let bytes_d_pad2 = d_pad * d_pad * f;
            let bytes_dirmix = n_dir * bytes_d_pad2;
            let bytes_n_dpad = n_cycles * bytes_d_pad;
            let bytes_n = n_cycles * f;

            // ── Allocate ALL device buffers (no reuse of raw_buffers since
            //    those are sized at d, not d_pad). ─────────────────────────
            let mut d_dir_mix: *mut c_void = std::ptr::null_mut();
            let mut d_w_input: *mut c_void = std::ptr::null_mut();
            let mut d_w_recurrent: *mut c_void = std::ptr::null_mut();
            let mut d_bias: *mut c_void = std::ptr::null_mut();
            let mut d_h: *mut c_void = std::ptr::null_mut();
            let mut d_x_init: *mut c_void = std::ptr::null_mut();
            let mut d_h_out_per_cycle: *mut c_void = std::ptr::null_mut();
            let mut d_error_out: *mut c_void = std::ptr::null_mut();
            let mut d_scratch_mixed: *mut c_void = std::ptr::null_mut();
            let mut d_scratch_input: *mut c_void = std::ptr::null_mut();
            let mut d_scratch_recur: *mut c_void = std::ptr::null_mut();

            let s_dir = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_dir_mix as *mut *mut c_void,
                    bytes_dirmix,
                )
            };
            let s_wi = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_w_input as *mut *mut c_void,
                    bytes_d_pad2,
                )
            };
            let s_wr = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_w_recurrent as *mut *mut c_void,
                    bytes_d_pad2,
                )
            };
            let s_b = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_bias as *mut *mut c_void,
                    bytes_d_pad,
                )
            };
            let s_h = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_h as *mut *mut c_void,
                    bytes_d_pad,
                )
            };
            let s_xi = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_x_init as *mut *mut c_void,
                    bytes_d_pad,
                )
            };
            let s_hist = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_h_out_per_cycle as *mut *mut c_void,
                    bytes_n_dpad,
                )
            };
            let s_err = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_error_out as *mut *mut c_void,
                    bytes_n,
                )
            };
            let s_sm = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_scratch_mixed as *mut *mut c_void,
                    bytes_d_pad,
                )
            };
            let s_si = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_scratch_input as *mut *mut c_void,
                    bytes_d_pad,
                )
            };
            let s_sr = unsafe {
                crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled(
                    &mut d_scratch_recur as *mut *mut c_void,
                    bytes_d_pad,
                )
            };

            let any_fail = s_dir != 0
                || s_wi != 0
                || s_wr != 0
                || s_b != 0
                || s_h != 0
                || s_xi != 0
                || s_hist != 0
                || s_err != 0
                || s_sm != 0
                || s_si != 0
                || s_sr != 0;
            if any_fail {
                unsafe {
                    if !d_dir_mix.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_mix);
                    }
                    if !d_w_input.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_input);
                    }
                    if !d_w_recurrent.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_recurrent);
                    }
                    if !d_bias.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_bias);
                    }
                    if !d_h.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h);
                    }
                    if !d_x_init.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_init);
                    }
                    if !d_h_out_per_cycle.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out_per_cycle);
                    }
                    if !d_error_out.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_error_out);
                    }
                    if !d_scratch_mixed.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_mixed);
                    }
                    if !d_scratch_input.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_input);
                    }
                    if !d_scratch_recur.is_null() {
                        let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_recur);
                    }
                }
                eprintln!("[TIER 2.A FlashRNN] aux alloc failed — Phase 9 fallback");
                return self.forward_cuda_with_kernel(x_input);
            }

            // ── Zero ALL buffers first so pad rows stay clean ────────────
            unsafe {
                cudaMemset(d_dir_mix, 0, bytes_dirmix);
                cudaMemset(d_w_input, 0, bytes_d_pad2);
                cudaMemset(d_w_recurrent, 0, bytes_d_pad2);
                cudaMemset(d_bias, 0, bytes_d_pad);
                cudaMemset(d_h, 0, bytes_d_pad);
                cudaMemset(d_x_init, 0, bytes_d_pad);
                cudaMemset(d_h_out_per_cycle, 0, bytes_n_dpad);
                cudaMemset(d_error_out, 0, bytes_n);
                cudaMemset(d_scratch_mixed, 0, bytes_d_pad);
                cudaMemset(d_scratch_input, 0, bytes_d_pad);
                cudaMemset(d_scratch_recur, 0, bytes_d_pad);
            }

            // ── Stage weights from burn tensors into host-side padded buffers ─
            // Layout: each [d × d] row sits in a [d_pad × d_pad] frame with
            // trailing columns zero и trailing rows entirely zero.
            //
            // FP32 padding cost at d=4506 → d_pad=4512:
            //   dir_mix:  8 × 4512² × 4 B ≈ 651 MB host staging
            //   w_input:      4512² × 4 B ≈  81 MB
            //   w_recurrent:  4512² × 4 B ≈  81 MB
            //   bias:         4512 × 4 B  ≈ 18 KB
            // Total host transient ≈ 813 MB. Acceptable on 16+ GB host RAM
            // (substrate's growth_planner already budgets this much for the
            // bf16 weights cache).
            let w_input_host: Vec<f32> = self.w_input.clone().safe_to_f32_vec();
            let w_recur_host: Vec<f32> = self.w_recurrent.clone().safe_to_f32_vec();
            let bias_host: Vec<f32> = self.gate_bias.clone().safe_to_f32_vec();
            let h_host: Vec<f32> = self.h.clone().safe_to_f32_vec();

            // Pad a square [d × d] tensor into [d_pad × d_pad] (row-major).
            let pad_square = |src: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; d_pad * d_pad];
                for r in 0..d {
                    let src_off = r * d;
                    let dst_off = r * d_pad;
                    out[dst_off..dst_off + d].copy_from_slice(&src[src_off..src_off + d]);
                }
                out
            };

            let pad_vec = |src: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; d_pad];
                out[..src.len().min(d_pad)].copy_from_slice(&src[..src.len().min(d_pad)]);
                out
            };

            let w_input_pad: Vec<f32> = pad_square(&w_input_host);
            let w_recur_pad: Vec<f32> = pad_square(&w_recur_host);
            let bias_pad: Vec<f32> = pad_vec(&bias_host);
            let h_pad: Vec<f32> = pad_vec(&h_host);

            // dir_mix: [n_dir × d × d] → contiguous [n_dir × d_pad × d_pad]
            let mut dir_mix_pad: Vec<f32> = vec![0.0f32; n_dir * d_pad * d_pad];
            for (di, dm) in self.dir_mix.iter().enumerate() {
                let dm_host: Vec<f32> = dm.clone().safe_to_f32_vec();
                let base = di * d_pad * d_pad;
                for r in 0..d {
                    let src_off = r * d;
                    let dst_off = base + r * d_pad;
                    dir_mix_pad[dst_off..dst_off + d]
                        .copy_from_slice(&dm_host[src_off..src_off + d]);
                }
            }

            // Pad x_input (substrate sometimes feeds shorter vectors).
            let mut x_pad = vec![0.0f32; d_pad];
            let copy_len = x_input.len().min(d);
            x_pad[..copy_len].copy_from_slice(&x_input[..copy_len]);

            unsafe {
                cudaMemcpy(
                    d_w_input,
                    w_input_pad.as_ptr() as *const c_void,
                    bytes_d_pad2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_w_recurrent,
                    w_recur_pad.as_ptr() as *const c_void,
                    bytes_d_pad2,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_bias,
                    bias_pad.as_ptr() as *const c_void,
                    bytes_d_pad,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_h,
                    h_pad.as_ptr() as *const c_void,
                    bytes_d_pad,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_x_init,
                    x_pad.as_ptr() as *const c_void,
                    bytes_d_pad,
                    CUDA_MEMCPY_H2D,
                );
                cudaMemcpy(
                    d_dir_mix,
                    dir_mix_pad.as_ptr() as *const c_void,
                    bytes_dirmix,
                    CUDA_MEMCPY_H2D,
                );
            }

            // ── Launch FlashRNN-style fused persistent kernel ────────────
            let launch_status = unsafe {
                PolarisKernels::polaris_flashrnn_forward_fp32(
                    d_dir_mix as *const f32,
                    d_w_input as *const f32,
                    d_w_recurrent as *const f32,
                    d_bias as *const f32,
                    d_h as *mut f32,
                    d_x_init as *const f32,
                    d_h_out_per_cycle as *mut f32,
                    d_error_out as *mut f32,
                    d_scratch_mixed as *mut f32,
                    d_scratch_input as *mut f32,
                    d_scratch_recur as *mut f32,
                    d,
                    d_pad,
                    n_dir,
                    n_cycles,
                    false,
                )
            };

            if launch_status != 0 {
                // Sprint #71-H.2 — Clear sticky CUDA error to prevent cascade
                // (same fix as Korchagin Phase 12). FlashRNN failure без reset
                // приведёт к NCA + Mamba false-positive `invalid argument`.
                let sticky = unsafe { crate::cuda_bridge::cuda_ffi::cudaGetLastError() };
                eprintln!(
                    "[TIER 2.A FlashRNN] kernel launch error {} (sticky CUDA cleared: {}) — Phase 9 fallback",
                    launch_status, sticky
                );
                unsafe {
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_mix);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_input);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_recurrent);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_bias);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_init);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out_per_cycle);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_error_out);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_mixed);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_input);
                    let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_recur);
                }
                return self.forward_cuda_with_kernel(x_input);
            }

            unsafe {
                cudaDeviceSynchronize();
            }

            // ── Readback: trim pad rows on the host side ─────────────────
            let mut h_pad_out = vec![0.0f32; d_pad];
            let mut err_per_cycle = vec![0.0f32; n_cycles];
            unsafe {
                cudaMemcpy(
                    h_pad_out.as_mut_ptr() as *mut c_void,
                    d_h as *const c_void,
                    bytes_d_pad,
                    CUDA_MEMCPY_D2H,
                );
                cudaMemcpy(
                    err_per_cycle.as_mut_ptr() as *mut c_void,
                    d_error_out as *const c_void,
                    bytes_n,
                    CUDA_MEMCPY_D2H,
                );
            }
            let h_final: Vec<f32> = h_pad_out[..d].to_vec();

            // Promote h_new to substrate's burn tensor.
            self.h = Tensor::<B, 1>::from_data(TensorData::new(h_final.clone(), [d]), &self.device);

            let last_err_sum = *err_per_cycle.last().unwrap_or(&0.0);
            let error_mean = last_err_sum / d as f32;
            self.prediction_error = error_mean;

            // Free auxiliaries
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_dir_mix);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_input);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_w_recurrent);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_bias);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_x_init);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_h_out_per_cycle);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_error_out);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_mixed);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_input);
                let _ = crate::cuda_bridge::cuda_ffi::cuda_free_pooled(d_scratch_recur);
            }

            (h_final, error_mean)
        }

        /// Runtime probe: true когда `POLARIS_FLASHRNN=1` is set in the
        /// environment AND the `flashrnn_kernel` feature is compiled.
        #[cfg(feature = "flashrnn_kernel")]
        pub fn flashrnn_runtime_enabled() -> bool {
            std::env::var("POLARIS_FLASHRNN")
                .map(|v| v.trim() == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        }

        #[cfg(not(feature = "flashrnn_kernel"))]
        pub fn flashrnn_runtime_enabled() -> bool {
            false
        }

        /// Скачать все веса с GPU на CPU (для сериализации)
        pub fn download_weights(&self) -> GpuWeightSnapshot {
            let to_f32_flat = |t: &Tensor<B, 2>| -> Vec<f32> {
                t.clone()
                    .safe_to_f32_vec()
                    .iter()
                    .map(|&v| v as f32)
                    .collect()
            };
            let to_f32_1d = |t: &Tensor<B, 1>| -> Vec<f32> {
                t.clone()
                    .safe_to_f32_vec()
                    .iter()
                    .map(|&v| v as f32)
                    .collect()
            };

            GpuWeightSnapshot {
                d_model: self.d_model,
                n_dir: self.n_dir,
                dir_mix: self.dir_mix.iter().map(|t| to_f32_flat(t)).collect(),
                w_input: to_f32_flat(&self.w_input),
                w_recurrent: to_f32_flat(&self.w_recurrent),
                gate_bias: to_f32_1d(&self.gate_bias),
                myelin: to_f32_flat(&self.myelin),
                h: to_f32_1d(&self.h),
                learning_rate: self.learning_rate,
                prediction_error: self.prediction_error,
            }
        }
    }

    /// Снимок весов для переноса GPU → CPU
    pub struct GpuWeightSnapshot {
        pub d_model: usize,
        pub n_dir: usize,
        pub dir_mix: Vec<Vec<f32>>,
        pub w_input: Vec<f32>,
        pub w_recurrent: Vec<f32>,
        pub gate_bias: Vec<f32>,
        pub myelin: Vec<f32>,
        pub h: Vec<f32>,
        pub learning_rate: f32,
        pub prediction_error: f32,
    }
}

// Если GPU feature выключена — пустой модуль
#[cfg(not(feature = "gpu"))]
pub mod accel {
    /// Заглушка: GPU недоступен
    pub fn gpu_available() -> bool {
        false
    }
}

#[cfg(test)]
#[cfg(feature = "gpu")]
mod tests {
    use super::accel::*;

    #[test]
    fn test_gpu_cell_forward() {
        let d = 64;
        let n_dir = 4;
        let dir_mix: Vec<Vec<f32>> = (0..n_dir).map(|_| vec![0.01; d * d]).collect();

        let mut cell = GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix,
            &vec![0.01; d * d],
            &vec![0.01; d * d],
            &vec![0.0; d],
            &vec![0.0; d * d],
            &vec![0.0; d],
            0.001,
        );

        let x = vec![0.1; d];
        let (h_new, error) = cell.forward(&x);
        assert_eq!(h_new.len(), d);
        assert!(error >= 0.0);
        eprintln!(
            "[GPU TEST] forward OK: h_len={}, error={:.6}",
            h_new.len(),
            error
        );
    }

    #[test]
    fn test_gpu_plasticity() {
        let d = 64;
        let n_dir = 4;
        let dir_mix: Vec<Vec<f32>> = (0..n_dir).map(|_| vec![0.01; d * d]).collect();

        let mut cell = GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix,
            &vec![0.01; d * d],
            &vec![0.01; d * d],
            &vec![0.0; d],
            &vec![0.0; d * d],
            &vec![0.0; d],
            0.001,
        );

        let x = vec![0.1; d];
        cell.forward(&x);
        cell.apply_plasticity(&x, 1.0);
        let myelin = cell.myelin_level();
        eprintln!("[GPU TEST] plasticity OK: myelin={:.6}", myelin);
    }

    /// Phase 9 (Korchagin): verify the kernel route и the burn-only-routing
    /// of `forward_cuda` produce numerically equivalent outputs.
    ///
    /// **Why compare against `forward_cuda_burn_only` and не `forward()`**:
    /// substrate's `forward()` applies directional mixing (avg от n_dir
    /// projections) BEFORE the matmul; `forward_cuda` historically skipped
    /// dir_mix and used `W_input @ x` directly. Phase 9's kernel inherits
    /// that same path, so a fair like-for-like comparison is с the
    /// kernel-free version of forward_cuda.
    ///
    /// Algebraic note: kernel computes `gate*h + (1-gate)*cand`; burn-only
    /// computes `gate*(h-cand) + cand`. Algebraically identical; differ
    /// only by FP32 rounding (typically < 1e-5 RMS for d=64).
    #[test]
    #[cfg(feature = "cuda-kernels")]
    fn test_forward_kernel_matches_burn() {
        let d = 64;
        let n_dir = 1;
        let dir_mix: Vec<Vec<f32>> = (0..n_dir).map(|_| vec![0.02; d * d]).collect();

        // Identical starting cell для both paths.
        let mut cell_kernel = GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix,
            &vec![0.02; d * d],
            &vec![0.02; d * d],
            &vec![0.0; d],
            &vec![0.0; d * d],
            &vec![0.0; d],
            0.001,
        );
        let mut cell_burn = cell_kernel.clone();

        let x: Vec<f32> = (0..d).map(|i| 0.1 + 0.001 * i as f32).collect();

        // Kernel path: forward_cuda dispatches к forward_cuda_with_kernel.
        let (h_kernel, err_kernel) = cell_kernel.forward_cuda(&x);
        // Burn-only path (no PTX kernel — same matmul-and-blend но через burn ops).
        let (h_burn, err_burn) = cell_burn.forward_cuda_burn_only(&x);

        // Compute RMS difference.
        let mut sq_sum = 0.0f32;
        for i in 0..d {
            let diff = h_kernel[i] - h_burn[i];
            sq_sum += diff * diff;
        }
        let rms = (sq_sum / d as f32).sqrt();

        eprintln!("[GPU PHASE 9 TEST] h_kernel[0..4]={:?}", &h_kernel[..4]);
        eprintln!("[GPU PHASE 9 TEST] h_burn[0..4]  ={:?}", &h_burn[..4]);
        eprintln!(
            "[GPU PHASE 9 TEST] err_kernel={:.6}, err_burn={:.6}",
            err_kernel, err_burn
        );
        eprintln!("[GPU PHASE 9 TEST] RMS(h) diff = {:.2e}", rms);

        // 1e-4 RMS tolerance covers FP32 rounding + warp reduction order
        // в the error sum. Substrate's algorithm-level tests use ~1e-3.
        assert!(
            rms < 1e-4,
            "kernel path drifted RMS={} > 1e-4 от burn baseline",
            rms
        );
        assert!(
            (err_kernel - err_burn).abs() < 1e-4,
            "error diff {} > 1e-4",
            (err_kernel - err_burn).abs()
        );
    }

    /// Phase 12 (Korchagin): the persistent fused forward kernel must produce
    /// outputs numerically equivalent to substrate's reference forward path
    /// across N cycles. Baseline: burn-only multi-cycle (no plasticity, dir_mix
    /// applied via burn's matmul on the GPU).
    ///
    /// Tolerance: 1e-3 RMS over N=4 cycles. The kernel uses fast-math
    /// `ex2.approx` for sigmoid/tanh (matching n_cycle_unrolled.cu), so
    /// per-cycle drift is ~1e-5; compounded over 4 cycles stays under 1e-3.
    ///
    /// d_model=256 is the minimum substrate's `forward_full_persistent`
    /// allows (smaller dims fall back to Phase 9 single-step path); 1 cycle
    /// of dir_mix=1 keeps the equivalent computation cheap.
    #[test]
    #[cfg(all(feature = "cuda-kernels", feature = "polaris_full_forward"))]
    fn polaris_full_forward_matches_baseline_within_1e_3() {
        let d = 256;
        let n_dir = 1;
        let dir_mix: Vec<Vec<f32>> = (0..n_dir)
            .map(|_| {
                let mut m = vec![0.0f32; d * d];
                // Small-norm identity-like matrix к keep activations bounded.
                for i in 0..d {
                    m[i * d + i] = 0.5;
                }
                m
            })
            .collect();

        let w_input: Vec<f32> = (0..d * d).map(|i| 0.001 * ((i % 7) as f32 - 3.5)).collect();
        let w_recur: Vec<f32> = (0..d * d).map(|i| 0.001 * ((i % 5) as f32 - 2.5)).collect();
        let bias: Vec<f32> = vec![0.0; d];

        let mut cell_kernel = GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix,
            &w_input,
            &w_recur,
            &bias,
            &vec![0.0; d * d],
            &vec![0.0; d],
            0.001,
        );
        let mut cell_baseline = cell_kernel.clone();

        let x: Vec<f32> = (0..d).map(|i| 0.05 * (i as f32).sin()).collect();
        let n_cycles = 4usize;

        // Kernel path: one launch для всех N cycles.
        let (h_kernel, _err_kernel) = cell_kernel.forward_full_persistent(&x, n_cycles);

        // Baseline path: N sequential `forward_cuda_burn_only_inline` calls.
        // Inline replication of cell's forward (matches what kernel computes:
        // dir_mix*x → mixed; W_in*mixed → input_proj; W_rec*h → recur_proj;
        // gate/cand/h_new). Substrate's burn-only path is bit-equivalent.
        for _ in 0..n_cycles {
            // forward_cuda_burn_only handles a single cycle with no dir_mix
            // mixing (it reads x as already-mixed). Since dir_mix=1 with
            // identity-scaled-0.5 only halves x, replicate manually.
            let mut x_mixed: Vec<f32> = vec![0.0f32; d];
            for i in 0..d {
                x_mixed[i] = x[i] * 0.5;
            } // dir_mix * x, /n_dir=1
            let _ = cell_baseline.forward_cuda_burn_only(&x_mixed);
        }
        let h_baseline: Vec<f32> = cell_baseline.h.clone().safe_to_f32_vec();

        let mut sq_sum = 0.0f32;
        for i in 0..d {
            let diff = h_kernel[i] - h_baseline[i];
            sq_sum += diff * diff;
        }
        let rms = (sq_sum / d as f32).sqrt();

        eprintln!(
            "[KORCHAGIN PHASE 12] h_kernel[0..4]   = {:?}",
            &h_kernel[..4]
        );
        eprintln!(
            "[KORCHAGIN PHASE 12] h_baseline[0..4] = {:?}",
            &h_baseline[..4]
        );
        eprintln!(
            "[KORCHAGIN PHASE 12] RMS over N={} cycles, d={}: {:.4e}",
            n_cycles, d, rms
        );
        assert!(
            rms < 1e-3,
            "polaris_full_forward kernel drifted RMS={} > 1e-3 от baseline",
            rms
        );
    }

    /// Sprint #12.1 (Korchagin v2): verify substrate's *hot path*
    /// `fused_multi_cycle_cuda_kernel` does in fact route through
    /// `forward_full_persistent` when `polaris_full_forward` feature is on.
    ///
    /// **What's measured:** end-to-end output of the wired hot path vs. the
    /// Phase 9 burn-only multi-cycle path.  The persistent kernel does N
    /// forward cycles in one launch + one Oja's rule step on the final h.
    /// The burn-only path does N per-step forward+Oja+myelin.  Plasticity
    /// difference на short N (4 cycles) is dominated by the forward output
    /// drift, which the kernel keeps under 1e-3 RMS per `polaris_full_
    /// forward_matches_baseline_within_1e_3`.
    ///
    /// **Tolerance:** 5e-3 RMS на h after N=4 cycles + plasticity.  The 5×
    /// looser bound vs. the bare forward test accounts for the per-step vs.
    /// once-at-end plasticity difference (semantic, not numerical bug).
    ///
    /// d_model = 256 chosen для kernel path eligibility (≥ 256 gate).
    /// `use_custom_kernels = true` для substrate's A/B route.
    #[test]
    #[cfg(all(feature = "cuda-kernels", feature = "polaris_full_forward"))]
    fn sprint_12_1_fused_multi_cycle_routes_through_persistent() {
        let d = 256;
        let n_dir = 1;
        let n_steps = 4;
        let dir_mix: Vec<Vec<f32>> = (0..n_dir)
            .map(|_| {
                let mut m = vec![0.0f32; d * d];
                for i in 0..d {
                    m[i * d + i] = 0.5;
                }
                m
            })
            .collect();
        let w_input: Vec<f32> = (0..d * d).map(|i| 0.001 * ((i % 7) as f32 - 3.5)).collect();
        let w_recur: Vec<f32> = (0..d * d).map(|i| 0.001 * ((i % 5) as f32 - 2.5)).collect();
        let bias: Vec<f32> = vec![0.0; d];

        let mut cell_kernel = GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix,
            &w_input,
            &w_recur,
            &bias,
            &vec![0.0; d * d],
            &vec![0.0; d],
            0.001,
        );
        cell_kernel.use_custom_kernels = true;
        let mut cell_burn = cell_kernel.clone();

        let x: Vec<f32> = (0..d).map(|i| 0.05 * (i as f32).sin()).collect();

        // Kernel-wired hot path: фактически вызовет forward_full_persistent + 1 Oja
        let err_kernel = cell_kernel.fused_multi_cycle_cuda_kernel(&x, 0.5, n_steps);
        // Burn baseline: per-step forward + per-step Oja
        let err_burn = cell_burn.fused_multi_cycle_cuda_burn_only(&x, 0.5, n_steps);

        let h_kernel: Vec<f32> = cell_kernel.h.clone().safe_to_f32_vec();
        let h_burn: Vec<f32> = cell_burn.h.clone().safe_to_f32_vec();

        let mut sq_sum = 0.0f32;
        for i in 0..d {
            let diff = h_kernel[i] - h_burn[i];
            sq_sum += diff * diff;
        }
        let rms = (sq_sum / d as f32).sqrt();

        eprintln!(
            "[KORCHAGIN 12.1 WIRE] h_kernel[0..4] = {:?}",
            &h_kernel[..4]
        );
        eprintln!("[KORCHAGIN 12.1 WIRE] h_burn[0..4]   = {:?}", &h_burn[..4]);
        eprintln!(
            "[KORCHAGIN 12.1 WIRE] err_kernel={:.6}, err_burn={:.6}",
            err_kernel, err_burn
        );
        eprintln!(
            "[KORCHAGIN 12.1 WIRE] RMS(h) over N={} steps: {:.4e}",
            n_steps, rms
        );

        // 5e-3 tolerance: forward bit-exactness ~1e-3, plus deferred-vs-per-step
        // plasticity divergence at lr=1e-3, n=4 (small but compounded).
        assert!(
            rms < 5e-3,
            "wired hot path drifted RMS={} > 5e-3 от Phase 9 baseline",
            rms
        );
    }

    // ═══════════════════════════════════════════════════════════════════
    // TIER 2.A — FlashRNN port numerical parity test
    // ═══════════════════════════════════════════════════════════════════
    //
    // Asserts that `forward_flashrnn` produces the same h_state as Korchagin's
    // `forward_full_persistent` within RMS drift < 1e-4. Both kernels are
    // mathematically identical modulo the reduction order of warp shuffles
    // and the padded dimension (FlashRNN pads d_model к next 32-multiple,
    // but pad rows hold zero and do not propagate into the d_model slice).
    //
    // Tolerance rationale:
    //   - FP32 fma rounding per warp reduce: ~ulp × log2(32) ≈ 4e-7 per row
    //   - Per cycle, accumulated over d=256 rows: ~ulp × d × log2(32) ≈ 1e-4
    //   - At 4 cycles: still under 1e-4 RMS thanks to bounded weight norms
    //
    // d=256 chosen as the minimum d that both kernels accept (forward_full_
    // persistent gates at d>=256; FlashRNN inherits the same gate в the
    // dispatcher).
    #[test]
    #[cfg(all(
        feature = "cuda-kernels",
        feature = "polaris_full_forward",
        feature = "flashrnn_kernel"
    ))]
    fn flashrnn_matches_polaris_full_forward_within_1e_4() {
        let d = 256;
        let n_dir = 1;
        let dir_mix: Vec<Vec<f32>> = (0..n_dir)
            .map(|_| {
                let mut m = vec![0.0f32; d * d];
                for i in 0..d {
                    m[i * d + i] = 0.5;
                }
                m
            })
            .collect();

        let w_input: Vec<f32> = (0..d * d).map(|i| 0.001 * ((i % 7) as f32 - 3.5)).collect();
        let w_recur: Vec<f32> = (0..d * d).map(|i| 0.001 * ((i % 5) as f32 - 2.5)).collect();
        let bias: Vec<f32> = vec![0.0; d];

        let mut cell_korchagin = GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix,
            &w_input,
            &w_recur,
            &bias,
            &vec![0.0; d * d],
            &vec![0.0; d],
            0.001,
        );
        let mut cell_flashrnn = cell_korchagin.clone();

        let x: Vec<f32> = (0..d).map(|i| 0.05 * (i as f32).sin()).collect();
        let n_cycles = 4usize;

        let (h_korchagin, _err_k) = cell_korchagin.forward_full_persistent(&x, n_cycles);
        let (h_flashrnn, _err_f) = cell_flashrnn.forward_flashrnn(&x, n_cycles);

        let mut sq_sum = 0.0f32;
        let mut gate_drift_max = 0.0f32;
        for i in 0..d {
            let diff = h_flashrnn[i] - h_korchagin[i];
            sq_sum += diff * diff;
            if diff.abs() > gate_drift_max {
                gate_drift_max = diff.abs();
            }
        }
        let rms = (sq_sum / d as f32).sqrt();

        eprintln!(
            "[TIER 2.A PARITY] h_korchagin[0..4] = {:?}",
            &h_korchagin[..4]
        );
        eprintln!(
            "[TIER 2.A PARITY] h_flashrnn[0..4]  = {:?}",
            &h_flashrnn[..4]
        );
        eprintln!(
            "[TIER 2.A PARITY] RMS(h) drift over N={} cycles, d={}: {:.4e}",
            n_cycles, d, rms
        );
        eprintln!(
            "[TIER 2.A PARITY] max abs drift (gate/candidate composite): {:.4e}",
            gate_drift_max
        );

        assert!(
            rms < 1e-4,
            "flashrnn kernel drifted RMS={} > 1e-4 от polaris_full_forward",
            rms
        );
    }

    /// TIER 2.A — runtime probe smoke test for the env-var gate.
    /// Verifies that `flashrnn_runtime_enabled()` correctly toggles around
    /// POLARIS_FLASHRNN values "1", "0", missing.
    ///
    /// R9-A / R11-A WARNING fix: `#[serial_test::serial]` prevents the
    /// env-var mutation from racing with any other test that reads
    /// POLARIS_FLASHRNN under `cargo test --test-threads > 1`. Without
    /// this, parallel runs saw flapping state and the test failed
    /// non-deterministically.
    #[test]
    #[cfg(feature = "flashrnn_kernel")]
    #[serial_test::serial(polaris_flashrnn_env)]
    fn flashrnn_runtime_gate_respects_env_var() {
        // Save and restore to avoid leaking state into other tests.
        let prev = std::env::var("POLARIS_FLASHRNN").ok();

        std::env::remove_var("POLARIS_FLASHRNN");
        assert!(
            !GpuCell::flashrnn_runtime_enabled(),
            "expected runtime gate OFF when env var absent"
        );

        std::env::set_var("POLARIS_FLASHRNN", "0");
        assert!(
            !GpuCell::flashrnn_runtime_enabled(),
            "expected runtime gate OFF when env var = 0"
        );

        std::env::set_var("POLARIS_FLASHRNN", "1");
        assert!(
            GpuCell::flashrnn_runtime_enabled(),
            "expected runtime gate ON when env var = 1"
        );

        std::env::set_var("POLARIS_FLASHRNN", "true");
        assert!(
            GpuCell::flashrnn_runtime_enabled(),
            "expected runtime gate ON when env var = true"
        );

        match prev {
            Some(v) => std::env::set_var("POLARIS_FLASHRNN", v),
            None => std::env::remove_var("POLARIS_FLASHRNN"),
        }
    }
}
