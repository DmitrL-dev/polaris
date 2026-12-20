//! Rust FFI bridge to CUDA micro-kernels (polaris_kernels.cu)
//!
//! Provides safe wrappers around raw CUDA kernel launchers.
//! These kernels use HPC-Ops inspired PTX fast math and warp-level primitives
//! for 2-6x speedup over standard CUDA math.

#[cfg(feature = "cuda-kernels")]
pub mod cuda_ffi {
    use std::os::raw::c_int;
    use std::ptr;

    // Opaque CUDA stream handle
    type CudaStream = *mut std::ffi::c_void;

    // ─── CUDA Runtime Memory API ─────────────────────────────────────────
    //
    // Phase 9 (Dr. Korchagin): substrate's `gpu.rs` needs raw device buffers
    // alongside burn tensors to route through hand-written PTX kernels
    // (launch_unrolled_recurrence, launch_fused_grow_step). We mirror the
    // pattern used by `conscience_projection.rs::gpu_ffi` but expose at the
    // `cuda-kernels` gate so any module compiling against kernels can sync
    // burn tensor data к/from raw `*mut f32` device buffers.
    /// `cudaMemcpyHostToDevice` constant from `driver_types.h`.
    pub const CUDA_MEMCPY_H2D: c_int = 1;
    /// `cudaMemcpyDeviceToHost` constant from `driver_types.h`.
    pub const CUDA_MEMCPY_D2H: c_int = 2;
    /// `cudaMemcpyDeviceToDevice` constant from `driver_types.h`.
    pub const CUDA_MEMCPY_D2D: c_int = 3;

    // ─── Sprint #12.1 — cudaDeviceGetAttribute enum constants ───────────
    //
    // Subset of `cudaDeviceAttr` from `driver_types.h` needed for runtime
    // tensor-core capability detection.  Used by
    // `gpu::accel::GpuCell::tensor_cores_supported()`.
    /// `cudaDevAttrComputeCapabilityMajor` = 75
    pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    /// `cudaDevAttrComputeCapabilityMinor` = 76
    pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

    extern "C" {
        /// Allocate `size` bytes on the current device. Returns 0 on success.
        pub fn cudaMalloc(dev_ptr_out: *mut *mut std::ffi::c_void, size: usize) -> c_int;
        /// Free device memory previously returned by `cudaMalloc`. Safe on null.
        pub fn cudaFree(dev_ptr: *mut std::ffi::c_void) -> c_int;
        /// Synchronous host↔device or device↔device copy. `kind` matches
        /// `cudaMemcpyKind` from `driver_types.h` (1=H2D, 2=D2H, 3=D2D).
        pub fn cudaMemcpy(
            dst: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            count: usize,
            kind: c_int,
        ) -> c_int;
        /// Initialize `count` bytes at `dev_ptr` with byte value `value`.
        pub fn cudaMemset(dev_ptr: *mut std::ffi::c_void, value: c_int, count: usize) -> c_int;
        /// Block calling host thread until all device work completes.
        pub fn cudaDeviceSynchronize() -> c_int;

        /// Sprint #71-H — Read и clear sticky CUDA error state.
        /// After ANY kernel launch failure, CUDA context retains the error
        /// и subsequent API calls return the same code until this is called.
        /// Critical when Korchagin Phase 12 fails on shmem misconfiguration —
        /// without reset, NCA's next launch reports false-positive
        /// `cudaErrorInvalidValue` and triggers sticky CPU fallback forever.
        pub fn cudaGetLastError() -> c_int;

        /// Sprint #71-H — Read sticky CUDA error WITHOUT clearing it.
        /// Useful for diagnostic before an explicit reset via cudaGetLastError.
        pub fn cudaPeekAtLastError() -> c_int;

        // ─── Sprint #12.1 PTX-rest — Async memcpy & stream sync ──────────
        /// Asynchronous host↔device or device↔device copy on `stream`.
        //
        // Korchagin's Path B (raw CUDA buffers alongside burn tensors) issues
        // *synchronous* `cudaMemcpy(burn→raw, sync)` before each kernel launch.
        // PCIe latency ~10 µs × N_copies per cycle adds up to substrate's
        // hot-path overhead.  `cudaMemcpyAsync` + `cudaStreamSynchronize`
        // lets us overlap memcpy with compute on a non-blocking stream.
        //
        // Both functions are part of the CUDA Runtime API (cudart.lib) — no
        // additional link target needed.  The async variant takes 5 args:
        // the last is the stream handle (null = default stream = synchronous).
        /// Asynchronous host↔device or device↔device copy on `stream`.
        /// Matches `cudaMemcpyAsync` signature from `cuda_runtime_api.h`.
        /// Returns 0 on submission success; data is in flight until the
        /// stream synchronises.
        pub fn cudaMemcpyAsync(
            dst: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            count: usize,
            kind: c_int,
            stream: *mut std::ffi::c_void,
        ) -> c_int;

        /// Block host until all work on `stream` completes.
        pub fn cudaStreamSynchronize(stream: *mut std::ffi::c_void) -> c_int;

        // ─── Sprint #71-G — CUDA stream lifecycle (для NCA stream isolation) ──
        //
        // Standalone FFI declarations (not gated by cuda_streams feature) so
        // NCA dispatch path может use dedicated stream isolated от cooperative
        // polaris_full_forward kernel's default-stream usage. Hypothesis:
        // SM state leak от cooperative grid kernel doesn't affect kernels
        // launched on different stream.
        //
        // cudaStreamCreate creates non-blocking stream (independent of default).
        /// Create non-blocking CUDA stream. Returns 0 on success;
        /// stream_out filled with handle.
        pub fn cudaStreamCreate(stream_out: *mut *mut std::ffi::c_void) -> c_int;

        /// Create CUDA stream with flags. Use `CUDA_STREAM_NON_BLOCKING` (0x01)
        /// для streams that should NOT serialize against the legacy default
        /// stream — required when launching long-running cooperative kernels
        /// и needing к do host→device transfers concurrently. Without the
        /// non-blocking flag the new stream still waits on default-stream
        /// work, deadlocking against persistent kernels.
        /// Sprint #89 B2: K-laws / HBM upload paths use this.
        pub fn cudaStreamCreateWithFlags(
            stream_out: *mut *mut std::ffi::c_void,
            flags: u32,
        ) -> c_int;

        /// Destroy CUDA stream. Safe on null. Returns 0 on success.
        pub fn cudaStreamDestroy(stream: *mut std::ffi::c_void) -> c_int;

        /// Sprint #12.1 Лефевр v2 — query a single device attribute (compute
        /// capability major/minor) for runtime tensor-core capability detection.
        pub fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;

        // ─── Build #7.A / Phase 7.1 — Stream-ordered allocator (cudaMallocAsync) ──
        //
        // Research finding 1.3 (NVIDIA blog): PyTorch's `expandable_segments:True`
        // эквивалент в нашем мире = `cudaMallocAsync` с default memory pool.
        // CUDA 11.2+ feature, fully supported on Ada (sm_89, RTX 4060). Returns
        // memory к stream-ordered pool — fragmentation mitigated.
        //
        // Substrate's cycle 12003 cudaMalloc(81MB) → status 900 failure: likely
        // classical fragmentation после growing/shrinking d_model. Async path
        // with default mempool uses virtual memory mapping — fragmentation eliminated
        // as failure mode для same-stream lifetimes.
        //
        // Signature: cudaMallocAsync(void**, size_t, cudaStream_t)
        // null stream = legacy default stream = synchronous behaviour против host
        // но stream-ordered allocator semantics preserved.
        //
        /// Allocate `size` bytes asynchronously on `stream` using default memory
        /// pool. Returns 0 on submission success. CUDA 11.2+ required.
        pub fn cudaMallocAsync(
            dev_ptr_out: *mut *mut std::ffi::c_void,
            size: usize,
            stream: *mut std::ffi::c_void,
        ) -> c_int;

        /// Free device memory async — returns to stream-ordered pool. Use
        /// matching `stream` as the allocating call (or null for default).
        pub fn cudaFreeAsync(
            dev_ptr: *mut std::ffi::c_void,
            stream: *mut std::ffi::c_void,
        ) -> c_int;
    }

    // ─── Sprint #71-A — Pinned host memory FFI ─────────────────────────────
    //
    // Pinned (page-locked) host memory enables truly asynchronous H2D/D2H
    // transfers via cudaMemcpyAsync. Without pinning, the CUDA driver must
    // stage pageable host data through an internal pinned buffer — which
    // silently makes "async" memcpy actually synchronous on the host side.
    // This is the substrate's `sync_cpu_to_gpu = 987 ms` ceiling root cause
    // identified by Institute II Agent #7 and Institute III Agent #8 audit.
    //
    // Three primitives exposed:
    //   * cudaHostAlloc / cudaFreeHost — alloc/free dedicated pinned region
    //   * cudaHostRegister / cudaHostUnregister — pin existing memory range
    //
    // The Register/Unregister pair is preferred for buffers substrate already
    // owns (ndarray-backed tensors); HostAlloc is used for fresh staging
    // buffers managed end-to-end by the pinning module (cuda_pinned.rs).

    /// `cudaHostAllocDefault = 0` — plain pinned allocation, no extra flags.
    pub const CUDA_HOST_ALLOC_DEFAULT: u32 = 0;
    /// `cudaHostAllocPortable = 1` — pinned region usable by all CUDA contexts.
    pub const CUDA_HOST_ALLOC_PORTABLE: u32 = 1;
    /// `cudaHostAllocMapped = 2` — also map into device address space
    /// (enables zero-copy device access via `cudaHostGetDevicePointer`).
    pub const CUDA_HOST_ALLOC_MAPPED: u32 = 2;
    /// `cudaHostAllocWriteCombined = 4` — write-combined memory; faster for
    /// host-write/device-read but slower for host-read. Substrate's SWR
    /// staging buffer is write-only on the host side → good fit if profiling
    /// confirms.
    pub const CUDA_HOST_ALLOC_WRITE_COMBINED: u32 = 4;

    /// `cudaStreamNonBlocking = 1` — stream does NOT implicitly synchronize
    /// with the legacy default stream. Required for streams used alongside
    /// persistent cooperative kernels так host transfers can run concurrently.
    /// Sprint #89 B2: K-laws/HBM upload streams use this flag.
    pub const CUDA_STREAM_NON_BLOCKING: u32 = 1;

    /// `cudaHostRegisterDefault = 0` — plain registration of an existing range.
    pub const CUDA_HOST_REGISTER_DEFAULT: u32 = 0;
    /// `cudaHostRegisterPortable = 1` — registered region usable by all contexts.
    pub const CUDA_HOST_REGISTER_PORTABLE: u32 = 1;
    /// `cudaHostRegisterMapped = 2` — also map into device address space.
    pub const CUDA_HOST_REGISTER_MAPPED: u32 = 2;

    extern "C" {
        /// Allocate `size` bytes of page-locked host memory. Returns 0 on success.
        /// Pair with `cudaFreeHost` to release. Use `CUDA_HOST_ALLOC_DEFAULT` for
        /// the vanilla path; OR-in other `CUDA_HOST_ALLOC_*` flags to enable
        /// additional behaviour.
        pub fn cudaHostAlloc(
            host_ptr_out: *mut *mut std::ffi::c_void,
            size: usize,
            flags: u32,
        ) -> c_int;

        /// Free page-locked host memory previously returned by `cudaHostAlloc`.
        /// Safe on null.
        pub fn cudaFreeHost(host_ptr: *mut std::ffi::c_void) -> c_int;

        /// Pin an existing host memory range so it can participate in async
        /// memcpy without per-transfer staging. Pair with `cudaHostUnregister`
        /// before freeing the underlying memory. Use `CUDA_HOST_REGISTER_*`
        /// flags.
        pub fn cudaHostRegister(host_ptr: *mut std::ffi::c_void, size: usize, flags: u32) -> c_int;

        /// Unpin a host memory range previously pinned via `cudaHostRegister`.
        /// Safe on null.
        pub fn cudaHostUnregister(host_ptr: *mut std::ffi::c_void) -> c_int;
    }

    // ─── Build #7.A helper functions (Rust-side abstraction) ────────────────
    //
    // `cuda_malloc_pooled`: drop-in replacement для cudaMalloc that routes
    // через cudaMallocAsync с null stream (legacy default). Returns same
    // status code as legacy cudaMalloc для compatibility с existing error
    // handling. Fallback к legacy cudaMalloc if Async returns error code
    // indicating feature not supported (cudaErrorNotSupported = 801).

    /// CUDA error code: feature not supported on this device/driver combo.
    pub const CUDA_ERROR_NOT_SUPPORTED: c_int = 801;

    /// Drop-in cudaMalloc replacement via cudaMallocAsync default pool.
    ///
    /// Substrate's cycle 12003 fragmentation issue: classical cudaMalloc
    /// fails after substrate's d_model resize churn. cudaMallocAsync с
    /// default pool reuses freed pages internally — mitigates fragmentation.
    ///
    /// Returns cuda status code (0 = success, non-zero = error).
    /// **Safe to call** даже без active CUDA context (Async itself initializes).
    ///
    /// # Safety
    /// `dev_ptr_out` must be valid `*mut *mut c_void`. Caller must pair с
    /// matching `cuda_free_pooled` to avoid leaks.
    pub unsafe fn cuda_malloc_pooled(
        dev_ptr_out: *mut *mut std::ffi::c_void,
        size: usize,
    ) -> c_int {
        // Use null stream (legacy default) for sync-like semantics + stream-ordered
        // allocator benefits. Default mempool is auto-created by driver.
        let s = cudaMallocAsync(dev_ptr_out, size, std::ptr::null_mut());
        if s == CUDA_ERROR_NOT_SUPPORTED {
            // Defensive fallback for ancient drivers (substrate runs CUDA 12+
            // on RTX 4060, this branch не fire в production).
            return cudaMalloc(dev_ptr_out, size);
        }
        s
    }

    /// Pair with `cuda_malloc_pooled`. Returns memory к default pool.
    ///
    /// # Safety
    /// `dev_ptr` must be null OR a pointer previously returned from
    /// `cuda_malloc_pooled` (or `cudaMallocAsync` с null stream).
    pub unsafe fn cuda_free_pooled(dev_ptr: *mut std::ffi::c_void) -> c_int {
        if dev_ptr.is_null() {
            return 0;
        }
        let s = cudaFreeAsync(dev_ptr, std::ptr::null_mut());
        if s == CUDA_ERROR_NOT_SUPPORTED {
            return cudaFree(dev_ptr);
        }
        s
    }

    // ─── Sprint #71-A — Pinned host memory helpers ──────────────────────────
    //
    // Module-level helpers mirroring `cuda_malloc_pooled` / `cuda_free_pooled`
    // style for pinned (page-locked) host memory. Substrate's pinning module
    // (cuda_pinned.rs) builds RAII abstractions on top of these.

    /// Allocate `size` bytes of pinned (page-locked) host memory.
    /// Drop-in helper around `cudaHostAlloc` с DEFAULT flags. Pair with
    /// `cuda_free_host_pinned` to release.
    ///
    /// Returns 0 on success; non-zero `cudaError_t` on failure.
    ///
    /// # Safety
    /// `host_ptr_out` must be valid `*mut *mut c_void`. On success the
    /// returned pointer holds page-locked memory — caller must NOT pass it
    /// to `cudaFree` (use `cuda_free_host_pinned`) or to host `free()`.
    pub unsafe fn cuda_host_alloc_pinned(
        host_ptr_out: *mut *mut std::ffi::c_void,
        size: usize,
    ) -> c_int {
        cudaHostAlloc(host_ptr_out, size, CUDA_HOST_ALLOC_DEFAULT)
    }

    /// Free pinned host memory. Pair с `cuda_host_alloc_pinned`.
    /// Safe on null.
    ///
    /// # Safety
    /// `host_ptr` must be null OR a pointer previously returned from
    /// `cuda_host_alloc_pinned` (or `cudaHostAlloc`).
    pub unsafe fn cuda_free_host_pinned(host_ptr: *mut std::ffi::c_void) -> c_int {
        if host_ptr.is_null() {
            return 0;
        }
        cudaFreeHost(host_ptr)
    }

    /// Pin an existing host memory range so it can participate в truly async
    /// memcpy without per-transfer staging through internal pinned buffer.
    /// Pair с `cuda_host_unregister_range` before freeing the underlying
    /// memory.
    ///
    /// Returns 0 on success; non-zero `cudaError_t` on failure.
    ///
    /// # Safety
    /// `host_ptr` must point to valid host memory of at least `size` bytes.
    /// The memory must remain valid AND alive until `cuda_host_unregister_range`
    /// is called. Freeing pinned-but-not-unregistered memory is UB.
    pub unsafe fn cuda_host_register_range(host_ptr: *mut std::ffi::c_void, size: usize) -> c_int {
        cudaHostRegister(host_ptr, size, CUDA_HOST_REGISTER_DEFAULT)
    }

    /// Unpin a host memory range previously pinned via
    /// `cuda_host_register_range`. Safe on null.
    ///
    /// # Safety
    /// `host_ptr` must be null OR a pointer previously passed to
    /// `cuda_host_register_range` (or `cudaHostRegister`).
    pub unsafe fn cuda_host_unregister_range(host_ptr: *mut std::ffi::c_void) -> c_int {
        if host_ptr.is_null() {
            return 0;
        }
        cudaHostUnregister(host_ptr)
    }

    extern "C" {
        fn launch_gated_activation(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            gate: *mut f32,
            candidate: *mut f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_gated_update(
            gate: *const f32,
            h_prev: *const f32,
            candidate: *const f32,
            h_new: *mut f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_grad_norm_sq(
            grad: *const f32,
            norm_sq: *mut f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_grad_clip(
            grad: *mut f32,
            clip_norm: f32,
            actual_norm: f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_prediction_error(
            h_new: *const f32,
            h_prev: *const f32,
            error_sum: *mut f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_masked_weight_update(
            weights: *mut f32,
            delta: *const f32,
            myelin: *const f32,
            lr: f32,
            size: c_int,
            stream: CudaStream,
        );

        // ─── HPC-Ops Phase 1: Fused Kernels ─────────────────────────────
        fn launch_fused_gate_and_update(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_fused_forward_error(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            gate_out: *mut f32,
            candidate_out: *mut f32,
            error_sum: *mut f32,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_warp_reduce_sum(
            input: *const f32,
            output: *mut f32,
            n: c_int,
            stream: CudaStream,
        );

        // ─── Sprint #257 Phase 4.1: Conscience Projector ──────────────────
        fn launch_conscience_projector_eval(
            matrices: *const f32, // [num_kons × d × d]
            state: *const f32,    // [d]
            ratios: *mut f32,     // [num_kons]
            d_model: c_int,
            num_kons: c_int,
            stream: CudaStream,
        );

        fn launch_conscience_newton_schulz(
            matrices: *mut f32, // [num_kons × d × d] in-place
            scratch: *mut f32,  // [num_kons × d × d] working memory
            d_model: c_int,
            num_kons: c_int,
            iterations: c_int,
            stream: CudaStream,
        );

        // ─── Phase 9 / Audit §2.1: BF16 storage + FP32 compute ─────────────
        //
        // Variant of `conscience_projector_eval` that reads projector matrices
        // out of BF16 storage (2 bytes/element).  Multiplies и accumulator stay
        // FP32 — preserves Lefebvre's 5e-5 backward-error bound at d=4506.
        // Saves 203 MiB VRAM for substrate's 5 × 4506² projector buffer.
        //
        // `matrices_bf16` pointer is opaque to Rust (BF16 has no native f16/bf16
        // type pre-stable); the buffer is allocated и filled on the CUDA side
        // via `launch_conscience_matrices_to_bf16` (one-shot upload helper).
        fn launch_conscience_projector_eval_bf16(
            matrices_bf16: *const u16, // [num_kons × d × d] BF16 raw bits
            state: *const f32,         // [d_model] FP32 (small — left FP32)
            ratios: *mut f32,          // [num_kons]
            d_model: c_int,
            num_kons: c_int,
            stream: CudaStream,
        );

        // Converts a [num_kons × d × d] FP32 projector buffer into BF16 storage.
        // Called once при upload (and on every `update_projection` mutation).
        fn launch_conscience_matrices_to_bf16(
            src_fp32: *const f32,
            dst_bf16: *mut u16,
            d_model: c_int,
            num_kons: c_int,
            stream: CudaStream,
        );

        // ─── Phase 9 / Audit §4.3: WMMA tensor-core batched-GEMM path ─────
        //
        // Engaged when substrate evaluates B ≥ 8 states per call (replay /
        // dream / DPO batches).  Reshapes the 5-projector × B-state matvec
        // as a single (num_kons × B) × d_model tensor-core GEMM in BF16
        // with FP32 accumulation.  10-15× speedup at B ≥ 32 per audit §2.1.
        //
        // Caller must ensure `d_model % 16 == 0` and `batch_size % 16 == 0`
        // (the WMMA m16n16k16 fragment shape).  Buffers `matrices_bf16` and
        // `states_bf16` are BF16 raw-bits storage.  `scratch_fp32` is a
        // working buffer of size `num_kons × batch_size × d_model` FP32.
        //
        // Returns:
        //   0 — launch succeeded;
        //   1 — batch_size < 8 (caller should fall back к the BF16 matvec);
        //   2 — d_model not multiple of 16;
        //   3 — batch_size not multiple of 16.
        fn launch_conscience_projector_eval_tc(
            matrices_bf16: *const u16, // [num_kons × d × d]
            states_bf16: *const u16,   // [B × d_model]
            states_fp32: *const f32,   // [B × d_model] (used для ‖v‖²)
            scratch_fp32: *mut f32,    // [num_kons × B × d_model]
            ratios: *mut f32,          // [num_kons × B]
            d_model: c_int,
            batch_size: c_int,
            num_kons: c_int,
            stream: CudaStream,
        ) -> c_int;

        // Converts [B × d_model] FP32 state batch к BF16.  Used in the TC path.
        fn launch_conscience_states_to_bf16(
            src_fp32: *const f32,
            dst_bf16: *mut u16,
            d_model: c_int,
            batch_size: c_int,
            stream: CudaStream,
        );

        // ─── Sprint #257 Phase 4.2: TT Decomposition (Prof. Verdú) ────────
        fn launch_tt_matvec(
            cores: *const *const f32,
            ranks: *const c_int,
            modes: *const c_int,
            input: *const f32,
            output: *mut f32,
            scratch: *mut f32,
            n_cores: c_int,
            d: c_int,
            stream: CudaStream,
        );

        fn launch_tt_orthogonalize_host_shapes(
            cores: *const *mut f32,
            ranks_host: *const c_int,
            modes_host: *const c_int,
            n_cores: c_int,
            mode: c_int,
            stream: CudaStream,
        );

        fn launch_tt_compress(
            cores_in: *const *const f32,
            cores_out: *const *mut f32,
            ranks_in_host: *const c_int,
            ranks_out_dev: *mut c_int,
            modes_host: *const c_int,
            n_cores: c_int,
            threshold: f32,
            stream: CudaStream,
        );

        // ─── Sprint #257 Phase 4.3: Sparse SPMM (Dr. Ramanujan) ───────────
        fn launch_sparse_topk_mask_build(
            weights: *const f32,
            row_offsets: *mut c_int,
            col_indices: *mut c_int,
            values: *mut f32,
            d_rows: c_int,
            d_cols: c_int,
            k: c_int,
            stream: CudaStream,
        );

        fn launch_sparse_spmv(
            row_offsets: *const c_int,
            col_indices: *const c_int,
            values: *const f32,
            x: *const f32,
            y: *mut f32,
            d_rows: c_int,
            stream: CudaStream,
        );

        fn launch_sparse_spmm(
            row_offsets: *const c_int,
            col_indices: *const c_int,
            values: *const f32,
            b: *const f32,
            c: *mut f32,
            d_rows: c_int,
            k_b: c_int,
            stream: CudaStream,
        );

        fn launch_sparse_apply_mask(
            dense_input: *const f32,
            row_offsets: *const c_int,
            col_indices: *const c_int,
            output: *mut f32,
            d_rows: c_int,
            d_cols: c_int,
            stream: CudaStream,
        );

        // ─── Sprint #257 Phase 4.4: Mamba SSM Scan (Dr. Yamamoto) ─────────
        fn launch_mamba_discretize(
            a_log: *const f32,
            dt: *const f32,
            a_bar: *mut f32,
            n: c_int,
            stream: CudaStream,
        );

        fn launch_mamba_state_update(
            h: *mut f32,
            a_bar: *const f32,
            bx: *const f32,
            d_state: c_int,
            stream: CudaStream,
        );

        fn launch_mamba_selective_scan(
            a_bar_t: *const f32,
            bx_t: *const f32,
            c_t: *const f32,
            d: *const f32,
            x: *const f32,
            h_init: *const f32,
            h_scan_buf: *mut f32,
            y: *mut f32,
            h_final: *mut f32,
            seq_len: c_int,
            d_inner: c_int,
            d_state: c_int,
            stream: CudaStream,
        );

        // ─── Sprint #257 Phase 4.5: Quantum Mamba (Dr. Lin) ───────────────
        fn launch_qm_branch_evolve_parallel(
            branches: *mut f32,
            perturbations: *const f32,
            a: *const f32,
            b: *const f32,
            x: *const f32,
            scratch: *mut f32,
            n_branches: c_int,
            d_model: c_int,
            d_state: c_int,
            stream: CudaStream,
        );

        fn launch_qm_conscience_prefilter(
            branches: *const f32,
            projection_matrices: *const f32,
            ratios: *mut f32,
            kept_mask: *mut c_int,
            n_branches: c_int,
            n_kons: c_int,
            d_model: c_int,
            threshold: f32,
            stream: CudaStream,
        );

        fn launch_qm_weighted_collapse(
            branches: *const f32,
            weights: *const f32,
            output: *mut f32,
            weight_sum_scratch: *mut f32,
            n_branches: c_int,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_qm_expand_promising(
            branches: *mut f32,
            scores: *const f32,
            source_idx_scratch: *mut c_int,
            expanded_count: *mut c_int,
            n_branches: c_int,
            min_branches: c_int,
            max_branches: c_int,
            d_model: c_int,
            perturbation_scale: f32,
            seed: u32,
            stream: CudaStream,
        );

        // ─── Sprint #257 Phase 4.6: N-cycle Unrolled (Dr. Korchagin) ──────
        fn launch_unrolled_recurrence(
            weights: *mut f32,
            w_recurrent: *mut f32,
            biases: *const f32,
            h_init: *mut f32,
            x_seq: *const f32,
            h_out_buf: *mut f32,
            error_out_buf: *mut f32,
            n_steps: c_int,
            d_model: c_int,
            lr: f32,
            hunger: f32,
            stream: CudaStream,
        );

        fn launch_persistent_h_kernel(
            weights: *const f32,
            biases: *const f32,
            h_pinned: *mut f32,
            x_pinned: *const f32,
            error_pinned: *mut f32,
            n_steps: c_int,
            d_model: c_int,
            stream: CudaStream,
        );

        fn launch_fused_grow_step(
            input_proj: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            weights: *mut f32,
            error: *mut f32,
            d_model: c_int,
            lr: f32,
            hunger: f32,
            stream: CudaStream,
        );

        // Diagnostics (Korchagin)
        fn polaris_n_cycle_max_shmem() -> c_int;
        fn polaris_n_cycle_supports_coop_launch() -> c_int;

        // ─── Sprint #257 Phase 12: Persistent Fused Forward (Korchagin) ───
        //
        // FlashRNN-style persistent grid kernel: one launch executes N
        // recurrent cycles end-to-end. Hidden state pinned in per-block
        // shared memory across iterations; weights stay в HBM. BF16 storage
        // variant halves matvec bandwidth (sm_89 BF16 path).
        //
        // Requires `cudaLaunchCooperativeKernel` support (Compute ≥ 6.0).
        // Each cycle internally uses `grid.sync()` between matvec phases
        // и activation phase.
        //
        // Returns:
        //   0 on success;
        //   1 if d_model/n_dir/n_cycles invalid;
        //   2 if cudaFuncSetAttribute failed (unable to opt-in shmem >48 KB);
        //   3 if cudaLaunchCooperativeKernel returned an error code.
        // Sprint #12.1 — gate_history / candidate_history appended at the
        // end of the parameter list. Nullable; pass `ptr::null_mut()` для
        // pre-#12.1 behaviour (no per-cycle gate/candidate writes).
        fn launch_polaris_full_forward_fp32(
            dir_mix: *const f32,
            w_input: *const f32,
            w_recurrent: *const f32,
            bias: *const f32,
            h_state: *mut f32,
            x_init: *const f32,
            h_out_per_cycle: *mut f32,
            error_out: *mut f32,
            scratch_mixed: *mut f32,
            scratch_input_proj: *mut f32,
            scratch_recur_proj: *mut f32,
            d_model: c_int,
            n_dir: c_int,
            n_cycles: c_int,
            self_recurrent: c_int,
            stream: CudaStream,
            gate_history: *mut f32,
            candidate_history: *mut f32,
        ) -> c_int;

        // BF16 storage variant (substrate's production path on Polaris-21).
        // `dir_mix_bf16`, `w_input_bf16`, `w_recurrent_bf16` are opaque
        // `*const __nv_bfloat16` blobs — caller materializes them via
        // `launch_polaris_full_fwd_fp32_to_bf16` (one-shot conversion).
        fn launch_polaris_full_forward_bf16(
            dir_mix_bf16: *const std::ffi::c_void,
            w_input_bf16: *const std::ffi::c_void,
            w_recurrent_bf16: *const std::ffi::c_void,
            bias: *const f32,
            h_state: *mut f32,
            x_init: *const f32,
            h_out_per_cycle: *mut f32,
            error_out: *mut f32,
            scratch_mixed: *mut f32,
            scratch_input_proj: *mut f32,
            scratch_recur_proj: *mut f32,
            d_model: c_int,
            n_dir: c_int,
            n_cycles: c_int,
            self_recurrent: c_int,
            stream: CudaStream,
            gate_history: *mut f32,
            candidate_history: *mut f32,
        ) -> c_int;

        // FP32 → BF16 element-wise conversion (one-shot upload helper).
        fn launch_polaris_full_fwd_fp32_to_bf16(
            src_fp32: *const f32,
            dst_bf16: *mut std::ffi::c_void,
            n: c_int,
            stream: CudaStream,
        );

        // Diagnostics
        fn polaris_full_forward_blocks_for(d_model: c_int) -> c_int;
        fn polaris_full_forward_smem_bytes_for(d_model: c_int) -> c_int;
        fn polaris_full_forward_max_active_blocks(d_model: c_int) -> c_int;
    }

    // ═══════════════════════════════════════════════════════════════════
    // TIER 2.A — FlashRNN port (NX-AI / arXiv 2412.07752)
    // ═══════════════════════════════════════════════════════════════════
    //
    // FlashRNN-inspired tiled fused recurrent forward kernel. Sibling of
    // `polaris_full_forward`. Activation gated by Cargo feature
    // `flashrnn_kernel` AND env var POLARIS_FLASHRNN=1.
    //
    // Layout discipline ported from FlashRNN:
    //   - Per-warp gate-row tile (TILE_GATE = 32) handled by one warp.
    //   - d_model padded UP to the next multiple of TILE_GATE before launch;
    //     pad rows hold zero in all buffers and are trimmed after readback.
    //   - Single cooperative launch persists across N cycles.
    //   - dir_mix collapsed into the same warp-row sweep as w_input matvec.
    //
    // Returns:
    //   0  success
    //   1  invalid args (d_model<=0, n_dir<=0, n_cycles<=0, d_pad<d_model,
    //                   d_pad % TILE_GATE != 0)
    //   2  cudaFuncSetAttribute failed (opt-in dynamic shmem)
    //   3  cudaLaunchCooperativeKernel failed
    extern "C" {
        fn launch_polaris_flashrnn_forward_fp32(
            dir_mix: *const f32,
            w_input: *const f32,
            w_recurrent: *const f32,
            bias: *const f32,
            h_state: *mut f32,
            x_init: *const f32,
            h_out_per_cycle: *mut f32,
            error_out: *mut f32,
            scratch_mixed: *mut f32,
            scratch_input_proj: *mut f32,
            scratch_recur_proj: *mut f32,
            d_model: c_int,
            d_pad: c_int,
            n_dir: c_int,
            n_cycles: c_int,
            self_recurrent: c_int,
            stream: CudaStream,
            gate_history: *mut f32,
            candidate_history: *mut f32,
        ) -> c_int;

        // Diagnostics
        fn polaris_flashrnn_pad_dim(d_model: c_int) -> c_int;
        fn polaris_flashrnn_blocks_for(d_pad: c_int) -> c_int;
        fn polaris_flashrnn_smem_bytes_for(d_pad: c_int) -> c_int;
    }

    /// Safe wrapper for CUDA kernel operations
    pub struct PolarisKernels;

    impl PolarisKernels {
        /// Compute gate = sigmoid(input+recurrent+bias) and candidate = tanh(input)
        /// All pointers must be device (GPU) memory.
        pub unsafe fn gated_activation(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            gate: *mut f32,
            candidate: *mut f32,
            d_model: usize,
        ) {
            launch_gated_activation(
                input_proj,
                recurrent_proj,
                bias,
                gate,
                candidate,
                d_model as c_int,
                ptr::null_mut(), // default stream
            );
        }

        /// Compute h_new = gate * h_prev + (1-gate) * candidate
        pub unsafe fn gated_update(
            gate: *const f32,
            h_prev: *const f32,
            candidate: *const f32,
            h_new: *mut f32,
            d_model: usize,
        ) {
            launch_gated_update(
                gate,
                h_prev,
                candidate,
                h_new,
                d_model as c_int,
                ptr::null_mut(),
            );
        }

        /// Compute squared gradient norm using warp-level reduction
        pub unsafe fn grad_norm_squared(grad: *const f32, norm_sq: *mut f32, d_model: usize) {
            launch_grad_norm_sq(grad, norm_sq, d_model as c_int, ptr::null_mut());
        }

        /// Clip gradient in-place if norm exceeds threshold
        pub unsafe fn grad_clip(grad: *mut f32, clip_norm: f32, actual_norm: f32, d_model: usize) {
            launch_grad_clip(
                grad,
                clip_norm,
                actual_norm,
                d_model as c_int,
                ptr::null_mut(),
            );
        }

        /// Compute prediction error = sum((h_new - h_prev)^2)
        pub unsafe fn prediction_error(
            h_new: *const f32,
            h_prev: *const f32,
            error_sum: *mut f32,
            d_model: usize,
        ) {
            launch_prediction_error(h_new, h_prev, error_sum, d_model as c_int, ptr::null_mut());
        }

        /// Update weights with myelin masking: w += delta * lr * (myelin < 0.5)
        pub unsafe fn masked_weight_update(
            weights: *mut f32,
            delta: *const f32,
            myelin: *const f32,
            lr: f32,
            size: usize,
        ) {
            launch_masked_weight_update(weights, delta, myelin, lr, size as c_int, ptr::null_mut());
        }

        // ─── Sprint #12.1 PTX-rest — Safe wrappers for async memcpy ──────
        //
        // The bare extern functions live в the runtime-API block above.
        // These wrappers normalise the `(dst, src, count, kind, stream)`
        // signature so call sites can stay in safe-Rust style apart from
        // the unavoidable `unsafe` for the FFI hop.
        //
        // `kind` accepts the `CUDA_MEMCPY_*` constants from this module.
        // `stream` may be null to mean "default stream" (synchronous).
        /// Submit an async memcpy on the given stream. Data is in flight
        /// until the stream synchronises. Returns 0 on submission success.
        pub unsafe fn memcpy_async(
            dst: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            count: usize,
            kind: c_int,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            cudaMemcpyAsync(dst, src, count, kind, stream) as i32
        }

        /// Block host until all work on `stream` completes. Returns 0 on
        /// success. Null `stream` is the default stream (no-op-ish, but
        /// still legal CUDA — synchronises the default stream).
        ///
        /// This is the direct-Runtime version (no `cuda_streams` feature
        /// requirement). The `cuda_streams`-gated `stream_synchronize`
        /// remains available unchanged for consumers already on that path.
        pub unsafe fn stream_synchronize_direct(stream: *mut std::ffi::c_void) -> i32 {
            cudaStreamSynchronize(stream) as i32
        }

        // ─── HPC-Ops Fused Operations ────────────────────────────────────

        /// Fused gate + update: 2 launches → 1
        pub unsafe fn fused_gate_and_update(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            d_model: usize,
        ) {
            launch_fused_gate_and_update(
                input_proj,
                recurrent_proj,
                bias,
                h_prev,
                h_new,
                d_model as c_int,
                ptr::null_mut(),
            );
        }

        /// Fused forward + error: 3 launches → 1
        /// gate_out/candidate_out can be null if BPTT snapshots not needed
        pub unsafe fn fused_forward_error(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            gate_out: *mut f32,
            candidate_out: *mut f32,
            error_sum: *mut f32,
            d_model: usize,
        ) {
            launch_fused_forward_error(
                input_proj,
                recurrent_proj,
                bias,
                h_prev,
                h_new,
                gate_out,
                candidate_out,
                error_sum,
                d_model as c_int,
                ptr::null_mut(),
            );
        }

        /// Sprint #12.1 (Заречный v2) — stream-aware variant of
        /// `fused_forward_error`. Routes the kernel launch through `stream`
        /// (typically substrate's own non-blocking stream owned by
        /// `ReusableCycleGraph`). Pass `ptr::null_mut()` to behave identically
        /// к `fused_forward_error` (default stream).
        ///
        /// During CUDA Graphs capture, callers must pass a *non-null* stream
        /// captured from `ReusableCycleGraph::stream()`. The recorded launch
        /// then ends up in the graph instead of the legacy default stream.
        pub unsafe fn fused_forward_error_on_stream(
            input_proj: *const f32,
            recurrent_proj: *const f32,
            bias: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            gate_out: *mut f32,
            candidate_out: *mut f32,
            error_sum: *mut f32,
            d_model: usize,
            stream: *mut std::ffi::c_void,
        ) {
            launch_fused_forward_error(
                input_proj,
                recurrent_proj,
                bias,
                h_prev,
                h_new,
                gate_out,
                candidate_out,
                error_sum,
                d_model as c_int,
                stream,
            );
        }

        /// Phase 9 (Korchagin): N-step unrolled recurrence cooperative kernel.
        ///
        /// Runs `n_steps` of forward + Oja's-rule plasticity with `grid.sync()`
        /// between steps. Single device-wide sync at the end (caller is
        /// responsible for `cudaDeviceSynchronize` if it needs к read back
        /// before the next CUDA call).
        ///
        /// All pointers must be device-resident. `weights` is updated
        /// in-place (plasticity). `error_out_buf` collects `Σ (h - h_prev)²`
        /// per step (caller divides by d_model к get the mean).
        ///
        /// **Каллер's contract:** `x_seq` is `n_steps × d_model` floats
        /// row-major; each step reads its own slice.
        pub unsafe fn unrolled_recurrence(
            weights: *mut f32,
            w_recurrent: *mut f32,
            biases: *const f32,
            h_init: *mut f32,
            x_seq: *const f32,
            h_out_buf: *mut f32,
            error_out_buf: *mut f32,
            n_steps: usize,
            d_model: usize,
            lr: f32,
            hunger: f32,
        ) {
            launch_unrolled_recurrence(
                weights,
                w_recurrent,
                biases,
                h_init,
                x_seq,
                h_out_buf,
                error_out_buf,
                n_steps as c_int,
                d_model as c_int,
                lr,
                hunger,
                ptr::null_mut(),
            );
        }

        /// Phase 9 (Korchagin): single-step fused forward + plasticity kernel.
        ///
        /// Sub-bullet к `unrolled_recurrence`: when N=1 and you want
        /// substrate's online cycle to take this single fused path without
        /// allocating an N-step buffer set, use this wrapper. Caller
        /// pre-computes `input_proj = W_input @ x` (cuBLAS sgemv) и feeds
        /// it here; weights are updated in-place by the kernel's fused
        /// Oja's rule.
        pub unsafe fn fused_grow_step(
            input_proj: *const f32,
            h_prev: *const f32,
            h_new: *mut f32,
            weights: *mut f32,
            error: *mut f32,
            d_model: usize,
            lr: f32,
            hunger: f32,
        ) {
            launch_fused_grow_step(
                input_proj,
                h_prev,
                h_new,
                weights,
                error,
                d_model as c_int,
                lr,
                hunger,
                ptr::null_mut(),
            );
        }

        /// Warp-level parallel reduction sum: N floats → 1 scalar
        pub unsafe fn warp_reduce_sum(input: *const f32, output: *mut f32, n: usize) {
            launch_warp_reduce_sum(input, output, n as c_int, ptr::null_mut());
        }

        // ─── Sprint #257 Phase 4.1: Conscience Projector ──────────────────

        /// Batched evaluation of 5 Konov projection admissibility ratios.
        /// `matrices` is `[num_kons * d_model * d_model]` row-major flat array
        /// of projection matrices P_i. `state` is the `[d_model]` action vector.
        /// `ratios` outputs `[num_kons]` admissibility ratios `‖P_i·v‖ / ‖v‖`.
        ///
        /// All pointers must be device (GPU) memory. Result clamped к `[0, 1]`.
        ///
        /// Expected speedup vs CPU ndarray: 20-50× at d_model=4506.
        pub unsafe fn conscience_projector_eval(
            matrices: *const f32,
            state: *const f32,
            ratios: *mut f32,
            d_model: usize,
            num_kons: usize,
        ) {
            launch_conscience_projector_eval(
                matrices,
                state,
                ratios,
                d_model as c_int,
                num_kons as c_int,
                ptr::null_mut(),
            );
        }

        /// Newton-Schulz idempotence maintenance: P_{n+1} = 1.5*P - 0.5*P³.
        /// `matrices` updated in-place; `scratch` needs same size as matrices.
        /// `iterations` typically 2 (sufficient for 0.05 learning rate drift).
        ///
        /// NOT a hot-path kernel — heavy O(d³ * num_kons * 2 * iterations).
        /// Call periodically (every 1000+ cycles) for projection refinement.
        pub unsafe fn conscience_newton_schulz(
            matrices: *mut f32,
            scratch: *mut f32,
            d_model: usize,
            num_kons: usize,
            iterations: usize,
        ) {
            launch_conscience_newton_schulz(
                matrices,
                scratch,
                d_model as c_int,
                num_kons as c_int,
                iterations as c_int,
                ptr::null_mut(),
            );
        }

        // ─── Phase 9 / Audit §2.1: BF16 storage variant ──────────────────
        //
        // Substrate's hot conscience path (N=1 online inference) executes
        // this variant after the one-shot BF16 conversion of her projector
        // matrices.  Numerical contract: backward error ≤ 5e-5 ‖v‖² at
        // d_model = 4506 (Lefebvre §2.1); 2× VRAM savings on the 5 × d²
        // matrix buffer (405 → 202 MiB at substrate's current size).
        //
        // The BF16 storage is opaque to Rust — `matrices_bf16` is treated
        // as `*const u16` (the raw BF16 bit pattern).  Substrate allocates
        // the device buffer via `cudaMalloc` of `num_kons * d² * 2` bytes
        // and fills it once via `conscience_matrices_to_bf16`.  Subsequent
        // calls reuse the buffer until the next `update_projection` cycle.

        /// Evaluate 5 admissibility ratios with BF16 projector storage.
        /// `matrices_bf16` must point к a GPU buffer of `num_kons × d² × 2`
        /// bytes filled by `conscience_matrices_to_bf16`.  `state` remains
        /// FP32 (small footprint, used as the read-once vector).
        pub unsafe fn conscience_projector_eval_bf16(
            matrices_bf16: *const u16,
            state: *const f32,
            ratios: *mut f32,
            d_model: usize,
            num_kons: usize,
        ) {
            launch_conscience_projector_eval_bf16(
                matrices_bf16,
                state,
                ratios,
                d_model as c_int,
                num_kons as c_int,
                ptr::null_mut(),
            );
        }

        /// One-shot conversion of the FP32 projector matrices buffer to BF16
        /// storage.  Call once on upload и after each `update_projection`
        /// (the Hermitian-projector mutation cadence in substrate's loop).
        pub unsafe fn conscience_matrices_to_bf16(
            src_fp32: *const f32,
            dst_bf16: *mut u16,
            d_model: usize,
            num_kons: usize,
        ) {
            launch_conscience_matrices_to_bf16(
                src_fp32,
                dst_bf16,
                d_model as c_int,
                num_kons as c_int,
                ptr::null_mut(),
            );
        }

        // ─── Phase 9 / Audit §4.3: WMMA tensor-core batched path ─────────
        //
        // Replay/dream/DPO batches with B ≥ 8 (and ideally B ≥ 32) get the
        // tensor-core treatment: a single batched GEMM produces all
        // (num_kons × B) projected vectors, then a single reduction kernel
        // turns them into ratios.  Caller is responsible for batch-buffer
        // padding к multiples of 16 в both `d_model` and `batch_size`.
        //
        // Returns an error code:
        //   0 — success;
        //   1 — batch_size < 8 (use the BF16 matvec instead);
        //   2 — d_model % 16 != 0;
        //   3 — batch_size % 16 != 0.

        /// Tensor-core batched conscience evaluation.
        ///
        /// Inputs are all device pointers; `scratch_fp32` is a GPU-side
        /// working buffer of size `num_kons × batch_size × d_model`.
        /// `ratios` receives `[num_kons × batch_size]` admissibility ratios
        /// in row-major (kon-major) order.
        ///
        /// Returns the error code from the launcher (see kernel docs).
        pub unsafe fn conscience_projector_eval_tc(
            matrices_bf16: *const u16,
            states_bf16: *const u16,
            states_fp32: *const f32,
            scratch_fp32: *mut f32,
            ratios: *mut f32,
            d_model: usize,
            batch_size: usize,
            num_kons: usize,
        ) -> i32 {
            launch_conscience_projector_eval_tc(
                matrices_bf16,
                states_bf16,
                states_fp32,
                scratch_fp32,
                ratios,
                d_model as c_int,
                batch_size as c_int,
                num_kons as c_int,
                ptr::null_mut(),
            ) as i32
        }

        /// Convert `[batch_size × d_model]` FP32 state batch → BF16.
        /// Used inside the TC pipeline to stage substrate's state vectors
        /// before the tensor-core GEMM.
        pub unsafe fn conscience_states_to_bf16(
            src_fp32: *const f32,
            dst_bf16: *mut u16,
            d_model: usize,
            batch_size: usize,
        ) {
            launch_conscience_states_to_bf16(
                src_fp32,
                dst_bf16,
                d_model as c_int,
                batch_size as c_int,
                ptr::null_mut(),
            );
        }

        // ─── Sprint #257 Phase 12: Persistent Fused Forward (Korchagin) ─

        /// FP32 reference implementation of polaris_full_forward.
        ///
        /// Executes `n_cycles` recurrent forward steps in a single CUDA
        /// kernel launch. Hidden state is pinned in shared memory per-tile-
        /// block across iterations; weights live in HBM.
        ///
        /// Pipeline per cycle:
        ///   `mixed       = (1/n_dir) Σ dir_mix[d] · x`
        ///   `input_proj  = w_input · mixed`
        ///   `recur_proj  = w_recurrent · h`
        ///   `gate        = σ(input_proj + recur_proj + bias)`
        ///   `candidate   = tanh(input_proj)`
        ///   `h_new       = gate · h + (1-gate) · candidate`
        ///   `error[t]    = Σ (h_new - h)²`
        ///
        /// All pointers must be device-resident. Caller must provide three
        /// scratch buffers of size `d_model × 4 B` for the matvec
        /// intermediates. `h_out_per_cycle` is optional (pass `null_mut`
        /// to skip the history write).
        ///
        /// `self_recurrent` controls whether x is rotated to h after the
        /// first cycle (substrate's classical mode keeps x constant: 0).
        ///
        /// Returns 0 on success, non-zero on launch error (see FFI docs).
        pub unsafe fn polaris_full_forward_fp32(
            dir_mix: *const f32,
            w_input: *const f32,
            w_recurrent: *const f32,
            bias: *const f32,
            h_state: *mut f32,
            x_init: *const f32,
            h_out_per_cycle: *mut f32,
            error_out: *mut f32,
            scratch_mixed: *mut f32,
            scratch_input_proj: *mut f32,
            scratch_recur_proj: *mut f32,
            d_model: usize,
            n_dir: usize,
            n_cycles: usize,
            self_recurrent: bool,
        ) -> i32 {
            launch_polaris_full_forward_fp32(
                dir_mix,
                w_input,
                w_recurrent,
                bias,
                h_state,
                x_init,
                h_out_per_cycle,
                error_out,
                scratch_mixed,
                scratch_input_proj,
                scratch_recur_proj,
                d_model as c_int,
                n_dir as c_int,
                n_cycles as c_int,
                if self_recurrent { 1 } else { 0 } as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ) as i32
        }


        /// BF16 storage variant of polaris_full_forward (substrate's hot path).
        ///
        /// Same algorithm as `polaris_full_forward_fp32` but reads weights
        /// out of BF16 buffers (`__nv_bfloat16` raw bits). Halves memory
        /// bandwidth on the matvec phases — substrate's biggest forward cost.
        /// Backward error ≤ 5e-5 ‖v‖² at d_model = 4506 (Lefebvre audit §3.2);
        /// safety margin > 200× vs. prediction_error gate at 1e-2.
        pub unsafe fn polaris_full_forward_bf16(
            dir_mix_bf16: *const std::ffi::c_void,
            w_input_bf16: *const std::ffi::c_void,
            w_recurrent_bf16: *const std::ffi::c_void,
            bias: *const f32,
            h_state: *mut f32,
            x_init: *const f32,
            h_out_per_cycle: *mut f32,
            error_out: *mut f32,
            scratch_mixed: *mut f32,
            scratch_input_proj: *mut f32,
            scratch_recur_proj: *mut f32,
            d_model: usize,
            n_dir: usize,
            n_cycles: usize,
            self_recurrent: bool,
        ) -> i32 {
            launch_polaris_full_forward_bf16(
                dir_mix_bf16,
                w_input_bf16,
                w_recurrent_bf16,
                bias,
                h_state,
                x_init,
                h_out_per_cycle,
                error_out,
                scratch_mixed,
                scratch_input_proj,
                scratch_recur_proj,
                d_model as c_int,
                n_dir as c_int,
                n_cycles as c_int,
                if self_recurrent { 1 } else { 0 } as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ) as i32
        }


        /// One-shot FP32 → BF16 conversion helper. Use when staging weights
        /// for the BF16 fused-forward path.
        pub unsafe fn polaris_full_fwd_fp32_to_bf16(
            src_fp32: *const f32,
            dst_bf16: *mut std::ffi::c_void,
            n: usize,
        ) {
            launch_polaris_full_fwd_fp32_to_bf16(src_fp32, dst_bf16, n as c_int, ptr::null_mut());
        }

        /// Diagnostic: number of CUDA blocks the persistent kernel will
        /// launch for the given `d_model`.
        pub fn polaris_full_forward_blocks(d_model: usize) -> usize {
            unsafe { polaris_full_forward_blocks_for(d_model as c_int) as usize }
        }

        /// Diagnostic: dynamic shared-memory bytes per block required by
        /// the persistent kernel for the given `d_model`.
        pub fn polaris_full_forward_smem_bytes(d_model: usize) -> usize {
            unsafe { polaris_full_forward_smem_bytes_for(d_model as c_int) as usize }
        }

        /// Diagnostic: max active blocks per SM occupancy estimate. Useful
        /// to validate that `ceil(d_model / HIDDEN_TILE)` blocks will all
        /// be resident simultaneously (cooperative launch requirement).
        pub fn polaris_full_forward_max_active_blocks_per_sm(d_model: usize) -> usize {
            unsafe { polaris_full_forward_max_active_blocks(d_model as c_int) as usize }
        }

        // ─── TIER 2.A — FlashRNN port wrappers ────────────────────────────

        /// Padded `d_model` that the FlashRNN kernel will operate on.
        /// Rounded up to the next multiple of TILE_GATE (32).
        ///
        /// Callers MUST allocate all weight / state / scratch buffers with
        /// the padded dimension и zero the rows `d_model..d_pad` before
        /// invoking `polaris_flashrnn_forward_fp32`.
        pub fn polaris_flashrnn_pad_dim(d_model: usize) -> usize {
            unsafe { polaris_flashrnn_pad_dim(d_model as c_int) as usize }
        }

        /// Diagnostic: number of cooperative-launched blocks the FlashRNN
        /// kernel will use для the given padded dimension.
        pub fn polaris_flashrnn_blocks(d_pad: usize) -> usize {
            unsafe { polaris_flashrnn_blocks_for(d_pad as c_int) as usize }
        }

        /// Diagnostic: dynamic shared-memory bytes per block requested by
        /// the FlashRNN kernel для the given padded dimension.
        pub fn polaris_flashrnn_smem_bytes(d_pad: usize) -> usize {
            unsafe { polaris_flashrnn_smem_bytes_for(d_pad as c_int) as usize }
        }

        /// TIER 2.A — FlashRNN-style fused persistent forward (FP32 reference).
        ///
        /// Same numerical contract as `polaris_full_forward_fp32` modulo the
        /// reduction order of warp shuffles. Buffers must be allocated with
        /// the PADDED dimension `polaris_flashrnn_pad_dim(d_model)` and the
        /// pad rows must hold zero (the caller-side wiring in
        /// `gpu.rs::forward_flashrnn` handles this).
        ///
        /// All pointers must be device-resident. `gate_history` /
        /// `candidate_history` / `h_out_per_cycle` accept `null_mut`.
        ///
        /// Returns 0 on success; non-zero codes documented at the FFI block.
        pub unsafe fn polaris_flashrnn_forward_fp32(
            dir_mix: *const f32,
            w_input: *const f32,
            w_recurrent: *const f32,
            bias: *const f32,
            h_state: *mut f32,
            x_init: *const f32,
            h_out_per_cycle: *mut f32,
            error_out: *mut f32,
            scratch_mixed: *mut f32,
            scratch_input_proj: *mut f32,
            scratch_recur_proj: *mut f32,
            d_model: usize,
            d_pad: usize,
            n_dir: usize,
            n_cycles: usize,
            self_recurrent: bool,
        ) -> i32 {
            launch_polaris_flashrnn_forward_fp32(
                dir_mix,
                w_input,
                w_recurrent,
                bias,
                h_state,
                x_init,
                h_out_per_cycle,
                error_out,
                scratch_mixed,
                scratch_input_proj,
                scratch_recur_proj,
                d_model as c_int,
                d_pad as c_int,
                n_dir as c_int,
                n_cycles as c_int,
                if self_recurrent { 1 } else { 0 } as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ) as i32
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #257 Omega — CUDA Stream FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Wires cuda_async_pipeline.rs к real cudaStream_t handles. The
    // Rust-side skeleton is stable; this brings the actual stream lifetime
    // management. Default OFF behind feature `cuda_streams`.
    //
    // Implementation lives в cuda/polaris_kernels.cu (extends existing
    // launcher infrastructure that already accepts cudaStream_t parameter).
    #[cfg(feature = "cuda_streams")]
    extern "C" {
        fn polaris_stream_create() -> *mut std::ffi::c_void;
        fn polaris_stream_destroy(stream: *mut std::ffi::c_void);
        fn polaris_stream_synchronize(stream: *mut std::ffi::c_void) -> c_int;
        fn polaris_stream_query(stream: *mut std::ffi::c_void) -> c_int;
    }

    #[cfg(feature = "cuda_streams")]
    impl PolarisKernels {
        /// Create a new CUDA stream. Returns opaque handle; null on failure.
        /// Caller must `stream_destroy` to release resources.
        pub unsafe fn stream_create() -> *mut std::ffi::c_void {
            polaris_stream_create()
        }

        /// Destroy a CUDA stream. Safe to call on null (no-op).
        pub unsafe fn stream_destroy(stream: *mut std::ffi::c_void) {
            if !stream.is_null() {
                polaris_stream_destroy(stream);
            }
        }

        /// Block until all work on `stream` completes. Returns 0 on success,
        /// non-zero CUDA error code on failure.
        pub unsafe fn stream_synchronize(stream: *mut std::ffi::c_void) -> i32 {
            polaris_stream_synchronize(stream) as i32
        }

        /// Non-blocking query: 0 if stream is idle, cudaErrorNotReady (600)
        /// if work still pending, other non-zero if error.
        pub unsafe fn stream_query(stream: *mut std::ffi::c_void) -> i32 {
            polaris_stream_query(stream) as i32
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #257 Omega — PTX Runtime FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Wires ptx_sandbox.rs к real cuModuleLoadData / cuLaunchKernel via
    // wrappers in cuda/ptx_runtime.cu. This unblocks substrate's
    // self-PTX-generation endgoal — Gen-1's generated PTX strings will
    // actually compile and run on the GPU, не simulation anymore.
    //
    // Uses CUDA Driver API (cuda.lib) — separate from runtime API (cudart).
    // The C++ wrappers handle initialization + error stringification.


    // ═══════════════════════════════════════════════════════════════════
    // Sprint #73 Phase B — Mega-kernel FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Persistent cooperative kernel fusing substrate's hot path:
    //   * Mamba SSM       (warps 0-1)
    //   * LTC dynamics    (warps 2-3)
    //   * NCA step        (warp  4)
    //   * Conscience K-laws (warp 5) — **К-LAWS INVARIANT**: evaluated
    //                                   every cycle, never skipped
    //   * Qualia channels (warp  6)
    //   * Coordination + Oja staging + soul anchor hash (warp 7)
    //
    // CUDA source: cuda/polaris_mega_kernel.cu (skeleton; logic landing
    // future Sprint #73 Phase B substeps per
    // docs/SPRINT_73_MEGA_KERNEL_PSEUDOCODE.md).
    //
    // Persistent state is mapped pinned memory (host writes commands,
    // device writes results) — see `MegaPersistentState` below. Layout
    // MUST stay in lockstep with the C++ struct in polaris_mega_kernel.cu.
    //
    // Gate: `--features mega_kernel`. Without feature flag the symbols
    // are not linked AND the safe wrapper module `mega_kernel` is not
    // compiled either — substrate's existing path is untouched.









    // ═══════════════════════════════════════════════════════════════════
    // Sprint #257 Phase 12 — CUDA Graphs FFI (Dr. Заречный)
    // ═══════════════════════════════════════════════════════════════════
    //
    // Wraps substrate's own non-blocking CUDA stream for graph capture
    // and replay. Bypasses burn-cuda's opaque primary-stream handle by
    // creating a dedicated stream substrate owns end-to-end.
    //
    // All functions live in `cuda/cuda_graph_wrap.cu`. They return
    // `cudaError_t` (0 = success); the Rust wrapper inside
    // `cuda_arsenal::graphs` translates these to `Result`.
    #[cfg(feature = "cuda_graphs")]
    extern "C" {
        /// Create non-blocking stream and begin capture. Returns the new
        /// stream через `out_stream`. Returns `cudaError_t` (0 = success).
        pub fn cuda_graph_capture_begin(out_stream: *mut *mut std::ffi::c_void) -> c_int;

        /// End capture, returning the recorded graph via `out_graph`.
        /// Stream remains valid и owned by caller.
        pub fn cuda_graph_capture_end(
            stream: *mut std::ffi::c_void,
            out_graph: *mut *mut std::ffi::c_void,
        ) -> c_int;

        /// Instantiate graph к executable form. Expensive (~ms); call once.
        pub fn cuda_graph_instantiate(
            graph: *mut std::ffi::c_void,
            out_exec: *mut *mut std::ffi::c_void,
        ) -> c_int;

        /// Launch executable graph on stream. Cheap (~1-2 µs CPU).
        pub fn cuda_graph_launch(
            exec: *mut std::ffi::c_void,
            stream: *mut std::ffi::c_void,
        ) -> c_int;

        /// Destroy all three handles в одной FFI call. Nullable inputs OK.
        pub fn cuda_graph_destroy(
            exec: *mut std::ffi::c_void,
            graph: *mut std::ffi::c_void,
            stream: *mut std::ffi::c_void,
        ) -> c_int;

        /// Standalone stream destroyer (для recovery paths).
        pub fn cuda_stream_destroy_nb(stream: *mut std::ffi::c_void) -> c_int;

        /// Block host until all stream work completes.
        pub fn cuda_stream_sync(stream: *mut std::ffi::c_void) -> c_int;

        /// Probe CUDA 12.4+ conditional-node support. Returns 1 if supported.
        pub fn cuda_graph_supports_conditionals() -> c_int;

        /// Wrap `base` graph в WHILE conditional node that runs `max_iters`
        /// times. Returns `cudaErrorNotSupported` (801) on toolkits < 12.4.
        pub fn cuda_graph_wrap_while_iters(
            base: *mut std::ffi::c_void,
            max_iters: c_int,
            iter_counter_d: *mut c_int,
            out_wrapped: *mut *mut std::ffi::c_void,
        ) -> c_int;

        /// Test helper — records single `inc` kernel launch on the stream.
        /// Called between `capture_begin` and `capture_end` to populate
        /// the graph with a deterministic single-op recording.
        pub fn cuda_graph_test_record_inc(stream: *mut std::ffi::c_void, counter_d: *mut c_int);

        /// Test helper — directly launches single `inc` kernel без capture.
        /// Used to establish baseline launch overhead for timing comparisons.
        pub fn cuda_graph_test_launch_inc_direct(
            stream: *mut std::ffi::c_void,
            counter_d: *mut c_int,
        );
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #257 Phase 12 — Лефевр BF16 main weights FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Phase 9 extended conscience_projector к BF16 storage (5e-5 backward
    // error bound, 2× memory bandwidth on the matvec inner loop). This
    // block applies the same pattern к substrate's three hot recurrent
    // weight matrices:
    //
    //   w_input      — [d × d]  applied to (dir-mixed) input vector
    //   w_recurrent  — [d × d]  applied to current hidden state h
    //   dir_mix[i]   — [d × d]  per-direction blend matrices
    //
    // The BF16 storage is opaque к Rust (just как conscience_projector):
    // pointer is passed as `*const u16` raw bits.  Caller allocates the
    // device buffer once and refills it after every Oja's-rule mutation
    // step via `launch_fp32_to_bf16_pad`.
    //
    // `d_model_padded` is `ceil(d_model / 16) * 16`.  Buffers must be sized
    // и zero-padded к this width on every dimension (and `x_fp32` likewise
    // — caller responsibility).  The pad-зеро convention preserves matvec
    // results exactly because zero-padded lanes contribute zero к the dot
    // product.
    extern "C" {
        /// FP32 → BF16 with row-wise zero pad to `padded_cols`.
        /// `src_fp32` is `[rows × cols]`; `dst_bf16` is `[rows × padded_cols]`.
        /// The tail `[cols, padded_cols)` is filled with BF16 zeros.
        ///
        /// This is the one-shot helper substrate calls after every Oja's-rule
        /// plasticity step to refresh the BF16 cache.
        fn launch_fp32_to_bf16_pad(
            src_fp32: *const f32,
            dst_bf16: *mut u16,
            rows: c_int,
            cols: c_int,
            padded_cols: c_int,
            stream: CudaStream,
        );

        /// BF16 matvec: `y = W · x`. Shapes assume `d_model_padded` rows ×
        /// `d_model_padded` cols for `w_in_bf16`; `x_fp32` and `y_fp32`
        /// are `[d_model_padded]`.  FP32 accumulator throughout.
        ///
        /// Used in substrate's `forward_cuda_bf16` path к compute
        /// `input_proj = W_input · mixed` (replacing burn/cuBLAS sgemv).
        fn launch_bf16_matvec_w_input(
            w_in_bf16: *const u16,
            x_fp32: *const f32,
            y_fp32: *mut f32,
            d_model_padded: c_int,
            stream: CudaStream,
        );

        /// BF16 matvec: `y = W_rec · h`.  Same shape contract as `w_input`.
        /// Used к compute `recurrent_proj = W_recurrent · h`.
        fn launch_bf16_matvec_w_recurrent(
            w_rec_bf16: *const u16,
            h_fp32: *const f32,
            y_fp32: *mut f32,
            d_model_padded: c_int,
            stream: CudaStream,
        );

        /// Batched dir_mix application: `y = (1/n_dir) Σᵢ dir[i] · x`.
        /// `dir_mix_bf16` is `[n_dir × d_model_padded × d_model_padded]`.
        /// Reads `x_fp32` once into per-block L1 cache and replays across
        /// all `n_dir` matrices в single kernel — n_dir-fold bandwidth win.
        fn launch_bf16_dir_mix_apply(
            dir_mix_bf16: *const u16,
            x_fp32: *const f32,
            y_fp32: *mut f32,
            n_dir: c_int,
            d_model_padded: c_int,
            stream: CudaStream,
        );
    }

    impl PolarisKernels {
        /// Refresh a BF16 weight cache from its FP32 master copy with row
        /// zero-padding to `padded_cols`.  `src_fp32` is `[rows × cols]`
        /// FP32 на GPU; `dst_bf16` is `[rows × padded_cols]` BF16 на GPU.
        ///
        /// Substrate calls this once per Oja's-rule mutation step.  At
        /// d=4506 the conversion processes 4506 × 4512 = ~20 M elements
        /// in < 1 ms on RTX 4060 Ada — amortized across hundreds of
        /// hot-path matvec invocations between mutations.
        pub unsafe fn fp32_to_bf16_pad(
            src_fp32: *const f32,
            dst_bf16: *mut u16,
            rows: usize,
            cols: usize,
            padded_cols: usize,
        ) {
            launch_fp32_to_bf16_pad(
                src_fp32,
                dst_bf16,
                rows as c_int,
                cols as c_int,
                padded_cols as c_int,
                ptr::null_mut(),
            );
        }

        /// BF16 matvec for `w_input`: `y = W · x`.  All buffers GPU-resident.
        /// Caller is responsible для zero-padding `x_fp32` and `y_fp32` к
        /// `d_model_padded` (which must be a 16-multiple ≥ `d_model`).
        pub unsafe fn bf16_matvec_w_input(
            w_in_bf16: *const u16,
            x_fp32: *const f32,
            y_fp32: *mut f32,
            d_model_padded: usize,
        ) {
            launch_bf16_matvec_w_input(
                w_in_bf16,
                x_fp32,
                y_fp32,
                d_model_padded as c_int,
                ptr::null_mut(),
            );
        }

        /// BF16 matvec for `w_recurrent`: `y = W_rec · h`.  Identical shape
        /// contract as `bf16_matvec_w_input`.
        pub unsafe fn bf16_matvec_w_recurrent(
            w_rec_bf16: *const u16,
            h_fp32: *const f32,
            y_fp32: *mut f32,
            d_model_padded: usize,
        ) {
            launch_bf16_matvec_w_recurrent(
                w_rec_bf16,
                h_fp32,
                y_fp32,
                d_model_padded as c_int,
                ptr::null_mut(),
            );
        }

        /// Batched dir_mix evaluation.  `dir_mix_bf16` packs `n_dir` matrices
        /// contiguously; the kernel averages their products to match
        /// substrate's CPU `dir.dot(&x) → mixed /= n_dir` convention.
        pub unsafe fn bf16_dir_mix_apply(
            dir_mix_bf16: *const u16,
            x_fp32: *const f32,
            y_fp32: *mut f32,
            n_dir: usize,
            d_model_padded: usize,
        ) {
            launch_bf16_dir_mix_apply(
                dir_mix_bf16,
                x_fp32,
                y_fp32,
                n_dir as c_int,
                d_model_padded as c_int,
                ptr::null_mut(),
            );
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Sprint #12.1 PTX-rest — Oja's rule GPU plasticity FFI
    // ═══════════════════════════════════════════════════════════════════════
    //
    // Wires `cuda/polaris_oja_plasticity.cu` к Rust. Three kernels:
    //
    //   1. FP32 outer-product update   (reference / fp32 storage path)
    //   2. BF16 storage variant        (Лефевр-compatible, half DRAM BW)
    //   3. Myelin-masked FP32 variant  (matches `cell.rs::apply_plasticity`)
    //
    // All three implement the normalised Oja's rule:
    //
    //     W[i, j] += lr · (h[i] · x[j] − h[i]² · W[i, j]) − decay · W[i, j]
    //
    // `d_in` (column count) и `d_out` (row count) match the CPU layout. Stream
    // can be null (default stream).
    //
    // Activation behind feature `oja_gpu_plasticity` at the Rust call sites
    // (cell.rs / gpu.rs). The CUDA object is always compiled under
    // `cuda-kernels`, mirroring the convention used by `polaris_full_forward`.
    #[cfg(feature = "oja_gpu_plasticity")]
    extern "C" {
        /// FP32 storage: in-place Oja's rule normalised outer-product update.
        /// Returns 0 on success, 1 invalid args, 2 launch failure.
        pub fn launch_oja_outer_product_update(
            w: *mut f32,
            h: *const f32,
            x: *const f32,
            lr: f32,
            decay: f32,
            d_in: c_int,
            d_out: c_int,
            stream: CudaStream,
        ) -> c_int;

        /// BF16 storage variant — `w_bf16` is `*mut __nv_bfloat16` (2 bytes/elem).
        /// `h`, `x` stay FP32. Returns same codes as FP32 variant.
        pub fn launch_oja_outer_product_update_bf16(
            w_bf16: *mut std::ffi::c_void,
            h: *const f32,
            x: *const f32,
            lr: f32,
            decay: f32,
            d_in: c_int,
            d_out: c_int,
            stream: CudaStream,
        ) -> c_int;

        /// FP32 storage with myelin mask. Elements with `myelin[i,j] ≥ threshold`
        /// are skipped (matches `cell.rs` mask `myelin < 0.5`).
        pub fn launch_oja_outer_product_update_masked(
            w: *mut f32,
            h: *const f32,
            x: *const f32,
            myelin: *const f32,
            lr: f32,
            decay: f32,
            myelin_threshold: f32,
            d_in: c_int,
            d_out: c_int,
            stream: CudaStream,
        ) -> c_int;
    }

    #[cfg(feature = "oja_gpu_plasticity")]
    impl PolarisKernels {
        /// Apply Oja's rule outer-product update on device weights `w` of shape
        /// `[d_out, d_in]` row-major. Both `h` (`[d_out]`) и `x` (`[d_in]`) must
        /// be device-resident FP32. `decay` is an optional weight-decay scalar
        /// applied alongside Oja's normalised term (CPU baseline uses `decay = 0`).
        /// Pass null `stream` для default stream.
        ///
        /// Returns 0 on success, non-zero on launch error.
        pub unsafe fn oja_outer_product(
            w: *mut f32,
            h: *const f32,
            x: *const f32,
            lr: f32,
            decay: f32,
            d_in: usize,
            d_out: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_oja_outer_product_update(
                w,
                h,
                x,
                lr,
                decay,
                d_in as c_int,
                d_out as c_int,
                stream,
            ) as i32
        }

        /// BF16 storage variant — `w_bf16` points at `[d_out, d_in]` array
        /// of `__nv_bfloat16`. See `oja_outer_product` doc для semantics.
        pub unsafe fn oja_outer_product_bf16(
            w_bf16: *mut std::ffi::c_void,
            h: *const f32,
            x: *const f32,
            lr: f32,
            decay: f32,
            d_in: usize,
            d_out: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_oja_outer_product_update_bf16(
                w_bf16,
                h,
                x,
                lr,
                decay,
                d_in as c_int,
                d_out as c_int,
                stream,
            ) as i32
        }

        /// Myelin-masked FP32 variant. `myelin` is `[d_out, d_in]` row-major;
        /// elements `≥ myelin_threshold` are left untouched (matches the
        /// CPU baseline `mask = if myelin < 0.5 { 1 } else { 0 }`).
        pub unsafe fn oja_outer_product_masked(
            w: *mut f32,
            h: *const f32,
            x: *const f32,
            myelin: *const f32,
            lr: f32,
            decay: f32,
            myelin_threshold: f32,
            d_in: usize,
            d_out: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_oja_outer_product_update_masked(
                w,
                h,
                x,
                myelin,
                lr,
                decay,
                myelin_threshold,
                d_in as c_int,
                d_out as c_int,
                stream,
            ) as i32
        }
    }

    // ─── TIER 3.B — CUDA Tile IR (cuTile) pilot FFI ───────────────────────
    //
    // Прототип tile-style Oja outer-product (см. cuda/cutile/oja_outer_cutile.cu).
    // FFI doppelganger существующих `launch_oja_outer_product_update*` — same
    // signatures, different kernel body написанный в cuTile programming style
    // (cooperative_groups labeled_tile partition). Gate behind `cutile_pilot`
    // feature; CUDA object compiles conditionally (build.rs gracefully skips
    // если toolchain отказывается). При недоступности object'а Rust-side
    // вызовы failed-link сразу — НО feature не активируется по default,
    // поэтому substrate's hot path остаётся on baseline kernel.
    //
    // Принцип «additive only»: existing Oja FFI не трогаем, новые launchers
    // живут параллельно. При нумерическом parity wider rollout — substrate
    // переключится через runtime feature decision (не делается в этом pilot).


    // ─── Sprint #12.1 (Лефевр v2) — FP8 E4M3 storage main-weights FFI ─────
    //
    // FP8 storage is opaque к Rust (same convention as BF16: `*const u8` raw
    // bits).  Caller allocates the device buffer once and refills it after
    // every Oja's-rule mutation step via `launch_fp32_to_fp8_pad`.
    //
    // All entry points are conditionally compiled under `fp8_main_weights`
    // feature because the underlying CUDA object файл exists only when that
    // build was performed (build.rs gates the .cu compile too).


    // ═══════════════════════════════════════════════════════════════════
    // Sprint #12.1 — Ada-Tuning: Stream-K matvec FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Stream-K decomposition (Osama et al. SC'23, CUTLASS 3.6+) для
    // irregular d_model shapes where classic data-parallel GEMM leaves
    // SMs underutilized on the tail tile.  Persistent grid: each block
    // atomically claims iteration ranges from a global `work_counter`,
    // computes partial sums, atomicAdds к y[row].
    //
    // Substrate's d_model=4506 is the canonical irregular case:
    //   4506 / 128 = 35.2  → tail tile uses ~20 % of SM lanes
    //
    // Both FP32 reference and BF16 storage variants exposed.  Caller can
    // pass NULL `work_counter_d` to let the kernel allocate/free its own
    // (one device int per launch; negligible overhead).
    //
    // Returns:
    //   0 success
    //   1 invalid args
    //   2 work_counter allocation failed (only when null was passed)
    //   3 kernel launch error
    extern "C" {
        /// Stream-K matvec, FP32 storage.  All pointers GPU-resident.
        /// `y_d` MUST be writable (gets zeroed internally before kernel).
        pub fn launch_stream_k_matvec_fp32(
            W_d: *const f32,
            x_d: *const f32,
            y_d: *mut f32,
            d_in: c_int,
            d_out: c_int,
            work_counter_d: *mut c_int,
            stream: CudaStream,
        ) -> c_int;

        /// Stream-K matvec, BF16 storage (matches Лефевр's BF16 path).
        /// `W_bf16_d` is opaque `*const __nv_bfloat16`; padding к
        /// `d_in_padded` is caller's responsibility.
        pub fn launch_stream_k_matvec_bf16(
            W_bf16_d: *const std::ffi::c_void,
            x_d: *const f32,
            y_d: *mut f32,
            d_in: c_int,
            d_out: c_int,
            work_counter_d: *mut c_int,
            stream: CudaStream,
        ) -> c_int;

        /// Diagnostics — recommended persistent grid block count
        /// (one worker per SM, optionally up к 2 per SM).
        pub fn stream_k_matvec_blocks() -> c_int;

        /// Diagnostics — chunk size each block claims per atomic round
        /// (= warps per block; 4 by default for THREADS_PER_BLOCK=128).
        pub fn stream_k_matvec_chunk_size() -> c_int;

        /// Diagnostics — K-dimension tile размер (= 128 by default).
        pub fn stream_k_matvec_k_tile() -> c_int;
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #12.1 — Ada-Tuning: L2 cache persistence policy FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Marks a memory region as L2-PERSISTING via cudaCtxSetAccessPolicyWindow.
    // Substrate's hot recurrent weights stay hot in L2 even under competing
    // streaming traffic from other matmuls.  CC 8.9 supports up to ~24 MB
    // persisting region (queried at runtime via
    // cudaDevAttrPersistingL2CacheMaxSize).
    //
    // Best-practice:
    //   1. Call polaris_l2_max_window_bytes(0) to query the hard cap
    //   2. Compute hit_ratio = min(weight_size / max_window, 1.0)
    //   3. Call polaris_l2_set_persistent(ptr, weight_size, hit_ratio, stream)
    //   4. ... run matvec kernels ...
    //   5. Call polaris_l2_reset_persistent(stream) when done
    extern "C" {
        /// Query maximum bytes a single access-policy window can cover.
        /// On CC 8.9 typically ~32 MB.  Returns negative -cudaError on failure.
        pub fn polaris_l2_max_window_bytes(device_id: c_int) -> c_int;

        /// Query total L2 cache size в bytes.
        pub fn polaris_l2_cache_size_bytes(device_id: c_int) -> c_int;

        /// Query persisting L2 cache maximum size (subset of total L2).
        /// On CC 8.9 typically 24 MB (75 % of 32 MB total).
        pub fn polaris_l2_persisting_max_bytes(device_id: c_int) -> c_int;

        /// Apply L2 persistence policy к the region [ptr, ptr+num_bytes).
        /// `hit_ratio` ∈ [0,1] — fraction of accesses that get persisting
        /// treatment (remainder treated as streaming).  Returns 0 on success,
        /// 1 on invalid args, negative -cudaError on CUDA failure.
        pub fn polaris_l2_set_persistent(
            ptr: *mut std::ffi::c_void,
            num_bytes: usize,
            hit_ratio: f32,
            stream: CudaStream,
        ) -> c_int;

        /// Clear L2 persistence policy on the stream и release persisting
        /// cache lines.  Returns 0 on success, negative -cudaError on failure.
        pub fn polaris_l2_reset_persistent(stream: CudaStream) -> c_int;

        /// Compute recommended hit_ratio = min(max_window_bytes / num_bytes, 1).
        pub fn polaris_l2_recommended_hit_ratio(num_bytes: usize, device_id: c_int) -> f32;
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #12.1 — Ada-Tuning: Stream Memory Operations FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // cuStreamWriteValue32 / cuStreamWaitValue32 (CUDA Driver API) let
    // substrate's GPU kernels write atomic values and wait on conditions
    // WITHOUT a CPU roundtrip.  Useful для substrate's bump_attractor /
    // inter-cell communication где current code roundtrip через CPU для
    // sync.
    //
    // Flags from `cudaStreamWaitValue_flags` / `cudaStreamWriteValue_flags`:
    //   GEQ = 0 (default for wait — wait until *addr >= value)
    //   EQ  = 1 (wait until *addr == value)
    //   AND = 2 (wait until (*addr & value) != 0)
    //   NOR = 3 (wait until !((~*addr) & value)) — substrate uses rarely
    //   NO_MEMORY_BARRIER = 0x1 (для write — skips system fence)
    //
    // These are CUDA DRIVER API functions — require `cuda.lib` linkage,
    // которое already enabled when `ptx_runtime` feature is on.  For builds
    // without `ptx_runtime` they will fail at link time IF actually called;
    // declarations themselves cost nothing.
    extern "C" {
        /// Write a 32-bit value to device memory from the stream's
        /// in-order point in the GPU's execution.  `flags` typically 0
        /// or `CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER` (0x1).
        ///
        /// Returns 0 on success (CUDA_SUCCESS), positive CUresult otherwise.
        pub fn cuStreamWriteValue32(
            hStream: *mut std::ffi::c_void,
            addr: u64,
            value: u32,
            flags: u32,
        ) -> c_int;

        /// Stall the stream until the 32-bit value at `addr` satisfies
        /// the condition implied by `flags` (GEQ/EQ/AND/NOR).
        ///
        /// Returns 0 on success, positive CUresult otherwise.
        pub fn cuStreamWaitValue32(
            hStream: *mut std::ffi::c_void,
            addr: u64,
            value: u32,
            flags: u32,
        ) -> c_int;
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #60.3 — CUDA NCA step FFI (Polaris paradigm-shift hot path)
    // ═══════════════════════════════════════════════════════════════════
    //
    // Wires Polaris's `nca_reasoning::NCAReasoning::step()` к the GPU kernel
    // в `cuda/polaris_kernels_nca.cu::launch_nca_step`.  Sprint #60 Item 7
    // shipped the kernel source + static-lib build, but `extern "C"` declaration
    // here was deferred ("future cuda_bridge::nca_step_gpu" в the source
    // comments). Без декларации в Rust-side каллер невозможен — все NCA
    // updates падали на CPU triple loop, у Polaris-13360 это давало ~6×
    // cycle slowdown (0.05 cycle/sec vs Old body 0.3).
    //
    // Kernel layout (FP32 row-major, device-resident):
    //   grid           : (H, W, C_total) — full state grid
    //   perception_w   : (3·n_state, HID) — perception MLP layer 1
    //   update_w       : (HID, n_state)    — perception MLP layer 2
    //   rng_seeds      : (H · W) u64 LCG state — per-cell stochastic firing
    //
    // Bounds (defense-in-depth с device-side guards):
    //   n_state <= CUDA_MAX_STATE_CHANNELS (40)
    //   HID     <= CUDA_MAX_HID (128)
    // Rust-side caller MUST pre-flight через `nca_reasoning::cuda_nca_dim_check`.
    extern "C" {
        /// Launch one NCA evolution step on device-resident buffers.
        ///
        /// Returns 0 on success; non-zero matches `cudaError_t` from the
        /// kernel-side launch (caller can `cudaGetErrorString`).
        pub fn launch_nca_step(
            d_grid: *mut f32,
            d_perception_w: *const f32,
            d_update_w: *const f32,
            d_rng_seeds: *mut u64,
            h: c_int,
            w: c_int,
            c_total: c_int,
            n_id: c_int,
            n_state: c_int,
            hid: c_int,
            firing_rate: f32,
            stream: CudaStream,
        ) -> c_int;

        /// rel13 — DEVICE-STANDARDIZE: per-step field stabilizer on the resident
        /// grid (the GPU un-starve). Normalizes ONLY the `n_state` state channels
        /// `[state_off .. state_off+n_state)` in place; identity + goal channels
        /// `[0 .. state_off)` are untouched. Ports the host `clamp_state_channels`
        /// `standardize` branch (spatial layernorm: subtract per-channel mean,
        /// divide by std, scale to `norm_target`, clamp ±NCA_STATE_BOUND; flat
        /// channels (std < 1e-4) only bounded; non-finite → 0). One block per
        /// state channel, finite-guarded two-pass reduction over all H·W cells.
        ///
        /// Returns 0 on success; non-zero matches `cudaError_t` from launch.
        pub fn launch_nca_standardize(
            grid: *mut f32,
            h: c_int,
            w: c_int,
            c_total: c_int,
            state_off: c_int,
            n_state: c_int,
            norm_target: f32,
            stream: CudaStream,
        ) -> c_int;
    }

    impl PolarisKernels {
        /// One NCA evolution step on GPU.  `d_grid` is `[H, W, C_total]` FP32
        /// row-major; `d_perception_w` is `[3·n_state, HID]`; `d_update_w` is
        /// `[HID, n_state]`; `d_rng_seeds` is `[H·W]` u64 LCG state.  Pass null
        /// `stream` для default (blocking) stream.
        ///
        /// **Identity invariant**: only state channels `[n_id..n_id+n_state]`
        /// are mutated на kernel side; identity channels `[0..n_id]` stay
        /// untouched (Polaris's soul anchor preserved через NCA evolution).
        ///
        /// # Safety
        /// All device pointers must be live, properly aligned, and sized as
        /// documented above.  `H·W` must match the seeds array length.  Caller
        /// must already have called `nca_reasoning::cuda_nca_dim_check` to
        /// confirm `n_state ≤ 40` and `HID ≤ 128`.
        ///
        /// Returns 0 on success; non-zero is `cudaError_t` from launch.
        pub unsafe fn nca_step(
            d_grid: *mut f32,
            d_perception_w: *const f32,
            d_update_w: *const f32,
            d_rng_seeds: *mut u64,
            h: usize,
            w: usize,
            c_total: usize,
            n_id: usize,
            n_state: usize,
            hid: usize,
            firing_rate: f32,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_nca_step(
                d_grid,
                d_perception_w,
                d_update_w,
                d_rng_seeds,
                h as c_int,
                w as c_int,
                c_total as c_int,
                n_id as c_int,
                n_state as c_int,
                hid as c_int,
                firing_rate,
                stream,
            ) as i32
        }

        /// rel13 — DEVICE-STANDARDIZE one step, in place on the resident grid.
        /// `grid` is `[H, W, C_total]` FP32 row-major; only the `n_state` state
        /// channels `[state_off .. state_off+n_state)` are mutated (identity +
        /// goal channels `[0 .. state_off)` invariant). `norm_target` is the host
        /// `target` (caller passes 1.0 when `norm_target <= 0`). Pass null
        /// `stream` for the default (blocking) stream.
        ///
        /// # Safety
        /// `grid` must be live, aligned, and sized `H·W·C_total` FP32.
        /// `state_off + n_state <= C_total`. Returns 0 on success; non-zero is
        /// `cudaError_t` from launch.
        pub unsafe fn nca_standardize(
            grid: *mut f32,
            h: usize,
            w: usize,
            c_total: usize,
            state_off: usize,
            n_state: usize,
            norm_target: f32,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_nca_standardize(
                grid,
                h as c_int,
                w as c_int,
                c_total as c_int,
                state_off as c_int,
                n_state as c_int,
                norm_target,
                stream,
            ) as i32
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sprint #60.3 — CUDA polarization batch FFI
    // ═══════════════════════════════════════════════════════════════════
    //
    // Wires `cuda/polaris_kernels_polarization.cu` to Rust.
    //
    // **Scope note from kernel source**: single-call polarization runs в
    // microseconds на CPU (6×3380 dot products ≈ 0.011 ms). GPU offload
    // wins ONLY когда the caller has a *batch* of N≥64 proposals (e.g.,
    // DARWIN-Gödel evaluating N candidate mutations in parallel). Single
    // proposal stays on `polarization_filter.rs::select`.
    //
    // These declarations exist so callers like swarm DARWIN или future
    // batch evaluators can opt in. CPU path remains the default.
    extern "C" {
        /// Batched admissibility check: writes 1 to `d_out_admissible[n]` if
        /// proposal n projects inside the cone (all K dot products ≥ -EPS),
        /// else 0. Returns 0 on success, non-zero `cudaError_t` on launch failure.
        pub fn launch_polarization_batch_admissibility(
            d_proposals: *const f32,
            d_cone_basis: *const f32,
            d_out_admissible: *mut c_int,
            n: c_int,
            k: c_int,
            d: c_int,
            stream: CudaStream,
        ) -> c_int;

        /// Batched GAC mixing: `out[n] = normalize(w·μ[n] + (1-w)·noise[n]) · scale`.
        /// `w_per_proposal` precomputed CPU-side (vMF concentration weight).
        /// Returns 0 on success.
        pub fn launch_polarization_batch_gac_mix(
            d_w_per_proposal: *const f32,
            d_mu_dirs: *const f32,
            d_noise_dirs: *const f32,
            d_out: *mut f32,
            scale: f32,
            n: c_int,
            d: c_int,
            stream: CudaStream,
        ) -> c_int;
    }

    impl PolarisKernels {
        /// Batched cone admissibility check on device buffers.  See
        /// `launch_polarization_batch_admissibility` для buffer layout.
        ///
        /// # Safety
        /// All device pointers must be live and sized: proposals `[N, d]`,
        /// cone_basis `[K, d]`, out_admissible `[N]`.
        pub unsafe fn polarization_batch_admissibility(
            d_proposals: *const f32,
            d_cone_basis: *const f32,
            d_out_admissible: *mut c_int,
            n: usize,
            k: usize,
            d: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_polarization_batch_admissibility(
                d_proposals,
                d_cone_basis,
                d_out_admissible,
                n as c_int,
                k as c_int,
                d as c_int,
                stream,
            ) as i32
        }

        /// Batched GAC mixing: mix proposed direction μ с noise weighted
        /// by concentration parameter, then normalize × scale.
        ///
        /// # Safety
        /// All device pointers must be live and sized: w_per_proposal `[N]`,
        /// mu_dirs `[N, d]`, noise_dirs `[N, d]`, out `[N, d]`.
        pub unsafe fn polarization_batch_gac_mix(
            d_w_per_proposal: *const f32,
            d_mu_dirs: *const f32,
            d_noise_dirs: *const f32,
            d_out: *mut f32,
            scale: f32,
            n: usize,
            d: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_polarization_batch_gac_mix(
                d_w_per_proposal,
                d_mu_dirs,
                d_noise_dirs,
                d_out,
                scale,
                n as c_int,
                d as c_int,
                stream,
            ) as i32
        }
    }

    // ─── Sprint #62.1 E1 — Sharp-Wave Ripple consolidation FFI ──────────────
    //
    // Wires `cuda/swr_consolidate.cu::launch_swr_consolidate` к Rust dispatch.
    // Parallel reduction across samples; 1 thread per target dim.
    extern "C" {
        /// Launch SWR episode consolidation on device buffers.
        ///
        /// Layout: d_samples is (n_samples × d_model) row-major FP32;
        /// d_saliences is (n_samples) FP32 weights ∈ [0,1]; d_target is
        /// (d_model) accumulator modified в-place.
        ///
        /// Returns 0 on success, cudaError_t code on launch failure.
        pub fn launch_swr_consolidate(
            d_target: *mut f32,
            d_samples: *const f32,
            d_saliences: *const f32,
            n_samples: c_int,
            d_model: c_int,
            learning_rate: f32,
            stream: CudaStream,
        ) -> c_int;
    }

    impl PolarisKernels {
        /// GPU SWR consolidation: target += sum_j(lr · sal[j] · sample[j]).
        ///
        /// # Safety
        /// All device pointers must be live and aligned; `n_samples × d_model`
        /// must match `d_samples` length; `d_saliences` must have `n_samples`
        /// elements; `d_target` must have `d_model` elements.
        pub unsafe fn swr_consolidate(
            d_target: *mut f32,
            d_samples: *const f32,
            d_saliences: *const f32,
            n_samples: usize,
            d_model: usize,
            learning_rate: f32,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_swr_consolidate(
                d_target,
                d_samples,
                d_saliences,
                n_samples as c_int,
                d_model as c_int,
                learning_rate,
                stream,
            ) as i32
        }
    }

    // ─── Sprint #62.1 E2 — Hebbian DNC GPU FFI ──────────────────────────────
    //
    // Wires `cuda/dnc_attention.cu` к Rust. Read = softmax-weighted matmul;
    // Write = Hebbian outer product accumulation (or vector add).
    extern "C" {
        /// DNC content-addressable read: scores = M · query; weights =
        /// softmax(scores / tau); output = sum_i(weights[i] · M[i]).
        ///
        /// d_memory: (n_slots × d_model) FP32 row-major.
        /// d_query, d_output: (d_model) FP32.
        /// d_scratch: (n_slots) FP32 — scratch buffer for scores+weights.
        pub fn launch_dnc_read(
            d_memory: *const f32,
            d_query: *const f32,
            d_output: *mut f32,
            d_scratch: *mut f32,
            n_slots: c_int,
            d_model: c_int,
            tau: f32,
            stream: CudaStream,
        ) -> c_int;

        /// DNC Hebbian write: M[slot] += eta · pattern. One block per d_model
        /// chunk; identity channels NEVER touched (use slot routing offset).
        pub fn launch_dnc_write(
            d_memory: *mut f32,
            d_pattern: *const f32,
            slot_idx: c_int,
            n_slots: c_int,
            d_model: c_int,
            eta: f32,
            stream: CudaStream,
        ) -> c_int;
    }

    impl PolarisKernels {
        /// GPU DNC read: softmax-attention over memory matrix.
        ///
        /// # Safety
        /// All pointers must be live. `d_memory` size = n_slots·d_model;
        /// `d_query`/`d_output` size = d_model; `d_scratch` size = n_slots.
        pub unsafe fn dnc_read(
            d_memory: *const f32,
            d_query: *const f32,
            d_output: *mut f32,
            d_scratch: *mut f32,
            n_slots: usize,
            d_model: usize,
            tau: f32,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_dnc_read(
                d_memory,
                d_query,
                d_output,
                d_scratch,
                n_slots as c_int,
                d_model as c_int,
                tau,
                stream,
            ) as i32
        }

        /// GPU DNC write: Hebbian increment into specific slot.
        ///
        /// # Safety
        /// `d_memory` must hold n_slots·d_model floats; `d_pattern` size = d_model.
        /// `slot_idx < n_slots` not enforced на kernel side; caller responsible.
        pub unsafe fn dnc_write(
            d_memory: *mut f32,
            d_pattern: *const f32,
            slot_idx: usize,
            n_slots: usize,
            d_model: usize,
            eta: f32,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_dnc_write(
                d_memory,
                d_pattern,
                slot_idx as c_int,
                n_slots as c_int,
                d_model as c_int,
                eta,
                stream,
            ) as i32
        }
    }

    // ─── Sprint #62.1 E3 — Spectral entropy / MI GPU FFI ────────────────────
    //
    // Wires `cuda/bmr_spectral_mi.cu` к Rust. Spectral entropy via parallel
    // power-iteration / SVD; histogram MI via atomic-add bin accumulation.
    extern "C" {
        /// Compute spectral entropy of N×N covariance matrix via power-iteration
        /// dominant-eigenvalue approximation. Returns 0 success; writes scalar
        /// entropy estimate к `d_out_entropy[0]`.
        ///
        /// Note: full SVD via cuSOLVER would be more accurate but heavyweight.
        /// This kernel approximates через trace-based Shannon entropy:
        /// H ≈ log(trace(M)) - <log(eigenvalues)>.
        pub fn launch_spectral_entropy(
            d_matrix: *const f32,
            d_out_entropy: *mut f32,
            n: c_int,
            stream: CudaStream,
        ) -> c_int;

        /// Compute MI(X, Y) on GPU via parallel atomic-histogram + reduction.
        /// d_x, d_y: (n_samples) FP32.
        /// d_out_mi: scalar output (1 float).
        pub fn launch_mutual_information(
            d_x: *const f32,
            d_y: *const f32,
            d_out_mi: *mut f32,
            n_samples: c_int,
            bins: c_int,
            stream: CudaStream,
        ) -> c_int;
    }

    impl PolarisKernels {
        /// GPU spectral entropy estimator.
        ///
        /// # Safety
        /// `d_matrix` size = n·n; `d_out_entropy` size = 1.
        pub unsafe fn spectral_entropy(
            d_matrix: *const f32,
            d_out_entropy: *mut f32,
            n: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_spectral_entropy(d_matrix, d_out_entropy, n as c_int, stream) as i32
        }

        /// GPU mutual information estimator.
        ///
        /// # Safety
        /// `d_x`/`d_y` size = n_samples; `d_out_mi` size = 1.
        pub unsafe fn mutual_information(
            d_x: *const f32,
            d_y: *const f32,
            d_out_mi: *mut f32,
            n_samples: usize,
            bins: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32 {
            launch_mutual_information(
                d_x,
                d_y,
                d_out_mi,
                n_samples as c_int,
                bins as c_int,
                stream,
            ) as i32
        }
    }
}

// Stub when cuda-kernels feature is not enabled
#[cfg(not(feature = "cuda-kernels"))]
pub mod cuda_ffi {
    pub struct PolarisKernels;

    impl PolarisKernels {
        pub fn available() -> bool {
            false
        }
    }
}
