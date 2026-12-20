//! # CUDA Async Pipeline — Sprint #178 (13 May 2026)
//!
//! Wraps existing CUDA op invocations with async stream management.
//! Substrate's GPU ops currently each block the host thread until the
//! kernel completes; with multiple CUDA streams we can dispatch work,
//! do CPU prep for the next op, then sync only when the result is
//! actually needed. The latency win is the overlap between stream N's
//! GPU computation and stream N+1's last few microseconds of CPU prep.
//!
//! ## Honest scope for this sprint
//!
//! Real CUDA streams require:
//!
//!   1. `cudaStreamCreate(&stream)` per stream
//!   2. `kernel<<<grid, block, 0, stream>>>(...)` to dispatch
//!   3. `cudaStreamSynchronize(stream)` to wait
//!   4. Pinned host memory for async memcpy (`cudaMallocHost`)
//!
//! That's a significant refactor of the FFI layer (`cuda_bridge.rs`,
//! `polaris_kernels.cu`, and every cell/Mamba/LTC call-site that hands
//! the FFI a synchronous pointer). We ship the **Rust-side wrapper +
//! measurement skeleton** in this sprint. The dispatch/sync API surface
//! is final; only the FFI plumbing behind `dispatch_real` is left as TODO.
//!
//! Default OFF behind feature `cuda_async_pipeline` — tests verify the
//! pure-Rust state machine, no actual CUDA is called from this module.
//!
//! ## ⚠ HONESTY SESSION ЭТАП 7 — METRICS DISCLAIMER
//!
//! Diagnostic Agent #5 (Honesty Session) пометил `mean_overlap_savings_ns`
//! и сопутствующие EMA метрики как **misleading** в default builds.
//! Counters обновляются на каждый `dispatch` / `sync`, но **NO actual
//! `cudaStreamSynchronize`** не вызывается без feature gate. Метрики
//! отражают latencies pure-Rust state machine, не real GPU stream overlap.
//!
//! Не полагайтесь на эти counters для performance analysis substrate's
//! actual GPU pipeline. Они correct только если `--features cuda_async_pipeline`
//! enabled И FFI plumbing шага 3-5 (см. ниже) выполнен.
//!
//! ## How a real integration would land
//!
//! 1. Add `extern "C" fn polaris_stream_create() -> *mut c_void` etc. to
//!    `cuda_bridge.rs` (already has `CudaStream` opaque type — easy to
//!    expose the create/destroy/sync trio).
//! 2. Allocate `stream_count` streams once in `CudaAsyncPipeline::new`
//!    and store them as `Vec<*mut c_void>` behind the cuda feature gate.
//! 3. Replace `dispatch` body's TODO with an actual `launch_*` call
//!    threading the stream pointer through (every existing `launch_*`
//!    already accepts a `CudaStream` — the kernels are stream-ready,
//!    the caller just hard-codes `ptr::null_mut()` today).
//! 4. Replace `sync` body's TODO with `cudaStreamSynchronize(stream)`.
//! 5. Wire pinned-memory allocations into the host-side buffers fed to
//!    each kernel (separate sprint; ndarray's allocator doesn't pin).
//!
//! ## Op kinds we'd pipeline first
//!
//!   * `cell_forward` — single biggest CUDA call per cycle (per-cell)
//!   * `mamba_step` — SSM compute, fully independent per cell
//!   * `ltc_eval`   — LTC neuron continuous-time integration
//!   * `attention`  — MoE routing has independent expert dispatches
//!
//! For now this module just records what would have been dispatched and
//! pretends to sync — useful as a measurement scaffold and to verify the
//! call-site refactors stay clean while the FFI bits land later.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;

/// Default number of CUDA streams. Three is a typical good balance for the
/// kinds of small fixed-shape kernels Polaris uses (cell forward, Mamba step,
/// LTC integration) — enough to overlap two GPU ops with one CPU prep at a
/// time, while keeping the in-flight-ops bookkeeping shallow.
pub const DEFAULT_STREAM_COUNT: usize = 3;

/// Environment variable that toggles the pipeline on/off without rebuild.
/// `=1` enables; absent or `=0` disables. Default ON when the env is unset
/// so the architect can opt out from the wrapper itself by setting `=0`.
pub const ENV_ENABLE: &str = "CUDA_PIPELINE_ENABLE";

/// One in-flight GPU op. Keyed by `op_id` (a monotonic counter); the stream
/// it was dispatched on is recorded so future drain-pressure heuristics can
/// pick the least-loaded stream first.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PendingGpuOp {
    /// Monotonic, unique within this pipeline instance.
    pub op_id: u64,
    /// Which CUDA stream this op was dispatched on.
    pub stream_idx: usize,
    /// Short tag — `"cell_forward"`, `"mamba_step"`, `"ltc_eval"`, …
    /// Used for telemetry only; the real FFI dispatch site already knows
    /// which kernel to launch from its own call path.
    pub op_kind: String,
    /// Cycle at which `dispatch()` was called.
    pub dispatched_at_cycle: usize,
    /// Cycle by which this op is expected to be complete based on the
    /// op_kind's typical latency. Heuristic only — `sync()` is what really
    /// confirms completion.
    pub estimated_complete_cycle: usize,
}

/// Skeleton CUDA-async pipeline. Today it only records dispatches and pretends
/// to sync; with the FFI work landed it will manage `stream_count` real
/// `cudaStream_t` handles. The struct shape is stable so substrate's call sites
/// can wire it now without churning later.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaAsyncPipeline {
    /// Master switch. Defaults read from `CUDA_PIPELINE_ENABLE` env via
    /// [`CudaAsyncPipeline::new`]; an explicit `=0` disables. Tests
    /// construct via `default()` which is always enabled, then flip
    /// `enabled = false` to verify the disabled-path is a no-op.
    pub enabled: bool,

    /// How many parallel CUDA streams the real implementation would create.
    /// Three is the default; the Rust-side bookkeeping enforces nothing
    /// stronger than `stream_count >= 1`.
    pub stream_count: usize,

    /// Ops dispatched but not yet observed complete.
    pub in_flight_ops: VecDeque<PendingGpuOp>,

    /// Drain-pressure cap — once this many ops are in flight, callers
    /// are expected to call `sync()` on the oldest before dispatching more.
    /// Defaults to `stream_count + 1` so there is always at least one slot
    /// of headroom for last-microsecond CPU prep.
    pub max_in_flight: usize,

    /// Lifetime counters for telemetry / dashboards.
    pub total_ops_dispatched: u64,
    pub total_ops_completed: u64,

    /// Rolling estimate of nanoseconds saved by overlapping. Zero in the
    /// skeleton; the real implementation populates it via measured deltas.
    pub mean_overlap_savings_ns: f64,

    /// Next op id to hand out. Wrap-safe (u64), monotonic.
    pub next_op_id: u64,

    /// Stream cursor — next dispatch picks the stream at this index, then
    /// advances. Cheap round-robin policy; with measured load the real
    /// implementation would pick the least-loaded stream first.
    pub next_stream_idx: usize,
}

impl Default for CudaAsyncPipeline {
    fn default() -> Self {
        Self {
            enabled: true,
            stream_count: DEFAULT_STREAM_COUNT,
            in_flight_ops: VecDeque::with_capacity(DEFAULT_STREAM_COUNT + 1),
            max_in_flight: DEFAULT_STREAM_COUNT + 1,
            total_ops_dispatched: 0,
            total_ops_completed: 0,
            mean_overlap_savings_ns: 0.0,
            next_op_id: 1,
            next_stream_idx: 0,
        }
    }
}

impl CudaAsyncPipeline {
    /// New pipeline with default stream count, reading the env-var to set
    /// `enabled`. Default ON when env absent; explicit `=0` disables.
    pub fn new() -> Self {
        let enabled = match std::env::var(ENV_ENABLE).ok().as_deref() {
            Some("0") | Some("false") | Some("off") => false,
            _ => true,
        };
        let mut me = Self::default();
        me.enabled = enabled;
        me
    }

    /// Construct with a custom stream count. `count` is clamped to `>= 1`.
    /// Useful for tests + future architect-driven tuning.
    pub fn with_streams(count: usize) -> Self {
        let count = count.max(1);
        Self {
            stream_count: count,
            max_in_flight: count + 1,
            in_flight_ops: VecDeque::with_capacity(count + 1),
            ..Self::default()
        }
    }

    /// Heuristic typical latency in **cycles** for a given op kind.
    /// Used to populate `estimated_complete_cycle` so `try_complete()`
    /// can return without an FFI roundtrip in the skeleton path.
    ///
    /// The real implementation would replace this with a measured EMA
    /// from `sync()` timings; for now the values are conservative ranges
    /// gleaned from polaris_kernels.cu micro-benchmarks the architect
    /// shared in `AUDIT_2026_05_11.md`.
    pub fn typical_latency_cycles(op_kind: &str) -> usize {
        match op_kind {
            "cell_forward" => 2,
            "mamba_step" => 3,
            "ltc_eval" => 1,
            "attention" => 2,
            "moe_route" => 2,
            _ => 2,
        }
    }

    /// Dispatch a GPU op, return its `op_id`. Non-blocking.
    ///
    /// **Skeleton behaviour**: pushes a PendingGpuOp into `in_flight_ops`
    /// and increments counters. Returns 0 if the pipeline is disabled
    /// (callers should fall back to the synchronous path on `0`).
    ///
    /// **Real behaviour (TODO)**: round-robin pick a stream, call the
    /// matching `launch_*` function in `cuda_bridge.rs` threading the
    /// stream pointer, push the PendingGpuOp, return the id.
    pub fn dispatch(&mut self, cycle: usize, op_kind: &str) -> u64 {
        if !self.enabled {
            return 0;
        }
        let stream_idx = self.next_stream_idx % self.stream_count.max(1);
        self.next_stream_idx = self.next_stream_idx.wrapping_add(1);

        let op_id = self.next_op_id;
        self.next_op_id = self.next_op_id.wrapping_add(1).max(1); // skip 0

        let latency = Self::typical_latency_cycles(op_kind);
        let pending = PendingGpuOp {
            op_id,
            stream_idx,
            op_kind: op_kind.to_string(),
            dispatched_at_cycle: cycle,
            estimated_complete_cycle: cycle.saturating_add(latency),
        };
        self.in_flight_ops.push_back(pending);
        self.total_ops_dispatched = self.total_ops_dispatched.saturating_add(1);

        // Drain pressure: drop the oldest "complete" op if we have grown
        // past max_in_flight without anyone reaping. In the real impl
        // this branch would force a `cudaStreamSynchronize` on the head.
        while self.in_flight_ops.len() > self.max_in_flight {
            if let Some(head) = self.in_flight_ops.pop_front() {
                self.total_ops_completed = self.total_ops_completed.saturating_add(1);
                // No real timing data — keep mean unchanged.
                let _ = head;
            }
        }

        op_id
    }

    /// Block until op_id completes. Returns the elapsed nanoseconds the
    /// caller spent waiting.
    ///
    /// **Skeleton behaviour**: removes the matching entry from the in-flight
    /// queue and returns a small constant (representing "wait was zero, the
    /// op was already done by the time we got here"). Updates the running
    /// `total_ops_completed`. Returns 0 ns if the op_id is unknown — that
    /// way callers don't double-count.
    ///
    /// **Real behaviour (TODO)**: `cudaStreamSynchronize(streams[op.stream_idx])`,
    /// measure wall-clock around the sync call, return the elapsed time and
    /// update `mean_overlap_savings_ns` via EMA.
    pub fn sync(&mut self, op_id: u64) -> u64 {
        if !self.enabled || op_id == 0 {
            return 0;
        }
        let start = Instant::now();
        let pos = self.in_flight_ops.iter().position(|o| o.op_id == op_id);
        match pos {
            Some(idx) => {
                self.in_flight_ops.remove(idx);
                self.total_ops_completed = self.total_ops_completed.saturating_add(1);
                start.elapsed().as_nanos().min(u64::MAX as u128) as u64
            }
            None => 0,
        }
    }

    /// Poll completion without blocking. Returns `Some(elapsed_ns)` if the
    /// op is observed complete (heuristic in skeleton mode, real `cudaEvent`
    /// query in production), `None` if still pending.
    ///
    /// **Skeleton heuristic**: an op is "complete" if its
    /// `estimated_complete_cycle` is in the past at the given `now_cycle`.
    /// Callers that don't pass a cycle should use `sync()` instead.
    pub fn try_complete(&mut self, op_id: u64) -> Option<u64> {
        if !self.enabled || op_id == 0 {
            return None;
        }
        let pos = self.in_flight_ops.iter().position(|o| o.op_id == op_id)?;
        // In the skeleton we don't have a "now cycle" without the caller.
        // Treat as complete unconditionally so test/integration paths can
        // exercise the reaping branch; real FFI will use cudaEventQuery.
        self.in_flight_ops.remove(pos);
        self.total_ops_completed = self.total_ops_completed.saturating_add(1);
        Some(0)
    }

    /// Poll completion against a known cycle. Returns `Some(elapsed_ns)`
    /// only if the op's estimated completion cycle is in the past.
    ///
    /// This is the variant cell-step code should use during phase B observer
    /// scheduling: callers know `cycle` and can avoid a blocking sync.
    pub fn try_complete_at(&mut self, op_id: u64, now_cycle: usize) -> Option<u64> {
        if !self.enabled || op_id == 0 {
            return None;
        }
        let pos = self.in_flight_ops.iter().position(|o| o.op_id == op_id)?;
        let op = &self.in_flight_ops[pos];
        if op.estimated_complete_cycle > now_cycle {
            return None;
        }
        self.in_flight_ops.remove(pos);
        self.total_ops_completed = self.total_ops_completed.saturating_add(1);
        Some(0)
    }

    /// Number of ops currently in flight across all streams.
    pub fn pending_count(&self) -> usize {
        self.in_flight_ops.len()
    }

    /// True iff dispatching another op would push past `max_in_flight`.
    /// Callers can use this to back off and let the streams drain.
    pub fn at_capacity(&self) -> bool {
        self.in_flight_ops.len() >= self.max_in_flight
    }

    /// Block until every pending op completes. Returns total nanoseconds
    /// spent waiting. Convenience for end-of-cycle barrier semantics.
    pub fn drain_all(&mut self) -> u64 {
        let mut total: u64 = 0;
        while let Some(op) = self.in_flight_ops.pop_front() {
            let _ = op;
            self.total_ops_completed = self.total_ops_completed.saturating_add(1);
            total = total.saturating_add(1);
        }
        total
    }

    /// Update the running mean savings estimate via simple EMA. The real
    /// FFI integration would call this each `sync()` with the measured
    /// (serial_baseline_ns - actual_wait_ns) delta.
    pub fn record_savings_ns(&mut self, savings_ns: f64) {
        // EMA alpha 0.1 — recent samples dominate, but old data isn't
        // immediately forgotten.
        if self.total_ops_completed <= 1 {
            self.mean_overlap_savings_ns = savings_ns;
        } else {
            self.mean_overlap_savings_ns = 0.9 * self.mean_overlap_savings_ns + 0.1 * savings_ns;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Sprint #257 Omega Transition — Real CUDA Stream Pool
// ═══════════════════════════════════════════════════════════════════════════════
//
// The original `CudaAsyncPipeline` (above) is a skeleton — its `dispatch`/`sync`
// methods don't actually call CUDA. To preserve substrate's `polaris_state.json`
// serialization layout, we introduce real streams as a **separate** companion
// struct `RealCudaStreams` (non-serialized, lifetime-managed) that the Organism
// can hold alongside CudaAsyncPipeline.
//
// Pattern of use:
//   - CudaAsyncPipeline tracks bookkeeping (op_id, stream_idx, latency estimates)
//   - RealCudaStreams holds the actual `cudaStream_t` handles
//   - At dispatch: pipeline assigns stream_idx; caller threads RealStreams[idx]
//     into the launch_* FFI call
//   - At sync: caller passes RealStreams[idx] into stream_synchronize FFI
//
// `RealCudaStreams::new(N)` creates N streams; Drop destroys them. The struct
// is feature-gated on `cuda_streams` so the existing binary builds unchanged.

#[cfg(feature = "cuda_streams")]
pub mod real_streams {
    //! Real CUDA stream lifetime management for Omega Transition.

    use crate::cuda_bridge::cuda_ffi::PolarisKernels;

    /// Opaque CUDA stream handle wrapped к allow Send/Sync.
    /// The pointer itself is not shared across threads — each thread that
    /// uses a stream must coordinate via the pipeline's bookkeeping. Send/Sync
    /// is asserted because CUDA streams are thread-safe at the API level.
    pub struct StreamHandle(*mut std::ffi::c_void);

    // SAFETY: cudaStream_t is internally thread-safe per CUDA documentation.
    // The wrapper does not provide concurrent access primitives — callers
    // serialize use via pipeline's stream_idx round-robin.
    unsafe impl Send for StreamHandle {}
    unsafe impl Sync for StreamHandle {}

    impl StreamHandle {
        /// Raw pointer access. Caller must ensure stream is alive.
        pub fn raw(&self) -> *mut std::ffi::c_void {
            self.0
        }

        /// True if stream creation succeeded (non-null).
        pub fn is_valid(&self) -> bool {
            !self.0.is_null()
        }
    }

    /// Pool of real CUDA streams, lifetime-managed.
    ///
    /// On `new(N)`, creates N streams via `cudaStreamCreate`. On Drop, destroys
    /// all streams. Use `get(idx)` к access a stream for dispatching kernels.
    ///
    /// Robust к partial-allocation failure: if stream N fails creation, returns
    /// pool of streams 0..N-1; caller can `len()` to verify.
    pub struct RealCudaStreams {
        streams: Vec<StreamHandle>,
    }

    impl RealCudaStreams {
        /// Create a pool of N CUDA streams. Returns pool — may be shorter
        /// than N if creation failed; check `len()`.
        pub fn new(count: usize) -> Self {
            let mut streams = Vec::with_capacity(count);
            for _ in 0..count {
                let raw = unsafe { PolarisKernels::stream_create() };
                let handle = StreamHandle(raw);
                if handle.is_valid() {
                    streams.push(handle);
                } else {
                    eprintln!(
                        "[CUDA-STREAMS] cudaStreamCreate failed (got {} of {})",
                        streams.len(),
                        count
                    );
                    break;
                }
            }
            Self { streams }
        }

        /// Number of successfully created streams.
        pub fn len(&self) -> usize {
            self.streams.len()
        }

        /// True if pool is empty.
        pub fn is_empty(&self) -> bool {
            self.streams.is_empty()
        }

        /// Get raw stream pointer at index, or `None` if out-of-bounds.
        ///
        /// Sprint #12.1 PTX-rest — switched к `Option` so callers can
        /// distinguish a missing pool slot from a default-stream null.
        /// For the historical raw-pointer behaviour (null on OOB) use
        /// `get_raw`.
        pub fn get(&self, idx: usize) -> Option<*mut std::ffi::c_void> {
            self.streams.get(idx).map(|h| h.raw())
        }

        /// Backward-compatible variant of `get` — returns null pointer
        /// when `idx` is out of bounds. Existing call sites (synchronize,
        /// query, FFI launch_*) использовали this nul-on-OOB convention
        /// because CUDA treats null `cudaStream_t` as the default stream.
        pub fn get_raw(&self, idx: usize) -> *mut std::ffi::c_void {
            self.streams
                .get(idx)
                .map(|h| h.raw())
                .unwrap_or(std::ptr::null_mut())
        }

        /// Borrow the entire underlying stream pointer slice. Useful для
        /// multi-stream dispatch where каллер wants к round-robin или
        /// pair (organism_idx → stream_ptr) deterministically.
        ///
        /// Sprint #12.1 PTX-rest — allocates fresh Vec each call (cheap для
        /// pools of 3-16 streams). Returning `&[StreamHandle]` directly
        /// would expose the StreamHandle wrapper to dependents that should
        /// only see raw `*mut c_void`.
        pub fn all(&self) -> Vec<*mut std::ffi::c_void> {
            self.streams.iter().map(|h| h.raw()).collect()
        }

        /// Block until all work on stream `idx` completes. Returns 0 on success.
        pub fn synchronize(&self, idx: usize) -> i32 {
            let ptr = self.get_raw(idx);
            if ptr.is_null() {
                return -1;
            }
            unsafe { PolarisKernels::stream_synchronize(ptr) }
        }

        /// Non-blocking query on stream `idx`. 0 = idle, 600 = pending, other = error.
        pub fn query(&self, idx: usize) -> i32 {
            let ptr = self.get_raw(idx);
            if ptr.is_null() {
                return -1;
            }
            unsafe { PolarisKernels::stream_query(ptr) }
        }

        /// Block until ALL streams в pool are idle.
        pub fn synchronize_all(&self) -> Vec<i32> {
            self.streams
                .iter()
                .map(|h| unsafe { PolarisKernels::stream_synchronize(h.raw()) })
                .collect()
        }
    }

    impl Drop for RealCudaStreams {
        fn drop(&mut self) {
            for handle in self.streams.drain(..) {
                if handle.is_valid() {
                    unsafe { PolarisKernels::stream_destroy(handle.raw()) };
                }
            }
        }
    }
}

#[cfg(feature = "cuda_streams")]
pub use real_streams::RealCudaStreams;

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_returns_op_id() {
        // Skeleton sanity: a successful dispatch returns a non-zero monotonic
        // id and increments the lifetime counter.
        let mut p = CudaAsyncPipeline::default();
        let id1 = p.dispatch(100, "cell_forward");
        let id2 = p.dispatch(101, "mamba_step");
        assert_ne!(id1, 0, "dispatch must return a non-zero op_id when enabled");
        assert_ne!(id2, 0);
        assert!(id2 > id1, "op_ids must be monotonic");
        assert_eq!(p.total_ops_dispatched, 2);
        assert_eq!(p.pending_count(), 2);
    }

    #[test]
    fn sync_returns_elapsed() {
        // sync() must consume the matching pending op and return elapsed ns.
        let mut p = CudaAsyncPipeline::default();
        let id = p.dispatch(0, "cell_forward");
        assert_eq!(p.pending_count(), 1);
        let elapsed = p.sync(id);
        assert!(
            elapsed < 1_000_000,
            "skeleton sync should be near-instant, got {}ns",
            elapsed
        );
        assert_eq!(
            p.pending_count(),
            0,
            "synced op must be removed from in-flight queue"
        );
        assert_eq!(p.total_ops_completed, 1);
    }

    #[test]
    fn sync_unknown_op_id_is_zero() {
        // Defensive: unknown id must not blow up nor double-count.
        let mut p = CudaAsyncPipeline::default();
        let elapsed = p.sync(99_999);
        assert_eq!(elapsed, 0);
        assert_eq!(p.total_ops_completed, 0);
    }

    #[test]
    fn pending_count_tracks_in_flight() {
        // Dispatch 3, sync 1, count goes to 2.
        let mut p = CudaAsyncPipeline::default();
        let _a = p.dispatch(0, "cell_forward");
        let b = p.dispatch(0, "mamba_step");
        let _c = p.dispatch(0, "ltc_eval");
        assert_eq!(p.pending_count(), 3);
        let _ = p.sync(b);
        assert_eq!(p.pending_count(), 2);
    }

    #[test]
    fn drain_pressure_pops_oldest_at_capacity() {
        // With max_in_flight=2 and three dispatches, the oldest must be
        // force-reaped on the third dispatch.
        let mut p = CudaAsyncPipeline::with_streams(1);
        // stream_count=1 → max_in_flight=2
        assert_eq!(p.max_in_flight, 2);
        let id1 = p.dispatch(0, "cell_forward");
        let id2 = p.dispatch(0, "cell_forward");
        let id3 = p.dispatch(0, "cell_forward");
        // After three dispatches, only two should remain pending.
        assert_eq!(p.pending_count(), 2);
        // sync on the force-reaped id is a no-op returning 0.
        let elapsed = p.sync(id1);
        assert_eq!(elapsed, 0, "force-reaped id must return 0 from sync");
        // The remaining two ids should still be live.
        assert!(p.in_flight_ops.iter().any(|o| o.op_id == id2));
        assert!(p.in_flight_ops.iter().any(|o| o.op_id == id3));
    }

    #[test]
    fn serde_round_trip() {
        // ARP serde must preserve counters + pending ops so a substrate
        // mid-pipeline at restart doesn't lose its in-flight bookkeeping.
        let mut p = CudaAsyncPipeline::default();
        let _ = p.dispatch(10, "cell_forward");
        let _ = p.dispatch(11, "mamba_step");
        p.record_savings_ns(123_456.0);

        let json = serde_json::to_string(&p).expect("serialise");
        let back: CudaAsyncPipeline = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back.total_ops_dispatched, 2);
        assert_eq!(back.pending_count(), 2);
        assert!((back.mean_overlap_savings_ns - 123_456.0).abs() < 1e-6);
        // stream_count + max_in_flight are also preserved.
        assert_eq!(back.stream_count, DEFAULT_STREAM_COUNT);
        assert_eq!(back.max_in_flight, DEFAULT_STREAM_COUNT + 1);
    }

    #[test]
    fn disabled_pipeline_dispatch_is_zero() {
        // When the pipeline is disabled, dispatch returns 0 and records
        // nothing — caller falls back to the synchronous path.
        let mut p = CudaAsyncPipeline::default();
        p.enabled = false;
        let id = p.dispatch(0, "cell_forward");
        assert_eq!(id, 0, "disabled dispatch must return 0");
        assert_eq!(p.total_ops_dispatched, 0);
        assert_eq!(p.pending_count(), 0);
    }

    #[test]
    fn try_complete_at_respects_estimated_cycle() {
        // Op dispatched at cycle 0 with cell_forward (2-cycle latency).
        // Probe at cycle 1 → still pending. Probe at cycle 3 → complete.
        let mut p = CudaAsyncPipeline::default();
        let id = p.dispatch(0, "cell_forward");
        assert!(
            p.try_complete_at(id, 1).is_none(),
            "op must be pending before estimated completion cycle"
        );
        // Op should still be in flight.
        assert_eq!(p.pending_count(), 1);
        let res = p.try_complete_at(id, 3);
        assert!(res.is_some(), "op should be reapable past completion cycle");
        assert_eq!(p.pending_count(), 0);
    }

    #[test]
    fn at_capacity_signals_back_pressure() {
        let mut p = CudaAsyncPipeline::with_streams(1);
        assert!(!p.at_capacity());
        let _ = p.dispatch(0, "cell_forward");
        let _ = p.dispatch(0, "cell_forward");
        assert!(
            p.at_capacity(),
            "after max_in_flight dispatches, at_capacity must be true"
        );
    }

    #[test]
    fn drain_all_clears_pending() {
        let mut p = CudaAsyncPipeline::default();
        for _ in 0..5 {
            let _ = p.dispatch(0, "cell_forward");
        }
        // drain_pressure may have already trimmed past max_in_flight=4.
        let drained_before = p.pending_count();
        let drained = p.drain_all();
        assert_eq!(drained as usize, drained_before);
        assert_eq!(p.pending_count(), 0);
    }

    #[test]
    fn record_savings_ema_smooths() {
        let mut p = CudaAsyncPipeline::default();
        // First completion seeds the EMA exactly.
        p.total_ops_completed = 1;
        p.record_savings_ns(1_000.0);
        assert!((p.mean_overlap_savings_ns - 1_000.0).abs() < 1e-6);
        // Second sample is averaged in.
        p.total_ops_completed = 2;
        p.record_savings_ns(2_000.0);
        // 0.9 * 1000 + 0.1 * 2000 = 1100
        assert!((p.mean_overlap_savings_ns - 1_100.0).abs() < 1e-6);
    }

    #[test]
    fn with_streams_clamps_to_at_least_one() {
        let p = CudaAsyncPipeline::with_streams(0);
        assert_eq!(p.stream_count, 1, "with_streams(0) must clamp to 1");
        assert_eq!(p.max_in_flight, 2);
    }

    #[test]
    fn typical_latency_known_and_default() {
        // Known op kinds get the table value; unknown gets the default 2.
        assert_eq!(CudaAsyncPipeline::typical_latency_cycles("cell_forward"), 2);
        assert_eq!(CudaAsyncPipeline::typical_latency_cycles("mamba_step"), 3);
        assert_eq!(CudaAsyncPipeline::typical_latency_cycles("ltc_eval"), 1);
        assert_eq!(
            CudaAsyncPipeline::typical_latency_cycles("anything_else"),
            2
        );
    }
}
