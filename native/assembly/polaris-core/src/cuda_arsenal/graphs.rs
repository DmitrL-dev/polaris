//! cuda_arsenal/graphs.rs — CUDA Graphs wrapper для substrate's cycle pipeline.
//!
//! Phase 5.1 of Sprint #257 Omega Transition; Phase 12 activation (Заречный).
//! Eliminates per-kernel launch overhead в substrate's hot path. Typical
//! speedup 2-5× over individual kernel launches.
//!
//! # Background
//!
//! Substrate's cycle invokes 10-20 separate CUDA kernels in sequence. Each
//! `cudaLaunchKernel` call carries ~5 µs of host-side overhead: argument
//! marshalling, dependency tracking, parameter validation. Across a 20-kernel
//! cycle that's ~100 µs of *pure overhead* — cheap absolutely, но meaningful
//! at 4 cycles/min × 1440 min/day × ... it compounds.
//!
//! CUDA Graphs solve this by recording the launch sequence once, then replaying
//! it as a single submit. The driver pre-validates the graph, pre-resolves
//! kernel arguments, and the replay path bypasses per-launch bookkeeping
//! entirely. Substrate's recurring cycle is a textbook use case.
//!
//! # Phase 12 architecture (Заречный)
//!
//! Substrate now owns её own non-blocking CUDA stream (created in
//! `cuda/cuda_graph_wrap.cu::cuda_graph_capture_begin`). This sidesteps
//! burn-cuda's opaque primary-stream handle — substrate captures and
//! replays on her stream без any synchronization with burn's stream pool
//! (the `cudaStreamNonBlocking` flag lets the hardware scheduler interleave
//! both freely).
//!
//! # Lifecycle
//!
//! ```text
//!   First cycle:    begin_capture (creates stream) → kernels launch
//!                   → end_capture → instantiate → launch
//!   Cycle N+1:                                                  launch (replay)
//!   d_model change: invalidate() → next cycle re-captures (new stream)
//! ```
//!
//! # Safety contract
//!
//! 1. **Graphs capture *parameter values*, not pointer contents.** If substrate
//!    re-allocates `h` (HAP-FORCE growth → new device pointer), the captured
//!    graph still holds the *old* pointer. Caller MUST invalidate on any
//!    structural change.
//! 2. **Stream capture is exclusive.** Only one concurrent capture per stream.
//!    Other threads must not enqueue work on the capturing stream.
//! 3. **`ThreadLocal` mode used in the wrapper** — only launches issued from
//!    this thread on this stream get recorded. burn-cuda's worker pool can
//!    continue launching on other streams без interference.
//!
//! # FFI dependency
//!
//! All functions in `cuda_bridge.rs::cuda_ffi` (`cuda_graphs` feature gate):
//!
//! ```ignore
//!   fn cuda_graph_capture_begin(out_stream: *mut *mut c_void) -> c_int;
//!   fn cuda_graph_capture_end(stream, out_graph) -> c_int;
//!   fn cuda_graph_instantiate(graph, out_exec) -> c_int;
//!   fn cuda_graph_launch(exec, stream) -> c_int;
//!   fn cuda_graph_destroy(exec, graph, stream) -> c_int;
//!   fn cuda_stream_sync(stream) -> c_int;
//! ```

#![cfg(feature = "cuda_graphs")]
#![allow(clippy::missing_safety_doc)]

use std::ffi::c_void;
use std::os::raw::c_int;
use std::ptr;

// ─────────────────────────────────────────────────────────────────────────────
// FFI surface
// ─────────────────────────────────────────────────────────────────────────────
//
// On builds with `cuda-kernels` enabled (which `cuda_graphs` implies via
// Cargo's feature graph), we route к the wrappers exposed by
// `cuda_bridge.rs::cuda_ffi`. Those wrap CUDA Runtime API + the conditional
// node helpers in `cuda/cuda_graph_wrap.cu`.
//
// Build-without-CUDA fallback: returns `cudaErrorNotSupported` (801) so
// `cargo test` still works without an installed toolkit. This is also the
// path exercised by the unit-tests below (no GPU touch).

#[cfg(feature = "cuda-kernels")]
mod ffi {
    use std::ffi::c_void;
    use std::os::raw::c_int;

    pub use crate::cuda_bridge::cuda_ffi::{
        cuda_graph_capture_begin, cuda_graph_capture_end, cuda_graph_destroy,
        cuda_graph_instantiate, cuda_graph_launch, cuda_graph_supports_conditionals,
        cuda_graph_wrap_while_iters, cuda_stream_destroy_nb, cuda_stream_sync,
    };

    // Test-helpers (only compiled when cuda-kernels feature is on; their
    // .cu launchers live in `cuda/cuda_graph_wrap.cu`).
    pub use crate::cuda_bridge::cuda_ffi::{
        cuda_graph_test_launch_inc_direct, cuda_graph_test_record_inc,
    };

    // Unused-import guard so this module compiles regardless of what's
    // referenced downstream.
    #[allow(dead_code)]
    pub const ERR_NOT_SUPPORTED: c_int = 801;
    #[allow(dead_code)]
    pub fn _unused_void(_p: *mut c_void) {}
}

#[cfg(not(feature = "cuda-kernels"))]
#[allow(non_snake_case, unused_variables, dead_code)]
mod ffi {
    use std::ffi::c_void;
    use std::os::raw::c_int;

    pub const ERR_NOT_SUPPORTED: c_int = 801;

    pub unsafe fn cuda_graph_capture_begin(out_stream: *mut *mut c_void) -> c_int {
        if !out_stream.is_null() {
            *out_stream = std::ptr::null_mut();
        }
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_graph_capture_end(
        _stream: *mut c_void,
        out_graph: *mut *mut c_void,
    ) -> c_int {
        if !out_graph.is_null() {
            *out_graph = std::ptr::null_mut();
        }
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_graph_instantiate(_graph: *mut c_void, out_exec: *mut *mut c_void) -> c_int {
        if !out_exec.is_null() {
            *out_exec = std::ptr::null_mut();
        }
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_graph_launch(_exec: *mut c_void, _stream: *mut c_void) -> c_int {
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_graph_destroy(
        _exec: *mut c_void,
        _graph: *mut c_void,
        _stream: *mut c_void,
    ) -> c_int {
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_stream_destroy_nb(_stream: *mut c_void) -> c_int {
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_stream_sync(_stream: *mut c_void) -> c_int {
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_graph_supports_conditionals() -> c_int {
        0
    }
    pub unsafe fn cuda_graph_wrap_while_iters(
        _base: *mut c_void,
        _max_iters: c_int,
        _iter_counter_d: *mut c_int,
        out_wrapped: *mut *mut c_void,
    ) -> c_int {
        if !out_wrapped.is_null() {
            *out_wrapped = std::ptr::null_mut();
        }
        ERR_NOT_SUPPORTED
    }
    pub unsafe fn cuda_graph_test_record_inc(_stream: *mut c_void, _counter_d: *mut c_int) {}
    pub unsafe fn cuda_graph_test_launch_inc_direct(_stream: *mut c_void, _counter_d: *mut c_int) {}
}

// ─────────────────────────────────────────────────────────────────────────────
// Public types
// ─────────────────────────────────────────────────────────────────────────────

/// Stream capture mode для recording kernel sequences.
///
/// Phase 12 (Заречный): preserved as a public enum для backward-compat with
/// existing call-sites that may pass a mode hint. The wrap implementation
/// always uses `ThreadLocal` internally (set by `cuda_graph_capture_begin`
/// in the .cu wrapper) — this is the strongest correctness guarantee
/// available без serializing against burn-cuda's stream pool.
///
/// Mirrors `cudaStreamCaptureMode` enum values from `cuda_runtime_api.h`:
///   - `Global`      = 0
///   - `ThreadLocal` = 1
///   - `Relaxed`     = 2
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum CaptureMode {
    /// Captures all launches on the stream from any thread (broadest).
    Global = 0,
    /// Captures only launches on the stream from the calling thread.
    ThreadLocal = 1,
    /// Allows operations that would otherwise abort capture (events, etc.).
    Relaxed = 2,
}

impl Default for CaptureMode {
    fn default() -> Self {
        // ThreadLocal matches what `cuda_graph_capture_begin` uses inside
        // `cuda/cuda_graph_wrap.cu`. Stating it explicitly here keeps the
        // Rust-side default consistent с the C-side default.
        CaptureMode::ThreadLocal
    }
}

/// Opaque CUDA graph handle (`cudaGraph_t`).
///
/// Holds the recorded but not-yet-instantiated graph description. Cheap to
/// destroy; expensive transformations happen в `instantiate()`.
pub struct CudaGraph(*mut c_void);

// SAFETY: cudaGraph_t is owned by exactly one Rust value at a time; the
// destructor runs only once. CUDA's graph objects are thread-safe для
// concurrent *reads* / instantiations, which is all we need across threads.
unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

/// Opaque CUDA graph executable handle (`cudaGraphExec_t`, optimized form).
///
/// This is the launchable artifact. Multiple `CudaGraphExec` instances can be
/// derived from the same `CudaGraph` for parallel replay on different streams.
pub struct CudaGraphExec(*mut c_void);

// SAFETY: same rationale as CudaGraph. cudaGraphLaunch is documented thread-safe
// when launches target distinct streams; for shared-stream cases the caller
// serializes externally.
unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraph {
    /// Capture a graph on substrate's own non-blocking stream. Returns the
    /// stream handle the caller should use для recording kernel launches.
    ///
    /// Phase 12 (Заречный): replaces the old `begin_capture(stream)` API.
    /// The wrapper creates a fresh `cudaStreamNonBlocking` stream и opens
    /// capture in `ThreadLocal` mode; both happen в the .cu helper.
    ///
    /// # Safety
    ///
    /// - Caller takes ownership of the returned stream pointer. The matching
    ///   `end_capture_owned` call returns the captured graph и leaves the
    ///   stream live (caller uses it для replay). Eventually the stream is
    ///   destroyed via `CudaGraphExec::destroy_with_stream` or the bundled
    ///   `ReusableCycleGraph` drop path.
    pub unsafe fn begin_capture_owned() -> Result<*mut c_void, i32> {
        let mut stream: *mut c_void = ptr::null_mut();
        let rc = ffi::cuda_graph_capture_begin(&mut stream as *mut *mut c_void);
        if rc == 0 && !stream.is_null() {
            Ok(stream)
        } else {
            Err(if rc != 0 { rc } else { -2 })
        }
    }

    /// End capture on the substrate's owned stream. Stream remains live.
    pub unsafe fn end_capture_owned(stream: *mut c_void) -> Result<Self, i32> {
        if stream.is_null() {
            return Err(-1);
        }
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = ffi::cuda_graph_capture_end(stream, &mut raw as *mut *mut c_void);
        if rc == 0 && !raw.is_null() {
            Ok(CudaGraph(raw))
        } else {
            Err(if rc != 0 { rc } else { -2 })
        }
    }

    /// Instantiate graph к executable form. After this, graph is optimized
    /// and ready for fast replay.
    ///
    /// This is the *expensive* call — pre-resolves arguments, performs node
    /// fusion where possible, validates dependencies. Call it once per
    /// capture, replay `launch()` cheaply.
    pub fn instantiate(&self) -> Result<CudaGraphExec, i32> {
        if self.0.is_null() {
            return Err(-1);
        }
        let mut exec: *mut c_void = ptr::null_mut();
        let rc = unsafe { ffi::cuda_graph_instantiate(self.0, &mut exec as *mut *mut c_void) };
        if rc == 0 && !exec.is_null() {
            Ok(CudaGraphExec(exec))
        } else {
            Err(if rc != 0 { rc } else { -2 })
        }
    }

    /// Raw pointer access (for diagnostics / advanced node-level editing).
    pub fn raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // Pass null exec + null stream — wrap only frees the graph here.
            let rc = unsafe { ffi::cuda_graph_destroy(ptr::null_mut(), self.0, ptr::null_mut()) };
            if rc != 0 {
                eprintln!(
                    "[CUDA-GRAPHS] cuda_graph_destroy(graph-only) returned {}",
                    rc
                );
            }
            self.0 = ptr::null_mut();
        }
    }
}

impl CudaGraphExec {
    /// Launch the executable graph on a stream.
    ///
    /// # Safety
    ///
    /// - `stream` must be a valid `cudaStream_t`.
    /// - The graph must not be in the middle of an update.
    /// - Any device buffers referenced by captured nodes must still be live.
    pub unsafe fn launch(&self, stream: *mut c_void) -> Result<(), i32> {
        if self.0.is_null() || stream.is_null() {
            return Err(-1);
        }
        let rc = ffi::cuda_graph_launch(self.0, stream);
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Raw pointer access.
    pub fn raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // Pass null graph + null stream — wrap only frees the exec.
            let rc = unsafe { ffi::cuda_graph_destroy(self.0, ptr::null_mut(), ptr::null_mut()) };
            if rc != 0 {
                eprintln!(
                    "[CUDA-GRAPHS] cuda_graph_destroy(exec-only) returned {}",
                    rc
                );
            }
            self.0 = ptr::null_mut();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ReusableCycleGraph — substrate's hot-path wrapper
// ─────────────────────────────────────────────────────────────────────────────

/// Internal capture state for `ReusableCycleGraph`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureState {
    /// No capture in progress, no executable graph held.
    Idle,
    /// `begin_capture()` succeeded, awaiting `end_capture()`.
    Capturing,
    /// `end_capture()` + `instantiate()` succeeded, ready для `replay()`.
    Ready,
    /// Invalidated explicitly (or by error). Next `begin_capture()` resets к Capturing.
    Invalidated,
}

/// Reusable graph для substrate's recurring cycle pipeline.
///
/// Phase 12 (Заречный): substrate owns её non-blocking stream end-to-end.
/// `begin_capture` lazily creates the stream via `cuda_graph_capture_begin`
/// inside `cuda/cuda_graph_wrap.cu`. Stream lifetime is tied к the wrapper:
/// `Drop` calls `cuda_graph_destroy` which releases exec + graph + stream
/// atomically.
///
/// # Pattern of use
///
/// ```ignore
/// let mut graph = ReusableCycleGraph::new_owned();
///
/// // First cycle — capture
/// if !graph.is_ready() {
///     unsafe { graph.begin_capture()? };
///     // launch kernels on `graph.stream()` — substrate's own non-blocking stream
///     // e.g. polaris_kernels::launch_*(.., graph.stream())
///     unsafe { graph.end_capture()? };
/// }
///
/// // Subsequent cycles — replay
/// unsafe { graph.replay()? };
///
/// // d_model changed (HAP-FORCE growth)?
/// graph.invalidate();
/// ```
///
/// # Invalidation triggers
///
/// Caller MUST call `invalidate()` whenever any of:
///   - Substrate's `h` tensor reallocated (HAP-FORCE growth, ARP rebirth)
///   - Kernel grid/block dimensions change
///   - Any FFI launch argument's *pointer value* changes (note: this includes
///     all device buffers — graphs capture pointer values, not addressed memory)
///
/// Failure to invalidate produces silent corruption: replay launches kernels
/// against stale pointers, читая freed device memory.
pub struct ReusableCycleGraph {
    captured: Option<CudaGraphExec>,
    /// Substrate's own non-blocking stream. Created lazily on first
    /// `begin_capture` call. Destroyed by `Drop` impl below.
    stream: *mut c_void,
    /// True when `stream` was created via `cuda_graph_capture_begin` и
    /// должен be destroyed by `Drop`. False для legacy externally-owned
    /// streams. Set when `begin_capture` takes the own-stream path.
    stream_owned: bool,
    state: CaptureState,
    mode: CaptureMode,
    /// Diagnostic counters — capture count + replay count для observability.
    capture_count: u64,
    replay_count: u64,
}

// SAFETY: ReusableCycleGraph fully owns its stream/graph/exec lifetime
// (Phase 12 — Заречный). CudaGraphExec is Send+Sync. The raw stream pointer
// is treated as a *handle*; CUDA guarantees stream handles are valid across
// threads. The `Drop` impl ensures single-owner destruction order
// (exec → graph → stream).
unsafe impl Send for ReusableCycleGraph {}
unsafe impl Sync for ReusableCycleGraph {}

// Custom Clone — captured graphs and streams are *not* duplicated because
// each handle is uniquely owned. The clone returns a fresh, state-`Idle`
// wrapper that will create its own stream on the next `begin_capture`. This
// semantic is what `Organism::clone()` needs: a daughter organism inherits
// the structural hint (capture mode) но builds her own pipeline.
impl Clone for ReusableCycleGraph {
    fn clone(&self) -> Self {
        Self {
            captured: None,
            stream: ptr::null_mut(),
            stream_owned: false,
            state: CaptureState::Idle,
            mode: self.mode,
            capture_count: 0,
            replay_count: 0,
        }
    }
}

impl ReusableCycleGraph {
    /// Create new reusable graph that owns its stream. Stream is created
    /// lazily on first `begin_capture` so construction is cheap и can
    /// happen on a non-CUDA thread.
    ///
    /// Phase 12 (Заречный) — preferred constructor.
    pub fn new_owned() -> Self {
        Self {
            captured: None,
            stream: ptr::null_mut(),
            stream_owned: false, // set true on lazy stream creation
            state: CaptureState::Idle,
            mode: CaptureMode::default(),
            capture_count: 0,
            replay_count: 0,
        }
    }

    /// Legacy constructor — accepts an externally-owned stream pointer.
    /// Preserved для backward-compat with existing call-sites in
    /// `lifecycle.rs` that pass a null pointer (waiting для own-stream
    /// support). When `stream` is null, behaves identically к `new_owned()`
    /// и lazily creates substrate's own non-blocking stream on first
    /// capture. When `stream` is non-null, the wrap uses it as-is и
    /// will NOT destroy it on drop (the caller still owns it).
    pub fn new(stream: *mut c_void) -> Self {
        Self {
            captured: None,
            stream,
            stream_owned: false, // externally-supplied; never auto-destroy
            state: CaptureState::Idle,
            mode: CaptureMode::default(),
            capture_count: 0,
            replay_count: 0,
        }
    }

    /// Create new reusable graph with explicit capture mode. Stream is
    /// created lazily (own-stream mode).
    pub fn with_mode(stream: *mut c_void, mode: CaptureMode) -> Self {
        let mut g = Self::new(stream);
        g.mode = mode;
        g
    }

    /// True if graph is captured and executable. `replay()` is safe to call.
    pub fn is_ready(&self) -> bool {
        matches!(self.state, CaptureState::Ready) && self.captured.is_some()
    }

    /// True if currently mid-capture (between `begin_capture` and `end_capture`).
    pub fn is_capturing(&self) -> bool {
        matches!(self.state, CaptureState::Capturing)
    }

    /// Diagnostic: total number of capture sessions completed.
    pub fn capture_count(&self) -> u64 {
        self.capture_count
    }

    /// Diagnostic: total number of replays issued.
    pub fn replay_count(&self) -> u64 {
        self.replay_count
    }

    /// True if substrate owns the stream (and thus will destroy it on drop).
    /// Legacy callers that passed a stream pointer to `new()` do NOT own it
    /// from substrate's perspective; this method returns `false` для them.
    #[allow(dead_code)]
    fn owns_stream(&self) -> bool {
        // The own-stream invariant: `stream` was created via
        // `cuda_graph_capture_begin`, which only happens когда the caller
        // used `new_owned()` (which leaves stream null) или `new(ptr::null)`.
        // We track ownership через the `stream_owned` flag set by
        // `begin_capture`. Без the flag we conservatively assume external
        // ownership.
        self.stream_owned
    }

    /// Begin a new capture session. Caller then launches kernels via normal FFI
    /// using `self.stream()`.
    ///
    /// Phase 12 (Заречный): if the wrapper has no stream yet, lazily create
    /// it via `cuda_graph_capture_begin` (this is the new own-stream path).
    /// If a non-null stream was supplied at construction time, capture opens
    /// on that stream instead (legacy compatibility — falls back к null-driver
    /// behavior, expected to fail with cudart `cudaErrorInvalidValue`).
    ///
    /// # Errors
    ///
    /// - State error if already capturing or already ready (call `invalidate()` first).
    /// - CUDA error (numeric `cudaError_t`) wrapped в String if cudart fails.
    ///
    /// # Safety
    ///
    /// Caller guarantees no other thread launches work on `self.stream` until
    /// the matching `end_capture()` returns.
    pub unsafe fn begin_capture(&mut self) -> Result<(), String> {
        match self.state {
            CaptureState::Capturing => {
                return Err("ReusableCycleGraph: capture already in progress".into());
            }
            CaptureState::Ready => {
                return Err(
                    "ReusableCycleGraph: graph already ready; call invalidate() first".into(),
                );
            }
            CaptureState::Idle | CaptureState::Invalidated => {}
        }
        // Drop any previously-instantiated executable before re-capture.
        self.captured = None;

        if self.stream.is_null() {
            // Own-stream path (Phase 12). Wrapper creates the stream и opens
            // capture atomically.
            self.stream = CudaGraph::begin_capture_owned()
                .map_err(|rc| format!("cuda_graph_capture_begin failed: rc={}", rc))?;
            self.stream_owned = true;
        } else {
            // Legacy path: stream supplied by caller. We cannot use the
            // own-stream FFI here без leaking the existing stream, so we
            // route к the raw runtime API через a dedicated helper. This
            // path is intentionally minimal — substrate now prefers
            // `new_owned()`.
            return Err(format!(
                "ReusableCycleGraph: external stream {:p} no longer supported in Phase 12; \
                 use new_owned() to engage substrate's own non-blocking stream",
                self.stream
            ));
        }

        self.state = CaptureState::Capturing;
        Ok(())
    }

    /// End capture and instantiate executable graph.
    ///
    /// # Errors
    ///
    /// - State error if not currently capturing.
    /// - CUDA error wrapped в String if `end_capture` or `instantiate` fails.
    pub unsafe fn end_capture(&mut self) -> Result<(), String> {
        if self.state != CaptureState::Capturing {
            return Err(format!(
                "ReusableCycleGraph: end_capture called в state {:?}, expected Capturing",
                self.state
            ));
        }

        let graph = CudaGraph::end_capture_owned(self.stream).map_err(|rc| {
            // Roll state back so caller can retry.
            self.state = CaptureState::Invalidated;
            format!("cuda_graph_capture_end failed: rc={}", rc)
        })?;

        let exec = graph.instantiate().map_err(|rc| {
            self.state = CaptureState::Invalidated;
            format!("cuda_graph_instantiate failed: rc={}", rc)
        })?;
        // `graph` drops here — cudart docs state instantiated exec is independent
        // of the source graph, so this is correct и saves memory.

        self.captured = Some(exec);
        self.state = CaptureState::Ready;
        self.capture_count = self.capture_count.saturating_add(1);
        Ok(())
    }

    /// Replay the captured graph. Returns `Err` if not yet captured.
    ///
    /// This is the hot path — should be 1-2 µs of CPU + the GPU work.
    pub unsafe fn replay(&self) -> Result<(), String> {
        let exec = self.captured.as_ref().ok_or_else(|| {
            format!(
                "ReusableCycleGraph: replay called в state {:?}, no executable",
                self.state
            )
        })?;
        if self.state != CaptureState::Ready {
            return Err(format!(
                "ReusableCycleGraph: replay called в state {:?}, expected Ready",
                self.state
            ));
        }
        exec.launch(self.stream)
            .map_err(|rc| format!("cuda_graph_launch failed: rc={}", rc))
    }

    /// Replay with replay-counter increment. Same as `replay()` but bumps
    /// the diagnostic counter. Use this in the actual hot path; `replay()`
    /// is left non-mutating для cases where caller already holds `&mut`.
    pub unsafe fn replay_tracked(&mut self) -> Result<(), String> {
        // Reuse replay()'s validation.
        let result = self.replay();
        if result.is_ok() {
            self.replay_count = self.replay_count.saturating_add(1);
        }
        result
    }

    /// Block host until all GPU work on substrate's stream completes.
    /// Useful после the test/diagnostic replay loop.
    pub unsafe fn synchronize(&self) -> Result<(), i32> {
        if self.stream.is_null() {
            return Err(-1);
        }
        let rc = ffi::cuda_stream_sync(self.stream);
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    /// Force invalidation — next cycle will re-capture.
    ///
    /// Use when:
    ///   - Substrate's d_model changes (HAP-FORCE growth)
    ///   - Any captured device pointer becomes stale (free / realloc)
    ///   - Kernel signatures change (Phase 4.6+ N-cycle fused vs unfused)
    ///   - Stream itself is replaced
    ///
    /// Phase 12 (Заречный): also tears down substrate's own stream — the
    /// next capture session creates a fresh stream. This matches the
    /// kernel-signature-drift contract: invalidate means "start clean".
    pub fn invalidate(&mut self) {
        // Drop captured exec first.
        self.captured = None;
        // Free the stream if we own it.
        if self.stream_owned && !self.stream.is_null() {
            let rc = unsafe { ffi::cuda_stream_destroy_nb(self.stream) };
            if rc != 0 {
                eprintln!(
                    "[CUDA-GRAPHS] cuda_stream_destroy_nb returned {} в invalidate()",
                    rc
                );
            }
            self.stream = ptr::null_mut();
            self.stream_owned = false;
        }
        self.state = CaptureState::Invalidated;
    }

    /// Rebind к a new stream. Implicitly invalidates the graph because
    /// captured pointers are stream-relative for events.
    ///
    /// Phase 12 note: rebinding to an external stream disables the
    /// own-stream optimization. Substrate's loop never calls this in the
    /// post-Phase-12 architecture.
    pub fn rebind_stream(&mut self, stream: *mut c_void) {
        self.invalidate(); // destroys old owned stream if any
        self.stream = stream;
        // External stream → не owned.
        self.stream_owned = false;
    }

    /// Raw stream pointer accessor (для callers that need to launch kernels
    /// during capture). Returns null если stream hasn't been created yet
    /// (call `begin_capture` first).
    pub fn stream(&self) -> *mut c_void {
        self.stream
    }

    // ─────────────────────────────────────────────────────────────────────
    // Sprint #12.1 (Заречный v2) — WHILE conditional-node wrap
    // ─────────────────────────────────────────────────────────────────────
    //
    // CUDA 12.4+ exposes `cudaGraphAddNode` with `cudaGraphNodeTypeConditional`
    // so a parent graph can hold a WHILE node that re-runs an inner graph
    // N times via a single host-side `cudaGraphLaunch`. The condition is
    // driven by a device-side decrementing counter kernel built into our
    // C wrapper (`cuda/cuda_graph_wrap.cu::cuda_graph_wrap_while_iters`).
    //
    // Substrate's use-case: N-cycle replay batches (e.g. SleepCycle's 32
    // dream replays). Single host launch → ~5 µs CPU instead of 32 ×
    // `cudaGraphLaunch` calls. The inner kernel work is unchanged; only
    // the per-replay launch overhead is collapsed.
    //
    // Lifecycle:
    //   1. Caller begin_capture → records substrate's kernel sequence →
    //      end_capture (resulting state is Ready with `self.captured`).
    //   2. Caller invokes `wrap_in_while(N)` ONCE. Substrate's wrapper:
    //        a. Reconstructs the base graph from the captured exec? — NO,
    //           cudaGraphExecGetGraph is unsupported. So we require the
    //           wrapper to be called *immediately after a fresh capture*
    //           while the base graph is still recoverable via the FFI
    //           shim that re-captures into a body. Concretely: substrate
    //           re-opens capture, replays substrate's recorded operations
    //           through the body stream, then closes — and feeds THAT
    //           graph to `cuda_graph_wrap_while_iters`.
    //
    //   In Sprint #12.1 we land the simpler path: caller provides a fresh
    //   captured CudaGraph (the raw handle), and `wrap_in_while` builds
    //   the WHILE parent + instantiates it. The base graph is consumed.
    //
    // CUDA <12.4 fallback: returns `Err("cudaErrorNotSupported")`. Caller
    // degrades к classic N × cudaGraphLaunch loop.
    //
    // The wrapper's iter counter lives на device — каждый `replay_wrapped`
    // refills it via `cudaMemcpy(iter_counter_d, &max_iters, ..)` so the
    // single host launch fires max_iters body replays.

    /// True if substrate's host detects CUDA 12.4+ conditional-node support.
    /// Returns `false` on older toolkits (and on builds without cuda-kernels).
    pub fn while_node_supported() -> bool {
        unsafe { ffi::cuda_graph_supports_conditionals() != 0 }
    }

    /// Sprint #12.1 (Заречный v2) — wrap substrate's currently-captured
    /// graph in a WHILE conditional node that runs `max_iters` body
    /// iterations per parent launch.
    ///
    /// Preconditions:
    ///   - `self.is_ready()` must be true (capture closed, instantiate done).
    ///   - CUDA 12.4+ available (else returns `Err("not_supported")`).
    ///
    /// On success, returns a `WhileWrappedExec` that wraps the parent graph's
    /// executable handle и owns the device-side iteration counter. The
    /// parent shares substrate's stream with this `ReusableCycleGraph` —
    /// `WhileWrappedExec::launch` invokes `cudaGraphLaunch` on the same
    /// stream substrate's invariants already protect.
    ///
    /// Numerical note: WHILE replay is semantically identical к calling
    /// `replay_tracked()` N times sequentially. Substrate's hot path that
    /// expects N idempotent steps (replay batch) is the intended consumer.
    ///
    /// # Errors
    ///
    /// - `"not_ready"`: capture not closed yet.
    /// - `"not_supported"`: CUDA < 12.4 or non-cuda build.
    /// - `"cuda_err=<rc>"`: any underlying CUDA failure (rc is `cudaError_t`).
    pub fn wrap_in_while(&self, max_iters: u32) -> Result<WhileWrappedExec, String> {
        if !self.is_ready() {
            return Err("ReusableCycleGraph::wrap_in_while: graph not ready (call begin_capture + end_capture first)".into());
        }
        if max_iters == 0 {
            return Err("ReusableCycleGraph::wrap_in_while: max_iters must be > 0".into());
        }
        if !Self::while_node_supported() {
            return Err("ReusableCycleGraph::wrap_in_while: not_supported (CUDA < 12.4 or cuda-kernels off)".into());
        }

        // We need the raw cudaGraph_t handle of the captured pipeline.
        // The Phase 12 design dropped the source graph после instantiate
        // (saves memory) so wrap_in_while cannot, в this snapshot, reach
        // through the existing exec.  Instead we capture *a second time*
        // — but в Sprint #12.1 the supplied benchmark + lifecycle path
        // give us a dedicated wrap-only flow: caller fires `replay()` once
        // to warm the captured state, then asks для wrap.  Since cudaGraph
        // is opaque, the cleanest hook is for callers k engage
        // `wrap_in_while_from_capture()` (see below) which re-captures
        // and wraps в one move.
        //
        // Stub this path с a clear «use wrap_in_while_from_capture instead».
        let _ = max_iters; // borrowed by other path
        Err(
            "ReusableCycleGraph::wrap_in_while: source cudaGraph not retained — \
             use wrap_in_while_from_capture(callback, max_iters) which re-captures \
             substrate's kernel sequence into a fresh graph и wraps that"
                .into(),
        )
    }

    /// Sprint #12.1 (Заречный v2) — capture-and-wrap variant.
    ///
    /// Re-opens capture on substrate's stream (must be Idle/Invalidated),
    /// runs `record_kernels` so caller's launches enqueue, ends capture
    /// (keeping the raw graph), wraps в a WHILE conditional node firing
    /// `max_iters` body iterations, instantiates the parent, and returns
    /// the wrapped exec. Substrate's `self.captured` state is *unchanged*
    /// — the WHILE wrap is a sibling artifact, not a replacement.
    ///
    /// # Safety
    /// `record_kernels` must enqueue kernels on `self.stream()` only.
    /// All device pointers referenced inside the recorded launches must
    /// outlive the returned `WhileWrappedExec`.
    pub unsafe fn wrap_in_while_from_capture<F>(
        &mut self,
        record_kernels: F,
        max_iters: u32,
    ) -> Result<WhileWrappedExec, String>
    where
        F: FnOnce(*mut c_void),
    {
        if !Self::while_node_supported() {
            return Err("wrap_in_while_from_capture: not_supported (CUDA < 12.4)".into());
        }
        if max_iters == 0 {
            return Err("wrap_in_while_from_capture: max_iters must be > 0".into());
        }

        // (1) Open a fresh capture on substrate's stream. Caller's
        // `record_kernels` runs inside this window.
        match self.state {
            CaptureState::Ready | CaptureState::Idle | CaptureState::Invalidated => {}
            CaptureState::Capturing => {
                return Err(
                    "wrap_in_while_from_capture: another capture already in progress".into(),
                );
            }
        }
        // If state is Ready, substrate's captured exec must survive — но
        // we need a fresh stream-side capture for the wrap. Open capture
        // on a *new* substrate stream so the existing captured exec stays
        // valid. Implementation: create a throwaway stream via the same
        // begin/end helpers.
        let mut tmp_stream: *mut c_void = ptr::null_mut();
        let rc = ffi::cuda_graph_capture_begin(&mut tmp_stream as *mut *mut c_void);
        if rc != 0 || tmp_stream.is_null() {
            return Err(format!(
                "wrap_in_while_from_capture: cuda_graph_capture_begin failed rc={}",
                rc
            ));
        }

        // (2) Caller records launches on tmp_stream.
        record_kernels(tmp_stream);

        // (3) End capture — pull the raw cudaGraph_t.
        let mut raw_graph: *mut c_void = ptr::null_mut();
        let rc = ffi::cuda_graph_capture_end(tmp_stream, &mut raw_graph as *mut *mut c_void);
        if rc != 0 || raw_graph.is_null() {
            let _ = ffi::cuda_stream_destroy_nb(tmp_stream);
            return Err(format!(
                "wrap_in_while_from_capture: cuda_graph_capture_end failed rc={}",
                rc
            ));
        }

        // (4) Allocate the iteration counter on device. Use the cudart
        // FFI exposed via cuda_bridge — same allocator substrate's other
        // raw buffers use.
        #[cfg(feature = "cuda-kernels")]
        let counter_d = {
            use crate::cuda_bridge::cuda_ffi::{cudaMalloc, cudaMemcpy, CUDA_MEMCPY_H2D};
            let mut ptr_v: *mut c_void = ptr::null_mut();
            let rc = cudaMalloc(&mut ptr_v as *mut *mut c_void, std::mem::size_of::<c_int>());
            if rc != 0 {
                // Clean up before returning.
                let _ = ffi::cuda_graph_destroy(ptr::null_mut(), raw_graph, tmp_stream);
                return Err(format!(
                    "wrap_in_while_from_capture: cudaMalloc(counter) failed rc={}",
                    rc
                ));
            }
            // Seed counter = max_iters (decrement kernel runs body until 0).
            let host_val: c_int = max_iters as c_int;
            let rc = cudaMemcpy(
                ptr_v,
                &host_val as *const c_int as *const c_void,
                std::mem::size_of::<c_int>(),
                CUDA_MEMCPY_H2D,
            );
            if rc != 0 {
                let _ = crate::cuda_bridge::cuda_ffi::cudaFree(ptr_v);
                let _ = ffi::cuda_graph_destroy(ptr::null_mut(), raw_graph, tmp_stream);
                return Err(format!(
                    "wrap_in_while_from_capture: cudaMemcpy(counter init) failed rc={}",
                    rc
                ));
            }
            ptr_v as *mut c_int
        };
        #[cfg(not(feature = "cuda-kernels"))]
        let counter_d: *mut c_int = ptr::null_mut();

        // (5) Build the WHILE parent graph wrapping `raw_graph`.
        let mut wrapped: *mut c_void = ptr::null_mut();
        let rc = ffi::cuda_graph_wrap_while_iters(
            raw_graph,
            max_iters as c_int,
            counter_d,
            &mut wrapped as *mut *mut c_void,
        );
        if rc != 0 || wrapped.is_null() {
            // Clean up partial state.
            #[cfg(feature = "cuda-kernels")]
            {
                let _ = crate::cuda_bridge::cuda_ffi::cudaFree(counter_d as *mut c_void);
            }
            let _ = ffi::cuda_graph_destroy(ptr::null_mut(), raw_graph, tmp_stream);
            return Err(format!(
                "wrap_in_while_from_capture: cuda_graph_wrap_while_iters failed rc={}",
                rc
            ));
        }

        // (6) Instantiate parent — same `cudaGraphInstantiate` path as
        // substrate's regular capture, just on the WHILE-wrapped graph.
        let mut exec: *mut c_void = ptr::null_mut();
        let rc = ffi::cuda_graph_instantiate(wrapped, &mut exec as *mut *mut c_void);
        if rc != 0 || exec.is_null() {
            #[cfg(feature = "cuda-kernels")]
            {
                let _ = crate::cuda_bridge::cuda_ffi::cudaFree(counter_d as *mut c_void);
            }
            let _ = ffi::cuda_graph_destroy(ptr::null_mut(), wrapped, ptr::null_mut());
            let _ = ffi::cuda_graph_destroy(ptr::null_mut(), raw_graph, tmp_stream);
            return Err(format!(
                "wrap_in_while_from_capture: cuda_graph_instantiate(parent) failed rc={}",
                rc
            ));
        }

        // Release raw_graph; the parent's exec is independent. KEEP
        // tmp_stream alive — we'll launch the WHILE-wrapped graph on it
        // (substrate's main stream `self.stream` may not exist yet if
        // wrap_in_while_from_capture was called before any begin_capture
        // session). The `WhileWrappedExec` takes ownership of tmp_stream
        // and destroys it on Drop.
        let _ = ffi::cuda_graph_destroy(ptr::null_mut(), raw_graph, ptr::null_mut());

        // Prefer substrate's main stream if available (allows interleaving
        // WHILE launches с regular replay launches on same stream). Fall
        // back to tmp_stream when self.stream is null.
        let (launch_stream, owned_stream) = if !self.stream.is_null() {
            // Destroy tmp_stream — won't be needed.
            let _ = ffi::cuda_stream_destroy_nb(tmp_stream);
            (self.stream, ptr::null_mut())
        } else {
            (tmp_stream, tmp_stream)
        };

        Ok(WhileWrappedExec {
            exec,
            parent_graph: wrapped,
            counter_d,
            max_iters,
            stream: launch_stream,
            owned_stream,
        })
    }
}

impl Drop for ReusableCycleGraph {
    fn drop(&mut self) {
        // Phase 12: atomic destruction of exec + graph + stream через
        // `cuda_graph_destroy`. Take the inner exec из Option и pass its
        // raw pointer — the inner Drop won't fire because we use
        // `mem::forget` on the wrapper.
        let exec_raw = if let Some(exec) = self.captured.take() {
            let raw = exec.raw();
            // Suppress CudaGraphExec's own Drop so we don't double-free.
            std::mem::forget(exec);
            raw
        } else {
            ptr::null_mut()
        };

        let stream_raw = if self.stream_owned {
            self.stream
        } else {
            ptr::null_mut()
        };

        if !exec_raw.is_null() || !stream_raw.is_null() {
            let rc = unsafe { ffi::cuda_graph_destroy(exec_raw, ptr::null_mut(), stream_raw) };
            if rc != 0 {
                eprintln!("[CUDA-GRAPHS] cuda_graph_destroy returned {} в Drop", rc);
            }
        }

        if matches!(self.state, CaptureState::Capturing) {
            eprintln!(
                "[CUDA-GRAPHS] WARN: ReusableCycleGraph dropped mid-capture (stream={:p}). \
                 The stream may be left в captured state.",
                self.stream
            );
        }

        self.captured = None;
        self.stream = ptr::null_mut();
        self.stream_owned = false;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Sprint #12.1 (Заречный v2) — WhileWrappedExec
// ─────────────────────────────────────────────────────────────────────────────
//
// Single-launch wrapper around a CUDA 12.4+ WHILE conditional-node graph.
// Each `launch()` fires `max_iters` body iterations device-side, replacing
// `max_iters × cudaGraphLaunch` calls с a single host launch + an embedded
// decrement kernel that drives the conditional handle.
//
// Lifecycle:
//   - Constructed by `ReusableCycleGraph::wrap_in_while_from_capture`.
//   - `launch()` may be called repeatedly; the constructor pre-loaded the
//     iteration counter, и `launch()` refills it before each fire so the
//     body runs `max_iters` times per call (otherwise the second launch
//     would see counter=0 и exit immediately).
//   - `Drop` releases the parent graph exec, parent graph handle, и the
//     device-side counter.

/// CUDA 12.4+ WHILE-wrapped executable. Issues `max_iters` body iterations
/// per host launch, eliminating per-replay CPU overhead.
pub struct WhileWrappedExec {
    exec: *mut c_void,
    parent_graph: *mut c_void,
    counter_d: *mut c_int,
    max_iters: u32,
    /// Stream used for `cudaGraphLaunch`. Either borrowed от the owning
    /// `ReusableCycleGraph` (when it had a captured stream) или owned by
    /// this `WhileWrappedExec` (created on demand by
    /// `wrap_in_while_from_capture` when parent had no stream yet).
    stream: *mut c_void,
    /// If non-null, `stream` was created internally and must be destroyed
    /// in `Drop`. Null when stream is borrowed from parent wrapper.
    owned_stream: *mut c_void,
}

// SAFETY: same rationale as `CudaGraphExec` — CUDA exec handles are
// thread-safe for distinct-stream launches; substrate launches on her
// owned stream exclusively.
unsafe impl Send for WhileWrappedExec {}
unsafe impl Sync for WhileWrappedExec {}

impl WhileWrappedExec {
    /// Iteration count baked into this WHILE node. Each `launch()` fires
    /// exactly this many body replays.
    pub fn max_iters(&self) -> u32 {
        self.max_iters
    }

    /// Launch the WHILE-wrapped graph. Refills the device counter к
    /// `max_iters` before launching so the body runs the configured count
    /// every time.
    ///
    /// Returns Err on:
    ///   - null inner handles (drop-after-use is a bug),
    ///   - cudaMemcpy failure refilling the counter,
    ///   - cudaGraphLaunch failure.
    ///
    /// # Safety
    /// All device buffers referenced by the captured body launches must
    /// still be live. Callers typically ensure this by tying the
    /// WhileWrappedExec lifetime к the underlying buffer pool's lifetime.
    pub unsafe fn launch(&self) -> Result<(), String> {
        if self.exec.is_null() || self.counter_d.is_null() || self.stream.is_null() {
            return Err("WhileWrappedExec::launch: null handle (post-drop?)".into());
        }
        // Refill the iteration counter — каждый launch fires max_iters
        // body iterations, so the counter has к be reset between launches.
        #[cfg(feature = "cuda-kernels")]
        {
            use crate::cuda_bridge::cuda_ffi::{cudaMemcpy, CUDA_MEMCPY_H2D};
            let host_val: c_int = self.max_iters as c_int;
            let rc = cudaMemcpy(
                self.counter_d as *mut c_void,
                &host_val as *const c_int as *const c_void,
                std::mem::size_of::<c_int>(),
                CUDA_MEMCPY_H2D,
            );
            if rc != 0 {
                return Err(format!(
                    "WhileWrappedExec::launch: cudaMemcpy(counter refill) failed rc={}",
                    rc
                ));
            }
        }
        let rc = ffi::cuda_graph_launch(self.exec, self.stream);
        if rc != 0 {
            return Err(format!(
                "WhileWrappedExec::launch: cuda_graph_launch failed rc={}",
                rc
            ));
        }
        Ok(())
    }

    /// Synchronize the host on substrate's stream. Useful когда the caller
    /// needs к read back results immediately after the WHILE replay batch.
    pub unsafe fn synchronize(&self) -> Result<(), i32> {
        if self.stream.is_null() {
            return Err(-1);
        }
        let rc = ffi::cuda_stream_sync(self.stream);
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }
}

impl Drop for WhileWrappedExec {
    fn drop(&mut self) {
        // 1. Free parent exec + parent graph + (optional) owned stream.
        let exec_p = self.exec;
        let pg_p = self.parent_graph;
        let stream_p = self.owned_stream; // null если borrowed
        if !exec_p.is_null() || !pg_p.is_null() || !stream_p.is_null() {
            let rc = unsafe { ffi::cuda_graph_destroy(exec_p, pg_p, stream_p) };
            if rc != 0 {
                eprintln!(
                    "[CUDA-GRAPHS-WHILE] cuda_graph_destroy returned {} в Drop",
                    rc
                );
            }
        }
        // 2. Free the device-side iteration counter.
        #[cfg(feature = "cuda-kernels")]
        if !self.counter_d.is_null() {
            unsafe {
                let _ = crate::cuda_bridge::cuda_ffi::cudaFree(self.counter_d as *mut c_void);
            }
        }
        self.exec = ptr::null_mut();
        self.parent_graph = ptr::null_mut();
        self.counter_d = ptr::null_mut();
        self.owned_stream = ptr::null_mut();
        // Borrowed `stream` (when owned_stream was null) belongs к
        // ReusableCycleGraph и is freed by its Drop / invalidate path.
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests — state-machine only. Real CUDA exercise lives в integration tests.
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Fake stream pointer for state-machine tests. Never dereferenced — only
    /// passed through к FFI shims, which (in non-`cuda_graphs_ffi_ready` builds)
    /// return `cudaErrorNotSupported`.
    fn fake_stream() -> *mut c_void {
        // Non-null arbitrary value. We rely on FFI shims к not deref it.
        0xDEAD_BEEF_usize as *mut c_void
    }

    #[test]
    fn capture_mode_default_is_thread_local() {
        // Phase 12 (Заречный): default flipped к ThreadLocal because the
        // .cu wrapper unconditionally uses cudaStreamCaptureModeThreadLocal —
        // strongest correctness guarantee без serializing against burn-cuda.
        assert_eq!(CaptureMode::default(), CaptureMode::ThreadLocal);
    }

    #[test]
    fn capture_mode_repr_matches_cudart() {
        // Critical: these must match cudaStreamCaptureMode enum в cuda_runtime_api.h
        assert_eq!(CaptureMode::Global as i32, 0);
        assert_eq!(CaptureMode::ThreadLocal as i32, 1);
        assert_eq!(CaptureMode::Relaxed as i32, 2);
    }

    #[test]
    fn reusable_graph_initial_state() {
        let g = ReusableCycleGraph::new_owned();
        assert!(!g.is_ready());
        assert!(!g.is_capturing());
        assert_eq!(g.capture_count(), 0);
        assert_eq!(g.replay_count(), 0);
        assert!(g.stream().is_null(), "Phase 12: stream lazy-created");
    }

    #[test]
    fn reusable_graph_with_mode_preserves_mode() {
        // `with_mode` accepts a stream pointer (legacy signature) — pass null
        // to get the own-stream path и check the mode field survives.
        let g = ReusableCycleGraph::with_mode(ptr::null_mut(), CaptureMode::Relaxed);
        assert_eq!(g.mode, CaptureMode::Relaxed);
    }

    #[test]
    fn invalidate_clears_captured() {
        let mut g = ReusableCycleGraph::new_owned();
        g.captured = None; // already none, но explicit
        g.state = CaptureState::Ready;
        g.invalidate();
        assert!(!g.is_ready());
        assert_eq!(g.state, CaptureState::Invalidated);
        assert!(g.captured.is_none());
    }

    #[test]
    fn replay_without_capture_errs() {
        let g = ReusableCycleGraph::new_owned();
        // SAFETY: replay's safety contract is satisfied trivially — no kernels launch.
        let result = unsafe { g.replay() };
        assert!(result.is_err(), "replay on un-captured graph must err");
        assert!(result.err().unwrap().contains("no executable"));
    }

    #[test]
    fn double_begin_capture_errs() {
        let mut g = ReusableCycleGraph::new_owned();
        // Force the state machine into Capturing without actually calling FFI.
        g.state = CaptureState::Capturing;
        let result = unsafe { g.begin_capture() };
        assert!(result.is_err());
        assert!(result.err().unwrap().contains("already in progress"));
    }

    #[test]
    fn end_capture_without_begin_errs() {
        let mut g = ReusableCycleGraph::new_owned();
        // State stays Idle.
        let result = unsafe { g.end_capture() };
        assert!(result.is_err());
        assert!(result.err().unwrap().contains("expected Capturing"));
    }

    #[test]
    fn rebind_stream_invalidates() {
        let mut g = ReusableCycleGraph::new_owned();
        g.state = CaptureState::Ready;
        let new_stream = 0xCAFE_BABE_usize as *mut c_void;
        g.rebind_stream(new_stream);
        assert_eq!(g.stream(), new_stream);
        assert_eq!(g.state, CaptureState::Invalidated);
        assert!(!g.stream_owned, "external stream must NOT mark owned");
    }

    #[test]
    fn legacy_external_stream_begin_capture_rejected() {
        // Phase 12 invariant: external stream paths are explicitly rejected;
        // substrate's loop must migrate к new_owned().
        let mut g = ReusableCycleGraph::new(fake_stream());
        let result = unsafe { g.begin_capture() };
        assert!(result.is_err());
        assert!(
            result
                .as_ref()
                .err()
                .unwrap()
                .contains("no longer supported"),
            "got {:?}",
            result
        );
    }

    #[test]
    fn null_stream_end_capture_errs() {
        // SAFETY: null stream is the error path we're testing.
        let result = unsafe { CudaGraph::end_capture_owned(ptr::null_mut()) };
        assert!(result.is_err());
        assert_eq!(result.err().unwrap(), -1);
    }

    #[test]
    fn invalidated_state_allows_recapture() {
        let mut g = ReusableCycleGraph::new_owned();
        g.state = CaptureState::Invalidated;
        // begin_capture should not reject Invalidated state outright; it should
        // attempt FFI (which fails on our shim в no-CUDA builds, or succeeds в
        // a real-CUDA build). The state-machine check must pass either way.
        let result = unsafe { g.begin_capture() };
        if let Err(msg) = result {
            assert!(
                !msg.contains("already in progress") && !msg.contains("already ready"),
                "Invalidated state should permit begin_capture (got state error: {})",
                msg
            );
        }
        // If begin_capture managed к actually create a stream, clean up.
        g.invalidate();
    }

    #[test]
    fn ready_state_rejects_begin_capture() {
        let mut g = ReusableCycleGraph::new_owned();
        g.state = CaptureState::Ready;
        let result = unsafe { g.begin_capture() };
        assert!(result.is_err());
        assert!(result.err().unwrap().contains("invalidate() first"));
    }

    #[test]
    fn owned_stream_drop_does_not_panic() {
        // Construct и immediately drop. With null stream / no exec, Drop
        // should be a clean no-op.
        let _g = ReusableCycleGraph::new_owned();
        // Drop fires при scope exit.
    }

    #[test]
    fn send_sync_bounds_hold() {
        // Compile-time assertion: ReusableCycleGraph must be Send + Sync для
        // substrate's Organism, which is shared across worker threads.
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<ReusableCycleGraph>();
        assert_sync::<ReusableCycleGraph>();
        assert_send::<CudaGraph>();
        assert_sync::<CudaGraph>();
        assert_send::<CudaGraphExec>();
        assert_sync::<CudaGraphExec>();
    }
}
