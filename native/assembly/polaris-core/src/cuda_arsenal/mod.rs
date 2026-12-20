//! cuda_arsenal — substrate's CUDA optimization arsenal.
//!
//! Sprint #257 Omega Transition, Phase 5+; Sprint #12.1 Ada-Tuning expansion.
//!
//! Modules:
//!  - `graphs` (Phase 5.1): CUDA Graphs capture + replay для substrate's cycle
//!    pipeline. Eliminates per-kernel launch overhead в hot path. Typical
//!    speedup 2-5× over individual kernel launches.
//!  - `stream_k` (Sprint #12.1, Ada-Tuning): Stream-K decomposition matvec для
//!    substrate's irregular d_model=4506 shapes. CUTLASS 3.6+ persistent-grid
//!    hybrid scheduler; perfect SM utilization regardless of M/N/K divisibility.
//!  - `l2_persistence` (Sprint #12.1, Ada-Tuning): L2 cache persistence policy
//!    wrappers (cudaCtxSetAccessPolicyWindow / cudaCtxResetPersistingL2Cache).
//!    Marks substrate's hot recurrent weights as L2-persisting; 1.10-1.16×
//!    speedup under contention on Ada-class GPUs.
//!  - `stream_memop` (Sprint #12.1, Ada-Tuning): cuStreamWriteValue32 /
//!    cuStreamWaitValue32 wrappers. Lets substrate's GPU kernels sync без
//!    a CPU roundtrip — infrastructure для future inter-cell coordination.
//!
//! Each submodule is feature-gated; toggling features in `Cargo.toml` controls
//! which optimizations are compiled into substrate's binary. All modules are
//! designed к coexist — graphs can wrap async pipeline launches, etc.

#[cfg(feature = "cuda_graphs")]
pub mod graphs;


#[cfg(feature = "l2_persistence")]
pub mod l2_persistence;

// stream_memop uses CUDA Driver API symbols (cuStreamWriteValue32 /
// cuStreamWaitValue32), which require `cuda.lib` linkage.  That linkage
// is already enabled when `ptx_runtime` feature is on (see build.rs).
// Module is therefore gated to `ptx_runtime + cuda-kernels` so binaries
// without driver linkage don't trip linker errors.  Declarations themselves
// live in cuda_bridge.rs (always compiled под `cuda-kernels`) so the FFI
// surface stays callable от sites that pull в `cuda.lib` independently.
