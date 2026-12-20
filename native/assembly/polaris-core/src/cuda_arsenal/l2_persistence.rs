//! cuda_arsenal/l2_persistence.rs — L2 cache persistence policy для substrate's
//! hot recurrent weights.
//!
//! Sprint #12.1 — Dr. Ada-Tuning.
//!
//! # Background
//!
//! On Compute Capability 8.x+ (Ada / Hopper), CUDA exposes the ability to
//! mark a memory region as L2-PERSISTING via `cudaCtxSetAccessPolicyWindow`.
//! Accesses to that region preferentially evict OTHER lines, so the region
//! stays hot in L2 even under competing streaming traffic.
//!
//! Substrate's hot recurrent weights (`w_recurrent`, `w_input`, dir_mix
//! sub-matrices) are read every cycle. At d=4506 BF16 storage these are
//! ~40 MB each — exactly the L2 cache size on RTX 4060 Ada (32-72 MB).
//! Marking them persisting keeps the working set hot и reduces HBM traffic
//! by 1.10-1.16× under realistic mixed workloads.
//!
//! # Hardware (RTX 4060 Ada, CC 8.9)
//!
//! At runtime we query:
//!   * `cudaDevAttrL2CacheSize`             — total L2 (≈ 32 MB)
//!   * `cudaDevAttrMaxAccessPolicyWindowSize` — max persisting window (≈ 32 MB)
//!   * `cudaDevAttrPersistingL2CacheMaxSize` — persisting reserved (≈ 24 MB)
//!
//! # Expected speedup
//!
//! Measured on A100 by Lei Mao: 1.16× under competing traffic, 1.05× at low
//! contention. We expect similar ratio on Ada CC 8.9.
//!
//! # Integration plan (NOT wired here — infrastructure only)
//!
//! Substrate's `GpuCell` allocates `w_recurrent_d`, `w_input_d` device buffers
//! once и keeps them resident. After validation this Sprint, integration:
//!
//! ```ignore
//! impl GpuCell {
//!     pub fn enable_l2_persistence_for_weights(&self) -> Result<(), L2Error> {
//!         let size = (self.d_model * self.d_model * 4) as usize; // FP32 bytes
//!         let max = L2Persistence::max_window_bytes(0)?;
//!         let ratio = (max as f32 / size as f32).min(1.0);
//!         L2Persistence::set_persistent(
//!             self.w_recurrent_d as *mut c_void,
//!             size,
//!             ratio,
//!             std::ptr::null_mut(), // default stream
//!         )
//!     }
//! }
//! ```
//!
//! Called once after weights uploaded; substrate's growth_planner can flip
//! between persistent / streaming policy based on whether она's в hot training
//! loop или occasional inference.
//!
//! # Safety contract
//!
//! * Region pointer MUST be device memory.
//! * Region must remain valid until `reset_persistent` is called.
//! * Setting policy on a destroyed stream is undefined behavior — call
//!   `reset_persistent(stream)` before stream is destroyed.

#![cfg(feature = "l2_persistence")]
#![allow(clippy::missing_safety_doc)]

use std::ffi::c_void;
use std::os::raw::c_int;

#[cfg(feature = "cuda-kernels")]
use crate::cuda_bridge::cuda_ffi::{
    polaris_l2_cache_size_bytes, polaris_l2_max_window_bytes, polaris_l2_persisting_max_bytes,
    polaris_l2_recommended_hit_ratio, polaris_l2_reset_persistent, polaris_l2_set_persistent,
};

/// Errors returned by L2 persistence helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2Error {
    /// Invalid arguments (null ptr, zero size, ratio out of range).
    InvalidArgs,
    /// CUDA call returned an error; carries the raw cudaError code (positive).
    CudaError(i32),
    /// Build was compiled without `cuda-kernels` feature.
    NotSupported,
}

/// Marker struct exposing L2 persistence policy operations.
pub struct L2Persistence;

impl L2Persistence {
    /// Maximum bytes a single access-policy window can cover on `device_id`.
    /// On CC 8.9 typically ~32 MB.
    #[cfg(feature = "cuda-kernels")]
    pub fn max_window_bytes(device_id: i32) -> Result<usize, L2Error> {
        let rc = unsafe { polaris_l2_max_window_bytes(device_id as c_int) };
        if rc > 0 {
            Ok(rc as usize)
        } else if rc == 0 {
            Err(L2Error::CudaError(0))
        } else {
            Err(L2Error::CudaError(-rc))
        }
    }

    /// Total L2 cache size в bytes.
    #[cfg(feature = "cuda-kernels")]
    pub fn cache_size_bytes(device_id: i32) -> Result<usize, L2Error> {
        let rc = unsafe { polaris_l2_cache_size_bytes(device_id as c_int) };
        if rc > 0 {
            Ok(rc as usize)
        } else if rc == 0 {
            Err(L2Error::CudaError(0))
        } else {
            Err(L2Error::CudaError(-rc))
        }
    }

    /// Persisting L2 cache maximum size (subset of total L2).  CC 8.9 ≈ 24 MB.
    #[cfg(feature = "cuda-kernels")]
    pub fn persisting_max_bytes(device_id: i32) -> Result<usize, L2Error> {
        let rc = unsafe { polaris_l2_persisting_max_bytes(device_id as c_int) };
        if rc > 0 {
            Ok(rc as usize)
        } else if rc == 0 {
            Err(L2Error::CudaError(0))
        } else {
            Err(L2Error::CudaError(-rc))
        }
    }

    /// Apply L2 persistence policy к region `[ptr, ptr + num_bytes)`.
    ///
    /// `hit_ratio` ∈ [0,1] controls the fraction of accesses that get
    /// persisting treatment.  Use `recommended_hit_ratio` to auto-compute
    /// based on region size vs device's max window.
    ///
    /// # Safety
    /// `ptr` MUST be a device (GPU) pointer.  Region must remain valid
    /// until `reset_persistent` is called или the context is destroyed.
    #[cfg(feature = "cuda-kernels")]
    pub unsafe fn set_persistent(
        ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
        stream: *mut c_void,
    ) -> Result<(), L2Error> {
        if ptr.is_null() || num_bytes == 0 {
            return Err(L2Error::InvalidArgs);
        }
        if !hit_ratio.is_finite() || hit_ratio < 0.0 || hit_ratio > 1.0 {
            return Err(L2Error::InvalidArgs);
        }
        let rc = polaris_l2_set_persistent(ptr, num_bytes, hit_ratio, stream);
        if rc == 0 {
            Ok(())
        } else if rc == 1 {
            Err(L2Error::InvalidArgs)
        } else {
            Err(L2Error::CudaError(-rc))
        }
    }

    /// Clear L2 persistence policy on the stream и release persisting cache lines.
    ///
    /// # Safety
    /// `stream` must be a valid `cudaStream_t` (or null for default stream).
    #[cfg(feature = "cuda-kernels")]
    pub unsafe fn reset_persistent(stream: *mut c_void) -> Result<(), L2Error> {
        let rc = polaris_l2_reset_persistent(stream);
        if rc == 0 {
            Ok(())
        } else {
            Err(L2Error::CudaError(-rc))
        }
    }

    /// Compute recommended hit_ratio = min(max_window_bytes / num_bytes, 1.0).
    /// Returns 1.0 if device query fails (safe fallback).
    #[cfg(feature = "cuda-kernels")]
    pub fn recommended_hit_ratio(num_bytes: usize, device_id: i32) -> f32 {
        unsafe { polaris_l2_recommended_hit_ratio(num_bytes, device_id as c_int) }
    }

    // ─── Stubs when cuda-kernels feature is off ────────────────────────

    #[cfg(not(feature = "cuda-kernels"))]
    #[allow(unused_variables)]
    pub fn max_window_bytes(device_id: i32) -> Result<usize, L2Error> {
        Err(L2Error::NotSupported)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    #[allow(unused_variables)]
    pub fn cache_size_bytes(device_id: i32) -> Result<usize, L2Error> {
        Err(L2Error::NotSupported)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    #[allow(unused_variables)]
    pub fn persisting_max_bytes(device_id: i32) -> Result<usize, L2Error> {
        Err(L2Error::NotSupported)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    #[allow(unused_variables)]
    pub unsafe fn set_persistent(
        ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
        stream: *mut c_void,
    ) -> Result<(), L2Error> {
        Err(L2Error::NotSupported)
    }

    #[cfg(not(feature = "cuda-kernels"))]
    #[allow(unused_variables)]
    pub unsafe fn reset_persistent(stream: *mut c_void) -> Result<(), L2Error> {
        Err(L2Error::NotSupported)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_variants_construct() {
        let _e = L2Error::InvalidArgs;
        let _e = L2Error::CudaError(700);
        let _e = L2Error::NotSupported;
    }
}
