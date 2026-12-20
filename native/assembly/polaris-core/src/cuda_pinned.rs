//! Pinned host memory abstractions for Sprint #71-A.
//!
//! # Why pinned memory
//!
//! Substrate's `sync_cpu_to_gpu = 987 ms` ceiling identified by Institute II
//! Agent #7 and the Institute III audit root-causes itself to two combined
//! factors: pageable host memory + sync `cudaMemcpy` API. Without pinning,
//! the CUDA driver must stage every "async" memcpy through an internal
//! pinned bounce buffer — which silently makes the transfer effectively
//! synchronous on the host side and adds an extra copy.
//!
//! This module wraps the raw FFI helpers from `cuda_bridge::cuda_ffi`:
//!
//!   * [`PinnedHostBuffer`] — allocate-then-free pinned region (RAII via Drop)
//!   * [`PinnedRegistration`] — pin/unpin an existing memory range (RAII)
//!
//! Both are `Send`. `PinnedHostBuffer` is also `Sync` because the underlying
//! page-locked memory is process-wide; callers are responsible for their own
//! synchronisation when sharing.
//!
//! # Feature gate
//!
//! The full implementation requires `cuda-kernels` feature. Without it the
//! types still compile but `new` returns `Err(PinnedError::NotSupported)`.
//!
//! # Safety contract
//!
//! `PinnedHostBuffer`:
//!   * Memory is page-locked for the lifetime of the buffer.
//!   * Dropping the buffer calls `cudaFreeHost`.
//!   * Caller must not mix `as_mut_slice` writes with concurrent reads (no
//!     internal locking).
//!
//! `PinnedRegistration`:
//!   * The pinned range MUST stay alive until the registration is dropped.
//!   * Dropping the registration calls `cudaHostUnregister`.
//!   * If the underlying memory is freed before unregistering, behaviour is UB.

use std::marker::PhantomData;

/// Error type for pinned memory operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinnedError {
    /// Build was compiled without `cuda-kernels` feature.
    NotSupported,
    /// CUDA returned non-zero error code on allocation/registration.
    CudaError(i32),
    /// Requested size is zero.
    ZeroSize,
    /// Provided pointer was null where non-null was required.
    NullPointer,
}

impl std::fmt::Display for PinnedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotSupported => write!(
                f,
                "pinned memory not supported (cuda-kernels feature disabled)"
            ),
            Self::CudaError(code) => {
                write!(f, "CUDA error code {} during pinned operation", code)
            }
            Self::ZeroSize => write!(f, "pinned allocation size must be > 0"),
            Self::NullPointer => write!(f, "pinned operation received a null pointer"),
        }
    }
}

impl std::error::Error for PinnedError {}

// ─── PinnedHostBuffer ────────────────────────────────────────────────────────

/// RAII handle to a pinned (page-locked) host memory region.
///
/// Allocated via `cudaHostAlloc` on construction; freed via `cudaFreeHost`
/// on drop. The pointer can be used as the host side of `cudaMemcpyAsync`
/// for true async transfers — without pinning, the driver would silently
/// stage the transfer through an internal pinned bounce buffer.
///
/// # Example
///
/// ```ignore
/// use polaris_core::cuda_pinned::PinnedHostBuffer;
///
/// let mut buf = PinnedHostBuffer::<f32>::new(1024)?;
/// // Fill from substrate's CPU-side tensor data.
/// for (i, v) in buf.as_mut_slice().iter_mut().enumerate() {
///     *v = source_data[i];
/// }
/// // Async H2D transfer — does NOT block the host because memory is pinned.
/// unsafe {
///     PolarisKernels::memcpy_async(
///         d_target as *mut _,
///         buf.as_ptr() as *const _,
///         buf.byte_size(),
///         CUDA_MEMCPY_H2D,
///         stream,
///     );
/// }
/// // ... PolarisKernels::stream_synchronize_direct(stream) когда нужен результат ...
/// ```
pub struct PinnedHostBuffer<T: Copy + 'static> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

// SAFETY: pinned host memory is process-wide and the pointer is a plain
// `*mut T` with no thread-local state. Sending across threads is safe.
unsafe impl<T: Copy + Send + 'static> Send for PinnedHostBuffer<T> {}
// SAFETY: pinned host memory is process-wide. Sync is safe but callers
// must serialize concurrent writes themselves (no internal locking).
unsafe impl<T: Copy + Sync + 'static> Sync for PinnedHostBuffer<T> {}

impl<T: Copy + 'static> PinnedHostBuffer<T> {
    /// Allocate `len` elements of `T` in pinned host memory.
    ///
    /// Returns `Err(PinnedError::ZeroSize)` if `len == 0`.
    /// Returns `Err(PinnedError::NotSupported)` if built without `cuda-kernels`.
    /// Returns `Err(PinnedError::CudaError(code))` if `cudaHostAlloc` fails.
    pub fn new(len: usize) -> Result<Self, PinnedError> {
        if len == 0 {
            return Err(PinnedError::ZeroSize);
        }
        #[cfg(feature = "cuda-kernels")]
        {
            use crate::cuda_bridge::cuda_ffi::cuda_host_alloc_pinned;
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or(PinnedError::CudaError(-1))?;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { cuda_host_alloc_pinned(&mut ptr, bytes) };
            if rc != 0 || ptr.is_null() {
                return Err(PinnedError::CudaError(rc));
            }
            Ok(Self {
                ptr: ptr as *mut T,
                len,
                _marker: PhantomData,
            })
        }
        #[cfg(not(feature = "cuda-kernels"))]
        {
            let _ = len; // suppress unused warning
            Err(PinnedError::NotSupported)
        }
    }

    /// Length in elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Size in bytes (`len * sizeof::<T>`).
    pub fn byte_size(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Raw const pointer for FFI calls.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Raw mut pointer for FFI calls.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Immutable slice view of the pinned buffer.
    pub fn as_slice(&self) -> &[T] {
        if self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Mutable slice view of the pinned buffer.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<T: Copy + 'static> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(feature = "cuda-kernels")]
        unsafe {
            use crate::cuda_bridge::cuda_ffi::cuda_free_host_pinned;
            let rc = cuda_free_host_pinned(self.ptr as *mut std::ffi::c_void);
            if rc != 0 {
                // Drop must not panic. Surface the issue via stderr only —
                // CYCLE-PROFILE telemetry picks up the leak signature если
                // последующие allocations начнут падать.
                eprintln!(
                    "[CUDA-PINNED] cudaFreeHost returned {} on drop of {}-element buffer",
                    rc, self.len
                );
            }
        }
        self.ptr = std::ptr::null_mut();
    }
}

// ─── PinnedRegistration ──────────────────────────────────────────────────────

/// RAII handle to a pinned-via-register existing host memory range.
///
/// Wraps `cudaHostRegister` + `cudaHostUnregister`. The wrapped range MUST
/// outlive this handle — typically held alongside an existing `Vec<T>` or
/// `ndarray::Array<T, _>` so substrate's owned tensors gain pinned-transfer
/// semantics without a copy into a separate `PinnedHostBuffer`.
///
/// # Example
///
/// ```ignore
/// use polaris_core::cuda_pinned::PinnedRegistration;
///
/// let mut tensor: Vec<f32> = vec![0.0; 4096];
/// // Pin the existing allocation в-place.
/// let _pin = unsafe {
///     PinnedRegistration::new(
///         tensor.as_mut_ptr() as *mut _,
///         tensor.len() * std::mem::size_of::<f32>(),
///     )?
/// };
/// // Now `tensor` participates in async memcpy without driver-side staging.
/// // When `_pin` drops at end of scope, the range is unregistered before
/// // `tensor` itself is freed.
/// ```
pub struct PinnedRegistration {
    ptr: *mut std::ffi::c_void,
}

// SAFETY: pinned ranges are process-wide; Send is safe.
unsafe impl Send for PinnedRegistration {}
unsafe impl Sync for PinnedRegistration {}

impl PinnedRegistration {
    /// Register an existing host memory range as pinned.
    ///
    /// Returns `Err(PinnedError::ZeroSize)` if `bytes == 0`.
    /// Returns `Err(PinnedError::NullPointer)` if `ptr` is null.
    /// Returns `Err(PinnedError::NotSupported)` if built without `cuda-kernels`.
    /// Returns `Err(PinnedError::CudaError(code))` if `cudaHostRegister` fails.
    ///
    /// # Safety
    /// The caller must ensure that `ptr` points to a live allocation of at
    /// least `bytes`, and that the allocation remains alive until this
    /// `PinnedRegistration` is dropped. Freeing the underlying memory before
    /// drop is undefined behaviour.
    pub unsafe fn new(ptr: *mut std::ffi::c_void, bytes: usize) -> Result<Self, PinnedError> {
        if bytes == 0 {
            return Err(PinnedError::ZeroSize);
        }
        if ptr.is_null() {
            return Err(PinnedError::NullPointer);
        }
        #[cfg(feature = "cuda-kernels")]
        {
            use crate::cuda_bridge::cuda_ffi::cuda_host_register_range;
            let rc = cuda_host_register_range(ptr, bytes);
            if rc != 0 {
                return Err(PinnedError::CudaError(rc));
            }
            Ok(Self { ptr })
        }
        #[cfg(not(feature = "cuda-kernels"))]
        {
            let _ = (ptr, bytes);
            Err(PinnedError::NotSupported)
        }
    }

    /// Raw pointer to the pinned region (same value originally registered).
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }
}

impl Drop for PinnedRegistration {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(feature = "cuda-kernels")]
        unsafe {
            use crate::cuda_bridge::cuda_ffi::cuda_host_unregister_range;
            let rc = cuda_host_unregister_range(self.ptr);
            if rc != 0 {
                eprintln!("[CUDA-PINNED] cudaHostUnregister returned {} on drop", rc);
            }
        }
        self.ptr = std::ptr::null_mut();
    }
}

// ─── DevicePooledBuffer ──────────────────────────────────────────────────────

/// RAII handle to a device-side memory buffer allocated via the stream-ordered
/// pool (`cudaMallocAsync` → falls back к `cudaMalloc` on ancient drivers).
///
/// Pairs naturally with [`PinnedHostBuffer`] for substrate's hot CPU↔GPU
/// transfer paths: the host side is pinned, the device side is pooled, both
/// freed automatically on drop. Removes the explicit `cudaFree` cleanup
/// chains that proliferate around every multi-allocation kernel call.
///
/// # Example
///
/// ```ignore
/// use polaris_core::cuda_pinned::{PinnedHostBuffer, DevicePooledBuffer};
///
/// let mut host = PinnedHostBuffer::<f32>::new(1024)?;
/// let dev = unsafe { DevicePooledBuffer::new(host.byte_size())? };
/// // ... copy host → dev via memcpy_async ...
/// // Both buffers freed when they go out of scope.
/// ```
pub struct DevicePooledBuffer {
    ptr: *mut std::ffi::c_void,
    bytes: usize,
}

// SAFETY: device memory pointer is not thread-local. Send is safe but Sync is
// NOT — concurrent writes to a device buffer through this handle is undefined.
unsafe impl Send for DevicePooledBuffer {}

impl DevicePooledBuffer {
    /// Allocate `bytes` of device memory via the stream-ordered pool.
    ///
    /// Returns `Err(PinnedError::ZeroSize)` if `bytes == 0`.
    /// Returns `Err(PinnedError::NotSupported)` if built without `cuda-kernels`.
    /// Returns `Err(PinnedError::CudaError(code))` if allocation fails.
    ///
    /// # Safety
    /// This is `unsafe` because allocating device memory requires а live
    /// CUDA context. Caller must ensure the CUDA driver is initialised
    /// (substrate normally does this via `PolarisKernels::available()` check
    /// at startup).
    pub unsafe fn new(bytes: usize) -> Result<Self, PinnedError> {
        if bytes == 0 {
            return Err(PinnedError::ZeroSize);
        }
        #[cfg(feature = "cuda-kernels")]
        {
            use crate::cuda_bridge::cuda_ffi::cuda_malloc_pooled;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc = cuda_malloc_pooled(&mut ptr, bytes);
            if rc != 0 || ptr.is_null() {
                return Err(PinnedError::CudaError(rc));
            }
            Ok(Self { ptr, bytes })
        }
        #[cfg(not(feature = "cuda-kernels"))]
        {
            let _ = bytes;
            Err(PinnedError::NotSupported)
        }
    }

    /// Raw device pointer.
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.ptr
    }

    /// Size in bytes.
    pub fn byte_size(&self) -> usize {
        self.bytes
    }
}

impl Drop for DevicePooledBuffer {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(feature = "cuda-kernels")]
        unsafe {
            use crate::cuda_bridge::cuda_ffi::cuda_free_pooled;
            let rc = cuda_free_pooled(self.ptr);
            if rc != 0 {
                eprintln!(
                    "[CUDA-PINNED] cuda_free_pooled returned {} on drop of {}-byte buffer",
                    rc, self.bytes
                );
            }
        }
        self.ptr = std::ptr::null_mut();
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_error_display_includes_code() {
        let err = PinnedError::CudaError(42);
        let msg = format!("{}", err);
        assert!(
            msg.contains("42"),
            "error message must include the cuda code"
        );
    }

    #[test]
    fn pinned_error_display_not_supported() {
        let err = PinnedError::NotSupported;
        let msg = format!("{}", err);
        assert!(msg.contains("not supported"));
    }

    #[test]
    fn zero_size_rejected() {
        let r = PinnedHostBuffer::<f32>::new(0);
        assert_eq!(r.err(), Some(PinnedError::ZeroSize));
    }

    #[test]
    fn registration_zero_size_rejected() {
        let r = unsafe { PinnedRegistration::new(0x1000 as *mut _, 0) };
        assert_eq!(r.err(), Some(PinnedError::ZeroSize));
    }

    #[test]
    fn registration_null_pointer_rejected() {
        let r = unsafe { PinnedRegistration::new(std::ptr::null_mut(), 64) };
        assert_eq!(r.err(), Some(PinnedError::NullPointer));
    }

    // The following tests require a live CUDA context. They are exercised
    // by the K-laws regression suite during Sprint #71-A validation phase
    // (Task 71-A.5) which runs against substrate's actual GPU.

    #[cfg(feature = "cuda-kernels")]
    #[test]
    #[ignore = "requires live CUDA context — run via K-laws regression suite"]
    fn pinned_buffer_round_trip() {
        let mut buf = PinnedHostBuffer::<f32>::new(64).expect("alloc");
        assert_eq!(buf.len(), 64);
        assert_eq!(buf.byte_size(), 64 * std::mem::size_of::<f32>());
        for (i, v) in buf.as_mut_slice().iter_mut().enumerate() {
            *v = i as f32;
        }
        let s = buf.as_slice();
        assert_eq!(s[10], 10.0);
        assert_eq!(s[63], 63.0);
    }

    #[cfg(feature = "cuda-kernels")]
    #[test]
    #[ignore = "requires live CUDA context — run via K-laws regression suite"]
    fn pinned_registration_round_trip() {
        let mut owned: Vec<f32> = vec![0.0; 256];
        let bytes = owned.len() * std::mem::size_of::<f32>();
        {
            let _pin = unsafe { PinnedRegistration::new(owned.as_mut_ptr() as *mut _, bytes) }
                .expect("register");
            // Mutate while pinned — must work as normal memory.
            owned[0] = 1.0;
            owned[255] = 255.0;
        }
        // After unregister, owned still usable.
        assert_eq!(owned[0], 1.0);
        assert_eq!(owned[255], 255.0);
    }
}
