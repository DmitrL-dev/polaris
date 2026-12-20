//! Opt-in storage copies for C1's owned rank-one and rank-two `f32` arrays.
//!
//! This preserves shape, signed strides, backing length, reported capacity and
//! the logical pointer's offset. The allocation has a new address. Hidden and
//! spare storage is copied without interpreting it as initialized `f32` values.
//! This is a typed, in-process copy, not serialization or a full checkpoint.

use crate::{Array, ArrayBase, Dimension, Ix1, Ix2};

/// Storage metadata without addresses or reads of hidden elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct C1F32StorageLayout {
    /// Internal backing length, which can exceed the logical array length.
    pub backing_len: usize,
    /// Capacity reported by the owning representation, in `f32` slots.
    pub capacity: usize,
    /// Offset from the allocation base, in slots, including for empty arrays.
    /// This can equal `capacity` for a one-past-end empty array.
    pub logical_offset: usize,
    /// `capacity * size_of::<f32>()`; excludes allocator overhead and RSS.
    pub storage_bytes: usize,
}

/// A rejected storage copy leaves the source unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C1StorageCopyError {
    /// Backing length exceeds capacity, or the allocation size is invalid.
    InvalidStorageMetadata,
    /// The logical pointer cannot be represented inside this allocation range.
    /// No normalization of an unsupported empty pointer is attempted.
    UnsupportedPointerOffset,
    /// The requested allocation exceeds the caller's local byte grant.
    ByteLimitExceeded {
        /// Required destination storage, excluding allocator overhead.
        required_bytes: usize,
        /// Grant supplied by the caller.
        limit_bytes: usize,
    },
    /// The fallible reservation returned an error.
    AllocationFailed,
    /// The allocator returned a different reported capacity.
    /// The temporary allocation is discarded; an approximate copy is not used.
    ExactCapacityUnavailable {
        /// Source capacity that must be preserved.
        expected: usize,
        /// Capacity observed on the new allocation.
        actual: usize,
    },
}

fn clone_fixed<D: Dimension + Copy>(
    array: &Array<f32, D>,
    limit_bytes: usize,
) -> Result<Array<f32, D>, C1StorageCopyError> {
    let (data, ptr) = array.data.c1_try_clone_f32_storage(array.ptr, limit_bytes)?;
    // The source is a valid ArrayBase. The new allocation has the same reported
    // capacity, initialization state and relative pointer; copying fixed-size
    // dimensions and strides therefore preserves its indexing invariants.
    // Do not use from_data_ptr: its debug validation forms a whole-backing slice.
    Ok(ArrayBase {
        data,
        ptr,
        dim: array.dim,
        strides: array.strides,
    })
}

macro_rules! fixed_storage_api {
    ($dimension:ty) => {
        impl Array<f32, $dimension> {
            /// Observe owned storage without allocating or reading hidden slots.
            ///
            /// Unlike `c1_storage_metadata`, this reports a checked physical
            /// offset even for an empty array. The existing metadata API is
            /// unchanged. This observation does not establish initialization.
            pub fn c1_storage_layout(&self) -> Result<C1F32StorageLayout, C1StorageCopyError> {
                self.data.c1_f32_storage_layout(self.ptr)
            }

            /// Copy owned storage exactly within a local destination-byte grant.
            ///
            /// Shape, strides, backing length, capacity, pointer offset and the
            /// initialization state of every reported-capacity slot are retained.
            /// No hidden slot is turned into a Rust `f32` value or byte slice.
            /// The source is borrowed and remains unchanged on success or error.
            ///
            /// `limit_bytes` bounds the requested destination storage only. It
            /// does not cover allocator overhead, retained source storage, stack,
            /// other checkpoint sections, or process RSS. The enclosing caller
            /// must reserve and enforce its aggregate resource limits separately.
            /// An allocator's excess capacity is rejected after reservation; this
            /// API alone cannot guarantee an allocator's transient physical usage.
            pub fn c1_try_clone_storage(
                &self,
                limit_bytes: usize,
            ) -> Result<Self, C1StorageCopyError> {
                clone_fixed(self, limit_bytes)
            }
        }
    };
}

fixed_storage_api!(Ix1);
fixed_storage_api!(Ix2);
