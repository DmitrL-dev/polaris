use crate::extension::nonnull;
#[cfg(not(feature = "std"))]
use alloc::borrow::ToOwned;
use alloc::slice;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use std::mem;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;

#[allow(unused_imports)]
use rawpointer::PointerExt;

/// Array's representation.
///
/// *Don’t use this type directly—use the type alias
/// [`Array`](crate::Array) for the array type!*
// Like a Vec, but with non-unique ownership semantics
//
// repr(C) to make it transmutable OwnedRepr<A> -> OwnedRepr<B> if
// transmutable A -> B.
#[derive(Debug)]
#[repr(C)]
pub struct OwnedRepr<A>
{
    ptr: NonNull<A>,
    len: usize,
    capacity: usize,
}

impl<A> OwnedRepr<A>
{
    pub(crate) fn from(v: Vec<A>) -> Self
    {
        let mut v = ManuallyDrop::new(v);
        let len = v.len();
        let capacity = v.capacity();
        let ptr = nonnull::nonnull_from_vec_data(&mut v);
        Self { ptr, len, capacity }
    }

    pub(crate) fn into_vec(self) -> Vec<A>
    {
        ManuallyDrop::new(self).take_as_vec()
    }

    pub(crate) fn as_slice(&self) -> &[A]
    {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[cfg(feature = "c1-storage-metadata-v1")]
    pub(crate) fn c1_storage_capacity(&self) -> usize
    {
        self.capacity
    }

    pub(crate) fn len(&self) -> usize
    {
        self.len
    }

    pub(crate) fn as_ptr(&self) -> *const A
    {
        self.ptr.as_ptr()
    }

    pub(crate) fn as_nonnull_mut(&mut self) -> NonNull<A>
    {
        self.ptr
    }

    /// Return end pointer
    pub(crate) fn as_end_nonnull(&self) -> NonNull<A>
    {
        unsafe { self.ptr.add(self.len) }
    }

    /// Reserve `additional` elements; return the new pointer
    ///
    /// ## Safety
    ///
    /// Note that existing pointers into the data are invalidated
    #[must_use = "must use new pointer to update existing pointers"]
    pub(crate) fn reserve(&mut self, additional: usize) -> NonNull<A>
    {
        self.modify_as_vec(|mut v| {
            v.reserve(additional);
            v
        });
        self.as_nonnull_mut()
    }

    /// Set the valid length of the data
    ///
    /// ## Safety
    ///
    /// The first `new_len` elements of the data should be valid.
    pub(crate) unsafe fn set_len(&mut self, new_len: usize)
    {
        debug_assert!(new_len <= self.capacity);
        self.len = new_len;
    }

    /// Return the length (number of elements in total)
    pub(crate) fn release_all_elements(&mut self) -> usize
    {
        let ret = self.len;
        self.len = 0;
        ret
    }

    /// Cast self into equivalent repr of other element type
    ///
    /// ## Safety
    ///
    /// Caller must ensure the two types have the same representation.
    /// **Panics** if sizes don't match (which is not a sufficient check).
    pub(crate) unsafe fn data_subst<B>(self) -> OwnedRepr<B>
    {
        // necessary but not sufficient check
        assert_eq!(mem::size_of::<A>(), mem::size_of::<B>());
        let self_ = ManuallyDrop::new(self);
        OwnedRepr {
            ptr: self_.ptr.cast::<B>(),
            len: self_.len,
            capacity: self_.capacity,
        }
    }

    fn modify_as_vec(&mut self, f: impl FnOnce(Vec<A>) -> Vec<A>)
    {
        let v = self.take_as_vec();
        *self = Self::from(f(v));
    }

    fn take_as_vec(&mut self) -> Vec<A>
    {
        let capacity = self.capacity;
        let len = self.len;
        self.len = 0;
        self.capacity = 0;
        unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), len, capacity) }
    }
}

impl<A> Clone for OwnedRepr<A>
where A: Clone
{
    fn clone(&self) -> Self
    {
        Self::from(self.as_slice().to_owned())
    }

    fn clone_from(&mut self, other: &Self)
    {
        let mut v = self.take_as_vec();
        let other = other.as_slice();

        if v.len() > other.len() {
            v.truncate(other.len());
        }
        let (front, back) = other.split_at(v.len());
        v.clone_from_slice(front);
        v.extend_from_slice(back);
        *self = Self::from(v);
    }
}

impl<A> Drop for OwnedRepr<A>
{
    fn drop(&mut self)
    {
        if self.capacity > 0 {
            // correct because: If the elements don't need dropping, an
            // empty Vec is ok. Only the Vec's allocation needs dropping.
            //
            // implemented because: in some places in ndarray
            // where A: Copy (hence does not need drop) we use uninitialized elements in
            // vectors. Setting the length to 0 avoids that the vector tries to
            // drop, slice or otherwise produce values of these elements.
            // (The details of the validity letting this happen with nonzero len, are
            // under discussion as of this writing.)
            if !mem::needs_drop::<A>() {
                self.len = 0;
            }
            // drop as a Vec.
            self.take_as_vec();
        }
    }
}

unsafe impl<A> Sync for OwnedRepr<A> where A: Sync {}
unsafe impl<A> Send for OwnedRepr<A> where A: Send {}
#[cfg(feature = "c1-storage-copy-v1")]
impl OwnedRepr<f32> {
    pub(crate) fn c1_f32_storage_layout(
        &self,
        logical_ptr: NonNull<f32>,
    ) -> Result<crate::c1_storage_copy::C1F32StorageLayout, crate::c1_storage_copy::C1StorageCopyError> {
        use crate::c1_storage_copy::{C1F32StorageLayout, C1StorageCopyError};
        let slot_bytes = mem::size_of::<f32>();
        let storage_bytes = self.capacity.checked_mul(slot_bytes)
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or(C1StorageCopyError::InvalidStorageMetadata)?;
        if self.len > self.capacity {
            return Err(C1StorageCopyError::InvalidStorageMetadata);
        }
        // Addresses are used only for checked relative metadata. They are not
        // returned, persisted or converted back into pointers. The new pointer
        // below is derived from the new allocation's provenance.
        let offset_bytes = (logical_ptr.as_ptr() as usize)
            .checked_sub(self.ptr.as_ptr() as usize)
            .ok_or(C1StorageCopyError::UnsupportedPointerOffset)?;
        if offset_bytes % slot_bytes != 0 || offset_bytes > storage_bytes {
            return Err(C1StorageCopyError::UnsupportedPointerOffset);
        }
        Ok(C1F32StorageLayout {
            backing_len: self.len,
            capacity: self.capacity,
            logical_offset: offset_bytes / slot_bytes,
            storage_bytes,
        })
    }

    pub(crate) fn c1_try_clone_f32_storage(
        &self,
        logical_ptr: NonNull<f32>,
        limit_bytes: usize,
    ) -> Result<(Self, NonNull<f32>), crate::c1_storage_copy::C1StorageCopyError> {
        use crate::c1_storage_copy::C1StorageCopyError;
        let layout = self.c1_f32_storage_layout(logical_ptr)?;
        if layout.storage_bytes > limit_bytes {
            return Err(C1StorageCopyError::ByteLimitExceeded {
                required_bytes: layout.storage_bytes,
                limit_bytes,
            });
        }
        // Keep length zero: hidden or spare slots need not contain f32 values.
        // MaybeUninit<f32> has the same size and alignment as f32.
        let mut storage: Vec<mem::MaybeUninit<f32>> = Vec::new();
        storage.try_reserve_exact(layout.capacity)
            .map_err(|_| C1StorageCopyError::AllocationFailed)?;
        if storage.capacity() != layout.capacity {
            return Err(C1StorageCopyError::ExactCapacityUnavailable {
                expected: layout.capacity,
                actual: storage.capacity(),
            });
        }
        let destination = nonnull::nonnull_from_vec_data(&mut storage);
        if layout.capacity != 0 {
            // SAFETY: a valid OwnedRepr owns capacity f32 slots. The new Vec
            // independently owns the same number of equally aligned slots.
            // The ranges do not overlap and their size fits isize. This untyped
            // copy preserves initialization state, including hidden and spare
            // slots, without making a reference or value of uninitialized f32.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.ptr.cast::<mem::MaybeUninit<f32>>().as_ptr(),
                    destination.as_ptr(),
                    layout.capacity,
                );
            }
        }
        let new_base = destination.cast::<f32>();
        let new_logical = if layout.logical_offset == 0 {
            new_base
        } else {
            // SAFETY: the checked offset is at most capacity, capacity is
            // nonzero on this branch, and the allocation size fits isize.
            // An in-bounds or one-past pointer of this allocation is non-null.
            unsafe { NonNull::new_unchecked(new_base.as_ptr().add(layout.logical_offset)) }
        };
        // Transfer allocation ownership directly, never through a Vec<f32>
        // with a nonzero length over possibly uninitialized hidden storage.
        // OwnedRepr<f32>::drop first clears len, then deallocates with exactly
        // this capacity and the same layout as Vec<MaybeUninit<f32>>.
        let _allocation = ManuallyDrop::new(storage);
        Ok((Self { ptr: new_base, len: layout.backing_len, capacity: layout.capacity }, new_logical))
    }
}

#[cfg(all(test, feature = "c1-storage-copy-v1"))]
mod c1_storage_copy_tests;

