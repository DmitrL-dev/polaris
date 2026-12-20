//! Prepared fixtures only. Native execution, including Miri, needs a later grant.
use super::OwnedRepr;
use crate::c1_storage_copy::C1StorageCopyError;
use crate::{s, Array, Array1, Array2, Dimension};
use alloc::vec::Vec;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::ptr::NonNull;

fn bits<D: Dimension>(array: &Array<f32, D>) -> Vec<u32> {
    array.iter().map(|value| value.to_bits()).collect()
}

fn matrix() -> Array2<f32> {
    let mut data = Vec::with_capacity(32);
    data.extend((0..12).map(|value| value as f32));
    Array2::from_shape_vec((3, 4), data).unwrap()
}

// Test the private storage primitive, NOT a public Array with uninitialized
// backing. Public assume_init promises that ALL owned storage is initialized.
// Only logical slots 2 and 5 and the separately checked spare slot 10 are set.
// The remaining slots stay MaybeUninit throughout construction and copying.
fn holes() -> (OwnedRepr<f32>, NonNull<f32>) {
    let mut storage = Vec::<MaybeUninit<f32>>::with_capacity(16);
    storage.resize_with(8, MaybeUninit::uninit);
    storage[2].write(f32::from_bits(0x8000_0000));
    storage[5].write(f32::from_bits(0x7fc1_2345));
    assert!(storage.capacity() > 10);
    // SAFETY: slot 10 is in the allocation's spare capacity and is aligned.
    // This writes a MaybeUninit value without changing the vector's length.
    unsafe {
        storage.as_mut_ptr().add(10).write(MaybeUninit::new(f32::from_bits(0x3f00_0001)));
    }
    let len = storage.len();
    let capacity = storage.capacity();
    let base = crate::extension::nonnull::nonnull_from_vec_data(&mut storage).cast::<f32>();
    // SAFETY: slot 2 is within the allocation and has been initialized above.
    let ptr = unsafe { NonNull::new_unchecked(base.as_ptr().add(2)) };
    let _allocation = ManuallyDrop::new(storage);
    (OwnedRepr { ptr: base, len, capacity }, ptr)
}

#[test]
fn rank_one_preserves_float_bits_and_spare_capacity() {
    let words = [0x8000_0000, 0x7fc1_2345, 0x7f81_2345, 0x7f80_0000];
    let mut storage = Vec::with_capacity(32);
    storage.extend(words.iter().map(|word| f32::from_bits(*word)));
    let source = Array1::from_vec(storage);
    let before = source.c1_storage_layout().unwrap();
    let pointer = source.as_ptr();
    let copied = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(copied.c1_storage_layout().unwrap(), before);
    assert_eq!(copied.shape(), source.shape());
    assert_eq!(copied.strides(), source.strides());
    assert_eq!(bits(&copied), words.to_vec());
    assert_eq!(bits(&source), words.to_vec());
    assert_eq!(source.as_ptr(), pointer);
    assert_ne!(copied.as_ptr(), pointer);
}

#[test]
fn initialized_hidden_backing_and_offset_survive() {
    let source = matrix().slice_move(s![1..2, ..]);
    let before = source.c1_storage_layout().unwrap();
    assert_eq!(before.backing_len, 12);
    assert_eq!(before.logical_offset, 4);
    let copied = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(copied.c1_storage_layout().unwrap(), before);
    assert_eq!(bits(&copied), bits(&source));
    // All backing elements in this fixture are initialized, so consuming export
    // is permitted here. Do not apply it to holes().
    let (backing, offset) = copied.into_raw_vec_and_offset();
    assert_eq!(backing.capacity(), before.capacity);
    assert_eq!(offset, Some(4));
    assert_eq!(backing, (0..12).map(|value| value as f32).collect::<Vec<_>>());
}

#[test]
fn reversed_stepped_matrix_is_not_normalized() {
    let source = matrix().slice_move(s![..;-1, ..;2]);
    let before = source.c1_storage_layout().unwrap();
    assert_eq!(source.strides(), &[-4, 2]);
    assert_eq!(before.logical_offset, 8);
    assert!(source.as_slice().is_none());
    let copied = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(copied.shape(), source.shape());
    assert_eq!(copied.strides(), source.strides());
    assert_eq!(copied.c1_storage_layout().unwrap(), before);
    assert_eq!(bits(&copied), bits(&source));
    assert!(copied.as_slice().is_none());
}

#[test]
fn transposed_matrix_keeps_axis_order() {
    let source = matrix().reversed_axes();
    let before = source.c1_storage_layout().unwrap();
    assert_eq!(source.shape(), &[4, 3]);
    assert_eq!(source.strides(), &[1, 4]);
    let copied = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(copied.shape(), source.shape());
    assert_eq!(copied.strides(), source.strides());
    assert_eq!(copied.c1_storage_layout().unwrap(), before);
    assert_eq!(bits(&copied), bits(&source));
}

#[test]
fn empty_slice_keeps_nonzero_physical_offset() {
    let source = Array1::from_vec(vec![0.0f32, 1.0, 2.0, 3.0])
        .slice_move(s![2..]).slice_move(s![0..0]);
    let before = source.c1_storage_layout().unwrap();
    assert_eq!(before.logical_offset, 2);
    assert_eq!(source.c1_storage_metadata().2, None);
    let copied = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(copied.c1_storage_layout().unwrap(), before);
    assert_eq!(copied.c1_storage_metadata(), source.c1_storage_metadata());
    assert_eq!(copied.shape(), source.shape());
    assert_eq!(copied.strides(), source.strides());
}

#[test]
fn zero_capacity_empty_array_needs_zero_storage_grant() {
    let source = Array1::<f32>::from_vec(Vec::new());
    let copied = source.c1_try_clone_storage(0).unwrap();
    assert_eq!(copied.c1_storage_layout().unwrap(), source.c1_storage_layout().unwrap());
    assert_eq!(copied.shape(), source.shape());
    assert_eq!(copied.strides(), source.strides());
    assert_eq!(copied.c1_storage_layout().unwrap().storage_bytes, 0);
}

#[test]
fn empty_reserved_storage_keeps_capacity_without_reading_values() {
    let source = Array1::<f32>::from_vec(Vec::with_capacity(19));
    let before = source.c1_storage_layout().unwrap();
    assert_eq!(before.backing_len, 0);
    assert!(before.capacity >= 19);
    let copied = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(copied.c1_storage_layout().unwrap(), before);
    assert!(copied.is_empty());
}

#[test]
fn hidden_uninitialized_slots_are_not_materialized_as_values() {
    let (source, pointer) = holes();
    let before = source.c1_f32_storage_layout(pointer).unwrap();
    let (copied, new_pointer) = source.c1_try_clone_f32_storage(pointer, before.storage_bytes).unwrap();
    assert_eq!(copied.c1_f32_storage_layout(new_pointer).unwrap(), before);
    // SAFETY: holes() explicitly initialized slots 2, 5 and 10. No other slot
    // is read as a value, and no public Array is constructed over this storage.
    unsafe {
        for (index, expected) in [(2, 0x8000_0000), (5, 0x7fc1_2345), (10, 0x3f00_0001)].iter() {
            assert_eq!(source.ptr.as_ptr().add(*index).read().to_bits(), *expected);
            assert_eq!(copied.ptr.as_ptr().add(*index).read().to_bits(), *expected);
        }
    }
    // Dropping both exercises OwnedRepr<f32>'s len=0 deallocation path.
}

#[test]
fn empty_one_past_pointer_with_hidden_holes_is_preserved() {
    let (source, _) = holes();
    let capacity = source.capacity;
    // SAFETY: one-past pointer is within the allocation's pointer range. It is
    // passed as metadata only and never dereferenced. No Array is constructed.
    let pointer = unsafe { NonNull::new_unchecked(source.ptr.as_ptr().add(capacity)) };
    let before = source.c1_f32_storage_layout(pointer).unwrap();
    assert_eq!(before.logical_offset, capacity);
    let (copied, new_pointer) = source.c1_try_clone_f32_storage(pointer, before.storage_bytes).unwrap();
    assert_eq!(copied.c1_f32_storage_layout(new_pointer).unwrap(), before);
}

#[test]
fn clones_are_independent_and_baseline_can_be_reused() {
    let source = Array1::from_vec(vec![1.0f32, -0.0, f32::from_bits(0x7fc1_2345)]).slice_move(s![1..]);
    let before = source.c1_storage_layout().unwrap();
    let first = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    // SAFETY: first owns its independent allocation. Its first logical slot is
    // initialized, correctly aligned and in bounds; no references alias it.
    unsafe { first.ptr.as_ptr().write(9.0); }
    let second = source.c1_try_clone_storage(before.storage_bytes).unwrap();
    assert_eq!(bits(&source), vec![0x8000_0000, 0x7fc1_2345]);
    assert_eq!(bits(&second), bits(&source));
    assert_eq!(bits(&first)[0], 9.0f32.to_bits());
    assert_ne!(first.data.ptr, second.data.ptr);
    assert_eq!(second.c1_storage_layout().unwrap(), before);
}

#[test]
fn capacity_byte_limit_rejects_without_changing_source() {
    let mut storage = Vec::with_capacity(16);
    storage.extend([-0.0f32, f32::from_bits(0x7fc1_2345)].iter().copied());
    let source = Array1::from_vec(storage);
    let before = source.c1_storage_layout().unwrap();
    let pointer = source.ptr;
    assert!(before.storage_bytes > source.len() * 4);
    let error = source.c1_try_clone_storage(before.storage_bytes - 1).err().unwrap();
    assert_eq!(error, C1StorageCopyError::ByteLimitExceeded {
        required_bytes: before.storage_bytes,
        limit_bytes: before.storage_bytes - 1,
    });
    assert_eq!(source.c1_storage_layout().unwrap(), before);
    assert_eq!(source.ptr, pointer);
    assert_eq!(bits(&source), vec![0x8000_0000, 0x7fc1_2345]);
    assert!(source.c1_try_clone_storage(before.storage_bytes).is_ok());
}
