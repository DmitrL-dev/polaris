//! Prepared synthetic array fixtures; not executed by the C1 source-only stage.
use crate::{s, Array1, Array2};
use std::vec::Vec;

fn spare_matrix() -> (Array2<f32>, usize) {
    let mut storage = Vec::with_capacity(32);
    storage.extend([0.0, 1.0, 2.0, 3.0, 4.0, 5.0].iter().copied());
    let capacity = storage.capacity();
    (Array2::from_shape_vec((2, 3), storage).unwrap(), capacity)
}

#[test]
fn contiguous_storage_reports_observed_capacity_without_consuming_owner() {
    let (array, capacity) = spare_matrix();
    let pointer = array.as_ptr();
    assert_eq!(array.c1_storage_metadata(), (6, capacity, Some(0)));
    assert_eq!(array.c1_storage_metadata(), (6, capacity, Some(0)));
    assert_eq!(array.as_ptr(), pointer);
    assert_eq!(array.as_slice().unwrap(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn standard_slice_distinguishes_logical_len_from_backing_len() {
    let (array, capacity) = spare_matrix();
    let array = array.slice_move(s![1..2, ..]);
    assert!(array.is_standard_layout());
    assert_eq!(array.len(), 3);
    assert_eq!(array.as_slice().unwrap(), &[3.0, 4.0, 5.0]);
    assert_eq!(array.c1_storage_metadata(), (6, capacity, Some(3)));
    let (raw, offset) = array.into_raw_vec_and_offset();
    assert_eq!(raw, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(raw.capacity(), capacity);
    assert_eq!(offset, Some(3));
}

#[test]
fn equal_logical_arrays_do_not_hide_distinct_backing_storage() {
    let short = Array1::from_vec(vec![2.0f32, 3.0]);
    let retained = Array1::from_vec(vec![0.0f32, 1.0, 2.0, 3.0]).slice_move(s![2..]);
    assert_eq!(short.shape(), retained.shape());
    assert_eq!(short.strides(), retained.strides());
    assert_eq!(short.as_slice(), retained.as_slice());
    assert_eq!(short.c1_storage_metadata().0, 2);
    assert_eq!(retained.c1_storage_metadata().0, 4);
    assert_eq!(short.c1_storage_metadata().2, Some(0));
    assert_eq!(retained.c1_storage_metadata().2, Some(2));
}

#[test]
fn reversed_storage_keeps_signed_stride_and_original_offset() {
    let (array, capacity) = spare_matrix();
    let array = array.slice_move(s![.., ..;-1]);
    assert_eq!(array.strides(), &[3, -1]);
    assert_eq!(array.c1_storage_metadata(), (6, capacity, Some(2)));
    assert_eq!(array.iter().copied().collect::<Vec<_>>(), vec![2.0, 1.0, 0.0, 5.0, 4.0, 3.0]);
    let (raw, offset) = array.into_raw_vec_and_offset();
    assert_eq!(raw, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(raw.capacity(), capacity);
    assert_eq!(offset, Some(2));
}

#[test]
fn fortran_order_is_not_normalized() {
    let (array, capacity) = spare_matrix();
    let array = array.reversed_axes();
    assert_eq!(array.shape(), &[3, 2]);
    assert_eq!(array.strides(), &[1, 3]);
    assert!(!array.is_standard_layout());
    assert_eq!(array.c1_storage_metadata(), (6, capacity, Some(0)));
    assert_eq!(array.iter().copied().collect::<Vec<_>>(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
}

#[test]
fn empty_view_keeps_backing_counts_and_none_offset() {
    let (array, capacity) = spare_matrix();
    let array = array.slice_move(s![0..0, ..]);
    assert!(array.is_empty());
    assert_eq!(array.c1_storage_metadata(), (6, capacity, None));
    let (raw, offset) = array.into_raw_vec_and_offset();
    assert_eq!(raw.len(), 6);
    assert_eq!(raw.capacity(), capacity);
    assert_eq!(offset, None);
}

#[test]
fn zero_sized_elements_use_existing_offset_convention() {
    let raw = vec![(); 4];
    let capacity = raw.capacity();
    let array = Array1::from_vec(raw).slice_move(s![..;-1]);
    assert_eq!(array.c1_storage_metadata(), (4, capacity, Some(3)));
    let (raw, offset) = array.into_raw_vec_and_offset();
    assert_eq!(raw.len(), 4);
    assert_eq!(raw.capacity(), capacity);
    assert_eq!(offset, Some(3));
}

#[test]
fn non_clone_elements_need_no_clone_bound() {
    struct NoClone { value: u8 }
    let raw = vec![NoClone { value: 7 }, NoClone { value: 9 }];
    let capacity = raw.capacity();
    let array = Array1::from_vec(raw);
    let pointer = array.as_ptr();
    assert_eq!(array.c1_storage_metadata(), (2, capacity, Some(0)));
    assert_eq!(array.as_ptr(), pointer);
    assert_eq!(array[0].value, 7);
    assert_eq!(array[1].value, 9);
}

#[test]
fn raw_float_bits_are_untouched_by_repeated_metadata_reads() {
    let bits = [0x8000_0000u32, 0x7fc1_2345, 0x7f81_2345, 0x7f80_0000];
    let array = Array1::from_vec(bits.iter().map(|value| f32::from_bits(*value)).collect());
    let pointer = array.as_ptr();
    let metadata = array.c1_storage_metadata();
    assert_eq!(array.c1_storage_metadata(), metadata);
    assert_eq!(array.as_ptr(), pointer);
    assert_eq!(array.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), bits.to_vec());
}
