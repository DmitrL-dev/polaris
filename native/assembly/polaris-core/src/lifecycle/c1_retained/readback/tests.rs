//! Prepared storage/arithmetic fixtures, NOT_RUN. No Organism or native exporter.
//! Local helpers only: native lifetime/type/privacy/sham evidence is still absent.
use super::*;

fn layout() -> Layout {
    Layout { bytes: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24], identities: [0, 0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 1, 1, 1, 1, 3, 1, 1, 3, 71, 1, 9] }
}

#[test]
fn aggregate_output_counts_identity_bytes_in_addition_to_all_sections() {
    assert_eq!(layout().totals(), Ok((300, 114, 300 + 114 * size_of::<usize>())));
    let mut too_large = layout();
    too_large.bytes = [MAX_IMAGE_GRANTS, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(too_large.totals(), Err(C1RetainedError::ComponentGrants));
}

#[test]
fn checked_layout_rejects_byte_word_and_multiplication_overflows() {
    for (bytes, identities) in [
        ([usize::MAX; SECTIONS], [0; SECTIONS]),
        ([0; SECTIONS], [usize::MAX; SECTIONS]),
        ([0; SECTIONS], [usize::MAX / size_of::<usize>() + 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ] {
        assert_eq!(Layout { bytes, identities }.totals(), Err(C1RetainedError::ComponentGrants));
    }
}

#[test]
fn named_budget_includes_capture_external_output_and_inline_at_the_limit() {
    let grants = C1ReadbackGrants { external_reservation_bytes: 200, output_allowance_bytes: 300 };
    let capture = MAX_HEAP_GRANTS - 200 - 300 - 400;
    assert_eq!(reserved_sum(capture, grants, 400), Ok(MAX_HEAP_GRANTS));
    assert_eq!(reserved_sum(capture, grants, 401), Err(C1RetainedError::ComponentGrants));
    assert_eq!(reserved_sum(usize::MAX, grants, 0), Err(C1RetainedError::ComponentGrants));
    for output in [0, MAX_IMAGE_GRANTS + 1, usize::MAX] {
        assert_eq!(reserved_sum(0, C1ReadbackGrants {
            external_reservation_bytes: 0, output_allowance_bytes: output,
        }, 0), Err(C1RetainedError::ComponentGrants));
    }
}

#[test]
fn exact_lane_split_preserves_order_and_disjoint_writes() {
    let mut lane = [0u8; 300];
    let parts = split_lanes(&mut lane, layout().bytes).unwrap();
    for (i, part) in parts.into_iter().enumerate() {
        assert_eq!(part.len(), i + 1);
        part.fill((i + 1) as u8);
    }
    let mut offset = 0;
    for length in 1..=24 {
        assert_eq!(&lane[offset..offset + length], vec![length as u8; length].as_slice());
        offset += length;
    }
}

#[test]
fn lane_split_rejects_wrong_total_or_overflow_before_splitting() {
    let mut lane = [0u8; 299];
    assert!(matches!(split_lanes(&mut lane, layout().bytes), Err(C1RetainedError::ReadbackLayout)));
    assert!(matches!(split_lanes(&mut lane, [usize::MAX; SECTIONS]), Err(C1RetainedError::ReadbackLayout)));
    let mut empty: [usize; 0] = [];
    assert_eq!(split_lanes(&mut empty, [0; SECTIONS]).unwrap().len(), SECTIONS);
}

#[test]
fn output_pair_can_be_reused_without_reserve_and_keeps_actual_capacity() {
    let layout = layout();
    let mut storage = Storage::allocate(layout, 4096).unwrap();
    let capacity = (storage.bytes.capacity(), storage.identities.capacity());
    let pointers = (storage.bytes.as_ptr(), storage.identities.as_ptr());
    for value in [17u8, 31] {
        for part in split_lanes(&mut storage.bytes, layout.bytes).unwrap() { part.fill(value); }
        for part in split_lanes(&mut storage.identities, layout.identities).unwrap() { part.fill(value as usize); }
        storage.check_capacity(4096).unwrap();
        assert_eq!((storage.bytes.capacity(), storage.identities.capacity()), capacity);
        assert_eq!((storage.bytes.as_ptr(), storage.identities.as_ptr()), pointers);
        assert!(storage.bytes.iter().all(|&found| found == value));
        assert!(storage.identities.iter().all(|&found| found == value as usize));
    }
    assert!(matches!(Storage::allocate(layout, 1), Err(C1RetainedError::ComponentGrants)));
}
