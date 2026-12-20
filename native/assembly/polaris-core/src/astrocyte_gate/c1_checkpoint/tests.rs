//! Prospective Rust fixtures only. No execution or type qualification claimed.
//! These construct a two-unit leaf, never Organism, Cortex, run_cycle or a birth.
use super::*;

fn fixture(window: usize, count: usize) -> (Option<AstrocyteGate>, Option<Array1<f32>>) {
    let mut gate = AstrocyteGate::new(2);
    gate.ap_window = window; gate.ap_history = VecDeque::with_capacity(count + 3);
    for i in 0..count { gate.ap_history.push_back(vec![i % 2 == 0, true]); }
    gate.calcium = vec![f32::from_bits(0x8000_0000), f32::from_bits(0x7fc0_1234)];
    gate.ap_counts = vec![count, count]; gate.total_growth_cycles = 17; gate.total_pair_updates = 31;
    let last = Some(Array1::from_vec(vec![f32::from_bits(0x7fc0_4321), -0.0]));
    (Some(gate), last)
}
fn image(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Vec<u8> {
    let mut out = Vec::new(); emit_pair(gate, last, |part| { out.extend_from_slice(part); Ok(()) }).unwrap(); out
}
fn capture(gate: &mut Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> C1AstroPairCheckpoint {
    C1AstroPairCheckpoint::capture_at_c93(gate, last, 93, HEAP_LIMIT, IMAGE_LIMIT).unwrap()
}
fn suffix(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>, last: &mut Option<Array1<f32>>, awake: [bool; 2]) {
    let h_before_blend = Array1::from_vec(vec![0.8, -0.3]);
    let h_after_blend = Array1::from_vec(vec![0.6, 0.7]);
    for (offset, wake) in awake.into_iter().enumerate() {
        let cycle = 94 + offset;
        cp.begin_cycle(gate, last, cycle).unwrap(); cp.record_awake(cycle, wake).unwrap();
        if wake {
            cp.write_last(gate, last, cycle, &h_before_blend).unwrap();
            if let Some(g) = gate.as_mut() { g.c1_update(&h_after_blend, cp); }
        }
        cp.finish_cycle(gate, last, cycle).unwrap();
    }
}

#[test]
fn two_overwrites_restore_first_array_and_original_history_buffers() {
    let (mut gate, mut last) = fixture(2, 2);
    let before = image(&gate, &last); let original_last = last.as_ref().unwrap().as_ptr();
    let original_queue = buffer(&gate.as_ref().unwrap().ap_history);
    let original_bitmap = gate.as_ref().unwrap().ap_history[0].as_ptr();
    let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
    suffix(&mut cp, &mut gate, &mut last, [true, true]);
    cp.prepare_restore(&mut gate, &mut last, 95, &section).unwrap().commit_pair_only().unwrap();
    assert_eq!(image(&gate, &last), before); assert_eq!(last.as_ref().unwrap().as_ptr(), original_last);
    assert_eq!(buffer(&gate.as_ref().unwrap().ap_history), original_queue);
    assert_eq!(gate.as_ref().unwrap().ap_history[0].as_ptr(), original_bitmap);
    assert_eq!(cp.phase, Phase::Restored); assert!(gate.as_ref().unwrap().c1_is_armed());
    assert!(cp.begin_cycle(&gate, &last, 94).is_err());
}

#[test]
fn zero_window_and_overfull_window_restore_without_truncating_originals() {
    for (window, count) in [(0, 0), (1, 3)] {
        let (mut gate, mut last) = fixture(window, count); let before = image(&gate, &last);
        let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
        suffix(&mut cp, &mut gate, &mut last, [true, true]);
        cp.prepare_restore(&mut gate, &mut last, 95, &section).unwrap().commit_pair_only().unwrap();
        assert_eq!(image(&gate, &last), before);
    }
}

#[test]
fn absent_gate_and_original_none_are_distinct_from_no_overwrite() {
    for awake in [[false, false], [true, false], [false, true], [true, true]] {
        let mut gate = None; let mut last = None; let mut cp = capture(&mut gate, &last);
        let section = cp.canonical_bytes().to_vec(); suffix(&mut cp, &mut gate, &mut last, awake);
        assert_eq!(cp.retained_last.is_some(), awake.iter().any(|x| *x));
        cp.prepare_restore(&mut gate, &mut last, 95, &section).unwrap().commit_pair_only().unwrap();
        assert!(last.is_none()); assert_eq!(image(&gate, &last), section);
    }
}

#[test]
fn first_array_negative_stride_keeps_original_storage() {
    let (mut gate, _) = fixture(2, 1);
    let mut a = Array1::from_vec(vec![1.0, -0.0]); a.invert_axis(ndarray::Axis(0));
    let mut last = Some(a); let before = image(&gate, &last); let pointer = last.as_ref().unwrap().as_ptr();
    let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
    suffix(&mut cp, &mut gate, &mut last, [true, true]);
    cp.prepare_restore(&mut gate, &mut last, 95, &section).unwrap().commit_pair_only().unwrap();
    assert_eq!(image(&gate, &last), before); assert_eq!(last.as_ref().unwrap().as_ptr(), pointer);
}

#[test]
fn wrong_section_rejects_before_any_native_payload_write() {
    let (mut gate, mut last) = fixture(2, 2); let mut cp = capture(&mut gate, &last);
    let mut section = cp.canonical_bytes().to_vec(); section[0] ^= 1;
    suffix(&mut cp, &mut gate, &mut last, [true, true]); let before = image(&gate, &last);
    assert!(cp.prepare_restore(&mut gate, &mut last, 95, &section).is_err());
    assert_eq!(image(&gate, &last), before); assert_eq!(cp.phase, Phase::Poisoned);
}

#[test]
fn cloned_gate_does_not_inherit_replay_authority() {
    let (mut gate, last) = fixture(2, 2); let mut cp = capture(&mut gate, &last);
    gate = gate.clone(); assert!(!gate.as_ref().unwrap().c1_is_armed());
    assert!(cp.begin_cycle(&gate, &last, 94).is_err());
}

#[test]
fn armed_resize_rejects_before_mutation() {
    let (mut gate, last) = fixture(2, 2); let _cp = capture(&mut gate, &last); let before = image(&gate, &last);
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gate.as_mut().unwrap().resize(3)));
    assert!(failed.is_err()); assert_eq!(image(&gate, &last), before);
}

#[test]
fn skipped_awake_assignment_is_terminal() {
    let (mut gate, last) = fixture(2, 2); let mut cp = capture(&mut gate, &last);
    cp.begin_cycle(&gate, &last, 94).unwrap(); cp.record_awake(94, true).unwrap();
    assert!(cp.finish_cycle(&gate, &last, 94).is_err()); assert_eq!(cp.phase, Phase::Poisoned);
}

#[test]
fn inverse_origin_corruption_rejects_before_payload_write() {
    let (mut gate, mut last) = fixture(2, 2); let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
    suffix(&mut cp, &mut gate, &mut last, [true, true]);
    cp.astro.as_mut().unwrap().records[1].as_mut().unwrap().before_len += 1;
    let before = image(&gate, &last); assert!(cp.prepare_restore(&mut gate, &mut last, 95, &section).is_err());
    assert_eq!(image(&gate, &last), before);
}

#[test]
fn abandoned_binding_is_terminal_without_implicit_restore() {
    let (mut gate, mut last) = fixture(2, 2); let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
    suffix(&mut cp, &mut gate, &mut last, [true, true]); let before = image(&gate, &last);
    drop(cp.prepare_restore(&mut gate, &mut last, 95, &section).unwrap());
    assert_eq!(image(&gate, &last), before); assert_eq!(cp.first_fault, Some(C1AstroFault::AbandonedRestore));
}

#[test]
fn corrupted_typed_baseline_rejects_before_payload_write() {
    let (mut gate, mut last) = fixture(2, 2); let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
    suffix(&mut cp, &mut gate, &mut last, [true, true]);
    cp.astro.as_mut().unwrap().calcium[0] ^= 1;
    let before = image(&gate, &last); assert!(cp.prepare_restore(&mut gate, &mut last, 95, &section).is_err());
    assert_eq!(image(&gate, &last), before);
}

#[test]
fn growth_stats_restore_but_myelin_remains_a_separate_cell_obligation() {
    let (mut gate, mut last) = fixture(2, 2);
    gate.as_mut().unwrap().calcium.fill(1.0); gate.as_mut().unwrap().ap_counts.fill(20);
    let before = image(&gate, &last); let mut cp = capture(&mut gate, &last); let section = cp.canonical_bytes().to_vec();
    cp.begin_cycle(&gate, &last, 94).unwrap(); cp.record_awake(94, false).unwrap(); cp.finish_cycle(&gate, &last, 94).unwrap();
    cp.begin_cycle(&gate, &last, 95).unwrap(); cp.record_awake(95, false).unwrap();
    let mut myelin = ndarray::Array2::zeros((2, 2)); let h = Array1::from_vec(vec![1.0, 1.0]);
    assert_eq!(gate.as_mut().unwrap().c1_growth(&mut myelin, &h, &mut cp), 4);
    cp.finish_cycle(&gate, &last, 95).unwrap();
    cp.prepare_restore(&mut gate, &mut last, 95, &section).unwrap().commit_pair_only().unwrap();
    assert_eq!(image(&gate, &last), before); assert!(myelin.iter().all(|x| *x > 0.0));
}
