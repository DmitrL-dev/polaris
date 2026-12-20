//! Prepared component fixtures, NOT_RUN. No Organism/Cortex constructor or cycle.
//! Native leaf methods here would run only under separately authorized Rust tests.
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;

fn pair() -> (Option<AstrocyteGate>, Option<Array1<f32>>) {
    let mut gate = AstrocyteGate::new(2);
    gate.ap_window = 2;
    gate.ap_history = VecDeque::with_capacity(4);
    gate.ap_history.push_back(vec![true, false]);
    gate.ap_counts = vec![1, 0];
    gate.calcium = vec![-0.0, f32::from_bits(0x7fc0_1234)];
    (Some(gate), Some(Array1::from_vec(vec![-0.0, f32::from_bits(0x7fc0_4321)])))
}
fn image(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Vec<u8> {
    let mut out = Vec::new(); emit_pair(gate, last, |part| { out.extend_from_slice(part); Ok(()) }).unwrap(); out
}
fn capture(gate: &mut Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> C1AstroPairCheckpoint {
    C1AstroPairCheckpoint::capture_at_c93(gate, last, 93, HEAP_LIMIT, IMAGE_LIMIT).unwrap()
}
fn frame_output(cp: &C1AstroPairCheckpoint) -> Vec<u8> {
    vec![0; cp.needs.current_frame_buffer_bytes]
}
fn awake_cycle(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>,
    last: &mut Option<Array1<f32>>, cycle: usize)
{
    let preblend = Array1::from_vec(vec![0.8, -0.3]);
    let postblend = Array1::from_vec(vec![0.6, 0.7]);
    cp.begin_cycle(gate, last, cycle).unwrap(); cp.record_awake(cycle, true).unwrap();
    cp.write_last(gate, last, cycle, &preblend).unwrap();
    if let Some(g) = gate.as_mut() { g.c1_update(&postblend, cp); }
    cp.finish_cycle(gate, last, cycle).unwrap();
}
fn header(frame: &[u8], cycle: u64) {
    assert_eq!(&frame[..8], b"C1AGF001");
    assert_eq!(&frame[8..10], &1u16.to_le_bytes());
    assert_eq!(&frame[10..12], &64u16.to_le_bytes());
    assert_eq!(&frame[12..20], &cycle.to_le_bytes());
}

#[test]
fn live_frames_read_current_values_while_captured_image_stays_fixed() {
    let (mut gate, mut last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    let baseline = cp.canonical_bytes().to_vec();
    let first = cp.current_frame(&gate, &last, 93, &mut output).unwrap().to_vec(); header(&first, 93);
    assert_eq!(&first[20..], &baseline[20..]);
    for cycle in [94, 95] {
        awake_cycle(&mut cp, &mut gate, &mut last, cycle);
        let calcium0 = gate.as_ref().unwrap().calcium[0].to_bits().to_le_bytes();
        let count0 = (gate.as_ref().unwrap().ap_counts[0] as u64).to_le_bytes();
        let live = cp.current_frame(&gate, &last, cycle, &mut output).unwrap().to_vec(); header(&live, cycle as u64);
        // Independent fixed offsets for this two-unit fixture, without calling
        // the shared payload encoder to obtain the expected values.
        assert_eq!(&live[37..41], &calcium0);
        assert_eq!(&live[61..69], &count0);
        assert_eq!(&live[live.len()-8..live.len()-4], &0.8f32.to_bits().to_le_bytes());
        assert_eq!(&live[live.len()-4..], &(-0.3f32).to_bits().to_le_bytes());
        assert_eq!(&live[20..], &image(&gate, &last)[20..]);
        assert_ne!(&live[20..], &baseline[20..]);
        assert_eq!(cp.canonical_bytes(), baseline.as_slice());
    }
}

#[test]
fn repeated_export_keeps_native_layout_phase_records_and_scratch_allocation() {
    let (mut gate, mut last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    awake_cycle(&mut cp, &mut gate, &mut last, 94);
    let before = image(&gate, &last); let g = gate.as_ref().unwrap();
    let layout = (g.calcium.as_ptr(), g.calcium.capacity(), g.ap_counts.as_ptr(), g.ap_counts.capacity(),
        buffer(&g.ap_history), head(&g.ap_history).unwrap(), g.ap_history.capacity(), last.as_ref().unwrap().as_ptr(),
        last.as_ref().unwrap().c1_storage_layout().unwrap());
    let local = (cp.phase, cp.completed, cp.active, cp.last_writes, cp.astro.as_ref().unwrap().used);
    let scratch = (cp.scratch_shadow.as_ptr(), cp.scratch_shadow.len(), cp.scratch_shadow.capacity());
    let first = cp.current_frame(&gate, &last, 94, &mut output).unwrap().to_vec();
    assert_eq!(cp.current_frame(&gate, &last, 94, &mut output).unwrap(), first.as_slice());
    assert_eq!(image(&gate, &last), before); let g = gate.as_ref().unwrap();
    assert_eq!((g.calcium.as_ptr(), g.calcium.capacity(), g.ap_counts.as_ptr(), g.ap_counts.capacity(),
        buffer(&g.ap_history), head(&g.ap_history).unwrap(), g.ap_history.capacity(), last.as_ref().unwrap().as_ptr(),
        last.as_ref().unwrap().c1_storage_layout().unwrap()), layout);
    assert_eq!((cp.phase, cp.completed, cp.active, cp.last_writes, cp.astro.as_ref().unwrap().used), local);
    assert_eq!((cp.scratch_shadow.as_ptr(), cp.scratch_shadow.len(), cp.scratch_shadow.capacity()), scratch);
    assert_eq!(cp.first_fault, None);
}

#[test]
fn sleep_boundaries_and_absent_pair_are_explicitly_labelled_93_94_95() {
    for present in [false, true] {
        let mut gate = if present { Some(AstrocyteGate::new(2)) } else { None };
        let last = None; let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
        let original = image(&gate, &last);
        let frame = cp.current_frame(&gate, &last, 93, &mut output).unwrap(); header(frame, 93);
        assert_eq!(&frame[20..], &original[20..]);
        for cycle in [94, 95] {
            cp.begin_cycle(&gate, &last, cycle).unwrap(); cp.record_awake(cycle, false).unwrap();
            cp.finish_cycle(&gate, &last, cycle).unwrap();
            let frame = cp.current_frame(&gate, &last, cycle, &mut output).unwrap(); header(frame, cycle as u64);
            assert_eq!(&frame[20..], &original[20..]);
        }
        assert_eq!(cp.last_writes, 0);
    }
}

#[test]
fn restored_frame93_recovers_negative_stride_original_without_rearm() {
    let (mut gate, _) = pair();
    let mut a = Array1::from_vec(vec![-0.0, f32::from_bits(0x7fc0_5678)]); a.invert_axis(ndarray::Axis(0));
    let mut last = Some(a); let pointer = last.as_ref().unwrap().as_ptr();
    let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp); let baseline = cp.canonical_bytes().to_vec();
    let original_frame = cp.current_frame(&gate, &last, 93, &mut output).unwrap().to_vec();
    awake_cycle(&mut cp, &mut gate, &mut last, 94); awake_cycle(&mut cp, &mut gate, &mut last, 95);
    cp.prepare_restore(&mut gate, &mut last, 95, &baseline).unwrap().commit_pair_only().unwrap();
    assert_eq!(cp.current_frame(&gate, &last, 93, &mut output).unwrap(), original_frame.as_slice());
    assert_eq!(last.as_ref().unwrap().as_ptr(), pointer); assert_eq!(last.as_ref().unwrap().strides(), &[-1]);
    assert_eq!((cp.phase, cp.completed, cp.active), (Phase::Restored, 95, 0));
    assert!(gate.as_ref().unwrap().c1_is_armed()); assert!(cp.begin_cycle(&gate, &last, 94).is_err());
}

#[test]
fn wrong_cycle_and_active_phase_fail_before_scratch_or_payload_writes() {
    for active in [false, true] {
        let (mut gate, last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
        if active { cp.begin_cycle(&gate, &last, 94).unwrap(); }
        let before = image(&gate, &last); let scratch = cp.scratch_shadow.clone();
        assert!(matches!(cp.current_frame(&gate, &last, 94, &mut output), Err(C1AstroFault::Cycle)));
        assert_eq!(cp.scratch_shadow, scratch); assert_eq!(image(&gate, &last), before);
        assert_eq!(cp.first_fault, Some(C1AstroFault::Cycle));
        assert!(matches!(cp.current_frame(&gate, &last, 93, &mut output), Err(C1AstroFault::Cycle)));
    }
}

#[test]
fn foreign_owner_frame_is_sticky_and_never_writes_scratch() {
    let (mut gate, last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    gate = gate.clone(); let before = image(&gate, &last); let scratch = cp.scratch_shadow.clone();
    assert!(matches!(cp.current_frame(&gate, &last, 93, &mut output), Err(C1AstroFault::Owner)));
    assert_eq!(cp.scratch_shadow, scratch); assert_eq!(image(&gate, &last), before);
    assert_eq!(cp.first_fault, Some(C1AstroFault::Owner));
    assert!(matches!(cp.current_frame(&gate, &last, 93, &mut output), Err(C1AstroFault::Owner)));
}

#[test]
fn c93_live_calcium_tamper_is_detected_before_scratch_write() {
    let (mut gate, last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    gate.as_mut().unwrap().calcium[0] = f32::from_bits(1);
    let before = image(&gate, &last); let scratch = cp.scratch_shadow.clone(); let baseline = cp.canonical_bytes().to_vec();
    assert!(matches!(cp.current_frame(&gate, &last, 93, &mut output), Err(C1AstroFault::Image)));
    assert_eq!(cp.scratch_shadow, scratch); assert_eq!(image(&gate, &last), before);
    assert_eq!(cp.canonical_bytes(), baseline.as_slice()); assert_eq!(cp.phase, Phase::Poisoned);
}

#[test]
fn frame_grant_is_reserved_before_owner_is_armed() {
    let (mut gate, last) = pair(); let needs = checkpoint_needs(&gate, &last).unwrap();
    assert_eq!(needs.current_frame_buffer_bytes, needs.image_bytes + PUSHES*BITMAP_IMAGE_MAX + ARRAY_IMAGE_MAX);
    for heap in [needs.heap_request-needs.current_frame_buffer_bytes, needs.heap_request-1] {
        assert!(matches!(C1AstroPairCheckpoint::capture_at_c93(&mut gate, &last, 93, heap, needs.checkpoint_request), Err(C1AstroFault::Grant)));
        assert!(!gate.as_ref().unwrap().c1_is_armed());
    }
}

#[test]
fn width_bound_and_initially_empty_queue_none_last_fit_two_live_updates() {
    let mut g = AstrocyteGate::new(WIDTH); g.ap_window = 2; g.ap_history = VecDeque::with_capacity(2);
    let mut gate = Some(g); let mut last = None; let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    let scratch = (cp.scratch_shadow.as_ptr(), cp.scratch_shadow.capacity());
    let h = Array1::from_vec(vec![0.7; WIDTH]);
    for cycle in [94, 95] {
        cp.begin_cycle(&gate, &last, cycle).unwrap(); cp.record_awake(cycle, true).unwrap();
        cp.write_last(&gate, &mut last, cycle, &h).unwrap(); gate.as_mut().unwrap().c1_update(&h, &mut cp);
        cp.finish_cycle(&gate, &last, cycle).unwrap();
        let limit = cp.needs.current_frame_buffer_bytes;
        let frame = cp.current_frame(&gate, &last, cycle, &mut output).unwrap(); header(frame, cycle as u64); assert!(frame.len() <= limit);
        assert_eq!((cp.scratch_shadow.as_ptr(), cp.scratch_shadow.capacity()), scratch);
    }
    assert_eq!(cp.current_frame(&gate, &last, 95, &mut output).unwrap().len(), cp.needs.current_frame_buffer_bytes);
}

#[test]
fn malformed_frame_buffer_length_is_sticky_before_any_export_write() {
    let (mut gate, last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    output.pop(); let external_before = output.clone();
    let scratch = cp.scratch_shadow.clone(); let before = image(&gate, &last);
    assert!(matches!(cp.current_frame(&gate, &last, 93, &mut output), Err(C1AstroFault::Capacity)));
    assert_eq!(cp.scratch_shadow, scratch); assert_eq!(image(&gate, &last), before);
    assert_eq!(cp.first_fault, Some(C1AstroFault::Capacity));
    assert_eq!(output, external_before);
}

#[test]
fn live_frame_is_rejected_as_restore_authority_before_payload_write() {
    let (mut gate, mut last) = pair(); let mut cp = capture(&mut gate, &last); let mut output = frame_output(&cp);
    let frame93 = cp.current_frame(&gate, &last, 93, &mut output).unwrap().to_vec();
    awake_cycle(&mut cp, &mut gate, &mut last, 94);
    awake_cycle(&mut cp, &mut gate, &mut last, 95);
    let before = image(&gate, &last);
    assert!(matches!(cp.prepare_restore(&mut gate, &mut last, 95, &frame93), Err(C1AstroFault::Image)));
    assert_eq!(image(&gate, &last), before);
    assert_eq!(cp.first_fault, Some(C1AstroFault::Image));
    assert_eq!(cp.phase, Phase::Poisoned);
}
