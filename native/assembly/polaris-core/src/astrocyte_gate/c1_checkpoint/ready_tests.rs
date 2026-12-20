//! Prepared addressed component cases, all NOT_RUN. No Organism/run_cycle.
//! Equality below covers named mutable controls, not hidden container state
//! or the complete normative C1State. Ordinal monotonicity is checked separately.
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;

fn pair(window: usize, count: usize) -> (Option<AstrocyteGate>, Option<Array1<f32>>) {
    let mut g = AstrocyteGate::new(2); g.ap_window = window;
    g.ap_history = VecDeque::with_capacity(count + 3);
    for i in 0..count { g.ap_history.push_back(vec![i % 2 == 0, true]); }
    g.calcium = vec![-0.0, f32::from_bits(0x7fc0_1234)]; g.ap_counts = vec![count, count];
    (Some(g), Some(Array1::from_vec(vec![-0.0, f32::from_bits(0x7fc0_5678)])))
}
fn capture(gate: &mut Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> C1AstroPairCheckpoint {
    C1AstroPairCheckpoint::capture_at_c93(gate, last, 93, HEAP_LIMIT, IMAGE_LIMIT).unwrap()
}
fn native(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Vec<u8> {
    let mut out = Vec::new(); emit_pair(gate, last, |p| { out.extend_from_slice(p); Ok(()) }).unwrap(); out
}
fn cycle(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>,
    last: &mut Option<Array1<f32>>, n: usize, awake: bool)
{
    cp.begin_cycle(gate, last, n).unwrap(); cp.record_awake(n, awake).unwrap();
    if awake {
        let h = Array1::from_vec(vec![0.8, -0.3]); cp.write_last(gate, last, n, &h).unwrap();
        if let Some(g) = gate.as_mut() { g.c1_update(&h, cp); }
    }
    cp.finish_cycle(gate, last, n).unwrap();
}
fn restore(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>, last: &mut Option<Array1<f32>>) {
    let baseline = cp.canonical_bytes().to_vec();
    cp.prepare_restore(gate, last, 95, &baseline).unwrap().commit_pair_only().unwrap();
}
#[derive(Debug, PartialEq, Eq)]
struct Addressed {
    phase: Phase, completed: usize, active: usize, awake: Option<bool>, flags: [bool; 3],
    fault: Option<C1AstroFault>, last_writes: usize, current_last: Option<Witness>, retained: bool,
    image: Vec<u8>, arena: Vec<u8>, shadow: Vec<u8>,
    queue: Option<(Option<usize>, Option<usize>, Vec<Origin>, Vec<Origin>, usize, bool, [bool; 2])>,
    allocations: Vec<(usize, usize, usize)>,
}
fn addressed(cp: &C1AstroPairCheckpoint) -> Addressed {
    let mut allocations = vec![(cp.image.as_ptr() as usize, cp.image.len(), cp.image.capacity()),
        (cp.arena.as_ptr() as usize, cp.arena.len(), cp.arena.capacity()),
        (cp.scratch_shadow.as_ptr() as usize, cp.scratch_shadow.len(), cp.scratch_shadow.capacity())];
    let queue = cp.astro.as_ref().map(|a| {
        allocations.extend_from_slice(&[(a.calcium.as_ptr() as usize, a.calcium.len(), a.calcium.capacity()),
            (a.counts.as_ptr() as usize, a.counts.len(), a.counts.capacity()),
            (a.initial.as_ptr() as usize, a.initial.len(), a.initial.capacity()),
            (a.expected.as_ptr() as usize, a.expected.len(), a.expected.capacity()),
            (a.inverse.as_ptr() as usize, a.inverse.len(), a.inverse.capacity())]);
        (a.initial_head, a.expected_head, a.expected.clone(), a.inverse.clone(), a.used,
            a.pending.is_some(), [a.records[0].is_some(), a.records[1].is_some()])
    });
    Addressed { phase: cp.phase, completed: cp.completed, active: cp.active, awake: cp.awake,
        flags: [cp.wrote_this_cycle, cp.updated_this_cycle, cp.grew_this_cycle], fault: cp.first_fault,
        last_writes: cp.last_writes, current_last: cp.current_last, retained: cp.retained_last.is_some(),
        image: cp.image.clone(), arena: cp.arena.clone(), shadow: cp.scratch_shadow.clone(), queue, allocations }
}

#[test]
fn resettable_controls_return_to_capture_with_empty_nonempty_absent_and_sleep_cases() {
    for case in 0..4 {
        let (mut gate, mut last) = match case { 0 => (None, None), 1 => pair(0, 0),
            2 => pair(2, 2), _ => pair(200, 0) };
        let mut cp = capture(&mut gate, &last); let original = addressed(&cp);
        cp.verify_ready_c93(&gate, &last, 93, 0).unwrap();
        for branch in 0..MAX_BRANCHES {
            cycle(&mut cp, &mut gate, &mut last, 94, case != 3);
            cycle(&mut cp, &mut gate, &mut last, 95, case != 3);
            // A final extra inverse is local fixture coverage, not a C1 schedule.
            restore(&mut cp, &mut gate, &mut last);
            assert!(cp.scratch_shadow.iter().all(|b| *b == 0));
            assert!(cp.arena[cp.image.len()..].iter().all(|b| *b == 0));
            cp.verify_restored_c93(&gate, &last, 93, branch).unwrap();
            if branch + 1 < MAX_BRANCHES {
                cp.rearm_pair_only(&gate, &last, 93, branch + 1).unwrap();
                cp.verify_ready_c93(&gate, &last, 93, branch + 1).unwrap();
                assert_eq!(addressed(&cp), original); assert_eq!(cp.branch_ordinal, branch + 1);
            }
        }
    }
}

#[test]
fn successful_export_keeps_named_controls_and_native_values_at_all_four_boundaries() {
    let (mut gate, mut last) = pair(2, 2); let mut cp = capture(&mut gate, &last);
    let mut output = vec![0xa5; cp.needs.current_frame_buffer_bytes];
    for stage in 0..4 {
        if stage == 1 { cycle(&mut cp, &mut gate, &mut last, 94, true); }
        if stage == 2 { cycle(&mut cp, &mut gate, &mut last, 95, true); }
        if stage == 3 { restore(&mut cp, &mut gate, &mut last); }
        let n = [93, 94, 95, 93][stage]; let before = addressed(&cp);
        let native_before = native(&gate, &last); let ordinal = cp.branch_ordinal;
        let first = cp.current_frame(&gate, &last, n, &mut output).unwrap().to_vec();
        assert_eq!(addressed(&cp), before); assert_eq!(native(&gate, &last), native_before);
        assert_eq!(cp.branch_ordinal, ordinal); assert!(output[first.len()..].iter().all(|b| *b == 0xa5));
        assert_eq!(cp.current_frame(&gate, &last, n, &mut output).unwrap(), first.as_slice());
        assert_eq!(addressed(&cp), before);
        output.fill(0xa5);
    }
}

#[test]
fn used_unused_and_shadow_corruption_reject_before_inverse_without_erasing_evidence() {
    for bad in 0..3 {
        let (mut gate, mut last) = pair(2, 2); let mut cp = capture(&mut gate, &last);
        cycle(&mut cp, &mut gate, &mut last, 94, true); cycle(&mut cp, &mut gate, &mut last, 95, true);
        match bad { 0 => { let i = cp.image.len(); cp.arena[i] ^= 1; },
            1 => { let i = cp.arena.len() - 1; cp.arena[i] ^= 1; }, _ => cp.scratch_shadow[0] ^= 1 }
        let arena = cp.arena.clone(); let shadow = cp.scratch_shadow.clone(); let before = native(&gate, &last);
        let baseline = cp.canonical_bytes().to_vec();
        assert!(matches!(cp.prepare_restore(&mut gate, &mut last, 95, &baseline), Err(C1AstroFault::Image)));
        assert_eq!(cp.arena, arena); assert_eq!(cp.scratch_shadow, shadow); assert_eq!(native(&gate, &last), before);
        assert_eq!(cp.phase, Phase::Poisoned); assert_eq!(cp.first_fault, Some(C1AstroFault::Image));
        assert_eq!(cp.branch_ordinal, 0);
    }
}

#[test]
fn post_inverse_scratch_or_baseline_corruption_is_not_cleaned_by_rearm() {
    for bad in 0..3 {
        let (mut gate, mut last) = pair(2, 2); let mut cp = capture(&mut gate, &last);
        cycle(&mut cp, &mut gate, &mut last, 94, true); cycle(&mut cp, &mut gate, &mut last, 95, true);
        restore(&mut cp, &mut gate, &mut last);
        match bad { 0 => { let i = cp.image.len(); cp.arena[i] = 1; },
            1 => cp.scratch_shadow[0] = 1, _ => cp.arena[0] ^= 1 }
        let arena = cp.arena.clone(); let shadow = cp.scratch_shadow.clone(); let before = native(&gate, &last);
        assert!(matches!(cp.rearm_pair_only(&gate, &last, 93, 1), Err(C1AstroFault::Image)));
        assert_eq!(cp.arena, arena); assert_eq!(cp.scratch_shadow, shadow); assert_eq!(native(&gate, &last), before);
        assert_eq!(cp.branch_ordinal, 0); assert_eq!(cp.phase, Phase::Poisoned);
    }
}

#[test]
fn same_capacity_control_reallocation_cannot_replace_original_storage() {
    for bad in 0..3 {
        let (mut gate, mut last) = pair(2, 2); let mut cp = capture(&mut gate, &last);
        cycle(&mut cp, &mut gate, &mut last, 94, true); cycle(&mut cp, &mut gate, &mut last, 95, true);
        restore(&mut cp, &mut gate, &mut last);
        let mut old_origins = None; let mut old_bytes = None;
        if bad < 2 {
            let a = cp.astro.as_mut().unwrap(); let v = if bad == 0 { &mut a.expected } else { &mut a.inverse };
            let mut replacement = vector(v.capacity()).unwrap(); replacement.extend_from_slice(v);
            old_origins = Some(std::mem::replace(v, replacement));
        } else {
            let mut replacement = vector(cp.scratch_shadow.capacity()).unwrap();
            replacement.extend_from_slice(&cp.scratch_shadow);
            old_bytes = Some(std::mem::replace(&mut cp.scratch_shadow, replacement));
        }
        let before = native(&gate, &last); let storage = addressed(&cp).allocations;
        assert!(matches!(cp.rearm_pair_only(&gate, &last, 93, 1), Err(C1AstroFault::Pointer)));
        assert_eq!(addressed(&cp).allocations, storage); assert_eq!(native(&gate, &last), before);
        assert_eq!(cp.branch_ordinal, 0);
        // Keep original allocations alive through the rejection to forbid reuse.
        drop(old_origins); drop(old_bytes);
    }
}

#[test]
fn ready_observation_rejects_controls_without_repair_and_begin_latches_failure() {
    for bad in 0..5 {
        let (mut gate, last) = pair(0, 0); let mut cp = capture(&mut gate, &last);
        match bad { 0 => cp.astro.as_mut().unwrap().inverse.push(Origin::Initial(0)),
            1 => cp.awake = Some(false), 2 => cp.astro.as_mut().unwrap().initial_head = Some(0),
            3 => cp.grew_this_cycle = true, _ => cp.needs.heap_request -= 1 }
        let before = addressed(&cp); let needs = cp.needs;
        assert!(cp.verify_ready_c93(&gate, &last, 93, 0).is_err());
        assert_eq!(addressed(&cp), before); assert_eq!(cp.needs, needs);
        assert!(cp.begin_cycle(&gate, &last, 94).is_err());
        assert_eq!(cp.phase, Phase::Poisoned); assert!(cp.first_fault.is_some()); assert_eq!(cp.branch_ordinal, 0);
    }
    // before_update also reaches check_log directly, outside validate().
    let (mut gate, mut last) = pair(2, 2); let mut cp = capture(&mut gate, &last);
    cp.begin_cycle(&gate, &last, 94).unwrap(); cp.record_awake(94, true).unwrap();
    cp.write_last(&gate, &mut last, 94, &Array1::from_vec(vec![0.8, -0.3])).unwrap();
    cp.astro.as_mut().unwrap().used = PUSHES + 1;
    let before = native(&gate, &last); let arena = cp.arena.clone(); let shadow = cp.scratch_shadow.clone();
    assert!(matches!(cp.before_update(gate.as_ref().unwrap()), Err(C1AstroFault::Record)));
    assert_eq!(native(&gate, &last), before); assert_eq!(cp.arena, arena); assert_eq!(cp.scratch_shadow, shadow);
    assert_eq!(cp.phase, Phase::Poisoned); assert_eq!(cp.first_fault, Some(C1AstroFault::Record));
}

#[test]
fn interrupted_rearm_fault_is_sticky_for_export_and_every_later_rearm() {
    let (mut gate, mut last) = pair(2, 2); let mut cp = capture(&mut gate, &last);
    cycle(&mut cp, &mut gate, &mut last, 94, true); cycle(&mut cp, &mut gate, &mut last, 95, true);
    restore(&mut cp, &mut gate, &mut last);
    let _: Result<()> = cp.fail(C1AstroFault::InterruptedRearm); let before = addressed(&cp);
    let mut output = vec![0xa5; cp.needs.current_frame_buffer_bytes];
    assert!(matches!(cp.rearm_pair_only(&gate, &last, 93, 1), Err(C1AstroFault::InterruptedRearm)));
    assert!(matches!(cp.current_frame(&gate, &last, 93, &mut output), Err(C1AstroFault::InterruptedRearm)));
    assert!(output.iter().all(|b| *b == 0xa5)); assert_eq!(addressed(&cp), before); assert_eq!(cp.branch_ordinal, 0);
}

#[test]
fn scratch_shadow_and_external_output_are_reserved_before_arming() {
    let (mut gate, last) = pair(2, 2); let needs = checkpoint_needs(&gate, &last).unwrap();
    assert_eq!(needs.scratch_shadow_bytes, 10_370);
    assert_eq!(needs.checkpoint_request, needs.heap_request + size_of::<C1AstroPairCheckpoint>());
    for missing in [needs.scratch_shadow_bytes, needs.current_frame_buffer_bytes] {
        assert!(matches!(C1AstroPairCheckpoint::capture_at_c93(&mut gate, &last, 93,
            needs.heap_request - missing, needs.checkpoint_request), Err(C1AstroFault::Grant)));
        assert!(!gate.as_ref().unwrap().c1_is_armed());
    }
}
