//! Prepared bounded leaf fixtures, NOT_RUN. No Organism/Cortex/run_cycle.
//! Eight ordinals apply to this checkpoint only, not to global source authority.
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;

fn pair(window: usize, count: usize, with_last: bool) -> (Option<AstrocyteGate>, Option<Array1<f32>>) {
    let mut gate = AstrocyteGate::new(2); gate.ap_window = window;
    gate.ap_history = VecDeque::with_capacity(count+3);
    for i in 0..count { gate.ap_history.push_back(vec![i%2 == 0, true]); }
    gate.calcium = vec![-0.0, f32::from_bits(0x7fc0_1234)]; gate.ap_counts = vec![count, count];
    gate.total_growth_cycles = 17; gate.total_pair_updates = 31;
    let last = if with_last {
        let mut value = Array1::from_vec(vec![-0.0, f32::from_bits(0x7fc0_5678)]);
        value.invert_axis(ndarray::Axis(0)); Some(value)
    } else { None };
    (Some(gate), last)
}
fn image(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Vec<u8> {
    let mut out = Vec::new(); emit_pair(gate,last,|part| { out.extend_from_slice(part); Ok(()) }).unwrap(); out
}
fn capture(gate: &mut Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> C1AstroPairCheckpoint {
    C1AstroPairCheckpoint::capture_at_c93(gate,last,93,HEAP_LIMIT,IMAGE_LIMIT).unwrap()
}
fn suffix(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>, last: &mut Option<Array1<f32>>, awake: [bool;2]) {
    let before_blend = Array1::from_vec(vec![0.8,-0.3]); let after_blend = Array1::from_vec(vec![0.6,0.7]);
    for (offset, awake) in awake.into_iter().enumerate() {
        let cycle = 94+offset; cp.begin_cycle(gate,last,cycle).unwrap(); cp.record_awake(cycle,awake).unwrap();
        if awake {
            cp.write_last(gate,last,cycle,&before_blend).unwrap();
            if let Some(g) = gate.as_mut() { g.c1_update(&after_blend,cp); }
        }
        cp.finish_cycle(gate,last,cycle).unwrap();
    }
}
fn restore(cp: &mut C1AstroPairCheckpoint, gate: &mut Option<AstrocyteGate>, last: &mut Option<Array1<f32>>, baseline: &[u8]) {
    cp.prepare_restore(gate,last,95,baseline).unwrap().commit_pair_only().unwrap();
}
fn buffers(cp: &C1AstroPairCheckpoint) -> Vec<(usize,usize,usize)> {
    let mut out = vec![(cp.image.as_ptr() as usize,cp.image.len(),cp.image.capacity()),
        (cp.arena.as_ptr() as usize,cp.arena.len(),cp.arena.capacity()),
        (cp.scratch_shadow.as_ptr() as usize,cp.scratch_shadow.len(),cp.scratch_shadow.capacity())];
    if let Some(a) = &cp.astro {
        out.extend_from_slice(&[(a.calcium.as_ptr() as usize,a.calcium.len(),a.calcium.capacity()),
            (a.counts.as_ptr() as usize,a.counts.len(),a.counts.capacity()),
            (a.initial.as_ptr() as usize,a.initial.len(),a.initial.capacity()),
            (a.expected.as_ptr() as usize,a.expected.len(),a.expected.capacity()),
            (a.inverse.as_ptr() as usize,a.inverse.len(),a.inverse.capacity())]);
    }
    out
}
fn owners(gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>) -> Vec<usize> {
    let mut out = vec![gate as *const _ as usize,last as *const _ as usize];
    if let Some(g) = gate {
        out.extend_from_slice(&[g as *const _ as usize,Arc::as_ptr(&g.c1_owner.identity) as usize,
            g.calcium.as_ptr() as usize,g.calcium.capacity(),g.ap_counts.as_ptr() as usize,g.ap_counts.capacity(),
            buffer(&g.ap_history),g.ap_history.capacity(),head(&g.ap_history).unwrap().unwrap_or(usize::MAX)]);
        for value in &g.ap_history { out.extend_from_slice(&[value.as_ptr() as usize,value.capacity()]); }
    }
    if let Some(value) = last {
        let layout = value.c1_storage_layout().unwrap();
        out.extend_from_slice(&[value.as_ptr() as usize,layout.backing_len,layout.capacity,layout.logical_offset]);
    }
    out
}
fn restored_pair() -> (Option<AstrocyteGate>, Option<Array1<f32>>) { pair(2,2,true) }

#[test]
fn eight_branches_and_seven_rearms_keep_original_owners_buffers_and_raw_payload() {
    let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last);
    let baseline = cp.canonical_bytes().to_vec(); let original = owners(&gate,&last);
    let capture_storage = buffers(&cp);
    let original_backings: Vec<_> = buffers(&cp).into_iter().map(|(pointer,_,capacity)| (pointer,capacity)).collect();
    for branch in 0..MAX_BRANCHES {
        suffix(&mut cp,&mut gate,&mut last,[true,true]);
        // This isolated leaf fixture also restores after the final ordinal;
        // it does not prescribe an extra native C1 branch or whole-state step.
        restore(&mut cp,&mut gate,&mut last,&baseline);
        assert_eq!(image(&gate,&last),baseline); assert_eq!(owners(&gate,&last),original);
        assert_eq!(buffers(&cp).into_iter().map(|(pointer,_,capacity)| (pointer,capacity)).collect::<Vec<_>>(),original_backings);
        assert_eq!(last.as_ref().unwrap().strides(),&[-1]);
        assert_eq!(last.as_ref().unwrap()[1].to_bits(),0x8000_0000);
        assert_eq!(last.as_ref().unwrap()[0].to_bits(),0x7fc0_5678);
        assert_eq!(cp.branch_ordinal,branch);
        if branch+1 < MAX_BRANCHES {
            cp.rearm_pair_only(&gate,&last,93,branch+1).unwrap();
            assert_eq!(buffers(&cp),capture_storage); assert_eq!(owners(&gate,&last),original);
            assert!(cp.astro.as_ref().unwrap().inverse.is_empty());
            assert_eq!((cp.phase,cp.completed,cp.active),(Phase::Ready,93,0));
            assert_eq!((cp.last_writes,cp.awake,cp.wrote_this_cycle,cp.updated_this_cycle,cp.grew_this_cycle),(0,None,false,false,false));
            assert!(gate.as_ref().unwrap().c1_is_armed()); assert_eq!(cp.first_fault,None);
        }
    }
}

#[test]
fn same_checkpoint_reuses_sleep_none_empty_eviction_and_zero_window_cases() {
    for case in 0..5 {
        let (mut gate,mut last) = match case {
            0 => (None,None), 1 => pair(0,0,false), 2 => pair(1,3,true),
            3 => pair(200,0,true), _ => pair(2,2,false),
        };
        let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
        let capture_head = cp.astro.as_ref().map(|a| a.initial_head);
        for branch in 0..MAX_BRANCHES {
            let awake = if case == 3 { [false,false] } else if case == 0 { [true,false] } else { [true,true] };
            suffix(&mut cp,&mut gate,&mut last,awake); restore(&mut cp,&mut gate,&mut last,&baseline);
            assert_eq!(image(&gate,&last),baseline);
            if branch+1 < MAX_BRANCHES {
                cp.rearm_pair_only(&gate,&last,93,branch+1).unwrap();
                assert_eq!(cp.astro.as_ref().map(|a| a.initial_head),capture_head);
                assert!(cp.astro.as_ref().map_or(true, |a| a.inverse.is_empty()));
            }
        }
    }
}

#[test]
fn premature_rearm_never_opens_ready_active_or_complete_states() {
    for stage in 0..3 {
        let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last);
        if stage == 1 { cp.begin_cycle(&gate,&last,94).unwrap(); }
        if stage == 2 { suffix(&mut cp,&mut gate,&mut last,[true,true]); }
        let before = image(&gate,&last); let storage = buffers(&cp);
        assert!(matches!(cp.rearm_pair_only(&gate,&last,93,1),Err(C1AstroFault::Cycle)));
        assert_eq!(image(&gate,&last),before); assert_eq!(buffers(&cp),storage); assert_eq!(cp.branch_ordinal,0);
    }
}

#[test]
fn wrong_next_repeat_and_wrong_native_cycle_are_terminal_without_metadata_rewind() {
    for (cycle,next) in [(93,0),(93,2),(95,1)] {
        let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
        suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
        let before = image(&gate,&last); let state = (cp.branch_ordinal,cp.completed,cp.last_writes,cp.awake);
        assert!(cp.rearm_pair_only(&gate,&last,cycle,next).is_err());
        assert_eq!((cp.branch_ordinal,cp.completed,cp.last_writes,cp.awake),state); assert_eq!(image(&gate,&last),before);
        assert_eq!(cp.phase,Phase::Poisoned); let first = cp.first_fault;
        assert!(cp.rearm_pair_only(&gate,&last,93,1).is_err()); assert_eq!(cp.first_fault,first);
    }
    let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
    suffix(&mut cp,&mut gate,&mut last,[false,false]); restore(&mut cp,&mut gate,&mut last,&baseline);
    cp.rearm_pair_only(&gate,&last,93,1).unwrap();
    assert!(matches!(cp.rearm_pair_only(&gate,&last,93,1),Err(C1AstroFault::Cycle)));
    assert_eq!(cp.branch_ordinal,1);
}

#[test]
fn ninth_branch_after_fixture_only_final_restore_is_sticky() {
    let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
    for branch in 0..MAX_BRANCHES {
        suffix(&mut cp,&mut gate,&mut last,[true,true]);
        // Extra final leaf restore exists only to probe rejection of ordinal8.
        restore(&mut cp,&mut gate,&mut last,&baseline);
        if branch+1 < MAX_BRANCHES { cp.rearm_pair_only(&gate,&last,93,branch+1).unwrap(); }
    }
    let before = image(&gate,&last); let storage = buffers(&cp);
    assert!(matches!(cp.rearm_pair_only(&gate,&last,93,8),Err(C1AstroFault::Order)));
    assert_eq!(cp.branch_ordinal,7); assert_eq!(image(&gate,&last),before); assert_eq!(buffers(&cp),storage);
    assert!(matches!(cp.rearm_pair_only(&gate,&last,93,7),Err(C1AstroFault::Order)));
}

#[test]
fn restored_native_calcium_stats_or_last_tamper_reject_before_rearm_writes() {
    for field in 0..3 {
        let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
        suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
        match field { 0 => gate.as_mut().unwrap().calcium[0] = f32::from_bits(1),
            1 => gate.as_mut().unwrap().total_pair_updates += 1,
            _ => last.as_mut().unwrap()[0] = f32::from_bits(1), }
        let before = image(&gate,&last); let storage = buffers(&cp);
        assert!(matches!(cp.rearm_pair_only(&gate,&last,93,1),Err(C1AstroFault::Image)));
        assert_eq!(image(&gate,&last),before); assert_eq!(buffers(&cp),storage); assert_eq!(cp.branch_ordinal,0);
    }
}

#[test]
fn cloned_native_owner_cannot_replace_the_restored_original() {
    let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
    suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
    gate = gate.clone(); let before = image(&gate,&last);
    assert!(matches!(cp.rearm_pair_only(&gate,&last,93,1),Err(C1AstroFault::Owner)));
    assert_eq!(image(&gate,&last),before); assert_eq!(cp.branch_ordinal,0); assert!(!gate.as_ref().unwrap().c1_is_armed());
}

#[test]
fn unconsumed_owned_record_rejects_without_taking_or_dropping_it() {
    let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
    suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
    let a = cp.astro.as_mut().unwrap();
    let retained = vec![true,false]; let retained_pointer = retained.as_ptr();
    a.records[0] = Some(Record { before_len:a.initial.len(),appended:a.initial[0],
        evicted_origin:Some(Origin::Initial(0)),evicted:Some(retained) });
    let before = image(&gate,&last);
    assert!(matches!(cp.rearm_pair_only(&gate,&last,93,1),Err(C1AstroFault::Record)));
    let retained = cp.astro.as_ref().unwrap().records[0].as_ref().unwrap().evicted.as_ref().unwrap();
    assert_eq!(retained.as_ptr(),retained_pointer); assert_eq!(retained,&vec![true,false]);
    assert_eq!(cp.branch_ordinal,0); assert_eq!(image(&gate,&last),before);
}

#[test]
fn malformed_reserved_buffer_lengths_never_get_repaired_by_rearm() {
    for which in 0..3 {
        let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
        suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
        match which { 0 => { cp.image.pop(); }, 1 => { cp.arena.pop(); }, _ => { cp.scratch_shadow.pop(); } }
        let storage = buffers(&cp); let before = image(&gate,&last);
        assert!(cp.rearm_pair_only(&gate,&last,93,1).is_err());
        assert_eq!(buffers(&cp),storage); assert_eq!(image(&gate,&last),before); assert_eq!(cp.branch_ordinal,0);
    }
}

#[test]
fn first_fault_survives_every_later_rearm_request() {
    let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
    suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
    let _: Result<()> = cp.fail(C1AstroFault::Grant); let before = image(&gate,&last); let storage = buffers(&cp);
    for (cycle,next) in [(93,1),(0,0),(95,8)] {
        assert!(matches!(cp.rearm_pair_only(&gate,&last,cycle,next),Err(C1AstroFault::Grant)));
        assert_eq!(cp.first_fault,Some(C1AstroFault::Grant)); assert_eq!(cp.branch_ordinal,0);
        assert_eq!(image(&gate,&last),before); assert_eq!(buffers(&cp),storage);
    }
}

#[test]
fn inverse_order_last_write_count_and_cycle_flags_are_checked_before_reset() {
    for bad in 0..4 {
        let (mut gate,mut last) = restored_pair(); let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
        suffix(&mut cp,&mut gate,&mut last,[true,true]); restore(&mut cp,&mut gate,&mut last,&baseline);
        match bad { 0 => cp.astro.as_mut().unwrap().inverse.swap(0,1),
            1 => cp.last_writes = PUSHES+1, 2 => cp.updated_this_cycle = false,
            _ => cp.astro.as_mut().unwrap().used = PUSHES+1, }
        let before = image(&gate,&last); let last_writes = cp.last_writes; let updated = cp.updated_this_cycle;
        assert!(cp.rearm_pair_only(&gate,&last,93,1).is_err());
        assert_eq!(cp.branch_ordinal,0); assert_eq!(cp.last_writes,last_writes); assert_eq!(cp.updated_this_cycle,updated);
        assert_eq!(image(&gate,&last),before);
    }
}

#[test]
fn successful_growth_flag_rearm_does_not_claim_to_restore_cell_myelin() {
    let (mut gate,mut last) = pair(2,2,true); gate.as_mut().unwrap().calcium.fill(1.0); gate.as_mut().unwrap().ap_counts.fill(20);
    let mut cp = capture(&mut gate,&last); let baseline = cp.canonical_bytes().to_vec();
    cp.begin_cycle(&gate,&last,94).unwrap(); cp.record_awake(94,false).unwrap(); cp.finish_cycle(&gate,&last,94).unwrap();
    cp.begin_cycle(&gate,&last,95).unwrap(); cp.record_awake(95,false).unwrap();
    let mut myelin = ndarray::Array2::zeros((2,2)); let h = Array1::from_vec(vec![1.0,1.0]);
    assert_eq!(gate.as_mut().unwrap().c1_growth(&mut myelin,&h,&mut cp),4);
    cp.finish_cycle(&gate,&last,95).unwrap(); restore(&mut cp,&mut gate,&mut last,&baseline);
    assert!(cp.grew_this_cycle); let current_myelin = myelin.clone();
    cp.rearm_pair_only(&gate,&last,93,1).unwrap(); assert!(!cp.grew_this_cycle);
    assert_eq!(image(&gate,&last),baseline); assert_eq!(myelin,current_myelin); assert!(myelin.iter().all(|v| *v > 0.0));
}

// N: prepared restored-observation fixtures only. NOT_RUN.
// Independent named control projection; it does not use the production checker.
#[derive(Debug, PartialEq, Eq)]
struct ObservationControls {
    slots: [usize; 2], needs: C1AstroNeeds,
    phase: Phase, completed: usize, active: usize, ordinal: usize,
    awake: Option<bool>, flags: [bool; 3], last_writes: usize,
    first_fault: Option<C1AstroFault>, retained_last: Option<bool>,
    original_last: Option<(usize, usize, usize, usize)>,
    current_last: Option<(usize, usize, usize, usize)>,
    queue: Option<(usize, bool, [bool; 2], Option<usize>, Option<usize>, Vec<Origin>, Vec<Origin>)>,
}
fn observation_controls(cp: &C1AstroPairCheckpoint) -> ObservationControls {
    let witness = |w: Witness| (w.pointer, w.start, w.end, w.storage);
    ObservationControls { slots: cp.slots, needs: cp.needs,
        phase: cp.phase, completed: cp.completed, active: cp.active, ordinal: cp.branch_ordinal,
        awake: cp.awake, flags: [cp.wrote_this_cycle, cp.updated_this_cycle, cp.grew_this_cycle],
        last_writes: cp.last_writes, first_fault: cp.first_fault,
        retained_last: cp.retained_last.as_ref().map(Option::is_some),
        original_last: cp.original_last.map(witness), current_last: cp.current_last.map(witness),
        queue: cp.astro.as_ref().map(|a| (a.used, a.pending.is_some(),
            [a.records[0].is_some(), a.records[1].is_some()], a.initial_head, a.expected_head,
            a.expected.clone(), a.inverse.clone())) }
}

#[test]
fn restored_observation_preserves_controls_scratch_and_originals_through_ordinal_seven() {
    let (mut gate, mut last) = restored_pair(); let mut cp = capture(&mut gate, &last);
    let baseline = cp.canonical_bytes().to_vec(); let original = owners(&gate, &last);
    for ordinal in 0..MAX_BRANCHES {
        suffix(&mut cp, &mut gate, &mut last, [true, true]);
        // A final isolated leaf restore probes ordinal 7; no extra C1 branch.
        restore(&mut cp, &mut gate, &mut last, &baseline);
        let controls = observation_controls(&cp); let storage = buffers(&cp);
        let bytes = (cp.image.clone(), cp.arena.clone(), cp.scratch_shadow.clone());
        for _ in 0..2 {
            assert_eq!(cp.verify_restored_c93(&gate, &last, 93, ordinal), Ok(()));
            assert_eq!(observation_controls(&cp), controls); assert_eq!(buffers(&cp), storage);
            assert_eq!((&cp.image, &cp.arena, &cp.scratch_shadow), (&bytes.0, &bytes.1, &bytes.2));
            assert_eq!(owners(&gate, &last), original); assert_eq!(image(&gate, &last), baseline);
            assert_eq!(last.as_ref().unwrap().strides(), &[-1]);
            assert_eq!(last.as_ref().unwrap()[0].to_bits(), 0x7fc0_5678);
            assert_eq!(last.as_ref().unwrap()[1].to_bits(), 0x8000_0000);
        }
        assert_eq!(cp.phase, Phase::Restored);
        if ordinal + 1 < MAX_BRANCHES { cp.rearm_pair_only(&gate, &last, 93, ordinal + 1).unwrap(); }
    }
}

#[test]
fn restored_observation_rejects_ready_active_complete_and_wrong_boundary() {
    for stage in 0..3 {
        let (mut gate, mut last) = restored_pair(); let mut cp = capture(&mut gate, &last);
        if stage == 0 {
            let mut output = vec![0; cp.needs.current_frame_buffer_bytes];
            cp.current_frame(&gate, &last, 93, &mut output).unwrap();
        }
        if stage == 1 { cp.begin_cycle(&gate, &last, 94).unwrap(); }
        if stage == 2 { suffix(&mut cp, &mut gate, &mut last, [true, true]); }
        let controls = observation_controls(&cp); let before = image(&gate, &last);
        let scratch = cp.scratch_shadow.clone();
        assert_eq!(cp.verify_restored_c93(&gate, &last, 93, 0), Err(C1AstroFault::Cycle));
        assert_eq!(observation_controls(&cp), controls); assert_eq!(image(&gate, &last), before);
        assert_eq!(cp.scratch_shadow, scratch);
    }
    for (cycle, ordinal, error) in [(92, 0, C1AstroFault::Cycle), (95, 0, C1AstroFault::Cycle),
        (93, 1, C1AstroFault::Order), (93, 8, C1AstroFault::Order)] {
        let (mut gate, mut last) = restored_pair(); let mut cp = capture(&mut gate, &last);
        let baseline = cp.canonical_bytes().to_vec();
        suffix(&mut cp, &mut gate, &mut last, [true, true]); restore(&mut cp, &mut gate, &mut last, &baseline);
        let controls = observation_controls(&cp);
        assert_eq!(cp.verify_restored_c93(&gate, &last, cycle, ordinal), Err(error));
        assert_eq!(observation_controls(&cp), controls);
    }
}

#[test]
fn restored_observation_rejects_corruption_without_repair_or_leaf_poison() {
    for case in 0..15 {
        let (mut gate, mut last) = restored_pair(); let mut cp = capture(&mut gate, &last);
        let baseline = cp.canonical_bytes().to_vec();
        suffix(&mut cp, &mut gate, &mut last, [true, true]); restore(&mut cp, &mut gate, &mut last, &baseline);
        match case {
            0 => cp.astro.as_mut().unwrap().used = PUSHES + 1,
            1 => cp.astro.as_mut().unwrap().inverse.swap(0, 1),
            2 => cp.astro.as_mut().unwrap().expected.swap(0, 1),
            3 => cp.last_writes = PUSHES + 1,
            4 => cp.updated_this_cycle = false,
            5 => cp.retained_last = Some(None),
            6 => cp.awake = None,
            7 => { cp.scratch_shadow.pop(); },
            8 => gate.as_mut().unwrap().calcium[0] = f32::from_bits(1),
            9 => last.as_mut().unwrap()[0] = f32::from_bits(1),
            10 => gate = gate.clone(),
            11 => cp.first_fault = Some(C1AstroFault::Grant),
            12 => cp.branch_ordinal = MAX_BRANCHES,
            13 => cp.arena[0] ^= 1,
            _ => {
                let a = cp.astro.as_mut().unwrap();
                a.records[0] = Some(Record { before_len: a.initial.len(), appended: a.initial[0],
                    evicted_origin: Some(Origin::Initial(0)), evicted: Some(vec![true, false]) });
            },
        }
        let controls = observation_controls(&cp); let storage = buffers(&cp);
        let native = image(&gate, &last); let native_owners = owners(&gate, &last);
        let bytes = (cp.image.clone(), cp.arena.clone(), cp.scratch_shadow.clone());
        let retained_pointer = cp.astro.as_ref().unwrap().records[0].as_ref()
            .and_then(|r| r.evicted.as_ref()).map(|v| v.as_ptr());
        let result = cp.verify_restored_c93(&gate, &last, 93, 0);
        assert!(result.is_err(), "corruption case {case}");
        if case == 0 { assert_eq!(result, Err(C1AstroFault::Record)); }
        if case == 11 { assert_eq!(result, Err(C1AstroFault::Grant)); }
        assert_eq!(observation_controls(&cp), controls); assert_eq!(buffers(&cp), storage);
        assert_eq!((&cp.image, &cp.arena, &cp.scratch_shadow), (&bytes.0, &bytes.1, &bytes.2));
        assert_eq!(image(&gate, &last), native); assert_eq!(owners(&gate, &last), native_owners);
        assert_eq!(cp.astro.as_ref().unwrap().records[0].as_ref()
            .and_then(|r| r.evicted.as_ref()).map(|v| v.as_ptr()), retained_pointer);
    }
}

#[test]
fn restored_observation_covers_absent_sleep_empty_and_zero_window_pairs() {
    for case in 0..4 {
        let (mut gate, mut last) = match case {
            0 => (None, None), 1 => pair(0, 0, false),
            2 => pair(1, 3, true), _ => pair(200, 0, true),
        };
        let mut cp = capture(&mut gate, &last); let baseline = cp.canonical_bytes().to_vec();
        let awake = if case == 0 { [true, false] } else if case == 3 { [false, false] } else { [true, true] };
        suffix(&mut cp, &mut gate, &mut last, awake); restore(&mut cp, &mut gate, &mut last, &baseline);
        let controls = observation_controls(&cp); let native_owners = owners(&gate, &last);
        let scratch = cp.scratch_shadow.clone();
        assert_eq!(cp.verify_restored_c93(&gate, &last, 93, 0), Ok(()));
        assert_eq!(observation_controls(&cp), controls); assert_eq!(image(&gate, &last), baseline);
        assert_eq!(owners(&gate, &last), native_owners); assert_eq!(cp.scratch_shadow, scratch);
    }
}
