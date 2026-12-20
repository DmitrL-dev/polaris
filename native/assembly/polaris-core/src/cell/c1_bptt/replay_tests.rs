//! Prepared component fixtures NOT_RUN; no PolarRecurrentCell::new, Organism,
//! forward or run_cycle. Tagger::default may initialize a randomized hasher if run.
//! Fixture API reference (current saved source, no new historical parent claim):
//! project/polaris_program/c1_cell_transaction_v1/sources/effective/src/cell/c1_bptt/tests.rs
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;
use ndarray::Array2;
use ndarray::c1_storage_copy::C1F32StorageLayout;

type ArrayFacts = ([usize; 4], Vec<C1F32StorageLayout>, Vec<Vec<isize>>, Vec<Vec<u32>>);

fn vector(bits: u32) -> Array1<f32> {
    let mut values = Vec::with_capacity(6);
    values.extend([f32::from_bits(0x80000000), f32::from_bits(bits)]);
    Array1::from_vec(values).slice_move(ndarray::s![..;-1])
}
fn snapshot(seed: u32) -> ForwardSnapshot {
    ForwardSnapshot { input_mixed: vector(0x7fc00001+seed), gate: vector(0x7fc00011+seed),
        candidate: vector(0x7fc00021+seed), h_prev: vector(0x7fc00031+seed) }
}
fn cell(capacity: usize, length: usize, limit: usize, shifts: usize) -> Box<PolarRecurrentCell> {
    let mut history = VecDeque::with_capacity(capacity);
    assert_eq!(history.capacity(),capacity,"fixture requires exact reported capacity");
    for _ in 0..shifts { history.push_back(snapshot(100)); drop(history.pop_front()); }
    for index in 0..length { history.push_back(snapshot(index as u32)); }
    Box::new(PolarRecurrentCell {
        d_model: 2, n_dir: 0, dir_mix: vec![], gate_bias: Array1::zeros(2),
        w_input: Array2::zeros((2,2)), w_recurrent: Array2::zeros((2,2)),
        sigma2_input: Array2::zeros((2,2)), sigma2_recurrent: Array2::zeros((2,2)),
        myelin: Array2::zeros((2,2)), prediction_error: 0.0, learning_rate: 0.1,
        h: Array1::zeros(2), eligibility_trace: Array2::zeros((2,2)), last_input: Array1::zeros(2),
        bptt_history: history, bptt_k: limit, neural_hunger: 0.5, hunger_log_counter: 7,
        recent_accuracy: VecDeque::with_capacity(100), max_recent_accuracy: 100,
        associative_memory: Array2::zeros((1,2)), memory_size: 1, memory_ptr: 0,
        predicted_next_h: Array1::zeros(2), self_state: Array1::zeros(2), self_alpha: 0.1,
        tagger: crate::synaptic_tagging::SynapticTagger::default(), learning_rate_mod: 1.0,
        myelin_sum_cache: std::cell::Cell::new(None), c1_bptt: C1BpttSlot::default(),
    })
}
fn payload(queue: &VecDeque<ForwardSnapshot>) -> Vec<ArrayFacts> {
    queue.iter().map(|item| {
        let values = arrays(item);
        (std::array::from_fn(|i| values[i].as_ptr() as usize),
            values.iter().map(|v| v.c1_storage_layout().unwrap()).collect(),
            values.iter().map(|v| v.strides().to_vec()).collect(),
            values.iter().map(|v| v.iter().map(|x| x.to_bits()).collect()).collect())
    }).collect()
}

/// Independent snapshot of all 21 State fields, not ReadyWitness as an oracle.
/// At Ready records must all be None; their full representation is that fact.
#[derive(Debug, PartialEq, Eq)]
struct State21 {
    owner: usize, slot: usize, queue_slot: usize, allocation: usize,
    capacity: usize, limit: usize, initial_head: Option<usize>, expected_head: Option<usize>,
    initial_len: usize, expected_len: usize, initial: [Option<Witness>; MAX_SNAPSHOTS],
    expected: [Option<Origin>; MAX_SNAPSHOTS], records: [bool; MAX_PUSHES], used: usize,
    arena: Vec<u8>, baseline_bytes: usize, retained_bytes: usize,
    phase: Phase, completed_cycle: usize, active_cycle: usize, first_fault: Option<C1BpttFault>,
}
fn state21(live: &PolarRecurrentCell) -> State21 {
    let boxed = live.c1_bptt.state.as_ref().unwrap().borrow(); let state: &State = &**boxed;
    let State { owner, slot, queue_slot, allocation, capacity, limit, initial_head, expected_head,
        initial_len, expected_len, initial, expected, records, used, arena, baseline_bytes,
        retained_bytes, phase, completed_cycle, active_cycle, first_fault } = state;
    assert!(records.iter().all(Option::is_none),"State21 snapshot requires no owned records");
    State21 { owner:*owner, slot:*slot, queue_slot:*queue_slot, allocation:*allocation,
        capacity:*capacity, limit:*limit, initial_head:*initial_head, expected_head:*expected_head,
        initial_len:*initial_len, expected_len:*expected_len, initial:*initial, expected:*expected,
        records:std::array::from_fn(|i| records[i].is_none()), used:*used, arena:arena.clone(),
        baseline_bytes:*baseline_bytes, retained_bytes:*retained_bytes, phase:*phase,
        completed_cycle:*completed_cycle, active_cycle:*active_cycle, first_fault:*first_fault }
}
fn assert_ready(live: &PolarRecurrentCell, route: &C1BpttRoute, original: &State21) {
    let current = state21(live);
    assert_eq!((current.phase,current.completed_cycle,current.active_cycle,current.first_fault),
        (Phase::Ready,93,0,None));
    assert_eq!(&current,original); assert_eq!(route.route_state,RouteState::Usable);
}
fn backings(live: &PolarRecurrentCell, route: &C1BpttRoute) -> [usize;9] {
    let boxed = live.c1_bptt.state.as_ref().unwrap().borrow(); let state: &State = &**boxed;
    [state as *const State as usize,state.arena.as_ptr() as usize,state.arena.len(),state.arena.capacity(),
        buffer(&live.bptt_history),live.bptt_history.capacity(),route.image.as_ptr() as usize,route.image.len(),route.image.capacity()]
}
fn capture(live: &mut PolarRecurrentCell) -> C1BpttRoute {
    let needs = checkpoint_needs(live).unwrap();
    C1BpttRoute::capture_at_c93(live,93,needs.baseline_heap_request,needs.checkpoint_storage_request).unwrap()
}
fn cycle(route: &mut C1BpttRoute, live: &mut PolarRecurrentCell, cycle: usize, count: usize) {
    route.begin_cycle(live,cycle).unwrap();
    for index in 0..count { native_push(live,snapshot((cycle+index) as u32)).unwrap(); }
    route.finish_cycle(live,cycle).unwrap();
}
fn suffix(route: &mut C1BpttRoute, live: &mut PolarRecurrentCell, count: usize) {
    cycle(route,live,94,count); cycle(route,live,95,count);
}
fn restore(route: &mut C1BpttRoute, live: &mut PolarRecurrentCell) {
    let image = route.canonical_bytes().to_vec();
    route.prepare_rewind(live,95,&image).unwrap().commit_queue_only().unwrap();
    assert_eq!(route.route_state,RouteState::Consumed);
}
fn consumed() -> (Box<PolarRecurrentCell>, C1BpttRoute) {
    let mut live = cell(5,3,3,4); let mut route = capture(&mut live);
    suffix(&mut route,&mut live,2); restore(&mut route,&mut live); (live,route)
}
fn empty_head_probe(queue: &mut VecDeque<ForwardSnapshot>) -> usize {
    assert!(queue.is_empty() && queue.capacity() > 0);
    queue.push_back(snapshot(200)); let pointer = queue.front().unwrap() as *const ForwardSnapshot as usize;
    drop(queue.pop_back()); pointer
}

#[test]
fn eight_wrapped_branches_restore_all_state21_and_original_payload() {
    let mut live = cell(5,3,3,4); assert!(!live.bptt_history.as_slices().1.is_empty());
    let original_payload = payload(&live.bptt_history);
    let physical = (head(&live.bptt_history).unwrap(),live.bptt_history.as_slices().0.len());
    let mut route = capture(&mut live); let original = state21(&live); let storage = backings(&live,&route);
    assert_ready(&live,&route,&original);
    for branch in 0..MAX_BRANCHES {
        assert_eq!(route.branch_ordinal,branch); suffix(&mut route,&mut live,2);
        // Final restore here is a leaf fixture, not an extra native C1 branch.
        restore(&mut route,&mut live);
        assert_eq!(payload(&live.bptt_history),original_payload);
        assert_eq!((head(&live.bptt_history).unwrap(),live.bptt_history.as_slices().0.len()),physical);
        assert_eq!(backings(&live,&route),storage);
        if branch+1 < MAX_BRANCHES {
            route.rearm_bptt_only(&mut live,93,branch+1).unwrap(); assert_ready(&live,&route,&original);
        }
    }
}

#[test]
fn empty_nonzero_head_zero_limit_returns_none_and_zero_retired_arena() {
    let mut live = cell(5,0,0,2); let physical = empty_head_probe(&mut live.bptt_history);
    let mut route = capture(&mut live); let original = state21(&live);
    assert_eq!((original.initial_head,original.expected_head),(None,None));
    for branch in 0..MAX_BRANCHES {
        suffix(&mut route,&mut live,2);
        { let state = live.c1_bptt.state.as_ref().unwrap().borrow();
            assert!(state.initial_head.is_some()); assert_eq!(state.used,4);
            assert!(state.records.iter().all(|r| r.as_ref().unwrap().evicted.is_some())); }
        restore(&mut route,&mut live);
        assert_eq!(empty_head_probe(&mut live.bptt_history),physical);
        { let state = live.c1_bptt.state.as_ref().unwrap().borrow();
            assert_eq!((state.initial_head,state.expected_head),(None,None));
            assert!(state.arena[state.baseline_bytes..].iter().all(|&byte| byte == 0)); }
        if branch+1 < MAX_BRANCHES {
            route.rearm_bptt_only(&mut live,93,branch+1).unwrap(); assert_ready(&live,&route,&original);
        }
    }
}

#[test]
fn zero_push_empty_queue_preserves_private_head_and_full_ready_state() {
    let mut live = cell(5,0,0,3); let physical = empty_head_probe(&mut live.bptt_history);
    let mut route = capture(&mut live); let original = state21(&live);
    suffix(&mut route,&mut live,0); restore(&mut route,&mut live);
    assert_eq!(empty_head_probe(&mut live.bptt_history),physical);
    route.rearm_bptt_only(&mut live,93,1).unwrap(); assert_ready(&live,&route,&original);
}

#[test]
fn duplicate_skipped_out_of_bound_ordinals_and_wrong_cycle_are_terminal() {
    for case in 0..5 {
        let (mut live,mut route) = consumed();
        if case == 4 { route.rearm_bptt_only(&mut live,93,1).unwrap(); suffix(&mut route,&mut live,2); restore(&mut route,&mut live); }
        let (cycle,next) = match case { 0 => (93,0),1 => (93,2),2 => (93,MAX_BRANCHES),3 => (92,1),_ => (93,1) };
        let before = payload(&live.bptt_history);
        assert!(matches!(route.rearm_bptt_only(&mut live,cycle,next),Err(C1BpttFault::Cycle)));
        assert_eq!(route.route_state,RouteState::Closed); assert_eq!(payload(&live.bptt_history),before);
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::RouteClosed)));
    }
}

#[test]
fn rearm_before_successful_commit_cannot_mint_consumed_authority() {
    for stage in 0..3 {
        let mut live = cell(5,3,3,4); let mut route = capture(&mut live);
        if stage == 1 { route.begin_cycle(&live,94).unwrap(); }
        if stage == 2 { suffix(&mut route,&mut live,2); }
        let before = payload(&live.bptt_history);
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::RouteClosed)));
        assert_eq!(route.route_state,RouteState::Closed); assert_eq!(route.branch_ordinal,0);
        assert_eq!(payload(&live.bptt_history),before);
    }
}

#[test]
fn forbidden_begin_or_prepare_after_consumption_irreversibly_closes_route() {
    for prepare in [false,true] {
        let (mut live,mut route) = consumed(); let image = route.canonical_bytes().to_vec();
        if prepare { assert!(matches!(route.prepare_rewind(&mut live,95,&image),Err(C1BpttFault::RouteClosed))); }
        else { assert!(matches!(route.begin_cycle(&live,94),Err(C1BpttFault::RouteClosed))); }
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::RouteClosed)));
        assert_eq!(route.route_state,RouteState::Closed);
    }
}

#[test]
fn duplicate_capture_even_wrong_cycle_poison_original_and_prevents_rearm() {
    for cycle in [93,92] {
        let (mut live,mut route) = consumed(); let before = payload(&live.bptt_history);
        assert!(matches!(C1BpttRoute::capture_at_c93(&mut live,cycle,MAX_HEAP_GRANT,MAX_CHECKPOINT_GRANT),Err(C1BpttFault::AlreadyArmed)));
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::AlreadyArmed)));
        assert_eq!(live.c1_bptt.state.as_ref().unwrap().borrow().first_fault,Some(C1BpttFault::AlreadyArmed));
        assert_eq!(payload(&live.bptt_history),before); assert_eq!(route.route_state,RouteState::Closed);
    }
}

#[test]
fn abandoned_binding_and_interrupted_partial_commit_never_produce_consumed() {
    for partial in [false,true] {
        let mut live = cell(5,3,3,4); let mut route = capture(&mut live); suffix(&mut route,&mut live,2);
        let image = route.canonical_bytes().to_vec(); let mut binding = route.prepare_rewind(&mut live,95,&image).unwrap();
        if partial {
            let index = binding.state.used-1; let start = binding.state.records[index].as_ref().unwrap().appended.start;
            binding.state.arena[start] ^= 1;
            assert!(binding.commit_queue_only().is_err());
        } else { drop(binding); }
        assert_eq!(route.route_state,RouteState::Closed);
        let expected = if partial { C1BpttFault::InterruptedCommit } else { C1BpttFault::AbandonedRewind };
        assert_eq!(live.c1_bptt.state.as_ref().unwrap().borrow().first_fault,Some(expected));
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::RouteClosed)));
    }
}

#[test]
fn foreign_owner_or_replaced_slot_never_rearms_original_route() {
    { let (mut live,mut route) = consumed(); let mut foreign = cell(5,3,3,4);
        assert!(matches!(route.rearm_bptt_only(&mut foreign,93,1),Err(C1BpttFault::Owner)));
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::RouteClosed))); }
    { let (mut live,mut route) = consumed(); let retained_slot = std::mem::replace(&mut live.c1_bptt,C1BpttSlot::default());
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::MissingSlot)));
        assert!(retained_slot.state.is_some()); assert_eq!(route.route_state,RouteState::Closed); }
}

#[test]
fn changed_retired_arena_byte_is_rejected_without_silent_zeroing() {
    let (mut live,mut route) = consumed(); let index;
    { let mut state = live.c1_bptt.state.as_ref().unwrap().borrow_mut(); index = state.baseline_bytes; state.arena[index] = 0x5a; }
    let before = payload(&live.bptt_history);
    assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::Image)));
    assert_eq!(live.c1_bptt.state.as_ref().unwrap().borrow().arena[index],0x5a);
    assert_eq!(payload(&live.bptt_history),before); assert_eq!(route.branch_ordinal,0);
}

#[test]
fn invalid_used_extra_owned_record_expected_and_witness_are_not_repaired() {
    for case in 0..7 {
        let (mut live,mut route) = if case == 6 {
            let mut live = cell(5,0,0,2); let mut route = capture(&mut live);
            suffix(&mut route,&mut live,2); restore(&mut route,&mut live); (live,route)
        } else { consumed() };
        let held_pointer; let original_witness;
        { let mut state = live.c1_bptt.state.as_ref().unwrap().borrow_mut();
            original_witness = state.initial[0];
            held_pointer = if case == 1 {
                let held = snapshot(70); let pointer = held.gate.as_ptr();
                state.records[0] = Some(PushRecord { before_len:3,appended:state.initial[0].unwrap(),
                    evicted:Some(held),evicted_origin:Some(Origin::Initial(0)) }); Some(pointer)
            } else { None };
            match case { 0 => state.used = MAX_PUSHES+1,1 => {},2 => state.expected[0] = Some(Origin::Appended(0)),
                3 => state.initial[0].as_mut().unwrap().start += 1,4 => state.expected_len += 1,
                5 => { let tail = state.initial_len; state.expected[tail] = Some(Origin::Appended(0)); },
                _ => { assert_eq!((state.initial_head,state.used),(None,0)); state.expected_head = Some(0); } }
        }
        let before = payload(&live.bptt_history);
        assert!(route.rearm_bptt_only(&mut live,93,1).is_err());
        let state = live.c1_bptt.state.as_ref().unwrap().borrow();
        match case { 0 => assert_eq!(state.used,MAX_PUSHES+1),
            1 => assert_eq!(state.records[0].as_ref().unwrap().evicted.as_ref().unwrap().gate.as_ptr(),held_pointer.unwrap()),
            2 => assert_eq!(state.expected[0],Some(Origin::Appended(0))),
            3 => assert_ne!(state.initial[0],original_witness),4 => assert_eq!(state.expected_len,4),
            5 => assert_eq!(state.expected[state.initial_len],Some(Origin::Appended(0))),
            _ => { assert_eq!(state.initial_head,None); assert_eq!(state.expected_head,Some(0)); assert_eq!(state.used,0); } }
        assert_eq!(payload(&live.bptt_history),before); assert_eq!(route.route_state,RouteState::Closed);
    }
}

#[test]
fn existing_first_fault_is_never_cleared_by_rearm_requests() {
    let (mut live,mut route) = consumed();
    { let mut state = live.c1_bptt.state.as_ref().unwrap().borrow_mut(); let _: Result<()> = state.fail(C1BpttFault::Grant); }
    assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::Grant)));
    for (cycle,next) in [(93,1),(92,0),(93,8)] {
        assert!(matches!(route.rearm_bptt_only(&mut live,cycle,next),Err(C1BpttFault::RouteClosed)));
        assert_eq!(live.c1_bptt.state.as_ref().unwrap().borrow().first_fault,Some(C1BpttFault::Grant));
    }
}

#[test]
fn repeated_replay_preserves_box_arena_queue_and_image_backings() {
    // This observes named pointers/capacities, not global allocator activity.
    for empty in [false,true] {
        let mut live = if empty { cell(5,0,0,2) } else { cell(5,3,3,4) };
        let mut route = capture(&mut live); let original = backings(&live,&route); let ready = state21(&live);
        for branch in 0..MAX_BRANCHES {
            suffix(&mut route,&mut live,2); assert_eq!(backings(&live,&route),original);
            restore(&mut route,&mut live); assert_eq!(backings(&live,&route),original);
            if branch+1 < MAX_BRANCHES {
                route.rearm_bptt_only(&mut live,93,branch+1).unwrap();
                assert_eq!(backings(&live,&route),original); assert_ready(&live,&route,&ready);
            }
        }
    }
}

#[test]
fn ninth_branch_is_rejected_after_fixture_only_eighth_restore() {
    let mut live = cell(5,3,3,4); let mut route = capture(&mut live);
    for branch in 0..MAX_BRANCHES {
        suffix(&mut route,&mut live,2); restore(&mut route,&mut live);
        if branch+1 < MAX_BRANCHES { route.rearm_bptt_only(&mut live,93,branch+1).unwrap(); }
    }
    let before = payload(&live.bptt_history);
    assert!(matches!(route.rearm_bptt_only(&mut live,93,MAX_BRANCHES),Err(C1BpttFault::Cycle)));
    assert_eq!(route.branch_ordinal,7); assert_eq!(route.route_state,RouteState::Closed);
    assert_eq!(payload(&live.bptt_history),before);
}

#[test]
fn unused_or_padding_arena_corruption_before_prepare_is_not_erased() {
    for padding in [false,true] {
        let mut live = cell(5,3,3,4); let mut route = capture(&mut live);
        let count = if padding { 2 } else { 0 }; suffix(&mut route,&mut live,count);
        let index;
        { let mut state = live.c1_bptt.state.as_ref().unwrap().borrow_mut();
            index = if padding { state.records[0].as_ref().unwrap().appended.end } else { state.baseline_bytes };
            assert!(index < state.baseline_bytes+SNAPSHOT_IMAGE_MAX); assert_eq!(state.arena[index],0);
            state.arena[index] = 0x6b;
        }
        let before = payload(&live.bptt_history); let image = route.canonical_bytes().to_vec();
        assert!(matches!(route.prepare_rewind(&mut live,95,&image),Err(C1BpttFault::Image)));
        assert_eq!(live.c1_bptt.state.as_ref().unwrap().borrow().arena[index],0x6b);
        assert_eq!(payload(&live.bptt_history),before); assert_eq!(route.route_state,RouteState::Closed);
        assert!(matches!(route.rearm_bptt_only(&mut live,93,1),Err(C1BpttFault::RouteClosed)));
    }
}

// M: the exclusive temporary borrow must leave no persistent control mutation.
#[test]
fn observation_bptt_preserves_state21_and_consumed_route_through_last_ordinal() {
    let (mut live, mut route) = consumed();
    for ordinal in 0..8 {
        if ordinal != 0 {
            route.rearm_bptt_only(&mut live, 93, ordinal).unwrap();
            suffix(&mut route, &mut live, 2); restore(&mut route, &mut live);
        }
        let before = state21(&live); let storage = backings(&live, &route);
        let values = payload(&live.bptt_history); let image = route.canonical_bytes().to_vec();
        for _ in 0..2 {
            assert_eq!(route.verify_restored_c93(&live, 93, ordinal), Ok(()));
            assert_eq!(state21(&live), before); assert_eq!(backings(&live, &route), storage);
            assert_eq!(payload(&live.bptt_history), values); assert_eq!(route.canonical_bytes(), image);
            assert_eq!(route.route_state, RouteState::Consumed); assert_eq!(route.branch_ordinal, ordinal);
            assert!(live.c1_bptt.state.as_ref().unwrap().try_borrow_mut().is_ok());
        }
    }
}

#[test]
fn observation_bptt_rejects_shared_and_exclusive_aliases_without_consuming_them() {
    let (live, route) = consumed(); let before = state21(&live);
    let slot = live.c1_bptt.state.as_ref().unwrap();
    {
        let shared = slot.borrow();
        assert_eq!(route.verify_restored_c93(&live, 93, 0), Err(C1BpttFault::Borrowed));
        assert!(slot.try_borrow_mut().is_err());
        assert_eq!(shared.phase, Phase::Restored);
    }
    {
        let exclusive = slot.borrow_mut();
        assert_eq!(route.verify_restored_c93(&live, 93, 0), Err(C1BpttFault::Borrowed));
        assert!(slot.try_borrow().is_err());
        assert_eq!(exclusive.phase, Phase::Restored);
    }
    assert_eq!(state21(&live), before); assert_eq!(route.route_state, RouteState::Consumed);
    assert_eq!(route.verify_restored_c93(&live, 93, 0), Ok(()));
    assert!(slot.try_borrow_mut().is_ok());
}

#[test]
fn observation_bptt_validation_errors_release_borrow_and_preserve_retired_state() {
    for case in 0..6 {
        let (mut live, mut route) = consumed();
        match case {
            0 => live.bptt_history.front_mut().unwrap().input_mixed[0] = 42.0,
            1 => live.c1_bptt.state.as_ref().unwrap().borrow_mut().active_cycle = 94,
            2 => route.branch_ordinal = 8,
            3 => route.route_state = RouteState::Usable,
            _ => {},
        }
        let before = state21(&live); let values = payload(&live.bptt_history);
        let control = (route.route_state, route.branch_ordinal); let storage = backings(&live, &route);
        assert!(route.verify_restored_c93(&live, if case == 4 { 92 } else { 93 },
            if case == 5 { 1 } else { route.branch_ordinal }).is_err(), "BPTT observation case {case}");
        assert!(live.c1_bptt.state.as_ref().unwrap().try_borrow_mut().is_ok());
        assert_eq!(state21(&live), before); assert_eq!(payload(&live.bptt_history), values);
        assert_eq!(backings(&live, &route), storage);
        assert_eq!((route.route_state, route.branch_ordinal), control);
    }
}
