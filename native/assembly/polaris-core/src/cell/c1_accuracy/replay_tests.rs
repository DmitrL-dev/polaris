//! Prepared component fixtures NOT_RUN; no compilation or native evidence.
//! No PolarRecurrentCell::new/Organism/forward/run_cycle. Tagger::default may
//! initialize a randomized hasher if these manual fixtures are later executed.
//! Fixture API reference: current INPUT only, no additional parent/ancestry proof:
//! project/polaris_program/c1_cell_transaction_v1/sources/effective/src/cell/c1_accuracy/tests.rs
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;
use ndarray::{Array1, Array2};

fn tiny(queue: VecDeque<f32>, limit: usize) -> Box<PolarRecurrentCell> {
    Box::new(PolarRecurrentCell {
        d_model: 1, n_dir: 0, dir_mix: vec![], gate_bias: Array1::zeros(1),
        w_input: Array2::zeros((1,1)), w_recurrent: Array2::zeros((1,1)),
        sigma2_input: Array2::zeros((1,1)), sigma2_recurrent: Array2::zeros((1,1)),
        myelin: Array2::zeros((1,1)), prediction_error: 0.0, learning_rate: 0.1,
        h: Array1::zeros(1), eligibility_trace: Array2::zeros((1,1)), last_input: Array1::zeros(1),
        bptt_history: VecDeque::new(), bptt_k: 5, neural_hunger: 0.5, hunger_log_counter: 7,
        recent_accuracy: queue, max_recent_accuracy: limit, associative_memory: Array2::zeros((1,1)),
        memory_size: 1, memory_ptr: 0, predicted_next_h: Array1::zeros(1), self_state: Array1::zeros(1),
        self_alpha: 0.1, tagger: crate::synaptic_tagging::SynapticTagger::default(),
        learning_rate_mod: 1.0, myelin_sum_cache: std::cell::Cell::new(None),
        #[cfg(feature = "c1-bptt-rewind-v1")]
        c1_bptt: Default::default(),
    })
}
fn queue(capacity: usize, bits: &[u32], shifts: usize) -> VecDeque<f32> {
    let mut queue = VecDeque::with_capacity(capacity);
    assert_eq!(queue.capacity(),capacity,"fixture requires exact reported capacity");
    for _ in 0..shifts { queue.push_back(0.0); queue.pop_front(); }
    for &bits in bits { queue.push_back(f32::from_bits(bits)); }
    queue
}
fn observed_bits(queue: &VecDeque<f32>) -> Vec<u32> {
    queue.iter().map(|value| value.to_bits()).collect()
}
fn queue_facts(queue: &VecDeque<f32>) -> (usize,usize,usize,usize,usize,Vec<u32>) {
    (queue.as_slices().1.as_ptr() as usize,queue.as_slices().0.as_ptr() as usize,
        queue.capacity(),queue.len(),queue.as_slices().0.len(),observed_bits(queue))
}
fn next_append_address(queue: &mut VecDeque<f32>) -> usize {
    assert!(queue.is_empty() && queue.capacity() > 0);
    // Synthetic fixture probe only: before capture/after completed undo.
    // Push_back/pop_back preserves the private empty head; not a pure exporter.
    queue.push_back(f32::from_bits(0x7fc00001));
    let pointer = queue.front().unwrap() as *const f32 as usize;
    queue.pop_back(); pointer
}

// Independent value snapshot of all fifteen original route fields. Ordinal is
// checked separately. This does not use the production rearm guard as oracle.
#[derive(Debug, PartialEq, Eq)]
struct Ready15 {
    owner: *const PolarRecurrentCell,
    slot: *const VecDeque<f32>,
    allocation: *const f32,
    capacity: usize,
    limit: usize,
    initial_len: usize,
    expected_len: usize,
    baseline: [u32; MAX_VALUES],
    expected: [u32; MAX_VALUES],
    records: [Option<Record>; RECORDS],
    used: usize,
    completed_cycle: usize,
    active_cycle: usize,
    phase: Phase,
    first_fault: Option<C1AccuracyFault>,
}
fn ready15(route: &C1AccuracyRoute) -> Ready15 {
    assert_eq!(route.records, [None; RECORDS]);
    Ready15 { owner:route.owner, slot:route.slot, allocation:route.allocation,
        capacity:route.capacity, limit:route.limit, initial_len:route.initial_len,
        expected_len:route.expected_len, baseline:route.baseline, expected:route.expected,
        records:route.records, used:route.used, completed_cycle:route.completed_cycle,
        active_cycle:route.active_cycle, phase:route.phase, first_fault:route.first_fault }
}
fn capture(cell: &PolarRecurrentCell) -> C1AccuracyRoute {
    C1AccuracyRoute::capture_at_c93(cell,93,std::mem::size_of::<C1AccuracyRoute>()).unwrap()
}
fn step(route: &mut C1AccuracyRoute, cell: &mut PolarRecurrentCell, cycle: usize, bits: u32) {
    route.begin_cycle(cell,cycle).unwrap();
    route.update_neural_hunger(cell,cycle,f32::from_bits(bits),0.5,1).unwrap();
    route.finish_cycle(cell,cycle).unwrap();
}
fn complete(route: &mut C1AccuracyRoute, cell: &mut PolarRecurrentCell) {
    step(route,cell,94,0x80000000); step(route,cell,95,0x7fc00031);
}
fn restore(route: &mut C1AccuracyRoute, cell: &mut PolarRecurrentCell) {
    let image=route.canonical_bytes();
    route.prepare_rewind(cell,95,&image).unwrap().commit_queue_only();
    assert_eq!(route.phase,Phase::Restored);
}
fn restored() -> (Box<PolarRecurrentCell>,C1AccuracyRoute) {
    let mut cell=tiny(queue(4,&[0,0x80000000,0x7fc00011],3),3);
    let mut route=capture(&cell); complete(&mut route,&mut cell); restore(&mut route,&mut cell);
    (cell,route)
}

#[test]
fn eight_wrapped_suffixes_restore_all_fifteen_fields_and_original_buffer() {
    let mut cell=tiny(queue(4,&[0x80000000,0x7fc00011,0],3),3);
    let original=queue_facts(&cell.recent_accuracy);
    let mut route=capture(&cell); let ready=ready15(&route); let image=route.canonical_bytes();
    let route_address=&route as *const C1AccuracyRoute;
    for branch in 0..8 {
        assert_eq!(route.branch_ordinal,branch);
        assert_eq!(ready15(&route),ready);
        assert_eq!(route.canonical_bytes(),image);
        complete(&mut route,&mut cell); restore(&mut route,&mut cell);
        assert_eq!(queue_facts(&cell.recent_accuracy),original);
        assert_eq!(route.expected,route.baseline); assert_eq!(route.used,0);
        if branch<7 {
            route.rearm_accuracy_only(&cell,93,branch+1).unwrap();
            assert_eq!(&route as *const C1AccuracyRoute,route_address);
            assert_eq!(ready15(&route),ready);
        }
    }
}

#[test]
fn empty_nonzero_head_zero_limit_replays_without_normalizing_head() {
    let mut cell=tiny(queue(4,&[],3),0);
    let pointer=next_append_address(&mut cell.recent_accuracy);
    let mut route=capture(&cell); let ready=ready15(&route);
    for branch in 0..8 {
        complete(&mut route,&mut cell); restore(&mut route,&mut cell);
        assert!(cell.recent_accuracy.is_empty());
        assert_eq!(next_append_address(&mut cell.recent_accuracy),pointer);
        if branch<7 { route.rearm_accuracy_only(&cell,93,branch+1).unwrap(); assert_eq!(ready15(&route),ready); }
    }
}

#[test]
fn empty_positive_limit_rewinds_two_appends_before_next_suffix() {
    let mut cell=tiny(queue(4,&[],2),3);
    let pointer=next_append_address(&mut cell.recent_accuracy);
    let mut route=capture(&cell); let ready=ready15(&route);
    for branch in 0..2 {
        complete(&mut route,&mut cell); assert_eq!(cell.recent_accuracy.len(),2);
        restore(&mut route,&mut cell);
        assert_eq!(next_append_address(&mut cell.recent_accuracy),pointer);
        if branch==0 { route.rearm_accuracy_only(&cell,93,1).unwrap(); assert_eq!(ready15(&route),ready); }
    }
}

#[test]
fn ninety_nine_and_hundred_values_preserve_the_extra_inverse_slot() {
    for length in [99,100] {
        let bits:Vec<u32>=(0..length).map(|n|0x3f000000+n as u32).collect();
        let mut cell=tiny(queue(101,&bits,47),100);
        let original=queue_facts(&cell.recent_accuracy);
        let mut route=capture(&cell); let ready=ready15(&route);
        for branch in 0..2 {
            complete(&mut route,&mut cell); assert_eq!(cell.recent_accuracy.len(),100);
            restore(&mut route,&mut cell); assert_eq!(queue_facts(&cell.recent_accuracy),original);
            if branch==0 { route.rearm_accuracy_only(&cell,93,1).unwrap(); assert_eq!(ready15(&route),ready); }
        }
    }
}

#[test]
fn wrong_duplicate_skipped_or_out_of_range_ordinal_and_cycle_are_terminal() {
    for (cycle,next) in [(93,0),(93,2),(93,8),(92,1),(94,1)] {
        let (cell,mut route)=restored(); let before=queue_facts(&cell.recent_accuracy);
        assert_eq!(route.rearm_accuracy_only(&cell,cycle,next),Err(C1AccuracyFault::Cycle));
        assert_eq!(route.phase,Phase::Poisoned); assert_eq!(route.branch_ordinal,0);
        assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::Cycle));
        assert_eq!(queue_facts(&cell.recent_accuracy),before);
    }
    let (cell,mut route)=restored(); route.rearm_accuracy_only(&cell,93,1).unwrap();
    assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::Phase));
}

#[test]
fn rearm_from_ready_admitted_updated_or_complete_is_forbidden() {
    for point in 0..4 {
        let mut cell=tiny(queue(4,&[0],1),2); let mut route=capture(&cell);
        match point {
            1 => { route.begin_cycle(&cell,94).unwrap(); },
            2 => { route.begin_cycle(&cell,94).unwrap(); route.update_neural_hunger(&mut cell,94,0.5,0.5,1).unwrap(); },
            3 => complete(&mut route,&mut cell),
            _ => (),
        }
        let before=queue_facts(&cell.recent_accuracy);
        assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::Phase));
        assert_eq!(queue_facts(&cell.recent_accuracy),before); assert_eq!(route.phase,Phase::Poisoned);
    }
}

#[test]
fn begin_or_prepare_after_restored_closes_rearm_instead_of_reopening_it() {
    for prepare in [false,true] {
        let (mut cell,mut route)=restored(); let before=queue_facts(&cell.recent_accuracy);
        if prepare {
            let image=route.canonical_bytes();
            assert!(matches!(route.prepare_rewind(&mut cell,95,&image),Err(C1AccuracyFault::Phase)));
        } else { assert_eq!(route.begin_cycle(&cell,94),Err(C1AccuracyFault::Phase)); }
        assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::Phase));
        assert_eq!(queue_facts(&cell.recent_accuracy),before);
    }
}

#[test]
fn abandoned_and_interrupted_bindings_never_authorize_rearm() {
    let mut cell=tiny(queue(4,&[0],0),2); let mut route=capture(&cell);
    complete(&mut route,&mut cell); let image=route.canonical_bytes();
    let before=queue_facts(&cell.recent_accuracy);
    drop(route.prepare_rewind(&mut cell,95,&image).unwrap());
    assert_eq!(route.first_fault,Some(C1AccuracyFault::AbandonedRewind));
    assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::AbandonedRewind));
    assert_eq!(queue_facts(&cell.recent_accuracy),before);

    let mut cell=tiny(queue(4,&[0],0),2); let mut route=capture(&cell);
    complete(&mut route,&mut cell); let image=route.canonical_bytes();
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut bound=route.prepare_rewind(&mut cell,95,&image).unwrap();
        // Deliberately invalidate an already bound target through private test
        // access. No production catch/continuation or rollback claim follows.
        *bound.target.back_mut().unwrap()=f32::from_bits(0x3f123456);
        bound.commit_queue_only();
    }));
    assert!(result.is_err()); assert_eq!(route.phase,Phase::Poisoned);
    assert_eq!(route.first_fault,Some(C1AccuracyFault::InterruptedCommit));
    assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::InterruptedCommit));
}

#[test]
fn foreign_owner_and_replaced_queue_do_not_pass_pointer_witnesses() {
    let (cell,mut route)=restored(); let other=tiny(queue(4,&[0,0x80000000,0x7fc00011],3),3);
    assert_eq!(route.rearm_accuracy_only(&other,93,1),Err(C1AccuracyFault::Owner));
    assert_eq!(route.branch_ordinal,0); assert_eq!(cell.recent_accuracy.len(),3);
    let (mut cell,mut route)=restored();
    let replacement=queue(4,&[0,0x80000000,0x7fc00011],3);
    let old=std::mem::replace(&mut cell.recent_accuracy,replacement);
    assert_ne!(buffer_identity(&old),buffer_identity(&cell.recent_accuracy));
    let before=queue_facts(&cell.recent_accuracy);
    assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::Allocation));
    assert_eq!(queue_facts(&cell.recent_accuracy),before);
    // Keeping old alive excludes reuse of its allocation in this fixture only.
    assert_eq!(old.len(),3);
}

#[test]
fn retired_metadata_corruption_is_rejected_without_repair() {
    for case in 0..7 {
        let (cell,mut route)=restored();
        match case {
            0 => route.used=RECORDS+1,
            1 => route.records[1]=Some(Record{before_len:3,appended_bits:7,evicted_bits:Some(0)}),
            2 => route.expected[MAX_VALUES-1]=0x80000000,
            3 => route.expected_len=route.initial_len+1,
            4 => route.active_cycle=95,
            5 => route.completed_cycle=94,
            6 => route.expected[0]^=1,
            _ => unreachable!(),
        }
        let used=route.used; let records=route.records; let expected=route.expected;
        let length=route.expected_len; let active=route.active_cycle; let completed=route.completed_cycle;
        let before=queue_facts(&cell.recent_accuracy);
        let fault=if case==4 || case==5 { C1AccuracyFault::Cycle } else { C1AccuracyFault::Record };
        assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(fault));
        assert_eq!(route.used,used); assert_eq!(route.records,records); assert_eq!(route.expected,expected);
        assert_eq!(route.expected_len,length); assert_eq!(route.active_cycle,active); assert_eq!(route.completed_cycle,completed);
        assert_eq!(route.branch_ordinal,0); assert_eq!(queue_facts(&cell.recent_accuracy),before);
    }
}

#[test]
fn an_existing_first_fault_is_never_cleared_or_replaced() {
    let (cell,mut route)=restored(); route.first_fault=Some(C1AccuracyFault::Values);
    assert_eq!(route.rearm_accuracy_only(&cell,92,8),Err(C1AccuracyFault::Values));
    assert_eq!(route.first_fault,Some(C1AccuracyFault::Values)); assert_eq!(route.phase,Phase::Poisoned);
    assert_eq!(route.branch_ordinal,0); assert_eq!(route.completed_cycle,95);
}

#[test]
fn prepare_with_wrong_active_cycle_rejects_before_queue_mutation() {
    let mut cell=tiny(queue(4,&[0],2),2); let mut route=capture(&cell);
    complete(&mut route,&mut cell); let image=route.canonical_bytes(); route.active_cycle=94;
    let before=queue_facts(&cell.recent_accuracy);
    assert!(matches!(route.prepare_rewind(&mut cell,95,&image),Err(C1AccuracyFault::Cycle)));
    assert_eq!(queue_facts(&cell.recent_accuracy),before); assert_eq!(route.active_cycle,94);
    assert_eq!(route.rearm_accuracy_only(&cell,93,1),Err(C1AccuracyFault::Cycle));
}

#[test]
fn ninth_suffix_is_denied_after_eight_successful_local_restores() {
    let mut cell=tiny(queue(4,&[0],2),2); let mut route=capture(&cell);
    for branch in 0..8 {
        // Restoring the eighth leaf is a component-fixture check for the ninth
        // rejection, not an additional C1 branch or common attempt permission.
        complete(&mut route,&mut cell); restore(&mut route,&mut cell);
        if branch<7 { route.rearm_accuracy_only(&cell,93,branch+1).unwrap(); }
    }
    let before=queue_facts(&cell.recent_accuracy);
    assert_eq!(route.rearm_accuracy_only(&cell,93,8),Err(C1AccuracyFault::Cycle));
    assert_eq!(route.branch_ordinal,7); assert_eq!(route.begin_cycle(&cell,94),Err(C1AccuracyFault::Cycle));
    assert_eq!(queue_facts(&cell.recent_accuracy),before);
}

#[test]
fn local_commit_and_rearm_preserve_suffix_hunger_and_other_cell_values() {
    let mut cell=tiny(queue(4,&[0],1),2); let mut route=capture(&cell);
    complete(&mut route,&mut cell);
    let suffix=(cell.neural_hunger.to_bits(),cell.hunger_log_counter,cell.prediction_error.to_bits());
    restore(&mut route,&mut cell);
    assert_eq!((cell.neural_hunger.to_bits(),cell.hunger_log_counter,cell.prediction_error.to_bits()),suffix);
    route.rearm_accuracy_only(&cell,93,1).unwrap();
    assert_eq!((cell.neural_hunger.to_bits(),cell.hunger_log_counter,cell.prediction_error.to_bits()),suffix);
}

// M: leaf observations return errors; only the enclosing guard latches them.
#[test]
fn observation_accuracy_preserves_all_restored_fields_and_final_ordinal() {
    let (mut live, mut route) = restored();
    for ordinal in 0..8 {
        if ordinal != 0 {
            route.rearm_accuracy_only(&live, 93, ordinal).unwrap();
            complete(&mut route, &mut live); restore(&mut route, &mut live);
        }
        let before = ready15(&route); let values = queue_facts(&live.recent_accuracy);
        let scalar = (live.neural_hunger.to_bits(), live.hunger_log_counter);
        for _ in 0..2 {
            assert_eq!(route.verify_restored_c93(&live, 93, ordinal), Ok(()));
            assert_eq!(ready15(&route), before); assert_eq!(route.branch_ordinal, ordinal);
            assert_eq!(queue_facts(&live.recent_accuracy), values);
            assert_eq!((live.neural_hunger.to_bits(), live.hunger_log_counter), scalar);
        }
        assert_eq!(route.phase, Phase::Restored);
    }
}

#[test]
fn observation_accuracy_rejects_values_controls_owner_cycle_and_ordinal() {
    for case in 0..8 {
        let (mut live, mut route) = restored();
        let foreign = tiny(queue(4, &[0, 0x80000000, 0x7fc00011], 3), 3);
        match case {
            0 => *live.recent_accuracy.front_mut().unwrap() = 0.125,
            1 => route.used = 1,
            2 => route.branch_ordinal = 8,
            3 => route.phase = Phase::Ready,
            4 => route.first_fault = Some(C1AccuracyFault::Limit),
            _ => {},
        }
        let before = ready15(&route); let ordinal = route.branch_ordinal;
        let values = queue_facts(&live.recent_accuracy);
        let target = if case == 5 { &*foreign } else { &*live };
        let result = route.verify_restored_c93(target, if case == 6 { 92 } else { 93 },
            if case == 7 { 1 } else { ordinal });
        assert!(result.is_err(), "accuracy observation case {case}");
        if case == 4 { assert_eq!(result, Err(C1AccuracyFault::Limit)); }
        assert_eq!(ready15(&route), before); assert_eq!(route.branch_ordinal, ordinal);
        assert_eq!(queue_facts(&live.recent_accuracy), values);
    }
}
