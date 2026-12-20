//! Prepared fixtures NOT_RUN. No Organism::new/PolarRecurrentCell::new or run_cycle; Tagger::default may initialize a randomized hasher if fixtures are later executed.
use super::*;
use ndarray::{Array1, Array2};

fn tiny(queue: VecDeque<f32>, limit: usize) -> PolarRecurrentCell {
    PolarRecurrentCell {
        d_model: 1, n_dir: 0, dir_mix: vec![], gate_bias: Array1::zeros(1),
        w_input: Array2::zeros((1, 1)), w_recurrent: Array2::zeros((1, 1)),
        sigma2_input: Array2::zeros((1, 1)), sigma2_recurrent: Array2::zeros((1, 1)),
        myelin: Array2::zeros((1, 1)), prediction_error: 0.0, learning_rate: 0.1,
        h: Array1::zeros(1), eligibility_trace: Array2::zeros((1, 1)), last_input: Array1::zeros(1),
        bptt_history: VecDeque::new(), bptt_k: 5, neural_hunger: 0.5, hunger_log_counter: 7,
        recent_accuracy: queue, max_recent_accuracy: limit, associative_memory: Array2::zeros((1, 1)),
        memory_size: 1, memory_ptr: 0, predicted_next_h: Array1::zeros(1), self_state: Array1::zeros(1),
        self_alpha: 0.1, tagger: crate::synaptic_tagging::SynapticTagger::default(),
        learning_rate_mod: 1.0, myelin_sum_cache: std::cell::Cell::new(None),
        #[cfg(feature = "c1-bptt-rewind-v1")]
        c1_bptt: Default::default(),
    }
}

fn queue(capacity: usize, bits: &[u32], shifts: usize) -> VecDeque<f32> {
    let mut queue = VecDeque::with_capacity(capacity);
    for _ in 0..shifts { queue.push_back(0.0); queue.pop_front(); }
    for &bits in bits { queue.push_back(f32::from_bits(bits)); }
    queue
}

fn capture(cell: &PolarRecurrentCell) -> C1AccuracyRoute {
    C1AccuracyRoute::capture_at_c93(cell, 93, std::mem::size_of::<C1AccuracyRoute>()).unwrap()
}

fn step(route: &mut C1AccuracyRoute, cell: &mut PolarRecurrentCell, cycle: usize, bits: u32) {
    route.begin_cycle(cell, cycle).unwrap();
    route.update_neural_hunger(cell, cycle, f32::from_bits(bits), 0.5, 1).unwrap();
    route.finish_cycle(cell, cycle).unwrap();
}

#[test]
fn wrapping_two_evictions_restore_bits_split_and_allocation() {
    let mut cell = tiny(queue(4, &[0x80000000, 0x7fc00001, 0], 3), 3);
    let original = logical_bits(&cell.recent_accuracy).unwrap();
    let split = cell.recent_accuracy.as_slices().0.len();
    let allocation = buffer_identity(&cell.recent_accuracy);
    let mut route = capture(&cell); let image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 0x7fc00002);
    step(&mut route, &mut cell, 95, 0x3f800000);
    route.prepare_rewind(&mut cell, 95, &image).unwrap().commit_queue_only();
    assert_eq!(logical_bits(&cell.recent_accuracy).unwrap(), original);
    assert_eq!(cell.recent_accuracy.as_slices().0.len(), split);
    assert_eq!(buffer_identity(&cell.recent_accuracy), allocation);
    assert_eq!(cell.recent_accuracy.capacity(), 4);
}

#[test]
fn empty_nonzero_head_zero_limit_rewinds_before_popping_appended() {
    let mut cell = tiny(queue(4, &[], 2), 0);
    // Probe the next physical slot without moving the empty queue's head.
    cell.recent_accuracy.push_back(1.0);
    let before = cell.recent_accuracy.front().unwrap() as *const f32;
    cell.recent_accuracy.pop_back();
    let mut route = capture(&cell); let image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 0x80000000);
    step(&mut route, &mut cell, 95, 0x7fc00001);
    route.prepare_rewind(&mut cell, 95, &image).unwrap().commit_queue_only();
    assert!(cell.recent_accuracy.is_empty());
    cell.recent_accuracy.push_back(1.0);
    assert_eq!(cell.recent_accuracy.front().unwrap() as *const f32, before);
    cell.recent_accuracy.pop_back();
}

#[test]
fn full_hundred_values_use_the_101st_inverse_scratch_slot() {
    let bits: Vec<u32> = (0..100).map(|n| 0x3f000000 + n).collect();
    let mut cell = tiny(queue(101, &bits, 47), 100);
    let original = logical_bits(&cell.recent_accuracy).unwrap();
    let mut route = capture(&cell); let image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 0x7fc00001);
    step(&mut route, &mut cell, 95, 0x80000000);
    route.prepare_rewind(&mut cell, 95, &image).unwrap().commit_queue_only();
    assert_eq!(logical_bits(&cell.recent_accuracy).unwrap(), original);
    assert_eq!(cell.recent_accuracy.capacity(), 101);
}

#[test]
fn capture_rejects_no_room_for_first_or_second_native_push() {
    let first = tiny(queue(2, &[0, 1], 0), 2);
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&first, 93, 500_000_000), Err(C1AccuracyFault::Capacity)));
    let second = tiny(queue(2, &[0], 0), 2);
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&second, 93, 500_000_000), Err(C1AccuracyFault::Capacity)));
    let zero = tiny(VecDeque::new(), 0);
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&zero, 93, 500_000_000), Err(C1AccuracyFault::Capacity)));
}

#[test]
fn capture_rejects_wrong_cycle_limit_length_and_inline_grant() {
    let cell = tiny(queue(3, &[0], 0), 1);
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&cell, 94, 500_000_000), Err(C1AccuracyFault::CaptureCycle)));
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&cell, 93, 0), Err(C1AccuracyFault::InlineGrant)));
    let limit = tiny(queue(102, &[], 0), 101);
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&limit, 93, 500_000_000), Err(C1AccuracyFault::Limit)));
    let length = tiny(queue(102, &vec![0; 101], 0), 100);
    assert!(matches!(C1AccuracyRoute::capture_at_c93(&length, 93, 500_000_000), Err(C1AccuracyFault::Length)));
}

#[test]
fn wrong_cycle_duplicate_and_missing_updates_are_sticky() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let mut wrong = capture(&cell);
    assert_eq!(wrong.begin_cycle(&cell, 95), Err(C1AccuracyFault::Cycle));
    assert_eq!(wrong.begin_cycle(&cell, 94), Err(C1AccuracyFault::Cycle));
    let mut missing = capture(&cell); missing.begin_cycle(&cell, 94).unwrap();
    assert_eq!(missing.finish_cycle(&cell, 94), Err(C1AccuracyFault::Phase));
    let mut duplicate = capture(&cell); duplicate.begin_cycle(&cell, 94).unwrap();
    duplicate.update_neural_hunger(&mut cell, 94, 0.1, 0.5, 1).unwrap();
    assert_eq!(duplicate.update_neural_hunger(&mut cell, 94, 0.1, 0.5, 1), Err(C1AccuracyFault::Phase));
}

#[test]
fn owner_limit_and_raw_bit_mutations_are_rejected() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let other = tiny(queue(4, &[0], 0), 2);
    let mut owner = capture(&cell);
    assert_eq!(owner.begin_cycle(&other, 94), Err(C1AccuracyFault::Owner));
    let mut limit = capture(&cell); cell.max_recent_accuracy = 1;
    assert_eq!(limit.begin_cycle(&cell, 94), Err(C1AccuracyFault::Limit));
    cell.max_recent_accuracy = 2;
    let mut bits = capture(&cell); cell.recent_accuracy[0] = f32::from_bits(0x80000000);
    assert_eq!(bits.begin_cycle(&cell, 94), Err(C1AccuracyFault::Values));
}

#[test]
fn changed_capacity_and_unrouted_length_are_rejected() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let mut route = capture(&cell); cell.recent_accuracy.reserve(10);
    assert_eq!(route.begin_cycle(&cell, 94), Err(C1AccuracyFault::Capacity));
    let mut route = capture(&cell); cell.recent_accuracy.push_back(1.0);
    assert_eq!(route.begin_cycle(&cell, 94), Err(C1AccuracyFault::Length));
}

#[test]
fn altered_section_is_rejected_before_queue_writes() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let mut route = capture(&cell); let mut image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 1); step(&mut route, &mut cell, 95, 2);
    let before = logical_bits(&cell.recent_accuracy).unwrap(); image[0] ^= 1;
    assert!(matches!(route.prepare_rewind(&mut cell, 95, &image), Err(C1AccuracyFault::Image)));
    assert_eq!(logical_bits(&cell.recent_accuracy).unwrap(), before);
}

#[test]
fn abandoned_binding_poison_is_retained() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let mut route = capture(&cell); let image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 1); step(&mut route, &mut cell, 95, 2);
    drop(route.prepare_rewind(&mut cell, 95, &image).unwrap());
    assert!(matches!(route.prepare_rewind(&mut cell, 95, &image), Err(C1AccuracyFault::AbandonedRewind)));
}

#[test]
fn restored_route_is_one_use_only() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let mut route = capture(&cell); let image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 1); step(&mut route, &mut cell, 95, 2);
    route.prepare_rewind(&mut cell, 95, &image).unwrap().commit_queue_only();
    assert_eq!(route.begin_cycle(&cell, 94), Err(C1AccuracyFault::Phase));
}

#[test]
fn queue_rewind_does_not_restore_other_hunger_fields() {
    let mut cell = tiny(queue(4, &[0], 0), 2);
    let mut route = capture(&cell); let image = route.canonical_bytes();
    step(&mut route, &mut cell, 94, 0x3f000000); step(&mut route, &mut cell, 95, 0x3f000000);
    cell.neural_hunger = 0.75; cell.hunger_log_counter = 99; cell.prediction_error = 0.125;
    route.prepare_rewind(&mut cell, 95, &image).unwrap().commit_queue_only();
    assert_eq!(cell.neural_hunger.to_bits(), 0.75_f32.to_bits());
    assert_eq!(cell.hunger_log_counter, 99);
    assert_eq!(cell.prediction_error.to_bits(), 0.125_f32.to_bits());
}

// Current-image component definitions NOT_RUN. Existing tiny literal only;
// its Tagger::default may initialize a randomized hasher if later executed.
#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_accuracy_accepts_actual_finished_active_counters_without_normalization() {
    use super::super::c1_transaction::C1CellReadBoundary;
    let mut live = tiny(queue(4, &[0x8000_0000], 2), 2);
    let mut route = capture(&live); let baseline = route.canonical_bytes();
    for (cycle, bits, boundary) in [(94, 0x7fc1_2345, C1CellReadBoundary::Ready94),
        (95, 0x7fa1_2345, C1CellReadBoundary::Complete95)] {
        step(&mut route, &mut live, cycle, bits);
        assert_eq!(route.active_cycle, cycle);
        let before = (route.phase, route.completed_cycle, route.active_cycle,
            route.first_fault, route.branch_ordinal, route.used, route.expected, route.records);
        let native = logical_bits(&live.recent_accuracy).unwrap();
        for _ in 0..2 {
            let image = route.current_image(&live, boundary, 0).unwrap();
            assert_ne!(image, baseline);
            assert_eq!(&image[24..32], &(live.recent_accuracy.len() as u64).to_le_bytes());
            for (index, value) in live.recent_accuracy.iter().enumerate() {
                assert_eq!(&image[32 + 4 * index..36 + 4 * index], &value.to_bits().to_le_bytes());
            }
            assert_eq!(logical_bits(&live.recent_accuracy).unwrap(), native);
            assert_eq!((route.phase, route.completed_cycle, route.active_cycle,
                route.first_fault, route.branch_ordinal, route.used, route.expected, route.records), before);
            assert_eq!(route.canonical_bytes(), baseline);
        }
        // Deliberate private corruption is rejected, never silently repaired.
        route.active_cycle = 0;
        assert_eq!(route.current_image(&live, boundary, 0), Err(C1AccuracyFault::Phase));
        assert_eq!(route.active_cycle, 0);
        route.active_cycle = cycle; // Fixture-only recovery of the deliberate edit.
    }
}

#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_accuracy_rejects_owner_ordinal_and_unfinished_boundary_without_writes() {
    use super::super::c1_transaction::C1CellReadBoundary;
    let live = tiny(queue(4, &[0x8000_0000], 2), 2);
    let foreign = tiny(queue(4, &[0x8000_0000], 2), 2);
    let mut route = capture(&live); let saved = route.canonical_bytes();
    assert_eq!(route.current_image(&foreign, C1CellReadBoundary::Ready93, 0), Err(C1AccuracyFault::Owner));
    for ordinal in [1, 8, usize::MAX] {
        assert_eq!(route.current_image(&live, C1CellReadBoundary::Ready93, ordinal), Err(C1AccuracyFault::Cycle));
    }
    route.begin_cycle(&live, 94).unwrap();
    let controls = (route.phase, route.completed_cycle, route.active_cycle, route.first_fault);
    assert_eq!(route.current_image(&live, C1CellReadBoundary::Ready94, 0), Err(C1AccuracyFault::Phase));
    assert_eq!((route.phase, route.completed_cycle, route.active_cycle, route.first_fault), controls);
    assert_eq!(route.canonical_bytes(), saved);
}

#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_accuracy_reads_initial_and_retired_queue_without_rearming() {
    use super::super::c1_transaction::C1CellReadBoundary;
    let mut live = tiny(queue(4, &[0x8000_0000, 0x7fa1_2345], 3), 2);
    let mut route = capture(&live); let baseline = route.canonical_bytes();
    assert_eq!(route.current_image(&live, C1CellReadBoundary::Ready93, 0).unwrap(), baseline);
    step(&mut route, &mut live, 94, 0x7fc1_2345);
    step(&mut route, &mut live, 95, 0x8000_0000);
    route.prepare_rewind(&mut live, 95, &baseline).unwrap().commit_queue_only();
    let controls = (route.phase, route.completed_cycle, route.active_cycle,
        route.first_fault, route.branch_ordinal, route.used);
    assert_eq!(route.current_image(&live, C1CellReadBoundary::Restored93, 0).unwrap(), baseline);
    assert_eq!((route.phase, route.completed_cycle, route.active_cycle,
        route.first_fault, route.branch_ordinal, route.used), controls);
    assert_eq!(route.phase, Phase::Restored);
}

// Prepared remaining controls, NOT_RUN. Manual queues; Default may seed a hasher.
#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
mod remaining_control_frames {
    use super::*;
    use crate::cell::c1_transaction::{C1CellReadBoundary as Boundary,
        control_frame::fixture_support::{Lane, Reader}};

    fn write(route: &C1AccuracyRoute, live: &PolarRecurrentCell, boundary: Boundary,
        ordinal: usize, lane: &mut Lane) -> Result<(), C1AccuracyFault>
    {
        route.control_preflight(live, boundary, ordinal)?;
        route.emit_controls(lane).map_err(|_| C1AccuracyFault::Image)
    }
    fn read(route: &C1AccuracyRoute, live: &PolarRecurrentCell, boundary: Boundary) -> Lane {
        let mut lane = Lane::gather(); write(route, live, boundary, 0, &mut lane).unwrap(); lane
    }
    fn facts(route: &C1AccuracyRoute) -> impl PartialEq + std::fmt::Debug {
        ((route.owner, route.slot, route.allocation, route.capacity, route.limit,
            route.initial_len, route.expected_len, route.baseline),
         (route.expected, route.records, route.used, route.completed_cycle,
            route.active_cycle, route.phase, route.first_fault, route.branch_ordinal))
    }
    fn decode(route: &C1AccuracyRoute, lane: &Lane) {
        let mut r = Reader::new(&lane.bytes); assert_eq!(r.take(8), b"C1ACP001");
        for expected in [route.capacity, route.limit, route.initial_len, route.expected_len] {
            assert_eq!(r.word(), expected);
        }
        for expected in route.baseline { assert_eq!(r.bits(), expected); }
        for expected in route.expected { assert_eq!(r.bits(), expected); }
        for expected in route.records {
            assert_eq!(r.byte(), u8::from(expected.is_some()));
            if let Some(record) = expected {
                assert_eq!(r.word(), record.before_len); assert_eq!(r.bits(), record.appended_bits);
                assert_eq!(r.byte(), u8::from(record.evicted_bits.is_some()));
                if let Some(bits) = record.evicted_bits { assert_eq!(r.bits(), bits); }
            }
        }
        for expected in [route.used, route.completed_cycle, route.active_cycle] { assert_eq!(r.word(), expected); }
        let phase = match route.phase { Phase::Ready => 1, Phase::Admitted => 2, Phase::Updated => 3,
            Phase::Complete => 4, Phase::Prepared => 5, Phase::Restored => 6, Phase::Poisoned => 7 };
        assert_eq!(r.byte(), phase); assert_eq!(r.byte(), 0); assert_eq!(r.word(), route.branch_ordinal); r.done();
        assert_eq!(lane.ids, vec![route as *const _ as usize, route.owner as usize,
            route.slot as usize, route.allocation as usize]);
    }

    #[test]
    fn accuracy_control_decodes_four_boundaries_wrapped_and_zero_limit_without_writes() {
        for (bits, limit, shifts) in [(vec![0x80000000, 0x7fa12345], 2, 3), (vec![], 0, 2)] {
            let mut live = Box::new(tiny(queue(4, &bits, shifts), limit));
            let mut route = capture(&live); let image = route.canonical_bytes();
            for (cycle, boundary) in [(93, Boundary::Ready93), (94, Boundary::Ready94), (95, Boundary::Complete95)] {
                if cycle != 93 { step(&mut route, &mut live, cycle, if cycle == 94 { 0x7fc12345 } else { 0x80000000 }); }
                let before = facts(&route); let native = logical_bits(&live.recent_accuracy).unwrap();
                let lane = read(&route, &live, boundary); decode(&route, &lane);
                let repeated = read(&route, &live, boundary);
                assert_eq!(lane.bytes, repeated.bytes); assert_eq!(lane.ids, repeated.ids);
                assert_eq!(facts(&route), before); assert_eq!(logical_bits(&live.recent_accuracy).unwrap(), native);
                assert_eq!(route.canonical_bytes(), image);
                if limit == 0 && cycle > 93 {
                    let record = route.records[cycle - 94].unwrap();
                    assert_eq!(record.before_len, 0); assert_eq!(record.evicted_bits, Some(record.appended_bits));
                }
            }
            route.prepare_rewind(&mut live, 95, &image).unwrap().commit_queue_only();
            let before = facts(&route); let lane = read(&route, &live, Boundary::Restored93); decode(&route, &lane);
            assert_eq!(facts(&route), before); assert_eq!(route.phase, Phase::Restored);
        }
    }

    #[test]
    fn accuracy_control_rejects_corrupt_journal_with_valid_lanes_without_repair() {
        for case in 0..8 {
            let mut live = Box::new(tiny(queue(4, &[], 2), 0)); let mut route = capture(&live);
            step(&mut route, &mut live, 94, 0x7fa12345);
            let valid = read(&route, &live, Boundary::Ready94); // Sizes BEFORE corruption.
            match case {
                0 => route.used = RECORDS + 1,
                1 => route.records[0] = None,
                2 => route.records[1] = route.records[0],
                3 => route.records[0].as_mut().unwrap().before_len = 1,
                4 => route.records[0].as_mut().unwrap().evicted_bits = None,
                5 => route.records[0].as_mut().unwrap().evicted_bits = Some(0x80000000),
                6 => route.baseline[MAX_VALUES - 1] = 7,
                _ => { route.limit = MAX_VALUES + 1; live.max_recent_accuracy = MAX_VALUES + 1; }
            }
            let before = facts(&route); let native = logical_bits(&live.recent_accuracy).unwrap();
            let mut output = Lane::sentinels(&valid);
            assert_eq!(write(&route, &live, Boundary::Ready94, 0, &mut output), Err(C1AccuracyFault::Record));
            output.assert_untouched(); assert_eq!(facts(&route), before);
            assert_eq!(logical_bits(&live.recent_accuracy).unwrap(), native);
            if case == 1 { assert!(route.records[0].is_none()); }
        }
    }

    #[test]
    fn accuracy_control_preserves_owner_ordinal_phase_and_stored_fault_refusals() {
        for case in 0..4 {
            let live = Box::new(tiny(queue(4, &[0x80000000], 2), 2));
            let foreign = Box::new(tiny(queue(4, &[0x80000000], 2), 2)); let mut route = capture(&live);
            let valid = read(&route, &live, Boundary::Ready93);
            let expected = match case { 0 => C1AccuracyFault::Owner, 1 => C1AccuracyFault::Cycle,
                2 => { route.phase = Phase::Admitted; C1AccuracyFault::Phase },
                _ => { route.first_fault = Some(C1AccuracyFault::InterruptedCommit); C1AccuracyFault::InterruptedCommit } };
            let before = facts(&route); let mut output = Lane::sentinels(&valid);
            assert_eq!(write(&route, if case == 0 { &foreign } else { &live }, Boundary::Ready93,
                if case == 1 { 1 } else { 0 }, &mut output), Err(expected));
            output.assert_untouched(); assert_eq!(facts(&route), before);
            assert_eq!(live.recent_accuracy.front().unwrap().to_bits(), 0x80000000);
        }
    }
}
