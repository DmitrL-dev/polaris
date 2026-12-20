//! Prepared component fixtures, NOT_RUN. No Organism or native cycle driver.
//! Reuses the parent module's manual tiny Cell and original queue operations.
//! Tagger::default may seed a hasher if these fixtures are later executed.
//! Private child access below is fault-injection evidence, not a public bypass.
use super::*;

fn restored(checkpoint: &mut C1CellCheckpoint, live: &mut PolarRecurrentCell, pushes: usize) {
    let bytes = wire(checkpoint);
    let heap = checkpoint.needs().restore_heap_request;
    cycles(checkpoint, live, pushes);
    checkpoint.prepare_restore(sections(&bytes), heap).unwrap()
        .bind_to(live, 95).unwrap().commit_cell_only().unwrap();
    assert_eq!(checkpoint.state.phase, Phase::Committed);
    assert_eq!(checkpoint.state.completed_cycle, 95);
    assert_eq!(checkpoint.state.active_cycle, 0);
    assert_eq!(checkpoint.first_fault(), None);
}

fn remains_closed(checkpoint: &mut C1CellCheckpoint, live: &mut PolarRecurrentCell,
    first: C1CellFault)
{
    let before = observed(live);
    let bytes = wire(checkpoint);
    let heap = checkpoint.needs().restore_heap_request;
    assert_eq!(checkpoint.first_fault(), Some(first));
    assert_eq!(checkpoint.rearm_cell_only(live, 93, 1), Err(first));
    assert_eq!(checkpoint.begin_cycle(live, 94), Err(first));
    assert_eq!(checkpoint.update_neural_hunger(live, 94, 0.2, 0.0, 0), Err(first));
    assert_eq!(checkpoint.finish_cycle(live, 94), Err(first));
    assert!(matches!(checkpoint.prepare_restore(sections(&bytes), heap), Err(fault) if fault == first));
    assert_eq!(checkpoint.state.phase, Phase::Poisoned);
    assert_eq!(checkpoint.first_fault(), Some(first));
    assert_eq!(observed(live), before);
}

#[test]
fn eight_branches_keep_one_baseline_and_ninth_is_terminal() {
    for pushes in [0, 2] {
        let mut live = cell();
        let mut checkpoint = capture(&mut live);
        let bytes = wire(&checkpoint);
        let needs = checkpoint.needs();
        let queues = (bptt_facts(&live), accuracy_facts(&live));
        let owner = &*live as *const PolarRecurrentCell;
        for branch in 0..8 {
            assert_eq!(checkpoint.state.branch_ordinal, branch);
            assert_eq!(checkpoint.state.phase, Phase::Ready);
            assert_eq!(checkpoint.state.completed_cycle, 93);
            assert_eq!(checkpoint.state.active_cycle, 0);
            restored(&mut checkpoint, &mut live, pushes);
            checkpoint.values.matches_current(&live).unwrap();
            checkpoint.tagger.matches_current(&live.tagger).unwrap();
            assert_eq!((bptt_facts(&live), accuracy_facts(&live)), queues);
            assert_eq!(&*live as *const PolarRecurrentCell, owner);
            assert_eq!(wire(&checkpoint), bytes);
            assert_eq!(checkpoint.needs(), needs);
            if branch != 7 {
                checkpoint.rearm_cell_only(&mut live, 93, branch + 1).unwrap();
                assert_eq!(checkpoint.first_fault(), None);
            }
        }
        assert_eq!(checkpoint.rearm_cell_only(&mut live, 93, 8), Err(C1CellFault::Cycle));
        remains_closed(&mut checkpoint, &mut live, C1CellFault::Cycle);
    }
}

#[test]
fn capture_or_completed_suffix_without_commit_cannot_rearm() {
    for complete in [false, true] {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        if complete { cycles(&mut checkpoint, &mut live, 0); }
        let before = observed(&live);
        assert_eq!(checkpoint.rearm_cell_only(&mut live, 93, 1), Err(C1CellFault::Phase));
        assert_eq!(observed(&live), before);
        remains_closed(&mut checkpoint, &mut live, C1CellFault::Phase);
    }
}

#[test]
fn wrong_cycle_skipped_repeated_or_overflowing_ordinal_is_terminal() {
    for (cycle, next) in [(92, 1), (94, 1), (93, 0), (93, 2), (93, 8), (93, usize::MAX)] {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        restored(&mut checkpoint, &mut live, 0);
        assert_eq!(checkpoint.rearm_cell_only(&mut live, cycle, next), Err(C1CellFault::Cycle));
        remains_closed(&mut checkpoint, &mut live, C1CellFault::Cycle);
    }
}

#[test]
fn equal_declared_values_in_another_cell_do_not_transfer_owner() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    restored(&mut checkpoint, &mut live, 0);
    let mut other = cell();
    let original_before = observed(&live); let other_before = observed(&other);
    assert_eq!(checkpoint.rearm_cell_only(&mut other, 93, 1), Err(C1CellFault::Owner));
    assert_eq!(observed(&live), original_before); assert_eq!(observed(&other), other_before);
    remains_closed(&mut checkpoint, &mut live, C1CellFault::Owner);
}

#[test]
fn each_of_twenty_six_value_fields_is_checked_before_reopening() {
    let changes: [fn(&mut PolarRecurrentCell); 26] = [
        |c| c.d_model += 1, |c| c.n_dir += 1,
        |c| c.dir_mix.push(Array2::zeros((2, 2))),
        |c| c.gate_bias[0] = -0.0,
        |c| c.w_input[(0, 0)] = 1.0, |c| c.w_recurrent[(0, 0)] = 1.0,
        |c| c.sigma2_input[(0, 0)] = 1.0, |c| c.sigma2_recurrent[(0, 0)] = 1.0,
        |c| c.myelin[(0, 0)] = 1.0, |c| c.eligibility_trace[(0, 0)] = 1.0,
        |c| c.h[0] = f32::from_bits(0x7fc0_1234), |c| c.last_input[0] = 1.0,
        |c| c.predicted_next_h[0] = 1.0, |c| c.bptt_k += 1,
        |c| c.max_recent_accuracy += 1, |c| c.prediction_error = -0.0,
        |c| c.learning_rate = 0.7, |c| c.neural_hunger = 0.7,
        |c| c.hunger_log_counter += 1, |c| c.associative_memory[(0, 0)] = 1.0,
        |c| c.memory_size += 1, |c| c.memory_ptr += 1, |c| c.self_state[0] = 1.0,
        |c| c.self_alpha = 0.7, |c| c.learning_rate_mod = 0.7,
        |c| c.myelin_sum_cache.set(Some(-0.0)),
    ];
    for (index, change) in changes.into_iter().enumerate() {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        restored(&mut checkpoint, &mut live, 0);
        change(&mut live);
        let first = checkpoint.rearm_cell_only(&mut live, 93, 1).unwrap_err();
        assert!(matches!(first, C1CellFault::Values(_)), "native value field {index}");
        remains_closed(&mut checkpoint, &mut live, first);
    }
}

#[test]
fn changed_tagger_values_close_the_common_gate() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    restored(&mut checkpoint, &mut live, 0);
    live.tagger.tag(0, 0, TagReason::Pain, 94);
    let first = checkpoint.rearm_cell_only(&mut live, 93, 1).unwrap_err();
    assert!(matches!(first, C1CellFault::Tagger(_)));
    remains_closed(&mut checkpoint, &mut live, first);
}

#[test]
fn changed_accuracy_queue_closes_the_common_gate() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    restored(&mut checkpoint, &mut live, 0);
    *live.recent_accuracy.front_mut().unwrap() = 0.125;
    let first = checkpoint.rearm_cell_only(&mut live, 93, 1).unwrap_err();
    assert!(matches!(first, C1CellFault::Accuracy(_)));
    remains_closed(&mut checkpoint, &mut live, first);
}

#[test]
fn late_bptt_failure_keeps_common_closed_despite_private_accuracy_ready() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    restored(&mut checkpoint, &mut live, 2);
    live.bptt_history.front_mut().unwrap().input_mixed[0] = 42.0;
    let before = observed(&live);
    let first = checkpoint.rearm_cell_only(&mut live, 93, 1).unwrap_err();
    assert!(matches!(first, C1CellFault::Bptt(_)));
    assert_eq!(checkpoint.state.branch_ordinal, 0);
    assert_eq!(checkpoint.state.completed_cycle, 95);
    assert_eq!(observed(&live), before);
    remains_closed(&mut checkpoint, &mut live, first);
    // Deliberate private inspection: earlier leaf succeeded. It is not exposed
    // by C1CellCheckpoint; a whole-attempt controller must retain that boundary.
    checkpoint.accuracy.begin_cycle(&live, 94).unwrap();
    remains_closed(&mut checkpoint, &mut live, first);
}

#[test]
fn dirty_common_control_or_framing_cannot_rearm() {
    for mutation in 0..5 {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        restored(&mut checkpoint, &mut live, 0);
        match mutation {
            0 => checkpoint.state.completed_cycle = 94,
            1 => checkpoint.state.active_cycle = 95,
            2 => checkpoint.state.branch_ordinal = usize::MAX,
            3 => checkpoint.header[0] ^= 1,
            4 => checkpoint.accuracy_image[32] ^= 1,
            _ => unreachable!(),
        }
        let first = if mutation < 3 { C1CellFault::Cycle } else { C1CellFault::Image };
        assert_eq!(checkpoint.rearm_cell_only(&mut live, 93, 1), Err(first));
        remains_closed(&mut checkpoint, &mut live, first);
    }
}

#[test]
fn interrupted_rearm_or_prior_fault_stays_terminal() {
    for preexisting in [false, true] {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        restored(&mut checkpoint, &mut live, 0);
        // This is a synthetic interrupted common phase, not a claim that an
        // actual leaf panic has been injected or native unwinding measured.
        checkpoint.state.phase = Phase::Poisoned;
        let first = if preexisting {
            checkpoint.state.first_fault = Some(C1CellFault::Owner);
            C1CellFault::Owner
        } else { C1CellFault::InterruptedOperation };
        assert_eq!(checkpoint.rearm_cell_only(&mut live, 93, 1), Err(first));
        remains_closed(&mut checkpoint, &mut live, first);
    }
}

#[test]
fn inactive_common_barriers_are_required_at_begin_and_prepare() {
    for branch_overflow in [false, true] {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        if branch_overflow { checkpoint.state.branch_ordinal = 8; }
        else { checkpoint.state.active_cycle = 94; }
        assert_eq!(checkpoint.begin_cycle(&live, 94), Err(C1CellFault::Cycle));
        remains_closed(&mut checkpoint, &mut live, C1CellFault::Cycle);
    }
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    let bytes = wire(&checkpoint); let heap = checkpoint.needs().restore_heap_request;
    cycles(&mut checkpoint, &mut live, 0);
    checkpoint.state.active_cycle = 95;
    assert!(matches!(checkpoint.prepare_restore(sections(&bytes), heap), Err(C1CellFault::Cycle)));
    remains_closed(&mut checkpoint, &mut live, C1CellFault::Cycle);
}

#[test]
fn abandoned_restore_cannot_be_reopened_by_the_new_entry_point() {
    for bind in [false, true] {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        let bytes = wire(&checkpoint); let heap = checkpoint.needs().restore_heap_request;
        cycles(&mut checkpoint, &mut live, 0);
        let staged = checkpoint.prepare_restore(sections(&bytes), heap).unwrap();
        let first = if bind {
            drop(staged.bind_to(&mut live, 95).unwrap());
            C1CellFault::AbandonedBinding
        } else {
            drop(staged);
            C1CellFault::AbandonedPrepare
        };
        remains_closed(&mut checkpoint, &mut live, first);
    }
}

// M: prepared Cell-level observations. NOT_RUN; no whole Retained integration.
#[test]
fn observation_cell_preserves_committed_state_and_checks_both_retired_queues() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    assert_eq!(checkpoint.verify_restored_c93(&live, 93), Err(C1CellFault::Phase));
    assert_eq!(checkpoint.state.phase, Phase::Ready);
    for ordinal in 0..8 {
        if ordinal != 0 { checkpoint.rearm_cell_only(&mut live, 93, ordinal).unwrap(); }
        restored(&mut checkpoint, &mut live, 2);
        let before = observed(&live); let bytes = wire(&checkpoint);
        for _ in 0..2 {
            assert_eq!(checkpoint.verify_restored_c93(&live, 93), Ok(ordinal));
            assert_eq!((checkpoint.state.phase, checkpoint.state.completed_cycle,
                checkpoint.state.active_cycle, checkpoint.state.branch_ordinal, checkpoint.first_fault()),
                (Phase::Committed, 95, 0, ordinal, None));
            assert_eq!(checkpoint.accuracy.verify_restored_c93(&live, 93, ordinal), Ok(()));
            assert_eq!(checkpoint.bptt.verify_restored_c93(&live, 93, ordinal), Ok(()));
            assert_eq!(observed(&live), before); assert_eq!(wire(&checkpoint), bytes);
        }
    }
}

#[test]
fn observation_late_bptt_failure_does_not_rearm_accuracy_or_cell() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    restored(&mut checkpoint, &mut live, 2);
    live.bptt_history.front_mut().unwrap().input_mixed[0] = 42.0;
    let before = observed(&live); let bytes = wire(&checkpoint);
    let first = checkpoint.verify_restored_c93(&live, 93).unwrap_err();
    assert!(matches!(first, C1CellFault::Bptt(_)));
    assert_eq!(checkpoint.verify_restored_c93(&live, 93), Err(first));
    // Unlike rearm_cell_only's late-failure path, accuracy is still Restored.
    assert_eq!(checkpoint.accuracy.verify_restored_c93(&live, 93, 0), Ok(()));
    assert_eq!((checkpoint.state.phase, checkpoint.state.completed_cycle,
        checkpoint.state.active_cycle, checkpoint.state.branch_ordinal, checkpoint.first_fault()),
        (Phase::Committed, 95, 0, 0, None));
    assert_eq!(observed(&live), before); assert_eq!(wire(&checkpoint), bytes);
    // Failure latching belongs to the real enclosing observation guard; this
    // component fixture does not pretend to execute RetainedOriginal.
}
