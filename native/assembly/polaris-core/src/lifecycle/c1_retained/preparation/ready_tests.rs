//! Prepared common-guard fixtures, NOT_RUN. No Organism, RNG or run_cycle.
//! Ordered rearm marks exercise only the common guard, never native leaves.
//! There is no Retained/History/Cell/Astro integration fixture in this file.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn commit(state: &mut C1RetainedState) {
    let mut preparation = state.begin().unwrap();
    preparation.mark_prepared().unwrap();
    preparation.begin_commit().unwrap();
    preparation.complete_commit().unwrap();
}

fn blocked(state: &mut C1RetainedState, first: C1RetainedError, ordinal: usize) {
    assert_eq!(state.first_fault(), Some(first));
    assert!(matches!(state.begin_ready_observation(ordinal), Err(fault) if fault == first));
    assert!(matches!(state.begin_observation(), Err(fault) if fault == first));
    assert!(matches!(state.begin_committed_observation(), Err(fault) if fault == first));
    assert!(matches!(state.begin(), Err(fault) if fault == first));
    assert!(matches!(state.begin_rearm(1), Err(fault) if fault == first));
    assert_eq!(state.phase, Phase::Poisoned);
    assert_eq!(state.branch_ordinal, ordinal);
    assert_eq!(state.first_fault(), Some(first));
}

#[test]
fn initial_ready_observations_preserve_phase_and_ordinal() {
    let mut state = C1RetainedState::new();
    for _ in 0..2 {
        let observation = state.begin_ready_observation(0).unwrap();
        assert_eq!(observation.branch_ordinal(), 0);
        observation.complete().unwrap();
        assert_eq!(state.phase, Phase::Ready);
        assert_eq!(state.branch_ordinal, 0);
        assert_eq!(state.first_fault(), None);
    }
}

#[test]
fn eight_schedule_values_match_after_ordered_common_transitions() {
    let mut state = C1RetainedState::new();
    for expected in 0..8 {
        if expected != 0 {
            commit(&mut state);
            let mut rearm = state.begin_rearm(expected).unwrap();
            for leaf in [C1RearmLeaf::History, C1RearmLeaf::Cell, C1RearmLeaf::Astro] {
                rearm.mark_ready(leaf).unwrap();
            }
            rearm.complete().unwrap();
        }
        for _ in 0..2 {
            let observation = state.begin_ready_observation(expected).unwrap();
            assert_eq!(observation.branch_ordinal(), expected);
            observation.complete().unwrap();
            assert_eq!(state.phase, Phase::Ready);
            assert_eq!(state.branch_ordinal, expected);
            assert_eq!(state.first_fault(), None);
        }
    }
}

#[test]
fn stale_future_and_out_of_range_expected_values_close_the_gate() {
    for (stored, expected) in [(0, 1), (3, 2), (7, 6), (0, 8), (0, usize::MAX)] {
        let mut state = C1RetainedState::new();
        state.branch_ordinal = stored;
        assert!(matches!(state.begin_ready_observation(expected),
            Err(C1RetainedError::ReplayOrdinalMismatch)));
        blocked(&mut state, C1RetainedError::ReplayOrdinalMismatch, stored);
    }
}

#[test]
fn matching_corrupted_ordinals_do_not_pass_the_range_check() {
    for (stored, expected) in [(8, 8), (usize::MAX, usize::MAX), (8, 0)] {
        let mut state = C1RetainedState::new();
        state.branch_ordinal = stored;
        assert!(matches!(state.begin_ready_observation(expected),
            Err(C1RetainedError::ReplayOrdinalMismatch)));
        blocked(&mut state, C1RetainedError::ReplayOrdinalMismatch, stored);
    }
}

#[test]
fn restored_and_incomplete_phases_cannot_substitute_for_ready() {
    for phase in [Phase::Observing, Phase::Preparing, Phase::Prepared,
        Phase::Committing, Phase::Committed, Phase::Rearming, Phase::Poisoned] {
        let mut state = C1RetainedState { phase, first_fault: None, branch_ordinal: 0 };
        let expected = match phase {
            Phase::Observing => C1RetainedError::InterruptedObservation,
            Phase::Rearming => C1RetainedError::InterruptedRearm,
            _ => C1RetainedError::Phase,
        };
        assert!(matches!(state.begin_ready_observation(0), Err(fault) if fault == expected));
        blocked(&mut state, expected, 0);
    }
}

#[test]
fn existing_fault_precedes_phase_and_schedule_errors() {
    for phase in [Phase::Ready, Phase::Observing, Phase::Preparing, Phase::Prepared,
        Phase::Committing, Phase::Committed, Phase::Rearming, Phase::Poisoned] {
        let first = C1RetainedError::ClockSectionMismatch;
        let mut state = C1RetainedState { phase, first_fault: Some(first), branch_ordinal: 4 };
        assert!(matches!(state.begin_ready_observation(usize::MAX), Err(fault) if fault == first));
        blocked(&mut state, first, 4);
    }
}

#[test]
fn dropped_forgotten_and_unwound_observations_block_every_common_entry() {
    for loss in 0..3 {
        for entry in 0..5 {
            let mut state = C1RetainedState::new();
            let result = catch_unwind(AssertUnwindSafe(|| {
                let observation = state.begin_ready_observation(0).unwrap();
                match loss {
                    0 => drop(observation),
                    1 => std::mem::forget(observation),
                    _ => panic!("synthetic interrupted Ready observation"),
                }
            }));
            assert_eq!(result.is_err(), loss == 2);
            assert_eq!(state.first_fault(), Some(C1RetainedError::InterruptedObservation));
            match entry {
                0 => assert!(matches!(state.begin_ready_observation(0), Err(C1RetainedError::InterruptedObservation))),
                1 => assert!(matches!(state.begin_observation(), Err(C1RetainedError::InterruptedObservation))),
                2 => assert!(matches!(state.begin_committed_observation(), Err(C1RetainedError::InterruptedObservation))),
                3 => assert!(matches!(state.begin(), Err(C1RetainedError::InterruptedObservation))),
                _ => assert!(matches!(state.begin_rearm(1), Err(C1RetainedError::InterruptedObservation))),
            }
            blocked(&mut state, C1RetainedError::InterruptedObservation, 0);
        }
    }
}

#[test]
fn component_rejection_survives_completion_drop_and_retries() {
    let mut state = C1RetainedState::new();
    let mut observation = state.begin_ready_observation(0).unwrap();
    let first = C1RetainedError::MissingDeepThinking;
    assert_eq!(observation.reject(first), first);
    assert_eq!(observation.reject(C1RetainedError::ReplayOrdinalMismatch), first);
    assert_eq!(observation.complete(), Err(first));
    blocked(&mut state, first, 0);
}
