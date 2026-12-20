//! Prepared common-state fixtures, NOT_RUN. No Organism, RNG or run_cycle.
//! Rearm markers exercise the common guard only; native leaves are not called.
use super::*;

fn commit(state: &mut C1RetainedState) {
    let mut preparation = state.begin().unwrap();
    preparation.mark_prepared().unwrap();
    preparation.begin_commit().unwrap();
    preparation.complete_commit().unwrap();
}

#[test]
fn every_phase_stored_fault_and_ordinal_is_copied_without_normalization() {
    let phases = [
        (Phase::Ready, C1RetainedControlPhase::Ready),
        (Phase::Observing, C1RetainedControlPhase::Observing),
        (Phase::Preparing, C1RetainedControlPhase::Preparing),
        (Phase::Prepared, C1RetainedControlPhase::Prepared),
        (Phase::Committing, C1RetainedControlPhase::Committing),
        (Phase::Committed, C1RetainedControlPhase::Committed),
        (Phase::Rearming, C1RetainedControlPhase::Rearming),
        (Phase::Executing, C1RetainedControlPhase::Executing),
        (Phase::PendingReadback, C1RetainedControlPhase::PendingReadback),
        (Phase::Poisoned, C1RetainedControlPhase::Poisoned),
    ];
    for (phase, expected_phase) in phases {
        for first_fault in [None, Some(C1RetainedError::ClockSectionMismatch)] {
            for branch_ordinal in [0, 7, usize::MAX] {
                let state = C1RetainedState { phase, first_fault, branch_ordinal };
                let expected = C1RetainedControlSnapshot {
                    phase: expected_phase, first_fault, branch_ordinal,
                };
                assert_eq!(state.control_snapshot(), expected);
                assert_eq!(state.control_snapshot(), expected);
                assert_eq!((state.phase, state.first_fault, state.branch_ordinal),
                    (phase, first_fault, branch_ordinal));
            }
        }
    }
}

#[test]
fn successful_observation_exposes_observing_only_while_the_guard_is_active() {
    let mut state = C1RetainedState::new();
    let before = state.control_snapshot();
    assert_eq!(before.phase, C1RetainedControlPhase::Ready);
    for _ in 0..2 {
        let observation = state.begin_ready_observation(0).unwrap();
        let during = observation.state.control_snapshot();
        assert_eq!(during, C1RetainedControlSnapshot {
            phase: C1RetainedControlPhase::Observing,
            first_fault: None, branch_ordinal: 0,
        });
        assert_ne!(during, before);
        assert_eq!(observation.state.control_snapshot(), during);
        observation.complete().unwrap();
        assert_eq!(state.control_snapshot(), before);
    }
}

#[test]
fn component_rejection_is_visible_without_replacing_the_first_fault() {
    let mut state = C1RetainedState::new();
    let first = C1RetainedError::MissingDeepThinking;
    let mut observation = state.begin_ready_observation(0).unwrap();
    assert_eq!(observation.reject(first), first);
    let expected = C1RetainedControlSnapshot {
        phase: C1RetainedControlPhase::Poisoned,
        first_fault: Some(first), branch_ordinal: 0,
    };
    assert_eq!(observation.state.control_snapshot(), expected);
    assert_eq!(observation.reject(C1RetainedError::ReplayOrdinalMismatch), first);
    assert_eq!(observation.state.control_snapshot(), expected);
    assert_eq!(observation.complete(), Err(first));
    assert_eq!(state.control_snapshot(), expected);
    assert!(matches!(state.begin(), Err(fault) if fault == first));
    assert_eq!(state.control_snapshot(), expected);
}

#[test]
fn forgotten_guard_diagnosis_does_not_replace_the_raw_stored_fault() {
    for rearming in [false, true] {
        let mut state = C1RetainedState::new();
        let (phase, fault) = if rearming {
            commit(&mut state);
            std::mem::forget(state.begin_rearm(1).unwrap());
            (C1RetainedControlPhase::Rearming, C1RetainedError::InterruptedRearm)
        } else {
            std::mem::forget(state.begin_ready_observation(0).unwrap());
            (C1RetainedControlPhase::Observing, C1RetainedError::InterruptedObservation)
        };
        let raw = C1RetainedControlSnapshot { phase, first_fault: None, branch_ordinal: 0 };
        assert_eq!(state.control_snapshot(), raw);
        assert_eq!(state.first_fault(), Some(fault));
        assert_eq!(state.control_snapshot(), raw);
        assert_eq!(state.first_fault, None);
        assert!(matches!(state.begin(), Err(actual) if actual == fault));
        assert_eq!(state.control_snapshot(), C1RetainedControlSnapshot {
            phase: C1RetainedControlPhase::Poisoned,
            first_fault: Some(fault), branch_ordinal: 0,
        });
    }
}

#[test]
fn changing_an_owned_snapshot_cannot_change_or_reopen_the_owner() {
    let mut state = C1RetainedState::new();
    state.branch_ordinal = 4;
    let first = C1RetainedError::ClockSectionMismatch;
    state.poison(first);
    let original = state.control_snapshot();
    let mut copy = original;
    copy.phase = C1RetainedControlPhase::Ready;
    copy.first_fault = None;
    copy.branch_ordinal = 0;
    assert_ne!(copy, original);
    assert_eq!(state.control_snapshot(), original);
    assert!(matches!(state.begin_ready_observation(0), Err(fault) if fault == first));
    assert_eq!(state.control_snapshot(), original);
}

#[test]
fn prepare_commit_and_rearm_publish_their_actual_phase_and_ordinal() {
    let mut state = C1RetainedState::new();
    let before = state.control_snapshot();
    let mut preparation = state.begin().unwrap();
    assert_eq!(preparation.state.control_snapshot().phase, C1RetainedControlPhase::Preparing);
    preparation.mark_prepared().unwrap();
    assert_eq!(preparation.state.control_snapshot().phase, C1RetainedControlPhase::Prepared);
    preparation.begin_commit().unwrap();
    assert_eq!(preparation.state.control_snapshot().phase, C1RetainedControlPhase::Committing);
    preparation.complete_commit().unwrap();
    assert_eq!(preparation.state.control_snapshot(), C1RetainedControlSnapshot {
        phase: C1RetainedControlPhase::Committed, ..before
    });
    drop(preparation);
    let mut rearm = state.begin_rearm(1).unwrap();
    let during = C1RetainedControlSnapshot {
        phase: C1RetainedControlPhase::Rearming, ..before
    };
    assert_eq!(rearm.state.control_snapshot(), during);
    for leaf in [C1RearmLeaf::History, C1RearmLeaf::Cell, C1RearmLeaf::Astro] {
        rearm.mark_ready(leaf).unwrap();
        assert_eq!(rearm.state.control_snapshot(), during);
    }
    rearm.complete().unwrap();
    assert_eq!(state.control_snapshot(), C1RetainedControlSnapshot {
        phase: C1RetainedControlPhase::Ready, first_fault: None, branch_ordinal: 1,
    });
}
