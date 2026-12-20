//! Prepared local common-state fixtures, NOT_RUN. No native owner/cycle.
//! These do not exercise C1PendingReadback construction, native exporters or Drop.
use super::*;

fn pending(ordinal: usize, before: usize) -> C1RetainedState {
    let mut state = C1RetainedState::new();
    state.branch_ordinal = ordinal;
    let mut permit = state.begin_suffix(ordinal, before).unwrap();
    permit.check_entry(before).unwrap();
    permit.complete(before + 1).unwrap();
    state
}

#[test]
fn pending_observation_returns_exact_phase_fault_and_ordinal_without_admission() {
    for ordinal in [0, 7] {
        let mut state = pending(ordinal, 93);
        let raw = state.control_snapshot();
        assert_eq!(raw.phase, C1RetainedControlPhase::PendingReadback);
        assert_eq!(raw.first_fault, None);
        for _ in 0..2 {
            state.require_pending_readback(ordinal).unwrap();
            let observation = state.begin_observation().unwrap();
            assert_eq!(observation.state.phase, Phase::Observing);
            observation.complete().unwrap();
            assert_eq!(state.control_snapshot(), raw);
        }
        assert!(matches!(state.begin_suffix(ordinal, 94), Err(C1RetainedError::Phase)));
    }
}

#[test]
fn pending_refuses_next_restore_ready_committed_and_rearm_paths() {
    for before in [93, 94] {
        for path in 0..5 {
            let mut state = pending(0, before);
            match path {
                0 => assert!(matches!(state.begin_suffix(0, before + 1), Err(C1RetainedError::Phase))),
                1 => assert!(matches!(state.begin(), Err(C1RetainedError::Phase))),
                2 => assert!(matches!(state.begin_ready_observation(0), Err(C1RetainedError::Phase))),
                3 => assert!(matches!(state.begin_committed_observation(), Err(C1RetainedError::Phase))),
                4 => assert!(matches!(state.begin_rearm(1), Err(C1RetainedError::Phase))),
                _ => unreachable!(),
            }
            assert_eq!(state.phase, Phase::Poisoned);
            assert_eq!(state.first_fault, Some(C1RetainedError::Phase));
            assert_eq!(state.branch_ordinal, 0);
        }
    }
}

#[test]
fn pending_requires_exact_bounded_ordinal_and_does_not_rewrite_it() {
    for expected in [1, 8, usize::MAX] {
        let mut state = pending(0, 93);
        assert_eq!(state.require_pending_readback(expected), Err(C1RetainedError::ReplayOrdinalMismatch));
        assert_eq!(state.branch_ordinal, 0);
        assert_eq!(state.phase, Phase::Poisoned);
    }
}

#[test]
fn lost_or_dropped_pending_observation_never_reopens_the_state() {
    for forget in [false, true] {
        let mut state = pending(0, 93);
        let observation = state.begin_observation().unwrap();
        if forget { std::mem::forget(observation); } else { drop(observation); }
        if forget {
            assert_eq!(state.control_snapshot().phase, C1RetainedControlPhase::Observing);
            assert_eq!(state.control_snapshot().first_fault, None);
        }
        assert_eq!(state.require_pending_readback(0), Err(C1RetainedError::InterruptedObservation));
        assert_eq!(state.phase, Phase::Poisoned);
        assert!(matches!(state.begin(), Err(C1RetainedError::InterruptedObservation)));
    }
}

#[test]
fn readback_rejection_keeps_first_fault_through_later_interruption_and_entry() {
    for first in [C1RetainedError::IncompleteReadback, C1RetainedError::ReadbackAllocation,
        C1RetainedError::ReadbackLayout, C1RetainedError::MissingDeepThinking] {
        let mut state = pending(0, 93);
        assert_eq!(state.reject_readback(first), first);
        assert_eq!(state.reject_readback(C1RetainedError::InterruptedReadback), first);
        assert_eq!(state.require_pending_readback(0), Err(first));
        assert!(matches!(state.begin_suffix(0, 94), Err(found) if found == first));
        assert_eq!(state.control_snapshot(), C1RetainedControlSnapshot {
            phase: C1RetainedControlPhase::Poisoned, first_fault: Some(first), branch_ordinal: 0,
        });
    }
}

#[test]
fn pending_validator_cannot_manufacture_a_pending_phase_from_other_phases() {
    for phase in [Phase::Ready, Phase::Prepared, Phase::Committing, Phase::Committed,
        Phase::Poisoned] {
        let mut state = C1RetainedState { phase, first_fault: None, branch_ordinal: 0 };
        assert_eq!(state.require_pending_readback(0), Err(C1RetainedError::Phase));
        assert_eq!(state.phase, Phase::Poisoned);
    }
}
