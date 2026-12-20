//! Prepared local guard fixtures, NOT_RUN. No native owner or cycle is executed.
//! Manual cycle numbers test the permit protocol, not native advancement or a ledger.
use super::*;

fn blocked(state: &mut C1RetainedState, fault: C1RetainedError) {
    assert_eq!(state.first_fault(), Some(fault));
    assert_eq!(state.control_snapshot().phase, C1RetainedControlPhase::Poisoned);
    assert!(matches!(state.begin_suffix(0, 93), Err(found) if found == fault));
    assert!(matches!(state.begin(), Err(found) if found == fault));
    assert!(matches!(state.begin_ready_observation(0), Err(found) if found == fault));
    assert_eq!(state.first_fault, Some(fault));
}

#[test]
fn each_suffix_completion_holds_pending_and_refuses_a_second_entry() {
    for ordinal in [0, 7] {
        for before in [93, 94] {
            // Independent protocol fixture; no prior readback is fabricated.
            let mut state = C1RetainedState::new();
            state.branch_ordinal = ordinal;
            let mut permit = state.begin_suffix(ordinal, before).unwrap();
            assert_eq!(permit.state.phase, Phase::Executing);
            assert_eq!(permit.state.first_fault, None);
            permit.check_entry(before).unwrap();
            permit.complete(before + 1).unwrap();
            assert_eq!(state.control_snapshot(), C1RetainedControlSnapshot {
                phase: C1RetainedControlPhase::PendingReadback, first_fault: None, branch_ordinal: ordinal,
            });
            assert!(matches!(state.begin_suffix(ordinal, before + 1), Err(C1RetainedError::Phase)));
            blocked(&mut state, C1RetainedError::Phase);
            assert_eq!(state.branch_ordinal, ordinal);
        }
    }
}

#[test]
fn suffix_begin_rejects_wrong_ordinal_range_cycle_and_phase() {
    for expected in [1, 8, usize::MAX] {
        let mut state = C1RetainedState::new();
        assert!(matches!(state.begin_suffix(expected, 93),
            Err(C1RetainedError::ReplayOrdinalMismatch)));
        blocked(&mut state, C1RetainedError::ReplayOrdinalMismatch);
    }
    for cycle in [0, 92, 95, usize::MAX] {
        let mut state = C1RetainedState::new();
        assert!(matches!(state.begin_suffix(0, cycle),
            Err(C1RetainedError::SuffixCycleMismatch)));
        blocked(&mut state, C1RetainedError::SuffixCycleMismatch);
    }
    for phase in [Phase::Preparing, Phase::Prepared, Phase::Committing, Phase::Committed, Phase::PendingReadback, Phase::Poisoned] {
        let mut state = C1RetainedState { phase, first_fault: None, branch_ordinal: 0 };
        assert!(matches!(state.begin_suffix(0, 93), Err(C1RetainedError::Phase)));
        blocked(&mut state, C1RetainedError::Phase);
    }
}

#[test]
fn suffix_entry_is_once_only_and_requires_the_exact_before_cycle() {
    for duplicate in [false, true] {
        let mut state = C1RetainedState::new();
        let mut permit = state.begin_suffix(0, 93).unwrap();
        let fault = if duplicate {
            permit.check_entry(93).unwrap();
            assert!(permit.entered);
            C1RetainedError::SuffixEntryOrder
        } else { C1RetainedError::SuffixCycleMismatch };
        assert_eq!(permit.check_entry(if duplicate { 93 } else { 94 }), Err(fault));
        assert_eq!(permit.entered, duplicate);
        assert_eq!(permit.complete(94), Err(fault));
        blocked(&mut state, fault);
    }
}

#[test]
fn suffix_completion_requires_entry_and_the_exact_after_cycle() {
    for entered in [false, true] {
        for after in [93, 94, 95, usize::MAX] {
            if entered && after == 94 { continue; }
            let mut state = C1RetainedState::new();
            let mut permit = state.begin_suffix(0, 93).unwrap();
            if entered { permit.check_entry(93).unwrap(); }
            let fault = if entered { C1RetainedError::SuffixCycleMismatch }
                else { C1RetainedError::SuffixEntryOrder };
            assert_eq!(permit.complete(after), Err(fault));
            blocked(&mut state, fault);
        }
    }
}

#[test]
fn dropping_an_unentered_or_entered_suffix_keeps_the_common_gate_terminal() {
    for entered in [false, true] {
        let mut state = C1RetainedState::new();
        let mut permit = state.begin_suffix(0, 93).unwrap();
        if entered { permit.check_entry(93).unwrap(); }
        drop(permit);
        blocked(&mut state, C1RetainedError::InterruptedSuffix);
    }
}

#[test]
fn suffix_unwind_retains_the_original_panic_payload_and_latches_interruption() {
    let mut state = C1RetainedState::new();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut permit = state.begin_suffix(0, 93).unwrap();
        permit.check_entry(93).unwrap();
        std::panic::panic_any(0xC193_u32);
    })).unwrap_err();
    assert_eq!(panic.downcast_ref::<u32>(), Some(&0xC193_u32));
    blocked(&mut state, C1RetainedError::InterruptedSuffix);
}

#[test]
fn forgotten_suffix_keeps_raw_executing_none_and_is_diagnosed_on_next_entry() {
    let mut state = C1RetainedState::new();
    std::mem::forget(state.begin_suffix(0, 93).unwrap());
    let raw = C1RetainedControlSnapshot {
        phase: C1RetainedControlPhase::Executing, first_fault: None, branch_ordinal: 0,
    };
    assert_eq!(state.control_snapshot(), raw);
    assert_eq!(state.first_fault(), Some(C1RetainedError::InterruptedSuffix));
    assert_eq!(state.control_snapshot(), raw);
    assert!(matches!(state.begin_suffix(0, 93), Err(C1RetainedError::InterruptedSuffix)));
    blocked(&mut state, C1RetainedError::InterruptedSuffix);
}

#[test]
fn suffix_preserves_prior_stored_fault_during_begin_entry_completion_and_drop() {
    let first = C1RetainedError::MissingDeepThinking;
    let mut state = C1RetainedState { phase: Phase::Ready, first_fault: Some(first), branch_ordinal: 0 };
    assert!(matches!(state.begin_suffix(0, 93), Err(found) if found == first));
    blocked(&mut state, first);
    let mut state = C1RetainedState::new();
    let mut permit = state.begin_suffix(0, 93).unwrap();
    permit.state.first_fault = Some(first);
    assert_eq!(permit.check_entry(93), Err(first));
    assert!(!permit.entered);
    assert_eq!(permit.complete(94), Err(first));
    blocked(&mut state, first);
}

#[test]
fn active_suffix_snapshot_is_raw_and_does_not_mistake_the_live_guard_for_a_loss() {
    let mut state = C1RetainedState::new();
    let mut permit = state.begin_suffix(0, 93).unwrap();
    let raw = C1RetainedControlSnapshot {
        phase: C1RetainedControlPhase::Executing, first_fault: None, branch_ordinal: 0,
    };
    assert_eq!(permit.state.control_snapshot(), raw);
    permit.check_entry(93).unwrap();
    assert_eq!(permit.state.control_snapshot(), raw);
    permit.complete(94).unwrap();
    assert_eq!(state.phase, Phase::PendingReadback);
    assert_eq!(state.first_fault, None);
    assert_eq!(state.branch_ordinal, 0);
}
