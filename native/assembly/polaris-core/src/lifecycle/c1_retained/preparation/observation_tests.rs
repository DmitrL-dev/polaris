//! Prepared common-guard fixtures, NOT_RUN. No Organism, Astro, RNG or native cycle.
//! FrameHarness tests the borrowed-result/control pattern with fixed local bytes;
//! it is not a runtime integration test of RetainedOriginal::current_astro_frame.
use super::*;

fn blocked(state: &mut C1RetainedState, first: C1RetainedError) {
    assert_eq!(state.first_fault(), Some(first));
    assert!(matches!(state.begin_observation(), Err(fault) if fault == first));
    assert!(matches!(state.begin_committed_observation(), Err(fault) if fault == first));
    assert!(matches!(state.begin_rearm(1), Err(fault) if fault == first));
    assert!(matches!(state.begin(), Err(fault) if fault == first));
    assert_eq!(state.phase, Phase::Poisoned);
    assert_eq!(state.first_fault(), Some(first));
}

enum ReadOutcome { Success, Reject, Unwind }
struct FrameHarness {
    state: C1RetainedState,
    bytes: [u8; 4],
    read_calls: usize,
}
impl FrameHarness {
    fn new(phase: Phase) -> Self {
        Self { state: C1RetainedState { phase, first_fault: None, branch_ordinal: 0 },
            bytes: [3, 9, 4, 5], read_calls: 0 }
    }
    fn read(&mut self, outcome: ReadOutcome) -> Result<&[u8], C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        self.read_calls += 1;
        let result = match outcome {
            ReadOutcome::Success => Ok(&self.bytes[..]),
            ReadOutcome::Reject => Err(C1RetainedError::ClockSectionMismatch),
            ReadOutcome::Unwind => panic!("synthetic frame reader interruption"),
        };
        let frame = result.map_err(|fault| observation.reject(fault))?;
        observation.complete()?;
        Ok(frame)
    }
}

#[test]
fn successful_borrowed_frame_returns_exact_prior_phase() {
    for phase in [Phase::Ready, Phase::Committed] {
        let mut harness = FrameHarness::new(phase);
        assert_eq!(harness.read(ReadOutcome::Success).unwrap(), &[3, 9, 4, 5]);
        assert_eq!(harness.state.phase, phase);
        assert_eq!(harness.state.first_fault(), None);
        assert_eq!(harness.read_calls, 1);
        assert_eq!(harness.read(ReadOutcome::Success).unwrap(), &[3, 9, 4, 5]);
        assert_eq!(harness.state.phase, phase);
        assert_eq!(harness.state.first_fault(), None);
        assert_eq!(harness.read_calls, 2);
    }
}

#[test]
fn rejected_frame_latches_first_fault_before_any_second_read() {
    let mut harness = FrameHarness::new(Phase::Ready);
    assert!(matches!(harness.read(ReadOutcome::Reject), Err(C1RetainedError::ClockSectionMismatch)));
    assert!(matches!(harness.read(ReadOutcome::Success), Err(C1RetainedError::ClockSectionMismatch)));
    assert_eq!(harness.read_calls, 1);
    assert_eq!(harness.bytes, [3, 9, 4, 5]);
    blocked(&mut harness.state, C1RetainedError::ClockSectionMismatch);
}

#[test]
fn unwinding_frame_reader_closes_owner_and_preserves_bytes() {
    let mut harness = FrameHarness::new(Phase::Ready);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = harness.read(ReadOutcome::Unwind);
    }));
    assert!(result.is_err());
    assert!(matches!(harness.read(ReadOutcome::Success), Err(C1RetainedError::InterruptedObservation)));
    assert_eq!(harness.read_calls, 1);
    assert_eq!(harness.bytes, [3, 9, 4, 5]);
    blocked(&mut harness.state, C1RetainedError::InterruptedObservation);
}

#[test]
fn abandoned_observation_never_returns_to_ready_or_committed() {
    for phase in [Phase::Ready, Phase::Committed] {
        let mut state = C1RetainedState { phase, first_fault: None, branch_ordinal: 0 };
        drop(state.begin_observation().unwrap());
        blocked(&mut state, C1RetainedError::InterruptedObservation);
    }
}

#[test]
fn forgotten_guard_remains_closed_without_relying_on_drop() {
    for retry_observation_first in [false, true] {
        let mut state = C1RetainedState::new();
        std::mem::forget(state.begin_observation().unwrap());
        assert_eq!(state.phase, Phase::Observing);
        assert_eq!(state.first_fault, None);
        assert_eq!(state.first_fault(), Some(C1RetainedError::InterruptedObservation));
        if retry_observation_first {
            assert!(matches!(state.begin_observation(), Err(C1RetainedError::InterruptedObservation)));
        } else {
            assert!(matches!(state.begin(), Err(C1RetainedError::InterruptedObservation)));
        }
        assert_eq!(state.first_fault, Some(C1RetainedError::InterruptedObservation));
        blocked(&mut state, C1RetainedError::InterruptedObservation);
    }
}

#[test]
fn stored_first_fault_wins_over_phase_and_drop_failures() {
    for phase in [Phase::Ready, Phase::Observing, Phase::Preparing, Phase::Prepared,
        Phase::Committing, Phase::Committed, Phase::Rearming, Phase::Poisoned] {
        let first = C1RetainedError::WrongRestoreCycle;
        let mut state = C1RetainedState { phase, first_fault: Some(first), branch_ordinal: 0 };
        blocked(&mut state, first);
    }
    let mut state = C1RetainedState::new();
    let mut observation = state.begin_observation().unwrap();
    assert_eq!(observation.reject(C1RetainedError::ClockSectionMismatch), C1RetainedError::ClockSectionMismatch);
    assert_eq!(observation.reject(C1RetainedError::WrongRestoreCycle), C1RetainedError::ClockSectionMismatch);
    assert_eq!(observation.complete(), Err(C1RetainedError::ClockSectionMismatch));
    blocked(&mut state, C1RetainedError::ClockSectionMismatch);
}

#[test]
fn observation_cannot_enter_incomplete_restore_or_poisoned_phase() {
    for phase in [Phase::Preparing, Phase::Prepared, Phase::Committing, Phase::Rearming, Phase::Poisoned] {
        let mut harness = FrameHarness::new(phase);
        let expected = if phase == Phase::Rearming { C1RetainedError::InterruptedRearm }
            else { C1RetainedError::Phase };
        assert!(matches!(harness.read(ReadOutcome::Success), Err(fault) if fault == expected));
        assert_eq!(harness.read_calls, 0);
        blocked(&mut harness.state, expected);
    }
}

#[test]
fn successful_observation_does_not_rearm_a_committed_restore() {
    let mut state = C1RetainedState::new();
    let mut preparation = state.begin().unwrap();
    preparation.mark_prepared().unwrap();
    preparation.begin_commit().unwrap();
    preparation.complete_commit().unwrap();
    drop(preparation);
    assert_eq!(state.phase, Phase::Committed);
    state.begin_observation().unwrap().complete().unwrap();
    assert_eq!(state.phase, Phase::Committed);
    assert!(matches!(state.begin(), Err(C1RetainedError::Phase)));
    blocked(&mut state, C1RetainedError::Phase);
}

#[test]
fn corrupted_observation_phase_cannot_be_completed_into_a_success() {
    let mut state = C1RetainedState::new();
    let observation = state.begin_observation().unwrap();
    observation.state.phase = Phase::Ready;
    assert_eq!(observation.complete(), Err(C1RetainedError::Phase));
    blocked(&mut state, C1RetainedError::Phase);
}

// M: common control-state fixtures only; native History/Cell bridge NOT_RUN.
#[test]
fn committed_observation_returns_committed_without_rearming() {
    let mut state = C1RetainedState { phase: Phase::Committed, first_fault: None, branch_ordinal: 0 };
    for _ in 0..2 {
        state.begin_committed_observation().unwrap().complete().unwrap();
        assert_eq!(state.phase, Phase::Committed); assert_eq!(state.first_fault(), None);
    }
    assert!(matches!(state.begin(), Err(C1RetainedError::Phase)));
    blocked(&mut state, C1RetainedError::Phase);
}

#[test]
fn committed_observation_rejects_other_phases_and_preserves_existing_fault() {
    for phase in [Phase::Ready, Phase::Observing, Phase::Preparing, Phase::Prepared,
        Phase::Committing, Phase::Rearming, Phase::Poisoned] {
        let mut state = C1RetainedState { phase, first_fault: None, branch_ordinal: 0 };
        let expected = if phase == Phase::Observing { C1RetainedError::InterruptedObservation }
            else if phase == Phase::Rearming { C1RetainedError::InterruptedRearm }
            else { C1RetainedError::Phase };
        assert!(matches!(state.begin_committed_observation(), Err(fault) if fault == expected));
        blocked(&mut state, expected);
    }
    for phase in [Phase::Committed, Phase::Rearming, Phase::Poisoned] {
        let first = C1RetainedError::ReplayOrdinalMismatch;
        let mut state = C1RetainedState { phase, first_fault: Some(first), branch_ordinal: 0 };
        assert!(matches!(state.begin_committed_observation(), Err(fault) if fault == first));
        blocked(&mut state, first);
    }
}

#[test]
fn committed_observation_rejection_and_abandonment_remain_terminal() {
    for reject in [false, true] {
        let mut state = C1RetainedState { phase: Phase::Committed, first_fault: None, branch_ordinal: 0 };
        let mut observation = state.begin_committed_observation().unwrap();
        let expected = if reject {
            let fault = C1RetainedError::ReplayOrdinalMismatch;
            assert_eq!(observation.reject(fault), fault); fault
        } else { C1RetainedError::InterruptedObservation };
        drop(observation);
        assert!(matches!(state.begin_committed_observation(), Err(fault) if fault == expected));
        blocked(&mut state, expected);
    }
}
