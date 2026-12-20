//! Prepared common-guard fixtures, NOT_RUN. No Organism, RNG or run_cycle.
//! Local marks model successful private calls; they do not execute History,
//! Cell or Astro and do not establish Retained/native integration or sham.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

const LEAVES: [C1RearmLeaf; 3] = [C1RearmLeaf::History, C1RearmLeaf::Cell, C1RearmLeaf::Astro];

fn commit(state: &mut C1RetainedState) {
    let mut preparation = state.begin().unwrap();
    preparation.mark_prepared().unwrap();
    preparation.begin_commit().unwrap();
    preparation.complete_commit().unwrap();
}
fn committed() -> C1RetainedState {
    let mut state = C1RetainedState::new(); commit(&mut state); state
}
fn blocked(state: &mut C1RetainedState, first: C1RetainedError, ordinal: usize) {
    assert_eq!(state.first_fault(), Some(first));
    assert!(matches!(state.begin_observation(), Err(fault) if fault == first));
    assert!(matches!(state.begin_committed_observation(), Err(fault) if fault == first));
    assert!(matches!(state.begin(), Err(fault) if fault == first));
    assert!(matches!(state.begin_rearm(1), Err(fault) if fault == first));
    assert_eq!(state.phase, Phase::Poisoned);
    assert_eq!(state.first_fault(), Some(first));
    assert_eq!(state.branch_ordinal, ordinal);
}

#[test]
fn seven_rearms_publish_ordinal_only_after_three_ordered_success_marks() {
    let mut state = C1RetainedState::new();
    assert_eq!(state.branch_ordinal, 0);
    for next in 1..8 {
        commit(&mut state);
        let mut rearm = state.begin_rearm(next).unwrap();
        assert_eq!(rearm.next_ordinal(), next);
        for leaf in LEAVES {
            assert_eq!(rearm.state.phase, Phase::Rearming);
            assert_eq!(rearm.state.branch_ordinal, next - 1);
            assert_eq!(rearm.state.first_fault, None);
            rearm.mark_ready(leaf).unwrap();
        }
        assert_eq!(rearm.state.phase, Phase::Rearming);
        assert_eq!(rearm.state.branch_ordinal, next - 1);
        rearm.complete().unwrap();
        assert_eq!(state.phase, Phase::Ready);
        assert_eq!(state.branch_ordinal, next);
        assert_eq!(state.first_fault(), None);
        let observation = state.begin_observation().unwrap();
        assert_eq!(observation.branch_ordinal(), next);
        observation.complete().unwrap();
    }
}

#[test]
fn repeated_skipped_overflow_and_ninth_ordinals_are_terminal_before_marks() {
    for (retired, next) in [(0, 0), (0, 2), (0, usize::MAX), (7, 8), (usize::MAX, 0)] {
        let mut state = committed(); state.branch_ordinal = retired;
        assert!(matches!(state.begin_rearm(next), Err(C1RetainedError::ReplayOrdinalMismatch)));
        blocked(&mut state, C1RetainedError::ReplayOrdinalMismatch, retired);
    }
}

#[test]
fn rearm_requires_committed_and_existing_first_fault_wins_in_every_phase() {
    let phases = [Phase::Ready, Phase::Observing, Phase::Preparing, Phase::Prepared,
        Phase::Committing, Phase::Committed, Phase::Rearming, Phase::Poisoned];
    for phase in phases {
        if phase != Phase::Committed {
            let mut state = C1RetainedState { phase, first_fault: None, branch_ordinal: 0 };
            let expected = match phase {
                Phase::Observing => C1RetainedError::InterruptedObservation,
                Phase::Rearming => C1RetainedError::InterruptedRearm,
                _ => C1RetainedError::Phase,
            };
            assert!(matches!(state.begin_rearm(1), Err(fault) if fault == expected));
            blocked(&mut state, expected, 0);
        }
        let first = C1RetainedError::ClockSectionMismatch;
        let mut state = C1RetainedState { phase, first_fault: Some(first), branch_ordinal: 4 };
        assert!(matches!(state.begin_rearm(99), Err(fault) if fault == first));
        blocked(&mut state, first, 4);
    }
}

#[test]
fn missing_duplicate_reordered_and_extra_marks_cannot_complete_rearm() {
    use C1RearmLeaf::{Astro, Cell, History};
    let cases: &[&[C1RearmLeaf]] = &[&[], &[History], &[History, Cell], &[Cell],
        &[History, History], &[History, Astro], &[History, Cell, Astro, Astro]];
    for sequence in cases {
        let mut state = committed();
        let mut rearm = state.begin_rearm(1).unwrap();
        for leaf in *sequence {
            if rearm.mark_ready(*leaf).is_err() { break; }
        }
        assert_eq!(rearm.complete(), Err(C1RetainedError::Phase));
        blocked(&mut state, C1RetainedError::Phase, 0);
    }
}

#[test]
fn late_failure_keeps_common_gate_closed_without_undoing_prior_local_success() {
    for prefix in 0..=3 {
        let mut state = committed();
        let mut already_ready = [false; 3];
        let mut rearm = state.begin_rearm(1).unwrap();
        for index in 0..prefix {
            already_ready[index] = true;
            rearm.mark_ready(LEAVES[index]).unwrap();
        }
        let first = C1RetainedError::ClockSectionMismatch;
        assert_eq!(rearm.reject(first), first);
        assert_eq!(rearm.reject(C1RetainedError::MissingDeepThinking), first);
        assert_eq!(rearm.mark_ready(C1RearmLeaf::Astro), Err(first));
        assert_eq!(rearm.complete(), Err(first));
        let expected: [bool; 3] = std::array::from_fn(|index| index < prefix);
        assert_eq!(already_ready, expected);
        blocked(&mut state, first, 0);
    }
}

#[test]
fn drop_and_unwind_after_each_prefix_preserve_closed_gate_and_prior_ordinal() {
    for prefix in 0..=3 {
        for unwind in [false, true] {
            let mut state = committed();
            let mut completed_local = 0;
            let result = catch_unwind(AssertUnwindSafe(|| {
                let mut rearm = state.begin_rearm(1).unwrap();
                for leaf in &LEAVES[..prefix] {
                    completed_local += 1;
                    rearm.mark_ready(*leaf).unwrap();
                }
                if unwind { panic!("synthetic interrupted addressed rearm"); }
                drop(rearm);
            }));
            assert_eq!(result.is_err(), unwind);
            assert_eq!(completed_local, prefix);
            blocked(&mut state, C1RetainedError::InterruptedRearm, 0);
        }
    }
}

#[test]
fn forgotten_rearm_is_detected_without_drop_on_every_common_entry() {
    for entry in 0..4 {
        let mut state = committed();
        let mut rearm = state.begin_rearm(1).unwrap();
        rearm.mark_ready(C1RearmLeaf::History).unwrap();
        std::mem::forget(rearm);
        assert_eq!(state.phase, Phase::Rearming);
        assert_eq!(state.first_fault, None);
        assert_eq!(state.first_fault(), Some(C1RetainedError::InterruptedRearm));
        match entry {
            0 => assert!(matches!(state.begin(), Err(C1RetainedError::InterruptedRearm))),
            1 => assert!(matches!(state.begin_observation(), Err(C1RetainedError::InterruptedRearm))),
            2 => assert!(matches!(state.begin_committed_observation(), Err(C1RetainedError::InterruptedRearm))),
            _ => assert!(matches!(state.begin_rearm(1), Err(C1RetainedError::InterruptedRearm))),
        }
        blocked(&mut state, C1RetainedError::InterruptedRearm, 0);
    }
}

#[test]
fn changed_phase_ordinal_or_out_of_range_progress_is_not_repaired_by_completion() {
    for defect in 0..4 {
        let mut state = committed();
        let mut rearm = state.begin_rearm(1).unwrap();
        for leaf in LEAVES { rearm.mark_ready(leaf).unwrap(); }
        match defect {
            0 => rearm.state.phase = Phase::Ready,
            1 => rearm.state.branch_ordinal = 6,
            2 => rearm.next = 7,
            _ => rearm.completed_leaves = 4,
        }
        let expected = if defect == 1 || defect == 2 { C1RetainedError::ReplayOrdinalMismatch }
            else { C1RetainedError::Phase };
        assert_eq!(rearm.complete(), Err(expected));
        blocked(&mut state, expected, if defect == 1 { 6 } else { 0 });
    }
}

#[test]
fn diagnostics_preserve_ordinal_and_do_not_substitute_for_the_next_commit() {
    let mut state = committed();
    let observation = state.begin_committed_observation().unwrap();
    assert_eq!(observation.branch_ordinal(), 0);
    observation.complete().unwrap();
    let mut rearm = state.begin_rearm(1).unwrap();
    for leaf in LEAVES { rearm.mark_ready(leaf).unwrap(); }
    rearm.complete().unwrap();
    for _ in 0..2 {
        let observation = state.begin_observation().unwrap();
        assert_eq!(observation.branch_ordinal(), 1);
        observation.complete().unwrap();
        assert_eq!(state.phase, Phase::Ready);
    }
    assert!(matches!(state.begin_rearm(2), Err(C1RetainedError::Phase)));
    blocked(&mut state, C1RetainedError::Phase, 1);
}
