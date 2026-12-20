//! Prepared guard fixtures only. They do not construct or run an Organism and
//! do not validate the integration, checkpoint, full commit or native sham.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[test]
fn section_failure_is_sticky_and_retry_preserves_the_first_fault() {
    let mut state = C1RetainedState::new();
    {
        let mut guard = state.begin().unwrap();
        assert_eq!(guard.reject(C1RetainedError::ClockSectionMismatch), C1RetainedError::ClockSectionMismatch);
        assert_eq!(guard.reject(C1RetainedError::MissingField), C1RetainedError::ClockSectionMismatch);
    }
    assert_eq!(state.first_fault(), Some(C1RetainedError::ClockSectionMismatch));
    assert!(matches!(state.begin(), Err(C1RetainedError::ClockSectionMismatch)));
}

#[test]
fn unwinding_during_preparation_records_abandonment() {
    let mut state = C1RetainedState::new();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _guard = state.begin().unwrap();
        panic!("prepared fixture: interrupted before binding");
    }));
    assert!(result.is_err());
    assert_eq!(state.first_fault(), Some(C1RetainedError::AbandonedPrepare));
    assert!(matches!(state.begin(), Err(C1RetainedError::AbandonedPrepare)));
}

#[test]
fn dropping_a_prepared_binding_forbids_another_preparation() {
    let mut state = C1RetainedState::new();
    let mut guard = state.begin().unwrap();
    guard.mark_prepared().unwrap();
    drop(guard);
    assert_eq!(state.first_fault(), Some(C1RetainedError::AbandonedBinding));
    assert!(matches!(state.begin(), Err(C1RetainedError::AbandonedBinding)));
}

#[test]
fn interrupted_commit_does_not_pretend_to_rollback_a_completed_write() {
    let mut state = C1RetainedState::new();
    let mut already_written = 0;
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = state.begin().unwrap();
        guard.mark_prepared().unwrap();
        guard.begin_commit().unwrap();
        already_written = 1;
        panic!("prepared fixture: interrupted after a write");
    }));
    assert!(result.is_err());
    assert_eq!(already_written, 1);
    assert_eq!(state.first_fault(), Some(C1RetainedError::InterruptedCommit));
    assert!(matches!(state.begin(), Err(C1RetainedError::InterruptedCommit)));
}

#[test]
fn successful_local_commit_does_not_rearm_the_owner() {
    let mut state = C1RetainedState::new();
    {
        let mut guard = state.begin().unwrap();
        guard.mark_prepared().unwrap();
        guard.begin_commit().unwrap();
        guard.complete_commit().unwrap();
    }
    assert_eq!(state.phase, Phase::Committed);
    assert_eq!(state.first_fault(), None);
    assert!(matches!(state.begin(), Err(C1RetainedError::Phase)));
}

#[test]
fn forgetting_the_binding_still_cannot_rearm_the_owner() {
    let mut state = C1RetainedState::new();
    let mut guard = state.begin().unwrap();
    guard.mark_prepared().unwrap();
    std::mem::forget(guard);
    assert!(matches!(state.begin(), Err(C1RetainedError::Phase)));
    assert_eq!(state.first_fault(), Some(C1RetainedError::Phase));
}

#[test]
fn commit_cannot_begin_before_all_addressed_bindings_exist() {
    let mut state = C1RetainedState::new();
    {
        let mut guard = state.begin().unwrap();
        assert_eq!(guard.begin_commit(), Err(C1RetainedError::Phase));
        assert_eq!(guard.mark_prepared(), Err(C1RetainedError::Phase));
    }
    assert_eq!(state.first_fault(), Some(C1RetainedError::Phase));
}
