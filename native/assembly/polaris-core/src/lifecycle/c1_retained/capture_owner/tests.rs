//! Source definitions only until separately authorized compilation/execution.
//! Uses the same private enter_capture called by C1C93Owner::capture, no Organism.
//! These cases do not test the durable controller/restart or native checkpoint.
use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Default)]
struct Probe { capture_calls: usize, sealed: bool, value: u64 }

fn late_error(probe: &mut Probe) -> Result<(), C1RetainedError> {
    probe.capture_calls += 1;
    probe.sealed = true;
    probe.value = 17;
    Err(C1RetainedError::ActionSessionPresent)
}

#[test]
fn late_error_preserves_probe_and_first_fault_without_reentry() {
    let mut probe = Probe::default();
    let mut state = CaptureState::new();
    let first = C1CaptureOwnerFault::Capture(C1RetainedError::ActionSessionPresent);
    assert_eq!(enter_capture(&mut probe, &mut state, late_error), Err(first));
    assert_eq!(state.snapshot(), C1CaptureOwnerSnapshot {
        phase: C1CapturePhase::Closed, capture_entries: 1, first_fault: Some(first),
    });
    assert!(probe.sealed);
    assert_eq!((probe.capture_calls, probe.value), (1, 17));
    assert_eq!(enter_capture(&mut probe, &mut state, late_error), Err(first));
    assert_eq!((probe.capture_calls, probe.value), (1, 17));
    assert_eq!(state.first_fault, Some(first));
}

#[test]
fn successful_borrow_does_not_reopen_capture_when_released() {
    let mut probe = Probe::default();
    let mut state = CaptureState::new();
    {
        let borrowed = enter_capture(&mut probe, &mut state, |live| {
            live.capture_calls += 1;
            Ok(&mut live.value)
        }).unwrap();
        *borrowed = 23;
    }
    assert_eq!(state.phase, C1CapturePhase::Retained);
    assert_eq!(state.capture_entries, 1);
    assert_eq!(enter_capture(&mut probe, &mut state, late_error),
        Err(C1CaptureOwnerFault::AlreadyEntered));
    assert_eq!((probe.capture_calls, probe.value), (1, 23));
}

#[test]
fn unwind_closes_capture_without_reversing_probe_mutation() {
    let mut probe = Probe::default();
    let mut state = CaptureState::new();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _: Result<(), C1CaptureOwnerFault> = enter_capture(&mut probe, &mut state, |live| {
            live.capture_calls += 1;
            live.sealed = true;
            live.value = 31;
            panic!("FIXTURE late capture unwind");
        });
    }));
    assert!(panic.is_err());
    assert_eq!(state.phase, C1CapturePhase::Closed);
    assert_eq!(state.first_fault, Some(C1CaptureOwnerFault::InterruptedCapture));
    assert_eq!(enter_capture(&mut probe, &mut state, late_error),
        Err(C1CaptureOwnerFault::InterruptedCapture));
    assert!(probe.sealed);
    assert_eq!((probe.capture_calls, probe.value), (1, 31));
}

#[test]
fn raw_probe_detects_an_intentional_gate_bypass() {
    let mut probe = Probe::default();
    let mut state = CaptureState::new();
    let _ = enter_capture(&mut probe, &mut state, late_error);
    let _ = enter_capture(&mut probe, &mut state, late_error);
    assert_eq!(probe.capture_calls, 1);
    // Sensitivity control only: bypass the real gate on a nonbiological probe.
    let _ = late_error(&mut probe);
    assert_eq!(probe.capture_calls, 2);
    assert_eq!(state.capture_entries, 1);
    assert_eq!(state.first_fault,
        Some(C1CaptureOwnerFault::Capture(C1RetainedError::ActionSessionPresent)));
}
