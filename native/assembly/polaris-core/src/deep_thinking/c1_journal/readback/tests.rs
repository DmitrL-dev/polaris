//! Prepared synthetic journal fixtures, NOT_RUN; no manager or native cycle.
use super::*;
fn fixture() -> C1DeepThinkingJournal {
    C1DeepThinkingJournal::new(94, std::mem::size_of::<C1DeepThinkingJournal>(), super::super::WIRE_CAPACITY).unwrap()
}
fn frame(source: &C1DeepThinkingJournal) -> Vec<u8> {
    let mut out = vec![0xa5; source.raw_readback_bytes().unwrap()];
    source.raw_readback(&mut out).unwrap(); out
}

#[test]
fn every_declared_deep_journal_field_is_exported() {
    let mut source = fixture();
    for field in 0..9 {
        let before = frame(&source);
        match field {
            0 => source.bytes[super::super::WIRE_CAPACITY - 1] = 0xa5,
            1 => source.wire_limit -= 1,
            2 => source.used += 1,
            3 => source.cycle = 95,
            4 => source.events += 1,
            5 => source.opened += 1,
            6 => source.closed += 1,
            7 => source.phase = Phase::Admitted,
            8 => source.first_fault = Some(C1DeepThinkingFault::Phase),
            _ => unreachable!(),
        }
        assert_ne!(frame(&source), before, "field {field}");
    }
}

#[test]
fn unused_inline_suffix_is_visible_when_legacy_event_prefix_is_identical() {
    let mut source = fixture(); source.admit_cycle(94, 17).unwrap(); source.phase = Phase::Complete;
    let prefix = source.encoded().unwrap().to_vec(); let before = frame(&source);
    source.bytes[super::super::WIRE_CAPACITY - 1] = 0xa5;
    assert_eq!(source.encoded().unwrap(), prefix.as_slice());
    let after = frame(&source); assert_eq!(after.len(), 16432); assert_ne!(before, after);
    assert_eq!(after[16 + super::super::WIRE_CAPACITY - 1], 0xa5);
}

#[test]
fn raw_deep_phases_and_all_fault_codes_are_not_cleared() {
    let mut source = fixture();
    for (code, phase) in [Phase::Fresh, Phase::Admitted, Phase::InTransition,
        Phase::TransitionDone, Phase::Complete, Phase::Poisoned].into_iter().enumerate()
    { source.phase = phase; assert_eq!(frame(&source)[16430], code as u8); }
    for (code, fault) in [C1DeepThinkingFault::Cycle, C1DeepThinkingFault::MemoryGrant,
        C1DeepThinkingFault::WireLimit, C1DeepThinkingFault::Phase, C1DeepThinkingFault::ActiveWindows,
        C1DeepThinkingFault::TopicBytes, C1DeepThinkingFault::OpenCount, C1DeepThinkingFault::ClosedCount,
        C1DeepThinkingFault::Reason, C1DeepThinkingFault::IntegerOverflow, C1DeepThinkingFault::WireBudget]
        .into_iter().enumerate()
    {
        source.first_fault = Some(fault); let bytes = frame(&source);
        assert_eq!(bytes.len(), 16433); assert_eq!(bytes[16431], 1); assert_eq!(bytes[16432], code as u8);
    }
}

#[test]
fn deep_completion_refusals_preserve_sticky_fault_and_raw_state() {
    let mut source = fixture(); let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Err(C1DeepThinkingFault::Phase));
    assert_eq!(frame(&source), before);
    source.admit_cycle(94, 17).unwrap(); source.phase = Phase::Complete;
    let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Ok(()));
    assert_eq!(source.validate_readback_cycle(95), Err(C1DeepThinkingFault::Cycle));
    assert_eq!(frame(&source), before);
    source.used = source.wire_limit + 1; let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Err(C1DeepThinkingFault::WireBudget));
    assert_eq!(frame(&source), before);
    source.first_fault = Some(C1DeepThinkingFault::TopicBytes); let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(0), Err(C1DeepThinkingFault::TopicBytes));
    assert_eq!(frame(&source), before);
}

#[test]
fn deep_wrong_buffer_is_rejected_without_writing() {
    let source = fixture(); let size = source.raw_readback_bytes().unwrap();
    for length in [0, size - 1, size + 1] {
        let mut out = vec![0xa5; length];
        assert_eq!(source.raw_readback(&mut out), Err(C1RouteFrameFault::OutputLength));
        assert!(out.iter().all(|&x| x == 0xa5));
    }
}
