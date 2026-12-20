//! Prepared synthetic journal fixtures, NOT_RUN; no memory manager or native cycle.
use super::*;
fn fixture() -> C1AttractorJournal {
    C1AttractorJournal::new(94, std::mem::size_of::<C1AttractorJournal>(), super::super::WIRE_CAPACITY).unwrap()
}
fn frame(source: &C1AttractorJournal) -> Vec<u8> {
    let mut out = vec![0xa5; source.raw_readback_bytes().unwrap()];
    source.raw_readback(&mut out).unwrap(); out
}

#[test]
fn every_declared_attractor_journal_field_is_exported() {
    let mut source = fixture();
    for field in 0..8 {
        let before = frame(&source);
        match field {
            0 => source.bytes[super::super::WIRE_CAPACITY - 1] = 0xa5,
            1 => source.wire_limit -= 1,
            2 => source.used += 1,
            3 => source.cycle = 95,
            4 => source.events += 1,
            5 => source.phase_events += 1,
            6 => source.phase = Phase::Admitted,
            7 => source.first_fault = Some(C1AttractorFault::Phase),
            _ => unreachable!(),
        }
        assert_ne!(frame(&source), before, "field {field}");
    }
}

#[test]
fn unused_attractor_buffer_suffix_survives_raw_export() {
    let mut source = fixture(); source.admit_cycle(94, 17).unwrap(); source.phase = Phase::Complete;
    let prefix = source.encoded().unwrap().to_vec(); let before = frame(&source);
    source.bytes[super::super::WIRE_CAPACITY - 1] = 0xa5;
    assert_eq!(source.encoded().unwrap(), prefix.as_slice());
    let after = frame(&source); assert_eq!(after.len(), 4143); assert_ne!(before, after);
    assert_eq!(after[16 + super::super::WIRE_CAPACITY - 1], 0xa5);
}

#[test]
fn raw_attractor_phases_and_faults_are_not_normalized() {
    let mut source = fixture();
    for (code, phase) in [Phase::Fresh, Phase::Admitted, Phase::InPresent,
        Phase::PresentDone, Phase::Complete, Phase::Poisoned].into_iter().enumerate()
    { source.phase = phase; assert_eq!(frame(&source)[4141], code as u8); }
    for (code, fault) in [C1AttractorFault::Cycle, C1AttractorFault::MemoryGrant,
        C1AttractorFault::WireLimit, C1AttractorFault::Phase, C1AttractorFault::AttractorCapacity,
        C1AttractorFault::AttractorCount, C1AttractorFault::NameBytes, C1AttractorFault::EventCount,
        C1AttractorFault::IntegerOverflow, C1AttractorFault::WireBudget].into_iter().enumerate()
    {
        source.first_fault = Some(fault); let bytes = frame(&source);
        assert_eq!(bytes.len(), 4144); assert_eq!(bytes[4142], 1); assert_eq!(bytes[4143], code as u8);
    }
}

#[test]
fn attractor_completion_refusals_do_not_rewrite_phase_or_first_fault() {
    let mut source = fixture(); let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Err(C1AttractorFault::Phase));
    assert_eq!(frame(&source), before);
    source.admit_cycle(94, 17).unwrap(); source.phase = Phase::Complete;
    let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Ok(()));
    assert_eq!(source.validate_readback_cycle(95), Err(C1AttractorFault::Cycle));
    assert_eq!(frame(&source), before);
    source.used = source.wire_limit + 1; let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Err(C1AttractorFault::WireBudget));
    assert_eq!(frame(&source), before);
    source.first_fault = Some(C1AttractorFault::NameBytes); let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(0), Err(C1AttractorFault::NameBytes));
    assert_eq!(frame(&source), before);
}

#[test]
fn attractor_wrong_buffer_is_rejected_without_writing() {
    let source = fixture(); let size = source.raw_readback_bytes().unwrap();
    for length in [0, size - 1, size + 1] {
        let mut out = vec![0xa5; length];
        assert_eq!(source.raw_readback(&mut out), Err(C1RouteFrameFault::OutputLength));
        assert!(out.iter().all(|&x| x == 0xa5));
    }
}
