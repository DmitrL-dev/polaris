//! Prepared synthetic route states, NOT_RUN. No NCA/Organism/draw execution.
use super::*;

fn fixture() -> C1PrimaryForward {
    C1PrimaryForward::new(94, FieldPerceptShape { height: 1, width: 2, state_channels: 3 }, 4096).unwrap()
}
fn record(cell: u64) -> FireRecord {
    FireRecord { address: FireAddress::new(94, 0, 0, 0, cell, 2).unwrap(),
        word: 0x80000000, float_bits: 0x7fc00001 }
}
fn frame(source: &C1PrimaryForward) -> Vec<u8> {
    let mut out = vec![0xa5; source.raw_readback_bytes().unwrap()];
    source.raw_readback(&mut out).unwrap(); out
}
fn config() -> FieldForwardConfig {
    FieldForwardConfig { effective_settle_steps: 1, effective_input_gain_bits: 0, effective_microcycles: 1 }
}

#[test]
fn original_ten_primary_fields_participate_without_normalization() {
    let mut source = fixture();
    for field in 0..10 {
        let before = frame(&source);
        match field {
            0 => source.cycle = 95,
            1 => source.frozen_shape.height += 1,
            2 => source.trace_budget_bytes += 1,
            3 => source.phase = Phase::CycleAdmitted,
            4 => source.config = Some(config()),
            5 => source.segments += 1,
            6 => source.per_segment += 1,
            7 => source.calls += 1,
            8 => source.next_call += 1,
            9 => source.records.push(record(0)),
            _ => unreachable!(),
        }
        assert_ne!(frame(&source), before, "field {field}");
    }
}

#[test]
fn nested_values_record_capacity_and_raw_float_payloads_are_visible() {
    let mut source = fixture(); source.config = Some(config()); source.records.push(record(0));
    for field in 0..13 {
        let before = frame(&source);
        match field {
            0 => source.frozen_shape.width += 1,
            1 => source.frozen_shape.state_channels += 1,
            2 => source.config.as_mut().unwrap().effective_settle_steps += 1,
            3 => source.config.as_mut().unwrap().effective_input_gain_bits = 0x7fc00001,
            4 => source.config.as_mut().unwrap().effective_microcycles += 1,
            5 => source.records[0].address.cycle = 95,
            6 => source.records[0].address.micro += 1,
            7 => source.records[0].address.segment += 1,
            8 => source.records[0].address.settle += 1,
            9 => source.records[0].address.cell = 1,
            10 => source.records[0].word ^= 1,
            11 => source.records[0].float_bits = 0x7fc00002,
            12 => { let cap = source.records.capacity(); source.records.reserve(cap + 8); },
            _ => unreachable!(),
        }
        assert_ne!(frame(&source), before, "nested field {field}");
    }
}

#[test]
fn all_primary_phases_and_config_absence_are_exported_literally() {
    let mut source = fixture();
    for (code, phase) in [Phase::Fresh, Phase::CycleAdmitted, Phase::Armed,
        Phase::Running, Phase::Poisoned, Phase::Finished].into_iter().enumerate()
    {
        source.phase = phase; let bytes = frame(&source);
        assert_eq!(&bytes[..8], b"C1PRR002");
        assert_eq!(bytes.last(), Some(&0));
        assert_eq!(bytes.len(), 99); assert_eq!(bytes[48], code as u8); assert_eq!(bytes[49], 0);
    }
    source.config = Some(config());
    let bytes = frame(&source); assert_eq!(bytes.len(), 119); assert_eq!(bytes[49], 1);
    assert_eq!(&bytes[..8], b"C1PRR002");
    assert_eq!(bytes.last(), Some(&0));
}

#[test]
fn raw_records_keep_native_wire_words_and_original_order() {
    let mut source = fixture(); source.config = Some(config());
    source.records.extend([record(0), record(1)]);
    let before = frame(&source);
    assert_eq!(before.len(), 118 + 2 * 36 + 1);
    assert_eq!(&before[..8], b"C1PRR002");
    assert_eq!(before.last(), Some(&0));
    assert_eq!(&before[118..154], &source.records[0].encode());
    assert_eq!(&before[154..190], &source.records[1].encode());
    source.records.swap(0, 1);
    let after = frame(&source);
    assert_eq!(&before[..118], &after[..118]);
    assert_eq!(&after[118..154], &before[154..190]);
    assert_eq!(&after[154..190], &before[118..154]);
}

#[test]
fn mismatched_output_buffers_are_untouched() {
    let source = fixture(); let size = source.raw_readback_bytes().unwrap();
    for length in [0, size - 1, size + 1] {
        let mut out = vec![0xa5; length];
        assert_eq!(source.raw_readback(&mut out), Err(C1RouteFrameFault::OutputLength));
        assert!(out.iter().all(|&x| x == 0xa5));
    }
}

#[test]
fn completion_checks_leave_raw_state_unchanged_on_success_and_failure() {
    let mut source = fixture();
    let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Err(C1PrimaryReadbackFault::Phase));
    assert_eq!(frame(&source), before);
    // Synthetic state only, not a completed native forward.
    source.phase = Phase::Finished;
    assert_eq!(source.validate_readback_cycle(94), Err(C1PrimaryReadbackFault::Config));
    source.config = Some(config()); source.calls = 1;
    assert_eq!(source.validate_readback_cycle(94), Err(C1PrimaryReadbackFault::Consumption));
    source.next_call = 1; source.records.push(record(0));
    source.trace_budget_bytes = source.records.capacity() * std::mem::size_of::<FireRecord>();
    let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Ok(()));
    assert_eq!(source.validate_readback_cycle(95), Err(C1PrimaryReadbackFault::Cycle));
    assert_eq!(frame(&source), before);
    source.trace_budget_bytes -= 1; let before = frame(&source);
    assert_eq!(source.validate_readback_cycle(94), Err(C1PrimaryReadbackFault::TraceBudget));
    assert_eq!(frame(&source), before);
}


#[test]
fn registered_secondary_option_is_appended_and_incomplete_routes_are_refused() {
    // Synthetic raw-state fixture only: no NCA, draw, lifecycle or completion run.
    let none = fixture();
    let shape = FieldPerceptShape { height: 1, width: 2, state_channels: 3 };
    let mut registered = C1PrimaryForward::new_registered(94, shape, 4096, 4096).unwrap();
    let none_bytes = frame(&none);
    let some_bytes = frame(&registered);
    let option_offset = none_bytes.len() - 1;
    assert_eq!(&none_bytes[..8], b"C1PRR002");
    assert_eq!(&some_bytes[..option_offset], &none_bytes[..option_offset]);
    assert_eq!(none_bytes[option_offset], 0);
    assert_eq!(some_bytes[option_offset], 1);
    assert_eq!(&some_bytes[option_offset + 1..option_offset + 9], b"C1SCR001");
    assert!(some_bytes.len() > none_bytes.len() + 8);
    assert_eq!(registered.validate_registered_readback_cycle(94), Err(C1PrimaryReadbackFault::Phase));
    assert_eq!(frame(&registered), some_bytes);

    // Test-only primary completion state; secondary remains fresh/incomplete.
    registered.phase = Phase::Finished;
    registered.config = Some(config());
    registered.calls = 1;
    registered.next_call = 1;
    registered.records.push(record(0));
    assert_eq!(registered.validate_readback_cycle(94), Ok(()));
    let incomplete = frame(&registered);
    assert_eq!(registered.validate_registered_readback_cycle(94), Err(C1PrimaryReadbackFault::Secondary));
    assert_eq!(frame(&registered), incomplete);
}

#[test]
fn actual_admission_rejects_missing_secondary_before_forward() {
    let mut source = fixture();
    assert_eq!(source.admit_registered_cycle(94, source.frozen_shape),
        Err(super::super::C1NativeError::MissingSecondary));
    assert_eq!(source.phase, Phase::Poisoned); assert!(source.records.is_empty());
    assert!(source.config.is_none()); assert_eq!(source.calls, 0);
}
