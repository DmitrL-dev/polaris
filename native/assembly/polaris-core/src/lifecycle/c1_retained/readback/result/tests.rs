//! Prepared synthetic output fixtures, NOT_RUN. No Organism, evaluator or cycle.
use super::*;

fn fixture() -> CycleResult {
    CycleResult { cycle: 94, score: -0.1_f32, event_type: "learn".to_string(),
        atp: 1.0, dopamine: 2.0, cortisol: 3.0, prediction_error: 4.0,
        myelin_level: 5.0, is_eureka: false, anti_loop_reset: false }
}

fn frame(source: &CycleResult) -> Vec<u8> {
    let mut bytes = vec![0xa5; raw_bytes(source).unwrap()];
    raw(source, &mut bytes).unwrap();
    bytes
}

#[test]
fn exact_result_wire_preserves_every_field_and_string_byte() {
    let mut source = fixture();
    source.cycle = 0x0102030405060708;
    source.score = f32::from_bits(0x80000000);
    source.event_type = "x\0λ".to_string();
    source.is_eureka = true;
    let bytes = frame(&source);
    let mut expected = b"C1CRR001".to_vec();
    expected.extend_from_slice(&[8, 7, 6, 5, 4, 3, 2, 1]);
    expected.extend_from_slice(&[0, 0, 0, 0x80]);
    expected.extend_from_slice(&[4, 0, 0, 0, 0, 0, 0, 0]);
    expected.extend_from_slice(&(source.event_type.capacity() as u64).to_le_bytes());
    expected.extend_from_slice(&[b'x', 0, 0xce, 0xbb]);
    expected.extend_from_slice(&[0, 0, 0x80, 0x3f, 0, 0, 0, 0x40,
        0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40, 0, 0, 0xa0, 0x40, 1, 0]);
    assert_eq!(bytes.len(), 62);
    assert_eq!(bytes, expected);
}

#[test]
fn all_ten_declared_result_fields_participate() {
    let mut source = fixture();
    for field in 0..10 {
        let before = frame(&source);
        match field {
            0 => source.cycle = 95,
            1 => source.score = 0.25,
            2 => source.event_type.push('\0'),
            3 => source.atp = -1.0,
            4 => source.dopamine = -2.0,
            5 => source.cortisol = -3.0,
            6 => source.prediction_error = -4.0,
            7 => source.myelin_level = -5.0,
            8 => source.is_eureka = true,
            9 => source.anti_loop_reset = true,
            _ => unreachable!(),
        }
        assert_ne!(frame(&source), before, "field {field}");
    }
}

#[test]
fn all_six_floats_keep_signed_zero_nonfinite_and_nan_payload_bits() {
    let mut source = fixture();
    // Offset16 precedes the String; the remaining floats follow its five bytes.
    for bits in [0u32, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00001, 0x7fc00002, 0x3f800001] {
        for (field, offset) in [16usize, 41, 45, 49, 53, 57].into_iter().enumerate() {
            let value = f32::from_bits(bits);
            match field {
                0 => source.score = value,
                1 => source.atp = value,
                2 => source.dopamine = value,
                3 => source.cortisol = value,
                4 => source.prediction_error = value,
                5 => source.myelin_level = value,
                _ => unreachable!(),
            }
            let bytes = frame(&source);
            assert_eq!(&bytes[offset..offset + 4], &bits.to_le_bytes());
        }
    }
}

#[test]
fn string_capacity_is_visible_without_changing_content() {
    let mut source = fixture();
    let before = frame(&source);
    source.event_type.reserve(source.event_type.capacity() + 64);
    let after = frame(&source);
    assert_eq!(source.event_type, "learn");
    assert_eq!(&before[..28], &after[..28]);
    assert_ne!(&before[28..36], &after[28..36]);
    assert_eq!(&before[36..], &after[36..]);
}

#[test]
fn wrong_output_lengths_are_rejected_before_writing() {
    let source = fixture();
    let size = raw_bytes(&source).unwrap();
    for length in [0, size - 1, size + 1] {
        let mut bytes = vec![0xa5; length];
        assert_eq!(raw(&source, &mut bytes), Err(C1RouteFrameFault::OutputLength));
        assert!(bytes.iter().all(|&byte| byte == 0xa5));
    }
}

#[test]
fn repeated_reads_keep_actual_score_source_string_and_output_storage() {
    let mut source = fixture();
    // Synthetic outcomes only: no claim of executing native reward coupling.
    for score in [-0.6_f32, -0.1_f32, 0.25_f32] {
        source.score = score;
        let expected = frame(&source);
        let native_string = (source.event_type.as_ptr(), source.event_type.len(), source.event_type.capacity());
        let mut bytes = vec![0xa5; raw_bytes(&source).unwrap()];
        let output_storage = (bytes.as_ptr(), bytes.len(), bytes.capacity());
        for _ in 0..2 {
            raw(&source, &mut bytes).unwrap();
            assert_eq!(bytes, expected);
            assert_eq!(&bytes[16..20], &score.to_bits().to_le_bytes());
            assert_eq!(source.score.to_bits(), score.to_bits());
            assert_eq!(source.event_type, "learn");
            assert_eq!((source.event_type.as_ptr(), source.event_type.len(), source.event_type.capacity()), native_string);
            assert_eq!((bytes.as_ptr(), bytes.len(), bytes.capacity()), output_storage);
        }
    }
}
