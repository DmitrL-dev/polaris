//! Prepared counterexamples only; zero Rust executions in this source stage.
use super::*;
use super::super::{C1FrozenInputFault, C1FrozenInputs, C1TaskInput, ROW_BYTES};
use crate::sensory_cortex::c1_inputs::tests::fixture;
use ndarray::{Array1, ShapeBuilder};

#[test]
fn every_native_cortex_field_participates_in_logical_fingerprint() {
    // Compare successive states of ONE object; independently initialized maps
    // may have different RandomState/iteration order and are not a comparator.
    let mut source = fixture(36);
    for field in 1..=17 {
        let before = fingerprint(&source, MAX_ENCODED_BYTES).unwrap();
        match field {
            1 => source.tokenizer.unk_id += 1,
            2 => source.embedding[[0, 0]] = 1.0,
            3 => source.prediction_head[[0, 0]] = 1.0,
            4 => source.text_buffer.push(8),
            5 => source.position += 1,
            6 => source.d_model += 1,
            7 => source.total_tokens_processed += 1,
            8 => source.correct_predictions += 1,
            9 => source.recent_correct += 1,
            10 => source.recent_total += 1,
            11 => source.corpus_accumulator.push('я'),
            12 => source.prediction_confidence = 0.5,
            13 => source.skip_streak += 1,
            14 => source.max_skip_streak += 1,
            15 => source.last_predicted_id = Some(0),
            16 => source.tokens_skipped += 1,
            17 => source.tokens_propagated += 1,
            _ => unreachable!(),
        }
        assert_ne!(before.digest, fingerprint(&source, MAX_ENCODED_BYTES).unwrap().digest, "field {field}");
    }
}

#[test]
fn repeated_checks_retain_identical_source_and_fingerprint() {
    let source = fixture(36);
    let retained = C1RetainedCortex::capture(&source).unwrap();
    assert!(std::ptr::eq(retained.source(), &source));
    let expected = retained.fingerprint;
    for _ in 0..4 {
        retained.validate().unwrap();
        assert_eq!(retained.fingerprint, expected);
    }
}

#[test]
fn selected_bank_hash_does_not_hide_other_cortex_changes() {
    let mut source = fixture(36);
    let (bank_before, full_before) = {
        let bank = C1FrozenInputs::capture(&source).unwrap();
        (bank.bank_hash(), bank.cortex_hash())
    };
    // Row 0 is outside the fixed six-row input bank.
    source.embedding[[0, 0]] = -0.0;
    let full_after_embedding = {
        let bank = C1FrozenInputs::capture(&source).unwrap();
        assert_eq!(bank_before, bank.bank_hash());
        assert_ne!(full_before, bank.cortex_hash());
        bank.cortex_hash()
    };
    source.prediction_head[[0, 0]] = f32::from_bits(0x7fc00001);
    let bank = C1FrozenInputs::capture(&source).unwrap();
    assert_eq!(bank_before, bank.bank_hash());
    assert_ne!(full_after_embedding, bank.cortex_hash());
    assert!(bank.prepare_input(88, 0).is_ok());
}

#[test]
fn opaque_float_state_preserves_signed_zero_nan_payload_and_infinity() {
    let mut source = fixture(36);
    let values = [0u32, 0x80000000, 0x7fc00001, 0x7fc00002, 0x7f800000, 0xff800000];
    let mut seen = Vec::new();
    for bits in values {
        source.prediction_confidence = f32::from_bits(bits);
        let digest = fingerprint(&source, MAX_ENCODED_BYTES).unwrap().digest;
        assert!(!seen.contains(&digest));
        seen.push(digest);
        assert_eq!(source.prediction_confidence.to_bits(), bits);
    }
}

#[test]
fn shape_and_strides_are_distinguished_even_when_values_are_zero() {
    fn array_hash(source: &Array2<f32>) -> C1Fingerprint {
        let mut out = C1RawHasher::new(1024);
        append_array(source, &mut out).unwrap();
        out.finish()
    }
    let row_major = Array2::<f32>::zeros((2, 3));
    let column_major = Array2::<f32>::zeros((2, 3).f());
    let reshaped = Array2::<f32>::zeros((3, 2));
    assert_eq!(row_major.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
               column_major.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    assert_ne!(row_major.strides(), column_major.strides());
    assert_ne!(array_hash(&row_major), array_hash(&column_major));
    assert_ne!(array_hash(&row_major), array_hash(&reshaped));
}

#[test]
fn exact_stream_ceiling_passes_and_one_byte_less_rejects() {
    let source = fixture(36);
    let expected = fingerprint(&source, MAX_ENCODED_BYTES).unwrap();
    assert_eq!(fingerprint(&source, expected.encoded_bytes).unwrap(), expected);
    assert_eq!(fingerprint(&source, expected.encoded_bytes - 1), Err(C1FingerprintFault::EncodedBytesLimit));
    assert_eq!(fingerprint(&source, 0), Err(C1FingerprintFault::EncodedBytesLimit));
}

#[test]
fn corrupt_full_seal_blocks_exports_preparation_and_functional_view() {
    let source = fixture(36);
    let mut bank = C1FrozenInputs::capture(&source).unwrap();
    bank.cortex.fingerprint.digest[31] ^= 1;
    let mut output = [0xa5; ROW_BYTES];
    let fault = C1FrozenInputFault::CortexFingerprint(C1FingerprintFault::StateChanged);
    assert_eq!(bank.checked_cortex_state(), Err(fault));
    assert_eq!(bank.copy_raw_row(0, &mut output), Err(fault));
    assert!(output.iter().all(|&x| x == 0xa5));
    assert!(matches!(bank.prepare_input(88, 0), Err(e) if e == fault));
    // Test-private fabrication reaches the independently guarded cycle view;
    // production callers have no constructor for arbitrary Array1 input.
    let ticket = C1TaskInput { bank: &bank, input: Array1::zeros(1024),
        class: 0, task_t: 88, before_cycle: 93 };
    assert!(matches!(ticket.checked_before_cycle(93), Err(e) if e == fault));
}

#[test]
fn corrupt_encoded_count_alone_is_a_full_state_failure() {
    let source = fixture(36);
    let mut retained = C1RetainedCortex::capture(&source).unwrap();
    retained.fingerprint.encoded_bytes += 1;
    assert_eq!(retained.validate(), Err(C1FingerprintFault::StateChanged));
}

#[test]
fn final_suffix_readback_rejects_corrupt_cortex_digest_and_encoded_count() {
    let source = fixture(36);
    for change_digest in [true, false] {
        let mut bank = C1FrozenInputs::capture(&source).unwrap();
        if change_digest { bank.cortex.fingerprint.digest[0] ^= 1; }
        else { bank.cortex.fingerprint.encoded_bytes += 1; }
        // Test-private fabrication, no source/organism constructor or cycle.
        let ticket = C1TaskInput { bank: &bank, input: Array1::zeros(1024),
            class: 0, task_t: 89, before_cycle: 94 };
        assert_eq!(ticket.checked_after_cycle(95),
            Err(C1FrozenInputFault::CortexFingerprint(C1FingerprintFault::StateChanged)));
    }
}
