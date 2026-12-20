//! Prepared synthetic fixtures only. No native Cortex/Organism constructor,
//! run_cycle, restore, source birth or scientific branch is executed here.
use super::*;
use ndarray::Array2;
use serde_json::json;

pub(super) fn fixture(vocabulary_rows: usize) -> SensoryCortex {
    let mut vocab: Vec<String> = (0..vocabulary_rows).map(|i| format!("token_{i}")).collect();
    for (id, name) in [(0, "<PAD>"), (1, "<BOS>"), (2, "<EOS>"), (3, "<UNK>"),
                       (33, "x"), (35, "z"), (21, "k"), (31, "v"), (32, "w")] {
        if id < vocab.len() { vocab[id] = name.to_string(); }
    }
    let mapping: serde_json::Map<String, serde_json::Value> = vocab.iter().enumerate()
        .map(|(id, name)| (name.clone(), json!(id))).collect();
    let tokenizer = serde_json::from_value(json!({
        "vocab": vocab, "merges": [], "token_to_id": mapping,
        "pad_id": 0, "bos_id": 1, "eos_id": 2, "unk_id": 3,
    })).unwrap();
    SensoryCortex {
        tokenizer, embedding: Array2::zeros((vocabulary_rows, WIDTH)),
        prediction_head: Array2::zeros((WIDTH, vocabulary_rows)),
        text_buffer: Vec::new(), position: 0, d_model: WIDTH,
        total_tokens_processed: 0, correct_predictions: 0, recent_correct: 0, recent_total: 0,
        corpus_accumulator: String::new(), prediction_confidence: 0.0,
        skip_streak: 0, max_skip_streak: 5, last_predicted_id: None,
        tokens_skipped: 0, tokens_propagated: 0,
    }
}

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn prescribed_mapping_accepts_unk_and_identical_finite_rows() {
    let cortex = fixture(36);
    assert_eq!(cortex.tokenizer.encode("q"), vec![3]);
    assert_eq!(cortex.tokenizer.unk_id, 3);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    for class in 0..CLASSES {
        assert_eq!(bank.row_hash(class).unwrap(), bank.row_hash(0).unwrap());
        let input = bank.prepare_input(88, class).unwrap();
        assert!(input.checked_before_cycle(93).unwrap().iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn combined_sequence_failure_is_not_repaired_by_reselecting_symbols() {
    let mut cortex = fixture(36);
    let mut value = serde_json::to_value(&cortex.tokenizer).unwrap();
    value["merges"] = json!([["q", "x"]]);
    cortex.tokenizer = serde_json::from_value(value).unwrap();
    for class in 0..CLASSES {
        assert_eq!(cortex.tokenizer.encode(SYMBOLS[class]), vec![TOKENS[class]]);
    }
    assert!(matches!(C1FrozenInputs::capture(&cortex), Err(C1FrozenInputFault::Tokenization)));
}

#[test]
fn range_and_shape_failures_precede_native_embedding_fallback() {
    assert!(matches!(C1FrozenInputs::capture(&fixture(35)), Err(C1FrozenInputFault::TokenRange)));
    let mut width = fixture(36);
    width.d_model = 1023;
    assert!(matches!(C1FrozenInputs::capture(&width), Err(C1FrozenInputFault::CortexWidth)));
    let mut columns = fixture(36);
    columns.embedding = Array2::zeros((36, 1023));
    assert!(matches!(C1FrozenInputs::capture(&columns), Err(C1FrozenInputFault::EmbeddingWidth)));
    let mut rows = fixture(36);
    rows.embedding = Array2::zeros((37, WIDTH));
    assert!(matches!(C1FrozenInputs::capture(&rows), Err(C1FrozenInputFault::VocabularyShape)));
}

#[test]
fn source_nonfinite_last_class_and_coordinate_is_rejected() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut cortex = fixture(36);
        cortex.embedding[[TOKENS[5], WIDTH - 1]] = value;
        assert!(matches!(C1FrozenInputs::capture(&cortex), Err(C1FrozenInputFault::Nonfinite)));
    }
}

#[test]
fn task_and_organism_indices_are_bound_without_incrementing_them() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    for class in 0..CLASSES {
        let input = bank.prepare_input(88, class).unwrap();
        assert!(input.checked_before_cycle(93).is_ok());
        assert!(matches!(input.checked_before_cycle(94), Err(C1FrozenInputFault::OrganismCycle)));
    }
    let current = bank.prepare_input(89, 0).unwrap();
    assert!(current.checked_before_cycle(94).is_ok());
    assert!(matches!(current.checked_before_cycle(93), Err(C1FrozenInputFault::OrganismCycle)));
    for class in 1..CLASSES {
        assert!(matches!(bank.prepare_input(89, class), Err(C1FrozenInputFault::TaskStep)));
    }
    for task in [0, 87, 90, usize::MAX] {
        assert!(matches!(bank.prepare_input(task, 0), Err(C1FrozenInputFault::TaskStep)));
    }
    for class in [6, usize::MAX] {
        assert!(matches!(bank.prepare_input(88, class), Err(C1FrozenInputFault::Class)));
    }
}

#[test]
fn private_ticket_corruption_is_detected_before_functional_view() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut changed = bank.prepare_input(88, 0).unwrap();
    changed.input[0] = -0.0;
    assert!(matches!(changed.checked_before_cycle(93), Err(C1FrozenInputFault::RowChanged)));
    let mut nonfinite = bank.prepare_input(88, 0).unwrap();
    nonfinite.input[WIDTH - 1] = f32::NAN;
    assert!(matches!(nonfinite.checked_before_cycle(93), Err(C1FrozenInputFault::Nonfinite)));
}

#[test]
fn row_export_preserves_signed_zero_and_rejects_buffers_before_writing() {
    let mut cortex = fixture(36);
    cortex.embedding[[TOKENS[0], 0]] = -0.0;
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut output = [0xaa; ROW_BYTES];
    bank.copy_raw_row(0, &mut output).unwrap();
    assert_eq!(&output[..4], &0x80000000u32.to_le_bytes());
    assert!(output[4..].iter().all(|&byte| byte == 0));
    let mut short = [0xaa; ROW_BYTES - 1];
    assert_eq!(bank.copy_raw_row(0, &mut short), Err(C1FrozenInputFault::RawBufferLength));
    assert!(short.iter().all(|&byte| byte == 0xaa));
    let mut invalid_class = [0xaa; ROW_BYTES];
    assert_eq!(bank.copy_raw_row(6, &mut invalid_class), Err(C1FrozenInputFault::Class));
    assert!(invalid_class.iter().all(|&byte| byte == 0xaa));
}

#[test]
fn bank_digest_corruption_prevents_any_row_export_write() {
    let cortex = fixture(36);
    let mut row_changed = C1FrozenInputs::capture(&cortex).unwrap();
    row_changed.row_hashes[5][0] ^= 1;
    let mut output = [0xaa; ROW_BYTES];
    assert_eq!(row_changed.copy_raw_row(0, &mut output), Err(C1FrozenInputFault::RowChanged));
    assert!(output.iter().all(|&byte| byte == 0xaa));
    let mut bank_changed = C1FrozenInputs::capture(&cortex).unwrap();
    bank_changed.bank_hash[0] ^= 1;
    assert_eq!(bank_changed.copy_raw_row(0, &mut output), Err(C1FrozenInputFault::BankChanged));
    assert!(output.iter().all(|&byte| byte == 0xaa));
}

#[test]
fn bank_hash_is_not_a_complete_cortex_checkpoint_hash() {
    let original = fixture(36);
    let mut changed = fixture(36);
    changed.prediction_head[[0, 0]] = 42.0;
    changed.prediction_confidence = 0.5;
    let original_bank = C1FrozenInputs::capture(&original).unwrap();
    let changed_bank = C1FrozenInputs::capture(&changed).unwrap();
    assert_eq!(original_bank.bank_hash(), changed_bank.bank_hash());
}

#[test]
fn independent_python_raw_bit_reference_vectors_match() {
    // Constants from the independently executed stdlib hashlib/struct recipe,
    // c1_frozen_inputs_v1/runs/002_reference. This fixture remains unexecuted.
    let plus_row = "8914c490f37f9bd75da32ce6e4279858433bf8d15a2fe68dc60f1c6c4a754490";
    let original = fixture(36);
    let original_bank = C1FrozenInputs::capture(&original).unwrap();
    for class in 0..CLASSES {
        assert_eq!(hex(original_bank.row_hash(class).unwrap()), plus_row);
    }
    assert_eq!(hex(original_bank.bank_hash()),
        "9d27cd1cd01f14df55c66c5dd2e4e923708b821e7d1badcf6cd1ee96644a3c8a");
    let mut changed = fixture(36);
    changed.embedding[[TOKENS[0], 0]] = f32::from_bits(0x80000000);
    let changed_bank = C1FrozenInputs::capture(&changed).unwrap();
    assert_eq!(hex(changed_bank.row_hash(0).unwrap()),
        "97c2ae5b288825db13bbf195179ae00e22dd4c65c3fca2639c808665ba59b57c");
    for class in 1..CLASSES {
        assert_eq!(hex(changed_bank.row_hash(class).unwrap()), plus_row);
    }
    assert_eq!(hex(changed_bank.bank_hash()),
        "052c4848d51f202427362fb6d8399dd285e0667c10497dbf141a964f50387900");
}

#[test]
fn post_cycle_readback_binds_all_six_t88_classes_and_fixed_t89() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let full = bank.checked_cortex_state().unwrap();
    for class in 0..CLASSES {
        let task = bank.prepare_input(88, class).unwrap();
        let readback = task.checked_after_cycle(94).unwrap();
        assert_eq!((readback.organism_cycle, readback.task_t, readback.class, readback.before_cycle),
            (94, 88, class, 93));
        assert_eq!(readback.row_hash, bank.row_hash(class).unwrap());
        assert_eq!(readback.bank_hash, bank.bank_hash());
        assert_eq!((readback.cortex_hash, readback.cortex_encoded_bytes), full);
        assert_eq!(task.checked_after_cycle(94).unwrap(), readback);
    }
    let task = bank.prepare_input(89, 0).unwrap();
    let readback = task.checked_after_cycle(95).unwrap();
    assert_eq!((readback.organism_cycle, readback.task_t, readback.class, readback.before_cycle),
        (95, 89, 0, 94));
    assert_eq!((readback.cortex_hash, readback.cortex_encoded_bytes), full);
}

#[test]
fn post_cycle_readback_rejects_adjacent_cycles_and_underflow() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    for (task_t, accepted) in [(88, 94usize), (89, 95usize)] {
        let task = bank.prepare_input(task_t, 0).unwrap();
        for after in [0, 1, accepted - 1, accepted + 1, usize::MAX] {
            assert_eq!(task.checked_after_cycle(after), Err(C1FrozenInputFault::OrganismCycle));
        }
    }
}

#[test]
fn post_cycle_readback_revalidates_input_bits_width_and_finiteness() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut task = bank.prepare_input(89, 0).unwrap();
    task.input[WIDTH - 1] = -0.0;
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::RowChanged));
    task.input[WIDTH - 1] = f32::NAN;
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::Nonfinite));
    task.input = Array1::zeros(WIDTH - 1);
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::InputWidth));
}

#[test]
fn post_cycle_readback_rejects_forged_task_coordinates_before_metadata_export() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut task = bank.prepare_input(89, 0).unwrap();
    task.class = CLASSES;
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::Class));
    task.class = 1;
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::TaskStep));
    task.class = 0;
    task.before_cycle = 93;
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::OrganismCycle));
    task.before_cycle = 94;
    task.task_t = 90;
    assert_eq!(task.checked_after_cycle(95), Err(C1FrozenInputFault::TaskStep));
}
