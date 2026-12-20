//! External tests for the complete, normally compiled production module.
//! No organism, persisted user memory, network, GPU, or production runner.

use polaris_core::attractor_memory::{cosine_sim, AttractorMemory, PresentationResult};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;

#[path = "support/cmm02_wire_v1.rs"]
mod wire_v1;

const FLOAT_TOLERANCE: f32 = 2.0e-6;

fn bytes<T: Serialize>(value: &T) -> Vec<u8> {
    bincode::serde::encode_to_vec(value, bincode::config::standard())
        .expect("serialize synthetic fixture")
}

fn restore<T: DeserializeOwned>(encoded: &[u8]) -> T {
    let (value, consumed) = bincode::serde::decode_from_slice(encoded, bincode::config::standard())
        .expect("restore synthetic fixture");
    assert_eq!(consumed, encoded.len(), "binary checkpoint has trailing bytes");
    value
}

fn json<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).expect("serialize synthetic fixture")
}

fn live_memory(capacity: usize) -> AttractorMemory {
    // Exactly the live lifecycle's scalar configuration; only capacity is
    // reduced in small fixtures to exercise a full bank without extra rows.
    let memory = AttractorMemory::new(capacity, 0.85, 0.1, 0.1, 0.01);
    assert_eq!(memory.safe_distortion_max.to_bits(), 0.30_f32.to_bits());
    assert_eq!(memory.identity_drift_max.to_bits(), 0.50_f32.to_bits());
    memory
}

fn seed(memory: &mut AttractorMemory, embedding: &[f32]) {
    assert!(matches!(
        memory.present(10, "formation", embedding, 0.25),
        PresentationResult::SeededNew { attractor_id: 0 }
    ));
}

fn rotate_thirty_degrees(vector: &[f32]) -> Vec<f32> {
    assert_eq!(vector.len(), 2);
    const COS: f32 = 0.866_025_4;
    const SIN: f32 = 0.5;
    vec![COS * vector[0] - SIN * vector[1], SIN * vector[0] + COS * vector[1]]
}

fn assert_pq_consistent(memory: &AttractorMemory) {
    let pq = memory.pq_index.as_ref().expect("fixture has trained PQ");
    assert_eq!(pq.codes.len(), memory.attractors.len());
    for (row, code) in memory.attractors.iter().zip(&pq.codes) {
        assert_eq!(code, &pq.encode(&row.embedding), "PQ differs for id {}", row.id);
    }
}

fn assert_refusal_without_seed(
    result: &PresentationResult,
    refused_id: u64,
    minimum_distance: f32,
) {
    // A future appended variant can be tested without naming a variant absent
    // from the baseline source. Existing variants each make a different claim:
    // matched, seeded, below threshold, or protected AND seeded. None honestly
    // describes a matched proposal refused at capacity with no new row.
    let serialized = json(result);
    let tagged = serialized.as_object().expect("externally tagged result enum");
    assert_eq!(tagged.len(), 1);
    let (name, payload) = tagged.iter().next().unwrap();
    assert!(
        !["MatchedAndDistorted", "SeededNew", "IgnoredBelowThreshold", "IdentityProtected"]
            .contains(&name.as_str()),
        "full-bank identity refusal needs a truthful distinct result, got {result:?}"
    );
    assert_eq!(payload["refused_id"].as_u64(), Some(refused_id));
    assert!(payload.get("seeded_id").is_none(), "no id may be reported as seeded");
    let distance = payload["identity_distance"].as_f64().expect("finite distance") as f32;
    assert!(distance.is_finite() && distance > minimum_distance);
    let restored: PresentationResult = restore(&bytes(result));
    assert_eq!(json(&restored), serialized, "new refusal result must round trip");
}

fn strict_guard_memory(capacity: usize, with_pq: bool) -> AttractorMemory {
    // The production module's existing large-distortion test, with a chosen
    // capacity. This exposes the admission bug independently of cumulative drift.
    let mut memory = AttractorMemory::new(capacity, 0.50, 0.95, 0.02, 0.01);
    memory.safe_distortion_max = 0.01;
    memory.identity_drift_max = 0.01;
    seed(&mut memory, &[1.0, 0.0, 0.0, 0.0]);
    if with_pq {
        memory.train_pq_codebook(1, 1, 4, 17).unwrap();
        assert_pq_consistent(&memory);
    }
    memory
}

#[test]
fn cmm02_cumulative_small_updates_preserve_frozen_anchor_bound() {
    let mut memory = live_memory(1);
    seed(&mut memory, &[1.0, 0.0]);
    let frozen_anchor = bytes(&memory.attractors[0].identity_anchor);
    let mut accepted = 0_u64;
    let mut refused = 0_u64;

    for step in 1..=64 {
        let before = memory.clone();
        let input = rotate_thirty_degrees(&before.attractors[0].embedding);
        let similarity = cosine_sim(&before.attractors[0].embedding, &input);
        assert!(similarity >= memory.similarity_threshold, "fixture must match at step {step}");

        // This arithmetic is only a fixture precondition: every step stays
        // below the old arming threshold. The state under test is always
        // produced by the actual production present(), never this calculation.
        let proposal: Vec<f32> = before.attractors[0].embedding.iter().zip(&input)
            .map(|(old, new)| (1.0 - before.distortion_rate) * old + before.distortion_rate * new)
            .collect();
        let step_shift = 1.0 - cosine_sim(&before.attractors[0].embedding, &proposal);
        assert!(step_shift < before.safe_distortion_max);

        let result = memory.present(10 + step, "rotated experience", &input, 0.0);
        let retained = memory.attractors.iter().find(|row| row.id == 0)
            .expect("formation attractor must not be evicted to evade its bound");
        let drift = 1.0 - cosine_sim(&retained.identity_anchor, &retained.embedding);
        assert!(
            drift <= memory.identity_drift_max + FLOAT_TOLERANCE,
            "CMM-02 cumulative anchor escape at step {step}: drift={drift}, bound={}, individual_shift={step_shift}, result={result:?}",
            memory.identity_drift_max
        );
        assert!(memory.attractors.len() <= memory.max_attractors,
            "CMM-02 refusal exceeded capacity at step {step}");
        assert_eq!(bytes(&retained.identity_anchor), frozen_anchor, "anchor changed at step {step}");
        assert!(retained.embedding.iter().all(|value| value.is_finite()));

        if matches!(result, PresentationResult::MatchedAndDistorted { attractor_id: 0, .. }) {
            accepted += 1;
            assert_eq!(memory.total_distortions, before.total_distortions + 1);
            assert_eq!(memory.total_identity_protections, before.total_identity_protections);
        } else {
            refused += 1;
            assert_refusal_without_seed(&result, 0, memory.identity_drift_max);
            let mut expected = before;
            expected.total_identity_protections += 1;
            assert_eq!(bytes(&memory), bytes(&expected), "refusal mutated stored state at step {step}");
        }
    }

    assert!(accepted >= 10, "guard must preserve ordinary small accepted updates");
    assert!(refused >= 1, "fixture must eventually reach the cumulative guard");
    assert_eq!(memory.total_distortions, accepted);
    assert_eq!(memory.total_identity_protections, refused);
    assert_eq!(memory.total_new_attractors, 1);
    assert_eq!(memory.total_evictions, 0);
}

#[test]
fn cmm02_full_bank_refusal_preserves_capacity_and_state() {
    for with_pq in [false, true] {
        let mut memory = strict_guard_memory(1, with_pq);
        let original = memory.clone();
        for attempt in 1..=16 {
            let result = memory.present(100 + attempt, "refused experience", &[0.7, 0.7, 0.0, 0.0], 0.5);
            assert_eq!(memory.attractors.len(), 1,
                "CMM-02 full-bank refusal seeded beyond capacity: attempt={attempt}, pq={with_pq}, result={result:?}");
            let mut expected = original.clone();
            expected.total_identity_protections += attempt as u64;
            assert_eq!(bytes(&memory), bytes(&expected),
                "refusal must preserve rows, PQ, ids, and every non-protection counter");
            assert_refusal_without_seed(&result, 0, memory.identity_drift_max);
            if with_pq {
                assert_pq_consistent(&memory);
            }
        }
    }
}

#[test]
fn cmm02_json_and_bincode_restored_anchor_bounds_future_small_updates() {
    let mut memory = live_memory(1);
    seed(&mut memory, &[1.0, 0.0]);
    for step in 1..=15 {
        let input = rotate_thirty_degrees(&memory.attractors[0].embedding);
        assert!(matches!(memory.present(10 + step, "before checkpoint", &input, 0.0),
            PresentationResult::MatchedAndDistorted { attractor_id: 0, .. }));
    }
    let drift_at_checkpoint = 1.0 - cosine_sim(&memory.attractors[0].identity_anchor, &memory.attractors[0].embedding);
    assert!(drift_at_checkpoint > 0.20 && drift_at_checkpoint < memory.identity_drift_max);
    let json_restored: AttractorMemory = serde_json::from_str(&serde_json::to_string(&memory).unwrap()).unwrap();
    let binary_restored: AttractorMemory = restore(&bytes(&memory));

    for (format, mut restored) in [("JSON", json_restored), ("bincode", binary_restored)] {
        assert_eq!(bytes(&restored), bytes(&memory), "restore changed original state: {format}");
        let frozen_anchor = bytes(&memory.attractors[0].identity_anchor);
        let mut refusals = 0;
        for step in 16..=40 {
            let before = restored.clone();
            let input = rotate_thirty_degrees(&restored.attractors[0].embedding);
            let result = restored.present(10 + step, "after checkpoint", &input, 0.0);
            assert_eq!(bytes(&restored.attractors[0].identity_anchor), frozen_anchor,
                "{format} restore must not reset the formation anchor to the drifting centroid");
            let drift = 1.0 - cosine_sim(&restored.attractors[0].identity_anchor, &restored.attractors[0].embedding);
            assert!(drift <= restored.identity_drift_max + FLOAT_TOLERANCE,
                "CMM-02 original formation bound escaped after {format} restore at step {step}: drift={drift}");
            assert_eq!(restored.attractors.len(), 1);
            if !matches!(result, PresentationResult::MatchedAndDistorted { attractor_id: 0, .. }) {
                refusals += 1;
                assert_refusal_without_seed(&result, 0, restored.identity_drift_max);
                let mut expected = before;
                expected.total_identity_protections += 1;
                assert_eq!(bytes(&restored), bytes(&expected));
            }
        }
        assert!(refusals > 0, "original bound must engage after {format} restore");
    }
}

#[test]
fn control_degenerate_and_below_threshold_inputs_are_byte_identical_noops() {
    let mut memory = live_memory(1);
    seed(&mut memory, &[1.0, 0.0]);
    memory.train_pq_codebook(1, 1, 4, 19).unwrap();
    let original = bytes(&memory);
    for input in [vec![], vec![0.0, 0.0], vec![f32::NAN, 0.0],
                  vec![f32::INFINITY, 0.0], vec![0.0, 1.0]] {
        let result = memory.present(500, "not admitted", &input, 0.0);
        assert!(matches!(result, PresentationResult::IgnoredBelowThreshold { .. }));
        assert_eq!(bytes(&memory), original, "ignored input mutated synthetic memory: {input:?}");
        assert_pq_consistent(&memory);
    }
}

#[test]
fn control_ordinary_small_update_preserves_existing_f32_arithmetic_and_pq() {
    let mut memory = live_memory(2);
    seed(&mut memory, &[1.0, 0.0]);
    assert!(matches!(memory.present(11, "orthogonal", &[0.0, 1.0], -0.25),
        PresentationResult::SeededNew { attractor_id: 1 }));
    memory.train_pq_codebook(1, 2, 4, 23).unwrap();
    let before = memory.clone();
    let input = [1.0, 0.5];
    let result = memory.present(12, "related", &input, 0.75);
    assert!(matches!(result, PresentationResult::MatchedAndDistorted { attractor_id: 0, .. }));
    let mut expected = before.clone();
    // Golden f32 outputs for this fixed input at live rate 0.1: [1.0, 0.05].
    // Do not duplicate the production update formula in this control.
    expected.attractors[0].embedding = vec![f32::from_bits(0x3f80_0000), f32::from_bits(0x3d4c_cccd)];
    expected.attractors[0].activation_count = 2;
    expected.attractors[0].distortion_count = 1;
    expected.attractors[0].last_activated_cycle = 12;
    expected.attractors[0].strength = f32::from_bits(0x3f19_999a); // 0.6
    expected.attractors[0].source_concepts.push("related".to_owned());
    expected.total_distortions = 1;
    expected.pq_reencode_attractor(0);
    assert_eq!(bytes(&memory), bytes(&expected), "ordinary f32 update or metadata changed");
    assert_eq!(bytes(&memory.attractors[0].identity_anchor), bytes(&before.attractors[0].identity_anchor));
    assert_pq_consistent(&memory);
    assert_eq!(memory.nearest(&input).unwrap().0.id, 0);
    assert_eq!(memory.pq_nearest(&input, memory.attractors.len()).unwrap().0, 0);
}

#[test]
fn control_refusal_with_spare_capacity_seeds_truthful_result_and_pq() {
    for with_pq in [false, true] {
        let mut memory = strict_guard_memory(2, with_pq);
        let original_row = bytes(&memory.attractors[0]);
        let result = memory.present(200, "separate experience", &[0.7, 0.7, 0.0, 0.0], 0.5);
        match result {
            PresentationResult::IdentityProtected { refused_id, seeded_id, identity_distance } => {
                assert_eq!(refused_id, 0);
                assert_eq!(seeded_id, 1);
                assert!(identity_distance > memory.identity_drift_max);
            }
            other => panic!("expected existing protected-and-seeded result, got {other:?}"),
        }
        assert_eq!(memory.attractors.len(), 2);
        assert_eq!(bytes(&memory.attractors[0]), original_row);
        let seeded = &memory.attractors[1];
        assert_eq!(seeded.id, 1);
        assert_eq!(seeded.embedding, vec![0.7, 0.7, 0.0, 0.0]);
        assert_eq!(bytes(&seeded.identity_anchor), bytes(&seeded.embedding));
        assert_eq!(memory.next_id, 2);
        assert_eq!(memory.total_new_attractors, 2);
        assert_eq!(memory.total_distortions, 0);
        assert_eq!(memory.total_evictions, 0);
        assert_eq!(memory.total_identity_protections, 1);
        if with_pq {
            assert_pq_consistent(&memory);
        }
    }
}

#[test]
fn control_json_and_bincode_preserve_v1_checkpoint_layout_and_exact_state() {
    for with_pq in [false, true] {
        let mut memory = strict_guard_memory(2, with_pq);
        let _ = memory.present(200, "separate experience", &[0.7, 0.7, 0.0, 0.0], 0.5);
        // Exercise populated provenance, anchors, counters, and both Option
        // states for PQ. The snapshot types have no behavioral implementation.
        let current_json = json(&memory);
        let v1: wire_v1::AttractorMemory = serde_json::from_value(current_json.clone()).unwrap();
        assert_eq!(json(&v1), current_json, "checkpoint JSON fields changed");
        let v1_bytes = bytes(&v1);
        assert_eq!(bytes(&memory), v1_bytes, "checkpoint bincode field order or representation changed");

        let restored_binary: AttractorMemory = restore(&v1_bytes);
        assert_eq!(bytes(&restored_binary), v1_bytes, "old binary checkpoint changed on restore");
        let restored_json: AttractorMemory = serde_json::from_str(&serde_json::to_string(&memory).unwrap()).unwrap();
        assert_eq!(bytes(&restored_json), v1_bytes, "JSON round trip changed exact f32 state");
        let old_reader: wire_v1::AttractorMemory = restore(&bytes(&memory));
        assert_eq!(json(&old_reader), current_json, "v1 reader cannot read current checkpoint");
        if with_pq {
            assert_pq_consistent(&restored_binary);
            assert_pq_consistent(&restored_json);
        }
    }
}

#[test]
fn control_legacy_json_missing_optional_fields_keeps_documented_defaults() {
    let mut memory = live_memory(1);
    seed(&mut memory, &[1.0, 0.0]);
    let mut legacy_json = json(&memory);
    legacy_json["attractors"][0].as_object_mut().unwrap().remove("identity_anchor");
    for key in ["total_identity_protections", "safe_distortion_max", "identity_drift_max", "noise_floor", "pq_index"] {
        legacy_json.as_object_mut().unwrap().remove(key);
    }
    let mut restored: AttractorMemory = serde_json::from_value(legacy_json).unwrap();
    assert!(restored.attractors[0].identity_anchor.is_empty());
    assert_eq!(restored.total_identity_protections, 0);
    assert_eq!(restored.safe_distortion_max.to_bits(), 0.30_f32.to_bits());
    assert_eq!(restored.identity_drift_max.to_bits(), 0.50_f32.to_bits());
    assert_eq!(restored.noise_floor.to_bits(), 0.30_f32.to_bits());
    assert!(restored.pq_index.is_none());
    let mut expected = memory;
    expected.attractors[0].identity_anchor.clear();
    assert_eq!(bytes(&restored), bytes(&expected));
    // Characterize the pre-existing anchorless update policy as well as its
    // deserialization. A migration/fail-closed decision belongs to another
    // change; the missing formation vector cannot be reconstructed here.
    restored.similarity_threshold = 0.50;
    restored.distortion_rate = 0.95;
    restored.safe_distortion_max = 0.01;
    restored.identity_drift_max = 0.01;
    let result = restored.present(20, "anchorless legacy update", &[0.7, 0.7], 0.0);
    assert!(matches!(result, PresentationResult::MatchedAndDistorted { attractor_id: 0, .. }));
    assert!(restored.attractors[0].identity_anchor.is_empty(), "do not invent a formation anchor");
    assert_eq!(restored.total_identity_protections, 0);
    assert_eq!(restored.total_distortions, 1);
    // This verifies existing JSON defaults only. It does not claim that bincode
    // can restore a historical shorter struct or that an absent anchor exists.
}

#[test]
fn control_existing_result_json_and_bincode_discriminants_remain_compatible() {
    let cases = [
        (PresentationResult::MatchedAndDistorted { attractor_id: 7, similarity: 0.875 },
         serde_json::json!({"MatchedAndDistorted":{"attractor_id":7,"similarity":0.875}}),
         vec![0, 7, 0,0,96,63]),
        (PresentationResult::SeededNew { attractor_id: 11 },
         serde_json::json!({"SeededNew":{"attractor_id":11}}),
         vec![1, 11]),
        (PresentationResult::IgnoredBelowThreshold { best_sim: -0.25 },
         serde_json::json!({"IgnoredBelowThreshold":{"best_sim":-0.25}}),
         vec![2, 0,0,128,190]),
        (PresentationResult::IdentityProtected { refused_id: 7, seeded_id: 11, identity_distance: 0.625 },
         serde_json::json!({"IdentityProtected":{"refused_id":7,"seeded_id":11,"identity_distance":0.625}}),
         vec![3, 7, 11, 0,0,32,63]),
    ];
    for (result, expected_json, old_bytes) in cases {
        assert_eq!(json(&result), expected_json);
        assert_eq!(bytes(&result), old_bytes, "existing bincode variant ordinal changed");
        let restored: PresentationResult = restore(&old_bytes);
        assert_eq!(json(&restored), expected_json);
        let restored: PresentationResult = serde_json::from_value(expected_json.clone()).unwrap();
        assert_eq!(json(&restored), expected_json);
    }
}

#[test]
fn cmm02_nonfinite_proposal_is_rejected_before_any_state_mutation() {
    for known_anchor in [false, true] {
        let mut memory = live_memory(1);
        seed(&mut memory, &[1.0, 0.0]);
        if !known_anchor {
            memory.attractors[0].identity_anchor.clear();
        }
        // Inputs and configuration are finite; the blended proposal overflows.
        // An absent historical anchor must not permit committing that value.
        memory.distortion_rate = f32::MAX;
        let before = bytes(&memory);
        let result = memory.present(900, "finite input, invalid proposal", &[2.0, 0.0], 0.0);
        assert_eq!(bytes(&memory), before,
            "CMM-02 nonfinite proposal changed memory: known_anchor={known_anchor}, result={result:?}");
        let encoded = json(&result);
        assert!(encoded.get("RejectedNonFiniteProposal").is_some(),
            "nonfinite proposal must have a truthful typed rejection: {encoded}");
    }
}
