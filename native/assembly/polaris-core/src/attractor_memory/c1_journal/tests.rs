//! Prepared, unexecuted C1 AttractorMemory fixtures; no Organism or native logger.

use super::*;
use super::super::{Attractor, PqIndex};
use std::panic::{catch_unwind, AssertUnwindSafe};

fn journal(cycle: usize, wire_limit: usize) -> C1AttractorJournal {
    C1AttractorJournal::new(cycle, std::mem::size_of::<C1AttractorJournal>(), wire_limit)
        .unwrap()
}

fn memory(max_attractors: usize) -> AttractorMemory {
    AttractorMemory::new(max_attractors, 0.85, 0.1, 0.1, 0.01)
}

fn attractor(id: u64, name: &str, embedding: &[f32], strength: f32) -> Attractor {
    Attractor {
        id,
        name: name.to_owned(),
        embedding: embedding.to_vec(),
        strength,
        formed_cycle: 80,
        last_activated_cycle: 80,
        activation_count: 1,
        distortion_count: 0,
        source_concepts: vec![name.to_owned()],
        emotional_charge: 0.0,
        identity_anchor: embedding.to_vec(),
    }
}

fn admitted(cycle: usize, wire_limit: usize) -> C1AttractorJournal {
    let mut log = journal(cycle, wire_limit);
    log.admit_cycle(cycle, 1_700_000_000).unwrap();
    log
}

fn header(cycle: u64, seconds: u64) -> Vec<u8> {
    let mut bytes = b"C1AMJ001".to_vec();
    bytes.extend_from_slice(&cycle.to_le_bytes());
    bytes.extend_from_slice(&seconds.to_le_bytes());
    bytes
}

fn expected_record(
    sequence: u32,
    kind: u8,
    id: u64,
    related_id: u64,
    counter: u64,
    a_bits: u32,
    b_bits: u32,
    name: &str,
) -> Vec<u8> {
    let mut bytes = sequence.to_le_bytes().to_vec();
    bytes.push(kind);
    bytes.extend_from_slice(&id.to_le_bytes());
    bytes.extend_from_slice(&related_id.to_le_bytes());
    bytes.extend_from_slice(&counter.to_le_bytes());
    bytes.extend_from_slice(&a_bits.to_le_bytes());
    bytes.extend_from_slice(&b_bits.to_le_bytes());
    bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes
}

fn complete(mut log: C1AttractorJournal) -> C1AttractorJournal {
    log.finish_present(94).unwrap();
    log.finish_cycle(94).unwrap();
    log
}

#[test]
fn constructor_rejects_wrong_cycle_grant_and_wire_bounds() {
    let size = std::mem::size_of::<C1AttractorJournal>();
    assert_eq!(C1AttractorJournal::new(93, size, 24).err(), Some(C1AttractorFault::Cycle));
    assert_eq!(C1AttractorJournal::new(94, size - 1, 24).err(), Some(C1AttractorFault::MemoryGrant));
    assert_eq!(C1AttractorJournal::new(94, MAX_MEMORY_GRANT + 1, 24).err(), Some(C1AttractorFault::MemoryGrant));
    assert_eq!(C1AttractorJournal::new(94, size, 23).err(), Some(C1AttractorFault::WireLimit));
    assert_eq!(C1AttractorJournal::new(95, size, 4_097).err(), Some(C1AttractorFault::WireLimit));
}

#[test]
fn manager_preflight_checks_capacity_count_and_utf8_name() {
    let mut manager = memory(257);
    assert_eq!(C1AttractorJournal::validate_manager(&manager), Err(C1AttractorFault::AttractorCapacity));
    manager.max_attractors = 1;
    manager.attractors.push(attractor(1, "a", &[1.0, 0.0], 0.5));
    manager.attractors.push(attractor(2, "b", &[0.0, 1.0], 0.5));
    assert_eq!(C1AttractorJournal::validate_manager(&manager), Err(C1AttractorFault::AttractorCount));
    manager.attractors.pop();
    manager.attractors[0].name = "é".repeat(513);
    assert_eq!(C1AttractorJournal::validate_manager(&manager), Err(C1AttractorFault::NameBytes));
}

#[test]
fn admission_phase_readback_and_reuse_faults_are_sticky() {
    let mut log = journal(94, 4_096);
    assert_eq!(log.encoded(), Err(C1AttractorFault::Phase));
    assert_eq!(log.admit_cycle(94, 7), Err(C1AttractorFault::Phase));
    assert_eq!(log.first_fault, Some(C1AttractorFault::Phase));
    let mut another = admitted(94, 4_096);
    assert_eq!(another.finish_cycle(94), Err(C1AttractorFault::Phase));
    assert_eq!(another.event_count(), Err(C1AttractorFault::Phase));
    let mut complete_log = admitted(94, 4_096);
    complete_log.begin_present(94, &memory(1), "x").unwrap();
    complete_log = complete(complete_log);
    assert_eq!(complete_log.encoded().unwrap(), header(94, 1_700_000_000));
    assert_eq!(complete_log.event_count().unwrap(), 0);
    assert_eq!(complete_log.admit_cycle(94, 7), Err(C1AttractorFault::Phase));
}

#[test]
fn wrong_cycle_and_oversized_new_name_fail_before_mutation() {
    let mut manager = memory(1);
    let mut wrong = journal(94, 4_096);
    assert_eq!(wrong.admit_cycle(95, 7), Err(C1AttractorFault::Cycle));
    assert_eq!(wrong.first_fault, Some(C1AttractorFault::Cycle));
    let mut long_name = admitted(94, 4_096);
    let result = catch_unwind(AssertUnwindSafe(|| {
        manager.c1_present(94, &"é".repeat(513), &[1.0, 0.0], 0.0, &mut long_name);
    }));
    assert!(result.is_err());
    assert!(manager.attractors.is_empty());
    assert_eq!(long_name.first_fault, Some(C1AttractorFault::NameBytes));
}

#[test]
fn wire_layout_covers_seeded_evicted_and_capacity_protection() {
    let manager = memory(1);
    let mut log = admitted(94, 4_096);
    log.begin_present(94, &manager, "x").unwrap();
    log.record_event(94, AttractorEvent::Seeded { id: 7, name: "é", emotional_charge: -0.0 }).unwrap();
    log.record_event(94, AttractorEvent::Evicted { id: 3, name: "old", final_strength: 0.25, activations: 9 }).unwrap();
    let mut log = complete(log);
    let mut expected = header(94, 1_700_000_000);
    expected.extend(expected_record(0, 1, 7, 0, 0, 0.5_f32.to_bits(), (-0.0_f32).to_bits(), "é"));
    expected.extend(expected_record(1, 2, 3, 0, 9, 0.25_f32.to_bits(), 0.0_f32.to_bits(), "old"));
    assert_eq!(log.encoded().unwrap(), expected);
    assert_eq!(log.event_count().unwrap(), 2);

    let mut cap = admitted(94, 4_096);
    cap.begin_present(94, &manager, "x").unwrap();
    cap.record_event(94, AttractorEvent::ProtectedAtCapacity { refused_id: 11, anchor_drift: 0.125, sim: 0.75 }).unwrap();
    let mut cap = complete(cap);
    let mut expected = header(94, 1_700_000_000);
    expected.extend(expected_record(0, 3, 11, 0, 0, 0.125_f32.to_bits(), 0.75_f32.to_bits(), ""));
    assert_eq!(cap.encoded().unwrap(), expected);
}

#[test]
fn wire_layout_covers_protected_and_distortion_milestone() {
    let manager = memory(2);
    let mut log = admitted(94, 4_096);
    log.begin_present(94, &manager, "x").unwrap();
    log.record_event(94, AttractorEvent::Protected { refused_id: 4, seeded_id: 8, anchor_drift: 0.125, sim: 0.75 }).unwrap();
    log.record_event(94, AttractorEvent::DistortionMilestone { id: 8, name: "x", total_distortions: 1000, sim: 0.875, new_strength: 0.625 }).unwrap();
    let mut log = complete(log);
    let mut expected = header(94, 1_700_000_000);
    expected.extend(expected_record(0, 4, 4, 8, 0, 0.125_f32.to_bits(), 0.75_f32.to_bits(), ""));
    expected.extend(expected_record(1, 5, 8, 0, 1000, 0.875_f32.to_bits(), 0.625_f32.to_bits(), "x"));
    assert_eq!(log.encoded().unwrap(), expected);
    assert_eq!(log.event_count().unwrap(), 2);
}

#[test]
fn raw_float_bits_are_preserved_without_rounding() {
    let mut log = admitted(94, 4_096);
    log.begin_present(94, &memory(1), "x").unwrap();
    let nan = f32::from_bits(0x7fc0_0123);
    log.record_event(94, AttractorEvent::Seeded { id: 1, name: "x", emotional_charge: nan }).unwrap();
    let mut log = complete(log);
    let encoded = log.encoded().unwrap();
    assert_eq!(&encoded[HEADER_BYTES + 29..HEADER_BYTES + 33], &0.5_f32.to_bits().to_le_bytes());
    assert_eq!(&encoded[HEADER_BYTES + 33..HEADER_BYTES + 37], &0x7fc0_0123_u32.to_le_bytes());
}

#[test]
fn c1_seed_records_one_event_and_preserves_native_state_fields() {
    let mut manager = memory(2);
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "first", &[1.0, 0.0], 0.25, &mut log);
    assert!(matches!(result, PresentationResult::SeededNew { attractor_id: 0 }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 1);
    assert_eq!(manager.attractors[0].name, "first");
    assert_eq!(manager.attractors[0].identity_anchor, [1.0, 0.0]);
    assert_eq!(manager.next_id, 1);
    assert_eq!(manager.total_new_attractors, 1);
}

#[test]
fn full_memory_ignores_noise_without_event_or_mutation() {
    let mut manager = memory(1);
    manager.attractors.push(attractor(0, "first", &[1.0, 0.0], 0.5));
    manager.next_id = 1;
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "noise", &[0.0, 1.0], 0.0, &mut log);
    assert!(matches!(result, PresentationResult::IgnoredBelowThreshold { .. }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 0);
    assert_eq!(manager.attractors.len(), 1);
    assert_eq!(manager.total_evictions, 0);
    assert_eq!(manager.total_new_attractors, 0);
}

fn protected_memory(max: usize) -> AttractorMemory {
    let mut manager = memory(max);
    manager.similarity_threshold = 0.5;
    manager.distortion_rate = 0.95;
    manager.identity_drift_max = 0.01;
    manager.attractors.push(attractor(0, "core", &[1.0, 0.0], 0.5));
    manager.next_id = 1;
    manager
}

#[test]
fn capacity_protection_records_one_event_without_row_change() {
    let mut manager = protected_memory(1);
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "candidate", &[0.7, 0.7], 0.0, &mut log);
    assert!(matches!(result, PresentationResult::IdentityProtectedAtCapacity { refused_id: 0, .. }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 1);
    assert_eq!(manager.attractors.len(), 1);
    assert_eq!(manager.attractors[0].embedding, [1.0, 0.0]);
    assert_eq!(manager.total_identity_protections, 1);
}

#[test]
fn protection_with_room_records_seed_then_protection() {
    let mut manager = protected_memory(2);
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "candidate", &[0.7, 0.7], 0.0, &mut log);
    assert!(matches!(result, PresentationResult::IdentityProtected { refused_id: 0, seeded_id: 1, .. }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 2);
    let encoded = log.encoded().unwrap();
    assert_eq!(encoded[HEADER_BYTES + 4], 1);
    assert_eq!(encoded[HEADER_BYTES + RECORD_OVERHEAD + "candidate".len() + 4], 4);
    assert_eq!(manager.attractors.len(), 2);
    assert_eq!(manager.total_identity_protections, 1);
}

#[test]
fn tied_eviction_uses_native_first_index_and_keeps_pq_aligned() {
    let mut manager = memory(2);
    manager.similarity_threshold = 0.99;
    manager.noise_floor = 0.0;
    manager.attractors.push(attractor(0, "a", &[1.0, 0.0], 0.5));
    manager.attractors.push(attractor(1, "b", &[0.0, 1.0], 0.5));
    manager.next_id = 2;
    manager.pq_index = Some(PqIndex {
        d_model: 2, m: 1, k: 2, d_sub: 2,
        codebook: vec![vec![1.0, 0.0, 0.0, 1.0]],
        codes: vec![vec![0], vec![1]], trained_iterations: 1,
    });
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "c", &[0.7, 0.7], 0.0, &mut log);
    assert!(matches!(result, PresentationResult::SeededNew { attractor_id: 2 }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 2);
    let encoded = log.encoded().unwrap();
    assert_eq!(encoded[HEADER_BYTES + 4], 2);
    assert_eq!(encoded[HEADER_BYTES + RECORD_OVERHEAD + 1 + 4], 1);
    assert_eq!(manager.attractors.iter().map(|a| a.id).collect::<Vec<_>>(), [1, 2]);
    let pq = manager.pq_index.as_ref().unwrap();
    assert_eq!(pq.codes.len(), manager.attractors.len());
    for (index, attractor) in manager.attractors.iter().enumerate() {
        assert_eq!(pq.codes[index], pq.encode(&attractor.embedding));
    }
}

#[test]
fn thousandth_distortion_records_milestone_only() {
    let mut manager = memory(1);
    manager.attractors.push(attractor(0, "core", &[1.0, 0.0], 0.5));
    manager.next_id = 1;
    manager.total_distortions = 999;
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "core", &[1.0, 0.0], 0.0, &mut log);
    assert!(matches!(result, PresentationResult::MatchedAndDistorted { attractor_id: 0, .. }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 1);
    assert_eq!(log.encoded().unwrap()[HEADER_BYTES + 4], 5);
    assert_eq!(manager.total_distortions, 1000);
}

#[test]
fn finite_input_with_nonfinite_proposal_is_rejected_without_event() {
    let mut manager = memory(1);
    manager.attractors.push(attractor(0, "core", &[1.0, 0.0], 0.5));
    manager.next_id = 1;
    manager.similarity_threshold = 0.0;
    manager.distortion_rate = 2.0;
    let mut log = admitted(94, 4_096);
    let result = manager.c1_present(94, "overflow", &[f32::MAX, 0.0], 0.0, &mut log);
    assert!(matches!(result, PresentationResult::RejectedNonFiniteProposal { attractor_id: 0 }));
    log.finish_cycle(94).unwrap();
    assert_eq!(log.event_count().unwrap(), 0);
    assert_eq!(manager.attractors[0].embedding, [1.0, 0.0]);
    assert_eq!(manager.total_distortions, 0);
}

#[test]
fn third_event_poisoned_without_writing_partial_record() {
    let mut log = admitted(94, 4_096);
    log.begin_present(94, &memory(1), "x").unwrap();
    for id in 0..2 {
        log.record_event(94, AttractorEvent::Seeded { id, name: "x", emotional_charge: 0.0 }).unwrap();
    }
    let used = log.used;
    assert_eq!(log.record_event(94, AttractorEvent::Seeded { id: 2, name: "x", emotional_charge: 0.0 }), Err(C1AttractorFault::EventCount));
    assert_eq!(log.used, used);
    assert_eq!(log.events, 2);
    assert_eq!(log.first_fault, Some(C1AttractorFault::EventCount));
}

#[test]
fn wire_budget_failure_after_seed_keeps_partial_state_and_sticky_fault() {
    let mut manager = memory(1);
    let mut log = admitted(94, HEADER_BYTES);
    let result = catch_unwind(AssertUnwindSafe(|| {
        manager.c1_present(94, "new", &[1.0, 0.0], 0.0, &mut log);
    }));
    assert!(result.is_err());
    assert_eq!(manager.attractors.len(), 1);
    assert_eq!(log.first_fault, Some(C1AttractorFault::WireBudget));
    assert_eq!(log.finish_cycle(94), Err(C1AttractorFault::WireBudget));
}

#[test]
fn second_event_budget_failure_after_eviction_invalidates_attempt() {
    let mut manager = memory(1);
    manager.attractors.push(attractor(0, "old", &[1.0, 0.0], 0.5));
    manager.next_id = 1;
    manager.similarity_threshold = 0.99;
    manager.noise_floor = 0.0;
    let mut log = admitted(94, HEADER_BYTES + RECORD_OVERHEAD + "old".len());
    let result = catch_unwind(AssertUnwindSafe(|| {
        manager.c1_present(94, "new", &[0.0, 1.0], 0.0, &mut log);
    }));
    assert!(result.is_err());
    assert_eq!(manager.attractors.len(), 1);
    assert_eq!(manager.attractors[0].name, "new");
    assert_eq!(log.events, 1);
    assert_eq!(log.first_fault, Some(C1AttractorFault::WireBudget));
    assert_eq!(log.encoded(), Err(C1AttractorFault::WireBudget));
}
