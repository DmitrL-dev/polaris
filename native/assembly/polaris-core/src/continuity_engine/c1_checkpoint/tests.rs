//! Prepared component round-trip and its negative controls. NOT_RUN.
//! No Organism, lifecycle execution, filesystem access or experiment admission.
use super::*;

fn fixture() -> Box<ContinuityEngine> {
    let mut engine = Box::new(ContinuityEngine::new());
    engine.max_working_memory = 50;
    engine.max_rules = 2;
    engine.max_scars = 2;
    engine.extraction_interval = 0;
    // Seven evictions make the nonempty starting head nonzero. Capacity stays
    // at the native constructor's 500; no default/empty checkpoint can pass.
    for cycle in 0..57 {
        let mut label = String::with_capacity(32);
        label.push_str("past");
        engine.store_frame(ContextFrame { cycle, h_hash: 991 + cycle as u64,
            prediction_error: 1.5, score: -0.5, myelin: 0.005, learning_rate: 0.001,
            active_hypothesis: if cycle % 2 == 0 { Some(label) } else { None }, timestamp: 1234 + cycle as u64 });
    }
    engine.working_memory[0].learning_rate = -0.0;
    engine.working_memory[1].prediction_error = f32::from_bits(0x7fc01234);
    engine.extract_rules(91);
    assert_eq!(engine.semantic_rules.len(), 1);
    engine.semantic_rules[0].source_cycles.reserve_exact(4);
    engine.scar("old minor", "old evidence", ScarSeverity::Minor, 88,
        Some("test history"), None, false);
    engine.scar("old major", "kept evidence", ScarSeverity::Major, 89,
        None, Some("bounded modification"), true);
    engine
}

fn capacities(engine: &ContinuityEngine) -> Vec<usize> {
    let mut result = vec![engine.working_memory.capacity(), engine.semantic_rules.capacity(), engine.scars.capacity()];
    for frame in &engine.working_memory {
        result.push(frame.active_hypothesis.as_ref().map_or(0, String::capacity));
    }
    for rule in &engine.semantic_rules { result.push(rule.pattern.capacity()); result.push(rule.source_cycles.capacity()); }
    for scar in &engine.scars {
        result.extend([scar.lesson.capacity(), scar.evidence.capacity(),
            scar.source_hypothesis.as_ref().map_or(0, String::capacity),
            scar.modification_type.as_ref().map_or(0, String::capacity)]);
    }
    result
}

// Direct native fields are the oracle, not the production encoder/comparator.
// The derived clone is used only as independent expected VALUES; capacities
// are observed separately because ordinary Clone need not preserve them.
fn assert_values(actual: &ContinuityEngine, expected: &ContinuityEngine) {
    assert_eq!(actual.max_working_memory, expected.max_working_memory);
    assert_eq!(actual.max_rules, expected.max_rules);
    assert_eq!(actual.next_rule_id, expected.next_rule_id);
    assert_eq!(actual.max_scars, expected.max_scars);
    assert_eq!(actual.last_extraction_cycle, expected.last_extraction_cycle);
    assert_eq!(actual.extraction_interval, expected.extraction_interval);
    assert_eq!(actual.total_frames_stored, expected.total_frames_stored);
    assert_eq!(actual.journal_path, expected.journal_path);
    assert_eq!(actual.working_memory.len(), expected.working_memory.len());
    for (a, e) in actual.working_memory.iter().zip(&expected.working_memory) {
        assert_eq!((a.cycle, a.h_hash, a.timestamp), (e.cycle, e.h_hash, e.timestamp));
        assert_eq!(a.active_hypothesis, e.active_hypothesis);
        assert_eq!([a.prediction_error.to_bits(), a.score.to_bits(), a.myelin.to_bits(), a.learning_rate.to_bits()],
            [e.prediction_error.to_bits(), e.score.to_bits(), e.myelin.to_bits(), e.learning_rate.to_bits()]);
    }
    assert_eq!(actual.semantic_rules.len(), expected.semantic_rules.len());
    for (a, e) in actual.semantic_rules.iter().zip(&expected.semantic_rules) {
        assert_eq!((a.id, &a.pattern, a.confidence.to_bits(), a.times_confirmed, a.times_violated,
            &a.source_cycles, a.created_cycle, a.last_checked_cycle),
            (e.id, &e.pattern, e.confidence.to_bits(), e.times_confirmed, e.times_violated,
            &e.source_cycles, e.created_cycle, e.last_checked_cycle));
    }
    assert_eq!(actual.scars.len(), expected.scars.len());
    for (a, e) in actual.scars.iter().zip(&expected.scars) {
        assert_eq!((&a.lesson, &a.evidence, &a.severity, a.created_cycle,
            &a.source_hypothesis, &a.modification_type, a.was_positive),
            (&e.lesson, &e.evidence, &e.severity, e.created_cycle,
            &e.source_hypothesis, &e.modification_type, e.was_positive));
    }
}

fn section(checkpoint: &C1ContinuityCheckpoint) -> Vec<u8> {
    let mut bytes = vec![0; checkpoint.image_bytes().unwrap()];
    checkpoint.canonical_bytes(&mut bytes).unwrap();
    bytes
}

#[test]
fn nonempty_native_evictions_and_rule_change_restore_every_declared_value() {
    let mut engine = fixture();
    let original = &*engine as *const ContinuityEngine;
    let expected = (*engine).clone();
    let expected_capacities = capacities(&engine);
    assert_eq!(head(&engine.working_memory), Ok(7));
    let needs = checkpoint_needs(&engine).unwrap();
    let checkpoint = C1ContinuityCheckpoint::capture_at_c93(&engine, 93, needs.heap_request).unwrap();
    let bytes = section(&checkpoint);
    assert_eq!(bytes.len(), needs.image_bytes);
    assert_values(&engine, &expected); // capture was an observation
    assert_eq!(capacities(&engine), expected_capacities);

    engine.store_frame(ContextFrame { cycle: 94, h_hash: 77, prediction_error: 1.5,
        score: -0.5, myelin: 0.005, learning_rate: 0.001,
        active_hypothesis: Some("changed history".into()), timestamp: 9999 });
    engine.extract_rules(94);
    engine.scar("new critical", "new evidence", ScarSeverity::Critical, 94,
        Some("new hypothesis"), Some("new modification"), false);
    assert_eq!(engine.total_frames_stored, expected.total_frames_stored + 1);
    assert_ne!(engine.working_memory.front().unwrap().cycle, expected.working_memory.front().unwrap().cycle);
    assert_eq!(engine.semantic_rules[0].times_confirmed, expected.semantic_rules[0].times_confirmed + 1);
    assert_eq!(engine.scars[0].lesson, "old major");
    assert_eq!(checkpoint.verify_c93(&engine, 93), Err(C1ContinuityFault::Values));
    let staged = checkpoint.prepare_restore(&bytes, needs.heap_request).unwrap();
    staged.bind_to(&mut engine, 95).unwrap().commit().unwrap();
    assert!(std::ptr::eq(original, &*engine));
    assert_values(&engine, &expected);
    assert_eq!(capacities(&engine), expected_capacities);
    assert_eq!(head(&engine.working_memory), Ok(7));
    checkpoint.verify_c93(&engine, 93).unwrap();
    assert_eq!(section(&checkpoint), bytes); // immutable baseline was not recaptured
}

#[test]
fn current_frame_observes_native_changes_without_modifying_live_or_baseline() {
    let mut engine = fixture();
    let needs = checkpoint_needs(&engine).unwrap();
    let checkpoint = C1ContinuityCheckpoint::capture_at_c93(&engine, 93, needs.heap_request).unwrap();
    let saved = section(&checkpoint);
    engine.total_frames_stored += 1;
    let expected = (*engine).clone();
    let caps = capacities(&engine);
    let mut first = vec![0; checkpoint.current_frame_bytes(&engine).unwrap()];
    let mut second = vec![0; first.len()];
    let mut id1 = [0]; let mut id2 = [0];
    checkpoint.current_frame(&engine, &mut first, &mut id1).unwrap();
    checkpoint.current_frame(&engine, &mut second, &mut id2).unwrap();
    assert_eq!(first, second); assert_eq!(id1, id2);
    assert_eq!(id1, [&*engine as *const ContinuityEngine as usize]);
    assert_eq!(&first[first.len() - saved.len()..], saved.as_slice());
    assert_ne!(&first[32..32 + saved.len()], saved.as_slice());
    assert_values(&engine, &expected); assert_eq!(capacities(&engine), caps);
    assert_eq!(section(&checkpoint), saved);
}

#[test]
fn damaged_trailing_or_truncated_image_cannot_change_the_native_owner() {
    let engine = fixture();
    let expected = (*engine).clone();
    let needs = checkpoint_needs(&engine).unwrap();
    let checkpoint = C1ContinuityCheckpoint::capture_at_c93(&engine, 93, needs.heap_request).unwrap();
    let bytes = section(&checkpoint);
    for i in [0, 8, 24, bytes.len() - 1] {
        let mut bad = bytes.clone(); bad[i] ^= 0x80;
        assert!(matches!(checkpoint.prepare_restore(&bad, needs.heap_request), Err(C1ContinuityFault::Image)));
    }
    let mut trailing = bytes.clone(); trailing.push(0);
    assert!(matches!(checkpoint.prepare_restore(&trailing, needs.heap_request), Err(C1ContinuityFault::Image)));
    assert!(matches!(checkpoint.prepare_restore(&bytes[..bytes.len()-1], needs.heap_request), Err(C1ContinuityFault::Image)));
    assert_values(&engine, &expected);
}

#[test]
fn grants_foreign_slots_and_wrong_cycles_are_not_restore_authority() {
    let mut engine = fixture();
    let mut foreign = fixture();
    let needs = checkpoint_needs(&engine).unwrap();
    assert!(matches!(C1ContinuityCheckpoint::capture_at_c93(&engine, 93, needs.heap_request-1), Err(C1ContinuityFault::Grant)));
    assert!(matches!(C1ContinuityCheckpoint::capture_at_c93(&engine, 92, needs.heap_request), Err(C1ContinuityFault::Cycle)));
    let checkpoint = C1ContinuityCheckpoint::capture_at_c93(&engine, 93, needs.heap_request).unwrap();
    let bytes = section(&checkpoint);
    assert!(matches!(checkpoint.prepare_restore(&bytes, needs.heap_request-1), Err(C1ContinuityFault::Grant)));
    assert!(matches!(checkpoint.prepare_restore(&bytes, LIMIT+1), Err(C1ContinuityFault::Grant)));
    assert!(matches!(checkpoint.prepare_restore(&bytes, needs.heap_request).unwrap().bind_to(&mut foreign, 95), Err(C1ContinuityFault::Owner)));
    assert!(matches!(checkpoint.prepare_restore(&bytes, needs.heap_request).unwrap().bind_to(&mut engine, 94), Err(C1ContinuityFault::Cycle)));
}

#[test]
fn post_write_comparison_detects_injected_staging_corruption() {
    let mut engine = fixture();
    let needs = checkpoint_needs(&engine).unwrap();
    let checkpoint = C1ContinuityCheckpoint::capture_at_c93(&engine, 93, needs.heap_request).unwrap();
    let bytes = section(&checkpoint);
    let mut staged = checkpoint.prepare_restore(&bytes, needs.heap_request).unwrap();
    staged.values.next_rule_id += 1; // test-only fault; no production mutation accessor
    assert_eq!(staged.bind_to(&mut engine, 95).unwrap().commit(), Err(C1ContinuityFault::Values));
    // The connected common commit must latch this error. This component has
    // no native continuation API and does not claim a full controller test.
    assert_eq!(checkpoint.verify_c93(&engine, 93), Err(C1ContinuityFault::Values));
    assert_eq!(section(&checkpoint), bytes);
}

#[test]
fn journal_presence_and_unknown_empty_head_are_not_repaired() {
    let mut engine = fixture();
    engine.journal_path = Some(std::path::PathBuf::from("c1-must-never-open"));
    assert!(matches!(checkpoint_needs(&engine), Err(C1ContinuityFault::JournalPresent)));
    assert!(engine.journal_path.is_some());
    let empty = ContinuityEngine::new();
    assert!(matches!(checkpoint_needs(&empty), Err(C1ContinuityFault::UnknownEmptyHead)));
}

#[test]
fn c1_persistence_entries_reject_with_the_declared_fault() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let mut engine = fixture();
    let path = std::path::Path::new("c1-must-never-open");
    // This checks the typed rejection, not filesystem syscalls. The ordering
    // before any I/O remains a separately inspected source obligation.
    let faults = [
        catch_unwind(AssertUnwindSafe(|| engine.save(path))).err().expect("expected typed panic"),
        catch_unwind(AssertUnwindSafe(|| ContinuityEngine::load(path))).err().expect("expected typed panic"),
        catch_unwind(AssertUnwindSafe(|| engine.import_panic_scars_from_disk(93))).err().expect("expected typed panic"),
        catch_unwind(|| ContinuityEngine::new().with_journal(path.to_path_buf())).err().expect("expected typed panic"),
    ];
    for fault in faults {
        assert_eq!(fault.downcast_ref::<C1ContinuityFault>(),
            Some(&C1ContinuityFault::PersistenceForbidden));
    }
}
