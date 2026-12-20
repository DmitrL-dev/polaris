//! Prepared source fixtures, NOT_RUN. No native Cell/Organism constructor,
//! forward or run_cycle. Manual tiny Cell and snapshot literals only.
//! Tagger::default may seed a hasher if these fixtures are later executed.
//! Fixture-owned wire Vec copies are not the proposed full checkpoint writer.
mod replay_tests;
use super::*;
use super::super::ForwardSnapshot;
use ndarray::{Array1, Array2};
use std::collections::VecDeque;
use crate::synaptic_tagging::{SynapticTagger, TagReason};

fn snapshot(value: f32) -> ForwardSnapshot {
    ForwardSnapshot { input_mixed: Array1::from_vec(vec![value, -0.0]),
        gate: Array1::from_vec(vec![value, 1.0]), candidate: Array1::from_vec(vec![value, 2.0]),
        h_prev: Array1::from_vec(vec![value, f32::from_bits(0x7fc01234)]) }
}
fn cell() -> Box<PolarRecurrentCell> {
    let mut history = VecDeque::with_capacity(5);
    for _ in 0..3 { history.push_back(snapshot(0.0)); history.pop_front(); }
    history.push_back(snapshot(7.0));
    let mut accuracy = VecDeque::with_capacity(4);
    for _ in 0..2 { accuracy.push_back(0.0); accuracy.pop_front(); }
    accuracy.push_back(-0.0);
    let mut tagger = SynapticTagger::default();
    tagger.tag(0, 0, TagReason::Manual, 93);
    Box::new(PolarRecurrentCell {
        d_model: 2, n_dir: 0, dir_mix: vec![], gate_bias: Array1::zeros(2),
        w_input: Array2::zeros((2, 2)), w_recurrent: Array2::zeros((2, 2)),
        sigma2_input: Array2::zeros((2, 2)), sigma2_recurrent: Array2::zeros((2, 2)),
        myelin: Array2::zeros((2, 2)), prediction_error: 0.0, learning_rate: 0.1,
        h: Array1::zeros(2), eligibility_trace: Array2::zeros((2, 2)), last_input: Array1::zeros(2),
        bptt_history: history, bptt_k: 1, neural_hunger: 0.5, hunger_log_counter: 7,
        recent_accuracy: accuracy, max_recent_accuracy: 1,
        associative_memory: Array2::zeros((1, 2)), memory_size: 1, memory_ptr: 0,
        predicted_next_h: Array1::zeros(2), self_state: Array1::zeros(2), self_alpha: 0.1,
        tagger, learning_rate_mod: 1.0, myelin_sum_cache: std::cell::Cell::new(None),
        c1_bptt: Default::default(),
    })
}
fn capture(live: &mut PolarRecurrentCell) -> C1CellCheckpoint {
    let needs = checkpoint_needs(live).unwrap();
    C1CellCheckpoint::capture_at_c93(live, 93, needs.baseline_heap_request,
        needs.checkpoint_storage_request).unwrap()
}
fn wire(checkpoint: &C1CellCheckpoint) -> [Vec<u8>; 5] {
    let parts = checkpoint.sections();
    [parts.header.to_vec(), parts.values.to_vec(), parts.tagger.to_vec(),
        parts.accuracy.to_vec(), parts.bptt.to_vec()]
}
fn sections(wire: &[Vec<u8>; 5]) -> C1CellSections<'_> {
    C1CellSections { header: &wire[0], values: &wire[1], tagger: &wire[2],
        accuracy: &wire[3], bptt: &wire[4] }
}
fn cycles(checkpoint: &mut C1CellCheckpoint, live: &mut PolarRecurrentCell, pushes: usize) {
    for cycle in 94..=95 {
        checkpoint.begin_cycle(live, cycle).unwrap();
        for index in 0..pushes {
            c1_bptt::native_push(live, snapshot((cycle + index) as f32)).unwrap();
        }
        checkpoint.update_neural_hunger(live, cycle, cycle as f32 / 100.0, 0.0, 0).unwrap();
        checkpoint.finish_cycle(live, cycle).unwrap();
    }
}
fn bptt_facts(live: &PolarRecurrentCell) -> Vec<(usize, Vec<u32>)> {
    live.bptt_history.iter().flat_map(|s| [&s.input_mixed, &s.gate, &s.candidate, &s.h_prev])
        .map(|a| (a.as_ptr() as usize, a.iter().map(|v| v.to_bits()).collect())).collect()
}
fn accuracy_facts(live: &PolarRecurrentCell) -> (usize, usize, usize, Vec<u32>) {
    let q = &live.recent_accuracy;
    (q.capacity(), q.as_slices().0.as_ptr() as usize, q.as_slices().1.as_ptr() as usize,
        q.iter().map(|v| v.to_bits()).collect())
}
fn observed(live: &PolarRecurrentCell) -> (Vec<(usize, Vec<u32>)>, (usize, usize, usize, Vec<u32>), u64, usize) {
    (bptt_facts(live), accuracy_facts(live), live.hunger_log_counter, live.tagger.active_tag_count())
}

#[test]
fn all_native_sections_restore_on_the_same_cell_and_route_stays_closed() {
    for pushes in [0, 2] {
        let mut live = cell(); let owner = &*live as *const PolarRecurrentCell;
        let old_bptt = bptt_facts(&live); let old_accuracy = accuracy_facts(&live);
        let mut checkpoint = capture(&mut live); let wire = wire(&checkpoint);
        cycles(&mut checkpoint, &mut live, pushes);
        live.tagger.tag(1, 1, TagReason::Eureka, 95);
        live.gate_bias.fill(1.0); live.h.fill(2.0); live.last_input.fill(3.0);
        live.predicted_next_h.fill(4.0); live.self_state.fill(5.0);
        live.w_input.fill(6.0); live.w_recurrent.fill(7.0); live.sigma2_input.fill(8.0);
        live.sigma2_recurrent.fill(9.0); live.myelin.fill(10.0);
        live.eligibility_trace.fill(11.0); live.associative_memory.fill(12.0);
        live.dir_mix.push(Array2::zeros((2, 2)));
        live.d_model = 9; live.n_dir = 1; live.memory_size = 3; live.memory_ptr = 2;
        live.prediction_error = 0.7; live.learning_rate = 0.8; live.self_alpha = 0.9;
        live.learning_rate_mod = 1.2; live.myelin_sum_cache.set(Some(-0.0));
        let grant = checkpoint.needs().restore_heap_request;
        checkpoint.prepare_restore(sections(&wire), grant).unwrap()
            .bind_to(&mut live, 95).unwrap().commit_cell_only().unwrap();
        assert!(std::ptr::eq(owner, &*live));
        checkpoint.values.matches_current(&live).unwrap();
        checkpoint.tagger.matches_current(&live.tagger).unwrap();
        assert_eq!(bptt_facts(&live), old_bptt);
        assert_eq!(accuracy_facts(&live), old_accuracy);
        assert_eq!(checkpoint.begin_cycle(&live, 94), Err(C1CellFault::Phase));
    }
}

#[test]
fn each_wire_section_mismatch_poison_is_sticky_without_native_writes() {
    for section in 0..5 {
        let mut live = cell(); let mut checkpoint = capture(&mut live);
        let mut wire = wire(&checkpoint); cycles(&mut checkpoint, &mut live, 2);
        let before = observed(&live); wire[section][0] ^= 1;
        let grant = checkpoint.needs().restore_heap_request;
        assert!(matches!(checkpoint.prepare_restore(sections(&wire), grant), Err(C1CellFault::Image)));
        assert_eq!(observed(&live), before);
        assert_eq!(checkpoint.first_fault(), Some(C1CellFault::Image));
        assert!(matches!(checkpoint.prepare_restore(sections(&wire), grant), Err(C1CellFault::Image)));
    }
}

#[test]
fn aggregate_capture_grant_rejects_before_native_state_changes() {
    let mut live = cell(); let before = observed(&live); let needs = checkpoint_needs(&live).unwrap();
    assert!(matches!(C1CellCheckpoint::capture_at_c93(&mut live, 93,
        needs.baseline_heap_request - 1, needs.checkpoint_storage_request), Err(C1CellFault::Grant)));
    assert_eq!(observed(&live), before);
}

#[test]
fn short_stage_grant_is_terminal_without_native_writes() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let wire = wire(&checkpoint);
    cycles(&mut checkpoint, &mut live, 2); let before = observed(&live);
    let grant = checkpoint.needs().restore_heap_request - 1;
    assert!(matches!(checkpoint.prepare_restore(sections(&wire), grant), Err(C1CellFault::Grant)));
    assert_eq!(checkpoint.first_fault(), Some(C1CellFault::Grant));
    assert_eq!(observed(&live), before);
}

#[test]
fn abandoned_stage_never_binds_and_forbids_retry() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let wire = wire(&checkpoint);
    cycles(&mut checkpoint, &mut live, 2); let before = observed(&live);
    let grant = checkpoint.needs().restore_heap_request;
    drop(checkpoint.prepare_restore(sections(&wire), grant).unwrap());
    assert_eq!(checkpoint.first_fault(), Some(C1CellFault::AbandonedPrepare));
    assert_eq!(observed(&live), before);
    assert!(matches!(checkpoint.prepare_restore(sections(&wire), grant), Err(C1CellFault::AbandonedPrepare)));
}

#[test]
fn abandoned_binding_never_commits_and_forbids_retry() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let wire = wire(&checkpoint);
    cycles(&mut checkpoint, &mut live, 2); let before = observed(&live);
    let grant = checkpoint.needs().restore_heap_request;
    drop(checkpoint.prepare_restore(sections(&wire), grant).unwrap().bind_to(&mut live, 95).unwrap());
    assert_eq!(checkpoint.first_fault(), Some(C1CellFault::AbandonedBinding));
    assert_eq!(observed(&live), before);
}

#[test]
fn wrong_target_rejects_before_disjoint_native_binding() {
    let mut live = cell(); let mut other = cell(); let mut checkpoint = capture(&mut live);
    let wire = wire(&checkpoint); cycles(&mut checkpoint, &mut live, 2);
    let before = (observed(&live), observed(&other)); let grant = checkpoint.needs().restore_heap_request;
    assert!(matches!(checkpoint.prepare_restore(sections(&wire), grant).unwrap()
        .bind_to(&mut other, 95), Err(C1CellFault::Owner)));
    assert_eq!((observed(&live), observed(&other)), before);
}

#[test]
fn late_bptt_failure_drops_prepared_accuracy_without_native_commit() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let wire = wire(&checkpoint);
    cycles(&mut checkpoint, &mut live, 2);
    live.bptt_history.front_mut().unwrap().gate[0] = -9.0;
    let before = observed(&live); let grant = checkpoint.needs().restore_heap_request;
    assert!(matches!(checkpoint.prepare_restore(sections(&wire), grant).unwrap()
        .bind_to(&mut live, 95), Err(C1CellFault::Bptt(_))));
    assert!(matches!(checkpoint.first_fault(), Some(C1CellFault::Bptt(_))));
    assert_eq!(observed(&live), before);
}

#[test]
fn missing_hunger_update_blocks_finish_and_future_cycles() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    checkpoint.begin_cycle(&live, 94).unwrap(); let before = observed(&live);
    assert_eq!(checkpoint.finish_cycle(&live, 94), Err(C1CellFault::Phase));
    assert_eq!(checkpoint.begin_cycle(&live, 95), Err(C1CellFault::Phase));
    assert_eq!(observed(&live), before);
}

#[test]
fn duplicate_hunger_is_rejected_before_another_native_update() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    checkpoint.begin_cycle(&live, 94).unwrap();
    checkpoint.update_neural_hunger(&mut live, 94, 0.1, 0.0, 0).unwrap();
    let before = observed(&live);
    assert_eq!(checkpoint.update_neural_hunger(&mut live, 94, 0.2, 0.0, 0), Err(C1CellFault::Phase));
    assert_eq!(observed(&live), before);
}

#[test]
fn interrupted_commit_guard_is_terminal_and_preserves_first_fault() {
    let mut state = State::new(); state.phase = Phase::Complete; state.completed_cycle = 95;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = state.begin_prepare().unwrap();
        guard.transition(Phase::Preparing, Phase::Prepared).unwrap();
        guard.transition(Phase::Prepared, Phase::Committing).unwrap();
        panic!("synthetic interruption; no native target");
    }));
    assert!(result.is_err());
    assert_eq!(state.first_fault, Some(C1CellFault::InterruptedCommit));
    assert_eq!(state.poison(C1CellFault::Image), C1CellFault::InterruptedCommit);
}

#[test]
fn framing_and_checked_arithmetic_do_not_hide_native_control_or_overflow() {
    let image = section_header([11, 22, ACCURACY_IMAGE_BYTES, 44]);
    assert_eq!(&image[..8], b"C1CTX001");
    assert_eq!(&image[8..16], &29_u64.to_le_bytes());
    assert_eq!(&image[16..24], &1_u64.to_le_bytes());
    assert_eq!(&image[40..48], &(ACCURACY_IMAGE_BYTES as u64).to_le_bytes());
    assert_eq!(image.len(), 56);
    assert_eq!(bounded(MAX_HEAP - 1, 1, MAX_HEAP), Ok(MAX_HEAP));
    assert_eq!(bounded(MAX_HEAP, 1, MAX_HEAP), Err(C1CellFault::Grant));
    assert_eq!(plus(usize::MAX, 1), Err(C1CellFault::Overflow));
}

// Prepared current-frame definitions NOT_RUN. Actual component routes and
// manual Cell only. No Organism/root-cycle observation or whole sham proof.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_cell_frame_reads_four_live_sections_at_each_supported_boundary() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    let saved = wire(&checkpoint);
    let initial_length = checkpoint.current_values_frame_bytes(&live, 93).unwrap();
    let mut initial = vec![0; initial_length];
    {
        let frame = checkpoint.current_values_frame(&live, 93, &mut initial).unwrap();
        assert_eq!(frame.header, saved[0].as_slice());
        assert_eq!(frame.values, saved[1].as_slice());
        assert_eq!(frame.tagger, saved[2].as_slice());
        assert_eq!(frame.accuracy, saved[3].as_slice());
        assert_eq!(frame.bptt, saved[4].as_slice());
        assert_eq!(frame.control, C1CellControlSnapshot { phase: C1CellControlPhase::Ready,
            completed_cycle: 93, active_cycle: 0, first_fault: None, branch_ordinal: 0 });
    }
    for cycle in 94..=95 {
        checkpoint.begin_cycle(&live, cycle).unwrap();
        c1_bptt::native_push(&mut live, snapshot(cycle as f32)).unwrap();
        checkpoint.update_neural_hunger(&mut live, cycle, 0.25, 0.0, 0).unwrap();
        checkpoint.finish_cycle(&live, cycle).unwrap();
        let bits = if cycle == 94 { 0x7fc1_2345 } else { 0x7fa1_2345 };
        live.prediction_error = f32::from_bits(bits);
        live.tagger.tag(8, cycle, TagReason::Manual, cycle);
        let native = observed(&live);
        let control = checkpoint.current_control_snapshot();
        let length = checkpoint.current_values_frame_bytes(&live, cycle).unwrap();
        let mut output = vec![0xaa; length];
        for _ in 0..2 {
            let frame = checkpoint.current_values_frame(&live, cycle, &mut output).unwrap();
            let lengths = [frame.values.len(), frame.tagger.len(), frame.accuracy.len(), frame.bptt.len()];
            assert_eq!(frame.header, section_header(lengths).as_slice());
            assert_eq!(&frame.values[64..68], &bits.to_le_bytes());
            assert_ne!(frame.values, saved[1].as_slice());
            assert_ne!(frame.tagger, saved[2].as_slice());
            assert_ne!(frame.accuracy, saved[3].as_slice());
            assert_ne!(frame.bptt, saved[4].as_slice());
            assert_eq!(frame.accuracy, checkpoint.accuracy.current_image(&live,
                if cycle == 94 { C1CellReadBoundary::Ready94 } else { C1CellReadBoundary::Complete95 }, 0).unwrap().as_slice());
            assert_eq!(frame.control, control);
            assert_eq!(frame.control.completed_cycle, cycle);
            assert_eq!(frame.control.active_cycle, 0);
            assert_eq!(frame.control.phase, if cycle == 94 { C1CellControlPhase::Ready } else { C1CellControlPhase::Complete });
            assert_eq!(observed(&live), native);
            assert_eq!(wire(&checkpoint), saved);
        }
    }
    let grant = checkpoint.needs().restore_heap_request;
    checkpoint.prepare_restore(sections(&saved), grant).unwrap()
        .bind_to(&mut live, 95).unwrap().commit_cell_only().unwrap();
    let length = checkpoint.current_values_frame_bytes(&live, 93).unwrap();
    let mut output = vec![0; length];
    let frame = checkpoint.current_values_frame(&live, 93, &mut output).unwrap();
    assert_eq!(frame.header, saved[0].as_slice());
    assert_eq!(frame.values, saved[1].as_slice()); assert_eq!(frame.tagger, saved[2].as_slice());
    assert_eq!(frame.accuracy, saved[3].as_slice()); assert_eq!(frame.bptt, saved[4].as_slice());
    assert_eq!(frame.control.phase, C1CellControlPhase::Committed);
    assert_eq!(frame.control.completed_cycle, 95);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_cell_frame_refuses_lengths_owner_and_illegal_boundary_before_output() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let foreign = cell();
    let length = checkpoint.current_values_frame_bytes(&live, 93).unwrap();
    let saved = wire(&checkpoint); let controls = checkpoint.current_control_snapshot();
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert!(matches!(checkpoint.current_values_frame(&live, 93, &mut output), Err(C1CellFault::Image)));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0x5a; length];
    assert!(matches!(checkpoint.current_values_frame(&foreign, 93, &mut output), Err(C1CellFault::Owner)));
    for cycle in [0, 92, 94, 95, 96, usize::MAX] {
        assert!(matches!(checkpoint.current_values_frame(&live, cycle, &mut output), Err(C1CellFault::Cycle)));
    }
    checkpoint.state.branch_ordinal = 8;
    assert!(matches!(checkpoint.current_values_frame(&live, 93, &mut output), Err(C1CellFault::Cycle)));
    assert_eq!(checkpoint.state.branch_ordinal, 8); checkpoint.state.branch_ordinal = 0;
    checkpoint.begin_cycle(&live, 94).unwrap();
    let active = checkpoint.current_control_snapshot();
    assert!(matches!(checkpoint.current_values_frame(&live, 94, &mut output), Err(C1CellFault::Cycle)));
    assert_eq!(checkpoint.current_control_snapshot(), active);
    assert_ne!(active, controls);
    assert!(output.iter().all(|&byte| byte == 0x5a));
    assert_eq!(wire(&checkpoint), saved);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_cell_control_snapshot_preserves_all_raw_fields_and_actual_phase() {
    let mut live = cell(); let mut checkpoint = capture(&mut live);
    for (phase, expected) in [(Phase::Ready, C1CellControlPhase::Ready),
        (Phase::Active, C1CellControlPhase::Active), (Phase::Updated, C1CellControlPhase::Updated),
        (Phase::Complete, C1CellControlPhase::Complete), (Phase::Preparing, C1CellControlPhase::Preparing),
        (Phase::Prepared, C1CellControlPhase::Prepared), (Phase::Committing, C1CellControlPhase::Committing),
        (Phase::Committed, C1CellControlPhase::Committed), (Phase::Poisoned, C1CellControlPhase::Poisoned)] {
        // Deliberate private controls are synthetic raw-snapshot setup, not a reachable-state claim.
        checkpoint.state.phase = phase; checkpoint.state.completed_cycle = 17;
        checkpoint.state.active_cycle = 23; checkpoint.state.branch_ordinal = usize::MAX;
        for fault in [None, Some(C1CellFault::Image)] {
            checkpoint.state.first_fault = fault;
            let snapshot = checkpoint.current_control_snapshot();
            assert_eq!(snapshot, C1CellControlSnapshot { phase: expected, completed_cycle: 17,
                active_cycle: 23, first_fault: fault, branch_ordinal: usize::MAX });
            assert_eq!(checkpoint.state.phase, phase);
            assert_eq!(checkpoint.state.first_fault, fault);
            if phase == Phase::Poisoned && fault.is_none() {
                assert_eq!(checkpoint.first_fault(), Some(C1CellFault::InterruptedOperation));
                assert_eq!(snapshot.first_fault, None); // Stored, not synthesized fault.
            }
        }
    }
}

// Prepared BPTT-control delegates NOT_RUN. Manual Cell only; Retained native
// integration and external admission are not represented by these fixtures.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_cell_bptt_control_delegate_preserves_all_four_boundaries() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let saved = wire(&checkpoint);
    for actual in [93usize, 94, 95] {
        if actual != 93 {
            checkpoint.begin_cycle(&live, actual).unwrap();
            c1_bptt::native_push(&mut live, snapshot(actual as f32)).unwrap();
            checkpoint.update_neural_hunger(&mut live, actual, 0.94, 0.0, 0).unwrap();
            checkpoint.finish_cycle(&live, actual).unwrap();
        }
        let before = observed(&live); let common = checkpoint.current_control_snapshot();
        let mut output = vec![0xa5; checkpoint.current_bptt_control_frame_bytes(&live, actual).unwrap()];
        let first; let identities;
        {
            let frame = checkpoint.current_bptt_control_frame(&live, actual, &mut output).unwrap();
            assert_eq!(&frame.bytes[..8], b"C1BPC001"); assert_eq!(&frame.bytes[8..16], &3u64.to_le_bytes());
            first = frame.bytes.to_vec(); identities = frame.identities;
            assert_eq!(identities.route_owner, &*live as *const PolarRecurrentCell as usize);
        }
        let again = checkpoint.current_bptt_control_frame(&live, actual, &mut output).unwrap();
        assert_eq!(again.bytes, first); assert_eq!(again.identities, identities);
        assert_eq!(checkpoint.current_control_snapshot(), common); assert_eq!(observed(&live), before);
    }
    let grant = checkpoint.needs().restore_heap_request;
    checkpoint.prepare_restore(sections(&saved), grant).unwrap().bind_to(&mut live, 95).unwrap().commit_cell_only().unwrap();
    let common = checkpoint.current_control_snapshot();
    let mut output = vec![0; checkpoint.current_bptt_control_frame_bytes(&live, 93).unwrap()];
    checkpoint.current_bptt_control_frame(&live, 93, &mut output).unwrap();
    assert_eq!(checkpoint.current_control_snapshot(), common); assert_eq!(common.phase, C1CellControlPhase::Committed);
}
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_cell_bptt_control_delegate_refuses_foreign_cycle_size_and_active_phase() {
    let mut live = cell(); let mut checkpoint = capture(&mut live); let foreign = cell();
    let length = checkpoint.current_bptt_control_frame_bytes(&live, 93).unwrap(); let before = observed(&live);
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert!(checkpoint.current_bptt_control_frame(&live, 93, &mut output).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    let mut output = vec![0x5a; length];
    assert_eq!(checkpoint.current_bptt_control_frame(&foreign, 93, &mut output).err(), Some(C1CellFault::Owner));
    for actual in [0, 92, 94, 95, 96] {
        assert_eq!(checkpoint.current_bptt_control_frame(&live, actual, &mut output).err(), Some(C1CellFault::Cycle));
    }
    checkpoint.begin_cycle(&live, 94).unwrap();
    assert!(checkpoint.current_bptt_control_frame(&live, 94, &mut output).is_err());
    assert!(output.iter().all(|&b| b == 0x5a)); assert_eq!(observed(&live), before);
}

// Prepared composed controls NOT_RUN. No new composed outstanding-borrow case:
// the private BPTT slot remains frozen; its existing direct fixture is reference
// only NOT_RUN. The composed propagation edge is a source-review obligation.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod remaining_control_frames {
    use super::*;
    use crate::cell::c1_transaction::control_frame::fixture_support::Reader;

    fn decode(cp: &C1CellCheckpoint,live: &PolarRecurrentCell,actual:usize,
        saved:&[Vec<u8>;5],frame:&C1CellCurrentControls<'_>) {
        let mut h=Reader::new(frame.header); assert_eq!(h.take(8),b"C1CCP001"); assert_eq!(h.word(),7);
        assert_eq!(h.word(),frame.declared.len()); assert_eq!(h.word(),frame.bptt.bytes.len()); h.done();
        assert_eq!(&frame.bptt.bytes[..8],b"C1BPC001");
        assert_eq!(&frame.bptt.bytes[8..16],&3u64.to_le_bytes());
        let mut r=Reader::new(frame.declared); let common=cp.current_control_snapshot();
        assert_eq!(r.word(),actual);
        let phase=match common.phase { C1CellControlPhase::Ready=>1,C1CellControlPhase::Active=>2,
            C1CellControlPhase::Updated=>3,C1CellControlPhase::Complete=>4,C1CellControlPhase::Preparing=>5,
            C1CellControlPhase::Prepared=>6,C1CellControlPhase::Committing=>7,C1CellControlPhase::Committed=>8,C1CellControlPhase::Poisoned=>9 };
        assert_eq!(r.byte(),phase); assert_eq!(r.word(),common.completed_cycle); assert_eq!(r.word(),common.active_cycle);
        assert_eq!(r.byte(),0); assert_eq!(r.word(),common.branch_ordinal); assert_eq!(frame.control,common);
        let n=cp.needs(); let v=n.values; let t=n.tagger; let b=n.bptt;
        for value in [v.array_storage_bytes,v.direction_vector_bytes,v.image_bytes,v.baseline_heap_request,
            v.restore_heap_request,v.baseline_inline_bytes,v.staged_inline_bytes,v.bound_inline_bytes,v.checkpoint_storage_request,
            t.table_request_bound,t.capture_vector_request,t.image_bytes,t.baseline_request_bound,t.staging_request_bound,
            b.baseline_image_bytes,b.arena_bytes,b.state_box_bytes,b.retained_payload_reserve_bytes,b.baseline_heap_request,
            b.route_inline_bytes,b.additional_cell_slot_inline_bytes,b.bound_inline_bytes,b.checkpoint_storage_request,
            b.original_queue_slot_bytes,b.original_payload_storage_bytes,
            n.baseline_heap_request,n.restore_heap_request,n.baseline_inline_bytes,n.checkpoint_storage_request] { assert_eq!(r.word(),value); }
        assert_eq!(r.word(),saved[0].len()); assert_eq!(r.take(saved[0].len()),saved[0].as_slice());
        assert_eq!(r.word(),saved[3].len()); assert_eq!(r.take(saved[3].len()),saved[3].as_slice());
        assert_eq!(r.take(8),b"C1ACP001");
        for value in [live.recent_accuracy.capacity(),1,1,live.recent_accuracy.len()] { assert_eq!(r.word(),value); }
        let mut baseline=Reader::new(&saved[3][32..]);
        for _ in 0..100 { assert_eq!(r.bits(),baseline.bits()); } baseline.done();
        let native:Vec<u32>=live.recent_accuracy.iter().map(|v|v.to_bits()).collect();
        for i in 0..100 { assert_eq!(r.bits(),native.get(i).copied().unwrap_or(0)); }
        let used=if actual==93 {0} else {actual-93};
        for index in 0..2 {
            assert_eq!(r.byte(),u8::from(index<used));
            if index<used {
                assert_eq!(r.word(),1); assert_eq!(r.bits(),((94+index) as f32/100.0).to_bits());
                assert_eq!(r.byte(),1);
                assert_eq!(r.bits(),if index==0 {0x80000000} else {(0.94f32).to_bits()});
            }
        }
        assert_eq!(r.word(),used); assert_eq!(r.word(),common.completed_cycle);
        assert_eq!(r.word(),if actual==93 {0} else {actual});
        assert_eq!(r.byte(),if actual==95 {4} else if common.phase==C1CellControlPhase::Committed {6} else {1});
        assert_eq!(r.byte(),0); assert_eq!(r.word(),common.branch_ordinal);
        // Leaf-specific decoders above cover each retained graph in detail;
        // here their lengths and inclusion in the composition are independent.
        for (magic,words) in [(b"C1VCP001",9),(b"C1TCP001",5)] {
            assert_eq!(r.take(8),magic); for _ in 0..words { r.word(); }
            let image_len=r.word(); let image_cap=r.word(); assert!(image_cap>=image_len);
            r.take(image_len); let graph_len=r.word(); assert_eq!(graph_len,image_len); r.take(graph_len);
        }
        r.done(); assert_eq!(frame.identity_words.len(),45); // dir_mix=0, saved Tagger entries=1.
        for (index,address) in [(0,cp as *const _ as usize),(1,live as *const _ as usize),
            (2,&cp.accuracy as *const _ as usize),(3,live as *const _ as usize),
            (6,&cp.values as *const _ as usize),(7,live as *const _ as usize),
            (36,&cp.tagger as *const _ as usize),(37,&live.tagger as *const _ as usize)] {
            assert_eq!(frame.identity_words[index],address);
        }
    }

    #[test]
    fn remaining_cell_controls_compose_four_boundaries_without_replacing_saved_or_native_state() {
        let mut live=cell(); let mut cp=capture(&mut live); let saved=wire(&cp);
        for actual in [93usize,94,95,93] {
            if actual>93 {
                cp.begin_cycle(&live,actual).unwrap();
                c1_bptt::native_push(&mut live,snapshot(actual as f32)).unwrap();
                cp.update_neural_hunger(&mut live,actual,actual as f32/100.0,0.0,0).unwrap();
                cp.finish_cycle(&live,actual).unwrap();
            } else if cp.state.completed_cycle==95 {
                let grant=cp.needs().restore_heap_request;
                cp.prepare_restore(sections(&saved),grant).unwrap().bind_to(&mut live,95).unwrap().commit_cell_only().unwrap();
            }
            let sizes=cp.current_controls_frame_sizes(&live,actual).unwrap();
            let before=observed(&live); let common=cp.current_control_snapshot();
            let mut output=vec![0xa5;sizes.bytes]; let mut ids=vec![usize::MAX;sizes.identity_words];
            let first; let first_ids; let first_bptt_ids;
            {
                let frame=cp.current_controls_frame(&live,actual,&mut output,&mut ids).unwrap();
                decode(&cp,&live,actual,&saved,&frame); first_ids=frame.identity_words.to_vec(); first_bptt_ids=frame.bptt.identities;
            }
            first=output.clone();
            let repeated=cp.current_controls_frame(&live,actual,&mut output,&mut ids).unwrap();
            assert_eq!(repeated.identity_words,first_ids); assert_eq!(repeated.bptt.identities,first_bptt_ids);
            assert_eq!(output,first); assert_eq!(cp.current_control_snapshot(),common); assert_eq!(observed(&live),before);
            assert_eq!(wire(&cp),saved);
        }
    }

    #[test]
    fn remaining_cell_controls_exact_lanes_and_early_refusals_preserve_sentinels() {
        for case in 0..9 {
            let mut live=cell(); let foreign=cell(); let mut cp=capture(&mut live);
            let sizes=cp.current_controls_frame_sizes(&live,93).unwrap(); // Valid sizes before corruption.
            let expected=match case {
                0|1|2|3=>C1CellFault::Image, 4=>C1CellFault::Owner, 5=>C1CellFault::Cycle,
                6=>{live.max_recent_accuracy+=1; C1CellFault::Accuracy(C1AccuracyFault::Limit)},
                7=>{cp.header[0]^=1; C1CellFault::Image},
                _=>{cp.state.first_fault=Some(C1CellFault::InterruptedCommit); C1CellFault::InterruptedCommit},
            };
            let bytes=match case {0=>sizes.bytes-1,1=>sizes.bytes+1,_=>sizes.bytes};
            let words=match case {2=>sizes.identity_words-1,3=>sizes.identity_words+1,_=>sizes.identity_words};
            let before=observed(&live); let common=cp.current_control_snapshot(); let saved=wire(&cp);
            let mut output=vec![0xa5;bytes]; let mut ids=vec![usize::MAX;words];
            assert_eq!(cp.current_controls_frame(if case==4 {&foreign} else {&live},if case==5 {94} else {93},
                &mut output,&mut ids).err(),Some(expected));
            assert!(output.iter().all(|v|*v==0xa5)); assert!(ids.iter().all(|v|*v==usize::MAX));
            assert_eq!(observed(&live),before); assert_eq!(cp.current_control_snapshot(),common); assert_eq!(wire(&cp),saved);
        }
    }
}
