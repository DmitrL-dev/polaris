//! Prepared fixtures NOT_RUN. No Organism::new/PolarRecurrentCell::new/forward.
//! Tagger::default may initialize a randomized hasher if these fixtures run.

use super::*;
use crate::cell::ForwardSnapshot;
use std::collections::VecDeque;

fn vector() -> Array1<f32> {
    Array1::from_vec(vec![f32::from_bits(0x80000000), f32::from_bits(0x7fc00011)])
}
fn matrix() -> Array2<f32> {
    Array2::from_shape_vec((2, 2), vec![0.0, -0.0, 1.0, f32::from_bits(0x7fc00022)]).unwrap()
}
fn fixture() -> Box<PolarRecurrentCell> {
    let mut directions = Vec::with_capacity(3);
    directions.push(matrix()); directions.push(matrix().reversed_axes());
    let mut history = VecDeque::with_capacity(8);
    history.push_back(ForwardSnapshot {
        input_mixed: vector(), gate: vector(), candidate: vector(), h_prev: vector(),
    });
    let mut recent = VecDeque::with_capacity(100);
    recent.push_back(0.25);
    Box::new(PolarRecurrentCell {
        d_model: 2, n_dir: 2, dir_mix: directions, gate_bias: vector(),
        w_input: matrix(), w_recurrent: matrix(), sigma2_input: matrix(),
        sigma2_recurrent: matrix(), myelin: matrix(),
        prediction_error: f32::from_bits(0x7fc00033), learning_rate: -0.0,
        h: vector(), eligibility_trace: matrix(), last_input: vector(),
        bptt_history: history, bptt_k: 5, neural_hunger: f32::INFINITY,
        hunger_log_counter: u64::MAX, recent_accuracy: recent, max_recent_accuracy: 100,
        associative_memory: matrix(), memory_size: 2, memory_ptr: 1,
        predicted_next_h: vector(), self_state: vector(), self_alpha: f32::NEG_INFINITY,
        tagger: crate::synaptic_tagging::SynapticTagger::default(),
        learning_rate_mod: f32::from_bits(0x00000001),
        myelin_sum_cache: std::cell::Cell::new(Some(f32::from_bits(0x7fc00044))),
        #[cfg(feature = "c1-bptt-rewind-v1")]
        c1_bptt: Default::default(),
    })
}
fn capture(source: &PolarRecurrentCell) -> C1CellValueCheckpoint {
    let needs = checkpoint_needs(source).unwrap();
    C1CellValueCheckpoint::capture_at_c93(source, 93,
        needs.baseline_heap_request, needs.checkpoint_storage_request).unwrap()
}
fn mutate_values(target: &mut PolarRecurrentCell) {
    target.d_model = 11; target.n_dir = 12; target.bptt_k = 13;
    target.max_recent_accuracy = 14; target.memory_size = 15; target.memory_ptr = 16;
    target.hunger_log_counter = 17; target.prediction_error = 18.0;
    target.learning_rate = 19.0; target.neural_hunger = 20.0;
    target.self_alpha = 21.0; target.learning_rate_mod = 22.0;
    target.myelin_sum_cache.set(None);
    target.dir_mix = vec![Array2::zeros((1, 1))];
    target.gate_bias = Array1::zeros(1); target.h = Array1::zeros(1);
    target.last_input = Array1::zeros(1); target.predicted_next_h = Array1::zeros(1);
    target.self_state = Array1::zeros(1);
    target.w_input = Array2::zeros((1, 1)); target.w_recurrent = Array2::zeros((1, 1));
    target.sigma2_input = Array2::zeros((1, 1)); target.sigma2_recurrent = Array2::zeros((1, 1));
    target.myelin = Array2::zeros((1, 1)); target.eligibility_trace = Array2::zeros((1, 1));
    target.associative_memory = Array2::zeros((1, 1));
}

#[test]
fn restores_all_twenty_six_addressed_fields_and_raw_float_bits() {
    let mut cell = fixture();
    let baseline = capture(&cell);
    mutate_values(&mut cell);
    assert!(baseline.matches_current(&cell).is_err());
    let staged = baseline.prepare_restore(baseline.canonical_bytes(), baseline.needs().restore_heap_request).unwrap();
    assert_eq!(staged.heap_request(), baseline.needs().restore_heap_request);
    staged.bind_to(&mut cell, 95).unwrap().commit_values_only();
    assert_eq!(baseline.matches_current(&cell), Ok(()));
    assert_eq!(cell.learning_rate.to_bits(), 0x80000000);
    assert_eq!(cell.prediction_error.to_bits(), 0x7fc00033);
    assert_eq!(cell.myelin_sum_cache.get().map(f32::to_bits), Some(0x7fc00044));
}

#[test]
fn preserves_negative_strides_transpose_and_spare_capacities() {
    let mut cell = fixture();
    cell.h = vector().slice_move(ndarray::s![..;-1]);
    cell.w_input = matrix().reversed_axes();
    let mut spare = Vec::with_capacity(8); spare.extend([0.0, -0.0]);
    cell.gate_bias = Array1::from_vec(spare);
    let h_layout = cell.h.c1_storage_layout().unwrap();
    let h_strides = cell.h.strides().to_vec();
    let input_strides = cell.w_input.strides().to_vec();
    let gate_layout = cell.gate_bias.c1_storage_layout().unwrap();
    let direction_capacity = cell.dir_mix.capacity();
    let baseline = capture(&cell);
    mutate_values(&mut cell);
    baseline.prepare_restore(baseline.canonical_bytes(), baseline.needs().restore_heap_request).unwrap()
        .bind_to(&mut cell, 95).unwrap().commit_values_only();
    assert_eq!(cell.h.c1_storage_layout().unwrap(), h_layout);
    assert_eq!(cell.h.strides(), h_strides.as_slice());
    assert_eq!(cell.w_input.strides(), input_strides.as_slice());
    assert_eq!(cell.gate_bias.c1_storage_layout().unwrap(), gate_layout);
    assert_eq!(cell.dir_mix.capacity(), direction_capacity);
    assert_eq!(baseline.matches_current(&cell), Ok(()));
}

#[test]
fn preserves_empty_array_storage_and_empty_direction_vector_capacity() {
    let mut cell = fixture();
    cell.h = vector().slice_move(ndarray::s![1..1]);
    cell.gate_bias = Array1::from_vec(Vec::with_capacity(7));
    cell.dir_mix.clear();
    let h_layout = cell.h.c1_storage_layout().unwrap();
    let gate_layout = cell.gate_bias.c1_storage_layout().unwrap();
    let direction_capacity = cell.dir_mix.capacity();
    let baseline = capture(&cell);
    mutate_values(&mut cell);
    baseline.prepare_restore(baseline.canonical_bytes(), baseline.needs().restore_heap_request).unwrap()
        .bind_to(&mut cell, 95).unwrap().commit_values_only();
    assert_eq!(cell.h.c1_storage_layout().unwrap(), h_layout);
    assert_eq!(cell.gate_bias.c1_storage_layout().unwrap(), gate_layout);
    assert!(cell.dir_mix.is_empty());
    assert_eq!(cell.dir_mix.capacity(), direction_capacity);
}

#[test]
fn capture_does_not_compute_cache_and_none_differs_from_some_zero() {
    let cell = fixture();
    cell.myelin_sum_cache.set(None);
    let none = capture(&cell);
    assert_eq!(cell.myelin_sum_cache.get(), None);
    cell.myelin_sum_cache.set(Some(0.0));
    let some = capture(&cell);
    assert_ne!(none.canonical_bytes(), some.canonical_bytes());
    assert_eq!(cell.myelin_sum_cache.get().map(f32::to_bits), Some(0));
}

#[test]
fn altered_truncated_and_extended_sections_are_rejected() {
    let cell = fixture();
    let baseline = capture(&cell);
    let mut corrupt = baseline.canonical_bytes().to_vec();
    corrupt[0] ^= 1;
    assert!(matches!(baseline.prepare_restore(&corrupt, MAX_HEAP_GRANT), Err(C1CellValueFault::Image)));
    let exact = baseline.canonical_bytes();
    assert!(matches!(baseline.prepare_restore(&exact[..exact.len() - 1], MAX_HEAP_GRANT), Err(C1CellValueFault::Image)));
    let mut longer = exact.to_vec(); longer.push(0);
    assert!(matches!(baseline.prepare_restore(&longer, MAX_HEAP_GRANT), Err(C1CellValueFault::Image)));
    assert_eq!(baseline.matches_current(&cell), Ok(()));
}

#[test]
fn capture_cycle_is_checked_before_copying() {
    let cell = fixture();
    for cycle in [0, 92, 94, 95] {
        assert!(matches!(C1CellValueCheckpoint::capture_at_c93(&cell, cycle, 0, 0),
            Err(C1CellValueFault::CaptureCycle)));
    }
}

#[test]
fn wrong_restore_cycle_and_other_owner_are_rejected_without_writes() {
    let mut cell = fixture(); let mut other = fixture();
    let baseline = capture(&cell);
    let first = baseline.prepare_restore(baseline.canonical_bytes(), MAX_HEAP_GRANT).unwrap();
    assert!(matches!(first.bind_to(&mut cell, 94), Err(C1CellValueFault::RestoreCycle)));
    let second = baseline.prepare_restore(baseline.canonical_bytes(), MAX_HEAP_GRANT).unwrap();
    assert!(matches!(second.bind_to(&mut other, 95), Err(C1CellValueFault::Owner)));
    assert_eq!(baseline.matches_current(&cell), Ok(()));
    assert_eq!(baseline.matches_current(&other), Err(C1CellValueFault::Owner));
}

#[test]
fn capture_grants_cover_aggregate_buffers_and_typed_checkpoint_storage() {
    let cell = fixture(); let needs = checkpoint_needs(&cell).unwrap();
    assert!(matches!(C1CellValueCheckpoint::capture_at_c93(&cell, 93,
        needs.baseline_heap_request - 1, needs.checkpoint_storage_request), Err(C1CellValueFault::Grant)));
    assert!(matches!(C1CellValueCheckpoint::capture_at_c93(&cell, 93,
        needs.baseline_heap_request, needs.checkpoint_storage_request - 1), Err(C1CellValueFault::Grant)));
    assert!(matches!(C1CellValueCheckpoint::capture_at_c93(&cell, 93,
        MAX_HEAP_GRANT + 1, needs.checkpoint_storage_request), Err(C1CellValueFault::Grant)));
    assert!(matches!(C1CellValueCheckpoint::capture_at_c93(&cell, 93,
        needs.baseline_heap_request, MAX_CHECKPOINT_GRANT + 1), Err(C1CellValueFault::Grant)));
    assert_eq!(plus(usize::MAX, 1), Err(C1CellValueFault::Overflow));
    assert_eq!(times(usize::MAX, 4), Err(C1CellValueFault::Overflow));
}

#[test]
fn restore_grant_cannot_be_reused_as_a_per_array_budget() {
    let cell = fixture(); let baseline = capture(&cell);
    let needs = baseline.needs();
    assert!(needs.restore_heap_request > cell.w_input.c1_storage_layout().unwrap().storage_bytes);
    assert!(matches!(baseline.prepare_restore(baseline.canonical_bytes(), needs.restore_heap_request - 1),
        Err(C1CellValueFault::Grant)));
    assert!(matches!(baseline.prepare_restore(baseline.canonical_bytes(), MAX_HEAP_GRANT + 1),
        Err(C1CellValueFault::Grant)));
}

#[test]
fn staged_copies_do_not_mutate_the_retained_baseline() {
    let mut cell = fixture(); let baseline = capture(&cell);
    let expected = baseline.canonical_bytes().to_vec();
    let mut first = baseline.prepare_restore(&expected, MAX_HEAP_GRANT).unwrap();
    first.value.h[0] = 123.0;
    first.value.dir_mix[0][[0, 0]] = 456.0;
    drop(first);
    mutate_values(&mut cell);
    baseline.prepare_restore(&expected, MAX_HEAP_GRANT).unwrap()
        .bind_to(&mut cell, 95).unwrap().commit_values_only();
    assert_eq!(baseline.canonical_bytes(), expected.as_slice());
    assert_eq!(baseline.matches_current(&cell), Ok(()));
}

#[test]
fn partial_commit_explicitly_leaves_bptt_accuracy_and_tagger_changes() {
    let mut cell = fixture(); let baseline = capture(&cell);
    cell.bptt_history[0].h_prev[0] = 31.0;
    cell.recent_accuracy.push_back(32.0);
    cell.tagger.total_tagged = 33;
    let bptt_capacity = cell.bptt_history.capacity();
    let accuracy_capacity = cell.recent_accuracy.capacity();
    mutate_values(&mut cell);
    baseline.prepare_restore(baseline.canonical_bytes(), MAX_HEAP_GRANT).unwrap()
        .bind_to(&mut cell, 95).unwrap().commit_values_only();
    assert_eq!(cell.bptt_history[0].h_prev[0].to_bits(), 31.0_f32.to_bits());
    assert_eq!(cell.recent_accuracy.back().unwrap().to_bits(), 32.0_f32.to_bits());
    assert_eq!(cell.tagger.total_tagged, 33);
    assert_eq!(cell.bptt_history.capacity(), bptt_capacity);
    assert_eq!(cell.recent_accuracy.capacity(), accuracy_capacity);
    assert_eq!(baseline.matches_current(&cell), Ok(())); // Values only, not whole Cell.
}

#[test]
fn abandoning_a_local_binding_does_not_write_or_claim_rollback() {
    let mut cell = fixture(); let baseline = capture(&cell);
    cell.learning_rate = 101.0;
    let staged = baseline.prepare_restore(baseline.canonical_bytes(), MAX_HEAP_GRANT).unwrap();
    let bound = staged.bind_to(&mut cell, 95).unwrap();
    drop(bound);
    assert_eq!(cell.learning_rate.to_bits(), 101.0_f32.to_bits());
    assert!(baseline.matches_current(&cell).is_err());
}

// Prepared current-value definitions NOT_RUN. Existing manual fixture only;
// its Tagger::default may seed a hasher if these definitions are ever run.
#[test]
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
fn current_values_use_live_bits_and_layout_without_changing_baseline() {
    let mut live = fixture();
    live.h = vector().slice_move(ndarray::s![..;-1]);
    let checkpoint = capture(&live);
    let baseline = checkpoint.canonical_bytes().to_vec();
    let layout = live.h.c1_storage_layout().unwrap();
    let strides = live.h.strides().to_vec();
    let pointer = live.h.as_ptr();
    for bits in [0x8000_0000, 0x7fc1_2345, 0x7fa1_2345] {
        live.prediction_error = f32::from_bits(bits);
        live.h[0] = f32::from_bits(bits);
        let length = checkpoint.current_image_bytes(&live).unwrap();
        let mut expected = vec![0; length];
        let mut at = 0;
        View::from_cell(&live).emit(|chunk| {
            expected[at..at + chunk.len()].copy_from_slice(chunk);
            at += chunk.len(); Ok(())
        }).unwrap();
        let mut output = vec![0xaa; length];
        for _ in 0..2 {
            checkpoint.current_image_into(&live, &mut output).unwrap();
            assert_eq!(output, expected);
            assert_eq!(&output[64..68], &bits.to_le_bytes());
            assert_ne!(output, baseline);
            assert_eq!(checkpoint.canonical_bytes(), baseline.as_slice());
            assert_eq!(live.prediction_error.to_bits(), bits);
            assert_eq!(live.h[0].to_bits(), bits);
            assert_eq!(live.h.as_ptr(), pointer);
            assert_eq!(live.h.c1_storage_layout().unwrap(), layout);
            assert_eq!(live.h.strides(), strides.as_slice());
        }
    }
}

#[test]
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
fn current_values_reject_nonexact_output_and_foreign_owner_before_writes() {
    let live = fixture(); let foreign = fixture(); let checkpoint = capture(&live);
    let length = checkpoint.current_image_bytes(&live).unwrap();
    let saved = checkpoint.canonical_bytes().to_vec();
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(checkpoint.current_image_into(&live, &mut output), Err(C1CellValueFault::ImageLayout));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0x5a; length];
    assert_eq!(checkpoint.current_image_bytes(&foreign), Err(C1CellValueFault::Owner));
    assert_eq!(checkpoint.current_image_into(&foreign, &mut output), Err(C1CellValueFault::Owner));
    assert!(output.iter().all(|&byte| byte == 0x5a));
    assert_eq!(checkpoint.canonical_bytes(), saved.as_slice());
}

// Prepared retained-graph fixtures NOT_RUN; no new native constructor or cycle.
#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
mod remaining_control_frames {
    use super::*;
    use crate::cell::c1_transaction::control_frame::fixture_support::{Lane, Reader};

    fn write(cp: &C1CellValueCheckpoint, live: &PolarRecurrentCell, lane: &mut Lane) -> Result<()> {
        cp.control_preflight(live)?; cp.emit_controls(lane)
    }
    fn read(cp: &C1CellValueCheckpoint, live: &PolarRecurrentCell) -> Lane {
        let mut lane = Lane::gather(); write(cp, live, &mut lane).unwrap(); lane
    }
    fn array<D: Dimension>(r: &mut Reader<'_>, a: &Array<f32, D>,
        layout: ndarray::c1_storage_copy::C1F32StorageLayout) {
        assert_eq!(r.byte() as usize, a.ndim());
        for value in a.shape() { assert_eq!(r.word(), *value); }
        for value in a.strides() { assert_eq!(r.word() as i64, *value as i64); }
        for value in [layout.backing_len, layout.capacity, layout.logical_offset, a.len()] { assert_eq!(r.word(), value); }
        for value in a { assert_eq!(r.bits(), value.to_bits()); }
    }
    fn decode(cp: &C1CellValueCheckpoint, lane: &Lane) {
        let mut r = Reader::new(&lane.bytes); assert_eq!(r.take(8), b"C1VCP001");
        let n = cp.needs;
        for value in [n.array_storage_bytes,n.direction_vector_bytes,n.image_bytes,n.baseline_heap_request,
            n.restore_heap_request,n.baseline_inline_bytes,n.staged_inline_bytes,n.bound_inline_bytes,n.checkpoint_storage_request] {
            assert_eq!(r.word(), value);
        }
        assert_eq!(r.word(), cp.image.len()); assert_eq!(r.word(), cp.image.capacity());
        assert_eq!(r.take(cp.image.len()), cp.image.as_slice());
        let length = r.word(); let graph = r.take(length); r.done();
        let mut r = Reader::new(graph); assert_eq!(r.take(8), b"C1CEL001"); let f = cp.value.fixed;
        for value in [f.d_model,f.n_dir,f.bptt_k,f.max_recent_accuracy,f.memory_size,f.memory_ptr] { assert_eq!(r.word(), value); }
        assert_eq!(r.word(), f.hunger_log_counter as usize);
        for bits in [f.prediction_error,f.learning_rate,f.neural_hunger,f.self_alpha,f.learning_rate_mod] { assert_eq!(r.bits(), bits); }
        assert_eq!(r.byte(), u8::from(f.myelin_sum_cache.is_some())); assert_eq!(r.bits(), f.myelin_sum_cache.unwrap_or(0));
        assert_eq!(r.word(), cp.value.dir_mix.len()); assert_eq!(r.word(), cp.value.dir_mix.capacity());
        for a in &cp.value.dir_mix { array(&mut r,a,a.c1_storage_layout().unwrap()); }
        for a in [&cp.value.gate_bias,&cp.value.h,&cp.value.last_input,&cp.value.predicted_next_h,&cp.value.self_state] { array(&mut r,a,a.c1_storage_layout().unwrap()); }
        for a in [&cp.value.w_input,&cp.value.w_recurrent,&cp.value.sigma2_input,&cp.value.sigma2_recurrent,
            &cp.value.myelin,&cp.value.eligibility_trace,&cp.value.associative_memory] { array(&mut r,a,a.c1_storage_layout().unwrap()); }
        r.done();
        assert_eq!(lane.ids.len(), 30 + 2 * cp.value.dir_mix.len());
        assert_eq!(&lane.ids[..6], &[cp as *const _ as usize, cp.owner as usize, &cp.value as *const _ as usize,
            cp.image.as_ptr() as usize, &cp.value.dir_mix as *const _ as usize, cp.value.dir_mix.as_ptr() as usize]);
        let mut at = 6;
        for a in &cp.value.dir_mix { assert_eq!(&lane.ids[at..at+2], &[a as *const _ as usize,a.as_ptr() as usize]); at+=2; }
        for a in [&cp.value.gate_bias,&cp.value.h,&cp.value.last_input,&cp.value.predicted_next_h,&cp.value.self_state] {
            assert_eq!(&lane.ids[at..at+2], &[a as *const _ as usize,a.as_ptr() as usize]); at+=2;
        }
        for a in [&cp.value.w_input,&cp.value.w_recurrent,&cp.value.sigma2_input,&cp.value.sigma2_recurrent,
            &cp.value.myelin,&cp.value.eligibility_trace,&cp.value.associative_memory] {
            assert_eq!(&lane.ids[at..at+2], &[a as *const _ as usize,a.as_ptr() as usize]); at+=2;
        }
        assert_eq!(at,lane.ids.len());
    }

    #[test]
    fn values_control_decodes_saved_graph_and_identities_after_live_diverges() {
        let mut live = fixture(); let cp = capture(&live); let baseline = cp.image.clone();
        let first = read(&cp,&live); decode(&cp,&first);
        mutate_values(&mut live);
        let current_bits = live.prediction_error.to_bits(); let current_pointer = live.h.as_ptr();
        for _ in 0..2 {
            let lane = read(&cp,&live); decode(&cp,&lane);
            assert_eq!(lane.bytes,first.bytes); assert_eq!(lane.ids,first.ids); assert_eq!(cp.image,baseline);
            assert_eq!(live.prediction_error.to_bits(),current_bits); assert_eq!(live.h.as_ptr(),current_pointer);
            // Independent fixed wire position for saved prediction_error raw bits.
            let graph_start = 8 + 9*8 + 2*8 + baseline.len() + 8;
            assert_eq!(&lane.bytes[graph_start+64..graph_start+68], &0x7fc00033u32.to_le_bytes());
            assert_ne!(cp.value.fixed.prediction_error,current_bits);
        }
    }

    #[test]
    fn values_control_rejects_graph_image_needs_and_foreign_owner_without_repair() {
        for case in 0..6 {
            let live = fixture(); let foreign = fixture(); let mut cp = capture(&live);
            let valid = read(&cp,&live); // Exact valid lane sizes before private corruption.
            let expected = if case == 5 { C1CellValueFault::Owner } else { C1CellValueFault::BaselineMismatch };
            match case { 0 => cp.value.fixed.prediction_error ^= 1, 1 => cp.value.h[0] = 42.0,
                2 => cp.image[0] ^= 1, 3 => cp.needs.image_bytes += 1, 4 => { cp.image.pop(); }, _ => {} }
            let before = (cp.image.clone(),cp.needs,cp.value.fixed.prediction_error,cp.value.h[0].to_bits(),cp.value.h.as_ptr());
            let native = (live.prediction_error.to_bits(),live.h[0].to_bits(),live.h.as_ptr());
            let mut output = Lane::sentinels(&valid);
            assert_eq!(write(&cp,if case == 5 { &foreign } else { &live },&mut output),Err(expected));
            output.assert_untouched();
            assert_eq!((cp.image.clone(),cp.needs,cp.value.fixed.prediction_error,cp.value.h[0].to_bits(),cp.value.h.as_ptr()),before);
            assert_eq!((live.prediction_error.to_bits(),live.h[0].to_bits(),live.h.as_ptr()),native);
        }
    }
}
