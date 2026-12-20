//! Prepared component fixtures NOT_RUN. No Cell::new/Organism/forward/run_cycle.
//! Manual Cell and snapshot literals; Tagger::default may seed a hasher if run.
use super::*;
use ndarray::Array2;
use ndarray::c1_storage_copy::C1F32StorageLayout;

type Facts = ([usize; 4], Vec<C1F32StorageLayout>, Vec<Vec<isize>>, Vec<Vec<u32>>);

fn vector(bits: u32) -> Array1<f32> {
    let mut values = Vec::with_capacity(6);
    values.extend([f32::from_bits(0x80000000), f32::from_bits(bits)]);
    Array1::from_vec(values).slice_move(ndarray::s![..;-1])
}
fn snapshot(seed: u32) -> ForwardSnapshot {
    ForwardSnapshot {
        input_mixed: vector(0x7fc00001 + seed), gate: vector(0x7fc00011 + seed),
        candidate: vector(0x7fc00021 + seed), h_prev: vector(0x7fc00031 + seed),
    }
}
fn cell(capacity: usize, length: usize, limit: usize, shifts: usize) -> Box<PolarRecurrentCell> {
    let mut history = VecDeque::with_capacity(capacity);
    assert_eq!(history.capacity(), capacity, "fixture requires exact reported capacity");
    for _ in 0..shifts { history.push_back(snapshot(100)); drop(history.pop_front()); }
    for index in 0..length { history.push_back(snapshot(index as u32)); }
    Box::new(PolarRecurrentCell {
        d_model: 2, n_dir: 0, dir_mix: vec![], gate_bias: Array1::zeros(2),
        w_input: Array2::zeros((2, 2)), w_recurrent: Array2::zeros((2, 2)),
        sigma2_input: Array2::zeros((2, 2)), sigma2_recurrent: Array2::zeros((2, 2)),
        myelin: Array2::zeros((2, 2)), prediction_error: 0.0, learning_rate: 0.1,
        h: Array1::zeros(2), eligibility_trace: Array2::zeros((2, 2)), last_input: Array1::zeros(2),
        bptt_history: history, bptt_k: limit, neural_hunger: 0.5, hunger_log_counter: 7,
        recent_accuracy: VecDeque::with_capacity(100), max_recent_accuracy: 100,
        associative_memory: Array2::zeros((1, 2)), memory_size: 1, memory_ptr: 0,
        predicted_next_h: Array1::zeros(2), self_state: Array1::zeros(2), self_alpha: 0.1,
        tagger: crate::synaptic_tagging::SynapticTagger::default(), learning_rate_mod: 1.0,
        myelin_sum_cache: std::cell::Cell::new(None), c1_bptt: C1BpttSlot::default(),
    })
}
fn facts(queue: &VecDeque<ForwardSnapshot>) -> Vec<Facts> {
    queue.iter().map(|snapshot| {
        let values = arrays(snapshot);
        (std::array::from_fn(|i| values[i].as_ptr() as usize),
         values.iter().map(|array| array.c1_storage_layout().unwrap()).collect(),
         values.iter().map(|array| array.strides().to_vec()).collect(),
         values.iter().map(|array| array.iter().map(|value| value.to_bits()).collect()).collect())
    }).collect()
}
fn capture(cell: &mut PolarRecurrentCell) -> C1BpttRoute {
    let needs = checkpoint_needs(cell).unwrap();
    C1BpttRoute::capture_at_c93(cell, 93, needs.baseline_heap_request, needs.checkpoint_storage_request).unwrap()
}
fn cycle(route: &mut C1BpttRoute, cell: &mut PolarRecurrentCell, which: usize, pushes: usize) {
    route.begin_cycle(cell, which).unwrap();
    for index in 0..pushes { native_push(cell, snapshot((which + index) as u32)).unwrap(); }
    route.finish_cycle(cell, which).unwrap();
}
fn empty_head_probe(queue: &mut VecDeque<ForwardSnapshot>) -> usize {
    assert!(queue.is_empty() && queue.capacity() > 0);
    // Push_back then pop_back leaves an empty queue's actual head unchanged.
    queue.push_back(snapshot(200));
    let address = queue.front().unwrap() as *const ForwardSnapshot as usize;
    drop(queue.pop_back()); address
}

#[test]
fn wrapped_four_pushes_restore_original_objects_array_layout_and_queue() {
    let mut live = cell(5, 3, 3, 4);
    let before = facts(&live.bptt_history);
    let physical = (head(&live.bptt_history).unwrap(), buffer(&live.bptt_history),
        live.bptt_history.capacity(), live.bptt_history.as_slices().0.len());
    assert!(!live.bptt_history.as_slices().1.is_empty());
    let mut route = capture(&mut live); let image = route.canonical_bytes().to_vec();
    cycle(&mut route, &mut live, 94, 2); cycle(&mut route, &mut live, 95, 2);
    route.prepare_rewind(&mut live, 95, &image).unwrap().commit_queue_only().unwrap();
    assert_eq!(facts(&live.bptt_history), before);
    assert_eq!((head(&live.bptt_history).unwrap(), buffer(&live.bptt_history),
        live.bptt_history.capacity(), live.bptt_history.as_slices().0.len()), physical);
    assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::RouteClosed)));
}

#[test]
fn empty_nonzero_head_zero_limit_retains_each_owned_eviction() {
    let mut live = cell(5, 0, 0, 2);
    let original_head = empty_head_probe(&mut live.bptt_history);
    assert_eq!(head(&live.bptt_history), Ok(None));
    let mut route = capture(&mut live); let image = route.canonical_bytes().to_vec();
    cycle(&mut route, &mut live, 94, 2); cycle(&mut route, &mut live, 95, 2);
    assert!(live.bptt_history.is_empty());
    {
        let state = live.c1_bptt.state.as_ref().unwrap().borrow();
        assert_eq!(state.used, 4);
        assert!(state.initial_head.is_some()); // First push observed BEFORE pop.
        assert!(state.records.iter().all(|record| record.as_ref().unwrap().evicted.is_some()));
    }
    route.prepare_rewind(&mut live, 95, &image).unwrap().commit_queue_only().unwrap();
    assert!(live.bptt_history.is_empty());
    assert_eq!(empty_head_probe(&mut live.bptt_history), original_head);
}

#[test]
fn zero_push_empty_queue_keeps_unobserved_head_without_writes() {
    let mut live = cell(5, 0, 0, 3);
    let original_head = empty_head_probe(&mut live.bptt_history);
    let allocation = buffer(&live.bptt_history);
    let mut route = capture(&mut live); let image = route.canonical_bytes().to_vec();
    cycle(&mut route, &mut live, 94, 0); cycle(&mut route, &mut live, 95, 0);
    {
        let state = live.c1_bptt.state.as_ref().unwrap().borrow();
        assert_eq!(state.initial_head, None); assert_eq!(state.expected_head, None);
        assert_eq!(state.used, 0);
    }
    route.prepare_rewind(&mut live, 95, &image).unwrap().commit_queue_only().unwrap();
    assert_eq!(buffer(&live.bptt_history), allocation);
    assert_eq!(empty_head_probe(&mut live.bptt_history), original_head);
}

#[test]
fn capture_checks_room_for_all_four_pushes_before_arming() {
    for (capacity, length, limit) in [(1, 1, 1), (2, 0, 2), (0, 0, 0)] {
        let mut live = cell(capacity, length, limit, 0);
        let before = facts(&live.bptt_history);
        assert!(matches!(C1BpttRoute::capture_at_c93(&mut live, 93, MAX_HEAP_GRANT, MAX_CHECKPOINT_GRANT), Err(C1BpttFault::Capacity)));
        assert!(live.c1_bptt.state.is_none());
        assert_eq!(facts(&live.bptt_history), before);
    }
}

#[test]
fn oversized_array_capacity_is_rejected_before_arming() {
    let mut live = cell(5, 1, 3, 0);
    let mut oversized = Vec::with_capacity(1025); oversized.push(0.0);
    live.bptt_history[0].gate = Array1::from_vec(oversized);
    assert!(matches!(C1BpttRoute::capture_at_c93(&mut live, 93, MAX_HEAP_GRANT, MAX_CHECKPOINT_GRANT), Err(C1BpttFault::ArrayBound)));
    assert!(live.c1_bptt.state.is_none());
}

#[test]
fn fifth_push_fails_before_mutating_queue_and_retains_first_fault() {
    let mut live = cell(6, 2, 5, 1); let mut route = capture(&mut live);
    route.begin_cycle(&live, 94).unwrap();
    for seed in 10..14 { native_push(&mut live, snapshot(seed)).unwrap(); }
    let before = facts(&live.bptt_history); let original_head = head(&live.bptt_history).unwrap();
    assert!(matches!(native_push(&mut live, snapshot(15)), Err(C1BpttFault::PushBound)));
    assert_eq!(facts(&live.bptt_history), before); assert_eq!(head(&live.bptt_history).unwrap(), original_head);
    assert!(matches!(route.finish_cycle(&live, 94), Err(C1BpttFault::PushBound)));
}

#[test]
fn armed_clear_guard_rejects_before_existing_native_clear() {
    let mut live = cell(5, 2, 3, 1); let mut route = capture(&mut live);
    let before = facts(&live.bptt_history); let original_head = head(&live.bptt_history).unwrap();
    assert!(matches!(before_native_clear(&mut live), Err(C1BpttFault::ClearForbidden)));
    assert_eq!(facts(&live.bptt_history), before); assert_eq!(head(&live.bptt_history).unwrap(), original_head);
    assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::ClearForbidden)));
}

#[test]
fn skipped_duplicate_and_out_of_cycle_barriers_close_routes() {
    for scenario in 0..4 {
        let mut live = cell(5, 1, 3, 0); let mut route = capture(&mut live);
        let result = match scenario {
            0 => route.begin_cycle(&live, 95),
            1 => { route.begin_cycle(&live, 94).unwrap(); route.begin_cycle(&live, 94) },
            2 => { cycle(&mut route, &mut live, 94, 0); route.finish_cycle(&live, 94) },
            _ => { route.begin_cycle(&live, 94).unwrap(); route.finish_cycle(&live, 95) },
        };
        assert!(matches!(result, Err(C1BpttFault::Cycle) | Err(C1BpttFault::Phase)));
        assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::RouteClosed)));
    }
}

#[test]
fn push_outside_active_cycle_is_terminal_before_queue_write() {
    let mut live = cell(5, 1, 3, 0); let mut route = capture(&mut live);
    let before = facts(&live.bptt_history);
    assert!(matches!(native_push(&mut live, snapshot(30)), Err(C1BpttFault::Phase)));
    assert_eq!(facts(&live.bptt_history), before);
    assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::Phase)));
}

#[test]
fn payload_bits_and_replaced_array_pointer_fail_at_barrier() {
    for pointer in [false, true] {
        let mut live = cell(5, 1, 3, 0); let mut route = capture(&mut live);
        if pointer { live.bptt_history[0].gate = vector(0x7fc00011); }
        else { live.bptt_history[0].gate[0] = f32::from_bits(0x80000000); }
        assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::Pointer) | Err(C1BpttFault::Value(C1CellValueFault::Image))));
        assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::RouteClosed)));
    }
}

#[test]
fn wrong_owner_and_replaced_control_slot_are_rejected() {
    let mut live = cell(5, 1, 3, 0); let other = cell(5, 1, 3, 0);
    let mut route = capture(&mut live);
    assert!(matches!(route.begin_cycle(&other, 94), Err(C1BpttFault::Owner)));
    let mut live = cell(5, 1, 3, 0); let mut route = capture(&mut live);
    live.c1_bptt = C1BpttSlot::default();
    assert!(matches!(route.begin_cycle(&live, 94), Err(C1BpttFault::MissingSlot)));
}

#[test]
fn abandoned_binding_is_sticky_and_does_not_restore_queue() {
    let mut live = cell(5, 2, 3, 4); let mut route = capture(&mut live);
    let image = route.canonical_bytes().to_vec();
    cycle(&mut route, &mut live, 94, 1); cycle(&mut route, &mut live, 95, 1);
    let before = facts(&live.bptt_history);
    drop(route.prepare_rewind(&mut live, 95, &image).unwrap());
    assert_eq!(facts(&live.bptt_history), before);
    assert_eq!(live.c1_bptt.state.as_ref().unwrap().borrow().first_fault, Some(C1BpttFault::AbandonedRewind));
    assert!(matches!(route.prepare_rewind(&mut live, 95, &image), Err(C1BpttFault::RouteClosed)));
}

#[test]
fn cloning_control_slot_drops_only_cloned_authority() {
    let mut live = cell(5, 1, 3, 0); let mut route = capture(&mut live);
    let copy = live.c1_bptt.clone();
    assert!(copy.state.is_none()); assert!(live.c1_bptt.state.is_some());
    route.begin_cycle(&live, 94).unwrap(); route.finish_cycle(&live, 94).unwrap();
}

#[test]
fn one_byte_short_grants_and_bad_image_fail_without_arming_or_queue_writes() {
    for checkpoint in [false, true] {
        let mut live = cell(5, 1, 3, 0); let needs = checkpoint_needs(&live).unwrap();
        let heap = needs.baseline_heap_request - usize::from(!checkpoint);
        let image = needs.checkpoint_storage_request - usize::from(checkpoint);
        assert!(matches!(C1BpttRoute::capture_at_c93(&mut live, 93, heap, image), Err(C1BpttFault::Grant)));
        assert!(live.c1_bptt.state.is_none());
    }
    let mut live = cell(5, 1, 3, 0); let mut route = capture(&mut live);
    let mut image = route.canonical_bytes().to_vec(); image[0] ^= 1;
    cycle(&mut route, &mut live, 94, 0); cycle(&mut route, &mut live, 95, 0);
    let before = facts(&live.bptt_history);
    assert!(matches!(route.prepare_rewind(&mut live, 95, &image), Err(C1BpttFault::Image)));
    assert_eq!(facts(&live.bptt_history), before);
}

#[test]
fn retained_evicted_payload_tamper_fails_barrier_without_queue_changes() {
    let mut live = cell(3, 1, 1, 1); let mut route = capture(&mut live);
    route.begin_cycle(&live, 94).unwrap();
    native_push(&mut live, snapshot(22)).unwrap();
    let before = facts(&live.bptt_history); let original_head = head(&live.bptt_history).unwrap();
    {
        let mut state = live.c1_bptt.state.as_ref().unwrap().borrow_mut();
        let evicted = state.records[0].as_mut().unwrap().evicted.as_mut().unwrap();
        evicted.gate[0] = f32::from_bits(0x80000000);
    }
    assert!(matches!(route.finish_cycle(&live, 94), Err(C1BpttFault::Value(C1CellValueFault::Image))));
    assert_eq!(facts(&live.bptt_history), before); assert_eq!(head(&live.bptt_history).unwrap(), original_head);
    assert!(matches!(route.begin_cycle(&live, 95), Err(C1BpttFault::RouteClosed)));
}

#[test]
fn integer_witness_control_types_remain_send_compile_fixture_not_run() {
    fn assert_send<T: Send>() {}
    assert_send::<PolarRecurrentCell>(); assert_send::<C1BpttRoute>(); assert_send::<C1BpttSlot>();
}

// Current queue-image component definitions NOT_RUN. Existing manual Cell,
// snapshot and finite route helpers only; no whole Cell/control export claim.
#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_bptt_exports_live_wrapped_evictions_not_saved_image_and_keeps_controls() {
    use super::super::c1_transaction::C1CellReadBoundary;
    let mut live = cell(5, 3, 3, 4); let mut route = capture(&mut live);
    let baseline = route.canonical_bytes().to_vec();
    for (which, boundary) in [(94, C1CellReadBoundary::Ready94), (95, C1CellReadBoundary::Complete95)] {
        cycle(&mut route, &mut live, which, 2);
        let native = facts(&live.bptt_history);
        let slot = live.c1_bptt.state.as_ref().unwrap();
        let (ready, controls, arena, expected) = {
            let state = slot.borrow();
            (ReadyWitness::read(&state), (state.phase, state.completed_cycle, state.active_cycle,
                state.first_fault, state.used, state.retained_bytes, state.initial_head, state.expected_head),
                state.arena.to_vec(), state.expected)
        };
        let route_controls = (route.route_state, route.branch_ordinal);
        let length = route.current_image_bytes(&live, boundary, 0).unwrap();
        let mut output = vec![0xaa; length];
        for _ in 0..2 {
            route.current_image_into(&live, boundary, 0, &mut output).unwrap();
            assert_ne!(output, baseline);
            assert_eq!(&output[..8], b"C1BPT001");
            assert_eq!(&output[8..16], &(live.bptt_k as u64).to_le_bytes());
            assert_eq!(&output[16..24], &(live.bptt_history.capacity() as u64).to_le_bytes());
            assert_eq!(&output[24..32], &(live.bptt_history.len() as u64).to_le_bytes());
            // First vector's raw first logical f32 follows 32-byte queue +49-byte array metadata.
            assert_eq!(&output[81..85], &live.bptt_history.front().unwrap().input_mixed[0].to_bits().to_le_bytes());
            assert_eq!(facts(&live.bptt_history), native);
            assert_eq!(route.canonical_bytes(), baseline.as_slice());
            assert_eq!((route.route_state, route.branch_ordinal), route_controls);
            let state = slot.borrow();
            assert_eq!(ReadyWitness::read(&state), ready);
            assert_eq!((state.phase, state.completed_cycle, state.active_cycle,
                state.first_fault, state.used, state.retained_bytes, state.initial_head, state.expected_head), controls);
            assert_eq!(state.arena, arena); assert_eq!(state.expected, expected);
        }
    }
    route.prepare_rewind(&mut live, 95, &baseline).unwrap().commit_queue_only().unwrap();
    let mut restored = vec![0; route.current_image_bytes(&live, C1CellReadBoundary::Restored93, 0).unwrap()];
    route.current_image_into(&live, C1CellReadBoundary::Restored93, 0, &mut restored).unwrap();
    assert_eq!(restored, baseline);
    assert_eq!(route.route_state, RouteState::Consumed);
}

#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_bptt_rejects_nonexact_output_owner_boundary_and_ordinal_before_writes() {
    use super::super::c1_transaction::C1CellReadBoundary;
    let mut live = cell(5, 1, 2, 2); let route = capture(&mut live);
    let foreign = cell(5, 1, 2, 2);
    let boundary = C1CellReadBoundary::Ready93;
    let length = route.current_image_bytes(&live, boundary, 0).unwrap();
    let baseline = route.canonical_bytes().to_vec();
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(route.current_image_into(&live, boundary, 0, &mut output), Err(C1BpttFault::Image));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0x5a; length];
    assert_eq!(route.current_image_into(&foreign, boundary, 0, &mut output), Err(C1BpttFault::Owner));
    assert_eq!(route.current_image_into(&live, boundary, 1, &mut output), Err(C1BpttFault::Cycle));
    assert_eq!(route.current_image_into(&live, C1CellReadBoundary::Complete95, 0, &mut output), Err(C1BpttFault::Phase));
    assert!(output.iter().all(|&byte| byte == 0x5a));
    assert_eq!(route.canonical_bytes(), baseline.as_slice());
    assert_eq!(route.route_state, RouteState::Usable);
}

#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_bptt_missing_borrowed_and_foreign_state_are_rejected_without_repair() {
    use super::super::c1_transaction::C1CellReadBoundary;
    let mut live = cell(5, 1, 2, 2); let route = capture(&mut live);
    let boundary = C1CellReadBoundary::Ready93;
    let original = live.c1_bptt.state.take().unwrap();
    assert_eq!(route.current_image_bytes(&live, boundary, 0), Err(C1BpttFault::MissingSlot));
    assert!(live.c1_bptt.state.is_none()); live.c1_bptt.state = Some(original);
    {
        let loan = live.c1_bptt.state.as_ref().unwrap().borrow();
        assert_eq!(route.current_image_bytes(&live, boundary, 0), Err(C1BpttFault::Borrowed));
        assert_eq!(loan.phase, Phase::Ready);
    }
    let mut other = cell(5, 1, 2, 2); let _other_route = capture(&mut other);
    let foreign = other.c1_bptt.state.take().unwrap();
    let original = live.c1_bptt.state.replace(foreign).unwrap();
    let native = facts(&live.bptt_history);
    assert_eq!(route.current_image_bytes(&live, boundary, 0), Err(C1BpttFault::Owner));
    assert_eq!(facts(&live.bptt_history), native);
    let _foreign = live.c1_bptt.state.replace(original).unwrap();
    assert!(route.current_image_bytes(&live, boundary, 0).is_ok());
}

// Prepared control fixtures NOT_RUN. Test-only decoder, not production wire
// authority. Identities compare repeated reads of ONE unchanged boundary.
#[cfg(all(feature = "c1-cell-transaction-v1", target_arch = "aarch64", target_pointer_width = "64"))]
mod declared_control_frames {
    use super::*;
    use super::super::super::c1_transaction::C1CellReadBoundary as Boundary;
    struct Reader<'a> { bytes: &'a [u8], at: usize }
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] {
            let end = self.at.checked_add(n).unwrap(); let out = self.bytes.get(self.at..end).unwrap();
            self.at = end; out
        }
        fn byte(&mut self) -> u8 { self.take(1)[0] }
        fn word(&mut self) -> u64 { u64::from_le_bytes(self.take(8).try_into().unwrap()) }
        fn option_word(&mut self) -> Option<u64> {
            match self.byte() { 0 => None, 1 => Some(self.word()), _ => panic!("option tag") }
        }
        fn witness(&mut self) -> [u64; 3] { [self.word(), self.word(), self.word()] }
        fn initial(&mut self) -> [Option<[u64; 3]>; 5] {
            std::array::from_fn(|_| match self.byte() { 0 => None, 1 => Some(self.witness()), _ => panic!("witness tag") })
        }
        fn origin(&mut self) -> Option<(u8, u64)> {
            match self.byte() { 0 => None, 1 => {
                let tag = self.byte(); assert!(tag == 1 || tag == 2); Some((tag, self.word()))
            }, _ => panic!("origin presence") }
        }
    }
    struct Rec<'a> { before: u64, appended: [u64; 3], evicted: Option<&'a [u8]>, origin: Option<(u8, u64)> }
    struct Decoded<'a> {
        capacity: u64, limit: u64, heads: [Option<u64>; 2], lengths: [u64; 2],
        initial: [Option<[u64; 3]>; 5], expected: [Option<(u8, u64)>; 5], records: [Option<Rec<'a>>; 4],
        used: u64, arena: &'a [u8], arena_capacity: u64, baseline: u64, retained: u64,
        phase: u8, completed: u64, active: u64, fault: u8, image: &'a [u8], image_capacity: u64,
        needs: [u64; 11], route: u8, ready_capacity: u64, ready_limit: u64,
        ready_head: Option<u64>, ready_len: u64, ready_initial: [Option<[u64; 3]>; 5],
        ready_arena: [u64; 3], ordinal: u64,
    }
    fn decode(bytes: &[u8]) -> Decoded<'_> {
        let mut r = Reader { bytes, at: 0 };
        assert_eq!(r.take(8), b"C1BPC001"); assert_eq!(r.word(), 3); assert_eq!(r.byte(), 1);
        let capacity = r.word(); let limit = r.word(); let heads = [r.option_word(), r.option_word()];
        let lengths = [r.word(), r.word()]; let initial = r.initial(); let expected = std::array::from_fn(|_| r.origin());
        let records = std::array::from_fn(|_| match r.byte() { 0 => None, 1 => {
            let before = r.word(); let appended = r.witness();
            let evicted = match r.byte() { 0 => None, 1 => { let n = r.word() as usize; Some(r.take(n)) }, _ => panic!("evicted tag") };
            Some(Rec { before, appended, evicted, origin: r.origin() })
        }, _ => panic!("record tag") });
        let used = r.word(); let n = r.word() as usize; let arena_capacity = r.word(); let arena = r.take(n);
        let baseline = r.word(); let retained = r.word(); let phase = r.byte();
        let completed = r.word(); let active = r.word(); let fault = r.byte();
        let n = r.word() as usize; let image_capacity = r.word(); let image = r.take(n);
        let needs = std::array::from_fn(|_| r.word()); let route = r.byte();
        let ready_capacity = r.word(); let ready_limit = r.word(); let ready_head = r.option_word(); let ready_len = r.word();
        let ready_initial = r.initial(); let ready_arena = [r.word(), r.word(), r.word()]; let ordinal = r.word();
        assert_eq!(r.at, bytes.len());
        Decoded { capacity, limit, heads, lengths, initial, expected, records, used, arena, arena_capacity,
            baseline, retained, phase, completed, active, fault, image, image_capacity, needs, route,
            ready_capacity, ready_limit, ready_head, ready_len, ready_initial, ready_arena, ordinal }
    }
    fn evicted_bits(bytes: &[u8]) -> Vec<Vec<u32>> {
        let mut r = Reader { bytes, at: 0 }; let mut all = Vec::new();
        for _ in 0..4 {
            assert_eq!(r.byte(), 1); let shape = r.word(); let stride = r.word() as i64;
            let backing = r.word(); let capacity = r.word(); let offset = r.word(); let length = r.word();
            assert_eq!(shape, length); assert_eq!(stride, -1); assert!(backing <= capacity && offset < backing);
            all.push((0..length).map(|_| u32::from_le_bytes(r.take(4).try_into().unwrap())).collect());
        }
        assert_eq!(r.at, bytes.len()); all
    }
    fn origin_value(value: Origin) -> (u8, u64) {
        match value { Origin::Initial(n) => (1, n as u64), Origin::Appended(n) => (2, n as u64) }
    }
    fn checked_read(live: &PolarRecurrentCell, route: &C1BpttRoute, boundary: Boundary, ordinal: usize) -> Vec<u8> {
        let slot = live.c1_bptt.state.as_ref().unwrap();
        let (arena, witness, controls) = { let s = slot.borrow(); (s.arena.to_vec(), ReadyWitness::read(&s),
            (s.phase, s.completed_cycle, s.active_cycle, s.first_fault, s.used,
             s.initial_head, s.expected_head, s.expected_len, s.retained_bytes, s.expected)) };
        let native = facts(&live.bptt_history); let image = route.image.to_vec();
        let identities; let mut output = vec![0xa5; route.current_control_frame_bytes(live, boundary, ordinal).unwrap()];
        {
            let frame = route.current_control_frame(live, boundary, ordinal, &mut output).unwrap();
            identities = frame.identities; let d = decode(frame.bytes); let s = slot.borrow();
            assert_eq!(identities.route_owner, live as *const PolarRecurrentCell as usize);
            assert_eq!(identities.route_slot, route.slot); assert_eq!(identities.route_state_address, route.state);
            assert_eq!((identities.state_owner, identities.state_slot, identities.state_queue_slot, identities.state_allocation),
                (s.owner, s.slot, s.queue_slot, s.allocation));
            assert_eq!((identities.image_pointer, identities.arena_pointer, identities.ready_allocation, identities.ready_arena_pointer),
                (route.image.as_ptr() as usize, s.arena.as_ptr() as usize, route.ready.allocation, route.ready.arena_pointer));
            assert_eq!((d.capacity, d.limit), (s.capacity as u64, s.limit as u64));
            assert_eq!(d.heads, [s.initial_head.map(|n| n as u64), s.expected_head.map(|n| n as u64)]);
            assert_eq!(d.lengths, [s.initial_len as u64, s.expected_len as u64]);
            for i in 0..5 {
                assert_eq!(d.initial[i], s.initial[i].map(|w| [w.start as u64, w.end as u64, w.storage_bytes as u64]));
                assert_eq!(d.ready_initial[i], route.ready.initial[i].map(|w| [w.start as u64, w.end as u64, w.storage_bytes as u64]));
                assert_eq!(identities.initial[i], s.initial[i].map(|w| w.pointers));
                assert_eq!(identities.ready_initial[i], route.ready.initial[i].map(|w| w.pointers));
                assert_eq!(d.expected[i], s.expected[i].map(origin_value));
            }
            assert_eq!((d.used, d.retained, d.baseline, d.arena_capacity),
                (s.used as u64, s.retained_bytes as u64, s.baseline_bytes as u64, s.arena.capacity() as u64));
            assert_eq!(d.arena, s.arena.as_slice()); assert_eq!(d.active, 0); assert_eq!(d.fault, 0);
            assert_eq!(d.image, image); assert_eq!(d.image_capacity, route.image.capacity() as u64);
            let n = route.needs;
            assert_eq!(d.needs, [n.baseline_image_bytes, n.arena_bytes, n.state_box_bytes, n.retained_payload_reserve_bytes,
                n.baseline_heap_request, n.route_inline_bytes, n.additional_cell_slot_inline_bytes, n.bound_inline_bytes,
                n.checkpoint_storage_request, n.original_queue_slot_bytes, n.original_payload_storage_bytes].map(|v| v as u64));
            assert_eq!((d.ready_capacity, d.ready_limit, d.ready_head, d.ready_len),
                (route.ready.capacity as u64, route.ready.limit as u64, route.ready.head.map(|n| n as u64), route.ready.len as u64));
            assert_eq!(d.ready_arena, [route.ready.arena_len as u64, route.ready.arena_capacity as u64, route.ready.baseline_bytes as u64]);
            assert_eq!(d.ordinal, ordinal as u64);
            for i in 0..4 {
                match (&d.records[i], &s.records[i]) {
                    (None, None) => assert!(identities.appended[i].is_none() && identities.evicted[i].is_none()),
                    (Some(w), Some(record)) => {
                        assert_eq!(w.before, record.before_len as u64);
                        assert_eq!(w.appended, [record.appended.start as u64, record.appended.end as u64, record.appended.storage_bytes as u64]);
                        assert_eq!(w.origin, record.evicted_origin.map(origin_value));
                        assert_eq!(identities.appended[i], Some(record.appended.pointers));
                        match (w.evicted, &record.evicted) {
                            (None, None) => assert!(identities.evicted[i].is_none()),
                            (Some(bytes), Some(snapshot)) => {
                                assert_eq!(evicted_bits(bytes), arrays(snapshot).iter().map(|a| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>());
                                assert_eq!(identities.evicted[i], Some(arrays(snapshot).map(|a| a.as_ptr() as usize)));
                            }, _ => panic!("eviction presence"),
                        }
                    }, _ => panic!("record presence"),
                }
            }
        }
        let first = output.to_vec();
        let repeated = route.current_control_frame(live, boundary, ordinal, &mut output).unwrap();
        assert_eq!(repeated.bytes, first); assert_eq!(repeated.identities, identities); drop(repeated);
        let s = slot.borrow(); assert_eq!(s.arena, arena); assert_eq!(ReadyWitness::read(&s), witness);
        assert_eq!((s.phase, s.completed_cycle, s.active_cycle, s.first_fault, s.used,
            s.initial_head, s.expected_head, s.expected_len, s.retained_bytes, s.expected), controls);
        assert_eq!(facts(&live.bptt_history), native); assert_eq!(route.image, image);
        drop(s); assert!(slot.try_borrow_mut().is_ok()); output
    }
    #[test]
    fn control_frame_repeats_all_quiescent_boundaries_without_payload_or_identity_changes() {
        for (length, limit, shifts, pushes) in [(3, 3, 4, 2), (3, 3, 4, 0), (0, 0, 2, 2), (0, 0, 2, 0)] {
            let mut live = cell(5, length, limit, shifts); let mut route = capture(&mut live); let baseline = route.image.to_vec();
            let bytes = checked_read(&live, &route, Boundary::Ready93, 0); let d = decode(&bytes);
            assert_eq!((d.phase, d.route, d.completed, d.used), (1, 1, 93, 0));
            for (number, boundary, phase) in [(94, Boundary::Ready94, 1), (95, Boundary::Complete95, 3)] {
                cycle(&mut route, &mut live, number, pushes);
                let bytes = checked_read(&live, &route, boundary, 0); let d = decode(&bytes);
                assert_eq!((d.phase, d.route, d.completed), (phase, 1, number as u64));
            }
            route.prepare_rewind(&mut live, 95, &baseline).unwrap().commit_queue_only().unwrap();
            let bytes = checked_read(&live, &route, Boundary::Restored93, 0); let d = decode(&bytes);
            assert_eq!((d.phase, d.route, d.completed), (5, 2, 95));
            assert!(d.arena[d.baseline as usize..].iter().all(|&b| b == 0));
            route.rearm_bptt_only(&mut live, 93, 1).unwrap();
            let bytes = checked_read(&live, &route, Boundary::Ready93, 1); let d = decode(&bytes);
            assert_eq!((d.phase, d.route, d.completed, d.ordinal), (1, 1, 93, 1));
        }
    }
    #[test]
    fn control_frame_decodes_all_record_payloads_and_learned_empty_head() {
        let mut live = cell(5, 0, 0, 2); let mut route = capture(&mut live);
        cycle(&mut route, &mut live, 94, 2); cycle(&mut route, &mut live, 95, 2);
        let bytes = checked_read(&live, &route, Boundary::Complete95, 0); let d = decode(&bytes);
        assert_eq!(d.used, 4); assert!(d.ready_head.is_none() && d.heads[0].is_some());
        assert!(d.initial.iter().all(Option::is_none)); assert!(d.expected.iter().all(Option::is_none));
        for record in d.records.iter().flatten() {
            let bits = evicted_bits(record.evicted.unwrap());
            assert_eq!(bits[0][1], 0x8000_0000); assert_eq!(bits[0][0] & 0x7fc0_0000, 0x7fc0_0000);
        }
    }
    #[test]
    fn control_frame_keeps_raw_needs_and_ordinal_separate_from_queue_values() {
        let mut live = cell(5, 1, 3, 1); let mut route = capture(&mut live);
        let native = facts(&live.bptt_history);
        let before = checked_read(&live, &route, Boundary::Ready93, 0);
        route.needs.route_inline_bytes += 1; route.branch_ordinal = 3;
        let after = checked_read(&live, &route, Boundary::Ready93, 3);
        assert_ne!(before, after); assert_eq!(decode(&after).ordinal, 3);
        assert_eq!(decode(&after).needs[5], decode(&before).needs[5] + 1);
        assert_eq!(decode(&after).image, decode(&before).image);
        assert_eq!(facts(&live.bptt_history), native);
        // Valid diagnostic request scalar/private ordinal setup is not admission.
    }
    #[test]
    fn control_frame_rejects_size_owner_boundary_and_borrow_before_output() {
        let mut live = cell(5, 1, 3, 1); let route = capture(&mut live); let foreign = cell(5, 1, 3, 1);
        let length = route.current_control_frame_bytes(&live, Boundary::Ready93, 0).unwrap();
        for size in [length - 1, length + 1] {
            let mut output = vec![0xa5; size];
            assert_eq!(route.current_control_frame(&live, Boundary::Ready93, 0, &mut output).err(), Some(C1BpttFault::Image));
            assert!(output.iter().all(|&b| b == 0xa5));
        }
        let mut output = vec![0x5a; length];
        assert_eq!(route.current_control_frame(&foreign, Boundary::Ready93, 0, &mut output).err(), Some(C1BpttFault::Owner));
        assert_eq!(route.current_control_frame(&live, Boundary::Ready93, 1, &mut output).err(), Some(C1BpttFault::Cycle));
        assert_eq!(route.current_control_frame(&live, Boundary::Complete95, 0, &mut output).err(), Some(C1BpttFault::Phase));
        let loan = live.c1_bptt.state.as_ref().unwrap().borrow();
        assert_eq!(route.current_control_frame(&live, Boundary::Ready93, 0, &mut output).err(), Some(C1BpttFault::Borrowed));
        assert!(output.iter().all(|&b| b == 0x5a)); drop(loan);
        assert!(route.current_control_frame_bytes(&live, Boundary::Ready93, 0).is_ok());
    }
    #[test]
    fn control_frame_corrupt_journal_arena_and_stored_fault_are_not_repaired() {
        for case in 0..4 {
            let mut live = cell(5, 3, 3, 4); let mut route = capture(&mut live);
            cycle(&mut route, &mut live, 94, 2);
            let length = route.current_control_frame_bytes(&live, Boundary::Ready94, 0).unwrap();
            let mut held = None;
            { let mut s = live.c1_bptt.state.as_ref().unwrap().borrow_mut();
                match case { 0 => s.used = 5, 1 => held = s.records[0].take(),
                    2 => s.arena[0] ^= 1, _ => s.first_fault = Some(C1BpttFault::InterruptedCommit) }
            }
            let slot = live.c1_bptt.state.as_ref().unwrap(); let native = facts(&live.bptt_history);
            let (used, arena, fault) = { let s = slot.borrow(); (s.used, s.arena.to_vec(), s.first_fault) };
            let mut output = vec![0xa5; length];
            let expected = match case { 0 | 1 => C1BpttFault::Record,
                2 => C1BpttFault::Image, _ => C1BpttFault::InterruptedCommit };
            assert_eq!(route.current_control_frame(&live, Boundary::Ready94, 0, &mut output).err(), Some(expected));
            assert!(output.iter().all(|&b| b == 0xa5));
            let s = slot.borrow(); assert_eq!((s.used, &s.arena, s.first_fault), (used, &arena, fault));
            if case == 1 { assert!(s.records[0].is_none()); }
            assert_eq!(facts(&live.bptt_history), native); assert_eq!(route.route_state, RouteState::Usable);
            drop(s); drop(held); // Removed record stays owned throughout inspection.
        }
    }
    #[test]
    fn control_frame_missing_or_replaced_slot_is_rejected() {
        let mut live = cell(5, 1, 3, 1); let route = capture(&mut live);
        let original = live.c1_bptt.state.take().unwrap(); let mut output = vec![0x5a; 4096];
        assert_eq!(route.current_control_frame(&live, Boundary::Ready93, 0, &mut output).err(), Some(C1BpttFault::MissingSlot));
        let mut foreign = cell(5, 1, 3, 1); let _foreign_route = capture(&mut foreign);
        live.c1_bptt.state = foreign.c1_bptt.state.take();
        assert_eq!(route.current_control_frame(&live, Boundary::Ready93, 0, &mut output).err(), Some(C1BpttFault::Owner));
        assert!(output.iter().all(|&b| b == 0x5a));
        let held_foreign = live.c1_bptt.state.replace(original);
        assert!(route.current_control_frame_bytes(&live, Boundary::Ready93, 0).is_ok()); drop(held_foreign);
    }
}
