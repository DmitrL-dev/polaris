//! Prospective native oracles. Definitions only: no execution is claimed.
use super::*;

fn record(n: usize) -> CepMeasurement {
    CepMeasurement { cycle: 700 + n, model_bits: f32::from_bits(0x8000_0000),
        prediction_bits: f32::from_bits(0x7fc0_1234 + n as u32),
        baseline_bits: f32::from_bits(0x3f80_0001 + n as u32),
        efficiency: f32::from_bits(0xbf80_0001 + n as u32), active_synapses: 900 + n }
}

// Independent field-level oracle: it does not call encode/copy_values/matches.
// Slice lengths also expose the wrapped layout of a full deque.
#[derive(Debug, PartialEq, Eq)]
struct Observation {
    geometry: (usize, usize, usize, usize),
    records: Vec<(usize, u32, u32, u32, u32, usize)>,
    scalars: (u32, u32, u64),
    origin: Option<usize>,
}
fn observe(live: &CompressionEfficiency) -> Observation {
    let (a, b) = live.history.as_slices();
    Observation {
        geometry: (live.history.len(), live.history.capacity(), a.len(), b.len()),
        records: live.history.iter().map(|m| (m.cycle, m.model_bits.to_bits(),
            m.prediction_bits.to_bits(), m.baseline_bits.to_bits(),
            m.efficiency.to_bits(), m.active_synapses)).collect(),
        scalars: (live.best_efficiency.to_bits(), live.sum_eff.to_bits(), live.n_measurements),
        origin: live.c1_history_origin.0,
    }
}
fn wrapped() -> Box<CompressionEfficiency> {
    assert!(platform().is_ok());
    let mut live = Box::new(CompressionEfficiency::new());
    live.history = VecDeque::with_capacity(7);
    assert_eq!(live.history.capacity(), 7);
    for n in 0..7 { live.history.push_back(record(n)); }
    for _ in 0..3 { live.history.pop_front(); }
    for n in 7..10 { live.history.push_back(record(n)); }
    assert_eq!((live.history.as_slices().0.len(), live.history.as_slices().1.len()), (4, 3));
    live.best_efficiency = f32::NEG_INFINITY;
    live.sum_eff = f32::from_bits(0x8000_0000);
    live.n_measurements = 12_345;
    live
}
fn capture(live: &CompressionEfficiency) -> C1CepCheckpoint {
    C1CepCheckpoint::capture_at_c93(live, 93, checkpoint_needs(live).unwrap().heap_request).unwrap()
}

#[test]
fn wrapped_history_lifetime_payload_and_capacity_restore_in_same_slot() {
    let mut live = wrapped();
    let owner = &*live as *const CompressionEfficiency as usize;
    let expected = observe(&live);
    assert_eq!(expected.records[0], (703, 0x8000_0000, 0x7fc0_1237,
        0x3f80_0004, 0xbf80_0004, 903));
    let baseline = capture(&live);
    let section = baseline.bytes.clone();
    live.history = VecDeque::with_capacity(19);
    live.history.push_back(record(99));
    live.best_efficiency = 8.0; live.sum_eff = 13.0; live.n_measurements = 99_999;
    live.c1_history_origin = C1CepOrigin(None);
    assert_ne!(observe(&live), expected);
    let staged = baseline.prepare_restore(&section, heap(&baseline.saved.history).unwrap()).unwrap();
    staged.bind_to(&mut live, 95).unwrap().commit().unwrap();
    assert_eq!(&*live as *const CompressionEfficiency as usize, owner);
    assert_eq!(observe(&live), expected);
    baseline.verify_c93(&live, 93).unwrap();
}

#[test]
fn known_empty_head_survives_and_is_exposed_by_later_append() {
    let mut live = wrapped();
    live.history = VecDeque::with_capacity(7);
    for _ in 0..3 { live.history.push_back(record(0)); live.history.pop_front(); }
    live.c1_history_origin = C1CepOrigin(Some(3));
    let baseline = capture(&live);
    let section = baseline.bytes.clone();
    live.history.push_back(record(20));
    baseline.prepare_restore(&section, 7 * size_of::<CepMeasurement>()).unwrap()
        .bind_to(&mut live, 95).unwrap().commit().unwrap();
    assert!(live.history.is_empty());
    assert_eq!(live.c1_history_origin.0, Some(3));
    // Do not trust the metadata alone: fill all slots to reveal actual head.
    for n in 0..7 { live.history.push_back(record(n)); }
    assert_eq!((live.history.as_slices().0.len(), live.history.as_slices().1.len()), (4, 3));
}

#[test]
fn unknown_allocated_empty_is_rejected_but_unallocated_empty_is_observable() {
    let mut live = wrapped();
    live.history = VecDeque::with_capacity(7);
    live.c1_history_origin = C1CepOrigin::default();
    let before = observe(&live);
    assert!(matches!(checkpoint_needs(&live), Err(C1CepFault::UnknownEmptyHead)));
    assert!(matches!(C1CepCheckpoint::capture_at_c93(&live, 93, LIMIT),
        Err(C1CepFault::UnknownEmptyHead)));
    assert_eq!(observe(&live), before);
    live.history = VecDeque::new();
    let baseline = capture(&live);
    baseline.verify_c93(&live, 93).unwrap();
    assert_eq!(baseline.saved.origin, None);
}

#[test]
fn wrong_section_and_short_grants_leave_original_unchanged() {
    let live = wrapped();
    let before = observe(&live);
    let needs = checkpoint_needs(&live).unwrap();
    assert!(matches!(C1CepCheckpoint::capture_at_c93(&live, 93, needs.heap_request - 1),
        Err(C1CepFault::Grant)));
    let baseline = capture(&live);
    let mut damaged = baseline.bytes.clone();
    damaged[0] ^= 1;
    assert!(matches!(baseline.prepare_restore(&damaged, LIMIT), Err(C1CepFault::Image)));
    assert!(matches!(baseline.prepare_restore(&baseline.bytes, heap(&live.history).unwrap() - 1),
        Err(C1CepFault::Grant)));
    assert_eq!(observe(&live), before);
}

#[test]
fn wrong_owner_and_wrong_cycle_are_refused_before_write() {
    let live = wrapped();
    let baseline = capture(&live);
    let mut other = wrapped();
    let before = observe(&other);
    assert!(matches!(baseline.prepare_restore(&baseline.bytes, LIMIT).unwrap()
        .bind_to(&mut other, 95), Err(C1CepFault::Owner)));
    assert_eq!(observe(&other), before);
    assert!(matches!(C1CepCheckpoint::capture_at_c93(&live, 94, LIMIT), Err(C1CepFault::Cycle)));
    assert!(matches!(baseline.verify_c93(&live, 95), Err(C1CepFault::Cycle)));
    assert!(matches!(baseline.prepare_restore(&baseline.bytes, LIMIT).unwrap()
        .bind_to(&mut other, 94), Err(C1CepFault::Cycle)));
    assert_eq!(observe(&other), before);
}

#[test]
fn saved_corruption_is_refused_and_current_frame_contains_both_images() {
    let mut live = wrapped();
    let mut baseline = capture(&live);
    let saved = baseline.bytes.clone();
    live.sum_eff = 17.0;
    let before = observe(&live);
    let now_len = baseline.current_image_bytes(&live).unwrap();
    let mut out = vec![0; baseline.current_frame_bytes(&live).unwrap()];
    let mut identities = [0usize; 1];
    baseline.current_frame(&live, &mut out, &mut identities).unwrap();
    assert_eq!(&out[0..8], b"C1CPFR01");
    assert_eq!(&out[32 + now_len..], saved.as_slice());
    assert_ne!(&out[32..32 + now_len], saved.as_slice());
    assert_eq!(identities, [&*live as *const CompressionEfficiency as usize]);
    assert_eq!(observe(&live), before);
    baseline.saved.n_measurements += 1;
    assert!(matches!(baseline.prepare_restore(&saved, LIMIT), Err(C1CepFault::Image)));
    assert_eq!(observe(&live), before);
}

#[test]
fn native_clone_has_new_contiguous_storage_and_no_original_authority() {
    let live = wrapped();
    let baseline = capture(&live);
    let cloned = live.clone();
    assert_eq!(observe(&cloned).records, observe(&live).records);
    assert_eq!(cloned.c1_history_origin.0, Some(0));
    assert_eq!(cloned.history.as_slices().1.len(), 0);
    assert!(matches!(baseline.verify_c93(&cloned, 93), Err(C1CepFault::Owner)));
    capture(&cloned).verify_c93(&cloned, 93).unwrap();
}

#[test]
fn checkpoint_accounts_for_staged_history_and_wire_bytes() {
    let live = wrapped();
    let needs = checkpoint_needs(&live).unwrap();
    let checkpoint = capture(&live);
    assert_eq!(needs.heap_request, checkpoint.heap_request());
    assert!(scratch_inline_bytes().unwrap() > 0);
    let mut buffer = vec![0; needs.image_bytes];
    let image = checkpoint.canonical_bytes(&mut buffer).unwrap();
    assert_eq!(image, &checkpoint.bytes);
    let grant = heap(&live.history).unwrap();
    let staged = checkpoint.prepare_restore(image, grant).unwrap();
    assert_eq!(staged.retained_heap_bound(), grant);
}
