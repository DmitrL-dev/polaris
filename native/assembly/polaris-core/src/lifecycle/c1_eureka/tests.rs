//! Native definitions NOT_RUN. No Organism/birth or explicit clock/RNG calls.
//! Library internals and actual binary/std correspondence remain unqualified.
//! Direct oracle is independent of production encoding. Empty-head probes are
//! test-only scalar push/pop_back with spare capacity, conditional on pinned std.
use super::*;
struct Pair { cal: EurekaCalibrator, cycles: VecDeque<usize>, origin: C1EurekaOrigin }
#[derive(Debug, PartialEq)]
struct Geometry { len: usize, capacity: usize, head: usize, origin: Option<usize> }
#[derive(Debug, PartialEq)]
struct Oracle { cap: usize, recent: Vec<u32>, recent_geometry: Geometry,
    cycles: Vec<usize>, cycle_geometry: Geometry }
fn occupied_head<T>(q: &VecDeque<T>) -> usize {
    let (a, b) = q.as_slices();
    (a.as_ptr() as usize - b.as_ptr() as usize) / size_of::<T>()
}
fn geometry<T: Copy>(q: &mut VecDeque<T>, origin: &C1EurekaOrigin, marker: T) -> Geometry {
    let capacity = q.capacity(); let len = q.len();
    let h = if capacity == 0 { 0 } else if len != 0 { occupied_head(q) } else {
        q.push_back(marker); let h = occupied_head(q); q.pop_back();
        assert_eq!((q.len(), q.capacity()), (len, capacity)); h
    };
    Geometry { len, capacity, head: h, origin: origin.0 }
}
fn oracle(p: &mut Pair) -> Oracle {
    Oracle { cap: p.cal.cap, recent: p.cal.recent.iter().map(|f| f.to_bits()).collect(),
        recent_geometry: geometry(&mut p.cal.recent, &p.cal.c1_recent_origin, 0.0),
        cycles: p.cycles.iter().copied().collect(), cycle_geometry: geometry(&mut p.cycles, &p.origin, 0) }
}
fn pair() -> Box<Pair> {
    Box::new(Pair { cal: EurekaCalibrator { recent: VecDeque::with_capacity(128), cap: 1000,
        c1_recent_origin: C1EurekaOrigin::native() }, cycles: VecDeque::with_capacity(8),
        origin: C1EurekaOrigin::native() })
}
fn capture(p: &Pair) -> C1EurekaCheckpoint {
    let n = checkpoint_needs(&p.cal, &p.cycles, &p.origin).unwrap();
    C1EurekaCheckpoint::capture_at_c93(&p.cal, &p.cycles, &p.origin, 93, n.heap_request).unwrap()
}
fn image(c: &C1EurekaCheckpoint) -> Vec<u8> {
    let mut out = vec![0; c.image_bytes().unwrap()]; c.canonical_bytes(&mut out).unwrap(); out
}
fn restore(c: &C1EurekaCheckpoint, p: &mut Pair) {
    c.prepare_restore(&image(c), LIMIT).unwrap().bind_to(&mut p.cal, &mut p.cycles,
        &mut p.origin, 95).unwrap().commit().unwrap();
}
fn replay(p: &mut Pair) -> [bool; 2] {
    let out = [p.cal.observe(0.25), p.cal.observe(0.25)];
    // Explicit fixture intervention, not a reproduction of the lifecycle's
    // conditional is_eureka writer. It exercises the second captured history.
    p.origin.track_last_pop(&p.cycles);
    p.cycles.pop_front();
    p.cycles.push_back(95);
    out
}
#[test]
fn actual_two_observes_restore_repeat_and_missing_calibrator_control() {
    let mut p = pair();
    for _ in 0..99 { p.cal.recent.push_back(0.0); }
    p.cycles.push_back(92); p.cycles.push_back(93);
    let before = oracle(&mut p); let c = capture(&p);
    let first_verdicts = replay(&mut p);
    let first_after = oracle(&mut p);
    assert_eq!(first_verdicts, [false, true]);
    assert_ne!(first_after, before);
    restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
    let repeated_verdicts = replay(&mut p);
    assert_eq!(repeated_verdicts, first_verdicts);
    assert_eq!(oracle(&mut p), first_after);
    // Deliberately restore only the cycle queue/origin. Detection ends this
    // negative control; no observe/replay follows the rejected baseline check.
    p.cycles = VecDeque::with_capacity(before.cycle_geometry.capacity);
    p.cycles.push_back(92); p.cycles.push_back(93);
    p.origin = C1EurekaOrigin(before.cycle_geometry.origin);
    let omitted = oracle(&mut p);
    assert_eq!(omitted.cycles, before.cycles);
    assert_eq!(omitted.cycle_geometry, before.cycle_geometry);
    assert_ne!(omitted, before);
    assert_eq!(c.verify_c93(&p.cal, &p.cycles, &p.origin, 93), Err(C1EurekaFault::Image));
    // Leaf rejection only: no claim that the whole controller was admitted.
}
#[test]
fn cap_zero_tracks_and_restores_known_nonzero_empty_heads() {
    let mut p = pair(); p.cal = EurekaCalibrator::new(4); p.cal.cap = 0;
    assert!(!p.cal.observe(0.25));
    assert!(p.cal.recent.is_empty()); assert_eq!(p.cal.c1_recent_origin.0, Some(1));
    assert_eq!(geometry(&mut p.cal.recent, &p.cal.c1_recent_origin, 0.0).head, 1);
    let before = oracle(&mut p); let c = capture(&p);
    p.cal.observe(0.25); assert_eq!(p.cal.c1_recent_origin.0, Some(2));
    restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
    p.cal.observe(0.25); assert_eq!(p.cal.c1_recent_origin.0, Some(2));
}
#[test]
fn cycles_last_pop_tracks_nonzero_empty_then_restores() {
    let mut p = pair(); p.cycles.push_back(1); p.cycles.push_back(2);
    while !p.cycles.is_empty() {
        p.origin.track_last_pop(&p.cycles); p.cycles.pop_front();
    }
    assert_eq!(p.origin.0, Some(2));
    assert_eq!(geometry(&mut p.cycles, &p.origin, 0).head, 2);
    let before = oracle(&mut p); let c = capture(&p);
    p.cycles.push_back(94); p.origin.track_last_pop(&p.cycles); p.cycles.pop_front();
    restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
}
#[test]
fn default_zero_capacity_unknown_and_contradictory_origin_domains() {
    let mut p = pair(); p.cal = EurekaCalibrator::default(); p.cycles = VecDeque::new();
    p.origin = C1EurekaOrigin::unknown();
    assert_eq!(p.cal.cap, 0); assert_eq!(p.cal.c1_recent_origin.0, None);
    let before = oracle(&mut p); let c = capture(&p); restore(&c, &mut p);
    assert_eq!(oracle(&mut p), before);
    assert!(!p.cal.observe(0.25));
    assert!(p.cal.recent.is_empty());
    assert_eq!(p.cal.c1_recent_origin.0, Some(1));
    restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
    p.cal.recent.reserve(4);
    assert!(matches!(checkpoint_needs(&p.cal, &p.cycles, &p.origin), Err(C1EurekaFault::UnknownEmptyHead)));
    p.cal.c1_recent_origin = C1EurekaOrigin(Some(p.cal.recent.capacity()));
    assert!(matches!(checkpoint_needs(&p.cal, &p.cycles, &p.origin), Err(C1EurekaFault::Head)));
    p.cal.recent = VecDeque::new(); p.cal.c1_recent_origin = C1EurekaOrigin(Some(1));
    assert!(matches!(checkpoint_needs(&p.cal, &p.cycles, &p.origin), Err(C1EurekaFault::Head)));
}
#[test]
fn wrapped_values_exact_capacities_nan_payload_and_signed_zero() {
    let mut p = pair();
    p.cal.recent = VecDeque::with_capacity(8);
    for i in 0..8 { p.cal.recent.push_back(i as f32); p.cycles.push_back(i); }
    for _ in 0..6 { p.cal.recent.pop_front(); p.cycles.pop_front(); }
    for i in 8..11 { p.cal.recent.push_back(i as f32); p.cycles.push_back(i); }
    p.cal.recent[0] = f32::from_bits(0x7fc01234); p.cal.recent[1] = -0.0;
    assert!(!p.cal.recent.as_slices().1.is_empty()); assert!(!p.cycles.as_slices().1.is_empty());
    let before = oracle(&mut p); let c = capture(&p);
    p.cal.recent.reserve(50); p.cycles.reserve(40); p.cal.cap = 0;
    restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
    p.cal.recent[0] = f32::from_bits(0x7fc05678);
    assert!(c.verify_c93(&p.cal, &p.cycles, &p.origin, 93).is_err());
    restore(&c, &mut p); p.cal.recent[1] = 0.0;
    assert!(c.verify_c93(&p.cal, &p.cycles, &p.origin, 93).is_err());
    restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
}
#[test]
fn each_declared_pair_field_and_nonempty_origin_is_observable() {
    for change in 0..5 {
        let mut p = pair(); p.cal.recent.push_back(0.5); p.cycles.push_back(92);
        let before = oracle(&mut p); let c = capture(&p);
        match change {
            0 => p.cal.cap = 0,
            1 => p.cal.recent[0] = -0.0,
            2 => p.cal.c1_recent_origin = C1EurekaOrigin::unknown(),
            3 => p.cycles[0] = 91,
            4 => p.origin = C1EurekaOrigin::unknown(),
            _ => unreachable!(),
        }
        assert_ne!(oracle(&mut p), before);
        assert!(c.verify_c93(&p.cal, &p.cycles, &p.origin, 93).is_err());
        restore(&c, &mut p); assert_eq!(oracle(&mut p), before);
    }
}
#[test]
fn whole_clone_gets_zero_origin_while_serde_and_default_remain_unknown() {
    let mut p = pair(); p.cal = EurekaCalibrator::new(4); p.cal.cap = 0; p.cal.observe(0.25);
    let cloned = p.cal.clone(); assert_eq!(cloned.c1_recent_origin.0, Some(0));
    assert_eq!(p.cal.c1_recent_origin.0, Some(1));
    let cycle_clone = p.cycles.clone(); let origin_clone = p.origin.clone();
    assert_eq!(origin_clone.0, Some(0));
    assert!(checkpoint_needs(&cloned, &cycle_clone, &origin_clone).is_ok());
    let mut json = serde_json::to_value(&p.cal).unwrap();
    json["c1_recent_origin"] = serde_json::json!(1);
    let mut decoded: EurekaCalibrator = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.c1_recent_origin.0, None);
    decoded.recent.reserve(4);
    assert!(matches!(checkpoint_needs(&decoded, &p.cycles, &p.origin), Err(C1EurekaFault::UnknownEmptyHead)));
}
#[test]
fn fresh_current_and_saved_frames_have_three_original_slot_ids() {
    let mut p = pair(); p.cal.recent.push_back(0.0); let c = capture(&p); let saved = image(&c);
    p.cal.observe(0.25); let before = oracle(&mut p);
    let mut out = vec![0; c.current_frame_bytes(&p.cal, &p.cycles, &p.origin).unwrap()];
    let mut ids = [0usize; 3];
    c.current_frame(&p.cal, &p.cycles, &p.origin, &mut out, &mut ids).unwrap();
    let current = u64::from_le_bytes(out[16..24].try_into().unwrap()) as usize;
    assert_ne!(&out[32..32 + current], saved.as_slice()); assert_eq!(&out[32 + current..], saved.as_slice());
    assert_eq!(ids, [&p.cal as *const EurekaCalibrator as usize,
        &p.cycles as *const VecDeque<usize> as usize, &p.origin as *const C1EurekaOrigin as usize]);
    let first = out.clone(); c.current_frame(&p.cal, &p.cycles, &p.origin, &mut out, &mut ids).unwrap();
    assert_eq!(out, first); assert_eq!(oracle(&mut p), before);
    assert!(matches!(c.current_frame(&p.cal, &p.cycles, &p.origin, &mut out, &mut [0usize; 2]), Err(C1EurekaFault::Image)));
    let mut short = vec![0; out.len() - 1]; let mut long = vec![0; out.len() + 1];
    assert!(matches!(c.current_frame(&p.cal, &p.cycles, &p.origin, &mut short, &mut ids), Err(C1EurekaFault::Image)));
    assert!(matches!(c.current_frame(&p.cal, &p.cycles, &p.origin, &mut long, &mut ids), Err(C1EurekaFault::Image)));
}
#[test]
fn all_three_owner_slots_cycles_grants_and_images_refuse_prewrite() {
    let mut p = pair(); let mut other = pair(); let before = oracle(&mut p);
    let needs = checkpoint_needs(&p.cal, &p.cycles, &p.origin).unwrap();
    assert!(matches!(C1EurekaCheckpoint::capture_at_c93(&p.cal, &p.cycles, &p.origin, 94, LIMIT), Err(C1EurekaFault::Cycle)));
    assert!(matches!(C1EurekaCheckpoint::capture_at_c93(&p.cal, &p.cycles, &p.origin, 93, needs.heap_request - 1), Err(C1EurekaFault::Grant)));
    assert!(matches!(C1EurekaCheckpoint::capture_at_c93(&p.cal, &p.cycles, &p.origin, 93, LIMIT + 1), Err(C1EurekaFault::Grant)));
    let c = capture(&p); let saved = image(&c);
    assert!(matches!(c.verify_c93(&other.cal, &p.cycles, &p.origin, 93), Err(C1EurekaFault::Owner)));
    assert!(matches!(c.verify_c93(&p.cal, &other.cycles, &p.origin, 93), Err(C1EurekaFault::Owner)));
    assert!(matches!(c.verify_c93(&p.cal, &p.cycles, &other.origin, 93), Err(C1EurekaFault::Owner)));
    assert!(matches!(c.verify_c93(&p.cal, &p.cycles, &p.origin, 94), Err(C1EurekaFault::Cycle)));
    assert!(matches!(c.prepare_restore(&saved, LIMIT).unwrap().bind_to(&mut other.cal,
        &mut p.cycles, &mut p.origin, 95), Err(C1EurekaFault::Owner)));
    assert!(matches!(c.prepare_restore(&saved, LIMIT).unwrap().bind_to(&mut p.cal,
        &mut p.cycles, &mut p.origin, 94), Err(C1EurekaFault::Cycle)));
    let stage = c.prepare_restore(&saved, LIMIT).unwrap(); let h = stage.retained_heap_bound();
    assert_eq!(needs.heap_request, h + needs.image_bytes);
    assert!(matches!(c.prepare_restore(&saved, h - 1), Err(C1EurekaFault::Grant)));
    assert!(matches!(c.prepare_restore(&saved, LIMIT + 1), Err(C1EurekaFault::Grant)));
    for bad in [saved[..saved.len() - 1].to_vec(), {
        let mut b = saved.clone(); b.push(0); b
    }, { let mut b = saved.clone(); b[0] ^= 1; b }] {
        assert!(matches!(c.prepare_restore(&bad, LIMIT), Err(C1EurekaFault::Image)));
        assert_eq!(oracle(&mut p), before);
    }
    let stage = c.prepare_restore(&saved, LIMIT).unwrap(); assert_eq!(oracle(&mut p), before);
    stage.bind_to(&mut p.cal, &mut p.cycles, &mut p.origin, 95).unwrap().commit().unwrap();
    assert_eq!(oracle(&mut p), before);
    p.cal.c1_recent_origin = C1EurekaOrigin::unknown(); let invalid = oracle(&mut p);
    assert!(matches!(c.prepare_restore(&saved, LIMIT).unwrap().bind_to(&mut p.cal,
        &mut p.cycles, &mut p.origin, 95), Err(C1EurekaFault::UnknownEmptyHead)));
    assert_eq!(oracle(&mut p), invalid);
}
