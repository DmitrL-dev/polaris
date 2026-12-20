//! Native fixture definitions NOT_RUN. No Organism or actual birth.
//! No explicit clock/RNG calls; library internals and resolution are unqualified.
//! Direct oracle does not call leaf codec/comparators. Head observation shares
//! the conditional pinned std premise; it is not independent binary qualification.
use super::*;
use crate::immune_system::{AnomalyLevel, DriftLevel, ImmuneVerdict, ThreatVerdict};
use crate::meiosis_gate::{MIN_MYELIN_FOR_GATE, MYELIN_PLATEAU_DELTA,
    PLATEAU_HYPOTHESES_REQUIRED, QUARANTINE_SILENCE_REQUIRED};

#[derive(Debug, PartialEq)]
struct Geometry { capacity: usize, head: Option<usize>, origin: bool }
fn geometry<T>(q: &VecDeque<T>, origin: &C1EmptyOrigin) -> Geometry {
    let head = if q.is_empty() {
        if q.capacity() == 0 || origin.0 { Some(0) } else { None }
    } else {
        let (a, b) = q.as_slices();
        Some((a.as_ptr() as usize - b.as_ptr() as usize) / size_of::<T>())
    };
    Geometry { capacity: q.capacity(), head, origin: origin.0 }
}
#[derive(Debug, PartialEq)]
enum StatusOracle {
    Closed { reason: String, capacity: usize },
    Open { silence: usize, plateau: usize, myelin: u32 },
}
#[derive(Debug, PartialEq)]
struct Oracle {
    silence: usize,
    quarantines: u64,
    myelin_geometry: Geometry,
    myelin_values: Vec<(usize, u32)>,
    jump_geometry: Geometry,
    jumps: Vec<(usize, u32, u32, u32)>,
    cycle: usize,
    myelin: u32,
    status: StatusOracle,
    openings: u64,
}
fn oracle(value: &Option<MeiosisGate>) -> Option<Oracle> {
    value.as_ref().map(|g| Oracle {
        silence: g.quarantine_silence_cycles,
        quarantines: g.total_quarantine_events,
        myelin_geometry: geometry(&g.myelin_at_hypothesis, &g.c1_myelin_empty_head_zero),
        myelin_values: g.myelin_at_hypothesis.iter().map(|&(c, m)| (c, m.to_bits())).collect(),
        jump_geometry: geometry(&g.recent_jumps, &g.c1_jumps_empty_head_zero),
        jumps: g.recent_jumps.iter().map(|j| (j.cycle, j.from_myelin.to_bits(),
            j.to_myelin.to_bits(), j.delta.to_bits())).collect(),
        cycle: g.last_cycle,
        myelin: g.last_myelin.to_bits(),
        status: match &g.last_status {
            GateStatus::Closed { reason } => StatusOracle::Closed {
                reason: reason.to_string(), capacity: reason.capacity(),
            },
            GateStatus::Open { silence_cycles, plateau_hypotheses, myelin } =>
                StatusOracle::Open { silence: *silence_cycles,
                    plateau: *plateau_hypotheses, myelin: myelin.to_bits() },
        },
        openings: g.gate_open_count,
    })
}
fn jump(cycle: usize) -> MyelinJump {
    MyelinJump { cycle, from_myelin: 0.5, to_myelin: 0.501, delta: 0.001 }
}
fn specimen() -> Box<Option<MeiosisGate>> {
    let mut history = VecDeque::with_capacity(8);
    let mut jumps = VecDeque::with_capacity(8);
    for i in 0..8 { history.push_back((i, 0.5)); jumps.push_back(jump(i)); }
    for _ in 0..6 { history.pop_front(); jumps.pop_front(); }
    for i in 8..11 { history.push_back((i, 0.501)); jumps.push_back(jump(i)); }
    let mut reason = String::with_capacity(41);
    reason.push_str("fixture closed");
    Box::new(Some(MeiosisGate {
        quarantine_silence_cycles: 13,
        total_quarantine_events: 2,
        myelin_at_hypothesis: history,
        c1_myelin_empty_head_zero: C1EmptyOrigin::native(),
        recent_jumps: jumps,
        c1_jumps_empty_head_zero: C1EmptyOrigin::native(),
        last_cycle: 93,
        last_myelin: 0.5,
        last_status: GateStatus::Closed { reason },
        gate_open_count: 3,
    }))
}
fn verdict(quarantine: bool) -> ImmuneVerdict {
    ImmuneVerdict {
        safe: !quarantine,
        threat: if quarantine { Some(ThreatVerdict::Quarantine("fixture".into())) } else { None },
        anomaly: AnomalyLevel::Normal,
        drift: DriftLevel::Stable { kl: 0.0 },
        chaos_needed: false,
    }
}
fn capture(value: &Option<MeiosisGate>) -> C1MeiosisCheckpoint {
    let needs = checkpoint_needs(value).unwrap();
    C1MeiosisCheckpoint::capture_at_c93(value, 93, needs.heap_request).unwrap()
}
fn image(cp: &C1MeiosisCheckpoint) -> Vec<u8> {
    let mut out = vec![0; cp.image_bytes().unwrap()];
    cp.canonical_bytes(&mut out).unwrap(); out
}
fn restore(cp: &C1MeiosisCheckpoint, value: &mut Option<MeiosisGate>) {
    cp.prepare_restore(&image(cp), LIMIT).unwrap().bind_to(value, 95).unwrap().commit().unwrap();
}

#[test]
fn absent_capture_native_creation_and_zero_heap_restore() {
    let mut value = Box::new(None);
    let needs = checkpoint_needs(&value).unwrap();
    assert_eq!((needs.image_bytes, needs.heap_request), (25, 25));
    let cp = capture(&value);
    *value = Some(MeiosisGate::new());
    value.as_mut().as_mut().unwrap().tick(94, 0.5, &verdict(false));
    assert!(value.is_some());
    let staged = cp.prepare_restore(&image(&cp), 0).unwrap();
    assert_eq!(staged.retained_heap_bound(), 0);
    staged.bind_to(&mut value, 95).unwrap().commit().unwrap();
    assert!(value.is_none()); cp.verify_c93(&value, 93).unwrap();
}
#[test]
fn present_to_absent_restores_full_present_state() {
    let mut value = specimen(); let before = oracle(&value); let cp = capture(&value);
    *value = None; assert_ne!(oracle(&value), before);
    restore(&cp, &mut value); assert_eq!(oracle(&value), before);
}
#[test]
fn native_healthy_and_quarantine_ticks_94_95_restore() {
    let mut value = specimen(); let before = oracle(&value); let cp = capture(&value);
    let g = value.as_mut().as_mut().unwrap();
    g.tick(94, 0.6, &verdict(false));
    assert_eq!(g.quarantine_silence_cycles, 14);
    g.tick(95, 0.7, &verdict(true));
    assert_eq!((g.quarantine_silence_cycles, g.total_quarantine_events, g.last_cycle), (0, 3, 95));
    assert_eq!(g.last_myelin.to_bits(), 0.7_f32.to_bits());
    restore(&cp, &mut value); assert_eq!(oracle(&value), before);
}
#[test]
fn native_hypothesis_history_wrap_and_prune_roundtrip() {
    let mut value = specimen(); let before = oracle(&value); let cp = capture(&value);
    let g = value.as_mut().as_mut().unwrap();
    for cycle in 94..174 { g.record_hypothesis_event(cycle, 0.5 + cycle as f32 * 0.001); }
    assert_eq!((g.myelin_at_hypothesis.len(), g.recent_jumps.len()), (20, 50));
    assert_eq!(g.myelin_at_hypothesis.front().unwrap().0, 154);
    assert_eq!(g.recent_jumps.front().unwrap().cycle, 124);
    assert_eq!(g.recent_jumps.back().unwrap().cycle, 173);
    restore(&cp, &mut value); assert_eq!(oracle(&value), before);
}
#[test]
fn native_evaluate_status_and_reset_preserve_genome_constants() {
    let mut value = specimen(); let before = oracle(&value); let cp = capture(&value);
    let constants = (MIN_MYELIN_FOR_GATE.to_bits(), MYELIN_PLATEAU_DELTA.to_bits(),
        PLATEAU_HYPOTHESES_REQUIRED, QUARANTINE_SILENCE_REQUIRED);
    let g = value.as_mut().as_mut().unwrap();
    g.last_myelin = 0.0; assert!(!g.evaluate().is_open());
    g.last_myelin = 0.5; g.quarantine_silence_cycles = QUARANTINE_SILENCE_REQUIRED;
    assert!(g.evaluate().is_open()); assert_eq!(g.gate_open_count, 4);
    g.post_meiosis_reset();
    assert!(g.myelin_at_hypothesis.is_empty() && g.recent_jumps.is_empty());
    assert!(g.c1_myelin_empty_head_zero.0 && g.c1_jumps_empty_head_zero.0);
    assert_eq!(geometry(&g.myelin_at_hypothesis, &g.c1_myelin_empty_head_zero).head, Some(0));
    assert_eq!(geometry(&g.recent_jumps, &g.c1_jumps_empty_head_zero).head, Some(0));
    // Append probes observe the first occupied position under the conditional
    // pinned as_slices premise; this is not a raw/private head inspection.
    g.myelin_at_hypothesis.push_back((95, 0.5));
    g.recent_jumps.push_back(jump(95));
    assert_eq!(geometry(&g.myelin_at_hypothesis, &g.c1_myelin_empty_head_zero).head, Some(0));
    assert_eq!(geometry(&g.recent_jumps, &g.c1_jumps_empty_head_zero).head, Some(0));
    assert!(!g.evaluate().is_open());
    assert_eq!(constants, (MIN_MYELIN_FOR_GATE.to_bits(), MYELIN_PLATEAU_DELTA.to_bits(),
        PLATEAU_HYPOTHESES_REQUIRED, QUARANTINE_SILENCE_REQUIRED));
    restore(&cp, &mut value); assert_eq!(oracle(&value), before);
}
#[test]
fn root_jump_and_status_field_omission_controls() {
    for change in 0..19 {
        let mut value = specimen();
        if change >= 15 {
            value.as_mut().as_mut().unwrap().last_status = GateStatus::Open {
                silence_cycles: 50_000, plateau_hypotheses: 5, myelin: 0.5,
            };
        }
        let before = oracle(&value); let cp = capture(&value);
        let g = value.as_mut().as_mut().unwrap();
        match change {
            0 => g.quarantine_silence_cycles += 1,
            1 => g.total_quarantine_events += 1,
            2 => g.myelin_at_hypothesis[0].0 += 1,
            3 => g.c1_myelin_empty_head_zero = C1EmptyOrigin::unknown(),
            4 => g.recent_jumps.push_back(jump(99)),
            5 => g.c1_jumps_empty_head_zero = C1EmptyOrigin::unknown(),
            6 => g.last_cycle += 1,
            7 => g.last_myelin = -0.0,
            8 => if let GateStatus::Closed { reason } = &mut g.last_status { reason.push('!'); },
            9 => g.gate_open_count += 1,
            10 => g.recent_jumps[0].cycle += 1,
            11 => g.recent_jumps[0].from_myelin = -0.0,
            12 => g.recent_jumps[0].to_myelin = -0.0,
            13 => g.recent_jumps[0].delta = -0.0,
            14 => g.last_status = GateStatus::Open { silence_cycles: 1, plateau_hypotheses: 2, myelin: 0.5 },
            15 => if let GateStatus::Open { silence_cycles, .. } = &mut g.last_status { *silence_cycles += 1; },
            16 => if let GateStatus::Open { plateau_hypotheses, .. } = &mut g.last_status { *plateau_hypotheses += 1; },
            17 => if let GateStatus::Open { myelin, .. } = &mut g.last_status { *myelin = -0.0; },
            18 => g.myelin_at_hypothesis[0].1 = -0.0,
            _ => unreachable!(),
        }
        assert_ne!(oracle(&value), before); assert!(cp.verify_c93(&value, 93).is_err());
        restore(&cp, &mut value); assert_eq!(oracle(&value), before);
    }
}
#[test]
fn capacities_heads_order_nan_and_signed_zero_roundtrip() {
    let mut value = specimen(); let g = value.as_mut().as_mut().unwrap();
    assert!(!g.myelin_at_hypothesis.as_slices().1.is_empty());
    assert!(!g.recent_jumps.as_slices().1.is_empty());
    g.last_myelin = f32::from_bits(0x7fc01234);
    g.myelin_at_hypothesis[0].1 = -0.0;
    g.recent_jumps[0].from_myelin = f32::from_bits(0x7fc05678);
    g.recent_jumps[0].to_myelin = -0.0;
    let before = oracle(&value); let cp = capture(&value);
    let g = value.as_mut().as_mut().unwrap();
    g.myelin_at_hypothesis.reserve(50); g.recent_jumps.reserve(100);
    if let GateStatus::Closed { reason } = &mut g.last_status { reason.reserve(100); }
    restore(&cp, &mut value); assert_eq!(oracle(&value), before);
}
#[test]
fn empty_origins_capacity_zero_clone_and_serde_boundaries() {
    let mut value = specimen(); let g = value.as_mut().as_mut().unwrap();
    g.myelin_at_hypothesis = VecDeque::with_capacity(8);
    g.recent_jumps = VecDeque::new(); g.c1_jumps_empty_head_zero = C1EmptyOrigin::unknown();
    let before = oracle(&value); let cp = capture(&value); restore(&cp, &mut value);
    assert_eq!(oracle(&value), before);
    value.as_mut().as_mut().unwrap().c1_myelin_empty_head_zero = C1EmptyOrigin::unknown();
    assert_eq!(oracle(&value).unwrap().myelin_geometry.head, None);
    assert!(matches!(checkpoint_needs(&value), Err(C1MeiosisFault::UnknownEmptyHead)));
    let cloned = (*value).clone();
    assert!(cloned.as_ref().unwrap().c1_myelin_empty_head_zero.0);
    assert!(checkpoint_needs(&cloned).is_ok());
    let mut json = serde_json::to_value(&*value).unwrap();
    json["c1_myelin_empty_head_zero"] = serde_json::json!(true);
    let mut decoded: Option<MeiosisGate> = serde_json::from_value(json).unwrap();
    let g = decoded.as_mut().unwrap();
    assert!(!g.c1_myelin_empty_head_zero.0 && !g.c1_jumps_empty_head_zero.0);
    g.myelin_at_hypothesis.reserve(8);
    assert!(matches!(checkpoint_needs(&decoded), Err(C1MeiosisFault::UnknownEmptyHead)));
    value.as_mut().as_mut().unwrap().myelin_at_hypothesis = VecDeque::new();
    assert!(checkpoint_needs(&value).is_ok());
}
#[test]
fn fresh_current_saved_frames_are_distinct_and_pure() {
    let mut value = specimen(); let cp = capture(&value); let saved = image(&cp);
    value.as_mut().as_mut().unwrap().tick(94, 0.6, &verdict(false));
    let before = oracle(&value);
    let mut frame = vec![0; cp.current_frame_bytes(&value).unwrap()]; let mut ids = [0usize; 1];
    cp.current_frame(&value, &mut frame, &mut ids).unwrap();
    let now = u64::from_le_bytes(frame[16..24].try_into().unwrap()) as usize;
    assert_ne!(&frame[32..32 + now], saved.as_slice());
    assert_eq!(&frame[32 + now..], saved.as_slice());
    assert_eq!(ids, [&*value as *const Option<MeiosisGate> as usize]);
    let first = frame.clone(); cp.current_frame(&value, &mut frame, &mut ids).unwrap();
    assert_eq!(frame, first); assert_eq!(oracle(&value), before);
    assert!(matches!(cp.current_frame(&value, &mut frame, &mut []), Err(C1MeiosisFault::Image)));
    let mut short = vec![0; frame.len() - 1]; let mut long = vec![0; frame.len() + 1];
    assert!(matches!(cp.current_frame(&value, &mut short, &mut ids), Err(C1MeiosisFault::Image)));
    assert!(matches!(cp.current_frame(&value, &mut long, &mut ids), Err(C1MeiosisFault::Image)));
}
#[test]
fn owner_cycle_grant_image_and_invalid_current_prewrite_refusals() {
    let mut value = specimen(); let before = oracle(&value); let needs = checkpoint_needs(&value).unwrap();
    assert!(matches!(C1MeiosisCheckpoint::capture_at_c93(&value, 94, needs.heap_request), Err(C1MeiosisFault::Cycle)));
    assert!(matches!(C1MeiosisCheckpoint::capture_at_c93(&value, 93, needs.heap_request - 1), Err(C1MeiosisFault::Grant)));
    assert!(matches!(C1MeiosisCheckpoint::capture_at_c93(&value, 93, LIMIT + 1), Err(C1MeiosisFault::Grant)));
    let cp = capture(&value); let saved = image(&cp); let mut other = specimen();
    assert!(matches!(cp.verify_c93(&value, 94), Err(C1MeiosisFault::Cycle)));
    assert!(matches!(cp.prepare_restore(&saved, LIMIT).unwrap().bind_to(&mut other, 95), Err(C1MeiosisFault::Owner)));
    assert!(matches!(cp.prepare_restore(&saved, LIMIT).unwrap().bind_to(&mut value, 94), Err(C1MeiosisFault::Cycle)));
    assert!(matches!(cp.prepare_restore(&saved, LIMIT + 1), Err(C1MeiosisFault::Grant)));
    let stage = cp.prepare_restore(&saved, LIMIT).unwrap(); let h = stage.retained_heap_bound();
    assert_eq!(needs.heap_request, h + needs.image_bytes);
    assert!(matches!(cp.prepare_restore(&saved, h - 1), Err(C1MeiosisFault::Grant)));
    for bad in [saved[..saved.len() - 1].to_vec(), {
        let mut b = saved.clone(); b.push(0); b
    }, { let mut b = saved.clone(); b[0] ^= 1; b }] {
        assert!(matches!(cp.prepare_restore(&bad, LIMIT), Err(C1MeiosisFault::Image)));
        assert_eq!(oracle(&value), before);
    }
    let staged = cp.prepare_restore(&saved, LIMIT).unwrap(); assert_eq!(oracle(&value), before);
    staged.bind_to(&mut value, 95).unwrap().commit().unwrap(); assert_eq!(oracle(&value), before);
    let g = value.as_mut().as_mut().unwrap();
    g.myelin_at_hypothesis = VecDeque::with_capacity(8); g.c1_myelin_empty_head_zero = C1EmptyOrigin::unknown();
    let invalid = oracle(&value);
    assert!(matches!(cp.prepare_restore(&saved, LIMIT).unwrap().bind_to(&mut value, 95), Err(C1MeiosisFault::UnknownEmptyHead)));
    assert_eq!(oracle(&value), invalid);
}
