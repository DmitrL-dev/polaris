//! Prepared native component definitions, NOT_RUN. No Organism or lifecycle.
//! HashMap/RandomState construction and serde reconstruction in fixture prelude
//! may consume entropy. This is not an RNG-free experiment or binary proof.
//! Oracles read observable values/bits/order/capacity/pointers/control directly,
//! not production codecs/comparators; deque pointers share the pinned std premise.
use super::*;
use crate::self_optimization::{HotPathKey, LatencySample, LatencyStats, PerformanceObserver};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Debug, PartialEq, Eq)]
struct MutableOracle {
    confidence: u32, negative_streak: usize, anti_loop_threshold: usize, stagnation_cycles: usize,
    actions: Vec<u64>, capacity: usize, observed_head: Option<usize>, history_size: usize,
    total_cycles: usize, total_eurekas: usize, empty_origin: bool,
}
#[derive(Debug, PartialEq, Eq)]
struct StatOracle {
    samples: usize, mean: u64, variance: u64, min: u64, max: u64,
    recent: Vec<u64>, capacity: usize, segments: (usize, usize), pointers: (usize, usize),
}
type TextOracle = (Vec<u8>, usize, usize);
type KeyOracle = (TextOracle, TextOracle, TextOracle);
#[derive(Debug, PartialEq, Eq)]
struct RetainedOracle {
    enabled: bool, capacity: usize, samples_threshold: usize, threshold: u64,
    observer_slot: usize, table_slot: usize, hasher_slot: usize,
    entries: Vec<(KeyOracle, StatOracle, usize, usize)>,
    pending: Vec<(KeyOracle, u64, u64)>, pending_capacity: usize, pending_pointer: usize,
}
fn text(s: &String) -> TextOracle { (s.as_bytes().to_vec(), s.capacity(), s.as_ptr() as usize) }
fn key(k: &HotPathKey) -> KeyOracle { (text(&k.module), text(&k.function), text(&k.variant)) }
fn mutable_oracle(m: &MetaCog) -> MutableOracle {
    let (a, b) = m.recent_actions.as_slices();
    let observed_head = if m.recent_actions.is_empty() {
        if m.recent_actions.capacity() == 0 || m.c1_control.empty_actions_head_zero { Some(0) } else { None }
    } else { Some((a.as_ptr() as usize - b.as_ptr() as usize) / size_of::<u64>()) };
    MutableOracle { confidence: m.confidence.to_bits(), negative_streak: m.negative_streak,
        anti_loop_threshold: m.anti_loop_threshold, stagnation_cycles: m.stagnation_cycles,
        actions: m.recent_actions.iter().copied().collect(), capacity: m.recent_actions.capacity(), observed_head,
        history_size: m.history_size, total_cycles: m.total_cycles, total_eurekas: m.total_eurekas,
        empty_origin: m.c1_control.empty_actions_head_zero }
}
fn retained_oracle(m: &MetaCog) -> RetainedOracle {
    let o = &m.performance_observer;
    RetainedOracle {
        enabled: o.enabled, capacity: o.stats.capacity(), samples_threshold: o.samples_threshold,
        threshold: o.latency_threshold_ns, observer_slot: o as *const _ as usize,
        table_slot: &o.stats as *const _ as usize, hasher_slot: o.stats.hasher() as *const _ as usize,
        entries: o.stats.iter().map(|(k, v)| {
            let (a, b) = v.recent_samples.as_slices();
            (key(k), StatOracle { samples: v.samples, mean: v.mean_ns.to_bits(), variance: v.variance_ns.to_bits(),
                min: v.min_ns, max: v.max_ns, recent: v.recent_samples.iter().copied().collect(),
                capacity: v.recent_samples.capacity(), segments: (a.len(), b.len()),
                pointers: (a.as_ptr() as usize, b.as_ptr() as usize) }, k as *const _ as usize, v as *const _ as usize)
        }).collect(),
        pending: m.pending_samples.iter().map(|p| (key(&p.key), p.elapsed_ns, p.cycle)).collect(),
        pending_capacity: m.pending_samples.capacity(), pending_pointer: m.pending_samples.as_ptr() as usize,
    }
}
fn control_oracle(m: &MetaCog) -> (Phase, usize, bool) {
    (m.c1_control.phase, m.c1_control.owner, m.c1_control.empty_actions_head_zero)
}
fn spare(s: &str) -> String { let mut v = String::with_capacity(s.len() + 17); v.push_str(s); v }
fn owned_key(label: &str) -> HotPathKey {
    HotPathKey { module: spare(label), function: spare("function"), variant: spare("variant") }
}
fn wrapped() -> VecDeque<u64> {
    let mut q = VecDeque::with_capacity(8); let cap = q.capacity();
    for i in 0..cap { q.push_back(i as u64); }
    for _ in 0..cap - 2 { q.pop_front(); }
    q.push_back(81); q.push_back(82); q
}
fn specimen() -> MetaCog {
    let mut stats = HashMap::new();
    stats.insert(owned_key("wrapped"), LatencyStats { samples: 41,
        mean_ns: f64::from_bits(0x7ff8_0000_0000_0123), variance_ns: -0.0,
        min_ns: 1, max_ns: 200, recent_samples: wrapped() });
    stats.insert(owned_key("empty"), LatencyStats { samples: 0, mean_ns: -0.0,
        variance_ns: f64::from_bits(0x7ff8_0000_0000_0456), min_ns: u64::MAX, max_ns: 0,
        recent_samples: VecDeque::with_capacity(8) });
    let mut pending_samples = Vec::with_capacity(6);
    pending_samples.push(LatencySample { key: owned_key("pending-a"), elapsed_ns: 11, cycle: 92 });
    pending_samples.push(LatencySample { key: owned_key("pending-b"), elapsed_ns: 12, cycle: 93 });
    MetaCog { confidence: 0.5, negative_streak: 2, anti_loop_threshold: 5,
        stagnation_cycles: 7, recent_actions: wrapped(), history_size: 8, total_cycles: 93, total_eurekas: 3,
        performance_observer: PerformanceObserver { enabled: true, stats, samples_threshold: 32, latency_threshold_ns: 100_000 },
        pending_samples, c1_control: C1MetaControl::native() }
}
fn capture(m: &mut MetaCog) -> C1MetaCogCheckpoint {
    let request = checkpoint_needs(m).unwrap().heap_request;
    C1MetaCogCheckpoint::capture_at_c93(m, 93, request).unwrap()
}
fn image(c: &C1MetaCogCheckpoint) -> Vec<u8> {
    let mut out = vec![0; c.image_bytes().unwrap()]; c.canonical_bytes(&mut out).unwrap(); out
}
fn restore(c: &C1MetaCogCheckpoint, m: &mut MetaCog) {
    let bytes = image(c); let staged = c.prepare_restore(&bytes, c.heap_request()).unwrap();
    assert!(staged.retained_heap_bound() < c.heap_request());
    staged.bind_to(m, 95).unwrap().commit().unwrap();
}

#[test]
fn native_observe_94_95_restores_mutable_values_and_retains_original_observer() {
    let mut m = specimen(); let c = capture(&mut m);
    let before = mutable_oracle(&m); let retained = retained_oracle(&m); let control = control_oracle(&m);
    assert!(!m.observe(0x94, -0.5, false)); assert!(!m.observe(0x95, 0.75, true));
    assert_eq!(m.total_cycles, 95); assert_eq!(m.total_eurekas, 4);
    assert_ne!(mutable_oracle(&m), before); assert_eq!(retained_oracle(&m), retained);
    restore(&c, &mut m); assert_eq!(mutable_oracle(&m), before);
    assert_eq!(retained_oracle(&m), retained); assert_eq!(control_oracle(&m), control);
}

#[test]
fn eight_mutable_fields_and_origin_omissions_are_detected_then_restored() {
    for omitted in 0..9 {
        let mut m = specimen(); let c = capture(&mut m); let before = mutable_oracle(&m); let retained = retained_oracle(&m);
        match omitted {
            0 => m.confidence = f32::from_bits(0x7fc0_0123),
            1 => m.negative_streak += 1,
            2 => m.anti_loop_threshold += 1,
            3 => m.stagnation_cycles += 1,
            4 => { m.recent_actions.swap(0, 1); },
            5 => m.history_size += 1,
            6 => m.total_cycles += 1,
            7 => m.total_eurekas += 1,
            8 => m.c1_control.empty_actions_head_zero = false,
            _ => unreachable!(),
        }
        assert_ne!(mutable_oracle(&m), before);
        assert_eq!(c.verify_c93(&m, 93), Err(C1MetaCogFault::Values));
        restore(&c, &mut m); assert_eq!(mutable_oracle(&m), before); assert_eq!(retained_oracle(&m), retained);
    }
}

#[test]
fn all_four_observer_writers_latch_violation_before_effect_or_callback() {
    for writer in 0..4 {
        let mut m = specimen(); let c = capture(&mut m); let retained = retained_oracle(&m);
        let mut callback_ran = false;
        let panic = catch_unwind(AssertUnwindSafe(|| match writer {
            0 => m.set_performance_observer_enabled(false),
            1 => m.replace_pending_samples(Vec::new()),
            2 => { m.time_section_if_enabled(&owned_key("timed"), 94, || { callback_ran = true; }); },
            3 => m.flush_pending_samples(100),
            _ => unreachable!(),
        })).err().expect("observer write must panic");
        assert!(panic.downcast_ref::<&str>().copied() == Some("C1_METACOG_OBSERVER_WRITE_AFTER_SEAL")
            || panic.downcast_ref::<String>().map(String::as_str) == Some("C1_METACOG_OBSERVER_WRITE_AFTER_SEAL"));
        assert!(!callback_ran); assert_eq!(m.c1_control.phase, Phase::Violated);
        assert_eq!(retained_oracle(&m), retained);
        assert_eq!(c.verify_c93(&m, 93), Err(C1MetaCogFault::ObserverWrite));
        assert_eq!(m.c1_control.phase, Phase::Violated);
    }
}

#[test]
fn disabled_timing_runs_body_and_flush_94_is_a_sealed_noop() {
    let mut m = specimen(); m.set_performance_observer_enabled(false); let c = capture(&mut m);
    let before = retained_oracle(&m); let control = control_oracle(&m); let mut called = false;
    let result = m.time_section_if_enabled(&owned_key("disabled"), 94, || { called = true; 17 });
    assert!(called); assert_eq!(result, 17); m.flush_pending_samples(94);
    assert_eq!(retained_oracle(&m), before); assert_eq!(control_oracle(&m), control);
    assert_eq!(c.verify_c93(&m, 93), Ok(()));
}

#[test]
fn variable_frames_preserve_current_saved_bytes_and_purity() {
    for entry_count in 0..=2 {
        let mut m = specimen();
        while m.performance_observer.stats.len() > entry_count {
            let first = m.performance_observer.stats.keys().next().unwrap().clone();
            m.performance_observer.stats.remove(&first);
        }
        m.pending_samples.truncate(entry_count); let c = capture(&mut m); let saved = image(&c);
        m.observe(0x94, -0.25, false);
        let mutable = mutable_oracle(&m); let retained = retained_oracle(&m); let control = control_oracle(&m);
        let qptrs = (m.recent_actions.as_slices().0.as_ptr(), m.recent_actions.as_slices().1.as_ptr());
        let words = c.current_frame_identity_words(&m).unwrap();
        assert_eq!(words, 1 + 4 + 7 * entry_count + 3 * entry_count);
        let mut out = vec![0; c.current_frame_bytes(&m).unwrap()]; let mut ids = vec![0; words];
        let pair = (out.as_ptr(), ids.as_ptr());
        let first = c.current_frame(&m, &mut out, &mut ids).unwrap().0.to_vec();
        assert_eq!(&first[..8], b"C1MCFR01");
        let now = u64::from_le_bytes(first[16..24].try_into().unwrap()) as usize;
        assert_eq!(&first[32 + now..], saved.as_slice());
        assert_ne!(&first[32..32 + now], saved.as_slice());
        assert_eq!(u32::from_le_bytes(first[56..60].try_into().unwrap()), mutable.confidence);
        assert_eq!(ids[0], &m as *const MetaCog as usize);
        let first_ids = ids.clone();
        for _ in 0..3 {
            assert_eq!(c.current_frame(&m, &mut out, &mut ids).unwrap().0, first.as_slice());
            assert_eq!(ids, first_ids); assert_eq!((out.as_ptr(), ids.as_ptr()), pair);
            assert_eq!(mutable_oracle(&m), mutable); assert_eq!(retained_oracle(&m), retained);
            assert_eq!(control_oracle(&m), control);
            assert_eq!((m.recent_actions.as_slices().0.as_ptr(), m.recent_actions.as_slices().1.as_ptr()), qptrs);
        }
    }
}

#[test]
fn private_bypass_observable_retained_mutations_are_rejected() {
    for changed in 0..16 {
        let mut m = specimen(); let c = capture(&mut m); let before = retained_oracle(&m);
        match changed {
            0 => m.performance_observer.enabled = false,
            1 => m.performance_observer.stats.values_mut().next().unwrap().mean_ns = 0.0,
            2 => m.pending_samples[0].key.module.push('!'),
            3 => m.pending_samples[0].elapsed_ns += 1,
            4 => m.performance_observer.samples_threshold += 1,
            5 => m.performance_observer.latency_threshold_ns += 1,
            6 => m.performance_observer.stats.values_mut().next().unwrap().samples += 1,
            7 => m.performance_observer.stats.values_mut().next().unwrap().variance_ns = 0.0,
            8 => { let v = m.performance_observer.stats.values_mut().next().unwrap(); v.min_ns = v.min_ns.wrapping_add(1); },
            9 => m.performance_observer.stats.values_mut().next().unwrap().max_ns += 1,
            10 => { let q = &mut m.performance_observer.stats.values_mut().next().unwrap().recent_samples;
                if let Some(v) = q.front_mut() { *v += 1; } else { q.push_back(55); } },
            11 => m.pending_samples[0].cycle += 1,
            12 => { let s = &mut m.pending_samples[0].key.module; s.reserve(s.capacity() + 1); },
            13 => m.pending_samples.reserve(m.pending_samples.capacity() + 1),
            14 => { let old = m.performance_observer.stats.keys().next().unwrap().clone();
                let (mut k, v) = m.performance_observer.stats.remove_entry(&old).unwrap();
                k.module.reserve(k.module.capacity() + 1); m.performance_observer.stats.insert(k, v); },
            15 => { let q = &mut m.performance_observer.stats.values_mut().next().unwrap().recent_samples;
                q.reserve(q.capacity() + 1); },
            _ => unreachable!(),
        }
        assert_ne!(retained_oracle(&m), before);
        assert!(matches!(c.current_frame_bytes(&m), Err(C1MetaCogFault::Image | C1MetaCogFault::Values)));
        assert_eq!(m.c1_control.phase, Phase::Sealed);
    }
}

#[test]
fn empty_map_private_replacement_is_an_observable_blind_spot_boundary() {
    let mut m = specimen(); m.performance_observer.stats = HashMap::new();
    let _c = capture(&mut m); let before = retained_oracle(&m);
    // Deliberate private test bypass. New RandomState MAY have other keys, but
    // keys are opaque and this test neither probes nor asserts their difference.
    // Same slot/capacity/empty iteration can evade this observable projection:
    // preservation requires the reviewed source fence, not these checks alone.
    m.performance_observer.stats = HashMap::new();
    assert_eq!(retained_oracle(&m), before);
}

#[test]
fn whole_clone_resets_seal_and_serde_cannot_forge_origin() {
    let mut m = specimen(); let _c = capture(&mut m); let copied = m.clone();
    assert_eq!(copied.c1_control.phase, Phase::Unsealed); assert_eq!(copied.c1_control.owner, 0);
    assert!(copied.c1_control.empty_actions_head_zero); assert_eq!(m.c1_control.phase, Phase::Sealed);
    // Remove nonfinite observer samples before JSON fixture serialization.
    let mut serializable = specimen(); serializable.performance_observer.stats.clear();
    let mut json = serde_json::to_value(serializable).unwrap();
    json["c1_control"] = serde_json::json!({"phase":"Sealed","owner":123,"empty_actions_head_zero":true});
    let mut decoded: MetaCog = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.c1_control.phase, Phase::Unsealed); assert_eq!(decoded.c1_control.owner, 0);
    assert!(!decoded.c1_control.empty_actions_head_zero); assert!(decoded.pending_samples.is_empty());
    let default_control = C1MetaControl::default(); assert!(!default_control.empty_actions_head_zero);
    decoded.recent_actions = VecDeque::with_capacity(8);
    assert_eq!(checkpoint_needs(&decoded).err(), Some(C1MetaCogFault::UnknownEmptyHead));
}

#[test]
fn owner_cycle_images_truncation_grants_and_double_capture_refuse() {
    let mut m = specimen(); let request = checkpoint_needs(&m).unwrap().heap_request;
    assert_eq!(C1MetaCogCheckpoint::capture_at_c93(&mut m, 94, request).err(), Some(C1MetaCogFault::Cycle));
    let c = capture(&mut m); let before = mutable_oracle(&m); let retained = retained_oracle(&m);
    assert_eq!(C1MetaCogCheckpoint::capture_at_c93(&mut m, 93, request).err(), Some(C1MetaCogFault::AlreadySealed));
    let bytes = image(&c); let mut bad = bytes.clone(); bad[0] ^= 1;
    assert_eq!(c.prepare_restore(&bad, c.heap_request()).err(), Some(C1MetaCogFault::Image));
    assert_eq!(c.prepare_restore(&bytes[..bytes.len()-1], c.heap_request()).err(), Some(C1MetaCogFault::Image));
    let mut extended = bytes.clone(); extended.push(0);
    assert_eq!(c.prepare_restore(&extended, c.heap_request()).err(), Some(C1MetaCogFault::Image));
    assert_eq!(c.prepare_restore(&bytes, 0).err(), Some(C1MetaCogFault::Grant));
    let mut other = specimen(); assert_eq!(c.verify_c93(&other, 93), Err(C1MetaCogFault::Owner));
    assert_eq!(c.prepare_restore(&bytes, c.heap_request()).unwrap().bind_to(&mut other, 95).err(), Some(C1MetaCogFault::Owner));
    assert_eq!(c.prepare_restore(&bytes, c.heap_request()).unwrap().bind_to(&mut m, 94).err(), Some(C1MetaCogFault::Cycle));
    assert_eq!(c.verify_c93(&m, 94), Err(C1MetaCogFault::Cycle));
    let mut out = vec![0; c.current_frame_bytes(&m).unwrap() - 1];
    let mut ids = vec![0; c.current_frame_identity_words(&m).unwrap()];
    assert_eq!(c.current_frame(&m, &mut out, &mut ids).err(), Some(C1MetaCogFault::Image));
    let mut exact_out = vec![0; c.current_frame_bytes(&m).unwrap()];
    let mut short_ids = vec![0; c.current_frame_identity_words(&m).unwrap() - 1];
    assert_eq!(c.current_frame(&m, &mut exact_out, &mut short_ids).err(), Some(C1MetaCogFault::Image));
    assert_eq!(mutable_oracle(&m), before); assert_eq!(retained_oracle(&m), retained);
}

#[test]
fn failed_preseal_capture_and_unknown_empty_actions_leave_control_unarmed() {
    let mut m = specimen(); let before = mutable_oracle(&m); let retained = retained_oracle(&m);
    let request = checkpoint_needs(&m).unwrap().heap_request;
    assert_eq!(C1MetaCogCheckpoint::capture_at_c93(&mut m, 93, request - 1).err(), Some(C1MetaCogFault::Grant));
    assert_eq!(m.c1_control.phase, Phase::Unsealed); assert_eq!(m.c1_control.owner, 0);
    assert_eq!(mutable_oracle(&m), before); assert_eq!(retained_oracle(&m), retained);
    m.recent_actions = VecDeque::with_capacity(8); m.c1_control.empty_actions_head_zero = false;
    assert_eq!(checkpoint_needs(&m).err(), Some(C1MetaCogFault::UnknownEmptyHead));
    assert_eq!(C1MetaCogCheckpoint::capture_at_c93(&mut m, 93, request).err(), Some(C1MetaCogFault::UnknownEmptyHead));
    assert_eq!(m.c1_control.phase, Phase::Unsealed); assert_eq!(m.c1_control.owner, 0);
    for bits in [0x7fc0_1234, 0x8000_0000] {
        let mut known = specimen(); known.recent_actions = VecDeque::with_capacity(8);
        known.c1_control.empty_actions_head_zero = true; known.confidence = f32::from_bits(bits);
        let c = capture(&mut known); let before = mutable_oracle(&known); let retained = retained_oracle(&known);
        known.confidence = 0.75; known.recent_actions.push_back(91);
        restore(&c, &mut known); assert_eq!(mutable_oracle(&known), before);
        assert_eq!(known.confidence.to_bits(), bits); assert!(known.recent_actions.is_empty());
        assert_eq!(retained_oracle(&known), retained);
    }

}
