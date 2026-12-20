//! Prepared route-guard fixtures, NOT_RUN. No NCA, Organism or component sham.
use super::*;
use crate::c1_replay_rng::route_frame::RouteWriter;

fn route() -> C1SecondaryRoute {
    C1SecondaryRoute::new(94, FieldPerceptShape { height: 8, width: 8, state_channels: 16 },
        32 * std::mem::size_of::<Event>()).unwrap()
}

fn config() -> FieldForwardConfig {
    FieldForwardConfig { effective_settle_steps: 24,
        effective_input_gain_bits: 0.0_f32.to_bits(), effective_microcycles: 1 }
}

fn active_battery() -> C1SecondaryRoute {
    let route = route();
    // Synthetic phase only. This is not evidence of successful lifecycle admission.
    {
        let mut inner = route.inner.lock().unwrap();
        inner.phase = Phase::Learning; inner.probe_count = 2;
        inner.epsilon_seen = true; inner.evaluation = 1;
    }
    route
}

fn frame(route: &C1SecondaryRoute) -> Vec<u8> {
    let mut count = RouteWriter::measure(); route.append_readback(&mut count).unwrap();
    let size = count.finish().unwrap(); let mut bytes = vec![0xa5; size];
    let mut out = RouteWriter::output(&mut bytes, size).unwrap();
    route.append_readback(&mut out).unwrap(); out.finish().unwrap(); bytes
}

#[test]
fn duplicate_probe_id_invalidates_route_and_keeps_first_fault() {
    let route = active_battery();
    assert_eq!(route.probe_begin(ProbeRole::Incumbent, 0, config()), Ok(0));
    let prefix = route.inner.lock().unwrap().events.clone();
    assert_eq!(route.probe_begin(ProbeRole::Incumbent, 0, config()), Err(SecondaryFault::State));
    assert_eq!(route.reject(SecondaryFault::TraceBudget), SecondaryFault::State);
    let inner = route.inner.lock().unwrap();
    assert_eq!(inner.first_fault, Some(SecondaryFault::State));
    assert_eq!(inner.phase, Phase::Poisoned); assert_eq!(inner.events, prefix);
}

#[test]
fn probe_cannot_finish_with_an_open_shadow() {
    let route = active_battery();
    route.probe_begin(ProbeRole::Incumbent, 0, config()).unwrap();
    route.shadow_open(Parent::Probe(ProbeRole::Incumbent, 0), true, 199).unwrap();
    assert_eq!(route.probe_finish(ProbeRole::Incumbent, 0), Err(SecondaryFault::State));
    assert_eq!(route.finish_cycle(94), Err(SecondaryFault::State));
}

#[test]
fn duplicate_shadow_seed_and_unperformed_settle_cannot_finish() {
    for duplicate in [false, true] {
        let route = active_battery(); let parent = Parent::Probe(ProbeRole::Incumbent, 0);
        route.probe_begin(ProbeRole::Incumbent, 0, config()).unwrap();
        route.shadow_open(parent, true, 199).unwrap();
        route.shadow_schedule(parent, 200, 200).unwrap();
        route.shadow_geometry(parent, 1024, None).unwrap();
        assert_eq!(route.shadow_seed(parent, 7, 1), Ok(17));
        let result = if duplicate { route.shadow_seed(parent, 7, 1).map(|_| ()) }
            else { route.shadow_finish(parent) };
        assert_eq!(result, Err(SecondaryFault::State));
        assert_eq!(route.inner.lock().unwrap().first_fault, Some(SecondaryFault::State));
    }
}

#[test]
fn readback_preserves_raw_order_words_and_poison_without_repair() {
    let route = route();
    {
        let mut inner = route.inner.lock().unwrap();
        inner.events.push(Event { ordinal: 9, tag: 20, words: [0x7fc0_0001; 12] });
        inner.events.push(Event { ordinal: 2, tag: 9, words: [0x8000_0000; 12] });
    }
    let first = frame(&route);
    assert_eq!(&first[..8], b"C1SCR001");
    assert_eq!(first.len(), 111 + 2 * 105);
    assert_eq!(&first[111..119], &9_u64.to_le_bytes()); assert_eq!(first[119], 20);
    assert_eq!(&first[120..128], &0x7fc0_0001_u64.to_le_bytes());
    assert_eq!(&first[216..224], &2_u64.to_le_bytes()); assert_eq!(first[224], 9);
    assert_eq!(&first[225..233], &0x8000_0000_u64.to_le_bytes());
    assert_eq!(frame(&route), first);
    assert_eq!(route.reject(SecondaryFault::Consumption), SecondaryFault::Consumption);
    let failed = frame(&route);
    assert_eq!(failed[49], Phase::Poisoned as u8);
    assert_eq!(failed[50], SecondaryFault::Consumption as u8);
    assert_eq!(&failed[111..], &first[111..]);
    assert_eq!(route.validate_finished(94, 1), Err(SecondaryFault::State));
}

#[test]
fn poisoned_mutex_is_observable_but_never_readmitted() {
    let route = route();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _held = route.inner.lock().unwrap(); panic!("synthetic lock failure");
    }));
    assert!(caught.is_err());
    let failed = frame(&route); assert_eq!(failed[48], 1);
    assert_eq!(route.validate_finished(94, 1), Err(SecondaryFault::LockPoisoned));
    assert_eq!(route.reject(SecondaryFault::State), SecondaryFault::LockPoisoned);
    assert_eq!(frame(&route), failed); assert!(route.inner.is_poisoned());
}
