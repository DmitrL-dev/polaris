//! Prepared RngCore boundary fixtures, NOT_RUN. They do not execute NCA dynamics.
use super::*;
use crate::c1_replay_rng::secondary::{Event, Phase};
use crate::field_cognition::FieldPerceptShape;
use rand::{Rng, SeedableRng};
use std::panic::{catch_unwind, AssertUnwindSafe};

fn active(capacity: usize) -> C1SecondaryRoute {
    let route = C1SecondaryRoute::new(94,
        FieldPerceptShape { height: 8, width: 8, state_channels: 16 },
        capacity * std::mem::size_of::<Event>()).unwrap();
    {
        let mut inner = route.inner.lock().unwrap();
        inner.phase = Phase::Learning; inner.streams[0] = 1;
    }
    route
}

#[test]
fn observed_words_and_f32_bits_match_independent_native_generators() {
    let route = active(64);
    let mut actual = StdRng::seed_from_u64(0xC0DE_0000);
    let mut expected_words = actual.clone(); let mut expected_floats = actual.clone();
    {
        let mut observed = ObservedRng { route: &route, slot: 0, native: &mut actual,
            micro: 0, segment: 2, cells: 64, max_draws: 64, used: 0 };
        for cell in 0..17 {
            let expected_word = expected_words.next_u32();
            let expected_bits = expected_floats.gen::<f32>().to_bits();
            assert_eq!(observed.next_u32(), expected_word);
            let inner = route.inner.lock().unwrap(); let event = inner.events.last().unwrap();
            assert_eq!(event.ordinal, cell); assert_eq!(event.tag, 20);
            assert_eq!(&event.words[..7], &[0, 0, 2, 0, cell, expected_word as u64, expected_bits as u64]);
        }
        assert_eq!(observed.used, 17);
    }
    // Observe the generator's next real word, not an adapter-derived expectation.
    assert_eq!(actual.next_u32(), expected_words.next_u32());
}

#[test]
fn exhausted_capacity_refuses_before_consuming_native_word() {
    let route = active(1);
    let prefix;
    {
        let mut inner = route.inner.lock().unwrap();
        while inner.events.len() < inner.events.capacity() { inner.emit(19, &[0]).unwrap(); }
        prefix = inner.events.clone();
    }
    let mut actual = StdRng::seed_from_u64(7); let mut expected = actual.clone();
    {
        let mut observed = ObservedRng { route: &route, slot: 0, native: &mut actual,
            micro: 0, segment: 0, cells: 64, max_draws: 64, used: 0 };
        assert!(catch_unwind(AssertUnwindSafe(|| observed.next_u32())).is_err());
        assert_eq!(observed.used, 0);
    }
    assert_eq!(actual.next_u32(), expected.next_u32());
    let inner = route.inner.lock().unwrap();
    assert_eq!(inner.events, prefix); assert_eq!(inner.first_fault, Some(SecondaryFault::TraceBudget));
    assert_eq!(inner.phase, Phase::Poisoned);
}

#[test]
fn unsupported_methods_leave_native_generator_and_destination_untouched() {
    for method in 0..3 {
        let route = active(16); let mut actual = StdRng::seed_from_u64(11);
        let mut expected = actual.clone(); let mut dest = [0xa5; 13];
        {
            let mut observed = ObservedRng { route: &route, slot: 0, native: &mut actual,
                micro: 0, segment: 0, cells: 64, max_draws: 64, used: 0 };
            assert!(catch_unwind(AssertUnwindSafe(|| match method {
                0 => { observed.next_u64(); },
                1 => observed.fill_bytes(&mut dest),
                _ => { let _ = observed.try_fill_bytes(&mut dest); },
            })).is_err());
            assert_eq!(observed.used, 0);
        }
        assert_eq!(dest, [0xa5; 13]); assert_eq!(actual.next_u32(), expected.next_u32());
        assert_eq!(route.reject(SecondaryFault::TraceBudget), SecondaryFault::UnsupportedMethod);
        let inner = route.inner.lock().unwrap();
        assert_eq!(inner.first_fault, Some(SecondaryFault::UnsupportedMethod)); assert!(inner.events.is_empty());
    }
}
