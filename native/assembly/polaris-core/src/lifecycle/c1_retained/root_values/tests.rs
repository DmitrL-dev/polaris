//! Prepared synthetic fixed-value fixtures. No Organism construction or cycle.
use super::*;

pub(super) trait ProbeValue: Sized {
    fn probe(ordinal: u32, salt: u32) -> Self;
}
impl ProbeValue for u32 {
    fn probe(ordinal: u32, salt: u32) -> Self { 0x1234_0000 ^ (ordinal * 257) ^ salt }
}
impl ProbeValue for u64 {
    fn probe(ordinal: u32, salt: u32) -> Self { 0xfedc_ba98_0000_0000 | u32::probe(ordinal, salt) as u64 }
}
impl ProbeValue for usize {
    fn probe(ordinal: u32, salt: u32) -> Self { ((ordinal as usize) << 24) | salt as usize }
}
impl ProbeValue for bool {
    fn probe(ordinal: u32, salt: u32) -> Self { (ordinal + salt) % 2 == 1 }
}
impl ProbeValue for f32 {
    fn probe(ordinal: u32, salt: u32) -> Self {
        let bits = match (ordinal + salt) % 5 {
            0 => 0x8000_0000,
            1 => 0,
            2 => 0x7fc0_0000 | (ordinal << 8) | salt,
            3 => 0x7f80_0000,
            _ => 0xff80_0000,
        };
        Self::from_bits(bits)
    }
}
impl ProbeValue for [u8; 32] {
    fn probe(ordinal: u32, salt: u32) -> Self {
        let mut bytes = [0; 32];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(17) ^ ordinal as u8 ^ salt as u8;
        }
        bytes
    }
}
impl<T: ProbeValue> ProbeValue for Option<T> {
    fn probe(ordinal: u32, salt: u32) -> Self {
        if (ordinal + salt) % 3 == 0 { None } else { Some(T::probe(ordinal, salt)) }
    }
}
impl<A: ProbeValue, B: ProbeValue, C: ProbeValue> ProbeValue for (A, B, C) {
    fn probe(ordinal: u32, salt: u32) -> Self {
        (A::probe(ordinal, salt), B::probe(ordinal + 1, salt), C::probe(ordinal + 2, salt))
    }
}

// Tags stand in for pointer equality only. They are never dereferenced as Organism
// and do not test actual owner capture, the borrow checker, or native integration.
fn checkpoint(tag: &u8, fixture: &FixedFixture) -> C1RootValueCheckpoint {
    C1RootValueCheckpoint { original: (tag as *const u8).cast(), saved: fixture.values() }
}

fn wire<T: FixedValue>(value: T) -> Vec<u8> {
    let mut bytes = vec![0xaa; T::WIDTH];
    let mut cursor = 0;
    T::append(value.raw(), &mut bytes, &mut cursor).unwrap();
    assert_eq!(cursor, T::WIDTH);
    bytes
}

#[test]
fn known_wire_vectors_keep_endianness_options_and_tuple_order() {
    assert_eq!(wire(0x0102_0304_u32), [4, 3, 2, 1]);
    assert_eq!(wire(0x0102_0304_0506_0708_u64), [8, 7, 6, 5, 4, 3, 2, 1]);
    assert_eq!(wire(false), [0]);
    assert_eq!(wire(true), [1]);
    assert_eq!(wire(None::<f32>), [0, 0, 0, 0, 0]);
    assert_eq!(wire(Some(f32::from_bits(0x8000_0000))), [1, 0, 0, 0, 128]);
    assert_eq!(wire(Some(false)), [1, 0]);
    assert_eq!(wire(None::<bool>), [0, 0]);
    assert_eq!(wire((0x0102_0304_0506_0708_u64, 0x1122_3344_u32, 0xaabb_ccdd_u32)),
        [8, 7, 6, 5, 4, 3, 2, 1, 0x44, 0x33, 0x22, 0x11, 0xdd, 0xcc, 0xbb, 0xaa]);
    assert_eq!(wire(Some((0x0102_0304_u32, f32::from_bits(0x7fc1_2345), 9_usize))),
        [1, 4, 3, 2, 1, 0x45, 0x23, 0xc1, 0x7f, 9, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn float_bit_patterns_are_not_normalized_or_compared_numerically() {
    for bits in [0, 0x8000_0000, 0x7f80_0000, 0xff80_0000,
                 0x7fc1_2345, 0xffc5_4321, 0x7f80_0001, 1, 0xffff_ffff] {
        let native = <f32 as FixedValue>::native(bits);
        assert_eq!(native.raw(), bits);
        assert_eq!(wire(native), bits.to_le_bytes());
    }
    assert_ne!(wire(0.0_f32), wire(-0.0_f32));
    assert_ne!(wire(f32::from_bits(0x7fc0_0001)), wire(f32::from_bits(0x7fc0_0002)));
}

#[test]
fn integer_extremes_and_entropy_bytes_do_not_get_new_defaults() {
    assert_eq!(wire(u32::MAX), [255; 4]);
    assert_eq!(wire(u64::MAX), [255; 8]);
    assert_eq!(std::mem::size_of::<usize>(), 8);
    assert_eq!(wire(usize::MAX), [255; 8]);
    let seed = <[u8; 32]>::probe(7, 13);
    assert_eq!(wire(seed), seed);
    assert_eq!(<[u8; 32] as FixedValue>::native(seed), seed);
    assert_ne!(seed, [0; 32]);
}

#[test]
fn undersized_writer_rejects_without_copying_an_integer_prefix() {
    let mut bytes = [0xab; 3];
    let mut cursor = 0;
    assert_eq!(u32::append(1, &mut bytes, &mut cursor), Err(C1RootValueFault::ImageLayout));
    assert_eq!(bytes, [0xab; 3]);
    assert_eq!(cursor, 0);
}

#[test]
fn canonical_header_names_the_fixed_section_and_its_cfg_layout() {
    let image = FixedFixture::pattern(11).values().image().unwrap();
    assert_eq!(&image[..8], b"C1RTV002");
    assert_eq!(&image[8..16], &64_u64.to_le_bytes());
    assert_eq!(&image[16..24], &FIELD_CFG_MASK.to_le_bytes());
    let expected = 68_u64 + if cfg!(feature = "cuda_graphs") { 2 } else { 0 }
        + if cfg!(feature = "tensor_cores") { 2 } else { 0 };
    assert_eq!(&image[24..32], &expected.to_le_bytes());
    assert_eq!(&image[32..40], &93_u64.to_le_bytes());
}

#[test]
fn every_image_byte_and_exact_length_are_validated_before_binding() {
    assert_eq!(check_platform(), Ok(()));
    let tag = 11;
    let live = FixedFixture::pattern(11);
    let saved = checkpoint(&tag, &live);
    let image = saved.canonical_bytes().unwrap();
    let before = live.values().image().unwrap();
    assert_eq!(saved.check_restore(saved.original, 95, &image), Ok(()));
    for index in 0..image.len() {
        let mut bad = image;
        bad[index] ^= 1;
        assert_eq!(saved.check_restore(saved.original, 95, &bad), Err(C1RootValueFault::ImageMismatch));
    }
    for length in 0..image.len() {
        assert_eq!(saved.check_restore(saved.original, 95, &image[..length]), Err(C1RootValueFault::ImageMismatch));
    }
    let mut extra = image.to_vec();
    extra.push(0);
    assert_eq!(saved.check_restore(saved.original, 95, &extra), Err(C1RootValueFault::ImageMismatch));
    assert_eq!(live.values().image().unwrap(), before);
}

#[test]
fn foreign_tag_and_wrong_restore_cycle_do_not_select_new_values() {
    assert_eq!(check_platform(), Ok(()));
    let tags = [11_u8, 12];
    let fixture = FixedFixture::pattern(11);
    let saved = checkpoint(&tags[0], &fixture);
    let image = saved.canonical_bytes().unwrap();
    let foreign = (&tags[1] as *const u8).cast();
    assert_ne!(saved.original, foreign);
    assert_eq!(saved.check_restore(foreign, 95, &image), Err(C1RootValueFault::Owner));
    for cycle in [0, 93, 94, 96, usize::MAX] {
        assert_eq!(saved.check_restore(saved.original, cycle, &image), Err(C1RootValueFault::RestoreCycle));
    }
    assert_eq!(saved.canonical_bytes().unwrap(), image);
}

#[test]
fn prepared_local_binding_is_inert_until_commit() {
    let source = FixedFixture::pattern(11);
    let mut target = FixedFixture::pattern(12);
    target.cycle = 95;
    let before = target.values().image().unwrap();
    {
        let binding = C1BoundRootValues { targets: target.targets(), saved: source.values() };
        drop(binding);
    }
    assert_eq!(target.values().image().unwrap(), before);
    // The outer retained preparation, not this primitive, owns abandonment fault.
}

#[test]
fn local_commit_restores_every_selected_fixed_value_and_preserves_baseline() {
    let source = FixedFixture::pattern(11);
    let mut target = FixedFixture::pattern(12);
    target.cycle = 95;
    let baseline = source.values();
    let image = baseline.image().unwrap();
    assert_ne!(target.values().image().unwrap(), image);
    C1BoundRootValues { targets: target.targets(), saved: baseline }.commit();
    assert_eq!(target.values().image().unwrap(), image);
    assert_eq!(target.cycle, 93);
    assert_eq!(source.values().image().unwrap(), image);
    assert_eq!(baseline.image().unwrap(), image);
}

#[test]
fn subsequent_local_copy_comes_from_saved_values_not_a_modified_target() {
    let source = FixedFixture::pattern(21);
    let saved = source.values();
    let image = saved.image().unwrap();
    let mut first = FixedFixture::pattern(22);
    C1BoundRootValues { targets: first.targets(), saved }.commit();
    first.total_score = f32::from_bits(0x7fc0_4321);
    first.pending_hyp = Some((u32::MAX, -0.0, usize::MAX));
    first.entropy_seed = [99; 32];
    first.cycle = 95;
    let mut second = FixedFixture::pattern(23);
    C1BoundRootValues { targets: second.targets(), saved }.commit();
    assert_eq!(second.values().image().unwrap(), image);
    assert_ne!(first.values().image().unwrap(), image);
    // Synthetic copies exercise value purity, not permission to rearm an attempt.
}

// Prepared current-value checks, NOT_RUN. Synthetic identity tags below are
// never dereferenced as Organism and do not certify the native root bridge.
mod fixed_baseline_tests {
    use super::*;

    #[test]
    fn root_current_check_distinguishes_signed_zero_and_nan_payloads() {
        let tag = 19;
        for (before_bits, after_bits) in [(0x8000_0000, 0),
            (0x7fc1_2345, 0x7fc1_2346), (0x7fa1_2345, 0x7fa1_2346)] {
            let mut live = FixedFixture::pattern(11);
            live.total_score = f32::from_bits(before_bits);
            let retained = checkpoint(&tag, &live);
            let baseline = retained.canonical_bytes().unwrap();
            assert_eq!(retained.check_current_c93(retained.original, live.values()), Ok(()));
            live.total_score = f32::from_bits(after_bits);
            let changed = live.values().image().unwrap();
            assert_ne!(changed, baseline);
            assert_eq!(retained.check_current_c93(retained.original, live.values()),
                Err(C1RootValueFault::BaselineMismatch));
            assert_eq!(live.values().image().unwrap(), changed);
            assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        }
    }

    #[test]
    fn root_current_check_rejects_foreign_identity_and_non_c93_values() {
        let tags = [19u8, 20];
        let mut live = FixedFixture::pattern(11);
        let retained = checkpoint(&tags[0], &live);
        let foreign = (&tags[1] as *const u8).cast();
        assert_ne!(retained.original, foreign);
        assert_eq!(retained.check_current_c93(foreign, live.values()), Err(C1RootValueFault::Owner));
        for cycle in [0, 92, 94, 95, usize::MAX] {
            live.cycle = cycle;
            let before = live.values().image().unwrap();
            assert_eq!(retained.check_current_c93(retained.original, live.values()),
                Err(C1RootValueFault::BaselineCycle));
            assert_eq!(live.values().image().unwrap(), before);
        }
    }

    #[test]
    fn root_current_check_detects_seed_option_and_counter_changes_then_local_inverse() {
        let tag = 19;
        let mut live = FixedFixture::pattern(11);
        live.pending_hyp = Some((7, f32::from_bits(0x8000_0000), 13));
        live.last_invariants_all_hold = Some(false);
        let retained = checkpoint(&tag, &live);
        let mutations: [fn(&mut FixedFixture); 4] = [
            |v| v.entropy_seed[31] ^= 1,
            |v| v.pending_hyp = Some((7, 0.0, 13)),
            |v| v.last_invariants_all_hold = None,
            |v| v.markov_snapshot_at_last_emit.2 ^= 1,
        ];
        for mutate in mutations {
            mutate(&mut live);
            let before = live.values().image().unwrap();
            assert_eq!(retained.check_current_c93(retained.original, live.values()),
                Err(C1RootValueFault::BaselineMismatch));
            assert_eq!(live.values().image().unwrap(), before);
            C1BoundRootValues { targets: live.targets(), saved: retained.saved }.commit();
            assert_eq!(retained.check_current_c93(retained.original, live.values()), Ok(()));
        }
        // Local value helpers may be reused; terminal authority belongs to Retained.
    }
}

// Prepared live fixed-frame leaf definitions, NOT_RUN. The root tests below
// exercise private current_image with synthetic identity tags and FixedFixture;
// no Organism is constructed and native current_fixed_bytes binding is not tested.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod current_fixed_frame_tests {
    use super::*;

    #[test]
    fn root_current_image_reads_live_94_95_without_changing_saved_c93() {
        let tag = 31u8;
        let mut live = FixedFixture::pattern(11);
        let retained = checkpoint(&tag, &live);
        let baseline = retained.canonical_bytes().unwrap();
        assert_eq!(retained.current_image(retained.original, live.values()).unwrap(), baseline);
        for cycle in [94usize, 95] {
            live.cycle = cycle;
            live.total_eurekas = cycle + 100;
            live.total_score = f32::from_bits(0x7fc0_0000 | cycle as u32);
            let before = live.values().image().unwrap();
            assert_ne!(before, baseline);
            for _ in 0..3 {
                let current = retained.current_image(retained.original, live.values()).unwrap();
                assert_eq!(current, before);
                assert_eq!(&current[32..40], &(cycle as u64).to_le_bytes());
                assert_eq!(retained.canonical_bytes().unwrap(), baseline);
                assert_eq!(live.values().image().unwrap(), before);
            }
        }
        assert_eq!(&baseline[32..40], &93u64.to_le_bytes());
    }

    #[test]
    fn root_current_image_preserves_signed_zero_quiet_and_signaling_nan_bits() {
        let tag = 31u8;
        let mut live = FixedFixture::pattern(11);
        let retained = checkpoint(&tag, &live);
        let baseline = retained.canonical_bytes().unwrap();
        live.cycle = 94;
        for bits in [0u32, 0x8000_0000, 0x7fc1_2345, 0x7fa1_2345] {
            live.total_score = f32::from_bits(bits);
            let before = live.values().image().unwrap();
            let current = retained.current_image(retained.original, live.values()).unwrap();
            // Header32 + cycle8 + cycle_speed_factor4: total_score at44.
            assert_eq!(&current[44..48], &bits.to_le_bytes());
            assert_eq!(current, before);
            assert_eq!(live.total_score.to_bits(), bits);
            assert_eq!(live.values().image().unwrap(), before);
            assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        }
    }

    #[test]
    fn root_current_image_rejects_foreign_identity_without_writes() {
        let tags = [31u8, 32];
        let mut live = FixedFixture::pattern(11);
        let retained = checkpoint(&tags[0], &live);
        let baseline = retained.canonical_bytes().unwrap();
        live.cycle = 95;
        let foreign = (&tags[1] as *const u8).cast();
        assert_ne!(foreign, retained.original);
        let before = live.values().image().unwrap();
        assert_eq!(retained.current_image(foreign, live.values()), Err(C1RootValueFault::Owner));
        assert_eq!(live.values().image().unwrap(), before);
        assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        assert_eq!(retained.current_image(retained.original, live.values()).unwrap(), before);
    }
}

// Prospective SelfHonesty bridge fixtures, NOT_RUN. Actual component writers on
// a synthetic fixed root fixture, never an Organism/native-cycle qualification.
pub(super) fn honesty_pattern(salt: u32) -> crate::self_honesty::SelfHonesty {
    crate::self_honesty::SelfHonesty {
        total_dissonance_events: 7 + salt as u64,
        last_dissonance_cycle: Some(92),
        honesty_ema: 0.75,
        total_observations: 93 + salt as u64,
        alpha: 0.25,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HonestyRaw {
    events: u64,
    last: Option<usize>,
    ema_bits: u32,
    observations: u64,
    alpha_bits: u32,
}
// Independent direct-field oracle: no HonestyValues, FixedValue or image decode.
fn honesty_raw(live: &crate::self_honesty::SelfHonesty) -> HonestyRaw {
    let crate::self_honesty::SelfHonesty { total_dissonance_events,
        last_dissonance_cycle, honesty_ema, total_observations, alpha } = live;
    HonestyRaw {
        events: *total_dissonance_events,
        last: *last_dissonance_cycle,
        ema_bits: honesty_ema.to_bits(),
        observations: *total_observations,
        alpha_bits: alpha.to_bits(),
    }
}

#[test]
fn honesty_original_continuation_equals_restored_two_observation_replay() {
    let tag = 71u8; // Synthetic root identity only; never dereferenced as Organism.
    let mut live = Box::new(FixedFixture::pattern(0));
    let address = &*live as *const FixedFixture;
    let honesty_address = &live.honesty as *const crate::self_honesty::SelfHonesty;
    let before = honesty_raw(&live.honesty);
    assert_eq!(before, HonestyRaw { events: 7, last: Some(92),
        ema_bits: 0.75f32.to_bits(), observations: 93, alpha_bits: 0.25f32.to_bits() });
    let retained = checkpoint(&tag, &live);
    let saved = retained.canonical_bytes().unwrap();

    live.cycle = 94;
    live.honesty.observe(94, Some(1), -0.8);
    let original94 = honesty_raw(&live.honesty);
    assert_eq!(original94, HonestyRaw { events: 8, last: Some(94),
        ema_bits: 0.5625f32.to_bits(), observations: 94, alpha_bits: 0.25f32.to_bits() });
    live.cycle = 95;
    live.honesty.observe(95, None, -0.8);
    let original95 = honesty_raw(&live.honesty);
    assert_eq!(original95, HonestyRaw { events: 8, last: Some(94),
        ema_bits: 0.671875f32.to_bits(), observations: 95, alpha_bits: 0.25f32.to_bits() });
    assert_eq!(retained.canonical_bytes().unwrap(), saved);

    retained.check_restore(retained.original, live.cycle, &saved).unwrap();
    C1BoundRootValues { targets: live.targets(), saved: retained.saved }.commit();
    assert_eq!(live.cycle, 93);
    assert_eq!(honesty_raw(&live.honesty), before);
    assert_eq!(&*live as *const FixedFixture, address);
    assert_eq!(&live.honesty as *const crate::self_honesty::SelfHonesty, honesty_address);
    live.cycle = 94;
    live.honesty.observe(94, Some(1), -0.8);
    assert_eq!(honesty_raw(&live.honesty), original94);
    live.cycle = 95;
    live.honesty.observe(95, None, -0.8);
    assert_eq!(honesty_raw(&live.honesty), original95);
    assert_eq!(retained.canonical_bytes().unwrap(), saved);
    assert_eq!(&*live as *const FixedFixture, address);
    assert_eq!(&live.honesty as *const crate::self_honesty::SelfHonesty, honesty_address);
}

#[test]
fn honesty_known_33_byte_tail_preserves_options_signed_zero_and_nan_bits() {
    let tag = 72u8;
    let mut live = Box::new(FixedFixture::pattern(0));
    live.honesty.total_dissonance_events = 0x0102_0304_0506_0708;
    live.honesty.last_dissonance_cycle = Some(0);
    live.honesty.honesty_ema = f32::from_bits(0x8000_0000);
    live.honesty.total_observations = 0x1112_1314_1516_1718;
    live.honesty.alpha = f32::from_bits(0x7fc1_2345);
    let known_some: [u8; 33] = [
        8, 7, 6, 5, 4, 3, 2, 1,
        1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 128,
        24, 23, 22, 21, 20, 19, 18, 17,
        0x45, 0x23, 0xc1, 0x7f,
    ];
    let known_none: [u8; 33] = [
        8, 7, 6, 5, 4, 3, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 128,
        24, 23, 22, 21, 20, 19, 18, 17,
        0x45, 0x23, 0xc1, 0x7f,
    ];
    for (last, expected_tail) in [(Some(0), known_some), (None, known_none)] {
        live.honesty.last_dissonance_cycle = last;
        let before = honesty_raw(&live.honesty);
        let retained = checkpoint(&tag, &live);
        let saved = retained.canonical_bytes().unwrap();
        assert_eq!(&saved[IMAGE_BYTES - 33..], &expected_tail);
        live.cycle = 95;
        live.honesty.total_dissonance_events = 0;
        live.honesty.last_dissonance_cycle = Some(19);
        live.honesty.honesty_ema = 0.0;
        live.honesty.total_observations = 0;
        live.honesty.alpha = f32::from_bits(0x7fc1_2346);
        assert_ne!(honesty_raw(&live.honesty), before);
        C1BoundRootValues { targets: live.targets(), saved: retained.saved }.commit();
        assert_eq!(honesty_raw(&live.honesty), before);
        assert_eq!(retained.canonical_bytes().unwrap(), saved);
    }
}

#[test]
fn honesty_each_field_change_is_visible_and_refused_by_c93_comparator() {
    let tag = 73u8;
    let mut live = Box::new(FixedFixture::pattern(0));
    let before = honesty_raw(&live.honesty);
    let retained = checkpoint(&tag, &live);
    let saved = retained.canonical_bytes().unwrap();
    let mutations: [fn(&mut crate::self_honesty::SelfHonesty); 5] = [
        |v| v.total_dissonance_events ^= 1,
        |v| v.last_dissonance_cycle = Some(0),
        |v| v.honesty_ema = f32::from_bits(v.honesty_ema.to_bits() ^ 1),
        |v| v.total_observations ^= 1,
        |v| v.alpha = f32::from_bits(v.alpha.to_bits() ^ 1),
    ];
    for mutate in mutations {
        mutate(&mut live.honesty);
        let changed = honesty_raw(&live.honesty);
        assert_ne!(changed, before);
        assert_eq!(retained.check_current_c93(retained.original, live.values()),
            Err(C1RootValueFault::BaselineMismatch));
        let current = retained.current_image(retained.original, live.values()).unwrap();
        assert_ne!(current, saved);
        assert_eq!(honesty_raw(&live.honesty), changed);
        assert_eq!(retained.canonical_bytes().unwrap(), saved);
        C1BoundRootValues { targets: live.targets(), saved: retained.saved }.commit();
        assert_eq!(honesty_raw(&live.honesty), before);
        assert_eq!(retained.check_current_c93(retained.original, live.values()), Ok(()));
    }
}

#[test]
fn honesty_old_schema_and_old_length_sections_are_refused_before_write() {
    let tag = 74u8;
    let mut live = Box::new(FixedFixture::pattern(0));
    let retained = checkpoint(&tag, &live);
    let saved = retained.canonical_bytes().unwrap();
    live.cycle = 95;
    live.honesty.total_observations = 195;
    let before = honesty_raw(&live.honesty);
    let before_image = live.values().image().unwrap();
    let mut old_magic = saved;
    old_magic[..8].copy_from_slice(b"C1RTV001");
    let old_length = &saved[..IMAGE_BYTES - 33];
    let mut old_schema = old_length.to_vec();
    old_schema[..8].copy_from_slice(b"C1RTV001");
    old_schema[24..32].copy_from_slice(&(FIELD_COUNT - 5).to_le_bytes());
    for section in [&old_magic[..], old_length, &old_schema[..]] {
        assert_eq!(retained.check_restore(retained.original, live.cycle, section),
            Err(C1RootValueFault::ImageMismatch));
        assert_eq!(honesty_raw(&live.honesty), before);
        assert_eq!(live.values().image().unwrap(), before_image);
        assert_eq!(live.cycle, 95);
        assert_eq!(retained.canonical_bytes().unwrap(), saved);
    }
}
