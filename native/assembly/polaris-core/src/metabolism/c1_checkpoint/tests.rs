//! Source fixtures only. No native test execution is authorized by this file.
use super::*;

fn fixture() -> Metabolism {
    Metabolism {
        atp: f32::from_bits(0x80000000), atp_max: f32::from_bits(0x7f800000),
        state: LifecycleState::DeepSleep,
        hormones: Hormones {
            dopamine: f32::from_bits(0x7fc12345), cortisol: f32::from_bits(0xffc23456),
            curiosity_tau: f32::from_bits(1), myelin_growth_rate: f32::from_bits(0x007fffff),
            oxytocin: f32::from_bits(0xff800000), gpu_baseline_temp_c: f32::from_bits(0x3f800001),
        },
        cycle: 93, sleep_threshold: f32::from_bits(0xbf800001),
        wake_threshold: f32::from_bits(0), cognitive_time_ns: 0x0102030405060708,
        overhead_time_ns: u64::MAX, adenosine: f32::from_bits(0x7fa54321),
        last_deep_sleep_cycle: usize::MAX,
        pred_err_baseline: f32::from_bits(0x00800000), pred_err_band: f32::from_bits(0xffa12345),
    }
}

fn changed() -> Metabolism {
    let mut live = fixture();
    live.atp = 1.0; live.atp_max = 2.0; live.state = LifecycleState::Awake;
    live.hormones.dopamine = 3.0; live.hormones.cortisol = 4.0;
    live.hormones.curiosity_tau = 5.0; live.hormones.myelin_growth_rate = 6.0;
    live.hormones.oxytocin = 7.0; live.hormones.gpu_baseline_temp_c = 8.0;
    live.cycle = 95; live.sleep_threshold = 9.0; live.wake_threshold = 10.0;
    live.cognitive_time_ns = 11; live.overhead_time_ns = 12; live.adenosine = 13.0;
    live.last_deep_sleep_cycle = 14; live.pred_err_baseline = 15.0; live.pred_err_band = 16.0;
    live
}

#[test]
fn exact_image_has_the_independently_enumerated_wire_layout() {
    let image = Values::capture(&fixture()).image().unwrap();
    assert_eq!(&image[..8], b"C1MET001");
    for (offset, expected) in [(8, 64u64), (16, 13), (24, 6), (65, 93),
        (81, 0x0102030405060708), (89, u64::MAX), (101, usize::MAX as u64)] {
        assert_eq!(&image[offset..offset + 8], &expected.to_le_bytes());
    }
    assert_eq!(image[40], 2);
    for (offset, bits) in [(32, 0x80000000u32), (36, 0x7f800000), (41, 0x7fc12345),
        (45, 0xffc23456), (49, 1), (53, 0x007fffff), (57, 0xff800000),
        (61, 0x3f800001), (73, 0xbf800001), (77, 0), (97, 0x7fa54321),
        (109, 0x00800000), (113, 0xffa12345)] {
        assert_eq!(&image[offset..offset + 4], &bits.to_le_bytes());
    }
}

#[test]
fn every_state_has_its_fixed_tag_without_native_clone() {
    for (state, tag) in [(LifecycleState::Awake, 0), (LifecycleState::Dreaming, 1),
        (LifecycleState::DeepSleep, 2)] {
        let mut live = fixture(); live.state = state;
        let saved = Values::capture(&live);
        assert_eq!(saved.image().unwrap()[40], tag);
        assert_eq!(saved.state.native(), live.state);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn original_object_restores_all_leaf_bits_after_all_preparation() {
    let mut live = fixture();
    let checkpoint = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    live = changed();
    let before = Values::capture(&live).image().unwrap();
    let staged = checkpoint.prepare_restore(&image).unwrap();
    assert_eq!(Values::capture(&live).image().unwrap(), before);
    staged.bind_to(&mut live, 95).unwrap().commit_metabolism_only();
    assert_eq!(Values::capture(&live).image().unwrap(), image);
    assert_eq!(live.cycle, 93);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn every_changed_wire_byte_and_wrong_length_is_rejected_before_target_binding() {
    let live = fixture();
    let checkpoint = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    for offset in 0..IMAGE_BYTES {
        let mut damaged = image; damaged[offset] ^= 1;
        assert!(matches!(checkpoint.prepare_restore(&damaged), Err(C1MetabolismFault::ImageMismatch)));
    }
    for len in [0, 1, IMAGE_BYTES - 1] {
        assert!(matches!(checkpoint.prepare_restore(&image[..len]), Err(C1MetabolismFault::ImageMismatch)));
    }
    assert!(matches!(checkpoint.prepare_restore(&[0; IMAGE_BYTES + 1]), Err(C1MetabolismFault::ImageMismatch)));
    assert_eq!(Values::capture(&live).image().unwrap(), image);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn another_owner_is_rejected_without_writing_either_object() {
    let live = fixture(); let mut other = changed();
    let checkpoint = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    let before = Values::capture(&other).image().unwrap();
    assert!(matches!(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut other, 95),
        Err(C1MetabolismFault::Owner)));
    assert_eq!(Values::capture(&live).image().unwrap(), image);
    assert_eq!(Values::capture(&other).image().unwrap(), before);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn both_native_and_root_cycles_are_checked_at_capture_and_bind() {
    let mut live = fixture();
    for root in [0, 92, 94, 95] {
        assert!(matches!(C1MetabolismCheckpoint::capture_at_c93(&live, root), Err(C1MetabolismFault::CaptureCycle)));
    }
    live.cycle = 92;
    assert!(matches!(C1MetabolismCheckpoint::capture_at_c93(&live, 93), Err(C1MetabolismFault::CaptureCycle)));
    live.cycle = 93;
    let checkpoint = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    for (native, root) in [(93, 95), (94, 95), (95, 93), (95, 94), (96, 95)] {
        live.cycle = native;
        let before = Values::capture(&live).image().unwrap();
        assert!(matches!(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut live, root),
            Err(C1MetabolismFault::RestoreCycle)));
        assert_eq!(Values::capture(&live).image().unwrap(), before);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn abandoning_a_bound_component_does_not_write_or_rollback() {
    let mut live = fixture();
    let checkpoint = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap(); live = changed();
    let before = Values::capture(&live).image().unwrap();
    drop(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut live, 95).unwrap());
    assert_eq!(Values::capture(&live).image().unwrap(), before);
    // The outer Retained preparation guard supplies the terminal abandonment
    // policy. This standalone value helper cannot issue an attempt capability.
}

#[test]
fn declared_staging_reservation_includes_typed_values_and_wire_comparison() {
    assert_eq!(named_stage_and_scratch_bytes().unwrap(),
        std::mem::size_of::<C1StagedMetabolismRestore>() + IMAGE_BYTES);
}

#[cfg(not(all(target_arch = "aarch64", target_pointer_width = "64")))]
#[test]
fn unsupported_platform_never_captures_an_owner() {
    assert!(matches!(C1MetabolismCheckpoint::capture_at_c93(&fixture(), 93), Err(C1MetabolismFault::Platform)));
}

// Prepared fixed-section probes, NOT_RUN. No Organism, tick or RNG.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod fixed_baseline_tests {
    use super::*;

    #[test]
    fn metabolism_current_check_rejects_each_changed_leaf_without_writes() {
        let mut live = fixture();
        let retained = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        assert_eq!(retained.verify_fixed_c93(&live, 93), Ok(()));
        // Independently enumerated non-cycle leaves, including profiling fields.
        let mutations: [fn(&mut Metabolism); 17] = [
            |v| v.atp = f32::from_bits(v.atp.to_bits() ^ 1),
            |v| v.atp_max = f32::from_bits(v.atp_max.to_bits() ^ 1),
            |v| v.state = LifecycleState::Awake,
            |v| v.hormones.dopamine = f32::from_bits(v.hormones.dopamine.to_bits() ^ 1),
            |v| v.hormones.cortisol = f32::from_bits(v.hormones.cortisol.to_bits() ^ 1),
            |v| v.hormones.curiosity_tau = f32::from_bits(v.hormones.curiosity_tau.to_bits() ^ 1),
            |v| v.hormones.myelin_growth_rate = f32::from_bits(v.hormones.myelin_growth_rate.to_bits() ^ 1),
            |v| v.hormones.oxytocin = f32::from_bits(v.hormones.oxytocin.to_bits() ^ 1),
            |v| v.hormones.gpu_baseline_temp_c = f32::from_bits(v.hormones.gpu_baseline_temp_c.to_bits() ^ 1),
            |v| v.sleep_threshold = f32::from_bits(v.sleep_threshold.to_bits() ^ 1),
            |v| v.wake_threshold = f32::from_bits(v.wake_threshold.to_bits() ^ 1),
            |v| v.cognitive_time_ns ^= 1,
            |v| v.overhead_time_ns ^= 1,
            |v| v.adenosine = f32::from_bits(v.adenosine.to_bits() ^ 1),
            |v| v.last_deep_sleep_cycle ^= 1,
            |v| v.pred_err_baseline = f32::from_bits(v.pred_err_baseline.to_bits() ^ 1),
            |v| v.pred_err_band = f32::from_bits(v.pred_err_band.to_bits() ^ 1),
        ];
        for mutate in mutations {
            mutate(&mut live);
            let changed = Values::capture(&live).image().unwrap();
            assert_ne!(changed, baseline);
            assert_eq!(retained.verify_fixed_c93(&live, 93), Err(C1MetabolismFault::BaselineMismatch));
            assert_eq!(Values::capture(&live).image().unwrap(), changed);
            assert_eq!(retained.canonical_bytes().unwrap(), baseline);
            Targets::bind(&mut live).write_values_then_cycle(retained.saved);
            assert_eq!(retained.verify_fixed_c93(&live, 93), Ok(()));
        }
    }

    #[test]
    fn metabolism_current_check_requires_original_and_both_c93_clocks() {
        let mut live = fixture();
        let other = fixture();
        let retained = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
        assert_eq!(retained.verify_fixed_c93(&other, 93), Err(C1MetabolismFault::Owner));
        for (native, root) in [(92, 93), (94, 93), (95, 93), (93, 92), (93, 94), (93, 95)] {
            live.cycle = native;
            let before = Values::capture(&live).image().unwrap();
            assert_eq!(retained.verify_fixed_c93(&live, root), Err(C1MetabolismFault::BaselineCycle));
            assert_eq!(Values::capture(&live).image().unwrap(), before);
        }
    }

    #[test]
    fn metabolism_commit_reestablishes_bits_for_current_check() {
        let mut live = fixture();
        let retained = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        live = changed();
        assert_eq!(retained.verify_fixed_c93(&live, 95), Err(C1MetabolismFault::BaselineCycle));
        retained.prepare_restore(&baseline).unwrap().bind_to(&mut live, 95).unwrap()
            .commit_metabolism_only();
        assert_eq!(retained.verify_fixed_c93(&live, 93), Ok(()));
        live.atp = 0.0;
        assert_eq!(retained.verify_fixed_c93(&live, 93), Err(C1MetabolismFault::BaselineMismatch));
        assert_eq!(retained.canonical_bytes().unwrap(), baseline);
    }
}

// Prepared live fixed-frame leaf definitions, NOT_RUN. Manual scalar fixture;
// no tick, Organism, runtime cycle or RNG is invoked.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod current_fixed_frame_tests {
    use super::*;

    #[test]
    fn metabolism_current_image_reads_live_94_95_and_keeps_c93_baseline() {
        let mut live = fixture();
        let retained = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        assert_eq!(retained.current_fixed_bytes(&live).unwrap(), baseline);
        for cycle in [94usize, 95] {
            live.cycle = cycle;
            live.cognitive_time_ns = cycle as u64 * 17;
            live.overhead_time_ns = cycle as u64 * 19;
            live.atp = f32::from_bits(0x7fc0_0000 | cycle as u32);
            let before = Values::capture(&live).image().unwrap();
            assert_ne!(before, baseline);
            for _ in 0..3 {
                let current = retained.current_fixed_bytes(&live).unwrap();
                assert_eq!(current, before);
                assert_eq!(&current[65..73], &(cycle as u64).to_le_bytes());
                assert_eq!(&current[81..89], &live.cognitive_time_ns.to_le_bytes());
                assert_eq!(&current[89..97], &live.overhead_time_ns.to_le_bytes());
                assert_eq!(Values::capture(&live).image().unwrap(), before);
                assert_eq!(retained.canonical_bytes().unwrap(), baseline);
            }
        }
    }

    #[test]
    fn metabolism_current_image_keeps_raw_bits_and_unaligned_native_counter() {
        let mut live = fixture();
        let retained = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        // No root-cycle argument exists in this leaf. Counters17/1001 are not
        // coerced to C93/C94/C95 or claimed equal to an actual Organism counter.
        for (cycle, bits) in [(17usize, 0x8000_0000u32), (94, 0x7fc1_2345),
            (1001, 0x7fa1_2345), (usize::MAX, 0)] {
            live.cycle = cycle;
            live.atp = f32::from_bits(bits);
            let before = Values::capture(&live).image().unwrap();
            let current = retained.current_fixed_bytes(&live).unwrap();
            assert_eq!(&current[32..36], &bits.to_le_bytes());
            assert_eq!(&current[65..73], &(cycle as u64).to_le_bytes());
            assert_eq!(current, before);
            assert_eq!(live.cycle, cycle);
            assert_eq!(live.atp.to_bits(), bits);
            assert_eq!(Values::capture(&live).image().unwrap(), before);
            assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        }
    }

    #[test]
    fn metabolism_current_image_rejects_equal_values_on_a_foreign_owner() {
        let mut live = fixture();
        let mut other = fixture();
        let retained = C1MetabolismCheckpoint::capture_at_c93(&live, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        live.cycle = 95; other.cycle = 95;
        let before = Values::capture(&live).image().unwrap();
        let other_before = Values::capture(&other).image().unwrap();
        assert_eq!(before, other_before);
        assert_eq!(retained.current_fixed_bytes(&other), Err(C1MetabolismFault::Owner));
        assert_eq!(Values::capture(&live).image().unwrap(), before);
        assert_eq!(Values::capture(&other).image().unwrap(), other_before);
        assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        assert_eq!(retained.current_fixed_bytes(&live).unwrap(), before);
    }
}
