//! Prepared source fixtures only; no native execution authorized here.
use super::*;

fn fixture() -> (PclFilter, CigDecomposer, LinearityInjector) {
    (PclFilter { baseline: f32::from_bits(0x80000000), alpha: f32::from_bits(0x7f800000),
        beta: f32::from_bits(0x7fc12345), total_suppressions: u64::MAX, total_observations: 93 },
    CigDecomposer {
        current: CigFactors { epistemic: f32::from_bits(0xffc23456), empowerment: f32::from_bits(1),
            novelty: f32::from_bits(0x007fffff), surprise: f32::from_bits(0xff800000) },
        ema: CigFactors { epistemic: f32::from_bits(0x3f800001), empowerment: f32::from_bits(0xbf800001),
            novelty: f32::from_bits(0), surprise: f32::from_bits(0x7fa54321) },
        alpha: f32::from_bits(0x00800000), total_observations: 0x0102030405060708,
    },
    LinearityInjector { alpha: f32::from_bits(0xffa12345), rise_per_stag: f32::from_bits(0x3e800001),
        decay: f32::from_bits(0xbe800001), cap: f32::from_bits(0x7f7fffff),
        total_stagnations_seen: 0xfedcba9876543210, total_injection_cycles: 0 })
}

fn overwrite(pcl: &mut PclFilter, cig: &mut CigDecomposer, lin: &mut LinearityInjector) {
    pcl.baseline = 1.0; pcl.alpha = 2.0; pcl.beta = 3.0;
    pcl.total_suppressions = 4; pcl.total_observations = 5;
    cig.current.epistemic = 6.0; cig.current.empowerment = 7.0;
    cig.current.novelty = 8.0; cig.current.surprise = 9.0;
    cig.ema.epistemic = 10.0; cig.ema.empowerment = 11.0;
    cig.ema.novelty = 12.0; cig.ema.surprise = 13.0;
    cig.alpha = 14.0; cig.total_observations = 15;
    lin.alpha = 16.0; lin.rise_per_stag = 17.0; lin.decay = 18.0; lin.cap = 19.0;
    lin.total_stagnations_seen = 20; lin.total_injection_cycles = 21;
}

#[test]
fn fixed_wire_offsets_cover_all_twenty_one_leaf_values() {
    let (pcl, cig, lin) = fixture();
    let image = Values::capture(&pcl, &cig, &lin).image().unwrap();
    assert_eq!(&image[..8], b"C1FBK001");
    for (offset, word) in [(8, 64u64), (16, 3), (24, 5), (32, 4), (40, 6), (48, 4),
        (68, u64::MAX), (76, 93), (120, 0x0102030405060708), (144, 0xfedcba9876543210), (152, 0)] {
        assert_eq!(&image[offset..offset + 8], &word.to_le_bytes());
    }
    for (offset, bits) in [(56, 0x80000000u32), (60, 0x7f800000), (64, 0x7fc12345),
        (84, 0xffc23456), (88, 1), (92, 0x007fffff), (96, 0xff800000),
        (100, 0x3f800001), (104, 0xbf800001), (108, 0), (112, 0x7fa54321),
        (116, 0x00800000), (128, 0xffa12345), (132, 0x3e800001), (136, 0xbe800001), (140, 0x7f7fffff)] {
        assert_eq!(&image[offset..offset + 4], &bits.to_le_bytes());
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn restoring_original_three_owners_preserves_all_raw_bits() {
    let (mut pcl, mut cig, mut lin) = fixture();
    let checkpoint = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    overwrite(&mut pcl, &mut cig, &mut lin);
    let before = Values::capture(&pcl, &cig, &lin).image().unwrap();
    let staged = checkpoint.prepare_restore(&image).unwrap();
    assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), before);
    staged.bind_to(&mut pcl, &mut cig, &mut lin, 95).unwrap().commit_feedback_only();
    assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), image);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn every_damaged_wire_byte_and_length_is_rejected_before_binding() {
    let (pcl, cig, lin) = fixture();
    let checkpoint = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    for offset in 0..IMAGE_BYTES {
        let mut damaged = image; damaged[offset] ^= 1;
        assert!(matches!(checkpoint.prepare_restore(&damaged), Err(C1FeedbackFault::ImageMismatch)));
    }
    for len in [0, 1, IMAGE_BYTES - 1] {
        assert!(matches!(checkpoint.prepare_restore(&image[..len]), Err(C1FeedbackFault::ImageMismatch)));
    }
    assert!(matches!(checkpoint.prepare_restore(&[0; IMAGE_BYTES + 1]), Err(C1FeedbackFault::ImageMismatch)));
    assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), image);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn replacing_any_one_owner_is_rejected_without_writes() {
    let (mut pcl, mut cig, mut lin) = fixture();
    let (mut other_pcl, mut other_cig, mut other_lin) = fixture();
    overwrite(&mut other_pcl, &mut other_cig, &mut other_lin);
    let checkpoint = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    let other_before = Values::capture(&other_pcl, &other_cig, &other_lin).image().unwrap();
    assert!(matches!(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut other_pcl, &mut cig, &mut lin, 95), Err(C1FeedbackFault::Owner)));
    assert!(matches!(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut pcl, &mut other_cig, &mut lin, 95), Err(C1FeedbackFault::Owner)));
    assert!(matches!(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut pcl, &mut cig, &mut other_lin, 95), Err(C1FeedbackFault::Owner)));
    assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), image);
    assert_eq!(Values::capture(&other_pcl, &other_cig, &other_lin).image().unwrap(), other_before);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn wrong_root_cycles_are_rejected_without_changing_values() {
    let (mut pcl, mut cig, mut lin) = fixture();
    for root in [0, 92, 94, 95] {
        assert!(matches!(C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, root), Err(C1FeedbackFault::CaptureCycle)));
    }
    let checkpoint = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap();
    for root in [0, 93, 94, 96] {
        assert!(matches!(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut pcl, &mut cig, &mut lin, root), Err(C1FeedbackFault::RestoreCycle)));
        assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), image);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn dropping_bound_values_does_not_restore() {
    let (mut pcl, mut cig, mut lin) = fixture();
    let checkpoint = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
    let image = checkpoint.canonical_bytes().unwrap(); overwrite(&mut pcl, &mut cig, &mut lin);
    let before = Values::capture(&pcl, &cig, &lin).image().unwrap();
    drop(checkpoint.prepare_restore(&image).unwrap().bind_to(&mut pcl, &mut cig, &mut lin, 95).unwrap());
    assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), before);
    // The retained preparation guard owns the attempt's terminal drop policy.
}

#[test]
fn named_stage_reservation_includes_values_and_comparison_image() {
    assert_eq!(named_stage_and_scratch_bytes().unwrap(),
        std::mem::size_of::<C1StagedFeedbackRestore>() + IMAGE_BYTES);
}

#[cfg(not(all(target_arch = "aarch64", target_pointer_width = "64")))]
#[test]
fn unsupported_platform_cannot_capture_original_owners() {
    let (pcl, cig, lin) = fixture();
    assert!(matches!(C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93), Err(C1FeedbackFault::Platform)));
}

// Prepared fixed-section probes, NOT_RUN. No observe/inject call or Organism.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod fixed_baseline_tests {
    use super::*;

    #[test]
    fn feedback_current_check_rejects_each_changed_leaf_without_writes() {
        let (mut pcl, mut cig, mut lin) = fixture();
        let retained = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, 93), Ok(()));
        let mutations: [fn(&mut PclFilter, &mut CigDecomposer, &mut LinearityInjector); 21] = [
            |p, _, _| p.baseline = f32::from_bits(p.baseline.to_bits() ^ 1),
            |p, _, _| p.alpha = f32::from_bits(p.alpha.to_bits() ^ 1),
            |p, _, _| p.beta = f32::from_bits(p.beta.to_bits() ^ 1),
            |p, _, _| p.total_suppressions ^= 1,
            |p, _, _| p.total_observations ^= 1,
            |_, c, _| c.current.epistemic = f32::from_bits(c.current.epistemic.to_bits() ^ 1),
            |_, c, _| c.current.empowerment = f32::from_bits(c.current.empowerment.to_bits() ^ 1),
            |_, c, _| c.current.novelty = f32::from_bits(c.current.novelty.to_bits() ^ 1),
            |_, c, _| c.current.surprise = f32::from_bits(c.current.surprise.to_bits() ^ 1),
            |_, c, _| c.ema.epistemic = f32::from_bits(c.ema.epistemic.to_bits() ^ 1),
            |_, c, _| c.ema.empowerment = f32::from_bits(c.ema.empowerment.to_bits() ^ 1),
            |_, c, _| c.ema.novelty = f32::from_bits(c.ema.novelty.to_bits() ^ 1),
            |_, c, _| c.ema.surprise = f32::from_bits(c.ema.surprise.to_bits() ^ 1),
            |_, c, _| c.alpha = f32::from_bits(c.alpha.to_bits() ^ 1),
            |_, c, _| c.total_observations ^= 1,
            |_, _, l| l.alpha = f32::from_bits(l.alpha.to_bits() ^ 1),
            |_, _, l| l.rise_per_stag = f32::from_bits(l.rise_per_stag.to_bits() ^ 1),
            |_, _, l| l.decay = f32::from_bits(l.decay.to_bits() ^ 1),
            |_, _, l| l.cap = f32::from_bits(l.cap.to_bits() ^ 1),
            |_, _, l| l.total_stagnations_seen ^= 1,
            |_, _, l| l.total_injection_cycles ^= 1,
        ];
        for mutate in mutations {
            mutate(&mut pcl, &mut cig, &mut lin);
            let changed = Values::capture(&pcl, &cig, &lin).image().unwrap();
            assert_ne!(changed, baseline);
            assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, 93), Err(C1FeedbackFault::BaselineMismatch));
            assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), changed);
            assert_eq!(retained.canonical_bytes().unwrap(), baseline);
            PclTargets::bind(&mut pcl).write(retained.saved.pcl);
            CigTargets::bind(&mut cig).write(retained.saved.cig);
            LinearityTargets::bind(&mut lin).write(retained.saved.linearity);
            assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, 93), Ok(()));
        }
    }

    #[test]
    fn feedback_current_check_requires_three_originals_and_c93() {
        let (pcl, cig, lin) = fixture();
        let (other_pcl, other_cig, other_lin) = fixture();
        let retained = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
        assert_eq!(retained.verify_fixed_c93(&other_pcl, &cig, &lin, 93), Err(C1FeedbackFault::Owner));
        assert_eq!(retained.verify_fixed_c93(&pcl, &other_cig, &lin, 93), Err(C1FeedbackFault::Owner));
        assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &other_lin, 93), Err(C1FeedbackFault::Owner));
        let before = Values::capture(&pcl, &cig, &lin).image().unwrap();
        for cycle in [0, 92, 94, 95, usize::MAX] {
            assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, cycle), Err(C1FeedbackFault::BaselineCycle));
        }
        assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), before);
    }

    #[test]
    fn feedback_commit_reestablishes_bits_for_current_check() {
        let (mut pcl, mut cig, mut lin) = fixture();
        let retained = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        overwrite(&mut pcl, &mut cig, &mut lin);
        assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, 93), Err(C1FeedbackFault::BaselineMismatch));
        retained.prepare_restore(&baseline).unwrap().bind_to(&mut pcl, &mut cig, &mut lin, 95).unwrap()
            .commit_feedback_only();
        assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, 93), Ok(()));
        pcl.baseline = 0.0;
        assert_eq!(retained.verify_fixed_c93(&pcl, &cig, &lin, 93), Err(C1FeedbackFault::BaselineMismatch));
        assert_eq!(retained.canonical_bytes().unwrap(), baseline);
    }
}

// Prepared live fixed-frame leaf definitions, NOT_RUN. Manual feedback values;
// no observe/inject/tick/Organism/runtime cycle or RNG is invoked.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod current_fixed_frame_tests {
    use super::*;

    #[test]
    fn feedback_current_image_reads_live_counters_and_keeps_c93_baseline() {
        let (mut pcl, mut cig, mut lin) = fixture();
        let retained = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        for count in [94u64, 95] {
            // These are native observation counters, not an Organism cycle
            // label. Only the real Retained wrapper supplies that metadata.
            overwrite(&mut pcl, &mut cig, &mut lin);
            pcl.total_observations = count; cig.total_observations = count + 100;
            lin.total_injection_cycles = count + 200;
            let before = Values::capture(&pcl, &cig, &lin).image().unwrap();
            assert_ne!(before, baseline);
            for _ in 0..3 {
                let current = retained.current_fixed_bytes(&pcl, &cig, &lin).unwrap();
                assert_eq!(current, before);
                assert_eq!(&current[76..84], &count.to_le_bytes());
                assert_eq!(&current[120..128], &(count + 100).to_le_bytes());
                assert_eq!(&current[152..160], &(count + 200).to_le_bytes());
                assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), before);
                assert_eq!(retained.canonical_bytes().unwrap(), baseline);
            }
        }
    }

    #[test]
    fn feedback_current_image_preserves_signed_zero_quiet_and_signaling_nan_bits() {
        let (mut pcl, mut cig, mut lin) = fixture();
        let retained = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        for bits in [0u32, 0x8000_0000, 0x7fc1_2345, 0x7fa1_2345] {
            pcl.baseline = f32::from_bits(bits);
            cig.current.epistemic = f32::from_bits(bits);
            lin.alpha = f32::from_bits(bits);
            let before = Values::capture(&pcl, &cig, &lin).image().unwrap();
            let current = retained.current_fixed_bytes(&pcl, &cig, &lin).unwrap();
            for offset in [56usize, 84, 128] {
                assert_eq!(&current[offset..offset + 4], &bits.to_le_bytes());
            }
            assert_eq!(current, before);
            assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), before);
            assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        }
    }

    #[test]
    fn feedback_current_image_rejects_each_foreign_owner_without_writes() {
        let (pcl, cig, lin) = fixture();
        let (other_pcl, other_cig, other_lin) = fixture();
        let retained = C1FeedbackCheckpoint::capture_at_c93(&pcl, &cig, &lin, 93).unwrap();
        let baseline = retained.canonical_bytes().unwrap();
        let before = Values::capture(&pcl, &cig, &lin).image().unwrap();
        let other_before = Values::capture(&other_pcl, &other_cig, &other_lin).image().unwrap();
        assert_eq!(before, other_before);
        assert_eq!(retained.current_fixed_bytes(&other_pcl, &cig, &lin), Err(C1FeedbackFault::Owner));
        assert_eq!(retained.current_fixed_bytes(&pcl, &other_cig, &lin), Err(C1FeedbackFault::Owner));
        assert_eq!(retained.current_fixed_bytes(&pcl, &cig, &other_lin), Err(C1FeedbackFault::Owner));
        assert_eq!(Values::capture(&pcl, &cig, &lin).image().unwrap(), before);
        assert_eq!(Values::capture(&other_pcl, &other_cig, &other_lin).image().unwrap(), other_before);
        assert_eq!(retained.canonical_bytes().unwrap(), baseline);
        assert_eq!(retained.current_fixed_bytes(&pcl, &cig, &lin).unwrap(), before);
    }
}
