//! Prepared fixtures only. No Rust/native execution in this source-only stage.
use super::*;
const GRANT: usize = 131_072;

fn episode(cycle: usize) -> ReplayEpisode {
    let mut event_type = String::with_capacity(16);
    event_type.push_str("eureka");
    let mut input = Vec::with_capacity(4);
    input.extend([f32::from_bits(0x80000000), f32::from_bits(0x7fc12345),
        f32::from_bits(1), f32::from_bits(0xff800000)]);
    ReplayEpisode { cycle, h_hash: 0x0102030405060708, event_type,
        valence: f32::from_bits(0xffc23456), input_snapshot: Some(input) }
}
fn fixture() -> (SleepCycle, Option<LifecycleState>) {
    let log = SleepWorkLog { synapses_pruned: 1, eligibility_resets: 2,
        sigma_clears: 3, ripples_replayed: 4, downscale_total: f32::from_bits(0x7fa54321),
        sleep_start_cycle: 90, sleep_end_cycle: 92 };
    let mut queue = VecDeque::with_capacity(8);
    queue.push_back(episode(80));
    let mut second = episode(81);
    second.event_type.clear(); second.event_type.push_str("\0б");
    second.input_snapshot = None;
    queue.push_back(second);
    (SleepCycle { log, awake_episodes: queue,
        c1_owner: super::super::C1SleepOwner::new() }, Some(LifecycleState::Dreaming))
}
fn snapshot(live: &SleepCycle, last: &Option<LifecycleState>) -> Vec<u8> {
    let mut count = Count { total: 0, limit: GRANT };
    emit_image(live, last, &mut count).unwrap();
    let mut image = Vec::with_capacity(count.total);
    emit_image(live, last, &mut Fill { target: &mut image, limit: count.total }).unwrap();
    image
}

#[test]
fn wire_header_and_raw_log_and_episode_words() {
    let (live, last) = fixture();
    let image = snapshot(&live, &last);
    assert_eq!(&image[..8], b"C1SLP002");
    for (offset, value) in [(8, 64u64), (16, 3), (24, 7), (32, 5), (40, 2),
        (48, live.awake_episodes.capacity() as u64), (58, 1), (66, 2), (74, 3), (82, 4),
        (94, 90), (102, 92), (110, 80), (118, 0x0102030405060708), (126, 6),
        (134, live.awake_episodes[0].event_type.capacity() as u64), (153, 4),
        (161, live.awake_episodes[0].input_snapshot.as_ref().unwrap().capacity() as u64)] {
        assert_eq!(&image[offset..offset + 8], &value.to_le_bytes());
    }
    assert_eq!(image[56], 2);
    assert_eq!(image[57], 1);
    assert_eq!(&image[90..94], &0x7fa54321u32.to_le_bytes());
    assert_eq!(&image[142..148], b"eureka");
    assert_eq!(&image[148..152], &0xffc23456u32.to_le_bytes());
    assert_eq!(image[152], 1);
    for (offset, bits) in [(169, 0x80000000u32), (173, 0x7fc12345), (177, 1), (181, 0xff800000)] {
        assert_eq!(&image[offset..offset + 4], &bits.to_le_bytes());
    }
    assert_eq!(image.len(), 225);
}

#[test]
fn state_options_and_empty_snapshot_remain_distinct() {
    let (mut live, _) = fixture();
    for (value, tag) in [(None, 0), (Some(LifecycleState::Awake), 1),
        (Some(LifecycleState::Dreaming), 2), (Some(LifecycleState::DeepSleep), 3)] {
        assert_eq!(snapshot(&live, &value)[56], tag);
    }
    let last = Some(LifecycleState::DeepSleep);
    let none = snapshot(&live, &last);
    live.awake_episodes[1].input_snapshot = Some(Vec::new());
    let empty = snapshot(&live, &last);
    assert_ne!(none, empty);
    assert_eq!(empty.len(), none.len() + 16);
}

#[test]
fn native_new_default_and_clone_have_distinct_private_identities() {
    let live = SleepCycle::new();
    let defaulted = SleepCycle::default();
    let cloned = live.clone();
    assert!(!Arc::ptr_eq(&live.c1_owner.0, &defaulted.c1_owner.0));
    assert!(!Arc::ptr_eq(&live.c1_owner.0, &cloned.c1_owner.0));
    assert!(!Arc::ptr_eq(&defaulted.c1_owner.0, &cloned.c1_owner.0));
    for owner in [&live.c1_owner.0, &defaulted.c1_owner.0, &cloned.c1_owner.0] {
        assert_eq!(Arc::strong_count(owner), 1);
        assert_eq!(Arc::weak_count(owner), 0);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn empty_clone_in_original_slot_cannot_impersonate_retained_owner() {
    let (mut live, mut last) = fixture();
    live.awake_episodes.clear();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    let baseline = checkpoint.canonical_bytes().to_vec();
    let mut cloned = live.clone();
    // Privileged fixture setup restores capacity metadata to show that equality
    // of the canonical image cannot establish owner identity.
    cloned.awake_episodes = VecDeque::with_capacity(live.awake_episodes.capacity());
    assert_eq!(snapshot(&cloned, &last), baseline);
    let original = std::mem::replace(&mut live, cloned);
    assert!(matches!(checkpoint.prepare_restore(&baseline).unwrap()
        .bind_to(&mut live, &mut last, 95), Err(C1SleepFault::Identity)));
    assert_eq!(snapshot(&live, &last), baseline);
    assert!(Arc::ptr_eq(&checkpoint.anchor, &original.c1_owner.0));
    assert!(!Arc::ptr_eq(&checkpoint.anchor, &live.c1_owner.0));
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn retained_anchor_rejects_duplicate_capture_and_strong_or_weak_aliases() {
    let (mut live, mut last) = fixture();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    let baseline = checkpoint.canonical_bytes().to_vec();
    assert!(matches!(C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT), Err(C1SleepFault::Identity)));
    let extra = Arc::clone(&live.c1_owner.0);
    assert!(matches!(checkpoint.prepare_restore(&baseline).unwrap()
        .bind_to(&mut live, &mut last, 95), Err(C1SleepFault::Identity)));
    drop(extra);
    let weak = Arc::downgrade(&live.c1_owner.0);
    assert!(matches!(checkpoint.prepare_restore(&baseline).unwrap()
        .bind_to(&mut live, &mut last, 95), Err(C1SleepFault::Identity)));
    drop(weak);
    assert_eq!(snapshot(&live, &last), baseline);
    checkpoint.prepare_restore(&baseline).unwrap().bind_to(&mut live, &mut last, 95)
        .unwrap().commit_sleep_only();
    assert_eq!(snapshot(&live, &last), baseline);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn zero_one_two_native_appends_restore_values_and_original_prefix() {
    for appended in 0..=2 {
        let (mut live, mut last) = fixture();
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        let baseline = checkpoint.canonical_bytes().to_vec();
        let original_event = live.awake_episodes[0].event_type.as_ptr();
        let original_input = live.awake_episodes[0].input_snapshot.as_ref().unwrap().as_ptr();
        let original_allocation = allocation(&live.awake_episodes);
        if appended == 2 { live.record_episode(episode(94)); }
        if appended > 0 { live.record_episode(episode(95)); }
        live.begin(94); let _ = live.end(95); last = Some(LifecycleState::Awake);
        let changed = snapshot(&live, &last);
        let staged = checkpoint.prepare_restore(&baseline).unwrap();
        assert_eq!(snapshot(&live, &last), changed);
        staged.bind_to(&mut live, &mut last, 95).unwrap().commit_sleep_only();
        assert_eq!(snapshot(&live, &last), baseline);
        assert_eq!(live.awake_episodes[0].event_type.as_ptr(), original_event);
        assert_eq!(live.awake_episodes[0].input_snapshot.as_ref().unwrap().as_ptr(), original_input);
        assert_eq!(allocation(&live.awake_episodes), original_allocation);
        assert!(checkpoint.allocated_heap_bytes() <= GRANT);
        assert_eq!(checkpoint.canonical_bytes(), baseline);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn foreign_owner_and_transition_slot_rejected_without_writes() {
    let (mut live, mut last) = fixture(); let (mut other, mut other_last) = fixture();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    let baseline = checkpoint.canonical_bytes();
    assert!(matches!(checkpoint.prepare_restore(baseline).unwrap().bind_to(&mut other, &mut last, 95), Err(C1SleepFault::Owner)));
    assert!(matches!(checkpoint.prepare_restore(baseline).unwrap().bind_to(&mut live, &mut other_last, 95), Err(C1SleepFault::Owner)));
    assert_eq!(snapshot(&live, &last), baseline);
    assert_eq!(snapshot(&other, &other_last), baseline);
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn changed_prefix_value_or_storage_is_rejected() {
    let (mut live, mut last) = fixture();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    live.awake_episodes[0].valence = f32::from_bits(0xffc23457);
    let before = snapshot(&live, &last);
    assert!(matches!(checkpoint.prepare_restore(checkpoint.canonical_bytes()).unwrap()
        .bind_to(&mut live, &mut last, 95), Err(C1SleepFault::PrefixValues)));
    assert_eq!(snapshot(&live, &last), before);

    let (mut live, mut last) = fixture();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    let mut replacement = String::with_capacity(live.awake_episodes[0].event_type.capacity());
    replacement.push_str(&live.awake_episodes[0].event_type);
    let original = std::mem::replace(&mut live.awake_episodes[0].event_type, replacement);
    let before = snapshot(&live, &last);
    assert!(matches!(checkpoint.prepare_restore(checkpoint.canonical_bytes()).unwrap()
        .bind_to(&mut live, &mut last, 95), Err(C1SleepFault::PrefixOwner)));
    assert_eq!(snapshot(&live, &last), before);
    assert_ne!(original.as_ptr(), live.awake_episodes[0].event_type.as_ptr());
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn too_many_tail_entries_invalid_cycles_and_capacity_change_are_rejected() {
    for case in 0..3 {
        let (mut live, mut last) = fixture();
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        match case {
            0 => { for cycle in 94..=96 { live.record_episode(episode(cycle)); } }
            1 => { live.record_episode(episode(93)); }
            _ => { live.awake_episodes.reserve(32); }
        }
        let before = snapshot(&live, &last);
        let fault = match checkpoint.prepare_restore(checkpoint.canonical_bytes()).unwrap()
            .bind_to(&mut live, &mut last, 95) {
            Err(fault) => fault,
            Ok(_) => panic!("invalid queue was accepted"),
        };
        if case == 2 { assert_eq!(fault, C1SleepFault::Capacity); }
        else { assert_eq!(fault, C1SleepFault::Suffix); }
        assert_eq!(snapshot(&live, &last), before);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn damaged_image_cycles_length_and_grants_fail_before_write() {
    let (mut live, mut last) = fixture();
    for root in [0, 92, 94, 95] {
        assert!(matches!(C1SleepCheckpoint::capture_at_c93(&live, &last, root, GRANT), Err(C1SleepFault::CaptureCycle)));
    }
    assert!(matches!(C1SleepCheckpoint::capture_at_c93(&live, &last, 93, 0), Err(C1SleepFault::Budget)));
    assert!(matches!(C1SleepCheckpoint::capture_at_c93(&live, &last, 93, MAX_HEAP + 1), Err(C1SleepFault::Budget)));
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    let baseline = checkpoint.canonical_bytes().to_vec();
    for offset in 0..baseline.len() {
        let mut bad = baseline.clone(); bad[offset] ^= 1;
        assert!(matches!(checkpoint.prepare_restore(&bad), Err(C1SleepFault::Image)));
    }
    for len in [0, 1, baseline.len() - 1] {
        assert!(matches!(checkpoint.prepare_restore(&baseline[..len]), Err(C1SleepFault::Image)));
    }
    let mut oversized = baseline.clone(); oversized.push(0);
    assert!(matches!(checkpoint.prepare_restore(&oversized), Err(C1SleepFault::Image)));
    for root in [0, 93, 94, 96] {
        assert!(matches!(checkpoint.prepare_restore(&baseline).unwrap().bind_to(&mut live, &mut last, root), Err(C1SleepFault::RestoreCycle)));
    }
    assert_eq!(snapshot(&live, &last), baseline);
    let (mut crowded, crowded_last) = fixture();
    crowded.awake_episodes = VecDeque::with_capacity(128);
    for cycle in 1..=94 { crowded.record_episode(episode(cycle)); }
    assert!(matches!(C1SleepCheckpoint::capture_at_c93(&crowded, &crowded_last, 93, GRANT), Err(C1SleepFault::PrefixLength)));
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn wrapped_and_empty_nonzero_head_survive_append_only_undo() {
    for initial in [0, 2] {
        let (mut live, mut last) = fixture();
        live.awake_episodes = VecDeque::with_capacity(4);
        for _ in 0..live.awake_episodes.capacity() - 1 {
            live.awake_episodes.push_back(episode(1)); live.awake_episodes.pop_front();
        }
        // Fixture-only next-append witness. It is not a production observer.
        live.awake_episodes.push_back(episode(80));
        let next_slot = live.awake_episodes.front().unwrap() as *const ReplayEpisode;
        if initial == 0 { live.awake_episodes.pop_back(); }
        else { live.awake_episodes.push_back(episode(81)); }
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        let baseline = checkpoint.canonical_bytes().to_vec();
        live.record_episode(episode(94)); live.record_episode(episode(95));
        checkpoint.prepare_restore(&baseline).unwrap().bind_to(&mut live, &mut last, 95).unwrap().commit_sleep_only();
        assert_eq!(snapshot(&live, &last), baseline);
        if initial == 0 { live.awake_episodes.push_back(episode(94)); }
        else { assert_eq!((live.awake_episodes.as_slices().0.len(), live.awake_episodes.as_slices().1.len()), (1, 1)); }
        assert_eq!(live.awake_episodes.front().unwrap() as *const ReplayEpisode, next_slot);
    }
}

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn dropping_bound_does_not_modify_sleep_values() {
    let (mut live, mut last) = fixture();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    live.record_episode(episode(95)); live.begin(94); last = None;
    let before = snapshot(&live, &last);
    drop(checkpoint.prepare_restore(checkpoint.canonical_bytes()).unwrap().bind_to(&mut live, &mut last, 95).unwrap());
    assert_eq!(snapshot(&live, &last), before);
}

#[cfg(not(all(target_arch = "aarch64", target_pointer_width = "64")))]
#[test]
fn unsupported_platform_cannot_capture() {
    let (live, last) = fixture();
    assert!(matches!(C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT), Err(C1SleepFault::Platform)));
}

// Prepared declared-value fixtures, NOT_RUN. No Organism/run_cycle/RNG.
// Pure leaf retries do not establish the common Retained sticky guard.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod declared_baseline_tests {
    use super::*;

    fn rejected_without_writes(checkpoint: &C1SleepCheckpoint, live: &SleepCycle,
        last: &Option<LifecycleState>, cycle: usize, fault: C1SleepFault) {
        let current = snapshot(live, last);
        let retained = checkpoint.canonical_bytes().to_vec();
        assert_eq!(checkpoint.verify_declared_c93(live, last, cycle), Err(fault));
        assert_eq!(snapshot(live, last), current);
        assert_eq!(checkpoint.canonical_bytes(), retained);
    }

    #[test]
    fn declared_sleep_c93_matches_initial_and_zero_one_two_append_restores() {
        for appended in 0..=2 {
            let (mut live, mut last) = fixture();
            let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
            let baseline = checkpoint.canonical_bytes().to_vec();
            assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
            for cycle in 94..94 + appended { live.record_episode(episode(cycle)); }
            live.begin(94); let _ = live.end(95); last = Some(LifecycleState::Awake);
            rejected_without_writes(&checkpoint, &live, &last, 95, C1SleepFault::BaselineCycle);
            rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::BaselineMismatch);
            checkpoint.prepare_restore(&baseline).unwrap().bind_to(&mut live, &mut last, 95)
                .unwrap().commit_sleep_only();
            assert_eq!(snapshot(&live, &last), baseline);
            assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
        }
    }

    #[test]
    fn declared_sleep_checks_seven_log_leaves_states_and_ieee_payloads() {
        let (mut live, mut last) = fixture();
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        let mutations: [fn(&mut SleepWorkLog); 7] = [
            |v| v.synapses_pruned ^= 1, |v| v.eligibility_resets ^= 1,
            |v| v.sigma_clears ^= 1, |v| v.ripples_replayed ^= 1,
            |v| v.downscale_total = f32::from_bits(v.downscale_total.to_bits() ^ 1),
            |v| v.sleep_start_cycle ^= 1, |v| v.sleep_end_cycle ^= 1,
        ];
        for mutate in mutations {
            mutate(&mut live.log);
            rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::BaselineMismatch);
            checkpoint.log.write(&mut live.log);
        }
        for state in [None, Some(LifecycleState::Awake), Some(LifecycleState::DeepSleep)] {
            last = state;
            rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::BaselineMismatch);
        }
        last = checkpoint.last.native();
        assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
        for (before, after) in [(0x8000_0000, 0), (0x7fc1_2345, 0x7fc1_2346),
            (0x7fa1_2345, 0x7fa1_2346)] {
            let (mut live, last) = fixture();
            live.log.downscale_total = f32::from_bits(before);
            let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
            assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
            live.log.downscale_total = f32::from_bits(after);
            rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::BaselineMismatch);
        }
    }

    #[test]
    fn declared_sleep_checks_episode_values_lengths_and_option_distinction() {
        let mutations: [fn(&mut ReplayEpisode); 6] = [
            |v| v.cycle ^= 1, |v| v.h_hash ^= 1,
            |v| { v.event_type.clear(); v.event_type.push_str("Eureka"); },
            |v| v.valence = f32::from_bits(v.valence.to_bits() ^ 1),
            |v| { let input = v.input_snapshot.as_mut().unwrap(); input[1] = f32::from_bits(input[1].to_bits() ^ 1); },
            |v| { v.input_snapshot.as_mut().unwrap().pop(); },
        ];
        for mutate in mutations {
            let (mut live, last) = fixture();
            let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
            mutate(&mut live.awake_episodes[0]);
            rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::BaselineMismatch);
        }
        let (mut live, last) = fixture();
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        live.awake_episodes[1].input_snapshot = Some(Vec::new());
        rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::PrefixOwner);
    }

    #[test]
    fn declared_sleep_rejects_foreign_slots_clone_aliases_and_wrong_cycle() {
        let (mut live, last) = fixture(); let (other, other_last) = fixture();
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        rejected_without_writes(&checkpoint, &other, &last, 93, C1SleepFault::Owner);
        rejected_without_writes(&checkpoint, &live, &other_last, 93, C1SleepFault::Owner);
        for cycle in [0, 92, 94, 95, usize::MAX] {
            rejected_without_writes(&checkpoint, &live, &last, cycle, C1SleepFault::BaselineCycle);
        }
        let extra = Arc::clone(&live.c1_owner.0);
        rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::Identity);
        drop(extra);
        let weak = Arc::downgrade(&live.c1_owner.0);
        rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::Identity);
        drop(weak);
        let cloned = live.clone();
        let original = std::mem::replace(&mut live, cloned);
        rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::Identity);
        assert!(Arc::ptr_eq(&checkpoint.anchor, &original.c1_owner.0));
        let replacement = std::mem::replace(&mut live, original);
        drop(replacement);
        assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
    }

    #[test]
    fn declared_sleep_rejects_equal_content_on_replaced_string_or_vector_backing() {
        for replace_string in [true, false] {
            let (mut live, last) = fixture();
            let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
            if replace_string {
                let event = &mut live.awake_episodes[0].event_type;
                let mut replacement = String::with_capacity(event.capacity());
                replacement.push_str(event);
                let held_original = std::mem::replace(event, replacement);
                assert_eq!(snapshot(&live, &last), checkpoint.canonical_bytes());
                rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::PrefixOwner);
                assert_ne!(held_original.as_ptr(), live.awake_episodes[0].event_type.as_ptr());
                assert_eq!(held_original.as_bytes(), live.awake_episodes[0].event_type.as_bytes());
            } else {
                let input = live.awake_episodes[0].input_snapshot.as_mut().unwrap();
                let mut replacement = Vec::with_capacity(input.capacity());
                replacement.extend_from_slice(input);
                let held_original = std::mem::replace(input, replacement);
                assert_eq!(snapshot(&live, &last), checkpoint.canonical_bytes());
                rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::PrefixOwner);
                let current = live.awake_episodes[0].input_snapshot.as_ref().unwrap();
                assert_ne!(held_original.as_ptr(), current.as_ptr());
                assert_eq!(held_original.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    current.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn declared_sleep_rejects_queue_changes_and_defensive_witness_length() {
        for case in 0..4 {
            let (mut live, last) = fixture();
            let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
            let expected = match case {
                0 => { live.awake_episodes.pop_back(); C1SleepFault::BaselineMismatch },
                1 => { live.awake_episodes.push_back(episode(94)); C1SleepFault::BaselineMismatch },
                2 => { live.awake_episodes.pop_front(); live.awake_episodes.push_back(episode(82)); C1SleepFault::PrefixOwner },
                _ => { live.awake_episodes.reserve(32); C1SleepFault::Capacity },
            };
            rejected_without_writes(&checkpoint, &live, &last, 93, expected);
        }
        let (live, last) = fixture();
        let mut checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        // Private test corruption is not claimed reachable through native writers.
        checkpoint.prefix_owners.pop();
        let remaining = checkpoint.prefix_owners.len();
        rejected_without_writes(&checkpoint, &live, &last, 93, C1SleepFault::BaselineMismatch);
        assert_eq!(checkpoint.prefix_owners.len(), remaining);
    }

    #[test]
    fn declared_sleep_wrapped_and_empty_nonzero_head_compare_after_undo() {
        for initial in [0, 2] {
            let (mut live, mut last) = fixture();
            live.awake_episodes = VecDeque::with_capacity(4);
            for _ in 0..live.awake_episodes.capacity() - 1 {
                live.awake_episodes.push_back(episode(1)); live.awake_episodes.pop_front();
            }
            live.awake_episodes.push_back(episode(80));
            // Fixture-only physical next-append witness, not a production observer.
            let original_next = live.awake_episodes.front().unwrap() as *const ReplayEpisode;
            if initial == 0 { live.awake_episodes.pop_back(); }
            else { live.awake_episodes.push_back(episode(81)); }
            let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
            let baseline = checkpoint.canonical_bytes().to_vec();
            assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
            live.record_episode(episode(94)); live.record_episode(episode(95));
            checkpoint.prepare_restore(&baseline).unwrap().bind_to(&mut live, &mut last, 95)
                .unwrap().commit_sleep_only();
            assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
            assert_eq!(snapshot(&live, &last), baseline);
            if initial == 0 { live.awake_episodes.push_back(episode(90)); }
            else { assert_eq!((live.awake_episodes.as_slices().0.len(), live.awake_episodes.as_slices().1.len()), (1, 1)); }
            assert_eq!(live.awake_episodes.front().unwrap() as *const ReplayEpisode, original_next);
            if initial == 0 { live.awake_episodes.pop_back(); }
            assert_eq!(checkpoint.verify_declared_c93(&live, &last, 93), Ok(()));
        }
    }
}

// Current Sleep definitions NOT_RUN. Direct append/corruption is fixture setup,
// not native writer qualification, hidden-head observation or common admission.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_sleep_exports_actual_94_95_log_state_and_appended_episodes() {
    let (mut live, mut last) = fixture();
    let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
    let saved = checkpoint.canonical_bytes().to_vec();
    for (cycle, bits) in [(94, 0x7fc1_2345u32), (95, 0x7fa1_2345u32)] {
        live.awake_episodes.push_back(episode(cycle));
        live.log.synapses_pruned = cycle; live.log.downscale_total = f32::from_bits(bits);
        last = Some(LifecycleState::DeepSleep);
        let before = snapshot(&live, &last);
        let mut output = vec![0xaa; checkpoint.current_image_bytes(&live, &last, cycle).unwrap()];
        for _ in 0..2 {
            checkpoint.current_image_into(&live, &last, cycle, &mut output).unwrap();
            assert_eq!(&output[40..48], &(live.awake_episodes.len() as u64).to_le_bytes());
            assert_eq!(&output[58..66], &(cycle as u64).to_le_bytes());
            assert_eq!(&output[90..94], &bits.to_le_bytes()); assert_eq!(output[56], 3);
            assert_eq!(output, before); assert_ne!(output, saved);
            assert_eq!(snapshot(&live, &last), before); assert_eq!(checkpoint.canonical_bytes(), saved.as_slice());
        }
    }
}
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_sleep_refuses_nonexact_length_prefix_corruption_and_future_suffix() {
    for case in 0..5 {
        let (mut live, last) = fixture();
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        let length = checkpoint.current_image_bytes(&live, &last, 93).unwrap();
        for size in [length - 1, length + 1] {
            let mut output = vec![0xa5; size];
            assert_eq!(checkpoint.current_image_into(&live, &last, 93, &mut output), Err(C1SleepFault::Image));
            assert!(output.iter().all(|&byte| byte == 0xa5));
        }
        let mut held = None;
        let (cycle, fault) = match case {
            0 => { live.awake_episodes[0].valence = 0.0; (94, C1SleepFault::PrefixValues) },
            1 => { let event = &live.awake_episodes[0].event_type;
                let mut replacement = String::with_capacity(event.capacity());
                replacement.push_str(event);
                assert_eq!(replacement.capacity(), event.capacity());
                assert_ne!(replacement.as_ptr(), event.as_ptr());
                held = Some(std::mem::replace(&mut live.awake_episodes[0].event_type, replacement));
                assert_eq!(snapshot(&live, &last), checkpoint.canonical_bytes());
                (94, C1SleepFault::PrefixOwner) },
            2 => { live.awake_episodes.push_back(episode(95)); (94, C1SleepFault::Suffix) },
            3 => { live.awake_episodes.push_back(episode(94)); live.awake_episodes.push_back(episode(94)); (95, C1SleepFault::Suffix) },
            _ => (96, C1SleepFault::CurrentCycle),
        };
        let before = snapshot(&live, &last); let mut output = vec![0x5a; length + 500];
        assert_eq!(checkpoint.current_image_into(&live, &last, cycle, &mut output), Err(fault));
        assert!(output.iter().all(|&byte| byte == 0x5a)); assert_eq!(snapshot(&live, &last), before);
        drop(held); // Replaced original String allocation stayed live throughout inspection.
    }
}
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
#[test]
fn current_sleep_empty_and_retired93_read_without_rearming_or_owner_replacement() {
    for empty in [false, true] {
        let (mut live, mut last) = fixture(); if empty { live.awake_episodes.clear(); }
        let checkpoint = C1SleepCheckpoint::capture_at_c93(&live, &last, 93, GRANT).unwrap();
        let saved = checkpoint.canonical_bytes().to_vec();
        let mut initial = vec![0; checkpoint.current_image_bytes(&live, &last, 93).unwrap()];
        checkpoint.current_image_into(&live, &last, 93, &mut initial).unwrap(); assert_eq!(initial, saved);
        live.awake_episodes.push_back(episode(94)); live.log.synapses_pruned = 94;
        checkpoint.prepare_restore(&saved).unwrap().bind_to(&mut live, &mut last, 95).unwrap().commit_sleep_only();
        let mut restored = vec![0; checkpoint.current_image_bytes(&live, &last, 93).unwrap()];
        checkpoint.current_image_into(&live, &last, 93, &mut restored).unwrap(); assert_eq!(restored, saved);
        let foreign_last = StateValue::capture(&last).native(); let mut output = vec![0x5a; restored.len()];
        assert_eq!(checkpoint.current_image_into(&live, &foreign_last, 93, &mut output), Err(C1SleepFault::Owner));
        assert!(output.iter().all(|&byte| byte == 0x5a));
        checkpoint.current_image_into(&live, &last, 93, &mut restored).unwrap();
        assert_eq!(restored, saved);
    }
}
