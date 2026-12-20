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
    (SleepCycle { log, awake_episodes: queue }, Some(LifecycleState::Dreaming))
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
    assert_eq!(&image[..8], b"C1SLP001");
    for (offset, value) in [(8, 64u64), (16, 2), (24, 7), (32, 5), (40, 2),
        (48, live.awake_episodes.capacity() as u64), (57, 1), (65, 2), (73, 3), (81, 4),
        (93, 90), (101, 92), (109, 80), (117, 0x0102030405060708), (125, 6),
        (133, live.awake_episodes[0].event_type.capacity() as u64), (152, 4)] {
        assert_eq!(&image[offset..offset + 8], &value.to_le_bytes());
    }
    assert_eq!(image[56], 2);
    assert_eq!(&image[89..93], &0x7fa54321u32.to_le_bytes());
    assert_eq!(&image[141..147], b"eureka");
    assert_eq!(&image[147..151], &0xffc23456u32.to_le_bytes());
    assert_eq!(image[151], 1);
    for (offset, bits) in [(168, 0x80000000u32), (172, 0x7fc12345), (176, 1), (180, 0xff800000)] {
        assert_eq!(&image[offset..offset + 4], &bits.to_le_bytes());
    }
    assert_eq!(image.len(), 224);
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
