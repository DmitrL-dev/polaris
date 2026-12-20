//! Prepared synthetic definitions only; no organism, runner, or native execution.
use super::*;

const GRANT: usize = 131_072;

fn episode(cycle: usize, kind: &str, input: Option<Vec<f32>>) -> ReplayEpisode {
    let mut event_type = String::with_capacity(24);
    event_type.push_str(kind);
    ReplayEpisode { cycle, h_hash: 0x0102030405060708, event_type,
        valence: f32::from_bits(0x80000000), input_snapshot: input }
}

fn fixture() -> (SleepCycle, Option<LifecycleState>) {
    let mut queue = VecDeque::with_capacity(8);
    queue.push_back(episode(80, "a", Some(vec![f32::from_bits(0x7fc12345)])));
    queue.push_back(episode(81, "b", None));
    let log = SleepWorkLog { synapses_pruned: 1, eligibility_resets: 2,
        sigma_clears: 3, ripples_replayed: 4,
        downscale_total: f32::from_bits(0x7fa54321),
        sleep_start_cycle: 90, sleep_end_cycle: 92 };
    (SleepCycle { log, awake_episodes: queue,
        c1_owner: super::super::super::C1SleepOwner::new() },
        Some(LifecycleState::Dreaming))
}

fn checkpoint(live: &SleepCycle, last: &Option<LifecycleState>) -> C1SleepCheckpoint {
    C1SleepCheckpoint::capture_at_c93(live, last, 93, GRANT).unwrap()
}

fn frame<'a>(saved: &C1SleepCheckpoint, live: &SleepCycle,
    last: &Option<LifecycleState>, cycle: usize,
    output: &'a mut [u8], identities: &'a mut [usize]) -> C1SleepControlFrame<'a> {
    saved.current_control_frame(live, last, cycle, output, identities).unwrap()
}

fn word(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[derive(Debug, PartialEq, Eq)]
struct DeclaredSnapshot {
    native_wire: Vec<u8>,
    native_owner: (usize, usize, usize),
    native_slots: (usize, usize, usize),
    queue: (usize, usize, usize, Option<usize>),
    episodes: Vec<(usize, usize, usize, usize, Option<(usize, usize, usize)>)>,
    saved_anchor: (usize, usize, usize),
    saved_slots: [usize; 4],
    saved_first: Option<usize>,
    saved_shape: (usize, usize),
    saved_log: ([usize; 6], u32),
    saved_last: u8,
    saved_wire: (Vec<u8>, usize, usize),
    saved_witnesses: (Vec<(usize, Option<usize>)>, usize, usize),
    saved_heap: usize,
}

fn declared_snapshot(saved: &C1SleepCheckpoint, live: &SleepCycle,
    last: &Option<LifecycleState>) -> DeclaredSnapshot
{
    let mut count = Count { total: 0, limit: GRANT };
    emit_image(live, last, &mut count).unwrap();
    let mut native_wire = Vec::with_capacity(count.total);
    emit_image(live, last, &mut Fill { target: &mut native_wire, limit: count.total }).unwrap();
    let episodes = live.awake_episodes.iter().map(|ep| (
        ep as *const ReplayEpisode as usize,
        ep.event_type.as_ptr() as usize,
        ep.event_type.len(), ep.event_type.capacity(),
        ep.input_snapshot.as_ref().map(|input| (
            input.as_ptr() as usize, input.len(), input.capacity())),
    )).collect();
    DeclaredSnapshot {
        native_wire,
        native_owner: (Arc::as_ptr(&live.c1_owner.0) as usize,
            Arc::strong_count(&live.c1_owner.0), Arc::weak_count(&live.c1_owner.0)),
        native_slots: (live as *const SleepCycle as usize,
            last as *const Option<LifecycleState> as usize,
            allocation(&live.awake_episodes) as usize),
        queue: (&live.awake_episodes as *const VecDeque<ReplayEpisode> as usize,
            live.awake_episodes.len(), live.awake_episodes.capacity(),
            live.awake_episodes.front().map(|ep| ep as *const ReplayEpisode as usize)),
        episodes,
        saved_anchor: (Arc::as_ptr(&saved.anchor) as usize,
            Arc::strong_count(&saved.anchor), Arc::weak_count(&saved.anchor)),
        saved_slots: [saved.owner as usize, saved.last_slot as usize,
            saved.queue_slot as usize, saved.allocation as usize],
        saved_first: saved.first.map(|ptr| ptr as usize),
        saved_shape: (saved.capacity, saved.initial_len),
        saved_log: (saved.log.counts, saved.log.downscale),
        saved_last: state_tag(saved.last),
        saved_wire: (saved.wire.clone(), saved.wire.capacity(), saved.wire.as_ptr() as usize),
        saved_witnesses: (saved.prefix_owners.iter().map(|owner|
            (owner.event as usize, owner.input.map(|ptr| ptr as usize))).collect(),
            saved.prefix_owners.capacity(), saved.prefix_owners.as_ptr() as usize),
        saved_heap: saved.heap_bytes,
    }
}

fn reject_preserving(saved: &C1SleepCheckpoint, live: &SleepCycle,
    last: &Option<LifecycleState>, sizes: C1SleepControlSizes,
    expected: C1SleepFault)
{
    // Snapshot the injected fixture itself: comparison with pre-injection state
    // would conflate the test setup with a rejected observer mutation.
    let before = declared_snapshot(saved, live, last);
    let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
    assert_eq!(saved.current_control_frame(live, last, 93, &mut out, &mut ids).err(),
        Some(C1SleepControlError::Sleep(expected)));
    assert_eq!(declared_snapshot(saved, live, last), before);
    assert!(out.iter().all(|byte| *byte == 0xa5));
    assert!(ids.iter().all(|word| *word == 0x55));
}

#[test]
fn c93_two_prefix_episodes_have_independent_header_typed_values_and_identities() {
    let (live, last) = fixture();
    let saved = checkpoint(&live, &last);
    let sizes = saved.current_control_sizes(&live, &last, 93).unwrap();
    let mut output = vec![0u8; sizes.bytes];
    let mut identities = vec![0usize; sizes.identity_words];
    let got = frame(&saved, &live, &last, 93, &mut output, &mut identities);
    assert_eq!(&got.bytes[..8], b"C1SLC001");
    let expected = [7, 93, saved.wire.len() as u64, saved.wire.capacity() as u64,
        2, saved.prefix_owners.capacity() as u64, saved.heap_bytes as u64,
        saved.heap_bytes as u64, live.awake_episodes.capacity() as u64, 2, 1,
        2, 0, 2, 0, 2, live.awake_episodes.capacity() as u64, 1, 110, 4, 22];
    for (i, value) in expected.into_iter().enumerate() {
        assert_eq!(word(got.bytes, 8 + i * 8), value);
    }
    assert_eq!(got.typed_prefix, &saved.wire[..110]);
    assert_eq!(got.saved_wire, saved.canonical_bytes());
    assert_eq!(got.witness_presence, &[1, 1, 0, 0]);
    assert_eq!(&got.typed_prefix[..8], b"C1SLP002");
    assert_eq!(word(got.typed_prefix, 40), 2);
    assert_eq!(got.typed_prefix[56], 2); // saved Dreaming
    assert_eq!(got.typed_prefix[57], 1); // pointer identity scheme
    for (offset, value) in [(58, 1), (66, 2), (74, 3), (82, 4), (94, 90), (102, 92)] {
        assert_eq!(word(got.typed_prefix, offset), value);
    }
    assert_eq!(&got.typed_prefix[90..94], &0x7fa54321u32.to_le_bytes());
    assert_eq!(got.identities[0], Arc::as_ptr(&saved.anchor) as usize);
    assert_eq!(got.identities[1], Arc::as_ptr(&live.c1_owner.0) as usize);
    assert_eq!(got.identities[2], saved.owner as usize);
    assert_eq!(got.identities[3], &live as *const SleepCycle as usize);
    assert_eq!(got.identities[4], saved.last_slot as usize);
    assert_eq!(got.identities[5], &last as *const Option<LifecycleState> as usize);
    assert_eq!(got.identities[6], saved.queue_slot as usize);
    assert_eq!(got.identities[7], &live.awake_episodes as *const VecDeque<ReplayEpisode> as usize);
    assert_eq!(got.identities[8], saved.allocation as usize);
    assert_eq!(got.identities[9], allocation(&live.awake_episodes) as usize);
    assert_eq!(got.identities[10], saved.first.unwrap() as usize);
    assert_eq!(got.identities[11], live.awake_episodes.front().unwrap() as *const ReplayEpisode as usize);
    assert_eq!(got.identities[12], saved.wire.as_ptr() as usize);
    assert_eq!(got.identities[13], saved.prefix_owners.as_ptr() as usize);
    for index in 0..2 {
        let ep = &live.awake_episodes[index];
        let owner = saved.prefix_owners[index];
        let base = 14 + 4 * index;
        assert_eq!(got.identities[base], owner.event as usize);
        assert_eq!(got.identities[base + 1], owner.input.map_or(0, |p| p as usize));
        assert_eq!(got.identities[base + 2], ep.event_type.as_ptr() as usize);
        assert_eq!(got.identities[base + 3], ep.input_snapshot.as_ref().map_or(0, |v| v.as_ptr() as usize));
    }
}

#[test]
fn legal_suffix_and_native_value_drift_preserve_saved_lanes_and_repeatability() {
    let (mut live, mut last) = fixture();
    let saved = checkpoint(&live, &last);
    let baseline_wire = saved.wire.clone();
    for cycle in 93..=95 {
        if cycle > 93 {
            live.record_episode(episode(cycle, "later", Some(Vec::new())));
            live.log.synapses_pruned += 1;
            last = Some(LifecycleState::Awake);
        }
        // A fresh baseline is taken after this boundary's lawful native writes.
        // The two observations must not mutate any declared native or saved data.
        let before = declared_snapshot(&saved, &live, &last);
        let sizes = saved.current_control_sizes(&live, &last, cycle).unwrap();
        let (mut a, mut b) = (vec![0; sizes.bytes], vec![0; sizes.bytes]);
        let (mut ai, mut bi) = (vec![0; sizes.identity_words], vec![0; sizes.identity_words]);
        let first = frame(&saved, &live, &last, cycle, &mut a, &mut ai);
        assert_eq!(first.saved_wire, baseline_wire);
        assert_eq!(first.typed_prefix, &baseline_wire[..110]);
        assert_eq!(word(first.bytes, 128), live.awake_episodes.len() as u64);
        frame(&saved, &live, &last, cycle, &mut b, &mut bi);
        assert_eq!(a, b);
        assert_eq!(ai, bi);
        assert_eq!(declared_snapshot(&saved, &live, &last), before);
        assert_eq!(saved.log.counts[0], 1);
        assert_eq!(saved.last.tag(), 2);
    }
}

#[test]
fn each_saved_typed_or_wire_prefix_corruption_fails_before_output_write() {
    let (mut live, last) = fixture();
    let mut saved = checkpoint(&live, &last);
    live.record_episode(episode(94, "suffix", None));
    let sizes = saved.current_control_sizes(&live, &last, 94).unwrap();
    let original_log = saved.log;
    let original_last = saved.last;
    let original_wire = saved.wire.clone();
    for index in 0..6 {
        saved.log.counts[index] ^= 1;
        let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
        assert!(matches!(saved.current_control_frame(&live, &last, 94, &mut out, &mut ids),
            Err(C1SleepControlError::SavedMismatch)));
        assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
        saved.log = original_log;
    }
    saved.log.downscale ^= 1;
    let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
    assert!(matches!(saved.current_control_frame(&live, &last, 94, &mut out, &mut ids),
        Err(C1SleepControlError::SavedMismatch)));
    assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    saved.log = original_log;
    saved.last = StateValue::Awake;
    let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
    assert!(matches!(saved.current_control_frame(&live, &last, 94, &mut out, &mut ids),
        Err(C1SleepControlError::SavedMismatch)));
    assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    saved.last = original_last;
    for index in 0..EPISODES_OFFSET {
        saved.wire[index] ^= 1;
        let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
        assert!(matches!(saved.current_control_frame(&live, &last, 94, &mut out, &mut ids),
            Err(C1SleepControlError::SavedMismatch)));
        assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
        saved.wire[index] = original_wire[index];
    }
    assert_eq!(saved.canonical_bytes(), original_wire);
}

#[test]
fn original_owner_slot_alias_prefix_and_first_guards_keep_existing_faults() {
    let (live, last) = fixture();
    let mut saved = checkpoint(&live, &last);
    let sizes = saved.current_control_sizes(&live, &last, 93).unwrap();
    let original_owner = saved.owner;
    saved.owner = std::ptr::null();
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::Owner);
    saved.owner = original_owner;
    let original_queue_slot = saved.queue_slot;
    saved.queue_slot = std::ptr::null();
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::Owner);
    saved.queue_slot = original_queue_slot;
    let alternate_last = Some(LifecycleState::Dreaming);
    reject_preserving(&saved, &live, &alternate_last, sizes, C1SleepFault::Owner);
    let alias = Arc::clone(&live.c1_owner.0);
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::Identity);
    drop(alias);
    let weak = Arc::downgrade(&live.c1_owner.0);
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::Identity);
    drop(weak);
    let original_first = saved.first;
    saved.first = None;
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::PrefixOwner);
    saved.first = original_first;
    let original_event = saved.prefix_owners[0].event;
    saved.prefix_owners[0].event = std::ptr::null();
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::PrefixOwner);
    saved.prefix_owners[0].event = original_event;
    let original_input = saved.prefix_owners[0].input;
    saved.prefix_owners[0].input = None;
    reject_preserving(&saved, &live, &last, sizes, C1SleepFault::PrefixOwner);
    saved.prefix_owners[0].input = original_input;
    assert_eq!(saved.current_control_sizes(&live, &last, 93).unwrap(), sizes);
}

#[test]
fn exact_output_lengths_and_cycle_range_precede_all_writes() {
    let (live, last) = fixture();
    let saved = checkpoint(&live, &last);
    let sizes = saved.current_control_sizes(&live, &last, 93).unwrap();
    for wrong in [sizes.bytes - 1, sizes.bytes + 1] {
        let (mut out, mut ids) = (vec![0xa5; wrong], vec![0x55; sizes.identity_words]);
        assert!(matches!(saved.current_control_frame(&live, &last, 93, &mut out, &mut ids),
            Err(C1SleepControlError::LengthMismatch)));
        assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    }
    for wrong in [sizes.identity_words - 1, sizes.identity_words + 1] {
        let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; wrong]);
        assert!(matches!(saved.current_control_frame(&live, &last, 93, &mut out, &mut ids),
            Err(C1SleepControlError::LengthMismatch)));
        assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    }
    for wrong in [92, 96] {
        let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
        assert!(matches!(saved.current_control_frame(&live, &last, wrong, &mut out, &mut ids),
            Err(C1SleepControlError::Sleep(C1SleepFault::CurrentCycle))));
        assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    }
}

#[test]
fn empty_wrapped_and_some_empty_input_keep_presence_and_pointer_lanes() {
    let (mut empty, last) = fixture();
    empty.awake_episodes.clear();
    let empty_saved = checkpoint(&empty, &last);
    let sizes = empty_saved.current_control_sizes(&empty, &last, 93).unwrap();
    let (mut out, mut ids) = (vec![0; sizes.bytes], vec![0; sizes.identity_words]);
    let got = frame(&empty_saved, &empty, &last, 93, &mut out, &mut ids);
    assert!(got.witness_presence.is_empty());
    assert_eq!(got.identities[10], 0);
    assert_eq!(got.identities[11], 0);
    assert_eq!(got.identities[8], got.identities[9]);

    let (mut wrapped, last) = fixture();
    let capacity = wrapped.awake_episodes.capacity();
    wrapped.awake_episodes.clear();
    for i in 0..capacity {
        wrapped.awake_episodes.push_back(episode(70 + i, "old", None));
    }
    for _ in 0..capacity - 2 { wrapped.awake_episodes.pop_front(); }
    wrapped.awake_episodes.push_back(episode(90, "empty", Some(Vec::new())));
    let wrapped_saved = checkpoint(&wrapped, &last);
    let sizes = wrapped_saved.current_control_sizes(&wrapped, &last, 93).unwrap();
    let (mut out, mut ids) = (vec![0; sizes.bytes], vec![0; sizes.identity_words]);
    let got = frame(&wrapped_saved, &wrapped, &last, 93, &mut out, &mut ids);
    assert_eq!(got.witness_presence, &[0, 0, 0, 0, 1, 1]);
    assert_eq!(got.identities[14 + 4 * 2 + 1], wrapped.awake_episodes[2]
        .input_snapshot.as_ref().unwrap().as_ptr() as usize);
    // The private ring head is not exported by the frame.
}

#[test]
fn checked_layout_exact_limit_one_over_and_overflow_need_no_large_buffer() {
    let base = HEADER_BYTES + EPISODES_OFFSET + FIXED_IDENTITIES * std::mem::size_of::<usize>();
    let exact_wire = OUTPUT_LIMIT - base;
    assert_eq!(layout(exact_wire, 0).unwrap().bytes, HEADER_BYTES + EPISODES_OFFSET + exact_wire);
    assert_eq!(layout(exact_wire + 1, 0), Err(C1SleepControlError::Budget));
    assert_eq!(layout(usize::MAX, 0), Err(C1SleepControlError::Overflow));
    assert_eq!(layout(1, usize::MAX), Err(C1SleepControlError::Overflow));
}

#[test]
fn stored_heap_and_truncated_wire_fail_preflight_without_changing_legacy_getter() {
    let (live, last) = fixture();
    let mut saved = checkpoint(&live, &last);
    let sizes = saved.current_control_sizes(&live, &last, 93).unwrap();
    let original_wire = saved.canonical_bytes().to_vec();
    saved.heap_bytes += 1;
    let (mut out, mut ids) = (vec![0xa5; sizes.bytes], vec![0x55; sizes.identity_words]);
    assert!(matches!(saved.current_control_frame(&live, &last, 93, &mut out, &mut ids),
        Err(C1SleepControlError::MetadataMismatch)));
    assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    saved.heap_bytes -= 1;
    saved.wire.truncate(EPISODES_OFFSET - 1);
    assert!(matches!(saved.current_control_frame(&live, &last, 93, &mut out, &mut ids),
        Err(C1SleepControlError::Sleep(C1SleepFault::Image))));
    assert!(out.iter().all(|b| *b == 0xa5) && ids.iter().all(|w| *w == 0x55));
    assert_eq!(saved.canonical_bytes(), &original_wire[..EPISODES_OFFSET - 1]);
}
