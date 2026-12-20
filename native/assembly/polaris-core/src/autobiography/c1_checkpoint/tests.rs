//! Prepared component fixtures, NOT_RUN. No Organism, native RNG or clock.
//! Oracle reads declared values/storage metadata directly, never production
//! encode/copy/same_organ. Head still depends on the same pinned std premise;
//! layout uses the bound patched ndarray API. This is not independent binary
//! qualification of either implementation.
use super::*;
use ndarray::s;

#[derive(Debug, PartialEq, Eq)]
struct Oracle {
    array_shape: Vec<usize>, array_strides: Vec<isize>,
    array_layout: (usize, usize, usize, usize), array_bits: Vec<u32>,
    stories: Vec<(Vec<u8>, usize)>, story_capacity: usize, story_head: Option<usize>,
    witness: bool, peak: Option<(Vec<u8>, usize)>, peak_reward: u32, max_episodes: usize,
    events: Vec<(usize, Vec<u8>, usize, u32, Vec<u8>, usize)>, event_capacity: usize,
    last_update_cycle: usize, update_interval: usize, ema_alpha: u32, d_model: usize,
}
fn text(value: &String) -> (Vec<u8>, usize) { (value.as_bytes().to_vec(), value.capacity()) }
fn oracle(value: &Autobiography) -> Oracle {
    let a = &value.narrative_embedding;
    let layout = a.c1_storage_layout().unwrap();
    let (first, second) = value.life_story.as_slices();
    let head = if value.life_story.is_empty() {
        if value.life_story.capacity() == 0 || value.c1_empty_story_head_zero { Some(0) } else { None }
    } else {
        Some((first.as_ptr() as usize - second.as_ptr() as usize) / size_of::<String>())
    };
    Oracle {
        array_shape: a.shape().to_vec(), array_strides: a.strides().to_vec(),
        array_layout: (layout.backing_len, layout.capacity, layout.logical_offset, layout.storage_bytes),
        array_bits: a.iter().map(|v| v.to_bits()).collect(),
        stories: value.life_story.iter().map(text).collect(),
        story_capacity: value.life_story.capacity(), story_head: head,
        witness: value.c1_empty_story_head_zero, peak: value.peak_narrative.as_ref().map(text),
        peak_reward: value.peak_reward.to_bits(), max_episodes: value.max_episodes,
        events: value.accumulated_events.iter().map(|e| (e.cycle, e.action.as_bytes().to_vec(),
            e.action.capacity(), e.reward.to_bits(), e.event_type.as_bytes().to_vec(), e.event_type.capacity())).collect(),
        event_capacity: value.accumulated_events.capacity(), last_update_cycle: value.last_update_cycle,
        update_interval: value.update_interval, ema_alpha: value.ema_alpha.to_bits(), d_model: value.d_model,
    }
}
fn spare(value: &str, capacity: usize) -> String {
    let mut out = String::with_capacity(capacity); out.push_str(value); out
}
fn specimen() -> Autobiography {
    let mut values = Vec::with_capacity(12);
    values.extend([f32::from_bits(0x7fc1_2345), -0.0, 0.0]);
    let mut stories = VecDeque::with_capacity(8);
    stories.push_back("discard".into());
    stories.push_back(spare("earlier", 24)); stories.push_back(spare("later", 32));
    stories.pop_front();
    let mut events = Vec::with_capacity(8);
    events.push(Episode { cycle: 91, action: spare("action", 24), reward: -0.0,
        event_type: spare("learn", 24) });
    Autobiography {
        narrative_embedding: Array1::from_vec(values), life_story: stories,
        c1_empty_story_head_zero: false, peak_narrative: Some(spare("peak", 32)),
        peak_reward: f32::from_bits(0x7fc5_4321), max_episodes: 7,
        accumulated_events: events, last_update_cycle: 0, update_interval: 200,
        ema_alpha: -0.0, d_model: 3,
    }
}
fn capture(value: &Autobiography) -> C1AutobiographyCheckpoint {
    C1AutobiographyCheckpoint::capture_at_c93(value, 93, checkpoint_needs(value).unwrap().heap_request).unwrap()
}
fn image(checkpoint: &C1AutobiographyCheckpoint) -> Vec<u8> {
    let mut out = vec![0; checkpoint.image_bytes().unwrap()];
    checkpoint.canonical_bytes(&mut out).unwrap(); out
}
fn restore(checkpoint: &C1AutobiographyCheckpoint, value: &mut Autobiography) {
    let bytes = image(checkpoint);
    checkpoint.prepare_restore(&bytes, checkpoint.heap_request()).unwrap()
        .bind_to(value, 95).unwrap().commit().unwrap();
}

#[test]
fn complete_oracle_round_trip_after_native_record_events_94_95() {
    let mut value = specimen(); let before = oracle(&value);
    let owner = &value as *const Autobiography; let checkpoint = capture(&value);
    value.record_event(94, "task94", 0.25, "learn");
    value.record_event(95, "task95", -0.5, "learn");
    assert_eq!(value.accumulated_events.len(), before.events.len() + 2);
    assert_eq!(value.last_update_cycle, 0); assert_eq!(value.life_story.len(), before.stories.len());
    assert_ne!(oracle(&value), before);
    restore(&checkpoint, &mut value);
    assert_eq!(oracle(&value), before); assert_eq!(&value as *const Autobiography, owner);
}

#[test]
fn every_declared_field_mutation_is_detected_and_restored() {
    for omitted in 0..11 {
        let mut value = specimen(); let before = oracle(&value); let checkpoint = capture(&value);
        match omitted {
            0 => value.narrative_embedding[0] = f32::from_bits(0x7fc1_2346),
            1 => { value.life_story.swap(0, 1); },
            2 => value.c1_empty_story_head_zero = true,
            3 => value.peak_narrative = None,
            4 => value.peak_reward = f32::from_bits(0x7fc5_4322),
            5 => value.max_episodes += 1,
            6 => value.accumulated_events[0].cycle += 1,
            7 => value.last_update_cycle += 1,
            8 => value.update_interval += 1,
            9 => value.ema_alpha = 0.0,
            10 => value.d_model += 1,
            _ => unreachable!(),
        }
        assert_ne!(oracle(&value), before, "field {omitted}");
        assert_eq!(checkpoint.verify_c93(&value, 93), Err(C1AutobiographyFault::Values));
        restore(&checkpoint, &mut value); assert_eq!(oracle(&value), before, "field {omitted}");
    }
}

#[test]
fn each_episode_field_is_observed_without_normalizing_nan_or_signed_zero() {
    for changed in 0..4 {
        let mut value = specimen(); let before = oracle(&value); let checkpoint = capture(&value);
        let event = &mut value.accumulated_events[0];
        match changed {
            0 => event.cycle += 1,
            1 => event.action.push('!'),
            2 => event.reward = 0.0,
            3 => event.event_type.push('!'),
            _ => unreachable!(),
        }
        assert_ne!(oracle(&value), before);
        assert_eq!(checkpoint.verify_c93(&value, 93), Err(C1AutobiographyFault::Values));
        restore(&checkpoint, &mut value); assert_eq!(oracle(&value), before);
    }
    let mut value = specimen(); value.accumulated_events[0].reward = f32::from_bits(0x7fc0_0011);
    let before = oracle(&value); let checkpoint = capture(&value);
    value.accumulated_events[0].reward = f32::from_bits(0x7fc0_0012);
    assert_eq!(checkpoint.verify_c93(&value, 93), Err(C1AutobiographyFault::Values));
    restore(&checkpoint, &mut value); assert_eq!(oracle(&value), before);
}

#[test]
fn repeated_current_saved_frames_are_pure_and_reuse_exact_buffers() {
    let mut value = specimen(); let checkpoint = capture(&value); let saved = image(&checkpoint);
    value.record_event(94, "task", 1.0, "learn"); let before = oracle(&value);
    let array_pointer = value.narrative_embedding.as_ptr();
    let story_pointer = value.life_story.as_slices().1.as_ptr();
    let mut out = vec![0; checkpoint.current_frame_bytes(&value).unwrap()]; let mut identities = [0usize; 1];
    let output_pointer = out.as_ptr();
    let first = checkpoint.current_frame(&value, &mut out, &mut identities).unwrap().0.to_vec();
    assert_eq!(&first[..8], b"C1AUFR01");
    let current_len = u64::from_le_bytes(first[16..24].try_into().unwrap()) as usize;
    let saved_len = u64::from_le_bytes(first[24..32].try_into().unwrap()) as usize;
    assert_eq!(saved_len, saved.len()); assert_eq!(&first[32 + current_len..], saved.as_slice());
    assert_eq!(identities, [&value as *const Autobiography as usize]);
    for _ in 0..3 {
        assert_eq!(checkpoint.current_frame(&value, &mut out, &mut identities).unwrap().0, first.as_slice());
        assert_eq!(oracle(&value), before); assert_eq!(out.as_ptr(), output_pointer);
        assert_eq!(value.narrative_embedding.as_ptr(), array_pointer);
        assert_eq!(value.life_story.as_slices().1.as_ptr(), story_pointer);
    }
}

#[test]
fn bad_image_grant_owner_cycle_and_output_shapes_refuse_without_writes() {
    let mut value = specimen(); let before = oracle(&value); let needs = checkpoint_needs(&value).unwrap();
    assert_eq!(C1AutobiographyCheckpoint::capture_at_c93(&value, 94, needs.heap_request).err(), Some(C1AutobiographyFault::Cycle));
    assert_eq!(C1AutobiographyCheckpoint::capture_at_c93(&value, 93, needs.heap_request - 1).err(), Some(C1AutobiographyFault::Grant));
    let checkpoint = capture(&value); let mut bad = image(&checkpoint); bad[0] ^= 1;
    assert_eq!(checkpoint.prepare_restore(&bad, checkpoint.heap_request()).err(), Some(C1AutobiographyFault::Image));
    let bytes = image(&checkpoint);
    assert_eq!(checkpoint.prepare_restore(&bytes, checkpoint.heap_request() - 1).err(), Some(C1AutobiographyFault::Grant));
    assert_eq!(checkpoint.verify_c93(&value, 94), Err(C1AutobiographyFault::Cycle));
    let mut other = specimen(); let other_before = oracle(&other);
    assert_eq!(checkpoint.current_frame_bytes(&other), Err(C1AutobiographyFault::Owner));
    assert_eq!(checkpoint.prepare_restore(&bytes, checkpoint.heap_request()).unwrap().bind_to(&mut other, 95).err(), Some(C1AutobiographyFault::Owner));
    assert_eq!(oracle(&other), other_before);
    assert_eq!(checkpoint.prepare_restore(&bytes, checkpoint.heap_request()).unwrap().bind_to(&mut value, 94).err(), Some(C1AutobiographyFault::Cycle));
    let mut short = vec![0; checkpoint.current_frame_bytes(&value).unwrap() - 1]; let mut ids = [0; 1];
    assert_eq!(checkpoint.current_frame(&value, &mut short, &mut ids).err(), Some(C1AutobiographyFault::Image));
    let mut out = vec![0; checkpoint.current_frame_bytes(&value).unwrap()]; let mut no_ids = [];
    assert_eq!(checkpoint.current_frame(&value, &mut out, &mut no_ids).err(), Some(C1AutobiographyFault::Image));
    assert_eq!(oracle(&value), before);
}

#[test]
fn full_reverse_array_preserves_layout_bits_capacity_and_head() {
    let mut value = specimen(); value.narrative_embedding = value.narrative_embedding.slice_move(s![..;-1]);
    let before = oracle(&value); assert_eq!(before.array_strides, vec![-1]);
    let checkpoint = capture(&value); value.record_event(95, "task", 0.0, "learn");
    restore(&checkpoint, &mut value); assert_eq!(oracle(&value), before);
}

#[test]
fn hidden_backing_slice_and_unknown_empty_story_refuse_before_live_write() {
    let mut value = specimen(); let checkpoint = capture(&value); let bytes = image(&checkpoint);
    value.narrative_embedding = Array1::from_vec(vec![1.0, 2.0, 3.0]).slice_move(s![1..]);
    let before = oracle(&value);
    assert_eq!(checkpoint_needs(&value).err(), Some(C1AutobiographyFault::UnobservableBacking));
    assert_eq!(checkpoint.prepare_restore(&bytes, checkpoint.heap_request()).unwrap().bind_to(&mut value, 95).err(), Some(C1AutobiographyFault::UnobservableBacking));
    assert_eq!(oracle(&value), before);
    let mut empty = specimen(); empty.life_story = VecDeque::with_capacity(8); empty.c1_empty_story_head_zero = false;
    let before = oracle(&empty);
    assert_eq!(checkpoint_needs(&empty).err(), Some(C1AutobiographyFault::StoryHead(C1StoryHeadFault::UnknownEmptyHead)));
    assert_eq!(oracle(&empty), before);
}

#[test]
fn safe_reserved_empty_array_and_known_empty_story_round_trip() {
    // Same safe constructor as bound ndarray's empty_reserved_storage fixture.
    // No unsupported nonzero empty offset is manufactured or assumed.
    let mut value = specimen(); value.narrative_embedding = Array1::from_vec(Vec::<f32>::with_capacity(19));
    value.life_story = VecDeque::with_capacity(8); value.c1_empty_story_head_zero = true;
    let before = oracle(&value); let checkpoint = capture(&value);
    value.record_event(94, "task", -0.0, "learn"); restore(&checkpoint, &mut value);
    assert_eq!(oracle(&value), before);
}

#[test]
fn wrapped_nonempty_story_restores_head_order_capacity_after_append() {
    let mut value = specimen();
    let mut stories = VecDeque::with_capacity(8); let capacity = stories.capacity();
    for index in 0..capacity { stories.push_back(format!("story-{index}")); }
    for _ in 0..capacity - 2 { stories.pop_front(); }
    stories.push_back("wrapped-a".into()); stories.push_back("wrapped-b".into());
    value.life_story = stories; value.c1_empty_story_head_zero = false;
    assert!(!value.life_story.as_slices().0.is_empty());
    assert!(!value.life_story.as_slices().1.is_empty());
    let before = oracle(&value); assert_eq!(before.story_head, Some(capacity - 2));
    let checkpoint = capture(&value); value.append_inherited_story("new heritage".into());
    assert_ne!(oracle(&value), before);
    restore(&checkpoint, &mut value); assert_eq!(oracle(&value), before);
}

#[test]
fn inherited_fifty_one_and_real_weave_94_restore_entire_declared_state() {
    let mut value = specimen(); value.life_story = VecDeque::with_capacity(64);
    value.c1_empty_story_head_zero = true;
    for index in 0..51 { value.append_inherited_story(format!("heritage-{index}")); }
    value.peak_reward = 1.0; value.update_interval = 94; value.last_update_cycle = 0; value.ema_alpha = 0.1;
    let before = oracle(&value); let checkpoint = capture(&value);
    value.record_event(94, "weave94", 3.0, "learn");
    assert_eq!(value.life_story.len(), 51);
    assert_eq!(value.life_story.front().map(String::as_str), Some("heritage-1"));
    assert_eq!(oracle(&value).story_head, Some((before.story_head.unwrap() + 1) % before.story_capacity));
    assert_eq!(value.last_update_cycle, 94); assert!(value.accumulated_events.is_empty());
    assert_eq!(value.peak_reward.to_bits(), 3.0f32.to_bits());
    assert_ne!(oracle(&value), before);
    restore(&checkpoint, &mut value); assert_eq!(oracle(&value), before);
}
