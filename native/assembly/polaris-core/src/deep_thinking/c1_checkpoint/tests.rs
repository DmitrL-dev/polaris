//! Prepared synthetic value-image fixtures; no organism or native transition.
use super::*;

fn text(value: &str, capacity: usize) -> String {
    let mut result = String::with_capacity(capacity);
    result.push_str(value);
    result
}

fn window(topic: &str) -> ThinkingWindow {
    let mut accumulated_signals = Vec::with_capacity(7);
    accumulated_signals.push(text("signal α", 31));
    accumulated_signals.push(text("", 11));
    ThinkingWindow {
        topic: text(topic, 47), opened_cycle: 72, planned_cycles: 16,
        accumulated_signals, current_cycle: 93, minimum_signals: 2,
        trigger: ThinkingTrigger::NoveltyChallenge,
    }
}

fn manager() -> DeepThinkingManager {
    let mut active_windows = HashMap::new();
    active_windows.insert(text("key α", 63), window("different topic"));
    let mut history = VecDeque::with_capacity(64);
    history.push_back(window("resolved"));
    DeepThinkingManager {
        active_windows, history, max_history: 64,
        total_windows_opened: 9, total_windows_resolved: 8,
        c1_active_origin: crate::deep_thinking::c1_active::C1ActiveOrigin::Unproven,
    }
}

fn image(value: &DeepThinkingManager) -> C1DeepThinkingValueImage {
    C1DeepThinkingValueImage::capture(value, 1_000_000).unwrap()
}

#[test]
fn successful_image_keeps_explicit_unresolved_state_flags() {
    let value = manager();
    let before = image(&value);
    assert_eq!(&before.canonical_bytes()[..8], b"C1DTV002");
    assert_eq!(before.canonical_bytes()[8], 3);
    assert_eq!(before.unresolved_state_flags(), 3);
    assert_eq!(before.canonical_bytes(), image(&value).canonical_bytes());
    assert_eq!(value.active_windows.keys().next().unwrap(), "key α");
    assert_eq!(value.active_windows.values().next().unwrap().topic, "different topic");
}

#[test]
fn all_twelve_declared_fields_contribute_without_normalization() {
    let mutations: [(&str, fn(&mut DeepThinkingManager)); 12] = [
        ("active_windows", |m| { m.active_windows.remove("key α"); }),
        ("history", |m| { m.history.pop_front(); }),
        ("max_history", |m| m.max_history = 0),
        ("total_windows_opened", |m| m.total_windows_opened = u64::MAX),
        ("total_windows_resolved", |m| m.total_windows_resolved += 1),
        ("topic", |m| m.history[0].topic.push('!')),
        ("opened_cycle", |m| m.history[0].opened_cycle = usize::MAX),
        ("planned_cycles", |m| m.history[0].planned_cycles = 0),
        ("accumulated_signals", |m| m.history[0].accumulated_signals.swap(0, 1)),
        ("current_cycle", |m| m.history[0].current_cycle += 1),
        ("minimum_signals", |m| m.history[0].minimum_signals = usize::MAX),
        ("trigger", |m| m.history[0].trigger = ThinkingTrigger::LawConflict),
    ];
    for (label, mutate) in mutations {
        let mut value = manager();
        let before = image(&value);
        mutate(&mut value);
        assert_ne!(before.canonical_bytes(), image(&value).canonical_bytes(), "{}", label);
    }
}

#[test]
fn all_named_trigger_variants_have_distinct_images() {
    let mut value = manager();
    let mut images = Vec::new();
    for trigger in [ThinkingTrigger::NoveltyChallenge, ThinkingTrigger::LawConflict,
                    ThinkingTrigger::AmbiguousOrder, ThinkingTrigger::AestheticPuzzle,
                    ThinkingTrigger::SelfModProposal] {
        value.history[0].trigger = trigger;
        let current = image(&value);
        assert!(images.iter().all(|prior: &C1DeepThinkingValueImage|
            prior.canonical_bytes() != current.canonical_bytes()));
        images.push(current);
    }
}

#[test]
fn derived_clone_is_not_a_metadata_exact_restore() {
    let original = manager();
    let copy = original.clone();
    assert_eq!(original.active_windows.keys().collect::<Vec<_>>(), copy.active_windows.keys().collect::<Vec<_>>());
    assert_eq!(original.history[0].topic, copy.history[0].topic);
    assert_eq!(original.history[0].accumulated_signals, copy.history[0].accumulated_signals);
    assert_eq!(original.history.len(), copy.history.len());
    // Pinned Clone allocates its deque by len; this is an intended negative
    // control. Failure of the expectation invalidates the source correspondence.
    assert_ne!(original.history.capacity(), copy.history.capacity());
    assert_ne!(image(&original).canonical_bytes(), image(&copy).canonical_bytes());
}

#[test]
fn nested_reserved_capacities_and_empty_strings_are_observed() {
    let mut value = manager();
    let before = image(&value);
    let signal = &mut value.history[0].accumulated_signals[1];
    let capacity = signal.capacity();
    signal.reserve_exact(capacity + 1);
    assert!(signal.is_empty());
    assert!(signal.capacity() > capacity);
    assert_ne!(before.canonical_bytes(), image(&value).canonical_bytes());
    let before = image(&value);
    let signals = &mut value.history[0].accumulated_signals;
    let capacity = signals.capacity();
    signals.reserve_exact(capacity + 1);
    assert!(signals.capacity() > capacity);
    assert_ne!(before.canonical_bytes(), image(&value).canonical_bytes());
}

#[test]
fn wrapped_history_exposes_split_and_preserves_chronological_order() {
    let mut value = manager();
    let mut history = VecDeque::with_capacity(8);
    let capacity = history.capacity();
    for _ in 0..capacity { history.push_back(window("same")); }
    value.history = history;
    let before = image(&value);
    let first = value.history.pop_front().unwrap();
    value.history.push_back(first);
    let (first, second) = value.history.as_slices();
    assert!(!first.is_empty() && !second.is_empty());
    assert_eq!(first.len() + second.len(), capacity);
    assert!(value.history.iter().all(|window| window.topic == "same"));
    assert_ne!(before.canonical_bytes(), image(&value).canonical_bytes());
}

#[test]
fn equal_public_image_does_not_prove_the_exact_deque_head() {
    let mut value = manager();
    let mut first = VecDeque::with_capacity(8);
    first.push_back(window("one"));
    first.push_back(window("two"));
    value.history = first;
    let before = image(&value);
    let mut shifted = VecDeque::with_capacity(value.history.capacity());
    shifted.push_back(window("discard"));
    shifted.push_back(window("one"));
    shifted.push_back(window("two"));
    shifted.pop_front();
    assert_eq!(shifted.capacity(), value.history.capacity());
    assert_eq!(shifted.as_slices().0.len(), 2);
    assert_eq!(shifted.as_slices().1.len(), 0);
    // In the pinned source, the successful pop advances head. Both public
    // splits are still (2, 0); the mandatory flag records this unobserved gap.
    value.history = shifted;
    assert_eq!(before.canonical_bytes(), image(&value).canonical_bytes());
    assert_eq!(before.unresolved_state_flags(), 3);
}

#[test]
fn output_budget_and_immutable_ownership_are_enforced() {
    let mut value = manager();
    assert_eq!(C1DeepThinkingValueImage::capture(&value, 0).err(), Some(Error::Budget));
    assert_eq!(C1DeepThinkingValueImage::capture(&value, 200_000_001).err(), Some(Error::Budget));
    let snapshot = image(&value);
    let saved = snapshot.canonical_bytes().to_vec();
    assert!(snapshot.allocated_heap_bytes() >= saved.len());
    assert!(snapshot.allocated_heap_bytes() <= 1_000_000);
    assert_eq!(C1DeepThinkingValueImage::capture(&value, saved.len()-1).err(), Some(Error::Budget));
    value.active_windows.clear();
    value.history.clear();
    assert_eq!(snapshot.canonical_bytes(), saved);
}

// Current value-image definitions NOT_RUN. HashMap fixture setup may seed a hasher.
fn current_thinking_offset(wire: &[u8], name: &str) -> usize {
    let mut marker = vec![113]; marker.extend_from_slice(&(name.len() as u16).to_le_bytes());
    marker.extend_from_slice(name.as_bytes());
    wire.windows(marker.len()).position(|part| part == marker.as_slice()).unwrap() + marker.len()
}
#[test]
fn current_thinking_streams_live_counter_and_preserves_unresolved_flags() {
    let mut live = manager(); let baseline = image(&live); let saved = baseline.canonical_bytes().to_vec();
    live.total_windows_resolved = 95; live.history[0].current_cycle = 95;
    let mut output = vec![0xaa; C1DeepThinkingValueImage::current_image_bytes(&live).unwrap()];
    for _ in 0..2 {
        C1DeepThinkingValueImage::current_image_into(&live, &mut output).unwrap();
        assert_eq!(&output[..8], b"C1DTV002"); assert_eq!(output[8], 3);
        let offset = current_thinking_offset(&output, "total_windows_resolved");
        assert_eq!(output[offset], 3); assert_eq!(&output[offset + 1..offset + 9], &95u64.to_le_bytes());
        assert_ne!(output, saved); assert_eq!(baseline.canonical_bytes(), saved.as_slice());
        assert_eq!(live.total_windows_resolved, 95);
    }
}
#[test]
fn current_thinking_requires_exact_current_size_without_copying_old_image() {
    let mut live = manager(); let baseline = image(&live); live.history.clear(); live.active_windows.clear();
    let length = C1DeepThinkingValueImage::current_image_bytes(&live).unwrap();
    assert_ne!(length, baseline.canonical_bytes().len());
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(C1DeepThinkingValueImage::current_image_into(&live, &mut output), Err(Error::LengthMismatch));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let mut output = vec![0; length]; C1DeepThinkingValueImage::current_image_into(&live, &mut output).unwrap();
    assert_eq!(output[8], 3); assert!(live.history.is_empty() && live.active_windows.is_empty());
}
