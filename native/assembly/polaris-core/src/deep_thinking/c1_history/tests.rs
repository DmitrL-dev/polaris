//! Prepared synthetic fixtures only. They do not run an Organism or prove a C1 replay.
use super::*;
use crate::deep_thinking::c1_checkpoint::C1DeepThinkingValueImage;
use crate::deep_thinking::ThinkingTrigger;
use std::collections::{HashMap, VecDeque};

const INLINE_GRANT: usize = 1_000_000;
const IMAGE_LIMIT: usize = 1_000_000;

fn window(topic: &str) -> ThinkingWindow {
    let mut owned_topic = String::with_capacity(topic.len() + 17);
    owned_topic.push_str(topic);
    let mut signal = String::with_capacity(31);
    signal.push_str("signal");
    let mut accumulated_signals = Vec::with_capacity(3);
    accumulated_signals.push(signal);
    ThinkingWindow {
        topic: owned_topic,
        opened_cycle: 7,
        planned_cycles: 16,
        accumulated_signals,
        current_cycle: 8,
        minimum_signals: 2,
        trigger: ThinkingTrigger::NoveltyChallenge,
    }
}

fn manager(history: VecDeque<ThinkingWindow>, max_history: usize) -> DeepThinkingManager {
    DeepThinkingManager {
        active_windows: HashMap::new(),
        history,
        max_history,
        total_windows_opened: 0,
        total_windows_resolved: 0,
        c1_active_origin: crate::deep_thinking::c1_active::C1ActiveOrigin::Unproven,
    }
}

fn image(memory: &DeepThinkingManager) -> C1DeepThinkingValueImage {
    C1DeepThinkingValueImage::capture(memory, IMAGE_LIMIT).unwrap()
}

fn roundtrip(log: &mut C1HistoryUndo, memory: &mut DeepThinkingManager) {
    log.seal_at_c95(memory, 95).unwrap();
    log.prepare_rewind(memory).unwrap().commit_history_only();
}

fn payload_identity(win: &ThinkingWindow) -> (*const u8, usize, *const String, usize, *const u8, usize) {
    let signal = &win.accumulated_signals[0];
    (
        win.topic.as_ptr(),
        win.topic.capacity(),
        win.accumulated_signals.as_ptr(),
        win.accumulated_signals.capacity(),
        signal.as_ptr(),
        signal.capacity(),
    )
}

#[test]
fn full_wrapped_twenty_closes_restore_owned_payloads() {
    let mut history = VecDeque::with_capacity(4);
    let physical_capacity = history.capacity();
    for i in 0..physical_capacity { history.push_back(window(&format!("old{i}"))); }
    let rotated = history.pop_front().unwrap();
    history.push_back(rotated);
    assert!(!history.as_slices().0.is_empty());
    assert!(!history.as_slices().1.is_empty());
    let mut memory = manager(history, physical_capacity);
    let original = image(&memory);
    assert_eq!(original.unresolved_state_flags(), 3);
    let allocation = buffer_identity(&memory.history);
    let capacity = memory.history.capacity();
    let original_payloads: Vec<_> = memory.history.iter().map(payload_identity).collect();
    let mut log = C1HistoryUndo::capture_at_c93(&memory, 93, INLINE_GRANT, 100_000).unwrap();
    for i in 0..20 {
        let cycle = if i < 10 { 94 } else { 95 };
        log.append_closed(&mut memory, cycle, &window(&format!("new{i}"))).unwrap();
    }
    assert!(log.retained_heap_bytes() > 0);
    roundtrip(&mut log, &mut memory);
    assert_eq!(memory.history.capacity(), capacity);
    assert_eq!(buffer_identity(&memory.history), allocation);
    assert_eq!(memory.history.iter().map(payload_identity).collect::<Vec<_>>(), original_payloads);
    assert_eq!(image(&memory).canonical_bytes(), original.canonical_bytes());
}

#[test]
fn shifted_empty_head_max_zero_roundtrip_and_safe_slot_probe() {
    let mut history = VecDeque::with_capacity(4);
    history.push_back(window("discard"));
    drop(history.pop_front());
    let mut memory = manager(history, 0);
    let original = image(&memory);
    let allocation = buffer_identity(&memory.history);
    let capacity = memory.history.capacity();
    memory.history.push_back(window("probe-before"));
    let before_slot = memory.history.as_slices().0.as_ptr();
    drop(memory.history.pop_back());
    let mut log = C1HistoryUndo::capture_at_c93(&memory, 93, INLINE_GRANT, 0).unwrap();
    log.append_closed(&mut memory, 94, &window("new")).unwrap();
    roundtrip(&mut log, &mut memory);
    assert!(memory.history.is_empty());
    assert_eq!(memory.history.capacity(), capacity);
    assert_eq!(buffer_identity(&memory.history), allocation);
    memory.history.push_back(window("probe-after"));
    let after_slot = memory.history.as_slices().0.as_ptr();
    drop(memory.history.pop_back());
    assert_eq!(before_slot, after_slot);
    assert_eq!(image(&memory).canonical_bytes(), original.canonical_bytes());
}

#[test]
fn nonfull_and_no_events_roundtrip() {
    for with_event in [false, true] {
        let mut history = VecDeque::with_capacity(5);
        history.push_back(window("initial"));
        let mut memory = manager(history, 3);
        let original = image(&memory);
        let mut log = C1HistoryUndo::capture_at_c93(&memory, 93, INLINE_GRANT, 0).unwrap();
        if with_event { log.append_closed(&mut memory, 94, &window("later")).unwrap(); }
        roundtrip(&mut log, &mut memory);
        assert_eq!(image(&memory).canonical_bytes(), original.canonical_bytes());
    }
}

#[test]
fn insufficient_retained_heap_rejects_before_mutation_and_sticks() {
    let mut history = VecDeque::with_capacity(2);
    history.push_back(window("first"));
    history.push_back(window("second"));
    let mut memory = manager(history, 2);
    let original = image(&memory);
    let mut log = C1HistoryUndo::capture_at_c93(&memory, 93, INLINE_GRANT, 0).unwrap();
    assert_eq!(log.append_closed(&mut memory, 94, &window("new")), Err(C1HistoryFault::RetainedHeap));
    assert_eq!(image(&memory).canonical_bytes(), original.canonical_bytes());
    assert_eq!(log.seal_at_c95(&memory, 95), Err(C1HistoryFault::RetainedHeap));
}

#[test]
fn wrong_owner_is_rejected_even_with_matching_shape() {
    let mut a_history = VecDeque::with_capacity(2);
    a_history.push_back(window("same"));
    let mut b_history = VecDeque::with_capacity(2);
    b_history.push_back(window("same"));
    let a = manager(a_history, 2);
    let mut b = manager(b_history, 2);
    let original = image(&b);
    let mut log = C1HistoryUndo::capture_at_c93(&a, 93, INLINE_GRANT, 0).unwrap();
    assert_eq!(log.append_closed(&mut b, 94, &window("new")), Err(C1HistoryFault::Origin));
    assert_eq!(log.seal_at_c95(&a, 95), Err(C1HistoryFault::Origin));
    assert_eq!(image(&b).canonical_bytes(), original.canonical_bytes());
}

#[test]
fn zero_capacity_and_excess_max_history_are_rejected_unchanged() {
    let empty = manager(VecDeque::new(), 0);
    assert!(matches!(C1HistoryUndo::capture_at_c93(&empty, 93, INLINE_GRANT, 0), Err(C1HistoryFault::Capacity)));
    assert_eq!(empty.history.capacity(), 0);
    assert_eq!(empty.max_history, 0);
    let oversized_history = VecDeque::with_capacity(1);
    let oversized_max = oversized_history.capacity().checked_add(1).unwrap();
    let oversized = manager(oversized_history, oversized_max);
    assert!(matches!(C1HistoryUndo::capture_at_c93(&oversized, 93, INLINE_GRANT, 0), Err(C1HistoryFault::Capacity)));
    assert_eq!(oversized.max_history, oversized_max);
}

#[test]
fn phase_cycle_count_and_drop_prepared_have_no_implicit_rollback() {
    let mut memory = manager(VecDeque::with_capacity(12), 12);
    assert!(matches!(C1HistoryUndo::capture_at_c93(&memory, 94, INLINE_GRANT, 0), Err(C1HistoryFault::Cycle)));
    let mut log = C1HistoryUndo::capture_at_c93(&memory, 93, INLINE_GRANT, 0).unwrap();
    for i in 0..10 { log.append_closed(&mut memory, 94, &window(&format!("w{i}"))).unwrap(); }
    assert_eq!(log.append_closed(&mut memory, 94, &window("overflow")), Err(C1HistoryFault::ClosedCount));
    assert_eq!(log.prepare_rewind(&mut memory).err(), Some(C1HistoryFault::ClosedCount));

    let mut other = manager(VecDeque::with_capacity(2), 2);
    let mut unsealed = C1HistoryUndo::capture_at_c93(&other, 93, INLINE_GRANT, 0).unwrap();
    assert_eq!(unsealed.prepare_rewind(&mut other).err(), Some(C1HistoryFault::Phase));
    let mut cycle_log = C1HistoryUndo::capture_at_c93(&other, 93, INLINE_GRANT, 0).unwrap();
    assert_eq!(cycle_log.append_closed(&mut other, 93, &window("wrong")), Err(C1HistoryFault::Cycle));

    let mut third = manager(VecDeque::with_capacity(2), 2);
    let mut prepared = C1HistoryUndo::capture_at_c93(&third, 93, INLINE_GRANT, 0).unwrap();
    prepared.append_closed(&mut third, 94, &window("persists")).unwrap();
    prepared.seal_at_c95(&third, 95).unwrap();
    drop(prepared.prepare_rewind(&mut third).unwrap());
    assert_eq!(third.history.len(), 1);
    assert_eq!(prepared.prepare_rewind(&mut third).err(), Some(C1HistoryFault::Phase));

    let mut fourth = manager(VecDeque::with_capacity(3), 3);
    let mut regression = C1HistoryUndo::capture_at_c93(&fourth, 93, INLINE_GRANT, 0).unwrap();
    regression.append_closed(&mut fourth, 95, &window("at-95")).unwrap();
    assert_eq!(regression.append_closed(&mut fourth, 94, &window("at-94")), Err(C1HistoryFault::Cycle));

    let mut fifth = manager(VecDeque::with_capacity(2), 2);
    let mut terminal = C1HistoryUndo::capture_at_c93(&fifth, 93, INLINE_GRANT, 0).unwrap();
    roundtrip(&mut terminal, &mut fifth);
    assert_eq!(terminal.append_closed(&mut fifth, 95, &window("late")), Err(C1HistoryFault::Phase));

    let mut sixth = manager(VecDeque::with_capacity(2), 2);
    let mut repeated = C1HistoryUndo::capture_at_c93(&sixth, 93, INLINE_GRANT, 0).unwrap();
    roundtrip(&mut repeated, &mut sixth);
    assert_eq!(repeated.prepare_rewind(&mut sixth).err(), Some(C1HistoryFault::Phase));
}

#[test]
fn foreign_write_with_same_metadata_is_not_detected() {
    let mut history = VecDeque::with_capacity(3);
    history.push_back(window("A"));
    let mut memory = manager(history, 3);
    let original = image(&memory);
    let mut log = C1HistoryUndo::capture_at_c93(&memory, 93, INLINE_GRANT, 0).unwrap();
    let ptr = memory.history[0].topic.as_ptr();
    let cap = memory.history[0].topic.capacity();
    memory.history[0].topic.replace_range(.., "Z");
    assert_eq!(memory.history[0].topic.as_ptr(), ptr);
    assert_eq!(memory.history[0].topic.capacity(), cap);
    log.append_closed(&mut memory, 94, &window("new")).unwrap();
    roundtrip(&mut log, &mut memory);
    assert_eq!(memory.history[0].topic, "Z");
    assert_ne!(image(&memory).canonical_bytes(), original.canonical_bytes());
}
