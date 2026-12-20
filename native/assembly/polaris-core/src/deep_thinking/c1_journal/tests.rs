//! Prepared, unexecuted C1 journal fixtures. These do not run an Organism.

use super::*;
use crate::deep_thinking::c1_history::route::C1HistoryRoute;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn journal(cycle: usize, wire_limit: usize) -> C1DeepThinkingJournal {
    C1DeepThinkingJournal::new(
        cycle,
        std::mem::size_of::<C1DeepThinkingJournal>(),
        wire_limit,
    )
    .unwrap()
}

fn route(manager: &DeepThinkingManager) -> C1HistoryRoute {
    const IMAGE_GRANT: usize = 1_000_000;
    C1HistoryRoute::capture_at_c93(manager, 93,
        std::mem::size_of::<C1HistoryRoute>(), 100_000, IMAGE_GRANT).unwrap()
}

fn window(topic: &str, opened_cycle: usize, planned_cycles: usize) -> ThinkingWindow {
    ThinkingWindow {
        topic: topic.to_owned(),
        opened_cycle,
        planned_cycles,
        accumulated_signals: Vec::new(),
        current_cycle: opened_cycle,
        minimum_signals: 2,
        trigger: ThinkingTrigger::NoveltyChallenge,
    }
}

fn window_state(
    win: &ThinkingWindow,
) -> (String, usize, usize, Vec<String>, usize, usize, ThinkingTrigger) {
    (
        win.topic.clone(),
        win.opened_cycle,
        win.planned_cycles,
        win.accumulated_signals.clone(),
        win.current_cycle,
        win.minimum_signals,
        win.trigger,
    )
}

fn manager_state(
    manager: &DeepThinkingManager,
) -> (
    Vec<(String, String, usize, usize, Vec<String>, usize, usize, ThinkingTrigger)>,
    Vec<(String, usize, usize, Vec<String>, usize, usize, ThinkingTrigger)>,
    usize,
    u64,
    u64,
) {
    let active = manager
        .active_windows
        .iter()
        .map(|(key, win)| {
            let (topic, opened, planned, signals, current, minimum, trigger) = window_state(win);
            (
                key.clone(), topic, opened, planned, signals, current, minimum, trigger,
            )
        })
        .collect();
    let history = manager.history.iter().map(window_state).collect();
    (
        active,
        history,
        manager.max_history,
        manager.total_windows_opened,
        manager.total_windows_resolved,
    )
}

#[test]
fn constructor_rejects_cycle_grant_and_wire_limits() {
    let size = std::mem::size_of::<C1DeepThinkingJournal>();
    assert_eq!(C1DeepThinkingJournal::new(93, size, HEADER_BYTES).err(), Some(C1DeepThinkingFault::Cycle));
    assert_eq!(C1DeepThinkingJournal::new(94, size - 1, HEADER_BYTES).err(), Some(C1DeepThinkingFault::MemoryGrant));
    assert_eq!(C1DeepThinkingJournal::new(94, MAX_MEMORY_GRANT + 1, HEADER_BYTES).err(), Some(C1DeepThinkingFault::MemoryGrant));
    assert_eq!(C1DeepThinkingJournal::new(94, size, HEADER_BYTES - 1).err(), Some(C1DeepThinkingFault::WireLimit));
    assert_eq!(C1DeepThinkingJournal::new(94, size, WIRE_CAPACITY + 1).err(), Some(C1DeepThinkingFault::WireLimit));
}

#[test]
fn empty_completed_journal_is_exact_header() {
    let mut log = journal(94, HEADER_BYTES);
    log.admit_cycle(94, 1_700_000_000).unwrap();
    let manager = DeepThinkingManager::new();
    log.begin_transition(94, &manager).unwrap();
    log.finish_transition(94).unwrap();
    log.finish_cycle(94).unwrap();
    let mut expected = b"C1DTJ001".to_vec();
    expected.extend_from_slice(&94_u64.to_le_bytes());
    expected.extend_from_slice(&1_700_000_000_u64.to_le_bytes());
    assert_eq!(log.encoded().unwrap(), expected);
    assert_eq!(log.event_count().unwrap(), 0);
}

#[test]
fn wrong_cycle_fault_is_sticky() {
    let mut log = journal(94, WIRE_CAPACITY);
    assert_eq!(log.admit_cycle(95, 7), Err(C1DeepThinkingFault::Cycle));
    assert_eq!(log.admit_cycle(94, 7), Err(C1DeepThinkingFault::Cycle));
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::Cycle));
    assert_eq!(log.phase, Phase::Poisoned);
}

#[test]
fn missing_transition_cannot_be_completed_or_read() {
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 7).unwrap();
    assert_eq!(log.finish_cycle(94), Err(C1DeepThinkingFault::Phase));
    assert_eq!(log.event_count(), Err(C1DeepThinkingFault::Phase));
    assert_eq!(log.finish_transition(94), Err(C1DeepThinkingFault::Phase));
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::Phase));
}

#[test]
fn validate_manager_rejects_eleven_windows_without_mutation() {
    let mut manager = DeepThinkingManager::new();
    for index in 0..=MAX_ACTIVE {
        let topic = format!("topic-{index}");
        manager.active_windows.insert(topic.clone(), window(&topic, 80, 16));
    }
    let before = manager_state(&manager);
    assert_eq!(
        C1DeepThinkingJournal::validate_manager(&manager),
        Err(C1DeepThinkingFault::ActiveWindows)
    );
    assert_eq!(manager_state(&manager), before);
}

#[test]
fn oversized_utf8_topic_poisoned_before_manager_mutation() {
    let mut manager = DeepThinkingManager::new();
    let topic = "é".repeat(513);
    manager.active_windows.insert(topic.clone(), window(&topic, 80, 16));
    let before = manager_state(&manager);
    assert_eq!(
        C1DeepThinkingJournal::validate_manager(&manager),
        Err(C1DeepThinkingFault::TopicBytes)
    );
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 7).unwrap();
    assert_eq!(log.begin_transition(94, &manager), Err(C1DeepThinkingFault::TopicBytes));
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::TopicBytes));
    assert_eq!(manager_state(&manager), before);
}

#[test]
fn opened_and_closed_records_match_exact_wire_layout() {
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 9).unwrap();
    log.begin_transition(94, &DeepThinkingManager::new()).unwrap();
    log.record_opened(94, "x", 16, 2, ThinkingTrigger::NoveltyChallenge).unwrap();
    log.record_closed(94, "x", 4, 1, "deadline").unwrap();
    log.finish_transition(94).unwrap();
    log.finish_cycle(94).unwrap();

    let mut expected = b"C1DTJ001".to_vec();
    expected.extend_from_slice(&94_u64.to_le_bytes());
    expected.extend_from_slice(&9_u64.to_le_bytes());
    expected.extend_from_slice(&0_u32.to_le_bytes());
    expected.push(1);
    expected.extend_from_slice(&1_u32.to_le_bytes());
    expected.push(b'x');
    expected.extend_from_slice(&16_u64.to_le_bytes());
    expected.extend_from_slice(&2_u64.to_le_bytes());
    expected.push(0);
    expected.extend_from_slice(&1_u32.to_le_bytes());
    expected.push(2);
    expected.extend_from_slice(&1_u32.to_le_bytes());
    expected.push(b'x');
    expected.extend_from_slice(&4_u64.to_le_bytes());
    expected.extend_from_slice(&1_u64.to_le_bytes());
    expected.push(0);
    assert_eq!(log.encoded().unwrap(), expected);
    assert_eq!(log.event_count().unwrap(), 2);
}

#[test]
fn fixed_virtual_seconds_change_header_only() {
    let mut left = journal(94, HEADER_BYTES);
    let mut right = journal(94, HEADER_BYTES);
    left.admit_cycle(94, 11).unwrap();
    right.admit_cycle(94, 12).unwrap();
    for log in [&mut left, &mut right] {
        log.begin_transition(94, &DeepThinkingManager::new()).unwrap();
        log.finish_transition(94).unwrap();
        log.finish_cycle(94).unwrap();
    }
    assert_eq!(&left.encoded().unwrap()[..16], &right.encoded().unwrap()[..16]);
    assert_ne!(&left.encoded().unwrap()[16..24], &right.encoded().unwrap()[16..24]);
}

#[test]
fn c1_cycle_matches_native_deferred_functional_state_and_order() {
    let mut native = DeepThinkingManager::new();
    native.active_windows.insert("due".into(), window("due", 78, 16));
    native.active_windows.insert("wait".into(), window("wait", 90, 16));
    let mut c1 = native.clone();
    // Synthetic comparison only: Clone of an empty deque may lose capacity.
    assert!(c1.history.is_empty());
    c1.history = VecDeque::with_capacity(native.history.capacity());
    let mut events = Vec::new();
    native.open_window_deferred(
        "fresh".into(), 16, 2, ThinkingTrigger::NoveltyChallenge, 94, &mut events,
    );
    if native.is_thinking_on("fresh") {
        native.add_signal("fresh", format!("pe={:.3}", 0.25_f32));
    }
    let native_closed = native.tick_deferred(94, &mut events);
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    let mut history_route = route(&c1);
    history_route.begin_cycle(&c1, 94).unwrap();
    let c1_closed = c1.c1_cycle(94, 0.25, "fresh", &mut log, &mut history_route);
    log.finish_cycle(94).unwrap();
    history_route.finish_cycle(&c1, 94).unwrap();
    assert_eq!(manager_state(&c1), manager_state(&native));
    assert_eq!(c1_closed.iter().map(window_state).collect::<Vec<_>>(), native_closed.iter().map(window_state).collect::<Vec<_>>());
    assert_eq!(log.event_count().unwrap(), 2);
}

#[test]
fn duplicate_topic_creates_no_open_record() {
    let mut manager = DeepThinkingManager::new();
    manager.active_windows.insert("same".into(), window("same", 94, 16));
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    let mut history_route = route(&manager);
    history_route.begin_cycle(&manager, 94).unwrap();
    assert!(manager.c1_cycle(94, 0.25, "same", &mut log, &mut history_route).is_empty());
    log.finish_cycle(94).unwrap();
    history_route.finish_cycle(&manager, 94).unwrap();
    assert_eq!(log.event_count().unwrap(), 0);
    assert_eq!(manager.total_windows_opened, 0);
    assert_eq!(
        manager.active_windows["same"].accumulated_signals,
        vec!["pe=0.250".to_owned()]
    );
}

#[test]
fn second_open_record_poisoned_at_limit() {
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    log.begin_transition(94, &DeepThinkingManager::new()).unwrap();
    log.record_opened(94, "first", 16, 2, ThinkingTrigger::NoveltyChallenge).unwrap();
    assert_eq!(
        log.record_opened(94, "second", 16, 2, ThinkingTrigger::LawConflict),
        Err(C1DeepThinkingFault::OpenCount)
    );
    assert_eq!(log.events, 1);
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::OpenCount));
}

#[test]
fn eleventh_closed_record_poisoned_at_limit() {
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    log.begin_transition(94, &DeepThinkingManager::new()).unwrap();
    for _ in 0..MAX_CLOSED {
        log.record_closed(94, "x", 16, 0, "deadline").unwrap();
    }
    assert_eq!(log.record_closed(94, "x", 16, 0, "deadline"), Err(C1DeepThinkingFault::ClosedCount));
    assert_eq!(log.events, u32::from(MAX_CLOSED));
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::ClosedCount));
}

#[test]
fn tiny_wire_budget_panics_on_open_and_stays_poisoned() {
    let mut manager = DeepThinkingManager::new();
    let before = manager_state(&manager);
    let mut log = journal(94, HEADER_BYTES);
    log.admit_cycle(94, 17).unwrap();
    let mut history_route = route(&manager);
    history_route.begin_cycle(&manager, 94).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        manager.c1_cycle(94, 0.25, "fresh", &mut log, &mut history_route);
    }));
    assert!(result.is_err());
    assert_eq!(manager_state(&manager), before);
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::WireBudget));
    assert_eq!(log.finish_cycle(94), Err(C1DeepThinkingFault::WireBudget));
    assert_eq!(log.event_count(), Err(C1DeepThinkingFault::WireBudget));
}

#[test]
fn tiny_wire_budget_panics_on_close_and_stays_poisoned() {
    let mut manager = DeepThinkingManager::new();
    manager.active_windows.insert("due".into(), window("due", 78, 16));
    let mut log = journal(94, HEADER_BYTES);
    log.admit_cycle(94, 17).unwrap();
    let mut history_route = route(&manager);
    history_route.begin_cycle(&manager, 94).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        manager.c1_cycle(94, 0.0, "other", &mut log, &mut history_route);
    }));
    assert!(result.is_err());
    // Removal precedes observer delivery in the original transition. A caught
    // panic therefore cannot authorize reuse or pretend to provide rollback.
    assert!(!manager.active_windows.contains_key("due"));
    assert!(manager.history.is_empty());
    assert_eq!(manager.total_windows_resolved, 0);
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::WireBudget));
    assert_eq!(log.finish_cycle(94), Err(C1DeepThinkingFault::WireBudget));
    assert_eq!(log.encoded(), Err(C1DeepThinkingFault::WireBudget));
}

#[test]
fn oversized_new_topic_poisoned_before_manager_mutation() {
    let mut manager = DeepThinkingManager::new();
    let before = manager_state(&manager);
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    let topic = "é".repeat(513);
    let mut history_route = route(&manager);
    history_route.begin_cycle(&manager, 94).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        manager.c1_cycle(94, 0.25, &topic, &mut log, &mut history_route);
    }));
    assert!(result.is_err());
    assert_eq!(manager_state(&manager), before);
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::TopicBytes));
    assert_eq!(log.used, HEADER_BYTES);
}

#[test]
fn read_before_completion_is_a_sticky_fault() {
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    assert_eq!(log.encoded(), Err(C1DeepThinkingFault::Phase));
    assert_eq!(log.begin_transition(94, &DeepThinkingManager::new()), Err(C1DeepThinkingFault::Phase));
    assert_eq!(log.first_fault, Some(C1DeepThinkingFault::Phase));
}

#[test]
fn completed_journal_cannot_be_reused() {
    let mut log = journal(94, WIRE_CAPACITY);
    log.admit_cycle(94, 17).unwrap();
    let mut manager = DeepThinkingManager::new();
    let mut history_route = route(&manager);
    history_route.begin_cycle(&manager, 94).unwrap();
    manager.c1_cycle(94, 0.0, "other", &mut log, &mut history_route);
    log.finish_cycle(94).unwrap();
    history_route.finish_cycle(&manager, 94).unwrap();
    assert_eq!(log.event_count().unwrap(), 0);
    assert_eq!(log.admit_cycle(94, 17), Err(C1DeepThinkingFault::Phase));
    assert_eq!(log.encoded(), Err(C1DeepThinkingFault::Phase));
}
