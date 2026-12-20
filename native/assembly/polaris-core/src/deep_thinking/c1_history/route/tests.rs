//! Prepared synthetic component fixtures; no Organism, file logger or native cycle.
use super::*;
use crate::deep_thinking::c1_checkpoint::C1DeepThinkingValueImage;
use crate::deep_thinking::c1_journal::{C1DeepThinkingJournal, C1DeepThinkingFault};
use crate::deep_thinking::ThinkingTrigger;
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};

fn window(topic: &str, opened: usize, planned: usize) -> ThinkingWindow {
    let mut owned = String::with_capacity(topic.len() + 19);
    owned.push_str(topic);
    let mut signal = String::with_capacity(23);
    signal.push_str("signal");
    let mut signals = Vec::with_capacity(3);
    signals.push(signal);
    ThinkingWindow { topic: owned, opened_cycle: opened, planned_cycles: planned,
        accumulated_signals: signals, current_cycle: opened, minimum_signals: 2,
        trigger: ThinkingTrigger::NoveltyChallenge }
}

fn manager(history: VecDeque<ThinkingWindow>, max_history: usize) -> DeepThinkingManager {
    DeepThinkingManager { active_windows: HashMap::new(), history, max_history,
        total_windows_opened: 0, total_windows_resolved: 0,
        c1_active_origin: crate::deep_thinking::c1_active::C1ActiveOrigin::Unproven }
}

fn route(memory: &DeepThinkingManager, retained_grant: usize) -> C1HistoryRoute {
    C1HistoryRoute::capture_at_c93(memory, 93, std::mem::size_of::<C1HistoryRoute>(), retained_grant, 1_000_000).unwrap()
}

fn journal(cycle: usize, wire_limit: usize) -> C1DeepThinkingJournal {
    C1DeepThinkingJournal::new(cycle, std::mem::size_of::<C1DeepThinkingJournal>(), wire_limit).unwrap()
}

fn cycle(memory: &mut DeepThinkingManager, route: &mut C1HistoryRoute,
         number: usize, pe: f32) -> Vec<ThinkingWindow> {
    route.begin_cycle(memory, number).unwrap();
    let mut log = journal(number, 16_384);
    log.admit_cycle(number, 17).unwrap();
    let closed = memory.c1_cycle(number, pe, "unused", &mut log, route);
    log.finish_cycle(number).unwrap();
    route.finish_cycle(memory, number).unwrap();
    closed
}

fn image(memory: &DeepThinkingManager) -> C1DeepThinkingValueImage {
    C1DeepThinkingValueImage::capture(memory, 1_000_000).unwrap()
}

#[test]
fn routed_c94_c95_closures_restore_original_owned_history_only() {
    let mut history = VecDeque::with_capacity(2);
    history.push_back(window("original", 1, 16));
    let mut memory = manager(history, 2);
    memory.active_windows.insert("due94".into(), window("due94", 78, 16));
    memory.active_windows.insert("due95".into(), window("due95", 79, 16));
    let original = image(&memory);
    let buffer = memory.history.as_slices().1.as_ptr();
    let old_topic = memory.history[0].topic.as_ptr();
    let old_topic_capacity = memory.history[0].topic.capacity();
    let old_signal_vec = memory.history[0].accumulated_signals.as_ptr();
    let old_signal_capacity = memory.history[0].accumulated_signals.capacity();
    let old_signal = memory.history[0].accumulated_signals[0].as_ptr();
    let old_signal_string_capacity = memory.history[0].accumulated_signals[0].capacity();
    let mut history_route = route(&memory, 100_000);
    assert_eq!(cycle(&mut memory, &mut history_route, 94, 0.0).len(), 1);
    assert_eq!(cycle(&mut memory, &mut history_route, 95, 0.0).len(), 1);
    assert_eq!(memory.total_windows_resolved, 2);
    assert!(memory.active_windows.is_empty());
    history_route.prepare_rewind(&mut memory).unwrap().commit_history_only();
    assert_eq!(memory.history.len(), 1);
    assert_eq!(memory.history[0].topic, "original");
    assert_eq!(memory.history.as_slices().1.as_ptr(), buffer);
    assert_eq!(memory.history[0].topic.as_ptr(), old_topic);
    assert_eq!(memory.history[0].topic.capacity(), old_topic_capacity);
    assert_eq!(memory.history[0].accumulated_signals.as_ptr(), old_signal_vec);
    assert_eq!(memory.history[0].accumulated_signals.capacity(), old_signal_capacity);
    assert_eq!(memory.history[0].accumulated_signals[0].as_ptr(), old_signal);
    assert_eq!(memory.history[0].accumulated_signals[0].capacity(), old_signal_string_capacity);
    // History-only rewind intentionally leaves the active map and counters changed.
    assert_eq!(memory.total_windows_resolved, 2);
    assert!(memory.active_windows.is_empty());
    assert_ne!(image(&memory).canonical_bytes(), original.canonical_bytes());
}

#[test]
fn zero_events_still_require_both_admitted_cycles() {
    let mut memory = manager(VecDeque::with_capacity(3), 3);
    let original = image(&memory);
    let mut history_route = route(&memory, 0);
    assert!(cycle(&mut memory, &mut history_route, 94, 0.0).is_empty());
    assert!(cycle(&mut memory, &mut history_route, 95, 0.0).is_empty());
    history_route.prepare_rewind(&mut memory).unwrap().commit_history_only();
    assert_eq!(image(&memory).canonical_bytes(), original.canonical_bytes());
}

#[test]
fn skip_repeat_wrong_order_and_early_rewind_reject() {
    let mut first = manager(VecDeque::with_capacity(2), 2);
    let mut skipped = route(&first, 0);
    assert_eq!(skipped.begin_cycle(&first, 95), Err(C1HistoryRouteFault::Cycle));
    assert_eq!(skipped.begin_cycle(&first, 94), Err(C1HistoryRouteFault::Cycle));
    let mut repeated = route(&first, 0);
    repeated.begin_cycle(&first, 94).unwrap();
    assert_eq!(repeated.begin_cycle(&first, 94), Err(C1HistoryRouteFault::Phase));
    let mut early = route(&first, 0);
    assert_eq!(early.prepare_rewind(&mut first).err(), Some(C1HistoryRouteFault::Phase));
    let mut backwards_memory = manager(VecDeque::with_capacity(2), 2);
    let mut backwards = route(&backwards_memory, 0);
    cycle(&mut backwards_memory, &mut backwards, 94, 0.0);
    assert_eq!(backwards.begin_cycle(&backwards_memory, 94), Err(C1HistoryRouteFault::Cycle));

    let without_transition = manager(VecDeque::with_capacity(2), 2);
    let mut unfinished = route(&without_transition, 0);
    unfinished.begin_cycle(&without_transition, 94).unwrap();
    assert_eq!(unfinished.finish_cycle(&without_transition, 94), Err(C1HistoryRouteFault::Phase));
    assert_eq!(unfinished.finish_cycle(&without_transition, 94), Err(C1HistoryRouteFault::Phase));

    let mut only_c94 = manager(VecDeque::with_capacity(2), 2);
    let mut incomplete = route(&only_c94, 0);
    cycle(&mut only_c94, &mut incomplete, 94, 0.0);
    assert_eq!(incomplete.prepare_rewind(&mut only_c94).err(), Some(C1HistoryRouteFault::Phase));

    let count_manager = manager(VecDeque::with_capacity(2), 2);
    let mut wrong_count = route(&count_manager, 0);
    wrong_count.begin_cycle(&count_manager, 94).unwrap();
    let guard = wrong_count.begin_transition(&count_manager, 94).unwrap();
    assert_eq!(guard.finish(&count_manager, 1), Err(C1HistoryRouteFault::ClosedCount));
    assert_eq!(wrong_count.finish_cycle(&count_manager, 94), Err(C1HistoryRouteFault::ClosedCount));
}

#[test]
fn wrong_manager_rejected_before_any_transition_mutation() {
    let original = manager(VecDeque::with_capacity(2), 2);
    let mut foreign = manager(VecDeque::with_capacity(2), 2);
    let before = image(&foreign);
    let mut history_route = route(&original, 0);
    assert_eq!(history_route.begin_cycle(&foreign, 94),
               Err(C1HistoryRouteFault::History(C1HistoryFault::Origin)));
    assert_eq!(image(&foreign).canonical_bytes(), before.canonical_bytes());
    assert_eq!(foreign.total_windows_resolved, 0);
}

#[test]
fn tiny_close_journal_panics_after_active_removal_and_poisons_route() {
    let mut memory = manager(VecDeque::with_capacity(2), 2);
    memory.active_windows.insert("due".into(), window("due", 78, 16));
    let mut history_route = route(&memory, 0);
    history_route.begin_cycle(&memory, 94).unwrap();
    let mut log = journal(94, 24);
    log.admit_cycle(94, 17).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        memory.c1_cycle(94, 0.0, "other", &mut log, &mut history_route);
    }));
    assert!(result.is_err());
    assert!(!memory.active_windows.contains_key("due"));
    assert_eq!(memory.total_windows_resolved, 0);
    assert!(memory.history.is_empty());
    assert_eq!(log.finish_cycle(94), Err(C1DeepThinkingFault::WireBudget));
    assert_eq!(history_route.finish_cycle(&memory, 94), Err(C1HistoryRouteFault::AbandonedTransition));
}

#[test]
fn retained_heap_failure_is_sticky_after_partial_native_state() {
    let mut history = VecDeque::with_capacity(2);
    let cap = history.capacity();
    for n in 0..cap { history.push_back(window(&format!("old{n}"), 1, 16)); }
    let mut memory = manager(history, cap);
    memory.active_windows.insert("due".into(), window("due", 78, 16));
    let first_topic = memory.history[0].topic.as_ptr();
    let mut history_route = route(&memory, 0);
    history_route.begin_cycle(&memory, 94).unwrap();
    let mut log = journal(94, 16_384);
    log.admit_cycle(94, 17).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        memory.c1_cycle(94, 0.0, "other", &mut log, &mut history_route);
    }));
    assert!(result.is_err());
    assert!(!memory.active_windows.contains_key("due"));
    assert_eq!(memory.total_windows_resolved, 1);
    assert_eq!(memory.history.len(), cap);
    assert_eq!(memory.history[0].topic.as_ptr(), first_topic);
    assert_eq!(history_route.finish_cycle(&memory, 94),
               Err(C1HistoryRouteFault::History(C1HistoryFault::RetainedHeap)));
}

#[test]
fn dropped_transition_and_dropped_rewind_are_terminal_without_undo() {
    let mut abandoned = manager(VecDeque::with_capacity(2), 2);
    let mut first = route(&abandoned, 0);
    first.begin_cycle(&abandoned, 94).unwrap();
    drop(first.begin_transition(&abandoned, 94).unwrap());
    assert_eq!(first.finish_cycle(&abandoned, 94), Err(C1HistoryRouteFault::AbandonedTransition));

    let mut memory = manager(VecDeque::with_capacity(2), 2);
    memory.active_windows.insert("due".into(), window("due", 78, 16));
    let mut second = route(&memory, 0);
    assert_eq!(cycle(&mut memory, &mut second, 94, 0.0).len(), 1);
    assert!(cycle(&mut memory, &mut second, 95, 0.0).is_empty());
    assert_eq!(memory.history.len(), 1);
    let post_transition = image(&memory);
    drop(second.prepare_rewind(&mut memory).unwrap());
    assert_eq!(memory.history.len(), 1);
    assert_eq!(image(&memory).canonical_bytes(), post_transition.canonical_bytes());
    assert_eq!(second.prepare_rewind(&mut memory).err(), Some(C1HistoryRouteFault::AbandonedRewind));
}

#[test]
fn foreign_write_with_same_metadata_survives_history_only_rewind() {
    let mut history = VecDeque::with_capacity(2);
    history.push_back(window("A", 1, 16));
    let mut memory = manager(history, 2);
    let original = image(&memory);
    let mut history_route = route(&memory, 0);
    let old_pointer = memory.history[0].topic.as_ptr();
    let old_capacity = memory.history[0].topic.capacity();
    memory.history[0].topic.replace_range(.., "Z");
    assert_eq!(memory.history[0].topic.as_ptr(), old_pointer);
    assert_eq!(memory.history[0].topic.capacity(), old_capacity);
    cycle(&mut memory, &mut history_route, 94, 0.0);
    cycle(&mut memory, &mut history_route, 95, 0.0);
    history_route.prepare_rewind(&mut memory).unwrap().commit_history_only();
    assert_eq!(memory.history[0].topic, "Z");
    assert_ne!(image(&memory).canonical_bytes(), original.canonical_bytes());
    // This explicit negative control is the unsolved whole-owner sole-writer gap.
}
