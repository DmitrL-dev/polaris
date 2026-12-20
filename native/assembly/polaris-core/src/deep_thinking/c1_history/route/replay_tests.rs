//! Prepared component fixtures NOT_RUN. No Organism, run_cycle or c1_cycle.
//! Manual NativeBounded origin below is synthetic setup, not provenance proof.
//! HashMap::new may seed a randomized hasher if these fixtures are ever executed.
//! API references are current INPUT only; no additional ancestry claim.
#![cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
use super::*;
use crate::deep_thinking::{ThinkingTrigger, c1_active::{C1ActiveCheckpoint, C1ActiveOrigin}};
use crate::deep_thinking::c1_history::{Phase as UndoPhase, UndoEntry};
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};

const GRANT: usize = 1_000_000;
fn text(value: &str, capacity: usize) -> String {
    let mut result=String::with_capacity(capacity); result.push_str(value); result
}
fn window(topic: &str, cycle: usize) -> ThinkingWindow {
    let mut signals=Vec::with_capacity(3); signals.push(text("signal",19));
    ThinkingWindow { topic:text(topic,31), opened_cycle:cycle, planned_cycles:16,
        accumulated_signals:signals, current_cycle:cycle, minimum_signals:2,
        trigger:ThinkingTrigger::NoveltyChallenge }
}
fn make_manager(length: usize, capacity: usize, shifts: usize, limit: usize) -> Box<DeepThinkingManager> {
    let mut history=VecDeque::with_capacity(capacity);
    assert_eq!(history.capacity(),capacity,"fixture requires exact reported capacity");
    for _ in 0..shifts { history.push_back(window("discard",0)); history.pop_front(); }
    for n in 0..length { history.push_back(window("A",n)); }
    let key=String::from("active"); assert_eq!(key.capacity(),key.len());
    let mut active_windows=HashMap::new(); active_windows.insert(key,window("active",93));
    Box::new(DeepThinkingManager { active_windows, history, max_history:limit,
        total_windows_opened:7,total_windows_resolved:4,c1_active_origin:C1ActiveOrigin::NativeBounded })
}
fn capture(manager: &DeepThinkingManager) -> C1HistoryRoute {
    C1HistoryRoute::capture_at_c93(manager,93,std::mem::size_of::<C1HistoryRoute>(),GRANT,GRANT).unwrap()
}
fn image(manager: &DeepThinkingManager) -> Vec<u8> {
    C1DeepThinkingValueImage::capture(manager,GRANT).unwrap().canonical_bytes().to_vec()
}
fn cycle(manager: &mut DeepThinkingManager, route: &mut C1HistoryRoute, cycle: usize, count: usize) {
    route.begin_cycle(manager,cycle).unwrap();
    let mut transition=route.begin_transition(manager,cycle).unwrap();
    for _ in 0..count { transition.history().append_closed(manager,cycle,&window("suffix",cycle)).unwrap(); }
    transition.finish(manager,count).unwrap(); route.finish_cycle(manager,cycle).unwrap();
}
fn complete(manager: &mut DeepThinkingManager, route: &mut C1HistoryRoute, count: usize) {
    cycle(manager,route,94,count); cycle(manager,route,95,count);
}
fn restore(manager: &mut DeepThinkingManager, route: &mut C1HistoryRoute) {
    route.prepare_rewind(manager).unwrap().commit_history_only();
    assert_eq!(route.phase,RoutePhase::Restored);
}
fn restored() -> (Box<DeepThinkingManager>,C1HistoryRoute) {
    let mut manager=make_manager(3,4,3,3); let mut route=capture(&manager);
    complete(&mut manager,&mut route,2); restore(&mut manager,&mut route); (manager,route)
}

// Independent Ready projection: all fifteen undo fields (records individually
// empty) plus every route control and baseline pointer/capacity/bytes. Ordinal
// is asserted separately. No production check_* method serves as this oracle.
#[derive(Debug,PartialEq,Eq)]
struct Ready {
    owner:usize,slot:usize,allocation:usize,capacity:usize,max_history:usize,
    initial_len:usize,expected_len:usize,records_empty:[bool;20],used:usize,
    closed:[u8;2],last_cycle:usize,retained_bytes:usize,retained_grant:usize,
    undo_phase:UndoPhase,undo_fault:Option<C1HistoryFault>,route_phase:RoutePhase,
    active_cycle:usize,completed_cycle:usize,outer_fault:Option<C1HistoryRouteFault>,
    baseline_pointer:usize,baseline_capacity:usize,baseline:Vec<u8>,
}
fn ready(route: &C1HistoryRoute) -> Ready {
    assert!(route.undo.records.iter().all(Option::is_none));
    Ready { owner:route.undo.owner as usize,slot:route.undo.slot as usize,allocation:route.undo.allocation as usize,
        capacity:route.undo.capacity,max_history:route.undo.max_history,initial_len:route.undo.initial_len,
        expected_len:route.undo.expected_len,records_empty:std::array::from_fn(|i|route.undo.records[i].is_none()),
        used:route.undo.used,closed:route.undo.closed,last_cycle:route.undo.last_cycle,
        retained_bytes:route.undo.retained_bytes,retained_grant:route.undo.retained_grant,
        undo_phase:route.undo.phase,undo_fault:route.undo.first_fault,route_phase:route.phase,
        active_cycle:route.active_cycle,completed_cycle:route.completed_cycle,outer_fault:route.first_fault,
        baseline_pointer:route.baseline.canonical_bytes().as_ptr() as usize,
        baseline_capacity:route.baseline.allocated_heap_bytes(),baseline:route.baseline.canonical_bytes().to_vec() }
}
type WindowPointers=(usize,usize,usize,usize,Vec<(usize,usize)>);
fn pointers(manager: &DeepThinkingManager) -> (usize,usize,usize,usize,Vec<WindowPointers>) {
    let history=&manager.history;
    (history.as_slices().1.as_ptr() as usize,history.as_slices().0.as_ptr() as usize,
        history.capacity(),history.as_slices().0.len(),history.iter().map(|w|
            (w.topic.as_ptr() as usize,w.topic.capacity(),w.accumulated_signals.as_ptr() as usize,
             w.accumulated_signals.capacity(),w.accumulated_signals.iter().map(|s|(s.as_ptr() as usize,s.capacity())).collect())).collect())
}
fn empty_next_address(manager: &mut DeepThinkingManager) -> usize {
    assert!(manager.history.is_empty());
    // Private fixture probe before capture/after undo, not a pure exporter.
    manager.history.push_back(window("probe",0));
    let pointer=manager.history.front().unwrap() as *const ThinkingWindow as usize;
    manager.history.pop_back(); pointer
}

#[test]
fn eight_wrapped_branches_return_independent_ready_and_original_history_payloads() {
    let mut manager=make_manager(3,4,3,3); let before=image(&manager); let originals=pointers(&manager);
    let mut route=capture(&manager); let initial=ready(&route);
    for ordinal in 0..8 {
        assert_eq!(ready(&route),initial); assert_eq!(route.branch_ordinal,ordinal);
        complete(&mut manager,&mut route,2); restore(&mut manager,&mut route);
        assert_eq!(pointers(&manager),originals); assert_eq!(image(&manager),before);
        assert_eq!(route.baseline.canonical_bytes(),before.as_slice());
        if ordinal<7 { route.rearm_after_restore(&manager,93,ordinal+1).unwrap(); assert_eq!(ready(&route),initial); }
    }
}

#[test]
fn empty_nonzero_head_max_zero_and_zero_events_preserve_original_queue() {
    for (limit,count) in [(0,1),(3,0)] {
        let mut manager=make_manager(0,4,2,limit); let address=empty_next_address(&mut manager);
        let mut route=capture(&manager); let initial=ready(&route);
        for ordinal in 0..2 {
            complete(&mut manager,&mut route,count); restore(&mut manager,&mut route);
            assert!(manager.history.is_empty()); assert_eq!(empty_next_address(&mut manager),address);
            if ordinal==0 { route.rearm_after_restore(&manager,93,1).unwrap(); assert_eq!(ready(&route),initial); }
        }
    }
}

#[test]
fn combined_active_restore_returns_values_counters_and_original_history() {
    let mut manager=make_manager(2,3,2,2); let before=image(&manager); let originals=pointers(&manager);
    let baseline=C1ActiveCheckpoint::capture_at_c93(&manager,93,GRANT).unwrap();
    let mut route=capture(&manager); let initial=ready(&route);
    for ordinal in 0..2 {
        complete(&mut manager,&mut route,1);
        let active=manager.active_windows.get_mut("active").unwrap();
        active.accumulated_signals.push(text("changed",27)); active.current_cycle=95;
        manager.total_windows_opened+=1; manager.total_windows_resolved+=1;
        let staged=baseline.prepare_restore(GRANT).unwrap();
        route.prepare_manager_rewind(&mut manager,staged).unwrap().commit_deep_thinking_only();
        assert_eq!(image(&manager),before); assert_eq!(pointers(&manager),originals);
        if ordinal==0 { route.rearm_after_restore(&manager,93,1).unwrap(); assert_eq!(ready(&route),initial); }
    }
}

#[test]
fn skipped_repeated_out_of_range_and_wrong_cycle_rearms_are_terminal() {
    for (cycle,next) in [(93,0),(93,2),(93,8),(92,1),(95,1)] {
        let (manager,mut route)=restored(); let before=image(&manager);
        let fault=if cycle==93 { C1HistoryRouteFault::BranchOrdinal } else { C1HistoryRouteFault::Cycle };
        assert_eq!(route.rearm_after_restore(&manager,cycle,next),Err(fault));
        assert_eq!(route.rearm_after_restore(&manager,93,1),Err(fault));
        assert_eq!(route.phase,RoutePhase::Poisoned); assert_eq!(route.branch_ordinal,0);
        assert_eq!(image(&manager),before);
    }
    let (manager,mut route)=restored(); route.rearm_after_restore(&manager,93,1).unwrap();
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::Phase));
}

#[test]
fn premature_rearm_and_begin_or_prepare_after_restore_close_the_route() {
    for point in 0..4 {
        let mut manager=make_manager(1,3,0,2); let mut route=capture(&manager);
        match point { 1=>route.begin_cycle(&manager,94).unwrap(),
            2=>cycle(&mut manager,&mut route,94,0),3=>complete(&mut manager,&mut route,0),_=>() }
        let before=image(&manager);
        assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::Phase));
        assert_eq!(image(&manager),before);
    }
    for prepare in [false,true] {
        let (mut manager,mut route)=restored();
        if prepare { assert!(matches!(route.prepare_rewind(&mut manager),Err(C1HistoryRouteFault::Phase))); }
        else { assert_eq!(route.begin_cycle(&manager,94),Err(C1HistoryRouteFault::Phase)); }
        assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::Phase));
    }
}

#[test]
fn abandoned_transition_or_binding_and_interrupted_commit_do_not_rearm() {
    let mut manager=make_manager(1,3,0,2); let mut route=capture(&manager);
    route.begin_cycle(&manager,94).unwrap(); drop(route.begin_transition(&manager,94).unwrap());
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::AbandonedTransition));
    let mut manager=make_manager(1,3,0,2); let mut route=capture(&manager); complete(&mut manager,&mut route,1);
    let before=image(&manager); drop(route.prepare_rewind(&mut manager).unwrap());
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::AbandonedRewind));
    assert_eq!(image(&manager),before);
    let mut manager=make_manager(1,3,0,2); let mut route=capture(&manager); complete(&mut manager,&mut route,1);
    let result=catch_unwind(AssertUnwindSafe(|| {
        let mut bound=route.prepare_rewind(&mut manager).unwrap();
        // Deliberate private test corruption after preflight. The partial commit
        // is terminal; this catch does not authorize production continuation.
        bound.history.as_mut().unwrap().target.clear();
        bound.commit_history_only();
    }));
    assert!(result.is_err()); assert_eq!(route.phase,RoutePhase::Poisoned);
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::AbandonedRewind));
}

#[test]
fn same_pointer_same_capacity_topic_tamper_fails_streaming_baseline_compare() {
    let (mut manager,mut route)=restored(); let pointer=manager.history[0].topic.as_ptr();
    let capacity=manager.history[0].topic.capacity();
    manager.history[0].topic.replace_range(0..1,"Z");
    assert_eq!(manager.history[0].topic.as_ptr(),pointer); assert_eq!(manager.history[0].topic.capacity(),capacity);
    let before=image(&manager);
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::Image(C1DeepThinkingImageError::ValueMismatch)));
    assert_eq!(image(&manager),before); assert_eq!(route.branch_ordinal,0);
}

#[test]
fn nested_history_active_counters_and_origin_mismatches_remain_unchanged() {
    for case in 0..7 {
        let (mut manager,mut route)=restored();
        match case {
            0=>manager.history[0].accumulated_signals[0].replace_range(0..1,"Z"),
            1=>manager.history[0].current_cycle+=1,
            2=>manager.history[0].trigger=ThinkingTrigger::LawConflict,
            3=>manager.active_windows.get_mut("active").unwrap().planned_cycles+=1,
            4=>manager.total_windows_opened+=1,
            5=>manager.total_windows_resolved+=1,
            6=>manager.c1_active_origin=C1ActiveOrigin::Unproven,
            _=>unreachable!(),
        }
        let before=image(&manager);
        assert!(matches!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::Image(_))));
        assert_eq!(image(&manager),before); assert_eq!(route.branch_ordinal,0);
    }
}

#[test]
fn foreign_owner_reallocated_history_and_configuration_changes_are_rejected() {
    let (manager,mut route)=restored(); let foreign=make_manager(3,4,3,3);
    assert_eq!(route.rearm_after_restore(&foreign,93,1),Err(C1HistoryRouteFault::History(C1HistoryFault::Origin)));
    assert_eq!(manager.history.len(),3);
    let (mut manager,mut route)=restored();
    let old=std::mem::replace(&mut manager.history,VecDeque::with_capacity(4));
    for window in &old { manager.history.push_back(window.clone()); }
    assert_ne!(manager.history.as_slices().1.as_ptr(),old.as_slices().1.as_ptr());
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::History(C1HistoryFault::Allocation)));
    assert_eq!(old.len(),3); // Original allocation held alive: fixture-local only.
    let (mut manager,mut route)=restored(); manager.max_history=2;
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::History(C1HistoryFault::Configuration)));
}

#[test]
fn dirty_retired_controls_are_rejected_without_reset_or_payload_repair() {
    for case in 0..8 {
        let (manager,mut route)=restored();
        match case {
            0=>route.undo.used=21,
            1=>route.undo.records[0]=Some(UndoEntry { before_len:3,evicted:Some(window("held",1)),retained_bytes:7 }),
            2=>route.undo.closed=[1,0],3=>route.undo.last_cycle=95,
            4=>route.undo.expected_len=4,5=>route.undo.retained_bytes=7,
            6=>route.active_cycle=95,7=>route.completed_cycle=94,_=>unreachable!(),
        }
        let metadata=(route.undo.used,route.undo.closed,route.undo.last_cycle,route.undo.expected_len,
            route.undo.retained_bytes,route.active_cycle,route.completed_cycle);
        let held=route.undo.records[0].as_ref().and_then(|r|r.evicted.as_ref()).map(|w|w.topic.as_ptr());
        let before=image(&manager);
        let fault=if case>=6 { C1HistoryRouteFault::Cycle } else { C1HistoryRouteFault::Controls };
        assert_eq!(route.rearm_after_restore(&manager,93,1),Err(fault));
        assert_eq!((route.undo.used,route.undo.closed,route.undo.last_cycle,route.undo.expected_len,
            route.undo.retained_bytes,route.active_cycle,route.completed_cycle),metadata);
        assert_eq!(route.undo.records[0].as_ref().and_then(|r|r.evicted.as_ref()).map(|w|w.topic.as_ptr()),held);
        assert_eq!(image(&manager),before);
    }
}

#[test]
fn outer_and_undo_first_faults_never_disappear() {
    let (manager,mut route)=restored(); route.first_fault=Some(C1HistoryRouteFault::ClosedCount);
    route.undo.first_fault=Some(C1HistoryFault::RetainedHeap);
    assert_eq!(route.rearm_after_restore(&manager,92,8),Err(C1HistoryRouteFault::ClosedCount));
    assert_eq!(route.undo.first_fault,Some(C1HistoryFault::RetainedHeap));
    let (manager,mut route)=restored(); route.undo.first_fault=Some(C1HistoryFault::Records);
    assert_eq!(route.rearm_after_restore(&manager,93,1),Err(C1HistoryRouteFault::History(C1HistoryFault::Records)));
    assert_eq!(route.undo.first_fault,Some(C1HistoryFault::Records));
}

#[test]
fn prepare_rejects_used_over_twenty_and_inconsistent_controls_before_indexing() {
    for case in 0..4 {
        let mut manager=make_manager(1,3,0,2); let mut route=capture(&manager); complete(&mut manager,&mut route,1);
        match case { 0=>route.undo.used=21,1=>route.undo.closed=[11,1],2=>route.undo.closed=[0,0],
            3=>route.undo.last_cycle=94,_=>unreachable!() }
        let before=image(&manager);
        assert!(matches!(route.prepare_rewind(&mut manager),Err(C1HistoryRouteFault::History(C1HistoryFault::InternalRecord))));
        assert_eq!(image(&manager),before); assert_eq!(route.phase,RoutePhase::Poisoned);
    }
}

#[test]
fn checkpoint_and_heap_grant_boundaries_overflow_and_tiny_image_preserve_source() {
    let manager=make_manager(1,3,0,2); let before=image(&manager); let inline=std::mem::size_of::<C1HistoryRoute>();
    let image_grant=10_000; let retained=MAX_CHECKPOINT_GRANT-inline-image_grant;
    assert!(C1HistoryRoute::capture_at_c93(&manager,93,inline,retained,image_grant).is_ok());
    assert!(matches!(C1HistoryRoute::capture_at_c93(&manager,93,inline,retained+1,image_grant),Err(C1HistoryRouteFault::MemoryGrant)));
    let outer_inline=super::super::MAX_SHARED_GRANT-retained-image_grant;
    assert!(C1HistoryRoute::capture_at_c93(&manager,93,outer_inline,retained,image_grant).is_ok());
    assert!(matches!(C1HistoryRoute::capture_at_c93(&manager,93,outer_inline+1,retained,image_grant),Err(C1HistoryRouteFault::MemoryGrant)));
    assert!(matches!(C1HistoryRoute::capture_at_c93(&manager,93,usize::MAX,1,1),Err(C1HistoryRouteFault::MemoryGrant)));
    assert!(matches!(C1HistoryRoute::capture_at_c93(&manager,93,inline,usize::MAX,1),Err(C1HistoryRouteFault::MemoryGrant)));
    assert!(matches!(C1HistoryRoute::capture_at_c93(&manager,93,inline,0,0),Err(C1HistoryRouteFault::Image(C1DeepThinkingImageError::Budget))));
    assert_eq!(image(&manager),before);
}

#[test]
fn ninth_branch_is_denied_after_eight_component_restores() {
    let mut manager=make_manager(1,3,0,2); let mut route=capture(&manager);
    for ordinal in 0..8 {
        // Eighth restore belongs only to this leaf fixture's rejection check.
        complete(&mut manager,&mut route,1); restore(&mut manager,&mut route);
        if ordinal<7 { route.rearm_after_restore(&manager,93,ordinal+1).unwrap(); }
    }
    let before=image(&manager);
    assert_eq!(route.rearm_after_restore(&manager,93,8),Err(C1HistoryRouteFault::BranchOrdinal));
    assert_eq!(route.branch_ordinal,7); assert_eq!(image(&manager),before);
}

#[test]
fn streaming_declared_equality_keeps_unresolved_flags_and_baseline_allocation() {
    let manager=make_manager(1,3,0,2); let route=capture(&manager);
    let image_pointer=route.baseline.canonical_bytes().as_ptr(); let capacity=route.baseline.allocated_heap_bytes();
    let before=image(&manager);
    assert_eq!(&route.baseline.canonical_bytes()[..8],b"C1DTV002"); assert_eq!(route.baseline.canonical_bytes()[8],3);
    assert_eq!(route.baseline.unresolved_state_flags(),3);
    for _ in 0..3 { route.baseline.matches_declared_values(&manager).unwrap(); }
    assert_eq!(route.baseline.canonical_bytes().as_ptr(),image_pointer); assert_eq!(route.baseline.allocated_heap_bytes(),capacity);
    assert_eq!(image(&manager),before);
    // Equality is necessary only: private HashMap state/head and full C1 remain OPEN.
}

// M: prepared observations of the restored intermediate state. NOT_RUN.
#[test]
fn observation_history_preserves_restored_controls_through_last_ordinal() {
    let (mut manager, mut route) = restored();
    for ordinal in 0..8 {
        if ordinal != 0 {
            route.rearm_after_restore(&manager, 93, ordinal).unwrap();
            complete(&mut manager, &mut route, 2);
            restore(&mut manager, &mut route);
        }
        let before = ready(&route);
        let values = image(&manager); let storage = pointers(&manager);
        for _ in 0..2 {
            assert_eq!(route.verify_restored_c93(&manager, 93), Ok(ordinal));
            assert_eq!(ready(&route), before);
            assert_eq!(route.branch_ordinal, ordinal);
            assert_eq!(image(&manager), values); assert_eq!(pointers(&manager), storage);
        }
        assert_eq!(route.phase, RoutePhase::Restored);
        assert_eq!(route.undo.phase, UndoPhase::Restored);
    }
}

#[test]
fn observation_history_rejects_corruption_without_mutating_leaf_controls() {
    for case in 0..8 {
        let (mut manager, mut route) = restored();
        let foreign = make_manager(3, 4, 3, 3);
        match case {
            0 => manager.history.front_mut().unwrap().topic.push('!'),
            1 => route.undo.used = 1,
            2 => route.branch_ordinal = 8,
            3 => route.phase = RoutePhase::Ready,
            4 => route.first_fault = Some(C1HistoryRouteFault::ClosedCount),
            5 => route.undo.first_fault = Some(C1HistoryFault::Records),
            _ => {},
        }
        let before = ready(&route); let ordinal = route.branch_ordinal;
        let values = image(&manager); let storage = pointers(&manager);
        let target = if case == 6 { &*foreign } else { &*manager };
        let result = route.verify_restored_c93(target, if case == 7 { 92 } else { 93 });
        assert!(result.is_err(), "history observation case {case}");
        if case == 4 { assert_eq!(result, Err(C1HistoryRouteFault::ClosedCount)); }
        if case == 5 { assert_eq!(result, Err(C1HistoryRouteFault::History(C1HistoryFault::Records))); }
        assert_eq!(ready(&route), before); assert_eq!(route.branch_ordinal, ordinal);
        assert_eq!(image(&manager), values); assert_eq!(pointers(&manager), storage);
    }
}

// Current History definitions NOT_RUN. These are manual component transitions;
// history-only undo does not restore manager counters or the actual root cycle.
fn current_history_controls(route: &C1HistoryRoute) -> (
    (RoutePhase, usize, usize, usize, Option<C1HistoryRouteFault>),
    (UndoPhase, usize, [u8; 2], usize, usize, usize, Option<C1HistoryFault>),
    Vec<Option<(usize, usize, Option<usize>)>>,
) {
    ((route.phase, route.active_cycle, route.completed_cycle, route.branch_ordinal, route.first_fault),
     (route.undo.phase, route.undo.used, route.undo.closed, route.undo.last_cycle,
        route.undo.expected_len, route.undo.retained_bytes, route.undo.first_fault),
     route.undo.records.iter().map(|entry| entry.as_ref().map(|entry|
        (entry.before_len, entry.retained_bytes,
         entry.evicted.as_ref().map(|window| window.topic.as_ptr() as usize)))).collect())
}
fn current_history_read(manager: &DeepThinkingManager, route: &C1HistoryRoute, root: usize) -> Vec<u8> {
    let controls = current_history_controls(route); let storage = pointers(manager);
    let values = image(manager); let saved = route.baseline.canonical_bytes().to_vec();
    let mut output = vec![0xa5; route.current_image_bytes(manager, root, 0).unwrap()];
    for _ in 0..2 {
        route.current_image_into(manager, root, 0, &mut output).unwrap();
        assert_eq!(&output[..8], b"C1DTV002"); assert_eq!(output[8], 3);
        let name = "total_windows_resolved";
        let mut marker = vec![113]; marker.extend_from_slice(&(name.len() as u16).to_le_bytes());
        marker.extend_from_slice(name.as_bytes());
        let offset = output.windows(marker.len()).position(|part| part == marker.as_slice()).unwrap() + marker.len();
        assert_eq!(output[offset], 3);
        assert_eq!(&output[offset + 1..offset + 9], &manager.total_windows_resolved.to_le_bytes());
        assert_eq!(output, values); assert_eq!(image(manager), values);
        assert_eq!(current_history_controls(route), controls); assert_eq!(pointers(manager), storage);
        assert_eq!(route.baseline.canonical_bytes(), saved.as_slice());
    }
    output
}
#[test]
fn current_history_reads_ready_active_complete_and_retired_boundaries_without_control_changes() {
    for (length, shifts, limit, count) in [(3, 3, 3, 2), (0, 2, 0, 1), (0, 2, 3, 0)] {
        let mut manager = make_manager(length, 4, shifts, limit); let mut route = capture(&manager);
        let saved = route.baseline.canonical_bytes().to_vec();
        assert_eq!(current_history_read(&manager, &route, 93), saved);
        for root in [94usize, 95] {
            cycle(&mut manager, &mut route, root, count);
            manager.total_windows_resolved = root as u64;
            let current = current_history_read(&manager, &route, root);
            assert_ne!(current, saved); assert_eq!(route.active_cycle, root);
        }
        restore(&mut manager, &mut route);
        let current = current_history_read(&manager, &route, 93);
        assert_ne!(current, saved); // Counter remains live after history-only undo.
        assert_eq!(manager.total_windows_resolved, 95); assert_eq!(route.active_cycle, 0);
        assert_eq!(route.phase, RoutePhase::Restored);
    }
}
#[test]
fn current_history_refuses_size_owner_ordinal_and_partial_phase_before_output_write() {
    let mut manager = make_manager(1, 4, 2, 3); let mut route = capture(&manager);
    let length = route.current_image_bytes(&manager, 93, 0).unwrap();
    let controls = current_history_controls(&route); let values = image(&manager);
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(route.current_image_into(&manager, 93, 0, &mut output),
            Err(C1HistoryRouteFault::Image(C1DeepThinkingImageError::LengthMismatch)));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    let foreign = make_manager(1, 4, 2, 3);
    for (target, root, ordinal) in [(&*foreign, 93, 0), (&*manager, 93, 1),
        (&*manager, 93, 8), (&*manager, 92, 0)] {
        let mut output = vec![0x5a; length];
        assert!(route.current_image_into(target, root, ordinal, &mut output).is_err());
        assert!(output.iter().all(|&byte| byte == 0x5a));
        assert_eq!(current_history_controls(&route), controls); assert_eq!(image(&manager), values);
    }
    route.begin_cycle(&manager, 94).unwrap();
    let partial = current_history_controls(&route); let mut output = vec![0x5a; length];
    assert!(route.current_image_into(&manager, 94, 0, &mut output).is_err());
    assert!(output.iter().all(|&byte| byte == 0x5a));
    assert_eq!(current_history_controls(&route), partial); assert_eq!(image(&manager), values);
}
#[test]
fn current_history_rejects_corrupt_journal_before_slicing_without_repair_or_fault_writes() {
    for case in 0..8 {
        let mut manager = make_manager(3, 4, 3, 3); let mut route = capture(&manager);
        complete(&mut manager, &mut route, 2);
        let mut held = None;
        match case {
            0 => route.undo.used = 21,
            1 => route.undo.closed[0] = 11,
            2 => route.undo.closed[0] = 1,
            3 => route.undo.last_cycle = 94,
            4 => route.undo.records[0].as_mut().unwrap().before_len = route.undo.capacity + 1,
            5 => held = route.undo.records[0].take(),
            6 => route.undo.retained_bytes += 1,
            _ => route.undo.records[route.undo.used] = Some(UndoEntry { before_len: 0, evicted: None, retained_bytes: 0 }),
        }
        let controls = current_history_controls(&route); let values = image(&manager);
        let storage = pointers(&manager); let mut output = vec![0xa5; values.len()];
        assert!(route.current_image_into(&manager, 95, 0, &mut output).is_err(), "journal case {case}");
        assert!(output.iter().all(|&byte| byte == 0xa5));
        assert_eq!(current_history_controls(&route), controls);
        assert_eq!(image(&manager), values); assert_eq!(pointers(&manager), storage);
        drop(held); // A deliberately removed owned record stayed live during inspection.
    }
}

// Prepared declared-control fixtures, NOT_RUN. NativeBounded is synthetic here.
mod deep_control_fixtures {
    use super::*;
    use crate::deep_thinking::c1_checkpoint::{C1DeepControlError as Error, C1DeepThinkingImageError as ImageError};
    struct Reader<'a> { bytes: &'a [u8], at: usize }
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] { let end=self.at.checked_add(n).unwrap(); let v=&self.bytes[self.at..end]; self.at=end; v }
        fn byte(&mut self) -> u8 { self.take(1)[0] }
        fn word(&mut self) -> usize { usize::try_from(u64::from_le_bytes(self.take(8).try_into().unwrap())).unwrap() }
        fn label(&mut self, tag: u8, name: &str) { assert_eq!(self.byte(),tag); let n=u16::from_le_bytes(self.take(2).try_into().unwrap()) as usize; assert_eq!(self.take(n),name.as_bytes()); }
        fn string(&mut self) -> (Vec<u8>,usize) { assert_eq!(self.byte(),11); let n=self.word(); let cap=self.word(); (self.take(n).to_vec(),cap) }
        fn window(&mut self, expected: &ThinkingWindow) {
            self.label(112,"ThinkingWindow"); self.label(113,"topic");
            let (topic,cap)=self.string(); assert_eq!(topic,expected.topic.as_bytes()); assert_eq!(cap,expected.topic.capacity());
            self.label(113,"opened_cycle"); assert_eq!(self.byte(),2); assert_eq!(self.word(),expected.opened_cycle);
            self.label(113,"planned_cycles"); assert_eq!(self.byte(),2); assert_eq!(self.word(),expected.planned_cycles);
            self.label(113,"accumulated_signals"); assert_eq!(self.byte(),13);
            assert_eq!(self.word(),expected.accumulated_signals.len()); assert_eq!(self.word(),expected.accumulated_signals.capacity());
            for signal in &expected.accumulated_signals { let (s,cap)=self.string(); assert_eq!(s,signal.as_bytes()); assert_eq!(cap,signal.capacity()); }
            self.label(113,"current_cycle"); assert_eq!(self.byte(),2); assert_eq!(self.word(),expected.current_cycle);
            self.label(113,"minimum_signals"); assert_eq!(self.byte(),2); assert_eq!(self.word(),expected.minimum_signals);
            self.label(113,"trigger"); assert_eq!(self.byte(),18); assert_eq!(self.byte(),match expected.trigger {
                ThinkingTrigger::NoveltyChallenge=>0,ThinkingTrigger::LawConflict=>1,ThinkingTrigger::AmbiguousOrder=>2,
                ThinkingTrigger::AestheticPuzzle=>3,ThinkingTrigger::SelfModProposal=>4 }); assert_eq!(self.byte(),114);
        }
    }
    fn observe(manager: &DeepThinkingManager, route: &C1HistoryRoute, cycle: usize, ordinal: usize) -> (Vec<u8>,Vec<usize>) {
        let size=route.current_control_sizes(manager,cycle,ordinal).unwrap();
        let mut bytes=vec![0xa5;size.bytes]; let mut ids=vec![usize::MAX;size.identity_words];
        route.current_control_frame(manager,cycle,ordinal,&mut bytes,&mut ids).unwrap(); (bytes,ids)
    }
    fn decode(bytes: &[u8], ids: &[usize], route: &C1HistoryRoute, cycle: usize, phase: u8, undo_phase: u8) {
        let mut r=Reader { bytes,at:0 }; assert_eq!(r.take(8),b"C1HRC001"); assert_eq!(r.word(),7);
        assert_eq!(r.word(),cycle); assert_eq!(r.word(),route.branch_ordinal); assert_eq!(r.byte(),phase);
        assert_eq!(r.word(),route.active_cycle); assert_eq!(r.word(),route.completed_cycle); assert_eq!(r.byte(),0);
        for expected in [route.undo.capacity,route.undo.max_history,route.undo.initial_len,route.undo.expected_len,
            route.undo.used,route.undo.last_cycle,route.undo.retained_bytes,route.undo.retained_grant] { assert_eq!(r.word(),expected); }
        assert_eq!(r.take(2),route.undo.closed); assert_eq!(r.byte(),undo_phase); assert_eq!(r.byte(),0);
        let mut expected_ids=vec![route.undo.owner as usize,route.undo.slot as usize,route.undo.allocation as usize,route.baseline.canonical_bytes().as_ptr() as usize];
        for record in &route.undo.records {
            match record {
                None=>assert_eq!(r.byte(),0),
                Some(record)=>{ assert_eq!(r.byte(),1); assert_eq!(r.word(),record.before_len); assert_eq!(r.word(),record.retained_bytes);
                    match &record.evicted { None=>assert_eq!(r.byte(),0),Some(window)=>{
                        assert_eq!(r.byte(),1); let len=r.word(); let start=r.at; r.window(window); assert_eq!(r.at-start,len);
                        expected_ids.push(window.topic.as_ptr() as usize); expected_ids.push(window.accumulated_signals.as_ptr() as usize);
                        expected_ids.extend(window.accumulated_signals.iter().map(|s|s.as_ptr() as usize));
                    }}
                }
            }
        }
        assert_eq!(r.word(),route.baseline.canonical_bytes().len()); assert_eq!(r.word(),route.baseline.allocated_heap_bytes());
        assert_eq!(r.take(route.baseline.canonical_bytes().len()),route.baseline.canonical_bytes());
        assert_eq!(r.at,bytes.len()); assert_eq!(ids,expected_ids);
    }
    #[test]
    fn deep_controls_history_four_boundaries_all_twenty_records_and_evicted_payloads() {
        let mut manager=make_manager(3,32,31,3); let mut route=capture(&manager);
        let saved=route.baseline.canonical_bytes().to_vec();
        let (bytes,ids)=observe(&manager,&route,93,0); decode(&bytes,&ids,&route,93,1,1);
        cycle(&mut manager,&mut route,94,10);
        let (bytes,ids)=observe(&manager,&route,94,0); decode(&bytes,&ids,&route,94,1,1);
        assert_ne!(image(&manager),saved); assert_eq!(route.baseline.canonical_bytes(),saved);
        cycle(&mut manager,&mut route,95,10); assert_eq!(route.undo.used,20);
        assert!(route.undo.records.iter().all(|r|r.as_ref().unwrap().evicted.is_some()));
        let (bytes,ids)=observe(&manager,&route,95,0); decode(&bytes,&ids,&route,95,5,2);
        assert_eq!(observe(&manager,&route,95,0),(bytes,ids));
        restore(&mut manager,&mut route);
        let (bytes,ids)=observe(&manager,&route,93,0); decode(&bytes,&ids,&route,93,7,4);
        assert_eq!(route.baseline.canonical_bytes(),saved);
    }
    #[test]
    fn deep_controls_history_zero_limit_and_zero_event_paths() {
        for (limit,count) in [(0,1),(0,0),(3,0)] {
            let mut manager=make_manager(0,4,3,limit); let mut route=capture(&manager);
            let initial=observe(&manager,&route,93,0); decode(&initial.0,&initial.1,&route,93,1,1);
            complete(&mut manager,&mut route,count);
            let frame=observe(&manager,&route,95,0); decode(&frame.0,&frame.1,&route,95,5,2);
            restore(&mut manager,&mut route); assert!(manager.history.is_empty());
            let frame=observe(&manager,&route,93,0); decode(&frame.0,&frame.1,&route,93,7,4);
        }
    }
    #[test]
    fn deep_controls_history_exact_lanes_refuse_short_and_long_before_writes() {
        let manager=make_manager(2,4,3,3); let route=capture(&manager); let native=image(&manager); let state=ready(&route);
        let sizes=route.current_control_sizes(&manager,93,0).unwrap();
        for (bytes,ids) in [(sizes.bytes-1,sizes.identity_words),(sizes.bytes+1,sizes.identity_words),
            (sizes.bytes,sizes.identity_words-1),(sizes.bytes,sizes.identity_words+1)] {
            let mut b=vec![0x5a;bytes]; let mut i=vec![123;ids];
            assert_eq!(route.current_control_frame(&manager,93,0,&mut b,&mut i).err(),Some(Error::Image(ImageError::LengthMismatch)));
            assert!(b.iter().all(|v|*v==0x5a)); assert!(i.iter().all(|v|*v==123));
            assert_eq!(image(&manager),native); assert_eq!(ready(&route),state);
        }
    }
    #[test]
    fn deep_controls_history_corruption_and_entry_refusals_preserve_valid_sized_sentinels() {
        for case in 0..11 {
            let mut manager=make_manager(2,4,3,3); let mut route=capture(&manager); cycle(&mut manager,&mut route,94,1);
            let sizes=route.current_control_sizes(&manager,94,0).unwrap();
            let foreign=make_manager(2,4,3,3);
            let expected=match case {
                0=>Error::History(C1HistoryRouteFault::History(C1HistoryFault::Origin)),
                1=>Error::History(C1HistoryRouteFault::BranchOrdinal),
                2=>Error::History(C1HistoryRouteFault::Cycle),
                3=>{route.first_fault=Some(C1HistoryRouteFault::AbandonedRewind); Error::History(C1HistoryRouteFault::AbandonedRewind)},
                4=>{route.undo.used=21; Error::History(C1HistoryRouteFault::History(C1HistoryFault::Records))},
                5=>{route.undo.records[0]=None; Error::History(C1HistoryRouteFault::History(C1HistoryFault::Records))},
                6=>{route.undo.closed[0]=0; Error::History(C1HistoryRouteFault::History(C1HistoryFault::ClosedCount))},
                7=>{route.undo.initial_len=5; Error::History(C1HistoryRouteFault::History(C1HistoryFault::Capacity))},
                8=>{route.undo.first_fault=Some(C1HistoryFault::InternalRecord); Error::History(C1HistoryRouteFault::History(C1HistoryFault::InternalRecord))},
                9=>{route.undo.records[19]=Some(UndoEntry { before_len:0,evicted:None,retained_bytes:0 }); Error::History(C1HistoryRouteFault::History(C1HistoryFault::Records))},
                _=>{route.undo.records[0].as_mut().unwrap().retained_bytes+=1; Error::History(C1HistoryRouteFault::History(C1HistoryFault::RetainedHeap))},
            };
            let controls=|r:&C1HistoryRoute| {
                let records=r.undo.records.iter().map(|entry| entry.as_ref().map(|record| {
                    let evicted=record.evicted.as_ref().map(|w| {
                        let signals=w.accumulated_signals.iter()
                            .map(|s|(s.as_ptr() as usize,s.capacity(),s.as_bytes().to_vec())).collect::<Vec<_>>();
                        (w as *const _ as usize,(w.topic.as_ptr() as usize,w.topic.capacity(),w.topic.as_bytes().to_vec()),
                            w.opened_cycle,w.planned_cycles,w.current_cycle,w.minimum_signals,w.trigger,
                            (w.accumulated_signals.as_ptr() as usize,w.accumulated_signals.capacity(),signals))
                    });
                    (record.before_len,record.retained_bytes,evicted)
                })).collect::<Vec<_>>();
                (r.phase,r.first_fault,r.active_cycle,r.completed_cycle,r.branch_ordinal,
                    r.undo.phase,r.undo.first_fault,r.undo.used,r.undo.closed,r.undo.initial_len,records)
            };
            let native=image(&manager); let damaged=controls(&route);
            let mut b=vec![0x5a;sizes.bytes]; let mut i=vec![123;sizes.identity_words];
            let target=if case==0 { &*foreign } else { &*manager };
            let cycle=if case==2 {95} else {94}; let ordinal=usize::from(case==1);
            assert_eq!(route.current_control_frame(target,cycle,ordinal,&mut b,&mut i).err(),Some(expected));
            assert!(b.iter().all(|v|*v==0x5a)); assert!(i.iter().all(|v|*v==123)); assert_eq!(image(&manager),native);
            assert_eq!(controls(&route),damaged);
            if case==5 { assert!(route.undo.records[0].is_none()); }
        }
    }
}
