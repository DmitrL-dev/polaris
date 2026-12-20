//! Prepared component fixtures; NOT executed. No Organism construction/run_cycle.
//! Setup uses native deferred-open (host timestamp in discarded events, no emit).
use super::*;
use crate::deep_thinking::ThinkingTrigger;
use crate::deep_thinking::c1_checkpoint::C1DeepThinkingValueImage;
use crate::deep_thinking::c1_history::{C1HistoryFault, route::{C1HistoryRoute, C1HistoryRouteFault}};
use crate::deep_thinking::c1_journal::C1DeepThinkingJournal;
use std::hash::{BuildHasher, Hasher};

const GRANT: usize = 1_000_000;

fn text(s: &str, capacity: usize) -> String {
    let mut result = String::with_capacity(capacity);
    result.push_str(s);
    result
}

fn opened(manager: &mut DeepThinkingManager, topic: &str, cycle: usize) {
    let mut discarded_events = Vec::new();
    let accepted = manager.open_window_deferred(topic.to_owned(), 16, 2,
        ThinkingTrigger::NoveltyChallenge, cycle, &mut discarded_events);
    assert!(accepted);
}

fn manager() -> DeepThinkingManager {
    let mut value = DeepThinkingManager::new();
    opened(&mut value, "due94", 78);
    opened(&mut value, "due95", 79);
    opened(&mut value, "grow", 92);
    for window in value.active_windows.values_mut() {
        window.current_cycle = 93;
        window.topic = text(&window.topic, 47);
        window.accumulated_signals = Vec::with_capacity(1);
    }
    value.active_windows.get_mut("grow").unwrap().accumulated_signals.push(text("", 19));
    value.history = std::collections::VecDeque::with_capacity(2);
    let history_window = value.active_windows.get("grow").unwrap();
    value.history.push_back(exact_window(history_window).unwrap());
    value.history.push_back(exact_window(history_window).unwrap());
    let first = value.history.pop_front().unwrap();
    value.history.push_back(first);
    value.max_history = 2;
    value.total_windows_opened = u64::MAX - 1;
    value.total_windows_resolved = u64::MAX - 1;
    value
}

fn image(manager: &DeepThinkingManager) -> Vec<u8> {
    C1DeepThinkingValueImage::capture(manager, GRANT).unwrap().canonical_bytes().to_vec()
}

fn route(manager: &DeepThinkingManager) -> C1HistoryRoute {
    C1HistoryRoute::capture_at_c93(manager, 93, size_of::<C1HistoryRoute>(), GRANT, GRANT).unwrap()
}

fn step(manager: &mut DeepThinkingManager, history: &mut C1HistoryRoute, cycle: usize, topic: &str, pe: f32) {
    history.begin_cycle(manager, cycle).unwrap();
    let mut journal = C1DeepThinkingJournal::new(cycle, size_of::<C1DeepThinkingJournal>(), 16_384).unwrap();
    journal.admit_cycle(cycle, 17).unwrap();
    let _closed = manager.c1_cycle(cycle, pe, topic, &mut journal, history);
    journal.finish_cycle(cycle).unwrap();
    history.finish_cycle(manager, cycle).unwrap();
}

fn finish(manager: &mut DeepThinkingManager, history: &mut C1HistoryRoute) {
    step(manager, history, 94, "fresh", 0.2);
    step(manager, history, 95, "grow", 0.2);
}

#[test]
fn serialized_native_manager_cannot_mint_origin_authority() {
    let value = manager();
    assert_eq!(value.c1_active_origin, C1ActiveOrigin::NativeBounded);
    assert_eq!(value.clone().c1_active_origin, C1ActiveOrigin::NativeBounded);
    let mut encoded = serde_json::to_value(&value).unwrap();
    assert!(encoded.get("c1_active_origin").is_none());
    encoded.as_object_mut().unwrap().insert("c1_active_origin".into(), serde_json::json!("NativeBounded"));
    let decoded: DeepThinkingManager = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded.c1_active_origin, C1ActiveOrigin::Unproven);
    assert_eq!(C1ActiveCheckpoint::capture_at_c93(&decoded, 93, GRANT).err(), Some(C1ActiveFault::Origin));
}

#[test]
fn typed_copy_keeps_nested_capacity_and_does_not_mutate_source() {
    let value = manager();
    let before = image(&value);
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    assert!(same_map(&value.active_windows, &baseline.map));
    assert_eq!(image(&value), before);
    let derived = value.active_windows.clone();
    assert!(!same_map(&value.active_windows, &derived));
    assert_eq!(baseline.map["grow"].accumulated_signals[0].capacity(), 19);
}

#[test]
fn spare_key_capacity_is_rejected_without_normalizing_the_source() {
    let mut value = manager();
    // Deliberate private test corruption. Production callers cannot write keys.
    let window = value.active_windows.remove("grow").unwrap();
    value.active_windows.insert(text("grow", 71), window);
    let before = image(&value);
    assert_eq!(C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).err(), Some(C1ActiveFault::KeyCapacity));
    assert_eq!(image(&value), before);
}

#[test]
fn clone_peak_is_reserved_before_allocating_and_retained_bound_is_separate() {
    let value = manager();
    let (retained, peak) = bounds(&value.active_windows).unwrap();
    assert!(peak > retained);
    assert_eq!(C1ActiveCheckpoint::capture_at_c93(&value, 93, peak - 1).err(), Some(C1ActiveFault::Grant));
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, peak).unwrap();
    assert_eq!(baseline.retained_heap_bound(), retained);
    assert_eq!(baseline.prepare_restore(peak - 1).err(), Some(C1ActiveFault::Grant));
    assert_eq!(baseline.prepare_restore(peak).unwrap().retained_heap_bound(), retained);
    assert_eq!(C1ActiveCheckpoint::capture_at_c93(&value, 93, MAX_LOCAL_GRANT + 1).err(), Some(C1ActiveFault::Grant));
}

#[test]
fn wrong_cycle_and_unproven_origin_do_not_copy_an_arbitrary_map() {
    let mut value = manager();
    assert_eq!(C1ActiveCheckpoint::capture_at_c93(&value, 94, GRANT).err(), Some(C1ActiveFault::Cycle));
    value.c1_active_origin = C1ActiveOrigin::Unproven;
    value.active_windows.reserve(100);
    assert_eq!(C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).err(), Some(C1ActiveFault::Origin));
}

#[test]
fn foreign_owner_and_changed_configuration_cannot_bind_staging() {
    let mut value = manager();
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let stage = baseline.prepare_restore(GRANT).unwrap();
    let foreign = value.clone();
    assert_eq!(stage.check_target(&foreign), Err(C1ActiveFault::Owner));
    value.max_history += 1;
    assert_eq!(stage.check_target(&value), Err(C1ActiveFault::Configuration));
    value.max_history -= 1;
    value.c1_active_origin = C1ActiveOrigin::Unproven;
    assert_eq!(stage.check_target(&value), Err(C1ActiveFault::Origin));
}

#[test]
fn combined_rewind_restores_closures_growth_counters_and_original_history() {
    let mut value = manager();
    let before = image(&value);
    let history_buffer = value.history.as_slices().1.as_ptr();
    let original_topic = value.history[0].topic.as_ptr();
    let old_signal_cap = value.active_windows["grow"].accumulated_signals.capacity();
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let mut history = route(&value);
    finish(&mut value, &mut history);
    assert!(!value.active_windows.contains_key("due94"));
    assert!(!value.active_windows.contains_key("due95"));
    assert!(value.active_windows.contains_key("fresh"));
    assert!(value.active_windows["grow"].accumulated_signals.capacity() > old_signal_cap);
    assert_eq!(value.total_windows_opened, u64::MAX);
    assert_eq!(value.total_windows_resolved, u64::MAX);
    let stage = baseline.prepare_restore(GRANT).unwrap();
    history.prepare_manager_rewind(&mut value, stage).unwrap().commit_deep_thinking_only();
    assert_eq!(image(&value), before);
    assert_eq!(value.history.as_slices().1.as_ptr(), history_buffer);
    assert_eq!(value.history[0].topic.as_ptr(), original_topic);
    assert_eq!(value.total_windows_opened, u64::MAX - 1);
    assert_eq!(value.total_windows_resolved, u64::MAX - 1);
}

#[test]
fn empty_map_and_no_event_suffix_keep_history_buffer_and_baseline() {
    let mut value = DeepThinkingManager::new();
    let before = image(&value);
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let mut history = route(&value);
    step(&mut value, &mut history, 94, "absent", 0.0);
    step(&mut value, &mut history, 95, "absent", 0.0);
    history.prepare_manager_rewind(&mut value, baseline.prepare_restore(GRANT).unwrap()).unwrap().commit_deep_thinking_only();
    assert_eq!(image(&value), before);
}

#[test]
fn abandoned_combined_binding_is_terminal_without_a_partial_write() {
    let mut value = manager();
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let mut history = route(&value);
    finish(&mut value, &mut history);
    let at95 = image(&value);
    drop(history.prepare_manager_rewind(&mut value, baseline.prepare_restore(GRANT).unwrap()).unwrap());
    assert_eq!(image(&value), at95);
    assert_eq!(history.prepare_manager_rewind(&mut value, baseline.prepare_restore(GRANT).unwrap()).err(),
        Some(C1HistoryRouteFault::AbandonedRewind));
}

#[test]
fn wrong_active_source_poisons_the_combined_route_before_history_write() {
    let mut value = manager();
    let foreign = manager();
    let wrong = C1ActiveCheckpoint::capture_at_c93(&foreign, 93, GRANT).unwrap();
    let correct = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let mut history = route(&value);
    finish(&mut value, &mut history);
    let at95 = image(&value);
    let fault = C1HistoryRouteFault::History(C1HistoryFault::Active(C1ActiveFault::Owner));
    assert_eq!(history.prepare_manager_rewind(&mut value, wrong.prepare_restore(GRANT).unwrap()).err(), Some(fault));
    assert_eq!(image(&value), at95);
    assert_eq!(history.prepare_manager_rewind(&mut value, correct.prepare_restore(GRANT).unwrap()).err(), Some(fault));
}

#[test]
fn incomplete_history_never_commits_an_otherwise_valid_active_stage() {
    let mut value = manager();
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let mut history = route(&value);
    step(&mut value, &mut history, 94, "fresh", 0.2);
    let at94 = image(&value);
    assert_eq!(history.prepare_manager_rewind(&mut value, baseline.prepare_restore(GRANT).unwrap()).err(),
        Some(C1HistoryRouteFault::Phase));
    assert_eq!(image(&value), at94);
}

#[test]
fn later_staging_uses_the_immutable_baseline_not_modified_live_values() {
    let mut value = manager();
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let first = baseline.prepare_restore(GRANT).unwrap();
    value.active_windows.get_mut("grow").unwrap().topic.push_str("changed");
    value.total_windows_opened = 0;
    let second = baseline.prepare_restore(GRANT).unwrap();
    assert!(same_map(&first.map, &second.map));
    assert_eq!((first.opened, first.resolved), (second.opened, second.resolved));
    assert!(!same_map(&second.map, &value.active_windows));
}

#[test]
fn origin_guard_has_an_explicit_new_value_image_version() {
    let mut value = manager();
    let before = image(&value);
    assert_eq!(&before[..8], b"C1DTV002");
    assert_eq!(before[8], 3);
    value.c1_active_origin = C1ActiveOrigin::Unproven;
    assert_ne!(before, image(&value));
}

#[test]
fn preserved_hash_probe_and_iteration_are_diagnostics_not_layout_authority() {
    let value = manager();
    let baseline = C1ActiveCheckpoint::capture_at_c93(&value, 93, GRANT).unwrap();
    let stage = baseline.prepare_restore(GRANT).unwrap();
    let probe = |map: &Map| {
        let mut hash = map.hasher().build_hasher();
        hash.write(b"fixed diagnostic, not a secret-key proof");
        hash.finish()
    };
    assert_eq!(probe(&value.active_windows), probe(&baseline.map));
    assert_eq!(probe(&value.active_windows), probe(&stage.map));
    assert!(same_map(&value.active_windows, &stage.map));
}

// Prepared declared-control fixtures NOT_RUN. Manual NativeBounded provenance is
// synthetic. HashMap setup may obtain entropy; no RNG qualification is implied.
#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
mod deep_control_fixtures {
    use super::*;
    use crate::deep_thinking::c1_checkpoint::{C1DeepControlError as Error, C1DeepControlSizes, C1DeepThinkingImageError as ImageError};
    fn manual_manager() -> Box<DeepThinkingManager> {
        let mut active_windows=std::collections::HashMap::new();
        for (n,trigger) in [ThinkingTrigger::NoveltyChallenge,ThinkingTrigger::LawConflict,ThinkingTrigger::AmbiguousOrder,
            ThinkingTrigger::AestheticPuzzle,ThinkingTrigger::SelfModProposal].into_iter().enumerate() {
            let mut rows=Vec::with_capacity(3); rows.push(text("one",13)); rows.push(text("",7));
            let key=String::from(["k0","k1","k2","k3","k4"][n]).into_boxed_str().into_string(); assert_eq!(key.capacity(),key.len());
            active_windows.insert(key, ThinkingWindow { topic:text("saved",31),opened_cycle:n,
                planned_cycles:16,accumulated_signals:rows,current_cycle:93,minimum_signals:2,trigger });
        }
        Box::new(DeepThinkingManager { active_windows,history:std::collections::VecDeque::with_capacity(4),max_history:3,
            total_windows_opened:u64::MAX-3,total_windows_resolved:11,c1_active_origin:C1ActiveOrigin::NativeBounded })
    }
    struct Reader<'a> { bytes:&'a[u8],at:usize }
    impl<'a> Reader<'a> {
        fn take(&mut self,n:usize)->&'a[u8] { let end=self.at.checked_add(n).unwrap();let b=&self.bytes[self.at..end];self.at=end;b }
        fn byte(&mut self)->u8 {self.take(1)[0]}
        fn raw(&mut self)->u64 {u64::from_le_bytes(self.take(8).try_into().unwrap())}
        fn word(&mut self)->usize {usize::try_from(self.raw()).unwrap()}
        fn label(&mut self,tag:u8,name:&str) {assert_eq!(self.byte(),tag);let n=u16::from_le_bytes(self.take(2).try_into().unwrap()) as usize;assert_eq!(self.take(n),name.as_bytes());}
        fn string(&mut self,s:&String) {assert_eq!(self.byte(),11);assert_eq!(self.word(),s.len());assert_eq!(self.word(),s.capacity());assert_eq!(self.take(s.len()),s.as_bytes());}
        fn window(&mut self,w:&ThinkingWindow) {
            self.label(112,"ThinkingWindow");self.label(113,"topic");self.string(&w.topic);
            self.label(113,"opened_cycle");assert_eq!(self.byte(),2);assert_eq!(self.word(),w.opened_cycle);
            self.label(113,"planned_cycles");assert_eq!(self.byte(),2);assert_eq!(self.word(),w.planned_cycles);
            self.label(113,"accumulated_signals");assert_eq!(self.byte(),13);assert_eq!(self.word(),w.accumulated_signals.len());assert_eq!(self.word(),w.accumulated_signals.capacity());
            for row in &w.accumulated_signals {self.string(row);}
            self.label(113,"current_cycle");assert_eq!(self.byte(),2);assert_eq!(self.word(),w.current_cycle);
            self.label(113,"minimum_signals");assert_eq!(self.byte(),2);assert_eq!(self.word(),w.minimum_signals);
            self.label(113,"trigger");assert_eq!(self.byte(),18);assert_eq!(self.byte(),match w.trigger {
                ThinkingTrigger::NoveltyChallenge=>0,ThinkingTrigger::LawConflict=>1,ThinkingTrigger::AmbiguousOrder=>2,
                ThinkingTrigger::AestheticPuzzle=>3,ThinkingTrigger::SelfModProposal=>4 });assert_eq!(self.byte(),114);
        }
    }
    fn observe(m:&DeepThinkingManager,c:&C1ActiveCheckpoint,cycle:usize)->(Vec<u8>,Vec<usize>) {
        let s=c.current_control_sizes(m,cycle).unwrap();let mut b=vec![0xa5;s.bytes];let mut i=vec![usize::MAX;s.identity_words];
        c.current_control_frame(m,cycle,&mut b,&mut i).unwrap();(b,i)
    }
    fn decode(b:&[u8],ids:&[usize],c:&C1ActiveCheckpoint,cycle:usize) {
        let mut r=Reader{bytes:b,at:0};assert_eq!(r.take(8),b"C1ACT001");assert_eq!(r.word(),7);assert_eq!(r.word(),cycle);
        assert_eq!(r.word(),c.max_history);assert_eq!(r.raw(),c.opened);assert_eq!(r.raw(),c.resolved);assert_eq!(r.word(),c.retained_heap_bound);
        let length=r.word();let start=r.at;assert_eq!(r.byte(),20);assert_eq!(r.word(),c.map.len());assert_eq!(r.word(),c.map.capacity());
        let mut expected_ids=vec![c.owner as usize,&c.map as *const _ as usize];
        for (key,window) in &c.map {
            r.string(key);r.window(window);expected_ids.push(key.as_ptr() as usize);expected_ids.push(window.topic.as_ptr() as usize);
            expected_ids.push(window.accumulated_signals.as_ptr() as usize);
            expected_ids.extend(window.accumulated_signals.iter().map(|s|s.as_ptr() as usize));
        }
        assert_eq!(r.at-start,length);assert_eq!(r.at,b.len());assert_eq!(ids,expected_ids);
    }
    #[test]
    fn deep_controls_active_saved_graph_raw_fields_order_and_all_triggers() {
        let mut m=manual_manager();let c=C1ActiveCheckpoint::capture_at_c93(&m,93,GRANT).unwrap();
        let at93=observe(&m,&c,93);decode(&at93.0,&at93.1,&c,93);let saved_keys:Vec<_>=c.map.keys().map(|k|k.as_ptr() as usize).collect();
        for cycle in [94,95] {
            m.active_windows.clear();m.total_windows_opened=123;m.total_windows_resolved=456;
            let actual=image(&m);let frame=observe(&m,&c,cycle);decode(&frame.0,&frame.1,&c,cycle);
            assert_eq!(observe(&m,&c,cycle),frame);assert_eq!(image(&m),actual);
            assert_eq!(c.map.keys().map(|k|k.as_ptr() as usize).collect::<Vec<_>>(),saved_keys);
            assert_eq!(&frame.0[24..],&at93.0[24..]);assert_eq!(frame.1,at93.1);
        }
    }
    #[test]
    fn deep_controls_active_owner_origin_configuration_bound_and_c93_mismatch_are_pure_refusals() {
        for case in 0..6 {
            let mut m=manual_manager();let mut c=C1ActiveCheckpoint::capture_at_c93(&m,93,GRANT).unwrap();
            let sizes=c.current_control_sizes(&m,93).unwrap();let foreign=manual_manager();
            let expected=match case {
                0=>C1ActiveFault::Owner,
                1=>{m.c1_active_origin=C1ActiveOrigin::Unproven;C1ActiveFault::Origin},
                2=>{m.max_history+=1;C1ActiveFault::Configuration},
                3=>{c.retained_heap_bound+=1;C1ActiveFault::LogicalMismatch},
                4=>{m.total_windows_resolved+=1;C1ActiveFault::LogicalMismatch},
                _=>{m.active_windows.values_mut().next().unwrap().topic.push('!');C1ActiveFault::LogicalMismatch},
            };
            let native=image(&m);let bound=c.retained_heap_bound;let saved:Vec<_>=c.map.iter().map(|(k,w)|(k.clone(),w.topic.clone())).collect();
            let mut b=vec![0x5a;sizes.bytes];let mut ids=vec![123;sizes.identity_words];
            let target=if case==0 {&*foreign} else {&*m};
            assert_eq!(c.current_control_frame(target,93,&mut b,&mut ids).err(),Some(Error::Active(expected)));
            assert!(b.iter().all(|v|*v==0x5a));assert!(ids.iter().all(|v|*v==123));assert_eq!(image(&m),native);
            assert_eq!(c.retained_heap_bound,bound);assert_eq!(c.map.iter().map(|(k,w)|(k.clone(),w.topic.clone())).collect::<Vec<_>>(),saved);
        }
    }
    #[test]
    fn deep_controls_active_exact_lanes_and_invalid_cycle_preserve_sentinels() {
        let m=manual_manager();let c=C1ActiveCheckpoint::capture_at_c93(&m,93,GRANT).unwrap();let size=c.current_control_sizes(&m,93).unwrap();
        let before=observe(&m,&c,93);
        for (n,k) in [(size.bytes-1,size.identity_words),(size.bytes+1,size.identity_words),
            (size.bytes,size.identity_words-1),(size.bytes,size.identity_words+1)] {
            let mut b=vec![0x5a;n];let mut ids=vec![123;k];
            assert_eq!(c.current_control_frame(&m,93,&mut b,&mut ids).err(),Some(Error::Image(ImageError::LengthMismatch)));
            assert!(b.iter().all(|v|*v==0x5a));assert!(ids.iter().all(|v|*v==123));
        }
        let mut b=vec![0x5a;size.bytes];let mut ids=vec![123;size.identity_words];
        assert_eq!(c.current_control_frame(&m,96,&mut b,&mut ids).err(),Some(Error::Active(C1ActiveFault::Cycle)));
        assert!(b.iter().all(|v|*v==0x5a));assert!(ids.iter().all(|v|*v==123));assert_eq!(observe(&m,&c,93),before);
    }
    #[test]
    fn deep_controls_shared_checked_budget_overflow_and_exact_cursor_without_large_allocation() {
        use crate::deep_thinking::c1_checkpoint::control_frame::{Count,Slice,Sink};
        let cap=C1DeepControlSizes{bytes:200_000_000,identity_words:0};
        assert_eq!(cap.checked_add(C1DeepControlSizes{bytes:1,identity_words:0}).err(),Some(ImageError::Budget));
        assert_eq!(C1DeepControlSizes{bytes:0,identity_words:usize::MAX}.checked_add(C1DeepControlSizes{bytes:0,identity_words:0}).err(),Some(ImageError::Overflow));
        assert_eq!(C1DeepControlSizes{bytes:usize::MAX,identity_words:0}.checked_add(C1DeepControlSizes{bytes:1,identity_words:0}).err(),Some(ImageError::Overflow));
        let mut count=Count::new();count.append(&[7,8]).unwrap();count.identity(42).unwrap();let size=count.sizes();
        assert_eq!(size,C1DeepControlSizes{bytes:2,identity_words:1});
        let mut b=[0x5a;2];let mut ids=[123;1];
        let mut out=Slice::new(&mut b,&mut ids,size).unwrap();out.append(&[7,8]).unwrap();out.identity(42).unwrap();
        assert_eq!(out.append(&[9]).err(),Some(ImageError::LengthMismatch));
        assert_eq!(out.identity(43).err(),Some(ImageError::LengthMismatch));
        let frame=out.finish().unwrap();assert_eq!(frame.bytes,[7,8]);assert_eq!(frame.identities,[42]);
        let mut b=[0;2];let mut ids=[0;1];let out=Slice::new(&mut b,&mut ids,size).unwrap();
        assert_eq!(out.finish().err().unwrap(),ImageError::LengthMismatch);
    }
}
