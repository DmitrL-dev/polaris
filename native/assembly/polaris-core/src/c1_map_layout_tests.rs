//! C1 map-layout probes. PREPARED_UNEXECUTED; not checkpoint or sham evidence.
//! Intended for an in-crate #[cfg(all(test, feature = "c1-replay-v1"))] module.

use crate::cell_assemblies::{Assembly, CellAssemblies};
use crate::content_memory::ContentMemory;
use crate::curiosity_decay::{CuriosityDecay, TopicFamiliarity};
use crate::deep_thinking::{DeepThinkingManager, ThinkingTrigger, ThinkingWindow};
use crate::meta_reflection::MetaReflection;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hash, Hasher};

fn map_order<K: Clone, V: Clone>(map: &HashMap<K, V>) -> Vec<(K, V)> {
    map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn set_order(set: &HashSet<u64>) -> Vec<u64> {
    set.iter().copied().collect()
}

fn hash_probe<S: BuildHasher, K: Hash>(builder: &S, key: &K) -> u64 {
    let mut hasher = builder.build_hasher();
    key.hash(&mut hasher);
    hasher.finish()
}

fn window_state(win: &ThinkingWindow) -> (String, usize, usize, Vec<String>, usize, usize, ThinkingTrigger) {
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

fn assembly_state(assembly: &Assembly) -> (u64, Vec<usize>, u64, usize, usize) {
    (
        assembly.id,
        assembly.neuron_indices.clone(),
        assembly.fire_count,
        assembly.first_fired_cycle,
        assembly.last_fired_cycle,
    )
}

fn assemblies_order(value: &CellAssemblies) -> Vec<(u64, (u64, Vec<usize>, u64, usize, usize))> {
    value.assemblies.iter().map(|(&key, entry)| (key, assembly_state(entry))).collect()
}

fn topic_state(topic: &TopicFamiliarity) -> (u64, String, u32, usize, u32) {
    (
        topic.topic_hash,
        topic.label.clone(),
        topic.exposure_count,
        topic.last_seen_cycle,
        topic.familiarity.to_bits(),
    )
}

#[test]
fn empty_singleton_and_allocated_empty_clone_then_insert() {
    let mut singleton = HashMap::<u64, u64>::new();
    let mut singleton_clone = singleton.clone();
    assert_eq!(singleton.capacity(), 0);
    assert_eq!(singleton_clone.capacity(), 0);
    singleton_clone.insert(7, 11);
    singleton.insert(7, 11);
    assert_eq!(singleton_clone.get(&7), Some(&11));
    assert_eq!(map_order(&singleton), map_order(&singleton_clone));
    assert_eq!(singleton.capacity(), singleton_clone.capacity());

    let allocated = HashMap::<u64, u64>::with_capacity(16);
    let mut allocated_clone = allocated.clone();
    assert!(allocated.capacity() > 0);
    assert_eq!(allocated.capacity(), allocated_clone.capacity());
    assert_eq!(hash_probe(allocated.hasher(), &7_u64), hash_probe(allocated_clone.hasher(), &7_u64));
    let mut original = allocated;
    for key in [7, 4, 19, 1] {
        original.insert(key, key + 1);
        allocated_clone.insert(key, key + 1);
    }
    assert_eq!(map_order(&original), map_order(&allocated_clone));
    assert_eq!(original.capacity(), allocated_clone.capacity());
}

#[test]
fn integer_map_churn_clone_keeps_order_and_future_transition() {
    let mut left = HashMap::<u64, u64>::new();
    for key in 0..40 {
        left.insert(key, key * 3);
    }
    for key in [2, 5, 7, 11, 29] {
        left.remove(&key);
    }
    let mut right = left.clone();
    assert_eq!(left, right);
    assert_eq!(left.capacity(), right.capacity());
    assert_eq!(map_order(&left), map_order(&right));
    for key in [0_u64, 2, 5, 39, 41] {
        assert_eq!(hash_probe(left.hasher(), &key), hash_probe(right.hasher(), &key));
    }
    for key in [41, 42, 43, 44, 45, 46] {
        left.insert(key, key * 3);
        right.insert(key, key * 3);
    }
    left.remove(&9);
    right.remove(&9);
    assert_eq!(left, right);
    assert_eq!(left.capacity(), right.capacity());
    assert_eq!(map_order(&left), map_order(&right));
}

#[test]
fn string_map_churn_clone_keeps_order_and_future_transition() {
    let mut left = HashMap::<String, String>::new();
    for key in 0..24 {
        left.insert(format!("key-{key}"), format!("value-{key}"));
    }
    for key in [2, 5, 11] {
        left.remove(&format!("key-{key}"));
    }
    let mut right = left.clone();
    assert_eq!(left, right);
    assert_eq!(left.capacity(), right.capacity());
    assert_eq!(map_order(&left), map_order(&right));
    let probe = String::from("key-19");
    assert_eq!(hash_probe(left.hasher(), &probe), hash_probe(right.hasher(), &probe));
    for key in 24..30 {
        let pair = (format!("key-{key}"), format!("value-{key}"));
        left.insert(pair.0.clone(), pair.1.clone());
        right.insert(pair.0, pair.1);
    }
    assert_eq!(left, right);
    assert_eq!(left.capacity(), right.capacity());
    assert_eq!(map_order(&left), map_order(&right));
}

#[test]
fn set_clone_preserves_first_victim_and_continuation() {
    let mut left = HashSet::<u64>::new();
    for key in 0..20 {
        left.insert(key);
    }
    for key in [1, 3, 7, 13] {
        left.remove(&key);
    }
    let mut right = left.clone();
    assert_eq!(left, right);
    assert_eq!(left.capacity(), right.capacity());
    assert_eq!(set_order(&left), set_order(&right));
    assert_eq!(hash_probe(left.hasher(), &9_u64), hash_probe(right.hasher(), &9_u64));
    for key in [21, 22, 23] {
        let left_victim = left.iter().next().copied();
        let right_victim = right.iter().next().copied();
        assert_eq!(left_victim, right_victim);
        left.remove(&left_victim.expect("nonempty"));
        right.remove(&right_victim.expect("nonempty"));
        left.insert(key);
        right.insert(key);
        assert_eq!(set_order(&left), set_order(&right));
        assert_eq!(left.capacity(), right.capacity());
    }
}

#[derive(Clone, Debug, Default)]
struct ConstantBuildHasher;

#[derive(Default)]
struct ConstantHasher;

impl Hasher for ConstantHasher {
    fn finish(&self) -> u64 { 0 }
    fn write(&mut self, _bytes: &[u8]) {}
}

impl BuildHasher for ConstantBuildHasher {
    type Hasher = ConstantHasher;
    fn build_hasher(&self) -> Self::Hasher { ConstantHasher }
}

#[test]
fn colliding_reconstruction_has_equal_values_but_different_order() {
    let mut forward = HashMap::<u64, u64, ConstantBuildHasher>::with_capacity_and_hasher(64, ConstantBuildHasher);
    for key in 0..24 {
        forward.insert(key, key + 1);
    }
    // A long collision cluster with internal removals addresses deleted slots.
    for key in [7, 8, 9] { forward.remove(&key); }
    let mut retained = forward.clone();
    for key in 30..36 {
        assert_eq!(forward.capacity(), retained.capacity());
        assert_eq!(forward.keys().copied().collect::<Vec<_>>(), retained.keys().copied().collect::<Vec<_>>());
        forward.insert(key, key + 1);
        retained.insert(key, key + 1);
        let victim = *forward.keys().next().expect("nonempty");
        assert_eq!(retained.keys().next(), Some(&victim));
        forward.remove(&victim);
        retained.remove(&victim);
    }
    assert_eq!(forward.keys().copied().collect::<Vec<_>>(), retained.keys().copied().collect::<Vec<_>>());
    let pairs: Vec<_> = forward.iter().map(|(&key, &value)| (key, value)).collect();
    let mut reverse = HashMap::<u64, u64, ConstantBuildHasher>::with_capacity_and_hasher(64, ConstantBuildHasher);
    for (key, value) in pairs.into_iter().rev() { reverse.insert(key, value); }
    assert_eq!(forward, reverse);
    let forward_order: Vec<u64> = forward.keys().copied().collect();
    let reverse_order: Vec<u64> = reverse.keys().copied().collect();
    assert_ne!(forward_order, reverse_order, "negative-control layout did not diverge");
}

#[test]
fn deep_thinking_clone_keeps_close_and_history_order() {
    let mut left = DeepThinkingManager::new();
    left.max_history = 2;
    let mut ignored_events = Vec::new();
    for topic in ["alpha", "beta", "gamma"] {
        assert!(left.open_window_deferred(
            topic.to_owned(), 4, 99, ThinkingTrigger::NoveltyChallenge, 90, &mut ignored_events,
        ));
    }
    let mut right = left.clone();
    let left_before: Vec<_> = left.c1_test_active_windows().iter().map(|(key, win)| (key.clone(), window_state(win))).collect();
    let right_before: Vec<_> = right.c1_test_active_windows().iter().map(|(key, win)| (key.clone(), window_state(win))).collect();
    assert_eq!(left_before, right_before);
    let mut left_events = Vec::new();
    let mut right_events = Vec::new();
    let left_closed: Vec<_> = left.tick_deferred(94, &mut left_events).iter().map(window_state).collect();
    let right_closed: Vec<_> = right.tick_deferred(94, &mut right_events).iter().map(window_state).collect();
    assert_eq!(left_closed, right_closed);
    assert_eq!(left.history.iter().map(window_state).collect::<Vec<_>>(),
               right.history.iter().map(window_state).collect::<Vec<_>>());
    assert_eq!(left.total_windows_resolved, right.total_windows_resolved);
    assert_eq!(left.total_windows_opened, right.total_windows_opened);
    assert_eq!(left.max_history, right.max_history);
    assert_eq!(left.c1_test_active_windows().capacity(), right.c1_test_active_windows().capacity());
    assert!(left.c1_test_active_windows().is_empty() && right.c1_test_active_windows().is_empty());
    assert_eq!(left.history.len(), 2);
    // Event construction reads SystemTime; timestamps are intentionally not compared.
    // This fixture does not verify the external clock or I/O gate.
}

#[test]
fn assembly_tied_eviction_clone_keeps_future_table_state() {
    let mut left = CellAssemblies::new();
    left.max_assemblies = 2;
    left.min_observations = 1;
    left.fire_threshold = 0.5;
    assert!(left.observe(1, &[1.0, 1.0, 0.0, 0.0]).is_some());
    assert!(left.observe(1, &[0.0, 1.0, 1.0, 0.0]).is_some());
    let mut right = left.clone();
    assert_eq!(assemblies_order(&left), assemblies_order(&right));
    assert_eq!(left.pending_counts, right.pending_counts);
    assert_eq!(map_order(&left.pending_counts), map_order(&right.pending_counts));
    assert_eq!(left.observe(2, &[0.0, 0.0, 1.0, 1.0]),
               right.observe(2, &[0.0, 0.0, 1.0, 1.0]));
    assert_eq!(assemblies_order(&left), assemblies_order(&right));
    assert_eq!(left.assemblies.len(), 2);
    assert_eq!(left.next_id, right.next_id);
    assert_eq!(map_order(&left.pending_counts), map_order(&right.pending_counts));
    assert_eq!(left.assemblies.capacity(), right.assemblies.capacity());
    assert_eq!(left.pending_counts.capacity(), right.pending_counts.capacity());
    assert_eq!(left.fire_threshold.to_bits(), right.fire_threshold.to_bits());
    assert_eq!(left.min_observations, right.min_observations);
    assert_eq!(left.max_assemblies, right.max_assemblies);
}

#[test]
fn curiosity_tied_eviction_and_novel_order_survive_clone() {
    let mut left = CuriosityDecay::new();
    left.max_topics = 2;
    left.expose(90, "alpha");
    left.expose(90, "beta");
    let mut right = left.clone();
    let before_left: Vec<_> = left.topics.iter().map(|(&key, entry)| (key, topic_state(entry))).collect();
    let before_right: Vec<_> = right.topics.iter().map(|(&key, entry)| (key, topic_state(entry))).collect();
    assert_eq!(before_left, before_right);
    left.expose(94, "gamma");
    right.expose(94, "gamma");
    let after_left: Vec<_> = left.topics.iter().map(|(&key, entry)| (key, topic_state(entry))).collect();
    let after_right: Vec<_> = right.topics.iter().map(|(&key, entry)| (key, topic_state(entry))).collect();
    assert_eq!(after_left, after_right);
    assert_eq!(left.topics.len(), 2);
    assert_eq!(left.topics.capacity(), right.topics.capacity());
    assert_eq!(left.max_topics, right.max_topics);
    assert_eq!(left.decay_rate_per_cycle.to_bits(), right.decay_rate_per_cycle.to_bits());
    assert_eq!(left.growth_per_exposure.to_bits(), right.growth_per_exposure.to_bits());
    assert_eq!(left.novel_topics(2).iter().map(|t| topic_state(t)).collect::<Vec<_>>(),
               right.novel_topics(2).iter().map(|t| topic_state(t)).collect::<Vec<_>>());
}

#[test]
fn meta_reflection_tied_uses_keeps_dominant_and_intervention() {
    let mut left = MetaReflection::new();
    for cycle in 0..5 {
        left.observe(cycle, "stuck".to_owned(), false);
        left.observe(cycle, "healthy".to_owned(), true);
    }
    let right = left.clone();
    assert_eq!(
        left.stats.iter().map(|(key, value)| (key.clone(), value.uses, value.successes, value.failures)).collect::<Vec<_>>(),
        right.stats.iter().map(|(key, value)| (key.clone(), value.uses, value.successes, value.failures)).collect::<Vec<_>>(),
    );
    assert_eq!(left.dominant_pattern().map(|(name, _)| name),
               right.dominant_pattern().map(|(name, _)| name));
    assert_eq!(left.intervene_if_stuck(), right.intervene_if_stuck());
    assert_eq!(left.stats.capacity(), right.stats.capacity());
    assert_eq!(left.traces.iter().map(|t| (t.cycle, &t.pattern, t.success)).collect::<Vec<_>>(),
               right.traces.iter().map(|t| (t.cycle, &t.pattern, t.success)).collect::<Vec<_>>());
    assert_eq!(left.max_traces, right.max_traces);
    assert_eq!(left.intervention_threshold.to_bits(), right.intervention_threshold.to_bits());
    assert_eq!(left.min_uses_for_intervention, right.min_uses_for_intervention);
}

#[test]
fn content_memory_file_url_eviction_and_duplicates_survive_clone() {
    let mut left = ContentMemory::new();
    left.max_size = 2;
    for content in ["file-a", "file-b"] {
        assert!(left.record_completed_file(content));
    }
    for url in ["url-a", "url-b"] {
        assert!(!left.has_seen_url(url));
    }
    let mut right = left.clone();
    assert_eq!(set_order(&left.file_content_hashes), set_order(&right.file_content_hashes));
    assert_eq!(set_order(&left.url_hashes), set_order(&right.url_hashes));
    assert_eq!(left.record_completed_file("file-c"), right.record_completed_file("file-c"));
    assert_eq!(left.has_seen_url("url-c"), right.has_seen_url("url-c"));
    assert_eq!(left.check_recorded_file("file-c"), right.check_recorded_file("file-c"));
    assert_eq!(left.has_seen_url("url-c"), right.has_seen_url("url-c"));
    assert_eq!(set_order(&left.file_content_hashes), set_order(&right.file_content_hashes));
    assert_eq!(set_order(&left.url_hashes), set_order(&right.url_hashes));
    assert_eq!(left.total_files_seen, right.total_files_seen);
    assert_eq!(left.total_urls_seen, right.total_urls_seen);
    assert_eq!(left.total_duplicates_skipped, right.total_duplicates_skipped);
    assert_eq!(left.file_content_hashes.capacity(), right.file_content_hashes.capacity());
    assert_eq!(left.url_hashes.capacity(), right.url_hashes.capacity());
    assert_eq!(left.max_size, right.max_size);
}
