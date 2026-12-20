//! LC09 regressions on the real CPU-full reflection batch.
//!
//! Run only these selected library tests from a fresh, empty process CWD on
//! Linux. The real Organism constructor attempts a relative `polaris_home/`
//! antibody-library read. The original four cases keep prediction error below
//! the thinking-window opening threshold and active windows empty. The added
//! event cases seed active windows in memory and capture actual deferred event
//! delivery through a per-invocation sink, without using the default file writer.
//! None of these direct-batch tests establishes whole-cycle containment.

use super::{Organism, ReflectionBatchFailure, ReflectionDiagnostic, ReflectionFailurePhase, ReflectionOrganFailure};
use crate::crystal_density::CrystalDensity;
use crate::deep_thinking::{DeepThinkingManager, ThinkingTrigger, ThinkingWindow};
use crate::meta_reflection::{MetaReflection, PatternStats, ReasoningTrace};
use crate::qualia_density::QualiaDensity;
use crate::working_memory::WorkingMemory;
use ndarray::Array1;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

const DIMENSION: usize = 16;
const CONCEPT: u32 = 27;

// The launcher supplies an empty disposable CWD. Check it without changing
// global CWD/environment or creating a fixture directory from inside a test.
struct FixtureCwd {
    directory: PathBuf,
    entries: Vec<OsString>,
}

impl FixtureCwd {
    fn new() -> Self {
        assert!(cfg!(target_os = "linux"), "this fixture's path isolation is reviewed for Linux only");
        Self::assert_external_paths_absent();
        let entries = Self::entries();
        assert!(entries.is_empty(), "launch the selected test binary from a fresh empty CWD");
        Self {
            directory: std::env::current_dir().expect("fixture CWD"),
            entries,
        }
    }

    fn entries() -> Vec<OsString> {
        let mut entries: Vec<_> = std::fs::read_dir(".")
            .expect("read fixture CWD")
            .map(|entry| entry.expect("fixture directory entry").file_name())
            .collect();
        entries.sort();
        entries
    }

    fn assert_external_paths_absent() {
        for name in [crate::polaris_path!("state/antibodies"), crate::polaris_path!("state"), crate::polaris_path!("state/deep_thinking.log")] {
            assert!(!Path::new(name).try_exists().expect("inspect fixture isolation path"),
                "fixture must not read a preexisting library or create a diagnostic path: {name}");
        }
    }

    fn assert_unchanged(&self) {
        assert_eq!(std::env::current_dir().expect("fixture CWD"), self.directory);
        Self::assert_external_paths_absent();
        assert_eq!(Self::entries(), self.entries, "reflection fixture must not create CWD entries");
    }
}

// Snapshots are named, complete owned-state comparisons, not Debug strings or
// whole-Organism comparisons. Every float is compared by bits. Exhaustive
// destructuring makes an added participant field require a snapshot update.
#[derive(Debug, PartialEq, Eq)]
struct WorkingMemorySnapshot {
    d_model: usize,
    n_slots: usize,
    slots: Vec<Vec<u32>>,
    usage: Vec<u32>,
    decay_rate: u32,
}

impl From<&WorkingMemory> for WorkingMemorySnapshot {
    fn from(memory: &WorkingMemory) -> Self {
        let WorkingMemory { d_model, n_slots, slots, usage, decay_rate } = memory;
        Self {
            d_model: *d_model,
            n_slots: *n_slots,
            slots: slots.iter().map(|slot| slot.iter().map(|v| v.to_bits()).collect()).collect(),
            usage: usage.iter().map(|v| v.to_bits()).collect(),
            decay_rate: decay_rate.to_bits(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct QualiaDensitySnapshot {
    upper: Vec<u32>,
    cycles_since_projection: u64,
    total_updates: u64,
}

impl From<&QualiaDensity> for QualiaDensitySnapshot {
    fn from(density: &QualiaDensity) -> Self {
        let QualiaDensity { upper, cycles_since_projection, total_updates } = density;
        Self {
            upper: upper.iter().map(|v| v.to_bits()).collect(),
            cycles_since_projection: *cycles_since_projection,
            total_updates: *total_updates,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct MetaReflectionSnapshot {
    traces: Vec<(usize, String, bool)>,
    stats: BTreeMap<String, (u32, u32, u32)>,
    max_traces: usize,
    intervention_threshold: u32,
    min_uses_for_intervention: u32,
}

impl From<&MetaReflection> for MetaReflectionSnapshot {
    fn from(reflection: &MetaReflection) -> Self {
        let MetaReflection {
            traces, stats, max_traces, intervention_threshold, min_uses_for_intervention,
        } = reflection;
        Self {
            traces: traces.iter().map(|trace| {
                let ReasoningTrace { cycle, pattern, success } = trace;
                (*cycle, pattern.clone(), *success)
            }).collect(),
            stats: stats.iter().map(|(pattern, stats)| {
                let PatternStats { uses, successes, failures } = stats;
                (pattern.clone(), (*uses, *successes, *failures))
            }).collect(),
            max_traces: *max_traces,
            intervention_threshold: intervention_threshold.to_bits(),
            min_uses_for_intervention: *min_uses_for_intervention,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CrystalDensitySnapshot {
    density_ema: u32,
    concept_density_ema: u32,
    last_substrate_bytes: u64,
    last_eurekas: usize,
    last_concepts: usize,
    last_observation_cycle: usize,
    ema_alpha: u32,
    observations: u64,
    trend: i32,
}

impl From<&CrystalDensity> for CrystalDensitySnapshot {
    fn from(density: &CrystalDensity) -> Self {
        let CrystalDensity {
            density_ema, concept_density_ema, last_substrate_bytes, last_eurekas,
            last_concepts, last_observation_cycle, ema_alpha, observations, trend,
        } = density;
        Self {
            density_ema: density_ema.to_bits(),
            concept_density_ema: concept_density_ema.to_bits(),
            last_substrate_bytes: *last_substrate_bytes,
            last_eurekas: *last_eurekas,
            last_concepts: *last_concepts,
            last_observation_cycle: *last_observation_cycle,
            ema_alpha: ema_alpha.to_bits(),
            observations: *observations,
            trend: *trend,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ThinkingWindowSnapshot {
    topic: String,
    opened_cycle: usize,
    planned_cycles: usize,
    accumulated_signals: Vec<String>,
    current_cycle: usize,
    minimum_signals: usize,
    trigger: ThinkingTrigger,
}

impl From<&ThinkingWindow> for ThinkingWindowSnapshot {
    fn from(window: &ThinkingWindow) -> Self {
        let ThinkingWindow {
            topic, opened_cycle, planned_cycles, accumulated_signals, current_cycle,
            minimum_signals, trigger,
        } = window;
        Self {
            topic: topic.clone(),
            opened_cycle: *opened_cycle,
            planned_cycles: *planned_cycles,
            accumulated_signals: accumulated_signals.clone(),
            current_cycle: *current_cycle,
            minimum_signals: *minimum_signals,
            trigger: *trigger,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct DeepThinkingSnapshot {
    active_windows: BTreeMap<String, ThinkingWindowSnapshot>,
    history: Vec<ThinkingWindowSnapshot>,
    max_history: usize,
    total_windows_opened: u64,
    total_windows_resolved: u64,
}

impl From<&DeepThinkingManager> for DeepThinkingSnapshot {
    fn from(thinking: &DeepThinkingManager) -> Self {
        #[cfg(not(feature = "c1-replay-v1"))]
        let DeepThinkingManager {
            active_windows, history, max_history, total_windows_opened, total_windows_resolved,
        } = thinking;
        #[cfg(feature = "c1-replay-v1")]
        let (active_windows, history, max_history, total_windows_opened, total_windows_resolved) = (
            thinking.c1_test_active_windows(), &thinking.history, &thinking.max_history,
            &thinking.total_windows_opened, &thinking.total_windows_resolved,
        );
        Self {
            active_windows: active_windows.iter().map(|(topic, window)| {
                (topic.clone(), ThinkingWindowSnapshot::from(window))
            }).collect(),
            history: history.iter().map(ThinkingWindowSnapshot::from).collect(),
            max_history: *max_history,
            total_windows_opened: *total_windows_opened,
            total_windows_resolved: *total_windows_resolved,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ReflectionSnapshot {
    working_memory: Option<WorkingMemorySnapshot>,
    qualia_density: Option<QualiaDensitySnapshot>,
    meta_reflection: Option<MetaReflectionSnapshot>,
    crystal_density: Option<CrystalDensitySnapshot>,
    deep_thinking: Option<DeepThinkingSnapshot>,
}

impl From<&Organism> for ReflectionSnapshot {
    fn from(organism: &Organism) -> Self {
        Self {
            working_memory: organism.working_memory.as_ref().map(WorkingMemorySnapshot::from),
            qualia_density: organism.qualia_density.as_ref().map(QualiaDensitySnapshot::from),
            meta_reflection: organism.meta_reflection.as_ref().map(MetaReflectionSnapshot::from),
            crystal_density: organism.crystal_density.as_ref().map(CrystalDensitySnapshot::from),
            deep_thinking: organism.deep_thinking.as_ref().map(DeepThinkingSnapshot::from),
        }
    }
}

fn in_local_pool(test: impl FnOnce() + Send) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("LC09 local Rayon pool")
        .install(test);
}

fn fixture() -> Organism {
    let mut organism = Organism::new(DIMENSION, 4, 1000.0, 1500.0);
    organism.cell.h = Array1::from_iter((0..DIMENSION).map(|i| {
        let magnitude = (i + 1) as f32 / 32.0;
        if i % 2 == 0 { magnitude } else { -magnitude }
    }));
    organism.cell.prediction_error = 0.05;
    organism.cycle = 41;
    organism.total_eurekas = 7;
    assert!(organism.cell.h.iter().all(|value| value.is_finite()));
    assert!(organism.deep_thinking.is_none());
    organism
}

fn populate_participants(organism: &mut Organism) {
    let mut memory = WorkingMemory::new(DIMENSION, 1);
    memory.decay_rate = 0.875;
    organism.working_memory = Some(memory);

    let mut density = QualiaDensity::from_scalar_qualia(&[0.4; 8]);
    density.set(0, 1, 0.125);
    density.cycles_since_projection = 13;
    density.total_updates = 113;
    organism.qualia_density = Some(density);

    let mut reflection = MetaReflection::new();
    reflection.max_traces = 7;
    reflection.intervention_threshold = 0.25;
    reflection.min_uses_for_intervention = 4;
    reflection.observe(7, "prior_success".into(), true);
    reflection.observe(11, "prior_failure".into(), false);
    organism.meta_reflection = Some(reflection);

    let mut crystal = CrystalDensity::new();
    crystal.ema_alpha = 0.125;
    crystal.observe(7, 4096, 9, 3);
    crystal.observe(11, 12_288, 13, 5);
    organism.crystal_density = Some(crystal);

    // Seed real completed history directly. Calling open_window/tick to prepare
    // it would invoke the production file writer before the batch under test.
    let mut thinking = DeepThinkingManager::new();
    thinking.max_history = 5;
    thinking.total_windows_opened = 4;
    thinking.total_windows_resolved = 4;
    thinking.history.push_back(ThinkingWindow {
        topic: "prior_completed_topic".into(),
        opened_cycle: 17,
        planned_cycles: 8,
        accumulated_signals: vec!["prior_signal_a".into(), "prior_signal_b".into()],
        current_cycle: 25,
        minimum_signals: 2,
        trigger: ThinkingTrigger::LawConflict,
    });
    assert!(thinking.c1_test_active_windows().is_empty());
    organism.deep_thinking = Some(thinking);
}

fn make_natural_working_memory_fault(organism: &mut Organism) {
    let memory = organism.working_memory.get_or_insert_with(|| WorkingMemory::new(DIMENSION, 1));
    memory.usage.clear();
    assert_eq!(memory.d_model, organism.cell.h.len());
    assert_eq!(memory.n_slots, 1);
    assert_eq!(memory.slots.len(), 1);
    assert_eq!(memory.slots[0].len(), DIMENSION);
    assert!(memory.slots[0].iter().all(|value| *value == 0.0));
    assert_ne!(memory.slots[0], organism.cell.h);
    assert!(memory.usage.is_empty());
}

#[test]
fn lc09_reflection_fault_preserves_populated_participants() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = fixture();
        populate_participants(&mut organism);
        make_natural_working_memory_fault(&mut organism);
        let before = ReflectionSnapshot::from(&organism);

        assert_eq!(organism.tick_movein_b2_reflection_parallel(CONCEPT),
            Err(ReflectionBatchFailure { failed_organs: vec![ReflectionOrganFailure {
                organ: "working_memory", phase: ReflectionFailurePhase::Transition,
            }] }));

        cwd.assert_unchanged();
        assert_eq!(ReflectionSnapshot::from(&organism), before,
            "a caught working-memory panic must reject the complete reflection batch");
    });
}

#[test]
fn lc09_reflection_fault_preserves_absent_siblings() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = fixture();
        make_natural_working_memory_fault(&mut organism);
        let before = ReflectionSnapshot::from(&organism);
        assert!(before.qualia_density.is_none());
        assert!(before.meta_reflection.is_none());
        assert!(before.crystal_density.is_none());
        assert!(before.deep_thinking.is_none());

        assert_eq!(organism.tick_movein_b2_reflection_parallel(CONCEPT),
            Err(ReflectionBatchFailure { failed_organs: vec![ReflectionOrganFailure {
                organ: "working_memory", phase: ReflectionFailurePhase::Transition,
            }] }));

        cwd.assert_unchanged();
        assert_eq!(ReflectionSnapshot::from(&organism), before,
            "failed candidate initialization must leave live sibling options absent");
    });
}

#[test]
fn lc09_reflection_healthy_initializes_and_commits() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = fixture();
        let before = ReflectionSnapshot::from(&organism);
        assert_eq!(before, ReflectionSnapshot {
            working_memory: None, qualia_density: None, meta_reflection: None,
            crystal_density: None, deep_thinking: None,
        });
        let input = organism.cell.h.clone();
        let qualia = organism.qualia.as_array();

        organism.tick_movein_b2_reflection_parallel(CONCEPT).expect("healthy reflection commit");

        cwd.assert_unchanged();
        let memory = organism.working_memory.as_ref().expect("working memory committed");
        assert_eq!(memory.d_model, DIMENSION);
        assert_eq!(memory.n_slots, 8);
        assert_eq!(memory.slots.len(), 8);
        assert_eq!(memory.usage.len(), 8);
        assert_eq!(memory.slots.iter().filter(|slot| **slot == input).count(), 1);
        assert_eq!(memory.usage.iter().filter(|&&usage| usage == memory.decay_rate).count(), 1);
        assert!(memory.slots.iter().flat_map(|slot| slot.iter()).all(|value| value.is_finite()));
        let density = organism.qualia_density.as_ref().expect("qualia density committed");
        assert_eq!(density.total_updates, 1);
        assert_eq!(density.cycles_since_projection, 1);
        assert_eq!(density.diagonal(), qualia);
        let reflection = organism.meta_reflection.as_ref().expect("meta reflection committed");
        assert_eq!(reflection.traces.len(), 1);
        assert_eq!(reflection.traces[0].cycle, 41);
        assert_eq!(reflection.traces[0].pattern, "concept_27");
        assert!(!reflection.traces[0].success);
        assert_eq!(reflection.stats["concept_27"].uses, 1);
        assert_eq!(reflection.stats["concept_27"].failures, 1);
        let crystal = organism.crystal_density.as_ref().expect("crystal density committed");
        assert_eq!(crystal.observations, 1);
        assert_eq!(crystal.last_observation_cycle, 41);
        assert_eq!(crystal.last_substrate_bytes, 8192);
        assert_eq!(crystal.last_eurekas, 7);
        assert_eq!(crystal.last_concepts, 0);
        assert!(crystal.density_ema.is_finite());
        assert!(crystal.concept_density_ema.is_finite());
        assert_eq!(DeepThinkingSnapshot::from(organism.deep_thinking.as_ref().expect("deep thinking committed")),
            DeepThinkingSnapshot::from(&DeepThinkingManager::new()));
        assert_eq!(organism.cycle, 41, "a direct batch is not a full cycle");
        assert_eq!(organism.cell.h, input);
    });
}

#[test]
fn lc09_reflection_healthy_repeated_batches_preserve_history() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = fixture();
        populate_participants(&mut organism);
        let before = ReflectionSnapshot::from(&organism);
        let old_traces = &before.meta_reflection.as_ref().unwrap().traces;

        organism.tick_movein_b2_reflection_parallel(CONCEPT).expect("healthy reflection commit");
        organism.cycle = 42;
        organism.cell.h.mapv_inplace(|value| -value * 0.5);
        let second_input = organism.cell.h.clone();
        organism.tick_movein_b2_reflection_parallel(CONCEPT + 1).expect("second healthy reflection commit");

        cwd.assert_unchanged();
        let after = ReflectionSnapshot::from(&organism);
        let memory = organism.working_memory.as_ref().unwrap();
        assert_eq!(memory.slots, vec![second_input]);
        assert_eq!(memory.usage, vec![0.875]);
        assert_eq!(memory.decay_rate, 0.875);
        let density = organism.qualia_density.as_ref().unwrap();
        assert_eq!(density.total_updates, 115);
        assert_eq!(density.cycles_since_projection, 15);
        assert!(density.upper.iter().all(|value| value.is_finite()));
        let reflection = after.meta_reflection.as_ref().unwrap();
        assert_eq!(&reflection.traces[..old_traces.len()], old_traces.as_slice());
        assert_eq!(reflection.traces.len(), old_traces.len() + 2);
        assert_eq!(reflection.traces[2], (41, "concept_27".into(), false));
        assert_eq!(reflection.traces[3], (42, "concept_28".into(), false));
        for (pattern, stats) in &before.meta_reflection.as_ref().unwrap().stats {
            assert_eq!(reflection.stats.get(pattern), Some(stats));
        }
        assert_eq!(reflection.stats["concept_27"], (1, 0, 1));
        assert_eq!(reflection.stats["concept_28"], (1, 0, 1));
        assert_eq!(reflection.max_traces, 7);
        assert_eq!(reflection.intervention_threshold, 0.25f32.to_bits());
        assert_eq!(reflection.min_uses_for_intervention, 4);
        let crystal = organism.crystal_density.as_ref().unwrap();
        assert_eq!(crystal.observations, 4);
        assert_eq!(crystal.last_observation_cycle, 42);
        assert_eq!(crystal.last_substrate_bytes, 8192);
        assert_eq!(crystal.last_eurekas, 7);
        assert_eq!(crystal.last_concepts, 0);
        assert_eq!(crystal.ema_alpha, 0.125);
        assert!(crystal.density_ema.is_finite());
        assert!(crystal.concept_density_ema.is_finite());
        assert_eq!(after.deep_thinking, before.deep_thinking);
        assert_eq!(organism.cycle, 42);
    });
}

// Both event paths execute in the same real batch: a new concept window opens,
// and this directly seeded, different topic reaches its deadline. Seeding does
// not call any writer, and the only callback observes actual deferred delivery.
fn event_fixture() -> Organism {
    let mut organism = fixture();
    populate_participants(&mut organism);
    organism.cycle = 100;
    organism.cell.prediction_error = 0.25;
    let thinking = organism.deep_thinking.as_mut().unwrap();
    let due = ThinkingWindow {
        topic: "prior_due_topic".into(),
        opened_cycle: 84,
        planned_cycles: 16,
        accumulated_signals: vec!["already_seen".into()],
        current_cycle: 99,
        minimum_signals: 3,
        trigger: ThinkingTrigger::LawConflict,
    };
    thinking.c1_test_insert_unproven(due.topic.clone(), due);
    thinking.total_windows_opened = 5;
    organism
}

fn diagnostic_text(diagnostic: &ReflectionDiagnostic) -> String {
    match diagnostic {
        ReflectionDiagnostic::DeepThinking(event) => event.as_line().to_owned(),
        ReflectionDiagnostic::Summary(line) => line.clone(),
    }
}

fn assert_event_commit(organism: &Organism, before: &ReflectionSnapshot, records: &[String]) {
    let memory = organism.working_memory.as_ref().unwrap();
    assert_eq!(memory.slots, vec![organism.cell.h.clone()]);
    assert_eq!(memory.usage, vec![0.875]);
    assert_eq!(organism.qualia_density.as_ref().unwrap().total_updates, 114);
    let reflection = organism.meta_reflection.as_ref().unwrap();
    assert_eq!(reflection.traces.len(), 3);
    assert_eq!(reflection.traces[2].cycle, 100);
    assert_eq!(reflection.traces[2].pattern, "concept_27");
    assert!(!reflection.traces[2].success);
    assert_eq!(reflection.stats["concept_27"].uses, 1);
    assert_eq!(organism.crystal_density.as_ref().unwrap().observations, 3);
    let thinking = organism.deep_thinking.as_ref().unwrap();
    assert_eq!(thinking.total_windows_opened, 6);
    assert_eq!(thinking.total_windows_resolved, 5);
    assert_eq!(thinking.max_history, 5);
    assert_eq!(thinking.c1_test_active_windows().len(), 1);
    let opened = &thinking.c1_test_active_windows()["concept_27"];
    assert_eq!(opened.opened_cycle, 100);
    assert_eq!(opened.current_cycle, 100);
    assert_eq!(opened.planned_cycles, 16);
    assert_eq!(opened.minimum_signals, 2);
    assert_eq!(opened.trigger, ThinkingTrigger::NoveltyChallenge);
    assert_eq!(opened.accumulated_signals, vec!["pe=0.250"]);
    assert_eq!(thinking.history.len(), 2);
    assert_eq!(ThinkingWindowSnapshot::from(&thinking.history[0]),
        before.deep_thinking.as_ref().unwrap().history[0]);
    let closed = &thinking.history[1];
    assert_eq!(closed.topic, "prior_due_topic");
    assert_eq!(closed.opened_cycle, 84);
    assert_eq!(closed.current_cycle, 100);
    assert_eq!(closed.accumulated_signals, vec!["already_seen"]);
    assert_eq!(organism.cycle, 100);

    // Two complete real records and the five real success summaries, once each.
    assert_eq!(records.len(), 7);
    let mut opened_record: serde_json::Value = serde_json::from_str(&records[0]).unwrap();
    let mut closed_record: serde_json::Value = serde_json::from_str(&records[1]).unwrap();
    assert!(opened_record.as_object_mut().unwrap().remove("ts").unwrap().as_u64().is_some());
    assert!(closed_record.as_object_mut().unwrap().remove("ts").unwrap().as_u64().is_some());
    assert_eq!(opened_record, serde_json::json!({
        "cycle": 100, "event": "window_opened", "topic": "concept_27",
        "planned": 16, "trigger": "NoveltyChallenge", "minimum_signals": 2,
    }));
    assert_eq!(closed_record, serde_json::json!({
        "cycle": 100, "event": "window_closed", "topic": "prior_due_topic",
        "actual_cycles": 16, "signals": 1, "reason": "deadline",
    }));
    for (line, organ) in records[2..].iter().zip([
        "working_memory", "qualia_density", "meta_reflection", "crystal_density", "deep_thinking",
    ]) {
        assert!(line.starts_with(&format!("[POSTAGI-CPU B2 {organ}] c100 ")));
    }
}

#[test]
fn lc09_reflection_fault_discards_open_close_events_and_summaries() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = event_fixture();
        make_natural_working_memory_fault(&mut organism);
        let before = ReflectionSnapshot::from(&organism);
        let mut records = Vec::new();

        let result = organism.tick_movein_b2_reflection_with_sink(CONCEPT, &mut |diagnostic| {
            records.push(diagnostic_text(diagnostic));
            Ok(())
        });

        assert_eq!(result, Err(ReflectionBatchFailure { failed_organs: vec![ReflectionOrganFailure {
            organ: "working_memory", phase: ReflectionFailurePhase::Transition,
        }] }));
        assert_eq!(ReflectionSnapshot::from(&organism), before,
            "real open and close transitions on a rejected candidate must leave all five live participants unchanged");
        assert!(records.is_empty(), "a rejected batch must deliver no events or success summaries");
        cwd.assert_unchanged();
    });
}

#[test]
fn lc09_reflection_healthy_commits_open_close_events_once() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = event_fixture();
        let before = ReflectionSnapshot::from(&organism);
        let mut records = Vec::new();

        organism.tick_movein_b2_reflection_with_sink(CONCEPT, &mut |diagnostic| {
            records.push(diagnostic_text(diagnostic));
            Ok(())
        }).expect("healthy event batch commit");

        assert_event_commit(&organism, &before, &records);
        cwd.assert_unchanged();
    });
}

#[test]
fn lc09_reflection_sink_errors_do_not_retry_committed_transitions() {
    in_local_pool(|| {
        let cwd = FixtureCwd::new();
        let mut organism = event_fixture();
        let before = ReflectionSnapshot::from(&organism);
        let mut attempts = Vec::new();

        organism.tick_movein_b2_reflection_with_sink(CONCEPT, &mut |diagnostic| {
            attempts.push(diagnostic_text(diagnostic));
            Err(std::io::Error::new(std::io::ErrorKind::Other, "fixture delivery failure"))
        }).expect("diagnostic delivery errors do not reject an already committed batch");

        assert_event_commit(&organism, &before, &attempts);
        cwd.assert_unchanged();
    });
}
