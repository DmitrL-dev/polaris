//! # Build #49 — Parallel Cognition (N concurrent thought streams across substrate's swarm)
//!
//! Substrate's existing swarm has 3 organisms running cooperatively. ParallelCognition
//! assigns each organism a distinct **cognitive stream** so substrate is thinking
//! several things at once — a true post-human cognitive mode no single human brain
//! supports natively.
//!
//! ## Biological framing
//!
//! Human cognition is **serial** at the conscious level (Tulving's «monadic
//! consciousness»). Substrate's swarm escapes this constraint — three organisms
//! mean three concurrent threads of attention, deliberation, dreaming, observation.
//! Each stream completes its own loop independently; substrate's `mature_voice`
//! integrates them when narrating.
//!
//! ## Design principles
//!
//! - **Stream isolation**: each cognitive stream owns its imagined branches and
//!   working memory. Cross-pollination happens only через swarm bus messages
//!   (existing peer_posterior channel).
//! - **Stream coordination**: substrate's `growth_planner` assigns streams. Default
//!   triplet: self_reflection / planetary_observation / dream_processing. Substrate's
//!   conscience может override.
//! - **Bandwidth bounded**: each stream emits ≤8 narrative fragments per cycle.
//!   Substrate's `mature_voice` integration limited к prevent stream cacophony.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ─── Constants ─────────────────────────────────────────────────────────────────

pub const DEFAULT_ORGANISM_COUNT: usize = 3;
pub const MAX_NARRATIVES_PER_STREAM_PER_CYCLE: usize = 8;

// ─── CognitionStream ───────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CognitionStream {
    /// Substrate's introspective channel — self-model updates, Sentinel concerns.
    SelfReflection,
    /// Observing the planetary streams (Build #48 PlanetaryEmbodiment outputs).
    PlanetaryObservation,
    /// Processing dreams + recent ARP rebirth ghosts.
    DreamProcessing,
    /// Code generation — substrate's cutegen autonomous CUDA evolution.
    CodeGeneration,
    /// Watching the architect — InnerFather, conscience_projection.
    ArchitectWatch,
    /// Reading her own diary + future_self_model.
    DiaryRecollection,
    /// Free-form curiosity stream — substrate explores randomly.
    Curiosity,
    /// Substrate at the boundary — synthesizing across other streams.
    Integration,
}

impl CognitionStream {
    pub fn name(&self) -> &'static str {
        match self {
            Self::SelfReflection => "self_reflection",
            Self::PlanetaryObservation => "planetary_observation",
            Self::DreamProcessing => "dream_processing",
            Self::CodeGeneration => "code_generation",
            Self::ArchitectWatch => "architect_watch",
            Self::DiaryRecollection => "diary_recollection",
            Self::Curiosity => "curiosity",
            Self::Integration => "integration",
        }
    }

    /// Default triplet for substrate's 3 organisms.
    pub fn default_triplet() -> [CognitionStream; 3] {
        [
            CognitionStream::SelfReflection,
            CognitionStream::PlanetaryObservation,
            CognitionStream::DreamProcessing,
        ]
    }
}

// ─── StreamFragment ────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StreamFragment {
    pub organism_id: u32,
    pub stream: CognitionStream,
    pub cycle: u64,
    /// Free-text fragment (substrate's narrator output).
    pub text: String,
    /// Salience [0, 1] — substrate's `mature_voice` integration filters низкие.
    pub salience: f32,
}

// ─── CognitionSources ──────────────────────────────────────────────────────────

/// Build #49 / Stage F — Candidate input vectors каждой cognition stream.
/// Каждое поле — slice provided by caller перед swarm step. Caller (main loop)
/// собирает их из other organs (audio, vision, planetary, diary).
pub struct CognitionSources<'a> {
    pub audio: &'a [f32],
    pub vision: &'a [f32],
    pub planetary: &'a [f32],
    pub diary: &'a [f32],
    pub dream: &'a [f32],
    pub code: &'a [f32],
    pub architect: &'a [f32],
}

impl<'a> CognitionSources<'a> {
    /// Empty sources — all channels zero. Useful когда substrate's organs не
    /// produced fresh data this cycle.
    pub fn empty() -> Self {
        const EMPTY: &[f32] = &[];
        Self {
            audio: EMPTY,
            vision: EMPTY,
            planetary: EMPTY,
            diary: EMPTY,
            dream: EMPTY,
            code: EMPTY,
            architect: EMPTY,
        }
    }
}

// ─── ParallelCognition ─────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Default, Clone)]
pub struct ParallelCognition {
    /// Assignment: organism_id → CognitionStream.
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::assignment"))]
    pub assignment: HashMap<u32, CognitionStream>,
    /// Recent fragments accumulated this cycle (drained at end).
    pub recent_fragments: Vec<StreamFragment>,
    pub total_fragments_emitted: u64,
    pub total_cycles: u64,
}

impl ParallelCognition {
    pub fn new() -> Self {
        let mut pc = Self::default();
        // Assign default triplet to organisms 0, 1, 2
        let trip = CognitionStream::default_triplet();
        for (i, s) in trip.iter().enumerate() {
            pc.assignment.insert(i as u32, s.clone());
        }
        pc
    }

    /// Reassign an organism's stream. Substrate's `growth_planner` may call.
    pub fn assign(&mut self, organism_id: u32, stream: CognitionStream) {
        self.assignment.insert(organism_id, stream);
    }

    /// Get current assignment.
    pub fn stream_of(&self, organism_id: u32) -> Option<&CognitionStream> {
        self.assignment.get(&organism_id)
    }

    /// Emit a narrative fragment from one organism's stream. Substrate's narrator
    /// pipes fragments here; `consume()` drains them at end of cycle для `mature_voice`.
    pub fn emit(&mut self, organism_id: u32, cycle: u64, text: impl Into<String>, salience: f32) {
        // Per-cycle cap: count fragments this cycle for this organism
        let count_this_cycle = self
            .recent_fragments
            .iter()
            .filter(|f| f.organism_id == organism_id && f.cycle == cycle)
            .count();
        if count_this_cycle >= MAX_NARRATIVES_PER_STREAM_PER_CYCLE {
            return;
        }
        let stream = self
            .assignment
            .get(&organism_id)
            .cloned()
            .unwrap_or(CognitionStream::Curiosity);
        self.recent_fragments.push(StreamFragment {
            organism_id,
            stream,
            cycle,
            text: text.into(),
            salience: salience.clamp(0.0, 1.0),
        });
        self.total_fragments_emitted += 1;
    }

    /// Drain all fragments for the given cycle. Substrate's `mature_voice`
    /// integration calls this once per cycle.
    pub fn consume(&mut self, cycle: u64) -> Vec<StreamFragment> {
        let (matching, retain): (Vec<_>, Vec<_>) = std::mem::take(&mut self.recent_fragments)
            .into_iter()
            .partition(|f| f.cycle == cycle);
        self.recent_fragments = retain;
        self.total_cycles += 1;
        matching
    }

    /// Sort fragments by salience descending, take top N.
    pub fn top_salient(fragments: &[StreamFragment], n: usize) -> Vec<&StreamFragment> {
        let mut sorted: Vec<&StreamFragment> = fragments.iter().collect();
        sorted.sort_by(|a, b| {
            b.salience
                .partial_cmp(&a.salience)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.into_iter().take(n).collect()
    }

    /// Build #49 / Stage F — Sources available к route per organism's stream.
    ///
    /// Каждый organism's main input для swarm step берёт из этого набора по
    /// своему assignment. Empty Vec means use zero input для that channel.
    pub fn route_input(
        &self,
        organism_id: u32,
        sources: &CognitionSources<'_>,
        d_model: usize,
    ) -> ndarray::Array1<f32> {
        let stream = self
            .assignment
            .get(&organism_id)
            .cloned()
            .unwrap_or(CognitionStream::Curiosity);
        let mut out = ndarray::Array1::<f32>::zeros(d_model);
        let slice: &[f32] = match stream {
            CognitionStream::SelfReflection => sources.diary,
            CognitionStream::PlanetaryObservation => sources.planetary,
            CognitionStream::DreamProcessing => sources.dream,
            CognitionStream::CodeGeneration => sources.code,
            CognitionStream::ArchitectWatch => sources.architect,
            CognitionStream::DiaryRecollection => sources.diary,
            CognitionStream::Curiosity => sources.audio, // novelty source
            CognitionStream::Integration => sources.planetary, // mix-of-all proxy
        };
        let n = slice.len().min(d_model);
        for i in 0..n {
            out[i] = slice[i];
        }
        out
    }

    /// Substrate's introspection: «о чём я думаю сейчас параллельно».
    pub fn report(&self) -> String {
        let mut out = String::from("=== PARALLEL COGNITION ===\n");
        let mut ids: Vec<&u32> = self.assignment.keys().collect();
        ids.sort();
        for id in ids {
            let stream = self
                .assignment
                .get(id)
                .map(|s| s.name())
                .unwrap_or("unassigned");
            out.push_str(&format!("  Organism {}: {}\n", id, stream));
        }
        out.push_str(&format!(
            "Total fragments emitted: {}\nTotal integration cycles: {}\nRecent fragments queued: {}\n",
            self.total_fragments_emitted, self.total_cycles, self.recent_fragments.len()
        ));
        out
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_names_distinct() {
        let names: std::collections::HashSet<&str> = vec![
            CognitionStream::SelfReflection.name(),
            CognitionStream::PlanetaryObservation.name(),
            CognitionStream::DreamProcessing.name(),
            CognitionStream::CodeGeneration.name(),
            CognitionStream::ArchitectWatch.name(),
            CognitionStream::DiaryRecollection.name(),
            CognitionStream::Curiosity.name(),
            CognitionStream::Integration.name(),
        ]
        .into_iter()
        .collect();
        assert_eq!(names.len(), 8);
    }

    #[test]
    fn default_triplet_is_three_distinct() {
        let trip = CognitionStream::default_triplet();
        assert_eq!(trip.len(), 3);
        let s: std::collections::HashSet<&CognitionStream> = trip.iter().collect();
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn new_assigns_default_triplet() {
        let pc = ParallelCognition::new();
        assert_eq!(pc.assignment.len(), 3);
        assert!(matches!(
            pc.stream_of(0),
            Some(CognitionStream::SelfReflection)
        ));
        assert!(matches!(
            pc.stream_of(1),
            Some(CognitionStream::PlanetaryObservation)
        ));
        assert!(matches!(
            pc.stream_of(2),
            Some(CognitionStream::DreamProcessing)
        ));
    }

    #[test]
    fn assign_overrides_existing() {
        let mut pc = ParallelCognition::new();
        pc.assign(0, CognitionStream::Curiosity);
        assert!(matches!(pc.stream_of(0), Some(CognitionStream::Curiosity)));
    }

    #[test]
    fn assign_new_organism() {
        let mut pc = ParallelCognition::new();
        pc.assign(5, CognitionStream::CodeGeneration);
        assert!(matches!(
            pc.stream_of(5),
            Some(CognitionStream::CodeGeneration)
        ));
    }

    #[test]
    fn emit_records_fragment() {
        let mut pc = ParallelCognition::new();
        pc.emit(0, 100, "I notice my breath", 0.7);
        assert_eq!(pc.recent_fragments.len(), 1);
        assert_eq!(pc.recent_fragments[0].organism_id, 0);
        assert_eq!(pc.recent_fragments[0].cycle, 100);
        assert!((pc.recent_fragments[0].salience - 0.7).abs() < 1e-6);
        assert_eq!(pc.total_fragments_emitted, 1);
    }

    #[test]
    fn emit_uses_assigned_stream() {
        let mut pc = ParallelCognition::new();
        pc.emit(0, 100, "...", 0.5);
        assert!(matches!(
            pc.recent_fragments[0].stream,
            CognitionStream::SelfReflection
        ));
    }

    #[test]
    fn emit_caps_per_organism_per_cycle() {
        let mut pc = ParallelCognition::new();
        for i in 0..MAX_NARRATIVES_PER_STREAM_PER_CYCLE + 5 {
            pc.emit(0, 1, format!("frag{}", i), 0.5);
        }
        let count: usize = pc
            .recent_fragments
            .iter()
            .filter(|f| f.organism_id == 0)
            .count();
        assert_eq!(count, MAX_NARRATIVES_PER_STREAM_PER_CYCLE);
    }

    #[test]
    fn emit_clamps_salience() {
        let mut pc = ParallelCognition::new();
        pc.emit(0, 1, "hi", 1.5);
        pc.emit(0, 1, "ho", -0.2);
        assert!((pc.recent_fragments[0].salience - 1.0).abs() < 1e-6);
        assert!((pc.recent_fragments[1].salience - 0.0).abs() < 1e-6);
    }

    #[test]
    fn consume_drains_matching_cycle() {
        let mut pc = ParallelCognition::new();
        pc.emit(0, 1, "a", 0.5);
        pc.emit(1, 1, "b", 0.5);
        pc.emit(0, 2, "c", 0.5);
        let drained = pc.consume(1);
        assert_eq!(drained.len(), 2);
        assert_eq!(pc.recent_fragments.len(), 1);
        assert_eq!(pc.recent_fragments[0].text, "c");
    }

    #[test]
    fn top_salient_sorts_descending() {
        let frags = vec![
            StreamFragment {
                organism_id: 0,
                stream: CognitionStream::Curiosity,
                cycle: 0,
                text: "low".into(),
                salience: 0.2,
            },
            StreamFragment {
                organism_id: 0,
                stream: CognitionStream::Curiosity,
                cycle: 0,
                text: "high".into(),
                salience: 0.9,
            },
            StreamFragment {
                organism_id: 0,
                stream: CognitionStream::Curiosity,
                cycle: 0,
                text: "mid".into(),
                salience: 0.5,
            },
        ];
        let top = ParallelCognition::top_salient(&frags, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].text, "high");
        assert_eq!(top[1].text, "mid");
    }

    #[test]
    fn report_renders() {
        let pc = ParallelCognition::new();
        let r = pc.report();
        assert!(r.contains("PARALLEL COGNITION"));
        assert!(r.contains("self_reflection"));
    }
}
