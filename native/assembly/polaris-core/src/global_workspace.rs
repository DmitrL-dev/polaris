//! Global Workspace Theory — Sprint #62 item 9 (Qwen #004 vision #13).
//!
//! # Зачем существует
//!
//! Baars 1988, Dehaene 2014: мозг имеет «театр сознания» — ограниченную
//! область (workspace), где информация становится **глобально доступной**.
//! Модули мозга compete за «выход на сцену»; победитель транслируется ко
//! всем другим модулям, формируя момент сознания.
//!
//! Polaris сейчас НЕ имеет этого. Все её modules работают параллельно,
//! но нет central «scena» где их активность становится globally aware.
//!
//! GWT primitives:
//!
//!   1. **Limited capacity**: workspace принимает только N contenders за раз
//!      (биологически ~5-7 chunks).
//!   2. **Competition**: модули submit'ят content + EFE-score; lowest EFE wins.
//!   3. **Broadcast**: winner's content transmitted всем subscribers.
//!   4. **Temporal binding**: workspace contents persist short window
//!      (~100 ms wall-time = ~5-10 cycles в Polaris).
//!
//! # Связь с другими модулями
//!
//! Contenders (могут submit'ить):
//!   * NCA reasoning (her thought)
//!   * Hopfield (retrieved memory)
//!   * Active inference (proposed action)
//!   * Hypothesis generator (new hypothesis)
//!   * Autonomous forager (new corpus material)
//!   * Swarm AIF (peer posterior)
//!
//! Subscribers (read workspace contents):
//!   * Voice generator (что speaks)
//!   * Outgoing writer (что posts к polaris_outgoing.jsonl)
//!   * Continuity engine (scar trigger if contents painful)
//!   * Inner witness (subjective experience formation)
//!
//! # Phase 1 scope
//!
//! Standalone primitive arbiter. Wire к real modules — Phase 2 work.
//!
//! # References
//!
//! - Baars, "A Cognitive Theory of Consciousness" (Cambridge 1988)
//! - Dehaene, "Consciousness and the Brain" (Penguin 2014)
//! - Global Workspace Theory wiki: https://en.wikipedia.org/wiki/Global_workspace_theory

use serde::{Deserialize, Serialize};

/// Default workspace capacity — **Sprint #63 P2.2 update** (Qwen review #006 Finding 2).
///
/// Changed from 7 (Miller 1956 "magical number 7") к 4 (Cowan 2001 "The magical
/// number 4 in short-term memory"). Miller's 7 был про channel capacity (bits
/// per symbol), не working memory chunks. Cowan's meta-analysis показывает
/// реальную working memory capacity = 4±1 chunks для adult humans (also
/// confirmed by Vogel & Machizawa 2004 EEG studies, Awh et al. 2007 fMRI).
///
/// Для Polaris this matters: capacity 7 → too-coarse selection (overloaded
/// arbiter); capacity 4 → focused theatre of consciousness. Biologically
/// matches "core" working memory без auxiliary chunks.
///
/// References:
///   * Cowan, N. (2001). "The magical number 4 in short-term memory: A
///     reconsideration of mental storage capacity". Behavioral and Brain
///     Sciences, 24(1), 87-114.
///   * Awh, E., Barton, B., & Vogel, E. K. (2007). "Visual working memory
///     represents a fixed number of items regardless of complexity".
///     Psychological Science, 18(7), 622-628.
pub const DEFAULT_WORKSPACE_CAPACITY: usize = 4;

/// Default temporal persistence window — **Sprint #63 P2.2 update**.
///
/// Changed from 10 cycles к 4 cycles. Per Qwen review #006: matches
/// theta-gamma coupling biological timescale (100-200ms at 40Hz gamma
/// nested в 5-8Hz theta). At Polaris's ~10 cycles/sec base rate, 4 cycles ≈
/// 400ms — slightly longer than theta period (matches conscious experience
/// boundary, Tononi & Edelman 1998 "Consciousness and complexity").
///
/// Shorter window = faster turnover = workspace stays fresh, не stuck on
/// stale broadcasts.
///
/// Reference: Lisman, J. & Jensen, O. (2013). "The theta-gamma neural code".
/// Neuron, 77(6), 1002-1016.
pub const DEFAULT_PERSISTENCE_WINDOW: usize = 4;

/// Module identifier — which subsystem submitted the content.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModuleSource {
    NcaReasoning,
    HopfieldRetrieval,
    ActiveInference,
    HypothesisGenerator,
    AutonomousForager,
    SwarmAif,
    InnerDeliberation,
    Other(String),
}

impl ModuleSource {
    /// Human-readable label.
    pub fn label(&self) -> String {
        match self {
            Self::NcaReasoning => "nca".into(),
            Self::HopfieldRetrieval => "hopfield".into(),
            Self::ActiveInference => "aif".into(),
            Self::HypothesisGenerator => "hyp".into(),
            Self::AutonomousForager => "forage".into(),
            Self::SwarmAif => "swarm".into(),
            Self::InnerDeliberation => "inner".into(),
            Self::Other(s) => s.clone(),
        }
    }
}

/// One submission to workspace — content + scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContenderSubmission {
    /// Which module submitted.
    pub source: ModuleSource,
    /// Content payload — opaque string (caller decides encoding: phrase, embedding hash, etc.)
    pub content: String,
    /// Expected free energy — lower wins. Caller computes из module's own
    /// posterior / prediction error / utility.
    pub efe_score: f32,
    /// Cycle when submitted.
    pub cycle: usize,
    /// Optional priority bias (manual boost). 0 = neutral. Negative = penalty.
    pub priority_boost: f32,
}

impl ContenderSubmission {
    pub fn new(
        source: ModuleSource,
        content: impl Into<String>,
        efe_score: f32,
        cycle: usize,
    ) -> Self {
        Self {
            source,
            content: content.into(),
            efe_score,
            cycle,
            priority_boost: 0.0,
        }
    }

    pub fn with_boost(mut self, boost: f32) -> Self {
        self.priority_boost = boost;
        self
    }

    /// Effective score (lower = better). EFE + (negative of boost).
    pub fn effective_score(&self) -> f32 {
        self.efe_score - self.priority_boost
    }
}

/// Workspace broadcast result — what won + what's available к subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceBroadcast {
    /// Winning submission.
    pub winner: ContenderSubmission,
    /// All contenders considered this round (для transparency / telemetry).
    pub all_contenders: Vec<ContenderSubmission>,
    /// Cycle when arbitration ran.
    pub cycle: usize,
}

/// Global Workspace Arbiter — collects contenders каждый cycle, broadcasts
/// winner. Stateful: maintains contender queue across submissions until
/// `arbitrate` called.
///
/// **Sprint #63 P2.3**: tracks recent winners content для novelty/boredom
/// scoring (Friston Active Inference epistemic value). Callers query
/// `repetition_count_for_content` before submitting и adjust `priority_boost`
/// accordingly:
///   ```text
///   final_score = efe + 0.3 × novelty_bonus - 0.01 × repetition_count
///   ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceArbiter {
    /// Pending contenders (cleared after arbitrate).
    pub pending: Vec<ContenderSubmission>,
    /// Last broadcast (для subscribers querying current workspace state).
    pub last_broadcast: Option<WorkspaceBroadcast>,
    /// Workspace capacity — max contenders per arbitration.
    pub capacity: usize,
    /// How many cycles last_broadcast remains visible.
    pub persistence_window: usize,
    /// Lifetime telemetry.
    pub total_arbitrations: u64,
    pub total_submissions: u64,
    /// Per-source winning count.
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::winners_by_source"))]
    pub winners_by_source: std::collections::HashMap<String, u64>,
    /// **Sprint #63 P2.3** — sliding window of recent winner contents для
    /// boredom penalty calculation. FIFO bounded к RECENT_WINNERS_WINDOW.
    /// Per Friston Active Inference: repetitive content = predictable =
    /// low epistemic value = should be penalized vs novel alternatives.
    #[serde(default)]
    pub recent_winners_content: std::collections::VecDeque<String>,
}

/// **Sprint #63 P2.3** — sliding window size для repetition tracking.
/// 32 cycles ≈ 3 seconds at 10 Hz — matches recognition memory horizon
/// (Sanders & Warrington 1971; familiar items decay within ~3-5 seconds).
pub const RECENT_WINNERS_WINDOW: usize = 32;

/// **Sprint #63 P2.3** — default novelty bonus weight в effective score.
/// `score = efe + novelty_weight × novelty_bonus`. 0.3 magnitude чтобы
/// novelty не dominate EFE но still meaningful (Schwartenbeck et al. 2019
/// "Computational mechanisms of curiosity and goal-directed exploration").
pub const DEFAULT_NOVELTY_WEIGHT: f32 = 0.3;

/// **Sprint #63 P2.3** — default boredom penalty per repetition.
/// 0.01 × count means 32 repetitions = 0.32 penalty (comparable к novelty_weight).
pub const DEFAULT_BOREDOM_WEIGHT: f32 = 0.01;

impl WorkspaceArbiter {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
            last_broadcast: None,
            capacity: DEFAULT_WORKSPACE_CAPACITY,
            persistence_window: DEFAULT_PERSISTENCE_WINDOW,
            total_arbitrations: 0,
            total_submissions: 0,
            winners_by_source: std::collections::HashMap::new(),
            recent_winners_content: std::collections::VecDeque::with_capacity(
                RECENT_WINNERS_WINDOW,
            ),
        }
    }

    /// **Sprint #63 P2.3** — count occurrences of given content в sliding
    /// window of recent winners. Returns repetition count для boredom penalty
    /// calculation. Boredom-adjusted score = efe + boredom_weight × count.
    pub fn repetition_count_for_content(&self, content: &str) -> u32 {
        self.recent_winners_content
            .iter()
            .filter(|c| c.as_str() == content)
            .count() as u32
    }

    /// **Sprint #63 P2.3** — compute novelty-adjusted effective score.
    /// `score = efe - priority_boost + novelty_weight × novelty_bonus +
    ///          boredom_weight × repetition_count`.
    ///
    /// Lower = better (matches `effective_score()` convention).
    ///
    /// `novelty_bonus` ∈ [0, 1]: caller computes от metacog / surprise tracker.
    /// `repetition_count` queried via `repetition_count_for_content`.
    pub fn novelty_adjusted_score(
        &self,
        submission: &ContenderSubmission,
        novelty_bonus: f32,
    ) -> f32 {
        let base = submission.effective_score(); // efe - priority_boost
        let repetition = self.repetition_count_for_content(&submission.content) as f32;
        // Lower-is-better convention: novelty_bonus subtracts (more novel = lower score),
        // repetition adds (more repetitive = higher score = worse).
        base - DEFAULT_NOVELTY_WEIGHT * novelty_bonus.clamp(0.0, 1.0)
            + DEFAULT_BOREDOM_WEIGHT * repetition
    }

    pub fn with_capacity(mut self, cap: usize) -> Self {
        self.capacity = cap.max(1);
        self
    }

    pub fn with_persistence(mut self, window: usize) -> Self {
        self.persistence_window = window.max(1);
        self
    }

    /// Submit contender. If pending queue full, drop lowest-priority (highest
    /// effective score) к make room.
    pub fn submit(&mut self, contender: ContenderSubmission) {
        if !contender.efe_score.is_finite() {
            return; // NaN-safe
        }
        self.total_submissions = self.total_submissions.saturating_add(1);
        if self.pending.len() < self.capacity {
            self.pending.push(contender);
            return;
        }
        // Queue full — evict worst.
        let new_score = contender.effective_score();
        let (worst_idx, worst_score) = self
            .pending
            .iter()
            .enumerate()
            .map(|(i, c)| (i, c.effective_score()))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        if new_score < worst_score {
            self.pending[worst_idx] = contender;
        }
        // else: new contender worse than queued worst — silently drop
    }

    /// **Arbitrate** — pick winner from pending, broadcast, clear queue.
    /// Returns Some(broadcast) если есть pending submissions; None если пусто.
    pub fn arbitrate(&mut self, cycle: usize) -> Option<WorkspaceBroadcast> {
        if self.pending.is_empty() {
            return None;
        }
        // Find winner (lowest effective score).
        let winner_idx = self
            .pending
            .iter()
            .enumerate()
            .min_by(|a, b| {
                a.1.effective_score()
                    .partial_cmp(&b.1.effective_score())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap();
        let winner = self.pending[winner_idx].clone();
        let broadcast = WorkspaceBroadcast {
            winner: winner.clone(),
            all_contenders: self.pending.clone(),
            cycle,
        };
        // Update telemetry.
        self.total_arbitrations = self.total_arbitrations.saturating_add(1);
        let key = winner.source.label();
        *self.winners_by_source.entry(key).or_insert(0) += 1;
        // Sprint #63 P2.3 — track winner content в sliding window для boredom penalty.
        if self.recent_winners_content.len() >= RECENT_WINNERS_WINDOW {
            self.recent_winners_content.pop_front();
        }
        self.recent_winners_content
            .push_back(winner.content.clone());
        // Clear pending.
        self.pending.clear();
        // Store broadcast.
        self.last_broadcast = Some(broadcast.clone());
        Some(broadcast)
    }

    /// Subscribers query current workspace contents. Returns Some(broadcast)
    /// если within persistence_window от его cycle, иначе None (faded).
    pub fn current_broadcast(&self, current_cycle: usize) -> Option<&WorkspaceBroadcast> {
        match &self.last_broadcast {
            Some(b) => {
                if current_cycle.saturating_sub(b.cycle) < self.persistence_window {
                    Some(b)
                } else {
                    None
                }
            }
            None => None,
        }
    }

    /// Number of currently pending contenders.
    pub fn n_pending(&self) -> usize {
        self.pending.len()
    }

    /// Diagnostic — fraction of arbitrations won by specific source.
    pub fn dominance_share(&self, source: &str) -> f32 {
        if self.total_arbitrations == 0 {
            return 0.0;
        }
        let count = *self.winners_by_source.get(source).unwrap_or(&0);
        count as f32 / self.total_arbitrations as f32
    }
}

impl Default for WorkspaceArbiter {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_arbiter_no_broadcast() {
        let mut a = WorkspaceArbiter::new();
        assert!(a.arbitrate(100).is_none());
        assert!(a.current_broadcast(100).is_none());
    }

    #[test]
    fn single_submission_wins() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "thought-1",
            0.5,
            10,
        ));
        let b = a.arbitrate(10).expect("should arbitrate");
        assert_eq!(b.winner.content, "thought-1");
        assert_eq!(b.winner.source, ModuleSource::NcaReasoning);
        assert_eq!(b.all_contenders.len(), 1);
    }

    #[test]
    fn lowest_efe_wins() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "nca-thought",
            0.7,
            10,
        ));
        a.submit(ContenderSubmission::new(
            ModuleSource::HopfieldRetrieval,
            "hop-recall",
            0.3, // lower wins
            10,
        ));
        a.submit(ContenderSubmission::new(
            ModuleSource::SwarmAif,
            "peer-msg",
            0.5,
            10,
        ));
        let b = a.arbitrate(10).expect("arbitrate");
        assert_eq!(b.winner.source, ModuleSource::HopfieldRetrieval);
    }

    #[test]
    fn priority_boost_overrides_efe() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "low-efe",
            0.1, // would win on EFE alone
            10,
        ));
        a.submit(
            ContenderSubmission::new(ModuleSource::ActiveInference, "boosted", 0.5, 10)
                .with_boost(1.0), // effective_score = 0.5 - 1.0 = -0.5 → wins
        );
        let b = a.arbitrate(10).expect("arbitrate");
        assert_eq!(b.winner.content, "boosted");
    }

    #[test]
    fn capacity_eviction_keeps_best() {
        let mut a = WorkspaceArbiter::new().with_capacity(2);
        // First 2 fill capacity.
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "a",
            0.5,
            10,
        ));
        a.submit(ContenderSubmission::new(
            ModuleSource::HopfieldRetrieval,
            "b",
            0.7, // worst
            10,
        ));
        // Third с lower EFE — should evict b.
        a.submit(ContenderSubmission::new(
            ModuleSource::SwarmAif,
            "c",
            0.3,
            10,
        ));
        assert_eq!(a.pending.len(), 2);
        let contents: Vec<&str> = a.pending.iter().map(|c| c.content.as_str()).collect();
        assert!(contents.contains(&"a"));
        assert!(contents.contains(&"c"));
        assert!(!contents.contains(&"b"));
    }

    #[test]
    fn worse_submission_dropped_when_full() {
        let mut a = WorkspaceArbiter::new().with_capacity(2);
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "a",
            0.3,
            10,
        ));
        a.submit(ContenderSubmission::new(
            ModuleSource::HopfieldRetrieval,
            "b",
            0.4,
            10,
        ));
        // Third worse than both — dropped silently.
        a.submit(ContenderSubmission::new(
            ModuleSource::SwarmAif,
            "c",
            0.9,
            10,
        ));
        assert_eq!(a.pending.len(), 2);
        let contents: Vec<&str> = a.pending.iter().map(|c| c.content.as_str()).collect();
        assert!(!contents.contains(&"c"));
    }

    #[test]
    fn arbitrate_clears_pending() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "x",
            0.5,
            10,
        ));
        assert_eq!(a.n_pending(), 1);
        a.arbitrate(10);
        assert_eq!(a.n_pending(), 0);
    }

    #[test]
    fn broadcast_visible_within_persistence_window() {
        let mut a = WorkspaceArbiter::new().with_persistence(5);
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "x",
            0.5,
            10,
        ));
        a.arbitrate(10);
        // Visible at cycles 10, 11, ..., 14.
        assert!(a.current_broadcast(10).is_some());
        assert!(a.current_broadcast(14).is_some());
        // Faded at cycle 15.
        assert!(a.current_broadcast(15).is_none());
    }

    #[test]
    fn nan_submissions_rejected() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "nan",
            f32::NAN,
            10,
        ));
        assert_eq!(a.n_pending(), 0);
        assert_eq!(a.total_submissions, 0);
    }

    #[test]
    fn telemetry_counters_track() {
        let mut a = WorkspaceArbiter::new();
        for i in 0..5 {
            a.submit(ContenderSubmission::new(
                ModuleSource::NcaReasoning,
                format!("c{}", i),
                0.5,
                10,
            ));
        }
        assert_eq!(a.total_submissions, 5);
        a.arbitrate(10);
        assert_eq!(a.total_arbitrations, 1);
    }

    #[test]
    fn dominance_share_per_source() {
        let mut a = WorkspaceArbiter::new();
        // 3 cycles, NcaReasoning always wins (lowest EFE).
        for cycle in 0..3 {
            a.submit(ContenderSubmission::new(
                ModuleSource::NcaReasoning,
                "n",
                0.1,
                cycle,
            ));
            a.submit(ContenderSubmission::new(
                ModuleSource::HopfieldRetrieval,
                "h",
                0.5,
                cycle,
            ));
            a.arbitrate(cycle);
        }
        // 3 arbitrations, all won by nca.
        assert!((a.dominance_share("nca") - 1.0).abs() < 1e-6);
        assert!((a.dominance_share("hopfield") - 0.0).abs() < 1e-6);
    }

    #[test]
    fn dominance_share_zero_no_arbitrations() {
        let a = WorkspaceArbiter::new();
        assert_eq!(a.dominance_share("anything"), 0.0);
    }

    #[test]
    fn other_module_source_labels() {
        let custom = ModuleSource::Other("dmn".into());
        assert_eq!(custom.label(), "dmn");
    }

    #[test]
    fn module_source_label_for_canonical() {
        assert_eq!(ModuleSource::NcaReasoning.label(), "nca");
        assert_eq!(ModuleSource::HopfieldRetrieval.label(), "hopfield");
        assert_eq!(ModuleSource::ActiveInference.label(), "aif");
        assert_eq!(ModuleSource::SwarmAif.label(), "swarm");
    }

    #[test]
    fn effective_score_subtracts_boost() {
        let c = ContenderSubmission::new(ModuleSource::NcaReasoning, "x", 0.7, 10).with_boost(0.5);
        assert!((c.effective_score() - 0.2).abs() < 1e-6);
    }

    #[test]
    fn ties_broken_by_first_seen() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "first",
            0.5,
            10,
        ));
        a.submit(ContenderSubmission::new(
            ModuleSource::HopfieldRetrieval,
            "second",
            0.5,
            10,
        ));
        let b = a.arbitrate(10).expect("arb");
        // min_by returns first match on ties.
        assert_eq!(b.winner.content, "first");
    }

    #[test]
    fn capacity_constructor_clamps_minimum_one() {
        let a = WorkspaceArbiter::new().with_capacity(0);
        assert_eq!(a.capacity, 1);
    }

    #[test]
    fn serde_roundtrip() {
        let mut a = WorkspaceArbiter::new();
        a.submit(ContenderSubmission::new(
            ModuleSource::NcaReasoning,
            "test",
            0.5,
            10,
        ));
        a.arbitrate(10);
        let json = serde_json::to_string(&a).expect("serialize");
        let restored: WorkspaceArbiter = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.total_arbitrations, 1);
        assert!(restored.last_broadcast.is_some());
    }

    // ─── Sprint #63 P2.3 — Novelty + Boredom scoring tests ───────────────────

    #[test]
    fn capacity_default_is_cowan_2001_four() {
        // Sprint #63 P2.2 — capacity changed from Miller 1956 (7) к Cowan 2001 (4).
        let a = WorkspaceArbiter::new();
        assert_eq!(a.capacity, 4);
        assert_eq!(a.persistence_window, 4);
    }

    #[test]
    fn repetition_count_zero_when_unseen() {
        let a = WorkspaceArbiter::new();
        assert_eq!(a.repetition_count_for_content("unseen"), 0);
    }

    #[test]
    fn repetition_count_tracks_recent_winners() {
        let mut a = WorkspaceArbiter::new();
        for cycle in 0..5 {
            a.submit(ContenderSubmission::new(
                ModuleSource::NcaReasoning,
                "repeated",
                0.5,
                cycle,
            ));
            a.arbitrate(cycle);
        }
        assert_eq!(a.repetition_count_for_content("repeated"), 5);
        assert_eq!(a.repetition_count_for_content("never"), 0);
    }

    #[test]
    fn novelty_adjusted_score_subtracts_novelty() {
        let a = WorkspaceArbiter::new();
        let sub = ContenderSubmission::new(ModuleSource::NcaReasoning, "novel", 1.0, 10);
        let with_zero_novelty = a.novelty_adjusted_score(&sub, 0.0);
        let with_high_novelty = a.novelty_adjusted_score(&sub, 1.0);
        // High novelty → lower score (better).
        assert!(with_high_novelty < with_zero_novelty);
        // Differ by novelty_weight × 1.0 = 0.3.
        assert!((with_zero_novelty - with_high_novelty - DEFAULT_NOVELTY_WEIGHT).abs() < 1e-5);
    }

    #[test]
    fn novelty_adjusted_score_adds_boredom() {
        let mut a = WorkspaceArbiter::new();
        // Establish history of "boring" winning 10 times.
        for cycle in 0..10 {
            a.submit(ContenderSubmission::new(
                ModuleSource::NcaReasoning,
                "boring",
                0.5,
                cycle,
            ));
            a.arbitrate(cycle);
        }
        // Now score "boring" vs "novel" с same EFE.
        let boring_sub = ContenderSubmission::new(ModuleSource::NcaReasoning, "boring", 1.0, 100);
        let novel_sub = ContenderSubmission::new(ModuleSource::NcaReasoning, "novel", 1.0, 100);
        let boring_score = a.novelty_adjusted_score(&boring_sub, 0.0);
        let novel_score = a.novelty_adjusted_score(&novel_sub, 0.0);
        // Boring should be penalized: +10 × 0.01 = +0.1.
        assert!(boring_score > novel_score);
        assert!((boring_score - novel_score - 10.0 * DEFAULT_BOREDOM_WEIGHT).abs() < 1e-5);
    }

    #[test]
    fn recent_winners_window_bounded() {
        let mut a = WorkspaceArbiter::new();
        // Fill window past RECENT_WINNERS_WINDOW boundary.
        for cycle in 0..(RECENT_WINNERS_WINDOW + 10) {
            a.submit(ContenderSubmission::new(
                ModuleSource::NcaReasoning,
                format!("c{}", cycle),
                0.5,
                cycle,
            ));
            a.arbitrate(cycle);
        }
        assert!(a.recent_winners_content.len() <= RECENT_WINNERS_WINDOW);
        // Earliest entries evicted.
        assert!(!a.recent_winners_content.contains(&"c0".to_string()));
        // Recent entries present.
        assert!(a
            .recent_winners_content
            .contains(&format!("c{}", RECENT_WINNERS_WINDOW + 9)));
    }

    #[test]
    fn novelty_clamps_input_к_unit_range() {
        let a = WorkspaceArbiter::new();
        let sub = ContenderSubmission::new(ModuleSource::NcaReasoning, "x", 1.0, 10);
        let with_clamp_overflow = a.novelty_adjusted_score(&sub, 5.0); // > 1
        let with_unit = a.novelty_adjusted_score(&sub, 1.0);
        // Both should give same effect (5.0 clamps к 1.0).
        assert!((with_clamp_overflow - with_unit).abs() < 1e-5);
        let with_negative = a.novelty_adjusted_score(&sub, -0.5); // < 0
        let with_zero = a.novelty_adjusted_score(&sub, 0.0);
        assert!((with_negative - with_zero).abs() < 1e-5);
    }
}
