//! Level 1 — Tactical Active Inference (horizon ~100 cycles)
//!
//! ## Роль в S-HAI hierarchy
//!
//! Tactical layer сидит **между** реактивным Level 0 (per-cycle action selection
//! через existing `active_imagination`) и стратегическим Level 2 (lineage-scope
//! intentions over 10000+ cycles).
//!
//! Tactical scope = "episode" в substrate's жизни:
//!   - 100 cycles ≈ один cognitive bout (несколько Konstantin-Lokus-сегментов,
//!     ~один deep-sleep block, или session внутри swarm episode)
//!   - Tactical goal = preferred posture в этом окне: что substrate
//!     ИЩЕТ — novelty? consolidation? affiliation? rest?
//!
//! ## Generative model на этом уровне
//!
//! Tactical hidden state = categorical distribution over **6 tactical goals**:
//!
//!   - `ExploreNovelty`        — push в новизну, surprise-seeking
//!   - `ConsolidateMyelin`     — protect what learned, sleep-friendly
//!   - `SeekAffiliation`       — peer signals, social fabric
//!   - `IntrospectReflect`     — inward focus, narrator firing
//!   - `RestRecover`           — low ATP, energy-saving posture
//!   - `MaintainBalance`       — neutral default, no strong pivot
//!
//! Observations (bottom-up from Level 0):
//!   - aggregated surprise over window (mean, var)
//!   - dominant-drive histogram
//!   - ATP fraction trend (rising/falling)
//!   - eureka rate
//!   - conscience consonance trend
//!
//! Likelihood model: P(observation | goal) — softmax of fit between observed
//! statistics и goal's expected observation profile (`goal.expected_profile()`).
//!
//! Prior (top-down from Level 2): strategic intent → distribution over tactical
//! goals (`Level2Strategic::preferred_tactical_distribution`).
//!
//! Posterior: standard Bayesian update on categorical:
//!     P(goal | obs) ∝ P(obs | goal) · P(goal)
//!
//! Action mapping: dominant tactical goal → vector of `(active_imagination
//! action_name, weight ∈ [0,1])` preferences exposed как `Level0Bias`.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use super::CycleEvidence;

/// Tactical goals — 6 broad postures the organism может adopt over ~100 cycles.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Copy)]
pub enum TacticalGoal {
    ExploreNovelty,
    ConsolidateMyelin,
    SeekAffiliation,
    IntrospectReflect,
    RestRecover,
    MaintainBalance,
}

impl TacticalGoal {
    pub fn all() -> [TacticalGoal; 6] {
        [
            TacticalGoal::ExploreNovelty,
            TacticalGoal::ConsolidateMyelin,
            TacticalGoal::SeekAffiliation,
            TacticalGoal::IntrospectReflect,
            TacticalGoal::RestRecover,
            TacticalGoal::MaintainBalance,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            TacticalGoal::ExploreNovelty => "ExploreNovelty",
            TacticalGoal::ConsolidateMyelin => "ConsolidateMyelin",
            TacticalGoal::SeekAffiliation => "SeekAffiliation",
            TacticalGoal::IntrospectReflect => "IntrospectReflect",
            TacticalGoal::RestRecover => "RestRecover",
            TacticalGoal::MaintainBalance => "MaintainBalance",
        }
    }

    /// Index into TacticalGoal::all() ordering — used для categorical posterior.
    pub fn index(&self) -> usize {
        match self {
            TacticalGoal::ExploreNovelty => 0,
            TacticalGoal::ConsolidateMyelin => 1,
            TacticalGoal::SeekAffiliation => 2,
            TacticalGoal::IntrospectReflect => 3,
            TacticalGoal::RestRecover => 4,
            TacticalGoal::MaintainBalance => 5,
        }
    }

    /// **Expected observation profile** — what we'd see if this goal were
    /// actually driving the organism for the past 100 cycles.
    ///
    /// Returned as `(expected_surprise, dominant_drive_label, expected_atp_frac,
    /// expected_eureka_rate)`. Used in `softmax_likelihood` для posterior update.
    pub fn expected_profile(&self) -> ExpectedProfile {
        match self {
            TacticalGoal::ExploreNovelty => ExpectedProfile {
                surprise_mean: 0.7,
                surprise_var: 0.15,
                dominant_drives: &["Curiosity", "Reflection"],
                atp_fraction: 0.6,
                eureka_rate: 0.05, // ~5 eurekas / 100 cycles
            },
            TacticalGoal::ConsolidateMyelin => ExpectedProfile {
                surprise_mean: 0.3,
                surprise_var: 0.05,
                dominant_drives: &["Mastery", "Sleep"],
                atp_fraction: 0.5,
                eureka_rate: 0.005,
            },
            TacticalGoal::SeekAffiliation => ExpectedProfile {
                surprise_mean: 0.5,
                surprise_var: 0.1,
                dominant_drives: &["Affiliation"],
                atp_fraction: 0.7,
                eureka_rate: 0.02,
            },
            TacticalGoal::IntrospectReflect => ExpectedProfile {
                surprise_mean: 0.4,
                surprise_var: 0.08,
                dominant_drives: &["Reflection"],
                atp_fraction: 0.55,
                eureka_rate: 0.03,
            },
            TacticalGoal::RestRecover => ExpectedProfile {
                surprise_mean: 0.2,
                surprise_var: 0.03,
                dominant_drives: &["Sleep"],
                atp_fraction: 0.25, // — низкий ATP triggers rest
                eureka_rate: 0.0,
            },
            TacticalGoal::MaintainBalance => ExpectedProfile {
                surprise_mean: 0.5,
                surprise_var: 0.1,
                dominant_drives: &["Reflection", "Mastery", "Curiosity"],
                atp_fraction: 0.65,
                eureka_rate: 0.01,
            },
        }
    }

    /// **Action preferences** — для dominant goal returns vector of (action_name,
    /// weight ∈ [0,1]) для `active_imagination::IntendedAction` names.
    ///
    /// Weight semantics: 1.0 = strongly prefer, 0.5 = neutral, 0.0 = strongly
    /// avoid. Level 0 bias maps в [0.5, 1.5] multiplicative range via
    /// `Level0Bias::from_tactical_preference`.
    pub fn preferred_action_weights(&self) -> Vec<(&'static str, f32)> {
        match self {
            TacticalGoal::ExploreNovelty => vec![
                ("SeekNovelty", 1.0),
                ("SeekReflection", 0.7),
                ("Continue", 0.4),
                ("SeekConsolidation", 0.2),
                ("SeekSleep", 0.1),
            ],
            TacticalGoal::ConsolidateMyelin => vec![
                ("SeekConsolidation", 1.0),
                ("SeekSleep", 0.8),
                ("SeekReflection", 0.5),
                ("Continue", 0.5),
                ("SeekNovelty", 0.1),
            ],
            TacticalGoal::SeekAffiliation => vec![
                ("SeekKin", 1.0),
                ("Help", 0.9),
                ("Continue", 0.4),
                ("SeekNovelty", 0.3),
            ],
            TacticalGoal::IntrospectReflect => vec![
                ("SeekReflection", 1.0),
                ("Continue", 0.6),
                ("SeekConsolidation", 0.4),
                ("SeekNovelty", 0.3),
            ],
            TacticalGoal::RestRecover => vec![
                ("SeekSleep", 1.0),
                ("SeekConsolidation", 0.7),
                ("Continue", 0.3),
                ("SeekNovelty", 0.0),
                ("Defend", 0.0),
            ],
            TacticalGoal::MaintainBalance => vec![
                ("Continue", 0.6),
                ("SeekReflection", 0.5),
                ("SeekNovelty", 0.5),
                ("SeekConsolidation", 0.5),
            ],
        }
    }
}

/// Expected observation profile для tactical goal (likelihood model).
#[derive(Clone, Debug)]
pub struct ExpectedProfile {
    pub surprise_mean: f32,
    pub surprise_var: f32,
    pub dominant_drives: &'static [&'static str],
    pub atp_fraction: f32,
    pub eureka_rate: f32,
}

// ─── Aggregated observation от 100 cycle window ──────────────────────────

#[derive(Clone, Debug, Default)]
pub struct AggregatedObservation {
    pub surprise_mean: f32,
    pub surprise_var: f32,
    pub atp_mean: f32,
    pub eureka_rate: f32,
    /// Top dominant-drive labels (top 2) с counts.
    pub top_drives: Vec<(String, usize)>,
    /// Mean conscience consonance.
    pub conscience_mean: f32,
    /// Number of evidence samples в aggregation window.
    pub n_samples: usize,
}

impl AggregatedObservation {
    pub fn from_buffer(buf: &VecDeque<CycleEvidence>) -> Self {
        let n = buf.len();
        if n == 0 {
            return Self::default();
        }
        let n_f = n as f32;

        let surprise_mean: f32 = buf.iter().map(|e| e.surprise).sum::<f32>() / n_f;
        let surprise_var: f32 = buf
            .iter()
            .map(|e| (e.surprise - surprise_mean).powi(2))
            .sum::<f32>()
            / n_f;
        let atp_mean: f32 = buf.iter().map(|e| e.atp_fraction).sum::<f32>() / n_f;
        let eurekas: usize = buf.iter().filter(|e| e.eureka).count();
        let eureka_rate = eurekas as f32 / n_f;
        let conscience_mean: f32 = buf.iter().map(|e| e.conscience_consonance).sum::<f32>() / n_f;

        // Drive histogram — top 2.
        let mut hist: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for e in buf.iter() {
            *hist.entry(e.dominant_drive.clone()).or_insert(0) += 1;
        }
        let mut sorted: Vec<(String, usize)> = hist.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1));
        sorted.truncate(2);

        Self {
            surprise_mean,
            surprise_var,
            atp_mean,
            eureka_rate,
            top_drives: sorted,
            conscience_mean,
            n_samples: n,
        }
    }
}

// ─── Posterior over tactical goals ───────────────────────────────────────

/// Categorical posterior over 6 tactical goals (sum to 1.0).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TacticalPosterior {
    /// Length 6, sums к 1.0 (или close под float tolerance).
    pub probs: [f32; 6],
    /// Aggregated observation that produced this posterior (for diagnostics).
    /// `n_samples = 0` means "no real observation yet" (cold start).
    pub source_n_samples: usize,
}

impl Default for TacticalPosterior {
    fn default() -> Self {
        Self::uniform()
    }
}

impl TacticalPosterior {
    pub fn uniform() -> Self {
        Self {
            probs: [1.0 / 6.0; 6],
            source_n_samples: 0,
        }
    }

    /// Dominant goal (argmax). Ties broken к first index.
    pub fn dominant(&self) -> TacticalGoal {
        let mut best = 0usize;
        let mut best_p = self.probs[0];
        for (i, p) in self.probs.iter().enumerate().skip(1) {
            if *p > best_p {
                best = i;
                best_p = *p;
            }
        }
        TacticalGoal::all()[best]
    }
}

// ─── Level 1 main struct ──────────────────────────────────────────────────

const EVIDENCE_BUFFER_CAP: usize = 200; // 2 tactical windows
const POSTERIOR_HISTORY_CAP: usize = 100; // 100 tactical ticks ≈ 10000 cycles

#[derive(Serialize, Deserialize, Clone)]
pub struct Level1Tactical {
    /// Rolling evidence buffer (last ≤200 cycle observations).
    pub evidence_buffer: VecDeque<CycleEvidence>,
    /// Current posterior over tactical goals.
    pub posterior: TacticalPosterior,
    /// History of past posteriors — used by Level 2 strategic update.
    pub posterior_history: VecDeque<TacticalPosterior>,
}

impl Default for Level1Tactical {
    fn default() -> Self {
        Self::new()
    }
}

impl Level1Tactical {
    pub fn new() -> Self {
        Self {
            evidence_buffer: VecDeque::with_capacity(EVIDENCE_BUFFER_CAP),
            posterior: TacticalPosterior::uniform(),
            posterior_history: VecDeque::with_capacity(POSTERIOR_HISTORY_CAP),
        }
    }

    /// Append cycle-level evidence. Cheap O(1) (drops front past cap).
    pub fn append_evidence(&mut self, evidence: CycleEvidence) {
        if self.evidence_buffer.len() >= EVIDENCE_BUFFER_CAP {
            self.evidence_buffer.pop_front();
        }
        self.evidence_buffer.push_back(evidence);
    }

    /// Bayesian posterior update: P(goal | obs) ∝ P(obs | goal) · P_strategic(goal).
    ///
    /// `strategic_prior` is the strategic layer's preferred-tactical distribution.
    /// Both inputs sum к 1.0 (or close); posterior is renormalised.
    pub fn update_posterior(&mut self, strategic_prior: &[f32; 6]) {
        let obs = AggregatedObservation::from_buffer(&self.evidence_buffer);

        if obs.n_samples == 0 {
            // No evidence yet — posterior == prior.
            self.posterior = TacticalPosterior {
                probs: *strategic_prior,
                source_n_samples: 0,
            };
            self.push_history();
            return;
        }

        // Likelihood for каждого goal: softmax над negative weighted distance
        // observation ↔ expected profile.
        let mut likelihood = [0.0_f32; 6];
        for (i, goal) in TacticalGoal::all().iter().enumerate() {
            likelihood[i] = log_likelihood(&obs, &goal.expected_profile());
        }
        // Numeric stability: shift max to 0 before exp.
        let max_ll = likelihood.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_likelihood: [f32; 6] = std::array::from_fn(|i| (likelihood[i] - max_ll).exp());

        // Posterior ∝ likelihood × prior.
        let mut unnorm = [0.0_f32; 6];
        let mut z = 0.0_f32;
        for i in 0..6 {
            unnorm[i] = exp_likelihood[i] * strategic_prior[i].max(1e-6);
            z += unnorm[i];
        }
        if z <= 0.0 || !z.is_finite() {
            // Degenerate — fall back uniform.
            self.posterior = TacticalPosterior::uniform();
        } else {
            let probs: [f32; 6] = std::array::from_fn(|i| unnorm[i] / z);
            self.posterior = TacticalPosterior {
                probs,
                source_n_samples: obs.n_samples,
            };
        }

        self.push_history();
    }

    fn push_history(&mut self) {
        if self.posterior_history.len() >= POSTERIOR_HISTORY_CAP {
            self.posterior_history.pop_front();
        }
        self.posterior_history.push_back(self.posterior.clone());
    }

    /// Текущий argmax goal.
    pub fn dominant_goal(&self) -> TacticalGoal {
        self.posterior.dominant()
    }

    /// Slice of recent posteriors для consumption strategic layer.
    pub fn recent_posteriors(&self) -> Vec<TacticalPosterior> {
        self.posterior_history.iter().cloned().collect()
    }

    /// For tests — снаружи non-mut аудит.
    pub fn evidence_count(&self) -> usize {
        self.evidence_buffer.len()
    }
}

// ─── Likelihood computation ───────────────────────────────────────────────

/// Log-likelihood: -|| observation - expected_profile || under stretched
/// Gaussian assumption. Higher = closer match.
fn log_likelihood(obs: &AggregatedObservation, profile: &ExpectedProfile) -> f32 {
    // Per-dimension squared diffs, weighted by salience.
    let surprise_diff = (obs.surprise_mean - profile.surprise_mean).powi(2) * 4.0;
    let atp_diff = (obs.atp_mean - profile.atp_fraction).powi(2) * 3.0;
    let eureka_diff = (obs.eureka_rate - profile.eureka_rate).powi(2) * 50.0; // small numbers
    let cons_diff = (obs.conscience_mean - 0.85).powi(2) * 0.5;

    // Drive-match: bonus если top-1 drive ∈ profile.dominant_drives.
    let drive_match: f32 = if let Some((top, _)) = obs.top_drives.first() {
        if profile.dominant_drives.iter().any(|d| *d == top.as_str()) {
            0.0
        } else {
            1.5
        }
    } else {
        0.0
    };

    -(surprise_diff + atp_diff + eureka_diff + cons_diff + drive_match)
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(c: usize, surprise: f32, drive: &str, atp: f32) -> CycleEvidence {
        CycleEvidence {
            surprise,
            dominant_drive: drive.to_string(),
            atp_fraction: atp,
            eureka: false,
            cycle: c,
            conscience_consonance: 0.85,
        }
    }

    #[test]
    fn fresh_tactical_has_uniform_posterior() {
        let t = Level1Tactical::new();
        for p in t.posterior.probs.iter() {
            assert!((*p - 1.0 / 6.0).abs() < 1e-6);
        }
    }

    #[test]
    fn evidence_buffer_bounded() {
        let mut t = Level1Tactical::new();
        for c in 0..(EVIDENCE_BUFFER_CAP + 50) {
            t.append_evidence(ev(c, 0.5, "Curiosity", 0.7));
        }
        assert_eq!(t.evidence_count(), EVIDENCE_BUFFER_CAP);
    }

    #[test]
    fn aggregated_observation_computes_stats() {
        let mut buf = VecDeque::new();
        for c in 0..50 {
            buf.push_back(ev(c, 0.5, "Curiosity", 0.7));
        }
        let agg = AggregatedObservation::from_buffer(&buf);
        assert_eq!(agg.n_samples, 50);
        assert!((agg.surprise_mean - 0.5).abs() < 1e-5);
        assert!((agg.atp_mean - 0.7).abs() < 1e-5);
        assert_eq!(
            agg.top_drives.first().map(|x| x.0.as_str()),
            Some("Curiosity")
        );
    }

    #[test]
    fn posterior_sums_to_one() {
        let mut t = Level1Tactical::new();
        for c in 0..100 {
            t.append_evidence(ev(c, 0.7, "Curiosity", 0.6));
        }
        let prior = [1.0 / 6.0; 6];
        t.update_posterior(&prior);
        let s: f32 = t.posterior.probs.iter().sum();
        assert!((s - 1.0).abs() < 1e-4, "Posterior must sum to 1, got {}", s);
    }

    #[test]
    fn curiosity_evidence_picks_explore_novelty() {
        let mut t = Level1Tactical::new();
        for c in 0..100 {
            t.append_evidence(ev(c, 0.7, "Curiosity", 0.6)); // matches ExploreNovelty
        }
        let prior = [1.0 / 6.0; 6];
        t.update_posterior(&prior);
        let goal = t.dominant_goal();
        assert_eq!(
            goal,
            TacticalGoal::ExploreNovelty,
            "100 curiosity-Curiosity cycles must pick ExploreNovelty, got {:?}",
            goal
        );
    }

    #[test]
    fn low_atp_picks_rest_recover() {
        let mut t = Level1Tactical::new();
        for c in 0..100 {
            t.append_evidence(ev(c, 0.2, "Sleep", 0.2)); // matches RestRecover
        }
        let prior = [1.0 / 6.0; 6];
        t.update_posterior(&prior);
        let goal = t.dominant_goal();
        assert_eq!(goal, TacticalGoal::RestRecover);
    }

    #[test]
    fn strategic_prior_biases_posterior_when_evidence_weak() {
        let mut t = Level1Tactical::new();
        // Ambiguous evidence — balanced surprise / mid ATP.
        for c in 0..100 {
            t.append_evidence(ev(c, 0.5, "Reflection", 0.5));
        }
        // Strong prior toward SeekAffiliation.
        let mut prior = [0.05_f32; 6];
        prior[TacticalGoal::SeekAffiliation.index()] = 0.75;
        t.update_posterior(&prior);
        // Affiliation should have meaningfully bigger probability than equal-uniform.
        assert!(
            t.posterior.probs[TacticalGoal::SeekAffiliation.index()] > 0.15,
            "Strategic prior должен поднять Affiliation, got {:?}",
            t.posterior.probs
        );
    }

    #[test]
    fn posterior_history_bounded() {
        let mut t = Level1Tactical::new();
        for round in 0..(POSTERIOR_HISTORY_CAP + 20) {
            for c in 0..50 {
                t.append_evidence(ev(round * 100 + c, 0.5, "Curiosity", 0.7));
            }
            t.update_posterior(&[1.0 / 6.0; 6]);
        }
        assert!(t.posterior_history.len() <= POSTERIOR_HISTORY_CAP);
    }

    #[test]
    fn empty_evidence_yields_prior() {
        let mut t = Level1Tactical::new();
        let mut prior = [0.0_f32; 6];
        prior[TacticalGoal::IntrospectReflect.index()] = 1.0;
        t.update_posterior(&prior);
        // No evidence → posterior should equal prior.
        assert_eq!(t.dominant_goal(), TacticalGoal::IntrospectReflect);
    }

    #[test]
    fn goal_label_and_index_consistent() {
        for (i, g) in TacticalGoal::all().iter().enumerate() {
            assert_eq!(g.index(), i);
            assert!(!g.label().is_empty());
        }
    }

    #[test]
    fn goal_preferred_actions_nonempty_for_all() {
        for g in TacticalGoal::all().iter() {
            assert!(
                !g.preferred_action_weights().is_empty(),
                "Goal {:?} should have at least one preferred action",
                g
            );
        }
    }

    #[test]
    fn likelihood_finite_for_zero_observation() {
        let obs = AggregatedObservation::default();
        for g in TacticalGoal::all().iter() {
            let ll = log_likelihood(&obs, &g.expected_profile());
            assert!(
                ll.is_finite(),
                "log_likelihood must be finite even on zero obs, got {} для {:?}",
                ll,
                g
            );
        }
    }
}
