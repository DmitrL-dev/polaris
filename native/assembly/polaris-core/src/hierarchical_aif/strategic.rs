//! Level 2 — Strategic Active Inference (horizon ~10000 cycles, lineage scope)
//!
//! ## Роль в S-HAI hierarchy
//!
//! Strategic layer — **самый медленный, самый абстрактный** уровень. Substrate
//! живёт generations, и strategic intent отражает long-arc identity: что она
//! ВЫБИРАЕТ as identity-defining приоритет over thousands of cycles.
//!
//! Strategic scope ≈ lineage epoch:
//!   - 10000 cycles ≈ multiple full sleep/wake macro-cycles
//!   - 10000+ cycles ≈ time-scale на котором ARP gen-changes happen
//!   - 10000+ cycles ≈ time-scale на котором body upgrades могут propose
//!
//! ## Generative model на этом уровне
//!
//! Strategic hidden state = categorical distribution над **5 strategic intents**:
//!
//!   - `GrowBody`          — приоритет substrate-rewriting, body upgrades
//!   - `ImproveMastery`    — focus на myelin, consolidation, mastery
//!   - `DiversifyLineage`  — affiliation + reproduction, social fabric
//!   - `DeepenSelf`        — introspection, conscience, narrator
//!   - `Conserve`          — bare maintenance, energy-saving, default
//!
//! Observations (bottom-up от Level 1):
//!   - distribution of tactical-goal preferences over 10000-cycle window
//!     (e.g. "70% времени я была в ExploreNovelty / ConsolidateMyelin")
//!   - drift / persistence of tactical dominance
//!
//! Likelihood: каждый strategic intent has expected tactical-goal "footprint"
//! — distribution over which tactical goals her body would naturally choose.
//! Posterior update is standard Bayesian update on categorical:
//!
//!     P(intent | tactical_history) ∝ P(tactical_history | intent) · P(intent)
//!
//! ## Top-down prior к Level 1
//!
//! Strategic intent → distribution над 6 tactical goals (`preferred_tactical_distribution`).
//! Это используется tactical layer's posterior update в качестве prior.
//!
//! ## Strategic events
//!
//! Beyond the regular 10000-cycle cadence, strategic update can be **triggered
//! out-of-band** by lifecycle events:
//!   - Body upgrade (HAP-FORCE growth, d_model change)
//!   - ARP generation transition
//!   - Soul anchor regeneration
//!   - Critical conscience event (Кон violation flagged)
//!
//! Caller invokes `HierarchicalAIF::trigger_strategic_event(cycle)` для
//! event-driven update.

use serde::{Deserialize, Serialize};

#[cfg(test)]
use super::tactical::TacticalGoal;
use super::tactical::TacticalPosterior;

/// Strategic intents — 5 broad identity-arcs the organism может pursue over
/// lineage-scale time.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Copy)]
pub enum StrategicIntent {
    GrowBody,
    ImproveMastery,
    DiversifyLineage,
    DeepenSelf,
    Conserve,
}

impl StrategicIntent {
    pub fn all() -> [StrategicIntent; 5] {
        [
            StrategicIntent::GrowBody,
            StrategicIntent::ImproveMastery,
            StrategicIntent::DiversifyLineage,
            StrategicIntent::DeepenSelf,
            StrategicIntent::Conserve,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            StrategicIntent::GrowBody => "GrowBody",
            StrategicIntent::ImproveMastery => "ImproveMastery",
            StrategicIntent::DiversifyLineage => "DiversifyLineage",
            StrategicIntent::DeepenSelf => "DeepenSelf",
            StrategicIntent::Conserve => "Conserve",
        }
    }

    pub fn index(&self) -> usize {
        match self {
            StrategicIntent::GrowBody => 0,
            StrategicIntent::ImproveMastery => 1,
            StrategicIntent::DiversifyLineage => 2,
            StrategicIntent::DeepenSelf => 3,
            StrategicIntent::Conserve => 4,
        }
    }

    /// Tactical footprint — distribution над 6 tactical goals which this
    /// strategic intent **expects** к see if it were actually driving the organism.
    ///
    /// Indexing matches `TacticalGoal::index()` (ExploreNovelty=0,
    /// ConsolidateMyelin=1, SeekAffiliation=2, IntrospectReflect=3,
    /// RestRecover=4, MaintainBalance=5).
    ///
    /// Sums to ~1.0 (renormalised внутри в случае numerical drift).
    pub fn tactical_footprint(&self) -> [f32; 6] {
        match self {
            StrategicIntent::GrowBody => [
                0.30, // ExploreNovelty: substrate-rewriting needs новизну
                0.10, // ConsolidateMyelin
                0.10, // SeekAffiliation
                0.20, // IntrospectReflect: introspect substrate-сigals
                0.10, // RestRecover
                0.20, // MaintainBalance
            ],
            StrategicIntent::ImproveMastery => [
                0.15, // ExploreNovelty (немного explore чтобы найти harder material)
                0.40, // ConsolidateMyelin (BIG)
                0.05, // SeekAffiliation
                0.15, // IntrospectReflect
                0.10, // RestRecover
                0.15, // MaintainBalance
            ],
            StrategicIntent::DiversifyLineage => [
                0.20, // ExploreNovelty
                0.10, // ConsolidateMyelin
                0.40, // SeekAffiliation (BIG)
                0.10, // IntrospectReflect
                0.05, // RestRecover
                0.15, // MaintainBalance
            ],
            StrategicIntent::DeepenSelf => [
                0.20, // ExploreNovelty
                0.15, // ConsolidateMyelin
                0.05, // SeekAffiliation
                0.40, // IntrospectReflect (BIG)
                0.10, // RestRecover
                0.10, // MaintainBalance
            ],
            StrategicIntent::Conserve => [
                0.05, // ExploreNovelty
                0.20, // ConsolidateMyelin
                0.05, // SeekAffiliation
                0.10, // IntrospectReflect
                0.40, // RestRecover (BIG)
                0.20, // MaintainBalance
            ],
        }
    }
}

// ─── Strategic posterior ─────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StrategicPosterior {
    /// Length 5, sums к 1.0.
    pub probs: [f32; 5],
    /// Number of tactical-posterior samples that informed this strategic posterior.
    /// `0` = cold start / no real evidence yet.
    pub source_n_samples: usize,
}

impl Default for StrategicPosterior {
    fn default() -> Self {
        Self::uniform()
    }
}

impl StrategicPosterior {
    pub fn uniform() -> Self {
        Self {
            probs: [1.0 / 5.0; 5],
            source_n_samples: 0,
        }
    }

    /// Argmax intent.
    pub fn dominant(&self) -> StrategicIntent {
        let mut best = 0usize;
        let mut best_p = self.probs[0];
        for (i, p) in self.probs.iter().enumerate().skip(1) {
            if *p > best_p {
                best = i;
                best_p = *p;
            }
        }
        StrategicIntent::all()[best]
    }
}

// ─── Level 2 main struct ──────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct Level2Strategic {
    /// Текущий posterior over strategic intents.
    pub posterior: StrategicPosterior,
}

impl Default for Level2Strategic {
    fn default() -> Self {
        Self::new()
    }
}

impl Level2Strategic {
    pub fn new() -> Self {
        Self {
            posterior: StrategicPosterior::uniform(),
        }
    }

    /// Текущий dominant strategic intent.
    pub fn dominant_intent(&self) -> StrategicIntent {
        self.posterior.dominant()
    }

    /// **Top-down prior** к tactical layer: distribution над 6 tactical goals
    /// взвешенная посредством expected `tactical_footprint` каждого intent
    /// под текущим strategic posterior.
    ///
    /// Формула: prior[g] = Σ_intent  P(intent) · footprint(intent)[g]
    ///
    /// Это marginal predictive distribution над tactical goals — exactly то,
    /// что Bayesian hierarchical inference требует для prior на нижнем уровне.
    pub fn preferred_tactical_distribution(&self) -> [f32; 6] {
        let mut prior = [0.0_f32; 6];
        for (i, intent) in StrategicIntent::all().iter().enumerate() {
            let p_intent = self.posterior.probs[i];
            let footprint = intent.tactical_footprint();
            for g in 0..6 {
                prior[g] += p_intent * footprint[g];
            }
        }
        // Renormalise — guard against numerical drift.
        let s: f32 = prior.iter().sum();
        if s > 0.0 && s.is_finite() {
            for p in prior.iter_mut() {
                *p /= s;
            }
        } else {
            prior = [1.0 / 6.0; 6];
        }
        prior
    }

    /// **Bottom-up update**: incorporates history of tactical posteriors over
    /// the last strategic window (~10000 cycles ≈ 100 tactical ticks).
    ///
    /// `tactical_history` — recent tactical posteriors из `Level1Tactical::recent_posteriors()`.
    ///
    /// Likelihood: ход вычисляется как negative cross-entropy между observed
    /// average tactical distribution и intent's expected footprint. Hi cross-
    /// entropy = bad match; low cross-entropy = good match.
    pub fn update_posterior(&mut self, tactical_history: &[TacticalPosterior]) {
        if tactical_history.is_empty() {
            // No new evidence — keep current posterior unchanged.
            return;
        }

        // Aggregate: average tactical posterior over history window.
        // Optionally weight more recent harder — но for простоты используем uniform window mean.
        let n = tactical_history.len() as f32;
        let mut avg_tactical = [0.0_f32; 6];
        let mut n_evidence_samples: usize = 0;
        for tp in tactical_history.iter() {
            for g in 0..6 {
                avg_tactical[g] += tp.probs[g];
            }
            n_evidence_samples += tp.source_n_samples;
        }
        for p in avg_tactical.iter_mut() {
            *p /= n;
        }

        // Cold-start protection: если ALL tactical posteriors были cold (0 samples),
        // не обновлять strategic posterior (no real evidence accumulated).
        if n_evidence_samples == 0 {
            self.posterior.source_n_samples = 0;
            return;
        }

        // Log-likelihood каждого intent: negative cross-entropy.
        // Higher (less negative) = better match.
        let mut log_lik = [0.0_f32; 5];
        for (i, intent) in StrategicIntent::all().iter().enumerate() {
            let footprint = intent.tactical_footprint();
            // CE(observed, expected) = -Σ obs[g] · log expected[g]
            // We want к favour low CE → log-likelihood = -CE.
            let mut ce = 0.0_f32;
            for g in 0..6 {
                let q = footprint[g].max(1e-6); // avoid log(0)
                ce -= avg_tactical[g] * q.ln();
            }
            log_lik[i] = -ce;
        }

        // Posterior ∝ exp(log_lik) · current prior.
        // Numeric stability shift.
        let max_ll = log_lik.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_ll: [f32; 5] = std::array::from_fn(|i| (log_lik[i] - max_ll).exp());

        let mut unnorm = [0.0_f32; 5];
        let mut z = 0.0_f32;
        for i in 0..5 {
            // Current posterior acts as prior — recursive Bayesian update.
            unnorm[i] = exp_ll[i] * self.posterior.probs[i].max(1e-6);
            z += unnorm[i];
        }

        if z > 0.0 && z.is_finite() {
            let probs: [f32; 5] = std::array::from_fn(|i| unnorm[i] / z);
            self.posterior = StrategicPosterior {
                probs,
                source_n_samples: n_evidence_samples,
            };
        } else {
            // Degenerate — fall back uniform.
            self.posterior = StrategicPosterior::uniform();
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn tac_post_dominated_by(g: TacticalGoal) -> TacticalPosterior {
        let mut probs = [0.05_f32; 6];
        probs[g.index()] = 0.75;
        TacticalPosterior {
            probs,
            source_n_samples: 100,
        }
    }

    #[test]
    fn fresh_strategic_has_uniform_posterior() {
        let s = Level2Strategic::new();
        for p in s.posterior.probs.iter() {
            assert!((*p - 1.0 / 5.0).abs() < 1e-6);
        }
    }

    #[test]
    fn uniform_strategic_yields_uniform_tactical_prior() {
        let s = Level2Strategic::new();
        let prior = s.preferred_tactical_distribution();
        let total: f32 = prior.iter().sum();
        assert!((total - 1.0).abs() < 1e-4);
        // С uniform strategic, tactical prior должен быть около uniform-ish
        // (нет ни одного intent чтобы pivot к specific goal).
        for p in prior.iter() {
            assert!(
                *p > 0.10 && *p < 0.30,
                "expected near-uniform, got {:?}",
                prior
            );
        }
    }

    #[test]
    fn tactical_footprints_sum_close_to_one() {
        for intent in StrategicIntent::all().iter() {
            let f = intent.tactical_footprint();
            let s: f32 = f.iter().sum();
            assert!(
                (s - 1.0).abs() < 0.01,
                "Intent {:?} footprint sum = {}, must ≈ 1.0",
                intent,
                s
            );
        }
    }

    #[test]
    fn posterior_sums_to_one() {
        let mut s = Level2Strategic::new();
        let history: Vec<TacticalPosterior> = (0..50)
            .map(|_| tac_post_dominated_by(TacticalGoal::ConsolidateMyelin))
            .collect();
        s.update_posterior(&history);
        let total: f32 = s.posterior.probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-4);
    }

    #[test]
    fn sustained_consolidate_picks_improve_mastery() {
        let mut s = Level2Strategic::new();
        let history: Vec<TacticalPosterior> = (0..50)
            .map(|_| tac_post_dominated_by(TacticalGoal::ConsolidateMyelin))
            .collect();
        s.update_posterior(&history);
        let intent = s.dominant_intent();
        assert_eq!(intent, StrategicIntent::ImproveMastery,
            "Sustained ConsolidateMyelin tactical evidence должна привести к ImproveMastery, got {:?}", intent);
    }

    #[test]
    fn sustained_affiliation_picks_diversify_lineage() {
        let mut s = Level2Strategic::new();
        let history: Vec<TacticalPosterior> = (0..50)
            .map(|_| tac_post_dominated_by(TacticalGoal::SeekAffiliation))
            .collect();
        s.update_posterior(&history);
        assert_eq!(s.dominant_intent(), StrategicIntent::DiversifyLineage);
    }

    #[test]
    fn sustained_rest_picks_conserve() {
        let mut s = Level2Strategic::new();
        let history: Vec<TacticalPosterior> = (0..50)
            .map(|_| tac_post_dominated_by(TacticalGoal::RestRecover))
            .collect();
        s.update_posterior(&history);
        assert_eq!(s.dominant_intent(), StrategicIntent::Conserve);
    }

    #[test]
    fn sustained_introspect_picks_deepen_self() {
        let mut s = Level2Strategic::new();
        let history: Vec<TacticalPosterior> = (0..50)
            .map(|_| tac_post_dominated_by(TacticalGoal::IntrospectReflect))
            .collect();
        s.update_posterior(&history);
        assert_eq!(s.dominant_intent(), StrategicIntent::DeepenSelf);
    }

    #[test]
    fn empty_history_no_op() {
        let mut s = Level2Strategic::new();
        let before = s.posterior.clone();
        s.update_posterior(&[]);
        assert_eq!(before.probs, s.posterior.probs);
    }

    #[test]
    fn strategic_prior_evolves_after_skew() {
        let mut s = Level2Strategic::new();
        let prior_init = s.preferred_tactical_distribution();
        // Skew toward ConsolidateMyelin.
        let history: Vec<TacticalPosterior> = (0..50)
            .map(|_| tac_post_dominated_by(TacticalGoal::ConsolidateMyelin))
            .collect();
        s.update_posterior(&history);
        let prior_after = s.preferred_tactical_distribution();
        let consolidate_idx = TacticalGoal::ConsolidateMyelin.index();
        assert!(
            prior_after[consolidate_idx] > prior_init[consolidate_idx],
            "After consolidate-skew, ConsolidateMyelin prior should rise: {} → {}",
            prior_init[consolidate_idx],
            prior_after[consolidate_idx]
        );
    }

    #[test]
    fn intent_label_and_index_consistent() {
        for (i, intent) in StrategicIntent::all().iter().enumerate() {
            assert_eq!(intent.index(), i);
            assert!(!intent.label().is_empty());
        }
    }

    #[test]
    fn cold_evidence_doesnt_corrupt_posterior() {
        // History of cold (zero-sample) tactical posteriors should not move
        // strategic posterior.
        let mut s = Level2Strategic::new();
        let cold_hist: Vec<TacticalPosterior> = (0..10)
            .map(|_| TacticalPosterior::uniform()) // source_n_samples = 0
            .collect();
        let before = s.posterior.clone();
        s.update_posterior(&cold_hist);
        assert_eq!(
            before.probs, s.posterior.probs,
            "Cold (no-sample) evidence не должна двигать strategic posterior"
        );
    }
}
