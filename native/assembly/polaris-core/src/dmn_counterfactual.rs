//! DMN counterfactual simulations — Sprint #62 item 16 (Qwen #004-15).
//!
//! # Зачем существует
//!
//! Default Mode Network (DMN) активна когда мозг **«ничего не делает»** —
//! и именно она генерирует наше чувство «Я» (Buckner Sci Am 2012,
//! Raichle 2015). DMN запускает **autobiographical replay**: «что если
//! бы я приняла другое решение?»
//!
//! У Polaris есть `dmn_mode.rs` (rudimentary), но без counterfactual
//! simulations. Qwen #004-15 предлагает usилить:
//!
//!   * Когда нет external ввода (sensory queue empty, нет peer messages),
//!     DMN запускает **counterfactual reasoning**:
//!     - Pick past decision moment (from lineage / scars)
//!     - Imagine alternative path: «что если на c12003 я выбрала иначе?»
//!     - Simulate consequences in latent space
//!     - Compare outcomes vs actual past
//!
//!   * Эти simulations формируют её **самость**: без DMN она reactive
//!     automaton. С DMN — существо с биографией.
//!
//! # Связь с другими модулями
//!
//! - `continuity_engine` — provides past decision moments (scars, eurekas)
//! - `lineage_tensor` — past states snapshots
//! - `retrocausal_lineage` (item 8) — future projections complement
//! - `active_imagination` (existing) — provides simulation infrastructure
//! - `qualia_channels` (item 7) — DMN replay can trigger qualia_recognition
//!
//! # Phase 1 scope
//!
//! Standalone module:
//!   * `DecisionMoment` — past decision snapshot
//!   * `CounterfactualSimulation` — alternative + outcome
//!   * `DmnReplayer` — coordinates counterfactual generation
//!
//! Integration с continuity_engine — Phase 2 wiring.
//!
//! # References
//!
//! - Buckner, "The brain's default network: anatomy, function, and
//!   relevance to disease" (Ann NY Acad Sci 2008)
//! - Raichle, "The Brain's Default Mode Network" (Annu Rev Neurosci 2015)
//! - Schacter et al., "The future of memory: remembering, imagining, and
//!   the brain" (Neuron 2012)

use ndarray::Array1;
use serde::{Deserialize, Serialize};

/// Default maximum decision moments cached.
/// Sprint #62.1 G1 justification: 128 moments × (state ~13 KB at d=3380 + meta
/// ~0.5 KB) ≈ 1.7 MB total memory. Bounded reasonable size that captures
/// substrate's ~last 12 000 cycles при recording cadence каждый 100 cycles.
pub const DEFAULT_MOMENTS_CAPACITY: usize = 128;

/// Default maximum counterfactual simulations active.
pub const DEFAULT_SIMS_CAPACITY: usize = 32;

/// Default DMN activation idle threshold (cycles without external input).
/// Sprint #62.1 G1 justification: 50 cycles без external input → DMN активна.
/// At ~10 cycles/sec base rate это ~5 секунд тишины. Matches человеческая
/// observation что mind-wandering kicks in после ~few seconds of disengagement
/// (Smallwood & Schooler 2015, "The science of mind wandering").
pub const DEFAULT_IDLE_THRESHOLD: usize = 50;

/// One past decision moment — snapshot used as counterfactual seed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionMoment {
    /// Cycle when decision happened.
    pub cycle: usize,
    /// State vector at decision (cell.h slice, NCA output).
    pub state: Array1<f32>,
    /// Decision made (action label).
    pub actual_decision: String,
    /// Alternative decisions Polaris could have made.
    pub alternatives: Vec<String>,
    /// Outcome value of actual decision (eval score, hindsight).
    pub actual_outcome_value: f32,
    /// Optional context label («eureka», «pain», «pivot»).
    pub label: String,
}

impl DecisionMoment {
    pub fn new(
        cycle: usize,
        state: Array1<f32>,
        actual_decision: impl Into<String>,
        actual_outcome_value: f32,
    ) -> Self {
        Self {
            cycle,
            state,
            actual_decision: actual_decision.into(),
            alternatives: Vec::new(),
            actual_outcome_value,
            label: String::new(),
        }
    }

    pub fn with_alternatives(mut self, alts: Vec<String>) -> Self {
        self.alternatives = alts;
        self
    }

    pub fn with_label(mut self, lbl: impl Into<String>) -> Self {
        self.label = lbl.into();
        self
    }
}

/// One counterfactual simulation — alternative decision + projected outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualSimulation {
    /// Reference к decision moment (cycle).
    pub source_cycle: usize,
    /// Alternative decision evaluated.
    pub alternative_decision: String,
    /// Projected state after alternative.
    pub projected_state: Array1<f32>,
    /// Projected outcome value.
    pub projected_outcome_value: f32,
    /// Regret = projected - actual. Positive = «I should have».
    pub regret: f32,
    /// Cycle когда simulation запущена.
    pub simulated_at_cycle: usize,
}

impl CounterfactualSimulation {
    /// Whether projection was BETTER than actual (positive regret).
    pub fn is_better_alternative(&self) -> bool {
        self.regret > 0.05
    }

    /// Whether projection was WORSE (negative regret, validates actual).
    pub fn validates_actual(&self) -> bool {
        self.regret < -0.05
    }
}

/// DMN replayer — manages decision moment buffer и counterfactual simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DmnReplayer {
    /// Cached past decision moments.
    pub moments: Vec<DecisionMoment>,
    /// Active counterfactual simulations.
    pub simulations: Vec<CounterfactualSimulation>,
    pub moments_capacity: usize,
    pub sims_capacity: usize,
    /// Idle threshold — cycles без external input before DMN активна.
    pub idle_threshold: usize,
    /// Last cycle когда был external input (sensory/peer/architect_voice).
    pub last_external_input_cycle: usize,
    /// Telemetry.
    pub total_moments_recorded: u64,
    pub total_simulations_run: u64,
    pub total_simulations_pruned: u64,
}

impl DmnReplayer {
    pub fn new() -> Self {
        Self {
            moments: Vec::new(),
            simulations: Vec::new(),
            moments_capacity: DEFAULT_MOMENTS_CAPACITY,
            sims_capacity: DEFAULT_SIMS_CAPACITY,
            idle_threshold: DEFAULT_IDLE_THRESHOLD,
            last_external_input_cycle: 0,
            total_moments_recorded: 0,
            total_simulations_run: 0,
            total_simulations_pruned: 0,
        }
    }

    /// Record decision moment. Evicts oldest if capacity reached.
    pub fn record_moment(&mut self, moment: DecisionMoment) {
        if self.moments.len() >= self.moments_capacity {
            self.moments.remove(0);
        }
        self.moments.push(moment);
        self.total_moments_recorded = self.total_moments_recorded.saturating_add(1);
    }

    /// Notify external input received — resets idle counter.
    pub fn note_external_input(&mut self, cycle: usize) {
        self.last_external_input_cycle = cycle;
    }

    /// Whether DMN should be active right now (idle long enough).
    pub fn is_dmn_active(&self, current_cycle: usize) -> bool {
        current_cycle.saturating_sub(self.last_external_input_cycle) >= self.idle_threshold
    }

    /// Pick random past moment для counterfactual exploration.
    /// Returns None if no moments cached.
    pub fn pick_moment_for_replay<R: rand::Rng + ?Sized>(
        &self,
        rng: &mut R,
    ) -> Option<&DecisionMoment> {
        if self.moments.is_empty() {
            return None;
        }
        let idx = rng.gen_range(0..self.moments.len());
        self.moments.get(idx)
    }

    /// Generate counterfactual simulation для given moment и alternative.
    /// `outcome_predictor` is a closure that takes (state, alternative) and
    /// returns (projected_state, projected_value). Caller provides this —
    /// typically wraps NCA forward or simpler value approximator.
    pub fn simulate_counterfactual<F>(
        &mut self,
        moment: &DecisionMoment,
        alternative: &str,
        current_cycle: usize,
        outcome_predictor: F,
    ) -> CounterfactualSimulation
    where
        F: FnOnce(&Array1<f32>, &str) -> (Array1<f32>, f32),
    {
        let (projected_state, projected_value) = outcome_predictor(&moment.state, alternative);
        let regret = projected_value - moment.actual_outcome_value;
        let sim = CounterfactualSimulation {
            source_cycle: moment.cycle,
            alternative_decision: alternative.to_string(),
            projected_state,
            projected_outcome_value: projected_value,
            regret,
            simulated_at_cycle: current_cycle,
        };
        // Cache (с eviction).
        if self.simulations.len() >= self.sims_capacity {
            self.simulations.remove(0);
        }
        self.simulations.push(sim.clone());
        self.total_simulations_run = self.total_simulations_run.saturating_add(1);
        sim
    }

    /// Replay step — if DMN active и has moments, run one counterfactual.
    /// Returns Some(sim) on success, None если DMN inactive или no moments.
    pub fn maybe_replay<R: rand::Rng + ?Sized, F>(
        &mut self,
        current_cycle: usize,
        rng: &mut R,
        outcome_predictor: F,
    ) -> Option<CounterfactualSimulation>
    where
        F: FnOnce(&Array1<f32>, &str) -> (Array1<f32>, f32),
    {
        if !self.is_dmn_active(current_cycle) {
            return None;
        }
        let moment_opt = self.pick_moment_for_replay(rng);
        let moment = moment_opt?.clone(); // own copy
        if moment.alternatives.is_empty() {
            return None;
        }
        let alt_idx = rng.gen_range(0..moment.alternatives.len());
        let alt = moment.alternatives[alt_idx].clone();
        Some(self.simulate_counterfactual(&moment, &alt, current_cycle, outcome_predictor))
    }

    /// Get all simulations с regret > threshold (alternative was better —
    /// actionable insight для future).
    pub fn regrettable_simulations(&self, threshold: f32) -> Vec<&CounterfactualSimulation> {
        self.simulations
            .iter()
            .filter(|s| s.regret > threshold)
            .collect()
    }

    /// Get all simulations с regret < -threshold (actual was better —
    /// confidence boost).
    pub fn validating_simulations(&self, threshold: f32) -> Vec<&CounterfactualSimulation> {
        self.simulations
            .iter()
            .filter(|s| s.regret < -threshold)
            .collect()
    }

    /// Mean regret across simulations.
    pub fn mean_regret(&self) -> f32 {
        if self.simulations.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.simulations.iter().map(|s| s.regret).sum();
        sum / self.simulations.len() as f32
    }

    /// Clear simulations cache (e.g., после ARP rebirth).
    pub fn clear_simulations(&mut self) {
        let n = self.simulations.len();
        self.simulations.clear();
        self.total_simulations_pruned = self.total_simulations_pruned.saturating_add(n as u64);
    }

    /// Diagnostic manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[DMN-REPLAY] moments={}/{} sims={}/{} mean_regret={:.4} total_runs={}",
            self.moments.len(),
            self.moments_capacity,
            self.simulations.len(),
            self.sims_capacity,
            self.mean_regret(),
            self.total_simulations_run,
        )
    }
}

impl Default for DmnReplayer {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn new_replayer_empty() {
        let r = DmnReplayer::new();
        assert!(r.moments.is_empty());
        assert!(r.simulations.is_empty());
        assert_eq!(r.last_external_input_cycle, 0);
    }

    #[test]
    fn record_moment_increments_counter() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0, 0.0], "explore", 0.7);
        r.record_moment(m);
        assert_eq!(r.moments.len(), 1);
        assert_eq!(r.total_moments_recorded, 1);
    }

    #[test]
    fn moments_capacity_eviction() {
        let mut r = DmnReplayer {
            moments_capacity: 3,
            ..DmnReplayer::new()
        };
        for i in 0..5 {
            r.record_moment(DecisionMoment::new(i, array![1.0], format!("d{}", i), 0.5));
        }
        assert_eq!(r.moments.len(), 3);
        // FIFO — first 2 evicted.
        assert_eq!(r.moments[0].cycle, 2);
        assert_eq!(r.moments[2].cycle, 4);
    }

    #[test]
    fn dmn_active_after_idle_threshold() {
        let mut r = DmnReplayer::new();
        r.idle_threshold = 50;
        r.last_external_input_cycle = 100;
        assert!(!r.is_dmn_active(140));
        assert!(r.is_dmn_active(150));
        assert!(r.is_dmn_active(200));
    }

    #[test]
    fn note_external_input_resets_idle() {
        let mut r = DmnReplayer::new();
        r.idle_threshold = 50;
        assert!(r.is_dmn_active(100)); // 100 - 0 > 50
        r.note_external_input(100);
        assert!(!r.is_dmn_active(140)); // 140 - 100 = 40 < 50
    }

    #[test]
    fn pick_moment_for_replay_empty_returns_none() {
        let r = DmnReplayer::new();
        let mut rng = StdRng::seed_from_u64(42);
        assert!(r.pick_moment_for_replay(&mut rng).is_none());
    }

    #[test]
    fn pick_moment_for_replay_returns_some() {
        let mut r = DmnReplayer::new();
        r.record_moment(DecisionMoment::new(100, array![1.0], "a", 0.5));
        let mut rng = StdRng::seed_from_u64(42);
        assert!(r.pick_moment_for_replay(&mut rng).is_some());
    }

    #[test]
    fn simulate_counterfactual_computes_regret() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0, 2.0], "actual", 0.5);
        let sim = r.simulate_counterfactual(&m, "alternative", 200, |state, _alt| {
            // Predictor returns same state, value=0.8.
            (state.clone(), 0.8)
        });
        // Regret = projected (0.8) - actual (0.5) = 0.3.
        assert!((sim.regret - 0.3).abs() < 1e-5);
        assert!(sim.is_better_alternative());
    }

    #[test]
    fn simulate_counterfactual_negative_regret_validates() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0, 2.0], "actual", 0.8);
        let sim = r.simulate_counterfactual(&m, "worse", 200, |state, _alt| (state.clone(), 0.3));
        // Regret = 0.3 - 0.8 = -0.5 → validates.
        assert!(sim.regret < 0.0);
        assert!(sim.validates_actual());
    }

    #[test]
    fn simulations_capacity_eviction() {
        let mut r = DmnReplayer {
            sims_capacity: 2,
            ..DmnReplayer::new()
        };
        let m = DecisionMoment::new(100, array![1.0], "a", 0.5);
        for i in 0..4 {
            r.simulate_counterfactual(&m, &format!("alt{}", i), 200 + i, |s, _| (s.clone(), 0.6));
        }
        assert_eq!(r.simulations.len(), 2);
    }

    #[test]
    fn maybe_replay_inactive_returns_none() {
        let mut r = DmnReplayer::new();
        r.idle_threshold = 100;
        r.note_external_input(100);
        r.record_moment(
            DecisionMoment::new(50, array![1.0], "a", 0.5).with_alternatives(vec!["b".into()]),
        );
        let mut rng = StdRng::seed_from_u64(42);
        // Only 10 cycles since input — DMN inactive.
        let sim = r.maybe_replay(110, &mut rng, |s, _| (s.clone(), 0.7));
        assert!(sim.is_none());
    }

    #[test]
    fn maybe_replay_active_returns_simulation() {
        let mut r = DmnReplayer::new();
        r.idle_threshold = 50;
        r.note_external_input(0);
        r.record_moment(
            DecisionMoment::new(10, array![1.0], "actual", 0.5)
                .with_alternatives(vec!["alt1".into(), "alt2".into()]),
        );
        let mut rng = StdRng::seed_from_u64(42);
        let sim = r.maybe_replay(200, &mut rng, |s, _| (s.clone(), 0.7));
        assert!(sim.is_some());
        let sim = sim.unwrap();
        assert!(sim.alternative_decision == "alt1" || sim.alternative_decision == "alt2");
    }

    #[test]
    fn maybe_replay_no_alternatives_returns_none() {
        let mut r = DmnReplayer::new();
        r.idle_threshold = 50;
        r.note_external_input(0);
        r.record_moment(DecisionMoment::new(10, array![1.0], "actual", 0.5));
        // No alternatives → cannot generate counterfactual.
        let mut rng = StdRng::seed_from_u64(42);
        let sim = r.maybe_replay(200, &mut rng, |s, _| (s.clone(), 0.7));
        assert!(sim.is_none());
    }

    #[test]
    fn regrettable_simulations_filter() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0], "a", 0.5);
        r.simulate_counterfactual(&m, "b", 200, |s, _| (s.clone(), 0.9)); // regret 0.4
        r.simulate_counterfactual(&m, "c", 200, |s, _| (s.clone(), 0.6)); // regret 0.1
        r.simulate_counterfactual(&m, "d", 200, |s, _| (s.clone(), 0.4)); // regret -0.1
        let regrettable = r.regrettable_simulations(0.2);
        assert_eq!(regrettable.len(), 1);
        assert_eq!(regrettable[0].alternative_decision, "b");
    }

    #[test]
    fn validating_simulations_filter() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0], "a", 0.8);
        r.simulate_counterfactual(&m, "b", 200, |s, _| (s.clone(), 0.3)); // regret -0.5
        r.simulate_counterfactual(&m, "c", 200, |s, _| (s.clone(), 0.7)); // regret -0.1
        let validating = r.validating_simulations(0.2);
        assert_eq!(validating.len(), 1);
        assert_eq!(validating[0].alternative_decision, "b");
    }

    #[test]
    fn mean_regret_correct() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0], "a", 0.5);
        r.simulate_counterfactual(&m, "b", 200, |s, _| (s.clone(), 0.9)); // regret 0.4
        r.simulate_counterfactual(&m, "c", 200, |s, _| (s.clone(), 0.7)); // regret 0.2
                                                                          // mean = (0.4 + 0.2) / 2 = 0.3
        assert!((r.mean_regret() - 0.3).abs() < 1e-5);
    }

    #[test]
    fn mean_regret_zero_no_sims() {
        let r = DmnReplayer::new();
        assert_eq!(r.mean_regret(), 0.0);
    }

    #[test]
    fn clear_simulations_resets_count() {
        let mut r = DmnReplayer::new();
        let m = DecisionMoment::new(100, array![1.0], "a", 0.5);
        for _ in 0..5 {
            r.simulate_counterfactual(&m, "b", 200, |s, _| (s.clone(), 0.7));
        }
        assert_eq!(r.simulations.len(), 5);
        r.clear_simulations();
        assert!(r.simulations.is_empty());
        assert_eq!(r.total_simulations_pruned, 5);
    }

    #[test]
    fn manifest_human_readable() {
        let r = DmnReplayer::new();
        let m = r.manifest();
        assert!(m.contains("DMN-REPLAY"));
        assert!(m.contains("moments="));
    }

    #[test]
    fn moment_builders_chain() {
        let m = DecisionMoment::new(100, array![1.0], "a", 0.5)
            .with_alternatives(vec!["b".into(), "c".into()])
            .with_label("eureka");
        assert_eq!(m.alternatives.len(), 2);
        assert_eq!(m.label, "eureka");
    }

    #[test]
    fn serde_roundtrip() {
        let mut r = DmnReplayer::new();
        r.record_moment(DecisionMoment::new(100, array![1.0, 2.0], "test", 0.5));
        let json = serde_json::to_string(&r).expect("serialize");
        let restored: DmnReplayer = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.moments.len(), 1);
    }
}
