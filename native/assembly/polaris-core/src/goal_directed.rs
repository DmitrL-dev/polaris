//! Goal-Directed Learning — Hippocampus Module.
//!
//! Gives the organism episodic memory and hypothesis-driven learning.
//! Without this, 600K cycles produce no qualitative leap because the organism
//! never remembers what it tried or why it failed.
//!
//! Architecture:
//!   Episodes (episodic memory) ← pain/eureka events
//!   Goals (motivation stack) ← derived from patterns in episodes
//!   Hypotheses (active experiments) ← generated from goals + episodes

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

use crate::self_mod::Modification;
use serde::{Deserialize, Serialize};

// ─── Episodic Memory ──────────────────────────────────────────────────────────

/// A single episode: what the organism tried and what happened
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Episode {
    pub cycle: usize,
    pub context: String,
    pub action: String,
    pub outcome: Outcome,
    pub lesson: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum Outcome {
    Success,
    Failure,
    Partial,
    Neutral,
}

// ─── Goals ────────────────────────────────────────────────────────────────────

/// A goal the organism is working toward
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Goal {
    pub description: String,
    pub priority: f32,
    pub subgoals: Vec<Goal>,
    pub status: GoalStatus,
    pub created_cycle: usize,
    pub achieved_cycle: Option<usize>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum GoalStatus {
    Active,
    Achieved,
    Abandoned,
    Blocked,
}

impl Goal {
    pub fn new(description: &str, priority: f32, cycle: usize) -> Self {
        Self {
            description: description.to_string(),
            priority,
            subgoals: Vec::new(),
            status: GoalStatus::Active,
            created_cycle: cycle,
            achieved_cycle: None,
        }
    }

    pub fn achieve(&mut self, cycle: usize) {
        self.status = GoalStatus::Achieved;
        self.achieved_cycle = Some(cycle);
    }

    pub fn abandon(&mut self) {
        self.status = GoalStatus::Abandoned;
    }
}

// ─── Hypotheses ───────────────────────────────────────────────────────────────

/// A hypothesis being tested in the organism's sandbox
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Hypothesis {
    pub statement: String,
    pub modification: HypothesisAction,
    pub baseline_score: f32,
    pub baseline_myelin: f32,
    pub test_duration: usize,
    pub cycles_elapsed: usize,
    pub accumulated_score: f32,
    pub created_cycle: usize,
    pub status: HypothesisStatus,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum HypothesisAction {
    /// Increase learning rate temporarily
    BoostLearningRate(f32),
    /// Decrease learning rate for stability
    ReduceLearningRate(f32),
    /// Reset gate bias to escape local minimum
    ResetGateBias,
    /// Adjust myelin threshold
    AdjustMyelinThreshold(f32),
    /// Prune weakest direction
    PruneDirection(usize),
    /// Increase exploration (higher temperature in dreaming)
    IncreaseExploration,
    /// Focus on a specific knowledge domain
    FocusKnowledge(String),
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum HypothesisStatus {
    Testing,
    Confirmed,
    Rejected,
    Inconclusive,
}

impl Hypothesis {
    pub fn avg_score(&self) -> f32 {
        if self.cycles_elapsed == 0 {
            0.0
        } else {
            self.accumulated_score / self.cycles_elapsed as f32
        }
    }
}

// ─── Strategy Templates ───────────────────────────────────────────────────────

/// Pre-defined strategies for rule-based hypothesis generation.
/// These are patterns observed in ablation studies.
#[derive(Debug, Clone)]
enum Strategy {
    /// Score declining + myelin low → boost learning rate
    BoostPlasticity,
    /// Score declining + myelin high → reduce learning rate (over-crystallized)
    ReducePlasticity,
    /// Long stagnation + low prediction error → need new inputs
    SeekNovelty,
    /// Oscillating scores → reset gate bias
    StabilizeOscillation,
    /// Myelin plateau (low range 0.15-0.35) → adjust threshold
    UnlockMyelin,
    /// Myelin plateau (high range 0.35-0.9) → perturbation burst to escape local minimum
    MyelinPlateauHigh,
    /// Accuracy stagnation → increase exploration temperature
    AccuracyPlateau,
}

// ─── Hippocampus ──────────────────────────────────────────────────────────────

/// The Hippocampus: episodic memory + goal-directed learning.
///
/// Monitors the organism's progress and generates hypotheses
/// when stagnation or pain is detected.
#[derive(Serialize, Deserialize, Clone)]
pub struct Hippocampus {
    /// Episodic memory — bounded ring buffer
    pub episodes: Vec<Episode>,
    pub max_episodes: usize,

    /// Active goals
    pub goals: Vec<Goal>,
    pub max_goals: usize,

    /// Currently active hypothesis (at most one)
    pub active_hypothesis: Option<Hypothesis>,

    /// History of completed hypotheses
    pub hypothesis_history: Vec<Hypothesis>,
    pub max_hypothesis_history: usize,

    /// Pain tracking
    pain_streak: usize,
    pain_threshold: usize,

    /// Score tracking for trend analysis
    recent_scores: Vec<f32>,
    max_recent_scores: usize,

    /// Myelin tracking for plateau detection
    recent_myelins: Vec<f32>,
    max_recent_myelins: usize,
    /// Stagnation counter: cycles where myelin delta < epsilon
    myelin_stagnation_count: usize,

    /// Cooldown between hypotheses (prevent thrashing)
    hypothesis_cooldown: usize,
    last_hypothesis_cycle: usize,

    /// Cognitive Openness Factor (COF) — dynamic threshold scaling
    /// Range: 0.5 (conservative) to 3.0 (aggressively open to change)
    /// Grows during plateaus, shrinks during confirmed growth
    pub cognitive_openness: f32,
    /// How many consecutive hypotheses ended INCONCLUSIVE
    consecutive_inconclusive: usize,
    /// Last cycle when COF was updated
    last_cof_update_cycle: usize,

    /// Total stats
    pub total_hypotheses_tested: usize,
    pub total_confirmed: usize,
    pub total_rejected: usize,
}

impl Hippocampus {
    pub fn new() -> Self {
        Self {
            episodes: Vec::new(),
            max_episodes: 200,
            goals: vec![
                Goal::new("Increase myelin past 0.3", 1.0, 0),
                Goal::new("Achieve 500 eurekas", 0.8, 0),
                Goal::new("Assimilate 100 knowledge facts", 0.6, 0),
            ],
            max_goals: 20,
            active_hypothesis: None,
            hypothesis_history: Vec::new(),
            max_hypothesis_history: 100,
            pain_streak: 0,
            pain_threshold: 10,
            recent_scores: Vec::new(),
            max_recent_scores: 100,
            recent_myelins: Vec::new(),
            max_recent_myelins: 50,
            myelin_stagnation_count: 0,
            hypothesis_cooldown: 5000,
            last_hypothesis_cycle: 0,
            cognitive_openness: 1.0,
            consecutive_inconclusive: 0,
            last_cof_update_cycle: 0,
            total_hypotheses_tested: 0,
            total_confirmed: 0,
            total_rejected: 0,
        }
    }

    // ─── Event Recording ──────────────────────────────────────────────

    /// Record a pain event (negative score / stagnation)
    pub fn record_pain(
        &mut self,
        cycle: usize,
        score: f32,
        myelin: f32,
        last_modification: Option<&str>,
    ) {
        self.pain_streak += 1;
        self.track_score(score);

        let action = last_modification.unwrap_or("none").to_string();
        let context = format!(
            "cycle={}, score={:.3}, myelin={:.4}, pain_streak={}",
            cycle, score, myelin, self.pain_streak
        );

        let episode = Episode {
            cycle,
            context,
            action,
            outcome: Outcome::Failure,
            lesson: format!("Negative score {:.3} at myelin {:.4}", score, myelin),
        };
        self.add_episode(episode);
    }

    /// Record a eureka event (breakthrough)
    pub fn record_eureka(&mut self, cycle: usize, score: f32, myelin: f32) {
        self.pain_streak = 0;
        self.track_score(score);

        let episode = Episode {
            cycle,
            context: format!("cycle={}, score={:.3}, myelin={:.4}", cycle, score, myelin),
            action: "organic_discovery".to_string(),
            outcome: Outcome::Success,
            lesson: format!("Eureka at score {:.3}, myelin {:.4}", score, myelin),
        };
        self.add_episode(episode);

        // Check goal progress
        self.check_goal_progress(cycle, score, myelin);
    }

    /// Record a neutral observation
    pub fn record_observation(&mut self, _cycle: usize, score: f32) {
        self.track_score(score);
        if score >= 0.0 {
            self.pain_streak = 0;
        }
    }

    // ─── Hypothesis Generation ────────────────────────────────────────

    /// Check if we should generate a hypothesis based on current state.
    /// Returns true if a new hypothesis was created.
    pub fn maybe_generate_hypothesis(
        &mut self,
        cycle: usize,
        myelin: f32,
        learning_rate: f32,
        prediction_error: f32,
    ) -> bool {
        // Don't generate if one is already active
        if self.active_hypothesis.is_some() {
            return false;
        }

        // Respect cooldown
        if cycle < self.last_hypothesis_cycle + self.hypothesis_cooldown {
            return false;
        }

        // Track myelin for plateau detection
        self.recent_myelins.push(myelin);
        if self.recent_myelins.len() > self.max_recent_myelins {
            self.recent_myelins.remove(0);
        }

        // Detect myelin plateau: if myelin hasn't changed by > 0.001 in last 50 observations
        let myelin_plateau = self.is_myelin_plateaued();
        if myelin_plateau {
            self.myelin_stagnation_count += 1;
        } else {
            self.myelin_stagnation_count = 0;
        }

        // Trigger conditions (OR logic — any of these fires):
        // 1. Classic pain streak
        // 2. Classic score stagnation
        // 3. NEW: Myelin plateau detected for 3+ checks (300+ cycles)
        // 4. NEW: Score growth rate declining (relative stagnation)
        let should_trigger = self.pain_streak >= self.pain_threshold
            || self.is_stagnating()
            || self.myelin_stagnation_count >= 3
            || self.is_growth_slowing();

        if !should_trigger {
            return false;
        }

        // Analyze state and choose strategy
        let strategy = self.choose_strategy(myelin, learning_rate, prediction_error);

        eprintln!(
            "[HIPPOCAMPUS] 🧠 Generated hypothesis at cycle {}: strategy={:?} (pain={}, myelin_stag={}, plateau={})",
            cycle, &strategy, self.pain_streak, self.myelin_stagnation_count, myelin_plateau
        );

        let hypothesis = self.strategy_to_hypothesis(strategy, cycle, myelin, learning_rate);

        self.active_hypothesis = Some(hypothesis);
        self.last_hypothesis_cycle = cycle;
        true
    }

    /// Force a hypothesis from external signal (Neural Hunger → Forager → Sandbox bridge).
    /// Bypasses cooldown and stagnation checks. Used when Neural Hunger is high
    /// and the Knowledge Forager found content matching a Creative Sandbox primitive.
    /// Returns true if hypothesis was installed.
    pub fn force_hypothesis(
        &mut self,
        statement: &str,
        cycle: usize,
        myelin: f32,
        score: f32,
    ) -> bool {
        // Don't override an active hypothesis
        if self.active_hypothesis.is_some() {
            return false;
        }

        let hypothesis = Hypothesis {
            statement: statement.to_string(),
            modification: HypothesisAction::FocusKnowledge(statement.to_string()),
            baseline_score: score,
            baseline_myelin: myelin,
            test_duration: 3000,
            cycles_elapsed: 0,
            accumulated_score: 0.0,
            created_cycle: cycle,
            status: HypothesisStatus::Testing,
        };

        eprintln!(
            "[HIPPOCAMPUS] 🧠🔥 FORCED hypothesis (Neural Hunger): \"{}\" at cycle {}",
            statement, cycle
        );

        self.active_hypothesis = Some(hypothesis);
        self.last_hypothesis_cycle = cycle;
        self.total_hypotheses_tested += 1;
        true
    }

    /// Choose best strategy based on organism state + episode history
    fn choose_strategy(&self, myelin: f32, _learning_rate: f32, prediction_error: f32) -> Strategy {
        let score_trend = self.score_trend();
        let myelin_plateau = self.is_myelin_plateaued();

        // === HIGH MYELIN RANGE (0.35+) — new strategies ===

        // Myelin plateau at high range → perturbation burst to escape local minimum
        if myelin >= 0.35 && myelin_plateau {
            eprintln!(
                "[HIPPOCAMPUS] Detected myelin plateau at {:.4} — choosing MyelinPlateauHigh",
                myelin
            );
            return Strategy::MyelinPlateauHigh;
        }

        // High myelin + growth slowing → accuracy plateau, try exploration
        if myelin > 0.3 && self.is_growth_slowing() {
            return Strategy::AccuracyPlateau;
        }

        // === ORIGINAL STRATEGIES (updated thresholds) ===

        // High myelin + declining scores → over-crystallized
        if myelin > 0.2 && score_trend < -0.01 {
            return Strategy::ReducePlasticity;
        }

        // Low myelin + declining scores → not learning fast enough
        if myelin < 0.15 && score_trend < 0.0 {
            return Strategy::BoostPlasticity;
        }

        // Low prediction error + any stagnation → needs novel inputs
        if prediction_error < 0.01 && (self.is_stagnating() || myelin_plateau) {
            return Strategy::SeekNovelty;
        }

        // Oscillating scores → unstable dynamics
        if self.is_oscillating() {
            return Strategy::StabilizeOscillation;
        }

        // Myelin plateau at low-mid range
        if myelin > 0.15 && myelin < 0.35 && (self.is_stagnating() || myelin_plateau) {
            return Strategy::UnlockMyelin;
        }

        // Default: try boosting plasticity
        Strategy::BoostPlasticity
    }

    /// Convert strategy to concrete hypothesis
    fn strategy_to_hypothesis(
        &self,
        strategy: Strategy,
        cycle: usize,
        myelin: f32,
        learning_rate: f32,
    ) -> Hypothesis {
        let avg_score = self.avg_recent_score();

        match strategy {
            Strategy::BoostPlasticity => Hypothesis {
                statement: format!(
                    "Boosting learning rate by 50% will increase eureka rate (current myelin={:.3})",
                    myelin
                ),
                modification: HypothesisAction::BoostLearningRate(learning_rate * 1.5),
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 5000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
            Strategy::ReducePlasticity => Hypothesis {
                statement: format!(
                    "Reducing learning rate by 40% will stabilize over-crystallized weights (myelin={:.3})",
                    myelin
                ),
                modification: HypothesisAction::ReduceLearningRate(learning_rate * 0.6),
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 5000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
            Strategy::SeekNovelty => Hypothesis {
                statement: "Increasing exploration temperature will break stagnation pattern".to_string(),
                modification: HypothesisAction::IncreaseExploration,
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 3000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
            Strategy::StabilizeOscillation => Hypothesis {
                statement: "Resetting gate bias will dampen score oscillation".to_string(),
                modification: HypothesisAction::ResetGateBias,
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 3000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
            Strategy::UnlockMyelin => Hypothesis {
                statement: format!(
                    "Lowering myelin threshold will unlock crystallization (current={:.3})",
                    myelin
                ),
                modification: HypothesisAction::AdjustMyelinThreshold(0.03),
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 5000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
            Strategy::MyelinPlateauHigh => Hypothesis {
                statement: format!(
                    "Perturbation burst at myelin={:.4} to escape local minimum — boost LR 3x for 3000 cycles",
                    myelin
                ),
                modification: HypothesisAction::BoostLearningRate(learning_rate * 3.0),
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 3000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
            Strategy::AccuracyPlateau => Hypothesis {
                statement: format!(
                    "Increasing exploration to break accuracy plateau (myelin={:.4}, growth stalling)",
                    myelin
                ),
                modification: HypothesisAction::IncreaseExploration,
                baseline_score: avg_score,
                baseline_myelin: myelin,
                test_duration: 5000,
                cycles_elapsed: 0,
                accumulated_score: 0.0,
                created_cycle: cycle,
                status: HypothesisStatus::Testing,
            },
        }
    }

    // ─── Hypothesis Testing ───────────────────────────────────────────

    /// Tick the active hypothesis test. Returns the Modification to apply
    /// if the hypothesis requires a parameter change, or None.
    pub fn tick_hypothesis(
        &mut self,
        cycle: usize,
        score: f32,
        myelin: f32,
    ) -> Option<Modification> {
        let hyp = self.active_hypothesis.as_mut()?;
        hyp.cycles_elapsed += 1;
        hyp.accumulated_score += score;

        // Check if test is complete
        if hyp.cycles_elapsed >= hyp.test_duration {
            let avg = hyp.avg_score();
            let improvement = avg - hyp.baseline_score;
            let myelin_growth = myelin - hyp.baseline_myelin;

            // Dynamic thresholds via Cognitive Openness Factor (COF)
            // Higher COF = lower bar for confirmation, higher bar for rejection
            let base_confirm = 0.02_f32; // 2% relative improvement
            let base_reject = -0.02_f32;
            let confirm_threshold = base_confirm / self.cognitive_openness;
            let reject_threshold = base_reject * self.cognitive_openness;
            let myelin_confirm = 0.005 / self.cognitive_openness;

            // Use RELATIVE thresholds scaled by COF
            let baseline_abs = hyp.baseline_score.abs().max(0.01);
            let relative_improvement = improvement / baseline_abs;

            if relative_improvement > confirm_threshold || myelin_growth > myelin_confirm {
                // Hypothesis confirmed!
                hyp.status = HypothesisStatus::Confirmed;
                self.consecutive_inconclusive = 0; // Reset inconclusive streak
                eprintln!(
                    "[HIPPOCAMPUS] ✓ CONFIRMED at cycle {}: \"{}\" (Δscore={:+.3}, rel={:+.1}%, Δmyelin={:+.4}, COF={:.2})",
                    cycle, hyp.statement, improvement, relative_improvement * 100.0, myelin_growth, self.cognitive_openness
                );

                let episode = Episode {
                    cycle,
                    context: format!(
                        "hypothesis confirmed: Δscore={:+.3} ({:+.1}%)",
                        improvement,
                        relative_improvement * 100.0
                    ),
                    action: hyp.statement.clone(),
                    outcome: Outcome::Success,
                    lesson: format!("Strategy worked: {}", hyp.statement),
                };
                self.add_episode(episode);
                self.total_confirmed += 1;
                self.cof_on_confirmed();

                // Keep the modification active (don't revert)
                let completed = self.active_hypothesis.take().unwrap();
                self.add_to_history(completed);
                return None; // Already applied, keep it
            } else if relative_improvement < reject_threshold {
                // Hypothesis rejected — revert
                hyp.status = HypothesisStatus::Rejected;
                self.consecutive_inconclusive = 0;
                eprintln!(
                    "[HIPPOCAMPUS] ✗ REJECTED at cycle {}: \"{}\" (Δscore={:+.3}, rel={:+.1}%, COF={:.2})",
                    cycle, hyp.statement, improvement, relative_improvement * 100.0, self.cognitive_openness
                );

                let episode = Episode {
                    cycle,
                    context: format!(
                        "hypothesis rejected: Δscore={:+.3} ({:+.1}%)",
                        improvement,
                        relative_improvement * 100.0
                    ),
                    action: hyp.statement.clone(),
                    outcome: Outcome::Failure,
                    lesson: format!(
                        "Strategy failed: {}. Score worsened by {:.1}%",
                        hyp.statement,
                        relative_improvement.abs() * 100.0
                    ),
                };
                self.add_episode(episode);
                self.total_rejected += 1;

                // Return revert modification
                let revert = self.build_revert_modification();
                let completed = self.active_hypothesis.take().unwrap();
                self.add_to_history(completed);
                return revert;
            } else {
                // Inconclusive (within dynamic threshold)
                hyp.status = HypothesisStatus::Inconclusive;
                self.consecutive_inconclusive += 1;
                eprintln!(
                    "[HIPPOCAMPUS] ~ INCONCLUSIVE at cycle {}: \"{}\" (Δscore={:+.3}, rel={:+.1}%, COF={:.2}, streak={})",
                    cycle, hyp.statement, improvement, relative_improvement * 100.0,
                    self.cognitive_openness, self.consecutive_inconclusive
                );

                // Update COF after inconclusive result
                self.update_cognitive_openness(cycle);

                let completed = self.active_hypothesis.take().unwrap();
                self.add_to_history(completed);
                return None;
            }
        }

        // Still testing — return initial modification on first tick
        if hyp.cycles_elapsed == 1 {
            return self.build_apply_modification();
        }

        None
    }

    /// Check if active hypothesis should be auto-applied.
    /// Returns Some(HypothesisAction) if conditions met:
    /// - Hypothesis is Confirmed
    /// - Score improvement > 0.05
    /// - Myelin didn't decrease
    pub fn check_auto_apply(&mut self, current_myelin: f32) -> Option<HypothesisAction> {
        let hyp = self.active_hypothesis.as_ref()?;

        if hyp.status != HypothesisStatus::Confirmed {
            return None;
        }

        let delta_score = hyp.avg_score() - hyp.baseline_score;
        let delta_myelin = current_myelin - hyp.baseline_myelin;

        if delta_score > 0.05 && delta_myelin >= 0.0 {
            let action = hyp.modification.clone();
            let statement = hyp.statement.clone();

            eprintln!(
                "[HIPPOCAMPUS] 🎓 AUTO-APPLY: \"{}\" (Δscore={:+.3}, Δmyelin={:+.4})",
                statement, delta_score, delta_myelin
            );

            // Archive the hypothesis
            let completed = self.active_hypothesis.take().unwrap();
            self.add_to_history(completed);

            Some(action)
        } else {
            None
        }
    }

    /// Build the Modification to apply for the current hypothesis
    fn build_apply_modification(&self) -> Option<Modification> {
        let hyp = self.active_hypothesis.as_ref()?;
        match &hyp.modification {
            HypothesisAction::BoostLearningRate(lr) => {
                Some(Modification::PlasticityBurst { factor: lr / 0.001 })
            }
            HypothesisAction::ReduceLearningRate(_lr) => {
                Some(Modification::PlasticityBurst { factor: 0.6 })
            }
            HypothesisAction::ResetGateBias => Some(Modification::ResetGateBias),
            HypothesisAction::AdjustMyelinThreshold(t) => {
                Some(Modification::AdjustMyelinThreshold { new_threshold: *t })
            }
            HypothesisAction::PruneDirection(idx) => {
                Some(Modification::PruneWeakDirection { dir_index: *idx })
            }
            _ => None, // IncreaseExploration and FocusKnowledge handled elsewhere
        }
    }

    /// Build revert modification (restore defaults)
    fn build_revert_modification(&self) -> Option<Modification> {
        Some(Modification::PlasticityBurst { factor: 1.0 }) // Reset to default
    }

    // ─── Goal Management ──────────────────────────────────────────────

    /// Check if any goals have been achieved
    fn check_goal_progress(&mut self, cycle: usize, _score: f32, myelin: f32) {
        for goal in &mut self.goals {
            if goal.status != GoalStatus::Active {
                continue;
            }

            // Pattern match on known goal descriptions
            if goal.description.contains("myelin") && myelin > 0.3 {
                goal.achieve(cycle);
                eprintln!("[HIPPOCAMPUS] 🎯 Goal achieved: \"{}\"", goal.description);
            }
        }
    }

    /// Add a new goal
    pub fn add_goal(&mut self, description: &str, priority: f32, cycle: usize) {
        if self.goals.len() >= self.max_goals {
            // Remove lowest priority achieved/abandoned goal
            if let Some(idx) = self
                .goals
                .iter()
                .position(|g| g.status == GoalStatus::Achieved || g.status == GoalStatus::Abandoned)
            {
                self.goals.remove(idx);
            }
        }
        self.goals.push(Goal::new(description, priority, cycle));
    }

    /// Get active goals sorted by priority
    pub fn active_goals(&self) -> Vec<&Goal> {
        let mut active: Vec<_> = self
            .goals
            .iter()
            .filter(|g| g.status == GoalStatus::Active)
            .collect();
        active.sort_by(|a, b| b.priority.partial_cmp(&a.priority).unwrap());
        active
    }

    // ─── Cognitive Openness Factor (COF) ───────────────────────────────

    /// Update COF based on recent performance.
    /// Called after INCONCLUSIVE results and periodically.
    ///
    /// Formula:
    ///   cof += 0.1 * consecutive_inconclusive  (plateau → open up)
    ///   cof -= 0.3 * recent_confirms           (success → tighten)
    ///   cof += 0.2 * myelin_stagnation          (myelin stuck → open up)
    ///   Clamped to [0.5, 3.0]
    fn update_cognitive_openness(&mut self, cycle: usize) {
        // Don't update too often
        if cycle < self.last_cof_update_cycle + 1000 {
            return;
        }
        self.last_cof_update_cycle = cycle;

        let old_cof = self.cognitive_openness;

        // Factor 1: Consecutive INCONCLUSIVE streak pushes COF up
        let inconclusive_pressure = self.consecutive_inconclusive as f32 * 0.15;

        // Factor 2: Recent confirmation rate pulls COF down
        let recent_count = self.hypothesis_history.len().min(10);
        let recent_confirms = if recent_count > 0 {
            self.hypothesis_history
                .iter()
                .rev()
                .take(10)
                .filter(|h| h.status == HypothesisStatus::Confirmed)
                .count() as f32
                / recent_count as f32
        } else {
            0.0
        };
        let confirm_pull = recent_confirms * -0.5;

        // Factor 3: Myelin plateau pushes COF up
        let myelin_pressure = if self.is_myelin_plateaued() {
            self.myelin_stagnation_count as f32 * 0.1
        } else {
            -0.2 // Myelin growing → tighten
        };

        // Apply delta
        let delta = inconclusive_pressure + confirm_pull + myelin_pressure;
        self.cognitive_openness = (self.cognitive_openness + delta * 0.1).clamp(0.5, 3.0);

        if (self.cognitive_openness - old_cof).abs() > 0.01 {
            eprintln!(
                "[HIPPOCAMPUS] 🧠 COF updated: {:.2} → {:.2} (inconc_streak={}, confirm_rate={:.0}%, myelin_stag={})",
                old_cof, self.cognitive_openness,
                self.consecutive_inconclusive,
                recent_confirms * 100.0,
                self.myelin_stagnation_count
            );
        }
    }

    /// Shrink COF after a confirmed hypothesis (success = be more conservative)
    fn cof_on_confirmed(&mut self) {
        let old = self.cognitive_openness;
        self.cognitive_openness = (self.cognitive_openness * 0.85).clamp(0.5, 3.0);
        if (self.cognitive_openness - old).abs() > 0.01 {
            eprintln!(
                "[HIPPOCAMPUS] 🧠 COF tightened on success: {:.2} → {:.2}",
                old, self.cognitive_openness
            );
        }
    }

    /// Current cognitive openness value (for dashboard)
    pub fn cognitive_openness(&self) -> f32 {
        self.cognitive_openness
    }

    // ─── Hippocampal Replay (Sharp-Wave Ripple Simulation) ─────────────

    /// Get INCONCLUSIVE hypotheses for dream-time replay
    pub fn get_inconclusive_hypotheses(&self) -> Vec<&Hypothesis> {
        self.hypothesis_history
            .iter()
            .filter(|h| h.status == HypothesisStatus::Inconclusive)
            .rev()
            .take(50) // Last 50 inconclusive
            .collect()
    }

    /// Replay inconclusive hypotheses with varied parameters.
    /// Returns list of (hypothesis_statement, insight_description) for any that
    /// would have been CONFIRMED under different conditions.
    ///
    /// This is the biological equivalent of sharp-wave ripples:
    /// the hippocampus replays past experiences at 10-20x speed during sleep,
    /// extracting latent patterns the cortex missed in real-time.
    pub fn replay_hypotheses(
        &mut self,
        _current_score: f32,
        current_myelin: f32,
    ) -> Vec<(String, String)> {
        let inconclusive = self
            .get_inconclusive_hypotheses()
            .into_iter()
            .cloned()
            .collect::<Vec<_>>();

        if inconclusive.is_empty() {
            return Vec::new();
        }

        let mut insights = Vec::new();

        for hyp in &inconclusive {
            let avg = hyp.avg_score();
            let improvement = avg - hyp.baseline_score;
            let myelin_growth = current_myelin - hyp.baseline_myelin;
            let baseline_abs = hyp.baseline_score.abs().max(0.01);
            let relative_improvement = improvement / baseline_abs;

            // Replay with varied thresholds (±10%, ±20%, ±30%)
            for variation in &[0.5, 0.7, 0.85, 1.5, 2.0] {
                let varied_confirm = 0.02 / variation;
                let varied_myelin = 0.005 / variation;

                if relative_improvement > varied_confirm || myelin_growth > varied_myelin {
                    let insight = format!(
                        "Replay insight: '{}' would CONFIRM at threshold {:.1}x (rel_imp={:+.2}%, Δmyelin={:+.4})",
                        hyp.statement, variation, relative_improvement * 100.0, myelin_growth
                    );
                    insights.push((hyp.statement.clone(), insight.clone()));

                    // Boost COF toward this variation level
                    // If a hypothesis would confirm at 1.5x openness, nudge COF toward 1.5
                    let target_cof = (*variation as f32).clamp(0.5, 3.0);
                    let cof_nudge = (target_cof - self.cognitive_openness) * 0.05;
                    self.cognitive_openness = (self.cognitive_openness + cof_nudge).clamp(0.5, 3.0);

                    break; // One insight per hypothesis
                }
            }
        }

        if !insights.is_empty() {
            eprintln!(
                "[REPLAY] 🌊 Sharp-wave ripple: replayed {} hypotheses, found {} latent insights (COF now {:.2})",
                inconclusive.len(), insights.len(), self.cognitive_openness
            );
            for (_, insight) in &insights {
                eprintln!("[REPLAY]   → {}", insight);
            }
        }

        insights
    }

    // ─── Analysis Helpers ─────────────────────────────────────────────

    fn add_episode(&mut self, episode: Episode) {
        self.episodes.push(episode);
        if self.episodes.len() > self.max_episodes {
            self.episodes.remove(0);
        }
    }

    fn add_to_history(&mut self, hypothesis: Hypothesis) {
        self.total_hypotheses_tested += 1;
        self.hypothesis_history.push(hypothesis);
        if self.hypothesis_history.len() > self.max_hypothesis_history {
            self.hypothesis_history.remove(0);
        }
    }

    fn track_score(&mut self, score: f32) {
        self.recent_scores.push(score);
        if self.recent_scores.len() > self.max_recent_scores {
            self.recent_scores.remove(0);
        }
    }

    fn avg_recent_score(&self) -> f32 {
        if self.recent_scores.is_empty() {
            return 0.0;
        }
        self.recent_scores.iter().sum::<f32>() / self.recent_scores.len() as f32
    }

    /// Compute score trend (positive = improving, negative = declining)
    fn score_trend(&self) -> f32 {
        if self.recent_scores.len() < 20 {
            return 0.0;
        }
        let mid = self.recent_scores.len() / 2;
        let first_half: f32 = self.recent_scores[..mid].iter().sum::<f32>() / mid as f32;
        let second_half: f32 =
            self.recent_scores[mid..].iter().sum::<f32>() / (self.recent_scores.len() - mid) as f32;
        second_half - first_half
    }

    /// Detect stagnation: very small variance in recent scores.
    ///
    /// Sprint #25 fix (zero-tolerance pass) — old version had a buggy
    /// early return: `if avg.abs() < 0.001 { return true; }`. This
    /// misclassified ALTERNATING +1/-1 scores (avg=0 but variance=1)
    /// as stagnation, even though the data is highly oscillating.
    /// Real stagnation requires LOW variance, not just low mean.
    /// Now: when |avg| ≈ 0, fall back to absolute std (avoids /0 in
    /// the CV path); otherwise use relative variance.
    fn is_stagnating(&self) -> bool {
        if self.recent_scores.len() < 20 {
            return false;
        }
        let avg = self.avg_recent_score();
        let variance = self
            .recent_scores
            .iter()
            .map(|s| (s - avg).powi(2))
            .sum::<f32>()
            / self.recent_scores.len() as f32;
        let std = variance.sqrt();
        if avg.abs() < 0.001 {
            // Mean ≈ 0: stagnant iff std is also small. Otherwise this
            // is oscillation (or any zero-mean wide-variance pattern),
            // not stagnation.
            return std < 0.01;
        }
        // Coefficient of variation handles large absolute scores.
        let cv = std / avg.abs();
        cv < 0.01 // Less than 1% relative variation = stagnating
    }

    /// Detect oscillation: alternating positive/negative scores
    fn is_oscillating(&self) -> bool {
        if self.recent_scores.len() < 20 {
            return false;
        }
        let tail = &self.recent_scores[self.recent_scores.len() - 20..];
        let sign_changes = tail
            .windows(2)
            .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
            .count();
        sign_changes > 12 // More than 60% sign changes = oscillating
    }

    /// Detect myelin plateau: myelin hasn't changed significantly in recent observations
    fn is_myelin_plateaued(&self) -> bool {
        if self.recent_myelins.len() < 10 {
            return false;
        }
        let first = self.recent_myelins[0];
        let last = *self.recent_myelins.last().unwrap();
        let delta = (last - first).abs();
        // If myelin moved less than 0.005 over the window, it's plateaued
        delta < 0.005
    }

    /// Detect growth rate slowing: score growth rate in second half < first half
    fn is_growth_slowing(&self) -> bool {
        if self.recent_scores.len() < 40 {
            return false;
        }
        let q1 = self.recent_scores.len() / 4;
        let q3 = 3 * self.recent_scores.len() / 4;
        let early_growth = self.recent_scores[q1] - self.recent_scores[0];
        let late_growth = self.recent_scores[self.recent_scores.len() - 1] - self.recent_scores[q3];
        // Growth rate dropped by more than 50%
        if early_growth > 0.01 {
            late_growth / early_growth < 0.5
        } else {
            false
        }
    }

    /// Summary string for autobiography
    pub fn summary(&self) -> String {
        let active_goals = self.active_goals().len();
        let hyp_status = if let Some(ref h) = self.active_hypothesis {
            format!(
                "testing: \"{}\" ({}/{})",
                &h.statement[..h.statement.len().min(40)],
                h.cycles_elapsed,
                h.test_duration
            )
        } else {
            "idle".to_string()
        };

        format!(
            "goals={}, episodes={}, hypotheses={}/{} confirmed, pain_streak={}, COF={:.2}, hypothesis={}",
            active_goals, self.episodes.len(),
            self.total_confirmed, self.total_hypotheses_tested,
            self.pain_streak, self.cognitive_openness, hyp_status
        )
    }
    /// Current pain streak count (for dashboard)
    pub fn pain_streak(&self) -> usize {
        self.pain_streak
    }

    /// Current consecutive INCONCLUSIVE streak (for Mercury consultation trigger)
    pub fn consecutive_inconclusive(&self) -> usize {
        self.consecutive_inconclusive
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Зеркальный Гиппокампус (Mirror Hippocampus) — Ключ 3
// Рекурсивное самоосознание: анализ работы основного Гиппокампуса.
// Генерирует гипотезы второго порядка о когнитивных паттернах.
// ═══════════════════════════════════════════════════════════════════════

/// Состояние основного Гиппокампуса для мета-анализа
#[derive(Clone, Debug)]
pub struct HippocampusState {
    /// Недавние гипотезы (строковые описания)
    pub recent_hypotheses: Vec<String>,
    /// Количество подтверждённых гипотез за всю историю
    pub total_confirmed: usize,
    /// Количество отвергнутых гипотез за всю историю
    pub total_rejected: usize,
    /// Текущая серия INCONCLUSIVE результатов подряд
    pub consecutive_inconclusive: usize,
    /// Текущий Cognitive Openness Factor
    pub cognitive_openness: f32,
    /// Количество эпизодов в памяти
    pub episode_count: usize,
    /// Стагнация myelin (сколько циклов myelin не растёт)
    pub myelin_stagnation: usize,
}

/// Зеркальный Гиппокампус — рекурсивное самоосознание.
/// Анализирует паттерны в работе основного Гиппокампуса
/// и генерирует гипотезы второго порядка.
///
/// Это «мета-мышление»: Полярис наблюдает за тем, КАК она думает,
/// и корректирует стратегию на основе паттернов в собственном познании.
///
/// Sprint #51 — Serialize/Deserialize derives added. All inner types
/// are simple primitives (Vec<String>, usize). Persists across state
/// restore so Polaris-N inherits her parent's meta-hypothesis history.
/// (Manual `impl Default for MirrorHippocampus` already exists below
/// returning Self::new() — derives Clone/Debug only, plus serde.)
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MirrorHippocampus {
    /// Недавние мета-гипотезы
    pub recent_meta_hypotheses: Vec<String>,
    /// Максимум хранимых мета-гипотез
    pub max_meta_hypotheses: usize,
    /// Счётчик вызовов для трекинга
    pub invocation_count: usize,
}

impl MirrorHippocampus {
    pub fn new() -> Self {
        Self {
            recent_meta_hypotheses: Vec::new(),
            max_meta_hypotheses: 20,
            invocation_count: 0,
        }
    }

    /// Извлекает текущее состояние из основного Гиппокампуса.
    pub fn extract_state(hippocampus: &Hippocampus) -> HippocampusState {
        let recent_hypotheses: Vec<String> = hippocampus
            .hypothesis_history
            .iter()
            .rev()
            .take(20)
            .map(|h| format!("{:?}: {}", h.status, h.statement))
            .collect();

        let total_confirmed = hippocampus
            .hypothesis_history
            .iter()
            .filter(|h| h.status == HypothesisStatus::Confirmed)
            .count();

        let total_rejected = hippocampus
            .hypothesis_history
            .iter()
            .filter(|h| h.status == HypothesisStatus::Rejected)
            .count();

        HippocampusState {
            recent_hypotheses,
            total_confirmed,
            total_rejected,
            consecutive_inconclusive: hippocampus.consecutive_inconclusive,
            cognitive_openness: hippocampus.cognitive_openness,
            episode_count: hippocampus.episodes.len(),
            myelin_stagnation: hippocampus.myelin_stagnation_count,
        }
    }

    /// Генерирует мета-гипотезу второго порядка на основе состояния Гиппокампуса.
    ///
    /// Анализирует паттерны:
    /// - Высокая серия INCONCLUSIVE → предложение изменить стратегию генерации
    /// - Низкий confirm rate → предложение снизить threshold
    /// - Высокий COF при малом прогрессе → предложение фокуса
    /// - Стагнация myelin → предложение HAP
    pub fn generate_meta_hypothesis(&mut self, primary_state: &HippocampusState) -> Option<String> {
        self.invocation_count += 1;

        let total_hyps = primary_state.total_confirmed + primary_state.total_rejected;
        let confirm_rate = if total_hyps > 0 {
            primary_state.total_confirmed as f32 / total_hyps as f32
        } else {
            0.0
        };

        let meta_hypothesis = if primary_state.consecutive_inconclusive > 10 {
            Some(format!(
                "[MIRROR] Паттерн нерешительности: {} INCONCLUSIVE подряд. \
                 Снизить threshold или переформулировать гипотезы. COF={:.2}",
                primary_state.consecutive_inconclusive, primary_state.cognitive_openness
            ))
        } else if confirm_rate < 0.1 && total_hyps > 5 {
            Some(format!(
                "[MIRROR] Паттерн чрезмерной строгости: confirm_rate={:.1}% из {} гипотез. \
                 Увеличить COF для смелых экспериментов.",
                confirm_rate * 100.0,
                total_hyps
            ))
        } else if primary_state.cognitive_openness > 2.0 && confirm_rate < 0.3 {
            Some(format!(
                "[MIRROR] Паттерн рассеянного внимания: COF={:.2}, confirm_rate={:.1}%. \
                 Сузить фокус, уменьшить COF до 1.0-1.5.",
                primary_state.cognitive_openness,
                confirm_rate * 100.0
            ))
        } else if primary_state.myelin_stagnation > 5000 {
            Some(format!(
                "[MIRROR] Структурный тупик: myelin стагнирует {} циклов. \
                 Запросить HAP (grow_brain) или обновить Creative Sandbox.",
                primary_state.myelin_stagnation
            ))
        } else if confirm_rate > 0.6 && primary_state.cognitive_openness < 0.7 {
            Some(format!(
                "[MIRROR] Стагнация от успеха: confirm_rate={:.1}%, COF={:.2}. \
                 Увеличить COF для исследования новых территорий.",
                confirm_rate * 100.0,
                primary_state.cognitive_openness
            ))
        } else {
            None
        };

        if let Some(ref hyp) = meta_hypothesis {
            eprintln!("{}", hyp);
            self.recent_meta_hypotheses.push(hyp.clone());
            if self.recent_meta_hypotheses.len() > self.max_meta_hypotheses {
                self.recent_meta_hypotheses.remove(0);
            }
        }

        meta_hypothesis
    }

    /// Возвращает рекомендуемый COF на основе мета-анализа.
    pub fn recommend_cof_adjustment(&self, current_cof: f32, state: &HippocampusState) -> f32 {
        let total_hyps = state.total_confirmed + state.total_rejected;
        let confirm_rate = if total_hyps > 0 {
            state.total_confirmed as f32 / total_hyps as f32
        } else {
            0.5
        };

        if state.consecutive_inconclusive > 10 {
            (current_cof * 1.2).min(3.0)
        } else if confirm_rate < 0.1 && total_hyps > 5 {
            (current_cof * 1.3).min(3.0)
        } else if confirm_rate > 0.6 && current_cof < 0.7 {
            (current_cof * 1.15).min(2.0)
        } else if current_cof > 2.0 && confirm_rate < 0.3 {
            (current_cof * 0.8).max(0.5)
        } else {
            current_cof
        }
    }
}

impl Default for MirrorHippocampus {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mirror_hippocampus_indecision() {
        let mut mirror = MirrorHippocampus::new();
        let state = HippocampusState {
            recent_hypotheses: vec![],
            total_confirmed: 1,
            total_rejected: 10,
            consecutive_inconclusive: 15,
            cognitive_openness: 1.5,
            episode_count: 100,
            myelin_stagnation: 0,
        };
        let hyp = mirror.generate_meta_hypothesis(&state);
        assert!(hyp.is_some());
    }

    #[test]
    fn test_mirror_cof_adjustment() {
        let mirror = MirrorHippocampus::new();
        let state = HippocampusState {
            recent_hypotheses: vec![],
            total_confirmed: 0,
            total_rejected: 10,
            consecutive_inconclusive: 0,
            cognitive_openness: 1.0,
            episode_count: 50,
            myelin_stagnation: 0,
        };
        let adjusted = mirror.recommend_cof_adjustment(1.0, &state);
        assert!(adjusted > 1.0);
    }

    #[test]
    fn test_episode_recording() {
        let mut h = Hippocampus::new();
        h.record_pain(100, -0.5, 0.1, Some("PlasticityBurst"));
        assert_eq!(h.episodes.len(), 1);
        assert_eq!(h.episodes[0].outcome, Outcome::Failure);
        assert_eq!(h.pain_streak, 1);

        h.record_eureka(200, 1.5, 0.15);
        assert_eq!(h.episodes.len(), 2);
        assert_eq!(h.episodes[1].outcome, Outcome::Success);
        assert_eq!(h.pain_streak, 0); // Reset on eureka
    }

    #[test]
    fn test_pain_triggers_hypothesis() {
        let mut h = Hippocampus::new();
        h.hypothesis_cooldown = 0; // Disable cooldown for test
                                   // Accumulate enough pain
        for i in 0..15 {
            h.record_pain(i, -0.3, 0.05, None);
        }
        assert!(h.pain_streak >= 10);

        let generated = h.maybe_generate_hypothesis(100, 0.05, 0.001, 0.1);
        assert!(generated);
        assert!(h.active_hypothesis.is_some());
    }

    #[test]
    fn test_hypothesis_lifecycle() {
        let mut h = Hippocampus::new();
        h.hypothesis_cooldown = 0; // Disable cooldown for test
                                   // Force a hypothesis
        for i in 0..15 {
            h.record_pain(i, -0.3, 0.05, None);
        }
        h.maybe_generate_hypothesis(100, 0.05, 0.001, 0.1);
        assert!(h.active_hypothesis.is_some());

        // Simulate testing with good results
        for i in 0..5000 {
            let mod_result = h.tick_hypothesis(100 + i, 0.8, 0.06);
            if i == 0 {
                // First tick should return modification
                assert!(mod_result.is_some());
            }
        }

        // Hypothesis should be resolved
        assert!(h.active_hypothesis.is_none());
        assert_eq!(h.total_hypotheses_tested, 1);
    }

    #[test]
    fn test_goal_management() {
        let mut h = Hippocampus::new();
        assert!(h.active_goals().len() >= 1);

        h.add_goal("Learn 50 new facts", 0.9, 1000);
        let goals = h.active_goals();
        assert!(goals.iter().any(|g| g.description.contains("50 new facts")));
    }

    #[test]
    fn test_stagnation_detection() {
        let mut h = Hippocampus::new();
        // Feed constant scores → stagnation
        for _ in 0..30 {
            h.track_score(0.3);
        }
        assert!(h.is_stagnating());

        // Feed varying scores → not stagnating
        let mut h2 = Hippocampus::new();
        for i in 0..30 {
            h2.track_score(if i % 2 == 0 { 1.0 } else { -1.0 });
        }
        assert!(!h2.is_stagnating());
    }

    #[test]
    fn test_oscillation_detection() {
        let mut h = Hippocampus::new();
        // Alternating positive/negative
        for i in 0..30 {
            h.track_score(if i % 2 == 0 { 0.5 } else { -0.5 });
        }
        assert!(h.is_oscillating());
    }

    #[test]
    fn test_cooldown_prevents_thrashing() {
        let mut h = Hippocampus::new();
        h.hypothesis_cooldown = 5000;
        for i in 0..15 {
            h.record_pain(i, -0.3, 0.05, None);
        }
        // Generate first hypothesis at cycle 6000 (past initial cooldown)
        assert!(h.maybe_generate_hypothesis(6000, 0.05, 0.001, 0.1));

        // Complete the hypothesis
        for i in 0..5000 {
            h.tick_hypothesis(6000 + i, 0.8, 0.06);
        }

        // Try again at cycle 6200 — cooldown should prevent (6200 < 6000 + 5000)
        for i in 0..15 {
            h.record_pain(11000 + i, -0.3, 0.05, None);
        }
        assert!(!h.maybe_generate_hypothesis(6200, 0.05, 0.001, 0.1));
    }
}
