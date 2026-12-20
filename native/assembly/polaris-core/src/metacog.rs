//! MetaCognitive Observer — monitors the organism's own cognition.
//!
//! Ablation proved this is CRITICAL infrastructure (organism dies without it).
//! Tracks confidence, stagnation, prediction accuracy, and triggers
//! anti-loop mechanisms when the organism detects repetitive behavior.

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// How often `flush_pending_samples` drains the pending buffer
/// into `PerformanceObserver`. Sized so the buffer stays small (~100
/// `LatencySample`s per hot-path call site) while keeping flush cost
/// negligible relative to a full cycle.
const FLUSH_EVERY_N_CYCLES: u64 = 100;

/// Rolling window for detecting behavioral patterns
#[derive(Serialize, Deserialize, Clone)]
pub struct MetaCog {
    /// Confidence in current behavior (0.0 - 1.0)
    pub confidence: f32,
    /// Consecutive negative events counter
    pub negative_streak: usize,
    /// Anti-loop threshold
    pub anti_loop_threshold: usize,
    /// Stagnation counter (resets on eureka)
    pub stagnation_cycles: usize,
    /// Recent action history for loop detection
    recent_actions: VecDeque<u64>,
    /// Max history window
    history_size: usize,
    /// Total cycles observed
    pub total_cycles: usize,
    /// Total eurekas observed
    pub total_eurekas: usize,
    /// Phase 7.2 — substrate's self-optimisation observer.
    /// Default-disabled, so absence of this field в legacy state files
    /// (backward compat via `serde(default)`) yields zero overhead.
    #[cfg(not(feature = "c1-replay-v1"))]
    #[serde(default)]
    pub performance_observer: crate::self_optimization::PerformanceObserver,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(default)]
    performance_observer: crate::self_optimization::PerformanceObserver,
    /// In-RAM ring of pending latency samples awaiting flush. Skipped
    /// from serde — substrate's polaris_state.json doesn't persist
    /// ephemeral timing data; on cold-load the buffer simply starts empty.
    #[cfg(not(feature = "c1-replay-v1"))]
    #[serde(skip)]
    pub pending_samples: Vec<crate::self_optimization::LatencySample>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    pending_samples: Vec<crate::self_optimization::LatencySample>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_control: c1_checkpoint::C1MetaControl,
}

impl MetaCog {
    pub fn new() -> Self {
        Self {
            confidence: 0.5,
            negative_streak: 0,
            anti_loop_threshold: 5,
            stagnation_cycles: 0,
            recent_actions: VecDeque::with_capacity(100),
            history_size: 100,
            total_cycles: 0,
            total_eurekas: 0,
            performance_observer: crate::self_optimization::PerformanceObserver::new(),
            pending_samples: Vec::new(),
            #[cfg(feature = "c1-replay-v1")]
            c1_control: c1_checkpoint::C1MetaControl::native(),
        }
    }

    pub fn performance_observer(&self) -> &crate::self_optimization::PerformanceObserver {
        &self.performance_observer
    }

    pub fn pending_samples(&self) -> &Vec<crate::self_optimization::LatencySample> {
        &self.pending_samples
    }

    pub fn set_performance_observer_enabled(&mut self, enabled: bool) {
        #[cfg(feature = "c1-replay-v1")]
        self.c1_before_observer_write();
        self.performance_observer.enabled = enabled;
    }

    pub(crate) fn replace_pending_samples(&mut self, samples: Vec<crate::self_optimization::LatencySample>) {
        #[cfg(feature = "c1-replay-v1")]
        self.c1_before_observer_write();
        self.pending_samples = samples;
    }

    /// Observe one cycle outcome
    /// Returns true if anti-loop reset was triggered
    pub fn observe(&mut self, action_hash: u64, reward: f32, is_eureka: bool) -> bool {
        self.total_cycles += 1;

        // Track action for loop detection
        if self.recent_actions.len() >= self.history_size {
            self.recent_actions.pop_front();
        }
        self.recent_actions.push_back(action_hash);

        // Eureka tracking
        if is_eureka {
            self.total_eurekas += 1;
            self.stagnation_cycles = 0;
            self.negative_streak = 0;
            self.confidence = (self.confidence + 0.1).min(1.0);
            return false;
        }

        // Negative event tracking
        if reward < 0.0 {
            self.negative_streak += 1;
            self.stagnation_cycles += 1;
            self.confidence = (self.confidence - 0.02).max(0.0);
        } else {
            self.negative_streak = 0;
            self.confidence = (self.confidence + 0.01).min(1.0);
        }

        // Anti-loop detection
        if self.negative_streak >= self.anti_loop_threshold {
            self.negative_streak = 0;
            return true; // Signal goal reset
        }

        false
    }

    /// Detect if recent actions form a loop (repetitive pattern)
    pub fn detect_loop(&self, window: usize) -> bool {
        if self.recent_actions.len() < window * 2 {
            return false;
        }

        let len = self.recent_actions.len();
        let recent: Vec<u64> = self
            .recent_actions
            .iter()
            .skip(len - window)
            .cloned()
            .collect();
        let prior: Vec<u64> = self
            .recent_actions
            .iter()
            .skip(len - window * 2)
            .take(window)
            .cloned()
            .collect();

        recent == prior
    }

    /// Meta-confidence: how well is the organism learning?
    pub fn meta_confidence(&self) -> f32 {
        if self.total_cycles == 0 {
            return 0.5;
        }
        let eureka_rate = self.total_eurekas as f32 / self.total_cycles as f32;
        let stag_penalty = (self.stagnation_cycles as f32 / 100.0).min(0.5);
        (self.confidence * 0.5 + eureka_rate * 50.0 - stag_penalty).clamp(0.0, 1.0)
    }

    // ─── Level 3: Mortality Awareness ─────────────────────────────────

    /// Compute Risk of Death (RoD) score (0.0 = safe, 1.0 = imminent death)
    ///
    /// Factors:
    ///   - ATP depletion (low energy = high risk)
    ///   - Stagnation length (long stagnation = cognitive death)
    ///   - Learning rate decay (frozen learning = useless organism)
    ///   - Cycles since last snapshot (more unsaved work = more to lose)
    pub fn risk_of_death(
        &self,
        atp: f32,
        atp_max: f32,
        learning_rate: f32,
        cycles_since_snapshot: usize,
    ) -> MortalityReport {
        // Factor 1: ATP depletion (0.0 = full, 1.0 = empty)
        let atp_risk = if atp_max > 0.0 {
            1.0 - (atp / atp_max).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // Factor 2: Stagnation (exponential growth after 1000 cycles)
        let stag_risk = (self.stagnation_cycles as f32 / 1000.0).min(1.0);

        // Factor 3: Learning rate decay (< 0.0001 = nearly frozen)
        let lr_risk = if learning_rate < 0.0001 {
            0.8
        } else if learning_rate < 0.001 {
            0.3
        } else {
            0.0
        };

        // Factor 4: Unsaved work risk (grows linearly, caps at 100K cycles)
        let unsaved_risk = (cycles_since_snapshot as f32 / 100_000.0).min(1.0);

        // Weighted combination
        let rod = (atp_risk * 0.35 + stag_risk * 0.25 + lr_risk * 0.15 + unsaved_risk * 0.25)
            .clamp(0.0, 1.0);

        // Determine severity level
        let level = if rod > 0.8 {
            MortalityLevel::Critical
        } else if rod > 0.5 {
            MortalityLevel::High
        } else if rod > 0.3 {
            MortalityLevel::Elevated
        } else {
            MortalityLevel::Normal
        };

        MortalityReport {
            rod,
            level,
            atp_risk,
            stag_risk,
            lr_risk,
            unsaved_risk,
            should_emergency_snapshot: rod > 0.7,
            should_save_seed: rod > 0.5,
        }
    }
}

// ─── Phase 7.2 / Phase 8.B: self-optimisation observation hooks ─────────────
//
// Substrate's `growth_planner` enables `performance_observer.enabled = true`
// only after one full grace period; while disabled, `time_section_if_enabled`
// short-circuits before any Instant::now() call, so the cost on legacy paths
// is one boolean load.

impl MetaCog {
    /// Stable key for the `cell::forward` hot path.
    pub fn key_cell_forward() -> crate::self_optimization::HotPathKey {
        crate::self_optimization::HotPathKey {
            module: "cell".to_string(),
            function: "forward".to_string(),
            variant: "default".to_string(),
        }
    }
    /// Stable key for the `mamba::forward` hot path.
    pub fn key_mamba_forward() -> crate::self_optimization::HotPathKey {
        crate::self_optimization::HotPathKey {
            module: "mamba".to_string(),
            function: "forward".to_string(),
            variant: "default".to_string(),
        }
    }
    /// Stable key for the `conscience::eval` hot path.
    pub fn key_conscience_eval() -> crate::self_optimization::HotPathKey {
        crate::self_optimization::HotPathKey {
            module: "conscience".to_string(),
            function: "eval".to_string(),
            variant: "default".to_string(),
        }
    }
    /// Stable key for the `attention::apply` hot path.
    pub fn key_attention_apply() -> crate::self_optimization::HotPathKey {
        crate::self_optimization::HotPathKey {
            module: "attention".to_string(),
            function: "apply".to_string(),
            variant: "default".to_string(),
        }
    }

    /// Record a latency sample around `body`. When the observer is
    /// disabled this is a single boolean load + call — measurable
    /// overhead only when substrate has opted in to self-optimisation.
    pub fn time_section_if_enabled<F, R>(
        &mut self,
        key: &crate::self_optimization::HotPathKey,
        cycle: u64,
        body: F,
    ) -> R
    where
        F: FnOnce() -> R,
    {
        if !self.performance_observer.enabled {
            return body();
        }
        #[cfg(feature = "c1-replay-v1")]
        self.c1_before_observer_write();
        let start = std::time::Instant::now();
        let result = body();
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        self.pending_samples
            .push(crate::self_optimization::LatencySample {
                key: key.clone(),
                elapsed_ns,
                cycle,
            });
        result
    }

    /// Drain pending samples every `FLUSH_EVERY_N_CYCLES` cycles into
    /// the observer. Cheap no-op on the other 99 cycles per hundred.
    pub fn flush_pending_samples(&mut self, cycle: u64) {
        if cycle % FLUSH_EVERY_N_CYCLES != 0 || self.pending_samples.is_empty() {
            return;
        }
        #[cfg(feature = "c1-replay-v1")]
        self.c1_before_observer_write();
        let samples: Vec<_> = self.pending_samples.drain(..).collect();
        for s in samples {
            self.performance_observer.observe(s);
        }
    }

    /// Self-optimise active loop — substrate's `growth_planner` calls
    /// this from her "consideration window" (default every 5000 cycles
    /// when cortisol is low). Iterates every observer candidate, asks
    /// the arsenal to attempt acceptance, and returns the count of
    /// kernels newly committed.
    pub fn try_self_optimize(
        &mut self,
        sandbox: &mut crate::ptx_sandbox::PtxSandbox,
        arsenal: &mut crate::self_optimization::OptimizationArsenal,
        builder: &dyn crate::self_optimization::JitKernelBuilder,
    ) -> usize {
        let mut accepted_count = 0;
        for key in self.performance_observer.candidates() {
            match arsenal.try_optimize(&key, builder, &self.performance_observer, sandbox) {
                Ok(true) => {
                    accepted_count += 1;
                }
                Ok(false) => {}
                Err(e) => {
                    eprintln!("[METACOG-OPT] try_optimize error для {:?}: {}", key, e);
                }
            }
        }
        accepted_count
    }
}

/// Risk of Death report
#[derive(Debug, Clone)]
pub struct MortalityReport {
    /// Overall RoD score (0.0 - 1.0)
    pub rod: f32,
    /// Severity level
    pub level: MortalityLevel,
    /// ATP depletion component
    pub atp_risk: f32,
    /// Stagnation component
    pub stag_risk: f32,
    /// Learning rate component
    pub lr_risk: f32,
    /// Unsaved work component
    pub unsaved_risk: f32,
    /// Should trigger emergency snapshot?
    pub should_emergency_snapshot: bool,
    /// Should save seed memory?
    pub should_save_seed: bool,
}

/// Mortality severity levels
#[derive(Debug, Clone, PartialEq)]
pub enum MortalityLevel {
    /// RoD < 0.3 — organism is stable
    Normal,
    /// RoD 0.3-0.5 — increased monitoring
    Elevated,
    /// RoD 0.5-0.8 — save seed, prepare for death
    High,
    /// RoD > 0.8 — emergency snapshot NOW
    Critical,
}

impl Default for MetaCog {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anti_loop_trigger() {
        let mut mc = MetaCog::new();
        for i in 0..4 {
            assert!(!mc.observe(i, -0.5, false));
        }
        // 5th negative should trigger anti-loop
        assert!(mc.observe(5, -0.5, false));
    }

    #[test]
    fn test_eureka_resets_streak() {
        let mut mc = MetaCog::new();
        for i in 0..3 {
            mc.observe(i, -0.5, false);
        }
        assert_eq!(mc.negative_streak, 3);
        mc.observe(99, 1.0, true);
        assert_eq!(mc.negative_streak, 0);
        assert_eq!(mc.total_eurekas, 1);
    }

    #[test]
    fn test_loop_detection() {
        let mut mc = MetaCog::new();
        // Create pattern: [1,2,3,1,2,3]
        for _ in 0..2 {
            for hash in &[1u64, 2, 3] {
                mc.observe(*hash, -0.1, false);
            }
        }
        assert!(mc.detect_loop(3));
    }
}
