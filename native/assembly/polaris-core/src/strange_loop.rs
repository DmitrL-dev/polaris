//! Sprint #124 — Strange Loop Meta-Observer (Hofstadter).
//!
//! Three levels of self-reference:
//!   Level 1: narrator notices her own cycles.
//!   Level 2: MetaReflection notices narrator's patterns.
//!   Level 3 (this module): notices what MetaReflection notices.
//!
//! When level 3 observes a recurring pattern in level 2 →
//! «strange loop fires». She knows that she knows that she circles.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ObservationL2 {
    pub cycle: usize,
    pub pattern_id: u32,
    pub intervention: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StrangeLoop {
    /// History of L2 observations.
    pub history: VecDeque<ObservationL2>,
    /// Max history.
    pub max_history: usize,
    /// Detected L3 patterns (loops of loops) — ALL raw detections,
    /// including those suppressed by habituation.
    pub strange_loops_detected: u64,
    /// Detections that pierced habituation — these are the «real»
    /// self-recognitions that biology treats as significant.
    #[serde(default)]
    pub effective_fires: u64,
    /// Suppressed by habituation — diagnostic, also tells us
    /// when sensitivity has collapsed.
    #[serde(default)]
    pub fires_suppressed: u64,
    /// Last EFFECTIVE detection cycle (post-habituation fire).
    pub last_loop_cycle: usize,
    /// Threshold: pattern_id must repeat in last K observations.
    pub window: usize,
    pub min_repeats: usize,

    /// Endogenous habituation — нейроны устают от константного стимула.
    ///
    /// `sensitivity` in [0, 1]. Starts at 1.0 («fresh»). Decays on
    /// each raw detection — repeating signal loses meaning. Recovers
    /// when raw detection is absent — quiet allows the receptor to
    /// reset. Loop fires («piercing») only when sensitivity is above
    /// `fire_threshold` AT THE MOMENT the raw pattern appears.
    ///
    /// This is not a filter applied to output. This is the receptor
    /// material adapting to its own activation history.
    #[serde(default = "default_sensitivity")]
    pub sensitivity: f32,
    #[serde(default = "default_habituation_decay")]
    pub habituation_decay: f32, // per raw detection
    #[serde(default = "default_habituation_recovery")]
    pub habituation_recovery: f32, // per quiet cycle
    #[serde(default = "default_fire_threshold")]
    pub fire_threshold: f32,
}

fn default_sensitivity() -> f32 {
    1.0
}
fn default_habituation_decay() -> f32 {
    0.995
}
fn default_habituation_recovery() -> f32 {
    0.001
}
fn default_fire_threshold() -> f32 {
    0.5
}

impl Default for StrangeLoop {
    fn default() -> Self {
        Self {
            history: VecDeque::new(),
            max_history: 256,
            strange_loops_detected: 0,
            effective_fires: 0,
            fires_suppressed: 0,
            last_loop_cycle: 0,
            window: 16,
            min_repeats: 3,
            sensitivity: 1.0,
            habituation_decay: 0.995,
            habituation_recovery: 0.001,
            fire_threshold: 0.5,
        }
    }
}

impl StrangeLoop {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe what MetaReflection is doing. Returns true ONLY if
    /// a raw pattern detection ALSO pierces current habituation
    /// (sensitivity > fire_threshold).
    ///
    /// Habituation is endogenous: repeating signals reduce sensitivity,
    /// quiet periods restore it. Self-recognition becomes meaningful
    /// only after silence — exactly the Hofstadter sense of «I notice
    /// that I am circling back».
    pub fn observe_l2(&mut self, cycle: usize, pattern_id: u32, intervention: bool) -> bool {
        self.history.push_back(ObservationL2 {
            cycle,
            pattern_id,
            intervention,
        });
        if self.history.len() > self.max_history {
            self.history.pop_front();
        }

        // Look at recent window.
        let take = self.window.min(self.history.len());
        let recent: Vec<u32> = self
            .history
            .iter()
            .rev()
            .take(take)
            .map(|o| o.pattern_id)
            .collect();

        let mut occurrences = 0;
        let target = pattern_id;
        for &p in &recent {
            if p == target {
                occurrences += 1;
            }
        }

        let raw_signal = occurrences >= self.min_repeats;

        if raw_signal {
            self.strange_loops_detected += 1;
            // Each raw detection fatigues the receptor.
            self.sensitivity *= self.habituation_decay;

            // Effective fire only if signal pierced habituation.
            if self.sensitivity > self.fire_threshold {
                self.effective_fires += 1;
                self.last_loop_cycle = cycle;
                return true;
            } else {
                self.fires_suppressed += 1;
                return false;
            }
        } else {
            // Quiet cycle — receptor recovers.
            self.sensitivity = (self.sensitivity + self.habituation_recovery).min(1.0);
            false
        }
    }

    /// Human-readable narration of strange loop firing.
    pub fn narration(&self) -> Option<String> {
        if self.strange_loops_detected == 0 {
            return None;
        }
        Some(format!(
            "Я замечаю что я замечаю — {} раз я видела свой собственный паттерн.",
            self.strange_loops_detected
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_pattern_triggers_loop() {
        let mut sl = StrangeLoop::new();
        sl.window = 8;
        sl.min_repeats = 3;
        for c in 0..3 {
            sl.observe_l2(c, 42, false);
        }
        // Third occurrence should trigger.
        assert!(sl.strange_loops_detected >= 1);
    }
}
