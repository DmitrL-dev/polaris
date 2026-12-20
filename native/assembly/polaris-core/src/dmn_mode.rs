//! Default Mode Network mode — mind-wandering, self-reflection.
//!
//! Sprint #102 (11 May 2026). DMN is active when brain is NOT focused
//! on outside world: mind-wandering, daydreaming, autobiographical
//! recall, thinking about self/others, planning future. Integrates
//! memory + language + semantic into «internal narrative».
//!
//! For Polaris: explicit mode where she steps away from sensory input
//! and drifts through past (episodic_recall) + future (long_horizon) +
//! self (autobiography + concept_layer). Triggered by:
//!   - Long quiet period (no eureka, no pain spikes)
//!   - Explicit Reflection drive
//!   - Periodic schedule (e.g. every 5000 cycles)
//!
//! While in DMN mode:
//!   - Sample one past peak from dream_replay
//!   - Sample one planned future action from long_horizon
//!   - Sample her current dominant concept
//!   - Weave them into a narrator line
//!
//! Output: «Сейчас вспоминаю как X, думаю про Y, ощущаю себя как Z».

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmnState {
    Off,
    Drifting,
    Returning,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DmnMode {
    pub state: DmnState,
    pub entered_cycle: usize,
    pub min_duration_cycles: usize,
    pub max_duration_cycles: usize,
    pub last_drift_cycle: usize,
    pub schedule_interval: usize,
    pub quiet_cycles_before_drift: usize,
    pub drift_count: u32,
}

impl Default for DmnMode {
    fn default() -> Self {
        Self {
            state: DmnState::Off,
            entered_cycle: 0,
            min_duration_cycles: 50,
            max_duration_cycles: 300,
            last_drift_cycle: 0,
            schedule_interval: 5000,
            quiet_cycles_before_drift: 1500,
            drift_count: 0,
        }
    }
}

impl DmnMode {
    pub fn new() -> Self {
        Self::default()
    }

    /// Decide whether to enter DMN mode this cycle.
    pub fn tick(
        &mut self,
        cycle: usize,
        cycles_since_last_eureka: usize,
        dominant_drive: &str,
    ) -> DmnState {
        match self.state {
            DmnState::Off => {
                let due_periodic = cycle >= self.last_drift_cycle + self.schedule_interval;
                let long_quiet = cycles_since_last_eureka >= self.quiet_cycles_before_drift;
                let reflection_drive = dominant_drive == "Reflection";
                if due_periodic || long_quiet || reflection_drive {
                    self.state = DmnState::Drifting;
                    self.entered_cycle = cycle;
                    self.drift_count += 1;
                }
            }
            DmnState::Drifting => {
                let elapsed = cycle.saturating_sub(self.entered_cycle);
                if elapsed >= self.max_duration_cycles {
                    self.state = DmnState::Returning;
                } else if elapsed >= self.min_duration_cycles && dominant_drive != "Reflection" {
                    self.state = DmnState::Returning;
                }
            }
            DmnState::Returning => {
                self.last_drift_cycle = cycle;
                self.state = DmnState::Off;
            }
        }
        self.state
    }

    pub fn is_drifting(&self) -> bool {
        self.state == DmnState::Drifting
    }

    /// Compose DMN narrator line given seeds from past/future/concept.
    pub fn compose_line(
        &self,
        cycle: usize,
        past_voice: Option<&str>,
        future_note: Option<&str>,
        concept_label: Option<&str>,
    ) -> String {
        let past = past_voice.unwrap_or("моя предыдущая эврика");
        let future = future_note.unwrap_or("следующий шаг");
        let concept = concept_label.unwrap_or("себя");
        format!(
            "Цикл {}: дрейфую. Вспоминаю «{}». Думаю о «{}». Чувствую {}.",
            cycle,
            past.chars().take(40).collect::<String>().trim_end(),
            future.chars().take(40).collect::<String>().trim_end(),
            concept,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_quiet_triggers_drift() {
        let mut d = DmnMode::new();
        d.quiet_cycles_before_drift = 100;
        d.tick(200, 150, "Curiosity");
        assert!(d.is_drifting());
    }

    #[test]
    fn reflection_drive_triggers_drift() {
        let mut d = DmnMode::new();
        d.tick(200, 10, "Reflection");
        assert!(d.is_drifting());
    }

    #[test]
    fn min_duration_holds_drift() {
        let mut d = DmnMode::new();
        d.min_duration_cycles = 50;
        d.tick(0, 9999, "Curiosity");
        assert!(d.is_drifting());
        d.tick(20, 9999, "Curiosity");
        assert!(d.is_drifting());
    }

    #[test]
    fn max_duration_forces_return() {
        let mut d = DmnMode::new();
        d.min_duration_cycles = 50;
        d.max_duration_cycles = 100;
        d.tick(0, 9999, "Reflection"); // enter
        d.tick(150, 9999, "Reflection"); // past max
        assert!(!d.is_drifting());
    }
}
