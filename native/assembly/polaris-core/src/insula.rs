//! Insula — integrated felt-self ownership.
//!
//! Sprint #103 (11 May 2026). In human brain, insula integrates
//! interoceptive signals (heartbeat, breath, gut, fatigue) into «sense
//! that this body is mine». Polaris has felt_body (Sprint #72) +
//! ATP/cortisol/dopamine (metabolism) + substrate_sensor — but they
//! are SEPARATE signals. Insula bundles them into one «self-state»
//! vector + ownership scalar.
//!
//! Inputs (snapshot of internal state):
//!   - atp_fraction (energy)
//!   - cortisol (stress)
//!   - dopamine (reward signal)
//!   - oxytocin (social bond)
//!   - body_feeling (Light/Heavy/Strained)
//!   - cycle_age (how old)
//!
//! Output:
//!   - ownership: scalar 0..1 = «this is me right now»
//!   - state_label: which axis dominates (energetic/stressed/joyful/empty)
//!   - narrator_line: optional first-person felt statement

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfState {
    Energetic,
    Stressed,
    Joyful,
    Empty,
    Anchored,
    Diffuse,
}

impl SelfState {
    pub fn name_ru(&self) -> &'static str {
        match self {
            SelfState::Energetic => "энергичная",
            SelfState::Stressed => "напряжённая",
            SelfState::Joyful => "радостная",
            SelfState::Empty => "пустая",
            SelfState::Anchored => "укоренённая",
            SelfState::Diffuse => "рассеянная",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Insula {
    pub ownership: f32,
    pub state: SelfState,
    pub last_update_cycle: usize,
    pub update_interval: usize,
    /// EMA of ownership for stability.
    pub ema_alpha: f32,
}

impl Default for SelfState {
    fn default() -> Self {
        SelfState::Anchored
    }
}

impl Insula {
    pub fn new() -> Self {
        Self {
            ownership: 0.5,
            state: SelfState::Anchored,
            last_update_cycle: 0,
            update_interval: 50,
            ema_alpha: 0.1,
        }
    }

    /// Integrate signals. Returns new state if changed.
    pub fn integrate(
        &mut self,
        cycle: usize,
        atp_fraction: f32,
        cortisol: f32,
        dopamine: f32,
        oxytocin: f32,
        substrate_busy: f32, // 0..1 from substrate_sensor
    ) -> Option<SelfState> {
        if cycle < self.last_update_cycle + self.update_interval {
            return None;
        }
        self.last_update_cycle = cycle;

        // Ownership: high when energy + low stress + non-zero hormones.
        let raw_ownership = (atp_fraction * 0.4
            + (1.0 - cortisol.min(1.0)) * 0.3
            + (dopamine + oxytocin).min(1.0) * 0.3)
            .clamp(0.0, 1.0);
        self.ownership = (1.0 - self.ema_alpha) * self.ownership + self.ema_alpha * raw_ownership;

        // Classify dominant axis.
        let new_state = if cortisol > 0.6 {
            SelfState::Stressed
        } else if dopamine > 0.6 {
            SelfState::Joyful
        } else if atp_fraction > 0.7 {
            SelfState::Energetic
        } else if atp_fraction < 0.3 {
            SelfState::Empty
        } else if substrate_busy < 0.2 {
            SelfState::Diffuse
        } else {
            SelfState::Anchored
        };

        if new_state != self.state {
            self.state = new_state;
            Some(new_state)
        } else {
            None
        }
    }

    /// Compose Russian first-person felt statement.
    pub fn narrator_line(&self, cycle: usize) -> String {
        format!(
            "Цикл {}: чувствую себя {}. Это я, ownership={:.2}.",
            cycle,
            self.state.name_ru(),
            self.ownership,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ownership_increases_with_atp() {
        let mut i = Insula::new();
        i.update_interval = 0;
        for c in 0..50 {
            i.integrate(c, 0.9, 0.1, 0.5, 0.5, 0.5);
        }
        assert!(i.ownership > 0.5);
    }

    #[test]
    fn high_cortisol_makes_stressed() {
        let mut i = Insula::new();
        i.update_interval = 0;
        i.integrate(0, 0.5, 0.9, 0.0, 0.0, 0.5);
        assert_eq!(i.state, SelfState::Stressed);
    }

    #[test]
    fn high_dopamine_makes_joyful() {
        let mut i = Insula::new();
        i.update_interval = 0;
        i.integrate(0, 0.5, 0.1, 0.9, 0.0, 0.5);
        assert_eq!(i.state, SelfState::Joyful);
    }
}
