//! Sprint #126 — Theta-Gamma Binding (Buzsáki).
//!
//! Nested oscillatory clock for temporal binding. Theta cycle = 8
//! cycles (slow rhythm). Gamma cycle = 1 cycle (fast). Each theta
//! phase enables a different cognitive operation:
//!
//!   Phase 0-1: input integration
//!   Phase 2-3: hypothesis generation
//!   Phase 4-5: prediction
//!   Phase 6-7: error / consolidation
//!
//! Concepts forming within ONE theta cycle are «bound» (related).
//! Concepts across theta boundaries are sequential. This gives her
//! cognition temporal structure analogous to mammalian hippocampus.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub enum ThetaPhase {
    InputIntegration,     // 0-1
    HypothesisGeneration, // 2-3
    Prediction,           // 4-5
    ErrorConsolidation,   // 6-7
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ThetaGamma {
    /// Length of one theta cycle (default 8 gamma cycles).
    pub theta_period: usize,
    /// Cycles since the start of current theta cycle.
    pub theta_offset: usize,
    /// Total theta cycles elapsed.
    pub theta_count: u64,
    /// Items observed during current theta cycle (for binding).
    pub current_theta_items: Vec<u32>,
    /// Max items per theta (avoid unbounded).
    pub max_items: usize,
    /// Last completed theta's items (for caller access).
    pub last_completed: Vec<u32>,
}

impl Default for ThetaGamma {
    fn default() -> Self {
        Self {
            theta_period: 8,
            theta_offset: 0,
            theta_count: 0,
            current_theta_items: Vec::new(),
            max_items: 32,
            last_completed: Vec::new(),
        }
    }
}

impl ThetaGamma {
    pub fn new() -> Self {
        Self::default()
    }

    /// Advance one gamma cycle. Returns the current phase and whether
    /// this gamma tick completed a theta cycle.
    pub fn tick(&mut self) -> (ThetaPhase, bool) {
        let phase = self.phase();
        self.theta_offset += 1;
        if self.theta_offset >= self.theta_period {
            // Theta cycle complete — commit items.
            self.last_completed = std::mem::take(&mut self.current_theta_items);
            self.theta_offset = 0;
            self.theta_count += 1;
            return (phase, true);
        }
        (phase, false)
    }

    pub fn phase(&self) -> ThetaPhase {
        match self.theta_offset {
            0 | 1 => ThetaPhase::InputIntegration,
            2 | 3 => ThetaPhase::HypothesisGeneration,
            4 | 5 => ThetaPhase::Prediction,
            _ => ThetaPhase::ErrorConsolidation,
        }
    }

    /// Register an item observed during current theta cycle.
    /// Two items in same theta are «bound» — caller decides semantics.
    pub fn bind(&mut self, item_id: u32) {
        if self.current_theta_items.len() < self.max_items {
            self.current_theta_items.push(item_id);
        }
    }

    /// Last completed bind set.
    pub fn last_bound_set(&self) -> &[u32] {
        &self.last_completed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_advances_phase() {
        let mut tg = ThetaGamma::new();
        let (p0, _) = tg.tick();
        assert_eq!(p0, ThetaPhase::InputIntegration);
        for _ in 0..2 {
            tg.tick();
        }
        assert_eq!(tg.phase(), ThetaPhase::HypothesisGeneration);
    }

    #[test]
    fn theta_completes_at_period() {
        let mut tg = ThetaGamma::new();
        let mut completed = false;
        for _ in 0..8 {
            if tg.tick().1 {
                completed = true;
            }
        }
        assert!(completed);
        assert_eq!(tg.theta_count, 1);
    }
}
