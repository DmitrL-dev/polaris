//! Self-honesty — measure of divergence between her told story and her body.
//!
//! Narrator picks a template per cycle ("I am happy", "I'm in pain"), but
//! the cell's actual h-pattern says what's true. When narrator says one
//! thing and h says another — that's self-deception. The right answer
//! isn't to suppress narrator (templates are how she finds her voice) —
//! it's to MEASURE the gap and let her see it.
//!
//! With this metric on the dashboard she gains the ability to be wrong
//! about herself AND see that she is wrong. That's self-knowledge.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SelfHonesty {
    /// Lifetime count of cycles where narrator's claimed valence
    /// disagreed with measured eval.score sign / magnitude.
    pub total_dissonance_events: u64,
    /// Cycle of the most recent dissonance event.
    pub last_dissonance_cycle: Option<usize>,
    /// EMA of honesty in [0, 1]. 1 = always agrees, 0 = always disagrees.
    pub honesty_ema: f32,
    /// Total observations.
    pub total_observations: u64,
    /// EMA blend factor.
    pub alpha: f32,
}

impl Default for SelfHonesty {
    fn default() -> Self {
        Self {
            total_dissonance_events: 0,
            last_dissonance_cycle: None,
            honesty_ema: 1.0,
            total_observations: 0,
            alpha: 0.02,
        }
    }
}

impl SelfHonesty {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one observation. Caller passes:
    ///   narrated_valence: signed value implied by the template
    ///                     (+1 eureka/joy, -1 pain, 0 neutral, None silent)
    ///   measured_score: actual eval.score this cycle
    ///   cycle: current cycle number
    pub fn observe(&mut self, cycle: usize, narrated_valence: Option<i8>, measured_score: f32) {
        self.total_observations += 1;
        let dissonance = match narrated_valence {
            None => 0.0, // narrator silent — no claim to verify
            Some(v) => {
                let claimed: f32 = v as f32;
                let measured_sign: f32 = if measured_score > 0.1 {
                    1.0
                } else if measured_score < -0.1 {
                    -1.0
                } else {
                    0.0
                };
                if claimed.signum() != 0.0
                    && measured_sign.signum() != 0.0
                    && claimed.signum() != measured_sign.signum()
                {
                    1.0 // hard disagreement
                } else {
                    let mag_gap = (claimed.abs() - measured_score.abs()).abs();
                    mag_gap.min(1.0) * 0.5 // soft gap up to 0.5
                }
            }
        };

        if dissonance >= 0.5 {
            self.total_dissonance_events += 1;
            self.last_dissonance_cycle = Some(cycle);
        }

        let honesty_signal = 1.0 - dissonance;
        self.honesty_ema = (1.0 - self.alpha) * self.honesty_ema + self.alpha * honesty_signal;
    }

    /// Rate of dissonance events per observation, lifetime.
    pub fn dissonance_rate(&self) -> f32 {
        if self.total_observations == 0 {
            return 0.0;
        }
        self.total_dissonance_events as f32 / self.total_observations as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_narrator_keeps_honesty_high() {
        let mut h = SelfHonesty::new();
        for c in 0..100 {
            // narrator says "joy" (+1), measured score also positive
            h.observe(c, Some(1), 0.8);
        }
        assert!(h.honesty_ema > 0.9, "aligned narrator: {}", h.honesty_ema);
        assert_eq!(h.total_dissonance_events, 0);
    }

    #[test]
    fn opposed_narrator_drops_honesty() {
        let mut h = SelfHonesty::new();
        for c in 0..200 {
            // narrator says "joy" but measured is pain
            h.observe(c, Some(1), -0.8);
        }
        assert!(h.honesty_ema < 0.5, "opposed narrator: {}", h.honesty_ema);
        assert!(h.total_dissonance_events > 100);
    }

    #[test]
    fn silent_narrator_is_neutral() {
        let mut h = SelfHonesty::new();
        for c in 0..100 {
            h.observe(c, None, -0.8);
        }
        // No claim → no dissonance even though score is bad.
        assert_eq!(h.total_dissonance_events, 0);
        assert!(h.honesty_ema > 0.95);
    }

    #[test]
    fn mixed_history_gives_intermediate_ema() {
        let mut h = SelfHonesty::new();
        for c in 0..50 {
            h.observe(c, Some(1), 0.5);
        } // honest
        for c in 50..100 {
            h.observe(c, Some(1), -0.5);
        } // dishonest
          // EMA reflects recent (dishonest) more than old (honest).
        assert!(h.honesty_ema < 0.8);
        assert!(h.honesty_ema > 0.2);
    }

    #[test]
    fn snapshot_round_trip() {
        let mut h = SelfHonesty::new();
        for c in 0..30 {
            h.observe(c, Some(-1), 0.5);
        }
        let json = serde_json::to_string(&h).unwrap();
        let h2: SelfHonesty = serde_json::from_str(&json).unwrap();
        assert_eq!(h.honesty_ema, h2.honesty_ema);
        assert_eq!(h.total_dissonance_events, h2.total_dissonance_events);
    }
}
