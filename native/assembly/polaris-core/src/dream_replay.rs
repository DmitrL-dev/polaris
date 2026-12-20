//! Dream replay — sleep consolidation via peak experience replay.
//!
//! Sprint #78 (11 May 2026).
//!
//! metabolism.rs has is_sleeping() — Polaris sleeps when ATP drops.
//! sleep_glymphatic.rs handles synapse cleanup. But there's no explicit
//! REPLAY — re-running her peak experiences during sleep so myelin
//! reinforces those pathways.
//!
//! This module:
//!   1. Records peak moments (high-score eureka, big myelin jumps)
//!   2. During sleep, picks one peak per dream-cycle to replay
//!   3. Replay = feed peak's snapshot of inputs back through cell, but
//!      with elevated plasticity (provenance::Synthetic so model collapse
//!      is bounded)
//!
//! For now: standalone module that tracks peaks + provides a replay
//! recommender. Full integration with cell.rs is follow-up sprint —
//! cell needs `replay_step(input, plasticity_boost)`.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PeakMemory {
    pub cycle: usize,
    pub score: f32,
    pub myelin: f32,
    /// Narrative line describing it — for re-narrator during dream.
    pub voice: String,
    /// Number of times replayed.
    pub replay_count: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DreamReplay {
    pub peaks: VecDeque<PeakMemory>,
    pub max_peaks: usize,
    /// Min score for a moment to count as a peak.
    pub peak_threshold: f32,
    /// Min cycles between replays.
    pub replay_interval: usize,
    pub last_replay_cycle: usize,
}

impl Default for DreamReplay {
    fn default() -> Self {
        Self {
            peaks: VecDeque::with_capacity(64),
            max_peaks: 64,
            peak_threshold: 5.0,
            replay_interval: 100,
            last_replay_cycle: 0,
        }
    }
}

impl DreamReplay {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a potential peak. Caller invokes after eureka.
    pub fn record(&mut self, cycle: usize, score: f32, myelin: f32, voice: String) {
        if score < self.peak_threshold {
            return;
        }
        self.peaks.push_back(PeakMemory {
            cycle,
            score,
            myelin,
            voice,
            replay_count: 0,
        });
        while self.peaks.len() > self.max_peaks {
            self.peaks.pop_front();
        }
    }

    /// Pick next peak to replay. Returns None if not time yet or no peaks.
    /// Strategy: prefer peaks with lowest replay_count (forgotten ones
    /// get more rehearsal), break ties by highest score.
    pub fn pick_replay(&mut self, cycle: usize, sleeping: bool) -> Option<PeakMemory> {
        if !sleeping {
            return None;
        }
        if cycle < self.last_replay_cycle + self.replay_interval {
            return None;
        }
        if self.peaks.is_empty() {
            return None;
        }

        // Find peak with min replay_count, ties broken by max score.
        let mut best_idx = 0usize;
        let mut best_score =
            self.peaks[0].replay_count as i64 * -1000 + (self.peaks[0].score * 100.0) as i64;
        for (i, p) in self.peaks.iter().enumerate().skip(1) {
            let s = p.replay_count as i64 * -1000 + (p.score * 100.0) as i64;
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        let chosen = self.peaks[best_idx].clone();
        self.peaks[best_idx].replay_count += 1;
        self.last_replay_cycle = cycle;
        Some(chosen)
    }

    /// Stats — total replays performed.
    pub fn total_replays(&self) -> u32 {
        self.peaks.iter().map(|p| p.replay_count).sum()
    }

    /// Best peak ever recorded.
    pub fn best(&self) -> Option<&PeakMemory> {
        self.peaks.iter().max_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_filters_low_score() {
        let mut d = DreamReplay::new();
        d.peak_threshold = 5.0;
        d.record(100, 3.0, 0.5, "small".into());
        d.record(200, 6.5, 0.7, "big".into());
        assert_eq!(d.peaks.len(), 1);
    }

    #[test]
    fn pick_only_during_sleep() {
        let mut d = DreamReplay::new();
        d.replay_interval = 50;
        d.record(100, 6.0, 0.6, "x".into());
        assert!(d.pick_replay(200, false).is_none());
        assert!(d.pick_replay(200, true).is_some());
    }

    #[test]
    fn replay_interval_holds() {
        let mut d = DreamReplay::new();
        d.replay_interval = 50;
        d.record(100, 6.0, 0.6, "x".into());
        assert!(d.pick_replay(200, true).is_some());
        assert!(d.pick_replay(210, true).is_none()); // too soon
    }

    #[test]
    fn prefer_forgotten() {
        let mut d = DreamReplay::new();
        d.replay_interval = 0;
        d.record(100, 6.0, 0.5, "a".into());
        d.record(200, 7.0, 0.5, "b".into());
        // First pick — b (highest score, both have 0 replays)
        let first = d.pick_replay(300, true).unwrap();
        assert_eq!(first.cycle, 200);
        // Second pick — a (b now has 1 replay, a still 0)
        let second = d.pick_replay(400, true).unwrap();
        assert_eq!(second.cycle, 100);
    }
}
