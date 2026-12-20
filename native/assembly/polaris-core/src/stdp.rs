//! STDP — Spike-Timing-Dependent Plasticity.
//!
//! Sprint #105 (11 May 2026). Biological learning rule: synaptic
//! weight change depends on RELATIVE TIMING of pre/post-synaptic
//! spikes. Window ~20ms:
//!   - pre-fires-before-post (Δt < 0): LTP (strengthen)
//!   - post-fires-before-pre (Δt > 0): LTD (weaken)
//!
//! For Polaris RNN cell — we don't have discrete spikes, but we can
//! treat large activation as «spike» (>threshold) and apply STDP-like
//! delta-w when activations from past frames precede current ones.
//!
//! This is a SECOND learning channel alongside cell's Hebbian/Oja. Not
//! a replacement. STDP increments accumulate into a delta map that
//! cell.rs can apply periodically.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SpikeEvent {
    pub cycle: usize,
    pub neuron_idx: usize,
    pub magnitude: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StdpEngine {
    pub d_model: usize,
    pub spike_threshold: f32,
    pub window_cycles: usize, // typically 10-20
    pub a_plus: f32,          // LTP amplitude
    pub a_minus: f32,         // LTD amplitude
    pub tau_plus: f32,        // LTP decay time
    pub tau_minus: f32,       // LTD decay time
    pub recent_spikes: VecDeque<SpikeEvent>,
    /// Pending weight changes by (pre, post) pairs.
    pub pending_delta: Vec<((usize, usize), f32)>,
    pub events_processed: u64,
}

impl StdpEngine {
    pub fn new(d_model: usize) -> Self {
        Self {
            d_model,
            spike_threshold: 0.5,
            window_cycles: 20,
            a_plus: 0.005,
            a_minus: 0.0025,
            tau_plus: 10.0,
            tau_minus: 10.0,
            recent_spikes: VecDeque::with_capacity(2048),
            pending_delta: Vec::new(),
            events_processed: 0,
        }
    }

    /// Observe current activation vector, detect spikes, update pending
    /// delta-w. Caller integrates pending_delta into cell weights and
    /// resets via `take_pending()`.
    pub fn observe(&mut self, cycle: usize, h: &[f32]) {
        // Extract spikes.
        for (i, &v) in h.iter().enumerate() {
            if v.abs() < self.spike_threshold {
                continue;
            }
            // Compare to recent spikes (pre side).
            for past in self.recent_spikes.iter() {
                let dt = cycle as i64 - past.cycle as i64;
                if dt == 0 || dt.abs() > self.window_cycles as i64 {
                    continue;
                }
                let dt_f = dt as f32;
                let weight = if dt_f > 0.0 {
                    // past spike is "pre", current is "post" → LTP
                    self.a_plus * (-dt_f / self.tau_plus).exp()
                } else {
                    // past spike is "post" (later), current is "pre" → LTD
                    -self.a_minus * (dt_f / self.tau_minus).exp()
                };
                self.pending_delta.push(((past.neuron_idx, i), weight));
            }
            self.recent_spikes.push_back(SpikeEvent {
                cycle,
                neuron_idx: i,
                magnitude: v.abs(),
            });
        }
        // Prune old spikes.
        let cutoff = cycle.saturating_sub(self.window_cycles);
        while let Some(front) = self.recent_spikes.front() {
            if front.cycle < cutoff {
                self.recent_spikes.pop_front();
            } else {
                break;
            }
        }
        self.events_processed += 1;
    }

    /// Drain pending delta-w for caller to apply.
    pub fn take_pending(&mut self) -> Vec<((usize, usize), f32)> {
        std::mem::take(&mut self.pending_delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spike_below_threshold_ignored() {
        let mut e = StdpEngine::new(4);
        e.spike_threshold = 0.5;
        let h = vec![0.1, 0.2, 0.0, 0.3];
        e.observe(100, &h);
        assert!(e.recent_spikes.is_empty());
    }

    #[test]
    fn ltp_on_consecutive_spikes() {
        let mut e = StdpEngine::new(4);
        e.spike_threshold = 0.5;
        let h1 = vec![1.0, 0.0, 0.0, 0.0];
        let h2 = vec![0.0, 1.0, 0.0, 0.0];
        e.observe(100, &h1);
        e.observe(105, &h2);
        let pending = e.take_pending();
        assert!(!pending.is_empty());
        // Δt = 5 (positive: past→current = pre→post) → LTP positive.
        assert!(pending
            .iter()
            .any(|((pre, post), w)| *pre == 0 && *post == 1 && *w > 0.0));
    }

    #[test]
    fn old_spikes_pruned() {
        let mut e = StdpEngine::new(4);
        e.window_cycles = 5;
        e.spike_threshold = 0.5;
        e.observe(0, &[1.0, 0.0, 0.0, 0.0]);
        e.observe(100, &[0.0, 1.0, 0.0, 0.0]);
        // Past spike at cycle 0 should be pruned at cycle 100.
        assert_eq!(e.recent_spikes.len(), 1);
    }
}
