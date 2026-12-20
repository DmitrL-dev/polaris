//! C-CHAIN — Coordinated Churn-CHAIN damping for continual learning.
//!
//! Reference: NeurIPS 2024 / friend's research on continual-learning
//! stability. "Churn" is the failure mode where the organism
//! self-modifies so frequently that successive updates undo each
//! other — the weight (or architecture) makes a step in one
//! direction this cycle and the opposite step next cycle, with no
//! net progress. The Polaris cycle-1 baseline showed self_mod
//! proposals firing every cycle for 127k cycles, which is exactly
//! the symptom: each individual proposal looked safe to its local
//! validator, but in aggregate the modifications produced no
//! cumulative learning signal.
//!
//! C-CHAIN is the rate-limiter. It maintains a rolling window of
//! recent self-modification applications and computes a churn
//! metric — apply events per cycle. When churn exceeds a threshold,
//! the damping factor drops below 1.0 and downstream call sites can
//! either:
//!
//!   - Skip the application entirely (probabilistic, weighted by
//!     1-damp), or
//!   - Reduce the learning rate / ATP cost of the application by
//!     the damp factor.
//!
//! Either way, the organism stops doing the same dance with itself
//! every cycle and accumulates change at a sustainable rate.
//!
//! Sprint #15 of the May 2026 mega-sprint.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Window over which we count apply events for churn estimation.
/// 1000 cycles ≈ ~1 minute on the production GPU path; large enough
/// to smooth random bursts, small enough to react inside a sleep
/// cycle.
pub const DEFAULT_WINDOW: usize = 1000;

/// Above this apply-rate (events/cycle), C-CHAIN starts damping.
/// 0.05 means more than 50 applies per 1000 cycles is "churning."
/// Calibrated against cycle-1-baseline observation that the proposer
/// fired ~every-other cycle (~0.5 rate) for sustained periods —
/// well above this threshold, so damping engages quickly.
pub const CHURN_THRESHOLD_RATE: f32 = 0.05;

/// At apply-rate ≥ this, damping saturates at 0 (skip everything).
/// Between THRESHOLD and SATURATE, damp factor falls linearly from
/// 1.0 to 0.0.
pub const CHURN_SATURATE_RATE: f32 = 0.50;

/// Sprint #20 — every field carries `#[serde(default)]` so partial
/// snapshots from older organism versions deserialise into a fresh
/// state rather than failing.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CChain {
    /// Cycle indices of recent apply events.
    #[serde(default)]
    pub recent_apply_cycles: VecDeque<usize>,
    /// Window size in cycles.
    #[serde(default = "default_c_chain_window")]
    pub window: usize,
    /// Lifetime apply count.
    #[serde(default)]
    pub total_applies: u64,
    /// Lifetime skipped count (applications damping refused).
    #[serde(default)]
    pub total_skipped: u64,
    /// Sprint #21 fix (Plan B4) — anti-livelock counter. When churn
    /// saturates (rate ≥ CHURN_SATURATE_RATE → damp = 0 → skip
    /// every attempt), the organism cannot exit a runaway state
    /// because every escape attempt is itself gated. This counter
    /// tracks consecutive skips; when it crosses
    /// FORCE_PASS_AFTER_N_SKIPS, should_skip force-passes one
    /// attempt to give the organism a chance to break out. Reset
    /// on every actual apply.
    #[serde(default)]
    pub consecutive_skips: usize,
}

fn default_c_chain_window() -> usize {
    DEFAULT_WINDOW
}

/// Sprint #21 — after this many consecutive skips, force one pass
/// through. 100 = ~10× the saturation threshold's natural ageing
/// time, so we don't undermine the rate-limiter under normal load
/// but give the organism an escape from runaway gating.
pub const FORCE_PASS_AFTER_N_SKIPS: usize = 100;

/// Sprint #23 fix (Round-3 Plan B3) — when force-pass fires, also
/// drain a fraction of recent_apply_cycles so the rate steps back
/// from saturation. Without this, the force-pass commits one apply
/// then the very next call sees rate still saturated → 1% leak per
/// 100 cycles, not a real escape.
pub const FORCE_PASS_DRAIN_FRACTION: f32 = 0.5;

impl Default for CChain {
    fn default() -> Self {
        Self {
            recent_apply_cycles: VecDeque::with_capacity(DEFAULT_WINDOW),
            window: DEFAULT_WINDOW,
            total_applies: 0,
            total_skipped: 0,
            consecutive_skips: 0,
        }
    }
}

impl CChain {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a successful self-mod application. Call AFTER the
    /// damping-aware should_skip / damp lookup, only on actually-
    /// applied changes.
    pub fn record_apply(&mut self, cycle: usize) {
        // Sprint #23 fix (Round-3 Plan B3) — if this apply was a
        // force-pass (consecutive_skips reached the threshold), drain
        // a fraction of recent_apply_cycles so the rate-limiter
        // actually steps back from saturation. Otherwise force-pass
        // produces 1% throughput / 99% gate forever.
        let was_force_pass = self.consecutive_skips >= FORCE_PASS_AFTER_N_SKIPS;
        self.recent_apply_cycles.push_back(cycle);
        self.prune(cycle);
        self.total_applies += 1;
        // Sprint #21 fix (Plan B4) — reset anti-livelock counter on
        // every successful apply.
        self.consecutive_skips = 0;
        if was_force_pass {
            let drain_count =
                (self.recent_apply_cycles.len() as f32 * FORCE_PASS_DRAIN_FRACTION) as usize;
            for _ in 0..drain_count {
                self.recent_apply_cycles.pop_front();
            }
        }
    }

    /// Drop entries older than window from the front.
    fn prune(&mut self, current_cycle: usize) {
        let cutoff = current_cycle.saturating_sub(self.window);
        while self
            .recent_apply_cycles
            .front()
            .map(|&c| c < cutoff)
            .unwrap_or(false)
        {
            self.recent_apply_cycles.pop_front();
        }
    }

    /// Apply events per cycle in the rolling window.
    pub fn churn_rate(&self, current_cycle: usize) -> f32 {
        let win = self.window.min(current_cycle.max(1)) as f32;
        if win <= 0.0 {
            return 0.0;
        }
        // Count entries already pruned to within window by record_apply,
        // but if the caller checks rate without recording first, also
        // honour the window here.
        let cutoff = current_cycle.saturating_sub(self.window);
        let count = self
            .recent_apply_cycles
            .iter()
            .filter(|&&c| c >= cutoff)
            .count();
        count as f32 / win
    }

    /// Damping factor in [0, 1]. 1.0 means no damping (apply at full
    /// strength); 0.0 means skip entirely. Linear ramp between
    /// CHURN_THRESHOLD_RATE and CHURN_SATURATE_RATE.
    pub fn damp_factor(&self, current_cycle: usize) -> f32 {
        let r = self.churn_rate(current_cycle);
        if r <= CHURN_THRESHOLD_RATE {
            return 1.0;
        }
        if r >= CHURN_SATURATE_RATE {
            return 0.0;
        }
        let span = CHURN_SATURATE_RATE - CHURN_THRESHOLD_RATE;
        let into_band = r - CHURN_THRESHOLD_RATE;
        (1.0 - into_band / span).clamp(0.0, 1.0)
    }

    /// Boolean gate: should this apply event be skipped?
    /// Deterministic — at damp factor 0.5, every other apply is
    /// skipped (alternating; we use cycle parity). This is
    /// deliberately deterministic rather than random because the
    /// organism's behaviour should be reproducible from snapshots.
    pub fn should_skip(&self, current_cycle: usize) -> bool {
        // Sprint #20 fix — guard cycle 0. Without this, `0 % anything`
        // is always 0, so even the very first apply attempt of a fresh
        // organism would be skipped if churn rate were already non-zero
        // (e.g., from a deserialised state). Cycle 0 is bootstrap;
        // never block the first attempt.
        if current_cycle == 0 {
            return false;
        }
        // Sprint #21 fix (Plan B4) — anti-livelock force-pass. When
        // we've skipped FORCE_PASS_AFTER_N_SKIPS in a row, let one
        // through. Without this, sustained churn ≥ saturate rate
        // produces damp = 0 → skip every attempt forever, and the
        // organism cannot exit the runaway state because every
        // escape attempt is itself gated.
        if self.consecutive_skips >= FORCE_PASS_AFTER_N_SKIPS {
            return false;
        }
        let damp = self.damp_factor(current_cycle);
        if damp >= 1.0 {
            return false;
        }
        if damp <= 0.0 {
            return true;
        }
        // Skip 1 out of every (1/(1-damp)) cycles. Use cycle modulo to
        // pick which: when damp = 0.5, skip every other cycle.
        let skip_period = (1.0 / (1.0 - damp)).max(2.0) as usize;
        // Skip when cycle is a multiple of period. Sprint #20 fix —
        // corrected comment: this gives a SKIP rate of 1/period, so
        // the apply-through rate is (1 - 1/period) ≈ damp. At damp =
        // 0.5, skip_period = 2 → skip every 2nd cycle → pass rate 0.5.
        current_cycle % skip_period == 0
    }

    /// Record a skip decision (caller called should_skip and
    /// honoured the result by not applying).
    pub fn record_skip(&mut self) {
        self.total_skipped += 1;
        // Sprint #21 fix (Plan B4) — increment anti-livelock counter.
        // When this exceeds FORCE_PASS_AFTER_N_SKIPS, the next
        // should_skip call returns false to force a pass-through.
        self.consecutive_skips = self.consecutive_skips.saturating_add(1);
    }

    /// Lifetime skip ratio for telemetry.
    pub fn skip_ratio(&self) -> f32 {
        let denom = self.total_applies + self.total_skipped;
        if denom == 0 {
            return 0.0;
        }
        self.total_skipped as f32 / denom as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_zero_when_empty() {
        let c = CChain::new();
        assert_eq!(c.churn_rate(0), 0.0);
        assert_eq!(c.churn_rate(100), 0.0);
    }

    #[test]
    fn rate_grows_with_applies() {
        let mut c = CChain::new();
        for i in 0..100 {
            c.record_apply(i);
        }
        // 100 applies in cycle 99 means rate = 100/99 → 100/100 after window = 100
        // But window is min(self.window, current_cycle.max(1)) so at cycle 99,
        // win = 99. count is up to 100. Rate ≈ 1.0+
        let r = c.churn_rate(99);
        assert!(r > 0.9);
    }

    #[test]
    fn damp_is_one_below_threshold() {
        let mut c = CChain::new();
        // Two applies in 1000 cycles is below 0.05 threshold (0.002)
        c.record_apply(0);
        c.record_apply(500);
        assert_eq!(c.damp_factor(1000), 1.0);
    }

    #[test]
    fn damp_zero_above_saturation() {
        let mut c = CChain::new();
        for i in 0..600 {
            c.record_apply(i);
        }
        // 600 applies in 600 cycles → rate 1.0 > saturate 0.5
        assert_eq!(c.damp_factor(599), 0.0);
    }

    #[test]
    fn should_skip_deterministic() {
        let mut c = CChain::new();
        for i in 0..200 {
            c.record_apply(i);
        }
        // High churn → damp << 1 → some skips
        let skips: usize = (200..220).filter(|&cyc| c.should_skip(cyc)).count();
        assert!(skips > 0);
    }

    #[test]
    fn force_pass_breaks_livelock() {
        // Sprint #21 regression test (Plan B4) — when consecutive
        // skips reach FORCE_PASS_AFTER_N_SKIPS, the next should_skip
        // returns false to give the organism an escape from runaway
        // gating. record_apply resets the counter.
        // Sprint #23 — force-pass also drains 50% of the rolling
        // window so the rate steps back from saturation, otherwise
        // we'd get 1% throughput / 99% gate forever.
        let mut c = CChain::new();
        // Saturate churn so damp_factor → 0 → every attempt is skipped.
        for i in 0..600 {
            c.record_apply(i);
        }
        assert_eq!(c.damp_factor(599), 0.0);
        let saturated_window_size = c.recent_apply_cycles.len();
        // Burn through FORCE_PASS_AFTER_N_SKIPS skips.
        for cycle in 600..(600 + FORCE_PASS_AFTER_N_SKIPS) {
            assert!(c.should_skip(cycle), "should still skip at iter {}", cycle);
            c.record_skip();
        }
        // Next attempt MUST force-pass.
        let force_cycle = 600 + FORCE_PASS_AFTER_N_SKIPS;
        assert!(
            !c.should_skip(force_cycle),
            "should force-pass after {} skips",
            FORCE_PASS_AFTER_N_SKIPS
        );
        // Caller honours that decision and records an apply.
        c.record_apply(force_cycle);
        // Counter resets, so back to normal damping.
        assert_eq!(c.consecutive_skips, 0);
        // Sprint #23 — window should have been drained by ~50%.
        assert!(
            c.recent_apply_cycles.len() <= saturated_window_size / 2 + 1,
            "force-pass should drain ~50% of window, was {} → {}",
            saturated_window_size,
            c.recent_apply_cycles.len()
        );
    }

    #[test]
    fn prune_drops_old_entries() {
        let mut c = CChain::new();
        for i in 0..100 {
            c.record_apply(i);
        }
        // Force a prune by recording at cycle far in future.
        c.record_apply(2000);
        // After this, only cycles >= 2000 - DEFAULT_WINDOW = 1000 should survive,
        // which means only cycle 2000 itself.
        assert_eq!(c.recent_apply_cycles.len(), 1);
        assert_eq!(*c.recent_apply_cycles.front().unwrap(), 2000);
    }
}
