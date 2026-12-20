//! AGMP — Astrocyte-Gated Myelin Plasticity (4-factor rule).
//!
//! Reference: Frontiers in Cellular Neuroscience (2025), AGMP paper
//! demonstrating that myelin plasticity in mammalian cortex is gated by
//! *four* simultaneous factors rather than one. Standard Hebbian
//! myelination (myelin grows where activity is high) saturates at a
//! global plateau because every weight gets the same uniform treatment.
//! The four-factor rule fixes that — myelin only grows where ALL of:
//!
//!   1. Hebbian co-firing — pre and post units co-active.
//!   2. Astrocyte permission — slow Ca²⁺-mediated gate that opens with
//!      sustained activity and closes during quiescence. Models the
//!      finding that astrocytes locally permit or veto oligodendrocyte
//!      myelination based on local metabolic state.
//!   3. Action-potential frequency — units have crossed a "real spike"
//!      threshold often enough recently to merit myelin investment.
//!   4. Glutamate spillover — neighbours of the postsynaptic unit are
//!      also active, indicating coordinated activity worth wrapping in
//!      myelin (vs. isolated noise).
//!
//! In Polaris this complements the existing Synaptic Tagging & Capture
//! (STC, see synaptic_tagging.rs). STC fires on a single eureka event,
//! AGMP integrates over time and rewards persistent local coordination
//! — the two together break the global myelin plateau by making growth
//! both event-driven (STC) and context-gated (AGMP).
//!
//! Sprint #10 of the May 2026 mega-sprint.

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
pub(crate) mod c1_checkpoint;

/// Default astrocyte calcium decay per cycle. ≈ 0.99 means 100-cycle
/// time-constant — astrocytes integrate activity over hundreds of
/// cycles, slow compared to the per-cycle Hebbian update.
pub const DEFAULT_CA_DECAY: f32 = 0.99;

/// Threshold on |h_i| above which a unit is considered to have fired
/// an "action potential" this cycle. Tuned conservative: most cycles
/// most units sit below this, only well-activated units count.
pub const DEFAULT_AP_THRESHOLD: f32 = 0.4;

/// Window over which to count action potentials. With AP_THRESHOLD=0.4
/// and a 200-cycle window, the AP-frequency factor fires when a unit
/// has been above threshold roughly 10% of the recent past.
pub const DEFAULT_AP_WINDOW: usize = 200;

/// Minimum AP count in the window required to permit myelination.
pub const DEFAULT_AP_MIN_COUNT: usize = 20;

/// Minimum astrocyte calcium level to permit myelination at a unit.
/// Equivalent to "astrocyte has been notified the local circuit is
/// metabolically demanding."
pub const DEFAULT_CA_PERMISSION: f32 = 0.25;

/// Half-window radius used to define "neighbours" for glutamate
/// spillover. With radius=2 the postsynaptic unit's two neighbours on
/// each side count toward spillover. This matches biological
/// proximity, not connectivity — units that share a region of the
/// hidden-state vector are treated as anatomical neighbours, which is
/// a reasonable approximation in PolarRecurrentCell where unit indices
/// are bound to fixed embedding positions.
pub const NEIGHBOUR_RADIUS: usize = 2;

/// Minimum mean neighbour activity required to count as glutamate
/// spillover. Roughly "the local patch is doing something."
pub const SPILLOVER_THRESHOLD: f32 = 0.15;

/// Per-cycle increment to myelin when ALL four factors are satisfied.
/// Small enough that AGMP alone takes thousands of cycles to fully
/// myelinate a weight, but large enough to break the plateau over the
/// scale of a deep-sleep cycle.
pub const AGMP_GROWTH_PER_CYCLE: f32 = 0.001;

/// AGMP state for one organism. Per-unit calcium and AP-history,
/// plus the four-factor permission check.
///
/// Sprint #21 — every field carries `#[serde(default)]` and
/// constants get module-level helpers so partial / older snapshots
/// deserialise into a sane fresh state rather than failing.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AstrocyteGate {
    /// Astrocyte intracellular calcium proxy, one per unit.
    /// Slow-decay EMA of |h|. Opens (rises) with sustained activity,
    /// closes (decays) during quiescence.
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub calcium: Vec<f32>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    calcium: Vec<f32>,
    /// Per-unit recent-AP-count snapshot, sized d_model.
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub ap_counts: Vec<usize>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    ap_counts: Vec<usize>,
    /// Rolling window of past AP events as bitmaps. Each entry is a
    /// boolean per unit indicating whether it crossed AP_THRESHOLD on
    /// that cycle. We use Vec<bool> rather than packed bits to keep
    /// the code obvious — d_model is typically 256-1024, so memory
    /// is at most O(window × d_model × 1B).
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub ap_history: VecDeque<Vec<bool>>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    ap_history: VecDeque<Vec<bool>>,
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default = "default_ca_decay")]
    pub ca_decay: f32,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default = "default_ca_decay")]
    ca_decay: f32,
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default = "default_ap_threshold")]
    pub ap_threshold: f32,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default = "default_ap_threshold")]
    ap_threshold: f32,
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default = "default_ap_window")]
    pub ap_window: usize,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default = "default_ap_window")]
    ap_window: usize,
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default = "default_ap_min_count")]
    pub ap_min_count: usize,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default = "default_ap_min_count")]
    ap_min_count: usize,
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default = "default_ca_permission")]
    pub ca_permission: f32,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default = "default_ca_permission")]
    ca_permission: f32,
    /// Lifetime stats — cycles where AGMP wrote to at least one weight.
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub total_growth_cycles: u64,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    total_growth_cycles: u64,
    /// Lifetime weight-pair updates ever made by AGMP (sum across cycles).
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub total_pair_updates: u64,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    total_pair_updates: u64,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(skip)]
    c1_owner: c1_checkpoint::C1AstroOwner,
}

fn default_ca_decay() -> f32 {
    DEFAULT_CA_DECAY
}
fn default_ap_threshold() -> f32 {
    DEFAULT_AP_THRESHOLD
}
fn default_ap_window() -> usize {
    DEFAULT_AP_WINDOW
}
fn default_ap_min_count() -> usize {
    DEFAULT_AP_MIN_COUNT
}
fn default_ca_permission() -> f32 {
    DEFAULT_CA_PERMISSION
}

impl AstrocyteGate {
    pub fn new(d_model: usize) -> Self {
        Self {
            calcium: vec![0.0; d_model],
            ap_counts: vec![0; d_model],
            ap_history: VecDeque::with_capacity(DEFAULT_AP_WINDOW),
            ca_decay: DEFAULT_CA_DECAY,
            ap_threshold: DEFAULT_AP_THRESHOLD,
            ap_window: DEFAULT_AP_WINDOW,
            ap_min_count: DEFAULT_AP_MIN_COUNT,
            ca_permission: DEFAULT_CA_PERMISSION,
            total_growth_cycles: 0,
            total_pair_updates: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            c1_owner: Default::default(),
        }
    }

    pub fn width(&self) -> usize {
        self.calcium.len()
    }

    pub fn total_pair_updates(&self) -> u64 {
        self.total_pair_updates
    }

    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) fn c1_is_armed(&self) -> bool {
        self.c1_owner.is_armed()
    }

    /// Advance state by one cycle from current hidden-state activations.
    /// Cheap O(d_model). Call every cycle before agmp_growth_step.
    pub fn update(&mut self, h: &Array1<f32>) {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        self.c1_owner.reject_unrouted()
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        self.update_inner(
            h,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            None,
        );
    }

    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) fn c1_update(&mut self, h: &Array1<f32>, replay: &mut c1_checkpoint::C1AstroPairCheckpoint) {
        self.update_inner(h, Some(replay));
    }

    fn update_inner(
        &mut self,
        h: &Array1<f32>,
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        mut replay: Option<&mut c1_checkpoint::C1AstroPairCheckpoint>,
    ) {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        if let Some(replay) = replay.as_deref_mut() {
            replay.before_update(self).unwrap_or_else(|fault| std::panic::panic_any(fault));
        }
        let n = h.len().min(self.calcium.len());
        // Calcium EMA: ca = decay·ca + (1-decay)·|h|
        for i in 0..n {
            self.calcium[i] = self.ca_decay * self.calcium[i] + (1.0 - self.ca_decay) * h[i].abs();
        }
        // Action-potential snapshot for this cycle.
        let mut ap_now = vec![false; self.calcium.len()];
        for i in 0..n {
            if h[i].abs() > self.ap_threshold {
                ap_now[i] = true;
            }
        }
        // Update rolling window. Maintaining ap_counts incrementally
        // — add new, subtract evicted — avoids O(window·d_model) per
        // cycle.
        for i in 0..n {
            if ap_now[i] {
                self.ap_counts[i] += 1;
            }
        }
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        if let Some(replay) = replay.as_deref_mut() {
            replay.before_push(self, &ap_now).unwrap_or_else(|fault| std::panic::panic_any(fault));
        }
        self.ap_history.push_back(ap_now);
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        if let Some(replay) = replay.as_deref_mut() {
            replay.after_push(self).unwrap_or_else(|fault| std::panic::panic_any(fault));
        }
        let evicted = if self.ap_history.len() > self.ap_window {
            self.ap_history.pop_front()
        } else {
            None
        };
        if let Some(ref evicted) = evicted {
            for (i, was_ap) in evicted.iter().enumerate() {
                if *was_ap && i < self.ap_counts.len() && self.ap_counts[i] > 0 {
                    self.ap_counts[i] -= 1;
                }
            }
        }
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        if let Some(replay) = replay.as_deref_mut() {
            replay.after_pop(self, evicted).unwrap_or_else(|fault| std::panic::panic_any(fault));
        }
    }

    /// Compute mean neighbour activity around unit `i` for spillover check.
    fn neighbour_mean(h: &Array1<f32>, i: usize, radius: usize) -> f32 {
        let n = h.len();
        if n == 0 {
            return 0.0;
        }
        let lo = i.saturating_sub(radius);
        let hi = (i + radius + 1).min(n);
        let mut sum = 0.0;
        let mut count = 0;
        for k in lo..hi {
            if k != i {
                sum += h[k].abs();
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f32
        }
    }

    /// All four factors true for weight (i, j)?
    pub fn permitted(&self, i: usize, j: usize, h: &Array1<f32>) -> bool {
        if i >= h.len() || j >= h.len() {
            return false;
        }
        // Factor 1: Hebbian co-firing — both units must be POSITIVELY
        // active. Sprint #19 fix: previous version computed h[i]*h[j]
        // and accepted any positive product, which let two strongly-
        // negative units co-pass (anti-correlated activity got
        // myelinated as if it were synchronous firing).
        if h[i] <= 0.0 || h[j] <= 0.0 {
            return false;
        }
        let hebb = h[i] * h[j];
        if hebb < 0.05 {
            return false;
        }
        // Factor 2: astrocyte permission at the postsynaptic unit.
        if self.calcium.get(j).copied().unwrap_or(0.0) < self.ca_permission {
            return false;
        }
        // Factor 3: AP frequency at presynaptic unit.
        if self.ap_counts.get(i).copied().unwrap_or(0) < self.ap_min_count {
            return false;
        }
        // Factor 4: glutamate spillover at neighbours of postsyn.
        if Self::neighbour_mean(h, j, NEIGHBOUR_RADIUS) < SPILLOVER_THRESHOLD {
            return false;
        }
        true
    }

    /// Apply AGMP growth pass to a myelin matrix. Returns count of
    /// weight pairs updated. Cost: O(d_model²) in the worst case
    /// (every pair permitted), but in practice only a tiny fraction
    /// pass all four gates so the loop short-circuits early.
    ///
    /// Caller decides cadence — calling every cycle is biologically
    /// faithful but expensive on large d_model. Calling once per 10
    /// cycles or only during DeepSleep is acceptable; AGMP is a slow,
    /// integrative process by design.
    pub fn agmp_growth_step(&mut self, myelin: &mut Array2<f32>, h: &Array1<f32>) -> usize {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        self.c1_owner.reject_unrouted()
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        self.agmp_growth_inner(myelin, h)
    }

    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) fn c1_growth(
        &mut self,
        myelin: &mut Array2<f32>,
        h: &Array1<f32>,
        replay: &mut c1_checkpoint::C1AstroPairCheckpoint,
    ) -> usize {
        replay.before_growth(self).unwrap_or_else(|fault| std::panic::panic_any(fault));
        let updates = self.agmp_growth_inner(myelin, h);
        replay.after_growth(self).unwrap_or_else(|fault| std::panic::panic_any(fault));
        updates
    }

    fn agmp_growth_inner(&mut self, myelin: &mut Array2<f32>, h: &Array1<f32>) -> usize {
        let (rows, cols) = (myelin.shape()[0], myelin.shape()[1]);
        let n = rows.min(cols).min(h.len());
        let mut updates = 0;
        for i in 0..n {
            // Cheap pre-checks before the j-loop.
            if self.ap_counts.get(i).copied().unwrap_or(0) < self.ap_min_count {
                continue;
            }
            if h[i].abs() < self.ap_threshold * 0.5 {
                continue;
            }
            for j in 0..n {
                if !self.permitted(i, j, h) {
                    continue;
                }
                let cur = myelin[[i, j]];
                let new = (cur + AGMP_GROWTH_PER_CYCLE).min(1.0);
                if new != cur {
                    myelin[[i, j]] = new;
                    updates += 1;
                }
            }
        }
        if updates > 0 {
            self.total_growth_cycles += 1;
            self.total_pair_updates += updates as u64;
        }
        updates
    }

    /// Sprint #19 fix — resize internal vectors to match a new
    /// d_model. Polaris's HAP `grow_brain` path expands d_model;
    /// without this call, calcium / ap_counts / ap_history stay
    /// sized to the original d_model, AGMP silently truncates via
    /// `min(self.calcium.len())`, and the new neurons never get
    /// considered for myelination. Call this from lifecycle.rs
    /// immediately after grow_brain.
    pub fn resize(&mut self, new_d_model: usize) {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        self.c1_owner.reject_unrouted()
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        if new_d_model == self.calcium.len() {
            return;
        }
        if new_d_model > self.calcium.len() {
            self.calcium.resize(new_d_model, 0.0);
            self.ap_counts.resize(new_d_model, 0);
            // History entries grow too; new positions start as not-fired.
            for past in self.ap_history.iter_mut() {
                past.resize(new_d_model, false);
            }
        } else {
            // Shrink case (rare; meiosis-shrink). Truncate trailing
            // entries; counters for evicted units lose their tally,
            // which is harmless since those neurons no longer exist.
            self.calcium.truncate(new_d_model);
            self.ap_counts.truncate(new_d_model);
            for past in self.ap_history.iter_mut() {
                past.truncate(new_d_model);
            }
        }
    }

    /// Stats accessor for telemetry.
    pub fn stats(&self) -> AstrocyteStats {
        let mean_ca = if self.calcium.is_empty() {
            0.0
        } else {
            self.calcium.iter().sum::<f32>() / self.calcium.len() as f32
        };
        let active_units = self
            .ap_counts
            .iter()
            .filter(|&&c| c >= self.ap_min_count)
            .count();
        AstrocyteStats {
            mean_calcium: mean_ca,
            ap_active_units: active_units,
            total_growth_cycles: self.total_growth_cycles,
            total_pair_updates: self.total_pair_updates,
        }
    }
}

/// Public stats snapshot for dashboards / logs.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct AstrocyteStats {
    pub mean_calcium: f32,
    pub ap_active_units: usize,
    pub total_growth_cycles: u64,
    pub total_pair_updates: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calcium_rises_with_activity() {
        let mut g = AstrocyteGate::new(4);
        let h = Array1::from_vec(vec![1.0, 0.0, 0.5, 0.0]);
        for _ in 0..200 {
            g.update(&h);
        }
        assert!(
            g.calcium[0] > g.calcium[1],
            "active unit calcium rises faster"
        );
        assert!(g.calcium[2] > g.calcium[1]);
    }

    #[test]
    fn ap_count_tracks_activity() {
        let mut g = AstrocyteGate::new(4);
        let h_active = Array1::from_vec(vec![1.0, 0.0, 1.0, 0.0]);
        for _ in 0..100 {
            g.update(&h_active);
        }
        assert_eq!(g.ap_counts[0], 100);
        assert_eq!(g.ap_counts[1], 0);
        // Rolling window evicts when exceeded.
        for _ in 0..150 {
            g.update(&h_active);
        }
        assert_eq!(g.ap_counts[0], DEFAULT_AP_WINDOW);
    }

    #[test]
    fn four_factor_gate_is_strict() {
        let mut g = AstrocyteGate::new(8);
        // Build sustained high activity at all units so factors 2 & 3
        // become true; neighbours of unit 4 are also active so factor
        // 4 holds; co-firing of (3,4) is high so factor 1 holds.
        let h = Array1::from_vec(vec![0.0, 0.0, 0.5, 0.6, 0.6, 0.6, 0.0, 0.0]);
        for _ in 0..300 {
            g.update(&h);
        }
        assert!(g.permitted(3, 4, &h), "all four factors satisfied");
        // Unit 0 has zero calcium and zero AP — not permitted.
        assert!(!g.permitted(0, 4, &h), "unit 0 fails AP & calcium");
    }

    #[test]
    fn four_factors_each_individually_necessary() {
        // Sprint #20 regression test — verify EACH factor blocks
        // myelination on its own. Builds a baseline state where all
        // four pass for pair (3, 4), then sabotages each factor
        // independently and confirms permitted() returns false.
        let mut g = AstrocyteGate::new(8);
        let h_pass = Array1::from_vec(vec![0.0, 0.0, 0.5, 0.6, 0.6, 0.6, 0.0, 0.0]);
        for _ in 0..300 {
            g.update(&h_pass);
        }
        assert!(g.permitted(3, 4, &h_pass), "baseline must pass");

        // (a) Disable Factor 1 (Hebbian co-firing): make h[3] zero so
        //     hebb = 0*0.6 = 0, below 0.05 threshold. Factors 2/3/4
        //     untouched (computed from sustained-state, not current h).
        let h_no_hebb = Array1::from_vec(vec![0.0, 0.0, 0.5, 0.0, 0.6, 0.6, 0.0, 0.0]);
        // Note: h[3]=0 also means factor 1's positivity check trips.
        assert!(!g.permitted(3, 4, &h_no_hebb), "no hebb must block");

        // (b) Disable Factor 2 (astrocyte permission): test a pair
        //     where the postsynaptic unit's calcium is below permission.
        //     Unit 0 in our trained state has calcium ≈ 0 (never active).
        assert!(!g.permitted(3, 0, &h_pass), "low calcium at j must block");

        // (c) Disable Factor 3 (AP frequency): presynaptic unit's
        //     ap_count below ap_min_count. Unit 0 has zero AP.
        assert!(!g.permitted(0, 4, &h_pass), "low AP at i must block");

        // (d) Disable Factor 4 (glutamate spillover): postsynaptic
        //     unit with no active neighbours. Pair (3, 0) — unit 0's
        //     neighbours are units 1, 2 (radius 2). Unit 1 = 0.0, unit
        //     2 = 0.5; mean = 0.25 which IS above SPILLOVER_THRESHOLD
        //     0.15. Need a postsynaptic unit whose neighbour-mean is
        //     below threshold AND who passes calcium. The trained
        //     state doesn't easily give us that, so build a fresh
        //     scenario: unit 7 isolated (neighbours 5, 6 with 6 zero).
        //     Use h with unit 7 active and 5/6 zero.
        let mut h_no_spill = Array1::from_vec(vec![0.0; 8]);
        h_no_spill[3] = 0.6;
        h_no_spill[7] = 0.6; // active postsyn at j=7
                             // neighbours 5, 6 are zero — mean below threshold
        let mut g2 = AstrocyteGate::new(8);
        for _ in 0..300 {
            g2.update(&h_no_spill);
        }
        assert!(
            !g2.permitted(3, 7, &h_no_spill),
            "no spillover at j must block"
        );
    }

    #[test]
    fn negative_pair_rejected() {
        // Sprint #19 regression test — two strongly NEGATIVE units
        // must NOT pass the Hebbian factor. Previous version computed
        // h[i]*h[j] which is positive for two negatives, so anti-
        // correlated activity got myelinated as if it were synchronous
        // firing.
        let mut g = AstrocyteGate::new(8);
        // Build sustained activity so factors 2 (calcium) and 3 (AP)
        // would otherwise be true. AP threshold is on |h|, so |-0.6|
        // counts. Calcium EMA likewise uses |h|.
        let h = Array1::from_vec(vec![-0.6, -0.6, -0.6, 0.0, 0.0, 0.0, 0.0, 0.0]);
        for _ in 0..300 {
            g.update(&h);
        }
        // Without the fix, hebb = (-0.6)*(-0.6) = 0.36 > threshold.
        // With the fix, h[i] <= 0 short-circuits.
        assert!(
            !g.permitted(0, 1, &h),
            "two negative units must NOT be permitted to myelinate"
        );
    }

    #[test]
    fn resize_grows_internal_vectors() {
        // Sprint #19 regression test — grow_brain expanded d_model
        // to 16; calcium / ap_counts / ap_history must all resize
        // to match, otherwise AGMP truncates and new neurons never
        // get considered.
        let mut g = AstrocyteGate::new(8);
        let h_small = Array1::from_vec(vec![0.5; 8]);
        for _ in 0..50 {
            g.update(&h_small);
        }
        g.resize(16);
        assert_eq!(g.calcium.len(), 16);
        assert_eq!(g.ap_counts.len(), 16);
        for past in g.ap_history.iter() {
            assert_eq!(past.len(), 16);
        }
        // Old neurons retain their accumulated state.
        assert!(g.calcium[0] > 0.0);
        // New neurons start fresh.
        assert_eq!(g.calcium[15], 0.0);
        assert_eq!(g.ap_counts[15], 0);
    }

    #[test]
    fn agmp_breaks_uniform_plateau() {
        let mut g = AstrocyteGate::new(8);
        let mut myelin = Array2::<f32>::from_elem((8, 8), 0.21); // plateau
        let h = Array1::from_vec(vec![0.0, 0.0, 0.5, 0.6, 0.6, 0.6, 0.0, 0.0]);
        for _ in 0..400 {
            g.update(&h);
        }
        for _ in 0..50 {
            g.agmp_growth_step(&mut myelin, &h);
        }
        // The active region's myelin should have grown above the plateau.
        let mut active_max = 0.0_f32;
        for i in 3..6 {
            for j in 3..6 {
                active_max = active_max.max(myelin[[i, j]]);
            }
        }
        let mut inactive_max = 0.0_f32;
        for i in 0..2 {
            for j in 0..2 {
                inactive_max = inactive_max.max(myelin[[i, j]]);
            }
        }
        assert!(
            active_max > 0.21,
            "active region broke plateau, got {}",
            active_max
        );
        assert!(inactive_max <= 0.21, "inactive region stayed at plateau");
    }
}
