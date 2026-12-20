//! Bumpless Transfer — C¹-continuous state transitions across self-modification.
//!
//! Reference: §3.3 of the Epistemic Bifurcation thesis ("Bumpless Transfer
//! across Tactical/Safety arbitration switches"). Same control-theoretic
//! pattern that anti-windup PID hand-overs use.
//!
//! Sprint #22 doc clarification (Plan C3) — what bumpless ACTUALLY
//! smooths in current Polaris: the FORWARD-PASS trajectory after a
//! self-mod, not the cell.h itself. Today's Modification variants
//! mutate weights / learning_rate / gate_bias / dir_mix / myelin
//! scale; none of them mutate cell.h directly. So the "pre-mod
//! snapshot" is technically the current cell.h, and bumpless smooths
//! the divergence between (a) what forward(input) WOULD have produced
//! under the old weights and (b) what it produces under the new
//! weights. The C¹-continuity claim still holds for downstream
//! consumers that observe h_new — it just isn't a step impulse on
//! cell.h. If a future Modification variant DOES mutate cell.h
//! directly, bumpless will additionally smooth that step, which is
//! the original §3.3 use case.
//!
//! When the organism mutates itself (self_mod.apply, primitive injection,
//! sandbox-confirmed hypothesis), the post-modification forward pass can
//! produce h_new that jumps discontinuously from the pre-modification
//! trajectory. Downstream consumers (eval, criticality, hippocampus,
//! conscience) then see a step impulse — looks like trauma, registers as
//! pain, raises cortisol, and pollutes the rolling-window calibrators
//! (eureka, drift, anomaly) with an artificial outlier.
//!
//! Bumpless transfer prevents that. Save a snapshot of h immediately
//! BEFORE the mutation. For the next `window_cycles` cycles AFTER apply,
//! blend:
//!
//!     h_blended(k) = α(k) * h_new(k) + (1 - α(k)) * h_pre
//!
//! where α(k) = σ(steepness * (k - midpoint)) is a sigmoid so that:
//!   - α(0) ≈ 0       → output is the pre-mod snapshot
//!   - α(window) ≈ 1  → output is fully the post-mod forward
//!   - dα/dk smooth   → C¹ continuity through the transition
//!
//! After the window, the transfer disengages and h_new passes through
//! unmodified. The pre-mod snapshot is dropped.

use ndarray::Array1;
use serde::{Deserialize, Serialize};

/// Default transition window — number of cycles to spread the blend over.
/// 32 matches the GPU fused_multi_cycle batch size, so a self-mod fires at
/// most one batch boundary's worth of blending overhead on the GPU path.
pub const DEFAULT_WINDOW_CYCLES: usize = 32;

/// Default sigmoid steepness, tuned so α(k=0)≈0.018 and α(k=window)≈0.982
/// for window=32 — i.e., the blend is essentially complete by the end of
/// the window without a hard step.
pub const DEFAULT_STEEPNESS: f32 = 0.25;

/// Sprint #23 (Round-3 Bug-hunt #12) — hard cap on extended window.
/// Without this, sustained mod pressure (every cycle) would let
/// extension grow window_cycles linearly with elapsed time, locking
/// the pre-snapshot in forever. C-CHAIN should prevent that scenario
/// in normal operation, but defense-in-depth.
pub const MAX_WINDOW_CYCLES: usize = 256;

/// One bumpless-transfer record. Engaged after self-modification, dies
/// after `window_cycles` post-mod cycles elapse.
///
/// Sprint #20 — every field carries `#[serde(default)]` so partial
/// snapshots from older organism versions deserialise into a sane
/// inactive state rather than failing.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct BumplessTransfer {
    /// Snapshot of self.cell.h taken BEFORE the self-mod was applied.
    /// None means inactive.
    #[serde(default)]
    pub pre_snapshot: Option<Vec<f32>>,
    /// Cycle at which the mod was applied.
    #[serde(default)]
    pub start_cycle: usize,
    /// How many cycles to spread the blend over.
    #[serde(default = "default_window_cycles")]
    pub window_cycles: usize,
    /// Sigmoid midpoint (== window_cycles / 2).
    #[serde(default = "default_midpoint")]
    pub midpoint: f32,
    /// Sigmoid steepness.
    #[serde(default = "default_steepness")]
    pub steepness: f32,
    /// Why the transfer was engaged — for telemetry.
    #[serde(default)]
    pub reason: String,
    /// Total transfers ever engaged (for stats).
    #[serde(default)]
    pub total_engaged: u64,
    /// Total cycles spent blending (for stats).
    #[serde(default)]
    pub total_blend_cycles: u64,
}

fn default_window_cycles() -> usize {
    DEFAULT_WINDOW_CYCLES
}
fn default_midpoint() -> f32 {
    (DEFAULT_WINDOW_CYCLES as f32) / 2.0
}
fn default_steepness() -> f32 {
    DEFAULT_STEEPNESS
}

impl BumplessTransfer {
    pub fn new() -> Self {
        Self {
            pre_snapshot: None,
            start_cycle: 0,
            window_cycles: DEFAULT_WINDOW_CYCLES,
            midpoint: (DEFAULT_WINDOW_CYCLES as f32) / 2.0,
            steepness: DEFAULT_STEEPNESS,
            reason: String::new(),
            total_engaged: 0,
            total_blend_cycles: 0,
        }
    }

    /// Engage a transfer. Call this BEFORE applying the self-modification,
    /// passing the current h. Idempotent — if a transfer is already active,
    /// the existing snapshot is preserved AND the original start_cycle is
    /// preserved; the window is extended so that the new mod's transient
    /// gets absorbed into the same blend.
    ///
    /// Sprint #19 fix: previous version restarted start_cycle to the
    /// current cycle while keeping the original snapshot — that drove
    /// blend(k=0) toward a stale state, which is exactly the
    /// discontinuity bumpless is designed to suppress. Now we keep
    /// snapshot AND start_cycle and grow window_cycles by the
    /// remaining-time-needed for the new transition.
    pub fn engage(&mut self, h_pre: &Array1<f32>, cycle: usize, reason: impl Into<String>) {
        if self.pre_snapshot.is_some() {
            // Compound-mod case. Extend window-end so smoothing
            // continues DEFAULT_WINDOW_CYCLES past THIS cycle, but
            // KEEP midpoint unchanged so α stays continuous through
            // the extension.
            //
            // Sprint #21 fix (Bug-hunt #1) — Sprint #19 set
            // midpoint = window_cycles/2 here, which for elapsed=8
            // and window=40 set midpoint=20. At cycle 107 (k=7,
            // midpoint=16) α≈0.095; at cycle 108 (k=8,
            // midpoint=20) α dropped to 0.047. The visible blend
            // coefficient JUMPED DOWN at the extension boundary —
            // exactly the discontinuity bumpless is meant to
            // suppress. Keeping the original midpoint makes α
            // continuous: at k=8 with midpoint=16, α≈0.119, a
            // smooth rise from 0.095. The new mod's effect is
            // absorbed into the same sigmoid tail.
            let elapsed = cycle.saturating_sub(self.start_cycle);
            // Sprint #23 fix (Round-3 Bug-hunt #12) — cap window to
            // MAX_WINDOW_CYCLES so unbounded mod pressure cannot lock
            // the pre-snapshot in forever. C-CHAIN normally prevents
            // this regime, but belt-and-braces.
            self.window_cycles = (elapsed + DEFAULT_WINDOW_CYCLES).min(MAX_WINDOW_CYCLES);
            // midpoint deliberately NOT updated.
            self.reason = format!("{} (extended)", reason.into());
            return;
        }
        self.pre_snapshot = Some(h_pre.iter().copied().collect());
        self.start_cycle = cycle;
        self.window_cycles = DEFAULT_WINDOW_CYCLES;
        self.midpoint = (DEFAULT_WINDOW_CYCLES as f32) / 2.0;
        self.reason = reason.into();
        self.total_engaged += 1;
    }

    /// Is a transfer currently engaged for this cycle?
    pub fn is_active(&self, cycle: usize) -> bool {
        if self.pre_snapshot.is_none() {
            return false;
        }
        cycle.saturating_sub(self.start_cycle) < self.window_cycles
    }

    /// Sigmoid blend coefficient for cycle k cycles past start.
    /// α=0 → fully pre-snapshot, α=1 → fully post-mod.
    pub fn alpha(&self, cycle: usize) -> f32 {
        let k = cycle.saturating_sub(self.start_cycle) as f32;
        let z = self.steepness * (k - self.midpoint);
        1.0 / (1.0 + (-z).exp())
    }

    /// Blend h_new with the pre-mod snapshot. If transfer is inactive
    /// or the snapshot length differs (d_model changed during mod —
    /// transfer is pointless), returns h_new unchanged.
    pub fn blend(&mut self, h_new: &mut Array1<f32>, cycle: usize) -> bool {
        if !self.is_active(cycle) {
            // Window expired — drop snapshot to free memory.
            if cycle.saturating_sub(self.start_cycle) >= self.window_cycles {
                self.pre_snapshot = None;
            }
            return false;
        }
        let snap_len = match &self.pre_snapshot {
            Some(s) => s.len(),
            None => return false,
        };
        if snap_len != h_new.len() {
            // Architecture changed mid-transfer (e.g. d_model expanded).
            // Pre-snapshot is no longer dimensionally compatible — abort
            // the transfer rather than crash. The discontinuity passes
            // through; downstream consumers see the step.
            self.pre_snapshot = None;
            return false;
        }
        let alpha = self.alpha(cycle);
        let one_minus = 1.0 - alpha;
        let snap = self.pre_snapshot.as_ref().unwrap();
        for (i, x) in h_new.iter_mut().enumerate() {
            *x = alpha * (*x) + one_minus * snap[i];
        }
        self.total_blend_cycles += 1;
        true
    }

    /// Force-disengage the transfer (e.g. on apoptosis / Curie breach,
    /// where preserving the pre-mod state would be actively harmful).
    pub fn disengage(&mut self) {
        self.pre_snapshot = None;
    }

    /// Stats accessor for telemetry.
    pub fn stats(&self) -> (u64, u64) {
        (self.total_engaged, self.total_blend_cycles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_is_monotonic() {
        let bt = BumplessTransfer::new();
        let mut prev = 0.0;
        for k in 0..bt.window_cycles {
            let a = bt.alpha(k);
            assert!(
                a >= prev,
                "alpha must be monotonic, k={}, prev={}, a={}",
                k,
                prev,
                a
            );
            prev = a;
        }
    }

    #[test]
    fn alpha_endpoints() {
        let bt = BumplessTransfer::new();
        assert!(bt.alpha(0) < 0.05, "alpha at start should be near 0");
        assert!(
            bt.alpha(bt.window_cycles) > 0.95,
            "alpha at end should be near 1"
        );
    }

    #[test]
    fn blend_is_smooth() {
        let mut bt = BumplessTransfer::new();
        let h_pre = Array1::from_vec(vec![1.0, 1.0, 1.0]);
        bt.engage(&h_pre, 100, "test");

        // At k=0 (cycle 100), output should be ~h_pre.
        let mut h0 = Array1::from_vec(vec![5.0, 5.0, 5.0]);
        bt.blend(&mut h0, 100);
        assert!(
            (h0[0] - 1.0).abs() < 0.5,
            "near start should be near pre-snapshot, got {}",
            h0[0]
        );

        // At k=window/2, output should be exactly halfway.
        let mut h_mid = Array1::from_vec(vec![5.0, 5.0, 5.0]);
        bt.blend(&mut h_mid, 100 + bt.window_cycles / 2);
        assert!(
            (h_mid[0] - 3.0).abs() < 0.3,
            "midpoint should be ~3.0, got {}",
            h_mid[0]
        );

        // After window, no more blending.
        assert!(!bt.is_active(100 + bt.window_cycles + 1));
    }

    #[test]
    fn dimension_mismatch_aborts() {
        let mut bt = BumplessTransfer::new();
        bt.engage(&Array1::from_vec(vec![1.0; 4]), 0, "test");
        let mut h_new = Array1::from_vec(vec![5.0; 8]); // d_model expanded
        let blended = bt.blend(&mut h_new, 1);
        assert!(!blended);
        assert!(bt.pre_snapshot.is_none());
    }

    #[test]
    fn alpha_continuous_through_extension() {
        // Sprint #21 regression test — Sprint #19's extension fix
        // accidentally introduced an α-discontinuity by recentering
        // the midpoint. Sprint #21 keeps midpoint unchanged on
        // extension so the blend coefficient remains monotonic
        // through the boundary.
        let mut bt = BumplessTransfer::new();
        let h_pre = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        bt.engage(&h_pre, 100, "first");
        let alpha_just_before = bt.alpha(107);
        // Second mod fires at cycle 108.
        bt.engage(&Array1::from_vec(vec![10.0, 20.0, 30.0]), 108, "second");
        let alpha_just_after = bt.alpha(108);
        assert!(
            alpha_just_after >= alpha_just_before,
            "α must not jump down at extension: 107={:.4}, 108={:.4}",
            alpha_just_before,
            alpha_just_after
        );
        // Far past the extension, α should approach 1.
        let alpha_late = bt.alpha(135);
        assert!(
            alpha_late > 0.95,
            "late-extension α should be near 1, got {:.4}",
            alpha_late
        );
    }

    #[test]
    fn extension_preserves_snapshot_and_start() {
        // Sprint #19 regression test — second engage during an active
        // window must NOT restart the blend (which would drive h_new
        // back toward the stale snapshot, defeating the C¹ goal).
        // Snapshot stays as h_pre_first; start_cycle stays at the
        // first mod's cycle; window_cycles extends so we still get
        // DEFAULT_WINDOW_CYCLES of smoothing past the second mod.
        let mut bt = BumplessTransfer::new();
        let h_pre_first = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let h_pre_second = Array1::from_vec(vec![10.0, 20.0, 30.0]);
        bt.engage(&h_pre_first, 100, "first");
        let snapshot_after_first = bt.pre_snapshot.clone();
        let start_after_first = bt.start_cycle;
        // 8 cycles later, second mod fires.
        bt.engage(&h_pre_second, 108, "second");
        // Snapshot must NOT have been overwritten with h_pre_second.
        assert_eq!(bt.pre_snapshot, snapshot_after_first);
        // start_cycle must NOT have been bumped.
        assert_eq!(bt.start_cycle, start_after_first);
        // Window must extend so the blend still has at least 32 more
        // cycles past cycle 108 — i.e., window_cycles >= 8 + 32 = 40.
        assert!(
            bt.window_cycles >= 40,
            "window should extend past second mod, got {}",
            bt.window_cycles
        );
        // Blend at cycle 108 + 31 (last cycle inside [start, start+window))
        // should still be active. is_active uses strict <, so 100+39 = 139
        // is the last active cycle when window=40.
        assert!(bt.is_active(139));
        assert!(!bt.is_active(140), "exactly window-end should be inactive");
    }
}
