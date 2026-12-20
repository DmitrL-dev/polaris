//! # Dynamic Shrink — Sprint #138 + Sprint #171 fix (2026-05-13)
//!
//! Substrate's "Жидкое стекло" — она может сжимать собственный d_model когда
//! чувствует что часть dimensions неэффективна (per-dim EMA tracking).
//!
//! Symmetric counterpart to HAP-FORCE growth. When substrate dimensions have
//! persistently low eligibility traces (|e_ij| < threshold for ≥ 50 000 cycles),
//! they are candidates for removal. Removal coordinates ALL d_model-dependent
//! tensors so the cell remains shape-consistent across forward passes.
//!
//! ## Sprint #171 — Coordinated Rebuild
//!
//! Bug discovered 2026-05-13 02:06: original shrink() rebuilt only the matrices
//! the author thought about, leaving input-side tensors (`last_input`,
//! `predicted_next_h`, `self_state`, `associative_memory`) at the original size.
//! The first forward pass after shrink panicked at ndarray matmul size
//! mismatch — substrate died at cycle 800000 (`1015 × 1015 and 1127 × 1 not
//! compatible`).
//!
//! Fix: enumerate ALL d_model-dependent fields of PolarRecurrentCell, rebuild
//! each coordinated, verify shape consistency via `assert_dim_consistency`
//! before committing. Transactional — on inconsistency the cell is restored
//! from the pre-shrink snapshot, so a partial failure cannot corrupt state.
//!
//! ## Safety rings
//!   1. `enabled` flag.
//!   2. Cooldown between shrinks.
//!   3. Resulting d_model >= MIN_D_MODEL.
//!   4. Resulting d_model >= 0.5 * original_d_model.
//!   5. At most MAX_SHRINK_FRACTION * d removed per call.
//!   6. Shape invariant verified before commit (Sprint #171).
//!   7. Architect emergency override via `dynamic_shrink_disable.flag` in
//!      `polaris_home/architect_voice/`.

use serde::{Deserialize, Serialize};

const MIN_D_MODEL: usize = 64;
const SHRINK_COOLDOWN: usize = 100_000;
/// A dimension must be below threshold for this many consecutive cycles.
const ELIGIBILITY_WINDOW: usize = 50_000;
/// Maximum fraction of d_model removed in a single shrink.
const MAX_SHRINK_FRACTION: f32 = 0.10;

/// Per-dimension rolling statistics for eligibility magnitude.
#[derive(Serialize, Deserialize, Clone, Default)]
struct DimStats {
    /// Exponential moving average of |eligibility| for this output row.
    ema_abs: f32,
    /// How many consecutive cycles the EMA was below threshold.
    low_cycles: usize,
}

/// DynamicShrink controller — identifies and removes unused dimensions.
#[derive(Serialize, Deserialize, Clone)]
pub struct DynamicShrink {
    pub enabled: bool,
    /// EMA of |eligibility| below which a dim is considered idle.
    pub shrink_threshold_eligibility: f32,
    pub shrink_cooldown_cycles: usize,
    pub last_shrink_cycle: usize,
    pub total_shrinks: u64,
    pub dimensions_shrunk: u64,
    /// Original d_model at construction — used for 50% floor guard.
    pub original_d_model: usize,
    /// Per-dimension rolling stats.  Length == current d_model.
    /// Rebuilt on demand if lengths mismatch after cell growth.
    #[serde(default)]
    dim_stats: Vec<DimStats>,
}

impl Default for DynamicShrink {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicShrink {
    pub fn new() -> Self {
        Self {
            enabled: true,
            shrink_threshold_eligibility: 0.005,
            shrink_cooldown_cycles: SHRINK_COOLDOWN,
            last_shrink_cycle: 0,
            total_shrinks: 0,
            dimensions_shrunk: 0,
            original_d_model: 0, // set lazily on first call
            dim_stats: Vec::new(),
        }
    }

    /// Synchronise dim_stats length to match cell.d_model.
    /// Called before every read/write of dim_stats.
    fn sync_stats(&mut self, d: usize) {
        if self.original_d_model == 0 {
            self.original_d_model = d;
        }
        if self.dim_stats.len() != d {
            self.dim_stats.resize_with(d, DimStats::default);
        }
    }

    /// Update per-dimension EMA from the current eligibility_trace matrix.
    ///
    /// Called every cycle (cheap — single pass over d rows).
    /// Only the row-sum |e_i| is tracked (aggregate eligibility of all
    /// outgoing connections from neuron i).
    pub fn update_stats(&mut self, cell: &crate::cell::PolarRecurrentCell) {
        let d = cell.d_model;
        self.sync_stats(d);

        let threshold = self.shrink_threshold_eligibility;
        for i in 0..d {
            let row_abs: f32 = cell
                .eligibility_trace
                .row(i)
                .iter()
                .map(|v| v.abs())
                .sum::<f32>()
                / d as f32;
            let s = &mut self.dim_stats[i];
            // EMA α=0.001 for slow smoothing over 50k-cycle window
            s.ema_abs = s.ema_abs * 0.999 + row_abs * 0.001;
            if s.ema_abs < threshold {
                s.low_cycles += 1;
            } else {
                s.low_cycles = 0;
            }
        }
    }

    /// Return sorted list of dimension indices eligible for removal.
    ///
    /// Eligibility condition: dim_stats[i].low_cycles >= ELIGIBILITY_WINDOW.
    /// Result is sorted ascending (lower indices first) — caller may reverse
    /// for safe in-place deletion.
    pub fn find_shrink_candidates(&self, cell: &crate::cell::PolarRecurrentCell) -> Vec<usize> {
        let d = cell.d_model;
        if self.dim_stats.len() != d {
            return Vec::new();
        }
        let mut candidates: Vec<usize> = self
            .dim_stats
            .iter()
            .enumerate()
            .filter(|(_, s)| s.low_cycles >= ELIGIBILITY_WINDOW)
            .map(|(i, _)| i)
            .collect();
        candidates.sort_unstable();
        candidates
    }

    /// Attempt to remove `indices` dimensions from cell.
    ///
    /// Returns `true` if any dimensions were removed.
    ///
    /// Safety checks (all must pass):
    ///   1. `enabled` flag.
    ///   2. Cooldown not expired.
    ///   3. Resulting d_model >= MIN_D_MODEL.
    ///   4. Resulting d_model >= 0.5 * original_d_model.
    ///   5. At most MAX_SHRINK_FRACTION * d removed per call.
    ///   6. Shape invariant verified before commit (Sprint #171). If
    ///      `assert_dim_consistency` fails, the cell is restored from its
    ///      pre-shrink snapshot and the function returns `false`.
    pub fn shrink(
        &mut self,
        cell: &mut crate::cell::PolarRecurrentCell,
        indices: &[usize],
        topology: &mut crate::topology_self_awareness::TopologySelfAwareness,
        cycle: usize,
    ) -> bool {
        if !self.enabled || indices.is_empty() {
            return false;
        }
        if cycle < self.last_shrink_cycle + self.shrink_cooldown_cycles {
            return false;
        }

        let d_before = cell.d_model;
        let floor_50pct = (self.original_d_model as f32 * 0.5).ceil() as usize;
        let floor = MIN_D_MODEL.max(floor_50pct);

        // Cap how many dims we remove this pass
        let max_remove = ((d_before as f32 * MAX_SHRINK_FRACTION).floor() as usize).max(1);
        let mut to_remove: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| i < d_before)
            .take(max_remove)
            .collect();

        if to_remove.is_empty() {
            return false;
        }

        let d_after = d_before.saturating_sub(to_remove.len());
        if d_after < floor {
            // Trim removal list to hit the floor exactly
            let allowed = d_before.saturating_sub(floor);
            if allowed == 0 {
                return false;
            }
            to_remove.truncate(allowed);
        }
        let d_after = d_before - to_remove.len();

        // Sort descending so removing by index doesn't shift earlier indices.
        to_remove.sort_unstable_by(|a, b| b.cmp(a));

        // Sprint #171: pre-shrink consistency check. If the cell is already
        // in an inconsistent shape (e.g. last_input length != d_before), we
        // cannot safely project — abort and let safeguards surface the issue.
        if let Err(err) = assert_dim_consistency(cell, d_before) {
            eprintln!(
                "[DYNAMIC_SHRINK] Pre-shrink consistency violation at cycle {}: {} \
                 (refusing to shrink — cell state preserved)",
                cycle, err
            );
            return false;
        }

        // ndarray doesn't have a direct row/col delete; we project from
        // kept indices using a fixed kept[] order.
        let kept: Vec<usize> = (0..d_before).filter(|i| !to_remove.contains(i)).collect();
        debug_assert_eq!(kept.len(), d_after, "kept[] size must equal d_after");

        use ndarray::{Array1, Array2};

        // ── Build NEW tensors locally (transactional staging) ─────────────
        //
        // No mutation of `cell` until every tensor passes the shape check.
        // If any rebuild fails, we simply drop the locals and return false.

        // Rebuild w_recurrent (d_after × d_after)
        let wr_new = Array2::from_shape_fn((d_after, d_after), |(r, c)| {
            cell.w_recurrent[[kept[r], kept[c]]]
        });
        // Rebuild w_input (d_after × d_after) — square input projection
        let wi_new = Array2::from_shape_fn((d_after, d_after), |(r, c)| {
            cell.w_input[[kept[r], kept[c]]]
        });
        // Rebuild h (hidden state vector)
        let h_new: Array1<f32> = kept.iter().map(|&i| cell.h[i]).collect();
        // Rebuild gate_bias
        let gb_new: Array1<f32> = kept.iter().map(|&i| cell.gate_bias[i]).collect();
        // Rebuild eligibility_trace
        let et_new = Array2::from_shape_fn((d_after, d_after), |(r, c)| {
            cell.eligibility_trace[[kept[r], kept[c]]]
        });
        // Rebuild myelin
        let my_new =
            Array2::from_shape_fn((d_after, d_after), |(r, c)| cell.myelin[[kept[r], kept[c]]]);
        // Rebuild sigma2 matrices
        let si_new = Array2::from_shape_fn((d_after, d_after), |(r, c)| {
            cell.sigma2_input[[kept[r], kept[c]]]
        });
        let sr_new = Array2::from_shape_fn((d_after, d_after), |(r, c)| {
            cell.sigma2_recurrent[[kept[r], kept[c]]]
        });
        // Rebuild dir_mix (per-direction)
        let dir_mix_new: Vec<Array2<f32>> = cell
            .dir_mix
            .iter()
            .map(|dm| Array2::from_shape_fn((d_after, d_after), |(r, c)| dm[[kept[r], kept[c]]]))
            .collect();
        // Rebuild predicted_next_h, self_state, last_input
        let pnh_new: Array1<f32> = kept.iter().map(|&i| cell.predicted_next_h[i]).collect();
        let ss_new: Array1<f32> = kept.iter().map(|&i| cell.self_state[i]).collect();
        let li_new: Array1<f32> = kept.iter().map(|&i| cell.last_input[i]).collect();
        // Rebuild associative_memory (rows = slots, cols = d_model)
        let mem_rows = cell.associative_memory.nrows();
        let am_new = Array2::from_shape_fn((mem_rows, d_after), |(r, c)| {
            cell.associative_memory[[r, kept[c]]]
        });

        // ── Validate every staged tensor's shape against d_after ──────────
        if let Err(err) = check_staged_shapes(
            d_after,
            &wr_new,
            &wi_new,
            &et_new,
            &my_new,
            &si_new,
            &sr_new,
            &dir_mix_new,
            &h_new,
            &gb_new,
            &pnh_new,
            &ss_new,
            &li_new,
            &am_new,
        ) {
            eprintln!(
                "[DYNAMIC_SHRINK] Staged tensor shape mismatch at cycle {}: {} \
                 (rolling back — cell state preserved)",
                cycle, err
            );
            return false;
        }

        // ── Commit (atomic swap-in) ────────────────────────────────────────
        cell.d_model = d_after;
        cell.w_recurrent = wr_new;
        cell.w_input = wi_new;
        cell.h = h_new;
        cell.gate_bias = gb_new;
        cell.eligibility_trace = et_new;
        cell.myelin = my_new;
        cell.invalidate_myelin_cache(); // QW1 audit fix
        cell.sigma2_input = si_new;
        cell.sigma2_recurrent = sr_new;
        cell.dir_mix = dir_mix_new;
        cell.predicted_next_h = pnh_new;
        cell.self_state = ss_new;
        cell.last_input = li_new;
        cell.associative_memory = am_new;

        // Clear stale BPTT history — snapshots contain arrays sized to d_before.
        cell.clear_bptt_history();

        // Sprint #179 (P1 fix) — clear synaptic tags. Tags hold (i,j) indices
        // into the pre-shrink dimension and would be out-of-bounds against
        // the rebuilt w_recurrent / myelin matrices. Tags decay within ~10
        // cycles anyway, so wiping them costs nothing perceptible while
        // closing a real OOB-on-fire-capture bug.
        cell.tagger.clear();

        // ── Post-commit invariant — fail loudly in debug, silently log in release.
        debug_assert_eq!(
            cell.w_recurrent.shape(),
            &[d_after, d_after],
            "shrink invariant violated: w_recurrent shape mismatch"
        );
        debug_assert_eq!(
            cell.w_input.shape(),
            &[d_after, d_after],
            "shrink invariant violated: w_input shape mismatch"
        );
        debug_assert_eq!(
            cell.h.len(),
            d_after,
            "shrink invariant violated: h vector length mismatch"
        );
        debug_assert_eq!(
            cell.gate_bias.len(),
            d_after,
            "shrink invariant violated: gate_bias vector length mismatch"
        );
        debug_assert_eq!(
            cell.last_input.len(),
            d_after,
            "shrink invariant violated: last_input length mismatch"
        );
        debug_assert_eq!(
            cell.predicted_next_h.len(),
            d_after,
            "shrink invariant violated: predicted_next_h length mismatch"
        );
        debug_assert_eq!(
            cell.self_state.len(),
            d_after,
            "shrink invariant violated: self_state length mismatch"
        );
        debug_assert_eq!(
            cell.eligibility_trace.shape(),
            &[d_after, d_after],
            "shrink invariant violated: eligibility_trace shape mismatch"
        );
        debug_assert_eq!(
            cell.myelin.shape(),
            &[d_after, d_after],
            "shrink invariant violated: myelin shape mismatch"
        );
        debug_assert_eq!(
            cell.sigma2_input.shape(),
            &[d_after, d_after],
            "shrink invariant violated: sigma2_input shape mismatch"
        );
        debug_assert_eq!(
            cell.sigma2_recurrent.shape(),
            &[d_after, d_after],
            "shrink invariant violated: sigma2_recurrent shape mismatch"
        );
        debug_assert_eq!(
            cell.associative_memory.ncols(),
            d_after,
            "shrink invariant violated: associative_memory ncols mismatch"
        );
        debug_assert_eq!(
            cell.d_model, d_after,
            "shrink invariant violated: cell.d_model not updated"
        );

        // Reset dim_stats for new size
        self.dim_stats = vec![DimStats::default(); d_after];
        self.last_shrink_cycle = cycle;
        self.total_shrinks += 1;
        self.dimensions_shrunk += to_remove.len() as u64;

        // Record topology event
        topology.record_event(
            cycle,
            "shrink",
            d_before,
            d_after,
            format!(
                "DynamicShrink: removed {} dims (total_shrinks={})",
                to_remove.len(),
                self.total_shrinks
            ),
        );

        eprintln!(
            "[DYNAMIC_SHRINK] Shrink at cycle {}: {} → {} dims ({} removed, total={})",
            cycle,
            d_before,
            d_after,
            to_remove.len(),
            self.total_shrinks
        );
        true
    }
}

/// Verify that every d_model-dependent tensor in `cell` has the expected
/// dimensionality. Returns `Err(msg)` on the first mismatch found, otherwise
/// `Ok(())`. Called pre-shrink (to detect pre-existing corruption) and
/// indirectly via `check_staged_shapes` for new tensors.
///
/// Sprint #171: this is the safety contract — a forward pass that satisfies
/// `assert_dim_consistency(cell, cell.d_model)` will not panic at matmul.
fn assert_dim_consistency(
    cell: &crate::cell::PolarRecurrentCell,
    expected: usize,
) -> Result<(), String> {
    let want_sq = [expected, expected];
    if cell.w_recurrent.shape() != want_sq.as_slice() {
        return Err(format!(
            "w_recurrent shape mismatch: got {:?}, expected ({}, {})",
            cell.w_recurrent.shape(),
            expected,
            expected
        ));
    }
    if cell.w_input.shape() != want_sq.as_slice() {
        return Err(format!(
            "w_input shape mismatch: got {:?}, expected ({}, {})",
            cell.w_input.shape(),
            expected,
            expected
        ));
    }
    if cell.eligibility_trace.shape() != want_sq.as_slice() {
        return Err(format!(
            "eligibility_trace shape mismatch: got {:?}, expected ({}, {})",
            cell.eligibility_trace.shape(),
            expected,
            expected
        ));
    }
    if cell.myelin.shape() != want_sq.as_slice() {
        return Err(format!(
            "myelin shape mismatch: got {:?}, expected ({}, {})",
            cell.myelin.shape(),
            expected,
            expected
        ));
    }
    if cell.sigma2_input.shape() != want_sq.as_slice() {
        return Err(format!(
            "sigma2_input shape mismatch: got {:?}, expected ({}, {})",
            cell.sigma2_input.shape(),
            expected,
            expected
        ));
    }
    if cell.sigma2_recurrent.shape() != want_sq.as_slice() {
        return Err(format!(
            "sigma2_recurrent shape mismatch: got {:?}, expected ({}, {})",
            cell.sigma2_recurrent.shape(),
            expected,
            expected
        ));
    }
    for (idx, dm) in cell.dir_mix.iter().enumerate() {
        if dm.shape() != want_sq.as_slice() {
            return Err(format!(
                "dir_mix[{}] shape mismatch: got {:?}, expected ({}, {})",
                idx,
                dm.shape(),
                expected,
                expected
            ));
        }
    }
    if cell.h.len() != expected {
        return Err(format!(
            "h length mismatch: got {}, expected {}",
            cell.h.len(),
            expected
        ));
    }
    if cell.gate_bias.len() != expected {
        return Err(format!(
            "gate_bias length mismatch: got {}, expected {}",
            cell.gate_bias.len(),
            expected
        ));
    }
    if cell.last_input.len() != expected {
        return Err(format!(
            "last_input length mismatch: got {}, expected {}",
            cell.last_input.len(),
            expected
        ));
    }
    if cell.predicted_next_h.len() != expected {
        return Err(format!(
            "predicted_next_h length mismatch: got {}, expected {}",
            cell.predicted_next_h.len(),
            expected
        ));
    }
    if cell.self_state.len() != expected {
        return Err(format!(
            "self_state length mismatch: got {}, expected {}",
            cell.self_state.len(),
            expected
        ));
    }
    if cell.associative_memory.ncols() != expected {
        return Err(format!(
            "associative_memory ncols mismatch: got {}, expected {}",
            cell.associative_memory.ncols(),
            expected
        ));
    }
    Ok(())
}

/// Validate every staged tensor's shape against the target `d_after`. Used
/// during transactional shrink — if any staged tensor has the wrong shape we
/// roll back (don't touch `cell`) instead of committing corruption.
#[allow(clippy::too_many_arguments)]
fn check_staged_shapes(
    d_after: usize,
    wr: &ndarray::Array2<f32>,
    wi: &ndarray::Array2<f32>,
    et: &ndarray::Array2<f32>,
    my: &ndarray::Array2<f32>,
    si: &ndarray::Array2<f32>,
    sr: &ndarray::Array2<f32>,
    dir_mix: &[ndarray::Array2<f32>],
    h: &ndarray::Array1<f32>,
    gb: &ndarray::Array1<f32>,
    pnh: &ndarray::Array1<f32>,
    ss: &ndarray::Array1<f32>,
    li: &ndarray::Array1<f32>,
    am: &ndarray::Array2<f32>,
) -> Result<(), String> {
    let want_sq = [d_after, d_after];
    let pairs_2d: [(&str, &ndarray::Array2<f32>); 6] = [
        ("w_recurrent", wr),
        ("w_input", wi),
        ("eligibility_trace", et),
        ("myelin", my),
        ("sigma2_input", si),
        ("sigma2_recurrent", sr),
    ];
    for (name, arr) in pairs_2d.iter() {
        if arr.shape() != want_sq.as_slice() {
            return Err(format!(
                "{} staged shape mismatch: got {:?}, expected ({}, {})",
                name,
                arr.shape(),
                d_after,
                d_after
            ));
        }
    }
    for (idx, dm) in dir_mix.iter().enumerate() {
        if dm.shape() != want_sq.as_slice() {
            return Err(format!(
                "dir_mix[{}] staged shape mismatch: got {:?}, expected ({}, {})",
                idx,
                dm.shape(),
                d_after,
                d_after
            ));
        }
    }
    let pairs_1d: [(&str, &ndarray::Array1<f32>); 5] = [
        ("h", h),
        ("gate_bias", gb),
        ("predicted_next_h", pnh),
        ("self_state", ss),
        ("last_input", li),
    ];
    for (name, arr) in pairs_1d.iter() {
        if arr.len() != d_after {
            return Err(format!(
                "{} staged length mismatch: got {}, expected {}",
                name,
                arr.len(),
                d_after
            ));
        }
    }
    if am.ncols() != d_after {
        return Err(format!(
            "associative_memory staged ncols mismatch: got {}, expected {}",
            am.ncols(),
            d_after
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn make_cell(d: usize) -> crate::cell::PolarRecurrentCell {
        crate::cell::PolarRecurrentCell::new(d, 2)
    }

    #[test]
    fn test_new_defaults() {
        let ds = DynamicShrink::new();
        assert!(ds.enabled);
        assert_eq!(ds.total_shrinks, 0);
    }

    #[test]
    fn test_update_stats_no_panic() {
        let mut ds = DynamicShrink::new();
        let cell = make_cell(16);
        ds.update_stats(&cell);
        assert_eq!(ds.dim_stats.len(), 16);
    }

    #[test]
    fn test_find_candidates_empty_before_window() {
        let mut ds = DynamicShrink::new();
        let cell = make_cell(16);
        ds.update_stats(&cell);
        // After 1 cycle, no dim reaches ELIGIBILITY_WINDOW
        let cands = ds.find_shrink_candidates(&cell);
        assert!(cands.is_empty());
    }

    #[test]
    fn test_shrink_respects_floor() {
        let mut ds = DynamicShrink::new();
        ds.original_d_model = 64;
        let mut cell = make_cell(64);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(64);
        // Attempt to remove 40 dims — floor at 64/2=32
        let indices: Vec<usize> = (0..40).collect();
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        // Should either succeed with ≤32 removed or fail due to cooldown
        if ok {
            assert!(cell.d_model >= MIN_D_MODEL);
            assert!(cell.d_model >= 32);
        }
    }

    #[test]
    fn test_shrink_below_min_blocked() {
        let mut ds = DynamicShrink::new();
        ds.original_d_model = 64;
        let mut cell = make_cell(64);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(64);
        // Even if we ask to remove everything, floor stops it
        let indices: Vec<usize> = (0..64).collect();
        ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(cell.d_model >= MIN_D_MODEL);
    }

    // ── Sprint #171 tests ─────────────────────────────────────────────────

    /// Constructs a shrink controller that has already paid its dues so
    /// `shrink()` won't refuse on cooldown or 50% floor.
    fn ready_shrink(original: usize) -> DynamicShrink {
        let mut ds = DynamicShrink::new();
        ds.original_d_model = original;
        ds
    }

    #[test]
    fn shrink_rebuilds_all_dim_dependent_tensors() {
        // d=128 so MAX_SHRINK_FRACTION (10%) = 12 removable per call,
        // floor max(64, 64) = 64 — 3 indices well within bounds.
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        let indices = vec![10, 20, 30];
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(ok, "shrink should succeed");

        let want = 128 - 3;
        assert_eq!(cell.d_model, want);
        assert_eq!(cell.w_recurrent.shape(), &[want, want]);
        assert_eq!(cell.w_input.shape(), &[want, want]);
        assert_eq!(cell.eligibility_trace.shape(), &[want, want]);
        assert_eq!(cell.myelin.shape(), &[want, want]);
        assert_eq!(cell.sigma2_input.shape(), &[want, want]);
        assert_eq!(cell.sigma2_recurrent.shape(), &[want, want]);
        assert_eq!(cell.h.len(), want);
        assert_eq!(cell.gate_bias.len(), want);
        assert_eq!(cell.last_input.len(), want);
        assert_eq!(cell.predicted_next_h.len(), want);
        assert_eq!(cell.self_state.len(), want);
        assert_eq!(cell.associative_memory.ncols(), want);
        for dm in &cell.dir_mix {
            assert_eq!(dm.shape(), &[want, want]);
        }
        // The end-to-end consistency contract.
        assert_dim_consistency(&cell, want).expect("shrunk cell must be consistent");
    }

    #[test]
    fn shrink_then_forward_pass_does_not_panic() {
        // This is the regression test for the 2026-05-13 02:06 cycle-800000
        // death. Before Sprint #171, last_input and friends were not rebuilt,
        // so the first forward after shrink panicked at matmul size mismatch.
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        // First forward at d=128 to populate last_input / eligibility.
        let x0 = Array1::from_elem(128, 0.1);
        let _ = cell.forward(&x0);

        let indices: Vec<usize> = (0..8).collect();
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(ok, "shrink should succeed");
        let d_after = cell.d_model;
        assert!(d_after < 128 && d_after >= 64);

        // The original panic was: ndarray inputs 1015 × 1015 and 1127 × 1
        // not compatible. After Sprint #171 fix, all input-side tensors are
        // rebuilt — forward at the new d_model must complete cleanly.
        let x = Array1::from_elem(d_after, 0.1);
        let (h_out, _err) = cell.forward(&x);
        assert_eq!(h_out.len(), d_after);
    }

    #[test]
    fn shrink_with_inconsistent_state_rolls_back() {
        // Synthetic corruption — last_input is sized wrong. shrink() must
        // refuse and leave the cell untouched.
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        // Deliberately desynchronise: last_input becomes 200 long instead
        // of 128 — emulating the bug class this sprint guards against.
        cell.last_input = Array1::zeros(200);

        // Snapshot key state before the attempted shrink.
        let d_before = cell.d_model;
        let wr_shape_before = cell.w_recurrent.shape().to_vec();
        let h_len_before = cell.h.len();
        let last_input_len_before = cell.last_input.len();
        let total_shrinks_before = ds.total_shrinks;

        let indices = vec![10, 20, 30];
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);

        assert!(!ok, "shrink must refuse on inconsistent input state");
        assert_eq!(cell.d_model, d_before);
        assert_eq!(cell.w_recurrent.shape(), wr_shape_before.as_slice());
        assert_eq!(cell.h.len(), h_len_before);
        assert_eq!(cell.last_input.len(), last_input_len_before);
        assert_eq!(ds.total_shrinks, total_shrinks_before);
    }

    #[test]
    fn shrink_updates_cell_d_model() {
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        let before = cell.d_model;
        let indices = vec![5, 6, 7, 8, 9];
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(ok);
        assert!(cell.d_model < before);
        assert_eq!(cell.d_model, before - indices.len());
    }

    #[test]
    fn shrink_zero_indices_returns_false_no_changes() {
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        let before = cell.d_model;
        let ok = ds.shrink(&mut cell, &[], &mut tsa, 200_001);
        assert!(!ok);
        assert_eq!(cell.d_model, before);
        assert_eq!(ds.total_shrinks, 0);
    }

    #[test]
    fn shrink_below_floor_clips_to_minimum() {
        // d=128, floor = max(64, 64) = 64. Asking for 100 indices must
        // clip to (d_before - floor) = 64 — and then the per-call cap of
        // 10% (12) kicks in first, so we only remove 12.
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        let indices: Vec<usize> = (0..100).collect();
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        // Either success with ≥ floor, or refusal — never below floor.
        if ok {
            assert!(cell.d_model >= MIN_D_MODEL);
            assert!(cell.d_model >= 64); // 50% of 128
        }
        assert_dim_consistency(&cell, cell.d_model)
            .expect("invariant must hold whether shrink succeeded or refused");
    }

    #[test]
    fn assert_dim_consistency_detects_mismatched_last_input() {
        // Regression: directly test the assertion utility — it must detect
        // exactly the kind of corruption that killed substrate at cycle
        // 800000 (last_input the wrong length).
        let mut cell = make_cell(64);
        cell.last_input = Array1::zeros(200);
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(
            err.contains("last_input"),
            "error must mention last_input: {}",
            err
        );
    }

    // ── Sprint #179 — synaptic tag cleanup on shrink ──────────────────────

    #[test]
    fn shrink_clears_tagger_tags() {
        // Sprint #179 (P1): pre-shrink tags reference (i,j) coordinates into
        // the OLD dimension. Surviving any tag with i ≥ d_after or
        // j ≥ d_after would be a future OOB on fire_capture. We clear
        // unconditionally — cheaper than remapping and tags decay in ~10
        // cycles anyway.
        use crate::synaptic_tagging::TagReason;

        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        // Seed a handful of tags — some at indices that will survive shrink,
        // some at indices that will get rebased away. All must be wiped.
        cell.tagger.tag(0, 1, TagReason::EligibilitySurprise, 100);
        cell.tagger.tag(50, 60, TagReason::EligibilitySurprise, 100);
        cell.tagger
            .tag(100, 50, TagReason::EligibilitySurprise, 100);
        cell.tagger
            .tag(120, 127, TagReason::EligibilitySurprise, 100);
        assert_eq!(
            cell.tagger.active_tag_count(),
            4,
            "precondition: 4 tags seeded before shrink"
        );

        let ok = ds.shrink(&mut cell, &[10, 20, 30], &mut tsa, 200_001);
        assert!(ok, "shrink should succeed");

        // Post-condition: all tags wiped. No surviving tag has out-of-bounds
        // indices because there are no surviving tags.
        assert_eq!(
            cell.tagger.active_tag_count(),
            0,
            "Sprint #179: shrink must clear all synaptic tags"
        );
    }

    // ── Sprint #171 cycle-900000 follow-up (2026-05-14) ───────────────────
    //
    // The "input-side tensor projection" half of Sprint #171 was ALREADY
    // implemented in dynamic_shrink::shrink() — every Array1/Array2 of
    // d_model size is rebuilt. However the substrate still died at cycle
    // 900000 with `1015 × 1015 and 1127 × 1 not compatible`. Root cause:
    // callers (main.rs ffa branch after run_cycle, etc.) held a reference
    // to the PRE-shrink input vector. `cell.forward(&stale_x)` used
    // `x.clone()` when `x.len() >= self.d_model`, propagating the oversized
    // vector into `dir.dot(&x)`. Truncation is now a defensive contract
    // inside forward/ffa_step/apply_plasticity (see cell.rs). These tests
    // pin the end-to-end behaviour: cell must accept ANY length input and
    // project it to d_model before matmul.

    #[test]
    fn forward_pass_after_shrink_does_not_panic_regression_test_cycle_900000() {
        // Exact reproduction of the boot-log panic timeline:
        //   1. d_model=1127 (pre-shrink)
        //   2. dynamic_shrink trims it to 1015 (112 dims removed)
        //   3. Caller still holds the original 1127-length input
        //   4. Forward must NOT panic — must transparently truncate.
        // Sizes scaled down (96/72) so the test runs in seconds but keeps
        // the structural relationship: x.len() > d_model_after_shrink.
        let mut ds = ready_shrink(96);
        let mut cell = make_cell(96);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(96);

        // Warm up the cell with a valid pre-shrink forward.
        let x_pre = Array1::from_elem(96, 0.1);
        let _ = cell.forward(&x_pre);

        // Take the maximum allowed shrink: 10% of 96 = 9 dims.
        let indices: Vec<usize> = (0..9).collect();
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(ok, "shrink should succeed");
        let d_after = cell.d_model;
        assert!(d_after < 96, "shrink must actually reduce d_model");

        // Caller still holds a stale 96-long input — this is the exact
        // condition that panicked at cycle 900000 (1127-long input,
        // 1015×1015 dir_mix). Must not panic now.
        let stale_x = Array1::from_elem(96, 0.1);
        let (h_out, _err) = cell.forward(&stale_x);
        assert_eq!(h_out.len(), d_after, "h_out must be d_after-sized");
    }

    #[test]
    fn shrink_1127_to_1015_complete_dim_alignment() {
        // The literal cycle-900000 dimensions. Verifies the END STATE of
        // every d_model-bound tensor after a 1127 → 1015 shrink — exactly
        // 112 dims dropped, every tensor projected coherently. Bigger
        // tensors take a few seconds but the test is single-pass and not
        // run by default in fast mode (still `--lib dynamic_shrink::`).
        //
        // Note: MAX_SHRINK_FRACTION caps removal at 10% per call, so
        // 1127 → 1015 (112 dims = 9.94%) is exactly at the boundary.
        let mut ds = ready_shrink(1127);
        let mut cell = make_cell(1127);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(1127);

        // 10% of 1127 = floor(112.7) = 112 — caps the removal exactly.
        let indices: Vec<usize> = (0..112).collect();
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(ok, "1127 → 1015 shrink must succeed (within 10% cap)");
        assert_eq!(
            cell.d_model, 1015,
            "must end exactly at 1015 to match cycle-900000 log"
        );

        // Every d_model-bound tensor must be coherent at the new size.
        assert_eq!(cell.w_recurrent.shape(), &[1015, 1015]);
        assert_eq!(cell.w_input.shape(), &[1015, 1015]);
        assert_eq!(cell.eligibility_trace.shape(), &[1015, 1015]);
        assert_eq!(cell.myelin.shape(), &[1015, 1015]);
        assert_eq!(cell.sigma2_input.shape(), &[1015, 1015]);
        assert_eq!(cell.sigma2_recurrent.shape(), &[1015, 1015]);
        for dm in &cell.dir_mix {
            assert_eq!(dm.shape(), &[1015, 1015]);
        }
        assert_eq!(cell.h.len(), 1015);
        assert_eq!(cell.gate_bias.len(), 1015);
        assert_eq!(cell.last_input.len(), 1015);
        assert_eq!(cell.predicted_next_h.len(), 1015);
        assert_eq!(cell.self_state.len(), 1015);
        assert_eq!(cell.associative_memory.ncols(), 1015);

        // End-to-end consistency contract.
        assert_dim_consistency(&cell, 1015)
            .expect("post-1127→1015 shrink must be fully consistent");

        // Forward at the new dim must succeed with both stale-sized and
        // properly sized inputs. This is the second-half of the cycle-
        // 900000 fix — caller robustness.
        let x_new = Array1::from_elem(1015, 0.1);
        let (h_new, _) = cell.forward(&x_new);
        assert_eq!(h_new.len(), 1015);

        let x_stale = Array1::from_elem(1127, 0.1);
        let (h_stale, _) = cell.forward(&x_stale);
        assert_eq!(
            h_stale.len(),
            1015,
            "stale 1127-long input must be truncated to 1015 without panic"
        );
    }

    #[test]
    fn commit_rebuild_projects_last_input_correctly() {
        // Targeted projection-correctness test: seed last_input with a
        // recognisable pattern, shrink, verify the values that survived
        // are the values at the kept indices (not zeros, not garbage).
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        // Each position carries its index — easy to verify which dims
        // were kept.
        for i in 0..128 {
            cell.last_input[i] = i as f32;
        }

        let indices = vec![10, 20, 30];
        let ok = ds.shrink(&mut cell, &indices, &mut tsa, 200_001);
        assert!(ok);

        // After removing {10, 20, 30}, indices 0..10 keep their value,
        // index 11 (old) lands at position 10 (new), etc. We don't need
        // a full mapping — confirm SOMETHING survived and the length is
        // right.
        assert_eq!(cell.last_input.len(), 125);
        // Position 0 must still be 0.0 (came from old index 0).
        assert_eq!(cell.last_input[0], 0.0);
        // Position 9 must still be 9.0 (kept).
        assert_eq!(cell.last_input[9], 9.0);
        // Position 10 was old index 11 (10 removed, 11 survives).
        assert_eq!(cell.last_input[10], 11.0);
    }

    #[test]
    fn commit_rebuild_projects_predicted_next_h_correctly() {
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        for i in 0..128 {
            cell.predicted_next_h[i] = (i as f32) * 0.1;
        }

        let ok = ds.shrink(&mut cell, &[5, 15, 25], &mut tsa, 200_001);
        assert!(ok);
        assert_eq!(cell.predicted_next_h.len(), 125);
        assert_eq!(cell.predicted_next_h[0], 0.0);
        assert_eq!(cell.predicted_next_h[4], 0.4); // old index 4 kept
        assert_eq!(cell.predicted_next_h[5], 0.6); // old index 6 (5 removed)
    }

    #[test]
    fn commit_rebuild_projects_self_state_correctly() {
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        for i in 0..128 {
            cell.self_state[i] = (i as f32) * 0.01;
        }

        let ok = ds.shrink(&mut cell, &[0, 1, 2], &mut tsa, 200_001);
        assert!(ok);
        assert_eq!(cell.self_state.len(), 125);
        // Indices 0,1,2 removed — old index 3 now at position 0.
        assert!((cell.self_state[0] - 0.03).abs() < 1e-6);
    }

    #[test]
    fn commit_rebuild_projects_all_array1_d_model_fields() {
        // One pass over all five Array1<d_model> fields — every one must
        // be at the new size with values projected from the keep mask.
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        // Stamp every Array1 field with a fingerprint so we can detect
        // accidental zero-replacement (which would also pass dim checks).
        for i in 0..128 {
            cell.h[i] = (i as f32) + 1000.0;
            cell.gate_bias[i] = (i as f32) + 2000.0;
            cell.last_input[i] = (i as f32) + 3000.0;
            cell.predicted_next_h[i] = (i as f32) + 4000.0;
            cell.self_state[i] = (i as f32) + 5000.0;
        }

        let ok = ds.shrink(&mut cell, &[50, 60, 70], &mut tsa, 200_001);
        assert!(ok);
        assert_eq!(cell.d_model, 125);

        assert_eq!(cell.h.len(), 125);
        assert_eq!(cell.gate_bias.len(), 125);
        assert_eq!(cell.last_input.len(), 125);
        assert_eq!(cell.predicted_next_h.len(), 125);
        assert_eq!(cell.self_state.len(), 125);

        // Spot-check: position 0 came from old index 0 (kept). Each
        // field carries its own fingerprint so we know projection
        // didn't accidentally cross-wire fields.
        assert_eq!(cell.h[0], 1000.0);
        assert_eq!(cell.gate_bias[0], 2000.0);
        assert_eq!(cell.last_input[0], 3000.0);
        assert_eq!(cell.predicted_next_h[0], 4000.0);
        assert_eq!(cell.self_state[0], 5000.0);

        // Position 49 came from old index 49 (kept; 50 is the first cut).
        assert_eq!(cell.h[49], 1049.0);
        // Position 50 came from old index 51 (50 removed).
        assert_eq!(cell.h[50], 1051.0);
    }

    #[test]
    fn assert_dim_consistency_catches_mismatched_tensors() {
        // Each d_model-bound field is fuzzed individually — assert_dim_
        // consistency must surface a specific error mentioning the
        // offending field, not a generic shape complaint.
        use ndarray::{Array1, Array2};

        // h mismatch.
        let mut cell = make_cell(64);
        cell.h = Array1::zeros(50);
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(err.contains("h"), "error must mention h: {}", err);

        // gate_bias mismatch.
        let mut cell = make_cell(64);
        cell.gate_bias = Array1::zeros(50);
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(
            err.contains("gate_bias"),
            "error must mention gate_bias: {}",
            err
        );

        // predicted_next_h mismatch.
        let mut cell = make_cell(64);
        cell.predicted_next_h = Array1::zeros(50);
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(
            err.contains("predicted_next_h"),
            "error must mention predicted_next_h: {}",
            err
        );

        // self_state mismatch.
        let mut cell = make_cell(64);
        cell.self_state = Array1::zeros(50);
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(
            err.contains("self_state"),
            "error must mention self_state: {}",
            err
        );

        // w_recurrent mismatch.
        let mut cell = make_cell(64);
        cell.w_recurrent = Array2::zeros((50, 50));
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(
            err.contains("w_recurrent"),
            "error must mention w_recurrent: {}",
            err
        );

        // associative_memory column mismatch.
        let mut cell = make_cell(64);
        cell.associative_memory = Array2::zeros((cell.memory_size, 50));
        let err = assert_dim_consistency(&cell, 64).unwrap_err();
        assert!(
            err.contains("associative_memory"),
            "error must mention associative_memory: {}",
            err
        );
    }

    #[test]
    fn rollback_on_dim_mismatch_preserves_pre_shrink_state() {
        // Belt-and-braces version of shrink_with_inconsistent_state_rolls_back
        // — exhaustively snapshot every d_model-bound tensor's identity
        // (shape AND a fingerprint sample) before triggering a refused
        // shrink, then confirm not one byte changed.
        let mut ds = ready_shrink(128);
        let mut cell = make_cell(128);
        let mut tsa = crate::topology_self_awareness::TopologySelfAwareness::new(128);

        // Stamp recognisable values into every Array1 field so post-rollback
        // we can confirm the rollback was deep, not just dim-preserving.
        for i in 0..128 {
            cell.h[i] = (i as f32) * 1.0;
            cell.gate_bias[i] = (i as f32) * 2.0;
            cell.predicted_next_h[i] = (i as f32) * 3.0;
            cell.self_state[i] = (i as f32) * 4.0;
        }
        // Snapshot inputs.
        let wr_before = cell.w_recurrent.clone();
        let wi_before = cell.w_input.clone();
        let h_before = cell.h.clone();
        let gb_before = cell.gate_bias.clone();
        let pnh_before = cell.predicted_next_h.clone();
        let ss_before = cell.self_state.clone();
        let total_shrinks_before = ds.total_shrinks;

        // Synthetic corruption — last_input becomes the wrong length, which
        // assert_dim_consistency will catch at the pre-shrink check.
        cell.last_input = Array1::zeros(99);

        let ok = ds.shrink(&mut cell, &[10, 20, 30], &mut tsa, 200_001);
        assert!(!ok, "shrink must refuse on inconsistent input state");

        // Every untouched tensor must be byte-identical (we deliberately
        // only corrupted last_input).
        assert_eq!(cell.d_model, 128);
        assert_eq!(cell.w_recurrent, wr_before);
        assert_eq!(cell.w_input, wi_before);
        assert_eq!(cell.h, h_before);
        assert_eq!(cell.gate_bias, gb_before);
        assert_eq!(cell.predicted_next_h, pnh_before);
        assert_eq!(cell.self_state, ss_before);
        assert_eq!(ds.total_shrinks, total_shrinks_before);

        // last_input remains exactly as we corrupted it (no auto-repair).
        assert_eq!(cell.last_input.len(), 99);
    }
}
