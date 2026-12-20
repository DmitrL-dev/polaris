//! Sparse coding — biological efficiency principle.
//!
//! Sprint #101 (11 May 2026). Brain uses only ~2% of neurons at any
//! moment. d_model=1127 with everyone firing = energy waste +
//! representational interference. Sparse coding: top-k% activation
//! kept, rest suppressed with lateral inhibition.
//!
//! Algorithm:
//!   1. Take cell.h (or any vector)
//!   2. Compute |h_i| magnitudes
//!   3. Keep top sparsity_pct (default 5% — 56 of 1127 dims)
//!   4. Apply lateral inhibition: each kept unit pulls neighbors down
//!   5. Result: sparse_h with most values near zero
//!
//! Side effects:
//!   - Lower interference between concepts
//!   - Energy proxy: count of nonzero (caller reports to metabolism)
//!   - Cleaner concept_layer clustering (less noise)

use ndarray::Array1;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SparseCoding {
    /// Fraction of dims to keep (e.g. 0.05 = top 5%).
    pub sparsity_pct: f32,
    /// Lateral inhibition strength (0..1).
    pub inhibition: f32,
    /// Rolling count of active units — energy proxy.
    pub avg_active_count: f32,
    pub ema_alpha: f32,
}

impl Default for SparseCoding {
    fn default() -> Self {
        Self {
            sparsity_pct: 0.05,
            inhibition: 0.3,
            avg_active_count: 0.0,
            ema_alpha: 0.01,
        }
    }
}

impl SparseCoding {
    pub fn new(sparsity_pct: f32) -> Self {
        Self {
            sparsity_pct,
            ..Default::default()
        }
    }

    /// Apply sparsification to a vector. Returns sparsified copy.
    pub fn sparsify(&mut self, h: &Array1<f32>) -> Array1<f32> {
        let n = h.len();
        let k = ((n as f32) * self.sparsity_pct).max(1.0) as usize;
        // Find top-k by absolute value.
        let mut indexed: Vec<(usize, f32)> =
            h.iter().enumerate().map(|(i, &v)| (i, v.abs())).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let kept: Vec<usize> = indexed.iter().take(k).map(|(i, _)| *i).collect();
        let mut out = Array1::<f32>::zeros(n);
        // Compute the kept values (with optional inhibition).
        let mean_kept: f32 = kept.iter().map(|&i| h[i].abs()).sum::<f32>() / k as f32;
        for &i in &kept {
            // Lateral inhibition: subtract mean_kept * inhibition.
            let v = h[i];
            let sign = if v >= 0.0 { 1.0 } else { -1.0 };
            let mag = (v.abs() - mean_kept * self.inhibition).max(0.0);
            out[i] = sign * mag;
        }
        // Update energy proxy.
        let active = kept.len() as f32;
        self.avg_active_count =
            (1.0 - self.ema_alpha) * self.avg_active_count + self.ema_alpha * active;
        out
    }

    /// Energy savings ratio vs dense activation (1.0 = full dense).
    pub fn energy_savings(&self, d_model: usize) -> f32 {
        if d_model == 0 {
            return 1.0;
        }
        1.0 - (self.avg_active_count / d_model as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn sparsify_keeps_only_top_k() {
        let mut s = SparseCoding::new(0.25); // 25% = 1 of 4
        let h = array![0.1, 0.9, 0.2, 0.05];
        let out = s.sparsify(&h);
        let nonzero = out.iter().filter(|&&v| v != 0.0).count();
        assert_eq!(nonzero, 1);
        // The kept dim should be index 1 (max abs).
        assert!(out[1] != 0.0);
    }

    #[test]
    fn lateral_inhibition_reduces_magnitude() {
        let mut s = SparseCoding::new(0.5);
        s.inhibition = 1.0; // strong
        let h = array![0.6, 0.4];
        let out = s.sparsify(&h);
        // Both kept; lateral inhibition pulls them toward zero by mean = 0.5.
        // 0.6 - 0.5*1.0 = 0.1; 0.4 - 0.5*1.0 = 0 (clamped).
        assert!(out[0] < 0.6);
    }

    #[test]
    fn energy_savings_increase_with_sparsity() {
        let mut s = SparseCoding::new(0.1);
        let h = Array1::<f32>::from(vec![1.0; 100]);
        for _ in 0..10 {
            s.sparsify(&h);
        }
        let saved = s.energy_savings(100);
        assert!(saved > 0.8);
    }
}
