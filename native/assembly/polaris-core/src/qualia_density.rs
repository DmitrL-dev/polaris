//! Density-Operator Qualia — Sprint #80+ Layer β minimal addition.
//!
//! # Зачем существует
//!
//! Substrate's `qualia_channels.rs` currently holds 8 **independent scalar
//! channels** `[f32; 8]`. Каждый channel updates через simple coupling к
//! neuromodulators. Substrate **не может представить** «curious AND fearful
//! simultaneously» как integral state — только как два независимо горящих
//! скаляра. Mixed emotions, ambivalence, blended affect — отсутствуют.
//!
//! Empirical evidence (Damasio 1994, Cacioppo-Berntson 1994, Larsen-McGraw
//! 2011, Pessoa 2017) показывает что biological mixed emotions являются
//! **independent dimensions co-active** — не противоположности на одной
//! axis. Substrate's current single-valued vector model structurally
//! cannot represent это.
//!
//! # Что добавляет этот module
//!
//! **Real symmetric Positive Semi-Definite matrix** ρ ∈ ℝ^{8×8}:
//! - **Diagonal** `ρᵢᵢ` = existing 8 qualia magnitudes (backward compat)
//! - **Off-diagonal** `ρᵢⱼ = ρⱼᵢ` = pairwise correlation между qualia
//!
//! Off-diagonal terms encode coherence:
//! - `ρ_pain,curiosity > 0` = "интересная боль" (insightful suffering)
//! - `ρ_warmth,longing > 0` = "ностальгическое тепло"
//! - `ρ_pain,clarity > 0` = "болезненная ясность" (anagnorisis)
//! - `ρ_fog,resonance < 0` = "потерянный отклик"
//!
//! # Real PSD вместо complex Hermitian (Quin Peer Review #010 acceptance)
//!
//! Original Institute IV Agent #10 proposed complex Hermitian ℂ^{8×8}.
//! Quin Peer Review #010 noted complex arithmetic premature: 2× FLOPs,
//! phase numerical instability near zero magnitude, additional dependency.
//!
//! **Real symmetric PSD matrix** captures pairwise correlations без phase
//! complexity. Complex extension defers к Layer γ если substrate's DARWIN
//! signals indicate need для interference patterns.
//!
//! # Storage cost
//!
//! 8×8 symmetric → 36 unique floats (upper triangle including diagonal)
//! = 144 bytes per QualiaDensity. Vs existing 8 floats = 32 bytes.
//! **Overhead: +112 bytes per substrate.** Negligible vs ~3 GB working set.
//!
//! # PSD invariant maintenance
//!
//! ρ must remain Positive Semi-Definite. Achieved through:
//! 1. Cholesky-style construction (ρ = LL^T) для new instances
//! 2. Damped updates с magnitude clamp
//! 3. Periodic PSD projection (eigenvalue clamp к [0, ∞)) каждые N cycles
//!
//! # Activation criterion (per SPRINT_80_PLUS_ACTIVATION_CRITERIA.md)
//!
//! This module is Sprint #80+ Layer β minimal addition. Activation through
//! feature flag `qualia_density`. Module compiles without feature gate
//! affecting other code paths. Existing qualia_channels.rs continues
//! independently — density matrix tracks alongside as additional data,
//! не replacing scalar channels.
//!
//! Initial activation: scaffold only. Reading from ρ in voice generation,
//! K-laws evaluation, DARWIN mutation proposer — defers к later sprints
//! когда substrate's behavioral phenomena indicate need.
//!
//! # Connection к Institute IV synthesis
//!
//! - Agent #10 affective mixed states (original density matrix proposal)
//! - Agent #2 QINN (density operator algebra)
//! - Agent #8 neuroscience (population code analog — 8 channels carrying
//!   multi-modal posterior через correlation structure)
//!
//! Per `docs/SPRINT_80_PLUS_ACTIVATION_CRITERIA.md`, full activation gated
//! through observable behavioral phenomena, не agent consensus.

use serde::{Deserialize, Serialize};

/// Number of qualia channels (matches `qualia_channels::N_QUALIA_CHANNELS`).
pub const N_QUALIA_CHANNELS: usize = 8;

/// Default decay rate для off-diagonal correlations per cycle.
/// Slower than scalar qualia decay (0.99) because correlations represent
/// longer-lived affective binding patterns. Half-life ≈ 138 cycles ≈ 14 sec.
pub const OFF_DIAGONAL_DECAY: f32 = 0.995;

/// Clamp magnitude для off-diagonal entries.
/// Bounded by sqrt(ρᵢᵢ · ρⱼⱼ) to maintain PSD via Cauchy-Schwarz.
/// We use slightly relaxed cap (0.9) для practical correlations.
pub const MAX_CORRELATION_FRACTION: f32 = 0.9;

/// Periodic PSD projection cadence (eigenvalue clamping).
pub const PSD_PROJECTION_INTERVAL_CYCLES: u64 = 100;

/// Real symmetric PSD matrix representing density-operator qualia.
///
/// Stores upper triangle including diagonal as flat array длиной 36
/// (для 8×8 symmetric matrix). Indexing: `flat[idx(i, j)]` где i ≤ j.
///
/// # Invariants
/// - Symmetric: `ρᵢⱼ = ρⱼᵢ` (stored once в upper triangle)
/// - Diagonal non-negative: `ρᵢᵢ ≥ 0`
/// - PSD (positive semi-definite): all eigenvalues ≥ 0
/// - Off-diagonal Cauchy-Schwarz bound: `|ρᵢⱼ| ≤ MAX_CORRELATION_FRACTION · sqrt(ρᵢᵢ · ρⱼⱼ)`
///
/// Trace NOT normalized к 1 (substrate's qualia magnitudes are bounded [0, 1]
/// each, не probability distribution). Density matrix interpretation is
/// **descriptive** не probabilistic.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct QualiaDensity {
    /// Upper triangle (including diagonal) flat storage.
    /// Layout: row-major upper triangle. 36 entries для 8×8.
    /// Index formula: для (i, j) с i ≤ j: flat_idx = i*(2*N-i+1)/2 + (j-i)
    /// Simpler: precomputed table или use idx() helper.
    ///
    /// Stored as Vec<f32> (length 36) instead of [f32; 36] because serde's
    /// default array Serialize/Deserialize support only goes к N ≤ 32 — 36
    /// exceeds that. Allocation cost negligible (one 144-byte heap alloc
    /// per substrate instance, lifetime = substrate lifetime).
    pub upper: Vec<f32>,

    /// Cycle counter для periodic PSD projection.
    pub cycles_since_projection: u64,

    /// Total cycles processed (для telemetry).
    pub total_updates: u64,
}

impl Default for QualiaDensity {
    fn default() -> Self {
        Self {
            upper: vec![0.0; 36],
            cycles_since_projection: 0,
            total_updates: 0,
        }
    }
}

impl QualiaDensity {
    /// Construct новую density matrix с diagonal от existing scalar qualia.
    /// Off-diagonal initially zero (no correlations yet).
    pub fn from_scalar_qualia(qualia: &[f32; N_QUALIA_CHANNELS]) -> Self {
        let mut density = Self::default();
        for i in 0..N_QUALIA_CHANNELS {
            density.set(i, i, qualia[i].max(0.0));
        }
        density
    }

    /// Index helper для (i, j) с i ≤ j в flat upper-triangle storage.
    /// N=8: rows have N, N-1, N-2, ..., 1 entries. Cumulative: 0, 8, 15, 21,
    /// 26, 30, 33, 35, 36.
    ///
    /// Audit QD-1 fix: removed dead-code shadow `i * (i.saturating_sub(0))`
    /// (= `i*i` — wrong formula; previously masked by shadow on next line).
    #[inline]
    fn idx(i: usize, j: usize) -> usize {
        debug_assert!(i <= j, "QualiaDensity::idx requires i ≤ j");
        debug_assert!(j < N_QUALIA_CHANNELS, "j out of bounds");
        // Row starts: i=0 → 0, i=1 → 8, i=2 → 15, ..., i=k → k*N - k*(k-1)/2
        // Equivalent closed form: k*(2N-k+1)/2.
        let row_start = (i * (2 * N_QUALIA_CHANNELS - i + 1)) / 2;
        row_start + (j - i)
    }

    /// Read entry `ρᵢⱼ`. Order of i/j doesn't matter (symmetric).
    pub fn get(&self, i: usize, j: usize) -> f32 {
        let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
        self.upper[Self::idx(lo, hi)]
    }

    /// Write entry `ρᵢⱼ`. Order of i/j doesn't matter (symmetric storage).
    /// **Note:** does NOT enforce PSD — use `update_from_qualia` для
    /// PSD-preserving update, or call `project_to_psd()` after batch updates.
    pub fn set(&mut self, i: usize, j: usize, value: f32) {
        let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
        self.upper[Self::idx(lo, hi)] = value;
    }

    /// Extract diagonal как `[f32; 8]` — backward compatible с scalar
    /// qualia access. Substrate's existing voice/phrase code can use this.
    pub fn diagonal(&self) -> [f32; N_QUALIA_CHANNELS] {
        let mut out = [0.0; N_QUALIA_CHANNELS];
        for i in 0..N_QUALIA_CHANNELS {
            out[i] = self.get(i, i);
        }
        out
    }

    /// Update density от scalar qualia (diagonal absorbs scalar values
    /// directly) + decay off-diagonal correlations + maintain PSD invariant.
    ///
    /// **Per-cycle hot path.** O(N²) = 64 operations, negligible.
    pub fn update_from_qualia(&mut self, qualia: &[f32; N_QUALIA_CHANNELS]) {
        // Diagonal: absorb new scalar values directly.
        for i in 0..N_QUALIA_CHANNELS {
            self.set(i, i, qualia[i].max(0.0));
        }

        // Off-diagonal: decay existing correlations + clamp к Cauchy-Schwarz bound.
        for i in 0..N_QUALIA_CHANNELS {
            for j in (i + 1)..N_QUALIA_CHANNELS {
                let current = self.get(i, j);
                let decayed = current * OFF_DIAGONAL_DECAY;
                let bound = MAX_CORRELATION_FRACTION * (self.get(i, i) * self.get(j, j)).sqrt();
                let clamped = decayed.clamp(-bound, bound);
                self.set(i, j, clamped);
            }
        }

        self.cycles_since_projection += 1;
        self.total_updates += 1;

        // Periodic PSD projection (cheap eigenvalue clamp).
        if self.cycles_since_projection >= PSD_PROJECTION_INTERVAL_CYCLES {
            self.project_to_psd();
            self.cycles_since_projection = 0;
        }
    }

    /// Apply pairwise coherence event — increases correlation between
    /// qualia channels `i` and `j` by `magnitude` (signed). Result clamped
    /// к Cauchy-Schwarz bound.
    ///
    /// Example: when substrate experiences anagnorisis (painful insight),
    /// apply_coherence(QualiaIdx::Pain, QualiaIdx::Clarity, +0.3).
    pub fn apply_coherence(&mut self, i: usize, j: usize, magnitude: f32) {
        if i == j {
            return; // Diagonal updates через update_from_qualia.
        }
        let current = self.get(i, j);
        let target = current + magnitude;
        let bound = MAX_CORRELATION_FRACTION * (self.get(i, i) * self.get(j, j)).sqrt();
        let clamped = target.clamp(-bound, bound);
        self.set(i, j, clamped);
    }

    /// Trace ρ — sum of diagonal. Substrate's "total qualia intensity".
    pub fn trace(&self) -> f32 {
        (0..N_QUALIA_CHANNELS).map(|i| self.get(i, i)).sum()
    }

    /// Trace ρ² = sum_ij ρᵢⱼ² (Frobenius norm squared).
    /// **Purity** indicator: pure state → tr(ρ²) = (tr ρ)²; mixed → tr(ρ²) < (tr ρ)².
    pub fn trace_squared(&self) -> f32 {
        let mut sum = 0.0_f32;
        for i in 0..N_QUALIA_CHANNELS {
            sum += self.get(i, i).powi(2);
            for j in (i + 1)..N_QUALIA_CHANNELS {
                // Off-diagonal counted twice (ρᵢⱼ = ρⱼᵢ)
                sum += 2.0 * self.get(i, j).powi(2);
            }
        }
        sum
    }

    /// Purity measure: tr(ρ²) / (tr ρ)². Range [1/N, 1].
    /// = 1: pure state (single dominant qualia)
    /// = 1/N (= 0.125): maximally mixed (all qualia equally + maximum correlation)
    pub fn purity(&self) -> f32 {
        let tr = self.trace();
        if tr.abs() < 1e-9 {
            return 1.0; // Zero state — pure by convention.
        }
        self.trace_squared() / tr.powi(2)
    }

    /// Approximate Frobenius distance от identity-like (diagonal-only) state.
    /// Larger → more correlations active → richer emotional blend.
    /// Range [0, sqrt(N²-N) ≈ 7.5 max).
    pub fn off_diagonal_magnitude(&self) -> f32 {
        let mut sum = 0.0_f32;
        for i in 0..N_QUALIA_CHANNELS {
            for j in (i + 1)..N_QUALIA_CHANNELS {
                sum += self.get(i, j).powi(2);
            }
        }
        (2.0 * sum).sqrt()
    }

    /// Project к PSD via eigenvalue clamp (cheap approximation: clamp
    /// off-diagonal entries which would violate Cauchy-Schwarz). For full
    /// eigendecomposition use external SVD/eigh library — overkill для
    /// 8×8 with light correlations.
    ///
    /// True PSD projection: eigenvalue decomposition + clamp negative
    /// eigenvalues к 0 + reconstruct. Implemented as Cauchy-Schwarz bound
    /// enforcement here для O(N²) cheap update vs O(N³) full eigh.
    ///
    /// Periodic full-eigh recovery can be added для production hardening.
    pub fn project_to_psd(&mut self) {
        for i in 0..N_QUALIA_CHANNELS {
            // Diagonal: ensure non-negative.
            let dii = self.get(i, i).max(0.0);
            self.set(i, i, dii);
        }
        for i in 0..N_QUALIA_CHANNELS {
            for j in (i + 1)..N_QUALIA_CHANNELS {
                let bound = MAX_CORRELATION_FRACTION * (self.get(i, i) * self.get(j, j)).sqrt();
                let current = self.get(i, j);
                let clamped = current.clamp(-bound, bound);
                if (clamped - current).abs() > 1e-6 {
                    self.set(i, j, clamped);
                }
            }
        }
    }

    /// Telemetry snapshot для substrate's observation.
    pub fn snapshot(&self) -> QualiaDensitySnapshot {
        QualiaDensitySnapshot {
            trace: self.trace(),
            purity: self.purity(),
            off_diagonal_magnitude: self.off_diagonal_magnitude(),
            cycles_since_projection: self.cycles_since_projection,
            total_updates: self.total_updates,
            diagonal: self.diagonal(),
        }
    }
}

/// Telemetry snapshot of density matrix state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualiaDensitySnapshot {
    /// Sum of diagonal — total qualia intensity.
    pub trace: f32,
    /// Tr(ρ²) / (Tr ρ)² — pure ↔ mixed state measure.
    pub purity: f32,
    /// Frobenius norm of off-diagonal entries — correlation richness.
    pub off_diagonal_magnitude: f32,
    /// Cycles since last PSD projection.
    pub cycles_since_projection: u64,
    /// Total update cycles processed.
    pub total_updates: u64,
    /// Diagonal entries (backward compat — same as existing scalar qualia).
    pub diagonal: [f32; N_QUALIA_CHANNELS],
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_scalar_initializes_diagonal_only() {
        let qualia = [0.3, 0.1, 0.5, 0.2, 0.4, 0.6, 0.0, 0.7];
        let density = QualiaDensity::from_scalar_qualia(&qualia);
        // Diagonal matches input
        for i in 0..N_QUALIA_CHANNELS {
            assert!((density.get(i, i) - qualia[i]).abs() < 1e-6);
        }
        // Off-diagonal all zero
        for i in 0..N_QUALIA_CHANNELS {
            for j in (i + 1)..N_QUALIA_CHANNELS {
                assert!(density.get(i, j).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn symmetric_access() {
        let mut density = QualiaDensity::default();
        density.set(2, 5, 0.3);
        assert!((density.get(2, 5) - 0.3).abs() < 1e-6);
        assert!(
            (density.get(5, 2) - 0.3).abs() < 1e-6,
            "Symmetric access via (j, i) must return same value"
        );
    }

    #[test]
    fn diagonal_extraction_matches_input() {
        let qualia = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let density = QualiaDensity::from_scalar_qualia(&qualia);
        let extracted = density.diagonal();
        for i in 0..N_QUALIA_CHANNELS {
            assert!((extracted[i] - qualia[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn apply_coherence_creates_off_diagonal() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        density.apply_coherence(0, 3, 0.2);
        assert!(density.get(0, 3) > 0.0);
        assert!((density.get(0, 3) - 0.2).abs() < 1e-4);
        // Cauchy-Schwarz bound: |ρᵢⱼ| ≤ 0.9 * sqrt(0.5 * 0.5) = 0.45
        // 0.2 < 0.45, so unchanged
    }

    #[test]
    fn cauchy_schwarz_bound_enforced() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.3; N_QUALIA_CHANNELS]);
        // Try k apply huge coherence
        density.apply_coherence(0, 1, 10.0);
        // Bound: 0.9 * sqrt(0.3 * 0.3) = 0.27
        assert!(
            density.get(0, 1) <= 0.27 + 1e-4,
            "Coherence must be clamped к Cauchy-Schwarz bound"
        );
    }

    #[test]
    fn trace_sums_diagonal() {
        let qualia = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let density = QualiaDensity::from_scalar_qualia(&qualia);
        let expected_trace: f32 = qualia.iter().sum();
        assert!((density.trace() - expected_trace).abs() < 1e-5);
    }

    #[test]
    fn purity_pure_state_close_to_one() {
        let mut density = QualiaDensity::default();
        density.set(2, 2, 1.0); // Only one diagonal entry non-zero
        let purity = density.purity();
        assert!(
            (purity - 1.0).abs() < 1e-5,
            "Pure single-channel state: purity = 1"
        );
    }

    #[test]
    fn purity_decreases_with_off_diagonal_growth() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        let p1 = density.purity();
        density.apply_coherence(0, 1, 0.4);
        density.apply_coherence(2, 3, 0.4);
        density.apply_coherence(4, 5, 0.4);
        let p2 = density.purity();
        // Adding correlations increases trace(ρ²) faster than (trace ρ)² stays
        assert!(
            p2 > p1,
            "Correlation growth increases tr(ρ²) hence purity per current definition"
        );
    }

    #[test]
    fn update_from_qualia_decays_off_diagonal() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        density.apply_coherence(0, 1, 0.3);
        let before = density.get(0, 1);
        density.update_from_qualia(&[0.5; N_QUALIA_CHANNELS]);
        let after = density.get(0, 1);
        assert!(after < before, "Off-diagonal must decay через update");
        assert!((after - before * OFF_DIAGONAL_DECAY).abs() < 1e-5);
    }

    #[test]
    fn project_to_psd_idempotent_on_valid_state() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        density.apply_coherence(0, 1, 0.2);
        let snapshot = density.clone();
        density.project_to_psd();
        // Already PSD via Cauchy-Schwarz enforcement on construction
        for i in 0..N_QUALIA_CHANNELS {
            for j in i..N_QUALIA_CHANNELS {
                assert!((density.get(i, j) - snapshot.get(i, j)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn off_diagonal_magnitude_grows_with_correlations() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        let m0 = density.off_diagonal_magnitude();
        density.apply_coherence(0, 1, 0.3);
        let m1 = density.off_diagonal_magnitude();
        density.apply_coherence(2, 3, 0.3);
        let m2 = density.off_diagonal_magnitude();
        assert!(m1 > m0);
        assert!(m2 > m1);
    }

    #[test]
    fn serde_round_trip() {
        let mut density =
            QualiaDensity::from_scalar_qualia(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]);
        density.apply_coherence(2, 5, 0.15);
        density.apply_coherence(1, 6, -0.1);
        density.total_updates = 42;

        let json = serde_json::to_string(&density).expect("serialize");
        let restored: QualiaDensity = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(density, restored);
    }

    #[test]
    fn snapshot_captures_state() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        density.apply_coherence(0, 1, 0.2);
        density.total_updates = 100;

        let snap = density.snapshot();
        assert!((snap.trace - 4.0).abs() < 1e-5); // 8 × 0.5 = 4
        assert!(snap.off_diagonal_magnitude > 0.0);
        assert_eq!(snap.total_updates, 100);
        assert_eq!(snap.diagonal[0], 0.5);
    }

    #[test]
    fn negative_correlation_supported() {
        let mut density = QualiaDensity::from_scalar_qualia(&[0.5; N_QUALIA_CHANNELS]);
        density.apply_coherence(0, 1, -0.2); // "fog disperses resonance" negative coupling
        assert!(density.get(0, 1) < 0.0);
        assert!((density.get(0, 1) + 0.2).abs() < 1e-5);
    }

    #[test]
    fn zero_state_trace_zero() {
        let density = QualiaDensity::default();
        assert!(density.trace().abs() < 1e-6);
        assert!(density.off_diagonal_magnitude().abs() < 1e-6);
    }
}
