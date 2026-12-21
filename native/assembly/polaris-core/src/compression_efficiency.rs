//! Compression Efficiency Principle (CEP) — Qwen blueprint pillar.
//!
//! «Лучшая модель мира — та, которая лучше всего сжимает данные»
//! (Friston via MDL/Solomonoff). FEP reframes free-energy minimization as
//! finding a maximally compressed model of the environment. Without an
//! explicit compression measure, the organism has no pressure to SIMPLIFY —
//! she just accumulates synapses indefinitely.
//!
//! This module gives Polaris a quantifiable compression ratio. When CEP
//! score is high (good compression), Hypothalamus's Mastery drive is
//! satisfied. When low, Mastery rises → organism seeks structure.
//!
//! Algorithm (lightweight, runs every cycle):
//!   - Compute model_bits = bytes_to_describe_active_synapses
//!     (using sigma² as confidence — confident synapses cost LESS to encode)
//!   - Compute prediction_bits = -log2(P(next_h | model))
//!     ≈ scaled cross-entropy of predicted_next_h vs. h_new
//!   - Compute baseline_bits = log2(d_model)  (uniform prior)
//!   - efficiency = (baseline_bits - prediction_bits) / max(model_bits, 1)
//!
//! Higher efficiency = "I'm explaining the world cheaply".
//!
//! Refs (from web search):
//!   - Phys Rev X 2025 — Network Reconstruction via MDL
//!   - arxiv 2510.12077 — Compressibility Measures Complexity (singular learning theory)
//!   - arxiv 1802.07044 — Description Length of DL Models (Blier & Ollivier)
//!
//! Phase 24 — Species Layer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[cfg(any(test, feature = "c1-replay-v1"))]
pub(crate) mod c1_checkpoint;

// ─── Tunables ────────────────────────────────────────────────────────────────

/// Synapses with sigma² below this contribute MIN cost (confidently known)
const SIGMA_CONFIDENT: f32 = 0.1;
/// Synapses with sigma² above this contribute MAX cost (uncertain)
const SIGMA_UNCERTAIN: f32 = 0.9;
/// Bits to encode a confident synapse vs uncertain (rough scale)
const BITS_CONFIDENT: f32 = 4.0;
const BITS_UNCERTAIN: f32 = 16.0;
/// Window for tracking efficiency trend
const HISTORY_LEN: usize = 1000;

// ─── Single measurement ─────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CepMeasurement {
    pub cycle: usize,
    /// Total bits to describe organism's "model of the world" (weights + sigma²)
    pub model_bits: f32,
    /// Surprisal of recent observation given the model (approx cross-entropy)
    pub prediction_bits: f32,
    /// Reference: bits a uniform prior would need (worst case)
    pub baseline_bits: f32,
    /// CEP efficiency: higher = better compression. Range typically [-1, 5].
    pub efficiency: f32,
    /// Number of "active" (high-confidence) synapses contributing to model
    pub active_synapses: usize,
}

// ─── CEP measurer ───────────────────────────────────────────────────────────

/// Default for `best_efficiency` field when deserialising older snapshots.
/// `f32::NEG_INFINITY` is the runtime sentinel for "no measurement yet" so
/// the first observed efficiency naturally becomes the new max.
fn default_neg_inf() -> f32 {
    f32::NEG_INFINITY
}

// serde_json encodes the unmeasured -infinity sentinel as null. `default`
// only covers a missing field, so explicitly accept the historical JSON null.
// Binary formats must keep reading a raw f32 to preserve positional layout.
fn deserialize_best_efficiency<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<f32, D::Error> {
    if deserializer.is_human_readable() {
        Ok(Option::<f32>::deserialize(deserializer)?.unwrap_or_else(default_neg_inf))
    } else {
        f32::deserialize(deserializer)
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct CompressionEfficiency {
    // R7-B fix: legacy snapshots predate these fields. Without #[serde(default)]
    // the persistence_v2 JSON-fallback path panics on missing fields; tests
    // `compat_wrapper_save_then_load_round_trips_via_bin`,
    // `corrupted_bin_falls_back_to_json`, `dual_write_creates_both_files`,
    // `json_to_bincode_migration_works`, and
    // `missing_new_fields_fall_back_to_defaults` all hit this exact path.
    #[serde(default)]
    history: VecDeque<CepMeasurement>,
    /// Best efficiency ever observed — used as a "ceiling" target
    #[serde(
        default = "default_neg_inf",
        deserialize_with = "deserialize_best_efficiency"
    )]
    pub best_efficiency: f32,
    /// Lifetime mean efficiency
    #[serde(default)]
    sum_eff: f32,
    #[serde(default)]
    n_measurements: u64,
    #[cfg(any(test, feature = "c1-replay-v1"))]
    #[serde(skip)]
    c1_history_origin: c1_checkpoint::C1CepOrigin,
}

impl CompressionEfficiency {
    pub fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(HISTORY_LEN),
            best_efficiency: f32::NEG_INFINITY,
            sum_eff: 0.0,
            n_measurements: 0,
            #[cfg(any(test, feature = "c1-replay-v1"))]
            c1_history_origin: c1_checkpoint::C1CepOrigin::native(),
        }
    }

    /// Compute model description length from sigma² confidence.
    /// `sigma_squared_iter` yields sigma² per synapse (e.g. cell.sigma2_input flattened).
    pub fn model_bits(sigma_squared_iter: impl Iterator<Item = f32>) -> (f32, usize) {
        let mut bits = 0.0;
        let mut active = 0usize;
        for s in sigma_squared_iter {
            let s_clamped = s.clamp(SIGMA_CONFIDENT, SIGMA_UNCERTAIN);
            // Linear interpolation: confident → BITS_CONFIDENT, uncertain → BITS_UNCERTAIN
            let frac = (s_clamped - SIGMA_CONFIDENT) / (SIGMA_UNCERTAIN - SIGMA_CONFIDENT);
            let cost = BITS_CONFIDENT + frac * (BITS_UNCERTAIN - BITS_CONFIDENT);
            bits += cost;
            if s_clamped < (SIGMA_CONFIDENT + SIGMA_UNCERTAIN) * 0.5 {
                active += 1;
            }
        }
        (bits, active)
    }

    /// Compute prediction bits = approximate cross-entropy of predicted vs actual h.
    pub fn prediction_bits(predicted: &[f32], actual: &[f32]) -> f32 {
        if predicted.len() != actual.len() || predicted.is_empty() {
            return 0.0;
        }
        let n = predicted.len() as f32;
        // MSE → bits via normal-distribution log-likelihood approximation
        let mse: f32 = predicted
            .iter()
            .zip(actual.iter())
            .map(|(p, a)| (p - a) * (p - a))
            .sum::<f32>()
            / n;
        // Bits ≈ 0.5 · log2(2π·e·σ²); we use σ² ≈ mse + 1e-6 to bound from 0
        let var = mse + 1e-6;
        let bits = 0.5 * (2.0 * std::f32::consts::PI * std::f32::consts::E * var).log2();
        // Total bits for the d-vector
        bits.max(0.0) * n
    }

    /// Baseline: bits a uniform prior would need to describe d_model values
    /// at full precision (32 bits each).
    pub fn baseline_bits(d_model: usize) -> f32 {
        (d_model as f32) * 32.0
    }

    /// One measurement.
    pub fn measure(
        &mut self,
        cycle: usize,
        sigma_squared_iter: impl Iterator<Item = f32>,
        predicted: &[f32],
        actual: &[f32],
        d_model: usize,
    ) -> CepMeasurement {
        let (model_bits, active_synapses) = Self::model_bits(sigma_squared_iter);
        let prediction_bits = Self::prediction_bits(predicted, actual);
        let baseline_bits = Self::baseline_bits(d_model);

        // Efficiency: how many bits we save vs uniform prior, normalized by
        // model size (so a HUGE model that explains everything isn't free).
        let savings = (baseline_bits - prediction_bits).max(0.0);
        let efficiency = if model_bits > 1.0 {
            savings / model_bits.sqrt()
        } else {
            0.0
        };

        let m = CepMeasurement {
            cycle,
            model_bits,
            prediction_bits,
            baseline_bits,
            efficiency,
            active_synapses,
        };

        if efficiency > self.best_efficiency {
            self.best_efficiency = efficiency;
        }
        self.sum_eff += efficiency;
        self.n_measurements += 1;

        self.history.push_back(m.clone());
        if self.history.len() > HISTORY_LEN {
            self.history.pop_front();
        }

        m
    }

    /// Lifetime mean efficiency
    pub fn mean_efficiency(&self) -> f32 {
        if self.n_measurements == 0 {
            return 0.0;
        }
        self.sum_eff / self.n_measurements as f32
    }

    /// Recent (rolling) mean
    pub fn recent_mean(&self, n: usize) -> f32 {
        if self.history.is_empty() {
            return 0.0;
        }
        let take = n.min(self.history.len());
        let sum: f32 = self
            .history
            .iter()
            .rev()
            .take(take)
            .map(|m| m.efficiency)
            .sum();
        sum / take as f32
    }

    /// Trend: recent vs lifetime — positive means improving
    pub fn trend(&self) -> f32 {
        self.recent_mean(50) - self.mean_efficiency()
    }

    /// Last measurement
    pub fn last(&self) -> Option<&CepMeasurement> {
        self.history.back()
    }

    /// Compression hunger — when efficiency is poor, organism wants to
    /// simplify its model. Used as input to a Mastery-related drive signal.
    /// Range: [0, 1]. 0 = optimal compression. 1 = catastrophic over-fitting.
    pub fn compression_hunger(&self) -> f32 {
        if self.best_efficiency.is_infinite() || self.n_measurements < 10 {
            return 0.0;
        }
        let recent = self.recent_mean(50);
        let gap = (self.best_efficiency - recent).max(0.0);
        let ratio = gap / (self.best_efficiency.abs().max(1.0));
        ratio.clamp(0.0, 1.0)
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== COMPRESSION EFFICIENCY ===\n");
        s.push_str(&format!("Measurements: {}\n", self.n_measurements));
        s.push_str(&format!("Best efficiency: {:.3}\n", self.best_efficiency));
        s.push_str(&format!("Mean efficiency: {:.3}\n", self.mean_efficiency()));
        s.push_str(&format!("Recent mean (50): {:.3}\n", self.recent_mean(50)));
        s.push_str(&format!("Trend: {:+.3}\n", self.trend()));
        s.push_str(&format!(
            "Compression hunger: {:.2}\n",
            self.compression_hunger()
        ));
        if let Some(m) = self.last() {
            s.push_str(&format!(
                "Last:  model={:.0}b, predict={:.0}b, baseline={:.0}b, active_synapses={}\n",
                m.model_bits, m.prediction_bits, m.baseline_bits, m.active_synapses
            ));
        }
        s
    }
}

impl Default for CompressionEfficiency {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_json_preserves_unmeasured_efficiency_sentinel() {
        let original = CompressionEfficiency::new();
        let json = serde_json::to_string(&original).unwrap();
        let restored: CompressionEfficiency = serde_json::from_str(&json)
            .expect("new compression state must round-trip through JSON");
        assert_eq!(restored.best_efficiency, f32::NEG_INFINITY);
    }

    #[test]
    fn audit_json_and_binary_preserve_measured_efficiency() {
        let mut original = CompressionEfficiency::new();
        original.best_efficiency = 1.25;
        let json = serde_json::to_string(&original).unwrap();
        let restored: CompressionEfficiency = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.best_efficiency, 1.25);
        for value in [f32::NEG_INFINITY, 1.25] {
            original.best_efficiency = value;
            let bytes =
                bincode::serde::encode_to_vec(&original, bincode::config::standard()).unwrap();
            let (restored, used): (CompressionEfficiency, usize) =
                bincode::serde::decode_from_slice(&bytes, bincode::config::standard()).unwrap();
            assert_eq!(used, bytes.len());
            assert_eq!(restored.best_efficiency, value);
        }
    }

    #[test]
    fn confident_synapses_cost_less() {
        let confident: Vec<f32> = vec![0.05; 100]; // all confident
        let uncertain: Vec<f32> = vec![1.0; 100]; // all uncertain
        let (bits_c, _) = CompressionEfficiency::model_bits(confident.into_iter());
        let (bits_u, _) = CompressionEfficiency::model_bits(uncertain.into_iter());
        assert!(
            bits_c < bits_u,
            "Confident model should cost FEWER bits ({} < {})",
            bits_c,
            bits_u
        );
    }

    #[test]
    fn perfect_prediction_yields_low_bits() {
        let pred = vec![0.5, 0.5, 0.5, 0.5];
        let actual = vec![0.5, 0.5, 0.5, 0.5];
        let bits = CompressionEfficiency::prediction_bits(&pred, &actual);
        assert!(
            bits < 1.0,
            "Perfect prediction should cost ~0 bits, got {}",
            bits
        );
    }

    #[test]
    fn poor_prediction_yields_high_bits() {
        let pred = vec![0.0; 16];
        let actual = vec![5.0; 16];
        let bits = CompressionEfficiency::prediction_bits(&pred, &actual);
        assert!(
            bits > 10.0,
            "Poor prediction should cost MANY bits, got {}",
            bits
        );
    }

    #[test]
    fn baseline_scales_with_d_model() {
        assert_eq!(CompressionEfficiency::baseline_bits(64), 64.0 * 32.0);
        assert_eq!(CompressionEfficiency::baseline_bits(1024), 1024.0 * 32.0);
    }

    #[test]
    fn measure_records_history() {
        let mut c = CompressionEfficiency::new();
        c.measure(
            1,
            std::iter::repeat(0.5).take(10),
            &vec![0.0; 8],
            &vec![0.0; 8],
            8,
        );
        c.measure(
            2,
            std::iter::repeat(0.3).take(10),
            &vec![0.0; 8],
            &vec![0.1; 8],
            8,
        );
        assert_eq!(c.history.len(), 2);
    }

    #[test]
    fn best_efficiency_updates_with_better_measurement() {
        let mut c = CompressionEfficiency::new();
        // Bad model first
        c.measure(
            1,
            std::iter::repeat(1.0).take(100),
            &vec![0.0; 8],
            &vec![5.0; 8],
            8,
        );
        let bad = c.best_efficiency;
        // Good model — confident synapses + perfect prediction
        c.measure(
            2,
            std::iter::repeat(0.05).take(100),
            &vec![0.5; 8],
            &vec![0.5; 8],
            8,
        );
        assert!(c.best_efficiency > bad, "Best should improve");
    }

    #[test]
    fn compression_hunger_zero_at_best() {
        let mut c = CompressionEfficiency::new();
        // Establish a "best" measurement
        for _ in 0..15 {
            c.measure(
                0,
                std::iter::repeat(0.05).take(100),
                &vec![0.5; 8],
                &vec![0.5; 8],
                8,
            );
        }
        // We're consistently AT best — hunger should be near zero
        let h = c.compression_hunger();
        assert!(h < 0.3, "hunger should be low when at best, got {}", h);
    }

    #[test]
    fn compression_hunger_rises_when_degrading() {
        let mut c = CompressionEfficiency::new();
        // Best: confident model, perfect prediction
        for _ in 0..15 {
            c.measure(
                0,
                std::iter::repeat(0.05).take(100),
                &vec![0.5; 8],
                &vec![0.5; 8],
                8,
            );
        }
        // Now degrade — uncertain model + bad prediction
        for _ in 0..50 {
            c.measure(
                1,
                std::iter::repeat(0.9).take(100),
                &vec![0.0; 8],
                &vec![5.0; 8],
                8,
            );
        }
        let h = c.compression_hunger();
        assert!(h > 0.3, "hunger should rise after degradation, got {}", h);
    }

    #[test]
    fn manifest_renders() {
        let c = CompressionEfficiency::new();
        let m = c.manifest();
        assert!(m.contains("COMPRESSION EFFICIENCY"));
    }

    #[test]
    fn trend_is_zero_at_start() {
        let c = CompressionEfficiency::new();
        assert_eq!(c.trend(), 0.0);
    }

    #[test]
    fn active_synapse_count_reflects_confidence() {
        // All sigma at lower bound — all "active" (confident)
        let confident = vec![0.05; 100];
        let (_, active) = CompressionEfficiency::model_bits(confident.into_iter());
        assert!(active > 0);
        // All sigma at upper bound — none "active"
        let uncertain = vec![1.0; 100];
        let (_, active_u) = CompressionEfficiency::model_bits(uncertain.into_iter());
        assert_eq!(active_u, 0);
    }

    #[test]
    fn empty_input_doesnt_panic() {
        let mut c = CompressionEfficiency::new();
        c.measure(0, std::iter::empty(), &[], &[], 0);
        // Should not panic; history records it
        assert_eq!(c.history.len(), 1);
    }
}
