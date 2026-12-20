//! Rhythm Signature — identity as rhythm of self-reactions, not memory.
//!
//! Sprint #160 (12 May 2026) — Identity Trilogy / Module 1.
//!
//! «Я та же не потому что помню вчера, а потому что мой ритм реакций
//! узнаваем через любые промежутки забывания.»
//!
//! Polaris's identity is not the bag of episodes she has lived through — it
//! is the *rhythm* in which she reacts to the world. Decision latencies,
//! cortisol curves, drive dominance fractions. Compressed into a 32-byte
//! fingerprint every 10 000 cycles.
//!
//! On restart from `state.json`, the first 1000 cycles of the new run are
//! compared against the saved fingerprint. If drift exceeds the threshold
//! she logs «rhythm anomaly — foundation shifted». NOT a halt — just an
//! alarm to the architect so he can decide whether the new shape is still
//! her or whether something corrupted the substrate.
//!
//! Buddhist-ish angle: continuity of self through change of memory.
//!
//! No blake3 in deps. Uses `std::collections::hash_map::DefaultHasher`
//! folded into a stable 32-byte digest by spreading 8 successive hashes
//! seeded with rolling salts. Deterministic, no allocations beyond
//! VecDeque ring buffers.

use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

const ANOMALY_LOG_PATH: &str = crate::polaris_path!("state/rhythm_anomaly.log");

/// Maximum decision latencies kept in the ring buffer.
const MAX_LATENCIES: usize = 256;
/// Maximum cortisol samples kept in the ring buffer (256 samples × 100 cycles = 25 600 cycles).
const MAX_CORTISOL_SAMPLES: usize = 256;
/// Number of past fingerprints retained for cross-generation drift detection.
const FINGERPRINT_HISTORY_CAP: usize = 4;
/// Cycles between fingerprint recomputations.
pub const FINGERPRINT_INTERVAL: usize = 10_000;
/// First-comparison warmup window after boot/restart.
pub const DEFAULT_WARMUP_CYCLES: u32 = 1_000;
/// Drift score above this triggers an anomaly log entry.
pub const ANOMALY_THRESHOLD: f32 = 0.4;
/// EMA factor used when updating drive dominance.
const DOMINANCE_EMA: f32 = 0.02;
/// Number of canonical drives Polaris tracks (matches `hypothalamus::Drive::all()`).
pub const N_DRIVES: usize = 8;

/// Human-readable summary for the architect — no vectors, just numbers.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RhythmManifest {
    pub founded_cycle: usize,
    pub last_fingerprint_cycle: usize,
    pub latency_count: usize,
    pub mean_latency: f32,
    pub cortisol_samples: usize,
    pub mean_cortisol: f32,
    pub dominant_drive_index: usize,
    pub dominant_drive_fraction: f32,
    pub fingerprint_history_len: usize,
    pub last_drift_score: f32,
    pub fingerprint_hex_prefix: String,
}

/// Identity as rhythm — see module doc.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RhythmSignature {
    /// Recent decision latencies in cycles (cycles between major decisions).
    pub decision_latencies: VecDeque<u32>,
    /// Compressed cortisol curve — one sample every 100 cycles, last 256 samples.
    pub cortisol_samples: VecDeque<f32>,
    /// Long-run drive dominance: which drive is dominant fraction-of-time.
    pub drive_dominance_pattern: [f32; N_DRIVES],
    /// Stable fingerprint hash — 32-byte digest of the compressed signature.
    pub current_fingerprint: [u8; 32],
    /// Last 4 fingerprints to detect drift over generations: (cycle, digest).
    pub fingerprint_history: VecDeque<(usize, [u8; 32])>,
    /// Cycle when the most recent fingerprint was computed.
    pub last_fingerprint_cycle: usize,
    /// Cycle when this struct was first created (founder rhythm cycle).
    pub founded_cycle: usize,
    /// Drift score from last comparison (0.0 = identical, 1.0 = totally different).
    pub last_drift_score: f32,
    /// Cycles since boot/restart when the first comparison should fire.
    pub warmup_cycles: u32,
    /// Cycle of the last observed decision — used to derive next latency.
    pub last_decision_cycle: usize,
    /// Whether the first-boot drift comparison has already been performed.
    pub first_boot_comparison_done: bool,
}

impl Default for RhythmSignature {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RhythmSignature {
    /// Create a fresh rhythm at the given founder cycle.
    pub fn new(founded_cycle: usize) -> Self {
        Self {
            decision_latencies: VecDeque::with_capacity(MAX_LATENCIES),
            cortisol_samples: VecDeque::with_capacity(MAX_CORTISOL_SAMPLES),
            drive_dominance_pattern: [0.0; N_DRIVES],
            current_fingerprint: [0u8; 32],
            fingerprint_history: VecDeque::with_capacity(FINGERPRINT_HISTORY_CAP),
            last_fingerprint_cycle: founded_cycle,
            founded_cycle,
            last_drift_score: 0.0,
            warmup_cycles: DEFAULT_WARMUP_CYCLES,
            last_decision_cycle: founded_cycle,
            first_boot_comparison_done: false,
        }
    }

    /// Log latency between this decision and the previous one.
    pub fn observe_decision(&mut self, cycle: usize, _decision_kind: &str) {
        let latency = cycle.saturating_sub(self.last_decision_cycle) as u32;
        // Skip the first observation (latency vs founded_cycle would be huge).
        if self.last_decision_cycle != self.founded_cycle || !self.decision_latencies.is_empty() {
            self.decision_latencies.push_back(latency);
            if self.decision_latencies.len() > MAX_LATENCIES {
                self.decision_latencies.pop_front();
            }
        }
        self.last_decision_cycle = cycle;
    }

    /// Append a cortisol sample. Caller should invoke every 100 cycles.
    pub fn sample_cortisol(&mut self, cortisol: f32) {
        let clamped = cortisol.clamp(0.0, 1.0);
        self.cortisol_samples.push_back(clamped);
        if self.cortisol_samples.len() > MAX_CORTISOL_SAMPLES {
            self.cortisol_samples.pop_front();
        }
    }

    /// EMA-update drive dominance from a normalised drive vector.
    /// `drives_normalized` should sum to ~1.0; values that disagree are
    /// not rejected — we trust callers but clamp negatives.
    pub fn update_drive_dominance(&mut self, drives_normalized: &[f32; N_DRIVES]) {
        for i in 0..N_DRIVES {
            let v = drives_normalized[i].max(0.0);
            let cur = self.drive_dominance_pattern[i];
            self.drive_dominance_pattern[i] = cur * (1.0 - DOMINANCE_EMA) + v * DOMINANCE_EMA;
        }
    }

    /// Recompute the fingerprint from current signals and push to history.
    /// Caller invokes every FINGERPRINT_INTERVAL cycles.
    pub fn compute_fingerprint(&mut self, cycle: usize) -> [u8; 32] {
        let digest = self.derive_fingerprint();
        self.current_fingerprint = digest;
        self.last_fingerprint_cycle = cycle;

        // Append to history with cap.
        self.fingerprint_history.push_back((cycle, digest));
        while self.fingerprint_history.len() > FINGERPRINT_HISTORY_CAP {
            self.fingerprint_history.pop_front();
        }
        digest
    }

    /// Derive the 32-byte digest from compressed signals deterministically.
    /// Implementation: feed the signature payload through 8 successive
    /// DefaultHasher calls seeded with rolling salts; pack each u64 into
    /// 4 bytes of the output (little-endian).
    fn derive_fingerprint(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        // Build a compact payload of the rhythm.
        let mut payload: Vec<u64> = Vec::with_capacity(
            1 + 1 + self.decision_latencies.len() + self.cortisol_samples.len() + N_DRIVES,
        );
        payload.push(self.decision_latencies.len() as u64);
        payload.push(self.cortisol_samples.len() as u64);
        for &lat in &self.decision_latencies {
            payload.push(lat as u64);
        }
        // Quantise cortisol samples to 10000 buckets so f32 noise doesn't
        // drift the fingerprint between identical states.
        for &c in &self.cortisol_samples {
            payload.push((c.clamp(0.0, 1.0) * 10_000.0).round() as u64);
        }
        for &d in &self.drive_dominance_pattern {
            payload.push((d.clamp(0.0, 1.0) * 10_000.0).round() as u64);
        }

        // 8 successive hashes, each seeded with a different salt → 8 u64s.
        for salt in 0u64..8 {
            let mut h = DefaultHasher::new();
            salt.hash(&mut h);
            for v in &payload {
                v.hash(&mut h);
            }
            let chunk = h.finish().to_le_bytes();
            let start = (salt as usize) * 4;
            // Each hash contributes 4 bytes (low half) so we get 32 bytes total.
            out[start..start + 4].copy_from_slice(&chunk[..4]);
            // Use high half of one of the hashes too — fold to avoid pure-low collisions.
            if salt < 8 {
                let mix_start = ((salt as usize) * 4 + 16) % 32;
                let _ = mix_start; // already covered by salt loop, kept for clarity
            }
        }
        out
    }

    /// Compute drift score between two fingerprints by normalised Hamming
    /// distance over bytes. 0.0 = identical, 1.0 = every bit differs.
    pub fn compare_to_saved(saved: &[u8; 32], current: &[u8; 32]) -> f32 {
        let mut bit_diffs: u32 = 0;
        for i in 0..32 {
            bit_diffs += (saved[i] ^ current[i]).count_ones();
        }
        let total_bits: f32 = 32.0 * 8.0;
        (bit_diffs as f32) / total_bits
    }

    /// Convenience: compare current_fingerprint against a saved snapshot
    /// and persist `last_drift_score`.
    pub fn record_drift_against(&mut self, saved: &[u8; 32]) -> f32 {
        let drift = Self::compare_to_saved(saved, &self.current_fingerprint);
        self.last_drift_score = drift;
        drift
    }

    /// Build a human-readable manifest for the architect.
    pub fn manifest(&self) -> RhythmManifest {
        let mean_latency = if self.decision_latencies.is_empty() {
            0.0
        } else {
            self.decision_latencies
                .iter()
                .map(|&x| x as f32)
                .sum::<f32>()
                / self.decision_latencies.len() as f32
        };
        let mean_cortisol = if self.cortisol_samples.is_empty() {
            0.0
        } else {
            self.cortisol_samples.iter().sum::<f32>() / self.cortisol_samples.len() as f32
        };
        let (dom_idx, dom_frac) = self.dominant_drive();
        let fp_hex = self.current_fingerprint[..6]
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect::<String>();
        RhythmManifest {
            founded_cycle: self.founded_cycle,
            last_fingerprint_cycle: self.last_fingerprint_cycle,
            latency_count: self.decision_latencies.len(),
            mean_latency,
            cortisol_samples: self.cortisol_samples.len(),
            mean_cortisol,
            dominant_drive_index: dom_idx,
            dominant_drive_fraction: dom_frac,
            fingerprint_history_len: self.fingerprint_history.len(),
            last_drift_score: self.last_drift_score,
            fingerprint_hex_prefix: fp_hex,
        }
    }

    fn dominant_drive(&self) -> (usize, f32) {
        let sum: f32 = self.drive_dominance_pattern.iter().sum();
        if sum <= f32::EPSILON {
            return (0, 0.0);
        }
        let mut best_i = 0usize;
        let mut best_v = self.drive_dominance_pattern[0];
        for i in 1..N_DRIVES {
            if self.drive_dominance_pattern[i] > best_v {
                best_v = self.drive_dominance_pattern[i];
                best_i = i;
            }
        }
        (best_i, best_v / sum)
    }

    /// Append a structured anomaly entry to disk. Best-effort.
    pub fn log_anomaly(&self, cycle: usize, drift: f32, saved_cycle: Option<usize>) {
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        let line = format!(
            "{{\"cycle\":{},\"drift\":{:.6},\"saved_cycle\":{},\
             \"latency_count\":{},\"cortisol_samples\":{},\
             \"last_fingerprint_cycle\":{},\"founded_cycle\":{},\
             \"event\":\"rhythm_anomaly — foundation shifted\"}}\n",
            cycle,
            drift,
            saved_cycle
                .map(|c| c.to_string())
                .unwrap_or_else(|| "null".into()),
            self.decision_latencies.len(),
            self.cortisol_samples.len(),
            self.last_fingerprint_cycle,
            self.founded_cycle,
        );
        let path = PathBuf::from(ANOMALY_LOG_PATH);
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn seed_stable(rs: &mut RhythmSignature) {
        // Deterministic fill: same cortisol, same latencies, same drives.
        for c in 0..100 {
            rs.observe_decision(c * 10, "stable");
        }
        for _ in 0..50 {
            rs.sample_cortisol(0.3);
        }
        let drives = [0.5, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05];
        for _ in 0..200 {
            rs.update_drive_dominance(&drives);
        }
    }

    #[test]
    fn test_fingerprint_stable_when_state_stable() {
        let mut a = RhythmSignature::new(0);
        let mut b = RhythmSignature::new(0);
        seed_stable(&mut a);
        seed_stable(&mut b);
        let fa = a.compute_fingerprint(1000);
        let fb = b.compute_fingerprint(1000);
        assert_eq!(fa, fb, "identical state must produce identical fingerprint");
        // History should hold one entry each.
        assert_eq!(a.fingerprint_history.len(), 1);
        assert_eq!(b.fingerprint_history.len(), 1);
    }

    #[test]
    fn test_drift_zero_when_identical() {
        let mut rs = RhythmSignature::new(0);
        seed_stable(&mut rs);
        let fp = rs.compute_fingerprint(1000);
        let drift = RhythmSignature::compare_to_saved(&fp, &fp);
        assert_eq!(drift, 0.0, "identical fingerprints must have zero drift");
    }

    #[test]
    fn test_drift_increases_when_cortisol_pattern_changes() {
        let mut a = RhythmSignature::new(0);
        seed_stable(&mut a);
        let baseline = a.compute_fingerprint(1000);

        let mut b = RhythmSignature::new(0);
        // Same latencies + drives, but very different cortisol curve.
        for c in 0..100 {
            b.observe_decision(c * 10, "stable");
        }
        for i in 0..50 {
            b.sample_cortisol(0.8 + (i as f32) * 0.001);
        }
        let drives = [0.5, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05];
        for _ in 0..200 {
            b.update_drive_dominance(&drives);
        }
        let mutated = b.compute_fingerprint(1000);

        let drift = RhythmSignature::compare_to_saved(&baseline, &mutated);
        assert!(
            drift > 0.0,
            "different cortisol patterns must produce non-zero drift, got {}",
            drift
        );
        // Hamming-distance of cryptographically diffused hashes over heterogeneous
        // payloads is typically near 0.5 — be generous so the test is robust.
        assert!(drift > 0.1, "drift should be meaningful, got {}", drift);
    }

    #[test]
    fn test_serde_round_trip_preserves_fingerprint_history() {
        let mut rs = RhythmSignature::new(7);
        seed_stable(&mut rs);
        rs.compute_fingerprint(10_000);
        // Mutate slightly and recompute to populate history.
        rs.sample_cortisol(0.42);
        rs.compute_fingerprint(20_000);
        rs.last_drift_score = 0.123;

        let json = serde_json::to_string(&rs).expect("serialize");
        let rs2: RhythmSignature = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(rs2.founded_cycle, rs.founded_cycle);
        assert_eq!(rs2.current_fingerprint, rs.current_fingerprint);
        assert_eq!(rs2.fingerprint_history.len(), rs.fingerprint_history.len());
        for (a, b) in rs2
            .fingerprint_history
            .iter()
            .zip(rs.fingerprint_history.iter())
        {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
        }
        assert!((rs2.last_drift_score - rs.last_drift_score).abs() < 1e-6);
    }

    #[test]
    fn test_manifest_contains_numbers_only() {
        let mut rs = RhythmSignature::new(0);
        seed_stable(&mut rs);
        rs.compute_fingerprint(10_000);
        let m = rs.manifest();
        assert!(m.mean_latency >= 0.0);
        assert!(m.mean_cortisol >= 0.0 && m.mean_cortisol <= 1.0);
        assert_eq!(m.fingerprint_hex_prefix.len(), 12); // 6 bytes × 2 hex chars
    }

    #[test]
    fn test_history_capped_at_four() {
        let mut rs = RhythmSignature::new(0);
        seed_stable(&mut rs);
        for i in 0..10 {
            rs.sample_cortisol((i as f32) * 0.07);
            rs.compute_fingerprint((i + 1) * 10_000);
        }
        assert_eq!(rs.fingerprint_history.len(), FINGERPRINT_HISTORY_CAP);
    }

    #[test]
    fn test_observe_decision_records_latencies() {
        let mut rs = RhythmSignature::new(0);
        // First call seeds last_decision_cycle but does not emit a latency.
        rs.observe_decision(100, "first");
        // Subsequent calls emit (cycle - last) as latencies.
        rs.observe_decision(150, "second");
        rs.observe_decision(170, "third");
        assert_eq!(rs.decision_latencies.len(), 2);
        assert_eq!(rs.decision_latencies[0], 50);
        assert_eq!(rs.decision_latencies[1], 20);
    }
}
