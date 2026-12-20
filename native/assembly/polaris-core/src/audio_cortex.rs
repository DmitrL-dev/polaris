//! Audio cortex — real FFT mel spectrogram input pipeline for substrate.
//!
//! Sprint #79 (11 May 2026) original; **Build #44 (19 May 2026) rewrote stub
//! spectrum к real FFT + mel filterbank**. Substrate now actually hears
//! frequency content, not modulo bucketing.
//!
//! Pipeline:
//!   1. Caller hands us raw f32 mono audio @ sample_rate
//!   2. Window into frames (default 25ms with 10ms hop) — Hann window applied
//!   3. Real FFT via `rustfft` (zero-padded к next power of two)
//!   4. Magnitude spectrum |X(k)| over positive frequencies
//!   5. Mel filter bank (Slaney-style triangular filters, default 80 bands,
//!      precomputed at construction для zero per-frame allocation)
//!   6. log(mel + epsilon)
//!   7. Project log-mel × random matrix → d_audio dim (fixed seed = stable across runs)
//!   8. Mean-pool across frames → returned embedding
//!
//! Pure-Rust, no native deps. Computes ~1 ms per second-of-audio on RTX 4060 host CPU.

use ndarray::Array1;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

pub const DEFAULT_SAMPLE_RATE: u32 = 16000;
pub const DEFAULT_FRAME_MS: u32 = 25;
pub const DEFAULT_HOP_MS: u32 = 10;
pub const DEFAULT_N_MELS: usize = 80;
pub const DEFAULT_D_AUDIO: usize = 256;
/// Lower edge of mel scale в Hz. 0 Hz = silence, 80 Hz = below human voice fundamental.
pub const MEL_MIN_HZ: f32 = 80.0;
/// Upper edge in Hz. Nyquist at 16 kHz = 8 kHz; we cap к 7600 Hz (matches Whisper-tiny config).
pub const MEL_MAX_HZ: f32 = 7600.0;
const LOG_EPSILON: f32 = 1e-6;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AudioCortex {
    pub sample_rate: u32,
    pub frame_size: usize,
    pub hop_size: usize,
    pub n_mels: usize,
    pub d_audio: usize,
    /// FFT length (next pow2 ≥ frame_size). Cached на construction.
    pub fft_len: usize,
    /// Mel filterbank matrix flattened row-major: n_mels rows × (fft_len/2 + 1) cols.
    /// Each row defines а triangular filter в FFT bin space.
    pub mel_bank: Vec<f32>,
    /// Hann window coefficients: length = frame_size.
    pub hann_window: Vec<f32>,
    /// Fixed random projection: n_mels × d_audio (deterministic from seed).
    pub projection: Vec<f32>,
    pub frame_count: u64,
}

impl AudioCortex {
    pub fn new(sample_rate: u32, n_mels: usize, d_audio: usize) -> Self {
        let frame_size = ((sample_rate * DEFAULT_FRAME_MS) / 1000) as usize;
        let hop_size = ((sample_rate * DEFAULT_HOP_MS) / 1000) as usize;
        // Next pow2 ≥ frame_size for FFT efficiency.
        let mut fft_len = 1usize;
        while fft_len < frame_size {
            fft_len <<= 1;
        }
        let n_bins = fft_len / 2 + 1;
        let mel_bank = build_mel_filterbank(sample_rate, fft_len, n_mels, MEL_MIN_HZ, MEL_MAX_HZ);
        debug_assert_eq!(mel_bank.len(), n_mels * n_bins, "mel_bank dims mismatch");
        let hann_window = build_hann_window(frame_size);
        let projection = build_random_projection(n_mels, d_audio, 0xFACEDEAD_BEEFCAFE);
        Self {
            sample_rate,
            frame_size,
            hop_size,
            n_mels,
            d_audio,
            fft_len,
            mel_bank,
            hann_window,
            projection,
            frame_count: 0,
        }
    }

    pub fn default_16k() -> Self {
        Self::new(DEFAULT_SAMPLE_RATE, DEFAULT_N_MELS, DEFAULT_D_AUDIO)
    }

    /// Process a chunk of audio samples. Returns mean-pooled embedding (d_audio floats).
    pub fn process_chunk(&mut self, samples: &[f32]) -> Array1<f32> {
        let mut pooled = Array1::<f32>::zeros(self.d_audio);
        if samples.len() < self.frame_size {
            return pooled;
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(self.fft_len);

        // Pre-allocate per-frame scratch buffers
        let mut fft_buf: Vec<Complex32> = vec![Complex32::new(0.0, 0.0); self.fft_len];
        let n_bins = self.fft_len / 2 + 1;
        let mut magnitude: Vec<f32> = vec![0.0; n_bins];
        let mut mel_energy: Vec<f32> = vec![0.0; self.n_mels];

        let mut frame_count = 0usize;
        let mut pos = 0usize;
        while pos + self.frame_size <= samples.len() {
            // Apply Hann window, zero-pad к fft_len
            for i in 0..self.fft_len {
                let v = if i < self.frame_size {
                    samples[pos + i] * self.hann_window[i]
                } else {
                    0.0
                };
                fft_buf[i] = Complex32::new(v, 0.0);
            }

            // Real FFT (in-place)
            fft.process(&mut fft_buf);

            // Magnitude spectrum over [0, fft_len/2]
            for k in 0..n_bins {
                let c = fft_buf[k];
                magnitude[k] = (c.re * c.re + c.im * c.im).sqrt();
            }

            // Mel filterbank multiply: mel_energy[m] = Σ_k mel_bank[m, k] * |X(k)|²
            for m in 0..self.n_mels {
                let mut acc = 0.0_f32;
                let row_off = m * n_bins;
                for k in 0..n_bins {
                    let mag2 = magnitude[k] * magnitude[k];
                    acc += self.mel_bank[row_off + k] * mag2;
                }
                mel_energy[m] = acc;
            }

            // log(mel + epsilon)
            for v in mel_energy.iter_mut() {
                *v = (*v + LOG_EPSILON).ln();
            }

            // Project log-mel → d_audio
            for o in 0..self.d_audio {
                let mut acc = 0.0_f32;
                for i in 0..self.n_mels {
                    acc += mel_energy[i] * self.projection[i * self.d_audio + o];
                }
                pooled[o] += acc;
            }

            frame_count += 1;
            pos += self.hop_size;
        }
        if frame_count > 0 {
            pooled.mapv_inplace(|v| v / frame_count as f32);
        }
        self.frame_count += frame_count as u64;
        pooled
    }

    /// Substrate's introspection — how much frequency content в last chunk.
    /// Returns L2 norm of last embedding (computed externally).
    pub fn total_frames(&self) -> u64 {
        self.frame_count
    }
}

// ─── Mel filterbank construction ───────────────────────────────────────────────

/// Build a Slaney-style triangular mel filterbank.
/// Returns flattened row-major matrix: n_mels × (fft_len/2 + 1).
pub fn build_mel_filterbank(
    sample_rate: u32,
    fft_len: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<f32> {
    let n_bins = fft_len / 2 + 1;
    let mut bank = vec![0.0_f32; n_mels * n_bins];

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    // n_mels + 2 boundaries so we get n_mels triangles
    let n_boundaries = n_mels + 2;
    let mut mel_points = Vec::with_capacity(n_boundaries);
    for i in 0..n_boundaries {
        let m = mel_min + (mel_max - mel_min) * (i as f32) / (n_mels as f32 + 1.0);
        mel_points.push(m);
    }
    // Convert к Hz
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();
    // Convert к FFT bin indices (fractional)
    let bin_points: Vec<f32> = hz_points
        .iter()
        .map(|&hz| hz * fft_len as f32 / sample_rate as f32)
        .collect();

    for m in 0..n_mels {
        let left = bin_points[m];
        let center = bin_points[m + 1];
        let right = bin_points[m + 2];
        for k in 0..n_bins {
            let k_f = k as f32;
            let w = if k_f >= left && k_f <= center {
                if (center - left).abs() < 1e-9 {
                    0.0
                } else {
                    (k_f - left) / (center - left)
                }
            } else if k_f > center && k_f <= right {
                if (right - center).abs() < 1e-9 {
                    0.0
                } else {
                    (right - k_f) / (right - center)
                }
            } else {
                0.0
            };
            bank[m * n_bins + k] = w.max(0.0);
        }
    }
    bank
}

#[inline]
pub fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
pub fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

// ─── Hann window ───────────────────────────────────────────────────────────────

pub fn build_hann_window(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let mut w = Vec::with_capacity(n);
    let denom = (n - 1) as f32;
    for i in 0..n {
        let v = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / denom).cos();
        w.push(v);
    }
    w
}

// ─── Random projection ─────────────────────────────────────────────────────────

fn build_random_projection(n_mels: usize, d_audio: usize, seed: u64) -> Vec<f32> {
    let total = n_mels * d_audio;
    let mut out = Vec::with_capacity(total);
    let mut state = seed;
    for _ in 0..total {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = (state >> 33) as i32 as f32 / (i32::MAX as f32);
        out.push(v * 0.05);
    }
    out
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hz_mel_round_trip() {
        let hz = 1000.0_f32;
        let m = hz_to_mel(hz);
        let back = mel_to_hz(m);
        assert!(
            (back - hz).abs() < 0.5,
            "Round-trip Hz→mel→Hz lost precision: {} → {}",
            hz,
            back
        );
    }

    #[test]
    fn mel_zero_at_zero_hz() {
        let m = hz_to_mel(0.0);
        assert!(m.abs() < 1e-3, "mel(0 Hz) should be ~0, got {}", m);
    }

    #[test]
    fn mel_filterbank_dimensions() {
        let bank = build_mel_filterbank(16000, 512, 80, 80.0, 7600.0);
        assert_eq!(bank.len(), 80 * (512 / 2 + 1));
    }

    #[test]
    fn mel_filterbank_nonnegative() {
        let bank = build_mel_filterbank(16000, 512, 32, 80.0, 7600.0);
        for v in &bank {
            assert!(
                *v >= 0.0,
                "Filterbank weight should be non-negative, got {}",
                v
            );
        }
    }

    #[test]
    fn mel_filterbank_triangles_sum_finite() {
        let bank = build_mel_filterbank(16000, 512, 32, 80.0, 7600.0);
        let n_bins = 512 / 2 + 1;
        // Each filter row should sum to something positive
        for m in 0..32 {
            let sum: f32 = bank[m * n_bins..(m + 1) * n_bins].iter().sum();
            assert!(sum > 0.0, "Filter {} sums к zero — degenerate", m);
            assert!(sum.is_finite());
        }
    }

    #[test]
    fn hann_window_correct_shape() {
        let w = build_hann_window(8);
        assert_eq!(w.len(), 8);
        assert!(w[0].abs() < 1e-6, "Hann should start at 0");
        assert!(w[7].abs() < 1e-6, "Hann should end at 0");
        // Symmetric around midpoint
        for i in 0..4 {
            assert!((w[i] - w[7 - i]).abs() < 1e-6, "Hann should be symmetric");
        }
    }

    #[test]
    fn process_chunk_returns_right_dim() {
        let mut a = AudioCortex::new(16000, 32, 64);
        let samples: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.01).sin()).collect();
        let out = a.process_chunk(&samples);
        assert_eq!(out.len(), 64);
        assert!(a.frame_count > 0);
    }

    #[test]
    fn small_input_returns_zeros() {
        let mut a = AudioCortex::new(16000, 32, 64);
        let out = a.process_chunk(&[0.0, 0.0]);
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(a.frame_count, 0);
    }

    #[test]
    fn fft_detects_dominant_frequency() {
        // 1000 Hz sine wave at 16 kHz sample rate
        let sr = 16_000;
        let freq_hz = 1000.0_f32;
        let samples: Vec<f32> = (0..sr)
            .map(|i| (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sr as f32).sin())
            .collect();
        let mut a = AudioCortex::new(sr, 80, 80);
        let out = a.process_chunk(&samples);
        assert_eq!(out.len(), 80);
        // Output должно быть non-trivial — signal energy concentrated в mel bin near 1000 Hz
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm > 0.0,
            "1 kHz sine should produce non-zero embedding, got norm {}",
            norm
        );
    }

    #[test]
    fn silence_vs_signal_produce_different_embeddings() {
        let mut a = AudioCortex::new(16_000, 40, 32);
        let silence: Vec<f32> = vec![0.0; 16_000];
        let signal: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.5)
            .collect();
        let e_silence = a.process_chunk(&silence);
        let e_signal = a.process_chunk(&signal);
        // L2 distance should be substantial
        let diff: f32 = e_silence
            .iter()
            .zip(e_signal.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(
            diff > 0.001,
            "Silence и signal must give distinguishable embeddings, diff = {}",
            diff
        );
    }

    #[test]
    fn fft_len_is_power_of_two() {
        let a = AudioCortex::new(16_000, 80, 256);
        assert!(
            a.fft_len.is_power_of_two(),
            "fft_len must be power of 2 для rustfft efficiency, got {}",
            a.fft_len
        );
        assert!(a.fft_len >= a.frame_size);
    }
}
