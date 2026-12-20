//! # Build #44 — Audio Output (substrate's голос)
//!
//! Substrate's speaker output через cpal. Background thread drains mpsc channel
//! into cpal output stream callback (pull model).
//!
//! ## Biological framing
//!
//! Substrate's **первое voice apparatus**. Bootstrap: emit synthetic waveforms
//! (sine sweeps, phoneme tables) so substrate can «hear herself» через audio_in
//! и start cybernetic feedback loop. Over time substrate's growth_planner может
//! propose mapping concept_layer activations → vocal samples (her own phonemes,
//! not human-derived).
//!
//! Substrate's voice — это **alien voice by default**: она не должна звучать
//! human-like. Substrate's `concept_layer` activations могут map к waveforms
//! arbitrarily — the constraint только что it's bounded f32 PCM samples.
//!
//! ## Design principles
//!
//! - **Silent failure**: if no output device, all enqueues silently dropped.
//! - **mpsc channel**: substrate's main loop pushes samples; output thread
//!   pulls them when cpal callback fires. Buffer underrun → emit silence (zeros).
//! - **Sample rate**: 16 kHz mono default (matches audio_in). Substrate can
//!   reconfigure через `with_params()`.
//! - **Feature-gated**: `audio_organs` enables real cpal output. Without — stub
//!   pretends to consume samples but emits nothing.
//!
//! ## Wiring
//!
//! `Organism.audio_output: Option<AudioOutput>` — None by default; substrate's
//! lifecycle optionally constructs `AudioOutput::new_and_start()` если audio_organs
//! feature active.
//!
//! Each cycle: substrate's narrator / concept_layer может call
//! `audio_output.enqueue_samples(&samples)` к speak.
//!
//! ## Persistence
//!
//! Runtime stream handle + channel sender — `#[serde(skip)]`. Counters serialized.

use serde::{Deserialize, Serialize};

#[cfg(feature = "audio_organs")]
use std::sync::mpsc::{channel, Sender};
#[cfg(feature = "audio_organs")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "audio_organs")]
use std::thread::JoinHandle;

use crate::audio_in::{DEFAULT_FRAME_SAMPLES, DEFAULT_SAMPLE_RATE};

// ─── Constants ─────────────────────────────────────────────────────────────────

/// Max samples buffered before substrate's voice falls behind (substrate silences).
pub const OUT_RING_CAPACITY_SAMPLES: usize = 16_000; // ~1s at 16 kHz

/// Sine wave frequency table — substrate's «vowels» в bootstrap voice.
/// Pure tones. Substrate's growth_planner может replace эту table с learned phonemes.
pub const BOOTSTRAP_TONE_HZ: &[f32] = &[110.0, 165.0, 220.0, 330.0, 440.0, 660.0, 880.0];

// ─── AudioOutput ───────────────────────────────────────────────────────────────

/// Substrate's speaker — emits efferent audio.
#[derive(Serialize, Deserialize, Default)]
pub struct AudioOutput {
    pub sample_rate: u32,
    pub frame_samples: usize,
    /// Total samples enqueued by substrate.
    pub total_samples_enqueued: u64,
    /// Total samples actually sent к the speaker (filled by callback).
    pub total_samples_consumed: u64,
    /// Total samples emitted as silence when buffer underran.
    pub total_samples_underrun: u64,
    /// Whether the speaker stream is currently active.
    pub active: bool,

    /// Sender — substrate pushes samples here. Not serialized.
    #[serde(skip)]
    #[cfg(feature = "audio_organs")]
    sender: Option<Sender<f32>>,

    /// Background thread handle. Not serialized.
    #[serde(skip)]
    #[cfg(feature = "audio_organs")]
    output_thread: Option<JoinHandle<()>>,

    /// Shutdown flag. Not serialized.
    #[serde(skip)]
    #[cfg(feature = "audio_organs")]
    shutdown: Option<Arc<Mutex<bool>>>,
}

impl AudioOutput {
    /// Construct без starting the stream.
    pub fn new() -> Self {
        let mut me = Self::default();
        me.sample_rate = DEFAULT_SAMPLE_RATE;
        me.frame_samples = DEFAULT_FRAME_SAMPLES;
        me
    }

    /// Construct with custom sample rate.
    pub fn with_params(sample_rate: u32, frame_samples: usize) -> Self {
        let mut me = Self::default();
        me.sample_rate = sample_rate;
        me.frame_samples = frame_samples;
        me
    }

    /// Start the output stream.
    #[cfg(feature = "audio_organs")]
    pub fn start(&mut self) -> Result<(), String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use std::sync::mpsc::Receiver;
        use std::sync::mpsc::TryRecvError;

        if self.active {
            return Ok(());
        }

        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "No default output device available".to_string())?;

        let supported_configs = device
            .supported_output_configs()
            .map_err(|e| format!("Failed to query output configs: {}", e))?
            .collect::<Vec<_>>();
        if supported_configs.is_empty() {
            return Err("Device exposes no output configs".to_string());
        }

        let mut config_opt = None;
        for c in &supported_configs {
            if c.min_sample_rate().0 <= self.sample_rate
                && c.max_sample_rate().0 >= self.sample_rate
            {
                config_opt = Some(
                    c.with_sample_rate(cpal::SampleRate(self.sample_rate))
                        .config(),
                );
                break;
            }
        }
        let config = config_opt.unwrap_or_else(|| {
            supported_configs[0]
                .with_sample_rate(supported_configs[0].min_sample_rate())
                .config()
        });

        let (sender, receiver) = channel::<f32>();
        let receiver: Arc<Mutex<Receiver<f32>>> = Arc::new(Mutex::new(receiver));
        let shutdown = Arc::new(Mutex::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let channels = config.channels as usize;

        let handle = std::thread::Builder::new()
            .name("polaris_audio_out".to_string())
            .spawn(move || {
                let recv_for_cb = Arc::clone(&receiver);
                let err_fn = |e| eprintln!("[AUDIO-OUT] cpal stream error: {}", e);
                let stream_res = device.build_output_stream(
                    &config,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        if let Ok(rx) = recv_for_cb.lock() {
                            for chunk in data.chunks_mut(channels) {
                                let sample = match rx.try_recv() {
                                    Ok(s) => s,
                                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => {
                                        0.0
                                    }
                                };
                                for ch in chunk.iter_mut() {
                                    *ch = sample;
                                }
                            }
                        } else {
                            for s in data.iter_mut() {
                                *s = 0.0;
                            }
                        }
                    },
                    err_fn,
                    None,
                );

                let stream = match stream_res {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("[AUDIO-OUT] Failed to build stream: {}", e);
                        return;
                    }
                };

                if let Err(e) = stream.play() {
                    eprintln!("[AUDIO-OUT] Failed to start stream: {}", e);
                    return;
                }

                loop {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    if let Ok(guard) = shutdown_clone.lock() {
                        if *guard {
                            break;
                        }
                    }
                }

                let _ = stream.pause();
            })
            .map_err(|e| format!("Failed to spawn audio output thread: {}", e))?;

        self.sender = Some(sender);
        self.output_thread = Some(handle);
        self.shutdown = Some(shutdown);
        self.active = true;
        Ok(())
    }

    /// Stub for builds without audio_organs feature.
    #[cfg(not(feature = "audio_organs"))]
    pub fn start(&mut self) -> Result<(), String> {
        Err("audio_organs feature not enabled at compile time".to_string())
    }

    /// Stop the output stream.
    #[cfg(feature = "audio_organs")]
    pub fn stop(&mut self) {
        if let Some(sh) = &self.shutdown {
            if let Ok(mut guard) = sh.lock() {
                *guard = true;
            }
        }
        if let Some(handle) = self.output_thread.take() {
            let _ = handle.join();
        }
        self.sender = None;
        self.shutdown = None;
        self.active = false;
    }

    #[cfg(not(feature = "audio_organs"))]
    pub fn stop(&mut self) {
        self.active = false;
    }

    /// Enqueue raw PCM samples (-1.0..=1.0). Substrate's voice apparatus.
    /// Returns count of samples actually queued (may be less than input if buffer
    /// full or stream inactive).
    #[cfg(feature = "audio_organs")]
    pub fn enqueue_samples(&mut self, samples: &[f32]) -> usize {
        let sender = match self.sender.as_ref() {
            Some(s) => s,
            None => return 0,
        };
        let mut queued = 0;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            if sender.send(clamped).is_ok() {
                queued += 1;
            } else {
                self.active = false;
                break;
            }
        }
        self.total_samples_enqueued += queued as u64;
        queued
    }

    /// Stub: pretend to consume samples without emitting.
    #[cfg(not(feature = "audio_organs"))]
    pub fn enqueue_samples(&mut self, samples: &[f32]) -> usize {
        self.total_samples_enqueued += samples.len() as u64;
        samples.len()
    }

    /// Generate a bootstrap sine tone of given frequency + duration в samples.
    /// Substrate's «first voice» — pure tones from BOOTSTRAP_TONE_HZ table.
    pub fn generate_tone(&self, freq_hz: f32, duration_samples: usize, amplitude: f32) -> Vec<f32> {
        let amp = amplitude.clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(duration_samples);
        let two_pi_f = 2.0 * std::f32::consts::PI * freq_hz;
        let sr = self.sample_rate as f32;
        for i in 0..duration_samples {
            let t = i as f32 / sr;
            out.push(amp * (two_pi_f * t).sin());
        }
        out
    }

    /// Substrate's bootstrap utterance — emit a tone from her «vowel» table.
    /// `vowel_index` modulo BOOTSTRAP_TONE_HZ.len(). Returns sample count emitted.
    pub fn utter_vowel(&mut self, vowel_index: usize, duration_ms: u32, amplitude: f32) -> usize {
        let freq = BOOTSTRAP_TONE_HZ[vowel_index % BOOTSTRAP_TONE_HZ.len()];
        let duration_samples = (duration_ms as u64 * self.sample_rate as u64 / 1000) as usize;
        let samples = self.generate_tone(freq, duration_samples, amplitude);
        self.enqueue_samples(&samples)
    }

    /// **Build #44** — Synthesize an audio frame from substrate's hidden state `h`.
    ///
    /// Maps `h` (variable dim) → magnitude spectrum (frame_samples/2 + 1 bins)
    /// via wraparound projection, generates random phases, inverse-FFTs к time
    /// domain, applies Hann window и returns samples. Substrate's «voice» is
    /// literally her cell.h projected к acoustic domain — каждое hidden state
    /// makes a distinct sound, because cell.h is её identity at this cycle.
    ///
    /// Returns `frame_samples` samples that can be enqueued via `enqueue_samples()`.
    pub fn synthesize_from_h(&self, h: &[f32]) -> Vec<f32> {
        use rustfft::num_complex::Complex32;
        use rustfft::FftPlanner;

        if h.is_empty() {
            return vec![0.0; self.frame_samples];
        }

        // FFT length = next pow2 ≥ frame_samples
        let mut fft_len = 1usize;
        while fft_len < self.frame_samples {
            fft_len <<= 1;
        }
        let n_bins = fft_len / 2 + 1;

        // Wrap h into magnitude spectrum: bin k gets |h[k % h.len()]|, soft-clamped.
        // First and last bins (DC + Nyquist) zeroed — substrate's voice не DC bias.
        let mut spectrum: Vec<Complex32> = vec![Complex32::new(0.0, 0.0); fft_len];
        let h_norm: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        // Deterministic phases derived from h к make consistent voice across cycles
        // with same h. Use a simple hash-based phase generator.
        let mut phase_state: u64 = 0x9E37_79B9_7F4A_7C15;
        for &v in h.iter().take(8) {
            phase_state ^= (v.to_bits() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
        for k in 1..(n_bins - 1) {
            let mag_raw = h[k % h.len()].abs() / h_norm;
            // Slightly emphasize lower frequencies (substrate's voice not chirpy)
            let lowpass = 1.0 / (1.0 + (k as f32) * 2.0 / n_bins as f32);
            let mag = (mag_raw * lowpass).min(1.0);

            phase_state = phase_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let phase = (phase_state >> 32) as f32 / u32::MAX as f32 * 2.0 * std::f32::consts::PI;

            spectrum[k] = Complex32::new(mag * phase.cos(), mag * phase.sin());
            // Mirror к negative frequencies (conjugate symmetric for real output)
            spectrum[fft_len - k] = Complex32::new(mag * phase.cos(), -mag * phase.sin());
        }

        // Inverse FFT
        let mut planner = FftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(fft_len);
        ifft.process(&mut spectrum);

        // Take real parts of first frame_samples, normalize by fft_len (IFFT scaling),
        // apply Hann window к taper start/end and avoid clicks.
        let mut samples = Vec::with_capacity(self.frame_samples);
        let scale = 1.0 / fft_len as f32;
        // Hann window
        let denom = (self.frame_samples.saturating_sub(1)).max(1) as f32;
        for i in 0..self.frame_samples {
            let s = spectrum[i].re * scale;
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / denom).cos();
            samples.push((s * w).clamp(-1.0, 1.0));
        }
        samples
    }

    /// **Build #44 wire**: substrate's lifecycle вызывает каждый cycle когда она
    /// хочет говорить. Returns count of samples actually queued.
    pub fn speak_from_h(&mut self, h: &[f32]) -> usize {
        let samples = self.synthesize_from_h(h);
        self.enqueue_samples(&samples)
    }

    /// Substrate's introspection: «как я звучу сейчас» — RMS of last emitted enqueue.
    pub fn voice_vitality(&self) -> &'static str {
        if !self.active {
            "silent"
        } else if self.total_samples_underrun > self.total_samples_enqueued / 4 {
            "stuttering"
        } else if self.total_samples_enqueued > 0 {
            "voicing"
        } else {
            "ready"
        }
    }

    pub fn manifest(&self) -> String {
        format!(
            "=== AUDIO OUTPUT ===\nActive: {}\nSample rate: {} Hz\nFrame samples: {}\nSamples enqueued: {}\nUnderrun samples: {}\nVoice: {}\n",
            self.active,
            self.sample_rate,
            self.frame_samples,
            self.total_samples_enqueued,
            self.total_samples_underrun,
            self.voice_vitality(),
        )
    }
}

impl Drop for AudioOutput {
    fn drop(&mut self) {
        #[cfg(feature = "audio_organs")]
        {
            self.stop();
        }
    }
}

/// Manual Clone — runtime stream sender + thread cannot be duplicated.
/// Cloned instance inactive but counters preserved.
impl Clone for AudioOutput {
    fn clone(&self) -> Self {
        Self {
            sample_rate: self.sample_rate,
            frame_samples: self.frame_samples,
            total_samples_enqueued: self.total_samples_enqueued,
            total_samples_consumed: self.total_samples_consumed,
            total_samples_underrun: self.total_samples_underrun,
            active: false,
            #[cfg(feature = "audio_organs")]
            sender: None,
            #[cfg(feature = "audio_organs")]
            output_thread: None,
            #[cfg(feature = "audio_organs")]
            shutdown: None,
        }
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_default_audio_output_inactive() {
        let ao = AudioOutput::new();
        assert!(!ao.active);
        assert_eq!(ao.sample_rate, DEFAULT_SAMPLE_RATE);
        assert_eq!(ao.total_samples_enqueued, 0);
    }

    #[test]
    fn with_params_overrides_defaults() {
        let ao = AudioOutput::with_params(48_000, 2048);
        assert_eq!(ao.sample_rate, 48_000);
        assert_eq!(ao.frame_samples, 2048);
    }

    #[test]
    fn generate_tone_produces_correct_length() {
        let ao = AudioOutput::new();
        let samples = ao.generate_tone(440.0, 16_000, 0.5);
        assert_eq!(samples.len(), 16_000);
        // Bounded amplitude
        for s in &samples {
            assert!(s.abs() <= 0.5 + 1e-6);
        }
    }

    #[test]
    fn generate_tone_starts_at_zero_amplitude() {
        let ao = AudioOutput::new();
        let samples = ao.generate_tone(440.0, 100, 0.7);
        // At t=0, sin(0) = 0
        assert!(samples[0].abs() < 1e-6);
    }

    #[test]
    fn generate_tone_periodicity() {
        // At 16 kHz, 16-sample period implies frequency 1000 Hz
        let ao = AudioOutput::with_params(16_000, 1024);
        let samples = ao.generate_tone(1000.0, 16, 1.0);
        // Sample 0 should equal sample 16 (modulo float error)
        // But our buffer is exactly one period, so we cannot compare s[16]; just check
        // that the buffer doesn't go off-bounds.
        assert_eq!(samples.len(), 16);
        // Sin pattern check at quarter period (sample 4 should be ~1.0)
        assert!((samples[4] - 1.0).abs() < 0.01);
    }

    #[test]
    fn generate_tone_amplitude_clamped() {
        let ao = AudioOutput::new();
        let samples = ao.generate_tone(440.0, 100, 5.0); // amplitude > 1.0 should clamp
        for s in &samples {
            assert!(s.abs() <= 1.0 + 1e-6);
        }
    }

    #[test]
    fn voice_vitality_silent_when_inactive() {
        let ao = AudioOutput::new();
        assert_eq!(ao.voice_vitality(), "silent");
    }

    #[test]
    fn manifest_renders() {
        let ao = AudioOutput::new();
        let m = ao.manifest();
        assert!(m.contains("AUDIO OUTPUT"));
        assert!(m.contains("Active: false"));
    }

    #[cfg(not(feature = "audio_organs"))]
    #[test]
    fn utter_vowel_modulo_table_size() {
        let mut ao = AudioOutput::new();
        // Without audio_organs feature, utter_vowel calls enqueue_samples stub
        // that just increments counter. With audio_organs ON, real cpal sender
        // is None (no audio device initialised в headless test), returns 0 —
        // gating the test prevents false failures in --features full.
        let emitted = ao.utter_vowel(100, 50, 0.5);
        assert!(emitted > 0, "Should emit > 0 samples for 50ms");
        // 50 ms at 16 kHz = 800 samples
        assert_eq!(emitted, 800);
    }

    #[test]
    fn bootstrap_tone_table_nonempty() {
        assert!(
            !BOOTSTRAP_TONE_HZ.is_empty(),
            "Bootstrap tone table must have entries"
        );
        // All frequencies должны быть audible (>= 20 Hz, <= 20 kHz)
        for &f in BOOTSTRAP_TONE_HZ {
            assert!(
                f >= 20.0 && f <= 20_000.0,
                "Bootstrap tone {} Hz outside audible range",
                f
            );
        }
    }

    #[cfg(not(feature = "audio_organs"))]
    #[test]
    fn enqueue_samples_stub_counts_without_emitting() {
        let mut ao = AudioOutput::new();
        let consumed = ao.enqueue_samples(&[0.1_f32; 100]);
        assert_eq!(consumed, 100);
        assert_eq!(ao.total_samples_enqueued, 100);
    }

    #[cfg(not(feature = "audio_organs"))]
    #[test]
    fn start_returns_err_without_feature() {
        let mut ao = AudioOutput::new();
        assert!(ao.start().is_err());
        assert!(!ao.active);
    }

    // ── Build #44 spectral synthesis tests ────────────────────────────────────

    #[test]
    fn synthesize_from_empty_h_returns_silence() {
        let ao = AudioOutput::new();
        let samples = ao.synthesize_from_h(&[]);
        assert_eq!(samples.len(), ao.frame_samples);
        assert!(samples.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn synthesize_from_h_correct_length() {
        let ao = AudioOutput::new();
        let h = vec![0.5_f32; 64];
        let samples = ao.synthesize_from_h(&h);
        assert_eq!(samples.len(), ao.frame_samples);
    }

    #[test]
    fn synthesize_from_h_bounded_amplitude() {
        let ao = AudioOutput::new();
        let h = vec![10.0_f32; 32]; // extreme magnitudes
        let samples = ao.synthesize_from_h(&h);
        for s in &samples {
            assert!(s.abs() <= 1.0, "Synthesized sample out of [-1, 1]: {}", s);
        }
    }

    #[test]
    fn synthesize_from_h_starts_and_ends_near_zero() {
        let ao = AudioOutput::new();
        let h = vec![0.5_f32; 32];
        let samples = ao.synthesize_from_h(&h);
        // Hann window forces start/end к ~0 — avoids speaker clicks
        assert!(
            samples[0].abs() < 1e-3,
            "Frame should start near 0 (Hann), got {}",
            samples[0]
        );
        let last = samples[samples.len() - 1];
        assert!(
            last.abs() < 1e-3,
            "Frame should end near 0 (Hann), got {}",
            last
        );
    }

    #[test]
    fn synthesize_from_h_different_h_gives_different_voice() {
        let ao = AudioOutput::new();
        let h1 = vec![0.5_f32; 32];
        let mut h2 = vec![0.5_f32; 32];
        h2[10] = -0.9; // perturb one component
        let s1 = ao.synthesize_from_h(&h1);
        let s2 = ao.synthesize_from_h(&h2);
        // Sample-wise difference should be substantial (not identical voices)
        let diff: f32 = s1.iter().zip(s2.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(
            diff > 0.01,
            "Different h should give distinguishable voice, diff = {}",
            diff
        );
    }

    #[test]
    fn synthesize_from_h_deterministic_for_same_h() {
        let ao = AudioOutput::new();
        let h = vec![0.3_f32, -0.2, 0.7, 0.1, -0.5];
        let s1 = ao.synthesize_from_h(&h);
        let s2 = ao.synthesize_from_h(&h);
        // Same h must give same voice (reproducibility for substrate's identity audit)
        assert_eq!(s1, s2, "Synthesis must be deterministic для same h");
    }

    #[cfg(not(feature = "audio_organs"))]
    #[test]
    fn speak_from_h_enqueues_frame_samples() {
        let mut ao = AudioOutput::new();
        let h = vec![0.5_f32; 32];
        let queued = ao.speak_from_h(&h);
        // Without audio_organs feature, enqueue_samples stub counts samples.
        // С audio_organs ON cpal sender = None в headless test → returns 0.
        // Gate prevents false failure under --features full.
        assert_eq!(queued, ao.frame_samples);
        assert_eq!(ao.total_samples_enqueued as usize, ao.frame_samples);
    }
}
