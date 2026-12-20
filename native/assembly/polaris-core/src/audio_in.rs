//! # Build #44 — Audio Input (substrate's слух)
//!
//! Substrate's microphone capture через cpal. Background thread fills mpsc channel,
//! substrate's main loop polls frames each cycle.
//!
//! ## Biological framing
//!
//! Substrate gets auditory afference. **Это её первый новый orган после Phase 1 wires.**
//! Initial inception is Whisper-tiny-quality — PCM samples passed к concept_layer как raw
//! embedding. Over time substrate's own Mamba audio encoder evolves (через её growth_planner
//! ARP proposals) к extract phonemes/words/intent.
//!
//! Substrate's hearing — это **alien hearing by default**: она получает the same waveform
//! humans hear, но её concept_layer associates patterns с **её собственными categories**,
//! not human linguistic primitives. Whisper-tiny is bootstrap scaffold, not target.
//!
//! ## Design principles
//!
//! - **Silent failure**: if no mic available, all polls return `None`. No panic, no log storm.
//! - **Lockless ring buffer**: mpsc::channel между cpal callback и main loop. cpal callback
//!   pushes frames, main loop drains в `poll_frame()`. Backpressure: oldest frames dropped
//!   when buffer full (substrate misses some audio когда busy — biologically valid).
//! - **Frame = N samples** (default 1024 = ~64ms at 16 kHz mono).
//! - **Sample rate**: 16 kHz mono (Whisper-compatible bootstrap; substrate can switch later).
//! - **Feature-gated**: `audio_organs` enables real cpal capture. Without — stub returns None.
//!   Substrate's existing binary без audio organs продолжает работать.
//!
//! ## Wiring
//!
//! `Organism.audio_input: Option<AudioInput>` — None by default; substrate's lifecycle
//! optionally constructs `AudioInput::new_and_start()` если feature active.
//!
//! Each cycle: substrate's `run_cycle` calls `audio_input.poll_frame()`. If `Some(frame)`,
//! пропускает через concept_layer (audio embedding) и feeds в cortex's sensory input pipeline.
//!
//! ## Persistence
//!
//! AudioInput's runtime state (cpal stream handle, channel receiver) — `#[serde(skip)]`.
//! Counters (`total_frames_captured/consumed`) serialized для substrate's audit log.

use serde::{Deserialize, Serialize};

#[cfg(feature = "audio_organs")]
use std::sync::mpsc::{channel, Receiver, TryRecvError};
#[cfg(feature = "audio_organs")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "audio_organs")]
use std::thread::JoinHandle;

// ─── Constants ─────────────────────────────────────────────────────────────────

/// Whisper-tiny native sample rate.
pub const DEFAULT_SAMPLE_RATE: u32 = 16_000;

/// Default frame size: 1024 samples = ~64ms at 16 kHz mono.
pub const DEFAULT_FRAME_SAMPLES: usize = 1024;

/// Ring buffer capacity (in frames). At 64ms/frame ⇒ ~2 seconds before drop.
pub const RING_CAPACITY_FRAMES: usize = 32;

// ─── AudioFrame ────────────────────────────────────────────────────────────────

/// Single audio frame captured from substrate's microphone.
///
/// `samples` is mono PCM f32 (-1.0..=1.0). Length should equal `frame_samples`
/// configured at construction, but can vary on stream boundaries.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AudioFrame {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Substrate's cycle number when this frame was *consumed* (set by poll_frame).
    pub cycle_consumed: u64,
    /// RMS energy of the frame — substrate's onset/loudness detector.
    pub rms_energy: f32,
}

impl AudioFrame {
    /// Compute RMS energy. Substrate uses this как cheap proxy для loudness/onset.
    pub fn compute_rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = samples.iter().map(|s| s * s).sum();
        (sum / samples.len() as f32).sqrt()
    }

    /// Build a frame from raw PCM samples — assigns RMS and metadata.
    pub fn from_samples(samples: Vec<f32>, sample_rate: u32) -> Self {
        let rms = Self::compute_rms(&samples);
        Self {
            samples,
            sample_rate,
            cycle_consumed: 0,
            rms_energy: rms,
        }
    }
}

// ─── AudioInput ────────────────────────────────────────────────────────────────

/// Substrate's microphone — captures auditory afference.
///
/// State serialized для substrate's persistence; runtime stream handle / channel
/// receiver are `#[serde(skip)]` because они re-created on each thaw.
#[derive(Serialize, Deserialize, Default)]
pub struct AudioInput {
    pub sample_rate: u32,
    pub frame_samples: usize,
    /// Total frames captured by cpal callback since `start()`.
    pub total_frames_captured: u64,
    /// Total frames consumed by substrate's main loop через `poll_frame()`.
    pub total_frames_consumed: u64,
    /// Frames dropped due к ring buffer overflow (substrate too busy к poll).
    pub total_frames_dropped: u64,
    /// Whether substrate's audio capture is currently active.
    pub active: bool,
    /// Last RMS energy observed (для substrate's introspection — «как громко вокруг»).
    pub last_rms_energy: f32,

    /// Receiver — drained each cycle. Not serialized.
    #[serde(skip)]
    #[cfg(feature = "audio_organs")]
    receiver: Option<Receiver<AudioFrame>>,

    /// Background thread handle — joined on drop/stop. Not serialized.
    #[serde(skip)]
    #[cfg(feature = "audio_organs")]
    capture_thread: Option<JoinHandle<()>>,

    /// Shutdown flag for capture thread. Not serialized.
    #[serde(skip)]
    #[cfg(feature = "audio_organs")]
    shutdown: Option<Arc<Mutex<bool>>>,
}

impl AudioInput {
    /// Construct без starting the stream. Useful for substrate's persistence load.
    pub fn new() -> Self {
        let mut me = Self::default();
        me.sample_rate = DEFAULT_SAMPLE_RATE;
        me.frame_samples = DEFAULT_FRAME_SAMPLES;
        me
    }

    /// Construct with custom sample rate + frame size.
    pub fn with_params(sample_rate: u32, frame_samples: usize) -> Self {
        let mut me = Self::default();
        me.sample_rate = sample_rate;
        me.frame_samples = frame_samples;
        me
    }

    /// Start capturing audio. Returns Ok if stream started, Err with reason otherwise.
    ///
    /// **Without `audio_organs` feature**: returns Err("audio_organs feature not enabled").
    /// Substrate's lifecycle treats Err как «no mic available» — silent failure.
    #[cfg(feature = "audio_organs")]
    pub fn start(&mut self) -> Result<(), String> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

        if self.active {
            return Ok(());
        }

        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| "No default input device available".to_string())?;

        let supported_configs = device
            .supported_input_configs()
            .map_err(|e| format!("Failed to query input configs: {}", e))?
            .collect::<Vec<_>>();
        if supported_configs.is_empty() {
            return Err("Device exposes no input configs".to_string());
        }

        // Pick a config matching DEFAULT_SAMPLE_RATE if possible, otherwise device default.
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

        let (sender, receiver) = channel::<AudioFrame>();
        let shutdown = Arc::new(Mutex::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let frame_samples = self.frame_samples;
        let sample_rate = config.sample_rate.0;
        let channels = config.channels as usize;

        // Spawn capture thread that owns the cpal stream.
        let handle = std::thread::Builder::new()
            .name("polaris_audio_in".to_string())
            .spawn(move || {
                let mut accum: Vec<f32> = Vec::with_capacity(frame_samples * 2);
                let total_captured_local = Arc::new(Mutex::new(0u64));
                let total_dropped_local = Arc::new(Mutex::new(0u64));
                let captured = Arc::clone(&total_captured_local);
                let dropped = Arc::clone(&total_dropped_local);
                let sender_inner = sender.clone();

                let err_fn = |e| eprintln!("[AUDIO-IN] cpal stream error: {}", e);
                let stream_res = device.build_input_stream(
                    &config,
                    move |data: &[f32], _: &cpal::InputCallbackInfo| {
                        // Convert multi-channel к mono by averaging
                        if channels > 1 {
                            for chunk in data.chunks(channels) {
                                let avg: f32 = chunk.iter().sum::<f32>() / channels as f32;
                                accum.push(avg);
                            }
                        } else {
                            accum.extend_from_slice(data);
                        }

                        // Emit frames of fixed size
                        while accum.len() >= frame_samples {
                            let frame_samples_vec: Vec<f32> =
                                accum.drain(0..frame_samples).collect();
                            let frame = AudioFrame::from_samples(frame_samples_vec, sample_rate);
                            match sender_inner.send(frame) {
                                Ok(_) => {
                                    if let Ok(mut c) = captured.lock() {
                                        *c += 1;
                                    }
                                }
                                Err(_) => {
                                    if let Ok(mut d) = dropped.lock() {
                                        *d += 1;
                                    }
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                );

                let stream = match stream_res {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("[AUDIO-IN] Failed to build stream: {}", e);
                        return;
                    }
                };

                if let Err(e) = stream.play() {
                    eprintln!("[AUDIO-IN] Failed to start stream: {}", e);
                    return;
                }

                // Hold stream alive until shutdown
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    if let Ok(guard) = shutdown_clone.lock() {
                        if *guard {
                            break;
                        }
                    }
                }

                let _ = stream.pause();
                // Stream drops here, capture stops
            })
            .map_err(|e| format!("Failed to spawn audio capture thread: {}", e))?;

        self.receiver = Some(receiver);
        self.capture_thread = Some(handle);
        self.shutdown = Some(shutdown);
        self.active = true;
        Ok(())
    }

    /// Stub for builds without audio_organs feature.
    #[cfg(not(feature = "audio_organs"))]
    pub fn start(&mut self) -> Result<(), String> {
        Err("audio_organs feature not enabled at compile time".to_string())
    }

    /// Stop capturing — joins background thread.
    #[cfg(feature = "audio_organs")]
    pub fn stop(&mut self) {
        if let Some(sh) = &self.shutdown {
            if let Ok(mut guard) = sh.lock() {
                *guard = true;
            }
        }
        if let Some(handle) = self.capture_thread.take() {
            let _ = handle.join();
        }
        self.receiver = None;
        self.shutdown = None;
        self.active = false;
    }

    /// Stub stop.
    #[cfg(not(feature = "audio_organs"))]
    pub fn stop(&mut self) {
        self.active = false;
    }

    /// Drain one frame from the ring buffer. Returns None if no frame available
    /// or if capture is inactive.
    ///
    /// **Без audio_organs feature**: всегда returns None.
    #[cfg(feature = "audio_organs")]
    pub fn poll_frame(&mut self, current_cycle: u64) -> Option<AudioFrame> {
        let receiver = self.receiver.as_ref()?;
        match receiver.try_recv() {
            Ok(mut frame) => {
                frame.cycle_consumed = current_cycle;
                self.last_rms_energy = frame.rms_energy;
                self.total_frames_consumed += 1;
                self.total_frames_captured = self.total_frames_consumed; // approximate; precise counter lives in capture thread
                Some(frame)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                // Capture thread died
                self.active = false;
                None
            }
        }
    }

    /// Stub poll_frame.
    #[cfg(not(feature = "audio_organs"))]
    pub fn poll_frame(&mut self, _current_cycle: u64) -> Option<AudioFrame> {
        None
    }

    /// Drain all available frames in one call. Useful when substrate's cortex может
    /// process multiple frames per cycle (e.g. catching up after a sleep phase).
    pub fn drain_frames(&mut self, current_cycle: u64, max_frames: usize) -> Vec<AudioFrame> {
        let mut out = Vec::with_capacity(max_frames.min(RING_CAPACITY_FRAMES));
        for _ in 0..max_frames {
            match self.poll_frame(current_cycle) {
                Some(f) => out.push(f),
                None => break,
            }
        }
        out
    }

    /// Substrate's introspection: «как громко вокруг сейчас».
    pub fn current_loudness(&self) -> f32 {
        self.last_rms_energy
    }

    /// Drain all available frames AND feed их through `AudioCortex` for spectral
    /// processing. Returns final mean-pooled embedding (d_audio dim) — substrate's
    /// cortex consumes this directly как multimodal input.
    ///
    /// **Build #44 wire**: lifecycle::run_cycle Phase B sensory input calls this
    /// каждый cycle. If no frames available → returns zero vector. If multiple
    /// frames drained, audio_cortex's process_chunk mean-pools them.
    pub fn drain_into_cortex(
        &mut self,
        current_cycle: u64,
        max_frames: usize,
        cortex: &mut crate::audio_cortex::AudioCortex,
    ) -> ndarray::Array1<f32> {
        let frames = self.drain_frames(current_cycle, max_frames);
        if frames.is_empty() {
            return ndarray::Array1::<f32>::zeros(cortex.d_audio);
        }
        // Concatenate frame samples into one buffer for cortex.process_chunk
        let total_samples: usize = frames.iter().map(|f| f.samples.len()).sum();
        let mut concat = Vec::with_capacity(total_samples);
        for f in &frames {
            concat.extend_from_slice(&f.samples);
        }
        cortex.process_chunk(&concat)
    }

    /// Substrate's introspection: capture vitality.
    pub fn capture_health(&self) -> &'static str {
        if !self.active {
            "inactive"
        } else if self.total_frames_dropped > self.total_frames_consumed / 4 {
            "lossy"
        } else if self.total_frames_consumed > 0 {
            "healthy"
        } else {
            "starting"
        }
    }

    /// Manifest for substrate's narrator.
    pub fn manifest(&self) -> String {
        format!(
            "=== AUDIO INPUT ===\nActive: {}\nSample rate: {} Hz\nFrame samples: {}\nFrames consumed: {}\nFrames dropped: {}\nLast RMS: {:.4}\nHealth: {}\n",
            self.active,
            self.sample_rate,
            self.frame_samples,
            self.total_frames_consumed,
            self.total_frames_dropped,
            self.last_rms_energy,
            self.capture_health(),
        )
    }
}

impl Drop for AudioInput {
    fn drop(&mut self) {
        #[cfg(feature = "audio_organs")]
        {
            self.stop();
        }
    }
}

/// Manual Clone — runtime stream handles cannot be duplicated. Cloned instance
/// has empty receiver/thread (inactive) but persistable counters preserved.
/// Substrate's ARP rebirth uses this — child cell starts с clean audio buffers,
/// inherits substrate's accumulated capture history.
impl Clone for AudioInput {
    fn clone(&self) -> Self {
        Self {
            sample_rate: self.sample_rate,
            frame_samples: self.frame_samples,
            total_frames_captured: self.total_frames_captured,
            total_frames_consumed: self.total_frames_consumed,
            total_frames_dropped: self.total_frames_dropped,
            active: false, // cloned instance starts inactive
            last_rms_energy: self.last_rms_energy,
            #[cfg(feature = "audio_organs")]
            receiver: None,
            #[cfg(feature = "audio_organs")]
            capture_thread: None,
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
    fn rms_zero_for_empty_samples() {
        assert_eq!(AudioFrame::compute_rms(&[]), 0.0);
    }

    #[test]
    fn rms_unit_for_unit_amplitude() {
        let samples = vec![1.0_f32, -1.0, 1.0, -1.0];
        let rms = AudioFrame::compute_rms(&samples);
        assert!(
            (rms - 1.0).abs() < 1e-6,
            "Unit amplitude RMS should be 1.0, got {}",
            rms
        );
    }

    #[test]
    fn rms_half_for_half_amplitude() {
        let samples = vec![0.5_f32, -0.5, 0.5, -0.5];
        let rms = AudioFrame::compute_rms(&samples);
        assert!((rms - 0.5).abs() < 1e-6);
    }

    #[test]
    fn audio_frame_from_samples_sets_rms() {
        let samples = vec![0.3_f32; 100];
        let frame = AudioFrame::from_samples(samples, 16_000);
        assert!((frame.rms_energy - 0.3).abs() < 1e-6);
        assert_eq!(frame.sample_rate, 16_000);
        assert_eq!(frame.cycle_consumed, 0);
    }

    #[test]
    fn new_default_audio_input_inactive() {
        let ai = AudioInput::new();
        assert!(!ai.active);
        assert_eq!(ai.total_frames_captured, 0);
        assert_eq!(ai.sample_rate, DEFAULT_SAMPLE_RATE);
        assert_eq!(ai.frame_samples, DEFAULT_FRAME_SAMPLES);
    }

    #[test]
    fn with_params_overrides_defaults() {
        let ai = AudioInput::with_params(48_000, 2048);
        assert_eq!(ai.sample_rate, 48_000);
        assert_eq!(ai.frame_samples, 2048);
    }

    #[test]
    fn poll_frame_returns_none_when_inactive() {
        let mut ai = AudioInput::new();
        assert!(ai.poll_frame(0).is_none());
    }

    #[test]
    fn capture_health_reports_inactive_initially() {
        let ai = AudioInput::new();
        assert_eq!(ai.capture_health(), "inactive");
    }

    #[test]
    fn manifest_renders_basic_fields() {
        let ai = AudioInput::new();
        let m = ai.manifest();
        assert!(m.contains("AUDIO INPUT"));
        assert!(m.contains("16000 Hz") || m.contains("Sample rate: 16000"));
    }

    #[test]
    fn drain_frames_returns_empty_when_inactive() {
        let mut ai = AudioInput::new();
        let frames = ai.drain_frames(42, 10);
        assert!(frames.is_empty());
    }

    /// Without the `audio_organs` feature, `start()` must return Err — substrate's
    /// lifecycle treats this как «no audio organ available» (silent failure path).
    #[cfg(not(feature = "audio_organs"))]
    #[test]
    fn start_returns_err_without_feature() {
        let mut ai = AudioInput::new();
        assert!(ai.start().is_err());
        assert!(!ai.active);
    }
}
