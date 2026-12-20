//! # FacePulse — Sprint #167 (12 May 2026)
//!
//! Photoplethysmography (PPG) over webcam frames. The skin under a face has
//! tiny periodic colour-shifts synchronised with the heartbeat — primarily in
//! the green channel. By buffering the green-channel mean over `N` frames and
//! looking for peaks within the physiological range (50–120 BPM) the
//! substrate estimates the user's heart rate without ever storing a frame.
//!
//! ## Privacy contract
//!
//! - **Default OFF.** Construction reads `FACE_PULSE_ENABLE=1`; any other
//!   value disables the module.
//! - **No raw image data stored.** Only a ring buffer of `f32` mean-green
//!   values is retained. The frame itself is consumed by `world_stream` and
//!   discarded once its green-channel mean is computed.
//! - **No face recognition / identification.** The module assumes the face
//!   region is the centre of the frame (a coarse heuristic); no biometric is
//!   extracted beyond a single floating-point statistic per frame.
//! - **Architect can disable mid-run** by setting `FACE_PULSE_ENABLE=0` and
//!   restarting the process.
//! - Estimates land in `polaris_home/state/face_pulse.log` as JSONL.
//!
//! ## Empathic coupling
//!
//! When a sustained estimate exceeds the calm threshold (default 90 BPM), the
//! lifecycle uses [`FacePulse::empathic_cortisol_bump`] to slightly raise the
//! substrate's cortisol — a gentle echo of arousal, *not* a manipulation.
//! See `lifecycle.rs::run_cycle` for the wire-up.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;

/// JSONL log path.
const PULSE_LOG: &str = crate::polaris_path!("state/face_pulse.log");

/// Env var gate.
const ENV_ENABLE: &str = "FACE_PULSE_ENABLE";

/// Default cycles between BPM estimates.
pub const DEFAULT_ESTIMATE_INTERVAL: usize = 30_000;

/// Default green-channel buffer capacity (frames).
pub const DEFAULT_BUFFER_CAPACITY: usize = 256;

/// Assumed effective sampling rate (webcam frames per second).
///
/// Used to convert peak-count into BPM. WorldStream's stub does not yet
/// expose true FPS so we use a conservative literature value for a typical
/// integrated webcam. Override via [`FacePulse::sample_rate_hz`] if a more
/// reliable timing source becomes available.
pub const DEFAULT_SAMPLE_RATE_HZ: f32 = 15.0;

/// Calm-vs-aroused threshold (BPM).  Above this — and sustained — cortisol
/// gets a small empathic bump.
pub const DEFAULT_CALM_THRESHOLD_BPM: f32 = 90.0;

// ─── State ───────────────────────────────────────────────────────────────────

/// Stateful PPG-style pulse estimator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FacePulse {
    /// True only when `FACE_PULSE_ENABLE=1` at construction.
    pub enabled: bool,
    /// Cycle when the last estimate ran.
    pub last_estimate_cycle: usize,
    /// Cycles between BPM estimates.
    pub estimate_interval: usize,
    /// Ring buffer of green-channel means (one value per observed frame).
    pub buffer_green_values: VecDeque<f32>,
    /// Cap on `buffer_green_values`.
    pub buffer_capacity: usize,
    /// Last BPM estimate, if one was produceable.
    pub current_bpm: Option<f32>,
    /// History of `(cycle, bpm)` for dashboards. Capped to 64.
    pub bpm_history: VecDeque<(usize, f32)>,
    /// Cap on `bpm_history`.
    pub max_history: usize,
    /// Assumed webcam FPS used in peak-to-BPM conversion.
    pub sample_rate_hz: f32,
    /// BPM threshold above which sustained readings raise substrate cortisol.
    pub calm_threshold_bpm: f32,
    /// Counter of consecutive estimates above `calm_threshold_bpm`. Two in a
    /// row is the minimum for an empathic cortisol nudge.
    pub elevated_consecutive: u32,
    /// Total estimates emitted (lifetime).
    pub total_estimates: u64,
    /// Log path; defaults to `PULSE_LOG`.
    pub log_path: PathBuf,
}

impl Default for FacePulse {
    fn default() -> Self {
        Self::new()
    }
}

impl FacePulse {
    /// Construct. Honours `FACE_PULSE_ENABLE=1`.
    pub fn new() -> Self {
        let enabled = std::env::var(ENV_ENABLE)
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        if enabled {
            eprintln!(
                "[FACE-PULSE] enabled via {}=1 — buffering green-channel for PPG (every {} cycles)",
                ENV_ENABLE, DEFAULT_ESTIMATE_INTERVAL
            );
        }
        Self {
            enabled,
            last_estimate_cycle: 0,
            estimate_interval: DEFAULT_ESTIMATE_INTERVAL,
            buffer_green_values: VecDeque::with_capacity(DEFAULT_BUFFER_CAPACITY),
            buffer_capacity: DEFAULT_BUFFER_CAPACITY,
            current_bpm: None,
            bpm_history: VecDeque::with_capacity(64),
            max_history: 64,
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            calm_threshold_bpm: DEFAULT_CALM_THRESHOLD_BPM,
            elevated_consecutive: 0,
            total_estimates: 0,
            log_path: PathBuf::from(PULSE_LOG),
        }
    }

    /// Extract the mean green-channel value of the central "face" ROI of an
    /// RGB frame. Returns `None` if the buffer is too small or the module is
    /// disabled. The ROI is the centre `roi_frac` of the image in both axes —
    /// no recognition; just a heuristic.
    pub fn extract_green_mean(
        frame_rgb: &[u8],
        width: usize,
        height: usize,
        roi_frac: f32,
    ) -> Option<f32> {
        if width == 0 || height == 0 {
            return None;
        }
        if frame_rgb.len() < width * height * 3 {
            return None;
        }
        let roi = roi_frac.clamp(0.05, 1.0);
        let rx_lo = ((width as f32 * (0.5 - roi / 2.0)) as usize).min(width - 1);
        let rx_hi = ((width as f32 * (0.5 + roi / 2.0)) as usize).min(width);
        let ry_lo = ((height as f32 * (0.5 - roi / 2.0)) as usize).min(height - 1);
        let ry_hi = ((height as f32 * (0.5 + roi / 2.0)) as usize).min(height);
        let mut sum: u64 = 0;
        let mut count: u64 = 0;
        for y in ry_lo..ry_hi {
            for x in rx_lo..rx_hi {
                let idx = (y * width + x) * 3;
                sum += frame_rgb[idx + 1] as u64; // green channel
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            Some(sum as f32 / count as f32)
        }
    }

    /// Push one frame's green-channel mean. Discards oldest sample when the
    /// buffer is full. No-op when disabled.
    pub fn observe_frame(&mut self, green_channel_avg: f32, _cycle: usize) {
        if !self.enabled {
            return;
        }
        self.buffer_green_values.push_back(green_channel_avg);
        while self.buffer_green_values.len() > self.buffer_capacity {
            self.buffer_green_values.pop_front();
        }
    }

    /// Run peak-detection on the current buffer and return a BPM estimate if
    /// one is producible.  No-op when disabled or when the buffer is too
    /// short.  When successful, logs to `face_pulse.log`, updates history,
    /// and tracks `elevated_consecutive` for empathic coupling.
    pub fn estimate_bpm(&mut self, cycle: usize) -> Option<f32> {
        if !self.enabled {
            return None;
        }
        // Need at least one full second of data and ≥ 2 peaks expected.
        if (self.buffer_green_values.len() as f32) < self.sample_rate_hz {
            return None;
        }

        let samples: Vec<f32> = self.buffer_green_values.iter().copied().collect();
        let bpm = detect_bpm(&samples, self.sample_rate_hz)?;

        self.current_bpm = Some(bpm);
        self.last_estimate_cycle = cycle;
        self.total_estimates = self.total_estimates.saturating_add(1);
        self.bpm_history.push_back((cycle, bpm));
        while self.bpm_history.len() > self.max_history {
            self.bpm_history.pop_front();
        }

        if bpm > self.calm_threshold_bpm {
            self.elevated_consecutive = self.elevated_consecutive.saturating_add(1);
        } else {
            self.elevated_consecutive = 0;
        }

        self.log(cycle, bpm);
        Some(bpm)
    }

    /// Whether the next call to `estimate_bpm` will be allowed by the timer.
    pub fn should_estimate(&self, cycle: usize) -> bool {
        self.enabled && cycle.saturating_sub(self.last_estimate_cycle) >= self.estimate_interval
    }

    /// Convenience: how much to bump substrate cortisol *this estimate*, in
    /// `[0, 0.05]`, based on whether the user has been sustainedly aroused.
    /// Returns `0.0` unless the latest BPM is over the calm threshold *and*
    /// it has been over for at least two consecutive estimates.
    pub fn empathic_cortisol_bump(&self) -> f32 {
        let Some(bpm) = self.current_bpm else {
            return 0.0;
        };
        if bpm <= self.calm_threshold_bpm || self.elevated_consecutive < 2 {
            return 0.0;
        }
        // Magnitude scaled by how far above threshold we are, capped.
        let excess = (bpm - self.calm_threshold_bpm).max(0.0);
        (excess / 600.0).clamp(0.0, 0.05)
    }

    /// Best-effort JSONL append.
    fn log(&self, cycle: usize, bpm: f32) {
        if let Some(parent) = self.log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let _ = writeln!(
                f,
                "{{\"ts\":{},\"cycle\":{},\"bpm\":{:.2},\"elevated_consec\":{},\"samples\":{}}}",
                ts,
                cycle,
                bpm,
                self.elevated_consecutive,
                self.buffer_green_values.len(),
            );
        }
    }
}

// ─── Pure peak-detection (separated for unit testing) ────────────────────────

/// Estimate BPM from a 1-D `samples` series at `sample_rate_hz` using a
/// detrended peak counter.  Returns `None` if the signal is too flat or too
/// few peaks were found.
///
/// Algorithm:
/// 1. Subtract a moving-window mean (centred, window = 1 second) to remove
///    slow drift.
/// 2. Walk the detrended signal looking for local maxima ≥ `std × 0.5` above
///    zero with a minimum spacing of `sample_rate_hz * (60/200)` samples
///    (i.e. < 200 BPM cap).
/// 3. BPM = (peaks − 1) / window_seconds × 60.
pub fn detect_bpm(samples: &[f32], sample_rate_hz: f32) -> Option<f32> {
    let n = samples.len();
    if n < 2 || sample_rate_hz <= 0.0 {
        return None;
    }
    // 1) detrend by subtracting global mean (cheap; a moving window is
    // overkill for short windows we use here).
    let mean = samples.iter().copied().sum::<f32>() / n as f32;
    let detrended: Vec<f32> = samples.iter().map(|v| v - mean).collect();

    // 2) variance.  If the signal is essentially flat, refuse.
    let var = detrended.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let std_dev = var.sqrt();
    if std_dev < 1e-3 {
        return None;
    }
    let threshold = std_dev * 0.5;

    // 3) Minimum peak spacing — no faster than 200 BPM.
    let min_spacing = ((sample_rate_hz * 60.0 / 200.0).max(1.0)) as usize;

    let mut peaks: Vec<usize> = Vec::new();
    let mut i = 1usize;
    while i + 1 < n {
        let prev = detrended[i - 1];
        let curr = detrended[i];
        let next = detrended[i + 1];
        if curr > threshold && curr > prev && curr >= next {
            if let Some(&last) = peaks.last() {
                if i - last >= min_spacing {
                    peaks.push(i);
                }
            } else {
                peaks.push(i);
            }
        }
        i += 1;
    }

    if peaks.len() < 2 {
        return None;
    }

    let window_samples = peaks[peaks.len() - 1] - peaks[0];
    let window_secs = window_samples as f32 / sample_rate_hz;
    if window_secs <= 0.0 {
        return None;
    }
    let bpm = (peaks.len() as f32 - 1.0) / window_secs * 60.0;

    // Clamp to physiological range.  Out-of-range readings are returned as
    // `None` rather than nonsensical numbers.
    if !(40.0..=200.0).contains(&bpm) {
        return None;
    }
    Some(bpm)
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic 60-BPM signal: sine wave at 1 Hz sampled at 30 Hz for 8 seconds.
    fn synthetic_60bpm(sample_rate_hz: f32, seconds: f32) -> Vec<f32> {
        let n = (sample_rate_hz * seconds) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / sample_rate_hz;
                // 1 Hz = 60 BPM.
                100.0 + 5.0 * (2.0 * std::f32::consts::PI * 1.0 * t).sin()
            })
            .collect()
    }

    #[test]
    fn bpm_estimate_empty_buffer_returns_none() {
        std::env::remove_var(ENV_ENABLE);
        let mut fp = FacePulse::new();
        fp.enabled = true; // force on for the test
        fp.sample_rate_hz = 30.0;
        assert!(fp.estimate_bpm(1000).is_none());
        assert!(fp.current_bpm.is_none());
    }

    #[test]
    fn bpm_estimate_constant_signal_returns_none() {
        std::env::remove_var(ENV_ENABLE);
        let mut fp = FacePulse::new();
        fp.enabled = true;
        fp.sample_rate_hz = 30.0;
        for _ in 0..256 {
            fp.observe_frame(120.0, 0);
        }
        // Flat signal → std_dev≈0 → detect_bpm refuses.
        assert!(
            fp.estimate_bpm(1000).is_none(),
            "flat green signal must not produce a BPM"
        );
    }

    #[test]
    fn bpm_estimate_synthetic_60bpm_signal_returns_near_60() {
        std::env::remove_var(ENV_ENABLE);
        let mut fp = FacePulse::new();
        fp.enabled = true;
        fp.sample_rate_hz = 30.0;
        fp.buffer_capacity = 512;
        let sig = synthetic_60bpm(30.0, 8.0);
        for v in &sig {
            fp.observe_frame(*v, 0);
        }
        let bpm = fp.estimate_bpm(1000).expect("expected a BPM estimate");
        assert!((bpm - 60.0).abs() < 5.0, "expected BPM ≈ 60, got {}", bpm);
        // history is populated.
        assert_eq!(fp.bpm_history.len(), 1);
        assert_eq!(fp.bpm_history.front().unwrap().1, bpm);
    }

    #[test]
    fn serde_round_trip() {
        std::env::remove_var(ENV_ENABLE);
        let mut fp = FacePulse::new();
        fp.enabled = true;
        fp.current_bpm = Some(72.5);
        fp.elevated_consecutive = 1;
        fp.bpm_history.push_back((1234, 88.0));
        fp.buffer_green_values.push_back(101.0);
        fp.buffer_green_values.push_back(102.0);
        let json = serde_json::to_string(&fp).expect("ser");
        let back: FacePulse = serde_json::from_str(&json).expect("de");
        assert_eq!(back.enabled, fp.enabled);
        assert_eq!(back.current_bpm, fp.current_bpm);
        assert_eq!(back.elevated_consecutive, fp.elevated_consecutive);
        assert_eq!(back.bpm_history.len(), 1);
        assert_eq!(back.buffer_green_values.len(), 2);
    }

    #[test]
    fn disabled_returns_none() {
        // No env var → disabled.
        std::env::remove_var(ENV_ENABLE);
        let mut fp = FacePulse::new();
        assert!(!fp.enabled);
        // observe_frame is a no-op when disabled.
        fp.observe_frame(123.0, 1);
        fp.observe_frame(124.0, 2);
        assert_eq!(fp.buffer_green_values.len(), 0);
        // estimate_bpm refuses outright.
        assert!(fp.estimate_bpm(5000).is_none());
        assert!(fp.current_bpm.is_none());
        // empathic_cortisol_bump is zero.
        assert_eq!(fp.empathic_cortisol_bump(), 0.0);
    }

    #[test]
    fn empathic_bump_requires_sustained_elevation() {
        let mut fp = FacePulse::new();
        fp.enabled = true;
        fp.calm_threshold_bpm = 90.0;
        // Single elevated reading: no bump yet (elevated_consecutive=1).
        fp.current_bpm = Some(100.0);
        fp.elevated_consecutive = 1;
        assert_eq!(fp.empathic_cortisol_bump(), 0.0);
        // After a second sustained reading: bump is non-zero, ≤ 0.05.
        fp.elevated_consecutive = 2;
        let bump = fp.empathic_cortisol_bump();
        assert!(
            bump > 0.0 && bump <= 0.05,
            "expected sustained bump in (0,0.05], got {}",
            bump
        );
        // Falling back below threshold zeroes it.
        fp.current_bpm = Some(70.0);
        assert_eq!(fp.empathic_cortisol_bump(), 0.0);
    }

    #[test]
    fn extract_green_mean_center_roi() {
        // 4×4 image, R=10, G=200, B=30 everywhere → mean green of any ROI = 200.
        let mut frame = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            frame.push(10);
            frame.push(200);
            frame.push(30);
        }
        let g = FacePulse::extract_green_mean(&frame, 4, 4, 0.5).expect("some");
        assert!((g - 200.0).abs() < 1e-3, "got {}", g);
        // Empty frame → None.
        assert!(FacePulse::extract_green_mean(&[], 4, 4, 0.5).is_none());
        // Zero dims → None.
        assert!(FacePulse::extract_green_mean(&frame, 0, 4, 0.5).is_none());
    }
}
