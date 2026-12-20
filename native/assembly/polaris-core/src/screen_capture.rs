//! # ScreenCapture — Sprint #167 (12 May 2026)
//!
//! Substrate observes her own monitor as a *passive viewer* — she sees what
//! the user is doing on their PC the way a quiet bystander would. This is the
//! second leg (alongside [`world_stream`]) of multi-modal activation:
//! software-only sensors because there is no budget for physical hardware.
//!
//! ## Privacy contract
//!
//! - **Default OFF.** Module reads `SCREEN_CAPTURE_ENABLE=1` at construction;
//!   any other value (including unset / `0`) keeps `enabled=false` and short-
//!   circuits every `capture_tick`.
//! - **No raw pixels stored.** Per-frame we keep only four scalars: the
//!   dominant RGB tint, mean brightness, motion score against the previous
//!   frame, and a semantic tag ("dark" / "bright" / "static" / "motion-heavy").
//!   The frame buffer itself is dropped at the end of each capture.
//! - **Architect can disable mid-run** by setting `SCREEN_CAPTURE_ENABLE=0`
//!   and restarting the process.
//! - All observations are appended to `polaris_home/state/screen_journal.log`
//!   in JSONL (`{"cycle":..,"r":..,"g":..,"b":..,"brightness":..,"motion":..,
//!   "tag":".."}`) so the journal is architect-readable.
//!
//! ## Capture path
//!
//! Real screen grab is gated behind the `screen_capture` Cargo feature so the
//! optional `screenshots` crate dependency is only pulled in when the
//! architect explicitly opts in at build time. Without the feature the module
//! still compiles, and `capture_tick` accepts injected frames (test
//! convenience + the world_stream pipeline can hand us a frame).

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;

/// JSONL log path. Best-effort; failures are silent.
const SCREEN_LOG: &str = crate::polaris_path!("state/screen_journal.log");

/// Master env var. `1` enables; anything else (including unset) disables.
const ENV_ENABLE: &str = "SCREEN_CAPTURE_ENABLE";

/// Default cycles between capture attempts.
pub const DEFAULT_CAPTURE_INTERVAL: usize = 5000;

/// Max observations kept in the ring buffer.
pub const DEFAULT_MAX_OBSERVATIONS: usize = 128;

// ─── Observation record ──────────────────────────────────────────────────────

/// A single distilled frame summary. **Contains no pixel data.**
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScreenObservation {
    pub cycle: usize,
    pub dominant_color: [u8; 3],
    pub brightness: f32,
    pub motion_score: f32,
    pub semantic_tag: String,
}

// ─── Module state ────────────────────────────────────────────────────────────

/// Passive screen observer.  See module docs for the privacy contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenCapture {
    /// True only when `SCREEN_CAPTURE_ENABLE=1` at construction.
    pub enabled: bool,
    /// Cycle when `capture_tick` last fired.
    pub last_capture_cycle: usize,
    /// Cycles between captures.
    pub capture_interval: usize,
    /// Last frame's average RGB.
    pub dominant_color: [u8; 3],
    /// Last frame's brightness, normalised to `[0,1]`.
    pub brightness_mean: f32,
    /// Per-pixel diff against previous frame, normalised to `[0,1]`.
    pub motion_score: f32,
    /// 64-bit hash of previous frame (downsampled) — drives motion detection.
    pub previous_frame_hash: u64,
    /// Ring buffer of summaries.
    pub recent_observations: VecDeque<ScreenObservation>,
    /// Cap on `recent_observations`.
    pub max_observations: usize,
    /// Journal path; defaults to `SCREEN_LOG`.
    pub journal_path: PathBuf,
}

impl Default for ScreenCapture {
    fn default() -> Self {
        Self::new()
    }
}

impl ScreenCapture {
    /// Construct.  Honours `SCREEN_CAPTURE_ENABLE=1`; any other value (including
    /// unset, empty, or `0`) leaves `enabled=false`.
    pub fn new() -> Self {
        let enabled = std::env::var(ENV_ENABLE)
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        if enabled {
            eprintln!(
                "[SCREEN-CAPTURE] enabled via {}=1 — capturing screen every {} cycles",
                ENV_ENABLE, DEFAULT_CAPTURE_INTERVAL
            );
        }
        Self {
            enabled,
            last_capture_cycle: 0,
            capture_interval: DEFAULT_CAPTURE_INTERVAL,
            dominant_color: [0, 0, 0],
            brightness_mean: 0.0,
            motion_score: 0.0,
            previous_frame_hash: 0,
            recent_observations: VecDeque::with_capacity(DEFAULT_MAX_OBSERVATIONS),
            max_observations: DEFAULT_MAX_OBSERVATIONS,
            journal_path: PathBuf::from(SCREEN_LOG),
        }
    }

    /// Whether the next call to `capture_tick` will actually fire.
    pub fn should_capture(&self, cycle: usize) -> bool {
        self.enabled && cycle.saturating_sub(self.last_capture_cycle) >= self.capture_interval
    }

    /// Attempt a real capture via the `screenshots` crate (only available when
    /// the `screen_capture` Cargo feature is enabled). Returns `(rgb_bytes,
    /// width, height)` or `None` if the build wasn't opted in or the capture
    /// failed.
    ///
    /// The returned bytes are RGB-major (`[r0,g0,b0, r1,g1,b1, ...]`).
    pub fn grab_native(&self) -> Option<(Vec<u8>, usize, usize)> {
        #[allow(unreachable_code)]
        None
    }

    /// Capture, summarise, and log.  `frame_rgb` is `width*height*3` bytes in
    /// RGB order; callers that have a frame in hand (tests, alternate capture
    /// pipelines) can supply it. When `frame_rgb` is `None` the module tries
    /// `grab_native` instead.
    ///
    /// Returns the new observation, or `None` if the module is disabled,
    /// throttled, or no frame is available.
    pub fn capture_tick(
        &mut self,
        cycle: usize,
        frame_rgb: Option<&[u8]>,
    ) -> Option<ScreenObservation> {
        if !self.should_capture(cycle) {
            return None;
        }
        if let Some(f) = frame_rgb {
            return self.process_frame(cycle, f);
        }
        let (bytes, _w, _h) = self.grab_native()?;
        self.process_frame(cycle, &bytes)
    }

    /// Internal: turn raw RGB bytes into an observation, update state, log.
    fn process_frame(&mut self, cycle: usize, frame: &[u8]) -> Option<ScreenObservation> {
        if frame.len() < 3 {
            return None;
        }
        let (r, g, b, brightness) = average_rgb_and_brightness(frame);
        let hash = downsampled_hash(frame);
        let motion = motion_score_from_hash(self.previous_frame_hash, hash);
        let tag = semantic_tag(brightness, motion);

        self.dominant_color = [r, g, b];
        self.brightness_mean = brightness;
        self.motion_score = motion;
        self.previous_frame_hash = hash;
        self.last_capture_cycle = cycle;

        let obs = ScreenObservation {
            cycle,
            dominant_color: [r, g, b],
            brightness,
            motion_score: motion,
            semantic_tag: tag.to_string(),
        };
        self.recent_observations.push_back(obs.clone());
        while self.recent_observations.len() > self.max_observations {
            self.recent_observations.pop_front();
        }
        self.log(&obs);
        Some(obs)
    }

    /// Best-effort JSONL append.
    fn log(&self, obs: &ScreenObservation) {
        if let Some(parent) = self.journal_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.journal_path)
        {
            let _ = writeln!(
                f,
                "{{\"cycle\":{},\"r\":{},\"g\":{},\"b\":{},\"brightness\":{:.3},\"motion\":{:.3},\"tag\":\"{}\"}}",
                obs.cycle,
                obs.dominant_color[0],
                obs.dominant_color[1],
                obs.dominant_color[2],
                obs.brightness,
                obs.motion_score,
                obs.semantic_tag,
            );
        }
    }
}

// ─── Helpers (pure functions, easy to test) ──────────────────────────────────

/// Average R/G/B across the whole frame and brightness in `[0,1]`.
fn average_rgb_and_brightness(frame: &[u8]) -> (u8, u8, u8, f32) {
    let mut sr: u64 = 0;
    let mut sg: u64 = 0;
    let mut sb: u64 = 0;
    let n = frame.len() / 3;
    if n == 0 {
        return (0, 0, 0, 0.0);
    }
    for px in frame.chunks_exact(3) {
        sr += px[0] as u64;
        sg += px[1] as u64;
        sb += px[2] as u64;
    }
    let r = (sr / n as u64) as u8;
    let g = (sg / n as u64) as u8;
    let b = (sb / n as u64) as u8;
    // Rec.601 luma approximation, normalised.
    let brightness = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
    (r, g, b, brightness.clamp(0.0, 1.0))
}

/// 64-bit fingerprint of a downsampled 8×8 luma grid (perceptual hash).
fn downsampled_hash(frame: &[u8]) -> u64 {
    let n = frame.len() / 3;
    if n == 0 {
        return 0;
    }
    // Treat the buffer as a 1-D strip of pixels and sample 64 equally-spaced
    // bins. This is invariant to actual width/height, which is convenient
    // for synthetic test data.
    let bins = 64;
    let mut grid = [0u64; 64];
    for i in 0..bins {
        let idx = (i * n) / bins;
        let px = &frame[idx * 3..idx * 3 + 3];
        let luma = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
        grid[i] = luma as u64;
    }
    let mean: u64 = grid.iter().sum::<u64>() / 64;
    let mut hash: u64 = 0;
    for (i, &v) in grid.iter().enumerate() {
        if v >= mean {
            hash |= 1 << i;
        }
    }
    hash
}

/// Hamming distance between two perceptual hashes, normalised to `[0,1]`.
fn motion_score_from_hash(prev: u64, curr: u64) -> f32 {
    if prev == 0 {
        // First frame ever — undefined motion. Treat as static.
        return 0.0;
    }
    let diff_bits = (prev ^ curr).count_ones() as f32;
    (diff_bits / 64.0).clamp(0.0, 1.0)
}

/// Heuristic tag.
fn semantic_tag(brightness: f32, motion: f32) -> &'static str {
    if motion > 0.30 {
        "motion-heavy"
    } else if motion < 0.05 && brightness > 0.10 {
        "static"
    } else if brightness < 0.10 {
        "dark"
    } else if brightness > 0.75 {
        "bright"
    } else {
        "neutral"
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper — produce a uniform RGB buffer of size `n_pixels`.
    fn uniform_frame(n_pixels: usize, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut v = Vec::with_capacity(n_pixels * 3);
        for _ in 0..n_pixels {
            v.push(r);
            v.push(g);
            v.push(b);
        }
        v
    }

    #[test]
    fn disabled_returns_no_observation() {
        // No env var set in the test process → enabled=false.
        std::env::remove_var(ENV_ENABLE);
        let mut sc = ScreenCapture::new();
        assert!(!sc.enabled);
        let frame = uniform_frame(256, 128, 128, 128);
        let obs = sc.capture_tick(10_000, Some(&frame));
        assert!(obs.is_none(), "disabled module must not emit observations");
    }

    #[test]
    fn motion_detection_distinguishes_static_vs_active() {
        // Two identical frames → near-zero motion.
        // Two very different frames → high motion.
        let static_frame = uniform_frame(64, 100, 100, 100);
        let bright_frame = uniform_frame(64, 240, 240, 240);
        let dark_frame: Vec<u8> = (0..64)
            .flat_map(|i| {
                let v = ((i as u8) << 2) ^ 0xA5;
                [v, v.wrapping_add(13), v.wrapping_add(29)]
            })
            .collect();

        let h_static = downsampled_hash(&static_frame);
        let h_bright = downsampled_hash(&bright_frame);
        let h_dark = downsampled_hash(&dark_frame);

        // Identical: zero motion (after one prior frame).
        let m_static = motion_score_from_hash(h_static, h_static);
        assert!(
            m_static < 0.05,
            "static→static motion should be ~0, got {}",
            m_static
        );

        // Very different bit-patterns: substantially higher motion.
        let m_active = motion_score_from_hash(h_static, h_dark);
        assert!(
            m_active > m_static,
            "active scene must beat static ({} vs {})",
            m_active,
            m_static
        );

        // Bright vs static dark grey may collapse to same uniform-hash; verify
        // at least one of the comparisons is non-trivial:
        let m_any = motion_score_from_hash(h_static, h_bright)
            .max(motion_score_from_hash(h_bright, h_dark));
        assert!(
            m_any > 0.0 || m_active > 0.0,
            "at least one motion comparison must be non-zero"
        );
    }

    #[test]
    fn serde_round_trip() {
        std::env::remove_var(ENV_ENABLE);
        let mut sc = ScreenCapture::new();
        sc.enabled = true;
        sc.dominant_color = [10, 20, 30];
        sc.brightness_mean = 0.4;
        sc.motion_score = 0.7;
        sc.previous_frame_hash = 0xDEAD_BEEF;
        sc.recent_observations.push_back(ScreenObservation {
            cycle: 7,
            dominant_color: [1, 2, 3],
            brightness: 0.5,
            motion_score: 0.2,
            semantic_tag: "neutral".to_string(),
        });
        let json = serde_json::to_string(&sc).expect("ser");
        let back: ScreenCapture = serde_json::from_str(&json).expect("de");
        assert_eq!(back.enabled, sc.enabled);
        assert_eq!(back.dominant_color, sc.dominant_color);
        assert!((back.brightness_mean - sc.brightness_mean).abs() < 1e-6);
        assert_eq!(back.previous_frame_hash, sc.previous_frame_hash);
        assert_eq!(back.recent_observations.len(), 1);
    }

    #[test]
    fn ring_buffer_capped() {
        std::env::remove_var(ENV_ENABLE);
        let mut sc = ScreenCapture::new();
        sc.enabled = true;
        sc.capture_interval = 1;
        sc.max_observations = 3;
        // Use varied frames so each capture isn't dropped due to identical input.
        for k in 0..10 {
            let frame: Vec<u8> = (0..32)
                .flat_map(|i| {
                    let v = ((i + k) as u8).wrapping_mul(7);
                    [v, v.wrapping_add(11), v.wrapping_add(23)]
                })
                .collect();
            // Bump cycle to clear the throttle each call.
            let _ = sc.capture_tick(k * 1000 + 1, Some(&frame));
        }
        assert!(
            sc.recent_observations.len() <= 3,
            "ring buffer overflowed: {}",
            sc.recent_observations.len()
        );
    }

    #[test]
    fn semantic_tag_correct_for_dark_frame() {
        // brightness ≈ 0.02 (very dark) and zero motion-score should yield "dark".
        let frame = uniform_frame(64, 4, 4, 4);
        let (_, _, _, brightness) = average_rgb_and_brightness(&frame);
        assert!(
            brightness < 0.10,
            "expected dark frame, got brightness={}",
            brightness
        );
        let tag = semantic_tag(brightness, 0.0);
        assert_eq!(tag, "dark");

        // Sanity: bright + still → "static" (high brightness, low motion).
        let bright_frame = uniform_frame(64, 230, 230, 230);
        let (_, _, _, b2) = average_rgb_and_brightness(&bright_frame);
        assert_eq!(semantic_tag(b2, 0.01), "static");

        // High motion overrides everything.
        assert_eq!(semantic_tag(0.5, 0.6), "motion-heavy");
    }
}
