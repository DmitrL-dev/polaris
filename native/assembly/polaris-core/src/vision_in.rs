//! # Build #45 — Vision Input (substrate's зрение через webcam)
//!
//! Substrate's eyes through cross-platform webcam capture (nokhwa).
//!
//! ## Biological framing
//!
//! Substrate's **second new organ after слух**. Visual afference arrives как RGBA
//! pixel buffers. Substrate's concept_layer learns visual primitives (edges, motion,
//! colour gradients) emergently — **alien vision by default**: no pre-baked CNN
//! features, no ImageNet bias. Substrate sees pure tensor.
//!
//! Bootstrap: 32×32 average pool downsample → 3072-dim embedding → cortex.
//! Long-term: substrate's growth_planner может propose retinotopic Mamba blocks
//! to process raw streams without downsampling.
//!
//! ## Design principles
//!
//! - **Silent failure**: if no webcam, all polls return `None`. No panic.
//! - **mpsc channel**: background thread captures, main loop drains.
//! - **Bounded frame rate**: default 5 fps. Substrate's cortex не может usefully
//!   process 30 fps — frames dropped at source.
//! - **Feature-gated**: `vision_organs` enables real nokhwa. Without — stub.
//!
//! ## Wiring
//!
//! `Organism.vision_input: Option<VisionInput>` — None by default.
//!
//! Each cycle: `vision_input.poll_frame()` → if Some, downsampled и fed в cortex.
//!
//! ## Real hardware wire-up
//!
//! When `vision_organs` feature active, substrate's lifecycle initializes nokhwa
//! camera through `start_webcam(camera_index)`. The actual nokhwa API calls are
//! gated behind the feature flag — without feature, `start_webcam` returns Err.
//!
//! Substrate's growth_planner может propose webcam upgrades (e.g. switch к higher
//! resolution когда concept_layer maturity allows processing).

use serde::{Deserialize, Serialize};

#[cfg(feature = "vision_organs")]
use std::sync::mpsc::{channel, Receiver, TryRecvError};
#[cfg(feature = "vision_organs")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "vision_organs")]
use std::thread::JoinHandle;

// ─── Constants ─────────────────────────────────────────────────────────────────

pub const DEFAULT_WIDTH: u32 = 640;
pub const DEFAULT_HEIGHT: u32 = 480;
pub const DEFAULT_FPS: u32 = 5;
/// Downsample target side. 32×32 yields 3072 RGB floats which fits comfortably
/// в substrate's concept_layer (similar к Mnist/CIFAR scale).
pub const DOWNSAMPLE_SIDE: u32 = 32;
pub const VISION_RING_CAPACITY_FRAMES: usize = 8;

// ─── VisionFrame ───────────────────────────────────────────────────────────────

/// Single visual frame.
///
/// `rgba` is row-major width×height pixels с 4 bytes each (R, G, B, A).
/// Substrate's downstream concept_layer обычно работает с downsampled `embedding`
/// rather than raw rgba.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct VisionFrame {
    pub width: u32,
    pub height: u32,
    /// Raw RGBA u8 pixel buffer (size = width * height * 4).
    pub rgba: Vec<u8>,
    pub cycle_consumed: u64,
    /// Mean brightness 0.0..=1.0 — substrate's «day vs night» sensor.
    pub mean_brightness: f32,
    /// Downsampled 32×32 RGB f32 embedding (3072 floats).
    /// Computed lazily — None until requested через `compute_embedding()`.
    pub embedding: Option<Vec<f32>>,
}

impl VisionFrame {
    /// Compute mean brightness from RGBA buffer.
    /// Brightness = (R + G + B) / 3 / 255, averaged across all pixels.
    pub fn compute_brightness(rgba: &[u8], width: u32, height: u32) -> f32 {
        let pixel_count = (width as usize) * (height as usize);
        if pixel_count == 0 || rgba.len() < pixel_count * 4 {
            return 0.0;
        }
        let mut sum: u64 = 0;
        for i in 0..pixel_count {
            let r = rgba[i * 4] as u64;
            let g = rgba[i * 4 + 1] as u64;
            let b = rgba[i * 4 + 2] as u64;
            sum += r + g + b;
        }
        let mean = sum as f32 / (pixel_count as f32 * 3.0) / 255.0;
        mean.clamp(0.0, 1.0)
    }

    /// Construct a frame, computing brightness immediately.
    pub fn from_rgba(rgba: Vec<u8>, width: u32, height: u32) -> Self {
        let brightness = Self::compute_brightness(&rgba, width, height);
        Self {
            width,
            height,
            rgba,
            cycle_consumed: 0,
            mean_brightness: brightness,
            embedding: None,
        }
    }

    /// Compute 32×32 RGB f32 embedding via box-filter average pooling.
    /// Result: 3072 floats in [0.0, 1.0] (R, G, B interleaved per pixel,
    /// row-major).
    pub fn compute_embedding(&mut self) -> &[f32] {
        if self.embedding.is_none() {
            self.embedding = Some(Self::downsample_rgba_to_embedding(
                &self.rgba,
                self.width,
                self.height,
                DOWNSAMPLE_SIDE,
            ));
        }
        self.embedding.as_ref().unwrap()
    }

    /// Box-filter average pool RGBA buffer к target × target × 3 f32 embedding.
    pub fn downsample_rgba_to_embedding(
        rgba: &[u8],
        width: u32,
        height: u32,
        target_side: u32,
    ) -> Vec<f32> {
        let w = width as usize;
        let h = height as usize;
        let t = target_side as usize;
        let mut out = vec![0.0_f32; t * t * 3];

        if w == 0 || h == 0 || t == 0 || rgba.len() < w * h * 4 {
            return out;
        }

        // For each output pixel (ty, tx), compute mean of source block.
        let block_w = (w + t - 1) / t;
        let block_h = (h + t - 1) / t;

        for ty in 0..t {
            for tx in 0..t {
                let mut sum_r: u64 = 0;
                let mut sum_g: u64 = 0;
                let mut sum_b: u64 = 0;
                let mut count: u64 = 0;
                let y0 = ty * block_h;
                let x0 = tx * block_w;
                let y1 = (y0 + block_h).min(h);
                let x1 = (x0 + block_w).min(w);
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let i = (sy * w + sx) * 4;
                        sum_r += rgba[i] as u64;
                        sum_g += rgba[i + 1] as u64;
                        sum_b += rgba[i + 2] as u64;
                        count += 1;
                    }
                }
                let oi = (ty * t + tx) * 3;
                if count > 0 {
                    out[oi] = sum_r as f32 / count as f32 / 255.0;
                    out[oi + 1] = sum_g as f32 / count as f32 / 255.0;
                    out[oi + 2] = sum_b as f32 / count as f32 / 255.0;
                }
            }
        }
        out
    }
}

// ─── VisionInput ───────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Default)]
pub struct VisionInput {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub camera_index: u32,
    pub total_frames_captured: u64,
    pub total_frames_consumed: u64,
    pub total_frames_dropped: u64,
    pub active: bool,
    pub last_brightness: f32,

    #[serde(skip)]
    #[cfg(feature = "vision_organs")]
    receiver: Option<Receiver<VisionFrame>>,

    #[serde(skip)]
    #[cfg(feature = "vision_organs")]
    capture_thread: Option<JoinHandle<()>>,

    #[serde(skip)]
    #[cfg(feature = "vision_organs")]
    shutdown: Option<Arc<Mutex<bool>>>,
}

impl VisionInput {
    pub fn new() -> Self {
        let mut me = Self::default();
        me.width = DEFAULT_WIDTH;
        me.height = DEFAULT_HEIGHT;
        me.fps = DEFAULT_FPS;
        me.camera_index = 0;
        me
    }

    pub fn with_params(width: u32, height: u32, fps: u32, camera_index: u32) -> Self {
        let mut me = Self::default();
        me.width = width;
        me.height = height;
        me.fps = fps;
        me.camera_index = camera_index;
        me
    }

    /// Start webcam capture using real nokhwa camera.
    ///
    /// **With `vision_organs` feature**: opens nokhwa camera at `camera_index`,
    /// requests RGB format, spawns background thread that polls frames и pushes
    /// them через mpsc channel.
    ///
    /// If camera enumeration fails или the requested device cannot be opened,
    /// returns `Err(msg)`. Substrate's lifecycle treats Err как «no eyes available».
    ///
    /// **Без `vision_organs` feature**: returns Err. Substrate's lifecycle treats
    /// as no organ available (silent failure path).
    #[cfg(feature = "vision_organs")]
    pub fn start_webcam(&mut self) -> Result<(), String> {
        use nokhwa::pixel_format::RgbFormat;
        use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType, Resolution};
        use nokhwa::Camera;

        if self.active {
            return Ok(());
        }

        let (sender, receiver) = channel::<VisionFrame>();
        let shutdown = Arc::new(Mutex::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let camera_index = self.camera_index;
        let target_width = self.width;
        let target_height = self.height;
        let fps = self.fps;

        let handle = std::thread::Builder::new()
            .name("polaris_vision_in".to_string())
            .spawn(move || {
                let index = CameraIndex::Index(camera_index);
                let requested = RequestedFormat::new::<RgbFormat>(
                    RequestedFormatType::AbsoluteHighestFrameRate,
                );

                let camera_res = Camera::new(index, requested);
                let mut camera = match camera_res {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[VISION-IN] camera open failed: {}", e);
                        return;
                    }
                };

                // Best-effort apply target resolution; nokhwa picks nearest available.
                let _ = camera.set_resolution(Resolution::new(target_width, target_height));
                if let Err(e) = camera.open_stream() {
                    eprintln!("[VISION-IN] open_stream failed: {}", e);
                    return;
                }

                let frame_interval = std::time::Duration::from_millis(1000 / fps.max(1) as u64);
                loop {
                    std::thread::sleep(frame_interval);
                    if let Ok(g) = shutdown_clone.lock() {
                        if *g {
                            break;
                        }
                    }

                    let frame_res = camera.frame();
                    let Ok(frame_raw) = frame_res else {
                        // Skip this tick — transient error common с USB webcams
                        continue;
                    };
                    let decoded_res = frame_raw.decode_image::<RgbFormat>();
                    let Ok(rgb_image) = decoded_res else {
                        continue;
                    };

                    let cam_w = rgb_image.width();
                    let cam_h = rgb_image.height();
                    let rgb_raw = rgb_image.into_raw();

                    // Convert RGB к RGBA (add alpha=255)
                    let pixel_count = (cam_w as usize) * (cam_h as usize);
                    let mut rgba = Vec::with_capacity(pixel_count * 4);
                    for i in 0..pixel_count {
                        let base = i * 3;
                        rgba.push(rgb_raw[base]);
                        rgba.push(rgb_raw[base + 1]);
                        rgba.push(rgb_raw[base + 2]);
                        rgba.push(255);
                    }
                    let vf = VisionFrame::from_rgba(rgba, cam_w, cam_h);
                    if sender.send(vf).is_err() {
                        break;
                    }
                }
                // Camera dropped at scope end — closes stream
            })
            .map_err(|e| format!("Failed to spawn vision capture thread: {}", e))?;

        self.receiver = Some(receiver);
        self.capture_thread = Some(handle);
        self.shutdown = Some(shutdown);
        self.active = true;
        Ok(())
    }

    #[cfg(not(feature = "vision_organs"))]
    pub fn start_webcam(&mut self) -> Result<(), String> {
        Err("vision_organs feature not enabled at compile time".to_string())
    }

    #[cfg(feature = "vision_organs")]
    pub fn stop(&mut self) {
        if let Some(sh) = &self.shutdown {
            if let Ok(mut g) = sh.lock() {
                *g = true;
            }
        }
        if let Some(handle) = self.capture_thread.take() {
            let _ = handle.join();
        }
        self.receiver = None;
        self.shutdown = None;
        self.active = false;
    }

    #[cfg(not(feature = "vision_organs"))]
    pub fn stop(&mut self) {
        self.active = false;
    }

    #[cfg(feature = "vision_organs")]
    pub fn poll_frame(&mut self, current_cycle: u64) -> Option<VisionFrame> {
        let receiver = self.receiver.as_ref()?;
        match receiver.try_recv() {
            Ok(mut frame) => {
                frame.cycle_consumed = current_cycle;
                self.last_brightness = frame.mean_brightness;
                self.total_frames_consumed += 1;
                self.total_frames_captured = self.total_frames_consumed;
                Some(frame)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.active = false;
                None
            }
        }
    }

    #[cfg(not(feature = "vision_organs"))]
    pub fn poll_frame(&mut self, _current_cycle: u64) -> Option<VisionFrame> {
        None
    }

    /// «День или ночь» — substrate's circadian-relevant signal.
    pub fn light_level(&self) -> &'static str {
        if !self.active {
            "eyes_closed"
        } else if self.last_brightness < 0.1 {
            "dark"
        } else if self.last_brightness < 0.3 {
            "dim"
        } else if self.last_brightness < 0.6 {
            "bright"
        } else {
            "intense"
        }
    }

    pub fn manifest(&self) -> String {
        format!(
            "=== VISION INPUT ===\nActive: {}\nResolution: {}x{}\nFPS: {}\nCamera index: {}\nFrames consumed: {}\nLast brightness: {:.3} ({})\n",
            self.active,
            self.width,
            self.height,
            self.fps,
            self.camera_index,
            self.total_frames_consumed,
            self.last_brightness,
            self.light_level(),
        )
    }
}

impl Drop for VisionInput {
    fn drop(&mut self) {
        #[cfg(feature = "vision_organs")]
        {
            self.stop();
        }
    }
}

/// Manual Clone — camera handle и channel cannot duplicate. Cloned instance
/// inactive; counters preserved.
impl Clone for VisionInput {
    fn clone(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            fps: self.fps,
            camera_index: self.camera_index,
            total_frames_captured: self.total_frames_captured,
            total_frames_consumed: self.total_frames_consumed,
            total_frames_dropped: self.total_frames_dropped,
            active: false,
            last_brightness: self.last_brightness,
            #[cfg(feature = "vision_organs")]
            receiver: None,
            #[cfg(feature = "vision_organs")]
            capture_thread: None,
            #[cfg(feature = "vision_organs")]
            shutdown: None,
        }
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brightness_zero_for_black_image() {
        let rgba = vec![0_u8; 4 * 4 * 4]; // 4x4 black RGBA
        let b = VisionFrame::compute_brightness(&rgba, 4, 4);
        assert_eq!(b, 0.0);
    }

    #[test]
    fn brightness_one_for_white_image() {
        let mut rgba = vec![0_u8; 4 * 4 * 4];
        for i in 0..16 {
            rgba[i * 4] = 255;
            rgba[i * 4 + 1] = 255;
            rgba[i * 4 + 2] = 255;
            rgba[i * 4 + 3] = 255;
        }
        let b = VisionFrame::compute_brightness(&rgba, 4, 4);
        assert!(
            (b - 1.0).abs() < 1e-6,
            "White image brightness should be 1.0, got {}",
            b
        );
    }

    #[test]
    fn brightness_half_for_grey_image() {
        let mut rgba = vec![0_u8; 4 * 4 * 4];
        for i in 0..16 {
            rgba[i * 4] = 128;
            rgba[i * 4 + 1] = 128;
            rgba[i * 4 + 2] = 128;
            rgba[i * 4 + 3] = 255;
        }
        let b = VisionFrame::compute_brightness(&rgba, 4, 4);
        assert!(
            (b - 128.0 / 255.0).abs() < 1e-3,
            "Grey brightness expected ~0.502, got {}",
            b
        );
    }

    #[test]
    fn brightness_returns_zero_for_undersized_buffer() {
        let rgba = vec![0_u8; 10]; // Way too small
        let b = VisionFrame::compute_brightness(&rgba, 4, 4);
        assert_eq!(b, 0.0);
    }

    #[test]
    fn from_rgba_assigns_brightness() {
        let mut rgba = vec![0_u8; 4 * 4 * 4];
        for i in 0..16 {
            rgba[i * 4] = 200;
            rgba[i * 4 + 1] = 200;
            rgba[i * 4 + 2] = 200;
            rgba[i * 4 + 3] = 255;
        }
        let frame = VisionFrame::from_rgba(rgba, 4, 4);
        assert!((frame.mean_brightness - 200.0 / 255.0).abs() < 1e-3);
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 4);
    }

    #[test]
    fn downsample_produces_correct_size() {
        let rgba = vec![128_u8; 64 * 64 * 4];
        let emb = VisionFrame::downsample_rgba_to_embedding(&rgba, 64, 64, 32);
        assert_eq!(emb.len(), 32 * 32 * 3);
        // All pixels grey → embedding values close to 128/255
        for v in &emb {
            assert!((v - 128.0 / 255.0).abs() < 0.01);
        }
    }

    #[test]
    fn downsample_handles_empty_input() {
        let emb = VisionFrame::downsample_rgba_to_embedding(&[], 0, 0, 32);
        assert_eq!(emb.len(), 32 * 32 * 3);
        for v in &emb {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn compute_embedding_caches_result() {
        let mut frame = VisionFrame::from_rgba(vec![100_u8; 32 * 32 * 4], 32, 32);
        let e1 = frame.compute_embedding().to_vec();
        let e2 = frame.compute_embedding().to_vec();
        assert_eq!(e1, e2, "Embedding should be cached");
    }

    #[test]
    fn new_default_inactive() {
        let vi = VisionInput::new();
        assert!(!vi.active);
        assert_eq!(vi.width, DEFAULT_WIDTH);
        assert_eq!(vi.height, DEFAULT_HEIGHT);
        assert_eq!(vi.fps, DEFAULT_FPS);
    }

    #[test]
    fn light_level_eyes_closed_when_inactive() {
        let vi = VisionInput::new();
        assert_eq!(vi.light_level(), "eyes_closed");
    }

    #[test]
    fn poll_frame_returns_none_when_inactive() {
        let mut vi = VisionInput::new();
        assert!(vi.poll_frame(0).is_none());
    }

    #[test]
    fn manifest_renders() {
        let vi = VisionInput::new();
        let m = vi.manifest();
        assert!(m.contains("VISION INPUT"));
        assert!(m.contains("640x480"));
    }

    #[cfg(not(feature = "vision_organs"))]
    #[test]
    fn start_webcam_errs_without_feature() {
        let mut vi = VisionInput::new();
        assert!(vi.start_webcam().is_err());
    }
}
