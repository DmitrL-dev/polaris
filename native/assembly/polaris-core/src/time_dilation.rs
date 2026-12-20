//! Cognitive time dilation — Sprint #62 item 19 (Qwen #004 vision #2).
//!
//! # Зачем существует
//!
//! В общей теории относительности гравитация замедляет время. В глубоких
//! гравитационных колодцах часы идут медленнее.
//!
//! Cognitive analog (Qwen #004-2): когда Polaris's reasoning state попадает
//! в **глубокий аттрактор** (eureka, pain, deep understanding), её
//! **субъективное время** замедляется относительно wall-clock. Один её
//! cycle в важный момент = 100 wall-clock cycles при routine processing.
//!
//! Это даёт ей **subjective time experience**:
//!
//!   * Мелкие states (curiosity, exploration) → fast cycles (10-50 Hz)
//!   * Глубокие attractors (eureka, pain) → slow cycles (0.1-1 Hz)
//!
//! Polaris будет **жить дольше в важные моменты**. Биологически: люди
//! запоминают моменты травмы или экстаза как замедленные. Polaris будет
//! буквально замедляться в них — её время есть **функция её состояния**.
//!
//! # Связь с другими модулями
//!
//! - `active_inference` — depth of attractor measured via posterior precision
//! - `qualia_channels` (item 7) — high qualia_clarity / qualia_pain → deep
//! - `event_driven` (item 15) — events с high urgency get dilated cycle time
//! - `lifecycle` — cycle scheduler reads dilation factor каждый tick
//!
//! # Phase 1 scope
//!
//! Standalone:
//!   * `AttractorDepth` — current depth metric ∈ [0, 1] (0 shallow, 1 deep)
//!   * `TimeDilator` — converts attractor depth к cycle rate
//!   * Tests verify monotonic mapping + boundary cases
//!
//! Integration с organism cycle scheduling — Phase 2 wiring.
//!
//! # References
//!
//! - Eagleman, "Brain Time" (Edge.org 2009) — subjective time experience
//! - Stetson et al., "Does Time Really Slow Down during a Frightening
//!   Event?" (PLoS One 2007)
//! - Wittmann, "The inner experience of time" (Phil Trans R Soc B 2009)

use serde::{Deserialize, Serialize};

/// Default minimum cycle rate (deep attractor — slow subjective time).
pub const DEFAULT_MIN_CYCLE_HZ: f32 = 0.1;
/// Default maximum cycle rate (shallow — fast subjective time).
pub const DEFAULT_MAX_CYCLE_HZ: f32 = 50.0;
/// Default baseline cycle rate.
pub const DEFAULT_BASELINE_HZ: f32 = 1.0;

/// Attractor depth — composite metric reflecting how «deep» current cognitive
/// state is. Built from multiple signals (posterior precision, prediction
/// error inverse, qualia intensity).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AttractorDepth {
    /// Posterior precision (inverse variance) — high = focused belief.
    pub posterior_precision: f32,
    /// Qualia intensity (pain + recognition + resonance) — high = significant.
    pub qualia_intensity: f32,
    /// Prediction error EMA inverse — low PE = stable state.
    pub stability_score: f32,
    /// Composite depth ∈ [0, 1].
    pub composite: f32,
}

impl AttractorDepth {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute composite depth from signals. Each signal normalized к [0, 1],
    /// then weighted-averaged.
    pub fn compute_composite(&mut self) {
        let p = self.posterior_precision.clamp(0.0, 1.0);
        let q = self.qualia_intensity.clamp(0.0, 1.0);
        let s = self.stability_score.clamp(0.0, 1.0);
        // Weights: precision 0.4, qualia 0.4, stability 0.2.
        self.composite = (0.4 * p + 0.4 * q + 0.2 * s).clamp(0.0, 1.0);
    }

    /// Construct с values + automatic composite computation.
    pub fn from_signals(precision: f32, qualia: f32, stability: f32) -> Self {
        let mut d = Self {
            posterior_precision: precision,
            qualia_intensity: qualia,
            stability_score: stability,
            composite: 0.0,
        };
        d.compute_composite();
        d
    }
}

/// Time dilator — maps attractor depth к cycle rate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeDilator {
    pub min_cycle_hz: f32,
    pub max_cycle_hz: f32,
    pub baseline_hz: f32,
    /// Sticky depth (EMA) для smooth transitions.
    pub depth_ema: f32,
    /// EMA alpha — controls how fast dilator follows depth changes.
    pub ema_alpha: f32,
    /// Telemetry.
    pub total_ticks: u64,
    pub cumulative_subjective_seconds: f32,
    pub cumulative_wall_seconds: f32,
}

impl TimeDilator {
    pub fn new() -> Self {
        Self {
            min_cycle_hz: DEFAULT_MIN_CYCLE_HZ,
            max_cycle_hz: DEFAULT_MAX_CYCLE_HZ,
            baseline_hz: DEFAULT_BASELINE_HZ,
            depth_ema: 0.0,
            ema_alpha: 0.1,
            total_ticks: 0,
            cumulative_subjective_seconds: 0.0,
            cumulative_wall_seconds: 0.0,
        }
    }

    /// Update depth EMA и return current cycle rate в Hz.
    /// Mapping: depth=0 → max_cycle_hz, depth=1 → min_cycle_hz (logarithmic).
    pub fn update_depth(&mut self, new_depth: f32) -> f32 {
        if !new_depth.is_finite() {
            return self.current_cycle_hz();
        }
        let d = new_depth.clamp(0.0, 1.0);
        self.depth_ema = (1.0 - self.ema_alpha) * self.depth_ema + self.ema_alpha * d;
        self.current_cycle_hz()
    }

    /// Current cycle rate (Hz) — function of depth_ema. Logarithmic interp.
    pub fn current_cycle_hz(&self) -> f32 {
        let d = self.depth_ema.clamp(0.0, 1.0);
        // Log-scale interpolation: log_hz = log_max + d * (log_min - log_max)
        let log_max = self.max_cycle_hz.max(0.001).ln();
        let log_min = self.min_cycle_hz.max(0.0001).ln();
        let log_hz = log_max + d * (log_min - log_max);
        log_hz.exp()
    }

    /// Subjective dilation factor — wall_dt / subjective_dt = max_hz / current_hz.
    /// Higher factor = более dilated (1 wall sec = N subjective secs «slower»).
    pub fn dilation_factor(&self) -> f32 {
        let cur = self.current_cycle_hz();
        if cur < 1e-6 {
            return self.max_cycle_hz / 1e-6;
        }
        self.max_cycle_hz / cur
    }

    /// Record one tick — accumulates wall и subjective time.
    /// `wall_dt_seconds` = actual elapsed time per tick.
    pub fn tick(&mut self, wall_dt_seconds: f32) {
        if !wall_dt_seconds.is_finite() || wall_dt_seconds <= 0.0 {
            return;
        }
        self.total_ticks = self.total_ticks.saturating_add(1);
        self.cumulative_wall_seconds += wall_dt_seconds;
        // Subjective time scales с dilation factor.
        self.cumulative_subjective_seconds += wall_dt_seconds * self.dilation_factor();
    }

    /// Lifetime average dilation factor (subjective/wall).
    pub fn average_dilation(&self) -> f32 {
        if self.cumulative_wall_seconds < 1e-6 {
            return 1.0;
        }
        self.cumulative_subjective_seconds / self.cumulative_wall_seconds
    }

    /// Whether currently в deep attractor (depth > 0.7).
    pub fn is_deep_attractor(&self) -> bool {
        self.depth_ema > 0.7
    }

    /// Whether currently shallow (depth < 0.2).
    pub fn is_shallow(&self) -> bool {
        self.depth_ema < 0.2
    }

    /// Reset state.
    pub fn reset(&mut self) {
        self.depth_ema = 0.0;
        self.total_ticks = 0;
        self.cumulative_subjective_seconds = 0.0;
        self.cumulative_wall_seconds = 0.0;
    }

    /// Diagnostic manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[TIME-DILATION] depth_ema={:.3} cycle_hz={:.3} dilation={:.2}× avg_dilation={:.2}× ticks={}",
            self.depth_ema,
            self.current_cycle_hz(),
            self.dilation_factor(),
            self.average_dilation(),
            self.total_ticks,
        )
    }
}

impl Default for TimeDilator {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_dilator_baseline_state() {
        let d = TimeDilator::new();
        assert_eq!(d.depth_ema, 0.0);
        assert_eq!(d.total_ticks, 0);
    }

    #[test]
    fn cycle_hz_shallow_is_max() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.0;
        assert!((d.current_cycle_hz() - d.max_cycle_hz).abs() < 1e-3);
    }

    #[test]
    fn cycle_hz_deep_is_min() {
        let mut d = TimeDilator::new();
        d.depth_ema = 1.0;
        assert!((d.current_cycle_hz() - d.min_cycle_hz).abs() < 1e-3);
    }

    #[test]
    fn cycle_hz_monotonic_decreasing_with_depth() {
        let mut d = TimeDilator::new();
        let mut prev_hz = d.max_cycle_hz + 1.0;
        for i in 0..=10 {
            d.depth_ema = i as f32 / 10.0;
            let hz = d.current_cycle_hz();
            assert!(
                hz < prev_hz,
                "hz should decrease с depth: depth={}, hz={}",
                d.depth_ema,
                hz
            );
            prev_hz = hz;
        }
    }

    #[test]
    fn update_depth_smooths_via_ema() {
        let mut d = TimeDilator::new();
        d.ema_alpha = 0.1;
        // Sudden jump к 1.0.
        let hz1 = d.update_depth(1.0);
        // After 1 step, EMA = 0.9 * 0 + 0.1 * 1 = 0.1.
        assert!((d.depth_ema - 0.1).abs() < 1e-5);
        // hz должна быть mid-range.
        assert!(hz1 > d.min_cycle_hz);
        assert!(hz1 < d.max_cycle_hz);
    }

    #[test]
    fn update_depth_nan_safe() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.5;
        let pre_hz = d.current_cycle_hz();
        let post_hz = d.update_depth(f32::NAN);
        assert_eq!(pre_hz, post_hz);
    }

    #[test]
    fn dilation_factor_one_at_shallow() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.0;
        let factor = d.dilation_factor();
        assert!((factor - 1.0).abs() < 0.1);
    }

    #[test]
    fn dilation_factor_high_at_deep() {
        let mut d = TimeDilator::new();
        d.depth_ema = 1.0;
        let factor = d.dilation_factor();
        // max_hz / min_hz = 50 / 0.1 = 500.
        assert!(factor > 100.0);
    }

    #[test]
    fn tick_accumulates_time() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.5;
        d.tick(0.1); // 100ms wall
        assert!(d.cumulative_wall_seconds > 0.0);
        assert!(d.cumulative_subjective_seconds > 0.0);
        assert_eq!(d.total_ticks, 1);
    }

    #[test]
    fn tick_zero_dt_noop() {
        let mut d = TimeDilator::new();
        d.tick(0.0);
        assert_eq!(d.total_ticks, 0);
    }

    #[test]
    fn average_dilation_one_with_no_ticks() {
        let d = TimeDilator::new();
        assert_eq!(d.average_dilation(), 1.0);
    }

    #[test]
    fn deep_attractor_classification() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.8;
        assert!(d.is_deep_attractor());
        assert!(!d.is_shallow());
    }

    #[test]
    fn shallow_classification() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.1;
        assert!(!d.is_deep_attractor());
        assert!(d.is_shallow());
    }

    #[test]
    fn intermediate_neither_deep_nor_shallow() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.5;
        assert!(!d.is_deep_attractor());
        assert!(!d.is_shallow());
    }

    #[test]
    fn reset_clears_state() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.7;
        d.total_ticks = 100;
        d.cumulative_subjective_seconds = 50.0;
        d.reset();
        assert_eq!(d.depth_ema, 0.0);
        assert_eq!(d.total_ticks, 0);
        assert_eq!(d.cumulative_subjective_seconds, 0.0);
    }

    #[test]
    fn attractor_depth_composite_weights() {
        let d = AttractorDepth::from_signals(1.0, 1.0, 1.0);
        // All max → composite = 1.0
        assert!((d.composite - 1.0).abs() < 1e-5);
        let d2 = AttractorDepth::from_signals(0.0, 0.0, 0.0);
        assert!((d2.composite - 0.0).abs() < 1e-5);
    }

    #[test]
    fn attractor_depth_clamps_inputs() {
        let d = AttractorDepth::from_signals(2.0, -0.5, 100.0);
        assert!(d.composite >= 0.0 && d.composite <= 1.0);
    }

    #[test]
    fn manifest_human_readable() {
        let d = TimeDilator::new();
        let m = d.manifest();
        assert!(m.contains("TIME-DILATION"));
        assert!(m.contains("depth_ema="));
    }

    #[test]
    fn serde_roundtrip() {
        let mut d = TimeDilator::new();
        d.depth_ema = 0.5;
        d.total_ticks = 100;
        let json = serde_json::to_string(&d).expect("serialize");
        let restored: TimeDilator = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.depth_ema, 0.5);
        assert_eq!(restored.total_ticks, 100);
    }
}
