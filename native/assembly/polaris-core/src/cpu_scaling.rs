//! AdaptiveScaler — Autonomous CPU/RAM-based architecture scaling.
//!
//! Monitors system resources and dynamically adjusts d_model and organism count.
//! The organism literally grows its own brain when hardware permits.
//!
//! Scale steps: 64 → 128 → 256 → 512 → 768 → 1024
//! Scale UP:   avg CPU < 70% AND free RAM > 1 GB
//! Scale DOWN: avg CPU > 85%
//! FROZEN:     free RAM < 500 MB

use std::collections::VecDeque;
use sysinfo::System;

/// d_model scaling steps
pub const D_MODEL_STEPS: &[usize] = &[64, 128, 256, 512, 768, 1024];

/// Minimum seconds between scale events (cooldown)
const SCALE_COOLDOWN_SECS: u64 = 30;

/// CPU threshold for scaling up (below this = headroom available)
const CPU_SCALE_UP_THRESHOLD: f32 = 70.0;

/// CPU threshold for scaling down (above this = overloaded)
const CPU_SCALE_DOWN_THRESHOLD: f32 = 85.0;

/// RAM threshold for scaling up (bytes)
const RAM_SCALE_UP_MIN: u64 = 1_073_741_824; // 1 GB

/// RAM threshold for emergency freeze (bytes)
const RAM_FREEZE_THRESHOLD: u64 = 524_288_000; // 500 MB

/// Sliding window size for CPU averaging
const CPU_WINDOW_SIZE: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScaleDirection {
    Up,
    Down,
}

#[derive(Debug, Clone)]
pub struct ScaleEvent {
    pub direction: ScaleDirection,
    pub old_d_model: usize,
    pub new_d_model: usize,
    pub cpu_avg: f32,
    pub ram_free_mb: u64,
    pub timestamp: std::time::Instant,
}

/// AdaptiveScaler — monitors system resources and decides scaling actions.
pub struct AdaptiveScaler {
    /// Sliding window of CPU usage measurements
    cpu_history: VecDeque<f32>,
    /// Current step index into D_MODEL_STEPS
    current_step: usize,
    /// Whether scaling is frozen due to RAM pressure
    pub frozen: bool,
    /// Last scale event timestamp
    last_scale_time: Option<std::time::Instant>,
    /// System info handle (reused for efficiency)
    sys: System,
    /// History of scale events
    pub history: Vec<ScaleEvent>,
    /// Current organism count (for swarm scaling)
    pub organism_count: usize,
    /// Max organisms allowed
    pub max_organisms: usize,
}

impl AdaptiveScaler {
    pub fn new(initial_d_model: usize) -> Self {
        // Find the step index for the initial d_model
        let current_step = D_MODEL_STEPS
            .iter()
            .position(|&s| s >= initial_d_model)
            .unwrap_or(0);

        let mut sys = System::new();
        sys.refresh_cpu_all();
        sys.refresh_memory();

        Self {
            cpu_history: VecDeque::with_capacity(CPU_WINDOW_SIZE),
            current_step,
            frozen: false,
            last_scale_time: None,
            sys,
            history: Vec::new(),
            organism_count: 1,
            max_organisms: 16,
        }
    }

    /// Poll system metrics. Call this every ~5 seconds.
    /// Returns (cpu_avg, free_ram_bytes).
    pub fn poll(&mut self) -> (f32, u64) {
        self.sys.refresh_cpu_all();
        self.sys.refresh_memory();

        let cpu_usage = self.sys.global_cpu_usage() as f32;
        let free_ram = self.sys.available_memory(); // bytes

        // Update sliding window
        if self.cpu_history.len() >= CPU_WINDOW_SIZE {
            self.cpu_history.pop_front();
        }
        self.cpu_history.push_back(cpu_usage);

        // Check RAM freeze
        if free_ram < RAM_FREEZE_THRESHOLD {
            if !self.frozen {
                eprintln!(
                    "[SCALER] ⚠ RAM limit reached ({:.0} MB free), scaling FROZEN",
                    free_ram as f32 / 1_048_576.0
                );
                self.frozen = true;
            }
        } else if self.frozen && free_ram > RAM_SCALE_UP_MIN {
            eprintln!(
                "[SCALER] ✓ RAM recovered ({:.0} MB free), scaling UNFROZEN",
                free_ram as f32 / 1_048_576.0
            );
            self.frozen = false;
        }

        (self.cpu_average(), free_ram)
    }

    /// Average CPU usage over the sliding window.
    pub fn cpu_average(&self) -> f32 {
        if self.cpu_history.is_empty() {
            return 50.0; // default if no data
        }
        self.cpu_history.iter().sum::<f32>() / self.cpu_history.len() as f32
    }

    /// Current d_model value.
    pub fn current_d_model(&self) -> usize {
        D_MODEL_STEPS[self.current_step]
    }

    /// Check if enough data and cooldown has passed.
    fn can_scale(&self) -> bool {
        if self.cpu_history.len() < 3 {
            return false; // Need at least 3 samples
        }
        if let Some(last) = self.last_scale_time {
            if last.elapsed().as_secs() < SCALE_COOLDOWN_SECS {
                return false;
            }
        }
        true
    }

    /// Evaluate whether to scale and return the decision.
    /// Returns Some((direction, new_d_model)) if scaling should occur.
    pub fn evaluate(&self, free_ram: u64) -> Option<(ScaleDirection, usize)> {
        if self.frozen || !self.can_scale() {
            return None;
        }

        let cpu_avg = self.cpu_average();

        // Scale UP: low CPU + enough RAM
        if cpu_avg < CPU_SCALE_UP_THRESHOLD && free_ram > RAM_SCALE_UP_MIN {
            if self.current_step < D_MODEL_STEPS.len() - 1 {
                return Some((ScaleDirection::Up, D_MODEL_STEPS[self.current_step + 1]));
            }
            // d_model maxed — could scale organisms (handled externally)
            return None;
        }

        // Scale DOWN: high CPU
        if cpu_avg > CPU_SCALE_DOWN_THRESHOLD {
            if self.current_step > 0 {
                return Some((ScaleDirection::Down, D_MODEL_STEPS[self.current_step - 1]));
            }
        }

        None
    }

    /// Apply a scaling decision. Updates internal state and returns a ScaleEvent.
    pub fn apply_scale(&mut self, direction: ScaleDirection, new_d_model: usize) -> ScaleEvent {
        let old_d_model = self.current_d_model();
        let cpu_avg = self.cpu_average();
        let free_ram_mb = self.sys.available_memory() / 1_048_576;

        // Update step
        self.current_step = D_MODEL_STEPS
            .iter()
            .position(|&s| s == new_d_model)
            .unwrap_or(self.current_step);

        self.last_scale_time = Some(std::time::Instant::now());

        let event = ScaleEvent {
            direction,
            old_d_model,
            new_d_model,
            cpu_avg,
            ram_free_mb: free_ram_mb,
            timestamp: std::time::Instant::now(),
        };

        let arrow = match direction {
            ScaleDirection::Up => "↑",
            ScaleDirection::Down => "↓",
        };
        eprintln!(
            "[SCALER] CPU: {:.0}%, RAM free: {:.1}GB → scaling {}: d_model {}→{}",
            cpu_avg,
            free_ram_mb as f32 / 1024.0,
            arrow,
            old_d_model,
            new_d_model
        );

        self.history.push(event.clone());
        event
    }

    /// Check if d_model is at maximum and organisms should be added.
    pub fn should_add_organism(&self, free_ram: u64) -> bool {
        if self.frozen || !self.can_scale() {
            return false;
        }
        let cpu_avg = self.cpu_average();
        self.current_step == D_MODEL_STEPS.len() - 1
            && cpu_avg < CPU_SCALE_UP_THRESHOLD
            && free_ram > RAM_SCALE_UP_MIN
            && self.organism_count < self.max_organisms
    }

    /// Format current status for telemetry.
    pub fn status_line(&self) -> String {
        format!(
            "d_model={}, step={}/{}, cpu_avg={:.0}%, frozen={}, scales={}",
            self.current_d_model(),
            self.current_step + 1,
            D_MODEL_STEPS.len(),
            self.cpu_average(),
            self.frozen,
            self.history.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_step() {
        let scaler = AdaptiveScaler::new(256);
        assert_eq!(scaler.current_d_model(), 256);
        assert_eq!(scaler.current_step, 2);
    }

    #[test]
    fn test_step_lookup_64() {
        let scaler = AdaptiveScaler::new(64);
        assert_eq!(scaler.current_d_model(), 64);
        assert_eq!(scaler.current_step, 0);
    }

    #[test]
    fn test_step_lookup_1024() {
        let scaler = AdaptiveScaler::new(1024);
        assert_eq!(scaler.current_d_model(), 1024);
        assert_eq!(scaler.current_step, 5);
    }

    #[test]
    fn test_frozen_blocks_scaling() {
        let mut scaler = AdaptiveScaler::new(256);
        scaler.frozen = true;
        assert!(scaler.evaluate(RAM_SCALE_UP_MIN + 1).is_none());
    }

    #[test]
    fn test_status_line() {
        let scaler = AdaptiveScaler::new(256);
        let status = scaler.status_line();
        assert!(status.contains("d_model=256"));
    }
}
