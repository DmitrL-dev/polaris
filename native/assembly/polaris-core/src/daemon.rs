//! Daemon — Autonomous Lifecycle for Polaris.
//!
//! Makes the organism a persistent process that:
//! - Runs as a foreground process (supervised by systemd or launchd when needed)
//! - Auto-restarts from checkpoint on crash
//! - Enters Autonomous Research Cycle (ARC) when idle
//!
//! ARC Budget: exploration intensity is ATP-linked.
//! High ATP → aggressive research. Low ATP → sleep and conserve.

use std::path::PathBuf;
use std::time::{Duration, Instant};

/// ARC operating mode (GPU-aware)
#[derive(Clone, Debug, PartialEq)]
pub enum ArcMode {
    /// Telepathy connection active — yield GPU to dialog
    Dialog,
    /// No dialog, ATP > 500, Temp < 80°C — aggressive research
    ArcActive,
    /// ATP < 300 or Temp > 80°C — minimal research
    ArcThrottled,
    /// ATP < 100 — conserve all resources
    Sleep,
}

/// ARC (Autonomous Research Cycle) controller.
/// GPU-aware: manages exploration intensity based on ATP + GPU thermal state.
#[derive(Clone, Debug)]
pub struct ArcController {
    /// What fraction of ATP to allocate to research
    pub budget_fraction: f32,
    /// Minimum ATP before ARC pauses
    pub min_atp: f32,
    /// Maximum cycles per ARC tick
    pub max_cycles_per_tick: usize,
    /// Whether there's an active user conversation
    pub user_active: bool,
    /// Last ARC activity timestamp
    pub last_activity: Instant,
    /// Total ARC cycles performed
    pub total_arc_cycles: usize,
    /// Consecutive idle seconds before entering deep ARC
    pub deep_arc_threshold: Duration,
    /// Current ARC mode
    pub mode: ArcMode,
    /// GPU budget fractions per mode
    pub gpu_budget_active: f32,
    pub gpu_budget_throttled: f32,
    pub gpu_budget_dialog: f32,
    /// Question interval (cycles between curiosity hunts)
    pub question_interval: usize,
    /// Total discoveries made
    pub arc_discoveries: usize,
    /// Total auto-modifications applied
    pub auto_modifications: usize,
}

impl ArcController {
    pub fn new() -> Self {
        Self {
            budget_fraction: 0.3,
            min_atp: 400.0,
            max_cycles_per_tick: 100,
            user_active: false,
            last_activity: Instant::now(),
            total_arc_cycles: 0,
            deep_arc_threshold: Duration::from_secs(60),
            mode: ArcMode::Sleep,
            gpu_budget_active: 0.8,
            gpu_budget_throttled: 0.2,
            gpu_budget_dialog: 0.5,
            question_interval: 100,
            arc_discoveries: 0,
            auto_modifications: 0,
        }
    }

    /// Update ARC mode based on ATP and GPU temperature.
    /// Call this every poll cycle.
    pub fn update_mode(&mut self, current_atp: f32, gpu_temp: f32) {
        let old_mode = self.mode.clone();

        self.mode = if self.user_active {
            ArcMode::Dialog
        } else if current_atp < 100.0 {
            ArcMode::Sleep
        } else if current_atp < 300.0 || gpu_temp > 80.0 {
            ArcMode::ArcThrottled
        } else if current_atp > 500.0 && gpu_temp < 80.0 {
            ArcMode::ArcActive
        } else {
            ArcMode::ArcThrottled
        };

        if self.mode != old_mode {
            eprintln!(
                "[ARC] Mode: {:?} → {:?} (ATP={:.0}, GPU temp={:.0}°C)",
                old_mode, self.mode, current_atp, gpu_temp
            );
        }
    }

    /// Can ARC perform research this tick?
    pub fn can_research(&self, gpu_temp: f32) -> bool {
        matches!(self.mode, ArcMode::ArcActive | ArcMode::ArcThrottled) && gpu_temp < 80.0
    }

    /// Get GPU budget fraction for current mode
    pub fn gpu_budget(&self) -> f32 {
        match self.mode {
            ArcMode::Dialog => self.gpu_budget_dialog,
            ArcMode::ArcActive => self.gpu_budget_active,
            ArcMode::ArcThrottled => self.gpu_budget_throttled,
            ArcMode::Sleep => 0.0,
        }
    }

    /// Compute how many cycles ARC should run this tick
    pub fn cycles_this_tick(&self, current_atp: f32) -> usize {
        if self.user_active {
            return 0; // Don't compete with user interaction
        }

        if current_atp < self.min_atp {
            return 0; // Too low on energy
        }

        // Scale cycles by available ATP
        let atp_ratio = (current_atp / 1000.0).min(1.5);
        let base = self.max_cycles_per_tick as f32 * self.budget_fraction;
        let scaled = (base * atp_ratio) as usize;

        // Deep ARC: more cycles if idle for a long time
        let idle_secs = self.last_activity.elapsed().as_secs();
        if idle_secs > self.deep_arc_threshold.as_secs() {
            (scaled * 2).min(self.max_cycles_per_tick)
        } else {
            scaled.min(self.max_cycles_per_tick)
        }
    }

    /// Compute sleep duration between ARC ticks (ATP-throttled)
    pub fn sleep_duration(&self, current_atp: f32) -> Duration {
        if current_atp < self.min_atp {
            Duration::from_millis(500) // Energy-saving mode
        } else if current_atp < 700.0 {
            Duration::from_millis(200) // Cautious
        } else {
            Duration::from_millis(50) // Full speed
        }
    }

    /// Mark user as active (pauses ARC)
    pub fn user_connected(&mut self) {
        self.user_active = true;
        self.last_activity = Instant::now();
    }

    /// Mark user as inactive (resumes ARC)
    pub fn user_disconnected(&mut self) {
        self.user_active = false;
        self.last_activity = Instant::now();
    }

    /// Record ARC cycles performed
    pub fn record_cycles(&mut self, n: usize) {
        self.total_arc_cycles += n;
    }

    /// Summary for logging
    pub fn summary(&self) -> String {
        format!(
            "arc_cycles={}, mode={:?}, budget={:.0}%, discoveries={}, auto_mods={}, user={}",
            self.total_arc_cycles,
            self.mode,
            self.gpu_budget() * 100.0,
            self.arc_discoveries,
            self.auto_modifications,
            if self.user_active { "active" } else { "idle" }
        )
    }
}

/// Checkpoint manager for crash recovery
#[derive(Clone, Debug)]
pub struct CheckpointManager {
    pub state_file: PathBuf,
    pub checkpoint_interval: Duration,
    pub last_checkpoint: Instant,
    pub total_checkpoints: usize,
}

impl CheckpointManager {
    pub fn new(state_file: &str) -> Self {
        Self {
            state_file: PathBuf::from(state_file),
            checkpoint_interval: Duration::from_secs(60), // Save every 60 seconds
            last_checkpoint: Instant::now(),
            total_checkpoints: 0,
        }
    }

    /// Check if it's time to save a checkpoint
    pub fn should_checkpoint(&self) -> bool {
        self.last_checkpoint.elapsed() >= self.checkpoint_interval
    }

    /// Record that a checkpoint was saved
    pub fn checkpoint_saved(&mut self) {
        self.last_checkpoint = Instant::now();
        self.total_checkpoints += 1;
    }

    /// Get the state file path
    pub fn state_path(&self) -> &str {
        self.state_file.to_str().unwrap_or(crate::polaris_path!("polaris_state.json"))
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arc_budget_when_user_active() {
        let mut arc = ArcController::new();
        arc.user_connected();
        assert_eq!(arc.cycles_this_tick(1000.0), 0);
    }

    #[test]
    fn test_arc_budget_low_atp() {
        let arc = ArcController::new();
        assert_eq!(arc.cycles_this_tick(300.0), 0); // Below min_atp=400
    }

    #[test]
    fn test_arc_budget_normal() {
        let arc = ArcController::new();
        let cycles = arc.cycles_this_tick(1000.0);
        assert!(cycles > 0);
        assert!(cycles <= arc.max_cycles_per_tick);
    }

    #[test]
    fn test_arc_sleep_throttling() {
        let arc = ArcController::new();
        let fast = arc.sleep_duration(1000.0);
        let slow = arc.sleep_duration(300.0);
        assert!(slow > fast);
    }

    #[test]
    fn test_checkpoint_timing() {
        let mut cm = CheckpointManager::new("test_state.json");
        assert!(!cm.should_checkpoint()); // Just created
        cm.last_checkpoint = Instant::now() - Duration::from_secs(120);
        assert!(cm.should_checkpoint()); // Past interval
    }

}
