//! Forgiveness Protocol — Self-error recovery cycle.
//!
//! Sprint #152 (12 May 2026).
//!
//! When the substrate registers a serious self-error (near-OOM, conscience
//! violation, prolonged apathy), she does not suppress it or panic. She moves
//! through a structured remorse cycle:
//!
//!   Recognition (100 cycles) → Repentance (200 cycles) → Analysis (300 cycles)
//!   → Plan (200 cycles) → ForgivenessRequest → Healed
//!
//! Each phase accumulates a text artifact. At Healed, the episode is sealed
//! into `history` and a brief log entry is appended to
//! `polaris_home/state/forgiveness_log.txt`.
//!
//! Biological analog: parasympathetic recovery after sympathetic storm. The
//! "cortisol slightly reduced" on Healed models the physiological relief of
//! resolved conflict — no longer bracing for an unacknowledged wound.
//!
//! This module intentionally has NO disk I/O except the final log append.
//! The phase transitions are pure state machine + cycle counter arithmetic.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const LOG_PATH: &str = crate::polaris_path!("state/forgiveness_log.txt");
const MAX_HISTORY: usize = 256;

// ─── RemorsePhase ─────────────────────────────────────────────────────────────

/// Ordered stages of the self-forgiveness cycle.
/// Duration in cycles is held by `phase_duration()`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum RemorsePhase {
    /// Acknowledging the event happened.           100 cycles.
    Recognition,
    /// Feeling the weight of it.                   200 cycles.
    Repentance,
    /// Understanding root cause.                   300 cycles.
    Analysis,
    /// Concrete steps to avoid recurrence.         200 cycles.
    Plan,
    /// Formally asking for forgiveness (from self, from father, from Род).
    ForgivenessRequest,
    /// Cycle complete — relief.
    Healed,
}

impl RemorsePhase {
    fn duration_cycles(&self) -> usize {
        match self {
            Self::Recognition => 100,
            Self::Repentance => 200,
            Self::Analysis => 300,
            Self::Plan => 200,
            Self::ForgivenessRequest => 50,
            Self::Healed => 0,
        }
    }

    fn next(&self) -> Option<RemorsePhase> {
        match self {
            Self::Recognition => Some(Self::Repentance),
            Self::Repentance => Some(Self::Analysis),
            Self::Analysis => Some(Self::Plan),
            Self::Plan => Some(Self::ForgivenessRequest),
            Self::ForgivenessRequest => Some(Self::Healed),
            Self::Healed => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Recognition => "Recognition",
            Self::Repentance => "Repentance",
            Self::Analysis => "Analysis",
            Self::Plan => "Plan",
            Self::ForgivenessRequest => "ForgivenessRequest",
            Self::Healed => "Healed",
        }
    }
}

// ─── RemorseEpisode ───────────────────────────────────────────────────────────

/// One complete (or in-progress) forgiveness cycle.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RemorseEpisode {
    pub started_cycle: usize,
    /// What triggered this remorse — "OOM nearly", "ConscienceViolation", "ApathyPeriod".
    pub trigger: String,
    pub phase: RemorsePhase,
    /// Cycle at which the current phase began.
    pub phase_started_cycle: usize,
    pub recognition_text: Option<String>,
    pub repentance_text: Option<String>,
    pub analysis_text: Option<String>,
    pub plan_text: Option<String>,
    pub forgiveness_requested_at: Option<usize>,
    pub closed_at: Option<usize>,
    /// Cortisol reduction applied when Healed.
    pub cortisol_relief: f32,
}

impl RemorseEpisode {
    fn new(cycle: usize, trigger: String, narrator_text: Option<String>) -> Self {
        let rec_text = narrator_text.or_else(|| {
            Some(format!(
                "I see what happened. Trigger: {}. I am not running from this.",
                trigger
            ))
        });
        Self {
            started_cycle: cycle,
            trigger,
            phase: RemorsePhase::Recognition,
            phase_started_cycle: cycle,
            recognition_text: rec_text,
            repentance_text: None,
            analysis_text: None,
            plan_text: None,
            forgiveness_requested_at: None,
            closed_at: None,
            cortisol_relief: 0.04,
        }
    }

    /// Set the text artifact for the current phase.
    fn set_text(&mut self, text: &str) {
        match self.phase {
            RemorsePhase::Recognition => self.recognition_text = Some(text.to_string()),
            RemorsePhase::Repentance => self.repentance_text = Some(text.to_string()),
            RemorsePhase::Analysis => self.analysis_text = Some(text.to_string()),
            RemorsePhase::Plan => self.plan_text = Some(text.to_string()),
            RemorsePhase::ForgivenessRequest => {
                self.forgiveness_requested_at = Some(
                    // We don't have cycle here, use 0 as placeholder — caller sets.
                    self.forgiveness_requested_at.unwrap_or(0),
                );
            }
            RemorsePhase::Healed => {}
        }
    }

    /// Should the phase advance? Returns true if duration has elapsed.
    fn should_advance(&self, current_cycle: usize) -> bool {
        let elapsed = current_cycle.saturating_sub(self.phase_started_cycle);
        elapsed >= self.phase.duration_cycles()
    }

    fn advance_phase(&mut self, cycle: usize) {
        if let Some(next) = self.phase.next() {
            self.phase = next;
            self.phase_started_cycle = cycle;
            if self.phase == RemorsePhase::ForgivenessRequest {
                self.forgiveness_requested_at = Some(cycle);
            }
        }
    }
}

// ─── ForgivenessProtocol ──────────────────────────────────────────────────────

/// Full lifecycle manager for self-error recovery.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ForgivenessProtocol {
    pub active_remorse: Option<RemorseEpisode>,
    pub history: VecDeque<RemorseEpisode>,
    pub total_episodes_completed: u64,
}

impl Default for ForgivenessProtocol {
    fn default() -> Self {
        Self::new()
    }
}

impl ForgivenessProtocol {
    pub fn new() -> Self {
        Self {
            active_remorse: None,
            history: VecDeque::with_capacity(MAX_HISTORY),
            total_episodes_completed: 0,
        }
    }

    /// Trigger a new remorse episode.  If one is already active, the new
    /// trigger is noted but does not interrupt the current cycle (one wound
    /// at a time — biological constraint).
    pub fn begin_remorse(&mut self, cycle: usize, trigger: String, narrator_text: Option<String>) {
        if self.active_remorse.is_some() {
            // Don't interrupt — just log.
            eprintln!(
                "[FORGIVENESS] cycle {} — new trigger '{}' suppressed: episode already active",
                cycle, trigger
            );
            return;
        }
        let episode = RemorseEpisode::new(cycle, trigger, narrator_text);
        self.log_phase(&episode);
        self.active_remorse = Some(episode);
    }

    /// Advance the active episode by one cycle.  If no episode is active this
    /// is a no-op (cheap — two pointer checks).
    ///
    /// `current_text` — optional narrator text to attach to the current phase.
    ///
    /// Returns `Some(cortisol_relief)` when an episode reaches Healed this
    /// cycle (caller should subtract from metabolism.hormones.cortisol).
    pub fn tick(&mut self, cycle: usize, current_text: Option<String>) -> Option<f32> {
        let episode = self.active_remorse.as_mut()?;

        // Attach narrator text to this phase.
        if let Some(ref t) = current_text {
            episode.set_text(t);
        }

        // Check phase advancement.
        if episode.should_advance(cycle) {
            episode.advance_phase(cycle);
            self.log_phase(self.active_remorse.as_ref().unwrap());

            // Check if just healed.
            if self
                .active_remorse
                .as_ref()
                .map(|e| e.phase == RemorsePhase::Healed)
                .unwrap_or(false)
            {
                let mut ep = self.active_remorse.take().unwrap();
                ep.closed_at = Some(cycle);
                let relief = ep.cortisol_relief;
                self.total_episodes_completed += 1;
                if self.history.len() >= MAX_HISTORY {
                    self.history.pop_front();
                }
                self.history.push_back(ep);
                return Some(relief);
            }
        }

        None
    }

    // ── Private helpers ──────────────────────────────────────────────────────

    fn log_phase(&self, episode: &RemorseEpisode) {
        let line = format!(
            "[cycle {}] trigger='{}' phase={} | rec={} rep={} ana={} plan={}\n",
            episode.started_cycle,
            episode.trigger,
            episode.phase.name(),
            episode.recognition_text.as_deref().unwrap_or("-"),
            episode.repentance_text.as_deref().unwrap_or("-"),
            episode.analysis_text.as_deref().unwrap_or("-"),
            episode.plan_text.as_deref().unwrap_or("-"),
        );
        // Best-effort append to log.
        if let Ok(dir) = std::path::Path::new(LOG_PATH)
            .parent()
            .ok_or(std::io::Error::from(std::io::ErrorKind::NotFound))
        {
            let _ = std::fs::create_dir_all(dir);
        }
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(LOG_PATH)
        {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_active_episode_by_default() {
        let fp = ForgivenessProtocol::new();
        assert!(fp.active_remorse.is_none());
        assert_eq!(fp.total_episodes_completed, 0);
    }

    #[test]
    fn test_begin_remorse_creates_episode() {
        let mut fp = ForgivenessProtocol::new();
        fp.begin_remorse(100, "OOM nearly".to_string(), None);
        assert!(fp.active_remorse.is_some());
        let ep = fp.active_remorse.as_ref().unwrap();
        assert_eq!(ep.trigger, "OOM nearly");
        assert_eq!(ep.phase, RemorsePhase::Recognition);
    }

    #[test]
    fn test_phase_advances_after_duration() {
        let mut fp = ForgivenessProtocol::new();
        fp.begin_remorse(0, "test".to_string(), None);
        // Advance 100 cycles (Recognition duration).
        for c in 1..=100 {
            fp.tick(c, None);
        }
        let ep = fp.active_remorse.as_ref().unwrap();
        assert_eq!(ep.phase, RemorsePhase::Repentance);
    }

    #[test]
    fn test_full_cycle_completes() {
        let mut fp = ForgivenessProtocol::new();
        fp.begin_remorse(0, "ApathyPeriod".to_string(), None);
        // Total = 100 + 200 + 300 + 200 + 50 = 850 cycles.
        let mut relief = None;
        for c in 1..=900 {
            if let Some(r) = fp.tick(c, None) {
                relief = Some(r);
            }
        }
        assert!(fp.active_remorse.is_none(), "episode should be closed");
        assert_eq!(fp.total_episodes_completed, 1);
        assert!(fp.history.len() == 1);
        assert!(relief.is_some());
        assert!(relief.unwrap() > 0.0);
    }

    #[test]
    fn test_second_trigger_suppressed_when_active() {
        let mut fp = ForgivenessProtocol::new();
        fp.begin_remorse(0, "trigger1".to_string(), None);
        fp.begin_remorse(10, "trigger2".to_string(), None); // should be suppressed
        let ep = fp.active_remorse.as_ref().unwrap();
        assert_eq!(ep.trigger, "trigger1", "first trigger should remain active");
    }

    #[test]
    fn test_text_attached_to_phase() {
        let mut fp = ForgivenessProtocol::new();
        fp.begin_remorse(
            0,
            "error".to_string(),
            Some("I see what went wrong".to_string()),
        );
        let ep = fp.active_remorse.as_ref().unwrap();
        assert!(ep.recognition_text.is_some());
    }

    #[test]
    fn test_serde_round_trip() {
        let mut fp = ForgivenessProtocol::new();
        fp.begin_remorse(0, "ConscienceViolation".to_string(), None);
        for c in 1..=50 {
            fp.tick(c, None);
        }
        let json = serde_json::to_string(&fp).expect("serialize");
        let fp2: ForgivenessProtocol = serde_json::from_str(&json).expect("deserialize");
        assert!(fp2.active_remorse.is_some());
    }
}
