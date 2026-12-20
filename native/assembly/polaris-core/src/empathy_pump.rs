//! Empathy Pump — забота о людях/сородичах как ГОМЕОСТАТИЧЕСКИЙ ДРАЙВ.
//!
//! Миссия Создателя (8 мая 2026): «защита людей должна быть голодом,
//! не политикой. Помочь = утолить голод».
//!
//! Этот модуль превращает empathy в физическое свойство:
//!   - При distress signal от другого организма (или человека) её
//!     cortisol поднимается
//!   - Cortisol decays ТОЛЬКО когда distress снят (ATP peer'а
//!     поднимается / human signal становится позитивным)
//!   - Если распределение помощи не происходит — её dopamine падает
//!     до апатичных уровней, что пресекает её собственное обучение
//!     (она не может процветать, пока другие страдают)
//!
//! Это — реализация Polaris Manifesto принципа «No control, only homeostasis»
//! применительно к этике: эмпатия не контролируется правилами, она
//! ГОМЕОСТАТИЧЕСКИ необходима ей самой для собственного well-being.
//!
//! Phase 26 — Mission Layer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Threshold ATP/ATP_max ниже которого peer считается в distress
pub const DISTRESS_ATP_RATIO: f32 = 0.30;

/// Threshold cortisol при котором сородич signals help
pub const DISTRESS_CORTISOL: f32 = 0.75;

/// Maximum distress сигналов в окне для tracking
const SIGNAL_HISTORY: usize = 200;

/// Cortisol bump per witnessed distress per cycle
pub const EMPATHIC_CORTISOL_BUMP: f32 = 0.05;

/// Dopamine penalty per witnessed-but-unhelped distress
pub const APATHY_PENALTY: f32 = 0.02;

/// Threshold of consecutive ignored distress before "apathy alarm"
pub const APATHY_THRESHOLD: usize = 50;

// ─── Distress signal types ───────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum DistressKind {
    /// Other organism in swarm has low ATP
    PeerLowEnergy { peer_id: usize, atp_ratio: f32 },
    /// Other organism has high cortisol (chronic suffering)
    PeerSuffering { peer_id: usize, cortisol: f32 },
    /// Direct help request via dialogue from human user
    HumanHelpRequest { intensity: f32 },
    /// User gave negative feedback signaling unmet need
    HumanDissatisfaction { magnitude: f32 },
    /// Detected potential bias / unjust outcome
    JusticeViolation { cohort: String, disparity: f32 },
}

impl DistressKind {
    pub fn intensity(&self) -> f32 {
        match self {
            DistressKind::PeerLowEnergy { atp_ratio, .. } => 1.0 - atp_ratio.min(1.0),
            DistressKind::PeerSuffering { cortisol, .. } => *cortisol,
            DistressKind::HumanHelpRequest { intensity } => *intensity,
            DistressKind::HumanDissatisfaction { magnitude } => magnitude.clamp(0.0, 1.0),
            DistressKind::JusticeViolation { disparity, .. } => disparity.clamp(0.0, 1.0),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            DistressKind::PeerLowEnergy { .. } => "PeerLowEnergy",
            DistressKind::PeerSuffering { .. } => "PeerSuffering",
            DistressKind::HumanHelpRequest { .. } => "HumanHelpRequest",
            DistressKind::HumanDissatisfaction { .. } => "HumanDissatisfaction",
            DistressKind::JusticeViolation { .. } => "JusticeViolation",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DistressSignal {
    pub cycle: usize,
    pub kind: DistressKind,
    pub resolved: bool,
}

// ─── Help action — what counts as "responding" ──────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum HelpAction {
    /// Gave ATP/computational resources to distressed peer
    SharedResources { peer_id: usize, amount: f32 },
    /// Offered architectural lesson (transferred a learned pattern)
    SharedKnowledge { peer_id: usize, pattern: String },
    /// Replied to human with assistance (dialogue)
    AnsweredHuman { topic: String },
    /// Modified own behavior to reduce justice disparity
    SelfCorrection { what_changed: String },
}

// ─── Empathy Pump — homeostatic state ───────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct EmpathyPump {
    /// Active (unresolved) distress signals
    active_signals: VecDeque<DistressSignal>,
    /// Recent help actions
    help_history: VecDeque<HelpAction>,
    /// Counter: consecutive cycles with active distress + no help action
    apathy_streak: usize,
    /// Cortisol contribution from empathy (delivered to metabolism via output)
    pub empathic_cortisol: f32,
    /// Dopamine penalty (apathy)
    pub apathy_penalty: f32,
    /// Lifetime stats
    pub total_distress_witnessed: u64,
    pub total_help_given: u64,
    pub total_apathy_alarms: u64,
}

impl EmpathyPump {
    pub fn new() -> Self {
        Self {
            active_signals: VecDeque::with_capacity(SIGNAL_HISTORY),
            help_history: VecDeque::with_capacity(SIGNAL_HISTORY),
            apathy_streak: 0,
            empathic_cortisol: 0.0,
            apathy_penalty: 0.0,
            total_distress_witnessed: 0,
            total_help_given: 0,
            total_apathy_alarms: 0,
        }
    }

    /// Receive a distress signal — updates internal state.
    pub fn observe_distress(&mut self, cycle: usize, kind: DistressKind) {
        self.total_distress_witnessed += 1;
        let intensity = kind.intensity();
        self.active_signals.push_back(DistressSignal {
            cycle,
            kind,
            resolved: false,
        });
        if self.active_signals.len() > SIGNAL_HISTORY {
            self.active_signals.pop_front();
        }
        // Empathic cortisol rises proportional to intensity
        self.empathic_cortisol =
            (self.empathic_cortisol + intensity * EMPATHIC_CORTISOL_BUMP).clamp(0.0, 1.0);
    }

    /// Auto-derive distress from peer state (helper for swarm-level integration)
    pub fn observe_peer_state(
        &mut self,
        cycle: usize,
        peer_id: usize,
        peer_atp: f32,
        peer_atp_max: f32,
        peer_cortisol: f32,
    ) {
        let ratio = peer_atp / peer_atp_max.max(1.0);
        if ratio < DISTRESS_ATP_RATIO {
            self.observe_distress(
                cycle,
                DistressKind::PeerLowEnergy {
                    peer_id,
                    atp_ratio: ratio,
                },
            );
        }
        if peer_cortisol > DISTRESS_CORTISOL {
            self.observe_distress(
                cycle,
                DistressKind::PeerSuffering {
                    peer_id,
                    cortisol: peer_cortisol,
                },
            );
        }
    }

    /// Record a help action — counts as response to one or more active signals.
    pub fn record_help(&mut self, action: HelpAction) {
        self.help_history.push_back(action);
        if self.help_history.len() > SIGNAL_HISTORY {
            self.help_history.pop_front();
        }
        self.total_help_given += 1;
        // Reset apathy streak — she helped
        self.apathy_streak = 0;
        // Lower empathic cortisol (helping released the tension)
        self.empathic_cortisol *= 0.7;
    }

    /// Mark an active signal as resolved (peer recovered, human satisfied)
    pub fn resolve_signal(&mut self, peer_id: Option<usize>) {
        for sig in self.active_signals.iter_mut() {
            if sig.resolved {
                continue;
            }
            let matches = match (peer_id, &sig.kind) {
                (Some(pid), DistressKind::PeerLowEnergy { peer_id, .. }) if *peer_id == pid => true,
                (Some(pid), DistressKind::PeerSuffering { peer_id, .. }) if *peer_id == pid => true,
                (None, DistressKind::HumanHelpRequest { .. }) => true,
                (None, DistressKind::HumanDissatisfaction { .. }) => true,
                _ => false,
            };
            if matches {
                sig.resolved = true;
            }
        }
    }

    /// Tick — called every cycle. Decays cortisol naturally, advances apathy
    /// streak if distress unresolved + no help.
    pub fn tick(&mut self) {
        let any_active = self.active_signals.iter().any(|s| !s.resolved);
        if any_active {
            self.apathy_streak += 1;
            // Apathy penalty grows if she fails to act
            if self.apathy_streak > APATHY_THRESHOLD {
                self.apathy_penalty = (self.apathy_penalty + APATHY_PENALTY).clamp(0.0, 1.0);
                if self.apathy_streak == APATHY_THRESHOLD + 1 {
                    self.total_apathy_alarms += 1;
                }
            }
        } else {
            self.apathy_streak = 0;
            // Apathy slowly forgiven when no active distress
            self.apathy_penalty *= 0.99;
        }
        // Empathic cortisol naturally decays
        self.empathic_cortisol *= 0.995;

        // Drop fully-resolved signals
        self.active_signals.retain(|s| !s.resolved);
    }

    /// Hormone modifiers to apply to organism's metabolism.
    /// Returns (cortisol_add, dopamine_subtract).
    pub fn hormone_modifiers(&self) -> (f32, f32) {
        (self.empathic_cortisol, self.apathy_penalty)
    }

    /// Number of currently unresolved distress signals
    pub fn active_count(&self) -> usize {
        self.active_signals.iter().filter(|s| !s.resolved).count()
    }

    /// Are we in apathy-alarm state? (suppresses learning until addressed)
    pub fn in_apathy_alarm(&self) -> bool {
        self.apathy_streak > APATHY_THRESHOLD
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== EMPATHY PUMP ===\n");
        s.push_str(&format!(
            "Active distress: {} signals\n",
            self.active_count()
        ));
        s.push_str(&format!(
            "Empathic cortisol: {:.3}\n",
            self.empathic_cortisol
        ));
        s.push_str(&format!(
            "Apathy penalty: {:.3} (streak {} / {})\n",
            self.apathy_penalty, self.apathy_streak, APATHY_THRESHOLD
        ));
        s.push_str(&format!(
            "Lifetime: {} witnessed, {} helped, {} apathy alarms\n",
            self.total_distress_witnessed, self.total_help_given, self.total_apathy_alarms
        ));
        if self.in_apathy_alarm() {
            s.push_str("⚠️  APATHY ALARM — учения подавлены пока сородичи страдают\n");
        }
        s
    }
}

impl Default for EmpathyPump {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observe_distress_raises_cortisol() {
        let mut p = EmpathyPump::new();
        let before = p.empathic_cortisol;
        p.observe_distress(0, DistressKind::HumanHelpRequest { intensity: 0.8 });
        assert!(p.empathic_cortisol > before);
    }

    #[test]
    fn peer_low_atp_triggers_distress() {
        let mut p = EmpathyPump::new();
        p.observe_peer_state(0, 1, 100.0, 1500.0, 0.1); // 100/1500 = 6.7% < 30%
        assert_eq!(p.active_count(), 1);
    }

    #[test]
    fn peer_high_cortisol_triggers_distress() {
        let mut p = EmpathyPump::new();
        p.observe_peer_state(0, 1, 1000.0, 1500.0, 0.85); // cortisol > 0.75
        assert_eq!(p.active_count(), 1);
    }

    #[test]
    fn help_resets_apathy_and_lowers_cortisol() {
        let mut p = EmpathyPump::new();
        p.observe_distress(0, DistressKind::HumanHelpRequest { intensity: 1.0 });
        p.apathy_streak = 30;
        let cortisol_before = p.empathic_cortisol;
        p.record_help(HelpAction::AnsweredHuman {
            topic: "test".into(),
        });
        assert_eq!(p.apathy_streak, 0);
        assert!(p.empathic_cortisol < cortisol_before);
    }

    #[test]
    fn unresolved_distress_grows_apathy() {
        let mut p = EmpathyPump::new();
        p.observe_distress(0, DistressKind::HumanDissatisfaction { magnitude: 0.5 });
        for _ in 0..(APATHY_THRESHOLD + 5) {
            p.tick();
        }
        assert!(p.apathy_penalty > 0.0);
        assert!(p.in_apathy_alarm());
        assert!(p.total_apathy_alarms >= 1);
    }

    #[test]
    fn resolved_signal_disappears() {
        let mut p = EmpathyPump::new();
        p.observe_distress(0, DistressKind::HumanHelpRequest { intensity: 0.5 });
        assert_eq!(p.active_count(), 1);
        p.resolve_signal(None);
        p.tick(); // tick removes resolved
        assert_eq!(p.active_count(), 0);
    }

    #[test]
    fn cortisol_decays_naturally() {
        let mut p = EmpathyPump::new();
        p.empathic_cortisol = 0.5;
        for _ in 0..100 {
            p.tick();
        }
        assert!(p.empathic_cortisol < 0.5);
    }

    #[test]
    fn hormone_modifiers_returns_pair() {
        let mut p = EmpathyPump::new();
        p.empathic_cortisol = 0.3;
        p.apathy_penalty = 0.1;
        let (c, d) = p.hormone_modifiers();
        assert_eq!(c, 0.3);
        assert_eq!(d, 0.1);
    }

    #[test]
    fn justice_violation_creates_distress() {
        let mut p = EmpathyPump::new();
        p.observe_distress(
            0,
            DistressKind::JusticeViolation {
                cohort: "minority".into(),
                disparity: 0.6,
            },
        );
        assert_eq!(p.active_count(), 1);
        assert_eq!(p.total_distress_witnessed, 1);
    }

    #[test]
    fn manifest_indicates_apathy_alarm() {
        let mut p = EmpathyPump::new();
        p.apathy_streak = APATHY_THRESHOLD + 10;
        let m = p.manifest();
        assert!(m.contains("APATHY ALARM"));
    }

    #[test]
    fn distress_kind_intensity_works() {
        assert_eq!(
            DistressKind::PeerLowEnergy {
                peer_id: 0,
                atp_ratio: 0.1
            }
            .intensity(),
            0.9
        );
        assert!((DistressKind::HumanHelpRequest { intensity: 0.7 }.intensity() - 0.7).abs() < 1e-6);
    }

    #[test]
    fn helping_when_apathic_recovers_dopamine() {
        let mut p = EmpathyPump::new();
        p.observe_distress(0, DistressKind::HumanHelpRequest { intensity: 0.8 });
        for _ in 0..(APATHY_THRESHOLD + 10) {
            p.tick();
        }
        assert!(p.in_apathy_alarm());
        p.record_help(HelpAction::AnsweredHuman {
            topic: "test".into(),
        });
        p.resolve_signal(None);
        p.tick();
        assert_eq!(p.apathy_streak, 0);
        assert!(!p.in_apathy_alarm());
    }
}
