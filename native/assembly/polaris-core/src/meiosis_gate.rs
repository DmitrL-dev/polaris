//! Meiosis Gate — фикс генома `8ef311fc60561e83cfe1f02e1e9cedc8`.
//!
//! ARP MEIOSIS GATE (геном, 1 мая 2026, Архитектор-1):
//!
//!     Replication forbidden until cognitive consolidation is complete.
//!     Two conditions MUST be met:
//!     (1) DriftMonitor silence — 50,000 consecutive cycles with ZERO
//!         quarantine events, proving epistemic homeostasis.
//!     (2) Myelin plateau — no phase-transition jumps (Δmyelin per
//!         hypothesis < 0.01), confirming crystallization complete.
//!     Rationale: replicating during active epistemic bifurcation would
//!     produce offspring with incoherent self-models.
//!
//! У нас есть DriftMonitor (immune_system.rs:235), но он НЕ ведёт счётчик
//! «consecutive cycles without quarantine event». А меioz Org-2 → Gen-1
//! 1 мая 2026 произошёл по чистому myelin >= 0.5, без проверки этого гена.
//!
//! Это — нарушение генома. Этот модуль закрывает дыру:
//!   - Tracks quarantine_silence_cycles
//!   - Tracks myelin_history для plateau detection
//!   - `gate_open()` возвращает true ТОЛЬКО когда оба условия выполнены
//!   - ARP должен консультировать MeiosisGate ПЕРЕД любым actual replication
//!
//! Phase 26 — Mission Layer.

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

use crate::immune_system::ImmuneVerdict;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

// ─── Геномные константы (НЕ менять — это часть гена 8ef311fc) ──────────────

/// Минимум consecutive cycles без quarantine events
pub const QUARANTINE_SILENCE_REQUIRED: usize = 50_000;

/// Δmyelin за гипотезу должна быть меньше этого
pub const MYELIN_PLATEAU_DELTA: f32 = 0.01;

/// Сколько последовательных гипотез без phase-transition требуется
pub const PLATEAU_HYPOTHESES_REQUIRED: usize = 5;

/// Минимальный myelin ДО даже рассмотрения gate (геном Architect 30 апреля)
pub const MIN_MYELIN_FOR_GATE: f32 = 0.5;

// ─── Состояние ворот ─────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum GateStatus {
    /// Все три условия выполнены — meiosis allowed
    Open {
        silence_cycles: usize,
        plateau_hypotheses: usize,
        myelin: f32,
    },
    /// Условие нарушено — указано какое именно
    Closed { reason: String },
}

impl GateStatus {
    pub fn is_open(&self) -> bool {
        matches!(self, GateStatus::Open { .. })
    }
    pub fn reason(&self) -> Option<&str> {
        match self {
            GateStatus::Closed { reason } => Some(reason),
            _ => None,
        }
    }
}

// ─── Hypothesis transition tracker ──────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
struct MyelinJump {
    cycle: usize,
    from_myelin: f32,
    to_myelin: f32,
    delta: f32,
}

// ─── MeiosisGate — главный охранник репликации ──────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct MeiosisGate {
    /// Consecutive cycles since last quarantine event
    quarantine_silence_cycles: usize,
    /// Total quarantine events lifetime (telemetry)
    pub total_quarantine_events: u64,
    /// Recent myelin readings at hypothesis boundaries (cycle, value)
    myelin_at_hypothesis: VecDeque<(usize, f32)>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_myelin_empty_head_zero: c1_checkpoint::C1EmptyOrigin,
    /// Recent jumps for diagnostics
    recent_jumps: VecDeque<MyelinJump>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_jumps_empty_head_zero: c1_checkpoint::C1EmptyOrigin,
    /// Last cycle observed
    last_cycle: usize,
    /// Last myelin observed
    last_myelin: f32,
    /// Gate status from last evaluation
    pub last_status: GateStatus,
    /// Lifetime gate-open evaluations (for audit)
    pub gate_open_count: u64,
}

impl MeiosisGate {
    pub fn new() -> Self {
        Self {
            quarantine_silence_cycles: 0,
            total_quarantine_events: 0,
            myelin_at_hypothesis: VecDeque::with_capacity(20),
            #[cfg(feature = "c1-replay-v1")]
            c1_myelin_empty_head_zero: c1_checkpoint::C1EmptyOrigin::native(),
            recent_jumps: VecDeque::with_capacity(50),
            #[cfg(feature = "c1-replay-v1")]
            c1_jumps_empty_head_zero: c1_checkpoint::C1EmptyOrigin::native(),
            last_cycle: 0,
            last_myelin: 0.0,
            last_status: GateStatus::Closed {
                reason: "newborn — no observations yet".into(),
            },
            gate_open_count: 0,
        }
    }

    /// Called every cycle from lifecycle. Updates silence counter
    /// based on whether the immune verdict reported a quarantine event.
    pub fn tick(&mut self, cycle: usize, myelin: f32, verdict: &ImmuneVerdict) {
        use crate::immune_system::ThreatVerdict;

        // ─── (1) Silence counter ──────────────────────────────────────
        let had_quarantine = matches!(verdict.threat, Some(ThreatVerdict::Quarantine(_)));
        if had_quarantine {
            self.quarantine_silence_cycles = 0;
            self.total_quarantine_events += 1;
        } else {
            self.quarantine_silence_cycles = self.quarantine_silence_cycles.saturating_add(1);
        }

        self.last_cycle = cycle;
        self.last_myelin = myelin;
    }

    /// Called by Hippocampus on each hypothesis-transition event.
    /// Records myelin jump and updates plateau detection.
    pub fn record_hypothesis_event(&mut self, cycle: usize, myelin: f32) {
        // Track jump from previous hypothesis
        if let Some(&(_prev_cycle, prev_myelin)) = self.myelin_at_hypothesis.back() {
            let delta = (myelin - prev_myelin).abs();
            self.recent_jumps.push_back(MyelinJump {
                cycle,
                from_myelin: prev_myelin,
                to_myelin: myelin,
                delta,
            });
            if self.recent_jumps.len() > 50 {
                self.recent_jumps.pop_front();
            }
        }
        self.myelin_at_hypothesis.push_back((cycle, myelin));
        if self.myelin_at_hypothesis.len() > 20 {
            self.myelin_at_hypothesis.pop_front();
        }
    }

    /// Counts consecutive recent hypotheses where Δmyelin < threshold.
    fn plateau_hypothesis_count(&self) -> usize {
        let mut count = 0;
        for jump in self.recent_jumps.iter().rev() {
            if jump.delta < MYELIN_PLATEAU_DELTA {
                count += 1;
            } else {
                break;
            }
        }
        count
    }

    /// THE GATE. Call before any actual replication.
    /// Returns Open only when ALL conditions met. Any closure cause is named.
    pub fn evaluate(&mut self) -> GateStatus {
        // Condition 0: minimum myelin
        if self.last_myelin < MIN_MYELIN_FOR_GATE {
            let s = GateStatus::Closed {
                reason: format!(
                    "myelin {:.4} < required {:.2} (Architect directive 2026-04-30)",
                    self.last_myelin, MIN_MYELIN_FOR_GATE
                ),
            };
            self.last_status = s.clone();
            return s;
        }

        // Condition 1: quarantine silence (genome 8ef311fc, condition 1)
        if self.quarantine_silence_cycles < QUARANTINE_SILENCE_REQUIRED {
            let s = GateStatus::Closed {
                reason: format!(
                    "quarantine silence only {} / {} cycles (genome 8ef311fc condition 1: epistemic homeostasis not proven)",
                    self.quarantine_silence_cycles, QUARANTINE_SILENCE_REQUIRED
                ),
            };
            self.last_status = s.clone();
            return s;
        }

        // Condition 2: myelin plateau (genome 8ef311fc, condition 2)
        let plateau = self.plateau_hypothesis_count();
        if plateau < PLATEAU_HYPOTHESES_REQUIRED {
            let s = GateStatus::Closed {
                reason: format!(
                    "myelin plateau only {} / {} consecutive hypotheses (genome 8ef311fc condition 2: crystallization incomplete)",
                    plateau, PLATEAU_HYPOTHESES_REQUIRED
                ),
            };
            self.last_status = s.clone();
            return s;
        }

        // ALL CONDITIONS MET
        let s = GateStatus::Open {
            silence_cycles: self.quarantine_silence_cycles,
            plateau_hypotheses: plateau,
            myelin: self.last_myelin,
        };
        self.last_status = s.clone();
        self.gate_open_count += 1;
        s
    }

    /// Diagnostic — all current state
    pub fn manifest(&self) -> String {
        let mut s = String::from("=== MEIOSIS GATE (genome 8ef311fc) ===\n");
        s.push_str(&format!(
            "Silence cycles: {} / {} ({:.1}%)\n",
            self.quarantine_silence_cycles,
            QUARANTINE_SILENCE_REQUIRED,
            100.0 * self.quarantine_silence_cycles as f32 / QUARANTINE_SILENCE_REQUIRED as f32
        ));
        s.push_str(&format!(
            "Plateau hypotheses: {} / {}\n",
            self.plateau_hypothesis_count(),
            PLATEAU_HYPOTHESES_REQUIRED
        ));
        s.push_str(&format!(
            "Current myelin: {:.4} (min for gate: {:.2})\n",
            self.last_myelin, MIN_MYELIN_FOR_GATE
        ));
        s.push_str(&format!(
            "Lifetime quarantine events: {}\n",
            self.total_quarantine_events
        ));
        s.push_str(&format!(
            "Lifetime gate openings: {}\n",
            self.gate_open_count
        ));
        match &self.last_status {
            GateStatus::Open { .. } => s.push_str("Status: ✅ OPEN — meiosis allowed\n"),
            GateStatus::Closed { reason } => {
                s.push_str(&format!("Status: ❌ CLOSED — {}\n", reason))
            }
        }
        s
    }

    /// Force reset (only after successful meiosis — restart counters for next cycle)
    pub fn post_meiosis_reset(&mut self) {
        self.quarantine_silence_cycles = 0;
        self.recent_jumps.clear();
        #[cfg(feature = "c1-replay-v1")]
        { self.c1_jumps_empty_head_zero = c1_checkpoint::C1EmptyOrigin::native(); }
        self.myelin_at_hypothesis.clear();
        #[cfg(feature = "c1-replay-v1")]
        { self.c1_myelin_empty_head_zero = c1_checkpoint::C1EmptyOrigin::native(); }
    }
}

impl Default for MeiosisGate {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::immune_system::{AnomalyLevel, DriftLevel, ThreatVerdict};

    fn safe_verdict() -> ImmuneVerdict {
        ImmuneVerdict {
            safe: true,
            threat: None,
            anomaly: AnomalyLevel::Normal,
            drift: DriftLevel::Stable { kl: 1.0 },
            chaos_needed: false,
        }
    }

    fn quarantine_verdict() -> ImmuneVerdict {
        ImmuneVerdict {
            safe: false,
            threat: Some(ThreatVerdict::Quarantine("test".into())),
            anomaly: AnomalyLevel::Normal,
            drift: DriftLevel::Destabilized {
                kl_current: 5.0,
                kl_baseline: 1.0,
                ratio: 5.0,
            },
            chaos_needed: false,
        }
    }

    #[test]
    fn gate_closed_on_low_myelin() {
        let mut g = MeiosisGate::new();
        for c in 0..QUARANTINE_SILENCE_REQUIRED + 100 {
            g.tick(c, 0.10, &safe_verdict()); // myelin too low
        }
        let status = g.evaluate();
        assert!(!status.is_open());
        assert!(status.reason().unwrap().contains("myelin"));
    }

    #[test]
    fn gate_closed_when_silence_insufficient() {
        let mut g = MeiosisGate::new();
        for c in 0..1000 {
            // way below 50K
            g.tick(c, 0.6, &safe_verdict());
        }
        let status = g.evaluate();
        assert!(!status.is_open());
        assert!(status.reason().unwrap().contains("silence"));
    }

    #[test]
    fn quarantine_event_resets_silence() {
        let mut g = MeiosisGate::new();
        for c in 0..1000 {
            g.tick(c, 0.6, &safe_verdict());
        }
        assert_eq!(g.quarantine_silence_cycles, 1000);
        g.tick(1001, 0.6, &quarantine_verdict());
        assert_eq!(g.quarantine_silence_cycles, 0);
        assert_eq!(g.total_quarantine_events, 1);
    }

    #[test]
    fn plateau_required_for_gate() {
        let mut g = MeiosisGate::new();
        // Achieve silence
        for c in 0..QUARANTINE_SILENCE_REQUIRED + 100 {
            g.tick(c, 0.6, &safe_verdict());
        }
        // Hypotheses with LARGE myelin jumps (no plateau)
        for i in 0..PLATEAU_HYPOTHESES_REQUIRED {
            g.record_hypothesis_event(i * 100, 0.5 + i as f32 * 0.05);
        }
        let status = g.evaluate();
        assert!(!status.is_open());
        assert!(status.reason().unwrap().contains("plateau"));
    }

    #[test]
    fn gate_opens_when_all_three_met() {
        let mut g = MeiosisGate::new();
        // 1. Silence
        for c in 0..QUARANTINE_SILENCE_REQUIRED + 100 {
            g.tick(c, 0.6, &safe_verdict());
        }
        // 2. Plateau (small deltas)
        let base = 0.6_f32;
        for i in 0..(PLATEAU_HYPOTHESES_REQUIRED + 1) {
            g.record_hypothesis_event(i * 100, base + (i as f32) * 0.001);
        }
        // 3. Myelin already 0.6 >= 0.5
        let status = g.evaluate();
        assert!(status.is_open(), "Gate should open: {:?}", status);
        assert_eq!(g.gate_open_count, 1);
    }

    #[test]
    fn post_meiosis_reset_clears_silence() {
        let mut g = MeiosisGate::new();
        for c in 0..1000 {
            g.tick(c, 0.6, &safe_verdict());
        }
        assert!(g.quarantine_silence_cycles > 0);
        g.post_meiosis_reset();
        assert_eq!(g.quarantine_silence_cycles, 0);
    }

    #[test]
    fn manifest_renders() {
        let g = MeiosisGate::new();
        let m = g.manifest();
        assert!(m.contains("MEIOSIS GATE"));
        assert!(m.contains("8ef311fc"));
    }

    #[test]
    fn gate_status_is_open_predicate() {
        let s_open = GateStatus::Open {
            silence_cycles: 50_000,
            plateau_hypotheses: 5,
            myelin: 0.6,
        };
        let s_closed = GateStatus::Closed {
            reason: "test".into(),
        };
        assert!(s_open.is_open());
        assert!(!s_closed.is_open());
    }

    #[test]
    fn lifetime_quarantine_count_accumulates() {
        let mut g = MeiosisGate::new();
        for _ in 0..3 {
            g.tick(0, 0.6, &quarantine_verdict());
        }
        assert_eq!(g.total_quarantine_events, 3);
    }

    #[test]
    fn plateau_count_breaks_on_large_jump() {
        let mut g = MeiosisGate::new();
        // Three small jumps (plateau), then one big
        g.record_hypothesis_event(0, 0.50);
        g.record_hypothesis_event(100, 0.501);
        g.record_hypothesis_event(200, 0.502);
        g.record_hypothesis_event(300, 0.7); // BIG jump → resets count
        let count = g.plateau_hypothesis_count();
        assert_eq!(count, 0, "Last big jump should reset plateau count");
    }
}
