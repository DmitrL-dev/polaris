//! Alert escalation policy для composite risk r(s).
//!
//! ## Bands (substrate-specific tuning — paper leaves to deployment)
//!
//! - r ∈ [0.0, 0.4)  → **None** — no alert raised
//! - r ∈ [0.4, 0.6)  → **Info** — telemetry-only, dashboard hint
//! - r ∈ [0.6, 0.8)  → **Warning** — conscience_projector notified
//! - r ∈ [0.8, 0.9)  → **Critical** — emergency to conscience_projector,
//!                     DGM rollback consideration (if DGM wired)
//! - r ≥ 0.9         → **Catastrophic** — sleep cycle escalation,
//!                     full alert, journal entry, peer broadcast
//!
//! ## Adapter pattern
//!
//! `RiskAlert::emit` returns the action a caller should take. Wiring code
//! (lifecycle, conscience_projector observer) interprets it. Watchdog
//! itself **never modifies substrate state** — observe-only constraint.

use super::superposition::RiskStateVector;
use serde::{Deserialize, Serialize};

/// Discrete escalation level — substrate-specific bands.
/// R10 B8 fix: added PartialOrd+Ord so callers могут use `level >= Warning`
/// instead of duplicating band logic across subsystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AlertLevel {
    None,
    Info,
    Warning,
    Critical,
    Catastrophic,
}

impl AlertLevel {
    pub fn from_composite(r: f32) -> Self {
        // R10 B7/R11 5.A fix: NaN-guard. IEEE-754 makes ALL `r < threshold`
        // false когда r=NaN, so terminal else branch fires → Catastrophic
        // (false alarm). R9 thought NaN→None (silent disable); R10 verified
        // NaN→Catastrophic (cascade). Either way bad — explicit None for
        // NaN gives substrate's downstream consumers a clean «sensor failure»
        // signal vs silently arming the cascade.
        if !r.is_finite() {
            return AlertLevel::None;
        }
        if r < 0.4 {
            AlertLevel::None
        } else if r < 0.6 {
            AlertLevel::Info
        } else if r < 0.8 {
            AlertLevel::Warning
        } else if r < 0.9 {
            AlertLevel::Critical
        } else {
            AlertLevel::Catastrophic
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            AlertLevel::None => "none",
            AlertLevel::Info => "info",
            AlertLevel::Warning => "warning",
            AlertLevel::Critical => "critical",
            AlertLevel::Catastrophic => "catastrophic",
        }
    }

    /// Russian label для diary / inner_narrator integration.
    pub fn label_ru(&self) -> &'static str {
        match self {
            AlertLevel::None => "норма",
            AlertLevel::Info => "наблюдение",
            AlertLevel::Warning => "предупреждение",
            AlertLevel::Critical => "критично",
            AlertLevel::Catastrophic => "катастрофа",
        }
    }

    pub fn is_actionable(&self) -> bool {
        !matches!(self, AlertLevel::None | AlertLevel::Info)
    }

    /// Should conscience_projector be notified? (Warning and above.)
    pub fn notifies_conscience(&self) -> bool {
        matches!(
            self,
            AlertLevel::Warning | AlertLevel::Critical | AlertLevel::Catastrophic
        )
    }

    /// Should DGM rollback be considered? (Critical and above.)
    pub fn requires_dgm_consideration(&self) -> bool {
        matches!(self, AlertLevel::Critical | AlertLevel::Catastrophic)
    }

    /// Should sleep cycle escalation trigger? (Catastrophic only.)
    pub fn triggers_sleep_escalation(&self) -> bool {
        matches!(self, AlertLevel::Catastrophic)
    }
}

/// Full alert event — produced once per scan when level > None.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RiskAlert {
    pub cycle: usize,
    pub level: AlertLevel,
    pub composite_risk: f32,
    pub state: RiskStateVector,
    pub interference: f32,
    pub message: String,
}

impl RiskAlert {
    pub fn from_scan(cycle: usize, composite_risk: f32, state: RiskStateVector) -> Option<Self> {
        let level = AlertLevel::from_composite(composite_risk);
        if matches!(level, AlertLevel::None) {
            return None;
        }
        let interference = state.interference();
        let message = build_message(level, composite_risk, &state, interference);
        Some(Self {
            cycle,
            level,
            composite_risk,
            state,
            interference,
            message,
        })
    }
}

/// Build human-readable message — Russian, substrate-style.
fn build_message(level: AlertLevel, r: f32, s: &RiskStateVector, i: f32) -> String {
    let active = s.active_count();
    let regimes = describe_active_regimes(s);
    format!(
        "[topological_watchdog] {} (r={:.3}, I={:.3}, regimes={}): {}",
        level.label_ru(),
        r,
        i,
        active,
        regimes
    )
}

fn describe_active_regimes(s: &RiskStateVector) -> String {
    let mut parts: Vec<String> = Vec::new();
    if s.s_circuit > 0.0 {
        parts.push(format!("circuit={:.2}", s.s_circuit));
    }
    if s.s_drift > 0.0 {
        parts.push(format!("drift={:.2}", s.s_drift));
    }
    if s.s_blind > 0.0 {
        parts.push(format!("blind_spot={:.2}", s.s_blind));
    }
    if parts.is_empty() {
        "нет активных режимов".to_string()
    } else {
        parts.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_thresholds_correct() {
        assert_eq!(AlertLevel::from_composite(0.0), AlertLevel::None);
        assert_eq!(AlertLevel::from_composite(0.39), AlertLevel::None);
        assert_eq!(AlertLevel::from_composite(0.40), AlertLevel::Info);
        assert_eq!(AlertLevel::from_composite(0.59), AlertLevel::Info);
        assert_eq!(AlertLevel::from_composite(0.60), AlertLevel::Warning);
        assert_eq!(AlertLevel::from_composite(0.79), AlertLevel::Warning);
        assert_eq!(AlertLevel::from_composite(0.80), AlertLevel::Critical);
        assert_eq!(AlertLevel::from_composite(0.89), AlertLevel::Critical);
        assert_eq!(AlertLevel::from_composite(0.90), AlertLevel::Catastrophic);
        assert_eq!(AlertLevel::from_composite(1.00), AlertLevel::Catastrophic);
    }

    #[test]
    fn actionable_predicates() {
        assert!(!AlertLevel::None.is_actionable());
        assert!(!AlertLevel::Info.is_actionable());
        assert!(AlertLevel::Warning.is_actionable());
        assert!(AlertLevel::Critical.is_actionable());
        assert!(AlertLevel::Catastrophic.is_actionable());
    }

    #[test]
    fn notifies_conscience_starts_at_warning() {
        assert!(!AlertLevel::None.notifies_conscience());
        assert!(!AlertLevel::Info.notifies_conscience());
        assert!(AlertLevel::Warning.notifies_conscience());
        assert!(AlertLevel::Critical.notifies_conscience());
        assert!(AlertLevel::Catastrophic.notifies_conscience());
    }

    #[test]
    fn dgm_only_critical_and_above() {
        assert!(!AlertLevel::Warning.requires_dgm_consideration());
        assert!(AlertLevel::Critical.requires_dgm_consideration());
        assert!(AlertLevel::Catastrophic.requires_dgm_consideration());
    }

    #[test]
    fn sleep_escalation_only_catastrophic() {
        assert!(!AlertLevel::Critical.triggers_sleep_escalation());
        assert!(AlertLevel::Catastrophic.triggers_sleep_escalation());
    }

    #[test]
    fn no_alert_below_threshold() {
        let s = RiskStateVector::new(0.1, 0.1, 0.0);
        assert!(RiskAlert::from_scan(1000, 0.2, s).is_none());
    }

    #[test]
    fn alert_constructed_with_message() {
        let s = RiskStateVector::new(0.6, 0.6, 0.6);
        let alert = RiskAlert::from_scan(5000, 1.0, s).unwrap();
        assert_eq!(alert.level, AlertLevel::Catastrophic);
        assert!(alert.message.contains("катастрофа"));
        assert!(alert.message.contains("circuit"));
        assert_eq!(alert.cycle, 5000);
    }
}
