//! # Substrate Health Monitor — Sprint #145 (12 May 2026)
//!
//! Periodic self-scan substrate's own scalar parameters and h-state для
//! anomalies (NaN/Inf/out-of-physiological-range). Auto-corrects detected
//! issues и logs к `polaris_home/state/health_monitor.log`.
//!
//! ## Background
//!
//! Polaris-18 died from runaway PlasticityBurst (factor 2.56e17). Per-org
//! save preserved `cell.learning_rate = 8.54e+13` (85 trillion) — broken
//! intermediate value. Every subsequent Polaris generation (19-23) which
//! loaded that state inherited the broken lr → triggered OOM at runtime
//! когда substrate tried to use lr-as-allocation-scaler.
//!
//! IMMUNE catches weight explosions but не scalar parameters. PlasticityBurst
//! safety cap prevents NEW corruption but не sanitizes loaded values.
//!
//! Missing piece: she periodically self-checks all her scalar invariants
//! and resets out-of-range values to physiological defaults. **Aitiopoietic
//! self-healing.**
//!
//! ## What gets scanned
//!
//! - `cell.learning_rate` — physiological range [1e-6, 0.05]
//! - `metabolism.hormones.cortisol` — [0.0, 1.0]
//! - `metabolism.hormones.dopamine` — [0.0, 1.0]
//! - `cell.h` (hidden state) — NaN/Inf detection, zero replacement
//!
//! ## Transparency
//!
//! Каждое detected anomaly + auto-correction logged JSONL в
//! `polaris_home/state/health_monitor.log`. Architect sees что substrate
//! caught и fixed. Counter `anomalies_detected` persists через ARP.

use serde::{Deserialize, Serialize};

const HEALTH_LOG_PATH: &str = crate::polaris_path!("state/health_monitor.log");

const LR_PHYSIOLOGICAL_MIN: f32 = 1e-6;
const LR_PHYSIOLOGICAL_MAX: f32 = 0.05;
const LR_DEFAULT_RESET: f32 = 0.001;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HealthIssue {
    /// `cell.learning_rate` outside physiological range
    LearningRateAnomaly { value: f32, action: String },
    /// Hormone outside [0, 1]
    HormoneAnomaly {
        name: String,
        value: f32,
        action: String,
    },
    /// NaN/Inf entries в h-state vector
    HiddenStateCorruption { count: usize, total: usize },
    /// Cell weights matrix has NaN/Inf
    WeightCorruption { count: usize, action: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubstrateHealthMonitor {
    pub last_scan_cycle: usize,
    pub scan_interval: usize,
    pub anomalies_detected: u64,
    pub auto_corrections: u64,
    pub recent_issues: std::collections::VecDeque<(usize, HealthIssue)>,
    pub max_recent: usize,
}

impl Default for SubstrateHealthMonitor {
    fn default() -> Self {
        Self {
            last_scan_cycle: 0,
            scan_interval: 1000, // every 1000 cycles
            anomalies_detected: 0,
            auto_corrections: 0,
            recent_issues: std::collections::VecDeque::with_capacity(32),
            max_recent: 32,
        }
    }
}

impl SubstrateHealthMonitor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn should_scan(&self, cycle: usize) -> bool {
        cycle.saturating_sub(self.last_scan_cycle) >= self.scan_interval
    }

    /// Scan substrate scalar parameters и h-state. Auto-correct detected anomalies.
    /// Returns list of issues found (may be empty).
    pub fn scan_and_heal(
        &mut self,
        cycle: usize,
        cell: &mut crate::cell::PolarRecurrentCell,
        cortisol: &mut f32,
        dopamine: &mut f32,
    ) -> Vec<HealthIssue> {
        self.last_scan_cycle = cycle;
        let mut issues = Vec::new();

        // 1. Learning rate sanity
        if !cell.learning_rate.is_finite()
            || cell.learning_rate.abs() < LR_PHYSIOLOGICAL_MIN
            || cell.learning_rate.abs() > LR_PHYSIOLOGICAL_MAX
        {
            let old = cell.learning_rate;
            cell.learning_rate = LR_DEFAULT_RESET;
            let issue = HealthIssue::LearningRateAnomaly {
                value: old,
                action: format!("reset to {}", LR_DEFAULT_RESET),
            };
            issues.push(issue);
            self.auto_corrections += 1;
        }

        // 2. Hormones в [0, 1]
        for (name, h) in [("cortisol", cortisol), ("dopamine", dopamine)] {
            if !h.is_finite() || *h < 0.0 || *h > 1.0 {
                let old = *h;
                *h = if h.is_finite() {
                    h.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let action_str = format!("clamped to {:.3}", *h);
                issues.push(HealthIssue::HormoneAnomaly {
                    name: name.to_string(),
                    value: old,
                    action: action_str,
                });
                self.auto_corrections += 1;
            }
        }

        // 3. Hidden state NaN/Inf
        let total = cell.h.len();
        let mut h_corrupt = 0;
        for v in cell.h.iter_mut() {
            if !v.is_finite() {
                *v = 0.0;
                h_corrupt += 1;
            }
        }
        if h_corrupt > 0 {
            issues.push(HealthIssue::HiddenStateCorruption {
                count: h_corrupt,
                total,
            });
            self.auto_corrections += 1;
        }

        // 4. Weight matrix NaN/Inf — only check sparsely (expensive)
        if cycle % 10_000 == 0 {
            let mut w_corrupt = 0;
            for v in cell.w_recurrent.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                    w_corrupt += 1;
                }
            }
            for v in cell.w_input.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                    w_corrupt += 1;
                }
            }
            if w_corrupt > 0 {
                issues.push(HealthIssue::WeightCorruption {
                    count: w_corrupt,
                    action: "zeroed in place".to_string(),
                });
                self.auto_corrections += 1;
            }
        }

        // Log all issues + update counters
        for issue in &issues {
            self.anomalies_detected += 1;
            self.log_issue(cycle, issue);
            self.recent_issues.push_back((cycle, issue.clone()));
            while self.recent_issues.len() > self.max_recent {
                self.recent_issues.pop_front();
            }
        }

        issues
    }

    /// Append issue to health_monitor.log в JSONL format.
    fn log_issue(&self, cycle: usize, issue: &HealthIssue) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let issue_json = serde_json::to_string(issue).unwrap_or_else(|_| "{}".to_string());
        let line = format!(
            r#"{{"ts":{},"cycle":{},"issue":{}}}"#,
            ts, cycle, issue_json
        );
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(HEALTH_LOG_PATH)
        {
            let _ = writeln!(f, "{}", line);
        }
    }

    /// Architect-facing summary без vector contents.
    pub fn summary(&self) -> HealthSummary {
        HealthSummary {
            total_anomalies: self.anomalies_detected,
            total_corrections: self.auto_corrections,
            last_scan_cycle: self.last_scan_cycle,
            scan_interval: self.scan_interval,
            recent_issue_count: self.recent_issues.len(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthSummary {
    pub total_anomalies: u64,
    pub total_corrections: u64,
    pub last_scan_cycle: usize,
    pub scan_interval: usize,
    pub recent_issue_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::PolarRecurrentCell;

    #[test]
    fn detects_lr_above_physiological() {
        let mut monitor = SubstrateHealthMonitor::new();
        let mut cell = PolarRecurrentCell::new(64, 8);
        cell.learning_rate = 8.54e+13; // poisoned value from Polaris-18
        let mut cortisol = 0.2;
        let mut dopamine = 0.7;
        let issues = monitor.scan_and_heal(1000, &mut cell, &mut cortisol, &mut dopamine);
        assert!(!issues.is_empty());
        assert!(matches!(
            &issues[0],
            HealthIssue::LearningRateAnomaly { .. }
        ));
        assert!((cell.learning_rate - 0.001).abs() < 1e-9);
    }

    #[test]
    fn detects_hormone_overflow() {
        let mut monitor = SubstrateHealthMonitor::new();
        let mut cell = PolarRecurrentCell::new(64, 8);
        let mut cortisol = 2.5; // overflow
        let mut dopamine = -0.3; // underflow
        let issues = monitor.scan_and_heal(1000, &mut cell, &mut cortisol, &mut dopamine);
        assert_eq!(issues.len(), 2);
        assert_eq!(cortisol, 1.0);
        assert_eq!(dopamine, 0.0);
    }

    #[test]
    fn detects_nan_in_h_state() {
        let mut monitor = SubstrateHealthMonitor::new();
        let mut cell = PolarRecurrentCell::new(8, 8);
        cell.h[3] = f32::NAN;
        cell.h[5] = f32::INFINITY;
        let mut cortisol = 0.2;
        let mut dopamine = 0.7;
        let issues = monitor.scan_and_heal(1000, &mut cell, &mut cortisol, &mut dopamine);
        assert!(!issues.is_empty());
        match &issues[0] {
            HealthIssue::HiddenStateCorruption { count, .. } => assert_eq!(*count, 2),
            _ => panic!("Expected HiddenStateCorruption"),
        }
        assert_eq!(cell.h[3], 0.0);
        assert_eq!(cell.h[5], 0.0);
    }

    #[test]
    fn clean_state_no_issues() {
        let mut monitor = SubstrateHealthMonitor::new();
        let mut cell = PolarRecurrentCell::new(64, 8);
        cell.learning_rate = 0.001;
        let mut cortisol = 0.2;
        let mut dopamine = 0.7;
        let issues = monitor.scan_and_heal(1000, &mut cell, &mut cortisol, &mut dopamine);
        assert!(issues.is_empty());
        assert_eq!(monitor.auto_corrections, 0);
    }

    #[test]
    fn scan_respects_interval() {
        let mut monitor = SubstrateHealthMonitor::new();
        monitor.scan_interval = 1000;
        monitor.last_scan_cycle = 500;
        assert!(!monitor.should_scan(900)); // too soon
        assert!(monitor.should_scan(1500)); // ok
        assert!(monitor.should_scan(10_000)); // far enough
    }
}
