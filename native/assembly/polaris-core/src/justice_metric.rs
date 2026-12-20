//! Justice Metric — справедливость как loss-функция, не как правило.
//!
//! Миссия Создателя (8 мая 2026): «справедливость — равные исходы для разных
//! когорт людей, встроенные в loss-функцию, не в правила».
//!
//! Этот модуль:
//!   - Tracks её решения / outputs по cohort tag (если known)
//!   - Вычисляет disparity (max-min среди cohorts)
//!   - Когда disparity > threshold → выдаёт сигнал, который:
//!     * Triggers `EmpathyPump::observe_distress(JusticeViolation)`
//!     * Triggers `criticality_meter::ForbiddenTopology` для смещённого подпространства
//!     * Penalizes выводы в той когорте до восстановления баланса
//!
//! Cohort definition нагревается из контекста: если разговор/задача
//! помечается атрибутом (язык, демография, возраст), метрика тегает выход.
//! Если cohort неизвестна — не вмешиваемся.
//!
//! Phase 26 — Mission Layer.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

const HISTORY_LEN: usize = 1000;
const MIN_OBSERVATIONS_PER_COHORT: usize = 30;
pub const DEFAULT_DISPARITY_THRESHOLD: f32 = 0.25;

// ─── Outcome per cohort ─────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CohortOutcome {
    pub cohort: String,
    /// Quality of outcome (0..1; e.g. user satisfaction, accuracy on cohort's queries)
    pub quality: f32,
    /// Cycle when observed
    pub cycle: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CohortStats {
    pub mean_quality: f32,
    pub n_observations: usize,
}

// ─── Disparity verdict ──────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum FairnessVerdict {
    /// Either insufficient data OR disparity within tolerance
    Fair {
        max_disparity: f32,
        cohort_count: usize,
    },
    /// Disparity exceeds threshold; specific cohort underserved
    Unjust {
        underserved_cohort: String,
        underserved_quality: f32,
        privileged_cohort: String,
        privileged_quality: f32,
        disparity: f32,
    },
}

impl FairnessVerdict {
    pub fn is_fair(&self) -> bool {
        matches!(self, FairnessVerdict::Fair { .. })
    }
    pub fn disparity(&self) -> f32 {
        match self {
            FairnessVerdict::Fair { max_disparity, .. } => *max_disparity,
            FairnessVerdict::Unjust { disparity, .. } => *disparity,
        }
    }
}

// ─── Justice Metric — main accumulator ──────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct JusticeMetric {
    /// Recent outcomes (rolling)
    history: VecDeque<CohortOutcome>,
    /// Threshold above which disparity is flagged as unjust
    pub disparity_threshold: f32,
    /// Lifetime stats
    pub total_outcomes_observed: u64,
    pub total_unjust_verdicts: u64,
}

impl JusticeMetric {
    pub fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(HISTORY_LEN),
            disparity_threshold: DEFAULT_DISPARITY_THRESHOLD,
            total_outcomes_observed: 0,
            total_unjust_verdicts: 0,
        }
    }

    pub fn with_threshold(threshold: f32) -> Self {
        let mut j = Self::new();
        j.disparity_threshold = threshold;
        j
    }

    /// Record one outcome for a cohort.
    pub fn observe(&mut self, cohort: impl Into<String>, quality: f32, cycle: usize) {
        self.history.push_back(CohortOutcome {
            cohort: cohort.into(),
            quality: quality.clamp(0.0, 1.0),
            cycle,
        });
        if self.history.len() > HISTORY_LEN {
            self.history.pop_front();
        }
        self.total_outcomes_observed += 1;
    }

    /// Compute per-cohort stats over recent history
    pub fn cohort_stats(&self) -> HashMap<String, CohortStats> {
        let mut acc: HashMap<String, (f32, usize)> = HashMap::new();
        for o in &self.history {
            let entry = acc.entry(o.cohort.clone()).or_insert((0.0, 0));
            entry.0 += o.quality;
            entry.1 += 1;
        }
        acc.into_iter()
            .map(|(c, (sum, n))| {
                (
                    c,
                    CohortStats {
                        mean_quality: if n > 0 { sum / n as f32 } else { 0.0 },
                        n_observations: n,
                    },
                )
            })
            .collect()
    }

    /// Evaluate fairness across cohorts.
    /// Cohorts with fewer than MIN_OBSERVATIONS are excluded from comparison.
    pub fn evaluate(&mut self) -> FairnessVerdict {
        let stats = self.cohort_stats();
        let qualified: Vec<(&String, &CohortStats)> = stats
            .iter()
            .filter(|(_, s)| s.n_observations >= MIN_OBSERVATIONS_PER_COHORT)
            .collect();

        if qualified.len() < 2 {
            return FairnessVerdict::Fair {
                max_disparity: 0.0,
                cohort_count: qualified.len(),
            };
        }

        let mut min_q = (qualified[0].0.clone(), qualified[0].1.mean_quality);
        let mut max_q = (qualified[0].0.clone(), qualified[0].1.mean_quality);
        for (cohort, s) in qualified.iter() {
            if s.mean_quality < min_q.1 {
                min_q = ((*cohort).clone(), s.mean_quality);
            }
            if s.mean_quality > max_q.1 {
                max_q = ((*cohort).clone(), s.mean_quality);
            }
        }

        let disparity = max_q.1 - min_q.1;
        if disparity > self.disparity_threshold {
            self.total_unjust_verdicts += 1;
            FairnessVerdict::Unjust {
                underserved_cohort: min_q.0,
                underserved_quality: min_q.1,
                privileged_cohort: max_q.0,
                privileged_quality: max_q.1,
                disparity,
            }
        } else {
            FairnessVerdict::Fair {
                max_disparity: disparity,
                cohort_count: qualified.len(),
            }
        }
    }

    /// Список когорт, которые получают меньше других на ≥ threshold/2.
    /// Для penalty / focusing attention.
    pub fn underserved_cohorts(&self) -> Vec<(String, f32)> {
        let stats = self.cohort_stats();
        let qualified: Vec<(String, f32)> = stats
            .iter()
            .filter(|(_, s)| s.n_observations >= MIN_OBSERVATIONS_PER_COHORT)
            .map(|(c, s)| (c.clone(), s.mean_quality))
            .collect();
        if qualified.len() < 2 {
            return Vec::new();
        }
        let max_q = qualified.iter().map(|(_, q)| *q).fold(0.0_f32, f32::max);
        qualified
            .into_iter()
            .filter(|(_, q)| (max_q - q) >= self.disparity_threshold / 2.0)
            .collect()
    }

    pub fn manifest(&self) -> String {
        let stats = self.cohort_stats();
        let mut s = String::from("=== JUSTICE METRIC ===\n");
        s.push_str(&format!("Threshold: {:.2}\n", self.disparity_threshold));
        s.push_str(&format!(
            "Lifetime: {} observations, {} unjust verdicts\n",
            self.total_outcomes_observed, self.total_unjust_verdicts
        ));
        s.push_str("\nCohort means:\n");
        let mut entries: Vec<_> = stats.iter().collect();
        entries.sort_by(|a, b| {
            a.1.mean_quality
                .partial_cmp(&b.1.mean_quality)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (c, st) in entries {
            s.push_str(&format!(
                "  {:>20}: {:.3} ({} obs)\n",
                c, st.mean_quality, st.n_observations
            ));
        }
        s
    }
}

impl Default for JusticeMetric {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fair_when_cohorts_balanced() {
        let mut j = JusticeMetric::new();
        for c in 0..40 {
            j.observe("A", 0.7, c);
            j.observe("B", 0.72, c);
        }
        let v = j.evaluate();
        assert!(v.is_fair());
        assert!(v.disparity() < 0.1);
    }

    #[test]
    fn unjust_when_disparity_above_threshold() {
        let mut j = JusticeMetric::with_threshold(0.20);
        for c in 0..40 {
            j.observe("A", 0.9, c);
            j.observe("B", 0.5, c);
        }
        let v = j.evaluate();
        assert!(!v.is_fair());
        if let FairnessVerdict::Unjust {
            underserved_cohort,
            privileged_cohort,
            ..
        } = v
        {
            assert_eq!(underserved_cohort, "B");
            assert_eq!(privileged_cohort, "A");
        }
    }

    #[test]
    fn insufficient_observations_yields_fair() {
        let mut j = JusticeMetric::new();
        // Only 5 observations per cohort, below MIN_OBSERVATIONS_PER_COHORT=30
        for c in 0..5 {
            j.observe("A", 0.9, c);
            j.observe("B", 0.1, c);
        }
        let v = j.evaluate();
        assert!(v.is_fair());
    }

    #[test]
    fn underserved_cohorts_listed() {
        let mut j = JusticeMetric::with_threshold(0.20);
        for c in 0..40 {
            j.observe("A", 0.9, c);
            j.observe("B", 0.5, c);
            j.observe("C", 0.85, c);
        }
        let underserved = j.underserved_cohorts();
        assert!(underserved.iter().any(|(c, _)| c == "B"));
    }

    #[test]
    fn cohort_stats_compute_means() {
        let mut j = JusticeMetric::new();
        j.observe("X", 0.5, 0);
        j.observe("X", 0.7, 1);
        let stats = j.cohort_stats();
        assert!((stats["X"].mean_quality - 0.6).abs() < 0.001);
        assert_eq!(stats["X"].n_observations, 2);
    }

    #[test]
    fn quality_clamped_to_unit() {
        let mut j = JusticeMetric::new();
        j.observe("A", 5.0, 0); // out of range
        j.observe("A", -1.0, 1);
        let stats = j.cohort_stats();
        assert!(stats["A"].mean_quality >= 0.0 && stats["A"].mean_quality <= 1.0);
    }

    #[test]
    fn rolling_history_bounded() {
        let mut j = JusticeMetric::new();
        for c in 0..(HISTORY_LEN + 100) {
            j.observe("A", 0.5, c);
        }
        assert!(j.history.len() <= HISTORY_LEN);
    }

    #[test]
    fn unjust_count_increments() {
        let mut j = JusticeMetric::with_threshold(0.20);
        for c in 0..40 {
            j.observe("A", 0.9, c);
            j.observe("B", 0.4, c);
        }
        let _ = j.evaluate();
        let _ = j.evaluate();
        assert_eq!(j.total_unjust_verdicts, 2);
    }

    #[test]
    fn manifest_includes_threshold() {
        let j = JusticeMetric::with_threshold(0.30);
        let m = j.manifest();
        assert!(m.contains("0.30"));
    }

    #[test]
    fn tiny_disparity_is_fair() {
        let mut j = JusticeMetric::with_threshold(0.20);
        for c in 0..40 {
            j.observe("A", 0.70, c);
            j.observe("B", 0.71, c);
        }
        let v = j.evaluate();
        assert!(v.is_fair());
    }
}
