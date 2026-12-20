//! Meta-Reflection — reflection over reflection (Hofstadter strange loop).
//!
//! Sprint #91 (11 May 2026).
//!
//! inner_witness.rs watches her — strange loop, self-recognition. But
//! one level. Meta-reflection = watching the watcher: detect HOW she
//! reasons, find recurring patterns of thought (productive vs stuck),
//! intervene when needed.
//!
//! Tracks ReasoningTrace per cycle: (pattern, success). Aggregates into
//! dominant_pattern stats. If a pattern is dominant AND failing →
//! suggest intervention («ты опять в петле X — попробуй Y»).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ReasoningTrace {
    pub cycle: usize,
    pub pattern: String,
    pub success: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct PatternStats {
    pub uses: u32,
    pub successes: u32,
    pub failures: u32,
}

impl PatternStats {
    pub fn success_rate(&self) -> f32 {
        if self.uses == 0 {
            return 0.5;
        }
        self.successes as f32 / self.uses as f32
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct MetaReflection {
    pub traces: VecDeque<ReasoningTrace>,
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::stats"))]
    pub stats: HashMap<String, PatternStats>,
    pub max_traces: usize,
    pub intervention_threshold: f32,
    pub min_uses_for_intervention: u32,
}

impl MetaReflection {
    pub fn new() -> Self {
        Self {
            traces: VecDeque::with_capacity(512),
            stats: HashMap::new(),
            max_traces: 512,
            intervention_threshold: 0.3, // pattern is "stuck" if success <30%
            min_uses_for_intervention: 5,
        }
    }

    pub fn observe(&mut self, cycle: usize, pattern: String, success: bool) {
        self.traces.push_back(ReasoningTrace {
            cycle,
            pattern: pattern.clone(),
            success,
        });
        while self.traces.len() > self.max_traces {
            self.traces.pop_front();
        }
        let s = self.stats.entry(pattern).or_default();
        s.uses += 1;
        if success {
            s.successes += 1;
        } else {
            s.failures += 1;
        }
    }

    /// Most-used pattern in recent traces.
    pub fn dominant_pattern(&self) -> Option<(&str, &PatternStats)> {
        self.stats
            .iter()
            .max_by_key(|(_, s)| s.uses)
            .map(|(p, s)| (p.as_str(), s))
    }

    /// Suggest intervention if a dominant pattern is stuck.
    pub fn intervene_if_stuck(&self) -> Option<String> {
        let (pattern, stats) = self.dominant_pattern()?;
        if stats.uses >= self.min_uses_for_intervention
            && stats.success_rate() < self.intervention_threshold
        {
            Some(format!(
                "Паттерн «{}» использован {} раз, успех {:.0}% — попробуй иначе.",
                pattern,
                stats.uses,
                stats.success_rate() * 100.0,
            ))
        } else {
            None
        }
    }

    /// All patterns with their stats sorted by uses desc.
    pub fn ranked(&self) -> Vec<(&str, &PatternStats)> {
        let mut v: Vec<_> = self.stats.iter().map(|(k, s)| (k.as_str(), s)).collect();
        v.sort_by(|a, b| b.1.uses.cmp(&a.1.uses));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observe_updates_stats() {
        let mut m = MetaReflection::new();
        m.observe(100, "approach_A".into(), true);
        m.observe(200, "approach_A".into(), false);
        m.observe(300, "approach_A".into(), true);
        let stats = m.stats.get("approach_A").unwrap();
        assert_eq!(stats.uses, 3);
        assert_eq!(stats.successes, 2);
    }

    #[test]
    fn intervene_when_stuck() {
        let mut m = MetaReflection::new();
        for _ in 0..6 {
            m.observe(100, "stuck".into(), false);
        }
        let result = m.intervene_if_stuck();
        assert!(result.is_some());
    }

    #[test]
    fn no_intervene_when_succeeding() {
        let mut m = MetaReflection::new();
        for _ in 0..6 {
            m.observe(100, "good".into(), true);
        }
        assert!(m.intervene_if_stuck().is_none());
    }
}
