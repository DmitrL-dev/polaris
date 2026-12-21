//! Curiosity decay — explored topics fade so she seeks novel.
//!
//! Sprint #95 (11 May 2026). After repeated exposure, novelty signal
//! should decrease — she should seek what she HASN'T seen. Tracks
//! topic familiarity by hash; familiarity grows with exposure, decays
//! with time. Suggests «pursue topic X — least familiar».

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TopicFamiliarity {
    pub topic_hash: u64,
    pub label: String,
    pub exposure_count: u32,
    pub last_seen_cycle: usize,
    pub familiarity: f32, // 0 = novel, 1 = saturated
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct CuriosityDecay {
    #[cfg_attr(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")), serde(serialize_with="crate::body_replay::topics"))]
    pub topics: HashMap<u64, TopicFamiliarity>,
    pub max_topics: usize,
    pub decay_rate_per_cycle: f32,
    pub growth_per_exposure: f32,
}

impl CuriosityDecay {
    pub fn new() -> Self {
        Self {
            topics: HashMap::new(),
            max_topics: 1024,
            decay_rate_per_cycle: 0.00001,
            growth_per_exposure: 0.1,
        }
    }

    fn hash_label(s: &str) -> u64 {
        let mut h: u64 = 14695981039346656037;
        for b in s.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        h
    }

    pub fn expose(&mut self, cycle: usize, label: &str) {
        let key = Self::hash_label(label);
        let entry = self.topics.entry(key).or_insert_with(|| TopicFamiliarity {
            topic_hash: key,
            label: label.to_string(),
            exposure_count: 0,
            last_seen_cycle: cycle,
            familiarity: 0.0,
        });
        // Decay since last seen.
        let dt = cycle.saturating_sub(entry.last_seen_cycle) as f32;
        entry.familiarity = (entry.familiarity - self.decay_rate_per_cycle * dt).max(0.0);
        entry.exposure_count += 1;
        entry.last_seen_cycle = cycle;
        entry.familiarity = (entry.familiarity + self.growth_per_exposure).min(1.0);
        // Bound size.
        while self.topics.len() > self.max_topics {
            // Drop most-saturated (boring) one.
            if let Some(boring) = self
                .topics
                .iter()
                .max_by(|(_, a), (_, b)| {
                    a.familiarity
                        .partial_cmp(&b.familiarity)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(&k, _)| k)
            {
                #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
                let boring = match crate::body_replay::take_eviction(cycle) {
                    Some(rank) => self.tied_candidate(key, boring, rank),
                    None if crate::body_replay::canonical() => self.topics.keys().copied()
                        .filter(|k| self.topics[k].familiarity == self.topics[&boring].familiarity)
                        .max().expect("finite familiarity maximum"),
                    None => boring,
                };
                self.topics.remove(&boring);
            } else {
                break;
            }
        }
    }

    #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
    fn tied_candidate(&self, inserted: u64, maximum: u64, rank: usize) -> u64 {
        let mut old: Vec<_> = self.topics.keys().copied().filter(|&x| x != inserted).collect();
        assert_eq!(old.len(), self.max_topics);
        old.sort_unstable();
        old.push(inserted);
        let candidate = old[rank];
        assert_eq!(self.topics[&candidate].familiarity, self.topics[&maximum].familiarity,
                   "recorded eviction is not a maximum");
        candidate
    }

    /// Topics sorted by novelty (least familiar first).
    pub fn novel_topics(&self, n: usize) -> Vec<&TopicFamiliarity> {
        let mut v: Vec<_> = self.topics.values().collect();
        v.sort_by(|a, b| {
            a.familiarity
                .partial_cmp(&b.familiarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v.into_iter().take(n).collect()
    }

    pub fn novelty_score(&self, label: &str) -> f32 {
        let key = Self::hash_label(label);
        1.0 - self.topics.get(&key).map(|t| t.familiarity).unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn novelty_drops_with_exposure() {
        let mut c = CuriosityDecay::new();
        for cyc in 0..5 {
            c.expose(cyc, "topic_a");
        }
        let n1 = c.novelty_score("topic_a");
        let n2 = c.novelty_score("topic_unseen");
        assert!(n2 > n1);
    }
}
