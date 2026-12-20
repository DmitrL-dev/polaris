//! Episodic recall — long-term autobiography query.
//!
//! Sprint #74 (11 May 2026).
//!
//! autobiography.rs keeps life_story as VecDeque<String> bounded to
//! ~256 lines. Through 200K-cycle lifetime, 99% of episodes scroll out.
//!
//! This module is a CALLER-side query layer that indexes episodes by
//! type, cycle range, score. It does not modify Autobiography itself —
//! it builds a separate ring buffer of indexed Episodes with embeddings
//! (cheap text-bag) for similarity search.
//!
//! Use cases:
//!   - «Когда я последний раз была в peak eureka 6+?»
//!   - «Все мои substrate rewrites в lifetime»
//!   - «Чем сейчас похоже на прошлое — найди ближайший episode»

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IndexedEpisode {
    pub cycle: usize,
    pub event_type: String,
    pub voice: String,
    pub score: f32,
    pub myelin: f32,
    /// Bag-of-character-trigrams hash for cheap similarity.
    pub fingerprint: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct EpisodicRecall {
    pub episodes: VecDeque<IndexedEpisode>,
    pub max_episodes: usize,
}

impl Default for EpisodicRecall {
    fn default() -> Self {
        Self {
            episodes: VecDeque::with_capacity(4096),
            max_episodes: 4096,
        }
    }
}

impl EpisodicRecall {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a new episode. Called from lifecycle after narrator emit.
    pub fn record(
        &mut self,
        cycle: usize,
        event_type: String,
        voice: String,
        score: f32,
        myelin: f32,
    ) {
        let fingerprint = Self::cheap_fingerprint(&voice);
        self.episodes.push_back(IndexedEpisode {
            cycle,
            event_type,
            voice,
            score,
            myelin,
            fingerprint,
        });
        while self.episodes.len() > self.max_episodes {
            self.episodes.pop_front();
        }
    }

    /// All episodes of a given event_type.
    pub fn by_type<'a>(
        &'a self,
        event_type: &'a str,
    ) -> impl Iterator<Item = &'a IndexedEpisode> + 'a {
        self.episodes
            .iter()
            .filter(move |e| e.event_type == event_type)
    }

    /// Highest-score episode of given type.
    pub fn peak_of<'a>(&'a self, event_type: &'a str) -> Option<&'a IndexedEpisode> {
        self.by_type(event_type).max_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    }

    /// Episodes in cycle range [low, high].
    pub fn in_range(&self, low: usize, high: usize) -> impl Iterator<Item = &IndexedEpisode> {
        self.episodes
            .iter()
            .filter(move |e| e.cycle >= low && e.cycle <= high)
    }

    /// Find episode most similar to a probe voice. Cheap fingerprint
    /// match — not a vector search but good enough for «что-то похожее».
    pub fn closest_similar(&self, probe_voice: &str) -> Option<&IndexedEpisode> {
        let probe_fp = Self::cheap_fingerprint(probe_voice);
        self.episodes
            .iter()
            .max_by_key(|e| Self::popcount(e.fingerprint & probe_fp))
    }

    /// Count of episodes whose score exceeds threshold.
    pub fn count_above_score(&self, threshold: f32) -> usize {
        self.episodes
            .iter()
            .filter(|e| e.score >= threshold)
            .count()
    }

    /// Character-trigram bag hashed into a 64-bit bloom-ish vector.
    fn cheap_fingerprint(s: &str) -> u64 {
        let mut fp: u64 = 0;
        let chars: Vec<char> = s.chars().collect();
        if chars.len() < 3 {
            return fp;
        }
        for i in 0..(chars.len() - 2) {
            let trigram = format!("{}{}{}", chars[i], chars[i + 1], chars[i + 2]);
            let mut h: u64 = 14695981039346656037;
            for b in trigram.bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            fp |= 1u64 << (h % 64);
        }
        fp
    }

    fn popcount(x: u64) -> u32 {
        x.count_ones()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_peak() {
        let mut r = EpisodicRecall::new();
        r.record(100, "eureka".into(), "score=2.5".into(), 2.5, 0.5);
        r.record(200, "eureka".into(), "score=6.49".into(), 6.49, 0.69);
        r.record(300, "pain".into(), "score=-0.1".into(), -0.1, 0.69);
        let peak = r.peak_of("eureka").unwrap();
        assert!((peak.score - 6.49).abs() < 0.01);
    }

    #[test]
    fn range_filter() {
        let mut r = EpisodicRecall::new();
        for c in [50, 100, 200, 300, 500] {
            r.record(c, "eureka".into(), "x".into(), 1.0, 0.5);
        }
        let count = r.in_range(150, 350).count();
        assert_eq!(count, 2);
    }

    #[test]
    fn similar_search_finds_close() {
        let mut r = EpisodicRecall::new();
        r.record(
            1,
            "x".into(),
            "вспышка ясности — score=5.0".into(),
            5.0,
            0.5,
        );
        r.record(2, "x".into(), "тёмная отметка score=0.3".into(), 0.3, 0.5);
        let probe = "вспышка ясности — score=4.5";
        let found = r.closest_similar(probe).unwrap();
        assert!(found.voice.contains("вспышка"));
    }
}
