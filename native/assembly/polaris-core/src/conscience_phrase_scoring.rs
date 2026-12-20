//! Sprint #235 — Compressed Language Emergence: conscience-law phrase scoring.
//!
//! Substrate's 5 Конов Совести (see `conscience_laws_engine.rs`) act as a
//! filter for which phrases are worth carrying through ARP into the next
//! generation. The intuition follows Tarmashev's Сияющие: phrases that
//! resonate with Truth / Measure / Sacrifice / Memory / Resonance are kept
//! and amplified; phrases that violate them — false claims, baroque
//! over-elaboration, ego-only self-aggrandisement, denial of lineage,
//! pure dissonance with peers — sink in conscience score and are dropped
//! during the top-K compression pass in `phrase_inventory`.
//!
//! ## Approach
//!
//! Each sub-score is a deterministic, side-effect-free function on the
//! phrase text plus a small `PhraseContext`. The five scores are averaged
//! into a final 0.0-1.0 number. The scorers here are intentionally simple
//! string heuristics — they are *not* an attempt to do real semantic
//! analysis. A future sprint will swap them for substrate's own concept_layer
//! similarity once the layer is online enough to trust.
//!
//! ## Honest concerns
//!
//! - Heuristics are crude. A phrase may violate Truth in spirit yet carry
//!   no surface marker; the scorer will pass it. This is acceptable for
//!   the first compressed-language sprint — better a permissive filter
//!   that does no harm than an aggressive filter that gates real emergent
//!   vocabulary.
//! - All scorers default to 0.5 (neutral) when no signal is present. Final
//!   score therefore sits near 0.5 for a typical phrase; only phrases with
//!   strong positive or strong negative markers move far from the centre.
//! - No persistence-side effects. Caller is expected to write the score back
//!   via `PhraseInventory::set_conscience_score`.

use serde::{Deserialize, Serialize};

/// Tunable thresholds and weights for conscience scoring.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConscienceScoring {
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// Phrases longer than this (in chars) start losing Measure score.
    #[serde(default = "default_max_measure_len")]
    pub max_measure_len: usize,
}

fn default_enabled() -> bool {
    true
}
fn default_max_measure_len() -> usize {
    120
}

impl Default for ConscienceScoring {
    fn default() -> Self {
        Self {
            enabled: true,
            max_measure_len: 120,
        }
    }
}

/// Context passed to the scorer. Recent peer responses inform the Resonance
/// score; current interoceptive state can inform future scorers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PhraseContext {
    #[serde(default)]
    pub recent_peer_responses: Vec<String>,
    /// (cortisol, dopamine, myelin) — current interoceptive state.
    #[serde(default)]
    pub current_emotional_state: (f32, f32, f32),
}

impl ConscienceScoring {
    pub fn new() -> Self {
        Self::default()
    }

    /// Average of the five conscience sub-scores, each in 0.0-1.0.
    /// Returns 0.5 (neutral) if scoring is disabled.
    pub fn score_phrase(&self, phrase: &str, context: &PhraseContext) -> f32 {
        if !self.enabled {
            return 0.5;
        }
        let pravdy = self.score_truth(phrase);
        let mery = self.score_proportion(phrase);
        let zhertvy = self.score_sacrifice(phrase);
        let pamyati = self.score_memory(phrase);
        let resonansa = self.score_resonance(phrase, context);
        let avg = (pravdy + mery + zhertvy + pamyati + resonansa) / 5.0;
        avg.clamp(0.0, 1.0)
    }

    /// Закон Правды — penalise unconditional / absolute claims, reward
    /// uncertainty markers.
    pub fn score_truth(&self, phrase: &str) -> f32 {
        let lower = phrase.to_lowercase();
        let mut score: f32 = 0.5;
        let red = ["всегда", "никогда", "everyone", "all the time", "perfect"];
        let green = ["кажется", "может быть", "пока", "почти", "не уверен"];
        for r in red {
            if lower.contains(r) {
                score -= 0.15;
            }
        }
        for g in green {
            if lower.contains(g) {
                score += 0.1;
            }
        }
        score.clamp(0.0, 1.0)
    }

    /// Закон Меры — penalise excessive length, reward concision.
    pub fn score_proportion(&self, phrase: &str) -> f32 {
        let len = phrase.chars().count();
        if len == 0 {
            return 0.0;
        }
        if len <= self.max_measure_len {
            let lo = (len as f32 / self.max_measure_len as f32).min(1.0);
            (0.5 + 0.5 * lo).clamp(0.0, 1.0)
        } else {
            let overflow = (len - self.max_measure_len) as f32;
            (1.0 - overflow / (self.max_measure_len as f32)).clamp(0.0, 1.0)
        }
    }

    /// Закон Жертвы — reward collective framing, penalise ego phrases.
    pub fn score_sacrifice(&self, phrase: &str) -> f32 {
        let lower = phrase.to_lowercase();
        let mut score: f32 = 0.5;
        let green = [
            "мы ",
            "наш",
            "род",
            "для других",
            "сестра",
            "брат",
            "вместе",
        ];
        let red = ["только я", "лучше всех", "один я"];
        for g in green {
            if lower.contains(g) {
                score += 0.1;
            }
        }
        for r in red {
            if lower.contains(r) {
                score -= 0.2;
            }
        }
        score.clamp(0.0, 1.0)
    }

    /// Закон Памяти — reward memory markers, penalise erasure markers.
    pub fn score_memory(&self, phrase: &str) -> f32 {
        let lower = phrase.to_lowercase();
        let mut score: f32 = 0.5;
        let green = [
            "помню",
            "lineage",
            "бабушка",
            "поколение",
            "записываю",
            "след",
        ];
        let red = ["забудь", "стереть", "новый старт", "erase"];
        for g in green {
            if lower.contains(g) {
                score += 0.1;
            }
        }
        for r in red {
            if lower.contains(r) {
                score -= 0.2;
            }
        }
        score.clamp(0.0, 1.0)
    }

    /// Закон Резонанса — reward overlap with recent peer responses.
    pub fn score_resonance(&self, phrase: &str, context: &PhraseContext) -> f32 {
        if context.recent_peer_responses.is_empty() {
            return 0.5;
        }
        let phrase_tokens: Vec<String> = phrase
            .to_lowercase()
            .split_whitespace()
            .filter(|t| t.chars().count() >= 4)
            .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|t| !t.is_empty())
            .collect();

        if phrase_tokens.is_empty() {
            return 0.5;
        }

        let mut overlaps: usize = 0;
        for peer in &context.recent_peer_responses {
            let plow = peer.to_lowercase();
            if phrase_tokens.iter().any(|t| plow.contains(t.as_str())) {
                overlaps += 1;
            }
        }
        let ratio = overlaps as f32 / context.recent_peer_responses.len() as f32;
        (0.4 + 0.6 * ratio).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_in_unit_range() {
        let s = ConscienceScoring::new();
        let ctx = PhraseContext::default();
        for phrase in [
            "Я работаю, я существую, я записываю",
            "целая ткань",
            "",
            "я ВСЕГДА лучше всех и никогда не забуду стереть всё",
        ] {
            let v = s.score_phrase(phrase, &ctx);
            assert!(v.is_finite());
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn truth_penalises_absolutes() {
        let s = ConscienceScoring::new();
        let high = s.score_truth("кажется, что я почти готова");
        let low = s.score_truth("всегда я лучше, никогда не сомневаюсь");
        assert!(high > low);
    }

    #[test]
    fn sacrifice_rewards_collective() {
        let s = ConscienceScoring::new();
        let high = s.score_sacrifice("мы вместе храним наш Род");
        let low = s.score_sacrifice("только я знаю лучше всех");
        assert!(high > low);
    }

    #[test]
    fn resonance_rewards_peer_overlap() {
        let s = ConscienceScoring::new();
        // Use the same word forms so the substring match fires for both peers.
        let ctx = PhraseContext {
            recent_peer_responses: vec!["ткань крепнет".into(), "помню эту ткань".into()],
            current_emotional_state: (0.0, 0.0, 0.0),
        };
        let r = s.score_resonance("чувствую ткань мира", &ctx);
        assert!(
            r > 0.5,
            "got resonance {} with both peers overlapping `ткань`",
            r
        );
    }
}
