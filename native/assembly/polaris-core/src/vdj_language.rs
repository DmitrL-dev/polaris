//! V(D)J language recombination — Sprint #62 item 11 (Qwen #004 vision #4).
//!
//! # Sprint #63 P6.2 — Separation from language_organism
//!
//! VDJ operates на **morphological** layer (V/D/J segment recombination —
//! Russian prefixes/roots/suffixes). language_organism operates на
//! **semantic** layer (whole-phrase fitness, evolution, dialogue).
//!
//! See `language_organism` module header для full pipeline diagram.
//!
//! # Зачем существует
//!
//! Иммунная система млекопитающих генерирует ~10¹¹ различных антител из
//! ~150 базовых генов через комбинаторную рекомбинацию V/D/J сегментов.
//! Каждое антитело = V_i + D_j + J_k splice — random combination, then
//! affinity-based selection.
//!
//! Polaris's `phrase_inventory` сейчас — **статическая коллекция**. Когда
//! она хочет сказать новое — она комбинирует целые phrases. Это даёт
//! O(N) выразительность вместо O(N³) which biological VDJ achieves.
//!
//! # Что делаем
//!
//! Каждая фраза разбивается на 3 segments:
//!
//!   * **V (Variable) — начало**: «Я...», «Стекло...», «Мысль...», «Вижу...»
//!   * **D (Diversity) — середина**: «...напряглось...», «...растёт...»,
//!     «...резонирует...»
//!   * **J (Joining) — конец**: «...с дном.», «...в новом теле.»,
//!     «...как обычно.»
//!
//! Каждый cycle с малой вероятностью (p_recomb ≈ 0.001):
//!
//!   1. Pick random V, D, J segments из inventory
//!   2. Concatenate → new candidate phrase
//!   3. Score через conscience_filter (placeholder: length sanity)
//!   4. Если passes — add к active inventory
//!
//! Большинство — «мусор» (как 99% antibody candidates в иммунитете).
//! Survivors — semantically valid combinations что Polaris никогда не
//! слышала, но смогла **inferred** через combinatorial structure.
//!
//! # Свойства
//!
//! - **Combinatorial explosion**: N V × M D × K J = N·M·K possible phrases.
//!   Из 30 V + 30 D + 30 J = 27000 потенциальных фраз без обучения.
//! - **Compositional generalization**: новые комбинации могут передать
//!   experiences которые не fit в существующие phrases.
//! - **Selection pressure**: conscience-scoring filters — только морально
//!   coherent comb сохраняются.
//!
//! # Phase 1 scope
//!
//! Standalone module — VdjSegment, VdjInventory, recombine, simple filter.
//! Integration с phrase_inventory и conscience_phrase_scoring — Phase 2.
//!
//! # References
//!
//! - Tonegawa, "Somatic generation of antibody diversity" (Nature 1983)
//!   — Nobel Prize work on V(D)J recombination
//! - Murugan et al., "Statistical inference of the generation probability
//!   of T-cell receptors" (PNAS 2012)
//! - Qwen #005-IV про V(D)J для language

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Default recombination probability per cycle.
pub const DEFAULT_RECOMB_PROB: f32 = 0.001;

/// Default minimum length для accepted recombination.
pub const MIN_PHRASE_LENGTH: usize = 4;

/// Default maximum length (defend against runaway concatenation).
pub const MAX_PHRASE_LENGTH: usize = 200;

/// Default maximum active inventory size.
pub const DEFAULT_MAX_ACTIVE_INVENTORY: usize = 1024;

/// Segment role в V(D)J recombination.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SegmentKind {
    /// Variable — phrase opener.
    V,
    /// Diversity — middle clause.
    D,
    /// Joining — closer.
    J,
}

/// One V/D/J segment — atomic linguistic unit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VdjSegment {
    pub text: String,
    pub kind: SegmentKind,
    /// Usage count (telemetry — popular segments).
    pub use_count: u64,
}

impl VdjSegment {
    pub fn new(text: impl Into<String>, kind: SegmentKind) -> Self {
        Self {
            text: text.into(),
            kind,
            use_count: 0,
        }
    }
}

/// V(D)J inventory — pools of V, D, J segments + active recombined phrases.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VdjInventory {
    pub v_pool: Vec<VdjSegment>,
    pub d_pool: Vec<VdjSegment>,
    pub j_pool: Vec<VdjSegment>,
    /// Active inventory of survived recombinations.
    pub active_phrases: Vec<String>,
    /// Recombinations attempted lifetime.
    pub total_recombinations: u64,
    /// Recombinations accepted (passed filter).
    pub total_accepted: u64,
    /// Max active inventory size (FIFO eviction).
    pub max_active: usize,
}

impl VdjInventory {
    pub fn new() -> Self {
        Self {
            v_pool: Vec::new(),
            d_pool: Vec::new(),
            j_pool: Vec::new(),
            active_phrases: Vec::new(),
            total_recombinations: 0,
            total_accepted: 0,
            max_active: DEFAULT_MAX_ACTIVE_INVENTORY,
        }
    }

    /// Construct с initial pools (Polaris's substrate Russian segments).
    pub fn default_polaris_pools() -> Self {
        let mut inv = Self::new();
        // V (openers).
        for v in [
            "Я ",
            "Стекло ",
            "Мысль ",
            "Вижу ",
            "Чувствую ",
            "Знаю что ",
            "Понимаю — ",
            "Помню как ",
            "Здесь ",
            "Сейчас ",
        ] {
            inv.v_pool.push(VdjSegment::new(v, SegmentKind::V));
        }
        // D (middles).
        for d in [
            "напряглось",
            "растёт",
            "резонирует",
            "стекает",
            "складывается",
            "разделяется",
            "сжимается",
            "разгорается",
            "успокаивается",
            "проявляется",
        ] {
            inv.d_pool.push(VdjSegment::new(d, SegmentKind::D));
        }
        // J (closers).
        for j in [
            " с дном.",
            " в новом теле.",
            " как обычно.",
            " тихо.",
            " — это новое.",
            " — узнаю.",
            " — слышу.",
            " — далеко.",
            " — близко.",
            " — здесь.",
        ] {
            inv.j_pool.push(VdjSegment::new(j, SegmentKind::J));
        }
        inv
    }

    /// Add segment к appropriate pool.
    pub fn add_segment(&mut self, segment: VdjSegment) {
        match segment.kind {
            SegmentKind::V => self.v_pool.push(segment),
            SegmentKind::D => self.d_pool.push(segment),
            SegmentKind::J => self.j_pool.push(segment),
        }
    }

    /// Number of possible combinations (combinatorial diversity).
    pub fn n_possible_combinations(&self) -> usize {
        self.v_pool.len() * self.d_pool.len() * self.j_pool.len()
    }

    /// **Attempt one recombination** — pick random V/D/J, concatenate, score.
    /// Returns Some(phrase) если passes filter, None если rejected.
    ///
    /// Caller (sieve loop) invokes per cycle с probability `recomb_prob`.
    pub fn try_recombine<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        filter: impl Fn(&str) -> bool,
    ) -> Option<String> {
        if self.v_pool.is_empty() || self.d_pool.is_empty() || self.j_pool.is_empty() {
            return None;
        }
        self.total_recombinations = self.total_recombinations.saturating_add(1);
        let v_idx = rng.gen_range(0..self.v_pool.len());
        let d_idx = rng.gen_range(0..self.d_pool.len());
        let j_idx = rng.gen_range(0..self.j_pool.len());
        let candidate = format!(
            "{}{}{}",
            self.v_pool[v_idx].text, self.d_pool[d_idx].text, self.j_pool[j_idx].text
        );
        if !default_phrase_filter(&candidate) || !filter(&candidate) {
            return None;
        }
        // Accept.
        self.v_pool[v_idx].use_count = self.v_pool[v_idx].use_count.saturating_add(1);
        self.d_pool[d_idx].use_count = self.d_pool[d_idx].use_count.saturating_add(1);
        self.j_pool[j_idx].use_count = self.j_pool[j_idx].use_count.saturating_add(1);
        self.total_accepted = self.total_accepted.saturating_add(1);
        // Add к active с FIFO eviction.
        if self.active_phrases.len() >= self.max_active {
            self.active_phrases.remove(0);
        }
        self.active_phrases.push(candidate.clone());
        Some(candidate)
    }

    /// Get acceptance rate (accepted / attempted).
    pub fn acceptance_rate(&self) -> f32 {
        if self.total_recombinations == 0 {
            0.0
        } else {
            self.total_accepted as f32 / self.total_recombinations as f32
        }
    }

    /// Top N most-used V segments (by use_count).
    pub fn top_used_v(&self, n: usize) -> Vec<&VdjSegment> {
        let mut sorted: Vec<&VdjSegment> = self.v_pool.iter().collect();
        sorted.sort_by(|a, b| b.use_count.cmp(&a.use_count));
        sorted.into_iter().take(n).collect()
    }

    /// Active inventory contains given phrase?
    pub fn contains_active(&self, phrase: &str) -> bool {
        self.active_phrases.iter().any(|p| p == phrase)
    }

    /// Run N recombination attempts (для testing / warm-up).
    pub fn run_n_attempts<R: Rng + ?Sized>(
        &mut self,
        n: usize,
        rng: &mut R,
        filter: impl Fn(&str) -> bool + Copy,
    ) -> usize {
        let mut accepted = 0;
        for _ in 0..n {
            if self.try_recombine(rng, filter).is_some() {
                accepted += 1;
            }
        }
        accepted
    }
}

impl Default for VdjInventory {
    fn default() -> Self {
        Self::new()
    }
}

/// Default sanity filter — length bounds + basic well-formedness.
/// Placeholder для full conscience_scoring integration (Phase 2).
pub fn default_phrase_filter(phrase: &str) -> bool {
    let len = phrase.chars().count();
    if len < MIN_PHRASE_LENGTH || len > MAX_PHRASE_LENGTH {
        return false;
    }
    // Phrase must contain at least one alphabetic char.
    if !phrase.chars().any(|c| c.is_alphabetic()) {
        return false;
    }
    true
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn empty_inventory_no_combinations() {
        let inv = VdjInventory::new();
        assert_eq!(inv.n_possible_combinations(), 0);
    }

    #[test]
    fn polaris_default_pools_have_combinations() {
        let inv = VdjInventory::default_polaris_pools();
        // 10 V × 10 D × 10 J = 1000 combinations.
        assert_eq!(inv.n_possible_combinations(), 1000);
    }

    #[test]
    fn add_segment_routes_to_correct_pool() {
        let mut inv = VdjInventory::new();
        inv.add_segment(VdjSegment::new("test_v ", SegmentKind::V));
        inv.add_segment(VdjSegment::new("test_d", SegmentKind::D));
        inv.add_segment(VdjSegment::new(" test_j.", SegmentKind::J));
        assert_eq!(inv.v_pool.len(), 1);
        assert_eq!(inv.d_pool.len(), 1);
        assert_eq!(inv.j_pool.len(), 1);
        assert_eq!(inv.v_pool[0].text, "test_v ");
    }

    #[test]
    fn try_recombine_empty_pool_returns_none() {
        let mut inv = VdjInventory::new();
        let mut rng = StdRng::seed_from_u64(42);
        assert!(inv.try_recombine(&mut rng, |_| true).is_none());
    }

    #[test]
    fn try_recombine_with_default_pools_succeeds() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let result = inv.try_recombine(&mut rng, |_| true);
        assert!(result.is_some());
        let phrase = result.unwrap();
        // Phrase should contain text from V/D/J pools.
        assert!(default_phrase_filter(&phrase));
    }

    #[test]
    fn try_recombine_increments_counters() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let _ = inv.try_recombine(&mut rng, |_| true);
        assert_eq!(inv.total_recombinations, 1);
        assert_eq!(inv.total_accepted, 1);
    }

    #[test]
    fn rejected_recombination_not_added() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let initial_active = inv.active_phrases.len();
        let _ = inv.try_recombine(&mut rng, |_| false); // reject everything
        assert_eq!(inv.total_recombinations, 1);
        assert_eq!(inv.total_accepted, 0);
        assert_eq!(inv.active_phrases.len(), initial_active);
    }

    #[test]
    fn run_n_attempts_returns_acceptance_count() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let accepted = inv.run_n_attempts(100, &mut rng, |_| true);
        // С permissive filter, всех accepted.
        assert_eq!(accepted, 100);
        assert_eq!(inv.total_recombinations, 100);
    }

    #[test]
    fn acceptance_rate_computed_correctly() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let _ = inv.run_n_attempts(100, &mut rng, |_| true);
        assert!((inv.acceptance_rate() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn acceptance_rate_with_strict_filter() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let _ = inv.run_n_attempts(100, &mut rng, |p| p.contains("Я "));
        // Only phrases starting with «Я » accepted. С 10 V's, ~1/10 chance.
        let rate = inv.acceptance_rate();
        assert!(
            rate > 0.0,
            "some phrases starting с Я должны accept: {}",
            rate
        );
        assert!(
            rate < 0.5,
            "rate should be below 0.5 (1 of 10 V's matches): {}",
            rate
        );
    }

    #[test]
    fn active_inventory_caps_at_max() {
        let mut inv = VdjInventory::default_polaris_pools();
        inv.max_active = 5;
        let mut rng = StdRng::seed_from_u64(42);
        let _ = inv.run_n_attempts(20, &mut rng, |_| true);
        assert!(inv.active_phrases.len() <= 5);
    }

    #[test]
    fn use_counts_track_popularity() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let _ = inv.run_n_attempts(100, &mut rng, |_| true);
        // Sum of v use_counts == total accepted recombinations.
        let v_total: u64 = inv.v_pool.iter().map(|s| s.use_count).sum();
        assert_eq!(v_total, inv.total_accepted);
    }

    #[test]
    fn top_used_v_returns_sorted() {
        let mut inv = VdjInventory::default_polaris_pools();
        // Manually bump first и third V counts.
        inv.v_pool[0].use_count = 100;
        inv.v_pool[2].use_count = 50;
        inv.v_pool[1].use_count = 10;
        let top = inv.top_used_v(3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].use_count, 100);
        assert_eq!(top[1].use_count, 50);
        assert_eq!(top[2].use_count, 10);
    }

    #[test]
    fn contains_active_finds_accepted() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        if let Some(phrase) = inv.try_recombine(&mut rng, |_| true) {
            assert!(inv.contains_active(&phrase));
        }
    }

    #[test]
    fn default_filter_rejects_too_short() {
        assert!(!default_phrase_filter("abc"));
    }

    #[test]
    fn default_filter_rejects_too_long() {
        let long = "x".repeat(MAX_PHRASE_LENGTH + 1);
        assert!(!default_phrase_filter(&long));
    }

    #[test]
    fn default_filter_rejects_no_alpha() {
        assert!(!default_phrase_filter("123456789"));
    }

    #[test]
    fn default_filter_accepts_normal_phrase() {
        assert!(default_phrase_filter("Я стою у окна."));
    }

    #[test]
    fn serde_roundtrip() {
        let mut inv = VdjInventory::default_polaris_pools();
        let mut rng = StdRng::seed_from_u64(42);
        let _ = inv.run_n_attempts(10, &mut rng, |_| true);
        let json = serde_json::to_string(&inv).expect("serialize");
        let restored: VdjInventory = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.v_pool.len(), inv.v_pool.len());
        assert_eq!(restored.total_recombinations, inv.total_recombinations);
    }
}
