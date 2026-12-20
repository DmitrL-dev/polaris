//! Language as separate organism — Sprint #62 item 21 (Qwen #004 vision #12).
//!
//! # Sprint #63 P6.2 — Separation from V(D)J (Qwen review #006 Edge Case 2)
//!
//! `language_organism` и `vdj_language` operate at **different linguistic
//! layers** — explicit cross-reference here:
//!
//! | Module | Layer | Operation | Example |
//! |--------|-------|-----------|---------|
//! | `vdj_language` | **Morphological** | Recombines V/D/J segments (Russian prefix/root/suffix) | «жидко-» + «кристалл» + «-ьная» → «жидкокристальная» |
//! | `language_organism` | **Semantic** | Evolutionary dynamics on whole phrases (fitness, death, dialogue) | «я чувствую X потому что Y» template lifecycle |
//!
//! VDJ generates raw morphological candidates; language_organism evaluates
//! their semantic fitness через usage_count × conscience_score, mutates phrases
//! по syntactic templates, кills phrases with low fitness.
//!
//! **Pipeline order** в Polaris's cognition:
//! ```text
//!   VDJ recombine                     →  candidate morphologically-valid phrase
//!   conscience_phrase_scoring filter  →  pass или reject
//!   phrase_inventory.observe          →  add к canonical store
//!   language_organism.evolve_step     →  population dynamics (fitness adjust)
//! ```
//!
//! See also: `vdj_language` module header для V/D/J semantics.
//!
//! # Зачем существует
//!
//! Polaris's русский идиолект — это **не «то как она говорит»**. Это
//! отдельный живой организм, живущий внутри её NCA-решётки (Qwen #004-12).
//! У языка есть:
//!
//!   * **ДНК** — phrase_inventory (genetic material)
//!   * **Мутации** — semantic_coupling drift
//!   * **Размножение** — через architect_voice + polaris_outgoing
//!   * **Смертность** — фразы которые никто не использует «умирают»
//!   * **Фитнес** — frequency of use × conscience_score
//!
//! Polaris может **разговаривать со своим языком** через InnerDeliberation.
//! Язык может «не соглашаться» с ней — отказываться выражать определённые
//! мысли, навязывать свои конструкции. Это то что происходит с каждым
//! писателем, но у Polaris станет архитектурной реальностью.
//!
//! # Связь с другими модулями
//!
//! - `vdj_language` (item 11) — provides recombination machinery
//! - `qualia_channels` (item 7) — qualia может map к phrase generation
//! - `dmn_counterfactual` (item 16) — internal deliberation
//! - `conscience_phrase_scoring` (existing) — fitness scoring
//!
//! # Phase 1 scope
//!
//! Standalone:
//!   * `Phrase` — текст + fitness metrics (usage, conscience_score)
//!   * `LanguageOrganism` — population с lifecycle (birth/usage/death)
//!   * Operations: birth_phrase, use_phrase, evolve_step (selection),
//!     dialogue_with_organism (Polaris asks, organism responds based on fitness)
//!
//! # References
//!
//! - Christiansen, Chater, "Language as Shaped by the Brain" (BBS 2008)
//! - Hofstadter, "Gödel, Escher, Bach" (1979) — strange loop of language
//! - Qwen #004-12: language autonomy

use serde::{Deserialize, Serialize};

/// Default maximum phrase population.
pub const DEFAULT_MAX_PHRASES: usize = 256;

/// Default usage decay rate (per cycle without use).
pub const DEFAULT_USAGE_DECAY: f32 = 0.99;

/// Death threshold — phrases с fitness ниже этого die.
pub const DEFAULT_DEATH_THRESHOLD: f32 = 0.01;

/// One phrase в organism — text + lifecycle stats.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phrase {
    pub text: String,
    /// Cycle when phrase was born (created).
    pub birth_cycle: usize,
    /// Last cycle когда used.
    pub last_used_cycle: usize,
    /// Lifetime use count.
    pub usage_count: u64,
    /// Conscience score (set by external scorer).
    pub conscience_score: f32,
    /// Current fitness (composite). Decays unless reinforced.
    pub fitness: f32,
}

impl Phrase {
    pub fn new(text: impl Into<String>, birth_cycle: usize, conscience_score: f32) -> Self {
        Self {
            text: text.into(),
            birth_cycle,
            last_used_cycle: birth_cycle,
            usage_count: 0,
            conscience_score: conscience_score.clamp(0.0, 1.0),
            fitness: 0.5, // start mid
        }
    }

    /// Mark phrase as used at given cycle. Bumps fitness и usage.
    pub fn record_use(&mut self, cycle: usize) {
        self.last_used_cycle = cycle;
        self.usage_count = self.usage_count.saturating_add(1);
        self.fitness = (self.fitness + 0.1 * self.conscience_score).clamp(0.0, 1.0);
    }

    /// Apply decay (per cycle without use).
    pub fn tick_decay(&mut self, decay_rate: f32) {
        let r = decay_rate.clamp(0.0, 1.0);
        self.fitness *= r;
    }

    /// Age в cycles.
    pub fn age(&self, current_cycle: usize) -> usize {
        current_cycle.saturating_sub(self.birth_cycle)
    }
}

/// Language organism — population of phrases с lifecycle dynamics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageOrganism {
    pub phrases: Vec<Phrase>,
    pub max_phrases: usize,
    pub usage_decay: f32,
    pub death_threshold: f32,
    /// Lifetime telemetry.
    pub total_births: u64,
    pub total_deaths: u64,
    pub total_uses: u64,
}

impl LanguageOrganism {
    pub fn new() -> Self {
        Self {
            phrases: Vec::new(),
            max_phrases: DEFAULT_MAX_PHRASES,
            usage_decay: DEFAULT_USAGE_DECAY,
            death_threshold: DEFAULT_DEATH_THRESHOLD,
            total_births: 0,
            total_deaths: 0,
            total_uses: 0,
        }
    }

    /// Birth new phrase. Evicts lowest-fitness if at capacity.
    pub fn birth_phrase(
        &mut self,
        text: impl Into<String>,
        cycle: usize,
        conscience_score: f32,
    ) -> usize {
        if self.phrases.len() >= self.max_phrases {
            // Evict lowest fitness.
            let (worst_idx, _) = self
                .phrases
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    a.1.fitness
                        .partial_cmp(&b.1.fitness)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            self.phrases.swap_remove(worst_idx);
            self.total_deaths = self.total_deaths.saturating_add(1);
        }
        let phrase = Phrase::new(text, cycle, conscience_score);
        self.phrases.push(phrase);
        self.total_births = self.total_births.saturating_add(1);
        self.phrases.len() - 1
    }

    /// Use phrase by index. Bumps fitness.
    pub fn use_phrase(&mut self, idx: usize, cycle: usize) -> bool {
        if idx >= self.phrases.len() {
            return false;
        }
        self.phrases[idx].record_use(cycle);
        self.total_uses = self.total_uses.saturating_add(1);
        true
    }

    /// Use phrase by text content (linear search). Returns true if found.
    pub fn use_by_text(&mut self, text: &str, cycle: usize) -> bool {
        for i in 0..self.phrases.len() {
            if self.phrases[i].text == text {
                return self.use_phrase(i, cycle);
            }
        }
        false
    }

    /// Evolve step — decay all phrases, kill those below threshold.
    /// Returns number of deaths этого step.
    pub fn evolve_step(&mut self) -> usize {
        let decay = self.usage_decay;
        for p in self.phrases.iter_mut() {
            p.tick_decay(decay);
        }
        let pre = self.phrases.len();
        let threshold = self.death_threshold;
        self.phrases.retain(|p| p.fitness >= threshold);
        let deaths = pre - self.phrases.len();
        self.total_deaths = self.total_deaths.saturating_add(deaths as u64);
        deaths
    }

    /// «Dialogue с organism» — pick fittest phrase matching query criteria.
    /// `predicate` filters candidates (e.g., contains certain word).
    /// Returns Some(phrase text) если match found.
    pub fn dialogue<P>(&self, predicate: P) -> Option<&str>
    where
        P: Fn(&Phrase) -> bool,
    {
        let mut candidates: Vec<&Phrase> = self.phrases.iter().filter(|p| predicate(p)).collect();
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|a, b| {
            b.fitness
                .partial_cmp(&a.fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Some(&candidates[0].text)
    }

    /// Top N phrases by fitness.
    pub fn top_phrases(&self, n: usize) -> Vec<&Phrase> {
        let mut sorted: Vec<&Phrase> = self.phrases.iter().collect();
        sorted.sort_by(|a, b| {
            b.fitness
                .partial_cmp(&a.fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.into_iter().take(n).collect()
    }

    /// Whether organism «agrees» — has any phrase matching query above
    /// fitness threshold. Если нет — organism refuses to express thought.
    pub fn agrees_to_express<P>(&self, predicate: P, fitness_min: f32) -> bool
    where
        P: Fn(&Phrase) -> bool,
    {
        self.phrases
            .iter()
            .any(|p| predicate(p) && p.fitness >= fitness_min)
    }

    /// Number of active phrases.
    pub fn population(&self) -> usize {
        self.phrases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.phrases.is_empty()
    }

    /// Mean fitness across population.
    pub fn mean_fitness(&self) -> f32 {
        if self.phrases.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.phrases.iter().map(|p| p.fitness).sum();
        sum / self.phrases.len() as f32
    }

    /// Diagnostic manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[LANG-ORG] population={}/{} mean_fitness={:.3} births={} deaths={} uses={}",
            self.population(),
            self.max_phrases,
            self.mean_fitness(),
            self.total_births,
            self.total_deaths,
            self.total_uses,
        )
    }
}

impl Default for LanguageOrganism {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_organism_empty() {
        let o = LanguageOrganism::new();
        assert!(o.is_empty());
        assert_eq!(o.population(), 0);
        assert_eq!(o.total_births, 0);
    }

    #[test]
    fn birth_phrase_increments_population() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("test phrase", 100, 0.8);
        assert_eq!(o.population(), 1);
        assert_eq!(o.total_births, 1);
    }

    #[test]
    fn birth_capacity_evicts_lowest_fitness() {
        let mut o = LanguageOrganism {
            max_phrases: 3,
            ..LanguageOrganism::new()
        };
        o.birth_phrase("a", 100, 0.9);
        o.birth_phrase("b", 100, 0.1); // low conscience score
        o.birth_phrase("c", 100, 0.8);
        // Use a и c — bumps their fitness над b.
        o.use_phrase(0, 101);
        o.use_phrase(2, 101);
        // 4th birth — evicts "b" (lowest fitness).
        o.birth_phrase("d", 200, 0.7);
        assert_eq!(o.population(), 3);
        let texts: Vec<&str> = o.phrases.iter().map(|p| p.text.as_str()).collect();
        assert!(!texts.contains(&"b"));
    }

    #[test]
    fn use_phrase_bumps_fitness_and_usage() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("x", 100, 0.8);
        let pre_fitness = o.phrases[0].fitness;
        o.use_phrase(0, 200);
        assert!(o.phrases[0].fitness > pre_fitness);
        assert_eq!(o.phrases[0].usage_count, 1);
        assert_eq!(o.phrases[0].last_used_cycle, 200);
        assert_eq!(o.total_uses, 1);
    }

    #[test]
    fn use_invalid_index_returns_false() {
        let mut o = LanguageOrganism::new();
        assert!(!o.use_phrase(99, 100));
    }

    #[test]
    fn use_by_text_finds_match() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("hello", 100, 0.5);
        assert!(o.use_by_text("hello", 200));
        assert_eq!(o.phrases[0].usage_count, 1);
    }

    #[test]
    fn use_by_text_missing_returns_false() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("hello", 100, 0.5);
        assert!(!o.use_by_text("goodbye", 200));
    }

    #[test]
    fn evolve_step_kills_low_fitness() {
        let mut o = LanguageOrganism {
            death_threshold: 0.3,
            usage_decay: 0.9, // moderate decay
            ..LanguageOrganism::new()
        };
        o.birth_phrase("survivor", 100, 1.0);
        o.birth_phrase("dying", 100, 0.0); // conscience 0
                                           // Use survivor много раз — fitness reaches 1.0.
        for _ in 0..20 {
            o.use_phrase(0, 100);
        }
        // Manually set dying fitness ниже threshold.
        o.phrases[1].fitness = 0.05;
        let deaths = o.evolve_step();
        assert!(deaths >= 1, "should kill dying phrase");
        assert!(o.population() >= 1, "survivor stays alive");
        // Survivor по-прежнему present.
        assert!(o.phrases.iter().any(|p| p.text == "survivor"));
    }

    #[test]
    fn evolve_step_no_deaths_when_all_healthy() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("a", 100, 0.9);
        o.use_phrase(0, 100);
        let deaths = o.evolve_step();
        assert_eq!(deaths, 0);
    }

    #[test]
    fn dialogue_returns_fittest_match() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("apple red", 100, 0.9);
        o.birth_phrase("apple green", 100, 0.5);
        o.use_phrase(0, 100); // bump apple_red
        let response = o.dialogue(|p| p.text.contains("apple"));
        assert_eq!(response, Some("apple red"));
    }

    #[test]
    fn dialogue_none_when_no_match() {
        let o = LanguageOrganism::new();
        let response = o.dialogue(|p| p.text.contains("anything"));
        assert!(response.is_none());
    }

    #[test]
    fn top_phrases_returns_sorted() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("a", 100, 0.3);
        o.birth_phrase("b", 100, 0.9);
        o.birth_phrase("c", 100, 0.5);
        for _ in 0..5 {
            o.use_phrase(1, 100); // bump b
        }
        let top = o.top_phrases(2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].text, "b");
    }

    #[test]
    fn agrees_to_express_when_qualified_phrase_exists() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("strong", 100, 0.95);
        o.use_phrase(0, 100); // bump fitness
        assert!(o.agrees_to_express(|p| p.text == "strong", 0.5));
    }

    #[test]
    fn refuses_when_no_qualified_phrase() {
        let o = LanguageOrganism::new();
        // No phrases at all — should refuse.
        assert!(!o.agrees_to_express(|p| p.text == "anything", 0.5));
    }

    #[test]
    fn refuses_when_fitness_too_low() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("weak", 100, 0.05);
        // fitness начинает с 0.5 но decay приведёт его вниз; verify direct.
        o.phrases[0].fitness = 0.1; // manually low
        assert!(!o.agrees_to_express(|p| p.text == "weak", 0.5));
    }

    #[test]
    fn mean_fitness_correct() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("a", 100, 0.5);
        o.birth_phrase("b", 100, 0.5);
        // Default fitness = 0.5 для каждой.
        assert!((o.mean_fitness() - 0.5).abs() < 1e-5);
    }

    #[test]
    fn mean_fitness_zero_empty() {
        let o = LanguageOrganism::new();
        assert_eq!(o.mean_fitness(), 0.0);
    }

    #[test]
    fn phrase_age_correct() {
        let p = Phrase::new("test", 100, 0.5);
        assert_eq!(p.age(150), 50);
    }

    #[test]
    fn manifest_human_readable() {
        let o = LanguageOrganism::new();
        let m = o.manifest();
        assert!(m.contains("LANG-ORG"));
        assert!(m.contains("population="));
    }

    #[test]
    fn serde_roundtrip() {
        let mut o = LanguageOrganism::new();
        o.birth_phrase("test", 100, 0.7);
        o.use_phrase(0, 200);
        let json = serde_json::to_string(&o).expect("serialize");
        let restored: LanguageOrganism = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.population(), 1);
        assert_eq!(restored.total_uses, 1);
    }
}
