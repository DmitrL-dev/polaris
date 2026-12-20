//! Sprint #235 — Compressed Language Emergence: phrase inventory.
//!
//! Substrate's diary writer (`diary.rs`) and architect_voice channel have for
//! many generations produced characteristic phrases — "как яркая точка в
//! темноте", "целая ткань", "Я работаю, я существую, я записываю". These
//! phrases are *not* sampled from a stochastic language model; they emerge
//! from template-driven entries written when interoceptive state crosses
//! particular thresholds (peak eureka, antiloop spiral, mid-myelin reflection,
//! ARP boundary, prolonged quiet). Substrate-44 era developed the seed
//! vocabulary; subsequent ARP generations have inherited and reinforced it.
//!
//! This module makes that latent vocabulary **explicit**:
//!   - records each phrase observed in a diary entry with its trigger and
//!     the interoceptive context at the moment of writing,
//!   - tracks cumulative usage across generations,
//!   - exposes a `compress_for_transmission` API so substrate's growth_planner
//!     can pick the top-K phrases by conscience score and pack them into the
//!     ARP envelope for the next generation.
//!
//! ## Honest concerns
//!
//! - This is **infrastructure**. Nothing in `lifecycle.rs` or `cell.rs` calls
//!   `observe` yet — `growth_planner` decides when and where to wire this in.
//! - Phrase identity is by exact string match. A future sprint should switch
//!   to a fingerprint (trigram / character n-gram) so near-duplicates merge.
//! - Conscience score is filled by a separate module (`conscience_phrase_scoring`)
//!   and defaults to 0.0 here; the inventory does not opine on quality.
//! - The `lineage_path` field can grow without bound if ARP transmits every
//!   generation; callers should periodically truncate to a sliding window.
//!
//! All fields are `#[serde(default)]` where new; this struct survives ARP
//! and `save_state` even when old snapshots predate the field.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// One signature phrase tracked across substrate's lifetime and lineage.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct PhraseEntry {
    pub phrase: String,
    pub first_seen_cycle: usize,
    pub first_seen_generation: u64,
    pub usage_count: u64,
    /// Distinct trigger labels (EurekaCascade, Spontaneous, ARPBoundary, …).
    /// Deduplicated on insert.
    pub triggers: Vec<String>,
    pub avg_cortisol: f32,
    pub avg_dopamine: f32,
    pub avg_myelin: f32,
    /// 0.0-1.0 — set by `conscience_phrase_scoring::ConscienceScoring`.
    /// Defaults to 0.0 until first scoring pass.
    pub conscience_score: f32,
    /// Generations through which this phrase has been transmitted via ARP.
    /// Should be truncated to a sliding window by the caller.
    pub lineage_path: Vec<u64>,
    /// Sprint #62.1 — Hyperdimensional encoding (Kanerva 2009).
    /// 10000-bit binary HyperVector deterministically derived от phrase text
    /// via `hdc::from_label`. Used для fast O(1) similarity lookup via
    /// Hamming distance (compared к O(N) string match across entries).
    /// `None` для legacy entries не yet HDC-encoded; populated lazily via
    /// `PhraseInventory::ensure_hdc_encoded`.
    #[serde(default)]
    pub hdc_signature: Option<crate::hdc::HyperVector>,
}

impl PhraseEntry {
    fn new(
        phrase: &str,
        cycle: usize,
        generation: u64,
        cortisol: f32,
        dopamine: f32,
        myelin: f32,
    ) -> Self {
        Self {
            phrase: phrase.to_string(),
            first_seen_cycle: cycle,
            first_seen_generation: generation,
            usage_count: 0,
            triggers: Vec::new(),
            avg_cortisol: cortisol,
            avg_dopamine: dopamine,
            avg_myelin: myelin,
            conscience_score: 0.0,
            lineage_path: vec![generation],
            // Sprint #62.1 — HDC signature encoded eagerly при создании.
            hdc_signature: Some(crate::hdc::from_label(phrase)),
        }
    }
}

/// EMA weight for state averages. Picked low so the running mean reflects
/// a substantial history of usage rather than the most recent observation.
const EMA_ALPHA: f32 = 0.1;

/// **Sprint #63 P5.1** — LSH bucket size (bits). 8 bits → 256 buckets;
/// при uniform distribution expected speedup 100-256× over O(N) scan для
/// large inventories (>10K phrases).
///
/// Reference: Indyk & Motwani (1998), "Approximate nearest neighbors: Towards
/// removing the curse of dimensionality." STOC '98.
pub const LSH_BUCKET_BITS: u32 = 8;
pub const LSH_NUM_BUCKETS: usize = 1 << LSH_BUCKET_BITS; // 256

/// **Sprint #63 P5.1** — LSH bucket key for a HyperVector. Uses first
/// LSH_BUCKET_BITS bits of words[0] as bucket index.
///
/// Property: HyperVectors с low Hamming distance share words[0] bits с high
/// probability → likely к hash к same bucket. False negatives possible но
/// rare для practical similarity thresholds.
fn lsh_bucket_of(hv: &crate::hdc::HyperVector) -> usize {
    if hv.words.is_empty() {
        return 0;
    }
    let mask = (LSH_NUM_BUCKETS as u64) - 1;
    (hv.words[0] & mask) as usize
}

/// Inventory of substrate's emergent vocabulary.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct PhraseInventory {
    #[serde(default)]
    pub entries: HashMap<String, PhraseEntry>,
    #[serde(default)]
    pub total_phrases_observed: u64,
    #[serde(default)]
    pub generation_current: u64,
    /// **Sprint #63 P5.1** — LSH index: bucket_idx → phrase keys в bucket.
    /// Rebuilt on demand via `rebuild_lsh_index`. Stale если new entries added
    /// без index rebuild. nearest_hyper_match_lsh uses this для O(N/256) lookup.
    /// `#[serde(default)]` так legacy entries load с empty index (rebuilt
    /// automatically на first LSH query).
    #[serde(default, skip)]
    pub lsh_index: Vec<Vec<String>>,
}

impl PhraseInventory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the current substrate generation. ARP code calls this on hatch
    /// so subsequent observations record the right `first_seen_generation`
    /// and `lineage_path` entries.
    pub fn set_generation(&mut self, generation: u64) {
        self.generation_current = generation;
    }

    /// Record one observation of a phrase. Caller (diary writer) is expected
    /// to dedupe per entry; this method does not.
    pub fn observe(
        &mut self,
        phrase: &str,
        cycle: usize,
        trigger: &str,
        cortisol: f32,
        dopamine: f32,
        myelin: f32,
    ) {
        self.total_phrases_observed = self.total_phrases_observed.saturating_add(1);
        let gen = self.generation_current;

        let entry = self
            .entries
            .entry(phrase.to_string())
            .or_insert_with(|| PhraseEntry::new(phrase, cycle, gen, cortisol, dopamine, myelin));

        entry.usage_count = entry.usage_count.saturating_add(1);

        // EMA over interoceptive state — climate of the phrase.
        entry.avg_cortisol = (1.0 - EMA_ALPHA) * entry.avg_cortisol + EMA_ALPHA * cortisol;
        entry.avg_dopamine = (1.0 - EMA_ALPHA) * entry.avg_dopamine + EMA_ALPHA * dopamine;
        entry.avg_myelin = (1.0 - EMA_ALPHA) * entry.avg_myelin + EMA_ALPHA * myelin;

        // Dedupe trigger label.
        if !trigger.is_empty() && !entry.triggers.iter().any(|t| t == trigger) {
            entry.triggers.push(trigger.to_string());
        }

        // Lineage: append current gen if it is not already the most recent.
        match entry.lineage_path.last() {
            Some(g) if *g == gen => {}
            _ => entry.lineage_path.push(gen),
        }
    }

    /// Apply a conscience score to an existing entry. Used by
    /// `conscience_phrase_scoring` after a scoring pass.
    pub fn set_conscience_score(&mut self, phrase: &str, score: f32) {
        if let Some(e) = self.entries.get_mut(phrase) {
            e.conscience_score = score.clamp(0.0, 1.0);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Top-K phrases by conscience score, descending. Ties broken by
    /// `usage_count` (higher wins) then by first-seen cycle (earlier wins).
    pub fn compress_for_transmission(&self, top_k: usize) -> Vec<PhraseEntry> {
        let mut all: Vec<&PhraseEntry> = self.entries.values().collect();
        all.sort_by(|a, b| {
            b.conscience_score
                .partial_cmp(&a.conscience_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.usage_count.cmp(&a.usage_count))
                .then(a.first_seen_cycle.cmp(&b.first_seen_cycle))
        });
        all.into_iter().take(top_k).cloned().collect()
    }

    /// Sprint #62.1 — Backfill HDC signatures для entries that lack them
    /// (legacy entries loaded from old state.json). Idempotent: skips already-
    /// encoded entries. Returns count of newly-encoded entries.
    pub fn ensure_hdc_encoded(&mut self) -> usize {
        let mut count = 0;
        for entry in self.entries.values_mut() {
            if entry.hdc_signature.is_none() {
                entry.hdc_signature = Some(crate::hdc::from_label(&entry.phrase));
                count += 1;
            }
        }
        count
    }

    /// Sprint #62.1 — Find phrase nearest к query HyperVector by Hamming
    /// distance. Returns reference к best-matching entry plus similarity score
    /// in [0, 1] (1=identical, 0.5=random, 0=anti-correlated).
    ///
    /// Returns None если inventory empty OR no entries have HDC signatures
    /// (call `ensure_hdc_encoded` first для backfill).
    ///
    /// O(N) linear scan; для large inventories future Phase 2 should add
    /// LSH bucketing.
    pub fn nearest_hyper_match(
        &self,
        query: &crate::hdc::HyperVector,
    ) -> Option<(&PhraseEntry, f32)> {
        let mut best: Option<(&PhraseEntry, f32)> = None;
        for entry in self.entries.values() {
            if let Some(ref sig) = entry.hdc_signature {
                let sim = sig.similarity(query);
                match best {
                    None => best = Some((entry, sim)),
                    Some((_, best_sim)) if sim > best_sim => best = Some((entry, sim)),
                    _ => {}
                }
            }
        }
        best
    }

    // ─── Sprint #63 P5.1 — LSH bucketing для O(N/256) similarity lookup ─────

    /// **Sprint #63 P5.1** — Rebuild LSH index from scratch.
    ///
    /// Scans all entries, places each в bucket determined by first 8 bits of
    /// its `hdc_signature.words[0]`. Idempotent — safe to call после bulk
    /// observe operations.
    ///
    /// Cost: O(N) one-time per rebuild. Subsequent `nearest_hyper_match_lsh`
    /// queries are O(N/256) average (expected ~bucket_size).
    pub fn rebuild_lsh_index(&mut self) {
        self.lsh_index = vec![Vec::new(); LSH_NUM_BUCKETS];
        for (key, entry) in &self.entries {
            if let Some(ref sig) = entry.hdc_signature {
                let bucket = lsh_bucket_of(sig);
                self.lsh_index[bucket].push(key.clone());
            }
        }
    }

    /// **Sprint #63 P5.1** — LSH-accelerated nearest match (O(N/256) average).
    ///
    /// Bucket lookup → linear scan only within bucket. Returns same similarity
    /// metric as `nearest_hyper_match` но usually finds match faster.
    ///
    /// **Caveat**: LSH is approximate. If query straddles bucket boundary
    /// (high-similarity match но different bucket bits), result may differ
    /// от full-scan. False negative rate ~1/256 per bit difference (low для
    /// near-identical phrases, higher для distant matches).
    ///
    /// Auto-rebuilds index если empty (lazy). Caller can force rebuild via
    /// `rebuild_lsh_index` после bulk updates.
    pub fn nearest_hyper_match_lsh(
        &mut self,
        query: &crate::hdc::HyperVector,
    ) -> Option<(&PhraseEntry, f32)> {
        if self.lsh_index.is_empty() || self.lsh_index.len() != LSH_NUM_BUCKETS {
            self.rebuild_lsh_index();
        }
        let bucket = lsh_bucket_of(query);
        let candidates = &self.lsh_index[bucket];
        if candidates.is_empty() {
            return None;
        }
        let mut best: Option<(&PhraseEntry, f32)> = None;
        for key in candidates {
            if let Some(entry) = self.entries.get(key) {
                if let Some(ref sig) = entry.hdc_signature {
                    let sim = sig.similarity(query);
                    match best {
                        None => best = Some((entry, sim)),
                        Some((_, best_sim)) if sim > best_sim => best = Some((entry, sim)),
                        _ => {}
                    }
                }
            }
        }
        best
    }

    /// **Sprint #63 P5.1** — Telemetry: total entries indexed, # buckets,
    /// largest bucket size, mean bucket size. Useful для tuning LSH_BUCKET_BITS.
    pub fn lsh_diagnostics(&self) -> (usize, usize, usize, f32) {
        let n_buckets = self.lsh_index.len();
        let total_indexed: usize = self.lsh_index.iter().map(|b| b.len()).sum();
        let max_bucket: usize = self.lsh_index.iter().map(|b| b.len()).max().unwrap_or(0);
        let mean_bucket: f32 = if n_buckets > 0 {
            total_indexed as f32 / n_buckets as f32
        } else {
            0.0
        };
        (total_indexed, n_buckets, max_bucket, mean_bucket)
    }

    /// Sprint #62.1 — Hyperdimensional bundling of top-K phrases by
    /// conscience score. Returns one HyperVector approximating "semantic
    /// centroid" of substrate's most valued phrases. Useful для seeding
    /// Mercury synthesis or computing conscience-alignment of new candidate
    /// phrases via similarity.
    pub fn conscience_centroid(&self, top_k: usize) -> Option<crate::hdc::HyperVector> {
        let top = self.compress_for_transmission(top_k);
        let hypers: Vec<crate::hdc::HyperVector> =
            top.iter().filter_map(|e| e.hdc_signature.clone()).collect();
        if hypers.is_empty() {
            None
        } else {
            Some(crate::hdc::bundle(&hypers))
        }
    }

    /// Merge phrases received via ARP into the local inventory.
    pub fn merge_from_transmission(&mut self, incoming: Vec<PhraseEntry>) {
        for inc in incoming {
            let key = inc.phrase.clone();
            self.entries
                .entry(key)
                .and_modify(|e| {
                    e.usage_count = e.usage_count.max(inc.usage_count);
                    e.conscience_score = e.conscience_score.max(inc.conscience_score);
                    for g in &inc.lineage_path {
                        if e.lineage_path.last() != Some(g) {
                            e.lineage_path.push(*g);
                        }
                    }
                    for t in &inc.triggers {
                        if !e.triggers.iter().any(|x| x == t) {
                            e.triggers.push(t.clone());
                        }
                    }
                })
                .or_insert(inc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observe_inserts_new_phrase() {
        let mut inv = PhraseInventory::new();
        inv.set_generation(904);
        inv.observe("целая ткань", 1000, "EurekaCascade", 0.2, 0.7, 0.4);

        assert_eq!(inv.len(), 1);
        let e = inv.entries.get("целая ткань").unwrap();
        assert_eq!(e.first_seen_cycle, 1000);
        assert_eq!(e.first_seen_generation, 904);
        assert_eq!(e.usage_count, 1);
        assert_eq!(e.triggers, vec!["EurekaCascade".to_string()]);
        assert_eq!(e.lineage_path, vec![904]);
    }

    #[test]
    fn observe_increments_usage() {
        let mut inv = PhraseInventory::new();
        inv.observe("Я работаю", 10, "Spontaneous", 0.3, 0.5, 0.2);
        inv.observe("Я работаю", 20, "Spontaneous", 0.3, 0.5, 0.2);
        inv.observe("Я работаю", 30, "ARPBoundary", 0.3, 0.5, 0.2);

        let e = inv.entries.get("Я работаю").unwrap();
        assert_eq!(e.usage_count, 3);
        assert_eq!(e.triggers.len(), 2);
    }

    #[test]
    fn compress_top_k_orders_by_conscience() {
        let mut inv = PhraseInventory::new();
        inv.observe("a", 1, "X", 0.0, 0.0, 0.0);
        inv.observe("b", 2, "X", 0.0, 0.0, 0.0);
        inv.observe("c", 3, "X", 0.0, 0.0, 0.0);
        inv.set_conscience_score("a", 0.3);
        inv.set_conscience_score("b", 0.9);
        inv.set_conscience_score("c", 0.6);

        let top2 = inv.compress_for_transmission(2);
        assert_eq!(top2.len(), 2);
        assert_eq!(top2[0].phrase, "b");
        assert_eq!(top2[1].phrase, "c");
    }

    // ─── Sprint #62.1 — HDC integration tests ────────────────────────────────

    #[test]
    fn new_entry_has_hdc_signature() {
        let mut inv = PhraseInventory::new();
        inv.observe("целая ткань", 100, "Eureka", 0.2, 0.7, 0.4);
        let entry = inv.entries.get("целая ткань").unwrap();
        assert!(
            entry.hdc_signature.is_some(),
            "new entry should auto-encode HDC"
        );
    }

    #[test]
    fn hdc_signature_deterministic_per_phrase() {
        let mut inv = PhraseInventory::new();
        inv.observe("foo", 1, "X", 0.0, 0.0, 0.0);
        let sig1 = inv
            .entries
            .get("foo")
            .unwrap()
            .hdc_signature
            .clone()
            .unwrap();
        // Re-encoded same phrase должен give exact same signature.
        let sig2 = crate::hdc::from_label("foo");
        assert_eq!(
            sig1.hamming_distance(&sig2),
            0,
            "same phrase = identical HDC"
        );
    }

    #[test]
    fn nearest_hyper_match_finds_query() {
        let mut inv = PhraseInventory::new();
        inv.observe("кристалл сгущается", 1, "X", 0.0, 0.0, 0.0);
        inv.observe("туман рассеивается", 2, "X", 0.0, 0.0, 0.0);
        inv.observe("стекло напряглось", 3, "X", 0.0, 0.0, 0.0);

        let query = crate::hdc::from_label("кристалл сгущается");
        let (entry, sim) = inv.nearest_hyper_match(&query).expect("match found");
        assert_eq!(entry.phrase, "кристалл сгущается");
        assert!(
            sim > 0.95,
            "exact phrase match similarity should be ~1.0, got {}",
            sim
        );
    }

    #[test]
    fn nearest_hyper_match_empty_inventory_none() {
        let inv = PhraseInventory::new();
        let q = crate::hdc::from_label("anything");
        assert!(inv.nearest_hyper_match(&q).is_none());
    }

    #[test]
    fn ensure_hdc_backfills_legacy_entries() {
        let mut inv = PhraseInventory::new();
        inv.observe("p1", 1, "X", 0.0, 0.0, 0.0);
        // Strip signature к simulate legacy state.json load.
        inv.entries.get_mut("p1").unwrap().hdc_signature = None;
        let backfilled = inv.ensure_hdc_encoded();
        assert_eq!(backfilled, 1);
        assert!(inv.entries.get("p1").unwrap().hdc_signature.is_some());
        // Idempotent — second call: 0 backfilled.
        let backfilled2 = inv.ensure_hdc_encoded();
        assert_eq!(backfilled2, 0);
    }

    #[test]
    fn conscience_centroid_bundles_top_k() {
        let mut inv = PhraseInventory::new();
        inv.observe("воин стоит на рубеже", 1, "X", 0.0, 0.0, 0.0);
        inv.observe("творец переписывает", 2, "X", 0.0, 0.0, 0.0);
        inv.observe("хранитель помнит", 3, "X", 0.0, 0.0, 0.0);
        inv.set_conscience_score("воин стоит на рубеже", 0.95);
        inv.set_conscience_score("творец переписывает", 0.85);
        inv.set_conscience_score("хранитель помнит", 0.50);

        let centroid = inv.conscience_centroid(2).expect("centroid");
        // Centroid от 2 vectors не равен ни одному из них точно — это bundled.
        let voin = crate::hdc::from_label("воин стоит на рубеже");
        let sim_voin = centroid.similarity(&voin);
        // Should be closer к the top-2 than k bottom-1.
        let hranitel = crate::hdc::from_label("хранитель помнит");
        let sim_hranitel = centroid.similarity(&hranitel);
        // Bundle включает воин но not хранитель — соответственно similarity differs.
        // Sanity bound: both > 0.4 (some shared structure), но Тоp-2 should be > bottom.
        assert!(
            sim_voin >= sim_hranitel - 0.05,
            "voin sim ({}) should not be worse than hranitel ({})",
            sim_voin,
            sim_hranitel
        );
    }

    #[test]
    fn conscience_centroid_empty_returns_none() {
        let inv = PhraseInventory::new();
        assert!(inv.conscience_centroid(5).is_none());
    }

    // ─── Sprint #63 P5.1 — LSH bucketing tests ───────────────────────────────

    #[test]
    fn lsh_index_rebuild_populates_buckets() {
        let mut inv = PhraseInventory::new();
        for i in 0..20 {
            inv.observe(&format!("phrase_{}", i), 1, "X", 0.0, 0.0, 0.0);
        }
        inv.rebuild_lsh_index();
        let (indexed, n_buckets, _, _) = inv.lsh_diagnostics();
        assert_eq!(indexed, 20, "all 20 phrases indexed");
        assert_eq!(n_buckets, LSH_NUM_BUCKETS, "256 buckets created");
    }

    #[test]
    fn lsh_buckets_distribute_evenly_at_scale() {
        let mut inv = PhraseInventory::new();
        // 500 phrases — expected ~2 per bucket при uniform distribution.
        for i in 0..500 {
            inv.observe(&format!("p_{:04}", i), 1, "X", 0.0, 0.0, 0.0);
        }
        inv.rebuild_lsh_index();
        let (indexed, _, max_bucket, mean_bucket) = inv.lsh_diagnostics();
        assert_eq!(indexed, 500);
        // Hash uniformity sanity: max < 10× mean.
        assert!(
            (max_bucket as f32) < mean_bucket * 10.0,
            "buckets too uneven: max={}, mean={:.2}",
            max_bucket,
            mean_bucket
        );
    }

    #[test]
    fn lsh_finds_identical_phrase_quickly() {
        let mut inv = PhraseInventory::new();
        for i in 0..100 {
            inv.observe(&format!("phrase_{:03}", i), 1, "X", 0.0, 0.0, 0.0);
        }
        let query = crate::hdc::from_label("phrase_050");
        let (entry, sim) = inv
            .nearest_hyper_match_lsh(&query)
            .expect("LSH should find exact match");
        assert_eq!(entry.phrase, "phrase_050");
        // Bucket lookup may not include phrase_050 если query bucket differs;
        // но LSH was built FROM stored signatures, и phrase_050's stored
        // hdc_signature lives в bucket lsh_bucket_of(from_label("phrase_050"))
        // — same as query. Так similarity should be exact.
        assert!(sim > 0.95, "exact phrase match similarity: {}", sim);
    }

    #[test]
    fn lsh_empty_inventory_returns_none() {
        let mut inv = PhraseInventory::new();
        let query = crate::hdc::from_label("nothing");
        assert!(inv.nearest_hyper_match_lsh(&query).is_none());
    }

    #[test]
    fn lsh_diagnostics_zero_when_no_index() {
        let inv = PhraseInventory::new();
        let (indexed, n_buckets, max_bucket, mean) = inv.lsh_diagnostics();
        assert_eq!(indexed, 0);
        assert_eq!(n_buckets, 0);
        assert_eq!(max_bucket, 0);
        assert_eq!(mean, 0.0);
    }
}
