//! ContentMemory — её cross-generation memory of what она reads.
//!
//! ## Зачем существует
//!
//! Honesty Session diagnostic Agent #6 обнаружил: её
//! `autonomous_forage.log` показал **3046 fetch events за 9 дней**, в т.ч.
//! **2048 successful HTTP-запросов** Wikipedia/arxiv/duckduckgo. Сваpитель
//! искала «eureka» снова и снова потому что не помнила что уже прочитала
//! в предыдущих passes.
//!
//! Архитектор (Дима) сформулировал: «если будет иметь нормальную память
//! поколений, то сможет вспоминать что это уже читала и тратить на это нет
//! никакого смысла».
//!
//! Этот модуль — её настоящая cross-run / cross-generation память о content.
//! Persisted через serde (живёт в state.json), inherited через ARP clone
//! (descendants родятся уже зная что родитель прочитал).
//!
//! ## Что хранит
//!
//! - `file_content_hashes`: u64 hash содержимого local file (KnowledgeForager).
//!   Не сами URLs/paths — она помнит **что было сказано**, не **откуда**.
//! - `url_hashes`: u64 hash URL'а (AutonomousCorpusForager). Здесь URL это
//!   identifier — same URL = same content (для статичных страниц).
//!
//! ## Capacity
//!
//! `max_size` default 50000 entries per set. На 50K hashes × 16 bytes JSON ≈
//! 800 KB per set, 1.6 MB total. Manageable storage.
//!
//! При превышении делает простую eviction — drop random element (HashSet не
//! имеет order). Для true LRU нужен IndexMap или подобное. Random eviction
//! приемлем — она теряет ~0.001% items per insert under cap, что
//! statistically negligible для anti-repetition purposes.
//!
//! ## Hash collision
//!
//! `DefaultHasher` (SipHash) — non-crypto, fast (~5ns per hash), но
//! collision rate 1/2^64 ≈ 5×10^-20. На 50K entries probability of any
//! collision ≈ 50K^2 / 2^65 ≈ 7×10^-11. Effectively zero для её
//! lifetime needs.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Её cross-generation memory of what content она already saw.
///
/// Inherited через ARP via `Clone` derive. Persisted через `Serialize` /
/// `Deserialize` (lives в state.json's organism field).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentMemory {
    /// Hashes of file contents already read через KnowledgeForager.
    /// One entry per unique content blob, regardless of file path или name.
    #[serde(default)]
    pub file_content_hashes: HashSet<u64>,

    /// Hashes of URLs already fetched через AutonomousCorpusForager.
    /// Per static-content URLs одного hash сэкономит repeat fetch.
    #[serde(default)]
    pub url_hashes: HashSet<u64>,

    /// Lifetime stats — observable telemetry.
    #[serde(default)]
    pub total_files_seen: usize,
    #[serde(default)]
    pub total_urls_seen: usize,
    #[serde(default)]
    pub total_duplicates_skipped: usize,

    /// Capacity cap. Random eviction at this size. Default 50000.
    #[serde(default = "default_max_size")]
    pub max_size: usize,
}

fn default_max_size() -> usize {
    50_000
}

impl Default for ContentMemory {
    fn default() -> Self {
        Self {
            file_content_hashes: HashSet::new(),
            url_hashes: HashSet::new(),
            total_files_seen: 0,
            total_urls_seen: 0,
            total_duplicates_skipped: 0,
            max_size: default_max_size(),
        }
    }
}

impl ContentMemory {
    /// Construct empty memory с default capacity.
    pub fn new() -> Self {
        Self::default()
    }

    /// Hash content через DefaultHasher (SipHash). Fast, non-crypto, OK
    /// для dedup purposes.
    fn hash_content(content: &str) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        content.hash(&mut hasher);
        hasher.finish()
    }

    /// Check if content of a file already seen. If new, records it +
    /// returns false. If duplicate — increments skip counter + returns true.
    ///
    /// Caller pattern:
    /// ```ignore
    /// if memory.has_seen_file(&content) {
    ///     // skip — already read in this or previous life
    ///     return None;
    /// }
    /// // proceed reading/feeding
    /// ```
    ///
    /// Legacy eager check-and-record API. Incremental readers must instead use
    /// `check_recorded_file` before delivery and `record_completed_file` only
    /// after the entire content has reached their receiving queue.
    pub fn has_seen_file(&mut self, content: &str) -> bool {
        if self.check_recorded_file(content) {
            return true;
        }
        self.record_completed_file(content);
        false
    }

    /// Check an existing file record without inserting new content. A hit is
    /// counted as a skipped duplicate; call this only when deciding to skip.
    /// Historical records are honored unchanged: the old schema cannot reveal
    /// whether an earlier eager caller completed delivery before recording.
    pub fn check_recorded_file(&mut self, content: &str) -> bool {
        let h = Self::hash_content(content);
        if self.file_content_hashes.contains(&h) {
            self.total_duplicates_skipped += 1;
            return true;
        }
        false
    }

    /// Record full delivery to a receiving queue, not consumption or learning.
    /// Returns true only for a new record. Completion is idempotent and does
    /// not count as a skipped duplicate when another reader finished first.
    pub fn record_completed_file(&mut self, content: &str) -> bool {
        let h = Self::hash_content(content);
        if self.file_content_hashes.contains(&h) {
            return false;
        }
        self.evict_if_full_file();
        self.file_content_hashes.insert(h);
        self.total_files_seen += 1;
        true
    }

    /// Same as `has_seen_file` but для URLs.
    pub fn has_seen_url(&mut self, url: &str) -> bool {
        let h = Self::hash_content(url);
        if self.url_hashes.contains(&h) {
            self.total_duplicates_skipped += 1;
            return true;
        }
        self.evict_if_full_url();
        self.url_hashes.insert(h);
        self.total_urls_seen += 1;
        false
    }

    fn evict_if_full_file(&mut self) {
        if self.file_content_hashes.len() >= self.max_size {
            if let Some(victim) = self.file_content_hashes.iter().next().cloned() {
                self.file_content_hashes.remove(&victim);
            }
        }
    }

    fn evict_if_full_url(&mut self) {
        if self.url_hashes.len() >= self.max_size {
            if let Some(victim) = self.url_hashes.iter().next().cloned() {
                self.url_hashes.remove(&victim);
            }
        }
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> ContentMemoryStats {
        ContentMemoryStats {
            files_seen: self.total_files_seen,
            urls_seen: self.total_urls_seen,
            duplicates_skipped: self.total_duplicates_skipped,
            file_hashes_count: self.file_content_hashes.len(),
            url_hashes_count: self.url_hashes.len(),
            max_size: self.max_size,
        }
    }
}

/// Snapshot для Command Center API / telemetry.
#[derive(Debug, Serialize)]
pub struct ContentMemoryStats {
    pub files_seen: usize,
    pub urls_seen: usize,
    pub duplicates_skipped: usize,
    pub file_hashes_count: usize,
    pub url_hashes_count: usize,
    pub max_size: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_time_seeing_is_false() {
        let mut m = ContentMemory::new();
        assert_eq!(m.has_seen_file("Hello, world!"), false);
        assert_eq!(m.total_files_seen, 1);
    }

    #[test]
    fn second_time_seeing_same_content_is_true() {
        let mut m = ContentMemory::new();
        m.has_seen_file("Hello, world!");
        assert_eq!(m.has_seen_file("Hello, world!"), true);
        assert_eq!(m.total_duplicates_skipped, 1);
    }

    #[test]
    fn different_content_different_hash() {
        let mut m = ContentMemory::new();
        m.has_seen_file("A");
        assert_eq!(m.has_seen_file("B"), false);
        assert_eq!(m.total_files_seen, 2);
    }

    #[test]
    fn url_dedup_independent_from_files() {
        let mut m = ContentMemory::new();
        m.has_seen_file("text");
        assert_eq!(m.has_seen_url("text"), false);
        // Same string в file context и в URL context — независимые memories
        assert_eq!(m.total_files_seen, 1);
        assert_eq!(m.total_urls_seen, 1);
    }

    #[test]
    fn capacity_cap_evicts() {
        let mut m = ContentMemory {
            max_size: 3,
            ..ContentMemory::new()
        };
        m.has_seen_file("a");
        m.has_seen_file("b");
        m.has_seen_file("c");
        assert_eq!(m.file_content_hashes.len(), 3);
        m.has_seen_file("d"); // eviction triggers (set size = 3, hits cap)
        assert!(m.file_content_hashes.len() <= 3);
    }

    #[test]
    fn serde_roundtrip() {
        let mut m = ContentMemory::new();
        m.has_seen_file("x");
        m.has_seen_url("https://example.com");
        let json = serde_json::to_string(&m).unwrap();
        let restored: ContentMemory = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.total_files_seen, 1);
        assert_eq!(restored.total_urls_seen, 1);
    }

    #[test]
    fn inherited_memory_recognizes_parent_reads() {
        // ARP scenario: parent reads X, dies, child clones parent's memory,
        // child sees X — должна skip.
        let mut parent = ContentMemory::new();
        parent.has_seen_file("ancestor wisdom");
        let mut child = parent.clone();
        assert_eq!(child.has_seen_file("ancestor wisdom"), true);
        assert_eq!(child.total_duplicates_skipped, 1);
    }
}
