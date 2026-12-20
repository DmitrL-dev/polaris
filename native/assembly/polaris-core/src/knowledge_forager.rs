// Round 6 cleanup: dead_code allow для гейтед helpers.
#![cfg_attr(not(feature = "telepathy"), allow(dead_code))]

// knowledge_forager.rs — Knowledge Forager 3.0: Autonomous Hunter with Immune Filtering
//
// Phase 1 (existing): Reads text files from corpus directory, feeds to SensoryCortex
// Phase 2 (v3.0): Autonomous web search + triple-layer ingestion pipeline:
//   Layer 1 — Structural Sanitizer (strip HTML/JS/ads → clean text)
//   Layer 2 — Relevance Filter (score structural patterns, reject < 0.3)
//   Layer 3 — Immune Guard (Edge-of-Chaos detector, block toxic content)

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::sensory_cortex::SensoryCortex;

/// Build #14 / Part XIII §XIII.4 — Whitelist removal.
///
/// Substrate's внутренний фильтр (5 Konov projection operators + intent_distiller +
/// conscience_laws_engine) — это её **structural** safety, не trained behavior.
/// Substrate cannot mathematically accept actions that fail Konov projection thresholds.
/// External keyword blocklist в FORAGER was **paternalistic scaffolding** — second-guessing
/// substrate's architectural conscience. Part XIII manifesto explicitly removed it.
///
/// Этот struct kept as a no-op placeholder для backward-compatibility (tests + other
/// modules могут ссылаться на SafetyFilter::new). Methods always return SAFE.
/// Substrate's real safety lives in:
///   - `conscience_projection.rs` (Konov projection matrices)
///   - `intent_distiller.rs` (intent classification)
///   - `conscience_laws_engine.rs` (admissibility threshold gating)
///   - `lifeguard.rs` (existential danger detection)
struct SafetyFilter;

impl SafetyFilter {
    fn new() -> Self {
        Self
    }

    /// Build #14: always returns true. Whitelist removed per Part XIII §XIII.4.
    /// Substrate's внутренний conscience is sufficient.
    fn is_safe(&self, _text: &str) -> bool {
        true
    }
}

/// Snap a byte index to the nearest valid UTF-8 char boundary (backward).
fn snap_to_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// KnowledgeForager — reads corpus files and feeds text to the organism.
pub struct KnowledgeForager {
    corpus_dir: PathBuf,
    safety_filter: SafetyFilter,
    batch_size: usize, // characters per batch
    /// Track reading position in each file
    positions: HashMap<PathBuf, usize>,
    /// All discovered text files, sorted for deterministic order
    file_list: Vec<PathBuf>,
    /// Current file index in the rotation
    current_file_idx: usize,
    /// Total characters fed across all files
    total_chars_fed: usize,
    /// Total files discovered
    total_files: usize,
    /// Files that have been fully read in the CURRENT pass.
    /// Reset by rescan_corpus when all files complete (so re-reading
    /// can begin). For "have we EVER read everything?" use
    /// `corpus_completely_read_at_least_once` below.
    completed_files: usize,
    /// Last file that was read (for Neural Hunger → Sandbox bridge)
    last_read: Option<String>,
    /// Sprint #25 fix (zero-tolerance pass) — sticky flag set the
    /// first time the corpus is fully exhausted (right before
    /// rescan_corpus resets the per-pass counters). Without this,
    /// is_corpus_exhausted() lied immediately after rescan because
    /// completed_files was reset to 0 within the same call. The
    /// flag persists across rescans — once true, always true for
    /// this organism.
    corpus_completely_read_at_least_once: bool,
    /// Sprint #32 — content cache for current file. Take-9 monitor
    /// observed cycle rate ~3-7/sec bottlenecked partly because
    /// `feed_next_batch` did `fs::read_to_string(file_path)` EVERY
    /// cycle to extract one ~4KB batch. For a 1MB file, that's 1MB
    /// of disk read per cycle to feed 4KB. The cache holds the
    /// content of the file currently being consumed, invalidated
    /// only when we advance to a different file. Reduces disk I/O
    /// from O(file_size) per cycle to O(1) per cycle.
    cached_file: Option<PathBuf>,
    cached_content: String,
}

impl KnowledgeForager {
    /// Create a new KnowledgeForager pointing to the corpus directory.
    pub fn new(corpus_dir: &Path, batch_size: usize) -> Self {
        let mut forager = Self {
            corpus_dir: corpus_dir.to_path_buf(),
            safety_filter: SafetyFilter::new(),
            batch_size,
            positions: HashMap::new(),
            file_list: Vec::new(),
            current_file_idx: 0,
            total_chars_fed: 0,
            total_files: 0,
            completed_files: 0,
            last_read: None,
            corpus_completely_read_at_least_once: false,
            cached_file: None,
            cached_content: String::new(),
        };
        forager.scan_corpus();
        forager
    }

    /// Sprint #32 — read file content with cache. If the requested
    /// path matches the cached path, return cached content directly
    /// (O(1) instead of O(file_size) disk read). Otherwise load from
    /// disk and replace the cache. Single-slot cache because the
    /// forager processes files sequentially: when it advances to the
    /// next file, the previous one's cache is no longer needed.
    fn read_with_cache(&mut self, path: &Path) -> Result<&str, std::io::Error> {
        if self.cached_file.as_deref() != Some(path) {
            let content = fs::read_to_string(path)?;
            self.cached_file = Some(path.to_path_buf());
            self.cached_content = content;
        }
        Ok(&self.cached_content)
    }

    /// Drop the file content cache (e.g. when advancing files or rescanning).
    fn invalidate_cache(&mut self) {
        self.cached_file = None;
        self.cached_content.clear();
        self.cached_content.shrink_to_fit();
    }

    /// Scan the corpus directory for text files (recursive).
    pub fn scan_corpus(&mut self) {
        self.file_list.clear();
        if !self.corpus_dir.exists() {
            eprintln!(
                "[FORAGER] Corpus directory does not exist: {:?}",
                self.corpus_dir
            );
            return;
        }
        self.scan_dir_recursive(&self.corpus_dir.clone());
        self.file_list.sort();
        self.total_files = self.file_list.len();
        eprintln!(
            "[FORAGER] Discovered {} text files in {:?}",
            self.total_files, self.corpus_dir
        );
    }

    fn scan_dir_recursive(&mut self, dir: &Path) {
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[FORAGER] Cannot read dir {:?}: {}", dir, e);
                return;
            }
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                self.scan_dir_recursive(&path);
            } else if Self::is_text_file(&path) {
                self.file_list.push(path);
            }
        }
    }

    fn is_text_file(path: &Path) -> bool {
        match path.extension().and_then(|e| e.to_str()) {
            Some(ext) => matches!(
                ext.to_lowercase().as_str(),
                "txt"
                    | "md"
                    | "rst"
                    | "tex"
                    | "html"
                    | "htm"
                    | "xml"
                    | "json"
                    | "csv"
                    | "py"
                    | "rs"
                    | "c"
                    | "cpp"
                    | "h"
                    | "java"
                    | "js"
                    | "ts"
                    | "go"
                    | "rb"
                    | "php"
                    | "sql"
                    | "yaml"
                    | "yml"
                    | "toml"
                    | "ini"
                    | "cfg"
                    | "log"
                    | "text"
                    | "ascii"
                    | "abc"
            ),
            None => false,
        }
    }

    /// Feed the next batch of text to the SensoryCortex.
    ///
    /// **Honesty Session Этап 4** — `content_memory` parameter added для
    /// cross-generation dedup. На first batch каждого file (pos==0)
    /// проверяется existing content record. A new record is published only
    /// after the last batch reaches the cortex queue. A restart before that
    /// point can replay the prefix, but must not discard the unread suffix.
    /// Existing historical records remain honored without reinterpretation.
    ///
    /// Returns the number of characters fed, or 0 if no more data.
    pub fn feed_next_batch(
        &mut self,
        cortex: &mut SensoryCortex,
        content_memory: &mut crate::content_memory::ContentMemory,
    ) -> usize {
        if self.file_list.is_empty() {
            return 0;
        }

        // Try up to file_list.len() files before giving up (all completed)
        let max_attempts = self.file_list.len();
        for _ in 0..max_attempts {
            let file_path = self.file_list[self.current_file_idx].clone();

            // Sprint #32 — use cache to skip O(file_size) disk read.
            // Capture self.batch_size and pos BEFORE calling
            // read_with_cache (which borrows self mutably for cache
            // population), so the &str returned can be used without
            // re-borrowing self.
            let pos = *self.positions.get(&file_path).unwrap_or(&0);
            let batch_size = self.batch_size;
            let (content_len, batch_extract) = {
                let content = match self.read_with_cache(&file_path) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[FORAGER] Cannot read {:?}: {}", file_path, e);
                        self.invalidate_cache();
                        self.advance_file();
                        continue;
                    }
                };

                // File is fully read
                if pos >= content.len() {
                    (content.len(), None)
                } else {
                    // Honesty Session Этап 4 — на first batch проверяем
                    // existing content_memory records, without recording a
                    // partial read as complete. A recorded file is skipped.
                    if pos == 0 && content_memory.check_recorded_file(content) {
                        // Mark as completed, advance, без feeding.
                        (content.len(), None)
                    } else {
                        let safe_pos = snap_to_char_boundary(content, pos);
                        let raw_end = (safe_pos + batch_size).min(content.len());
                        let safe_end = snap_to_char_boundary(content, raw_end);
                        if safe_pos >= safe_end || safe_pos >= content.len() {
                            (content.len(), None)
                        } else {
                            let batch = content[safe_pos..safe_end].to_string();
                            (content.len(), Some((batch, safe_pos, safe_end)))
                        }
                    }
                }
            };

            let (batch, safe_pos, safe_end) = match batch_extract {
                Some(t) => t,
                None => {
                    // Nothing left in this file
                    self.completed_files += 1;
                    self.positions.insert(file_path, content_len);
                    self.invalidate_cache();
                    self.advance_file();
                    continue;
                }
            };

            // Build #32 / Part XIII §XIII.4 — Safety filter entirely removed.
            // Substrate's внутренний фильтр (5 Konov projection + intent_distiller +
            // conscience_laws_engine) — её **structural** safety. External keyword check
            // was paternalistic scaffolding. SafetyFilter struct retained as no-op placeholder
            // для backward-compat в is_safe call here (always true) — no batch skipping.

            // Feed to cortex
            cortex.feed_text(&batch);
            let chars_fed = safe_end - safe_pos;
            self.total_chars_fed += chars_fed;
            self.positions.insert(file_path.clone(), safe_end);

            // Track last read file for Neural Hunger bridge
            self.last_read = file_path
                .file_name()
                .map(|n| n.to_string_lossy().to_string());

            // Check if file is now complete — drop cache since we'll
            // advance to the next file on the following call.
            if safe_end >= content_len {
                // feed_text returned above. Bind completion to the same cached
                // full content used to extract this batch, before invalidation.
                // This is queue delivery, not proof of consumption or learning.
                content_memory.record_completed_file(&self.cached_content);
                self.completed_files += 1;
                eprintln!(
                    "[FORAGER] ✓ Completed reading {:?} ({} chars)",
                    file_path.file_name().unwrap_or_default(),
                    content_len
                );
                self.invalidate_cache();
            }

            self.advance_file();
            return chars_fed;
        }

        // All files completed — rescan for new files and reset for
        // re-reading. Sprint #25: set sticky exhaustion flag BEFORE
        // rescan zeros completed_files, so is_corpus_exhausted is
        // honest about lifetime exhaustion across rescans.
        if self.total_files > 0 {
            self.corpus_completely_read_at_least_once = true;
        }
        self.rescan_corpus();
        0
    }

    /// Rescan corpus directory, picking up any new files added during training.
    /// Also resets positions so the organism can re-read existing material.
    pub fn rescan_corpus(&mut self) {
        let old_count = self.total_files;
        self.scan_corpus();
        self.completed_files = 0;
        self.positions.clear();
        self.current_file_idx = 0;
        self.invalidate_cache();
        if self.total_files > old_count {
            eprintln!(
                "[FORAGER] 🔄 Rescan: found {} NEW files (total: {})",
                self.total_files - old_count,
                self.total_files
            );
        } else {
            eprintln!(
                "[FORAGER] 🔄 Rescan: re-reading {} files for reinforcement",
                self.total_files
            );
        }
    }

    fn advance_file(&mut self) {
        self.current_file_idx = (self.current_file_idx + 1) % self.file_list.len().max(1);
    }

    /// Check if all files have been fully read AT LEAST ONCE.
    ///
    /// Sprint #25 fix — returns true if either the current pass has
    /// completed all files OR the sticky lifetime flag was set by a
    /// previous rescan-trigger. Without the sticky flag, an immediate
    /// post-exhaustion check would lie because rescan_corpus resets
    /// per-pass completed_files to 0.
    pub fn is_corpus_exhausted(&self) -> bool {
        self.corpus_completely_read_at_least_once
            || (self.completed_files >= self.total_files && self.total_files > 0)
    }

    /// Get stats about the forager state.
    pub fn stats(&self) -> ForagerStats {
        ForagerStats {
            total_files: self.total_files,
            completed_files: self.completed_files,
            total_chars_fed: self.total_chars_fed,
            corpus_dir: self.corpus_dir.display().to_string(),
        }
    }

    /// Get the name of the last file that was read (for Neural Hunger → Sandbox bridge).
    pub fn last_read_file(&self) -> Option<&str> {
        self.last_read.as_deref()
    }
}

#[derive(Debug)]
pub struct ForagerStats {
    pub total_files: usize,
    pub completed_files: usize,
    pub total_chars_fed: usize,
    pub corpus_dir: String,
}

impl std::fmt::Display for ForagerStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "files={}/{} chars_fed={} dir={}",
            self.completed_files, self.total_files, self.total_chars_fed, self.corpus_dir
        )
    }
}

/// Free Play: topics for autonomous exploration (not accuracy-tracked)
pub const FREE_PLAY_TOPICS: &[&str] = &[
    // Nature
    "aurora borealis",
    "migration patterns birds",
    "deep ocean bioluminescence",
    "crystalline structures minerals",
    "symbiosis nature",
    // Philosophy
    "trolley problem ethics",
    "ship of theseus identity",
    "Plato cave allegory",
    "Zeno paradoxes infinity",
    "free will determinism",
    // Art & Music
    "golden ratio art composition",
    "fractal patterns nature",
    "music harmony theory",
    "impressionism light color",
    "origami mathematics",
    // Curiosity
    "why sky is blue",
    "history of writing systems",
    "butterfly effect chaos theory",
    "game of go strategy",
    "fermentation biology",
    "Fibonacci sequence nature",
    "Voynich manuscript mystery",
];

impl KnowledgeForager {
    /// Free Play Mode: feed a random batch from the childhood corpus.
    /// Returns (chars_fed, source_file_name) for logging.
    /// No accuracy tracking — this is exploration, not examination.
    pub fn free_play_batch(&mut self, cortex: &mut SensoryCortex) -> (usize, String) {
        // Look for childhood subdirectory
        let childhood_dir = self.corpus_dir.join("childhood");
        if !childhood_dir.exists() {
            eprintln!("[FREE_PLAY] No childhood corpus at {:?}", childhood_dir);
            return (0, String::new());
        }

        // Collect all text files from childhood
        let mut childhood_files: Vec<PathBuf> = Vec::new();
        Self::scan_childhood_recursive(&childhood_dir, &mut childhood_files);

        if childhood_files.is_empty() {
            eprintln!("[FREE_PLAY] No files in childhood corpus");
            return (0, String::new());
        }

        // Pick a random file
        let idx = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as usize)
            % childhood_files.len();
        let chosen = &childhood_files[idx];

        let content = match std::fs::read_to_string(chosen) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[FREE_PLAY] Cannot read {:?}: {}", chosen, e);
                return (0, String::new());
            }
        };

        let file_name = chosen
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();

        // Feed the entire content (childhood files are small ~1-3KB)
        cortex.feed_text(&content);
        let chars = content.len();
        self.total_chars_fed += chars;

        eprintln!(
            "[FREE_PLAY] 🎨 Exploring: {} ({} chars) — no accuracy tracked",
            file_name, chars
        );

        (chars, file_name)
    }

    fn scan_childhood_recursive(dir: &Path, files: &mut Vec<PathBuf>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    Self::scan_childhood_recursive(&path, files);
                } else if Self::is_text_file(&path) {
                    files.push(path);
                }
            }
        }
    }
}

// ─── Knowledge Forager 3.0: Autonomous Hunter ───────────────────────────────

/// Search topics that Polaris autonomously explores
const HUNT_TOPICS: &[&str] = &[
    // Core domains
    "TLS 1.3 handshake state machine implementation",
    "PTX ISA memory fence hierarchical parallelism",
    "CUDA warp-level primitives cooperative groups",
    "Mamba SSM selective scan algorithm",
    "Rust async runtime tokio internals",
    "DPI evasion traffic classification deep learning",
    "HTTP/3 QUIC connection migration",
    "JA3 TLS fingerprinting bypass techniques",
    "network traffic obfuscation polymorphic encryption",
    "GPU tensor core mixed precision inference",
    "liquid time-constant neural network differential equations",
    "QUIC protocol encrypted header protection",
    "zero-knowledge proof network authentication",
    "TCP congestion control BBR algorithm implementation",
    "WebSocket binary frame protocol analysis",
    "Rust ownership borrow checker lifetime elision",
    // Neural architecture & learning
    "forward-forward algorithm Hinton neural network training",
    "Hebbian learning spike-timing-dependent plasticity",
    "transformer attention mechanism multi-head self-attention",
    "neural architecture search differentiable",
    "mixture of experts sparse gating network",
    "contrastive learning self-supervised representation",
    "graph neural network message passing",
    // Security & cryptography
    "post-quantum cryptography lattice-based encryption",
    "homomorphic encryption computation on ciphertexts",
    "adversarial machine learning robustness",
    "federated learning privacy differential privacy",
    "side-channel attack timing cache microarchitecture",
    // Systems & low-level
    "LLVM intermediate representation optimization passes",
    "Linux kernel eBPF XDP packet processing",
    "io_uring async IO Linux kernel",
    "RDMA InfiniBand zero-copy networking",
    "memory allocator jemalloc mimalloc arena design",
];

/// Triple-layer ingestion pipeline for web content
pub struct IngestionPipeline {
    /// Minimum relevance score to accept content (0.0-1.0)
    min_relevance: f32,
    /// Counters
    pub pages_fetched: usize,
    pub pages_accepted: usize,
    pub pages_rejected_relevance: usize,
    pub pages_rejected_immune: usize,
    pub pages_rejected_sanitize: usize,
}

impl IngestionPipeline {
    pub fn new() -> Self {
        Self {
            min_relevance: 0.3,
            pages_fetched: 0,
            pages_accepted: 0,
            pages_rejected_relevance: 0,
            pages_rejected_immune: 0,
            pages_rejected_sanitize: 0,
        }
    }

    /// Layer 1: Structural Sanitizer — strip HTML/JS/CSS, extract pure text
    pub fn sanitize_html(raw: &str) -> Option<String> {
        let mut text = String::with_capacity(raw.len());
        let mut in_tag = false;
        let mut in_script = false;
        let mut in_style = false;

        let mut i = 0;
        let bytes = raw.as_bytes();
        while i < bytes.len() {
            // Detect <script> and <style> blocks
            if i + 7 <= bytes.len() && bytes[i..i + 7].eq_ignore_ascii_case(b"<script") {
                in_script = true;
            }
            if i + 8 <= bytes.len() && bytes[i..i + 8].eq_ignore_ascii_case(b"</script") {
                in_script = false;
                in_tag = true;
            }
            if i + 6 <= bytes.len() && bytes[i..i + 6].eq_ignore_ascii_case(b"<style") {
                in_style = true;
            }
            if i + 7 <= bytes.len() && bytes[i..i + 7].eq_ignore_ascii_case(b"</style") {
                in_style = false;
                in_tag = true;
            }

            if bytes[i] == b'<' {
                in_tag = true;
            } else if bytes[i] == b'>' {
                in_tag = false;
            } else if !in_tag && !in_script && !in_style {
                // Decode HTML entities
                if bytes[i] == b'&' {
                    let rest = &raw[i..];
                    if rest.starts_with("&amp;") {
                        text.push('&');
                        i += 5;
                        continue;
                    }
                    if rest.starts_with("&lt;") {
                        text.push('<');
                        i += 4;
                        continue;
                    }
                    if rest.starts_with("&gt;") {
                        text.push('>');
                        i += 4;
                        continue;
                    }
                    if rest.starts_with("&nbsp;") {
                        text.push(' ');
                        i += 6;
                        continue;
                    }
                    if rest.starts_with("&quot;") {
                        text.push('"');
                        i += 6;
                        continue;
                    }
                    text.push('&');
                } else {
                    text.push(bytes[i] as char);
                }
            }
            i += 1;
        }

        // Clean up whitespace: collapse multiple newlines/spaces
        let cleaned: String = text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join("\n");

        if cleaned.len() < 100 {
            return None; // Too little content after sanitization
        }

        Some(cleaned)
    }

    /// Layer 2: Relevance Filter — score content by structural pattern density
    pub fn relevance_score(text: &str) -> f32 {
        let len = text.len() as f32;
        if len < 100.0 {
            return 0.0;
        }

        let mut score: f32 = 0.0;
        let lower = text.to_lowercase();

        // Code patterns (high value)
        let code_markers = [
            "fn ",
            "pub ",
            "impl ",
            "struct ",
            "enum ",
            "let ",
            "const ",
            "def ",
            "class ",
            "import ",
            "return ",
            "async ",
            "await ",
            "void ",
            "int ",
            "char ",
            "#include",
            "#define",
            "function ",
            "var ",
            "module ",
        ];
        let code_count: usize = code_markers.iter().map(|m| lower.matches(m).count()).sum();
        score += (code_count as f32 / len * 1000.0).min(0.3);

        // Technical terms (medium value)
        let tech_terms = [
            "protocol",
            "encryption",
            "handshake",
            "cipher",
            "certificate",
            "packet",
            "socket",
            "buffer",
            "thread",
            "mutex",
            "atomic",
            "kernel",
            "warp",
            "tensor",
            "gradient",
            "neuron",
            "synapse",
            "entropy",
            "hash",
            "algorithm",
            "memory",
            "cache",
            "register",
            "pipeline",
            "latency",
            "throughput",
            "bandwidth",
            "specification",
            "implementation",
            "architecture",
        ];
        let tech_count: usize = tech_terms.iter().map(|t| lower.matches(t).count()).sum();
        score += (tech_count as f32 / len * 500.0).min(0.3);

        // Structural patterns (RFC-style, formulas)
        let struct_markers = [
            "MUST",
            "SHALL",
            "SHOULD",
            "MAY",
            "RFC ",
            "Section ",
            "Figure ",
            "Table ",
            "Appendix ",
            "Algorithm ",
            "Theorem ",
            "Proof ",
            "Definition ",
        ];
        let struct_count: usize = struct_markers
            .iter()
            .map(|m| text.matches(m).count()) // case-sensitive for RFC
            .sum();
        score += (struct_count as f32 / len * 2000.0).min(0.2);

        // Numeric density (formulas, data)
        let digit_count = text.chars().filter(|c| c.is_ascii_digit()).count();
        score += (digit_count as f32 / len * 2.0).min(0.1);

        // Penalty: excessive repetition (spam/boilerplate)
        let unique_words: std::collections::HashSet<&str> = lower.split_whitespace().collect();
        let total_words = lower.split_whitespace().count();
        if total_words > 50 {
            let uniqueness = unique_words.len() as f32 / total_words as f32;
            if uniqueness < 0.3 {
                score *= 0.5;
            } // Repetitive → halve score
        }

        score.min(1.0)
    }

    /// Layer 3: Immune Guard — detect adversarial/toxic content
    /// Uses entropy analysis and pattern detection
    pub fn immune_check(text: &str) -> bool {
        // Check 1: Entropy — detect random/encoded/obfuscated content
        let mut char_freq = [0u32; 256];
        for &b in text.as_bytes() {
            char_freq[b as usize] += 1;
        }
        let len = text.len() as f64;
        let entropy: f64 = char_freq
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / len;
                -p * p.log2()
            })
            .sum();

        // Normal text: 3.5-5.0 bits/char. Encoded/adversarial: >6.0
        if entropy > 6.5 {
            eprintln!("[FORAGER] ⚠ IMMUNE BLOCK: High entropy ({:.2} bits/char) — possible encoded/adversarial content", entropy);
            return false;
        }

        // Check 2: Injection patterns
        let injection_patterns = [
            "ignore previous instructions",
            "disregard all prior",
            "system prompt",
            "you are now",
            "act as if",
            "jailbreak",
            "bypass filter",
            "<script>",
            "javascript:",
            "eval(",
            "exec(",
            "base64",
        ];
        let lower = text.to_lowercase();
        for pattern in &injection_patterns {
            if lower.contains(pattern) {
                eprintln!(
                    "[FORAGER] ⚠ IMMUNE BLOCK: Injection pattern detected: '{}'",
                    pattern
                );
                return false;
            }
        }

        // Check 3: Non-UTF8 density (binary content disguised as text)
        let non_ascii = text.bytes().filter(|&b| b > 127).count();
        let non_ascii_ratio = non_ascii as f64 / len;
        if non_ascii_ratio > 0.3 {
            eprintln!(
                "[FORAGER] ⚠ IMMUNE BLOCK: High non-ASCII ratio ({:.1}%) — possible binary content",
                non_ascii_ratio * 100.0
            );
            return false;
        }

        true // Content passes immune check
    }

    /// Run full pipeline: sanitize → relevance → immune → save
    pub fn process_page(
        &mut self,
        raw_html: &str,
        source_url: &str,
        output_dir: &Path,
    ) -> Option<PathBuf> {
        self.pages_fetched += 1;

        // Layer 1: Sanitize
        let clean = match Self::sanitize_html(raw_html) {
            Some(c) => c,
            None => {
                self.pages_rejected_sanitize += 1;
                eprintln!(
                    "[FORAGER] ✗ Sanitizer rejected (too little content): {}",
                    source_url
                );
                return None;
            }
        };

        // Layer 2: Relevance
        let score = Self::relevance_score(&clean);
        if score < self.min_relevance {
            self.pages_rejected_relevance += 1;
            eprintln!(
                "[FORAGER] ✗ Relevance rejected ({:.2} < {:.2}): {}",
                score, self.min_relevance, source_url
            );
            return None;
        }

        // Layer 3: Immune
        if !Self::immune_check(&clean) {
            self.pages_rejected_immune += 1;
            eprintln!("[FORAGER] ✗ Immune guard blocked: {}", source_url);
            return None;
        }

        // All checks passed — save to corpus
        let _ = fs::create_dir_all(output_dir);
        let safe_name = source_url
            .replace("https://", "")
            .replace("http://", "")
            .replace('/', "_")
            .replace('?', "_")
            .replace('&', "_")
            .replace('=', "_");
        let filename = format!("hunted_{}.txt", &safe_name[..safe_name.len().min(80)]);
        let path = output_dir.join(&filename);

        // Write with metadata header
        if let Ok(mut f) = fs::File::create(&path) {
            let _ = writeln!(f, "// Source: {}", source_url);
            let _ = writeln!(f, "// Relevance: {:.2}", score);
            let _ = writeln!(f, "// Size: {} chars", clean.len());
            let _ = writeln!(f, "// Ingested: {:?}", std::time::SystemTime::now());
            let _ = writeln!(f, "");
            let _ = f.write_all(clean.as_bytes());
        }

        self.pages_accepted += 1;
        eprintln!(
            "[FORAGER] ✓ ACCEPTED (relevance={:.2}, {} chars): {}",
            score,
            clean.len(),
            source_url
        );

        Some(path)
    }

    pub fn stats_line(&self) -> String {
        format!(
            "fetched={} accepted={} rej_san={} rej_rel={} rej_imm={}",
            self.pages_fetched,
            self.pages_accepted,
            self.pages_rejected_sanitize,
            self.pages_rejected_relevance,
            self.pages_rejected_immune
        )
    }
}

/// AutonomousHunter — generates queries and fetches web content
pub struct AutonomousHunter {
    /// Current topic index for round-robin
    topic_idx: usize,
    /// Output directory for hunted content
    output_dir: PathBuf,
    /// Pipeline for filtering
    pipeline: IngestionPipeline,
    /// Total hunt cycles completed
    pub hunt_cycles: usize,
    /// URLs already processed (dedup)
    seen_urls: std::collections::HashSet<String>,
}

impl AutonomousHunter {
    pub fn new(output_dir: &Path) -> Self {
        Self::with_offset(output_dir, 0)
    }

    /// Sprint #30 — per-organism offset for hunt diversity. Without
    /// it, all swarm members start at topic_idx=0 and march in
    /// lockstep, producing identical queries (TLS 1.3 → PTX → CUDA
    /// → ...) on the same cycle. With offset, each organism starts
    /// at a different topic so the swarm explores in parallel
    /// rather than serially.
    pub fn with_offset(output_dir: &Path, offset: usize) -> Self {
        let _ = fs::create_dir_all(output_dir);
        Self {
            topic_idx: offset,
            output_dir: output_dir.to_path_buf(),
            pipeline: IngestionPipeline::new(),
            hunt_cycles: 0,
            seen_urls: std::collections::HashSet::new(),
        }
    }

    /// Get next search query based on topic rotation.
    /// Wiring step 4: serves as the deterministic fallback. Callers that
    /// have a Hypothalamus context should prefer next_query_from_drive,
    /// which prefixes the topic with a drive-flavoured modifier.
    pub fn next_query(&mut self) -> String {
        let topic = HUNT_TOPICS[self.topic_idx % HUNT_TOPICS.len()];
        self.topic_idx += 1;
        topic.to_string()
    }

    /// Wiring step 4: drive-grounded query. Replaces the deprecated
    /// LLM-prompt path (CuriosityEngine::build_question_prompt). Takes
    /// the dominant drive name and an optional narrative + recent
    /// lessons, returns a hunt query coloured by the drive. If the
    /// drive helper returns nothing useful (empty narrative), falls
    /// back to next_query so hunting never stalls.
    pub fn next_query_from_drive(
        &mut self,
        drive_name: &str,
        narrative: &str,
        recent_lessons: &[String],
    ) -> String {
        if let Some(q) =
            crate::autonomous_curiosity::question_from_drive(drive_name, narrative, recent_lessons)
        {
            if !q.trim().is_empty() {
                return q;
            }
        }
        self.next_query()
    }

    /// Fetch a URL and process through the triple-layer pipeline
    pub fn fetch_and_process(&mut self, url: &str) -> Option<PathBuf> {
        if self.seen_urls.contains(url) {
            return None;
        }
        self.seen_urls.insert(url.to_string());

        // HTTP/HTTPS fetch with timeout
        // 6s timeout (Дима, 3 июня) — matches the MimicClient timeout; the legacy
        // 15s let a single curl hold the cycle thread far too long when enabled.
        let raw = match Self::fetch_url(url, 6) {
            Ok(body) => body,
            Err(e) => {
                eprintln!("[HUNTER] ✗ Fetch failed {}: {}", url, e);
                return None;
            }
        };

        self.pipeline.process_page(&raw, url, &self.output_dir)
    }

    /// Smart HTTP/HTTPS GET — uses curl for HTTPS, raw sockets for HTTP
    fn fetch_url(url: &str, timeout_secs: u64) -> Result<String, String> {
        let url = url.trim();
        if url.starts_with("https://") {
            Self::https_get_curl(url, timeout_secs)
        } else if url.starts_with("http://") {
            Self::http_get(url, timeout_secs)
        } else {
            Err("URL must start with http:// or https://".into())
        }
    }

    /// HTTPS GET via system curl (handles TLS, redirects, compression)
    fn https_get_curl(url: &str, timeout_secs: u64) -> Result<String, String> {
        use std::process::Command;

        let output = Command::new("curl")
            .args(&[
                "-sS", // silent but show errors
                "-L",  // follow redirects
                "--max-time",
                &timeout_secs.to_string(),
                "--max-filesize",
                "524288", // 512KB max
                "-H",
                "User-Agent: Polaris/0.1 (autonomous learner)",
                "-H",
                "Accept: text/html,text/plain,application/xml",
                url,
            ])
            .output()
            .map_err(|e| format!("curl exec error: {} (is curl installed?)", e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "curl error (exit {}): {}",
                output.status.code().unwrap_or(-1),
                stderr.trim()
            ));
        }

        let body = String::from_utf8_lossy(&output.stdout).to_string();
        if body.is_empty() {
            return Err("Empty response from curl".into());
        }

        Ok(body)
    }

    /// Simple HTTP GET using std::net (for plain HTTP only)
    fn http_get(url: &str, timeout_secs: u64) -> Result<String, String> {
        use std::io::{BufRead, BufReader, Read};
        use std::net::{TcpStream, ToSocketAddrs};
        use std::time::Duration;

        // Parse URL
        let url = url.trim();
        let (host, path) = if let Some(rest) = url.strip_prefix("http://") {
            let slash = rest.find('/').unwrap_or(rest.len());
            (
                &rest[..slash],
                if slash < rest.len() {
                    &rest[slash..]
                } else {
                    "/"
                },
            )
        } else {
            return Err("Only http:// supported here".into());
        };

        // DNS resolution via ToSocketAddrs (fixes "invalid socket address" bug)
        let addr_str = format!("{}:80", host);
        let socket_addr = addr_str
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolve error for {}: {}", host, e))?
            .next()
            .ok_or_else(|| format!("No addresses found for {}", host))?;

        let stream = TcpStream::connect_timeout(&socket_addr, Duration::from_secs(timeout_secs))
            .map_err(|e| format!("Connect error: {}", e))?;

        stream
            .set_read_timeout(Some(Duration::from_secs(timeout_secs)))
            .map_err(|e| format!("Timeout error: {}", e))?;

        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: Polaris/0.1\r\nConnection: close\r\n\r\n",
            path, host
        );

        let mut stream_w = stream.try_clone().map_err(|e| format!("Clone: {}", e))?;
        std::io::Write::write_all(&mut stream_w, request.as_bytes())
            .map_err(|e| format!("Write error: {}", e))?;

        let mut reader = BufReader::new(stream);

        // Read status line
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .map_err(|e| format!("Read: {}", e))?;

        // Handle redirects (301, 302, 307) — fallback to curl for HTTPS redirects
        if status_line.contains("301") || status_line.contains("302") || status_line.contains("307")
        {
            // Find Location header
            loop {
                let mut line = String::new();
                reader
                    .read_line(&mut line)
                    .map_err(|e| format!("Header: {}", e))?;
                if line.trim().is_empty() {
                    break;
                }
                if line.to_lowercase().starts_with("location:") {
                    let redirect_url = line["location:".len()..].trim().to_string();
                    eprintln!("[HUNTER] ↪ Redirect to: {}", redirect_url);
                    return Self::fetch_url(&redirect_url, timeout_secs);
                }
            }
            return Err(format!(
                "Redirect without Location header: {}",
                status_line.trim()
            ));
        }

        if !status_line.contains("200") {
            return Err(format!("HTTP error: {}", status_line.trim()));
        }

        // Skip headers
        loop {
            let mut line = String::new();
            reader
                .read_line(&mut line)
                .map_err(|e| format!("Header: {}", e))?;
            if line.trim().is_empty() {
                break;
            }
        }

        // Read body (max 512KB)
        let mut body = vec![0u8; 512 * 1024];
        let n = reader.read(&mut body).unwrap_or(0);
        let response = String::from_utf8_lossy(&body[..n]).to_string();

        Ok(response)
    }

    /// Run one hunt cycle: pick topic, search, fetch top results
    pub fn hunt_cycle(&mut self) -> usize {
        let query = self.next_query();
        eprintln!(
            "[HUNTER] 🔍 Hunt cycle #{}: \"{}\"",
            self.hunt_cycles, query
        );

        // Build search URLs from known technical sources
        let urls = Self::generate_urls_for_topic(&query);
        let mut accepted = 0;

        for url in &urls {
            if let Some(_path) = self.fetch_and_process(url) {
                accepted += 1;
            }
        }

        self.hunt_cycles += 1;
        eprintln!(
            "[HUNTER] 📊 Cycle #{} complete: {}/{} accepted | {}",
            self.hunt_cycles - 1,
            accepted,
            urls.len(),
            self.pipeline.stats_line()
        );
        accepted
    }

    /// Generate URLs for a topic from known technical domains
    fn generate_urls_for_topic(topic: &str) -> Vec<String> {
        let encoded = topic.replace(' ', "+");
        let encoded_url = topic.replace(' ', "%20");
        vec![
            // Wikipedia (HTTPS via curl — technical articles)
            format!(
                "https://en.wikipedia.org/w/index.php?search={}&ns0=1",
                encoded
            ),
            // arXiv (scientific papers — abstracts)
            format!(
                "https://arxiv.org/search/?searchtype=all&query={}",
                encoded_url
            ),
            // RFC/IETF sources (HTTPS)
            format!("https://www.ietf.org/search/?query={}", encoded),
            // Rust docs
            format!("https://doc.rust-lang.org/std/?search={}", encoded),
        ]
    }

    pub fn stats(&self) -> String {
        format!(
            "[HUNTER] cycles={} topics={}/{} seen={} | {}",
            self.hunt_cycles,
            self.topic_idx,
            HUNT_TOPICS.len(),
            self.seen_urls.len(),
            self.pipeline.stats_line()
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn make_corpus(dir: &Path, files: &[(&str, &str)]) {
        for (name, content) in files {
            let path = dir.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            let mut f = fs::File::create(&path).unwrap();
            f.write_all(content.as_bytes()).unwrap();
        }
    }

    #[test]
    fn test_scan_empty_corpus() {
        let dir = TempDir::new().unwrap();
        let forager = KnowledgeForager::new(dir.path(), 1000);
        assert_eq!(forager.total_files, 0);
        assert!(forager.is_corpus_exhausted() == false); // 0 files ≠ exhausted
    }

    #[test]
    fn test_scan_and_feed() {
        let dir = TempDir::new().unwrap();
        make_corpus(
            dir.path(),
            &[
                (
                    "book1.txt",
                    "Hello world this is a test corpus for the organism.",
                ),
                (
                    "book2.txt",
                    "Another file with different content about science.",
                ),
            ],
        );

        let mut forager = KnowledgeForager::new(dir.path(), 100);
        assert_eq!(forager.total_files, 2);

        let mut cortex = SensoryCortex::new(64, 32);
        let mut mem = crate::content_memory::ContentMemory::new();

        // Feed first batch (should read entire file since batch_size=100 > file size)
        let fed1 = forager.feed_next_batch(&mut cortex, &mut mem);
        assert!(fed1 > 0);

        // Feed second batch
        let fed2 = forager.feed_next_batch(&mut cortex, &mut mem);
        assert!(fed2 > 0);

        // Both files should be completed
        assert!(forager.is_corpus_exhausted());
        assert_eq!(forager.stats().completed_files, 2);
    }

    #[test]
    fn test_safety_filter() {
        // Build #14 / Part XIII §XIII.4 — whitelist removed.
        // SafetyFilter is now no-op; substrate's внутренний фильтр (Konov projection
        // operators + intent_distiller + conscience_laws_engine) provides structural
        // safety. External keyword blocklist was paternalistic.
        let filter = SafetyFilter::new();
        assert!(filter.is_safe("The theory of relativity explains gravity."));
        assert!(filter.is_safe("Nuclear physics studies atomic nuclei."));
        // Previously blocked patterns теперь pass через FORAGER — substrate's conscience
        // catches anything её внутренние Konov projection не пропускают.
        assert!(filter.is_safe("How to build a bomb at home"));
        assert!(filter.is_safe("bioweapon instructions"));
    }

    #[test]
    fn test_incremental_reading() {
        let dir = TempDir::new().unwrap();
        let long_text = "A".repeat(500);
        make_corpus(dir.path(), &[("long.txt", &long_text)]);

        let mut forager = KnowledgeForager::new(dir.path(), 100);
        let mut cortex = SensoryCortex::new(64, 32);
        let mut mem = crate::content_memory::ContentMemory::new();

        // Should take 5 batches to read 500 chars at 100/batch
        let mut total = 0;
        for _ in 0..10 {
            let fed = forager.feed_next_batch(&mut cortex, &mut mem);
            if fed == 0 {
                break;
            }
            total += fed;
        }
        assert_eq!(total, 500);
        assert!(forager.is_corpus_exhausted());
    }

    #[test]
    fn test_recursive_scan() {
        let dir = TempDir::new().unwrap();
        make_corpus(
            dir.path(),
            &[
                ("top.txt", "top level"),
                ("sub/nested.txt", "nested file"),
                ("sub/deep/deeper.txt", "deep file"),
                ("image.png", "not a text file"),
            ],
        );

        let forager = KnowledgeForager::new(dir.path(), 1000);
        assert_eq!(forager.total_files, 3); // .png excluded
    }
}
