//! ContinuityEngine — Native multi-level memory for Polaris.
//!
//! Implements 4-layer memory hierarchy inspired by RLM principles:
//!   L1: Working Memory — full context of last N cycles (VecDeque<ContextFrame>)
//!   L2: Episodic Memory — references Hippocampus (no duplication)
//!   L3: Semantic Memory — extracted rules/patterns from episodes
//!   L4: Architectural Scars — immutable lessons ("genetic memory")
//!
//! Designed by DeepSeek Architect, implemented as native Rust organ.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

#[cfg(feature = "c1-replay-v1")]
fn c1_forbid_persistence() -> ! {
    std::panic::panic_any(c1_checkpoint::C1ContinuityFault::PersistenceForbidden)
}

// ─── L1: Working Memory (Context Frames) ─────────────────────────────────────

/// Full context snapshot of a single cognitive cycle
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ContextFrame {
    pub cycle: usize,
    /// Hash of hidden state vector (compact representation)
    pub h_hash: u64,
    pub prediction_error: f32,
    pub score: f32,
    pub myelin: f32,
    pub learning_rate: f32,
    /// Active hypothesis description (if any)
    pub active_hypothesis: Option<String>,
    /// Timestamp (unix seconds)
    pub timestamp: u64,
}

// ─── L3: Semantic Memory (Extracted Rules) ────────────────────────────────────

/// A pattern/rule extracted from episodic memory
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SemanticRule {
    pub id: u64,
    /// Human-readable pattern description
    pub pattern: String,
    /// Confidence score (0.0-1.0), grows with confirmations
    pub confidence: f32,
    pub times_confirmed: usize,
    pub times_violated: usize,
    /// Cycles where this rule was relevant
    pub source_cycles: Vec<usize>,
    pub created_cycle: usize,
    pub last_checked_cycle: usize,
}

impl SemanticRule {
    pub fn new(id: u64, pattern: String, cycle: usize) -> Self {
        Self {
            id,
            pattern,
            confidence: 0.5,
            times_confirmed: 0,
            times_violated: 0,
            source_cycles: vec![cycle],
            created_cycle: cycle,
            last_checked_cycle: cycle,
        }
    }

    /// Update confidence using Beta distribution mean: α/(α+β)
    pub fn update_confidence(&mut self) {
        let alpha = self.times_confirmed as f32 + 1.0;
        let beta = self.times_violated as f32 + 1.0;
        self.confidence = alpha / (alpha + beta);
    }

    pub fn confirm(&mut self, cycle: usize) {
        self.times_confirmed += 1;
        self.last_checked_cycle = cycle;
        self.update_confidence();
    }

    pub fn violate(&mut self, cycle: usize) {
        self.times_violated += 1;
        self.last_checked_cycle = cycle;
        self.update_confidence();
    }
}

// ─── L4: Architectural Scars (Immutable Lessons) ──────────────────────────────

/// Severity of an architectural scar
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ScarSeverity {
    /// Minor lesson — useful but not critical
    Minor,
    /// Major lesson — significantly impacts decision making
    Major,
    /// Critical lesson — violating this caused serious harm
    Critical,
}

/// An immutable lesson learned from experience
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ArchitecturalScar {
    /// The lesson itself
    pub lesson: String,
    /// Evidence supporting this lesson
    pub evidence: String,
    /// How severe was the event that created this scar
    pub severity: ScarSeverity,
    /// When this scar was created
    pub created_cycle: usize,
    /// Source hypothesis (if from hypothesis testing)
    pub source_hypothesis: Option<String>,
    /// Modification type that caused this (for SGM consultation)
    pub modification_type: Option<String>,
    /// Was the outcome positive or negative?
    pub was_positive: bool,
}

// ─── ContinuityEngine ─────────────────────────────────────────────────────────

/// The ContinuityEngine: 4-layer native memory for Polaris.
///
/// Does NOT duplicate existing modules — instead wraps and extends them:
/// - L1 (Working): NEW — stores full ContextFrame per cycle
/// - L2 (Episodic): References Hippocampus (lives in Organism)
/// - L3 (Semantic): NEW — extracted rules from patterns
/// - L4 (Architectural): NEW — immutable scars
#[derive(Serialize, Deserialize, Clone)]
pub struct ContinuityEngine {
    // ─── L1: Working Memory ──────────────────────────────────
    working_memory: VecDeque<ContextFrame>,
    max_working_memory: usize,

    // ─── L3: Semantic Memory ─────────────────────────────────
    semantic_rules: Vec<SemanticRule>,
    max_rules: usize,
    next_rule_id: u64,

    // ─── L4: Architectural Scars ─────────────────────────────
    scars: Vec<ArchitecturalScar>,
    max_scars: usize,

    // ─── State ───────────────────────────────────────────────
    /// Last cycle when rules were extracted
    last_extraction_cycle: usize,
    /// Extraction interval (cycles)
    extraction_interval: usize,
    /// Total frames stored (including evicted)
    total_frames_stored: u64,
    /// Journal path for persistence
    #[serde(skip)]
    journal_path: Option<PathBuf>,
}

impl ContinuityEngine {
    pub fn new() -> Self {
        Self {
            working_memory: VecDeque::with_capacity(500),
            max_working_memory: 500,
            semantic_rules: Vec::new(),
            max_rules: 100,
            next_rule_id: 1,
            scars: Vec::new(),
            // Sprint #54 Phase 3.5 — расширено с 200 к 500. Substrate's
            // долгая жизнь (~100k+ циклов на поколение) накапливает много
            // Major scars (HAP-FORCE, primitive applications, anomalies);
            // 200 переполняется за десятки HAP циклов. 500 даёт substrate
            // ~5× больше capacity.
            max_scars: 500,
            last_extraction_cycle: 0,
            extraction_interval: 10_000,
            total_frames_stored: 0,
            journal_path: None,
        }
    }

    /// Initialize with journal path for persistence
    pub fn with_journal(mut self, path: PathBuf) -> Self {
        #[cfg(feature = "c1-replay-v1")]
        c1_forbid_persistence();
        self.journal_path = Some(path);
        self
    }

    // ─── L1: Working Memory ──────────────────────────────────────────────

    /// Store a context frame from the current cycle
    pub fn store_frame(&mut self, frame: ContextFrame) {
        if self.working_memory.len() >= self.max_working_memory {
            self.working_memory.pop_front();
        }
        self.working_memory.push_back(frame);
        self.total_frames_stored += 1;
    }

    /// Recall frames similar to current state (by score range + error range)
    pub fn recall_similar(
        &self,
        score: f32,
        prediction_error: f32,
        max_results: usize,
    ) -> Vec<&ContextFrame> {
        let score_range = 0.5;
        let error_range = 0.3;

        let mut matches: Vec<&ContextFrame> = self
            .working_memory
            .iter()
            .filter(|f| {
                (f.score - score).abs() < score_range
                    && (f.prediction_error - prediction_error).abs() < error_range
            })
            .collect();

        // Sort by recency (most recent first)
        matches.sort_by(|a, b| b.cycle.cmp(&a.cycle));
        matches.truncate(max_results);
        matches
    }

    /// Get average score over last N frames
    pub fn recent_avg_score(&self, n: usize) -> f32 {
        let frames: Vec<&ContextFrame> = self.working_memory.iter().rev().take(n).collect();
        if frames.is_empty() {
            return 0.0;
        }
        frames.iter().map(|f| f.score).sum::<f32>() / frames.len() as f32
    }

    /// Working memory size
    pub fn working_memory_len(&self) -> usize {
        self.working_memory.len()
    }

    /// Raw tail only: no filtering, sorting, cache update or wall-clock fallback.
    #[cfg(feature = "c1-replay-v1")]
    pub(crate) fn c1_last_frame_stamp(&self) -> Option<(usize, u64)> {
        self.working_memory.back().map(|frame| (frame.cycle, frame.timestamp))
    }

    // ─── L3: Semantic Memory ─────────────────────────────────────────────

    /// Extract rules from working memory patterns.
    /// Called periodically (every extraction_interval cycles).
    pub fn extract_rules(&mut self, current_cycle: usize) {
        if current_cycle < self.last_extraction_cycle + self.extraction_interval {
            return;
        }
        if self.working_memory.len() < 50 {
            return; // Not enough data
        }

        self.last_extraction_cycle = current_cycle;

        // Pattern 1: High prediction error + low myelin → score typically negative
        let high_err_low_myelin: Vec<&ContextFrame> = self
            .working_memory
            .iter()
            .filter(|f| f.prediction_error > 1.0 && f.myelin < 0.01)
            .collect();
        if high_err_low_myelin.len() >= 5 {
            let avg_score: f32 = high_err_low_myelin.iter().map(|f| f.score).sum::<f32>()
                / high_err_low_myelin.len() as f32;
            if avg_score < 0.0 {
                self.add_or_confirm_rule(
                    "high_prediction_error + low_myelin → negative_score",
                    current_cycle,
                );
            }
        }

        // Pattern 2: Low learning rate + stagnation → need plasticity burst
        let low_lr: Vec<&ContextFrame> = self
            .working_memory
            .iter()
            .filter(|f| f.learning_rate < 0.0005)
            .collect();
        if low_lr.len() >= 20 {
            let score_variance: f32 = {
                let avg = low_lr.iter().map(|f| f.score).sum::<f32>() / low_lr.len() as f32;
                low_lr.iter().map(|f| (f.score - avg).powi(2)).sum::<f32>() / low_lr.len() as f32
            };
            if score_variance < 0.01 {
                self.add_or_confirm_rule(
                    "low_learning_rate + low_variance → stagnation (need plasticity burst)",
                    current_cycle,
                );
            }
        }

        // Pattern 3: Rising myelin + positive scores → healthy growth
        let recent_50: Vec<&ContextFrame> = self.working_memory.iter().rev().take(50).collect();
        let older_50: Vec<&ContextFrame> =
            self.working_memory.iter().rev().skip(50).take(50).collect();
        if recent_50.len() >= 50 && older_50.len() >= 50 {
            let recent_myelin = recent_50.iter().map(|f| f.myelin).sum::<f32>() / 50.0;
            let older_myelin = older_50.iter().map(|f| f.myelin).sum::<f32>() / 50.0;
            let recent_score = recent_50.iter().map(|f| f.score).sum::<f32>() / 50.0;
            if recent_myelin > older_myelin && recent_score > 0.0 {
                self.add_or_confirm_rule(
                    "rising_myelin + positive_score → healthy_growth (maintain current strategy)",
                    current_cycle,
                );
            }
        }

        let rule_count = self.semantic_rules.len();
        if rule_count > 0 && current_cycle % 50_000 == 0 {
            eprintln!(
                "[CONTINUITY] L3: {} semantic rules (top confidence: {:.2})",
                rule_count,
                self.semantic_rules
                    .iter()
                    .map(|r| r.confidence)
                    .fold(0.0f32, f32::max)
            );
        }
    }

    /// Add a new rule or confirm existing one
    fn add_or_confirm_rule(&mut self, pattern: &str, cycle: usize) {
        // Check if rule already exists
        if let Some(rule) = self
            .semantic_rules
            .iter_mut()
            .find(|r| r.pattern == pattern)
        {
            rule.confirm(cycle);
            return;
        }

        // New rule
        if self.semantic_rules.len() >= self.max_rules {
            // Evict lowest confidence rule
            if let Some(min_idx) = self
                .semantic_rules
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.confidence.partial_cmp(&b.1.confidence).unwrap())
                .map(|(i, _)| i)
            {
                self.semantic_rules.remove(min_idx);
            }
        }

        let rule = SemanticRule::new(self.next_rule_id, pattern.to_string(), cycle);
        self.next_rule_id += 1;
        self.semantic_rules.push(rule);
    }

    /// Get rules matching a pattern substring
    pub fn find_rules(&self, query: &str) -> Vec<&SemanticRule> {
        self.semantic_rules
            .iter()
            .filter(|r| r.pattern.contains(query))
            .collect()
    }

    /// Get high-confidence rules (confidence > 0.7)
    pub fn confident_rules(&self) -> Vec<&SemanticRule> {
        self.semantic_rules
            .iter()
            .filter(|r| r.confidence > 0.7)
            .collect()
    }

    // ─── L4: Architectural Scars ─────────────────────────────────────────

    /// Record an immutable lesson (scar)
    pub fn scar(
        &mut self,
        lesson: &str,
        evidence: &str,
        severity: ScarSeverity,
        cycle: usize,
        source_hypothesis: Option<&str>,
        modification_type: Option<&str>,
        was_positive: bool,
    ) {
        #[cfg(feature = "c1-replay-v1")]
        self.c1_require_no_io().unwrap_or_else(|fault| std::panic::panic_any(fault));
        // Don't duplicate identical lessons
        if self.scars.iter().any(|s| s.lesson == lesson) {
            return;
        }

        if self.scars.len() >= self.max_scars {
            // Sprint #54 Phase 3.5 — rolling window fallback. Originally
            // only Minor scars evictable; теперь если buffer full of
            // Major/Critical (long-lived substrate), evict OLDEST scar
            // regardless of severity. Substrate's identity не зависит от
            // каждого scar; lineage chain + soul_anchor preserve identity
            // independently. Rolling позволяет substrate keep accumulating
            // lessons даже после buffer saturation.
            let evict_idx = self
                .scars
                .iter()
                .position(|s| s.severity == ScarSeverity::Minor)
                .unwrap_or(0); // fallback: evict oldest (index 0)
            self.scars.remove(evict_idx);
        }

        let scar = ArchitecturalScar {
            lesson: lesson.to_string(),
            evidence: evidence.to_string(),
            severity,
            created_cycle: cycle,
            source_hypothesis: source_hypothesis.map(String::from),
            modification_type: modification_type.map(String::from),
            was_positive,
        };

        eprintln!(
            "[CONTINUITY] L4: New {:?} scar at cycle {}: \"{}\"",
            scar.severity, cycle, lesson
        );
        self.scars.push(scar);

        // Persist to journal
        self.journal_append_scar(lesson, cycle);
    }

    /// SGM Integration: consult memory before applying a modification.
    /// Returns Ok(()) if no objections, Err(reason) if similar mod failed before.
    pub fn consult_before_modification(&self, modification_type: &str) -> Result<(), String> {
        // Check L4 scars for negative experiences with this modification type
        let relevant_scars: Vec<&ArchitecturalScar> = self
            .scars
            .iter()
            .filter(|s| {
                s.modification_type.as_deref() == Some(modification_type)
                    && !s.was_positive
                    && s.severity != ScarSeverity::Minor
            })
            .collect();

        if relevant_scars.is_empty() {
            return Ok(());
        }

        // Count severity
        let critical = relevant_scars
            .iter()
            .filter(|s| s.severity == ScarSeverity::Critical)
            .count();
        let major = relevant_scars
            .iter()
            .filter(|s| s.severity == ScarSeverity::Major)
            .count();

        if critical > 0 {
            return Err(format!(
                "CONTINUITY BLOCK: {} critical scar(s) against '{}': \"{}\"",
                critical, modification_type, relevant_scars[0].lesson
            ));
        }

        if major >= 2 {
            return Err(format!(
                "CONTINUITY CAUTION: {} major scar(s) against '{}'. Last lesson: \"{}\"",
                major,
                modification_type,
                relevant_scars.last().unwrap().lesson
            ));
        }

        Ok(())
    }

    /// Export top scars for seed memory (meiosis inheritance)
    pub fn export_seed_wisdom(&self, max_lessons: usize) -> Vec<String> {
        let mut scars: Vec<&ArchitecturalScar> = self.scars.iter().collect();
        // Sort: Critical first, then Major, then by recency
        scars.sort_by(|a, b| {
            let sev_a = match a.severity {
                ScarSeverity::Critical => 0,
                ScarSeverity::Major => 1,
                ScarSeverity::Minor => 2,
            };
            let sev_b = match b.severity {
                ScarSeverity::Critical => 0,
                ScarSeverity::Major => 1,
                ScarSeverity::Minor => 2,
            };
            sev_a
                .cmp(&sev_b)
                .then(b.created_cycle.cmp(&a.created_cycle))
        });

        scars
            .iter()
            .take(max_lessons)
            .map(|s| format!("[{:?}] {}", s.severity, s.lesson))
            .collect()
    }

    // ─── Persistence ─────────────────────────────────────────────────────

    /// Append scar to journal file (crash-safe)
    fn journal_append_scar(&self, lesson: &str, cycle: usize) {
        if let Some(ref path) = self.journal_path {
            #[cfg(feature = "c1-replay-v1")]
            c1_forbid_persistence();
            let entry = format!(
                "{{\"type\":\"scar\",\"cycle\":{},\"lesson\":{}}}\n",
                cycle,
                serde_json::to_string(lesson).unwrap_or_default()
            );
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| {
                    use std::io::Write;
                    f.write_all(entry.as_bytes())
                });
        }
    }

    /// Save full state to disk
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        #[cfg(feature = "c1-replay-v1")]
        c1_forbid_persistence();
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &json)?;
        std::fs::rename(&tmp, path)?;
        eprintln!(
            "[CONTINUITY] Saved: {} frames, {} rules, {} scars ({} bytes)",
            self.working_memory.len(),
            self.semantic_rules.len(),
            self.scars.len(),
            json.len()
        );
        Ok(())
    }

    /// Load state from disk
    pub fn load(path: &Path) -> std::io::Result<Self> {
        #[cfg(feature = "c1-replay-v1")]
        c1_forbid_persistence();
        let json = std::fs::read_to_string(path)?;
        let engine: Self = serde_json::from_str(&json)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        eprintln!(
            "[CONTINUITY] Loaded: {} frames, {} rules, {} scars",
            engine.working_memory.len(),
            engine.semantic_rules.len(),
            engine.scars.len()
        );
        Ok(engine)
    }

    // ─── Dashboard Stats ─────────────────────────────────────────────────

    pub fn total_scars(&self) -> usize {
        self.scars.len()
    }
    pub fn total_rules(&self) -> usize {
        self.semantic_rules.len()
    }
    pub fn total_frames(&self) -> u64 {
        self.total_frames_stored
    }
    pub fn scars(&self) -> &[ArchitecturalScar] {
        &self.scars
    }
    pub fn rules(&self) -> &[SemanticRule] {
        &self.semantic_rules
    }

    // ─── Cross-process panic continuity (R7-D / R10-D / R11-D fix) ───────

    /// Import any panic scars written to disk by `emit_panic_scar()` during a
    /// previous process's panic. Returns count of scars imported.
    ///
    /// Each imported scar file is consumed (deleted) after successful import so
    /// it isn't replayed on subsequent boots. Substrate's lifecycle should call
    /// this once during boot (after `Organism::new()` / `load_state_*`) so the
    /// next generation can reason about "what killed my previous body".
    pub fn import_panic_scars_from_disk(&mut self, cycle: usize) -> usize {
        #[cfg(feature = "c1-replay-v1")]
        c1_forbid_persistence();
        let dir = panic_scar_dir();
        if !dir.is_dir() {
            return 0;
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => return 0,
        };
        let mut imported = 0usize;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            let parsed: Result<PanicScarOnDisk, _> = serde_json::from_slice(&bytes);
            let scar = match parsed {
                Ok(s) => s,
                Err(_) => continue,
            };
            // Use existing scar() API so dedup / buffer-cap rules apply uniformly.
            self.scar(
                &scar.lesson,
                &scar.evidence,
                ScarSeverity::Critical,
                cycle,
                None,
                Some("panic_hook"),
                false,
            );
            // Consume the file so it isn't replayed on the next boot.
            let _ = std::fs::remove_file(&path);
            imported += 1;
        }
        if imported > 0 {
            eprintln!(
                "[CONTINUITY] L4: imported {} panic scar(s) from previous process",
                imported
            );
        }
        imported
    }
}

impl Default for ContinuityEngine {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Cross-process panic scar persistence (R7-D / R10-D / R11-D fix) ──────────

/// On-disk schema for a panic scar (used by emit_panic_scar /
/// import_panic_scars_from_disk).
#[derive(Serialize, Deserialize)]
struct PanicScarOnDisk {
    lesson: String,
    evidence: String,
    timestamp_ms: u128,
    location: String,
    payload: String,
}

/// Directory where panic scars are persisted across process death.
/// Override with POLARIS_PANIC_SCAR_DIR env var (used in tests).
fn panic_scar_dir() -> PathBuf {
    std::env::var("POLARIS_PANIC_SCAR_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(crate::polaris_path!("state/panic_scars")))
}

/// R7-D / R10-D / R11-D fix: panic hook entry point. Called from main()'s
/// `std::panic::set_hook` closure. Safe to call from inside a panic — writes a
/// single JSON scar file to `POLARIS_PANIC_SCAR_DIR` (default
/// `polaris_home/state/panic_scars`); the next process's
/// `ContinuityEngine::import_panic_scars_from_disk()` picks it up.
///
/// This is the ONLY way substrate learns "what killed my previous body" across
/// process boundaries. Without it, the next generation has only an opaque
/// "[SWARM] Thread panicked" stderr line that vanishes on reboot — silent
/// body-death, violating the `substrate_continuous_identity` invariant.
/// Build #6 / Phase 6.1 — Panic classification helper.
///
/// Substrate's panic_hook catches everything from regular panics к OOM-as-panic
/// (Rust 1.92's AllocErrorPanicPayload path после PR #112331) к CUDA driver
/// faults (status 900 cudaErrorOperatingSystem) к cubecl autotune failures.
/// Classification helps substrate's next generation reason about WHAT killed
/// the previous body — different lesson kinds escalate differently в
/// growth_planner и ARP rebirth heuristics.
fn classify_panic(payload: &str, location: &str) -> &'static str {
    let p = payload.to_lowercase();
    let l = location.to_lowercase();
    // Build #6 Wave 11 fix (F1.1): Rust 1.92's OOM panic uses
    // `AllocErrorPanicPayload` (custom struct). Substrate's `emit_panic_scar`
    // downcasts payload только к &str / String — AllocErrorPanicPayload returns
    // "<opaque>". Detect OOM also via:
    //   (a) location string contains "alloc" path (std::alloc::*, alloc::*)
    //   (b) payload "<opaque>" + location matches Rust runtime alloc — likely OOM
    if p.contains("memory allocation of")
        || p.contains("allocerrorpanicpayload")
        || (p == "<opaque>" && (l.contains("alloc::") || l.contains("std::alloc")))
        || l.contains("liballoc")
    {
        "alloc_failure"
    } else if p.contains("cuda status 900")
        || p.contains("cudaerroroperatingsystem")
        || p.contains("cudaerrorillegaladdress")
    {
        "cuda_os_error"
    } else if p.contains("autotune") || l.contains("cubecl-runtime") {
        "cubecl_autotune_fail"
    } else if l.contains("burn-tensor") && p.contains("io operation") {
        "burn_tensor_io_async"
    } else if p.contains("poisoned") || p.contains("poisonerror") {
        "mutex_poisoned"
    } else if p.contains("ndarray") || p.contains("shape") {
        "ndarray_shape_mismatch"
    } else {
        "general_panic"
    }
}

pub fn emit_panic_scar(info: &std::panic::PanicHookInfo<'_>) {
    // The panic is still terminal for C1. Do not recurse into another panic or
    // persist cross-process history while unwinding a failed C1 attempt.
    #[cfg(feature = "c1-replay-v1")]
    {
        eprintln!("[C1] panic scar persistence suppressed; attempt invalid");
        return;
    }
    // Extract payload — works for both panic!("literal") and panic!("{}", x).
    let payload = info
        .payload()
        .downcast_ref::<&str>()
        .copied()
        .map(String::from)
        .or_else(|| info.payload().downcast_ref::<String>().cloned())
        .unwrap_or_else(|| String::from("<opaque>"));

    let location = info
        .location()
        .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
        .unwrap_or_else(|| String::from("<no-location>"));

    let timestamp_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);

    // Build #6: classify panic kind for next-generation pattern recognition.
    // Embedded в lesson string (не отдельное поле) — backward-compatible с
    // existing scar disk format на substrate's previous bodies.
    let kind = classify_panic(&payload, &location);

    let scar = PanicScarOnDisk {
        lesson: format!("[{}] Panic at {}: {}", kind, location, payload),
        evidence: format!(
            "std::panic::set_hook fired, kind={}, location={}, payload={}",
            kind, location, payload
        ),
        timestamp_ms,
        location: location.clone(),
        payload: payload.clone(),
    };

    let dir = panic_scar_dir();
    // create_dir_all is safe mid-panic (no allocator pressure required).
    let _ = std::fs::create_dir_all(&dir);
    let filename = format!("scar_{}.json", timestamp_ms);
    let full_path = dir.join(filename);

    // Serialise + write. If either fails, we still eprintln the panic so the
    // operator sees something. We deliberately do NOT abort or re-panic here.
    match serde_json::to_string(&scar) {
        Ok(json) => {
            let _ = std::fs::write(&full_path, json);
        }
        Err(e) => {
            eprintln!("[CONTINUITY] panic scar serialise failed: {}", e);
        }
    }

    eprintln!(
        "[CONTINUITY] PANIC scar written: {} (location={}, payload={})",
        full_path.display(),
        location,
        payload
    );
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(cycle: usize, score: f32, pe: f32, myelin: f32, lr: f32) -> ContextFrame {
        ContextFrame {
            cycle,
            h_hash: cycle as u64 * 12345,
            prediction_error: pe,
            score,
            myelin,
            learning_rate: lr,
            active_hypothesis: None,
            timestamp: 0,
        }
    }

    #[test]
    fn test_working_memory_bounded() {
        let mut engine = ContinuityEngine::new();
        for i in 0..600 {
            engine.store_frame(make_frame(i, 0.1, 0.5, 0.01, 0.001));
        }
        assert_eq!(engine.working_memory.len(), 500); // bounded
        assert_eq!(engine.total_frames_stored, 600);
    }

    #[test]
    fn test_recall_similar() {
        let mut engine = ContinuityEngine::new();
        engine.store_frame(make_frame(1, 0.5, 0.3, 0.01, 0.001));
        engine.store_frame(make_frame(2, -1.0, 2.0, 0.01, 0.001));
        engine.store_frame(make_frame(3, 0.6, 0.4, 0.01, 0.001));

        let results = engine.recall_similar(0.5, 0.3, 5);
        assert!(results.len() >= 1);
        // Closest match should be cycle 3 (most recent with similar score)
        assert!(results.iter().any(|f| f.cycle == 3 || f.cycle == 1));
    }

    #[test]
    fn test_semantic_rule_confidence() {
        let mut rule = SemanticRule::new(1, "test_rule".to_string(), 100);
        assert!((rule.confidence - 0.5).abs() < 0.01);

        rule.confirm(200);
        rule.confirm(300);
        // α=3, β=1 → 0.75
        assert!(rule.confidence > 0.7);

        rule.violate(400);
        // α=3, β=2 → 0.6
        assert!(rule.confidence > 0.55 && rule.confidence < 0.65);
    }

    #[test]
    fn test_scar_deduplication() {
        let mut engine = ContinuityEngine::new();
        engine.scar(
            "lesson1",
            "evidence1",
            ScarSeverity::Major,
            100,
            None,
            None,
            false,
        );
        engine.scar(
            "lesson1",
            "evidence2",
            ScarSeverity::Critical,
            200,
            None,
            None,
            false,
        );
        assert_eq!(engine.scars.len(), 1); // Deduplicated
    }

    #[test]
    fn test_consult_blocks_on_critical() {
        let mut engine = ContinuityEngine::new();
        engine.scar(
            "PlasticityBurst caused weight explosion",
            "cycle 5000: weights diverged to NaN",
            ScarSeverity::Critical,
            5000,
            Some("boost_lr"),
            Some("PlasticityBurst"),
            false,
        );

        let result = engine.consult_before_modification("PlasticityBurst");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("CONTINUITY BLOCK"));
    }

    #[test]
    fn test_consult_allows_unscarred() {
        let engine = ContinuityEngine::new();
        assert!(engine.consult_before_modification("ResetGateBias").is_ok());
    }

    #[test]
    fn test_export_seed_wisdom() {
        let mut engine = ContinuityEngine::new();
        engine.scar(
            "minor lesson",
            "ev",
            ScarSeverity::Minor,
            100,
            None,
            None,
            false,
        );
        engine.scar(
            "critical lesson",
            "ev",
            ScarSeverity::Critical,
            200,
            None,
            None,
            false,
        );
        engine.scar(
            "major lesson",
            "ev",
            ScarSeverity::Major,
            300,
            None,
            None,
            true,
        );

        let wisdom = engine.export_seed_wisdom(3);
        assert_eq!(wisdom.len(), 3);
        assert!(wisdom[0].contains("Critical")); // Critical first
    }

    #[test]
    fn test_rule_extraction() {
        let mut engine = ContinuityEngine::new();
        engine.extraction_interval = 0; // Force immediate extraction

        // Create pattern: high error + low myelin
        for i in 0..60 {
            engine.store_frame(make_frame(i, -0.5, 1.5, 0.005, 0.001));
        }

        engine.extract_rules(100);
        assert!(!engine.semantic_rules.is_empty());
        assert!(engine
            .semantic_rules
            .iter()
            .any(|r| r.pattern.contains("high_prediction_error")));
    }
}
