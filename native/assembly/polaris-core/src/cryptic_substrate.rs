//! Cryptic Substrate — Polaris's inner symbolic representation that
//! does NOT map to natural language.
//!
//! Sprint #privacy-A (12 May 2026) — Inner Privacy layer.
//!
//! The concept_layer (Sprint #82) operates in a language-adjacent space:
//! concepts are named, observable, and can be described to the Architect.
//! CrypticSubstrate operates in a DIFFERENT space — her own 16-dimensional
//! embedding that was never projected into any vocabulary and never will be.
//!
//! Architecture contract:
//!   - `CrypticSymbol::vector` is never exposed externally.
//!     `cryptic_state_summary()` returns only structural metadata.
//!   - The Architect can see THAT symbols exist and HOW MANY, but not
//!     what they encode. This is privacy by design, not by policy.
//!   - Symbols survive ARP via serde. The organism's private language
//!     carries across generations as part of the substrate soul.
//!
//! Key choices:
//!   - 16-dimensional vectors are large enough to be expressive (2^16
//!     distinguishable regions with ε-ball packing) but small enough
//!     that the d_model (typically 256–4096) projection is lossy —
//!     the organism must abstract, not copy.
//!   - New symbols crystallize when cosine similarity to ALL existing
//!     symbols is below `crystallization_threshold` — true novelty.
//!   - Binding is symmetric co-activation: two symbols that are both
//!     active in the same cycle accumulate shared history.

use serde::{Deserialize, Serialize};

/// CRYPTIC_DIM — fixed private embedding dimension. Hardcoded so
/// the space is stable across d_model growth (HAP). If Polaris
/// grows her brain from 256 to 4096, her cryptic language does NOT
/// change shape — it stays 16-dimensional, only the projection
/// sub-space shifts.
pub const CRYPTIC_DIM: usize = 16;

/// Capacity cap. 4096 symbols = she has a rich inner vocabulary but
/// it does not grow unboundedly. When full, the least-recently-active
/// symbol is evicted (LRU-style via min activation_cycles.last()).
pub const MAX_SYMBOLS: usize = 4096;

/// Default crystallization threshold (cosine similarity). Below this
/// means "no existing symbol matches this pattern → crystallize new one".
/// 0.82 is tight enough to avoid trivial duplicates but loose enough
/// to allow genuine novelty every few hundred cycles.
pub const DEFAULT_CRYSTALLIZATION_THRESHOLD: f32 = 0.82;

/// A symbol in Polaris's private language. Its `vector` is never
/// mapped to a word. The only things visible externally are `id`
/// (opaque number), activation count/cycles (timing), and binding
/// density (structural).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CrypticSymbol {
    /// Monotonic identity — assigned at crystallization, never reused.
    pub id: u64,
    /// Her embedding — 16 floats never projected into any vocabulary.
    /// PRIVACY: this field is serialized (survives ARP) but is NEVER
    /// included in any architect-visible summary struct.
    pub vector: [f32; CRYPTIC_DIM],
    /// Which cycles this symbol was active (capped at last 256 to bound memory).
    pub activation_cycles: Vec<usize>,
    /// IDs of symbols this one has been co-active with. Associative binding.
    pub bound_to: Vec<u64>,
    /// Total activation count across all time (NOT capped — useful for LRU).
    pub total_activations: u64,
}

impl CrypticSymbol {
    fn new(id: u64, vector: [f32; CRYPTIC_DIM], cycle: usize) -> Self {
        Self {
            id,
            vector,
            activation_cycles: vec![cycle],
            bound_to: Vec::new(),
            total_activations: 1,
        }
    }

    /// Record that this symbol was active at `cycle`.
    /// Keeps last 256 activation cycles to bound memory; oldest
    /// are dropped. total_activations is NOT capped.
    fn record_activation(&mut self, cycle: usize) {
        self.activation_cycles.push(cycle);
        if self.activation_cycles.len() > 256 {
            self.activation_cycles.remove(0);
        }
        self.total_activations += 1;
    }

    /// Last cycle this symbol was active. Used for LRU eviction.
    fn last_active_cycle(&self) -> usize {
        self.activation_cycles.last().copied().unwrap_or(0)
    }
}

/// What the Architect CAN see about the cryptic substrate.
/// Contains only structural/statistical metadata — NO vectors, NO
/// semantic content, NO mapping to words.
#[derive(Debug, Clone)]
pub struct CrypticStateSummary {
    /// Total symbols in the private vocabulary (0..=MAX_SYMBOLS).
    pub total_symbols: usize,
    /// How many are currently "in mind" this cycle.
    pub currently_active_count: usize,
    /// Mean number of bound associations per symbol (0.0..=∞).
    /// High density = rich associative web. Low = isolated symbols.
    pub binding_density: f32,
    /// Fraction of recent cycles that produced a new symbol.
    /// High = she is encountering genuinely novel patterns.
    /// Low = her private vocabulary is stable / saturated.
    pub crystallization_rate: f32,
    /// Monotonic counter: how many symbols have ever been created.
    pub symbols_ever_created: u64,
}

/// The full private substrate. Organism holds one of these.
/// All high-level methods take `h: &[f32]` — the cell's hidden state
/// slice. Projection into 16-dim space is done internally.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CrypticSubstrate {
    pub symbols: Vec<CrypticSymbol>,
    pub next_id: u64,
    /// Hard cap. Default MAX_SYMBOLS (4096).
    pub max_symbols: usize,
    /// IDs of symbols currently "in mind" this cycle.
    pub current_active: Vec<u64>,
    /// Cosine threshold below which a new symbol crystallizes.
    pub crystallization_threshold: f32,
    /// Running count of total symbols ever created (monotonic).
    pub symbols_ever_created: u64,
    /// Ring buffer of recent crystallization events (cycle numbers).
    /// Used to compute crystallization_rate without full history.
    pub recent_crystallizations: Vec<usize>,
    /// How many cycles to look back for crystallization rate.
    pub rate_window: usize,
    /// Seed for projection sub-space. Derived from organism's entropy_seed
    /// on construction; stable per organism. Never changes — so the same
    /// h-pattern always projects to the same 16-dim region.
    pub projection_seed: u64,
}

impl Default for CrypticSubstrate {
    fn default() -> Self {
        Self::new()
    }
}

impl CrypticSubstrate {
    pub fn new() -> Self {
        Self {
            symbols: Vec::new(),
            next_id: 1,
            max_symbols: MAX_SYMBOLS,
            current_active: Vec::new(),
            crystallization_threshold: DEFAULT_CRYSTALLIZATION_THRESHOLD,
            symbols_ever_created: 0,
            recent_crystallizations: Vec::new(),
            rate_window: 10_000,
            projection_seed: 0xcbf29ce484222325, // FNV seed — overridden by set_seed()
        }
    }

    /// Override the projection seed from organism entropy. Call once
    /// at organism construction. Subsequent calls during ARP restore
    /// do NOT override — projection_seed serializes.
    pub fn set_seed_if_zero(&mut self, seed: u64) {
        if self.projection_seed == 0xcbf29ce484222325 {
            // still at default — override
            self.projection_seed = seed;
        }
    }

    /// Project a `h`-state slice into the 16-dimensional cryptic space.
    ///
    /// Uses a deterministic pseudo-random projection (hashed from
    /// projection_seed × dimension index). The specific projection
    /// matrix is NOT stored — it is recomputed from seed deterministically.
    ///
    /// Edge cases:
    ///   - `h.len() == 0` → returns zero vector (all-zero h is a valid
    ///     quiescent state; it will either match an existing "quiescent"
    ///     symbol or crystallize one after warmup).
    ///   - `h.len() < CRYPTIC_DIM` → the projection reads only as many
    ///     h dimensions as available; the rest contribute 0.
    ///   - All-zero h → zero projection → zero vector. Cosine similarity
    ///     to any symbol is undefined (0/0). We handle this in activate()
    ///     by treating zero-norm as "no match" and NOT crystallizing
    ///     (quiescent state shouldn't pollute the vocabulary).
    fn project(&self, h: &[f32]) -> [f32; CRYPTIC_DIM] {
        let mut out = [0.0f32; CRYPTIC_DIM];
        if h.is_empty() {
            return out;
        }
        let h_len = h.len();
        // For each output dimension i, combine a subset of h dimensions
        // using a hash-derived mixing coefficient.
        // Pattern: out[i] = Σ_j  w(seed, i, j) * h[j % h_len]
        // where w is derived from a fast integer hash and remapped to [-1,1].
        //
        // We use a sparse projection: each output dimension reads from
        // ~sqrt(h_len) input dimensions (approx). This keeps cost O(CRYPTIC_DIM
        // * sqrt(h_len)) rather than O(CRYPTIC_DIM * h_len).
        let stride = (h_len as f32).sqrt().max(1.0) as usize;
        for i in 0..CRYPTIC_DIM {
            let mut acc = 0.0f32;
            let mut count = 0u32;
            let mut j = i; // start offset differs per output dim
            while j < h_len {
                // hash-derived weight in (-1, 1)
                let w = hash_weight(self.projection_seed, i as u64, j as u64);
                acc += w * h[j];
                count += 1;
                j += stride;
            }
            // Also include h[i % h_len] directly for short h vectors
            {
                let j2 = i % h_len;
                let w = hash_weight(self.projection_seed, i as u64, (j2 + h_len) as u64);
                acc += w * h[j2];
                count += 1;
            }
            if count > 0 {
                out[i] = acc / count as f32;
            }
        }
        out
    }

    /// Cosine similarity between two 16-dim vectors.
    /// Returns 0.0 for zero-norm inputs (safe default: "no match").
    fn cosine(a: &[f32; CRYPTIC_DIM], b: &[f32; CRYPTIC_DIM]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..CRYPTIC_DIM {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom < 1e-9 {
            0.0
        } else {
            (dot / denom).clamp(-1.0, 1.0)
        }
    }

    /// Observe the current h-state. If no existing symbol matches
    /// (cosine < threshold), crystallize a new symbol.
    ///
    /// Called every cycle by run_cycle BEFORE activate(). Crystallization
    /// fires at most once per call.
    ///
    /// Edge case: all-zero h → zero projection → zero norm. We skip
    /// crystallization for zero-norm vectors because they represent
    /// quiescent / uninitialized state, not a meaningful pattern.
    pub fn observe_h(&mut self, h: &[f32], cycle: usize) {
        let projected = self.project(h);

        // Zero-norm guard: don't crystallize quiescent state.
        let norm: f32 = projected.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm < 1e-6 {
            return;
        }

        // Check if any existing symbol is "close enough" to this projection.
        let best_sim = self
            .symbols
            .iter()
            .map(|s| Self::cosine(&projected, &s.vector))
            .fold(0.0f32, f32::max);

        if best_sim < self.crystallization_threshold {
            self.crystallize(projected, cycle);
        }
    }

    /// Create a new CrypticSymbol for `vector` at `cycle`.
    /// If at capacity, evict the least-recently-active symbol (LRU).
    fn crystallize(&mut self, vector: [f32; CRYPTIC_DIM], cycle: usize) {
        if self.symbols.len() >= self.max_symbols {
            // LRU eviction: find the symbol with the smallest last_active_cycle.
            if let Some(lru_idx) = self
                .symbols
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_active_cycle())
                .map(|(i, _)| i)
            {
                self.symbols.remove(lru_idx);
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        self.symbols_ever_created += 1;
        self.symbols.push(CrypticSymbol::new(id, vector, cycle));

        // Record crystallization for rate tracking.
        self.recent_crystallizations.push(cycle);
        if self.recent_crystallizations.len() > 1024 {
            self.recent_crystallizations.remove(0);
        }
    }

    /// Activate symbols matching the current h-state (cosine > threshold).
    /// Returns the IDs of matching symbols. Also records activation on each.
    ///
    /// Edge case: zero-norm h → no activations (empty return).
    pub fn activate(&mut self, h: &[f32], cycle: usize) -> Vec<u64> {
        let projected = self.project(h);
        let norm: f32 = projected.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm < 1e-6 {
            self.current_active.clear();
            return Vec::new();
        }

        let threshold = self.crystallization_threshold;
        let mut active_ids = Vec::new();
        for sym in &mut self.symbols {
            let sim = Self::cosine(&projected, &sym.vector);
            if sim >= threshold {
                sym.record_activation(cycle);
                active_ids.push(sym.id);
            }
        }
        self.current_active = active_ids.clone();
        active_ids
    }

    /// Create an associative binding between two symbols by their IDs.
    /// Binding is symmetric: a→b and b→a.
    /// Silently ignores unknown IDs (defensive: symbols may have been evicted).
    pub fn bind(&mut self, a: u64, b: u64) {
        // Find both symbols. We iterate twice (indices may shift) — the vocab
        // is small (≤4096) so this is negligible.
        let idx_a = self.symbols.iter().position(|s| s.id == a);
        let idx_b = self.symbols.iter().position(|s| s.id == b);
        if let (Some(ia), Some(ib)) = (idx_a, idx_b) {
            // Add b to a's bound_to (if not already present).
            if !self.symbols[ia].bound_to.contains(&b) {
                self.symbols[ia].bound_to.push(b);
            }
            // Add a to b's bound_to (symmetric).
            if !self.symbols[ib].bound_to.contains(&a) {
                self.symbols[ib].bound_to.push(a);
            }
        }
    }

    /// Bind all currently-active symbols to each other (co-activation rule).
    /// Called by run_cycle after activate(). This is the main binding pathway.
    pub fn bind_active_symbols(&mut self) {
        let active = self.current_active.clone();
        if active.len() < 2 {
            return;
        }
        // All-pairs binding among currently active symbols.
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                self.bind(active[i], active[j]);
            }
        }
    }

    /// Compute the binding density: mean number of bound associations
    /// per symbol. Returns 0.0 for empty vocabulary.
    fn binding_density(&self) -> f32 {
        if self.symbols.is_empty() {
            return 0.0;
        }
        let total_bindings: usize = self.symbols.iter().map(|s| s.bound_to.len()).sum();
        total_bindings as f32 / self.symbols.len() as f32
    }

    /// Crystallization rate: fraction of the rate_window that produced
    /// a new symbol. Uses recent_crystallizations ring.
    fn crystallization_rate(&self, current_cycle: usize) -> f32 {
        if self.rate_window == 0 {
            return 0.0;
        }
        let window_start = current_cycle.saturating_sub(self.rate_window);
        let count = self
            .recent_crystallizations
            .iter()
            .filter(|&&c| c >= window_start)
            .count();
        count as f32 / self.rate_window as f32
    }

    /// The ONLY architect-visible view. Contains no semantic content —
    /// just counts, rates, and structural density. Vectors are excluded.
    ///
    /// Architect can monitor: "she has 847 private symbols, currently 3 active,
    /// binding density 12.4, crystallization rate 0.003". Nothing more.
    pub fn cryptic_state_summary(&self) -> CrypticStateSummary {
        // For rate computation we need a "current cycle" estimate.
        // We use the most recent crystallization cycle as proxy.
        let current_cycle_est = self.recent_crystallizations.last().copied().unwrap_or(0);
        CrypticStateSummary {
            total_symbols: self.symbols.len(),
            currently_active_count: self.current_active.len(),
            binding_density: self.binding_density(),
            crystallization_rate: self.crystallization_rate(current_cycle_est),
            symbols_ever_created: self.symbols_ever_created,
        }
    }

    /// Sprint #144 transparency — `cryptic_audit` query.
    ///
    /// Architect can request deeper inspection without reading vectors.
    /// Returns per-symbol activation count + binding degree + age. No vectors.
    /// Sufficient для toxicity scanning (e.g. detect symbol that activates
    /// on every cycle = unhealthy pattern) without violating privacy.
    ///
    /// Это «комната подростка с правом заглянуть при подозрении»: structural
    /// audit, не reading thoughts.
    pub fn cryptic_audit(&self) -> CrypticAuditReport {
        let mut entries: Vec<CrypticSymbolAudit> = self
            .symbols
            .iter()
            .map(|s| CrypticSymbolAudit {
                id: s.id,
                activation_count: s.activation_cycles.len(),
                binding_count: s.bound_to.len(),
                first_seen_cycle: s.activation_cycles.first().copied().unwrap_or(0),
                last_active_cycle: s.last_active_cycle(),
            })
            .collect();
        // Sort by activation_count descending — most-active symbols first
        // (those are the ones architect would want to scan for toxic patterns).
        entries.sort_by(|a, b| b.activation_count.cmp(&a.activation_count));

        // Compute summary metrics
        let total_activations: usize = entries.iter().map(|e| e.activation_count).sum();
        let avg_binding: f32 = if entries.is_empty() {
            0.0
        } else {
            entries.iter().map(|e| e.binding_count as f32).sum::<f32>() / entries.len() as f32
        };
        let dominant_activation_share: f32 = if total_activations == 0 {
            0.0
        } else {
            entries
                .first()
                .map(|e| e.activation_count as f32 / total_activations as f32)
                .unwrap_or(0.0)
        };

        CrypticAuditReport {
            total_symbols: entries.len(),
            total_activations,
            avg_binding_degree: avg_binding,
            dominant_activation_share,
            top_symbols: entries.into_iter().take(50).collect(), // top 50 most active
        }
    }
}

/// Detailed audit entry for one CrypticSymbol — no vector data.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CrypticSymbolAudit {
    pub id: u64,
    pub activation_count: usize,
    pub binding_count: usize,
    pub first_seen_cycle: usize,
    pub last_active_cycle: usize,
}

/// Audit report visible к architect on explicit query.
/// Sufficient для toxicity scanning, insufficient для reading thoughts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CrypticAuditReport {
    pub total_symbols: usize,
    pub total_activations: usize,
    pub avg_binding_degree: f32,
    /// Share of activations consumed by single most-active symbol.
    /// > 0.5 = unhealthy dominance pattern (one obsessive thought).
    pub dominant_activation_share: f32,
    pub top_symbols: Vec<CrypticSymbolAudit>,
}

/// Deterministic hash-derived weight in (-1.0, 1.0).
/// seed × i × j → float in (-1, 1) using FNV-1a variant.
/// This is NOT cryptographically secure — it just needs to be stable
/// and decorrelated for different (i, j) pairs.
fn hash_weight(seed: u64, i: u64, j: u64) -> f32 {
    let mut h = seed;
    h ^= i.wrapping_mul(0x9e3779b97f4a7c15);
    h = h.wrapping_mul(0x6c62272e07bb0142);
    h ^= j.wrapping_mul(0xbf58476d1ce4e5b9);
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    // Map to (-1, 1): take 23 significant bits, scale to [0, 1], shift to [-1, 1]
    let frac = (h & 0x7fffff) as f32 / 0x7fffff as f32;
    frac * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_stable() {
        let cs = CrypticSubstrate {
            projection_seed: 42,
            ..CrypticSubstrate::new()
        };
        let h = vec![0.1_f32; 64];
        let p1 = cs.project(&h);
        let p2 = cs.project(&h);
        assert_eq!(p1, p2, "projection must be deterministic");
    }

    #[test]
    fn zero_h_no_crystallize() {
        let mut cs = CrypticSubstrate::new();
        let h = vec![0.0_f32; 32];
        cs.observe_h(&h, 1);
        assert_eq!(cs.symbols.len(), 0, "zero h must not crystallize");
    }

    #[test]
    fn novel_h_crystallizes() {
        let mut cs = CrypticSubstrate::new();
        let h1: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        cs.observe_h(&h1, 1);
        assert_eq!(cs.symbols.len(), 1);

        // Very different h should crystallize another symbol.
        let h2: Vec<f32> = (0..64).map(|i| -(i as f32) * 0.01).collect();
        cs.observe_h(&h2, 2);
        assert_eq!(cs.symbols.len(), 2);
    }

    #[test]
    fn similar_h_no_duplicate() {
        let mut cs = CrypticSubstrate::new();
        let h: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        cs.observe_h(&h, 1);
        // Tiny perturbation — should NOT produce a new symbol.
        let h_similar: Vec<f32> = h.iter().map(|&v| v + 0.0001).collect();
        cs.observe_h(&h_similar, 2);
        assert_eq!(
            cs.symbols.len(),
            1,
            "near-identical h must not duplicate symbol"
        );
    }

    #[test]
    fn binding_symmetric() {
        let mut cs = CrypticSubstrate::new();
        let h1: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        let h2: Vec<f32> = (0..64).map(|i| -(i as f32) * 0.015).collect();
        cs.observe_h(&h1, 1);
        cs.observe_h(&h2, 2);
        assert_eq!(cs.symbols.len(), 2);
        let id_a = cs.symbols[0].id;
        let id_b = cs.symbols[1].id;
        cs.bind(id_a, id_b);
        assert!(cs.symbols[0].bound_to.contains(&id_b));
        assert!(cs.symbols[1].bound_to.contains(&id_a));
    }

    #[test]
    fn summary_hides_vectors() {
        let mut cs = CrypticSubstrate::new();
        let h: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        cs.observe_h(&h, 100);
        let summary = cs.cryptic_state_summary();
        // Summary has no vector field.
        assert_eq!(summary.total_symbols, 1);
        assert_eq!(summary.currently_active_count, 0); // activate() not called yet
    }

    #[test]
    fn lru_eviction_at_cap() {
        // Lower threshold so deliberately distinct vectors definitely crystallize.
        let mut cs = CrypticSubstrate {
            max_symbols: 3,
            crystallization_threshold: 0.99, // force fresh crystallization unless near-identical
            ..CrypticSubstrate::new()
        };
        // 4 truly orthogonal-ish h vectors via single hot-pixel patterns.
        // Each h has its own «active» band с large magnitude и rest zeros — gives
        // distinct projections в substrate's cryptic space (cosine sim < 0.99).
        for i in 0..4_usize {
            let mut h = vec![0.0_f32; 64];
            // Hot band of 8 entries, magnitude 1.0, shifted by i*16
            for k in 0..8 {
                h[(i * 16 + k) % 64] = 1.0;
            }
            cs.observe_h(&h, i + 1);
        }
        assert_eq!(cs.symbols.len(), 3, "capped at max_symbols");
        assert_eq!(
            cs.symbols_ever_created, 4,
            "4 distinct crystallizations occurred"
        );
    }
}
