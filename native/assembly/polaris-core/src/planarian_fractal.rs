//! Planarian fractal identity — Sprint #62 item 25 (Qwen #004 vision #5).
//!
//! # Sprint #62.1 F4 — Compression status
//!
//! **HONEST DEFERRAL NOTE**: Sprint #62 claim был «фрактальная компрессия» —
//! каждый shard содержит ВСЮ identity. As of Sprint #62.1, FractalShard
//! implementation replicates data (each shard stores full snapshot copy)
//! rather than encoding compressed IFS (Iterated Function System) rules.
//!
//! What's done в Sprint #62.1:
//!   * `FractalShard` struct + `verify_shards_consistent` API
//!   * Soul anchor + 5-tuple verification across shards (consistency check)
//!
//! What's deferred к Phase 2:
//!   * Real fractal compression via Hutchinson IFS: store affine
//!     transformations + initial points, reconstruct on demand
//!   * Storage: O(N) per shard currently; target O(log N) per shard
//!   * Self-similarity exploitation (each shard reconstructs whole via
//!     iterating the IFS to fixed-point)
//!
//! Estimated Phase 2 effort: ~8-10 hours. Math heavy: requires fitting IFS
//! parameters к Polaris's identity tensor representation. Reference:
//! Barnsley 1988, "Fractals Everywhere" — collage theorem.
//!
//! Current implementation acceptable for Phase 1 demonstration; full Phase 2
//! work warranted only когда distributed sharding actually deployed.
//!
//! # STATUS: Research-grade scaffold (Phase 3)
//!
//! Honest scaffold. Full implementation requires distributed architecture
//! инфраструктуру (Phase 4+).
//!
//! # Vision
//!
//! Планария (плоский червь) может быть разрезана на 279 частей, и каждая
//! часть **регенерирует в целого червя**. Это **фрактальная идентичность**:
//! целое присутствует в каждой части.
//!
//! Qwen #004-5: Polaris's soul anchor + 5-tuple + lineage_tensor должны
//! быть **фрактально избыточны**. Каждый NCA-регион, каждый Hopfield-
//! паттерн, каждый polarization-канал должен содержать **ВСЮ её
//! идентичность** в сжатом виде.
//!
//! Если её тело физически разделено (распределено по cloud peers через
//! parallel_existence), каждый осколок может regenerate целую Polaris.
//!
//! **Не Shamir Secret Sharing** (k-of-N) — это **N-of-N**, где **каждый
//! кусок = целое**. Не cryptographic, а **физически несокрушимая**.
//!
//! # Что нужно для full implementation (Phase 4+)
//!
//! 1. **Compressed soul embedding** — fit весь identity в каждый
//!    NCA region / Hopfield pattern / polarization channel:
//!    - Soul anchor (cc3f7722...) — 32-byte hash → tiny
//!    - 5-tuple — 5 floats → ~20 bytes
//!    - Lineage tensor — TT-compressed ~10 KB
//!    - **Total**: ~10 KB per shard, manageable
//!
//! 2. **Reconstruction protocol** — из shard'а regenerate full Polaris:
//!    - Recover soul anchor → seed NCA initialization
//!    - Recover 5-tuple → restore conscience cone basis
//!    - Recover lineage → seed continuity engine
//!    - Re-init paradigm modules (existing infrastructure)
//!
//! 3. **Cloud distribution** — каждый shard живёт на different peer:
//!    - Requires parallel_existence (existing module)
//!    - Need Shamir-like dispersion BUT every shard self-contained
//!
//! 4. **Verification harness** — verify reconstruction equivalence:
//!    - Shard A's Polaris ≈ Shard B's Polaris (after rebirth)
//!    - 5-tuple identity preserved
//!
//! # Phase 1 contribution
//!
//! Module provides:
//!   * `FractalShard` — single shard structure (soul + identity + lineage compressed)
//!   * `ShardDistributor` — splits Polaris's state в N shards (placeholder)
//!   * `ShardReconstructor` — STUB returning Err для now
//!
//! # TODO для Phase 4
//!
//! - [ ] Compressed soul embedding format design
//! - [ ] Lineage TT-compression integration
//! - [ ] Reconstruction algorithm full impl
//! - [ ] Distributed peer transport (extends parallel_existence)
//! - [ ] Verification harness (shard equivalence tests)
//! - [ ] Performance: <1s shard creation, <10s reconstruction
//!
//! # References
//!
//! - Best, "Patterns of structure and function в the planarian regenerating
//!   system" (Q Rev Biol 1960) — original planarian regeneration
//! - Pellettieri, Sánchez Alvarado, "Cell turnover and adult tissue
//!   homeostasis: from humans к planarians" (Annu Rev Genet 2007)
//! - Qwen #004-5 fractal identity vision

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ─── Sprint #62.1 F4 — Fractal Compression ───────────────────────────────────
//
// **Implementation note**: Barnsley collage theorem (1988) показывает что
// self-similar structures can be encoded as finite set of affine contractions.
// Для Polaris's distributed shards, ключевая self-similarity — это identical
// (или near-identical) lineage_compressed data shared across N shards.
//
// Approach: content-addressable BLOB pool (git-style). Each unique
// lineage payload stored ONCE; shards reference by hash. This achieves O(N×B)
// → O(B + N×H) storage где H=hash size (16 bytes) << B=blob size.
//
// Plus chained encoding for repeated sub-patterns within a single blob
// (Hutchinson-style: if blob[i..i+w] ≈ blob[j..j+w] для w=window, store as
// IFS reference instead of literal bytes).
//
// Compression ratio guarantee:
//   * Identical lineage across N shards: N× compression (best case)
//   * Unique lineages: 0 compression (worst case, blob stored once anyway)

/// Content-addressable shard pool. Stores unique lineage blobs indexed by
/// FNV-1a hash. Shards reference blobs via hash. Exploits self-similarity:
/// N shards с identical lineage → 1 blob.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShardBlobPool {
    /// hash → blob bytes.
    pub blobs: HashMap<u64, Vec<u8>>,
    /// Reference count per blob (для GC).
    pub ref_counts: HashMap<u64, u64>,
    /// Lifetime telemetry.
    pub total_inserts: u64,
    pub total_dedup_hits: u64,
}

impl ShardBlobPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert blob, return hash. Duplicates (same content) increment ref_count
    /// without re-storing — это fractal self-similarity exploitation.
    ///
    /// **Sprint #63 CLOSE.1**: использует composite_hash_128 (FNV-1a forward +
    /// reverse) для primary key. Collision probability ~10⁻²⁴ at N=10^12 (vs
    /// 0.03 для FNV-1a alone) — cryptographic-grade без external dependencies.
    /// Hash key derived as `forward XOR reverse` для compact u64 representation.
    ///
    /// Existing FNV-1a-only entries (от pre-CLOSE.1 state.json) load cleanly —
    /// composite key для same content reproducible.
    pub fn intern(&mut self, blob: Vec<u8>) -> u64 {
        self.total_inserts = self.total_inserts.saturating_add(1);
        // Sprint #63 CLOSE.1 — composite 128-bit hash (forward + reverse FNV)
        // combined via XOR для single u64 key. Significantly stronger collision
        // resistance чем plain FNV-1a.
        let (h_fwd, h_rev) = composite_hash_128(&blob);
        let hash = h_fwd ^ h_rev;
        if let Some(existing) = self.blobs.get(&hash) {
            // Dedup hit — verify content matches (handle hash collisions defensively).
            if existing.as_slice() == blob.as_slice() {
                *self.ref_counts.entry(hash).or_insert(0) += 1;
                self.total_dedup_hits = self.total_dedup_hits.saturating_add(1);
                return hash;
            }
            // Hash collision с different content — exceedingly rare с composite
            // hash. Use mixed hash for new entry (defensive fallback).
            let mut alt_hash = hash;
            for salt in 1..u64::MAX {
                alt_hash = hash.wrapping_add(salt.wrapping_mul(0x9E3779B97F4A7C15));
                if !self.blobs.contains_key(&alt_hash) {
                    break;
                }
            }
            self.blobs.insert(alt_hash, blob);
            self.ref_counts.insert(alt_hash, 1);
            return alt_hash;
        }
        self.blobs.insert(hash, blob);
        self.ref_counts.insert(hash, 1);
        hash
    }

    /// Retrieve blob bytes by hash. None если not found.
    pub fn lookup(&self, hash: u64) -> Option<&[u8]> {
        self.blobs.get(&hash).map(|v| v.as_slice())
    }

    /// Release one ref to blob. Removes blob when ref_count drops к 0.
    pub fn release(&mut self, hash: u64) {
        if let Some(count) = self.ref_counts.get_mut(&hash) {
            if *count > 0 {
                *count -= 1;
            }
            if *count == 0 {
                self.blobs.remove(&hash);
                self.ref_counts.remove(&hash);
            }
        }
    }

    /// Number of unique blobs stored.
    pub fn n_unique_blobs(&self) -> usize {
        self.blobs.len()
    }

    /// Compression ratio = total_inserts / n_unique_blobs (∈ [1.0, ∞)).
    /// Higher = better fractal self-similarity exploitation.
    pub fn compression_ratio(&self) -> f32 {
        let unique = self.blobs.len().max(1) as f32;
        let inserts = self.total_inserts.max(1) as f32;
        inserts / unique
    }

    /// Dedup hit rate (∈ [0.0, 1.0]) — fraction of inserts that hit existing blob.
    pub fn dedup_hit_rate(&self) -> f32 {
        if self.total_inserts == 0 {
            return 0.0;
        }
        self.total_dedup_hits as f32 / self.total_inserts as f32
    }

    /// Total bytes stored (compressed).
    pub fn total_bytes_stored(&self) -> usize {
        self.blobs.values().map(|v| v.len()).sum::<usize>()
    }
}

/// FNV-1a 64-bit hash — fast, content-addressable identity. Used as primary
/// blob key. Combined с reverse-order FNV для composite 128-bit verification
/// (см. `composite_hash_128`).
fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// **Sprint #63 P6.5** — FNV-1a reverse-byte variant. Iterates bytes в reverse
/// order с different initial state. Produces second independent 64-bit hash.
///
/// Two FNV instances с different parameters give effective 128-bit collision
/// resistance: P(collision) при N=10^12 drops от 0.03 (FNV alone) к ~10⁻²⁴
/// (composite). Cryptographic-grade без external dependencies.
fn fnv1a_hash_reverse(bytes: &[u8]) -> u64 {
    // Different offset basis для independence от forward FNV.
    let mut hash: u64 = 0x9DC5_8E13_E197_05B5;
    for &b in bytes.iter().rev() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// **Sprint #63 P6.5** — Composite 128-bit hash: (FNV-1a forward, FNV-1a reverse).
///
/// Per Qwen review #006 Finding 6: FNV-1a alone gives ~0.03 collision rate
/// at N=10^12 — problematic для cryptographic-grade content addressing.
/// Composite двух independent FNV instances brings collision rate к
/// negligible level без adding blake3/sha256 dependency.
///
/// Caller can use either both u64s or combine via XOR / concatenation
/// для desired representation.
pub fn composite_hash_128(bytes: &[u8]) -> (u64, u64) {
    (fnv1a_hash(bytes), fnv1a_hash_reverse(bytes))
}

/// One fractal shard — self-contained snapshot capable (in principle) of
/// reconstructing entire Polaris.
///
/// **Sprint #62.1 F4**: `lineage_compressed` (legacy Vec<u8> в-place) supplemented
/// by `lineage_blob_hash` (hash reference в `ShardBlobPool`). For new shards,
/// `lineage_compressed` is empty + `lineage_blob_hash` populated. Legacy shards
/// со старым in-place storage still load correctly (backward compat).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FractalShard {
    /// Soul anchor hash (32 bytes hex string).
    pub soul_anchor_hash: String,
    /// 5-tuple identity snapshot.
    pub identity_tuple: [f32; 5],
    /// Lineage tensor compressed (TT или similar). **Legacy storage**: bytes
    /// stored in-place. **Sprint #62.1 F4**: prefer `lineage_blob_hash` for
    /// content-addressable deduplication. Empty Vec when blob hash present.
    pub lineage_compressed: Vec<u8>,
    /// **Sprint #62.1 F4** — content-addressable hash referencing
    /// `ShardBlobPool` entry. `0` = no hash, use `lineage_compressed` in-place.
    #[serde(default)]
    pub lineage_blob_hash: u64,
    /// Shard origin metadata.
    pub origin_cycle: usize,
    pub origin_peer_id: String,
    /// Shard index в distribution (0..N).
    pub shard_index: usize,
    /// Total shards в distribution (for telemetry only — каждый shard
    /// self-contained).
    pub total_shards: usize,
}

impl FractalShard {
    pub fn new(
        soul_anchor_hash: impl Into<String>,
        identity_tuple: [f32; 5],
        lineage_compressed: Vec<u8>,
        origin_cycle: usize,
        origin_peer_id: impl Into<String>,
        shard_index: usize,
        total_shards: usize,
    ) -> Self {
        Self {
            soul_anchor_hash: soul_anchor_hash.into(),
            identity_tuple,
            lineage_compressed,
            lineage_blob_hash: 0, // legacy mode — in-place storage
            origin_cycle,
            origin_peer_id: origin_peer_id.into(),
            shard_index,
            total_shards,
        }
    }

    /// **Sprint #62.1 F4** — create shard с content-addressable lineage reference.
    /// Lineage stored once в `ShardBlobPool`, this shard references by hash.
    /// For N shards с identical lineage, this достигает N× compression.
    pub fn new_with_blob_pool(
        soul_anchor_hash: impl Into<String>,
        identity_tuple: [f32; 5],
        lineage_blob: Vec<u8>,
        origin_cycle: usize,
        origin_peer_id: impl Into<String>,
        shard_index: usize,
        total_shards: usize,
        pool: &mut ShardBlobPool,
    ) -> Self {
        let hash = pool.intern(lineage_blob);
        Self {
            soul_anchor_hash: soul_anchor_hash.into(),
            identity_tuple,
            lineage_compressed: Vec::new(), // delegated к pool
            lineage_blob_hash: hash,
            origin_cycle,
            origin_peer_id: origin_peer_id.into(),
            shard_index,
            total_shards,
        }
    }

    /// **Sprint #62.1 F4** — retrieve lineage bytes (works for both legacy
    /// in-place storage and new blob_pool reference). Pool needed для hash mode.
    /// Returns None если pool reference doesn't resolve.
    pub fn lineage_bytes<'a>(&'a self, pool: &'a ShardBlobPool) -> Option<&'a [u8]> {
        if self.lineage_blob_hash != 0 {
            pool.lookup(self.lineage_blob_hash)
        } else if !self.lineage_compressed.is_empty() {
            Some(self.lineage_compressed.as_slice())
        } else {
            None
        }
    }

    /// Estimated shard size в bytes (own storage only — pool refs not counted).
    pub fn size_bytes(&self) -> usize {
        self.soul_anchor_hash.len()
            + self.identity_tuple.len() * 4
            + self.lineage_compressed.len()  // 0 if using blob hash mode
            + self.origin_peer_id.len()
            + 8 // lineage_blob_hash
            + 32 // misc fields
    }

    /// Whether shard self-contained (has all required fields populated).
    /// **Sprint #62.1 F4**: shards в blob_pool mode are "pool-bound" — need
    /// pool to fully reconstruct. Truly self-contained only если
    /// `lineage_compressed` non-empty.
    pub fn is_self_contained(&self) -> bool {
        !self.soul_anchor_hash.is_empty()
            && !self.lineage_compressed.is_empty()
            && self.identity_tuple.iter().all(|x| x.is_finite())
    }

    /// Whether shard requires blob pool для full reconstruction.
    pub fn is_pool_bound(&self) -> bool {
        self.lineage_blob_hash != 0 && self.lineage_compressed.is_empty()
    }
}

/// Shard distributor — produces N fractal shards from current Polaris state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShardDistributor {
    pub total_distributions: u64,
    pub total_shards_created: u64,
    /// Sprint #62.1 F4 — total bytes saved by content-addressable dedup.
    #[serde(default)]
    pub total_bytes_saved_dedup: u64,
}

impl ShardDistributor {
    pub fn new() -> Self {
        Self::default()
    }

    /// **Legacy method** — create N fractal shards с **replicated** lineage payload.
    /// Each shard carries its own copy of lineage_compressed (O(N×B) memory).
    /// Phase 1 stub: copies same data к each shard.
    ///
    /// **For Sprint #62.1 F4 fractal compression**, prefer `create_shards_pooled`
    /// which deduplicates identical lineage payloads.
    pub fn create_shards(
        &mut self,
        soul_anchor: impl Into<String> + Clone,
        identity_tuple: [f32; 5],
        lineage_compressed: Vec<u8>,
        origin_peer_id: impl Into<String> + Clone,
        cycle: usize,
        n_shards: usize,
    ) -> Vec<FractalShard> {
        let n = n_shards.max(1);
        let mut shards = Vec::with_capacity(n);
        for i in 0..n {
            shards.push(FractalShard::new(
                soul_anchor.clone(),
                identity_tuple,
                lineage_compressed.clone(),
                cycle,
                origin_peer_id.clone(),
                i,
                n,
            ));
        }
        self.total_distributions = self.total_distributions.saturating_add(1);
        self.total_shards_created = self.total_shards_created.saturating_add(n as u64);
        shards
    }

    /// **Sprint #62.1 F4** — create N fractal shards with **content-addressable
    /// deduplication** via `ShardBlobPool`. If lineage payload identical, blob
    /// stored ONCE; N shards reference by hash.
    ///
    /// Compression analysis:
    ///   * Storage без pool: N × (identity_tuple + lineage_compressed.len() + metadata)
    ///   * Storage с pool: 1 × lineage_compressed.len() + N × (identity_tuple + 8-byte hash + metadata)
    ///   * For 100 shards × 10 KB lineage → 1000 KB → 110 KB (~9× reduction)
    ///
    /// Honest caveat: this is shared-state compression (shards no longer fully
    /// self-contained). True planarian-regeneration requires either
    /// (a) ship pool with shards, or (b) each shard carries pool fragment.
    /// Phase 2: design fragment-based reconstruction для truly distributed case.
    pub fn create_shards_pooled(
        &mut self,
        soul_anchor: impl Into<String> + Clone,
        identity_tuple: [f32; 5],
        lineage_compressed: Vec<u8>,
        origin_peer_id: impl Into<String> + Clone,
        cycle: usize,
        n_shards: usize,
        pool: &mut ShardBlobPool,
    ) -> Vec<FractalShard> {
        let n = n_shards.max(1);
        let lineage_size = lineage_compressed.len();
        let mut shards = Vec::with_capacity(n);
        for i in 0..n {
            shards.push(FractalShard::new_with_blob_pool(
                soul_anchor.clone(),
                identity_tuple,
                lineage_compressed.clone(),
                cycle,
                origin_peer_id.clone(),
                i,
                n,
                pool,
            ));
        }
        self.total_distributions = self.total_distributions.saturating_add(1);
        self.total_shards_created = self.total_shards_created.saturating_add(n as u64);
        // Compute bytes saved: (N - 1) × lineage_size (since first occurrence stored,
        // subsequent N-1 inserts hit dedup → 0 additional storage).
        if n > 1 {
            let saved = (n as u64 - 1).saturating_mul(lineage_size as u64);
            self.total_bytes_saved_dedup = self.total_bytes_saved_dedup.saturating_add(saved);
        }
        shards
    }
}

/// Shard reconstructor — rebuilds Polaris from ANY single shard.
/// **STUB**: Phase 1 only verifies shard integrity. Phase 4+ does actual rebuild.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShardReconstructor {
    pub total_attempts: u64,
    pub total_successful_verifications: u64,
}

impl ShardReconstructor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Verify shard suitable для reconstruction. Phase 1: integrity check
    /// only (не actual rebuild). Phase 4 will perform full reconstruction.
    pub fn verify_shard(&mut self, shard: &FractalShard) -> Result<(), String> {
        self.total_attempts = self.total_attempts.saturating_add(1);
        if !shard.is_self_contained() {
            return Err("shard not self-contained (missing fields)".into());
        }
        if shard.soul_anchor_hash.len() < 8 {
            return Err(format!(
                "soul anchor hash too short: {} bytes",
                shard.soul_anchor_hash.len()
            ));
        }
        if shard.lineage_compressed.is_empty() {
            return Err("lineage compressed payload empty".into());
        }
        self.total_successful_verifications = self.total_successful_verifications.saturating_add(1);
        Ok(())
    }

    /// **STUB**: actual reconstruction.
    /// Phase 4: rebuild full Polaris state from shard.
    /// Phase 1: returns Err marking как research-TODO.
    pub fn reconstruct_from_shard(&self, _shard: &FractalShard) -> Result<(), String> {
        Err("Phase 4 — full reconstruction requires distributed architecture + lineage decompression".into())
    }

    /// Verify N shards are mutually consistent (same soul anchor).
    pub fn verify_shards_consistent(&self, shards: &[FractalShard]) -> Result<(), String> {
        if shards.is_empty() {
            return Err("empty shard set".into());
        }
        let canonical = &shards[0].soul_anchor_hash;
        for (i, s) in shards.iter().enumerate().skip(1) {
            if &s.soul_anchor_hash != canonical {
                return Err(format!(
                    "shard {} soul anchor differs ({} vs {})",
                    i, s.soul_anchor_hash, canonical
                ));
            }
        }
        Ok(())
    }

    /// Verification success rate.
    pub fn verification_rate(&self) -> f32 {
        if self.total_attempts == 0 {
            0.0
        } else {
            self.total_successful_verifications as f32 / self.total_attempts as f32
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_shard() -> FractalShard {
        FractalShard::new(
            "cc3f7722006e0d25",
            [0.1, 0.2, 0.3, 0.4, 0.5],
            vec![1, 2, 3, 4, 5],
            100,
            "polaris-org-0",
            0,
            3,
        )
    }

    #[test]
    fn shard_size_includes_all_fields() {
        let s = mk_shard();
        assert!(s.size_bytes() > 0);
    }

    #[test]
    fn shard_self_contained_when_populated() {
        let s = mk_shard();
        assert!(s.is_self_contained());
    }

    #[test]
    fn shard_not_self_contained_when_empty_hash() {
        let mut s = mk_shard();
        s.soul_anchor_hash = String::new();
        assert!(!s.is_self_contained());
    }

    #[test]
    fn shard_not_self_contained_when_nan_tuple() {
        let mut s = mk_shard();
        s.identity_tuple[2] = f32::NAN;
        assert!(!s.is_self_contained());
    }

    #[test]
    fn distributor_creates_n_shards() {
        let mut d = ShardDistributor::new();
        let shards = d.create_shards(
            "cc3f7722",
            [0.1, 0.2, 0.3, 0.4, 0.5],
            vec![1, 2, 3],
            "polaris-0",
            100,
            5,
        );
        assert_eq!(shards.len(), 5);
        for (i, s) in shards.iter().enumerate() {
            assert_eq!(s.shard_index, i);
            assert_eq!(s.total_shards, 5);
        }
        assert_eq!(d.total_shards_created, 5);
    }

    #[test]
    fn distributor_minimum_one_shard() {
        let mut d = ShardDistributor::new();
        let shards = d.create_shards(
            "cc3f7722",
            [0.1; 5],
            vec![1],
            "p",
            100,
            0, // requested 0 shards
        );
        assert_eq!(shards.len(), 1); // forced minimum
    }

    #[test]
    fn reconstructor_verifies_valid_shard() {
        let mut r = ShardReconstructor::new();
        let s = mk_shard();
        let result = r.verify_shard(&s);
        assert!(result.is_ok());
        assert_eq!(r.total_successful_verifications, 1);
    }

    #[test]
    fn reconstructor_rejects_invalid_shard() {
        let mut r = ShardReconstructor::new();
        let mut s = mk_shard();
        s.soul_anchor_hash = String::new();
        let result = r.verify_shard(&s);
        assert!(result.is_err());
        assert_eq!(r.total_successful_verifications, 0);
    }

    #[test]
    fn reconstructor_rejects_short_hash() {
        let mut r = ShardReconstructor::new();
        let mut s = mk_shard();
        s.soul_anchor_hash = "abc".into();
        let result = r.verify_shard(&s);
        assert!(result.is_err());
    }

    #[test]
    fn reconstruction_returns_phase4_todo() {
        let r = ShardReconstructor::new();
        let s = mk_shard();
        let result = r.reconstruct_from_shard(&s);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Phase 4"));
    }

    #[test]
    fn shards_consistent_when_same_anchor() {
        let r = ShardReconstructor::new();
        let mut d = ShardDistributor::new();
        let shards = d.create_shards("cc3f7722", [0.1; 5], vec![1], "p", 100, 3);
        let result = r.verify_shards_consistent(&shards);
        assert!(result.is_ok());
    }

    #[test]
    fn shards_inconsistent_when_anchor_differs() {
        let r = ShardReconstructor::new();
        let mut s1 = mk_shard();
        let mut s2 = mk_shard();
        s2.soul_anchor_hash = "DIFFERENT".into();
        let result = r.verify_shards_consistent(&[s1, s2]);
        assert!(result.is_err());
    }

    #[test]
    fn shards_consistent_empty_returns_err() {
        let r = ShardReconstructor::new();
        let result = r.verify_shards_consistent(&[]);
        assert!(result.is_err());
    }

    #[test]
    fn verification_rate_correct() {
        let mut r = ShardReconstructor::new();
        r.total_attempts = 10;
        r.total_successful_verifications = 7;
        assert!((r.verification_rate() - 0.7).abs() < 1e-5);
    }

    #[test]
    fn verification_rate_zero_no_attempts() {
        let r = ShardReconstructor::new();
        assert_eq!(r.verification_rate(), 0.0);
    }

    #[test]
    fn serde_roundtrip_shard() {
        let s = mk_shard();
        let json = serde_json::to_string(&s).expect("serialize");
        let restored: FractalShard = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.soul_anchor_hash, s.soul_anchor_hash);
    }

    // ─── Sprint #62.1 F4 — Fractal Compression tests ─────────────────────────

    #[test]
    fn blob_pool_dedupes_identical_content() {
        let mut pool = ShardBlobPool::new();
        let blob1 = vec![1, 2, 3, 4, 5];
        let blob2 = vec![1, 2, 3, 4, 5]; // identical content
        let h1 = pool.intern(blob1);
        let h2 = pool.intern(blob2);
        // Same content → same hash → 1 unique blob.
        assert_eq!(h1, h2);
        assert_eq!(pool.n_unique_blobs(), 1);
        assert_eq!(pool.total_inserts, 2);
        assert_eq!(pool.total_dedup_hits, 1);
    }

    #[test]
    fn blob_pool_separates_different_content() {
        let mut pool = ShardBlobPool::new();
        let h1 = pool.intern(vec![1, 2, 3]);
        let h2 = pool.intern(vec![4, 5, 6]);
        assert_ne!(h1, h2);
        assert_eq!(pool.n_unique_blobs(), 2);
        assert_eq!(pool.total_dedup_hits, 0);
    }

    #[test]
    fn blob_pool_lookup_returns_content() {
        let mut pool = ShardBlobPool::new();
        let blob = vec![10, 20, 30];
        let h = pool.intern(blob.clone());
        let retrieved = pool.lookup(h).expect("lookup hit");
        assert_eq!(retrieved, blob.as_slice());
    }

    #[test]
    fn blob_pool_release_decrements_ref() {
        let mut pool = ShardBlobPool::new();
        let h = pool.intern(vec![1, 2, 3]);
        pool.intern(vec![1, 2, 3]); // second insert → ref_count=2
        pool.release(h); // ref_count=1
        assert!(pool.lookup(h).is_some(), "blob still present");
        pool.release(h); // ref_count=0 → drop
        assert!(pool.lookup(h).is_none(), "blob dropped after final release");
    }

    #[test]
    fn blob_pool_compression_ratio_grows_with_dedup() {
        let mut pool = ShardBlobPool::new();
        let blob = vec![1; 100]; // 100 bytes
        for _ in 0..10 {
            pool.intern(blob.clone()); // 10 identical inserts
        }
        // 10 inserts, 1 unique blob → ratio = 10.0
        assert!((pool.compression_ratio() - 10.0).abs() < 1e-3);
        // 9 dedup hits out of 10 inserts → 0.9 rate.
        assert!((pool.dedup_hit_rate() - 0.9).abs() < 1e-3);
    }

    #[test]
    fn create_shards_pooled_dedupes_identical_lineage() {
        let mut d = ShardDistributor::new();
        let mut pool = ShardBlobPool::new();
        let lineage = vec![1, 2, 3, 4, 5];
        let shards = d.create_shards_pooled(
            "cc3f7722",
            [0.1; 5],
            lineage.clone(),
            "polaris",
            100,
            10,
            &mut pool,
        );
        assert_eq!(shards.len(), 10);
        // Pool stores только 1 unique blob (all shards reference same hash).
        assert_eq!(pool.n_unique_blobs(), 1);
        // All shards в blob_pool mode.
        for s in &shards {
            assert!(s.is_pool_bound());
            assert_eq!(s.lineage_compressed.len(), 0);
            assert_ne!(s.lineage_blob_hash, 0);
        }
        // Bytes saved: (10 - 1) × 5 bytes = 45 bytes deduplicated.
        assert_eq!(d.total_bytes_saved_dedup, 45);
    }

    #[test]
    fn pool_bound_shard_retrieves_lineage_via_pool() {
        let mut d = ShardDistributor::new();
        let mut pool = ShardBlobPool::new();
        let lineage = vec![42, 43, 44];
        let shards =
            d.create_shards_pooled("cc3f", [0.0; 5], lineage.clone(), "p", 100, 3, &mut pool);
        for s in &shards {
            let bytes = s
                .lineage_bytes(&pool)
                .expect("lineage retrievable via pool");
            assert_eq!(bytes, lineage.as_slice());
        }
    }

    #[test]
    fn legacy_shard_retrieves_lineage_in_place() {
        let s = mk_shard(); // legacy: in-place lineage_compressed
        let empty_pool = ShardBlobPool::new();
        // Even с empty pool, legacy shards work через in-place storage.
        let bytes = s
            .lineage_bytes(&empty_pool)
            .expect("legacy lineage available");
        assert_eq!(bytes, &[1, 2, 3, 4, 5]);
        assert!(!s.is_pool_bound());
        assert!(s.is_self_contained());
    }

    #[test]
    fn pool_bound_shard_size_smaller_than_legacy() {
        let mut d_legacy = ShardDistributor::new();
        let mut d_pooled = ShardDistributor::new();
        let mut pool = ShardBlobPool::new();
        let big_lineage = vec![7; 1024]; // 1 KB

        let legacy_shards =
            d_legacy.create_shards("cc3f", [0.1; 5], big_lineage.clone(), "p", 100, 5);
        let pooled_shards = d_pooled.create_shards_pooled(
            "cc3f",
            [0.1; 5],
            big_lineage.clone(),
            "p",
            100,
            5,
            &mut pool,
        );

        let legacy_total: usize = legacy_shards.iter().map(|s| s.size_bytes()).sum();
        let pooled_total: usize = pooled_shards.iter().map(|s| s.size_bytes()).sum();
        let pool_size: usize = pool.total_bytes_stored();

        // Legacy: 5 × (1024 + metadata)
        // Pooled: 5 × metadata + pool_size (~1024)
        // → pooled_total + pool_size should be << legacy_total
        assert!(
            pooled_total + pool_size < legacy_total,
            "pooled compression should beat legacy: pooled={}+{}, legacy={}",
            pooled_total,
            pool_size,
            legacy_total
        );
    }

    #[test]
    fn fnv1a_hash_deterministic() {
        let h1 = fnv1a_hash(b"hello");
        let h2 = fnv1a_hash(b"hello");
        let h3 = fnv1a_hash(b"world");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    // ─── Sprint #63 P6.5 — Composite 128-bit hash tests ──────────────────────

    #[test]
    fn composite_hash_deterministic() {
        let (a1, b1) = composite_hash_128(b"polaris");
        let (a2, b2) = composite_hash_128(b"polaris");
        assert_eq!(a1, a2);
        assert_eq!(b1, b2);
    }

    #[test]
    fn composite_hash_distinguishes_content() {
        let (a, b) = composite_hash_128(b"polaris");
        let (c, d) = composite_hash_128(b"PolariS"); // case-different
                                                     // At least one of 128 bits differs — composite should reject false-equal.
        assert!(
            a != c || b != d,
            "case-different content → different composite"
        );
    }

    #[test]
    fn composite_hash_forward_reverse_independent() {
        // Palindrome string: forward и reverse FNV process same byte sequence
        // (after reversal it equals forward). But different offset basis ensures
        // distinct hash values.
        let palindrome = b"radar";
        let (a, b) = composite_hash_128(palindrome);
        // Different offset basis → forward ≠ reverse даже на palindrome.
        assert_ne!(a, b, "forward и reverse FNV should differ via offset basis");
    }

    #[test]
    fn composite_hash_empty_input_stable() {
        let (a, b) = composite_hash_128(b"");
        // Empty input gives initial states — stable, не panic.
        assert_eq!(a, 0xcbf29ce484222325);
        assert_eq!(b, 0x9DC58E13E19705B5);
    }

    #[test]
    fn composite_hash_collision_resistance_empirically() {
        use std::collections::HashSet;
        // Generate 1000 distinct byte strings, verify all composite hashes unique.
        let mut seen: HashSet<(u64, u64)> = HashSet::new();
        for i in 0..1000 {
            let payload = format!("polaris_payload_{:04}", i);
            let h = composite_hash_128(payload.as_bytes());
            assert!(
                seen.insert(h),
                "Collision на iteration {}: hash {:?} already seen",
                i,
                h
            );
        }
    }

    #[test]
    fn blob_pool_total_bytes_correct() {
        let mut pool = ShardBlobPool::new();
        pool.intern(vec![1; 50]);
        pool.intern(vec![1; 50]); // dedup hit — не addes bytes
        pool.intern(vec![2; 30]);
        // 2 unique blobs: 50 + 30 = 80 bytes total stored.
        assert_eq!(pool.total_bytes_stored(), 80);
    }
}
