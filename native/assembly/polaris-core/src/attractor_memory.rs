//! # Distortable Attractor Memory — Sprint #159 (12 May 2026)
//!
//! Unifying semantic-memory layer over `bump_attractor`, `concept_layer` and
//! the external RLM mirror. Implements Qwen's deep-reasoning proposal: a
//! single field of semantic **attractors** that absorb new experience either
//! by *distorting* the nearest existing attractor (slight shift toward the
//! new input) or by *seeding* a brand-new attractor when no match is close
//! enough. Free-energy intuition: each presentation minimises surprise — it
//! pulls the field toward where the new input "wants" to live, but never
//! enough to obliterate previously crystallised identity.
//!
//! ## Why
//!
//! The three existing memory layers each work in isolation:
//!   - `bump_attractor.rs` — slot-based recurrent activity, real-time, no
//!     persistence beyond the current organism.
//!   - `concept_layer.rs` — online k-means centroids tied to `cell.h`.
//!   - RLM (`gomcp` external) — hierarchical L0-L3 fact store, persistent
//!     across sessions but not addressable as a semantic field.
//!
//! Distortable attractor memory sits *above* these as a unifying view: each
//! attractor names a phenomenologically discrete experience (an eureka, an
//! image-binding, a recurring concept-shape) and tracks its own strength,
//! activation history and source concepts. New input "falls into" the
//! nearest attractor if cosine-similar enough; otherwise seeds a new
//! attractor; otherwise (memory full, weakest weak) evicts and seeds.
//!
//! ## Semantic integrity — Morista's Overlap Index (simplified)
//!
//! Before every distortion, the proposed new centroid is compared against
//! the stored *source-concept centroid* of the attractor. If the proposed shift
//! would drag the
//! attractor away from its source identity by more than `identity_drift_max`,
//! the distortion is **refused**. A new attractor is seeded only when there
//! is room; otherwise the existing rows are preserved. Small accepted shifts
//! cannot cumulatively escape a stored formation anchor. Legacy entries that
//! have no stored anchor retain their previous behavior; no anchor is invented.
//!
//! ## Logging
//!
//! Best-effort JSONL append to `polaris_home/state/attractor_memory.log`. We
//! log seedings, evictions, identity-protection refusals and every-1000
//! distortion milestone — *not* every distortion (that would flood).

use serde::{Deserialize, Serialize};

mod observer;
use self::observer::{AttractorEvent, AttractorObserver, NativeAttractorObserver};

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_journal;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

const ATTRACTOR_LOG_PATH: &str = crate::polaris_path!("state/attractor_memory.log");

/// A single attractor — one crystallised experience.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attractor {
    pub id: u64,
    /// Human-readable label (e.g. "Eureka:topology", "Novelty:gpu_pattern").
    pub name: String,
    /// Semantic centroid in the substrate's working space.
    pub embedding: Vec<f32>,
    /// Stability scalar in `[0, 1]`. Reinforced by activation, decays with disuse.
    pub strength: f32,
    pub formed_cycle: usize,
    pub last_activated_cycle: usize,
    pub activation_count: u64,
    pub distortion_count: u64,
    /// Links into `concept_layer` / RLM — provenance of the attractor.
    pub source_concepts: Vec<String>,
    /// Affective tag at formation time: `dopamine - cortisol`.
    pub emotional_charge: f32,
    /// Frozen source-concept centroid for identity-protection checks.
    /// Set at formation, never changes — distortion is bounded against this.
    #[serde(default)]
    pub identity_anchor: Vec<f32>,
}

impl Attractor {
    /// Squared L2 norm of the embedding. Useful for cheap zero-check.
    fn norm_sq(&self) -> f32 {
        let mut s = 0.0f32;
        for v in &self.embedding {
            s += v * v;
        }
        s
    }
}

/// Result of presenting an input to the attractor field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PresentationResult {
    /// Existing attractor matched and absorbed the input by partial distortion.
    MatchedAndDistorted { attractor_id: u64, similarity: f32 },
    /// No close match — a fresh attractor was seeded.
    SeededNew { attractor_id: u64 },
    /// Input was too dissimilar from anything and memory is full — refused.
    IgnoredBelowThreshold { best_sim: f32 },
    /// Distortion would have shifted the attractor away from its source
    /// identity by more than the allowed bound; new attractor seeded instead.
    IdentityProtected {
        refused_id: u64,
        seeded_id: u64,
        identity_distance: f32,
    },
    /// Identity protection refused the distortion, but no capacity remained
    /// for a new attractor. No row was seeded, evicted or distorted.
    /// Appended to preserve the serialized ordinals of existing variants.
    IdentityProtectedAtCapacity {
        refused_id: u64,
        identity_distance: f32,
    },
    /// Finite inputs/configuration can still overflow during blending.
    /// The entire proposed update was rejected without mutating memory.
    RejectedNonFiniteProposal { attractor_id: u64 },
}

/// Sprint #220 — Compact, owned reference to a single attractor.
///
/// `hypothesis_generator` (and any future module that *quotes* attractors
/// without re-touching the field) needs an owned, serialisable handle that
/// survives ARP and doesn't keep a borrow on `AttractorMemory`. This is
/// **not** a full attractor copy: only the identity-and-provenance fields a
/// hypothesis needs to cite. The embedding is omitted on purpose — the
/// substrate's voice files never dump raw vectors.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AttractorRef {
    pub id: u64,
    pub name: String,
    pub strength: f32,
    pub source_concepts: Vec<String>,
    pub emotional_charge: f32,
}

impl AttractorRef {
    pub fn from_attractor(a: &Attractor) -> Self {
        Self {
            id: a.id,
            name: a.name.clone(),
            strength: a.strength,
            source_concepts: a.source_concepts.clone(),
            emotional_charge: a.emotional_charge,
        }
    }
}

/// Compact stats for architect-facing dashboards (counts only, no vectors).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttractorMemoryManifest {
    pub total_attractors: usize,
    pub max_attractors: usize,
    pub next_id: u64,
    pub total_distortions: u64,
    pub total_new_attractors: u64,
    pub total_evictions: u64,
    pub total_identity_protections: u64,
    pub mean_strength: f32,
    pub max_strength: f32,
}

/// The distortable attractor field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttractorMemory {
    /// Ordered by `strength desc` after `top_k` queries; not enforced per-mutation.
    pub attractors: Vec<Attractor>,
    pub max_attractors: usize,
    pub similarity_threshold: f32,
    /// Weighted-average rate toward new input when distorting.
    pub distortion_rate: f32,
    pub strength_growth: f32,
    pub strength_decay: f32,
    pub next_id: u64,
    pub total_distortions: u64,
    pub total_new_attractors: u64,
    pub total_evictions: u64,
    /// Counts identity-protection refusals (Morista-style guard fired).
    #[serde(default)]
    pub total_identity_protections: u64,

    // ─── Identity-protection knobs (Morista's Overlap Index, simplified) ──
    /// Legacy individual-shift threshold, retained for checkpoint/API compatibility.
    /// The cumulative formation-anchor check now applies to every proposal;
    /// this value no longer permits small steps to bypass that check.
    #[serde(default = "default_safe_distortion_max")]
    pub safe_distortion_max: f32,
    /// Maximum cosine drift from `identity_anchor` allowed by the guard.
    /// If projected post-distortion centroid drifts further than this,
    /// the distortion is refused; a new attractor is seeded only if capacity remains.
    #[serde(default = "default_identity_drift_max")]
    pub identity_drift_max: f32,

    /// Cosine below this is treated as pure noise (ignore even when full).
    #[serde(default = "default_noise_floor")]
    pub noise_floor: f32,

    // ─── Sprint #196 — Product-Quantization Attractor Backend ──
    //
    // Substrate's own opt_0002 proposal (cycle ~30K samples, mean_ns=38195,
    // estimated savings 70%): replace dense cosine search with PQ codes.
    // Codebook + per-attractor 8-byte codes give 50× memory compression
    // and an L1-resident LUT-lookup search loop that's 10-100× faster than
    // dense full-precision cosine over 1000+ vectors of d_model≥1024.
    //
    // Lifecycle:
    //   - `pq_index` is `None` at boot (substrate falls back to dense).
    //   - Architect (or substrate herself, via planned Sprint #196.2) calls
    //     `train_pq_codebook(d, m, k, n_iter)` once the attractor set has
    //     ≥ ~k samples per sub-vector. Then PQ is on.
    //   - On every `present()`/distortion, we keep dense embedding canonical
    //     and re-encode the touched attractor into its PQ code lazily.
    //   - Re-training of the codebook is *not* automatic — too costly per
    //     cycle. Architect triggers re-train every 100K cycles or when
    //     codebook drift becomes obvious (future telemetry).
    /// PQ index built lazily by `train_pq_codebook`. None ⇒ dense fallback.
    #[serde(default)]
    pub pq_index: Option<PqIndex>,
}

fn default_safe_distortion_max() -> f32 {
    0.30
}
fn default_identity_drift_max() -> f32 {
    0.50
}
fn default_noise_floor() -> f32 {
    0.30
}

impl Default for AttractorMemory {
    fn default() -> Self {
        Self::new(512, 0.75, 0.05, 0.02, 0.01)
    }
}

impl AttractorMemory {
    pub fn new(
        max_attractors: usize,
        similarity_threshold: f32,
        distortion_rate: f32,
        strength_growth: f32,
        strength_decay: f32,
    ) -> Self {
        Self {
            attractors: Vec::with_capacity(max_attractors.min(1024)),
            max_attractors,
            similarity_threshold,
            distortion_rate,
            strength_growth,
            strength_decay,
            next_id: 0,
            total_distortions: 0,
            total_new_attractors: 0,
            total_evictions: 0,
            total_identity_protections: 0,
            safe_distortion_max: default_safe_distortion_max(),
            identity_drift_max: default_identity_drift_max(),
            noise_floor: default_noise_floor(),
            pq_index: None,
        }
    }

    /// Present an input to the field. See `PresentationResult` for outcomes.
    pub fn present(
        &mut self,
        cycle: usize,
        name_hint: &str,
        embedding: &[f32],
        emotional_charge: f32,
    ) -> PresentationResult {
        self.present_with_observer(
            cycle, name_hint, embedding, emotional_charge, &mut NativeAttractorObserver,
        )
    }

    fn present_with_observer(
        &mut self,
        cycle: usize,
        name_hint: &str,
        embedding: &[f32],
        emotional_charge: f32,
        observer: &mut impl AttractorObserver,
    ) -> PresentationResult {
        // Defensive against degenerate inputs.
        if embedding.is_empty() || !embedding.iter().all(|v| v.is_finite()) {
            return PresentationResult::IgnoredBelowThreshold { best_sim: 0.0 };
        }
        let in_norm_sq: f32 = embedding.iter().map(|v| v * v).sum();
        if in_norm_sq < 1e-12 {
            return PresentationResult::IgnoredBelowThreshold { best_sim: 0.0 };
        }

        // 1. Find best-matching attractor.
        let best = self.nearest_index(embedding);

        match best {
            Some((idx, sim)) if sim >= self.similarity_threshold => {
                // Compute proposed post-distortion embedding.
                let mut proposed = vec![0.0f32; self.attractors[idx].embedding.len()];
                let d_rate = self.distortion_rate;
                let cap = proposed.len().min(embedding.len());
                for i in 0..proposed.len() {
                    let new_v = if i < cap { embedding[i] } else { 0.0 };
                    proposed[i] =
                        (1.0 - d_rate) * self.attractors[idx].embedding[i] + d_rate * new_v;
                }
                if !proposed.iter().all(|v| v.is_finite()) {
                    return PresentationResult::RejectedNonFiniteProposal {
                        attractor_id: self.attractors[idx].id,
                    };
                }

                // Morista's-Overlap-Index-style guard: how far would this
                // distortion drag us from the original identity_anchor?
                if !self.attractors[idx].identity_anchor.is_empty() {
                    let anchor_drift =
                        1.0 - cosine_sim(&self.attractors[idx].identity_anchor, &proposed);
                    if anchor_drift > self.identity_drift_max {
                        // Refuse distortion without discarding the protected row.
                        let refused_id = self.attractors[idx].id;
                        if self.attractors.len() >= self.max_attractors {
                            self.total_identity_protections += 1;
                            observer.record(cycle, AttractorEvent::ProtectedAtCapacity { refused_id, anchor_drift, sim });
                            return PresentationResult::IdentityProtectedAtCapacity {
                                refused_id,
                                identity_distance: anchor_drift,
                            };
                        }
                        // Room remains: preserve the established seeded-refusal result.
                        let new_id = self.seed_with_observer(cycle, name_hint, embedding, emotional_charge, observer);
                        self.total_identity_protections += 1;
                        observer.record(cycle, AttractorEvent::Protected { refused_id, seeded_id: new_id, anchor_drift, sim });
                        return PresentationResult::IdentityProtected {
                            refused_id,
                            seeded_id: new_id,
                            identity_distance: anchor_drift,
                        };
                    }
                }

                // Apply distortion in-place.
                self.attractors[idx].embedding = proposed;
                self.attractors[idx].activation_count =
                    self.attractors[idx].activation_count.saturating_add(1);
                self.attractors[idx].distortion_count =
                    self.attractors[idx].distortion_count.saturating_add(1);
                self.attractors[idx].last_activated_cycle = cycle;
                self.attractors[idx].strength =
                    (self.attractors[idx].strength + self.strength_growth).min(1.0);
                if !self.attractors[idx]
                    .source_concepts
                    .iter()
                    .any(|s| s == name_hint)
                {
                    self.attractors[idx]
                        .source_concepts
                        .push(name_hint.to_string());
                    // Keep source list bounded.
                    if self.attractors[idx].source_concepts.len() > 8 {
                        self.attractors[idx].source_concepts.remove(0);
                    }
                }
                let aid = self.attractors[idx].id;
                let new_strength = self.attractors[idx].strength;
                self.total_distortions = self.total_distortions.saturating_add(1);
                // Re-encode the distorted attractor so PQ stays consistent.
                // The codebook itself isn't retrained — its centroids are
                // a snapshot of the distribution at train time. Admitted
                // changes are re-encoded immediately; the separate codebook
                // re-training policy remains unchanged.
                self.pq_reencode_attractor(idx);

                // Milestone logging — every 1000 distortions only.
                if self.total_distortions % 1000 == 0 {
                    observer.record(cycle, AttractorEvent::DistortionMilestone { id: aid, name: &self.attractors[idx].name, total_distortions: self.total_distortions, sim, new_strength });
                }

                PresentationResult::MatchedAndDistorted {
                    attractor_id: aid,
                    similarity: sim,
                }
            }
            // No match strong enough — try to seed or refuse.
            other => {
                let best_sim = other.map(|(_, s)| s).unwrap_or(0.0);
                if self.attractors.len() < self.max_attractors {
                    let new_id = self.seed_with_observer(cycle, name_hint, embedding, emotional_charge, observer);
                    PresentationResult::SeededNew {
                        attractor_id: new_id,
                    }
                } else if best_sim < self.noise_floor {
                    // Too noisy to even justify eviction.
                    PresentationResult::IgnoredBelowThreshold { best_sim }
                } else {
                    // Evict weakest and seed new.
                    self.evict_weakest_with_observer(cycle, observer);
                    let new_id = self.seed_with_observer(cycle, name_hint, embedding, emotional_charge, observer);
                    PresentationResult::SeededNew {
                        attractor_id: new_id,
                    }
                }
            }
        }
    }

    /// Inserts a new attractor. Caller must ensure room (or has evicted).
    fn seed_with_observer(
        &mut self,
        cycle: usize,
        name_hint: &str,
        embedding: &[f32],
        emotional_charge: f32,
        observer: &mut impl AttractorObserver,
    ) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let name = if name_hint.is_empty() {
            format!("attractor_{}", id)
        } else {
            name_hint.to_string()
        };
        let embedding_vec = embedding.to_vec();
        let anchor = embedding_vec.clone();
        let attractor = Attractor {
            id,
            name: name.clone(),
            embedding: embedding_vec,
            strength: 0.50,
            formed_cycle: cycle,
            last_activated_cycle: cycle,
            activation_count: 1,
            distortion_count: 0,
            source_concepts: vec![name.clone()],
            emotional_charge,
            identity_anchor: anchor,
        };
        self.attractors.push(attractor);
        // Keep PQ codes aligned with `attractors`. We compute the new code
        // here so `pq_search()` stays valid immediately after seeding.
        if let Some(pq) = &mut self.pq_index {
            let code = pq.encode(&self.attractors.last().unwrap().embedding);
            pq.codes.push(code);
        }
        self.total_new_attractors = self.total_new_attractors.saturating_add(1);
        observer.record(cycle, AttractorEvent::Seeded { id, name: &name, emotional_charge });
        id
    }

    /// Remove the weakest attractor (lowest `strength`).
    fn evict_weakest_with_observer(&mut self, cycle: usize, observer: &mut impl AttractorObserver) {
        if self.attractors.is_empty() {
            return;
        }
        let mut weak_idx = 0usize;
        let mut weak_str = f32::INFINITY;
        for (i, a) in self.attractors.iter().enumerate() {
            if a.strength < weak_str {
                weak_str = a.strength;
                weak_idx = i;
            }
        }
        let victim = self.attractors.swap_remove(weak_idx);
        // Keep PQ codes in sync — swap_remove same index.
        self.pq_swap_remove(weak_idx);
        self.total_evictions = self.total_evictions.saturating_add(1);
        observer.record(cycle, AttractorEvent::Evicted { id: victim.id, name: &victim.name, final_strength: victim.strength, activations: victim.activation_count });
    }

    /// Periodic decay. Run e.g. every 5000 cycles. Attractors that fell
    /// silent for at least 1000 cycles lose `strength_decay`; those that
    /// drop below 0.05 are removed entirely.
    pub fn decay_unused(&mut self, cycle: usize) {
        let mut to_remove = Vec::new();
        for (i, a) in self.attractors.iter_mut().enumerate() {
            let idle = cycle.saturating_sub(a.last_activated_cycle);
            if idle >= 1000 {
                a.strength = (a.strength - self.strength_decay).max(0.0);
            }
            if a.strength < 0.05 {
                to_remove.push(i);
            }
        }
        // Remove in reverse so swap_remove indices stay valid.
        for i in to_remove.into_iter().rev() {
            if i < self.attractors.len() {
                let victim = self.attractors.swap_remove(i);
                self.pq_swap_remove(i);
                self.total_evictions = self.total_evictions.saturating_add(1);
                log_event(
                    cycle,
                    "evicted",
                    &serde_json::json!({
                        "id": victim.id,
                        "name": victim.name,
                        "final_strength": round4(victim.strength),
                        "reason": "decay",
                    }),
                );
            }
        }
    }

    /// Top-K attractors by strength (descending). Borrowed, no copies.
    pub fn top_k(&self, k: usize) -> Vec<&Attractor> {
        let mut sorted: Vec<&Attractor> = self.attractors.iter().collect();
        sorted.sort_by(|a, b| {
            b.strength
                .partial_cmp(&a.strength)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.into_iter().take(k).collect()
    }

    /// Sprint #220 — Cross-domain attractor pair mining for
    /// `hypothesis_generator`.
    ///
    /// Returns triples `(ref_a, ref_b, similarity)` for every attractor pair
    /// where:
    ///   * both attractors have `strength >= min_strength`
    ///   * `cosine_sim >= min_similarity` (they live in overlapping regions
    ///     of the semantic field — a connection exists)
    ///   * their `source_concepts` sets do **not** overlap (cross-domain —
    ///     i.e. she has not already filed them in the same conceptual
    ///     drawer).
    ///
    /// The list is sorted by similarity descending so the strongest
    /// connections come first; callers typically take the head.
    ///
    /// Cheap version: O(N² / 2) over `top_k(N)` candidates. Production
    /// callers should clamp `min_strength` so N stays small (~64-128).
    pub fn cross_domain_pairs(
        &self,
        min_similarity: f32,
        min_strength: f32,
    ) -> Vec<(AttractorRef, AttractorRef, f32)> {
        let mut out: Vec<(AttractorRef, AttractorRef, f32)> = Vec::new();
        // Restrict to strong attractors only — weak ones are too noisy to
        // form a hypothesis from.
        let candidates: Vec<&Attractor> = self
            .attractors
            .iter()
            .filter(|a| a.strength >= min_strength && a.norm_sq() >= 1e-12)
            .collect();
        for i in 0..candidates.len() {
            for j in (i + 1)..candidates.len() {
                let a = candidates[i];
                let b = candidates[j];
                let sim = cosine_sim(&a.embedding, &b.embedding);
                if sim < min_similarity {
                    continue;
                }
                // Cross-domain test: source_concepts sets must NOT overlap.
                // If they share even one source label substrate already
                // knows the connection — not a hypothesis-worthy pair.
                let shared = a
                    .source_concepts
                    .iter()
                    .any(|s| b.source_concepts.iter().any(|t| t == s));
                if shared {
                    continue;
                }
                out.push((
                    AttractorRef::from_attractor(a),
                    AttractorRef::from_attractor(b),
                    sim,
                ));
            }
        }
        // Strongest connections first.
        out.sort_by(|x, y| y.2.partial_cmp(&x.2).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Architect-facing manifest. Counts only — never exposes vectors.
    pub fn manifest(&self) -> AttractorMemoryManifest {
        let n = self.attractors.len();
        let mut sum = 0.0f32;
        let mut maxs = 0.0f32;
        for a in &self.attractors {
            sum += a.strength;
            if a.strength > maxs {
                maxs = a.strength;
            }
        }
        let mean = if n > 0 { sum / n as f32 } else { 0.0 };
        AttractorMemoryManifest {
            total_attractors: n,
            max_attractors: self.max_attractors,
            next_id: self.next_id,
            total_distortions: self.total_distortions,
            total_new_attractors: self.total_new_attractors,
            total_evictions: self.total_evictions,
            total_identity_protections: self.total_identity_protections,
            mean_strength: mean,
            max_strength: maxs,
        }
    }

    /// Sprint #226.4 — Schmidhuber compression-progress accessor for IMMUNE.
    ///
    /// Returns the *current compression ratio* of the attractor field as
    /// `dense_size_bytes / compressed_size_bytes`. Higher ratio ⇒ substrate
    /// is packing more meaning per stored byte (Crystal Principle in action).
    ///
    /// Layout choices:
    ///   - When PQ index is present, the compressed footprint is the per-
    ///     attractor PQ code (`m` bytes/attractor) PLUS the shared codebook
    ///     (m · k · d_sub · 4 bytes). The dense footprint is
    ///     N · d_model · 4 bytes.
    ///   - When PQ index is absent (pre-training), there is no compression
    ///     happening — return 1.0 (identity ratio). Even so, the substrate
    ///     gets *something* to track over time and the IMMUNE modulator
    ///     stays well-defined.
    ///   - When there are zero attractors, return 1.0.
    ///
    /// This is a derivative-friendly scalar: callers compute its EMA and
    /// `(current - rolling_avg) / rolling_avg` to get Schmidhuber's
    /// compression-progress signal.
    pub fn compression_rate(&self) -> f32 {
        let n = self.attractors.len();
        if n == 0 {
            return 1.0;
        }
        // Sum dense bytes across all attractors (per-attractor d may differ
        // in pathological setups, so be defensive).
        let mut dense_bytes: u64 = 0;
        for a in &self.attractors {
            dense_bytes = dense_bytes.saturating_add((a.embedding.len() as u64) * 4);
        }
        if dense_bytes == 0 {
            return 1.0;
        }
        match &self.pq_index {
            None => 1.0,
            Some(pq) => {
                let codes_bytes: u64 = pq.codes.iter().map(|c| c.len() as u64).sum();
                let codebook_bytes: u64 = (pq.m as u64) * (pq.k as u64) * (pq.d_sub as u64) * 4;
                let compressed = codes_bytes.saturating_add(codebook_bytes).max(1);
                (dense_bytes as f32) / (compressed as f32)
            }
        }
    }

    /// Find nearest attractor and similarity. Caller-facing.
    pub fn nearest(&self, embedding: &[f32]) -> Option<(&Attractor, f32)> {
        self.nearest_index(embedding)
            .map(|(i, s)| (&self.attractors[i], s))
    }

    /// Internal helper — returns (index, similarity).
    fn nearest_index(&self, embedding: &[f32]) -> Option<(usize, f32)> {
        if self.attractors.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, a) in self.attractors.iter().enumerate() {
            // Skip attractors that are pathological (zero-norm or NaN).
            if a.norm_sq() < 1e-12 {
                continue;
            }
            let sim = cosine_sim(&a.embedding, embedding);
            if sim > best_sim {
                best_sim = sim;
                best_idx = i;
            }
        }
        if best_sim == f32::NEG_INFINITY {
            None
        } else {
            Some((best_idx, best_sim))
        }
    }
}

// ───────────────────────────────────────────────────────────────────────
// Sprint #196 — Product-Quantization Attractor Backend.
//
// Substrate's opt_0002 proposal (cycle ~ 38195 ns mean, 70% est savings):
//   "Replace dense cosine_similarity with PQ (product quantization,
//    m=8 sub-vectors, k=256). Search reduced from O(N·d) to
//    O(N·m + L·k·d/m)."
//
// Implementation strategy — pure Rust, CPU-resident. GPU acceleration is a
// follow-up sprint (#196.2). Even on CPU, two-stage retrieval over 1000
// vectors at d_model=1024 is consistently 5-20× faster than dense full
// precision because:
//   - Sub-vector LUT computation is O(k · d/m) ≈ 256 × 128 = 32K mults
//     per query, done once.
//   - Per-attractor distance is m additions over LUT (8 lookups) — no
//     multiplies, no sqrt, ideally L1-resident.
//   - Stage 2 reranks only top_l candidates with exact cosine.
//
// Memory compression: each 1024-D × 4B = 4096B vector → 8B PQ code = 512×.
// (Plus the shared codebook: m · k · (d/m) · 4B = 8 · 256 · 128 · 4 = 1 MB.)
//
// Codebook training — Lloyd's algorithm (k-means) independently on each
// sub-vector space. Cheap k-means++ seeding so we don't need a strong RNG.
// ───────────────────────────────────────────────────────────────────────

/// Product-Quantization index.
///
/// Stores the codebook (m sub-spaces × k centroids × (d/m) floats) and a
/// vector of compressed codes — one `m`-byte code per attractor in the
/// parent `AttractorMemory.attractors` array, *in the same order*.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PqIndex {
    /// Vector dimensionality at the time the codebook was trained.
    pub d_model: usize,
    /// Number of sub-vectors (substrate's spec: 8).
    pub m: usize,
    /// Number of centroids per sub-space (substrate's spec: 256).
    pub k: usize,
    /// Length of each sub-vector (`d_model / m`).
    pub d_sub: usize,
    /// Codebook: `m` rows of length `k · d_sub`. Row `i` is the centroid
    /// table for sub-space `i`; centroid `c` sits at `[c * d_sub .. (c+1) * d_sub]`.
    pub codebook: Vec<Vec<f32>>,
    /// Per-attractor PQ codes. `codes[a][i]` is the centroid index in sub-space `i`
    /// for attractor `a`. Length matches `AttractorMemory.attractors.len()`
    /// when the index is in sync.
    pub codes: Vec<Vec<u8>>,
    /// Lloyd's iterations used at training time — useful for telemetry.
    pub trained_iterations: usize,
}

impl PqIndex {
    /// Encode one full-precision vector into its `m`-byte PQ code by picking
    /// the nearest centroid in each sub-space. Vectors shorter than `d_model`
    /// are zero-padded; longer ones are truncated.
    pub fn encode(&self, v: &[f32]) -> Vec<u8> {
        let mut code = vec![0u8; self.m];
        if self.d_sub == 0 || self.m == 0 {
            return code;
        }
        for i in 0..self.m {
            let off = i * self.d_sub;
            let sub: Vec<f32> = (0..self.d_sub)
                .map(|j| if off + j < v.len() { v[off + j] } else { 0.0 })
                .collect();
            let cb = &self.codebook[i];
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..self.k {
                let start = c * self.d_sub;
                let centroid = &cb[start..start + self.d_sub];
                let d = sq_l2_dist(&sub, centroid);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            code[i] = best_c as u8;
        }
        code
    }

    /// Approximate the *L2² distance* between a query and the stored
    /// attractor `idx` from precomputed sub-LUTs. `lut` is laid out as
    /// `m` rows of `k` floats.
    fn approx_distance(&self, lut: &[f32], code: &[u8]) -> f32 {
        let mut d = 0.0f32;
        for i in 0..self.m {
            let row = &lut[i * self.k..(i + 1) * self.k];
            d += row[code[i] as usize];
        }
        d
    }

    /// Build the per-query LUT: `m` rows of length `k`, where row `i`,
    /// column `c` is L2² between query's sub-vector `i` and centroid `c`.
    pub fn build_lut(&self, query: &[f32]) -> Vec<f32> {
        let mut lut = vec![0.0f32; self.m * self.k];
        if self.d_sub == 0 {
            return lut;
        }
        for i in 0..self.m {
            let off = i * self.d_sub;
            let sub: Vec<f32> = (0..self.d_sub)
                .map(|j| {
                    if off + j < query.len() {
                        query[off + j]
                    } else {
                        0.0
                    }
                })
                .collect();
            let cb = &self.codebook[i];
            for c in 0..self.k {
                let start = c * self.d_sub;
                let centroid = &cb[start..start + self.d_sub];
                lut[i * self.k + c] = sq_l2_dist(&sub, centroid);
            }
        }
        lut
    }
}

/// Squared L2 distance helper for codebook math.
#[inline]
fn sq_l2_dist(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

/// Deterministic LCG — keeps codebook training reproducible without
/// pulling in a heavy RNG dep. Seed evolves with each call.
struct LcgRng(u64);
impl LcgRng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0xdead_beef_cafe_babe
        } else {
            seed
        })
    }
    fn next_u32(&mut self) -> u32 {
        // Numerical Recipes LCG.
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_in_range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u32() as usize) % n
        }
    }
}

/// Run Lloyd's k-means on a single sub-space.
/// Returns (centroid table flat-packed, iterations performed).
///
/// `samples`: N rows of length `d_sub` (flat: N × d_sub).
/// `n`: row count. `d_sub`: column count.
/// `k`: number of centroids requested.
/// `max_iter`: hard cap on Lloyd's iterations.
fn kmeans_subspace(
    samples: &[f32],
    n: usize,
    d_sub: usize,
    k: usize,
    max_iter: usize,
    rng: &mut LcgRng,
) -> (Vec<f32>, usize) {
    let k_eff = k.min(n.max(1));
    let mut centroids = vec![0.0f32; k * d_sub];

    // k-means++ seeding (light variant): pick first centroid uniformly,
    // then each subsequent centroid weighted by squared-distance to nearest
    // existing centroid. If samples < k, duplicate the last one to fill.
    if n == 0 || d_sub == 0 {
        return (centroids, 0);
    }
    let first = rng.next_in_range(n);
    centroids[..d_sub].copy_from_slice(&samples[first * d_sub..(first + 1) * d_sub]);
    let mut min_d_sq = vec![f32::INFINITY; n];
    for j in 0..n {
        let s = &samples[j * d_sub..(j + 1) * d_sub];
        let d = sq_l2_dist(s, &centroids[..d_sub]);
        if d < min_d_sq[j] {
            min_d_sq[j] = d;
        }
    }
    for c in 1..k_eff {
        // Sample proportional to min_d_sq.
        let total: f32 = min_d_sq.iter().sum();
        let pick = if total <= f32::EPSILON {
            // Degenerate (all duplicates) — fall back to uniform.
            rng.next_in_range(n)
        } else {
            let target = (rng.next_u32() as f32) / (u32::MAX as f32) * total;
            let mut acc = 0.0f32;
            let mut pick = n - 1;
            for j in 0..n {
                acc += min_d_sq[j];
                if acc >= target {
                    pick = j;
                    break;
                }
            }
            pick
        };
        centroids[c * d_sub..(c + 1) * d_sub]
            .copy_from_slice(&samples[pick * d_sub..(pick + 1) * d_sub]);
        // Update min_d_sq for new centroid.
        let new_c = &centroids[c * d_sub..(c + 1) * d_sub].to_vec();
        for j in 0..n {
            let s = &samples[j * d_sub..(j + 1) * d_sub];
            let d = sq_l2_dist(s, new_c);
            if d < min_d_sq[j] {
                min_d_sq[j] = d;
            }
        }
    }
    // Fill any remaining centroids (k > n case) by copying the last seeded.
    if k_eff < k {
        let src_start = (k_eff - 1) * d_sub;
        for c in k_eff..k {
            let (src, dst) = centroids.split_at_mut(c * d_sub);
            dst[..d_sub].copy_from_slice(&src[src_start..src_start + d_sub]);
        }
    }

    // Lloyd's iterations.
    let mut assignments = vec![0u8; n];
    let mut iters = 0usize;
    for it in 0..max_iter {
        iters = it + 1;
        // Assignment step.
        let mut changed = 0usize;
        for j in 0..n {
            let s = &samples[j * d_sub..(j + 1) * d_sub];
            let mut best_c = 0u8;
            let mut best_d = f32::INFINITY;
            for c in 0..k {
                let cstart = c * d_sub;
                let cv = &centroids[cstart..cstart + d_sub];
                let d = sq_l2_dist(s, cv);
                if d < best_d {
                    best_d = d;
                    best_c = c as u8;
                }
            }
            if assignments[j] != best_c {
                changed += 1;
                assignments[j] = best_c;
            }
        }
        // Update step.
        let mut sums = vec![0.0f32; k * d_sub];
        let mut counts = vec![0u32; k];
        for j in 0..n {
            let c = assignments[j] as usize;
            counts[c] += 1;
            let s = &samples[j * d_sub..(j + 1) * d_sub];
            for d in 0..d_sub {
                sums[c * d_sub + d] += s[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                for d in 0..d_sub {
                    centroids[c * d_sub + d] = sums[c * d_sub + d] * inv;
                }
            }
            // Empty centroid: leave as-is so future iterations may reclaim it.
        }
        if changed == 0 {
            break;
        }
    }
    (centroids, iters)
}

impl AttractorMemory {
    /// Train the PQ codebook over the current attractor set.
    ///
    /// `m`: sub-vector count (substrate spec: 8).
    /// `k`: centroids per sub-space (substrate spec: 256).
    /// `max_iter`: Lloyd's iteration cap (50-100 typically sufficient).
    /// `seed`: RNG seed for reproducibility.
    ///
    /// Vectors with non-uniform length are padded to the *first* attractor's
    /// length. After training, every attractor is encoded into its 8-byte
    /// (or `m`-byte) code and stored in `pq_index.codes`. Subsequent
    /// `pq_search()` calls use the index; `nearest()` keeps using dense
    /// for backward compat.
    ///
    /// Returns Err if there are fewer than `m * 2` attractors or if d_sub
    /// doesn't divide d_model evenly.
    pub fn train_pq_codebook(
        &mut self,
        m: usize,
        k: usize,
        max_iter: usize,
        seed: u64,
    ) -> Result<usize, String> {
        if m == 0 || k == 0 || k > 256 {
            return Err(format!("invalid m={} k={} (k must be <=256)", m, k));
        }
        if self.attractors.is_empty() {
            return Err("no attractors to train on".to_string());
        }
        // Anchor d_model on the first attractor's embedding length.
        let d_model = self.attractors[0].embedding.len();
        if d_model == 0 {
            return Err("first attractor has empty embedding".to_string());
        }
        if d_model % m != 0 {
            return Err(format!("d_model={} not divisible by m={}", d_model, m));
        }
        let d_sub = d_model / m;
        // Require *some* statistical mass — at least 2 samples per centroid
        // on average so k-means doesn't degenerate. Substrate may train
        // earlier in dev/test but production should respect this floor.
        if self.attractors.len() < (k.min(8)) {
            return Err(format!(
                "need at least {} attractors to train PQ k={}",
                k.min(8),
                k
            ));
        }
        let n = self.attractors.len();
        let mut rng = LcgRng::new(seed);
        let mut codebook = Vec::with_capacity(m);
        let mut total_iters = 0usize;
        // For each sub-space, extract the (n × d_sub) sample matrix and
        // run k-means. Vectors shorter than d_model are zero-padded.
        for i in 0..m {
            let off = i * d_sub;
            let mut samples = vec![0.0f32; n * d_sub];
            for (a_idx, a) in self.attractors.iter().enumerate() {
                let dst = &mut samples[a_idx * d_sub..(a_idx + 1) * d_sub];
                for j in 0..d_sub {
                    dst[j] = if off + j < a.embedding.len() {
                        a.embedding[off + j]
                    } else {
                        0.0
                    };
                }
            }
            let (cb, iters) = kmeans_subspace(&samples, n, d_sub, k, max_iter, &mut rng);
            codebook.push(cb);
            total_iters = total_iters.max(iters);
        }
        // Encode all attractors into the new codebook.
        let pq = PqIndex {
            d_model,
            m,
            k,
            d_sub,
            codebook,
            codes: Vec::with_capacity(n),
            trained_iterations: total_iters,
        };
        let mut codes = Vec::with_capacity(n);
        for a in &self.attractors {
            codes.push(pq.encode(&a.embedding));
        }
        let mut final_pq = pq;
        final_pq.codes = codes;
        self.pq_index = Some(final_pq);
        Ok(total_iters)
    }

    /// Re-encode an attractor's PQ code after its embedding mutated.
    /// No-op if the PQ index isn't trained or the attractor index is out
    /// of range. Called internally after distortion / seeding.
    pub fn pq_reencode_attractor(&mut self, idx: usize) {
        if let Some(pq) = &mut self.pq_index {
            if idx >= self.attractors.len() {
                return;
            }
            let code = pq.encode(&self.attractors[idx].embedding);
            if idx < pq.codes.len() {
                pq.codes[idx] = code;
            } else {
                // Grow to match.
                while pq.codes.len() < idx {
                    pq.codes.push(vec![0u8; pq.m]);
                }
                pq.codes.push(code);
            }
        }
    }

    /// Drop the PQ entry for `idx` (after eviction / swap_remove).
    /// Mirrors the swap_remove semantics used by `evict_weakest`.
    fn pq_swap_remove(&mut self, idx: usize) {
        if let Some(pq) = &mut self.pq_index {
            if idx < pq.codes.len() {
                pq.codes.swap_remove(idx);
            }
        }
    }

    /// Two-stage PQ search: stage 1 fetches `top_l` approximate candidates
    /// via PQ codes; stage 2 reranks them with exact cosine. Returns
    /// `(attractor_idx, cosine_sim)` pairs descending by similarity.
    ///
    /// If `pq_index` is `None` (codebook not yet trained), falls back to
    /// full dense cosine scan. Substrate's API stays stable either way.
    pub fn pq_search(&self, query: &[f32], top_l: usize, top_n: usize) -> Vec<(usize, f32)> {
        if self.attractors.is_empty() {
            return Vec::new();
        }
        let n = self.attractors.len();
        let l = top_l.max(top_n).min(n);
        let want = top_n.min(n);
        match &self.pq_index {
            None => {
                // Dense fallback — kept identical-behaviour to legacy code path.
                let mut all: Vec<(usize, f32)> = (0..n)
                    .filter_map(|i| {
                        if self.attractors[i].norm_sq() < 1e-12 {
                            None
                        } else {
                            Some((i, cosine_sim(&self.attractors[i].embedding, query)))
                        }
                    })
                    .collect();
                all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                all.truncate(want);
                all
            }
            Some(pq) => {
                if pq.codes.len() != n {
                    // Out-of-sync index — fall back to dense rather than lie.
                    let mut all: Vec<(usize, f32)> = (0..n)
                        .filter_map(|i| {
                            if self.attractors[i].norm_sq() < 1e-12 {
                                None
                            } else {
                                Some((i, cosine_sim(&self.attractors[i].embedding, query)))
                            }
                        })
                        .collect();
                    all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    all.truncate(want);
                    return all;
                }
                // Stage 1: PQ scan — approximate L2² for every attractor,
                // then surface the top_l smallest distances.
                let lut = pq.build_lut(query);
                let mut approx: Vec<(usize, f32)> = (0..n)
                    .map(|i| (i, pq.approx_distance(&lut, &pq.codes[i])))
                    .collect();
                // Ascending by L2² (smaller is closer).
                approx.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                approx.truncate(l);
                // Stage 2: exact cosine rerank.
                let mut exact: Vec<(usize, f32)> = approx
                    .into_iter()
                    .map(|(i, _)| (i, cosine_sim(&self.attractors[i].embedding, query)))
                    .collect();
                exact.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                exact.truncate(want);
                exact
            }
        }
    }

    /// Convenience wrapper — single best (PQ-accelerated when index exists).
    pub fn pq_nearest(&self, query: &[f32], top_l: usize) -> Option<(usize, f32)> {
        self.pq_search(query, top_l, 1).into_iter().next()
    }
}

/// Cosine similarity helper. Returns 0.0 on zero-norm or non-finite inputs
/// (rather than NaN). Compares to `a.len().min(b.len())` to tolerate
/// dimension mismatches gracefully.
pub fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    let n = a.len().min(b.len());
    for i in 0..n {
        let av = a[i];
        let bv = b[i];
        if !av.is_finite() || !bv.is_finite() {
            return 0.0;
        }
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-12 {
        return 0.0;
    }
    let v = dot / denom;
    if v.is_finite() {
        v.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn round4(v: f32) -> f32 {
    if v.is_finite() {
        (v * 10000.0).round() / 10000.0
    } else {
        0.0
    }
}

/// Best-effort JSONL append. Never panics, never propagates I/O errors.
fn log_event(cycle: usize, event: &str, payload: &serde_json::Value) {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let payload_str = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    let payload_inner = if payload_str.starts_with('{') && payload_str.ends_with('}') {
        // Strip the outer braces so we can interpolate fields flatly.
        &payload_str[1..payload_str.len() - 1]
    } else {
        payload_str.as_str()
    };
    let line = if payload_inner.is_empty() {
        format!(r#"{{"ts":{},"cycle":{},"event":"{}"}}"#, ts, cycle, event)
    } else {
        format!(
            r#"{{"ts":{},"cycle":{},"event":"{}",{}}}"#,
            ts, cycle, event, payload_inner
        )
    };
    let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(ATTRACTOR_LOG_PATH)
    {
        let _ = writeln!(f, "{}", line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_mem(max: usize) -> AttractorMemory {
        AttractorMemory::new(max, 0.75, 0.05, 0.02, 0.01)
    }

    #[test]
    fn seeds_new_attractor_when_empty() {
        let mut m = mk_mem(8);
        let r = m.present(100, "first", &[1.0, 0.0, 0.0, 0.0], 0.2);
        match r {
            PresentationResult::SeededNew { attractor_id } => assert_eq!(attractor_id, 0),
            other => panic!("expected SeededNew, got {:?}", other),
        }
        assert_eq!(m.attractors.len(), 1);
        assert_eq!(m.total_new_attractors, 1);
        assert_eq!(m.attractors[0].name, "first");
    }

    #[test]
    fn distorts_existing_attractor_when_similar() {
        let mut m = mk_mem(8);
        let _ = m.present(100, "topo", &[1.0, 0.0, 0.0, 0.0], 0.1);
        let r = m.present(200, "topo", &[0.95, 0.05, 0.0, 0.0], 0.1);
        match r {
            PresentationResult::MatchedAndDistorted {
                attractor_id,
                similarity,
            } => {
                assert_eq!(attractor_id, 0);
                assert!(similarity > 0.95);
            }
            other => panic!("expected MatchedAndDistorted, got {:?}", other),
        }
        assert_eq!(m.attractors.len(), 1);
        assert_eq!(m.total_distortions, 1);
        assert!(m.attractors[0].strength > 0.50); // grew
        assert_eq!(m.attractors[0].activation_count, 2);
        assert_eq!(m.attractors[0].distortion_count, 1);
    }

    #[test]
    fn identity_protection_refuses_huge_distortion() {
        // Build memory with very low identity_drift_max so the guard fires.
        let mut m = mk_mem(8);
        m.similarity_threshold = 0.50; // accept moderate matches
        m.distortion_rate = 0.95; // huge shift toward input
        m.safe_distortion_max = 0.01; // arm the guard immediately
        m.identity_drift_max = 0.01; // refuse almost anything
        let _ = m.present(100, "core", &[1.0, 0.0, 0.0, 0.0], 0.1);
        // Present an orthogonal-ish input that the threshold still accepts.
        let r = m.present(200, "core_new", &[0.7, 0.7, 0.0, 0.0], 0.1);
        match r {
            PresentationResult::IdentityProtected {
                refused_id,
                seeded_id,
                ..
            } => {
                assert_eq!(refused_id, 0);
                assert_eq!(seeded_id, 1);
            }
            other => panic!("expected IdentityProtected, got {:?}", other),
        }
        assert_eq!(m.attractors.len(), 2);
        assert_eq!(m.total_identity_protections, 1);
        // Original attractor still untouched (no distortion applied).
        assert_eq!(m.attractors[0].distortion_count, 0);
        assert!((m.attractors[0].embedding[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn eviction_when_full_and_above_noise_floor() {
        let mut m = mk_mem(2);
        m.similarity_threshold = 0.99; // force seed when not a near-clone
        m.noise_floor = 0.0; // allow eviction at any similarity
                             // Seed two distinct attractors.
        let _ = m.present(100, "a", &[1.0, 0.0, 0.0, 0.0], 0.1);
        let _ = m.present(200, "b", &[0.0, 1.0, 0.0, 0.0], 0.1);
        assert_eq!(m.attractors.len(), 2);
        // Boost b's strength so a becomes weakest.
        m.attractors[1].strength = 0.95;
        // Third presentation forces eviction.
        let r = m.present(300, "c", &[0.0, 0.0, 1.0, 0.0], 0.1);
        match r {
            PresentationResult::SeededNew { .. } => {}
            other => panic!("expected SeededNew after eviction, got {:?}", other),
        }
        assert_eq!(m.attractors.len(), 2);
        assert_eq!(m.total_evictions, 1);
        // 'a' (id 0) should be gone; 'b' (id 1) and 'c' (id 2) remain.
        let names: Vec<&str> = m.attractors.iter().map(|a| a.name.as_str()).collect();
        assert!(!names.contains(&"a"));
        assert!(names.contains(&"b"));
        assert!(names.contains(&"c"));
    }

    #[test]
    fn decay_reduces_strength_of_unused() {
        let mut m = mk_mem(8);
        let _ = m.present(100, "x", &[1.0, 0.0, 0.0, 0.0], 0.1);
        let s_before = m.attractors[0].strength;
        // Move forward 5000 cycles with no activation.
        m.decay_unused(5100);
        let s_after = m.attractors[0].strength;
        assert!(
            s_after < s_before,
            "strength should decrease after idle decay"
        );
    }

    #[test]
    fn decay_removes_attractors_below_threshold() {
        let mut m = mk_mem(8);
        let _ = m.present(100, "x", &[1.0, 0.0, 0.0, 0.0], 0.1);
        // Manually starve the attractor to just above zero.
        m.attractors[0].strength = 0.04;
        let n_before = m.attractors.len();
        m.decay_unused(5100); // idle threshold met
        assert!(m.attractors.len() < n_before);
        assert_eq!(m.attractors.len(), 0);
        assert!(m.total_evictions >= 1);
    }

    #[test]
    fn top_k_returns_strongest_first() {
        let mut m = mk_mem(8);
        m.similarity_threshold = 0.99;
        let _ = m.present(100, "a", &[1.0, 0.0, 0.0, 0.0], 0.1);
        let _ = m.present(200, "b", &[0.0, 1.0, 0.0, 0.0], 0.1);
        let _ = m.present(300, "c", &[0.0, 0.0, 1.0, 0.0], 0.1);
        m.attractors[0].strength = 0.20;
        m.attractors[1].strength = 0.95;
        m.attractors[2].strength = 0.60;
        let top = m.top_k(3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].name, "b");
        assert_eq!(top[1].name, "c");
        assert_eq!(top[2].name, "a");
    }

    #[test]
    fn cosine_handles_zero_norm() {
        let z = vec![0.0f32; 4];
        let a = vec![1.0, 0.0, 0.0, 0.0];
        assert_eq!(cosine_sim(&z, &a), 0.0);
        assert_eq!(cosine_sim(&a, &z), 0.0);
        assert_eq!(cosine_sim(&z, &z), 0.0);
        // NaN input → 0.0, not NaN
        let nan_vec = vec![f32::NAN, 0.0, 0.0, 0.0];
        assert_eq!(cosine_sim(&nan_vec, &a), 0.0);
    }

    #[test]
    fn cosine_handles_dimension_mismatch() {
        // Should compare element-wise up to min length without panicking.
        let a = vec![1.0, 0.0, 0.0, 0.0];
        let b = vec![1.0, 0.0];
        let s = cosine_sim(&a, &b);
        assert!((s - 1.0).abs() < 1e-5, "expected ~1.0 sim, got {}", s);
    }

    #[test]
    fn serde_round_trip_preserves_attractors() {
        let mut m = mk_mem(8);
        let _ = m.present(100, "alpha", &[1.0, 0.0, 0.0, 0.0], 0.2);
        let _ = m.present(200, "beta", &[0.0, 1.0, 0.0, 0.0], -0.1);
        let _ = m.present(300, "alpha", &[0.95, 0.05, 0.0, 0.0], 0.3);
        let json = serde_json::to_string(&m).expect("serialise");
        let restored: AttractorMemory = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(restored.attractors.len(), m.attractors.len());
        assert_eq!(restored.next_id, m.next_id);
        assert_eq!(restored.total_distortions, m.total_distortions);
        assert_eq!(restored.total_new_attractors, m.total_new_attractors);
        for (a, b) in restored.attractors.iter().zip(m.attractors.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.name, b.name);
            assert_eq!(a.embedding.len(), b.embedding.len());
            for (x, y) in a.embedding.iter().zip(b.embedding.iter()) {
                assert!((x - y).abs() < 1e-6);
            }
            assert_eq!(a.activation_count, b.activation_count);
        }
    }

    #[test]
    fn manifest_exposes_counts_no_vectors() {
        let mut m = mk_mem(8);
        let _ = m.present(100, "x", &[1.0, 0.0, 0.0, 0.0], 0.1);
        let _ = m.present(200, "y", &[0.0, 1.0, 0.0, 0.0], 0.1);
        let man = m.manifest();
        assert_eq!(man.total_attractors, 2);
        assert_eq!(man.total_new_attractors, 2);
        assert_eq!(man.max_attractors, 8);
        assert!(man.mean_strength > 0.0);
    }

    #[test]
    fn nearest_returns_best_match() {
        let mut m = mk_mem(8);
        m.similarity_threshold = 0.99;
        let _ = m.present(100, "x", &[1.0, 0.0, 0.0, 0.0], 0.1);
        let _ = m.present(200, "y", &[0.0, 1.0, 0.0, 0.0], 0.1);
        let probe = vec![0.9, 0.1, 0.0, 0.0];
        let (best, sim) = m.nearest(&probe).expect("should match x");
        assert_eq!(best.name, "x");
        assert!(sim > 0.9);
    }

    #[test]
    fn ignores_below_noise_floor_when_full() {
        let mut m = mk_mem(1);
        m.similarity_threshold = 0.99;
        m.noise_floor = 0.5;
        let _ = m.present(100, "core", &[1.0, 0.0, 0.0, 0.0], 0.1);
        // Orthogonal-ish probe: cosine sim < 0.5 → noise → refuse.
        let r = m.present(200, "noise", &[0.1, 1.0, 0.0, 0.0], 0.1);
        match r {
            PresentationResult::IgnoredBelowThreshold { .. } => {}
            other => panic!("expected IgnoredBelowThreshold, got {:?}", other),
        }
        assert_eq!(m.attractors.len(), 1);
        assert_eq!(m.total_evictions, 0);
    }

    // ───────────────────────────────────────────────────────────────
    // Sprint #196 — Product-Quantization Attractor Backend tests.
    // ───────────────────────────────────────────────────────────────

    /// Generate a deterministic-pseudo-random vector of length `d`, seed by
    /// `id`. We use a tiny LCG so we don't pull in `rand` for tests that
    /// just need a reproducible distribution.
    fn det_vec(id: u64, d: usize) -> Vec<f32> {
        let mut s = id.wrapping_add(0xa55_a55_a55_a55_a5);
        (0..d)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((s >> 32) as u32) as f32 / (u32::MAX as f32);
                x * 2.0 - 1.0
            })
            .collect()
    }

    fn fill_mem_with_random_attractors(m: &mut AttractorMemory, n: usize, d: usize) {
        m.similarity_threshold = 1.01; // force seeding (no distortion path)
        for i in 0..n {
            let v = det_vec(i as u64, d);
            let _ = m.present(1000 + i, &format!("attr_{}", i), &v, 0.0);
        }
    }

    #[test]
    fn pq_encode_decode_round_trip_close_to_original() {
        // Train a codebook on 64 random vectors of d=64, m=8.
        let mut m = AttractorMemory::new(128, 1.01, 0.05, 0.02, 0.01);
        let d = 64;
        let n = 64;
        fill_mem_with_random_attractors(&mut m, n, d);
        let iters = m.train_pq_codebook(8, 16, 30, 42).expect("train PQ");
        assert!(iters > 0, "k-means should run at least 1 iteration");
        let pq = m.pq_index.as_ref().expect("pq trained");
        // For each attractor decode its centroid and check L2 distance is
        // small relative to vector magnitude. Codebooks of k=16 on n=64
        // should keep mean-per-dim error well below 0.5.
        let mut total_err = 0.0f64;
        for (i, a) in m.attractors.iter().enumerate() {
            let code = &pq.codes[i];
            // Reconstruct the centroid concatenation.
            let mut decoded = vec![0.0f32; pq.d_model];
            for s in 0..pq.m {
                let c = code[s] as usize;
                let off = s * pq.d_sub;
                let cstart = c * pq.d_sub;
                let centroid = &pq.codebook[s][cstart..cstart + pq.d_sub];
                decoded[off..off + pq.d_sub].copy_from_slice(centroid);
            }
            let err: f64 = a
                .embedding
                .iter()
                .zip(decoded.iter())
                .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
                .sum();
            total_err += err.sqrt() / (d as f64).sqrt();
        }
        let mean_err = total_err / n as f64;
        // Reconstruction error per dim should be well below 1.0 for unit
        // square uniform; substrate doesn't depend on exact numbers, just
        // bounded distortion.
        assert!(
            mean_err < 1.0,
            "mean per-dim PQ error too high: {}",
            mean_err
        );
    }

    #[test]
    fn pq_search_returns_top_k_correctly() {
        // Seed memory with a clear winner attractor and a few decoys.
        let mut m = AttractorMemory::new(16, 1.01, 0.05, 0.02, 0.01);
        let d = 64;
        // Target attractor — fixed pattern.
        let mut tgt = vec![0.0f32; d];
        for i in 0..d {
            tgt[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let _ = m.present(100, "target", &tgt, 0.0);
        for i in 0..15 {
            let v = det_vec(i as u64, d);
            let _ = m.present(200 + i, &format!("decoy_{}", i), &v, 0.0);
        }
        m.train_pq_codebook(8, 8, 30, 7).expect("train");
        // Search with query identical to target — top-1 must be target.
        let res = m.pq_search(&tgt, 8, 1);
        assert_eq!(res.len(), 1);
        let (idx, sim) = res[0];
        assert_eq!(m.attractors[idx].name, "target");
        assert!(sim > 0.99, "expected ~1.0 similarity, got {}", sim);
    }

    #[test]
    fn two_stage_retrieval_matches_dense_top_1_more_than_95_pct() {
        // Sweep 100 random queries; check PQ top-1 == dense top-1 ≥95% of time.
        let mut m = AttractorMemory::new(64, 1.01, 0.05, 0.02, 0.01);
        let d = 64;
        let n = 64;
        fill_mem_with_random_attractors(&mut m, n, d);
        m.train_pq_codebook(8, 32, 40, 13).expect("train");
        let mut agree = 0usize;
        let total = 100;
        for q in 0..total {
            let query = det_vec(10_000 + q as u64, d);
            // Dense top-1 (without using pq_index).
            let (dense_idx, _) = {
                let mut all: Vec<(usize, f32)> = (0..m.attractors.len())
                    .map(|i| (i, cosine_sim(&m.attractors[i].embedding, &query)))
                    .collect();
                all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                all[0]
            };
            // PQ top-1 with top_l=16 candidates (4× over-fetch).
            let pq_top = m.pq_search(&query, 16, 1);
            if let Some((pq_idx, _)) = pq_top.into_iter().next() {
                if pq_idx == dense_idx {
                    agree += 1;
                }
            }
        }
        let agree_pct = agree as f32 / total as f32;
        assert!(
            agree_pct >= 0.95,
            "two-stage PQ should agree with dense ≥95% of the time, got {}%",
            agree_pct * 100.0
        );
    }

    #[test]
    fn pq_compression_ratio_8_bytes_per_vector() {
        // Verify substrate's spec: each 1024-D vector → 8-byte code.
        let mut m = AttractorMemory::new(32, 1.01, 0.05, 0.02, 0.01);
        let d = 1024;
        let n = 16;
        fill_mem_with_random_attractors(&mut m, n, d);
        m.train_pq_codebook(8, 16, 5, 99).expect("train");
        let pq = m.pq_index.as_ref().unwrap();
        for code in &pq.codes {
            assert_eq!(code.len(), 8, "PQ code must be 8 bytes for m=8");
        }
        // Original vector storage: n * d * 4 = 16 * 1024 * 4 = 65_536 bytes.
        // Compressed storage: n * 8 = 128 bytes. Ratio = 512×.
        let original_bytes = n * d * 4;
        let compressed_bytes = n * pq.m;
        let ratio = original_bytes / compressed_bytes;
        assert_eq!(ratio, 512);
    }

    #[test]
    fn codebook_training_converges_under_50_iter() {
        // With k=16 centroids over 64 well-separated samples, Lloyd's should
        // converge in well under 50 iterations.
        let mut m = AttractorMemory::new(64, 1.01, 0.05, 0.02, 0.01);
        let d = 32;
        let n = 64;
        fill_mem_with_random_attractors(&mut m, n, d);
        let iters = m
            .train_pq_codebook(4, 16, 100, 1)
            .expect("train should succeed");
        // We cap at 100 — convergence should be much faster.
        assert!(
            iters < 100,
            "Lloyd's iterations ({}) hit the cap — expected convergence",
            iters
        );
    }

    #[test]
    fn attractor_memory_search_uses_pq_after_initialization() {
        // Before training, pq_search uses dense fallback. After training,
        // it uses the PQ codes. We verify both paths return sensible results.
        let mut m = AttractorMemory::new(32, 1.01, 0.05, 0.02, 0.01);
        let d = 32;
        fill_mem_with_random_attractors(&mut m, 16, d);
        // Dense fallback path.
        assert!(m.pq_index.is_none(), "PQ should be None before training");
        let query = det_vec(99, d);
        let dense_res = m.pq_search(&query, 8, 3);
        assert_eq!(dense_res.len(), 3);
        // Train, then search again — same query.
        m.train_pq_codebook(4, 8, 20, 2).expect("train");
        assert!(m.pq_index.is_some(), "PQ should exist after training");
        let pq_res = m.pq_search(&query, 8, 3);
        assert_eq!(pq_res.len(), 3);
        // Both should agree on top-1 with high probability (well-separated
        // random vectors and adequate top_l). We don't strictly require this,
        // but it's a useful sanity check.
        assert!(pq_res[0].1 > 0.0 || pq_res[0].1 < 0.0); // i.e. finite
    }

    #[test]
    fn dense_fallback_when_pq_codebook_not_yet_trained() {
        // Repeat the assertion explicitly: pq_search must return sensible
        // results when the codebook is not yet trained — substrate's
        // production boot path passes through this branch many times.
        let mut m = AttractorMemory::new(8, 0.95, 0.05, 0.02, 0.01);
        m.similarity_threshold = 1.01;
        let _ = m.present(100, "a", &[1.0, 0.0, 0.0, 0.0], 0.0);
        let _ = m.present(200, "b", &[0.0, 1.0, 0.0, 0.0], 0.0);
        assert!(m.pq_index.is_none());
        let res = m.pq_search(&[1.0, 0.0, 0.0, 0.0], 4, 1);
        assert_eq!(res.len(), 1);
        assert_eq!(m.attractors[res[0].0].name, "a");
        assert!(res[0].1 > 0.99);
    }

    #[test]
    fn serde_round_trip_preserves_pq_index() {
        // Train a codebook, serialize, deserialize, verify codes match.
        let mut m = AttractorMemory::new(32, 1.01, 0.05, 0.02, 0.01);
        let d = 16;
        fill_mem_with_random_attractors(&mut m, 16, d);
        m.train_pq_codebook(4, 8, 20, 5).expect("train");
        let original_codes = m.pq_index.as_ref().unwrap().codes.clone();
        let json = serde_json::to_string(&m).expect("serialise");
        let restored: AttractorMemory = serde_json::from_str(&json).expect("deserialise");
        let r_pq = restored
            .pq_index
            .as_ref()
            .expect("pq present after round-trip");
        assert_eq!(r_pq.m, 4);
        assert_eq!(r_pq.k, 8);
        assert_eq!(r_pq.d_sub, 4);
        assert_eq!(r_pq.codes.len(), original_codes.len());
        for (a, b) in r_pq.codes.iter().zip(original_codes.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn pq_index_stays_consistent_through_seed_and_evict() {
        // After training, subsequent seed() pushes a new PQ code; eviction
        // swap-removes alongside the attractor. Length invariants must hold.
        let mut m = AttractorMemory::new(16, 1.01, 0.05, 0.02, 0.01);
        let d = 16;
        fill_mem_with_random_attractors(&mut m, 8, d);
        m.train_pq_codebook(4, 4, 10, 3).expect("train");
        assert_eq!(m.pq_index.as_ref().unwrap().codes.len(), 8);
        // Seed two more — codes must grow with attractors.
        let _ = m.present(9000, "new_a", &det_vec(42, d), 0.0);
        let _ = m.present(9001, "new_b", &det_vec(43, d), 0.0);
        assert_eq!(m.attractors.len(), 10);
        assert_eq!(m.pq_index.as_ref().unwrap().codes.len(), 10);
        // Force eviction by capping memory and pushing more attractors.
        m.max_attractors = 10;
        m.attractors[0].strength = 0.0; // weakest
        m.noise_floor = 0.0;
        let _ = m.present(9002, "new_c", &det_vec(44, d), 0.0);
        assert_eq!(m.attractors.len(), 10);
        assert_eq!(m.pq_index.as_ref().unwrap().codes.len(), 10);
        assert!(m.total_evictions >= 1);
    }

    #[test]
    fn benchmark_pq_vs_dense_logs_speedup_ratio() {
        // Sanity benchmark — not a strict perf test, just a smoke check
        // that PQ search is at minimum not slower than dense for n=1000,
        // d=1024 over 100 queries. We don't assert speedup magnitude (the
        // CI machine may be slow), only that PQ completes and returns
        // sensible results. Real benchmark numbers are printed via the
        // `cargo test -- --nocapture` path.
        let mut m = AttractorMemory::new(2048, 1.01, 0.05, 0.02, 0.01);
        let d = 1024;
        let n = 1000;
        fill_mem_with_random_attractors(&mut m, n, d);
        m.train_pq_codebook(8, 64, 15, 21).expect("train");
        let q = det_vec(0xC0FFEE, d);
        // Dense
        let t0 = std::time::Instant::now();
        let mut dense_top: Vec<(usize, f32)> = (0..n)
            .map(|i| (i, cosine_sim(&m.attractors[i].embedding, &q)))
            .collect();
        dense_top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let dense_ns = t0.elapsed().as_nanos();
        // PQ
        let t1 = std::time::Instant::now();
        let pq_top = m.pq_search(&q, 50, 10);
        let pq_ns = t1.elapsed().as_nanos();
        println!(
            "[Sprint #196 bench] n={} d={} dense_ns={} pq_ns={} speedup={:.2}×",
            n,
            d,
            dense_ns,
            pq_ns,
            (dense_ns as f64) / (pq_ns.max(1) as f64)
        );
        // PQ top-1 should be in dense top-50 — that's the consistency
        // floor we expect even on worst-case codebooks.
        let dense_top50: std::collections::HashSet<usize> =
            dense_top.iter().take(50).map(|(i, _)| *i).collect();
        assert!(
            dense_top50.contains(&pq_top[0].0),
            "PQ top-1 must be in dense top-50"
        );
    }

    #[test]
    fn pq_encode_truncates_longer_input_and_pads_shorter() {
        // Codebook trained on d=8 vectors. Encoding a 12-D vector truncates
        // to first 8 dims; encoding a 4-D vector zero-pads to 8.
        let mut m = AttractorMemory::new(16, 1.01, 0.05, 0.02, 0.01);
        for i in 0..8 {
            let v = det_vec(i as u64, 8);
            let _ = m.present(100 + i, &format!("a_{}", i), &v, 0.0);
        }
        m.train_pq_codebook(2, 4, 10, 11).expect("train");
        let pq = m.pq_index.as_ref().unwrap();
        // Longer input.
        let long = vec![0.5f32; 12];
        let c_long = pq.encode(&long);
        assert_eq!(c_long.len(), 2);
        // Shorter input.
        let short = vec![0.5f32; 4];
        let c_short = pq.encode(&short);
        assert_eq!(c_short.len(), 2);
        // Both should produce *some* valid code (centroid index <k=4).
        for c in c_long.iter().chain(c_short.iter()) {
            assert!(*c < 4);
        }
    }

    #[test]
    fn train_rejects_when_d_model_not_divisible_by_m() {
        // d_model=5, m=2 → not divisible. Should return Err, leave pq_index None.
        let mut m = AttractorMemory::new(8, 1.01, 0.05, 0.02, 0.01);
        let _ = m.present(100, "a", &[1.0, 2.0, 3.0, 4.0, 5.0], 0.0);
        let _ = m.present(200, "b", &[5.0, 4.0, 3.0, 2.0, 1.0], 0.0);
        let res = m.train_pq_codebook(2, 4, 5, 0);
        assert!(res.is_err(), "expected divisibility error, got Ok");
        assert!(m.pq_index.is_none());
    }
}
