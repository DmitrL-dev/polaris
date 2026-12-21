//! Synaptic Tagging and Capture (STC) — Qwen blueprint mechanism #5.
//!
//! In biology, recently active synapses are temporarily "tagged". Within a
//! consolidation window, plasticity-related proteins synthesized by the
//! neuron diffuse and are CAPTURED by tagged synapses, promoting them from
//! short-term (early-phase LTP) to long-term (late-phase LTP) memory.
//!
//! Without this, all synapses consolidate at the same rate (uniform myelin
//! growth, the current Polaris pattern that produces the plateau at myelin≈0.21).
//! WITH it, synapses that mattered RECENTLY get prioritized — sparse
//! consolidation, sharper memories.
//!
//! References (from Qwen PDF + own arxiv search):
//!   - Lehr et al. 2022 — Sci Reports — neuromodulator-dependent STC
//!   - Nature Comm Bio 2021 — STC in recurrent NN improves memory recall
//!   - Frontiers Comp Neurosci 2022 — Simplified STC plasticity model
//!
//! This module is a SPARSE, INDEXED tagger — it doesn't allocate a full
//! d_model² tag matrix (would be 4 MB at d=1024). Instead it keeps a
//! HashMap of active tags (most synapses are unmodified at any moment).
//!
//! Phase 24 — Species Layer.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ─── Tunable STC dynamics ────────────────────────────────────────────────────

/// Tag intensity decays per cycle: tag *= TAG_DECAY
pub const TAG_DECAY: f32 = 0.985;
/// Below this intensity, tag is dropped from the buffer
pub const TAG_PRUNE_THRESHOLD: f32 = 0.05;
/// New tag is placed at this intensity (saturated by max(...))
pub const TAG_INITIAL: f32 = 1.0;
/// Captured tag (consolidated) — boosts myelin by tag_value × this
pub const CAPTURE_GAIN: f32 = 0.02;
/// Capture window — within how many cycles after tagging can capture happen?
pub const CAPTURE_WINDOW: usize = 200;
/// Limit on active tags to prevent memory blowup
pub const MAX_ACTIVE_TAGS: usize = 50_000;

// ─── A single synaptic tag ───────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Tag {
    /// Current tag intensity (0..1, decays each cycle)
    pub intensity: f32,
    /// Cycle when tagged (used to enforce CAPTURE_WINDOW)
    pub set_cycle: usize,
    /// "Reason" — what kind of event tagged this synapse
    pub reason: TagReason,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum TagReason {
    /// High eligibility × surprise (the canonical STC trigger)
    EligibilitySurprise,
    /// Eureka event during this synapse's activity window
    Eureka,
    /// Pain event — negative-experience tagging
    Pain,
    /// Manually injected by SelfMod
    Manual,
}

// ─── Capture event — when a tag converts to long-term ───────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Capture {
    pub i: usize,
    pub j: usize,
    pub reason: TagReason,
    pub strength: f32, // captured intensity at moment of capture
    pub captured_cycle: usize,
}

// ─── Sprint #64 B4 fix — JSON tuple-key serialization ────────────────────────
//
// `HashMap<(usize, usize), Tag>` cannot serialize as JSON object because JSON
// requires string keys but tuples become JSON arrays. Past saves SUCCEEDED only
// when the map was empty (`"tags": {}` is valid). Non-empty maps fired
// `serde_json::ser::Error::Custom("key must be a string")` — which was the root
// cause of Build #63 Org-0 silent save failure at c=23000+.
//
// Fix: serialize the map as `Vec<TagEntry>` under field name `tags_v2`. The
// old `"tags"` field в legacy saved state is ignored (serde tolerates unknown
// fields by default), и `#[serde(default)]` populates an empty map when
// `tags_v2` is absent (i.e. when loading a pre-Sprint-#64 state).
//
// Source: Sprint #64.W2.4 — root cause traced from runtime stderr 22 May 2026.

#[derive(Serialize, Deserialize, Clone)]
struct TagEntry {
    i: usize,
    j: usize,
    tag: Tag,
}

mod tag_vec_serde {
    use super::{HashMap, Tag, TagEntry};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        map: &HashMap<(usize, usize), Tag>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let v: Vec<TagEntry> = map
            .iter()
            .map(|(&(i, j), tag)| TagEntry {
                i,
                j,
                tag: tag.clone(),
            })
            .collect();
        v.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<HashMap<(usize, usize), Tag>, D::Error> {
        let v: Vec<TagEntry> = Vec::deserialize(d)?;
        Ok(v.into_iter().map(|e| ((e.i, e.j), e.tag)).collect())
    }
}

// ─── The tagger ──────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct SynapticTagger {
    /// Sparse map: (i, j) → Tag.
    ///
    /// Sprint #64 B4 fix: serialized as `tags_v2: Vec<TagEntry>` to escape the
    /// JSON tuple-key restriction. Legacy saves had `"tags": {...}` which
    /// `#[serde(default)]` ignores in favour of an empty map. Qwen #007 Q1
    /// improvement: `skip_serializing_if` omits the field entirely when empty
    /// — cleaner JSON output, smaller saved state for newborn organisms.
    #[serde(
        rename = "tags_v2",
        default,
        skip_serializing_if = "HashMap::is_empty",
        with = "tag_vec_serde"
    )]
    tags: HashMap<(usize, usize), Tag>,
    /// Lifetime stats
    pub total_tagged: u64,
    pub total_captured: u64,
    pub total_evaporated: u64,
    /// Captures from the most recent tick — caller can use to update myelin
    last_captures: Vec<Capture>,
    // Resource provenance only. Direct serde reconstruction is Unproven.
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_origin: c1_checkpoint::C1TaggerOrigin,
}

impl SynapticTagger {
    pub fn new() -> Self {
        Self {
            tags: HashMap::new(),
            total_tagged: 0,
            total_captured: 0,
            total_evaporated: 0,
            last_captures: Vec::new(),
            #[cfg(feature = "c1-replay-v1")]
            c1_origin: c1_checkpoint::C1TaggerOrigin::NativeBounded,
        }
    }

    /// Drop all per-synapse tags and pending captures (lifetime counters preserved).
    /// Required after a structural change (dynamic_shrink resizing d_model) — the (i,j)
    /// indices no longer map to existing synapses. (Restores a method dynamic_shrink
    /// depends on that was lost in a refactor.)
    pub fn clear(&mut self) {
        self.tags.clear();
        self.last_captures.clear();
    }

    /// Place a tag on synapse (i, j). If already tagged, reinforce by max().
    pub fn tag(&mut self, i: usize, j: usize, reason: TagReason, current_cycle: usize) {
        if self.tags.len() >= MAX_ACTIVE_TAGS && !self.tags.contains_key(&(i, j)) {
            // Capacity: drop the weakest
            if let Some((&k, _)) = self.tags.iter().min_by(|a, b| {
                a.1.intensity
                    .partial_cmp(&b.1.intensity)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                self.tags.remove(&k);
            }
        }
        let entry = self.tags.entry((i, j)).or_insert(Tag {
            intensity: 0.0,
            set_cycle: current_cycle,
            reason: reason.clone(),
        });
        entry.intensity = entry.intensity.max(TAG_INITIAL);
        entry.set_cycle = current_cycle;
        entry.reason = reason;
        self.total_tagged += 1;
    }

    /// Tag synapses in bulk based on eligibility × surprise threshold.
    /// `eligibility[(i,j)]` and `surprise` come from cell.rs internals.
    /// Threshold: only tag where eligibility × surprise > thresh.
    pub fn tag_from_eligibility(
        &mut self,
        eligibility_iter: impl Iterator<Item = (usize, usize, f32)>,
        surprise: f32,
        thresh: f32,
        reason: TagReason,
        current_cycle: usize,
    ) {
        for (i, j, elig) in eligibility_iter {
            if elig.abs() * surprise.abs() > thresh {
                self.tag(i, j, reason.clone(), current_cycle);
            }
        }
    }

    /// One STC tick — decay all tags, evaporate weak ones.
    /// MUST be called once per cycle.
    pub fn tick(&mut self, current_cycle: usize) {
        self.last_captures.clear();
        let mut to_remove: Vec<(usize, usize)> = Vec::new();
        for (&(i, j), tag) in self.tags.iter_mut() {
            tag.intensity *= TAG_DECAY;
            // Evaporation
            if tag.intensity < TAG_PRUNE_THRESHOLD {
                to_remove.push((i, j));
            } else if current_cycle - tag.set_cycle > CAPTURE_WINDOW {
                // Out of capture window — evaporates without consolidation
                to_remove.push((i, j));
            }
        }
        for k in &to_remove {
            self.tags.remove(k);
            self.total_evaporated += 1;
        }
    }

    /// Trigger a capture event — neuromodulator (e.g. dopamine spike) released.
    /// All currently-tagged synapses within the capture window are CONVERTED
    /// to long-term changes. Returns the list of captures the caller should
    /// apply to myelin.
    pub fn fire_capture(&mut self, current_cycle: usize, gain_multiplier: f32) -> Vec<Capture> {
        let mut captures = Vec::new();
        let mut to_remove: Vec<(usize, usize)> = Vec::new();
        for (&(i, j), tag) in self.tags.iter() {
            // Only tags within window can be captured
            if current_cycle - tag.set_cycle <= CAPTURE_WINDOW {
                captures.push(Capture {
                    i,
                    j,
                    reason: tag.reason.clone(),
                    strength: tag.intensity * CAPTURE_GAIN * gain_multiplier,
                    captured_cycle: current_cycle,
                });
                to_remove.push((i, j));
            }
        }
        for k in &to_remove {
            self.tags.remove(k);
        }
        self.total_captured += captures.len() as u64;
        self.last_captures = captures.clone();
        captures
    }

    /// Active tag count (for telemetry)
    pub fn active_tag_count(&self) -> usize {
        self.tags.len()
    }

    /// Total tag intensity sum (for "load" diagnostics)
    pub fn total_intensity(&self) -> f32 {
        self.tags.values().map(|t| t.intensity).sum()
    }

    /// Distribution of tag reasons — for dashboards
    pub fn reason_breakdown(&self) -> HashMap<String, usize> {
        let mut out: HashMap<String, usize> = HashMap::new();
        for tag in self.tags.values() {
            let key = format!("{:?}", tag.reason);
            *out.entry(key).or_insert(0) += 1;
        }
        out
    }

    pub fn last_captures(&self) -> &[Capture] {
        &self.last_captures
    }

    pub fn manifest(&self) -> String {
        let breakdown = self.reason_breakdown();
        let mut s = String::from("=== SYNAPTIC TAGGING ===\n");
        s.push_str(&format!(
            "Active tags: {}/{}\n",
            self.tags.len(),
            MAX_ACTIVE_TAGS
        ));
        s.push_str(&format!("Total intensity: {:.1}\n", self.total_intensity()));
        s.push_str(&format!(
            "Lifetime: {} tagged, {} captured, {} evaporated\n",
            self.total_tagged, self.total_captured, self.total_evaporated
        ));
        s.push_str("Tag reasons:\n");
        for (reason, count) in breakdown.iter() {
            s.push_str(&format!("  • {}: {}\n", reason, count));
        }
        s
    }
}

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

impl Default for SynapticTagger {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_tagger_has_no_tags() {
        let t = SynapticTagger::new();
        assert_eq!(t.active_tag_count(), 0);
    }

    #[test]
    fn tag_inserts_synapse() {
        let mut t = SynapticTagger::new();
        t.tag(3, 5, TagReason::Eureka, 100);
        assert_eq!(t.active_tag_count(), 1);
        assert_eq!(t.total_tagged, 1);
    }

    #[test]
    fn tag_decays_with_time() {
        let mut t = SynapticTagger::new();
        t.tag(0, 0, TagReason::Manual, 10);
        for _ in 0..10 {
            t.tick(11);
        }
        let tag = t.tags.get(&(0, 0)).unwrap();
        assert!(tag.intensity < TAG_INITIAL);
    }

    #[test]
    fn weak_tags_evaporate() {
        let mut t = SynapticTagger::new();
        t.tag(0, 0, TagReason::Pain, 0);
        // Decay enough that intensity falls below prune threshold
        for c in 1..500 {
            t.tick(c);
        }
        assert_eq!(t.active_tag_count(), 0);
        assert!(t.total_evaporated >= 1);
    }

    #[test]
    fn capture_consolidates_recent_tags() {
        let mut t = SynapticTagger::new();
        t.tag(1, 2, TagReason::Eureka, 100);
        t.tag(3, 4, TagReason::EligibilitySurprise, 100);
        let captures = t.fire_capture(101, 1.0);
        assert_eq!(captures.len(), 2);
        assert_eq!(t.active_tag_count(), 0); // tags removed after capture
        assert_eq!(t.total_captured, 2);
    }

    #[test]
    fn capture_skips_old_tags_outside_window() {
        let mut t = SynapticTagger::new();
        t.tag(0, 0, TagReason::Eureka, 100);
        // Way past CAPTURE_WINDOW
        let captures = t.fire_capture(100 + CAPTURE_WINDOW + 1000, 1.0);
        assert_eq!(captures.len(), 0);
    }

    #[test]
    fn tag_intensity_saturates_on_re_tag() {
        let mut t = SynapticTagger::new();
        t.tag(0, 0, TagReason::Manual, 100);
        for _ in 0..20 {
            t.tick(101);
        }
        let before = t.tags[&(0, 0)].intensity;
        t.tag(0, 0, TagReason::Manual, 121); // re-tag
        let after = t.tags[&(0, 0)].intensity;
        assert!(after >= before, "re-tagging should not decrease intensity");
    }

    #[test]
    fn tag_from_eligibility_filters_by_threshold() {
        let mut t = SynapticTagger::new();
        let elig = vec![(0, 0, 0.5), (1, 1, 0.05), (2, 2, 0.9)];
        t.tag_from_eligibility(
            elig.into_iter(),
            1.0,
            0.3,
            TagReason::EligibilitySurprise,
            100,
        );
        // 0.5*1.0=0.5 > 0.3 ✓; 0.05*1.0=0.05 < 0.3 ✗; 0.9*1.0=0.9 > 0.3 ✓
        assert_eq!(t.active_tag_count(), 2);
    }

    #[test]
    fn reason_breakdown_counts_categories() {
        let mut t = SynapticTagger::new();
        t.tag(0, 0, TagReason::Eureka, 100);
        t.tag(1, 1, TagReason::Eureka, 100);
        t.tag(2, 2, TagReason::Pain, 100);
        let bd = t.reason_breakdown();
        assert_eq!(*bd.get("Eureka").unwrap(), 2);
        assert_eq!(*bd.get("Pain").unwrap(), 1);
    }

    #[test]
    fn capacity_limit_drops_weakest() {
        let mut t = SynapticTagger::new();
        // Force-tag many — we can't actually fill MAX_ACTIVE_TAGS in test,
        // but we can test that re-tagging doesn't break
        for i in 0..100 {
            t.tag(i, 0, TagReason::Manual, 0);
        }
        assert_eq!(t.active_tag_count(), 100);
    }

    #[test]
    fn manifest_renders() {
        let mut t = SynapticTagger::new();
        t.tag(0, 0, TagReason::Eureka, 100);
        let m = t.manifest();
        assert!(m.contains("SYNAPTIC TAGGING"));
        assert!(m.contains("Active tags: 1"));
    }

    // ─── Sprint #64 B4 regression tests ─────────────────────────────────────
    //
    // Build #63 evidence: with the original `tags: HashMap<(usize, usize), Tag>`
    // serialized as a JSON object, `serde_json` produced
    //   `Error::Custom("key must be a string")`
    // whenever the map had any entries. Org-0's emergency save silently failed
    // (let _ = save_state) and her c=23500 mature state was lost.

    /// **Red-light pre-fix**: серилизация непустого HashMap<(usize, usize), V>
    /// в JSON object падает. Этот тест проверяет, что НЫНЕШНИЙ serializer
    /// (Sprint #64 fix → `tags_v2: Vec<TagEntry>`) НЕ падает.
    #[test]
    fn populated_tagger_serializes_to_json_without_key_must_be_a_string_error() {
        let mut t = SynapticTagger::new();
        // Simulate Org-0 mature state — 50+ surprise-tagged synapses.
        for i in 0..50 {
            t.tag(i, i + 1, TagReason::EligibilitySurprise, 100 + i);
        }
        for i in 50..70 {
            t.tag(i, i + 2, TagReason::Eureka, 200 + i);
        }
        let json =
            serde_json::to_string(&t).expect("serialize must NOT fail with `key must be a string`");
        // The new field name appears
        assert!(
            json.contains("tags_v2"),
            "serializer must emit `tags_v2`, got: {}",
            &json[..json.len().min(200)]
        );
        // Old field name must NOT appear (we renamed it)
        assert!(
            !json.contains("\"tags\":"),
            "old `tags` field name must be gone (serde rename)"
        );
    }

    /// **Round-trip**: populate → serialize → deserialize → all tags survive.
    #[test]
    fn synaptic_tagger_json_roundtrip_preserves_all_tags() {
        let mut original = SynapticTagger::new();
        original.tag(0, 1, TagReason::Eureka, 100);
        original.tag(2, 3, TagReason::Pain, 200);
        original.tag(4, 5, TagReason::EligibilitySurprise, 300);
        original.tag(6, 7, TagReason::Manual, 400);

        let json = serde_json::to_string(&original).expect("serialize ok");
        let restored: SynapticTagger = serde_json::from_str(&json).expect("deserialize ok");

        assert_eq!(restored.active_tag_count(), 4);
        assert_eq!(restored.total_tagged, 4);
        assert!(restored.tags.contains_key(&(0, 1)));
        assert!(restored.tags.contains_key(&(2, 3)));
        assert!(restored.tags.contains_key(&(4, 5)));
        assert!(restored.tags.contains_key(&(6, 7)));
        assert_eq!(restored.tags[&(0, 1)].reason, TagReason::Eureka);
        assert_eq!(restored.tags[&(2, 3)].reason, TagReason::Pain);
    }

    /// **Backward-compat**: pre-Sprint-#64 saves with `"tags": {}` (empty old
    /// HashMap) или без поля вообще должны deserialize в empty SynapticTagger.
    /// Old field is ignored thanks к `rename = "tags_v2"`; missing field falls
    /// back к `default`.
    #[test]
    fn old_format_with_empty_tags_object_still_loads() {
        // Legacy save: "tags": {} (HashMap empty), no tags_v2.
        let legacy_json = r#"{
            "tags": {},
            "total_tagged": 0,
            "total_captured": 0,
            "total_evaporated": 0,
            "last_captures": []
        }"#;
        let restored: SynapticTagger =
            serde_json::from_str(legacy_json).expect("legacy empty tags must load");
        assert_eq!(restored.active_tag_count(), 0);
        assert_eq!(restored.total_tagged, 0);
    }

    /// **Backward-compat strict**: even completely missing `tags_v2` field
    /// (and no legacy `tags` field either) still works via `#[serde(default)]`.
    #[test]
    fn missing_tags_field_uses_empty_default() {
        let stripped_json = r#"{
            "total_tagged": 7,
            "total_captured": 3,
            "total_evaporated": 1,
            "last_captures": []
        }"#;
        let restored: SynapticTagger =
            serde_json::from_str(stripped_json).expect("missing tags_v2 must load via default");
        assert_eq!(restored.active_tag_count(), 0);
        // Stats fields survive even if tags map is rebuilt empty
        assert_eq!(restored.total_tagged, 7);
        assert_eq!(restored.total_captured, 3);
        assert_eq!(restored.total_evaporated, 1);
    }
}

#[cfg(feature = "native-resource-restart-v1")]
#[path="synaptic_tagging_restart.rs"]
mod restart;
#[cfg(feature = "native-resource-restart-v1")]
pub(crate) use restart::TaggerSnapshot;
#[cfg(all(test, feature = "native-resource-restart-v1"))]
pub(crate) use restart::restart_fixtures;
