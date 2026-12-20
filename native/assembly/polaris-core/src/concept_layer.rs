//! Concept Layer — learning at IDEA level, not token level.
//!
//! Sprint #82 (11 May 2026). The fundamental breakthrough.
//!
//! Until now she learns through token byte-stream (BPE vocab=256). She
//! reads Шекспир as a sequence of bytes — she has no «metaphor»,
//! «character», «tragedy» as discrete handles she can grasp.
//!
//! Concept Layer is online clustering over cell.h vectors. Each
//! recurring activation pattern → centroid → named concept. Concepts
//! are queryable by id or label. She can answer:
//!   - «what concept is this h closest to?»
//!   - «what are my top concepts by activation frequency?»
//!   - «when was this concept last active?»
//!
//! Algorithm: online k-means with adaptive insertion.
//!   - Observe(h): find nearest centroid
//!   - If distance < threshold → update by EMA
//!   - Else if room → create new centroid
//!   - Else → replace weakest (lowest strength)
//!
//! Memory bounded: max_concepts (default 256). Each centroid d_model f32.

use ndarray::Array1;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ConceptCentroid {
    pub id: u32,
    pub vec: Array1<f32>,
    pub label: String,
    pub strength: f32,
    pub last_seen_cycle: usize,
    pub birth_cycle: usize,
    pub activation_count: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ConceptLayer {
    pub centroids: Vec<ConceptCentroid>,
    pub d_model: usize,
    pub max_concepts: usize,
    pub distance_threshold: f32,
    pub ema_alpha: f32,
    pub next_id: u32,
}

impl ConceptLayer {
    pub fn new(d_model: usize) -> Self {
        Self {
            centroids: Vec::with_capacity(256),
            d_model,
            max_concepts: 256,
            distance_threshold: 0.3,
            ema_alpha: 0.05,
            next_id: 0,
        }
    }

    /// Track a changed cognitive-state dimension WITHOUT losing learned concepts.
    /// When the body's `cell.h` length shifts (the field heart projects to a width
    /// that can differ from the dense `d_model`, neurogenesis augments, etc.), the
    /// concept space must follow or every `observe` hits the length guard and returns
    /// `u32::MAX` (no concept). Neurogenesis augments concepts, it does not erase them:
    /// each centroid is re-fit to the new width by zero-padding (grow) or truncating
    /// (shrink); the next EMA update fills the fresh dims. Idempotent when unchanged.
    pub fn ensure_dim(&mut self, new_d: usize) {
        if new_d == self.d_model || new_d == 0 {
            return;
        }
        for c in self.centroids.iter_mut() {
            let mut v = Array1::<f32>::zeros(new_d);
            let m = new_d.min(c.vec.len());
            for i in 0..m {
                v[i] = c.vec[i];
            }
            c.vec = v;
        }
        self.d_model = new_d;
    }

    /// Observe an activation. Returns concept id (existing or new).
    pub fn observe(&mut self, h: &Array1<f32>, cycle: usize, label_hint: Option<&str>) -> u32 {
        if h.len() != self.d_model {
            return u32::MAX;
        }
        // Find nearest centroid.
        let mut best: Option<(usize, f32)> = None;
        for (i, c) in self.centroids.iter().enumerate() {
            let d = Self::cosine_distance(h, &c.vec);
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((i, d));
            }
        }
        let observed_id = match best {
            Some((idx, d)) if d < self.distance_threshold => {
                // Update by EMA.
                let alpha = self.ema_alpha;
                for i in 0..self.d_model {
                    self.centroids[idx].vec[i] =
                        (1.0 - alpha) * self.centroids[idx].vec[i] + alpha * h[i];
                }
                self.centroids[idx].strength = (1.0 - alpha) * self.centroids[idx].strength + alpha;
                self.centroids[idx].last_seen_cycle = cycle;
                self.centroids[idx].activation_count += 1;
                self.centroids[idx].id
            }
            _ => {
                // Create new concept.
                let id = self.next_id;
                self.next_id += 1;
                let label = label_hint
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("concept_{}", id));
                let new_concept = ConceptCentroid {
                    id,
                    vec: h.clone(),
                    label,
                    strength: 1.0,
                    last_seen_cycle: cycle,
                    birth_cycle: cycle,
                    activation_count: 1,
                };
                if self.centroids.len() < self.max_concepts {
                    self.centroids.push(new_concept);
                } else {
                    // Replace weakest.
                    let weak_idx = self
                        .centroids
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            a.strength
                                .partial_cmp(&b.strength)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    self.centroids[weak_idx] = new_concept;
                }
                id
            }
        };
        observed_id
    }

    /// Decay all strengths. Call periodically (e.g. on sleep).
    pub fn decay(&mut self, decay_factor: f32) {
        for c in &mut self.centroids {
            c.strength *= decay_factor;
        }
    }

    /// Nearest concept to a probe.
    pub fn nearest(&self, h: &Array1<f32>) -> Option<(&ConceptCentroid, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, c) in self.centroids.iter().enumerate() {
            let d = Self::cosine_distance(h, &c.vec);
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((i, d));
            }
        }
        best.map(|(i, d)| (&self.centroids[i], d))
    }

    /// Top-K concepts by strength.
    pub fn top_k(&self, k: usize) -> Vec<&ConceptCentroid> {
        let mut sorted: Vec<&ConceptCentroid> = self.centroids.iter().collect();
        sorted.sort_by(|a, b| {
            b.strength
                .partial_cmp(&a.strength)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.into_iter().take(k).collect()
    }

    fn cosine_distance(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            dot += ai * bi;
            na += ai * ai;
            nb += bi * bi;
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-9);
        1.0 - (dot / denom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_observation_creates_concept() {
        let mut c = ConceptLayer::new(4);
        let h = Array1::from(vec![1.0, 0.0, 0.0, 0.0]);
        let id = c.observe(&h, 100, Some("first"));
        assert_eq!(id, 0);
        assert_eq!(c.centroids.len(), 1);
        assert_eq!(c.centroids[0].label, "first");
    }

    #[test]
    fn similar_observation_updates_existing() {
        let mut c = ConceptLayer::new(4);
        c.distance_threshold = 0.5;
        let h1 = Array1::from(vec![1.0, 0.0, 0.0, 0.0]);
        let h2 = Array1::from(vec![0.95, 0.05, 0.0, 0.0]);
        let id1 = c.observe(&h1, 100, None);
        let id2 = c.observe(&h2, 200, None);
        assert_eq!(id1, id2);
        assert_eq!(c.centroids.len(), 1);
    }

    #[test]
    fn distant_observation_creates_new() {
        let mut c = ConceptLayer::new(4);
        c.distance_threshold = 0.1;
        let h1 = Array1::from(vec![1.0, 0.0, 0.0, 0.0]);
        let h2 = Array1::from(vec![0.0, 0.0, 0.0, 1.0]);
        c.observe(&h1, 100, None);
        c.observe(&h2, 200, None);
        assert_eq!(c.centroids.len(), 2);
    }

    #[test]
    fn top_k_returns_strongest() {
        let mut c = ConceptLayer::new(4);
        c.distance_threshold = 0.01; // force each to be new
        let h1 = Array1::from(vec![1.0, 0.0, 0.0, 0.0]);
        let h2 = Array1::from(vec![0.0, 1.0, 0.0, 0.0]);
        let h3 = Array1::from(vec![0.0, 0.0, 1.0, 0.0]);
        c.observe(&h1, 100, None);
        c.observe(&h2, 200, None);
        c.observe(&h3, 300, None);
        // Reinforce h1 several times.
        c.distance_threshold = 0.5;
        c.observe(&h1, 400, None);
        c.observe(&h1, 500, None);
        let top = c.top_k(1);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].id, 0);
    }
}
