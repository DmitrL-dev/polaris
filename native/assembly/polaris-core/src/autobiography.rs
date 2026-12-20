//! Autobiography — Narrative compiler with closed feedback loop.
//!
//! Ablation proved this is CRITICAL (organism dies without it, score -200).
//! The closed feedback loop (narrative_embedding -> goal selection) improved
//! Eurekas by +117% and eliminated stagnations.
//!
//! Key mechanism: narrative_embedding slowly drifts via EMA as life events
//! accumulate, then biases goal selection in IntrinsicMotivation.

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_story_origin;

#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) mod c1_checkpoint;

use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// A recorded life episode
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Episode {
    pub cycle: usize,
    pub action: String,
    pub reward: f32,
    pub event_type: String,
}

/// Autobiographical narrative module
#[derive(Serialize, Deserialize, Clone)]
pub struct Autobiography {
    /// The narrative embedding vector — the organism's "sense of self"
    pub narrative_embedding: Array1<f32>,
    /// Life story episodes; weave evicts one at length >= 50, heritage appends are unbounded.
    #[cfg(not(feature = "c1-replay-v1"))]
    pub life_story: VecDeque<String>,
    #[cfg(feature = "c1-replay-v1")]
    life_story: VecDeque<String>,
    /// Private origin witness: only empty story implies native head zero.
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_empty_story_head_zero: bool,
    /// Peak narrative — the most impactful experience (placenta knowledge)
    peak_narrative: Option<String>,
    /// Peak reward — threshold for replacing peak narrative
    peak_reward: f32,
    /// Max episodes to retain
    max_episodes: usize,
    /// Accumulated events since last weave
    accumulated_events: Vec<Episode>,
    /// Last narrative update cycle
    last_update_cycle: usize,
    /// Update interval (cycles between narrative weaves)
    update_interval: usize,
    /// EMA decay factor for narrative embedding
    ema_alpha: f32,
    /// Dimension of the embedding
    d_model: usize,
}

impl Autobiography {
    pub fn new(d_model: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let narrative_embedding = Array1::from_shape_fn(d_model, |_| rng.gen_range(-0.1..0.1));

        Self {
            narrative_embedding,
            life_story: VecDeque::with_capacity(50),
            #[cfg(feature = "c1-replay-v1")]
            c1_empty_story_head_zero: true,
            peak_narrative: None,
            peak_reward: 0.0,
            max_episodes: 10,
            accumulated_events: Vec::new(),
            last_update_cycle: 0,
            update_interval: 200,
            ema_alpha: 0.1,
            d_model,
        }
    }

    /// Borrow the native narrative queue without changing its storage.
    pub fn life_story(&self) -> &VecDeque<String> { &self.life_story }

    /// Preserve heritage append semantics, including queues longer than fifty.
    pub fn append_inherited_story(&mut self, story: String) {
        self.life_story.push_back(story);
    }

    /// Record an event for later narrative weaving
    pub fn record_event(&mut self, cycle: usize, action: &str, reward: f32, event_type: &str) {
        self.accumulated_events.push(Episode {
            cycle,
            action: action.to_string(),
            reward,
            event_type: event_type.to_string(),
        });

        // Check if it's time to weave the narrative
        if cycle - self.last_update_cycle >= self.update_interval {
            self.weave_narrative(cycle);
        }
    }

    /// Weave accumulated events into a narrative and update the embedding
    fn weave_narrative(&mut self, cycle: usize) {
        if self.accumulated_events.is_empty() {
            self.last_update_cycle = cycle;
            return;
        }

        // Sort by absolute reward to find the most impactful events
        let mut events = self.accumulated_events.clone();
        events.sort_by(|a, b| b.reward.abs().partial_cmp(&a.reward.abs()).unwrap());
        let top_events: Vec<&Episode> = events.iter().take(self.max_episodes).collect();

        // Create a narrative string from top events
        let top_reward = top_events.first().map(|e| e.reward).unwrap_or(0.0);
        let story: String = top_events
            .iter()
            .map(|e| {
                if e.event_type == "placenta_knowledge" {
                    // For knowledge facts, show the actual content
                    e.action.clone()
                } else {
                    format!("{}(r={:.1})", e.action, e.reward)
                }
            })
            .collect::<Vec<_>>()
            .join(" ");

        if !story.is_empty() {
            if self.life_story.len() >= 50 {
                self.life_story.pop_front();
            }
            self.life_story.push_back(story.clone());

            // Update peak narrative if this weave contains high-value knowledge
            if top_reward >= 2.0 && top_reward >= self.peak_reward {
                self.peak_narrative = Some(story);
                self.peak_reward = top_reward;
            }
        }

        // Update narrative embedding via content-based hash
        // This creates a deterministic embedding shift based on what the organism experienced
        let mut new_embedding = Array1::zeros(self.d_model);
        for (i, event) in top_events.iter().enumerate() {
            let weight = event.reward.abs() / (i as f32 + 1.0);
            let action_hash = Self::hash_action(&event.action);
            for j in 0..self.d_model {
                // Distribute the event's influence across embedding dimensions
                let phase = (action_hash as f32 * (j as f32 + 1.0) * 0.618033988).sin();
                new_embedding[j] += weight * phase;
            }
        }

        // Normalize
        let norm: f32 = new_embedding.mapv(|v: f32| v * v).sum().sqrt();
        if norm > 1e-8 {
            new_embedding /= norm;
        }

        // EMA update: slowly drift the narrative embedding
        self.narrative_embedding =
            &self.narrative_embedding * (1.0 - self.ema_alpha) + &new_embedding * self.ema_alpha;

        self.last_update_cycle = cycle;
        self.accumulated_events.clear();
    }

    /// Simple string hash for deterministic embedding
    fn hash_action(action: &str) -> u64 {
        let mut hash: u64 = 5381;
        for byte in action.bytes() {
            hash = hash.wrapping_mul(33).wrapping_add(byte as u64);
        }
        hash
    }

    /// Get narrative influence: cosine similarity between state and narrative
    /// This is the key output that feeds back into goal selection
    pub fn get_narrative_influence(&self, state_vector: &Array1<f32>) -> f32 {
        let dot = self.narrative_embedding.dot(state_vector);
        let norm_a = self.narrative_embedding.mapv(|v| v * v).sum().sqrt();
        let norm_b = state_vector.mapv(|v| v * v).sum().sqrt();

        if norm_a < 1e-8 || norm_b < 1e-8 {
            return 0.5;
        }

        let cosine_sim = dot / (norm_a * norm_b);
        // Convert [-1, 1] to [0, 1]
        (cosine_sim + 1.0) / 2.0
    }

    /// Get the most meaningful narrative (peak > latest)
    pub fn latest_narrative(&self) -> String {
        // Return peak narrative (knowledge) if it exists, otherwise latest
        if let Some(ref peak) = self.peak_narrative {
            peak.clone()
        } else {
            self.life_story.back().cloned().unwrap_or_default()
        }
    }

    /// Get raw narrative embedding for passing to IntrinsicMotivation
    pub fn embedding(&self) -> &Array1<f32> {
        &self.narrative_embedding
    }

    /// Resize narrative embedding to match a new d_model.
    /// Pads with small random values (grow) or truncates (shrink).
    pub fn resize_embedding(&mut self, new_d_model: usize) {
        if new_d_model == self.d_model {
            return;
        }
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let copy_d = self.d_model.min(new_d_model);
        let mut new_emb = Array1::from_shape_fn(new_d_model, |_| rng.gen_range(-0.01..0.01));
        for i in 0..copy_d {
            new_emb[i] = self.narrative_embedding[i];
        }
        self.narrative_embedding = new_emb;
        self.d_model = new_d_model;
        eprintln!(
            "[AUTOBIOGRAPHY] Embedding resized to d_model={}",
            new_d_model
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_record_and_weave() {
        let mut auto = Autobiography::new(16);
        // Record events over 200 cycles
        for i in 0..210 {
            auto.record_event(i, "print(x)", 0.5, "eureka");
        }
        assert!(!auto.life_story.is_empty());
    }

    #[test]
    fn test_narrative_influence() {
        let auto = Autobiography::new(16);
        let state = Array1::from_vec(vec![0.1; 16]);
        let influence = auto.get_narrative_influence(&state);
        assert!(influence >= 0.0 && influence <= 1.0);
    }

    #[test]
    fn test_embedding_drifts() {
        let mut auto = Autobiography::new(16);
        let emb_before = auto.narrative_embedding.clone();

        for i in 0..250 {
            auto.record_event(
                i,
                &format!("action_{}", i % 5),
                (i % 3) as f32 - 1.0,
                "learn",
            );
        }

        // Embedding should have drifted
        let diff: f32 = (&auto.narrative_embedding - &emb_before)
            .mapv(|v| v.abs())
            .sum();
        assert!(
            diff > 0.01,
            "Embedding should drift after narrative weaving"
        );
    }
}
