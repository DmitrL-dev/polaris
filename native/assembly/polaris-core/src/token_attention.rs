//! Token attention — sparse focus head over recent h history.
//!
//! Sprint #96 (11 May 2026). Architecture change. RNN cell carries
//! everything through h. Attention head allows sparse focus on
//! relevant past h states — what transformer attention does for
//! sequence models. This is single-head, very small, additive bias on
//! top of cell output.
//!
//! Algorithm:
//!   - Buffer last N h vectors (default 32)
//!   - Query: current h
//!   - Keys = past h vectors
//!   - Scores = dot(q, k) / sqrt(d)
//!   - Softmax → attention weights
//!   - Output = sum(weight_i * past_h_i)
//!
//! Returned as Array1<f32> same dim as h. Caller can blend with cell
//! output: blended = cell_h + alpha * attention_output.

use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttentionStats {
    pub max_weight: f32,
    pub entropy_norm: f32,
    pub n: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TokenAttention {
    pub d_model: usize,
    pub history: VecDeque<Array1<f32>>,
    pub max_history: usize,
    pub blend_alpha: f32,
}

impl TokenAttention {
    pub fn new(d_model: usize, max_history: usize) -> Self {
        Self {
            d_model,
            history: VecDeque::with_capacity(max_history),
            max_history,
            blend_alpha: 0.1,
        }
    }

    pub fn push(&mut self, h: Array1<f32>) {
        if h.len() != self.d_model {
            return;
        }
        self.history.push_back(h);
        while self.history.len() > self.max_history {
            self.history.pop_front();
        }
    }

    /// Compute attention output for a query.
    pub fn attend(&self, query: &Array1<f32>) -> Array1<f32> {
        self.attend_with_stats(query).0
    }

    pub fn attend_with_stats(&self, query: &Array1<f32>) -> (Array1<f32>, AttentionStats) {
        let mut out = Array1::<f32>::zeros(self.d_model);
        if self.history.is_empty() {
            return (out, AttentionStats::default());
        }
        let scale = (self.d_model as f32).sqrt();
        // Scores.
        let mut scores: Vec<f32> = self
            .history
            .iter()
            .map(|k| {
                let mut dot = 0.0f32;
                for i in 0..self.d_model.min(k.len()).min(query.len()) {
                    dot += k[i] * query[i];
                }
                dot / scale
            })
            .collect();
        // Softmax stable.
        let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        if sum_exp > 0.0 {
            for s in &mut scores {
                *s /= sum_exp;
            }
        }
        let stats = attention_stats_from_weights(&scores);
        // Weighted sum.
        for (w, v) in scores.iter().zip(self.history.iter()) {
            for i in 0..self.d_model {
                if i < v.len() {
                    out[i] += w * v[i];
                }
            }
        }
        (out, stats)
    }

    /// Blend attention output additively into a base h.
    pub fn blend(&self, base: &Array1<f32>, attn: &Array1<f32>) -> Array1<f32> {
        let mut out = base.clone();
        for i in 0..out.len().min(attn.len()) {
            out[i] += self.blend_alpha * attn[i];
        }
        out
    }
}

fn attention_stats_from_weights(weights: &[f32]) -> AttentionStats {
    if weights.is_empty() {
        return AttentionStats::default();
    }
    let total: f32 = weights.iter().copied().filter(|v| v.is_finite()).sum();
    if !total.is_finite() || total <= 0.0 {
        return AttentionStats {
            n: weights.len(),
            ..AttentionStats::default()
        };
    }
    let mut max_weight = 0.0_f32;
    let mut entropy = 0.0_f32;
    for &w in weights {
        let p = (w / total).clamp(1.0e-12, 1.0);
        max_weight = max_weight.max(p);
        entropy -= p * p.ln();
    }
    AttentionStats {
        max_weight,
        entropy_norm: entropy / (weights.len() as f32).ln().max(1.0e-6),
        n: weights.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn attend_with_empty_returns_zero() {
        let a = TokenAttention::new(4, 8);
        let q = array![1.0, 0.0, 0.0, 0.0];
        let out = a.attend(&q);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn attention_weighted_sum() {
        let mut a = TokenAttention::new(2, 4);
        a.push(array![1.0, 0.0]);
        a.push(array![0.0, 1.0]);
        let q = array![1.0, 0.0]; // should attend more to first
        let out = a.attend(&q);
        assert!(out[0] > out[1]);
    }

    #[test]
    fn attend_with_stats_reports_softmax_shape() {
        let mut a = TokenAttention::new(2, 4);
        a.push(array![1.0, 0.0]);
        a.push(array![0.0, 1.0]);
        let q = array![1.0, 0.0];
        let (_out, stats) = a.attend_with_stats(&q);
        assert_eq!(stats.n, 2);
        assert!(stats.max_weight > 0.5);
        assert!(stats.entropy_norm > 0.0 && stats.entropy_norm <= 1.0);
    }

    #[test]
    fn blend_adds_scaled() {
        let a = TokenAttention::new(2, 4);
        let base = array![1.0, 1.0];
        let attn = array![1.0, 1.0];
        let blended = a.blend(&base, &attn);
        assert!(blended[0] > 1.0);
    }
}
