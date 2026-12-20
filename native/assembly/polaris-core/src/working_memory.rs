//! Working memory — slot-based scratchpad for intermediate computations.
//!
//! Sprint #97 (11 May 2026). Inspired by Differentiable Neural Computer.
//! RNN h carries everything compressed. Working memory has explicit
//! addressable slots — like a small CPU register file she can
//! intentionally read/write.
//!
//! Algorithm:
//!   - N slots × d_model f32 vectors.
//!   - Write: choose slot by content-addressing (cosine) or position.
//!   - Read: weighted blend of slots by query content-addressing.
//!   - Decay: optional aging of unused slots.

use ndarray::Array1;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WorkingMemory {
    pub d_model: usize,
    pub n_slots: usize,
    pub slots: Vec<Array1<f32>>,
    pub usage: Vec<f32>, // EMA of recent access
    pub decay_rate: f32,
}

impl WorkingMemory {
    pub fn new(d_model: usize, n_slots: usize) -> Self {
        let slots: Vec<Array1<f32>> = (0..n_slots)
            .map(|_| Array1::<f32>::zeros(d_model))
            .collect();
        Self {
            d_model,
            n_slots,
            slots,
            usage: vec![0.0; n_slots],
            decay_rate: 0.99,
        }
    }

    fn cosine(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..a.len().min(b.len()) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-9);
        dot / denom
    }

    /// Read: weighted blend of slots by similarity to query.
    pub fn read(&mut self, query: &Array1<f32>) -> Array1<f32> {
        if self.slots.is_empty() {
            return Array1::<f32>::zeros(self.d_model);
        }
        // Cosine similarities.
        let sims: Vec<f32> = self.slots.iter().map(|s| Self::cosine(query, s)).collect();
        // Softmax.
        let max_s = sims.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = sims.iter().map(|s| (s - max_s).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let weights: Vec<f32> = if sum > 0.0 {
            exps.iter().map(|e| e / sum).collect()
        } else {
            vec![1.0 / self.n_slots as f32; self.n_slots]
        };
        // Weighted sum.
        let mut out = Array1::<f32>::zeros(self.d_model);
        for (w, slot) in weights.iter().zip(self.slots.iter()) {
            for i in 0..self.d_model {
                if i < slot.len() {
                    out[i] += w * slot[i];
                }
            }
        }
        // Update usage.
        for (i, w) in weights.iter().enumerate() {
            self.usage[i] = self.decay_rate * self.usage[i] + (1.0 - self.decay_rate) * w;
        }
        out
    }

    /// Write to slot chosen by least-used heuristic.
    pub fn write(&mut self, value: Array1<f32>) -> usize {
        if value.len() != self.d_model {
            return usize::MAX;
        }
        let slot_idx = self
            .usage
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.slots[slot_idx] = value;
        self.usage[slot_idx] = 1.0; // mark fresh
        slot_idx
    }

    /// Tick to decay usage of all slots.
    pub fn tick(&mut self) {
        for u in &mut self.usage {
            *u *= self.decay_rate;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn write_and_read() {
        let mut m = WorkingMemory::new(2, 3);
        let v = array![1.0, 0.0];
        m.write(v.clone());
        let q = array![1.0, 0.0];
        let r = m.read(&q);
        assert!(r[0] > r[1]);
    }

    #[test]
    fn least_used_slot_picked() {
        let mut m = WorkingMemory::new(2, 3);
        let i1 = m.write(array![1.0, 0.0]);
        m.usage[i1] = 0.99;
        let i2 = m.write(array![0.0, 1.0]);
        assert_ne!(i1, i2);
    }
}
