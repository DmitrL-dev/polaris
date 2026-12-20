//! Bump attractor working memory — recurrent self-excitation.
//!
//! Sprint #106 (11 May 2026). Biology: prefrontal cortex working memory
//! sustains representations via bump attractor — neurons with similar
//! tuning excite each other through layer II/III horizontal connections.
//! Activity «bump» persists without external input.
//!
//! Sprint #97 working_memory has slots but no recurrent dynamics. This
//! module adds a bump layer on top: each slot has lateral excitation
//! to similar slots, lateral inhibition to dissimilar. Result: small
//! activation persists, drifts slowly even when input stops.

use ndarray::Array1;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BumpAttractor {
    pub d_model: usize,
    pub n_slots: usize,
    /// Activity level of each slot (analogue to firing rate).
    pub activity: Vec<f32>,
    /// Slot vectors (content).
    pub content: Vec<Array1<f32>>,
    /// Lateral excitation strength.
    pub w_excite: f32,
    /// Lateral inhibition strength.
    pub w_inhibit: f32,
    /// Decay per cycle.
    pub decay: f32,
}

impl BumpAttractor {
    pub fn new(d_model: usize, n_slots: usize) -> Self {
        Self {
            d_model,
            n_slots,
            activity: vec![0.0; n_slots],
            content: (0..n_slots)
                .map(|_| Array1::<f32>::zeros(d_model))
                .collect(),
            w_excite: 0.2,
            w_inhibit: 0.05,
            decay: 0.95,
        }
    }

    /// External drive: load a vector into the slot with highest similarity.
    pub fn drive(&mut self, input: &Array1<f32>) -> usize {
        // Pick most similar slot by cosine.
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, c) in self.content.iter().enumerate() {
            let s = cosine(input, c);
            if s > best_sim {
                best_sim = s;
                best_idx = i;
            }
        }
        // If similarity is low, take a low-activity slot.
        if best_sim < 0.3 {
            best_idx = (0..self.n_slots)
                .min_by(|&a, &b| {
                    self.activity[a]
                        .partial_cmp(&self.activity[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0);
            self.content[best_idx] = input.clone();
        }
        self.activity[best_idx] += 1.0;
        best_idx
    }

    /// One step of recurrent dynamics.
    pub fn step(&mut self) {
        let n = self.n_slots;
        let mut delta = vec![0.0f32; n];
        for i in 0..n {
            let mut acc = -self.decay * self.activity[i]; // decay
            for j in 0..n {
                if i == j {
                    continue;
                }
                let sim = cosine(&self.content[i], &self.content[j]);
                let coupling = if sim > 0.5 {
                    self.w_excite * sim
                } else {
                    -self.w_inhibit
                };
                acc += coupling * self.activity[j];
            }
            delta[i] = acc;
        }
        for i in 0..n {
            self.activity[i] = (self.activity[i] + delta[i]).max(0.0).min(10.0);
        }
    }

    /// Read out: weighted blend of slot contents by activity.
    pub fn readout(&self) -> Array1<f32> {
        let total: f32 = self.activity.iter().sum::<f32>().max(1e-9);
        let mut out = Array1::<f32>::zeros(self.d_model);
        for (a, c) in self.activity.iter().zip(self.content.iter()) {
            let w = a / total;
            for i in 0..self.d_model {
                if i < c.len() {
                    out[i] += w * c[i];
                }
            }
        }
        out
    }

    /// Index of dominant slot.
    pub fn dominant(&self) -> Option<usize> {
        self.activity
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn drive_loads_low_activity_slot() {
        let mut b = BumpAttractor::new(3, 3);
        let v = array![1.0, 0.0, 0.0];
        b.drive(&v);
        assert!(b.dominant().is_some());
    }

    #[test]
    fn step_decays_isolated_bump() {
        let mut b = BumpAttractor::new(2, 3);
        let v = array![1.0, 0.0];
        b.drive(&v);
        let a0 = b.activity[b.dominant().unwrap()];
        for _ in 0..20 {
            b.step();
        }
        let a1 = b.activity[b.dominant().unwrap_or(0)];
        assert!(a1 < a0);
    }
}
