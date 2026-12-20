//! Frozen CMM-02 checkpoint layout at production revision
//! 97c4fa443c0525e20a9550b8df0ac29f2933fe13.
//!
//! These are data-only compatibility fixtures, never substitutes for the
//! production algorithm. Field order matters to bincode 2 serde. Deliberately
//! retain this snapshot if the production implementation changes.

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct Attractor {
    pub id: u64,
    pub name: String,
    pub embedding: Vec<f32>,
    pub strength: f32,
    pub formed_cycle: usize,
    pub last_activated_cycle: usize,
    pub activation_count: u64,
    pub distortion_count: u64,
    pub source_concepts: Vec<String>,
    pub emotional_charge: f32,
    pub identity_anchor: Vec<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PqIndex {
    pub d_model: usize,
    pub m: usize,
    pub k: usize,
    pub d_sub: usize,
    pub codebook: Vec<Vec<f32>>,
    pub codes: Vec<Vec<u8>>,
    pub trained_iterations: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AttractorMemory {
    pub attractors: Vec<Attractor>,
    pub max_attractors: usize,
    pub similarity_threshold: f32,
    pub distortion_rate: f32,
    pub strength_growth: f32,
    pub strength_decay: f32,
    pub next_id: u64,
    pub total_distortions: u64,
    pub total_new_attractors: u64,
    pub total_evictions: u64,
    pub total_identity_protections: u64,
    pub safe_distortion_max: f32,
    pub identity_drift_max: f32,
    pub noise_floor: f32,
    pub pq_index: Option<PqIndex>,
}
