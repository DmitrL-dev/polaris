//! Data-only snapshot of HopfieldMemory at c824cbea9c730ebf78efab6a709ca57db863f23d.
//! Freeze existing checkpoint field order and types; no behavioral implementation.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct HopfieldMemory {
    pub memory: Array2<f32>,
    pub beta: f32,
    pub d_model: usize,
    pub max_memories: usize,
    pub n_stored: usize,
    #[serde(default)]
    pub ring_head: usize,
    pub total_retrievals: u64,
    pub total_stores: u64,
}
