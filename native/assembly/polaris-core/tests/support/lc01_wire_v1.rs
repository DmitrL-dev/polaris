//! Frozen data-only EngineVerdict wire layout at 9c5bd9a540fc8ac39c1cf0feed9b4333cc775120.
//! Field order, types, enum order, and names only. No conscience behavior.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsienceLaw {
    Truth,
    Measure,
    Sacrifice,
    Memory,
    Resonance,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DissonanceKind {
    Subtle,
    Moderate,
    Severe,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Consonance {
    pub law: ConsienceLaw,
    pub score: f32,
    pub dissonance: Option<DissonanceKind>,
    pub explanation: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EngineVerdict {
    pub cycle: usize,
    pub readings: Vec<Consonance>,
    pub total_cortisol_bump: f32,
    pub min_score: f32,
    pub weakest_law: Option<ConsienceLaw>,
}
