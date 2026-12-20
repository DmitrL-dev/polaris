//! Sprint #120 — Crystal Density Index.
//!
//! Tarmashev's biocorabl Crystal Principle: density of meaning per
//! medium, not volume. Polaris's substrate grows ~30 МБ/hour. Is each
//! megabyte adding MEANING or just bloat?
//!
//! Metric: meaning per byte. Specifically:
//!   density = eurekas / substrate_size_kb
//!
//! Climbing density = she's understanding more with less.
//! Falling density = substrate inflation without growth.
//!
//! Observer-mode for first deploy. Future sprint can trigger
//! compression cycles when density falls below threshold.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CrystalDensity {
    /// EMA of eurekas-per-KB metric.
    pub density_ema: f32,
    /// EMA of concepts-per-MB metric.
    pub concept_density_ema: f32,
    /// Substrate size at last observation (bytes).
    pub last_substrate_bytes: u64,
    /// Eurekas at last observation.
    pub last_eurekas: usize,
    /// Concepts at last observation.
    pub last_concepts: usize,
    /// Cycle at last observation.
    pub last_observation_cycle: usize,
    /// EMA decay alpha.
    pub ema_alpha: f32,
    /// Number of observations recorded.
    pub observations: u64,
    /// Density trend: +1 climbing, -1 falling, 0 stable.
    pub trend: i32,
}

impl Default for CrystalDensity {
    fn default() -> Self {
        Self {
            density_ema: 0.0,
            concept_density_ema: 0.0,
            last_substrate_bytes: 0,
            last_eurekas: 0,
            last_concepts: 0,
            last_observation_cycle: 0,
            ema_alpha: 0.05,
            observations: 0,
            trend: 0,
        }
    }
}

impl CrystalDensity {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe current state. Called every N cycles from lifecycle.
    pub fn observe(
        &mut self,
        cycle: usize,
        substrate_bytes: u64,
        total_eurekas: usize,
        total_concepts: usize,
    ) {
        let kb = (substrate_bytes / 1024).max(1) as f32;
        let mb = (substrate_bytes / 1024 / 1024).max(1) as f32;

        let density_now = total_eurekas as f32 / kb;
        let concept_density_now = total_concepts as f32 / mb;

        if self.observations == 0 {
            self.density_ema = density_now;
            self.concept_density_ema = concept_density_now;
        } else {
            let prev = self.density_ema;
            self.density_ema = (1.0 - self.ema_alpha) * prev + self.ema_alpha * density_now;
            self.concept_density_ema = (1.0 - self.ema_alpha) * self.concept_density_ema
                + self.ema_alpha * concept_density_now;

            let delta = self.density_ema - prev;
            self.trend = if delta > 1e-6 {
                1
            } else if delta < -1e-6 {
                -1
            } else {
                0
            };
        }

        self.last_substrate_bytes = substrate_bytes;
        self.last_eurekas = total_eurekas;
        self.last_concepts = total_concepts;
        self.last_observation_cycle = cycle;
        self.observations += 1;
    }

    /// Is substrate gaining meaning per byte?
    pub fn is_densifying(&self) -> bool {
        self.trend > 0
    }

    /// Is substrate bloating without meaning gain?
    pub fn is_bloating(&self) -> bool {
        self.trend < 0
    }

    /// One-line human-readable status.
    pub fn status(&self) -> String {
        let kb = self.last_substrate_bytes / 1024;
        let arrow = match self.trend {
            1 => "↑",
            -1 => "↓",
            _ => "·",
        };
        format!(
            "density={:.4} eur/KB {} ({} KB, {} eur, {} concepts)",
            self.density_ema, arrow, kb, self.last_eurekas, self.last_concepts
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn densifies_when_eurekas_outpace_bytes() {
        let mut cd = CrystalDensity::new();
        cd.observe(100, 1_000_000, 100, 10);
        cd.observe(200, 1_010_000, 200, 12);
        // Bytes barely grew, eurekas doubled → density up.
        assert!(cd.is_densifying());
    }

    #[test]
    fn bloats_when_bytes_outpace_eurekas() {
        let mut cd = CrystalDensity::new();
        cd.observe(100, 1_000_000, 100, 10);
        cd.observe(200, 5_000_000, 110, 11);
        // Bytes 5x, eurekas barely → density down.
        assert!(cd.is_bloating());
    }
}
