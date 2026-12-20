//! Sprint #122 — Cell Assemblies (Hebb 1949).
//!
//! Detect groups of neurons that fire together (binding hypothesis).
//! Each cycle: extract which neurons exceeded threshold. Hash the set.
//! If the same pattern fires N>3 times → register as an Assembly.
//!
//! Second level of meaning emerges: assemblies as units, not just
//! individual neurons. Concepts can reference assemblies by ID.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Assembly {
    pub id: u64,
    pub neuron_indices: Vec<usize>,
    pub fire_count: u64,
    pub first_fired_cycle: usize,
    pub last_fired_cycle: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CellAssemblies {
    /// Hash of co-active set → Assembly.
    pub assemblies: HashMap<u64, Assembly>,
    /// Activation threshold (above this counts as «firing»).
    pub fire_threshold: f32,
    /// Min co-occurrences before promoting to Assembly.
    pub min_observations: u64,
    /// Pending: hash → count of observations before promotion.
    pub pending_counts: HashMap<u64, u64>,
    /// Next assembly ID.
    pub next_id: u64,
    /// Max assemblies retained (LRU evict).
    pub max_assemblies: usize,
}

impl Default for CellAssemblies {
    fn default() -> Self {
        Self {
            assemblies: HashMap::new(),
            // Sprint #122-tune (11 May 2026 evening): production test
            // showed 0 assemblies promoted over 15K cycles at threshold 0.5.
            // Polaris's post-MESU-reset activations cluster in 0.1-0.4
            // range with only ~5% (56/1127) crossing 0.5. The exact-set
            // hashing then rarely repeats. Lower threshold to 0.3 widens
            // the band, and drop min_observations to 3 — both make
            // assembly formation realistic at observed activation scale.
            fire_threshold: 0.3,
            min_observations: 3,
            pending_counts: HashMap::new(),
            next_id: 1,
            max_assemblies: 256,
        }
    }
}

impl CellAssemblies {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe activation vector. Returns Assembly id if a known
    /// assembly fired, or None.
    pub fn observe(&mut self, cycle: usize, h: &[f32]) -> Option<u64> {
        // Find firing neurons.
        let mut active: Vec<usize> = h
            .iter()
            .enumerate()
            .filter(|(_, &v)| v.abs() >= self.fire_threshold)
            .map(|(i, _)| i)
            .collect();
        if active.len() < 2 || active.len() > 100 {
            // Either too sparse to count as assembly or too dense to be meaningful.
            // Sprint #122-tune: raised upper bound 50→100 so we accept the
            // typical ~56 active neurons from sparse coding output.
            return None;
        }
        active.sort();
        let hash = Self::hash_pattern(&active);

        // Known assembly?
        if let Some(asm) = self.assemblies.get_mut(&hash) {
            asm.fire_count += 1;
            asm.last_fired_cycle = cycle;
            return Some(asm.id);
        }

        // Pending? Increment count.
        let count = self.pending_counts.entry(hash).or_insert(0);
        *count += 1;

        if *count >= self.min_observations {
            // Promote to Assembly.
            let id = self.next_id;
            self.next_id += 1;
            self.assemblies.insert(
                hash,
                Assembly {
                    id,
                    neuron_indices: active,
                    fire_count: *count,
                    first_fired_cycle: cycle,
                    last_fired_cycle: cycle,
                },
            );
            self.pending_counts.remove(&hash);

            // LRU evict if over cap.
            if self.assemblies.len() > self.max_assemblies {
                if let Some((&oldest_hash, _)) = self
                    .assemblies
                    .iter()
                    .min_by_key(|(_, a)| a.last_fired_cycle)
                {
                    self.assemblies.remove(&oldest_hash);
                }
            }
            return Some(id);
        }

        None
    }

    /// FNV-1a hash of sorted indices.
    fn hash_pattern(indices: &[usize]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &i in indices {
            h ^= i as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    pub fn assembly_count(&self) -> usize {
        self.assemblies.len()
    }
    pub fn pending_count(&self) -> usize {
        self.pending_counts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_pattern_becomes_assembly() {
        let mut ca = CellAssemblies::new();
        ca.fire_threshold = 0.5;
        ca.min_observations = 3;
        let h = vec![0.0, 0.7, 0.0, 0.8, 0.0, 0.6];
        for c in 0..5 {
            ca.observe(c, &h);
        }
        assert_eq!(
            ca.assemblies.len(),
            1,
            "should promote after min_observations"
        );
    }
}
