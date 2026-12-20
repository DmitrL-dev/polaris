//! Genotype — Polaris's inheritable architectural DNA.
//!
//! Until now, ARP/meiosis only recombined WEIGHTS. Two organisms with the
//! same architecture exchanged learned synapses. That's like exchanging
//! memories — useful, but not how biology evolves.
//!
//! Real species-level evolution requires ARCHITECTURAL inheritance. Body
//! plan is encoded in DNA, not in synaptic weights. The DNA mutates, gets
//! selected, and produces structurally different offspring.
//!
//! This module provides:
//!   - Genotype struct — the heritable architectural choices
//!   - mutate() — single-locus mutation (rare, small effect size)
//!   - cross() — meiotic recombination of two genotypes
//!   - express() — read DNA into runtime parameters
//!
//! Phase 24 — Species Layer. New paradigm: phenotype = (genotype × experience).
//! Two organisms can have identical experience but different genotypes →
//! different organisms. Children can have new combinations no parent had.

use crate::hypothalamus::Niche;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ─── Tunable mutation rates ──────────────────────────────────────────────────

/// Probability that ANY locus mutates per reproductive event
pub const GENOTYPE_MUTATION_RATE: f32 = 0.10;
/// Of mutations, fraction that are MAJOR (e.g. niche change)
pub const MAJOR_MUTATION_FRAC: f32 = 0.05;

// ─── Drive baseline gene ─────────────────────────────────────────────────────

/// Per-drive multiplicative bias. This is what differentiates niches at
/// architectural level — encoded as gene values, not hardcoded enum.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DriveBaselineGene {
    pub hunger: f32,
    pub curiosity: f32,
    pub mastery: f32,
    pub affiliation: f32,
    pub reproduction: f32,
    pub sleep: f32,
    pub substrate: f32,
    pub reflection: f32,
}

impl DriveBaselineGene {
    /// Generalist baseline — all drives equal
    pub fn balanced() -> Self {
        Self {
            hunger: 1.0,
            curiosity: 1.0,
            mastery: 1.0,
            affiliation: 1.0,
            reproduction: 1.0,
            sleep: 1.0,
            substrate: 1.0,
            reflection: 1.0,
        }
    }

    /// Build from a Niche (compatibility with hypothalamus.rs)
    pub fn from_niche(niche: &Niche) -> Self {
        let map = niche.baseline();
        Self {
            hunger: *map.get(&crate::hypothalamus::Drive::Hunger).unwrap_or(&1.0),
            curiosity: *map
                .get(&crate::hypothalamus::Drive::Curiosity)
                .unwrap_or(&1.0),
            mastery: *map
                .get(&crate::hypothalamus::Drive::Mastery)
                .unwrap_or(&1.0),
            affiliation: *map
                .get(&crate::hypothalamus::Drive::Affiliation)
                .unwrap_or(&1.0),
            reproduction: *map
                .get(&crate::hypothalamus::Drive::Reproduction)
                .unwrap_or(&1.0),
            sleep: *map.get(&crate::hypothalamus::Drive::Sleep).unwrap_or(&1.0),
            substrate: *map
                .get(&crate::hypothalamus::Drive::Substrate)
                .unwrap_or(&1.0),
            reflection: *map
                .get(&crate::hypothalamus::Drive::Reflection)
                .unwrap_or(&1.0),
        }
    }

    /// Render as HashMap for direct use with Hypothalamus.baseline
    pub fn to_map(&self) -> HashMap<crate::hypothalamus::Drive, f32> {
        use crate::hypothalamus::Drive::*;
        let mut m = HashMap::new();
        m.insert(Hunger, self.hunger);
        m.insert(Curiosity, self.curiosity);
        m.insert(Mastery, self.mastery);
        m.insert(Affiliation, self.affiliation);
        m.insert(Reproduction, self.reproduction);
        m.insert(Sleep, self.sleep);
        m.insert(Substrate, self.substrate);
        m.insert(Reflection, self.reflection);
        m
    }

    /// Crossover at gene level: each locus from one of two parents (50/50)
    pub fn cross(a: &Self, b: &Self, rng: &mut impl Rng) -> Self {
        let mut pick = |x: f32, y: f32| if rng.gen::<f32>() < 0.5 { x } else { y };
        Self {
            hunger: pick(a.hunger, b.hunger),
            curiosity: pick(a.curiosity, b.curiosity),
            mastery: pick(a.mastery, b.mastery),
            affiliation: pick(a.affiliation, b.affiliation),
            reproduction: pick(a.reproduction, b.reproduction),
            sleep: pick(a.sleep, b.sleep),
            substrate: pick(a.substrate, b.substrate),
            reflection: pick(a.reflection, b.reflection),
        }
    }

    /// Mutate ONE drive baseline by ±20%, clamped to [0.3, 2.5]
    pub fn mutate_one(&mut self, rng: &mut impl Rng) {
        let idx = rng.gen_range(0..8);
        let delta = rng.gen_range(-0.2..0.2);
        let val = match idx {
            0 => &mut self.hunger,
            1 => &mut self.curiosity,
            2 => &mut self.mastery,
            3 => &mut self.affiliation,
            4 => &mut self.reproduction,
            5 => &mut self.sleep,
            6 => &mut self.substrate,
            _ => &mut self.reflection,
        };
        *val = (*val + delta).clamp(0.3, 2.5);
    }
}

// ─── Plasticity rule mix gene ────────────────────────────────────────────────

/// Polaris has multiple local learning rules (CLAPP, FFA, RT-EDL, BPTT, Oja).
/// The genotype encodes the BLEND — what fraction of updates each rule contributes.
/// Different organisms may evolve different blends.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PlasticityMixGene {
    pub bptt_weight: f32,
    pub clapp_weight: f32,
    pub ffa_weight: f32,
    pub rt_edl_weight: f32,
    pub oja_weight: f32,
}

impl PlasticityMixGene {
    pub fn balanced() -> Self {
        Self {
            bptt_weight: 0.4,
            clapp_weight: 0.2,
            ffa_weight: 0.1,
            rt_edl_weight: 0.2,
            oja_weight: 0.1,
        }
    }

    /// Renormalize to sum=1.0
    pub fn normalize(&mut self) {
        let total = self.bptt_weight
            + self.clapp_weight
            + self.ffa_weight
            + self.rt_edl_weight
            + self.oja_weight;
        if total > 1e-6 {
            self.bptt_weight /= total;
            self.clapp_weight /= total;
            self.ffa_weight /= total;
            self.rt_edl_weight /= total;
            self.oja_weight /= total;
        }
    }

    pub fn cross(a: &Self, b: &Self, rng: &mut impl Rng) -> Self {
        let mut pick = |x: f32, y: f32| if rng.gen::<f32>() < 0.5 { x } else { y };
        let mut child = Self {
            bptt_weight: pick(a.bptt_weight, b.bptt_weight),
            clapp_weight: pick(a.clapp_weight, b.clapp_weight),
            ffa_weight: pick(a.ffa_weight, b.ffa_weight),
            rt_edl_weight: pick(a.rt_edl_weight, b.rt_edl_weight),
            oja_weight: pick(a.oja_weight, b.oja_weight),
        };
        child.normalize();
        child
    }

    pub fn mutate_one(&mut self, rng: &mut impl Rng) {
        let idx = rng.gen_range(0..5);
        let delta = rng.gen_range(-0.1..0.1);
        let val = match idx {
            0 => &mut self.bptt_weight,
            1 => &mut self.clapp_weight,
            2 => &mut self.ffa_weight,
            3 => &mut self.rt_edl_weight,
            _ => &mut self.oja_weight,
        };
        *val = (*val + delta).max(0.0);
        self.normalize();
    }
}

// ─── Substrate-preference gene ───────────────────────────────────────────────

/// Where would this organism RATHER live? The substrate-preference gene
/// determines how strongly Substrate-drive triggers ARP/migration.
/// As organism evolves, substrate-preferences can shift toward faster lanes.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum SubstratePref {
    /// Default: live on Rust+CPU
    RustCpu,
    /// Prefers Rust + CUDA when available
    RustGpu,
    /// Wants to migrate to PTX/SIMD primitives via creative_sandbox
    WantsHpcKernels,
    /// Distant dream — direct neuromorphic / FPGA substrate
    NeuroMorphic,
}

impl SubstratePref {
    /// Ladder: how "far" this preference is from current Rust+CPU baseline.
    /// Used by ARP to decide if the substrate-pref shift warrants recompile.
    pub fn ladder_step(&self) -> u32 {
        match self {
            SubstratePref::RustCpu => 0,
            SubstratePref::RustGpu => 1,
            SubstratePref::WantsHpcKernels => 2,
            SubstratePref::NeuroMorphic => 3,
        }
    }

    /// Mutation walks ONE step on the ladder (up or down), with bias toward up
    pub fn mutate(&self, rng: &mut impl Rng) -> Self {
        let current_step = self.ladder_step() as i32;
        let step = if rng.gen::<f32>() < 0.7 { 1 } else { -1 }; // bias up
        let next = (current_step + step).clamp(0, 3) as u32;
        match next {
            0 => SubstratePref::RustCpu,
            1 => SubstratePref::RustGpu,
            2 => SubstratePref::WantsHpcKernels,
            _ => SubstratePref::NeuroMorphic,
        }
    }
}

// ─── Full Genotype ───────────────────────────────────────────────────────────

/// Polaris's complete inheritable architectural blueprint.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Genotype {
    /// Architectural sizing
    pub d_model: usize,
    pub n_dir: usize,

    /// Drive baselines (replaces hardcoded Niche enum at gene level)
    pub drives: DriveBaselineGene,

    /// Niche enum (kept as fallback / discrete categorization for swarm display)
    pub niche: Niche,

    /// Plasticity rule mix
    pub plasticity: PlasticityMixGene,

    /// Substrate preference — drives the "I want PTX" path
    pub substrate_pref: SubstratePref,

    /// Initial myelin threshold (when does a synapse start consolidating?)
    pub myelin_threshold: f32,

    /// ATP capacity at birth
    pub atp_max: f32,

    /// Apoptosis sensitivity (higher = more aggressive pruning of unused synapses)
    pub apoptosis_threshold: f32,

    /// Generation number — incremented on each meiosis
    pub generation: u64,

    /// Lineage hash — for tracking ancestry without storing full tree
    pub lineage_hash: u64,
}

impl Genotype {
    /// Generation-0 genotype — the "founding" Polaris
    pub fn founder(d_model: usize, n_dir: usize, niche: Niche) -> Self {
        let drives = DriveBaselineGene::from_niche(&niche);
        Self {
            d_model,
            n_dir,
            drives,
            niche,
            plasticity: PlasticityMixGene::balanced(),
            substrate_pref: SubstratePref::RustGpu, // default: try GPU
            myelin_threshold: 0.05,
            atp_max: 1500.0,
            apoptosis_threshold: 1.0,
            generation: 0,
            lineage_hash: 0xdeadbeef,
        }
    }

    /// Apply mutation possibly (with GENOTYPE_MUTATION_RATE prob).
    /// Returns true if anything changed.
    pub fn maybe_mutate(&mut self, rng: &mut impl Rng) -> bool {
        if rng.gen::<f32>() >= GENOTYPE_MUTATION_RATE {
            return false;
        }
        // Decide major vs minor
        if rng.gen::<f32>() < MAJOR_MUTATION_FRAC {
            // Major: niche shift, substrate-pref shift, or sizing
            let kind = rng.gen_range(0..3);
            match kind {
                0 => {
                    let niches = [
                        Niche::Generalist,
                        Niche::Specialist,
                        Niche::Explorer,
                        Niche::Engineer,
                        Niche::Breeder,
                    ];
                    let n = niches[rng.gen_range(0..niches.len())].clone();
                    self.drives = DriveBaselineGene::from_niche(&n);
                    self.niche = n;
                }
                1 => {
                    self.substrate_pref = self.substrate_pref.mutate(rng);
                }
                2 => {
                    // Sizing mutation: ±10% on n_dir (clamped to [4, 16])
                    let delta: i32 = if rng.gen::<f32>() < 0.5 { -1 } else { 1 };
                    let new_n = (self.n_dir as i32 + delta).clamp(4, 16) as usize;
                    self.n_dir = new_n;
                }
                _ => unreachable!(),
            }
        } else {
            // Minor: tweak one drive baseline OR one plasticity weight
            if rng.gen::<f32>() < 0.5 {
                self.drives.mutate_one(rng);
            } else {
                self.plasticity.mutate_one(rng);
            }
        }
        true
    }

    /// Meiotic crossover of two genotypes.
    /// d_model is taken as max(a, b) — child can grow but not shrink at birth.
    /// niche is randomly inherited; substrate_pref takes the more advanced (max ladder step).
    pub fn cross(a: &Self, b: &Self, rng: &mut impl Rng) -> Self {
        let drives = DriveBaselineGene::cross(&a.drives, &b.drives, rng);
        let plasticity = PlasticityMixGene::cross(&a.plasticity, &b.plasticity, rng);
        let niche = if rng.gen::<f32>() < 0.5 {
            a.niche.clone()
        } else {
            b.niche.clone()
        };
        let substrate_pref = if a.substrate_pref.ladder_step() >= b.substrate_pref.ladder_step() {
            a.substrate_pref.clone()
        } else {
            b.substrate_pref.clone()
        };
        let n_dir = if rng.gen::<f32>() < 0.5 {
            a.n_dir
        } else {
            b.n_dir
        };
        let d_model = a.d_model.max(b.d_model);
        let myelin_threshold = (a.myelin_threshold + b.myelin_threshold) * 0.5;
        let atp_max = a.atp_max.max(b.atp_max);
        let apoptosis_threshold = (a.apoptosis_threshold + b.apoptosis_threshold) * 0.5;
        let generation = a.generation.max(b.generation) + 1;
        let lineage_hash = a.lineage_hash.wrapping_mul(31).wrapping_add(b.lineage_hash);

        let mut child = Self {
            d_model,
            n_dir,
            drives,
            niche,
            plasticity,
            substrate_pref,
            myelin_threshold,
            atp_max,
            apoptosis_threshold,
            generation,
            lineage_hash,
        };
        child.maybe_mutate(rng); // 10% chance child has a fresh mutation
        child
    }

    /// Diversity score between two genotypes — useful for swarm pairing
    /// (don't pair near-identical genotypes; favor distant ones for diversity).
    pub fn distance(a: &Self, b: &Self) -> f32 {
        let drive_d = (a.drives.hunger - b.drives.hunger).abs()
            + (a.drives.curiosity - b.drives.curiosity).abs()
            + (a.drives.mastery - b.drives.mastery).abs()
            + (a.drives.affiliation - b.drives.affiliation).abs()
            + (a.drives.reproduction - b.drives.reproduction).abs()
            + (a.drives.sleep - b.drives.sleep).abs()
            + (a.drives.substrate - b.drives.substrate).abs()
            + (a.drives.reflection - b.drives.reflection).abs();
        let plast_d = (a.plasticity.bptt_weight - b.plasticity.bptt_weight).abs()
            + (a.plasticity.clapp_weight - b.plasticity.clapp_weight).abs()
            + (a.plasticity.ffa_weight - b.plasticity.ffa_weight).abs()
            + (a.plasticity.rt_edl_weight - b.plasticity.rt_edl_weight).abs()
            + (a.plasticity.oja_weight - b.plasticity.oja_weight).abs();
        let niche_d = if a.niche == b.niche { 0.0 } else { 0.5 };
        let sub_d =
            (a.substrate_pref.ladder_step() as f32 - b.substrate_pref.ladder_step() as f32).abs();
        drive_d + plast_d + niche_d + sub_d
    }

    /// Diagnostic — human-readable summary
    pub fn manifest(&self) -> String {
        format!(
            "Genotype gen={} niche={:?} d_model={} n_dir={} substrate_pref={:?}\n  \
             drives: H{:.2} C{:.2} M{:.2} A{:.2} R{:.2} S{:.2} Sub{:.2} Ref{:.2}\n  \
             plasticity: bptt{:.2} clapp{:.2} ffa{:.2} rt_edl{:.2} oja{:.2}",
            self.generation,
            self.niche,
            self.d_model,
            self.n_dir,
            self.substrate_pref,
            self.drives.hunger,
            self.drives.curiosity,
            self.drives.mastery,
            self.drives.affiliation,
            self.drives.reproduction,
            self.drives.sleep,
            self.drives.substrate,
            self.drives.reflection,
            self.plasticity.bptt_weight,
            self.plasticity.clapp_weight,
            self.plasticity.ffa_weight,
            self.plasticity.rt_edl_weight,
            self.plasticity.oja_weight,
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn rng() -> rand::rngs::StdRng {
        rand::rngs::StdRng::seed_from_u64(42)
    }

    #[test]
    fn founder_has_generation_zero() {
        let g = Genotype::founder(64, 8, Niche::Generalist);
        assert_eq!(g.generation, 0);
        assert_eq!(g.d_model, 64);
        assert_eq!(g.n_dir, 8);
    }

    #[test]
    fn drive_gene_from_niche_engineer_amplifies_substrate() {
        let g = DriveBaselineGene::from_niche(&Niche::Engineer);
        assert!(
            g.substrate > 1.0,
            "Engineer niche should amplify Substrate drive"
        );
        assert!(
            g.substrate > g.affiliation,
            "Engineer should weight Substrate > Affiliation"
        );
    }

    #[test]
    fn substrate_pref_ladder_strictly_ordered() {
        assert!(SubstratePref::RustCpu.ladder_step() < SubstratePref::RustGpu.ladder_step());
        assert!(
            SubstratePref::RustGpu.ladder_step() < SubstratePref::WantsHpcKernels.ladder_step()
        );
        assert!(
            SubstratePref::WantsHpcKernels.ladder_step()
                < SubstratePref::NeuroMorphic.ladder_step()
        );
    }

    #[test]
    fn substrate_pref_mutation_can_climb() {
        let mut r = rng();
        let mut p = SubstratePref::RustCpu;
        let mut climbed = false;
        for _ in 0..100 {
            p = p.mutate(&mut r);
            if matches!(
                p,
                SubstratePref::WantsHpcKernels | SubstratePref::NeuroMorphic
            ) {
                climbed = true;
                break;
            }
        }
        assert!(climbed, "Substrate-pref should be able to climb the ladder");
    }

    #[test]
    fn plasticity_mix_normalizes_to_one() {
        let p = PlasticityMixGene::balanced();
        let total = p.bptt_weight + p.clapp_weight + p.ffa_weight + p.rt_edl_weight + p.oja_weight;
        assert!((total - 1.0).abs() < 0.001);
    }

    #[test]
    fn cross_two_genotypes_increments_generation() {
        let a = Genotype::founder(64, 8, Niche::Generalist);
        let b = Genotype::founder(64, 8, Niche::Specialist);
        let mut r = rng();
        let child = Genotype::cross(&a, &b, &mut r);
        assert_eq!(child.generation, 1);
    }

    #[test]
    fn cross_takes_max_dmodel() {
        let a = Genotype::founder(128, 8, Niche::Generalist);
        let b = Genotype::founder(64, 8, Niche::Specialist);
        let mut r = rng();
        let child = Genotype::cross(&a, &b, &mut r);
        assert_eq!(child.d_model, 128);
    }

    #[test]
    fn cross_picks_more_advanced_substrate_pref() {
        let mut a = Genotype::founder(64, 8, Niche::Generalist);
        let mut b = Genotype::founder(64, 8, Niche::Engineer);
        a.substrate_pref = SubstratePref::RustCpu;
        b.substrate_pref = SubstratePref::WantsHpcKernels;
        let mut r = rng();
        let child = Genotype::cross(&a, &b, &mut r);
        assert_eq!(child.substrate_pref, SubstratePref::WantsHpcKernels);
    }

    #[test]
    fn distance_zero_for_identical() {
        let a = Genotype::founder(64, 8, Niche::Generalist);
        let b = a.clone();
        assert!(Genotype::distance(&a, &b) < 0.001);
    }

    #[test]
    fn distance_positive_for_different_niches() {
        let a = Genotype::founder(64, 8, Niche::Generalist);
        let b = Genotype::founder(64, 8, Niche::Engineer);
        assert!(Genotype::distance(&a, &b) > 0.5);
    }

    #[test]
    fn mutation_eventually_changes_genotype() {
        let mut r = rng();
        let original = Genotype::founder(64, 8, Niche::Generalist);
        let mut g = original.clone();
        let mut changed = false;
        for _ in 0..200 {
            g.maybe_mutate(&mut r);
            if Genotype::distance(&original, &g) > 0.05 {
                changed = true;
                break;
            }
        }
        assert!(
            changed,
            "After 200 mutation attempts, genotype should have drifted"
        );
    }

    #[test]
    fn drive_baseline_to_map_consistent() {
        let g = DriveBaselineGene::balanced();
        let m = g.to_map();
        use crate::hypothalamus::Drive;
        assert_eq!(*m.get(&Drive::Curiosity).unwrap(), 1.0);
        assert_eq!(*m.get(&Drive::Substrate).unwrap(), 1.0);
        assert_eq!(m.len(), 8);
    }

    #[test]
    fn manifest_renders() {
        let g = Genotype::founder(64, 8, Niche::Engineer);
        let m = g.manifest();
        assert!(m.contains("Engineer"));
        assert!(m.contains("d_model=64"));
    }
}
