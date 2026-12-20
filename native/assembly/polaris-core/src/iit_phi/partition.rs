//! Minimum Information Partition (MIP) search.
//!
//! Per IIT 4.0 (Albantakis et al. 2022, PLoS Comp Bio 10.1371/journal.pcbi.1010254
//! §3.4): the integrated information Φ is computed по following minimum-loss
//! partition. Formally:
//!
//! ```text
//! Φ = min over bipartitions {A, B}:  D( P_full ‖ P_A ⊗ P_B )
//! ```
//!
//! где P_full is the joint cause/effect distribution и P_A ⊗ P_B is the
//! product of marginalised distributions when communication между A и B
//! is severed (cut).
//!
//! For N nodes there are 2^(N-1) - 1 unique bipartitions (excluding trivial
//! empty/full). With N=7 → 63 partitions, fully tractable.
//!
//! ## Implementation strategy
//!
//! 1. **Exhaustive enumeration** (used here) — viable до N ≤ ~12 nodes.
//!    For substrate's 7-node abstraction, exhaustive search yields exact MIP.
//!
//! 2. **Heuristic search** (документировано, not implemented в первом cut)
//!    — для larger systems use queyranne or simulated annealing per
//!    PyPhi's `Partition.search_heuristic`. We don't need это at N=7.
//!
//! ## Honest concession
//!
//! IIT 4.0 actually defines several flavours of partition:
//!   - Total partitions (all elements partitioned)
//!   - Bipartitions (just two parts)
//!   - K-partitions (for k > 2)
//!
//! Reference implementation (PyPhi) uses bipartitions for `phi` и k-partitions
//! для higher-order structures. Мы implement только bipartitions — это enough
//! для substrate's integrity metric и keeps computational cost predictable.

use serde::{Deserialize, Serialize};

/// One bipartition: which nodes go in part A, which в part B.
/// `part_a` and `part_b` are disjoint и together cover all nodes 0..n.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Bipartition {
    pub part_a: Vec<usize>,
    pub part_b: Vec<usize>,
}

impl Bipartition {
    /// Build a bipartition from a bitmask: bit i = 1 → node i ∈ part A.
    /// Excludes mask = 0 (all in B) и mask = (1<<n)-1 (all in A) which are
    /// trivial (no cut).
    pub fn from_mask(mask: u8, n: usize) -> Option<Self> {
        let full = (1u32 << n) - 1;
        if mask == 0 || (mask as u32) == full {
            return None;
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        for i in 0..n {
            if (mask >> i) & 1 == 1 {
                a.push(i);
            } else {
                b.push(i);
            }
        }
        Some(Self {
            part_a: a,
            part_b: b,
        })
    }

    /// True iff `node` is in part A.
    pub fn is_in_a(&self, node: usize) -> bool {
        self.part_a.contains(&node)
    }

    /// Canonical key for deduplication: bipartitions are unordered between
    /// parts, so (A=[0,1], B=[2]) ≡ (A=[2], B=[0,1]). Pick smaller mask
    /// as canonical.
    pub fn canonical_mask(&self, n: usize) -> u8 {
        let mut a_mask: u8 = 0;
        for &i in &self.part_a {
            a_mask |= 1u8 << i;
        }
        let full = (1u8 << n).wrapping_sub(1);
        let b_mask = full ^ a_mask;
        a_mask.min(b_mask)
    }
}

/// Enumerate all unique bipartitions over `n` nodes.
///
/// Returns 2^(n-1) - 1 partitions. For n=7 → 63 partitions.
pub fn enumerate_bipartitions(n: usize) -> Vec<Bipartition> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let total = 1u32 << n;
    for mask in 1..(total - 1) {
        if let Some(bp) = Bipartition::from_mask(mask as u8, n) {
            let canon = bp.canonical_mask(n);
            if seen.insert(canon) {
                out.push(bp);
            }
        }
    }
    out
}

/// Cut representation — used by `phi_computation` to marginalise the TPM.
///
/// A cut severs causal connections between A and B in *one direction* (forward).
/// IIT 4.0's "system cut" is bidirectional; мы implement bidirectional cut
/// (both A→B and B→A severed) для symmetric Ф.
#[derive(Clone, Debug)]
pub struct SystemCut<'a> {
    pub partition: &'a Bipartition,
}

impl<'a> SystemCut<'a> {
    pub fn new(partition: &'a Bipartition) -> Self {
        Self { partition }
    }

    /// True iff causal edge from `src` to `dst` is severed by this cut.
    /// Edges within same part remain; edges crossing parts are cut.
    pub fn severs(&self, src: usize, dst: usize) -> bool {
        let src_in_a = self.partition.is_in_a(src);
        let dst_in_a = self.partition.is_in_a(dst);
        src_in_a != dst_in_a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_3_node_bipartitions() {
        let bp = enumerate_bipartitions(3);
        // Unique bipartitions for n=3: {0|1,2}, {1|0,2}, {2|0,1} = 3
        assert_eq!(bp.len(), 3);
    }

    #[test]
    fn enumerate_7_node_bipartitions() {
        let bp = enumerate_bipartitions(7);
        // 2^(7-1) - 1 = 63
        assert_eq!(bp.len(), 63);
    }

    #[test]
    fn enumerate_4_node_bipartitions() {
        let bp = enumerate_bipartitions(4);
        // 2^3 - 1 = 7
        assert_eq!(bp.len(), 7);
    }

    #[test]
    fn bipartition_from_mask_excludes_trivial() {
        let n = 4;
        assert!(Bipartition::from_mask(0, n).is_none()); // all in B
        assert!(Bipartition::from_mask(15, n).is_none()); // all in A (mask = 1111)
        assert!(Bipartition::from_mask(1, n).is_some());
    }

    #[test]
    fn bipartition_canonical_dedup() {
        let n = 3;
        // mask 001 → A={0}, B={1,2}, canonical = min(001, 110) = 001
        let bp1 = Bipartition::from_mask(0b001, n).unwrap();
        // mask 110 → A={1,2}, B={0}, canonical also = 001
        let bp2 = Bipartition::from_mask(0b110, n).unwrap();
        assert_eq!(bp1.canonical_mask(n), bp2.canonical_mask(n));
    }

    #[test]
    fn cut_severs_cross_edges_only() {
        let bp = Bipartition::from_mask(0b001, 3).unwrap(); // A={0}, B={1,2}
        let cut = SystemCut::new(&bp);
        // 0→1 crosses A→B: severed
        assert!(cut.severs(0, 1));
        // 0→2 crosses A→B: severed
        assert!(cut.severs(0, 2));
        // 1→2 stays within B: NOT severed
        assert!(!cut.severs(1, 2));
        // 0→0 self-loop, stays in A: NOT severed
        assert!(!cut.severs(0, 0));
    }

    #[test]
    fn bipartition_parts_are_disjoint_and_cover() {
        let n = 5;
        for bp in enumerate_bipartitions(n) {
            // Disjoint
            for &a in &bp.part_a {
                assert!(!bp.part_b.contains(&a));
            }
            // Cover
            assert_eq!(bp.part_a.len() + bp.part_b.len(), n);
        }
    }
}
