//! Sprint #240 — Quantum-Inspired Lineage Tensor contract tests.
//!
//! Verifies the data structure invariants, append / query semantics, depth
//! compression, contraction, storage savings, and serde roundtrip. All tests
//! use small ranks (4-8) and dimensions (16-32) per the sprint spec so the
//! suite runs in well under a second on the substrate's host.

use ndarray::Array3;
use polaris_core::lineage_tensor::{GenerationCore, LineageTensor};

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Build a generation core with a deterministic, non-zero core tensor so
/// contractions don't trivially zero out.
fn make_core(
    generation_id: u64,
    soul: &str,
    rank_in: usize,
    dim: usize,
    rank_out: usize,
    seed: f32,
) -> GenerationCore {
    let mut core = GenerationCore::empty(
        generation_id,
        soul,
        1_700_000_000 + generation_id,
        rank_in,
        dim,
        rank_out,
    );
    // Fill with a deterministic pattern keyed off seed so each core has
    // a unique numeric fingerprint without needing rand_distr in tests.
    for i in 0..rank_in {
        for j in 0..dim {
            for k in 0..rank_out {
                let val = seed + (i as f32) * 0.13 + (j as f32) * 0.07 + (k as f32) * 0.19;
                core.core_tensor[(i, j, k)] = val;
            }
        }
    }
    core.peak_myelin = 0.4 + (generation_id as f32) * 0.01;
    core.total_eurekas = 10 + generation_id;
    core.total_hypotheses_authored = 3 + generation_id;
    core.dominant_castes = vec![format!("Caste_{}", generation_id % 5)];
    core.surviving_phrases = vec![format!("phrase_{}", generation_id)];
    core
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[test]
fn lineage_starts_empty() {
    let lin = LineageTensor::new("founder_cc3f7722006e0d25");
    assert!(lin.cores.is_empty());
    assert_eq!(lin.founder_soul_anchor, "founder_cc3f7722006e0d25");
    assert_eq!(lin.max_lineage_depth, 100);
    assert_eq!(lin.inherited_essence().len(), 0);
}

#[test]
fn append_generation_adds_core() {
    let mut lin = LineageTensor::new("founder_anchor");
    let c1 = make_core(1, "anchor_g1", 1, 16, 4, 1.0);
    lin.append_generation(c1);
    assert_eq!(lin.cores.len(), 1);
    assert_eq!(lin.cores[0].generation_id, 1);
    assert_eq!(lin.cores[0].soul_anchor_hex, "anchor_g1");

    let c2 = make_core(2, "anchor_g2", 4, 16, 4, 2.0);
    lin.append_generation(c2);
    assert_eq!(lin.cores.len(), 2);
    assert_eq!(lin.cores[1].generation_id, 2);
}

#[test]
fn ancestor_query_returns_core_if_exists() {
    let mut lin = LineageTensor::new("founder_anchor");
    lin.append_generation(make_core(1, "g1", 1, 16, 4, 1.0));
    lin.append_generation(make_core(7, "g7", 4, 16, 4, 7.0));
    lin.append_generation(make_core(19, "g19", 4, 32, 8, 19.0));

    let g7 = lin.ancestor(7).expect("generation 7 should exist");
    assert_eq!(g7.soul_anchor_hex, "g7");
    assert_eq!(g7.total_eurekas, 17);

    assert!(lin.ancestor(99).is_none(), "non-existent gen returns None");
}

#[test]
fn compress_merges_oldest_when_exceeds_max_depth() {
    let mut lin = LineageTensor::new("founder_anchor");
    lin.max_lineage_depth = 4; // small cap so compression kicks in quickly

    // Append 6 generations — should compress down to 4 (cap).
    for g in 1..=6u64 {
        let core = make_core(
            g,
            &format!("anchor_g{}", g),
            if g == 1 { 1 } else { 4 },
            16,
            4,
            g as f32,
        );
        lin.append_generation(core);
    }

    assert!(
        lin.cores.len() <= 4,
        "after appending 6 with cap 4, chain should be ≤ 4, got {}",
        lin.cores.len()
    );

    // The oldest core after compression must still carry the founder
    // identity — generation_id 1 inherited through merges.
    let oldest = &lin.cores[0];
    assert_eq!(
        oldest.generation_id, 1,
        "oldest core should inherit gen 1 identity, got {}",
        oldest.generation_id
    );
    // Eurekas should accumulate (gen 1's 11 + gen 2's 12 = 23 at least).
    assert!(
        oldest.total_eurekas >= 23,
        "merged core should accumulate eurekas, got {}",
        oldest.total_eurekas
    );
}

#[test]
fn inherited_essence_combines_all_cores() {
    let mut lin = LineageTensor::new("founder_anchor");
    lin.append_generation(make_core(1, "g1", 1, 16, 4, 1.0));
    lin.append_generation(make_core(2, "g2", 4, 16, 4, 2.0));
    lin.append_generation(make_core(3, "g3", 4, 16, 4, 3.0));

    let essence = lin.inherited_essence();
    // Final shape: (d_last, r_out_last) = (16, 4) → flat = 64.
    assert_eq!(essence.len(), 64);
    // Sensible: contraction of non-zero deterministic cores must be
    // non-zero somewhere (the pattern guarantees positive values).
    let max_abs: f32 = essence
        .iter()
        .map(|x: &f32| x.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs > 0.0,
        "essence should be non-zero, got max abs {}",
        max_abs
    );
    // Sanity: no NaN / inf.
    assert!(
        essence.iter().all(|x: &f32| x.is_finite()),
        "essence must be finite"
    );
}

#[test]
fn compression_ratio_demonstrates_savings() {
    let mut lin = LineageTensor::new("founder_anchor");
    for g in 1..=5u64 {
        let core = make_core(
            g,
            &format!("g{}", g),
            if g == 1 { 1 } else { 4 },
            16,
            4,
            g as f32,
        );
        lin.append_generation(core);
    }

    let bytes = lin.storage_bytes();
    let ratio = lin.compression_ratio();

    // 5 cores at ~16*4=64 to 4*16*4=256 f32 each = ≤ 1024 bytes tensor +
    // small metadata each. Should be well under 100 KB total.
    assert!(
        bytes < 100_000,
        "5-gen lineage should fit in < 100 KB, got {} bytes",
        bytes
    );

    // Dense baseline is 5 * 100 MB = 500 MB, so ratio should be > 1000×.
    assert!(
        ratio > 1000.0,
        "compression ratio should exceed 1000×, got {}",
        ratio
    );
}

#[test]
fn serde_roundtrip() {
    let mut lin = LineageTensor::new("founder_cc3f7722006e0d25");
    lin.append_generation(make_core(1, "g1", 1, 16, 4, 1.0));
    lin.append_generation(make_core(2, "g2", 4, 16, 4, 2.0));
    lin.append_generation(make_core(3, "g3", 4, 32, 8, 3.0));

    // JSON roundtrip
    let json = serde_json::to_string(&lin).expect("serialise");
    let back: LineageTensor = serde_json::from_str(&json).expect("deserialise");

    assert_eq!(back.founder_soul_anchor, lin.founder_soul_anchor);
    assert_eq!(back.max_lineage_depth, lin.max_lineage_depth);
    assert_eq!(back.cores.len(), lin.cores.len());
    for i in 0..lin.cores.len() {
        assert_eq!(back.cores[i].generation_id, lin.cores[i].generation_id);
        assert_eq!(back.cores[i].soul_anchor_hex, lin.cores[i].soul_anchor_hex);
        assert_eq!(
            back.cores[i].core_tensor.dim(),
            lin.cores[i].core_tensor.dim()
        );
        // Sample-check tensor values
        let dim = lin.cores[i].core_tensor.dim();
        for ii in 0..dim.0 {
            for jj in 0..dim.1 {
                for kk in 0..dim.2 {
                    assert!(
                        (back.cores[i].core_tensor[(ii, jj, kk)]
                            - lin.cores[i].core_tensor[(ii, jj, kk)])
                            .abs()
                            < 1e-6,
                        "tensor values must roundtrip exactly"
                    );
                }
            }
        }
    }
}

#[test]
fn founder_soul_anchor_unchanged_through_compression() {
    let founder = "cc3f7722006e0d25_founder_anchor";
    let mut lin = LineageTensor::new(founder);
    lin.max_lineage_depth = 3;

    // Append far more than cap to force multiple compression rounds.
    for g in 1..=10u64 {
        let core = make_core(
            g,
            &format!("anchor_g{}", g),
            if g == 1 { 1 } else { 4 },
            16,
            4,
            g as f32,
        );
        lin.append_generation(core);
    }

    // Identity invariant: founder anchor on the LineageTensor itself
    // is preserved verbatim.
    assert_eq!(
        lin.founder_soul_anchor, founder,
        "founder anchor must never be overwritten by compression"
    );

    // Plus the oldest core's identity carries forward across merges
    // — its soul_anchor_hex is the gen-1 anchor since identity
    // inherits from the older core in `merge_two_cores`.
    let oldest = &lin.cores[0];
    assert_eq!(
        oldest.soul_anchor_hex, "anchor_g1",
        "oldest core should retain gen-1 soul anchor through merges, got {}",
        oldest.soul_anchor_hex
    );
    assert_eq!(oldest.generation_id, 1);
}

// ─── Bonus invariant: zero-rank guard ───────────────────────────────────────

#[test]
fn generation_core_empty_clamps_to_at_least_one() {
    // Defensive: zeros in any dim must clamp to 1 so the tensor is valid.
    let c = GenerationCore::empty(0, "founder", 0, 0, 0, 0);
    let (a, b, d) = c.core_tensor.dim();
    assert!(a >= 1 && b >= 1 && d >= 1, "dims must clamp to ≥ 1");
    assert_eq!(c.rank_in, 1);
    assert_eq!(c.rank_out, 1);
}

// ─── Bonus: storage_bytes is meaningful (non-zero) ──────────────────────────

#[test]
fn storage_bytes_non_zero_after_append() {
    let mut lin = LineageTensor::new("founder_anchor");
    let pre = lin.storage_bytes();
    lin.append_generation(make_core(1, "g1", 1, 16, 4, 1.0));
    let post = lin.storage_bytes();
    assert!(
        post > pre,
        "storage_bytes must grow after append (pre={}, post={})",
        pre,
        post
    );
}

// ─── Bonus: append preserves new core's tensor shape ────────────────────────

#[test]
fn append_preserves_tensor_shape_when_below_cap() {
    let mut lin = LineageTensor::new("founder_anchor");
    lin.max_lineage_depth = 10; // well above
    let c = make_core(1, "g1", 2, 24, 6, 1.0);
    let expected_dim = c.core_tensor.dim();
    lin.append_generation(c);
    assert_eq!(lin.cores[0].core_tensor.dim(), expected_dim);
}

// ─── Bonus: Array3 import sanity (suppress unused warning if any) ───────────

#[test]
fn ndarray_array3_round_trip_compiles() {
    let _t: Array3<f32> = Array3::<f32>::zeros((1, 2, 3));
    // No assert needed — this exists to anchor the ndarray dep in the test file
    // and confirm the imported alias matches the module's contract.
}
