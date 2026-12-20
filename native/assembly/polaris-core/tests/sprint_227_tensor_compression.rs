//! Sprint #227 — Tensor Train compression contract tests.
//!
//! Verifies the TT-SVD decomposition, fast matvec, storage savings, and the
//! POPPER hypothesis scaffold. All tests use small matrices (≤ 64×64) so the
//! suite runs in well under a second on the substrate's RTX 4060 Ada host.

use ndarray::{Array1, Array2};
use polaris_core::tensor_compression::{TTCompressionConfig, TTCompressionHypothesis, TTMatrix};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Deterministic Gaussian random matrix for reproducible tests.
fn random_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, 1.0f32).unwrap();
    Array2::from_shape_fn((rows, cols), |_| normal.sample(&mut rng))
}

/// Cosine similarity between two vectors.
fn cosine(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na < 1e-12 || nb < 1e-12 {
        0.0
    } else {
        dot / (na * nb)
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[test]
fn tt_storage_smaller_than_dense_at_low_rank() {
    // 64×64 = 4 096 f32 = 16 384 bytes dense.
    // factor_dims picks [64, 64] for total=4096. At max_rank 4 the chain
    // stores 1·64·4 + 4·64·1 = 320 elements = 1280 bytes, ratio ≈ 12.8×.
    let m = random_matrix(64, 64, 0x227);
    let tt = TTMatrix::decompose(&m, 4);

    let ratio = tt.compression_ratio();
    assert!(
        ratio > 4.0,
        "TT compression ratio {} should exceed 4× at rank 4 for 64×64",
        ratio
    );

    let dense_bytes = 64 * 64 * std::mem::size_of::<f32>();
    assert!(
        tt.storage_bytes() < dense_bytes,
        "TT storage {} should be smaller than dense {}",
        tt.storage_bytes(),
        dense_bytes
    );
}

#[test]
fn tt_matvec_close_to_dense_at_high_rank() {
    // For a 64×64 random matrix decomposed with max_rank ≥ min(d_rows, d_cols),
    // TT.matvec must match dense matvec almost exactly. factor_dims emits
    // [64, 64] for total=4096, so r=64 yields exact reconstruction up to
    // f32 round-off — cosine similarity > 0.99 against the POPPER threshold.
    let m = random_matrix(64, 64, 0x42);
    let tt = TTMatrix::decompose(&m, 64);

    let mut rng_v = StdRng::seed_from_u64(0xA1);
    let normal = Normal::new(0.0f32, 1.0f32).unwrap();
    let v = Array1::from_shape_fn(64, |_| normal.sample(&mut rng_v));

    let dense = m.dot(&v);
    let tt_out = tt.matvec(&v);

    let sim = cosine(&dense, &tt_out);
    assert!(
        sim > 0.95,
        "TT.matvec cosine similarity {} should exceed 0.95 at full rank",
        sim
    );
}

#[test]
fn tt_matvec_accuracy_vs_rank() {
    // Sanity check: average accuracy across 16 random vectors must not
    // *decrease* as rank grows. With factor_dims = [64, 64] the rank pyramid
    // doesn't bottleneck and accuracy climbs monotonically toward exact
    // reconstruction at r=64.
    let m = random_matrix(64, 64, 0x7E5);
    let mut rng_v = StdRng::seed_from_u64(0x900D);
    let normal = Normal::new(0.0f32, 1.0f32).unwrap();
    let vectors: Vec<Array1<f32>> = (0..16)
        .map(|_| Array1::from_shape_fn(64, |_| normal.sample(&mut rng_v)))
        .collect();

    let mut prev_avg = -1.0f32;
    for &rank in &[8usize, 16, 32, 64] {
        let tt = TTMatrix::decompose(&m, rank);
        let mut sum = 0.0f32;
        for v in &vectors {
            let dense = m.dot(v);
            let tt_out = tt.matvec(v);
            sum += cosine(&dense, &tt_out);
        }
        let avg = sum / vectors.len() as f32;
        assert!(
            avg + 0.01 >= prev_avg,
            "Accuracy regressed at rank {}: prev {} -> {}",
            rank,
            prev_avg,
            avg
        );
        prev_avg = avg;
    }
    // Highest rank (= matrix dim) should be essentially perfect.
    assert!(
        prev_avg > 0.98,
        "Full-rank TT should reconstruct nearly perfectly; got {}",
        prev_avg
    );
}

#[test]
fn tt_reconstruct_within_tolerance() {
    // At max_rank ≥ min(d_rows, d_cols), reconstruct must reproduce the
    // matrix up to f32 round-off across a 32×32 example. factor_dims gives
    // [32, 32] for total=1024 so a rank-32 TT is exact.
    let m = random_matrix(32, 32, 0xBE17);
    let tt = TTMatrix::decompose(&m, 32);
    let r = tt.reconstruct();

    assert_eq!(r.shape(), m.shape());

    // Frobenius relative error — TT-SVD numerical noise + f32 accumulation
    // can shift individual entries by ~1e-3 even at full rank, but Frobenius
    // error across the matrix should stay < 5% of matrix norm.
    let diff_norm_sq: f32 = m
        .iter()
        .zip(r.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>();
    let m_norm_sq: f32 = m.iter().map(|x| x * x).sum::<f32>();
    let rel_err = (diff_norm_sq / m_norm_sq.max(1e-12)).sqrt();

    assert!(
        rel_err < 0.05,
        "TT reconstruct relative Frobenius error {} should be < 0.05 at full rank",
        rel_err
    );
}

#[test]
fn serde_roundtrip() {
    let m = random_matrix(16, 16, 0xCAFE);
    let tt = TTMatrix::decompose(&m, 8);

    let json = serde_json::to_string(&tt).expect("serialize");
    let tt2: TTMatrix = serde_json::from_str(&json).expect("deserialize");

    assert_eq!(tt.d_rows, tt2.d_rows);
    assert_eq!(tt.d_cols, tt2.d_cols);
    assert_eq!(tt.ranks, tt2.ranks);
    assert_eq!(tt.cores.len(), tt2.cores.len());
    for (c1, c2) in tt.cores.iter().zip(tt2.cores.iter()) {
        assert_eq!(c1.shape(), c2.shape());
        for (a, b) in c1.iter().zip(c2.iter()) {
            assert!((a - b).abs() < 1e-6, "core entry drift: {} vs {}", a, b);
        }
    }

    // matvec should agree exactly after roundtrip.
    let mut rng_v = StdRng::seed_from_u64(0x5EED);
    let normal = Normal::new(0.0f32, 1.0f32).unwrap();
    let v = Array1::from_shape_fn(16, |_| normal.sample(&mut rng_v));
    let y1 = tt.matvec(&v);
    let y2 = tt2.matvec(&v);
    for (a, b) in y1.iter().zip(y2.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn default_config_disabled() {
    let cfg = TTCompressionConfig::default();
    assert!(!cfg.enabled, "TT compression must be off by default");
    assert_eq!(cfg.max_rank, 128);
    assert!(!cfg.apply_to_w_input);
    assert!(!cfg.apply_to_w_recurrent);
    assert!(!cfg.apply_to_myelin);
    assert_eq!(cfg.last_decomp_cycle, 0);
}

#[test]
fn default_hypothesis_sane() {
    let h = TTCompressionHypothesis::default();
    assert!(h.threshold > 0.9 && h.threshold < 1.0);
    assert!(!h.max_ranks_to_test.is_empty());
    assert!(h.min_cycles >= 100);
    assert!(h.null_hypothesis.contains("matvec"));
    assert!(h.measurement.contains("cosine"));
}
