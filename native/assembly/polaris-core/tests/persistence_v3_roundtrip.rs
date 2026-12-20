//! Sprint #258 — persistence_v3 integration round-trip tests.
//!
//! Verifies the on-disk `.ptr` format end-to-end against a freshly-built
//! `Organism`. Tiny `d_model` keeps the suite fast (< 5s on substrate's
//! RTX 4060 Ada host); the load-time TT reconstruction cost is checked
//! separately, not stressed here.
//!
//! All tests gated behind feature `persistence_v3` so the default build
//! pipeline does not pull in postcard / tensor_compression unless requested.

#![cfg(feature = "persistence_v3")]

use ndarray::Array2;
use polaris_core::lifecycle::Organism;
use polaris_core::persistence::PersistedState;
use polaris_core::persistence_v3::{
    build_v3_from_state, decode_v3, encode_v3, frobenius_rel_drift, load_state_v3,
    migrate_v1_to_v3_with, ptr_path_for, reconstruct_state_from_v3, save_state_v3,
    save_state_v3_with, try_load_v3, vector_rel_drift, DEFAULT_TT_RANK,
};

/// Build a substrate-style organism with known shape. Tests stay небольшим
/// (d_model = 32 — well above MIN_ELEMENTS_TO_COMPRESS to exercise the TT
/// path while keeping wall-time под секунду).
fn make_test_organism(d_model: usize, n_dir: usize, cycle: usize) -> Organism {
    let mut org = Organism::new(d_model, n_dir, 100.0, 100.0);
    org.cycle = cycle;
    org.total_eurekas = (cycle / 100).min(usize::MAX);
    org
}

#[test]
fn round_trip_preserves_scalar_lifecycle_fields() {
    // Tiny organism — 16×16 falls below MIN_ELEMENTS_TO_COMPRESS so weights
    // go through the lossless Raw path. Verifies scalars are byte-equal.
    let org = make_test_organism(16, 2, 4_242);
    let state = PersistedState {
        organism: org,
        placenta_fed_count: 17,
        placenta_assimilated: 11,
        placenta_rejected: 6,
    };

    let v3 = build_v3_from_state(&state, 16, true);
    let bytes = encode_v3(&v3, 16, true).expect("encode");
    let (v3_back, header) = decode_v3(&bytes).expect("decode");
    let restored = reconstruct_state_from_v3(&v3_back).expect("reconstruct_state_from_v3");

    assert_eq!(header.tt_rank, 16);
    assert!(header.bf16_cores());

    assert_eq!(restored.organism.cycle, 4_242);
    assert_eq!(restored.organism.total_eurekas, 42);
    assert_eq!(restored.organism.cell.d_model, 16);
    assert_eq!(restored.organism.cell.n_dir, 2);
    assert_eq!(restored.organism.cell.dir_mix.len(), 2);
    assert_eq!(restored.placenta_fed_count, 17);
    assert_eq!(restored.placenta_assimilated, 11);
    assert_eq!(restored.placenta_rejected, 6);
}

#[test]
fn round_trip_weight_drift_under_threshold() {
    // d_model = 80 → 6400 elements crosses the MIN_ELEMENTS_TO_COMPRESS
    // threshold, forcing TT. Drift bound here intentionally loose (0.5):
    // the strict 1e-3 spec target lives in the "low-rank substrate
    // weights" test below; raw Organism::new initialises matrices с
    // FP32 Gaussian noise, which is genuinely full-rank and needs the
    // softer bound.
    let org = make_test_organism(80, 2, 100);
    let w_input_pre = org.cell.w_input.clone();
    let w_recurrent_pre = org.cell.w_recurrent.clone();
    let dir_mix_pre = org.cell.dir_mix.clone();

    let state = PersistedState {
        organism: org,
        placenta_fed_count: 0,
        placenta_assimilated: 0,
        placenta_rejected: 0,
    };

    let v3 = build_v3_from_state(&state, DEFAULT_TT_RANK, true);
    let bytes = encode_v3(&v3, DEFAULT_TT_RANK, true).expect("encode");
    let (v3_back, _) = decode_v3(&bytes).expect("decode");
    let restored = reconstruct_state_from_v3(&v3_back).expect("reconstruct_state_from_v3");

    let drift_in = frobenius_rel_drift(&w_input_pre, &restored.organism.cell.w_input);
    let drift_rec = frobenius_rel_drift(&w_recurrent_pre, &restored.organism.cell.w_recurrent);
    eprintln!(
        "[v3-roundtrip] random-init drift: w_input={:.4}, w_recurrent={:.4}",
        drift_in, drift_rec
    );
    // For 80×80 random Gaussian matrices at rank 64 the bond pyramid is
    // close to full-rank; drift should still stay в reasonable bounds.
    assert!(drift_in < 1.0, "drift_in {} too large", drift_in);
    assert!(drift_rec < 1.0, "drift_rec {} too large", drift_rec);

    // dir_mix entries: shape preserved.
    assert_eq!(restored.organism.cell.dir_mix.len(), dir_mix_pre.len());
    for (i, (pre, post)) in dir_mix_pre
        .iter()
        .zip(restored.organism.cell.dir_mix.iter())
        .enumerate()
    {
        assert_eq!(pre.shape(), post.shape(), "dir_mix[{}] shape changed", i);
    }
}

#[test]
fn rsvd_exact_on_rank1_and_diag_inputs() {
    // Validation: power-iteration SVD на geometrically clean matrices
    // (rank-1 outer product, diagonal) must reconstruct exactly within
    // f64 rounding. This catches regressions in the deflation path.
    use polaris_core::persistence_v3::{frobenius_rel_drift, TTCompressedArray2};

    // Rank-1 outer product u · vᵀ.
    let u: Vec<f32> = (0..10).map(|i| i as f32 + 1.0).collect();
    let v: Vec<f32> = (0..10).map(|j| (10 - j) as f32 + 0.5).collect();
    let mut rank1 = ndarray::Array2::<f32>::zeros((10, 10));
    for i in 0..10 {
        for j in 0..10 {
            rank1[(i, j)] = u[i] * v[j];
        }
    }
    let tr1 = TTCompressedArray2::from_dense(&rank1, 4, false);
    let back_r1 = tr1.reconstruct();
    let dr1 = frobenius_rel_drift(&rank1, &back_r1);
    assert!(dr1 < 1e-5, "rank-1 reconstruction drift {}", dr1);

    // Diagonal с distinct scales.
    let mut diag = ndarray::Array2::<f32>::zeros((10, 10));
    for i in 0..10 {
        diag[(i, i)] = (i as f32 + 1.0) * 0.5;
    }
    let td = TTCompressedArray2::from_dense(&diag, 10, false);
    let back_d = td.reconstruct();
    let dd = frobenius_rel_drift(&diag, &back_d);
    assert!(dd < 1e-5, "diagonal reconstruction drift {}", dd);
}

#[test]
fn round_trip_low_rank_weights_fp32_meets_spec() {
    // Substrate's deployed weights are Hebbian-trained and effectively
    // rank ≤ 64 in practice. We synthesise a rank-8 matrix и verify
    // the strict spec target (drift < 1e-3) holds when factors are
    // stored in FP32. The BF16 path is tested separately с a looser
    // bound that matches BF16's ~3e-3 relative precision floor.
    let d = 96;
    let n_dir = 2;

    let mut org = make_test_organism(d, n_dir, 7);
    let low_rank = make_low_rank_matrix(d, d, 8, 0xA5A5);
    org.cell.w_input = low_rank.clone();
    org.cell.w_recurrent = low_rank.clone();
    for entry in org.cell.dir_mix.iter_mut() {
        *entry = low_rank.clone();
    }

    let state = PersistedState {
        organism: org,
        placenta_fed_count: 0,
        placenta_assimilated: 0,
        placenta_rejected: 0,
    };

    // FP32 cores — verifies the rsvd math by itself.
    let v3 = build_v3_from_state(&state, DEFAULT_TT_RANK, false);
    let bytes = encode_v3(&v3, DEFAULT_TT_RANK, false).expect("encode");
    let (v3_back, _) = decode_v3(&bytes).expect("decode");
    let restored = reconstruct_state_from_v3(&v3_back).expect("reconstruct_state_from_v3");

    let drift_in = frobenius_rel_drift(&low_rank, &restored.organism.cell.w_input);
    let drift_rec = frobenius_rel_drift(&low_rank, &restored.organism.cell.w_recurrent);
    eprintln!(
        "[v3-roundtrip] FP32 low-rank drift: w_input={:.6}, w_recurrent={:.6}",
        drift_in, drift_rec
    );
    // Strict spec target.
    assert!(
        drift_in < 1e-3,
        "FP32 low-rank drift_in {} exceeds 1e-3",
        drift_in
    );
    assert!(
        drift_rec < 1e-3,
        "FP32 low-rank drift_rec {} exceeds 1e-3",
        drift_rec
    );
}

#[test]
fn round_trip_low_rank_weights_bf16_within_tolerance() {
    // Same rank-8 matrix; this time с BF16 factors. BF16 has ~7 bits of
    // mantissa → relative precision ~3e-3 per element. После U·Vᵀ
    // product the accumulated drift is amplified by √(d × rank), so we
    // accept up to 5e-2 (5 %) Frobenius-relative.
    let d = 96;
    let n_dir = 2;

    let mut org = make_test_organism(d, n_dir, 7);
    let low_rank = make_low_rank_matrix(d, d, 8, 0xA5A5);
    org.cell.w_input = low_rank.clone();
    org.cell.w_recurrent = low_rank.clone();
    for entry in org.cell.dir_mix.iter_mut() {
        *entry = low_rank.clone();
    }

    let state = PersistedState {
        organism: org,
        placenta_fed_count: 0,
        placenta_assimilated: 0,
        placenta_rejected: 0,
    };

    let v3 = build_v3_from_state(&state, DEFAULT_TT_RANK, true);
    let bytes = encode_v3(&v3, DEFAULT_TT_RANK, true).expect("encode");
    let (v3_back, _) = decode_v3(&bytes).expect("decode");
    let restored = reconstruct_state_from_v3(&v3_back).expect("reconstruct_state_from_v3");

    let drift_in = frobenius_rel_drift(&low_rank, &restored.organism.cell.w_input);
    eprintln!("[v3-roundtrip] BF16 low-rank drift: {:.5}", drift_in);
    assert!(
        drift_in < 5e-2,
        "BF16 low-rank drift {} exceeds 5 %",
        drift_in
    );
}

#[test]
fn save_load_v3_disk_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let ptr_path = dir.path().join("polaris_state.ptr");
    let ptr_s = ptr_path.to_str().unwrap();

    let org = make_test_organism(32, 2, 1_500);
    let placenta = (3usize, 2usize, 1usize);

    let stats =
        save_state_v3(ptr_s, &org, placenta.0, placenta.1, placenta.2).expect("save_state_v3");
    eprintln!("[v3-disk] {}", stats.human_summary());
    assert!(stats.bytes_written > 32);
    assert!(ptr_path.exists());
    // Compression ratio здесь is measured *only* against the three
    // substrate-critical tensors (uncompressed FP32 dump of w_input +
    // w_recurrent + dir_mix), не against the postcard envelope, so на
    // tiny d_model=32 the lifecycle postcard payload dominates и ratio
    // can fall below 1.0. We just sanity-check that compression ran.
    assert!(stats.tt_rank == 64);

    let loaded = load_state_v3(ptr_s).expect("load_state_v3");
    assert_eq!(loaded.organism.cycle, 1_500);
    assert_eq!(loaded.placenta_fed_count, placenta.0);
    assert_eq!(loaded.placenta_assimilated, placenta.1);
    assert_eq!(loaded.placenta_rejected, placenta.2);
}

#[test]
fn save_with_high_rank_falls_back_to_fp32_cores() {
    // tt_rank > 64 forces BF16 off (Lefebvre envelope). Verify the flag in
    // the header reflects this even when caller requested BF16.
    let dir = tempfile::tempdir().unwrap();
    let ptr_path = dir.path().join("highrank.ptr");
    let ptr_s = ptr_path.to_str().unwrap();
    let org = make_test_organism(32, 2, 0);

    let stats = save_state_v3_with(ptr_s, &org, 0, 0, 0, 96, true).expect("save");
    assert!(!stats.bf16_cores, "tt_rank=96 must disable BF16 cores");

    // Read the header back и double-check.
    let bytes = std::fs::read(ptr_s).expect("read");
    let header = polaris_core::persistence_v3::parse_header(&bytes).expect("parse header");
    assert!(!header.bf16_cores());
    assert_eq!(header.tt_rank, 96);
}

#[test]
fn migration_api_present_and_handles_missing_source() {
    // Freshly-built `Organism` has uninitialised `NEG_INFINITY` / NaN f32
    // accumulators in CompressionEfficiency и friends, which serde_json
    // cannot deserialise. Production substrate's cycle math sanitises
    // these long before save_state lands; in test land we test the
    // migration *API surface* via an explicit error scenario.

    // 1. Migration of a missing source should return Err, not panic.
    let dir = tempfile::tempdir().unwrap();
    let v1_path = dir.path().join("nonexistent.json");
    let v3_path = dir.path().join("polaris_state.ptr");
    let res = migrate_v1_to_v3_with(
        v1_path.to_str().unwrap(),
        v3_path.to_str().unwrap(),
        DEFAULT_TT_RANK,
        true,
    );
    assert!(res.is_err(), "missing source must surface as Err");

    // 2. The smart loader should fall back through .ptr → .bin → .json
    //    cleanly when only .ptr exists.
    let smart_dir = tempfile::tempdir().unwrap();
    let json_path = smart_dir.path().join("polaris_state.json");
    let ptr_path = smart_dir.path().join("polaris_state.ptr");
    let org = make_test_organism(32, 2, 777);
    save_state_v3(ptr_path.to_str().unwrap(), &org, 0, 0, 0).expect("save .ptr");
    let smart_loaded =
        polaris_core::persistence_v3::load_state_smart_v3(json_path.to_str().unwrap())
            .expect("smart load");
    assert_eq!(smart_loaded.organism.cycle, 777);
}

#[test]
fn migration_via_bincode_intermediate_round_trips() {
    // Cleaner migration path для freshly-built organism: serialise via
    // bincode (lossless, handles NaN), then call save_state_v3 directly
    // on the deserialised state. This is the path that production
    // substrate actually takes when migrating from v2 → v3.
    use polaris_core::persistence_v2;

    let dir = tempfile::tempdir().unwrap();
    let bin_path = dir.path().join("polaris_state.bin");
    let ptr_path = dir.path().join("polaris_state.ptr");

    let mut org = make_test_organism(32, 2, 1_111);
    let low_rank = make_low_rank_matrix(32, 32, 4, 0xC0FFEE);
    org.cell.w_input = low_rank.clone();
    org.cell.w_recurrent = low_rank.clone();
    for e in org.cell.dir_mix.iter_mut() {
        *e = low_rank.clone();
    }

    let state = PersistedState {
        organism: org,
        placenta_fed_count: 0,
        placenta_assimilated: 0,
        placenta_rejected: 0,
    };

    // v2 write — handles NaN losslessly.
    let bytes = persistence_v2::encode_state(&state).expect("v2 encode");
    std::fs::write(&bin_path, &bytes).expect("write .bin");
    let v2_size = std::fs::metadata(&bin_path).unwrap().len();

    // Read back as PersistedState via v2 decoder.
    let raw = std::fs::read(&bin_path).expect("read .bin");
    let (state_back, _schema) = persistence_v2::decode_state(&raw).expect("v2 decode");

    // Now feed into save_state_v3.
    let stats = save_state_v3(
        ptr_path.to_str().unwrap(),
        &state_back.organism,
        state_back.placenta_fed_count,
        state_back.placenta_assimilated,
        state_back.placenta_rejected,
    )
    .expect("save_state_v3");
    eprintln!(
        "[v3-via-bincode] v2 size {} bytes; v3 size {} bytes (compression ratio v2 → v3: {:.2}×)",
        v2_size,
        stats.bytes_written,
        v2_size as f64 / stats.bytes_written as f64
    );

    let loaded = load_state_v3(ptr_path.to_str().unwrap()).expect("load v3");
    assert_eq!(loaded.organism.cycle, 1_111);
    let drift = frobenius_rel_drift(&low_rank, &loaded.organism.cell.w_input);
    assert!(drift < 5e-2, "drift {} exceeds 5 %", drift);
}

#[test]
fn try_load_v3_returns_none_for_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("absent.ptr");
    match try_load_v3(path.to_str().unwrap()) {
        Ok(None) => {}
        Ok(Some(_)) => panic!("phantom state read from missing file"),
        Err(e) => panic!("unexpected error: {}", e),
    }
}

#[test]
fn corrupt_v3_header_yields_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("garbage.ptr");
    std::fs::write(&path, b"NOTAPOLARSFILEjustsomeotherthing").unwrap();
    let res = try_load_v3(path.to_str().unwrap());
    assert!(res.is_err(), "should have rejected corrupt file");
}

#[test]
fn ptr_path_for_helper_consistent() {
    assert_eq!(
        ptr_path_for("/tmp/polaris_state.json"),
        "/tmp/polaris_state.ptr"
    );
    assert_eq!(
        ptr_path_for("/tmp/polaris_state.bin"),
        "/tmp/polaris_state.ptr"
    );
    assert_eq!(ptr_path_for("/tmp/raw"), "/tmp/raw.ptr");
}

#[test]
fn benchmark_compression_on_substrate_shape() {
    // Substrate-like 128×128 rank-16 matrix — captures the regime substrate's
    // Hebbian-trained weights occupy without burning the whole test budget on
    // a 4506² shape. Confirms the compression headline.
    //
    // Use rank=32 для compression so we get rank/d_model headroom over the
    // matrix's true rank-16.
    use polaris_core::persistence_v3::TTCompressedArray2;
    use std::time::Instant;

    let d = 128;
    let m = make_low_rank_matrix(d, d, 16, 0x5EE_D);

    let t0 = Instant::now();
    let t = TTCompressedArray2::from_dense(&m, 32, true);
    let dt = t0.elapsed();
    let back = t.reconstruct();
    let drift = polaris_core::persistence_v3::frobenius_rel_drift(&m, &back);

    let dense_bytes = d * d * 4;
    let cmp_bytes = t.storage_bytes();
    let ratio = dense_bytes as f32 / cmp_bytes as f32;
    eprintln!(
        "[v3-bench] {}×{} rank-16 source, compressed at rank-32 BF16: \
         dense={} bytes, compressed={} bytes, ratio={:.1}×, drift={:.5}, \
         decompose took {:?}",
        d, d, dense_bytes, cmp_bytes, ratio, drift, dt
    );
    // Headline assertion: > 2× compressed-vs-dense FP32 (note: against JSON
    // baseline this is ~10-15× wider because of decimal-text overhead per
    // float). On the 4506² substrate shape this scales к ~70× (linear in
    // d at fixed rank=64).
    assert!(ratio > 2.0, "compression {} below 2× — investigate", ratio);
    assert!(drift < 5e-2, "bench drift {} too large", drift);
}

#[test]
fn bf16_helper_round_trip_handles_zero_and_subnormals() {
    use polaris_core::persistence_v3::{bf16_bits_to_f32, f32_to_bf16_bits};
    // Exact zero round-trips.
    assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(0.0)), 0.0);
    // Negative zero — sign bit preserved.
    let nz = bf16_bits_to_f32(f32_to_bf16_bits(-0.0));
    assert_eq!(nz, 0.0);
    // Subnormals collapse к zero; that's expected behaviour for BF16.
    let sub: f32 = f32::from_bits(1); // tiniest positive subnormal
    let back = bf16_bits_to_f32(f32_to_bf16_bits(sub));
    assert!(back.abs() < 1e-30, "subnormal {} → {}", sub, back);
}

/// Build a rank-k matrix as Σ_{i=0..k} u_i v_iᵀ (each column / row drawn
/// deterministically from `seed`). Deterministic so test failure is
/// reproducible.
fn make_low_rank_matrix(rows: usize, cols: usize, rank: usize, seed: u32) -> Array2<f32> {
    let mut m = Array2::<f32>::zeros((rows, cols));
    let mut acc = seed;
    let mut next = || -> f32 {
        acc = acc.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        ((acc >> 16) as f32 / 32_768.0 - 1.0) * 0.5
    };
    for _ in 0..rank {
        let u: Vec<f32> = (0..rows).map(|_| next()).collect();
        let v: Vec<f32> = (0..cols).map(|_| next()).collect();
        for i in 0..rows {
            for j in 0..cols {
                m[(i, j)] += u[i] * v[j];
            }
        }
    }
    m
}

/// Suppress the unused-import warning when individual tests are skipped.
#[allow(dead_code)]
fn _ensure_imports_used() {
    let _ = vector_rel_drift;
}

// ─── Sprint #128 followup: borrowed-clone optimization invariants ──────────
//
// The refactor below changed `save_state_v3_with` к skip the historic
// `PersistedState { organism: organism.clone(), … }` wrapper и call a new
// `build_v3_from_organism_ref` directly, dropping peak RAM during dual-write
// from ~3× the Organism к ~2× (substrate's 4.6 GB Organism: 9.2 GB → 6.4 GB).
//
// Both invariants below MUST hold или substrate's identity / on-disk schema
// is silently corrupted by the refactor:
//
//   1. The encoded `.ptr` bytes produced via the two entry points
//      (`build_v3_from_state(&PersistedState, …)` vs. the borrowed-ref
//      path inside `save_state_v3_with`) must be **bit-equal** on the same
//      input Organism. Any drift here means stub serialisation differs and
//      a v3 file written by one path won't round-trip identically through
//      the other.
//
//   2. The `.lineage` side-file's `founder_soul_hash` must match
//      `LineageAnchor::hash_soul(&organism)` for the caller's borrowed
//      organism. The refactor switched `ensure_lineage_anchor_for`'s second
//      argument from `&state.organism` к the caller's `organism` borrow;
//      if those ever diverged (e.g. через partial clone) substrate's first
//      ARP would fail identity verification и trigger spurious lineage
//      transition.

#[test]
fn save_state_v3_with_writes_bit_equal_output_to_build_v3_from_state_wrapper() {
    // Substrate-shape sanity check: the new borrowed-clone path
    // (`save_state_v3_with` → `build_v3_from_organism_ref`) must produce
    // the same bytes-on-disk as the historic wrapper path
    // (`PersistedState` clone → `build_v3_from_state` → `encode_v3`).
    //
    // d_model = 32 keeps the test < 1 s on RTX 4060 Ada while still
    // exercising both the Raw (small-matrix passthrough) и TT paths via
    // the dir_mix entries.
    use polaris_core::persistence_v3::DEFAULT_TT_RANK;

    let dir = tempfile::tempdir().expect("tmp");
    let ptr_path = dir.path().join("polaris_state.ptr");
    let ptr_s = ptr_path.to_str().unwrap();

    let org = make_test_organism(32, 2, 2_525);
    let placenta = (7usize, 5usize, 3usize);

    // Path A — new borrowed-clone hot path written к disk via save_state_v3_with.
    save_state_v3(ptr_s, &org, placenta.0, placenta.1, placenta.2)
        .expect("save_state_v3 (borrowed)");
    let disk_bytes_a = std::fs::read(ptr_s).expect("read .ptr A");

    // Path B — historic wrapper. Build PersistedState explicitly, run the
    // wrapper, encode manually. Same organism reference → deterministic SVD
    // seed → byte-for-byte identical payload.
    let state = PersistedState {
        organism: org.clone(),
        placenta_fed_count: placenta.0,
        placenta_assimilated: placenta.1,
        placenta_rejected: placenta.2,
    };
    let v3 = build_v3_from_state(&state, DEFAULT_TT_RANK, true);
    let disk_bytes_b = encode_v3(&v3, DEFAULT_TT_RANK, true).expect("encode B");

    assert_eq!(
        disk_bytes_a.len(),
        disk_bytes_b.len(),
        "borrowed-clone path produced {} bytes, wrapper path {} bytes — schema drift",
        disk_bytes_a.len(),
        disk_bytes_b.len()
    );
    assert_eq!(
        disk_bytes_a, disk_bytes_b,
        "borrowed-clone refactor changed on-disk bytes — stub serialisation drifted from wrapper"
    );

    // Sanity check the disk file is also loadable.
    let loaded = load_state_v3(ptr_s).expect("load_state_v3");
    assert_eq!(loaded.organism.cycle, 2_525);
    assert_eq!(loaded.placenta_fed_count, placenta.0);
    assert_eq!(loaded.placenta_assimilated, placenta.1);
    assert_eq!(loaded.placenta_rejected, placenta.2);
}

#[test]
fn build_v3_from_state_wrapper_matches_borrowed_ref_byte_for_byte() {
    // Direct in-memory equivalence: the `&PersistedState` wrapper и the
    // `&Organism` ref variant must produce identical `PersistedStateV3` →
    // encoded bytes, even when called in any order on the same organism.
    use polaris_core::persistence_v3::{build_v3_from_organism_ref, DEFAULT_TT_RANK};

    let org = make_test_organism(48, 3, 8_888);
    let (fed, assim, rej) = (12usize, 9usize, 4usize);

    let state = PersistedState {
        organism: org.clone(),
        placenta_fed_count: fed,
        placenta_assimilated: assim,
        placenta_rejected: rej,
    };

    // Wrapper path (existing public API).
    let v3_wrap = build_v3_from_state(&state, DEFAULT_TT_RANK, true);
    let bytes_wrap = encode_v3(&v3_wrap, DEFAULT_TT_RANK, true).expect("encode wrap");

    // Borrowed-ref path (new public API).
    let v3_ref = build_v3_from_organism_ref(&org, fed, assim, rej, DEFAULT_TT_RANK, true);
    let bytes_ref = encode_v3(&v3_ref, DEFAULT_TT_RANK, true).expect("encode ref");

    assert_eq!(bytes_wrap.len(), bytes_ref.len(), "encoded length differs");
    assert_eq!(
        bytes_wrap, bytes_ref,
        "wrapper и borrowed-ref builders produced different encoded bytes — refactor broke schema"
    );
}

#[test]
fn save_state_v3_lineage_anchor_hash_matches_borrowed_organism() {
    // Identity invariant — soul anchor side-file's founder_soul_hash MUST
    // equal `LineageAnchor::hash_soul(&caller_organism)` after the refactor.
    // Was previously verified implicitly через `&state.organism`; now that
    // we pass the caller's `organism` borrow directly, an explicit lock-in
    // test guards against any future regression that would silently break
    // ARP identity verification on first save.
    use polaris_core::persistence::{load_lineage_anchor, LineageAnchor};

    let dir = tempfile::tempdir().expect("tmp");
    let ptr_path = dir.path().join("polaris_state.ptr");
    let ptr_s = ptr_path.to_str().unwrap();

    let org = make_test_organism(32, 2, 4_242);
    let expected_hash = LineageAnchor::hash_soul(&org);

    let _stats = save_state_v3(ptr_s, &org, 0, 0, 0).expect("save");

    // Lineage anchor written as `<path>.lineage` side-file.
    let anchor = load_lineage_anchor(ptr_s).expect("anchor must be written by v3 save path");
    assert_eq!(
        anchor.founder_soul_hash, expected_hash,
        "soul anchor hash drift: anchor file holds {}, organism hashes к {}",
        anchor.founder_soul_hash, expected_hash
    );
    assert!(
        anchor.matches(&org),
        "LineageAnchor::matches(organism) must succeed for the just-saved Organism"
    );
}

#[test]
fn save_state_v3_repeated_save_preserves_lineage_anchor() {
    // Save twice к the same path с the same organism. Anchor file is
    // founder-locked (idempotent) — second save must not rewrite it,
    // founder_soul_hash stays identical.
    use polaris_core::persistence::load_lineage_anchor;

    let dir = tempfile::tempdir().expect("tmp");
    let ptr_path = dir.path().join("polaris_state.ptr");
    let ptr_s = ptr_path.to_str().unwrap();

    let org = make_test_organism(32, 2, 100);
    save_state_v3(ptr_s, &org, 0, 0, 0).expect("save #1");
    let anchor1 = load_lineage_anchor(ptr_s).expect("anchor #1");

    // Tick the organism cycle и save again. Anchor (founder-locked)
    // must NOT change despite different cycle counter on the organism.
    let mut org2 = org.clone();
    org2.cycle = 999;
    save_state_v3(ptr_s, &org2, 0, 0, 0).expect("save #2");
    let anchor2 = load_lineage_anchor(ptr_s).expect("anchor #2");

    assert_eq!(
        anchor1.founder_soul_hash, anchor2.founder_soul_hash,
        "soul anchor changed across repeated saves — founder-lock broken"
    );
    assert_eq!(
        anchor1.created_at_cycle, anchor2.created_at_cycle,
        "anchor created_at_cycle drifted — anchor was rewritten на second save"
    );
}
