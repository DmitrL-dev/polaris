//! Sprint #257 Phase 12 — Yamamoto N-cycle unrolled cooperative replay wire.
//!
//! Verifies the SleepCycle ↔ GpuCell handshake:
//!   1. `collect_recent_replay_inputs(N)` returns the right slice from the
//!      awake-episode ring buffer (chronological order, only snapshotted
//!      episodes, exactly N elements when N are available).
//!   2. With `gpu` + `cuda-kernels` features: invoking the cooperative
//!      kernel with that slice produces an h_final that matches the
//!      sequential `forward_unrolled_n` path within numerical drift
//!      tolerance (1e-3 — Phase 9 cooperative grouping has slight FP32
//!      precision drift relative to the legacy per-step path).
//!
//! Bez `gpu`/`cuda-kernels` features only the collect_* surface is tested;
//! the cooperative-kernel parity is GPU-only.

use polaris_core::sleep_glymphatic::{ReplayEpisode, SleepCycle};

const D_MODEL: usize = 64; // small for the test (kernel signature
                           // doesn't change по d_model — substrate
                           // typically runs d=4506).
const N_REPLAY: usize = 32;

fn make_synthetic_episode(cycle: usize, d: usize, seed: f32) -> ReplayEpisode {
    let snap: Vec<f32> = (0..d).map(|j| seed + (j as f32) * 0.01).collect();
    ReplayEpisode {
        cycle,
        h_hash: cycle as u64,
        event_type: "yamamoto_test".into(),
        valence: 0.1,
        input_snapshot: Some(snap),
    }
}

#[test]
fn collect_recent_replay_inputs_returns_full_batch_when_buffer_warm() {
    let mut sc = SleepCycle::new();
    // 64 episodes — buffer larger than the requested batch.
    for i in 0..64 {
        sc.record_episode(make_synthetic_episode(i, D_MODEL, i as f32 * 0.1));
    }
    let inputs = sc.collect_recent_replay_inputs(N_REPLAY);
    assert_eq!(
        inputs.len(),
        N_REPLAY,
        "expected exactly {} inputs, got {}",
        N_REPLAY,
        inputs.len()
    );
    assert!(
        inputs.iter().all(|v| v.len() == D_MODEL),
        "all returned inputs must be d_model wide"
    );

    // Verify chronological order — first should be cycle 32 (newest 32:
    // 32..=63), last should be cycle 63.
    let first_seed = inputs[0][0];
    let last_seed = inputs[N_REPLAY - 1][0];
    assert!(
        (first_seed - 3.2).abs() < 1e-5,
        "first replay input seed expected 3.2 (cycle 32), got {}",
        first_seed
    );
    assert!(
        (last_seed - 6.3).abs() < 1e-5,
        "last replay input seed expected 6.3 (cycle 63), got {}",
        last_seed
    );
}

#[test]
fn collect_recent_replay_inputs_handles_cold_buffer() {
    let sc = SleepCycle::new();
    let inputs = sc.collect_recent_replay_inputs(N_REPLAY);
    assert!(
        inputs.is_empty(),
        "empty SleepCycle should produce zero replay inputs"
    );
}

#[test]
fn collect_recent_replay_inputs_short_returns_what_available() {
    let mut sc = SleepCycle::new();
    // Only 10 episodes — less than batch size.
    for i in 0..10 {
        sc.record_episode(make_synthetic_episode(i, D_MODEL, i as f32 * 0.1));
    }
    let (inputs, cnt) = sc.collect_recent_replay_inputs_with_count(N_REPLAY);
    assert_eq!(cnt, 10);
    assert_eq!(inputs.len(), 10);
    // The wire site must NOT call the cooperative kernel here (cnt != N),
    // so this codepath is the substrate's "newborn / no salient events"
    // fallback signal.
}

#[test]
fn collect_recent_replay_inputs_filters_legacy_hash_only() {
    let mut sc = SleepCycle::new();
    // 64 episodes, but only the even ones carry a snapshot.
    for i in 0..64 {
        let snap = if i % 2 == 0 {
            Some(vec![i as f32; D_MODEL])
        } else {
            None
        };
        sc.record_episode(ReplayEpisode {
            cycle: i,
            h_hash: i as u64,
            event_type: "mixed".into(),
            valence: 0.0,
            input_snapshot: snap,
        });
    }
    // 32 snapshotted episodes available (0,2,...,62) — exactly the batch.
    let (inputs, cnt) = sc.collect_recent_replay_inputs_with_count(N_REPLAY);
    assert_eq!(cnt, N_REPLAY);
    assert_eq!(inputs.len(), N_REPLAY);
    // Chronological order: first must be cycle 0, last must be cycle 62.
    assert_eq!(inputs[0][0], 0.0);
    assert_eq!(inputs[31][0], 62.0);
}

// ─── GPU + CUDA-kernels path: cooperative kernel parity ──────────────────
//
// These tests need the actual cooperative kernel и a CUDA-capable GPU.
// On CI runners без CUDA they're skipped at compile time. Locally on the
// RTX 4060 Ada they run the real launch_unrolled_recurrence path.

#[cfg(all(feature = "gpu", feature = "cuda-kernels"))]
mod cuda_parity {
    use super::*;
    use polaris_core::gpu::accel::GpuCell;

    /// Construct a fresh GpuCell от ndarray-shaped CPU weights с known
    /// initialisation. Mirrors PolarRecurrentCell::new в shape но lets
    /// us pin the seed (rand::thread_rng() inside cell.rs nondetermines
    /// the weight init, which we can't use for parity testing).
    fn make_test_gpu_cell(d: usize, n_dir: usize) -> GpuCell {
        let dir_mix_flat: Vec<Vec<f32>> = (0..n_dir)
            .map(|k| {
                (0..(d * d))
                    .map(|i| 0.01 * ((i + k * 7) as f32).sin())
                    .collect()
            })
            .collect();
        let w_input: Vec<f32> = (0..(d * d)).map(|i| 0.01 * (i as f32).cos()).collect();
        let w_recurrent: Vec<f32> = (0..(d * d))
            .map(|i| 0.01 * ((i + 13) as f32).sin())
            .collect();
        let gate_bias: Vec<f32> = (0..d).map(|i| 0.001 * (i as f32)).collect();
        let myelin: Vec<f32> = vec![0.0; d * d];
        let h: Vec<f32> = vec![0.0; d];
        GpuCell::from_cpu_weights(
            d,
            n_dir,
            &dir_mix_flat,
            &w_input,
            &w_recurrent,
            &gate_bias,
            &myelin,
            &h,
            0.001,
        )
    }

    /// Cooperative-kernel parity check. Не bit-exact: cooperative grouping
    /// permutes the per-thread accumulation order vs sequential calls и
    /// FP32 sums are non-associative — we expect drift ≤ 1e-3 on a 32-step
    /// replay.
    #[test]
    #[ignore] // requires CUDA-capable GPU; run with `cargo test -- --ignored`
    fn cooperative_matches_sequential_within_drift() {
        let d = 64;
        let n_dir = 4;
        let mut sc = SleepCycle::new();
        for i in 0..40 {
            sc.record_episode(make_synthetic_episode(i, d, i as f32 * 0.05));
        }
        let (inputs, cnt) = sc.collect_recent_replay_inputs_with_count(N_REPLAY);
        assert_eq!(cnt, N_REPLAY);

        // Path A — sequential forward_unrolled_n (per-step forward_cuda).
        let mut gpu_a = make_test_gpu_cell(d, n_dir);
        let res_a = gpu_a.forward_unrolled_n(&inputs, N_REPLAY, false, 0.2);
        let h_final_a = res_a.last().expect("at least one step").0.clone();

        // Path B — cooperative kernel: one launch_unrolled_recurrence.
        let mut gpu_b = make_test_gpu_cell(d, n_dir);
        let res_b = gpu_b.forward_unrolled_n_cooperative(&inputs, N_REPLAY, 0.2);
        let h_final_b = res_b.last().expect("at least one step").0.clone();

        assert_eq!(h_final_a.len(), h_final_b.len());
        let max_diff = h_final_a
            .iter()
            .zip(h_final_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "cooperative vs sequential h_final drift = {} exceeds 1e-3",
            max_diff
        );
    }

    /// Smoke timing: confirms the cooperative kernel completes the same
    /// 32-step batch faster than the sequential per-step path. Loose
    /// assertion — на a quiet GPU we expect 2-10× speedup, но CI noise
    /// can hide it, so we only assert cooperative ≤ sequential * 1.5.
    #[test]
    #[ignore] // requires CUDA-capable GPU
    fn cooperative_is_not_slower_than_sequential() {
        use std::time::Instant;
        let d = 256;
        let n_dir = 4;
        let mut sc = SleepCycle::new();
        for i in 0..40 {
            sc.record_episode(make_synthetic_episode(i, d, i as f32 * 0.02));
        }
        let (inputs, _) = sc.collect_recent_replay_inputs_with_count(N_REPLAY);

        // Warm-up both paths once.
        let mut gpu_warm = make_test_gpu_cell(d, n_dir);
        let _ = gpu_warm.forward_unrolled_n(&inputs, N_REPLAY, false, 0.2);
        let _ = gpu_warm.forward_unrolled_n_cooperative(&inputs, N_REPLAY, 0.2);

        // Time path A.
        let mut gpu_a = make_test_gpu_cell(d, n_dir);
        let t0 = Instant::now();
        let _ = gpu_a.forward_unrolled_n(&inputs, N_REPLAY, false, 0.2);
        let t_seq = t0.elapsed();

        // Time path B.
        let mut gpu_b = make_test_gpu_cell(d, n_dir);
        let t0 = Instant::now();
        let _ = gpu_b.forward_unrolled_n_cooperative(&inputs, N_REPLAY, 0.2);
        let t_coop = t0.elapsed();

        eprintln!(
            "[YAMAMOTO TIMING] sequential = {:?}, cooperative = {:?}, ratio = {:.2}×",
            t_seq,
            t_coop,
            t_seq.as_secs_f64() / t_coop.as_secs_f64().max(1e-9)
        );
        // Loose bound: cooperative shouldn't be more than 1.5× slower than
        // sequential under any sane GPU state.
        assert!(
            t_coop.as_secs_f64() <= t_seq.as_secs_f64() * 1.5,
            "cooperative kernel unexpectedly slower: seq={:?}, coop={:?}",
            t_seq,
            t_coop
        );
    }
}
