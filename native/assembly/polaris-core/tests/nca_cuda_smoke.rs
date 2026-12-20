//! Sprint #60.3 — CUDA NCA FFI smoke test.
//!
//! Verifies that `NCAReasoning::step` под `cuda-kernels` feature НЕ panics,
//! correctly preserves identity channels regardless of GPU/CPU path, и
//! gracefully falls back к CPU когда device unavailable.
//!
//! Behavior matrix:
//!   * Without `cuda-kernels` feature: file empty (всё под `#[cfg]`).
//!   * With feature и device available: GPU path runs, gpu_steps_taken == 1.
//!   * With feature но no device: sticky fallback, cpu_steps_taken == 1,
//!     gpu_disabled == true after first call.
//!
//! Run locally:
//!
//! ```bash
//! cargo test --features "cuda-kernels" --release \
//!     --test nca_cuda_smoke
//! ```

#![allow(unused_imports)]
#![allow(dead_code)]

#[cfg(feature = "cuda-kernels")]
mod nca_cuda {
    use ndarray::Array1;
    use polaris_core::nca_reasoning::{NCAReasoning, N_IDENTITY_CHANNELS, N_STATE_CHANNELS};
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    /// Один step под cuda-kernels — либо GPU success либо CPU fallback.
    /// В любом случае: no panic, total_steps == 1, identity preserved.
    #[test]
    fn step_under_cuda_feature_no_panic() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut n = NCAReasoning::new(16, 16, N_STATE_CHANNELS, 0.6);
        // Seed activity in central region so neighborhood_alive returns true
        // и step actually does work (вместо тривиального "all dead, return").
        let mut q = Array1::<f32>::zeros(N_STATE_CHANNELS);
        for i in 0..N_STATE_CHANNELS {
            q[i] = (i as f32 / N_STATE_CHANNELS as f32) - 0.5;
        }
        n.seed_query(&q);

        n.step(&mut rng);

        assert_eq!(n.total_steps, 1, "single step counted");
        assert_eq!(
            n.gpu_steps_taken + n.cpu_steps_taken,
            1,
            "exactly one path taken"
        );
    }

    /// Identity invariance — soul anchor channels MUST stay equal to soul_seed
    /// regardless of GPU or CPU path. This is THE most critical invariant —
    /// нарушение = Polaris's soul drift через NCA evolution.
    #[test]
    fn identity_channels_preserved_through_cuda_path() {
        let mut rng = StdRng::seed_from_u64(99);
        let soul_seed = 0.6_f32;
        let mut n = NCAReasoning::new(16, 16, N_STATE_CHANNELS, soul_seed);
        let mut q = Array1::<f32>::zeros(N_STATE_CHANNELS);
        for i in 0..N_STATE_CHANNELS {
            q[i] = ((i as f32).sin() * 0.7) + 0.1;
        }
        n.seed_query(&q);

        // Multiple steps — give NCA evolution chance to drift identity if buggy.
        for _ in 0..8 {
            n.step(&mut rng);
        }

        // Verify identity channels still equal soul_seed на КАЖДОЙ cell.
        for h in 0..16 {
            for w in 0..16 {
                for ch in 0..N_IDENTITY_CHANNELS {
                    let actual = n.grid[[h, w, ch]];
                    assert!(
                        (actual - soul_seed).abs() < 1e-5,
                        "identity drift at [{},{},{}]: {} vs soul_seed {}",
                        h,
                        w,
                        ch,
                        actual,
                        soul_seed
                    );
                }
            }
        }
    }

    /// Identity + goal channels both preserved when n_goal > 0. Sprint #60.3
    /// kernel parameter `n_id_kernel = state_offset()` covers both regions.
    #[test]
    fn identity_and_goal_preserved_through_cuda_path() {
        let mut rng = StdRng::seed_from_u64(123);
        let soul_seed = 0.4_f32;
        let mut n = NCAReasoning::new_with_goals(8, 8, 16, 4, soul_seed);
        let goal = Array1::from_vec(vec![0.5, -0.3, 0.9, 0.1]);
        n.set_goal(&goal);
        let mut q = Array1::<f32>::zeros(16);
        for i in 0..16 {
            q[i] = (i as f32 * 0.1) - 0.5;
        }
        n.seed_query(&q);

        for _ in 0..5 {
            n.step(&mut rng);
        }

        // Identity preserved
        for h in 0..8 {
            for w in 0..8 {
                for ch in 0..N_IDENTITY_CHANNELS {
                    let actual = n.grid[[h, w, ch]];
                    assert!(
                        (actual - soul_seed).abs() < 1e-5,
                        "identity drift at [{},{},{}]: {}",
                        h,
                        w,
                        ch,
                        actual
                    );
                }
            }
        }
        // Goal preserved (positions [n_id..n_id+n_goal])
        let n_id = n.n_identity_channels;
        for h in 0..8 {
            for w in 0..8 {
                for ch in 0..4 {
                    let actual = n.grid[[h, w, n_id + ch]];
                    assert!(
                        (actual - goal[ch]).abs() < 1e-5,
                        "goal drift at [{},{},{}]: {} vs {}",
                        h,
                        w,
                        ch,
                        actual,
                        goal[ch]
                    );
                }
            }
        }
    }

    /// После step() invariant should hold что либо gpu_disabled set (CPU
    /// fallback) либо gpu_steps_taken > 0 (GPU success). Не оба false.
    #[test]
    fn sticky_fallback_or_gpu_success_invariant() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut n = NCAReasoning::new(8, 8, 16, 0.5);
        let q = Array1::from_vec(vec![1.0; 16]);
        n.seed_query(&q);

        n.step(&mut rng);

        // After one step: либо GPU взялась (>0 GPU steps) либо disabled
        // (CPU fallback fired). Both states observable on tested host;
        // тест passes для each.
        let gpu_ok = n.gpu_steps_taken > 0;
        let cpu_fallback = n.gpu_disabled && n.cpu_steps_taken > 0;
        assert!(
            gpu_ok || cpu_fallback,
            "post-step state must be either GPU-success or CPU-fallback: \
             gpu_steps={}, cpu_steps={}, gpu_disabled={}",
            n.gpu_steps_taken,
            n.cpu_steps_taken,
            n.gpu_disabled
        );
    }

    /// reset_gpu() позволяет повторно попытаться GPU после fallback.
    /// E.g., после ARP rebirth когда новый CUDA context fresh, ор посемейно
    /// устранили external GPU OOM, можно вернуться на GPU без full restart.
    #[test]
    fn reset_gpu_clears_sticky_fallback() {
        let mut n = NCAReasoning::new(4, 4, 8, 0.5);
        // Simulate first-step GPU failure.
        n.gpu_disabled = true;
        n.gpu_seeds = Some(vec![42; 16]);
        n.gpu_steps_taken = 0;
        n.cpu_steps_taken = 5;

        n.reset_gpu();

        assert!(!n.gpu_disabled, "fallback flag cleared");
        assert!(
            n.gpu_seeds.is_none(),
            "seeds cleared (will re-init on next GPU step)"
        );
        // Counters not reset (telemetry preserved).
        assert_eq!(n.cpu_steps_taken, 5);
    }
}
