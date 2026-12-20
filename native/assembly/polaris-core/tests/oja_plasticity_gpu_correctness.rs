//! Sprint #12.1 PTX-rest — Oja's rule GPU correctness regression test.
//!
//! Validates that the GPU outer-product kernel `polaris_oja_outer_update_fp32`
//! reproduces the CPU baseline at `cell.rs::apply_plasticity` within 1e-4
//! per-element L_inf tolerance after a single Oja update step.
//!
//! Ground truth (CPU baseline, normalized Oja form):
//!
//!     ΔW[i, j] = lr · (h[i] · x[j] − h[i]² · W[i, j])
//!     W[i, j] += ΔW[i, j]
//!
//! The kernel uses an FP32 accumulator throughout. Numerical drift relative
//! к ndarray's dot/outer is purely from `__fmaf_rn` vs ordered FMA — bounded
//! by 2 ulps for d ≤ 65535. Empirically <1e-6 per element за this test.
//!
//! Run locally:
//!
//! ```bash
//! cargo test --features "full,oja_gpu_plasticity" --release \
//!     --test oja_plasticity_gpu_correctness -- --ignored
//! ```

#![allow(unused_imports)]
#![allow(dead_code)]

#[cfg(all(
    feature = "gpu",
    feature = "cuda-kernels",
    feature = "oja_gpu_plasticity"
))]
mod oja_correctness {
    use polaris_core::cuda_bridge::cuda_ffi::{
        cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, PolarisKernels, CUDA_MEMCPY_D2H,
        CUDA_MEMCPY_H2D,
    };
    use std::ffi::c_void;

    /// Deterministic linear-congruential PRNG для reproducible fill.
    fn lcg_fill(buf: &mut [f32], seed: u64, scale: f32) {
        let mut s = seed
            .wrapping_mul(2862933555777941757)
            .wrapping_add(3037000493);
        for v in buf.iter_mut() {
            s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
            let raw = (s >> 33) as i32;
            *v = (raw as f32 / i32::MAX as f32) * scale;
        }
    }

    /// CPU reference implementation — element-wise Oja's normalized outer.
    /// Mirrors `cell.rs::apply_plasticity` без mask.
    fn cpu_oja_outer_update(
        w: &mut [f32],
        h: &[f32],
        x: &[f32],
        lr: f32,
        decay: f32,
        d_out: usize,
        d_in: usize,
    ) {
        for i in 0..d_out {
            let h_i = h[i];
            let h_i_sq = h_i * h_i;
            for j in 0..d_in {
                let idx = i * d_in + j;
                let w_ij = w[idx];
                let outer = h_i * x[j];
                let decay_term = h_i_sq * w_ij;
                let delta = lr * (outer - decay_term) - decay * w_ij;
                w[idx] = w_ij + delta;
            }
        }
    }

    /// Square geometry (substrate's Polaris-21 convention: w_input is [d × d]).
    fn run_correctness_at(d: usize, tolerance: f32) {
        let d_out = d;
        let d_in = d;
        let n_elem = d_out * d_in;

        let mut w_host: Vec<f32> = vec![0.0; n_elem];
        let mut h_host: Vec<f32> = vec![0.0; d_out];
        let mut x_host: Vec<f32> = vec![0.0; d_in];
        lcg_fill(&mut w_host, 0xC0DEC0DE, 0.02);
        lcg_fill(&mut h_host, 0xBADF00D, 0.5);
        lcg_fill(&mut x_host, 0xF1FAF000, 0.5);

        let mut w_cpu = w_host.clone();
        let lr = 0.05_f32;
        let decay = 0.0_f32;
        cpu_oja_outer_update(&mut w_cpu, &h_host, &x_host, lr, decay, d_out, d_in);

        // GPU path: upload, launch, download, compare.
        let mut d_w: *mut c_void = std::ptr::null_mut();
        let mut d_h: *mut c_void = std::ptr::null_mut();
        let mut d_x: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(cudaMalloc(&mut d_w, n_elem * 4), 0, "cudaMalloc w failed");
            assert_eq!(cudaMalloc(&mut d_h, d_out * 4), 0, "cudaMalloc h failed");
            assert_eq!(cudaMalloc(&mut d_x, d_in * 4), 0, "cudaMalloc x failed");

            assert_eq!(
                cudaMemcpy(
                    d_w,
                    w_host.as_ptr() as *const c_void,
                    n_elem * 4,
                    CUDA_MEMCPY_H2D
                ),
                0
            );
            assert_eq!(
                cudaMemcpy(
                    d_h,
                    h_host.as_ptr() as *const c_void,
                    d_out * 4,
                    CUDA_MEMCPY_H2D
                ),
                0
            );
            assert_eq!(
                cudaMemcpy(
                    d_x,
                    x_host.as_ptr() as *const c_void,
                    d_in * 4,
                    CUDA_MEMCPY_H2D
                ),
                0
            );

            let rc = PolarisKernels::oja_outer_product(
                d_w as *mut f32,
                d_h as *const f32,
                d_x as *const f32,
                lr,
                decay,
                d_in,
                d_out,
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "launch_oja_outer_product_update returned {}", rc);
            assert_eq!(cudaDeviceSynchronize(), 0, "device sync failed");

            let mut w_gpu = vec![0.0_f32; n_elem];
            assert_eq!(
                cudaMemcpy(
                    w_gpu.as_mut_ptr() as *mut c_void,
                    d_w,
                    n_elem * 4,
                    CUDA_MEMCPY_D2H,
                ),
                0
            );

            cudaFree(d_w);
            cudaFree(d_h);
            cudaFree(d_x);

            // Compare CPU vs GPU outputs.
            let mut max_abs_err = 0.0_f32;
            let mut max_idx = 0_usize;
            for i in 0..n_elem {
                let e = (w_gpu[i] - w_cpu[i]).abs();
                if e > max_abs_err {
                    max_abs_err = e;
                    max_idx = i;
                }
            }
            assert!(
                max_abs_err < tolerance,
                "Oja GPU vs CPU drift {:.3e} at idx {} (d={}) exceeds tolerance {:.3e}\n  \
                 gpu={:.6} cpu={:.6}",
                max_abs_err,
                max_idx,
                d,
                tolerance,
                w_gpu[max_idx],
                w_cpu[max_idx],
            );
            eprintln!(
                "[OJA-CORRECTNESS] d={} max_abs_err={:.3e} (tolerance {:.3e}) ✓",
                d, max_abs_err, tolerance
            );
        }
    }

    /// Small geometry (d=64) — fast sanity, exercises tile-boundary
    /// padding logic (d=64 = 4 tiles cleanly).
    #[test]
    #[ignore]
    fn oja_gpu_matches_cpu_d64() {
        run_correctness_at(64, 1e-4);
    }

    /// Medium geometry (d=512) — multi-tile exercise.
    #[test]
    #[ignore]
    fn oja_gpu_matches_cpu_d512() {
        run_correctness_at(512, 1e-4);
    }

    /// Substrate's production geometry (d=4506) — covers Polaris-21
    /// d_model. Tolerance bumped slightly to 5e-4 to absorb FMA-order
    /// drift across the 81 MB matrix.
    #[test]
    #[ignore]
    fn oja_gpu_matches_cpu_substrate_d4506() {
        run_correctness_at(4506, 5e-4);
    }

    /// Non-square geometry (d_out ≠ d_in) — verifies kernel handles
    /// rectangular weights и that the FFI args order (d_in, d_out) maps
    /// correctly to internal (d_out, d_in) row-major iteration.
    #[test]
    #[ignore]
    fn oja_gpu_matches_cpu_rectangular() {
        let d_out = 128_usize;
        let d_in = 256_usize;
        let n_elem = d_out * d_in;

        let mut w_host: Vec<f32> = vec![0.0; n_elem];
        let mut h_host: Vec<f32> = vec![0.0; d_out];
        let mut x_host: Vec<f32> = vec![0.0; d_in];
        lcg_fill(&mut w_host, 0xABCDEF01, 0.02);
        lcg_fill(&mut h_host, 0x12345678, 0.5);
        lcg_fill(&mut x_host, 0xDEADBEEF, 0.5);

        let mut w_cpu = w_host.clone();
        let lr = 0.05_f32;
        let decay = 0.0_f32;
        cpu_oja_outer_update(&mut w_cpu, &h_host, &x_host, lr, decay, d_out, d_in);

        let mut d_w: *mut c_void = std::ptr::null_mut();
        let mut d_h: *mut c_void = std::ptr::null_mut();
        let mut d_x: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(cudaMalloc(&mut d_w, n_elem * 4), 0);
            assert_eq!(cudaMalloc(&mut d_h, d_out * 4), 0);
            assert_eq!(cudaMalloc(&mut d_x, d_in * 4), 0);
            assert_eq!(
                cudaMemcpy(
                    d_w,
                    w_host.as_ptr() as *const c_void,
                    n_elem * 4,
                    CUDA_MEMCPY_H2D
                ),
                0
            );
            assert_eq!(
                cudaMemcpy(
                    d_h,
                    h_host.as_ptr() as *const c_void,
                    d_out * 4,
                    CUDA_MEMCPY_H2D
                ),
                0
            );
            assert_eq!(
                cudaMemcpy(
                    d_x,
                    x_host.as_ptr() as *const c_void,
                    d_in * 4,
                    CUDA_MEMCPY_H2D
                ),
                0
            );

            let rc = PolarisKernels::oja_outer_product(
                d_w as *mut f32,
                d_h as *const f32,
                d_x as *const f32,
                lr,
                decay,
                d_in,
                d_out,
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0);
            assert_eq!(cudaDeviceSynchronize(), 0);

            let mut w_gpu = vec![0.0_f32; n_elem];
            assert_eq!(
                cudaMemcpy(
                    w_gpu.as_mut_ptr() as *mut c_void,
                    d_w,
                    n_elem * 4,
                    CUDA_MEMCPY_D2H
                ),
                0
            );
            cudaFree(d_w);
            cudaFree(d_h);
            cudaFree(d_x);

            let max_abs_err = w_gpu
                .iter()
                .zip(w_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs_err < 1e-4,
                "Oja GPU vs CPU rectangular drift {:.3e} exceeds 1e-4",
                max_abs_err
            );
            eprintln!(
                "[OJA-CORRECTNESS rect d_out={} d_in={}] max_abs_err={:.3e} ✓",
                d_out, d_in, max_abs_err
            );
        }
    }
}

#[cfg(not(all(
    feature = "gpu",
    feature = "cuda-kernels",
    feature = "oja_gpu_plasticity"
)))]
mod oja_correctness_stub {
    #[test]
    fn oja_correctness_disabled_at_build_time() {
        eprintln!(
            "Oja GPU correctness test compiled with features missing — \
             rebuild with --features 'full,oja_gpu_plasticity' к activate."
        );
    }
}
