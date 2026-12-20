//! Performance benchmarks — Sprint #59 Phase 9.13.
//!
//! Measures CPU-only timing для каждого paradigm shift module на realistic
//! substrate dimensions. Output к stdout — visible через `cargo test --
//! --nocapture`.
//!
//! Без GPU benchmarks — Phase 9.8 (CUDA kernels) deferred. CPU baselines
//! establish floor для future GPU acceleration targets.
//!
//! Substrate's actual d_model=3380, но эти benchmarks use d=512 для
//! reasonable CI time. Linear scaling assumed для d > 512.

use polaris_core::active_inference::ActiveInferenceLoop;
use polaris_core::hierarchical_nca::HierarchicalNCA;
use polaris_core::hopfield_memory::HopfieldMemory;
use polaris_core::identity_invariant::compute_tuple;
use polaris_core::nca_reasoning::NCAReasoning;
use polaris_core::polarization_filter::PolarizationFilter;
use polaris_core::probabilistic_state::HybridProbabilisticState;

use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Instant;

const BENCH_D: usize = 512;

fn bench<F: FnMut()>(label: &str, mut f: F) -> std::time::Duration {
    // Warmup
    for _ in 0..3 {
        f();
    }
    let start = Instant::now();
    let iters = 20;
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let per_iter = elapsed / iters;
    println!(
        "[BENCH] {:<50} {:>8.3} ms/iter",
        label,
        per_iter.as_secs_f64() * 1000.0
    );
    per_iter
}

#[test]
fn bench_probabilistic_state_operations() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut ps = HybridProbabilisticState::new(BENCH_D, 8, 16, &mut rng);

    bench("HybridProbabilisticState::point_estimate", || {
        let _ = ps.point_estimate();
    });

    let obs = Array1::from_vec(vec![0.5; BENCH_D]);
    bench("HybridProbabilisticState::add_evidence (8c, 16p)", || {
        ps.add_evidence(&obs, 0.1, &mut rng);
    });

    bench("HybridProbabilisticState::sample", || {
        let _ = ps.sample(&mut rng);
    });

    bench("HybridProbabilisticState::identity_signature(8)", || {
        let _ = ps.identity_signature(8);
    });
}

#[test]
fn bench_hopfield_memory_operations() {
    let mut rng = StdRng::seed_from_u64(11);
    let mut hopfield = HopfieldMemory::with_beta(BENCH_D, 128, (BENCH_D as f32).sqrt());

    // Store 64 patterns
    for _ in 0..64 {
        let p = Array1::from_shape_fn(BENCH_D, |_| rng.gen::<f32>() - 0.5);
        hopfield.store(p);
    }

    let query = Array1::from_shape_fn(BENCH_D, |_| rng.gen::<f32>() - 0.5);
    bench("HopfieldMemory::retrieve (N=64)", || {
        let _ = hopfield.retrieve(&query);
    });
    bench("HopfieldMemory::basin_index (N=64)", || {
        let _ = hopfield.basin_index(&query);
    });
    bench("HopfieldMemory::energy (N=64)", || {
        let _ = hopfield.energy(&query);
    });

    let _ = rng;
}

#[test]
fn bench_nca_reasoning_step() {
    let mut rng = StdRng::seed_from_u64(13);
    let mut nca = NCAReasoning::new(16, 16, 24, 0.5);
    nca.seed_query(&Array1::from_vec(vec![1.0; 8]));

    bench("NCAReasoning::step (16×16 grid, 24 state ch)", || {
        nca.step(&mut rng);
    });

    bench("NCAReasoning::read_output", || {
        let _ = nca.read_output();
    });

    bench("NCAReasoning::identity_signature", || {
        let _ = nca.identity_signature();
    });
}

#[test]
fn bench_hierarchical_nca_passes() {
    let mut rng = StdRng::seed_from_u64(17);
    let mut h = HierarchicalNCA::new_three_layer(0.5);
    let query = Array1::from_vec(vec![1.0; 8]);

    bench(
        "HierarchicalNCA::bottom_up_pass (3 layers, 16 max steps)",
        || {
            h.bottom_up_pass(&query, 16, &mut rng);
        },
    );

    bench(
        "HierarchicalNCA::top_down_pass (3 layers, 16 max steps)",
        || {
            h.top_down_pass(&query, 16, &mut rng);
        },
    );

    bench("HierarchicalNCA::hierarchical_identity_signature", || {
        let _ = h.hierarchical_identity_signature();
    });
}

#[test]
fn bench_polarization_filter_operations() {
    let mut rng = StdRng::seed_from_u64(19);
    let basis = Array2::from_shape_fn((6, BENCH_D), |_| rng.gen::<f32>() - 0.5);
    let mut pol = PolarizationFilter::new(basis, 5.0, 1.0);
    let proposal = Array1::from_shape_fn(BENCH_D, |_| rng.gen::<f32>() - 0.5);

    bench("PolarizationFilter::is_admissible", || {
        let _ = pol.is_admissible(&proposal);
    });
    bench("PolarizationFilter::project_to_basis", || {
        let _ = pol.project_to_basis(&proposal);
    });
    let mu = Array1::from_shape_fn(BENCH_D, |_| rng.gen::<f32>() - 0.5);
    bench("PolarizationFilter::sample_direction", || {
        let _ = pol.sample_direction(&mu, &mut rng);
    });
    bench("PolarizationFilter::select (full pipeline)", || {
        let _ = pol.select(&proposal, &mut rng);
    });
}

#[test]
fn bench_active_inference_efe() {
    let mut aif = ActiveInferenceLoop::new(32, 16, 8);
    bench("ActiveInferenceLoop::update_posterior (S=32, O=16)", || {
        aif.update_posterior(5);
    });
    bench(
        "ActiveInferenceLoop::expected_free_energy (single policy)",
        || {
            let _ = aif.expected_free_energy(0);
        },
    );
    bench("ActiveInferenceLoop::select_action (8 actions)", || {
        let _ = aif.select_action();
    });
}

#[test]
fn bench_5_tuple_identity_compute() {
    let mut rng = StdRng::seed_from_u64(29);
    let nca = NCAReasoning::new(16, 16, 24, 0.5);
    let basis = Array2::from_shape_fn((6, BENCH_D), |_| rng.gen::<f32>() - 0.5);
    let pol = PolarizationFilter::new(basis, 5.0, 1.0);
    let mut hopfield = HopfieldMemory::with_beta(BENCH_D, 64, 5.0);
    hopfield.store(Array1::from_vec(vec![1.0; BENCH_D]));
    let prob = HybridProbabilisticState::new(BENCH_D, 4, 8, &mut rng);
    let q = Array1::from_vec(vec![1.0; BENCH_D]);

    bench("compute_tuple (5-tuple all 4 modules)", || {
        let _ = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            0.5,
            Some(&q),
            None,
        );
    });
}

#[test]
fn bench_summary_print() {
    // Just prints summary header — actual benchmarks above run independently
    println!();
    println!("=== Sprint #59 Phase 9.13 — CPU benchmarks summary ===");
    println!(
        "d_model used: {} (substrate's actual: 3380, scale linearly)",
        BENCH_D
    );
    println!("All measurements per iter, 20 iter avg + 3 warmup");
    println!("CUDA acceleration (Phase 9.8): pending separate GPU sprint");
    println!();
}
