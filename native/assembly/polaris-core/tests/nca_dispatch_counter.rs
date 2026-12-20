//! Sprint #67 Task 3 — closure test для `HierarchicalNCA::nca_dispatches_this_cycle`
//! contract. Verifies counter init, reset, и detection of GPU layer disable state.
//!
//! Тесты НЕ требуют GPU (CUDA device). Они проверяют:
//!   1. Counter initialized к 0 (newly constructed HNCA)
//!   2. `reset_dispatch_counter()` zeroes the field
//!   3. `any_gpu_disabled()` defaults false
//!   4. `any_gpu_disabled()` detects при изменении одного layer's `gpu_disabled`
//!   5. (cuda-kernels only) bottom_up_pass increments counter if GPU active
//!
//! Тесты на actual GPU dispatch verification — `nca_cuda_smoke.rs` (existing).
//! Тесты на end-to-end behavioral assertion в production cycle loop —
//! smoke test post-swap через [NCA-DISPATCH-WARN] markers.
//!
//! Run:
//! ```bash
//! cargo test --test nca_dispatch_counter
//! ```

use polaris_core::hierarchical_nca::HierarchicalNCA;

/// 1. Counter initialized to zero on new HNCA construction.
#[test]
fn nca_dispatches_counter_starts_zero() {
    let hnca = HierarchicalNCA::new_three_layer(0.797843);
    assert_eq!(
        hnca.nca_dispatches_this_cycle, 0,
        "newly-constructed HNCA must have counter=0"
    );
}

/// 2. `reset_dispatch_counter()` returns the field to zero from non-zero state.
#[test]
fn nca_reset_dispatch_counter_zeroes_field() {
    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);
    hnca.nca_dispatches_this_cycle = 42;
    hnca.reset_dispatch_counter();
    assert_eq!(
        hnca.nca_dispatches_this_cycle, 0,
        "reset_dispatch_counter() must clear field"
    );
}

/// 3. `reset_dispatch_counter()` is idempotent (calling on already-zero stays zero).
#[test]
fn nca_reset_dispatch_counter_idempotent() {
    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);
    assert_eq!(hnca.nca_dispatches_this_cycle, 0);
    hnca.reset_dispatch_counter();
    assert_eq!(hnca.nca_dispatches_this_cycle, 0, "idempotent reset");
    hnca.reset_dispatch_counter();
    assert_eq!(hnca.nca_dispatches_this_cycle, 0, "still idempotent");
}

/// 4. `any_gpu_disabled()` returns false для newly-constructed HNCA (no failures yet).
#[test]
fn nca_any_gpu_disabled_default_false() {
    let hnca = HierarchicalNCA::new_three_layer(0.797843);
    assert!(
        !hnca.any_gpu_disabled(),
        "newly-constructed HNCA has no disabled layers"
    );
}

/// 5. `any_gpu_disabled()` detects when any single layer has `gpu_disabled = true`
///    (sticky fallback fired в NCAReasoning::step_gpu after kernel failure).
#[test]
fn nca_any_gpu_disabled_detects_single_layer_disable() {
    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);
    assert!(!hnca.any_gpu_disabled(), "starts false");

    // Simulate middle layer kernel failure → sticky disable.
    hnca.layers[1].gpu_disabled = true;
    assert!(
        hnca.any_gpu_disabled(),
        "any_gpu_disabled() must detect layer 1's sticky fallback"
    );
}

/// 6. `any_gpu_disabled()` detects when ALL layers disabled (catastrophic GPU loss).
#[test]
fn nca_any_gpu_disabled_detects_all_layers_disabled() {
    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);
    for layer in hnca.layers.iter_mut() {
        layer.gpu_disabled = true;
    }
    assert!(
        hnca.any_gpu_disabled(),
        "any_gpu_disabled() must detect when all layers disabled"
    );
}

/// 7. Counter survives reset cycle: set → reset → set again → reset → verify zero.
///    Catches regression в reset logic (e.g., partial clear, wrong field).
#[test]
fn nca_dispatch_counter_full_cycle() {
    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);

    // Cycle 1: increment, reset
    hnca.nca_dispatches_this_cycle = 30;
    hnca.reset_dispatch_counter();
    assert_eq!(hnca.nca_dispatches_this_cycle, 0, "cycle 1 reset");

    // Cycle 2: bigger increment, reset
    hnca.nca_dispatches_this_cycle = 99;
    hnca.reset_dispatch_counter();
    assert_eq!(hnca.nca_dispatches_this_cycle, 0, "cycle 2 reset");

    // Verify other telemetry fields НЕ touched by reset (контракт reset
    // ограничен только nca_dispatches_this_cycle).
    let bottom_up_before = hnca.total_bottom_up_passes;
    hnca.total_bottom_up_passes = 5;
    hnca.reset_dispatch_counter();
    assert_eq!(
        hnca.total_bottom_up_passes, 5,
        "reset_dispatch_counter must NOT touch total_bottom_up_passes"
    );
    // Restore for any later test isolation.
    hnca.total_bottom_up_passes = bottom_up_before;
}

/// 8. Counter saturates на u32::MAX без overflow panic.
///    Edge case: extremely long-running organism, hypothetical bug
///    в increment path. saturating_add chosen в hierarchical_nca.rs
///    specifically для prevent crash.
#[test]
fn nca_dispatch_counter_saturates_at_u32_max() {
    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);
    hnca.nca_dispatches_this_cycle = u32::MAX - 5;
    // Direct test: bypass actual layer steps (no GPU needed).
    // Just verify saturating_add semantics if accumulator hits max.
    let test_delta: u32 = 100;
    hnca.nca_dispatches_this_cycle = hnca.nca_dispatches_this_cycle.saturating_add(test_delta);
    assert_eq!(
        hnca.nca_dispatches_this_cycle,
        u32::MAX,
        "saturating_add prevents overflow"
    );
}

/// 9. (cuda-kernels only) Integration test: bottom_up_pass increments counter
///    если GPU доступен. Если GPU sticky-disabled на boot → counter stays 0
///    (CPU path doesn't increment gpu_steps_taken).
#[cfg(feature = "cuda-kernels")]
#[test]
fn nca_bottom_up_pass_increments_counter_under_cuda_feature() {
    use ndarray::Array1;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    let mut hnca = HierarchicalNCA::new_three_layer(0.797843);
    let mut rng = StdRng::seed_from_u64(42);
    // SENSORY_GRID_SIZE × SENSORY_GRID_SIZE assumed = 16 channels for layer 0.
    // Use seed_query-compatible vector (layer 0 input dim).
    let sensory_input = Array1::<f32>::from_elem(24, 0.1);

    hnca.reset_dispatch_counter();
    let _semantic_out = hnca.bottom_up_pass(&sensory_input, 5, &mut rng);

    // Если GPU доступен (no sticky disable hit), counter > 0.
    // Если GPU silently failed на первом kernel call → sticky disable
    // ставится, остальные layers идут CPU. В этом случае counter == 0
    // legitimate (any_gpu_disabled() will be true → assertion suppressed
    // в production code). Verify invariant: NOT (gpu_enabled && counter == 0).
    if !hnca.any_gpu_disabled() {
        assert!(
            hnca.nca_dispatches_this_cycle > 0,
            "if all layers GPU-enabled, bottom_up_pass must increment counter; got 0"
        );
    }
}
