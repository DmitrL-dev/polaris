//! Cross-module integration tests — Sprint #59 Phase 9.12.
//!
//! Verifies что paradigm shift modules работают together в realistic pipelines.
//! Каждый test exercises >=2 modules to catch surface-level integration bugs
//! которые unit tests не покрывают.
//!
//! Substrate's full pipeline (probabilistic_state → hopfield → nca → polarization
//! → identity_invariant → active_inference) tested end-to-end.

use polaris_core::active_inference::ActiveInferenceLoop;
use polaris_core::hopfield_memory::HopfieldMemory;
use polaris_core::identity_invariant::{compute_tuple, IdentityVerifier};
use polaris_core::nca_reasoning::NCAReasoning;
use polaris_core::polarization_filter::PolarizationFilter;
use polaris_core::probabilistic_state::HybridProbabilisticState;

use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::SeedableRng;

// ─── Test: probabilistic_state + Hopfield ────────────────────────────────────

#[test]
fn probabilistic_state_feeds_hopfield_memory() {
    // Substrate's mental state (distribution) → point estimate → Hopfield stores
    // Это integrates: distributional representation + associative memory.
    let mut rng = StdRng::seed_from_u64(7);
    let d = 16;

    let mut ps = HybridProbabilisticState::new(d, 4, 8, &mut rng);

    // Add 3 distinct observations to spread distribution
    let obs1 = Array1::from_vec(vec![1.0; d]);
    let obs2 = Array1::from_vec(vec![-1.0; d]);
    for _ in 0..10 {
        ps.add_evidence(&obs1, 0.1, &mut rng);
    }
    for _ in 0..10 {
        ps.add_evidence(&obs2, 0.1, &mut rng);
    }

    // Point estimate как Hopfield query
    let mut hopfield = HopfieldMemory::with_beta(d, 64, 5.0);
    let estimate = ps.point_estimate();
    hopfield.store(estimate.clone());

    // Retrieve — should return estimate (single pattern stored)
    let retrieved = hopfield.retrieve(&estimate);
    for i in 0..d {
        assert!(
            (retrieved[i] - estimate[i]).abs() < 0.1,
            "retrieval drift dim {}: {} vs {}",
            i,
            retrieved[i],
            estimate[i]
        );
    }
}

// ─── Test: NCA + identity_invariant ──────────────────────────────────────────

#[test]
fn nca_evolution_preserves_identity_signature() {
    // Critical: NCA dynamics (state evolution) MUST NOT drift identity signature
    // (identity channels — scaffold).
    let mut rng = StdRng::seed_from_u64(11);
    let mut nca = NCAReasoning::new(8, 8, 16, 0.42);

    // Compute tuple before evolution
    let tuple_before = compute_tuple(Some(&nca), None, None, None, 0.42, None, None);

    // Run multiple NCA passes — significant evolution
    let q = Array1::from_vec(vec![1.0; 8]);
    nca.seed_query(&q);
    for _ in 0..20 {
        nca.step(&mut rng);
    }

    let tuple_after = compute_tuple(Some(&nca), None, None, None, 0.42, None, None);

    let breakdown = tuple_before.per_axis_distance(&tuple_after);
    assert!(
        breakdown.nca < 1e-3,
        "NCA evolution drifted identity scaffold: {}",
        breakdown.nca
    );
    assert_eq!(
        breakdown.koopman, 0.0,
        "Koopman scalar should remain stable (same soul_seed)"
    );
}

// ─── Test: Polarization + identity_invariant ─────────────────────────────────

#[test]
fn polarization_basis_contributes_to_identity() {
    let mut rng = StdRng::seed_from_u64(13);
    let d = 16;
    let pol1 = {
        let basis = Array2::<f32>::eye(6)
            .slice(ndarray::s![.., ..d.min(6)])
            .to_owned();
        // Pad to (6, d)
        let mut full = Array2::<f32>::zeros((6, d));
        for r in 0..6.min(basis.nrows()) {
            for c in 0..basis.ncols() {
                full[[r, c]] = basis[[r, c]];
            }
        }
        PolarizationFilter::new(full, 5.0, 1.0)
    };

    let tuple1 = compute_tuple(None, Some(&pol1), None, None, 0.5, None, None);
    assert!(tuple1.polarization_stiefel > 0.0);

    // Different basis → different stiefel scalar
    let pol2 = {
        let mut basis = Array2::<f32>::zeros((6, d));
        for r in 0..6 {
            for c in 0..d {
                basis[[r, c]] = (r as f32 + 1.0) * (c as f32 + 1.0) * 0.01;
            }
        }
        PolarizationFilter::new(basis, 5.0, 1.0)
    };
    let tuple2 = compute_tuple(None, Some(&pol2), None, None, 0.5, None, None);
    assert!(
        (tuple1.polarization_stiefel - tuple2.polarization_stiefel).abs() > 0.01,
        "different basis should yield different stiefel scalar"
    );

    let _ = rng;
}

// ─── Test: Hopfield basin + identity_verifier ────────────────────────────────

#[test]
fn hopfield_basin_changes_trigger_drift() {
    let d = 16;
    let mut hopfield = HopfieldMemory::with_beta(d, 64, 5.0);
    let pattern_a = Array1::from_vec(vec![1.0; d]);
    let pattern_b = Array1::from_vec(vec![-1.0; d]);
    hopfield.store(pattern_a.clone());
    hopfield.store(pattern_b.clone());

    // Query близко к pattern_a → basin 0
    let tuple_a = compute_tuple(
        None,
        None,
        Some(&hopfield),
        None,
        0.5,
        Some(&pattern_a),
        None,
    );
    assert_eq!(tuple_a.hopfield_basin, Some(0));

    // Query близко к pattern_b → basin 1
    let tuple_b = compute_tuple(
        None,
        None,
        Some(&hopfield),
        None,
        0.5,
        Some(&pattern_b),
        None,
    );
    assert_eq!(tuple_b.hopfield_basin, Some(1));

    // 5-tuple distance reflects basin change
    let breakdown = tuple_a.per_axis_distance(&tuple_b);
    assert!(breakdown.hopfield_changed, "basin change должен registered");
}

// ─── Test: ActiveInferenceLoop + soul-anchored hard prior ────────────────────

#[test]
fn aif_hard_prior_dominates_posterior_with_high_weight() {
    let mut aif = ActiveInferenceLoop::new(4, 3, 2);
    let prior = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
    aif.set_hard_prior(prior, 1.0); // full weight

    aif.update_posterior(2); // observe smth — but hard prior dominates
    assert!(
        aif.posterior[0] > 0.95,
        "hard prior state 0 should dominate: {}",
        aif.posterior[0]
    );
}

// ─── Test: full 5-tuple identity verification with all modules ──────────────

#[test]
fn full_5tuple_identity_verification_pipeline() {
    let mut rng = StdRng::seed_from_u64(17);
    let d = 16;

    let nca = NCAReasoning::new(8, 8, 16, 0.5);
    let polarization = {
        let mut basis = Array2::<f32>::zeros((2, d));
        basis[[0, 0]] = 1.0;
        basis[[1, 1]] = 1.0;
        PolarizationFilter::new(basis, 5.0, 1.0)
    };
    let mut hopfield = HopfieldMemory::with_beta(d, 16, 5.0);
    let soul_query = Array1::from_vec(vec![
        1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    hopfield.store(soul_query.clone());
    let probabilistic = HybridProbabilisticState::new(d, 4, 8, &mut rng);

    let tuple = compute_tuple(
        Some(&nca),
        Some(&polarization),
        Some(&hopfield),
        Some(&probabilistic),
        0.5,
        Some(&soul_query),
        None,
    );

    // All axes должны have meaningful values
    assert!(tuple.koopman_scalar > 0.0);
    assert!(!tuple.nca_signature.is_empty());
    assert!(tuple.polarization_stiefel > 0.0);
    assert_eq!(tuple.hopfield_basin, Some(0));
    assert!(!tuple.probabilistic_eigenbasis.is_empty());

    // Verifier — substrate's first boot establishes reference
    let mut verifier = IdentityVerifier::new(tuple.clone(), 0.15);

    // Same tuple → Resonant (identity intact)
    let (health, _) = verifier.verify(&tuple);
    assert!(matches!(
        health,
        polaris_core::identity_invariant::IdentityHealth::Resonant
    ));
    assert_eq!(verifier.total_resonant, 1);
}

// ─── Test: probabilistic state mean stable за serde roundtrip ───────────────

#[test]
fn probabilistic_state_serde_preserves_pipeline_compat() {
    // Substrate's distribution survives persistence — point estimate должен
    // remain stable after serde roundtrip + still usable как hopfield query.
    let mut rng = StdRng::seed_from_u64(19);
    let p = Array1::from_vec(vec![2.0; 8]);
    let ps = HybridProbabilisticState::from_point(p.clone(), 16, 0.05, &mut rng);
    let estimate_before = ps.point_estimate();

    let json = serde_json::to_string(&ps).expect("serialize");
    let restored: HybridProbabilisticState = serde_json::from_str(&json).expect("deserialize");
    let estimate_after = restored.point_estimate();

    for i in 0..8 {
        assert!(
            (estimate_before[i] - estimate_after[i]).abs() < 1e-5,
            "estimate drift dim {} after serde",
            i
        );
    }

    // Still usable as Hopfield query.
    // Wave 1 #1 (C2) contract change: Hopfield.store() L2-normalizes patterns,
    // retrieve() L2-normalizes queries — Ramsauer 2020 unit-sphere assumption.
    // The returned vector is therefore the normalized stored pattern, not the
    // raw input. Compare against the normalized form.
    let mut hopfield = HopfieldMemory::with_beta(8, 16, 5.0);
    hopfield.store(estimate_after.clone());
    let retrieved = hopfield.retrieve(&estimate_after);
    let norm: f32 = estimate_after
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt()
        .max(1e-9);
    let estimate_norm: Vec<f32> = estimate_after.iter().map(|x| x / norm).collect();
    for i in 0..8 {
        assert!(
            (retrieved[i] - estimate_norm[i]).abs() < 0.1,
            "dim {} retrieved={} expected_norm={}",
            i,
            retrieved[i],
            estimate_norm[i]
        );
    }
}
