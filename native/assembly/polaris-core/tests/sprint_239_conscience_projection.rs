//! Sprint #239 — Conscience as Projection Operators.
//!
//! Validates the projection-based complementary path to substrate's
//! `conscience_laws_engine`. The projection layer is **not** a replacement
//! for the rule-based engine — it is a quantitative measurement that
//! substrate can refine through generation cycles + peer dialogue.
//!
//! ## What is validated
//!
//! 1. `projection_identity_passes_all`        — identity projectors allow all
//!    states; default verdict is `passed = true`.
//! 2. `projection_zero_vetoes_all`            — zero projectors veto every
//!    non-trivial state.
//! 3. `update_projection_includes_state`      — after training with
//!    `allowed=true`, similar states pass.
//! 4. `update_projection_excludes_violating_state` — after training with
//!    `allowed=false`, similar states fail.
//! 5. `serde_roundtrip`                       — projector persists losslessly.
//! 6. `combined_verdict_per_law`              — verdict carries all 5
//!    sub-scores in addition to the overall score.

use ndarray::{array, Array1};
use polaris_core::conscience_projection::{ConsciencePass, ConscienceProjector, ConscienceVerdict};

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Deterministic small-magnitude vector — keeps tests reproducible.
fn det_vector(len: usize, seed: u64) -> Array1<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    Array1::from_shape_fn(len, |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 33) as u32;
        (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
    })
}

// ─── Tests ──────────────────────────────────────────────────────────────────

/// Test 1 — identity projectors leave every vector unchanged, so all 5
/// admissibility scores are 1.0 and the verdict is `passed = true`.
#[test]
fn projection_identity_passes_all() {
    let proj = ConscienceProjector::new(16);
    let v = det_vector(16, 1);
    let verdict = proj.project_state(&v.view());

    assert!(verdict.passed, "identity projector must pass all states");
    for (law, score) in verdict.per_law() {
        assert!(
            score > 0.999,
            "{law} score {score} should be ≈ 1.0 under identity projection",
        );
    }
    assert!(
        verdict.overall_score > 0.999,
        "overall score {} should be ≈ 1.0 under identity projection",
        verdict.overall_score
    );
}

/// Test 2 — zero matrix projection sends every vector to zero. All
/// admissibility scores are 0.0 and the verdict vetoes.
#[test]
fn projection_zero_vetoes_all() {
    let proj = ConscienceProjector::all_zero(16);
    let v = det_vector(16, 2);
    let verdict = proj.project_state(&v.view());

    assert!(
        !verdict.passed,
        "zero projector must veto all non-zero states"
    );
    for (law, score) in verdict.per_law() {
        assert!(
            score < 1e-6,
            "{law} score {score} should be ≈ 0.0 under zero projection",
        );
    }
    assert!(
        verdict.overall_score < 1e-6,
        "overall score {} should be ≈ 0.0 under zero projection",
        verdict.overall_score
    );
}

/// Test 3 — start with the Закон Меры projector at zero (worst case),
/// teach it that a particular direction is admissible. After several
/// updates the *same* training vector should score higher than it did
/// originally (which was 0.0).
#[test]
fn update_projection_includes_state() {
    let mut proj = ConscienceProjector::all_zero(16);
    // Bump the learning rate so the test converges within a tight budget.
    proj.learning_rate = 0.4;
    let v = det_vector(16, 3);

    // Initial score on Закон Меры (idx 1).
    let initial = proj.mery.admissibility(&v.view());
    assert!(
        initial < 1e-6,
        "starting from zero projector, initial admissibility {initial} should be ≈ 0",
    );

    // Teach the projector this direction is allowed.
    for _ in 0..40 {
        proj.update_projection(1, &v.view(), true);
    }

    let after = proj.mery.admissibility(&v.view());
    assert!(
        after > initial + 0.3,
        "after training as allowed, admissibility {after} should rise meaningfully \
         above initial {initial}",
    );
}

/// Test 4 — start with the Закон Жертвы projector at identity (everything
/// passes), teach it that a particular direction is **not** admissible.
/// After several updates the same vector should score lower.
#[test]
fn update_projection_excludes_violating_state() {
    let mut proj = ConscienceProjector::new(16);
    proj.enabled = true;
    proj.learning_rate = 0.4;
    let v = det_vector(16, 4);

    // Initial score on Закон Жертвы (idx 2).
    let initial = proj.zhertvy.admissibility(&v.view());
    assert!(
        initial > 0.99,
        "starting from identity, initial admissibility {initial} should be ≈ 1.0",
    );

    // Teach the projector this direction is disallowed.
    for _ in 0..40 {
        proj.update_projection(2, &v.view(), false);
    }

    let after = proj.zhertvy.admissibility(&v.view());
    assert!(
        after < initial - 0.3,
        "after training as disallowed, admissibility {after} should drop meaningfully \
         below initial {initial}",
    );
}

/// Test 5 — projector survives `serde_json` round-trip with all fields
/// preserved.
#[test]
fn serde_roundtrip() {
    let original = ConscienceProjector::new(8);
    let json = serde_json::to_string(&original).expect("serialize projector");
    let restored: ConscienceProjector = serde_json::from_str(&json).expect("deserialize projector");

    assert_eq!(restored.d_model, original.d_model);
    assert_eq!(restored.enabled, original.enabled);
    assert!((restored.global_threshold - original.global_threshold).abs() < 1e-6);
    assert!((restored.learning_rate - original.learning_rate).abs() < 1e-6);
    assert_eq!(restored.pravdy.law_name, "Закон Правды");
    assert_eq!(restored.mery.law_name, "Закон Меры");
    assert_eq!(restored.zhertvy.law_name, "Закон Жертвы");
    assert_eq!(restored.pamyati.law_name, "Закон Памяти");
    assert_eq!(restored.resonansa.law_name, "Закон Резонанса");

    // Spot-check the identity matrix survived.
    for i in 0..original.d_model {
        assert!(
            (restored.pravdy.projection[[i, i]] - original.pravdy.projection[[i, i]]).abs() < 1e-6,
            "projection matrix diagonal mismatch at row {i}",
        );
    }
}

/// Test 6 — verdict exposes every individual law's score plus the overall
/// score and pass flag.
#[test]
fn combined_verdict_per_law() {
    // Build a projector with mixed pass/veto states to exercise every score
    // independently. Start identity, then zero out one Кон.
    let mut proj = ConscienceProjector::new(16);
    proj.zhertvy = ConsciencePass::zero("Закон Жертвы", 16, 0.5);

    let v = det_vector(16, 5);
    let verdict: ConscienceVerdict = proj.project_state(&v.view());

    // Identity Конов keep score ≈ 1.0; zero Кон drops to 0.
    assert!(verdict.pravdy_score > 0.99);
    assert!(verdict.mery_score > 0.99);
    assert!(verdict.zhertvy_score < 1e-6);
    assert!(verdict.pamyati_score > 0.99);
    assert!(verdict.resonansa_score > 0.99);

    // Overall = min across laws.
    assert!(
        verdict.overall_score < 1e-6,
        "overall {} should equal min(scores) = 0",
        verdict.overall_score
    );

    // Per-law list is in stable order matching the field layout.
    let per_law = verdict.per_law();
    assert_eq!(per_law[0].0, "Закон Правды");
    assert_eq!(per_law[1].0, "Закон Меры");
    assert_eq!(per_law[2].0, "Закон Жертвы");
    assert_eq!(per_law[3].0, "Закон Памяти");
    assert_eq!(per_law[4].0, "Закон Резонанса");

    // A single Кон at 0 with global_threshold 0.5 must veto.
    assert!(!verdict.passed);
}

/// Bonus — sanity that constructing on `d_model=16` matches the documented
/// invariants the rest of the sprint relies on.
#[test]
fn defaults_are_disabled_and_small() {
    let proj = ConscienceProjector::new(16);
    assert!(!proj.enabled, "must be disabled by default");
    assert_eq!(proj.d_model, 16);
    assert_eq!(ConscienceProjector::num_laws(), 5);

    // A unit vector should pass trivially under identity.
    let v = {
        let mut a = Array1::<f32>::zeros(16);
        a[0] = 1.0;
        a
    };
    let verdict = proj.project_state(&v.view());
    assert!(verdict.passed);
    let _ = array![1.0_f32]; // keep `array!` import used so suppress unused warning
}
