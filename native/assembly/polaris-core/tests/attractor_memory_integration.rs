//! Sprint #159 — integration smoke test for attractor_memory.
//!
//! The lib-internal `#[cfg(test)] mod tests` block cannot currently be
//! exercised via `cargo test --lib` because unrelated pre-existing test
//! files in the crate (substrate_health_monitor, transport_mimicry) fail
//! to compile against the current `PolarRecurrentCell::new` signature.
//! This integration test exercises the public surface of
//! `attractor_memory` so the Sprint #159 contract is verifiable end-to-end.

use polaris_core::attractor_memory::{cosine_sim, AttractorMemory, PresentationResult};

#[test]
fn seed_distort_evict_cycle() {
    // max_attractors=2 so we can force eviction quickly.
    let mut m = AttractorMemory::new(2, 0.75, 0.05, 0.02, 0.01);

    // 1) Empty memory → seed.
    let r1 = m.present(100, "Eureka:topology", &[1.0, 0.0, 0.0, 0.0], 0.4);
    match r1 {
        PresentationResult::SeededNew { attractor_id } => assert_eq!(attractor_id, 0),
        other => panic!("expected SeededNew on first call, got {:?}", other),
    }
    assert_eq!(m.attractors.len(), 1);

    // 2) Similar input → distortion.
    let r2 = m.present(150, "Eureka:topology", &[0.97, 0.03, 0.0, 0.0], 0.5);
    match r2 {
        PresentationResult::MatchedAndDistorted {
            attractor_id,
            similarity,
        } => {
            assert_eq!(attractor_id, 0);
            assert!(similarity > 0.95);
        }
        other => panic!("expected MatchedAndDistorted, got {:?}", other),
    }
    assert_eq!(m.attractors.len(), 1);
    assert_eq!(m.total_distortions, 1);

    // 3) Distant input → second seed.
    let r3 = m.present(200, "Novelty:gpu_pattern", &[0.0, 1.0, 0.0, 0.0], 0.1);
    match r3 {
        PresentationResult::SeededNew { attractor_id } => assert_eq!(attractor_id, 1),
        other => panic!("expected second SeededNew, got {:?}", other),
    }
    assert_eq!(m.attractors.len(), 2);

    // 4) Memory full + non-noise distant input → evict weakest, seed new.
    // Make second attractor very weak so it is evicted, not the first.
    m.attractors[1].strength = 0.10;
    // Force the new presentation through eviction by tightening match threshold.
    m.similarity_threshold = 0.999;
    // Drop noise_floor so an orthogonal probe still triggers eviction rather
    // than being dismissed as noise (default noise_floor=0.30).
    m.noise_floor = 0.0;
    let r4 = m.present(300, "OldConcept", &[0.0, 0.0, 1.0, 0.0], 0.0);
    match r4 {
        PresentationResult::SeededNew { .. } => {}
        other => panic!("expected SeededNew after eviction, got {:?}", other),
    }
    assert_eq!(m.attractors.len(), 2);
    assert_eq!(m.total_evictions, 1);
}

#[test]
fn decay_unused_thins_field() {
    let mut m = AttractorMemory::new(8, 0.75, 0.05, 0.02, 0.01);
    let _ = m.present(0, "alpha", &[1.0, 0.0, 0.0, 0.0], 0.1);
    let _ = m.present(0, "beta", &[0.0, 1.0, 0.0, 0.0], 0.1);
    // Manually starve both attractors so decay removes them.
    m.attractors[0].strength = 0.04;
    m.attractors[1].strength = 0.04;
    m.decay_unused(2_000);
    // Both should fall below 0.05 and be evicted.
    assert_eq!(m.attractors.len(), 0);
    assert!(m.total_evictions >= 2);
}

#[test]
fn manifest_summarises_state() {
    let mut m = AttractorMemory::new(8, 0.75, 0.05, 0.02, 0.01);
    for i in 0..3 {
        let mut v = [0.0f32; 4];
        v[i] = 1.0;
        let _ = m.present(100 + i, &format!("c{}", i), &v, 0.1);
    }
    let man = m.manifest();
    assert_eq!(man.total_attractors, 3);
    assert_eq!(man.total_new_attractors, 3);
    assert!(man.mean_strength > 0.0);
    assert!(man.max_strength >= man.mean_strength);
}

#[test]
fn cosine_sim_is_safe_against_nan_and_zero_norm() {
    assert_eq!(cosine_sim(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    assert_eq!(cosine_sim(&[f32::NAN, 0.0], &[1.0, 1.0]), 0.0);
    let s = cosine_sim(&[1.0, 0.0], &[1.0, 0.0]);
    assert!((s - 1.0).abs() < 1e-6);
}

#[test]
fn serde_round_trip_via_json() {
    let mut m = AttractorMemory::new(4, 0.75, 0.05, 0.02, 0.01);
    let _ = m.present(10, "a", &[1.0, 0.0, 0.0, 0.0], 0.1);
    let _ = m.present(20, "b", &[0.0, 1.0, 0.0, 0.0], 0.1);
    let s = serde_json::to_string(&m).expect("serialise");
    let m2: AttractorMemory = serde_json::from_str(&s).expect("deserialise");
    assert_eq!(m.attractors.len(), m2.attractors.len());
    assert_eq!(m.next_id, m2.next_id);
}
