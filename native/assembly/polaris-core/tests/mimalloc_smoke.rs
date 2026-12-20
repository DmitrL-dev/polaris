//! Sprint #21 — TIER 1.C: mimalloc global allocator smoke test.
//!
//! When the `mimalloc_global` feature is enabled, `main.rs` installs
//! mimalloc as the process-wide allocator. This test verifies that:
//!
//! 1. Small allocations roundtrip correctly (the hot-path case — substrate
//!    allocates ~10²-10³ small Vec<f32> per cycle).
//! 2. Large allocations roundtrip correctly (substrate's 4506-element f32
//!    forward-pass buffer is the typical "large" alloc).
//! 3. Allocation + free + re-allocation does not corrupt data.
//!
//! Bin crates' `#[global_allocator]` does not propagate to test binaries,
//! so this test directly references `mimalloc::MiMalloc` and uses it via
//! a local `#[global_allocator]` declaration when the feature is on.
//! Without the feature, the test compiles to a single trivial assertion
//! so `cargo test` без features remains green.

#![cfg_attr(not(feature = "mimalloc_global"), allow(dead_code))]

#[cfg(feature = "mimalloc_global")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "mimalloc_global")]
#[test]
fn mimalloc_small_alloc_roundtrip() {
    // Small alloc: typical metacog observation vector size.
    let v: Vec<f32> = (0..128).map(|i| i as f32 * 0.5).collect();
    assert_eq!(v.len(), 128);
    assert_eq!(v[0], 0.0);
    assert_eq!(v[127], 63.5);
    // Drop runs the deallocator; mimalloc's free() must accept the ptr.
}

#[cfg(feature = "mimalloc_global")]
#[test]
fn mimalloc_large_alloc_roundtrip() {
    // Large alloc: substrate's d_model=4506 hidden state buffer.
    let mut v: Vec<f32> = vec![0.0; 4506];
    for i in 0..4506 {
        v[i] = (i as f32).sqrt();
    }
    assert_eq!(v.len(), 4506);
    assert!((v[100] - 10.0).abs() < 0.01);
    assert!((v[4500] - (4500f32).sqrt()).abs() < 0.001);
}

#[cfg(feature = "mimalloc_global")]
#[test]
fn mimalloc_alloc_free_realloc_cycle() {
    // Simulate substrate's cycle pattern: alloc, free, alloc again.
    for cycle in 0..100 {
        let v: Vec<f32> = (0..256).map(|i| (cycle * 256 + i) as f32).collect();
        assert_eq!(v.len(), 256);
        // First and last elements bracket the cycle's data range.
        assert_eq!(v[0], (cycle * 256) as f32);
        assert_eq!(v[255], (cycle * 256 + 255) as f32);
        // Implicit drop returns memory to mimalloc.
    }
}

#[cfg(feature = "mimalloc_global")]
#[test]
fn mimalloc_mixed_size_workload() {
    // Substrate's real workload mixes small (observations) and large
    // (tensor temporaries) allocations.  mimalloc's size-class buckets
    // should handle both без fragmentation.
    let small: Vec<Vec<f32>> = (0..50).map(|i| vec![i as f32; 16]).collect();
    let medium: Vec<Vec<f32>> = (0..20).map(|i| vec![i as f32; 256]).collect();
    let large: Vec<Vec<f32>> = (0..5).map(|i| vec![i as f32; 4506]).collect();

    assert_eq!(small.len(), 50);
    assert_eq!(small[10].len(), 16);
    assert_eq!(medium.len(), 20);
    assert_eq!(medium[5].len(), 256);
    assert_eq!(large.len(), 5);
    assert_eq!(large[2].len(), 4506);

    // All three groups drop при function exit; mimalloc reclaims everything.
}

#[cfg(not(feature = "mimalloc_global"))]
#[test]
fn mimalloc_smoke_disabled() {
    // Without the feature, the test crate uses the system allocator.
    // Just exercise basic allocation так suite не комплектуется empty.
    let v: Vec<f32> = (0..32).map(|i| i as f32).collect();
    assert_eq!(v.len(), 32);
}
