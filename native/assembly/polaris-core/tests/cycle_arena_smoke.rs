//! Sprint #21 — TIER 1.C: CycleArena smoke test.
//!
//! Exercises `polaris_core::cycle_arena::CycleArena`:
//!   1. Construct → alloc → drop → reset → re-alloc roundtrip.
//!   2. Multiple element types in the same arena.
//!   3. Peak-bytes tracking.
//!   4. Reset preserves capacity (no `mmap` thrash across cycles).
//!
//! Behind `cycle_arena` feature. Without the feature, the file compiles
//! to a single trivial test so `cargo test` без features stays green.

#![cfg_attr(not(feature = "cycle_arena"), allow(dead_code))]

#[cfg(feature = "cycle_arena")]
use polaris_core::cycle_arena::CycleArena;

#[cfg(feature = "cycle_arena")]
#[test]
fn arena_construct_alloc_reset() {
    let mut arena = CycleArena::new(4096);
    {
        let mut v: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(256);
        for i in 0..256 {
            v.push(i as f32 * 0.25);
        }
        assert_eq!(v.len(), 256);
        assert_eq!(v[100], 25.0);
    } // v drops here (bumpalo Vec just rewinds — arena keeps the chunk).

    let bytes_used = arena.allocated_bytes();
    assert!(
        bytes_used >= 256 * std::mem::size_of::<f32>(),
        "arena should have at least 256 f32 worth of chunks; got {} bytes",
        bytes_used
    );

    arena.reset();
    // After reset, the bump cursor is at 0 again. The arena's chunks are
    // retained — subsequent allocations should NOT trigger new mmap.
    let cap_after_reset = arena.allocated_bytes();
    // bumpalo's `allocated_bytes` reports chunk-cumulative size; it does
    // NOT shrink on reset. This is exactly the property we want — the next
    // cycle reuses the chunks.
    assert!(
        cap_after_reset >= bytes_used,
        "reset preserves chunk capacity; got {} (was {})",
        cap_after_reset,
        bytes_used
    );
}

#[cfg(feature = "cycle_arena")]
#[test]
fn arena_multi_cycle_reuse() {
    // Production pattern: construct ONCE, reset between cycles.
    let mut arena = CycleArena::new(16 * 1024);
    for cycle in 0..200 {
        let mut a: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(512);
        let mut b: bumpalo::collections::Vec<'_, u32> = arena.alloc_vec(256);

        a.extend((0..512).map(|i| (cycle * 1000 + i) as f32 * 0.001));
        b.extend(0..256);

        assert_eq!(a.len(), 512);
        assert_eq!(b.len(), 256);
        // First element confirms cycle's stamp:
        assert!((a[0] - (cycle as f32)).abs() < 1e-3);

        drop(a);
        drop(b);
        arena.reset();
    }
    // High-water mark should reflect the largest single-cycle footprint.
    assert!(arena.peak_bytes() > 0);
}

#[cfg(feature = "cycle_arena")]
#[test]
fn arena_heterogeneous_types() {
    let arena = CycleArena::new(4096);

    let v_f32: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(128);
    let v_u32: bumpalo::collections::Vec<'_, u32> = arena.alloc_vec(64);
    let v_usz: bumpalo::collections::Vec<'_, usize> = arena.alloc_vec(32);

    assert_eq!(v_f32.capacity(), 128);
    assert_eq!(v_u32.capacity(), 64);
    assert_eq!(v_usz.capacity(), 32);
}

#[cfg(feature = "cycle_arena")]
#[test]
fn arena_peak_bytes_tracking() {
    let mut arena = CycleArena::new(1024);
    {
        let _v: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(512);
    }
    let peak1 = arena.peak_bytes();
    assert!(peak1 >= 512 * std::mem::size_of::<f32>());

    arena.reset();
    assert_eq!(
        arena.peak_bytes(),
        peak1,
        "peak should persist across reset (it's a per-arena lifetime stat)"
    );

    arena.reset_peak();
    assert_eq!(arena.peak_bytes(), 0);
}

#[cfg(feature = "cycle_arena")]
#[test]
fn arena_default_is_functional() {
    let arena = CycleArena::default();
    let v: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(128);
    assert_eq!(v.capacity(), 128);
}

#[cfg(feature = "cycle_arena")]
#[test]
fn arena_large_allocation_substrate_d_model() {
    // Substrate's d_model=4506 hot-path tensor.
    let arena = CycleArena::new(64 * 1024);
    let mut h: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(4506);
    h.extend((0..4506).map(|i| (i as f32).sqrt()));
    assert_eq!(h.len(), 4506);
    assert!((h[100] - 10.0).abs() < 0.01);
    assert!((h[4505] - (4505f32).sqrt()).abs() < 0.001);
}

#[cfg(not(feature = "cycle_arena"))]
#[test]
fn cycle_arena_smoke_disabled() {
    // Without the feature, the module is not compiled.  Trivial assertion
    // keeps the test target valid for `cargo test` без features.
    assert_eq!(2 + 2, 4);
}
