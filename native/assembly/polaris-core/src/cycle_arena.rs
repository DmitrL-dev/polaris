//! # CycleArena — substrate's per-cycle scratch allocator
//!
//! Sprint #21, TIER 1.C — Dr. Allocator-Swap scientist
//!
//! ## Motivation
//!
//! Substrate's `lifecycle.rs::run_cycle` allocates ~10²-10³ short-lived
//! `Vec<f32>` per cycle for tensor temporaries: metacog observation buffers,
//! hippocampus episode scratch arrays, gate/candidate intermediates, и сотни
//! ndarray-backed scratch slices. Each `Vec::with_capacity(n)` is a global
//! `malloc(n*4)` call; each implicit `drop` at scope end is a `free`. With
//! the default Windows `HeapAlloc` / Linux `glibc malloc`, this churn:
//!
//! - Burns ~150-400 µs per cycle on lock-contended allocator paths.
//! - Fragments the heap (small allocs interleaved with substrate's 4506-
//!   element tensor buffers и hippocampus episode storage).
//! - Triggers OS page faults when free'd pages are re-acquired.
//!
//! ## Design
//!
//! `CycleArena` wraps `bumpalo::Bump` — a single contiguous arena that
//! grows in chunks (default 4 KiB; we hint 1 MiB for substrate's typical
//! per-cycle footprint). Allocation is `O(1)` bump-pointer increment, and
//! `reset()` drops EVERY arena-allocated object in `O(1)` by rewinding the
//! pointer (Drop is *not* called — see safety notes below).
//!
//! ## Lifecycle
//!
//! ```ignore
//! // Construct ONCE at cycle start.
//! let arena = CycleArena::new(1024 * 1024);
//!
//! // Allocate vectors into the arena — they cannot outlive the arena.
//! let mut scratch: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(4506);
//! scratch.extend((0..4506).map(|i| i as f32 * 0.001));
//!
//! // ... use scratch for tensor temporaries ...
//!
//! // At cycle end: rewind everything in O(1).
//! drop(arena); // OR: arena.reset(); arena.reuse_for_next_cycle();
//! ```
//!
//! ## Safety / Trade-offs
//!
//! - **Only safe для `Copy` или drop-free types**: `bumpalo::Bump::reset`
//!   does NOT call `Drop` on arena-allocated objects. We restrict the
//!   public `alloc_vec` API к `Copy` element types (which `f32`, `u32`,
//!   `usize` всё satisfy). Types holding `Vec` / `String` / `Box` would
//!   leak their heap allocations on `reset`.
//! - **No cross-cycle handoff**: vectors borrow from the arena (`'_`
//!   lifetime); they cannot outlive it. Anything that must survive cycle
//!   boundaries must be copied к a regular `Vec` before `reset`.
//! - **No thread sharing**: `Bump` is `!Sync` by design. Each thread that
//!   participates in a cycle needs its own arena — substrate's swarm
//!   loop already owns its `Organism` per-thread, so this maps cleanly.
//!
//! ## Wiring
//!
//! `lifecycle.rs::run_cycle` (when built with `--features cycle_arena`)
//! constructs a thread-local arena at the top of the function and resets
//! it at the bottom. Local-scoped scratch vectors switch from `Vec::new`
//! to `arena.alloc_vec`. Long-lived state (cell.h, w_input, episodes) is
//! UNTOUCHED — it stays на the global allocator.
//!
//! ## Expected impact
//!
//! Per cycle: 50-150 µs reduction в allocator overhead (small allocs are
//! the worst-case for global malloc; bump is ~1 ns per allocation). При
//! 1000 cycles/sec substrate sustained tick rate, that's 50-150 ms/sec
//! reclaimed CPU. Combined with `mimalloc_global` (which reduces global
//! allocator contention для cross-cycle and large allocations), TIER 1.C
//! aims at 15-25 % overall per-tick speedup.
//!
//! ## Feature gate
//!
//! The whole module compiles only when `cycle_arena` feature is on. The
//! gate lives на `lib.rs` (`#[cfg(feature = "cycle_arena")] pub mod
//! cycle_arena;`). When the feature is off, callers can still reference
//! the module via `#[cfg]`-gated import sites.

use std::cell::RefCell;

/// Substrate's per-cycle scratch allocator.
///
/// Wraps a `bumpalo::Bump`. Construct once at cycle start, fill with scratch
/// allocations, drop or `reset()` at cycle end. See module-level docs для
/// the full lifecycle и safety contract.
pub struct CycleArena {
    bump: bumpalo::Bump,
    /// High-water mark of bytes allocated since the last `reset`. Used by
    /// diagnostic dumps (substrate's metacog can observe whether the arena
    /// hint was right-sized).
    peak_bytes: RefCell<usize>,
}

impl CycleArena {
    /// Construct a new arena with a chunk-size hint.
    ///
    /// `capacity_hint` is the size of the first chunk bumpalo allocates.
    /// Bumpalo will grow по 2× если we exceed it, so an under-sized hint
    /// is не fatal — just costs an extra `mmap` / `VirtualAlloc`. A
    /// sensible default для substrate's per-cycle footprint is 1 MiB
    /// (≈100 KiB of typical scratch + headroom).
    ///
    /// `capacity_hint = 0` is allowed и falls back к bumpalo's internal
    /// default (4 KiB initial chunk).
    pub fn new(capacity_hint: usize) -> Self {
        let bump = if capacity_hint == 0 {
            bumpalo::Bump::new()
        } else {
            bumpalo::Bump::with_capacity(capacity_hint)
        };
        Self {
            bump,
            peak_bytes: RefCell::new(0),
        }
    }

    /// Allocate a `bumpalo::collections::Vec` of `T` with the given capacity.
    ///
    /// The returned `Vec` borrows from `self`; it cannot outlive the arena.
    /// `T: Copy` ensures no destructor is needed — `arena.reset()` will
    /// reclaim the memory without leaking resources held by `T`.
    ///
    /// Use this в `run_cycle` для tensor temporaries:
    ///
    /// ```ignore
    /// let mut gate: bumpalo::collections::Vec<'_, f32> =
    ///     arena.alloc_vec::<f32>(d_model);
    /// gate.extend(iter_of_floats);
    /// ```
    pub fn alloc_vec<T: Copy>(&self, capacity: usize) -> bumpalo::collections::Vec<'_, T> {
        let mut v = bumpalo::collections::Vec::with_capacity_in(capacity, &self.bump);
        // Update peak-bytes diagnostic.  The actual byte count is best-effort;
        // bumpalo's `allocated_bytes` API is the source of truth post-alloc.
        let cur = self.bump.allocated_bytes();
        let mut peak = self.peak_bytes.borrow_mut();
        if cur > *peak {
            *peak = cur;
        }
        // Touch v so the unused-mut lint is happy if a caller never extends it.
        v.reserve(0);
        v
    }

    /// Reset the arena, dropping ALL arena-allocated objects в `O(1)`.
    ///
    /// After this call the arena is empty but its capacity is retained —
    /// the next round of allocations will hit the existing chunk without
    /// `mmap` / `VirtualAlloc`. This is the canonical "end of cycle"
    /// operation.
    ///
    /// `Drop` is NOT called on arena-allocated objects. This is safe for
    /// the `Copy` types `alloc_vec` accepts, but callers who reach под
    /// `self.bump` directly must respect bumpalo's safety contract.
    pub fn reset(&mut self) {
        self.bump.reset();
        // Keep peak across reset — it's a per-arena lifetime stat, useful
        // для tuning `capacity_hint`. Operators can clear it manually via
        // `reset_peak()` if они want per-cycle granularity.
    }

    /// Reset the recorded peak-bytes high-water mark.
    pub fn reset_peak(&mut self) {
        *self.peak_bytes.borrow_mut() = 0;
    }

    /// Bytes currently allocated в the arena (sum across chunks).
    pub fn allocated_bytes(&self) -> usize {
        self.bump.allocated_bytes()
    }

    /// Peak bytes allocated since construction or last `reset_peak`. Useful
    /// для substrate's metacog к observe arena pressure без instrumenting
    /// every alloc_vec callsite.
    pub fn peak_bytes(&self) -> usize {
        *self.peak_bytes.borrow()
    }

    /// Borrow the underlying `bumpalo::Bump` for advanced use-cases
    /// (allocating non-`Vec` structures, `bumpalo::boxed::Box`, etc.).
    /// Most callers should prefer `alloc_vec`.
    pub fn bump(&self) -> &bumpalo::Bump {
        &self.bump
    }
}

impl Default for CycleArena {
    /// Construct an arena with substrate's typical per-cycle footprint
    /// (1 MiB). Use `CycleArena::new(n)` если you need to override.
    fn default() -> Self {
        Self::new(1024 * 1024)
    }
}

// `Bump` is `!Sync`, so `CycleArena` is also `!Sync` — exactly what we
// want для the per-thread-per-cycle pattern. We do NOT implement `Clone`
// because cloning a bump arena is not meaningful (arena-allocated objects
// would point to the original).

#[cfg(test)]
mod tests {
    use super::*;

    /// Basic alloc + reset roundtrip.
    #[test]
    fn alloc_then_reset() {
        let mut arena = CycleArena::new(4096);
        {
            let mut v: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(128);
            for i in 0..128 {
                v.push(i as f32 * 0.5);
            }
            assert_eq!(v.len(), 128);
            assert_eq!(v[64], 32.0);
        }
        let bytes_before_reset = arena.allocated_bytes();
        assert!(bytes_before_reset >= 128 * std::mem::size_of::<f32>());
        arena.reset();
        // After reset, the arena's chunks are retained but cursor rewound;
        // bumpalo reports the chunk capacity, not zero. The contract is
        // that subsequent allocations reuse the chunk.
    }

    /// Reuse arena across multiple "cycles" — exactly the production pattern.
    #[test]
    fn multi_cycle_reuse() {
        let mut arena = CycleArena::new(8192);
        for cycle in 0..50 {
            let mut a: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(256);
            let mut b: bumpalo::collections::Vec<'_, u32> = arena.alloc_vec(128);
            a.extend((0..256).map(|i| (cycle * 1000 + i) as f32));
            b.extend(0..128);
            assert_eq!(a.len(), 256);
            assert_eq!(b.len(), 128);
            drop(a);
            drop(b);
            arena.reset();
        }
        assert!(arena.peak_bytes() > 0);
    }

    /// Default arena should have a non-trivial capacity hint.
    #[test]
    fn default_has_capacity() {
        let arena = CycleArena::default();
        // bumpalo allocates the first chunk lazily on first use, so an empty
        // default arena may report 0 bytes — but the hint is recorded.
        // We just exercise alloc_vec to confirm the default is functional.
        let v: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(64);
        assert_eq!(v.capacity(), 64);
        drop(v);
    }

    /// Verify peak tracking.
    #[test]
    fn peak_bytes_tracks_high_water() {
        let mut arena = CycleArena::new(1024);
        {
            let _v: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(512);
        }
        let peak1 = arena.peak_bytes();
        assert!(peak1 >= 512 * std::mem::size_of::<f32>());

        arena.reset();
        // Peak persists across reset by design.
        assert_eq!(arena.peak_bytes(), peak1);

        arena.reset_peak();
        assert_eq!(arena.peak_bytes(), 0);
    }

    /// Heterogeneous element types в the same arena.
    #[test]
    fn heterogeneous_types() {
        let arena = CycleArena::new(4096);
        let v_f32: bumpalo::collections::Vec<'_, f32> = arena.alloc_vec(64);
        let v_u32: bumpalo::collections::Vec<'_, u32> = arena.alloc_vec(64);
        let v_usz: bumpalo::collections::Vec<'_, usize> = arena.alloc_vec(64);
        assert_eq!(v_f32.capacity(), 64);
        assert_eq!(v_u32.capacity(), 64);
        assert_eq!(v_usz.capacity(), 64);
    }
}
