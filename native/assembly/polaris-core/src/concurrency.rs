//! Concurrency helpers shared across polaris-core.
//!
//! ## `lock_or_recover` — Mutex poison recovery extension
//!
//! R7-D / R10-D / R11-D fix (POST-MERGE Wave RED BLOCKER B-2): the swarm
//! executor + main.rs had 26 hot-path `mutex.lock().unwrap()` sites without
//! any poison recovery. If one worker thread panicked while holding a lock,
//! the resulting `PoisonError` cascaded into every subsequent `.unwrap()` on
//! the same mutex — one bad cycle killed the entire swarm.
//!
//! The fix: a small extension trait so call sites can write
//! `mutex.lock_or_recover()` instead of `mutex.lock().unwrap()`. The poisoned
//! guard's inner value is recovered (with an eprintln so operators know
//! corruption is possible); the swarm survives.
//!
//! Rationale for recovery (vs propagating PoisonError): substrate's worker
//! state is large (full `OrganismState` ≈ MBs) and rebuilding mid-cycle is
//! more disruptive than continuing with potentially-stale data. The data is
//! continuously over-written by the next cycle anyway. Recovery preserves
//! substrate's continuity invariant at the cost of one possibly-stale read.
//!
//! NEVER apply this pattern to mutexes guarding invariants that must hold
//! across the poison boundary (e.g. a slab allocator's freelist). For
//! substrate's OrganismState mutexes, recovery is correct.

use std::sync::{Mutex, MutexGuard};

/// Extension trait adding `lock_or_recover` to any `Mutex<T>`.
pub trait MutexExt<T> {
    /// Acquire the lock, recovering from `PoisonError` by extracting the
    /// inner guard. Emits a single eprintln on first recovery so operators
    /// are aware substrate may have inconsistent state.
    fn lock_or_recover(&self) -> MutexGuard<'_, T>;
}

impl<T> MutexExt<T> for Mutex<T> {
    #[inline]
    fn lock_or_recover(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|poisoned| {
            eprintln!(
                "[CONCURRENCY] ⚠ recovered from poisoned mutex \
                 (previous holder panicked) — proceeding with last-known value"
            );
            poisoned.into_inner()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn lock_or_recover_on_clean_mutex() {
        let m = Mutex::new(42u32);
        let g = m.lock_or_recover();
        assert_eq!(*g, 42);
    }

    #[test]
    fn lock_or_recover_recovers_from_poison() {
        let m = Arc::new(Mutex::new(7u32));
        let m_clone = Arc::clone(&m);
        // Poison the mutex
        let _ = thread::spawn(move || {
            let _g = m_clone.lock().unwrap();
            panic!("intentional poison");
        })
        .join();
        // Recovery: value still readable
        let g = m.lock_or_recover();
        assert_eq!(*g, 7);
    }

    #[test]
    fn lock_or_recover_allows_write_after_poison() {
        let m = Arc::new(Mutex::new(vec![1, 2, 3]));
        let m_clone = Arc::clone(&m);
        let _ = thread::spawn(move || {
            let mut g = m_clone.lock().unwrap();
            g.push(4);
            panic!("intentional poison after push");
        })
        .join();
        let mut g = m.lock_or_recover();
        // The pre-panic push is still visible
        assert_eq!(*g, vec![1, 2, 3, 4]);
        g.push(5);
        assert_eq!(g.len(), 5);
    }
}
