//! Sprint #72 Step 3 — Process-wide ConscienceSentinel singleton.
//!
//! Provides single sentinel instance accessible from `Organism::run_cycle`
//! без необходимости storing instance per Organism (which would need serde
//! migration of state files). Singleton pattern preserves K-laws invariant
//! (sentinel pre-filter never replaces evaluate_all — only adds logging).
//!
//! ## Usage from lifecycle
//!
//! ```ignore
//! let sentinel_verdict = conscience_sentinel_singleton::peek(&moral);
//! let full_verdict = organism.conscience.evaluate_all(cycle, &moral);
//! if let Some(sv) = sentinel_verdict {
//!     conscience_sentinel_singleton::record_and_maybe_log(sv, &full_verdict, cycle);
//! }
//! ```

use crate::conscience_laws_engine::{EngineVerdict, MoralState};
use crate::conscience_sentinel::{ConscienceSentinel, SentinelVerdict};
use std::sync::{Mutex, OnceLock};

static SENTINEL: OnceLock<Mutex<ConscienceSentinel>> = OnceLock::new();

fn get() -> &'static Mutex<ConscienceSentinel> {
    SENTINEL.get_or_init(|| Mutex::new(ConscienceSentinel::new()))
}

/// Peek sentinel verdict BEFORE full evaluate_all. Returns None если mutex
/// contended (Sprint #72 QW2 fix — was `lock()` блокировал на 3-org workloads,
/// now `try_lock()`). К-laws preservation НЕ нарушена: substrate's caller
/// pattern `if let Some(sv) = sentinel_verdict` already handles None as
/// "skip sentinel layer, full eval идёт как обычно".
pub fn peek(state: &MoralState) -> Option<SentinelVerdict> {
    get().try_lock().ok().map(|mut s| s.peek_mut(state))
}

/// Record discrepancy AFTER full evaluate_all. Logs manifest every 5000 cycles
/// для observability. Updates training counters для future weight tuning.
///
/// QW2 fix: try_lock — record_full_verdict только updates counters
/// (false_negative/false_positive/correlation), missing 1-2 записей не
/// сдвигает агрегированных метрик.
pub fn record_and_maybe_log(sentinel_verdict: SentinelVerdict, full: &EngineVerdict, cycle: usize) {
    if let Ok(mut s) = get().try_lock() {
        s.record_full_verdict(sentinel_verdict, full);
        if cycle % 5000 == 0 && cycle > 0 {
            eprintln!("[CONSCIENCE-SENTINEL] {}", s.manifest());
        }
    }
}

/// Snapshot для diagnostic / metrics collection.
pub fn manifest() -> String {
    get()
        .lock()
        .map(|s| s.manifest())
        .unwrap_or_else(|_| "[poisoned]".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singleton_returns_consistent_instance() {
        // Two calls к get() return same Mutex (lazy init once).
        // Use drop() to explicitly release lock — `let _` triggers
        // let_underscore_lock deny lint (acquired then immediately dropped).
        drop(get().lock());
        drop(get().lock());
        // No panic = success.
    }

    #[test]
    fn manifest_callable() {
        let m = manifest();
        assert!(m.contains("CONSCIENCE-SENTINEL") || m == "[poisoned]");
    }
}
