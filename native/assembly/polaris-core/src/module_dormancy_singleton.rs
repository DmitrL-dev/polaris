//! Sprint #72 Step 4 — Process-wide ModuleDormancyTracker singleton.
//!
//! Tracks dormancy stages per ModuleId. Singleton доступен из
//! `event_driven_hook::tick_dispatch_hook` для periodic tick() updates
//! and из dispatch handler для record_activation() calls.

use crate::event_driven::ModuleId;
use crate::module_dormancy::{DormancyStage, ModuleDormancyTracker};
use std::sync::{Mutex, OnceLock};

static TRACKER: OnceLock<Mutex<ModuleDormancyTracker>> = OnceLock::new();

fn get() -> &'static Mutex<ModuleDormancyTracker> {
    TRACKER.get_or_init(|| Mutex::new(ModuleDormancyTracker::new()))
}

/// Record activation per ModuleId. Called from handler in event_driven_hook.
///
/// Sprint #72 QW2 fix — used to use `lock()` which blocks under contention
/// (3 orgs ~180 acquires/sec). Now uses `try_lock()` — если другой thread
/// держит lock, skip this activation record. Stale activation timestamp на
/// одном цикле — acceptable: dormancy state machine looks за порогами в
/// тысячах cycles, потеря 1-2 записей не сдвигает поведение.
pub fn record_activation(module: ModuleId, cycle: u64) {
    if let Ok(mut t) = get().try_lock() {
        t.record_activation(module, cycle);
    }
}

/// Tick dormancy state machine. Called каждые N cycles из hook.
/// Returns transitions list для optional logging.
pub fn tick(cycle: u64) -> Vec<(ModuleId, DormancyStage)> {
    if let Ok(mut t) = get().lock() {
        t.tick(cycle)
    } else {
        Vec::new()
    }
}

/// Snapshot для observability.
pub fn manifest() -> String {
    get()
        .lock()
        .map(|t| t.manifest())
        .unwrap_or_else(|_| "[poisoned]".into())
}

/// True если K-laws Conscience properly clamped (safety invariant).
pub fn k_laws_invariant_holds() -> bool {
    get()
        .lock()
        .map(|t| t.k_laws_invariant_holds())
        .unwrap_or(false)
}
