//! SCONT1 transient cycle state. No reset/unpoison API and no persistence rights.
use std::sync::{Arc, atomic::{AtomicU8, Ordering}};

const DISABLED: u8 = 0;
const READY: u8 = 1;
const RUNNING: u8 = 2;
const POISONED: u8 = 3;

#[derive(Debug)]
pub(crate) struct CycleGuard(Arc<AtomicU8>);
impl Default for CycleGuard {
    fn default() -> Self { Self(Arc::new(AtomicU8::new(DISABLED))) }
}
impl Clone for CycleGuard {
    fn clone(&self) -> Self {
        // A data clone must not share a live permit's phase cell.
        Self(Arc::new(AtomicU8::new(self.0.load(Ordering::Acquire))))
    }
}
impl CycleGuard {
    /// Only fresh-profile attach or a separately admitted inert decode may use this.
    pub(crate) fn ready() -> Self { Self(Arc::new(AtomicU8::new(READY))) }
    pub(crate) fn is_ready(&self, has_rng: bool) -> bool {
        matches!((self.0.load(Ordering::Acquire), has_rng), (DISABLED, false) | (READY, true))
    }
    pub(crate) fn is_owned_ready(&self) -> bool { self.0.load(Ordering::Acquire) == READY }
    pub(crate) fn begin(&self, has_rng: bool) -> Result<CyclePermit, &'static str> {
        if self.0.load(Ordering::Acquire) == DISABLED && !has_rng {
            return Ok(CyclePermit { state: None, complete: false });
        }
        if !has_rng { return Err("SCONT1 native entropy missing"); }
        self.0.compare_exchange(READY, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| "SCONT1 cycle is disabled, in-flight or poisoned")?;
        Ok(CyclePermit { state: Some(Arc::clone(&self.0)), complete: false })
    }
}

/// Construct before all substantive work and local destructors in run_cycle_impl.
/// The private Arc keeps the phase cell alive without borrowing the whole owner.
pub(crate) struct CyclePermit { state: Option<Arc<AtomicU8>>, complete: bool }
impl CyclePermit { pub(crate) fn complete(&mut self) { self.complete = true; } }
impl Drop for CyclePermit {
    fn drop(&mut self) {
        if let Some(state) = &self.state {
            let next = if self.complete && !std::thread::panicking() { READY } else { POISONED };
            // Unexpected phase changes never make this owner usable again.
            if state.compare_exchange(RUNNING, next, Ordering::AcqRel, Ordering::Acquire).is_err() {
                state.store(POISONED, Ordering::Release);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn ordinary_and_owned_normal_returns() {
        let ordinary = CycleGuard::default();
        assert!(ordinary.is_ready(false));
        { let _permit = ordinary.begin(false).unwrap(); }
        assert!(ordinary.is_ready(false));
        assert!(ordinary.begin(true).is_err());
        let owner = CycleGuard::ready();
        assert!(owner.begin(false).is_err());
        for _ in 0..2 {
            let mut permit = owner.begin(true).unwrap();
            assert!(!owner.is_ready(true));
            assert!(owner.begin(true).is_err());
            permit.complete(); drop(permit);
            assert!(owner.is_owned_ready());
        }
    }

    #[test]
    fn panic_before_during_and_after_rng_use_refuses_retry() {
        for point in 0..3 {
            let owner = CycleGuard::ready();
            let mut rng_slot = Some(41u64);
            let mut effects = 0;
            let result = catch_unwind(AssertUnwindSafe(|| {
                let mut permit = owner.begin(rng_slot.is_some()).unwrap();
                if point == 0 { panic!("injected before primary"); }
                let mut rng = rng_slot.take().unwrap();
                if point == 1 { panic!("injected during primary"); }
                rng += 1; rng_slot = Some(rng); effects += 1;
                if point == 2 { panic!("injected after primary"); }
                permit.complete();
            }));
            assert!(result.is_err());
            let before = (rng_slot, effects);
            for _ in 0..2 {
                assert!(!owner.is_ready(rng_slot.is_some()));
                assert!(owner.begin(rng_slot.is_some()).is_err());
                assert_eq!(before, (rng_slot, effects));
            }
        }
    }

    #[test]
    fn late_destructor_panic_still_poisoned_after_complete() {
        struct Bomb;
        impl Drop for Bomb { fn drop(&mut self) { panic!("injected destructor panic"); } }
        let owner = CycleGuard::ready();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut permit = owner.begin(true).unwrap();
            let _bomb = Bomb; // Declared later: dropped before the cycle permit.
            permit.complete();
        }));
        assert!(result.is_err()); assert!(owner.begin(true).is_err());
    }

    #[test]
    fn incomplete_return_and_inflight_clone_cannot_reset_phase() {
        let owner = CycleGuard::ready();
        let mut permit = owner.begin(true).unwrap();
        let copy = owner.clone();
        assert!(copy.begin(true).is_err());
        permit.complete(); drop(permit);
        assert!(owner.is_owned_ready()); assert!(copy.begin(true).is_err());
        { let _incomplete = owner.begin(true).unwrap(); }
        assert!(owner.begin(true).is_err());
        assert!(owner.clone().begin(true).is_err());
    }
}
