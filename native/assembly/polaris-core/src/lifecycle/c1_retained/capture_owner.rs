//! Own the actual original across the fallible C93 capture boundary.
//!
//! This is not the whole-attempt controller or a durable admission bridge. The
//! caller must supply the already-started original from the authorized history.
//! capture requires an already frozen original; freeze_and_capture installs the
//! environment under the same latch. Moving it here neither constructs an
//! organism nor attests its origin.
//! No method returns that original, replaces it, or resets capture authority.
use super::{C1CaptureGrants, C1RetainedError, C1RetainedOriginal, Organism};
use crate::substrate_sensor::c1_replay::C1SensorBudget;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1CapturePhase { Unentered, Entered, Retained, Closed }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1CaptureOwnerFault {
    Capture(C1RetainedError),
    InterruptedCapture,
    AlreadyEntered,
}

/// Diagnostic values only; this copy cannot authorize or restore an owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1CaptureOwnerSnapshot {
    pub(crate) phase: C1CapturePhase,
    pub(crate) capture_entries: u8,
    pub(crate) first_fault: Option<C1CaptureOwnerFault>,
}

struct CaptureState {
    phase: C1CapturePhase,
    capture_entries: u8,
    first_fault: Option<C1CaptureOwnerFault>,
}

impl CaptureState {
    fn new() -> Self {
        Self { phase: C1CapturePhase::Unentered, capture_entries: 0, first_fault: None }
    }

    fn stop(&mut self, fault: C1CaptureOwnerFault) -> C1CaptureOwnerFault {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = C1CapturePhase::Closed;
        first
    }

    fn snapshot(&self) -> C1CaptureOwnerSnapshot {
        C1CaptureOwnerSnapshot {
            phase: self.phase, capture_entries: self.capture_entries, first_fault: self.first_fault,
        }
    }
}

/// The latch exists before capture can mutate any component or install a seal.
struct CaptureGuard<'owner> { state: &'owner mut CaptureState, armed: bool }

impl<'owner> CaptureGuard<'owner> {
    fn enter(state: &'owner mut CaptureState) -> Result<Self, C1CaptureOwnerFault> {
        if state.phase != C1CapturePhase::Unentered || state.capture_entries != 0
            || state.first_fault.is_some()
        {
            return Err(state.stop(C1CaptureOwnerFault::AlreadyEntered));
        }
        state.phase = C1CapturePhase::Entered;
        state.capture_entries = 1;
        Ok(Self { state, armed: true })
    }

    fn retained(mut self) {
        self.state.phase = C1CapturePhase::Retained;
        self.armed = false;
    }

    fn failed(mut self, error: C1RetainedError) -> C1CaptureOwnerFault {
        let first = self.state.stop(C1CaptureOwnerFault::Capture(error));
        self.armed = false;
        first
    }
}

impl Drop for CaptureGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state.stop(C1CaptureOwnerFault::InterruptedCapture);
        }
    }
}

/// Private common boundary for the real capture call and nonbiological fixtures.
/// A returned retained value may borrow original, but never the latch itself.
fn enter_capture<'live, T, R>(
    original: &'live mut T, state: &mut CaptureState,
    capture: impl FnOnce(&'live mut T) -> Result<R, C1RetainedError>,
) -> Result<R, C1CaptureOwnerFault> {
    let guard = CaptureGuard::enter(state)?;
    match capture(original) {
        Ok(retained) => { guard.retained(); Ok(retained) }
        Err(error) => Err(guard.failed(error)),
    }
}

/// Owns the supplied original by value; no Clone/serde/Default or native getter.
///
/// The capture borrow prevents moving this owner while the retained wrapper is
/// live. Dropping that wrapper does not reopen capture. After an Err or unwind,
/// the possibly mutated original remains private; no rollback or replacement is
/// attempted. Abort/process death needs the separate durable session boundary.
/// Later retained/suffix faults remain in the existing retained guards; this
/// latch records capture faults only and never issues a cycle permit.
pub(crate) struct C1C93Owner {
    original: Organism,
    state: CaptureState,
}

impl C1C93Owner {
    /// Ownership transfer, not a constructor, source-start token or C93 proof.
    pub(crate) fn from_started_original(original: Organism) -> Self {
        Self { original, state: CaptureState::new() }
    }

    pub(crate) fn capture(&mut self, grants: C1CaptureGrants)
        -> Result<C1RetainedOriginal<'_>, C1CaptureOwnerFault>
    {
        enter_capture(&mut self.original, &mut self.state,
            |original| C1RetainedOriginal::capture_at_c93(original, grants))
    }

    /// Concrete unfrozen-source entry. The same latch closes BEFORE environment
    /// installation can change the original. Failure never rolls it back or
    /// permits a second freeze/capture. Grants are not external admission.
    pub(super) fn freeze_and_capture(&mut self, sensor: C1SensorBudget, grants: C1CaptureGrants)
        -> Result<C1RetainedOriginal<'_>, C1CaptureOwnerFault>
    {
        enter_capture(&mut self.original, &mut self.state, |original| {
            grants.reservation()?;
            original.c1_freeze_environment(sensor).map_err(C1RetainedError::Environment)?;
            C1RetainedOriginal::capture_at_c93(original, grants)
        })
    }

    pub(crate) fn capture_snapshot(&self) -> C1CaptureOwnerSnapshot {
        self.state.snapshot()
    }

    /// Inline storage only, including padding; not a total native RSS bound.
    /// Existing organism-owned heaps and the future host/ledger remain additional.
    pub(crate) fn owner_inline_bytes() -> usize { std::mem::size_of::<Self>() }
}

#[cfg(test)]
mod tests;
