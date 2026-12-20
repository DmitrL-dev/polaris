//! One borrowed transition from the actual C93 source into retained capture.
//! Full C1State producer/admission is still absent: CAPTURE stays pending.
use super::{C1StartedC93, C1SourceFault};
use super::journal_port::JournalPort;
use super::super::{C1CaptureGrants, C1CaptureOwnerFault, C1CapturePhase, C1RetainedOriginal};
use crate::sensory_cortex::c1_inputs::{C1FrozenInputs, C1FrozenInputFault};
use crate::substrate_sensor::c1_replay::C1SensorBudget;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1C93TransitionFault {
    SourceState, AlreadyEntered, Reservation, Journal(C1SourceFault),
    Inputs(C1FrozenInputFault), Capture(C1CaptureOwnerFault),
    Interrupted, Abandoned, IncompleteCheckpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1C93TransitionSnapshot {
    pub(crate) entries: u8,
    pub(crate) begin_acknowledged: bool,
    pub(crate) retained_returned: bool,
    pub(crate) closed: bool,
    pub(crate) declared_reservation_bytes: usize,
    pub(crate) first_fault: Option<C1C93TransitionFault>,
}

/// Explicit caller declarations, NOT measurements or an allocation authority.
/// External must cover the original native pair, controller, IO, fingerprint/
/// tokenizer temporaries, allocator overhead and stack peaks outside named sums.
/// Without a justified bound and real process supervision this is not runnable.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C1C93Grants {
    pub(crate) capture: C1CaptureGrants,
    pub(crate) sensor: C1SensorBudget,
    pub(crate) external_reservation_bytes: usize,
}
impl C1C93Grants {
    fn declared_total(&self) -> Result<usize, C1C93TransitionFault> {
        if self.external_reservation_bytes == 0 || self.sensor.events == 0 || self.sensor.bytes == 0 {
            return Err(C1C93TransitionFault::Reservation);
        }
        let capture = self.capture.reservation().map_err(|_| C1C93TransitionFault::Reservation)?;
        // Conservatively count the held inline wrapper in addition to the
        // retained inline allowance. This is not the compiler's actual stack.
        capture.checked_add(self.sensor.bytes)
            .and_then(|n| n.checked_add(std::mem::size_of::<C1HeldCapture<'static>>()))
            .and_then(|n| n.checked_add(self.external_reservation_bytes))
            .filter(|n| *n <= 500_000_000)
            .ok_or(C1C93TransitionFault::Reservation)
    }
}

pub(super) struct TransitionState { value: C1C93TransitionSnapshot }
impl TransitionState {
    pub(super) fn new() -> Self {
        Self { value: C1C93TransitionSnapshot { entries: 0, begin_acknowledged: false,
            retained_returned: false, closed: false, declared_reservation_bytes: 0,
            first_fault: None } }
    }
    fn stop(&mut self, fault: C1C93TransitionFault) -> C1C93TransitionFault {
        self.value.closed = true;
        *self.value.first_fault.get_or_insert(fault)
    }
}

struct TransitionGuard<'a> { state: &'a mut TransitionState, port: &'a mut JournalPort, armed: bool }
impl<'a> TransitionGuard<'a> {
    fn enter(state: &'a mut TransitionState, port: &'a mut JournalPort)
        -> Result<Self, C1C93TransitionFault>
    {
        if state.value.entries != 0 || state.value.closed || state.value.first_fault.is_some() {
            port.close_incomplete_capture();
            return Err(state.stop(C1C93TransitionFault::AlreadyEntered));
        }
        state.value.entries = 1;
        Ok(Self { state, port, armed: true })
    }
    fn failed(mut self, fault: C1C93TransitionFault) -> C1C93TransitionFault {
        self.armed = false;
        self.port.close_incomplete_capture();
        self.state.stop(fault)
    }
    fn held(mut self) { self.state.value.retained_returned = true; self.armed = false; }
}
impl Drop for TransitionGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state.stop(C1C93TransitionFault::Interrupted);
            self.port.close_incomplete_capture();
        }
    }
}

/// The same retained native organism, shared original Cortex and pending port.
/// No native getter, checkpoint completion, restore, suffix or clone API.
/// Full-state production must be implemented before any completion can exist.
pub(crate) struct C1HeldCapture<'owner> {
    retained: C1RetainedOriginal<'owner>,
    inputs: C1FrozenInputs<'owner>,
    port: &'owner mut JournalPort,
    state: &'owner mut TransitionState,
}
impl C1HeldCapture<'_> {
    pub(crate) fn snapshot(&self) -> C1C93TransitionSnapshot { self.state.value }

    pub(crate) fn refuse_incomplete(self) -> Result<(), C1C93TransitionFault> {
        Err(self.state.stop(C1C93TransitionFault::IncompleteCheckpoint))
    }
}
impl Drop for C1HeldCapture<'_> {
    fn drop(&mut self) {
        self.state.stop(C1C93TransitionFault::Abandoned);
        self.port.close_incomplete_capture();
    }
}

impl C1StartedC93 {
    pub(crate) fn transition_snapshot(&self) -> C1C93TransitionSnapshot { self.transition.value }

    /// Borrow, do not move the original after installing anchors. A successful
    /// return means retained objects exist; it is NOT a full checkpoint receipt.
    /// The matching Python bridge records only CAPTURE BEGIN, never END here.
    pub(crate) fn begin_capture(&mut self, grants: C1C93Grants)
        -> Result<C1HeldCapture<'_>, C1C93TransitionFault>
    {
        let Self { original, cortex, port, source, transition } = self;
        let mut guard = TransitionGuard::enter(transition, port)?;
        if !source.initialized || source.acknowledged_cycles != 93
            || source.native_cycle_calls != 93 || source.native_cycle_returns != 93
            || source.cortex_constructor_calls != 1 || source.organism_constructor_calls != 1
            || source.in_flight || source.first_fault.is_some()
            || original.capture_snapshot().phase != C1CapturePhase::Unentered {
            return Err(guard.failed(C1C93TransitionFault::SourceState));
        }
        let reservation = match grants.declared_total() {
            Ok(value) => value,
            Err(fault) => return Err(guard.failed(fault)),
        };
        guard.state.value.declared_reservation_bytes = reservation;
        if let Err(fault) = guard.port.begin_capture() {
            return Err(guard.failed(C1C93TransitionFault::Journal(fault)));
        }
        guard.state.value.begin_acknowledged = true;
        let inputs = match C1FrozenInputs::capture(&*cortex) {
            Ok(value) => value,
            Err(fault) => return Err(guard.failed(C1C93TransitionFault::Inputs(fault))),
        };
        let retained = match original.freeze_and_capture(grants.sensor, grants.capture) {
            Ok(value) => value,
            Err(fault) => return Err(guard.failed(C1C93TransitionFault::Capture(fault))),
        };
        guard.held();
        Ok(C1HeldCapture { retained, inputs, port, state: transition })
    }
}
