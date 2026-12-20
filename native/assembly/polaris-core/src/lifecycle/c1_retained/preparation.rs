//! Local live-observation and addressed-restore guards. Source proposal only.
//! Addressed rearm does not grant native cycles, a ledger or whole-state receipt.
use super::C1RetainedError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Ready, Observing, Preparing, Prepared, Committing, Committed, Rearming, Executing, PendingReadback, Poisoned }

/// Actual common phase at the instant of a diagnostic read. No wire/ABI claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1RetainedControlPhase {
    Ready, Observing, Preparing, Prepared, Committing, Committed, Rearming, Executing, PendingReadback, Poisoned,
}

/// Owned values of all declared common-state fields, not a full C1 checkpoint.
/// No owner accepts this value as a restore image or branch-admission token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1RetainedControlSnapshot {
    pub(crate) phase: C1RetainedControlPhase,
    pub(crate) first_fault: Option<C1RetainedError>,
    pub(crate) branch_ordinal: usize,
}

pub(super) struct C1RetainedState {
    phase: Phase,
    first_fault: Option<C1RetainedError>,
    branch_ordinal: usize,
}

pub(super) struct C1Preparation<'loan> {
    state: &'loan mut C1RetainedState,
}

/// Holds the common gate while a fallible live frame is inspected.
/// The saved phase can be returned only by successful completion, never Drop.
pub(super) struct C1Observation<'loan> {
    state: &'loan mut C1RetainedState,
    return_to: Phase,
    completed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum C1RearmLeaf { History, Cell, Astro }

/// Completion records the successful call sequence of the private bridge.
/// These markers are not an independently verified native state or authority.
pub(super) struct C1Rearm<'loan> {
    state: &'loan mut C1RetainedState,
    retired: usize,
    next: usize,
    completed_leaves: u8,
    completed: bool,
}

/// Exclusive local suffix entry loan, not durable attempt authority.
/// Private fields and construction are a proposed Rust privacy boundary;
/// source preparation does not establish compiled privacy or integration.
pub(in crate::lifecycle) struct C1SuffixPermit<'loan> {
    state: &'loan mut C1RetainedState,
    expected_ordinal: usize,
    before_cycle: usize,
    entered: bool,
    completed: bool,
}

mod suffix;

mod rearm;

impl C1RetainedState {
    pub(super) fn new() -> Self {
        Self { phase: Phase::Ready, first_fault: None, branch_ordinal: 0 }
    }

    /// Read stored values without normalizing an in-progress or failed state.
    /// In particular, first_fault() diagnoses a lost guard; it is not raw state.
    pub(super) fn control_snapshot(&self) -> C1RetainedControlSnapshot {
        // Exhaustive field binding deliberately has no `..`: a new common field
        // must be considered here before a compiled caller can claim coverage.
        let Self { phase, first_fault, branch_ordinal } = self;
        let phase = match phase {
            Phase::Ready => C1RetainedControlPhase::Ready,
            Phase::Observing => C1RetainedControlPhase::Observing,
            Phase::Preparing => C1RetainedControlPhase::Preparing,
            Phase::Prepared => C1RetainedControlPhase::Prepared,
            Phase::Committing => C1RetainedControlPhase::Committing,
            Phase::Committed => C1RetainedControlPhase::Committed,
            Phase::Rearming => C1RetainedControlPhase::Rearming,
            Phase::Executing => C1RetainedControlPhase::Executing,
            Phase::PendingReadback => C1RetainedControlPhase::PendingReadback,
            Phase::Poisoned => C1RetainedControlPhase::Poisoned,
        };
        C1RetainedControlSnapshot {
            phase, first_fault: *first_fault, branch_ordinal: *branch_ordinal,
        }
    }

    pub(super) fn first_fault(&self) -> Option<C1RetainedError> {
        // Safe callers cannot inspect state while its guard is borrowed. If a
        // guard was forgotten, the abandoned phase still cannot be reused.
        self.first_fault.or_else(|| match self.phase {
            Phase::Observing => Some(C1RetainedError::InterruptedObservation),
            Phase::Rearming => Some(C1RetainedError::InterruptedRearm),
            Phase::Executing => Some(C1RetainedError::InterruptedSuffix),
            _ => None,
        })
    }

    fn poison(&mut self, fault: C1RetainedError) -> C1RetainedError {
        self.phase = Phase::Poisoned;
        *self.first_fault.get_or_insert(fault)
    }

    /// Narrow failure bridge for the held readback. Cannot grant Ready/restore.
    pub(super) fn reject_readback(&mut self, fault: C1RetainedError) -> C1RetainedError {
        self.poison(fault)
    }

    pub(super) fn require_pending_readback(&mut self, expected_ordinal: usize)
        -> Result<(), C1RetainedError>
    {
        if let Some(fault) = self.first_fault() { return Err(self.poison(fault)); }
        if self.phase != Phase::PendingReadback { return Err(self.poison(C1RetainedError::Phase)); }
        if expected_ordinal >= 8 || self.branch_ordinal != expected_ordinal {
            return Err(self.poison(C1RetainedError::ReplayOrdinalMismatch));
        }
        Ok(())
    }

    pub(super) fn begin_observation(&mut self) -> Result<C1Observation<'_>, C1RetainedError> {
        if let Some(fault) = self.first_fault() { return Err(self.poison(fault)); }
        if !matches!(self.phase, Phase::Ready | Phase::Committed | Phase::PendingReadback) {
            return Err(self.poison(C1RetainedError::Phase));
        }
        let return_to = self.phase;
        self.phase = Phase::Observing;
        Ok(C1Observation { state: self, return_to, completed: false })
    }

    /// A restored-section read cannot be substituted by an initial Ready read.
    pub(super) fn begin_committed_observation(&mut self) -> Result<C1Observation<'_>, C1RetainedError> {
        if self.phase != Phase::Committed {
            let fault = self.first_fault().unwrap_or(C1RetainedError::Phase);
            return Err(self.poison(fault));
        }
        self.begin_observation()
    }

    /// Compare an independently supplied schedule value with this Ready gate.
    /// Agreement is diagnostic; the integer is not an authenticated ledger.
    pub(super) fn begin_ready_observation(&mut self, expected_ordinal: usize)
        -> Result<C1Observation<'_>, C1RetainedError>
    {
        if self.phase != Phase::Ready {
            let fault = self.first_fault().unwrap_or(C1RetainedError::Phase);
            return Err(self.poison(fault));
        }
        let mut observation = self.begin_observation()?;
        if expected_ordinal >= 8 || observation.branch_ordinal() != expected_ordinal {
            return Err(observation.reject(C1RetainedError::ReplayOrdinalMismatch));
        }
        Ok(observation)
    }

    pub(super) fn begin(&mut self) -> Result<C1Preparation<'_>, C1RetainedError> {
        if let Some(fault) = self.first_fault() { return Err(self.poison(fault)); }
        if self.phase != Phase::Ready { return Err(self.poison(C1RetainedError::Phase)); }
        self.phase = Phase::Preparing;
        Ok(C1Preparation { state: self })
    }
}

impl C1Observation<'_> {
    /// Diagnostic branch ordinal, never a branch admission token.
    pub(super) fn branch_ordinal(&self) -> usize { self.state.branch_ordinal }

    pub(super) fn reject(&mut self, fault: C1RetainedError) -> C1RetainedError {
        self.state.poison(fault)
    }

    pub(super) fn complete(mut self) -> Result<(), C1RetainedError> {
        // Check the stored fault directly: Observing is legitimate while this
        // exclusive guard is alive; first_fault() diagnoses lost guards.
        if let Some(fault) = self.state.first_fault { return Err(fault); }
        if self.state.phase != Phase::Observing {
            return Err(self.reject(C1RetainedError::Phase));
        }
        self.state.phase = self.return_to;
        self.completed = true;
        Ok(())
    }
}

impl Drop for C1Observation<'_> {
    fn drop(&mut self) {
        if !self.completed { self.state.poison(C1RetainedError::InterruptedObservation); }
    }
}

impl C1Preparation<'_> {
    pub(super) fn reject(&mut self, fault: C1RetainedError) -> C1RetainedError {
        self.state.poison(fault)
    }

    fn transition(&mut self, from: Phase, to: Phase) -> Result<(), C1RetainedError> {
        if let Some(fault) = self.state.first_fault { return Err(fault); }
        if self.state.phase != from { return Err(self.reject(C1RetainedError::Phase)); }
        self.state.phase = to;
        Ok(())
    }

    pub(super) fn mark_prepared(&mut self) -> Result<(), C1RetainedError> {
        self.transition(Phase::Preparing, Phase::Prepared)
    }

    pub(super) fn begin_commit(&mut self) -> Result<(), C1RetainedError> {
        self.transition(Phase::Prepared, Phase::Committing)
    }

    pub(super) fn complete_commit(&mut self) -> Result<(), C1RetainedError> {
        self.transition(Phase::Committing, Phase::Committed)
    }
}

impl Drop for C1Preparation<'_> {
    fn drop(&mut self) {
        let fault = match self.state.phase {
            Phase::Committed => return,
            Phase::Preparing => C1RetainedError::AbandonedPrepare,
            Phase::Prepared => C1RetainedError::AbandonedBinding,
            Phase::Committing => C1RetainedError::InterruptedCommit,
            Phase::Ready | Phase::Observing | Phase::Rearming | Phase::Executing | Phase::PendingReadback | Phase::Poisoned => C1RetainedError::Phase,
        };
        self.state.poison(fault);
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod observation_tests;
#[cfg(test)]
mod rearm_tests;
#[cfg(test)]
mod ready_tests;
#[cfg(test)]
mod control_snapshot_tests;
#[cfg(test)]
mod suffix_tests;
#[cfg(test)]
mod pending_tests;
