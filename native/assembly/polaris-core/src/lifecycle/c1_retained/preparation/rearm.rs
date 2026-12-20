//! Common addressed-only rearm. Source candidate; native qualification NOT_RUN.
use super::{C1Rearm, C1RearmLeaf, C1RetainedError, C1RetainedState, Phase};

const BRANCHES: usize = 8;

impl C1RetainedState {
    pub(in crate::lifecycle::c1_retained) fn begin_rearm(&mut self, next: usize) -> Result<C1Rearm<'_>, C1RetainedError> {
        if let Some(fault) = self.first_fault() { return Err(self.poison(fault)); }
        if self.phase != Phase::Committed { return Err(self.poison(C1RetainedError::Phase)); }
        if next >= BRANCHES || self.branch_ordinal.checked_add(1) != Some(next) {
            return Err(self.poison(C1RetainedError::ReplayOrdinalMismatch));
        }
        let retired = self.branch_ordinal;
        self.phase = Phase::Rearming;
        Ok(C1Rearm { state: self, retired, next, completed_leaves: 0, completed: false })
    }
}

impl C1Rearm<'_> {
    pub(in crate::lifecycle::c1_retained) fn next_ordinal(&self) -> usize { self.next }

    pub(in crate::lifecycle::c1_retained) fn reject(&mut self, fault: C1RetainedError) -> C1RetainedError {
        self.state.poison(fault)
    }

    fn check(&mut self) -> Result<(), C1RetainedError> {
        // first_fault() diagnoses a lost guard. While this guard is alive,
        // Rearming is legitimate; inspect the stored fault instead.
        if let Some(fault) = self.state.first_fault { return Err(fault); }
        if self.state.phase != Phase::Rearming { return Err(self.reject(C1RetainedError::Phase)); }
        if self.state.branch_ordinal != self.retired || self.next >= BRANCHES
            || self.retired.checked_add(1) != Some(self.next) {
            return Err(self.reject(C1RetainedError::ReplayOrdinalMismatch));
        }
        Ok(())
    }

    /// Called immediately after the named leaf returns Ok, in the fixed bridge
    /// order. The marker itself is not a substitute for that native call.
    pub(in crate::lifecycle::c1_retained) fn mark_ready(&mut self, leaf: C1RearmLeaf) -> Result<(), C1RetainedError> {
        self.check()?;
        let expected = match self.completed_leaves {
            0 => C1RearmLeaf::History,
            1 => C1RearmLeaf::Cell,
            2 => C1RearmLeaf::Astro,
            _ => return Err(self.reject(C1RetainedError::Phase)),
        };
        if leaf != expected { return Err(self.reject(C1RetainedError::Phase)); }
        self.completed_leaves += 1;
        Ok(())
    }

    pub(in crate::lifecycle::c1_retained) fn complete(mut self) -> Result<(), C1RetainedError> {
        self.check()?;
        if self.completed_leaves != 3 { return Err(self.reject(C1RetainedError::Phase)); }
        // Publish the common Ready only after all leaf calls completed. Do not
        // clear first_fault, recapture a baseline, reset a ledger or do work.
        self.state.branch_ordinal = self.next;
        self.state.phase = Phase::Ready;
        self.completed = true;
        Ok(())
    }
}

impl Drop for C1Rearm<'_> {
    fn drop(&mut self) {
        if !self.completed { self.state.poison(C1RetainedError::InterruptedRearm); }
    }
}
