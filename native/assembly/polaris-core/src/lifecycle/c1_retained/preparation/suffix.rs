//! Local retained suffix loan. No durable branch or whole-attempt authority.
use super::{C1RetainedError, C1RetainedState, C1SuffixPermit, Phase};

impl C1RetainedState {
    pub(in crate::lifecycle::c1_retained) fn begin_suffix(
        &mut self, expected_ordinal: usize, before_cycle: usize,
    ) -> Result<C1SuffixPermit<'_>, C1RetainedError> {
        if let Some(fault) = self.first_fault() { return Err(self.poison(fault)); }
        if self.phase != Phase::Ready { return Err(self.poison(C1RetainedError::Phase)); }
        if expected_ordinal >= 8 || self.branch_ordinal != expected_ordinal {
            return Err(self.poison(C1RetainedError::ReplayOrdinalMismatch));
        }
        if !matches!(before_cycle, 93 | 94) {
            return Err(self.poison(C1RetainedError::SuffixCycleMismatch));
        }
        self.phase = Phase::Executing;
        Ok(C1SuffixPermit {
            state: self, expected_ordinal, before_cycle, entered: false, completed: false,
        })
    }
}

impl C1SuffixPermit<'_> {
    pub(in crate::lifecycle::c1_retained) fn reject(&mut self, fault: C1RetainedError) -> C1RetainedError {
        self.state.poison(fault)
    }

    fn check_active(&mut self) -> Result<(), C1RetainedError> {
        // Executing is legitimate while this exclusive loan is alive. The
        // derived first_fault() is only for a caller after a forgotten guard.
        if let Some(fault) = self.state.first_fault { return Err(fault); }
        if self.state.phase != Phase::Executing {
            return Err(self.reject(C1RetainedError::Phase));
        }
        if self.expected_ordinal >= 8 || self.state.branch_ordinal != self.expected_ordinal {
            return Err(self.reject(C1RetainedError::ReplayOrdinalMismatch));
        }
        Ok(())
    }

    pub(in crate::lifecycle) fn check_entry(&mut self, before_cycle: usize)
        -> Result<(), C1RetainedError>
    {
        self.check_active()?;
        if self.entered { return Err(self.reject(C1RetainedError::SuffixEntryOrder)); }
        if before_cycle != self.before_cycle {
            return Err(self.reject(C1RetainedError::SuffixCycleMismatch));
        }
        self.entered = true;
        Ok(())
    }

    pub(in crate::lifecycle::c1_retained) fn complete(mut self, after_cycle: usize)
        -> Result<(), C1RetainedError>
    {
        self.check_active()?;
        if !self.entered { return Err(self.reject(C1RetainedError::SuffixEntryOrder)); }
        if self.before_cycle.checked_add(1) != Some(after_cycle) {
            return Err(self.reject(C1RetainedError::SuffixCycleMismatch));
        }
        self.completed = true;
        // Numerical completion is not readback acceptance. Keep the ordinal and
        // stored fault raw; next suffix/restore still require a later full bridge.
        self.state.phase = Phase::PendingReadback;
        Ok(())
    }
}

impl Drop for C1SuffixPermit<'_> {
    fn drop(&mut self) {
        if !self.completed {
            // Local interruption diagnosis only. The original panic payload
            // propagates unchanged and needs external retention/classification.
            self.state.poison(C1RetainedError::InterruptedSuffix);
        }
    }
}
