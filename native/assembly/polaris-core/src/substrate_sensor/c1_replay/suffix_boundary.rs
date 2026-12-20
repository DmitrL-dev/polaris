//! Local observer progress predicates; not a complete checkpoint or ledger.
use super::{witness, C1SensorBranch, C1SensorFault, Phase, SubstrateSensor};

impl SubstrateSensor {
    /// Begin only the prescribed first suffix. The second entry observes the
    /// existing first-cycle completion; it neither clears nor advances it.
    pub(crate) fn c1_bind_suffix_entry(&mut self, branch: C1SensorBranch,
        before_cycle: usize) -> Result<(), C1SensorFault>
    {
        match before_cycle {
            93 => self.c1_begin_branch(branch),
            94 => self.c1_check_suffix_boundary(branch, 1),
            _ => {
                let observer = self.c1_observer.as_ref().ok_or(C1SensorFault::NotFrozen)?;
                observer.healthy()?;
                Err(observer.fail(C1SensorFault::CycleOrder))
            }
        }
    }

    /// Does not expose payload, append events, read a clock, end the branch or
    /// reset controls. A mismatch records the existing first sticky fault.
    pub(crate) fn c1_check_suffix_boundary(&self, branch: C1SensorBranch,
        completed: u8) -> Result<(), C1SensorFault>
    {
        let observer = self.c1_observer.as_ref().ok_or(C1SensorFault::NotFrozen)?;
        observer.healthy()?;
        if !matches!(completed, 1 | 2) {
            return Err(observer.fail(C1SensorFault::CycleOrder));
        }
        if witness::functional_values(self) != observer.witness {
            return Err(observer.fail(C1SensorFault::FunctionalValueChanged));
        }
        match observer.phase {
            Phase::Active { branch: actual, completed: count, open } => {
                if actual != branch { return Err(observer.fail(C1SensorFault::BranchOrder)); }
                if open || count != completed { return Err(observer.fail(C1SensorFault::CycleOrder)); }
                Ok(())
            }
            _ => Err(observer.fail(C1SensorFault::BranchOrder)),
        }
    }
}

#[cfg(test)]
mod tests;
