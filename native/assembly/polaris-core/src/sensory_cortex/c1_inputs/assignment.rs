//! Metadata binding only. The existing functional view validates actual bytes.
use super::{expected_before_cycle, C1FrozenInputFault, C1TaskInput};

impl C1TaskInput<'_, '_> {
    pub(crate) fn checked_suffix_assignment(&self, expected_task_t: usize,
        expected_class: usize, actual_before_cycle: usize) -> Result<(), C1FrozenInputFault>
    {
        let before = expected_before_cycle(self.task_t, self.class)?;
        if self.before_cycle != before || actual_before_cycle != before {
            return Err(C1FrozenInputFault::OrganismCycle);
        }
        if self.task_t != expected_task_t || self.class != expected_class {
            return Err(C1FrozenInputFault::BranchAssignment);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
