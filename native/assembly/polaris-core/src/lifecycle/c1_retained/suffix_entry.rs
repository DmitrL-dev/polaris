//! Prescribed local suffix coordinates. No full attempt ledger or release.
use super::{C1RetainedError, C1SuffixPermit};
use crate::sensory_cortex::c1_inputs::C1TaskInput;
use crate::substrate_sensor::{c1_replay::C1SensorBranch, SubstrateSensor};

fn branch_for_ordinal(ordinal: usize) -> Result<C1SensorBranch, C1RetainedError> {
    use C1SensorBranch::*;
    match ordinal {
        0 => Ok(R0), 1 => Ok(S0Pre), 2 => Ok(C1), 3 => Ok(C2),
        4 => Ok(C3), 5 => Ok(C4), 6 => Ok(C5), 7 => Ok(S0Post),
        _ => Err(C1RetainedError::ReplayOrdinalMismatch),
    }
}

fn coordinates(ordinal: usize, before_cycle: usize)
    -> Result<(C1SensorBranch, usize, usize), C1RetainedError>
{
    let branch = branch_for_ordinal(ordinal)?;
    match before_cycle {
        93 => Ok((branch, 88, match ordinal { 2..=6 => ordinal - 1, _ => 0 })),
        94 => Ok((branch, 89, 0)),
        _ => Err(C1RetainedError::SuffixCycleMismatch),
    }
}

/// The common permit already owns Executing. Assignment is checked before
/// BranchBegin; existing full input/Cortex validation remains in run_cycle_c1.
/// If that later validation panics, common Drop closes the attempt. No retry.
pub(super) fn bind(permit: &mut C1SuffixPermit<'_>, sensor: &mut SubstrateSensor,
    input: &C1TaskInput<'_, '_>, ordinal: usize, before_cycle: usize)
    -> Result<(), C1RetainedError>
{
    let (branch, task_t, class) = coordinates(ordinal, before_cycle)
        .map_err(|fault| permit.reject(fault))?;
    input.checked_suffix_assignment(task_t, class, before_cycle)
        .map_err(|fault| permit.reject(C1RetainedError::InputAssignment(fault)))?;
    sensor.c1_bind_suffix_entry(branch, before_cycle)
        .map_err(|fault| permit.reject(C1RetainedError::SensorBranch(fault)))
}

/// Read only on success; sensor faults are sticky. The held pending owner
/// maps the failure into its common gate before returning any observation.
pub(super) fn check_after(sensor: &SubstrateSensor, ordinal: usize, after_cycle: usize)
    -> Result<(), C1RetainedError>
{
    let branch = branch_for_ordinal(ordinal)?;
    let completed = match after_cycle {
        94 => 1, 95 => 2, _ => return Err(C1RetainedError::ReadbackBoundary),
    };
    sensor.c1_check_suffix_boundary(branch, completed).map_err(C1RetainedError::SensorBranch)
}

#[cfg(test)]
mod tests;
