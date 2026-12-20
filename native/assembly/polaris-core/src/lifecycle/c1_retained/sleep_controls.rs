//! Addressed Sleep saved-value controls on the retained original Organism.
//! This borrowed observation does not admit a branch or rearm a checkpoint.
use super::{C1RetainedError, C1RetainedOriginal, C1RootValueCheckpoint,
    C1SleepControlError, C1SleepControlFrame, C1SleepControlSizes, Organism};
use crate::sleep_glymphatic::c1_checkpoint::C1SleepCheckpoint;

pub(crate) struct C1AddressedSleepControls<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) sleep: C1SleepControlFrame<'out>,
}

fn plan(live: &Organism, root: &C1RootValueCheckpoint,
    baseline: &C1SleepCheckpoint) -> Result<(usize, C1SleepControlSizes), C1RetainedError>
{
    let cycle = live.cycle;
    root.current_fixed_bytes(live).map_err(C1RetainedError::RootValues)?;
    if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
    live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
    let sizes = baseline.current_control_sizes(&live.sleep_cycle,
        &live.last_metabolism_state, cycle).map_err(C1RetainedError::SleepControls)?;
    Ok((cycle, sizes))
}

impl C1RetainedOriginal<'_> {
    pub(crate) fn current_sleep_control_sizes(&mut self)
        -> Result<C1SleepControlSizes, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let (_, sizes) = plan(&*self.live, &self.root_baseline, &self.sleep_baseline)
            .map_err(|fault| observation.reject(fault))?;
        observation.complete()?;
        Ok(sizes)
    }

    pub(crate) fn current_sleep_control_frame<'out>(&mut self,
        output: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedSleepControls<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let (cycle, sizes) = plan(&*self.live, &self.root_baseline, &self.sleep_baseline)
            .map_err(|fault| observation.reject(fault))?;
        if output.len() != sizes.bytes || identities.len() != sizes.identity_words {
            return Err(observation.reject(C1RetainedError::SleepControls(
                C1SleepControlError::LengthMismatch)));
        }
        let frame = self.sleep_baseline.current_control_frame(&self.live.sleep_cycle,
            &self.live.last_metabolism_state, cycle, output, identities)
            .map_err(|fault| observation.reject(C1RetainedError::SleepControls(fault)))?;
        observation.complete()?;
        Ok(C1AddressedSleepControls { organism_cycle: cycle, sleep: frame })
    }
}
