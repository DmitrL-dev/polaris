//! Addressed Astro controls on the retained original Organism.
//! Neither returned lane is restore authority or a branch permit.
use super::{C1AstroControlFrame, C1AstroControlSizes, C1RetainedError,
    C1RetainedOriginal, C1RootValueCheckpoint, Organism};

pub(crate) struct C1AddressedAstroControls<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) astro: C1AstroControlFrame<'out>,
}

fn fixed_preflight(live: &Organism, root: &C1RootValueCheckpoint)
    -> Result<usize, C1RetainedError>
{
    let cycle = live.cycle;
    root.current_fixed_bytes(live).map_err(C1RetainedError::RootValues)?;
    if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
    live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
    Ok(cycle)
}

impl C1RetainedOriginal<'_> {
    pub(crate) fn current_astro_control_sizes(&mut self)
        -> Result<C1AstroControlSizes, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = fixed_preflight(&*self.live, &self.root_baseline)
            .map_err(|fault| observation.reject(fault))?;
        let sizes = self.astro_baseline.current_control_sizes(
            &self.live.astrocyte, &self.live.last_awake_h, cycle,
            observation.branch_ordinal())
            .map_err(|fault| observation.reject(C1RetainedError::Astro(fault)))?;
        observation.complete()?;
        Ok(sizes)
    }

    pub(crate) fn current_astro_control_frame<'out>(&mut self,
        output: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedAstroControls<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = fixed_preflight(&*self.live, &self.root_baseline)
            .map_err(|fault| observation.reject(fault))?;
        let frame = self.astro_baseline.current_control_frame(
            &self.live.astrocyte, &self.live.last_awake_h, cycle,
            observation.branch_ordinal(), output, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Astro(fault)))?;
        observation.complete()?;
        Ok(C1AddressedAstroControls { organism_cycle: cycle, astro: frame })
    }
}
