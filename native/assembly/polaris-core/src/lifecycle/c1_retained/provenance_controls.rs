//! Addressed provenance observation on the retained original Organism.
//! The borrowed frame is neither checkpoint authority nor a branch permit.
use super::{
    C1ProvenanceControlFrame, C1ProvenanceControlSizes,
    C1RetainedError, C1RetainedOriginal, C1RootValueCheckpoint, Organism,
};
use crate::live_field_provenance::c1_replay::C1ReplayAnchor;

pub(crate) struct C1AddressedProvenanceControls<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) provenance: C1ProvenanceControlFrame<'out>,
}

fn plan(live: &Organism, root: &C1RootValueCheckpoint, anchor: &C1ReplayAnchor)
    -> Result<(usize, C1ProvenanceControlSizes), C1RetainedError>
{
    let cycle = live.cycle;
    if !(93..=95).contains(&cycle) {
        return Err(C1RetainedError::ProvenanceControls(
            super::C1ProvenanceControlError::Cycle));
    }
    root.current_fixed_bytes(live).map_err(C1RetainedError::RootValues)?;
    if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
    live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
    let sizes = anchor.current_control_sizes(&live.field_rule_provenance, cycle)
        .map_err(C1RetainedError::ProvenanceControls)?;
    Ok((cycle, sizes))
}

impl C1RetainedOriginal<'_> {
    pub(crate) fn current_provenance_control_sizes(&mut self)
        -> Result<C1ProvenanceControlSizes, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let (_, sizes) = plan(&*self.live, &self.root_baseline, &self.anchor)
            .map_err(|fault| observation.reject(fault))?;
        observation.complete()?;
        Ok(sizes)
    }

    pub(crate) fn current_provenance_control_frame<'out>(&mut self,
        output: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedProvenanceControls<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let (cycle, sizes) = plan(&*self.live, &self.root_baseline, &self.anchor)
            .map_err(|fault| observation.reject(fault))?;
        if output.len() != sizes.bytes || identities.len() != sizes.identity_words {
            return Err(observation.reject(C1RetainedError::ProvenanceControls(
                super::C1ProvenanceControlError::LengthMismatch)));
        }
        let frame: C1ProvenanceControlFrame<'out> = self.anchor.current_control_frame(
            &self.live.field_rule_provenance, cycle, output, identities)
            .map_err(|fault| observation.reject(C1RetainedError::ProvenanceControls(fault)))?;
        observation.complete()?;
        Ok(C1AddressedProvenanceControls { organism_cycle: cycle, provenance: frame })
    }
}
