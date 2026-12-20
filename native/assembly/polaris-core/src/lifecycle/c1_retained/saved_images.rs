//! Saved declared image controls only, not live values or restore authority.
use super::{C1RetainedError, C1RetainedOriginal, C1RootValueCheckpoint, Organism};
use crate::field_cognition::c1_checkpoint::C1FieldImage;
use crate::attractor_memory::c1_checkpoint::C1AttractorImage;

const LIMIT: usize = 200_000_000;
const HEADER_BYTES: usize = 56;
const IDENTITY_WORDS: usize = 2;
type Parts<'a> = (&'a [u8], usize, usize);
type Result<T> = std::result::Result<T, C1SavedImageControlError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SavedImageControlError {
    Cycle, Budget, Overflow, LengthMismatch, ImageHeader, CapacityMismatch,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1SavedImageControlSizes {
    pub(crate) bytes: usize,
    pub(crate) identity_words: usize,
}
pub(crate) struct C1AddressedSavedImageControls<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}
struct Layout {
    sizes: C1SavedImageControlSizes,
    header: [u8; HEADER_BYTES],
    field_end: usize,
}
struct Plan<'a> { cycle: usize, field: Parts<'a>, attractor: Parts<'a>, layout: Layout }

fn output_sizes(field_len: usize, attractor_len: usize) -> Result<C1SavedImageControlSizes> {
    let bytes = HEADER_BYTES.checked_add(field_len).and_then(|n| n.checked_add(attractor_len))
        .ok_or(C1SavedImageControlError::Overflow)?;
    let total = IDENTITY_WORDS.checked_mul(std::mem::size_of::<usize>())
        .and_then(|n| n.checked_add(bytes)).ok_or(C1SavedImageControlError::Overflow)?;
    if total > LIMIT { return Err(C1SavedImageControlError::Budget); }
    Ok(C1SavedImageControlSizes { bytes, identity_words: IDENTITY_WORDS })
}

fn layout(cycle: usize, field: Parts<'_>, attractor: Parts<'_>) -> Result<Layout> {
    if !(93..=95).contains(&cycle) { return Err(C1SavedImageControlError::Cycle); }
    if field.0.len() > field.1 || attractor.0.len() > attractor.1 {
        return Err(C1SavedImageControlError::CapacityMismatch);
    }
    if field.1 > LIMIT || attractor.1 > LIMIT { return Err(C1SavedImageControlError::Budget); }
    let capacities = field.1.checked_add(attractor.1).ok_or(C1SavedImageControlError::Overflow)?;
    if capacities > LIMIT { return Err(C1SavedImageControlError::Budget); }
    if field.0.get(..8) != Some(&b"C1FLD001"[..]) || attractor.0.get(..8) != Some(&b"C1ATM001"[..]) {
        return Err(C1SavedImageControlError::ImageHeader);
    }
    let sizes = output_sizes(field.0.len(), attractor.0.len())?;
    let field_end = HEADER_BYTES.checked_add(field.0.len()).ok_or(C1SavedImageControlError::Overflow)?;
    let mut header = [0u8; HEADER_BYTES];
    header[..8].copy_from_slice(b"C1SIC001");
    header[8..16].copy_from_slice(&7u64.to_le_bytes());
    // All fallible conversions finish before any caller output is changed.
    for (slot, value) in [cycle, field.0.len(), field.1, attractor.0.len(), attractor.1].into_iter().enumerate() {
        let word = u64::try_from(value).map_err(|_| C1SavedImageControlError::Overflow)?;
        let start = 16 + slot * 8;
        header[start..start + 8].copy_from_slice(&word.to_le_bytes());
    }
    Ok(Layout { sizes, header, field_end })
}

fn write_parts<'out>(cycle: usize, field: Parts<'_>, attractor: Parts<'_>,
    output: &'out mut [u8], identities: &'out mut [usize]) -> Result<C1AddressedSavedImageControls<'out>>
{
    let plan = layout(cycle, field, attractor)?;
    if output.len() != plan.sizes.bytes || identities.len() != plan.sizes.identity_words {
        return Err(C1SavedImageControlError::LengthMismatch);
    }
    output[HEADER_BYTES..plan.field_end].copy_from_slice(field.0);
    output[plan.field_end..].copy_from_slice(attractor.0);
    identities.copy_from_slice(&[field.2, attractor.2]);
    // Publication header last. Err still invalidates the whole caller output.
    output[..HEADER_BYTES].copy_from_slice(&plan.header);
    Ok(C1AddressedSavedImageControls { organism_cycle: cycle, bytes: output, identities })
}

fn plan<'a>(live: &Organism, root: &C1RootValueCheckpoint,
    field: &'a C1FieldImage, attractor: &'a C1AttractorImage)
    -> std::result::Result<Plan<'a>, C1RetainedError>
{
    let cycle = live.cycle;
    if !(93..=95).contains(&cycle) { return Err(C1RetainedError::SavedImageControls(C1SavedImageControlError::Cycle)); }
    root.current_fixed_bytes(live).map_err(C1RetainedError::RootValues)?;
    if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
    live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
    let field_live = live.field_heart.as_ref().ok_or(C1RetainedError::MissingField)?;
    let attractor_live = live.attractor_memory.as_ref().ok_or(C1RetainedError::MissingAttractorMemory)?;
    if cycle == 93 {
        field.matches_declared_values(field_live).map_err(C1RetainedError::FieldExport)?;
        attractor.matches_declared_values(attractor_live).map_err(C1RetainedError::Attractor)?;
    }
    let field = field.saved_control_parts();
    let attractor = attractor.saved_control_parts();
    let layout = layout(cycle, field, attractor).map_err(C1RetainedError::SavedImageControls)?;
    Ok(Plan { cycle, field, attractor, layout })
}

impl C1RetainedOriginal<'_> {
    pub(crate) fn current_saved_image_controls_sizes(&mut self) -> std::result::Result<C1SavedImageControlSizes, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        let plan = plan(&*self.live, &self.root_baseline, &self.field_image, &self.attractor_image)
            .map_err(|fault| observation.reject(fault))?;
        let sizes = plan.layout.sizes;
        observation.complete()?;
        Ok(sizes)
    }

    pub(crate) fn current_saved_image_controls_frame<'out>(&mut self, output: &'out mut [u8], identities: &'out mut [usize])
        -> std::result::Result<C1AddressedSavedImageControls<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let plan = plan(&*self.live, &self.root_baseline, &self.field_image, &self.attractor_image)
            .map_err(|fault| observation.reject(fault))?;
        let frame = write_parts(plan.cycle, plan.field, plan.attractor, output, identities)
            .map_err(|fault| observation.reject(C1RetainedError::SavedImageControls(fault)))?;
        observation.complete()?;
        Ok(frame)
    }
}

#[cfg(test)]
mod tests;
