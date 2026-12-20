//! Conservative C1 admission for the selected primary text side channel.
//! This is a read-only gate, not a codec, source permit or complete IO closure.
use super::Organism;
use crate::field_cognition::{FieldPerceptSources, HeardPerceptSource};
use ndarray::Array1;
use std::collections::VecDeque;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SideInputFault {
    PendingHeardText,
    PendingReafferenceText,
    QueuedCausalProbe,
    UninitializedCausalCache,
    EnabledCausalProbe,
    PrimaryText,
    PrimarySources,
}

/// Some("") is still a pending input. A dormant nonempty queue is unsupported,
/// even if another action gate would currently prevent its consumption.
/// No values, storage, queue order, cache initialization or environment change.
fn validate_pending_inputs(
    heard: &Option<String>,
    feedback: &Option<String>,
    queue: &VecDeque<String>,
    enabled: &OnceLock<bool>,
) -> Result<(), C1SideInputFault> {
    if heard.is_some() {
        return Err(C1SideInputFault::PendingHeardText);
    }
    if feedback.is_some() {
        return Err(C1SideInputFault::PendingReafferenceText);
    }
    if !queue.is_empty() {
        return Err(C1SideInputFault::QueuedCausalProbe);
    }
    match enabled.get().copied() {
        None => Err(C1SideInputFault::UninitializedCausalCache),
        Some(true) => Err(C1SideInputFault::EnabledCausalProbe),
        Some(false) => Ok(()),
    }
}

impl Organism {
    /// These fields are observed, never repaired or consumed. A failure can
    /// occur after earlier cycle work; the future attempt owner must retain cost
    /// and terminate the whole attempt. This method implements no retry ledger.
    pub(super) fn c1_validate_side_inputs(&self) -> Result<(), C1SideInputFault> {
        validate_pending_inputs(
            &self.pending_heard_text,
            &self.pending_effector_feedback_text,
            &self.causal_probe_queue,
            &super::CAUSAL_STIM_ENABLED_CACHE,
        )
    }
}

/// Defence at the actual C1 primary entry, before owner transition or RNG use.
/// The separate task-bank check still owns validation of the main input bytes.
pub(super) fn validate_primary_side_input(
    text_input: Option<&Array1<f32>>,
    sources: FieldPerceptSources,
) -> Result<(), C1SideInputFault> {
    if text_input.is_some() {
        return Err(C1SideInputFault::PrimaryText);
    }
    let FieldPerceptSources { heard, reafferent, text_blended } = sources;
    if heard != HeardPerceptSource::None || reafferent || text_blended {
        return Err(C1SideInputFault::PrimarySources);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
