//! Source-only C1 proposal: retain the original LIVE_RULE marker in one process.
//!
//! Not an Organism checkpoint, a deserializer, or a runtime admission decision.
//! The eventual closed C1 owner must validate the full checkpoint and preserve
//! the same live Organism's provenance slot while restoring all other state.
//! R0 stays live. Later branches rewind this slot in place. No marker is minted,
//! imported from a file, assigned to another slot, or exposed by this module.

use super::{
    FieldProvenanceStatus, FieldTransitionKind, FieldTransitionRecord, LiveFieldProvenance,
    RetentionEvidence, RuntimeFieldRuleBinding,
};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

mod controls;
pub(crate) use controls::{
    C1ProvenanceControlError, C1ProvenanceControlFrame, C1ProvenanceControlSizes,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ReplayError {
    PendingBirth,
    InFlight,
    MarkerAliased,
    MarkerChanged,
    SectionMismatch,
    ImageTooLarge,
    BaselineMismatch,
}

/// Value projection, never authority. All eight native fields are represented;
/// owner is represented by presence, while its actual identity remains live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Image {
    pending_first_birth: bool,
    owner_present: bool,
    origin: Option<RuntimeFieldRuleBinding>,
    expected: Option<RuntimeFieldRuleBinding>,
    latest: Option<FieldTransitionRecord>,
    fault: Option<FieldProvenanceStatus>,
    sequence: u64,
    in_flight: Option<u64>,
}

impl Image {
    fn read(state: &LiveFieldProvenance) -> Self {
        Self {
            pending_first_birth: state.pending_first_birth,
            owner_present: state.owner.is_some(),
            origin: state.origin,
            expected: state.expected,
            latest: state.latest,
            fault: state.fault,
            sequence: state.sequence,
            in_flight: state.in_flight,
        }
    }

    fn bytes(self) -> Result<Vec<u8>, C1ReplayError> {
        let mut out = b"polaris.c1.live-provenance.v1\0".to_vec();
        out.push(u8::from(self.pending_first_birth));
        out.push(u8::from(self.owner_present));
        append_binding(&mut out, self.origin);
        append_binding(&mut out, self.expected);
        match self.latest {
            None => out.push(0),
            Some(record) => {
                out.push(1);
                out.push(match record.kind {
                    FieldTransitionKind::NativeForward => 1,
                    FieldTransitionKind::NativeWarmup => 2,
                    FieldTransitionKind::NativeGated => 3,
                    FieldTransitionKind::MagnitudeRepair => 4,
                    FieldTransitionKind::RuleProposal => 5,
                    FieldTransitionKind::EngineeringApply => 6,
                });
                out.extend_from_slice(&record.before.0);
                out.extend_from_slice(&record.after.0);
                out.push(match record.retention {
                    RetentionEvidence::NotAssessed => 0,
                });
            }
        }
        match self.fault {
            None => out.push(0),
            Some(status) => {
                out.push(1);
                let (tag, reason) = match status {
                    FieldProvenanceStatus::Missing => (1, None),
                    FieldProvenanceStatus::Unbound => (2, None),
                    FieldProvenanceStatus::Unsupported(reason) => (3, Some(reason)),
                    FieldProvenanceStatus::Invalid(reason) => (4, Some(reason)),
                    FieldProvenanceStatus::UntrackedChange(reason) => (5, Some(reason)),
                    FieldProvenanceStatus::Current => (6, None),
                };
                out.push(tag);
                if let Some(reason) = reason {
                    let len =
                        u32::try_from(reason.len()).map_err(|_| C1ReplayError::ImageTooLarge)?;
                    out.extend_from_slice(&len.to_le_bytes());
                    out.extend_from_slice(reason.as_bytes());
                }
            }
        }
        out.extend_from_slice(&self.sequence.to_le_bytes());
        match self.in_flight {
            None => out.push(0),
            Some(sequence) => {
                out.push(1);
                out.extend_from_slice(&sequence.to_le_bytes());
            }
        }
        Ok(out)
    }
}

fn append_binding(out: &mut Vec<u8>, binding: Option<RuntimeFieldRuleBinding>) {
    match binding {
        None => out.push(0),
        Some(binding) => {
            out.push(1);
            out.extend_from_slice(&binding.0);
        }
    }
}

const CURRENT_IMAGE_LIMIT: usize = 200_000_000;
trait CurrentSink { fn put(&mut self, bytes: &[u8]) -> Result<(), C1ReplayError>; }
struct CurrentCount { bytes: usize }
impl CurrentSink for CurrentCount {
    fn put(&mut self, bytes: &[u8]) -> Result<(), C1ReplayError> {
        self.bytes = self.bytes.checked_add(bytes.len()).ok_or(C1ReplayError::ImageTooLarge)?;
        if self.bytes > CURRENT_IMAGE_LIMIT { return Err(C1ReplayError::ImageTooLarge); }
        Ok(())
    }
}
struct CurrentSlice<'out> { target: &'out mut [u8], cursor: usize }
impl CurrentSink for CurrentSlice<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<(), C1ReplayError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1ReplayError::ImageTooLarge)?;
        self.target.get_mut(self.cursor..end).ok_or(C1ReplayError::SectionMismatch)?.copy_from_slice(bytes);
        self.cursor = end; Ok(())
    }
}
fn current_binding(binding: Option<RuntimeFieldRuleBinding>, sink: &mut impl CurrentSink)
    -> Result<(), C1ReplayError>
{
    match binding {
        None => sink.put(&[0]),
        Some(binding) => { sink.put(&[1])?; sink.put(&binding.0) },
    }
}
fn emit_current_image(image: Image, sink: &mut impl CurrentSink) -> Result<(), C1ReplayError> {
    sink.put(b"polaris.c1.live-provenance.v1\0")?;
    sink.put(&[u8::from(image.pending_first_birth), u8::from(image.owner_present)])?;
    current_binding(image.origin, sink)?; current_binding(image.expected, sink)?;
    match image.latest {
        None => sink.put(&[0])?,
        Some(record) => {
            sink.put(&[1, match record.kind {
                FieldTransitionKind::NativeForward => 1, FieldTransitionKind::NativeWarmup => 2,
                FieldTransitionKind::NativeGated => 3, FieldTransitionKind::MagnitudeRepair => 4,
                FieldTransitionKind::RuleProposal => 5, FieldTransitionKind::EngineeringApply => 6,
            }])?;
            sink.put(&record.before.0)?; sink.put(&record.after.0)?;
            sink.put(&[match record.retention { RetentionEvidence::NotAssessed => 0 }])?;
        },
    }
    match image.fault {
        None => sink.put(&[0])?,
        Some(status) => {
            sink.put(&[1])?;
            let (tag, reason) = match status {
                FieldProvenanceStatus::Missing => (1, None),
                FieldProvenanceStatus::Unbound => (2, None),
                FieldProvenanceStatus::Unsupported(reason) => (3, Some(reason)),
                FieldProvenanceStatus::Invalid(reason) => (4, Some(reason)),
                FieldProvenanceStatus::UntrackedChange(reason) => (5, Some(reason)),
                FieldProvenanceStatus::Current => (6, None),
            };
            sink.put(&[tag])?;
            if let Some(reason) = reason {
                let length = u32::try_from(reason.len()).map_err(|_| C1ReplayError::ImageTooLarge)?;
                sink.put(&length.to_le_bytes())?; sink.put(reason.as_bytes())?;
            }
        },
    }
    sink.put(&image.sequence.to_le_bytes())?;
    match image.in_flight {
        None => sink.put(&[0]),
        Some(sequence) => { sink.put(&[1])?; sink.put(&sequence.to_le_bytes()) },
    }
}

struct SavedCompare<'a> { expected: &'a [u8], cursor: usize }
impl CurrentSink for SavedCompare<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<(), C1ReplayError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1ReplayError::ImageTooLarge)?;
        if self.expected.get(self.cursor..end) != Some(bytes) {
            return Err(C1ReplayError::SectionMismatch);
        }
        self.cursor = end;
        Ok(())
    }
}

fn match_saved_image(image: Image, checkpoint_section: &[u8]) -> Result<(), C1ReplayError> {
    let mut count = CurrentCount { bytes: 0 };
    emit_current_image(image, &mut count)?;
    if checkpoint_section.len() != count.bytes { return Err(C1ReplayError::SectionMismatch); }
    let mut compare = SavedCompare { expected: checkpoint_section, cursor: 0 };
    emit_current_image(image, &mut compare)?;
    if compare.cursor != compare.expected.len() { return Err(C1ReplayError::SectionMismatch); }
    Ok(())
}

/// Private immutable same-process anchor. No Clone, serde, Default, constructor
/// from bytes, or owner getter. Rc phantom prevents Send/Sync of this handle.
pub(crate) struct C1ReplayAnchor {
    marker: Option<Arc<()>>,
    image: Image,
    _single_thread: PhantomData<Rc<()>>,
}

impl LiveFieldProvenance {
    /// Snapshot without observe(): reading must not latch a new fault.
    pub(crate) fn c1_capture_anchor(&self) -> Result<C1ReplayAnchor, C1ReplayError> {
        if self.pending_first_birth {
            return Err(C1ReplayError::PendingBirth);
        }
        if self.in_flight.is_some() {
            return Err(C1ReplayError::InFlight);
        }
        if let Some(owner) = &self.owner {
            // An outstanding native transition token or prior anchor is not a
            // closed C93 boundary. Weak aliases are disallowed as well.
            if Arc::strong_count(owner) != 1 || Arc::weak_count(owner) != 0 {
                return Err(C1ReplayError::MarkerAliased);
            }
        }
        Ok(C1ReplayAnchor {
            marker: self.owner.clone(),
            image: Image::read(self),
            _single_thread: PhantomData,
        })
    }
}

/// Holds the original anchor and a particular exclusively borrowed native slot.
/// None/None is only a value check here; the retained Organism chooses the slot.
pub(crate) struct C1BoundProvenanceRewind<'anchor, 'target> {
    anchor: &'anchor C1ReplayAnchor,
    target: &'target mut LiveFieldProvenance,
}

impl C1ReplayAnchor {
    fn inspect_current(&self, target: &LiveFieldProvenance) -> Result<Image, C1ReplayError> {
        if target.pending_first_birth { return Err(C1ReplayError::PendingBirth); }
        if target.in_flight.is_some() { return Err(C1ReplayError::InFlight); }
        match (&self.marker, &target.owner) {
            (None, None) => {},
            (Some(marker), Some(owner)) if Arc::ptr_eq(marker, owner) => {
                if Arc::strong_count(owner) != 2 || Arc::weak_count(owner) != 0 {
                    return Err(C1ReplayError::MarkerAliased);
                }
            },
            _ => return Err(C1ReplayError::MarkerChanged),
        }
        Ok(Image::read(target))
    }

    pub(crate) fn current_image_bytes(&self, target: &LiveFieldProvenance) -> Result<usize, C1ReplayError> {
        let image = self.inspect_current(target)?;
        let mut count = CurrentCount { bytes: 0 };
        emit_current_image(image, &mut count)?; Ok(count.bytes)
    }

    pub(crate) fn current_image_into(&self, target: &LiveFieldProvenance, output: &mut [u8])
        -> Result<(), C1ReplayError>
    {
        let image = self.inspect_current(target)?;
        let mut count = CurrentCount { bytes: 0 }; emit_current_image(image, &mut count)?;
        if output.len() != count.bytes { return Err(C1ReplayError::SectionMismatch); }
        let mut sink = CurrentSlice { target: output, cursor: 0 };
        emit_current_image(image, &mut sink)?;
        if sink.cursor != sink.target.len() { return Err(C1ReplayError::SectionMismatch); }
        Ok(())
    }

    /// Value bytes cannot recreate this retained same-process anchor.
    pub(crate) fn canonical_bytes(&self) -> Result<Vec<u8>, C1ReplayError> {
        self.image.bytes()
    }

    /// Pure observation of the original marker and all declared live values.
    /// None/None proves only values; the retained owner chooses the native slot.
    /// Failure here does not latch: the common observation guard owns that duty.
    pub(crate) fn matches_declared_values(
        &self, target: &LiveFieldProvenance,
    ) -> Result<(), C1ReplayError> {
        if target.pending_first_birth { return Err(C1ReplayError::PendingBirth); }
        if target.in_flight.is_some() { return Err(C1ReplayError::InFlight); }
        match (&self.marker, &target.owner) {
            (None, None) => {}
            (Some(marker), Some(owner)) if Arc::ptr_eq(marker, owner) => {
                if Arc::strong_count(owner) != 2 || Arc::weak_count(owner) != 0 {
                    return Err(C1ReplayError::MarkerAliased);
                }
            }
            _ => return Err(C1ReplayError::MarkerChanged),
        }
        if Image::read(target) != self.image { return Err(C1ReplayError::BaselineMismatch); }
        Ok(())
    }

    /// Validate without writes and keep both lifetimes until commit or drop.
    /// Full checkpoint/build/input validation remains the outer controller's job.
    pub(crate) fn prepare_rewind<'anchor, 'target>(
        &'anchor self,
        target: &'target mut LiveFieldProvenance,
        checkpoint_section: &[u8],
    ) -> Result<C1BoundProvenanceRewind<'anchor, 'target>, C1ReplayError> {
        match_saved_image(self.image, checkpoint_section)?;
        if target.pending_first_birth { return Err(C1ReplayError::PendingBirth); }
        if target.in_flight.is_some() { return Err(C1ReplayError::InFlight); }
        match (&self.marker, &target.owner) {
            (None, None) => {}
            (Some(marker), Some(owner)) if Arc::ptr_eq(marker, owner) => {
                if Arc::strong_count(owner) != 2 || Arc::weak_count(owner) != 0 {
                    return Err(C1ReplayError::MarkerAliased);
                }
            }
            _ => return Err(C1ReplayError::MarkerChanged),
        }
        Ok(C1BoundProvenanceRewind { anchor: self, target })
    }

    /// Low-level compatibility path; never a full checkpoint or identity verdict.
    pub(crate) fn rewind_in_place(
        &self, target: &mut LiveFieldProvenance, checkpoint_section: &[u8],
    ) -> Result<(), C1ReplayError> {
        self.prepare_rewind(target, checkpoint_section)?.commit();
        Ok(())
    }
}

impl C1BoundProvenanceRewind<'_, '_> {
    /// Seven Copy-value writes. No owner assignment, allocation or fallible step.
    pub(crate) fn commit(self) {
        self.target.pending_first_birth = self.anchor.image.pending_first_birth;
        self.target.origin = self.anchor.image.origin;
        self.target.expected = self.anchor.image.expected;
        self.target.latest = self.anchor.image.latest;
        self.target.fault = self.anchor.image.fault;
        self.target.sequence = self.anchor.image.sequence;
        self.target.in_flight = self.anchor.image.in_flight;
    }
}

#[cfg(test)]
mod tests;
