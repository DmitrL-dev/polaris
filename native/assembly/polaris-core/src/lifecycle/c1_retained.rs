//! Retain the original Organism and its history route by exclusive ownership.
//! Source-only addressed preparation: no executable C1 runner or full checkpoint.
//! The wrapper exposes no mutable native reference, callback, Deref or route.
use super::Organism;
use super::c1_config::{self, C1ConfigFault, C1ConfigPhase};
use super::c1_environment::C1EnvironmentFault;
use crate::continuity_engine::c1_checkpoint::{self as continuity_checkpoint,
    C1BoundContinuityRestore, C1ContinuityCheckpoint, C1ContinuityFault};
use crate::goal_directed::c1_checkpoint::{self as hippocampus_checkpoint,
    C1BoundHippocampusRestore, C1HippocampusCheckpoint, C1HippocampusFault};
use crate::self_mod::c1_checkpoint::{self as self_mod_checkpoint,
    C1BoundSelfModRestore, C1SelfModCheckpoint, C1SelfModFault};
use crate::compression_efficiency::c1_checkpoint::{self as cep_checkpoint,
    C1BoundCepRestore, C1CepCheckpoint, C1CepFault};
use crate::bequest::c1_checkpoint::{self as bequest_checkpoint,
    C1BoundBequestRestore, C1BequestCheckpoint, C1BequestFault};
use super::c1_eureka::{self as eureka_checkpoint,
    C1BoundEurekaRestore, C1EurekaCheckpoint, C1EurekaFault};
use crate::meiosis_gate::c1_checkpoint::{self as meiosis_checkpoint,
    C1BoundMeiosisRestore, C1MeiosisCheckpoint, C1MeiosisFault};
use crate::immune_system::c1_checkpoint::{self as immune_checkpoint,
    C1BoundImmuneRestore, C1ImmuneCheckpoint, C1ImmuneFault};
use crate::metacog::c1_checkpoint::{self as metacog_checkpoint,
    C1BoundMetaCogRestore, C1MetaCogCheckpoint, C1MetaCogFault};
use crate::hypothalamus::c1_checkpoint::{self as hypothalamus_checkpoint,
    C1BoundHypothalamusRestore, C1HypothalamusCheckpoint, C1HypothalamusFault};
#[cfg(feature = "c1-cell-transaction-v1")]
use crate::autobiography::c1_checkpoint::{self as autobiography_checkpoint,
    C1BoundAutobiographyRestore, C1AutobiographyCheckpoint, C1AutobiographyFault};
use crate::cell::c1_accuracy::{
    C1AccuracyRoute, C1BoundAccuracyRewind, C1AccuracyFault,
    IMAGE_BYTES as ACCURACY_IMAGE_BYTES, PREPARE_SCRATCH_BYTES as ACCURACY_PREPARE_SCRATCH_BYTES,
};
#[cfg(feature = "c1-cell-transaction-v1")]
use crate::cell::c1_transaction::{self, C1BoundCellRestore, C1CellCheckpoint,
    C1CellFault, C1CellSections, C1CellCurrentValues};
#[cfg(feature = "c1-metabolism-checkpoint-v1")]
use crate::metabolism::c1_checkpoint::{self as metabolism_checkpoint,
    C1BoundMetabolismRestore, C1MetabolismCheckpoint, C1MetabolismFault};
use crate::attractor_memory::c1_checkpoint::{C1AttractorCheckpointError, C1AttractorImage};
use crate::attractor_memory::c1_checkpoint::restore::C1BoundAttractorRestore;
use crate::deep_thinking::c1_history::route::{
    C1BoundManagerRouteRewind, C1HistoryRoute, C1HistoryRouteFault,
};
use crate::deep_thinking::c1_active::{C1ActiveCheckpoint, C1ActiveFault};
use crate::field_cognition::c1_checkpoint::{C1FieldExportError, C1FieldImage};
use crate::field_cognition::c1_checkpoint::restore::{
    C1BoundFieldRestore, C1FieldRestoreError,
};
use crate::live_field_provenance::c1_replay::{
    C1BoundProvenanceRewind, C1ReplayAnchor, C1ReplayError,
};
use crate::live_field_provenance::c1_replay::{
    C1ProvenanceControlError, C1ProvenanceControlFrame, C1ProvenanceControlSizes,
};

mod saved_images;
mod capture_owner;
pub(crate) use capture_owner::{C1C93Owner, C1CaptureOwnerFault, C1CaptureOwnerSnapshot, C1CapturePhase};
#[cfg(unix)]
mod source_host;
#[cfg(unix)]
pub(crate) use source_host::{run_source_prefix, C1StartedC93, C1SourceFault, C1SourceSnapshot};
#[cfg(unix)]
pub(crate) use source_host::{C1C93Grants, C1C93TransitionFault, C1C93TransitionSnapshot, C1HeldCapture};
pub(crate) use saved_images::{C1SavedImageControlSizes, C1AddressedSavedImageControls, C1SavedImageControlError};
mod provenance_controls;
pub(crate) use provenance_controls::C1AddressedProvenanceControls;
mod preparation;
mod suffix_entry;
use preparation::{C1Preparation, C1RearmLeaf, C1RetainedState};
pub(crate) use preparation::{C1RetainedControlPhase, C1RetainedControlSnapshot};
pub(in crate::lifecycle) use preparation::C1SuffixPermit;
#[cfg(all(feature = "c1-cell-transaction-v1",
    feature = "c1-metabolism-checkpoint-v1", feature = "c1-feedback-checkpoint-v1",
    feature = "c1-sleep-checkpoint-v1", feature = "c1-sleep-writer-fence-v1",
    feature = "c1-astrocyte-checkpoint-v1"))]
mod readback;
#[cfg(all(feature = "c1-cell-transaction-v1",
    feature = "c1-metabolism-checkpoint-v1", feature = "c1-feedback-checkpoint-v1",
    feature = "c1-sleep-checkpoint-v1", feature = "c1-sleep-writer-fence-v1",
    feature = "c1-astrocyte-checkpoint-v1"))]
pub(crate) use readback::{C1PendingReadback, C1ReadbackGrants, C1AddressedSubset};
mod root_values;
use root_values::{C1BoundRootValues, C1RootValueCheckpoint, C1RootValueFault};
#[cfg(feature = "c1-feedback-checkpoint-v1")]
mod feedback;
#[cfg(feature = "c1-feedback-checkpoint-v1")]
use feedback::{C1BoundFeedbackRestore, C1FeedbackCheckpoint, C1FeedbackFault};
#[cfg(all(feature = "c1-sleep-checkpoint-v1", not(feature = "c1-sleep-writer-fence-v1")))]
mod sleep;
#[cfg(feature = "c1-sleep-writer-fence-v1")]
use crate::sleep_glymphatic::c1_checkpoint as sleep;
#[cfg(feature = "c1-sleep-checkpoint-v1")]
use sleep::{C1BoundSleepRestore, C1SleepCheckpoint, C1SleepFault};
#[cfg(feature = "c1-sleep-writer-fence-v1")]
use sleep::{C1SleepControlError, C1SleepControlFrame, C1SleepControlSizes};
#[cfg(feature = "c1-sleep-writer-fence-v1")]
mod sleep_controls;
#[cfg(feature = "c1-sleep-writer-fence-v1")]
pub(crate) use sleep_controls::C1AddressedSleepControls;
#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
use crate::astrocyte_gate::c1_checkpoint::{self as astro_checkpoint,
    C1AstroPairCheckpoint, C1BoundAstroRestore, C1AstroFault};
#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
use crate::astrocyte_gate::c1_checkpoint::{C1AstroControlFrame, C1AstroControlSizes};
#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
mod astro_controls;
#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
pub(crate) use astro_controls::C1AddressedAstroControls;

use crate::deep_thinking::c1_checkpoint::{C1DeepControlError, C1DeepControlSizes, C1DeepControlFrame};

/// Declared History/Active checkpoint controls, not a full-state frame or permit.
pub(crate) struct C1AddressedDeepControls<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) history: C1DeepControlFrame<'out>,
    pub(crate) active: C1DeepControlFrame<'out>,
}

fn plan_deep_controls(live: &Organism, root: &C1RootValueCheckpoint,
    history: &C1HistoryRoute, active: &C1ActiveCheckpoint, expected_ordinal: usize)
    -> Result<(usize, C1DeepControlSizes, C1DeepControlSizes, C1DeepControlSizes), C1RetainedError>
{
    let cycle = live.cycle;
    root.current_fixed_bytes(live).map_err(C1RetainedError::RootValues)?;
    if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
    live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
    let manager = live.deep_thinking.as_ref().ok_or(C1RetainedError::MissingDeepThinking)?;
    let h = history.current_control_sizes(manager, cycle, expected_ordinal).map_err(C1RetainedError::DeepControls)?;
    let a = active.current_control_sizes(manager, cycle).map_err(C1RetainedError::DeepControls)?;
    let total = h.checked_add(a).map_err(|fault| C1RetainedError::DeepControls(fault.into()))?;
    Ok((cycle, h, a, total))
}

const MAX_IMAGE_GRANTS: usize = 200_000_000;
const MAX_HEAP_GRANTS: usize = 500_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1RetainedError {
    Config(C1ConfigFault),
    WrongCaptureCycle,
    WrongRestoreCycle,
    CurrentFixedCycle,
    CurrentRemainingCycle,
    CurrentRemainingLength,
    MissingField,
    MissingAttractorMemory,
    MissingDeepThinking,
    ComponentGrants,
    ActionSessionPresent,
    ClockSectionMismatch,
    Environment(C1EnvironmentFault),
    FieldExport(C1FieldExportError),
    FieldRestore(C1FieldRestoreError),
    Attractor(C1AttractorCheckpointError),
    Provenance(C1ReplayError),
    ProvenanceControls(C1ProvenanceControlError),
    History(C1HistoryRouteFault),
    SavedImageControls(C1SavedImageControlError),
    DeepControls(C1DeepControlError),
    Active(C1ActiveFault),
    RootValues(C1RootValueFault),
    Continuity(C1ContinuityFault),
    Hippocampus(C1HippocampusFault),
    SelfMod(C1SelfModFault),
    Eureka(C1EurekaFault),
    Cep(C1CepFault),
    Bequest(C1BequestFault),
    Meiosis(C1MeiosisFault),
    Immune(C1ImmuneFault),
    MetaCog(C1MetaCogFault),
    Hypothalamus(C1HypothalamusFault),
    #[cfg(feature = "c1-cell-transaction-v1")]
    Autobiography(C1AutobiographyFault),
    Accuracy(C1AccuracyFault),
    #[cfg(feature = "c1-cell-transaction-v1")]
    Cell(C1CellFault),
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    Metabolism(C1MetabolismFault),
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    Feedback(C1FeedbackFault),
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    Sleep(C1SleepFault),
    #[cfg(feature = "c1-sleep-writer-fence-v1")]
    SleepControls(C1SleepControlError),
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    Astro(C1AstroFault),
    Phase,
    AbandonedPrepare,
    AbandonedBinding,
    InterruptedCommit,
    InterruptedObservation,
    InterruptedRearm,
    InterruptedSuffix,
    InterruptedReadback,
    IncompleteReadback,
    ReadbackBoundary,
    ReadbackAllocation,
    ReadbackLayout,
    InputReadback(crate::sensory_cortex::c1_inputs::C1FrozenInputFault),
    InputAssignment(crate::sensory_cortex::c1_inputs::C1FrozenInputFault),
    SensorBranch(crate::substrate_sensor::c1_replay::C1SensorFault),
    RouteFrame(crate::c1_replay_rng::route_frame::C1RouteFrameFault),
    PrimaryReadback(crate::c1_replay_rng::native::C1PrimaryReadbackFault),
    DeepJournal(crate::deep_thinking::c1_journal::C1DeepThinkingFault),
    AttractorJournal(crate::attractor_memory::c1_journal::C1AttractorFault),
    SuffixCycleMismatch,
    SuffixEntryOrder,
    ReplayOrdinalMismatch,
}

/// Current addressed fixed values only. Owned data, not a permit, restore
/// image authority or full C94/C95 readback/sham receipt. No wire/ABI claim.
pub(crate) struct C1AddressedFixedFrame {
    pub(crate) organism_cycle: usize,
    pub(crate) root: [u8; root_values::IMAGE_BYTES],
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    pub(crate) metabolism: [u8; metabolism_checkpoint::IMAGE_BYTES],
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    pub(crate) feedback: [u8; feedback::IMAGE_BYTES],
}

/// Current Continuity values, saved baseline and resource metadata. The one
/// original-slot identity is not part of canonical value bytes or a permit.
pub(crate) struct C1AddressedContinuityFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current Hippocampus values, saved baseline and resource metadata. The one
/// original-slot identity is not part of canonical value bytes or a permit.
pub(crate) struct C1AddressedHippocampusFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current SelfMod values, saved baseline and resource metadata. The one
/// original-slot identity is not part of canonical value bytes or a permit.
pub(crate) struct C1AddressedSelfModFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current/saved CEP values and resource header; one original-slot identity.
pub(crate) struct C1AddressedCepFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current/saved Bequest; three owner and three per-key identity witnesses.
pub(crate) struct C1AddressedBequestFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current/saved pair and resource header; three original root-slot identities.
pub(crate) struct C1AddressedEurekaFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

pub(crate) struct C1AddressedMeiosisFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

pub(crate) struct C1AddressedImmuneFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current MetaCog values, saved baseline and resource metadata. Variable
/// original-owner/retained-observer identities are separate from canonical bytes.
pub(crate) struct C1AddressedMetaCogFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

pub(crate) struct C1AddressedHypothalamusFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Current Autobiography values, saved baseline and resource metadata. The one
/// original-slot identity is not part of canonical value bytes or a permit.
#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) struct C1AddressedAutobiographyFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bytes: &'out [u8],
    pub(crate) identities: &'out [usize],
}

/// Caller-owned declared Cell bytes and its raw common five-field snapshot.
/// Neither this frame nor its root cycle is native-cycle/restore authority.
#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) struct C1AddressedCellFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) cell: C1CellCurrentValues<'out>,
}

/// Same-process identity observations are separate from canonical control bytes.
#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) struct C1AddressedBpttControlFrame<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) bptt: crate::cell::c1_bptt::C1BpttControlFrame<'out>,
}

/// Addressed declared persistent Cell controls; not a whole-state wire or permit.
#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) struct C1AddressedCellControls<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) cell: crate::cell::c1_transaction::C1CellCurrentControls<'out>,
}

/// Declared current values only; not a canonical full-state image or permit.
#[cfg(feature = "c1-sleep-writer-fence-v1")]
pub(crate) struct C1AddressedRemainingValues<'out> {
    pub(crate) organism_cycle: usize,
    pub(crate) field: &'out [u8],
    pub(crate) attractor: &'out [u8],
    pub(crate) provenance: &'out [u8],
    pub(crate) history: &'out [u8],
    pub(crate) sleep: &'out [u8],
    pub(crate) clock: &'out [u8],
}

#[cfg(feature = "c1-sleep-writer-fence-v1")]
struct RemainingPlan { lengths: [usize; 6], cycle: usize, clock: [u8; 24] }
#[cfg(feature = "c1-sleep-writer-fence-v1")]
impl RemainingPlan {
    fn total(&self) -> Result<usize, C1RetainedError> {
        let mut total = 0usize;
        for length in self.lengths {
            total = total.checked_add(length).ok_or(C1RetainedError::CurrentRemainingLength)?;
            if total > MAX_IMAGE_GRANTS { return Err(C1RetainedError::CurrentRemainingLength); }
        }
        Ok(total)
    }
}

/// Disjoint projections allow the common State loan to stay live throughout.
#[cfg(feature = "c1-sleep-writer-fence-v1")]
fn plan_remaining_values(live: &Organism, root: &C1RootValueCheckpoint,
    history: &C1HistoryRoute, anchor: &C1ReplayAnchor, sleep: &C1SleepCheckpoint,
    expected_ordinal: usize) -> Result<RemainingPlan, C1RetainedError>
{
    let cycle = live.cycle;
    if !(93..=95).contains(&cycle) { return Err(C1RetainedError::CurrentRemainingCycle); }
    root.current_fixed_bytes(live).map_err(C1RetainedError::RootValues)?;
    if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
    live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
    let field = live.field_heart.as_ref().ok_or(C1RetainedError::MissingField)?;
    let memory = live.attractor_memory.as_ref().ok_or(C1RetainedError::MissingAttractorMemory)?;
    let manager = live.deep_thinking.as_ref().ok_or(C1RetainedError::MissingDeepThinking)?;
    let field = C1FieldImage::current_image_bytes(field).map_err(C1RetainedError::FieldExport)?;
    let attractor = C1AttractorImage::current_image_bytes(memory).map_err(C1RetainedError::Attractor)?;
    let provenance = anchor.current_image_bytes(&live.field_rule_provenance).map_err(C1RetainedError::Provenance)?;
    let history = history.current_image_bytes(manager, cycle, expected_ordinal).map_err(C1RetainedError::History)?;
    let sleep = sleep.current_image_bytes(&live.sleep_cycle, &live.last_metabolism_state, cycle)
        .map_err(C1RetainedError::Sleep)?;
    let clock = live.c1_clock_image().map_err(C1RetainedError::Environment)?;
    let plan = RemainingPlan { lengths: [field, attractor, provenance, history, sleep, 24], cycle, clock };
    plan.total()?;
    Ok(plan)
}

/// Conservative allocations from the outer controller's remaining budget.
/// These values are not an authority, a ledger or a global RSS guard.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C1SectionGrants {
    pub(crate) field: usize,
    pub(crate) attractor: usize,
}

impl C1SectionGrants {
    fn checked_total(&self, ceiling: usize) -> Result<usize, C1RetainedError> {
        bounded_sum(self.field, self.attractor, ceiling)
    }
}

/// Reserve image buffers, the complete inline owner (including its route), and
/// retained evicted-window heap together. The history image, retained-window
/// allowance and route inline storage also share the checkpoint ceiling.
/// Inline route storage is counted once within each separate ceiling. Native
/// organism memory, allocator overhead and stack remain outer-controller costs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C1CaptureGrants {
    pub(crate) images: C1SectionGrants,
    pub(crate) owner_inline: usize,
    pub(crate) history_retained_heap: usize,
    pub(crate) history_image_heap: usize,
    pub(crate) active_copy_heap: usize,
    pub(crate) continuity_copy_heap: usize,
    pub(crate) hippocampus_copy_heap: usize,
    pub(crate) self_mod_copy_heap: usize,
    pub(crate) metacog_copy_heap: usize,
    pub(crate) hypothalamus_copy_heap: usize,
    pub(crate) immune_copy_heap: usize,
    pub(crate) meiosis_copy_heap: usize,
    pub(crate) eureka_copy_heap: usize,
    pub(crate) cep_copy_heap: usize,
    pub(crate) bequest_copy_heap: usize,
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) autobiography_copy_heap: usize,
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) cell_copy_heap: usize,
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    pub(crate) sleep_copy_heap: usize,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) astro_copy_heap: usize,
}

impl C1CaptureGrants {
    fn autobiography_heap(&self) -> usize {
        #[cfg(feature = "c1-cell-transaction-v1")]
        { self.autobiography_copy_heap }
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        { 0 }
    }
    fn astro_heap(&self) -> usize {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        { self.astro_copy_heap }
        #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
        { 0 }
    }
    fn astro_checkpoint_reservation(&self) -> Result<usize, C1RetainedError> {
        bounded_sum(self.astro_heap(), astro_checkpoint_inline_bytes(), MAX_IMAGE_GRANTS)
    }
    fn sleep_heap(&self) -> usize {
        #[cfg(feature = "c1-sleep-checkpoint-v1")]
        { self.sleep_copy_heap }
        #[cfg(not(feature = "c1-sleep-checkpoint-v1"))]
        { 0 }
    }
    fn cell_heap(&self) -> usize {
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        { 0 }
        #[cfg(feature = "c1-cell-transaction-v1")]
        { self.cell_copy_heap }
    }
    fn cell_checkpoint_reservation(&self) -> Result<usize, C1RetainedError> {
        bounded_sum(self.cell_heap(), checkpoint_component_inline_bytes()?, MAX_IMAGE_GRANTS)
    }
    fn reservation(&self) -> Result<usize, C1RetainedError> {
        if self.owner_inline < std::mem::size_of::<C1RetainedOriginal<'static>>() {
            return Err(C1RetainedError::ComponentGrants);
        }
        let images = self.images.checked_total(MAX_IMAGE_GRANTS)?;
        // Both the immutable wire image and retained owned history participate
        // in rewind, so reserve them under the same checkpoint ceiling.
        let history_heap = bounded_sum(self.history_image_heap, self.history_retained_heap, MAX_IMAGE_GRANTS)?;
        let history_checkpoint = bounded_sum(history_heap, std::mem::size_of::<C1HistoryRoute>(), MAX_IMAGE_GRANTS)?;
        let image_and_history = bounded_sum(images, history_checkpoint, MAX_IMAGE_GRANTS)?;
        // The retained typed map is checkpoint storage too. Conservatively
        // charge its entire copy-peak grant against the local 200 MB subtotal.
        let image_and_active = bounded_sum(image_and_history, self.active_copy_heap, MAX_IMAGE_GRANTS)?;
        // The typed root baseline is checkpoint storage too. Its inline bytes
        // are already inside owner_inline for the separate whole-owner ceiling.
        let image_active_root = bounded_sum(image_and_active, std::mem::size_of::<C1RootValueCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let image_active_root_metabolism = bounded_sum(image_active_root, metabolism_checkpoint_inline_bytes(), MAX_IMAGE_GRANTS)?;
        let image_active_root_feedback = bounded_sum(image_active_root_metabolism, feedback_checkpoint_inline_bytes(), MAX_IMAGE_GRANTS)?;
        let with_sleep_inline = bounded_sum(image_active_root_feedback, sleep_checkpoint_inline_bytes(), MAX_IMAGE_GRANTS)?;
        let with_sleep_heap = bounded_sum(with_sleep_inline, self.sleep_heap(), MAX_IMAGE_GRANTS)?;
        let with_cell_checkpoint = bounded_sum(with_sleep_heap, self.cell_checkpoint_reservation()?, MAX_IMAGE_GRANTS)?;
        let with_astro_checkpoint = bounded_sum(with_cell_checkpoint, self.astro_checkpoint_reservation()?, MAX_IMAGE_GRANTS)?;
        let continuity_checkpoint = bounded_sum(self.continuity_copy_heap,
            std::mem::size_of::<C1ContinuityCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_continuity = bounded_sum(with_astro_checkpoint, continuity_checkpoint, MAX_IMAGE_GRANTS)?;
        let hippocampus_checkpoint = bounded_sum(self.hippocampus_copy_heap,
            std::mem::size_of::<C1HippocampusCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_hippocampus = bounded_sum(with_continuity, hippocampus_checkpoint, MAX_IMAGE_GRANTS)?;
        let self_mod_checkpoint = bounded_sum(self.self_mod_copy_heap,
            std::mem::size_of::<C1SelfModCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_hippocampus, self_mod_checkpoint, MAX_IMAGE_GRANTS)?;
        let eureka_checkpoint = bounded_sum(self.eureka_copy_heap, std::mem::size_of::<C1EurekaCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, eureka_checkpoint, MAX_IMAGE_GRANTS)?;
        let cep_checkpoint = bounded_sum(self.cep_copy_heap, std::mem::size_of::<C1CepCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, cep_checkpoint, MAX_IMAGE_GRANTS)?;
        let bequest_checkpoint = bounded_sum(self.bequest_copy_heap, std::mem::size_of::<C1BequestCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, bequest_checkpoint, MAX_IMAGE_GRANTS)?;
        let meiosis_checkpoint = bounded_sum(self.meiosis_copy_heap, std::mem::size_of::<C1MeiosisCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, meiosis_checkpoint, MAX_IMAGE_GRANTS)?;
        let immune_checkpoint = bounded_sum(self.immune_copy_heap, std::mem::size_of::<C1ImmuneCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, immune_checkpoint, MAX_IMAGE_GRANTS)?;
        let metacog_checkpoint = bounded_sum(self.metacog_copy_heap, std::mem::size_of::<C1MetaCogCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, metacog_checkpoint, MAX_IMAGE_GRANTS)?;
        let hypothalamus_checkpoint = bounded_sum(self.hypothalamus_copy_heap, std::mem::size_of::<C1HypothalamusCheckpoint>(), MAX_IMAGE_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, hypothalamus_checkpoint, MAX_IMAGE_GRANTS)?;
        let autobiography_checkpoint = bounded_sum(self.autobiography_heap(), autobiography_checkpoint_inline_bytes(), MAX_IMAGE_GRANTS)?;
        bounded_sum(with_self_mod, autobiography_checkpoint, MAX_IMAGE_GRANTS)?;
        let owner = bounded_sum(self.owner_inline, self.history_retained_heap, MAX_HEAP_GRANTS)?;
        let owner_and_history_image = bounded_sum(owner, self.history_image_heap, MAX_HEAP_GRANTS)?;
        let captured = bounded_sum(images, owner_and_history_image, MAX_HEAP_GRANTS)?;
        let active = bounded_sum(captured, self.active_copy_heap, MAX_HEAP_GRANTS)?;
        let with_cell = bounded_sum(active, self.cell_heap(), MAX_HEAP_GRANTS)?;
        let with_sleep = bounded_sum(with_cell, self.sleep_heap(), MAX_HEAP_GRANTS)?;
        let with_astro = bounded_sum(with_sleep, self.astro_heap(), MAX_HEAP_GRANTS)?;
        let with_continuity = bounded_sum(with_astro, self.continuity_copy_heap, MAX_HEAP_GRANTS)?;
        let with_hippocampus = bounded_sum(with_continuity, self.hippocampus_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_hippocampus, self.self_mod_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.metacog_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.hypothalamus_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.immune_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.meiosis_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.eureka_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.cep_copy_heap, MAX_HEAP_GRANTS)?;
        let with_self_mod = bounded_sum(with_self_mod, self.bequest_copy_heap, MAX_HEAP_GRANTS)?;
        bounded_sum(with_self_mod, self.autobiography_heap(), MAX_HEAP_GRANTS)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1RestoreGrants {
    pub(crate) sections: C1SectionGrants,
    pub(crate) active_copy_heap: usize,
    pub(crate) continuity_copy_heap: usize,
    pub(crate) hippocampus_copy_heap: usize,
    pub(crate) self_mod_copy_heap: usize,
    pub(crate) metacog_copy_heap: usize,
    pub(crate) hypothalamus_copy_heap: usize,
    pub(crate) immune_copy_heap: usize,
    pub(crate) meiosis_copy_heap: usize,
    pub(crate) eureka_copy_heap: usize,
    pub(crate) cep_copy_heap: usize,
    pub(crate) bequest_copy_heap: usize,
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) autobiography_copy_heap: usize,
    pub(crate) staging_inline: usize,
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) cell_copy_heap: usize,
}

impl C1RestoreGrants {
    fn reservation(&self) -> Result<usize, C1RetainedError> {
        if self.staging_inline < required_staging_inline()? {
            return Err(C1RetainedError::ComponentGrants);
        }
        let heap = bounded_sum(self.sections.checked_total(MAX_HEAP_GRANTS)?, self.active_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.continuity_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.hippocampus_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.self_mod_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.metacog_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.hypothalamus_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.immune_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.meiosis_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.eureka_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.cep_copy_heap, MAX_HEAP_GRANTS)?;
        let heap = bounded_sum(heap, self.bequest_copy_heap, MAX_HEAP_GRANTS)?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let heap = bounded_sum(heap, self.autobiography_copy_heap, MAX_HEAP_GRANTS)?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let heap = bounded_sum(heap, self.cell_copy_heap, MAX_HEAP_GRANTS)?;
        bounded_sum(heap, self.staging_inline, MAX_HEAP_GRANTS)
    }
}

fn checkpoint_component_inline_bytes() -> Result<usize, C1RetainedError> {
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    { Ok(std::mem::size_of::<C1AccuracyRoute>()) }
    #[cfg(feature = "c1-cell-transaction-v1")]
    { c1_transaction::checkpoint_inline_bytes().map_err(C1RetainedError::Cell) }
}

fn metabolism_checkpoint_inline_bytes() -> usize {
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    { std::mem::size_of::<C1MetabolismCheckpoint>() }
    #[cfg(not(feature = "c1-metabolism-checkpoint-v1"))]
    { 0 }
}

fn feedback_checkpoint_inline_bytes() -> usize {
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    { std::mem::size_of::<C1FeedbackCheckpoint>() }
    #[cfg(not(feature = "c1-feedback-checkpoint-v1"))]
    { 0 }
}

fn sleep_checkpoint_inline_bytes() -> usize {
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    { std::mem::size_of::<C1SleepCheckpoint>() }
    #[cfg(not(feature = "c1-sleep-checkpoint-v1"))]
    { 0 }
}

fn astro_checkpoint_inline_bytes() -> usize {
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    { std::mem::size_of::<C1AstroPairCheckpoint>() }
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    { 0 }
}

fn autobiography_checkpoint_inline_bytes() -> usize {
    #[cfg(feature = "c1-cell-transaction-v1")]
    { std::mem::size_of::<C1AutobiographyCheckpoint>() }
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    { 0 }
}

fn required_staging_inline() -> Result<usize, C1RetainedError> {
    // Named bound-object storage and the root canonical comparison scratch.
    // This is not a proof of the compiler's total transient stack high-water.
    let named = bounded_sum(std::mem::size_of::<C1PartialRewind<'static>>(), root_values::IMAGE_BYTES, MAX_HEAP_GRANTS)?;
    // Private copy result and return temporaries, in addition to the bound
    // value already inside C1PartialRewind. Not a compiler stack/RSS proof.
    let named = bounded_sum(named, 2 * std::mem::size_of::<crate::continuity_engine::ContinuityEngine>(), MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, 2 * std::mem::size_of::<crate::goal_directed::Hippocampus>(), MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, 2 * std::mem::size_of::<crate::self_mod::SelfMod>(), MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, 2 * std::mem::size_of::<crate::metacog::MetaCog>(), MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, cep_checkpoint::scratch_inline_bytes()
        .map_err(C1RetainedError::Cep)?, MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, bequest_checkpoint::scratch_inline_bytes()
        .map_err(C1RetainedError::Bequest)?, MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, hypothalamus_checkpoint::scratch_inline_bytes()
        .map_err(C1RetainedError::Hypothalamus)?, MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, 2 * std::mem::size_of::<crate::immune_system::ImmuneSystem>(), MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, 2 * (std::mem::size_of::<super::EurekaCalibrator>()
        + std::mem::size_of::<std::collections::VecDeque<usize>>()
        + std::mem::size_of::<super::c1_eureka::C1EurekaOrigin>()), MAX_HEAP_GRANTS)?;
    let named = bounded_sum(named, 2 * std::mem::size_of::<Option<crate::meiosis_gate::MeiosisGate>>(), MAX_HEAP_GRANTS)?;
    #[cfg(feature = "c1-cell-transaction-v1")]
    let named = bounded_sum(named, 2 * std::mem::size_of::<crate::autobiography::Autobiography>(), MAX_HEAP_GRANTS)?;
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    let named = bounded_sum(named, metabolism_checkpoint::named_stage_and_scratch_bytes()
        .map_err(C1RetainedError::Metabolism)?, MAX_HEAP_GRANTS)?;
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    let named = bounded_sum(named, feedback::named_stage_and_scratch_bytes()
        .map_err(C1RetainedError::Feedback)?, MAX_HEAP_GRANTS)?;
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    let named = bounded_sum(named, sleep::named_stage_bytes(), MAX_HEAP_GRANTS)?;
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    { bounded_sum(named, ACCURACY_PREPARE_SCRATCH_BYTES, MAX_HEAP_GRANTS) }
    #[cfg(feature = "c1-cell-transaction-v1")]
    { bounded_sum(named, c1_transaction::named_stage_and_scratch_bytes()
        .map_err(C1RetainedError::Cell)?, MAX_HEAP_GRANTS) }
}

fn bounded_sum(a: usize, b: usize, ceiling: usize) -> Result<usize, C1RetainedError> {
    match a.checked_add(b) {
        Some(total) if total <= ceiling => Ok(total),
        _ => Err(C1RetainedError::ComponentGrants),
    }
}

/// The original Organism, LIVE_RULE slot and DeepThinkingManager stay borrowed.
/// No Clone/serde/Default, constructor from bytes, or escape of native state.
/// The addressed rearm below preserves this original owner and baseline. It
/// grants no native cycle: full state/RNG and external admission remain open.
pub(crate) struct C1RetainedOriginal<'live> {
    live: &'live mut Organism,
    anchor: C1ReplayAnchor,
    field_image: C1FieldImage,
    attractor_image: C1AttractorImage,
    clock_image: [u8; 24],
    history_route: C1HistoryRoute,
    active_baseline: C1ActiveCheckpoint,
    root_baseline: C1RootValueCheckpoint,
    continuity_baseline: C1ContinuityCheckpoint,
    hippocampus_baseline: C1HippocampusCheckpoint,
    self_mod_baseline: C1SelfModCheckpoint,
    metacog_baseline: C1MetaCogCheckpoint,
    hypothalamus_baseline: C1HypothalamusCheckpoint,
    immune_baseline: C1ImmuneCheckpoint,
    meiosis_baseline: C1MeiosisCheckpoint,
    eureka_baseline: C1EurekaCheckpoint,
    cep_baseline: C1CepCheckpoint,
    bequest_baseline: C1BequestCheckpoint,
    #[cfg(feature = "c1-cell-transaction-v1")]
    autobiography_baseline: C1AutobiographyCheckpoint,
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    metabolism_baseline: C1MetabolismCheckpoint,
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    feedback_baseline: C1FeedbackCheckpoint,
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    sleep_baseline: C1SleepCheckpoint,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    astro_baseline: C1AstroPairCheckpoint,
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    accuracy_route: C1AccuracyRoute,
    #[cfg(feature = "c1-cell-transaction-v1")]
    cell_checkpoint: C1CellCheckpoint,
    capture_reservation_bytes: usize,
    state: C1RetainedState,
}

/// Field, LIVE_RULE, attractor, addressed manager and direct fixed root values.
/// Other nested components still need staging before a full attempt can commit.
pub(crate) struct C1PartialRewind<'loan> {
    field: C1BoundFieldRestore<'loan, 'loan>,
    provenance: C1BoundProvenanceRewind<'loan, 'loan>,
    attractor: C1BoundAttractorRestore<'loan, 'loan>,
    thinking: C1BoundManagerRouteRewind<'loan>,
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    accuracy: C1BoundAccuracyRewind<'loan>,
    #[cfg(feature = "c1-cell-transaction-v1")]
    cell: C1BoundCellRestore<'loan>,
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    metabolism: C1BoundMetabolismRestore<'loan>,
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    feedback: C1BoundFeedbackRestore<'loan>,
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    sleep: C1BoundSleepRestore<'loan>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    astro: C1BoundAstroRestore<'loan>,
    root: C1BoundRootValues<'loan>,
    continuity: C1BoundContinuityRestore<'loan>,
    hippocampus: C1BoundHippocampusRestore<'loan>,
    self_mod: C1BoundSelfModRestore<'loan>,
    metacog: C1BoundMetaCogRestore<'loan>,
    hypothalamus: C1BoundHypothalamusRestore<'loan>,
    immune: C1BoundImmuneRestore<'loan>,
    meiosis: C1BoundMeiosisRestore<'loan>,
    eureka: C1BoundEurekaRestore<'loan>,
    cep: C1BoundCepRestore<'loan>,
    bequest: C1BoundBequestRestore<'loan>,
    #[cfg(feature = "c1-cell-transaction-v1")]
    autobiography: C1BoundAutobiographyRestore<'loan>,
    retained_heap_upper_bound: usize,
    preparation: C1Preparation<'loan>,
}

impl<'live> C1RetainedOriginal<'live> {
    /// Only the owning capture boundary (or descendant test modules) enters here.
    /// The owner has already consumed the original and closed repeat capture.
    /// Durable source/attempt admission still belongs to the future runner.
    fn capture_at_c93(
        live: &'live mut Organism, grants: C1CaptureGrants,
    ) -> Result<Self, C1RetainedError> {
        if live.cycle != 93 { return Err(C1RetainedError::WrongCaptureCycle); }
        if live.field_action_session.is_some() { return Err(C1RetainedError::ActionSessionPresent); }
        let capture_reservation_bytes = grants.reservation()?;
        let continuity_needs = continuity_checkpoint::checkpoint_needs(&live.continuity)
            .map_err(C1RetainedError::Continuity)?;
        if continuity_needs.heap_request > grants.continuity_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let hippocampus_needs = hippocampus_checkpoint::checkpoint_needs(&live.hippocampus)
            .map_err(C1RetainedError::Hippocampus)?;
        if hippocampus_needs.heap_request > grants.hippocampus_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let self_mod_needs = self_mod_checkpoint::checkpoint_needs(&live.self_mod)
            .map_err(C1RetainedError::SelfMod)?;
        if self_mod_needs.heap_request > grants.self_mod_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let cep_needs = cep_checkpoint::checkpoint_needs(&live.cep)
            .map_err(C1RetainedError::Cep)?;
        if cep_needs.heap_request > grants.cep_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let bequest_needs = bequest_checkpoint::checkpoint_needs(&live.bequest)
            .map_err(C1RetainedError::Bequest)?;
        if bequest_needs.heap_request > grants.bequest_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let eureka_needs = eureka_checkpoint::checkpoint_needs(
            &live.eureka_cal, &live.recent_eureka_cycles, &live.c1_recent_eureka_cycles_origin)
            .map_err(C1RetainedError::Eureka)?;
        if eureka_needs.heap_request > grants.eureka_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let meiosis_needs = meiosis_checkpoint::checkpoint_needs(&live.meiosis_gate)
            .map_err(C1RetainedError::Meiosis)?;
        if meiosis_needs.heap_request > grants.meiosis_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let immune_needs = immune_checkpoint::checkpoint_needs(&live.immune)
            .map_err(C1RetainedError::Immune)?;
        if immune_needs.heap_request > grants.immune_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let metacog_needs = metacog_checkpoint::checkpoint_needs(&live.metacog)
            .map_err(C1RetainedError::MetaCog)?;
        if metacog_needs.heap_request > grants.metacog_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        let hypothalamus_needs = hypothalamus_checkpoint::checkpoint_needs(&live.hypothalamus)
            .map_err(C1RetainedError::Hypothalamus)?;
        if hypothalamus_needs.heap_request > grants.hypothalamus_copy_heap {
            return Err(C1RetainedError::ComponentGrants);
        }
        #[cfg(feature = "c1-cell-transaction-v1")]
        {
            let autobiography_needs = autobiography_checkpoint::checkpoint_needs(&live.autobiography)
                .map_err(C1RetainedError::Autobiography)?;
            if autobiography_needs.heap_request > grants.autobiography_copy_heap {
                return Err(C1RetainedError::ComponentGrants);
            }
        }
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        {
            let needs = astro_checkpoint::checkpoint_needs(&live.astrocyte, &live.last_awake_h)
                .map_err(C1RetainedError::Astro)?;
            if needs.heap_request > grants.astro_copy_heap {
                return Err(C1RetainedError::ComponentGrants);
            }
        }
        // The new Cell subtotal is admitted before any addressed capture copy.
        #[cfg(feature = "c1-cell-transaction-v1")]
        {
            let needs = c1_transaction::checkpoint_needs(&live.cell).map_err(C1RetainedError::Cell)?;
            if needs.baseline_heap_request > grants.cell_copy_heap {
                return Err(C1RetainedError::ComponentGrants);
            }
        }
        c1_config::check_current(C1ConfigPhase::Boundary).map_err(C1RetainedError::Config)?;
        live.c1_validate_rule_proposer_absent().map_err(C1RetainedError::Environment)?;
        let clock_image = live.c1_clock_image().map_err(C1RetainedError::Environment)?;
        let field = live.field_heart.as_ref().ok_or(C1RetainedError::MissingField)?;
        let memory = live.attractor_memory.as_ref().ok_or(C1RetainedError::MissingAttractorMemory)?;
        let thinking = live.deep_thinking.as_ref().ok_or(C1RetainedError::MissingDeepThinking)?;
        let field_image = C1FieldImage::capture(field, grants.images.field)
            .map_err(C1RetainedError::FieldExport)?;
        let attractor_image = C1AttractorImage::capture(memory, grants.images.attractor)
            .map_err(C1RetainedError::Attractor)?;
        let history_route = C1HistoryRoute::capture_at_c93(
            thinking, live.cycle, grants.owner_inline, grants.history_retained_heap, grants.history_image_heap,
        ).map_err(C1RetainedError::History)?;
        let active_baseline = C1ActiveCheckpoint::capture_at_c93(thinking, live.cycle, grants.active_copy_heap)
            .map_err(C1RetainedError::Active)?;
        let root_baseline = C1RootValueCheckpoint::capture_at_c93(live)
            .map_err(C1RetainedError::RootValues)?;
        let continuity_baseline = C1ContinuityCheckpoint::capture_at_c93(
            &live.continuity, live.cycle, grants.continuity_copy_heap)
            .map_err(C1RetainedError::Continuity)?;
        let hippocampus_baseline = C1HippocampusCheckpoint::capture_at_c93(
            &live.hippocampus, live.cycle, grants.hippocampus_copy_heap)
            .map_err(C1RetainedError::Hippocampus)?;
        let self_mod_baseline = C1SelfModCheckpoint::capture_at_c93(
            &live.self_mod, live.cycle, grants.self_mod_copy_heap)
            .map_err(C1RetainedError::SelfMod)?;
        let cep_baseline = C1CepCheckpoint::capture_at_c93(&live.cep, live.cycle, grants.cep_copy_heap)
            .map_err(C1RetainedError::Cep)?;
        let bequest_baseline = C1BequestCheckpoint::capture_at_c93(&mut live.bequest, live.cycle, grants.bequest_copy_heap)
            .map_err(C1RetainedError::Bequest)?;
        let eureka_baseline = C1EurekaCheckpoint::capture_at_c93(
            &live.eureka_cal, &live.recent_eureka_cycles, &live.c1_recent_eureka_cycles_origin, live.cycle, grants.eureka_copy_heap)
            .map_err(C1RetainedError::Eureka)?;
        let meiosis_baseline = C1MeiosisCheckpoint::capture_at_c93(
            &live.meiosis_gate, live.cycle, grants.meiosis_copy_heap)
            .map_err(C1RetainedError::Meiosis)?;
        let immune_baseline = C1ImmuneCheckpoint::capture_at_c93(
            &live.immune, live.cycle, grants.immune_copy_heap)
            .map_err(C1RetainedError::Immune)?;
        let metacog_baseline = C1MetaCogCheckpoint::capture_at_c93(
            &mut live.metacog, live.cycle, grants.metacog_copy_heap)
            .map_err(C1RetainedError::MetaCog)?;
        let hypothalamus_baseline = C1HypothalamusCheckpoint::capture_at_c93(
            &mut live.hypothalamus, live.cycle, grants.hypothalamus_copy_heap)
            .map_err(C1RetainedError::Hypothalamus)?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let autobiography_baseline = C1AutobiographyCheckpoint::capture_at_c93(
            &live.autobiography, live.cycle, grants.autobiography_copy_heap)
            .map_err(C1RetainedError::Autobiography)?;
        // Pure fixed-value capture rejects a divergent native cycle before the
        // Cell BPTT arm. No metabolism constructor or tick is called.
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        let metabolism_baseline = C1MetabolismCheckpoint::capture_at_c93(&live.metabolism, live.cycle)
            .map_err(C1RetainedError::Metabolism)?;
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        let feedback_baseline = C1FeedbackCheckpoint::capture_at_c93(
            &live.pcl, &live.cig, &live.linearity, live.cycle)
            .map_err(C1RetainedError::Feedback)?;
        #[cfg(feature = "c1-sleep-checkpoint-v1")]
        let sleep_baseline = C1SleepCheckpoint::capture_at_c93(
            &live.sleep_cycle, &live.last_metabolism_state, live.cycle, grants.sleep_copy_heap)
            .map_err(C1RetainedError::Sleep)?;
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        let accuracy_route = C1AccuracyRoute::capture_at_c93(&live.cell, live.cycle, grants.owner_inline)
            .map_err(C1RetainedError::Accuracy)?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let cell_checkpoint = C1CellCheckpoint::capture_at_c93(&mut live.cell, live.cycle,
            grants.cell_copy_heap, grants.cell_checkpoint_reservation()?)
            .map_err(C1RetainedError::Cell)?;
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        let astro_baseline = C1AstroPairCheckpoint::capture_at_c93(
            &mut live.astrocyte, &live.last_awake_h, live.cycle,
            grants.astro_copy_heap, grants.astro_checkpoint_reservation()?)
            .map_err(C1RetainedError::Astro)?;
        // Preserve the same live authority only after all addressed capture
        // checks succeed. A value image cannot mint another LIVE_RULE marker.
        let anchor = live.field_rule_provenance.c1_capture_anchor()
            .map_err(C1RetainedError::Provenance)?;
        Ok(Self { live, anchor, field_image, attractor_image, clock_image,
            history_route, active_baseline, root_baseline, continuity_baseline, hippocampus_baseline, self_mod_baseline, metacog_baseline, hypothalamus_baseline, immune_baseline, meiosis_baseline, eureka_baseline, cep_baseline, bequest_baseline,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_baseline,
            #[cfg(feature = "c1-metabolism-checkpoint-v1")]
            metabolism_baseline,
            #[cfg(feature = "c1-feedback-checkpoint-v1")]
            feedback_baseline,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_baseline,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_baseline,
            #[cfg(not(feature = "c1-cell-transaction-v1"))]
            accuracy_route,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_checkpoint,
            capture_reservation_bytes, state: C1RetainedState::new() })
    }

    /// Read only the common controller's stored values at this instant.
    /// This neither checks live leaves nor exports a complete C93/control image.
    /// The returned copy cannot restore this owner or authorize a native cycle.
    pub(crate) fn control_snapshot(&self) -> C1RetainedControlSnapshot {
        self.state.control_snapshot()
    }

    /// Immutable section bytes only; no functional getters or native references.
    pub(crate) fn field_section(&self) -> &[u8] { self.field_image.canonical_bytes() }
    pub(crate) fn attractor_section(&self) -> &[u8] { self.attractor_image.canonical_bytes() }

    /// This legacy encoder allocates a small Vec. Its capacity and allocator
    /// overhead still need accounting by the complete checkpoint writer.
    pub(crate) fn provenance_section(&self) -> Result<Vec<u8>, C1RetainedError> {
        self.anchor.canonical_bytes().map_err(C1RetainedError::Provenance)
    }
    pub(crate) fn clock_section(&self) -> [u8; 24] { self.clock_image }
    pub(crate) fn continuity_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.continuity_baseline.image_bytes().map_err(C1RetainedError::Continuity)
    }
    pub(crate) fn continuity_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.continuity_baseline.canonical_bytes(out).map_err(C1RetainedError::Continuity)
    }

    pub(crate) fn current_continuity_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.continuity_baseline.current_frame_bytes(&self.live.continuity)
            .map_err(|fault| observation.reject(C1RetainedError::Continuity(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_continuity_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedContinuityFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.continuity_baseline.current_frame(&self.live.continuity, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Continuity(fault)))?;
        observation.complete()?;
        Ok(C1AddressedContinuityFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn hippocampus_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.hippocampus_baseline.image_bytes().map_err(C1RetainedError::Hippocampus)
    }
    pub(crate) fn hippocampus_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.hippocampus_baseline.canonical_bytes(out).map_err(C1RetainedError::Hippocampus)
    }

    pub(crate) fn current_hippocampus_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.hippocampus_baseline.current_frame_bytes(&self.live.hippocampus)
            .map_err(|fault| observation.reject(C1RetainedError::Hippocampus(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_hippocampus_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedHippocampusFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.hippocampus_baseline.current_frame(&self.live.hippocampus, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Hippocampus(fault)))?;
        observation.complete()?;
        Ok(C1AddressedHippocampusFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn self_mod_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.self_mod_baseline.image_bytes().map_err(C1RetainedError::SelfMod)
    }
    pub(crate) fn self_mod_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.self_mod_baseline.canonical_bytes(out).map_err(C1RetainedError::SelfMod)
    }

    pub(crate) fn current_self_mod_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.self_mod_baseline.current_frame_bytes(&self.live.self_mod)
            .map_err(|fault| observation.reject(C1RetainedError::SelfMod(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_self_mod_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedSelfModFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.self_mod_baseline.current_frame(&self.live.self_mod, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::SelfMod(fault)))?;
        observation.complete()?;
        Ok(C1AddressedSelfModFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn cep_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.cep_baseline.image_bytes().map_err(C1RetainedError::Cep)
    }
    pub(crate) fn cep_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.cep_baseline.canonical_bytes(out).map_err(C1RetainedError::Cep)
    }

    pub(crate) fn current_cep_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.cep_baseline.current_frame_bytes(&self.live.cep)
            .map_err(|fault| observation.reject(C1RetainedError::Cep(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_cep_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedCepFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.cep_baseline.current_frame(&self.live.cep, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Cep(fault)))?;
        observation.complete()?;
        Ok(C1AddressedCepFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn bequest_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.bequest_baseline.image_bytes().map_err(C1RetainedError::Bequest)
    }
    pub(crate) fn bequest_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.bequest_baseline.canonical_bytes(out).map_err(C1RetainedError::Bequest)
    }

    pub(crate) fn current_bequest_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.bequest_baseline.current_frame_bytes(&self.live.bequest)
            .map_err(|fault| observation.reject(C1RetainedError::Bequest(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_bequest_frame_identity_words(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.bequest_baseline.current_frame_identity_words(&self.live.bequest)
            .map_err(|fault| observation.reject(C1RetainedError::Bequest(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_bequest_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedBequestFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.bequest_baseline.current_frame(&self.live.bequest, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Bequest(fault)))?;
        observation.complete()?;
        Ok(C1AddressedBequestFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn eureka_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.eureka_baseline.image_bytes().map_err(C1RetainedError::Eureka)
    }
    pub(crate) fn eureka_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.eureka_baseline.canonical_bytes(out).map_err(C1RetainedError::Eureka)
    }

    pub(crate) fn current_eureka_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.eureka_baseline.current_frame_bytes(&self.live.eureka_cal, &self.live.recent_eureka_cycles, &self.live.c1_recent_eureka_cycles_origin)
            .map_err(|fault| observation.reject(C1RetainedError::Eureka(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_eureka_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedEurekaFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.eureka_baseline.current_frame(&self.live.eureka_cal, &self.live.recent_eureka_cycles, &self.live.c1_recent_eureka_cycles_origin, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Eureka(fault)))?;
        observation.complete()?;
        Ok(C1AddressedEurekaFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn meiosis_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.meiosis_baseline.image_bytes().map_err(C1RetainedError::Meiosis)
    }
    pub(crate) fn meiosis_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.meiosis_baseline.canonical_bytes(out).map_err(C1RetainedError::Meiosis)
    }

    pub(crate) fn current_meiosis_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.meiosis_baseline.current_frame_bytes(&self.live.meiosis_gate)
            .map_err(|fault| observation.reject(C1RetainedError::Meiosis(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_meiosis_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedMeiosisFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.meiosis_baseline.current_frame(&self.live.meiosis_gate, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Meiosis(fault)))?;
        observation.complete()?;
        Ok(C1AddressedMeiosisFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn immune_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.immune_baseline.image_bytes().map_err(C1RetainedError::Immune)
    }
    pub(crate) fn immune_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.immune_baseline.canonical_bytes(out).map_err(C1RetainedError::Immune)
    }

    pub(crate) fn current_immune_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.immune_baseline.current_frame_bytes(&self.live.immune)
            .map_err(|fault| observation.reject(C1RetainedError::Immune(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_immune_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedImmuneFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.immune_baseline.current_frame(&self.live.immune, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Immune(fault)))?;
        observation.complete()?;
        Ok(C1AddressedImmuneFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn metacog_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.metacog_baseline.image_bytes().map_err(C1RetainedError::MetaCog)
    }
    pub(crate) fn metacog_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.metacog_baseline.canonical_bytes(out).map_err(C1RetainedError::MetaCog)
    }

    pub(crate) fn current_metacog_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.metacog_baseline.current_frame_bytes(&self.live.metacog)
            .map_err(|fault| observation.reject(C1RetainedError::MetaCog(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_metacog_frame_identity_words(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.metacog_baseline.current_frame_identity_words(&self.live.metacog)
            .map_err(|fault| observation.reject(C1RetainedError::MetaCog(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_metacog_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedMetaCogFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.metacog_baseline.current_frame(&self.live.metacog, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::MetaCog(fault)))?;
        observation.complete()?;
        Ok(C1AddressedMetaCogFrame { organism_cycle: cycle, bytes, identities })
    }
    pub(crate) fn hypothalamus_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.hypothalamus_baseline.image_bytes().map_err(C1RetainedError::Hypothalamus)
    }
    pub(crate) fn hypothalamus_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.hypothalamus_baseline.canonical_bytes(out).map_err(C1RetainedError::Hypothalamus)
    }

    pub(crate) fn current_hypothalamus_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.hypothalamus_baseline.current_frame_bytes(&self.live.hypothalamus)
            .map_err(|fault| observation.reject(C1RetainedError::Hypothalamus(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_hypothalamus_frame_identity_words(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.hypothalamus_baseline.current_frame_identity_words(&self.live.hypothalamus)
            .map_err(|fault| observation.reject(C1RetainedError::Hypothalamus(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    pub(crate) fn current_hypothalamus_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedHypothalamusFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.hypothalamus_baseline.current_frame(&self.live.hypothalamus, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Hypothalamus(fault)))?;
        observation.complete()?;
        Ok(C1AddressedHypothalamusFrame { organism_cycle: cycle, bytes, identities })
    }
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn autobiography_section_bytes(&self) -> Result<usize, C1RetainedError> {
        self.autobiography_baseline.image_bytes().map_err(C1RetainedError::Autobiography)
    }
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn autobiography_section<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        self.autobiography_baseline.canonical_bytes(out).map_err(C1RetainedError::Autobiography)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_autobiography_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        if !(93..=95).contains(&self.live.cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let bytes = self.autobiography_baseline.current_frame_bytes(&self.live.autobiography)
            .map_err(|fault| observation.reject(C1RetainedError::Autobiography(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_autobiography_frame<'out>(&mut self, out: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedAutobiographyFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let cycle = self.live.cycle;
        if !(93..=95).contains(&cycle) {
            return Err(observation.reject(C1RetainedError::CurrentRemainingCycle));
        }
        self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let (bytes, identities) = self.autobiography_baseline.current_frame(&self.live.autobiography, out, identities)
            .map_err(|fault| observation.reject(C1RetainedError::Autobiography(fault)))?;
        observation.complete()?;
        Ok(C1AddressedAutobiographyFrame { organism_cycle: cycle, bytes, identities })
    }
    /// Stack value only; the future full checkpoint writer must charge any
    /// separate retained wire copy. No root image can construct another owner.
    pub(crate) fn root_values_section(&self) -> Result<[u8; root_values::IMAGE_BYTES], C1RetainedError> {
        self.root_baseline.canonical_bytes().map_err(C1RetainedError::RootValues)
    }
    #[cfg(feature = "c1-metabolism-checkpoint-v1")]
    pub(crate) fn metabolism_section(&self) -> Result<[u8; metabolism_checkpoint::IMAGE_BYTES], C1RetainedError> {
        self.metabolism_baseline.canonical_bytes().map_err(C1RetainedError::Metabolism)
    }
    #[cfg(feature = "c1-feedback-checkpoint-v1")]
    pub(crate) fn feedback_section(&self) -> Result<[u8; feedback::IMAGE_BYTES], C1RetainedError> {
        self.feedback_baseline.canonical_bytes().map_err(C1RetainedError::Feedback)
    }
    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    pub(crate) fn sleep_section(&self) -> &[u8] { self.sleep_baseline.canonical_bytes() }
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) fn astro_section(&self) -> &[u8] { self.astro_baseline.canonical_bytes() }
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) fn astro_frame_output_bytes(&self) -> usize {
        // Sizing only; this getter cannot reopen a failed retained owner.
        self.astro_baseline.needs().current_frame_buffer_bytes
    }
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(crate) fn current_astro_frame<'out>(&mut self, output: &'out mut [u8]) -> Result<&'out [u8], C1RetainedError> {
        // A leaf failure or unwind must close this retained owner as well.
        // Caller-owned output is still only an addressed observation. Successful
        // leaf export leaves checkpoint controls unchanged; the common guard
        // retains its existing transient observation/failure behavior.
        let mut observation = self.state.begin_observation()?;
        let frame = self.astro_baseline.current_frame(
            &self.live.astrocyte, &self.live.last_awake_h, self.live.cycle, output)
            .map_err(|fault| observation.reject(C1RetainedError::Astro(fault)))?;
        observation.complete()?;
        Ok(frame)
    }
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    pub(crate) fn accuracy_section(&self) -> [u8; ACCURACY_IMAGE_BYTES] {
        self.accuracy_route.canonical_bytes()
    }
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn cell_sections(&self) -> C1CellSections<'_> { self.cell_checkpoint.sections() }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_cell_controls_frame_sizes(&mut self)
        -> Result<crate::cell::c1_transaction::C1CellControlSizes, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let sizes = self.cell_checkpoint.current_controls_frame_sizes(&self.live.cell, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        observation.complete()?;
        Ok(sizes)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_cell_controls_frame<'out>(&mut self,
        output: &'out mut [u8], identity_words: &'out mut [usize])
        -> Result<C1AddressedCellControls<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let organism_cycle = self.live.cycle;
        let cell = self.cell_checkpoint.current_controls_frame(&self.live.cell, organism_cycle,
            output, identity_words).map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        observation.complete()?;
        Ok(C1AddressedCellControls { organism_cycle, cell })
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_cell_values_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        let bytes = self.cell_checkpoint.current_values_frame_bytes(&self.live.cell, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_bptt_control_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        let bytes = self.cell_checkpoint.current_bptt_control_frame_bytes(&self.live.cell, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        observation.complete()?;
        Ok(bytes)
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_bptt_control_frame<'out>(&mut self, output: &'out mut [u8])
        -> Result<C1AddressedBpttControlFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let organism_cycle = self.live.cycle;
        let bptt = self.cell_checkpoint.current_bptt_control_frame(&self.live.cell, organism_cycle, output)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        observation.complete()?;
        Ok(C1AddressedBpttControlFrame { organism_cycle, bptt })
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn current_cell_values_frame<'out>(&mut self, output: &'out mut [u8])
        -> Result<C1AddressedCellFrame<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let organism_cycle = self.live.cycle;
        let cell = self.cell_checkpoint.current_values_frame(&self.live.cell, organism_cycle, output)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        observation.complete()?;
        Ok(C1AddressedCellFrame { organism_cycle, cell })
    }

    #[cfg(feature = "c1-sleep-writer-fence-v1")]
    pub(crate) fn current_remaining_values_frame_bytes(&mut self) -> Result<usize, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        let plan = plan_remaining_values(&*self.live, &self.root_baseline, &self.history_route,
            &self.anchor, &self.sleep_baseline, observation.branch_ordinal())
            .map_err(|fault| observation.reject(fault))?;
        let bytes = plan.total().map_err(|fault| observation.reject(fault))?;
        observation.complete()?;
        Ok(bytes)
    }

    #[cfg(feature = "c1-sleep-writer-fence-v1")]
    pub(crate) fn current_remaining_values_frame<'out>(&mut self, output: &'out mut [u8])
        -> Result<C1AddressedRemainingValues<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let expected_ordinal = observation.branch_ordinal();
        let plan = plan_remaining_values(&*self.live, &self.root_baseline, &self.history_route,
            &self.anchor, &self.sleep_baseline, expected_ordinal)
            .map_err(|fault| observation.reject(fault))?;
        let total = plan.total().map_err(|fault| observation.reject(fault))?;
        if output.len() != total { return Err(observation.reject(C1RetainedError::CurrentRemainingLength)); }
        let field_live = self.live.field_heart.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingField))?;
        let memory = self.live.attractor_memory.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingAttractorMemory))?;
        let manager = self.live.deep_thinking.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingDeepThinking))?;
        let (field, tail) = output.split_at_mut(plan.lengths[0]);
        let (attractor, tail) = tail.split_at_mut(plan.lengths[1]);
        let (provenance, tail) = tail.split_at_mut(plan.lengths[2]);
        let (history, tail) = tail.split_at_mut(plan.lengths[3]);
        let (sleep, clock) = tail.split_at_mut(plan.lengths[4]);
        C1FieldImage::current_image_into(field_live, field)
            .map_err(|fault| observation.reject(C1RetainedError::FieldExport(fault)))?;
        C1AttractorImage::current_image_into(memory, attractor)
            .map_err(|fault| observation.reject(C1RetainedError::Attractor(fault)))?;
        self.anchor.current_image_into(&self.live.field_rule_provenance, provenance)
            .map_err(|fault| observation.reject(C1RetainedError::Provenance(fault)))?;
        self.history_route.current_image_into(manager, plan.cycle, expected_ordinal, history)
            .map_err(|fault| observation.reject(C1RetainedError::History(fault)))?;
        self.sleep_baseline.current_image_into(&self.live.sleep_cycle, &self.live.last_metabolism_state,
            plan.cycle, sleep).map_err(|fault| observation.reject(C1RetainedError::Sleep(fault)))?;
        clock.copy_from_slice(&plan.clock);
        observation.complete()?;
        Ok(C1AddressedRemainingValues { organism_cycle: plan.cycle,
            field, attractor, provenance, history, sleep, clock })
    }

    /// Sizes include both caller-owned lanes under one shared 200M bound.
    pub(crate) fn current_deep_controls_frame_sizes(&mut self) -> Result<C1DeepControlSizes, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        let (_, _, _, sizes) = plan_deep_controls(&*self.live, &self.root_baseline,
            &self.history_route, &self.active_baseline, observation.branch_ordinal())
            .map_err(|fault| observation.reject(fault))?;
        observation.complete()?;
        Ok(sizes)
    }

    pub(crate) fn current_deep_controls_frame<'out>(&mut self, bytes: &'out mut [u8], identities: &'out mut [usize])
        -> Result<C1AddressedDeepControls<'out>, C1RetainedError>
    {
        let mut observation = self.state.begin_observation()?;
        let expected_ordinal = observation.branch_ordinal();
        let (cycle, h, _, total) = plan_deep_controls(&*self.live, &self.root_baseline,
            &self.history_route, &self.active_baseline, expected_ordinal)
            .map_err(|fault| observation.reject(fault))?;
        if bytes.len() != total.bytes || identities.len() != total.identity_words {
            return Err(observation.reject(C1RetainedError::DeepControls(C1DeepControlError::Image(
                crate::deep_thinking::c1_checkpoint::C1DeepThinkingImageError::LengthMismatch))));
        }
        let manager = self.live.deep_thinking.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingDeepThinking))?;
        let (hb, ab) = bytes.split_at_mut(h.bytes);
        let (hi, ai) = identities.split_at_mut(h.identity_words);
        let history = self.history_route.current_control_frame(manager, cycle, expected_ordinal, hb, hi)
            .map_err(|fault| observation.reject(C1RetainedError::DeepControls(fault)))?;
        let active = self.active_baseline.current_control_frame(manager, cycle, ab, ai)
            .map_err(|fault| observation.reject(C1RetainedError::DeepControls(fault)))?;
        observation.complete()?;
        Ok(C1AddressedDeepControls { organism_cycle: cycle, history, active })
    }

    /// Observe fresh fixed values at the actual retained root boundary.
    /// Success returns the previous common phase, not pending-readback admission.
    pub(crate) fn current_fixed_frame(&mut self) -> Result<C1AddressedFixedFrame, C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        let organism_cycle = self.live.cycle;
        if !matches!(organism_cycle, 93 | 94 | 95) {
            return Err(observation.reject(C1RetainedError::CurrentFixedCycle));
        }
        let root = self.root_baseline.current_fixed_bytes(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        let metabolism = self.metabolism_baseline.current_fixed_bytes(&self.live.metabolism)
            .map_err(|fault| observation.reject(C1RetainedError::Metabolism(fault)))?;
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        let feedback = self.feedback_baseline.current_fixed_bytes(
            &self.live.pcl, &self.live.cig, &self.live.linearity)
            .map_err(|fault| observation.reject(C1RetainedError::Feedback(fault)))?;
        observation.complete()?;
        Ok(C1AddressedFixedFrame { organism_cycle, root,
            #[cfg(feature = "c1-metabolism-checkpoint-v1")]
            metabolism,
            #[cfg(feature = "c1-feedback-checkpoint-v1")]
            feedback,
        })
    }

    /// Inspect only the declared root/metabolism/feedback fixed sections at C93.
    /// Success is neither proof that a restore occurred nor whole-state/sham
    /// equivalence. No section getter or caller-supplied cycle is used here.
    /// The original Ready/Committed phase is returned unchanged; no rearm.
    pub(crate) fn verify_fixed_c93(&mut self) -> Result<(), C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        self.root_baseline.verify_fixed_c93(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        self.metabolism_baseline.verify_fixed_c93(&self.live.metabolism, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Metabolism(fault)))?;
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        self.feedback_baseline.verify_fixed_c93(
            &self.live.pcl, &self.live.cig, &self.live.linearity, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Feedback(fault)))?;
        observation.complete()
    }

    /// Check only the declared Sleep C93 section on the original native slots.
    /// Success returns the prior Ready/Committed phase unchanged; no rearm.
    #[cfg(feature = "c1-sleep-writer-fence-v1")]
    pub(crate) fn verify_sleep_c93(&mut self) -> Result<(), C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        self.sleep_baseline.verify_declared_c93(
            &self.live.sleep_cycle, &self.live.last_metabolism_state, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Sleep(fault)))?;
        observation.complete()
    }

    /// Observe declared Field/Attractor/Provenance values and the installed clock
    /// anchor on the original C93 owner. No saved getter substitutes live state.
    /// Success preserves Ready/Committed; it grants no rearm or next branch.
    /// Nested allocation identity, the full sensor/environment and whole-state
    /// equivalence remain outside this addressed value check.
    pub(crate) fn verify_value_sections_c93(&mut self) -> Result<(), C1RetainedError> {
        let mut observation = self.state.begin_observation()?;
        self.continuity_baseline.verify_c93(&self.live.continuity, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Continuity(fault)))?;
        self.hippocampus_baseline.verify_c93(&self.live.hippocampus, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Hippocampus(fault)))?;
        self.self_mod_baseline.verify_c93(&self.live.self_mod, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::SelfMod(fault)))?;
        self.cep_baseline.verify_c93(&self.live.cep, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cep(fault)))?;
        self.bequest_baseline.verify_c93(&self.live.bequest, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Bequest(fault)))?;
        self.eureka_baseline.verify_c93(&self.live.eureka_cal, &self.live.recent_eureka_cycles, &self.live.c1_recent_eureka_cycles_origin, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Eureka(fault)))?;
        self.meiosis_baseline.verify_c93(&self.live.meiosis_gate, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Meiosis(fault)))?;
        self.immune_baseline.verify_c93(&self.live.immune, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Immune(fault)))?;
        self.metacog_baseline.verify_c93(&self.live.metacog, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::MetaCog(fault)))?;
        self.hypothalamus_baseline.verify_c93(&self.live.hypothalamus, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Hypothalamus(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        self.autobiography_baseline.verify_c93(&self.live.autobiography, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Autobiography(fault)))?;
        self.root_baseline.verify_fixed_c93(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        if self.live.field_action_session.is_some() {
            return Err(observation.reject(C1RetainedError::ActionSessionPresent));
        }
        self.live.c1_validate_rule_proposer_absent()
            .map_err(|fault| observation.reject(C1RetainedError::Environment(fault)))?;
        let field = self.live.field_heart.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingField))?;
        let memory = self.live.attractor_memory.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingAttractorMemory))?;
        self.field_image.matches_declared_values(field)
            .map_err(|fault| observation.reject(C1RetainedError::FieldExport(fault)))?;
        self.attractor_image.matches_declared_values(memory)
            .map_err(|fault| observation.reject(C1RetainedError::Attractor(fault)))?;
        self.anchor.matches_declared_values(&self.live.field_rule_provenance)
            .map_err(|fault| observation.reject(C1RetainedError::Provenance(fault)))?;
        self.live.c1_validate_clock_image(&self.clock_image)
            .map_err(|fault| observation.reject(C1RetainedError::Environment(fault)))?;
        observation.complete()
    }

    /// Observe restored History and Cell on the original C93 slots, while the
    /// common gate remains Committed. Matching retired ordinals do not prove
    /// the external branch ledger, C93_ready equality, RNG closure or admission.
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(crate) fn verify_history_cell_c93(&mut self) -> Result<(), C1RetainedError> {
        let mut observation = self.state.begin_committed_observation()?;
        self.root_baseline.verify_fixed_c93(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        let manager = self.live.deep_thinking.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingDeepThinking))?;
        let history_ordinal = self.history_route.verify_restored_c93(manager, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::History(fault)))?;
        let cell_ordinal = self.cell_checkpoint.verify_restored_c93(&self.live.cell, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        if history_ordinal != cell_ordinal || history_ordinal != observation.branch_ordinal() {
            return Err(observation.reject(C1RetainedError::ReplayOrdinalMismatch));
        }
        observation.complete()
    }

    /// One committed-only observation of all currently addressed sections on
    /// the retained original. This API exists only with every required leaf;
    /// a feature omission cannot silently skip a check. Success preserves
    /// Committed and grants no rearm, complete checkpoint, RNG or sham receipt.
    /// DeepThinking declared active values are included by the history image;
    /// opaque map state and the complete control projection remain unresolved.
    #[cfg(all(feature = "c1-cell-transaction-v1",
        feature = "c1-metabolism-checkpoint-v1", feature = "c1-feedback-checkpoint-v1",
        feature = "c1-sleep-checkpoint-v1", feature = "c1-sleep-writer-fence-v1",
        feature = "c1-astrocyte-checkpoint-v1"))]
    pub(crate) fn verify_addressed_restored_c93(&mut self) -> Result<(), C1RetainedError> {
        let mut observation = self.state.begin_committed_observation()?;
        self.continuity_baseline.verify_c93(&self.live.continuity, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Continuity(fault)))?;
        self.hippocampus_baseline.verify_c93(&self.live.hippocampus, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Hippocampus(fault)))?;
        self.self_mod_baseline.verify_c93(&self.live.self_mod, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::SelfMod(fault)))?;
        self.cep_baseline.verify_c93(&self.live.cep, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cep(fault)))?;
        self.bequest_baseline.verify_c93(&self.live.bequest, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Bequest(fault)))?;
        self.eureka_baseline.verify_c93(&self.live.eureka_cal, &self.live.recent_eureka_cycles, &self.live.c1_recent_eureka_cycles_origin, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Eureka(fault)))?;
        self.meiosis_baseline.verify_c93(&self.live.meiosis_gate, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Meiosis(fault)))?;
        self.immune_baseline.verify_c93(&self.live.immune, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Immune(fault)))?;
        self.metacog_baseline.verify_c93(&self.live.metacog, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::MetaCog(fault)))?;
        self.hypothalamus_baseline.verify_c93(&self.live.hypothalamus, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Hypothalamus(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        self.autobiography_baseline.verify_c93(&self.live.autobiography, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Autobiography(fault)))?;
        self.root_baseline.verify_fixed_c93(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        c1_config::check_current(C1ConfigPhase::Boundary)
            .map_err(|fault| observation.reject(C1RetainedError::Config(fault)))?;
        if self.live.field_action_session.is_some() {
            return Err(observation.reject(C1RetainedError::ActionSessionPresent));
        }
        self.live.c1_validate_rule_proposer_absent()
            .map_err(|fault| observation.reject(C1RetainedError::Environment(fault)))?;
        self.metabolism_baseline.verify_fixed_c93(&self.live.metabolism, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Metabolism(fault)))?;
        self.feedback_baseline.verify_fixed_c93(
            &self.live.pcl, &self.live.cig, &self.live.linearity, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Feedback(fault)))?;
        self.sleep_baseline.verify_declared_c93(
            &self.live.sleep_cycle, &self.live.last_metabolism_state, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Sleep(fault)))?;
        let field = self.live.field_heart.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingField))?;
        let memory = self.live.attractor_memory.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingAttractorMemory))?;
        self.field_image.matches_declared_values(field)
            .map_err(|fault| observation.reject(C1RetainedError::FieldExport(fault)))?;
        self.attractor_image.matches_declared_values(memory)
            .map_err(|fault| observation.reject(C1RetainedError::Attractor(fault)))?;
        self.anchor.matches_declared_values(&self.live.field_rule_provenance)
            .map_err(|fault| observation.reject(C1RetainedError::Provenance(fault)))?;
        self.live.c1_validate_clock_image(&self.clock_image)
            .map_err(|fault| observation.reject(C1RetainedError::Environment(fault)))?;
        let manager = self.live.deep_thinking.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingDeepThinking))?;
        let history_ordinal = self.history_route.verify_restored_c93(manager, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::History(fault)))?;
        let cell_ordinal = self.cell_checkpoint.verify_restored_c93(&self.live.cell, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        if history_ordinal != cell_ordinal || history_ordinal != observation.branch_ordinal() {
            return Err(observation.reject(C1RetainedError::ReplayOrdinalMismatch));
        }
        self.astro_baseline.verify_restored_c93(
            &self.live.astrocyte, &self.live.last_awake_h, self.live.cycle, history_ordinal)
            .map_err(|fault| observation.reject(C1RetainedError::Astro(fault)))?;
        observation.complete()
    }

    /// Inspect addressed Ready sections against an independently supplied
    /// schedule value. Success preserves Ready and its ordinal. It neither
    /// authenticates an external ledger nor grants a cycle or full-state receipt.
    /// This is required diagnostic evidence for a future controller, not that
    /// controller's enforced suffix admission or a canonical C93 export.
    #[cfg(all(feature = "c1-cell-transaction-v1",
        feature = "c1-metabolism-checkpoint-v1", feature = "c1-feedback-checkpoint-v1",
        feature = "c1-sleep-checkpoint-v1", feature = "c1-sleep-writer-fence-v1",
        feature = "c1-astrocyte-checkpoint-v1"))]
    pub(crate) fn verify_addressed_ready_c93(&mut self, expected_ordinal: usize)
        -> Result<(), C1RetainedError>
    {
        let mut observation = self.state.begin_ready_observation(expected_ordinal)?;
        self.continuity_baseline.verify_c93(&self.live.continuity, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Continuity(fault)))?;
        self.hippocampus_baseline.verify_c93(&self.live.hippocampus, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Hippocampus(fault)))?;
        self.self_mod_baseline.verify_c93(&self.live.self_mod, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::SelfMod(fault)))?;
        self.cep_baseline.verify_c93(&self.live.cep, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Cep(fault)))?;
        self.bequest_baseline.verify_c93(&self.live.bequest, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Bequest(fault)))?;
        self.eureka_baseline.verify_c93(&self.live.eureka_cal, &self.live.recent_eureka_cycles, &self.live.c1_recent_eureka_cycles_origin, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Eureka(fault)))?;
        self.meiosis_baseline.verify_c93(&self.live.meiosis_gate, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Meiosis(fault)))?;
        self.immune_baseline.verify_c93(&self.live.immune, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Immune(fault)))?;
        self.metacog_baseline.verify_c93(&self.live.metacog, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::MetaCog(fault)))?;
        self.hypothalamus_baseline.verify_c93(&self.live.hypothalamus, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Hypothalamus(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        self.autobiography_baseline.verify_c93(&self.live.autobiography, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Autobiography(fault)))?;
        self.root_baseline.verify_fixed_c93(&*self.live)
            .map_err(|fault| observation.reject(C1RetainedError::RootValues(fault)))?;
        c1_config::check_current(C1ConfigPhase::Boundary)
            .map_err(|fault| observation.reject(C1RetainedError::Config(fault)))?;
        if self.live.field_action_session.is_some() {
            return Err(observation.reject(C1RetainedError::ActionSessionPresent));
        }
        self.live.c1_validate_rule_proposer_absent()
            .map_err(|fault| observation.reject(C1RetainedError::Environment(fault)))?;
        self.metabolism_baseline.verify_fixed_c93(&self.live.metabolism, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Metabolism(fault)))?;
        self.feedback_baseline.verify_fixed_c93(
            &self.live.pcl, &self.live.cig, &self.live.linearity, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Feedback(fault)))?;
        self.sleep_baseline.verify_declared_c93(
            &self.live.sleep_cycle, &self.live.last_metabolism_state, self.live.cycle)
            .map_err(|fault| observation.reject(C1RetainedError::Sleep(fault)))?;
        let field = self.live.field_heart.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingField))?;
        let memory = self.live.attractor_memory.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingAttractorMemory))?;
        self.field_image.matches_declared_values(field)
            .map_err(|fault| observation.reject(C1RetainedError::FieldExport(fault)))?;
        self.attractor_image.matches_declared_values(memory)
            .map_err(|fault| observation.reject(C1RetainedError::Attractor(fault)))?;
        self.anchor.matches_declared_values(&self.live.field_rule_provenance)
            .map_err(|fault| observation.reject(C1RetainedError::Provenance(fault)))?;
        self.live.c1_validate_clock_image(&self.clock_image)
            .map_err(|fault| observation.reject(C1RetainedError::Environment(fault)))?;
        let manager = self.live.deep_thinking.as_ref()
            .ok_or_else(|| observation.reject(C1RetainedError::MissingDeepThinking))?;
        self.history_route.verify_ready_c93(manager, self.live.cycle, expected_ordinal)
            .map_err(|fault| observation.reject(C1RetainedError::History(fault)))?;
        self.cell_checkpoint.verify_ready_c93(&self.live.cell, self.live.cycle, expected_ordinal)
            .map_err(|fault| observation.reject(C1RetainedError::Cell(fault)))?;
        self.astro_baseline.verify_ready_c93(
            &self.live.astrocyte, &self.live.last_awake_h, self.live.cycle, expected_ordinal)
            .map_err(|fault| observation.reject(C1RetainedError::Astro(fault)))?;
        observation.complete()
    }

    /// Execute one local suffix cycle on the retained original and its routes.
    /// Numerical completion leaves PendingReadback and returns a held addressed
    /// subset writer. There is no release until the full C1 obligations exist.
    /// Native panics unwind through the common suffix permit.
    #[cfg(all(feature = "c1-cell-transaction-v1",
        feature = "c1-metabolism-checkpoint-v1", feature = "c1-feedback-checkpoint-v1",
        feature = "c1-sleep-checkpoint-v1", feature = "c1-sleep-writer-fence-v1",
        feature = "c1-astrocyte-checkpoint-v1"))]
    pub(crate) fn run_addressed_suffix_cycle<'hold, 'bank, 'cortex>(
        &'hold mut self,
        expected_ordinal: usize,
        task_input: &'hold crate::sensory_cortex::c1_inputs::C1TaskInput<'bank, 'cortex>,
        primary: &'hold mut crate::c1_replay_rng::native::C1PrimaryForward,
        journal: &'hold mut crate::deep_thinking::c1_journal::C1DeepThinkingJournal,
        attractor: &'hold mut crate::attractor_memory::c1_journal::C1AttractorJournal,
        readback_grants: C1ReadbackGrants,
    ) -> Result<C1PendingReadback<'hold, 'live, 'bank, 'cortex>, C1RetainedError> {
        readback::check_grants(self.capture_reservation_bytes, readback_grants)
            .map_err(|fault| self.state.reject_readback(fault))?;
        if self.live.cycle == 93 {
            self.verify_addressed_ready_c93(expected_ordinal)?;
        }
        let mut permit = self.state.begin_suffix(expected_ordinal, self.live.cycle)?;
        suffix_entry::bind(&mut permit, &mut self.live.substrate_sensor,
            task_input, expected_ordinal, self.live.cycle)?;
        let result = self.live.run_cycle_c1(
            &mut permit, task_input, primary, journal, &mut self.history_route,
            attractor, &mut self.cell_checkpoint, &mut self.astro_baseline,
        )?;
        permit.complete(self.live.cycle)?;
        C1PendingReadback::new(self, task_input, primary, journal, attractor,
            result, expected_ordinal, readback_grants)
    }

    /// Reopen only the currently addressed restore routes on this same owner.
    /// All addressed restored checks precede the first leaf rearm. A late
    /// failure may leave an earlier private leaf Ready, but the common gate
    /// stays terminal; no rollback, recapture, callback or native owner escapes.
    /// This is not a full C93_ready/control image, RNG proof or cycle permit.
    #[cfg(all(feature = "c1-cell-transaction-v1",
        feature = "c1-metabolism-checkpoint-v1", feature = "c1-feedback-checkpoint-v1",
        feature = "c1-sleep-checkpoint-v1", feature = "c1-sleep-writer-fence-v1",
        feature = "c1-astrocyte-checkpoint-v1"))]
    pub(crate) fn rearm_addressed_after_restore(&mut self, next_ordinal: usize)
        -> Result<(), C1RetainedError>
    {
        // This common observation also binds retired History/Cell/Astro to
        // the retained ordinal. Its errors latch before any leaf is rearmed.
        self.verify_addressed_restored_c93()?;
        let mut rearm = self.state.begin_rearm(next_ordinal)?;
        let next = rearm.next_ordinal();
        let manager = self.live.deep_thinking.as_ref()
            .ok_or_else(|| rearm.reject(C1RetainedError::MissingDeepThinking))?;
        self.history_route.rearm_after_restore(manager, self.live.cycle, next)
            .map_err(|fault| rearm.reject(C1RetainedError::History(fault)))?;
        rearm.mark_ready(C1RearmLeaf::History)?;
        self.cell_checkpoint.rearm_cell_only(&mut self.live.cell, self.live.cycle, next)
            .map_err(|fault| rearm.reject(C1RetainedError::Cell(fault)))?;
        rearm.mark_ready(C1RearmLeaf::Cell)?;
        self.astro_baseline.rearm_pair_only(
            &self.live.astrocyte, &self.live.last_awake_h, self.live.cycle, next)
            .map_err(|fault| rearm.reject(C1RetainedError::Astro(fault)))?;
        rearm.mark_ready(C1RearmLeaf::Astro)?;
        rearm.complete()
    }

    /// Local live-observation/preparation/rearm fault, not the whole attempt's receipt.
    /// Frozen section getters remain diagnostic; they do not reopen this owner.
    pub(crate) fn preparation_fault(&self) -> Option<C1RetainedError> {
        self.state.first_fault()
    }

    /// No target or route parameter: all targets belong to the retained original.
    /// Errors, abandoned bindings and unwinding forbid another preparation on
    /// this owner. Drop never rolls native state back. This is not a full restore.
    pub(crate) fn prepare_addressed_rewind<'loan>(
        &'loan mut self,
        field_section: &[u8],
        provenance_section: &[u8],
        clock_section: &[u8],
        attractor_section: &[u8],
        root_values_section: &[u8],
        continuity_section: &[u8],
        hippocampus_section: &[u8],
        self_mod_section: &[u8],
        metacog_section: &[u8],
        hypothalamus_section: &[u8],
        immune_section: &[u8],
        meiosis_section: &[u8],
        eureka_section: &[u8],
        cep_section: &[u8],
        bequest_section: &[u8],
        #[cfg(feature = "c1-cell-transaction-v1")]
        autobiography_section: &[u8],
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        metabolism_section: &[u8],
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        feedback_section: &[u8],
        #[cfg(feature = "c1-sleep-checkpoint-v1")]
        sleep_section: &[u8],
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        astro_section: &[u8],
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        accuracy_section: &[u8],
        #[cfg(feature = "c1-cell-transaction-v1")]
        cell_sections: C1CellSections<'_>,
        heap_grants: C1RestoreGrants,
    ) -> Result<C1PartialRewind<'loan>, C1RetainedError> {
        let mut preparation = self.state.begin()?;
        if self.live.cycle != 95 {
            return Err(preparation.reject(C1RetainedError::WrongRestoreCycle));
        }
        if self.live.field_action_session.is_some() {
            return Err(preparation.reject(C1RetainedError::ActionSessionPresent));
        }
        let staged_grants = heap_grants.reservation()
            .map_err(|fault| preparation.reject(fault))?;
        // Captured images and retained evictions remain alive during staging.
        bounded_sum(self.capture_reservation_bytes, staged_grants, MAX_HEAP_GRANTS)
            .map_err(|fault| preparation.reject(fault))?;
        c1_config::check_current(C1ConfigPhase::Boundary)
            .map_err(|fault| preparation.reject(C1RetainedError::Config(fault)))?;
        self.live.c1_validate_rule_proposer_absent()
            .map_err(|fault| preparation.reject(C1RetainedError::Environment(fault)))?;
        if clock_section != &self.clock_image[..] {
            return Err(preparation.reject(C1RetainedError::ClockSectionMismatch));
        }
        self.live.c1_validate_clock_image(clock_section)
            .map_err(|fault| preparation.reject(C1RetainedError::Environment(fault)))?;
        let staged_continuity = self.continuity_baseline.prepare_restore(continuity_section, heap_grants.continuity_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Continuity(fault)))?;
        let staged_hippocampus = self.hippocampus_baseline.prepare_restore(hippocampus_section, heap_grants.hippocampus_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Hippocampus(fault)))?;
        let staged_self_mod = self.self_mod_baseline.prepare_restore(self_mod_section, heap_grants.self_mod_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::SelfMod(fault)))?;
        let staged_cep = self.cep_baseline.prepare_restore(cep_section, heap_grants.cep_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Cep(fault)))?;
        let staged_bequest = self.bequest_baseline.prepare_restore(bequest_section, heap_grants.bequest_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Bequest(fault)))?;
        let staged_eureka = self.eureka_baseline.prepare_restore(eureka_section, heap_grants.eureka_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Eureka(fault)))?;
        let staged_meiosis = self.meiosis_baseline.prepare_restore(meiosis_section, heap_grants.meiosis_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Meiosis(fault)))?;
        let staged_immune = self.immune_baseline.prepare_restore(immune_section, heap_grants.immune_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Immune(fault)))?;
        let staged_metacog = self.metacog_baseline.prepare_restore(metacog_section, heap_grants.metacog_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::MetaCog(fault)))?;
        let staged_hypothalamus = self.hypothalamus_baseline.prepare_restore(hypothalamus_section, heap_grants.hypothalamus_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Hypothalamus(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let staged_autobiography = self.autobiography_baseline.prepare_restore(autobiography_section, heap_grants.autobiography_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Autobiography(fault)))?;
        let staged_field = self.field_image.prepare_restore(field_section, heap_grants.sections.field)
            .map_err(|fault| preparation.reject(C1RetainedError::FieldRestore(fault)))?;
        let staged_attractor = self.attractor_image.prepare_restore(attractor_section, heap_grants.sections.attractor)
            .map_err(|fault| preparation.reject(C1RetainedError::Attractor(fault)))?;
        let staged_active = self.active_baseline.prepare_restore(heap_grants.active_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Active(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let staged_cell = self.cell_checkpoint.prepare_restore(cell_sections, heap_grants.cell_copy_heap)
            .map_err(|fault| preparation.reject(C1RetainedError::Cell(fault)))?;
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        let staged_metabolism = self.metabolism_baseline.prepare_restore(metabolism_section)
            .map_err(|fault| preparation.reject(C1RetainedError::Metabolism(fault)))?;
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        let staged_feedback = self.feedback_baseline.prepare_restore(feedback_section)
            .map_err(|fault| preparation.reject(C1RetainedError::Feedback(fault)))?;
        #[cfg(feature = "c1-sleep-checkpoint-v1")]
        let staged_sleep = self.sleep_baseline.prepare_restore(sleep_section)
            .map_err(|fault| preparation.reject(C1RetainedError::Sleep(fault)))?;
        let image_heap_bytes = bounded_sum(staged_field.allocated_heap_bytes(),
            staged_attractor.allocated_heap_bytes(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(image_heap_bytes, staged_active.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_continuity.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_hippocampus.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_self_mod.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_cep.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_bequest.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_eureka.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_meiosis.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_immune.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_metacog.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_hypothalamus.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_autobiography.retained_heap_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let retained_heap_upper_bound = bounded_sum(retained_heap_upper_bound,
            staged_cell.heap_request_bound(), staged_grants)
            .map_err(|fault| preparation.reject(fault))?;
        let split = self.root_baseline.bind_to(self.live, root_values_section)
            .map_err(|fault| preparation.reject(C1RetainedError::RootValues(fault)))?;
        let continuity = staged_continuity.bind_to(split.continuity, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Continuity(fault)))?;
        let hippocampus = staged_hippocampus.bind_to(split.hippocampus, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Hippocampus(fault)))?;
        let self_mod = staged_self_mod.bind_to(split.self_mod, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::SelfMod(fault)))?;
        let cep = staged_cep.bind_to(split.cep, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Cep(fault)))?;
        let bequest = staged_bequest.bind_to(split.bequest, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Bequest(fault)))?;
        let eureka = staged_eureka.bind_to(split.eureka_cal, split.recent_eureka_cycles, split.c1_recent_eureka_cycles_origin, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Eureka(fault)))?;
        let meiosis = staged_meiosis.bind_to(split.meiosis_gate, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Meiosis(fault)))?;
        let immune = staged_immune.bind_to(split.immune, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Immune(fault)))?;
        let metacog = staged_metacog.bind_to(split.metacog, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::MetaCog(fault)))?;
        let hypothalamus = staged_hypothalamus.bind_to(split.hypothalamus, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Hypothalamus(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let autobiography = staged_autobiography.bind_to(split.autobiography, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Autobiography(fault)))?;
        let field = staged_field.bind_to(split.field)
            .map_err(|fault| preparation.reject(C1RetainedError::FieldRestore(fault)))?;
        let attractor = staged_attractor.bind_to(split.attractor);
        let provenance = self.anchor.prepare_rewind(
            split.provenance, provenance_section,
        ).map_err(|fault| preparation.reject(C1RetainedError::Provenance(fault)))?;
        let thinking = self.history_route.prepare_manager_rewind(split.thinking, staged_active)
            .map_err(|fault| preparation.reject(C1RetainedError::History(fault)))?;
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        let accuracy = self.accuracy_route.prepare_rewind(split.cell, 95, accuracy_section)
            .map_err(|fault| preparation.reject(C1RetainedError::Accuracy(fault)))?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        let cell = staged_cell.bind_to(split.cell, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Cell(fault)))?;
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        let metabolism = staged_metabolism.bind_to(split.metabolism, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Metabolism(fault)))?;
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        let feedback = staged_feedback.bind_to(split.pcl, split.cig, split.linearity, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Feedback(fault)))?;
        #[cfg(feature = "c1-sleep-checkpoint-v1")]
        let sleep = staged_sleep.bind_to(split.sleep_cycle, split.last_metabolism_state, 95)
            .map_err(|fault| preparation.reject(C1RetainedError::Sleep(fault)))?;
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        let astro = self.astro_baseline.prepare_restore(
            split.astrocyte, split.last_awake_h, 95, astro_section)
            .map_err(|fault| preparation.reject(C1RetainedError::Astro(fault)))?;
        preparation.mark_prepared()?;
        Ok(C1PartialRewind { field, provenance, attractor, thinking, continuity, hippocampus, self_mod, metacog, hypothalamus, immune, meiosis, eureka, cep, bequest,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography,
            #[cfg(not(feature = "c1-cell-transaction-v1"))]
            accuracy,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell,
            #[cfg(feature = "c1-metabolism-checkpoint-v1")]
            metabolism,
            #[cfg(feature = "c1-feedback-checkpoint-v1")]
            feedback,
            root: split.values,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro,
            retained_heap_upper_bound, preparation })
    }
}

impl C1PartialRewind<'_> {
    /// Addressed staged heaps, including active tables, Continuity and Hippocampus.
    /// Not measured allocation/RSS. Capture and clone-peak grants stay charged.
    pub(crate) fn retained_heap_upper_bound(&self) -> usize { self.retained_heap_upper_bound }

    /// Preparation checks precede writes; fresh comparisons may still fail
    /// after writes. No automatic rollback on panic; the guard records an
    /// interrupted commit if unwinding runs Drop.
    /// An abort/kill still requires the external receipt and attempt ledger.
    /// Direct fixed root values, including cycle last, are restored here.
    /// Nested owners/RNG remain incomplete. Success never permits branch/rearm.
    pub(crate) fn commit_addressed_sections_only(self) -> Result<(), C1RetainedError> {
        let Self { field, provenance, attractor, thinking, continuity, hippocampus, self_mod, metacog, hypothalamus, immune, meiosis, eureka, cep, bequest,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography,
            #[cfg(not(feature = "c1-cell-transaction-v1"))]
            accuracy,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell,
            #[cfg(feature = "c1-metabolism-checkpoint-v1")]
            metabolism,
            #[cfg(feature = "c1-feedback-checkpoint-v1")]
            feedback,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro,
            root, mut preparation, .. } = self;
        preparation.begin_commit()?;
        #[cfg(feature = "c1-cell-transaction-v1")]
        autobiography.commit().map_err(|fault| preparation.reject(C1RetainedError::Autobiography(fault)))?;
        eureka.commit().map_err(|fault| preparation.reject(C1RetainedError::Eureka(fault)))?;
        meiosis.commit().map_err(|fault| preparation.reject(C1RetainedError::Meiosis(fault)))?;
        immune.commit().map_err(|fault| preparation.reject(C1RetainedError::Immune(fault)))?;
        metacog.commit().map_err(|fault| preparation.reject(C1RetainedError::MetaCog(fault)))?;
        hypothalamus.commit().map_err(|fault| preparation.reject(C1RetainedError::Hypothalamus(fault)))?;
        self_mod.commit().map_err(|fault| preparation.reject(C1RetainedError::SelfMod(fault)))?;
        hippocampus.commit().map_err(|fault| preparation.reject(C1RetainedError::Hippocampus(fault)))?;
        continuity.commit().map_err(|fault| preparation.reject(C1RetainedError::Continuity(fault)))?;
        field.commit();
        provenance.commit();
        attractor.commit();
        thinking.commit_deep_thinking_only();
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        accuracy.commit_queue_only();
        #[cfg(feature = "c1-cell-transaction-v1")]
        cell.commit_cell_only().map_err(|fault| preparation.reject(C1RetainedError::Cell(fault)))?;
        #[cfg(feature = "c1-metabolism-checkpoint-v1")]
        metabolism.commit_metabolism_only();
        #[cfg(feature = "c1-feedback-checkpoint-v1")]
        feedback.commit_feedback_only();
        #[cfg(feature = "c1-sleep-checkpoint-v1")]
        sleep.commit_sleep_only();
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        astro.commit_pair_only().map_err(|fault| preparation.reject(C1RetainedError::Astro(fault)))?;
        cep.commit().map_err(|fault| preparation.reject(C1RetainedError::Cep(fault)))?;
        bequest.commit().map_err(|fault| preparation.reject(C1RetainedError::Bequest(fault)))?;
        root.commit();
        preparation.complete_commit()
    }
}

#[cfg(test)]
mod grant_tests {
    use super::*;

    #[test]
    fn continuity_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            continuity_copy_heap: MAX_IMAGE_GRANTS - fixed,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.continuity_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.continuity_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            continuity_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.continuity_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn hippocampus_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            hippocampus_copy_heap: MAX_IMAGE_GRANTS - fixed,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.hippocampus_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.hippocampus_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            hippocampus_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.hippocampus_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn self_mod_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            self_mod_copy_heap: MAX_IMAGE_GRANTS - fixed,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.self_mod_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.self_mod_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            self_mod_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.self_mod_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }


    #[test]
    fn eureka_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            eureka_copy_heap: MAX_IMAGE_GRANTS - fixed,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.eureka_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.eureka_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            eureka_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.eureka_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }


    #[test]
    fn meiosis_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            meiosis_copy_heap: MAX_IMAGE_GRANTS - fixed,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.meiosis_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.meiosis_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            meiosis_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.meiosis_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }


    #[test]
    fn immune_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            immune_copy_heap: MAX_IMAGE_GRANTS - fixed,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.immune_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.immune_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            immune_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.immune_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }


    #[test]
    fn metacog_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            metacog_copy_heap: MAX_IMAGE_GRANTS - fixed,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.metacog_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.metacog_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            metacog_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.metacog_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn bequest_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            bequest_copy_heap: MAX_IMAGE_GRANTS - fixed,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            metacog_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.bequest_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.bequest_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            bequest_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            metacog_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.bequest_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn hypothalamus_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            hypothalamus_copy_heap: MAX_IMAGE_GRANTS - fixed,
            metacog_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.hypothalamus_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.hypothalamus_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            hypothalamus_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            metacog_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            self_mod_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.hypothalamus_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    #[test]
    fn autobiography_copy_shares_checkpoint_capture_and_staging_ceilings() {
        let fixed = std::mem::size_of::<C1HistoryRoute>()
            + std::mem::size_of::<C1RootValueCheckpoint>()
            + std::mem::size_of::<C1ContinuityCheckpoint>()
            + std::mem::size_of::<C1HippocampusCheckpoint>()
            + std::mem::size_of::<C1SelfModCheckpoint>()
            + std::mem::size_of::<C1MetaCogCheckpoint>() + std::mem::size_of::<C1HypothalamusCheckpoint>()
            + std::mem::size_of::<C1ImmuneCheckpoint>()
            + std::mem::size_of::<C1MeiosisCheckpoint>()
            + std::mem::size_of::<C1EurekaCheckpoint>() + std::mem::size_of::<C1CepCheckpoint>() + std::mem::size_of::<C1BequestCheckpoint>()
            + autobiography_checkpoint_inline_bytes()
            + metabolism_checkpoint_inline_bytes() + feedback_checkpoint_inline_bytes()
            + sleep_checkpoint_inline_bytes() + astro_checkpoint_inline_bytes()
            + checkpoint_component_inline_bytes().unwrap();
        let mut capture = C1CaptureGrants {
            autobiography_copy_heap: MAX_IMAGE_GRANTS - fixed,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(capture.reservation().is_ok());
        capture.autobiography_copy_heap += 1;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        capture.autobiography_copy_heap = usize::MAX;
        assert_eq!(capture.reservation(), Err(C1RetainedError::ComponentGrants));
        let minimum = required_staging_inline().unwrap();
        let mut stage = C1RestoreGrants {
            autobiography_copy_heap: MAX_HEAP_GRANTS - minimum - 300,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            hippocampus_copy_heap: 0,
            continuity_copy_heap: 0,
            sections: C1SectionGrants { field: 100, attractor: 200 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(stage.reservation(), Ok(MAX_HEAP_GRANTS));
        stage.autobiography_copy_heap += 1;
        assert_eq!(stage.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn addressed_grants_share_one_ceiling_and_reject_overflow() {
        assert_eq!(C1SectionGrants { field: 100, attractor: 200 }.checked_total(300), Ok(300));
        assert_eq!(C1SectionGrants { field: 100, attractor: 201 }.checked_total(300), Err(C1RetainedError::ComponentGrants));
        assert_eq!(C1SectionGrants { field: usize::MAX, attractor: 1 }.checked_total(usize::MAX), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn image_and_retained_history_reservations_share_the_owner_ceiling() {
        let inline = std::mem::size_of::<C1RetainedOriginal<'static>>();
        let mut grants = C1CaptureGrants { continuity_copy_heap: 0, images: C1SectionGrants { field: 100, attractor: 200 },
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            owner_inline: MAX_HEAP_GRANTS - 550, history_retained_heap: 100,
            history_image_heap: 50, active_copy_heap: 100,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0 };
        assert_eq!(grants.reservation(), Ok(MAX_HEAP_GRANTS));
        assert_eq!(bounded_sum(grants.reservation().unwrap(), 1, MAX_HEAP_GRANTS),
            Err(C1RetainedError::ComponentGrants));
        grants.history_retained_heap += 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.history_retained_heap = 0;
        grants.owner_inline = inline - 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn active_clone_peak_cannot_be_omitted_from_restore_or_capture_reservations() {
        let staging_inline = required_staging_inline().unwrap();
        let mut grants = C1RestoreGrants { continuity_copy_heap: 0, sections: C1SectionGrants { field: 100, attractor: 200 },
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            active_copy_heap: MAX_HEAP_GRANTS - 300 - staging_inline, staging_inline,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0 };
        assert_eq!(grants.reservation(), Ok(MAX_HEAP_GRANTS));
        grants.active_copy_heap += 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.active_copy_heap = usize::MAX;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        let captured = C1CaptureGrants { continuity_copy_heap: 0, images: C1SectionGrants { field: 0, attractor: 0 },
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: MAX_HEAP_GRANTS,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0 };
        assert_eq!(captured.reservation(), Err(C1RetainedError::ComponentGrants));
        let checkpoint_overflow = C1CaptureGrants { continuity_copy_heap: 0,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            images: C1SectionGrants { field: MAX_IMAGE_GRANTS, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 1,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert_eq!(checkpoint_overflow.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn root_and_history_checkpoint_storage_share_the_existing_ceiling() {
        let root_bytes = std::mem::size_of::<C1RootValueCheckpoint>();
        let mut grants = C1CaptureGrants { continuity_copy_heap: 0,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            images: C1SectionGrants { field: MAX_IMAGE_GRANTS - root_bytes - checkpoint_component_inline_bytes().unwrap() - metabolism_checkpoint_inline_bytes() - feedback_checkpoint_inline_bytes() - sleep_checkpoint_inline_bytes() - astro_checkpoint_inline_bytes() - std::mem::size_of::<C1ContinuityCheckpoint>()
            - std::mem::size_of::<C1HippocampusCheckpoint>()
            - std::mem::size_of::<C1SelfModCheckpoint>()
            - std::mem::size_of::<C1MetaCogCheckpoint>() - std::mem::size_of::<C1HypothalamusCheckpoint>() - std::mem::size_of::<C1ImmuneCheckpoint>() - std::mem::size_of::<C1MeiosisCheckpoint>() - std::mem::size_of::<C1EurekaCheckpoint>() - std::mem::size_of::<C1CepCheckpoint>() - std::mem::size_of::<C1BequestCheckpoint>()
            - autobiography_checkpoint_inline_bytes() - std::mem::size_of::<C1HistoryRoute>() - 100, attractor: 0 },
            owner_inline: std::mem::size_of::<C1RetainedOriginal<'static>>(),
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 100,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(grants.reservation().is_ok());
        grants.images.field += 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.images.field -= 1;
        grants.history_image_heap = 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.history_image_heap = 0;
        grants.history_retained_heap = 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.history_retained_heap = usize::MAX;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[test]
    fn root_binding_and_comparison_scratch_share_the_stage_ceiling() {
        let minimum = required_staging_inline().unwrap();
        assert!(minimum > root_values::IMAGE_BYTES);
        let mut grants = C1RestoreGrants { continuity_copy_heap: 0,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            sections: C1SectionGrants { field: MAX_HEAP_GRANTS - minimum, attractor: 0 },
            active_copy_heap: 0, staging_inline: minimum,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell_copy_heap: 0,
        };
        assert_eq!(grants.reservation(), Ok(MAX_HEAP_GRANTS));
        grants.staging_inline -= 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.staging_inline = minimum + 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.staging_inline = usize::MAX;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.staging_inline = minimum;
        assert_eq!(bounded_sum(grants.reservation().unwrap(), 1, MAX_HEAP_GRANTS),
            Err(C1RetainedError::ComponentGrants));
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    #[test]
    fn cell_baseline_heap_shares_checkpoint_and_whole_owner_ceilings() {
        let inline = std::mem::size_of::<C1RetainedOriginal<'static>>();
        let mut grants = C1CaptureGrants { continuity_copy_heap: 0,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 }, owner_inline: inline,
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0,
            cell_copy_heap: MAX_IMAGE_GRANTS - checkpoint_component_inline_bytes().unwrap()
                - std::mem::size_of::<C1RootValueCheckpoint>() - metabolism_checkpoint_inline_bytes() - feedback_checkpoint_inline_bytes() - sleep_checkpoint_inline_bytes() - astro_checkpoint_inline_bytes() - std::mem::size_of::<C1ContinuityCheckpoint>()
            - std::mem::size_of::<C1HippocampusCheckpoint>()
            - std::mem::size_of::<C1SelfModCheckpoint>()
            - std::mem::size_of::<C1MetaCogCheckpoint>() - std::mem::size_of::<C1HypothalamusCheckpoint>() - std::mem::size_of::<C1ImmuneCheckpoint>() - std::mem::size_of::<C1MeiosisCheckpoint>() - std::mem::size_of::<C1EurekaCheckpoint>() - std::mem::size_of::<C1CepCheckpoint>() - std::mem::size_of::<C1BequestCheckpoint>()
            - autobiography_checkpoint_inline_bytes() - std::mem::size_of::<C1HistoryRoute>(),
            #[cfg(feature = "c1-sleep-checkpoint-v1")]
            sleep_copy_heap: 0,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(grants.reservation().is_ok());
        grants.cell_copy_heap += 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.cell_copy_heap = 1;
        grants.history_retained_heap = MAX_HEAP_GRANTS - inline;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[cfg(feature = "c1-sleep-checkpoint-v1")]
    #[test]
    fn sleep_baseline_heap_shares_checkpoint_and_whole_owner_ceilings() {
        let inline = std::mem::size_of::<C1RetainedOriginal<'static>>();
        let mut grants = C1CaptureGrants { continuity_copy_heap: 0,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            images: C1SectionGrants { field: 0, attractor: 0 }, owner_inline: inline,
            history_retained_heap: 0, history_image_heap: 0, active_copy_heap: 0, cell_copy_heap: 0,
            sleep_copy_heap: MAX_IMAGE_GRANTS - checkpoint_component_inline_bytes().unwrap()
                - std::mem::size_of::<C1RootValueCheckpoint>() - metabolism_checkpoint_inline_bytes()
                - feedback_checkpoint_inline_bytes() - sleep_checkpoint_inline_bytes() - astro_checkpoint_inline_bytes() - std::mem::size_of::<C1ContinuityCheckpoint>()
            - std::mem::size_of::<C1HippocampusCheckpoint>()
            - std::mem::size_of::<C1SelfModCheckpoint>()
            - std::mem::size_of::<C1MetaCogCheckpoint>() - std::mem::size_of::<C1HypothalamusCheckpoint>() - std::mem::size_of::<C1ImmuneCheckpoint>() - std::mem::size_of::<C1MeiosisCheckpoint>() - std::mem::size_of::<C1EurekaCheckpoint>() - std::mem::size_of::<C1CepCheckpoint>() - std::mem::size_of::<C1BequestCheckpoint>()
            - autobiography_checkpoint_inline_bytes() - std::mem::size_of::<C1HistoryRoute>(),
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro_copy_heap: 0,
        };
        assert!(grants.reservation().is_ok());
        grants.sleep_copy_heap += 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.sleep_copy_heap = 1;
        grants.history_retained_heap = MAX_HEAP_GRANTS - inline;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.sleep_copy_heap = usize::MAX;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    #[test]
    fn cell_staging_cannot_spend_the_other_sections_budget_again() {
        let minimum = required_staging_inline().unwrap();
        let mut grants = C1RestoreGrants { continuity_copy_heap: 0,
            hippocampus_copy_heap: 0,
            self_mod_copy_heap: 0,
            metacog_copy_heap: 0,
            hypothalamus_copy_heap: 0,
            immune_copy_heap: 0,
            meiosis_copy_heap: 0,
            eureka_copy_heap: 0,
            cep_copy_heap: 0,
            bequest_copy_heap: 0,
            #[cfg(feature = "c1-cell-transaction-v1")]
            autobiography_copy_heap: 0,
            sections: C1SectionGrants { field: 300, attractor: 400 }, active_copy_heap: 500,
            staging_inline: minimum, cell_copy_heap: MAX_HEAP_GRANTS - minimum - 1200,
        };
        assert_eq!(grants.reservation(), Ok(MAX_HEAP_GRANTS));
        grants.cell_copy_heap += 1;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
        grants.cell_copy_heap = usize::MAX;
        assert_eq!(grants.reservation(), Err(C1RetainedError::ComponentGrants));
    }
}
