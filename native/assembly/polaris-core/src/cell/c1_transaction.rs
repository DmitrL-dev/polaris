//! Checked Cell-local restore/reuse of 29 declared native fields, not full C1.
//! The original Cell must remain in the enclosing retained Organism's slot.
//! No native constructor, serde decoder, Clone of Cell or RNG is added here.
//! Opaque storage, unique capture and whole-attempt authority remain external.
//! Source proposal only; compilation, native fixtures and shams remain NOT_RUN.

use super::PolarRecurrentCell;
use super::c1_accuracy::{C1AccuracyFault, C1AccuracyRoute, C1BoundAccuracyRewind,
    IMAGE_BYTES as ACCURACY_IMAGE_BYTES, PREPARE_SCRATCH_BYTES as ACCURACY_SCRATCH};
use super::c1_bptt::{self, C1BpttFault, C1BpttNeeds, C1BpttRoute, C1BoundBpttRewind};
use super::c1_values::{self, C1BoundCellValues, C1CellValueCheckpoint,
    C1CellValueFault, C1CellValueNeeds, C1StagedCellValues};
use crate::synaptic_tagging::c1_checkpoint::{self as tagger, C1BoundTagger,
    C1StagedTagger, C1TaggerCheckpoint, C1TaggerFault, C1TaggerNeeds};
use std::mem::size_of;

const MAX_HEAP: usize = 500_000_000;
const MAX_CHECKPOINT: usize = 200_000_000;
const MAX_BRANCHES: usize = 8;
pub(crate) const HEADER_BYTES: usize = 56;
type Result<T> = std::result::Result<T, C1CellFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1CellFault {
    CaptureCycle, Cycle, Owner, Phase, Overflow, Grant, Image,
    AbandonedPrepare, AbandonedBinding, InterruptedOperation, InterruptedCommit,
    Values(C1CellValueFault), Tagger(C1TaggerFault),
    Accuracy(C1AccuracyFault), Bptt(C1BpttFault),
}

/// Named requests and conservative bounds, not allocator overhead or RSS.
/// Component inline owners are embedded in this checkpoint and charged once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1CellNeeds {
    pub(crate) values: C1CellValueNeeds,
    pub(crate) tagger: C1TaggerNeeds,
    pub(crate) bptt: C1BpttNeeds,
    pub(crate) baseline_heap_request: usize,
    pub(crate) restore_heap_request: usize,
    pub(crate) baseline_inline_bytes: usize,
    pub(crate) checkpoint_storage_request: usize,
}

/// Framed views of four declared-value sections. The BPTT slot's control state
/// is not serialized here; a successful rewind alone keeps the common gate closed.
/// These bytes select retained baselines, never construct a replacement Cell.
#[derive(Clone, Copy)]
pub(crate) struct C1CellSections<'a> {
    pub(crate) header: &'a [u8],
    pub(crate) values: &'a [u8],
    pub(crate) tagger: &'a [u8],
    pub(crate) accuracy: &'a [u8],
    pub(crate) bptt: &'a [u8],
}

/// Selected read boundary, never a native-cycle permit or restore authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum C1CellReadBoundary { Ready93, Restored93, Ready94, Complete95 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1CellControlPhase {
    Ready, Active, Updated, Complete, Preparing, Prepared, Committing, Committed, Poisoned,
}
/// Raw five-field common State projection only; leaf controls remain separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1CellControlSnapshot {
    pub(crate) phase: C1CellControlPhase,
    pub(crate) completed_cycle: usize,
    pub(crate) active_cycle: usize,
    pub(crate) first_fault: Option<C1CellFault>,
    pub(crate) branch_ordinal: usize,
}
pub(crate) struct C1CellCurrentValues<'out> {
    pub(crate) header: &'out [u8],
    pub(crate) values: &'out [u8],
    pub(crate) tagger: &'out [u8],
    pub(crate) accuracy: &'out [u8],
    pub(crate) bptt: &'out [u8],
    pub(crate) control: C1CellControlSnapshot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Ready, Active, Updated, Complete, Preparing, Prepared, Committing, Committed, Poisoned }
struct State {
    phase: Phase, completed_cycle: usize, active_cycle: usize,
    first_fault: Option<C1CellFault>, branch_ordinal: usize,
}
struct Preparation<'a> { state: &'a mut State }

pub(crate) struct C1CellCheckpoint {
    owner: *const PolarRecurrentCell,
    values: C1CellValueCheckpoint,
    tagger: C1TaggerCheckpoint,
    accuracy: C1AccuracyRoute,
    bptt: C1BpttRoute,
    header: [u8; HEADER_BYTES],
    accuracy_image: [u8; ACCURACY_IMAGE_BYTES],
    needs: C1CellNeeds,
    state: State,
}

/// All allocating copies precede the disjoint mutable binding. The immutable
/// wire sections stay borrowed until binding, so they cannot change meanwhile.
pub(crate) struct C1StagedCellRestore<'loan, 'image> {
    owner: *const PolarRecurrentCell,
    values: C1StagedCellValues,
    tagger: C1StagedTagger,
    accuracy: &'loan mut C1AccuracyRoute,
    bptt: &'loan mut C1BpttRoute,
    accuracy_section: &'image [u8],
    bptt_section: &'image [u8],
    heap_request: usize,
    preparation: Preparation<'loan>,
}

pub(crate) struct C1BoundCellRestore<'loan> {
    values: C1BoundCellValues<'loan>,
    tagger: C1BoundTagger<'loan>,
    accuracy: C1BoundAccuracyRewind<'loan>,
    bptt: C1BoundBpttRewind<'loan>,
    preparation: Preparation<'loan>,
}

fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(C1CellFault::Overflow)
}
fn bounded(a: usize, b: usize, ceiling: usize) -> Result<usize> {
    let value = plus(a, b)?;
    if value > ceiling { Err(C1CellFault::Grant) } else { Ok(value) }
}

/// Additional named staging owner and comparison scratch. The bound owner is
/// charged by its enclosing transaction. Compiler temporaries/stack high-water
/// and allocator costs require later native measurement; this is not that bound.
pub(crate) fn named_stage_and_scratch_bytes() -> Result<usize> {
    plus(size_of::<C1StagedCellRestore<'static, 'static>>(),
        plus(ACCURACY_SCRATCH, HEADER_BYTES)?)
}

pub(crate) fn checkpoint_inline_bytes() -> Result<usize> {
    plus(size_of::<C1CellCheckpoint>(), size_of::<c1_bptt::C1BpttSlot>())
}

pub(crate) fn checkpoint_needs(cell: &PolarRecurrentCell) -> Result<C1CellNeeds> {
    let values = c1_values::checkpoint_needs(cell).map_err(C1CellFault::Values)?;
    let tagger = tagger::checkpoint_needs(&cell.tagger).map_err(C1CellFault::Tagger)?;
    let bptt = c1_bptt::checkpoint_needs(cell).map_err(C1CellFault::Bptt)?;
    let baseline_heap_request = plus(plus(values.baseline_heap_request,
        tagger.baseline_request_bound)?, bptt.baseline_heap_request)?;
    let restore_heap_request = plus(values.restore_heap_request, tagger.staging_request_bound)?;
    let baseline_inline_bytes = size_of::<C1CellCheckpoint>();
    let checkpoint_storage_request = plus(baseline_heap_request, checkpoint_inline_bytes()?)?;
    Ok(C1CellNeeds { values, tagger, bptt, baseline_heap_request, restore_heap_request,
        baseline_inline_bytes, checkpoint_storage_request })
}

fn section_header(lengths: [usize; 4]) -> [u8; HEADER_BYTES] {
    let mut image = [0; HEADER_BYTES];
    image[..8].copy_from_slice(b"C1CTX001");
    image[8..16].copy_from_slice(&29_u64.to_le_bytes());
    image[16..24].copy_from_slice(&1_u64.to_le_bytes());
    for (index, value) in lengths.into_iter().enumerate() {
        image[24 + 8 * index..32 + 8 * index].copy_from_slice(&(value as u64).to_le_bytes());
    }
    image
}

impl State {
    fn new() -> Self { Self { phase: Phase::Ready, completed_cycle: 93,
        active_cycle: 0, first_fault: None, branch_ordinal: 0 } }
    fn poison(&mut self, fault: C1CellFault) -> C1CellFault {
        self.phase = Phase::Poisoned;
        *self.first_fault.get_or_insert(fault)
    }
    fn fail<T>(&mut self, fault: C1CellFault) -> Result<T> { Err(self.poison(fault)) }
    fn require(&mut self, phase: Phase) -> Result<()> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase == Phase::Poisoned { return self.fail(C1CellFault::InterruptedOperation); }
        if self.phase != phase { return self.fail(C1CellFault::Phase); }
        Ok(())
    }
    fn begin_prepare(&mut self) -> Result<Preparation<'_>> {
        self.require(Phase::Complete)?;
        if self.completed_cycle != 95 || self.active_cycle != 0 { return self.fail(C1CellFault::Cycle); }
        self.phase = Phase::Preparing;
        Ok(Preparation { state: self })
    }
}
impl Preparation<'_> {
    fn reject(&mut self, fault: C1CellFault) -> C1CellFault { self.state.poison(fault) }
    fn transition(&mut self, from: Phase, to: Phase) -> Result<()> {
        self.state.require(from)?;
        self.state.phase = to;
        Ok(())
    }
}
impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        let fault = match self.state.phase {
            Phase::Committed => return,
            Phase::Preparing => C1CellFault::AbandonedPrepare,
            Phase::Prepared => C1CellFault::AbandonedBinding,
            Phase::Committing => C1CellFault::InterruptedCommit,
            _ => C1CellFault::Phase,
        };
        self.state.poison(fault);
    }
}

impl C1CellCheckpoint {
    /// Aggregate grants are checked before the first allocation. The BPTT slot
    /// is armed last; any capture error/panic is terminal for the outer attempt.
    pub(crate) fn capture_at_c93(cell: &mut PolarRecurrentCell, actual_cycle: usize,
        heap_grant: usize, checkpoint_grant: usize) -> Result<Self>
    {
        if actual_cycle != 93 { return Err(C1CellFault::CaptureCycle); }
        let needs = checkpoint_needs(cell)?;
        if heap_grant > MAX_HEAP || checkpoint_grant > MAX_CHECKPOINT
            || needs.baseline_heap_request > heap_grant
            || needs.checkpoint_storage_request > checkpoint_grant { return Err(C1CellFault::Grant); }
        let owner = cell as *const PolarRecurrentCell;
        let accuracy = C1AccuracyRoute::capture_at_c93(cell, actual_cycle, size_of::<C1AccuracyRoute>())
            .map_err(C1CellFault::Accuracy)?;
        let accuracy_image = accuracy.canonical_bytes();
        let values = C1CellValueCheckpoint::capture_at_c93(cell, actual_cycle,
            needs.values.baseline_heap_request, needs.values.checkpoint_storage_request)
            .map_err(C1CellFault::Values)?;
        let tagger = C1TaggerCheckpoint::capture_at_c93(&cell.tagger, actual_cycle,
            needs.tagger.baseline_request_bound, needs.tagger.image_bytes)
            .map_err(C1CellFault::Tagger)?;
        let bptt = C1BpttRoute::capture_at_c93(cell, actual_cycle,
            needs.bptt.baseline_heap_request, needs.bptt.checkpoint_storage_request)
            .map_err(C1CellFault::Bptt)?;
        let header = section_header([values.canonical_bytes().len(), tagger.canonical_bytes().len(),
            accuracy_image.len(), bptt.canonical_bytes().len()]);
        Ok(Self { owner, values, tagger, accuracy, bptt, header, accuracy_image, needs, state: State::new() })
    }

    pub(crate) fn needs(&self) -> C1CellNeeds { self.needs }

    pub(crate) fn current_bptt_control_frame_bytes(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize) -> Result<usize>
    {
        let boundary = self.current_read_boundary(cell, actual_cycle)?;
        self.bptt.current_control_frame_bytes(cell, boundary, self.state.branch_ordinal)
            .map_err(C1CellFault::Bptt)
    }

    pub(crate) fn current_bptt_control_frame<'out>(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize, output: &'out mut [u8]) -> Result<c1_bptt::C1BpttControlFrame<'out>>
    {
        let boundary = self.current_read_boundary(cell, actual_cycle)?;
        self.bptt.current_control_frame(cell, boundary, self.state.branch_ordinal, output)
            .map_err(C1CellFault::Bptt)
    }

    fn current_read_boundary(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize) -> Result<C1CellReadBoundary>
    {
        if !std::ptr::eq(self.owner, cell) { return Err(C1CellFault::Owner); }
        if let Some(fault) = self.first_fault() { return Err(fault); }
        if self.state.branch_ordinal >= MAX_BRANCHES || self.state.active_cycle != 0 {
            return Err(C1CellFault::Cycle);
        }
        match (actual_cycle, self.state.phase, self.state.completed_cycle) {
            (93, Phase::Ready, 93) => Ok(C1CellReadBoundary::Ready93),
            (93, Phase::Committed, 95) => Ok(C1CellReadBoundary::Restored93),
            (94, Phase::Ready, 94) => Ok(C1CellReadBoundary::Ready94),
            (95, Phase::Complete, 95) => Ok(C1CellReadBoundary::Complete95),
            _ => Err(C1CellFault::Cycle),
        }
    }

    fn current_control_snapshot(&self) -> C1CellControlSnapshot {
        let State { phase, completed_cycle, active_cycle, first_fault, branch_ordinal } = &self.state;
        C1CellControlSnapshot {
            phase: match phase {
                Phase::Ready => C1CellControlPhase::Ready,
                Phase::Active => C1CellControlPhase::Active,
                Phase::Updated => C1CellControlPhase::Updated,
                Phase::Complete => C1CellControlPhase::Complete,
                Phase::Preparing => C1CellControlPhase::Preparing,
                Phase::Prepared => C1CellControlPhase::Prepared,
                Phase::Committing => C1CellControlPhase::Committing,
                Phase::Committed => C1CellControlPhase::Committed,
                Phase::Poisoned => C1CellControlPhase::Poisoned,
            },
            completed_cycle: *completed_cycle, active_cycle: *active_cycle,
            first_fault: *first_fault, branch_ordinal: *branch_ordinal,
        }
    }

    fn current_sizes(&self, cell: &PolarRecurrentCell, actual_cycle: usize)
        -> Result<(C1CellReadBoundary, [usize; 4], usize)>
    {
        let boundary = self.current_read_boundary(cell, actual_cycle)?;
        let ordinal = self.state.branch_ordinal;
        let values = self.values.current_image_bytes(cell).map_err(C1CellFault::Values)?;
        let tagger = self.tagger.current_image_bytes(&cell.tagger).map_err(C1CellFault::Tagger)?;
        self.accuracy.current_image(cell, boundary, ordinal).map_err(C1CellFault::Accuracy)?;
        let bptt = self.bptt.current_image_bytes(cell, boundary, ordinal).map_err(C1CellFault::Bptt)?;
        let lengths = [values, tagger, ACCURACY_IMAGE_BYTES, bptt];
        let mut total = HEADER_BYTES;
        for length in lengths { total = bounded(total, length, MAX_CHECKPOINT)?; }
        Ok((boundary, lengths, total))
    }

    pub(crate) fn current_values_frame_bytes(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize) -> Result<usize>
    {
        Ok(self.current_sizes(cell, actual_cycle)?.2)
    }

    /// Caller-owned current declared values. An Err never publishes a frame;
    /// output rollback is not promised. No native owner or leaf control escapes.
    pub(crate) fn current_values_frame<'out>(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize, output: &'out mut [u8]) -> Result<C1CellCurrentValues<'out>>
    {
        let (boundary, lengths, total) = self.current_sizes(cell, actual_cycle)?;
        if output.len() != total { return Err(C1CellFault::Image); }
        let (header, rest) = output.split_at_mut(HEADER_BYTES);
        let (values, rest) = rest.split_at_mut(lengths[0]);
        let (tagger, rest) = rest.split_at_mut(lengths[1]);
        let (accuracy, bptt) = rest.split_at_mut(lengths[2]);
        self.values.current_image_into(cell, values).map_err(C1CellFault::Values)?;
        self.tagger.current_image_into(&cell.tagger, tagger).map_err(C1CellFault::Tagger)?;
        accuracy.copy_from_slice(&self.accuracy.current_image(cell, boundary,
            self.state.branch_ordinal).map_err(C1CellFault::Accuracy)?);
        self.bptt.current_image_into(cell, boundary, self.state.branch_ordinal, bptt)
            .map_err(C1CellFault::Bptt)?;
        // Publish the aggregate header only after all four live sections finish.
        header.copy_from_slice(&section_header(lengths));
        Ok(C1CellCurrentValues { header, values, tagger, accuracy, bptt,
            control: self.current_control_snapshot() })
    }

    pub(crate) fn sections(&self) -> C1CellSections<'_> {
        C1CellSections { header: &self.header, values: self.values.canonical_bytes(),
            tagger: self.tagger.canonical_bytes(), accuracy: &self.accuracy_image,
            bptt: self.bptt.canonical_bytes() }
    }
    pub(crate) fn first_fault(&self) -> Option<C1CellFault> {
        self.state.first_fault.or_else(|| (self.state.phase == Phase::Poisoned)
            .then_some(C1CellFault::InterruptedOperation))
    }

    pub(crate) fn begin_cycle(&mut self, cell: &PolarRecurrentCell, cycle: usize) -> Result<()> {
        self.state.require(Phase::Ready)?;
        if !(94..=95).contains(&cycle) || self.state.completed_cycle.checked_add(1) != Some(cycle)
            || self.state.active_cycle != 0 || self.state.branch_ordinal >= MAX_BRANCHES {
            return self.state.fail(C1CellFault::Cycle);
        }
        // A caught panic cannot leave this common gate reusable.
        self.state.phase = Phase::Poisoned;
        self.accuracy.begin_cycle(cell, cycle)
            .map_err(|fault| self.state.poison(C1CellFault::Accuracy(fault)))?;
        self.bptt.begin_cycle(cell, cycle)
            .map_err(|fault| self.state.poison(C1CellFault::Bptt(fault)))?;
        self.state.active_cycle = cycle;
        self.state.phase = Phase::Active;
        Ok(())
    }

    pub(crate) fn update_neural_hunger(&mut self, cell: &mut PolarRecurrentCell,
        cycle: usize, accuracy: f32, myelin: f32, eurekas: usize) -> Result<()>
    {
        self.state.require(Phase::Active)?;
        if cycle != self.state.active_cycle { return self.state.fail(C1CellFault::Cycle); }
        self.state.phase = Phase::Poisoned;
        self.accuracy.update_neural_hunger(cell, cycle, accuracy, myelin, eurekas)
            .map_err(|fault| self.state.poison(C1CellFault::Accuracy(fault)))?;
        self.state.phase = Phase::Updated;
        Ok(())
    }

    pub(crate) fn finish_cycle(&mut self, cell: &PolarRecurrentCell, cycle: usize) -> Result<()> {
        self.state.require(Phase::Updated)?;
        if cycle != self.state.active_cycle { return self.state.fail(C1CellFault::Cycle); }
        self.state.phase = Phase::Poisoned;
        self.accuracy.finish_cycle(cell, cycle)
            .map_err(|fault| self.state.poison(C1CellFault::Accuracy(fault)))?;
        self.bptt.finish_cycle(cell, cycle)
            .map_err(|fault| self.state.poison(C1CellFault::Bptt(fault)))?;
        self.state.completed_cycle = cycle;
        self.state.active_cycle = 0;
        self.state.phase = if cycle == 95 { Phase::Complete } else { Phase::Ready };
        Ok(())
    }

    /// Observe this Cell's restored intermediate state, including both retired
    /// queue routes. Success leaves Committed/Restored/Consumed unchanged.
    /// The ordinal is data only; the enclosing guard latches errors. A standalone
    /// caller-supplied cycle is not an observation of the Organism root cycle.
    pub(crate) fn verify_restored_c93(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize) -> Result<usize>
    {
        if let Some(fault) = self.first_fault() { return Err(fault); }
        if self.state.phase != Phase::Committed { return Err(C1CellFault::Phase); }
        if actual_cycle != 93 || self.state.completed_cycle != 95 || self.state.active_cycle != 0
            || self.state.branch_ordinal >= MAX_BRANCHES { return Err(C1CellFault::Cycle); }
        if !std::ptr::eq(self.owner, cell) { return Err(C1CellFault::Owner); }
        // Saved framing consistency is checked separately from live values.
        let header = section_header([self.values.canonical_bytes().len(),
            self.tagger.canonical_bytes().len(), self.accuracy_image.len(),
            self.bptt.canonical_bytes().len()]);
        if header != self.header || self.accuracy.canonical_bytes() != self.accuracy_image {
            return Err(C1CellFault::Image);
        }
        self.values.matches_current(cell).map_err(C1CellFault::Values)?;
        self.tagger.matches_current(&cell.tagger).map_err(C1CellFault::Tagger)?;
        self.accuracy.verify_restored_c93(cell, actual_cycle, self.state.branch_ordinal)
            .map_err(C1CellFault::Accuracy)?;
        self.bptt.verify_restored_c93(cell, actual_cycle, self.state.branch_ordinal)
            .map_err(C1CellFault::Bptt)?;
        Ok(self.state.branch_ordinal)
    }

    /// Inspect initial or rearmed C93 and propagate the independently supplied
    /// expected branch to both leaves. No route is rearmed or fault reset here.
    /// Failure must be latched by the enclosing common observation guard.
    pub(crate) fn verify_ready_c93(&self, cell: &PolarRecurrentCell,
        actual_cycle: usize, expected_branch: usize) -> Result<()>
    {
        if let Some(fault) = self.first_fault() { return Err(fault); }
        if self.state.phase != Phase::Ready { return Err(C1CellFault::Phase); }
        if actual_cycle != 93 || self.state.completed_cycle != 93 || self.state.active_cycle != 0
            || expected_branch >= MAX_BRANCHES || self.state.branch_ordinal != expected_branch {
            return Err(C1CellFault::Cycle);
        }
        if !std::ptr::eq(self.owner, cell) { return Err(C1CellFault::Owner); }
        let header = section_header([self.values.canonical_bytes().len(),
            self.tagger.canonical_bytes().len(), self.accuracy_image.len(),
            self.bptt.canonical_bytes().len()]);
        if header != self.header || self.accuracy.canonical_bytes() != self.accuracy_image {
            return Err(C1CellFault::Image);
        }
        self.values.matches_current(cell).map_err(C1CellFault::Values)?;
        self.tagger.matches_current(&cell.tagger).map_err(C1CellFault::Tagger)?;
        self.accuracy.verify_ready_c93(cell, actual_cycle, expected_branch)
            .map_err(C1CellFault::Accuracy)?;
        self.bptt.verify_ready_c93(cell, actual_cycle, expected_branch)
            .map_err(C1CellFault::Bptt)
    }

    /// Necessary Cell-local check after a full Cell commit. The outer retained
    /// owner must independently restore its root cycle, other components and RNG.
    /// `actual_cycle` is caller evidence, not an Organism cycle observation.
    /// A later leaf failure may leave an earlier private leaf Ready, but never
    /// reopens this common gate. There is no rollback or retry after that failure.
    pub(crate) fn rearm_cell_only(&mut self, cell: &mut PolarRecurrentCell,
        actual_cycle: usize, next_branch: usize) -> Result<()>
    {
        self.state.require(Phase::Committed)?;
        self.state.phase = Phase::Poisoned;
        if actual_cycle != 93 || self.state.completed_cycle != 95 || self.state.active_cycle != 0
            || next_branch >= MAX_BRANCHES
            || self.state.branch_ordinal.checked_add(1) != Some(next_branch) {
            return self.state.fail(C1CellFault::Cycle);
        }
        if !std::ptr::eq(self.owner, cell) { return self.state.fail(C1CellFault::Owner); }
        let header = section_header([self.values.canonical_bytes().len(),
            self.tagger.canonical_bytes().len(), self.accuracy_image.len(),
            self.bptt.canonical_bytes().len()]);
        if header != self.header || self.accuracy.canonical_bytes() != self.accuracy_image {
            return self.state.fail(C1CellFault::Image);
        }
        self.values.matches_current(cell)
            .map_err(|fault| self.state.poison(C1CellFault::Values(fault)))?;
        // The enclosing original Cell pointer also fixes its Tagger field slot.
        // This checks declared map values/order, not the hidden table/hasher.
        self.tagger.matches_current(&cell.tagger)
            .map_err(|fault| self.state.poison(C1CellFault::Tagger(fault)))?;
        self.accuracy.rearm_accuracy_only(cell, actual_cycle, next_branch)
            .map_err(|fault| self.state.poison(C1CellFault::Accuracy(fault)))?;
        self.bptt.rearm_bptt_only(cell, actual_cycle, next_branch)
            .map_err(|fault| self.state.poison(C1CellFault::Bptt(fault)))?;
        // No native payload/image write, allocation, recapture or fault reset.
        self.state.completed_cycle = 93;
        self.state.branch_ordinal = next_branch;
        self.state.phase = Phase::Ready;
        Ok(())
    }

    /// No native target is borrowed or written during staging. Every supplied
    /// section must select this exact retained baseline before allocating copies.
    pub(crate) fn prepare_restore<'loan, 'image>(&'loan mut self,
        sections: C1CellSections<'image>, heap_grant: usize)
        -> Result<C1StagedCellRestore<'loan, 'image>>
    {
        let mut preparation = self.state.begin_prepare()?;
        if sections.header != &self.header[..] || sections.values != self.values.canonical_bytes()
            || sections.tagger != self.tagger.canonical_bytes() || sections.accuracy != &self.accuracy_image[..]
            || sections.bptt != self.bptt.canonical_bytes()
        { return Err(preparation.reject(C1CellFault::Image)); }
        if heap_grant > MAX_HEAP || self.needs.restore_heap_request > heap_grant {
            return Err(preparation.reject(C1CellFault::Grant));
        }
        let values = self.values.prepare_restore(sections.values, self.needs.values.restore_heap_request)
            .map_err(|fault| preparation.reject(C1CellFault::Values(fault)))?;
        let tagger = self.tagger.prepare_restore(sections.tagger, self.needs.tagger.staging_request_bound)
            .map_err(|fault| preparation.reject(C1CellFault::Tagger(fault)))?;
        let heap_request = bounded(values.heap_request(), tagger.heap_request_bound(), heap_grant)
            .map_err(|fault| preparation.reject(fault))?;
        Ok(C1StagedCellRestore { owner: self.owner, values, tagger, accuracy: &mut self.accuracy,
            bptt: &mut self.bptt, accuracy_section: sections.accuracy, bptt_section: sections.bptt,
            heap_request, preparation })
    }
}

impl<'loan, 'image> C1StagedCellRestore<'loan, 'image> {
    pub(crate) fn heap_request_bound(&self) -> usize { self.heap_request }
    pub(crate) fn bind_to(self, cell: &'loan mut PolarRecurrentCell, actual_cycle: usize)
        -> Result<C1BoundCellRestore<'loan>>
    {
        let Self { owner, values, tagger, accuracy, bptt, accuracy_section,
            bptt_section, mut preparation, .. } = self;
        if actual_cycle != 95 { return Err(preparation.reject(C1CellFault::Cycle)); }
        if !std::ptr::eq(owner, cell) { return Err(preparation.reject(C1CellFault::Owner)); }
        let parts = c1_values::split_cell(cell);
        let values = values.bind_parts(parts.owner, parts.values, actual_cycle)
            .map_err(|fault| preparation.reject(C1CellFault::Values(fault)))?;
        let tagger = tagger.bind_to(parts.tagger, actual_cycle)
            .map_err(|fault| preparation.reject(C1CellFault::Tagger(fault)))?;
        let accuracy = accuracy.prepare_rewind_parts(parts.owner, parts.recent_accuracy,
            parts.accuracy_limit, actual_cycle, accuracy_section)
            .map_err(|fault| preparation.reject(C1CellFault::Accuracy(fault)))?;
        let bptt = bptt.prepare_rewind_parts(parts.owner as usize, parts.slot, parts.bptt_history,
            parts.bptt_limit, actual_cycle, bptt_section)
            .map_err(|fault| preparation.reject(C1CellFault::Bptt(fault)))?;
        preparation.transition(Phase::Preparing, Phase::Prepared)?;
        Ok(C1BoundCellRestore { values, tagger, accuracy, bptt, preparation })
    }
}

impl C1BoundCellRestore<'_> {
    /// Native queues first, then Tagger and the other 26 fields. No allocation
    /// is requested here. A queue assertion/error/panic is terminal; there is no
    /// rollback of a partially committed transaction. Outer root cycle is last.
    /// Both leaf routes and the common gate stay closed until checked rearm.
    /// This commit does not restore the full Organism/RNG or grant a native cycle.
    pub(crate) fn commit_cell_only(self) -> Result<()> {
        let Self { values, tagger, accuracy, bptt, mut preparation } = self;
        preparation.transition(Phase::Prepared, Phase::Committing)?;
        bptt.commit_queue_only().map_err(|fault| preparation.reject(C1CellFault::Bptt(fault)))?;
        accuracy.commit_queue_only();
        tagger.commit();
        values.commit_values_only();
        preparation.transition(Phase::Committing, Phase::Committed)
    }
}

pub(crate) mod control_frame;
pub(crate) use control_frame::{C1CellControlSizes, C1CellCurrentControls};

#[cfg(test)]
mod tests;
