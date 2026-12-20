//! Held addressed subset, not a complete C1 checkpoint, receipt or admission.
//! Source proposal: Rust borrowing/type correctness and native purity NOT_RUN.
use super::{C1AddressedAstroControls, C1AddressedCellControls, C1AddressedCellFrame,
    C1AddressedDeepControls, C1AddressedFixedFrame, C1AddressedProvenanceControls,
    C1AddressedRemainingValues, C1AddressedSavedImageControls, C1AddressedSleepControls,
    C1RetainedControlSnapshot, C1RetainedError, C1RetainedOriginal, C1AddressedCepFrame, C1AddressedBequestFrame,
    C1AddressedContinuityFrame, C1AddressedHippocampusFrame, C1AddressedSelfModFrame, C1AddressedImmuneFrame, C1AddressedMeiosisFrame, C1AddressedEurekaFrame, C1AddressedMetaCogFrame, C1AddressedHypothalamusFrame, C1AddressedAutobiographyFrame,
    bounded_sum, MAX_HEAP_GRANTS, MAX_IMAGE_GRANTS};
use crate::attractor_memory::c1_journal::C1AttractorJournal;
use crate::c1_replay_rng::native::C1PrimaryForward;
use crate::deep_thinking::c1_journal::C1DeepThinkingJournal;
use crate::sensory_cortex::c1_inputs::{C1TaskInput, C1TaskInputReadback};
use std::mem::size_of;

mod result;

/// Caller-declared reservations, not measurements or a whole-process RSS proof.
/// External includes native owners, RNG/journals, CycleResult String capacity,
/// reference/IO buffers and allocator/stack allowance outside the named sum.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C1ReadbackGrants {
    pub(crate) external_reservation_bytes: usize,
    pub(crate) output_allowance_bytes: usize,
}

const SECTIONS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    bytes: [usize; SECTIONS],
    identities: [usize; SECTIONS],
}

impl Layout {
    fn totals(&self) -> Result<(usize, usize, usize), C1RetainedError> {
        let mut bytes = 0;
        let mut words = 0usize;
        for (&b, &w) in self.bytes.iter().zip(self.identities.iter()) {
            bytes = bounded_sum(bytes, b, MAX_IMAGE_GRANTS)?;
            words = words.checked_add(w).ok_or(C1RetainedError::ComponentGrants)?;
        }
        let identity_bytes = words.checked_mul(size_of::<usize>())
            .ok_or(C1RetainedError::ComponentGrants)?;
        let output = bounded_sum(bytes, identity_bytes, MAX_IMAGE_GRANTS)?;
        Ok((bytes, words, output))
    }

    fn capture(owner: &mut C1RetainedOriginal<'_>, primary: &C1PrimaryForward,
        journal: &C1DeepThinkingJournal, attractor: &C1AttractorJournal,
        cycle_result: &super::super::CycleResult)
        -> Result<Self, C1RetainedError>
    {
        let cell_values = owner.current_cell_values_frame_bytes()?;
        let remaining = owner.current_remaining_values_frame_bytes()?;
        let astro_values = owner.astro_frame_output_bytes();
        let cell = owner.current_cell_controls_frame_sizes()?;
        let deep = owner.current_deep_controls_frame_sizes()?;
        let saved = owner.current_saved_image_controls_sizes()?;
        let provenance = owner.current_provenance_control_sizes()?;
        let sleep = owner.current_sleep_control_sizes()?;
        let astro = owner.current_astro_control_sizes()?;
        let primary_bytes = primary.raw_readback_bytes().map_err(C1RetainedError::RouteFrame)?;
        let journal_bytes = journal.raw_readback_bytes().map_err(C1RetainedError::RouteFrame)?;
        let attractor_bytes = attractor.raw_readback_bytes().map_err(C1RetainedError::RouteFrame)?;
        let result_bytes = result::raw_bytes(cycle_result).map_err(C1RetainedError::RouteFrame)?;
        let continuity_bytes = owner.current_continuity_frame_bytes()?;
        let hippocampus_bytes = owner.current_hippocampus_frame_bytes()?;
        let self_mod_bytes = owner.current_self_mod_frame_bytes()?;
        let cep_bytes = owner.current_cep_frame_bytes()?;
        let bequest_bytes = owner.current_bequest_frame_bytes()?;
        let bequest_words = owner.current_bequest_frame_identity_words()?;
        let eureka_bytes = owner.current_eureka_frame_bytes()?;
        let meiosis_bytes = owner.current_meiosis_frame_bytes()?;
        let immune_bytes = owner.current_immune_frame_bytes()?;
        let metacog_bytes = owner.current_metacog_frame_bytes()?;
        let metacog_identity_words = owner.current_metacog_frame_identity_words()?;
        let hypothalamus_bytes = owner.current_hypothalamus_frame_bytes()?;
        let hypothalamus_identity_words = owner.current_hypothalamus_frame_identity_words()?;
        let autobiography_bytes = owner.current_autobiography_frame_bytes()?;
        let layout = Self {
            bytes: [cell_values, remaining, astro_values, cell.bytes, deep.bytes,
                saved.bytes, provenance.bytes, sleep.bytes, astro.bytes,
                primary_bytes, journal_bytes, attractor_bytes, result_bytes, continuity_bytes, hippocampus_bytes, self_mod_bytes, autobiography_bytes, metacog_bytes, immune_bytes, meiosis_bytes, eureka_bytes, hypothalamus_bytes, cep_bytes, bequest_bytes],
            identities: [0, 0, 0, cell.identity_words, deep.identity_words,
                saved.identity_words, provenance.identity_words, sleep.identity_words, astro.identity_words,
                0, 0, 0, 0, 1, 1, 1, 1, metacog_identity_words, 1, 1, 3, hypothalamus_identity_words, 1, bequest_words],
        };
        layout.totals()?;
        Ok(layout)
    }
}

/// Distinct output allocations only: BPTT is already within Cell controls.
struct Storage {
    bytes: Vec<u8>,
    identities: Vec<usize>,
}

impl Storage {
    fn allocate(layout: Layout, allowance: usize) -> Result<Self, C1RetainedError> {
        let (bytes, words, output) = layout.totals()?;
        if output > allowance { return Err(C1RetainedError::ComponentGrants); }
        let mut storage = Self { bytes: Vec::new(), identities: Vec::new() };
        storage.bytes.try_reserve_exact(bytes).map_err(|_| C1RetainedError::ReadbackAllocation)?;
        storage.identities.try_reserve_exact(words).map_err(|_| C1RetainedError::ReadbackAllocation)?;
        // Actual capacities may exceed the requested counts. This detects that
        // after allocation; it does not bound allocator rounding or transient RSS.
        storage.check_capacity(allowance)?;
        storage.bytes.resize(bytes, 0);
        storage.identities.resize(words, 0);
        Ok(storage)
    }

    fn check_capacity(&self, allowance: usize) -> Result<(), C1RetainedError> {
        let identities = self.identities.capacity().checked_mul(size_of::<usize>())
            .ok_or(C1RetainedError::ComponentGrants)?;
        let actual = bounded_sum(self.bytes.capacity(), identities, MAX_IMAGE_GRANTS)?;
        if actual > allowance { return Err(C1RetainedError::ComponentGrants); }
        Ok(())
    }
}

/// Exact disjoint slices; no unchecked offset, allocation or native reference.
fn split_lanes<T>(mut lane: &mut [T], lengths: [usize; SECTIONS])
    -> Result<[&mut [T]; SECTIONS], C1RetainedError>
{
    let mut total = 0usize;
    for length in lengths {
        total = total.checked_add(length).ok_or(C1RetainedError::ReadbackLayout)?;
    }
    if total != lane.len() { return Err(C1RetainedError::ReadbackLayout); }
    let mut parts: [&mut [T]; SECTIONS] = Default::default();
    for (part, length) in parts.iter_mut().zip(lengths) {
        let (head, tail) = lane.split_at_mut(length);
        *part = head;
        lane = tail;
    }
    Ok(parts)
}

/// Borrowed addressed observations only. Missing full Organism reader closure,
/// driver and runtime cannot be supplied by a boolean or this value. The Cortex
/// member is a checked logical fingerprint of the retained original, not a
/// serialization of opaque storage or proof of source-birth/C93 provenance.
pub(crate) struct C1AddressedSubset<'out> {
    pub(crate) cep: C1AddressedCepFrame<'out>,
    pub(crate) bequest: C1AddressedBequestFrame<'out>,
    pub(crate) common: C1RetainedControlSnapshot,
    pub(crate) task_input: C1TaskInputReadback,
    pub(crate) fixed: C1AddressedFixedFrame,
    pub(crate) cell_values: C1AddressedCellFrame<'out>,
    pub(crate) remaining: C1AddressedRemainingValues<'out>,
    pub(crate) astro_values: &'out [u8],
    pub(crate) cell_controls: C1AddressedCellControls<'out>,
    pub(crate) deep: C1AddressedDeepControls<'out>,
    pub(crate) saved: C1AddressedSavedImageControls<'out>,
    pub(crate) provenance: C1AddressedProvenanceControls<'out>,
    pub(crate) sleep: C1AddressedSleepControls<'out>,
    pub(crate) astro_controls: C1AddressedAstroControls<'out>,
    pub(crate) primary_route: &'out [u8],
    pub(crate) deep_journal: &'out [u8],
    pub(crate) attractor_journal: &'out [u8],
    pub(crate) cycle_result: &'out [u8],
    pub(crate) continuity: C1AddressedContinuityFrame<'out>,
    pub(crate) hippocampus: C1AddressedHippocampusFrame<'out>,
    pub(crate) self_mod: C1AddressedSelfModFrame<'out>,
    pub(crate) metacog: C1AddressedMetaCogFrame<'out>,
    pub(crate) hypothalamus: C1AddressedHypothalamusFrame<'out>,
    pub(crate) immune: C1AddressedImmuneFrame<'out>,
    pub(crate) meiosis: C1AddressedMeiosisFrame<'out>,
    pub(crate) eureka: C1AddressedEurekaFrame<'out>,
    pub(crate) autobiography: C1AddressedAutobiographyFrame<'out>,
}

/// Owns the sole output pair and holds the actual inputs/routes at the boundary.
/// No public constructor, Clone, Deref, callback, release or admission method.
pub(crate) struct C1PendingReadback<'hold, 'live, 'bank, 'cortex> {
    owner: &'hold mut C1RetainedOriginal<'live>,
    task_input: &'hold C1TaskInput<'bank, 'cortex>,
    primary: &'hold mut C1PrimaryForward,
    journal: &'hold mut C1DeepThinkingJournal,
    attractor: &'hold mut C1AttractorJournal,
    cycle_result: super::super::CycleResult,
    expected_ordinal: usize,
    grants: C1ReadbackGrants,
    layout: Layout,
    storage: Storage,
}

fn reserved_sum(capture: usize, grants: C1ReadbackGrants, inline: usize)
    -> Result<usize, C1RetainedError>
{
    if grants.output_allowance_bytes == 0 || grants.output_allowance_bytes > MAX_IMAGE_GRANTS {
        return Err(C1RetainedError::ComponentGrants);
    }
    let total = bounded_sum(capture, grants.external_reservation_bytes, MAX_HEAP_GRANTS)?;
    let total = bounded_sum(total, grants.output_allowance_bytes, MAX_HEAP_GRANTS)?;
    bounded_sum(total, inline, MAX_HEAP_GRANTS)
}

/// Independent post-cycle check on the actual held routes, with no native write.
fn validate_routes(primary: &C1PrimaryForward, journal: &C1DeepThinkingJournal,
    attractor: &C1AttractorJournal, cycle: usize) -> Result<(), C1RetainedError>
{
    let primary_cycle = u64::try_from(cycle).map_err(|_| C1RetainedError::ReadbackBoundary)?;
    primary.validate_registered_readback_cycle(primary_cycle).map_err(C1RetainedError::PrimaryReadback)?;
    journal.validate_readback_cycle(cycle).map_err(C1RetainedError::DeepJournal)?;
    attractor.validate_readback_cycle(cycle).map_err(C1RetainedError::AttractorJournal)?;
    Ok(())
}

/// Called before numerical entry and again with the retained grants on readback.
/// Inline allowances are named values, not a compiler/stack/allocator RSS model.
pub(super) fn check_grants(capture: usize, grants: C1ReadbackGrants) -> Result<(), C1RetainedError> {
    let inline = size_of::<C1PendingReadback<'static, 'static, 'static, 'static>>()
        + size_of::<C1AddressedSubset<'static>>() + 2 * size_of::<Layout>()
        + 2 * size_of::<C1TaskInputReadback>();
    reserved_sum(capture, grants, inline)?;
    Ok(())
}

impl<'hold, 'live, 'bank, 'cortex> C1PendingReadback<'hold, 'live, 'bank, 'cortex> {
    pub(super) fn new(
        owner: &'hold mut C1RetainedOriginal<'live>,
        task_input: &'hold C1TaskInput<'bank, 'cortex>,
        primary: &'hold mut C1PrimaryForward,
        journal: &'hold mut C1DeepThinkingJournal,
        attractor: &'hold mut C1AttractorJournal,
        cycle_result: super::super::CycleResult,
        expected_ordinal: usize,
        grants: C1ReadbackGrants,
    ) -> Result<Self, C1RetainedError> {
        // Install the owning Drop guard before fallible sizing/allocation.
        let mut pending = Self {
            owner, task_input, primary, journal,
            attractor, cycle_result, expected_ordinal, grants,
            layout: Layout { bytes: [0; SECTIONS], identities: [0; SECTIONS] },
            storage: Storage { bytes: Vec::new(), identities: Vec::new() },
        };
        pending.check_boundary()?;
        pending.task_input.checked_after_cycle(pending.owner.live.cycle)
            .map_err(|fault| pending.owner.state.reject_readback(C1RetainedError::InputReadback(fault)))?;
        validate_routes(pending.primary, pending.journal, pending.attractor, pending.owner.live.cycle)
            .map_err(|fault| pending.owner.state.reject_readback(fault))?;
        let layout = Layout::capture(pending.owner, pending.primary, pending.journal, pending.attractor,
            &pending.cycle_result)
            .map_err(|fault| pending.owner.state.reject_readback(fault))?;
        let storage = Storage::allocate(layout, grants.output_allowance_bytes)
            .map_err(|fault| pending.owner.state.reject_readback(fault))?;
        pending.check_boundary()?;
        pending.layout = layout;
        pending.storage = storage;
        Ok(pending)
    }

    fn check_boundary(&mut self) -> Result<(), C1RetainedError> {
        self.owner.state.require_pending_readback(self.expected_ordinal)?;
        if !matches!(self.owner.live.cycle, 94 | 95) || self.cycle_result.cycle != self.owner.live.cycle {
            return Err(self.owner.state.reject_readback(C1RetainedError::ReadbackBoundary));
        }
        super::suffix_entry::check_after(&self.owner.live.substrate_sensor,
            self.expected_ordinal, self.owner.live.cycle)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        check_grants(self.owner.capture_reservation_bytes, self.grants)
            .map_err(|fault| self.owner.state.reject_readback(fault))
    }

    /// Reuses the sole output pair. The returned borrow prevents concurrent refill.
    /// Successful observation restores PendingReadback, never Ready or Committed.
    pub(crate) fn addressed_subset(&mut self) -> Result<C1AddressedSubset<'_>, C1RetainedError> {
        self.check_boundary()?;
        let before = self.owner.control_snapshot();
        let cycle = self.owner.live.cycle;
        let task_input = self.task_input.checked_after_cycle(cycle)
            .map_err(|fault| self.owner.state.reject_readback(C1RetainedError::InputReadback(fault)))?;
        validate_routes(self.primary, self.journal, self.attractor, cycle)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        let layout = Layout::capture(self.owner, self.primary, self.journal, self.attractor,
            &self.cycle_result)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        if layout != self.layout {
            return Err(self.owner.state.reject_readback(C1RetainedError::ReadbackLayout));
        }
        self.storage.check_capacity(self.grants.output_allowance_bytes)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        let [cv, rem, av, cc, dc, sc, pc, slc, ac, pr, dj, aj, cr, cont, hip, sm, au, mc, im, me, eu, hy, ce, bq] = split_lanes(&mut self.storage.bytes, layout.bytes)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        let [_, _, _, ci, di, si, pi, sli, ai, _, _, _, _, cont_id, hip_id, sm_id, au_id, mc_id, im_id, me_id, eu_id, hy_id, ce_id, bq_id] = split_lanes(&mut self.storage.identities, layout.identities)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        let cell_values = self.owner.current_cell_values_frame(cv)?;
        let remaining = self.owner.current_remaining_values_frame(rem)?;
        let astro_values = self.owner.current_astro_frame(av)?;
        let cell_controls = self.owner.current_cell_controls_frame(cc, ci)?;
        let deep = self.owner.current_deep_controls_frame(dc, di)?;
        let saved = self.owner.current_saved_image_controls_frame(sc, si)?;
        let provenance = self.owner.current_provenance_control_frame(pc, pi)?;
        let sleep = self.owner.current_sleep_control_frame(slc, sli)?;
        let astro_controls = self.owner.current_astro_control_frame(ac, ai)?;
        let fixed = self.owner.current_fixed_frame()?;
        let continuity = self.owner.current_continuity_frame(cont, cont_id)?;
        let hippocampus = self.owner.current_hippocampus_frame(hip, hip_id)?;
        let self_mod = self.owner.current_self_mod_frame(sm, sm_id)?;
        let metacog = self.owner.current_metacog_frame(mc, mc_id)?;
        let hypothalamus = self.owner.current_hypothalamus_frame(hy, hy_id)?;
        let immune = self.owner.current_immune_frame(im, im_id)?;
        let meiosis = self.owner.current_meiosis_frame(me, me_id)?;
        let cep = self.owner.current_cep_frame(ce, ce_id)?;
        let bequest = self.owner.current_bequest_frame(bq, bq_id)?;
        let eureka = self.owner.current_eureka_frame(eu, eu_id)?;
        let autobiography = self.owner.current_autobiography_frame(au, au_id)?;
        let primary_route = self.primary.raw_readback(pr)
            .map_err(|fault| self.owner.state.reject_readback(C1RetainedError::RouteFrame(fault)))?;
        let deep_journal = self.journal.raw_readback(dj)
            .map_err(|fault| self.owner.state.reject_readback(C1RetainedError::RouteFrame(fault)))?;
        let attractor_journal = self.attractor.raw_readback(aj)
            .map_err(|fault| self.owner.state.reject_readback(C1RetainedError::RouteFrame(fault)))?;
        let cycle_result = result::raw(&self.cycle_result, cr)
            .map_err(|fault| self.owner.state.reject_readback(C1RetainedError::RouteFrame(fault)))?;
        super::suffix_entry::check_after(&self.owner.live.substrate_sensor,
            self.expected_ordinal, self.owner.live.cycle)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        validate_routes(self.primary, self.journal, self.attractor, self.owner.live.cycle)
            .map_err(|fault| self.owner.state.reject_readback(fault))?;
        let task_after = self.task_input.checked_after_cycle(self.owner.live.cycle)
            .map_err(|fault| self.owner.state.reject_readback(C1RetainedError::InputReadback(fault)))?;
        let cycles = [cell_values.organism_cycle, remaining.organism_cycle,
            cell_controls.organism_cycle, deep.organism_cycle, saved.organism_cycle,
            provenance.organism_cycle, sleep.organism_cycle, astro_controls.organism_cycle,
            fixed.organism_cycle, continuity.organism_cycle, hippocampus.organism_cycle, self_mod.organism_cycle, autobiography.organism_cycle, metacog.organism_cycle, immune.organism_cycle, meiosis.organism_cycle, eureka.organism_cycle, hypothalamus.organism_cycle, cep.organism_cycle, bequest.organism_cycle, self.owner.live.cycle];
        if cycles.iter().any(|&found| found != cycle) || self.owner.control_snapshot() != before
            || task_input != task_after
        {
            return Err(self.owner.state.reject_readback(C1RetainedError::ReadbackBoundary));
        }
        // Common/cycle/Cortex/task checks and pure route-completion predicates.
        // Raw route frames are observations, not an all-writer purity proof.
        Ok(C1AddressedSubset { common: before, task_input, fixed, cell_values, remaining, astro_values,
            cell_controls, deep, saved, provenance, sleep, astro_controls,
            primary_route, deep_journal, attractor_journal, cycle_result, continuity, hippocampus, self_mod, autobiography, metacog, hypothalamus, immune, meiosis, eureka, cep, bequest })
    }

    /// No full C1State producer/receipt exists in this proposal. Explicit failure
    /// is the only consuming operation; Drop never grants a successful completion.
    pub(crate) fn refuse_incomplete(self) -> Result<(), C1RetainedError> {
        Err(self.owner.state.reject_readback(C1RetainedError::IncompleteReadback))
    }
}

impl Drop for C1PendingReadback<'_, '_, '_, '_> {
    fn drop(&mut self) {
        self.owner.state.reject_readback(C1RetainedError::InterruptedReadback);
    }
}

#[cfg(test)]
mod tests;
