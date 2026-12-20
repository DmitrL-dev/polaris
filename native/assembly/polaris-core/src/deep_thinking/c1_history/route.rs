//! Mandatory two-cycle history routing; not a whole-organism replay authority.
//! The outer owner must retain the original manager and forbid outside writes.

use super::{C1BoundHistoryRewind, C1BoundManagerRewind, C1HistoryFault, C1HistoryUndo};
use crate::deep_thinking::{DeepThinkingManager, ThinkingWindow};
use crate::deep_thinking::c1_active::C1StagedActive;
use crate::deep_thinking::c1_checkpoint::{C1DeepThinkingImageError, C1DeepThinkingValueImage};

mod control_frame;

const C1_BRANCHES: usize = 8;
const MAX_CHECKPOINT_GRANT: usize = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1HistoryRouteFault {
    History(C1HistoryFault),
    Image(C1DeepThinkingImageError),
    MemoryGrant,
    BranchOrdinal,
    Controls,
    Phase,
    Cycle,
    ClosedCount,
    AbandonedTransition,
    AbandonedRewind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoutePhase { Ready, Admitted, InTransition, TransitionDone, Complete, Prepared, Restored, Poisoned }

/// No Clone, serde, unchecked reset or native mutable-reference accessor.
/// Capture retains a declared-value image once per route, not a manager borrow.
/// Exclusive original-owner lifetime, single capture and whole-state/RNG proof
/// remain obligations of the common controller. A local Ready is not admission.
pub(crate) struct C1HistoryRoute {
    undo: C1HistoryUndo,
    baseline: C1DeepThinkingValueImage,
    branch_ordinal: usize,
    phase: RoutePhase,
    active_cycle: usize,
    completed_cycle: usize,
    first_fault: Option<C1HistoryRouteFault>,
}

/// Dropping an unfinished transition poisons the route. It never rolls back
/// native mutations, including a window removed before an observer failure.
pub(in crate::deep_thinking) struct C1HistoryTransition<'scope> {
    route: &'scope mut C1HistoryRoute,
    finished: bool,
}

pub(crate) struct C1BoundHistoryRouteRewind<'loan> {
    history: Option<C1BoundHistoryRewind<'loan>>,
    active_cycle: &'loan mut usize,
    route_phase: &'loan mut RoutePhase,
    first_fault: &'loan mut Option<C1HistoryRouteFault>,
}

pub(crate) struct C1BoundManagerRouteRewind<'loan> {
    manager: Option<C1BoundManagerRewind<'loan>>,
    active_cycle: &'loan mut usize,
    route_phase: &'loan mut RoutePhase,
    first_fault: &'loan mut Option<C1HistoryRouteFault>,
}

impl C1HistoryRoute {
    fn inspect_current(&self, manager: &DeepThinkingManager, actual_cycle: usize,
        expected_ordinal: usize) -> Result<(), C1HistoryRouteFault>
    {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if let Some(fault) = self.undo.first_fault { return Err(C1HistoryRouteFault::History(fault)); }
        if expected_ordinal >= C1_BRANCHES || self.branch_ordinal != expected_ordinal {
            return Err(C1HistoryRouteFault::BranchOrdinal);
        }
        match (actual_cycle, self.phase, self.completed_cycle, self.active_cycle, self.undo.phase) {
            (93, RoutePhase::Ready, 93, 0, super::Phase::Recording)
            | (93, RoutePhase::Restored, 95, 0, super::Phase::Restored) => {
                if self.undo.used != 0 || self.undo.closed != [0, 0] || self.undo.retained_bytes != 0 {
                    return Err(C1HistoryRouteFault::Controls);
                }
            },
            (94, RoutePhase::Ready, 94, 94, super::Phase::Recording) => {
                if self.undo.closed[1] != 0 { return Err(C1HistoryRouteFault::Controls); }
            },
            (95, RoutePhase::Complete, 95, 95, super::Phase::Sealed) => {},
            _ => return Err(C1HistoryRouteFault::Cycle),
        }
        self.undo.inspect_current_records(manager).map_err(C1HistoryRouteFault::History)
    }

    pub(crate) fn current_image_bytes(&self, manager: &DeepThinkingManager,
        actual_cycle: usize, expected_ordinal: usize) -> Result<usize, C1HistoryRouteFault>
    {
        self.inspect_current(manager, actual_cycle, expected_ordinal)?;
        C1DeepThinkingValueImage::current_image_bytes(manager).map_err(C1HistoryRouteFault::Image)
    }

    pub(crate) fn current_image_into(&self, manager: &DeepThinkingManager, actual_cycle: usize,
        expected_ordinal: usize, output: &mut [u8]) -> Result<(), C1HistoryRouteFault>
    {
        self.inspect_current(manager, actual_cycle, expected_ordinal)?;
        C1DeepThinkingValueImage::current_image_into(manager, output).map_err(C1HistoryRouteFault::Image)
    }

    pub(crate) fn capture_at_c93(
        manager: &DeepThinkingManager,
        actual_cycle: usize,
        inline_grant: usize,
        retained_heap_grant: usize,
        image_heap_grant: usize,
    ) -> Result<Self, C1HistoryRouteFault> {
        // Reserve before the new image allocation. Inline route storage is
        // already within the outer owner; each ceiling accounts for it once.
        let checkpoint = std::mem::size_of::<Self>().checked_add(retained_heap_grant)
            .and_then(|n| n.checked_add(image_heap_grant));
        let heap = inline_grant.checked_add(retained_heap_grant)
            .and_then(|n| n.checked_add(image_heap_grant));
        if inline_grant < std::mem::size_of::<Self>()
            || checkpoint.filter(|n| *n <= MAX_CHECKPOINT_GRANT).is_none()
            || heap.filter(|n| *n <= super::MAX_SHARED_GRANT).is_none()
        { return Err(C1HistoryRouteFault::MemoryGrant); }
        let undo = C1HistoryUndo::capture_at_c93(
            manager, actual_cycle, inline_grant, retained_heap_grant,
        ).map_err(C1HistoryRouteFault::History)?;
        let baseline = C1DeepThinkingValueImage::capture(manager, image_heap_grant)
            .map_err(C1HistoryRouteFault::Image)?;
        Ok(Self { undo, baseline, branch_ordinal: 0, phase: RoutePhase::Ready, active_cycle: 0,
            completed_cycle: 93, first_fault: None })
    }

    fn fail<T>(&mut self, fault: C1HistoryRouteFault) -> Result<T, C1HistoryRouteFault> {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = RoutePhase::Poisoned;
        let _ = self.undo.fail::<()>(C1HistoryFault::Phase);
        Err(first)
    }

    fn check(&mut self, expected: RoutePhase) -> Result<(), C1HistoryRouteFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != expected { return self.fail(C1HistoryRouteFault::Phase); }
        Ok(())
    }

    fn check_manager(&mut self, manager: &DeepThinkingManager) -> Result<(), C1HistoryRouteFault> {
        match self.undo.check_owner(manager) {
            Ok(()) => Ok(()),
            Err(fault) => self.fail(C1HistoryRouteFault::History(fault)),
        }
    }

    fn check_active(&mut self, cycle: usize) -> Result<(), C1HistoryRouteFault> {
        if self.active_cycle != cycle { return self.fail(C1HistoryRouteFault::Cycle); }
        Ok(())
    }

    /// Inspect the restored intermediate state without rearming its controls.
    /// The returned retired ordinal is data, not permission for another branch.
    /// Leaf errors do not latch here; the enclosing observation guard must do so.
    pub(crate) fn verify_restored_c93(
        &self, manager: &DeepThinkingManager, actual_cycle: usize,
    ) -> Result<usize, C1HistoryRouteFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if let Some(fault) = self.undo.first_fault {
            return Err(C1HistoryRouteFault::History(fault));
        }
        if self.phase != RoutePhase::Restored || self.undo.phase != super::Phase::Restored {
            return Err(C1HistoryRouteFault::Phase);
        }
        if actual_cycle != 93 || self.completed_cycle != 95 || self.active_cycle != 0 {
            return Err(C1HistoryRouteFault::Cycle);
        }
        if self.branch_ordinal >= C1_BRANCHES { return Err(C1HistoryRouteFault::BranchOrdinal); }
        if self.undo.used != 0 || self.undo.records.iter().any(Option::is_some)
            || self.undo.closed != [0, 0] || self.undo.last_cycle != 94
            || self.undo.expected_len != self.undo.initial_len || self.undo.retained_bytes != 0
        { return Err(C1HistoryRouteFault::Controls); }
        self.undo.inspect_owner(manager).map_err(C1HistoryRouteFault::History)?;
        self.baseline.matches_declared_values(manager).map_err(C1HistoryRouteFault::Image)?;
        Ok(self.branch_ordinal)
    }

    /// Inspect initial or rearmed C93 controls against a caller schedule value.
    /// No control or payload is changed; the common guard must latch errors.
    pub(crate) fn verify_ready_c93(
        &self, manager: &DeepThinkingManager, actual_cycle: usize, expected_branch: usize,
    ) -> Result<(), C1HistoryRouteFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if let Some(fault) = self.undo.first_fault {
            return Err(C1HistoryRouteFault::History(fault));
        }
        if self.phase != RoutePhase::Ready || self.undo.phase != super::Phase::Recording {
            return Err(C1HistoryRouteFault::Phase);
        }
        if actual_cycle != 93 || self.completed_cycle != 93 || self.active_cycle != 0 {
            return Err(C1HistoryRouteFault::Cycle);
        }
        if expected_branch >= C1_BRANCHES || self.branch_ordinal != expected_branch {
            return Err(C1HistoryRouteFault::BranchOrdinal);
        }
        if self.undo.used != 0 || self.undo.records.iter().any(Option::is_some)
            || self.undo.closed != [0, 0] || self.undo.last_cycle != 94
            || self.undo.expected_len != self.undo.initial_len || self.undo.retained_bytes != 0
        { return Err(C1HistoryRouteFault::Controls); }
        self.undo.inspect_owner(manager).map_err(C1HistoryRouteFault::History)?;
        self.baseline.matches_declared_values(manager).map_err(C1HistoryRouteFault::Image)?;
        Ok(())
    }

    /// Only the completed local inverse may enter this guard. The caller must
    /// separately restore every other section and cycle to C93 before use.
    /// Neither this check nor its integer cycle argument proves that restoration.
    pub(crate) fn rearm_after_restore(
        &mut self, manager: &DeepThinkingManager, actual_cycle: usize, next_ordinal: usize,
    ) -> Result<(), C1HistoryRouteFault> {
        let prior = self.phase;
        self.phase = RoutePhase::Poisoned;
        if let Some(fault) = self.first_fault { return Err(fault); }
        if let Some(fault) = self.undo.first_fault { return self.fail(C1HistoryRouteFault::History(fault)); }
        if prior != RoutePhase::Restored || self.undo.phase != super::Phase::Restored {
            return self.fail(C1HistoryRouteFault::Phase);
        }
        if actual_cycle != 93 || self.completed_cycle != 95 || self.active_cycle != 0 {
            return self.fail(C1HistoryRouteFault::Cycle);
        }
        if next_ordinal >= C1_BRANCHES || self.branch_ordinal.checked_add(1) != Some(next_ordinal) {
            return self.fail(C1HistoryRouteFault::BranchOrdinal);
        }
        if self.undo.used != 0 || self.undo.records.iter().any(Option::is_some)
            || self.undo.closed != [0, 0] || self.undo.last_cycle != 94
            || self.undo.expected_len != self.undo.initial_len || self.undo.retained_bytes != 0
        { return self.fail(C1HistoryRouteFault::Controls); }
        self.check_manager(manager)?;
        if let Err(fault) = self.baseline.matches_declared_values(manager) {
            return self.fail(C1HistoryRouteFault::Image(fault));
        }
        self.completed_cycle = 93;
        self.branch_ordinal = next_ordinal;
        self.undo.phase = super::Phase::Recording;
        self.phase = RoutePhase::Ready;
        Ok(())
    }

    fn check_complete(&mut self) -> Result<(), C1HistoryRouteFault> {
        self.check(RoutePhase::Complete)?;
        if self.completed_cycle != 95 || self.active_cycle != 95 {
            return self.fail(C1HistoryRouteFault::Cycle);
        }
        Ok(())
    }

    /// Lifecycle entry, before its counter increments or functional work.
    /// Exactly 94 followed by 95, even when both transitions close zero windows.
    pub(crate) fn begin_cycle(
        &mut self, manager: &DeepThinkingManager, cycle: usize,
    ) -> Result<(), C1HistoryRouteFault> {
        self.check(RoutePhase::Ready)?;
        self.check_manager(manager)?;
        if !(94..=95).contains(&cycle) || self.completed_cycle.checked_add(1) != Some(cycle) {
            return self.fail(C1HistoryRouteFault::Cycle);
        }
        if let Err(fault) = self.undo.phase(super::Phase::Recording) {
            return self.fail(C1HistoryRouteFault::History(fault));
        }
        self.active_cycle = cycle;
        self.phase = RoutePhase::Admitted;
        Ok(())
    }

    /// Only the DeepThinking transition receives this guard. Its Drop closes
    /// the caught-panic hole without pretending to restore partial state.
    pub(in crate::deep_thinking) fn begin_transition(
        &mut self, manager: &DeepThinkingManager, cycle: usize,
    ) -> Result<C1HistoryTransition<'_>, C1HistoryRouteFault> {
        self.check(RoutePhase::Admitted)?;
        self.check_active(cycle)?;
        self.check_manager(manager)?;
        self.phase = RoutePhase::InTransition;
        Ok(C1HistoryTransition { route: self, finished: false })
    }

    pub(in crate::deep_thinking) fn append_closed(
        &mut self, manager: &mut DeepThinkingManager, cycle: usize, window: &ThinkingWindow,
    ) -> Result<(), C1HistoryRouteFault> {
        self.check(RoutePhase::InTransition)?;
        self.check_active(cycle)?;
        match self.undo.append_closed(manager, cycle, window) {
            Ok(()) => Ok(()),
            Err(fault) => self.fail(C1HistoryRouteFault::History(fault)),
        }
    }

    fn finish_transition(
        &mut self, manager: &DeepThinkingManager, closed_windows: usize,
    ) -> Result<(), C1HistoryRouteFault> {
        self.check(RoutePhase::InTransition)?;
        self.check_manager(manager)?;
        // This count comes from the native returned closed Vec, not the undo log.
        if !(94..=95).contains(&self.active_cycle) { return self.fail(C1HistoryRouteFault::Cycle); }
        let logged = usize::from(self.undo.closed[self.active_cycle - 94]);
        if logged != closed_windows { return self.fail(C1HistoryRouteFault::ClosedCount); }
        self.phase = RoutePhase::TransitionDone;
        Ok(())
    }

    /// Called last by lifecycle postflight, after RNG and both observer journals.
    pub(crate) fn finish_cycle(
        &mut self, manager: &DeepThinkingManager, cycle: usize,
    ) -> Result<(), C1HistoryRouteFault> {
        self.check(RoutePhase::TransitionDone)?;
        self.check_active(cycle)?;
        self.check_manager(manager)?;
        if cycle == 95 {
            if let Err(fault) = self.undo.seal_at_c95(manager, cycle) {
                return self.fail(C1HistoryRouteFault::History(fault));
            }
            self.phase = RoutePhase::Complete;
        } else {
            self.phase = RoutePhase::Ready;
        }
        self.completed_cycle = cycle;
        Ok(())
    }

    pub(crate) fn retained_heap_bytes(&self) -> usize { self.undo.retained_heap_bytes() }

    /// This prepares history only. Every other section still requires its own
    /// preflight before the whole attempt commits anything.
    pub(crate) fn prepare_rewind<'loan>(
        &'loan mut self, manager: &'loan mut DeepThinkingManager,
    ) -> Result<C1BoundHistoryRouteRewind<'loan>, C1HistoryRouteFault> {
        self.check_complete()?;
        self.check_manager(manager)?;
        self.phase = RoutePhase::Prepared;
        let Self { undo, active_cycle, phase, first_fault, .. } = self;
        let history = match undo.prepare_rewind(manager) {
            Ok(bound) => bound,
            Err(fault) => {
                *phase = RoutePhase::Poisoned;
                let first = *first_fault.get_or_insert(C1HistoryRouteFault::History(fault));
                return Err(first);
            }
        };
        Ok(C1BoundHistoryRouteRewind { history: Some(history), active_cycle, route_phase: phase, first_fault })
    }

    /// Active staging and history must both pass before any component write.
    /// The binding is consumed once; local rearm is a separate guarded step.
    pub(crate) fn prepare_manager_rewind<'loan>(
        &'loan mut self, manager: &'loan mut DeepThinkingManager, active: C1StagedActive,
    ) -> Result<C1BoundManagerRouteRewind<'loan>, C1HistoryRouteFault> {
        self.check_complete()?;
        self.check_manager(manager)?;
        self.phase = RoutePhase::Prepared;
        let Self { undo, active_cycle, phase, first_fault, .. } = self;
        let manager = match undo.prepare_manager_rewind(manager, active) {
            Ok(bound) => bound,
            Err(fault) => {
                *phase = RoutePhase::Poisoned;
                let first = *first_fault.get_or_insert(C1HistoryRouteFault::History(fault));
                return Err(first);
            }
        };
        Ok(C1BoundManagerRouteRewind { manager: Some(manager), active_cycle, route_phase: phase, first_fault })
    }
}

impl C1HistoryTransition<'_> {
    pub(in crate::deep_thinking) fn history(&mut self) -> &mut C1HistoryRoute { self.route }

    pub(in crate::deep_thinking) fn finish(
        mut self, manager: &DeepThinkingManager, closed_windows: usize,
    ) -> Result<(), C1HistoryRouteFault> {
        self.route.finish_transition(manager, closed_windows)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for C1HistoryTransition<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.route.fail::<()>(C1HistoryRouteFault::AbandonedTransition);
        }
    }
}

impl C1BoundHistoryRouteRewind<'_> {
    /// No organism cycle, map, RNG, budget ledger or other state is restored.
    pub(crate) fn commit_history_only(mut self) {
        *self.route_phase = RoutePhase::Poisoned;
        self.history.take().expect("preflighted history binding").commit_history_only();
        *self.active_cycle = 0;
        *self.route_phase = RoutePhase::Restored;
    }
}

impl Drop for C1BoundHistoryRouteRewind<'_> {
    fn drop(&mut self) {
        if *self.route_phase != RoutePhase::Restored {
            *self.route_phase = RoutePhase::Poisoned;
            self.first_fault.get_or_insert(C1HistoryRouteFault::AbandonedRewind);
        }
    }
}

impl C1BoundManagerRouteRewind<'_> {
    pub(crate) fn commit_deep_thinking_only(mut self) {
        *self.route_phase = RoutePhase::Poisoned;
        self.manager.take().expect("preflighted manager binding").commit_deep_thinking_only();
        *self.active_cycle = 0;
        *self.route_phase = RoutePhase::Restored;
    }
}

impl Drop for C1BoundManagerRouteRewind<'_> {
    fn drop(&mut self) {
        if *self.route_phase != RoutePhase::Restored {
            *self.route_phase = RoutePhase::Poisoned;
            self.first_fault.get_or_insert(C1HistoryRouteFault::AbandonedRewind);
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod replay_tests;
