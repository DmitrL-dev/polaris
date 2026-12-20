//! Conditional undo of DeepThinking history on its original buffer.
//! The route can rearm only after its retained declared-value guard passes.
//! Routed through the default C1 lifecycle; this component cannot admit a branch.
//! The outer exclusive owner must prove that these are the only history writes.

use super::{DeepThinkingManager, ThinkingWindow};
use super::c1_active::{C1ActiveFault, C1StagedActive};
use std::collections::VecDeque;

const MAX_RECORDS: usize = 20;
const MAX_CLOSES_PER_CYCLE: u8 = 10;
const MAX_SHARED_GRANT: usize = 500_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum C1HistoryFault {
    Cycle, Phase, Origin, Allocation, Capacity, Configuration, Length,
    Grant, RetainedHeap, Overflow, Records, ClosedCount, InternalRecord,
    Active(C1ActiveFault),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase { Recording, Sealed, Prepared, Restored, Poisoned }

struct UndoEntry {
    before_len: usize,
    evicted: Option<ThinkingWindow>,
    retained_bytes: usize,
}

/// No Clone, serde, reset, mutable native references or construction from bytes.
/// Raw pointers are identity witnesses only; they are never dereferenced.
/// They do not prove an exclusive borrow or forbid unrecorded outside mutations.
pub(crate) struct C1HistoryUndo {
    owner: *const DeepThinkingManager,
    slot: *const VecDeque<ThinkingWindow>,
    allocation: *const ThinkingWindow,
    capacity: usize,
    max_history: usize,
    initial_len: usize,
    expected_len: usize,
    records: [Option<UndoEntry>; MAX_RECORDS],
    used: usize,
    closed: [u8; 2],
    last_cycle: usize,
    retained_bytes: usize,
    retained_grant: usize,
    phase: Phase,
    first_fault: Option<C1HistoryFault>,
}

/// Holds actual targets exclusively after all local checks and before mutation.
/// The complete controller must stage every other section before committing.
pub(crate) struct C1BoundHistoryRewind<'loan> {
    log: &'loan mut C1HistoryUndo,
    target: &'loan mut VecDeque<ThinkingWindow>,
}

/// One exclusive projection for the combined history and active-state commit.
/// Both local preflights finish before this binding is returned.
pub(super) struct C1BoundManagerRewind<'loan> {
    log: &'loan mut C1HistoryUndo,
    target: &'loan mut DeepThinkingManager,
    active: C1StagedActive,
}

fn retained_window_bytes(window: &ThinkingWindow) -> Result<usize, C1HistoryFault> {
    // Exhaustive destructure makes new declared fields a future type-check gate.
    let ThinkingWindow { topic, opened_cycle: _, planned_cycles: _,
        accumulated_signals, current_cycle: _, minimum_signals: _, trigger: _ } = window;
    let mut total = accumulated_signals.capacity()
        .checked_mul(std::mem::size_of::<String>())
        .and_then(|n| n.checked_add(topic.capacity()))
        .ok_or(C1HistoryFault::Overflow)?;
    for signal in accumulated_signals {
        total = total.checked_add(signal.capacity()).ok_or(C1HistoryFault::Overflow)?;
    }
    Ok(total)
}

fn buffer_identity(history: &VecDeque<ThinkingWindow>) -> *const ThinkingWindow {
    // CONDITIONAL on the pinned VecDeque source: slice_ranges always sets the
    // second range's start to zero, including an empty second range. Stable API
    // alone does not promise this pointer identity. No head value is exported.
    history.as_slices().1.as_ptr()
}

impl C1HistoryUndo {
    pub(crate) fn capture_at_c93(
        manager: &DeepThinkingManager,
        actual_cycle: usize,
        inline_grant: usize,
        retained_heap_grant: usize,
    ) -> Result<Self, C1HistoryFault> {
        if actual_cycle != 93 { return Err(C1HistoryFault::Cycle); }
        if inline_grant < std::mem::size_of::<Self>()
            || inline_grant.checked_add(retained_heap_grant)
                .filter(|total| *total <= MAX_SHARED_GRANT).is_none()
        { return Err(C1HistoryFault::Grant); }
        let history = &manager.history;
        // Ensures every native evict-then-append can avoid queue growth,
        // including max_history=0. No normalization of source state occurs.
        if history.capacity() == 0 || manager.max_history > history.capacity() {
            return Err(C1HistoryFault::Capacity);
        }
        Ok(Self {
            owner: manager, slot: history, allocation: buffer_identity(history),
            capacity: history.capacity(), max_history: manager.max_history,
            initial_len: history.len(), expected_len: history.len(),
            records: std::array::from_fn(|_| None), used: 0, closed: [0, 0],
            last_cycle: 94, retained_bytes: 0, retained_grant: retained_heap_grant,
            phase: Phase::Recording, first_fault: None,
        })
    }

    fn fail<T>(&mut self, fault: C1HistoryFault) -> Result<T, C1HistoryFault> {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = Phase::Poisoned;
        Err(first)
    }

    fn phase(&mut self, expected: Phase) -> Result<(), C1HistoryFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != expected { return self.fail(C1HistoryFault::Phase); }
        Ok(())
    }

    fn check_owner(&mut self, manager: &DeepThinkingManager) -> Result<(), C1HistoryFault> {
        match self.inspect_owner(manager) {
            Ok(()) => Ok(()),
            Err(fault) => self.fail(fault),
        }
    }

    // Shared validation; the mutating route still latches failures above.
    fn inspect_owner(&self, manager: &DeepThinkingManager) -> Result<(), C1HistoryFault> {
        if !std::ptr::eq(self.owner, manager) || !std::ptr::eq(self.slot, &manager.history) {
            return Err(C1HistoryFault::Origin);
        }
        if manager.history.capacity() != self.capacity {
            return Err(C1HistoryFault::Capacity);
        }
        if buffer_identity(&manager.history) != self.allocation {
            return Err(C1HistoryFault::Allocation);
        }
        if manager.max_history != self.max_history {
            return Err(C1HistoryFault::Configuration);
        }
        if manager.history.len() != self.expected_len {
            return Err(C1HistoryFault::Length);
        }
        Ok(())
    }

    fn inspect_current_records(&self, manager: &DeepThinkingManager) -> Result<(), C1HistoryFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        self.inspect_owner(manager)?;
        if self.capacity == 0 || self.initial_len > self.capacity
            || self.expected_len > self.capacity || self.max_history > self.capacity {
            return Err(C1HistoryFault::Capacity);
        }
        if self.used > MAX_RECORDS { return Err(C1HistoryFault::Records); }
        if self.closed.iter().any(|&count| count > MAX_CLOSES_PER_CYCLE)
            || usize::from(self.closed[0]).checked_add(usize::from(self.closed[1])) != Some(self.used) {
            return Err(C1HistoryFault::ClosedCount);
        }
        if self.last_cycle != if self.closed[1] == 0 { 94 } else { 95 } {
            return Err(C1HistoryFault::Cycle);
        }
        if self.retained_bytes > self.retained_grant { return Err(C1HistoryFault::RetainedHeap); }
        let records = self.records.get(..self.used).ok_or(C1HistoryFault::Records)?;
        if records.iter().any(Option::is_none)
            || self.records.get(self.used..).ok_or(C1HistoryFault::Records)?.iter().any(Option::is_some) {
            return Err(C1HistoryFault::Records);
        }
        let mut length = self.expected_len;
        let mut retained = self.retained_bytes;
        for record in records.iter().rev() {
            let record = record.as_ref().ok_or(C1HistoryFault::Records)?;
            if record.before_len > self.capacity { return Err(C1HistoryFault::InternalRecord); }
            let evicted = record.before_len >= self.max_history && record.before_len != 0;
            if record.evicted.is_some() != evicted { return Err(C1HistoryFault::InternalRecord); }
            let after = record.before_len.checked_sub(usize::from(evicted))
                .and_then(|n| n.checked_add(1)).ok_or(C1HistoryFault::Overflow)?;
            if after == 0 || after > self.capacity || after != length { return Err(C1HistoryFault::InternalRecord); }
            let bytes = match &record.evicted { Some(window) => retained_window_bytes(window)?, None => 0 };
            if bytes != record.retained_bytes { return Err(C1HistoryFault::RetainedHeap); }
            retained = retained.checked_sub(bytes).ok_or(C1HistoryFault::RetainedHeap)?;
            length = record.before_len;
        }
        if length != self.initial_len || retained != 0 { return Err(C1HistoryFault::InternalRecord); }
        Ok(())
    }

    /// Exactly the history portion of native tick: conditional pop_front,
    /// win.clone(), push_back. Retains the evicted OWNED value instead of
    /// dropping it. Native window selection/counters/observers remain outside.
    /// A clone panic leaves this log poisoned and invalidates the whole attempt.
    pub(crate) fn append_closed(
        &mut self, manager: &mut DeepThinkingManager, cycle: usize, win: &ThinkingWindow,
    ) -> Result<(), C1HistoryFault> {
        self.phase(Phase::Recording)?;
        self.check_owner(manager)?;
        if !(94..=95).contains(&cycle) || cycle < self.last_cycle {
            return self.fail(C1HistoryFault::Cycle);
        }
        let cycle_index = cycle - 94;
        if self.closed[cycle_index] >= MAX_CLOSES_PER_CYCLE {
            return self.fail(C1HistoryFault::ClosedCount);
        }
        if self.used >= MAX_RECORDS { return self.fail(C1HistoryFault::Records); }
        let before_len = manager.history.len();
        let evict = before_len >= self.max_history && before_len != 0;
        let after_pop = before_len - usize::from(evict);
        if after_pop >= self.capacity { return self.fail(C1HistoryFault::Capacity); }
        let extra = if evict {
            match retained_window_bytes(manager.history.front().expect("nonempty history")) {
                Ok(bytes) => bytes,
                Err(fault) => return self.fail(fault),
            }
        } else { 0 };
        let next_retained = match self.retained_bytes.checked_add(extra) {
            Some(bytes) if bytes <= self.retained_grant => bytes,
            Some(_) => return self.fail(C1HistoryFault::RetainedHeap),
            None => return self.fail(C1HistoryFault::Overflow),
        };
        // All local capacity/grant checks precede the first deque mutation.
        // This state also remains poison if an unwinding panic is caught outside.
        self.phase = Phase::Poisoned;
        let removed = if before_len >= self.max_history {
            manager.history.pop_front()
        } else { None };
        manager.history.push_back(win.clone());
        assert_eq!(removed.is_some(), evict, "history eviction invariant");
        assert_eq!(manager.history.capacity(), self.capacity, "history grew");
        assert_eq!(buffer_identity(&manager.history), self.allocation, "history allocation changed");
        self.records[self.used] = Some(UndoEntry { before_len, evicted: removed, retained_bytes: extra });
        self.used += 1;
        self.closed[cycle_index] += 1;
        self.last_cycle = cycle;
        self.expected_len = after_pop + 1;
        self.retained_bytes = next_retained;
        self.phase = Phase::Recording;
        Ok(())
    }

    pub(crate) fn seal_at_c95(
        &mut self, manager: &DeepThinkingManager, actual_cycle: usize,
    ) -> Result<(), C1HistoryFault> {
        self.phase(Phase::Recording)?;
        self.check_owner(manager)?;
        if actual_cycle != 95 { return self.fail(C1HistoryFault::Cycle); }
        self.phase = Phase::Sealed;
        Ok(())
    }

    pub(crate) fn retained_heap_bytes(&self) -> usize { self.retained_bytes }

    fn preflight_rewind(&mut self, manager: &DeepThinkingManager) -> Result<(), C1HistoryFault> {
        self.phase(Phase::Sealed)?;
        self.check_owner(manager)?;
        // Reject inconsistent controls before indexing or slicing the records.
        if self.used > MAX_RECORDS || self.closed.iter().any(|n| *n > MAX_CLOSES_PER_CYCLE)
            || usize::from(self.closed[0]) + usize::from(self.closed[1]) != self.used
            || self.last_cycle != if self.closed[1] == 0 { 94 } else { 95 }
        { return self.fail(C1HistoryFault::InternalRecord); }
        let mut length = self.expected_len;
        let mut retained = self.retained_bytes;
        for index in (0..self.used).rev() {
            let entry = match &self.records[index] {
                Some(entry) => entry,
                None => return self.fail(C1HistoryFault::InternalRecord),
            };
            let evicted = usize::from(entry.evicted.is_some());
            let after = match entry.before_len.checked_sub(evicted)
                .and_then(|n| n.checked_add(1)) {
                Some(n) => n,
                None => return self.fail(C1HistoryFault::InternalRecord),
            };
            if length != after || length == 0 || length > self.capacity {
                return self.fail(C1HistoryFault::InternalRecord);
            }
            length -= 1;
            if evicted != 0 {
                if length >= self.capacity { return self.fail(C1HistoryFault::Capacity); }
                length += 1;
            }
            if length != entry.before_len { return self.fail(C1HistoryFault::InternalRecord); }
            retained = match retained.checked_sub(entry.retained_bytes) {
                Some(n) => n,
                None => return self.fail(C1HistoryFault::InternalRecord),
            };
        }
        if length != self.initial_len || retained != 0
            || self.records[self.used..].iter().any(Option::is_some)
        { return self.fail(C1HistoryFault::InternalRecord); }
        self.phase = Phase::Prepared;
        Ok(())
    }

    pub(crate) fn prepare_rewind<'loan>(
        &'loan mut self, manager: &'loan mut DeepThinkingManager,
    ) -> Result<C1BoundHistoryRewind<'loan>, C1HistoryFault> {
        self.preflight_rewind(manager)?;
        Ok(C1BoundHistoryRewind { log: self, target: &mut manager.history })
    }

    pub(super) fn prepare_manager_rewind<'loan>(
        &'loan mut self, manager: &'loan mut DeepThinkingManager, active: C1StagedActive,
    ) -> Result<C1BoundManagerRewind<'loan>, C1HistoryFault> {
        if let Err(fault) = active.check_target(manager) { return self.fail(C1HistoryFault::Active(fault)); }
        self.preflight_rewind(manager)?;
        Ok(C1BoundManagerRewind { log: self, target: manager, active })
    }
}

impl C1BoundManagerRewind<'_> {
    pub(super) fn commit_deep_thinking_only(self) {
        let Self { log, target, active } = self;
        C1BoundHistoryRewind { log, target: &mut target.history }.commit_history_only();
        // The combined binding retained the manager exclusively throughout.
        // Panic in history above prevents this step and invalidates the attempt.
        active.commit_prechecked(target);
    }
}

impl C1BoundHistoryRewind<'_> {
    /// Only history is restored. No organism cycle, map, RNG or other section.
    /// There is no automatic rollback on Drop and no retry after partial commit.
    pub(crate) fn commit_history_only(self) {
        let Self { log, target } = self;
        log.phase = Phase::Poisoned;
        while log.used != 0 {
            let index = log.used - 1;
            let entry = log.records[index].take().expect("preflighted undo entry");
            let appended = target.pop_back().expect("preflighted history suffix");
            if let Some(original) = entry.evicted { target.push_front(original); }
            drop(appended);
            log.used = index;
        }
        assert_eq!(target.len(), log.initial_len, "history initial length");
        assert_eq!(target.capacity(), log.capacity, "history capacity");
        assert_eq!(buffer_identity(target), log.allocation, "history buffer");
        assert!(log.records.iter().all(Option::is_none), "history undo records remain");
        log.expected_len = log.initial_len;
        log.retained_bytes = 0;
        log.closed = [0, 0];
        log.last_cycle = 94;
        log.phase = Phase::Restored;
    }
}

pub(crate) mod route;

#[cfg(test)]
mod tests;
