//! Checked undo/reuse of the original recent_accuracy buffer for C94/C95.
//! NOT_ADOPTED source proposal; local reuse does not open the common controller.
//! Only this queue is restored; other Cell fields, BPTT and full C1 remain open.
//! Exact operational layout is conditional on the pinned VecDeque implementation.

use super::PolarRecurrentCell;
use std::collections::VecDeque;

const MAX_VALUES: usize = 100;
const RECORDS: usize = 2;
const MAX_BRANCHES: usize = 8;
const MAX_INLINE_GRANT: usize = 500_000_000;
pub(crate) const IMAGE_BYTES: usize = 32 + MAX_VALUES * 4;
pub(crate) const PREPARE_SCRATCH_BYTES: usize = IMAGE_BYTES + (MAX_VALUES + 1) * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1AccuracyFault {
    Platform, CaptureCycle, Cycle, Phase, Owner, Allocation, Capacity, Limit,
    Length, Values, InlineGrant, Image, Record, AbandonedRewind, InterruptedCommit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Ready, Admitted, Updated, Complete, Prepared, Restored, Poisoned }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    before_len: usize,
    appended_bits: u32,
    evicted_bits: Option<u32>,
}

/// No Clone, serde, default, unconditional reset or native mutable accessor.
/// Checked local rearm neither creates a new route nor grants a native cycle.
/// Pointers are never dereferenced. The enclosing controller must retain the
/// original Cell exclusively and admit capture only once. Pointer equality
/// alone does not establish either property or protect against address reuse.
pub(crate) struct C1AccuracyRoute {
    owner: *const PolarRecurrentCell,
    slot: *const VecDeque<f32>,
    allocation: *const f32,
    capacity: usize,
    limit: usize,
    initial_len: usize,
    expected_len: usize,
    baseline: [u32; MAX_VALUES],
    expected: [u32; MAX_VALUES],
    records: [Option<Record>; RECORDS],
    used: usize,
    completed_cycle: usize,
    active_cycle: usize,
    phase: Phase,
    first_fault: Option<C1AccuracyFault>,
    branch_ordinal: usize,
}

pub(crate) struct C1BoundAccuracyRewind<'loan> {
    log: &'loan mut C1AccuracyRoute,
    target: &'loan mut VecDeque<f32>,
    committing: bool,
    committed: bool,
}

fn buffer_identity(queue: &VecDeque<f32>) -> *const f32 {
    // Pinned std slice_ranges makes the second range start at allocation zero,
    // even if that range is empty. This is not a stable public-API guarantee.
    queue.as_slices().1.as_ptr()
}

fn logical_bits(queue: &VecDeque<f32>) -> Result<[u32; MAX_VALUES], C1AccuracyFault> {
    if queue.len() > MAX_VALUES { return Err(C1AccuracyFault::Length); }
    let mut bits = [0; MAX_VALUES];
    for (index, value) in queue.iter().enumerate() { bits[index] = value.to_bits(); }
    Ok(bits)
}

fn room_for_two(mut length: usize, capacity: usize, limit: usize) -> Result<(), C1AccuracyFault> {
    if length > MAX_VALUES { return Err(C1AccuracyFault::Length); }
    if limit > MAX_VALUES { return Err(C1AccuracyFault::Limit); }
    for _ in 0..RECORDS {
        // Native push happens BEFORE eviction. Never reserve or reorder it.
        if length >= capacity { return Err(C1AccuracyFault::Capacity); }
        if length < limit { length += 1; }
        if length > MAX_VALUES { return Err(C1AccuracyFault::Length); }
    }
    Ok(())
}

impl C1AccuracyRoute {
    pub(crate) fn capture_at_c93(cell: &PolarRecurrentCell, actual_cycle: usize,
        inline_grant: usize) -> Result<Self, C1AccuracyFault>
    {
        if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
            return Err(C1AccuracyFault::Platform);
        }
        if actual_cycle != 93 { return Err(C1AccuracyFault::CaptureCycle); }
        if inline_grant < std::mem::size_of::<Self>() || inline_grant > MAX_INLINE_GRANT {
            return Err(C1AccuracyFault::InlineGrant);
        }
        let queue = &cell.recent_accuracy;
        room_for_two(queue.len(), queue.capacity(), cell.max_recent_accuracy)?;
        let baseline = logical_bits(queue)?;
        Ok(Self {
            owner: cell, slot: queue, allocation: buffer_identity(queue),
            capacity: queue.capacity(), limit: cell.max_recent_accuracy,
            initial_len: queue.len(), expected_len: queue.len(), baseline, expected: baseline,
            records: [None; RECORDS], used: 0, completed_cycle: 93, active_cycle: 0,
            phase: Phase::Ready, first_fault: None, branch_ordinal: 0,
        })
    }

    fn fail<T>(&mut self, fault: C1AccuracyFault) -> Result<T, C1AccuracyFault> {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = Phase::Poisoned;
        Err(first)
    }

    fn require_phase(&mut self, expected: Phase) -> Result<(), C1AccuracyFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != expected { return self.fail(C1AccuracyFault::Phase); }
        Ok(())
    }

    fn check_target(&mut self, cell: &PolarRecurrentCell) -> Result<(), C1AccuracyFault> {
        self.check_parts(cell, &cell.recent_accuracy, cell.max_recent_accuracy)
    }

    fn check_parts(&mut self, owner: *const PolarRecurrentCell,
        queue: &VecDeque<f32>, limit: usize) -> Result<(), C1AccuracyFault>
    {
        match self.inspect_parts(owner, queue, limit) {
            Ok(()) => Ok(()),
            Err(fault) => self.fail(fault),
        }
    }

    fn inspect_parts(&self, owner: *const PolarRecurrentCell,
        queue: &VecDeque<f32>, limit: usize) -> Result<(), C1AccuracyFault>
    {
        if !std::ptr::eq(self.owner, owner) || !std::ptr::eq(self.slot, queue) {
            return Err(C1AccuracyFault::Owner);
        }
        if queue.capacity() != self.capacity { return Err(C1AccuracyFault::Capacity); }
        if buffer_identity(queue) != self.allocation { return Err(C1AccuracyFault::Allocation); }
        if limit != self.limit { return Err(C1AccuracyFault::Limit); }
        if queue.len() != self.expected_len { return Err(C1AccuracyFault::Length); }
        match logical_bits(queue) {
            Ok(bits) if bits == self.expected => Ok(()),
            Ok(_) => Err(C1AccuracyFault::Values),
            Err(fault) => Err(fault),
        }
    }

    /// Observe a retired branch without changing its restored phase or ordinal.
    /// The enclosing observation guard, not this read, latches a failed check.
    pub(crate) fn verify_restored_c93(&self, cell: &PolarRecurrentCell,
        cycle: usize, retired_branch: usize) -> Result<(), C1AccuracyFault>
    {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != Phase::Restored { return Err(C1AccuracyFault::Phase); }
        if cycle != 93 || self.completed_cycle != 95 || self.active_cycle != 0
            || self.branch_ordinal >= MAX_BRANCHES || self.branch_ordinal != retired_branch {
            return Err(C1AccuracyFault::Cycle);
        }
        if self.used != 0 || self.records.iter().any(Option::is_some)
            || self.expected_len != self.initial_len || self.expected != self.baseline {
            return Err(C1AccuracyFault::Phase);
        }
        self.inspect_parts(cell, &cell.recent_accuracy, cell.max_recent_accuracy)
    }

    /// Inspect Ready at C93 without mutating the queue or local fault state.
    /// The expected branch is supplied by the common observer, not this route.
    pub(crate) fn verify_ready_c93(&self, cell: &PolarRecurrentCell,
        cycle: usize, expected_branch: usize) -> Result<(), C1AccuracyFault>
    {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != Phase::Ready { return Err(C1AccuracyFault::Phase); }
        if cycle != 93 || self.completed_cycle != 93 || self.active_cycle != 0
            || expected_branch >= MAX_BRANCHES || self.branch_ordinal != expected_branch {
            return Err(C1AccuracyFault::Cycle);
        }
        if self.used != 0 || self.records.iter().any(Option::is_some)
            || self.expected_len != self.initial_len || self.expected != self.baseline {
            return Err(C1AccuracyFault::Phase);
        }
        self.inspect_parts(cell, &cell.recent_accuracy, cell.max_recent_accuracy)
    }

    pub(crate) fn canonical_bytes(&self) -> [u8; IMAGE_BYTES] {
        let mut image = [0; IMAGE_BYTES];
        image[..8].copy_from_slice(b"C1ACC001");
        image[8..16].copy_from_slice(&(self.limit as u64).to_le_bytes());
        image[16..24].copy_from_slice(&(self.capacity as u64).to_le_bytes());
        image[24..32].copy_from_slice(&(self.initial_len as u64).to_le_bytes());
        for (index, value) in self.baseline.iter().enumerate() {
            image[32 + 4 * index..36 + 4 * index].copy_from_slice(&value.to_le_bytes());
        }
        image
    }

    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(super) fn current_image(&self, cell: &PolarRecurrentCell,
        boundary: super::c1_transaction::C1CellReadBoundary, expected_ordinal: usize)
        -> Result<[u8; IMAGE_BYTES], C1AccuracyFault>
    {
        use super::c1_transaction::C1CellReadBoundary;
        if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
            return Err(C1AccuracyFault::Platform);
        }
        // Identity precedes all reads of the live queue and its configuration.
        if !std::ptr::eq(self.owner, cell) { return Err(C1AccuracyFault::Owner); }
        if let Some(fault) = self.first_fault { return Err(fault); }
        if expected_ordinal >= MAX_BRANCHES || self.branch_ordinal != expected_ordinal {
            return Err(C1AccuracyFault::Cycle);
        }
        let (phase, completed, active) = match boundary {
            C1CellReadBoundary::Ready93 => (Phase::Ready, 93, 0),
            C1CellReadBoundary::Restored93 => (Phase::Restored, 95, 0),
            C1CellReadBoundary::Ready94 => (Phase::Ready, 94, 94),
            C1CellReadBoundary::Complete95 => (Phase::Complete, 95, 95),
        };
        if self.phase != phase || self.completed_cycle != completed || self.active_cycle != active {
            return Err(C1AccuracyFault::Phase);
        }
        self.inspect_parts(cell, &cell.recent_accuracy, cell.max_recent_accuracy)?;
        let bits = logical_bits(&cell.recent_accuracy)?;
        let mut image = [0; IMAGE_BYTES];
        image[..8].copy_from_slice(b"C1ACC001");
        for (index, value) in [cell.max_recent_accuracy, cell.recent_accuracy.capacity(),
            cell.recent_accuracy.len()].into_iter().enumerate() {
            image[8 + 8 * index..16 + 8 * index].copy_from_slice(&(value as u64).to_le_bytes());
        }
        for (index, value) in bits.iter().enumerate() {
            image[32 + 4 * index..36 + 4 * index].copy_from_slice(&value.to_le_bytes());
        }
        Ok(image)
    }

    /// Lifecycle entry. Missing/duplicate calls cannot be silently skipped.
    pub(crate) fn begin_cycle(&mut self, cell: &PolarRecurrentCell, cycle: usize)
        -> Result<(), C1AccuracyFault>
    {
        self.require_phase(Phase::Ready)?;
        self.check_target(cell)?;
        if !(94..=95).contains(&cycle) || self.completed_cycle.checked_add(1) != Some(cycle) {
            return self.fail(C1AccuracyFault::Cycle);
        }
        self.active_cycle = cycle;
        self.phase = Phase::Admitted;
        Ok(())
    }

    /// Calls the unmodified native method exactly once. The queue operations
    /// stay push_back then optional pop_front; all other hunger logic is native.
    pub(crate) fn update_neural_hunger(&mut self, cell: &mut PolarRecurrentCell,
        cycle: usize, current_accuracy: f32, current_myelin: f32, recent_eurekas: usize)
        -> Result<(), C1AccuracyFault>
    {
        self.require_phase(Phase::Admitted)?;
        self.check_target(cell)?;
        if cycle != self.active_cycle { return self.fail(C1AccuracyFault::Cycle); }
        if self.used >= RECORDS || self.records[self.used].is_some() {
            return self.fail(C1AccuracyFault::Record);
        }
        let before_len = self.expected_len;
        if before_len >= self.capacity { return self.fail(C1AccuracyFault::Capacity); }
        let appended_bits = current_accuracy.to_bits();
        let evict = before_len >= self.limit;
        let evicted_bits = if evict {
            Some(if before_len == 0 { appended_bits } else { self.expected[0] })
        } else { None };
        let after_len = before_len + usize::from(!evict);
        if after_len > MAX_VALUES { return self.fail(C1AccuracyFault::Length); }
        let mut next = self.expected;
        if evict {
            if before_len != 0 {
                next.copy_within(1..before_len, 0);
                next[before_len - 1] = appended_bits;
            }
        } else {
            next[before_len] = appended_bits;
        }
        // A caught panic cannot leave a reusable admitted route.
        self.phase = Phase::Poisoned;
        cell.update_neural_hunger(current_accuracy, current_myelin, recent_eurekas);
        self.expected = next;
        self.expected_len = after_len;
        self.check_target(cell)?;
        self.records[self.used] = Some(Record { before_len, appended_bits, evicted_bits });
        self.used += 1;
        self.phase = Phase::Updated;
        Ok(())
    }

    pub(crate) fn finish_cycle(&mut self, cell: &PolarRecurrentCell, cycle: usize)
        -> Result<(), C1AccuracyFault>
    {
        self.require_phase(Phase::Updated)?;
        self.check_target(cell)?;
        if cycle != self.active_cycle || !(94..=95).contains(&cycle) || self.used != cycle - 93 {
            return self.fail(C1AccuracyFault::Cycle);
        }
        self.completed_cycle = cycle;
        self.phase = if cycle == 95 { Phase::Complete } else { Phase::Ready };
        Ok(())
    }

    /// Only a completed original-queue undo may admit the next local suffix.
    /// Validate the retired journal and exact baseline before changing controls.
    /// The common Cell/Retained and persistent attempt grants remain external.
    pub(crate) fn rearm_accuracy_only(&mut self, cell: &PolarRecurrentCell,
        cycle: usize, next_branch: usize) -> Result<(), C1AccuracyFault>
    {
        let previous = self.phase;
        self.phase = Phase::Poisoned;
        if let Some(fault) = self.first_fault { return Err(fault); }
        if previous != Phase::Restored { return self.fail(C1AccuracyFault::Phase); }
        if cycle != 93 || next_branch >= MAX_BRANCHES
            || self.branch_ordinal.checked_add(1) != Some(next_branch)
            || self.completed_cycle != 95 || self.active_cycle != 0 {
            return self.fail(C1AccuracyFault::Cycle);
        }
        if self.used != 0 || self.records.iter().any(Option::is_some)
            || self.expected_len != self.initial_len || self.expected != self.baseline {
            return self.fail(C1AccuracyFault::Record);
        }
        self.check_target(cell)?;
        // No queue/payload write, allocation, recapture, fault or cost reset.
        self.completed_cycle = 93;
        self.branch_ordinal = next_branch;
        self.phase = Phase::Ready;
        Ok(())
    }

    fn check_inverse(&mut self) -> Result<(), C1AccuracyFault> {
        if self.used != RECORDS || self.records.iter().any(Option::is_none) {
            return self.fail(C1AccuracyFault::Record);
        }
        // One extra logical slot is needed BEFORE undo pop_back. No heap.
        let mut scratch = [0_u32; MAX_VALUES + 1];
        scratch[..MAX_VALUES].copy_from_slice(&self.expected);
        let mut length = self.expected_len;
        for index in (0..self.used).rev() {
            let entry = self.records[index].expect("checked record");
            if entry.before_len > MAX_VALUES || entry.before_len >= self.capacity
                || entry.evicted_bits.is_some() != (entry.before_len >= self.limit)
                || length != entry.before_len + usize::from(entry.evicted_bits.is_none())
            { return self.fail(C1AccuracyFault::Record); }
            if let Some(bits) = entry.evicted_bits {
                if length >= self.capacity || length > MAX_VALUES {
                    return self.fail(C1AccuracyFault::Capacity);
                }
                scratch.copy_within(0..length, 1);
                scratch[0] = bits;
                length += 1;
            }
            if length == 0 || scratch[length - 1] != entry.appended_bits {
                return self.fail(C1AccuracyFault::Record);
            }
            length -= 1;
            scratch[length] = 0;
            if length != entry.before_len { return self.fail(C1AccuracyFault::Record); }
        }
        if length != self.initial_len || scratch[..MAX_VALUES] != self.baseline
            || scratch[MAX_VALUES] != 0
        { return self.fail(C1AccuracyFault::Record); }
        Ok(())
    }

    /// All local checks precede the binding. The whole-state controller must
    /// finish every other component's checks before any commit is called.
    pub(crate) fn prepare_rewind<'loan>(&'loan mut self, cell: &'loan mut PolarRecurrentCell,
        actual_cycle: usize, section: &[u8]) -> Result<C1BoundAccuracyRewind<'loan>, C1AccuracyFault>
    {
        let owner = cell as *const PolarRecurrentCell;
        let limit = cell.max_recent_accuracy;
        self.prepare_rewind_parts(owner, &mut cell.recent_accuracy, limit, actual_cycle, section)
    }

    /// Only the Cell module's disjoint transaction and the legacy wrapper call
    /// this. Addresses are compared only; no pointer is dereferenced.
    pub(super) fn prepare_rewind_parts<'loan>(&'loan mut self, owner: *const PolarRecurrentCell,
        queue: &'loan mut VecDeque<f32>, limit: usize, actual_cycle: usize,
        section: &[u8]) -> Result<C1BoundAccuracyRewind<'loan>, C1AccuracyFault>
    {
        self.require_phase(Phase::Complete)?;
        self.check_parts(owner, queue, limit)?;
        if actual_cycle != 95 || self.completed_cycle != 95 || self.active_cycle != 95 {
            return self.fail(C1AccuracyFault::Cycle);
        }
        if section != &self.canonical_bytes()[..] { return self.fail(C1AccuracyFault::Image); }
        self.check_inverse()?;
        self.phase = Phase::Prepared;
        Ok(C1BoundAccuracyRewind { log: self, target: queue,
            committing: false, committed: false })
    }
}

impl C1BoundAccuracyRewind<'_> {
    /// Restore the queue and retire its consumed control journal. Other Cell
    /// fields, native cycle, RNG, budget and common branch authority stay outside.
    pub(crate) fn commit_queue_only(mut self) {
        self.committing = true;
        self.log.phase = Phase::Poisoned;
        while self.log.used != 0 {
            let index = self.log.used - 1;
            let entry = self.log.records[index].take().expect("preflighted record");
            if let Some(bits) = entry.evicted_bits {
                assert!(self.target.len() < self.log.capacity, "undo push would grow");
                self.target.push_front(f32::from_bits(bits));
            }
            let appended = self.target.pop_back().expect("preflighted appended value");
            assert_eq!(appended.to_bits(), entry.appended_bits, "undo value changed");
            assert_eq!(self.target.len(), entry.before_len, "undo length changed");
            assert_eq!(self.target.capacity(), self.log.capacity, "undo capacity changed");
            assert_eq!(buffer_identity(self.target), self.log.allocation, "undo buffer changed");
            self.log.used -= 1;
        }
        assert_eq!(self.target.len(), self.log.initial_len, "baseline length changed");
        assert_eq!(logical_bits(self.target).expect("bounded queue"), self.log.baseline,
            "baseline bits changed");
        // Retire only the fully consumed control journal. A failed assert
        // leaves the binding poisoned through Drop; no error is cleared here.
        assert!(self.log.records.iter().all(Option::is_none), "unconsumed record");
        self.log.expected = self.log.baseline;
        self.log.expected_len = self.log.initial_len;
        self.log.active_cycle = 0;
        self.log.phase = Phase::Restored;
        self.committed = true;
    }
}

impl Drop for C1BoundAccuracyRewind<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let fault = if self.committing { C1AccuracyFault::InterruptedCommit }
                else { C1AccuracyFault::AbandonedRewind };
            let _ = self.log.fail::<()>(fault);
        }
    }
}

#[cfg(feature = "c1-cell-transaction-v1")]
pub(crate) mod control_frame;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod replay_tests;
