//! Addressed replay controls; source proposal, native qualification NOT_RUN.
//! Original identities are checked in process, not serialized as addresses.
//! The monotone ordinal is checked separately; no observer-only exemption or
//! full canonical C1State is established by these local comparisons.
use super::*;
mod control_export;

#[derive(Clone, Copy)]
struct Storage { pointer: usize, length: usize, capacity: usize }
impl Storage {
    fn of<T>(value: &Vec<T>) -> Self {
        Self { pointer: value.as_ptr() as usize, length: value.len(), capacity: value.capacity() }
    }
    fn allocation<T>(&self, value: &Vec<T>) -> Result<()> {
        if value.as_ptr() as usize != self.pointer || value.capacity() != self.capacity {
            return Err(C1AstroFault::Pointer);
        }
        if value.len() > self.capacity { return Err(C1AstroFault::Capacity); }
        Ok(())
    }
    fn exact<T>(&self, value: &Vec<T>) -> Result<()> {
        self.allocation(value)?;
        if value.len() != self.length { return Err(C1AstroFault::Capacity); }
        Ok(())
    }
}
struct AstroReady {
    head: Option<usize>,
    calcium: Storage, counts: Storage, initial: Storage,
    expected: Storage, inverse: Storage,
}
pub(super) struct ReadyControl {
    slots: [usize; 2], needs: C1AstroNeeds,
    image: Storage, arena: Storage, shadow: Storage,
    astro: Option<AstroReady>, original_last: Option<Witness>,
}
impl ReadyControl {
    pub(super) fn capture(slots: [usize; 2], needs: C1AstroNeeds,
        image: &Vec<u8>, arena: &Vec<u8>, shadow: &Vec<u8>,
        astro: &Option<AstroBaseline>, original_last: Option<Witness>) -> Self
    {
        Self { slots, needs, image: Storage::of(image), arena: Storage::of(arena),
            shadow: Storage::of(shadow), original_last,
            astro: astro.as_ref().map(|a| AstroReady { head: a.initial_head,
                calcium: Storage::of(&a.calcium), counts: Storage::of(&a.counts),
                initial: Storage::of(&a.initial), expected: Storage::of(&a.expected),
                inverse: Storage::of(&a.inverse) }) }
    }
    pub(super) fn captured_head(&self) -> Result<Option<usize>> {
        self.astro.as_ref().map(|a| a.head).ok_or(C1AstroFault::Presence)
    }
}

impl C1AstroPairCheckpoint {
    /// Inspect all reserved control allocations before slicing journal ranges.
    /// This does not rebase any identity or manufacture a new native owner.
    pub(super) fn check_control_storage(&self) -> Result<()> {
        if self.slots != self.ready.slots || self.needs != self.ready.needs
            || self.original_last != self.ready.original_last {
            return Err(C1AstroFault::Image);
        }
        self.ready.image.exact(&self.image)?;
        self.ready.arena.exact(&self.arena)?;
        self.ready.shadow.exact(&self.scratch_shadow)?;
        if self.image.len() != self.needs.image_bytes || self.arena.len() != self.needs.arena_bytes
            || self.scratch_shadow.len() != self.needs.scratch_shadow_bytes
            || self.needs.scratch_shadow_bytes != PUSHES * (BITMAP_IMAGE_MAX + ARRAY_IMAGE_MAX)
            || self.arena.len().checked_sub(self.image.len()) != Some(self.scratch_shadow.len()) {
            return Err(C1AstroFault::Capacity);
        }
        match (&self.astro, &self.ready.astro) {
            (None, None) => {},
            (Some(a), Some(r)) => {
                r.calcium.exact(&a.calcium)?; r.counts.exact(&a.counts)?;
                r.initial.exact(&a.initial)?; r.expected.allocation(&a.expected)?;
                r.inverse.allocation(&a.inverse)?;
                if a.used > PUSHES || a.records[a.used..].iter().any(Option::is_some) {
                    return Err(C1AstroFault::Record);
                }
                if [a.initial_head, a.expected_head].into_iter().flatten().any(|h| h >= a.queue_cap) {
                    return Err(C1AstroFault::Pointer);
                }
            },
            _ => return Err(C1AstroFault::Presence),
        }
        Ok(())
    }

    /// Shadow bytes are written only at the two admitted suffix write sites.
    /// They retain the exact written bytes after a last-array owner is dropped.
    /// This is ordinary in-process integrity evidence, not protection against
    /// arbitrary simultaneous corruption of both copies or private Rust state.
    pub(super) fn check_scratch(&self) -> Result<()> {
        if self.arena.get(self.image.len()..) != Some(self.scratch_shadow.as_slice()) {
            return Err(C1AstroFault::Image);
        }
        Ok(())
    }
    pub(super) fn record_scratch(&mut self, start: usize, end: usize, slot_bytes: usize) -> Result<()> {
        self.check_control_storage()?;
        let slot_end = add(start, slot_bytes)?;
        if start < self.image.len() || end < start || end > slot_end || slot_end > self.arena.len() {
            return Err(C1AstroFault::Image);
        }
        let from = start.checked_sub(self.image.len()).ok_or(C1AstroFault::Image)?;
        let to = end.checked_sub(self.image.len()).ok_or(C1AstroFault::Image)?;
        let source = self.arena.get(start..end).ok_or(C1AstroFault::Image)?;
        self.scratch_shadow.get_mut(from..to).ok_or(C1AstroFault::Image)?.copy_from_slice(source);
        self.check_scratch()
    }

    /// Called only after native inverse, all owned records consumed, and the
    /// original declared values checked. No failed or pending record is erased.
    pub(super) fn retire_scratch(&mut self) -> Result<()> {
        self.check_control_storage()?; self.check_scratch()?;
        if self.arena.get(..self.image.len()) != Some(self.image.as_slice())
            || self.retained_last.is_some() || self.current_last != self.original_last {
            return Err(C1AstroFault::Image);
        }
        if let Some(a) = &self.astro {
            if a.used != 0 || a.pending.is_some() || a.records.iter().any(Option::is_some)
                || a.expected.len() != a.initial.len() || a.inverse.len() != a.initial.len()
                || a.expected.iter().enumerate().any(|(i, v)| *v != Origin::Initial(i))
                || a.inverse.iter().enumerate().any(|(i, v)| *v != Origin::Initial(i)) {
                return Err(C1AstroFault::Record);
            }
        }
        self.arena[self.image.len()..].fill(0);
        self.scratch_shadow.fill(0);
        Ok(())
    }

    /// Values that may be reset after a successful inverse. The ordinal and
    /// genuine first fault are never reset to their initial capture values.
    pub(super) fn check_ready_values(&self, gate: &Option<AstrocyteGate>,
        last: &Option<Array1<f32>>) -> Result<()>
    {
        self.check_control_storage()?; self.check_scratch()?;
        if self.completed != 93 || self.active != 0 || self.last_writes != 0 || self.awake.is_some()
            || self.wrote_this_cycle || self.updated_this_cycle || self.grew_this_cycle
            || self.retained_last.is_some() || self.current_last != self.original_last {
            return Err(C1AstroFault::Record);
        }
        if self.scratch_shadow.iter().any(|byte| *byte != 0) { return Err(C1AstroFault::Image); }
        match (&self.astro, &self.ready.astro) {
            (None, None) => {},
            (Some(a), Some(r)) => {
                r.expected.exact(&a.expected)?; r.inverse.exact(&a.inverse)?;
                if !a.inverse.is_empty() || a.used != 0 || a.pending.is_some()
                    || a.records.iter().any(Option::is_some)
                    || a.expected.iter().enumerate().any(|(i, v)| *v != Origin::Initial(i))
                    || a.initial_head != r.head || a.expected_head != r.head {
                    return Err(C1AstroFault::Record);
                }
            },
            _ => return Err(C1AstroFault::Presence),
        }
        self.validate(gate, last)?;
        check_last(last, self.original_last, &self.arena)?;
        let baseline = Witness { pointer: 0, start: 0, end: self.image.len(), storage: 0 };
        check_image(&self.image, baseline, |put| emit_pair(gate, last, put))
    }

    /// Local Ready boundary only. The caller/common guard must latch an error.
    /// This is neither a full canonical control export nor a replay permit.
    pub(crate) fn verify_ready_c93(&self, gate: &Option<AstrocyteGate>, last: &Option<Array1<f32>>,
        cycle: usize, expected_branch: usize) -> Result<()>
    {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.phase != Phase::Ready || cycle != 93 { return Err(C1AstroFault::Cycle); }
        if expected_branch >= MAX_BRANCHES || self.branch_ordinal != expected_branch {
            return Err(C1AstroFault::Order);
        }
        self.check_ready_values(gate, last)
    }
}
