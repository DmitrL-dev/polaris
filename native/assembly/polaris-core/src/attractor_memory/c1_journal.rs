//! Source-only C1 AttractorMemory observer proposal. No branch authority or I/O.
//! Prepared for `attractor_memory::c1_journal` behind `c1-replay-v1`.

use super::observer::{AttractorEvent, AttractorObserver};
use super::{AttractorMemory, PresentationResult};

const WIRE_CAPACITY: usize = 4_096;
const HEADER_BYTES: usize = 24;
const RECORD_OVERHEAD: usize = 41;
const MAX_NAME_BYTES: usize = 1_024;
const MAX_ATTRACTORS: usize = 256;
const MAX_EVENTS: u8 = 2;
const MAX_MEMORY_GRANT: usize = 500_000_000;
const MAGIC: &[u8; 8] = b"C1AMJ001";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1AttractorFault {
    Cycle,
    MemoryGrant,
    WireLimit,
    Phase,
    AttractorCapacity,
    AttractorCount,
    NameBytes,
    EventCount,
    IntegerOverflow,
    WireBudget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Fresh,
    Admitted,
    InPresent,
    PresentDone,
    Complete,
    Poisoned,
}

/// Fixed inline, one-presentation observer ledger. The future controller
/// owns branch authority and cumulative resource accounting. No Clone/serde.
pub(crate) struct C1AttractorJournal {
    bytes: [u8; WIRE_CAPACITY],
    wire_limit: usize,
    used: usize,
    cycle: usize,
    events: u32,
    phase_events: u8,
    phase: Phase,
    first_fault: Option<C1AttractorFault>,
}

impl C1AttractorJournal {
    /// Charge the entire inline value, including the 4 KiB buffer.
    pub(crate) fn new(
        cycle: usize,
        memory_grant_bytes: usize,
        wire_limit: usize,
    ) -> Result<Self, C1AttractorFault> {
        if cycle != 94 && cycle != 95 {
            return Err(C1AttractorFault::Cycle);
        }
        if memory_grant_bytes < std::mem::size_of::<Self>()
            || memory_grant_bytes > MAX_MEMORY_GRANT
        {
            return Err(C1AttractorFault::MemoryGrant);
        }
        if !(HEADER_BYTES..=WIRE_CAPACITY).contains(&wire_limit) {
            return Err(C1AttractorFault::WireLimit);
        }
        Ok(Self {
            bytes: [0; WIRE_CAPACITY],
            wire_limit,
            used: 0,
            cycle,
            events: 0,
            phase_events: 0,
            phase: Phase::Fresh,
            first_fault: None,
        })
    }

    /// Pure C1 preflight; it neither edits rows nor touches the PQ index.
    pub(crate) fn validate_manager(manager: &AttractorMemory) -> Result<(), C1AttractorFault> {
        if manager.max_attractors > MAX_ATTRACTORS {
            return Err(C1AttractorFault::AttractorCapacity);
        }
        if manager.attractors.len() > manager.max_attractors
            || manager.attractors.len() > MAX_ATTRACTORS
        {
            return Err(C1AttractorFault::AttractorCount);
        }
        if manager
            .attractors
            .iter()
            .any(|attractor| attractor.name.len() > MAX_NAME_BYTES)
        {
            return Err(C1AttractorFault::NameBytes);
        }
        Ok(())
    }

    fn fail<T>(&mut self, fault: C1AttractorFault) -> Result<T, C1AttractorFault> {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = Phase::Poisoned;
        Err(first)
    }

    fn check(&mut self, expected: Phase, actual_cycle: usize) -> Result<(), C1AttractorFault> {
        if let Some(fault) = self.first_fault {
            return Err(fault);
        }
        if self.phase != expected {
            return self.fail(C1AttractorFault::Phase);
        }
        if self.cycle != actual_cycle {
            return self.fail(C1AttractorFault::Cycle);
        }
        Ok(())
    }

    /// The controller supplies frozen cycle time. No wall-clock read.
    pub(crate) fn admit_cycle(
        &mut self,
        actual_cycle: usize,
        unix_seconds: u64,
    ) -> Result<(), C1AttractorFault> {
        self.check(Phase::Fresh, actual_cycle)?;
        self.bytes[..8].copy_from_slice(MAGIC);
        self.bytes[8..16].copy_from_slice(&(actual_cycle as u64).to_le_bytes());
        self.bytes[16..24].copy_from_slice(&unix_seconds.to_le_bytes());
        self.used = HEADER_BYTES;
        self.phase = Phase::Admitted;
        Ok(())
    }

    /// Recheck before `present_with_observer` can mutate an attractor.
    pub(crate) fn begin_present(
        &mut self,
        actual_cycle: usize,
        manager: &AttractorMemory,
        name_hint: &str,
    ) -> Result<(), C1AttractorFault> {
        self.check(Phase::Admitted, actual_cycle)?;
        if let Err(fault) = Self::validate_manager(manager) {
            return self.fail(fault);
        }
        if name_hint.len() > MAX_NAME_BYTES {
            return self.fail(C1AttractorFault::NameBytes);
        }
        self.phase_events = 0;
        self.phase = Phase::InPresent;
        Ok(())
    }

    pub(crate) fn finish_present(&mut self, actual_cycle: usize) -> Result<(), C1AttractorFault> {
        self.check(Phase::InPresent, actual_cycle)?;
        self.phase = Phase::PresentDone;
        Ok(())
    }

    pub(crate) fn finish_cycle(&mut self, actual_cycle: usize) -> Result<(), C1AttractorFault> {
        self.check(Phase::PresentDone, actual_cycle)?;
        self.phase = Phase::Complete;
        Ok(())
    }

    /// Readback is for the future controller after successful completion.
    pub(crate) fn encoded(&mut self) -> Result<&[u8], C1AttractorFault> {
        self.check(Phase::Complete, self.cycle)?;
        Ok(&self.bytes[..self.used])
    }

    pub(crate) fn event_count(&mut self) -> Result<u32, C1AttractorFault> {
        self.check(Phase::Complete, self.cycle)?;
        Ok(self.events)
    }

    fn record_event(
        &mut self,
        actual_cycle: usize,
        event: AttractorEvent<'_>,
    ) -> Result<(), C1AttractorFault> {
        self.check(Phase::InPresent, actual_cycle)?;
        if self.phase_events >= MAX_EVENTS {
            return self.fail(C1AttractorFault::EventCount);
        }
        let (kind, id, related_id, counter, a, b, name) = match event {
            AttractorEvent::Seeded { id, name, emotional_charge } => {
                (1, id, 0, 0, 0.5_f32, emotional_charge, name)
            }
            AttractorEvent::Evicted { id, name, final_strength, activations } => {
                (2, id, 0, activations, final_strength, 0.0, name)
            }
            AttractorEvent::ProtectedAtCapacity { refused_id, anchor_drift, sim } => {
                (3, refused_id, 0, 0, anchor_drift, sim, "")
            }
            AttractorEvent::Protected { refused_id, seeded_id, anchor_drift, sim } => {
                (4, refused_id, seeded_id, 0, anchor_drift, sim, "")
            }
            AttractorEvent::DistortionMilestone { id, name, total_distortions, sim, new_strength } => {
                (5, id, 0, total_distortions, sim, new_strength, name)
            }
        };
        let name_bytes = name.as_bytes();
        if name_bytes.len() > MAX_NAME_BYTES {
            return self.fail(C1AttractorFault::NameBytes);
        }
        let name_len = match u32::try_from(name_bytes.len()) {
            Ok(value) => value,
            Err(_) => return self.fail(C1AttractorFault::IntegerOverflow),
        };
        let next_events = match self.events.checked_add(1) {
            Some(value) => value,
            None => return self.fail(C1AttractorFault::IntegerOverflow),
        };
        let end = match self.used.checked_add(RECORD_OVERHEAD)
            .and_then(|value| value.checked_add(name_bytes.len()))
        {
            Some(value) if value <= self.wire_limit => value,
            _ => return self.fail(C1AttractorFault::WireBudget),
        };
        let record = &mut self.bytes[self.used..end];
        record[..4].copy_from_slice(&self.events.to_le_bytes());
        record[4] = kind;
        record[5..13].copy_from_slice(&id.to_le_bytes());
        record[13..21].copy_from_slice(&related_id.to_le_bytes());
        record[21..29].copy_from_slice(&counter.to_le_bytes());
        record[29..33].copy_from_slice(&a.to_bits().to_le_bytes());
        record[33..37].copy_from_slice(&b.to_bits().to_le_bytes());
        record[37..41].copy_from_slice(&name_len.to_le_bytes());
        record[41..].copy_from_slice(name_bytes);
        self.used = end;
        self.events = next_events;
        self.phase_events += 1;
        Ok(())
    }
}

impl AttractorObserver for C1AttractorJournal {
    fn record(&mut self, cycle: usize, event: AttractorEvent<'_>) {
        self.record_event(cycle, event)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
    }
}

impl AttractorMemory {
    /// Native functional transition with a C1 observer. A failed observer
    /// may panic after mutation; the whole attempt must be abandoned.
    pub(crate) fn c1_present(
        &mut self,
        cycle: usize,
        name_hint: &str,
        embedding: &[f32],
        emotional_charge: f32,
        journal: &mut C1AttractorJournal,
    ) -> PresentationResult {
        journal.begin_present(cycle, self, name_hint)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        let result = self.present_with_observer(
            cycle,
            name_hint,
            embedding,
            emotional_charge,
            &mut *journal,
        );
        journal.finish_present(cycle)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        result
    }
}

#[cfg(test)]
mod tests;

mod readback;
