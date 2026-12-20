//! Bounded observation of native seeded competence/shadow streams.
//! No replacement RNG, TLS context, branch ID or trace sorting.
use crate::field_cognition::{FieldForwardConfig, FieldPerceptShape};
use std::sync::{Mutex, MutexGuard};

pub(crate) const PROBE_SEED: u64 = 0xC0DE_0000;
const STREAMS: usize = 33; // 16 probes, primary shadow, 16 probe shadows

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum SecondaryFault {
    State = 1, Profile, Geometry, Schedule, TraceBudget, Allocation,
    Layout, FrozenMask, CounterOverflow, Consumption, UnsupportedMethod,
    LockPoisoned, EmptySeed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeRole { Incumbent, Candidate }
impl ProbeRole {
    fn offset(self) -> usize { match self { Self::Incumbent => 0, Self::Candidate => 8 } }
    fn tag(self) -> u64 { match self { Self::Incumbent => 1, Self::Candidate => 2 } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Parent { Primary, Probe(ProbeRole, usize) }
impl Parent {
    fn shadow(self) -> Result<usize, SecondaryFault> {
        match self {
            Self::Primary => Ok(16),
            Self::Probe(role, index) if index < 8 => Ok(17 + role.offset() + index),
            _ => Err(SecondaryFault::Schedule),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Phase {
    Fresh, Admitted, Primary, AfterSettles, AfterPrimary, AwaitLearning,
    Learning, AfterLearning, Finished, Poisoned,
}

// Fixed storage cost. Wire layout is explicit and excludes Rust padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event { ordinal: u64, tag: u8, words: [u64; 12] }

struct Inner {
    phase: Phase,
    first_fault: Option<SecondaryFault>,
    streams: [u8; STREAMS], // 0 absent, 1 opened, 2 finished, 3 skipped, 4 shadow armed, 5 shadow settled
    probe_count: usize,
    owner_bound: bool,
    epsilon_seen: bool,
    evaluation: u8, // 0 none, 1 before active, 2 before done, 3 after active, 4 done
    events: Vec<Event>,
}

impl Inner {
    fn emit(&mut self, tag: u8, values: &[u64]) -> Result<(), SecondaryFault> {
        if values.len() > 12 { return Err(SecondaryFault::State); }
        // All capacity was allocated before admission. No growth or truncation.
        if self.events.len() == self.events.capacity() { return Err(SecondaryFault::TraceBudget); }
        let mut words = [0; 12];
        words[..values.len()].copy_from_slice(values);
        self.events.push(Event { ordinal: self.events.len() as u64, tag, words });
        Ok(())
    }

    fn probe(&self, role: ProbeRole, index: usize) -> Result<usize, SecondaryFault> {
        let wanted = match role { ProbeRole::Incumbent => 1, ProbeRole::Candidate => 3 };
        if self.phase != Phase::Learning || self.evaluation != wanted || index >= self.probe_count {
            return Err(SecondaryFault::Schedule);
        }
        Ok(role.offset() + index)
    }

    fn parent(&self, parent: Parent) -> Result<(), SecondaryFault> {
        match parent {
            Parent::Primary if self.phase == Phase::AfterSettles => Ok(()),
            Parent::Probe(role, index) => {
                let slot = self.probe(role, index)?;
                if self.streams[slot] != 1 { return Err(SecondaryFault::State); }
                Ok(())
            }
            _ => Err(SecondaryFault::State),
        }
    }
}

pub(crate) struct C1SecondaryRoute {
    cycle: u64,
    shape: FieldPerceptShape,
    budget: usize,
    inner: Mutex<Inner>,
}

impl C1SecondaryRoute {
    pub(crate) fn new(cycle: u64, shape: FieldPerceptShape, budget: usize) -> Result<Self, SecondaryFault> {
        if !(94..=95).contains(&cycle) { return Err(SecondaryFault::Schedule); }
        if shape.height == 0 || shape.width == 0 || shape.state_channels == 0
            || shape.height.checked_mul(shape.width).is_none() { return Err(SecondaryFault::Geometry); }
        if budget > 500_000_000 { return Err(SecondaryFault::TraceBudget); }
        let slots = budget / std::mem::size_of::<Event>();
        if slots == 0 { return Err(SecondaryFault::TraceBudget); }
        let mut events = Vec::new();
        events.try_reserve_exact(slots).map_err(|_| SecondaryFault::Allocation)?;
        if events.capacity().checked_mul(std::mem::size_of::<Event>()).ok_or(SecondaryFault::TraceBudget)? > budget {
            return Err(SecondaryFault::TraceBudget);
        }
        Ok(Self { cycle, shape, budget, inner: Mutex::new(Inner {
            phase: Phase::Fresh, first_fault: None, streams: [0; STREAMS],
            probe_count: 0, owner_bound: false, epsilon_seen: false, evaluation: 0, events,
        }) })
    }

    pub(crate) fn budget(&self) -> usize { self.budget }

    /// Actual storage size for the predeclared qualification budget control.
    /// Wire bytes are deliberately not used to infer Rust allocation size.
    #[cfg(test)]
    pub(crate) fn component_event_storage_bytes() -> usize {
        std::mem::size_of::<Event>()
    }

    fn lock(&self) -> Result<MutexGuard<'_, Inner>, SecondaryFault> {
        self.inner.lock().map_err(|_| SecondaryFault::LockPoisoned)
    }

    fn access<T>(&self, f: impl FnOnce(&mut Inner) -> Result<T, SecondaryFault>) -> Result<T, SecondaryFault> {
        let mut inner = self.lock()?;
        if inner.phase == Phase::Poisoned { return Err(inner.first_fault.unwrap_or(SecondaryFault::State)); }
        match f(&mut inner) {
            Ok(value) => Ok(value),
            Err(fault) => {
                if inner.first_fault.is_none() { inner.first_fault = Some(fault); }
                inner.phase = Phase::Poisoned;
                Err(fault)
            }
        }
    }

    pub(crate) fn reject(&self, fault: SecondaryFault) -> SecondaryFault {
        match self.access::<()>(|_| Err(fault)) { Err(first) => first, Ok(()) => fault }
    }

    pub(crate) fn admit(&self, cycle: u64, shape: FieldPerceptShape) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::Fresh { return Err(SecondaryFault::State); }
            if cycle != self.cycle || shape != self.shape { return Err(SecondaryFault::Geometry); }
            if cfg!(any(feature = "gpu", feature = "cuda-kernels"))
                || rayon::current_num_threads() != 1 { return Err(SecondaryFault::Profile); }
            inner.emit(1, &[cycle, shape.height as u64, shape.width as u64, shape.state_channels as u64])?;
            inner.phase = Phase::Admitted;
            Ok(())
        })
    }

    pub(crate) fn primary_begin(&self, config: FieldForwardConfig) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::Admitted { return Err(SecondaryFault::State); }
            inner.emit(2, &[config.effective_settle_steps as u64, config.effective_input_gain_bits as u64,
                config.effective_microcycles as u64])?;
            inner.phase = Phase::Primary;
            Ok(())
        })
    }

    /// Primary words are one contiguous block before any secondary stream.
    /// This event references the original ordered primary record vector; no copy/sort.
    pub(crate) fn primary_words(&self, length: usize) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::Primary || length == 0 { return Err(SecondaryFault::State); }
            inner.emit(3, &[0, length as u64])?;
            inner.phase = Phase::AfterSettles;
            Ok(())
        })
    }

    pub(crate) fn primary_finish(&self) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::AfterSettles || !matches!(inner.streams[16], 2 | 3) {
                return Err(SecondaryFault::State);
            }
            inner.emit(4, &[])?;
            inner.phase = Phase::AfterPrimary;
            Ok(())
        })
    }

    pub(crate) fn learning_gate(&self, awake: bool, action_head: bool, count: usize) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::AfterPrimary || count > 8 { return Err(SecondaryFault::Schedule); }
            inner.emit(5, &[awake as u64, action_head as u64, count as u64])?;
            inner.probe_count = count;
            inner.phase = if awake && !action_head { Phase::AwaitLearning } else { Phase::AfterLearning };
            Ok(())
        })
    }

    pub(crate) fn learning_begin(&self, count: usize, owner_bound: bool, lr: f32, modulation: f32) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::AwaitLearning || count != inner.probe_count { return Err(SecondaryFault::State); }
            inner.emit(6, &[count as u64, owner_bound as u64, lr.to_bits() as u64, modulation.to_bits() as u64])?;
            inner.owner_bound = owner_bound;
            inner.phase = Phase::Learning;
            Ok(())
        })
    }

    pub(crate) fn epsilon(&self, eps: f32) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::Learning || inner.probe_count < 2 || inner.epsilon_seen {
                return Err(SecondaryFault::State);
            }
            inner.emit(7, &[eps.to_bits() as u64])?;
            inner.epsilon_seen = true;
            Ok(())
        })
    }

    pub(crate) fn evaluation_begin(&self, role: ProbeRole, count: usize) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            let wanted = match role { ProbeRole::Incumbent => 0, ProbeRole::Candidate => 2 };
            if inner.phase != Phase::Learning || inner.owner_bound || !inner.epsilon_seen
                || count != inner.probe_count || count < 2 || inner.evaluation != wanted {
                return Err(SecondaryFault::Schedule);
            }
            inner.emit(8, &[role.tag(), count as u64])?;
            inner.evaluation += 1;
            Ok(())
        })
    }

    pub(crate) fn probe_begin(&self, role: ProbeRole, index: usize, config: FieldForwardConfig) -> Result<usize, SecondaryFault> {
        self.access(|inner| {
            let slot = inner.probe(role, index)?;
            if inner.streams[slot] != 0 { return Err(SecondaryFault::State); }
            inner.emit(9, &[slot as u64, 0, role.tag(), (index + 1) as u64, PROBE_SEED,
                config.effective_settle_steps as u64, config.effective_input_gain_bits as u64,
                config.effective_microcycles as u64])?;
            inner.streams[slot] = 1;
            Ok(slot)
        })
    }

    pub(crate) fn probe_finish(&self, role: ProbeRole, index: usize) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            let slot = inner.probe(role, index)?;
            if inner.streams[slot] != 1 || !matches!(inner.streams[17 + slot], 2 | 3) {
                return Err(SecondaryFault::State);
            }
            inner.emit(10, &[slot as u64])?;
            inner.streams[slot] = 2;
            Ok(())
        })
    }

    pub(crate) fn evaluation_finish(&self, role: ProbeRole, score: f32) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            let wanted = match role { ProbeRole::Incumbent => 1, ProbeRole::Candidate => 3 };
            if inner.phase != Phase::Learning || inner.evaluation != wanted { return Err(SecondaryFault::State); }
            for index in 0..inner.probe_count {
                if inner.streams[role.offset() + index] != 2 { return Err(SecondaryFault::Consumption); }
            }
            inner.emit(11, &[role.tag(), score.to_bits() as u64])?;
            inner.evaluation += 1;
            Ok(())
        })
    }

    pub(crate) fn learning_finish(&self, applied: bool) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if inner.phase != Phase::Learning || inner.epsilon_seen != (inner.probe_count >= 2) {
                return Err(SecondaryFault::State);
            }
            let evaluated = inner.probe_count >= 2 && !inner.owner_bound;
            let expected = if evaluated { 4 } else { 0 };
            if inner.evaluation != expected || (!evaluated && applied) {
                return Err(SecondaryFault::Consumption);
            }
            inner.emit(12, &[applied as u64])?;
            inner.phase = Phase::AfterLearning;
            Ok(())
        })
    }

    pub(crate) fn shadow_open(&self, parent: Parent, enabled: bool, ticks: usize) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            inner.parent(parent)?;
            let slot = parent.shadow()?;
            if inner.streams[slot] != 0 { return Err(SecondaryFault::State); }
            let (role, index) = match parent { Parent::Primary => (0, 0), Parent::Probe(r, i) => (r.tag(), (i + 1) as u64) };
            inner.emit(13, &[slot as u64, 1, role, index, enabled as u64, ticks as u64])?;
            inner.streams[slot] = 1;
            Ok(())
        })
    }

    pub(crate) fn shadow_schedule(&self, parent: Parent, ticks: usize, interval: usize) -> Result<(), SecondaryFault> {
        self.shadow_event(parent, 14, &[ticks as u64, interval as u64])
    }

    pub(crate) fn shadow_geometry(&self, parent: Parent, dim: usize, explicit: Option<bool>) -> Result<(), SecondaryFault> {
        self.shadow_event(parent, 15, &[dim as u64, match explicit { None => 0, Some(false) => 1, Some(true) => 2 }])
    }

    fn shadow_event(&self, parent: Parent, tag: u8, tail: &[u64]) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            inner.parent(parent)?;
            let slot = parent.shadow()?;
            if inner.streams[slot] != 1 || tail.len() > 11 { return Err(SecondaryFault::State); }
            let mut values = [0; 12]; values[0] = slot as u64;
            values[1..1 + tail.len()].copy_from_slice(tail);
            inner.emit(tag, &values[..1 + tail.len()])
        })
    }

    pub(crate) fn shadow_seed(&self, parent: Parent, seed: u64, steps: usize) -> Result<usize, SecondaryFault> {
        self.access(|inner| {
            inner.parent(parent)?;
            let slot = parent.shadow()?;
            if inner.streams[slot] != 1 { return Err(SecondaryFault::State); }
            inner.emit(16, &[slot as u64, seed, steps as u64])?;
            inner.streams[slot] = 4;
            Ok(slot)
        })
    }

    /// reason: 1 disabled, 2 not due, 3 large field without explicit enable.
    pub(crate) fn shadow_skip(&self, parent: Parent, reason: u64) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            inner.parent(parent)?;
            let slot = parent.shadow()?;
            if inner.streams[slot] != 1 || !(1..=3).contains(&reason) { return Err(SecondaryFault::State); }
            inner.emit(17, &[slot as u64, reason])?;
            inner.streams[slot] = 3;
            Ok(())
        })
    }

    pub(crate) fn shadow_finish(&self, parent: Parent) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            inner.parent(parent)?;
            let slot = parent.shadow()?;
            if inner.streams[slot] != 5 { return Err(SecondaryFault::State); }
            inner.emit(18, &[slot as u64])?;
            inner.streams[slot] = 2;
            Ok(())
        })
    }

    pub(crate) fn finish_cycle(&self, cycle: u64) -> Result<(), SecondaryFault> {
        self.access(|inner| {
            if cycle != self.cycle || inner.phase != Phase::AfterLearning
                || inner.streams.iter().any(|s| !matches!(s, 0 | 2 | 3)) {
                return Err(SecondaryFault::State);
            }
            inner.emit(22, &[cycle])?;
            inner.phase = Phase::Finished;
            Ok(())
        })
    }

    pub(crate) fn validate_finished(&self, cycle: u64, primary_words: usize) -> Result<(), SecondaryFault> {
        let inner = self.lock()?;
        if cycle != self.cycle || inner.phase != Phase::Finished || inner.first_fault.is_some()
            || inner.streams.iter().any(|s| !matches!(s, 0 | 2 | 3)) { return Err(SecondaryFault::State); }
        if inner.events.capacity().checked_mul(std::mem::size_of::<Event>()).ok_or(SecondaryFault::TraceBudget)? > self.budget {
            return Err(SecondaryFault::TraceBudget);
        }
        let mut blocks = 0;
        for (index, event) in inner.events.iter().enumerate() {
            if event.ordinal != index as u64 { return Err(SecondaryFault::Consumption); }
            if event.tag == 3 {
                if event.words[0] != 0 || event.words[1] != primary_words as u64 { return Err(SecondaryFault::Consumption); }
                blocks += 1;
            }
        }
        if blocks != 1 { return Err(SecondaryFault::Consumption); }
        Ok(())
    }
}

mod settle;
mod readback;

#[cfg(test)]
mod tests;
