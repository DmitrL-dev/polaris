//! Source-only C1 DeepThinking journal proposal. No branch authority or I/O.
//! Prepared for `deep_thinking::c1_journal` behind `c1-replay-v1`.

use super::{DeepThinkingManager, ThinkingTrigger, ThinkingWindow};
use super::c1_history::route::C1HistoryRoute;

const WIRE_CAPACITY: usize = 16_384;
const HEADER_BYTES: usize = 24;
const RECORD_OVERHEAD: usize = 26;
const MAX_TOPIC_BYTES: usize = 1_024;
const MAX_ACTIVE: usize = 10;
const MAX_OPENED: u8 = 1;
const MAX_CLOSED: u8 = 10;
const MAX_MEMORY_GRANT: usize = 500_000_000;
const MAGIC: &[u8; 8] = b"C1DTJ001";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1DeepThinkingFault {
    Cycle,
    MemoryGrant,
    WireLimit,
    Phase,
    ActiveWindows,
    TopicBytes,
    OpenCount,
    ClosedCount,
    Reason,
    IntegerOverflow,
    WireBudget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Fresh,
    Admitted,
    InTransition,
    TransitionDone,
    Complete,
    Poisoned,
}

/// Inline, one-cycle observer ledger. Neither Clone nor serde is implemented.
/// The future controller owns its branch identity and cumulative memory ledger.
pub(crate) struct C1DeepThinkingJournal {
    bytes: [u8; WIRE_CAPACITY],
    wire_limit: usize,
    used: usize,
    cycle: usize,
    events: u32,
    opened: u8,
    closed: u8,
    phase: Phase,
    first_fault: Option<C1DeepThinkingFault>,
}

impl C1DeepThinkingJournal {
    /// `memory_grant_bytes` charges the entire inline value, not heap bytes.
    pub(crate) fn new(
        cycle: usize,
        memory_grant_bytes: usize,
        wire_limit_bytes: usize,
    ) -> Result<Self, C1DeepThinkingFault> {
        if cycle != 94 && cycle != 95 {
            return Err(C1DeepThinkingFault::Cycle);
        }
        if memory_grant_bytes < std::mem::size_of::<Self>()
            || memory_grant_bytes > MAX_MEMORY_GRANT
        {
            return Err(C1DeepThinkingFault::MemoryGrant);
        }
        if !(HEADER_BYTES..=WIRE_CAPACITY).contains(&wire_limit_bytes) {
            return Err(C1DeepThinkingFault::WireLimit);
        }
        Ok(Self {
            bytes: [0; WIRE_CAPACITY],
            wire_limit: wire_limit_bytes,
            used: 0,
            cycle,
            events: 0,
            opened: 0,
            closed: 0,
            phase: Phase::Fresh,
            first_fault: None,
        })
    }

    /// Pure source-state check for lifecycle preflight, before cycle counters move.
    pub(crate) fn validate_manager(
        manager: &DeepThinkingManager,
    ) -> Result<(), C1DeepThinkingFault> {
        if manager.active_windows.len() > MAX_ACTIVE {
            return Err(C1DeepThinkingFault::ActiveWindows);
        }
        for (key, window) in &manager.active_windows {
            if key.len() > MAX_TOPIC_BYTES || window.topic.len() > MAX_TOPIC_BYTES {
                return Err(C1DeepThinkingFault::TopicBytes);
            }
        }
        Ok(())
    }

    fn fail<T>(&mut self, fault: C1DeepThinkingFault) -> Result<T, C1DeepThinkingFault> {
        let first = *self.first_fault.get_or_insert(fault);
        self.phase = Phase::Poisoned;
        Err(first)
    }

    fn check(&mut self, phase: Phase, actual_cycle: usize) -> Result<(), C1DeepThinkingFault> {
        if let Some(fault) = self.first_fault {
            return Err(fault);
        }
        if self.phase != phase {
            return self.fail(C1DeepThinkingFault::Phase);
        }
        if self.cycle != actual_cycle {
            return self.fail(C1DeepThinkingFault::Cycle);
        }
        Ok(())
    }

    fn check_topic(&mut self, topic: &str) -> Result<(), C1DeepThinkingFault> {
        if topic.len() > MAX_TOPIC_BYTES {
            return self.fail(C1DeepThinkingFault::TopicBytes);
        }
        Ok(())
    }

    /// Bind the controller's fixed Unix seconds; no wall-clock read occurs here.
    pub(crate) fn admit_cycle(
        &mut self,
        actual_cycle: usize,
        unix_seconds: u64,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::Fresh, actual_cycle)?;
        self.bytes[..8].copy_from_slice(MAGIC);
        self.bytes[8..16].copy_from_slice(&(actual_cycle as u64).to_le_bytes());
        self.bytes[16..24].copy_from_slice(&unix_seconds.to_le_bytes());
        self.used = HEADER_BYTES;
        self.phase = Phase::Admitted;
        Ok(())
    }

    /// Revalidate before the first DeepThinking mutation in this macro-cycle.
    pub(crate) fn begin_transition(
        &mut self,
        actual_cycle: usize,
        manager: &DeepThinkingManager,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::Admitted, actual_cycle)?;
        if let Err(fault) = Self::validate_manager(manager) {
            return self.fail(fault);
        }
        self.phase = Phase::InTransition;
        Ok(())
    }

    pub(crate) fn finish_transition(
        &mut self,
        actual_cycle: usize,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::InTransition, actual_cycle)?;
        self.phase = Phase::TransitionDone;
        Ok(())
    }

    pub(crate) fn finish_cycle(
        &mut self,
        actual_cycle: usize,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::TransitionDone, actual_cycle)?;
        self.phase = Phase::Complete;
        Ok(())
    }

    /// Controller readback after completion. Current production lifecycle does
    /// not call this method; crate visibility is not an access-control boundary.
    pub(crate) fn encoded(&mut self) -> Result<&[u8], C1DeepThinkingFault> {
        self.check(Phase::Complete, self.cycle)?;
        Ok(&self.bytes[..self.used])
    }

    pub(crate) fn event_count(&mut self) -> Result<u32, C1DeepThinkingFault> {
        self.check(Phase::Complete, self.cycle)?;
        Ok(self.events)
    }

    fn record(
        &mut self,
        actual_cycle: usize,
        kind: u8,
        topic: &str,
        first: usize,
        second: usize,
        code: u8,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::InTransition, actual_cycle)?;
        self.check_topic(topic)?;
        let topic_bytes = topic.as_bytes();
        let first = match u64::try_from(first) {
            Ok(value) => value,
            Err(_) => return self.fail(C1DeepThinkingFault::IntegerOverflow),
        };
        let second = match u64::try_from(second) {
            Ok(value) => value,
            Err(_) => return self.fail(C1DeepThinkingFault::IntegerOverflow),
        };
        let topic_len = match u32::try_from(topic_bytes.len()) {
            Ok(value) => value,
            Err(_) => return self.fail(C1DeepThinkingFault::IntegerOverflow),
        };
        let next_events = match self.events.checked_add(1) {
            Some(value) => value,
            None => return self.fail(C1DeepThinkingFault::IntegerOverflow),
        };
        let end = match self.used.checked_add(RECORD_OVERHEAD)
            .and_then(|value| value.checked_add(topic_bytes.len()))
        {
            Some(value) if value <= self.wire_limit => value,
            _ => return self.fail(C1DeepThinkingFault::WireBudget),
        };
        let record = &mut self.bytes[self.used..end];
        record[..4].copy_from_slice(&self.events.to_le_bytes());
        record[4] = kind;
        record[5..9].copy_from_slice(&topic_len.to_le_bytes());
        record[9..9 + topic_bytes.len()].copy_from_slice(topic_bytes);
        let tail = 9 + topic_bytes.len();
        record[tail..tail + 8].copy_from_slice(&first.to_le_bytes());
        record[tail + 8..tail + 16].copy_from_slice(&second.to_le_bytes());
        record[tail + 16] = code;
        self.used = end;
        self.events = next_events;
        Ok(())
    }

    pub(super) fn record_opened(
        &mut self,
        cycle: usize,
        topic: &str,
        planned_cycles: usize,
        minimum_signals: usize,
        trigger: ThinkingTrigger,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::InTransition, cycle)?;
        if self.opened >= MAX_OPENED {
            return self.fail(C1DeepThinkingFault::OpenCount);
        }
        let code = match trigger {
            ThinkingTrigger::NoveltyChallenge => 0,
            ThinkingTrigger::LawConflict => 1,
            ThinkingTrigger::AmbiguousOrder => 2,
            ThinkingTrigger::AestheticPuzzle => 3,
            ThinkingTrigger::SelfModProposal => 4,
        };
        self.record(cycle, 1, topic, planned_cycles, minimum_signals, code)?;
        self.opened += 1;
        Ok(())
    }

    pub(super) fn record_closed(
        &mut self,
        cycle: usize,
        topic: &str,
        actual_cycles: usize,
        signal_count: usize,
        reason: &str,
    ) -> Result<(), C1DeepThinkingFault> {
        self.check(Phase::InTransition, cycle)?;
        if self.closed >= MAX_CLOSED {
            return self.fail(C1DeepThinkingFault::ClosedCount);
        }
        let code = match reason {
            "deadline" => 0,
            "signals" => 1,
            _ => return self.fail(C1DeepThinkingFault::Reason),
        };
        self.record(cycle, 2, topic, actual_cycles, signal_count, code)?;
        self.closed += 1;
        Ok(())
    }
}

impl DeepThinkingManager {
    /// Exact default-profile transition, with C1 journal admission before mutation.
    /// A panic aborts the entire attempt; partial manager state is never retried.
    pub(crate) fn c1_cycle(
        &mut self,
        cycle: usize,
        pe: f32,
        topic: &str,
        journal: &mut C1DeepThinkingJournal,
        history: &mut C1HistoryRoute,
    ) -> Vec<ThinkingWindow> {
        let mut guard = history.begin_transition(self, cycle)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        journal.begin_transition(cycle, self)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        journal.check_topic(topic)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        let closed = {
            let mut observer = super::DeepThinkingObserver::C1 { journal: &mut *journal, history: guard.history() };
            if pe.is_finite() && pe > 0.1 {
                self.open_window_with_observer(
                    topic.to_owned(), 16, 2, ThinkingTrigger::NoveltyChallenge, cycle,
                    &mut observer,
                );
            }
            if self.is_thinking_on(topic) {
                self.add_signal(topic, format!("pe={:.3}", pe));
            }
            self.tick_with_observer(cycle, &mut observer)
        };
        journal.finish_transition(cycle)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        guard.finish(self, closed.len())
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        closed
    }
}

#[cfg(test)]
mod tests;

mod readback;
