//! Raw state of this runtime journal, distinct from the DeepThinking manager.
use super::{C1DeepThinkingFault, C1DeepThinkingJournal, Phase};
use crate::c1_replay_rng::route_frame::{C1RouteFrameFault, RouteWriter};

fn fault_code(fault: C1DeepThinkingFault) -> u8 {
    match fault {
        C1DeepThinkingFault::Cycle => 0, C1DeepThinkingFault::MemoryGrant => 1,
        C1DeepThinkingFault::WireLimit => 2, C1DeepThinkingFault::Phase => 3,
        C1DeepThinkingFault::ActiveWindows => 4, C1DeepThinkingFault::TopicBytes => 5,
        C1DeepThinkingFault::OpenCount => 6, C1DeepThinkingFault::ClosedCount => 7,
        C1DeepThinkingFault::Reason => 8, C1DeepThinkingFault::IntegerOverflow => 9,
        C1DeepThinkingFault::WireBudget => 10,
    }
}

impl C1DeepThinkingJournal {
    /// Pure validation. No call to mutable check()/fail()/encoded().
    pub(crate) fn validate_readback_cycle(&self, expected: usize) -> Result<(), C1DeepThinkingFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.cycle != expected || !matches!(expected, 94 | 95) {
            return Err(C1DeepThinkingFault::Cycle);
        }
        if self.phase != Phase::Complete { return Err(C1DeepThinkingFault::Phase); }
        if !(super::HEADER_BYTES..=super::WIRE_CAPACITY).contains(&self.wire_limit) {
            return Err(C1DeepThinkingFault::WireLimit);
        }
        if self.used < super::HEADER_BYTES || self.used > self.wire_limit {
            return Err(C1DeepThinkingFault::WireBudget);
        }
        Ok(())
    }

    pub(crate) fn raw_readback_bytes(&self) -> Result<usize, C1RouteFrameFault> {
        let mut out = RouteWriter::measure();
        self.append_raw_readback(&mut out)?;
        out.finish()
    }

    pub(crate) fn raw_readback<'out>(&self, bytes: &'out mut [u8]) -> Result<&'out [u8], C1RouteFrameFault> {
        let expected = self.raw_readback_bytes()?;
        let mut out = RouteWriter::output(bytes, expected)?;
        self.append_raw_readback(&mut out)?;
        out.finish()?;
        Ok(bytes)
    }

    fn append_raw_readback(&self, out: &mut RouteWriter<'_>) -> Result<(), C1RouteFrameFault> {
        let C1DeepThinkingJournal { bytes, wire_limit, used, cycle, events,
            opened, closed, phase, first_fault } = self;
        out.bytes(b"C1DTR001")?;
        out.usize(bytes.len())?;
        out.bytes(bytes)?; // Entire declared inline array, including the unused suffix.
        out.usize(*wire_limit)?; out.usize(*used)?; out.usize(*cycle)?;
        out.u32(*events)?; out.u8(*opened)?; out.u8(*closed)?;
        out.u8(match phase {
            Phase::Fresh => 0, Phase::Admitted => 1, Phase::InTransition => 2,
            Phase::TransitionDone => 3, Phase::Complete => 4, Phase::Poisoned => 5,
        })?;
        match first_fault {
            None => out.u8(0)?,
            Some(fault) => { out.u8(1)?; out.u8(fault_code(*fault))?; }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
