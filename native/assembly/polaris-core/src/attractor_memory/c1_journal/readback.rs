//! Raw state of this runtime journal, distinct from AttractorMemory values.
use super::{C1AttractorFault, C1AttractorJournal, Phase};
use crate::c1_replay_rng::route_frame::{C1RouteFrameFault, RouteWriter};

fn fault_code(fault: C1AttractorFault) -> u8 {
    match fault {
        C1AttractorFault::Cycle => 0, C1AttractorFault::MemoryGrant => 1,
        C1AttractorFault::WireLimit => 2, C1AttractorFault::Phase => 3,
        C1AttractorFault::AttractorCapacity => 4, C1AttractorFault::AttractorCount => 5,
        C1AttractorFault::NameBytes => 6, C1AttractorFault::EventCount => 7,
        C1AttractorFault::IntegerOverflow => 8, C1AttractorFault::WireBudget => 9,
    }
}

impl C1AttractorJournal {
    pub(crate) fn validate_readback_cycle(&self, expected: usize) -> Result<(), C1AttractorFault> {
        if let Some(fault) = self.first_fault { return Err(fault); }
        if self.cycle != expected || !matches!(expected, 94 | 95) { return Err(C1AttractorFault::Cycle); }
        if self.phase != Phase::Complete { return Err(C1AttractorFault::Phase); }
        if !(super::HEADER_BYTES..=super::WIRE_CAPACITY).contains(&self.wire_limit) {
            return Err(C1AttractorFault::WireLimit);
        }
        if self.used < super::HEADER_BYTES || self.used > self.wire_limit {
            return Err(C1AttractorFault::WireBudget);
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
        let C1AttractorJournal { bytes, wire_limit, used, cycle, events,
            phase_events, phase, first_fault } = self;
        out.bytes(b"C1AMR001")?;
        out.usize(bytes.len())?;
        out.bytes(bytes)?;
        out.usize(*wire_limit)?; out.usize(*used)?; out.usize(*cycle)?;
        out.u32(*events)?; out.u8(*phase_events)?;
        out.u8(match phase {
            Phase::Fresh => 0, Phase::Admitted => 1, Phase::InPresent => 2,
            Phase::PresentDone => 3, Phase::Complete => 4, Phase::Poisoned => 5,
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
