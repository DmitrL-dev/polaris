//! Raw declared primary-route state, including phase/counters and ordered trace.
//! No draw recomputation, cursor reset, native getter or successful release.
use super::{C1PrimaryForward, FireRecord, Phase};
use crate::c1_replay_rng::{FireAddress, route_frame::{C1RouteFrameFault, RouteWriter}};
use crate::field_cognition::{FieldForwardConfig, FieldPerceptShape};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1PrimaryReadbackFault {
    Cycle,
    Phase,
    Config,
    Consumption,
    TraceBudget,
    Secondary,
}

impl C1PrimaryForward {
    /// Immutable post-cycle predicate; unlike check_cycle_finished it does not
    /// rewrite phase on failure. The common pending gate records that failure.
    pub(crate) fn validate_readback_cycle(&self, expected: u64) -> Result<(), C1PrimaryReadbackFault> {
        if self.cycle != expected || !(94..=95).contains(&expected) {
            return Err(C1PrimaryReadbackFault::Cycle);
        }
        if self.phase != Phase::Finished { return Err(C1PrimaryReadbackFault::Phase); }
        if self.config.is_none() { return Err(C1PrimaryReadbackFault::Config); }
        if self.calls == 0 || self.next_call != self.calls {
            return Err(C1PrimaryReadbackFault::Consumption);
        }
        let bytes = self.records.capacity().checked_mul(std::mem::size_of::<FireRecord>())
            .ok_or(C1PrimaryReadbackFault::TraceBudget)?;
        if bytes > self.trace_budget_bytes || self.trace_budget_bytes > 500_000_000 {
            return Err(C1PrimaryReadbackFault::TraceBudget);
        }
        Ok(())
    }

    pub(crate) fn raw_readback_bytes(&self) -> Result<usize, C1RouteFrameFault> {
        let mut out = RouteWriter::measure();
        self.append_raw_readback(&mut out)?;
        out.finish()
    }

    pub(crate) fn validate_registered_readback_cycle(&self, expected: u64) -> Result<(), C1PrimaryReadbackFault> {
        self.validate_readback_cycle(expected)?;
        let route = self.secondary.as_ref().ok_or(C1PrimaryReadbackFault::Secondary)?;
        if self.trace_budget_bytes.checked_add(route.budget()).ok_or(C1PrimaryReadbackFault::TraceBudget)? > 500_000_000 {
            return Err(C1PrimaryReadbackFault::TraceBudget);
        }
        route.validate_finished(expected, self.records.len()).map_err(|_| C1PrimaryReadbackFault::Secondary)
    }

    /// Returns only caller-owned bytes; all phases are represented without repair.
    pub(crate) fn raw_readback<'out>(&self, bytes: &'out mut [u8]) -> Result<&'out [u8], C1RouteFrameFault> {
        let expected = self.raw_readback_bytes()?;
        let mut out = RouteWriter::output(bytes, expected)?;
        self.append_raw_readback(&mut out)?;
        out.finish()?;
        Ok(bytes)
    }

    fn append_raw_readback(&self, out: &mut RouteWriter<'_>) -> Result<(), C1RouteFrameFault> {
        let C1PrimaryForward { cycle, frozen_shape, trace_budget_bytes, phase, config,
            segments, per_segment, calls, next_call, records, secondary } = self;
        let FieldPerceptShape { height, width, state_channels } = frozen_shape;
        out.bytes(b"C1PRR002")?;
        out.u64(*cycle)?;
        out.usize(*height)?; out.usize(*width)?; out.usize(*state_channels)?;
        out.usize(*trace_budget_bytes)?;
        out.u8(match phase {
            Phase::Fresh => 0, Phase::CycleAdmitted => 1, Phase::Armed => 2,
            Phase::Running => 3, Phase::Poisoned => 4, Phase::Finished => 5,
        })?;
        match config {
            None => out.u8(0)?,
            Some(FieldForwardConfig { effective_settle_steps, effective_input_gain_bits, effective_microcycles }) => {
                out.u8(1)?;
                out.usize(*effective_settle_steps)?;
                out.u32(*effective_input_gain_bits)?;
                out.usize(*effective_microcycles)?;
            }
        }
        out.usize(*segments)?; out.usize(*per_segment)?; out.usize(*calls)?; out.usize(*next_call)?;
        out.usize(records.len())?; out.usize(records.capacity())?;
        // Original order; no sort, draw(), hash, filter or canonical repair.
        // Spare Vec capacity and allocator metadata stay with the held owner.
        for FireRecord { address, word, float_bits } in records {
            let FireAddress { cycle, micro, segment, settle, cell } = address;
            out.u64(*cycle)?; out.u32(*micro)?; out.u32(*segment)?;
            out.u32(*settle)?; out.u64(*cell)?;
            out.u32(*word)?; out.u32(*float_bits)?;
        }
        match secondary {
            None => out.u8(0)?,
            Some(route) => { out.u8(1)?; route.append_readback(out)?; }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
