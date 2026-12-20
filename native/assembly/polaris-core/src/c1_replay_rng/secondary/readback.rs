//! Observe the held journal, including poison, without recovery or recomputation.
use super::{C1SecondaryRoute, Inner};
use crate::c1_replay_rng::route_frame::{C1RouteFrameFault, RouteWriter};

impl C1SecondaryRoute {
    pub(crate) fn append_readback(&self, out: &mut RouteWriter<'_>) -> Result<(), C1RouteFrameFault> {
        match self.inner.lock() {
            Ok(inner) => self.append_locked(&inner, false, out),
            // Reading poison does not clear it or permit execution to resume.
            Err(poison) => self.append_locked(&poison.into_inner(), true, out),
        }
    }

    fn append_locked(&self, inner: &Inner, mutex_poisoned: bool, out: &mut RouteWriter<'_>) -> Result<(), C1RouteFrameFault> {
        let Self { cycle, shape, budget, inner: _ } = self;
        let Inner { phase, first_fault, streams, probe_count, owner_bound, epsilon_seen, evaluation, events } = inner;
        out.bytes(b"C1SCR001")?;
        out.u64(*cycle)?;
        out.usize(shape.height)?; out.usize(shape.width)?; out.usize(shape.state_channels)?;
        out.usize(*budget)?; out.u8(mutex_poisoned as u8)?; out.u8(*phase as u8)?;
        match first_fault { None => out.u8(0)?, Some(fault) => out.u8(*fault as u8)? }
        out.bytes(streams)?;
        out.usize(*probe_count)?; out.u8(*owner_bound as u8)?;
        out.u8(*epsilon_seen as u8)?; out.u8(*evaluation)?;
        out.usize(events.len())?; out.usize(events.capacity())?;
        for event in events {
            out.u64(event.ordinal)?; out.u8(event.tag)?;
            for value in event.words { out.u64(value)?; }
        }
        Ok(())
    }
}
