//! Pass through the real native CPU loop and its caller-owned StdRng.
use super::{C1SecondaryRoute, SecondaryFault};
use crate::nca_reasoning::NCAReasoning;
use rand::{rngs::StdRng, RngCore};

impl C1SecondaryRoute {
    pub(crate) fn validate_nca(&self, nca: &NCAReasoning, max_steps: usize) -> Result<usize, SecondaryFault> {
        if nca.height != self.shape.height || nca.width != self.shape.width
            || nca.n_state_channels != self.shape.state_channels { return Err(SecondaryFault::Geometry); }
        if cfg!(any(feature = "gpu", feature = "cuda-kernels")) { return Err(SecondaryFault::Profile); }
        if nca.frozen_fire_rolls.is_some() { return Err(SecondaryFault::FrozenMask); }
        nca.validate_cpu_layout().map_err(|_| SecondaryFault::Layout)?;
        if !(1..=256).contains(&max_steps) { return Err(SecondaryFault::Schedule); }
        nca.total_steps.checked_add(max_steps as u64).ok_or(SecondaryFault::CounterOverflow)?;
        nca.total_convergences.checked_add(1).ok_or(SecondaryFault::CounterOverflow)?;
        self.shape.height.checked_mul(self.shape.width).ok_or(SecondaryFault::Geometry)
    }

    pub(crate) fn settle(&self, slot: usize, nca: &mut NCAReasoning, rng: &mut StdRng,
        micro: usize, segment: usize, max_steps: usize) -> Result<(), SecondaryFault>
    {
        let cells = self.validate_nca(nca, max_steps).map_err(|e| self.reject(e))?;
        let max_draws = cells.checked_mul(max_steps).ok_or_else(|| self.reject(SecondaryFault::TraceBudget))?;
        self.access(|inner| {
            let expected = if slot < 16 { 1 } else { 4 };
            if slot >= inner.streams.len() || inner.streams[slot] != expected { return Err(SecondaryFault::State); }
            inner.emit(19, &[slot as u64, micro as u64, segment as u64, max_steps as u64, cells as u64])
        })?;
        let before_steps = nca.total_steps;
        let mut observed = ObservedRng { route: self, slot, native: rng, micro, segment, cells, max_draws, used: 0 };
        // No observed-step or explicit-roll substitute: this is the original loop.
        let steps = nca.run_until_convergence(&mut observed, max_steps);
        let used = observed.used;
        drop(observed);
        self.access(|inner| {
            if steps == 0 || steps > max_steps || used != steps * cells || nca.total_steps != before_steps + steps as u64 {
                return Err(SecondaryFault::Consumption);
            }
            inner.emit(21, &[slot as u64, micro as u64, segment as u64, steps as u64, used as u64])?;
            if slot >= 16 { inner.streams[slot] = 5; }
            Ok(())
        })
    }
}

struct ObservedRng<'a> {
    route: &'a C1SecondaryRoute,
    slot: usize,
    native: &'a mut StdRng,
    micro: usize,
    segment: usize,
    cells: usize,
    max_draws: usize,
    used: usize,
}

impl ObservedRng<'_> {
    fn unsupported(&self) -> ! {
        std::panic::panic_any(self.route.reject(SecondaryFault::UnsupportedMethod))
    }
}

impl RngCore for ObservedRng<'_> {
    fn next_u32(&mut self) -> u32 {
        let route = self.route;
        let result = route.access(|inner| {
            let expected = if self.slot < 16 { 1 } else { 4 };
            if self.used >= self.max_draws || inner.streams[self.slot] != expected { return Err(SecondaryFault::Consumption); }
            // Capacity is checked before the native draw; emit below cannot grow.
            if inner.events.len() == inner.events.capacity() { return Err(SecondaryFault::TraceBudget); }
            let word = self.native.next_u32();
            let bits = ((word >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32)).to_bits();
            inner.emit(20, &[self.slot as u64, self.micro as u64, self.segment as u64,
                (self.used / self.cells) as u64, (self.used % self.cells) as u64, word as u64, bits as u64])?;
            self.used += 1;
            Ok(word)
        });
        result.unwrap_or_else(|fault| std::panic::panic_any(fault))
    }
    fn next_u64(&mut self) -> u64 { self.unsupported() }
    fn fill_bytes(&mut self, _dest: &mut [u8]) { self.unsupported() }
    fn try_fill_bytes(&mut self, _dest: &mut [u8]) -> Result<(), rand::Error> { self.unsupported() }
}

#[cfg(test)]
mod tests;
