//! Bounded raw writer for retained C1 observations.
//! No RNG, native transition, allocation, normalization or admission authority.
const LIMIT: usize = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1RouteFrameFault {
    IntegerOverflow,
    FrameLimit,
    OutputLength,
}

/// One encoder body is measured first, then writes into an exact caller buffer.
/// All methods operate only on this writer and the supplied output slice.
pub(crate) struct RouteWriter<'out> {
    output: Option<&'out mut [u8]>,
    used: usize,
}

impl<'out> RouteWriter<'out> {
    pub(crate) fn measure() -> Self { Self { output: None, used: 0 } }

    pub(crate) fn output(out: &'out mut [u8], expected: usize) -> Result<Self, C1RouteFrameFault> {
        if expected > LIMIT { return Err(C1RouteFrameFault::FrameLimit); }
        if out.len() != expected { return Err(C1RouteFrameFault::OutputLength); }
        Ok(Self { output: Some(out), used: 0 })
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) -> Result<(), C1RouteFrameFault> {
        let end = self.used.checked_add(bytes.len()).ok_or(C1RouteFrameFault::IntegerOverflow)?;
        if end > LIMIT { return Err(C1RouteFrameFault::FrameLimit); }
        if let Some(out) = self.output.as_deref_mut() {
            let target = out.get_mut(self.used..end).ok_or(C1RouteFrameFault::OutputLength)?;
            target.copy_from_slice(bytes);
        }
        self.used = end;
        Ok(())
    }

    pub(crate) fn u8(&mut self, value: u8) -> Result<(), C1RouteFrameFault> { self.bytes(&[value]) }
    pub(crate) fn u32(&mut self, value: u32) -> Result<(), C1RouteFrameFault> { self.bytes(&value.to_le_bytes()) }
    pub(crate) fn u64(&mut self, value: u64) -> Result<(), C1RouteFrameFault> { self.bytes(&value.to_le_bytes()) }
    pub(crate) fn usize(&mut self, value: usize) -> Result<(), C1RouteFrameFault> {
        self.u64(u64::try_from(value).map_err(|_| C1RouteFrameFault::IntegerOverflow)?)
    }

    pub(crate) fn finish(self) -> Result<usize, C1RouteFrameFault> {
        if let Some(out) = self.output {
            if self.used != out.len() { return Err(C1RouteFrameFault::OutputLength); }
        }
        Ok(self.used)
    }
}

#[cfg(test)]
mod tests;
