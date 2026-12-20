//! Fixed raw SelfHonesty tail. No construction, clone, reset or owner replacement.
use super::{C1RootValueFault, FixedValue};
use crate::self_honesty::SelfHonesty;

pub(super) const FIELD_COUNT: u64 = 5;
pub(super) const IMAGE_BYTES: usize = 33;

#[derive(Clone, Copy)]
pub(super) struct HonestyValues {
    total_dissonance_events: u64,
    last_dissonance_cycle: Option<usize>,
    honesty_ema: u32,
    total_observations: u64,
    alpha: u32,
}

pub(super) struct HonestyTargets<'a> {
    total_dissonance_events: &'a mut u64,
    last_dissonance_cycle: &'a mut Option<usize>,
    honesty_ema: &'a mut f32,
    total_observations: &'a mut u64,
    alpha: &'a mut f32,
}

impl HonestyValues {
    pub(super) fn capture(live: &SelfHonesty) -> Self {
        let SelfHonesty { total_dissonance_events, last_dissonance_cycle,
            honesty_ema, total_observations, alpha } = live;
        Self {
            total_dissonance_events: *total_dissonance_events,
            last_dissonance_cycle: *last_dissonance_cycle,
            honesty_ema: honesty_ema.to_bits(),
            total_observations: *total_observations,
            alpha: alpha.to_bits(),
        }
    }

    pub(super) fn append(self, out: &mut [u8], cursor: &mut usize)
        -> Result<(), C1RootValueFault>
    {
        <u64 as FixedValue>::append(self.total_dissonance_events, out, cursor)?;
        <Option<usize> as FixedValue>::append(self.last_dissonance_cycle, out, cursor)?;
        <f32 as FixedValue>::append(self.honesty_ema, out, cursor)?;
        <u64 as FixedValue>::append(self.total_observations, out, cursor)?;
        <f32 as FixedValue>::append(self.alpha, out, cursor)
    }
}

impl<'a> HonestyTargets<'a> {
    pub(super) fn bind(live: &'a mut SelfHonesty) -> Self {
        let SelfHonesty { total_dissonance_events, last_dissonance_cycle,
            honesty_ema, total_observations, alpha } = live;
        Self { total_dissonance_events, last_dissonance_cycle,
            honesty_ema, total_observations, alpha }
    }

    pub(super) fn commit(self, saved: HonestyValues) {
        let HonestyValues { total_dissonance_events, last_dissonance_cycle,
            honesty_ema, total_observations, alpha } = saved;
        *self.total_dissonance_events = total_dissonance_events;
        *self.last_dissonance_cycle = last_dissonance_cycle;
        *self.honesty_ema = f32::from_bits(honesty_ema);
        *self.total_observations = total_observations;
        *self.alpha = f32::from_bits(alpha);
    }
}
