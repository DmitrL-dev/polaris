//! Saved active-map controls, not live map bytes or restore authority.
use super::*;
use crate::deep_thinking::c1_checkpoint::control_frame::{self as shared, Sink, Count, Slice};
use crate::deep_thinking::c1_checkpoint::{C1DeepControlError, C1DeepControlSizes, C1DeepControlFrame};
type ControlResult<T> = std::result::Result<T, C1DeepControlError>;
impl C1ActiveCheckpoint {
    fn control_preflight(&self, manager: &DeepThinkingManager, cycle: usize) -> Result<()> {
        if !(93..=95).contains(&cycle) { return Err(C1ActiveFault::Cycle); }
        if !std::ptr::eq(self.owner, manager) { return Err(C1ActiveFault::Owner); }
        if manager.c1_active_origin != C1ActiveOrigin::NativeBounded { return Err(C1ActiveFault::Origin); }
        if manager.max_history != self.max_history { return Err(C1ActiveFault::Configuration); }
        let (retained, _) = bounds(&self.map)?;
        if retained != self.retained_heap_bound { return Err(C1ActiveFault::LogicalMismatch); }
        if retained > MAX_LOCAL_GRANT { return Err(C1ActiveFault::Grant); }
        if cycle == 93 && (!same_map(&self.map, &manager.active_windows)
            || self.opened != manager.total_windows_opened || self.resolved != manager.total_windows_resolved)
        { return Err(C1ActiveFault::LogicalMismatch); }
        Ok(())
    }
    pub(crate) fn current_control_sizes(&self, manager: &DeepThinkingManager, actual_cycle: usize) -> ControlResult<C1DeepControlSizes> {
        self.control_preflight(manager, actual_cycle).map_err(C1DeepControlError::Active)?;
        let mut out = Count::new(); emit(&mut out, self, actual_cycle)?; Ok(out.sizes())
    }
    pub(crate) fn current_control_frame<'out>(&self, manager: &DeepThinkingManager, actual_cycle: usize,
        bytes: &'out mut [u8], identities: &'out mut [usize]) -> ControlResult<C1DeepControlFrame<'out>>
    {
        let sizes = self.current_control_sizes(manager, actual_cycle)?;
        let mut out = Slice::new(bytes, identities, sizes)?;
        emit(&mut out, self, actual_cycle)?; Ok(out.finish()?)
    }
}
fn emit<S: Sink>(out: &mut S, value: &C1ActiveCheckpoint, cycle: usize) -> ControlResult<()> {
    let C1ActiveCheckpoint { owner, map, max_history, opened, resolved, retained_heap_bound } = value;
    out.append(b"C1ACT001")?; out.append(&7u64.to_le_bytes())?; shared::word(out, cycle)?;
    shared::word(out, *max_history)?; out.append(&opened.to_le_bytes())?; out.append(&resolved.to_le_bytes())?;
    shared::word(out, *retained_heap_bound)?; shared::word(out, shared::map_size(map)?)?;
    out.identity(*owner as usize)?; Ok(shared::map(out, map)?)
}
