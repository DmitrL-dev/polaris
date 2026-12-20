//! Read-only declared route/undo controls. No restore or scheduling authority.
use super::*;
use crate::deep_thinking::c1_checkpoint::control_frame::{self as shared, Sink, Count, Slice};
use crate::deep_thinking::c1_checkpoint::{C1DeepControlError, C1DeepControlSizes, C1DeepControlFrame};
type Result<T> = std::result::Result<T, C1DeepControlError>;

impl C1HistoryRoute {
    fn control_preflight(&self, manager: &DeepThinkingManager, actual_cycle: usize, expected_ordinal: usize) -> Result<()> {
        self.inspect_current(manager, actual_cycle, expected_ordinal).map_err(C1DeepControlError::History)?;
        shared::check_image(&self.baseline)?;
        if actual_cycle == 93 { self.baseline.matches_declared_values(manager)?; }
        Ok(())
    }
    pub(crate) fn current_control_sizes(&self, manager: &DeepThinkingManager, actual_cycle: usize,
        expected_ordinal: usize) -> Result<C1DeepControlSizes>
    {
        self.control_preflight(manager, actual_cycle, expected_ordinal)?;
        let mut out = Count::new(); emit(&mut out, self, actual_cycle)?; Ok(out.sizes())
    }
    pub(crate) fn current_control_frame<'out>(&self, manager: &DeepThinkingManager, actual_cycle: usize,
        expected_ordinal: usize, bytes: &'out mut [u8], identities: &'out mut [usize]) -> Result<C1DeepControlFrame<'out>>
    {
        let sizes = self.current_control_sizes(manager, actual_cycle, expected_ordinal)?;
        let mut out = Slice::new(bytes, identities, sizes)?;
        emit(&mut out, self, actual_cycle)?; Ok(out.finish()?)
    }
}
fn emit<S: Sink>(out: &mut S, value: &C1HistoryRoute, cycle: usize) -> Result<()> {
    let C1HistoryRoute { undo, baseline, branch_ordinal, phase, active_cycle, completed_cycle, first_fault } = value;
    if let Some(fault) = first_fault { return Err(C1DeepControlError::History(*fault)); }
    out.append(b"C1HRC001")?; out.append(&7u64.to_le_bytes())?;
    shared::word(out, cycle)?; shared::word(out, *branch_ordinal)?;
    out.append(&[match phase { RoutePhase::Ready => 1, RoutePhase::Admitted => 2,
        RoutePhase::InTransition => 3, RoutePhase::TransitionDone => 4, RoutePhase::Complete => 5,
        RoutePhase::Prepared => 6, RoutePhase::Restored => 7, RoutePhase::Poisoned => 8 }])?;
    shared::word(out, *active_cycle)?; shared::word(out, *completed_cycle)?; out.append(&[0])?;
    let C1HistoryUndo { owner, slot, allocation, capacity, max_history, initial_len, expected_len,
        records, used, closed, last_cycle, retained_bytes, retained_grant, phase, first_fault } = undo;
    if let Some(fault) = first_fault { return Err(C1DeepControlError::History(C1HistoryRouteFault::History(*fault))); }
    out.identity(*owner as usize)?; out.identity(*slot as usize)?; out.identity(*allocation as usize)?;
    out.identity(baseline.canonical_bytes().as_ptr() as usize)?;
    for word in [*capacity, *max_history, *initial_len, *expected_len, *used, *last_cycle, *retained_bytes, *retained_grant] {
        shared::word(out, word)?;
    }
    out.append(closed)?;
    out.append(&[match phase { super::super::Phase::Recording => 1, super::super::Phase::Sealed => 2,
        super::super::Phase::Prepared => 3, super::super::Phase::Restored => 4, super::super::Phase::Poisoned => 5 }, 0])?;
    // Every physical slot is emitted, including the absent tail.
    for record in records {
        match record {
            None => out.append(&[0])?,
            Some(super::super::UndoEntry { before_len, evicted, retained_bytes }) => {
                out.append(&[1])?; shared::word(out, *before_len)?; shared::word(out, *retained_bytes)?;
                match evicted {
                    None => out.append(&[0])?,
                    Some(window) => { out.append(&[1])?; shared::word(out, shared::window_size(window)?)?; shared::window(out, window)?; },
                }
            },
        }
    }
    shared::image(out, baseline)?;
    Ok(())
}
