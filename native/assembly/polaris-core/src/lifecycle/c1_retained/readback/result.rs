//! Actual owned CycleResult, without selecting or repairing its reported values.
use crate::c1_replay_rng::route_frame::{C1RouteFrameFault, RouteWriter};
use crate::lifecycle::CycleResult;

pub(super) fn raw_bytes(source: &CycleResult) -> Result<usize, C1RouteFrameFault> {
    let mut out = RouteWriter::measure();
    append(source, &mut out)?;
    out.finish()
}

/// Only caller-owned bytes escape; the held String and native owner stay put.
pub(super) fn raw<'out>(source: &CycleResult, bytes: &'out mut [u8])
    -> Result<&'out [u8], C1RouteFrameFault>
{
    let expected = raw_bytes(source)?;
    let mut out = RouteWriter::output(bytes, expected)?;
    append(source, &mut out)?;
    out.finish()?;
    Ok(bytes)
}

fn append(source: &CycleResult, out: &mut RouteWriter<'_>) -> Result<(), C1RouteFrameFault> {
    let CycleResult { cycle, score, event_type, atp, dopamine, cortisol,
        prediction_error, myelin_level, is_eureka, anti_loop_reset } = source;
    out.bytes(b"C1CRR001")?;
    out.usize(*cycle)?;
    // Fixed external evaluation does not imply a fixed final native score:
    // native drive_reward_coupling may adjust eval.score before this return.
    out.u32(score.to_bits())?;
    out.usize(event_type.len())?;
    out.usize(event_type.capacity())?;
    out.bytes(event_type.as_bytes())?;
    out.u32(atp.to_bits())?;
    out.u32(dopamine.to_bits())?;
    out.u32(cortisol.to_bits())?;
    out.u32(prediction_error.to_bits())?;
    out.u32(myelin_level.to_bits())?;
    out.u8(u8::from(*is_eureka))?;
    out.u8(u8::from(*anti_loop_reset))?;
    Ok(())
}

#[cfg(test)]
mod tests;
