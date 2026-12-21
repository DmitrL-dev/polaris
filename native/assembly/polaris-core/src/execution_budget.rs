//! Price-only candidate: explicit valuation time, never execution authority.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quote {
    pub harvest_tick: u64,
    pub elapsed_ticks: u64,
    pub repairs: u64,
    pub move_cost_half: u64,
    pub repair_cost_half: u64,
    pub total_cost_half_before_income: u64,
    pub minimum_atp_half: u64,
    pub uses_after: u64,
    pub within_horizon: bool,
    pub funded: bool,
}

/// Byte-compatible legacy entry point; historical callers retain horizon400.
#[cfg(test)]
pub fn route_quote(
    t: u32, atp_half: u32, uses: u32, distance: u32, ready: u32,
) -> Result<Quote, &'static str> {
    route_quote_until(400, t, atp_half, uses, distance, ready)
}

/// A public estimate only. `funded` refers to this quote's ATP arithmetic,
/// not to an authenticated operator grant or an Endpoint capability.
pub fn route_quote_until(
    valuation_end: u32, t: u32, atp_half: u32, uses: u32, distance: u32, ready: u32,
) -> Result<Quote, &'static str> {
    if t > valuation_end || atp_half > 400 || uses > 4 || distance >= 32 {
        return Err("unsupported profile state");
    }
    let (t, u, d) = (u64::from(t), u64::from(uses), u64::from(distance));
    let repairs = (u + d) / 4;
    let harvest_tick = (t + d + repairs + 1).max(u64::from(ready));
    let elapsed_ticks = harvest_tick - t;
    let total_cost_half_before_income = 2 * elapsed_ticks + d + 4 * repairs;
    let minimum_atp_half = total_cost_half_before_income + 1;
    Ok(Quote {
        harvest_tick, elapsed_ticks, repairs, move_cost_half: d,
        repair_cost_half: 4 * repairs, total_cost_half_before_income,
        minimum_atp_half, uses_after: u + d + 1 - 4 * repairs,
        within_horizon: harvest_tick <= u64::from(valuation_end),
        funded: harvest_tick <= u64::from(valuation_end) && u64::from(atp_half) >= minimum_atp_half,
    })
}
