//! Time and admission arithmetic only. No value here conveys execution authority.
use serde::{Deserialize, Serialize};

pub const LEGACY_END: u32 = 400;
pub const ROLLING_WINDOW: u32 = 399;

/// Persist the chosen version explicitly when integrating into the native writer.
/// No default enables the continuation profile for an existing owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "profile", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClockPolicy {
    Fixed400 {},
    Rolling399After400 {},
}

impl ClockPolicy {
    /// `before` is the committed physical tick. This is a valuation bound,
    /// never a grant, a lease, or permission to execute the next transition.
    pub fn valuation_end(self, before: u32) -> Result<u32, &'static str> {
        match self {
            Self::Fixed400 {} => Ok(LEGACY_END),
            Self::Rolling399After400 {} if before < LEGACY_END => Ok(LEGACY_END),
            Self::Rolling399After400 {} => before
                .checked_add(1)
                .and_then(|next| next.checked_add(ROLLING_WINDOW))
                .ok_or("valuation horizon overflow"),
        }
    }
}

/// Bounds check only. The native caller must independently authenticate the
/// owner, HEAD, approval, epoch and Lease before entering an invocation.
/// The administrative limit is deliberately absent from ClockPolicy.
pub fn check_run_bounds(
    cycle: u32,
    expected: u32,
    count: u32,
    dead: bool,
    authorized_through: u32,
) -> Result<(), &'static str> {
    if cycle != expected {
        return Err("stale expected cycle");
    }
    if dead {
        return Err("dead history cannot be restarted");
    }
    if !(1..=128).contains(&count) {
        return Err("run count outside1..128");
    }
    if cycle >= authorized_through || count > authorized_through - cycle {
        return Err("run exceeds funded horizon; no epoch entry");
    }
    Ok(())
}
