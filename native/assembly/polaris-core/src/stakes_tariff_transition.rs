//! One prospective tariff boundary. Inert data, never owner or execution authority.
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Change {
    pub version: u8,
    pub activated_after: usize,
    pub old_tariff: u32,
    pub new_tariff: u32,
    pub prefix_passes: u64,
    pub previous_body: [u8; 32],
    pub previous_history: [u8; 32],
}
impl Change {
    pub fn new(cycle: usize, passes: u64, body: [u8; 32], history: [u8; 32]) -> Result<Self, String> {
        let out = Self { version: 1, activated_after: cycle, old_tariff: 0, new_tariff: 1,
            prefix_passes: passes, previous_body: body, previous_history: history };
        out.validate(cycle, 0, 1)?;
        Ok(out)
    }
    pub fn validate(&self, cycle: usize, birth_tariff: u32, active_tariff: u32) -> Result<(), String> {
        if self.version != 1 || self.old_tariff != 0 || self.new_tariff != 1
            || birth_tariff != self.old_tariff || active_tariff != self.new_tariff
            || self.activated_after == 0 || self.activated_after > cycle {
            return Err("tariff version/price/boundary".into());
        }
        Ok(())
    }
    pub fn at(&self, cycle: usize) -> u32 {
        if cycle <= self.activated_after { self.old_tariff } else { self.new_tariff }
    }
    pub fn cost(&self, total_passes: u64) -> Result<f32, String> {
        self.validate(self.activated_after, 0, 1)?;
        let suffix = total_passes.checked_sub(self.prefix_passes).ok_or("tariff prefix exceeds work")?;
        let old = self.prefix_passes.checked_mul(u64::from(self.old_tariff)).ok_or("tariff prefix overflow")?;
        let ticks = suffix.checked_mul(u64::from(self.new_tariff)).and_then(|n| n.checked_add(old)).ok_or("tariff overflow")?;
        if ticks > (1 << 24) { return Err("tariff exceeds exact f32 range".into()); }
        Ok(ticks as f32 / 2048.0)
    }
    pub fn boundary(&self, cycle: usize, passes: u64, body: [u8;32], history: [u8;32], cost: f32) -> Result<(), String> {
        if cycle != self.activated_after || passes != self.prefix_passes
            || body != self.previous_body || history != self.previous_history || cost != 0.0 {
            return Err("tariff boundary differs from history".into());
        }
        Ok(())
    }
}
