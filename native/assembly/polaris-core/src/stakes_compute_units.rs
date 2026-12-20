//! CU-v1 accounting: four law passes are one CU. No clock or RNG is consulted.
//! Prices use a fixed binary denominator, so bounded life ledgers are exact in f32.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Work {
    pub transition: u64,
    pub observation: u64,
    pub weights: u64,
    pub forgetting: u64,
    pub decision: u64,
}
impl Work {
    pub fn passes(self) -> u64 {
        [self.transition,self.observation,self.weights,self.forgetting,self.decision]
            .into_iter().try_fold(0u64,|a,b|a.checked_add(b)).expect("work overflow")
    }
    pub fn add(self, b: Self) -> Self {
        Self {
            transition:self.transition.checked_add(b.transition).expect("work overflow"),
            observation:self.observation.checked_add(b.observation).expect("work overflow"),
            weights:self.weights.checked_add(b.weights).expect("work overflow"),
            forgetting:self.forgetting.checked_add(b.forgetting).expect("work overflow"),
            decision:self.decision.checked_add(b.decision).expect("work overflow"),
        }
    }
    pub fn price(self, tariff_ticks:u32) -> Result<f32,String> {
        let ticks=self.passes().checked_mul(u64::from(tariff_ticks)).ok_or("price overflow")?;
        if ticks > (1<<24) {return Err("price exceeds exact f32 range".into());}
        Ok(ticks as f32 / 2048.0)
    }
}

pub(crate) fn admit(atp:f32, work:Work, tariff_ticks:u32)->Result<Option<f32>,String> {
    if !atp.is_finite()||atp<0.0{return Err("invalid compute budget".into());}
    let cost=work.price(tariff_ticks)?;
    Ok(if atp>=cost {Some(cost)}else{None})
}
