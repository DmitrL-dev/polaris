//! Raw configuration-cache inspection. Never initialize, reset or repair a cache.
//! Requiring initialized values avoids changing lazy global state during replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FieldSetting {
    CrnCompetence, GateFromStart, StepCap, ForwardEnabled,
    ForwardSteps, ForwardInterval, ShuffleDepth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FieldConfigFault {
    Uninitialized(C1FieldSetting),
    Mismatch(C1FieldSetting),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1FieldConfigSnapshot {
    pub(crate) crn_competence: Option<bool>,
    pub(crate) gate_from_start: Option<bool>,
    pub(crate) step_cap_bits: Option<Option<u32>>,
    pub(crate) forward_enabled: Option<bool>,
    pub(crate) forward_steps: Option<usize>,
    pub(crate) forward_interval: Option<usize>,
    pub(crate) shuffle_depth: Option<usize>,
}

pub(crate) fn raw_snapshot() -> C1FieldConfigSnapshot {
    C1FieldConfigSnapshot {
        crn_competence: super::RESEARCH_CRN_COMPETENCE_CACHE.get().copied(),
        gate_from_start: super::RESEARCH_GATE_FROM_START_CACHE.get().copied(),
        step_cap_bits: super::RESEARCH_FIELD_STEP_CAP_CACHE.get().copied()
            .map(|value| value.map(f32::to_bits)),
        forward_enabled: super::FORWARD_MODEL_ENABLED_CACHE.get().copied(),
        forward_steps: super::FORWARD_MODEL_STEPS_CACHE.get().copied(),
        forward_interval: super::FORWARD_MODEL_INTERVAL_CACHE.get().copied(),
        shuffle_depth: super::FORWARD_SHUFFLE_DEPTH_CACHE.get().copied(),
    }
}

fn require<T: PartialEq>(value: Option<T>, expected: T, key: C1FieldSetting)
    -> Result<(), C1FieldConfigFault>
{
    match value {
        None => Err(C1FieldConfigFault::Uninitialized(key)),
        Some(value) if value == expected => Ok(()),
        Some(_) => Err(C1FieldConfigFault::Mismatch(key)),
    }
}

impl C1FieldConfigSnapshot {
    pub(crate) fn validate(&self) -> Result<(), C1FieldConfigFault> {
        use C1FieldSetting::*;
        require(self.crn_competence, true, CrnCompetence)?;
        require(self.gate_from_start, true, GateFromStart)?;
        require(self.step_cap_bits, Some(0.01_f32.to_bits()), StepCap)?;
        require(self.forward_enabled, true, ForwardEnabled)?;
        require(self.forward_steps, 1, ForwardSteps)?;
        require(self.forward_interval, 200, ForwardInterval)?;
        require(self.shuffle_depth, 8, ShuffleDepth)
    }
}

#[cfg(test)]
mod tests;
