//! Scoped C1 environment/cache gate, not whole-process configuration closure.
//! No getter calls, environment writes, cache initialization or pool creation.
use std::ffi::OsStr;
use crate::field_cognition::c1_config::{self as field_config, C1FieldConfigFault, C1FieldConfigSnapshot};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ConfigPhase { Boundary, Task }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1ConfigFault {
    NonUtf8Key,
    UnknownPolarisKey,
    ForbiddenChannel(&'static str),
    UnexpectedTaskFlag(&'static str),
    WrongValue(&'static str),
    Duplicate(&'static str),
    MissingExpected(&'static str),
    Field(C1FieldConfigFault),
    Pool(super::c1_pool::C1PoolFault),
    Uninitialized(&'static str),
    CacheMismatch(&'static str),
}

// Exact bytes, including research values and the two scoped task variables.
// Pool environment values are necessary, not proof of actual pool dimensions.
const EXPECTED: [(&str, &str); 12] = [
    ("POLARIS_RESEARCH_CRN_COMPETENCE", "1"),
    ("POLARIS_RESEARCH_GATE_FROM_START", "1"),
    ("POLARIS_RESEARCH_FIELD_STEP_CAP", "0.01"),
    ("RAYON_NUM_THREADS", "1"),
    ("MATMUL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("POLARIS_FIELD_MIN_SEED_RMS", "1.0"),
    ("POLARIS_ENABLE_TOKEN_ATTN", "0"),
];
const BOUNDARY_KEYS: usize = 10;

fn validate_env<I, K, V>(pairs: I, phase: C1ConfigPhase) -> Result<(), C1ConfigFault>
where I: IntoIterator<Item = (K, V)>, K: AsRef<OsStr>, V: AsRef<OsStr>
{
    let required = match phase { C1ConfigPhase::Boundary => BOUNDARY_KEYS, C1ConfigPhase::Task => EXPECTED.len() };
    let mut seen = 0_u16;
    for (key, value) in pairs {
        let key = key.as_ref().to_str().ok_or(C1ConfigFault::NonUtf8Key)?;
        if let Some(index) = EXPECTED.iter().position(|(name, _)| *name == key) {
            let (name, expected) = EXPECTED[index];
            if index >= required { return Err(C1ConfigFault::UnexpectedTaskFlag(name)); }
            if seen & (1 << index) != 0 { return Err(C1ConfigFault::Duplicate(name)); }
            if value.as_ref() != OsStr::new(expected) { return Err(C1ConfigFault::WrongValue(name)); }
            seen |= 1 << index;
        } else if key.starts_with("POLARIS_") {
            return Err(C1ConfigFault::UnknownPolarisKey);
        } else if key == "DIALOG_CHANNEL_ENABLE" {
            return Err(C1ConfigFault::ForbiddenChannel("DIALOG_CHANNEL_ENABLE"));
        } else if key == "NETWORK_SMELL_ENABLE" {
            return Err(C1ConfigFault::ForbiddenChannel("NETWORK_SMELL_ENABLE"));
        }
        // Other values are neither decoded nor logged. This is not an exhaustive
        // allowlist of all non-POLARIS readers, immutable inputs or external IO.
    }
    for (index, (name, _)) in EXPECTED.iter().take(required).enumerate() {
        if seen & (1 << index) == 0 { return Err(C1ConfigFault::MissingExpected(name)); }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1ConfigSnapshot {
    pub(crate) field: C1FieldConfigSnapshot,
    pub(crate) microcycles: Option<usize>,
    pub(crate) sleep_learning: Option<bool>,
}

impl C1ConfigSnapshot {
    fn validate(&self) -> Result<(), C1ConfigFault> {
        self.field.validate().map_err(C1ConfigFault::Field)?;
        match self.microcycles {
            None => return Err(C1ConfigFault::Uninitialized("field_microcycles")),
            Some(1) => {},
            Some(_) => return Err(C1ConfigFault::CacheMismatch("field_microcycles")),
        }
        match self.sleep_learning {
            None => Err(C1ConfigFault::Uninitialized("field_sleep_learning")),
            Some(false) => Ok(()),
            Some(true) => Err(C1ConfigFault::CacheMismatch("field_sleep_learning")),
        }
    }
}

/// Returned snapshot is diagnostic; not a checkpoint, capability or RNG token.
/// The complete runner must still exclude transient env mutation and prove all
/// other configuration, pool and input closure. Boundary checks cannot do that.
pub(crate) fn check_current(phase: C1ConfigPhase) -> Result<C1ConfigSnapshot, C1ConfigFault> {
    validate_env(std::env::vars_os(), phase)?;
    let snapshot = C1ConfigSnapshot {
        field: field_config::raw_snapshot(),
        microcycles: super::FIELD_MICROCYCLES_CACHE.get().copied(),
        sleep_learning: super::FIELD_SLEEP_LEARNING_CACHE.get().copied(),
    };
    snapshot.validate()?;
    super::c1_pool::check_existing_pools().map_err(C1ConfigFault::Pool)?;
    Ok(snapshot)
}

#[cfg(test)]
mod tests;
