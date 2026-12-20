//! A deterministic certificate about the existing finite Self2 panel, not a population estimate.
use super::{need, R};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bound {
    pub current: [bool; 3],
    pub completed: usize,
    pub current_mean_bits: u64,
    pub sample_upper_bits: u64,
    pub mean_upper_bits: u64,
    pub candidate_upper_bits: [u64; 8],
    pub threshold_bits: u64,
}

pub fn flags(i: usize) -> [bool; 3] { [i & 1 != 0, i & 2 != 0, i & 4 != 0] }

pub fn mean_upper(sample_upper: f64) -> R<f64> {
    need(sample_upper.is_finite() && sample_upper >= 0.0, "sample bound must be finite/nonnegative")?;
    // Same six nonnegative additions and division as Self2. Do not substitute a real-number bound:
    // floating-point summation may put a mean one ulp above the common sample bound.
    let mut sum = 0.0;
    for _ in 0..6 { sum += sample_upper; }
    let upper = sum / 6.0;
    need(upper.is_finite(), "mean bound overflow")?;
    Ok(upper)
}

pub fn retention(means: &[([bool; 3], f64)], current: [bool; 3], sample_upper: f64) -> R<Option<Bound>> {
    let upper = mean_upper(sample_upper)?;
    need(means.len() <= 8, "too many policies")?;
    for (i, (f, x)) in means.iter().enumerate() {
        need(*f == flags(i), "policy prefix order")?;
        need(x.is_finite() && *x >= 0.0 && *x <= upper, "completed mean outside model bound")?;
    }
    let Some((_, cur)) = means.iter().find(|(f, _)| *f == current) else { return Ok(None); };
    let bounds: [f64; 8] = std::array::from_fn(|i| means.get(i).map_or(upper, |(_, x)| *x));
    // Precisely the old strict > current + 1.0 criterion. No new tolerance or tuned threshold.
    if bounds.iter().any(|v| *v > *cur + 1.0) { return Ok(None); }
    Ok(Some(Bound {
        current, completed: means.len(), current_mean_bits: cur.to_bits(),
        sample_upper_bits: sample_upper.to_bits(), mean_upper_bits: upper.to_bits(),
        candidate_upper_bits: bounds.map(f64::to_bits), threshold_bits: 1.0f64.to_bits(),
    }))
}
