//! Read-only canonical projection of the retained original observer and samples.
//! Map iteration is preserved, never sorted or reconstructed. Empty deque head
//! is deliberately unobserved: the retained owner fence protects that geometry.
use super::{head, MetaCog, Result, Wire};
use crate::self_optimization::{HotPathKey, LatencySample, LatencyStats, PerformanceObserver};

fn key(source: &HotPathKey, out: &mut Wire<'_>) -> Result<()> {
    let HotPathKey { module, function, variant } = source;
    out.string(module)?; out.string(function)?; out.string(variant)
}
fn stats(source: &LatencyStats, out: &mut Wire<'_>) -> Result<()> {
    let LatencyStats { samples, mean_ns, variance_ns, min_ns, max_ns, recent_samples } = source;
    out.word(*samples)?;
    out.put(&mean_ns.to_bits().to_le_bytes())?;
    out.put(&variance_ns.to_bits().to_le_bytes())?;
    out.put(&min_ns.to_le_bytes())?; out.put(&max_ns.to_le_bytes())?;
    out.word(recent_samples.len())?; out.word(recent_samples.capacity())?;
    if recent_samples.is_empty() {
        // Tag zero means unobserved empty head retained, not head == zero.
        out.put(&[0])?;
    } else {
        out.put(&[1])?; out.word(head(recent_samples, false)?)?;
    }
    for sample in recent_samples { out.put(&sample.to_le_bytes())?; }
    Ok(())
}

pub(super) fn encode_retained(source: &MetaCog, out: &mut Wire<'_>) -> Result<()> {
    let PerformanceObserver { enabled, stats: table, samples_threshold, latency_threshold_ns } =
        &source.performance_observer;
    out.put(&[u8::from(*enabled)])?;
    out.word(table.len())?; out.word(table.capacity())?;
    for (entry_key, value) in table { key(entry_key, out)?; stats(value, out)?; }
    out.word(*samples_threshold)?; out.put(&latency_threshold_ns.to_le_bytes())?;
    out.word(source.pending_samples.len())?; out.word(source.pending_samples.capacity())?;
    for sample in &source.pending_samples {
        let LatencySample { key: sample_key, elapsed_ns, cycle } = sample;
        key(sample_key, out)?; out.put(&elapsed_ns.to_le_bytes())?; out.put(&cycle.to_le_bytes())?;
    }
    Ok(())
}

pub(super) fn visit_identities(source: &MetaCog,
    put: &mut impl FnMut(usize) -> Result<()>) -> Result<()>
{
    let observer = &source.performance_observer;
    let table = &observer.stats;
    put(observer as *const PerformanceObserver as usize)?;
    put(table as *const _ as usize)?;
    put(table.hasher() as *const _ as usize)?;
    put(source.pending_samples.as_ptr() as usize)?;
    for (entry_key, value) in table {
        put(entry_key as *const HotPathKey as usize)?;
        put(value as *const LatencyStats as usize)?;
        put(entry_key.module.as_ptr() as usize)?;
        put(entry_key.function.as_ptr() as usize)?;
        put(entry_key.variant.as_ptr() as usize)?;
        let (first, second) = value.recent_samples.as_slices();
        put(first.as_ptr() as usize)?; put(second.as_ptr() as usize)?;
    }
    for sample in &source.pending_samples {
        put(sample.key.module.as_ptr() as usize)?;
        put(sample.key.function.as_ptr() as usize)?;
        put(sample.key.variant.as_ptr() as usize)?;
    }
    Ok(())
}
