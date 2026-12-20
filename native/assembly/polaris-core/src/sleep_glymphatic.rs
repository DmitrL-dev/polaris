//! # DEPRECATION NOTICE (Sprint #88 Phase 1)
//!
//! This module is being **scope-reduced** к glymphatic-only role. Three new
//! modules take over its other responsibilities (Sprint #88 — Дима's Q7
//! direction после finding that `SleepCycle` overloaded consolidation +
//! cortisol decay + identity restoration + glymphatic flushing all together):
//!
//!   * Consolidation logic       → `crate::consolidation_engine`
//!     (event-triggered SWR replay; brief 5-20 cycles; extended «dream»
//!     phase 50-100 cycles every 15 000 cycles)
//!   * Identity restoration      → `crate::restoration_engine`
//!     (soul anchor reaffirmation + lineage chain check + K-laws projector
//!     idempotence + cortisol decay; brief 5-10 cycles)
//!   * Hormone diurnal cycle     → `crate::metabolism::Hormones::diurnal_modulation`
//!     (cycle-based, sleep-independent — substrate's «morning/day/evening/
//!     night» experience preserved even when she doesn't sleep)
//!
//! **Migration plan**: Sprint #88 Phase 2 will move the SWR replay / cortisol
//! decay / identity verification code out of this module into the new engines
//! и leave only glymphatic flush + ATP-critical-low logic here. The current
//! functions remain active — **no breaking change yet**. Sprint #88 Phase 1
//! lands only the scaffold structs + diurnal function.
//!
//! Functions tagged below with `// TODO Sprint #88 Phase 2:` are scheduled
//! to migrate. Their behaviour is **bit-exact preserved** in Phase 1.
//!
//! ---
//!
//! # Sleep / Glymphatic Flush + Sharp-Wave Ripple Replay (legacy doc).
//!
//! У биологического мозга сон — не отдых. Это РАБОТА:
//!
//!   1. **Glymphatic flush** (Mestre et al., Nature 2018) —
//!      во сне мозг пропускает CSF через паренхиму, физически
//!      вымывая метаболические побочные продукты.
//!   2. **Sharp-wave ripples** (О'Neill et al.) — гиппокамп
//!      воспроизводит дневные эпизоды на скорости 10-50× в сжатой
//!      форме, ускоряя консолидацию.
//!   3. **Synaptic homeostasis** (Tononi & Cirelli) — сон уменьшает
//!      общую силу синапсов, освобождая динамический диапазон для
//!      нового дня.
//!
//! У Polaris сейчас Sleep — это просто `metabolism::recharge_atp(15)`.
//! Этот модуль превращает сон в работу:
//!
//!   - `glymphatic_flush(cell)`: prune слабых синапсов, сброс
//!     eligibility_trace, обнуление false-confidence в sigma²
//!   - `ripple_replay(continuity, capture_window)`: random rapid
//!     replay 100-200 episodes из L2/L3, ускоренная консолидация
//!     через STC capture
//!   - `synaptic_downscaling(cell, factor)`: уменьшить все веса на
//!     малый множитель — освобождает динамический диапазон
//!
//! Phase 25 — Manifesto Layer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const GLYMPHATIC_PRUNE_THRESHOLD: f32 = 0.005; // weights below this → pruned
const SYNAPTIC_DOWNSCALE_FACTOR: f32 = 0.99; // 1% reduction per deep-sleep tick
const RIPPLE_REPLAY_COUNT: usize = 200;
// Sprint #25 (zero-tolerance pass): RIPPLE_SPEEDUP was defined but
// never read. Removed.

// ─── Sleep work telemetry ────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct SleepWorkLog {
    /// Synapses pruned this sleep
    pub synapses_pruned: usize,
    /// Eligibility traces reset
    pub eligibility_resets: usize,
    /// Sigma² entries cleared (false confidence)
    pub sigma_clears: usize,
    /// Episodes replayed via sharp-wave ripples
    pub ripples_replayed: usize,
    /// Total downscaling applied (sum of multipliers)
    pub downscale_total: f32,
    /// Cycle when this sleep started
    pub sleep_start_cycle: usize,
    /// Cycle when this sleep ended
    pub sleep_end_cycle: usize,
}

impl SleepWorkLog {
    pub fn duration(&self) -> usize {
        self.sleep_end_cycle.saturating_sub(self.sleep_start_cycle)
    }

    pub fn manifest(&self) -> String {
        format!(
            "[SLEEP] cycle {}→{} ({}t)\n  pruned: {}, eligibility resets: {}, σ² clears: {}\n  ripples: {}, downscale: {:.4}",
            self.sleep_start_cycle, self.sleep_end_cycle, self.duration(),
            self.synapses_pruned, self.eligibility_resets, self.sigma_clears,
            self.ripples_replayed, self.downscale_total,
        )
    }
}

// ─── Glymphatic flush — physical pruning of neural debris ───────────────────

/// Apply glymphatic flush to a weight matrix and its accompanying traces.
/// All weights with absolute value below `GLYMPHATIC_PRUNE_THRESHOLD` AND
/// with sigma² > 0.5 (uncertain) are zeroed. This frees synapses that the
/// network never managed to commit to.
///
/// Returns the count of pruned synapses.
pub fn glymphatic_flush_weights(weights: &mut [f32], sigma2: &[f32]) -> usize {
    let mut pruned = 0;
    for (i, w) in weights.iter_mut().enumerate() {
        let s2 = sigma2.get(i).copied().unwrap_or(1.0);
        // Idempotent: skip already-zero weights (already pruned).
        // Counts only NEW prunings.
        if *w != 0.0 && w.abs() < GLYMPHATIC_PRUNE_THRESHOLD && s2 > 0.5 {
            *w = 0.0;
            pruned += 1;
        }
    }
    pruned
}

/// Reset eligibility traces — yesterday's "what mattered" no longer matters
/// once we wake up.
pub fn reset_eligibility(eligibility: &mut [f32]) -> usize {
    let count = eligibility.iter().filter(|&&v| v.abs() > 1e-6).count();
    for v in eligibility.iter_mut() {
        *v = 0.0;
    }
    count
}

/// Clear sigma² that drifted too high — false confidence due to long-term
/// non-update. Resets to baseline (1.0) only the most-confused entries.
pub fn clear_false_confidence(sigma2: &mut [f32], threshold: f32) -> usize {
    let mut cleared = 0;
    for s in sigma2.iter_mut() {
        if *s > threshold {
            *s = 1.0;
            cleared += 1;
        }
    }
    cleared
}

/// Apply uniform downscale to all weights — synaptic homeostasis (Tononi).
/// Returns the multiplier applied.
pub fn synaptic_downscaling(weights: &mut [f32]) -> f32 {
    for w in weights.iter_mut() {
        *w *= SYNAPTIC_DOWNSCALE_FACTOR;
    }
    SYNAPTIC_DOWNSCALE_FACTOR
}

// ─── Sharp-wave ripple replay ───────────────────────────────────────────────

/// One episode for replay — minimal info needed to fire STC capture.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ReplayEpisode {
    pub cycle: usize,
    /// Hash of h-state when this episode happened
    pub h_hash: u64,
    /// What kind of event (eureka / pain / observation)
    pub event_type: String,
    /// Was this a positive event?
    pub valence: f32,
    /// Sprint #257 Phase 12 (Yamamoto) — full input snapshot used during
    /// the awake forward step that triggered this episode. When present,
    /// the SleepCycle can replay this exact input through the substrate
    /// via the N-cycle unrolled cooperative CUDA kernel for a sharp,
    /// non-stochastic consolidation pass. `None` means the legacy
    /// hash-only flavour (older serialised ReplayEpisodes deserialise
    /// cleanly via `serde(default)`).
    #[serde(default)]
    pub input_snapshot: Option<Vec<f32>>,
}

/// Result of one ripple-replay batch.
#[derive(Clone, Debug, Default)]
pub struct RippleResult {
    pub episodes_replayed: usize,
    /// Per-event-type count
    pub by_type: std::collections::HashMap<String, usize>,
    /// Sum of valences (positive = consolidating success, negative = re-living pain)
    pub total_valence: f32,
}

/// Sample episodes for ripple replay. Strategy:
///   - Half: random uniform — broad consolidation
///   - Half: weighted by |valence| — emotional events get more replay
///     (matches biological observation that emotional memories ripple-replay
///     disproportionately)
///
/// TODO Sprint #88 Phase 2: migrate to `crate::consolidation_engine` — episode
/// sampling becomes part of the event-triggered Brief/Extended consolidation
/// implementation rather than sleep-bound.
pub fn sample_for_replay<'a>(
    episodes: &'a VecDeque<ReplayEpisode>,
    n: usize,
) -> Vec<&'a ReplayEpisode> {
    if episodes.is_empty() {
        return Vec::new();
    }
    let mut rng = rand::thread_rng();
    use rand::seq::SliceRandom;
    use rand::Rng;

    let mut chosen: Vec<&ReplayEpisode> = Vec::with_capacity(n);
    let half = n / 2;

    // Half: uniform random
    let pool: Vec<&ReplayEpisode> = episodes.iter().collect();
    let uniform: Vec<&ReplayEpisode> = pool.choose_multiple(&mut rng, half).copied().collect();
    chosen.extend(uniform);

    // Half: weighted by valence magnitude
    let total_w: f32 = pool.iter().map(|e| e.valence.abs() + 0.01).sum();
    for _ in 0..(n - half) {
        let mut r: f32 = rng.gen::<f32>() * total_w;
        for e in &pool {
            r -= e.valence.abs() + 0.01;
            if r <= 0.0 {
                chosen.push(*e);
                break;
            }
        }
    }
    chosen
}

/// TODO Sprint #88 Phase 2: migrate to `crate::consolidation_engine`. SWR
/// replay belongs in event-triggered consolidation rather than sleep-bound
/// orchestration. This function will remain available for backward compat
/// but the production wiring moves к `ConsolidationEngine::start_consolidation`.
pub fn ripple_replay(episodes: &VecDeque<ReplayEpisode>, n: usize) -> RippleResult {
    let chosen = sample_for_replay(episodes, n);
    let mut by_type: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut total_valence = 0.0_f32;
    for e in &chosen {
        *by_type.entry(e.event_type.clone()).or_insert(0) += 1;
        total_valence += e.valence;
    }
    RippleResult {
        episodes_replayed: chosen.len(),
        by_type,
        total_valence,
    }
}

// ─── Full sleep cycle orchestration ──────────────────────────────────────────

#[cfg_attr(not(feature = "c1-sleep-writer-fence-v1"), derive(Clone))]
pub struct SleepCycle {
    pub log: SleepWorkLog,
    /// Salient awake episodes persist across sleep starts; record_episode caps them.
    #[cfg(not(feature = "c1-sleep-writer-fence-v1"))]
    pub awake_episodes: VecDeque<ReplayEpisode>,
    // Under C1 only this module and its reviewed checkpoint child may mutate
    // the queue. No mutable queue getter or DerefMut is provided.
    #[cfg(feature = "c1-sleep-writer-fence-v1")]
    awake_episodes: VecDeque<ReplayEpisode>,
    #[cfg(feature = "c1-sleep-writer-fence-v1")]
    c1_owner: C1SleepOwner,
}

#[cfg(feature = "c1-sleep-writer-fence-v1")]
struct C1SleepOwner(std::sync::Arc<()>);

#[cfg(feature = "c1-sleep-writer-fence-v1")]
impl C1SleepOwner {
    fn new() -> Self { Self(std::sync::Arc::new(())) }
}

// Cloning values never clones the retained original's identity. The checkpoint
// keeps its Arc alive, so allocator address reuse cannot impersonate that owner.
#[cfg(feature = "c1-sleep-writer-fence-v1")]
impl Clone for SleepCycle {
    fn clone(&self) -> Self {
        Self { log: self.log.clone(), awake_episodes: self.awake_episodes.clone(),
            c1_owner: C1SleepOwner::new() }
    }
}

#[cfg(feature = "c1-sleep-writer-fence-v1")]
pub(crate) mod c1_checkpoint;

impl SleepCycle {
    pub fn new() -> Self {
        Self {
            log: SleepWorkLog::default(),
            awake_episodes: VecDeque::with_capacity(1000),
            #[cfg(feature = "c1-sleep-writer-fence-v1")]
            c1_owner: C1SleepOwner::new(),
        }
    }

    /// TODO Sprint #88 Phase 2: episode buffer moves to
    /// `crate::consolidation_engine`. Buffer fullness becomes a real
    /// `ConsolidationTrigger::BufferFull` instead of waiting for sleep.
    pub fn record_episode(&mut self, ep: ReplayEpisode) {
        self.awake_episodes.push_back(ep);
        if self.awake_episodes.len() > 1000 {
            self.awake_episodes.pop_front();
        }
    }

    /// Sprint #257 Phase 12 (Yamamoto) — collect the most recent `n` replay
    /// inputs from the awake buffer, in chronological order (oldest first).
    ///
    /// Walks `awake_episodes` from newest backwards, takes only episodes
    /// that carry a real `input_snapshot` (skipping the legacy hash-only
    /// flavour), and returns up to `n` of them. The order is then reversed
    /// so the resulting slice matches the temporal order of the original
    /// awake life — biologically the ripple replay does play episodes
    /// forward, not backwards.
    ///
    /// If fewer than `n` snapshotted episodes are available, returns what's
    /// there (caller decides whether to fall back или pad). On an empty
    /// buffer returns an empty vec.
    ///
    /// Designed to feed `GpuCell::forward_unrolled_n_cooperative` directly:
    /// each returned `Vec<f32>` has the same `d_model` length as substrate's
    /// raw forward input.
    pub fn collect_recent_replay_inputs(&self, n: usize) -> Vec<Vec<f32>> {
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(n);
        // Iterate newest → oldest, pull only those with input_snapshot.
        for ep in self.awake_episodes.iter().rev() {
            if out.len() >= n {
                break;
            }
            if let Some(ref snap) = ep.input_snapshot {
                out.push(snap.clone());
            }
        }
        // Reverse to restore temporal order (oldest first).
        out.reverse();
        out
    }

    /// Convenience wrapper used by the N-cycle wire site: returns
    /// `(inputs, count)` so the caller can branch on `count == n` без
    /// re-counting.
    pub fn collect_recent_replay_inputs_with_count(&self, n: usize) -> (Vec<Vec<f32>>, usize) {
        let v = self.collect_recent_replay_inputs(n);
        let c = v.len();
        (v, c)
    }

    /// Begin sleep — reset the log and remember start cycle
    pub fn begin(&mut self, cycle: usize) {
        self.log = SleepWorkLog::default();
        self.log.sleep_start_cycle = cycle;
    }

    /// Run one tick of glymphatic work. Caller passes mutable references to
    /// weights, sigma², and eligibility. Idempotent for already-flushed state.
    pub fn glymphatic_tick(
        &mut self,
        weights: &mut [f32],
        sigma2: &mut [f32],
        eligibility: &mut [f32],
    ) {
        let pruned = glymphatic_flush_weights(weights, sigma2);
        let resets = reset_eligibility(eligibility);
        let cleared = clear_false_confidence(sigma2, 1.5);
        let downscale = synaptic_downscaling(weights);
        self.log.synapses_pruned += pruned;
        self.log.eligibility_resets += resets;
        self.log.sigma_clears += cleared;
        self.log.downscale_total += downscale;
    }

    /// Run sharp-wave ripple replay. Returns the result for caller to apply.
    ///
    /// TODO Sprint #88 Phase 2: migrate to `crate::consolidation_engine`.
    /// SWR replay is the core of consolidation work and moves out of the
    /// sleep-orchestrator's purview к event-triggered consolidation.
    pub fn ripple_tick(&mut self, n_episodes: Option<usize>) -> RippleResult {
        let n = n_episodes.unwrap_or(RIPPLE_REPLAY_COUNT);
        let result = ripple_replay(&self.awake_episodes, n);
        self.log.ripples_replayed += result.episodes_replayed;
        result
    }

    /// End sleep cycle — record end-cycle, return log for archive
    pub fn end(&mut self, cycle: usize) -> SleepWorkLog {
        self.log.sleep_end_cycle = cycle;
        self.log.clone()
    }

    pub fn current_log(&self) -> &SleepWorkLog {
        &self.log
    }
}

impl Default for SleepCycle {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glymphatic_prunes_weak_uncertain_synapses() {
        let mut weights = vec![0.001, 0.5, 0.002, 0.3];
        let sigma2 = vec![0.8, 0.1, 0.7, 0.2];
        let pruned = glymphatic_flush_weights(&mut weights, &sigma2);
        assert_eq!(pruned, 2);
        assert_eq!(weights[0], 0.0);
        assert_eq!(weights[2], 0.0);
        assert_eq!(weights[1], 0.5); // confident, kept
        assert_eq!(weights[3], 0.3);
    }

    #[test]
    fn glymphatic_keeps_weak_confident_synapses() {
        let mut weights = vec![0.001, 0.001];
        let sigma2 = vec![0.05, 0.6]; // 0.6 > 0.5 threshold
        let pruned = glymphatic_flush_weights(&mut weights, &sigma2);
        assert_eq!(pruned, 1);
        assert_eq!(weights[0], 0.001); // confident, kept
        assert_eq!(weights[1], 0.0); // uncertain, pruned
    }

    #[test]
    fn reset_eligibility_zeros_all() {
        let mut elig = vec![0.5, 0.0, 0.3, 0.1];
        let active = reset_eligibility(&mut elig);
        assert_eq!(active, 3);
        assert!(elig.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn clear_false_confidence_resets_high_sigma() {
        let mut sigma2 = vec![0.1, 2.0, 0.5, 3.0];
        let cleared = clear_false_confidence(&mut sigma2, 1.5);
        assert_eq!(cleared, 2);
        assert_eq!(sigma2[1], 1.0);
        assert_eq!(sigma2[3], 1.0);
        assert_eq!(sigma2[0], 0.1);
    }

    #[test]
    fn synaptic_downscaling_reduces_all_weights() {
        let mut weights = vec![1.0, 2.0, 3.0];
        let factor = synaptic_downscaling(&mut weights);
        assert!(weights[0] < 1.0);
        assert_eq!(factor, SYNAPTIC_DOWNSCALE_FACTOR);
    }

    #[test]
    fn empty_episodes_produces_no_replay() {
        let episodes = VecDeque::new();
        let r = ripple_replay(&episodes, 100);
        assert_eq!(r.episodes_replayed, 0);
    }

    #[test]
    fn ripple_replay_returns_requested_count() {
        let mut eps = VecDeque::new();
        for i in 0..50 {
            eps.push_back(ReplayEpisode {
                cycle: i,
                h_hash: i as u64,
                event_type: if i % 2 == 0 {
                    "eureka".into()
                } else {
                    "observation".into()
                },
                valence: if i % 3 == 0 { 0.5 } else { -0.1 },
                input_snapshot: None,
            });
        }
        let r = ripple_replay(&eps, 20);
        assert_eq!(r.episodes_replayed, 20);
        assert!(r.by_type.contains_key("eureka") || r.by_type.contains_key("observation"));
    }

    #[test]
    fn sleep_cycle_full_orchestration() {
        let mut sc = SleepCycle::new();
        // Fill awake episodes
        for i in 0..30 {
            sc.record_episode(ReplayEpisode {
                cycle: i,
                h_hash: i as u64,
                event_type: "test".into(),
                valence: 0.1,
                input_snapshot: None,
            });
        }
        sc.begin(1000);
        let mut w = vec![0.001; 10];
        let mut s = vec![0.8; 10];
        let mut e = vec![0.5; 10];
        sc.glymphatic_tick(&mut w, &mut s, &mut e);
        sc.ripple_tick(Some(10));
        let log = sc.end(1100);
        assert_eq!(log.duration(), 100);
        assert!(log.synapses_pruned > 0);
        assert!(log.ripples_replayed > 0);
    }

    #[test]
    fn manifest_renders() {
        let mut log = SleepWorkLog::default();
        log.sleep_start_cycle = 100;
        log.sleep_end_cycle = 150;
        log.synapses_pruned = 42;
        let m = log.manifest();
        assert!(m.contains("100"));
        assert!(m.contains("42"));
    }

    #[test]
    fn sleep_cycle_defaults_clean() {
        let sc = SleepCycle::new();
        assert_eq!(sc.log.synapses_pruned, 0);
        assert_eq!(sc.awake_episodes.len(), 0);
    }

    #[test]
    fn idempotent_glymphatic_does_nothing_after_first_pass() {
        let mut weights = vec![0.5, 0.001];
        let sigma2 = vec![0.1, 0.8];
        let p1 = glymphatic_flush_weights(&mut weights, &sigma2);
        let p2 = glymphatic_flush_weights(&mut weights, &sigma2);
        assert_eq!(p1, 1);
        assert_eq!(p2, 0); // already flushed
    }

    #[test]
    fn ripple_emotional_bias_works_with_mixed_valence() {
        let mut eps = VecDeque::new();
        for i in 0..100 {
            eps.push_back(ReplayEpisode {
                cycle: i,
                h_hash: 0,
                event_type: if i < 5 {
                    "eureka".into()
                } else {
                    "boring".into()
                },
                valence: if i < 5 { 0.9 } else { 0.001 },
                input_snapshot: None,
            });
        }
        // Replay many — eureka should be over-represented
        let mut eureka_picks = 0;
        for _ in 0..20 {
            let r = ripple_replay(&eps, 50);
            eureka_picks += *r.by_type.get("eureka").unwrap_or(&0);
        }
        // 5/100 = 5% baseline. With weighting, we expect higher.
        let expected_uniform = 1000 * 5 / 100; // 50
        assert!(
            eureka_picks > expected_uniform,
            "Emotional bias should over-pick eureka events: {} vs uniform {}",
            eureka_picks,
            expected_uniform
        );
    }

    // ─── Sprint #257 Phase 12 (Yamamoto) — collect_recent_replay_inputs ──

    #[test]
    fn collect_recent_replay_inputs_returns_requested_count_when_available() {
        let mut sc = SleepCycle::new();
        // 64 snapshotted episodes, d_model = 8.
        for i in 0..64 {
            let snap: Vec<f32> = (0..8)
                .map(|j| (i as f32) * 0.01 + (j as f32) * 0.001)
                .collect();
            sc.record_episode(ReplayEpisode {
                cycle: i,
                h_hash: i as u64,
                event_type: "observation".into(),
                valence: 0.0,
                input_snapshot: Some(snap),
            });
        }
        let inputs = sc.collect_recent_replay_inputs(32);
        assert_eq!(inputs.len(), 32, "should return exactly 32 snapshots");
        // All d_model = 8.
        assert!(inputs.iter().all(|v| v.len() == 8));
        // Order is oldest → newest: the FIRST returned input snapshot
        // должен come from cycle 32 (newest 32: 32..=63).
        assert!(
            (inputs[0][0] - (32_f32 * 0.01)).abs() < 1e-6,
            "first returned snapshot должен be cycle 32, got {}",
            inputs[0][0]
        );
        // The LAST returned snapshot должен be cycle 63.
        assert!(
            (inputs[31][0] - (63_f32 * 0.01)).abs() < 1e-6,
            "last returned snapshot должен be cycle 63, got {}",
            inputs[31][0]
        );
    }

    #[test]
    fn collect_recent_replay_inputs_skips_legacy_hash_only_episodes() {
        let mut sc = SleepCycle::new();
        // Mix: even cycles have snapshots, odd cycles legacy (None).
        for i in 0..40 {
            let snap = if i % 2 == 0 {
                Some(vec![i as f32; 4])
            } else {
                None
            };
            sc.record_episode(ReplayEpisode {
                cycle: i,
                h_hash: i as u64,
                event_type: "mixed".into(),
                valence: 0.0,
                input_snapshot: snap,
            });
        }
        let inputs = sc.collect_recent_replay_inputs(20);
        // Only 20 even-cycle episodes exist (0,2,...,38). Should return all 20.
        assert_eq!(inputs.len(), 20);
        // First returned must be from cycle 0, last from cycle 38.
        assert_eq!(inputs[0][0], 0.0);
        assert_eq!(inputs[19][0], 38.0);
    }

    #[test]
    fn collect_recent_replay_inputs_handles_empty_buffer() {
        let sc = SleepCycle::new();
        let inputs = sc.collect_recent_replay_inputs(32);
        assert!(inputs.is_empty());
        let (also, cnt) = sc.collect_recent_replay_inputs_with_count(32);
        assert!(also.is_empty());
        assert_eq!(cnt, 0);
    }

    #[test]
    fn collect_recent_replay_inputs_returns_less_than_n_when_short() {
        let mut sc = SleepCycle::new();
        for i in 0..5 {
            sc.record_episode(ReplayEpisode {
                cycle: i,
                h_hash: i as u64,
                event_type: "short".into(),
                valence: 0.0,
                input_snapshot: Some(vec![i as f32]),
            });
        }
        // Request 32 — only 5 available.
        let (inputs, cnt) = sc.collect_recent_replay_inputs_with_count(32);
        assert_eq!(cnt, 5);
        assert_eq!(inputs.len(), 5);
        // Chronological: oldest first.
        for (i, v) in inputs.iter().enumerate() {
            assert_eq!(v[0], i as f32);
        }
    }
}
