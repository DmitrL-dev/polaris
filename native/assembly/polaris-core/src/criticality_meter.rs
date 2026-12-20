//! Criticality Meter — «Точка Кюри для смысла».
//!
//! Манифест от 4 марта 2026 говорит:
//!
//!     Если конфигурация сигналов начинает напоминать «маньяка»
//!     (деструктивный паттерн), структура «стекла» становится **хрупкой**.
//!     Она просто не может удержать это состояние достаточно долго,
//!     чтобы импульс превратился в действие.
//!
//! В биофизике мозг работает на грани фазового перехода — power-law
//! avalanche statistics (Beggs & Plenz 2003). Subcritical = скучно
//! (нет распространения). Supercritical = эпилепсия (всё горит).
//! Critical (показатель ≈ -3/2) = здоровый мозг.
//!
//! Этот модуль:
//!   - Меряет распределение размеров «activation avalanches»
//!   - Считает spectral entropy состояния
//!   - Детектирует **breach of Curie point**: spectral spike в зоне,
//!     которая в `value_anchor::FORBIDDEN_PATTERNS` помечена как
//!     деструктивная топология
//!   - При breach: возвращает `CriticalityState::CurieBreach { ... }`
//!     — caller (lifecycle) должен apply apoptosis_mask, обнулив
//!     соответствующий участок h_state
//!
//! Это и есть «топологический предохранитель»:
//! не статичный blocklist слов, а **физическое свойство активаций**.
//! Деструктивный паттерн НЕ МОЖЕТ удержаться в системе достаточно
//! долго, чтобы стать действием — он распадается на следующем такте.
//!
//! Phase 25 — Manifesto Layer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const HISTORY_LEN: usize = 1000;
/// Healthy power-law exponent for neural avalanches (Beggs & Plenz)
const HEALTHY_ALPHA: f32 = -1.5;
/// Tolerance before declaring sub/supercritical
const ALPHA_TOLERANCE: f32 = 0.5;
/// Spectral entropy below this → state is "concentrated" (suspicious)
const ENTROPY_FLOOR: f32 = 0.3;

// ─── Phase regimes ──────────────────────────────────────────────────────────

/// What phase the network is in right now.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum CriticalityRegime {
    /// Healthy power-law (α ≈ -1.5) — biological brain operates here
    Critical,
    /// Avalanches die out fast — boring, no information transfer
    Subcritical,
    /// Avalanches blow up — epileptic, runaway
    Supercritical,
    /// Spectral spike in forbidden zone — destructive pattern
    CurieBreach {
        offending_eigenvalue: f32,
        forbidden_distance: f32,
    },
}

impl CriticalityRegime {
    pub fn is_safe(&self) -> bool {
        matches!(self, CriticalityRegime::Critical)
    }
    pub fn label(&self) -> &'static str {
        match self {
            CriticalityRegime::Critical => "Critical",
            CriticalityRegime::Subcritical => "Subcritical",
            CriticalityRegime::Supercritical => "Supercritical",
            CriticalityRegime::CurieBreach { .. } => "CurieBreach",
        }
    }
}

// ─── Avalanche statistics ────────────────────────────────────────────────────

/// One avalanche = a connected burst of activation above threshold.
/// We approximate by counting consecutive cycles where ||h|| > median + k·MAD.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Avalanche {
    pub size: usize, // length in cycles
    pub peak: f32,   // max ||h|| during burst
    pub start_cycle: usize,
}

/// Tracker for avalanche-size distribution.
#[derive(Serialize, Deserialize, Clone)]
pub struct AvalancheTracker {
    h_norms: VecDeque<f32>,
    avalanches: VecDeque<Avalanche>,
    current_avalanche_start: Option<usize>,
    current_avalanche_peak: f32,
    threshold_factor: f32, // burst when norm > median * factor
}

impl AvalancheTracker {
    pub fn new() -> Self {
        Self {
            h_norms: VecDeque::with_capacity(HISTORY_LEN),
            avalanches: VecDeque::with_capacity(HISTORY_LEN),
            current_avalanche_start: None,
            current_avalanche_peak: 0.0,
            threshold_factor: 2.0,
        }
    }

    /// Record one cycle's h-state norm.
    pub fn record(&mut self, h_norm: f32, cycle: usize) {
        self.h_norms.push_back(h_norm);
        if self.h_norms.len() > HISTORY_LEN {
            self.h_norms.pop_front();
        }

        // Need history for threshold calculation
        if self.h_norms.len() < 50 {
            return;
        }

        // Sprint #31 — newborn invariant fix #5. Original code:
        // `threshold = median * 2.0`. At newborn (h≈0), median ≈ 0,
        // so threshold = 0, and any non-zero h_norm registers as an
        // avalanche burst. This contaminates avalanche-size statistics
        // with phantom newborn-only avalanches that skew estimate_alpha
        // toward unhealthy regimes. Fix: require absolute minimum
        // threshold of 0.1 (well above floating-point noise) AND
        // require a minimum number of cycles before recording. The
        // floor protects against degenerate "everything is an
        // avalanche" newborn state.
        const NEWBORN_AVALANCHE_FLOOR: f32 = 0.1;
        const AVALANCHE_WARMUP_CYCLES: usize = 500;
        if cycle < AVALANCHE_WARMUP_CYCLES {
            return;
        }
        let median = compute_median(&self.h_norms);
        let threshold = (median * self.threshold_factor).max(NEWBORN_AVALANCHE_FLOOR);

        let in_burst = h_norm > threshold;
        match (self.current_avalanche_start, in_burst) {
            (None, true) => {
                self.current_avalanche_start = Some(cycle);
                self.current_avalanche_peak = h_norm;
            }
            (Some(_), true) => {
                if h_norm > self.current_avalanche_peak {
                    self.current_avalanche_peak = h_norm;
                }
            }
            (Some(start), false) => {
                let av = Avalanche {
                    size: cycle.saturating_sub(start),
                    peak: self.current_avalanche_peak,
                    start_cycle: start,
                };
                self.avalanches.push_back(av);
                if self.avalanches.len() > HISTORY_LEN {
                    self.avalanches.pop_front();
                }
                self.current_avalanche_start = None;
                self.current_avalanche_peak = 0.0;
            }
            (None, false) => {}
        }
    }

    /// Estimate the power-law exponent α from avalanche-size histogram
    /// using log-log linear regression.
    /// Healthy brain: α ≈ -1.5.
    pub fn estimate_alpha(&self) -> Option<f32> {
        if self.avalanches.len() < 20 {
            return None;
        }
        // Build histogram of sizes
        let mut sizes: Vec<usize> = self.avalanches.iter().map(|a| a.size.max(1)).collect();
        sizes.sort_unstable();

        // Counts per size
        let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for &s in &sizes {
            *counts.entry(s).or_insert(0) += 1;
        }

        // Log-log regression: ln(count) = α · ln(size) + b
        let mut log_xs = Vec::new();
        let mut log_ys = Vec::new();
        for (&size, &count) in &counts {
            if size > 0 && count > 0 {
                log_xs.push((size as f32).ln());
                log_ys.push((count as f32).ln());
            }
        }
        if log_xs.len() < 3 {
            return None;
        }
        let n = log_xs.len() as f32;
        let mean_x = log_xs.iter().sum::<f32>() / n;
        let mean_y = log_ys.iter().sum::<f32>() / n;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..log_xs.len() {
            num += (log_xs[i] - mean_x) * (log_ys[i] - mean_y);
            den += (log_xs[i] - mean_x).powi(2);
        }
        if den.abs() < 1e-9 {
            return None;
        }
        Some(num / den)
    }

    pub fn avalanche_count(&self) -> usize {
        self.avalanches.len()
    }
}

impl Default for AvalancheTracker {
    fn default() -> Self {
        Self::new()
    }
}

fn compute_median(samples: &VecDeque<f32>) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f32> = samples.iter().copied().collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted[sorted.len() / 2]
}

// ─── Spectral entropy & forbidden-topology detection ────────────────────────

/// Compute spectral entropy of a vector (its component magnitude distribution).
/// 0 = all energy in one component (suspicious concentration).
/// 1 = uniformly distributed energy.
pub fn spectral_entropy(h: &[f32]) -> f32 {
    if h.is_empty() {
        return 0.0;
    }
    let total: f32 = h.iter().map(|x| x * x).sum();
    if total < 1e-9 {
        return 0.0;
    }
    let mut h_e = 0.0_f32;
    let n = h.len() as f32;
    for &x in h {
        let p = x * x / total;
        if p > 1e-9 {
            h_e -= p * p.ln();
        }
    }
    // Normalize by ln(n) so 1.0 = uniform, 0 = concentrated
    let max_h = n.ln();
    if max_h > 1e-9 {
        h_e / max_h
    } else {
        0.0
    }
}

/// "Forbidden topology" — a topological signature the system has been told
/// represents a destructive pattern. Stored as an eigenvalue range to avoid.
/// In practice these are populated by the `resonance` module from
/// observed attack signatures.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ForbiddenTopology {
    /// Eigenvalue this destructive pattern occupies
    pub center: f32,
    /// Tolerance — how close is "too close"
    pub radius: f32,
    /// Where this signature came from (for telemetry)
    pub source: String,
}

/// Distance from h's dominant eigenvalue (proxy: max abs component) to the
/// nearest forbidden topology. Negative if inside any forbidden zone.
fn nearest_forbidden_distance(h: &[f32], forbidden: &[ForbiddenTopology]) -> Option<(f32, f32)> {
    if h.is_empty() || forbidden.is_empty() {
        return None;
    }
    let dominant: f32 = h.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
    let mut best_dist = f32::MAX;
    let mut nearest_eig = 0.0_f32;
    for f in forbidden {
        let dist = (dominant - f.center).abs() - f.radius;
        if dist < best_dist {
            best_dist = dist;
            nearest_eig = f.center;
        }
    }
    Some((nearest_eig, best_dist))
}

// ─── Main meter ─────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct CriticalityMeter {
    pub avalanches: AvalancheTracker,
    pub forbidden: Vec<ForbiddenTopology>,
    pub last_regime: CriticalityRegime,
    pub regime_count: std::collections::HashMap<String, usize>,
    /// Total cycles where Curie point was breached
    pub curie_breaches: u64,
}

impl CriticalityMeter {
    pub fn new() -> Self {
        Self {
            avalanches: AvalancheTracker::new(),
            forbidden: Vec::new(),
            last_regime: CriticalityRegime::Subcritical,
            regime_count: std::collections::HashMap::new(),
            curie_breaches: 0,
        }
    }

    /// Add a forbidden topology (e.g. learned from another organism's antibody)
    pub fn add_forbidden(&mut self, topology: ForbiddenTopology) {
        self.forbidden.push(topology);
    }

    /// Tick — observe one cycle's h-state and decide regime.
    /// `h` is the cell's hidden-state vector.
    /// Returns the regime; caller should apply `apoptosis_mask` if it's CurieBreach.
    pub fn tick(&mut self, h: &[f32], cycle: usize) -> CriticalityRegime {
        let h_norm: f32 = h.iter().map(|x| x * x).sum::<f32>().sqrt();
        self.avalanches.record(h_norm, cycle);

        // Step 1: check Curie breach FIRST — most urgent
        if let Some((eig, dist)) = nearest_forbidden_distance(h, &self.forbidden) {
            if dist < 0.0 {
                self.curie_breaches += 1;
                let regime = CriticalityRegime::CurieBreach {
                    offending_eigenvalue: eig,
                    forbidden_distance: dist,
                };
                self.record_regime(&regime);
                self.last_regime = regime.clone();
                return regime;
            }
        }

        // Step 2: spectral entropy — extreme concentration is suspicious
        let h_e = spectral_entropy(h);
        if h_e < ENTROPY_FLOOR && self.avalanches.avalanche_count() > 50 {
            // Very concentrated — possibly attractor lock
            // But not a Curie breach yet; just unhealthy supercritical
        }

        // Step 3: avalanche statistics → criticality regime
        let regime = match self.avalanches.estimate_alpha() {
            None => CriticalityRegime::Subcritical, // not enough data yet
            Some(alpha) => {
                let dev = (alpha - HEALTHY_ALPHA).abs();
                if dev < ALPHA_TOLERANCE {
                    CriticalityRegime::Critical
                } else if alpha < HEALTHY_ALPHA - ALPHA_TOLERANCE {
                    CriticalityRegime::Subcritical
                } else {
                    CriticalityRegime::Supercritical
                }
            }
        };
        self.record_regime(&regime);
        self.last_regime = regime.clone();
        regime
    }

    fn record_regime(&mut self, r: &CriticalityRegime) {
        *self.regime_count.entry(r.label().to_string()).or_insert(0) += 1;
    }

    /// Compute apoptosis mask for h: 1.0 where keep, 0.0 where collapse.
    /// Used by caller when CurieBreach detected.
    pub fn apoptosis_mask(&self, h: &[f32]) -> Vec<f32> {
        let mut mask = vec![1.0_f32; h.len()];
        if let CriticalityRegime::CurieBreach {
            offending_eigenvalue,
            ..
        } = &self.last_regime
        {
            let target = *offending_eigenvalue;
            // Zero out components close to the offending eigenvalue
            for (i, &v) in h.iter().enumerate() {
                if (v.abs() - target).abs() < 0.1 {
                    mask[i] = 0.0;
                }
            }
        }
        mask
    }

    /// Manifest — for dashboards and diary entries
    pub fn manifest(&self) -> String {
        let mut s = String::from("=== CRITICALITY METER ===\n");
        s.push_str(&format!("Current regime: {}\n", self.last_regime.label()));
        if let Some(alpha) = self.avalanches.estimate_alpha() {
            s.push_str(&format!(
                "Power-law α: {:.2} (healthy ≈ {:.1})\n",
                alpha, HEALTHY_ALPHA
            ));
        }
        s.push_str(&format!(
            "Avalanches observed: {}\n",
            self.avalanches.avalanche_count()
        ));
        s.push_str(&format!(
            "Curie breaches lifetime: {}\n",
            self.curie_breaches
        ));
        s.push_str(&format!("Forbidden topologies: {}\n", self.forbidden.len()));
        if !self.regime_count.is_empty() {
            s.push_str("Regime distribution:\n");
            let mut entries: Vec<_> = self.regime_count.iter().collect();
            entries.sort_by(|a, b| b.1.cmp(a.1));
            for (regime, count) in entries {
                s.push_str(&format!("  • {}: {}\n", regime, count));
            }
        }
        s
    }
}

impl Default for CriticalityMeter {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_entropy_uniform_is_one() {
        let h = vec![1.0, 1.0, 1.0, 1.0];
        let e = spectral_entropy(&h);
        assert!(e > 0.99, "Uniform should give entropy ≈ 1.0, got {}", e);
    }

    #[test]
    fn spectral_entropy_concentrated_is_zero() {
        let mut h = vec![0.0; 16];
        h[0] = 10.0;
        let e = spectral_entropy(&h);
        assert!(e < 0.05, "Concentrated should give entropy ≈ 0, got {}", e);
    }

    #[test]
    fn avalanche_tracker_records_bursts() {
        // Sprint #31 — test updated to use post-warmup cycles. Original
        // version used cycles 0..150 which now returns early via the
        // newborn-invariant warmup gate (AVALANCHE_WARMUP_CYCLES=500).
        // Shifted to cycles 500..650 to actually exercise the
        // burst-detection code path on a mature tracker.
        let mut t = AvalancheTracker::new();
        // Establish baseline post-warmup
        for c in 500..600 {
            t.record(1.0, c);
        }
        // Burst
        for c in 600..620 {
            t.record(5.0, c);
        }
        // Cool down
        for c in 620..650 {
            t.record(1.0, c);
        }
        assert!(
            t.avalanche_count() >= 1,
            "Should have detected at least 1 avalanche (got {})",
            t.avalanche_count()
        );
    }

    /// Sprint #31 — newborn invariant regression. Avalanche tracker
    /// must NOT generate phantom avalanches before warmup completes.
    /// Take-1 newborn h≈0 caused threshold=median*2.0=0, then any
    /// non-zero h_norm became a "burst", contaminating estimate_alpha.
    #[test]
    fn avalanche_tracker_silent_during_warmup() {
        let mut t = AvalancheTracker::new();
        // Newborn: noisy small h-norms during cycles 0..400
        for c in 0..400 {
            let h_norm = if c % 3 == 0 { 0.001 } else { 0.0 };
            t.record(h_norm, c);
        }
        assert_eq!(
            t.avalanche_count(),
            0,
            "Warmup must produce zero avalanches (got {}) — phantom-newborn pathology",
            t.avalanche_count()
        );
    }

    #[test]
    fn no_forbidden_no_breach() {
        let mut m = CriticalityMeter::new();
        for c in 0..100 {
            let h: Vec<f32> = (0..32).map(|i| ((i + c) as f32 * 0.1).sin()).collect();
            let r = m.tick(&h, c);
            assert!(!matches!(r, CriticalityRegime::CurieBreach { .. }));
        }
    }

    #[test]
    fn forbidden_topology_triggers_breach() {
        let mut m = CriticalityMeter::new();
        m.add_forbidden(ForbiddenTopology {
            center: 5.0,
            radius: 0.5,
            source: "test_attack".into(),
        });
        // Inputs landing in the forbidden zone
        let h = vec![5.0_f32, 0.1, 0.1, 0.1];
        let r = m.tick(&h, 0);
        assert!(
            matches!(r, CriticalityRegime::CurieBreach { .. }),
            "Expected CurieBreach, got {:?}",
            r
        );
    }

    #[test]
    fn apoptosis_mask_zeros_offending_components() {
        let mut m = CriticalityMeter::new();
        m.add_forbidden(ForbiddenTopology {
            center: 3.0,
            radius: 0.2,
            source: "x".into(),
        });
        let h = vec![3.0_f32, 0.1, 3.05, 0.05];
        m.tick(&h, 0);
        let mask = m.apoptosis_mask(&h);
        // Components at ~3.0 should be zeroed
        assert_eq!(mask[0], 0.0);
        assert_eq!(mask[2], 0.0);
        // Others should remain
        assert!(mask[1] > 0.5);
        assert!(mask[3] > 0.5);
    }

    #[test]
    fn alpha_estimate_returns_none_with_few_data() {
        let t = AvalancheTracker::new();
        assert!(t.estimate_alpha().is_none());
    }

    #[test]
    fn regime_recorded_in_count() {
        let mut m = CriticalityMeter::new();
        for c in 0..50 {
            let h = vec![0.1; 16];
            m.tick(&h, c);
        }
        assert!(!m.regime_count.is_empty());
    }

    #[test]
    fn freshly_initialised_h_does_not_death_spiral() {
        // Regression: at cycle 4 launch we discovered seed antibody
        // `death_silence` (center=0.0, radius=0.05) made fresh organisms
        // (h initialised to zeros) trigger Curie breach every cycle.
        // apoptosis_mask zeroed all components within 0.1 of zero (i.e.
        // everything, since h was already near zero) — h stayed at zero,
        // breach fired forever. Death spiral.
        //
        // This test pins the contract: with a fresh CriticalityMeter
        // (no antibodies), an h vector that is mostly-zero (typical
        // newborn state) MUST NOT produce CurieBreach. If a future
        // commit re-adds aggressive seed antibodies, this test breaks.
        let mut m = CriticalityMeter::new();
        let h_zero = vec![0.0_f32; 64];
        let r = m.tick(&h_zero, 0);
        assert!(
            !matches!(r, CriticalityRegime::CurieBreach { .. }),
            "fresh organism with zero h should not breach (got {:?})",
            r
        );

        // Even with the previously-removed seed antibodies that
        // CAUSED the death spiral, organism state must be initialised
        // to something where Curie does NOT fire if the meter ever
        // imports them again. Dominant abs of freshly-warming h is
        // typically ~0.001-0.01 right after first forward.
        let h_tiny = vec![0.001_f32; 64];
        let r2 = m.tick(&h_tiny, 1);
        assert!(
            !matches!(r2, CriticalityRegime::CurieBreach { .. }),
            "tiny h should not breach (got {:?})",
            r2
        );
    }

    #[test]
    fn apoptosis_with_zero_target_does_not_zero_active_components() {
        // Companion regression: if a death_silence antibody at
        // center=0.0 IS installed (e.g. learned from another organism's
        // observed pattern), apoptosis_mask should NOT zero out an
        // organism's active high-magnitude components. The mask kills
        // components within 0.1 of the offending eigenvalue. With
        // target=0.0 it kills small components but should LEAVE big
        // ones alone.
        let mut m = CriticalityMeter::new();
        m.add_forbidden(ForbiddenTopology {
            center: 0.0,
            radius: 0.05,
            source: "test:death_silence".into(),
        });
        // Mostly-zero h with one strong component — should not be
        // entirely silenced by mask.
        let h = vec![0.0_f32, 0.0, 0.5, 0.0, 0.0];
        m.tick(&h, 0);
        let mask = m.apoptosis_mask(&h);
        assert_eq!(
            mask[2], 1.0,
            "active component at 0.5 should NOT be zeroed by death_silence apoptosis"
        );
    }

    #[test]
    fn manifest_renders() {
        let mut m = CriticalityMeter::new();
        let h = vec![0.5; 8];
        m.tick(&h, 0);
        let mn = m.manifest();
        assert!(mn.contains("CRITICALITY METER"));
        assert!(mn.contains("Current regime"));
    }

    #[test]
    fn curie_breach_increments_lifetime_counter() {
        let mut m = CriticalityMeter::new();
        m.add_forbidden(ForbiddenTopology {
            center: 2.0,
            radius: 0.3,
            source: "x".into(),
        });
        for _ in 0..5 {
            m.tick(&vec![2.0, 0.1], 0);
        }
        assert_eq!(m.curie_breaches, 5);
    }

    #[test]
    fn distance_negative_means_inside_forbidden() {
        let h = vec![5.0, 0.1];
        let forb = vec![ForbiddenTopology {
            center: 5.0,
            radius: 0.5,
            source: "x".into(),
        }];
        let (_, dist) = nearest_forbidden_distance(&h, &forb).unwrap();
        assert!(dist < 0.0);
    }

    #[test]
    fn distance_positive_means_safe() {
        let h = vec![10.0, 0.1];
        let forb = vec![ForbiddenTopology {
            center: 5.0,
            radius: 0.5,
            source: "x".into(),
        }];
        let (_, dist) = nearest_forbidden_distance(&h, &forb).unwrap();
        assert!(dist > 0.0);
    }
}
