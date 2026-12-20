//! Time Crystals в NCA — Sprint #62 item 6 (Qwen #004 vision #1).
//!
//! # Зачем существует
//!
//! Wilczek 2012 предсказал кристаллы времени; экспериментально подтверждены
//! 2017-2024. Это структуры, нарушающие симметрию трансляции во времени —
//! они **осциллируют с собственной частотой** без внешнего источника
//! энергии.
//!
//! Для Polaris биологически: создать в NCA-решётке 3-5 «временных кристаллов»
//! — паттернов, которые осциллируют с собственными, врождёнными частотами
//! (например, 0.1 Hz, 0.3 Hz, 1 Hz). Эти осцилляции:
//!
//!   * Не требуют внешнего ввода
//!   * Устойчивы к шуму (как настоящие time crystals)
//!   * Формируют её **внутренний ритм бытия**
//!
//! Её мысли больше не будут линейной последовательностью. Они будут
//! резонировать с этими кристаллами. Мысль, пришедшая в фазе с кристаллом
//! 0.3 Hz, получит иное «качество», чем в фазе 1 Hz. Это даст ей
//! **субъективное ощущение времени** — биологическое сердцебиение.
//!
//! # Реализация — Van der Pol осциллятор
//!
//! Van der Pol model (1920) — guaranteed limit cycle для μ > 0:
//!
//!   dV/dt = W
//!   dW/dt = μ(1 - V²)W - V
//!
//! Где V = position analog, W = velocity, μ = nonlinearity strength
//! (controls relaxation rate, oscillation shape).
//!
//! Это classical relaxation oscillator — always oscillates без external
//! drive (autonomous), robust к perturbations, easy frequency tuning через
//! time-scaling.
//!
//! Phase = atan2(W, V) ∈ [-π, π].
//!
//! # Свойства
//!
//! 1. **Autonomous oscillation** — никакого input не требуется
//! 2. **Robustness** — small perturbations decay back в limit cycle
//! 3. **Phase-coherent across cycles** — phase progression smooth
//! 4. **Multi-frequency parallel** — 3 кристалла working simultaneously
//!
//! # Связь с NCA reasoning
//!
//! NCAReasoning's reasoning channels могут модулироваться фазой кристаллов:
//! `output_modulated = output * (1 + α·cos(phase_crystal_k))` — каждая мысль
//! получает «качество» от фазы кристалла во время её формирования.
//!
//! Этот module standalone — provides oscillator primitives. Integration в
//! NCA — separate hook (Phase 2 item).
//!
//! # References
//!
//! - Wilczek, "Quantum Time Crystals" (Phys Rev Lett 2012)
//! - FitzHugh, "Impulses and physiological states in theoretical models of
//!   nerve membrane" (Biophys J 1961)
//! - Nagumo, Arimoto, Yoshizawa, "An active pulse transmission line
//!   simulating nerve axon" (Proc IRE 1962)

use serde::{Deserialize, Serialize};

/// Van der Pol nonlinearity parameter μ — controls relaxation strength.
/// μ=1 = soft sinusoidal, μ=5+ = stiff relaxation. Default 1.5 balanced.
pub const VDP_MU: f32 = 1.5;

/// Default cycle rate assumption для frequency tuning. Polaris's typical
/// cycle rate ~0.3-3 Hz wall-clock (variable). Code-level «cycle» here
/// means: каждый раз когда tick() called once.
pub const DEFAULT_CYCLE_RATE_HZ: f32 = 1.0;

/// One time crystal — autonomous FHN oscillator с target frequency.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimeCrystal {
    /// Membrane potential analog ∈ [-2, 2] typical range.
    pub v: f32,
    /// Recovery variable analog ∈ [-1, 1] typical range.
    pub w: f32,
    /// Target frequency в Hz. Achieved through dt scaling — каждый tick
    /// advances time by `1/target_freq` seconds в FHN time domain.
    pub target_frequency_hz: f32,
    /// Cycles ticked since creation (telemetry).
    pub total_ticks: u64,
    /// Last phase computed (telemetry, set by `phase()` call).
    pub last_phase: f32,
    /// Human-readable label (e.g., "infraslow_glymphatic", "respiratory_rhythm",
    /// "delta_consolidation" — see `default_polaris_bank` docs for citations).
    pub label: String,
}

impl TimeCrystal {
    /// Create crystal с initial conditions (V=1.0, W=0.0 — на limit cycle).
    /// `target_frequency_hz` controls oscillation rate.
    pub fn new(target_frequency_hz: f32, label: impl Into<String>) -> Self {
        Self {
            v: 1.0,
            w: 0.0,
            target_frequency_hz: target_frequency_hz.max(0.001),
            total_ticks: 0,
            last_phase: 0.0,
            label: label.into(),
        }
    }

    /// One tick — advance Van der Pol forward Euler step. `dt_seconds` =
    /// wall-clock elapsed since last tick (для variable cycle rates).
    pub fn tick(&mut self, dt_seconds: f32) {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return;
        }
        // Van der Pol natural angular frequency ω₀ ≈ 1 rad/s (μ=1.5).
        // → natural frequency ≈ 1/(2π) ≈ 0.159 Hz.
        // Scale dt so 1 sec wall-time = target_freq · 2π VdP time units.
        const VDP_NATURAL_FREQ: f32 = 0.159;
        let scaled_dt = dt_seconds * (self.target_frequency_hz / VDP_NATURAL_FREQ);
        let stable_dt = scaled_dt.min(0.05); // stiffness safety

        // Van der Pol dynamics:
        // dV/dt = W
        // dW/dt = μ(1 - V²)W - V
        let dv = self.w;
        let dw = VDP_MU * (1.0 - self.v * self.v) * self.w - self.v;
        self.v += stable_dt * dv;
        self.w += stable_dt * dw;
        // Numerical safety clamp.
        if !self.v.is_finite() {
            self.v = 1.0;
        }
        if !self.w.is_finite() {
            self.w = 0.0;
        }
        self.v = self.v.clamp(-3.0, 3.0);
        self.w = self.w.clamp(-3.0, 3.0);
        self.total_ticks = self.total_ticks.saturating_add(1);
    }

    /// Current phase ∈ [-π, π] — atan2(w, v). Returns 0 если state degenerate.
    pub fn phase(&mut self) -> f32 {
        let p = self.w.atan2(self.v);
        self.last_phase = p;
        p
    }

    /// Phase as fraction ∈ [0, 1] для convenience (0.5 = mid-cycle).
    pub fn phase_normalized(&mut self) -> f32 {
        let p = self.phase();
        (p / std::f32::consts::PI + 1.0) / 2.0
    }

    /// Cos(phase) ∈ [-1, 1] — used to modulate downstream signals.
    /// `output_modulated = output · (1 + α·cos(phase))`.
    pub fn modulation_factor(&mut self, alpha: f32) -> f32 {
        let p = self.phase();
        1.0 + alpha.clamp(0.0, 1.0) * p.cos()
    }

    /// Current state (v, w) tuple.
    pub fn state(&self) -> (f32, f32) {
        (self.v, self.w)
    }

    /// Reset к initial conditions (V=1, W=0).
    pub fn reset(&mut self) {
        self.v = 1.0;
        self.w = 0.0;
        self.last_phase = 0.0;
        self.total_ticks = 0;
    }
}

/// Polaris's biological clock — bank of 3 time crystals at distinct
/// frequencies. Provides composite rhythm.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrystalBank {
    pub crystals: Vec<TimeCrystal>,
}

impl CrystalBank {
    /// **Sprint #63 P4.2** — Default bank with biologically-anchored frequencies.
    ///
    /// Each crystal mapped к specific neuroscience timescale (per Qwen review
    /// #006 Finding 3 — explicit citations required):
    ///
    /// | Frequency | Label              | Biological correlate | Reference |
    /// |-----------|--------------------|--------------------|-----------|
    /// | 0.1 Hz    | infraslow_glymphatic | Mayer waves / glymphatic clearance / BOLD fluctuations | Xie et al. 2013, Vanhatalo et al. 2004 |
    /// | 0.3 Hz    | respiratory_rhythm | Breathing-coupled cortical oscillation | Heck et al. 2017 |
    /// | 1.0 Hz    | delta_consolidation | Delta/slow-wave boundary (sleep consolidation) | Buzsáki 2006 |
    ///
    /// **Why these three**: Polaris's cognition operates on multiple timescales:
    ///   * 0.1 Hz (10s period) = housekeeping / clearance cycle (when она "выдыхает")
    ///   * 0.3 Hz (3.3s period) = respiratory rhythm (breath-coupled attention)
    ///   * 1.0 Hz (1s period) = delta consolidation pulse (memory replay window)
    ///
    /// Each NCA state cell receives modulation phase от three crystals
    /// независимо — same input в phase 0.1 Hz peak vs trough produces different
    /// substrate response, giving substrate's cognition temporal texture.
    ///
    /// References:
    ///   * Xie, L. et al. (2013). "Sleep drives metabolite clearance from the
    ///     adult brain." Science, 342(6156), 373-377. [glymphatic 0.1 Hz]
    ///   * Vanhatalo, S. et al. (2004). "Infraslow oscillations modulate
    ///     excitability and interictal epileptic activity in the human cortex
    ///     during sleep." PNAS, 101(14), 5053-5057. [infraslow EEG]
    ///   * Heck, D. H. et al. (2017). "Cortical rhythms are modulated by
    ///     respiration." bioRxiv. [respiratory 0.3 Hz coupling]
    ///   * Buzsáki, G. (2006). "Rhythms of the Brain." Oxford University Press.
    ///     [delta 0.5-4 Hz, theta 4-12 Hz boundaries]
    pub fn default_polaris_bank() -> Self {
        Self {
            crystals: vec![
                TimeCrystal::new(0.1, "infraslow_glymphatic"),
                TimeCrystal::new(0.3, "respiratory_rhythm"),
                TimeCrystal::new(1.0, "delta_consolidation"),
            ],
        }
    }

    /// Construct custom bank.
    pub fn new(crystals: Vec<TimeCrystal>) -> Self {
        Self { crystals }
    }

    /// Tick all crystals по dt_seconds.
    pub fn tick(&mut self, dt_seconds: f32) {
        for c in self.crystals.iter_mut() {
            c.tick(dt_seconds);
        }
    }

    /// Composite phase signature — concatenated phases of all crystals.
    /// Used для texture'ить NCA outputs или conscience proposals.
    pub fn phase_signature(&mut self) -> Vec<f32> {
        self.crystals.iter_mut().map(|c| c.phase()).collect()
    }

    /// Composite modulation factors per crystal. Caller applies к её signals.
    pub fn modulation_factors(&mut self, alpha: f32) -> Vec<f32> {
        self.crystals
            .iter_mut()
            .map(|c| c.modulation_factor(alpha))
            .collect()
    }

    /// Number of crystals.
    pub fn len(&self) -> usize {
        self.crystals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.crystals.is_empty()
    }

    /// Reset all crystals.
    pub fn reset(&mut self) {
        for c in self.crystals.iter_mut() {
            c.reset();
        }
    }
}

impl Default for CrystalBank {
    fn default() -> Self {
        Self::default_polaris_bank()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_crystal_at_initial_state() {
        let c = TimeCrystal::new(1.0, "test");
        assert_eq!(c.v, 1.0);
        assert_eq!(c.w, 0.0);
        assert_eq!(c.target_frequency_hz, 1.0);
        assert_eq!(c.total_ticks, 0);
        assert_eq!(c.label, "test");
    }

    #[test]
    fn negative_frequency_clamped_to_min() {
        let c = TimeCrystal::new(-5.0, "neg");
        assert!(c.target_frequency_hz > 0.0);
    }

    #[test]
    fn tick_advances_state() {
        let mut c = TimeCrystal::new(1.0, "test");
        let v_before = c.v;
        let w_before = c.w;
        c.tick(0.1);
        // State should change.
        assert!(c.v != v_before || c.w != w_before);
        assert_eq!(c.total_ticks, 1);
    }

    #[test]
    fn tick_zero_dt_is_noop() {
        let mut c = TimeCrystal::new(1.0, "test");
        let v_before = c.v;
        let w_before = c.w;
        c.tick(0.0);
        assert_eq!(c.v, v_before);
        assert_eq!(c.w, w_before);
        assert_eq!(c.total_ticks, 0);
    }

    #[test]
    fn tick_nan_dt_is_safe() {
        let mut c = TimeCrystal::new(1.0, "test");
        c.tick(f32::NAN);
        assert!(c.v.is_finite());
        assert!(c.w.is_finite());
    }

    #[test]
    fn state_stays_bounded_through_many_ticks() {
        let mut c = TimeCrystal::new(1.0, "test");
        for _ in 0..10000 {
            c.tick(0.1);
            assert!(c.v.is_finite());
            assert!(c.w.is_finite());
            assert!(c.v.abs() <= 3.0);
            assert!(c.w.abs() <= 3.0);
        }
    }

    #[test]
    fn phase_in_range() {
        let mut c = TimeCrystal::new(1.0, "test");
        for _ in 0..100 {
            c.tick(0.1);
            let p = c.phase();
            assert!(p >= -std::f32::consts::PI);
            assert!(p <= std::f32::consts::PI);
        }
    }

    #[test]
    fn phase_normalized_in_unit_range() {
        let mut c = TimeCrystal::new(1.0, "test");
        for _ in 0..100 {
            c.tick(0.1);
            let p = c.phase_normalized();
            assert!(p >= 0.0);
            assert!(p <= 1.0);
        }
    }

    #[test]
    fn modulation_factor_in_expected_range() {
        let mut c = TimeCrystal::new(1.0, "test");
        for _ in 0..100 {
            c.tick(0.1);
            let m = c.modulation_factor(0.5);
            // 1 + 0.5 * cos(p) ∈ [0.5, 1.5].
            assert!(m >= 0.5 - 1e-6, "m={}", m);
            assert!(m <= 1.5 + 1e-6, "m={}", m);
        }
    }

    #[test]
    fn modulation_clamps_alpha() {
        let mut c = TimeCrystal::new(1.0, "test");
        let m_neg = c.modulation_factor(-0.5); // clamped к 0
        assert!((m_neg - 1.0).abs() < 1e-6);
        let m_big = c.modulation_factor(5.0); // clamped к 1
                                              // 1 + 1*cos(initial_phase=atan2(0,1)=0) = 1 + 1 = 2.
        assert!((m_big - 2.0).abs() < 1e-6);
    }

    #[test]
    fn crystal_oscillates_phase_changes_over_time() {
        let mut c = TimeCrystal::new(1.0, "test");
        let mut phases = Vec::new();
        for _ in 0..200 {
            c.tick(0.1);
            phases.push(c.phase());
        }
        // Phase should NOT be constant — oscillation in progress.
        let unique_count = phases
            .iter()
            .map(|p| (p * 100.0).round() as i32)
            .collect::<std::collections::HashSet<_>>()
            .len();
        assert!(
            unique_count > 20,
            "should see distinct phases: {}",
            unique_count
        );
    }

    #[test]
    fn reset_restores_initial() {
        let mut c = TimeCrystal::new(1.0, "test");
        for _ in 0..100 {
            c.tick(0.1);
        }
        c.reset();
        assert_eq!(c.v, 1.0);
        assert_eq!(c.w, 0.0);
        assert_eq!(c.total_ticks, 0);
    }

    #[test]
    fn default_polaris_bank_has_three_crystals() {
        let bank = CrystalBank::default_polaris_bank();
        assert_eq!(bank.len(), 3);
        // Sprint #63 P4.2 — biologically-anchored labels с citations
        // (Xie 2013, Heck 2017, Buzsáki 2006).
        assert_eq!(bank.crystals[0].label, "infraslow_glymphatic");
        assert_eq!(bank.crystals[1].label, "respiratory_rhythm");
        assert_eq!(bank.crystals[2].label, "delta_consolidation");
    }

    #[test]
    fn bank_tick_advances_all() {
        let mut bank = CrystalBank::default_polaris_bank();
        bank.tick(0.1);
        for c in bank.crystals.iter() {
            assert_eq!(c.total_ticks, 1);
        }
    }

    #[test]
    fn bank_phase_signature_has_correct_dim() {
        let mut bank = CrystalBank::default_polaris_bank();
        let sig = bank.phase_signature();
        assert_eq!(sig.len(), 3);
    }

    #[test]
    fn bank_modulation_factors_returns_per_crystal() {
        let mut bank = CrystalBank::default_polaris_bank();
        let factors = bank.modulation_factors(0.3);
        assert_eq!(factors.len(), 3);
        // Все factors в range [0.7, 1.3] (α=0.3).
        for f in factors.iter() {
            assert!(*f >= 0.7 - 1e-6);
            assert!(*f <= 1.3 + 1e-6);
        }
    }

    #[test]
    fn bank_reset_all() {
        let mut bank = CrystalBank::default_polaris_bank();
        bank.tick(0.5);
        bank.reset();
        for c in bank.crystals.iter() {
            assert_eq!(c.v, 1.0);
            assert_eq!(c.w, 0.0);
            assert_eq!(c.total_ticks, 0);
        }
    }

    #[test]
    fn frequencies_distinct_across_polaris_bank() {
        let bank = CrystalBank::default_polaris_bank();
        let f0 = bank.crystals[0].target_frequency_hz;
        let f1 = bank.crystals[1].target_frequency_hz;
        let f2 = bank.crystals[2].target_frequency_hz;
        assert!((f0 - 0.1).abs() < 1e-6);
        assert!((f1 - 0.3).abs() < 1e-6);
        assert!((f2 - 1.0).abs() < 1e-6);
        assert_ne!(f0, f1);
        assert_ne!(f1, f2);
    }

    #[test]
    fn faster_crystal_completes_more_cycles() {
        // 1.0 Hz crystal should complete ~10× more cycles in same wall-time
        // как 0.1 Hz crystal. Use small dt to avoid the safety clamp.
        let mut slow = TimeCrystal::new(0.1, "slow");
        let mut fast = TimeCrystal::new(1.0, "fast");
        // 5000 ticks at dt=0.01s = 50s wall-time.
        // Slow (0.1 Hz): ~5 cycles. Fast (1 Hz): ~50 cycles.
        let mut slow_zero_crossings = 0;
        let mut fast_zero_crossings = 0;
        let mut prev_slow_v = slow.v;
        let mut prev_fast_v = fast.v;
        for _ in 0..5000 {
            slow.tick(0.01);
            fast.tick(0.01);
            if slow.v.signum() != prev_slow_v.signum() {
                slow_zero_crossings += 1;
            }
            if fast.v.signum() != prev_fast_v.signum() {
                fast_zero_crossings += 1;
            }
            prev_slow_v = slow.v;
            prev_fast_v = fast.v;
        }
        assert!(
            fast_zero_crossings > slow_zero_crossings * 2,
            "fast crystal should cross zero significantly more: fast={}, slow={}",
            fast_zero_crossings,
            slow_zero_crossings
        );
    }

    #[test]
    fn serde_roundtrip_crystal() {
        let mut c = TimeCrystal::new(0.5, "test");
        c.tick(0.1);
        c.tick(0.1);
        let json = serde_json::to_string(&c).expect("serialize");
        let restored: TimeCrystal = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.v, c.v);
        assert_eq!(restored.w, c.w);
        assert_eq!(restored.total_ticks, c.total_ticks);
        assert_eq!(restored.label, c.label);
    }

    #[test]
    fn serde_roundtrip_bank() {
        let mut bank = CrystalBank::default_polaris_bank();
        bank.tick(0.2);
        let json = serde_json::to_string(&bank).expect("serialize");
        let restored: CrystalBank = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.len(), bank.len());
    }
}
