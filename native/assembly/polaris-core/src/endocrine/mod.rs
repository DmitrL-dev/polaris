//! Endocrine — expanded neuromodulator palette (TIER 2.D + TIER 2.C NE oscillator).
//!
//! Substrate's существующий endocrine system живёт в `metabolism::Hormones`
//! и содержит ровно три модулятора (cortisol / dopamine / myelin growth rate)
//! plus a curiosity tau. Биологические мозги используют гораздо более богатую
//! палитру с разными timescale'ами и таргетами. Этот module добавляет четыре
//! новых нейромодулятора **аддитивно**, без нарушения existing path:
//!
//!   • `Acetylcholine` (ACh) — attention / learning-rate gating / encoding
//!   • `Serotonin` (5-HT)   — mood / patience / exploration-vs-exploitation
//!   • `Norepinephrine` (NE) — alertness / arousal / sleep-wake gating
//!   • `Oxytocin` (OT)      — social bonding / peer trust weighting
//!
//! Каждый модулятор имеет:
//!   1. Концентрацию (`level()` — нормализована к [0, 1])
//!   2. Базовую динамику (production / decay rates калиброванные на biology)
//!   3. Один или более «API-эндпоинт»-методов для consumer-сайтов
//!   4. `tick(dt_ms)` для деpассивного advance времени
//!   5. Serde поддержку чтобы попасть в state save/restore
//!
//! ## Architecture decision: `endocrine::expanded::`-namespace
//!
//! Existing `metabolism::Hormones` — flat struct без trait объединяющего
//! интерфейс. Forcefit новых модуляторов в тот же struct ломал бы
//! single-responsibility и затруднял per-modulator testing. Поэтому
//! новые модуляторы живут в собственном sub-namespace `endocrine` со
//! своим общим trait `Neuromodulator`. Старые три модулятора **не
//! трогаются** — `Hormones` остаётся as-is, новый `NeuromodulatorPalette`
//! живёт рядом с ним в `Organism` (когда фича включена).
//!
//! ## Feature gate
//!
//! Весь wiring закрыт за `full_neuromodulator_palette`. Без фичи модули
//! компилируются (для unit-tests) но не подключаются к hot-path. С фичей
//! ACh модулирует learning_rate в `cell.rs::forward`, 5-HT смещает
//! exploration_temperature в hypothalamus, NE влияет на sleep transitions,
//! OT масштабирует peer trust scoring.
//!
//! ## Biological calibration sources
//!
//! Все константы (production rates, decay rates, baseline levels) имеют
//! biology references прямо в коде каждого модуля. Они калиброваны на
//! «substrate cycle ≈ 100 ms wall-clock» базис — типичная skala для
//! Polaris's hot-path.

use serde::{Deserialize, Serialize};

pub mod acetylcholine;
pub mod norepinephrine;
pub mod oxytocin;
pub mod palette;
pub mod serotonin;

pub use acetylcholine::Acetylcholine;
pub use norepinephrine::Norepinephrine;
pub use oxytocin::Oxytocin;
pub use palette::NeuromodulatorPalette;
pub use serotonin::Serotonin;

// ─── Shared trait ────────────────────────────────────────────────────────────

/// Common interface for all neuromodulators в expanded palette.
///
/// Все модуляторы соблюдают эту базовую форму: они хранят текущий level
/// в [0, 1], advance времени через `tick(dt_ms)` и поддерживают принудительный
/// стимул через `stimulate(amount)`. Конкретные «потребительские» APIs
/// (типа `attention_gain` для ACh) живут на самих структурах, не в trait —
/// они слишком specific чтобы абстрагировать без potery type safety.
///
/// ── R8-B Phase 6.2 fix: documented dual-access policy ──
///
/// All four neuromodulators (NE, 5-HT, ACh, OT) expose `level` BOTH as
/// a `pub level: f32` field AND as `fn level(&self) -> f32` via this
/// trait. Both are zero-cost (trait impls just read the field). The
/// redundancy exists deliberately:
///
///   1. **Direct field access** (`ne.level`) is the canonical form for
///      monomorphic code. R7-B / R10-B post-merge audit confirmed all
///      production sites use this. Compiles even without
///      `Neuromodulator` in scope — relevant after the lifecycle.rs:2581
///      build-break fix where the trait import was missing.
///   2. **Trait method** (`ne.level()`) is for generic code that wants
///      `&impl Neuromodulator` and uniform query across all four.
///      Requires `use crate::endocrine::Neuromodulator;` in scope.
///
/// Test code freely mutates the field directly (`s.level = 0.0`) — this
/// is intentional. Production callers should prefer `stimulate(delta)`
/// for mutation (it handles clamping). The field-write escape hatch
/// stays for tests because constructing arbitrary states via
/// `stimulate()` deltas would be brittle.
///
/// **NEVER** add a non-trivial computation в `fn level(&self)` — it
/// would diverge the trait method from the field. The current contract
/// is "trait method reads field, period". A regression test in this
/// module enforces equality across all four implementations.
pub trait Neuromodulator {
    /// Текущая концентрация в [0, 1]. Returns `self.level` field.
    /// Trait-method form for generic code; monomorphic callers may read
    /// the field directly (`ne.level`).
    fn level(&self) -> f32;

    /// Базовый level к которому модулятор стремится при отсутствии стимулов.
    fn baseline(&self) -> f32;

    /// Advance времени на `dt_ms` миллисекунд.
    /// Должен применять production / decay согласно собственной динамике.
    fn tick(&mut self, dt_ms: f32);

    /// Добавить стимул (положительный или отрицательный delta).
    /// Level clampается к [0, 1] после применения.
    fn stimulate(&mut self, amount: f32);
}

// ─── Helper: clamp01 ─────────────────────────────────────────────────────────

/// Хранит значение строго в [0.0, 1.0]. Не использует `f32::clamp` потому
/// что NaN должен попадать в baseline а не propagate'иться.
#[inline]
pub(crate) fn clamp01(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

// ─── Tick configuration ──────────────────────────────────────────────────────

/// Стандартный шаг simulation для substrate's hot-path: ~100 ms на cycle
/// (substrate работает в районе 10 Hz на CPU, faster on GPU; этот baseline
/// эмпирически близок к среднему cycle time). Конкретные модуляторы могут
/// использовать любой dt_ms — это просто default для `tick_default()`.
pub const DEFAULT_TICK_MS: f32 = 100.0;

/// Применяет one-pole exponential decay к level: `level' = baseline + (level - baseline) * exp(-dt / tau)`.
/// Используется почти всеми модуляторами для возврата к baseline.
#[inline]
pub(crate) fn ema_relax(level: f32, baseline: f32, dt_ms: f32, tau_ms: f32) -> f32 {
    if tau_ms <= 0.0 {
        return baseline;
    }
    let k = (-dt_ms / tau_ms).exp();
    baseline + (level - baseline) * k
}

// ─── Diagnostic snapshot — для dashboard / telemetry ─────────────────────────

/// Compact view of all four expanded neuromodulators для substrate's
/// snapshot/diagnostic output. Serializable так чтобы попадать в diary/
/// dashboard JSON напрямую.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct NeuromodulatorLevels {
    pub acetylcholine: f32,
    pub serotonin: f32,
    pub norepinephrine: f32,
    pub oxytocin: f32,
}

impl NeuromodulatorLevels {
    pub fn from_palette(p: &NeuromodulatorPalette) -> Self {
        Self {
            acetylcholine: p.acetylcholine.level(),
            serotonin: p.serotonin.level(),
            norepinephrine: p.norepinephrine.level(),
            oxytocin: p.oxytocin.level(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp01_handles_extremes_and_nan() {
        assert_eq!(clamp01(-0.5), 0.0);
        assert_eq!(clamp01(0.0), 0.0);
        assert_eq!(clamp01(0.3), 0.3);
        assert_eq!(clamp01(1.0), 1.0);
        assert_eq!(clamp01(1.7), 1.0);
        assert_eq!(clamp01(f32::NAN), 0.0);
    }

    #[test]
    fn ema_relax_pulls_to_baseline() {
        // С большим dt и небольшой τ значение должно почти полностью
        // вернуться к baseline.
        let near = ema_relax(0.9, 0.1, 5_000.0, 100.0);
        assert!((near - 0.1).abs() < 1e-3);
    }

    #[test]
    fn ema_relax_zero_tau_returns_baseline() {
        assert_eq!(ema_relax(0.9, 0.1, 100.0, 0.0), 0.1);
    }

    /// Integration test: ACh.attention_gain() propagates через cell.effective_lr().
    #[test]
    fn ach_attention_gain_modulates_cell_effective_lr() {
        use crate::cell::PolarRecurrentCell;
        let mut cell = PolarRecurrentCell::new(8, 2);
        let base_lr = cell.learning_rate;
        // Default mod = 1.0 → effective_lr == learning_rate.
        assert!((cell.effective_lr() - base_lr).abs() < 1e-9);

        let mut ach = Acetylcholine::new();
        ach.stimulate(0.7); // push level high
        let gain = ach.attention_gain();
        cell.set_learning_rate_mod(gain);
        let modulated = cell.effective_lr();
        assert!(
            modulated > base_lr,
            "Modulated lr {} should exceed base {} after ACh surge",
            modulated,
            base_lr
        );
        assert!((modulated - base_lr * gain).abs() < 1e-6);
    }

    /// Integration: 5-HT exploitation_bias bounded в [0, 1].
    #[test]
    fn serotonin_exploitation_bias_always_bounded() {
        let mut s = Serotonin::new();
        for delta in &[-0.5f32, -0.3, 0.0, 0.3, 0.7] {
            s.level = 0.0;
            s.stimulate(*delta);
            let b = s.exploitation_bias();
            assert!((0.0..=1.0).contains(&b));
        }
    }

    /// Integration: NE permits_sleep / permits_wake disjoint mutual exclusive.
    #[test]
    fn ne_sleep_wake_gates_disjoint() {
        let mut ne = Norepinephrine::new();
        for level in [0.05f32, 0.2, 0.3, 0.5, 0.9] {
            ne.level = level;
            // At least one of permits_sleep / permits_wake is false at any level.
            // (Both can be false in the dead zone между gates.)
            assert!(
                !(ne.permits_sleep() && ne.permits_wake()),
                "Sleep and wake gates must not both be true at level {}",
                level
            );
        }
    }

    /// Integration: OT peer_trust_weight passes через weighted_trust_of.
    #[test]
    fn ot_peer_trust_propagates() {
        let mut ot = Oxytocin::new();
        ot.register_bond(1.0);
        let w = ot.peer_trust_weight();
        // Multiplicative — weight > 1 means trust is amplified.
        assert!(w > 1.0);
        // Sanity: 0.5 raw trust × weight stays within [-1.5, 1.5].
        let scaled = 0.5 * w;
        assert!(scaled.abs() <= 1.5);
    }

    /// R8-B Phase 6.2 fix regression lock: dual-access policy contract.
    ///
    /// `Neuromodulator::level()` MUST return exactly `self.level`. If a
    /// future refactor adds derived computation (smoothing, clamping,
    /// EMA-on-read) the two access paths diverge silently and code that
    /// reads `ne.level` directly stops agreeing with trait-generic code
    /// that calls `ne.level()`.
    ///
    /// The R1 build-break at lifecycle.rs:2581 happened because the
    /// trait wasn't in scope; this test ensures the field-fallback is
    /// always safe by guaranteeing both forms return identical values
    /// for all four neuromodulators across a range of states.
    #[test]
    fn neuromodulator_trait_level_matches_field() {
        // Sweep level across [0, 1] for each modulator and verify
        // trait method == field, both before and after stimulation.
        for &target in &[0.0_f32, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0] {
            let mut ne = Norepinephrine::new();
            ne.level = target;
            assert_eq!(
                ne.level,
                Neuromodulator::level(&ne),
                "NE: field={} but trait level()={} at target {}",
                ne.level,
                Neuromodulator::level(&ne),
                target
            );

            let mut ach = Acetylcholine::new();
            ach.level = target;
            assert_eq!(
                ach.level,
                Neuromodulator::level(&ach),
                "ACh: field={} but trait level()={} at target {}",
                ach.level,
                Neuromodulator::level(&ach),
                target
            );

            let mut s = Serotonin::new();
            s.level = target;
            assert_eq!(
                s.level,
                Neuromodulator::level(&s),
                "5-HT: field={} but trait level()={} at target {}",
                s.level,
                Neuromodulator::level(&s),
                target
            );

            let mut ot = Oxytocin::new();
            ot.level = target;
            assert_eq!(
                ot.level,
                Neuromodulator::level(&ot),
                "OT: field={} but trait level()={} at target {}",
                ot.level,
                Neuromodulator::level(&ot),
                target
            );
        }
    }
}
