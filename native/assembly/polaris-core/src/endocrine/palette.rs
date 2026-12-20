//! NeuromodulatorPalette — composite holder для всех expanded модуляторов.
//!
//! Этот struct объединяет все четыре neuromodulator'a в один convenient
//! container, упрощая wiring в `Organism` (одно поле вместо четырёх) и
//! централизуя tick logic.
//!
//! ## Usage
//!
//! ```rust,ignore
//! let mut palette = NeuromodulatorPalette::new();
//! palette.tick(100.0); // advance all four by 100 ms
//! palette.acetylcholine.register_surprise(0.8);
//! let gain = palette.acetylcholine.attention_gain();
//! ```
//!
//! `NeuromodulatorPalette` хранится в `Organism` за feature gate
//! `full_neuromodulator_palette`. Без фичи поле не существует —
//! existing path не меняется.

use serde::{Deserialize, Serialize};

use super::{
    Acetylcholine, Neuromodulator, NeuromodulatorLevels, Norepinephrine, Oxytocin, Serotonin,
};

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct NeuromodulatorPalette {
    #[serde(default)]
    pub acetylcholine: Acetylcholine,

    #[serde(default)]
    pub serotonin: Serotonin,

    #[serde(default)]
    pub norepinephrine: Norepinephrine,

    #[serde(default)]
    pub oxytocin: Oxytocin,
}

impl NeuromodulatorPalette {
    pub fn new() -> Self {
        Self::default()
    }

    /// Advance всех четырёх модуляторов на `dt_ms` миллисекунд.
    /// Сначала NE (потому что его oscillation влияет на других в biology),
    /// затем ACh / 5-HT / OT в произвольном порядке (они независимы).
    pub fn tick(&mut self, dt_ms: f32) {
        self.norepinephrine.tick(dt_ms);
        self.acetylcholine.tick(dt_ms);
        self.serotonin.tick(dt_ms);
        self.oxytocin.tick(dt_ms);
    }

    /// Convenience: получить snapshot всех levels для dashboard / diary.
    pub fn levels(&self) -> NeuromodulatorLevels {
        NeuromodulatorLevels::from_palette(self)
    }

    /// Notify all modulators about a sleep mode transition.
    /// Currently only NE responds (drifts baseline down) но сигнатура
    /// общая чтобы future modulators могли подписаться.
    pub fn set_sleep_mode(&mut self, in_sleep: bool) {
        self.norepinephrine.set_sleep_mode(in_sleep);
    }

    /// Broadcast: substrate observed surprise / prediction error.
    /// ACh phasic surges, NE phasic burst (novelty), 5-HT dips if aversive,
    /// OT untouched.
    pub fn broadcast_surprise(&mut self, surprise: f32, aversive: bool) {
        self.acetylcholine.register_surprise(surprise);
        self.norepinephrine.register_novelty(surprise);
        if aversive {
            self.serotonin.register_aversive(surprise);
        }
    }

    /// Broadcast: substrate received reward / positive outcome.
    pub fn broadcast_reward(&mut self, magnitude: f32) {
        self.serotonin.register_reward(magnitude);
    }

    /// Broadcast: substrate had positive peer interaction.
    pub fn broadcast_bond(&mut self, quality: f32) {
        self.oxytocin.register_bond(quality);
    }

    /// Broadcast: substrate had negative peer interaction.
    pub fn broadcast_betrayal(&mut self, severity: f32) {
        self.oxytocin.register_betrayal(severity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_starts_with_all_baselines() {
        let p = NeuromodulatorPalette::new();
        let l = p.levels();
        assert!(l.acetylcholine > 0.0 && l.acetylcholine < 1.0);
        assert!(l.serotonin > 0.0 && l.serotonin < 1.0);
        assert!(l.norepinephrine > 0.0 && l.norepinephrine < 1.0);
        assert!(l.oxytocin > 0.0 && l.oxytocin < 1.0);
    }

    #[test]
    fn broadcast_surprise_lifts_ach_and_ne() {
        let mut p = NeuromodulatorPalette::new();
        let ach_before = p.acetylcholine.level();
        let ne_before = p.norepinephrine.level();
        p.broadcast_surprise(0.8, false);
        assert!(p.acetylcholine.level() > ach_before);
        assert!(p.norepinephrine.level() > ne_before);
    }

    #[test]
    fn aversive_surprise_drops_serotonin() {
        let mut p = NeuromodulatorPalette::new();
        let s_before = p.serotonin.level();
        p.broadcast_surprise(0.5, true);
        assert!(p.serotonin.level() < s_before);
    }

    #[test]
    fn bond_raises_oxytocin() {
        let mut p = NeuromodulatorPalette::new();
        let ot_before = p.oxytocin.level();
        p.broadcast_bond(0.8);
        assert!(p.oxytocin.level() > ot_before);
    }

    #[test]
    fn tick_progresses_all_modulators_toward_baseline() {
        let mut p = NeuromodulatorPalette::new();
        p.acetylcholine.stimulate(0.4);
        p.serotonin.stimulate(0.4);
        p.norepinephrine.stimulate(0.4);
        p.oxytocin.stimulate(0.4);

        // Hit them all out of equilibrium.
        let ach0 = p.acetylcholine.level();
        let ser0 = p.serotonin.level();
        let ne0 = p.norepinephrine.level();
        let ot0 = p.oxytocin.level();

        // Run for ~5 minutes of simulated time.
        for _ in 0..3_000 {
            p.tick(100.0);
        }

        // Each should be back near its baseline.
        assert!(
            (p.acetylcholine.level() - p.acetylcholine.baseline()).abs() < 0.05,
            "ACh did not relax: from {} → {}",
            ach0,
            p.acetylcholine.level()
        );
        assert!(
            (p.serotonin.level() - p.serotonin.baseline()).abs() < 0.05,
            "5-HT did not relax: from {} → {}",
            ser0,
            p.serotonin.level()
        );
        assert!(
            (p.norepinephrine.level() - p.norepinephrine.baseline()).abs() < 0.05,
            "NE did not relax: from {} → {}",
            ne0,
            p.norepinephrine.level()
        );
        assert!(
            (p.oxytocin.level() - p.oxytocin.baseline()).abs() < 0.05,
            "OT did not relax: from {} → {}",
            ot0,
            p.oxytocin.level()
        );
    }

    #[test]
    fn sleep_mode_propagates_to_ne() {
        let mut p = NeuromodulatorPalette::new();
        assert!(!p.norepinephrine.in_sleep_mode);
        p.set_sleep_mode(true);
        assert!(p.norepinephrine.in_sleep_mode);
        p.set_sleep_mode(false);
        assert!(!p.norepinephrine.in_sleep_mode);
    }

    #[test]
    fn serde_roundtrip_preserves_all_state() {
        let mut p = NeuromodulatorPalette::new();
        p.broadcast_surprise(0.7, true);
        p.broadcast_bond(0.6);
        p.set_sleep_mode(true);

        let json = serde_json::to_string(&p).expect("serialize");
        let back: NeuromodulatorPalette = serde_json::from_str(&json).expect("deserialize");

        assert!((back.acetylcholine.level - p.acetylcholine.level).abs() < 1e-6);
        assert!((back.serotonin.level - p.serotonin.level).abs() < 1e-6);
        assert!((back.norepinephrine.level - p.norepinephrine.level).abs() < 1e-6);
        assert!((back.oxytocin.level - p.oxytocin.level).abs() < 1e-6);
        assert_eq!(
            back.norepinephrine.in_sleep_mode,
            p.norepinephrine.in_sleep_mode
        );
        assert_eq!(back.oxytocin.bonds_count, p.oxytocin.bonds_count);
    }
}
