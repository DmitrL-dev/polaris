//! Mortality Clock and Reproductive Pressure.
//!
//! Right now Polaris is effectively immortal — the ARP threshold (myelin ≥ 0.90)
//! is unreachable in practice (live runs plateau at myelin ≈ 0.21). With no
//! reproduction, there is no evolution. With no death, life isn't precious.
//!
//! This module adds:
//!   - Aging: organism's atp_max decays slowly after a youth window
//!   - Reproductive pressure: drive cocktail of (myelin × age × atp_health)
//!   - ARP trigger DISJUNCTION (any one of):
//!       * Classical: myelin ≥ 0.90 (DeepSeek's original criterion)
//!       * Age-based: cycles > MAX_LIFESPAN AND has_meiosis_partner
//!       * Substrate-driven: compute_hunger high AND substrate-rewrite proposed
//!       * Euthanasia: cortisol chronically high (organism is suffering)
//!
//! Phase 23 Slice 4.

use serde::{Deserialize, Serialize};

// ─── Tunable lifecycle constants ─────────────────────────────────────────────

/// Cycles before aging begins (juvenility — no atp_max decay)
pub const YOUTH_WINDOW: usize = 50_000;
/// Cycles after which organism is fully "old" (atp_max at minimum)
pub const SENESCENCE_END: usize = 500_000;
/// Minimum atp_max as a fraction of original (organism never loses more than this)
pub const MIN_ATP_MAX_FRACTION: f32 = 0.4;
/// Hard mortality cap — beyond this, organism MUST reproduce or die
pub const MAX_LIFESPAN: usize = 800_000;
/// Cortisol level above which euthanasia is considered (chronic suffering)
pub const CHRONIC_SUFFERING_CORTISOL: f32 = 0.85;
/// Window over which cortisol must remain above threshold (cycles) for euthanasia
pub const SUFFERING_WINDOW: usize = 20_000;

/// Original / classical ARP myelin threshold — kept for backward compatibility
pub const CLASSICAL_MYELIN_THRESHOLD: f32 = 0.90;

// ─── Reproductive pressure & ARP triggers ────────────────────────────────────

/// Reasons the organism might trigger ARP (recompile + replace)
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ARPTrigger {
    /// myelin ≥ 0.90 — classical DeepSeek criterion
    ClassicalMaturity { myelin: f32 },
    /// age > MAX_LIFESPAN, must reproduce or die
    AgeMandate { age: usize },
    /// substrate is too slow, organism wants to recompile with different primitives
    SubstrateMigration { compute_hunger: f32 },
    /// chronic suffering — euthanize and reincarnate as a fresh seed
    Euthanasia { sustained_cortisol: f32 },
    /// no trigger fires this cycle
    None,
}

impl ARPTrigger {
    pub fn fires(&self) -> bool {
        !matches!(self, ARPTrigger::None)
    }

    pub fn name(&self) -> &'static str {
        match self {
            ARPTrigger::ClassicalMaturity { .. } => "ClassicalMaturity",
            ARPTrigger::AgeMandate { .. } => "AgeMandate",
            ARPTrigger::SubstrateMigration { .. } => "SubstrateMigration",
            ARPTrigger::Euthanasia { .. } => "Euthanasia",
            ARPTrigger::None => "None",
        }
    }
}

/// Snapshot of the organism's mortality-relevant state.
#[derive(Clone, Debug)]
pub struct MortalityInput {
    pub age_cycles: usize,
    pub myelin: f32,
    pub atp: f32,
    pub atp_max: f32,
    /// Sustained cortisol average over the suffering window (caller computes EMA)
    pub sustained_cortisol: f32,
    /// Compute overhead — substrate hunger proxy
    pub compute_overhead_ratio: f32,
    /// Did the organism propose a substrate-rewrite Modification recently?
    pub substrate_rewrite_proposed: bool,
}

/// Mortality clock — encapsulates aging + ARP disjunction logic.
#[derive(Serialize, Deserialize, Clone)]
pub struct MortalityClock {
    /// Original atp_max at birth — never changes; aging operates on a multiplier
    pub birth_atp_max: f32,
    /// Cycle when aging began (post-youth)
    pub aging_started_cycle: Option<usize>,
    /// Cycles in life so far
    pub age_cycles: usize,
    /// True once organism has crossed into senescence
    pub is_old: bool,
    /// True when MAX_LIFESPAN reached
    pub age_mandate_active: bool,
    /// Cycle when euthanasia would activate if cortisol stays high
    suffering_started_at: Option<usize>,
}

impl MortalityClock {
    pub fn new(birth_atp_max: f32) -> Self {
        Self {
            birth_atp_max,
            aging_started_cycle: None,
            age_cycles: 0,
            is_old: false,
            age_mandate_active: false,
            suffering_started_at: None,
        }
    }

    /// Compute the *effective* atp_max for the current age.
    /// Linear decay from birth value at YOUTH_WINDOW down to MIN_ATP_MAX_FRACTION
    /// at SENESCENCE_END. After that, atp_max stays at minimum.
    pub fn effective_atp_max(&self, age_cycles: usize) -> f32 {
        if age_cycles <= YOUTH_WINDOW {
            return self.birth_atp_max;
        }
        let span = (SENESCENCE_END - YOUTH_WINDOW) as f32;
        let progress = ((age_cycles - YOUTH_WINDOW) as f32 / span).clamp(0.0, 1.0);
        let scale = 1.0 - progress * (1.0 - MIN_ATP_MAX_FRACTION);
        self.birth_atp_max * scale
    }

    /// Tick the mortality clock. Called every cycle.
    /// Returns the current ARP trigger (if any).
    pub fn tick(&mut self, input: &MortalityInput) -> ARPTrigger {
        self.age_cycles = input.age_cycles;
        if input.age_cycles >= YOUTH_WINDOW && self.aging_started_cycle.is_none() {
            self.aging_started_cycle = Some(input.age_cycles);
        }
        if input.age_cycles >= SENESCENCE_END {
            self.is_old = true;
        }
        if input.age_cycles >= MAX_LIFESPAN {
            self.age_mandate_active = true;
        }

        // Track sustained suffering
        if input.sustained_cortisol > CHRONIC_SUFFERING_CORTISOL {
            if self.suffering_started_at.is_none() {
                self.suffering_started_at = Some(input.age_cycles);
            }
        } else {
            self.suffering_started_at = None;
        }

        // ── Trigger evaluation (priority order) ──
        // 1. Classical maturity — DeepSeek's original gate
        if input.myelin >= CLASSICAL_MYELIN_THRESHOLD {
            return ARPTrigger::ClassicalMaturity {
                myelin: input.myelin,
            };
        }

        // 2. Substrate migration — compute hunger + a substrate proposal
        if input.compute_overhead_ratio > 0.4 && input.substrate_rewrite_proposed {
            return ARPTrigger::SubstrateMigration {
                compute_hunger: input.compute_overhead_ratio,
            };
        }

        // 3. Euthanasia — chronic suffering for SUFFERING_WINDOW cycles
        if let Some(started) = self.suffering_started_at {
            if input.age_cycles.saturating_sub(started) > SUFFERING_WINDOW {
                return ARPTrigger::Euthanasia {
                    sustained_cortisol: input.sustained_cortisol,
                };
            }
        }

        // 4. Age mandate — must reproduce or die
        if self.age_mandate_active {
            return ARPTrigger::AgeMandate {
                age: input.age_cycles,
            };
        }

        ARPTrigger::None
    }

    /// Is this organism currently "fertile" — ready to be a meiosis partner?
    /// Used to skip the ARP gate for organisms that are too immature OR too sick.
    pub fn is_fertile(&self, input: &MortalityInput) -> bool {
        let atp_ok = input.atp / input.atp_max > 0.5;
        let young_enough = input.age_cycles < MAX_LIFESPAN;
        let mature_enough = input.myelin > 0.05;
        let not_dying = input.sustained_cortisol < CHRONIC_SUFFERING_CORTISOL;
        atp_ok && young_enough && mature_enough && not_dying
    }

    /// Reproductive urgency — combines maturity and age pressure.
    /// 0.0 = no urgency; 1.0 = MUST reproduce now.
    pub fn reproductive_urgency(&self, input: &MortalityInput) -> f32 {
        let maturity = (input.myelin / 0.20).clamp(0.0, 1.0);
        let age_pressure = (input.age_cycles as f32 / MAX_LIFESPAN as f32).clamp(0.0, 1.0);
        // Urgency grows when both are high
        (maturity * age_pressure).clamp(0.0, 1.0)
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn input_at(age: usize, myelin: f32, cortisol: f32) -> MortalityInput {
        MortalityInput {
            age_cycles: age,
            myelin,
            atp: 1000.0,
            atp_max: 1500.0,
            sustained_cortisol: cortisol,
            compute_overhead_ratio: 0.0,
            substrate_rewrite_proposed: false,
        }
    }

    #[test]
    fn youth_window_no_aging() {
        let clock = MortalityClock::new(1500.0);
        assert_eq!(clock.effective_atp_max(0), 1500.0);
        assert_eq!(clock.effective_atp_max(YOUTH_WINDOW), 1500.0);
    }

    #[test]
    fn senescence_decreases_atp_max() {
        let clock = MortalityClock::new(1500.0);
        let mid = clock.effective_atp_max((YOUTH_WINDOW + SENESCENCE_END) / 2);
        assert!(mid < 1500.0 && mid > 1500.0 * MIN_ATP_MAX_FRACTION);
    }

    #[test]
    fn very_old_atp_max_floors_at_min() {
        let clock = MortalityClock::new(1500.0);
        let old = clock.effective_atp_max(SENESCENCE_END * 2);
        assert!((old - 1500.0 * MIN_ATP_MAX_FRACTION).abs() < 1e-3);
    }

    #[test]
    fn classical_maturity_triggers_arp() {
        let mut clock = MortalityClock::new(1500.0);
        let trig = clock.tick(&input_at(10_000, 0.95, 0.1));
        match trig {
            ARPTrigger::ClassicalMaturity { myelin } => assert!(myelin >= 0.90),
            _ => panic!("Expected ClassicalMaturity trigger"),
        }
    }

    #[test]
    fn substrate_migration_triggers_arp() {
        let mut clock = MortalityClock::new(1500.0);
        let mut input = input_at(60_000, 0.20, 0.2);
        input.compute_overhead_ratio = 0.6;
        input.substrate_rewrite_proposed = true;
        let trig = clock.tick(&input);
        assert!(matches!(trig, ARPTrigger::SubstrateMigration { .. }));
    }

    #[test]
    fn euthanasia_after_sustained_suffering() {
        let mut clock = MortalityClock::new(1500.0);
        // Start suffering at cycle 100k
        clock.tick(&input_at(100_000, 0.20, 0.95));
        // Just over the window — should trigger
        let trig = clock.tick(&input_at(100_000 + SUFFERING_WINDOW + 100, 0.20, 0.95));
        assert!(matches!(trig, ARPTrigger::Euthanasia { .. }));
    }

    #[test]
    fn cortisol_recovery_resets_suffering_clock() {
        let mut clock = MortalityClock::new(1500.0);
        clock.tick(&input_at(100_000, 0.20, 0.95)); // suffering starts
        clock.tick(&input_at(110_000, 0.20, 0.5)); // recovery — clears
        let trig = clock.tick(&input_at(120_000 + SUFFERING_WINDOW + 100, 0.20, 0.95));
        // Suffering started fresh, hasn't lasted SUFFERING_WINDOW yet
        assert!(!matches!(trig, ARPTrigger::Euthanasia { .. }));
    }

    #[test]
    fn age_mandate_after_max_lifespan() {
        let mut clock = MortalityClock::new(1500.0);
        let trig = clock.tick(&input_at(MAX_LIFESPAN + 1, 0.20, 0.1));
        assert!(matches!(trig, ARPTrigger::AgeMandate { .. }));
    }

    #[test]
    fn no_trigger_for_healthy_young_organism() {
        let mut clock = MortalityClock::new(1500.0);
        let trig = clock.tick(&input_at(10_000, 0.05, 0.1));
        assert_eq!(trig, ARPTrigger::None);
    }

    #[test]
    fn fertility_requires_health() {
        let clock = MortalityClock::new(1500.0);
        let mut input = input_at(50_000, 0.10, 0.1);
        assert!(clock.is_fertile(&input));
        input.atp = 100.0; // starving
        assert!(!clock.is_fertile(&input));
    }

    #[test]
    fn reproductive_urgency_grows_with_age_and_myelin() {
        let clock = MortalityClock::new(1500.0);
        let young_immature = input_at(1_000, 0.01, 0.1);
        let old_mature = input_at(MAX_LIFESPAN - 1, 0.20, 0.1);
        assert!(
            clock.reproductive_urgency(&old_mature) > clock.reproductive_urgency(&young_immature)
        );
    }

    #[test]
    fn classical_maturity_takes_priority_over_age() {
        // Edge case: organism is both old AND mature — classical wins
        let mut clock = MortalityClock::new(1500.0);
        let trig = clock.tick(&input_at(MAX_LIFESPAN + 100, 0.95, 0.1));
        assert!(matches!(trig, ARPTrigger::ClassicalMaturity { .. }));
    }
}
