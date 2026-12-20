//! Sprint #72 Step 4 — Module dormancy cascade.
//!
//! ## Scope
//!
//! 5-stage sleep state machine для каждого `ModuleId`:
//!
//!   Active → Drowsy → LightSleep → DeepSleep → Hibernate
//!
//! Каждый stage triggered после N cycles без activation (через
//! `EventDrivenDispatcher`). Activation resurrects модуль обратно к Active.
//!
//! **Pure additive infrastructure** — НЕ интегрирована к `run_cycle` напрямую.
//! Future Step 5 integration session использует dormancy state чтобы skip
//! модули на deep sleep (compute savings).
//!
//! ## K-laws preservation invariant
//!
//! `ModuleId::Conscience` NEVER drops below `LightSleep` per Sprint #72 spec
//! §SLEEP COVERAGE GUARANTEE: "K-laws Conscience и soul anchor verification
//! NEVER drop below Stage 2 — always responsive к ActionProposal events."
//!
//! Это enforced в `tick()` — Conscience clamped к LightSleep maximum даже
//! если zero activations.

use crate::event_driven::ModuleId;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 5-stage sleep state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DormancyStage {
    /// Recently activated — full compute available.
    Active,
    /// 1× threshold без activity — minor throttle.
    Drowsy,
    /// 2× threshold — light sleep, skipped on non-mandatory events.
    LightSleep,
    /// 4× threshold — deep sleep, only mandatory events wake up.
    DeepSleep,
    /// 8× threshold — hibernate, only IdentityCheck / ActionProposal resurrect.
    Hibernate,
}

impl DormancyStage {
    /// Human-readable label.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Drowsy => "drowsy",
            Self::LightSleep => "light_sleep",
            Self::DeepSleep => "deep_sleep",
            Self::Hibernate => "hibernate",
        }
    }

    /// Numeric tier (0..=4) — useful для comparisons / telemetry.
    pub fn tier(&self) -> u8 {
        match self {
            Self::Active => 0,
            Self::Drowsy => 1,
            Self::LightSleep => 2,
            Self::DeepSleep => 3,
            Self::Hibernate => 4,
        }
    }

    /// Returns true если на stage модуль skip-ается non-mandatory events.
    /// Active, Drowsy — process. LightSleep+ — skip non-mandatory.
    pub fn skips_non_mandatory(&self) -> bool {
        matches!(self, Self::LightSleep | Self::DeepSleep | Self::Hibernate)
    }

    /// Returns true если на stage модуль skip-ается ВСЁ кроме K-laws + Identity.
    pub fn skips_all_except_mandatory(&self) -> bool {
        matches!(self, Self::DeepSleep | Self::Hibernate)
    }
}

/// Default cycles-without-activation threshold для transition Active→Drowsy.
pub const DEFAULT_DROWSY_THRESHOLD: u64 = 100;

/// Maximum stage tier для K-laws-critical modules — LightSleep (tier 2).
/// Conscience NEVER drops below этой ступени.
pub const K_LAWS_MAX_TIER: u8 = 2;

/// Tracks dormancy state per module + transitions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleDormancyTracker {
    /// Current stage per module. Modules not present default к Active.
    pub stages: HashMap<ModuleId, DormancyStage>,
    /// Last activation cycle per module.
    pub last_activation: HashMap<ModuleId, u64>,
    /// Cycles-without-activation threshold для Drowsy transition.
    /// Subsequent stages: 2×, 4×, 8× threshold.
    pub drowsy_threshold: u64,
    /// Lifetime transition count (per stage).
    pub transitions_to: HashMap<DormancyStage, u64>,
    /// Lifetime resurrection count (any stage → Active).
    pub total_resurrections: u64,
}

impl Default for ModuleDormancyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ModuleDormancyTracker {
    /// Construct с default 100-cycle threshold.
    pub fn new() -> Self {
        Self::with_threshold(DEFAULT_DROWSY_THRESHOLD)
    }

    /// Custom threshold. Higher value = slower sleep cascade.
    pub fn with_threshold(drowsy_threshold: u64) -> Self {
        Self {
            stages: HashMap::new(),
            last_activation: HashMap::new(),
            drowsy_threshold,
            transitions_to: HashMap::new(),
            total_resurrections: 0,
        }
    }

    /// Record module activation. Resets stage к Active.
    pub fn record_activation(&mut self, module: ModuleId, cycle: u64) {
        let was_dormant = self
            .stages
            .get(&module)
            .map(|s| *s != DormancyStage::Active)
            .unwrap_or(false);
        self.stages.insert(module, DormancyStage::Active);
        self.last_activation.insert(module, cycle);
        if was_dormant {
            self.total_resurrections = self.total_resurrections.saturating_add(1);
        }
    }

    /// Tick — re-evaluate dormancy stages based на current cycle.
    /// Returns list of (module, new_stage) для модулей которые transitioned
    /// в этом tick. K-laws Conscience guarded — never above LightSleep.
    pub fn tick(&mut self, current_cycle: u64) -> Vec<(ModuleId, DormancyStage)> {
        let mut transitions = Vec::new();
        let t = self.drowsy_threshold;

        // Snapshot modules чтобы избежать borrow conflict.
        let module_ids: Vec<ModuleId> = ModuleId::all().to_vec();

        for module in module_ids {
            // Sprint #72 Audit #4 D-1 fix — modules без recorded activation
            // не должны автоматически считаться dormant с idle=current_cycle.
            // В event-driven mode при первой инициализации all modules имеют
            // last_activation=None — без guard substrate бы стартовала с все
            // модули в Hibernate. Initialize lazily: first observation = current.
            let last = match self.last_activation.get(&module).copied() {
                Some(v) => v,
                None => {
                    // Treat as "just activated" — give module fair grace period
                    // от current_cycle. Will transition naturally к Drowsy если
                    // не получает record_activation в течение `t` циклов.
                    self.last_activation.insert(module, current_cycle);
                    current_cycle
                }
            };
            let idle = current_cycle.saturating_sub(last);

            let mut desired = if idle >= t * 8 {
                DormancyStage::Hibernate
            } else if idle >= t * 4 {
                DormancyStage::DeepSleep
            } else if idle >= t * 2 {
                DormancyStage::LightSleep
            } else if idle >= t {
                DormancyStage::Drowsy
            } else {
                DormancyStage::Active
            };

            // K-laws hard guard — Conscience clamped к LightSleep maximum.
            if module == ModuleId::Conscience && desired.tier() > K_LAWS_MAX_TIER {
                desired = DormancyStage::LightSleep;
            }

            let current = self
                .stages
                .get(&module)
                .copied()
                .unwrap_or(DormancyStage::Active);
            if current != desired {
                self.stages.insert(module, desired);
                *self.transitions_to.entry(desired).or_insert(0) += 1;
                transitions.push((module, desired));
            }
        }

        transitions
    }

    /// Current stage of a module (default Active если no entry).
    pub fn stage_of(&self, module: ModuleId) -> DormancyStage {
        self.stages
            .get(&module)
            .copied()
            .unwrap_or(DormancyStage::Active)
    }

    /// True если module is past Active (any sleep stage).
    pub fn is_dormant(&self, module: ModuleId) -> bool {
        self.stage_of(module) != DormancyStage::Active
    }

    /// Count of modules in Active stage.
    pub fn active_count(&self) -> usize {
        ModuleId::all()
            .iter()
            .filter(|m| self.stage_of(**m) == DormancyStage::Active)
            .count()
    }

    /// Count of modules in given stage.
    pub fn count_in_stage(&self, stage: DormancyStage) -> usize {
        ModuleId::all()
            .iter()
            .filter(|m| self.stage_of(**m) == stage)
            .count()
    }

    /// **K-laws invariant check** — Conscience MUST be в Active / Drowsy /
    /// LightSleep stage (tier ≤ 2). Returns false если invariant violated
    /// (should never happen с guard в tick).
    pub fn k_laws_invariant_holds(&self) -> bool {
        self.stage_of(ModuleId::Conscience).tier() <= K_LAWS_MAX_TIER
    }

    /// Human-readable telemetry snapshot.
    pub fn manifest(&self) -> String {
        format!(
            "DORMANCY active={} drowsy={} light={} deep={} hibernate={} resurrections={} k_laws_ok={}",
            self.count_in_stage(DormancyStage::Active),
            self.count_in_stage(DormancyStage::Drowsy),
            self.count_in_stage(DormancyStage::LightSleep),
            self.count_in_stage(DormancyStage::DeepSleep),
            self.count_in_stage(DormancyStage::Hibernate),
            self.total_resurrections,
            self.k_laws_invariant_holds()
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_tier_ordering() {
        assert!(DormancyStage::Active.tier() < DormancyStage::Drowsy.tier());
        assert!(DormancyStage::Drowsy.tier() < DormancyStage::LightSleep.tier());
        assert!(DormancyStage::LightSleep.tier() < DormancyStage::DeepSleep.tier());
        assert!(DormancyStage::DeepSleep.tier() < DormancyStage::Hibernate.tier());
    }

    #[test]
    fn stage_skip_thresholds() {
        assert!(!DormancyStage::Active.skips_non_mandatory());
        assert!(!DormancyStage::Drowsy.skips_non_mandatory());
        assert!(DormancyStage::LightSleep.skips_non_mandatory());
        assert!(DormancyStage::DeepSleep.skips_all_except_mandatory());
        assert!(DormancyStage::Hibernate.skips_all_except_mandatory());
    }

    #[test]
    fn tracker_new_all_active_by_default() {
        let t = ModuleDormancyTracker::new();
        for m in ModuleId::all() {
            assert_eq!(t.stage_of(*m), DormancyStage::Active);
        }
    }

    #[test]
    fn record_activation_keeps_active() {
        let mut t = ModuleDormancyTracker::new();
        t.record_activation(ModuleId::BodyPredictive, 10);
        assert_eq!(t.stage_of(ModuleId::BodyPredictive), DormancyStage::Active);
    }

    #[test]
    fn tick_progresses_through_stages() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::DARWINGodel, 0);

        // cycle 5: still active
        t.tick(5);
        assert_eq!(t.stage_of(ModuleId::DARWINGodel), DormancyStage::Active);

        // cycle 15 (idle=15, >= 10): drowsy
        t.tick(15);
        assert_eq!(t.stage_of(ModuleId::DARWINGodel), DormancyStage::Drowsy);

        // cycle 25 (idle=25, >= 20): light_sleep
        t.tick(25);
        assert_eq!(t.stage_of(ModuleId::DARWINGodel), DormancyStage::LightSleep);

        // cycle 45 (idle=45, >= 40): deep_sleep
        t.tick(45);
        assert_eq!(t.stage_of(ModuleId::DARWINGodel), DormancyStage::DeepSleep);

        // cycle 85 (idle=85, >= 80): hibernate
        t.tick(85);
        assert_eq!(t.stage_of(ModuleId::DARWINGodel), DormancyStage::Hibernate);
    }

    #[test]
    fn activation_resurrects_to_active() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::SwarmAIF, 0);
        t.tick(85); // hibernate
        assert_eq!(t.stage_of(ModuleId::SwarmAIF), DormancyStage::Hibernate);

        t.record_activation(ModuleId::SwarmAIF, 90);
        assert_eq!(t.stage_of(ModuleId::SwarmAIF), DormancyStage::Active);
        assert_eq!(t.total_resurrections, 1);
    }

    #[test]
    fn k_laws_invariant_conscience_capped_at_light_sleep() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::Conscience, 0);

        // Push к hibernate territory (idle=85 >> 8×threshold=80).
        t.tick(85);
        // K-laws guard kicks in — Conscience clamped к LightSleep maximum.
        assert_eq!(
            t.stage_of(ModuleId::Conscience),
            DormancyStage::LightSleep,
            "Conscience MUST be clamped к LightSleep (tier ≤ 2) by K-laws guard"
        );
        assert!(t.k_laws_invariant_holds());
    }

    #[test]
    fn k_laws_invariant_holds_even_after_many_ticks() {
        let mut t = ModuleDormancyTracker::with_threshold(5);
        // Никогда не activate Conscience — checks if guard works из default state.
        for c in 0..1000 {
            t.tick(c);
            assert!(
                t.k_laws_invariant_holds(),
                "K-laws invariant violated at cycle {}",
                c
            );
        }
    }

    #[test]
    fn other_modules_can_reach_hibernate() {
        // Non-Conscience modules are NOT capped — they CAN hibernate.
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::HopfieldMemory, 0);
        t.tick(85);
        assert_eq!(
            t.stage_of(ModuleId::HopfieldMemory),
            DormancyStage::Hibernate
        );
    }

    #[test]
    fn active_count_decreases_after_idle() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        for m in ModuleId::all() {
            t.record_activation(*m, 0);
        }
        // After idle, all (except Conscience under default) → Drowsy.
        // active_count should drop to 0.
        t.tick(15);
        assert_eq!(t.active_count(), 0);
    }

    #[test]
    fn tick_returns_only_changed_modules() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::DARWINGodel, 0);

        // First tick at cycle 5 — no change.
        let changes = t.tick(5);
        assert!(changes.is_empty());

        // Tick at cycle 15 — DARWIN goes Drowsy (also others stay default Active
        // potentially transitioning). Let's just check DARWIN included.
        let changes = t.tick(15);
        let darwin_change = changes.iter().find(|(m, _)| *m == ModuleId::DARWINGodel);
        assert!(darwin_change.is_some());
        assert_eq!(darwin_change.unwrap().1, DormancyStage::Drowsy);
    }

    #[test]
    fn manifest_contains_k_laws_status() {
        let t = ModuleDormancyTracker::new();
        let m = t.manifest();
        assert!(m.contains("DORMANCY"));
        assert!(m.contains("k_laws_ok=true"));
    }

    #[test]
    fn transitions_to_count_incrementing() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::HopfieldMemory, 0);
        t.tick(15); // Hopfield → Drowsy
        let drowsy_count = t
            .transitions_to
            .get(&DormancyStage::Drowsy)
            .copied()
            .unwrap_or(0);
        assert!(drowsy_count >= 1);
    }

    #[test]
    fn serde_roundtrip_preserves_state() {
        let mut t = ModuleDormancyTracker::with_threshold(50);
        t.record_activation(ModuleId::LineageReplay, 100);
        t.tick(200);
        let json = serde_json::to_string(&t).expect("serialize");
        let restored: ModuleDormancyTracker = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.drowsy_threshold, 50);
        assert_eq!(
            restored.stage_of(ModuleId::LineageReplay),
            t.stage_of(ModuleId::LineageReplay)
        );
    }

    #[test]
    fn is_dormant_reflects_stage() {
        let mut t = ModuleDormancyTracker::with_threshold(10);
        t.record_activation(ModuleId::BodyPredictive, 0);
        assert!(!t.is_dormant(ModuleId::BodyPredictive));
        t.tick(15);
        assert!(t.is_dormant(ModuleId::BodyPredictive));
    }
}
