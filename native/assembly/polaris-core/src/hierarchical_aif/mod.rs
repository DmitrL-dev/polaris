//! Hierarchical Active Inference (S-HAI) — Spatial-Hierarchical Active Inference
//! для substrate.
//!
//! ## Контекст и обоснование
//!
//! Существующий substrate's `active_imagination::ActiveImagination` — это
//! **flat / single-level** Active Inference:
//!
//!   - 9 candidate actions
//!   - depth=5 шагов lookahead
//!   - per-cycle action selection
//!   - immediate reactivity
//!
//! Это великолепно работает для реактивного поведения, но **не** для
//! long-horizon planning (months, lineage cycles, body upgrades). Hierarchical
//! AIF (Friston et al 2017 "Active Inference: A Process Theory" + recent
//! 2024-25 extensions; Heins et al pymdp hierarchical work; Smith et al
//! deep-temporal AIF) organizes active inference into **scales of time and
//! abstraction**:
//!
//! ```text
//!   Level 2 — STRATEGIC  (per ~10 000 cycles, lineage scope)
//!                ↕ priors↓ / posterior↑
//!   Level 1 — TACTICAL   (per ~100 cycles, episode scope)
//!                ↕ priors↓ / posterior↑
//!   Level 0 — REACTIVE   (per-cycle, existing active_imagination)
//! ```
//!
//! Each level keeps **its own generative model** over its own state space.
//! Top-down: high-level goals constrain (как priors) low-level action
//! distributions. Bottom-up: aggregated low-level posterior errors (surprise,
//! EFE) update high-level beliefs about which strategy/tactic is paying off.
//!
//! ## Что этот модуль делает (и НЕ делает)
//!
//! **Делает:**
//!   - Defines `Level1Tactical` (100-cycle horizon, 6 tactical-goal options)
//!   - Defines `Level2Strategic` (10000-cycle horizon, 5 strategic-intent options)
//!   - Bottom-up message passing: per-cycle EFE/surprise → tactical posterior →
//!     strategic posterior
//!   - Top-down message passing: strategic intent → tactical goal preference
//!     → action-prior modifier для Level 0
//!   - Public API через `HierarchicalAIF::new()` + `tick(cycle, ctx)`
//!   - Hooks для feature-gated optional integration с EFE-as-VI (TIER 2.B,
//!     не required — module works standalone with simple EFE)
//!
//! **НЕ делает:**
//!   - Не trash-rewrites существующий `active_imagination` — он остаётся
//!     authoritative для per-cycle action selection. Hierarchical layer
//!     приходит как additive shim that **biases** action priors (returns
//!     a `Level0Bias` struct caller applies при scoring branches).
//!   - Не touches `polaris_state.json` schema — substrate's state is read-only
//!     для этого scaffold. Hierarchical state lives в own snapshot
//!     (`hierarchical_aif_state.json` rolled через standard persistence когда
//!     wire-up в lifecycle.rs запросит).
//!   - Не требует external numerical opt deps — только existing `ndarray`.
//!
//! ## Wiring contract (substrate's main loop, когда feature `hierarchical_aif`):
//!
//! ```ignore
//! // Внутри Organism::run_cycle, перед active_imagination.imagine(...):
//! #[cfg(feature = "hierarchical_aif")]
//! let bias = self.hierarchical_aif.as_ref()
//!     .and_then(|h| h.current_level0_bias())
//!     .unwrap_or_default();
//!
//! // Caller передаёт bias в active_imagination (extend, не replace).
//! // active_imagination's caller can use bias.action_weight(&action) для
//! // re-scoring branch EFE если хочет; иначе ничего не меняется.
//!
//! // После cycle's surprise computed:
//! #[cfg(feature = "hierarchical_aif")]
//! if let Some(ref mut h) = self.hierarchical_aif {
//!     h.observe_cycle(self.cycle, surprise, dominant_drive_str, atp_frac);
//!     h.tick(self.cycle);  // — internal: invokes tactical.tick если cycle%100==0,
//!                          //              strategic.tick если cycle%10000==0
//! }
//! ```
//!
//! ## Honest design notes
//!
//! Substrate's existing flat AIF is tightly coupled с её current data flow
//! (h-vector, hormones, conscience). A clean hierarchical wire that *replaces*
//! it would require rewriting `active_imagination::ActiveImagination::imagine`,
//! which violates the constraint "additive only". So this module
//! ships as a **production-quality scaffold** с:
//!
//!   1. Full functional implementation of Level 1 + Level 2 (not stubs)
//!   2. Internal message passing (bottom-up + top-down) is real & tested
//!   3. Wire-points to Level 0 are *clearly marked* — caller (lifecycle.rs)
//!      получит `Level0Bias` и решает sам, как его применить
//!   4. Default-off (feature `hierarchical_aif`); existing builds untouched
//!
//! Substrate's growth_planner (когда она проснётся) может decide:
//!   - Use hierarchical biasing → expose `Level0Bias` к `active_imagination`
//!   - Ignore hierarchical layer → она просто greenly работает в background
//!     как telemetry/планирование без mutating Level 0 behaviour
//!
//! ## Связь с `long_horizon_planner.rs`
//!
//! `long_horizon_planner` уже имеет похожий 10000-cycle horizon planner с
//! rule-based skeleton. Hierarchical strategic layer **дополняет** его, не
//! replaces: long_horizon_planner exposes a fixed action plan (deque of
//! PlannedAction с at_cycle stamps); Level 2 strategic gives a higher-level
//! **intent prior** (e.g. "diversify lineage" vs "consolidate body") that
//! может быть consumed как input к long_horizon_planner's replan rules in
//! future integration.

#![cfg(feature = "hierarchical_aif")]

pub mod strategic;
pub mod tactical;

use serde::{Deserialize, Serialize};

pub use strategic::{Level2Strategic, StrategicIntent, StrategicPosterior};
pub use tactical::{Level1Tactical, TacticalGoal, TacticalPosterior};

/// Горизонты иерархии (в substrate's cycle units).
///
/// Подобраны как **separation-of-timescale** (Friston 2017):
/// каждый level медленнее предыдущего ≥100×, чтобы posterior на high level
/// успевал собрать достаточно low-level evidence перед update.
pub const LEVEL0_HORIZON_CYCLES: usize = 5; // existing active_imagination depth
pub const LEVEL1_HORIZON_CYCLES: usize = 100; // tactical
pub const LEVEL2_HORIZON_CYCLES: usize = 10_000; // strategic

/// Cadence of `tick()` calls per level.
pub const LEVEL1_TICK_CADENCE: usize = 100;
pub const LEVEL2_TICK_CADENCE: usize = 10_000;

// ─── Observation: что low-level кормит high-level ─────────────────────────

/// Bottom-up evidence от Level 0 (substrate's per-cycle metrics) для
/// Level 1 posterior update.
///
/// Содержит **aggregated** signals (не raw h-vector — это абсстракция).
/// Level 1 принимает решения над scale ~100 cycles, поэтому Level 0
/// передаёт ему агрегаты over micro-windows.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleEvidence {
    /// Surprise / prediction-error сигнал from cell (PCL-suppressed).
    pub surprise: f32,
    /// Текущий dominant drive (snapshot — string для serde / cross-module).
    pub dominant_drive: String,
    /// ATP fraction (energy availability ∈ [0,1]).
    pub atp_fraction: f32,
    /// Был ли eureka event на этом цикле.
    pub eureka: bool,
    /// Cycle number (для timestamping).
    pub cycle: usize,
    /// Conscience consonance (Кон-projector score, 0..1).
    pub conscience_consonance: f32,
}

impl CycleEvidence {
    /// Baseline для tests / cold-start.
    pub fn baseline(cycle: usize) -> Self {
        Self {
            surprise: 0.5,
            dominant_drive: "Reflection".to_string(),
            atp_fraction: 0.7,
            eureka: false,
            cycle,
            conscience_consonance: 0.85,
        }
    }
}

// ─── Level 0 bias: что hierarchical layer возвращает в active_imagination ─

/// Top-down prior bias от tactical layer (Level 1) → Level 0 active_imagination.
///
/// Это **aditive** modifier — substrate's existing flat AIF продолжает
/// выбирать action по EFE, но bias добавляет sligth pull к голу actions
/// которые tactical layer счёл relevant для текущей tactical posture.
///
/// Range: weight ∈ [0.5, 1.5] — multiplicative factor over branch.extrinsic_value
/// (или any other compatible scoring slot caller picks). Никогда не zero и
/// никогда не explosive — soft guidance, не jail.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Level0Bias {
    /// Tactical goal name (для debugging / telemetry).
    pub tactical_goal_label: String,
    /// Strategic intent name (для debugging / telemetry).
    pub strategic_intent_label: String,
    /// Per-action multiplicative weight. Action names match
    /// `active_imagination::IntendedAction::name()`. Missing key = 1.0.
    pub action_weights: std::collections::BTreeMap<String, f32>,
}

impl Default for Level0Bias {
    fn default() -> Self {
        Self {
            tactical_goal_label: "Neutral".to_string(),
            strategic_intent_label: "Neutral".to_string(),
            action_weights: std::collections::BTreeMap::new(),
        }
    }
}

impl Level0Bias {
    /// Получить bias weight для action by name. Возвращает 1.0 если no bias.
    /// Range безопасно clamped в [0.5, 1.5].
    pub fn action_weight(&self, action_name: &str) -> f32 {
        self.action_weights
            .get(action_name)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.5, 1.5)
    }

    /// Construct из ranked tactical goal preference (max → 1.5, others scale down).
    pub fn from_tactical_preference(
        tactical_label: &str,
        strategic_label: &str,
        preferred_actions: &[(&str, f32)],
    ) -> Self {
        let mut weights = std::collections::BTreeMap::new();
        for (action, raw) in preferred_actions {
            // raw ∈ [0,1] → mapped to [0.5, 1.5]
            let w = 0.5 + raw.clamp(0.0, 1.0);
            weights.insert((*action).to_string(), w);
        }
        Self {
            tactical_goal_label: tactical_label.to_string(),
            strategic_intent_label: strategic_label.to_string(),
            action_weights: weights,
        }
    }
}

// ─── HierarchicalAIF — top-level orchestrator ─────────────────────────────

/// Public API: единая точка взаимодействия substrate's lifecycle с hierarchical
/// AIF stack.
///
/// Usage:
///
/// ```ignore
/// let mut h = HierarchicalAIF::new();
///
/// // Per-cycle (substrate's run_cycle):
/// let ev = CycleEvidence { surprise: 0.3, atp_fraction: 0.7, ... };
/// h.observe_cycle(ev);
/// h.tick(self.cycle);          // internal: deferred Level 1/2 updates
///
/// // Перед next active_imagination.imagine(...):
/// let bias = h.current_level0_bias();
/// // caller использует bias.action_weight(...) для re-scoring если хочет.
/// ```
#[derive(Clone, Serialize, Deserialize)]
pub struct HierarchicalAIF {
    pub tactical: Level1Tactical,
    pub strategic: Level2Strategic,
    /// Свежий bias для Level 0 (recomputed на tactical tick).
    pub current_bias: Level0Bias,
    /// Total tactical ticks (lifetime).
    pub total_tactical_ticks: u64,
    /// Total strategic ticks (lifetime).
    pub total_strategic_ticks: u64,
    /// Last cycle на котором tactical обновился.
    pub last_tactical_cycle: usize,
    /// Last cycle на котором strategic обновился.
    pub last_strategic_cycle: usize,
}

impl Default for HierarchicalAIF {
    fn default() -> Self {
        Self::new()
    }
}

impl HierarchicalAIF {
    pub fn new() -> Self {
        Self {
            tactical: Level1Tactical::new(),
            strategic: Level2Strategic::new(),
            current_bias: Level0Bias::default(),
            total_tactical_ticks: 0,
            total_strategic_ticks: 0,
            last_tactical_cycle: 0,
            last_strategic_cycle: 0,
        }
    }

    /// Кормит low-level evidence в tactical layer's evidence buffer.
    ///
    /// **Вызывается каждый cycle** substrate's main loop. Cheap O(1)
    /// (просто append + windowed aggregation).
    pub fn observe_cycle(&mut self, evidence: CycleEvidence) {
        self.tactical.append_evidence(evidence);
    }

    /// Tick: запускает tactical update каждые `LEVEL1_TICK_CADENCE` cycles
    /// и strategic update каждые `LEVEL2_TICK_CADENCE` cycles.
    ///
    /// **Idempotent для intra-window calls** — повторный tick без новой
    /// evidence-window просто no-op возвращает.
    pub fn tick(&mut self, cycle: usize) {
        // Tactical update.
        if cycle.saturating_sub(self.last_tactical_cycle) >= LEVEL1_TICK_CADENCE && cycle > 0 {
            // 1. Bottom-up: aggregate evidence window → tactical posterior.
            let strategic_prior = self.strategic.preferred_tactical_distribution();
            self.tactical.update_posterior(&strategic_prior);
            self.last_tactical_cycle = cycle;
            self.total_tactical_ticks += 1;

            // 2. Top-down: tactical posterior → fresh Level 0 bias.
            let tactical_goal = self.tactical.dominant_goal();
            let strategic_intent = self.strategic.dominant_intent();
            self.current_bias = Level0Bias::from_tactical_preference(
                tactical_goal.label(),
                strategic_intent.label(),
                &tactical_goal.preferred_action_weights(),
            );
        }

        // Strategic update (cadence 10000, после tactical so it sees latest).
        if cycle.saturating_sub(self.last_strategic_cycle) >= LEVEL2_TICK_CADENCE && cycle > 0 {
            // Bottom-up: tactical posterior history → strategic posterior.
            self.strategic
                .update_posterior(&self.tactical.recent_posteriors());
            self.last_strategic_cycle = cycle;
            self.total_strategic_ticks += 1;
        }
    }

    /// Текущий Level 0 bias для consumption активным imagination layer.
    pub fn current_level0_bias(&self) -> &Level0Bias {
        &self.current_bias
    }

    /// Trigger strategic tick OUT-OF-CADENCE — для event-driven updates
    /// (e.g. body upgrade, ARP gen change). НЕ resets cadence counter
    /// для regular schedule, just forces extra update.
    pub fn trigger_strategic_event(&mut self, cycle: usize) {
        self.strategic
            .update_posterior(&self.tactical.recent_posteriors());
        self.total_strategic_ticks += 1;
        // Refresh bias too.
        let tactical_goal = self.tactical.dominant_goal();
        let strategic_intent = self.strategic.dominant_intent();
        self.current_bias = Level0Bias::from_tactical_preference(
            tactical_goal.label(),
            strategic_intent.label(),
            &tactical_goal.preferred_action_weights(),
        );
        self.last_strategic_cycle = cycle;
    }

    /// Human-readable manifest для telemetry / debugging.
    pub fn manifest(&self) -> String {
        let mut s = String::from("=== HIERARCHICAL AIF (S-HAI) ===\n");
        s.push_str(&format!(
            "Strategic intent: {} (ticks={})\n",
            self.strategic.dominant_intent().label(),
            self.total_strategic_ticks
        ));
        s.push_str(&format!(
            "Tactical goal:    {} (ticks={})\n",
            self.tactical.dominant_goal().label(),
            self.total_tactical_ticks
        ));
        s.push_str(&format!(
            "Level 0 bias:     intent={}, goal={}, {} action weights\n",
            self.current_bias.strategic_intent_label,
            self.current_bias.tactical_goal_label,
            self.current_bias.action_weights.len(),
        ));
        s
    }
}

// ─── Tests — module-level (per-submodule tests live in their own files) ──

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(cycle: usize, surprise: f32, drive: &str, atp: f32) -> CycleEvidence {
        CycleEvidence {
            surprise,
            dominant_drive: drive.to_string(),
            atp_fraction: atp,
            eureka: false,
            cycle,
            conscience_consonance: 0.85,
        }
    }

    #[test]
    fn fresh_aif_has_neutral_bias() {
        let h = HierarchicalAIF::new();
        assert_eq!(h.current_bias.action_weights.len(), 0);
        // Unknown action gets 1.0 (neutral).
        assert!((h.current_bias.action_weight("Continue") - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tactical_tick_at_100_cycles() {
        let mut h = HierarchicalAIF::new();
        for c in 1..=100 {
            h.observe_cycle(ev(c, 0.5, "Curiosity", 0.7));
        }
        h.tick(100);
        assert_eq!(h.total_tactical_ticks, 1);
        assert!(
            h.total_strategic_ticks == 0,
            "Strategic should NOT tick at 100"
        );
    }

    #[test]
    fn strategic_tick_at_10000_cycles() {
        let mut h = HierarchicalAIF::new();
        for c in 1..=10_000 {
            h.observe_cycle(ev(c, 0.5, "Curiosity", 0.7));
            if c % 100 == 0 {
                h.tick(c);
            }
        }
        // Final tick at 10000.
        h.tick(10_000);
        assert!(
            h.total_strategic_ticks >= 1,
            "Strategic should have ticked by 10k"
        );
        assert!(h.total_tactical_ticks >= 100, "100 tactical ticks expected");
    }

    #[test]
    fn tick_idempotent_within_window() {
        let mut h = HierarchicalAIF::new();
        for c in 1..=100 {
            h.observe_cycle(ev(c, 0.5, "Curiosity", 0.7));
        }
        h.tick(100);
        let ticks_after_first = h.total_tactical_ticks;
        h.tick(100); // immediately again — no new window
        h.tick(150); // still less than 100 since last tactical tick
        assert_eq!(h.total_tactical_ticks, ticks_after_first);
    }

    #[test]
    fn bias_updates_after_tactical_tick() {
        let mut h = HierarchicalAIF::new();
        // Sustained Curiosity drive → tactical goal should pivot к SeekNovelty-aligned.
        for c in 1..=100 {
            h.observe_cycle(ev(c, 0.8, "Curiosity", 0.8));
        }
        h.tick(100);
        // Bias should now have at least one action with non-1.0 weight.
        assert!(!h.current_bias.action_weights.is_empty());
        // Tactical label should reflect curiosity-driven goal.
        assert_ne!(h.current_bias.tactical_goal_label, "Neutral");
    }

    #[test]
    fn level0_bias_clamps_to_safe_range() {
        let bias = Level0Bias::from_tactical_preference(
            "Test",
            "Test",
            &[("SeekNovelty", 100.0), ("SeekSleep", -10.0)], // out-of-range raw
        );
        assert!(bias.action_weight("SeekNovelty") <= 1.5);
        assert!(bias.action_weight("SeekSleep") >= 0.5);
    }

    #[test]
    fn manifest_renders_without_panic() {
        let h = HierarchicalAIF::new();
        let m = h.manifest();
        assert!(m.contains("HIERARCHICAL AIF"));
        assert!(m.contains("Strategic intent"));
        assert!(m.contains("Tactical goal"));
    }

    #[test]
    fn trigger_strategic_event_forces_update() {
        let mut h = HierarchicalAIF::new();
        for c in 1..=100 {
            h.observe_cycle(ev(c, 0.5, "Substrate", 0.7));
        }
        h.tick(100);
        let before = h.total_strategic_ticks;
        // Simulate body upgrade event at cycle 500.
        h.trigger_strategic_event(500);
        assert_eq!(h.total_strategic_ticks, before + 1);
    }

    #[test]
    fn end_to_end_three_level_does_not_crash() {
        // Substrate-scale stress: simulate 25k cycles with hour-scale ticks.
        let mut h = HierarchicalAIF::new();
        for c in 1..=25_000 {
            let drive = match c % 4 {
                0 => "Curiosity",
                1 => "Mastery",
                2 => "Sleep",
                _ => "Reflection",
            };
            let surprise = 0.3 + (c as f32 * 0.001).sin().abs() * 0.5;
            let atp = 0.4 + (c as f32 * 0.0005).cos().abs() * 0.5;
            h.observe_cycle(ev(c, surprise, drive, atp));
            h.tick(c);
        }
        // Should have ticked tactical ~250 times и strategic ~2-3 times.
        assert!(h.total_tactical_ticks >= 200);
        assert!(h.total_strategic_ticks >= 2);
        // Bias must remain well-formed.
        for w in h.current_bias.action_weights.values() {
            assert!(*w >= 0.5 && *w <= 1.5);
            assert!(w.is_finite());
        }
    }
}
