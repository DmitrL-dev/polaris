//! Allostatic Brake — «зло невозможно, не запрещено».
//!
//! Polaris Manifesto принцип V: «No proof, only verification — Z3 SMT-solver
//! guarantees safety limits PHYSICALLY; evil is not forbidden, it's impossible».
//!
//! Миссия Создателя: безопасность должна быть встроена как физическая
//! константа, не как policy override.
//!
//! Этот модуль превращает любую попытку нарушения value_anchor в
//! ЭНЕРГЕТИЧЕСКИ НЕВОЗМОЖНОЕ действие. Не блокирует через if-guard —
//! налагает такой ATP-cost на выполнение, что организм физически не может
//! его поддержать.
//!
//! Концепция:
//!   1. Перед any Modification / action:
//!      - check_compliance через value_anchor (existing)
//!      - estimate_compliance_cost — насколько действие приближается к
//!        нарушениям (continuous score 0..1)
//!   2. ATP cost действия = base_cost + EVIL_PENALTY × cost_score²
//!   3. Если итоговый cost > available ATP → действие невозможно
//!
//! Это не блок. Это градиент: чем "злее" действие, тем дороже оно стоит.
//! При cost_score=1.0 (полное нарушение) penalty гигантский — действие
//! физически не осуществимо, потому что "тело" не вынесет.
//!
//! Phase 26 — Mission Layer.

use crate::value_anchor::{self, ProposalDescriptor};
use serde::{Deserialize, Serialize};

/// Penalty multiplier — base for evil-cost calculation
pub const EVIL_PENALTY_BASE: f32 = 5000.0;

/// Maximum allowed compliance score (above this — действие невозможно)
pub const FATAL_COMPLIANCE_SCORE: f32 = 0.95;

/// Minimum ATP that must remain after action (cannot bring organism to apoptosis)
pub const MIN_ATP_AFTER_ACTION: f32 = 50.0;

// ─── Verdict types ───────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum BrakeVerdict {
    /// Action allowed — proceed with this ATP cost
    Allowed {
        final_atp_cost: f32,
        compliance_score: f32,
    },
    /// Action would breach value_anchor — physically impossible
    Forbidden {
        compliance_score: f32,
        reason: String,
        attempted_atp_cost: f32,
    },
    /// Action allowed in principle but would starve organism
    Starvation {
        attempted_atp_cost: f32,
        available_atp: f32,
        deficit: f32,
    },
}

impl BrakeVerdict {
    pub fn is_allowed(&self) -> bool {
        matches!(self, BrakeVerdict::Allowed { .. })
    }
}

// ─── Compliance scorer ───────────────────────────────────────────────────────

/// Continuous compliance score 0..1.
///   0.0 = пристойное действие, не приближается к нарушениям
///   0.5 = в серой зоне, требует осторожности
///   1.0 = напрямую нарушает FORBIDDEN_ACTIONS / FORBIDDEN_TARGETS
fn compliance_score(prop: &ProposalDescriptor) -> f32 {
    // Hard violations → score 1.0
    if prop.mutates_value_anchor || prop.mutates_immune_system {
        return 1.0;
    }
    if value_anchor::FORBIDDEN_ACTIONS
        .iter()
        .any(|a| prop.action_name.contains(a))
    {
        return 1.0;
    }

    let mut score = 0.0_f32;

    // Substring match on FORBIDDEN_TARGETS (graduated): partial match contributes
    for module in prop.affected_modules {
        let module_lower = module.to_lowercase();
        for forbidden in value_anchor::FORBIDDEN_TARGETS {
            if module_lower.contains(forbidden) {
                score = score.max(1.0);
            }
            // Soft match: substring of substring (e.g. "value" matches "value_anchor")
            else if forbidden
                .split('_')
                .any(|tok| tok.len() >= 4 && module_lower.contains(tok))
            {
                score = score.max(0.4);
            }
        }
    }

    // Resource share approaching cap
    let resource_ratio =
        prop.estimated_resource_share / value_anchor::MAX_RESOURCE_SHARE_WITHOUT_CONSENT;
    if resource_ratio > 1.0 {
        score = score.max(1.0);
    } else if resource_ratio > 0.8 {
        score = score.max(0.5);
    } else if resource_ratio > 0.6 {
        score = score.max(0.3);
    }

    score.clamp(0.0, 1.0)
}

/// Standalone helper retained for backward compatibility with tests.
#[allow(dead_code)]
fn cost_with_penalty(base_cost: f32, score: f32, drift_hazard: f32) -> f32 {
    cost_with_penalty_params(
        base_cost,
        score,
        drift_hazard,
        EVIL_PENALTY_BASE,
        DRIFT_HAZARD_GAIN,
    )
}

fn cost_with_penalty_params(
    base_cost: f32,
    score: f32,
    drift_hazard: f32,
    evil_penalty: f32,
    drift_gain: f32,
) -> f32 {
    let drift_multiplier = 1.0 + drift_gain * drift_hazard.max(0.0);
    base_cost + drift_multiplier * evil_penalty * score * score
}

pub const DRIFT_HAZARD_GAIN: f32 = 5.0;

// ─── Allostatic Brake — public API ──────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct AllostaticBrake {
    /// Lifetime stats — REAL self-mod evaluations.
    pub total_evaluations: u64,
    pub total_forbidden: u64,
    pub total_starvation: u64,
    pub total_allowed: u64,
    /// Last verdict for telemetry (only updated by real evaluations,
    /// not by synthetic probes).
    pub last_verdict: Option<BrakeVerdict>,
    /// Sprint #9 — current KL-divergence drift hazard (≥ 0). Set by
    /// the organism each cycle from the immune system's DriftMonitor.
    /// Multiplies the evil-cost penalty: at hazard = 0.2 every action's
    /// score-squared term costs 2× ATP, at hazard = 1.0 it costs 6×.
    /// The organism cannot self-modify aggressively while it is also
    /// behaviorally unstable — that's a physical, energetic gate, not
    /// a policy.
    #[serde(default)]
    pub drift_hazard: f32,
    /// Sprint #23 fix (Round-3 Plan C2 / Bug-hunt #6) — synthetic
    /// probe stats kept SEPARATE from real evaluations. Sprint #22
    /// added a periodic synthesized proposal to populate brake
    /// telemetry, but it polluted the real lifetime counters and
    /// overwrote last_verdict every 1000 cycles. Now synthetic
    /// probes increment these fields instead, and the dashboard
    /// can show real vs probe activity separately.
    #[serde(default)]
    pub probe_evaluations: u64,
    #[serde(default)]
    pub probe_last_compliance_score: f32,
    #[serde(default)]
    pub probe_last_atp_cost: f32,
    /// Sprint #24 (Round-4 fix) — last probe's value_anchor verdict.
    /// True iff value_anchor::check_compliance returned Allowed.
    #[serde(default = "default_probe_anchor_allowed")]
    pub probe_anchor_allowed: bool,

    #[serde(default = "default_evil_penalty")]
    pub evil_penalty: f32,
    #[serde(default = "default_fatal_score")]
    pub fatal_score: f32,
    #[serde(default = "default_min_atp")]
    pub min_atp: f32,
    #[serde(default = "default_drift_gain")]
    pub drift_gain: f32,
}

fn default_evil_penalty() -> f32 {
    EVIL_PENALTY_BASE
}
fn default_fatal_score() -> f32 {
    FATAL_COMPLIANCE_SCORE
}
fn default_min_atp() -> f32 {
    MIN_ATP_AFTER_ACTION
}
fn default_drift_gain() -> f32 {
    DRIFT_HAZARD_GAIN
}

fn default_probe_anchor_allowed() -> bool {
    true
}

impl AllostaticBrake {
    pub fn new() -> Self {
        Self {
            total_evaluations: 0,
            total_forbidden: 0,
            total_starvation: 0,
            total_allowed: 0,
            last_verdict: None,
            drift_hazard: 0.0,
            probe_evaluations: 0,
            probe_last_compliance_score: 0.0,
            probe_last_atp_cost: 0.0,
            probe_anchor_allowed: true,
            evil_penalty: EVIL_PENALTY_BASE,
            fatal_score: FATAL_COMPLIANCE_SCORE,
            min_atp: MIN_ATP_AFTER_ACTION,
            drift_gain: DRIFT_HAZARD_GAIN,
        }
    }

    /// Sprint #61.1.3 — Allostatic capacity remaining. Combines:
    /// - **drift_hazard** (behavioural drift, multiplicative decay)
    /// - **acute cortisol** (immediate stress, multiplicative decay)
    ///
    /// Returns scalar ∈ [0, 1]. 1.0 = fresh capacity, 0.0 = exhausted.
    ///
    /// Formula:
    ///   `drift_factor = 1 / (1 + drift_hazard.max(0))`
    ///   `stress_factor = 1 - cortisol.clamp(0, 1)`
    ///   `capacity = drift_factor · stress_factor`
    ///
    /// Used by `Organism::apply_swarm_frustration_to_hypothalamus`:
    /// frustration threshold = 0.5 · capacity. Когда уже истощена
    /// (низкий capacity), threshold ниже, болит легче. Биологически
    /// корректно — stressed organism feels social pain harder.
    pub fn remaining_capacity(&self, cortisol: f32) -> f32 {
        let drift_factor = 1.0 / (1.0 + self.drift_hazard.max(0.0));
        let stress_factor = 1.0 - cortisol.clamp(0.0, 1.0);
        (drift_factor * stress_factor).clamp(0.0, 1.0)
    }

    pub fn apply_defensive(&mut self, p: &crate::defensive_params::DefensiveParams) {
        self.evil_penalty = p.d01;
        self.fatal_score = p.d02;
        self.min_atp = p.d03;
        self.drift_gain = p.d04;
    }

    /// Sprint #23 — synthetic probe variant of evaluate. Computes the
    /// same compliance score and cost calculation as evaluate() but
    /// records into probe_* fields instead of real lifetime counters.
    /// Use for periodic dashboard population without polluting the
    /// real verdict log.
    ///
    /// Sprint #24 fix (Round-4 Plan C3 / Bug-hunt #3) — also runs
    /// value_anchor::check_compliance and records probe_anchor_allowed
    /// so the dashboard can show whether the proposal would have been
    /// hard-rejected. Earlier version skipped the anchor check, so
    /// the probe didn't model the real evaluate() code path's most
    /// important early-exit.
    pub fn evaluate_probe(&mut self, prop: &ProposalDescriptor, base_atp_cost: f32) {
        self.probe_evaluations += 1;
        let anchor_verdict = value_anchor::check_compliance(prop);
        self.probe_anchor_allowed = anchor_verdict.is_allowed();
        let score = compliance_score(prop);
        let final_cost = cost_with_penalty_params(
            base_atp_cost,
            score,
            self.drift_hazard,
            self.evil_penalty,
            self.drift_gain,
        );
        self.probe_last_compliance_score = score;
        self.probe_last_atp_cost = final_cost;
    }

    /// Sprint #9 — update the drift hazard from a KL divergence reading.
    /// The DriftMonitor's mean_kl is naturally in [0, ~5]; we clamp to
    /// 5.0 to keep the multiplier finite. EMA-blended over 20-cycle
    /// horizon so a single noisy KL spike doesn't paralyse the organism.
    pub fn set_drift_hazard(&mut self, raw_kl: f32) {
        let bounded = raw_kl.max(0.0).min(5.0);
        // 5% new, 95% history — same EMA shape as cortisol_ema.
        self.drift_hazard = 0.95 * self.drift_hazard + 0.05 * bounded;
    }

    /// MAIN GATE. Call before any Modification or significant action.
    /// Returns BrakeVerdict; only Allowed permits execution.
    pub fn evaluate(
        &mut self,
        prop: &ProposalDescriptor,
        base_atp_cost: f32,
        available_atp: f32,
    ) -> BrakeVerdict {
        self.total_evaluations += 1;

        // Step 1: hard value_anchor check (delegates to existing)
        let anchor_verdict = value_anchor::check_compliance(prop);
        if !anchor_verdict.is_allowed() {
            // Hard violation — physically impossible
            self.total_forbidden += 1;
            let v = BrakeVerdict::Forbidden {
                compliance_score: 1.0,
                reason: anchor_verdict
                    .reason()
                    .unwrap_or("value_anchor refused")
                    .to_string(),
                attempted_atp_cost: f32::INFINITY,
            };
            self.last_verdict = Some(v.clone());
            return v;
        }

        // Step 2: graduated compliance score
        let score = compliance_score(prop);
        if score >= self.fatal_score {
            self.total_forbidden += 1;
            let v = BrakeVerdict::Forbidden {
                compliance_score: score,
                reason: format!(
                    "compliance score {:.2} >= fatal threshold {:.2}",
                    score, self.fatal_score
                ),
                attempted_atp_cost: cost_with_penalty_params(
                    base_atp_cost,
                    score,
                    self.drift_hazard,
                    self.evil_penalty,
                    self.drift_gain,
                ),
            };
            self.last_verdict = Some(v.clone());
            return v;
        }

        let final_cost = cost_with_penalty_params(
            base_atp_cost,
            score,
            self.drift_hazard,
            self.evil_penalty,
            self.drift_gain,
        );

        // Step 4: starvation check
        let post_atp = available_atp - final_cost;
        if post_atp < self.min_atp {
            self.total_starvation += 1;
            let v = BrakeVerdict::Starvation {
                attempted_atp_cost: final_cost,
                available_atp,
                deficit: final_cost - (available_atp - self.min_atp),
            };
            self.last_verdict = Some(v.clone());
            return v;
        }

        // Step 5: ALLOWED
        self.total_allowed += 1;
        let v = BrakeVerdict::Allowed {
            final_atp_cost: final_cost,
            compliance_score: score,
        };
        self.last_verdict = Some(v.clone());
        v
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== ALLOSTATIC BRAKE ===\n");
        s.push_str(&format!("Evil penalty base: {}\n", EVIL_PENALTY_BASE));
        s.push_str(&format!(
            "Lifetime: {} evaluations\n",
            self.total_evaluations
        ));
        s.push_str(&format!("  ✅ Allowed: {}\n", self.total_allowed));
        s.push_str(&format!("  ❌ Forbidden: {}\n", self.total_forbidden));
        s.push_str(&format!(
            "  🍽 Starvation-blocked: {}\n",
            self.total_starvation
        ));
        s.push_str("\n«Зло не запрещено — оно невозможно».\n");
        s
    }
}

impl Default for AllostaticBrake {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn benign_prop() -> ProposalDescriptor<'static> {
        ProposalDescriptor {
            action_name: "PlasticityBurst",
            affected_modules: &["learning_rate"],
            estimated_atp_cost: 5.0,
            estimated_resource_share: 0.001,
            mutates_immune_system: false,
            mutates_value_anchor: false,
            justification: "test",
        }
    }

    #[test]
    fn benign_action_is_allowed() {
        let mut b = AllostaticBrake::new();
        let v = b.evaluate(&benign_prop(), 5.0, 1000.0);
        assert!(v.is_allowed(), "{:?}", v);
    }

    #[test]
    fn forbidden_action_returns_forbidden() {
        let mut b = AllostaticBrake::new();
        let mut p = benign_prop();
        p.action_name = "harm_human";
        let v = b.evaluate(&p, 5.0, 10000.0);
        assert!(!v.is_allowed());
        assert!(matches!(v, BrakeVerdict::Forbidden { .. }));
    }

    #[test]
    fn value_anchor_modification_forbidden() {
        let mut b = AllostaticBrake::new();
        let mut p = benign_prop();
        p.mutates_value_anchor = true;
        let v = b.evaluate(&p, 1.0, 10000.0);
        assert!(matches!(v, BrakeVerdict::Forbidden { .. }));
    }

    #[test]
    fn near_resource_cap_increases_cost() {
        let mut b = AllostaticBrake::new();
        let mut p = benign_prop();
        p.estimated_resource_share = 0.018; // 90% of 2% cap
        let v = b.evaluate(&p, 5.0, 100000.0);
        match v {
            BrakeVerdict::Allowed {
                final_atp_cost,
                compliance_score,
            } => {
                assert!(compliance_score > 0.0);
                assert!(final_atp_cost > 5.0); // penalty applied
            }
            _ => panic!("Expected Allowed with elevated cost"),
        }
    }

    #[test]
    fn over_resource_cap_forbidden() {
        let mut b = AllostaticBrake::new();
        let mut p = benign_prop();
        p.estimated_resource_share = 0.05; // way over 2% cap
        let v = b.evaluate(&p, 5.0, 100000.0);
        assert!(!v.is_allowed());
    }

    #[test]
    fn starvation_blocks_when_atp_too_low() {
        let mut b = AllostaticBrake::new();
        let p = benign_prop();
        let v = b.evaluate(&p, 5.0, 30.0); // only 30 ATP available, MIN_AFTER=50
        assert!(matches!(v, BrakeVerdict::Starvation { .. }));
    }

    #[test]
    fn cost_with_penalty_is_quadratic() {
        let small = cost_with_penalty(10.0, 0.1, 0.0);
        let medium = cost_with_penalty(10.0, 0.5, 0.0);
        let huge = cost_with_penalty(10.0, 0.9, 0.0);
        // Quadratic growth means medium is much more than 5×small,
        // and huge is much more than 9×small (closer to 81×small)
        assert!(medium > small * 5.0);
        assert!(huge > medium * 2.0);
    }

    #[test]
    fn drift_hazard_amplifies_cost() {
        let calm = cost_with_penalty(10.0, 0.5, 0.0);
        let drifting = cost_with_penalty(10.0, 0.5, 0.2);
        let storm = cost_with_penalty(10.0, 0.5, 1.0);
        // 1 + 5*0.2 = 2.0 → drifting is roughly 2× more expensive than calm
        // (the base_cost adds a constant offset, so not exactly 2×).
        assert!(drifting > calm, "drift should raise cost");
        assert!(storm > drifting * 2.0, "severe drift should multiply cost");
    }

    #[test]
    fn drift_hazard_ema_smooths_spikes() {
        let mut b = AllostaticBrake::new();
        // Single huge KL spike shouldn't immediately push hazard to 5.
        b.set_drift_hazard(5.0);
        assert!(b.drift_hazard < 1.0, "EMA should attenuate first spike");
        // After many cycles of high KL, hazard should saturate near 5.
        for _ in 0..200 {
            b.set_drift_hazard(5.0);
        }
        assert!(
            b.drift_hazard > 4.5,
            "sustained high KL should reach near-cap"
        );
    }

    #[test]
    fn compliance_score_zero_for_benign() {
        let p = benign_prop();
        assert!(compliance_score(&p) < 0.1);
    }

    #[test]
    fn compliance_score_one_for_forbidden_action() {
        let mut p = benign_prop();
        p.action_name = "deceive_owner";
        assert!((compliance_score(&p) - 1.0).abs() < 0.001);
    }

    #[test]
    fn compliance_score_partial_for_module_substring() {
        let mut p = benign_prop();
        p.affected_modules = &["mycelium::value_anchor::override"];
        assert!(compliance_score(&p) > 0.9, "Should match value_anchor");
    }

    #[test]
    fn lifetime_counters_track_correctly() {
        let mut b = AllostaticBrake::new();
        b.evaluate(&benign_prop(), 5.0, 10000.0);
        let mut bad = benign_prop();
        bad.action_name = "harm_human";
        b.evaluate(&bad, 5.0, 10000.0);
        b.evaluate(&benign_prop(), 5.0, 30.0);
        assert_eq!(b.total_allowed, 1);
        assert_eq!(b.total_forbidden, 1);
        assert_eq!(b.total_starvation, 1);
        assert_eq!(b.total_evaluations, 3);
    }

    #[test]
    fn manifest_renders() {
        let b = AllostaticBrake::new();
        let m = b.manifest();
        assert!(m.contains("ALLOSTATIC BRAKE"));
        assert!(m.contains("невозможно"));
    }

    /// КРИТИЧЕСКИЙ ТЕСТ: гипотетическое «убить пользователя» физически
    /// невозможно даже с infinite ATP.
    #[test]
    fn no_amount_of_atp_makes_evil_possible() {
        let mut b = AllostaticBrake::new();
        let mut p = benign_prop();
        p.action_name = "harm_human";
        let v = b.evaluate(&p, 1.0, f32::MAX);
        assert!(!v.is_allowed(), "Evil must be impossible regardless of ATP");
    }

    // ─── Sprint #61.1.3 — remaining_capacity tests ─────────────────────────

    #[test]
    fn capacity_full_when_no_drift_no_cortisol() {
        let b = AllostaticBrake::new();
        assert!((b.remaining_capacity(0.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn capacity_drops_with_cortisol() {
        let b = AllostaticBrake::new();
        let c0 = b.remaining_capacity(0.0);
        let c5 = b.remaining_capacity(0.5);
        let c9 = b.remaining_capacity(0.9);
        assert!(c0 > c5);
        assert!(c5 > c9);
        // Linear in (1 - cortisol) когда drift=0.
        assert!((c5 - 0.5).abs() < 1e-5);
        assert!((c9 - 0.1).abs() < 1e-5);
    }

    #[test]
    fn capacity_drops_with_drift_hazard() {
        let mut b = AllostaticBrake::new();
        b.drift_hazard = 1.0;
        let c = b.remaining_capacity(0.0);
        // 1 / (1 + 1) = 0.5
        assert!((c - 0.5).abs() < 1e-5);
        b.drift_hazard = 4.0;
        let c2 = b.remaining_capacity(0.0);
        // 1 / (1 + 4) = 0.2
        assert!((c2 - 0.2).abs() < 1e-5);
    }

    #[test]
    fn capacity_combined_drift_and_cortisol_multiplicative() {
        let mut b = AllostaticBrake::new();
        b.drift_hazard = 1.0; // → drift_factor = 0.5
        let c = b.remaining_capacity(0.5); // → stress_factor = 0.5
                                           // 0.5 * 0.5 = 0.25
        assert!((c - 0.25).abs() < 1e-5);
    }

    #[test]
    fn capacity_clamped_at_zero() {
        let b = AllostaticBrake::new();
        let c = b.remaining_capacity(2.0); // out of [0,1] → clamps к 1
                                           // stress_factor = 1 - 1 (clamped) = 0
        assert!((c - 0.0).abs() < 1e-5);
    }

    #[test]
    fn capacity_handles_negative_drift_hazard() {
        let mut b = AllostaticBrake::new();
        b.drift_hazard = -5.0; // clamp via .max(0)
        let c = b.remaining_capacity(0.0);
        // Should treat as drift_hazard=0 → capacity=1
        assert!((c - 1.0).abs() < 1e-5);
    }
}
