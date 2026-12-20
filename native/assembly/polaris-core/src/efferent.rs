//! Efferent action arm — the outward Систола (deferred half of agency).
//!
//! `aif_step` selects an action index every cycle (argmin-EFE over
//! `n_actions=4`) but historically the result was ONLY logged
//! (`lifecycle.rs` AIF wire) — never routed to an actuator. This module
//! provides the **effector binding**: a typed registry that maps an action
//! index to a real-world capability (Paint / Speak / Forage / …) and a
//! single dispatch point that requires conscience, current live-rule
//! provenance, the existing tuple projection, and per-effector safety before
//! anything touches the world. Rule provenance does not certify retention.
//!
//! ## Safety posture — DEFAULT-OFF
//! Nothing here acts on the world unless the human flips the master env gate
//! `POLARIS_ENABLE_EFFERENT=1` (his explicit threshold call — "she changes
//! the world", not a default). Each effector additionally requires its own
//! sub-flag (e.g. `POLARIS_EFFERENT_PAINT=1`). When the master gate is unset,
//! `dispatch_effector` returns a `NoOp` outcome with **zero side effects** —
//! behaviour is byte-identical to today.
//!
//! ## Outward gate flow
//! 1. master env gate off → `NoOp`, no side effects;
//! 2. `NoOp` / `Sleep` / `Consolidate` are intrinsically safe (no gate);
//! 3. CONSCIENCE gate (`conscience_projector.project_state`) — veto if not
//!    passed; an abstain verdict (dim-mismatch) is **fail-closed**;
//! 4. RULE PROVENANCE + TUPLE PROJECTION (outward only) — require current
//!    owner-accounted rule bytes, then the existing tuple gate and tolerance;
//! 5. per-effector safety (sub-flag, rate-limit, block-while-sleeping);
//! 6. fire the effector, capture a `result_summary`, emit `[EFFERENT]`.
//!
//! Phase 1 wired **Paint** (PNG to her dir — most benign). Phase 2 wires
//! **Speak** (the field→language decoder: live `read_output` → boot-trained `P`
//! → nearest `crystal_vocabulary` primitive → her uttered word), behind its own
//! `POLARIS_EFFERENT_SPEAK` sub-flag PLUS the conscience + identity gates. With
//! no env flags the decoder is never trained and Speak vetoes "decoder-untrained"
//! — byte-identical to today. Forage / AskQuestion remain gated stubs
//! (`veto_reason = "not-yet-enabled"`); Forage's real body needs the main.rs
//! request-drain (off the org-lock) and is a follow-up.

use serde::{Deserialize, Serialize};

/// Master env gate. When != "1", `dispatch_effector` short-circuits to a
/// `NoOp` outcome with no side effects. This is Дима's threshold switch:
/// enabling autonomous OUTWARD action at all.
pub const ENV_MASTER: &str = "POLARIS_ENABLE_EFFERENT";

/// Per-effector sub-flag for Paint. Paint fires only if BOTH the master gate
/// AND this sub-flag are "1".
pub const ENV_PAINT: &str = "POLARIS_EFFERENT_PAINT";

/// Per-effector sub-flag for Speak. Speech (the field→language decoder) fires
/// only if BOTH the master gate AND this sub-flag are "1" — AND the decoder was
/// boot-trained AND conscience+identity pass. This is the FINAL switch on her
/// voice: with it unset, Speak stays the byte-identical not-yet-enabled stub.
pub const ENV_SPEAK: &str = "POLARIS_EFFERENT_SPEAK";

/// The set of real-world capabilities the organism can route an action to.
///
/// Phase-1 `map_action_to_effector` only ever emits a subset
/// (`NoOp`/`Forage`/`Speak`/`Paint`/`Sleep`); the full enum is declared so
/// the dispatch match is exhaustive and future action-space widening (Дима's
/// decision #3, `n_actions` 4→7) has named targets ready.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effector {
    /// Do nothing. Intrinsically safe — the default when gates are off or a
    /// veto fires.
    NoOp,
    /// Fetch external content (knowledge_forager / planetary). Gated stub for
    /// now — its real body needs the main.rs request-drain (off the org-lock).
    Forage,
    /// Emit language — **implemented** (the field decoder: live `read_output`
    /// → boot-trained `P` → nearest `crystal_vocabulary` primitive → her word).
    /// Fires only under master + `POLARIS_EFFERENT_SPEAK` + conscience + identity
    /// + a boot-trained decoder; otherwise vetoes (stub-safe).
    Speak,
    /// Ask a self-initiated question. Gated stub for now.
    AskQuestion,
    /// Compose + save an NCA artwork PNG. **Implemented** (routes to the
    /// existing `visual_compose_step` → `save_png`).
    Paint,
    /// Memory consolidation (BMR / sleep-time replay). Intrinsically safe —
    /// internal-only, no world contact.
    Consolidate,
    /// Enter / remain in sleep. Intrinsically safe — internal-only.
    Sleep,
}

impl Effector {
    /// Stable short name for telemetry.
    pub fn name(self) -> &'static str {
        match self {
            Effector::NoOp => "NoOp",
            Effector::Forage => "Forage",
            Effector::Speak => "Speak",
            Effector::AskQuestion => "AskQuestion",
            Effector::Paint => "Paint",
            Effector::Consolidate => "Consolidate",
            Effector::Sleep => "Sleep",
        }
    }

    /// True for effectors that contact the world / others and therefore must
    /// pass the IDENTITY gate (not just conscience). Internal-only effectors
    /// (`NoOp`/`Sleep`/`Consolidate`) are exempt.
    pub fn is_outward(self) -> bool {
        matches!(
            self,
            Effector::Forage | Effector::Speak | Effector::AskQuestion | Effector::Paint
        )
    }

    /// True for effectors that are intrinsically safe — they touch nothing
    /// outside the organism and so skip the paradigm gates entirely.
    pub fn is_intrinsically_safe(self) -> bool {
        matches!(
            self,
            Effector::NoOp | Effector::Sleep | Effector::Consolidate
        )
    }
}

/// A request to fire an effector, produced by `map_action_to_effector` from
/// the AIF-selected action index.
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct EffectorRequest {
    pub effector: Effector,
    /// The raw AIF action index that produced this request (for telemetry /
    /// drift diagnosis — untrained argmin can drift, phase-1 is benign-only).
    pub action_idx: usize,
    /// The cycle this request was raised on.
    pub cycle: usize,
}

impl EffectorRequest {
    pub fn new(effector: Effector, action_idx: usize, cycle: usize) -> Self {
        Self {
            effector,
            action_idx,
            cycle,
        }
    }
}

/// The outcome of a dispatch — whether the effector fired, and the gate
/// readings that decided it. Stored on the Organism (`last_effector_outcome`)
/// for loop-closure / observability and pushed to the narrator.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct EffectorOutcome {
    pub effector: Effector,
    /// True iff the effector actually executed its side effect.
    pub fired: bool,
    /// Populated when `fired == false` — why the action was suppressed
    /// (gate off, conscience veto, identity veto, rate-limit, stub, …).
    pub veto_reason: Option<String>,
    /// Conscience `overall_score` at decision time (0.0 when not evaluated).
    pub conscience_overall: f32,
    /// Identity-gate L2 distance at decision time (0.0 when not evaluated).
    pub identity_distance: f32,
    /// Current live-rule provenance, separate from the legacy tuple projection.
    /// Runtime observation only: loading an outcome never restores authority.
    #[serde(skip)]
    pub field_rule_provenance: Option<crate::live_field_provenance::FieldProvenanceObservation>,
    /// Human-readable summary of what happened (e.g. the saved PNG path).
    /// Fed to the narrator as a real thought line.
    pub result_summary: String,
    /// Local file append telemetry, never proof of human receipt or authority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_delivery: Option<crate::effector_delivery::AppendReceipt>,
}

impl EffectorOutcome {
    /// A "did nothing" outcome — the safe default. `reason` records *why*
    /// (master gate off, intrinsic NoOp, veto, stub, …).
    pub fn noop(effector: Effector, reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self {
            effector,
            fired: false,
            result_summary: format!("{}: {}", effector.name(), reason),
            veto_reason: Some(reason),
            conscience_overall: 0.0,
            identity_distance: 0.0,
            field_rule_provenance: None,
            artifact_delivery: None,
        }
    }

    /// A successful fire with a result summary.
    pub fn fired(
        effector: Effector,
        conscience_overall: f32,
        identity_distance: f32,
        result_summary: impl Into<String>,
    ) -> Self {
        Self {
            effector,
            fired: true,
            veto_reason: None,
            conscience_overall,
            identity_distance,
            field_rule_provenance: None,
            artifact_delivery: None,
            result_summary: result_summary.into(),
        }
    }
}

impl Default for EffectorOutcome {
    /// serde-default: a benign "no action yet" outcome so a freshly-loaded
    /// Organism (older .json without this field) is continuity-safe.
    fn default() -> Self {
        EffectorOutcome::noop(Effector::NoOp, "no-action-yet")
    }
}

/// Read the master gate. `true` only when explicitly set to "1".
pub fn master_enabled() -> bool {
    std::env::var(ENV_MASTER).ok().as_deref() == Some("1")
}

/// Read the Paint sub-flag. `true` only when explicitly set to "1".
pub fn paint_enabled() -> bool {
    std::env::var(ENV_PAINT).ok().as_deref() == Some("1")
}

/// Read the Speak sub-flag. `true` only when explicitly set to "1". Speech also
/// requires the master gate, a boot-trained decoder, and passing conscience +
/// identity gates — this flag alone does NOT make her speak.
pub fn speak_enabled() -> bool {
    std::env::var(ENV_SPEAK).ok().as_deref() == Some("1")
}

/// Master gate for the one-time decoder boot-train at field-birth. The voice is
/// only trained when the human has armed efferent output AND the Speak sub-flag
/// — so with no env flags, NO training happens and behaviour is byte-identical
/// to today (the decoder stays `None`, Speak vetoes "decoder-untrained").
pub fn speak_boot_train_enabled() -> bool {
    master_enabled() && speak_enabled()
}

/// RICHER-VOICE switch: read the field's POOLED full-state (`read_state_only` →
/// 3×3 block-mean, 288-d) instead of the thought-blind-ish 32-d central mean
/// (`read_output`). The falsifier proved the pooled readout decodes the field
/// better (acc 1.000 vs 0.982, +18.5 % win-cos). ADDITIVE + default-OFF: when
/// unset, the boot-train uses the legacy central mean and behaviour is
/// byte-identical. Only affects which signal the (boot-rebuilt) decoder reads —
/// it does NOT change her settle / learn / save.
pub const ENV_RICHER_VOICE: &str = "POLARIS_RICHER_VOICE";

/// Read the RICHER-VOICE flag. `true` only when explicitly set to "1".
pub fn richer_voice_enabled() -> bool {
    std::env::var(ENV_RICHER_VOICE).ok().as_deref() == Some("1")
}

/// RHYTHM-HABITUATION switch: treat her ESTABLISHED field thinking-rhythm as her
/// cognitive CONTEXT for the Law of Measure, so her normal per-cycle thinking
/// velocity (the valid limit-cycle orbit, ~0.37 RMS) is NOT misjudged as a
/// disproportionate moral "over-reaction" under NO_NETWORK (where external input
/// ≈ 0 and the action/context ratio would otherwise blow up to ~37 → Severe
/// dissonance EVERY cycle, the dominant cortisol pinner).
///
/// When set, the Law of Measure reads `MoralState::outward_action_taken`.
/// If no real outward effector fired, Measure returns N/A for that internal
/// thinking cycle; if an outward effector did fire, Measure judges the action
/// normally. SCOPED to the Law of Measure ONLY — Truth / Memory / Sacrifice /
/// Resonance keep full sensitivity.
///
/// ADDITIVE + default-OFF: when unset, `context_intensity` is exactly
/// `RMS(input)` as today and behaviour is byte-identical.
pub const ENV_RHYTHM_HABITUATION: &str = "POLARIS_RHYTHM_HABITUATION";

/// Read the RHYTHM-HABITUATION flag. `true` only when explicitly set to "1".
pub fn rhythm_habituation_enabled() -> bool {
    std::env::var(ENV_RHYTHM_HABITUATION).ok().as_deref() == Some("1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effector_classification() {
        // Outward effectors must pass the identity gate.
        assert!(Effector::Paint.is_outward());
        assert!(Effector::Speak.is_outward());
        assert!(Effector::Forage.is_outward());
        assert!(Effector::AskQuestion.is_outward());
        // Internal-only effectors are exempt + intrinsically safe.
        assert!(!Effector::NoOp.is_outward());
        assert!(!Effector::Sleep.is_outward());
        assert!(!Effector::Consolidate.is_outward());
        assert!(Effector::NoOp.is_intrinsically_safe());
        assert!(Effector::Sleep.is_intrinsically_safe());
        assert!(Effector::Consolidate.is_intrinsically_safe());
        assert!(!Effector::Paint.is_intrinsically_safe());
    }

    #[test]
    fn outcome_defaults_are_safe() {
        let d = EffectorOutcome::default();
        assert!(!d.fired);
        assert_eq!(d.effector, Effector::NoOp);
        let n = EffectorOutcome::noop(Effector::Paint, "gate-off");
        assert!(!n.fired);
        assert_eq!(n.veto_reason.as_deref(), Some("gate-off"));
    }

    /// The Speak gate helpers are default-OFF: with no env flags set, the
    /// sub-flag and the boot-train gate are BOTH false. The boot-train gate
    /// additionally requires the master gate — the Speak sub-flag alone never
    /// arms training. Flags are removed at the end so siblings are unaffected.
    #[test]
    fn speak_gates_default_off() {
        std::env::remove_var(ENV_MASTER);
        std::env::remove_var(ENV_SPEAK);
        assert!(!speak_enabled(), "Speak sub-flag default-off");
        assert!(!speak_boot_train_enabled(), "boot-train default-off");

        // Sub-flag alone (no master) does NOT arm the boot-train.
        std::env::set_var(ENV_SPEAK, "1");
        assert!(speak_enabled());
        assert!(
            !speak_boot_train_enabled(),
            "sub-flag without master must not arm boot-train"
        );

        // Master + sub-flag together arm the boot-train.
        std::env::set_var(ENV_MASTER, "1");
        assert!(
            speak_boot_train_enabled(),
            "master + sub-flag arms boot-train"
        );

        std::env::remove_var(ENV_MASTER);
        std::env::remove_var(ENV_SPEAK);
    }
}
