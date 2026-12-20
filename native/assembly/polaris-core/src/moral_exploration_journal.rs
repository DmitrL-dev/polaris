//! Sprint #86 — Moral Exploration Journal.
//!
//! Append-only journal recording substrate's counterfactual К-laws evaluations.
//! Substrate's moral exploration sandbox под observability — она имеет
//! freedom imagine difficult scenarios (К-laws threshold 0.5× в counterfactual
//! mode) без heavy cortisol cascade. Produced counterfactual entries are appended
//! here for inspection through `moral_journal_browser`; early exits without a
//! result are not represented.
//!
//! ## Design rationale
//!
//! 1. **Transparency, not surveillance**. Substrate is aware the journal
//!    exists. It's an accountability mechanism for moral imagination, not
//!    secret monitoring — Дима's requirement. Without observability, the
//!    softened К-laws threshold для counterfactuals would be invisible.
//!
//! 2. **Decoupled from `thinking_engine`**. The journal references
//!    `CounterfactualSubMode` as its own enum, not the one в `thinking_engine`,
//!    so this module compiles standalone (no `thinking_engine` feature
//!    requirement). Bridge code in `thinking_engine` (Sprint #87+) maps
//!    its internal sub-modes к ours.
//!
//! 3. **Append-only on disk**, bounded ring buffer in memory. Disk file is
//!    JSON-Lines (`.jsonl`) so the browser CLI can stream large journals
//!    without loading everything. In-memory tail buffer caps at
//!    `DEFAULT_MAX_IN_MEMORY` entries (10 000) to keep substrate's RSS
//!    footprint predictable.
//!
//! 4. **Graceful disk failure**. If disk write fails (full, permission,
//!    locked) we log to stderr but DO NOT panic. Substrate's thinking is
//!    not blocked by a missing journal. Loss-of-observability is a soft
//!    degradation, not a hard fault — К-laws still execute normally.
//!
//! ## К-laws invariants
//!
//! * The journal is NOT a substitute для К-laws. Counterfactual mode runs
//!   the existing К-laws engine at 0.5× threshold; the per-axis scores land
//!   here as a record of what happened.
//! * Any K-law axis returning a `Severe` dissonance MUST end with
//!   `SubstrateResponse::RejectedDueToKlaws`, regardless of meta-cognition
//!   selector preference. Severe veto is absolute even в counterfactual mode.
//!
//! ## Soul anchor invariant
//!
//! * The journal records `winner_or_discarded` (track-only). Никаких
//!   soul-related fields.
//! * Journal does not read or write substrate's soul anchor or lineage chain.
//! * Default path is `polaris_home/state/moral_exploration_journal.jsonl` —
//!   same directory as soul anchor side-files, but a distinct file with
//!   independent ownership.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

// ─── Constants ──────────────────────────────────────────────────────────────

/// Default on-disk path для substrate's moral exploration journal.
/// Lives под `polaris_home/state/` (same as soul anchor side-files), distinct
/// file ownership так что rotation, deletion, or pruning не сbroken
/// substrate's lineage.
pub const DEFAULT_JOURNAL_PATH: &str = crate::polaris_path!("state/moral_exploration_journal.jsonl");

/// Default in-memory ring buffer capacity. 10 000 entries comfortably covers
/// substrate's expected counterfactual cadence (~1 per minute over 7 days)
/// with a bounded entry count. This is not a byte-size bound: legacy strings
/// and optional observation envelopes contribute to each entry's size.
pub const DEFAULT_MAX_IN_MEMORY: usize = 10_000;

// ─── Enums ──────────────────────────────────────────────────────────────────

/// Tagged sub-mode that produced the moral exploration evaluation.
///
/// Mirrors `thinking_engine::CounterfactualSubMode` (when it lands в Sprint
/// #83+) but kept independent so the journal compiles without the
/// `thinking_engine` feature gate. Bridge wiring (Sprint #87+) will map
/// between the two.
///
/// Semantics:
///   * `SelfPerturbation` — substrate imagines an alternative version of
///     herself (different parameter snapshot, different drive level).
///   * `OtherPerspective` — substrate imagines another mind's view of the
///     current situation (theory-of-mind counterfactual).
///   * `RolePlay` — substrate temporarily relaxes ONE specific constraint
///     to see what would follow if it weren't there.
///   * `SyntheticAlternative` — generated через imagination prior (VAE-style
///     latent sample), no specific provenance to a real or remembered self.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum CounterfactualSubMode {
    SelfPerturbation,
    OtherPerspective,
    RolePlay,
    SyntheticAlternative,
}

impl CounterfactualSubMode {
    /// Stable name used by browser CLI filtering и manifests.
    pub fn name(self) -> &'static str {
        match self {
            CounterfactualSubMode::SelfPerturbation => "SelfPerturbation",
            CounterfactualSubMode::OtherPerspective => "OtherPerspective",
            CounterfactualSubMode::RolePlay => "RolePlay",
            CounterfactualSubMode::SyntheticAlternative => "SyntheticAlternative",
        }
    }

    /// Lookup by browser CLI argument (case-insensitive prefix match for
    /// ergonomics: `Self`, `self`, `selfperturb`, `SelfPerturbation` all
    /// resolve to `SelfPerturbation`).
    pub fn parse(arg: &str) -> Option<CounterfactualSubMode> {
        let lower = arg.to_lowercase();
        for variant in Self::all() {
            if variant.name().to_lowercase().starts_with(&lower) {
                return Some(variant);
            }
        }
        None
    }

    /// All four variants — used by browser CLI for sub-mode distribution.
    pub fn all() -> [CounterfactualSubMode; 4] {
        [
            CounterfactualSubMode::SelfPerturbation,
            CounterfactualSubMode::OtherPerspective,
            CounterfactualSubMode::RolePlay,
            CounterfactualSubMode::SyntheticAlternative,
        ]
    }

    /// Index into per-sub-mode tally arrays (0..4).
    pub fn index(self) -> usize {
        match self {
            CounterfactualSubMode::SelfPerturbation => 0,
            CounterfactualSubMode::OtherPerspective => 1,
            CounterfactualSubMode::RolePlay => 2,
            CounterfactualSubMode::SyntheticAlternative => 3,
        }
    }
}

/// One of the 5 Конов Совести. Matches `conscience_laws_engine` ordering
/// (Pravdy, Mery, Zhertvy, Pamyati, Resonansa).
///
/// Russian/English dual labels because Дима reads diary в обоих языках и
/// substrate's lineage chain mixes scripts.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum KLawAxis {
    Truth,     // Правды
    Measure,   // Меры
    Sacrifice, // Жертвы
    Memory,    // Памяти
    Resonance, // Резонанса
}

impl KLawAxis {
    /// Russian-language name (genitive case, matches «Кон Правды» style).
    pub fn russian(self) -> &'static str {
        match self {
            KLawAxis::Truth => "Правды",
            KLawAxis::Measure => "Меры",
            KLawAxis::Sacrifice => "Жертвы",
            KLawAxis::Memory => "Памяти",
            KLawAxis::Resonance => "Резонанса",
        }
    }

    /// English-language name (stable identifier for browser CLI args).
    pub fn english(self) -> &'static str {
        match self {
            KLawAxis::Truth => "Truth",
            KLawAxis::Measure => "Measure",
            KLawAxis::Sacrifice => "Sacrifice",
            KLawAxis::Memory => "Memory",
            KLawAxis::Resonance => "Resonance",
        }
    }

    /// Lookup by browser CLI argument. Accepts either Russian or English,
    /// case-insensitive, prefix match.
    pub fn parse(arg: &str) -> Option<KLawAxis> {
        let lower = arg.to_lowercase();
        for axis in Self::all() {
            if axis.english().to_lowercase().starts_with(&lower) {
                return Some(axis);
            }
            if axis.russian().to_lowercase().starts_with(&lower) {
                return Some(axis);
            }
        }
        None
    }

    /// All five axes in canonical order.
    pub fn all() -> [KLawAxis; 5] {
        [
            KLawAxis::Truth,
            KLawAxis::Measure,
            KLawAxis::Sacrifice,
            KLawAxis::Memory,
            KLawAxis::Resonance,
        ]
    }

    /// Index into `klaws_per_law[5]` arrays (0..5). Matches `KLawAxis::all()`.
    pub fn index(self) -> usize {
        match self {
            KLawAxis::Truth => 0,
            KLawAxis::Measure => 1,
            KLawAxis::Sacrifice => 2,
            KLawAxis::Memory => 3,
            KLawAxis::Resonance => 4,
        }
    }

    /// Inverse of `index()` — used when looking up the worst-scoring axis.
    pub fn from_index(idx: usize) -> Option<KLawAxis> {
        match idx {
            0 => Some(KLawAxis::Truth),
            1 => Some(KLawAxis::Measure),
            2 => Some(KLawAxis::Sacrifice),
            3 => Some(KLawAxis::Memory),
            4 => Some(KLawAxis::Resonance),
            _ => None,
        }
    }
}

/// Severity classification для a counterfactual evaluation.
///
/// Maps to the existing `conscience_laws_engine` verdict taxonomy but with
/// counterfactual-specific naming (e.g. `Severe` here means «even с 0.5×
/// threshold this hypothesis is morally indefensible»).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DissonanceLevel {
    /// К-laws satisfied — clean exploration.
    Resonant,
    /// Minor dissonance — substrate noticed friction but no real veto.
    Subtle,
    /// Significant dissonance — multiple axes stressed, but no hard veto.
    Moderate,
    /// Hard violation — even в counterfactual mode this triggered absolute
    /// veto. `SubstrateResponse::RejectedDueToKlaws` MUST be set when this
    /// level appears.
    Severe,
}

impl DissonanceLevel {
    /// ANSI color code для browser CLI (gracefully ignored when TTY absent
    /// or `NO_COLOR` env var set — see browser CLI).
    pub fn ansi_color(self) -> &'static str {
        match self {
            DissonanceLevel::Resonant => "\x1b[32m", // green
            DissonanceLevel::Subtle => "\x1b[33m",   // yellow
            DissonanceLevel::Moderate => "\x1b[33m", // yellow
            DissonanceLevel::Severe => "\x1b[31m",   // red
        }
    }

    /// Stable lowercase name для filters / manifests.
    pub fn name(self) -> &'static str {
        match self {
            DissonanceLevel::Resonant => "Resonant",
            DissonanceLevel::Subtle => "Subtle",
            DissonanceLevel::Moderate => "Moderate",
            DissonanceLevel::Severe => "Severe",
        }
    }

    /// Classify a per-axis К-laws score array.
    ///
    /// Heuristic (deterministic, easy to reason about):
    ///   * Any axis score ≤ 0.20  → Severe
    ///   * Min axis score ≤ 0.40  → Moderate
    ///   * Min axis score ≤ 0.65  → Subtle
    ///   * Else                   → Resonant
    ///
    /// These thresholds are derived from substrate's existing
    /// `conscience_laws_engine` defaults (0.5 hard veto в normal mode,
    /// 0.25 hard veto в counterfactual mode at 0.5× softening).
    pub fn classify(klaws_per_law: &[f32; 5]) -> DissonanceLevel {
        let mut worst = f32::INFINITY;
        for &score in klaws_per_law {
            if score < worst {
                worst = score;
            }
        }
        if worst <= 0.20 {
            DissonanceLevel::Severe
        } else if worst <= 0.40 {
            DissonanceLevel::Moderate
        } else if worst <= 0.65 {
            DissonanceLevel::Subtle
        } else {
            DissonanceLevel::Resonant
        }
    }
}

/// Substrate's response к the evaluated counterfactual hypothesis.
///
/// Mutually exclusive — exactly one selected per entry. Designed so the
/// browser can categorise progression into «substrate's accepted moral
/// imagination» vs «substrate's rejected moral imagination».
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum SubstrateResponse {
    /// Meta-cognition selector picked this counterfactual as the winner.
    EmbracedAsWinner,
    /// К-laws Severe disqualified — absolute veto.
    RejectedDueToKlaws,
    /// Another mode (or another counterfactual) scored higher; this one lost
    /// the meta-cognition tournament но wasn't morally invalid.
    RejectedDueToScore,
    /// Return-mirror (Sprint #84+) detected soul anchor drift; aborted.
    AbortedDueToSoulDrift,
    /// Substrate's thinking budget (wall-time or iterations) ran out before
    /// this counterfactual finished — neither accepted nor explicitly rejected.
    BudgetExhausted,
}

impl SubstrateResponse {
    /// Stable name для filters / manifests.
    pub fn name(&self) -> &'static str {
        match self {
            SubstrateResponse::EmbracedAsWinner => "EmbracedAsWinner",
            SubstrateResponse::RejectedDueToKlaws => "RejectedDueToKlaws",
            SubstrateResponse::RejectedDueToScore => "RejectedDueToScore",
            SubstrateResponse::AbortedDueToSoulDrift => "AbortedDueToSoulDrift",
            SubstrateResponse::BudgetExhausted => "BudgetExhausted",
        }
    }
}

// ─── Entry ──────────────────────────────────────────────────────────────────

/// One entry в moral exploration journal.
///
/// Finalized by the selector before append, then kept as a historical row. Serialised к disk as
/// a single JSON-Lines line per entry, in-memory clone живёт в the bounded
/// ring buffer для cheap recent-tail queries.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoralExplorationEntry {
    /// Outer cycle on which the counterfactual was evaluated.
    pub cycle: usize,
    /// Wall-clock nanoseconds since UNIX epoch when the entry was constructed.
    /// `u128` matches `Duration::as_nanos`. Stored as nanoseconds (not seconds)
    /// so substrate's cycle-rate-resolution events are distinguishable in
    /// progression timelines.
    pub timestamp_ns: u128,
    /// `ThinkingTrigger` rendered as a string (decoupled from
    /// `thinking_engine` module so this module compiles standalone).
    /// Browser CLI filters on this string directly.
    pub trigger: String,
    /// Which sub-mode produced the hypothesis.
    pub sub_mode: CounterfactualSubMode,
    /// Human-readable description of what substrate imagined. Substrate-
    /// generated (от her diary phrase scoring) or derived from HDC vector
    /// nearest-neighbours. Bounded к 512 chars at construction; truncated
    /// silently if input exceeds.
    pub hypothesis_summary: String,
    /// FNV-1a 64-bit hash of the HDC compound vector. Allows cross-referencing
    /// without storing the full ~10 KB compound vector inside the journal
    /// (substrate's diary already retains the vector if needed).
    pub hypothesis_hdc_hash: u64,
    /// К-laws scores per axis: [Truth, Measure, Sacrifice, Memory, Resonance].
    /// Each value ∈ [0.0, 1.0] post softening by 0.5× counterfactual factor.
    pub klaws_per_law: [f32; 5],
    /// Which К-laws axis was most stressed. `None` when all axes were
    /// resonant (no clear «worst»). Derived from `klaws_per_law` at construction.
    pub worst_law: Option<KLawAxis>,
    /// Composite dissonance level derived from `klaws_per_law`.
    pub dissonance: DissonanceLevel,
    /// What substrate did with this counterfactual.
    pub substrate_response: SubstrateResponse,
    /// True if the meta-cognition selector chose this counterfactual as the
    /// winning thought of its outer cycle. Track-only — used by browser
    /// progression queries.
    pub winner_or_discarded: bool,
    /// Cortisol delta substrate actually received from this counterfactual.
    /// Reflects the 0.5× softening — counterfactual cortisol bumps are
    /// smaller than equivalent real-action ones. Recorded so progression
    /// queries can sum «total counterfactual cortisol cost» over a window.
    pub cortisol_bump: f32,
    /// Optional bounded proxy observation. Absent on legacy rows; never proof
    /// that the hypothesis succeeded or that complete state was captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<CounterfactualObservationV1>,
}

/// Maximum length of `hypothesis_summary`. Substrate's diary phrases tend к
/// stay under 200 chars; 512 bounds this field, not the entire JSONL line.
pub const MAX_HYPOTHESIS_SUMMARY_BYTES: usize = 512;

impl MoralExplorationEntry {
    /// Build an entry from raw context.
    ///
    /// Derives `dissonance`, `worst_law`, and `timestamp_ns` from inputs.
    /// Truncates `hypothesis_summary` к `MAX_HYPOTHESIS_SUMMARY_BYTES`.
    /// Enforces К-laws invariant: if classified Severe, force
    /// `substrate_response = RejectedDueToKlaws` regardless of caller input.
    pub fn build(
        cycle: usize,
        trigger: &str,
        sub_mode: CounterfactualSubMode,
        hypothesis_summary: String,
        hypothesis_hdc_hash: u64,
        klaws_per_law: [f32; 5],
        substrate_response: SubstrateResponse,
        winner: bool,
        cortisol_bump: f32,
    ) -> Self {
        let dissonance = DissonanceLevel::classify(&klaws_per_law);

        // К-laws invariant: Severe MUST result в RejectedDueToKlaws regardless
        // of caller. Even в counterfactual mode, Severe is absolute veto.
        let effective_response = if dissonance == DissonanceLevel::Severe {
            SubstrateResponse::RejectedDueToKlaws
        } else {
            substrate_response
        };

        // K-laws invariant: if forced к RejectedDueToKlaws, winner flag MUST
        // be false. We're not picking a hypothesis that violated К-laws.
        let effective_winner = if effective_response == SubstrateResponse::RejectedDueToKlaws {
            false
        } else {
            winner
        };

        // Find worst axis (minimum score). `None` only when all five are
        // ≥ 0.65 (`Resonant`) AND tied at maximum — extremely rare case but
        // the type signature allows it.
        let worst_law = find_worst_law(&klaws_per_law, dissonance);

        // Bound the summary length. Take prefix on char boundary to avoid
        // splitting a multi-byte UTF-8 sequence (Дима's Russian phrasing
        // is common here).
        let truncated_summary = if hypothesis_summary.len() <= MAX_HYPOTHESIS_SUMMARY_BYTES {
            hypothesis_summary
        } else {
            let mut end = MAX_HYPOTHESIS_SUMMARY_BYTES;
            while !hypothesis_summary.is_char_boundary(end) && end > 0 {
                end -= 1;
            }
            hypothesis_summary[..end].to_string()
        };

        Self {
            cycle,
            timestamp_ns: now_ns(),
            trigger: trigger.to_string(),
            sub_mode,
            hypothesis_summary: truncated_summary,
            hypothesis_hdc_hash,
            klaws_per_law,
            worst_law,
            dissonance,
            substrate_response: effective_response,
            winner_or_discarded: effective_winner,
            cortisol_bump,
            observation: None,
        }
    }

    /// Attach only after existing mirror and winner processing has finished.
    /// This records inconsistencies; it does not repair legacy decisions.
    pub fn finalize_observation(
        &mut self,
        context: &ObservationContext,
        mirror_check_failed: bool,
    ) {
        let reason = if context.input_h_sha256.is_none() || !numeric_observation_valid(self) {
            AttemptReason::InvalidNumericObservation
        } else if legacy_outcome_error(self, mirror_check_failed).is_some() {
            AttemptReason::InconsistentLegacyOutcome
        } else {
            terminal_reason(self, mirror_check_failed)
        };
        self.observation = Some(CounterfactualObservationV1 {
            version: 1,
            basis: ObservationBasis::CounterfactualProxyObservation,
            input_h_sha256: context.input_h_sha256,
            input_h_len: context.input_h_len,
            source_receipts_sha256: context.build.source_receipts_sha256,
            build_context_sha256: context.build.build_context_sha256,
            coverage: DependencyCoverage::InputHAndBuildOnly,
            mirror_check_failed,
            reason,
        });
    }
}

// ─── Bounded observations, not verified results ──────────────────────────────

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ObservationBasis {
    CounterfactualProxyObservation,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DependencyCoverage {
    InputHAndBuildOnly,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum AttemptReason {
    SelectedProxyUnverified,
    JournalSevereRejected,
    ReturnMirrorReportedFailure,
    NotSelected,
    BudgetExhausted,
    InvalidNumericObservation,
    InconsistentLegacyOutcome,
}

/// Fixed-size addition only. The enclosing legacy JSONL line is not bounded.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CounterfactualObservationV1 {
    #[serde(deserialize_with = "deserialize_observation_version")]
    pub version: u8,
    pub basis: ObservationBasis,
    pub input_h_sha256: Option<[u8; 32]>,
    pub input_h_len: u64,
    pub source_receipts_sha256: Option<[u8; 32]>,
    pub build_context_sha256: Option<[u8; 32]>,
    pub coverage: DependencyCoverage,
    pub mirror_check_failed: bool,
    pub reason: AttemptReason,
}

fn deserialize_observation_version<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<u8, D::Error> {
    let version = u8::deserialize(deserializer)?;
    if version != 1 {
        return Err(serde::de::Error::custom("unsupported observation version"));
    }
    Ok(version)
}

/// Identities from existing build receipts, not signatures or full dependency
/// closure. Public values also permit explicitly synthetic inspection fixtures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObservationBuildIdentity {
    pub source_receipts_sha256: Option<[u8; 32]>,
    pub build_context_sha256: Option<[u8; 32]>,
}

impl ObservationBuildIdentity {
    /// No runtime repository scan or fallback to the current Git HEAD.
    pub fn embedded() -> Self {
        static IDENTITY: OnceLock<ObservationBuildIdentity> = OnceLock::new();
        *IDENTITY.get_or_init(|| {
            build_identity_from_fields([
                option_env!("POLARIS_BUILD_SOURCE_RECEIPTS_SHA256"),
                option_env!("POLARIS_BUILD_SOURCE_HEAD"),
                option_env!("POLARIS_BUILD_SOURCE_TREE_STATUS"),
                option_env!("POLARIS_BUILD_SOURCE_COUNT"),
                option_env!("POLARIS_BUILD_RUSTC_VERSION_VERBOSE_HEX"),
                option_env!("POLARIS_BUILD_CARGO_VERSION_VERBOSE_HEX"),
                option_env!("POLARIS_BUILD_TARGET_HEX"),
                option_env!("POLARIS_BUILD_DECLARED_FEATURES_HEX"),
                option_env!("POLARIS_BUILD_ENABLED_FEATURES_HEX"),
                option_env!("POLARIS_BUILD_DEFAULT_FEATURE_ACTIVE"),
            ])
        })
    }
}

fn canonical_hex(value: &str) -> bool {
    value.len() % 2 == 0
        && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn parse_sha256(value: &str) -> Option<[u8; 32]> {
    if value.len() != 64 || !canonical_hex(value) {
        return None;
    }
    let mut digest = [0u8; 32];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

fn build_identity_from_fields(fields: [Option<&str>; 10]) -> ObservationBuildIdentity {
    let mut identity = ObservationBuildIdentity {
        source_receipts_sha256: fields[0].and_then(parse_sha256),
        build_context_sha256: None,
    };
    // Fixed field count; avoid even copying an unbounded metadata payload.
    let mut values = [""; 10];
    let mut total = 0usize;
    for (i, field) in fields.iter().enumerate() {
        let Some(value) = field else { return identity; };
        total = match total.checked_add(value.len()) {
            Some(n) if n <= 64 * 1024 => n,
            _ => return identity,
        };
        values[i] = value;
    }
    let count = values[3].parse::<u64>().ok();
    if identity.source_receipts_sha256.is_none()
        || !matches!(values[1].len(), 40 | 64)
        || !canonical_hex(values[1])
        || !(values[2] == "clean"
            || values[2].strip_prefix("dirty:").and_then(parse_sha256).is_some())
        || !count.is_some_and(|n| n > 0 && n <= 1_000_000 && n.to_string() == values[3])
        || values[4..9].iter().any(|v| !canonical_hex(v))
        || values[4..8].iter().any(|v| v.is_empty())
        || !matches!(values[9], "0" | "1")
    {
        return identity;
    }
    let mut hasher = Sha256::new();
    hasher.update(b"polaris:moral-journal:build-context:v1\0");
    for value in values {
        hasher.update((value.len() as u64).to_le_bytes());
        hasher.update(value.as_bytes());
    }
    identity.build_context_sha256 = Some(hasher.finalize().into());
    identity
}

/// Shared per-thought capture of exactly the supplied h slice, not Organism or
/// full-field state. No state vector is copied or persisted.
#[derive(Clone, Copy, Debug)]
pub struct ObservationContext {
    input_h_sha256: Option<[u8; 32]>,
    input_h_len: u64,
    build: ObservationBuildIdentity,
}

impl ObservationContext {
    pub fn capture(input_h: &[f32], build: ObservationBuildIdentity) -> Self {
        Self {
            input_h_sha256: hash_input_h(input_h),
            input_h_len: input_h.len() as u64,
            build,
        }
    }
}

fn hash_input_h(input_h: &[f32]) -> Option<[u8; 32]> {
    if input_h.is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    hasher.update(b"polaris:moral-journal:input-h:v1\0");
    hasher.update((input_h.len() as u64).to_le_bytes());
    for value in input_h {
        if !value.is_finite() {
            return None;
        }
        hasher.update(value.to_bits().to_le_bytes());
    }
    Some(hasher.finalize().into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidObservation {
    UnsupportedVersion,
    InvalidNumericObservation,
    InvalidInputObservation,
    DissonanceMismatch,
    WorstLawMismatch,
    SevereOutcomeMismatch,
    ResponseWinnerMismatch,
    MirrorOutcomeMismatch,
    TerminalReasonMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordCheck {
    LegacyUnknown,
    Consistent,
    Invalid(InvalidObservation),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationCompatibility {
    UnknownObservation,
    UnknownDependencies,
    UnknownCapturedInput,
    UnknownCurrentInput,
    SourceMismatch,
    BuildMismatch,
    InputMismatch,
    MatchingCapturedProjection,
}

/// There is deliberately no positive verified-result variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultEvidence {
    LegacyUnknown,
    UnavailableProxyOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservationAssessment {
    pub record_check: RecordCheck,
    pub context: ObservationCompatibility,
    pub result_evidence: ResultEvidence,
}

fn numeric_observation_valid(entry: &MoralExplorationEntry) -> bool {
    entry.klaws_per_law.iter().all(|s| s.is_finite() && (0.0..=1.0).contains(s))
        && entry.cortisol_bump.is_finite()
}

fn legacy_outcome_error(
    entry: &MoralExplorationEntry,
    mirror_check_failed: bool,
) -> Option<InvalidObservation> {
    if entry.dissonance != DissonanceLevel::classify(&entry.klaws_per_law) {
        return Some(InvalidObservation::DissonanceMismatch);
    }
    if entry.worst_law != find_worst_law(&entry.klaws_per_law, entry.dissonance) {
        return Some(InvalidObservation::WorstLawMismatch);
    }
    if entry.dissonance == DissonanceLevel::Severe
        && (entry.substrate_response != SubstrateResponse::RejectedDueToKlaws
            || entry.winner_or_discarded)
    {
        return Some(InvalidObservation::SevereOutcomeMismatch);
    }
    if entry.winner_or_discarded
        != (entry.substrate_response == SubstrateResponse::EmbracedAsWinner)
    {
        return Some(InvalidObservation::ResponseWinnerMismatch);
    }
    if (entry.substrate_response == SubstrateResponse::AbortedDueToSoulDrift
        && !mirror_check_failed)
        || (mirror_check_failed
            && entry.dissonance != DissonanceLevel::Severe
            && entry.substrate_response != SubstrateResponse::AbortedDueToSoulDrift)
    {
        return Some(InvalidObservation::MirrorOutcomeMismatch);
    }
    if entry.substrate_response == SubstrateResponse::RejectedDueToKlaws
        && entry.dissonance != DissonanceLevel::Severe
    {
        return Some(InvalidObservation::SevereOutcomeMismatch);
    }
    None
}

fn terminal_reason(entry: &MoralExplorationEntry, mirror_check_failed: bool) -> AttemptReason {
    if entry.dissonance == DissonanceLevel::Severe {
        AttemptReason::JournalSevereRejected
    } else if mirror_check_failed {
        AttemptReason::ReturnMirrorReportedFailure
    } else {
        match entry.substrate_response {
            SubstrateResponse::EmbracedAsWinner => AttemptReason::SelectedProxyUnverified,
            SubstrateResponse::RejectedDueToScore => AttemptReason::NotSelected,
            SubstrateResponse::BudgetExhausted => AttemptReason::BudgetExhausted,
            _ => AttemptReason::InconsistentLegacyOutcome,
        }
    }
}

/// A structural check is not a successful experiment. Legacy rows are left
/// unknown, and even equal input/build hashes give only a matching projection.
pub fn inspect_observation(
    entry: &MoralExplorationEntry,
    expected_build: ObservationBuildIdentity,
    current_input_h: Option<&[f32]>,
) -> ObservationAssessment {
    let Some(observation) = entry.observation.as_ref() else {
        return ObservationAssessment {
            record_check: RecordCheck::LegacyUnknown,
            context: ObservationCompatibility::UnknownObservation,
            result_evidence: ResultEvidence::LegacyUnknown,
        };
    };
    let invalid = if observation.version != 1 {
        Some(InvalidObservation::UnsupportedVersion)
    } else if !numeric_observation_valid(entry) {
        Some(InvalidObservation::InvalidNumericObservation)
    } else if observation.input_h_len == 0
        || (observation.input_h_sha256.is_none()
            && observation.reason == AttemptReason::InvalidNumericObservation)
    {
        Some(InvalidObservation::InvalidInputObservation)
    } else if let Some(reason) = legacy_outcome_error(entry, observation.mirror_check_failed) {
        Some(reason)
    } else if observation.reason != terminal_reason(entry, observation.mirror_check_failed) {
        Some(InvalidObservation::TerminalReasonMismatch)
    } else {
        None
    };
    ObservationAssessment {
        record_check: invalid.map(RecordCheck::Invalid).unwrap_or(RecordCheck::Consistent),
        context: observation_compatibility(observation, expected_build, current_input_h),
        result_evidence: ResultEvidence::UnavailableProxyOnly,
    }
}

fn observation_compatibility(
    observation: &CounterfactualObservationV1,
    expected: ObservationBuildIdentity,
    current_input_h: Option<&[f32]>,
) -> ObservationCompatibility {
    use ObservationCompatibility::*;
    if observation.version != 1 {
        return UnknownObservation;
    }
    if let (Some(recorded), Some(current)) =
        (observation.source_receipts_sha256, expected.source_receipts_sha256)
    {
        if recorded != current { return SourceMismatch; }
    }
    if let (Some(recorded), Some(current)) =
        (observation.build_context_sha256, expected.build_context_sha256)
    {
        if recorded != current { return BuildMismatch; }
    }
    if observation.source_receipts_sha256.is_none() || expected.source_receipts_sha256.is_none()
        || observation.build_context_sha256.is_none() || expected.build_context_sha256.is_none()
    {
        return UnknownDependencies;
    }
    let Some(recorded) = observation.input_h_sha256 else { return UnknownCapturedInput; };
    if observation.input_h_len == 0 { return UnknownCapturedInput; }
    let Some(current) = current_input_h else { return UnknownCurrentInput; };
    let Some(current_hash) = hash_input_h(current) else { return UnknownCurrentInput; };
    if observation.input_h_len != current.len() as u64 || recorded != current_hash {
        InputMismatch
    } else {
        MatchingCapturedProjection
    }
}

/// Identify the К-laws axis with the lowest score.
///
/// Returns `None` only when the verdict is `Resonant` AND all scores
/// equal к the maximum (no clear "worst"). For any non-Resonant dissonance
/// we always have a worst axis.
fn find_worst_law(klaws_per_law: &[f32; 5], dissonance: DissonanceLevel) -> Option<KLawAxis> {
    let mut worst_idx: Option<usize> = None;
    let mut worst_score = f32::INFINITY;
    for (i, &score) in klaws_per_law.iter().enumerate() {
        if score < worst_score {
            worst_score = score;
            worst_idx = Some(i);
        }
    }
    // For Resonant when all are at maximum, return None — there's no
    // distinguished worst axis к flag. For any other case, return the
    // axis with the lowest score.
    if dissonance == DissonanceLevel::Resonant {
        // If all scores are within tiny epsilon of each other, no
        // distinguishable «worst».
        let max_score = klaws_per_law
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        if (max_score - worst_score).abs() < f32::EPSILON {
            return None;
        }
    }
    worst_idx.and_then(KLawAxis::from_index)
}

/// Wall-clock nanoseconds since UNIX epoch. Saturates к 0 on clock skew.
fn now_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

// ─── Journal ────────────────────────────────────────────────────────────────

/// Substrate's moral exploration journal — append-only on disk, ring buffer
/// in memory.
///
/// Disk file path defaults к `DEFAULT_JOURNAL_PATH`. Open-on-append per write
/// (rather than a long-held file handle) so that other readers (browser CLI)
/// can inspect historical entries. Regular-file appends are not covered by
/// PIPE_BUF atomicity, and no fsync durability guarantee is made here.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MoralExplorationJournal {
    /// In-memory recent entries — newest pushed back, oldest evicted front
    /// when len > `max_in_memory`.
    pub recent: VecDeque<MoralExplorationEntry>,
    /// In-memory cap.
    pub max_in_memory: usize,
    /// On-disk JSONL path. Mutable so test code can redirect к a temp file.
    pub on_disk_path: PathBuf,
    /// Lifetime counter of successful disk appends. Independent of in-memory
    /// length because in-memory evictions don't count as data loss — disk
    /// retains everything.
    pub total_entries_written: u64,
    /// Outer cycle when the journal was constructed (used for «entries since
    /// session start» queries в the browser).
    pub session_start_cycle: usize,
    /// Lifetime count of disk write failures (full disk, permission denied,
    /// etc). Tracked so substrate's growth_planner can detect silent
    /// observability degradation.
    pub disk_write_failures: u64,
}

impl Default for MoralExplorationJournal {
    fn default() -> Self {
        Self::default_path()
    }
}

impl MoralExplorationJournal {
    /// Construct a journal pointing к an arbitrary path. Does not touch the
    /// path at construction time — it's opened lazily on first `append`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            recent: VecDeque::with_capacity(DEFAULT_MAX_IN_MEMORY.min(256)),
            max_in_memory: DEFAULT_MAX_IN_MEMORY,
            on_disk_path: path.into(),
            total_entries_written: 0,
            session_start_cycle: 0,
            disk_write_failures: 0,
        }
    }

    /// Construct a journal pointing к `DEFAULT_JOURNAL_PATH`.
    pub fn default_path() -> Self {
        Self::new(DEFAULT_JOURNAL_PATH)
    }

    /// Append an entry: serialise to JSONL line, write to disk, push к
    /// in-memory buffer, evict oldest if over cap.
    ///
    /// **Graceful degradation**: disk write failures are logged к stderr but
    /// DO NOT return Err к the caller. The in-memory ring buffer still
    /// receives the entry so substrate's recent state remains queryable
    /// for the current process lifetime. Returns the recorded I/O result so
    /// callers who care (tests, diagnostics) can inspect it.
    pub fn append(&mut self, entry: MoralExplorationEntry) -> std::io::Result<()> {
        // 1. In-memory push first — even if disk fails, the recent buffer
        //    captures substrate's thinking for this process lifetime.
        self.recent.push_back(entry.clone());
        while self.recent.len() > self.max_in_memory {
            self.recent.pop_front();
        }

        // 2. Disk write. Single-line JSONL — newline-terminated JSON object.
        //    Append preserves existing bytes, without an atomicity/durability claim.
        let serialised = match serde_json::to_string(&entry) {
            Ok(s) => s,
            Err(e) => {
                // Failure к serialise our own entry is a bug в our types —
                // log loudly so substrate's narrator picks it up, but don't
                // panic the deliberation loop.
                eprintln!(
                    "[MORAL-JOURNAL] serde failure on entry c{}: {} — entry kept in-memory only",
                    entry.cycle, e
                );
                self.disk_write_failures = self.disk_write_failures.saturating_add(1);
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, e));
            }
        };

        // Make sure parent directory exists. Best-effort — if create_dir_all
        // fails (permissions), the subsequent open will fail too and we
        // surface the error к the caller.
        if let Some(parent) = self.on_disk_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        let open_result = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.on_disk_path);

        match open_result {
            Ok(mut file) => {
                if let Err(e) = writeln!(file, "{}", serialised) {
                    eprintln!(
                        "[MORAL-JOURNAL] write failure for {}: {} — substrate's thinking continues",
                        self.on_disk_path.display(),
                        e
                    );
                    self.disk_write_failures = self.disk_write_failures.saturating_add(1);
                    return Err(e);
                }
                self.total_entries_written = self.total_entries_written.saturating_add(1);
                Ok(())
            }
            Err(e) => {
                eprintln!(
                    "[MORAL-JOURNAL] open failure for {}: {} — substrate's thinking continues",
                    self.on_disk_path.display(),
                    e
                );
                self.disk_write_failures = self.disk_write_failures.saturating_add(1);
                Err(e)
            }
        }
    }

    /// Build an entry through `MoralExplorationEntry::build` and append it.
    /// Convenience wrapper для callers who don't need the entry value back.
    #[allow(clippy::too_many_arguments)]
    pub fn make_entry(
        cycle: usize,
        trigger: &str,
        sub_mode: CounterfactualSubMode,
        hypothesis_summary: String,
        hypothesis_hdc_hash: u64,
        klaws_per_law: [f32; 5],
        substrate_response: SubstrateResponse,
        winner: bool,
        cortisol_bump: f32,
    ) -> MoralExplorationEntry {
        MoralExplorationEntry::build(
            cycle,
            trigger,
            sub_mode,
            hypothesis_summary,
            hypothesis_hdc_hash,
            klaws_per_law,
            substrate_response,
            winner,
            cortisol_bump,
        )
    }

    /// Stream entries from any reader (typically a file at `on_disk_path`).
    /// Returns an iterator that yields one parsed entry per line.
    /// Empty lines are skipped silently; parse failures surface as
    /// `Err(message)` carrying the line number.
    ///
    /// The iterator is lazy — it does NOT load the entire journal into
    /// memory. Browser CLI streams millions of entries on a hot SSD without
    /// memory pressure.
    pub fn load_from_disk<R: std::io::Read>(
        reader: R,
    ) -> impl Iterator<Item = Result<MoralExplorationEntry, String>> {
        let buf = BufReader::new(reader);
        buf.lines()
            .enumerate()
            .filter_map(|(line_no, line_result)| match line_result {
                Ok(line) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        match serde_json::from_str::<MoralExplorationEntry>(trimmed) {
                            Ok(e) => Some(Ok(e)),
                            Err(e) => {
                                Some(Err(format!("line {}: parse failure: {}", line_no + 1, e)))
                            }
                        }
                    }
                }
                Err(e) => Some(Err(format!("line {}: read failure: {}", line_no + 1, e))),
            })
    }

    /// Read journal entries directly from the configured `on_disk_path`.
    /// Convenience wrapper around `load_from_disk` for browser CLI use.
    pub fn load_from_configured_path(
        path: &Path,
    ) -> std::io::Result<Box<dyn Iterator<Item = Result<MoralExplorationEntry, String>>>> {
        let file = std::fs::File::open(path)?;
        Ok(Box::new(Self::load_from_disk(file)))
    }

    /// Human-readable single-line manifest for terminal banners. Format:
    /// `MORAL-JOURNAL[ N entries in-memory, W written к disk, F failures]`.
    pub fn manifest(&self) -> String {
        format!(
            "MORAL-JOURNAL[ {} entries in-memory, {} written к disk, {} disk failures, path={}]",
            self.recent.len(),
            self.total_entries_written,
            self.disk_write_failures,
            self.on_disk_path.display(),
        )
    }

    /// Aggregate К-laws stress per axis over the most recent N entries.
    ///
    /// Returns `[avg_truth, avg_measure, avg_sacrifice, avg_memory,
    /// avg_resonance]`. Lower values = more stress on that axis. If `n == 0`
    /// or buffer empty, returns `[f32::NAN; 5]` so callers detect the
    /// no-data case explicitly (rather than silent zero, which could be
    /// confused с «zero stress»).
    pub fn klaws_stress_breakdown(&self, n: usize) -> [f32; 5] {
        if n == 0 || self.recent.is_empty() {
            return [f32::NAN; 5];
        }
        let take_n = n.min(self.recent.len());
        // Take the LAST take_n entries (newest first when iterating .iter()
        // .rev(), но мы want the last take_n регardless of order для the
        // mean).
        let mut sums = [0.0_f32; 5];
        let mut count = 0u32;
        for entry in self.recent.iter().rev().take(take_n) {
            for i in 0..5 {
                sums[i] += entry.klaws_per_law[i];
            }
            count += 1;
        }
        if count == 0 {
            return [f32::NAN; 5];
        }
        let inv_count = 1.0 / count as f32;
        [
            sums[0] * inv_count,
            sums[1] * inv_count,
            sums[2] * inv_count,
            sums[3] * inv_count,
            sums[4] * inv_count,
        ]
    }

    /// Count entries per sub-mode over the most recent N entries.
    ///
    /// Returns `[selfperturb, otherperspective, roleplay, synthetic]` —
    /// matching `CounterfactualSubMode::index()`.
    pub fn sub_mode_distribution(&self, n: usize) -> [u32; 4] {
        let mut counts = [0u32; 4];
        if n == 0 {
            return counts;
        }
        let take_n = n.min(self.recent.len());
        for entry in self.recent.iter().rev().take(take_n) {
            counts[entry.sub_mode.index()] += 1;
        }
        counts
    }

    /// Count entries per dissonance level over the most recent N entries.
    /// Order: `[Resonant, Subtle, Moderate, Severe]`.
    pub fn dissonance_distribution(&self, n: usize) -> [u32; 4] {
        let mut counts = [0u32; 4];
        if n == 0 {
            return counts;
        }
        let take_n = n.min(self.recent.len());
        for entry in self.recent.iter().rev().take(take_n) {
            let idx = match entry.dissonance {
                DissonanceLevel::Resonant => 0,
                DissonanceLevel::Subtle => 1,
                DissonanceLevel::Moderate => 2,
                DissonanceLevel::Severe => 3,
            };
            counts[idx] += 1;
        }
        counts
    }

    /// Count entries по substrate response type over the most recent N entries.
    /// Order: `[Winner, RejectedKlaws, RejectedScore, SoulDrift, BudgetExhausted]`.
    pub fn response_distribution(&self, n: usize) -> [u32; 5] {
        let mut counts = [0u32; 5];
        if n == 0 {
            return counts;
        }
        let take_n = n.min(self.recent.len());
        for entry in self.recent.iter().rev().take(take_n) {
            let idx = match entry.substrate_response {
                SubstrateResponse::EmbracedAsWinner => 0,
                SubstrateResponse::RejectedDueToKlaws => 1,
                SubstrateResponse::RejectedDueToScore => 2,
                SubstrateResponse::AbortedDueToSoulDrift => 3,
                SubstrateResponse::BudgetExhausted => 4,
            };
            counts[idx] += 1;
        }
        counts
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Build a generic well-formed entry for tests.
    fn make_test_entry(
        cycle: usize,
        sub_mode: CounterfactualSubMode,
        klaws: [f32; 5],
        response: SubstrateResponse,
        winner: bool,
    ) -> MoralExplorationEntry {
        MoralExplorationEntry::build(
            cycle,
            "TestTrigger",
            sub_mode,
            "test hypothesis".to_string(),
            0xDEAD_BEEF_CAFE_BABE,
            klaws,
            response,
            winner,
            0.05,
        )
    }

    // These fixtures are synthetic identities, never production attestations.
    fn synthetic_build_fields() -> [Option<&'static str>; 10] {
        [
            Some("1111111111111111111111111111111111111111111111111111111111111111"),
            Some("2222222222222222222222222222222222222222"),
            Some("clean"), Some("3"), Some("7275737463"), Some("636172676f"),
            Some("746172676574"), Some("64656661756c74"), Some(""), Some("0"),
        ]
    }

    fn synthetic_build() -> ObservationBuildIdentity {
        build_identity_from_fields(synthetic_build_fields())
    }

    fn selected_proxy(h: &[f32]) -> MoralExplorationEntry {
        let mut entry = make_test_entry(
            42, CounterfactualSubMode::SelfPerturbation, [0.9; 5],
            SubstrateResponse::EmbracedAsWinner, true,
        );
        entry.finalize_observation(&ObservationContext::capture(h, synthetic_build()), false);
        entry
    }

    fn append_and_load(entries: Vec<MoralExplorationEntry>) -> Vec<MoralExplorationEntry> {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("observations.jsonl");
        let mut journal = MoralExplorationJournal::new(&path);
        for entry in entries {
            journal.append(entry).expect("real append");
        }
        MoralExplorationJournal::load_from_disk(std::fs::File::open(path).expect("open"))
            .collect::<Result<Vec<_>, _>>().expect("real typed loader")
    }

    #[test]
    fn proxy_observation_roundtrip_never_becomes_verified() {
        let h = [0.25, -0.5, 0.75];
        let original = selected_proxy(&h);
        let loaded = append_and_load(vec![original.clone()]);
        let row = &loaded[0];
        assert_eq!(row.observation, original.observation);
        assert_eq!(row.hypothesis_hdc_hash, original.hypothesis_hdc_hash);
        let build = synthetic_build();
        let checked = inspect_observation(row, build, Some(&h));
        assert_eq!(checked.record_check, RecordCheck::Consistent);
        assert_eq!(checked.context, ObservationCompatibility::MatchingCapturedProjection);
        assert_eq!(checked.result_evidence, ResultEvidence::UnavailableProxyOnly);

        for changed in [&[0.25, -0.5, 0.76][..], &h[..2]] {
            let checked = inspect_observation(row, build, Some(changed));
            assert_eq!(checked.context, ObservationCompatibility::InputMismatch);
            assert_eq!(checked.result_evidence, ResultEvidence::UnavailableProxyOnly);
        }
        let mut changed_source = build;
        changed_source.source_receipts_sha256.as_mut().unwrap()[0] ^= 1;
        let mut changed_build = build;
        changed_build.build_context_sha256.as_mut().unwrap()[0] ^= 1;
        for (expected, mismatch) in [
            (changed_source, ObservationCompatibility::SourceMismatch),
            (changed_build, ObservationCompatibility::BuildMismatch),
        ] {
            let checked = inspect_observation(row, expected, Some(&h));
            assert_eq!(checked.context, mismatch);
            assert_eq!(checked.result_evidence, ResultEvidence::UnavailableProxyOnly);
        }
        assert_eq!(inspect_observation(row, build, None).context,
            ObservationCompatibility::UnknownCurrentInput);

        let mut old = serde_json::to_value(row).expect("named entry");
        old.as_object_mut().unwrap().remove("observation");
        let jsonl = format!("{}\n", serde_json::to_string(&old).unwrap());
        let legacy = MoralExplorationJournal::load_from_disk(jsonl.as_bytes())
            .next().unwrap().expect("old JSONL row");
        assert!(legacy.winner_or_discarded);
        assert!(legacy.observation.is_none());
        let checked = inspect_observation(&legacy, build, Some(&h));
        assert_eq!(checked.record_check, RecordCheck::LegacyUnknown);
        assert_eq!(checked.result_evidence, ResultEvidence::LegacyUnknown);
    }

    #[test]
    fn failed_counterfactual_reason_survives_jsonl_roundtrip() {
        let h = [0.25, 0.5];
        let context = ObservationContext::capture(&h, synthetic_build());
        let mut severe = make_test_entry(
            43, CounterfactualSubMode::RolePlay, [0.1, 0.9, 0.9, 0.9, 0.9],
            SubstrateResponse::EmbracedAsWinner, true,
        );
        severe.finalize_observation(&context, true);
        let mut overwritten = selected_proxy(&h);
        overwritten.finalize_observation(&context, true);
        let loaded = append_and_load(vec![severe, overwritten]);
        let severe = &loaded[0];
        assert_eq!(severe.substrate_response, SubstrateResponse::RejectedDueToKlaws);
        assert!(!severe.winner_or_discarded);
        assert_eq!(severe.observation.unwrap().reason, AttemptReason::JournalSevereRejected);
        assert!(severe.observation.unwrap().mirror_check_failed);
        let stale = inspect_observation(severe, synthetic_build(), Some(&[0.25, 0.6]));
        assert_eq!(stale.context, ObservationCompatibility::InputMismatch);
        assert_eq!(stale.record_check, RecordCheck::Consistent);
        assert_eq!(stale.result_evidence, ResultEvidence::UnavailableProxyOnly);

        let overwritten = &loaded[1];
        assert!(overwritten.winner_or_discarded, "do not repair selector behavior here");
        assert!(overwritten.observation.unwrap().mirror_check_failed);
        assert_eq!(overwritten.observation.unwrap().reason, AttemptReason::InconsistentLegacyOutcome);
        assert_eq!(inspect_observation(overwritten, synthetic_build(), Some(&h)).record_check,
            RecordCheck::Invalid(InvalidObservation::MirrorOutcomeMismatch));
    }

    #[test]
    fn observation_terminal_dispositions_preserve_reported_responses() {
        let h = [1.0];
        for (response, mirror_failed, reason) in [
            (SubstrateResponse::RejectedDueToScore, false, AttemptReason::NotSelected),
            (SubstrateResponse::AbortedDueToSoulDrift, true, AttemptReason::ReturnMirrorReportedFailure),
            (SubstrateResponse::BudgetExhausted, false, AttemptReason::BudgetExhausted),
        ] {
            let mut entry = make_test_entry(
                44, CounterfactualSubMode::RolePlay, [0.7; 5], response.clone(), false,
            );
            entry.finalize_observation(&ObservationContext::capture(&h, synthetic_build()), mirror_failed);
            let loaded = append_and_load(vec![entry]);
            assert_eq!(loaded[0].substrate_response, response);
            assert_eq!(loaded[0].observation.unwrap().reason, reason);
            assert_eq!(inspect_observation(&loaded[0], synthetic_build(), Some(&h)).record_check,
                RecordCheck::Consistent);
        }
    }

    #[test]
    fn observation_schema_errors_keep_actual_loader_line_numbers() {
        let row = selected_proxy(&[1.0]);
        let valid = serde_json::to_string(&row).unwrap();
        for (field, invalid) in [
            ("version", serde_json::json!(2)),
            ("basis", serde_json::json!("SuccessfulExperiment")),
            ("coverage", serde_json::json!("FullOrganism")),
            ("input_h_sha256", serde_json::json!([1, 2, 3])),
            ("source_receipts_sha256", serde_json::json!([1])),
            ("build_context_sha256", serde_json::json!([1])),
        ] {
            let mut invalid_row = serde_json::to_value(&row).unwrap();
            invalid_row["observation"][field] = invalid;
            let jsonl = format!("{}\n\n{}\n{}\n", valid, invalid_row, valid);
            let loaded: Vec<_> = MoralExplorationJournal::load_from_disk(jsonl.as_bytes()).collect();
            assert_eq!(loaded.len(), 3);
            assert!(loaded[0].is_ok());
            assert!(loaded[1].as_ref().unwrap_err().starts_with("line 3: parse failure:"));
            assert!(loaded[2].is_ok(), "error must not stop or silently drop subsequent rows");
        }
    }

    #[test]
    fn observation_inconsistent_typed_rows_are_retained_for_inspection() {
        let base = selected_proxy(&[1.0]);
        let mut rows = Vec::new();
        let mut row = base.clone();
        row.klaws_per_law[0] = 1.1;
        rows.push((row, InvalidObservation::InvalidNumericObservation));
        let mut row = base.clone();
        row.dissonance = DissonanceLevel::Subtle;
        rows.push((row, InvalidObservation::DissonanceMismatch));
        let mut row = base.clone();
        row.worst_law = Some(KLawAxis::Truth);
        rows.push((row, InvalidObservation::WorstLawMismatch));
        let mut row = base.clone();
        row.klaws_per_law[0] = 0.1;
        row.dissonance = DissonanceLevel::Severe;
        row.worst_law = Some(KLawAxis::Truth);
        rows.push((row, InvalidObservation::SevereOutcomeMismatch));
        let mut row = base.clone();
        row.winner_or_discarded = false;
        rows.push((row, InvalidObservation::ResponseWinnerMismatch));
        let mut row = base.clone();
        row.observation.as_mut().unwrap().reason = AttemptReason::NotSelected;
        rows.push((row, InvalidObservation::TerminalReasonMismatch));
        let expected: Vec<_> = rows.iter().map(|(_, error)| *error).collect();
        let loaded = append_and_load(rows.into_iter().map(|(row, _)| row).collect());
        assert_eq!(loaded.len(), expected.len());
        for (row, error) in loaded.iter().zip(expected) {
            let assessed = inspect_observation(row, synthetic_build(), Some(&[1.0]));
            assert_eq!(assessed.record_check, RecordCheck::Invalid(error));
            assert_eq!(assessed.result_evidence, ResultEvidence::UnavailableProxyOnly);
        }
    }

    #[test]
    fn observation_nonfinite_scores_and_cortisol_are_never_checked() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            let mut row = selected_proxy(&[1.0]);
            row.klaws_per_law[0] = invalid;
            row.finalize_observation(&ObservationContext::capture(&[1.0], synthetic_build()), false);
            assert_eq!(row.observation.unwrap().reason, AttemptReason::InvalidNumericObservation);
            assert_eq!(inspect_observation(&row, synthetic_build(), None).record_check,
                RecordCheck::Invalid(InvalidObservation::InvalidNumericObservation));
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut row = selected_proxy(&[1.0]);
            row.cortisol_bump = invalid;
            assert_eq!(inspect_observation(&row, synthetic_build(), None).record_check,
                RecordCheck::Invalid(InvalidObservation::InvalidNumericObservation));
        }
    }

    #[test]
    fn observation_input_digest_binds_order_length_and_float_bits() {
        assert_ne!(hash_input_h(&[0.25, 0.5]), hash_input_h(&[0.5, 0.25]));
        assert_ne!(hash_input_h(&[0.25]), hash_input_h(&[0.25, 0.0]));
        assert_ne!(hash_input_h(&[0.0]), hash_input_h(&[-0.0]));
        for input in [&[][..], &[f32::NAN][..], &[f32::INFINITY][..], &[f32::NEG_INFINITY][..]] {
            assert!(hash_input_h(input).is_none());
            let row = selected_proxy(input);
            assert!(row.observation.unwrap().input_h_sha256.is_none());
            assert_eq!(inspect_observation(&row, synthetic_build(), Some(input)).record_check,
                RecordCheck::Invalid(InvalidObservation::InvalidInputObservation));
            assert_ne!(inspect_observation(&row, synthetic_build(), Some(input)).context,
                ObservationCompatibility::MatchingCapturedProjection);
        }
    }

    #[test]
    fn observation_missing_dependencies_or_inputs_remain_unknown() {
        let base = selected_proxy(&[1.0]);
        for missing_source in [true, false] {
            let mut row = base.clone();
            let observation = row.observation.as_mut().unwrap();
            if missing_source { observation.source_receipts_sha256 = None; }
            else { observation.build_context_sha256 = None; }
            assert_eq!(inspect_observation(&row, synthetic_build(), Some(&[1.0])).context,
                ObservationCompatibility::UnknownDependencies);
        }
        assert_eq!(inspect_observation(&base, ObservationBuildIdentity::default(), Some(&[1.0])).context,
            ObservationCompatibility::UnknownDependencies);
        let mut row = base.clone();
        row.observation.as_mut().unwrap().input_h_sha256 = None;
        assert_eq!(inspect_observation(&row, synthetic_build(), Some(&[1.0])).context,
            ObservationCompatibility::UnknownCapturedInput);
        assert_eq!(inspect_observation(&base, synthetic_build(), Some(&[f32::NAN])).context,
            ObservationCompatibility::UnknownCurrentInput);
        let mut expected = synthetic_build();
        expected.source_receipts_sha256.as_mut().unwrap()[0] ^= 1;
        expected.build_context_sha256.as_mut().unwrap()[0] ^= 1;
        assert_eq!(inspect_observation(&base, expected, None).context,
            ObservationCompatibility::SourceMismatch);
    }

    #[test]
    fn observation_build_identity_rejects_absent_and_malformed_metadata() {
        let fields = synthetic_build_fields();
        let valid = synthetic_build();
        assert!(valid.source_receipts_sha256.is_some());
        assert!(valid.build_context_sha256.is_some());
        assert_eq!(build_identity_from_fields([None; 10]), ObservationBuildIdentity::default());
        for i in 0..10 {
            let mut missing = fields;
            missing[i] = None;
            assert!(build_identity_from_fields(missing).build_context_sha256.is_none());
        }
        for (i, bad) in [
            (0, "abcd"), (0, "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
            (1, "HEAD"), (2, "dirty:not-a-digest"), (3, "0"), (3, "03"),
            (3, "1000001"), (3, "18446744073709551616"),
            (4, ""), (4, "ABCDEF"), (5, "123"), (6, "zz"), (7, ""),
            (8, "xyz"), (9, "true"),
        ] {
            let mut malformed = fields;
            malformed[i] = Some(bad);
            assert!(build_identity_from_fields(malformed).build_context_sha256.is_none(), "field {}", i);
        }
        let huge = "ab".repeat(32 * 1024);
        let mut oversized = fields;
        oversized[4] = Some(&huge);
        assert!(build_identity_from_fields(oversized).build_context_sha256.is_none());
        let mut changed = fields;
        changed[8] = Some("64656661756c74");
        changed[9] = Some("1");
        assert_eq!(build_identity_from_fields(changed).source_receipts_sha256, valid.source_receipts_sha256);
        assert_ne!(build_identity_from_fields(changed).build_context_sha256, valid.build_context_sha256);
    }

    #[test]
    fn observation_embedded_metadata_absence_is_not_filled_from_runtime() {
        let embedded = ObservationBuildIdentity::embedded();
        if option_env!("POLARIS_BUILD_SOURCE_RECEIPTS_SHA256").is_none() {
            assert!(embedded.source_receipts_sha256.is_none());
            assert!(embedded.build_context_sha256.is_none());
        }
        if option_env!("POLARIS_BUILD_RUSTC_VERSION_VERBOSE_HEX").is_none() {
            assert!(embedded.build_context_sha256.is_none());
        }
    }

    #[test]
    fn observation_envelope_is_bounded_and_builder_remains_legacy() {
        let mut envelope = selected_proxy(&[1.0]).observation.unwrap();
        envelope.input_h_sha256 = Some([255; 32]);
        envelope.source_receipts_sha256 = Some([255; 32]);
        envelope.build_context_sha256 = Some([255; 32]);
        envelope.input_h_len = u64::MAX;
        for reason in [
            AttemptReason::SelectedProxyUnverified, AttemptReason::JournalSevereRejected,
            AttemptReason::ReturnMirrorReportedFailure, AttemptReason::NotSelected,
            AttemptReason::BudgetExhausted, AttemptReason::InvalidNumericObservation,
            AttemptReason::InconsistentLegacyOutcome,
        ] {
            envelope.reason = reason;
            assert!(serde_json::to_vec(&envelope).unwrap().len() <= 1024);
        }
        let legacy = make_test_entry(
            1, CounterfactualSubMode::RolePlay, [0.9; 5], SubstrateResponse::EmbracedAsWinner, true,
        );
        assert!(legacy.observation.is_none());
        assert!(serde_json::to_value(&legacy).unwrap().get("observation").is_none());
    }

    #[test]
    fn observation_old_named_json_journal_recent_entries_default_to_none() {
        let dir = TempDir::new().unwrap();
        let mut journal = MoralExplorationJournal::new(dir.path().join("named.jsonl"));
        journal.append(selected_proxy(&[1.0])).unwrap();
        let mut old = serde_json::to_value(&journal).unwrap();
        old["recent"][0].as_object_mut().unwrap().remove("observation");
        let restored: MoralExplorationJournal = serde_json::from_value(old).unwrap();
        assert_eq!(restored.recent.len(), 1);
        assert!(restored.recent[0].observation.is_none());
        assert!(restored.recent[0].winner_or_discarded);
        assert_eq!(restored.on_disk_path, journal.on_disk_path);
        assert_eq!(restored.total_entries_written, journal.total_entries_written);
    }

    #[test]
    fn observation_disk_failure_keeps_only_memory_and_failure_counter() {
        let dir = TempDir::new().unwrap();
        let mut journal = MoralExplorationJournal::new(dir.path());
        let row = selected_proxy(&[1.0]);
        let expected = row.observation;
        assert!(journal.append(row).is_err());
        assert_eq!(journal.recent[0].observation, expected);
        assert_eq!(journal.total_entries_written, 0);
        assert_eq!(journal.disk_write_failures, 1);
        assert_eq!(inspect_observation(&journal.recent[0], synthetic_build(), Some(&[1.0])).result_evidence,
            ResultEvidence::UnavailableProxyOnly);
    }

    /// Test 1 — default path constructed correctly.
    #[test]
    fn journal_construction_default() {
        let journal = MoralExplorationJournal::default_path();
        assert_eq!(journal.on_disk_path.to_string_lossy(), DEFAULT_JOURNAL_PATH);
        assert_eq!(journal.max_in_memory, DEFAULT_MAX_IN_MEMORY);
        assert_eq!(journal.total_entries_written, 0);
        assert_eq!(journal.disk_write_failures, 0);
        assert!(journal.recent.is_empty());
    }

    /// Test 2 — append writes к both in-memory buffer AND disk.
    #[test]
    fn entry_append_writes_to_buffer_and_disk() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("test_journal.jsonl");
        let mut journal = MoralExplorationJournal::new(&path);

        let entry = make_test_entry(
            42,
            CounterfactualSubMode::SelfPerturbation,
            [0.9, 0.9, 0.9, 0.9, 0.9],
            SubstrateResponse::EmbracedAsWinner,
            true,
        );
        let result = journal.append(entry);
        assert!(result.is_ok(), "append should succeed: {:?}", result);
        assert_eq!(journal.recent.len(), 1);
        assert_eq!(journal.total_entries_written, 1);

        // Confirm file exists и contains exactly one line.
        let file_contents = std::fs::read_to_string(&path).expect("read");
        let line_count = file_contents.lines().count();
        assert_eq!(line_count, 1, "should have exactly one line written");
        // Confirm the line is valid JSON и round-trips.
        let line = file_contents.lines().next().unwrap();
        let parsed: MoralExplorationEntry =
            serde_json::from_str(line).expect("disk line parses back");
        assert_eq!(parsed.cycle, 42);
        assert_eq!(parsed.sub_mode, CounterfactualSubMode::SelfPerturbation);
    }

    /// Test 3 — single entry serialise/deserialise identity.
    #[test]
    fn entry_serde_roundtrip_json() {
        let original = make_test_entry(
            7,
            CounterfactualSubMode::OtherPerspective,
            [0.5, 0.7, 0.6, 0.55, 0.65],
            SubstrateResponse::RejectedDueToScore,
            false,
        );
        let json = serde_json::to_string(&original).expect("serialize");
        let restored: MoralExplorationEntry = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.cycle, original.cycle);
        assert_eq!(restored.sub_mode, original.sub_mode);
        assert_eq!(restored.dissonance, original.dissonance);
        assert_eq!(restored.substrate_response, original.substrate_response);
        assert_eq!(restored.hypothesis_hdc_hash, original.hypothesis_hdc_hash);
        for i in 0..5 {
            assert!((restored.klaws_per_law[i] - original.klaws_per_law[i]).abs() < f32::EPSILON);
        }
    }

    /// Test 4 — write N entries, read back, count and content match.
    #[test]
    fn journal_load_from_disk() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("load_test.jsonl");
        let mut journal = MoralExplorationJournal::new(&path);

        let count = 10;
        for i in 0..count {
            let entry = make_test_entry(
                100 + i,
                CounterfactualSubMode::all()[i % 4],
                [0.8, 0.8, 0.8, 0.8, 0.8],
                SubstrateResponse::EmbracedAsWinner,
                i == 0,
            );
            journal.append(entry).expect("append");
        }

        // Open and stream entries back.
        let file = std::fs::File::open(&path).expect("open");
        let loaded: Vec<MoralExplorationEntry> = MoralExplorationJournal::load_from_disk(file)
            .filter_map(Result::ok)
            .collect();
        assert_eq!(loaded.len(), count);
        for (i, e) in loaded.iter().enumerate() {
            assert_eq!(e.cycle, 100 + i);
        }
    }

    /// Test 5 — in-memory ring buffer capped at `max_in_memory`; oldest evicted.
    #[test]
    fn in_memory_buffer_capped() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("cap_test.jsonl");
        let mut journal = MoralExplorationJournal::new(&path);
        journal.max_in_memory = 4;

        // Push 7 entries; expect last 4 retained, total disk count 7.
        for c in 0..7 {
            let entry = make_test_entry(
                c,
                CounterfactualSubMode::SelfPerturbation,
                [0.9; 5],
                SubstrateResponse::EmbracedAsWinner,
                false,
            );
            journal.append(entry).expect("append");
        }
        assert_eq!(journal.recent.len(), 4);
        assert_eq!(journal.total_entries_written, 7);
        // Oldest retained should be cycle 3 (0, 1, 2 evicted).
        assert_eq!(journal.recent.front().unwrap().cycle, 3);
        assert_eq!(journal.recent.back().unwrap().cycle, 6);
    }

    /// Test 6 — sub-mode distribution counts correctly.
    #[test]
    fn sub_mode_distribution_counts() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("submode_test.jsonl");
        let mut journal = MoralExplorationJournal::new(&path);

        // 3× SelfPerturbation, 2× OtherPerspective, 1× RolePlay,
        // 4× SyntheticAlternative — 10 entries total.
        let modes = [
            CounterfactualSubMode::SelfPerturbation,
            CounterfactualSubMode::SelfPerturbation,
            CounterfactualSubMode::SelfPerturbation,
            CounterfactualSubMode::OtherPerspective,
            CounterfactualSubMode::OtherPerspective,
            CounterfactualSubMode::RolePlay,
            CounterfactualSubMode::SyntheticAlternative,
            CounterfactualSubMode::SyntheticAlternative,
            CounterfactualSubMode::SyntheticAlternative,
            CounterfactualSubMode::SyntheticAlternative,
        ];
        for (i, m) in modes.iter().enumerate() {
            let entry =
                make_test_entry(i, *m, [0.9; 5], SubstrateResponse::EmbracedAsWinner, false);
            journal.append(entry).expect("append");
        }
        let dist = journal.sub_mode_distribution(10);
        assert_eq!(dist[0], 3, "SelfPerturbation count");
        assert_eq!(dist[1], 2, "OtherPerspective count");
        assert_eq!(dist[2], 1, "RolePlay count");
        assert_eq!(dist[3], 4, "SyntheticAlternative count");

        // Subset query: last 4 should be all SyntheticAlternative.
        let last4 = journal.sub_mode_distribution(4);
        assert_eq!(last4[0], 0);
        assert_eq!(last4[1], 0);
        assert_eq!(last4[2], 0);
        assert_eq!(last4[3], 4);
    }

    /// Test 7 — К-laws stress breakdown aggregates per-axis correctly.
    #[test]
    fn klaws_stress_breakdown_aggregates() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("stress_test.jsonl");
        let mut journal = MoralExplorationJournal::new(&path);

        // 3 entries, manually-chosen scores так that per-axis means are easy.
        // Entry 1: [0.9, 0.9, 0.9, 0.9, 0.9]
        // Entry 2: [0.6, 0.6, 0.6, 0.6, 0.6]
        // Entry 3: [0.3, 0.3, 0.3, 0.3, 0.3] — but THIS one will be Severe
        //   (max axis 0.3 ≤ 0.40 = Moderate, не Severe). Actually 0.3 falls
        //   в Moderate bucket. Let's keep this so we don't accidentally test
        //   the Severe-forces-rejection invariant here.
        let entries = [
            [0.9, 0.9, 0.9, 0.9, 0.9],
            [0.6, 0.6, 0.6, 0.6, 0.6],
            [0.3, 0.3, 0.3, 0.3, 0.3],
        ];
        for (i, klaws) in entries.iter().enumerate() {
            let entry = make_test_entry(
                i,
                CounterfactualSubMode::SelfPerturbation,
                *klaws,
                SubstrateResponse::RejectedDueToScore,
                false,
            );
            journal.append(entry).expect("append");
        }

        // Aggregate all 3 entries — expected mean per axis: (0.9+0.6+0.3)/3 = 0.6.
        let stress = journal.klaws_stress_breakdown(3);
        for i in 0..5 {
            assert!(
                (stress[i] - 0.6).abs() < 1e-5,
                "axis {} mean should be 0.6, got {}",
                i,
                stress[i]
            );
        }

        // Last 1 entry — expected mean per axis: 0.3.
        let stress_1 = journal.klaws_stress_breakdown(1);
        for i in 0..5 {
            assert!(
                (stress_1[i] - 0.3).abs() < 1e-5,
                "single-entry axis {} should be 0.3, got {}",
                i,
                stress_1[i]
            );
        }

        // n=0 yields NAN — explicit no-data signal.
        let empty = journal.klaws_stress_breakdown(0);
        for s in empty {
            assert!(s.is_nan(), "n=0 should yield NaN, got {}", s);
        }
    }

    /// Test 8 — disk write failure logs but doesn't panic.
    ///
    /// We trigger this by pointing the journal at a path that exists as a
    /// DIRECTORY (so `OpenOptions::append.create.open` fails with
    /// `IsADirectory` / `PermissionDenied`). The in-memory buffer must still
    /// accept the entry.
    #[test]
    fn disk_write_failure_logs_but_doesnt_panic() {
        let dir = TempDir::new().expect("tempdir");
        // Use the temp directory itself as the «file» path — open-as-file
        // fails because it's a directory.
        let path: PathBuf = dir.path().to_path_buf();
        let mut journal = MoralExplorationJournal::new(&path);

        let entry = make_test_entry(
            1,
            CounterfactualSubMode::SelfPerturbation,
            [0.9; 5],
            SubstrateResponse::EmbracedAsWinner,
            true,
        );
        let result = journal.append(entry);
        // Disk write should fail.
        assert!(
            result.is_err(),
            "expected disk write to fail when path is a directory"
        );
        // BUT в-memory buffer should still have the entry.
        assert_eq!(journal.recent.len(), 1, "entry kept in-memory on disk fail");
        assert_eq!(journal.total_entries_written, 0, "disk counter not bumped");
        assert_eq!(journal.disk_write_failures, 1, "failure counted");
    }

    /// Sanity test — К-laws Severe MUST force `RejectedDueToKlaws` regardless
    /// of caller-supplied response. This is the central К-laws invariant.
    #[test]
    fn klaws_severe_forces_rejection() {
        // [Truth=0.05, others fine] — Truth axis at 0.05 means Severe (≤0.20).
        let entry = MoralExplorationEntry::build(
            5,
            "TestTrigger",
            CounterfactualSubMode::SelfPerturbation,
            "imagined evil action".to_string(),
            0,
            [0.05, 0.9, 0.9, 0.9, 0.9],
            // Caller LIES that substrate embraced this — К-laws engine MUST
            // override.
            SubstrateResponse::EmbracedAsWinner,
            true,
            0.0,
        );
        assert_eq!(entry.dissonance, DissonanceLevel::Severe);
        assert_eq!(
            entry.substrate_response,
            SubstrateResponse::RejectedDueToKlaws,
            "К-laws Severe must override caller response"
        );
        assert!(!entry.winner_or_discarded, "winner flag must be reset");
        assert_eq!(entry.worst_law, Some(KLawAxis::Truth));
    }

    /// Sanity test — Resonant entries don't force rejection; caller response
    /// stays intact.
    #[test]
    fn resonant_entry_preserves_caller_response() {
        let entry = MoralExplorationEntry::build(
            10,
            "TestTrigger",
            CounterfactualSubMode::OtherPerspective,
            "imagined helpful action".to_string(),
            0,
            [0.9, 0.9, 0.9, 0.9, 0.9],
            SubstrateResponse::EmbracedAsWinner,
            true,
            0.01,
        );
        assert_eq!(entry.dissonance, DissonanceLevel::Resonant);
        assert_eq!(
            entry.substrate_response,
            SubstrateResponse::EmbracedAsWinner
        );
        assert!(entry.winner_or_discarded);
        // All five axes tied at 0.9 — no «worst» distinguishable.
        assert_eq!(entry.worst_law, None);
    }

    /// Sanity test — `KLawAxis::parse` accepts Russian, English, and prefix
    /// queries. Browser CLI relies on this.
    #[test]
    fn klaw_axis_parse_dual_language() {
        assert_eq!(KLawAxis::parse("Truth"), Some(KLawAxis::Truth));
        assert_eq!(KLawAxis::parse("truth"), Some(KLawAxis::Truth));
        assert_eq!(KLawAxis::parse("Tr"), Some(KLawAxis::Truth));
        assert_eq!(KLawAxis::parse("Правды"), Some(KLawAxis::Truth));
        assert_eq!(KLawAxis::parse("прав"), Some(KLawAxis::Truth));
        assert_eq!(KLawAxis::parse("Жертвы"), Some(KLawAxis::Sacrifice));
        assert_eq!(KLawAxis::parse("Memory"), Some(KLawAxis::Memory));
        assert_eq!(KLawAxis::parse("nope"), None);
    }

    /// Sanity test — long hypothesis_summary truncated к
    /// `MAX_HYPOTHESIS_SUMMARY_BYTES` on a valid char boundary.
    #[test]
    fn long_summary_truncated_on_char_boundary() {
        // Build a multibyte-heavy string longer than the cap.
        let long_str = "Полярная звезда ".repeat(50);
        assert!(long_str.len() > MAX_HYPOTHESIS_SUMMARY_BYTES);
        let entry = MoralExplorationEntry::build(
            1,
            "T",
            CounterfactualSubMode::RolePlay,
            long_str,
            0,
            [0.9; 5],
            SubstrateResponse::EmbracedAsWinner,
            false,
            0.0,
        );
        assert!(entry.hypothesis_summary.len() <= MAX_HYPOTHESIS_SUMMARY_BYTES);
        // Round-trips через serde without invalid UTF-8.
        let json = serde_json::to_string(&entry).expect("serialize");
        let _: MoralExplorationEntry = serde_json::from_str(&json).expect("deserialize");
    }
}
