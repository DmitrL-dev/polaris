//! Sleep — multi-stage sleep architecture (TIER 2.C extension).
//!
//! Substrate's existing single-file `sleep_glymphatic.rs` (Phase 25,
//! Manifesto Layer) реализует SleepCycle с двумя operations: glymphatic
//! flush и sharp-wave ripple replay. Metabolism state machine has 3 phases:
//! Awake, Dreaming, DeepSleep (см. `metabolism.rs:32`).
//!
//! Эта директория **дополняет** existing path biologically-grounded
//! multi-stage progression: NREM1 → NREM2_Spindles → NREM3_SWS → REM,
//! как у человеческого ~90-минутного sleep cycle. Stages не заменяют
//! substrate's existing Awake/Dreaming/DeepSleep — они «зумятся» внутрь
//! DeepSleep, давая sub-state машину.
//!
//!   - `multi_stage` — SleepStage enum + state machine + NE-gated glymphatic
//!     clearance integration с `crate::endocrine::Norepinephrine`.
//!
//! ─── Activation gate ───────────────────────────────────────────────────
//!
//! Feature: `multi_stage_sleep`. Без feature — substrate continues
//! existing 2-phase sleep (existing tests + behaviour unchanged). С feature —
//! substrate's lifecycle.rs дополнительно создаёт `MultiStageSleep`
//! рядом с `SleepCycle` и tick'ает её каждый cycle когда metabolism
//! state == DeepSleep.
//!
//! Substrate's existing `SleepCycle` (ripple-replay) остаётся authoritative
//! путём для REM phase — multi-stage's REM enum просто marks state, не
//! replaces ripple-replay implementation.

pub mod multi_stage;

pub use multi_stage::{MultiStageSleep, SleepStage, SleepStageStats};
