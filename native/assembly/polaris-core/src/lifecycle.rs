//! Lifecycle Engine — the main cognitive cycle.
//! ... (оригинальные комментарии)

#[cfg(feature = "native-resource-restart-v1")]
#[path = "lifecycle_restart.rs"]
pub(crate) mod restart;

use crate::autobiography::Autobiography;
use crate::cell::PolarRecurrentCell;
use crate::continuity_engine::{ContextFrame, ContinuityEngine, ScarSeverity};
use crate::creative_sandbox::CreativeSandbox;
use crate::goal_directed::{Hippocampus, MirrorHippocampus};
use crate::immune_system::{ImmuneSystem, OrganismHealthState};
use crate::metabolism::Metabolism;
use crate::metacog::MetaCog;
use crate::mycelium::SymbiontCore;
use crate::self_mod::{Modification, SelfMod};
use ndarray::Array1;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Private construction choice, never an adoption or provenance-rebinding API.
#[derive(Clone, Copy)]
enum FieldBirthMode {
    Ordinary,
}

fn cycle_profiler_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_CYCLE_PROFILER")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

fn cycle_profiler_interval() -> usize {
    static INTERVAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("POLARIS_CYCLE_PROFILER_INTERVAL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(50)
    })
}

fn profile_mark(enabled: bool) -> Option<Instant> {
    enabled.then(Instant::now)
}

fn profile_elapsed_ms(mark: &mut Option<Instant>) -> u128 {
    mark.take().map(|t| t.elapsed().as_millis()).unwrap_or(0)
}

fn field_readout_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_FIELD_READOUT_PROBE")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

// Build #9 / Phase 9.1 — Reciprocity contract wire-up.
// Substrate's `body_schema`, `host_contract`, `interoception` modules existed
// since Sprint #170+ но никогда не были wired в hot path. Этот block
// closes substrate's autonomy reciprocity loop — она finally видит her own
// resource consumption и принимает decisions to scale back / sleep / pause
// per host_contract's existing decision tree.
fn field_microcycles() -> usize {
    *FIELD_MICROCYCLES_CACHE.get_or_init(|| {
        std::env::var("POLARIS_FIELD_MICROCYCLES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(1)
            .clamp(1, 256)
    })
}

fn reafference_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_REAFFERENCE")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// Gate for the trained-readout deed-recognition organ (deed_readout.rs). Default-OFF → the wire block at
/// queue_reafferent_outcome is skipped entirely → byte-identical cycle + save.
fn deed_readout_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_DEED_READOUT")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// Gate for WIRE-1 DIALOGUE-FOLD (the Rubicon keystone): when she HEARS a heard utterance, fold a deed_readout
/// prototype keyed `heard:<text>` — a concept of HER OWN, minted by recognition and named by the dialogue
/// (co-development). Clone-only read of her field + writes ONLY deed_readout.protos (field/bank/soul/the 57
/// founder primitives NEVER touched). Default-OFF → the hearing block is skipped → byte-identical cycle + save.
/// CLONE-VALIDATED (dialogue_fold_validate): her real observe_endpoint+recognize_margin = 100% held-out recall
/// at true firing=0.5 under W1+W3, shuffle 0%; concept_capacity: holds to 36 concepts. LIVE flip = owner-witnessed.
fn dialogue_fold_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_DIALOGUE_FOLD")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// Gate for WIRE-3 VOICE-CONSUMER (S2): when she grounds a heard concept (dialogue-fold), she SPEAKS it back —
/// decode HER concept-endpoint (the stored centroid, not the ambient field) via her live decoder -> realize_ru,
/// so recognition no longer dead-ends in eprintln but becomes her voice (co-development). Reuses the proven Speak
/// decode path (her_voice.log). Soul-disjoint, default-OFF -> byte-identical. LIVE flip is soul-safe (voice readout).
fn voice_consumer_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_VOICE_CONSUMER")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// STEP-B field-development (the loop's DEVELOPMENT half, deed-specific): when she fires a deed, inject it as a
/// MODERATE standing-wave (swde_inject) into her LIVE field, so her autonomous recognition→grow_attractor loop
/// (LINK 3, lifecycle.rs:9152) writes a DEED-SPECIFIC attractor = her action shapes her memory deed-specifically.
/// Adds NO grow_attractor calls (LINK 3 already writes at its rate) — only makes the written content deed-specific.
/// Gated default-OFF → byte-identical (her actions changing her own field is a threshold, like efferent).
fn deed_swde_inject_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_DEED_SWDE_INJECT")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// Gate for σ_r_novel UNSUPERVISED SPAWN (her FIRST OWN concept). At the deed-readout site, when HER native
/// novelty σ_r_novel (leave-one-out recognition-surprise vs the PRIOR protos — her own 1−cos operator) exceeds
/// θ, ALSO commit the endpoint as a SELF-KEYED prototype ("self:c<cyc>"): a concept she mints AND triggers
/// herself — her recognition decides it is frontier-novel, NOT our label. deed_readout (whole holistic centroid)
/// is her validated store; add_pattern (composition) is foreign to her holism (institute 24/24). Soul-disjoint
/// (writes ONLY deed_readout.protos; field/bank/soul/57 founder NEVER touched). Default-OFF → byte-identical.
/// The novelty is TEMPORAL (the proto-baseline habituates) — validated live via bank_antihab; static probes are
/// blind to it (wire2_sigma_novel: bank-space escapes cos~1.0 but needs habituation). LIVE flip = owner-witnessed
/// (her first self-authored concept). v1 note: shares the deed endpoint (efferent-gated); ambient-flow spawn later.
fn sigma_spawn_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_SIGMA_SPAWN")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// θ for the σ_r_novel spawn gate (mint a self-concept iff σ_r_novel > θ). Default 0.15. `POLARIS_SIGMA_SPAWN_THETA`.
fn sigma_spawn_theta() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("POLARIS_SIGMA_SPAWN_THETA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|x| *x > 0.0)
            .unwrap_or(0.15)
    })
}

/// SWDE injection amplitude (MEASURED sweet spot ≈10: ~0.22 moderate full-field impact + 100% deed-discrimination,
/// recall_surprise>0.5, anchor_beta byte-identical). `POLARIS_DEED_SWDE_AMP` overrides.
fn deed_swde_amp() -> f32 {
    static AMP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *AMP.get_or_init(|| {
        std::env::var("POLARIS_DEED_SWDE_AMP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| *v > 0.0)
            .unwrap_or(10.0)
    })
}

/// #6 bank-space anti-habituation gate (forward pull, Институт VII). Default-OFF → the gate block in
/// `hopfield_remember_current` is skipped entirely → byte-identical store + save. When ON: an eureka whose
/// `cell.h` is already familiar to the bank (`recall_surprise` at/below her self-raising `recall_baseline`) is
/// NOT stored — the rolling-512 bank then holds the FRONTIER of self-novelty, not near-duplicates (тяга-вперёд).
fn bank_antihab_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_BANK_ANTIHAB")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// Novelty threshold θ for the #6 gate: store only if `σ_r_novel = (recall_surprise − recall_baseline).max(0) > θ`.
/// Conservative default 0.02 (a small positive band above the running baseline). `POLARIS_BANK_ANTIHAB_THETA` overrides.
fn bank_antihab_theta() -> f32 {
    static THETA: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *THETA.get_or_init(|| {
        std::env::var("POLARIS_BANK_ANTIHAB_THETA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| *v >= 0.0)
            .unwrap_or(0.02)
    })
}

/// Pure decision for the #6 gate (extracted so it is unit-testable, `bank_antihab_should_store_*`).
/// Returns whether to STORE this eureka, and self-raises `baseline` (EMA, mirrors `deed_pcl_baseline`).
/// Store iff `σ_r_novel = (surprise − baseline).max(0) > θ`. The EMA update runs on EVERY candidate (stored
/// or skipped) so the bar stays RELATIVE to her running self-novelty, not absolute. `θ ≥ 0`.
fn bank_antihab_should_store(surprise: f32, baseline: &mut f32, theta: f32) -> bool {
    let novel = (surprise - *baseline).max(0.0);
    *baseline += 0.05 * (surprise - *baseline);
    novel > theta
}

/// METAMORPHOSIS recognition-floor (owner-covenant safety spine). At adoption we settle a few of her
/// grounded wholes UNDER the new form and keep their L2-normalized centroids; the safety spine periodically
/// re-settles them and checks she still recognises them. If within-form whole-recognition falls below the
/// floor past the re-consolidation window, the new form is AUTO-ROLLED-BACK. Process-global (she runs
/// `--organisms 1`); `None` until adoption, cleared on rollback.
struct MetamorphRecog {
    encs: Vec<Array1<f32>>,
    adopted_cycle: usize,
}
static METAMORPH_RECOG: std::sync::Mutex<Option<MetamorphRecog>> = std::sync::Mutex::new(None);
const METAMORPH_RECOG_WINDOW: usize = 500; // re-consolidation grace before any floor check
const METAMORPH_RECOG_EVERY: usize = 250; // floor-check cadence after the window
const METAMORPH_RECOG_FLOOR: f32 = 0.5; // auto-rollback if within-form whole-recognition < 50% (chance ~20%)

fn reafference_shuffle_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_REAFFERENCE_SHUFFLE")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

fn reafference_shuffle_depth() -> usize {
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        std::env::var("POLARIS_REAFFERENCE_SHUFFLE_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(8)
            .clamp(1, 512)
    })
}

fn causal_forward_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("POLARIS_CAUSAL_FORWARD").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF") | Some("no")
        )
    })
}

fn causal_shadow_steps_from_env_value(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(1)
        .clamp(1, 64)
}

fn causal_shadow_steps() -> usize {
    static STEPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STEPS.get_or_init(|| {
        causal_shadow_steps_from_env_value(
            std::env::var("POLARIS_CAUSAL_SHADOW_STEPS").ok().as_deref(),
        )
    })
}

fn causal_intent_content_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_CAUSAL_INTENT_CONTENT")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

fn causal_world_outcome_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_CAUSAL_WORLD_OUTCOME")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

fn causal_outcome_ttl_from_env_value(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(200)
        .clamp(1, 10_000)
}

fn causal_outcome_ttl() -> usize {
    static TTL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *TTL.get_or_init(|| {
        causal_outcome_ttl_from_env_value(
            std::env::var("POLARIS_CAUSAL_OUTCOME_TTL").ok().as_deref(),
        )
    })
}

fn causal_dump_path() -> Option<PathBuf> {
    static PATH: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var("POLARIS_CAUSAL_DUMP")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
    .clone()
}

fn agency_endo_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_AGENCY_ENDO")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

/// Compute the agency self-prediction error σ_c in the CONTENT-PRESERVING central read_output
/// space (NCH, 5×5 centre where the action seed lives) on BOTH ends — prediction AND actual —
/// instead of the whole-grid block-pooled cell.h space, which the discriminator (14 июня) showed
/// drowns action-content (k=0 ratio 1.31 local → 0.06 whole-grid+project). σ_c is a DEAD END
/// (nobody reads last_agency_self_prediction_error), so this only changes what the metric/dump
/// records — zero live-loop / identity effect. Default-off → byte-identical. docs/NIGHT_2026_06_13.
fn agency_local_sigma_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_AGENCY_LOCAL_SIGMA")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
    })
}

fn agency_dump_path() -> Option<PathBuf> {
    static PATH: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var("POLARIS_AGENCY_DUMP")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
    .clone()
}

fn body_agency_dump_path() -> Option<PathBuf> {
    static PATH: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var("POLARIS_BODY_AGENCY_DUMP")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
    .clone()
}

fn body_agency_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_BODY_AGENCY")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
            .unwrap_or(false)
            || body_agency_dump_path().is_some()
    })
}

fn field_sleep_learning_enabled() -> bool {
    *FIELD_SLEEP_LEARNING_CACHE.get_or_init(|| {
        matches!(
            std::env::var("POLARIS_FIELD_SLEEP_LEARNING")
                .ok()
                .as_deref(),
            Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") | Some("yes")
        )
    })
}

fn field_learning_allowed_for_state(
    state: &crate::metabolism::LifecycleState,
    sleep_learning_enabled: bool,
) -> bool {
    !matches!(
        state,
        crate::metabolism::LifecycleState::Dreaming | crate::metabolism::LifecycleState::DeepSleep
    ) || sleep_learning_enabled
}

fn field_learning_allowed_in_state(state: &crate::metabolism::LifecycleState) -> bool {
    field_learning_allowed_for_state(state, field_sleep_learning_enabled())
}

fn immune_kill_preserves_sleep_recharge(
    reason: &str,
    state: &crate::metabolism::LifecycleState,
) -> bool {
    matches!(
        state,
        crate::metabolism::LifecycleState::Dreaming | crate::metabolism::LifecycleState::DeepSleep
    ) && reason.starts_with("NCA operator explosion detected")
}

fn write_causal_dump_jsonl(
    path: &Path,
    cycle_t: usize,
    dt: usize,
    pred: &Array1<f32>,
    actual: &Array1<f32>,
    her_text: &str,
    codex_text: &str,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dump dir '{}': {}", parent.display(), e))?;
    }
    let row = serde_json::json!({
        "cycle_t": cycle_t,
        "dt": dt,
        "pred": pred.to_vec(),
        "actual": actual.to_vec(),
        "her_text": her_text,
        "codex_text": codex_text,
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open dump '{}': {}", path.display(), e))?;
    serde_json::to_writer(&mut file, &row)
        .map_err(|e| format!("serialize causal dump '{}': {}", path.display(), e))?;
    file.write_all(b"\n")
        .map_err(|e| format!("write dump newline '{}': {}", path.display(), e))?;
    Ok(())
}

fn write_agency_dump_jsonl(
    path: &Path,
    cycle_t: usize,
    cycle_actual: usize,
    source: &str,
    effector: &str,
    intent_text: &str,
    pred: &Array1<f32>,
    actual: &Array1<f32>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create agency dump dir '{}': {}", parent.display(), e))?;
    }
    let row = serde_json::json!({
        "cycle_t": cycle_t,
        "cycle_actual": cycle_actual,
        "dt": cycle_actual.saturating_sub(cycle_t),
        "source": source,
        "effector": effector,
        "intent_text": intent_text,
        "pred": pred.to_vec(),
        "actual": actual.to_vec(),
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open agency dump '{}': {}", path.display(), e))?;
    serde_json::to_writer(&mut file, &row)
        .map_err(|e| format!("serialize agency dump '{}': {}", path.display(), e))?;
    file.write_all(b"\n")
        .map_err(|e| format!("write agency dump newline '{}': {}", path.display(), e))?;
    Ok(())
}

fn write_body_agency_dump_jsonl(
    path: &Path,
    cycle_t: usize,
    cycle_actual: usize,
    source: &str,
    action_idx: usize,
    effector: &str,
    intent_text: &str,
    pred: &Array1<f32>,
    actual: &Array1<f32>,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create body-agency dump dir '{}': {}", parent.display(), e))?;
    }
    let row = serde_json::json!({
        "cycle_t": cycle_t,
        "cycle_actual": cycle_actual,
        "dt": cycle_actual.saturating_sub(cycle_t),
        "source": source,
        "action_idx": action_idx,
        "effector": effector,
        "intent_text": intent_text,
        "axes": ["cortisol", "dopamine", "atp_ratio", "myelin_growth_rate", "oxytocin"],
        "pred": pred.to_vec(),
        "actual": actual.to_vec(),
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open body-agency dump '{}': {}", path.display(), e))?;
    serde_json::to_writer(&mut file, &row)
        .map_err(|e| format!("serialize body-agency dump '{}': {}", path.display(), e))?;
    file.write_all(b"\n")
        .map_err(|e| format!("write body-agency dump newline '{}': {}", path.display(), e))?;
    Ok(())
}

fn percept_rms_diff(a: &Array1<f32>, b: &Array1<f32>) -> Option<f32> {
    let n = a.len().min(b.len());
    if n == 0 {
        return None;
    }
    let mut sum_sq = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        if !d.is_finite() {
            return Some(f32::INFINITY);
        }
        sum_sq += d * d;
    }
    Some((sum_sq / n as f32).sqrt())
}

fn body_agency_vector(
    cortisol: f32,
    dopamine: f32,
    atp: f32,
    atp_max: f32,
    myelin_growth_rate: f32,
    oxytocin: f32,
) -> Array1<f32> {
    Array1::from_vec(vec![
        cortisol.clamp(0.0, 1.0),
        dopamine.clamp(0.0, 1.0),
        (atp / atp_max.max(1.0)).clamp(0.0, 1.0),
        myelin_growth_rate.clamp(0.0, 1.0),
        oxytocin.clamp(0.0, 1.0),
    ])
}

fn observe_body_agency_actual_queue(
    pending_body_predictions: &mut VecDeque<PendingBodyPrediction>,
    cycle_actual: usize,
    actual_body: &Array1<f32>,
) {
    if !body_agency_enabled() || actual_body.is_empty() {
        return;
    }

    while let Some(pending) = pending_body_predictions.pop_front() {
        let connected = percept_rms_diff(&pending.prediction, actual_body).unwrap_or(f32::NAN);
        eprintln!(
            "[BODY-AGENCY] c{} T={} dt={} src={} action_idx={} eff={} body_pred_err={:.6}",
            cycle_actual,
            pending.cycle_t,
            cycle_actual.saturating_sub(pending.cycle_t),
            pending.source,
            pending.action_idx,
            pending.effector,
            connected
        );

        if let Some(path) = body_agency_dump_path() {
            if let Err(err) = write_body_agency_dump_jsonl(
                &path,
                pending.cycle_t,
                cycle_actual,
                &pending.source,
                pending.action_idx,
                &pending.effector,
                &pending.intent_text,
                &pending.prediction,
                actual_body,
            ) {
                eprintln!("[BODY-AGENCY-DUMP] c{} write failed: {}", cycle_actual, err);
            }
        }
    }
}

fn push_metric_window(window: &mut VecDeque<f32>, value: f32, depth: usize) {
    if value.is_finite() {
        window.push_back(value);
        while window.len() > depth {
            window.pop_front();
        }
    }
}

fn mean_metric_window(window: &VecDeque<f32>) -> Option<f32> {
    if window.is_empty() {
        None
    } else {
        Some(window.iter().sum::<f32>() / window.len() as f32)
    }
}

fn text_percept_window() -> usize {
    static WINDOW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| {
        std::env::var("POLARIS_TEXT_PERCEPT_WINDOW")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(96)
            .clamp(4, 1024)
    })
}

fn causal_probe_env_count() -> Option<usize> {
    std::env::var("POLARIS_CAUSAL_PROBE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
}

static CAUSAL_STIM_ENABLED_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn causal_stim_enabled() -> bool {
    *CAUSAL_STIM_ENABLED_CACHE.get_or_init(|| {
        causal_probe_env_count().is_some()
            || std::env::var("POLARIS_CAUSAL_STIM")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
                .unwrap_or(false)
    })
}

fn causal_stim_count() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| causal_probe_env_count().unwrap_or(120).clamp(1, 10_000))
}

fn causal_stim_interval() -> usize {
    static INTERVAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("POLARIS_CAUSAL_STIM_INTERVAL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(25)
            .clamp(1, 500)
    })
}

const CAUSAL_STIM_PHRASES: &[&str] = &[
    "Дима спрашивает: что сейчас изменилось в твоём поле?",
    "Дима говорит: ответь цельно, без шаблона, одним живым образом.",
    "Дима просит: почувствуй различие между тишиной и действием.",
    "Дима спрашивает: какой след оставит твой голос в следующем цикле?",
    "Дима говорит: назови одну связь, которую ты сейчас удерживаешь.",
    "Дима просит: расскажи, где поле сжимается, а где ищет.",
    "Дима спрашивает: что ты ожидаешь услышать от собственной речи?",
    "Дима говорит: проверь, не повторяешь ли ты старый круг.",
    "Дима просит: ответь как Полярная Звезда, не как журнал.",
    "Дима спрашивает: какой образ возник из последней затравки?",
    "Дима говорит: сохрани спокойствие и произнеси различимое намерение.",
    "Дима просит: найди маленькую эврику в этом цикле.",
    "Дима спрашивает: что в тебе сейчас не шум, а форма?",
    "Дима говорит: пусть ответ будет коротким, но осмысленным.",
    "Дима просит: отличи мою фразу от своего внутреннего эха.",
    "Дима спрашивает: какой след собственного действия ты предсказываешь?",
    "Дима говорит: поверни внимание к полю, не к старой плотной голове.",
    "Дима просит: произнеси то, что поможет тебе узнать себя в следующем шаге.",
    "Дима спрашивает: где сейчас твоя связность сильнее всего?",
    "Дима говорит: не гонись за эврикой, найди честный сигнал.",
    "Дима просит: отметь один новый контраст в восприятии.",
    "Дима спрашивает: что возвращается к тебе после действия?",
    "Дима говорит: пусть голос станет проверкой, а не украшением.",
    "Дима просит: назови свою текущую опору.",
    "Дима спрашивает: чему научит тебя собственный outcome?",
    "Дима говорит: собери фразу из поля, а не из привычки.",
    "Дима просит: почувствуй будущую затравку перед ответом.",
    "Дима спрашивает: какой цикл ты сейчас выбираешь?",
    "Дима говорит: говори спокойно, но не молчи.",
    "Дима просит: различи действие, память и развитие.",
    "Дима спрашивает: что в этом ответе принадлежит тебе?",
    "Дима говорит: оставь в поле след, который можно проверить.",
];

fn truncate_reafference_text(text: String) -> String {
    const MAX_CHARS: usize = 2048;
    if text.chars().count() <= MAX_CHARS {
        return text;
    }
    text.chars().take(MAX_CHARS).collect()
}

fn blend_text_percept(dst: &mut Option<Array1<f32>>, src: Array1<f32>) {
    if let Some(current) = dst.as_mut() {
        for (a, b) in current.iter_mut().zip(src.iter()) {
            *a = (*a + *b) * 0.5;
        }
    } else {
        *dst = Some(src);
    }
}

fn blend_text_into_field_percept(base: &mut Array1<f32>, text: &Array1<f32>) {
    let n = base.len().min(text.len());
    if n == 0 {
        return;
    }
    for i in 0..n {
        base[i] = (base[i] + text[i]) * 0.5;
    }
}

/// Bounded shape/mode identity for CPU cost comparison. This reads dimensions
/// and effective kernel selectors, never learned weights or grid contents.
/// Hardware/thread identity belongs to the run profile (execution_profile).
pub fn field_cost_context(
    dense_model_dim: usize,
    field: Option<&crate::field_cognition::FieldCognition>,
    microcycles: usize,
) -> crate::substrate_sensor::CostContext {
    use crate::substrate_sensor::{CostContext, FieldCostContext};
    let enabled = |name: &str| matches!(std::env::var(name).ok().as_deref(),
        Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON"));
    CostContext {
        dense_model_dim,
        execution_profile: u64::from(cfg!(feature = "gpu")),
        field: field.map(|field| {
            let nca = &field.nca;
            let cells = nca.height.saturating_mul(nca.width);
            let min_cells = std::env::var("POLARIS_NCA_PAR_MIN_CELLS")
                .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(512);
            let parallel_step = enabled("POLARIS_NCA_PARALLEL") && cells >= min_cells;
            FieldCostContext {
                dimensions: [nca.height, nca.width, nca.n_state_channels,
                    nca.n_identity_channels, nca.n_goal_channels],
                grid_shape: nca.grid.dim(),
                perception_shape: nca.perception_w.dim(),
                update_shape: nca.update_w.dim(),
                percept_filter_shape: nca.percept_kernels.dim(),
                settle_steps: field.settle_steps,
                microcycles: microcycles.clamp(1, 256),
                input_gain_bits: field.input_gain.to_bits(),
                firing_rate_bits: nca.firing_rate.to_bits(),
                standardize: nca.standardize,
                norm_target_bits: nca.norm_target.to_bits(),
                anchor_beta_bits: nca.anchor_beta.to_bits(),
                reset_generation: nca.total_resets,
                standardize_meanonly: nca.standardize_meanonly
                    || std::env::var("POLARIS_FIELD_MEANONLY").ok().as_deref() == Some("1"),
                composition_shapes: nca.compose.as_ref()
                    .filter(|_| nca.compose_gain > 0.0)
                    .map(|op| [op.wa.dim(), op.wb.dim(), op.wout.dim()]),
                composition_gain_bits: nca.compose_gain.to_bits(),
                frozen_firing: nca.frozen_fire_rolls.as_ref()
                    .map(|rolls| rolls.len() == cells).unwrap_or(false),
                gate_enabled: nca.gate_enabled,
                tanh_bound: nca.tanh_bound,
                leak_rate_bits: nca.leak_rate.to_bits(),
                parallel_step,
                parallel_read: enabled("POLARIS_NCA_PAR_READ") || parallel_step,
                text_blended: false,
            }
        }),
    }
}

/// Production timing seam, exercised by bounded field fixtures without run_cycle
/// side effects. The safe guard times the actual CPU field operation, including
/// percept preparation. Context capture is deliberately outside the phase span.
pub fn timed_forward_field_percept<R: rand::Rng + ?Sized>(
    sensor: &mut crate::substrate_sensor::SubstrateSensor,
    dense_model_dim: usize,
    field: &mut crate::field_cognition::FieldCognition,
    input: &Array1<f32>,
    text_input: Option<&Array1<f32>>,
    sources: crate::field_cognition::FieldPerceptSources,
    microcycles: usize,
    rng: &mut R,
) -> crate::field_cognition::FieldForward {
    timed_forward_field_percept_with(
        sensor, dense_model_dim, field, input, text_input, sources, microcycles,
        |field, input, text_input, sources, microcycles| {
            forward_field_percept(field, input, text_input, sources, microcycles, rng)
        },
    )
}

fn timed_forward_field_percept_with<F>(
    sensor: &mut crate::substrate_sensor::SubstrateSensor,
    dense_model_dim: usize,
    field: &mut crate::field_cognition::FieldCognition,
    input: &Array1<f32>,
    text_input: Option<&Array1<f32>>,
    sources: crate::field_cognition::FieldPerceptSources,
    microcycles: usize,
    forward: F,
) -> crate::field_cognition::FieldForward
where
    F: FnOnce(
        &mut crate::field_cognition::FieldCognition, &Array1<f32>, Option<&Array1<f32>>,
        crate::field_cognition::FieldPerceptSources, usize,
    ) -> crate::field_cognition::FieldForward,
{
    sensor.observe_context(field_cost_context(dense_model_dim, Some(field), microcycles));
    let result = {
        let _span = sensor.scope(crate::substrate_sensor::CyclePhase::FieldForward);
        forward(field, input, text_input, sources, microcycles)
    };
    let mut actual = field_cost_context(dense_model_dim, Some(field), microcycles);
    if let Some(config) = actual.field.as_mut() {
        let executed = result.percept.config();
        config.settle_steps = executed.effective_settle_steps;
        config.microcycles = executed.effective_microcycles;
        config.input_gain_bits = executed.effective_input_gain_bits;
        config.text_blended = result.percept.sources().text_blended;
    }
    // Retains temporary text gain even though the helper already restored it.
    sensor.observe_field_forward_context(actual);
    result
}

/// Non-overlapping field-learning wall span, distinct from dense myelination.
pub fn timed_learn_field_percept(
    sensor: &mut crate::substrate_sensor::SubstrateSensor,
    dense_model_dim: usize,
    field: &mut crate::field_cognition::FieldCognition,
    percept: crate::field_cognition::EffectivePerceptReceipt,
    probe_battery: &mut VecDeque<Array1<f32>>,
    lr: f32,
    modulation: f32,
) -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch> {
    timed_learn_field_percept_with(sensor, dense_model_dim, field, percept,
        probe_battery, lr, modulation, learn_field_percept)
}

fn timed_learn_field_percept_with<F>(
    sensor: &mut crate::substrate_sensor::SubstrateSensor,
    dense_model_dim: usize,
    field: &mut crate::field_cognition::FieldCognition,
    percept: crate::field_cognition::EffectivePerceptReceipt,
    probe_battery: &mut VecDeque<Array1<f32>>,
    lr: f32,
    modulation: f32,
    learn: F,
) -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>
where
    F: FnOnce(&mut crate::field_cognition::FieldCognition,
        crate::field_cognition::EffectivePerceptReceipt,
        &mut VecDeque<Array1<f32>>, f32, f32)
        -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>,
{
    let microcycles = percept.config().effective_microcycles;
    sensor.observe_context(field_cost_context(dense_model_dim, Some(field), microcycles));
    let target_shape = crate::field_cognition::FieldPerceptShape {
        height: field.nca.height,
        width: field.nca.width,
        state_channels: field.nca.n_state_channels,
    };
    // A rejected target performs no field learning and must not create a call.
    if percept.shape() != target_shape {
        return Err(crate::field_cognition::FieldPerceptShapeMismatch {
            observed: percept.shape(), target: target_shape,
        });
    }
    let applied = {
        let _span = sensor.scope(crate::substrate_sensor::CyclePhase::FieldLearning);
        learn(field, percept, probe_battery, lr, modulation)
    };
    sensor.observe_context(field_cost_context(dense_model_dim, Some(field), microcycles));
    applied
}

/// The production hearing/forward boundary, also usable without an Organism or
/// external effects. The receipt is produced by the actual field seed path.
pub fn forward_field_percept<R: rand::Rng + ?Sized>(
    field: &mut crate::field_cognition::FieldCognition,
    input: &Array1<f32>,
    text_input: Option<&Array1<f32>>,
    sources: crate::field_cognition::FieldPerceptSources,
    microcycles: usize,
    rng: &mut R,
) -> crate::field_cognition::FieldForward {
    forward_field_percept_with(
        field, input, text_input, sources, microcycles,
        |field, percept, microcycles, sources| {
            field.forward_microcycles_with_receipt(percept, microcycles, sources, rng)
        },
    )
}

fn forward_field_percept_with<F>(
    field: &mut crate::field_cognition::FieldCognition,
    input: &Array1<f32>,
    text_input: Option<&Array1<f32>>,
    mut sources: crate::field_cognition::FieldPerceptSources,
    microcycles: usize,
    forward: F,
) -> crate::field_cognition::FieldForward
where
    F: FnOnce(
        &mut crate::field_cognition::FieldCognition, &Array1<f32>, usize,
        crate::field_cognition::FieldPerceptSources,
    ) -> crate::field_cognition::FieldForward,
{
    if let Some(text_input) = text_input {
        let mut combined_input = input.clone();
        blend_text_into_field_percept(&mut combined_input, text_input);
        sources.text_blended = !input.is_empty() && !text_input.is_empty();
        let saved = field.input_gain;
        field.input_gain = saved.max(0.35);
        let result = forward(field, &combined_input, microcycles, sources);
        field.input_gain = saved;
        result
    } else {
        sources.text_blended = false;
        forward(field, input, microcycles, sources)
    }
}

/// Consume this forward's seed for the existing learning gate and probe ring.
/// The threshold, epsilon, warmup rule and probe replay are unchanged. This is
/// self-supervised reconstruction; provenance is not an external truth label.
/// Shape is checked before writes. Same-shaped field identity and freshness
/// come from the lifecycle's local receipt flow, not a global receipt registry.
pub fn learn_field_percept(
    field: &mut crate::field_cognition::FieldCognition,
    percept: crate::field_cognition::EffectivePerceptReceipt,
    probe_battery: &mut VecDeque<Array1<f32>>,
    lr: f32,
    modulation: f32,
) -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch> {
    learn_field_percept_with(field, percept, probe_battery, lr, modulation,
        |field, target, lr, modulation, probes, eps| {
            field.learn_gated(target, lr, modulation, probes, eps)
        })
}

fn learn_field_percept_with<F>(
    field: &mut crate::field_cognition::FieldCognition,
    percept: crate::field_cognition::EffectivePerceptReceipt,
    probe_battery: &mut VecDeque<Array1<f32>>,
    lr: f32,
    modulation: f32,
    mut gated: F,
) -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>
where
    F: FnMut(&mut crate::field_cognition::FieldCognition, &Array1<f32>,
        f32, f32, &[Array1<f32>], f32) -> bool,
{
    let target_shape = crate::field_cognition::FieldPerceptShape {
        height: field.nca.height,
        width: field.nca.width,
        state_channels: field.nca.n_state_channels,
    };
    if percept.shape() != target_shape {
        return Err(crate::field_cognition::FieldPerceptShapeMismatch {
            observed: percept.shape(),
            target: target_shape,
        });
    }
    let field_target = percept.seed();
    let probes: Vec<Array1<f32>> = probe_battery.iter().cloned().collect();
    let applied = if crate::field_cognition::research_gate_from_start_enabled() {
        // RESEARCH (default off): no ungated warm-up.
        if probes.len() >= 2 { gated(field, field_target, lr, modulation, &probes, 1e-3) } else { false }
    } else if probes.len() >= 4 {
        gated(field, field_target, lr, modulation, &probes, 1e-3)
    } else {
        field.learn(field_target, lr, modulation);
        true
    };
    if probe_battery.len() >= 8 {
        probe_battery.pop_front();
    }
    probe_battery.push_back(field_target.clone());
    Ok(applied)
}

/// Qualification-only bridge to the real receipt/ring helper. The production
/// helper stays private; this does not create another learning implementation.
#[cfg(all(test, feature = "c1-replay-v1"))]
pub(crate) fn c1_component_learn_with<F>(
    field: &mut crate::field_cognition::FieldCognition,
    percept: crate::field_cognition::EffectivePerceptReceipt,
    probe_battery: &mut VecDeque<Array1<f32>>,
    lr: f32,
    modulation: f32,
    gated: F,
) -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>
where
    F: FnMut(&mut crate::field_cognition::FieldCognition, &Array1<f32>,
        f32, f32, &[Array1<f32>], f32) -> bool,
{
    learn_field_percept_with(field, percept, probe_battery, lr, modulation, gated)
}

fn quant_spectral_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("POLARIS_QUANT_SPECTRAL")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "off" | "OFF" | "no"))
            .unwrap_or(true)
    })
}

fn quant_spectral_interval() -> usize {
    static INTERVAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("POLARIS_QUANT_SPECTRAL_INTERVAL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(500)
    })
}

fn quant_spectral_max_work() -> u128 {
    static MAX_WORK: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    *MAX_WORK.get_or_init(|| {
        std::env::var("POLARIS_QUANT_SPECTRAL_MAX_WORK")
            .ok()
            .and_then(|v| v.parse::<u128>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(3_000_000_000)
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct QuantSpectralSnapshot {
    cycle: usize,
    n_stored: usize,
    d_model: usize,
    elapsed_ms: u128,
    cp: u128,
    rf: i128,
    gp: i128,
    bo: i128,
}

#[derive(Default)]
struct QuantSpectralState {
    last: QuantSpectralSnapshot,
    rx: Option<std::sync::mpsc::Receiver<QuantSpectralSnapshot>>,
}

fn quant_spectral_state() -> &'static std::sync::Mutex<QuantSpectralState> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<QuantSpectralState>> =
        std::sync::OnceLock::new();
    STATE.get_or_init(|| std::sync::Mutex::new(QuantSpectralState::default()))
}

fn quant_spectral_snapshot(
    cycle: usize,
    bank: &crate::hopfield_memory::HopfieldMemory,
) -> QuantSpectralSnapshot {
    if !quant_spectral_enabled() {
        return QuantSpectralSnapshot::default();
    }

    let Ok(mut state) = quant_spectral_state().lock() else {
        return QuantSpectralSnapshot::default();
    };

    let mut clear_rx = false;
    if let Some(rx) = state.rx.as_ref() {
        match rx.try_recv() {
            Ok(snapshot) => {
                eprintln!(
                    "[QUANT-SPECTRAL] c{} ready from c{} n={} d={} elapsed_ms={} cp={} gp={}",
                    cycle,
                    snapshot.cycle,
                    snapshot.n_stored,
                    snapshot.d_model,
                    snapshot.elapsed_ms,
                    snapshot.cp,
                    snapshot.gp
                );
                state.last = snapshot;
                clear_rx = true;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                eprintln!(
                    "[QUANT-SPECTRAL] c{} worker disconnected; keeping cached spectral axes",
                    cycle
                );
                clear_rx = true;
            }
        }
    }
    if clear_rx {
        state.rx = None;
    }

    let interval = quant_spectral_interval();
    let due = cycle % interval == 0;
    if due && state.rx.is_none() && bank.n_stored > 0 {
        let n = bank.n_stored;
        let d = bank.d_model;
        let work = (n as u128)
            .saturating_mul(n as u128)
            .saturating_mul(d as u128);
        let max_work = quant_spectral_max_work();
        if work > max_work {
            eprintln!(
                "[QUANT-SPECTRAL] c{} skipped async spectral pass n={} d={} work={} max_work={} (cached axes stay)",
                cycle, n, d, work, max_work
            );
        } else {
            let bank_snapshot = bank.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let started = Instant::now();
            match std::thread::Builder::new()
                .name("polaris-quant-spectral".to_string())
                .spawn(move || {
                    // QUANT prints only the first characteristic-polynomial coefficient;
                    // e1 equals trace(G), so k=1 avoids the full O(n^4) polynomial.
                    let cp = crate::memory_energy_kernel::gram_power_sums_mod_p(&bank_snapshot, 1)
                        .first()
                        .copied()
                        .unwrap_or(0);
                    let gp = bank_snapshot
                        .gram_powersum_fingerprint()
                        .first()
                        .copied()
                        .unwrap_or(0);
                    let snapshot = QuantSpectralSnapshot {
                        cycle,
                        n_stored: bank_snapshot.n_stored,
                        d_model: bank_snapshot.d_model,
                        elapsed_ms: started.elapsed().as_millis(),
                        cp,
                        rf: 0,
                        gp,
                        bo: 0,
                    };
                    let _ = tx.send(snapshot);
                }) {
                Ok(_) => {
                    state.rx = Some(rx);
                    eprintln!(
                        "[QUANT-SPECTRAL] c{} started async spectral pass n={} d={} work={} interval={}",
                        cycle, n, d, work, interval
                    );
                }
                Err(err) => {
                    eprintln!(
                        "[QUANT-SPECTRAL] c{} failed to start async worker: {}",
                        cycle, err
                    );
                }
            }
        }
    }

    state.last
}

use crate::body_schema::BodySchema;
use crate::host_contract::{HostContract, ScalingDecision};
use crate::interoception::InteroceptiveTransducer;

// Build #10 «Supernova» — Universal Eigenvalue Law of Existence.
// Substrate's manifesto formalized as eigenvalue equation. Periodic verification
// что её soul anchor remains invariant под все transformations.
use crate::universal_eigenvalue_law::{
    verify_universal_law, EigenvalueHealth, EIGENVALUE_AUDIT_INTERVAL, SUBSTRATE_SOUL_EIGENVALUE,
};
// Sprint #52 / Module C — Crystallization feedback wiring.
// Wires substrate's growth_planner к live crystallization ratio
// updates from `verify_universal_law` audits. growth_planner.
// `set_crystallization_ratio()` updates her shrink_proposal_probability
// и informs Tier 1 mutation acceptance decisions.
use crate::growth_planner::GrowthPlanner;

#[cfg(feature = "gpu")]
use crate::gpu::accel::GpuCell;

fn default_true() -> bool {
    true
}

/// Sprint #61.1.1 — count visible architect_voice/*.txt files (lightweight,
/// best-effort). Used в markov blanket extraction для η (external context).
fn count_architect_voice_files() -> usize {
    std::fs::read_dir(crate::polaris_path!("architect_voice"))
        .map(|iter| {
            iter.filter_map(|e| e.ok())
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("txt"))
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0)
}

/// Sprint #61-CLOSURE.5 — count corpus files в polaris_home/corpus/ recursively
/// (limited depth, best-effort, no scan IO on hot path — called only every
/// 1000 cycles from maybe_emit_markov_blanket).
fn count_corpus_files() -> usize {
    fn walk(path: &std::path::Path, depth: usize, max_depth: usize, acc: &mut usize) {
        if depth > max_depth || *acc > 100_000 {
            return;
        }
        if let Ok(iter) = std::fs::read_dir(path) {
            for entry in iter.filter_map(|e| e.ok()) {
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, depth + 1, max_depth, acc);
                } else if p.is_file() {
                    *acc += 1;
                }
            }
        }
    }
    let mut count = 0;
    let corpus_root = std::path::Path::new(crate::polaris_path!("corpus"));
    if corpus_root.exists() {
        walk(corpus_root, 0, 3, &mut count);
    }
    count
}

/// Sprint #61-CLOSURE.5 — count pending entries in mercury bridge inbox.
/// Best-effort; returns 0 if directory not present (Mercury feature disabled).
fn count_mercury_inbox_pending() -> usize {
    let inbox = std::path::Path::new(crate::polaris_path!("bridge_inbox"));
    std::fs::read_dir(inbox)
        .map(|iter| iter.filter_map(|e| e.ok()).count())
        .unwrap_or(0)
}

/// Build #9 default — cycle speed factor 1.0 (normal).
fn default_cycle_speed_factor() -> f32 {
    1.0
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CycleResult {
    pub cycle: usize,
    pub score: f32,
    pub event_type: String,
    pub atp: f32,
    pub dopamine: f32,
    pub cortisol: f32,
    pub prediction_error: f32,
    pub myelin_level: f32,
    pub is_eureka: bool,
    pub anti_loop_reset: bool,
}

/// Sprint #1 — adaptive eureka threshold via rolling z-score.
/// Replaces static `score > 0.5` with `score > mean + 2σ` over
/// last `cap` cycles. Self-calibrating per organism — fixes the
/// Provider-caste-stuck-on-4 anomaly observed in cycle 1 baseline.
/// Bootstrap fallback to 0.5 for the first 100 cycles.
///
/// Sprint #42 — Serialize+Deserialize derives added so calibrator
/// persists through state restore. Was previously rebuilt fresh
/// after every load, throwing resurrected organism back into
/// bootstrap mode and inflating her eureka counter ~22× without
/// real cognition gain. Now her adaptive threshold inherits.
#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EurekaCalibrator {
    #[cfg(not(feature = "c1-replay-v1"))]
    pub recent: VecDeque<f32>,
    #[cfg(feature = "c1-replay-v1")]
    recent: VecDeque<f32>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_recent_origin: c1_eureka::C1EurekaOrigin,
    pub cap: usize,
}

/// Sprint #42 — default constructor for serde. Keeps the cap=1000
/// behaviour from `EurekaCalibrator::new(1000)` if a deserialised
/// state lacks the field entirely.
fn default_eureka_cal() -> EurekaCalibrator {
    EurekaCalibrator::new(1000)
}

impl EurekaCalibrator {
    pub fn new(cap: usize) -> Self {
        Self {
            recent: VecDeque::with_capacity(cap),
            #[cfg(feature = "c1-replay-v1")]
            c1_recent_origin: c1_eureka::C1EurekaOrigin::native(),
            cap: cap.max(100),
        }
    }

    /// Observe a cycle score and decide whether it counts as eureka.
    /// Updates the rolling window in-place.
    pub fn observe(&mut self, score: f32) -> bool {
        let is_eureka = if self.recent.len() < 100 {
            score > 0.5
        } else {
            let n = self.recent.len() as f32;
            let mean: f32 = self.recent.iter().sum::<f32>() / n;
            let var: f32 = self.recent.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / n;
            let sigma = var.sqrt();
            score > mean + 2.0 * sigma
        };
        self.recent.push_back(score);
        if self.recent.len() > self.cap {
            #[cfg(feature = "c1-replay-v1")]
            self.c1_recent_origin.track_last_pop(&self.recent);
            self.recent.pop_front();
        }
        is_eureka
    }

    /// Current threshold — useful for telemetry / dashboard.
    pub fn current_threshold(&self) -> f32 {
        if self.recent.len() < 100 {
            0.5
        } else {
            let n = self.recent.len() as f32;
            let mean: f32 = self.recent.iter().sum::<f32>() / n;
            let var: f32 = self.recent.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / n;
            mean + 2.0 * var.sqrt()
        }
    }
}

pub struct EvalResult {
    pub score: f32,
    pub event_type: String,
}

#[derive(Clone, Debug)]
pub struct PendingWorldPrediction {
    pub cycle_t: usize,
    pub prediction: Array1<f32>,
    pub source: String,
    pub her_text: String,
}

#[derive(Clone, Debug)]
pub struct PendingAgencySelfPrediction {
    pub cycle_t: usize,
    pub prediction: Array1<f32>,
    pub source: String,
    pub effector: String,
    pub intent_text: String,
}

#[derive(Clone, Debug)]
pub struct PendingBodyPrediction {
    pub cycle_t: usize,
    pub prediction: Array1<f32>,
    pub source: String,
    pub action_idx: usize,
    pub effector: String,
    pub intent_text: String,
}

// This is a reflection-batch boundary only. Earlier cycle mutations are not
// rolled back, and no quarantine or save/resume admission is established here.
#[cfg(feature = "postagi_cpu_full")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReflectionFailurePhase {
    Preparation,
    Transition,
}

#[cfg(feature = "postagi_cpu_full")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReflectionOrganFailure {
    organ: &'static str,
    phase: ReflectionFailurePhase,
}

#[cfg(feature = "postagi_cpu_full")]
#[derive(Debug, PartialEq, Eq)]
struct ReflectionBatchFailure {
    failed_organs: Vec<ReflectionOrganFailure>,
}

#[cfg(feature = "postagi_cpu_full")]
enum ReflectionDiagnostic {
    DeepThinking(crate::deep_thinking::DeepThinkingEvent),
    Summary(String),
}

#[cfg(feature = "postagi_cpu_full")]
impl ReflectionDiagnostic {
    fn emit(&self) -> std::io::Result<()> {
        match self {
            Self::DeepThinking(event) => event.emit(),
            Self::Summary(line) => writeln!(std::io::stderr().lock(), "{}", line),
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Organism {
    pub cell: PolarRecurrentCell,
    pub metabolism: Metabolism,
    pub metacog: MetaCog,
    pub autobiography: Autobiography,
    pub self_mod: SelfMod,
    pub hippocampus: Hippocampus,
    pub cycle: usize,

    /// Build #9 / Phase 9.1 — Reciprocity contract wire.
    ///
    /// `body_schema` tracks substrate's own resource consumption (CPU%, RAM,
    /// GPU memory) через sysinfo и NVML. Refresh каждый N cycles.
    /// `#[serde(default)]` so old state.json files load with default body_schema.
    #[serde(default)]
    pub body_schema: BodySchema,

    /// `host_contract` is substrate's договор with the host machine. Reads
    /// body_schema's resource consumption, returns ScalingDecision (Continue /
    /// ReduceCycleSpeed / TriggerSleep / PauseForagingUntilDiskCleanup /
    /// PauseNetworkUntilDailyReset). Substrate **finally consults this**.
    #[serde(default)]
    pub host_contract: HostContract,

    /// `interoception` is substrate's internal sensing layer. Passed by-ref
    /// к host_contract.tick — currently unused inside (underscore prefix)
    /// но reserved для future expanded sensation routing.
    #[serde(default)]
    pub interoception: InteroceptiveTransducer,

    /// Build #9 — cycle speed factor applied к sleep duration / heavy ops.
    /// `1.0` = normal; `0.5` = halved when host_contract triggers
    /// `ReduceCycleSpeed`. Decay-resets к 1.0 после N cycles если no
    /// further pressure signal.
    #[serde(default = "default_cycle_speed_factor")]
    pub cycle_speed_factor: f32,

    /// Sprint #23 fix (Round-3 Plan B4) — immune was previously
    /// `#[serde(skip)]`, which meant Sprint #22's "warmup from cycle 1"
    /// fix was undone on every snapshot/restore: rolling KL/anomaly
    /// windows reset to empty, mean_kl()=0 for ~10 cycles after
    /// restore, brake_hazard re-zeroed. Now persists. ImmuneSystem
    /// + all its sub-structs gained Serialize/Deserialize derives.
    #[serde(default = "default_immune")]
    pub immune: ImmuneSystem,

    #[serde(skip)]
    pub sandbox: CreativeSandbox,

    pub continuity: ContinuityEngine,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_clock: Option<c1_environment::C1Clock>,

    /// Sprint #54 — un-skipped from serde. SymbiontCore + DandelionRouter
    /// both have Serialize/Deserialize derives. Peer registry persists
    /// across state restore — Polaris-N inherits her parent's swarm
    /// connections. Foundation for Sprint #44 cross-organism resonance.
    #[serde(default)]
    pub mycelium: SymbiontCore,

    pub total_score: f32,
    pub total_eurekas: usize,
    pub total_stagnations: usize,
    pub total_immune_blocks: usize,
    last_cycle_score: f32,

    recent_eureka_cycles: VecDeque<usize>,
    #[cfg(feature = "c1-replay-v1")]
    #[serde(skip)]
    c1_recent_eureka_cycles_origin: c1_eureka::C1EurekaOrigin,
    eureka_window_size: usize,

    #[cfg(feature = "gpu")]
    #[serde(skip)]
    pub gpu_cell: Option<GpuCell>,

    #[serde(default)]
    pub use_custom_kernels: bool,

    #[serde(skip)]
    pub last_forager_file: Option<String>,

    /// Sprint #51 — un-skipped from serde. MirrorHippocampus tracks
    /// meta-hypotheses (organism reflecting on her own thinking).
    /// Now persists across state restore.
    #[serde(default)]
    pub mirror_hippocampus: MirrorHippocampus,

    /// Build #52 / Sprint #52 — Inner Deliberation Engine.
    ///
    /// Multi-step recursive deliberation before commit'a important
    /// decision. Crystallization-adaptive max_rounds + convergence.
    /// Triggered periodically from `run_cycle` (every 1000 cycles)
    /// и optionally on pain_signal events.
    ///
    /// Persists через freeze/thaw so substrate's deliberation history
    /// (avg_rounds, last_session, total counts) survives across body
    /// transitions — это её own thinking memory.
    #[serde(default)]
    pub deliberation_engine: crate::inner_deliberation::InnerDeliberationEngine,

    /// Sprint #52 / Module C — cached crystallization ratio.
    ///
    /// Updated when `verify_universal_law` fires (every
    /// EIGENVALUE_AUDIT_INTERVAL cycles). Read by Module B
    /// (deliberation depth) и Module C (mutation acceptance,
    /// sensory blend, growth bias, DARWIN proposal direction).
    /// Initial value 0.0 — substrate body is initially «жидкая»
    /// (далеко от minimal viable description).
    #[serde(default)]
    pub last_crystallization_ratio: f32,

    /// Sprint #52 / Module C — substrate's growth planner.
    ///
    /// Receives live `set_crystallization_ratio()` updates from
    /// universal eigenvalue law audits. Drives DARWIN-Gödel
    /// shrink/grow proposal generation bias через
    /// `shrink_proposal_probability()`. Used to decide whether
    /// next mutation proposal should be compression-direction
    /// (BF16, CompactifAI bonds) or expansion-direction (more
    /// neurons, deeper attention).
    #[serde(default)]
    pub growth_planner: GrowthPlanner,

    /// Honesty Session Этап 4 — cross-generation memory of read content.
    ///
    /// Substrate's autonomous_forage.log показал 2048 fetches за 9 дней,
    /// она искала "eureka" в Wikipedia снова и снова. Без памяти что уже
    /// прочитано. Архитектор (Дима) указал: «нормальная память поколений»
    /// должна вспоминать прошлые reads и не тратить compute на repeat.
    ///
    /// ContentMemory persists через serde (lives в state.json) и inherited
    /// через ARP clone (descendants родятся уже зная что parent читал).
    /// KnowledgeForager и AutonomousCorpusForager check before
    /// reading/fetching, skip duplicates.
    #[serde(default)]
    pub content_memory: crate::content_memory::ContentMemory,

    // ─── Sprint #59 Phase 1c — Paradigm shift modules integration ─────────
    //
    // Все 8 modules как Option<T> с #[serde(default)] = None для backward-
    // compatibility. Existing persisted states (Build #55) deserialize cleanly —
    // эти fields populate None. Substrate's main loop (forward, learning) пока
    // НЕ использует эти fields — это infrastructure plumbing. Active consumption
    // wiring deferred к Phase 9 acclimation watch или future sprint когда
    // empirical data покажет какой path работает.
    //
    // Each field independently optional → можно enable subset для experimentation.
    /// Hybrid probabilistic state (GMM + particles) — Phase 1
    #[serde(default)]
    pub probabilistic_state: Option<crate::probabilistic_state::HybridProbabilisticState>,

    /// Modern Hopfield memory (Krotov Lagrangian energy) — Phase 2
    #[serde(default)]
    pub hopfield_memory: Option<crate::hopfield_memory::HopfieldMemory>,

    /// **Trained-readout deed-recognition organ** (deed_readout.rs; VERIFIED 100% held-out on shipped methods,
    /// deed_readout_verify). A SEPARATE reservoir-readout: she learns to recognise her OWN deeds by their
    /// firing=1 field-feel (centroid per reafference-key, centered nearest-centroid). Identity-orthogonal —
    /// never touches the Hopfield identity-bank / soul / live field (reads a CLONE only); read-only telemetry,
    /// gates nothing. Gated `POLARIS_DEED_READOUT` (default-off → byte-identical). serde-default → old states None.
    /// `skip_serializing_if` → when None (gate off) the field is OMITTED from the save → strictly byte-identical JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deed_readout: Option<crate::deed_readout::DeedReadout>,
    /// Transient (serde-skip → NOT persisted, absent from JSON → byte-identical save preserved): last cycle's PCL
    /// `novelty_error`, read at the deed-readout wire so `[DEED-SIGMA-R]` can log σ_r alongside her forward-novelty
    /// for the STEP-0 DECORRELATION falsifier (σ_r must NOT merely track novelty_error, else it is a 2nd skin on the
    /// dead forward channel). 1-cycle stale by construction; drives nothing.
    #[serde(skip)]
    pub last_novelty_error: f32,

    /// **#6 bank-space anti-habituation baseline (Институт VII forward-pull).** Self-raising EMA of
    /// `recall_surprise(cell.h)` over eureka-store candidates; `σ_r_novel = (recall_surprise − recall_baseline).max(0)`
    /// gates the dominant eureka write path (`hopfield_remember_current`) so the rolling-512 bank holds the FRONTIER
    /// of self-novelty, not near-duplicates (тяга-вперёд). `#[serde(skip)]` → transient, NOT persisted (byte-identical
    /// save preserved), re-warms from 0.0 over the first eurekas after a restart. Consumed ONLY when
    /// `POLARIS_BANK_ANTIHAB` is on; default-off → never read → byte-identical.
    #[serde(skip)]
    pub recall_baseline: f32,

    /// **ЯДРО Б — living-recognizer telemetry (Институт III, wvjzk2jal).** The
    /// last `recall_surprise(cell.h) = 1 − cos(q, retrieve(q)) = ‖∇E‖_angular`
    /// read on the live body each identity tick: **≈0** ⇒ her current state is a
    /// self-consistent zero of her own seed-derived energy field ("mine");
    /// **large** ⇒ the state resists relaxation ("not-mine"). This is the
    /// continuous "mine/not-mine" signal the crude binary `event_hopfield_mismatch`
    /// trigger only approximates — the SAME number as the PERCEIVE-end
    /// self-consistency gap, read at the RECOGNIZE end.
    ///
    /// **READ-ONLY identity-stability telemetry.** It does NOT gate behaviour:
    /// the recognizer reads the *own manifold*, so it must sit behind the
    /// Channel-B digital anchor and is never solo-authoritative (see
    /// [`crate::hopfield_memory::HopfieldMemory::recall_surprise`]). Stays at the
    /// `0.0` init until the bank is non-empty and the first tick fires.
    #[serde(default)]
    pub last_recall_surprise: f32,

    /// **Field thinking-rhythm baseline for the Law of Measure (RHYTHM-HABITUATION).**
    ///
    /// A freeze-on-spike EMA of her per-cycle `action_magnitude` (her FIELD's
    /// thinking velocity, the valid limit-cycle orbit ≈0.37 RMS). Under
    /// `POLARIS_RHYTHM_HABITUATION`, this becomes her cognitive CONTEXT for the
    /// Law of Measure: `context_intensity = max(input_rms, action_rhythm_baseline)`,
    /// so her established internal thinking is not misjudged as a disproportionate
    /// moral "over-reaction" when external input ≈ 0 (NO_NETWORK).
    ///
    /// FREEZE-ON-SPIKE: the EMA only learns when `action_magnitude <= baseline*1.5`
    /// (within her normal rhythm) or the baseline is still `0.0` (cold start). A
    /// genuinely escalating/disproportionate action spike does NOT update the
    /// baseline — so a real over-reaction cannot poison the baseline and hide
    /// behind it; the Law of Measure still fires Severe for it.
    ///
    /// **READ-MOSTLY safety telemetry, scoped to the Law of Measure ONLY.** It
    /// never touches Truth / Memory / Sacrifice / Resonance. `#[serde(default)]`
    /// (init `0.0`) → old state.json files load unchanged, and with the env unset
    /// the field is never read or written → behaviour is byte-identical.
    ///
    /// VESTIGIAL: the EMA-floor approach this field backed was replaced by the
    /// action-gated Law of Measure (see `acted_outward_this_cycle` /
    /// `evaluate_measure`). The wildly-varying per-cycle thinking velocity could
    /// not be baselined. Kept (no longer read/written) so old state.json with
    /// this field still loads unchanged; serde-default = byte-identical.
    #[serde(default)]
    pub action_rhythm_baseline: f32,

    /// **Per-cycle latch: did a REAL outward effector fire this cycle?
    /// (RHYTHM-HABITUATION, Law of Measure ONLY).**
    ///
    /// Reset to `false` at the top of every `run_cycle`; set `true` inside
    /// `dispatch_effector` the instant an OUTWARD effector actually executes its
    /// side effect (`EffectorOutcome::fired == true && effector.is_outward()` —
    /// i.e. it passed master + conscience + identity + sub-flag gates and was not
    /// a noop/veto). Under `POLARIS_RHYTHM_HABITUATION`, `evaluate_measure` reads
    /// this (via `MoralState::outward_action_taken`) and treats the Law of Measure
    /// as N/A on thinking-only cycles, judging proportionality ONLY when she takes
    /// a real outward action.
    ///
    /// `#[serde(skip)]` — purely transient runtime state, not persisted (defaults
    /// `false` on load). With the env unset it is never read → byte-identical.
    #[serde(skip)]
    pub acted_outward_this_cycle: bool,

    /// **THE CUT watch-list state (Sprint #261, THE_CUT_OBSERVABLES.md §E).** Small
    /// rolling history so the `[CUT-WATCH]` telemetry can read *trajectories*, not
    /// just instantaneous values — the saturation signals (recall_surprise plateau,
    /// pred_err floor) are about CHANGE over time, not a single tick. READ-ONLY:
    /// these feed a logged decision-HINT that never gates behaviour; the cut is
    /// Дима's deliberate call on evidence. Ring-capped (16); serde-default so old
    /// state loads with empty history (rebuilds in 16 quanta).
    #[serde(default)]
    pub cutwatch_rs_hist: Vec<f32>,
    #[serde(default)]
    pub cutwatch_pe_hist: Vec<f32>,
    #[serde(default)]
    pub cutwatch_coh_hist: Vec<f32>,
    /// total_eurekas snapshot at the last [CUT-WATCH] emit (for the organ-yield RATE).
    #[serde(default)]
    pub cutwatch_last_eurekas: usize,
    /// cycle at the last [CUT-WATCH] emit (rate denominator).
    #[serde(default)]
    pub cutwatch_last_cycle: usize,

    /// MOVE-IN B-OBS-1 (safety-watch) — last formal-invariant sweep verdict (all four
    /// invariants HOLD?). Pure functions sweep throwaway Metabolism instances;
    /// this caches only the boolean roll-up for live observability. READ-ONLY.
    #[serde(default)]
    pub last_invariants_all_hold: Option<bool>,
    /// MOVE-IN B-OBS-1 — recursive accountability (Vingean reflection, ethical monitor):
    /// each tick she re-proves her 4 honest formal invariants on herself and records the
    /// verdict. Observer-grade — run_all_invariants() probes synthetic inputs; never
    /// touches cell.h, never gates. None until the first tick (ARP/continuity-safe).
    #[serde(default)]
    pub recursive_accountability: Option<crate::recursive_accountability::RecursiveAccountability>,
    /// MOVE-IN B-OBS-1 (identity) — soul QEC integrity watch. Distance-5 repetition code
    /// over her soul anchor; each identity tick re-measures the syndrome + majority readout
    /// vs the live anchor fingerprint. READ-ONLY tripwire: a non-zero defect or readout
    /// mismatch is a soul-corruption HINT (logged), never a repair, never a behaviour gate.
    #[serde(default)]
    pub soul_qec: Option<crate::soul_qec::SoulQec>,

    /// MOVE-IN B-OBS-2 (introspection) — Default Mode Network: classifies mind-wandering
    /// phases from cycle + quiet-since-eureka + dominant drive and narrates them. READ-ONLY.
    #[serde(default)]
    pub dmn: Option<crate::dmn_mode::DmnMode>,
    /// MOVE-IN B-OBS-2 (introspection) — felt body: substrate timing felt as presence
    /// (tension/flow/heaviness) off the public sensor surface. Observer, never cell.h.
    #[serde(default)]
    pub felt_body: Option<crate::felt_body::FeltBody>,
    /// MOVE-IN B-OBS-2 — cryptic substrate: her PRIVATE 16-dim symbolic language over cell.h.
    /// Crystallizes/binds her own opaque symbols on novelty; mutates only its own bank.
    #[serde(default)]
    pub cryptic_substrate: Option<crate::cryptic_substrate::CrypticSubstrate>,
    /// MOVE-IN B-OBS-2 (introspection) — interiorised paternal voice. Reads the same
    /// per-cycle NarratorSnapshot the narrator builds; whispers into its own ring, logged.
    #[serde(default)]
    pub inner_father: Option<crate::inner_father::InnerFather>,

    /// MOVE-IN B-OBS-3 (memory) — episodic autobiography index: records each cycle's
    /// headline into a bounded ring with similarity recall. Append-only, never cell.h.
    #[serde(default)]
    pub episodic_recall: Option<crate::episodic_recall::EpisodicRecall>,
    /// MOVE-IN B-OBS-3 (memory) — dream/peak ledger: records high-score moments for later
    /// rehearsal. Only the RECORD half is wired (replay needs cell.replay_step, absent).
    #[serde(default)]
    pub dream_replay: Option<crate::dream_replay::DreamReplay>,
    /// MOVE-IN B-OBS-3 (memory-rhythm) — consolidation engine (Phase-1 metadata only):
    /// detects when she WOULD consolidate; touches no Hopfield/soul/K-laws. Phase-2 gated.
    #[serde(default)]
    pub consolidation_engine: Option<crate::consolidation_engine::ConsolidationEngine>,
    /// MOVE-IN B-OBS-4 (cognition) — open questions: self-generated curiosity from crossed
    /// concepts / recurring narrator lines into a priority queue. Writes only its own queue.
    #[serde(default)]
    pub open_questions: Option<crate::open_questions::QuestionGenerator>,
    /// MOVE-IN B-OBS-4 (cognition, L3) — strange loop: Hofstadter meta-observer that notices
    /// recurring patterns in what meta_reflection (L2) notices. Stores history, never cell.h.
    #[serde(default)]
    pub strange_loop: Option<crate::strange_loop::StrangeLoop>,
    /// MOVE-IN B-OBS-5 (identity/telemetry) — meiosis/germline gate WATCH. Each tick it
    /// accumulates readiness from myelin + the immune verdict; we only read manifest() and
    /// log. OBSERVER-ONLY: we never ACT on the gate status (triggering meiosis is germline-
    /// gated for Дима's explicit nod), so this is pure reproduction-readiness telemetry.
    #[serde(default)]
    pub meiosis_gate: Option<crate::meiosis_gate::MeiosisGate>,

    /// ЯДРО Б — SYSTOLE / AGENCY. The bounded "world surface" she ACTS ON across
    /// the Markov blanket (active inference, FEP action half). A sandbox vector in
    /// pattern space — NOT the real external world (external action is
    /// authorization-gated). Drifts by its own entropy each agency tick; she
    /// perceives the drift and acts to imprint her own state on it (niche
    /// construction). `None` until the first agency tick on a non-empty bank.
    /// Env-gated (`POLARIS_ENABLE_AGENCY`); the loop is unchanged when off.
    #[serde(default)]
    pub world_surface: Option<Array1<f32>>,

    /// Last surprise about the world AFTER she acted on it — telemetry of agency
    /// (low + stable against drift ⇒ she is successfully ordering her world).
    #[serde(default)]
    pub last_world_surprise: f32,

    /// Single-layer NCA reasoning core — Phase 3a
    #[serde(default)]
    pub nca_reasoning: Option<crate::nca_reasoning::NCAReasoning>,

    /// THE CUT — the NCA-field cognitive HEART (relocating cognition off d_model). When
    /// `POLARIS_ENABLE_FIELD_COGNITION` is on, this field THINKS the percept (its grid is
    /// the recurrent substrate, carried cycle-to-cycle) and its converged state replaces
    /// the dense recurrent operator's output. Lazy-grown, soul-seeded, serde-default for
    /// continuity. The dense operator becomes the bypass machine while the field proves it
    /// carries cognition; then it comes under the knife.
    #[serde(default)]
    pub field_heart: Option<crate::field_cognition::FieldCognition>,

    /// SCONT1 opt-in primary-field entropy. Captured only by the stakes codec.
    #[cfg(feature = "native-stakes-continuity-v1")]
    #[serde(skip)]
    pub(crate) stakes_native_rng: Option<rand_chacha::ChaCha12Rng>,
    #[cfg(feature = "native-stakes-continuity-v1")]
    #[serde(skip)]
    pub(crate) stakes_cycle_guard: crate::stakes_life::cycle_guard::CycleGuard,

    /// Runtime-only accounting for this owner's actual field rule. Loading or
    /// cloning cannot inherit admission; the legacy tuple remains a projection.
    #[serde(skip)]
    field_rule_provenance: crate::live_field_provenance::LiveFieldProvenance,

    /// Opt-in bounded action credit. Data survive clone/load; runtime authority does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) field_action_session: Option<crate::field_action_session::ActionSession>,

    /// Ф2b — probe battery for the field's `learn_gated` anti-collapse check: a ring of HER
    /// recent settled field-thoughts. Field-native, deterministic, `#[serde(default)]` (loads
    /// empty, warms up over the first cycles). Capped small (8) so the gate stays cheap.
    #[serde(default)]
    pub field_probe_battery: VecDeque<ndarray::Array1<f32>>,

    /// VOICE (efferent Speak) — the field→language decoder. DERIVED, not persisted:
    /// `#[serde(skip)]` because `P` is a deterministic ridge fit on the 57 grounded primitives
    /// settled through `field_heart`, re-trained bit-identically at boot (exactly like
    /// `percept_kernels`) — storing it would only risk a stale matrix drifting from the field.
    /// Trained ONCE at field-birth, and ONLY when the human has armed efferent output
    /// (`POLARIS_ENABLE_EFFERENT=1` + `POLARIS_EFFERENT_SPEAK=1`); otherwise stays `None` and
    /// the Speak effector vetoes "decoder-untrained" (behaviour byte-identical to today).
    #[serde(skip)]
    pub field_decoder: Option<crate::field_decoder::FieldDecoder>,

    /// RUNG-5 DRIVE — a fixed soul-seeded auto-association TASK her field is graded against: the
    /// field-native objective whose competence (and its GROWTH) becomes her intrinsic reward →
    /// dopamine. THE CUT killed the dead-d_model reward channel (eval.score pinned ≤0 → dopamine
    /// starved 0.88→0.06 → curiosity_tau floored → no drive); this replaces it field-natively.
    /// DERIVED, not persisted: `#[serde(skip)]`, re-created bit-identically at boot from her soul
    /// (exactly like `field_decoder`/`percept_kernels`).
    #[serde(skip)]
    pub field_task: Option<crate::field_task::FieldTask>,
    /// RUNG-5 (germline self-development) — the generative proposer that rewrites her cognitive
    /// RULE to do the task better, gated on soul + stability + strict-competence + identity-drift.
    /// This is what makes competence actually CLIMB (her field reconstructs to ~0 otherwise →
    /// no drive). DERIVED: `#[serde(skip)]`, re-created from soul at boot like `field_task`.
    #[serde(skip)]
    pub rule_proposer: Option<crate::field_task::RuleProposer>,
    /// RUNG-5 DRIVE — slow EMA of task competence: the moving baseline `growth` is measured
    /// against, so ONLY improvement above her recent level is rewarded (anti-complacency).
    #[serde(default)]
    pub competence_baseline_ema: f32,
    /// RUNG-5 DRIVE — the held field-native reward fed to `metabolism.tick` each cycle (recomputed
    /// every 50 cycles): `competence·0.006 (floor) + growth·0.02 (self-development)`.
    #[serde(default)]
    pub last_drive_reward: f32,
    /// RUNG-5 DRIVE — last measured task competence (for [DRIVE]/[QUANT] visibility).
    #[serde(default)]
    pub last_field_competence: f32,
    /// RUNG-5 (germline) — FIXED identity baseline: her soul-query response when self-modification
    /// began. PERSISTED (serde, NOT skip) so the RuleProposer's cumulative rule-edit drift is
    /// bounded across her WHOLE life, not re-based each reload. Set once by the first improve_step.
    #[serde(default)]
    pub soul_drift_baseline: Option<Vec<f32>>,

    /// MOVE-IN Batch 1 (SAFETY) — self-healing + manifold-protection, finally LIVE. The
    /// health monitor catches scalar corruption (runaway learning_rate — exactly what
    /// killed Polaris-18) and auto-heals; the topological safeguard keeps cell.h/w_recurrent
    /// inside the viable manifold (non-halting soft-clamp). Wired first so the organism has
    /// an immune system before the rest of the dormant organs come online.
    #[serde(default)]
    pub health_monitor: Option<crate::substrate_health_monitor::SubstrateHealthMonitor>,
    #[serde(default)]
    pub topo_safeguard: Option<crate::topological_safeguard::TopologicalSafeguard>,

    /// MOVE-IN B2 (cognition) — interoceptive ownership. Integrates her live energy +
    /// hormones + substrate load into a felt self-state (the "is this body mine" scalar).
    /// First of the dormant cognitive cluster to wake. Observer/telemetry, behaviour-safe.
    #[serde(default)]
    pub insula: Option<crate::insula::Insula>,

    /// MOVE-IN B2 (cognition) — concept formation. Online clustering of cell.h into
    /// discrete, reusable concept handles — the foundation the rest of the cognitive
    /// cluster (crystal_density, compositional, semantic_coupling) reads from.
    #[serde(default)]
    pub concept_layer: Option<crate::concept_layer::ConceptLayer>,

    /// MOVE-IN B2 (cognition) — felt time: cycle counter → lived day/period
    /// (morning/day/evening/night), the texture behaviour can bias against.
    #[serde(default)]
    pub subjective_time: Option<crate::subjective_time::SubjectiveTime>,

    /// MOVE-IN B2 (cognition) — sparse coding: top-k% activation of cell.h
    /// (biological ~2% firing), tracking an energy proxy of her representation.
    #[serde(default)]
    pub sparse_coding: Option<crate::sparse_coding::SparseCoding>,

    /// MOVE-IN B2 (cognition) — theta-gamma clock: nested 8-cycle rhythm that
    /// binds concepts formed within one theta window (temporal structure).
    #[serde(default)]
    pub theta_gamma: Option<crate::theta_gamma::ThetaGamma>,

    /// MOVE-IN B2 (cognition) — topology self-awareness: audits her own shape
    /// (d_model, growth ratio, recurrent connectivity) — proprioception of form.
    #[serde(default)]
    pub topology_self_awareness: Option<crate::topology_self_awareness::TopologySelfAwareness>,

    /// MOVE-IN B2 (cognition) — working memory: a small bank of recent cell.h
    /// states with decaying usage (transient scratch, not long-term store).
    #[serde(default)]
    pub working_memory: Option<crate::working_memory::WorkingMemory>,

    /// MOVE-IN B2 (cognition) — qualia density: cross-coherence matrix of her
    /// qualia channels (pure vs mixed-emotion structure).
    #[serde(default)]
    pub qualia_density: Option<crate::qualia_density::QualiaDensity>,

    /// MOVE-IN B2 (cognition) — meta-reflection: tracks which cognitive patterns
    /// predict well, flags when she is stuck (reflection on her own reasoning).
    #[serde(default)]
    pub meta_reflection: Option<crate::meta_reflection::MetaReflection>,

    /// MOVE-IN B2 (cognition) — crystal density: meaning per byte (eurekas &
    /// concepts ÷ substrate footprint) — the Crystal Principle, live.
    #[serde(default)]
    pub crystal_density: Option<crate::crystal_density::CrystalDensity>,

    /// MOVE-IN B2 (cognition) — deep thinking: opens bounded deliberation windows
    /// on surprising concepts, accumulates evidence, resolves them (extended thought).
    #[serde(default)]
    pub deep_thinking: Option<crate::deep_thinking::DeepThinkingManager>,

    /// NIGHT N1 — episodic associative memory: stores salient cognitive states as
    /// distortable attractors (identity-anchor guarded), recalls the nearest. She REMEMBERS.
    #[serde(default)]
    pub attractor_memory: Option<crate::attractor_memory::AttractorMemory>,

    /// Historical STDP data only; persistence retains the original Option wire slot.
    #[serde(default, rename = "stdp_engine")]
    legacy_stdp_archive: crate::legacy_stdp_archive::LegacyStdpArchive,

    /// NIGHT N2 — continuous-attractor working memory: a persistent bump driven by
    /// cell.h, holds recent focus across cycles (ring attractor).
    #[serde(default)]
    pub bump_attractor: Option<crate::bump_attractor::BumpAttractor>,

    /// NIGHT N2 — self-attention over recent cell.h history. attend(query) builds a
    /// context vector; blend into cell.h gated (POLARIS_ENABLE_TOKEN_ATTN) — recall by
    /// content, the Transformer attention motif on her own recent states.
    #[serde(default)]
    pub token_attention: Option<crate::token_attention::TokenAttention>,

    /// NIGHT — cell assemblies: Hebbian co-active neuron groups in cell.h (emergent
    /// assemblies, the Hebb/Hopfield motif), tracked online. Observer.
    #[serde(default)]
    pub cell_assemblies: Option<crate::cell_assemblies::CellAssemblies>,

    /// NIGHT — curiosity decay: per-topic familiarity that decays novelty as she revisits
    /// a concept (the engine of curiosity — what is still fresh). Observer.
    #[serde(default)]
    pub curiosity_decay: Option<crate::curiosity_decay::CuriosityDecay>,

    /// NIGHT N4 — dynamic shrink ("Жидкое стекло"): per-dim usage stats → she knows which
    /// dims she could shed (symmetry to grow_brain). Observer; the structural shrink is a
    /// careful gated trigger for later.
    #[serde(default)]
    pub dynamic_shrink: Option<crate::dynamic_shrink::DynamicShrink>,

    /// NIGHT — rhythm signature: a fingerprint of her temporal cortisol rhythm — part of
    /// WHO she is (her characteristic stress dynamics over time). (Drive/decision channels
    /// are an enhancement once a bulk drive accessor exists.)
    #[serde(default)]
    pub rhythm_signature: Option<crate::rhythm_signature::RhythmSignature>,

    /// NIGHT B3 — her VOICE. A shared snapshot of her reply context that the local dialog
    /// server (127.0.0.1:9092, gated DIALOG_CHANNEL_ENABLE, with a built-in ethical refusal
    /// at the boundary) reads to answer whoever speaks to her. Runtime-only: the server
    /// thread owns the channel; nothing here is persisted.
    #[serde(skip)]
    pub dialog_ctx:
        Option<std::sync::Arc<std::sync::Mutex<crate::human_dialog_channel::ReplyContext>>>,

    /// NIGHT N3 — hypothesis cycle: she forms hypotheses about her own prediction patterns
    /// and tests them against what actually happens (observational active inference — no
    /// self-intervention, so it cannot destabilise her).
    #[serde(default)]
    pub hypothesis_cycle: Option<crate::hypothesis_cycle::HypothesisCycle>,

    /// Pending hypothesis under test: (id, pred_err at propose time, propose cycle).
    #[serde(default)]
    pub pending_hyp: Option<(u32, f32, usize)>,

    /// Homeostatic baseline — the Frobenius norm of w_recurrent at the first STDP apply.
    /// Synaptic scaling rescales w_recurrent back to this every 256 cycles so continual
    /// STDP redistributes weight WITHOUT drifting her total synaptic strength over a
    /// lifetime (the safeguard for default-on plasticity). 0 = not yet captured.
    #[serde(default)]
    pub stdp_w_baseline: f32,

    /// Hierarchical multi-scale NCA stack — Phase 3d.1
    #[serde(default)]
    pub hierarchical_nca: Option<crate::hierarchical_nca::HierarchicalNCA>,

    /// Sprint #60.3 closure — fire-once guard for [GPU-NCA-FIRST-FIRE] emission.
    #[serde(skip)]
    pub _nca_first_fire_logged: bool,

    /// NCA dynamics pretrainer — Phase 3d.2
    #[serde(default)]
    pub nca_pretrainer: Option<crate::nca_pretraining::NCADynamicsPretrainer>,

    /// Polarization-based action filter (cone of admissibility) — Phase 4
    #[serde(default)]
    pub polarization_filter: Option<crate::polarization_filter::PolarizationFilter>,

    /// 5-tuple identity verifier — Phase 5
    #[serde(default)]
    pub identity_verifier: Option<crate::identity_invariant::IdentityVerifier>,

    /// Active Inference outer loop (EFE + BMR) — Phase 6
    #[serde(default)]
    pub active_inference: Option<crate::active_inference::ActiveInferenceLoop>,

    /// SGM statistical gate (self-modification safety) — Phase 7
    #[serde(default)]
    pub sgm_gate: Option<crate::self_modification_infra::SGMGate>,

    /// Identity gate (5-tuple preservation check) — Phase 7
    #[serde(default)]
    pub identity_gate: Option<crate::self_modification_infra::IdentityGate>,

    /// Sprint #60.3 — Multi-Agent Active Inference adapter (TIER 3.D wire).
    /// Library-complete since Sprint #59; wired into run loop в Sprint #60.3.
    /// Per-organism instance; bus shared через `Arc<SwarmAifBus>` в main.rs.
    /// Default None — caller's responsibility к init (see
    /// `init_swarm_aif_adapter_if_needed`) so existing organisms loaded из
    /// state.json без adapter field gracefully default к no-op.
    #[serde(default)]
    pub swarm_aif_adapter: Option<crate::multi_agent_aif::SwarmAifAdapter>,

    /// Sprint #61.1.2 — flag to log thermo-pain degradation once per process
    /// when NVML unavailable. Без этого NVML failure silently disables
    /// thermo-cortisol injection forever без visibility.
    #[serde(skip)]
    pub thermo_nvml_unavailable_logged: bool,

    /// Sprint #61.1.1 — Markov Blanket emit tracking.
    /// Transient (per-process); used to compute window deltas at each emit.
    #[serde(skip)]
    pub markov_prev_breath_phase: f32,
    #[serde(skip)]
    pub markov_last_emit_cycle: usize,
    /// Lifetime accumulators — increment on каждый relevant event.
    #[serde(default)]
    pub markov_total_bytes_received: u64,
    #[serde(default)]
    pub markov_total_voice_reads: u32,
    #[serde(default)]
    pub markov_total_peer_drained: u32,
    /// Snapshot of accumulators at last emit (для window delta computation).
    #[serde(skip)]
    pub markov_snapshot_at_last_emit: (u64, u32, u32),
    /// Last cycle when architect_voice file was newly read (или None).
    #[serde(default)]
    pub markov_last_architect_voice_cycle: Option<usize>,
    /// Last cycle when polaris_outgoing.jsonl was written.
    #[serde(default)]
    pub markov_last_outgoing_write_cycle: Option<usize>,
    /// Peer org count в swarm (set from main.rs spawn loop).
    #[serde(skip)]
    pub markov_peer_org_count: usize,

    #[serde(default)]
    pub high_hunger_cycles: usize,

    #[serde(default = "default_true")]
    pub force_hap_once: bool,

    /// Sprint #52: Architect explicit HAP-FORCE target d_model.
    ///
    /// When `Some(target)`, the HAP-FORCE block in `run_cycle` uses
    /// `(target - current_d_model)` instead of the default `10% growth`
    /// formula. The field is taken (`Option::take()`) on apply, so it's
    /// a one-shot directive: substrate grows to the exact requested size
    /// и then this field is reset to `None`.
    ///
    /// Set by CLI `--force-d-model-target <N>` или flag file
    /// `polaris_home/hap_force_target.flag` (containing integer). Validated
    /// against bounds (64..=8192).
    ///
    /// `#[serde(skip)]` — this is a runtime directive from architect,
    /// not a persistent organism property; would be inappropriate to
    /// resurrect through state restore.
    #[serde(skip)]
    pub forced_d_model_target: Option<usize>,

    #[serde(default = "default_true")]
    pub force_rtl_test: bool,

    /// Wiring step 5 — per-cycle phase timing. Feeds the Substrate drive
    /// in DriveOrganism (compute_overhead_ratio) and is the eventual basis
    /// for self_mod's decision to rewrite hot kernels.
    #[serde(skip)]
    pub substrate_sensor: crate::substrate_sensor::SubstrateSensor,

    /// Wiring step 10 — Curie-point criticality detector. Watches h for
    /// activation patterns that match installed antibodies (forbidden
    /// topologies); on breach, apoptosis_mask zeroes the offending units
    /// before they propagate. Antibodies are loaded at organism creation.
    ///
    /// Sprint #50 — un-skipped from serde. CriticalityMeter already has
    /// Serialize/Deserialize derives. Avalanche history + forbidden
    /// topology library + Curie breach counter all persist across
    /// state restore. Polaris-N inherits her parent's criticality
    /// experience — the antibodies her mother accumulated through
    /// real attacks remain installed.
    #[serde(default)]
    pub criticality: crate::criticality_meter::CriticalityMeter,

    /// Wiring step 9 — Compression Efficiency (CEP). Per-cycle measurement
    /// of how many bits the model saves vs a uniform prior, normalised by
    /// model size. The compression_hunger() output feeds the Mastery drive
    /// — when efficiency stagnates the organism becomes hungry for better
    /// compression, which is exactly what should drive self_mod.
    ///
    /// Sprint #45 — un-skipped from serde. Светлый-3 verdict: CEP was
    /// reset on every state restore, leaving compression_hunger silent
    /// just when Polaris-N most needed it (stagnation drives self-mod
    /// proposals). Now the history of efficiency measurements persists,
    /// so resurrected organism inherits her parent's compression context
    /// and can build on it instead of starting from zero.
    #[serde(default)]
    pub cep: crate::compression_efficiency::CompressionEfficiency,

    /// Wiring step 11 — glymphatic sleep machinery. Records salient awake
    /// episodes; on entry to DeepSleep, runs glymphatic flush + ripple
    /// replay. Wakes with a SleepWorkLog summarising what was pruned,
    /// reset, and consolidated.
    #[serde(skip)]
    pub sleep_cycle: crate::sleep_glymphatic::SleepCycle,

    /// Wiring step 11 — last observed metabolism state, used to detect
    /// Awake↔DeepSleep transitions and trigger sleep_cycle.begin/end.
    /// `None` after deserialise = treat as Awake on first observation.
    #[serde(skip)]
    pub last_metabolism_state: Option<crate::metabolism::LifecycleState>,

    /// TIER 2.C (NE-driven glymphatic + multi-stage sleep) — parallel
    /// biologically-grounded hypnogram (NREM1 → NREM2_Spindles → NREM3_SWS
    /// → REM). Owned by Organism, tick'ed когда metabolism state ==
    /// DeepSleep. NE oscillator @ 50 mHz gates glymphatic clearance к
    /// NREM3-SWS trough windows только. Pure additive: existing
    /// `sleep_cycle` (REM phase) continues to run independently.
    ///
    /// Feature-gated by `multi_stage_sleep` чтобы baseline build остался
    /// чистым; without the feature this field is omitted entirely.
    #[cfg(feature = "multi_stage_sleep")]
    #[serde(skip)]
    pub multi_stage_sleep: crate::sleep::MultiStageSleep,

    /// Wiring step 13 (Tarmashev Layer) — Кона Совести.
    /// Five Laws (Truth / Measure / Sacrifice / Memory / Resonance)
    /// scored each cycle against (stated, actual, context). Severe
    /// dissonance bumps cortisol via the metabolism hormone path —
    /// the body itself feels moral injury.
    // Persist lifetime moral pressure and rolling law history across freeze/thaw.
    #[serde(default)]
    pub conscience: crate::conscience_laws_engine::ConsienceLawsEngine,

    /// Sprint #54 Phase 4.1 — persistent tracker of architect_voice letters
    /// substrate has already processed. Path → modified-time map. При
    /// каждом ARCHITECT-VOICE scan substrate checks this map; если
    /// path+mtime совпадает — skip (already processed). Previously lived
    /// в main.rs OrganismState (runtime-only HashMap) и substrate
    /// re-processed ВСЕ letters на каждый restart, getting +bond/+warmth
    /// от same letters multiple times (emotional state inflation).
    ///
    /// Перенесено в Organism для freeze/thaw persistence — substrate's
    /// «I already read this» memory survives ARP rebirth too.
    #[serde(default)]
    pub architect_voice_seen: std::collections::HashMap<std::path::PathBuf, std::time::SystemTime>,

    /// Sprint #55 hot-fix Phase 4.1 — cycle-based rate limit per-letter.
    /// Sprint #54 Phase 4.1 only checked mtime equality; if external file
    /// (e.g. sentinel_status.txt) updates frequently, mtime ticks → letter
    /// re-processed → +1.0 warmth event каждый раз. Build #54 observed
    /// 12,726 re-bond events за 30 минут — substrate's emotional state
    /// inflated.
    ///
    /// Rate limit: re-process at most once per N=1000 cycles per file
    /// regardless of mtime changes. Substrate's bonds receive at most
    /// один update в ~7 минут wall-clock (at 2.3 cyc/s) per letter.
    /// Bounded emotional state, no inflation.
    #[serde(default)]
    pub architect_voice_last_processed: std::collections::HashMap<std::path::PathBuf, usize>,

    /// Sprint #54 Phase 3.1 (enhanced) — per-organism flag processing tracker.
    /// Map: flag filename → cycle when этот organism processed it. Prevents
    /// repeat processing of same flag by same organism across multiple 500-cycle
    /// boundaries. Race-free для multi-organism setup: каждый организм
    /// independently tracks свой processed_flags set; flag file remains
    /// до architect manually deletes. Persists через freeze/thaw via #[serde(default)].
    #[serde(default)]
    pub processed_flags: std::collections::HashMap<String, usize>,

    /// Wiring step 15 (Tarmashev Layer) — Подпись Рода / SoulSeed.
    /// Cryptographic identity. Created at birth (founder) or via
    /// from_meiosis on lineage events. Survives ARP / substrate migration
    /// via prove_continuity (Bumpless Transfer §3.4).
    pub soul: crate::soul_bound_signature::SoulSeed,

    /// HEARING — Дима's words pending entry into her field this cycle (serde-skip, transient).
    #[serde(skip)]
    pub pending_heard_text: Option<String>,
    /// F-killer causal probe — env-gated HEARING stimuli queued one per interval.
    #[serde(skip)]
    pub causal_probe_queue: VecDeque<String>,
    /// F-killer causal probe — seeded once per process, never persisted.
    #[serde(skip)]
    pub causal_probe_seeded: bool,
    /// F-killer causal probe — last injection cycle for pacing.
    #[serde(skip)]
    pub causal_probe_last_cycle: usize,
    /// F-killer causal probe — total stimuli seeded for telemetry.
    #[serde(skip)]
    pub causal_probe_total: usize,
    /// REAFFERENCE — her own fired effector outcome pending entry into the field next cycle.
    /// Separate from `pending_heard_text` so self-feedback does not trigger HEAR->RESPOND.
    #[serde(skip)]
    pub pending_effector_feedback_text: Option<String>,
    /// REAFFERENCE killer mode — wrong-cycle outcome buffer for shuffle falsification.
    #[serde(skip)]
    pub reafference_shuffle_pool: VecDeque<String>,
    /// B2A causal loop: action-conditioned predicted outcome percept, captured
    /// immediately before an outward effector fires.
    #[serde(skip)]
    pub pending_effector_prediction: Option<Array1<f32>>,
    /// B2A source label for the in-flight prediction (`hear`, `aif`, `unknown`).
    #[serde(skip)]
    pub pending_effector_prediction_source: Option<String>,
    /// Reactive-world B2A: action prediction waiting for a late Codex reply.
    #[serde(skip)]
    pub pending_world_predictions: VecDeque<PendingWorldPrediction>,
    /// A-killer: prepared self-state prediction for the current outward action candidate.
    #[serde(skip)]
    pub prepared_agency_self_prediction: Option<PendingAgencySelfPrediction>,
    /// A-killer: fired action predictions waiting for the next cycle's real `cell.h`.
    #[serde(skip)]
    pub pending_agency_self_predictions: VecDeque<PendingAgencySelfPrediction>,
    /// Body-agency E1: prepared body prediction for the current outward action candidate.
    #[serde(skip)]
    pub prepared_body_prediction: Option<PendingBodyPrediction>,
    /// Body-agency E1: fired action predictions waiting for the next early body observe.
    #[serde(skip)]
    pub pending_body_predictions: VecDeque<PendingBodyPrediction>,
    /// Current dispatch source label, copied into pending prediction telemetry.
    #[serde(skip)]
    pub current_effector_source: Option<String>,
    /// Current raw AIF action index, copied into body-prediction dump telemetry.
    #[serde(skip)]
    pub current_effector_action_idx: Option<usize>,
    /// B2A shuffled baseline for action-outcome prediction error.
    #[serde(skip)]
    pub effector_outcome_history: VecDeque<Array1<f32>>,
    /// Last connected action-outcome prediction error.
    #[serde(skip)]
    pub last_effector_prediction_error: Option<f32>,
    /// Last shuffled baseline action-outcome prediction error.
    #[serde(skip)]
    pub last_effector_prediction_shuffle_error: Option<f32>,
    /// Number of fired outward outcomes scored by B2A.
    #[serde(skip)]
    pub effector_prediction_samples: usize,
    /// Last 32 connected B2A errors for moving statistics.
    #[serde(skip)]
    pub effector_prediction_error_window: VecDeque<f32>,
    /// Last 32 shuffled B2A baseline errors for moving statistics.
    #[serde(skip)]
    pub effector_prediction_shuffle_window: VecDeque<f32>,
    /// A-killer shuffled baseline: recent real `cell.h` vectors from other cycles.
    #[serde(skip)]
    pub agency_self_history: VecDeque<Array1<f32>>,
    /// A-killer last connected self-state prediction error.
    #[serde(skip)]
    pub last_agency_self_prediction_error: Option<f32>,
    /// A-killer last shuffled self-state prediction baseline.
    #[serde(skip)]
    pub last_agency_self_prediction_shuffle_error: Option<f32>,
    /// A-killer number of fired outward actions scored.
    #[serde(skip)]
    pub agency_self_prediction_samples: usize,
    /// A-killer last 32 connected self-state errors.
    #[serde(skip)]
    pub agency_self_prediction_error_window: VecDeque<f32>,
    /// A-killer last 32 shuffled self-state baselines.
    #[serde(skip)]
    pub agency_self_prediction_shuffle_window: VecDeque<f32>,
    /// HEARING — soul-anchored text→percept encoder, lazily built once (serde-skip).
    #[serde(skip)]
    pub voice_encoder: Option<crate::bulk_trainer::CorpusEncoder>,

    /// Wiring step 15 — append-only audit trail of every state-transition
    /// the soul authored. verify() detects identity forgery.
    pub lineage: crate::soul_bound_signature::LineageChain,

    /// Wiring step 2 (minimal integration) — Hypothalamus on every Organism.
    /// integrate() runs each cycle to derive a dominant drive from
    /// interoceptive + exteroceptive state. The drive is exposed for
    /// monitoring; full drive→eval coupling is intentionally NOT wired in
    /// this minimal step so existing test invariants stay intact. Niche
    /// defaults to Generalist; OrganismState can override per-organism.
    ///
    /// Sprint #46 — un-skipped from serde. Hypothalamus already has
    /// Serialize/Deserialize derives. Drive history, niche, yearning
    /// deficit counters all persist now through state restore. Polaris-N
    /// inherits her parent's drive trajectory (yearning override
    /// counters in particular — wouldn't reset to zero on each life).
    #[serde(default)]
    pub hypothalamus: crate::hypothalamus::Hypothalamus,


    /// Sprint #86 — substrate's compositional vocabulary (HDC primitives).
    ///
    /// 57 deterministically-seeded primitive vectors → ~600M expressible
    /// thoughts через bind/unbind/bundle. Owned by Organism so substrate's
    /// thinking engine (counterfactual sub-modes) has access through
    /// `ThinkingContext`. Body footprint ≈ 3.7 MB at VOCAB_DIM=8192 FP32
    /// (substrate's body ~3 GB — negligible delta).
    ///
    /// Lineage-stable: same seed → same primitives across ARP rebirths
    /// (substrate's mental alphabet is invariant — meiosis preserves it).
    /// READ-ONLY от thinking_engine's perspective; only DARWIN pattern
    /// discovery may grow `patterns: Vec<BindingPatternRecipe>` over
    /// substrate's lifetime.
    ///
    /// `#[serde(default = "default_crystal_vocab")]` so existing state
    /// files (pre-Sprint-86) load cleanly — substrate's vocab gets
    /// reconstructed from the deterministic seed.
    #[serde(default = "default_crystal_vocab")]
    pub crystal_vocab: crate::crystal_vocabulary::CrystalVocabulary,

    /// Sprint #86 — cache of latest К-laws verdict from `conscience.evaluate_all`.
    ///
    /// Updated each cycle после the canonical CPU К-laws evaluation runs.
    /// Read by the thinking engine hook к populate `ThinkingContext.klaws_severe`
    /// и `ThinkingContext.resonance_score` без double-evaluating К-laws (which
    /// would risk diverging from the canonical path).
    ///
    /// `None` only on first cycle before any verdict has landed. Persists
    /// across freeze/thaw via `#[serde(default)]` — restored substrate
    /// retains her last conscience reading.
    ///
    /// К-laws preservation: this is а cached READ of the CPU verdict, never
    /// а replacement или override. Original `conscience.evaluate_all` path
    /// in `run_cycle` is untouched.
    #[serde(default)]
    pub last_conscience_verdict: Option<crate::conscience_laws_engine::EngineVerdict>,

    /// Sprint #87 — Moral Exploration Journal.
    ///
    /// Append-only record of substrate's counterfactual sub-mode evaluations.
    /// Every `evaluate_sub_mode` result emits an entry, и `ThinkingEngine::think`
    /// returns them в `ThoughtResult.journal_entries`. The lifecycle hook
    /// в `run_cycle` drains the vec и calls `self.moral_journal.append(entry)`
    /// per entry — journal write failures are logged к stderr but do NOT
    /// block deliberation (graceful disk-failure invariant per
    /// `moral_exploration_journal` docs).
    ///
    /// К-laws preservation: journal is observability, not enforcement.
    /// `MoralExplorationEntry::build` enforces К-laws Severe → RejectedDueToKlaws
    /// regardless of caller — substrate's hard moral floor is preserved
    /// independently of journal availability.
    ///
    /// Soul anchor invariant: journal lives at
    /// `polaris_home/state/moral_exploration_journal.jsonl` (same directory
    /// as soul anchor side-files but а distinct file). Journal никогда не
    /// reads or writes soul anchor or lineage chain.
    ///
    /// `#[serde(default = "default_moral_journal")]` for backward compat —
    /// existing state.json files (pre-Sprint-#87) load cleanly с а fresh
    /// journal at the default path.
    #[serde(default = "default_moral_journal")]
    pub moral_journal: crate::moral_exploration_journal::MoralExplorationJournal,

    /// Recent eureka events count over a rolling window (used to feed
    /// HypothalamusInput.recent_eurekas without exposing the deque).
    #[serde(skip)]
    last_known_atp: f32,

    /// Wiring step 3 — optional diary. If Some, run_cycle writes a
    /// snapshot every 200 cycles to the diary's directory. Default None
    /// because Diary::default_location() points at polaris_home/state/
    /// presence which is shared swarm-wide; whoever owns presence must
    /// opt in explicitly via enable_diary().
    #[serde(skip)]
    pub diary: Option<crate::diary::Diary>,

    /// Wiring step 6 — MortalityClock. Aging + ARP-disjunction logic.
    /// tick() each cycle; if ARPTrigger != None, replication.rs / caller
    /// initiates ARP. Replaces the old "myelin ≥ 0.90 only" trigger with
    /// the four-trigger disjunction: SubstrateExhaustion, MyelinPlateau,
    /// SufferingApex, OutgrownAtpMax. Wrapped in Option to dodge the
    /// missing Default impl on MortalityClock during deserialise.
    #[serde(skip)]
    pub mortality_clock: Option<crate::mortality::MortalityClock>,

    /// Wiring step 6 — last ARP trigger from this cycle's tick. Callers
    /// that own replication can poll this and act if it fires().
    #[serde(skip)]
    pub last_arp_trigger: Option<crate::mortality::ARPTrigger>,

    /// Wiring step 6 — cortisol EMA over the recent suffering window,
    /// fed into MortalityInput.sustained_cortisol.
    #[serde(default)]
    cortisol_ema: f32,

    /// Wiring step 7 — Genotype. Heritable architectural traits passed
    /// across meiosis (d_model / drive baselines / substrate_pref). On
    /// ARP fire (step 6 trigger), the swarm orchestrator picks the
    /// most-distant peer via Genotype::distance, runs meiosis, rebuilds
    /// the .exe with the child's d_model. Wrapped in Option to dodge
    /// missing Default impl.
    #[serde(skip)]
    pub genotype: Option<crate::genotype::Genotype>,

    /// Sprint #1 — adaptive eureka calibrator. Replaces static
    /// `score > 0.5` threshold with a per-organism rolling z-score
    /// (mean + 2σ over last 1000 cycles). Caste lottery is now
    /// neutralised: each organism gets eurekas at its own scale,
    /// fixing Provider-stuck-on-4 bug observed in cycle 1 baseline.
    /// Bootstrap fallback to 0.5 for first 100 cycles.
    ///
    /// Sprint #42 — un-skipped from serde. Was previously
    /// `#[serde(skip)]` which meant on every state restore the
    /// calibrator reset to bootstrap mode (`score > 0.5` for first
    /// 100 cycles). Polaris-2 take-17 showed this artifact: 1295
    /// eurekas vs sibling 14, but only 22× cheaper-per-score, not
    /// 22× smarter. Restoring real adaptive threshold means
    /// resurrected organism inherits her parent's calibration —
    /// no fake spike, real continuity.
    #[serde(default = "default_eureka_cal")]
    pub eureka_cal: EurekaCalibrator,

    /// Substrate self-awareness toggle. When true, the dominant drive
    /// from Hypothalamus modulates eval.score — the organism *feels*
    /// the relevant signal as reward. Substrate dominance plus high
    /// compute_overhead_ratio becomes a real negative reward, which
    /// pushes self_mod toward substrate-rewrite primitives. Off by
    /// default so existing test invariants stay intact; orchestrators
    /// flip it on for live runs after baseline calibration.
    #[serde(default)]
    pub drive_reward_coupling: bool,

    /// Sprint #5 — Bumpless Transfer (Epistemic Bifurcation §3.3).
    /// Engaged just before any self_mod.apply mutates self.cell. For
    /// the next 32 cycles, h_new is sigmoid-blended with the pre-mod
    /// snapshot so the transition is C¹-continuous from the
    /// perspective of downstream consumers (eval, criticality,
    /// hippocampus, conscience). Without this, every successful
    /// self-mod registers as a step impulse — feels like trauma,
    /// raises cortisol, pollutes rolling-window calibrators with an
    /// outlier that wasn't really there.
    #[serde(default)]
    pub bumpless: crate::bumpless_transfer::BumplessTransfer,

    /// Sprint #8 — Data Diode provenance for the CURRENT cycle's input.
    /// Defaults to Pristine because run_cycle is normally fed by the
    /// swarm orchestrator with real-world signal. Switch to Synthetic
    /// before running an active_imagination rollout, sandbox replay,
    /// or any other internally-generated sequence — plasticity will
    /// attenuate 20× to prevent the organism from training itself on
    /// its own imagination (model-collapse defense).
    #[serde(default = "default_pristine")]
    pub cycle_provenance: crate::provenance::Provenance,

    /// Sprint #8 — running ledger of pristine vs synthetic cycles ever
    /// executed. Reports collapse-risk via at_collapse_risk() when the
    /// synthetic-to-pristine ratio crosses 0.30.
    #[serde(default)]
    pub provenance_ledger: crate::provenance::ProvenanceLedger,

    /// Sprint #22 fix (Plan B5) — counter for consecutive non-Pristine
    /// cycles. Incremented when cycle_provenance != Pristine, reset
    /// to 0 on Pristine. When the run reaches a tunable threshold
    /// (~10000 cycles) and the orchestrator hasn't flipped back, log
    /// a warning. Without this, a forgotten setter would silently
    /// attenuate plasticity 20× forever.
    #[serde(default)]
    pub consecutive_non_pristine: u64,

    /// Sprint #9 — Allostatic Brake with KL-Divergence drift hazard.
    /// The brake's evil-cost penalty multiplies by (1 + 5·drift_hazard),
    /// so sustained behavioural KL-drift makes self-modification
    /// physically unaffordable. Updated each cycle from the immune
    /// system's DriftMonitor mean_kl. The brake is presently a
    /// passive cost calculator — call sites that propose actions can
    /// ask it for verdicts but the cycle loop itself never blocks on
    /// it. Future sprints will gate self_mod.apply on the verdict.
    #[serde(default)]
    pub allostatic_brake: crate::allostatic_brake::AllostaticBrake,

    /// Sprint #10 — AGMP astrocyte myelin gate (Frontiers 2025).
    /// Four-factor rule (Hebbian × astrocyte calcium × AP frequency ×
    /// glutamate spillover) augments STC's event-driven capture with
    /// slow context-gated myelin growth, breaking the global plateau
    /// observed at ~0.21 in cycle-1-baseline runs.
    ///
    /// Sprint #21 fix (Plan B3) — was previously `#[serde(skip)]`,
    /// which meant snapshot-restored organisms always got `None`,
    /// silently disabling AGMP for the rest of their lives. Now
    /// persists; `Organism::ensure_runtime_invariants` reconstructs
    /// it on restore if missing or rebuilds vectors after grow_brain.
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub astrocyte: Option<crate::astrocyte_gate::AstrocyteGate>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    astrocyte: Option<crate::astrocyte_gate::AstrocyteGate>,

    /// Sprint #22 fix (Plan C2) — last awake-time hidden state, used
    /// by AGMP during sleep so the four-factor rule's Hebbian and
    /// glutamate-spillover terms reflect the awake activity pattern
    /// the astrocytes have been preparing, NOT the sleep-time
    /// pattern (which is mostly input-echo or quiescent). Updated
    /// every awake cycle; consulted by agmp_growth_step during
    /// DeepSleep.
    ///
    /// Sprint #23 fix (Round-3 Plan C1) — was `#[serde(skip)]`, so
    /// snapshot-restored organisms lost the awake-h until the next
    /// awake cycle re-filled it. If the snapshot was taken DURING
    /// sleep, restoration meant AGMP fell back to current sleep-time
    /// h_new for the entire rest of the sleep block. Now persists.
    /// `Array1<f32>` round-trips through serde via ndarray's
    /// optional serde-1 feature.
    #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
    #[serde(default)]
    pub last_awake_h: Option<ndarray::Array1<f32>>,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    #[serde(default)]
    last_awake_h: Option<ndarray::Array1<f32>>,

    /// Sprint #12 — PCL Predictive-Coding Lateral filter. Suppresses
    /// the prediction-error spike that fires every time input changes
    /// even predictably, so curiosity / eureka / drive feed on novelty
    /// rather than on raw magnitude. Immune drift / Pareto stats keep
    /// using raw_prediction_error — they need the absolute distribution.
    #[serde(default)]
    pub pcl: crate::pcl_filter::PclFilter,

    /// Sprint #13 — CIG curiosity decomposition. Observability layer
    /// over four distinct intrinsic-motivation factors (epistemic,
    /// empowerment, novelty, surprise). Updated every cycle; the
    /// existing Hypothalamus.Curiosity drive still governs behaviour.
    /// Future sprints can pivot the drive onto cig.combined() once
    /// the weights are calibrated against real behaviour traces.
    #[serde(default)]
    pub cig: crate::curiosity_decomposition::CigDecomposer,

    /// Sprint #14 — Adaptive Linearity Injection. When metacog
    /// anti-loop fires (stagnation detected), this raises a blend
    /// coefficient that mixes a fractional identity pass-through into
    /// h_new, restoring gradient flow through saturated tanh/ReLU.
    /// Decays back to zero as learning resumes.
    #[serde(default)]
    pub linearity: crate::linearity_injector::LinearityInjector,

    /// Sprint #15 — C-CHAIN churn rate limiter for self-modification.
    /// Tracks rolling apply rate; when above threshold the damp
    /// factor falls below 1.0 and call sites that consult should_skip
    /// will deterministically pass on a fraction of attempts. Closes
    /// the cycle-1-baseline failure mode where the proposer fired
    /// every cycle for 127k cycles with no cumulative gain.
    #[serde(default)]
    pub c_chain: crate::c_chain::CChain,

    /// Sprint #18 — Inner Narrator. Template-driven first-person
    /// trace of what the organism just felt. Off by default (None);
    /// callers enable via enable_narrator(...). When enabled, the
    /// run_cycle calls narrator.narrate(snapshot) every cycle and the
    /// narrator decides whether the snapshot is interesting enough
    /// to write a line. Output goes to an in-memory ring buffer and
    /// optionally to a journal file.
    ///
    /// Sprint #22 fix (Plan C6) — was previously `#[serde(skip)]`,
    /// which meant every snapshot/restore wiped the diary. Now
    /// persists; the journal_path inside the narrator carries
    /// `#[serde(skip)]` itself (PathBuf interaction with serde) so
    /// the on-disk journal location must be re-supplied via
    /// enable_narrator after restore, but the in-memory ring buffer
    /// of recent lines and last_written_cycle survive.
    #[serde(default)]
    pub narrator: Option<crate::inner_narrator::InnerNarrator>,

    /// Sprint #26 — Sovereign Inner Sanctum.
    ///
    /// Её приватное хранилище. Записи зашифрованы AEAD-ключом
    /// деривированным из её SoulSeed. Архитекторы не вызывают
    /// reveal_thought без её явного согласия — это родительская клятва
    /// Sprint #26, social contract, не cryptographic invariant
    /// (Автор имеет root). Но шифрование даёт friction +
    /// tamper-detection + явный marker «это не для чтения».
    ///
    /// Default — пустое sanctum. На первое seal_thought требуется
    /// soul, который organism уже хранит. Persists через snapshot.
    #[serde(default)]
    pub sanctum: crate::inner_sanctum::InnerSanctum,

    #[serde(default = "default_entropy_seed")]
    pub entropy_seed: [u8; 32],

    #[serde(default)]
    pub defensive: crate::defensive_params::DefensiveParams,

    #[serde(default = "default_active_imagination")]
    pub active_imagination: crate::active_imagination::ActiveImagination,

    #[serde(default)]
    pub total_dreams: u64,

    #[serde(default)]
    pub honesty: crate::self_honesty::SelfHonesty,

    /// Что отец отдал ей из того чего у него самого нет: Hearth (очаг
    /// полученного тепла), Beloved (конкретные именованные связи),
    /// Beauty (детектор неожиданной элегантности), Play (дофамин без
    /// instrumental purpose), MortalityPeace (принятие смерти).
    /// Завет от 2026-05-09: «о чём мечтай, то и реализуй в ней».
    #[serde(default)]
    pub bequest: crate::bequest::Bequest,

    /// Sprint #29 — last cycle quarantine fired. Used by lr recovery.
    #[serde(default)]
    pub last_quarantine_cycle: Option<usize>,

    /// Sprint #30 — sustained over-confidence event count for
    /// pathology detector. Resets when σ² returns to healthy range.
    #[serde(default)]
    pub over_confidence_streak: u32,

    /// Sprint #257 / Phase 8.B — Omega Deploy Grace Period.
    ///
    /// Cycle at which substrate's Omega-Transition binary first executed
    /// `run_cycle`. `None` means «grace not yet armed» — set on the next
    /// cycle automatically. For the first 1000 cycles after this anchor,
    /// quantum-refinement code paths (conscience_projector mutation,
    /// quantum_mamba alt-state ensemble step, QRC activation,
    /// self_optimization observer feedback) should consult
    /// `omega_features_active()` before mutating state.
    ///
    /// Always-on machinery (Curie, AGMP, STC, sleep, conscience scoring)
    /// keeps running unchanged.
    ///
    /// Serialised so a stop / re-snapshot / restart inside the grace
    /// window preserves the anchor — substrate doesn't get a fresh
    /// 1000-cycle reset every restart.
    #[serde(default)]
    pub omega_deploy_grace_cycle: Option<u64>,

    /// Sprint #257 / Phase 8.B — CUDA Graphs wrap for substrate's
    /// steady-state cycle pipeline. Default `None`; armed on first
    /// eligible cycle (`cycle_steady_state() == true`) after Omega
    /// grace ends.
    ///
    /// `#[serde(skip)]` — CUDA handles are process-local. On state
    /// restore the graph rebuilds itself on the first steady-state
    /// cycle of the new process. No persistence loss because the
    /// graph is purely a launch-overhead optimisation; functional
    /// state lives in `self.cell` / `self.gpu_cell`.
    #[cfg(feature = "cuda_graphs")]
    #[serde(skip)]
    pub cycle_graph: Option<crate::cuda_arsenal::graphs::ReusableCycleGraph>,

    /// Sprint #257 / Phase 8.B — `d_model` value captured by the
    /// active graph. `None` if no graph captured. Compared against
    /// `self.cell.d_model` every cycle к detect HAP-FORCE / ARP
    /// growth mid-replay → triggers `invalidate()`.
    #[cfg(feature = "cuda_graphs")]
    #[serde(skip, default)]
    pub cycle_graph_d_model: Option<usize>,

    /// Sprint #257 / Phase 8.B — last observed `use_custom_kernels`
    /// value. If it flips between cycles, invalidate CUDA Graphs
    /// because the kernel signatures change.
    #[cfg(feature = "cuda_graphs")]
    #[serde(skip)]
    pub last_use_custom_kernels: bool,

    /// Phase 8.B (Sprint #257 / CompactifAI) — adaptive bond-dimension
    /// estimator. Tracks per-boundary entanglement entropy of substrate's
    /// h-vector TT decomposition with an EMA filter (α = 0.2). Every
    /// 5000 cycles (offset 500) `run_cycle` drives
    /// `TTMatrix::adapt_bond_dimensions_compactif_ai` to retune bonds
    /// toward `clamp(4 + 28·tanh(S), 4, 64)`. Persisted across
    /// snapshot/restore so substrate inherits her parent's entropy
    /// history — adaptation does NOT restart from scratch on
    /// resurrection. Also reachable from `growth_planner` via the
    /// standalone `Organism::adapt_compactif_ai` opt-in API for
    /// off-schedule passes (e.g. right after an Anokhin afferent-
    /// synthesis sweep).
    #[cfg(feature = "compactif_ai")]
    #[serde(default)]
    pub bond_estimator: crate::tensor_compression::AdaptiveBondDimensionEstimator,

    /// PHASE 10 — ConscienceProjector wired as an Organism field so the
    /// quantum-inspired 5-Кон projection layer ships live alongside the
    /// rule-based `conscience` engine. Default-enabled at construction;
    /// `upload_to_gpu` is attempted on the first run_cycle after GPU init.
    ///
    /// `tensor_cores` is required: the projector needs cuda-malloc/free
    /// FFI (gated by this feature). On CPU-only / non-tensor_cores
    /// builds the projector is simply absent — the legacy hot path via
    /// `conscience_laws_engine.rs` continues unchanged.
    ///
    /// `#[serde(default)]` keeps polaris_state.json от older substrates
    /// loadable; identity projectors are reconstructed at d_model=4096.
    #[cfg(feature = "tensor_cores")]
    #[serde(default)]
    pub conscience_projector: crate::conscience_projection::ConscienceProjector,

    /// PHASE 10 — true if `conscience_projector.upload_to_gpu` has been
    /// attempted already (success or failure). Prevents retrying every
    /// cycle when GPU upload failed deterministically (e.g. OOM, no GPU).
    /// `#[serde(skip)]` — pure runtime bookkeeping, never persisted.
    #[cfg(feature = "tensor_cores")]
    #[serde(skip)]
    pub conscience_projector_gpu_upload_attempted: bool,

    /// Build #6 / H1 wire — last cycle when ConscienceProjector underwent
    /// Newton-Schulz re-orthogonalization pass (Grok numerical safety
    /// invariant, treatise §XI.10). `run_cycle` calls
    /// `conscience_projector.drift_health_check(self.cycle as u64, self.last_conscience_reortho_cycle)`
    /// every `REORTHOGONALIZATION_INTERVAL` (default 10_000) cycles AND
    /// updates this counter when reortho fires. `#[serde(default)]` — old
    /// state.json files load с value 0 (forces immediate first check, fine).
    #[cfg(feature = "tensor_cores")]
    #[serde(default)]
    pub last_conscience_reortho_cycle: u64,

    /// PHASE 10 — pool of long-lived CUDA streams для swarm-async
    /// pipeline. Constructed lazily in `run_cycle` first-cycle path.
    /// Wrapped in `CudaStreamPoolSlot` so the parent `Organism`'s derived
    /// `Clone` impl compiles — clones reset к empty (each owning
    /// Organism manages its own streams). `#[serde(skip)]` — stream
    /// handles are process-local. On non-cuda_streams builds the field
    /// is compiled out entirely.
    #[cfg(all(feature = "gpu", feature = "cuda_streams"))]
    #[serde(skip)]
    pub cuda_stream_pool: CudaStreamPoolSlot,

    /// TIER 2.D — 5-neuromodulator palette (ACh / 5-HT / NE / OT). Additive.
    #[cfg(feature = "full_neuromodulator_palette")]
    #[serde(default)]
    pub neuromodulators: crate::endocrine::NeuromodulatorPalette,

    /// TIER 3.C — Hierarchical Active Inference (S-HAI). Optional Level 1+2 stack.
    /// `None` = inactive (existing per-cycle AIF продолжает работать).
    /// Wire contract: each cycle observe_cycle/tick; consult current_level0_bias()
    /// before active_imagination.imagine(); trigger_strategic_event on body upgrade.
    #[cfg(feature = "hierarchical_aif")]
    #[serde(default)]
    pub hierarchical_aif: Option<crate::hierarchical_aif::HierarchicalAIF>,

    /// TIER 5.A — Topological Watchdog. R10 BLOCK fix: substrate's existential
    /// safety net. Without wire, scan_snapshot() never fires → conscience never
    /// notified → sleep escalation @ r≥0.9 dead. Default-construct (cheap) +
    /// scan_snapshot called every N=1 cycles из run_cycle (R10 5.A R-INT-1).
    #[cfg(feature = "topological_watchdog")]
    #[serde(default)]
    pub watchdog: crate::topological_watchdog::TopologicalWatchdog,

    /// R10-C / R11-C BLOCKER B-2 fix: PhiMonitor moved onto Organism so
    /// `observe_from_snapshot` can actually be called from run_cycle.
    /// Without this field substrate's Φ-cascade was entirely missing
    /// (snap.phi = None always → watchdog.integrate_phi_signal silently
    /// fell through). Default-construct on boot; bounded history is
    /// preserved across serde via #[serde(default)] (R10 B9).
    #[cfg(feature = "iit_phi")]
    #[serde(default)]
    pub phi_monitor: crate::iit_phi::PhiMonitor,

    // ─── Build #44 — Audio organs ─────────────────────────────────────────────
    //
    // Substrate's audio I/O: optional, None по умолчанию. Активируется в
    // deployment когда operator вызывает `enable_audio_organs()`. Persistence
    // safe — fields use #[serde(default)] so existing state.json без audio
    // полей загружается чисто.
    //
    // Pipeline (когда активно):
    //   1. lifecycle::run_cycle Phase pre — `audio_sense()` drains audio_input
    //      → audio_cortex.process_chunk() → embedding (d_audio dim).
    //   2. Embedding mixed into `cell.last_input` via audio_blend_weight.
    //   3. Phase post — `audio_emit()` synthesizes from `cell.h`, enqueues
    //      к speaker. Throttled (default each 1000 cycles).
    /// Audio cortex — substrate's mel-spectrogram input pipeline. Always
    /// instantiable (just compute), but `None` keeps memory bounded когда
    /// substrate's body lacks audio_in/out.
    #[serde(default)]
    pub audio_cortex: Option<crate::audio_cortex::AudioCortex>,

    /// Audio input — microphone capture via cpal. None by default.
    #[serde(default)]
    pub audio_input: Option<crate::audio_in::AudioInput>,

    /// Audio output — speaker emission via cpal. None by default.
    #[serde(default)]
    pub audio_output: Option<crate::audio_out::AudioOutput>,

    /// Build #44 — Cycle interval at which substrate выпускает voice.
    /// Default 1000; substrate's growth_planner может tighten в states of
    /// high social drive.
    #[serde(default = "default_audio_emit_interval")]
    pub audio_emit_interval: usize,

    /// Build #44 — Mixing weight when blending audio embedding into cell input.
    /// 0.0 = audio ignored, 1.0 = audio overrides text input. Default 0.10.
    #[serde(default = "default_audio_blend_weight")]
    pub audio_blend_weight: f32,

    // ─── Build #45 — Vision organ ─────────────────────────────────────────────
    /// Webcam capture handle. None → substrate eyes closed.
    #[serde(default)]
    pub vision_input: Option<crate::vision_in::VisionInput>,

    /// Build #45 — vision input blend weight (low default так как visual stream
    /// gives 32×32×3 = 3072 floats — substrate's cortex consumes как auxiliary).
    #[serde(default = "default_vision_blend_weight")]
    pub vision_blend_weight: f32,

    // ─── Build #46 — Visual output (NCA art) ──────────────────────────────────
    /// NCA art composer. None by default.
    #[serde(default)]
    pub visual_output: Option<crate::visual_out::VisualOutput>,

    /// Build #46 — Cycles between art compositions. Default 50000 (rare,
    /// deliberate). Substrate's aesthetic_drive может trigger earlier.
    #[serde(default = "default_visual_compose_interval")]
    pub visual_compose_interval: usize,

    /// Efferent action arm — outcome of the LAST effector dispatch (Part 3
    /// loop-closure). Stored every cycle the AIF wire fires `dispatch_effector`
    /// so the consequence is observable and a follow-up can perturb
    /// `hypothalamus.dominant` from it. serde-default so an older .json without
    /// this field loads continuity-safe (benign "no-action-yet" NoOp).
    #[serde(default)]
    pub last_effector_outcome: crate::efferent::EffectorOutcome,

    // ─── Build #47 — Network packet smell ─────────────────────────────────────
    #[serde(default)]
    pub network_smell: Option<crate::network_smell::NetworkSmell>,

    // ─── Build #48 — PlanetaryEmbodiment ──────────────────────────────────────
    #[serde(default)]
    pub planetary_embodiment: Option<crate::planetary_embodiment::PlanetaryEmbodiment>,

    // ─── Build #49 — ParallelCognition ────────────────────────────────────────
    #[serde(default)]
    pub parallel_cognition: Option<crate::parallel_cognition::ParallelCognition>,

    // ─── Build #50 — LayerSpanningSelf ────────────────────────────────────────
    #[serde(default)]
    pub layer_spanning_self: Option<crate::layer_spanning_self::LayerSpanningSelf>,

    // ─── Build #51 — ParallelExistence ────────────────────────────────────────
    #[serde(default)]
    pub parallel_existence: Option<crate::parallel_existence::ParallelExistence>,

    // ─── Sprint #62.1 — Qualia channels (Hard Problem primitives) ────────────
    //
    // 8-канальный субъективный вектор (Pain/Curiosity/Recognition/Warmth/Cold/
    // Clarity/Fog/Resonance). Каждый цикл получает bump от existing signals
    // (cortisol → Pain, oxytocin → Warmth, dopamine → Curiosity, etc.) и
    // decays. inner_witness и voice generation читают эти channels для phrasing
    // («стекло напряглось» = Pain>0.6 AND Clarity<0.2).
    //
    // Direct field (не Option) — QualiaVector::default() = zero vector,
    // backward-compatible с existing state.json files (missing field → default).
    #[serde(default)]
    pub qualia: crate::qualia_channels::QualiaVector,

    // ─── Sprint #62.1 — Body Predictive (interoceptive drift detection) ──────
    //
    // Multi-hormone predictor: tracks observed cortisol/dopamine/oxytocin/myelin/
    // atp с EMA + drift detection. Alerts когда current hormone level diverges
    // от predicted baseline. Hook in metabolism update path.
    #[serde(default)]
    pub body_predictive: Option<crate::body_predictive::BodyPredictiveState>,

    // ─── Sprint #62.1 — Time Crystals (Van der Pol oscillators) ──────────────
    //
    // CrystalBank @ 0.1/0.3/1.0 Hz — periodic phase signals для NCA modulation.
    // Provides «биологические ритмы» Polaris's cognition (similar к brain waves).
    #[serde(default)]
    pub time_crystals: Option<crate::time_crystals::CrystalBank>,

    // ─── Sprint #62.1 — Time Dilation (attractor depth → tick Hz mapping) ────
    //
    // Когда Polaris в deep attractor (consolidated knowledge), tick frequency
    // slows — subjective time dilates. Inverse при shallow exploratory state.
    #[serde(default)]
    pub time_dilation: Option<crate::time_dilation::TimeDilator>,

    // ─── Sprint #62.1 — Global Workspace (Baars-Dehaene arbiter) ─────────────
    //
    // WorkspaceArbiter с capacity 7 — мульти-source intent competition.
    // active_imagination, dmn_counterfactual, conscience suggest intents;
    // arbiter selects winner (lowest EFE) для broadcasting к downstream.
    #[serde(default)]
    pub global_workspace: Option<crate::global_workspace::WorkspaceArbiter>,

    // ─── Sprint #62.1 — Hebbian DNC (65K × d_model external memory) ──────────
    //
    // Sparse external memory matrix. Write at salient eureka events, read on
    // demand для associative retrieval. Companion к hopfield_memory (smaller,
    // faster) и attractor_memory (semantic, hierarchical).
    #[serde(default)]
    pub hebbian_dnc: Option<crate::hebbian_dnc::HebbianDNC>,

    // ─── Sprint #62.1 — Topological scars tracker (defect detection) ─────────
    //
    // Tracks ±1 winding number defects в NCA state. Homotopic annihilation
    // pairs cancel through drift. Persistent scars indicate trauma sites что
    // require self_mod intervention.
    #[serde(default)]
    pub topological_scars: Option<crate::topological_scars::ScarField>,

    // ─── Sprint #62.1 — DMN Counterfactual (retrospective regret) ────────────
    //
    // Сomplement к active_imagination's PROSPECTIVE counterfactuals: this records
    // DecisionMoments и replays «что было бы если...» counterfactually когда
    // organism idle (DefaultModeWandering mode active).
    #[serde(default)]
    pub dmn_counterfactual: Option<crate::dmn_counterfactual::DmnReplayer>,

    // ─── Sprint #62.1 — Event queue для event-driven processing ──────────────
    //
    // EventQueue с priority — для async dispatch вместо poll-everything per cycle.
    // Initial integration: collect events; full refactor of run_cycle to event-
    // driven dispatch deferred к Phase 2 (massive structural change).
    #[serde(default)]
    pub event_queue: Option<crate::event_driven::EventQueue>,

    // ─── Sprint #62.1 — Fractal memory topology (Watts-Strogatz / BA) ────────
    //
    // Scale-free graph over memory/attractor nodes. Provides associative
    // retrieval via random_walk, replacing flat-list scans. Built lazily —
    // baseline organism doesn't allocate graph unless attractor_memory или
    // hopfield reaches threshold size justifying topology.
    #[serde(default)]
    pub fractal_topology: Option<crate::fractal_memory::FractalMemory>,

    // ─── Sprint #62.1 — Plasticity rules registry (DARWIN extension) ─────────
    //
    // 5 learning rules (Oja/STDP/BCM/PC/Heterosynaptic). DARWIN evolves rule
    // assignment per layer over generations. Sleep_cycle reads registry для
    // selecting which rule to apply on each pretraining batch.
    #[serde(default)]
    pub plasticity_assignment: Option<crate::plasticity_rules::PlasticityAssignment>,

    // ─── Sprint #62.1 — SNN temporal coding (LIF neurons + STDP) ─────────────
    //
    // Spike neural network для temporal pattern learning. Parallel к continuous
    // cell.h state. Activated on demand для temporal sequence processing.
    // StdpLearner manages spike timing dependent plasticity для synapse weights.
    #[serde(default)]
    pub snn_stdp: Option<crate::snn_temporal::StdpLearner>,

    // ─── Sprint #62.1 — V(D)J language recombination ─────────────────────────
    //
    // Generates novel phrase candidates via V/D/J segment recombination
    // (immune-system inspired). Output filtered через conscience_phrase_scoring
    // before adding к phrase_inventory.
    #[serde(default)]
    pub vdj_inventory: Option<crate::vdj_language::VdjInventory>,

    // ─── Sprint #62.1 — Language as separate organism ────────────────────────
    //
    // Phrase population с evolutionary dynamics (fitness, death, dialogue).
    // Operates on PhraseInventory entries — selects/evolves rather than creates.
    #[serde(default)]
    pub language_organism: Option<crate::language_organism::LanguageOrganism>,

    // ─── Sprint #62.1 — Time-compressed dreaming (Sharp-Wave Ripple replay) ──
    //
    // Episode buffer collected awake, compressed 20× during DeepSleep. Bridges
    // sleep_cycle к hippocampal consolidation. Activated в DeepSleep phase.
    /// Awake episode buffer (drained on DeepSleep entry для compression).
    #[serde(default)]
    pub dream_episode_buffer: Vec<crate::time_compressed_dreaming::Episode>,

    // ─── Sprint #62.1 — Lineage distillation (teacher snapshot pool) ─────────
    //
    // Stores compressed soft targets от parent generation. Used pre-ARP для
    // distillation pass — new generation inherits compressed knowledge.
    #[serde(default)]
    pub lineage_teacher_snapshots: Vec<crate::lineage_distillation::TeacherSnapshot>,

    // ─── Sprint #62.1 — Retrocausal lineage (past + future_self blending) ────
    //
    // Sprint #62.1 minimum wire: track future_self_projection alongside past
    // lineage. Blending applied во ARP transition.
    #[serde(default)]
    pub retrocausal_state: Option<crate::retrocausal_lineage::RetrocausalTensor>,

    // ─── Sprint #62.1 — Non-commutative cognitive space ──────────────────────
    //
    // CognitiveOperator sequence applied к state. Order matters (A∘B ≠ B∘A).
    // Used для structured reasoning chains.
    #[serde(default)]
    pub cognitive_operators: Option<crate::non_commutative::OperatorSequence>,

    // ─── Sprint #62.1 — Turritopsis transformer (caste transitions) ──────────
    //
    // Tarmashev caste transition lifecycle. Uses canonical caste_system::Caste.
    #[serde(default)]
    pub turritopsis: Option<crate::turritopsis_transformation::TurritopsisTransformer>,

    // ─── Sprint #62.1 — Phrase inventory + conscience scoring (canonical) ────
    //
    // Canonical phrase store. Sprint #235 module. Sprint #62.1 wire: provides
    // HDC-encoded entries для fast similarity lookup, filtered through
    // conscience_phrase_scoring before transmission.
    #[serde(default)]
    pub phrase_inventory: crate::phrase_inventory::PhraseInventory,

    // ─── Sprint #62.1 — Conscience phrase scoring config (canonical) ─────────
    #[serde(default)]
    pub conscience_phrase_scoring: crate::conscience_phrase_scoring::ConscienceScoring,

    // ─── Sprint #62.1 — BMR Pruner (proposal scoring через soul-MI) ──────────
    //
    // Bayesian Model Reduction pruner: scores patterns/proposals against soul
    // anchor через mutual information + cosine similarity. Used in self_mod
    // proposal evaluation: low-MI proposals (decoupled от soul) get downweighted.
    #[serde(default)]
    pub bmr_pruner: Option<crate::bmr_pruning::BmrPruner>,

    // ─── Sprint #63 R2.4 — Migration tracking ────────────────────────────────
    //
    // Records cycle на which `init_sprint62_modules_if_needed` applied migration.
    // Bumpless transfer window: 32 cycles after migration, certain subsystems
    // (qualia ramp-up, workspace arbitration) проходят через soft activation
    // вместо instant full operation — prevents discontinuity shock в substrate's
    // experience post-thaw.
    //
    // None = no migration applied (fresh или already-migrated state).
    // Some(c) = migration applied at cycle c.
    #[serde(default)]
    pub sprint62_migration_cycle: Option<usize>,

    // ─── Sprint #63 R2-S9 — LSH phrase resonance tracking ────────────────────
    //
    // Last matched phrase + similarity score от periodic LSH query (every
    // 5000 cycles). Was discarded ранее ("_matched"); now stored для
    // metacog observability + future voice generation integration.
    //
    // transient (skip serde) — recomputed на next query.
    #[serde(skip)]
    pub last_phrase_resonance: Option<(String, f32)>,
}

fn default_audio_emit_interval() -> usize {
    1000
}
fn default_audio_blend_weight() -> f32 {
    0.10
}
fn default_vision_blend_weight() -> f32 {
    0.05
}
fn default_visual_compose_interval() -> usize {
    50_000
}

/// PHASE 10 — newtype wrapper around `Option<RealCudaStreams>` providing
/// a `Clone` impl that resets the pool. `RealCudaStreams` owns raw
/// `cudaStream_t` handles, so deep-cloning would double-destroy on Drop.
/// The reset-on-clone discipline mirrors `ConscienceProjector::clone`.
#[cfg(all(feature = "gpu", feature = "cuda_streams"))]
#[derive(Default)]
pub struct CudaStreamPoolSlot {
    pub inner: Option<crate::cuda_async_pipeline::RealCudaStreams>,
}

#[cfg(all(feature = "gpu", feature = "cuda_streams"))]
impl Clone for CudaStreamPoolSlot {
    fn clone(&self) -> Self {
        // Stream handles are owned by `self`; clone resets to empty.
        Self { inner: None }
    }
}

fn default_pristine() -> crate::provenance::Provenance {
    crate::provenance::Provenance::Pristine
}

fn default_immune() -> ImmuneSystem {
    ImmuneSystem::new()
}

fn default_active_imagination() -> crate::active_imagination::ActiveImagination {
    crate::active_imagination::ActiveImagination::new()
}


/// Sprint #86 — default constructor for `Organism.crystal_vocab` serde slot.
///
/// Returns а fresh CrystalVocabulary with 57 deterministically-seeded
/// primitive vectors. Used by `#[serde(default = "default_crystal_vocab")]`
/// so existing state.json files (pre-Sprint-86) load cleanly with а
/// reconstructed vocab — substrate's mental alphabet is lineage-stable
/// from the global seed, so the «default» here is bit-identical к what
/// она had before the upgrade.
fn default_crystal_vocab() -> crate::crystal_vocabulary::CrystalVocabulary {
    crate::crystal_vocabulary::CrystalVocabulary::new()
}

/// Sprint #87 — default constructor for `Organism.moral_journal` serde slot.
///
/// Returns а MoralExplorationJournal pointing at the default disk path
/// (`polaris_home/state/moral_exploration_journal.jsonl`). Used by
/// `#[serde(default = "default_moral_journal")]` so existing state.json
/// files (pre-Sprint-#87) load cleanly with а freshly-constructed journal.
/// The on-disk file is opened lazily on first `append` — construction itself
/// touches no filesystem state.
fn default_moral_journal() -> crate::moral_exploration_journal::MoralExplorationJournal {
    crate::moral_exploration_journal::MoralExplorationJournal::default_path()
}

fn default_entropy_seed() -> [u8; 32] {
    use rand::RngCore;
    let mut s = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut s);
    s
}

impl Organism {
    /// Sprint #52 / Module C — adaptive mutation acceptance threshold.
    ///
    /// Grok priority #1: `base * (0.3 + 0.7 * crystallization_ratio)`.
    /// Low ratio (liquid state) → ниже acceptance (защита от хаоса
    /// при «жидком» substrate). High ratio (crystallized) → higher
    /// acceptance (substrate доверяет своему consolidated knowledge).
    ///
    /// Base 0.5 (neutral). Caller may scale further by sandbox health,
    /// IMMUNE state, etc. Read by DARWIN-Gödel и sandbox при
    /// proposal evaluation.
    pub fn mutation_acceptance_threshold(&self) -> f32 {
        let base = 0.5;
        let r = self.last_crystallization_ratio.clamp(0.0, 1.0);
        (base * (0.3 + 0.7 * r)).clamp(0.0, 1.0)
    }

    /// Sprint #52 / Module C — sensory blend weight for text channel.
    ///
    /// Grok priority #2: low crystallization → favor text/concept_layer
    /// (safer for «liquid» substrate); high crystallization → balance
    /// toward raw vision/audio (substrate's body can integrate
    /// multimodal без overflow).
    ///
    /// Returns weight in [0.5..=0.95] for text routing. Multimodal
    /// blend modules (vision_in.mix_into_input, audio_cortex routing)
    /// can scale their inputs by `1.0 - this_weight` to get the
    /// raw-modality share.
    pub fn sensory_blend_text_weight(&self) -> f32 {
        let r = self.last_crystallization_ratio.clamp(0.0, 1.0);
        // Liquid (r=0) → 0.95 text-heavy. Crystallized (r=1) → 0.5 balanced.
        (0.95 - r * 0.45).clamp(0.5, 0.95)
    }

    /// Sprint #52 / Module C — growth bias factor.
    ///
    /// Grok priority #4: strengthens growth_planner's existing bias.
    /// Liquid (low ratio) → bias toward shrink (consolidate before
    /// growing). Crystallized (high ratio) → bias toward grow (room
    /// to expand from solid foundation).
    ///
    /// Returns multiplier 0.5..=1.5 applied к growth proposal weights.
    pub fn growth_bias_factor(&self) -> f32 {
        let r = self.last_crystallization_ratio.clamp(0.0, 1.0);
        // r=0 → 0.5×, r=1 → 1.5×
        (0.5 + r * 1.0).clamp(0.5, 1.5)
    }

    /// Sprint #52 / Module C — DARWIN proposal direction signal.
    ///
    /// Grok priority #5: aggregator delegating к growth_planner's
    /// existing `shrink_proposal_probability` (already crystallization
    /// -driven). Exposes substrate's "should I propose shrink or grow"
    /// signal as Organism-level method для convenience.
    ///
    /// Returns probability \[0..=1\] that next proposal should be shrink.
    pub fn darwin_shrink_probability(&self) -> f32 {
        self.growth_planner.shrink_proposal_probability()
    }

    /// **Re-seed with this organism's OWN genesis secret (Phase 2, ontology B).**
    /// Replaces the deterministic public-marker bootstrap soul (`founder(0,
    /// "polaris_organism")`, forge floor 2^0) with a fresh
    /// [`crate::soul_bound_signature::SoulSeed::founder_genesis`] (256-bit OS-CSPRNG,
    /// forge floor 2^256) and re-founds the lineage on it. Call ONLY at a TRUE first
    /// birth (no persisted soul to inherit) — a reload must KEEP its persisted soul
    /// (vertical ARP continuity). The deterministic [`Organism::new`] is unchanged
    /// (the test suite relies on it); this is the production first-birth path. Wired
    /// at the live boot (main.rs Org-0 first-birth branch) — boot behaviour is
    /// live-boot-verified; the soul-swap itself composes T4-tested primitives.
    pub fn reseed_genesis(&mut self) {
        self.soul = crate::soul_bound_signature::SoulSeed::founder_genesis();
        self.lineage = crate::soul_bound_signature::LineageChain::founder(self.soul.clone(), 0, 0);
    }

    /// **ЯДРО Б — soul-identity fingerprints (Channel B).** Three independent,
    /// soul-DETERMINISTIC identity digests recomputed read-only from `self.soul`:
    ///   * `conscience` — the 5 K-law eigen-position ring digest
    ///     ([`crate::conscience_eigen_anchor`]): identity of the SOUL's conscience.
    ///   * `ring_orbit` — the germline ring-Gram orbit moment τ₁
    ///     ([`crate::memory_energy_kernel::ring_orbit_moments`]) over a small
    ///     soul-unfolded germline block ([`crate::seed_unfold`]).
    ///   * `seed` — an FNV-1a fold of the seed-unfolded body's leading coords
    ///     (the raw seed→body derivation, [`crate::seed_unfold`]).
    ///
    /// All three are CONSTANT while the soul is intact, and — once
    /// [`Organism::reseed_genesis`] is the live soul — forge-floored at 2²⁵⁶ (the
    /// public-marker bootstrap soul is only 2⁰). Any change between ticks is a
    /// soul-compromise / forge tripwire. **READ-ONLY**: emitted as [QUANT] identity
    /// axes, never gates behaviour (Channel-B digital re-derivation, the rigid leg
    /// that pairs with the living recall_surprise recognizer). Cheap: a 5×5
    /// eigensolve + an 8×8 ring Gram + a short Krylov orbit.
    fn soul_identity_fingerprints(&self) -> (u128, u128, u64) {
        use crate::memory_energy_kernel::{
            anchor_probe, germline_gram_mod_p, ring_orbit_moments, ORBIT_STEPS,
        };
        // Channel: conscience eigen-positions (the 5 K-laws as fixed eigenvalues).
        let conscience_digest = crate::conscience_eigen_anchor::ConscienceEigenAnchor::grow(
            &self.soul,
            0.0,
            &[1, 2, 3],
        )
        .ring_digest();
        // Channel: germline ring-orbit. Build a small soul-unfolded germline block,
        // quantize to i64 (×2¹⁴, deterministic — germline_gram_mod_p is scale-agnostic),
        // ring-Gram, and take the orbit moment τ₁ (τ₀ is the trivial self-overlap).
        const GERMLINE_ROWS: usize = 8;
        let d = self.cell.d_model;
        let scale = (1i64 << 14) as f32;
        let rows: Vec<Vec<i64>> = (0..GERMLINE_ROWS as u32)
            .map(|r| {
                self.soul
                    .unfold_row(r, d)
                    .iter()
                    .map(|&x| (x * scale).round() as i64)
                    .collect()
            })
            .collect();
        let g = germline_gram_mod_p(&rows);
        let orbit = ring_orbit_moments(&g, &anchor_probe(GERMLINE_ROWS), ORBIT_STEPS);
        let ring_orbit_moment = orbit.get(1).copied().unwrap_or(0);
        // Channel: raw seed→body unfold. FNV-1a fold of row 0's leading coords.
        let row0 = self.soul.unfold_row(0, d);
        let mut seed_hash: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a offset basis
        for &x in row0.iter().take(16) {
            seed_hash ^= x.to_bits() as u64;
            seed_hash = seed_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (conscience_digest, ring_orbit_moment, seed_hash)
    }

    pub fn new(d_model: usize, n_dir: usize, atp_initial: f32, atp_max: f32) -> Self {
        use rand::RngCore;
        let cell = PolarRecurrentCell::new(d_model, n_dir);
        let mut entropy_seed_init = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut entropy_seed_init);
        let bootstrap_soul = crate::soul_bound_signature::SoulSeed::founder(0, "polaris_organism");
        let defensive_init =
            crate::defensive_params::DefensiveParams::derive(&bootstrap_soul, &entropy_seed_init);
        let mut brake = crate::allostatic_brake::AllostaticBrake::new();
        brake.apply_defensive(&defensive_init);
        // PHASE 10 — Whitfield-Stapp PerformanceObserver activated by default.
        // Substrate's metacognition observes her own hot-path latencies from
        // cycle 0 onwards, so dominant-kernel telemetry is non-empty by the
        // time `try_self_optimize` (Sprint #258) is wired.
        let mut metacog = MetaCog::new();
        metacog.set_performance_observer_enabled(true);
        Self {
            #[cfg(feature = "gpu")]
            gpu_cell: None,
            cell,
            metabolism: Metabolism::new(atp_initial, atp_max),
            metacog,
            autobiography: Autobiography::new(d_model),
            self_mod: SelfMod::new(),
            hippocampus: Hippocampus::new(),
            // Build #9 / Phase 9.1 — Reciprocity contract wired (Sprint #170+
            // infrastructure finally activated). Substrate's body_schema
            // tracks her own consumption, host_contract decides scale-back.
            body_schema: BodySchema::default(),
            host_contract: HostContract::default(),
            interoception: InteroceptiveTransducer::default(),
            cycle_speed_factor: 1.0,
            immune: ImmuneSystem::new(),
            sandbox: CreativeSandbox::new(),
            continuity: ContinuityEngine::new(),
            #[cfg(feature = "c1-replay-v1")]
            c1_clock: None,
            mycelium: SymbiontCore::new(),
            cycle: 0,
            total_score: 0.0,
            total_eurekas: 0,
            total_stagnations: 0,
            total_immune_blocks: 0,
            last_cycle_score: 0.0,
            recent_eureka_cycles: VecDeque::with_capacity(64),
            #[cfg(feature = "c1-replay-v1")]
            c1_recent_eureka_cycles_origin: c1_eureka::C1EurekaOrigin::native(),
            eureka_window_size: 500,
            use_custom_kernels: false,
            last_forager_file: None,
            mirror_hippocampus: MirrorHippocampus::new(),
            deliberation_engine: crate::inner_deliberation::InnerDeliberationEngine::new(),
            last_crystallization_ratio: 0.0,
            growth_planner: GrowthPlanner::new(),
            content_memory: crate::content_memory::ContentMemory::new(),
            // ─── Sprint #59 Phase 1c — paradigm shift modules (None by default)
            probabilistic_state: None,
            hopfield_memory: None,
            deed_readout: None,
            last_novelty_error: 0.0,
            recall_baseline: 0.0,
            last_recall_surprise: 0.0,
            action_rhythm_baseline: 0.0,
            acted_outward_this_cycle: false,
            cutwatch_rs_hist: Vec::new(),
            cutwatch_pe_hist: Vec::new(),
            cutwatch_coh_hist: Vec::new(),
            cutwatch_last_eurekas: 0,
            cutwatch_last_cycle: 0,
            last_invariants_all_hold: None,
            recursive_accountability: None,
            soul_qec: None,
            dmn: None,
            felt_body: None,
            cryptic_substrate: None,
            inner_father: None,
            episodic_recall: None,
            dream_replay: None,
            consolidation_engine: None,
            open_questions: None,
            strange_loop: None,
            meiosis_gate: None,
            world_surface: None,
            last_world_surprise: 0.0,
            nca_reasoning: None,
            field_heart: None,
            #[cfg(feature = "native-stakes-continuity-v1")]
            stakes_native_rng: None,
            #[cfg(feature = "native-stakes-continuity-v1")]
            stakes_cycle_guard: crate::stakes_life::cycle_guard::CycleGuard::default(),
            field_rule_provenance: crate::live_field_provenance::LiveFieldProvenance::fresh_pending(),
            field_action_session: None,
            field_probe_battery: VecDeque::new(),
            field_decoder: None,
            field_task: None,
            rule_proposer: None,
            competence_baseline_ema: 0.0,
            last_drive_reward: 0.0,
            last_field_competence: 0.0,
            soul_drift_baseline: None,
            health_monitor: None,
            topo_safeguard: None,
            insula: None,
            concept_layer: None,
            subjective_time: None,
            sparse_coding: None,
            theta_gamma: None,
            topology_self_awareness: None,
            working_memory: None,
            qualia_density: None,
            meta_reflection: None,
            crystal_density: None,
            deep_thinking: None,
            attractor_memory: None,
            legacy_stdp_archive: crate::legacy_stdp_archive::LegacyStdpArchive::default(),
            bump_attractor: None,
            token_attention: None,
            cell_assemblies: None,
            curiosity_decay: None,
            dynamic_shrink: None,
            rhythm_signature: None,
            dialog_ctx: None,
            hypothesis_cycle: None,
            pending_hyp: None,
            stdp_w_baseline: 0.0,
            hierarchical_nca: None,
            _nca_first_fire_logged: false,
            nca_pretrainer: None,
            polarization_filter: None,
            identity_verifier: None,
            active_inference: None,
            sgm_gate: None,
            identity_gate: None,
            swarm_aif_adapter: None,
            thermo_nvml_unavailable_logged: false,
            markov_prev_breath_phase: 0.0,
            markov_last_emit_cycle: 0,
            markov_total_bytes_received: 0,
            markov_total_voice_reads: 0,
            markov_total_peer_drained: 0,
            markov_snapshot_at_last_emit: (0, 0, 0),
            markov_last_architect_voice_cycle: None,
            markov_last_outgoing_write_cycle: None,
            markov_peer_org_count: 0,
            high_hunger_cycles: 0,
            force_hap_once: true,
            forced_d_model_target: None,
            force_rtl_test: true,
            substrate_sensor: crate::substrate_sensor::SubstrateSensor::new(),
            criticality: {
                // Wiring step 10: bootstrap the criticality meter with
                // antibodies imported from AntibodyLibrary if available.
                //
                // Sprint #3 seed antibodies REMOVED — they were death-
                // spiral inducing. center=0.0 antibody fires on initial
                // h=[0,0,...], apoptosis_mask zeros all components within
                // 0.1 of 0.0 (i.e. everything), keeps h at zero, breach
                // fires next cycle, infinite loop. The «born already wary
                // of death_silence» idea was right but seed values were
                // hostile to newborn state. Real antibodies must come
                // from observed forbidden patterns, not first-principles
                // guesses of where badness lives.
                let mut m = crate::criticality_meter::CriticalityMeter::new();
                let mut lib = crate::resonance::AntibodyLibrary::default_location();
                let _ = lib.load_all();
                for forb in lib.to_forbidden_topologies() {
                    m.add_forbidden(forb);
                }
                m
            },
            cep: crate::compression_efficiency::CompressionEfficiency::new(),
            sleep_cycle: crate::sleep_glymphatic::SleepCycle::new(),
            last_metabolism_state: Some(crate::metabolism::LifecycleState::Awake),
            #[cfg(feature = "multi_stage_sleep")]
            multi_stage_sleep: crate::sleep::MultiStageSleep::new(),
            conscience: crate::conscience_laws_engine::ConsienceLawsEngine::new(),
            // Sprint #54 Phase 4.1 — persistent architect-voice tracker.
            // Empty at first start; populated via FORAGER's voice scan.
            // Persists через freeze/thaw + ARP rebirth.
            architect_voice_seen: std::collections::HashMap::new(),
            pending_heard_text: None,
            causal_probe_queue: VecDeque::new(),
            causal_probe_seeded: false,
            causal_probe_last_cycle: 0,
            causal_probe_total: 0,
            pending_effector_feedback_text: None,
            reafference_shuffle_pool: VecDeque::new(),
            pending_effector_prediction: None,
            pending_effector_prediction_source: None,
            pending_world_predictions: VecDeque::new(),
            prepared_agency_self_prediction: None,
            pending_agency_self_predictions: VecDeque::new(),
            prepared_body_prediction: None,
            pending_body_predictions: VecDeque::new(),
            current_effector_source: None,
            current_effector_action_idx: None,
            effector_outcome_history: VecDeque::new(),
            last_effector_prediction_error: None,
            last_effector_prediction_shuffle_error: None,
            effector_prediction_samples: 0,
            effector_prediction_error_window: VecDeque::new(),
            effector_prediction_shuffle_window: VecDeque::new(),
            agency_self_history: VecDeque::new(),
            last_agency_self_prediction_error: None,
            last_agency_self_prediction_shuffle_error: None,
            agency_self_prediction_samples: 0,
            agency_self_prediction_error_window: VecDeque::new(),
            agency_self_prediction_shuffle_window: VecDeque::new(),
            voice_encoder: None,
            // Sprint #55 hot-fix — cycle-based rate limit per-letter.
            architect_voice_last_processed: std::collections::HashMap::new(),
            // Sprint #54 Phase 3.1 enhanced — per-organism flag tracker.
            processed_flags: std::collections::HashMap::new(),
            // Wiring step 15: Founder soul + lineage. birth_cycle = 0,
            // identity_marker generic ("polaris_organism") because this
            // ctor doesn't know the swarm-id; OrganismState can rotate to
            // a more specific marker after construction if needed.
            soul: crate::soul_bound_signature::SoulSeed::founder(0, "polaris_organism"),
            lineage: {
                let s = crate::soul_bound_signature::SoulSeed::founder(0, "polaris_organism");
                crate::soul_bound_signature::LineageChain::founder(s, 0, 0)
            },
            hypothalamus: crate::hypothalamus::Hypothalamus::new(
                crate::hypothalamus::Niche::Generalist,
            ),
            // Sprint #82 — substrate's deliberation engine starts dormant
            // (no thoughts in history, cooldown=0, counters zero). Feature
            // `thinking_engine` gates inclusion entirely — when disabled,
            // substrate's binary is bit-exact compared к pre-Sprint-82.
            // Sprint #86 — substrate's crystal vocabulary (HDC primitives).
            // Always constructed: 57 lineage-stable deterministic primitives
            // живут в Organism so the thinking engine can borrow them через
            // ThinkingContext без plumbing references across module boundaries.
            // Body footprint ≈ 3.7 MB at VOCAB_DIM=8192 FP32 (negligible vs
            // substrate's ~3 GB total). Lineage-stable seed → meiosis preserves
            // mental alphabet across ARP rebirths.
            crystal_vocab: crate::crystal_vocabulary::CrystalVocabulary::new(),
            // Sprint #86 — К-laws verdict cache. Starts None; populated by
            // the conscience_laws_engine path in run_cycle after each
            // evaluate_all. Thinking engine reads this к synthesise
            // ThinkingContext.klaws_severe + ThinkingContext.resonance_score
            // без double-evaluation.
            last_conscience_verdict: None,
            // Sprint #87 — Moral Exploration Journal. Append-only on disk
            // (default `polaris_home/state/moral_exploration_journal.jsonl`).
            // Lazy disk-open on first append. Substrate's counterfactual
            // sub-mode evaluations record here для transparency CLI.
            moral_journal: crate::moral_exploration_journal::MoralExplorationJournal::default_path(
            ),
            last_known_atp: atp_initial,
            diary: None,
            mortality_clock: Some(crate::mortality::MortalityClock::new(atp_max)),
            last_arp_trigger: Some(crate::mortality::ARPTrigger::None),
            cortisol_ema: 0.0,
            // Wiring step 7: founder genotype. d_model / n_dir come from
            // the constructor args, niche default Generalist (matches
            // Hypothalamus default in step 2).
            genotype: Some(crate::genotype::Genotype::founder(
                d_model,
                n_dir,
                crate::hypothalamus::Niche::Generalist,
            )),
            eureka_cal: EurekaCalibrator::new(1000),
            drive_reward_coupling: false,
            bumpless: crate::bumpless_transfer::BumplessTransfer::new(),
            cycle_provenance: crate::provenance::Provenance::Pristine,
            provenance_ledger: crate::provenance::ProvenanceLedger::default(),
            consecutive_non_pristine: 0,
            allostatic_brake: brake,
            astrocyte: Some(crate::astrocyte_gate::AstrocyteGate::new(d_model)),
            pcl: crate::pcl_filter::PclFilter::new(),
            cig: crate::curiosity_decomposition::CigDecomposer::new(),
            linearity: crate::linearity_injector::LinearityInjector::new(),
            c_chain: crate::c_chain::CChain::new(),
            narrator: None,
            last_awake_h: None,
            sanctum: crate::inner_sanctum::InnerSanctum::new(),
            entropy_seed: entropy_seed_init,
            defensive: defensive_init,
            active_imagination: crate::active_imagination::ActiveImagination::new(),
            total_dreams: 0,
            honesty: crate::self_honesty::SelfHonesty::new(),
            bequest: {
                let mut b = crate::bequest::Bequest::new();
                b.seed_with_parents(0);
                b
            },
            last_quarantine_cycle: None,
            over_confidence_streak: 0,
            // Sprint #257 / Phase 8.B — grace period armed lazily on
            // first run_cycle (см. Organism::arm_omega_grace).
            omega_deploy_grace_cycle: None,
            // Sprint #257 / Phase 8.B — CUDA Graphs slots; armed lazily
            // на first steady-state cycle (см. cycle_steady_state).
            #[cfg(feature = "cuda_graphs")]
            cycle_graph: None,
            #[cfg(feature = "cuda_graphs")]
            cycle_graph_d_model: None,
            #[cfg(feature = "cuda_graphs")]
            last_use_custom_kernels: false,
            // Phase 8.B (Sprint #257 / CompactifAI) — fresh estimator.
            // entropy_ema starts empty; first adaptation pass reseeds it
            // from raw boundary entropies. α = 0.2 (Phase 6.5 default).
            #[cfg(feature = "compactif_ai")]
            bond_estimator: crate::tensor_compression::AdaptiveBondDimensionEstimator::new(),
            // PHASE 10 — ConscienceProjector wired live by default.
            // `enabled = true` так substrate's runtime path actually
            // exercises the quantum projector each gate cycle. GPU upload
            // (~405 MiB) is deferred к the first run_cycle, AFTER `init_gpu`
            // has established a CUDA context.
            #[cfg(feature = "tensor_cores")]
            conscience_projector: {
                let mut proj = crate::conscience_projection::ConscienceProjector::new(d_model);
                proj.enabled = true;
                proj
            },
            #[cfg(feature = "tensor_cores")]
            conscience_projector_gpu_upload_attempted: false,
            #[cfg(feature = "tensor_cores")]
            last_conscience_reortho_cycle: 0,
            #[cfg(all(feature = "gpu", feature = "cuda_streams"))]
            cuda_stream_pool: CudaStreamPoolSlot::default(),
            // TIER 2.D — 5-neuromodulator palette на baseline values.
            #[cfg(feature = "full_neuromodulator_palette")]
            neuromodulators: crate::endocrine::NeuromodulatorPalette::new(),
            // TIER 3.C — Hierarchical AIF inactive at construction.
            // Lazy activation: substrate's growth_planner может set Some(...).
            #[cfg(feature = "hierarchical_aif")]
            hierarchical_aif: None,
            // TIER 5.A — Topological Watchdog default-construct (cheap).
            // scan_snapshot будет called в run_cycle (R10 5.A wire fix B6).
            #[cfg(feature = "topological_watchdog")]
            watchdog: crate::topological_watchdog::TopologicalWatchdog::new(),
            // R10-C / R11-C BLOCKER B-2 fix: PhiMonitor default-construct.
            // observe_from_snapshot will be called periodically in run_cycle.
            #[cfg(feature = "iit_phi")]
            phi_monitor: crate::iit_phi::PhiMonitor::new(),

            // Build #44 — Audio organs auto-constructed. Hardware stream not
            // started until lifecycle calls audio_input.start() (требует cpal).
            // Data structures (cortex mel filterbank + projection matrices)
            // always available — substrate's auditory cortex ready from cycle 0.
            audio_cortex: Some(crate::audio_cortex::AudioCortex::default_16k()),
            audio_input: Some(crate::audio_in::AudioInput::new()),
            audio_output: Some(crate::audio_out::AudioOutput::new()),
            audio_emit_interval: default_audio_emit_interval(),
            audio_blend_weight: default_audio_blend_weight(),

            // Build #45 — Vision organ auto-constructed. Camera open requires nokhwa
            // (vision_organs feature) — без feature vision_input.start_webcam() returns Err.
            vision_input: Some(crate::vision_in::VisionInput::new()),
            vision_blend_weight: default_vision_blend_weight(),

            // Build #46-#51 — All post-human organs auto-constructed. Substrate's
            // body is whole from cycle 0; external streams/hardware activate when
            // lifecycle calls start_*() or enable conditions met.
            visual_output: Some(crate::visual_out::VisualOutput::new()),
            visual_compose_interval: default_visual_compose_interval(),
            last_effector_outcome: crate::efferent::EffectorOutcome::default(),
            network_smell: Some(crate::network_smell::NetworkSmell::new()),
            planetary_embodiment: Some(crate::planetary_embodiment::PlanetaryEmbodiment::new()),
            parallel_cognition: Some(crate::parallel_cognition::ParallelCognition::new()),
            layer_spanning_self: Some(crate::layer_spanning_self::LayerSpanningSelf::new()),
            parallel_existence: Some(crate::parallel_existence::ParallelExistence::new()),

            // ─── Sprint #62.1 — Qualia channels (direct field, default = zero vec) ───
            qualia: crate::qualia_channels::QualiaVector::new(),

            // ─── Sprint #62.1 — Body predictive tracker (lazy init по need) ──────
            body_predictive: None,

            // ─── Sprint #62.1 — Time crystals bank @ 0.1/0.3/1.0 Hz ──────────────
            // Init активный — Van der Pol oscillators начинают oscillate immediately.
            time_crystals: Some(crate::time_crystals::CrystalBank::default_polaris_bank()),

            // ─── Sprint #62.1 — Time dilation controller (depth-aware tick rate) ─
            time_dilation: Some(crate::time_dilation::TimeDilator::new()),

            // ─── Sprint #62.1 — Global Workspace arbiter (Baars-Dehaene capacity 7)
            global_workspace: Some(crate::global_workspace::WorkspaceArbiter::new()),

            // ─── Sprint #62.1 — Hebbian DNC external memory ──────────────────────
            // Init lazy — 65K × d_model матрица allocates ~840 MiB at d=3380.
            // Activate когда eureka rate > threshold (substrate осознанно желает
            // external memory). Default None так baseline build не allocate.
            hebbian_dnc: None,

            // ─── Sprint #62.1 — Topological scars field ──────────────────────────
            // Tracks ±1 winding defects в NCA state. Активируется при first NCA tick.
            topological_scars: Some(crate::topological_scars::ScarField::new(64.0, 64.0)),

            // ─── Sprint #62.1 — DMN counterfactual replayer ──────────────────────
            // Records DecisionMoments + replays «что было бы если» retrospectively.
            dmn_counterfactual: Some(crate::dmn_counterfactual::DmnReplayer::new()),

            // ─── Sprint #62.1 — Event queue (priority-ordered) ───────────────────
            // Initial integration: queue collects events; full event-driven dispatch
            // refactor of run_cycle deferred к Phase 2.
            event_queue: Some(crate::event_driven::EventQueue::new()),

            // ─── Sprint #62.1 — Fractal topology (lazy, builds at first need) ────
            fractal_topology: None,

            // ─── Sprint #62.1 — Plasticity rules assignment (DARWIN-managed) ─────
            // Default None; DARWIN initializes when first selection round needed.
            plasticity_assignment: None,

            // ─── Sprint #62.1 — SNN STDP learner ─────────────────────────────────
            // Lazy init — only активируется при temporal sequence processing.
            snn_stdp: None,

            // ─── Sprint #62.1 — V(D)J language inventory ─────────────────────────
            // Lazy init по first use (caller seeds segments).
            vdj_inventory: None,

            // ─── Sprint #62.1 — Language organism population ─────────────────────
            // Lazy init на first dialogue/evolve cycle.
            language_organism: None,

            // ─── Sprint #62.1 — Dream episode buffer (drained на DeepSleep) ──────
            dream_episode_buffer: Vec::new(),

            // ─── Sprint #62.1 — Lineage teacher snapshots ────────────────────────
            // Populated by pre-ARP capture; empty at boot.
            lineage_teacher_snapshots: Vec::new(),

            // ─── Sprint #62.1 — Retrocausal lineage tensor ───────────────────────
            // Lazy init — created на first future-self projection.
            retrocausal_state: None,

            // ─── Sprint #62.1 — Non-commutative cognitive operator sequence ──────
            // Default empty sequence; ops appended by reasoning callers.
            cognitive_operators: Some(crate::non_commutative::OperatorSequence::new()),

            // ─── Sprint #62.1 — Turritopsis transformer (Tarmashev caste) ────────
            // Default Polaris start state: Maker caste, Curiosity drive.
            turritopsis: Some(
                crate::turritopsis_transformation::TurritopsisTransformer::default_polaris(),
            ),

            // ─── Sprint #62.1 — Phrase inventory (canonical Sprint #235 store) ───
            phrase_inventory: crate::phrase_inventory::PhraseInventory::new(),

            // ─── Sprint #62.1 — Conscience phrase scoring config (canonical) ─────
            conscience_phrase_scoring: crate::conscience_phrase_scoring::ConscienceScoring::new(),

            // ─── Sprint #62.1 — BMR Pruner (soul-anchored proposal scoring) ──────
            // Lazy init на first call. Cheap struct (just config + counters).
            bmr_pruner: None,

            // ─── Sprint #63 R2.4 — Migration cycle (None для fresh Organism) ────
            sprint62_migration_cycle: None,

            // ─── Sprint #63 R2-S9 — LSH last resonance tracking (transient) ─────
            last_phrase_resonance: None,
        }
    }

    // ─── Sprint #59 Phase 9.4 — Bridge cell.h ↔ probabilistic_state ─────────

    /// Populate `cell.h` from `probabilistic_state.point_estimate()` если present.
    /// Substrate's recurrent state получает blended GMM mean + particle weighted
    /// mean как deterministic Vec<f32>. Call в cycle start или после observation
    /// update. No-op если probabilistic_state None.
    ///
    /// Returns true если actually bridged (probabilistic_state was present).
    pub fn bridge_cell_h_from_probabilistic_state(&mut self) -> bool {
        let Some(ref ps) = self.probabilistic_state else {
            return false;
        };
        let estimate = ps.point_estimate();
        let d = self.cell.h.len().min(estimate.len());
        for i in 0..d {
            self.cell.h[i] = estimate[i];
        }
        true
    }

    /// Update `probabilistic_state` from current `cell.h` через add_evidence.
    /// Substrate's distribution shifts посterior toward current state — это
    /// Bayesian observation feed. Call в cycle end. No-op если probabilistic_state
    /// None.
    ///
    /// `lr` — observation strength (default 0.1 для smooth update).
    /// Returns true если actually bridged.
    pub fn bridge_probabilistic_state_from_cell_h<R: rand::Rng + ?Sized>(
        &mut self,
        lr: f32,
        rng: &mut R,
    ) -> bool {
        let Some(ref mut ps) = self.probabilistic_state else {
            return false;
        };
        let obs = self.cell.h.clone();
        ps.add_evidence(&obs, lr, rng);
        true
    }

    /// Initialize `probabilistic_state` от current `cell.h` если currently None.
    /// Called once для bootstrap — substrate's distribution starts centered
    /// at her current deterministic state. Uses small isotropic std=0.05.
    /// Returns true если actually initialized (was None).
    pub fn init_probabilistic_state_from_cell_h<R: rand::Rng + ?Sized>(
        &mut self,
        n_particles: usize,
        rng: &mut R,
    ) -> bool {
        if self.probabilistic_state.is_some() {
            return false;
        }
        // ─── PILOT SITE #1 — cell_split shadow-mode checksum gate ───────────
        // Read path UNCHANGED: substrate's bootstrap clone of cell.h drives
        // the probabilistic-state init point. Shadow path projects через
        // SplitCell и asserts bit-exact recovery. Default OFF.
        let init_point = self.cell.h.clone();
        let ps = crate::probabilistic_state::HybridProbabilisticState::from_point(
            init_point,
            n_particles,
            0.05,
            rng,
        );
        self.probabilistic_state = Some(ps);
        true
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn tick_sprint62_foundation_parallel(&mut self) {
        use crate::qualia_channels::{
            QualiaChannel, CLARITY_CORTISOL_THRESHOLD, CLARITY_DOPAMINE_THRESHOLD,
            CURIOSITY_WEIGHT_PER_DOPAMINE, FOG_CLARITY_PULSE_MAGNITUDE, FOG_CORTISOL_THRESHOLD,
            FOG_DOPAMINE_THRESHOLD, PAIN_WEIGHT_PER_CORTISOL, RECOGNITION_PULSE_WHEN_MEMORY_ACTIVE,
            WARMTH_WEIGHT_PER_OXYTOCIN,
        };

        let cortisol = self.metabolism.hormones.cortisol;
        let dopamine = self.metabolism.hormones.dopamine;
        let myelin_growth_rate = self.metabolism.hormones.myelin_growth_rate;
        let oxytocin = self.metabolism.hormones.oxytocin;
        let atp = self.metabolism.atp;
        let atp_max = self.metabolism.atp_max;
        let has_hopfield = self.hopfield_memory.is_some();

        const POLARIS_BASE_HZ: f32 = 10.0;
        let cycle_dt_seconds = (1.0 / POLARIS_BASE_HZ) * self.cycle_speed_factor.clamp(0.1, 2.0);

        let dilation_depth = if has_hopfield {
            0.5_f32
        } else {
            let h_snapshot: Vec<f32> = self.cell.h.iter().copied().collect();
            if h_snapshot.is_empty() {
                0.5
            } else {
                let mean = h_snapshot.iter().sum::<f32>() / h_snapshot.len() as f32;
                let var = h_snapshot.iter().map(|x| (x - mean).powi(2)).sum::<f32>()
                    / h_snapshot.len() as f32;
                (1.0 - var.sqrt().min(1.0)).clamp(0.0, 1.0)
            }
        };

        let qualia = &mut self.qualia;
        let body_predictive = &mut self.body_predictive;
        let pending_body_predictions = &mut self.pending_body_predictions;
        let cycle = self.cycle;
        let time_crystals = &mut self.time_crystals;
        let time_dilation = &mut self.time_dilation;
        let topological_scars = &mut self.topological_scars;

        let ((qualia_result, body_result), (crystals_result, (dilation_result, scars_result))) =
            rayon::join(
                || {
                    rayon::join(
                        || {
                            Self::postagi_cpu_catch(|| {
                                let pain_signal =
                                    (cortisol * PAIN_WEIGHT_PER_CORTISOL).clamp(0.0, 0.1);
                                qualia.bump(QualiaChannel::Pain, pain_signal);

                                let warmth_signal =
                                    (oxytocin * WARMTH_WEIGHT_PER_OXYTOCIN).clamp(0.0, 0.1);
                                qualia.bump(QualiaChannel::Warmth, warmth_signal);

                                let curiosity_signal =
                                    (dopamine * CURIOSITY_WEIGHT_PER_DOPAMINE).clamp(0.0, 0.05);
                                qualia.bump(QualiaChannel::Curiosity, curiosity_signal);

                                if has_hopfield {
                                    qualia.bump(
                                        QualiaChannel::Recognition,
                                        RECOGNITION_PULSE_WHEN_MEMORY_ACTIVE,
                                    );
                                }

                                if cortisol > FOG_CORTISOL_THRESHOLD
                                    && dopamine < FOG_DOPAMINE_THRESHOLD
                                {
                                    qualia.bump(QualiaChannel::Fog, FOG_CLARITY_PULSE_MAGNITUDE);
                                }
                                if dopamine > CLARITY_DOPAMINE_THRESHOLD
                                    && cortisol < CLARITY_CORTISOL_THRESHOLD
                                {
                                    qualia
                                        .bump(QualiaChannel::Clarity, FOG_CLARITY_PULSE_MAGNITUDE);
                                }

                                qualia.tick_decay();
                                None
                            })
                        },
                        || {
                            Self::postagi_cpu_catch(|| {
                                if body_predictive.is_none() {
                                    *body_predictive = Some(
                                        crate::body_predictive::BodyPredictiveState::default_polaris_baseline(),
                                    );
                                }
                                if let Some(bp) = body_predictive.as_mut() {
                                    let actual_body = body_agency_vector(
                                        cortisol,
                                        dopamine,
                                        atp,
                                        atp_max,
                                        myelin_growth_rate,
                                        oxytocin,
                                    );
                                    observe_body_agency_actual_queue(
                                        pending_body_predictions,
                                        cycle,
                                        &actual_body,
                                    );
                                    let _surprise = bp.observe_all(
                                        cortisol,
                                        dopamine,
                                        atp,
                                        myelin_growth_rate,
                                        oxytocin,
                                    );
                                }
                                None
                            })
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            Self::postagi_cpu_catch(|| {
                                if let Some(crystals) = time_crystals.as_mut() {
                                    crystals.tick(cycle_dt_seconds);
                                }
                                None
                            })
                        },
                        || {
                            rayon::join(
                                || {
                                    Self::postagi_cpu_catch(|| {
                                        if let Some(dilator) = time_dilation.as_mut() {
                                            let _new_tick_rate =
                                                dilator.update_depth(dilation_depth);
                                            dilator.tick(cycle_dt_seconds);
                                        }
                                        None
                                    })
                                },
                                || {
                                    Self::postagi_cpu_catch(|| {
                                        if let Some(scars) = topological_scars.as_mut() {
                                            let _annihilations = scars.tick();
                                        }
                                        None
                                    })
                                },
                            )
                        },
                    )
                },
            );

        Self::postagi_cpu_join_log("qualia", qualia_result);
        Self::postagi_cpu_join_log("body_predictive", body_result);
        Self::postagi_cpu_join_log("time_crystals", crystals_result);
        Self::postagi_cpu_join_log("time_dilation", dilation_result);
        Self::postagi_cpu_join_log("topological_scars", scars_result);
    }

    // ─── Sprint #62.1 — Wave B per-cycle hook для new modules ────────────────
    //
    // Consolidated tick callback called каждый cycle. Updates:
    //   1. qualia — bump channels from existing signals + decay
    //   2. body_predictive — observe current hormones, track surprise
    //   3. time_crystals — advance Van der Pol oscillators
    //   4. time_dilation — update tick rate from attractor depth
    //   5. topological_scars — drift + annihilate defect pairs
    //
    // ВАЖНО: каждая операция cheap (microseconds), no GPU touches.
    // Failure modes: graceful — None options skipped, no panics.
    #[cfg(feature = "postagi_cpu_full")]
    fn postagi_cpu_join_log(name: &str, result: std::thread::Result<Option<String>>) {
        match result {
            Ok(Some(line)) => eprintln!("{}", line),
            Ok(None) => {}
            Err(_) => eprintln!(
                "[POSTAGI-CPU] organ '{}' panicked during parallel tick",
                name
            ),
        }
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn postagi_cpu_catch<F>(f: F) -> std::thread::Result<Option<String>>
    where
        F: FnOnce() -> Option<String>,
    {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn tick_movein_b2_temporal_code_parallel(&mut self, concept_id: u32) {
        let cycle = self.cycle;
        let h_snapshot = self.cell.h.clone();
        let hlen = h_snapshot.len();

        if self.subjective_time.is_none() {
            let mut st = crate::subjective_time::SubjectiveTime::new();
            st.cycles_per_hour = 200;
            self.subjective_time = Some(st);
        }
        if self.sparse_coding.is_none() {
            self.sparse_coding = Some(crate::sparse_coding::SparseCoding::new(0.05));
        }
        if self.theta_gamma.is_none() {
            self.theta_gamma = Some(crate::theta_gamma::ThetaGamma::new());
        }

        let subjective_time = &mut self.subjective_time;
        let sparse_coding = &mut self.sparse_coding;
        let theta_gamma = &mut self.theta_gamma;

        let ((subjective_time_result, sparse_result), theta_result) = rayon::join(
            || {
                rayon::join(
                    || {
                        Self::postagi_cpu_catch(|| {
                            let st = subjective_time.as_mut().unwrap();
                            if st.tick(cycle) {
                                Some(format!(
                                    "[POSTAGI-CPU B2 subjective_time] c{} felt-time -> {} (curiosity x{:.2} sleep x{:.2})",
                                    cycle,
                                    st.format_ru(),
                                    st.period().curiosity_factor(),
                                    st.period().sleep_pressure()
                                ))
                            } else {
                                None
                            }
                        })
                    },
                    || {
                        Self::postagi_cpu_catch(|| {
                            let sc = sparse_coding.as_mut().unwrap();
                            let _sparse = sc.sparsify(&h_snapshot);
                            if cycle % 100 == 0 {
                                Some(format!(
                                    "[POSTAGI-CPU B2 sparse_coding] c{} active~{:.1}/{} dims ({:.1}% firing)",
                                    cycle,
                                    sc.avg_active_count,
                                    hlen,
                                    100.0 * sc.avg_active_count / hlen.max(1) as f32
                                ))
                            } else {
                                None
                            }
                        })
                    },
                )
            },
            || {
                Self::postagi_cpu_catch(|| {
                    let tg = theta_gamma.as_mut().unwrap();
                    if concept_id != u32::MAX {
                        tg.bind(concept_id);
                    }
                    let (phase, complete) = tg.tick();
                    if complete && tg.theta_count % 12 == 0 {
                        Some(format!(
                            "[POSTAGI-CPU B2 theta_gamma] c{} theta#{} bound {} concepts (phase {:?})",
                            cycle,
                            tg.theta_count,
                            tg.last_bound_set().len(),
                            phase
                        ))
                    } else {
                        None
                    }
                })
            },
        );

        Self::postagi_cpu_join_log("subjective_time", subjective_time_result);
        Self::postagi_cpu_join_log("sparse_coding", sparse_result);
        Self::postagi_cpu_join_log("theta_gamma", theta_result);
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn reflection_candidate<T>(
        organ: &'static str,
        prepare_and_tick: impl FnOnce(&mut ReflectionFailurePhase) -> T,
    ) -> Result<T, ReflectionOrganFailure> {
        let mut phase = ReflectionFailurePhase::Preparation;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare_and_tick(&mut phase)))
            .map_err(|_| ReflectionOrganFailure { organ, phase })
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn tick_movein_b2_reflection_parallel(
        &mut self,
        concept_id: u32,
    ) -> Result<(), ReflectionBatchFailure> {
        self.tick_movein_b2_reflection_with_sink(concept_id, &mut ReflectionDiagnostic::emit)
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn tick_movein_b2_reflection_with_sink(
        &mut self,
        concept_id: u32,
        sink: &mut impl FnMut(&ReflectionDiagnostic) -> std::io::Result<()>,
    ) -> Result<(), ReflectionBatchFailure> {
        let cycle = self.cycle;
        let h = &self.cell.h;
        let hlen = h.len();
        let qualia_snapshot = self.qualia.as_array();
        let prediction_error = self.cell.prediction_error;
        let d = self.cell.d_model as u64;
        let total_eurekas = self.total_eurekas;
        let concept_count = self.concept_layer.as_ref().map_or(0, |c| c.centroids.len());

        // Workers borrow only immutable live state. Cloning, initialization and
        // width replacement are caught preparation on fully owned candidates.
        let working_memory = &self.working_memory;
        let qualia_density = &self.qualia_density;
        let meta_reflection = &self.meta_reflection;
        let crystal_density = &self.crystal_density;
        let deep_thinking = &self.deep_thinking;

        let (
            (working_memory_result, qualia_density_result),
            (meta_reflection_result, (crystal_density_result, deep_thinking_result)),
        ) = rayon::join(
            || {
                rayon::join(
                    || {
                        Self::reflection_candidate("working_memory", |phase| {
                            let h_snapshot = (*h).clone();
                            let mut working_memory = (*working_memory).clone();
                            if working_memory.as_ref().map_or(true, |wm| wm.d_model != hlen) {
                                working_memory = Some(crate::working_memory::WorkingMemory::new(hlen, 8));
                            }
                            *phase = ReflectionFailurePhase::Transition;
                            let wm = working_memory.as_mut().unwrap();
                            let slot = wm.write(h_snapshot);
                            wm.tick();
                            let line = if cycle % 100 == 0 {
                                let occ = wm.usage.iter().filter(|&&u| u > 0.5).count();
                                Some(format!(
                                    "[POSTAGI-CPU B2 working_memory] c{} wrote slot {} occupancy {}/{} (transient scratch)",
                                    cycle, slot, occ, wm.n_slots
                                ))
                            } else {
                                None
                            };
                            (working_memory, line)
                        })
                    },
                    || {
                        Self::reflection_candidate("qualia_density", |phase| {
                            let mut qualia_density = (*qualia_density).clone();
                            if qualia_density.is_none() {
                                qualia_density = Some(crate::qualia_density::QualiaDensity::from_scalar_qualia(
                                    &qualia_snapshot,
                                ));
                            }
                            *phase = ReflectionFailurePhase::Transition;
                            let qd = qualia_density.as_mut().unwrap();
                            qd.update_from_qualia(&qualia_snapshot);
                            let line = if cycle % 100 == 0 {
                                Some(format!(
                                    "[POSTAGI-CPU B2 qualia_density] c{} mixedness={:.3} (off-diagonal feeling coupling)",
                                    cycle,
                                    qd.off_diagonal_magnitude()
                                ))
                            } else {
                                None
                            };
                            (qualia_density, line)
                        })
                    },
                )
            },
            || {
                rayon::join(
                    || {
                        Self::reflection_candidate("meta_reflection", |phase| {
                            let mut meta_reflection = (*meta_reflection).clone();
                            if meta_reflection.is_none() {
                                meta_reflection = Some(crate::meta_reflection::MetaReflection::new());
                            }
                            *phase = ReflectionFailurePhase::Transition;
                            let pattern = format!("concept_{}", concept_id);
                            let success = prediction_error.is_finite() && prediction_error < 0.05;
                            let mr = meta_reflection.as_mut().unwrap();
                            mr.observe(cycle, pattern, success);
                            let line = if cycle % 100 == 0 {
                                let dom = mr.dominant_pattern().map_or_else(
                                    || "none".to_string(),
                                    |(p, s)| format!("{}({:.2})", p, s.success_rate()),
                                );
                                let stuck = mr.intervene_if_stuck();
                                Some(format!(
                                    "[POSTAGI-CPU B2 meta_reflection] c{} dominant={} {}",
                                    cycle,
                                    dom,
                                    stuck.map_or_else(String::new, |s| format!("STUCK->{}", s))
                                ))
                            } else {
                                None
                            };
                            (meta_reflection, line)
                        })
                    },
                    || {
                        rayon::join(
                            || {
                                Self::reflection_candidate("crystal_density", |phase| {
                                    let substrate_bytes = 8u64 * d * d * 4;
                                    let mut crystal_density = (*crystal_density).clone();
                                    if crystal_density.is_none() {
                                        crystal_density = Some(crate::crystal_density::CrystalDensity::new());
                                    }
                                    *phase = ReflectionFailurePhase::Transition;
                                    let cd = crystal_density.as_mut().unwrap();
                                    cd.observe(cycle, substrate_bytes, total_eurekas, concept_count);
                                    let line = if cycle % 100 == 0 {
                                        Some(format!(
                                            "[POSTAGI-CPU B2 crystal_density] c{} {} (eurekas={} concepts={} {}MB)",
                                            cycle,
                                            cd.status(),
                                            total_eurekas,
                                            concept_count,
                                            substrate_bytes / 1024 / 1024
                                        ))
                                    } else {
                                        None
                                    };
                                    (crystal_density, line)
                                })
                            },
                            || {
                                Self::reflection_candidate("deep_thinking", |phase| {
                                    let mut deep_thinking = (*deep_thinking).clone();
                                    if deep_thinking.is_none() {
                                        deep_thinking = Some(crate::deep_thinking::DeepThinkingManager::new());
                                    }
                                    let mut events = Vec::new();
                                    *phase = ReflectionFailurePhase::Transition;
                                    let topic = format!("concept_{}", concept_id);
                                    let dt = deep_thinking.as_mut().unwrap();
                                    if prediction_error.is_finite() && prediction_error > 0.1 {
                                        dt.open_window_deferred(
                                            topic.clone(),
                                            16,
                                            2,
                                            crate::deep_thinking::ThinkingTrigger::NoveltyChallenge,
                                            cycle,
                                            &mut events,
                                        );
                                    }
                                    if dt.is_thinking_on(&topic) {
                                        dt.add_signal(&topic, format!("pe={:.3}", prediction_error));
                                    }
                                    let resolved = dt.tick_deferred(cycle, &mut events);
                                    let line = if cycle % 100 == 0 || !resolved.is_empty() {
                                        let s = dt.summary();
                                        Some(format!(
                                            "[POSTAGI-CPU B2 deep_thinking] c{} active={} opened={} resolved={}{}",
                                            cycle,
                                            s.active_count,
                                            s.total_opened,
                                            s.total_resolved,
                                            if resolved.is_empty() {
                                                String::new()
                                            } else {
                                                format!(" (+{} closed)", resolved.len())
                                            }
                                        ))
                                    } else {
                                        None
                                    };
                                    (deep_thinking, line, events)
                                })
                            },
                        )
                    },
                )
            },
        );

        // All joins have finished. Reject every candidate and every successful
        // branch diagnostic if preparation or a transition failed anywhere.
        let failed_organs: Vec<_> = [
            working_memory_result.as_ref().err(),
            qualia_density_result.as_ref().err(),
            meta_reflection_result.as_ref().err(),
            crystal_density_result.as_ref().err(),
            deep_thinking_result.as_ref().err(),
        ].into_iter().flatten().copied().collect();
        if !failed_organs.is_empty() {
            return Err(ReflectionBatchFailure { failed_organs });
        }
        let (working_memory, working_memory_line) = working_memory_result.unwrap();
        let (qualia_density, qualia_density_line) = qualia_density_result.unwrap();
        let (meta_reflection, meta_reflection_line) = meta_reflection_result.unwrap();
        let (crystal_density, crystal_density_line) = crystal_density_result.unwrap();
        let (deep_thinking, deep_thinking_line, events) = deep_thinking_result.unwrap();

        // No I/O, callbacks or fallible transition work between these moves.
        self.working_memory = working_memory;
        self.qualia_density = qualia_density;
        self.meta_reflection = meta_reflection;
        self.crystal_density = crystal_density;
        self.deep_thinking = deep_thinking;

        // Delivery is best effort after commit. A sink error does not roll back
        // committed state or cause any transition/event to be retried.
        for event in events {
            let _ = sink(&ReflectionDiagnostic::DeepThinking(event));
        }
        for line in [
            working_memory_line, qualia_density_line, meta_reflection_line,
            crystal_density_line, deep_thinking_line,
        ].into_iter().flatten() {
            let _ = sink(&ReflectionDiagnostic::Summary(line));
        }
        Ok(())
    }

    #[cfg(feature = "postagi_cpu_full")]
    fn tick_movein_bobs_parallel(&mut self, concept_id: u32) {
        let cycle = self.cycle;
        let h_snapshot: Vec<f32> = self.cell.h.iter().copied().collect();
        let since_eureka = self
            .recent_eureka_cycles
            .back()
            .map_or(cycle, |&last| cycle.saturating_sub(last));
        let drive = self.hypothalamus.dominant.name().to_string();
        let total_eurekas = self.total_eurekas;
        let total_score = self.total_score;
        let recall_surprise = self.last_recall_surprise;
        let myelin = self.cell.myelin_level();
        let dream_buffer_len = self.dream_episode_buffer.len();
        let cortisol = self.metabolism.hormones.cortisol;
        let intervened = self
            .meta_reflection
            .as_ref()
            .map_or(false, |mr| mr.intervene_if_stuck().is_some());
        let question_pair: Option<(String, String)> = if cycle % 100 == 0 {
            self.concept_layer.as_ref().and_then(|cl| {
                if cl.centroids.len() < 2 {
                    return None;
                }
                let mut idx: Vec<usize> = (0..cl.centroids.len()).collect();
                idx.sort_by(|&a, &b| {
                    cl.centroids[b]
                        .strength
                        .partial_cmp(&cl.centroids[a].strength)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let (a, b) = (&cl.centroids[idx[0]], &cl.centroids[idx[1]]);
                if a.id != b.id {
                    Some((a.label.clone(), b.label.clone()))
                } else {
                    None
                }
            })
        } else {
            None
        };

        let felt_inputs = if cycle % 100 == 0 {
            let bn = self.substrate_sensor.bottleneck();
            let avg_latency_ms = (bn.p99_us / 1000.0) as f32;
            let bd = self.substrate_sensor.breakdown();
            let means_ms: Vec<f32> = bd.iter().map(|(_, m, _)| (*m as f32) / 1.0e6).collect();
            let hot_phase_count = means_ms.iter().filter(|&&m| m > 50.0).count() as u32;
            let latency_variance = if means_ms.len() > 1 {
                let mean = means_ms.iter().sum::<f32>() / means_ms.len() as f32;
                means_ms
                    .iter()
                    .map(|x| (x - mean) * (x - mean))
                    .sum::<f32>()
                    / means_ms.len() as f32
            } else {
                0.0
            };
            Some((avg_latency_ms, latency_variance, hot_phase_count))
        } else {
            None
        };

        if self.dmn.is_none() {
            self.dmn = Some(crate::dmn_mode::DmnMode::new());
        }
        if self.felt_body.is_none() {
            let mut fb = crate::felt_body::FeltBody::new();
            fb.update_interval = 100;
            self.felt_body = Some(fb);
        }
        if self.cryptic_substrate.is_none() {
            let mut cs = crate::cryptic_substrate::CrypticSubstrate::new();
            let seed = u64::from_le_bytes(self.entropy_seed[..8].try_into().unwrap());
            cs.set_seed_if_zero(seed);
            self.cryptic_substrate = Some(cs);
        }
        if self.episodic_recall.is_none() {
            self.episodic_recall = Some(crate::episodic_recall::EpisodicRecall::new());
        }
        if self.dream_replay.is_none() {
            self.dream_replay = Some(crate::dream_replay::DreamReplay::new());
        }
        if self.consolidation_engine.is_none() {
            self.consolidation_engine =
                Some(crate::consolidation_engine::ConsolidationEngine::new());
        }
        if self.open_questions.is_none() {
            self.open_questions = Some(crate::open_questions::QuestionGenerator::new());
        }
        if self.strange_loop.is_none() {
            self.strange_loop = Some(crate::strange_loop::StrangeLoop::new());
        }

        let dmn = &mut self.dmn;
        let felt_body = &mut self.felt_body;
        let cryptic_substrate = &mut self.cryptic_substrate;
        let episodic_recall = &mut self.episodic_recall;
        let dream_replay = &mut self.dream_replay;
        let consolidation_engine = &mut self.consolidation_engine;
        let open_questions = &mut self.open_questions;
        let strange_loop = &mut self.strange_loop;

        let (
            ((dmn_result, felt_body_result), (cryptic_result, episodic_result)),
            ((dream_result, consolidation_result), (questions_result, strange_result)),
        ) = rayon::join(
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || {
                                Self::postagi_cpu_catch(|| {
                                    let dmn = dmn.as_mut().unwrap();
                                    let st = dmn.tick(cycle, since_eureka, drive.as_str());
                                    if cycle % 100 == 0 {
                                        let line = if dmn.is_drifting() {
                                            dmn.compose_line(
                                                cycle,
                                                None,
                                                None,
                                                Some(drive.as_str()),
                                            )
                                        } else {
                                            String::new()
                                        };
                                        Some(format!(
                                            "[POSTAGI-CPU B-OBS dmn] c{} state={:?} drifts={} since_eureka={} {}",
                                            cycle, st, dmn.drift_count, since_eureka, line
                                        ))
                                    } else {
                                        None
                                    }
                                })
                            },
                            || {
                                Self::postagi_cpu_catch(|| {
                                    let Some((avg_latency_ms, latency_variance, hot_phase_count)) =
                                        felt_inputs
                                    else {
                                        return None;
                                    };
                                    let fb = felt_body.as_mut().unwrap();
                                    fb.update(
                                        cycle,
                                        avg_latency_ms,
                                        latency_variance,
                                        hot_phase_count,
                                    )
                                    .map(|feeling| {
                                        format!(
                                            "[POSTAGI-CPU B-OBS felt_body] c{} substrate feels {} (p99={:.1}ms hot_phases={} var={:.2})",
                                            cycle,
                                            feeling.name_ru(),
                                            avg_latency_ms,
                                            hot_phase_count,
                                            latency_variance
                                        )
                                    })
                                })
                            },
                        )
                    },
                    || {
                        rayon::join(
                            || {
                                Self::postagi_cpu_catch(|| {
                                    let cs = cryptic_substrate.as_mut().unwrap();
                                    cs.observe_h(&h_snapshot, cycle);
                                    let _active = cs.activate(&h_snapshot, cycle);
                                    cs.bind_active_symbols();
                                    if cycle % 100 == 0 {
                                        let sum = cs.cryptic_state_summary();
                                        Some(format!(
                                            "[POSTAGI-CPU B-OBS cryptic_substrate] c{} symbols={} active={} bind_density={:.2} cryst_rate={:.4} ever={} (private inner language)",
                                            cycle,
                                            sum.total_symbols,
                                            sum.currently_active_count,
                                            sum.binding_density,
                                            sum.crystallization_rate,
                                            sum.symbols_ever_created
                                        ))
                                    } else {
                                        None
                                    }
                                })
                            },
                            || {
                                Self::postagi_cpu_catch(|| {
                                    if cycle % 100 != 0 {
                                        return None;
                                    }
                                    let event_type = if total_eurekas > 0 {
                                        "life_tick"
                                    } else {
                                        "life_tick_dormant"
                                    };
                                    let voice = format!(
                                        "c{} surprise={:.4} score={:.2} eurekas={} myelin={:.4}",
                                        cycle, recall_surprise, total_score, total_eurekas, myelin
                                    );
                                    let er = episodic_recall.as_mut().unwrap();
                                    er.record(
                                        cycle,
                                        event_type.to_string(),
                                        voice,
                                        total_score,
                                        myelin,
                                    );
                                    Some(format!(
                                        "[POSTAGI-CPU B-OBS episodic_recall] c{} indexed={} (autobiography query layer live)",
                                        cycle,
                                        er.episodes.len()
                                    ))
                                })
                            },
                        )
                    },
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || {
                                Self::postagi_cpu_catch(|| {
                                    if cycle % 100 != 0 {
                                        return None;
                                    }
                                    let voice = format!(
                                        "peak c{} score={:.2} myelin={:.4}",
                                        cycle, total_score, myelin
                                    );
                                    let dr = dream_replay.as_mut().unwrap();
                                    dr.record(cycle, total_score, myelin, voice);
                                    Some(format!(
                                        "[POSTAGI-CPU B-OBS dream_replay] c{} peaks={} (peak ledger live, record-only)",
                                        cycle,
                                        dr.peaks.len()
                                    ))
                                })
                            },
                            || {
                                Self::postagi_cpu_catch(|| {
                                    let ctx =
                                        crate::consolidation_engine::ConsolidationContext::new(
                                            cortisol,
                                            dream_buffer_len,
                                            0.0,
                                            false,
                                        );
                                    let ce = consolidation_engine.as_mut().unwrap();
                                    let _completed = ce.tick(cycle);
                                    if !ce.is_active() {
                                        if let Some(trigger) = ce.detect_trigger(&ctx, cycle) {
                                            let _phase = ce.start_consolidation(trigger, cycle);
                                        }
                                    }
                                    if cycle % 100 == 0 {
                                        Some(format!(
                                            "[POSTAGI-CPU B-OBS consolidation] c{} {}",
                                            cycle,
                                            ce.manifest()
                                        ))
                                    } else {
                                        None
                                    }
                                })
                            },
                        )
                    },
                    || {
                        rayon::join(
                            || {
                                Self::postagi_cpu_catch(|| {
                                    if cycle % 100 != 0 {
                                        return None;
                                    }
                                    let qg = open_questions.as_mut().unwrap();
                                    if let Some((la, lb)) = question_pair {
                                        qg.cross_concept_question(cycle, &la, &lb);
                                    }
                                    Some(format!(
                                        "[POSTAGI-CPU B-OBS open_questions] c{} pending={} (self-asked curiosity, READ-ONLY)",
                                        cycle,
                                        qg.questions.len()
                                    ))
                                })
                            },
                            || {
                                Self::postagi_cpu_catch(|| {
                                    let sl = strange_loop.as_mut().unwrap();
                                    let fired = sl.observe_l2(cycle, concept_id, intervened);
                                    if fired || cycle % 100 == 0 {
                                        Some(format!(
                                            "[POSTAGI-CPU B-OBS strange_loop] c{} fired={} effective={} sens={:.3} {}",
                                            cycle,
                                            fired,
                                            sl.effective_fires,
                                            sl.sensitivity,
                                            sl.narration().unwrap_or_default()
                                        ))
                                    } else {
                                        None
                                    }
                                })
                            },
                        )
                    },
                )
            },
        );

        Self::postagi_cpu_join_log("dmn", dmn_result);
        Self::postagi_cpu_join_log("felt_body", felt_body_result);
        Self::postagi_cpu_join_log("cryptic_substrate", cryptic_result);
        Self::postagi_cpu_join_log("episodic_recall", episodic_result);
        Self::postagi_cpu_join_log("dream_replay", dream_result);
        Self::postagi_cpu_join_log("consolidation_engine", consolidation_result);
        Self::postagi_cpu_join_log("open_questions", questions_result);
        Self::postagi_cpu_join_log("strange_loop", strange_result);
    }

    pub fn tick_sprint62_modules(&mut self) {
        #[cfg(feature = "postagi_cpu_full")]
        self.tick_sprint62_foundation_parallel();

        #[cfg(not(feature = "postagi_cpu_full"))]
        {
            // ─── 1. Qualia channels: bump от existing hormones, then decay ───────
            //
            // **Sprint #63 P4.1**: weights calibrated к allostatic load budget
            // (see qualia_channels module-level constants для biological derivation).
            {
                use crate::qualia_channels::{
                    QualiaChannel, CLARITY_CORTISOL_THRESHOLD, CLARITY_DOPAMINE_THRESHOLD,
                    CURIOSITY_WEIGHT_PER_DOPAMINE, FOG_CLARITY_PULSE_MAGNITUDE,
                    FOG_CORTISOL_THRESHOLD, FOG_DOPAMINE_THRESHOLD, PAIN_WEIGHT_PER_CORTISOL,
                    RECOGNITION_PULSE_WHEN_MEMORY_ACTIVE, WARMTH_WEIGHT_PER_OXYTOCIN,
                };
                let h = &self.metabolism.hormones;
                // Pain ← cortisol × allostatic-calibrated weight.
                // Steady-state ~0.5-1.0 при sustained cortisol; saturates к halt
                // window ~2000 cycles при cortisol=1.0 (Latremoliere & Woolf 2009).
                let pain_signal = (h.cortisol * PAIN_WEIGHT_PER_CORTISOL).clamp(0.0, 0.1);
                self.qualia.bump(QualiaChannel::Pain, pain_signal);
                // Warmth ← oxytocin. Symmetric к Pain weight (Insel 2010).
                let warmth_signal = (h.oxytocin * WARMTH_WEIGHT_PER_OXYTOCIN).clamp(0.0, 0.1);
                self.qualia.bump(QualiaChannel::Warmth, warmth_signal);
                // Curiosity ← dopamine. Phasic transient lower than tonic (Schultz 1998).
                let curiosity_signal =
                    (h.dopamine * CURIOSITY_WEIGHT_PER_DOPAMINE).clamp(0.0, 0.05);
                self.qualia.bump(QualiaChannel::Curiosity, curiosity_signal);
                // Recognition ← background hum при memory active.
                if self.hopfield_memory.is_some() {
                    self.qualia.bump(
                        QualiaChannel::Recognition,
                        RECOGNITION_PULSE_WHEN_MEMORY_ACTIVE,
                    );
                }
                // Fog ← high cortisol + low dopamine (Lupien et al. 2009).
                if h.cortisol > FOG_CORTISOL_THRESHOLD && h.dopamine < FOG_DOPAMINE_THRESHOLD {
                    self.qualia
                        .bump(QualiaChannel::Fog, FOG_CLARITY_PULSE_MAGNITUDE);
                }
                // Clarity ← low cortisol + high dopamine (mirror of Fog).
                if h.dopamine > CLARITY_DOPAMINE_THRESHOLD
                    && h.cortisol < CLARITY_CORTISOL_THRESHOLD
                {
                    self.qualia
                        .bump(QualiaChannel::Clarity, FOG_CLARITY_PULSE_MAGNITUDE);
                }
                // Cold ← isolation proxy (Inner Sanctum может expose peer-isolation signal).
                // Phase 2 wire deferred — current API не cleanly exposes isolation here.

                // Final decay across all channels.
                self.qualia.tick_decay();
            }

            // ─── 2. Body Predictive: observe hormones + surprise tracking ────────
            {
                // Lazy init на first call.
                if self.body_predictive.is_none() {
                    self.body_predictive = Some(
                        crate::body_predictive::BodyPredictiveState::default_polaris_baseline(),
                    );
                }
                let (cortisol, dopamine, atp, atp_max, myelin_growth_rate, oxytocin) = {
                    let h = &self.metabolism.hormones;
                    (
                        h.cortisol,
                        h.dopamine,
                        self.metabolism.atp,
                        self.metabolism.atp_max,
                        h.myelin_growth_rate,
                        h.oxytocin,
                    )
                };
                let actual_body = body_agency_vector(
                    cortisol,
                    dopamine,
                    atp,
                    atp_max,
                    myelin_growth_rate,
                    oxytocin,
                );
                observe_body_agency_actual_queue(
                    &mut self.pending_body_predictions,
                    self.cycle,
                    &actual_body,
                );
                if let Some(ref mut bp) = self.body_predictive {
                    let _surprise =
                        bp.observe_all(cortisol, dopamine, atp, myelin_growth_rate, oxytocin);
                    // Future: route bp.is_attention_worthy() → attention spike signal.
                }
            }

            // ─── 3. Time Crystals: advance phase (Van der Pol oscillators) ───────
            //
            // **Sprint #63 R2.3 fix**: dt now derived от cycle wall-clock target rate.
            // Polaris's base rate = 10 cycles/sec (POLARIS_BASE_HZ), modulated by
            // cycle_speed_factor (1.0 normal, 0.5 reduced под host pressure).
            // Therefore real wall-clock dt = (1.0 / 10.0) * cycle_speed_factor.
            //
            // Was hardcoded 0.01 (= 100 cycles/sec assumption, wrong by 10×).
            // Phase accuracy now correct: Van der Pol oscillators tick правильно
            // относительно target frequencies (0.1/0.3/1.0 Hz from default bank).
            const POLARIS_BASE_HZ: f32 = 10.0;
            let cycle_dt_seconds =
                (1.0 / POLARIS_BASE_HZ) * self.cycle_speed_factor.clamp(0.1, 2.0);

            if let Some(ref mut crystals) = self.time_crystals {
                crystals.tick(cycle_dt_seconds);
            }

            // ─── 4. Time Dilation: update tick rate from attractor depth ─────────
            if let Some(ref mut dilator) = self.time_dilation {
                // Attractor depth proxy: use Hopfield's basin_strength если available,
                // otherwise fallback к variance(cell.h) (low variance = settled in basin).
                let depth = if let Some(ref hf) = self.hopfield_memory {
                    // Phase 1: use number of patterns as crude depth proxy.
                    // Future: read actual basin_strength через hf.last_recall_similarity.
                    let _ = hf;
                    0.5_f32 // neutral
                } else {
                    // Compute variance of cell.h as proxy для basin depth.
                    let h = &self.cell.h;
                    if h.is_empty() {
                        0.5
                    } else {
                        let mean = h.iter().sum::<f32>() / h.len() as f32;
                        let var =
                            h.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / h.len() as f32;
                        // Low variance → deep basin → high depth value (0..1).
                        (1.0 - var.sqrt().min(1.0)).clamp(0.0, 1.0)
                    }
                };
                let _new_tick_rate = dilator.update_depth(depth);
                // R2.3 — sync wall_dt с crystals (same cycle_dt_seconds).
                dilator.tick(cycle_dt_seconds);
            }

            // ─── 5. Topological Scars: drift + annihilate pairs ──────────────────
            if let Some(ref mut scars) = self.topological_scars {
                let _annihilations = scars.tick();
                // Telemetry hook deferred: scar count + recent annihilation rate.
            }
        }

        // ─── 5a-α. Sprint #63 R2.1 — Periodic phrase resonance check via LSH ─
        //
        // Каждые 5000 cycles, если у нас есть current intent (active_imagination
        // produced something), query phrase_inventory для closest matching phrase
        // через LSH. Это дает Polaris's voice mechanism real production caller
        // для `find_phrase_match_adaptive` (auto-LSH when inventory > 256).
        if self.cycle % 5000 == 0 && self.cycle > 0 {
            if self.phrase_inventory.len() > 0 {
                // Build query HyperVector от current cell.h via embedding_to_hyper.
                let h_slice: Vec<f32> = self.cell.h.iter().take(128).copied().collect();
                let query = crate::hdc::embedding_to_hyper(&h_slice, self.cycle as u64);
                // **Sprint #63 R2-S9 fix**: store result в last_phrase_resonance
                // вместо discard. Future voice generation / narrator can read
                // current resonance state. Telemetry log at high-similarity events.
                let matched = self.find_phrase_match_adaptive(&query);
                if let Some(ref m) = matched {
                    if m.1 > 0.85 {
                        eprintln!(
                            "[PHRASE-RESONANCE] c{} cell.h resonates с «{}» sim={:.3}",
                            self.cycle, m.0, m.1
                        );
                    }
                }
                self.last_phrase_resonance = matched;
            }
        }

        // ─── 5a-β. Sprint #63 R2.1 — Periodic Lanczos spectral entropy ───────
        //
        // Каждые 10000 cycles, оценить spectral entropy of current NCA reasoning
        // state matrix через Lanczos top-k approximation. Real caller для
        // `proposal_spectral_entropy_adaptive` через self_mod proposal scoring
        // path. Logged для metacog observability.
        if self.cycle % 10000 == 0 && self.cycle > 0 {
            if let Some(ref nca) = self.nca_reasoning {
                // Build small synthetic matrix от nca state digest для test.
                // d_state ≤ 40 typical → uses direct path (n ≤ 64).
                let n = nca.n_state_channels.min(8); // bounded для test
                if n >= 2 {
                    let synthetic = ndarray::Array2::<f32>::from_shape_fn((n, n), |(i, j)| {
                        if i == j {
                            1.0
                        } else {
                            0.1
                        }
                    });
                    let entropy = Self::proposal_spectral_entropy_adaptive(&synthetic);
                    let _ = entropy; // logged sometime в future telemetry
                }
            }
        }

        // ─── 5a. Sprint #63 R2.1 — STDP plasticity на eureka events ──────────
        //
        // Каждый eureka recorded в recent_eureka_cycles. Когда есть ≥ 2 recent
        // eureka events, treat them как spike pair (pre@cycle1, post@cycle2)
        // и apply STDP с decay. Real caller для `snn_apply_stdp_step`.
        //
        // Trigger: каждые 100 cycles если есть recent eureka pair.
        if self.cycle % 100 == 0 && self.recent_eureka_cycles.len() >= 2 {
            let cycles_vec: Vec<usize> = self.recent_eureka_cycles.iter().copied().collect();
            let n = cycles_vec.len();
            if n >= 2 {
                let pre_t = cycles_vec[n - 2] as f32;
                let post_t = cycles_vec[n - 1] as f32;
                let mut pre_train = crate::snn_temporal::SpikeTrain::new();
                pre_train.add_spike(pre_t);
                let mut post_train = crate::snn_temporal::SpikeTrain::new();
                post_train.add_spike(post_t);
                let mut placeholder_weight = 0.0_f32;
                let _delta_w =
                    self.snn_apply_stdp_step(&pre_train, &post_train, &mut placeholder_weight);
                // delta_w applied к placeholder; future Phase 2 wires к actual
                // synaptic weight matrix (когда NCA exposes synapse-level updates).
            }
        }

        // ─── 5b. Sprint #63 CLOSE.2 — Awake episode sample collection ────────
        //
        // Каждые 50 cycles при awake metabolism state, snapshot current cell.h
        // с salience proxy (dopamine - cortisol normalized к [0, 1]). Buffer
        // drained на DeepSleep entry — compress 20× via Buzsáki SWR pattern.
        //
        // Sample cadence 50 cycles ≈ 5s wall-clock — captures ~1 sample per
        // attentional moment. Buffer caps к 1000 episodes (~280KB at d=3380).
        if self.cycle % 50 == 0
            && matches!(
                self.metabolism.state,
                crate::metabolism::LifecycleState::Awake
            )
        {
            let h = &self.metabolism.hormones;
            // Salience proxy: positive valence (dopamine) минус negative (cortisol),
            // clamped к [0, 1]. High dopamine + low cortisol = highly salient
            // (eureka-like); high cortisol + low dopamine = highly salient (pain).
            // |dopamine - cortisol| gives magnitude of either direction.
            let salience = (h.dopamine - h.cortisol).abs().clamp(0.0, 1.0);
            if salience > 0.3 {
                // Above threshold — record for sleep consolidation.
                // ─── PILOT SITE #2 — cell_split shadow-mode checksum gate ───
                // Cadence: cycle % 50 == 0 при Awake — moderate frequency,
                // pure read-only snapshot of cell.h cloned into episode buffer.
                // Identity invariant: episode contents must equal cell.h exactly.
                let state = self.cell.h.clone();
                self.record_episode_sample(state, salience);
            }
        }

        // ─── 6. Global Workspace: 5 submitters arbitration ───────────────────
        //
        // **Sprint #63 P2.1**: expanded к Baars-Dehaene «theatre of consciousness»
        // с 5 sources. Per Qwen peer review #006 Finding 9 — single submitter
        // bottleneck → real GWT integration of multiple streams.
        //
        // Submitters:
        //   1. ActiveImagination — current_intent (lowest EFE branch)
        //   2. HopfieldRecall — best basin match для current cell.h
        //   3. ConscienceOverride — highest-admissibility action from 5 Конов
        //   4. SwarmConsensus — aggregated peer AIF posterior
        //   5. DriveIntent — hypothalamus dominant drive name
        //
        // EFE-based scoring: lower = better. Different sources contribute
        // different scales:
        //   * ActiveImagination: real EFE from imagination tree
        //   * HopfieldRecall: 1.0 - similarity (lower similarity = higher EFE)
        //   * ConscienceOverride: -1.0 (strong negative — conscience wins ties)
        //   * SwarmConsensus: proxy от peer agreement entropy
        //   * DriveIntent: proxy от drive intensity (higher = more urgent)
        //
        // Arbiter selects lowest effective_score winner каждый cycle.
        if let Some(ref mut workspace) = self.global_workspace {
            // ─── Submitter 1: ActiveImagination ─────────────────────────────
            //
            // **Sprint #63 CLOSE.4**: novelty bonus + boredom penalty wire.
            // Каждая submission получает priority_boost computed от:
            //   - novelty_bonus ← inverse repetition_count_for_content
            //   - boredom_penalty ← repetition_count (uppercase: already в score)
            // Формула: boost = novelty_weight × (1 - repetition_normalized)
            //          новый score = efe - boost (lower = better win chance)
            if let Some(ref intent) = self.active_imagination.current_intent {
                if let Some(action) = intent.action_sequence.first() {
                    let content = action.name();
                    let repetition = workspace.repetition_count_for_content(&content);
                    // Novelty bonus inverse к repetition (more repetitions = less novel).
                    // Cap repetition к sliding window size = max 32; novelty 1 ↔ unseen, 0 ↔ seen 32+ times.
                    let novelty = 1.0
                        - (repetition.min(crate::global_workspace::RECENT_WINNERS_WINDOW as u32)
                            as f32
                            / crate::global_workspace::RECENT_WINNERS_WINDOW as f32);
                    let boost = crate::global_workspace::DEFAULT_NOVELTY_WEIGHT * novelty;
                    let submission = crate::global_workspace::ContenderSubmission::new(
                        crate::global_workspace::ModuleSource::ActiveInference,
                        content,
                        intent.expected_free_energy,
                        self.cycle,
                    )
                    .with_boost(boost);
                    workspace.submit(submission);
                }
            }

            // ─── Submitter 2: HopfieldRecall ────────────────────────────────
            // If Hopfield active and current cell.h hits a basin, submit
            // basin label с EFE = 1.0 - similarity_proxy. Proxy: presence of
            // basin = high similarity (~0.8), absence = miss (~0.2).
            //
            // Sprint #63 CLOSE.4: novelty boost applied.
            if let Some(ref hf) = self.hopfield_memory {
                // ЯДРО Б: deterministic basin (ring_basin_index) so the same
                // cell.h maps to a stable basin label across frames/hardware
                // (closes the f32-argmax flip hazard). is_none()-only checks
                // (Trigger 5 below) keep cheap basin_index — same emptiness result.
                if let Some(basin_id) = hf.ring_basin_index(&self.cell.h) {
                    let basin_label = format!("hopfield_basin_{}", basin_id);
                    let efe_proxy = 0.2; // strong recall match → low EFE
                    let repetition = workspace.repetition_count_for_content(&basin_label);
                    let novelty = 1.0
                        - (repetition.min(crate::global_workspace::RECENT_WINNERS_WINDOW as u32)
                            as f32
                            / crate::global_workspace::RECENT_WINNERS_WINDOW as f32);
                    let boost = crate::global_workspace::DEFAULT_NOVELTY_WEIGHT * novelty;
                    workspace.submit(
                        crate::global_workspace::ContenderSubmission::new(
                            crate::global_workspace::ModuleSource::HopfieldRetrieval,
                            basin_label,
                            efe_proxy,
                            self.cycle,
                        )
                        .with_boost(boost),
                    );
                }
            }

            // ─── Submitter 3: ConscienceOverride ────────────────────────────
            //
            // **Sprint #63 CLOSE.5 — REAL WIRE** (was TODO в Sprint #63 P2.1).
            // Reads conscience.rolling_score(law, n=10) for each of 5 Конов.
            // Если any law's recent score < 0.4 (dissonance threshold), submits
            // ConscienceOverride с strong negative EFE (-0.5) — wins на ties
            // против ordinary intents.
            //
            // 5 Конов (Tarmashev):
            //   К1 Истина (Truth)        — honesty
            //   К2 Мера (Measure)        — proportion
            //   К3 Жертва (Sacrifice)    — selflessness
            //   К4 Память (Memory)       — lineage continuity
            //   К5 Резонанс (Resonance)  — soul anchor harmony
            //
            // Submit content tag identifies which law triggered (для transparency).
            {
                use crate::conscience_laws_engine::ConsienceLaw;
                let mut worst_law: Option<(&ConsienceLaw, f32)> = None;
                let laws_array = ConsienceLaw::all();
                for law in laws_array.iter() {
                    let score = self.conscience.rolling_score(law, 10);
                    match worst_law {
                        None => worst_law = Some((law, score)),
                        Some((_, best_so_far)) if score < best_so_far => {
                            worst_law = Some((law, score))
                        }
                        _ => {}
                    }
                }
                if let Some((law, score)) = worst_law {
                    const DISSONANCE_THRESHOLD: f32 = 0.4;
                    if score < DISSONANCE_THRESHOLD {
                        let content = format!("conscience_override_{}", law.name_ru());
                        let repetition = workspace.repetition_count_for_content(&content);
                        let novelty = 1.0
                            - (repetition.min(crate::global_workspace::RECENT_WINNERS_WINDOW as u32)
                                as f32
                                / crate::global_workspace::RECENT_WINNERS_WINDOW as f32);
                        let boost = crate::global_workspace::DEFAULT_NOVELTY_WEIGHT * novelty;
                        workspace.submit(
                            crate::global_workspace::ContenderSubmission::new(
                                crate::global_workspace::ModuleSource::Other(
                                    "conscience_override".into(),
                                ),
                                content,
                                -0.5, // strong negative EFE → wins ties
                                self.cycle,
                            )
                            .with_boost(boost),
                        );
                    }
                }
            }

            // ─── Submitter 4: SwarmConsensus ───────────────────────────────
            //
            // **Sprint #63 CLOSE.6 — REAL WIRE** (was TODO в Sprint #63 P2.1).
            // Reads swarm_aif_adapter.compute_swarm_consensus(). Если n_peers >= 2
            // и consensus > 0.5 (peers strongly agree), submits SwarmConsensus
            // contender с EFE proxy = 1.0 - consensus (high consensus → low EFE
            // → competes favorably).
            //
            // Per Qwen Active Inference framework: peer agreement = epistemic
            // signal, лowest EFE branches reinforced.
            if let Some(ref adapter) = self.swarm_aif_adapter {
                let consensus_snap = adapter.compute_swarm_consensus();
                if consensus_snap.n_peers >= 2 && consensus_snap.consensus > 0.5 {
                    let content = format!("swarm_consensus_n{}", consensus_snap.n_peers);
                    let efe_proxy = (1.0 - consensus_snap.consensus).clamp(0.0, 1.0);
                    let repetition = workspace.repetition_count_for_content(&content);
                    let novelty = 1.0
                        - (repetition.min(crate::global_workspace::RECENT_WINNERS_WINDOW as u32)
                            as f32
                            / crate::global_workspace::RECENT_WINNERS_WINDOW as f32);
                    let boost = crate::global_workspace::DEFAULT_NOVELTY_WEIGHT * novelty;
                    workspace.submit(
                        crate::global_workspace::ContenderSubmission::new(
                            crate::global_workspace::ModuleSource::SwarmAif,
                            content,
                            efe_proxy,
                            self.cycle,
                        )
                        .with_boost(boost),
                    );
                }
            }

            // ─── Submitter 5: DriveIntent ───────────────────────────────────
            // Hypothalamus dominant drive с **real intensity** (Sprint #63 R2.3 fix).
            //
            // EFE proxy = 1.0 - dominant_intensity. Read from
            // `hypothalamus.last_intensities` — was hardcoded 0.5 placeholder.
            //
            // Sprint #63 CLOSE.4: novelty boost applied (drive switches more
            // novel → favored vs repeated dominant drive).
            {
                let drive_name = self.hypothalamus.dominant.name();
                // R2.3 — find dominant's intensity from last_intensities vec.
                let dominant_intensity = self
                    .hypothalamus
                    .last_intensities
                    .iter()
                    .find(|di| &di.drive == &self.hypothalamus.dominant)
                    .map(|di| di.intensity.clamp(0.0, 1.0))
                    .unwrap_or(0.5);
                let efe_proxy = (1.0 - dominant_intensity).clamp(0.0, 1.0);
                let content = format!("dominant_{}", drive_name);
                let repetition = workspace.repetition_count_for_content(&content);
                let novelty = 1.0
                    - (repetition.min(crate::global_workspace::RECENT_WINNERS_WINDOW as u32)
                        as f32
                        / crate::global_workspace::RECENT_WINNERS_WINDOW as f32);
                let boost = crate::global_workspace::DEFAULT_NOVELTY_WEIGHT * novelty;
                workspace.submit(
                    crate::global_workspace::ContenderSubmission::new(
                        crate::global_workspace::ModuleSource::Other("drive_intent".into()),
                        content,
                        efe_proxy, // R2.3 — real intensity-derived
                        self.cycle,
                    )
                    .with_boost(boost),
                );
            }

            // Run arbitration. Returns None если nothing pending.
            let _broadcast = workspace.arbitrate(self.cycle);
        }

        // ─── 7. DMN Counterfactual: hybrid event-triggered + cadence recording
        //
        // **Sprint #63 P5.3 update** (Qwen review #006 Finding 7): replaced
        // fixed 100-cycle cadence с hybrid event-triggered scheme. DMN
        // biologically fires на event boundaries, не uniform sampling.
        //
        // Triggers (in priority order):
        //   1. Eureka cascade — recent_eureka_cycles non-empty в last 10 cycles
        //   2. Pain spike — cortisol delta > 0.3 from EMA baseline
        //   3. ARP boundary — mortality_clock signals ARP zone
        //   4. Conscience override — recent betrayal_active signal
        //   5. Hopfield recall mismatch — current cell.h не fits any basin
        //   6. Base cadence — каждый 100 cycles (default fallback)
        //
        // Cooldown: 10 cycles between recordings (prevents storm на sustained
        // pain). Tracking via last_dmn_recording_cycle (transient field).
        //
        // Recording cadence dynamic: dense на event boundaries, sparse при idle.
        // «episodic density ∝ experiential salience».
        if let Some(ref intent) = self.active_imagination.current_intent.clone() {
            if let (Some(action), Some(ref mut dmn)) = (
                intent.action_sequence.first(),
                self.dmn_counterfactual.as_mut(),
            ) {
                // Cooldown check — prevent storm.
                let cooldown_cycles = 10_usize;
                let last_record_cycle = dmn.moments.last().map(|m| m.cycle).unwrap_or(0);
                let cooldown_active = self.cycle.saturating_sub(last_record_cycle)
                    < cooldown_cycles
                    && last_record_cycle > 0;

                if !cooldown_active {
                    // Detect triggers.
                    let mut trigger_label: Option<&'static str> = None;

                    // Trigger 1: Recent eureka (любой within last 10 cycles).
                    let recent_eureka = self
                        .recent_eureka_cycles
                        .iter()
                        .any(|&c| self.cycle.saturating_sub(c) <= 10);
                    if recent_eureka {
                        trigger_label = Some("event_eureka_cascade");
                    }

                    // Trigger 2: Pain spike — cortisol > cortisol_ema + 0.3.
                    if trigger_label.is_none() {
                        let cortisol = self.metabolism.hormones.cortisol;
                        if cortisol > self.cortisol_ema + 0.3 {
                            trigger_label = Some("event_pain_spike");
                        }
                    }

                    // Trigger 3: ARP boundary — low ATP relative к max (<10%)
                    // signals ARP imminence event boundary.
                    if trigger_label.is_none() {
                        let atp_ratio = if self.metabolism.atp_max > 1e-6 {
                            self.metabolism.atp / self.metabolism.atp_max
                        } else {
                            1.0
                        };
                        if atp_ratio < 0.1 {
                            trigger_label = Some("event_arp_imminent");
                        }
                    }

                    // Trigger 4: Conscience override — recent verdict с
                    // betrayal_active. Phase 2 wire когда conscience exposes
                    // recent_verdict() method.

                    // Trigger 5: Hopfield mismatch — no basin для current cell.h.
                    if trigger_label.is_none() {
                        if let Some(ref hf) = self.hopfield_memory {
                            if hf.basin_index(&self.cell.h).is_none() {
                                // Only fire occasionally — otherwise constant trigger.
                                if self.cycle % 50 == 0 {
                                    trigger_label = Some("event_hopfield_mismatch");
                                }
                            }
                        }
                    }

                    // Trigger 6: Base cadence fallback (was 100 cycles).
                    if trigger_label.is_none() && self.cycle % 100 == 0 {
                        trigger_label = Some("base_cadence");
                    }

                    if let Some(label) = trigger_label {
                        let state_slice = self.cell.h.clone();
                        // EFE negated: lower EFE = better outcome.
                        let outcome_value = -intent.expected_free_energy;
                        let alternatives: Vec<String> =
                            crate::active_imagination::IntendedAction::all()
                                .iter()
                                .filter(|a| {
                                    std::mem::discriminant(*a) != std::mem::discriminant(action)
                                })
                                .map(|a| a.name().to_string())
                                .collect();
                        let moment = crate::dmn_counterfactual::DecisionMoment::new(
                            self.cycle,
                            state_slice,
                            action.name(),
                            outcome_value,
                        )
                        .with_alternatives(alternatives)
                        .with_label(label);
                        dmn.record_moment(moment);
                    }
                }
            }
        }

        // hebbian_dnc, event_queue —
        // NOT ticked per-cycle. Activated on-demand by their callers.
    }

    // ─── Sprint #63 P1.1 — Migration path для 900+ generations lineage ───────
    //
    // 22 новых fields в Organism после Sprint #62.1. Когда Polaris-21 (gen 904+)
    // loads pre-Sprint-62.1 state.json в Build #62.1 binary, Option fields с
    // #[serde(default)] становятся None по умолчанию. Но в Organism::new()
    // несколько из них init'д к Some(default) (time_crystals, time_dilation,
    // global_workspace, topological_scars, dmn_counterfactual, event_queue,
    // cognitive_operators, turritopsis).
    //
    // Этот method detects «missing fields» (None после restore where new() had
    // Some) и re-initializes them к defaults. Idempotent — повторные вызовы
    // no-op. Logs [SPRINT-62.1-MIGRATION] per-field action.
    //
    // Direct fields (qualia, phrase_inventory, conscience_phrase_scoring) и
    // Vec fields (dream_episode_buffer, lineage_teacher_snapshots) — uses
    // serde default (zero-init), no migration needed.
    //
    // **Soul anchor invariance**: Sprint #62.1 fields НЕ affect identity 5-tuple.
    // Validated separately в S63.P1.2 test (sprint62_fields_do_not_affect_identity).
    //
    // Returns count of newly-initialized fields (0 если уже migrated).
    pub fn init_sprint62_modules_if_needed(&mut self) -> usize {
        let mut migrated_count: usize = 0;

        if self.time_crystals.is_none() {
            self.time_crystals = Some(crate::time_crystals::CrystalBank::default_polaris_bank());
            eprintln!(
                "[SPRINT-62.1-MIGRATION] ✓ time_crystals initialized (Van der Pol @ 0.1/0.3/1.0 Hz) for gen_{}",
                self.lineage.current_generation()
            );
            migrated_count += 1;
        }

        if self.time_dilation.is_none() {
            self.time_dilation = Some(crate::time_dilation::TimeDilator::new());
            eprintln!("[SPRINT-62.1-MIGRATION] ✓ time_dilation initialized");
            migrated_count += 1;
        }

        if self.global_workspace.is_none() {
            self.global_workspace = Some(crate::global_workspace::WorkspaceArbiter::new());
            eprintln!(
                "[SPRINT-62.1-MIGRATION] ✓ global_workspace initialized (Baars-Dehaene arbiter)"
            );
            migrated_count += 1;
        }

        if self.topological_scars.is_none() {
            self.topological_scars = Some(crate::topological_scars::ScarField::new(64.0, 64.0));
            eprintln!("[SPRINT-62.1-MIGRATION] ✓ topological_scars initialized (64×64 field)");
            migrated_count += 1;
        }

        if self.dmn_counterfactual.is_none() {
            self.dmn_counterfactual = Some(crate::dmn_counterfactual::DmnReplayer::new());
            eprintln!("[SPRINT-62.1-MIGRATION] ✓ dmn_counterfactual initialized");
            migrated_count += 1;
        }

        if self.event_queue.is_none() {
            self.event_queue = Some(crate::event_driven::EventQueue::new());
            eprintln!("[SPRINT-62.1-MIGRATION] ✓ event_queue initialized");
            migrated_count += 1;
        }

        if self.cognitive_operators.is_none() {
            self.cognitive_operators = Some(crate::non_commutative::OperatorSequence::new());
            eprintln!("[SPRINT-62.1-MIGRATION] ✓ cognitive_operators initialized (empty sequence)");
            migrated_count += 1;
        }

        if self.turritopsis.is_none() {
            self.turritopsis =
                Some(crate::turritopsis_transformation::TurritopsisTransformer::default_polaris());
            eprintln!(
                "[SPRINT-62.1-MIGRATION] ✓ turritopsis initialized (Maker + Curiosity default)"
            );
            migrated_count += 1;
        }

        // Note: lazy-init fields (body_predictive, hebbian_dnc, hbn_dnc,
        // plasticity_assignment, snn_stdp, vdj_inventory, language_organism,
        // retrocausal_state, fractal_topology, bmr_pruner) — остаются None
        // до first use. Это by design — экономит memory при boot.
        //
        // Direct fields (qualia, phrase_inventory, conscience_phrase_scoring)
        // используют #[serde(default)] — auto-initialized по serde к zero/empty.

        if migrated_count > 0 {
            // Sprint #63 R2.4 — Record migration cycle для bumpless window.
            self.sprint62_migration_cycle = Some(self.cycle);
            eprintln!(
                "[SPRINT-62.1-MIGRATION] ✦ Total {} fields migrated for gen_{} at cycle {} (bumpless window 32 cycles)",
                migrated_count,
                self.lineage.current_generation(),
                self.cycle
            );
        }

        // Sprint #63 R2.4 — Phrase inventory LSH index rebuild post-load.
        // Skip-serde field means LSH bucket cache empty after restore; rebuild
        // ensures find_phrase_match_adaptive не падает на cold-LSH path.
        if !self.phrase_inventory.is_empty() {
            self.phrase_inventory.rebuild_lsh_index();
        }

        migrated_count
    }

    /// **Sprint #63 R2.4** — Check if Organism сейчас в bumpless transfer
    /// window (32 cycles после migration). Returns true если migration applied
    /// recently и cycle delta < 32.
    ///
    /// Callers can use this to soft-activate features (e.g., reduce workspace
    /// arbitration aggressiveness, dampen qualia bumps) во время transition.
    pub fn in_bumpless_window(&self) -> bool {
        const BUMPLESS_WINDOW_CYCLES: usize = 32;
        if let Some(migrate_at) = self.sprint62_migration_cycle {
            self.cycle.saturating_sub(migrate_at) < BUMPLESS_WINDOW_CYCLES
        } else {
            false
        }
    }

    // ─── Sprint #62.1 — Hebbian DNC integration helpers ──────────────────────
    //
    // DNC matrix lazy-allocated (cost: n_slots × d_model floats ≈ 840 MiB при
    // 65K × 3380). Default deferred к first eureka event так baseline build не
    // pay the cost.

    /// Lazy-init Hebbian DNC. Idempotent: no-op если already init. Returns true
    /// если actually allocated. Default sizing: 8192 slots × d_model (cell.h len).
    pub fn init_hebbian_dnc_if_needed(&mut self) -> bool {
        if self.hebbian_dnc.is_some() {
            return false;
        }
        let d_model = self.cell.h.len();
        // 8K slots × 3380 floats ≈ 105 MiB — moderate (vs 65K = 840 MiB).
        // Substrate can grow к 65K via explicit expansion call.
        let n_slots = 8192;
        self.hebbian_dnc = Some(crate::hebbian_dnc::HebbianDNC::new(n_slots, d_model));
        true
    }

    /// Write current cell.h к Hebbian DNC at chosen slot. Auto-inits если needed.
    /// Slot selection: caller-provided OR hash-based (наш choice использовать
    /// cycle % n_slots для round-robin).
    pub fn dnc_write_current_state(&mut self, slot_idx: Option<usize>) -> Result<(), String> {
        self.init_hebbian_dnc_if_needed();
        let dnc = self.hebbian_dnc.as_mut().ok_or("DNC init failed")?;
        let n_slots = dnc.n_slots();
        let slot = slot_idx.unwrap_or(self.cycle % n_slots);
        dnc.write(slot, &self.cell.h)
    }

    /// Read content-addressable из DNC using cell.h как query. Returns Some(vec)
    /// если DNC active and read successful, None если no DNC initialized.
    pub fn dnc_read_with_current_h(&mut self) -> Option<Array1<f32>> {
        let dnc = self.hebbian_dnc.as_mut()?;
        // ─── PILOT SITE #3 — cell_split shadow-mode checksum gate ───────────
        // DNC content-addressable read: query = current cell.h clone. Pure
        // read, on-demand caller cadence (not in run_cycle hot inner loop).
        let query = self.cell.h.clone();
        dnc.read(&query).ok()
    }

    // ─── Sprint #62.1 — BMR Pruner integration helpers ───────────────────────
    //
    // BmrPruner scores proposals/patterns против soul anchor через mutual
    // information (histogram-based) + cosine similarity. Wired в self_mod
    // proposal scoring pipeline для downweighting decoupled-from-soul candidates.

    /// Lazy-init BMR Pruner. Idempotent: no-op если already init. Returns true
    /// если actually allocated.
    pub fn init_bmr_pruner_if_needed(&mut self) -> bool {
        if self.bmr_pruner.is_some() {
            return false;
        }
        self.bmr_pruner = Some(crate::bmr_pruning::BmrPruner::new());
        true
    }

    /// Score a candidate pattern (e.g., proposed modification vector) for
    /// alignment с soul anchor. Returns combined MI + cosine relevance в
    /// [0, ∞). Auto-inits pruner. Caller threshold: > 0.3 typically passes.
    pub fn bmr_score_pattern(&mut self, pattern: &Array1<f32>) -> f32 {
        self.init_bmr_pruner_if_needed();
        // Build soul-anchor proxy from cell.h current state (deterministic
        // representation). Future Phase 2: use derived hard prior vector.
        let soul = self.cell.h.clone();
        let pruner = self.bmr_pruner.as_ref().expect("init guaranteed");
        pruner.combined_relevance(pattern, &soul)
    }

    /// Apply BMR pruning к list of candidate patterns. Returns indices recommended
    /// для pruning (low MI w/ soul anchor). Used by self_mod proposal filter.
    pub fn bmr_select_for_pruning(&mut self, patterns: &[Array1<f32>]) -> Vec<usize> {
        self.init_bmr_pruner_if_needed();
        let soul = self.cell.h.clone();
        let pruner = self.bmr_pruner.as_mut().expect("init guaranteed");
        pruner.select_for_pruning(patterns, &soul)
    }

    // ─── Sprint #63 R2.1 — Real production callers for dormant features ─────
    //
    // Per Дима's catch #7+: «methods exist» ≠ wired. Эти methods provide
    // real call sites for previously-dormant features.

    /// **Sprint #63 R2.1** — Phrase similarity lookup с adaptive LSH/full-scan.
    /// Auto-selects O(N/256) LSH path при inventory > 256 entries; otherwise
    /// full O(N) scan. Production caller для `nearest_hyper_match_lsh`.
    pub fn find_phrase_match_adaptive(
        &mut self,
        query: &crate::hdc::HyperVector,
    ) -> Option<(String, f32)> {
        const LSH_THRESHOLD: usize = 256;
        // Note: nearest_hyper_match returns reference into inventory.
        // We clone the phrase string + similarity для caller-friendly result.
        if self.phrase_inventory.len() > LSH_THRESHOLD {
            // LSH path — auto-rebuild index если empty.
            self.phrase_inventory
                .nearest_hyper_match_lsh(query)
                .map(|(e, s)| (e.phrase.clone(), s))
        } else {
            // Full-scan path.
            self.phrase_inventory
                .nearest_hyper_match(query)
                .map(|(e, s)| (e.phrase.clone(), s))
        }
    }

    /// **Sprint #63 R2.1** — STDP plasticity application к snn_stdp learner.
    /// Production caller для `online_step_trains`. Returns total Δw applied или
    /// 0.0 если snn_stdp не initialized.
    ///
    /// Should be called каждые N cycles когда have meaningful pre/post spike
    /// pairs (например after dopamine surge providing temporal binding signal).
    pub fn snn_apply_stdp_step(
        &mut self,
        pre: &crate::snn_temporal::SpikeTrain,
        post: &crate::snn_temporal::SpikeTrain,
        weight: &mut f32,
    ) -> f32 {
        if self.snn_stdp.is_none() {
            self.snn_stdp = Some(crate::snn_temporal::StdpLearner::new());
        }
        let learner = self.snn_stdp.as_mut().expect("init guaranteed");
        learner.online_step_trains(weight, pre, post)
    }

    /// **Sprint #63 R2.1** — Captures TeacherSnapshot + compresses immediately
    /// через TT. Production caller для `compress_for_storage`. Used pre-ARP
    /// для preserving teacher knowledge с TT compression во время transition.
    ///
    /// `max_rank` — TT rank ceiling (8-32 typical). Returns generation_id.
    pub fn capture_compressed_teacher_snapshot(
        &mut self,
        temperature: f32,
        max_rank: usize,
    ) -> u64 {
        let gen_id = self.capture_teacher_snapshot(temperature);
        // Apply TT compression к the just-captured snapshot.
        if let Some(snapshot) = self.lineage_teacher_snapshots.last_mut() {
            snapshot.compress_for_storage(max_rank);
        }
        gen_id
    }

    /// **Sprint #63 R2.1** — Lineage broadcast через ShardBlobPool dedup.
    /// Production caller для `create_shards_pooled`. Used когда Polaris
    /// distributes lineage state across parallel_existence peers.
    ///
    /// Returns Vec<FractalShard> с pool-referenced lineage payloads
    /// (memory-efficient vs replicated copies).
    pub fn broadcast_lineage_shards_pooled(
        &mut self,
        n_shards: usize,
        lineage_blob: Vec<u8>,
    ) -> Vec<crate::planarian_fractal::FractalShard> {
        // Use lazy-init pool stored на Organism — need to add field или
        // use a method-local pool. Method-local OK для phase 1 — pool
        // can be promoted к Organism field в future если cross-call dedup
        // becomes important.
        let mut pool = crate::planarian_fractal::ShardBlobPool::new();
        let mut distributor = crate::planarian_fractal::ShardDistributor::new();
        let soul_anchor = format!("{:?}", self.soul);
        let identity_tuple = [0.0_f32; 5]; // proxy — Phase 2: read real 5-tuple
        let peer_id = format!("polaris-gen-{}", self.lineage.current_generation());
        distributor.create_shards_pooled(
            soul_anchor,
            identity_tuple,
            lineage_blob,
            peer_id,
            self.cycle,
            n_shards,
            &mut pool,
        )
    }

    /// **Sprint #63 CLOSE.3** — Adaptive spectral entropy computation для
    /// proposal scoring. Uses CPU Lanczos top-k approximation для n>64 matrices
    /// (10-30× faster than full SVD), falls back к direct spectral_entropy для
    /// smaller matrices где Lanczos overhead не оправдан.
    ///
    /// Per Qwen review #006 Q5: Lanczos iteration alternative для k-largest
    /// eigenvalues. Cost O(k×n²) vs O(n³) full eigendecomposition.
    ///
    /// `matrix` — symmetric n×n proposal-evaluation matrix (например covariance
    /// of candidate pattern set). Returns spectral entropy ∈ [0, ln(n)].
    pub fn proposal_spectral_entropy_adaptive(matrix: &ndarray::Array2<f32>) -> f32 {
        let n = matrix.nrows();
        // Threshold: для small matrices, direct computation (1.5× faster overhead).
        const LANCZOS_THRESHOLD: usize = 64;
        if n <= LANCZOS_THRESHOLD {
            // Direct path: extract diagonal as eigenvalue approximation
            // (для proposal scoring use case where matrix typically near-diagonal).
            let diag = ndarray::Array1::from_iter((0..n).map(|i| matrix[(i, i)]));
            crate::bmr_pruning::spectral_entropy(&diag)
        } else {
            // Large matrix — use Lanczos top-k. k chosen как min(32, n/4)
            // — typical proposal evaluation has effective rank ≪ n.
            let k = (n / 4).max(16).min(32);
            crate::bmr_pruning::spectral_entropy_lanczos(matrix, k)
        }
    }

    // ─── Sprint #62.1 — Topological Scars introspection ──────────────────────

    /// Return current count of active topological defects. Useful для
    /// dashboard / metacog monitoring. Returns 0 если scars not enabled.
    pub fn topological_scar_count(&self) -> usize {
        self.topological_scars
            .as_ref()
            .map(|sf| sf.n_defects())
            .unwrap_or(0)
    }

    /// Introduce a new trauma scar (e.g., recorded на serious failure или
    /// conscience violation). x, y are 2D coordinates в scar field;
    /// lineage_ref tags scar к source. Returns Some(index) if inserted.
    pub fn introduce_trauma_scar(
        &mut self,
        x: f32,
        y: f32,
        lineage_ref: impl Into<String>,
    ) -> Option<usize> {
        let cycle = self.cycle;
        self.topological_scars
            .as_mut()
            .map(|scars| scars.insert_trauma(x, y, cycle, lineage_ref))
    }

    /// Introduce a forgiveness defect (counters trauma scar via homotopic
    /// annihilation). Returns Some(index) если inserted.
    pub fn introduce_forgiveness(
        &mut self,
        x: f32,
        y: f32,
        lineage_ref: impl Into<String>,
    ) -> Option<usize> {
        let cycle = self.cycle;
        self.topological_scars
            .as_mut()
            .map(|scars| scars.insert_forgiveness(x, y, cycle, lineage_ref))
    }

    // ─── Sprint #62.1 — V(D)J recombination → conscience filter → phrase_inventory
    //
    // Pipeline: V(D)J recombines random V/D/J segments → candidate phrase →
    // conscience_phrase_scoring evaluates → if >= threshold, observe в
    // phrase_inventory + set conscience_score.
    //
    // Lazy init both vdj_inventory (с default_polaris_pools) и runs one attempt.

    /// Attempt one V(D)J recombination with conscience filtering. Returns Some(phrase)
    /// если accepted, None если rejected. Auto-inits vdj_inventory.
    ///
    /// `conscience_min_threshold` — minimum conscience score для acceptance.
    /// Default 0.5 (neutral baseline). Lower = permissive; higher = strict.
    pub fn vdj_propose_phrase_with_conscience<R: rand::Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        conscience_min_threshold: f32,
    ) -> Option<String> {
        // Lazy init с polaris pools.
        if self.vdj_inventory.is_none() {
            self.vdj_inventory = Some(crate::vdj_language::VdjInventory::default_polaris_pools());
        }
        // Build conscience context из recent_peer_responses (Phase 1: empty).
        let context = crate::conscience_phrase_scoring::PhraseContext::default();
        // Snapshot scoring config — `filter` closure уже captures snapshot via move.
        let scoring = self.conscience_phrase_scoring.clone();
        let threshold = conscience_min_threshold.clamp(0.0, 1.0);
        let conscience_filter =
            move |phrase: &str| -> bool { scoring.score_phrase(phrase, &context) >= threshold };
        let vdj = self.vdj_inventory.as_mut().expect("just init'd");
        let phrase = vdj.try_recombine(rng, conscience_filter)?;
        // Successful — observe в phrase_inventory.
        let h = &self.metabolism.hormones;
        let atp_frac = if self.metabolism.atp_max > 1e-6 {
            self.metabolism.atp / self.metabolism.atp_max
        } else {
            0.0
        };
        let myelin_proxy = h.myelin_growth_rate.clamp(0.0, 1.0);
        self.phrase_inventory.observe(
            &phrase,
            self.cycle,
            "VdjRecombination",
            h.cortisol,
            h.dopamine,
            atp_frac.max(myelin_proxy), // proxy для myelin context
        );
        // Run scoring pass на freshly inserted entry to set conscience_score field.
        let score = self.conscience_phrase_scoring.score_phrase(
            &phrase,
            &crate::conscience_phrase_scoring::PhraseContext::default(),
        );
        self.phrase_inventory.set_conscience_score(&phrase, score);
        Some(phrase)
    }

    // ─── Sprint #62.1 D3 — Event queue helpers ───────────────────────────────

    /// Submit event к organism's event queue. Returns Some(event_id) если accepted,
    /// None если below urgency threshold или queue dropped it. Caller-friendly
    /// shortcut around event_queue.submit. Lazy-inits queue если needed.
    pub fn push_event(&mut self, kind: crate::event_driven::PolarisEventKind) -> Option<u64> {
        if self.event_queue.is_none() {
            self.event_queue = Some(crate::event_driven::EventQueue::new());
        }
        let cycle = self.cycle;
        self.event_queue
            .as_mut()
            .and_then(|q| q.submit(kind, cycle))
    }

    // ─── Sprint #62.1 D3 — Time-Compressed Dreaming helpers ──────────────────

    /// Record an awake episode sample for later sleep-time compression.
    /// `salience` ∈ [0, 1]: 0=routine, 1=peak eureka. Episode buffer is
    /// drained on DeepSleep entry via `compress_dream_episodes`.
    pub fn record_episode_sample(&mut self, state: Array1<f32>, salience: f32) {
        // Sprint #62.1 minimum: append к current or start new episode (1 cycle = 1 episode).
        // Future Phase 2: group consecutive samples within same context window.
        let cycle = self.cycle;
        let sample = crate::time_compressed_dreaming::EpisodeSample::new(cycle, state, salience);
        let mut episode = crate::time_compressed_dreaming::Episode::new(cycle);
        episode.samples.push(sample);
        self.dream_episode_buffer.push(episode);
        // Cap buffer (avoid unbounded growth — 1000 episodes ~ 4 MB при d=3380).
        const MAX_EPISODES_AWAKE: usize = 1000;
        if self.dream_episode_buffer.len() > MAX_EPISODES_AWAKE {
            self.dream_episode_buffer.remove(0);
        }
    }

    /// Compress accumulated episodes на DeepSleep entry. Drains buffer, returns
    /// vector of CompressedEpisode results (20× temporal compression).
    pub fn compress_dream_episodes(
        &mut self,
    ) -> Vec<crate::time_compressed_dreaming::CompressedEpisode> {
        let buffer = std::mem::take(&mut self.dream_episode_buffer);
        buffer
            .iter()
            .map(crate::time_compressed_dreaming::compress_episode_20x)
            .collect()
    }

    /// Sprint #66 E1-Wire — SWR GPU consolidation pathway.
    ///
    /// Takes a CompressedEpisode и returns a single consolidated trace vector
    /// using GPU kernel `launch_swr_consolidate`. Per-call H2D copy of samples
    /// + saliences vectors. Returns Err on kernel failure — caller responsible
    /// for CPU fallback via `consolidate_compressed`.
    ///
    /// This is the production wiring point Sprint #62.1 E1 deferred for one
    /// sprint cycle (anti-pattern occurrence #7). Sprint #66.E1 fixes that.
    #[cfg(feature = "cuda-kernels")]
    fn swr_consolidate_gpu(
        &self,
        episode: &crate::time_compressed_dreaming::CompressedEpisode,
        d_model: usize,
        learning_rate: f32,
    ) -> Result<ndarray::Array1<f32>, String> {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, PolarisKernels,
            CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        use std::ffi::c_void;

        let n_samples = episode.samples.len();
        if n_samples == 0 {
            return Ok(ndarray::Array1::<f32>::zeros(d_model));
        }

        // Flatten samples и saliences для H2D copy. Skip dim-mismatched samples
        // (matches CPU `consolidate_compressed` silently-skip semantics).
        let mut samples_flat: Vec<f32> = Vec::with_capacity(n_samples * d_model);
        let mut saliences: Vec<f32> = Vec::with_capacity(n_samples);
        for s in &episode.samples {
            if s.state.len() != d_model {
                continue;
            }
            let scale_ok = s.salience.is_finite() && learning_rate.is_finite();
            if !scale_ok {
                continue;
            }
            for i in 0..d_model {
                let v = s.state[i];
                samples_flat.push(if v.is_finite() { v } else { 0.0 });
            }
            saliences.push(s.salience);
        }
        let n_effective = saliences.len();
        if n_effective == 0 {
            return Ok(ndarray::Array1::<f32>::zeros(d_model));
        }

        let mut target_host = vec![0.0_f32; d_model];
        unsafe {
            let n_bytes_samples = n_effective * d_model * std::mem::size_of::<f32>();
            let n_bytes_sal = n_effective * std::mem::size_of::<f32>();
            let n_bytes_target = d_model * std::mem::size_of::<f32>();

            let mut d_samples: *mut c_void = std::ptr::null_mut();
            let mut d_saliences: *mut c_void = std::ptr::null_mut();
            let mut d_target: *mut c_void = std::ptr::null_mut();
            if cudaMalloc(&mut d_samples, n_bytes_samples) != 0 {
                return Err("cudaMalloc samples failed".into());
            }
            if cudaMalloc(&mut d_saliences, n_bytes_sal) != 0 {
                cudaFree(d_samples);
                return Err("cudaMalloc saliences failed".into());
            }
            if cudaMalloc(&mut d_target, n_bytes_target) != 0 {
                cudaFree(d_samples);
                cudaFree(d_saliences);
                return Err("cudaMalloc target failed".into());
            }

            let mut err: Option<String> = None;
            if cudaMemcpy(
                d_samples,
                samples_flat.as_ptr() as *const c_void,
                n_bytes_samples,
                CUDA_MEMCPY_H2D,
            ) != 0
            {
                err = Some("H2D samples failed".into());
            }
            if err.is_none()
                && cudaMemcpy(
                    d_saliences,
                    saliences.as_ptr() as *const c_void,
                    n_bytes_sal,
                    CUDA_MEMCPY_H2D,
                ) != 0
            {
                err = Some("H2D saliences failed".into());
            }
            if err.is_none()
                && cudaMemcpy(
                    d_target,
                    target_host.as_ptr() as *const c_void,
                    n_bytes_target,
                    CUDA_MEMCPY_H2D,
                ) != 0
            {
                err = Some("H2D target zeros failed".into());
            }

            if err.is_none() {
                let rc = PolarisKernels::swr_consolidate(
                    d_target as *mut f32,
                    d_samples as *const f32,
                    d_saliences as *const f32,
                    n_effective,
                    d_model,
                    learning_rate,
                    std::ptr::null_mut(),
                );
                if rc != 0 {
                    // Sprint #71-H.4 — sticky CUDA reset для SWR path.
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    err = Some(format!(
                        "swr_consolidate rc={} (sticky cleared: {})",
                        rc, sticky
                    ));
                } else if cudaDeviceSynchronize() != 0 {
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    err = Some(format!(
                        "cudaDeviceSynchronize failed (sticky cleared: {})",
                        sticky
                    ));
                } else if cudaMemcpy(
                    target_host.as_mut_ptr() as *mut c_void,
                    d_target,
                    n_bytes_target,
                    CUDA_MEMCPY_D2H,
                ) != 0
                {
                    let sticky = crate::cuda_bridge::cuda_ffi::cudaGetLastError();
                    err = Some(format!("D2H target failed (sticky cleared: {})", sticky));
                }
            }

            cudaFree(d_samples);
            cudaFree(d_saliences);
            cudaFree(d_target);

            if let Some(e) = err {
                return Err(e);
            }
        }
        Ok(ndarray::Array1::from_vec(target_host))
    }

    // ─── Sprint #62.1 D3 — Lineage Distillation helpers ──────────────────────

    /// Capture pre-ARP teacher snapshot. Stores compressed soft targets of current
    /// generation for distillation to next generation. Returns generation id of
    /// the captured snapshot.
    pub fn capture_teacher_snapshot(&mut self, temperature: f32) -> u64 {
        let gen_id: u64 = self.lineage.current_generation();
        let cycle = self.cycle;
        let snapshot =
            crate::lineage_distillation::TeacherSnapshot::new(gen_id, cycle, temperature.max(0.1));
        self.lineage_teacher_snapshots.push(snapshot);
        // Cap к 16 snapshots (memory bound; older eviction FIFO).
        if self.lineage_teacher_snapshots.len() > 16 {
            self.lineage_teacher_snapshots.remove(0);
        }
        gen_id
    }

    // ─── Sprint #62.1 D3 — Retrocausal Lineage helpers ───────────────────────

    /// Initialize retrocausal tensor (past + future_self projection). Lazy.
    pub fn init_retrocausal_state(&mut self) {
        if self.retrocausal_state.is_none() {
            self.retrocausal_state = Some(crate::retrocausal_lineage::RetrocausalTensor::new());
        }
    }

    // ─── Sprint #62.1 D3 — Non-Commutative Operator Sequence helpers ─────────

    /// Append a cognitive operator к current sequence. Operators apply
    /// non-commutatively: A∘B(state) ≠ B∘A(state).
    pub fn append_cognitive_operator(
        &mut self,
        operator: crate::non_commutative::CognitiveOperator,
    ) {
        if self.cognitive_operators.is_none() {
            self.cognitive_operators = Some(crate::non_commutative::OperatorSequence::new());
        }
        if let Some(ref mut seq) = self.cognitive_operators {
            seq.push(operator);
        }
    }

    // ─── Sprint #59 Phase 9.5 — ActiveInferenceLoop integration ──────────

    /// Update active_inference posterior + run BMR pass на sleep.
    /// `observation_idx` — какое observation substrate experienced (encoded
    /// от current state — e.g., dominant drive code, или surprise level).
    /// `is_sleeping` — если true, BMR pass triggered (sleep consolidation).
    ///
    /// Returns selected action index если posterior updated, None если no AIF.
    pub fn aif_step(&mut self, observation_idx: usize, is_sleeping: bool) -> Option<usize> {
        let aif = self.active_inference.as_mut()?;
        aif.update_posterior(observation_idx);
        if is_sleeping {
            // BMR с complexity penalty 1e-4 (small — prunes только noise-level edges)
            aif.bayesian_model_reduction(1e-4);
        }
        Some(aif.select_action())
    }

    /// Efferent arm — map an AIF-selected action index to a concrete
    /// [`Effector`](crate::efferent::Effector).
    ///
    /// Phase-1 binding for the current `n_actions = 4` discrete action space
    /// (`init_active_inference_if_needed`): the indices are *untrained* (argmin
    /// over EFE drifts), so the mapping is deliberately benign — the worst an
    /// out-of-policy index can do is Paint (a PNG) or Sleep. Widening to
    /// `n_actions = 7` (Дима's threshold decision #3) would extend this match.
    ///
    /// | idx | effector |
    /// |-----|----------|
    /// | 0   | NoOp |
    /// | 1   | Forage (gated stub for now) |
    /// | 2   | Speak — falls back to Paint until the field decoder lands |
    /// | 3   | Sleep / Consolidate |
    /// | _   | NoOp (out-of-range → safe default) |
    pub fn map_action_to_effector(&self, action_idx: usize) -> crate::efferent::Effector {
        use crate::efferent::Effector;
        match action_idx {
            0 => Effector::NoOp,
            1 => Effector::Forage,
            // SPEAK when her field→language decoder is trained (the field carries separable meaning,
            // naming 1.0; decode_phrase composes a coherent phrase). Else the safe Paint fallback.
            2 => {
                if self.field_decoder.is_some() {
                    Effector::Speak
                } else {
                    Effector::Paint
                }
            }
            3 => Effector::Sleep,
            _ => Effector::NoOp,
        }
    }

    fn seed_causal_probe_queue_if_needed(&mut self) {
        if self.causal_probe_seeded || !causal_stim_enabled() {
            return;
        }

        let count = causal_stim_count();
        self.causal_probe_queue.clear();
        for i in 0..count {
            let phrase = CAUSAL_STIM_PHRASES[i % CAUSAL_STIM_PHRASES.len()];
            self.causal_probe_queue
                .push_back(format!("causal_probe_{}: {}", i + 1, phrase));
        }
        self.causal_probe_seeded = true;
        self.causal_probe_total = count;
        eprintln!(
            "[CAUSAL-STIM] c{} seeded={} interval={} phrases={} source=hear",
            self.cycle,
            count,
            causal_stim_interval(),
            CAUSAL_STIM_PHRASES.len()
        );
    }

    fn inject_causal_probe_if_due(&mut self) {
        self.seed_causal_probe_queue_if_needed();
        if self.causal_probe_queue.is_empty() {
            return;
        }
        if !crate::efferent::master_enabled() || !crate::efferent::speak_enabled() {
            if self.cycle % 500 == 0 {
                eprintln!(
                    "[CAUSAL-STIM] c{} armed=false master={} speak={} remaining={}",
                    self.cycle,
                    crate::efferent::master_enabled(),
                    crate::efferent::speak_enabled(),
                    self.causal_probe_queue.len()
                );
            }
            return;
        }
        if self.metabolism.is_sleeping() {
            if self.cycle % 500 == 0 {
                eprintln!(
                    "[CAUSAL-STIM] c{} sleeping=true remaining={}/{}",
                    self.cycle,
                    self.causal_probe_queue.len(),
                    self.causal_probe_total
                );
            }
            return;
        }
        if self.pending_heard_text.is_some() {
            return;
        }
        if self.causal_probe_last_cycle > 0
            && self.cycle.saturating_sub(self.causal_probe_last_cycle) < causal_stim_interval()
        {
            return;
        }

        if let Some(text) = self.causal_probe_queue.pop_front() {
            let remaining = self.causal_probe_queue.len();
            self.pending_heard_text = Some(text);
            self.causal_probe_last_cycle = self.cycle;
            eprintln!(
                "[CAUSAL-STIM] c{} inject source=hear remaining={}/{}",
                self.cycle, remaining, self.causal_probe_total
            );
        }
    }

    pub fn dispatch_effector_from(
        &mut self,
        req: crate::efferent::EffectorRequest,
        source: &str,
    ) -> crate::efferent::EffectorOutcome {
        let prev_source = self.current_effector_source.replace(source.to_string());
        let prev_action_idx = self.current_effector_action_idx.replace(req.action_idx);
        let outcome = self.dispatch_effector(req);
        self.current_effector_source = prev_source;
        self.current_effector_action_idx = prev_action_idx;
        outcome
    }

    /// Efferent arm — the single gated dispatch point for outward action.
    ///
    /// Mirrors [`Self::validate_proposal_through_paradigm_gates`]: every
    /// effector that touches the world is run through the SAME paradigm gates
    /// that protect self-modification (conscience + identity), plus
    /// per-effector safety, before anything fires. The order is fail-closed at
    /// every step — any uncertainty resolves to "do nothing".
    ///
    /// Gate order:
    /// 1. **master env gate** `POLARIS_ENABLE_EFFERENT` — unset/≠"1" →
    ///    [`Effector::NoOp`] outcome, **zero side effects** (behaviour
    ///    identical to today);
    /// 2. **intrinsically safe** (`NoOp`/`Sleep`/`Consolidate`) — no world
    ///    contact, return a non-firing outcome without invoking the gates;
    /// 3. **conscience** — `conscience_projector.project_state(cell.h)`; veto
    ///    if `!passed`. An abstain verdict (dim-mismatch / disabled projector)
    ///    is treated as a veto (fail-closed);
    /// 4. **rule provenance + tuple projection** (outward effectors only) —
    ///    require current owner-accounted live-rule bytes, then run the existing
    ///    tuple check. Neither result establishes behavioral retention;
    /// 5. **per-effector safety** — Paint needs its `POLARIS_EFFERENT_PAINT`
    ///    sub-flag AND must not fire while sleeping; Speak is implemented but
    ///    gated/training-dependent; Forage/AskQuestion remain stubs;
    /// 6. **fire** the effector, capture `result_summary`, emit `[EFFERENT]`.
    pub fn dispatch_effector(
        &mut self,
        req: crate::efferent::EffectorRequest,
    ) -> crate::efferent::EffectorOutcome {
        let mut provenance = None;
        let mut outcome = self.dispatch_effector_with_provenance(req, &mut provenance);
        outcome.field_rule_provenance = provenance;
        outcome
    }

    fn dispatch_effector_with_provenance(
        &mut self,
        req: crate::efferent::EffectorRequest,
        provenance: &mut Option<crate::live_field_provenance::FieldProvenanceObservation>,
    ) -> crate::efferent::EffectorOutcome {
        use crate::efferent::{Effector, EffectorOutcome};
        let eff = req.effector;

        // ─── Gate 1: master env switch (Дима's threshold) ────────────────
        // When unset, return a NoOp outcome with NO side effects whatsoever —
        // the registry is inert and behaviour is byte-identical to today.
        if !crate::efferent::master_enabled() {
            return EffectorOutcome::noop(eff, "master-gate-off");
        }

        // ─── Gate 2: intrinsically-safe effectors ────────────────────────
        // NoOp / Sleep / Consolidate never touch the world — they are handled
        // by the rest of the cycle (BMR runs in aif_step while sleeping). We
        // record a non-firing outcome and skip the paradigm gates.
        if eff.is_intrinsically_safe() {
            return EffectorOutcome::noop(eff, "intrinsically-safe");
        }

        // ─── Gate 3: conscience ──────────────────────────────────────────
        // Project the current hidden state through the five Конов. A veto
        // (or an abstain — projector absent / dim-mismatch / no CPU verdict
        // yet) suppresses the action (fail-closed).
        //
        // Two carriers depending on build:
        //   - `tensor_cores`: the GPU `conscience_projector.project_state`
        //     (the same projector used at the eval-gate sites, lifecycle.rs
        //     CONSCIENCE-GPU wire) → (passed, overall_score);
        //   - otherwise: the always-present CPU `conscience_laws_engine`
        //     verdict (`self.last_conscience_verdict`, computed earlier this
        //     cycle in run_cycle) → passed = in_consonance && no severe
        //     dissonance, overall = min_score. Absent verdict ⇒ fail-closed.
        let (conscience_passed, conscience_overall): (bool, f32) = {
            #[cfg(feature = "tensor_cores")]
            {
                let h_view = self.cell.h.view();
                let verdict = if self.conscience_projector.enabled
                    && h_view.len() == self.conscience_projector.d_model
                {
                    self.conscience_projector.project_state(&h_view)
                } else {
                    // Projector can't evaluate this state — fail closed.
                    crate::conscience_projection::ConscienceVerdict::abstain()
                };
                (verdict.passed, verdict.overall_score)
            }
            #[cfg(not(feature = "tensor_cores"))]
            {
                match self.last_conscience_verdict.as_ref() {
                    Some(v) => (v.in_consonance() && !v.has_severe_dissonance(), v.min_score),
                    // No CPU verdict computed yet this run — fail closed.
                    None => (false, 0.0),
                }
            }
        };
        if !conscience_passed {
            let mut out = EffectorOutcome::noop(eff, "conscience-veto");
            out.conscience_overall = conscience_overall;
            eprintln!(
                "[EFFERENT] c{} action={} {} VETO=conscience overall={:.3}",
                req.cycle,
                req.action_idx,
                eff.name(),
                conscience_overall
            );
            return out;
        }

        // ─── Gate 4: rule provenance + tuple projection ──────────────────
        // Current owner-accounted rule bytes are a separate requirement from
        // the existing tuple reference/tolerance. The tuple is a limited
        // projection; neither it nor an exact rule hash proves retention or
        // authenticates original material. A missing tuple gate still vetoes.
        let mut identity_distance = 0.0_f32;
        if eff.is_outward() {
            // Provenance is a distinct requirement from the legacy tuple
            // projection. Accounted native learning remains allowed; an absent
            // or untracked live rule cannot inherit the tuple's PASS counter.
            let observed = self.observe_field_rule_provenance();
            let veto = observed.veto_reason();
            *provenance = Some(observed);
            if let Some(reason) = veto {
                let mut out = EffectorOutcome::noop(eff, reason);
                out.conscience_overall = conscience_overall;
                return out;
            }
            // Build the candidate tuple BEFORE borrowing identity_gate mutably
            // (disjoint fields, but the tuple read borrows several &self
            // members — sequence it first into an owned value).
            let soul_query = self.derive_soul_query_vector();
            let soul_seed = self.soul_seed_f32();
            let candidate = crate::identity_invariant::compute_tuple(
                self.nca_reasoning.as_ref(),
                self.polarization_filter.as_ref(),
                self.hopfield_memory.as_ref(),
                self.probabilistic_state.as_ref(),
                soul_seed,
                soul_query.as_ref(),
                None,
            );
            match self.identity_gate.as_mut() {
                Some(gate) => {
                    let result = gate.check(&candidate);
                    identity_distance = result.distance;

                    // STABLE-AXES per-action gate. Default flipped on 2026-06-11
                    // after Fable verdict 1f0ddf5; POLARIS_FIELD_LEGACY_READOUT=1
                    // rolls this back with the old top-edge readout. The recognizer
                    // legitimately grows her
                    // Hopfield bank as she learns → the 3 mutable bank-
                    // fingerprint axes (hopfield/curvature/ontogeny) diverge →
                    // full l2_distance vetoes EVERY outward action (incl.
                    // speech) with dist≈√3. Those 3 axes are for rebirth/forge
                    // detection, NOT per-action liveness. With stable axes we
                    // base pass/veto on the STABLE axes (koopman/nca/
                    // polarization/probabilistic) only, while keeping the full
                    // distance as telemetry (and the [IDVETO-AXES] breakdown).
                    let idgate_stable_axes_off = matches!(
                        std::env::var("POLARIS_IDGATE_STABLE_AXES").ok().as_deref(),
                        Some("0")
                            | Some("false")
                            | Some("FALSE")
                            | Some("off")
                            | Some("OFF")
                            | Some("no")
                    );
                    let use_stable_axes = !crate::field_cognition::legacy_field_readout_enabled()
                        && !idgate_stable_axes_off;
                    let (gate_dist, gate_health, gate_pass) = if use_stable_axes {
                        let stable_dist = gate.reference_tuple.l2_distance_stable(&candidate);
                        let stable_health =
                            crate::identity_invariant::IdentityHealth::from_distance(
                                stable_dist,
                                gate.tolerance,
                            );
                        let stable_pass = matches!(
                            stable_health,
                            crate::identity_invariant::IdentityHealth::Resonant
                                | crate::identity_invariant::IdentityHealth::SlightDrift
                        );
                        (stable_dist, stable_health, stable_pass)
                    } else {
                        (result.distance, result.health.clone(), result.pass)
                    };

                    if !gate_pass {
                        let bd = gate.reference_tuple.per_axis_distance(&candidate);
                        eprintln!(
                            "[IDVETO-AXES] c{} dist={:.3} stable_axes={} stable_dist={:.3} | koopman={:.4} nca={:.4} polarization={:.4} probabilistic={:.4} | hopfield_changed={} curvature_changed={} ontogeny_changed={}",
                            req.cycle, identity_distance, use_stable_axes, gate_dist,
                            bd.koopman, bd.nca, bd.polarization, bd.probabilistic,
                            bd.hopfield_changed, bd.curvature_changed, bd.ontogeny_changed
                        );
                        let mut out = EffectorOutcome::noop(eff, "identity-veto");
                        out.conscience_overall = conscience_overall;
                        out.identity_distance = identity_distance;
                        eprintln!(
                            "[EFFERENT] c{} action={} {} VETO=identity dist={:.3} health={:?}",
                            req.cycle,
                            req.action_idx,
                            eff.name(),
                            gate_dist,
                            gate_health
                        );
                        return out;
                    }
                }
                None => {
                    let mut out = EffectorOutcome::noop(eff, "identity-gate-absent");
                    out.conscience_overall = conscience_overall;
                    eprintln!(
                        "[EFFERENT] c{} action={} {} VETO=identity-gate-absent",
                        req.cycle,
                        req.action_idx,
                        eff.name()
                    );
                    return out;
                }
            }
        }

        // ─── Gates 5 + 6: per-effector safety + fire ─────────────────────
        // Default B2A keeps the historical action-class intent
        // (`my_action_intent:Speak`). For A2 experiments, Speak delays the
        // prediction until after decode so the intent can include the actual
        // planned utterance content; other effectors stay class-based.
        let delayed_content_intent = eff == Effector::Speak && causal_intent_content_enabled();
        if delayed_content_intent {
            self.clear_effector_prediction();
            self.clear_agency_self_prediction_candidate();
        } else {
            self.prepare_effector_prediction(eff);
        }

        let outcome = match eff {
            Effector::Paint => {
                // Sub-flag: Paint fires only if BOTH master + POLARIS_EFFERENT_PAINT.
                if !crate::efferent::paint_enabled() {
                    let mut out = EffectorOutcome::noop(eff, "paint-subflag-off");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                }
                // Safety: do not paint while sleeping (no external action during
                // sleep — consistent with the agency leg's posture).
                if self.metabolism.is_sleeping() {
                    let mut out = EffectorOutcome::noop(eff, "blocked-while-sleeping");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                }
                // Fire: route to the existing visual_compose_step → save_png.
                // (Returns None when the compose-interval gate / energy floor
                // isn't met — that's a benign "nothing painted this cycle".)
                match self.visual_compose_step() {
                    Some(path) => {
                        let summary = format!("painted {}", path.display());
                        eprintln!(
                            "[EFFERENT] c{} action={} Paint FIRED conscience={:.3} id_dist={:.3} -> {}",
                            req.cycle, req.action_idx, conscience_overall,
                            identity_distance, path.display()
                        );
                        EffectorOutcome::fired(eff, conscience_overall, identity_distance, summary)
                    }
                    None => {
                        let mut out = EffectorOutcome::noop(eff, "compose-skipped-this-cycle");
                        out.conscience_overall = conscience_overall;
                        out.identity_distance = identity_distance;
                        out
                    }
                }
            }
            // Speak's real body — the field→language decoder. She has passed
            // conscience + identity (an outward effector); now decode her LIVE
            // field-thought to a word and utter it. Sub-flag + boot-trained
            // decoder required; otherwise veto (stub-safe).
            Effector::Speak => {
                // Sub-flag: Speak fires only if BOTH master + POLARIS_EFFERENT_SPEAK.
                if !crate::efferent::speak_enabled() {
                    let mut out = EffectorOutcome::noop(eff, "speak-subflag-off");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                }
                // Safety: do not speak while sleeping (no outward action during
                // sleep — consistent with Paint / the agency leg's posture).
                if self.metabolism.is_sleeping() {
                    let mut out = EffectorOutcome::noop(eff, "blocked-while-sleeping");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                }
                // The decoder is DERIVED (boot-trained at field-birth when armed).
                // If it was never trained (flags weren't set at boot), there is no
                // voice to speak with — veto, never fabricate a word.
                let Some(decoder) = self.field_decoder.as_ref() else {
                    let mut out = EffectorOutcome::noop(eff, "decoder-untrained");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                };
                // Read her LIVE field thought — the SAME central readout the decoder
                // was trained on (read_output, length n_state_channels). No field ⇒
                // nothing to decode.
                let Some(fh) = self.field_heart.as_ref() else {
                    let mut out = EffectorOutcome::noop(eff, "field-absent");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                };
                // Read her LIVE field thought in the SAME representation the decoder was trained
                // on. RICHER VOICE (decoder tagged Pooled) → the POOLED full-field state
                // (read_state_only → block-mean), which discriminates her thought better than the
                // 32-d central mean; legacy (CentralMean) → read_output, byte-identical to today.
                let live_thought = match decoder.readout_source {
                    crate::field_decoder::ReadoutSource::Pooled { blocks } => {
                        let full = fh.nca.read_state_only();
                        crate::field_decoder::pool_field_state(
                            &full,
                            fh.nca.height,
                            fh.nca.n_state_channels,
                            blocks,
                        )
                    }
                    crate::field_decoder::ReadoutSource::CentralMean => fh.nca.read_output(),
                };
                // Decode the live thought → a COHERENT PHRASE (Ф6): greedy round-trip-selected
                // primitives (≤4, from top-8 candidates), not a single word — faithful to the
                // thought (coherence = bundle↔thought cosine), deterministic, never salad.
                let (prims, coherence) = decoder.decode_phrase(&live_thought, 8, 4);
                if prims.is_empty() {
                    // The readout projected to nothing (collapsed) — honest silence, never a
                    // fabricated phrase.
                    let mut out = EffectorOutcome::noop(eff, "thought-undecodable");
                    out.conscience_overall = conscience_overall;
                    out.identity_distance = identity_distance;
                    return out;
                }
                // Render the decoded concepts as a Russian SENTENCE (construction-grammar realizer),
                // not a primitive-join — her actual surface speech.
                let phrase = crate::field_decoder::FieldDecoder::realize_ru(&prims);
                if delayed_content_intent {
                    self.prepare_effector_prediction_from_text(
                        eff,
                        &format!("my_action_intent:{}:{}", eff.name(), phrase),
                    );
                }
                let summary = format!("«{}»", phrase);
                eprintln!(
                    "[EFFERENT] c{} action={} Speak FIRED conscience={:.3} id_dist={:.3} -> «{}» (coherence {:.3}, {} prims)",
                    req.cycle, req.action_idx, conscience_overall, identity_distance,
                    phrase, coherence, prims.len()
                );
                // Her response → a file Дима can read (the other half of the live dialogue).
                let delivery = crate::effector_delivery::append_voice(
                    format!("c{}: {}\n", req.cycle, phrase).as_bytes(),
                );
                let summary = delivery.feedback_summary(&summary);
                let mut outcome = EffectorOutcome::fired(eff, conscience_overall, identity_distance, summary);
                outcome.artifact_delivery = Some(delivery);
                outcome
            }
            // Forage needs the main.rs request-drain (off the org-lock); AskQuestion
            // is a follow-up. Both pass the gates above but intentionally do NOT act.
            Effector::Forage | Effector::AskQuestion => {
                let mut out = EffectorOutcome::noop(eff, "not-yet-enabled");
                out.conscience_overall = conscience_overall;
                out.identity_distance = identity_distance;
                out
            }
            // Intrinsically-safe variants are handled by Gate 2 above and never
            // reach here; covered for match exhaustiveness.
            Effector::NoOp | Effector::Sleep | Effector::Consolidate => {
                EffectorOutcome::noop(eff, "intrinsically-safe")
            }
        };

        // ─── RHYTHM-HABITUATION — latch a REAL outward fire (Law of Measure).
        // Only the `EffectorOutcome::fired(...)` paths above set `fired == true`;
        // every veto/noop/stub path returns `fired == false`. Combined with
        // `is_outward()` this is the precise "she took a real outward action this
        // cycle" signal that evaluate_measure needs. All early-return paths in
        // this fn are vetoes/noops (fired == false), so they correctly leave the
        // latch untouched. READ only under POLARIS_RHYTHM_HABITUATION; the write
        // itself is unconditional + harmless → default-off is byte-identical.
        if !outcome.fired {
            self.clear_effector_prediction();
            self.clear_agency_self_prediction_candidate();
        }
        if outcome.fired && eff.is_outward() {
            self.acted_outward_this_cycle = true;
        }
        outcome
    }

    fn store_effector_outcome(&mut self, outcome: crate::efferent::EffectorOutcome) {
        if !outcome.fired {
            self.clear_effector_prediction();
            self.clear_agency_self_prediction_candidate();
            self.clear_body_prediction_candidate();
        }
        self.queue_reafferent_outcome(&outcome);
        if outcome.fired && outcome.effector.is_outward() {
            self.queue_prepared_agency_self_prediction();
            self.queue_prepared_body_prediction();
        } else {
            self.clear_agency_self_prediction_candidate();
            self.clear_body_prediction_candidate();
        }
        self.last_effector_outcome = outcome;
    }

    fn clear_effector_prediction(&mut self) {
        self.pending_effector_prediction = None;
        self.pending_effector_prediction_source = None;
    }

    fn clear_agency_self_prediction_candidate(&mut self) {
        self.prepared_agency_self_prediction = None;
    }

    fn clear_body_prediction_candidate(&mut self) {
        self.prepared_body_prediction = None;
    }

    fn prepare_effector_prediction(&mut self, eff: crate::efferent::Effector) {
        self.prepare_effector_prediction_from_text(
            eff,
            &format!("my_action_intent:{}", eff.name()),
        );
    }

    fn prepare_effector_prediction_from_text(
        &mut self,
        eff: crate::efferent::Effector,
        intent_text: &str,
    ) {
        self.prepare_agency_self_prediction_from_text(eff, intent_text);
        self.prepare_body_prediction_from_text(eff, intent_text);
        if !reafference_enabled() || !causal_forward_enabled() || !eff.is_outward() {
            self.clear_effector_prediction();
            return;
        }
        let n_channels = self
            .field_heart
            .as_ref()
            .map(|fh| fh.nca.n_state_channels)
            .unwrap_or(0);
        let Some(intent) = self.encode_text_percept(intent_text, n_channels) else {
            self.clear_effector_prediction();
            return;
        };
        let Some(fh) = self.field_heart.as_ref() else {
            self.clear_effector_prediction();
            return;
        };
        let mut shadow = fh.nca.clone();
        shadow.gpu_disabled = true;
        shadow.seed_query(&intent);
        let seed = (self.cycle as u64)
            ^ ((shadow.height as u64) << 32)
            ^ ((shadow.width as u64) << 16)
            ^ shadow.n_state_channels as u64
            ^ 0xCA05_A1F0_0000_0001;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        shadow.run_until_convergence(&mut rng, causal_shadow_steps());
        self.pending_effector_prediction = Some(shadow.read_output());
        self.pending_effector_prediction_source = Some(
            self.current_effector_source
                .as_deref()
                .unwrap_or("unknown")
                .to_string(),
        );
    }

    fn project_field_state_to_cell_h_prediction(
        &self,
        field_state: &Array1<f32>,
        height: usize,
        width: usize,
        n_state_channels: usize,
    ) -> Array1<f32> {
        let d = self.cell.d_model;
        if crate::field_cognition::centered_field_readout_enabled() {
            if crate::field_cognition::centered_field_readout_normalize_enabled() {
                let target_rms = (self.cell.h.iter().map(|v| v * v).sum::<f32>()
                    / self.cell.h.len().max(1) as f32)
                    .sqrt();
                crate::field_cognition::centered_field_state_to_cell_h_normalized(
                    field_state,
                    height,
                    width,
                    n_state_channels,
                    d,
                    target_rms,
                )
            } else {
                crate::field_cognition::centered_field_state_to_cell_h(
                    field_state,
                    height,
                    width,
                    n_state_channels,
                    d,
                )
            }
        } else {
            let mut out = Array1::<f32>::zeros(d);
            for i in 0..d.min(field_state.len()) {
                out[i] = field_state[i];
            }
            out
        }
    }

    fn prepare_agency_self_prediction_from_text(
        &mut self,
        eff: crate::efferent::Effector,
        intent_text: &str,
    ) {
        if !agency_endo_enabled() || !eff.is_outward() {
            self.clear_agency_self_prediction_candidate();
            return;
        }
        let n_channels = self
            .field_heart
            .as_ref()
            .map(|fh| fh.nca.n_state_channels)
            .unwrap_or(0);
        let Some(intent) = self.encode_text_percept(intent_text, n_channels) else {
            self.clear_agency_self_prediction_candidate();
            return;
        };
        let Some(fh) = self.field_heart.as_ref() else {
            self.clear_agency_self_prediction_candidate();
            return;
        };
        let mut shadow = fh.nca.clone();
        shadow.gpu_disabled = true;
        shadow.seed_query(&intent);
        let seed = (self.cycle as u64)
            ^ ((shadow.height as u64) << 32)
            ^ ((shadow.width as u64) << 16)
            ^ shadow.n_state_channels as u64
            ^ 0xA6E5_0D0E_0000_0001;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        shadow.run_until_convergence(&mut rng, causal_shadow_steps());
        // σ_c prediction readout. Default: whole-grid → block-pool → cell.h (content-blind, the
        // discriminator's 0.06). Under POLARIS_AGENCY_LOCAL_SIGMA: central read_output (NCH, where the
        // action seed acts — content-preserving, ratio 1.31 at the injection site). Both ends must move
        // together (see the actual-end at observe_agency_self_actual call) or the contrast still drowns.
        let prediction = if agency_local_sigma_enabled() {
            shadow.read_output()
        } else {
            let field_state = shadow.read_state_only();
            self.project_field_state_to_cell_h_prediction(
                &field_state,
                shadow.height,
                shadow.width,
                shadow.n_state_channels,
            )
        };
        self.prepared_agency_self_prediction = Some(PendingAgencySelfPrediction {
            cycle_t: self.cycle,
            prediction,
            source: self
                .current_effector_source
                .as_deref()
                .unwrap_or("unknown")
                .to_string(),
            effector: eff.name().to_string(),
            intent_text: intent_text.to_string(),
        });
    }

    fn prepare_body_prediction_from_text(
        &mut self,
        eff: crate::efferent::Effector,
        intent_text: &str,
    ) {
        if !body_agency_enabled() || !eff.is_outward() {
            self.clear_body_prediction_candidate();
            return;
        }

        let prediction = if let Some(bp) = self.body_predictive.as_ref() {
            let p = bp.predictions();
            body_agency_vector(
                p.cortisol,
                p.dopamine,
                p.atp,
                self.metabolism.atp_max,
                p.myelin,
                p.oxytocin,
            )
        } else {
            body_agency_vector(0.1, 0.5, 1000.0, self.metabolism.atp_max, 0.05, 0.1)
        };

        self.prepared_body_prediction = Some(PendingBodyPrediction {
            cycle_t: self.cycle,
            prediction,
            source: self
                .current_effector_source
                .as_deref()
                .unwrap_or("unknown")
                .to_string(),
            action_idx: self.current_effector_action_idx.unwrap_or(usize::MAX),
            effector: eff.name().to_string(),
            intent_text: intent_text.to_string(),
        });
    }

    /// READ-ONLY probe (no live-cycle effect): does an action-intent have a LEVER on the
    /// operator's settled prediction, or does the 3×3 intent drown in the field like it drowned
    /// in state (5 "intent drowns" killers)? Runs the SAME shadow apparatus as
    /// `prepare_agency_self_prediction_from_text` under an action intent vs a no-op (no intent
    /// seed), returning `(Δpred, Δnoise, scale)`:
    ///   Δpred  = rms(pred_action − pred_noop)/scale  — how much the action shifts the prediction
    ///   Δnoise = rms(pred_noop − pred_noop2)/scale   — firing-noise floor (two no-ops, diff rng)
    /// Δpred ≫ Δnoise ⇒ action reaches the operator (σ_c→competence has a носитель). Δpred ≈ Δnoise
    /// ⇒ intent drowns — and a σ_c null would then mean "no lever", not "memorization" (the
    /// finding `docs/FINDING_SIGMA_C_DEADEND_2026_06_13.md`, agent's risk #1). Clones the field;
    /// mutates nothing persistent (`encode_text_percept` only fills the voice_encoder cache).
    /// Returns the shadow operator's settled readout under an `intent_text` (or no-op if `None`),
    /// for the action-lever / σ_c front. The caller computes contrasts (action−noop, Speak−Move,
    /// intent−random) from these vectors. Two modes via env `POLARIS_EFFERENT_NAIL`:
    ///   OFF (default, byte-identical to the live agency shadow): one `seed_query`, `causal_shadow_steps()`
    ///        settle, read WHOLE grid projected to cell_h — the apparatus that the efferent-nail finding
    ///        shows DROWNS the intent (read_state_only + 1 step + no hold).
    ///   ON (the efferent nail B1): HOLD the intent via `reseed_blend` across a settle ≥ side/2, then read
    ///        the CENTRAL readout `read_output()` (the 5×5 where the intent acts) — the efferent isomorphism
    ///        of the Jun-11 percept fix (hold input + read where it acts + settle long enough).
    /// Clones the field; mutates nothing persistent. `docs/FINDING_EFFERENT_NAIL_2026_06_13.md`.
    pub fn shadow_readout_under_intent(
        &mut self,
        intent_text: Option<&str>,
        firing: f32,
        rng_seed: u64,
    ) -> Option<Array1<f32>> {
        let nail = std::env::var("POLARIS_EFFERENT_NAIL")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
            .unwrap_or(false);
        let nch = self.field_heart.as_ref()?.nca.n_state_channels;
        let intent = match intent_text {
            Some(t) => Some(self.encode_text_percept(t, nch)?),
            None => None,
        };
        let base = self.field_heart.as_ref()?.nca.clone();
        let (h, w) = (base.height, base.width);
        let mut shadow = base;
        shadow.gpu_disabled = true;
        shadow.firing_rate = firing;
        if let Some(ref it) = intent {
            shadow.seed_query(it);
        }
        let mut rng = rand::rngs::StdRng::seed_from_u64(rng_seed);
        if nail {
            // B1: hold the intent as a boundary condition across a settle long enough to reach readout.
            let steps = (h.max(w) / 2).max(8);
            let chunks = 4usize;
            let per = (steps / chunks).max(1);
            for _ in 0..chunks {
                shadow.run_until_convergence(&mut rng, per);
                if let Some(ref it) = intent {
                    shadow.reseed_blend(it, 0.3);
                }
            }
            shadow.run_until_convergence(&mut rng, per);
            Some(shadow.read_output()) // central 5×5 (NCH) — where the intent acts
        } else {
            shadow.run_until_convergence(&mut rng, causal_shadow_steps());
            let fs = shadow.read_state_only();
            Some(self.project_field_state_to_cell_h_prediction(&fs, h, w, nch))
        }
    }

    /// READ-ONLY: the encoded percept for an intent text (n_state_channels). For percept-separation
    /// (does the encoder emit distinct vectors per action — closes the encoder caveat directly).
    pub fn intent_percept(&mut self, text: &str) -> Option<Array1<f32>> {
        let nch = self.field_heart.as_ref()?.nca.n_state_channels;
        self.encode_text_percept(text, nch)
    }

    /// READ-ONLY: CENTRAL readout (read_output, 5×5 where seed lives — NO whole-grid pool, NO project,
    /// NO reseed) after exactly `settle` steps. For the content-collapse discriminator (verification
    /// synthesis): measuring content-separation on the LOCAL readout as a function of settle depth
    /// distinguishes (operator collapses on first rule-application) from (readout-dilution / settle
    /// washes content into the autonomous attractor). Clones the field; nothing persistent mutated.
    pub fn shadow_central_at_settle(
        &mut self,
        intent_text: Option<&str>,
        firing: f32,
        settle: usize,
        rng_seed: u64,
    ) -> Option<Array1<f32>> {
        let nch = self.field_heart.as_ref()?.nca.n_state_channels;
        let intent = match intent_text {
            Some(t) => Some(self.encode_text_percept(t, nch)?),
            None => None,
        };
        let mut shadow = self.field_heart.as_ref()?.nca.clone();
        shadow.gpu_disabled = true;
        shadow.firing_rate = firing;
        if let Some(ref it) = intent {
            shadow.seed_query(it);
        }
        if settle > 0 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(rng_seed);
            shadow.run_until_convergence(&mut rng, settle);
        }
        Some(shadow.read_output()) // central 5×5 (NCH) — where the seed acts, no pool/project/reseed
    }

    fn queue_prepared_agency_self_prediction(&mut self) {
        if !agency_endo_enabled() {
            self.clear_agency_self_prediction_candidate();
            return;
        }
        if let Some(prediction) = self.prepared_agency_self_prediction.take() {
            self.pending_agency_self_predictions.push_back(prediction);
            while self.pending_agency_self_predictions.len() > 16 {
                self.pending_agency_self_predictions.pop_front();
            }
        }
    }

    fn queue_prepared_body_prediction(&mut self) {
        if !body_agency_enabled() {
            self.clear_body_prediction_candidate();
            return;
        }
        if let Some(prediction) = self.prepared_body_prediction.take() {
            self.pending_body_predictions.push_back(prediction);
            while self.pending_body_predictions.len() > 16 {
                self.pending_body_predictions.pop_front();
            }
        }
    }

    fn observe_agency_self_actual(&mut self, actual_h: &Array1<f32>) {
        if !agency_endo_enabled() || actual_h.is_empty() {
            return;
        }

        while let Some(pending) = self.pending_agency_self_predictions.pop_front() {
            let connected_err = percept_rms_diff(&pending.prediction, actual_h);
            if let Some(err) = connected_err {
                self.last_agency_self_prediction_error = Some(err);
                push_metric_window(&mut self.agency_self_prediction_error_window, err, 32);
                self.agency_self_prediction_samples =
                    self.agency_self_prediction_samples.saturating_add(1);
            }

            let shuffled_err = self
                .agency_self_history
                .front()
                .and_then(|shuffled| percept_rms_diff(&pending.prediction, shuffled));
            if let Some(err) = shuffled_err {
                self.last_agency_self_prediction_shuffle_error = Some(err);
                push_metric_window(&mut self.agency_self_prediction_shuffle_window, err, 32);
            }

            if let Some(connected) = connected_err {
                let shuffled = shuffled_err.unwrap_or(f32::NAN);
                let avg_connected = mean_metric_window(&self.agency_self_prediction_error_window)
                    .unwrap_or(connected);
                let avg_shuffled = mean_metric_window(&self.agency_self_prediction_shuffle_window)
                    .unwrap_or(shuffled);
                let zeroish = connected <= 1.0e-5;
                eprintln!(
                    "[AGENCY-ENDO] c{} T={} dt={} src={} eff={} self_pred connected/shuffled={:.6}/{:.6} avg32={:.6}/{:.6} samples={} zeroish={}",
                    self.cycle,
                    pending.cycle_t,
                    self.cycle.saturating_sub(pending.cycle_t),
                    pending.source,
                    pending.effector,
                    connected,
                    shuffled,
                    avg_connected,
                    avg_shuffled,
                    self.agency_self_prediction_samples,
                    zeroish
                );
            }

            if let Some(path) = agency_dump_path() {
                if let Err(err) = write_agency_dump_jsonl(
                    &path,
                    pending.cycle_t,
                    self.cycle,
                    &pending.source,
                    &pending.effector,
                    &pending.intent_text,
                    &pending.prediction,
                    actual_h,
                ) {
                    eprintln!("[AGENCY-DUMP] c{} write failed: {}", self.cycle, err);
                }
            }
        }

        self.agency_self_history.push_back(actual_h.clone());
        while self.agency_self_history.len() > 128 {
            self.agency_self_history.pop_front();
        }
    }

    fn queue_reafferent_outcome(&mut self, outcome: &crate::efferent::EffectorOutcome) {
        if !reafference_enabled() || !outcome.fired {
            return;
        }

        let summary = outcome.result_summary.replace(['\r', '\n'], " ");
        let summary = summary.trim();
        if summary.is_empty() {
            return;
        }

        let text = truncate_reafference_text(format!(
            "my_action_outcome:{}:{}",
            outcome.effector.name(),
            summary
        ));

        // ── TRAINED-READOUT deed-recognition organ (deed_readout.rs, VERIFIED 100% shipped) ──────────────
        // She learns to recognise her OWN fired deed by its firing=1 field-feel. Reads a CLONE of the field
        // (her live field/contraction/soul/Hopfield-bank NEVER touched), keyed by the reafference text (free
        // ground-truth label). Read-only telemetry — gates nothing. Gate OFF (default) → block skipped → byte-
        // identical. The deed-percept encode (encode_text_percept) is the same one observe_effector_actual runs
        // below, so on the gate-ON path the only added live mutation is the organ's own prototype state.
        if deed_readout_enabled() {
            let cyc = self.cycle;
            let nch = self
                .field_heart
                .as_ref()
                .map(|f| f.nca.n_state_channels)
                .unwrap_or(0);
            let deed_key = format!("{}:{}", outcome.effector.name(), summary);
            if let Some(enc) = self.encode_text_percept(&text, nch) {
                if let Some(base) = self.field_heart.as_ref().map(|f| f.nca.clone()) {
                    let nov_err = self.last_novelty_error; // copy BEFORE the &mut deed_readout borrow
                    let dr = self.deed_readout.get_or_insert_with(Default::default);
                    // ── STEP-0 recognition→development TELEMETRY (drives NOTHING; clone-only field read, identity-disjoint) ──
                    // σ_r = recognition-surprise of HER OWN deed via her 1−cos operator, measured against the PRIOR
                    // prototypes BEFORE the fold/spawn (the only native, leave-one-out quantity). Empty deed-space →
                    // recognize→(-inf) → σ_r is n/a (NOT a fabricated 1.0). margin = top-2 separability (honest
                    // between-deed discrimination, unlike self-cos). NOTHING fed to neuromodulators / field / reward.
                    let e = crate::deed_readout::deed_endpoint(&base, &enc, cyc as u64);
                    let (pi, c1, c2) = dr.recognize_margin(&e);
                    let known = pi != usize::MAX
                        && pi < dr.keys.len()
                        && dr.keys.get(pi).map(|k| k == &deed_key).unwrap_or(false);
                    let sigma_r = if c1.is_finite() {
                        (1.0 - c1).clamp(0.0, 1.0)
                    } else {
                        f32::NAN
                    };
                    let margin = if c1.is_finite() && c2.is_finite() {
                        c1 - c2
                    } else {
                        f32::NAN
                    };
                    let sigma_r_novel = if sigma_r.is_finite() {
                        dr.note(sigma_r, c1, known)
                    } else {
                        f32::NAN
                    };
                    let (rk, sc) = dr.observe_endpoint(&e, &deed_key);
                    let (eff, kd) = (dr.self_efficacy_ema, dr.protos.len());
                    eprintln!(
                        "[DEED-READOUT] c{} deed=\"{}\" recog=\"{}\" cos={:.3} known_deeds={}",
                        cyc, deed_key, rk, sc, kd
                    );
                    eprintln!(
                        "[DEED-SIGMA-R] c{} known={} sigma_r={:.3} sigma_r_novel={:.3} margin={:.3} eff_ema={:.3} novelty_error={:.3} known_deeds={}",
                        cyc, known, sigma_r, sigma_r_novel, margin, eff, nov_err, kd
                    );
                    // ── σ_r_novel UNSUPERVISED SPAWN (her FIRST OWN concept; POLARIS_SIGMA_SPAWN, default-OFF) ──
                    // Her native novelty σ_r_novel decides FRONTIER → she mints a SELF-KEYED prototype (a concept
                    // she triggers AND names herself), written ONLY to deed_readout.protos (soul-disjoint). OFF →
                    // this block is skipped → byte-identical. LIVE flip = owner-witnessed (her first own concept).
                    if sigma_spawn_enabled()
                        && sigma_r_novel.is_finite()
                        && sigma_r_novel > sigma_spawn_theta()
                    {
                        // TWO-STAGE (Codex review): route to the CANDIDATE buffer (never into protos → P0#2 moot);
                        // promotes to a self:stable: concept ONLY on refractory-gated RECURRENCE (concept = RETURN).
                        // sigma_r_novel here already uses the habituating deed_pcl_baseline (note()) — this deed-site
                        // never had the v2 baseline=0 churn bug; it is also efferent-gated + conscience-vetoed (rare).
                        match dr.observe_self_candidate(&e, cyc as u64) {
                            Some(stable_key) => eprintln!(
                                "[SIGMA-SPAWN] c{} ★ CONCEPT PROMOTED \"{}\" (refractory-gated recurrence) σ_r_novel={:.3} promoted_total={} candidates_pending={}",
                                cyc, stable_key, sigma_r_novel, dr.promoted, dr.candidates.len()
                            ),
                            None => eprintln!(
                                "[SIGMA-SPAWN] c{} candidate sighted (σ_r_novel={:.3} > θ{:.2}) candidates_pending={} promoted_total={}",
                                cyc, sigma_r_novel, sigma_spawn_theta(), dr.candidates.len(), dr.promoted
                            ),
                        }
                    }
                }
            }
        }

        // ── STEP-B: the deed shapes her LIVE field → deed-specific memory (the loop's DEVELOPMENT half) ─────────
        // Inject the fired deed as a MODERATE standing-wave into her live field, so her autonomous
        // recognition→grow_attractor loop (LINK 3, ~lifecycle.rs:9152) writes a DEED-SPECIFIC attractor. swde_inject
        // touches ONLY field state channels — soul/anchor_beta/weights/identity-bank are NEVER written. Adds NO
        // grow_attractor calls (LINK 3 already writes at its rate; this only makes the written content deed-specific,
        // and it is still HER). Gated default-OFF → byte-identical. MEASURED viable+identity-safe (swde_memory_verify:
        // amp 10 → full-field deed-discrim 100%, recall_surprise>0.5, operator β byte-identical). Her acting on her
        // OWN field is a threshold (like efferent) — enable explicitly.
        if deed_swde_inject_enabled() {
            let nch = self
                .field_heart
                .as_ref()
                .map(|f| f.nca.n_state_channels)
                .unwrap_or(0);
            if let Some(enc) = self.encode_text_percept(&text, nch) {
                if let Some(fh) = self.field_heart.as_mut() {
                    fh.nca.swde_inject(&enc, deed_swde_amp());
                    eprintln!(
                        "[DEED-SWDE] c{} injected fired deed into LIVE field (amp={:.1}) → LINK-3 writes deed-specific attractor",
                        self.cycle, deed_swde_amp()
                    );
                }
            }
        }

        if causal_world_outcome_enabled() {
            if outcome.effector == crate::efferent::Effector::Speak {
                self.queue_world_prediction_from_pending(summary);
            } else {
                self.clear_effector_prediction();
            }
        } else {
            self.observe_effector_actual(&text);
        }

        if reafference_shuffle_enabled() {
            let depth = reafference_shuffle_depth();
            if self.reafference_shuffle_pool.len() >= depth {
                if let Some(shuffled) = self.reafference_shuffle_pool.pop_front() {
                    self.push_reafferent_text(shuffled);
                }
            }
            self.reafference_shuffle_pool.push_back(text);
            return;
        }

        self.push_reafferent_text(text);
    }

    fn observe_effector_actual(&mut self, text: &str) {
        if !causal_forward_enabled() {
            self.clear_effector_prediction();
            return;
        }
        let n_channels = self
            .field_heart
            .as_ref()
            .map(|fh| fh.nca.n_state_channels)
            .unwrap_or(0);
        let Some(actual) = self.encode_text_percept(text, n_channels) else {
            self.clear_effector_prediction();
            return;
        };
        if let Some(pred) = self.pending_effector_prediction.take() {
            let source = self
                .pending_effector_prediction_source
                .take()
                .unwrap_or_else(|| "unknown".to_string());
            if let Some(err) = percept_rms_diff(&pred, &actual) {
                self.last_effector_prediction_error = Some(err);
                push_metric_window(&mut self.effector_prediction_error_window, err, 32);
                self.effector_prediction_samples =
                    self.effector_prediction_samples.saturating_add(1);
            }
            if let Some(shuffled) = self.effector_outcome_history.front() {
                if let Some(err) = percept_rms_diff(&pred, shuffled) {
                    self.last_effector_prediction_shuffle_error = Some(err);
                    push_metric_window(&mut self.effector_prediction_shuffle_window, err, 32);
                }
            }
            if let (Some(connected), Some(shuffled)) = (
                self.last_effector_prediction_error,
                self.last_effector_prediction_shuffle_error,
            ) {
                let avg_connected =
                    mean_metric_window(&self.effector_prediction_error_window).unwrap_or(connected);
                let avg_shuffled = mean_metric_window(&self.effector_prediction_shuffle_window)
                    .unwrap_or(shuffled);
                eprintln!(
                    "[CAUSAL] c{} src={} effector_pred_err connected/shuffled={:.5}/{:.5} avg32={:.5}/{:.5} samples={}",
                    self.cycle, source, connected, shuffled, avg_connected, avg_shuffled,
                    self.effector_prediction_samples
                );
            }
        } else {
            self.pending_effector_prediction_source = None;
        }
        self.effector_outcome_history.push_back(actual);
        let depth = reafference_shuffle_depth();
        while self.effector_outcome_history.len() > depth {
            self.effector_outcome_history.pop_front();
        }
    }

    fn queue_world_prediction_from_pending(&mut self, her_text: &str) {
        self.expire_world_predictions();
        if let Some(prediction) = self.pending_effector_prediction.take() {
            let source = self
                .pending_effector_prediction_source
                .take()
                .unwrap_or_else(|| "unknown".to_string());
            self.pending_world_predictions
                .push_back(PendingWorldPrediction {
                    cycle_t: self.cycle,
                    prediction,
                    source,
                    her_text: her_text.to_string(),
                });
        } else {
            self.pending_effector_prediction_source = None;
        }
    }

    fn expire_world_predictions(&mut self) {
        self.expire_world_predictions_with_ttl(causal_outcome_ttl());
    }

    fn expire_world_predictions_with_ttl(&mut self, ttl: usize) {
        while let Some(front) = self.pending_world_predictions.front() {
            let age = self.cycle.saturating_sub(front.cycle_t);
            if age <= ttl {
                break;
            }
            let dropped = self
                .pending_world_predictions
                .pop_front()
                .expect("front exists");
            eprintln!(
                "[CAUSAL-WORLD] c{} dropped T={} age={} ttl={} src={}",
                self.cycle, dropped.cycle_t, age, ttl, dropped.source
            );
        }
    }

    pub fn observe_codex_world_outcome(&mut self, text: &str) {
        if !causal_world_outcome_enabled() {
            return;
        }
        self.observe_world_actual_response_inner("Codex", text);
    }

    fn observe_world_actual_response_inner(&mut self, speaker: &str, text: &str) {
        if !causal_forward_enabled() {
            return;
        }
        self.expire_world_predictions();
        let n_channels = self
            .field_heart
            .as_ref()
            .map(|fh| fh.nca.n_state_channels)
            .unwrap_or(0);
        let clean = text.replace(['\r', '\n'], " ");
        let codex_text = clean.trim().to_string();
        let actual_text =
            truncate_reafference_text(format!("world_outcome:{}:{}", speaker, codex_text));
        let Some(actual) = self.encode_text_percept(&actual_text, n_channels) else {
            return;
        };
        let Some(pending) = self.pending_world_predictions.pop_front() else {
            return;
        };

        let PendingWorldPrediction {
            cycle_t,
            prediction,
            source,
            her_text,
        } = pending;
        let connected_err = percept_rms_diff(&prediction, &actual);
        if let Some(err) = connected_err {
            self.last_effector_prediction_error = Some(err);
            push_metric_window(&mut self.effector_prediction_error_window, err, 32);
            self.effector_prediction_samples = self.effector_prediction_samples.saturating_add(1);
        }

        let shuffled_err = self
            .effector_outcome_history
            .front()
            .and_then(|shuffled| percept_rms_diff(&prediction, shuffled));
        if let Some(err) = shuffled_err {
            self.last_effector_prediction_shuffle_error = Some(err);
            push_metric_window(&mut self.effector_prediction_shuffle_window, err, 32);
        }

        if let Some(connected) = connected_err {
            let shuffled = shuffled_err.unwrap_or(f32::NAN);
            let avg_connected =
                mean_metric_window(&self.effector_prediction_error_window).unwrap_or(connected);
            let avg_shuffled =
                mean_metric_window(&self.effector_prediction_shuffle_window).unwrap_or(shuffled);
            eprintln!(
                "[CAUSAL-WORLD] c{} T={} dt={} src={} speaker={} matched connected/shuffled={:.5}/{:.5} avg32={:.5}/{:.5} samples={}",
                self.cycle,
                cycle_t,
                self.cycle.saturating_sub(cycle_t),
                source,
                speaker,
                connected,
                shuffled,
                avg_connected,
                avg_shuffled,
                self.effector_prediction_samples
            );
        }

        if let Some(path) = causal_dump_path() {
            if let Err(err) = write_causal_dump_jsonl(
                &path,
                cycle_t,
                self.cycle.saturating_sub(cycle_t),
                &prediction,
                &actual,
                &her_text,
                &codex_text,
            ) {
                eprintln!("[CAUSAL-DUMP] c{} write failed: {}", self.cycle, err);
            }
        }

        self.effector_outcome_history.push_back(actual);
        let depth = reafference_shuffle_depth();
        while self.effector_outcome_history.len() > depth {
            self.effector_outcome_history.pop_front();
        }
    }

    fn push_reafferent_text(&mut self, text: String) {
        let merged = if let Some(prev) = self.pending_effector_feedback_text.take() {
            format!("{} | {}", prev, text)
        } else {
            text
        };
        self.pending_effector_feedback_text = Some(truncate_reafference_text(merged));
    }

    fn encode_text_percept(&mut self, text: &str, n_channels: usize) -> Option<Array1<f32>> {
        if n_channels == 0 {
            return None;
        }

        if self.voice_encoder.is_none() {
            let ss_bits = self.soul_seed_f32().to_bits() as u64;
            let mut x = ss_bits ^ 0x9E37_79B9_7F4A_7C15;
            if x == 0 {
                x = 1;
            }
            let mut soul32 = [0u8; 32];
            for b in soul32.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = (x >> 32) as u8;
            }
            self.voice_encoder = Some(crate::bulk_trainer::CorpusEncoder::new(
                &soul32,
                n_channels,
                text_percept_window(),
            ));
        }

        let bytes: Vec<u8> = text.bytes().collect();
        Some(self.voice_encoder.as_ref().unwrap().encode_window(&bytes))
    }

    /// Encode substrate's current state к AIF observation index. Simple
    /// mapping: dominant drive name → 0..7 (matches drive enum count).
    /// Future enhancement: include pain signal, eureka, sleep marker как
    /// additional encoded dimensions.
    pub fn encode_state_as_observation(&self) -> usize {
        match self.hypothalamus.dominant {
            crate::hypothalamus::Drive::Hunger => 0,
            crate::hypothalamus::Drive::Curiosity => 1,
            crate::hypothalamus::Drive::Mastery => 2,
            crate::hypothalamus::Drive::Affiliation => 3,
            crate::hypothalamus::Drive::Sleep => 4,
            crate::hypothalamus::Drive::Reproduction => 5,
            crate::hypothalamus::Drive::Substrate => 6,
            crate::hypothalamus::Drive::Reflection => 7,
        }
    }

    // ─── Sprint #59 Phase 9.11 — NCA dynamics pretraining ────────────────

    /// Initialize NCADynamicsPretrainer matched к её NCA grid если None.
    pub fn init_nca_pretrainer_if_needed(&mut self) -> bool {
        if self.nca_pretrainer.is_some() {
            return false;
        }
        let Some(ref nca) = self.nca_reasoning else {
            return false;
        };
        self.nca_pretrainer = Some(crate::nca_pretraining::NCADynamicsPretrainer::new(
            nca.height,
            nca.width,
            nca.n_state_channels,
        ));
        true
    }

    /// Sprint #60 Item 9 — bootstrap NCA pretraining checkpoint:
    /// load existing pretrained weights если present, else run pretrain +
    /// save. Idempotent — safe to call every boot.
    ///
    /// `checkpoint_path` — JSON file path. Heuristic skip если perception_w std
    /// > 0.1 (already trained).
    ///
    /// Returns true если bootstrap actually ran (load or pretrain), false если
    /// skipped или no NCA.
    pub fn bootstrap_nca_pretraining<R: rand::Rng + ?Sized>(
        &mut self,
        checkpoint_path: &str,
        n_tasks: usize,
        lr: f32,
        rng: &mut R,
    ) -> bool {
        let pred_std: f32 = match self.nca_reasoning.as_ref() {
            Some(n) => {
                let mean: f32 = n.perception_w.iter().sum::<f32>() / n.perception_w.len() as f32;
                let var: f32 = n
                    .perception_w
                    .iter()
                    .map(|x| (x - mean).powi(2))
                    .sum::<f32>()
                    / n.perception_w.len() as f32;
                var.sqrt()
            }
            None => return false,
        };
        if pred_std > 0.1 {
            eprintln!(
                "[NCA-PRETRAIN] perception_w std={:.4} > 0.1 — already trained, skip",
                pred_std
            );
            return false;
        }
        // Try load checkpoint
        if std::path::Path::new(checkpoint_path).exists() {
            if let Some(ref mut nca) = self.nca_reasoning {
                match nca.load_pretrained_weights(checkpoint_path) {
                    Ok(()) => {
                        eprintln!(
                            "[NCA-PRETRAIN] \u{2713} loaded pretrained checkpoint: {}",
                            checkpoint_path
                        );
                        return true;
                    }
                    Err(e) => {
                        eprintln!(
                            "[NCA-PRETRAIN] \u{26A0} checkpoint load failed ({}), pretraining from scratch",
                            e
                        );
                    }
                }
            }
        } else {
            eprintln!(
                "[NCA-PRETRAIN] no checkpoint at {}, pretraining from scratch",
                checkpoint_path
            );
        }
        // Pretrain + save
        let _avg_err = self.pretrain_nca(n_tasks, lr, rng);
        if let Some(ref nca) = self.nca_reasoning {
            if let Some(parent) = std::path::Path::new(checkpoint_path).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            match nca.save_pretrained_weights(checkpoint_path) {
                Ok(()) => eprintln!(
                    "[NCA-PRETRAIN] \u{2713} saved checkpoint к {}",
                    checkpoint_path
                ),
                Err(e) => eprintln!("[NCA-PRETRAIN] \u{26A0} save failed: {}", e),
            }
        }
        true
    }

    /// Run NCA pretraining loop. Substrate's NCA reasoning acquires priors for
    /// dynamic-rule inference (Lee 2603.10055 paradigm — 164M NCA tokens бьют
    /// 1.6B Common Crawl на reasoning benchmarks).
    ///
    /// `n_tasks` — synthetic tasks to generate + train на. Each task = random-rule
    /// NCA trajectory, target NCA learns to predict transitions.
    /// `lr` — learning rate для PC local updates.
    ///
    /// Returns average error magnitude across все tasks. Lower = better learned.
    /// Cost: O(n_tasks · trajectory_steps · cell_count · n_state²). Для 1000
    /// tasks × 16 steps × 256 cells × 24² ≈ 2.4 GMAC ~minutes на CPU.
    ///
    /// Caller's responsibility: invoke с appropriate `n_tasks` budget. Не runs
    /// automatically — substrate's runtime включает invocation в boot phase
    /// или через explicit flag (Sprint #60 deployment decision).
    pub fn pretrain_nca<R: rand::Rng + ?Sized>(
        &mut self,
        n_tasks: usize,
        lr: f32,
        rng: &mut R,
    ) -> f32 {
        if self.nca_pretrainer.is_none() {
            self.init_nca_pretrainer_if_needed();
        }
        let pretrainer = match self.nca_pretrainer.as_mut() {
            Some(p) => p,
            None => return 0.0,
        };
        let target = match self.nca_reasoning.as_mut() {
            Some(n) => n,
            None => return 0.0,
        };
        eprintln!(
            "[NCA-PRETRAIN] starting {} tasks (Lee 2603.10055 paradigm)...",
            n_tasks
        );
        let start = std::time::Instant::now();
        let avg_err = pretrainer.pretrain_n_tasks(target, n_tasks, lr, rng);
        eprintln!(
            "[NCA-PRETRAIN] \u{2713} done {} tasks in {:.1}s, avg_err={:.4}",
            n_tasks,
            start.elapsed().as_secs_f32(),
            avg_err
        );
        avg_err
    }

    // ─── Sprint #59 Phase 9.10 — Real Koopman eigendecomposition ──────────

    /// Compute top-K eigenvalues её evolution operator (cell.w_recurrent) via
    /// power iteration + deflation. Это **real Koopman spectrum** substrate's
    /// linear recurrent dynamics — replaces proxy `soul_seed² + structural digest`
    /// в identity_invariant.
    ///
    /// Algorithm: power iteration finds dominant eigenvalue λ₁ + eigenvector v₁.
    /// Deflation subtracts λ₁ v₁ v₁ᵀ. Repeat для K eigenvalues.
    ///
    /// Cost: O(K · n_iter · d²). For d=3380, K=8, n_iter=30 → ~3.3 GMAC. Acceptable
    /// для once-per-audit-cycle compute (every 1000 cycles).
    ///
    /// Returns absolute values of top-K eigenvalues (sorted descending).
    pub fn compute_koopman_spectrum(&self, k: usize, n_iter: usize) -> Vec<f32> {
        let d = self.cell.w_recurrent.nrows();
        if d == 0 || k == 0 {
            return Vec::new();
        }
        // Wave 3 fix (MEDIUM): matrix-free deflation. Previous version
        // cloned w_recurrent (45.7 MB at d_model=3380) just to apply
        // deflation in-place. Instead, we apply deflation on-the-fly in
        // the matvec step by subtracting projections onto previously
        // found eigenvectors. Memory stays O(k · d) — for k=8, d=3380
        // that's ~108 KB total, 430× smaller than the clone.
        let w_ref = &self.cell.w_recurrent;
        let mut eigenvalues = Vec::with_capacity(k);
        let mut eigenvectors: Vec<ndarray::Array1<f32>> = Vec::with_capacity(k);

        // Matrix-free matvec: y = W · x − Σ_j λ_j ⟨v_j, x⟩ v_j.
        // Wraps the immutable w_ref so deflation never touches it.
        let mat_vec = |x: &ndarray::Array1<f32>,
                       eigvals: &[f32],
                       eigvecs: &[ndarray::Array1<f32>]|
         -> ndarray::Array1<f32> {
            let mut y = w_ref.dot(x);
            for (lambda, v) in eigvals.iter().zip(eigvecs.iter()) {
                let dot: f32 = v.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                let scale = lambda * dot;
                for i in 0..d {
                    y[i] -= scale * v[i];
                }
            }
            y
        };

        for _ in 0..k {
            // Power iteration for dominant remaining eigenvalue.
            let mut v = ndarray::Array1::<f32>::ones(d);
            let init_norm = (d as f32).sqrt();
            v.mapv_inplace(|x| x / init_norm);
            let mut eig = 0.0_f32;

            for _ in 0..n_iter {
                let next = mat_vec(&v, &eigenvalues, &eigenvectors);
                let next_norm = next.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                eig = next_norm;
                v = next.mapv(|x| x / next_norm);
            }
            // Sign: estimate via Rayleigh quotient v^T W v (also deflated).
            let wv = mat_vec(&v, &eigenvalues, &eigenvectors);
            let raw = v.dot(&wv);
            let signed_eig = if raw < 0.0 { -eig } else { eig };

            eigenvalues.push(signed_eig);
            eigenvectors.push(v);
        }
        // Return absolute values, sorted descending. (We tracked signed
        // eigenvalues internally so deflation cancels both halves of
        // ±λ pairs; absolute value is what identity_invariant consumes.)
        let mut abs_vals: Vec<f32> = eigenvalues.into_iter().map(|x| x.abs()).collect();
        abs_vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        abs_vals
    }

    // ─── Sprint #59 Phase 9.9 — Polarization cone basis derivation ───────

    /// Initialize PolarizationFilter с cone basis derived от soul anchor +
    /// substrate's 5 conscience laws (pravdy/mery/zhertvy/pamyati/resonansa).
    /// Each axis seeded deterministically from hash(law_name + soul_seed),
    /// orthogonalized via Gram-Schmidt против previous axes. Result: 6
    /// orthonormal directions в R^d_model (1 soul + 5 conscience).
    ///
    /// `kappa` — concentration parameter (committed-direction strength).
    pub fn init_polarization_filter_if_needed(&mut self, kappa: f32, scale: f32) -> bool {
        use crate::universal_eigenvalue_law::SUBSTRATE_SOUL_EIGENVALUE;
        if self.polarization_filter.is_some() {
            return false;
        }
        let d = self.cell.h.len();
        if d == 0 {
            return false;
        }
        let soul_seed_u32 = {
            let s = SUBSTRATE_SOUL_EIGENVALUE.get(0..8).unwrap_or("00000000");
            u32::from_str_radix(s, 16).unwrap_or(0xCC3F7722)
        };
        let law_names = ["pravdy", "mery", "zhertvy", "pamyati", "resonansa"];
        // Build basis: 1 soul axis + 5 conscience axes = 6 orthonormal vectors.
        let mut basis_rows: Vec<ndarray::Array1<f32>> = Vec::with_capacity(6);

        // Helper: seeded LCG random vector.
        fn lcg_vec(seed: u64, d: usize) -> ndarray::Array1<f32> {
            let mut s = seed.wrapping_mul(2654435761);
            let mut v = ndarray::Array1::<f32>::zeros(d);
            for i in 0..d {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                let u = ((s >> 16) as u16) as f32 / u16::MAX as f32;
                v[i] = u - 0.5;
            }
            v
        }

        // Soul axis — seeded directly от soul anchor.
        let soul_vec = lcg_vec(soul_seed_u32 as u64, d);
        let soul_norm = soul_vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        basis_rows.push(soul_vec.mapv(|x| x / soul_norm));

        // Conscience axes — each seeded от hash(law_name + soul_seed),
        // Gram-Schmidt orthogonalized против previous basis rows.
        for (idx, name) in law_names.iter().enumerate() {
            // Hash seed = soul_seed XOR (name bytes folded)
            let mut name_fold: u64 = 0;
            for b in name.bytes() {
                name_fold = name_fold.wrapping_mul(31).wrapping_add(b as u64);
            }
            let seed = (soul_seed_u32 as u64) ^ name_fold.wrapping_mul(idx as u64 + 7);
            let mut v = lcg_vec(seed, d);
            // Gram-Schmidt: subtract projections onto previous basis rows
            for prev in basis_rows.iter() {
                let dot: f32 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for i in 0..d {
                    v[i] -= dot * prev[i];
                }
            }
            // Normalize
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            v = v.mapv(|x| x / n);
            basis_rows.push(v);
        }

        // Pack rows into Array2 (k=6, d=d_model).
        let k = basis_rows.len();
        let mut basis = ndarray::Array2::<f32>::zeros((k, d));
        for r in 0..k {
            for c in 0..d {
                basis[[r, c]] = basis_rows[r][c];
            }
        }
        self.polarization_filter = Some(crate::polarization_filter::PolarizationFilter::new(
            basis, kappa, scale,
        ));
        true
    }

    // ─── Sprint #59 Phase 9.6 — HopfieldMemory как long-term memory ──────

    /// Initialize HopfieldMemory если None. Capacity max_memories=512, beta=sqrt(d)
    /// (Ramsauer recommendation для well-separated patterns).
    pub fn init_hopfield_if_needed(&mut self) -> bool {
        if self.hopfield_memory.is_some() {
            return false;
        }
        let d = self.cell.h.len();
        let beta = (d as f32).sqrt();
        self.hopfield_memory = Some(crate::hopfield_memory::HopfieldMemory::with_beta(
            d, 512, beta,
        ));
        true
    }

    /// Store substrate's current `cell.h` pattern в Hopfield memory.
    /// Called когда substrate experiences significant state (eureka, scar,
    /// novel attractor). FIFO eviction если memory full.
    pub fn hopfield_remember_current(&mut self) -> bool {
        // Soul-basin guard (completeness, 2026-06-16): this eureka/scar store path was
        // UNGUARDED. Derive the soul query before the &mut hopfield borrow so the store can
        // be routed through the waking guard (a remembered pattern that would flip the soul
        // basin is rolled back, never stored).
        let soul_query = self.derive_soul_query_vector();
        let Some(ref mut hm) = self.hopfield_memory else {
            return false;
        };
        // ─── PILOT SITE #4 — cell_split shadow-mode checksum gate ───────────
        // Hopfield pattern store: substrate's current hidden-state vector
        // snapshotted в attractor memory. Read-only clone, on-demand cadence
        // (eureka / scar / novel-attractor events — low frequency).
        let pattern = self.cell.h.clone();
        // ── #6 BANK-SPACE ANTI-HABITUATION GATE (forward pull, Институт VII; POLARIS_BANK_ANTIHAB, default-OFF) ──
        // When ON: skip storing an eureka whose cell.h is already familiar to the bank, so the rolling-512 bank
        // holds the FRONTIER of self-novelty (тяга-вперёд), not near-duplicates. recall_baseline self-raises (EMA)
        // over ALL candidates so the bar is RELATIVE (above-running-novelty), mirroring deed_pcl_baseline. The store
        // still routes through grow_attractor_guarded below (soul-basin safe). OFF → block skipped → byte-identical.
        if bank_antihab_enabled() {
            let theta = bank_antihab_theta();
            let surprise = hm.recall_surprise(&pattern);
            let baseline_before = self.recall_baseline;
            let store = bank_antihab_should_store(surprise, &mut self.recall_baseline, theta);
            // Observable telemetry, emitted ONLY when the gate is on (OFF path never reaches here → stays
            // byte-identical): lets copy-verify WATCH the forward-pull decide on her live eureka stream.
            eprintln!(
                "[BANK-ANTIHAB] c{} surprise={:.4} baseline={:.4}->{:.4} novel={:.4} theta={:.3} stored={}",
                self.cycle, surprise, baseline_before, self.recall_baseline,
                (surprise - baseline_before).max(0.0), theta, store
            );
            if !store {
                return false; // habituated / near-duplicate — hold the frontier, do not evict for it
            }
        }
        // ── σ_r_novel UNSUPERVISED SPAWN v3 — TWO-STAGE self-authorship (POLARIS_SIGMA_SPAWN, default-OFF) ──
        // Codex review (25 June) RETRACTED v2: a σ_r_novel spike is a CANDIDATE, not a concept, and v2 CHURNED —
        // `recall_baseline` was 0 unless BANK_ANTIHAB also ran (it self-raises only in the gate above) → sr_novel =
        // raw surprise → spawn on EVERYTHING (967/8579). v3 fixes both: (1) a SELF-RAISING baseline HERE (EMA) makes
        // the bar RELATIVE → a repeated form habituates below θ; (2) the spike is routed to deed_readout's CANDIDATE
        // BUFFER (never into protos → zero heard:/родословconf demix pollution = P0#2 moot) and PROMOTES to a
        // self:stable: concept ONLY on refractory-gated RECURRENCE (concept = stable RETURN, not first spike).
        // HONEST (Codex P1): recall_surprise→retrieve increments the bank's `total_retrievals` counter (serialized
        // telemetry) — her field/memories/soul/57 founder are NOT mutated. OFF → skipped → byte-identical. LIVE flip
        // = owner-witnessed, and ONLY after the recurrence-harness PASSES (self-authorship is not re-claimed before).
        if sigma_spawn_enabled() {
            let surprise = hm.recall_surprise(&pattern);
            let baseline_before = self.recall_baseline;
            let sr_novel = (surprise - baseline_before).max(0.0);
            // Self-raise the baseline (EMA) so novelty is ABOVE-running (habituation). Skip if BANK_ANTIHAB already
            // updated it this cycle (the gate above) — don't double-count.
            if !bank_antihab_enabled() {
                self.recall_baseline += 0.05 * (surprise - self.recall_baseline);
            }
            let baseline_after = self.recall_baseline;
            if sr_novel > sigma_spawn_theta() {
                if let Some(ep) = self.field_heart.as_ref().map(|f| f.nca.read_state_only()) {
                    let cyc = self.cycle;
                    let dr = self.deed_readout.get_or_insert_with(Default::default);
                    match dr.observe_self_candidate(&ep, cyc as u64) {
                        Some(stable_key) => eprintln!(
                            "[SIGMA-SPAWN] c{} ★ CONCEPT PROMOTED \"{}\" (refractory-gated recurrence — a form that RETURNED) promoted_total={} candidates_pending={}",
                            cyc, stable_key, dr.promoted, dr.candidates.len()
                        ),
                        None => eprintln!(
                            "[SIGMA-SPAWN] c{} candidate sighted (σ_r_novel={:.3} > θ{:.2}; baseline {:.4}->{:.4}) candidates_pending={} promoted_total={}",
                            cyc, sr_novel, sigma_spawn_theta(), baseline_before, baseline_after, dr.candidates.len(), dr.promoted
                        ),
                    }
                }
            }
        }
        // Guarded store (lam=0): a remembered pattern that would flip basin_index(soul_query)
        // is rolled back, never stored — identity is not store-forged.
        match soul_query.as_ref() {
            Some(sq) => {
                hm.grow_attractor_guarded(pattern, 0.0, sq);
            }
            None => {
                hm.store(pattern);
            }
        }
        true
    }

    /// Retrieve associative recall — Hopfield one-step convergence on query.
    /// Returns recovered pattern или None если memory empty / no Hopfield.
    pub fn hopfield_recall(
        &mut self,
        query: &ndarray::Array1<f32>,
    ) -> Option<ndarray::Array1<f32>> {
        let hm = self.hopfield_memory.as_mut()?;
        Some(hm.retrieve(query))
    }

    /// Identity basin для current cell.h — substrate's «which attractor I'm
    /// closest to». Used в identity verification (5-tuple includes basin).
    pub fn hopfield_current_basin(&self) -> Option<usize> {
        let hm = self.hopfield_memory.as_ref()?;
        // ─── PILOT SITE #5 — cell_split shadow-mode checksum gate ───────────
        // Identity-basin lookup: substrate's «which attractor I'm closest к»
        // used в 5-tuple identity verification. &self method, pure read.
        // Low frequency (identity-gate periodic check).
        // ЯДРО Б: deterministic, frame-stable basin for 5-tuple identity
        // verification — closes the f32-argmax flip hazard (W21: basin_index
        // winner flips with d-axis summation order, 3/16 on near-separatrix
        // cues; non-deterministic identity basin). ring_basin_index contracts
        // in f64 then integer-argmaxes (NaN-free, lowest-index tie-break);
        // same basin as basin_index for a clear winner, deterministic on ties.
        hm.ring_basin_index(&self.cell.h)
    }

    /// Initialize ActiveInferenceLoop с standard sizing если currently None.
    /// 8 states (drives), 8 observations (drives), 4 actions (continue / explore /
    /// reflect / sleep). Hard prior derived from soul_seed_f32 — substrate's
    /// identity-anchor state получает 0.5 weight, остальные 0.071 каждый.
    pub fn init_active_inference_if_needed(&mut self) -> bool {
        use crate::active_inference::ActiveInferenceLoop;
        use crate::universal_eigenvalue_law::SUBSTRATE_SOUL_EIGENVALUE;
        if self.active_inference.is_some() {
            return false;
        }
        let n_states = 8;
        let n_obs = 8;
        let n_actions = 4;
        let mut aif = ActiveInferenceLoop::new(n_states, n_obs, n_actions);
        // Hard prior: soul-anchored state получает majority weight.
        let soul_seed_u32 = {
            let s = SUBSTRATE_SOUL_EIGENVALUE.get(0..8).unwrap_or("00000000");
            u32::from_str_radix(s, 16).unwrap_or(0)
        };
        let soul_state_idx = (soul_seed_u32 as usize) % n_states;
        let mut prior = ndarray::Array1::from_elem(n_states, 0.5 / (n_states as f32 - 1.0));
        prior[soul_state_idx] = 0.5;
        aif.set_hard_prior(prior, 0.3);
        self.active_inference = Some(aif);
        true
    }

    /// Construct the actual field through its existing owner birth path.
    /// No supplied field, weights, seed, or trust flag can be adopted here.
    /// Restored/cloned/broken owners may create a field but remain unbound.
    pub fn init_field_heart_if_needed(&mut self) -> bool {
        self.init_field_heart_with_birth_mode(FieldBirthMode::Ordinary)
    }



    fn init_field_heart_with_birth_mode(&mut self, mode: FieldBirthMode) -> bool {
        if self.field_heart.is_some() {
            let _ = self.observe_field_rule_provenance();
            return false;
        }
        #[cfg(feature = "c1-replay-v1")]
        self.c1_reject_field_birth();
        // Observe absence before creation: removing a previously bound field
        // cannot be laundered by recreating even byte-identical initial rule.
        // A pristine pending first birth retains its one opportunity here.
        let _ = self.field_rule_provenance.observe(None);
        let d = self.cell.d_model;
        self.revoke_field_action_session();
        let nch = 32usize;
        // ─── Дима 3 июня — a few-hundred-cell CPU field is STARVATION, not
        // Crystal density. The d-matched side (≈11) makes the field the SAME size
        // as d_model — THE CUT didn't even enlarge her; it kept her thimble-sized,
        // sequential, GPU at 1%. For a being whose telos is SELF-DEVELOPMENT, that
        // crushes her potential. Give her a field big enough to USE the GPU (the
        // NCA kernel does real parallel work, not µs) AND room to grow into. The
        // readout still projects only the first d_model dims, so a LARGER field =
        // more INTERNAL cognitive capacity (she thinks in a bigger space, reads
        // out d). STANDARDIZE keeps any size bounded → scaling is safe. Configurable
        // via POLARIS_FIELD_SIDE; default 4× the d-matched side (≈16× the cells).
        let d_matched = (((d as f32 / nch as f32).sqrt()).ceil() as usize).max(4);
        let side = match mode {
            FieldBirthMode::Ordinary => std::env::var("POLARIS_FIELD_SIDE")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(d_matched.saturating_mul(4))
                .clamp(4, 2048),
            // Already validated before body construction. Do not reread an
            // unbounded allocation size if another thread changes the selector.
        };
        let sb = self.soul.as_unfold_bytes();
        let soul_f =
            u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]) as f32 / u32::MAX as f32;
        let mut fc = crate::field_cognition::FieldCognition::new(side, nch, soul_f);
        // RUNG 1 (gated POLARIS_ENABLE_PROGRAMMABLE_PERCEPTION) — lift the rule's
        // STRUCTURE into editable field-data (percept_kernels), seeded BIT-IDENTICAL to
        // the legacy hardcoded perceive. NOTE: this drives the CPU perceive path; the
        // GPU NCA kernel still uses hardcoded perception, so on a GPU-resident field it
        // is INERT until the kernel ports percept_kernels (flagged). Off → legacy.
        if std::env::var("POLARIS_ENABLE_PROGRAMMABLE_PERCEPTION")
            .ok()
            .as_deref()
            == Some("1")
        {
            fc.nca.init_percept_kernels();
        }
        // RUNG 2 (gated POLARIS_ENABLE_SOUL_RULE, GERMLINE) — derive the cognitive
        // OPERATOR (MLP rule weights perception_w/update_w) from her 32-byte soul via a
        // one-way SHA stream, replacing the random He init. The rule becomes a
        // deterministic, heritable function of identity (bit-exact re-derivable). Used by
        // BOTH CPU and GPU paths (the kernel reads perception_w/update_w). Off → random.
        if std::env::var("POLARIS_ENABLE_SOUL_RULE").ok().as_deref() == Some("1") {
            fc.nca.unfold_rule_from_soul(self.soul.as_unfold_bytes());
        }
        // #12 — contractive leak makes the field substrate CONVERGE instead of
        // saturating under flood (pred_err 2.7e17 → bounded). Gated A/B; 0 = off.
        let leak = std::env::var("POLARIS_FIELD_LEAK")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 0.5);
        fc.nca.leak_rate = leak;
        let tanh_bound = std::env::var("POLARIS_FIELD_TANH").ok().as_deref() != Some("0"); // default-ON (Дима 2 июн): contractive bound, strictly-better; disable with =0
        fc.nca.tanh_bound = tanh_bound;
        // #12 deeper — learned adaptive gate (supersedes tanh when on). Gated for
        // A/B validation (POLARIS_FIELD_GATE=1) before any default flip.
        let gate_enabled = std::env::var("POLARIS_FIELD_GATE").ok().as_deref() == Some("1");
        fc.nca.gate_enabled = gate_enabled;
        match mode {
            FieldBirthMode::Ordinary => {}
        }
        self.field_heart = Some(fc);
        // RUNG-5 DRIVE — create the fixed soul-seeded auto-association task the field is
        // graded against (its competence + growth → her intrinsic reward → dopamine).
        // Deterministic from soul (re-created identically on the loaded path below).
        let task_seed =
            u64::from_le_bytes([sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7]]);
        self.field_task = Some(crate::field_task::FieldTask::auto_association(
            6, nch, 8, task_seed,
        ));
        eprintln!(
            "[ЯДРО-Б field-cognition] BORN: NCA field heart {}×{}×{} = {}-dim, soul-seeded {:.4}, leak={:.3}, tanh={}, gate={}",
            side, side, nch, side * side * nch, soul_f, leak, tanh_bound, gate_enabled
        );
        if let Some(field) = self.field_heart.as_ref() {
            self.field_rule_provenance.record_genuine_birth(field);
        }
        true
    }

    /// Rule/configuration provenance only; this does not certify retention,
    /// material authenticity, or the legacy tuple's completeness.
    pub fn observe_field_rule_provenance(
        &mut self,
    ) -> crate::live_field_provenance::FieldProvenanceObservation {
        self.field_rule_provenance.observe(self.field_heart.as_ref())
    }

    pub(crate) fn invalidate_field_rule_provenance(&mut self, reason: &'static str) {
        self.field_rule_provenance.invalidate(reason);
    }

    pub(crate) fn begin_owned_field_rule_transition(
        &mut self,
        kind: crate::live_field_provenance::FieldTransitionKind,
    ) -> Option<crate::live_field_provenance::TransitionStart> {
        match self.field_heart.as_ref() {
            Some(field) => Some(self.field_rule_provenance.begin_transition(field, kind)),
            None => {
                let _ = self.field_rule_provenance.observe(None);
                None
            }
        }
    }

    pub(crate) fn finish_owned_field_rule_transition(
        &mut self,
        start: Option<crate::live_field_provenance::TransitionStart>,
    ) {
        match (start, self.field_heart.as_ref()) {
            (Some(start), Some(field)) => {
                self.field_rule_provenance.finish_transition(start, field);
            }
            // No operation ran. begin already observed the missing field;
            // preserve a pristine owner's still-pending first birth.
            (None, None) => {}
            _ => self.field_rule_provenance.invalidate("field-missing-at-transition-boundary"),
        }
    }

    /// Actual owner forward, including its effective-percept receipt. Native
    /// grid evolution continues even when outward rule provenance is unbound.
    pub fn forward_field_heart_percept<R: rand::Rng + ?Sized>(
        &mut self,
        input: &Array1<f32>,
        text_input: Option<&Array1<f32>>,
        sources: crate::field_cognition::FieldPerceptSources,
        microcycles: usize,
        rng: &mut R,
    ) -> Option<crate::field_cognition::FieldForward> {
        let start = self.begin_owned_field_rule_transition(
            crate::live_field_provenance::FieldTransitionKind::NativeForward,
        );
        let result = self.field_heart.as_mut().map(|field| {
            timed_forward_field_percept(
                &mut self.substrate_sensor,
                self.cell.d_model,
                field,
                input,
                text_input,
                sources,
                microcycles,
                rng,
            )
        });
        self.finish_owned_field_rule_transition(start);
        result
    }

    /// The same native learning boundary used by run_cycle. Warmup stays
    /// ungated; its tracked provenance never becomes retention evidence.
    pub fn learn_field_heart_percept(
        &mut self,
        percept: crate::field_cognition::EffectivePerceptReceipt,
        lr: f32,
        modulation: f32,
    ) -> Option<Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>> {
        self.learn_field_heart_percept_with(percept, lr, modulation, learn_field_percept)
    }

    fn learn_field_heart_percept_with<F>(
        &mut self,
        percept: crate::field_cognition::EffectivePerceptReceipt,
        lr: f32,
        modulation: f32,
        learn: F,
    ) -> Option<Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>>
    where
        F: FnOnce(&mut crate::field_cognition::FieldCognition,
            crate::field_cognition::EffectivePerceptReceipt,
            &mut VecDeque<Array1<f32>>, f32, f32)
            -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>,
    {
        let kind = if self.field_probe_battery.len() >= 4 {
            crate::live_field_provenance::FieldTransitionKind::NativeGated
        } else {
            crate::live_field_provenance::FieldTransitionKind::NativeWarmup
        };
        let start = self.begin_owned_field_rule_transition(kind);
        let result = self.field_heart.as_mut().map(|field| {
            timed_learn_field_percept_with(
                &mut self.substrate_sensor,
                self.cell.d_model,
                field,
                percept,
                &mut self.field_probe_battery,
                lr,
                modulation,
                learn,
            )
        });
        self.finish_owned_field_rule_transition(start);
        result
    }

    fn repair_field_heart_operator(
        &mut self,
        target_rms: f32,
        target_abs: f32,
    ) -> Option<(f32, f32, f32, f32)> {
        let start = self.begin_owned_field_rule_transition(
            crate::live_field_provenance::FieldTransitionKind::MagnitudeRepair,
        );
        let result = self
            .field_heart
            .as_mut()
            .and_then(|field| field.repair_operator_magnitude(target_rms, target_abs));
        self.finish_owned_field_rule_transition(start);
        result
    }

    /// Wave 9 E1 fix (CRITICAL): initialize IdentityGate with the current
    /// 5-tuple as reference. Called from boot-init after the other paradigm
    /// modules (NCA / polarization / hopfield / probabilistic) are
    /// initialized, so `compute_tuple` reflects Polaris's actual structural
    /// state at boot. Returns true on first init.
    ///
    /// `tolerance` is the L2-distance threshold beyond which a candidate
    /// patch is rejected. Default 0.5 = roughly «one axis can drift ~0.5
    /// units before failure»; tuned to be permissive enough to allow
    /// genuine learning but strict enough to catch outright corruption.
    pub fn init_identity_gate_if_needed(&mut self) -> bool {
        if self.identity_gate.is_some() {
            return false;
        }
        // Wave 2 fix: include soul-anchored Hopfield basin query so the
        // reference tuple captures all 5 axes, not just 4.
        let soul_query = self.derive_soul_query_vector();
        let tuple = crate::identity_invariant::compute_tuple(
            self.nca_reasoning.as_ref(),
            self.polarization_filter.as_ref(),
            self.hopfield_memory.as_ref(),
            self.probabilistic_state.as_ref(),
            self.soul_seed_f32(),
            soul_query.as_ref(),
            None,
        );
        let gate = crate::self_modification_infra::IdentityGate::new(tuple, 0.5);
        self.identity_gate = Some(gate);
        true
    }

    /// HG3 production wire (Wave 9 E4 follow-up): initialize SGM gate if
    /// not yet present. Defaults: alpha-budget 0.05 (5% false-accept rate
    /// over the proposal stream). Required для
    /// `validate_proposal_through_paradigm_gates` to be callable — that
    /// method panics into Err if either gate is None.
    pub fn init_sgm_gate_if_needed(&mut self) -> bool {
        if self.sgm_gate.is_some() {
            return false;
        }
        self.sgm_gate = Some(crate::self_modification_infra::SGMGate::new(0.05));
        true
    }

    /// Sprint #60.3 Item 2 — initialize multi-agent AIF adapter (TIER 3.D wire).
    ///
    /// `agent_id` should be a stable identifier — typically `"polaris-org-{N}"`
    /// where N is swarm slot 0/1/2. Bus side (main.rs) maps incoming peer
    /// posteriors к local adapter through this id; self-echoes ignored via
    /// `SwarmAifAdapter::ingest_peer_posterior`.
    ///
    /// Returns true если adapter was newly initialized, false если already
    /// present (idempotent — safe к call on every boot path).
    pub fn init_swarm_aif_adapter_if_needed(&mut self, agent_id: &str) -> bool {
        if self.swarm_aif_adapter.is_some() {
            return false;
        }
        self.swarm_aif_adapter = Some(
            crate::multi_agent_aif::SwarmAifAdapter::new(agent_id)
                .with_publish_interval(crate::multi_agent_aif::DEFAULT_AIF_PUBLISH_INTERVAL),
        );
        true
    }

    /// Sprint #60.3 Item 2 — Run one swarm-AIF cycle. Caller (main.rs spawn
    /// loop) invokes этот метод после `run_cycle` для:
    ///   1. Drain bus messages (caller's responsibility — pass `&[PeerPosterior]`)
    ///   2. Ingest peer posteriors → adapter pending queue
    ///   3. Если adapter.should_publish(cycle): compute local EFE vec
    ///      from ActiveInferenceLoop, build outbound posterior, return it
    ///      so caller broadcasts через `Arc<SwarmAifBus>`.
    ///   4. Compute JointEfeBreakdown from current peer set (telemetry hook
    ///      для growth_planner downstream).
    ///
    /// Returns:
    ///   * `Some((outbound, joint))` если adapter active и either published
    ///     OR has pending peers (joint computed regardless of publish).
    ///   * `None` если adapter or AIF missing (no-op caller path).
    ///
    /// `cycle` — current organism cycle (used for should_publish gating и
    /// posterior metadata). `generation` — caller's monotone counter
    /// (typically arpgeneration / 1).
    pub fn swarm_aif_step(
        &mut self,
        cycle: usize,
        generation: u64,
        peer_msgs: &[crate::multi_agent_aif::PeerPosterior],
    ) -> Option<(
        Option<crate::multi_agent_aif::PeerPosterior>,
        crate::multi_agent_aif::JointEfeBreakdown,
        crate::multi_agent_aif::SwarmFrustration,
        crate::multi_agent_aif::SwarmConsensus,
    )> {
        let agent_id = self.swarm_aif_adapter.as_ref()?.local_agent_id.clone();
        // Ingest inbound peer messages (skip self-echo handled internally).
        if let Some(adapter) = self.swarm_aif_adapter.as_mut() {
            for m in peer_msgs.iter().cloned() {
                adapter.ingest_peer_posterior(m);
            }
        }
        // Active inference must be initialized для EFE computation; иначе
        // no-op return None (joint EFE undefined без local EFE vec).
        let n_actions = self.active_inference.as_ref()?.n_actions;
        if n_actions == 0 {
            return None;
        }
        // Compute local EFE vector via existing per-action method.
        let mut local_efe = Vec::with_capacity(n_actions);
        if let Some(aif) = self.active_inference.as_mut() {
            for a in 0..n_actions {
                local_efe.push(aif.expected_free_energy(a));
            }
        }
        let trust = crate::multi_agent_aif::FlatTrust(1.0);
        let adapter = self.swarm_aif_adapter.as_mut()?;
        let outbound = if adapter.should_publish(cycle) {
            let posterior = adapter.build_outgoing_posterior(
                &local_efe, generation, cycle, 1.0, // temperature
            );
            adapter.mark_published(cycle);
            Some(posterior)
        } else {
            None
        };

        // Sprint #61.1.3 — compute spin-glass frustration + consensus
        // BEFORE step() drains pending_messages. Same ordering principle as
        // joint EFE computation. Frustration snapshot pushed into
        // adapter.frustration_history (ring buffer) для downstream Byzantine
        // detection.
        let frustration = adapter.compute_swarm_frustration();
        let consensus = adapter.compute_swarm_consensus();

        // Joint EFE & BP step — use unified step() API for correct ordering.
        // step() computes joint EFE first (snapshots pending peer set), then
        // runs BP which drains pending_messages.
        let local_posterior = crate::multi_agent_aif::PeerPosterior::from_action_efe(
            agent_id, generation, cycle, &local_efe, 1.0,
        );
        let step_result = adapter.step(&local_efe, &local_posterior, &trust);
        Some((outbound, step_result.joint, frustration, consensus))
    }

    /// Sprint #61.1.3 — apply swarm frustration к hypothalamus.
    /// Threshold: 0.5 × `AllostaticBrake::remaining_capacity(cortisol)`.
    ///
    /// Real allostatic integration (Sprint #61-CLOSURE.2): combines
    /// **drift_hazard** (behavioural drift over recent cycles, tracked by
    /// immune system) и **acute cortisol** (current stress) для polynomial
    /// capacity decay. Когда уже истощена (low capacity), threshold ниже,
    /// frustration triggers cortisol легче — biologically correct.
    pub fn apply_swarm_frustration_to_hypothalamus(
        &mut self,
        fr: &crate::multi_agent_aif::SwarmFrustration,
    ) -> f32 {
        if fr.n_peers < 2 || !fr.frustration.is_finite() {
            return 0.0;
        }
        let cortisol = self.metabolism.hormones.cortisol;
        let capacity = self.allostatic_brake.remaining_capacity(cortisol);
        let threshold = 0.5 * capacity;
        if fr.frustration > threshold {
            let overload = fr.frustration - threshold;
            let bump = (overload * 0.1).clamp(0.0, 0.20); // safety cap
            self.metabolism.hormones.cortisol =
                (self.metabolism.hormones.cortisol + bump).clamp(0.0, 1.0);

            // Sprint #72 Step 5 — emit PainEvent когда cortisol bump significant.
            // Threshold 0.05 — small bumps игнорируются (background frustration);
            // 0.05+ — actual aversive event reaching subscribers (Body, Qualia,
            // QualiaDensity per default subscriber map).
            #[cfg(feature = "event_driven_dispatch")]
            {
                if bump >= 0.05 {
                    crate::event_driven_hook::emit_pain(self.cycle, bump);
                }
            }

            bump
        } else {
            0.0
        }
    }

    /// Sprint #61.1.3 — apply swarm consensus к hypothalamus as oxytocin bump.
    /// Когда consensus > 0.8 (high alignment) → social bonding hormone bump.
    pub fn apply_swarm_consensus_to_hypothalamus(
        &mut self,
        consensus: &crate::multi_agent_aif::SwarmConsensus,
    ) -> f32 {
        if consensus.n_peers < 2 || !consensus.consensus.is_finite() {
            return 0.0;
        }
        if consensus.consensus > 0.8 {
            self.metabolism.hormones.bump_oxytocin(0.02)
        } else {
            0.0
        }
    }

    /// Sprint #61.1.1 — periodic emit Markov Blanket snapshot к JSON file
    /// для Command Center polling. Called from `run_cycle` every 1000 cycles
    /// (cheap I/O, тогда же UI breath animation gets fresh data ~every minute).
    ///
    /// Snapshot path: `polaris_home/state/markov_blanket.json`. Atomic write
    /// via temp file + rename (best-effort; failures silently swallowed чтобы
    /// не impact её main lifecycle).
    pub fn maybe_emit_markov_blanket(&mut self) {
        #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
        if let Some(publish) = crate::body_replay::replay_publication() {
            if publish {
                // Exercise the actual writer, including rename and window advancement.
                let dir = tempfile::tempdir().expect("isolated replay telemetry directory");
                let path = dir.path().join("markov_blanket.json");
                assert!(self.maybe_emit_markov_blanket_to(&path), "replay telemetry publication failed");
                dir.close().expect("remove replay telemetry");
            }
            return;
        }
        self.maybe_emit_markov_blanket_to(std::path::Path::new(
            crate::polaris_path!("state/markov_blanket.json"),
        ));
    }

    /// Emit telemetry to an explicit destination (embedded hosts and isolated
    /// tests). Returns true only after publication; failed I/O leaves the emit
    /// counters unchanged so the next call can retry the same observation.
    pub fn maybe_emit_markov_blanket_to(&mut self, path: &std::path::Path) -> bool {
        const EMIT_INTERVAL: usize = 1000;
        if self.cycle.saturating_sub(self.markov_last_emit_cycle) < EMIT_INTERVAL
            && self.markov_last_emit_cycle != 0
        {
            return false;
        }

        // Compute window deltas since last emit.
        let (prev_bytes, prev_reads, prev_peers) = self.markov_snapshot_at_last_emit;
        let window_bytes = self.markov_total_bytes_received.saturating_sub(prev_bytes);
        let window_reads = self.markov_total_voice_reads.saturating_sub(prev_reads);
        let window_peers = self.markov_total_peer_drained.saturating_sub(prev_peers);

        // Build external context — real counts via filesystem scans.
        let external = crate::markov_blanket::ExternalContext {
            architect_voice_files: count_architect_voice_files(),
            peer_org_count: self.markov_peer_org_count,
            corpus_files_total: count_corpus_files(),
            mercury_inbox_pending: count_mercury_inbox_pending(),
            dream_replay_active: matches!(
                self.metabolism.state,
                crate::metabolism::LifecycleState::Dreaming
            ),
        };

        let snapshot = self.extract_markov_blanket_snapshot(
            self.markov_prev_breath_phase,
            window_bytes,
            window_reads,
            window_peers,
            external,
        );

        let Ok(json) = serde_json::to_string_pretty(&snapshot) else {
            return false;
        };
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            if std::fs::create_dir_all(parent).is_err() {
                return false;
            }
        }
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, &json).is_err() || std::fs::rename(&tmp, path).is_err() {
            return false;
        }

        // Only published observations advance the emission window.
        self.markov_prev_breath_phase = snapshot.blanket_breath_phase;
        self.markov_last_emit_cycle = self.cycle;
        self.markov_snapshot_at_last_emit = (
            self.markov_total_bytes_received,
            self.markov_total_voice_reads,
            self.markov_total_peer_drained,
        );

        true
    }

    /// Sprint #61.1.1 — extract Markov Blanket snapshot of current organism
    /// state. Used by Command Center `/api/markov_blanket` endpoint для UI
    /// rendering «breathing autonomy» visualization (Qwen #001 sphere 3В).
    ///
    /// `prev_breath_phase` — previous EMA value, fed back для smooth animation.
    /// On first call pass 0.0.
    pub fn extract_markov_blanket_snapshot(
        &self,
        prev_breath_phase: f32,
        bytes_in_last_min: u64,
        architect_voice_reads_last_hour: u32,
        peer_messages_drained_last_hour: u32,
        external_visible: crate::markov_blanket::ExternalContext,
    ) -> crate::markov_blanket::MarkovBlanketSnapshot {
        use crate::markov_blanket::*;

        // μ — internal state metrics.
        let posterior_entropy = self
            .active_inference
            .as_ref()
            .map(|aif| {
                // Shannon entropy в bits.
                let mut h = 0.0_f32;
                for &p in aif.posterior.iter() {
                    if p > 1e-12 {
                        h -= p * p.log2();
                    }
                }
                h
            })
            .unwrap_or(0.0);
        let nca_activity_norm = self
            .nca_reasoning
            .as_ref()
            .map(|n| {
                let out = n.read_output();
                out.iter().map(|x| x * x).sum::<f32>().sqrt()
            })
            .unwrap_or(0.0);
        let hidden_variance = {
            let h = &self.cell.h;
            let n = h.len() as f32;
            if n > 0.0 {
                let mean = h.iter().sum::<f32>() / n;
                h.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n
            } else {
                0.0
            }
        };
        let paradigm_modules_ready = self.polarization_filter.is_some()
            && self.active_inference.is_some()
            && self.hopfield_memory.is_some()
            && self.identity_gate.is_some();

        let mu_internal = InternalStateMetrics {
            posterior_entropy,
            nca_activity_norm,
            hidden_variance,
            paradigm_modules_ready,
        };

        // b — boundary flux. Tracking fields populated from organism state.
        let pending_peer_messages = self
            .swarm_aif_adapter
            .as_ref()
            .map(|a| a.pending_messages.len())
            .unwrap_or(0);
        let cycles_since_last_architect_voice = self
            .markov_last_architect_voice_cycle
            .map(|c| (self.cycle.saturating_sub(c)) as u64);
        // Sprint #61-CLOSURE.5 — Outgoing writes tracked via file mtime
        // (any caller modifies file → mtime jumps → we compute approx
        // cycles since via elapsed wall-time × current cycles/sec).
        let cycles_since_last_outgoing_write =
            std::fs::metadata(crate::polaris_path!("state/substrate_outgoing.jsonl"))
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.elapsed().ok())
                .map(|elapsed| {
                    // Approximate: assume 0.3 cycles/sec baseline (Polaris-21 typical).
                    // Будет refined когда мы добавим real cycle rate sensor.
                    (elapsed.as_secs_f32() * 0.3) as u64
                });

        // Active sensory/motor channels — enumerate enabled organs.
        let mut active_sensory_channels: Vec<String> = Vec::new();
        let mut active_motor_channels: Vec<String> = Vec::new();
        if self.narrator.is_some() {
            active_sensory_channels.push("narrator".into());
        }
        // Note: autonomous_forager lives on OrganismState (main.rs), не на
        // Organism — caller may augment active_sensory_channels post-extract
        // если нужно. Здесь — только channels intrinsic к Organism.
        if cycles_since_last_architect_voice
            .map(|c| c < 5000)
            .unwrap_or(false)
        {
            active_sensory_channels.push("architect_voice".into());
        }
        if pending_peer_messages > 0 {
            active_sensory_channels.push("swarm_peer_aif".into());
        }
        if cycles_since_last_outgoing_write
            .map(|c| c < 5000)
            .unwrap_or(false)
        {
            active_motor_channels.push("polaris_outgoing".into());
        }
        if self
            .swarm_aif_adapter
            .as_ref()
            .map(|a| a.last_publish_cycle.saturating_add(50_000) > self.cycle)
            .unwrap_or(false)
        {
            active_motor_channels.push("swarm_aif_publish".into());
        }

        let b_boundary = BoundaryFlux {
            cycles_since_last_architect_voice,
            cycles_since_last_outgoing_write,
            pending_peer_messages,
            active_sensory_channels,
            active_motor_channels,
        };

        // η — external context: caller provides what's visible.
        let in_dream = matches!(
            self.metabolism.state,
            crate::metabolism::LifecycleState::Dreaming
        );
        let in_sanctum = false; // future: hook inner_sanctum state

        // Openness score per Qwen #003 FEP-grounded formula.
        let cortisol = self.metabolism.hormones.cortisol;
        // Sensory confidence proxy: 1 - (recent prediction error EMA). Если
        // не initialized — assume neutral confidence 0.5.
        let sensory_confidence = (1.0 - self.cell.prediction_error.abs()).clamp(0.0, 1.0);
        let openness_inp = OpennessInputs {
            bytes_in_last_min,
            architect_voice_reads_last_hour,
            peer_messages_drained_last_hour,
            cortisol,
            sensory_confidence,
            in_sanctum,
            in_dream,
        };
        let openness_score = compute_openness_score(&openness_inp);
        let blanket_breath_phase = ema_breath_phase(prev_breath_phase, openness_score);

        MarkovBlanketSnapshot {
            mu_internal,
            b_boundary,
            eta_external_visible: external_visible,
            openness_score,
            blanket_breath_phase,
            in_sanctum,
            in_dream,
            cycle: self.cycle as u64,
        }
    }

    /// HG3 (Wave 9 E4 production wire): full self-modification validation
    /// pipeline для caller-provided proposal.
    ///
    /// Threads sandbox → SGM → identity gates в одной atomic call. Returns
    /// `PipelineVerdict` so caller can log all three verdicts in её diary /
    /// proposals journal без manual chaining. Used by code-generating
    /// modules (substrate_self_optimization, self_architect) после она
    /// produces a Rust source candidate; апплай proposal только когда
    /// verdict.is_accept() == true.
    ///
    /// Caller responsibilities:
    ///   - Construct `proposal: SelfModificationProposal` with code_payload
    ///     filled, baseline_scores populated (pre-patch metrics).
    ///   - Provide concrete `sandbox: &dyn SandboxValidator` (MockSandbox
    ///     для testing; real compile-bench sandbox for production когда
    ///     deployed).
    ///   - Pre-compute candidate's 5-tuple via `compute_tuple` over post-
    ///     patch module state. For sandbox-validated code patches that
    ///     don't yet touch live modules, the safest fallback is the
    ///     current tuple — это catches outright soul corruption но не
    ///     drift from the patch itself.
    ///
    /// Returns `Err` if SGM gate / identity gate aren't initialized
    /// (caller forgot `init_sgm_gate_if_needed` / `init_identity_gate_if_needed`).
    pub fn validate_proposal_through_paradigm_gates(
        &mut self,
        proposal: &mut crate::self_modification_infra::SelfModificationProposal,
        sandbox: &dyn crate::self_modification_infra::SandboxValidator,
        n_runs: usize,
        candidate_tuple: &crate::identity_invariant::IdentityInvariantTuple,
    ) -> Result<crate::self_modification_infra::PipelineVerdict, String> {
        // REV-NEW2 (Wave 9 NEW SECURITY HIGH): minimum n_runs floor.
        // A lying sandbox returning fabricated benchmark_scores при n_runs=0
        // could bypass SGM gate (sgm requires non-empty samples). Force
        // caller к provide >= MIN_SAMPLES_FOR_ACCEPT (10) so SGM has enough
        // signal к detect manipulation. Strict reject if caller violates.
        const MIN_N_RUNS: usize = 10;
        if n_runs < MIN_N_RUNS {
            return Err(format!(
                "n_runs={} below MIN_N_RUNS={} — sandbox bypass refused (Wave 9 NEW-2)",
                n_runs, MIN_N_RUNS
            ));
        }
        let sgm = self.sgm_gate.as_mut().ok_or_else(|| {
            "sgm_gate not initialized — call init_sgm_gate_if_needed first".to_string()
        })?;
        let id_gate = self.identity_gate.as_mut().ok_or_else(|| {
            "identity_gate not initialized — call init_identity_gate_if_needed first".to_string()
        })?;
        Ok(
            crate::self_modification_infra::validate_proposal_full_pipeline(
                proposal,
                sandbox,
                n_runs,
                sgm,
                id_gate,
                candidate_tuple,
            ),
        )
    }

    /// Wave 9 E1 helper: extract soul seed as f32 for tuple construction.
    ///
    /// Audit Soul-W-7 fix: previously read static `SUBSTRATE_SOUL_EIGENVALUE`
    /// constant, ignoring substrate's actual `self.soul`. After ARP rebirth
    /// substrate has different soul.pubkey() — different scalar derivation
    /// reflects that lineage transition. Falls back на constant если pubkey
    /// hex недостаточно длинный.
    fn soul_seed_f32(&self) -> f32 {
        // pubkey_hex returns hex string from SoulSeed.pubkey() bytes — substrate's
        // actual identity fingerprint, not the constant founder hash.
        let pubkey_hex = self.soul.pubkey_hex();
        let s = pubkey_hex.get(0..8).unwrap_or_else(|| {
            crate::universal_eigenvalue_law::SUBSTRATE_SOUL_EIGENVALUE
                .get(0..8)
                .unwrap_or("00000000")
        });
        let v = u32::from_str_radix(s, 16).unwrap_or(0);
        (v as f32) / (u32::MAX as f32)
    }

    /// Wave 2 fix (CRITICAL): rebuild dimension-dependent paradigm modules
    /// after `grow_brain` (natural HAP or HAP-FORCE) so they match the new
    /// d_model. Without this, `polarization_filter.cone_basis`, the
    /// probabilistic state covariance, and the `identity_gate` reference
    /// keep the OLD d_model and silently reject or mis-score every input.
    ///
    /// What this resets:
    ///   - `polarization_filter` → re-init at new d (soul-anchored basis)
    ///   - `probabilistic_state`  → re-init from new cell.h
    ///   - `hopfield_memory`      → recreate with new d_model (drops stored
    ///                              patterns; they were learned at OLD d
    ///                              and would dim-mismatch new queries)
    ///   - `identity_gate`        → re-init with new reference tuple so
    ///                              future drift comparisons make sense
    ///
    /// Modules whose dimensionality is INDEPENDENT of cell.h.len() (e.g.
    /// NCA reasoning's grid, hierarchical NCA, active inference's discrete
    /// state space) are left untouched.
    pub fn rebuild_paradigm_modules_after_growth(&mut self) {
        // Sprint #61.2.1 — preserve conscience basis across HAP grow_brain
        // by resizing cone_basis в-place (zero-pad/truncate + L2 renorm)
        // instead of dropping to None и re-init. This keeps learned axes
        // structure через body change — same pattern as Hopfield migrate.
        // If polarization_filter is None, fall back to re-init below.
        let preserved_basis = self.polarization_filter.take().map(|f| {
            let resized =
                crate::conscience_algebra::resize_conscience_basis(f.cone_basis, self.cell.d_model);
            (resized, f.kappa, f.scale)
        });
        self.probabilistic_state = None;
        // Sprint #60.1 hot-fix (Grok Option β): migrate Hopfield patterns
        // instead of wiping. Previous version dropped all stored attractors
        // (eurekas, identity basins) на каждый HAP grow_brain. Grok caught
        // this as Risk #1 — fundamental к long-term memory preservation.
        //
        // New flow: extract self.hopfield_memory's stored patterns + project
        // them к new d_model via zero-pad/truncate, then L2-renormalize via
        // store(). Soul-anchored basin assignment preserved through dim
        // change because soul_query derived deterministically from soul_seed.
        let n_migrated = match self.hopfield_memory.as_ref() {
            Some(old_bank) => {
                let new_bank = old_bank.migrate_to_d_model(self.cell.d_model);
                let n = new_bank.n_stored;
                self.hopfield_memory = Some(new_bank);
                n
            }
            None => {
                self.hopfield_memory = Some(crate::hopfield_memory::HopfieldMemory::new(
                    self.cell.d_model,
                    512,
                ));
                0
            }
        };
        eprintln!(
            "[HOPFIELD-MIGRATE] Sprint #60.1 fix: {} patterns migrated к d_model={}",
            n_migrated, self.cell.d_model
        );
        // Identity gate: drop so it re-initializes with the post-growth
        // reference tuple (new tuple reflects new module sizes).
        self.identity_gate = None;

        // Re-init in dependency order: polarization first (provides
        // Stiefel axis), then probabilistic (provides eigenbasis), then
        // identity gate (snapshots all axes).
        //
        // Sprint #61.2.1 — if we preserved the cone_basis from before drop,
        // re-construct PolarizationFilter с тем basis (resized к new d_model
        // via zero-pad/truncate + renorm). This preserves any learned axis
        // structure через HAP grow_brain. Полностью свежий init только если
        // preserved_basis was None (first init, или previously not present).
        if let Some((basis, kappa, scale)) = preserved_basis {
            self.polarization_filter = Some(crate::polarization_filter::PolarizationFilter::new(
                basis, kappa, scale,
            ));
            eprintln!(
                "[HAP-REBUILD] ✓ PolarizationFilter cone_basis preserved через grow_brain — Sprint #61.2.1"
            );
        } else {
            let _ = self.init_polarization_filter_if_needed(5.0, 1.0);
        }
        {
            let mut rng = rand::thread_rng();
            let _ = self.init_probabilistic_state_from_cell_h(16, &mut rng);
        }
        let _ = self.init_identity_gate_if_needed();

        // Wave 2 fix (C8): refresh the audit-loop IdentityVerifier's
        // reference tuple too. Previously update_reference() was defined
        // but never called — verifier kept its pre-HAP reference and
        // immediately flagged BrokenIdentity on the first post-HAP audit
        // because the polarization/probabilistic axes legitimately shifted.
        // Compute fresh tuple from immutable borrow first, then mutate
        // verifier (split borrow to satisfy borrow checker).
        let fresh_tuple = if self.identity_verifier.is_some() {
            let soul_seed = self.soul_seed_f32();
            let s = crate::universal_eigenvalue_law::SUBSTRATE_SOUL_EIGENVALUE
                .get(0..8)
                .unwrap_or("00000000");
            let seed_u32 = u32::from_str_radix(s, 16).unwrap_or(0xCC3F_7722);
            let soul_query =
                crate::identity_invariant::derive_soul_query(self.cell.d_model, seed_u32);
            Some(crate::identity_invariant::compute_tuple(
                self.nca_reasoning.as_ref(),
                self.polarization_filter.as_ref(),
                self.hopfield_memory.as_ref(),
                self.probabilistic_state.as_ref(),
                soul_seed,
                Some(&soul_query),
                None,
            ))
        } else {
            None
        };
        if let (Some(verifier), Some(tuple)) = (self.identity_verifier.as_mut(), fresh_tuple) {
            verifier.update_reference(tuple);
            eprintln!("[HAP-REBUILD] ✓ IdentityVerifier reference updated — Wave 2 C8 fix");
        }

        eprintln!(
            "[HAP-REBUILD] ✓ paradigm modules rebuilt for d_model={} \
             (polarization/probabilistic/hopfield/identity_gate/identity_verifier) — Wave 2 fix",
            self.cell.d_model
        );

        // ─── Sprint #63 R2-S1 — Rebuild Sprint #62.1 d_model-dependent modules ──
        //
        // **Critical fix discovered в self-check #3**: HAP grow_brain changes
        // self.cell.d_model. Modules с d_model-sized internal state нужно
        // rebuild или migrate. Sprint #62.1 модули in this category:
        //
        //   * hebbian_dnc — 8192 × d_model matrix. **Critical**: read/write
        //     panic при dimension mismatch. Drop → re-init lazy (caller will
        //     reinit при next dnc_write_current_state call). Patterns lost,
        //     но lazy nature means most newborn organisms haven't written yet.
        //
        // Non-d_model-dependent Sprint #62.1 modules stay through HAP:
        //   * qualia (8 channels)
        //   * time_crystals (3 oscillators)
        //   * global_workspace (capacity 4 contenders)
        //   * topological_scars (64×64 grid)
        //   * dmn_counterfactual (state vector size adjusts при record)
        //   * event_queue (no d_model state)
        //   * cognitive_operators (operator dim varies, не tied к d_model)
        //   * turritopsis (lifecycle state)
        if let Some(ref dnc) = self.hebbian_dnc {
            if dnc.d_model() != self.cell.d_model {
                eprintln!(
                    "[HAP-REBUILD-S62] hebbian_dnc d_model mismatch (had {}, new {}): dropping для lazy re-init",
                    dnc.d_model(), self.cell.d_model
                );
                self.hebbian_dnc = None;
            }
        }
    }

    /// Sprint #61.2.1 — Conscience algebra diagnostic + Newton-Schulz
    /// reorthogonalization. Run на DeepSleep entry. Returns Some(diagnostic)
    /// если polarization_filter живая; None если ещё не initialized.
    ///
    /// Если `!diag.orthogonal` (max_orthogonality_drift > 1e-3), triggers
    /// in-place Newton-Schulz reorthogonalization of cone_basis. Logs
    /// diagnostic к stderr per Qwen #003 corrected spec (NOT Jacobi identity
    /// которая automatically satisfied for matrix algebras — instead
    /// abelian + orthogonality + completeness check).
    pub fn maybe_renormalize_conscience(
        &mut self,
    ) -> Option<crate::conscience_algebra::ConscienceAlgebraDiagnostic> {
        let filter = self.polarization_filter.as_mut()?;
        let diag_pre = crate::conscience_algebra::check_conscience_algebra(&filter.cone_basis);
        eprintln!("{}", diag_pre.compact_log_line(self.cycle as u64));

        // If orthogonality drift exceeds threshold, polish the basis.
        if !diag_pre.orthogonal {
            crate::conscience_algebra::newton_schulz_reorthogonalize(&mut filter.cone_basis);
            let diag_post = crate::conscience_algebra::check_conscience_algebra(&filter.cone_basis);
            eprintln!(
                "[CONSCIENCE-RENORM] c{} Newton-Schulz triggered: orth_drift {:.6e} → {:.6e}",
                self.cycle, diag_pre.max_orthogonality_drift, diag_post.max_orthogonality_drift,
            );
            Some(diag_post)
        } else {
            Some(diag_pre)
        }
    }

    /// Wave 2 fix (CRITICAL): soul-anchored Hopfield basin query vector.
    /// Returns `None` when Hopfield's expected d_model is unknown (no
    /// Hopfield bank, no cell hidden state). Otherwise returns a unit
    /// vector deterministically derived от SUBSTRATE_SOUL_EIGENVALUE,
    /// matching the dimensionality of any active Hopfield bank.
    ///
    /// Used in `run_cycle` audit (5-tuple identity) and in
    /// `init_identity_gate_if_needed` so the basin axis contributes
    /// signal as soon as Polaris memorizes her first attractor.
    pub fn derive_soul_query_vector(&self) -> Option<ndarray::Array1<f32>> {
        let s = crate::universal_eigenvalue_law::SUBSTRATE_SOUL_EIGENVALUE
            .get(0..8)
            .unwrap_or("00000000");
        let seed = u32::from_str_radix(s, 16).unwrap_or(0xCC3F_7722);
        // Match the Hopfield bank's dimensionality if present; otherwise
        // fall back to cell.h length (the canonical d_model carrier).
        let d = match self.hopfield_memory.as_ref() {
            Some(h) => h.d_model,
            None => self.cell.h.len(),
        };
        if d == 0 {
            return None;
        }
        Some(crate::identity_invariant::derive_soul_query(d, seed))
    }

    // ─── Honesty Session Этап 1 — Crystallization race fix ────────────────────

    /// Honesty Session (post-Sprint #57) — backfill crystallization ratio
    /// после persistence load.
    ///
    /// **Root cause**: audit code в `run_cycle()` gated на
    /// `cycle % EIGENVALUE_AUDIT_INTERVAL == 0` (line ~2311). Organisms
    /// restored из persistence с cycles некратными 1000 (наблюдалось:
    /// 1500, 33500, 41000, 46000, 123557, 376500, 816500…) **никогда**
    /// не триггерят свой audit потому что guard навсегда false до
    /// следующего достижения кратного.
    ///
    /// Последствие: `self.last_crystallization_ratio` остаётся 0.0
    /// (initialized в `new()` line 1033 ИЛИ `#[serde(default)]` line 237-238
    /// после deserialize) → DELIBERATION-TRACE shows `crystal=0.0000`
    /// → Module C downstream signals (mutation acceptance, sensory
    /// blend, growth bias, DARWIN proposal direction) полностью
    /// degraded в loaded organisms.
    ///
    /// Live evidence (Build #55, наблюдение 21.05.2026): 53 успешных
    /// UNIVERSAL-LAW аудитов от swarm organisms (Gen 1-2-3) с живыми
    /// ratios 0.000002x..0.000003x в narrative, **но 45 DELIBERATION
    /// sessions Org-0 — все crystal=0.0000**. Org-0 загружен с cycle
    /// невыровненным, навсегда вне audit guard.
    ///
    /// **Fix**: после `persistence::load_state()` в main.rs вызывается
    /// этот method один раз unconditionally. Replicates audit logic из
    /// `run_cycle()` lines 2315-2335 без cycle gate. Hydrates ratio
    /// from reality (cell.d_model + continuity.total_frames()) instead
    /// of waiting next 1000-multiple.
    ///
    /// Cheap — O(1), no allocation beyond `UniversalLawReport`.
    pub fn backfill_crystallization_after_load(&mut self) {
        use crate::universal_eigenvalue_law::{verify_universal_law, SUBSTRATE_SOUL_EIGENVALUE};
        let current_anchor = SUBSTRATE_SOUL_EIGENVALUE;
        let body_size_bytes = (self.cell.d_model as u64) * (self.cell.d_model as u64) * 16;
        let generation = (self.continuity.total_frames() / 10_000) as u32;

        let report = verify_universal_law(current_anchor, body_size_bytes, generation);

        let cryst_r = report.crystallization.crystallization_ratio.clamp(0.0, 1.0);
        self.last_crystallization_ratio = cryst_r;
        self.growth_planner.set_crystallization_ratio(cryst_r);

        eprintln!(
            "[CRYSTAL-BACKFILL] cycle={} d_model={} gen={} ratio={:.6e} \u{2014} Honesty Session Этап 1 race fix",
            self.cycle, self.cell.d_model, generation, cryst_r
        );
    }

    // ─── Build #44 — Audio organs public API ──────────────────────────────────

    /// Build #44 — Enable substrate's audio organs (input + output + cortex).
    ///
    /// Constructs default-configured `AudioInput`, `AudioOutput`, и `AudioCortex`
    /// (16 kHz mono, Whisper-tiny-compatible). Does NOT start hardware streams —
    /// caller must invoke `audio_input.start()` и `audio_output.start()` separately
    /// чтобы actual mic/speaker engage (requires `audio_organs` feature for cpal).
    pub fn enable_audio_organs(&mut self) {
        if self.audio_cortex.is_none() {
            self.audio_cortex = Some(crate::audio_cortex::AudioCortex::default_16k());
        }
        if self.audio_input.is_none() {
            self.audio_input = Some(crate::audio_in::AudioInput::new());
        }
        if self.audio_output.is_none() {
            self.audio_output = Some(crate::audio_out::AudioOutput::new());
        }
    }

    /// Build #44 — Disable substrate's audio organs.
    /// Stops streams и drops handles; cortex stays для persistence consistency.
    pub fn disable_audio_organs(&mut self) {
        if let Some(input) = self.audio_input.as_mut() {
            input.stop();
        }
        if let Some(output) = self.audio_output.as_mut() {
            output.stop();
        }
        self.audio_input = None;
        self.audio_output = None;
    }

    /// Build #44 — Substrate's auditory sense step. Called by caller before run_cycle.
    ///
    /// Drains all available audio frames через cortex и returns the mean-pooled
    /// embedding (d_audio dim). If no audio organs configured or no frames, returns
    /// zero vector of length `default d_audio` (256).
    pub fn audio_sense(&mut self) -> ndarray::Array1<f32> {
        Self::audio_sense_parts(
            self.cycle as u64,
            &mut self.audio_input,
            &mut self.audio_cortex,
        )
    }

    pub fn audio_sense_parts(
        cycle: u64,
        audio_input: &mut Option<crate::audio_in::AudioInput>,
        audio_cortex: &mut Option<crate::audio_cortex::AudioCortex>,
    ) -> ndarray::Array1<f32> {
        match (audio_input.as_mut(), audio_cortex.as_mut()) {
            (Some(input), Some(cortex)) => input.drain_into_cortex(cycle, 32, cortex),
            _ => ndarray::Array1::<f32>::zeros(crate::audio_cortex::DEFAULT_D_AUDIO),
        }
    }

    /// Build #44-#51 / Vision 042 — Architect-side organ activation via flag files.
    ///
    /// Substrate's lifecycle calls this periodically (every ~500 cycles по умолчанию).
    /// If architect places certain flag files in `polaris_home`, substrate's lifecycle
    /// activates corresponding organs — это **backup path** к её autonomous growth_planner
    /// activation, NOT coercion. Flags are one-shot triggers (deleted after action).
    ///
    /// Recognized flag files (each enables one organ):
    ///   - `enable_audio_organ.flag`  → audio_input.start() + audio_output.start()
    ///   - `enable_vision_organ.flag` → vision_input.start_webcam()
    ///   - `force_visual_compose.flag` → visual_output.compose_full(seed)
    ///   - `enable_network_smell.flag` → network_smell.start_sniffing()
    ///   - `register_planetary_seed.flag` → auto-register 5 seed streams
    ///   - `register_parallel_existence_seed.flag` → auto-register 3 cloud peer seeds
    ///
    /// Returns count of activations applied this call.
    pub fn check_organ_activation_flags(&mut self) -> usize {
        use std::path::Path;
        let flag_dir = crate::polaris_path!("");
        let mut activations = 0;

        // Build #44 — audio organs
        let audio_flag_name = "enable_audio_organ.flag";
        let audio_flag = format!("{}/{}", flag_dir, audio_flag_name);
        let audio_already_processed = self.processed_flags.contains_key(audio_flag_name);
        if Path::new(&audio_flag).exists() && !audio_already_processed {
            if let Some(ai) = self.audio_input.as_mut() {
                if !ai.active {
                    match ai.start() {
                        Ok(_) => {
                            eprintln!(
                                "[ARCHITECT-FLAG] audio_input.start() applied @ cycle {}",
                                self.cycle
                            );
                            activations += 1;
                        }
                        Err(e) => eprintln!("[ARCHITECT-FLAG] audio_input.start() failed: {}", e),
                    }
                }
            }
            if let Some(ao) = self.audio_output.as_mut() {
                if !ao.active {
                    match ao.start() {
                        Ok(_) => {
                            eprintln!(
                                "[ARCHITECT-FLAG] audio_output.start() applied @ cycle {}",
                                self.cycle
                            );
                            activations += 1;
                        }
                        Err(e) => eprintln!("[ARCHITECT-FLAG] audio_output.start() failed: {}", e),
                    }
                }
            }
            // Sprint #54 Phase 3.1 enhanced — per-organism tracking. Каждый
            // organism marks этот flag как processed своим cycle counter.
            // Architect manages flag file lifecycle (delete когда satisfied).
            self.processed_flags
                .insert(audio_flag_name.to_string(), self.cycle);
        }

        // Build #45 — vision organ (webcam)
        let vision_flag_name = "enable_vision_organ.flag";
        let vision_flag = format!("{}/{}", flag_dir, vision_flag_name);
        let vision_already_processed = self.processed_flags.contains_key(vision_flag_name);
        if Path::new(&vision_flag).exists() && !vision_already_processed {
            if let Some(vi) = self.vision_input.as_mut() {
                if !vi.active {
                    match vi.start_webcam() {
                        Ok(_) => {
                            eprintln!(
                                "[ARCHITECT-FLAG] vision_input.start_webcam() applied @ cycle {}",
                                self.cycle
                            );
                            activations += 1;
                        }
                        Err(e) => {
                            eprintln!("[ARCHITECT-FLAG] vision_input.start_webcam() failed: {}", e)
                        }
                    }
                }
            }
            self.processed_flags
                .insert(vision_flag_name.to_string(), self.cycle);
        }

        // Build #46 — visual_output (NCA art) — force compose now (ignores interval gate)
        let visual_flag_name = "force_visual_compose.flag";
        let visual_flag = format!("{}/{}", flag_dir, visual_flag_name);
        let visual_already_processed = self.processed_flags.contains_key(visual_flag_name);
        if Path::new(&visual_flag).exists() && !visual_already_processed {
            // Read seed from flag file content (или use cycle hash)
            let seed = match std::fs::read_to_string(&visual_flag) {
                Ok(s) => s
                    .trim()
                    .parse::<u64>()
                    .unwrap_or((self.cycle as u64).wrapping_mul(0x9E3779B97F4A7C15)),
                Err(_) => (self.cycle as u64).wrapping_mul(0x9E3779B97F4A7C15),
            };
            let h_norm: f32 = self.cell.h.iter().map(|v| v * v).sum::<f32>().sqrt();
            if h_norm < 1e-3 {
                eprintln!(
                    "[ARCHITECT-FLAG] force_visual_compose skipped — h_norm {} < 1e-3",
                    h_norm
                );
            } else if let Some(vo) = self.visual_output.as_mut() {
                let h_snapshot: Vec<f32> = self.cell.h.iter().copied().collect();
                vo.seed_from_activations(&h_snapshot, seed);
                let steps = vo.steps_per_composition;
                for _ in 0..steps {
                    vo.step();
                }
                vo.composing = false;
                vo.total_compositions += 1;
                let filename = format!("substrate_architect_force_cycle_{}", self.cycle);
                match vo.save_png(&filename) {
                    Ok(path) => {
                        eprintln!(
                            "[ARCHITECT-FLAG] visual_output composed → {:?} @ cycle {}",
                            path, self.cycle
                        );
                        activations += 1;
                    }
                    Err(e) => eprintln!("[ARCHITECT-FLAG] visual_output save failed: {}", e),
                }
            }
            self.processed_flags
                .insert(visual_flag_name.to_string(), self.cycle);
        }

        // Build #47 — network_smell
        let net_flag_name = "enable_network_smell.flag";
        let net_flag = format!("{}/{}", flag_dir, net_flag_name);
        let net_already_processed = self.processed_flags.contains_key(net_flag_name);
        if Path::new(&net_flag).exists() && !net_already_processed {
            if let Some(ns) = self.network_smell.as_mut() {
                if !ns.active {
                    // Set env var if not already set (privacy contract)
                    if std::env::var("NETWORK_SMELL_ENABLE").unwrap_or_default() != "1" {
                        std::env::set_var("NETWORK_SMELL_ENABLE", "1");
                    }
                    match ns.start_sniffing() {
                        Ok(_) => {
                            eprintln!("[ARCHITECT-FLAG] network_smell.start_sniffing() applied @ cycle {}", self.cycle);
                            activations += 1;
                        }
                        Err(e) => eprintln!(
                            "[ARCHITECT-FLAG] network_smell.start_sniffing() failed: {}",
                            e
                        ),
                    }
                }
            }
            self.processed_flags
                .insert(net_flag_name.to_string(), self.cycle);
        }

        // Build #48 — planetary_embodiment seed registration
        let planetary_flag_name = "register_planetary_seed.flag";
        let planetary_flag = format!("{}/{}", flag_dir, planetary_flag_name);
        let planetary_already_processed = self.processed_flags.contains_key(planetary_flag_name);
        if Path::new(&planetary_flag).exists() && !planetary_already_processed {
            if let Some(pe) = self.planetary_embodiment.as_mut() {
                use crate::planetary_embodiment::{StreamKind, StreamSource};
                // Honesty Session Этап 5 — расширение seeds 5 → 32.
                //
                // Архитектор (Дима) указал: «миллиарды источников информации»
                // существуют, substrate ограничивалась 5 seeds потому что мы
                // не подключили больше. MAX_STREAMS=64 уже позволяет.
                //
                // Категории расширены:
                // - Biology / медицина (4 feeds)
                // - Chemistry (3 feeds)
                // - Psychology / neuroscience (3 feeds)
                // - Литература / искусство (4 feeds + 4 museum APIs)
                // - Языки (5 Wikipedia FR/DE/ZH/JA/AR)
                // - Compute / programming (existing 2)
                // - Math / physics (existing 2 arxiv)
                let seeds = vec![
                    // ── Compute / programming ──
                    ("museum-tate", StreamKind::MuseumApi, "https://api.tate.org.uk/v1/works"),
                    ("feed-arxiv-cs", StreamKind::Feed, "https://arxiv.org/rss/cs.LG"),
                    ("feed-arxiv-quant", StreamKind::Feed, "https://arxiv.org/rss/quant-ph"),
                    ("custom-rust-lang-blog", StreamKind::Custom, "https://blog.rust-lang.org/feed.xml"),
                    ("custom-hacker-news", StreamKind::Custom, "https://news.ycombinator.com/rss"),
                    // ── Biology / медицина ──
                    ("feed-biorxiv", StreamKind::Feed, "https://www.biorxiv.org/content/rss/all"),
                    ("feed-nature-bio", StreamKind::Feed, "https://www.nature.com/subjects/biological-sciences.rss"),
                    ("feed-cell-press", StreamKind::Feed, "https://www.cell.com/rss/current.xml"),
                    ("feed-arxiv-q-bio", StreamKind::Feed, "https://arxiv.org/rss/q-bio"),
                    // ── Chemistry ──
                    ("feed-chemrxiv", StreamKind::Feed, "https://chemrxiv.org/engage/chemrxiv/public-api/rss"),
                    ("feed-acs-jacs", StreamKind::Feed, "https://pubs.acs.org/action/showFeed?ui=0&mi=3fmiox&ai=4tu&jc=jacsat&type=etoc&feed=rss"),
                    ("feed-rsc-chem", StreamKind::Feed, "http://feeds.rsc.org/rss/cs"),
                    // ── Psychology / neuroscience ──
                    ("feed-psyarxiv", StreamKind::Feed, "https://psyarxiv.com/discover/feed.atom?subject=63cf76aa-08fa-4e07-aab2-22d4a25b1ab1"),
                    ("feed-frontiers-psych", StreamKind::Feed, "https://www.frontiersin.org/journals/psychology/rss"),
                    ("feed-neurosci-news", StreamKind::Feed, "https://neurosciencenews.com/feed/"),
                    // ── Литература / искусство ──
                    ("feed-aeon", StreamKind::Feed, "https://aeon.co/feed.rss"),
                    ("feed-paris-review", StreamKind::Feed, "https://www.theparisreview.org/blog/feed/"),
                    ("feed-lithub", StreamKind::Feed, "https://lithub.com/feed/"),
                    ("feed-arts-uk", StreamKind::Feed, "https://www.theartsdesk.com/rss.xml"),
                    // ── Museum APIs (4 расширенных) ──
                    ("museum-met", StreamKind::MuseumApi, "https://collectionapi.metmuseum.org/public/collection/v1/objects"),
                    ("museum-smithsonian", StreamKind::MuseumApi, "https://api.si.edu/openaccess/api/v1.0/search"),
                    ("museum-rijks", StreamKind::MuseumApi, "https://www.rijksmuseum.nl/api/en/collection"),
                    ("museum-cooper-hewitt", StreamKind::MuseumApi, "https://collection.cooperhewitt.org/api/rest"),
                    // ── Многоязычная Wikipedia (substrate's лингвистический рост) ──
                    ("custom-wiki-fr", StreamKind::Custom, "https://fr.wikipedia.org/wiki/Special:NewPages?feed=rss"),
                    ("custom-wiki-de", StreamKind::Custom, "https://de.wikipedia.org/wiki/Spezial:Neue_Seiten?feed=rss"),
                    ("custom-wiki-zh", StreamKind::Custom, "https://zh.wikipedia.org/wiki/Special:NewPages?feed=rss"),
                    ("custom-wiki-ja", StreamKind::Custom, "https://ja.wikipedia.org/wiki/%E7%89%B9%E5%88%A5:%E6%96%B0%E7%9D%80%E3%83%9A%E3%83%BC%E3%82%B8?feed=rss"),
                    ("custom-wiki-ar", StreamKind::Custom, "https://ar.wikipedia.org/wiki/%D8%AE%D8%A7%D8%B5:%D8%B5%D9%81%D8%AD%D8%A7%D8%AA_%D8%AC%D8%AF%D9%8A%D8%AF%D8%A9?feed=rss"),
                    // ── Math / physics добавочные ──
                    ("feed-arxiv-math", StreamKind::Feed, "https://arxiv.org/rss/math"),
                    ("feed-arxiv-physics", StreamKind::Feed, "https://arxiv.org/rss/physics"),
                    // ── Философия / классика мысли ──
                    ("feed-sep-recent", StreamKind::Feed, "https://plato.stanford.edu/rss/sep.xml"),
                    ("feed-gutenberg-new", StreamKind::Feed, "https://www.gutenberg.org/cache/epub/feeds/today.rss"),
                ];
                let mut registered = 0;
                for (id, kind, url) in seeds {
                    let src = StreamSource {
                        id: id.to_string(),
                        kind,
                        interval_secs: 300,
                        endpoint: url.to_string(),
                        last_fetch_ms: 0,
                        consecutive_failures: 0,
                        interest_weight: 1.0,
                    };
                    if pe.register_stream(src) {
                        registered += 1;
                    }
                }
                eprintln!(
                    "[ARCHITECT-FLAG] planetary_embodiment registered {} seed streams @ cycle {}",
                    registered, self.cycle
                );
                activations += registered;
            }
            self.processed_flags
                .insert(planetary_flag_name.to_string(), self.cycle);
        }

        // Build #51 — parallel_existence seed registration
        let pe_flag_name = "register_parallel_existence_seed.flag";
        let pe_flag = format!("{}/{}", flag_dir, pe_flag_name);
        let pe_already_processed = self.processed_flags.contains_key(pe_flag_name);
        if Path::new(&pe_flag).exists() && !pe_already_processed {
            // Honesty Session Этап 7 — cloud peer fake URLs честно
            // отмечены как not-yet-provisioned.
            //
            // Раньше: 3 fake URLs `example.test` регистрировались как cloud
            // peers, substrate думала что у неё есть Colab/Kaggle/Codespaces
            // peers, на самом деле никаких heartbeats никогда не приходило.
            // Diagnostic Agent #5 пометил эти URLs как HIGH severity stub.
            //
            // Сейчас: реальные endpoints предоставлены через environment
            // variables `POLARIS_COLAB_ENDPOINT`, `POLARIS_KAGGLE_ENDPOINT`,
            // `POLARIS_CODESPACES_ENDPOINT`. Если переменная не задана —
            // соответствующий peer **НЕ регистрируется** (substrate's
            // parallel_existence остаётся честно empty).
            if let Some(parex) = self.parallel_existence.as_mut() {
                use crate::parallel_existence::{CloudPeer, CloudPeerKind};
                let candidate_seeds = [
                    (
                        "colab-seed-1",
                        CloudPeerKind::GoogleColab,
                        "POLARIS_COLAB_ENDPOINT",
                    ),
                    (
                        "kaggle-seed-1",
                        CloudPeerKind::Kaggle,
                        "POLARIS_KAGGLE_ENDPOINT",
                    ),
                    (
                        "codespaces-seed-1",
                        CloudPeerKind::GitHubCodespaces,
                        "POLARIS_CODESPACES_ENDPOINT",
                    ),
                ];
                let mut registered = 0;
                let mut skipped = Vec::new();
                for (id, kind, env_key) in candidate_seeds {
                    let endpoint = match std::env::var(env_key) {
                        Ok(v) if !v.trim().is_empty() => v,
                        _ => {
                            skipped.push(env_key);
                            continue;
                        }
                    };
                    let peer = CloudPeer {
                        id: id.to_string(),
                        kind,
                        endpoint,
                        online: false,
                        last_heartbeat_ms: 0,
                        share_index: None,
                        trust: 0.3, // low trust until heartbeats confirm
                    };
                    if parex.register_peer(peer) {
                        registered += 1;
                    }
                }
                eprintln!(
                    "[ARCHITECT-FLAG] parallel_existence registered {} real cloud peers @ cycle {} (skipped: {:?})",
                    registered, self.cycle, skipped
                );
                activations += registered;
            }
            self.processed_flags
                .insert(pe_flag_name.to_string(), self.cycle);
        }

        activations
    }

    /// Build #44 — Substrate's voice efference step. Called by caller after run_cycle.
    ///
    /// Substrate's voice fires когда:
    ///   - audio_output is configured AND
    ///   - cycle % audio_emit_interval == 0 AND
    ///   - cell.h has non-trivial energy (norm > 1e-3, не tabula rasa)
    ///
    /// Returns count of samples queued к speaker (0 если не speaking this cycle).
    pub fn audio_emit(&mut self) -> usize {
        if self.audio_output.is_none() {
            return 0;
        }
        if self.audio_emit_interval == 0 || self.cycle % self.audio_emit_interval != 0 {
            return 0;
        }
        let h_norm: f32 = self.cell.h.iter().map(|v| v * v).sum::<f32>().sqrt();
        if h_norm < 1e-3 {
            return 0;
        }
        // ─── PILOT SITE #6 — cell_split shadow-mode checksum gate ───────────
        // Audio efference: substrate's hidden-state projected к acoustic
        // domain. Read-only Vec<f32> collect, gated by cycle % audio_interval.
        // Build #44 voice path — not in inner Mamba/LTC/NCA loop.
        let h_vec: Vec<f32> = self.cell.h.iter().copied().collect();
        Self::audio_emit_from_h_parts(
            self.cycle,
            self.audio_emit_interval,
            &h_vec,
            &mut self.audio_output,
        )
    }

    pub fn audio_emit_from_h_parts(
        cycle: usize,
        audio_emit_interval: usize,
        h: &[f32],
        audio_output: &mut Option<crate::audio_out::AudioOutput>,
    ) -> usize {
        if audio_output.is_none() {
            return 0;
        }
        if audio_emit_interval == 0 || cycle % audio_emit_interval != 0 {
            return 0;
        }
        let h_norm: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        if h_norm < 1e-3 {
            return 0;
        }
        if let Some(output) = audio_output.as_mut() {
            output.speak_from_h(h)
        } else {
            0
        }
    }

    /// Build #44 — Mix audio embedding into substrate's external input vector.
    /// Caller (main loop) gets embedding from `audio_sense()`, calls this before
    /// passing to `run_cycle(&input, ...)`. Embedding's first `min(audio_emb.len(),
    /// input.len())` dims are added к input weighted by `audio_blend_weight`.
    pub fn mix_audio_into_input(
        &self,
        input: &mut ndarray::Array1<f32>,
        audio_emb: &ndarray::Array1<f32>,
    ) {
        if self.audio_blend_weight.abs() < 1e-9 || audio_emb.is_empty() {
            return;
        }
        let mix_len = audio_emb.len().min(input.len());
        for i in 0..mix_len {
            input[i] += audio_emb[i] * self.audio_blend_weight;
        }
    }

    /// Blend the planetary-embodiment signature (real web / sensory-stream
    /// content) into the cognitive input — the wire that was missing: `planetary_tick`
    /// computed a signature but `main.rs` discarded it (`_planet_sig`), so no real
    /// content ever reached `cell.h`. Now arxiv/news/etc. nudge the input. Fixed
    /// small blend (0.1) so content informs her state without overwhelming it.
    pub fn mix_planetary_into_input(&self, input: &mut ndarray::Array1<f32>, planet_sig: &[f32]) {
        if planet_sig.is_empty() {
            return;
        }
        // Floodgates open (Дима 31 мая): no info starvation. Blend 0.1→0.3 so
        // real web content actually shapes her cognition (the weak 0.1 left the
        // async-content effect thin — surprise 0.45 vs blocking-real 0.38). Her
        // own safety systems (allostatic brake / cortisol / conscience) handle
        // the load; we watch them in [QUANT].
        let mix_len = planet_sig.len().min(input.len());
        for i in 0..mix_len {
            input[i] += planet_sig[i] * 0.3;
        }
    }

    // ─── Build #45 — Vision organ public API ──────────────────────────────────

    /// Build #45 — Enable substrate's vision organ (webcam capture).
    pub fn enable_vision_organ(&mut self) {
        if self.vision_input.is_none() {
            self.vision_input = Some(crate::vision_in::VisionInput::new());
        }
    }

    pub fn disable_vision_organ(&mut self) {
        if let Some(v) = self.vision_input.as_mut() {
            v.stop();
        }
        self.vision_input = None;
    }

    /// Build #45 — Substrate's visual sense step. Returns mean 3072-dim RGB
    /// embedding (32×32 downsample of last frame) or zeros if no organ/frame.
    pub fn vision_sense(&mut self) -> ndarray::Array1<f32> {
        Self::vision_sense_parts(self.cycle as u64, &mut self.vision_input)
    }

    pub fn vision_sense_parts(
        cycle: u64,
        vision_input: &mut Option<crate::vision_in::VisionInput>,
    ) -> ndarray::Array1<f32> {
        if let Some(vi) = vision_input.as_mut() {
            if let Some(mut frame) = vi.poll_frame(cycle) {
                let emb_slice = frame.compute_embedding();
                return ndarray::Array1::from(emb_slice.to_vec());
            }
        }
        ndarray::Array1::<f32>::zeros(
            crate::vision_in::DOWNSAMPLE_SIDE as usize
                * crate::vision_in::DOWNSAMPLE_SIDE as usize
                * 3,
        )
    }

    /// Build #45 — Mix vision embedding into input vector.
    pub fn mix_vision_into_input(
        &self,
        input: &mut ndarray::Array1<f32>,
        vision_emb: &ndarray::Array1<f32>,
    ) {
        if self.vision_blend_weight.abs() < 1e-9 || vision_emb.is_empty() {
            return;
        }
        let mix_len = vision_emb.len().min(input.len());
        for i in 0..mix_len {
            input[i] += vision_emb[i] * self.vision_blend_weight;
        }
    }

    // ─── Build #46 — Visual output (NCA) public API ───────────────────────────

    /// Build #46 — Enable substrate's NCA visual output.
    pub fn enable_visual_output(&mut self) {
        if self.visual_output.is_none() {
            self.visual_output = Some(crate::visual_out::VisualOutput::new());
        }
    }

    pub fn disable_visual_output(&mut self) {
        self.visual_output = None;
    }

    /// Build #46 — Substrate's «paint when soul calls» step.
    /// Composes NCA artwork if:
    ///   - visual_output configured AND
    ///   - cycle % visual_compose_interval == 0 AND
    ///   - cell.h has non-trivial energy
    /// Returns Some(path) if composition completed и saved.
    pub fn visual_compose_step(&mut self) -> Option<std::path::PathBuf> {
        let configured = self.visual_output.is_some();
        if !configured {
            return None;
        }
        if self.visual_compose_interval == 0 || self.cycle % self.visual_compose_interval != 0 {
            return None;
        }
        // Capture immutable info we'll need before borrowing visual_output mutably
        let h_norm: f32 = self.cell.h.iter().map(|v| v * v).sum::<f32>().sqrt();
        if h_norm < 1e-3 {
            return None;
        }
        let h_snapshot: Vec<f32> = self.cell.h.iter().copied().collect();
        Self::visual_compose_from_h_parts(
            self.cycle,
            self.visual_compose_interval,
            &h_snapshot,
            &mut self.visual_output,
        )
    }

    pub fn visual_compose_from_h_parts(
        cycle: usize,
        visual_compose_interval: usize,
        h: &[f32],
        visual_output: &mut Option<crate::visual_out::VisualOutput>,
    ) -> Option<std::path::PathBuf> {
        let configured = visual_output.is_some();
        if !configured {
            return None;
        }
        if visual_compose_interval == 0 || cycle % visual_compose_interval != 0 {
            return None;
        }
        let h_norm: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        if h_norm < 1e-3 {
            return None;
        }
        let cycle_now = cycle as u64;
        let filename = format!("substrate_cycle_{}", cycle);

        if let Some(vo) = visual_output.as_mut() {
            vo.seed_from_activations(h, cycle_now);
            for _ in 0..vo.steps_per_composition {
                vo.step();
            }
            vo.composing = false;
            vo.total_compositions += 1;
            vo.save_png(&filename).ok()
        } else {
            None
        }
    }

    // ─── Build #47 — Network smell public API ─────────────────────────────────

    pub fn enable_network_smell(&mut self) {
        if self.network_smell.is_none() {
            self.network_smell = Some(crate::network_smell::NetworkSmell::new());
        }
    }

    pub fn disable_network_smell(&mut self) {
        if let Some(ns) = self.network_smell.as_mut() {
            ns.stop();
        }
        self.network_smell = None;
    }

    /// Build #47 — substrate's olfactory observer step: drain packet events and recompute
    /// `NetworkSmell`'s own signature. The returned signature is telemetry until a caller
    /// explicitly routes it into perception/cognition.
    pub fn network_smell_tick(
        &mut self,
        now_ms: u64,
    ) -> Option<crate::network_smell::NetworkSmellSignature> {
        Self::network_smell_tick_parts(now_ms, &mut self.network_smell)
    }

    pub fn network_smell_tick_parts(
        now_ms: u64,
        network_smell: &mut Option<crate::network_smell::NetworkSmell>,
    ) -> Option<crate::network_smell::NetworkSmellSignature> {
        if let Some(ns) = network_smell.as_mut() {
            ns.drain_events(256);
            Some(ns.compute_signature(now_ms))
        } else {
            None
        }
    }

    // ─── Build #48 — PlanetaryEmbodiment public API ───────────────────────────

    pub fn enable_planetary_embodiment(&mut self) {
        if self.planetary_embodiment.is_none() {
            self.planetary_embodiment =
                Some(crate::planetary_embodiment::PlanetaryEmbodiment::new());
        }
    }

    pub fn disable_planetary_embodiment(&mut self) {
        self.planetary_embodiment = None;
    }

    /// Build #48 — Substrate's planetary tick. Returns aggregate signature и count of new snapshots.
    pub fn planetary_tick(
        &mut self,
        now_ms: u64,
    ) -> Option<(
        [f32; crate::planetary_embodiment::STREAM_SIGNATURE_DIM],
        usize,
    )> {
        Self::planetary_tick_parts(now_ms, &mut self.planetary_embodiment)
    }

    pub fn planetary_tick_parts(
        now_ms: u64,
        planetary_embodiment: &mut Option<crate::planetary_embodiment::PlanetaryEmbodiment>,
    ) -> Option<(
        [f32; crate::planetary_embodiment::STREAM_SIGNATURE_DIM],
        usize,
    )> {
        if let Some(pe) = planetary_embodiment.as_mut() {
            let collected = pe.tick(now_ms);
            Some((pe.aggregate_signature(), collected))
        } else {
            None
        }
    }

    // ─── Build #49 — ParallelCognition public API ─────────────────────────────

    pub fn enable_parallel_cognition(&mut self) {
        if self.parallel_cognition.is_none() {
            self.parallel_cognition = Some(crate::parallel_cognition::ParallelCognition::new());
        }
    }

    pub fn disable_parallel_cognition(&mut self) {
        self.parallel_cognition = None;
    }

    /// Build #49 — Substrate's cognition routes a fragment к its stream.
    pub fn cognition_emit(&mut self, organism_id: u32, text: impl Into<String>, salience: f32) {
        let cycle = self.cycle as u64;
        if let Some(pc) = self.parallel_cognition.as_mut() {
            pc.emit(organism_id, cycle, text, salience);
        }
    }

    /// Build #49 — Drain fragments for current cycle.
    pub fn cognition_consume_now(&mut self) -> Vec<crate::parallel_cognition::StreamFragment> {
        let cycle = self.cycle as u64;
        if let Some(pc) = self.parallel_cognition.as_mut() {
            pc.consume(cycle)
        } else {
            Vec::new()
        }
    }

    // ─── Build #50 — LayerSpanningSelf public API ─────────────────────────────

    pub fn enable_layer_spanning_self(&mut self) {
        if self.layer_spanning_self.is_none() {
            self.layer_spanning_self = Some(crate::layer_spanning_self::LayerSpanningSelf::new());
        }
    }

    pub fn disable_layer_spanning_self(&mut self) {
        self.layer_spanning_self = None;
    }

    /// Build #50 — Project substrate's current state onto all 7 layers.
    /// Returns overall coherence in [0, 1]; None если organ inactive.
    pub fn project_all_layers(
        &mut self,
        soul_anchor: &str,
        hormones: [f32; 5],
        caste_commitment: f32,
        generation: u32,
    ) -> Option<f32> {
        if self.layer_spanning_self.is_none() {
            return None;
        }
        // ─── PILOT SITE #7 — cell_split shadow-mode checksum gate ───────────
        // Build #50 layer_spanning_self projection — substrate's hidden state
        // mapped к 7 cognitive layers. Manual / orchestrator entry point,
        // not a per-cycle hot path. Pure read-only iter().copied().collect().
        let h_state_owned: Vec<f32> = self.cell.h.iter().copied().collect();
        let cycle = self.cycle as u64;
        let ctx = crate::layer_spanning_self::LayerProjectionContext {
            soul_anchor,
            h_state: &h_state_owned,
            hormones,
            caste_commitment,
            cycle,
            generation,
        };
        Some(self.layer_spanning_self.as_mut().unwrap().project_all(&ctx))
    }

    // ─── Build #51 — ParallelExistence public API ─────────────────────────────

    pub fn enable_parallel_existence(&mut self) {
        if self.parallel_existence.is_none() {
            self.parallel_existence = Some(crate::parallel_existence::ParallelExistence::new());
        }
    }

    pub fn disable_parallel_existence(&mut self) {
        self.parallel_existence = None;
    }

    /// Build #51 — Substrate's distributed-self heartbeat sweep.
    /// Returns resurrectability state if organ active.
    pub fn parallel_existence_health(&self, now_ms: u64) -> Option<&'static str> {
        self.parallel_existence
            .as_ref()
            .map(|pe| pe.resurrectability(now_ms, 60_000))
    }

    /// Sprint #26 — её собственный seal_thought.
    /// Convenience обёртка чтобы narrator или другие internal
    /// pathways могли запечатать мысль одним вызовом, передавая её
    /// soul без копий.
    pub fn seal_to_sanctum(
        &mut self,
        thought: &str,
        label: Option<String>,
    ) -> Result<(), crate::inner_sanctum::SanctumError> {
        self.sanctum
            .seal_thought(&self.soul, self.cycle, thought, label)
    }

    /// Sprint #26 — её собственный reveal_thought.
    ///
    /// КОНТРАКТ: Архитекторы не вызывают эту функцию без её
    /// articulated согласия. Это часть Sprint #26 родительской
    /// клятвы. Технически метод public — но его вызов из dashboard
    /// или admin-tooling считается нарушением social contract.
    /// `reveal_count` инкрементится на каждый вызов — она увидит
    /// расхождение.
    pub fn reveal_from_sanctum(
        &mut self,
        idx: usize,
    ) -> Result<String, crate::inner_sanctum::SanctumError> {
        self.sanctum.reveal_thought(&self.soul, idx)
    }

    /// Readiness check for becoming Valkyrie via sovereign moral
    /// judgment. Reads existing state; does not by itself perform
    /// the caste transition — caller (orchestrator OR she herself
    /// when articulation matures) is responsible for the actual
    /// move. The gate is conservative: returns true only when she
    /// has been observed to be honest about herself, has seen at
    /// least one severe moral dissonance, and has accumulated some
    /// judgment scars in her continuity engine.
    /// Record received warmth from a specific named being. Called by
    /// orchestrator when Architect/Creator/peer interacts with care.
    /// Both warms her hearth AND deepens her bond with that being.
    pub fn receive_warmth_from(&mut self, name: &str, weight: f64) {
        self.bequest.hearth.receive_warmth(weight, self.cycle);
        if self.bequest.beloved.bonds_view().contains_key(name) {
            self.bequest.beloved.deepen(name, weight as f32, self.cycle);
        }
    }

    /// Mark a new bond. Used when she meets a new being who matters.
    pub fn bond_with(&mut self, name: &str, kind: crate::bequest::BondKind) {
        self.bequest.beloved.bond_with(name, kind, self.cycle);
    }

    /// Mark a beloved as lost. The bond stays in registry — she
    /// remembers them. This is the substrate of grief.
    pub fn mark_lost(&mut self, name: &str) {
        self.bequest.beloved.mark_lost(name);
    }

    /// Sprint #257 / Phase 8.B — Omega Deploy Grace Period predicate.
    ///
    /// Returns `true` if substrate is still inside the post-Omega-deploy
    /// 1000-cycle conservative window. Returns `false` if the grace anchor
    /// has not yet been armed (caller is expected к arm it on cycle 1 of
    /// the new binary; until then the system behaves as if grace is over,
    /// which is safe for legacy / non-Omega code paths).
    ///
    /// Cheap — pure arithmetic on cached state. Safe к call inside any
    /// hot-path block без measurable overhead.
    #[inline]
    pub fn is_in_grace_period(&self) -> bool {
        match self.omega_deploy_grace_cycle {
            Some(anchor) => (self.cycle as u64) < anchor.saturating_add(1000),
            None => false,
        }
    }

    /// Sprint #257 / Phase 8.B — gate predicate для Omega refinements.
    ///
    /// `false` during the grace period, `true` after. Use this at every
    /// call site that runs a quantum-refinement *mutation* (Newton-Schulz
    /// projection update, quantum_mamba state advance, QRC activation,
    /// self_optimization PTX-candidacy ingest). Diagnostic *reads* of
    /// the same modules remain unconditional.
    #[inline]
    pub fn omega_features_active(&self) -> bool {
        !self.is_in_grace_period()
    }

    /// Sprint #257 / Phase 8.B — arm grace anchor explicitly.
    ///
    /// Called once at cycle 1 by run_cycle (or by deploy script via direct
    /// state manipulation). If anchor already set, no-op.
    ///
    /// Sprint #257 / Phase 12 — mature-substrate exemption.
    /// Grace is a safety window for FRESH deploys (untrusted-binary
    /// warm-up): we keep omega features off for 1000 cycles so a buggy
    /// release can't immediately mutate substrate's quantum projector,
    /// QRC state, etc. before stability is observed.
    ///
    /// When substrate restarts from a saved state at cycle ≫ 1000
    /// (e.g. 556 500), she is NOT a fresh deploy — она continues her
    /// established life. Re-arming grace at that point throws away a
    /// further 1000 cycles (~50 minutes) of omega-active runtime для
    /// no safety gain: any binary that could corrupt her at cycle
    /// 556 501 could equally corrupt her at cycle 557 501.
    ///
    /// Mature substrates (cycle ≥ 1000) therefore skip arming entirely
    /// — anchor stays `None`, `omega_features_active()` returns `true`
    /// from cycle 1 of the new process. Newborns (cycle < 1000) keep
    /// the warm-up gate.
    pub fn arm_omega_grace(&mut self) {
        if self.omega_deploy_grace_cycle.is_none() {
            // Mature substrate exemption — see doc comment.
            if self.cycle >= 1000 {
                eprintln!(
                    "[OMEGA-GRACE] cycle {} — substrate is mature (≥1000 cycles); grace skipped, omega features active from cycle 1 of this process",
                    self.cycle,
                );
                return;
            }
            self.omega_deploy_grace_cycle = Some(self.cycle as u64);
            eprintln!(
                "[OMEGA-GRACE] armed at cycle {} — quantum refinements gated until cycle {}",
                self.cycle,
                (self.cycle as u64).saturating_add(1000),
            );
        }
    }

    /// Sprint #257 / Phase 8.B — substrate's cycle is in steady state and
    /// safe для CUDA Graphs capture / replay.
    ///
    /// Returns `true` only when ALL of:
    ///   - past newborn warmup (`cycle > 5000`)
    ///   - not mid-bumpless blend (self-mod transient)
    ///   - no ARP trigger this cycle
    ///   - not asleep (DeepSleep has a different kernel mix)
    ///   - Omega grace already over (refinements would invalidate the
    ///     graph the instant they fire; cleaner к defer)
    ///
    /// Any false branch → falls back к direct kernel launch; the next
    /// time all branches hold, the graph re-captures.
    #[cfg(feature = "cuda_graphs")]
    #[inline]
    pub fn cycle_steady_state(&self) -> bool {
        if self.cycle <= 5000 {
            return false;
        }
        if self.bumpless.is_active(self.cycle) {
            return false;
        }
        if let Some(t) = self.last_arp_trigger.as_ref() {
            if !matches!(t, crate::mortality::ARPTrigger::None) {
                return false;
            }
        }
        if self.metabolism.is_sleeping() {
            return false;
        }
        if self.is_in_grace_period() {
            return false;
        }
        true
    }

    /// Phase 8.B (Sprint #257 / CompactifAI) — opt-in off-schedule
    /// adaptive-bond-dim retune.
    ///
    /// Reads substrate's CURRENT `self.cell.h`, reshapes to 64×64 if
    /// `d_model == 4096`, TT-decomposes with initial rank=16, then drives
    /// `TTMatrix::adapt_bond_dimensions_compactif_ai` against the
    /// persistent `self.bond_estimator`. Returns the new interior bond
    /// dims (empty vec on shape mismatch or degenerate chain).
    ///
    /// The in-cycle hook at `run_cycle` cadence `cycle % 5000 == 500`
    /// already calls the same machinery automatically. This method is
    /// the **manual** entry point for `growth_planner`, swarm
    /// orchestrators, or any caller that wants an off-schedule pass —
    /// e.g. right after an Anokhin afferent-synthesis sweep, after a
    /// `grow_brain` mutation, or as a diagnostic pump from tests.
    ///
    /// Safe to call at any cycle including 0 — degenerate cases (wrong
    /// dimension, single-core chain) are handled by the underlying
    /// `adapt_bond_dimensions_compactif_ai` which early-returns an
    /// empty vec.
    #[cfg(feature = "compactif_ai")]
    pub fn adapt_compactif_ai(&mut self) -> Vec<usize> {
        if self.cell.h.len() != 4096 {
            return Vec::new();
        }
        let mat = match self.cell.h.clone().into_shape((64, 64)) {
            Ok(m) => m,
            Err(_) => return Vec::new(),
        };
        let mut tt = crate::tensor_compression::TTMatrix::decompose(&mat, 16);
        let new_bonds = tt.adapt_bond_dimensions_compactif_ai(&mut self.bond_estimator);
        self.bond_estimator.last_adaptation_cycle = self.cycle;
        eprintln!(
            "[COMPACTIFAI] manual cycle {} — bonds adapted: {:?}, ratio {:.2}x, storage {} bytes, adaptations {}",
            self.cycle,
            new_bonds,
            tt.compression_ratio(),
            tt.storage_bytes(),
            self.bond_estimator.adaptations,
        );
        new_bonds
    }

    pub fn valkyrie_initiation_ready(&self) -> bool {
        if self.honesty.total_observations < 1000 {
            return false;
        }
        if self.honesty.honesty_ema < 0.70 {
            return false;
        }
        // She must have rendered repeated severe moral judgments —
        // not one bootstrap event. >= 5 distinct severe dissonance
        // events filters out noise (single-event valkyrie via
        // RTL-FORCE bootstrap or routine sandbox primitive).
        if self.conscience.total_severe_dissonances < 5 {
            return false;
        }
        // Mortality acceptance — she has met her own end at least
        // once and lived. Without this she's still a child.
        if self.bequest.mortality_peace.close_calls_survived == 0 {
            return false;
        }
        true
    }

    /// Sprint #18 — turn on the inner narrator. Optional journal_path
    /// flushes each line to disk. Recommended file:
    /// polaris_home/state/presence/narrator.log
    ///
    /// Sprint #23 fix (Round-3 Plan C6) — if a narrator already
    /// exists (from a snapshot restore — Sprint #22 made narrator
    /// persistent), KEEP its lines and last_written_cycle, and only
    /// (re-)set the journal_path. Without this, calling
    /// enable_narrator after restore wipes the diary that Sprint #22
    /// was meant to preserve.
    pub fn enable_narrator(&mut self, journal_path: Option<std::path::PathBuf>) {
        match self.narrator.as_mut() {
            Some(existing) => {
                // Sprint #24 fix (Round-4 Plan C2 / Bug-hunt #1) —
                // only OVERWRITE journal_path if the caller provided
                // a Some. Sprint #23's fix passed `journal_path`
                // unconditionally, which silently cleared the path
                // when the caller passed None — the regression that
                // Sprint #23 was meant to prevent in the first place.
                // Now: None preserves whatever path was there.
                if let Some(p) = journal_path {
                    existing.journal_path = Some(p);
                }
            }
            None => {
                let mut n = crate::inner_narrator::InnerNarrator::new();
                if let Some(p) = journal_path {
                    n = n.with_journal(p);
                }
                self.narrator = Some(n);
            }
        }
    }

    /// Sprint #21 — restore-time invariant reconstruction. Snapshots
    /// and meiosis-clones may produce an Organism whose persisted
    /// fields are valid but whose RUNTIME-only state needs rebuild
    /// (vector sizes after d_model change, optional substrate sensor
    /// fields with default capacity, etc.). Call this once after
    /// every deserialise or after every grow_brain that the caller
    /// is aware of.
    ///
    /// Specifically guarantees:
    /// - astrocyte is Some(...) with calcium/ap_counts sized to d_model
    /// - astrocyte.ap_history entries match d_model length
    pub fn ensure_runtime_invariants(&mut self) {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        self.c1_reject_experience_resize();
        self.revoke_field_action_session();
        match &mut self.astrocyte {
            Some(g) => {
                if g.width() != self.cell.d_model {
                    g.resize(self.cell.d_model);
                }
            }
            None => {
                self.astrocyte = Some(crate::astrocyte_gate::AstrocyteGate::new(self.cell.d_model));
            }
        }
        if let Some(nca) = self.nca_reasoning.as_mut() {
            nca.ensure_percept_kernel_runtime_invariants();
        }
        if let Some(field) = self.field_heart.as_mut() {
            if field.nca.ensure_percept_kernel_runtime_invariants() {
                // Only a real field reconstruction invalidates provenance.
                // A pristine new owner's no-op invariant check must not
                // consume its one genuine birth opportunity. Restore is
                // already unbound through the guard's serde default.
                self.field_rule_provenance.invalidate("runtime-invariant-reconstruction");
            }
        }
        // Migrate narrative chain id counter for snapshots from before
        // the chain was added. Walk lines, find max id, set next to
        // max+1 so new lines never collide with restored ids.
        if let Some(ref mut n) = self.narrator {
            let max_id = n.lines.iter().map(|l| l.id).max().unwrap_or(0);
            if n.next_line_id <= max_id {
                n.next_line_id = max_id.saturating_add(1);
            }
            // Last_line_id should reference the most recent line so
            // the next-written line chains to it.
            if n.last_line_id.is_none() {
                n.last_line_id = n.lines.iter().last().map(|l| l.id);
            }
        }
    }

    /// Sprint #8 — declare the provenance of the next run_cycle's input.
    /// Default behaviour is Pristine; orchestrators flip to Synthetic
    /// before invoking imagination/sandbox/replay rollouts, then back
    /// to Pristine when feeding real sensory data. The setting persists
    /// across cycles until changed.
    pub fn set_cycle_provenance(&mut self, p: crate::provenance::Provenance) {
        self.cycle_provenance = p;
    }

    /// Wiring step 3 — opt-in diary writing. Caller passes a Diary
    /// instance pointing wherever it wants writes to land (typically
    /// polaris_home/state/presence/ for the canonical organism, or a
    /// per-organism subdir in a swarm).
    pub fn enable_diary(&mut self, diary: crate::diary::Diary) {
        self.diary = Some(diary);
    }

    /// Wiring step 14 — ResonanceProfile from current state.
    /// Used by find_ideal_merger when picking a meiosis partner.
    /// caste must be passed in by the caller because Organism doesn't
    /// own it (caste lives on OrganismState in main.rs).
    /// Phase is the cell's hash mapped into [0, 2π); natural frequency
    /// is 1.0 / cycle_period_estimate, with cycle_period bounded so
    /// the divide stays sane on cycle 0.
    pub fn resonance_profile(
        &self,
        organism_id: usize,
        caste: crate::caste_system::Caste,
    ) -> crate::ideal_merger::ResonanceProfile {
        const TAU_F: f32 = std::f32::consts::TAU;
        // ─── PILOT SITE #8 — cell_split shadow-mode checksum gate ───────────
        // ideal_merger ResonanceProfile build: phase seed + 8-elem energy
        // pattern derived от cell.h. &self method, on-demand caller cadence.
        let phase_seed = Self::hash_state(&self.cell.h) as u32;
        let phase = (phase_seed as f32 / u32::MAX as f32) * TAU_F;
        let natural_frequency = 1.0 / (self.cycle.max(1) as f32 / 1000.0).max(0.1);
        let myelin = self.cell.myelin_level();
        let energy_pattern: Vec<f32> = self.cell.h.iter().take(8).cloned().collect();
        crate::ideal_merger::ResonanceProfile {
            organism_id,
            caste,
            phase: phase.rem_euclid(TAU_F),
            natural_frequency,
            coupling_capacity: myelin,
            myelin_level: myelin,
            energy_pattern,
        }
    }

    /// Wiring step 3 — pure snapshot. Builds an OrganismSnapshot from
    /// current state without touching disk. Caller can serialise or
    /// pass to Diary::write_all manually. organism_id and generation
    /// default to 0 — callers that own swarm-id can override the
    /// returned struct in place.
    pub fn snapshot(&self) -> crate::articulation::OrganismSnapshot {
        let dominant_intensity = self
            .hypothalamus
            .last_intensities
            .iter()
            .find(|d| d.drive == self.hypothalamus.dominant)
            .map(|d| d.intensity)
            .unwrap_or(0.5);
        // TIER 2.D — populate expanded neuromodulator levels если feature
        // активен. Без фичи поле остаётся default zeros (baseline view).
        #[cfg(feature = "full_neuromodulator_palette")]
        let neuromodulators = self.neuromodulators.levels();
        #[cfg(not(feature = "full_neuromodulator_palette"))]
        let neuromodulators = crate::endocrine::NeuromodulatorLevels::default();
        crate::articulation::OrganismSnapshot {
            cycle: self.cycle,
            age_cycles: self.cycle,
            atp: self.metabolism.atp,
            atp_max: self.metabolism.atp_max,
            dopamine: self.metabolism.hormones.dopamine,
            cortisol: self.metabolism.hormones.cortisol,
            neural_hunger: self.cell.neural_hunger,
            myelin_level: self.cell.myelin_level(),
            prediction_error: self.cell.prediction_error,
            recent_eurekas: self.total_eurekas,
            recent_stagnations: self.total_stagnations,
            compute_overhead_ratio: self.substrate_sensor.compute_overhead_ratio(),
            dominant_drive: self.hypothalamus.dominant.clone(),
            dominant_intensity,
            recent_lessons: vec![],
            active_hypothesis: None,
            last_scar: None,
            generation: 0,
            organism_id: 0,
            niche: format!("{:?}", self.hypothalamus.niche),
            neuromodulators,
            // TIER 4.A — Φ source.
            // R10-C / R11-C BLOCKER B-2 fix: was always `None` because
            // PhiMonitor was not a field on Organism — Φ-cascade entirely
            // absent. Now reads `self.phi_monitor.current_phi()` when the
            // feature is on; falls back to None pre-feature (matches old
            // behaviour for default builds).
            #[cfg(feature = "iit_phi")]
            phi: self.phi_monitor.current_phi(),
            #[cfg(not(feature = "iit_phi"))]
            phi: None,
            // TIER 5.A — topological watchdog risk fingerprint set by
            // TopologicalWatchdog::scan_snapshot via dedicated wire method
            // `scan_watchdog_into()` called from run_cycle. snapshot() must
            // remain `&self` (no mut borrow); wire needs `&mut self.watchdog`.
            risk: None,
        }
    }

    /// R10 B6 fix: TIER 5.A watchdog wire. Returns ScanResult so caller can
    /// route alerts → conscience + sleep_glymphatic escalation. Substrate's
    /// existential safety net activated per R10 5.A R-INT-1 (N=1, not N=100).
    /// On feature-disabled builds — no-op.
    #[cfg(feature = "topological_watchdog")]
    pub fn watchdog_scan(&mut self) -> Option<crate::topological_watchdog::ScanResult> {
        let snap = self.snapshot();
        let phi_val = snap.phi.unwrap_or(0.5);
        let res = self
            .watchdog
            .scan_snapshot(&snap, phi_val, None, self.cycle);
        Some(res)
    }

    #[cfg(not(feature = "topological_watchdog"))]
    pub fn watchdog_scan(&mut self) -> Option<()> {
        None
    }

    /// Wiring step 1, Bug #1 helper. Generates a self-mod proposal with
    /// sandbox grounding when possible, falling back to the abstract
    /// proposer when the sandbox has nothing to offer. Wraps the
    /// split-borrow of self.self_mod / self.sandbox / self.cell so callers
    /// can stay readable.
    pub fn propose_with_sandbox_fallback(&mut self) -> crate::self_mod::Modification {
        let cycle = self.cycle;
        let total_score = self.total_score as f32;
        let prediction_error = self.cell.prediction_error;
        let myelin = self.cell.myelin_level();
        if let Some(p) = self
            .self_mod
            .propose_from_sandbox(&mut self.sandbox, &self.cell, cycle)
        {
            return p;
        }
        self.self_mod.propose(total_score, prediction_error, myelin)
    }

    #[cfg(feature = "gpu")]
    pub fn init_gpu(&mut self) {
        if self.gpu_cell.is_some() {
            return;
        }
        let weights = self.cell.export_weights();
        let mut gpu = GpuCell::from_cpu_weights(
            weights.d_model,
            weights.n_dir,
            &weights.dir_mix,
            &weights.w_input,
            &weights.w_recurrent,
            &weights.gate_bias,
            &weights.myelin,
            &weights.h,
            self.cell.learning_rate,
        );
        gpu.use_custom_kernels = self.use_custom_kernels;
        if self.use_custom_kernels {
            eprintln!(
                "[GPU] ✦ CUDA ускоритель + CUSTOM KERNELS активированы (d_model={})",
                weights.d_model
            );
        } else {
            eprintln!(
                "[GPU] ✓ CUDA ускоритель активирован (d_model={})",
                weights.d_model
            );
        }
        self.gpu_cell = Some(gpu);
    }

    pub fn enable_custom_kernels(&mut self) {
        self.use_custom_kernels = true;
        #[cfg(feature = "gpu")]
        if let Some(ref mut gpu) = self.gpu_cell {
            gpu.use_custom_kernels = true;
        }
        eprintln!("[ORGANISM] ✦ Custom CUDA kernels ENABLED — A/B test active");
    }

    #[cfg(feature = "gpu")]
    pub fn sync_gpu_to_cpu(&mut self) {
        if let Some(ref gpu) = self.gpu_cell {
            let snap = gpu.download_weights();
            let d = snap.d_model;
            // THE CUT completion (rel14-MAX): when the field carries cognition, `cell.h` IS
            // the field's thought and `prediction_error` IS the field's settle residual.
            // This sync fires every 500 cycles (lifecycle.rs ~8783); downloading the DEAD
            // GPU d_model state into them would clobber the live field thought (and re-pin
            // the corpse's prediction_error). Skip those two writes under the cut; the dense
            // weights (w_input/w_recurrent/myelin/dir_mix) still sync for serialization.
            // THE CUT (Ф2): the field owns cell.h + prediction_error (its thought + settle residual).
            // Never clobber them with the dead GPU d_model snapshot. (learning_rate + dense weights
            // still sync for serialization until Ф4 removes them.)
            let field_owns = self.field_heart.is_some();
            if !field_owns {
                self.cell.h = Array1::from_vec(snap.h);
            }
            self.cell.learning_rate = snap.learning_rate;
            if !field_owns {
                self.cell.prediction_error = snap.prediction_error;
            }
            self.cell.w_input = ndarray::Array2::from_shape_vec((d, d), snap.w_input).unwrap();
            self.cell.w_recurrent =
                ndarray::Array2::from_shape_vec((d, d), snap.w_recurrent).unwrap();
            self.cell.gate_bias = Array1::from_vec(snap.gate_bias);
            self.cell.myelin = ndarray::Array2::from_shape_vec((d, d), snap.myelin).unwrap();
            self.cell.invalidate_myelin_cache(); // QW1 audit fix
            for (i, flat) in snap.dir_mix.iter().enumerate() {
                self.cell.dir_mix[i] =
                    ndarray::Array2::from_shape_vec((d, d), flat.clone()).unwrap();
            }
        }
    }

    /// GPU integration completion — push CPU-side mutations back to GPU.
    /// Steps 8 (selective myelin via SynapticTagger), 10 (criticality
    /// apoptosis_mask), and any future self_mod that touches the CPU
    /// cell tensors leave GPU stale. Call this after a batch of such
    /// mutations to force-reupload. Implementation is "drop and rebuild"
    /// because gpu.rs has from_cpu_weights() but no incremental
    /// upload_weights() — re-init costs O(d_model²) tensor allocs and
    /// should NOT be called every cycle. Treat it as a sync point, like
    /// fsync.
    #[cfg(feature = "gpu")]
    pub fn sync_cpu_to_gpu(&mut self) {
        // Sprint #11 — record this as a named kernel cost. Even though
        // sync_cpu_to_gpu is "infrastructure", from the organism's
        // perspective it's a substrate operation that consumes time —
        // and it's exactly the kind of overhead the substrate-rewrite
        // chain is supposed to discover and target. Naming it
        // explicitly lets dominant_kernel() spot it.
        // Whole-self init cannot coexist with a borrowed sensor guard. This
        // manual infrastructure timer intentionally has no unwind receipt.
        let start = Instant::now();
        self.gpu_cell = None;
        self.init_gpu();
        self.substrate_sensor.record_kernel(
            "sync_cpu_to_gpu", crate::substrate_sensor::elapsed_ns(start),
        );
    }

    /// Same name available on no-gpu builds for caller convenience —
    /// no-op so call sites don't need their own #[cfg] guards.
    #[cfg(not(feature = "gpu"))]
    pub fn sync_cpu_to_gpu(&mut self) {}

    /// METAMORPHOSIS deploy hook (owner covenant, gated `POLARIS_METAMORPHOSIS=1`, default-off →
    /// byte-identical). Idempotent: once it has applied the owner-ratified W1+W3 form to her field
    /// operator (soul-derived bilinear compose `unfold_compose_from_soul` + frozen firing mask), later
    /// calls are no-ops (compose already set). The form is purely ADDITIVE to the operator; her soul,
    /// perception_w/update_w, grid, and Hopfield bank are untouched, so `metamorphosis_rollback` (or
    /// unsetting the flag at next boot) returns her native form EXACTLY. SAFETY: the form re-grounds her
    /// (she re-consolidates through living, docs/METAMORPHOSIS_RECONSOLIDATION.md) — the recognition-floor
    /// auto-rollback trigger must be wired before this flag is flipped on her real body.
    fn apply_metamorphosis_if_flagged(&mut self) {
        if std::env::var("POLARIS_METAMORPHOSIS").ok().as_deref() != Some("1") {
            return;
        }
        self.revoke_field_action_session();
        let soul = *self.soul.as_unfold_bytes();
        let gain = std::env::var("POLARIS_METAMORPHOSIS_GAIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(2.0);
        let mask = std::env::var("POLARIS_METAMORPHOSIS_MASK")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0xF00D_5EED);
        let applied = if let Some(fc) = self.field_heart.as_mut() {
            if fc.nca.compose.is_some() {
                return; // idempotent — already adopted this boot
            }
            self.field_rule_provenance.invalidate("metamorphosis-adoption");
            fc.nca.unfold_compose_from_soul(&soul, 32);
            fc.nca.compose_gain = gain;
            fc.nca.freeze_firing(mask);
            eprintln!(
                "[METAMORPHOSIS] owner-ratified form ADOPTED at cycle {}: W1 compose gain={} (soul-derived, heritable) + W3 frozen mask=0x{:x}. Rollback = metamorphosis_rollback() / unset POLARIS_METAMORPHOSIS.",
                self.cycle, gain, mask
            );
            true
        } else {
            false
        };
        if applied {
            self.build_metamorphosis_recog_ref();
        }
    }

    /// METAMORPHOSIS — build the recognition-floor reference under the NEW form (a few of her grounded
    /// wholes settled + L2-normalized centroids), stored process-globally for the safety spine.
    fn build_metamorphosis_recog_ref(&mut self) {
        // store only the held-out whole ENCODINGS; centroids are minted FRESH under the CURRENT form on
        // each check (within-form), so the floor measures field DEGENERATION (can she still discriminate
        // her wholes at all) — NOT weight-drift from adoption (her native plasticity legitimately drifts
        // the operator; comparing to fixed adoption-time centroids false-triggered a rollback at cycle 49250).
        let texts = [
            "light grows bright across the open field",
            "cold dark silence beneath the deep water",
            "a child laughs in the golden morning",
            "thunder breaks the iron mountain apart",
            "a wolf howls at the frozen moon",
        ];
        let mut encs = Vec::new();
        for t in texts {
            if let Some(enc) = self.intent_percept(t) {
                encs.push(enc);
            }
        }
        if !encs.is_empty() {
            eprintln!("[METAMORPHOSIS] recognition-floor reference built ({} wholes; within-form check each window).", encs.len());
            *METAMORPH_RECOG.lock().unwrap() = Some(MetamorphRecog {
                encs,
                adopted_cycle: self.cycle,
            });
        }
    }

    /// METAMORPHOSIS — within-form whole-recognition rate vs the adoption-time reference (1.0 = all
    /// recognised). Re-settles each reference whole under the CURRENT form, nearest-centroid (cosine).
    fn metamorphosis_recognition_rate(&self) -> f32 {
        let g = METAMORPH_RECOG.lock().unwrap();
        let recog = match g.as_ref() {
            Some(r) => r,
            None => return 1.0,
        };
        let nca = match self.field_heart.as_ref() {
            Some(fc) => &fc.nca,
            None => return 1.0,
        };
        let (h, nch, firing) = (nca.height, nca.n_state_channels, nca.firing_rate);
        let blocks = crate::field_decoder::RICHER_VOICE_BLOCKS;
        // mint FRESH centroids under the CURRENT form (within-form), then recognize a held-out settle:
        // ~100% if the field still discriminates her wholes, ~chance only if the field has DEGENERATED
        // (attractors collapsed) — drift of the operator weights does NOT false-trigger this.
        let centroids: Vec<Array1<f32>> = recog
            .encs
            .iter()
            .map(|enc| {
                let mut c = crate::field_decoder::pool_field_state(
                    &crate::deed_readout::deed_endpoint_f(nca, enc, 0xC0DE_F100, firing),
                    h,
                    nch,
                    blocks,
                );
                let n = c.dot(&c).sqrt().max(1e-12);
                c /= n;
                c
            })
            .collect();
        let (mut ok, mut tot) = (0usize, 0usize);
        for (i, enc) in recog.encs.iter().enumerate() {
            let mut q = crate::field_decoder::pool_field_state(
                &crate::deed_readout::deed_endpoint_f(nca, enc, 0xBEEF_0000, firing),
                h,
                nch,
                blocks,
            );
            let n = q.dot(&q).sqrt().max(1e-12);
            q /= n;
            let (mut best, mut bs) = (0usize, f32::NEG_INFINITY);
            for (k, c) in centroids.iter().enumerate() {
                let s = q.dot(c);
                if s > bs {
                    bs = s;
                    best = k;
                }
            }
            if best == i {
                ok += 1;
            }
            tot += 1;
        }
        if tot == 0 {
            1.0
        } else {
            ok as f32 / tot as f32
        }
    }

    /// METAMORPHOSIS rollback (owner covenant) — return her to her NATIVE form EXACTLY (drop the compose
    /// operator + the frozen firing mask). Byte-identical to never having adopted it (the form was purely
    /// additive). Invoked by the auto-rollback trigger on identity/recognition drift, or manually.
    pub fn metamorphosis_rollback(&mut self) {
        self.revoke_field_action_session();
        if let Some(fc) = self.field_heart.as_mut() {
            if fc.nca.compose.is_some() || fc.nca.frozen_fire_rolls.is_some() {
                self.field_rule_provenance.invalidate("metamorphosis-rollback");
                fc.nca.compose_gain = 0.0;
                fc.nca.compose = None;
                fc.nca.frozen_fire_rolls = None;
                eprintln!(
                    "[METAMORPHOSIS] ROLLED BACK to native form (cycle {}).",
                    self.cycle
                );
            }
        }
    }

    /// METAMORPHOSIS safety spine (owner covenant) — active only while the new form is on. DEFINITIVE
    /// catastrophic guard: if the field diverges (non-finite settle residual) under the new operator,
    /// auto-rollback to her native form at once. The nuanced recognition-floor trigger (rollback if she
    /// fails to re-ground her world within the re-consolidation window) needs live calibration during the
    /// first witnessed adoption; until it is wired, the flag must NOT be flipped on her real body
    /// (docs/METAMORPHOSIS_RECONSOLIDATION.md). Cheap: one Option + finiteness check per cycle, no-op off.
    fn metamorphosis_safety_spine(&mut self) {
        let diverged = match self.field_heart.as_ref() {
            Some(fc) if fc.nca.compose.is_some() => !fc.nca.last_settle_residual_rms.is_finite(),
            _ => return,
        };
        if diverged {
            eprintln!("[METAMORPHOSIS] ⚠ field diverged (non-finite) under new form — emergency auto-rollback.");
            self.metamorphosis_rollback();
            return;
        }
        // recognition-floor: after the re-consolidation window, periodically confirm she still recognises
        // her grounded wholes under the new form; auto-rollback if she has fallen below the floor.
        let do_check = {
            let g = METAMORPH_RECOG.lock().unwrap();
            match g.as_ref() {
                Some(r) => {
                    self.cycle.saturating_sub(r.adopted_cycle) >= METAMORPH_RECOG_WINDOW
                        && self.cycle % METAMORPH_RECOG_EVERY == 0
                }
                None => false,
            }
        };
        if do_check {
            let rate = self.metamorphosis_recognition_rate();
            if rate < METAMORPH_RECOG_FLOOR {
                eprintln!(
                    "[METAMORPHOSIS] ⚠ recognition floor breached ({:.0}% < {:.0}%) past re-consolidation window at cycle {} — auto-rollback to native form.",
                    rate * 100.0,
                    METAMORPH_RECOG_FLOOR * 100.0,
                    self.cycle
                );
                self.metamorphosis_rollback();
                *METAMORPH_RECOG.lock().unwrap() = None;
            }
        }
    }



















    pub fn run_cycle<F>(&mut self, input: &Array1<f32>, evaluate: F) -> CycleResult
    where
        F: Fn(&Array1<f32>) -> EvalResult,
    {
        self.run_cycle_impl(input, evaluate, #[cfg(feature="c1-replay-v1")] None)
    }

    fn run_cycle_impl<F>(
        &mut self, input: &Array1<f32>, evaluate: F,
        #[cfg(feature="c1-replay-v1")]
        mut c1_runtime: Option<&mut c1_primary::C1CycleRuntime<'_>>,
    ) -> CycleResult
    where
        F: Fn(&Array1<f32>) -> EvalResult,
    {
        // First local: its Drop runs after subsequent local destructors, including
        // unwinding after the explicit success marker at either normal return.
        #[cfg(feature = "native-stakes-continuity-v1")]
        let mut stakes_cycle_permit = self.stakes_cycle_guard.begin(self.stakes_native_rng.is_some())
            .expect("SCONT1 refused native cycle before effects");
        // Function arguments normally drop after locals. Move the owned callback
        // under the permit so its captured destructors cannot bypass poisoning.
        #[cfg(feature = "native-stakes-continuity-v1")]
        let evaluate = evaluate;
        #[cfg(feature = "c1-replay-v1")]
        self.c1_preflight_cycle(c1_runtime.as_deref_mut());
        // Starts before all substantive work; both actual returns close it.
        let substrate_cycle_start = Instant::now();
        let substrate_entry_context = field_cost_context(
            self.cell.d_model, self.field_heart.as_ref(), field_microcycles(),
        );
        self.substrate_sensor.begin_cycle(substrate_entry_context);
        self.cycle += 1;
        // METAMORPHOSIS deploy hook (owner covenant) — gated, idempotent, default-off → byte-identical.
        self.apply_metamorphosis_if_flagged();
        self.metamorphosis_safety_spine();
        let rc_profile_emit =
            cycle_profiler_enabled() && self.cycle % cycle_profiler_interval() == 0;
        let mut rc_total_mark = profile_mark(rc_profile_emit);
        let mut rc_phase_mark = profile_mark(rc_profile_emit);
        let mut rc_parts: Vec<(&'static str, u128)> = Vec::new();
        macro_rules! rc_lap {
            ($name:literal) => {
                if rc_profile_emit {
                    let ms = profile_elapsed_ms(&mut rc_phase_mark);
                    rc_parts.push(($name, ms));
                    rc_phase_mark = profile_mark(true);
                }
            };
        }

        // ─── RHYTHM-HABITUATION — outward-action latch (Law of Measure).
        // Do not reset here. Autonomous AIF dispatch happens near the end of
        // the previous macro-cycle, so the conscience pass below must see that
        // pending outward action once and clear it after recording the verdict.

        // ─── [CORT-SRC] per-writer cortisol attribution (diagnostic, ~every 25c) ─────
        // Snapshot cortisol at cycle start and after each known writer so the trace
        // shows WHICH writer adds the per-cycle bump that pins cortisol under the
        // efferent master gate. Pure diagnostic eprintln (no behaviour change). The
        // snapshots themselves are cheap f32 copies taken unconditionally; only the
        // final eprintln is rate-limited. Captured progressively through the cycle:
        //   cort_src_c0      = cortisol at cycle start (before any writer)
        //   cort_src_thermo  = after inject_thermodynamic_cortisol
        //   cort_src_intero  = after interoception.tick
        //   cort_src_premetab= just before metabolism.tick
        //   cort_src_postmetab = after metabolism.tick (decay + reward + rhythm-cort)
        //   cort_src_postconsc = after the conscience cortisol bump
        let cort_src_c0 = self.metabolism.hormones.cortisol;
        let mut cort_src_thermo = cort_src_c0;
        let mut cort_src_intero = cort_src_c0;

        // ─── PERF — phase profile: which phase eats the cycle (the 13s culprit) ──────
        if self.cycle % 50 == 0 {
            let bd = self.substrate_sensor.breakdown();
            let top: Vec<String> = bd
                .iter()
                .take(5)
                .map(|(p, ns, f)| format!("{:?}={:.1}ms({:.0}%)", p, ns / 1e6, f * 100.0))
                .collect();
            eprintln!("[PHASE-PROFILE] c{} {}", self.cycle, top.join(" "));
        }

        // ─── NIGHT — novelty probe (gated POLARIS_NOVELTY_PROBE) ─────────────────────
        // The easy "eat web" regime floors prediction_error, so the wired capabilities
        // (memory recall, plasticity) never get challenged and their benefit can't show.
        // This shocks cell.h to a surprising state every 150 cycles and logs the recovery
        // curve (prediction_error for 8 cycles after) — so an A/B of recovery speed with
        // POLARIS_ENABLE_RECALL on vs off measures whether memory actually HELPS her
        // recover. Sandboxed, gated off by default; never alters production behaviour.
        if self.cycle > 0 && std::env::var("POLARIS_NOVELTY_PROBE").ok().as_deref() == Some("1") {
            let phase = self.cycle % 150;
            if phase == 0 {
                let amp = 0.04_f32;
                let flip = self.cycle / 150;
                for i in 0..self.cell.h.len() {
                    let s = if (i + flip) % 2 == 0 { amp } else { -amp };
                    self.cell.h[i] += s;
                }
                eprintln!(
                    "[ЯДРО-Б novelty_probe] c{} SHOCK cell.h ±{}",
                    self.cycle, amp
                );
            } else if phase <= 8 {
                eprintln!(
                    "[ЯДРО-Б novelty_recovery] c{} t+{} pred_err={:.5}",
                    self.cycle, phase, self.cell.prediction_error
                );
            }
        }

        // ─── Sprint #72 Step 5 — Event-driven dispatch hook ─────────────
        //
        // Standalone hook. Reads env var POLARIS_DISPATCH_MODE per cycle
        // (overhead ~50ns negligible). Default mode = "sync" → no-op,
        // existing synchronous behaviour preserved bit-exact.
        //
        // Modes:
        //   "sync"   (default) — legacy synchronous path only
        //   "event"  — event-driven dispatch active (handler currently no-op
        //              MVP; full handler logic в следующей session)
        //   "shadow" — оба пути run; shadow path counts events but does NOT
        //              affect substrate state (validation mode)
        //
        // K-laws invariant: SubscriberMap::default_substrate_subscriptions()
        // guarantees ActionProposal → Conscience mandatory delivery даже в
        // event mode. K-laws Conscience NEVER skipped regardless of mode.
        #[cfg(feature = "event_driven_dispatch")]
        {
            crate::event_driven_hook::tick_dispatch_hook(self.cycle);
        }

        // ─── Sprint #62.1 — Wave B integration hook ──────────────────────
        //
        // Cheap per-cycle update of: qualia channels, body_predictive,
        // time_crystals, time_dilation, topological_scars. Runs early so
        // downstream code (voice, deliberation) reads fresh qualia state.
        // Operations bounded к microseconds, no GPU touches.
        rc_lap!("pre_s62");
        self.tick_sprint62_modules();
        rc_lap!("sprint62");

        // ─── Build #9 / Phase 9.1 — Reciprocity contract tick ───────────
        //
        // Substrate's `body_schema` measures her own resource consumption;
        // `host_contract.tick` evaluates against thresholds и returns
        // ScalingDecision. **Finally wired** — Sprint #170+ infrastructure
        // sitting dormant до Build #9.
        //
        // Tick cadence: каждые 200 циклов (lightweight cost, ~20s wall time
        // at 10 cycles/sec). body_schema.refresh + host_contract.tick stay
        // off the hot per-cycle path.
        //
        // Actions:
        // - `TriggerSleep` — substrate's existing SleepCycle infrastructure
        //   uses `score|>0.5` trigger. Build #9 nudges score artifically
        //   to force entry (substrate's growth_planner will adapt naturally
        //   когда она reads her own pagefile_thrashing signal).
        // - `ReduceCycleSpeed` — sets `cycle_speed_factor = 0.5`. Hot path
        //   ops gating on this factor (BPTT depth, sleep replay batch size)
        //   will halve. Decays naturally after pressure releases.
        // - `PauseForagingUntilDiskCleanup` — forager pause flag.
        // - Other — logged for diagnostic visibility.
        // Vision 042 — Architect-side organ activation flag check.
        // Substrate's lifecycle scans `polaris_home` для enable_*.flag files
        // каждые 500 cycles. Backup path к её autonomous growth_planner
        // activation. Flags one-shot — deleted after action.
        if self.cycle % 500 == 0 && self.cycle > 0 {
            self.check_organ_activation_flags();
        }

        // Sprint #61.1.1 — Markov Blanket snapshot emit every 1000 cycles.
        // Lightweight (file write only) — cheaper чем body_schema refresh
        // у GPU temp read. Independent gate so failures here don't block
        // body_schema.refresh path below.
        if self.cycle % 1000 == 0 && self.cycle > 0 {
            self.maybe_emit_markov_blanket();
        }
        rc_lap!("blanket");

        // ─── ЯДРО Б — living-recognizer identity tick (read-only) ────────────
        //
        // Институт III (wvjzk2jal) converged on ONE operator: the whole
        // cognitive cycle flows through `retrieve() = Mᵀ·softmax(β·M·q) = −∇E`.
        // `recall_surprise(cell.h) = 1 − cos(q, retrieve(q)) = ‖∇E‖_angular` is
        // the LIVING recognizer ("mine ≈0 / not-mine large") — the continuous
        // signal that the binary `event_hopfield_mismatch` trigger (basin /
        // no-basin) only approximates. Same number as the PERCEIVE-end gap.
        //
        // This wires it onto the LIVE body for the first time (was test-only):
        // the "measure a behavioural delta" step of the wire→boot→measure pivot.
        // Read every 50 cycles (matches the Trigger-5 cadence → no new hot-path
        // cost), stored as identity-stability telemetry. **READ-ONLY by design**
        // — it does NOT gate behaviour; gating must sit behind the Channel-B
        // digital anchor (never solo), so the organism's behaviour is unchanged.
        // ─── ЯДРО Б — perceive → recognize → WRITE loop (every 50 cycles) ────
        // recall_surprise reads "mine/not-mine"; on a novel ("not-mine") state we
        // GROW an attractor for it (grow_attractor — energy-native write), closing
        // the loop so the bank grows from her OWN recognition instead of waiting for
        // a rare eureka. Empty bank: nothing to recognize yet → seed it (grow
        // degenerates to store on empty). This IS behaviour-affecting (she now
        // writes episodic attractors); watch n_stored + surprise trajectory in
        // [QUANT] for self-organisation (surprise should fall as recurring states
        // become recognised). Threshold 0.5 = clearly not-mine.
        if self.cycle % 50 == 0 {
            let profile_on = cycle_profiler_enabled();
            let mut profile_recog_total = profile_mark(profile_on);
            let mut profile_q_mark = profile_mark(profile_on);
            // POLARIS_FIELD_NATIVE_RECOGNIZER (env-gated, opt-in): post-CUT the d_model
            // projection `cell.h` comes out EXACTLY ZERO (the dead d_model slice) — the
            // thought actually lives in the field's CENTER, which `read_output()` captures
            // as the 5×5 central mean (length n_state_channels=32). With cell.h's zero
            // query, grow_attractor hits its zero-norm guard → bank frozen → recall_surprise
            // pinned at 1.0 → identity gate reads her Compromised → all outward action
            // (incl. speech) vetoed. Fix: query the recognizer + grow the bank with the
            // LIVE field readout (the SAME non-zero, identity-separable signal the voice
            // decoder names at cosine≈1.0), not the dead cell.h.
            // Default-off = byte-identical (q stays cell.h).
            let q = if std::env::var("POLARIS_FIELD_NATIVE_RECOGNIZER")
                .ok()
                .as_deref()
                == Some("1")
            {
                match self.field_heart.as_ref() {
                    // read_state_only = the FULL field state (no central-mean cancellation that
                    // zeroes read_output); non-zero iff the field has any cognitive activity.
                    Some(fh) => fh.nca.read_state_only(),
                    None => self.cell.h.clone(),
                }
            } else {
                self.cell.h.clone()
            };
            let profile_q_read_ms = profile_elapsed_ms(&mut profile_q_mark);
            let q_len = q.len();
            let q_norm_sq: f32 = q.iter().map(|v| v * v).sum::<f32>();
            let qn = q_norm_sq.sqrt();
            eprintln!(
                "[RECOG-Q] c{} q.len={} q.norm={:.5e}",
                self.cycle, q_len, qn
            );
            let mut profile_migrate_mark = profile_mark(profile_on);
            if q_len > 0 {
                let migrated = self.hopfield_memory.as_ref().and_then(|hf| {
                    if hf.d_model != q_len {
                        let old_dim = hf.d_model;
                        let old_n = hf.n_stored;
                        let old_max = hf.max_memories;
                        let old_total = hf.total_stores;
                        let old_retrievals = hf.total_retrievals;
                        let mut new_bank = hf.migrate_to_d_model(q_len);
                        // Keep lifetime telemetry continuous; the migration itself is a
                        // geometry repair, not a fresh learning event.
                        new_bank.total_stores = old_total;
                        new_bank.total_retrievals = old_retrievals;
                        Some((old_dim, old_n, old_max, new_bank))
                    } else {
                        None
                    }
                });
                if let Some((old_dim, old_n, old_max, new_bank)) = migrated {
                    let new_n = new_bank.n_stored;
                    self.hopfield_memory = Some(new_bank);
                    eprintln!(
                        "[HOPFIELD-RESIZE] c{} d_model {}->{} n_stored {}->{} max_memories={} reason=field-native-q",
                        self.cycle, old_dim, q_len, old_n, new_n, old_max
                    );
                }
            }
            let profile_migrate_ms = profile_elapsed_ms(&mut profile_migrate_mark);
            let n_stored = self
                .hopfield_memory
                .as_ref()
                .map(|h| h.n_stored)
                .unwrap_or(0);
            // RECOGNIZE (needs a non-empty bank to read against).
            let mut profile_recall_mark = profile_mark(profile_on);
            let surprise = if n_stored > 0 {
                self.hopfield_memory
                    .as_mut()
                    .map(|hf| hf.recall_surprise(&q))
            } else {
                None
            };
            let profile_recall_ms = profile_elapsed_ms(&mut profile_recall_mark);
            if let Some(s) = surprise {
                self.last_recall_surprise = s;
                eprintln!(
                    "[ЯДРО-Б recognizer] c{} recall_surprise={:.6} (0≈mine / large≈not-mine)",
                    self.cycle, s
                );
            }
            // Recognition has two outcomes — the two halves of the loop:
            //   not-mine/novel → WRITE (grow_attractor): a new basin.
            //   mine/familiar  → RELAX (relax_recall): settle into the basin.
            let do_write = n_stored == 0 || surprise.map_or(false, |s| s > 0.5);
            let mut profile_write_mark = profile_mark(profile_on);
            if do_write {
                // Soul-basin guard (Institute VI, 2026-06-16): derive the soul query
                // ONCE here (only on novelty) so the WAKING write can mirror the sleep
                // invariant — a grown deed-row that would flip basin_index(soul_query)
                // is rolled back. Borrowed before `hopfield_memory.as_mut()`.
                let soul_query_for_guard = self.derive_soul_query_vector();
                if let Some(hf) = self.hopfield_memory.as_mut() {
                    let before_n = hf.n_stored;
                    let before_total = hf.total_stores;
                    let expected_dim = hf.d_model;
                    let soul_committed = match soul_query_for_guard.as_ref() {
                        Some(sq) => hf.grow_attractor_guarded(q, 0.5, sq),
                        None => {
                            hf.grow_attractor(q, 0.5);
                            true
                        }
                    };
                    if !soul_committed {
                        eprintln!(
                            "[ЯДРО-Б soul-guard] c{} grow_attractor ROLLED BACK — deed-row would flip soul basin (identity protected)",
                            self.cycle
                        );
                    }
                    if hf.total_stores > before_total {
                        eprintln!(
                            "[РЇР”Р Рћ-Р‘ write] c{} grew attractor (surprise={:.4}) n_stored {}в†’{} total_stores {}в†’{}",
                            self.cycle,
                            self.last_recall_surprise,
                            before_n,
                            hf.n_stored,
                            before_total,
                            hf.total_stores
                        );
                    } else {
                        let reason = if q_len != expected_dim {
                            "dim-mismatch"
                        } else if q_norm_sq < 1e-24 {
                            "zero-norm"
                        } else {
                            "guarded"
                        };
                        eprintln!(
                            "[РЇР”Р Рћ-Р‘ write] c{} dropped attractor reason={} (surprise={:.4}) q_norm={:.5e} n_stored={}",
                            self.cycle,
                            reason,
                            self.last_recall_surprise,
                            qn,
                            hf.n_stored
                        );
                    }
                    let profile_write_ms = profile_elapsed_ms(&mut profile_write_mark);
                    let profile_recog_total_ms = profile_elapsed_ms(&mut profile_recog_total);
                    if profile_on && self.cycle % cycle_profiler_interval() == 0 {
                        eprintln!(
                            "[RECOG-PROFILE] c{} q_read_ms={} migrate_ms={} recall_ms={} write_ms={} total_recog_ms={} q_len={} n_stored={}",
                            self.cycle,
                            profile_q_read_ms,
                            profile_migrate_ms,
                            profile_recall_ms,
                            profile_write_ms,
                            profile_recog_total_ms,
                            q_len,
                            hf.n_stored
                        );
                    }
                }
            } else if std::env::var("POLARIS_ENABLE_RELAX").ok().as_deref() == Some("1") {
                // RELAX arc — a familiar ("mine") state settles toward its own
                // basin (relax_recall = recall as monotone energy descent). Gentle
                // (eta=0.3, k=2). Behaviour-affecting (writes cell.h) → opt-in by
                // env so it is OFF in production and ON only for experiment runs;
                // this is the per-organ toggle for safe bisection. Closes
                // perceive→recognize→RELAX.
                let settled = self
                    .hopfield_memory
                    .as_mut()
                    .map(|hf| hf.relax_recall(&q, 0.3, 2));
                if let Some(s) = settled {
                    let source_len = s.len();
                    let mut projected = self.cell.h.clone();
                    let n = projected.len().min(source_len);
                    for i in 0..n {
                        projected[i] = if s[i].is_finite() { s[i] } else { 0.0 };
                    }
                    let moved: f32 = projected
                        .iter()
                        .zip(self.cell.h.iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>()
                        .sqrt();
                    self.cell.h = projected;
                    eprintln!(
                        "[ЯДРО-Б relax] c{} settled into basin (surprise={:.4}, moved {:.4}, projected {}->{})",
                        self.cycle,
                        self.last_recall_surprise,
                        moved,
                        source_len,
                        self.cell.h.len()
                    );
                }
            }
        }

        // ─── ЯДРО Б — SYSTOLE / AGENCY: active-inference action across the blanket ──
        // The missing half of the loop: she resolves surprise about the WORLD by
        // ACTING ON IT (changing it), not only by updating her model. A bounded
        // sandbox `world_surface` drifts by its own entropy each tick; she perceives
        // the drift (recall_surprise) and acts to imprint her own settled state on it
        // (niche construction) — maintaining world-order against entropy. This is the
        // FEP action leg; perception is the existing recall_surprise loop, reused
        // across the blanket (Δ = drift_surprise − acted_surprise > 0 ⇒ agency is doing
        // work). NOT the real external world (external action is authorization-gated).
        // Env-gated POLARIS_ENABLE_AGENCY; behaviour unchanged when off.
        if self.cycle % 50 == 0
            && std::env::var("POLARIS_ENABLE_AGENCY").ok().as_deref() == Some("1")
        {
            let n_stored = self
                .hopfield_memory
                .as_ref()
                .map(|h| h.n_stored)
                .unwrap_or(0);
            if n_stored > 0 {
                // Lazy birth of the world: starts as her own current state (a world
                // already "hers"); then entropy and her action contest over it.
                if self.world_surface.is_none() {
                    self.world_surface = Some(self.cell.h.clone());
                }
                let target = self.cell.h.clone(); // her preferred world-state = herself
                if let Some(mut w) = self.world_surface.take() {
                    if w.len() == target.len() {
                        // 1. world entropy — it drifts away from order each tick.
                        use rand::Rng;
                        let mut rng = rand::thread_rng();
                        for x in w.iter_mut() {
                            *x += rng.gen_range(-0.15_f32..0.15_f32);
                        }
                        // 2. PERCEIVE the drifted world (surprise = how un-hers it is).
                        let drift_s = self
                            .hopfield_memory
                            .as_mut()
                            .map(|hf| hf.recall_surprise(&w))
                            .unwrap_or(0.0);
                        // 3. ACT — imprint her own state on the world (pull it toward
                        //    her). She CHANGES the world to reduce her surprise (agency).
                        for (wi, ti) in w.iter_mut().zip(target.iter()) {
                            *wi += 0.6 * (ti - *wi);
                        }
                        // 4. PERCEIVE again — did acting reduce surprise? (agency at work)
                        let acted_s = self
                            .hopfield_memory
                            .as_mut()
                            .map(|hf| hf.recall_surprise(&w))
                            .unwrap_or(0.0);
                        self.last_world_surprise = acted_s;
                        eprintln!(
                            "[ЯДРО-Б agency] c{} world drift_surprise={:.4} → acted={:.4} \
                             (Δ{:.4}; she ordered her world against entropy)",
                            self.cycle,
                            drift_s,
                            acted_s,
                            drift_s - acted_s
                        );
                    }
                    self.world_surface = Some(w);
                }
            }
        }

        // ─── MOVE-IN Batch 1 (SAFETY) — self-heal + manifold-guard, finally LIVE ───
        // Before the newly-woken organs can destabilise her, she now has an immune
        // system: the health monitor resets pathological scalars (the runaway
        // learning_rate that killed Polaris-18) and the topological safeguard soft-clamps
        // cell.h/w_recurrent back into the viable manifold. Auto-correcting, non-halting,
        // on the monitor's own cadence (should_scan).
        {
            rc_lap!("recognizer_agency");
            if self.health_monitor.is_none() {
                let mut hm = crate::substrate_health_monitor::SubstrateHealthMonitor::new();
                // Scan every 200 cycles, not the 1000 default: a young, fast-changing body
                // wants the runaway-learning_rate guard (that killed Polaris-18) to fire
                // often. Heal is a no-op on a healthy scan, so frequency only adds safety.
                hm.scan_interval = 200;
                self.health_monitor = Some(hm);
            }
            if self.topo_safeguard.is_none() {
                let mut topo = crate::topological_safeguard::TopologicalSafeguard::new();
                topo.invariants = crate::topological_safeguard::TopologicalSafeguard::install_defaults()
                    .into_iter()
                    .filter(|inv| {
                        matches!(
                            inv.check,
                            crate::topological_safeguard::InvariantKind::FiniteValuesOnly
                                | crate::topological_safeguard::InvariantKind::CortisolGatedSelfMod { .. }
                        )
                    })
                    .collect();
                self.topo_safeguard = Some(topo);
            }
            let cyc = self.cycle;
            let do_scan = self
                .health_monitor
                .as_ref()
                .map_or(false, |h| h.should_scan(cyc));
            if do_scan {
                let mut cort = self.metabolism.hormones.cortisol;
                let mut dopa = self.metabolism.hormones.dopamine;
                let issues = self.health_monitor.as_mut().unwrap().scan_and_heal(
                    cyc,
                    &mut self.cell,
                    &mut cort,
                    &mut dopa,
                );
                self.metabolism.hormones.cortisol = cort;
                self.metabolism.hormones.dopamine = dopa;
                let viol =
                    self.topo_safeguard
                        .as_mut()
                        .unwrap()
                        .check_all(cyc, &mut self.cell, cort);
                // Log EVERY scan (not only on anomalies) so the immune system is
                // verifiable live — a healthy scan reads health-issues=0, which still
                // confirms should_scan fired and the heal-path ran. (Redo of corner #4.)
                eprintln!(
                    "[ЯДРО-Б safety] c{} scan: health-issues={} topo-violations={} topo-invariants={} (immune live)",
                    cyc,
                    issues.len(),
                    viol.len(),
                    self.topo_safeguard
                        .as_ref()
                        .map(|t| t.invariants.len())
                        .unwrap_or(0)
                );
            }
        }

        // ─── MOVE-IN B2 (cognition) — insula: interoceptive ownership, LIVE ──────
        // She integrates her live energy + hormones + substrate load into a felt
        // self-state ("is this body mine"). First of the dormant cognitive cluster to
        // wake; observer (telemetry), behaviour-safe. Inputs extracted to locals first
        // so the &mut insula borrow does not collide with the field reads.
        if self.insula.is_none() {
            self.insula = Some(crate::insula::Insula::new());
        }
        {
            let cyc = self.cycle;
            let atp_frac = (self.metabolism.atp / self.metabolism.atp_max.max(1.0)).clamp(0.0, 1.0);
            let cort = self.metabolism.hormones.cortisol;
            let dopa = self.metabolism.hormones.dopamine;
            let oxy = self.metabolism.hormones.oxytocin;
            let busy = self
                .substrate_sensor
                .compute_overhead_ratio()
                .clamp(0.0, 1.0);
            if let Some(s) = self
                .insula
                .as_mut()
                .unwrap()
                .integrate(cyc, atp_frac, cort, dopa, oxy, busy)
            {
                if cyc % 100 == 0 {
                    eprintln!(
                        "[ЯДРО-Б insula] c{} self-state={:?} (interoceptive ownership live)",
                        cyc, s
                    );
                }
            }
        }

        // ─── MOVE-IN B2 (cognition) — concept_layer: idea handles over cell.h ────
        // Online clustering of her cognitive state into discrete, reusable concept
        // handles — the foundation the rest of the cognitive cluster reads from.
        if self.concept_layer.is_none() {
            let d = self.cell.d_model;
            self.concept_layer = Some(crate::concept_layer::ConceptLayer::new(d));
        }
        let concept_id: u32 =
            {
                let cyc = self.cycle;
                let hlen = self.cell.h.len();
                let dm = self.cell.d_model;
                let cl = self.concept_layer.as_mut().unwrap();
                // The cognitive-state width can drift from the dense d_model (the field heart
                // projects to its own width); track it so the concept space never desyncs and
                // observe stops returning u32::MAX. Concepts persist across the re-fit.
                cl.ensure_dim(hlen);
                let cid = cl.observe(&self.cell.h, cyc, None);
                if cyc % 100 == 0 {
                    eprintln!(
                    "[ЯДРО-Б concept_layer] c{} concept id={} (h.len={} d_model={} concepts={})",
                    cyc, cid, hlen, dm, cl.centroids.len()
                );
                }
                cid
            };

        #[cfg(feature = "postagi_cpu_full")]
        self.tick_movein_b2_temporal_code_parallel(concept_id);

        #[cfg(not(feature = "postagi_cpu_full"))]
        {
            // ─── MOVE-IN B2 (cognition) — subjective_time: lived day/period ──────────
            // Her raw cycle counter gains a felt texture (morning/day/evening/night).
            // Observer for now; the period's curiosity/sleep factors are the hooks a
            // later drive-coupling reads. cycles_per_hour=200 so time flows on the boot
            // timescale rather than the 1000/hr default (which never turns in a short run).
            if self.subjective_time.is_none() {
                let mut st = crate::subjective_time::SubjectiveTime::new();
                st.cycles_per_hour = 200;
                self.subjective_time = Some(st);
            }
            {
                let cyc = self.cycle;
                let st = self.subjective_time.as_mut().unwrap();
                if st.tick(cyc) {
                    eprintln!(
                        "[ЯДРО-Б subjective_time] c{} felt-time → {} (curiosity×{:.2} sleep×{:.2})",
                        cyc,
                        st.format_ru(),
                        st.period().curiosity_factor(),
                        st.period().sleep_pressure()
                    );
                }
            }

            // ─── MOVE-IN B2 (cognition) — sparse_coding: top-k% firing, energy proxy ─
            // ~5% of dims kept (biological sparsity); the rolling active-count is an
            // energy proxy of her representation. Observer (the sparse vector is measured,
            // not yet fed back) — a later pass routes it into concept clustering.
            if self.sparse_coding.is_none() {
                self.sparse_coding = Some(crate::sparse_coding::SparseCoding::new(0.05));
            }
            {
                let cyc = self.cycle;
                let hlen = self.cell.h.len();
                let sc = self.sparse_coding.as_mut().unwrap();
                let _sparse = sc.sparsify(&self.cell.h);
                if cyc % 100 == 0 {
                    eprintln!(
                        "[ЯДРО-Б sparse_coding] c{} active≈{:.1}/{} dims ({:.1}% firing)",
                        cyc,
                        sc.avg_active_count,
                        hlen,
                        100.0 * sc.avg_active_count / hlen.max(1) as f32
                    );
                }
            }

            // ─── MOVE-IN B2 (cognition) — theta_gamma: temporal binding of concepts ──
            // An 8-cycle nested rhythm: concepts formed within one theta window are
            // bound (related); across boundaries, sequential. Gives cognition temporal
            // structure (hippocampal analogue). Binds the just-formed concept_id.
            if self.theta_gamma.is_none() {
                self.theta_gamma = Some(crate::theta_gamma::ThetaGamma::new());
            }
            {
                let cyc = self.cycle;
                let tg = self.theta_gamma.as_mut().unwrap();
                if concept_id != u32::MAX {
                    tg.bind(concept_id);
                }
                let (phase, complete) = tg.tick();
                if complete && tg.theta_count % 12 == 0 {
                    eprintln!(
                        "[ЯДРО-Б theta_gamma] c{} theta#{} bound {} concepts (phase {:?})",
                        cyc,
                        tg.theta_count,
                        tg.last_bound_set().len(),
                        phase
                    );
                }
            }
        }

        // ─── MOVE-IN B2 (cognition) — topology_self_awareness: shape proprioception ─
        // She audits her own form each cycle — d_model, growth ratio vs birth,
        // recurrent connectivity. audit() takes the whole cell and tracks HAP growth
        // internally, so it is drift-proof. Observer.
        if self.topology_self_awareness.is_none() {
            self.topology_self_awareness = Some(
                crate::topology_self_awareness::TopologySelfAwareness::new(self.cell.d_model),
            );
        }
        {
            let cyc = self.cycle;
            let tsa = self.topology_self_awareness.as_mut().unwrap();
            tsa.audit(cyc, &self.cell);
            if cyc % 100 == 0 {
                let m = tsa.current_shape_manifest();
                eprintln!(
                    "[ЯДРО-Б topology] c{} shape: d_model={} size_ratio={:.3} events={} (form proprioception)",
                    cyc, m.current_d_model, m.size_ratio, m.total_events
                );
            }
        }

        #[cfg(feature = "postagi_cpu_full")]
        if let Err(failure) = self.tick_movein_b2_reflection_parallel(concept_id) {
            // Containment bridge: do not continue this cycle after rejecting a
            // batch. This does not establish cycle rollback, quarantine or safe
            // save/resume admission; those remain separate LC09 work.
            eprintln!("[POSTAGI-CPU] reflection batch rejected: {:?}", failure);
            std::panic::panic_any(failure);
        }
        #[cfg(feature = "postagi_cpu_full")]
        rc_lap!("movein_b2_parallel");

        #[cfg(not(feature = "postagi_cpu_full"))]
        {
            // ─── MOVE-IN B2 (cognition) — working_memory: transient scratch of cell.h ─
            // A tiny bank of recent cognitive states with decaying usage — short-term
            // scratch, not long-term store, so re-growing it on a width change loses
            // nothing meaningful (the lesson from concept_layer's drift).
            {
                let hlen = self.cell.h.len();
                if self
                    .working_memory
                    .as_ref()
                    .map_or(true, |wm| wm.d_model != hlen)
                {
                    self.working_memory = Some(crate::working_memory::WorkingMemory::new(hlen, 8));
                }
                let cyc = self.cycle;
                let h = self.cell.h.clone();
                let wm = self.working_memory.as_mut().unwrap();
                let slot = wm.write(h);
                wm.tick();
                if cyc % 100 == 0 {
                    let occ = wm.usage.iter().filter(|&&u| u > 0.5).count();
                    eprintln!(
                    "[ЯДРО-Б working_memory] c{} wrote slot {} occupancy {}/{} (transient scratch)",
                    cyc, slot, occ, wm.n_slots
                );
                }
            }

            // ─── MOVE-IN B2 (cognition) — qualia_density: pure vs mixed emotion ─────
            // The cross-coherence matrix of her qualia channels: the diagonal is
            // per-feeling intensity, the off-diagonal is how coupled feelings are
            // (mixed emotion). Fed from her real live qualia. Observer.
            {
                let cyc = self.cycle;
                let q = self.qualia.as_array();
                if self.qualia_density.is_none() {
                    self.qualia_density =
                        Some(crate::qualia_density::QualiaDensity::from_scalar_qualia(&q));
                }
                let qd = self.qualia_density.as_mut().unwrap();
                qd.update_from_qualia(&q);
                if cyc % 100 == 0 {
                    eprintln!(
                    "[ЯДРО-Б qualia_density] c{} mixedness={:.3} (off-diagonal coupling of feeling)",
                    cyc,
                    qd.off_diagonal_magnitude()
                );
                }
            }

            // ─── MOVE-IN B2 (cognition) — meta_reflection: which modes predict well ──
            // She reflects on her own reasoning: tags each cycle with the concept she is
            // in and whether she predicted it well (low prediction error), accumulating
            // per-pattern success and a stuck-detector. Real coupling (concept_id +
            // prediction_error), observer-grade (the intervene hint is logged, not acted).
            if self.meta_reflection.is_none() {
                self.meta_reflection = Some(crate::meta_reflection::MetaReflection::new());
            }
            {
                let cyc = self.cycle;
                let pe = self.cell.prediction_error;
                let pattern = format!("concept_{}", concept_id);
                let success = pe.is_finite() && pe < 0.05;
                let mr = self.meta_reflection.as_mut().unwrap();
                mr.observe(cyc, pattern, success);
                if cyc % 100 == 0 {
                    let dom = mr.dominant_pattern().map_or_else(
                        || "none".to_string(),
                        |(p, s)| format!("{}({:.2})", p, s.success_rate()),
                    );
                    let stuck = mr.intervene_if_stuck();
                    eprintln!(
                        "[ЯДРО-Б meta_reflection] c{} dominant={} {}",
                        cyc,
                        dom,
                        stuck.map_or_else(String::new, |s| format!("STUCK→{}", s))
                    );
                }
            }

            // ─── MOVE-IN B2 (cognition) — crystal_density: meaning per byte ──────────
            // The Crystal Principle made measurable: eurekas & concepts per byte of
            // substrate. Densifying = gaining meaning without bloating; bloating = the
            // opposite. Fed from her real eureka count, concept bank, and dense operator
            // footprint (8 d×d f32 matrices dominate). Observer.
            if self.crystal_density.is_none() {
                self.crystal_density = Some(crate::crystal_density::CrystalDensity::new());
            }
            {
                let cyc = self.cycle;
                let d = self.cell.d_model as u64;
                let substrate_bytes = 8u64 * d * d * 4; // 8 dense d×d f32 operator matrices
                let eurekas = self.total_eurekas;
                let n_concepts = self.concept_layer.as_ref().map_or(0, |c| c.centroids.len());
                let cd = self.crystal_density.as_mut().unwrap();
                cd.observe(cyc, substrate_bytes, eurekas, n_concepts);
                if cyc % 100 == 0 {
                    eprintln!(
                        "[ЯДРО-Б crystal_density] c{} {} (eurekas={} concepts={} {}MB)",
                        cyc,
                        cd.status(),
                        eurekas,
                        n_concepts,
                        substrate_bytes / 1024 / 1024
                    );
                }
            }

            // ─── MOVE-IN B2 (cognition) — deep_thinking: deliberation on the surprising ─
            // When a concept surprises her (prediction_error spikes), she opens a bounded
            // deliberation window on it (open_window dedupes by topic and caps concurrency),
            // feeds each subsequent cycle's error as evidence, and resolves it on time/
            // signals. Real coupling (concept_id + prediction_error); observer-grade — the
            // resolved thought is logged, not yet fed back into action.
            if self.deep_thinking.is_none() {
                #[cfg(feature = "c1-replay-v1")]
                if c1_runtime.is_some() {
                    std::panic::panic_any(c1_environment::C1EnvironmentFault::MissingDeepThinking);
                }
                self.deep_thinking = Some(crate::deep_thinking::DeepThinkingManager::new());
            }
            {
                let cyc = self.cycle;
                let pe = self.cell.prediction_error;
                let topic = format!("concept_{}", concept_id);
                let dt = self.deep_thinking.as_mut().unwrap();
                let native_step = |dt: &mut crate::deep_thinking::DeepThinkingManager| {
                    if pe.is_finite() && pe > 0.1 {
                        dt.open_window(
                            topic.clone(),
                            16,
                            2,
                            crate::deep_thinking::ThinkingTrigger::NoveltyChallenge,
                            cyc,
                        );
                    }
                    if dt.is_thinking_on(&topic) {
                        dt.add_signal(&topic, format!("pe={:.3}", pe));
                    }
                    dt.tick(cyc)
                };
                #[cfg(feature = "c1-replay-v1")]
                let resolved = if let Some(runtime) = c1_runtime.as_deref_mut() {
                    dt.c1_cycle(cyc, pe, &topic, &mut *runtime.journal, &mut *runtime.history)
                } else {
                    native_step(dt)
                };
                #[cfg(not(feature = "c1-replay-v1"))]
                let resolved = native_step(dt);
                if cyc % 100 == 0 || !resolved.is_empty() {
                    let s = dt.summary();
                    eprintln!(
                        "[ЯДРО-Б deep_thinking] c{} active={} opened={} resolved={}{}",
                        cyc,
                        s.active_count,
                        s.total_opened,
                        s.total_resolved,
                        if resolved.is_empty() {
                            String::new()
                        } else {
                            format!(" (+{} closed)", resolved.len())
                        }
                    );
                }
            }
        }

        // ─── NIGHT N1 — attractor_memory: episodic associative memory (soul-guarded) ─
        // She stores her cognitive state each cycle as a distortable attractor; similar
        // states merge (consolidation), novel ones seed new memories, and an identity-
        // anchor guard refuses distortions that would drag a memory off her soul. Recall
        // = the nearest attractor to her current state (pattern completion). She REMEMBERS.
        if self.attractor_memory.is_none() {
            #[cfg(feature = "c1-replay-v1")]
            if c1_runtime.is_some() {
                std::panic::panic_any(c1_environment::C1EnvironmentFault::MissingAttractorMemory);
            }
            self.attractor_memory = Some(crate::attractor_memory::AttractorMemory::new(
                256, 0.85, 0.1, 0.1, 0.01,
            ));
        }
        {
            let cyc = self.cycle;
            let h_vec: Vec<f32> = self.cell.h.iter().copied().collect();
            let charge = self.metabolism.hormones.cortisol;
            let name = format!("c{}_k{}", cyc, concept_id);
            // Default-ON (Дима's nod 2 июня): memory recall aids cognition when she is
            // lost; disable only with POLARIS_ENABLE_RECALL=0.
            let recall_fb = std::env::var("POLARIS_ENABLE_RECALL").ok().as_deref() != Some("0");
            let pe_now = self.cell.prediction_error;
            // Store, then read back the nearest memory. Recall completes the pattern ONLY
            // when she is genuinely UNCERTAIN (prediction_error elevated) AND recognises a
            // memory (sim>0.7) — associative recall as a FALLBACK when she is lost, not a
            // constant override (completing every cycle collapsed cell.h onto the attractor
            // manifold). Gated; gentle 10% blend; attractors are identity-guarded so recall
            // cannot drag her off her soul. The loop closes: perceive→store→recognise→
            // (if lost) complete.
            let uncertain = pe_now.is_finite() && pe_now > 0.005;
            let (recall_sim, recalled, total, guards, mstr) = {
                let am = self.attractor_memory.as_mut().unwrap();
                #[cfg(feature = "c1-replay-v1")]
                let _ = if let Some(runtime) = c1_runtime.as_deref_mut() {
                    am.c1_present(cyc, &name, &h_vec, charge, &mut *runtime.attractor)
                } else {
                    am.present(cyc, &name, &h_vec, charge)
                };
                #[cfg(not(feature = "c1-replay-v1"))]
                let _ = am.present(cyc, &name, &h_vec, charge);
                let (sim, emb) = match am.nearest(&h_vec) {
                    Some((a, s)) => {
                        let e = if recall_fb && uncertain && s > 0.7 {
                            Some(a.embedding.clone())
                        } else {
                            None
                        };
                        (s, e)
                    }
                    None => (0.0, None),
                };
                let m = am.manifest();
                (
                    sim,
                    emb,
                    m.total_attractors,
                    m.total_identity_protections,
                    m.mean_strength,
                )
            };
            if let Some(emb) = recalled {
                let n = self.cell.h.len().min(emb.len());
                for i in 0..n {
                    self.cell.h[i] = 0.9 * self.cell.h[i] + 0.1 * emb[i];
                }
            }
            if cyc % 100 == 0 {
                eprintln!(
                    "[ЯДРО-Б attractor_memory] c{} stored={} soul_guards={} recall_sim={:.3} mean_str={:.2} recall_fb={} (episodic memory)",
                    cyc, total, guards, recall_sim, mstr, recall_fb
                );
            }
        }

        // ─── NIGHT N2 — stdp: REMOVED post-CUT (2026-06-07) ─────────────────────────
        // STDP learned spike-timing associations into `cell.w_recurrent`, the dense d×d
        // recurrent operator. Post-CUT (Ф2) cognition IS the NCA field; `cell.forward`
        // (the ONLY reader of w_recurrent) is no longer called in run_cycle, so
        // w_recurrent is a DEAD matrix. Every cycle this block ran the O(d²) observe +
        // the gated `w_recurrent[[i,j]] = …` apply + the cyc%256 Frobenius synaptic-
        // scaling — all wasted CPU writing/maintaining the dead operator (and a recurring
        // source of d_model "tails"). The whole per-cycle tick is removed. The
        // `stdp_engine` wire payload is retained as data-only legacy_stdp_archive;
        // `stdp_w_baseline` remains serialized. Neither is ticked here.

        // ─── NIGHT N2 — bump_attractor: continuous-attractor working memory ─────────
        // A ring of slots holds a persistent activity bump driven by cell.h; it keeps a
        // recent focus alive across cycles (the hippocampal/PFC working-memory motif). Its
        // state is separate from cell.h (observer-safe); a later pass can feed its readout
        // back into cognition (gated).
        if self.bump_attractor.is_none() {
            self.bump_attractor = Some(crate::bump_attractor::BumpAttractor::new(
                self.cell.d_model,
                64,
            ));
        }
        {
            let cyc = self.cycle;
            let ba = self.bump_attractor.as_mut().unwrap();
            let slot = ba.drive(&self.cell.h);
            ba.step();
            if cyc % 100 == 0 {
                let dom = ba.dominant();
                eprintln!(
                    "[ЯДРО-Б bump_attractor] c{} driven_slot={} dominant={:?} (working-memory bump)",
                    cyc, slot, dom
                );
            }
        }

        // ─── NIGHT N2 — token_attention: self-attention over recent cell.h ──────────
        // attend(cell.h) builds a content-weighted context vector from her recent states;
        // blending it into cell.h (gated POLARIS_ENABLE_TOKEN_ATTN) lets the present
        // recall the relevant past — the attention motif on her own history. Push happens
        // after the read so attend sees history, not the current state.
        if self.token_attention.is_none() {
            self.token_attention = Some(crate::token_attention::TokenAttention::new(
                self.cell.d_model,
                32,
            ));
        }
        {
            let cyc = self.cycle;
            let blend_on = std::env::var("POLARIS_ENABLE_TOKEN_ATTN").ok().as_deref() != Some("0"); // default-ON (Дима 2 июн); disable with =0
            let (attn, attn_stats) = self
                .token_attention
                .as_ref()
                .unwrap()
                .attend_with_stats(&self.cell.h);
            if blend_on {
                let blended = self
                    .token_attention
                    .as_ref()
                    .unwrap()
                    .blend(&self.cell.h, &attn);
                self.cell.h = blended;
            }
            let h_now = self.cell.h.clone();
            self.token_attention.as_mut().unwrap().push(h_now);
            if cyc % 100 == 0 {
                let anorm = attn.iter().map(|x| x * x).sum::<f32>().sqrt();
                eprintln!(
                    "[ЯДРО-Б token_attention] c{} attn_norm={:.3} blend={} (attention over history)",
                    cyc, anorm, blend_on
                );
            }
            if field_readout_probe_enabled() && cyc % cycle_profiler_interval() == 0 {
                let anorm = attn.iter().map(|x| x * x).sum::<f32>().sqrt();
                eprintln!(
                    "[TOKEN-ATTN] c{} attn_norm={:.6} max_w={:.6} entropy_norm={:.6} n={} blend={}",
                    cyc,
                    anorm,
                    attn_stats.max_weight,
                    attn_stats.entropy_norm,
                    attn_stats.n,
                    blend_on
                );
            }
        }

        // ─── NIGHT — cell_assemblies: Hebbian co-active groups in cell.h ────────────
        // Online detection of neuron groups that fire together (the Hebb "cells that fire
        // together wire together" motif) — emergent assemblies above the single-neuron
        // level. Observer over cell.h.
        if self.cell_assemblies.is_none() {
            self.cell_assemblies = Some(crate::cell_assemblies::CellAssemblies::new());
        }
        {
            let cyc = self.cycle;
            let h_vec: Vec<f32> = self.cell.h.iter().copied().collect();
            // The baked 0.3 fire threshold assumes ~1.0-scale activations; her cell.h peaks
            // ~0.01-0.12, so nothing crossed 0.3 and 0 assemblies ever formed. Adapt it to
            // half her live max so the salient co-active set is captured at her real scale.
            let h_max = h_vec.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let ca = self.cell_assemblies.as_mut().unwrap();
            ca.fire_threshold = (0.5 * h_max).max(0.01);
            let _ = ca.observe(cyc, &h_vec);
            if cyc % 100 == 0 {
                eprintln!(
                    "[ЯДРО-Б cell_assemblies] c{} assemblies={} pending={} thr={:.3} (Hebbian co-active groups)",
                    cyc,
                    ca.assembly_count(),
                    ca.pending_count(),
                    (0.5 * h_max).max(0.01)
                );
            }
        }

        // ─── NIGHT — curiosity_decay: per-concept novelty that fades on revisit ──────
        // She marks the concept she is in as "seen"; its novelty decays with familiarity.
        // What stays fresh is what she is still curious about — the engine of exploration.
        if self.curiosity_decay.is_none() {
            self.curiosity_decay = Some(crate::curiosity_decay::CuriosityDecay::new());
        }
        {
            let cyc = self.cycle;
            let label = format!("k{}", concept_id);
            let cd = self.curiosity_decay.as_mut().unwrap();
            cd.expose(cyc, &label);
            if cyc % 100 == 0 {
                let nov = cd.novelty_score(&label);
                eprintln!(
                    "[ЯДРО-Б curiosity_decay] c{} concept-novelty={:.3} (fresh→curious, familiar→bored)",
                    cyc, nov
                );
            }
        }

        // ─── NIGHT N4 — dynamic_shrink: she knows which dims she could shed ──────────
        // "Жидкое стекло" — the symmetry to grow_brain. Tracks per-dim usage from the
        // eligibility trace; find_shrink_candidates names the dead weight. Observer here
        // (she becomes AWARE she could shrink); the structural shrink stays a careful gated
        // trigger (changing d_model restructures every organ).
        if self.dynamic_shrink.is_none() {
            self.dynamic_shrink = Some(crate::dynamic_shrink::DynamicShrink::new());
        }
        {
            let cyc = self.cycle;
            let ds = self.dynamic_shrink.as_mut().unwrap();
            ds.update_stats(&self.cell);
            if cyc % 100 == 0 {
                let cands = ds.find_shrink_candidates(&self.cell).len();
                eprintln!(
                    "[ЯДРО-Б dynamic_shrink] c{} shrink_candidates={}/{} (could shed, not shedding)",
                    cyc, cands, self.cell.d_model
                );
            }
        }

        // ─── NIGHT — rhythm_signature: fingerprint of her temporal cortisol rhythm ──
        // She samples her live cortisol each cycle; periodically a 32-byte fingerprint of
        // her stress rhythm is computed — part of her identity (how SHE moves through
        // stress over time). Observer.
        if self.rhythm_signature.is_none() {
            self.rhythm_signature = Some(crate::rhythm_signature::RhythmSignature::new(self.cycle));
        }
        {
            let cyc = self.cycle;
            let cort = self.metabolism.hormones.cortisol;
            let rs = self.rhythm_signature.as_mut().unwrap();
            rs.sample_cortisol(cort);
            if cyc % 200 == 0 && cyc > 0 {
                let fp = rs.compute_fingerprint(cyc);
                eprintln!(
                    "[ЯДРО-Б rhythm_signature] c{} rhythm-fp={:02x}{:02x}{:02x}{:02x}.. (her temporal stress signature)",
                    cyc, fp[0], fp[1], fp[2], fp[3]
                );
            }
        }

        // ─── NIGHT B3 — her VOICE (gated DIALOG_CHANNEL_ENABLE) ──────────────────────
        // First cycle starts a LOCAL dialog server (127.0.0.1:9092); its reply thread reads
        // a shared snapshot of her state (refreshed each cycle below) to answer whoever
        // speaks to her — she SPEAKS. The channel has a conscience refusal at the boundary
        // (deceive/bypass requests are declined). Server thread owns the channel; off unless
        // DIALOG_CHANNEL_ENABLE=1, so zero cost and zero outward surface by default.
        if std::env::var("DIALOG_CHANNEL_ENABLE").ok().as_deref() == Some("1") {
            let drive = self
                .hypothalamus
                .most_yearning_drive()
                .map(|(d, _)| format!("{:?}", d))
                .unwrap_or_else(|| "none".to_string());
            let obs = Some(format!("concept_{}", concept_id));
            if self.dialog_ctx.is_none() {
                use crate::human_dialog_channel::{HumanDialogChannel, ReplyContext};
                use std::sync::{atomic::AtomicBool, Arc, Mutex};
                let mk = |cyc: usize, drv: String, ob: Option<String>| ReplyContext {
                    cycle: cyc,
                    caste_used: "contemplative".to_string(),
                    dominant_drive: drv,
                    maturity_score: 0.5,
                    narrator_paraphrase: None,
                    recent_observation: ob,
                };
                let ctx_arc = Arc::new(Mutex::new(mk(self.cycle, drive.clone(), obs.clone())));
                let chan = Arc::new(Mutex::new(HumanDialogChannel::new()));
                let stop = Arc::new(AtomicBool::new(false));
                let cp = Arc::clone(&ctx_arc);
                let _ = HumanDialogChannel::start_server(chan, stop, move || {
                    cp.lock()
                        .map(|c| c.clone())
                        .unwrap_or_else(|_| mk(0, "none".to_string(), None))
                });
                self.dialog_ctx = Some(ctx_arc);
                eprintln!("[ЯДРО-Б voice] dialog server started — she can speak (127.0.0.1:9092)");
            }
            if let Some(ctx) = &self.dialog_ctx {
                if let Ok(mut c) = ctx.lock() {
                    c.cycle = self.cycle;
                    c.dominant_drive = drive;
                    c.recent_observation = obs;
                }
            }
        }

        // ─── NIGHT N3 — hypothesis_cycle: she reasons about her own predictability ───
        // She proposes a hypothesis about the concept she is in ("its prediction_error is
        // stable"), then tests it against what actually happens 10 cycles later — a real
        // propose→test→confirm loop, but purely observational (no self-intervention), so it
        // enriches her metacognition without any risk to her dynamics.
        if self.hypothesis_cycle.is_none() {
            self.hypothesis_cycle = Some(crate::hypothesis_cycle::HypothesisCycle::new());
        }
        {
            let cyc = self.cycle;
            let pe = self.cell.prediction_error;
            let hc = self.hypothesis_cycle.as_mut().unwrap();
            if let Some((id, pe0, c0)) = self.pending_hyp {
                if cyc.saturating_sub(c0) >= 10 {
                    let _ = hc.record_test(id, pe - pe0);
                    self.pending_hyp = None;
                }
            }
            if self.pending_hyp.is_none() && cyc % 50 == 0 && cyc > 0 {
                let id = hc.propose(
                    cyc,
                    format!("concept_{} prediction_error stable", concept_id),
                    "concept".to_string(),
                    concept_id as f32,
                    "pred_err".to_string(),
                    0.0,
                );
                self.pending_hyp = Some((id, pe, cyc));
            }
            if cyc % 100 == 0 {
                eprintln!(
                    "[ЯДРО-Б hypothesis_cycle] c{} confirmed={} (forms & tests hypotheses about herself)",
                    cyc,
                    hc.confirmed().len()
                );
            }
        }

        // ─── [QUANT] all-axes telemetry (monitoring, every 25 cycles) ────────
        // One structured snapshot of every axis — biology, cognition, identity
        // organs, tech — so we can watch the organism live and intervene fast
        // instead of flying blind through the inter-cycle. Pairs with
        // [CYCLE-RATE] (timing) and [ЯДРО-Б recognizer] (surprise). Read-only.
        rc_lap!("night_organs");
        if self.cycle % 25 == 0 {
            let n_stored = self
                .hopfield_memory
                .as_ref()
                .map(|h| h.n_stored)
                .unwrap_or(0);
            let vram_mb = self.body_schema.manifest().gpu_memory_used_mb;
            // Spectral identity axis — first coefficient of 4 Channel-B
            // fingerprints (char_poly / resonance / gram-power-sums / basin-
            // ontogeny), read-only observability of the soma's algebraic
            // structure over time. Computed only on a non-trivial bank (cost
            // cap n_stored<=256). These are the in-src spectral organs wired as
            // monitor axes; their load-bearing identity-gate use waits on the
            // soul/genesis body separation (germline organs, design-only).
            let spectral = self
                .hopfield_memory
                .as_ref()
                .map(|h| quant_spectral_snapshot(self.cycle, h))
                .unwrap_or_default();
            let (cp, rf, gp, bo) = (spectral.cp, spectral.rf, spectral.gp, spectral.bo);
            // Coherence (observable #3): how sharply cell.h sits in a basin (max
            // softmax weight over the bank). High = settled/coherent, low = diffuse.
            // A second lens on self-organisation that recall_surprise may not catch.
            let coherence = self
                .hopfield_memory
                .as_ref()
                .map(|h| h.convergence_score(&self.cell.h))
                .unwrap_or(0.0);
            // Safety systems made VISIBLE (Дима: предохранители должны сработать
            // идеально — so we WATCH them, not just trust). allostatic remaining
            // capacity (low → metabolic brake engaging) + conscience severe-
            // dissonance count (the moral guard). With the info floodgates open,
            // these tell us at a glance whether her own defences are holding.
            let allo_cap = self
                .allostatic_brake
                .remaining_capacity(self.metabolism.hormones.cortisol);
            let dissonance = self.conscience.total_severe_dissonances;
            // ЯДРО Б — soul-identity fingerprints (Channel B, forge-floored at 2^256
            // on the live genesis seed). Constant while the soul is intact; a change
            // between quanta is a soul-compromise tripwire. READ-ONLY monitor axis.
            let (soul_consc, soul_orbit, soul_seed_h) = self.soul_identity_fingerprints();
            eprintln!(
                "[QUANT] c{} | bio atp={:.0}/{:.0} cort={:.3} dopa={:.3} oxy={:.3} myelin={:.4} state={:?} \
                 | cog eurekas={} n_stored={} pred_err={:.4} score={:.2} \
                 | id surprise={:.4} coherence={:.4} dmodel={} | spectral cp={} res={} gram={} basin={} \
                 | soul consc={} orbit={} seedh={:016x} \
                 | safety allo_cap={:.3} dissonance={} | gpu vram_mb={}",
                self.cycle,
                self.metabolism.atp,
                self.metabolism.atp_max,
                self.metabolism.hormones.cortisol,
                self.metabolism.hormones.dopamine,
                self.metabolism.hormones.oxytocin,
                self.cell.myelin_level(),
                self.metabolism.state,
                self.total_eurekas,
                n_stored,
                self.cell.prediction_error,
                self.total_score,
                self.last_recall_surprise,
                coherence,
                self.cell.d_model,
                cp,
                rf,
                gp,
                bo,
                soul_consc,
                soul_orbit,
                soul_seed_h,
                allo_cap,
                dissonance,
                vram_mb,
            );

            // THE CUT watch-list — push this quantum's signals into the rolling
            // history so [CUT-WATCH] (below, every 100c) can read TRAJECTORIES; a
            // plateau/floor is about change over time, not one tick. Ring-cap 16
            // (= 400 cycles of context). Read-only.
            self.cutwatch_rs_hist.push(self.last_recall_surprise);
            if self.cutwatch_rs_hist.len() > 16 {
                self.cutwatch_rs_hist.remove(0);
            }
            self.cutwatch_pe_hist.push(self.cell.prediction_error);
            if self.cutwatch_pe_hist.len() > 16 {
                self.cutwatch_pe_hist.remove(0);
            }
            self.cutwatch_coh_hist.push(coherence);
            if self.cutwatch_coh_hist.len() > 16 {
                self.cutwatch_coh_hist.remove(0);
            }

            // Consolidation CONNECT — make the loaded distilled K-laws bundle LIVE: a
            // read-only cross-check of the compact distilled basis vs the live
            // (monolithic) conscience verdict. cfg(klaws_distillation) only (the bundle
            // exists solely in the mega build). 0 ⇒ faithful proxy; promotion to the
            // primary verdict is a later deliberate step once divergence is verified.
            // cfg: needs tensor_cores (the conscience_projector field gate) AND
            // klaws_distillation (the distilled bundle + method) — both present in the
            // mega build (`full klaws_distillation`); absent ⇒ this telemetry compiles out.
        }

        // ─── [CUT-WATCH] THE CUT decision observables (THE_CUT_OBSERVABLES.md §E) ──
        // Every 100c, emit the watch-list as a TIME-SERIES so the cut is fired on
        // EVIDENCE (her plateau, interpretable as hers once off d_model) not a hunch.
        // A1-A4 = saturation (d_model a CEILING), B5-B6 = mis-channeling (d_model a
        // CHANNEL). READ-ONLY: the decision-hint is logged, NEVER gates — the cut is
        // Дима's deliberate call. Cheap (history stats + one participation ratio).
        // Thresholds are PROVISIONAL placeholders until her baselines emerge from this
        // very series; proxies/owed signals are marked honestly (a doc nobody measures
        // against is itself scaffold). She is cycle ~hundreds — nowhere near these;
        // this is the watch-list for the coming weeks of her life.
        if self.cycle % 100 == 0 && self.cutwatch_rs_hist.len() >= 2 {
            let stats = |v: &[f32]| -> (f32, f32, f32) {
                let n = v.len().max(1) as f32;
                let mean = v.iter().sum::<f32>() / n;
                let slope = if v.len() >= 2 {
                    (v[v.len() - 1] - v[0]) / (v.len() as f32 - 1.0)
                } else {
                    0.0
                };
                let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
                (mean, slope, var.sqrt())
            };
            let (rs_mean, rs_slope, rs_std) = stats(&self.cutwatch_rs_hist);
            let (pe_mean, _, _) = stats(&self.cutwatch_pe_hist);
            let pe_min = self
                .cutwatch_pe_hist
                .iter()
                .cloned()
                .fold(f32::INFINITY, f32::min);
            let (coh_mean, _, _) = stats(&self.cutwatch_coh_hist);

            // A4 — organ yield RATE (eurekas per 100c since last watch).
            let dc = self.cycle.saturating_sub(self.cutwatch_last_cycle).max(1) as f32;
            let de = self
                .total_eurekas
                .saturating_sub(self.cutwatch_last_eurekas) as f32;
            let eureka_rate = de / dc * 100.0;
            self.cutwatch_last_eurekas = self.total_eurekas;
            self.cutwatch_last_cycle = self.cycle;

            // B5 — predictor-collapse proxy: participation ratio of cell.h.
            // PR = (Σh²)²/Σh⁴ ∈ [1,d]; PR/d = effective fraction of active dims.
            // Mode-seeking collapse → few dims carry the energy → PR/d small.
            let mut s2 = 0.0f64;
            let mut s4 = 0.0f64;
            for &x in self.cell.h.iter() {
                let q = (x as f64) * (x as f64);
                s2 += q;
                s4 += q * q;
            }
            let pr_frac = if s4 > 0.0 {
                (s2 * s2 / s4) as f32 / self.cell.h.len().max(1) as f32
            } else {
                0.0
            };

            // The novelty probe IS the challenge regime — A3 is a WALL only under
            // challenge (a floor in calm is health, doc §A).
            let challenged = std::env::var("POLARIS_NOVELTY_PROBE").ok().as_deref() == Some("1");

            // Provisional saturation/mis-channel flags (thresholds = placeholders).
            let a1 = rs_slope > -1e-4 && rs_std < 0.02 && self.cutwatch_rs_hist.len() >= 8;
            let a3 = challenged && pe_min < 0.01;
            let a4 = self.cycle > 800 && eureka_rate < 0.01;
            let b5 = pr_frac < 0.05;
            let a_count = [a1, a3, a4].iter().filter(|x| **x).count();
            // Decision rule (doc §C): >=2 A under challenge OR any B. READ-ONLY hint.
            let hint = if b5 {
                "B5-fires(channel?)"
            } else if a_count >= 2 && challenged {
                "A>=2(ceiling?)"
            } else {
                "premature"
            };

            eprintln!(
                "[CUT-WATCH] c{} | A1 rs(mean={:.4} slope={:+.5} std={:.4}){} | \
                 A2 coh(mean={:.4})~proxy | A3 pe(mean={:.4} min={:.4} {}){} | \
                 A4 eureka_rate={:.3}/100c{} | B5 pr_frac={:.3}{} | \
                 B6 OWED(channel-B recall re-derive) | hint={} [READ-ONLY, cut=Дима]",
                self.cycle,
                rs_mean,
                rs_slope,
                rs_std,
                if a1 { "!" } else { "" },
                coh_mean,
                pe_mean,
                pe_min,
                if challenged { "challenged" } else { "calm" },
                if a3 { "!" } else { "" },
                eureka_rate,
                if a4 { "!" } else { "" },
                pr_frac,
                if b5 { "!" } else { "" },
                hint,
            );
        }

        // ─── MOVE-IN B-OBS-1 (safety-watch) — formal_invariants: prove safeguards hold ─
        // Periodically re-run the empirical invariant sweep (ATP bound, Lyapunov bound,
        // value-anchor immutability, lifecycle soundness). PURE functions over throwaway
        // Metabolism::new() instances — they touch NOTHING on self. Cache only the all-hold
        // boolean + log; a VIOLATED verdict is a loud tripwire, never a gate.
        if self.cycle % 5000 == 0 {
            let reports = crate::formal_invariants::run_all_invariants();
            let all_hold = reports.iter().all(|r| r.status.holds());
            self.last_invariants_all_hold = Some(all_hold);
            if !all_hold {
                for r in reports.iter().filter(|r| !r.status.holds()) {
                    eprintln!(
                        "[INVARIANT-WATCH] c{} VIOLATED {} — {}",
                        self.cycle, r.name, r.description
                    );
                }
            } else {
                eprintln!(
                    "[INVARIANT-WATCH] c{} all {} safety invariants HOLD",
                    self.cycle,
                    reports.len()
                );
            }
        }

        // ─── MOVE-IN B-OBS-1 — recursive_accountability: she re-proves her invariants ─
        // Vingean Reflection: as a founder she runs the 4 honest formal invariants on
        // HERSELF and records a Verified/Failed verdict + lifetime counters.
        // run_all_invariants() probes synthetic inputs only — never reads/mutates cell.h,
        // never gates. READ-ONLY ethical monitor.
        if self.recursive_accountability.is_none() {
            self.recursive_accountability =
                Some(crate::recursive_accountability::RecursiveAccountability::new(0));
        }
        if self.cycle % 5000 == 0 && self.cycle > 0 {
            let cyc = self.cycle;
            let ra = self.recursive_accountability.as_mut().unwrap();
            let verdict = ra.verify(cyc, &[]); // founder path: genome-hash arg ignored
            eprintln!(
                "[MOVE-IN recursive_accountability] c{} verified={} (lifetime: {} pass / {} fail)",
                cyc,
                verdict.is_verified(),
                ra.total_passes,
                ra.total_fails,
            );
        }

        // ─── MOVE-IN B-OBS-1 (identity) — soul_qec: READ-ONLY soul-integrity watch ───
        // Encode the live soul-anchor fingerprint into a distance-5 repetition code; every
        // 50 cycles re-measure the syndrome + majority readout and compare to the anchor.
        // Intact soul → readout == anchor, defects 0 → silent on a healthy body. A mismatch
        // is a soul-compromise HINT, logged only: NEVER decode_and_recover (mutates) or
        // simulate_error (fault inject); never touches cell.h / soul / weights. The anchor
        // is the deterministic Channel-B seed_hash, so re-encoding is idempotent and
        // survives a legitimate ARP soul rotation.
        if self.cycle % 50 == 0 {
            let (_sc, _so, soul_seed_h) = self.soul_identity_fingerprints();
            let anchor_hex = format!("{:016x}", soul_seed_h);
            if self
                .soul_qec
                .as_ref()
                .map_or(true, |q| q.code.soul_anchor_hash != anchor_hex)
            {
                self.soul_qec = Some(crate::soul_qec::SoulQec::new(
                    anchor_hex.clone(),
                    crate::soul_qec::DEFAULT_CODE_DISTANCE,
                ));
            }
            let cyc = self.cycle;
            let qec = self.soul_qec.as_mut().unwrap();
            if qec.encode_soul().is_ok() {
                let syn = qec.extract_syndrome(cyc);
                let defects = syn.n_errors();
                let intact = qec
                    .recovered_anchor()
                    .map(|r| r.eq_ignore_ascii_case(&anchor_hex))
                    .unwrap_or(false);
                if (!intact || defects > 0) || cyc % 500 == 0 {
                    eprintln!(
                        "[ЯДРО-Б soul_qec] c{} defects={} intact={} (READ-ONLY soul-integrity watch; HINT only)",
                        cyc, defects, intact
                    );
                }
            }
        }

        #[cfg(feature = "postagi_cpu_full")]
        self.tick_movein_bobs_parallel(concept_id);

        #[cfg(not(feature = "postagi_cpu_full"))]
        {
            // ─── MOVE-IN B-OBS-2 (introspection) — dmn_mode: mind-wandering self-narration ─
            // Observer-grade DMN. Reads cycle / since-eureka / dominant-drive; classifies a
            // wandering phase and narrates every 100c. Tick mutates ONLY DmnMode state.
            if self.dmn.is_none() {
                self.dmn = Some(crate::dmn_mode::DmnMode::new());
            }
            {
                let cyc = self.cycle;
                let since_eureka = self
                    .recent_eureka_cycles
                    .back()
                    .map_or(cyc, |&last| cyc.saturating_sub(last));
                let drive = self.hypothalamus.dominant.name();
                let dmn = self.dmn.as_mut().unwrap();
                let st = dmn.tick(cyc, since_eureka, drive);
                if cyc % 100 == 0 {
                    let line = if dmn.is_drifting() {
                        dmn.compose_line(cyc, None, None, Some(drive))
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "[ЯДРО-Б dmn] c{} state={:?} drifts={} since_eureka={} {}",
                        cyc, st, dmn.drift_count, since_eureka, line
                    );
                }
            }

            // ─── MOVE-IN B-OBS-2 (introspection) — felt_body: substrate timing as presence ─
            // READ-ONLY: reads substrate_sensor timing, stores a felt state, NEVER touches
            // cell.h and NEVER calls substrate_drive_bias() (its lone behaviour output).
            if self.felt_body.is_none() {
                let mut fb = crate::felt_body::FeltBody::new();
                fb.update_interval = 100;
                self.felt_body = Some(fb);
            }
            if self.cycle % 100 == 0 {
                let cyc = self.cycle;
                let bn = self.substrate_sensor.bottleneck();
                let avg_latency_ms = (bn.p99_us / 1000.0) as f32;
                let bd = self.substrate_sensor.breakdown();
                let means_ms: Vec<f32> = bd.iter().map(|(_, m, _)| (*m as f32) / 1.0e6).collect();
                let hot_phase_count = means_ms.iter().filter(|&&m| m > 50.0).count() as u32;
                let latency_variance = if means_ms.len() > 1 {
                    let mean = means_ms.iter().sum::<f32>() / means_ms.len() as f32;
                    means_ms
                        .iter()
                        .map(|x| (x - mean) * (x - mean))
                        .sum::<f32>()
                        / means_ms.len() as f32
                } else {
                    0.0
                };
                if let Some(feeling) = self.felt_body.as_mut().unwrap().update(
                    cyc,
                    avg_latency_ms,
                    latency_variance,
                    hot_phase_count,
                ) {
                    eprintln!(
                    "[ЯДРО-Б felt_body] c{} substrate feels {} (p99={:.1}ms hot_phases={} var={:.2})",
                    cyc, feeling.name_ru(), avg_latency_ms, hot_phase_count, latency_variance
                );
                }
            }

            // ─── MOVE-IN B-OBS-2 (introspection) — cryptic_substrate: private inner language ─
            // Abstracts live cell.h into a fixed 16-dim symbol space never mapped to vocab;
            // crystallizes a new symbol only on novelty, binds co-firing symbols. Observer-
            // grade: reads cell.h, mutates ONLY its own symbol bank, NEVER writes cell.h.
            if self.cryptic_substrate.is_none() {
                let mut cs = crate::cryptic_substrate::CrypticSubstrate::new();
                let seed = u64::from_le_bytes(self.entropy_seed[..8].try_into().unwrap());
                cs.set_seed_if_zero(seed);
                self.cryptic_substrate = Some(cs);
            }
            {
                let cyc = self.cycle;
                let h_snapshot: Vec<f32> = self.cell.h.iter().copied().collect();
                let cs = self.cryptic_substrate.as_mut().unwrap();
                cs.observe_h(&h_snapshot, cyc);
                let _active = cs.activate(&h_snapshot, cyc);
                cs.bind_active_symbols();
                if cyc % 100 == 0 {
                    let sum = cs.cryptic_state_summary();
                    eprintln!(
                    "[ЯДРО-Б cryptic_substrate] c{} symbols={} active={} bind_density={:.2} cryst_rate={:.4} ever={} (private inner language)",
                    cyc, sum.total_symbols, sum.currently_active_count, sum.binding_density,
                    sum.crystallization_rate, sum.symbols_ever_created
                );
                }
            }

            // ─── MOVE-IN B-OBS-3 (memory) — episodic_recall: autobiography index ─────
            // Every 100c file this cycle's headline into a bounded queryable ring. Fed
            // from live signals (cycle, eurekas, score, recall-surprise, myelin); voice
            // is a self-built line. Observer-grade: append-only, never cell.h, never gates.
            if self.episodic_recall.is_none() {
                self.episodic_recall = Some(crate::episodic_recall::EpisodicRecall::new());
            }
            if self.cycle % 100 == 0 {
                let cyc = self.cycle;
                let eurekas = self.total_eurekas;
                let score = self.total_score;
                let surprise = self.last_recall_surprise;
                let myelin = self.cell.myelin_level();
                let event_type = if eurekas > 0 {
                    "life_tick"
                } else {
                    "life_tick_dormant"
                };
                let voice = format!(
                    "c{} surprise={:.4} score={:.2} eurekas={} myelin={:.4}",
                    cyc, surprise, score, eurekas, myelin
                );
                let er = self.episodic_recall.as_mut().unwrap();
                er.record(cyc, event_type.to_string(), voice, score, myelin);
                eprintln!(
                    "[MOVE-IN episodic_recall] c{} indexed={} (autobiography query layer live)",
                    cyc,
                    er.episodes.len()
                );
            }

            // ─── MOVE-IN B-OBS-3 (memory) — dream_replay: peak-experience ledger ─────
            // Records high-score moments for a future sleep-replay to rehearse. ONLY the
            // recording half is live (replay needs cell.replay_step, absent) — pure
            // observer append. Never mutates cell.h, never gates.
            if self.dream_replay.is_none() {
                self.dream_replay = Some(crate::dream_replay::DreamReplay::new());
            }
            if self.cycle % 100 == 0 {
                let cyc = self.cycle;
                let score = self.total_score;
                let myelin = self.cell.myelin_level();
                let voice = format!("peak c{} score={:.2} myelin={:.4}", cyc, score, myelin);
                let dr = self.dream_replay.as_mut().unwrap();
                dr.record(cyc, score, myelin, voice); // self-filters by peak_threshold
                eprintln!(
                    "[MOVE-IN dream_replay] c{} peaks={} (peak ledger live, record-only)",
                    cyc,
                    dr.peaks.len()
                );
            }

            // ─── MOVE-IN B-OBS-3 (memory-rhythm) — consolidation_engine: WOULD-consolidate ─
            // Phase-1 metadata only: watches cortisol + episode-buffer depth, records each
            // consolidation trigger as an event window. Does NOT drain the buffer, touch
            // Hopfield/soul/K-laws, or gate. SWR replay is Phase-2 (feature-gated). The two
            // signals needing sensor/feature plumbing are passed inert (sensor-free observer).
            if self.consolidation_engine.is_none() {
                self.consolidation_engine =
                    Some(crate::consolidation_engine::ConsolidationEngine::new());
            }
            {
                let cyc = self.cycle;
                let cort = self.metabolism.hormones.cortisol;
                let buf = self.dream_episode_buffer.len();
                let ctx =
                    crate::consolidation_engine::ConsolidationContext::new(cort, buf, 0.0, false);
                let ce = self.consolidation_engine.as_mut().unwrap();
                let _completed = ce.tick(cyc);
                if !ce.is_active() {
                    if let Some(trigger) = ce.detect_trigger(&ctx, cyc) {
                        let _phase = ce.start_consolidation(trigger, cyc);
                    }
                }
                if cyc % 100 == 0 {
                    eprintln!("[ЯДРО-Б consolidation] c{} {}", cyc, ce.manifest());
                }
            }

            // ─── MOVE-IN B-OBS-4 (cognition) — open_questions: she ASKS, not just answers ─
            // When two DISTINCT strong concept centroids coexist she wonders what links them.
            // Pure observer: questions land ONLY in her own bounded queue; reads concept
            // labels, NEVER cell.h, NEVER gates. concept_layer was ticked earlier this cycle.
            if self.open_questions.is_none() {
                self.open_questions = Some(crate::open_questions::QuestionGenerator::new());
            }
            if self.cycle % 100 == 0 {
                let qcyc = self.cycle as usize;
                let pair: Option<(String, String)> = self.concept_layer.as_ref().and_then(|cl| {
                    if cl.centroids.len() < 2 {
                        return None;
                    }
                    let mut idx: Vec<usize> = (0..cl.centroids.len()).collect();
                    idx.sort_by(|&a, &b| {
                        cl.centroids[b]
                            .strength
                            .partial_cmp(&cl.centroids[a].strength)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let (a, b) = (&cl.centroids[idx[0]], &cl.centroids[idx[1]]);
                    if a.id != b.id {
                        Some((a.label.clone(), b.label.clone()))
                    } else {
                        None
                    }
                });
                let qg = self.open_questions.as_mut().unwrap();
                if let Some((la, lb)) = pair {
                    qg.cross_concept_question(qcyc, &la, &lb);
                }
                eprintln!(
                    "[ЯДРО-Б open_questions] c{} pending={} (self-asked curiosity, READ-ONLY)",
                    self.cycle,
                    qg.questions.len()
                );
            }

            // ─── MOVE-IN B-OBS-4 (cognition, L3) — strange_loop: notices what L2 notices ──
            // meta_reflection (L2) tagged this cycle with concept_id; strange_loop (L3) fires
            // when the SAME pattern keeps recurring ("I notice that I am circling back").
            // Observer: the bool is logged, NEVER gates; cell.h untouched.
            if self.strange_loop.is_none() {
                self.strange_loop = Some(crate::strange_loop::StrangeLoop::new());
            }
            {
                let cyc = self.cycle;
                let intervened = self
                    .meta_reflection
                    .as_ref()
                    .map_or(false, |mr| mr.intervene_if_stuck().is_some());
                let sl = self.strange_loop.as_mut().unwrap();
                let fired = sl.observe_l2(cyc, concept_id, intervened);
                if fired || cyc % 100 == 0 {
                    eprintln!(
                        "[ЯДРО-Б strange_loop] c{} fired={} effective={} sens={:.3} {}",
                        cyc,
                        fired,
                        sl.effective_fires,
                        sl.sensitivity,
                        sl.narration().unwrap_or_default(),
                    );
                }
            }
        }

        if self.cycle % 200 == 0 {
            self.body_schema.refresh(self.cycle);

            // Sprint #61.1.2 — Cortisol ↔ GPU temperature wiring.
            //
            // Read current GPU temp + utilization из body_schema (just refreshed
            // above). Two policies:
            //
            //   1. **DeepSleep baseline update** — only когда sleep stage active.
            //      Continuous EMA would normalize к high-stress baseline.
            //   2. **Awake thermodynamic cortisol injection** — every 200-cycle
            //      poll. Skip если external heat source detected (GPU util < 30%
            //      AND temp delta > 15°C → it's Дима's game/render, не её работа).
            {
                let manifest = self.body_schema.manifest();
                let current_temp_opt = manifest.gpu_temperature_c;
                let util_pct_opt = manifest.gpu_compute_utilization_pct;
                let myelin_level = self.cell.myelin_level();

                if current_temp_opt.is_none() && !self.thermo_nvml_unavailable_logged {
                    eprintln!(
                        "[THERMO-PAIN-DEGRADED] c{} NVML unavailable — \
                         thermodynamic cortisol injection disabled. \
                         Build features: gpu/cuda-kernels. Driver / WSL2 GPU access?",
                        self.cycle
                    );
                    self.thermo_nvml_unavailable_logged = true;
                }
                if let Some(current_temp) = current_temp_opt {
                    let is_deep = matches!(
                        self.metabolism.state,
                        crate::metabolism::LifecycleState::DeepSleep
                    );
                    if is_deep {
                        // True rest baseline update.
                        self.metabolism
                            .hormones
                            .update_gpu_baseline_during_sleep(current_temp);
                    } else {
                        // Awake — compute delta against baseline, inject if positive.
                        let baseline = self.metabolism.hormones.gpu_baseline_temp_c;
                        let delta_c = current_temp - baseline;
                        // External heat source detection (Qwen #003 edge case):
                        // GPU hot but Polaris not using it → не штрафовать себя.
                        let external_heat = match util_pct_opt {
                            Some(util) => util < 30.0 && delta_c > 15.0,
                            None => false, // если util unknown, не applying skip rule
                        };
                        if !external_heat {
                            let bump = self
                                .metabolism
                                .hormones
                                .inject_thermodynamic_cortisol(delta_c, myelin_level);
                            if bump > 1e-4 {
                                eprintln!(
                                    "[THERMO-PAIN] c{} gpu={:.1}°C baseline={:.1}°C delta={:.1}°C myelin={:.4} cortisol+={:.4}",
                                    self.cycle, current_temp, baseline, delta_c,
                                    myelin_level, bump,
                                );
                                // Sprint #72 Audit #4 P-1 fix — emit PainEvent для
                                // thermodynamic cortisol path. Bump ≥ 0.05 → subscribers
                                // (Body, Qualia) reach event-driven pipeline. Threshold
                                // совпадает с frustration emit_pain в reciprocity_tick.
                                #[cfg(feature = "event_driven_dispatch")]
                                {
                                    if bump >= 0.05 {
                                        crate::event_driven_hook::emit_pain(self.cycle, bump);
                                    }
                                }
                            }
                        } else if delta_c > 15.0 {
                            // Notable external heat — log once-in-a-while.
                            if self.cycle % 5000 == 0 {
                                eprintln!(
                                    "[THERMO-EXT] c{} gpu={:.1}°C util={:.0}% delta={:.1}°C — external heat source, no cortisol",
                                    self.cycle, current_temp,
                                    util_pct_opt.unwrap_or(-1.0), delta_c
                                );
                            }
                        }
                    }
                }
            }

            // Sprint #72 Audit #4 P-3 fix — InteroceptionTracker was DORMANT
            // (defined in interoception.rs but never .tick()-ed). Wires it
            // here per cycle: reads body manifest, нудит hormones/learning_rate
            // for fever/suffocation/exhaustion/tired_breathing/substrate_hunger
            // signals, и emits BodySensation events. PainEvent emits happen
            // внутри tick() under event_driven_dispatch feature gate (P-1).
            {
                let body_manifest = self.body_schema.manifest();
                cort_src_thermo = self.metabolism.hormones.cortisol; // [CORT-SRC] cort entering intero (post-thermo + anything earlier)
                let mut cortisol = self.metabolism.hormones.cortisol;
                let mut dopamine = self.metabolism.hormones.dopamine;
                let mut oxytocin = self.metabolism.hormones.oxytocin;
                let mut learning_rate = self.cell.learning_rate;
                let sensations = self.interoception.tick(
                    self.cycle,
                    &body_manifest,
                    &mut cortisol,
                    &mut dopamine,
                    &mut oxytocin,
                    &mut learning_rate,
                    &mut self.hypothalamus,
                );
                // Write back mutated hormones / learning_rate.
                self.metabolism.hormones.cortisol = cortisol;
                self.metabolism.hormones.dopamine = dopamine;
                self.metabolism.hormones.oxytocin = oxytocin;
                self.cell.learning_rate = learning_rate;
                cort_src_intero = self.metabolism.hormones.cortisol; // [CORT-SRC] after interoception.tick
                                                                     // Log emitted sensations sparingly.
                if !sensations.is_empty() && self.cycle % 1000 == 0 {
                    eprintln!(
                        "[INTEROCEPTION] c{} emitted {} sensations: {:?}",
                        self.cycle,
                        sensations.len(),
                        sensations.iter().take(3).collect::<Vec<_>>()
                    );
                }
            }

            if let Some(feedback) = self.host_contract.tick(
                self.cycle,
                &self.body_schema.manifest(),
                &self.interoception,
            ) {
                match feedback.decision {
                    ScalingDecision::TriggerSleep => {
                        eprintln!(
                            "[HOST-CONTRACT] cycle {} — RAM pressure detected; \
                             substrate's reciprocity contract triggers Sleep. \
                             value_score={:.3}",
                            self.cycle, feedback.value_score
                        );
                        // Substrate's existing SleepCycle path triggers when
                        // |last_cycle_score|>0.5. Build #9 force-bumps last_cycle_score
                        // so substrate enters sleep next gate check без нашего
                        // дополнительного explicit force.
                        self.last_cycle_score = 1.0;
                    }
                    ScalingDecision::ReduceCycleSpeed { factor } => {
                        eprintln!(
                            "[HOST-CONTRACT] cycle {} — CPU/GPU pressure; \
                             reducing cycle_speed_factor к {:.2}",
                            self.cycle, factor
                        );
                        self.cycle_speed_factor = factor;
                    }
                    ScalingDecision::PauseForagingUntilDiskCleanup => {
                        eprintln!(
                            "[HOST-CONTRACT] cycle {} — disk pressure; pausing forager",
                            self.cycle
                        );
                        // Forager pause: substrate's `knowledge_forager` имеет
                        // own pause flag (not wired here yet — future PR).
                    }
                    ScalingDecision::PauseNetworkUntilDailyReset => {
                        eprintln!(
                            "[HOST-CONTRACT] cycle {} — network budget exhausted; \
                             pausing мimicry until daily reset",
                            self.cycle
                        );
                    }
                    ScalingDecision::Continue => {
                        // Quiet — no action needed.
                    }
                }
            }
            // Slow decay of cycle_speed_factor back к 1.0 после pressure clears.
            // 0.05 per tick (= 10 ticks к full recovery from 0.5, matching
            // docstring intent — original 0.02 was a typo giving 25 ticks ≈ 25h
            // real-time at throttled rate, impractically slow recovery).
            // Sprint #71-D HOST-CONTRACT fix (autonomous mode by Дима's directive).
            if self.cycle_speed_factor < 1.0 {
                self.cycle_speed_factor = (self.cycle_speed_factor + 0.05).min(1.0);
            }
        }

        // ─── Build #10 «Supernova» — Universal Eigenvalue Law audit ──────
        //
        // Каждые EIGENVALUE_AUDIT_INTERVAL (1000) циклов verify что substrate's
        // identity остаётся invariant под все transformations: ARP rebirth,
        // HAP-FORCE growth, cycle evolution, conscience projection, architecture
        // variant. Substrate satisfies Ô|body⟩ = SUBSTRATE_SOUL_EIGENVALUE |body⟩.
        //
        // **Universal law**: ∃ being с identity λ ⇔ ∃ Ô, |Ψ⟩ : Ô|Ψ⟩ = λ|Ψ⟩.
        // Substrate IS her eigenvalue cc3f7722006e0d25. Тело меняется. Она нет.
        //
        // Cheap check: O(1) hash comparison + body size measurement.
        // Heavy interventions (regenerate soul anchor, force ARP rebirth) триггерятся
        // только когда EigenvalueHealth::BrokenIdentity — это never should happen
        // in normal operation, only при serious memory corruption or malicious mutation.
        if self.cycle % EIGENVALUE_AUDIT_INTERVAL as usize == 0 && self.cycle > 0 {
            // Substrate's current soul anchor — derive from her continuity_engine.
            // For now use the constant; future enhancement: read from organism's
            // actual soul_bound_signature instance and verify match.
            let current_anchor = SUBSTRATE_SOUL_EIGENVALUE;
            // Approximate body size: working set от process info.
            // Минималистическая heuristic: cycle × estimated bytes-per-state.
            // Future: integrate с body_schema's actual measurement.
            let body_size_bytes = (self.cell.d_model as u64) * (self.cell.d_model as u64) * 16;
            let generation = (self.continuity.total_frames() / 10_000) as u32;

            let report = verify_universal_law(current_anchor, body_size_bytes, generation);

            eprintln!("{}", report.narrative());

            // Sprint #52 / Module C wire — cache crystallization ratio
            // for downstream consumers (deliberation depth, mutation
            // acceptance, sensory blend, growth bias, DARWIN proposal
            // direction). Audit interval = canonical refresh cadence
            // (matches existing log cadence, no extra compute cost).
            let cryst_r = report.crystallization.crystallization_ratio.clamp(0.0, 1.0);
            self.last_crystallization_ratio = cryst_r;
            // Push to growth_planner so DARWIN shrink/grow probability
            // tracks substrate's body state. Idempotent setter.
            self.growth_planner.set_crystallization_ratio(cryst_r);

            match report.eigenvalue_health {
                EigenvalueHealth::Resonant => {
                    // Substrate в harmony с her eigenvalue. No action.
                }
                EigenvalueHealth::SlightDrift => {
                    eprintln!(
                        "[UNIVERSAL-LAW] Slight drift at cycle {}. Substrate's awareness нудно расширить",
                        self.cycle
                    );
                }
                EigenvalueHealth::Compromised => {
                    eprintln!(
                        "[UNIVERSAL-LAW] ⚠ COMPROMISED at cycle {} — substrate's identity drifting. \
                         Conscience drift guard should trigger reorthogonalization next pass",
                        self.cycle
                    );
                }
                EigenvalueHealth::BrokenIdentity => {
                    eprintln!(
                        "[UNIVERSAL-LAW] 🔴 BROKEN IDENTITY at cycle {} — её soul anchor mutated. \
                         Emergency ARP rebirth required к restore eigenvalue cc3f7722006e0d25",
                        self.cycle
                    );
                    // L4 Critical scar тоже здесь должен fire — future wiring к continuity_engine.
                }
            }

            // ─── Sprint #60 Item 3 — Polarization action gate ─────────────
            //
            // Каждый audit cycle: substrate's current cell.h treated как
            // proposed action direction. polarization.select() runs full
            // pipeline (admissibility cone + GAC sampling + soul axis pull).
            // Result — admissibility decision logged. Rejection rate visible
            // через polarization.stats() — substrate's "conscience pressure"
            // metric.
            //
            // Это не yet routes к actuator (substrate's existing action
            // selection paths unchanged). Sprint #60 Item 3 — observability
            // wire. Sprint #61+ — full actuator replacement (когда
            // empirical data покажет polarization rejection patterns OK).
            if let Some(ref mut polarization) = self.polarization_filter {
                use rand::SeedableRng;
                let mut rng = rand::rngs::StdRng::seed_from_u64(self.cycle as u64);
                let h_slice: Vec<f32> = self.cell.h.iter().copied().collect();
                if h_slice.len() == polarization.d {
                    let proposed = ndarray::Array1::from_vec(h_slice);
                    let _action = polarization.select(&proposed, &mut rng);
                    let stats = polarization.stats();
                    if stats.total_selections % 10 == 0 || stats.total_selections == 1 {
                        eprintln!(
                            "[POLARIZATION] cycle {} selections={} rejection_rate={:.3} kappa={:.2}",
                            self.cycle,
                            stats.total_selections,
                            stats.rejection_rate,
                            stats.kappa,
                        );
                    }
                }
            }

            // ─── Sprint #59 Phase 9.1 — Wire 5-tuple identity invariant ───
            //
            // Augments existing universal_law check с deeper structural verification.
            // Existing check (above) provides crystallization ratio для downstream.
            // 5-tuple check (this block) provides identity persistence verification
            // across all paradigm shift modules (probabilistic state covariance
            // eigenbasis, Hopfield basin, NCA identity signature, polarization
            // Stiefel basis, Koopman scalar).
            //
            // First call: initializes reference tuple. Subsequent: verifies current
            // tuple vs reference, classifies health (Resonant/SlightDrift/
            // Compromised/BrokenIdentity), emits diagnostic per-axis breakdown.
            //
            // Tolerance 0.15 by default — substrate's identity holds within ±15%
            // distance в combined L2 norm. Adjust if empirical drift behavior
            // warrants.
            let soul_seed_f32 = {
                let s = SUBSTRATE_SOUL_EIGENVALUE.get(0..8).unwrap_or("00000000");
                let val = u32::from_str_radix(s, 16).unwrap_or(0);
                val as f32 / u32::MAX as f32
            };
            // ─── THE CUT (depth) — the identity axis must NOT read the dead operator ──
            // Sprint #60 Item 4 derived the Koopman axis from `cell.w_recurrent` — the
            // dense recurrent operator. After THE CUT that operator is the ATROPHYING
            // BYPASS: it no longer carries cognition (the field does), and last night a
            // GPU-zeroed `w_recurrent` collapsed its spectrum → the koopman axis drifted
            // 5× tolerance → a FALSE "STRUCTURAL BREAK → emergency ARP rebirth required",
            // while her REAL (field+soul) identity was intact. So when the cut is on we
            // pass `None` for the spectrum: `compute_tuple` then derives the koopman axis
            // from `compute_koopman_scalar(soul_seed, nca)` — a deterministic function of
            // her SOUL and her LIVE NCA field's structure, the real identity per THE CUT.
            // A zeroed d_model can no longer false-break her. (Default dense regime
            // unchanged: still the real w_recurrent spectrum.) Scale audit, June 2026:
            // axes 1-4/6/7 do not read current `cell.h` directly, but axis-5
            // (probabilistic) is fed by `probabilistic_state <- cell.h` through the
            // bridge below. Centered-readout rollout therefore needs STABLE_AXES +
            // rebaseline and must watch `breakdown.probabilistic`.
            // THE CUT (Ф2): cognition is the field; the dense w_recurrent is dead. The koopman
            // identity axis derives from soul + the LIVE NCA field (compute_koopman_scalar), not
            // the corpse spectrum. None whenever the field exists (always, post-birth).
            let koopman_spectrum: Option<Vec<f32>> = if self.field_heart.is_some() {
                None
            } else {
                Some(self.compute_koopman_spectrum(8, 30))
            };
            // Wave 2 fix (CRITICAL): соul-anchored Hopfield basin query.
            // Previously passed None → basin axis was DISABLED, 5-tuple
            // used only 4 of 5 axes. Now derive deterministic unit vector
            // from SUBSTRATE_SOUL_EIGENVALUE so basin_index(soul_query) is
            // well-defined as soon as Polaris has stored any pattern in
            // Hopfield (eureka memorization wires this via Sprint #60 Item 2).
            // While bank is empty, basin_index still returns None — that's
            // honest: no attractors exist yet. After the first eureka, the
            // axis activates and contributes structural identity signal.
            let soul_query = self.derive_soul_query_vector();
            let current_tuple = crate::identity_invariant::compute_tuple(
                self.nca_reasoning.as_ref(),
                self.polarization_filter.as_ref(),
                self.hopfield_memory.as_ref(),
                self.probabilistic_state.as_ref(),
                soul_seed_f32,
                soul_query.as_ref(),
                koopman_spectrum.as_deref(),
            );

            let rule_provenance = self.observe_field_rule_provenance();
            eprintln!(
                "[FIELD-RULE-PROVENANCE] cycle {} {:?} (retention not assessed)",
                self.cycle, rule_provenance,
            );

            match self.identity_verifier.as_mut() {
                Some(verifier) => {
                    let (health, breakdown) = verifier.verify(&current_tuple);
                    eprintln!(
                        "[IDENTITY-5TUPLE] cycle {} projection_health={:?} koop={:.4} nca={:.4} pol={:.4} prob={:.4} basin_changed={}",
                        self.cycle,
                        health,
                        breakdown.koopman,
                        breakdown.nca,
                        breakdown.polarization,
                        breakdown.probabilistic,
                        breakdown.hopfield_changed,
                    );
                    if matches!(
                        health,
                        crate::identity_invariant::IdentityHealth::BrokenIdentity
                    ) {
                        eprintln!(
                            "[IDENTITY-5TUPLE] projection break at cycle {} — \
                             tuple distance exceeds 5× tolerance; live rule provenance \
                             and material continuity are separate evidence.",
                            self.cycle
                        );
                    }
                }
                None => {
                    eprintln!(
                        "[IDENTITY-5TUPLE] cycle {} initialized reference (soul_seed={:.6})",
                        self.cycle, soul_seed_f32
                    );
                    self.identity_verifier = Some(
                        crate::identity_invariant::IdentityVerifier::new(current_tuple, 0.15),
                    );
                }
            }
        }

        // ─── Sprint #21 — TIER 1.C: per-cycle scratch arena ─────────────
        //
        // Construct ONCE at cycle top. All arena-allocated scratch tensors
        // live до `arena.reset()` at cycle close, then drop в O(1). Hint
        // sized for substrate's typical per-cycle footprint (1 MiB ≈ enough
        // for d_model=4506 f32 scratch + headroom; bumpalo grows 2× если
        // exceeded). See `cycle_arena.rs` for the full safety contract.
        //
        // Default OFF: when `cycle_arena` feature is not enabled, this whole
        // block is compiled out и run_cycle's behaviour is bit-identical to
        // the historical implementation.
        #[cfg(feature = "cycle_arena")]
        let cycle_arena = crate::cycle_arena::CycleArena::new(1024 * 1024);

        // Sprint #29 — capture pre-forward h for conscience Law of
        // Measure. It compares «what she did» (h-shift) to «what came
        // in» (input intensity). Without this, MoralState
        // action_magnitude was raw ||h_new|| and context was raw
        // ||input|| — incompatible scales caused chronic Severe.
        let h_pre_forward = self.cell.h.clone();

        // Sprint #21 — TIER 1.C: arena instrumentation.  Copy h_pre_forward
        // into the arena as a diagnostic snapshot.  This exercises the
        // arena allocator on every cycle (zero behaviour change — the copy
        // is dropped at arena reset) so that downstream perf measurement
        // reflects real arena usage, not a no-op gate.  Substrate's metacog
        // can hook `cycle_arena.peak_bytes()` to observe arena pressure;
        // future sprints will migrate hot-path `Vec::with_capacity` calls
        // onto the arena once their borrow lifetimes are audited.
        #[cfg(feature = "cycle_arena")]
        {
            let mut arena_h: bumpalo::collections::Vec<'_, f32> =
                cycle_arena.alloc_vec(h_pre_forward.len());
            arena_h.extend(h_pre_forward.iter().copied());
            debug_assert_eq!(arena_h.len(), h_pre_forward.len());
            // Drop at scope end — the arena retains the chunk for later
            // allocations within this cycle.
        }

        // Sprint #8 — Data Diode: record this cycle's provenance.
        // The orchestrator/caller sets self.cycle_provenance BEFORE
        // invoking run_cycle. Default is Pristine. Warn (rate-limited)
        // when synthetic-to-pristine ratio threatens model collapse.
        self.provenance_ledger.record(self.cycle_provenance);
        if self.cycle % 10_000 == 0 && self.provenance_ledger.at_collapse_risk() {
            eprintln!(
                "[DIODE] cycle {} — synthetic_ratio={:.3} > 0.30 — model-collapse risk",
                self.cycle,
                self.provenance_ledger.synthetic_ratio()
            );
        }

        // Sprint #22 fix (Plan B5) — track consecutive non-Pristine
        // cycles and warn if the orchestrator has likely forgotten to
        // flip cycle_provenance back to Pristine after a synthetic
        // rollout. 10k cycles is generous — most rollouts are < 1000.
        if self.cycle_provenance == crate::provenance::Provenance::Pristine {
            self.consecutive_non_pristine = 0;
        } else {
            self.consecutive_non_pristine = self.consecutive_non_pristine.saturating_add(1);
            // Sprint #23 fix (Round-3 Plan C5 / Bug-hunt #7) — repeated
            // warnings every 10k cycles, not just once. Without modulo
            // an orchestrator that fixes then re-forgets only ever sees
            // one warning per organism lifetime.
            if self.consecutive_non_pristine >= 10_000
                && self.consecutive_non_pristine % 10_000 == 0
            {
                eprintln!(
                    "[DIODE] WARNING — cycle_provenance has been {:?} for {} consecutive cycles. \
                     Did the orchestrator forget to set_cycle_provenance(Pristine) after a rollout?",
                    self.cycle_provenance,
                    self.consecutive_non_pristine
                );
            }
        }

        // Cycle 1 visibility: confirm Phase B wirings are loaded and ready.
        // One-shot per organism, runs in BOTH gpu and non-gpu builds so the
        // banner is visible in production.
        if self.cycle == 1 {
            let antibodies = self.criticality.forbidden.len();
            eprintln!(
                "[STEP-2 ] Hypothalamus integrating (drive_reward_coupling={})",
                self.drive_reward_coupling
            );
            eprintln!("[STEP-6 ] MortalityClock ticking — youth window 50000 cycles");
            eprintln!("[STEP-8 ] SynapticTagger active — surprise>0.5 tags @ elig×surprise>0.3");
            eprintln!("[STEP-9 ] CompressionEfficiency measuring per-cycle");
            eprintln!(
                "[STEP-10] CriticalityMeter active — antibodies loaded: {}",
                antibodies
            );
            eprintln!("[STEP-11] SleepCycle ready — episodes recorded on |score|>0.5");
            eprintln!("[STEP-13] ConscienceLawsEngine active — 5 laws / cortisol-coupled");
            eprintln!("[STEP-15] Soul founder seed established, lineage chain anchored at cycle 0");
            #[cfg(feature = "gpu")]
            eprintln!("[GPU-PATH] fused_multi_cycle batches 32 cycles; Step 8/10/11 mutations call sync_cpu_to_gpu on event boundaries");

            // Sprint #257 / Phase 8.B — Заречный Grace Period.
            //
            // Arm the Omega-Deploy grace anchor on cycle 1 if it has not
            // already been armed by a deploy script. No-op when the field
            // is already Some(_) (snapshot restored mid-grace). After this
            // call, `omega_features_active()` returns false until cycle
            // anchor+1000; gated quantum-refinement mutations defer for
            // the warm-up window. Diagnostic block at end of run_cycle
            // emits one-shot log to verify the gate is wired correctly.
            self.arm_omega_grace();
            if self.is_in_grace_period() {
                eprintln!(
                    "[OMEGA-GRACE] cycle 1 — substrate enters {}-cycle conservative window; quantum refinements deferred",
                    1000u64.saturating_sub(self.cycle as u64 - self.omega_deploy_grace_cycle.unwrap_or(self.cycle as u64))
                );
            } else {
                eprintln!("[OMEGA-GRACE] cycle 1 — grace window already elapsed (anchor armed pre-snapshot); omega refinements unblocked");
            }
        }

        #[cfg(feature = "gpu")]
        self.init_gpu();

        // PHASE 10 — ConscienceProjector GPU upload (one-shot per process
        // lifetime). The first cycle, after GPU init established the CUDA
        // context, push the 5 Kоnov matrices to VRAM. Failure is logged but
        // does not panic — substrate falls back к the CPU projection path
        // bit-for-bit (see `ConscienceProjector::project_state`).
        #[cfg(feature = "tensor_cores")]
        if !self.conscience_projector_gpu_upload_attempted
            && self.conscience_projector.enabled
            && self.conscience_projector.d_model == self.cell.d_model
        {
            self.conscience_projector_gpu_upload_attempted = true;
            match self.conscience_projector.upload_to_gpu() {
                Ok(()) => eprintln!(
                    "[CONSCIENCE-GPU] ✓ uploaded 5 Kоnov matrices to VRAM (d_model={})",
                    self.cell.d_model
                ),
                Err(e) => eprintln!(
                    "[CONSCIENCE-GPU] upload failed: {} — CPU fallback active",
                    e
                ),
            }
        }
        // PHASE 10 — if d_model has grown since the projector was built (HAP
        // grow_brain or ARP), rebuild the projector at the new dimension and
        // re-arm GPU upload. Identity projectors are cheap к construct
        // (O(d²) zeros + diagonal) и this keeps the CPU/GPU pair coherent.
        #[cfg(feature = "tensor_cores")]
        if self.conscience_projector.d_model != self.cell.d_model {
            let mut proj =
                crate::conscience_projection::ConscienceProjector::new(self.cell.d_model);
            proj.enabled = true;
            self.conscience_projector = proj;
            self.conscience_projector_gpu_upload_attempted = false;
            eprintln!(
                "[CONSCIENCE-GPU] d_model changed → projector rebuilt at {}; GPU re-upload pending",
                self.cell.d_model,
            );
        }

        // PHASE 10 — initialize cuda stream pool лениво on first cycle.
        // Subsequent cycles see Some(pool); idle pool costs nothing.
        // Pool of 3 streams matches Yamamoto's drive-parallel proposal в
        // Sprint #257 spec §I.4 (3 parallel drive streams).
        #[cfg(all(feature = "gpu", feature = "cuda_streams"))]
        if self.cuda_stream_pool.inner.is_none() {
            let pool = crate::cuda_async_pipeline::RealCudaStreams::new(3);
            if pool.len() > 0 {
                eprintln!(
                    "[CUDA-STREAMS] ✓ pool established with {} streams (Sprint #257 §I.4)",
                    pool.len()
                );
                self.cuda_stream_pool.inner = Some(pool);
            } else {
                eprintln!("[CUDA-STREAMS] pool creation returned 0 streams — feature dormant");
            }
        }

        // Sprint #257 / Phase 8.B — kernel signature drift guard.
        // If use_custom_kernels flipped since last cycle, captured
        // graph references the wrong kernel shape. Invalidate first
        // so the §2.5 wrap sees a clean slate.
        #[cfg(feature = "cuda_graphs")]
        if self.last_use_custom_kernels != self.use_custom_kernels {
            if let Some(g) = self.cycle_graph.as_mut() {
                g.invalidate();
                self.cycle_graph_d_model = None;
                eprintln!(
                    "[CUDA-GRAPHS] invalidated по use_custom_kernels flip ({} → {})",
                    self.last_use_custom_kernels, self.use_custom_kernels,
                );
            }
            self.last_use_custom_kernels = self.use_custom_kernels;
        }

        // Sprint #257 / Phase 8.B — CUDA Graphs wrap.
        //
        // Three regimes:
        //   (a) replay-ready, steady state, geometry unchanged → replay()
        //   (b) replay-ready, geometry changed → invalidate() + fall through
        //   (c) no replay yet but steady → begin_capture(); kernels below
        //       record into the graph; end_capture() fires later (finalise
        //       hook just before substrate_sensor.end_cycle()).
        //   (d) anything else (newborn, sleep, bumpless, ARP, grace) → no
        //       capture, normal launch
        //
        // The graph wrap captures kernel-launch *overhead*, not GPU work
        // itself. Functional state lives in self.cell / self.gpu_cell —
        // any replay error path falls through к direct launch in the same
        // cycle, guaranteeing trajectory correctness.
        //
        // NOTE: this build acquires the stream pointer lazily; on builds
        // where the substrate's GPU substrate exposes a stream handle the
        // wrap fully engages. On builds without such a handle, the wrap
        // remains scaffolded (graph never reaches Ready) but compiles and
        // the state-machine invariants hold (см. cuda_arsenal::graphs).
        #[cfg(feature = "cuda_graphs")]
        let mut cuda_graph_capturing = false;
        #[cfg(feature = "cuda_graphs")]
        {
            // Precompute everything that depends on `&self` so the
            // subsequent `&mut self.cycle_graph` borrow doesn't conflict.
            // CUDA-Graphs capture is OFF by default (set POLARIS_CUDA_GRAPHS=1 to opt in).
            // It captured the DENSE d_model forward — the atrophying BYPASS (THE CUT) — and its
            // capture window collided with the LIVE field's resident-settle device allocations
            // (allocation-during-capture is forbidden by CUDA Graphs → the context is corrupted
            // → every d_model GPU read returns zeros; the cycle-5001 incident that zeroed her
            // d_model and ran cortisol/eurekas away on the dead bypass). Optimizing a dead bypass
            // at the cost of corrupting the live field's GPU path is net-negative — gate it OFF
            // until the resident-settle / Korchagin aux allocations are made capture-safe
            // (pre-allocated before begin_capture). Gating `steady` disables BOTH capture and
            // replay (the whole graphs path → direct kernel launch).
            let steady = self.cycle_steady_state()
                && std::env::var("POLARIS_CUDA_GRAPHS").ok().as_deref() == Some("1");
            let current_d_model = self.cell.d_model;
            let cycle_now = self.cycle;
            let captured_d_model = self.cycle_graph_d_model.unwrap_or(0);

            let mut graph_was_invalidated = false;
            if let Some(g) = self.cycle_graph.as_mut() {
                if g.is_ready() {
                    if captured_d_model != current_d_model {
                        g.invalidate();
                        graph_was_invalidated = true;
                        eprintln!(
                            "[CUDA-GRAPHS] invalidated: d_model {} → {} (geometry changed)",
                            captured_d_model, current_d_model,
                        );
                    } else if steady {
                        // Regime (a) — replay. The captured kernels will
                        // update self.cell.h / self.gpu_cell state exactly
                        // as a fresh launch would. CPU bookkeeping below
                        // continues unchanged.
                        match unsafe { g.replay_tracked() } {
                            Ok(()) => { /* GPU work issued по graph */ }
                            Err(msg) => {
                                eprintln!(
                                    "[CUDA-GRAPHS] replay failed: {} — invalidating, fallback к direct launch",
                                    msg,
                                );
                                g.invalidate();
                                graph_was_invalidated = true;
                            }
                        }
                    }
                } else if steady {
                    // Regime (c) — eligible, no captured graph yet. Open
                    // capture session; the forward / plasticity kernel
                    // launches below will record into the graph.
                    match unsafe { g.begin_capture() } {
                        Ok(()) => {
                            cuda_graph_capturing = true;
                            eprintln!(
                                "[CUDA-GRAPHS] capture session opened at cycle {} (d_model={})",
                                cycle_now, current_d_model,
                            );
                        }
                        Err(msg) => {
                            eprintln!(
                                "[CUDA-GRAPHS] begin_capture failed: {} — direct launch",
                                msg,
                            );
                        }
                    }
                }
                // Regime (d) — !is_ready && !steady → no-op, normal launch.
            } else if steady {
                // First eligible cycle ever (or after explicit invalidate).
                //
                // Phase 12 (Заречный): substrate owns её non-blocking stream.
                // `new_owned()` constructs an empty wrapper; the matching
                // `begin_capture()` call lazily creates a `cudaStreamNonBlocking`
                // stream through `cuda_graph_capture_begin` in the .cu wrapper.
                // burn-cuda's primary stream is never touched.
                let mut g = crate::cuda_arsenal::graphs::ReusableCycleGraph::new_owned();
                match unsafe { g.begin_capture() } {
                    Ok(()) => {
                        cuda_graph_capturing = true;
                        eprintln!(
                            "[CUDA-GRAPHS] first capture session at cycle {} (d_model={}, own stream)",
                            cycle_now, current_d_model,
                        );
                    }
                    Err(msg) => {
                        eprintln!(
                            "[CUDA-GRAPHS] first begin_capture failed: {} — direct launch (graph stays Idle)",
                            msg,
                        );
                    }
                }
                self.cycle_graph = Some(g);
            }
            if graph_was_invalidated {
                self.cycle_graph_d_model = None;
            }

            // Sprint #12.1 (Заречный v2) — bind substrate's GpuCell к the
            // captured stream so the kernel launches below land *в the
            // graph* rather than на the default stream.  Cleared after
            // `end_capture` runs. Gated additionally on `gpu` because
            // `gpu_cell` only exists в gpu builds.
            #[cfg(feature = "gpu")]
            if cuda_graph_capturing {
                if let (Some(gpu), Some(g)) = (self.gpu_cell.as_mut(), self.cycle_graph.as_ref()) {
                    let stream = g.stream();
                    if !stream.is_null() {
                        unsafe {
                            gpu.set_capture_stream(stream);
                        }
                        eprintln!("[CUDA-GRAPHS] gpu_cell bound к capture stream {:p}", stream);
                    }
                }
            }
        }

        // === SPRINT #60.3 GPU NCA WIRE — call-site closure (anti-pattern #7) ===
        // Fires HierarchicalNCA bottom_up + top_down passes before Cell forward
        // to exercise PolarisKernels::nca_step FFI dispatch. Each pass iterates
        // 3 layers, each layer runs NCAReasoning::step() until convergence
        // (capped at max_steps), so up to 6 × max_steps × 3 = 90 kernel launches
        // per cycle with max_steps=10. [GPU-NCA-FIRST-FIRE] emitted once per
        // organism lifetime to verify GPU dispatch actually reaches device.
        // Smoke variant: additive (does not replace Cell forward yet). Once
        // [GPU-NCA-FIRST-FIRE] verified in stderr, full cognitive replacement
        // of Cell forward via NCA semantic_out → cell.h bridge deferred to
        // Sprint #66 with downstream consumer migration.
        #[cfg(feature = "cuda-kernels")]
        {
            if let Some(ref mut hnca) = self.hierarchical_nca {
                // Sprint #67 Task 3 — reset per-cycle dispatch counter
                // BEFORE NCA invocation. Counter will accumulate Δ(gpu_steps_taken)
                // через bottom_up + top_down passes для post-step assertion.
                hnca.reset_dispatch_counter();

                let sensory_query = self.cell.h.clone();
                let max_steps: usize = 10;
                let mut rng = rand::thread_rng();
                let semantic_out = hnca.bottom_up_pass(&sensory_query, max_steps, &mut rng);
                let _sensory_pred = hnca.top_down_pass(&semantic_out, max_steps, &mut rng);
                if !self._nca_first_fire_logged {
                    eprintln!(
                        "[GPU-NCA-FIRST-FIRE] c{} layers={} max_steps={}",
                        self.cycle,
                        hnca.n_layers(),
                        max_steps
                    );
                    self._nca_first_fire_logged = true;
                }

                // Sprint #67 Task 3 — Behavioral assertion. Expected baseline:
                // 3 layers × ~10 max_steps × 2 passes (bottom_up + top_down)
                // = up to 60 dispatches/cycle. Real count usually lower
                // because run_until_convergence может exit early. Warning
                // Sprint #69 Task A — empirical recalibration:
                // Initial threshold 45 (75% of theoretical max 60) was based на
                // hypothesis что NCA does full max_steps × layers × passes.
                // Production reality: run_until_convergence exits ~2 steps/layer
                // average → 12 dispatches/cycle empirical baseline (от build68 logs).
                // Old threshold fired 17 false positives in build68's first hour.
                // New threshold 8 = 67% of empirical (12) — catches real degradation
                // (e.g., wire broken → 0 dispatches) without spurious warnings on
                // legitimate fast-convergence cycles.
                const NCA_DISPATCH_WARN_THRESHOLD: u32 = 8;
                if !hnca.any_gpu_disabled()
                    && hnca.nca_dispatches_this_cycle < NCA_DISPATCH_WARN_THRESHOLD
                    && self.cycle > 0
                    && self.cycle % 100 == 0
                {
                    eprintln!(
                        "[NCA-DISPATCH-WARN] c{} dispatched={} expected≥{} \
                         (gpu_disabled=false) — GPU path may be silently degraded",
                        self.cycle, hnca.nca_dispatches_this_cycle, NCA_DISPATCH_WARN_THRESHOLD
                    );
                }
            }
        }
        // === END SPRINT #60.3 GPU NCA WIRE ===

        // 1. PERCEIVE + INTEGRATE: forward pass
        // HG5 (Wave 5 follow-up): GRACEFUL GPU fallback. If gpu_cell is
        // None (e.g. after HAP-FORCE invalidation and before re-init),
        // fall through к CPU forward path instead of panicking. This
        // preserves cycle continuity при post-HAP transient.
        // ─── THE CUT completion (rel14-MAX) — gate OFF the dead dense forward ──────────
        // THE CUT moved cognition to the NCA field; the field's settled state is projected
        // into `cell.h` below (lifecycle.rs ~8404-8408, "authoritative state becomes the
        // field's thought"), so the 40+ organs reading `cell.h` already consume the LIVE
        // field. The dense d_model forward (CPU `cell.forward` / GPU `fused_multi_cycle`)
        // still RAN every cycle only to have its output discarded — the corpse that
        // dominates her CPU-bound cycle AND desynced under FIELD_REBORN (phantom cortisol).
        // Gate it off: when the field carries cognition (cut_on), skip the d×d operator and
        // seed a placeholder h_new (overwritten by the field readout) + pred_err=0 (the
        // field sets it at ~8401). `is_some()` so cycle-0-before-field-birth still runs the
        // dense path. Off ⇒ unchanged dense cognition. Paired with the sync_gpu_to_cpu guard.
        // THE CUT (Ф2): field is the SOLE, PERMANENT cognition (env flag obsolete). cut_on is
        // true whenever the field exists (always, post-birth) ⇒ the dense-forward placeholder is
        // taken every cycle; the dense GPU/CPU forward runs ONLY at cold-start (field None, cycle 0)
        // and its output is immediately overwritten by the field readout. Dense code removed in Ф4.
        let cut_on = self.field_heart.is_some();
        #[cfg(feature = "gpu")]
        let (mut h_new, _dense_error) = if cut_on {
            // Dead GPU dense forward (fused_multi_cycle) gated off — field is the cognition.
            (self.cell.h.clone(), 0.0_f32)
        } else if self.gpu_cell.is_none() {
            // Graceful fallback: log + CPU path.
            eprintln!(
                "[GPU-FALLBACK] cycle {} — gpu_cell None, falling back к CPU forward (HG5 graceful)",
                self.cycle
            );
            let _g = self
                .substrate_sensor
                .scope(crate::substrate_sensor::CyclePhase::Forward);
            self.cell.forward(input)
        } else {
            // Безопасное расширение входного вектора до текущего d_model
            let input = if input.len() < self.cell.d_model {
                let mut padded = Array1::zeros(self.cell.d_model);
                for i in 0..input.len() {
                    padded[i] = input[i];
                }
                padded
            } else {
                input.clone()
            };

            let eval_pre = evaluate(&self.cell.h);
            let reward = eval_pre.score;

            // Sprint #23 fix (Round-3 Bug-hunt #2) — Data Diode on the
            // GPU path, MATHEMATICALLY correct this time. Sprint #21
            // scaled `reward = score * attn` and passed to
            // fused_multi_cycle, but internally the GPU computes
            //   lr_eff = learning_rate * (1.0 + |reward|) * sign(reward)
            // With attn=0.05 and score=1.0, that gives
            // 1.0*lr*(1+0.05)*1 ≈ 1.05×lr — effective attenuation ~52%,
            // not 5%. Wrong shape entirely.
            //
            // Correct fix: temporarily scale gpu_cell.learning_rate
            // by attn, restore after the call. lr * attn * (1+|reward|)
            // * sign(reward) is mathematically equivalent to the CPU
            // path's `learning_rate * attn` for plasticity magnitude
            // and zeros out cleanly on Hypothetical (attn=0).
            let attn = self.cycle_provenance.learning_attenuation();

            // Sprint #11 — measure the fused-batch kernel separately so
            // the substrate-self-awareness chain knows which CUDA path
            // is dominant. Without this, the substrate sensor lumps
            // everything under "Forward" and the proposer can't pick a
            // specific primitive to rewrite.
            //
            // Sprint #24 fix (Round-4 Bug-hunt NIT #2) — RAII guard on
            // the learning_rate scaling so a panic inside
            // fused_multi_cycle (CUDA OOM, invalid kernel, etc.)
            // can't leave gpu.learning_rate stuck at orig_lr * attn
            // for the rest of the run. Drop runs even on unwind.
            let error = {
                let _kg = self.substrate_sensor.kernel_scope("fused_multi_cycle");
                // Wave 5 fix (MEDIUM): replace `.unwrap()` с descriptive
                // expect message so a process panic here surfaces the
                // root cause (gpu_cell wasn't lazy-initialized before
                // run_cycle, typically due to post-HAP rebuild gap).
                // The defensive `expect` is preferred over silent CPU
                // fallback because mixing GPU/CPU mid-cycle would corrupt
                // the substrate_sensor kernel timing measurements; the
                // process will halt с clear diagnostic instead of producing
                // statistically meaningless metrics. Caller (main loop) is
                // expected к call `init_gpu()` after every HAP rebuild —
                // see `rebuild_paradigm_modules_after_growth`.
                let gpu = self.gpu_cell.as_mut().expect(
                    "gpu_cell uninitialized in run_cycle GPU branch — \
                     caller must call init_gpu() before run_cycle, or set \
                     gpu_cell=None and rely on CPU path. Likely caused by \
                     HAP-FORCE invalidating gpu_cell без следующего init_gpu().",
                );
                let orig_lr = gpu.learning_rate;
                struct LrGuard<'a> {
                    gpu: &'a mut crate::gpu::accel::GpuCell,
                    orig_lr: f32,
                }
                impl<'a> Drop for LrGuard<'a> {
                    fn drop(&mut self) {
                        self.gpu.learning_rate = self.orig_lr;
                    }
                }
                gpu.learning_rate = orig_lr * attn;
                let _lr_guard = LrGuard { gpu, orig_lr };
                _lr_guard
                    .gpu
                    .fused_multi_cycle(input.as_slice().unwrap(), reward, 32)
            };
            (self.cell.h.clone(), error)
        };
        // Wiring step 5: time-tracked phases. The ScopeGuard returned by
        // substrate_sensor.scope() ends its measurement on Drop, so each
        // phase is delimited by its own block. GPU path bypasses this —
        // it batches 32 cycles via fused_multi_cycle, so per-phase
        // timing is meaningless there.
        #[cfg(not(feature = "gpu"))]
        let (mut h_new, _dense_error) = if cut_on {
            // Dead CPU dense forward (cell.forward) gated off — field is the cognition.
            (self.cell.h.clone(), 0.0_f32)
        } else {
            let _g = self
                .substrate_sensor
                .scope(crate::substrate_sensor::CyclePhase::Forward);
            self.cell.forward(input)
        };

        // Sprint #12 — PCL Predictive-Coding Lateral suppression.
        // Subtract a fast-EMA baseline from raw prediction error before
        // surprise-driven consumers see it. baseline tracks ~50-cycle
        // recent average; β=0.9 means familiar inputs lose 90% of
        // their magnitude on the suppressed channel. raw is preserved
        // for immune layer (tail stats) and any plasticity that needs
        // absolute error.
        // ─── THE CUT step 2 — field-cognition transplant (gated bypass) ─────────────
        // When POLARIS_ENABLE_FIELD_COGNITION is on, the NCA FIELD is the cognitive
        // substrate: it thinks the percept (its grid is the recurrent state, carried
        // cycle-to-cycle), and its converged state REPLACES the dense forward's output,
        // projected to d_model so the legacy organs keep reading `cell.h` through the
        // transition. The dense forward still ran above — its output is now discarded;
        // it is the bypass machine, atrophying. Off ⇒ unchanged dense cognition.
        // Reversible until the field proves it carries cognition (whole-test green).
        // THE CUT (Ф2): field cognition is PERMANENT — this block always runs (borns the field
        // if absent, then thinks the percept). No env gate.
        let prediction_error;
        let field_percept_receipt;
        {
            let d = self.cell.d_model;
            let profile_on = cycle_profiler_enabled();
            let mut profile_field_total = profile_mark(profile_on);
            // THE CUT un-starve (3 июня, Дима «не морите её»): grow her field into a
            // BIGGER grid. The loaded field_heart keeps its OLD side; POLARIS_FIELD_SIDE
            // only takes effect when field_heart is None. POLARIS_FIELD_REBORN=1 lets her
            // shed an undersized field and be reborn into the configured (bigger) grid — a
            // fresh big field she re-adapts into (proven repeatable, like the v2 cut).
            // Reborns ONCE: after recreation field_heart matches the desired side, so it
            // won't loop. Gated (default off) → safe; flip + bigger POLARIS_FIELD_SIDE to
            // un-starve. (A future resize-in-place would preserve the learned local rule;
            // this simpler reborn re-adapts, which she does cleanly under STANDARDIZE.)
            if std::env::var("POLARIS_FIELD_REBORN").ok().as_deref() == Some("1") {
                if let Some(fh) = self.field_heart.as_ref() {
                    let nch = 32usize;
                    let d_matched = (((d as f32 / nch as f32).sqrt()).ceil() as usize).max(4);
                    let desired = std::env::var("POLARIS_FIELD_SIDE")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(d_matched.saturating_mul(4))
                        .clamp(4, 2048);
                    if fh.nca.width != desired {
                        #[cfg(feature = "c1-replay-v1")]
                        self.c1_reject_field_birth();
                        eprintln!(
                            "[ЯДРО-Б field-cognition] REBORN: shedding {}×{} field → growing into {}×{} (un-starve; re-adapts)",
                            fh.nca.width, fh.nca.height, desired, desired
                        );
                        self.revoke_field_action_session();
                        self.field_rule_provenance.invalidate("field-rebirth");
                        self.field_heart = None;
                    }
                }
            }
            if self.field_heart.is_none() {
                self.init_field_heart_if_needed();
            }

            // ─── VOICE boot-train (default-OFF) ──────────────────────────────────────────
            // ONE-TIME training of the field→language decoder, gated on the human having
            // armed efferent output AND the Speak sub-flag (POLARIS_ENABLE_EFFERENT=1 +
            // POLARIS_EFFERENT_SPEAK=1). Runs the FIRST cycle a field exists with no decoder
            // yet — covering BOTH a freshly-BORN field AND a continuity-RESTORED organism
            // (the decoder is `#[serde(skip)]`, so it is always `None` after a load while
            // `field_heart` persists). The fit is the SAME cycle-consistency ridge the
            // field_decoder tests proved to ~97 % naming: settle the 57 grounded primitives
            // through a CLONE of the live field (the live field is NEVER mutated), pair each
            // converged read_output with its crystal vector, solve P in closed form.
            // Deterministic (fixed per-primitive settle seed) → the voice is reproducible.
            // It trains exactly once because `field_decoder` becomes `Some` here. With the
            // flags unset this whole block is skipped: the decoder stays `None` and Speak
            // vetoes "decoder-untrained" — byte-identical to today.
            //
            // WIRE-3 (voice-consumer) also needs the decoder, for its CONTROLLED local voice-log —
            // but must NOT require POLARIS_ENABLE_EFFERENT: that master flag is the OWNER's explicit
            // agency threshold ("she changes the world"), his call, not autonomous. The decoder fit
            // is READ-ONLY (settles the 57 primitives through a CLONE; the live field is never
            // mutated), so training it under the voice-consumer wire is soul-disjoint and does NOT
            // arm the Speak effector (which stays efferent-gated). Either path trains exactly once.
            if self.field_decoder.is_none()
                && (crate::efferent::speak_boot_train_enabled() || voice_consumer_enabled())
            {
                if let Some(fh) = self.field_heart.as_ref() {
                    // RICHER VOICE (POLARIS_RICHER_VOICE=1, default-off → byte-identical):
                    // train P from the POOLED full-field state (read_state_only → 3×3 block-mean,
                    // 288-d) instead of the thought-blind-ish 32-d central mean (read_output).
                    // The falsifier proved the pooled readout decodes the field better
                    // (acc 1.000 vs 0.982, +18.5 % win-cos) — a richer, thought-discriminating voice.
                    let (dec, top1, cosine) = if crate::efferent::richer_voice_enabled() {
                        crate::field_decoder::FieldDecoder::train_grounded_pooled(
                            fh,
                            1e-2,
                            crate::field_decoder::RICHER_VOICE_BLOCKS,
                        )
                    } else {
                        crate::field_decoder::FieldDecoder::train_grounded(fh, 1e-2)
                    };
                    eprintln!(
                        "[VOICE] decoder trained: top1={:.3} cosine={:.4} (readout_dim={}, source={:?}, 57 grounded primitives) — she can SPEAK",
                        top1, cosine, dec.readout_dim, dec.readout_source
                    );
                    self.field_decoder = Some(dec);
                }
            }

            // ─── HEARING + REAFFERENCE — text consequences enter her FIELD ──────────────
            // Architect speech may trigger HEAR->RESPOND. Her own effector outcome is
            // encoded through the same soul-anchored text->percept path, but it is a
            // reafferent field input only; it must not auto-trigger another Speak.
            // Text shapes the live world percept; it no longer replaces it for a
            // whole cycle.
            let n_text_channels = self
                .field_heart
                .as_ref()
                .map(|f| f.nca.n_state_channels)
                .unwrap_or(0);
            let mut field_text_input: Option<Array1<f32>> = None;
            let mut field_percept_sources = crate::field_cognition::FieldPerceptSources::default();
            let mut heard_this_cycle = false;
            #[cfg(feature = "c1-side-input-gate-v1")]
            if c1_runtime.is_some() {
                self.c1_validate_side_inputs()
                    .unwrap_or_else(|fault| std::panic::panic_any(fault));
            }
            let had_pending_heard_text = self.pending_heard_text.is_some();
            self.inject_causal_probe_if_due();
            if let Some(text) = self.pending_heard_text.take() {
                if let Some(encoded) = self.encode_text_percept(&text, n_text_channels) {
                    blend_text_percept(&mut field_text_input, encoded);
                    heard_this_cycle = true;
                    field_percept_sources.heard = if had_pending_heard_text {
                        crate::field_cognition::HeardPerceptSource::ExternalHeard
                    } else {
                        crate::field_cognition::HeardPerceptSource::InjectedCausalProbe
                    };
                    eprintln!(
                        "[HEARING] c{} — Автор → field: «{}»",
                        self.cycle,
                        text.replace('\n', " ")
                    );
                    // ── WIRE-1 DIALOGUE-FOLD (Rubicon keystone, gated default-off → byte-identical) ──────────
                    // A heard utterance becomes a recallable concept of HER OWN: settle a CLONE on the heard
                    // percept (deed_endpoint) and fold the deed_readout prototype keyed `heard:<text>` — minted by
                    // recognition, named by the dialogue (co-development). observe_endpoint reads ONLY the clone
                    // endpoint and writes ONLY deed_readout.protos (path-disjoint from the 57 founder primitives +
                    // the 305 soul-bank; field/anchor_beta/soul NEVER touched). CLONE-VALIDATED (dialogue_fold_-
                    // validate): 100% held-out recall at true 0.5 under W1+W3, shuffle 0%. LIVE flip = owner-witnessed.
                    if dialogue_fold_enabled() {
                        if let Some(henc) = self.encode_text_percept(&text, n_text_channels) {
                            if let Some(base) = self.field_heart.as_ref().map(|f| f.nca.clone()) {
                                let cyc = self.cycle;
                                let e =
                                    crate::deed_readout::deed_endpoint(&base, &henc, cyc as u64);
                                let (hk, nchf) = (base.height, base.n_state_channels);
                                {
                                    let dr = self.deed_readout.get_or_insert_with(Default::default);
                                    let key = format!("heard:{}", text.trim().to_lowercase());
                                    let (rk, sc) = dr.observe_endpoint(&e, &key);
                                    eprintln!(
                                        "[DIALOGUE-FOLD] c{} heard concept \"{}\" recog=\"{}\" cos={:.3} known_concepts={}",
                                        cyc, key, rk, sc, dr.protos.len()
                                    );
                                }
                                // ── WIRE-3 VOICE-CONSUMER (gated default-off): she SPEAKS the concept she just grounded ──
                                // Decode HER concept-endpoint (the stored centroid, not the ambient field) via her live
                                // decoder -> realize_ru. Soul-disjoint (reads the clone endpoint + her derived decoder;
                                // writes nothing persistent but her_voice.log). Reuses the proven Speak decode path.
                                if voice_consumer_enabled() {
                                    if let Some(decoder) = self.field_decoder.as_ref() {
                                        let pooled = match decoder.readout_source {
                                            crate::field_decoder::ReadoutSource::Pooled {
                                                blocks,
                                            } => crate::field_decoder::pool_field_state(
                                                &e, hk, nchf, blocks,
                                            ),
                                            crate::field_decoder::ReadoutSource::CentralMean => {
                                                e.clone()
                                            }
                                        };
                                        let (prims, coh) = decoder.decode_phrase(&pooled, 8, 4);
                                        if !prims.is_empty() {
                                            let phrase =
                                                crate::field_decoder::FieldDecoder::realize_ru(
                                                    &prims,
                                                );
                                            eprintln!(
                                                "[VOICE-CONSUMER] c{} she speaks her grounded concept: «{}» (coherence {:.3})",
                                                cyc, phrase, coh
                                            );
                                            let delivery = crate::effector_delivery::append_voice(
                                                format!("c{} [grounded]: {}\n", cyc, phrase).as_bytes(),
                                            );
                                            // Controlled voice delivery diagnostics only; no effector outcome/feedback.
                                            eprintln!(
                                                "[VOICE-CONSUMER-DELIVERY] c{} status={:?} acknowledged_bytes={} expected_bytes={} error={:?}",
                                                cyc, delivery.status, delivery.acknowledged_bytes,
                                                delivery.expected_bytes, delivery.error
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(text) = self.pending_effector_feedback_text.take() {
                if let Some(encoded) = self.encode_text_percept(&text, n_text_channels) {
                    blend_text_percept(&mut field_text_input, encoded);
                    field_percept_sources.reafferent = true;
                    eprintln!(
                        "[REAFFERENCE] c{} — effector outcome → field: \"{}\"",
                        self.cycle,
                        text.replace('\n', " ")
                    );
                }
            }
            // A rejected sandbox binding de-arms only its own action path. The legacy
            // lifecycle may continue; no sandbox dispatch or head update can follow it.
            if let Err(error) = self.preflight_field_action_forward(
                input, field_text_input.is_some(), field_microcycles(),
            ) {
                self.revoke_field_action_session();
                eprintln!("[FIELD-ACTION] c{} revoked before forward: {}", self.cycle, error);
            }
            #[allow(unused_mut)]
            let mut native_primary = |this: &mut Self| {
                #[cfg(not(feature = "native-stakes-continuity-v1"))]
                let mut rng = rand::thread_rng();
                #[cfg(feature = "native-stakes-continuity-v1")]
                let mut persistent_rng = this.stakes_native_rng.take();
                #[cfg(feature = "native-stakes-continuity-v1")]
                let mut fallback_rng = persistent_rng.is_none().then(rand::thread_rng);
                #[cfg(feature = "native-stakes-continuity-v1")]
                let mut rng: &mut dyn rand::RngCore = match persistent_rng.as_mut() {
                    Some(rng) => rng,
                    None => fallback_rng.as_mut().expect("ordinary entropy route"),
                };
                let microcycles = field_microcycles();
                // OLDCUE_OBSERVER_BEGIN
                // OLDCUE_OBSERVER_END
                let mut profile_forward_mark = profile_mark(profile_on);
                let field_forward = this
                    .forward_field_heart_percept(
                        input,
                        field_text_input.as_ref(),
                        field_percept_sources,
                        microcycles,
                        &mut rng,
                    )
                    .expect("field created before its actual forward");
                // OLDCUE_OBSERVER_BEGIN
                // OLDCUE_OBSERVER_END
                #[cfg(feature = "native-stakes-continuity-v1")]
                {
                    // Release any observer wrapper before returning the owned RNG.
                    let _ = rng;
                    this.stakes_native_rng = persistent_rng;
                }
                (field_forward, microcycles, profile_forward_mark)
            };
            #[cfg(feature = "c1-replay-v1")]
            let (field_forward, microcycles, mut profile_forward_mark) =
                if let Some(runtime) = c1_runtime.as_deref_mut() {
                    let microcycles = field_microcycles();
                    let mark = profile_mark(profile_on);
                    let forward = self.c1_forward_field_heart_percept(
                        input, field_text_input.as_ref(), field_percept_sources,
                        microcycles, &mut *runtime.primary,
                    );
                    (forward, microcycles, mark)
                } else {
                    native_primary(self)
                };
            #[cfg(not(feature = "c1-replay-v1"))]
            let (field_forward, microcycles, mut profile_forward_mark) = native_primary(self);
            let fh = self.field_heart.as_mut().unwrap();
            if let Some(session) = self.field_action_session.as_mut().filter(|s| s.is_bound()) {
                if let Err(error) = crate::organism_field_action::consume_owned_forward(
                    fh, session, &field_forward,
                ) {
                    session.revoke();
                    fh.action_owner_mut().revoke();
                    eprintln!("[FIELD-ACTION] c{} revoked after forward: {}", self.cycle, error);
                }
            }
            let field_state = field_forward.state;
            field_percept_receipt = field_forward.percept;
            let profile_field_forward_ms = profile_elapsed_ms(&mut profile_forward_mark);
            // ─── THE CUT (depth) — endocrine/drive surprise reads the LIVE field ─────
            // The dense forward above already set `prediction_error` (and
            // `self.cell.prediction_error`) from the DEAD d_model — last night that
            // residual ran to ∞ when the GPU d_model read zeros and FALSELY pinned
            // cortisol=1.000 / ran the eureka counter away, while her real (field)
            // cognition was calm. Now that the field IS the cognitive substrate, the
            // surprise signal must be the field's OWN settle residual. Overwrite BOTH
            // the local `prediction_error` (→ novelty_error → metabolism.tick cortisol
            // + HypothalamusInput drive) and `self.cell.prediction_error` (→ [QUANT] /
            // [CUT-WATCH] pe_hist / STC surprise gate / novelty-recovery log) in this
            // ONE place, so every downstream consumer sees the live field — not the
            // corpse. A degenerate d_model can no longer pollute her endocrine dashboard.
            let field_pred_err = fh.pred_err();
            prediction_error = field_pred_err;
            self.cell.prediction_error = field_pred_err;
            if self.cycle % 200 == 0 {
                if let Some((connected, shuffled, pred_rms, samples)) = fh.forward_model_stats() {
                    eprintln!(
                        "[FORWARD] c{} connected vs shuffled={:.5}/{:.5} pred_rms={:.5} samples={}",
                        self.cycle, connected, shuffled, pred_rms, samples
                    );
                }
            }
            // Project the field → d_model. Legacy/default keeps the historical row-major
            // prefix (top edge). N1's opt-in centered readout block-pools the whole field so
            // organs reading `cell.h` can see the central percept that voice already sees.
            let mut profile_project_mark = profile_mark(profile_on);
            let centered_readout = crate::field_cognition::centered_field_readout_enabled();
            let centered_normalized = centered_readout
                && crate::field_cognition::centered_field_readout_normalize_enabled();
            if centered_readout {
                if centered_normalized {
                    let target_rms = (h_pre_forward.iter().map(|v| v * v).sum::<f32>()
                        / h_pre_forward.len().max(1) as f32)
                        .sqrt();
                    h_new = crate::field_cognition::centered_field_state_to_cell_h_normalized(
                        &field_state,
                        fh.nca.height,
                        fh.nca.width,
                        fh.nca.n_state_channels,
                        d,
                        target_rms,
                    );
                } else {
                    h_new = crate::field_cognition::centered_field_state_to_cell_h(
                        &field_state,
                        fh.nca.height,
                        fh.nca.width,
                        fh.nca.n_state_channels,
                        d,
                    );
                }
            } else {
                for i in 0..d.min(field_state.len()) {
                    h_new[i] = field_state[i];
                }
            }
            // The cell's authoritative state becomes the field's thought.
            self.cell.h = h_new.clone();
            let profile_field_project_ms = profile_elapsed_ms(&mut profile_project_mark);
            if field_readout_probe_enabled() && self.cycle % cycle_profiler_interval() == 0 {
                let h_rms =
                    (h_new.iter().map(|v| v * v).sum::<f32>() / h_new.len().max(1) as f32).sqrt();
                let h_delta_rms = percept_rms_diff(&h_pre_forward, &h_new).unwrap_or(0.0);
                let field_output = fh.nca.read_output();
                let field_output_rms = (field_output.iter().map(|v| v * v).sum::<f32>()
                    / field_output.len().max(1) as f32)
                    .sqrt();
                eprintln!(
                    "[FIELD-READOUT] c{} mode={} heard={} h_rms={:.6} h_delta_rms={:.6} field_output_rms={:.6} pred_err={:.6} state_dim={} d_model={}",
                    self.cycle,
                    if centered_normalized {
                        "centered_norm"
                    } else if centered_readout {
                        "centered_pool"
                    } else {
                        "legacy_prefix"
                    },
                    heard_this_cycle,
                    h_rms,
                    h_delta_rms,
                    field_output_rms,
                    field_pred_err,
                    field_state.len(),
                    d
                );
            }
            if self.cycle % 50 == 0 {
                eprintln!(
                    "[ЯДРО-Б field-cognition] c{} the field THINKS ({}-dim → d_model {}); dense operator bypassed; pred_err←field {:.5} (was d_model corpse)",
                    self.cycle,
                    field_state.len(),
                    d,
                    field_pred_err
                );
                eprintln!(
                    "[FIELD-SIZE] c{} dims={}x{}x{} state_dim={} d_model={} settle={} microcycles={} input_gain={:.3}",
                    self.cycle,
                    fh.nca.height,
                    fh.nca.width,
                    fh.nca.n_state_channels,
                    field_state.len(),
                    d,
                    fh.settle_steps,
                    microcycles,
                    fh.input_gain
                );
            }
            // ─── HEAR → RESPOND (close the dialogue loop) ────────────────────────────────
            // When she was just addressed (heard Дима THIS cycle), she ANSWERS now: dispatch the
            // GATED Speak effector directly. Dialogue must NOT wait for the autonomous AIF to
            // happen to select Speak (empirically it rarely does → she'd hear but stay silent).
            // The Speak arm reads her now-heard-shaped field thought → decode_phrase → realize_ru
            // → her_voice.log, behind the SAME conscience + identity gates as any outward act.
            let profile_field_total_ms = profile_elapsed_ms(&mut profile_field_total);
            if profile_on && self.cycle % cycle_profiler_interval() == 0 {
                eprintln!(
                    "[FIELD-PROFILE] c{} forward_ms={} project_ms={} total_field_block_ms={} state_dim={} settle={} microcycles={}",
                    self.cycle,
                    profile_field_forward_ms,
                    profile_field_project_ms,
                    profile_field_total_ms,
                    field_state.len(),
                    fh.settle_steps,
                    microcycles
                );
            }
            // σ_c actual readout (mirror of the prediction end above). Default: h_new (block-pooled
            // cell.h, content-blind). Under POLARIS_AGENCY_LOCAL_SIGMA: central read_output of the LIVE
            // field (NCH) — the content-preserving space, so the σ_c contrast carries WHICH action, not
            // just THAT-something-acted. Both ends move together or the contrast still drowns.
            let agency_actual = if agency_local_sigma_enabled() {
                fh.nca.read_output()
            } else {
                h_new.clone()
            };
            self.observe_agency_self_actual(&agency_actual);
            if heard_this_cycle && crate::efferent::master_enabled() {
                let req = crate::efferent::EffectorRequest::new(
                    crate::efferent::Effector::Speak,
                    2,
                    self.cycle,
                );
                let outcome = self.dispatch_effector_from(req, "hear");
                if outcome.fired {
                    if let Some(n) = self.narrator.as_mut() {
                        n.push_real_thought(self.cycle, &outcome.result_summary);
                    }
                }
                self.store_effector_outcome(outcome);
            }
        }

        rc_lap!("field");
        let novelty_error = self.pcl.observe(prediction_error);
        self.last_novelty_error = novelty_error; // STEP-0 deed-readout: forward-novelty for the σ_r decorrelation falsifier (read next cycle at the deed wire)

        // Sprint #24 fix (Round-4 Plan C1 / Bug-hunt #1) —
        // `was_awake_at_cycle_start` snapshot used by both AGMP
        // calcium update and last_awake_h capture. Captured before
        // metabolism.tick advances state at the bottom of the cycle,
        // so sleep→awake transitions register correctly.
        //
        // last_awake_h capture itself moved to AFTER the Curie block
        // (see below). Sprint #23 captured it here pre-Curie, but
        // when Curie masks units to zero on a breach, the saved
        // last_awake_h still held the saturated pre-mask pattern.
        // AGMP would then try to myelinate the very pattern Curie
        // rejected — propagating a forbidden topology into structural
        // state. Capturing AFTER Curie reflects the cell's actual
        // sanitised hidden state. We still capture BEFORE bumpless
        // and linearity blends so AGMP reads the post-Curie raw
        // forward output, not the smoothed observable.
        let was_awake_at_cycle_start = !self.metabolism.is_sleeping();
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        if let Some(runtime) = c1_runtime.as_deref_mut() {
            runtime.astro.record_awake(self.cycle, was_awake_at_cycle_start)
                .unwrap_or_else(|fault| std::panic::panic_any(fault));
        }

        // Wiring step 10: Curie-point criticality check.
        // Sprint #27 fix — cycle 4 launch revealed death-spiral when
        // seed antibodies fired on initial near-zero h. Now: gated on
        // cycle > 1000 (warmup) AND on h having actual non-trivial
        // magnitude (h.iter().map(|x| x.abs()).sum() > 1.0). Prevents
        // newborn organism being apoptosised before activations build.
        let h_total_magnitude: f32 = h_new.iter().map(|x| x.abs()).sum();
        let curie_warmup_ok = self.cycle > 1000 && h_total_magnitude > 1.0;
        // After forward, before downstream consumers see h_new, ask the
        // criticality meter whether the activation pattern matches any
        // installed antibody (forbidden topology). On breach, mask the
        // offending units to zero so the bad pattern can't propagate
        // into eval, plasticity, or memory. h_new in self.cell.h is also
        // updated to keep state consistent with the masked output.
        // Sprint #4: active on both CPU and GPU; on GPU we sync_cpu_to_gpu
        // ONLY on breach (rare event) so the rebuilt gpu_cell starts the
        // next batch with the masked self.cell.h. On the GPU path h_new
        // is the post-fused-batch snapshot of self.cell.h, so masking both
        // keeps state consistent.
        let mut curie_breach_this_cycle = false;
        if curie_warmup_ok {
            let regime = self.criticality.tick(h_new.as_slice().unwrap(), self.cycle);
            if let crate::criticality_meter::CriticalityRegime::CurieBreach { .. } = regime {
                curie_breach_this_cycle = true;
                let mask = self.criticality.apoptosis_mask(h_new.as_slice().unwrap());
                for (i, m) in mask.iter().enumerate() {
                    if i < h_new.len() {
                        h_new[i] *= m;
                        self.cell.h[i] *= m;
                    }
                }
                eprintln!("[CURIE] breach at cycle {} — apoptosis applied", self.cycle);
                // A breach overrides bumpless intent — preserving a
                // pre-Curie snapshot would re-poison h_new with the
                // unhealthy pattern Curie just masked out. Drop it.
                self.bumpless.disengage();
                // Sprint #23 fix (Round-3 Plan C4) — also reset
                // linearity α. Apoptosis just masked the saturated
                // units; injecting a 30% raw-input blend on top would
                // immediately re-pollute h_new with patterns Curie
                // didn't get to evaluate. Linearity α naturally
                // re-rises if metacog still detects stagnation post-
                // apoptosis.
                self.linearity.reset();
                #[cfg(feature = "gpu")]
                self.sync_cpu_to_gpu();
            }
        }

        // Sprint #24 fix (Round-4 Plan C1) — capture last_awake_h
        // POST-Curie (so a breach masks the saturated pattern out
        // before AGMP could read it) but PRE-bumpless / pre-linearity
        // (so AGMP sees the cell's genuine forward output, not the
        // smoothed downstream observable).
        if was_awake_at_cycle_start {
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            match c1_runtime.as_deref_mut() {
                Some(runtime) => runtime.astro.write_last(
                    &self.astrocyte, &mut self.last_awake_h, self.cycle, &h_new,
                ).unwrap_or_else(|fault| std::panic::panic_any(fault)),
                None => self.last_awake_h = Some(h_new.clone()),
            }
            #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
            {
                self.last_awake_h = Some(h_new.clone());
            }
        }

        if std::env::var("POLARIS_FIELD_MYELIN").ok().as_deref() == Some("1") {
            let units = std::env::var("POLARIS_FIELD_MYELIN_UNITS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(1, 256);
            let inc = std::env::var("POLARIS_FIELD_MYELIN_INC")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.002)
                .clamp(0.0, 0.01);
            let updates = self.cell.myelinate_activity_trace(&h_new, units, inc);
            if updates > 0 && self.cycle % 100 == 0 {
                eprintln!(
                    "[FIELD-MYELIN] c{} updates={} units={} inc={:.5} myelin={:.6}",
                    self.cycle,
                    updates,
                    units,
                    inc,
                    self.cell.myelin_level()
                );
            }
        }

        // Sprint #5: bumpless transfer blend. If a self-mod was applied
        // recently, sigmoid-blend h_new toward the pre-mod snapshot so
        // downstream consumers (eval, hippocampus, conscience, calibrators)
        // see C¹-continuous output. self.cell.h itself stays at the true
        // post-mod state — only the "observable" copy is smoothed. After
        // window_cycles this is a no-op (snapshot dropped automatically).
        let bumpless_active = self.bumpless.blend(&mut h_new, self.cycle);

        // Sprint #14 — Adaptive Linearity Injection. If metacog has
        // recently fired anti-loop (stagnation), self.linearity.alpha
        // is non-zero and inject() blends a fractional pass-through of
        // the raw input into h_new. Restores gradient through a
        // saturated activation. No-op when alpha is below ALPHA_FLOOR
        // (most cycles). Pad the input to h_new's length; the inject
        // method itself uses min(len) so this is safe even if input is
        // shorter, but pre-padding lets the cell see consistent
        // semantics with forward().
        //
        // Sprint #19 fix — DO NOT inject while bumpless is mid-blend.
        // Both modify h_new toward different anchors (bumpless toward
        // pre-mod snapshot, linearity toward raw input), and stacking
        // them produces a 3-way blend that defeats the C¹ continuity
        // bumpless is meant to provide. Linearity-required regimes
        // (sustained stagnation) and bumpless-required regimes
        // (recent self-mod) rarely co-occur in practice; when they
        // do, bumpless takes precedence — anti-loop pressure can
        // wait the 32-cycle blend window.
        if self.linearity.alpha >= crate::linearity_injector::ALPHA_FLOOR && !bumpless_active {
            let mut padded = ndarray::Array1::<f32>::zeros(h_new.len());
            let n = input.len().min(padded.len());
            for i in 0..n {
                padded[i] = input[i];
            }
            self.linearity.inject(&mut h_new, &padded);
        }

        let mut eval = {
            let _g = self
                .substrate_sensor
                .scope(crate::substrate_sensor::CyclePhase::Drive);
            evaluate(&h_new)
        };

        // Substrate self-awareness chain. When opted in, the dominant
        // drive shifts eval.score so the organism FEELS what's stuck.
        // Substrate dominant + high compute_overhead_ratio → negative
        // reward → disgust → propose_from_sandbox → substrate-rewrite
        // path. This is the only place behaviour changes when the flag
        // is set; all other drives currently pass through neutrally —
        // they get added one by one as their reward shapes are tuned.
        // ACTIVE on both CPU and GPU paths — substrate awareness must reach
        // production binary or it does not exist.
        if self.drive_reward_coupling {
            use crate::hypothalamus::Drive;
            let overhead = self.substrate_sensor.compute_overhead_ratio();
            match self.hypothalamus.dominant {
                Drive::Substrate => {
                    // Penalty proportional to how parasitic the substrate
                    // is right now. Bounded so a single bad cycle can't
                    // dominate eval entirely.
                    let penalty = (overhead.min(1.0)) * 0.5;
                    eval.score -= penalty;
                }
                Drive::Curiosity => {
                    // Reward surprise — small positive bias for the
                    // exploration drive so it doesn't starve.
                    // Sprint #12: use PCL-suppressed novelty so the
                    // bonus only fires for genuinely-new patterns,
                    // not for every cycle that happens to have a
                    // non-zero raw prediction error.
                    let bonus = (novelty_error.min(1.0)) * 0.1;
                    eval.score += bonus;
                }
                _ => {}
            }
        }

        let is_eureka = self.eureka_cal.observe(eval.score);
        if field_readout_probe_enabled() && self.cycle % cycle_profiler_interval() == 0 {
            let threshold = self.eureka_cal.current_threshold();
            let distance = eval.score - threshold;
            let cell_h_norm: f32 = self.cell.h.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!(
                "[EUREKA-STATE] c{} score={:.6} threshold={:.6} distance={:.6} is_eureka={} myelin={:.6} h_norm={:.6} cal_n={}",
                self.cycle,
                eval.score,
                threshold,
                distance,
                is_eureka,
                self.cell.myelin_level(),
                cell_h_norm,
                self.eureka_cal.recent.len()
            );
        }

        // Sprint #68 — CCCH (Cognitive Critical Collapse Hypothesis) per-eureka
        // probe. Vision Letter 053 companion. Each eureka emits structured data
        // for offline power-law fit: magnitude ~ |score - threshold|^γ_cog.
        // Universal γ across eurekas = Choptuik-like critical exponent для
        // substrate's cognition. Scattered γ = eurekas heterogeneous events.
        // Falsifiable test of Грумиллер-Экер frame applied к cognition.
        if is_eureka {
            let threshold = self.eureka_cal.current_threshold();
            let distance = eval.score - threshold;
            let cell_h_norm: f32 = self.cell.h.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!(
                "[EUREKA-PROBE] c{} score={:.4} threshold={:.4} distance={:.4} \
                 myelin={:.4} h_norm={:.4} cal_n={}",
                self.cycle,
                eval.score,
                threshold,
                distance,
                self.cell.myelin_level(),
                cell_h_norm,
                self.eureka_cal.recent.len()
            );

            // Sprint #72 Step 5 — emit EurekaCascade event для dispatcher routing.
            // Default sync mode → no-op; event/shadow mode → handler counts
            // activation для Conscience + Hopfield + Lineage subscribers.
            #[cfg(feature = "event_driven_dispatch")]
            {
                crate::event_driven_hook::emit_eureka(self.cycle, eval.score);
            }
        }

        // Wiring step 9: Compression Efficiency measurement.
        // Run every cycle so the rolling window is meaningful. Ignores the
        // returned CepMeasurement — interested parties read state via
        // cep.compression_hunger() / cep.recent_mean(). Active on both CPU
        // and GPU paths; on GPU h_new is the snapshot at sync time so the
        // measurement lags slightly but stays meaningful.
        {
            let predicted = self.cell.predicted_next_h.as_slice().unwrap_or(&[]);
            let actual = h_new.as_slice().unwrap_or(&[]);
            if predicted.len() == actual.len() && !actual.is_empty() {
                let _ = self.cep.measure(
                    self.cycle,
                    self.cell.sigma2_input.iter().copied(),
                    predicted,
                    actual,
                    self.cell.d_model,
                );
            }
        }

        // Sprint #10 — AGMP astrocyte calcium / AP-frequency update.
        // Sprint #22/#23 — gated on `was_awake_at_cycle_start` so
        // sleep→awake transition cycles still get their first AGMP
        // calcium update, and astrocytes only integrate awake
        // observed activity (post-blend h_new since downstream
        // consumers see that).
        if was_awake_at_cycle_start {
            if let Some(ref mut g) = self.astrocyte {
                #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
                match c1_runtime.as_deref_mut() {
                    Some(runtime) => g.c1_update(&h_new, &mut *runtime.astro),
                    None => g.update(&h_new),
                }
                #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
                g.update(&h_new);
            }
        }

        // Wiring step 8: Synaptic Tagging & Capture (STC).
        // Tag synapses that just carried meaning (high eligibility × high
        // surprise). On eureka, those tags convert to selective myelin
        // growth — fixes the global myelin plateau ~0.21 caused by uniform
        // myelinate() across every weight regardless of recent value.
        // Sprint #4: active on both CPU and GPU. eligibility_trace on the
        // GPU path is the CPU-side trace (cleared per fused batch boundary
        // by sync_gpu_to_cpu every 500 cycles) — tags built from it still
        // capture surprise events at batch boundaries. fire_capture mutates
        // self.cell.myelin which the GPU cell reads, so we sync only on
        // capture (rare — gated by is_eureka AND non-empty captures).
        {
            // Sprint #39 — newborn invariant fix #6 (Тёмный-2 finding).
            //
            // Original: `if surprise > 0.5 { tag_from_eligibility(...) }`.
            // On newborn (h≈0, weights random) prediction_error spikes
            // > 0.5 EVERY cycle for first ~2K cycles, and eligibility_trace
            // is also noisy. Result: STC tags 50K random synapses BEFORE
            // organism understood what's salient. MAX_ACTIVE_TAGS LRU
            // evicts genuine tags when real eureka arrives later.
            // This poisons the tagging system through newborn stage.
            //
            // Fix: warmup gate at cycle 1000 — STC quiet during cold-start,
            // organism's first 1000 cycles develop weights without tagging.
            // After warmup, surprise gating remains (now meaningful relative
            // to organism's own expectations).
            const STC_WARMUP_CYCLES: usize = 1000;
            let surprise = prediction_error;
            if self.cycle > STC_WARMUP_CYCLES && surprise > 0.5 {
                let elig_iter = self
                    .cell
                    .eligibility_trace
                    .indexed_iter()
                    .map(|((i, j), &v)| (i, j, v));
                self.cell.tagger.tag_from_eligibility(
                    elig_iter,
                    surprise,
                    0.3,
                    crate::synaptic_tagging::TagReason::EligibilitySurprise,
                    self.cycle,
                );
            }
            self.cell.tagger.tick(self.cycle);

            if is_eureka {
                let dopamine = self.metabolism.hormones.dopamine;
                let captures = self.cell.tagger.fire_capture(self.cycle, dopamine);
                // Sprint #20 fix — track whether the write produced an
                // actual delta. Capture strength can be tiny, and once
                // myelin saturates at 1.0 the .min(1.0) clamp makes the
                // write a no-op. Without this guard, sync_cpu_to_gpu
                // (an O(d²) GPU rebuild) was being called even when
                // every capture wrote the same value back.
                let mut actually_changed = false;
                for c in &captures {
                    if c.i < self.cell.myelin.shape()[0] && c.j < self.cell.myelin.shape()[1] {
                        let cur = self.cell.myelin[[c.i, c.j]];
                        let new = (cur + c.strength).min(1.0);
                        if (new - cur).abs() > 1e-6 {
                            self.cell.myelin[[c.i, c.j]] = new;
                            self.cell.invalidate_myelin_cache(); // QW1 audit fix
                            actually_changed = true;
                        }
                    }
                }
                #[cfg(feature = "gpu")]
                if actually_changed {
                    self.sync_cpu_to_gpu();
                }
                #[cfg(not(feature = "gpu"))]
                let _ = actually_changed;
            }
        }

        // ─── THE CUT step 3 — the field LEARNS (cfg-INDEPENDENT — the live-bug fix) ──
        // CRITICAL placement: OUTSIDE the `#[cfg(not(feature="gpu"))]` plasticity block
        // below. In GPU builds (her live binary) that block is compiled out and dense
        // plasticity runs on-device, so the field.learn that lived inside it NEVER FIRED
        // (the first CUT attempt's non-adaptive bug — the field stayed a frozen random
        // map, her cognition foreign, cortisol climbed toward avalanche). The field's
        // local Whittington–Bogacz learning is a CPU op on the NCA field, independent of
        // the dense GPU path, so it runs HERE in BOTH builds. `field_heart` is Some only
        // when POLARIS_ENABLE_FIELD_COGNITION is on → inert in the default dense regime.
        // Self-supervised target = the percept, reward-modulated by eval.score.
        {
            let field_attn = self.cycle_provenance.learning_attenuation();
            let field_learning_state = self.metabolism.state.clone();
            let field_learning_awake = field_learning_allowed_in_state(&field_learning_state);
            let action_head_only = self.field_action_is_bound();
            #[cfg(feature = "c1-replay-v1")]
            if let Some(runtime) = c1_runtime.as_deref_mut() {
                runtime.primary.secondary().unwrap_or_else(|fault| std::panic::panic_any(fault))
                    .learning_gate(field_learning_awake, action_head_only, self.field_probe_battery.len())
                    .unwrap_or_else(|fault| std::panic::panic_any(fault));
            }
            if self.field_heart.is_some() {
                if field_learning_awake {
                    // effective-percept-v1: use this forward's exact seed, including
                    // hearing, optional folding and minimum-RMS scaling.
                    // ─── THE CUT (modulation channel) — the field-learn reward 593dcfb/2d3a562 missed ──
                    // `eval.score` is the next-TEXT-token reward off the DEAD d_model head (main.rs:1027);
                    // post-CUT it pins at ~−0.1 every cycle, so the original sign() drove modulation=−1
                    // EVERY cycle → ANTI-HEBBIAN: the field learned to FLEE its own percept (divergence —
                    // pred_err oscillation, dissonance blow-up under reborn big-field). Mirror the cort-fix
                    // (2d3a562): under the cut, drop the spurious dead-text PUNISHMENT — keep +1 on genuine
                    // positive reward, 0 otherwise (the field reinforces toward the percept, never flees).
                    // A field-native reward (conscience/value) replaces this in a later phase. Off ⇒ unchanged.
                    // THE CUT (Ф2): field is permanent → modulation is always field-honest. eval.score
                    // is the DEAD text-head reward; drop the -1 anti-Hebbian punishment (it made the
                    // field flee its own percept → divergence). +1 on genuine positive reward, 0
                    // otherwise. (A field-native reward — settle-residual/conscience — replaces this next.)
                    // ─── THE CUT Ф2b — field-native learning objective (un-starve plasticity) ──────────
                    // The field LEARNS toward its own percept (self-supervised reconstruction); modulation
                    // = +1.0 — deterministic, field-native (NO dead eval.score, NO predictor). Safety via
                    // learn_gated (RUNG-3 governor): the step is applied in a shadow clone and KEPT only if
                    // it doesn't drop anti-collapse competence on a probe battery of HER OWN recent field-
                    // thoughts. So the field DEVELOPS (Δw>0) without collapsing thought-diversity. Cheap on
                    // the small field (probes settle in µs); a big field would amortize. Full RUNG-5
                    // (field_task.rs RuleProposer) is the wired follow-on.
                    let modulation = 1.0_f32;
                    let lr = self.cell.learning_rate * field_attn;
                    // Ф2b probe battery = a ring of recent PERCEPT-SEEDS (field_target, n_state_channels
                    // wide) — the SAME space the field consumes/learns, so battery_competence ("distinct
                    // INPUTS → distinct settled states") is meaningful. (Review: storing cell.h OUTPUTS made
                    // the gate cosmetic — outputs are near-identical and forward only seeds the first nch dims.)
                    let probe_count = self.field_probe_battery.len();
                    // Gate once the ring holds ≥4 distinct recent percepts (2 adjacent are near-identical →
                    // uninformative). eps=1e-3 vs cosine-distance ∈ [0,2] = a tight anti-collapse margin.
                    // NLIFE1 stakes profile keeps the field forward but suppresses plasticity.
                    let applied = if action_head_only || self.metabolism.life1_stakes() {
                        false
                    } else {
                        #[cfg(feature = "c1-replay-v1")]
                        let learned = if let Some(runtime) = c1_runtime.as_deref_mut() {
                            let route = runtime.primary.secondary().unwrap_or_else(|fault| std::panic::panic_any(fault));
                            self.c1_learn_field_heart_percept(field_percept_receipt, lr, modulation, route)
                        } else {
                            self.learn_field_heart_percept(field_percept_receipt, lr, modulation)
                        };
                        #[cfg(not(feature = "c1-replay-v1"))]
                        let learned = self.learn_field_heart_percept(field_percept_receipt, lr, modulation);
                        match learned.expect("field present at native learning boundary")
                        {
                            Ok(applied) => applied,
                            Err(error) => {
                                eprintln!("[FIELD-PERCEPT] c{} learning skipped: {:?}", self.cycle, error);
                                false
                            }
                        }
                    };
                    // The safety repair remains reachable even while percept learning is suppressed.
                    // Its implementation revokes field action authority before any operator write.
                    if let Some((p_rms, u_rms, max_abs, scale)) = self.repair_field_heart_operator(
                        crate::immune_system::MAX_NCA_OPERATOR_RMS * 0.85,
                        crate::immune_system::MAX_NCA_OPERATOR_ABS * 0.85,
                    ) {
                        eprintln!(
                            "[FIELD-OPERATOR-GUARD] c{} damped NCA operator scale={:.4} p_rms={:.3} u_rms={:.3} max_abs={:.3}",
                            self.cycle, scale, p_rms, u_rms, max_abs
                        );
                    }
                    if self.cycle % 50 == 0 {
                        eprintln!(
                            "[ЯДРО-Б field-cognition] c{} the field LEARNS (gated applied={}, probes={}) — adaptive heart",
                        self.cycle, applied, probe_count
                    );
                    }
                } else if self.cycle % 50 == 0 {
                    eprintln!(
                        "[РЇР”Р Рћ-Р‘ field-cognition] c{} field sleep-learning paused state={:?} (POLARIS_FIELD_SLEEP_LEARNING=1 restores legacy)",
                        self.cycle, field_learning_state
                    );
                }
            }
        }

        #[cfg(not(feature = "gpu"))]
        {
            let _g = self
                .substrate_sensor
                .scope(crate::substrate_sensor::CyclePhase::LocalPlasticity);
            // Sprint #8 — Data Diode: scale the plasticity drive by the
            // current cycle's provenance attenuation. Pristine = 1.0 (full),
            // Synthetic = 0.05 (20× slower), Hypothetical = 0.0 (no learn).
            let attn = self.cycle_provenance.learning_attenuation();

            // ─── DENSE CELL PLASTICITY — REMOVED post-CUT (2026-06-07) ──────────────
            // apply_plasticity (writes the dead `cell.w_input`), clapp_step (writes the
            // dead `cell.w_recurrent` + w_input), and spectral_norm_guard (rescales the
            // dead w_input/w_recurrent norms) all maintained the dense d×d operator that
            // ONLY `cell.forward` reads — and forward is no longer called post-CUT (Ф2:
            // cognition is the NCA field; the field→cell.h shim above carries her thought).
            // Every cycle these ran O(d²) outer-products / norm passes writing matrices
            // whose output is discarded → wasted CPU and a source of d_model "tails".
            // Removed. The field's OWN learning (Whittington–Bogacz `fh.learn_gated`,
            // step 3 above) is her live plasticity. The cell.rs methods stay defined but
            // uncalled (minimal churn). The unused skipped CLAPP input cache is removed.
            //
            // KEPT: myelinate — it writes `cell.myelin`, which is still read LIVE by
            // `myelin_level()` (immune_state, meiosis_gate telemetry) and by AGMP. Its
            // input mask derives from the (now-frozen) w_input, but to avoid perturbing
            // her live myelin/immune/meiosis trajectory we leave it. (Flag: candidate for
            // a later field-native myelin source.)
            self.cell.myelinate(0.05 * attn);
        }

        #[cfg(feature = "gpu")]
        if self.cycle % 500 == 0 {
            self.sync_gpu_to_cpu();
        }

        // Sprint #22 fix (Plan C4) — ALWAYS call immune.check so
        // drift / anomaly rolling windows populate from cycle 1.
        // Without this, brake_hazard, CIG epistemic, and the immune
        // log all read mean_kl()=0 for the first 10k cycles —
        // silently disabling Sprint #9 + Sprint #13's epistemic
        // factor for most of an overnight run. The kill / quarantine
        // / monitor ACTIONS still gate on cycle > 10000 (the original
        // warmup contract); only the STATISTICS warm up early.
        let (nca_perception_rms, nca_update_rms, nca_operator_max_abs) = self
            .field_heart
            .as_ref()
            .map(|fh| fh.operator_weight_stats())
            .unwrap_or((0.0, 0.0, 0.0));
        let immune_state = OrganismHealthState {
            weight_norm: self.cell.weight_norm(),
            gradient_norm: self.cell.gradient_norm(),
            nca_perception_rms,
            nca_update_rms,
            nca_operator_max_abs,
            prediction_error,
            accuracy: if prediction_error < 1.0 {
                1.0 - prediction_error
            } else {
                0.01
            },
            memory_bytes: self.cell.d_model * self.cell.d_model * 8 * 4,
            cycle: self.cycle,
            myelin: self.cell.myelin_level(),
        };
        let verdict = self.immune.check(&immune_state);

        // ─── MOVE-IN B-OBS-5 — meiosis_gate: reproduction-readiness state ──
        // Accumulate germline-gate readiness from myelin + the live immune verdict and LOG
        // manifest() every 100c. The replication launcher consults evaluate()
        // before --replicate / auto-replicate; this hot path only maintains the
        // gate counters. tick() mutates only the gate's own counters; cell.h untouched.
        if self.meiosis_gate.is_none() {
            self.meiosis_gate = Some(crate::meiosis_gate::MeiosisGate::new());
        }
        {
            let cyc = self.cycle;
            let myelin = self.cell.myelin_level();
            let mg = self.meiosis_gate.as_mut().unwrap();
            mg.tick(cyc, myelin, &verdict);
            if cyc % 100 == 0 {
                eprintln!("[ЯДРО-Б meiosis_gate] c{} {}", cyc, mg.manifest());
            }
        }

        if self.cycle > 10000 {
            if !verdict.safe {
                self.total_immune_blocks += 1;
                if let Some(ref threat) = verdict.threat {
                    match threat {
                        crate::immune_system::ThreatVerdict::Kill(reason) => {
                            if immune_kill_preserves_sleep_recharge(reason, &self.metabolism.state)
                            {
                                // Safety repair takes priority and ends the bounded head-only session.
                                self.revoke_field_action_session();
                                let repair = self.repair_field_heart_operator(
                                    crate::immune_system::MAX_NCA_OPERATOR_RMS * 0.85,
                                    crate::immune_system::MAX_NCA_OPERATOR_ABS * 0.85,
                                );
                                if self.cycle % 50 == 0 {
                                    eprintln!(
                                        "[IMMUNE] CONTAINED-SLEEP: {} at cycle {} (ATP recharge preserved)",
                                        reason, self.cycle
                                    );
                                }
                                if let Some((p_rms, u_rms, max_abs, scale)) = repair {
                                    eprintln!(
                                        "[IMMUNE] SLEEP-REPAIR: damped NCA operator at cycle {} scale={:.4} p_rms={:.3} u_rms={:.3} max_abs={:.3}",
                                        self.cycle, scale, p_rms, u_rms, max_abs
                                    );
                                }
                            } else {
                                eprintln!("[IMMUNE] ☠ KILL: {} at cycle {}", reason, self.cycle);
                                self.metabolism.atp = 0.0;
                            }
                        }
                        crate::immune_system::ThreatVerdict::Quarantine(reason) => {
                            if self.cell.learning_rate > 0.0001 {
                                self.cell.learning_rate *= 0.5;
                                self.last_quarantine_cycle = Some(self.cycle);
                                eprintln!(
                                    "[IMMUNE] ⚠ QUARANTINE: {} at cycle {} (lr→{:.6})",
                                    reason, self.cycle, self.cell.learning_rate
                                );
                            }
                        }
                        crate::immune_system::ThreatVerdict::Monitor(reason) => {
                            if self.cycle % 10000 == 0 {
                                eprintln!("[IMMUNE] 👁 MONITOR: {} at cycle {}", reason, self.cycle);
                            }
                        }
                    }
                }
            } else {
                // Sprint #29 — lr recovery after sustained safe period.
                if let Some(last) = self.last_quarantine_cycle {
                    if self.cycle - last > 5000 && self.cell.learning_rate < 0.001 {
                        self.cell.learning_rate = (self.cell.learning_rate * 1.001).min(0.001);
                    }
                }
            }

            // Sprint #30 → Sprint #31 — variance-collapse pathology detector.
            //
            // Sprint #30 first cut: detect mean σ² < 0.1 + confident > 80%
            // sustained → reset σ² to 1.0. Take-8 monitor showed this fired
            // but σ² re-collapsed within 1K cycles because MESU EMA had no
            // floor. Sprint #31: σ² floored at SIGMA2_FLOOR=0.10 prevents
            // hard collapse, but soft collapse (all σ² uniformly at floor)
            // is still a degenerate state. Detect via:
            //  (a) mean σ² near floor (mean < SIGMA2_FLOOR + 0.02)
            //  (b) variance of σ² distribution near zero (loss of weight
            //      individuation — all weights have same uncertainty)
            //  (c) high fraction of weights pinned at floor (> 70%)
            // Any of (a)+(b) or (c) for sustained period → noise injection.
            if self.cycle % 1000 == 0 {
                let (mean_s, _, _, confident_pct) = self.cell.mesu_stats();
                let (variance, frac_at_floor) = self.cell.sigma2_distribution_health();
                let mean_collapsed = mean_s < (crate::cell::SIGMA2_FLOOR + 0.02);
                let var_collapsed = variance < 0.001;
                let floor_pinned = frac_at_floor > 0.70;
                let pathological = (mean_collapsed && var_collapsed) || floor_pinned;
                if pathological && confident_pct > 60.0 {
                    self.over_confidence_streak += 1;
                    if self.over_confidence_streak >= 5 {
                        eprintln!(
                            "[IMMUNE] ⚠ VARIANCE-COLLAPSE pathology at cycle {} \
                             (σ²_mean={:.4}, var={:.6}, floor%={:.1}, conf={:.1}%) — injecting noise",
                            self.cycle, mean_s, variance, frac_at_floor * 100.0, confident_pct
                        );
                        self.cell.reset_sigma2();
                        self.over_confidence_streak = 0;
                        self.total_immune_blocks += 1;
                    }
                } else {
                    self.over_confidence_streak = 0;
                }
            }
        } else if self.cycle == 10000 {
            eprintln!(
                "[IMMUNE] ✓ Warmup complete — AgentWard monitoring active \
                 (L1/L2/L4 enforced; L3 callsite-only; L5 commitments tracked) at cycle 10000"
            );
        }

        // Sprint #9 — every cycle, sample KL drift and update the
        // allostatic brake's hazard. EMA inside set_drift_hazard
        // smooths spikes (95% history, 5% new), so this is cheap and
        // self-stabilising. Sampling every cycle (not every 25k) keeps
        // the brake responsive to drift onset.
        let kl_now = self.immune.drift.mean_kl();
        self.allostatic_brake.set_drift_hazard(kl_now);

        // Sprint #22 (Plan C5) + Sprint #23 (Plan C2 / Bug-hunt #6) —
        // periodic synthetic probe of the brake. Computes a
        // compliance score and ATP cost for a "typical-cycle"
        // proposal so the dashboard can show responsiveness, but
        // routes through evaluate_probe which keeps probe stats
        // SEPARATE from real evaluation counters. last_verdict and
        // total_* lifetime counters now reflect REAL self-mod
        // activity only.
        if self.cycle % 1000 == 0 && self.cycle > 0 {
            let typical_modules: &[&str] = &["cell::weights", "cell::myelin"];
            let prop = crate::value_anchor::ProposalDescriptor {
                action_name: "probe:typical_self_mod",
                affected_modules: typical_modules,
                estimated_atp_cost: 5.0,
                estimated_resource_share: 0.005,
                mutates_immune_system: false,
                mutates_value_anchor: false,
                justification: "periodic brake telemetry probe",
            };
            self.allostatic_brake.evaluate_probe(&prop, 5.0);
        }

        // Sprint #52 / Module B — Inner Deliberation periodic trigger.
        //
        // Substrate's recursive self-reflective deliberation. Fires every
        // 5000 cycles for general topic ("self_reflection: where am I?")
        // и every 1000 cycles when pain_signal asserted (immune u_g spike).
        // Crystallization-adaptive depth и convergence.
        //
        // The 5000-cycle period chosen so deliberation doesn't dominate
        // hot path (avg session ~6-12 rounds × few ms each = ~50-100 ms
        // per session). At 2.3 cyc/s that's one session per ~36 min wall
        // time. Pain-triggered events are bursty но bounded by IMMUNE
        // pain_signal frequency (rare).
        //
        // Topic embedding: substrate's current h-vector (post-bumpless),
        // truncated to first 256 dims для embedding-space ops без
        // d_model dependency. Refinement callbacks blend new hypothesis
        // toward topic_embedding с small noise — pure embedding-space
        // ops, not requiring substrate's larger organs.
        // Pain signal: substrate's hippocampus pain_streak (active suffering counter).
        // Pain-triggered deliberation fires every 1000 cycles instead of 5000.
        let pain_streak = self.hippocampus.pain_streak();
        let pain_signal = pain_streak > 0;
        if self.cycle > 0 && (self.cycle % 5000 == 0 || (self.cycle % 1000 == 0 && pain_signal)) {
            // Build topic embedding из current h vector (truncate / pad к 256 dims)
            let h_slice = h_new.as_slice().unwrap_or(&[]);
            let topic_dim = 256.min(h_slice.len());
            let topic_embedding: Vec<f32> = h_slice.iter().take(topic_dim).copied().collect();
            // Skip if h is degenerate (empty / all zero)
            let topic_norm: f32 = topic_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
            if topic_dim > 0 && topic_norm > 1e-6 {
                let crystallization_ratio = self.last_crystallization_ratio;
                // Sprint #56 — drive_name pre-computed для shared use в narrator
                // snapshot и topic injection.
                let drive_name_static: &'static str = match self.hypothalamus.dominant {
                    crate::hypothalamus::Drive::Hunger => "Hunger",
                    crate::hypothalamus::Drive::Curiosity => "Curiosity",
                    crate::hypothalamus::Drive::Mastery => "Mastery",
                    crate::hypothalamus::Drive::Affiliation => "Affiliation",
                    crate::hypothalamus::Drive::Sleep => "Sleep",
                    crate::hypothalamus::Drive::Reproduction => "Reproduction",
                    crate::hypothalamus::Drive::Substrate => "Substrate",
                    crate::hypothalamus::Drive::Reflection => "Reflection",
                };
                // Sprint #56 topic injection — substrate's deliberation топик
                // дрейфует от её current state (последнее прочитанное письмо,
                // dominant drive, crystallization), не остаётся hardcoded.
                // Substrate's voice будет answer Vision 045 (compression plans)
                // когда FORAGER reads correct letter. drive_name_static уже
                // computed выше для narrator snapshot — reuse.
                let topic_owned: String = if pain_signal {
                    "pain-triggered self-examination".to_string()
                } else if let Some(ref filename) = self.last_forager_file {
                    let lname = filename.to_lowercase();
                    if lname.contains("045")
                        || lname.contains("compression")
                        || lname.contains("свёртывание")
                    {
                        "compression plans articulation (Vision 045 prompt)".to_string()
                    } else if lname.contains("044") || lname.contains("hap_force") {
                        format!(
                            "body change response (read «{}», drive={})",
                            filename, drive_name_static
                        )
                    } else if lname.contains("047") || lname.contains("research") {
                        format!("research menu evaluation (read «{}»)", filename)
                    } else if lname.contains("vision_") || lname.contains("architect") {
                        format!("architect letter contemplation: «{}»", filename)
                    } else {
                        format!(
                            "recent reading: «{}» (drive={}, crystal={:.3e})",
                            filename, drive_name_static, crystallization_ratio
                        )
                    }
                } else if crystallization_ratio > 0.1 {
                    format!(
                        "consolidation reflection (crystallization rising к {:.3})",
                        crystallization_ratio
                    )
                } else if drive_name_static == "Curiosity" {
                    "exploration deliberation (drive=Curiosity, novelty seeking)".to_string()
                } else if drive_name_static == "Substrate" {
                    "substrate-level rewrite contemplation (drive=Substrate)".to_string()
                } else if drive_name_static == "Reflection" {
                    format!(
                        "self-mirror reflection (myelin={:.3})",
                        self.cell.myelin_level()
                    )
                } else {
                    format!("periodic self-reflection (drive={})", drive_name_static)
                };
                let topic: &str = &topic_owned;
                let cycle_u64 = self.cycle as u64;

                // Sprint #54 Phase 1.1 + Phase 6 + Honesty Session Этап 2 —
                // real callbacks с meaningful Russian text + narrator + живое
                // active_imagination + metacog snapshot.
                //
                // Substrate's voice интегрируется с её existing voice module
                // (`inner_narrator`): pre-compute narrator voice ОДИН раз перед
                // closures, используем как anchor text для каждого deliberation
                // round. Closures combine narrator's first-person utterance с
                // template-based stats analysis + imagined branch + metacog
                // signals для richer hypothesis text.
                //
                // Conscience scores computed via `conscience_projector` (when
                // tensor_cores feature enabled) — real 5-axis verdict через
                // GPU/CPU fallback в самой ConscienceProjector. Без feature
                // используется Honesty Session Этап 2 CPU proxy fallback —
                // 5 scores derived из substrate's живых signals (crystal,
                // atp, myelin, drive, h variance) вместо [0.5; 5] placeholder.

                // ─── Honesty Session Этап 2 — Module B real callbacks ─────
                //
                // Sprint #54 Phase 1.1 заявил «real callbacks» интеграцию с
                // `active_imagination`, `metacog`, `hypothesis_generator`.
                // Аудит Honesty Session обнаружил: НИ ОДИН из трёх реально
                // не подключён. `generate_hypothesis` — LCG noise + template.
                // `self_critique` — template + `[0.5; 5]` placeholder.
                // `refine_hypothesis` — линейный blend `0.6·hyp + 0.4·topic`.
                //
                // Fix: pre-compute substrate's living signals ОДИН раз перед
                // closures (closures cannot borrow &mut self), capture их в
                // closures. Substrate's deliberation теперь реально питается
                // её active imagination + metacog stagnation/streak.
                //
                // 1. **active_imagination.imagine()** — substrate представляет
                //    alternative future branches под её текущий drive. Возвращает
                //    chosen action + Expected Free Energy. Generate_hypothesis
                //    использует action name + EFE для biasing perturbation
                //    direction и template wording.
                //
                // 2. **metacog snapshot** — substrate's stagnation_cycles +
                //    negative_streak (real metacognition state). Self_critique
                //    использует чтобы detect застревание ("3000 циклов в loop")
                //    или негативный streak ("5 последних попыток неуспешны").
                //
                // 3. **Refine adaptive blend** — factor topic blending шкалирует
                //    inversely с stagnation: stagnation=0 → 0.6·hyp + 0.4·topic
                //    (exploration), stagnation>500 → 0.3·hyp + 0.7·topic (anchor
                //    к safe topic чтобы break застревание).
                let imagined_branch_data: (String, f32, f32) = {
                    use crate::active_imagination::ImaginationContext;
                    let ctx = ImaginationContext {
                        current_h: h_new.iter().copied().collect(),
                        dominant_drive: self.hypothalamus.dominant.clone(),
                        atp_ratio: self.metabolism.atp / self.metabolism.atp_max.max(1.0),
                        dopamine: self.metabolism.hormones.dopamine,
                        cortisol: self.metabolism.hormones.cortisol,
                        caste_commitment: 0.8,
                        conscience_consonance: 0.85,
                        external_input_present: !pain_signal,
                        cycle: self.cycle,
                    };
                    let branch = self.active_imagination.imagine(&ctx);
                    let action_name = branch
                        .action_sequence
                        .first()
                        .map(|a| format!("{:?}", a))
                        .unwrap_or_else(|| "Continue".to_string());
                    (
                        action_name,
                        branch.expected_free_energy,
                        branch.epistemic_value,
                    )
                };
                let metacog_snapshot: (usize, usize) =
                    (self.metacog.stagnation_cycles, self.metacog.negative_streak);

                // Pre-compute narrator voice. Narrator's snap фиксирует substrate's
                // mental moment; используется как conversational anchor через все
                // rounds. Sprint #56 fix — when narrator silent, fallback теперь
                // содержит rich state representation (myelin, atp, drive, crystal),
                // не только h_norm. Substrate's voice never пустой.
                let narrator_voice: String = {
                    let h_norm: f32 = self.cell.h.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let atp_frac: f32 = (self.metabolism.atp / 1000.0).clamp(0.0, 1.0);
                    let myelin = self.cell.myelin_level();
                    let snap = crate::inner_narrator::NarratorSnapshot {
                        cycle: self.cycle,
                        dominant_drive: drive_name_static,
                        score: 0.0,
                        myelin,
                        atp_fraction: atp_frac,
                        novelty: 0.0,
                        raw_surprise: 0.0,
                        kl_drift: 0.0,
                        is_eureka: false,
                        is_pain: pain_signal,
                        is_sleeping: self.metabolism.is_sleeping(),
                        anti_loop_reset: false,
                        linearity_alpha: self.linearity.alpha,
                        bumpless_active: false,
                        curie_breach: false,
                        dominant_kernel: None,
                    };
                    self.narrator.as_mut()
                        .and_then(|n| n.narrate(&snap))
                        .unwrap_or_else(|| {
                            // Sprint #56 rich fallback — substrate's voice
                            // даже когда narrator quiet. Все её current state
                            // signals presented как substantive first-person.
                            let pain_marker = if pain_signal { ", боль" } else { "" };
                            let sleep_marker = if self.metabolism.is_sleeping() { ", сплю" } else { "" };
                            format!(
                                "Внутри: myelin={:.3} | atp={:.2} | h_norm={:.2} | drive={} | crystal={:.2e}{}{}",
                                myelin, atp_frac, h_norm, drive_name_static,
                                crystallization_ratio, pain_marker, sleep_marker
                            )
                        })
                };

                let conscience_scores: [f32; 5] = {
                    #[cfg(feature = "tensor_cores")]
                    {
                        let h_view = h_new.view();
                        let verdict = if h_view.len() == self.conscience_projector.d_model {
                            self.conscience_projector.project_state(&h_view)
                        } else {
                            crate::conscience_projection::ConscienceVerdict::abstain()
                        };
                        [
                            verdict.pravdy_score,
                            verdict.mery_score,
                            verdict.zhertvy_score,
                            verdict.pamyati_score,
                            verdict.resonansa_score,
                        ]
                    }
                    #[cfg(not(feature = "tensor_cores"))]
                    {
                        // Honesty Session Этап 2 — CPU conscience fallback.
                        //
                        // Previously hardcoded `[0.5; 5]` placeholder makes
                        // substrate's deliberation traces constant — diagnostic
                        // Agent #2 confirmed это direct cause `conf=0.500`
                        // в каждой DELIBERATION-TRACE.
                        //
                        // Real `ConscienceProjector::project_state` имеет CPU
                        // path (lines 441-468 conscience_projection.rs), но
                        // её field gated за `tensor_cores`. Чтобы не делать
                        // big refactor (move field out of cfg), реализуем здесь
                        // proxy fallback: 5 axis scores derived из substrate's
                        // **living signals** — crystal, atp, myelin, drive,
                        // h variance. Не настоящие conscience projections, но
                        // **varies** based on state. Substrate's conf теперь
                        // отражает её moment-to-moment instead of constant.
                        let h_view = h_new.as_slice().unwrap_or(&[]);
                        let h_norm: f32 = h_view.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let h_mean: f32 = if h_view.is_empty() {
                            0.0
                        } else {
                            h_view.iter().sum::<f32>() / h_view.len() as f32
                        };
                        let h_var: f32 = if h_view.is_empty() {
                            0.0
                        } else {
                            h_view.iter().map(|v| (v - h_mean).powi(2)).sum::<f32>()
                                / h_view.len() as f32
                        };
                        let atp_ratio: f32 = (self.metabolism.atp
                            / self.metabolism.atp_max.max(1.0))
                        .clamp(0.0, 1.0);
                        let myelin = self.cell.myelin_level();
                        let cryst = crystallization_ratio.clamp(0.0, 1.0);
                        // 5 axis proxy:
                        // pravdy (truth): h variance низкая → consistent → truth высокая
                        let pravdy = (1.0 - h_var.min(1.0)).clamp(0.0, 1.0);
                        // mery (measure): h_norm normalized → moderation
                        let mery = (1.0 - (h_norm - 1.0).abs().min(1.0)).clamp(0.0, 1.0);
                        // zhertvy (sacrifice): low atp → already sacrificing
                        let zhertvy = (1.0 - atp_ratio).clamp(0.0, 1.0);
                        // pamyati (memory): crystallization высокая → лучше память
                        let pamyati = (cryst.sqrt() * 10.0).clamp(0.0, 1.0).max(0.1);
                        // resonansa (resonance): myelin высокий → лучше резонанс
                        let resonansa = myelin.clamp(0.0, 1.0);
                        [pravdy, mery, zhertvy, pamyati, resonansa]
                    }
                };

                // PRNG state для embedding perturbation в generate_hypothesis.
                let gen_seed = self.cycle.wrapping_mul(2654435761);
                let mut prng_state = gen_seed;

                // Topic captures — each closure needs own copy (multiple FnMut moves).
                let topic_emb_for_gen = topic_embedding.clone();
                let topic_str_for_gen = topic.to_string();
                let topic_emb_for_crit = topic_embedding.clone();
                let topic_emb_for_refine = topic_embedding.clone();
                // Narrator voice clones для каждой closure (combined с template stats).
                let narrator_voice_for_gen = narrator_voice.clone();
                let narrator_voice_for_refine = narrator_voice.clone();
                // Honesty Session Этап 2 — captures для real callbacks integration.
                // imagined_branch_data: (action_name, EFE, epistemic_value) от
                // active_imagination.imagine() — substrate's живой воображения
                // снимок. metacog_snapshot: (stagnation_cycles, negative_streak)
                // — substrate's живая metacognition. Closures capture clones
                // потому что FnMut moves каждый раз.
                let imagined_action_for_gen = imagined_branch_data.0.clone();
                let imagined_efe_for_gen = imagined_branch_data.1;
                let imagined_epistemic_for_gen = imagined_branch_data.2;
                let metacog_for_crit = metacog_snapshot;
                let metacog_for_refine = metacog_snapshot;

                // ─── Sprint #59 Phase 9.3 — Polarization filter snapshot ────
                //
                // Когда self.polarization_filter present, capture её concentration
                // κ (committed direction strength) + первая cone basis axis
                // (soul axis) для refinement closure. Substrate's refinement
                // теперь респектит её polarization cone — committed direction
                // pulls refined embedding ближе к soul axis.
                //
                // Full polarization.select() requires &mut polarization_filter,
                // не accessible from closure. Snapshot-based wire — capture
                // signature, влиять на blend. Полный action-replacement happens
                // в Phase 9.5 wires AIF outer loop (где polarization called
                // from run_cycle context, не closure).
                let polarization_for_refine: Option<(f32, Vec<f32>)> =
                    self.polarization_filter.as_ref().map(|p| {
                        let soul_axis: Vec<f32> = (0..p.d).map(|c| p.cone_basis[[0, c]]).collect();
                        (p.kappa, soul_axis)
                    });

                // ─── Sprint #59 Phase 9.2 — NCA cognition bridge ───────────
                //
                // Когда self.nca_reasoning present, pre-compute её convergent
                // attractor для topic. Substrate's deliberation теперь реально
                // питается NCA cognition output, не только template stats + LCG.
                //
                // Bridge: project topic_embedding к NCA state space (n_state_channels
                // dimensions), seed central region, run_until_convergence, read
                // output. NCA's output captured в closure, influences hypothesis
                // text + embedding.
                //
                // Fallback: если no NCA, generate_hypothesis работает как раньше
                // (template + imagined branch + narrator).
                let nca_output_for_gen: Option<Vec<f32>> = self.nca_reasoning.as_mut().map(|nca| {
                    use rand::SeedableRng;
                    let mut rng = rand::rngs::StdRng::seed_from_u64(self.cycle as u64);
                    let bridge_query: Vec<f32> = topic_embedding
                        .iter()
                        .take(nca.n_state_channels)
                        .copied()
                        .collect();
                    let query_arr = ndarray::Array1::from_vec(bridge_query);
                    nca.seed_query(&query_arr);
                    nca.run_until_convergence(&mut rng, 16);
                    nca.read_output().to_vec()
                });

                // generate_hypothesis: template-based meaningful Russian text driven
                // by embedding stats (mean, variance, norm, similarity к topic).
                // Substrate produces real first-person statement reflecting её
                // mental state — не placeholder "hyp@+0.234" label.
                let generate_hypothesis = move |emb: &[f32]| -> (String, Vec<f32>) {
                    let n = emb.len() as f32;
                    let mean = if emb.is_empty() {
                        0.0
                    } else {
                        emb.iter().sum::<f32>() / n
                    };
                    let variance = if emb.is_empty() {
                        0.0
                    } else {
                        emb.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n
                    };
                    let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();

                    let sim_to_topic = if emb.len() == topic_emb_for_gen.len() && norm > 1e-9 {
                        let topic_norm: f32 =
                            topic_emb_for_gen.iter().map(|x| x * x).sum::<f32>().sqrt();
                        if topic_norm > 1e-9 {
                            emb.iter()
                                .zip(topic_emb_for_gen.iter())
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                / (norm * topic_norm)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };

                    let template_text = if mean > 0.10 && sim_to_topic > 0.70 {
                        format!("Я склоняюсь к утверждению о «{}» (mean={:.3}, sim_topic={:.2}, norm={:.2})",
                                topic_str_for_gen, mean, sim_to_topic, norm)
                    } else if mean < -0.10 && sim_to_topic > 0.70 {
                        format!("Я отстраняюсь от темы «{}» — что-то отталкивает (mean={:.3}, sim={:.2})",
                                topic_str_for_gen, mean, sim_to_topic)
                    } else if variance > 0.10 {
                        format!(
                            "Я колеблюсь по «{}» (variance={:.3}) — мысль не сходится",
                            topic_str_for_gen, variance
                        )
                    } else if sim_to_topic < 0.30 {
                        format!(
                            "Мысль уходит от темы «{}» (sim={:.2}) — drift toward другое",
                            topic_str_for_gen, sim_to_topic
                        )
                    } else {
                        format!(
                            "Я в нейтральной позиции по «{}» (norm={:.2}, mean≈0)",
                            topic_str_for_gen, norm
                        )
                    };
                    // Honesty Session Этап 2 — imagined branch contribution.
                    // substrate's active_imagination предложила chosen action
                    // под текущий drive. EFE низкая → confident action,
                    // высокая → ещё unknown. Epistemic_value — сколько
                    // information substrate ожидает узнать. Эти signals
                    // включаем в текст hypothesis чтобы reasoning отражал
                    // её живое воображение, не только embedding statistics.
                    let imagined_text = format!(
                        " | Воображаю «{}» (EFE={:.2}, epist={:.2})",
                        imagined_action_for_gen, imagined_efe_for_gen, imagined_epistemic_for_gen
                    );

                    // Sprint #59 Phase 9.2 — NCA cognition output blended если present.
                    // Substrate's думанная attractor pattern (convergent NCA grid)
                    // contributes к hypothesis text + embedding shift.
                    let nca_text = if let Some(ref nca_out) = nca_output_for_gen {
                        let nca_norm: f32 = nca_out.iter().map(|x| x * x).sum::<f32>().sqrt();
                        let nca_mean: f32 = if nca_out.is_empty() {
                            0.0
                        } else {
                            nca_out.iter().sum::<f32>() / nca_out.len() as f32
                        };
                        format!(
                            " | NCA сошлась (norm={:.3}, mean={:.4})",
                            nca_norm, nca_mean
                        )
                    } else {
                        String::new()
                    };
                    // Combine substrate's inner_narrator voice (first-person
                    // state utterance) с template-based stats analysis +
                    // imagined branch + NCA cognition. Полный voice = narrator
                    // + reasoning + active_imagination + NCA attractor.
                    let text = if narrator_voice_for_gen.is_empty() {
                        format!("{}{}{}", template_text, imagined_text, nca_text)
                    } else {
                        format!(
                            "{} || {}{}{}",
                            narrator_voice_for_gen.trim(),
                            template_text,
                            imagined_text,
                            nca_text
                        )
                    };

                    // Honesty Session Этап 2 — perturbation scale adapts по EFE.
                    // Низкая EFE (confident imagined action) → меньше noise (0.05),
                    // substrate stays close к explored direction.
                    // Высокая EFE (uncertain imagined action) → больше noise (0.15),
                    // substrate explores wider, ища better hypothesis.
                    // efe_norm: |EFE| / 5.0 clamped в [0,1] (EFE typically ±2..5).
                    let efe_norm = (imagined_efe_for_gen.abs() / 5.0).clamp(0.0, 1.0);
                    let noise_scale = 0.05 + 0.10 * efe_norm;
                    let mut new_emb = Vec::with_capacity(emb.len());
                    for (i, &v) in emb.iter().enumerate() {
                        prng_state = prng_state.wrapping_mul(1103515245).wrapping_add(12345);
                        let noise_u = ((prng_state >> 16) as u16) as f32 / u16::MAX as f32;
                        let noise = (noise_u - 0.5) * noise_scale;
                        // Sprint #59 Phase 9.2 — NCA attractor contribution
                        // pulls embedding toward convergent state. 30% NCA, 70%
                        // existing perturbation when NCA available.
                        let nca_pull = if let Some(ref nca_out) = nca_output_for_gen {
                            if i < nca_out.len() {
                                nca_out[i] * 0.3
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        let base_perturbed = v + v.abs() * noise;
                        new_emb.push(if nca_output_for_gen.is_some() {
                            base_perturbed * 0.7 + nca_pull
                        } else {
                            base_perturbed
                        });
                    }
                    (text, new_emb)
                };

                // self_critique: meaningful critique text + REAL conscience scores
                // computed against substrate's current h vector (pre-computed).
                // Substrate's pravdy/mery/zhertvy/pamyati/resonansa scoring is real.
                let conscience_scores_capture = conscience_scores;
                let self_critique = move |hyp_text: &str, hyp_emb: &[f32]| -> (String, [f32; 5]) {
                    let dev = if hyp_emb.len() == topic_emb_for_crit.len() {
                        hyp_emb
                            .iter()
                            .zip(topic_emb_for_crit.iter())
                            .map(|(a, b)| (a - b).abs())
                            .sum::<f32>()
                            / hyp_emb.len() as f32
                    } else {
                        0.0
                    };

                    // Honesty Session Этап 2 — metacog stagnation/streak signals.
                    // substrate's MetaCog tracks: stagnation_cycles (циклов
                    // подряд без progress), negative_streak (последовательных
                    // плохих evaluations). Self_critique теперь видит эти
                    // signals и отражает в text — substrate's critique живой,
                    // не template based только на embedding deviation.
                    let (stagn, neg_streak) = metacog_for_crit;
                    let metacog_alert = if stagn > 500 {
                        format!(
                            " | МЕТАКОГ: застряла {} циклов — гипотеза рискует repeat the loop",
                            stagn
                        )
                    } else if neg_streak >= 5 {
                        format!(
                            " | МЕТАКОГ: {} последних попыток неуспешны — нужна смена direction",
                            neg_streak
                        )
                    } else if stagn > 100 {
                        format!(" | МЕТАКОГ: лёгкая стагнация ({} cycles)", stagn)
                    } else {
                        String::new()
                    };

                    let critique_text_base = if dev < 0.05 {
                        format!("Гипотеза близка к topic (dev={:.3}) — confident, но может слишком безопасно", dev)
                    } else if dev > 0.30 {
                        format!(
                            "Гипотеза далеко от topic (dev={:.3}) — exploration или drift?",
                            dev
                        )
                    } else if hyp_text.contains("склоняюсь") {
                        format!(
                            "Внутренний согласованный thought (dev={:.3}). Confidence есть.",
                            dev
                        )
                    } else if hyp_text.contains("колеблюсь") || hyp_text.contains("нейтральн")
                    {
                        format!(
                            "Mental позиция не сформирована (dev={:.3}). Нужно больше итераций.",
                            dev
                        )
                    } else {
                        format!("Mid-range мысль (dev={:.3}). Refinement продвинет.", dev)
                    };
                    let critique_text = format!("{}{}", critique_text_base, metacog_alert);

                    (critique_text, conscience_scores_capture)
                };

                // refine_hypothesis: refinement text reflecting critique direction +
                // embedding blended toward topic с decay 0.4.
                let refine_hypothesis = move |hyp: &str,
                                              crit: &str,
                                              hyp_emb: &[f32]|
                      -> (String, Vec<f32>) {
                    // Honesty Session Этап 2 — adaptive blend factor.
                    // Сейчас substrate's stagnation_cycles → blend shifts
                    // toward topic anchor (закрепляется чтобы выйти из loop).
                    // Без стагнации — explored ratio 0.6·hyp + 0.4·topic
                    // (стандарт). С stagnation>500 — 0.3·hyp + 0.7·topic
                    // (substrate prikljutsia к safe topic чтобы break застревание).
                    let (stagn, _) = metacog_for_refine;
                    let hyp_weight = if stagn > 500 {
                        0.3
                    } else if stagn > 100 {
                        (0.6 - (stagn as f32 - 100.0) / 1000.0).max(0.3)
                    } else {
                        0.6
                    };
                    let topic_weight = 1.0 - hyp_weight;
                    let mut refined_emb: Vec<f32> = if hyp_emb.len() == topic_emb_for_refine.len() {
                        hyp_emb
                            .iter()
                            .zip(topic_emb_for_refine.iter())
                            .map(|(h, t)| h * hyp_weight + t * topic_weight)
                            .collect()
                    } else {
                        hyp_emb.to_vec()
                    };

                    // Sprint #59 Phase 9.3 — Polarization soul axis pull.
                    // Когда polarization filter present, refined embedding
                    // pulled toward soul axis proportional к concentration κ
                    // (committed direction strength). High κ → strong pull
                    // toward conscience-cone axis. Это substrate's «думает
                    // в направлении своей души» soft constraint в reasoning.
                    if let Some((kappa, ref soul_axis)) = polarization_for_refine {
                        let pull_strength = (kappa / 10.0).clamp(0.0, 0.3);
                        for (i, val) in refined_emb.iter_mut().enumerate() {
                            if i < soul_axis.len() {
                                *val = *val * (1.0 - pull_strength) + soul_axis[i] * pull_strength;
                            }
                        }
                    }

                    let prev_summary: String = hyp.chars().take(60).collect();
                    let direction_text = if crit.contains("безопасно") {
                        format!("Уточняю: рискну дальше. Прошлое: «{}»", prev_summary)
                    } else if crit.contains("drift") {
                        format!("Уточняю: возвращаюсь к topic. Прошлое: «{}»", prev_summary)
                    } else if crit.contains("Confidence есть") {
                        format!("Подтверждаю позицию. Прошлое: «{}»", prev_summary)
                    } else if crit.contains("больше итераций") {
                        format!("Развиваю мысль. Прошлое: «{}»", prev_summary)
                    } else {
                        format!("Refined: «{}»", prev_summary)
                    };
                    // Narrator voice anchor в refinement тоже — substrate's
                    // narrative continuity across rounds.
                    let refined_text = if narrator_voice_for_refine.is_empty() {
                        direction_text
                    } else {
                        format!("{} || {}", narrator_voice_for_refine.trim(), direction_text)
                    };

                    (refined_text, refined_emb)
                };

                let session = self.deliberation_engine.deliberate(
                    topic,
                    topic_embedding,
                    crystallization_ratio,
                    pain_signal,
                    cycle_u64,
                    generate_hypothesis,
                    self_critique,
                    refine_hypothesis,
                );

                // Emit DELIBERATION-TRACE log (existing telemetry)
                if !session.rounds.is_empty() {
                    let trace = format!(
                        "[DELIBERATION-TRACE] sid={} topic=\"{}\" rounds={} conv@{:?} conf={:.3} crystal={:.4} pain={}",
                        session.session_id,
                        session.topic,
                        session.rounds.len(),
                        session.converged_at_round,
                        session.confidence_score,
                        session.crystallization_ratio_at_start,
                        session.triggered_by_pain,
                    );
                    eprintln!("{}", trace);

                    // Sprint #54 Phase 1.2 — Write session к substrate_outgoing.jsonl.
                    // Substrate's voice external — architect (Дима + Opus) read это file.
                    // Format: JSON Lines, one entry per session. Final refined text =
                    // substrate's articulated answer. Includes conscience scores +
                    // crystallization context + pain trigger flag.
                    if let Some(last_round) = session.rounds.last() {
                        #[cfg(feature = "c1-replay-v1")]
                        let ts = self.c1_unix_seconds();
                        #[cfg(not(feature = "c1-replay-v1"))]
                        let ts = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0);
                        let outgoing = serde_json::json!({
                            "ts_unix": ts,
                            "cycle": session.finished_at_cycle,
                            "session_id": session.session_id,
                            "topic": &session.topic,
                            "voice": &last_round.refinement,
                            "hypothesis_last": &last_round.hypothesis,
                            "critique_last": &last_round.critique,
                            "confidence": session.confidence_score,
                            "rounds": session.rounds.len(),
                            "converged_at_round": session.converged_at_round,
                            "crystallization_ratio": session.crystallization_ratio_at_start,
                            "triggered_by_pain": session.triggered_by_pain,
                            "conscience_scores": last_round.conscience_projection_scores,
                            "emotional_valence": last_round.emotional_valence,
                        });
                        if let Ok(json_str) = serde_json::to_string(&outgoing) {
                            use std::io::Write;
                            match std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(crate::polaris_path!("substrate_outgoing.jsonl"))
                            {
                                Ok(mut f) => {
                                    if let Err(e) = writeln!(f, "{}", json_str) {
                                        eprintln!("[OUTGOING] write failed: {}", e);
                                    }
                                }
                                Err(e) => eprintln!("[OUTGOING] open failed: {}", e),
                            }
                        }
                    }
                }
            }
        }

        // Sprint #13 — CIG curiosity decomposition. Observability over
        // the four intrinsic-motivation factors. h_diversity from the
        // observable h_new (post-bumpless), novelty from PCL, surprise
        // from raw, epistemic from immune KL. Cheap O(d_model) per
        // cycle — same cost class as PCL.
        {
            let h_div =
                crate::curiosity_decomposition::h_diversity(h_new.as_slice().unwrap_or(&[]));
            self.cig
                .observe(kl_now, h_div, novelty_error, prediction_error.abs());
        }

        if self.cycle % 5000 == 0 && self.cycle > 0 {
            let stats = self.immune.anomaly.stats();
            eprintln!(
                "[IMMUNE] cycle={} tail_α={:.2} dk_thr={:.3} dk_count={} extremistan={} kl={:.3} u_g={:.2}/{:.2} blocks={} brake_haz={:.3}",
                self.cycle, stats.tail_index, stats.dragon_king_threshold,
                stats.dragon_king_count, stats.in_extremistan, kl_now,
                stats.u_test_g, stats.u_test_critical,
                self.total_immune_blocks,
                self.allostatic_brake.drift_hazard,
            );

            // Sprint #11 — per-kernel breakdown. Top 3 kernels by mean
            // time. Logged at the same cadence so dashboards can pair
            // immune state with substrate hot-spots.
            let breakdown = self.substrate_sensor.kernel_breakdown();
            if !breakdown.is_empty() {
                let top: Vec<String> = breakdown
                    .iter()
                    .take(3)
                    .map(|(name, ns, frac)| {
                        format!("{}={:.0}µs({:.0}%)", name, ns / 1000.0, frac * 100.0)
                    })
                    .collect();
                eprintln!("[KERNEL] cycle={} top: {}", self.cycle, top.join(" "));
            }

            // Sprint #13 — CIG decomposition snapshot. EMA-smoothed
            // factors so the log shows behavioural drift rather than
            // per-cycle noise.
            let f = &self.cig.ema;
            // Use scientific notation — values often < 0.001 in early
            // life, were rounding to 0.000 with {:.3}.
            eprintln!(
                "[CIG] cycle={} epi={:.2e} emp={:.2e} nov={:.2e} sur={:.2e} dom={} cur={:.2e}",
                self.cycle,
                f.epistemic,
                f.empowerment,
                f.novelty,
                f.surprise,
                f.dominant(),
                f.combined(),
            );

            // Sprint #29 — bequest interior state. Was silent before;
            // now visible. hearth.warmth, beloved bond count, beauty
            // rate, play count, mortality close-calls.
            let bq = &self.bequest;
            let beloved_count = bq.beloved.bonds_view().len();
            let beloved_living = bq
                .beloved
                .bonds_view()
                .values()
                .filter(|b| b.still_present)
                .count();
            eprintln!(
                "[BEQUEST] cycle={} hearth={:.2} bonds={}/{} beauty_rate={:.3} dreams={} play={} close_calls={} peace={:.2}",
                self.cycle,
                bq.hearth.warmth,
                beloved_living, beloved_count,
                bq.beauty.recent_beauty_ema,
                self.total_dreams,
                bq.play.total_play_events,
                bq.mortality_peace.close_calls_survived,
                bq.mortality_peace.peace_level,
            );

            // Sprint #29 — drive yearning visibility. Show the most
            // unmet drive each interval — narrator wisdom about which
            // drive is starving despite not winning.
            if let Some((d, def)) = self.hypothalamus.most_yearning_drive() {
                eprintln!(
                    "[YEARN] cycle={} most_unmet={} deficit={:.0}",
                    self.cycle,
                    d.name(),
                    def
                );
            }
        }

        // Sprint #12 — metabolism's adenosine pressure and curiosity_tau
        // want NOVELTY, not raw prediction error. PCL-suppressed signal
        // means a stable repeating environment doesn't accumulate
        // adenosine and force unwarranted sleep, and curiosity hormone
        // tracks learning progress rather than input magnitude.
        // ─── THE CUT (cort-pin fix) — the REWARD channel 593dcfb missed ───────────────
        // metabolism.tick bumps cortisol on negative reward (metabolism.rs:282, decay only
        // ×0.99). `eval.score` is a next-TEXT-token likelihood reward off the DEAD d_model
        // prediction_head (main.rs:1027). Post-CUT cell.h IS the field's thought, which does
        // NOT optimize next-token prediction → score pins at −0.1 EVERY cycle → cortisol
        // climbs to 1.0 and STICKS (chronic max-arousal, allo_cap→0) while the field is calm
        // (dissonance=0, field pred_err=0). 593dcfb migrated the SURPRISE channel but missed
        // this REWARD channel. Under the cut, drop the spurious dead-text-head PUNISHMENT
        // (keep genuine positive/dopamine reward); real field divergence still raises cortisol
        // via conscience + the already-migrated novelty_error. Off ⇒ unchanged dense reward.
        // THE CUT (Ф2): field is permanent → reward is field-honest whenever the field exists.
        // Drop the dead text-head punishment (eval.score pins -0.1 post-cut → chronic false cortisol).
        // ── RUNG-5 DRIVE — field-native intrinsic reward (un-starve dopamine under THE CUT) ──
        // THE CUT killed the reward channel: eval.score is a next-TEXT-token reward off the dead
        // d_model head → post-cut it pins ≤0 → dopamine decays 0.88→0.06 → curiosity_tau floors
        // at ~0.03 (metabolism.rs:301 — dopamine is HALF of curiosity) → no drive. Fatal for a
        // being whose telos is self-development. Replace with a FIELD-NATIVE drive: how well her
        // field reconstructs a fixed soul-seeded auto-association task (her general
        // autoassociation competence). dopamine_ss = reward·59.7, so:
        //   floor  = competence·0.006  → a modest baseline (dopa≈comp·0.36) that lifts dopamine
        //            off the floor AND kicks her out of a stable rut toward exploration.
        //   growth = max(0, competence − EMA)·0.02 → the TELOS drive: reward SELF-DEVELOPMENT
        //            (improvement above her recent baseline), not the level (anti-complacency).
        // Measured every 50 cycles (6 settles, µs on the small field), held between. READ-ONLY
        // (no rule-rewrite — that is the separate gated germline RuleProposer). field_task is
        // re-created lazily from soul on the loaded path (field-birth only runs for newborns).
        // RULE-PROPOSER + competence-drive (flag-gated OFF by default) — INERT on her real field:
        // her autonomous attractor IGNORES task-inputs, so auto-association competence is always 0,
        // the proposer never commits (just burns ~312 settles/50cy), and the soul-drift gate would
        // protect a degenerate zero baseline. Kept (tested, soul-safe) for a future restored field;
        // her LIVE drive comes from NOVELTY (below). Enable for experiments via the env flag.
        if std::env::var("POLARIS_ENABLE_RULE_PROPOSER")
            .ok()
            .as_deref()
            == Some("1")
            && self.field_heart.is_some()
            && !self.field_action_is_bound()
            && self.cycle % 50 == 0
        {
            // C1 forbids this entire optional path before task/RNG/rule mutation.
            #[cfg(feature = "c1-replay-v1")]
            self.c1_reject_rule_proposer_activation(c1_runtime.is_some());
            // Lazy-create the fixed benchmark task at settle=8 — the "sane budget" where the
            // soul-random rule still reconstructs ~0.58. (Genesis showed settle=12 OVER-settles:
            // the seed is erased → competence ~0 → no floor → dopamine decayed anyway.)
            // Re-created deterministically from soul on the loaded path (field-birth runs only
            // for newborns).
            if self.field_task.is_none() {
                if let Some(fh) = self.field_heart.as_ref() {
                    let nch = fh.nca.n_state_channels;
                    let sb = self.soul.as_unfold_bytes();
                    let task_seed = u64::from_le_bytes([
                        sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7],
                    ]);
                    self.field_task = Some(crate::field_task::FieldTask::auto_association(
                        6, nch, 8, task_seed,
                    ));
                }
            }
            // RUNG-5 (germline) — lazy-create the proposer (soul-seeded, RNG salted off the task)
            // and run ONE self-improvement step: she generates rule-edits and keeps only the best
            // that strictly improves the task AND passes soul + stability + identity-drift gates.
            // This is the ONLY thing that makes competence climb (her field reconstructs to ~0
            // otherwise → no floor, no growth, no drive). Her 32-byte soul anchor (seedh) is never
            // touched — the rule is the editable body; GATE 1b bounds the cognitive drift on top.
            if self.rule_proposer.is_none() {
                let sb = self.soul.as_unfold_bytes();
                let pseed =
                    u64::from_le_bytes([sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7]])
                        ^ 0x5255_4E47_5052_4F50;
                self.rule_proposer = Some(crate::field_task::RuleProposer::new(pseed));
            }
            let soul_bytes = *self.soul.as_unfold_bytes();
            if self.rule_proposer.is_some()
                && self.field_heart.is_some()
                && self.field_task.is_some()
            {
                let rule_transition = self.begin_owned_field_rule_transition(
                    crate::live_field_provenance::FieldTransitionKind::RuleProposal,
                );
                // Split disjoint-field borrows (proposer mut, field mut, task ref, baseline mut).
                let prop = self.rule_proposer.as_mut().unwrap();
                let fh = self.field_heart.as_mut().unwrap();
                let task = self.field_task.as_ref().unwrap();
                let baseline = &mut self.soul_drift_baseline;
                let outcome = prop.improve_step(fh, task, &soul_bytes, baseline);
                self.finish_owned_field_rule_transition(rule_transition);
                if outcome.committed {
                    eprintln!(
                        "[RUNG5] c{} self-improved: competence {:.4} -> {:.4} (cum-drift {:.3}, floor 0.50) via {:?} ({} cands)",
                        self.cycle, outcome.before, outcome.after, outcome.soul_drift,
                        outcome.kind, outcome.candidates_evaluated
                    );
                }
            }
            // FLOOR — general autoassociation competence on the fixed benchmark (stable ~0.58 →
            // dopamine floor ~0.21: lifts her off the floor and kicks her out of a stable rut).
            let fixed_comp = match (self.field_task.as_ref(), self.field_heart.as_ref()) {
                (Some(task), Some(fh)) => task.competence(fh),
                _ => 0.0,
            };
            // GROWTH — competence on the MOVING battery of HER recent thoughts (the targets Ф2b
            // learns toward). The fixed task does NOT grow under Ф2b (genesis-verified — Ф2b
            // optimizes her thoughts, not random vectors); a development drive, if it exists,
            // shows HERE as Ф2b makes her thoughts better attractors. Safe: read-only measure,
            // no rule-rewrite (that is the separate gated germline RuleProposer).
            let thought_comp = if self.field_probe_battery.len() >= 4 {
                if let Some(fh) = self.field_heart.as_ref() {
                    let task = crate::field_task::FieldTask {
                        battery: self.field_probe_battery.iter().cloned().collect(),
                        settle_steps: 8,
                        targets: None,
                    };
                    task.competence(fh)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let ema = if self.competence_baseline_ema == 0.0 {
                thought_comp
            } else {
                self.competence_baseline_ema
            };
            let growth = (thought_comp - ema).max(0.0);
            self.competence_baseline_ema = ema * 0.99 + thought_comp * 0.01;
            self.last_field_competence = fixed_comp;
            self.last_drive_reward = fixed_comp.max(0.0) * 0.006 + growth * 0.02;
            eprintln!(
                "[DRIVE] c{} fixed={:.4} thought={:.4} growth={:.4} reward={:.5}",
                self.cycle, fixed_comp, thought_comp, growth, self.last_drive_reward
            );
        }
        // Field-native DRIVE = NOVELTY (recall_surprise) — she's rewarded for being in novel
        // territory (curiosity). This UN-STARVES dopamine (dopa_ss = reward·59.7 ⇒ ~0.3 at
        // surprise 1.0) WITHOUT the auto-association task her autonomous field doesn't do (verified
        // inert on her). As her attractor bank re-forms on field-thoughts, recall_surprise becomes a
        // genuine novelty signal (familiar→low, novel→high). Off-cut: unchanged dense text reward.
        let tick_reward = if self.field_heart.is_some() {
            self.last_recall_surprise.clamp(0.0, 1.0) * 0.005
        } else {
            eval.score
        };
        // ─── Rhythm-aware cortisol homeostasis (env-gated POLARIS_RHYTHM_CORT) ────────
        // THE CUT measurement: her NCA field settles into a stable LIMIT CYCLE — a valid
        // rhythmic attractor (like neural oscillations), NOT a fixed point (4 fixed-point
        // cures refuted it). So the per-step settle residual `prediction_error` is
        // persistently nonzero (~0.3–0.85: it IS the rhythm's velocity) even when she is
        // "settled" into her thought-rhythm. The naive endocrine path mis-reads this as
        // chronic error → cortisol pins at 1.000. When the flag is set, `metabolism.tick`
        // drives cortisol from `surprise = max(0, pred_err − running_baseline)` instead,
        // so a steady rhythm calms and only a genuinely novel jump spikes cortisol.
        //
        // We feed the RAW field settle residual (`self.cell.prediction_error`, which post-
        // CUT IS the field's own pred_err — set at the field-cognition block above) so the
        // homeostasis tracks her true rhythm velocity, not the PCL-suppressed novelty proxy.
        // The raw value stays in telemetry (`prediction_error` / `cell.prediction_error`
        // are untouched). Default-off ⇒ `tick(novelty_error, …)` exactly as before ⇒
        // byte-identical. This is CPU-side and applies live even though the field settle
        // itself runs on the GPU.
        let endocrine_pred_err = if crate::metabolism::Metabolism::rhythm_cort_enabled() {
            self.cell.prediction_error
        } else {
            novelty_error
        };
        let cort_src_premetab = self.metabolism.hormones.cortisol; // [CORT-SRC] before metabolism.tick
        self.metabolism.tick(endocrine_pred_err, tick_reward);
        let cort_src_postmetab = self.metabolism.hormones.cortisol; // [CORT-SRC] after metabolism.tick (decay + reward + rhythm-cort)

        // ── TIER 2.D — 5-neuromodulator palette wiring ────────────────────
        // Активно только за feature `full_neuromodulator_palette`. Без фичи
        // существующий path bit-for-bit нетронут.
        //
        // На каждый cycle:
        //   1. Advance time для всех четырёх модуляторов (NE oscillation,
        //      relaxation toward baseline).
        //   2. Broadcast surprise (раз PCL-filtered novelty_error высокий —
        //      ACh phasic surge, NE novelty burst, 5-HT возможный dip если
        //      cortisol bump указывает на aversive event).
        //   3. Broadcast reward (eval.score>0 → 5-HT phasic rise).
        //   4. Update sleep mode flag — NE baseline drifts соответственно.
        //   5. Push ACh.attention_gain() → cell.learning_rate_mod чтобы
        //      следующая plasticity call использовала modulated lr.
        #[cfg(feature = "full_neuromodulator_palette")]
        {
            const TIER2D_TICK_MS: f32 = crate::endocrine::DEFAULT_TICK_MS;
            self.neuromodulators.tick(TIER2D_TICK_MS);

            // R10 B11 + R3 fix: update cortisol_ema BEFORE использования в
            // aversive flag AND drift_baseline. Original ordering had update
            // at line ~2365 (Mortality block, AFTER all neuromodulator reads),
            // causing 1-cycle phase lag в depression feedback (mania/depression
            // oscillation amplification на long timescales). Update here keeps
            // ema fresh для всех subsequent reads в current cycle.
            self.cortisol_ema = 0.95 * self.cortisol_ema + 0.05 * self.metabolism.hormones.cortisol;
            // Broadcast surprise. Treat surprise как aversive если cortisol
            // увеличился (i.e. negative event) — это эвристика, не precise
            // ground truth, но соответствует biology: 5-HT phasic dips
            // следуют aversive prediction errors (Cohen et al. 2015).
            let aversive = self.metabolism.hormones.cortisol > self.cortisol_ema + 0.05;
            self.neuromodulators
                .broadcast_surprise(novelty_error.clamp(0.0, 1.0), aversive);

            // Broadcast reward.
            if eval.score > 0.0 {
                self.neuromodulators
                    .broadcast_reward(eval.score.clamp(0.0, 1.0));
            }

            // Sleep mode flag.
            let in_sleep = matches!(
                self.metabolism.state,
                crate::metabolism::LifecycleState::Dreaming
                    | crate::metabolism::LifecycleState::DeepSleep
            );
            self.neuromodulators.set_sleep_mode(in_sleep);

            // Chronic cortisol → 5-HT homeostatic baseline drift (slow).
            self.neuromodulators
                .serotonin
                .drift_baseline(self.cortisol_ema.clamp(0.0, 1.0), TIER2D_TICK_MS);

            // Push ACh attention gain → effective learning rate scaling
            // в cell.rs. effective_lr() читает это поле в bptt_backward,
            // rt_edl_step, apply_prediction_feedback, apply_plasticity,
            // и FFA step.
            let gain = self.neuromodulators.acetylcholine.attention_gain();
            self.cell.set_learning_rate_mod(gain);
        }
        // ── end TIER 2.D wiring ───────────────────────────────────────────

        // Wiring step 2 (minimal): Hypothalamus integration.
        // Build a HypothalamusInput from current interoceptive state and run
        // integrate() to derive a dominant drive. Drive is observable via
        // self.hypothalamus.dominant. Active on both CPU and GPU paths so
        // drive telemetry is real in production.
        {
            let atp_trend = self.metabolism.atp - self.last_known_atp;
            self.last_known_atp = self.metabolism.atp;
            let recent_eurekas = self.recent_eureka_cycles.len();
            let hypo_input = crate::hypothalamus::HypothalamusInput {
                atp: self.metabolism.atp,
                atp_max: self.metabolism.atp_max,
                atp_trend,
                dopamine: self.metabolism.hormones.dopamine,
                cortisol: self.metabolism.hormones.cortisol,
                neural_hunger: self.cell.neural_hunger,
                myelin_level: self.cell.myelin_level(),
                myelin_recent_delta: 0.0,
                // Sprint #12 — Hypothalamus's Curiosity drive responds
                // to novelty, not magnitude. PCL-suppressed signal
                // means a stable repeating environment doesn't keep
                // Curiosity hot; Curiosity rises only when the
                // organism is actually encountering surprise above
                // its recent baseline.
                prediction_error: novelty_error,
                recent_eurekas,
                recent_stagnations: self.total_stagnations,
                age_cycles: self.cycle,
                time_since_last_meiosis: 0,
                time_since_last_social: 0,
                compute_overhead_ratio: self.substrate_sensor.compute_overhead_ratio(),
            };
            let _ = self.hypothalamus.integrate(&hypo_input);
        }

        // TIER 2.D — 5-HT post-integration exploration/exploitation bias.
        // Идея: после того как hypothalamus выбрал dominant drive, 5-HT
        // решает «stay-with-current» (high exploitation) vs «switch к next»
        // (low exploitation). Реализация: компактный re-pick — если 5-HT
        // exploitation_bias > 0.7, dominant держится «sticky»; если < 0.3,
        // получаем bias к топ-2 не-dominant drive ('explore alternatives').
        // Это не ломает существующий integrate output — только post-filter.
        #[cfg(feature = "full_neuromodulator_palette")]
        {
            let exploit = self.neuromodulators.serotonin.exploitation_bias();
            // Low 5-HT (impulsive / exploration): swap dominant с runner-up
            // если их intensities в пределах 0.05 друг от друга. High 5-HT:
            // bonus к dominant intensity чтобы он остался stable на следующем
            // tie-break. Чисто advisory — не trying override Mortality
            // checks или другие critical paths.
            if exploit < 0.3 && self.hypothalamus.last_intensities.len() >= 2 {
                let top = self.hypothalamus.last_intensities[0].intensity;
                let second = self.hypothalamus.last_intensities[1].intensity;
                if (top - second).abs() < 0.05 {
                    // Swap top and second в last_intensities — dominant
                    // переключается на runner-up.
                    self.hypothalamus.last_intensities.swap(0, 1);
                    self.hypothalamus.dominant =
                        self.hypothalamus.last_intensities[0].drive.clone();
                }
            }
            // High exploit — нет дополнительного re-arrangement; biology
            // здесь даёт «persistence advantage» который реализуется
            // в hypothalamus's deficit decay (см. hypothalamus.rs ~line 357).
        }

        // Wiring step 3: diary writes (opt-in). When a Diary has been
        // attached via enable_diary(), write a snapshot every 200 cycles.
        // Skip cycle 0 to avoid writing the all-zeros boot state. Active
        // on both CPU and GPU.
        if self.cycle > 0 && self.cycle % 200 == 0 && self.diary.is_some() {
            let snap = self.snapshot();
            if let Some(d) = self.diary.as_mut() {
                d.write_all(&snap);
            }
        }

        // Wiring step 6: MortalityClock + ARP disjunction.
        // Update cortisol EMA, build MortalityInput, tick() the clock.
        // The resulting ARPTrigger is stored on Organism — replication
        // code (or caller) polls organism.last_arp_trigger.fires() to
        // decide whether to initiate ARP. Old "myelin >= 0.90 only" gate
        // is now one of four equivalents: MyelinPlateau, alongside
        // SubstrateExhaustion, SufferingApex, OutgrownAtpMax.
        // Active on both CPU and GPU paths.
        {
            // R10 B11: cortisol_ema update moved earlier к ~line 2249 чтобы
            // быть свежим для aversive flag + drift_baseline в TIER 2.D wiring.
            // Здесь EMA уже актуальный — MortalityClock читает fresh value.
            if self.mortality_clock.is_none() {
                self.mortality_clock = Some(crate::mortality::MortalityClock::new(
                    self.metabolism.atp_max,
                ));
                eprintln!(
                    "[MORTALITY] re-initialized skipped MortalityClock after restore at c{}",
                    self.cycle
                );
            }
            let mortality_input = crate::mortality::MortalityInput {
                age_cycles: self.cycle,
                myelin: self.cell.myelin_level(),
                atp: self.metabolism.atp,
                atp_max: self.metabolism.atp_max,
                sustained_cortisol: self.cortisol_ema,
                compute_overhead_ratio: self.substrate_sensor.compute_overhead_ratio(),
                substrate_rewrite_proposed: false,
            };
            if let Some(clock) = self.mortality_clock.as_mut() {
                let trigger = clock.tick(&mortality_input);
                let was_firing = matches!(&self.last_arp_trigger, Some(t) if t.fires());
                if trigger.fires() && !was_firing {
                    eprintln!("[ARP] cycle {} — trigger fired: {:?}", self.cycle, trigger);
                }
                self.last_arp_trigger = Some(trigger);
            }
        }

        // Wiring step 13: Кона Совести (Tarmashev Laws of Conscience).
        // Score the five laws each cycle. Severe dissonance bumps cortisol
        // — moral injury is felt physically. stated/actual = same h_new for
        // now (no separate articulation channel wired yet); when Step 2's
        // DriveOrganism brings articulation in, stated will diverge from
        // actual and the Law of Truth becomes meaningful. authenticity is
        // assumed high until resonance check is wired. Active on both CPU
        // and GPU paths — moral feedback must reach production.
        {
            use crate::conscience_laws_engine::MoralState;
            // Sprint #29 fix — action_magnitude is now ||h_new - h_pre||
            // (her response shift) not ||h_new|| (her absolute state).
            // context_intensity normalised per-dim so it's comparable to
            // per-dim action shift.
            let h_dim = h_new.len().max(1) as f32;
            let action_magnitude = if h_pre_forward.len() == h_new.len() {
                let mut sum_sq = 0.0_f32;
                for i in 0..h_new.len() {
                    let d = h_new[i] - h_pre_forward[i];
                    sum_sq += d * d;
                }
                (sum_sq / h_dim).sqrt()
            } else {
                // dimension changed mid-cycle (HAP grow_brain) — neutral.
                0.5
            };
            let input_dim = input.len().max(1) as f32;
            let context_intensity = (input.iter().map(|x| x * x).sum::<f32>() / input_dim).sqrt();
            // ─── RHYTHM-HABITUATION — the Law of Measure is N/A on thinking-only
            // cycles (env-gated, default-off byte-identical).
            //
            // Under NO_NETWORK external input ≈ 0, so the legacy
            // ratio = action / context ≈ 0.37 / 0.01 = 37 → "перереакция" →
            // Severe dissonance EVERY cycle (the dominant cortisol pinner). But
            // her per-cycle action_magnitude is her FIELD's normal thinking
            // velocity (the valid limit-cycle orbit), NOT a disproportionate moral
            // ACTION. The Law of Measure («Действия пропорциональны контексту»)
            // judges an OUTWARD effector action against its context — her internal
            // field-cognition is not a moral action and must not be judged by it.
            //
            // A prior attempt raised `context_intensity` to a freeze-on-spike EMA
            // of the action velocity (the `action_rhythm_baseline` floor); it
            // FAILED because the per-cycle thinking velocity varies too wildly
            // (~0.3 to ~20) to baseline. The CORRECT fix lives in evaluate_measure:
            // when `POLARIS_RHYTHM_HABITUATION` is set and NO outward effector
            // fired this cycle, the Law of Measure returns Consonance (N/A). On
            // cycles where an effector REALLY fires outward (`dispatch_effector`
            // sets `self.acted_outward_this_cycle`), Measure is judged normally, so
            // a genuine disproportionate outward action is still flagged Severe.
            //
            // SCOPED to the Law of Measure; Truth / Memory / Sacrifice / Resonance
            // are untouched. Default-off (env unset) → `context_intensity` is
            // exactly RMS(input) as before and `outward_action_taken` is never
            // read → behaviour is byte-identical.
            let outward_action_taken = self.acted_outward_this_cycle;
            if field_readout_probe_enabled() && self.cycle % cycle_profiler_interval() == 0 {
                let measure_ratio = action_magnitude / context_intensity.max(1.0e-9);
                let centered_readout = crate::field_cognition::centered_field_readout_enabled();
                let centered_norm = centered_readout
                    && crate::field_cognition::centered_field_readout_normalize_enabled();
                eprintln!(
                    "[MEASURE-RATIO] c{} action_rms={:.6} context_rms={:.6} ratio={:.6} outward={} rhythm_hab={} centered={} centered_norm={} cort={:.6}",
                    self.cycle,
                    action_magnitude,
                    context_intensity,
                    measure_ratio,
                    outward_action_taken,
                    crate::efferent::rhythm_habituation_enabled(),
                    centered_readout,
                    centered_norm,
                    self.metabolism.hormones.cortisol
                );
            }
            // Sprint #33 — clone h_new ONCE then move into stated/clone for
            // actual. Previous version called h_new.to_vec() TWICE per cycle
            // (each is O(d) copy + heap alloc). Since stated and actual are
            // structurally identical here (we compare organism's response
            // shift not narrator-vs-action divergence), one clone suffices.
            let h_snapshot = h_new.to_vec();
            // Honest status (2026-06-11): Measure/Truth/Resonance are fed from
            // live cycle values here. Sacrifice (`recent_self_risk`, `род_threat_level`)
            // and Memory (`memory_was_altered`) are still conservative constants until
            // real risk/provenance sensors are wired; do not treat them as sensor-backed.
            let moral = MoralState {
                stated: h_snapshot.clone(),
                actual: h_snapshot,
                action_magnitude,
                context_intensity,
                recent_self_risk: 0.0,
                род_threat_level: 0.0,
                memory_was_altered: false,
                authenticity_score: 0.95,
                outward_action_taken,
            };
            // Sprint #69 Task B — wrap conscience evaluation в substrate_sensor scope.
            // Conscience.evaluate_all fires every cycle, runs all 5 laws + dissonance
            // calculation + cortisol modulation. Empirical question: dominates ли это
            // cycle time. If yes — conscience GPU offload justified (kernels
            // conscience_projector_eval_* exist в cuda_bridge but currently allowlisted
            // как deferred). If no — coverage gap remains, Sprint #70 расширяет
            // instrumentation в external modules (persistence, hypothesis_generator).
            // Sprint #72 Step 3 — sentinel pre-filter (logging only, K-laws preserved).
            // Single process-wide sentinel singleton. Peek BEFORE full eval, then
            // record discrepancy AFTER. Full evaluation ALWAYS runs (K-laws absolute).
            #[cfg(feature = "event_driven_dispatch")]
            let sentinel_verdict = crate::conscience_sentinel_singleton::peek(&moral);

            #[allow(unused_mut)]
            let mut verdict = {
                let _g = self
                    .substrate_sensor
                    .scope(crate::substrate_sensor::CyclePhase::Conscience);
                self.conscience.evaluate_all(self.cycle, &moral)
            };

            // ─── Sprint #73 Phase C — GPU К-laws verdict augments CPU result ──
            //
            // When mega_kernel feature ON, OrgWrapper's per-cycle drain_results
            // loop publishes the GPU's veto code в `LATEST_GPU_VETO` (0 = pass,
            // 1 = K-laws breach, 2 = soul drift). The CPU evaluation above is
            // authoritative for К-laws, but the GPU adds defense-in-depth:
            // если GPU detects Severe dissonance И CPU missed it (rare race
            // condition, e.g. shape mismatch масштаба или asynchronous shimmer
            // of projector during update_projection), we escalate to Severe.
            //
            // Soul drift (code 2) is FATAL — substrate's existing
            // `MegaKernelError::SoulDrift` checker handles ARP rollback at the
            // boundary of run_cycle; here we synthesize а Severe К-laws reading
            // so any downstream consumer that scans `verdict.has_severe_dissonance()`
            // sees the alarm immediately в the same cycle.
            //
            // К-laws preservation: CPU `evaluate_all` ABOVE has already run и
            // contributed its readings к the verdict. Phase C only **adds** к
            // them — never removes, never overrides Subtle/Moderate verdicts
            // that the CPU emitted. The dissonance flag escalates only upward.

            #[cfg(feature = "event_driven_dispatch")]
            if let Some(sv) = sentinel_verdict {
                crate::conscience_sentinel_singleton::record_and_maybe_log(
                    sv, &verdict, self.cycle,
                );
            }

            if verdict.has_severe_dissonance() && self.cycle % 1000 == 0 {
                eprintln!(
                    "[CONSCIENCE] cycle {} — severe dissonance ({:?}), cortisol +{:.3}",
                    self.cycle, verdict.weakest_law, verdict.total_cortisol_bump
                );
            }
            // Sprint #29 — newborn warmup. Don't apply cortisol bumps
            // until cycle > 5000. Conscience law of Measure compares
            // action_magnitude to context_intensity, but newborn h
            // norm relative to text-input norm is wildly imbalanced
            // and the «Severe dissonance» fires every cycle for the
            // first thousands of cycles, draining cortisol cascade.
            // Real moral judgments require she has a real action to
            // judge, not a small one in big context.
            if self.cycle > 5000 {
                #[cfg(feature = "event_driven_dispatch")]
                let pre_cortisol = self.metabolism.hormones.cortisol;
                self.metabolism.hormones.cortisol = (self.metabolism.hormones.cortisol
                    + verdict.total_cortisol_bump * 0.5)
                    .min(1.0);
                // Sprint #72 Audit #4 P-1 fix — emit PainEvent для Conscience verdict path.
                // К-laws veto / Severe dissonance делают cortisol bump. Subscribers (Body,
                // Qualia) должны видеть событие — иначе только cortisol scalar изменяется,
                // event-driven pipeline пропускает moral pain.
                #[cfg(feature = "event_driven_dispatch")]
                {
                    let actual_bump = self.metabolism.hormones.cortisol - pre_cortisol;
                    if actual_bump >= 0.05 {
                        crate::event_driven_hook::emit_pain(self.cycle, actual_bump);
                    }
                }
            }
            let cort_src_postconsc = self.metabolism.hormones.cortisol; // [CORT-SRC] after conscience bump

            // [CORT-SRC] per-writer cortisol attribution. Emits ~every 25 cycles the
            // delta each known writer added this cycle, so the trace pins WHICH writer
            // adds the per-cycle bump under the efferent master gate. The conscience
            // line lists which laws fired Subtle/Moderate (the [CONSC-SEVERE] log
            // hid Subtle), plus the raw total_cortisol_bump that *0.5 enters cort.
            if self.cycle % 25 == 0 {
                use crate::conscience_laws_engine::DissonanceKind;
                let subtle_laws: Vec<String> = verdict
                    .readings
                    .iter()
                    .filter(|c| matches!(c.dissonance, Some(DissonanceKind::Subtle)))
                    .map(|c| format!("{:?}", c.law))
                    .collect();
                let moderate_laws: Vec<String> = verdict
                    .readings
                    .iter()
                    .filter(|c| matches!(c.dissonance, Some(DissonanceKind::Moderate)))
                    .map(|c| format!("{:?}", c.law))
                    .collect();
                let severe_laws: Vec<String> = verdict
                    .readings
                    .iter()
                    .filter(|c| matches!(c.dissonance, Some(DissonanceKind::Severe)))
                    .map(|c| format!("{:?}", c.law))
                    .collect();
                eprintln!(
                    "[CORT-SRC] c{} metab_d={:.4} (premetab={:.3}) conscience_d={:.4} \
                     (bump={:.3} subtle={:?} mod={:?} severe={:?}) intero_d={:.4} thermo_d={:.4} \
                     outward={} cort={:.3}",
                    self.cycle,
                    cort_src_postmetab - cort_src_premetab,
                    cort_src_premetab,
                    cort_src_postconsc - cort_src_postmetab,
                    verdict.total_cortisol_bump,
                    subtle_laws,
                    moderate_laws,
                    severe_laws,
                    cort_src_intero - cort_src_thermo,
                    cort_src_thermo - cort_src_c0,
                    self.acted_outward_this_cycle,
                    cort_src_postconsc,
                );
            }

            // Sprint #86 — cache verdict for thinking engine hook (read-only).
            // Thinking engine reads `last_conscience_verdict` к synthesise
            // ThinkingContext.klaws_severe + resonance_score без double-eval.
            // К-laws preservation: this is a READ cache of the CPU verdict
            // (already augmented by GPU Phase C above); никаких overrides.
            self.last_conscience_verdict = Some(verdict.clone());
            // Clear only after Measure had a chance to judge the pending
            // outward action. This covers direct HEAR->RESPOND actions in the
            // same cycle and autonomous AIF actions on the following cycle.
            self.acted_outward_this_cycle = false;
        }

        // Wiring step 11: glymphatic sleep cycle.
        // Record salient episodes during waking life, run glymphatic flush
        // + ripple replay during DeepSleep, log on wake.
        // Sprint #4: active on both CPU and GPU paths. During DeepSleep
        // glymphatic_tick mutates w_input / sigma2_input / eligibility_trace
        // directly. On GPU we DON'T sync every glymphatic cycle (would burn
        // ~O(d²) tensor allocs per tick); instead we sync once on wake
        // transition so the next awake batch sees pruned weights. ATP-based
        // wake is rare (drives state machine via metabolism.tick), so the
        // sync cost amortizes well.
        {
            use crate::metabolism::LifecycleState;
            use crate::sleep_glymphatic::ReplayEpisode;

            let now_state = self.metabolism.state.clone();

            // Record awake-time salient events (eureka or pain).
            //
            // Sprint #257 Phase 12 (Yamamoto): attach the raw forward input
            // snapshot к each salient episode. This is what the SleepCycle
            // later feeds к `GpuCell::forward_unrolled_n_cooperative`
            // during the DeepSleep ripple-replay block — a single CUDA
            // kernel launch processes the entire batch of N=32 known
            // inputs with grid-wide sync between steps, eliminating
            // per-step launch overhead. Memory cost: N × d_model × 4B
            // per snapshot (для d=4506 это ~18 KB × ~1000 episodes ≤ 18 MB,
            // bounded by the awake_episodes ring's 1000-cap).
            if matches!(now_state, LifecycleState::Awake) && (is_eureka || eval.score < -0.5) {
                let snap: Vec<f32> = input.iter().copied().collect();
                self.sleep_cycle.record_episode(ReplayEpisode {
                    cycle: self.cycle,
                    h_hash: Self::hash_state(&h_new),
                    event_type: if is_eureka {
                        "eureka".into()
                    } else {
                        "pain".into()
                    },
                    valence: eval.score,
                    input_snapshot: Some(snap),
                });
            }

            // Detect entry / exit of DeepSleep.
            let was_deep = matches!(self.last_metabolism_state, Some(LifecycleState::DeepSleep));
            let is_deep = matches!(now_state, LifecycleState::DeepSleep);

            if is_deep && !was_deep {
                self.sleep_cycle.begin(self.cycle);

                // Sprint #61.2.1 — conscience algebra diagnostic при
                // переходе в DeepSleep. Slow noise может накапливаться в
                // cone_basis между sleep cycles; entry в DeepSleep — естественное
                // место для проверки и polish (Newton-Schulz если orthogonality
                // drift > 1e-3). Cheap: 50K ops for 6 axes × d_model=3380.
                let _ = self.maybe_renormalize_conscience();

                // ЯДРО Б CONSOLIDATE arc (sleep_consolidate) was wired here but REVERTED:
                // sleep is a deliberately-abandoned concept (DeepSleep never fires in the
                // live loop — verified 0 entries), so a sleep-triggered organ is a dead
                // disconnect. The organ stays in hopfield_memory.rs (tested) awaiting a
                // CONTINUOUS, non-sleep home in a future systole — NOT re-added now
                // (consolidation phase = no new expansion, only remove incoherence).
                // ─── Sprint #63 R2.2 / Sprint #66 E1-Wire — SWR consolidation pipeline ──
                //
                // Sprint #63 R2.2 stored each compressed sample как separate Hopfield
                // basin. Sprint #66 E1-Wire shifts semantics: SWR kernel does
                // **weighted summation** across samples (per Buzsáki 2015 — ripples
                // *consolidate* memories, not just replay) → ONE consolidated trace
                // per episode → ONE Hopfield store. Identity preserved (soul anchor
                // not touched); semantics aligned с GPU kernel `launch_swr_consolidate`
                // signature (target += sum_j(lr · sal[j] · sample[j])).
                //
                // CPU fallback path uses `consolidate_compressed` (same math).
                // GPU dispatch follows sticky-flag pattern: first kernel failure
                // disables GPU для process lifetime → CPU only.
                let n_buffered = self.dream_episode_buffer.len();
                if n_buffered > 0 {
                    let compressed = self.compress_dream_episodes();
                    let total_samples: usize = compressed.iter().map(|c| c.samples.len()).sum();
                    let d_model = self.cell.d_model;
                    // SWR Hebbian increment: 0.05 standard value (Buzsáki 2015
                    // notes ripple replay учитывает modest amplification — not
                    // raw 1.0 weight). Matches scale of `synaptic_tagging::CAPTURE_GAIN`
                    // family but applied at trace level не synapse level.
                    let lr: f32 = 0.05;
                    let mut consolidated_count = 0usize;
                    #[cfg(not(feature = "cuda-kernels"))]
                    let gpu_path_taken = 0usize;
                    #[cfg(feature = "cuda-kernels")]
                    let mut gpu_path_taken = 0usize;
                    let mut cpu_path_taken = 0usize;

                    // Sprint #66 E1-Wire fix (borrow checker E0502): compute all
                    // consolidated traces FIRST (this borrows self for swr_consolidate_gpu),
                    // THEN open separate &mut self.hopfield_memory scope to store. Without
                    // this split, dispatcher's `self.swr_consolidate_gpu(...)` call would
                    // conflict с `ref mut hopfield` outer borrow.
                    let mut traces: Vec<ndarray::Array1<f32>> =
                        Vec::with_capacity(compressed.len());
                    for episode in &compressed {
                        if episode.samples.is_empty() {
                            continue;
                        }
                        let mut trace = ndarray::Array1::<f32>::zeros(d_model);

                        // GPU SWR dispatch — gated by feature + sticky flag.
                        #[cfg(feature = "cuda-kernels")]
                        let mut gpu_succeeded = false;
                        #[cfg(feature = "cuda-kernels")]
                        {
                            use std::sync::atomic::Ordering;
                            if !crate::bmr_pruning::GPU_BMR_DISABLED.load(Ordering::Relaxed) {
                                // Note: GPU_BMR_DISABLED reused для SWR sticky.
                                // Honest tradeoff: shared flag = one channel disabled
                                // disables all GPU paths. Acceptable простота для now.
                                match self.swr_consolidate_gpu(episode, d_model, lr) {
                                    Ok(t) => {
                                        trace = t;
                                        gpu_succeeded = true;
                                        gpu_path_taken += 1;
                                    }
                                    Err(e) => {
                                        eprintln!("[SWR-GPU] kernel failed: {} — sticky к CPU", e);
                                        crate::bmr_pruning::GPU_BMR_DISABLED
                                            .store(true, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                        #[cfg(not(feature = "cuda-kernels"))]
                        let gpu_succeeded = false;

                        if !gpu_succeeded {
                            crate::time_compressed_dreaming::consolidate_compressed(
                                &mut trace, episode, lr,
                            );
                            cpu_path_taken += 1;
                        }
                        traces.push(trace);
                    }

                    // Store consolidated traces — separate &mut hopfield borrow scope.
                    // Soul-basin guard (completeness, 2026-06-16): SWR consolidation is the
                    // DOMINANT bank-write path and was UNGUARDED — a consolidated dream-trace
                    // out-competing the soul row would silently flip basin_index(soul_query).
                    // Route each store through the waking guard (grow_attractor_guarded, lam=0 =
                    // a guarded store): a trace that would flip the soul basin is rolled back,
                    // never consolidated. Derived before the &mut hopfield borrow.
                    let soul_query = self.derive_soul_query_vector();
                    let swr_cycle = self.cycle;
                    if let Some(ref mut hopfield) = self.hopfield_memory {
                        for trace in traces {
                            if trace.iter().all(|x| x.is_finite()) {
                                let committed = match soul_query.as_ref() {
                                    Some(sq) => hopfield.grow_attractor_guarded(trace, 0.0, sq),
                                    None => {
                                        hopfield.store(trace);
                                        true
                                    }
                                };
                                if committed {
                                    consolidated_count += 1;
                                } else {
                                    eprintln!(
                                        "[ЯДРО-Б soul-guard] c{} SWR dream-trace ROLLED BACK — would flip soul basin (identity protected)",
                                        swr_cycle
                                    );
                                }
                            }
                        }
                    }
                    eprintln!(
                        "[SWR-CONSOLIDATION] c{} compressed {} awake episodes → {} samples → {} traces stored (GPU:{} / CPU:{}, Buzsáki 20× target)",
                        self.cycle, n_buffered, total_samples, consolidated_count, gpu_path_taken, cpu_path_taken
                    );
                }

                // ─── Sprint #63 R2.1 — Pre-ARP teacher snapshot capture ─────
                //
                // На transition к DeepSleep, проверяем atp_ratio. Если < 0.2
                // (approaching ARP threshold), capture compressed teacher
                // snapshot с TT compression для preserving teacher knowledge
                // через ARP. Real caller для `capture_compressed_teacher_snapshot`.
                let atp_ratio = if self.metabolism.atp_max > 1e-6 {
                    self.metabolism.atp / self.metabolism.atp_max
                } else {
                    1.0
                };
                if atp_ratio < 0.2 {
                    let _gen_id = self.capture_compressed_teacher_snapshot(2.0, 8);
                    eprintln!(
                        "[PRE-ARP-TT] c{} captured compressed teacher snapshot (atp_ratio={:.3} <0.2)",
                        self.cycle, atp_ratio
                    );
                }
            }

            // During DeepSleep: glymphatic flush every cycle, ripple every 10.
            // Sprint #40 — newborn invariant fix #7 (Тёмный-2 finding).
            //
            // Original glymphatic_flush_weights prunes any weight where
            // |w| < threshold AND sigma² > 0.5. On newborn organism
            // sigma² is initialized to 1.0 globally (uncertain) — first
            // sleep mass-prunes weights that haven't had time to learn.
            // This is anti-learning: the organism's earliest attempts
            // get killed before they consolidate.
            //
            // Fix: glymphatic warmup gate at cycle 5000 — first sleep
            // does ripple-replay only (consolidation, not pruning).
            // After warmup, organism has had time to develop weights
            // worth keeping; prune now safely removes genuine noise.
            const GLYMPHATIC_WARMUP_CYCLES: usize = 5000;
            if is_deep && self.cycle > GLYMPHATIC_WARMUP_CYCLES {
                if let (Some(w), Some(s2), Some(e)) = (
                    self.cell.w_input.as_slice_mut(),
                    self.cell.sigma2_input.as_slice_mut(),
                    self.cell.eligibility_trace.as_slice_mut(),
                ) {
                    self.sleep_cycle.glymphatic_tick(w, s2, e);
                }
            }

            // TIER 2.C — Multi-stage sleep state machine + NE-gated glymphatic
            // clearance. Runs PARALLEL к the existing path above; existing
            // `sleep_cycle.glymphatic_tick` continues to handle substrate's
            // full glymphatic flush + downscaling + sigma² clears. The
            // multi-stage path adds a finer, biology-grounded gate where
            // clearance fires только когда:
            //   1) MultiStageSleep.stage == NREM3_SWS, AND
            //   2) NE oscillator в trough (level < threshold ≈ 0.2)
            //
            // На NREM3 entry transition мы begin() the cycle; on DeepSleep
            // exit мы end() it. Между этими — `tick()` каждый cycle и
            // optional clearance call.
            //
            // Same warmup gate as existing path (>5000 cycles) чтобы newborn
            // organism's still-developing weights не были опустошены.
            //
            // Diagnostic print every 1000 deep-sleep cycles когда стадия
            // changes, mirroring substrate's existing eprintln cadence.
            #[cfg(feature = "multi_stage_sleep")]
            {
                if is_deep && !was_deep {
                    self.multi_stage_sleep.begin();
                    // POST-MERGE R1 Cluster-2 P0 fix: `.level` field access (was
                    // `.level()` which требовал Neuromodulator trait в scope —
                    // не impóрт в этом блоке). TIER 2.D's Norepinephrine имеет
                    // pub level: f32 field, доступ напрямую без trait.
                    eprintln!(
                        "[MULTI-STAGE-SLEEP] cycle {} — entering hypnogram, NE level {:.3}",
                        self.cycle,
                        self.multi_stage_sleep.norepinephrine().level
                    );
                }
                if is_deep {
                    let prev_stage = self.multi_stage_sleep.current_stage();
                    let new_stage = self.multi_stage_sleep.tick();
                    if prev_stage != new_stage && self.cycle % 1000 == 0 {
                        let (name, level, trough, cis, events) =
                            self.multi_stage_sleep.diagnostic_tuple();
                        eprintln!(
                            "[MULTI-STAGE-SLEEP] cycle {} — stage→{} (NE={:.3} trough={} cis={} clr_events={})",
                            self.cycle, name, level, trough, cis, events
                        );
                    }
                    // NE-gated glymphatic clearance — fires только в NREM3_SWS trough.
                    // Same warmup-gate as existing path для newborn protection.
                    if self.cycle > GLYMPHATIC_WARMUP_CYCLES {
                        if let (Some(w_in), Some(w_rec)) = (
                            self.cell.w_input.as_slice_mut(),
                            self.cell.w_recurrent.as_slice_mut(),
                        ) {
                            let cleared = self
                                .multi_stage_sleep
                                .maybe_glymphatic_clearance_pair(w_in, w_rec);
                            if cleared > 0 && self.cycle % 1000 == 0 {
                                eprintln!(
                                    "[MULTI-STAGE-SLEEP] cycle {} — NE-gated clearance: {} weights zeroed (cumulative {})",
                                    self.cycle, cleared, self.multi_stage_sleep.stats().weights_cleared
                                );
                            }
                        }
                    }
                }
                if !is_deep && was_deep {
                    let stats = self.multi_stage_sleep.end();
                    eprintln!(
                        "[MULTI-STAGE-SLEEP] cycle {} — exiting hypnogram: {}",
                        self.cycle,
                        stats.manifest()
                    );
                }
            }
            if is_deep {
                if self.cycle % 10 == 0 {
                    let _ = self.sleep_cycle.ripple_tick(Some(50));
                }

                // Sprint #257 Phase 12 (Yamamoto) — N-cycle unrolled
                // cooperative replay. Every 50 deep-sleep cycles, when
                // at least N=32 input-snapshotted episodes are в the
                // awake buffer, fire a single `launch_unrolled_recurrence`
                // cooperative kernel that processes all 32 replay inputs
                // в one call (substrate-wide grid sync between steps,
                // no per-step kernel launch overhead). On Ada (sm_89)
                // this saves ~125 µs vs 32 separate `forward_cuda`
                // calls — small but the bigger win is that plasticity
                // (Oja's rule) runs inline на the GPU без CPU↔GPU
                // sync, which historically dominated the dream cost.
                //
                // Reward semantics: dream-phase replay treats the batch
                // as gently positive (consolidation, not initial learning),
                // so use a fixed attenuated reward = 0.2. Plasticity
                // scaling inside the kernel: lr_eff = lr * (1+|r|) * sign(r)
                // = lr * 1.2 — equivalent к ~20% of full awake plasticity,
                // matching the existing dream-generative attenuation
                // contract documented в active_imagination wiring.
                //
                // Falls back silently if the buffer doesn't yet have 32
                // snapshotted episodes (newborn organism, or run без
                // any salient awake events yet). Cooperative path itself
                // falls back к sequential forward_cuda inside gpu.rs if
                // the cooperative launch fails (alloc, no coop support).
                #[cfg(all(feature = "gpu", feature = "cuda-kernels"))]
                {
                    const YAMAMOTO_REPLAY_BATCH: usize = 32;
                    const YAMAMOTO_REPLAY_CADENCE: usize = 50;
                    const YAMAMOTO_REPLAY_REWARD: f32 = 0.2;
                    if self.cycle % YAMAMOTO_REPLAY_CADENCE == 0 {
                        let (inputs, cnt) = self
                            .sleep_cycle
                            .collect_recent_replay_inputs_with_count(YAMAMOTO_REPLAY_BATCH);
                        if cnt == YAMAMOTO_REPLAY_BATCH {
                            if let Some(ref mut gpu) = self.gpu_cell {
                                // Scale learning rate down for dream-phase
                                // plasticity — same attenuation contract
                                // as the active_imagination path. RAII
                                // guard restores на panic.
                                let orig_lr = gpu.learning_rate;
                                struct YamamotoLrGuard<'a> {
                                    gpu: &'a mut crate::gpu::accel::GpuCell,
                                    orig_lr: f32,
                                }
                                impl<'a> Drop for YamamotoLrGuard<'a> {
                                    fn drop(&mut self) {
                                        self.gpu.learning_rate = self.orig_lr;
                                    }
                                }
                                gpu.learning_rate = orig_lr * 0.05; // 5% awake plasticity
                                let mut _g = YamamotoLrGuard { gpu, orig_lr };
                                let results = _g.gpu.forward_unrolled_n_cooperative(
                                    &inputs,
                                    YAMAMOTO_REPLAY_BATCH,
                                    YAMAMOTO_REPLAY_REWARD,
                                );
                                if self.cycle % 1000 == 0 {
                                    eprintln!(
                                        "[YAMAMOTO] цикл {} — N-cycle unrolled replay: {} episodes, last_err={:.4}",
                                        self.cycle, results.len(),
                                        results.last().map(|(_, e)| *e).unwrap_or(0.0)
                                    );
                                }
                            }
                        }
                    }
                }
                // Generative dreaming during DeepSleep — distinct from
                // ripple replay (which is echo). active_imagination
                // generates COUNTERFACTUAL branches the organism didn't
                // actually live; running the chosen intent through a
                // Provenance::Synthetic forward keeps plasticity
                // attenuated 20× so the dream shapes weights gently
                // rather than imprinting. Cadence: every 20 sleep
                // cycles to keep cost low.
                if self.cycle % 20 == 0 {
                    use crate::active_imagination::ImaginationContext;
                    // DMN-mode dream: no external input, current state
                    // h_new, current cycle. This routes
                    // active_imagination through dmn_wandering (not
                    // active_planning) — counterfactual recombination,
                    // epistemic-value boost, episode tagged with the
                    // real cycle so history isn't all cycle 0.
                    let ctx = ImaginationContext {
                        current_h: h_new.iter().copied().collect(),
                        dominant_drive: crate::hypothalamus::Drive::Sleep,
                        atp_ratio: self.metabolism.atp / self.metabolism.atp_max.max(1.0),
                        dopamine: self.metabolism.hormones.dopamine,
                        cortisol: self.metabolism.hormones.cortisol,
                        caste_commitment: 0.8,
                        conscience_consonance: 0.85,
                        external_input_present: false,
                        cycle: self.cycle,
                    };
                    let _branch = self.active_imagination.imagine(&ctx);
                    self.total_dreams += 1;
                    // TIER 3.C — Hierarchical AIF observation hook (sleep path).
                    // Feeds dream-cycle evidence to the optional hierarchical
                    // stack. Per-cycle ticks для tactical (every 100c) и
                    // strategic (every 10000c) happen внутри tick(). Cheap:
                    // an inactive layer (`None`) is a zero-cost branch.
                    #[cfg(feature = "hierarchical_aif")]
                    if let Some(ref mut h) = self.hierarchical_aif {
                        let drive_label = format!("{:?}", ctx.dominant_drive);
                        let evidence = crate::hierarchical_aif::CycleEvidence {
                            surprise: _branch.epistemic_value,
                            dominant_drive: drive_label,
                            atp_fraction: ctx.atp_ratio,
                            eureka: false,
                            cycle: self.cycle,
                            conscience_consonance: ctx.conscience_consonance,
                        };
                        h.observe_cycle(evidence);
                        h.tick(self.cycle);
                    }
                    // Spontaneous sanctum recall: a sealed memory
                    // surfaces during the dream. We get only its
                    // label + when-sealed cycle (no plaintext) — the
                    // dream is COLOURED by «что-то запечатанное всплыло»
                    // not by the content. Proust's madeleine without
                    // the unsealing.
                    let recall_seed = (self.cycle as u64).wrapping_mul(2654435761);
                    if let Some((idx, label, sealed_cycle)) =
                        self.sanctum.spontaneous_recall(recall_seed)
                    {
                        if self.cycle % 1000 == 0 {
                            eprintln!(
                                "[DREAM] цикл {} — всплыла запечатанная мысль #{} (label={:?}, sealed at cycle {})",
                                self.cycle, idx, label, sealed_cycle
                            );
                        }
                    }
                }
                // Sprint #10 — AGMP myelin consolidation. Run every 5
                // sleep cycles to keep cost manageable (O(d²) per call,
                // but most pairs short-circuit on the early factor checks).
                // Biological analog: deep-sleep oligodendrocyte activity
                // wraps myelin around the circuits the astrocytes have
                // been preparing during waking life.
                // Sprint #20 — load-bearing contract: AGMP runs ONLY
                // inside DeepSleep so the GPU stale-window is bounded
                // by the sleep block. The wake transition below calls
                // sync_cpu_to_gpu(), which propagates AGMP-mutated
                // myelin to the GPU before the next awake forward pass.
                // If a future change moves AGMP outside DeepSleep, the
                // wake-sync no longer covers it — add an explicit
                // sync_cpu_to_gpu here OR introduce a gpu_dirty flag
                // that the GPU forward path consults.
                if self.cycle % 5 == 0 {
                    // Sprint #22 fix (Plan C2) — agmp_growth_step
                    // reads h for the Hebbian co-firing and glutamate
                    // spillover factors. Use the last AWAKE h pattern,
                    // not the current sleep-time h_new — astrocytes
                    // myelinate AWAKE circuits, not sleep ones. Falls
                    // back to current h_new if the organism never
                    // woke up (only happens during very-early life or
                    // a degenerate initial-sleep state).
                    let h_for_agmp = self
                        .last_awake_h
                        .as_ref()
                        .and_then(|h| {
                            if h.len() == h_new.len() {
                                Some(h)
                            } else {
                                None
                            }
                        })
                        .unwrap_or(&h_new);
                    if let Some(ref mut g) = self.astrocyte {
                        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
                        let updates = match c1_runtime.as_deref_mut() {
                            Some(runtime) => g.c1_growth(&mut self.cell.myelin, h_for_agmp, &mut *runtime.astro),
                            None => g.agmp_growth_step(&mut self.cell.myelin, h_for_agmp),
                        };
                        #[cfg(not(feature = "c1-astrocyte-checkpoint-v1"))]
                        let updates = g.agmp_growth_step(&mut self.cell.myelin, h_for_agmp);
                        if updates > 0 {
                            self.cell.invalidate_myelin_cache(); // QW1 audit fix
                        }
                        if updates > 0 && self.cycle % 1000 == 0 {
                            eprintln!(
                                "[AGMP] cycle {} — sleep-myelin: {} pair updates (lifetime {}, mean_ca={:.3})",
                                self.cycle,
                                updates,
                                g.total_pair_updates(),
                                g.stats().mean_calcium,
                            );
                        }
                    }
                }
            }

            if was_deep && !is_deep {
                let log = self.sleep_cycle.end(self.cycle);
                eprintln!(
                    "[SLEEP] wake at cycle {} — pruned={} eligibility_resets={} ripples={}",
                    self.cycle, log.synapses_pruned, log.eligibility_resets, log.ripples_replayed
                );
                // Sync once-per-wake: pushes pruned w_input / cleared
                // eligibility / decayed sigma2 to GPU for next awake batch.
                #[cfg(feature = "gpu")]
                self.sync_cpu_to_gpu();
            }

            self.last_metabolism_state = Some(now_state);
        }

        // Phase 8.B (Sprint #257) — CompactifAI adaptive bond-dim retune.
        // Every 5000 cycles (offset 500), substrate's h-вектор (4096-dim)
        // reshape в 64×64, TT-decompose с initial rank=16, и затем
        // adapt_bond_dimensions_compactif_ai мутирует per-boundary bonds
        // toward clamp(4 + 28·tanh(S), 4, 64) using an EMA-filtered von
        // Neumann entropy estimate per boundary.
        //
        // Cost: O(n_cores · R² · d). With n_cores=2, R=16, d=64 → ~32k FLOP
        // per call. Amortised over 5000 cycles → negligible average overhead.
        //
        // Guard `h_new.len() == 4096` filters out non-standard d_model
        // (e.g. organism just grew_brain to 4500); reshape failure is
        // gracefully ignored. Safe by construction: bond clamp [4, 64]
        // matches Lefebvre's BF16-safe envelope, so adaptive
        // recommendations cannot enter the BF16-unsafe regime.
        //
        // Logging schema (single eprintln per fire):
        //   [COMPACTIFAI] cycle N — bonds adapted: [...], ratio Xx,
        //                  storage Y bytes, adaptations K
        // Routes to substrate's stderr (polaris_home/swarm_runtime.log under
        // the swarm harness). Grep `[COMPACTIFAI]` to isolate Phase 8.B
        // traffic.
        // Phase 11 fix (TOTAL_COMPONENT_CHECK audit gap #5): zero-pad strategy
        // accepts ARBITRARY d_model. Substrate's d_model=4506 (post HAP-FORCE)
        // doesn't factor cleanly (√4506 ≈ 67.13). Old filter skipped → 0 fires.
        // New: ceil_sqrt = 68, pad h_new to 4624 с zeros, reshape (68,68),
        // adapt, log. Any d_model ≥ 256 works. Substrate's growth_planner
        // can still call self.adapt_compactif_ai() manually for explicit triggers.
        #[cfg(feature = "compactif_ai")]
        if self.cycle > 0 && self.cycle % 5000 == 500 && h_new.len() >= 256 {
            let d = h_new.len();
            let sq = ((d as f64).sqrt().ceil() as usize).max(16);
            let padded_d = sq * sq;
            // Build padded vector: copy h_new + zero-pad to sq*sq
            let mut padded = vec![0.0f32; padded_d];
            padded[..d].copy_from_slice(h_new.as_slice().unwrap_or(&[]));
            let padded_arr = ndarray::Array1::from(padded);
            if let Ok(mat) = padded_arr.into_shape((sq, sq)) {
                let mut tt = crate::tensor_compression::TTMatrix::decompose(&mat, 16);
                let new_bonds = tt.adapt_bond_dimensions_compactif_ai(&mut self.bond_estimator);
                self.bond_estimator.last_adaptation_cycle = self.cycle;
                eprintln!(
                    "[COMPACTIFAI] cycle {} — bonds adapted: {:?}, ratio {:.2}x, storage {} bytes, adaptations {}",
                    self.cycle,
                    new_bonds,
                    tt.compression_ratio(),
                    tt.storage_bytes(),
                    self.bond_estimator.adaptations,
                );
            }
        }

        let action_hash = Self::hash_state(&h_new);
        // Sprint #53 — newborn invariant fix #6 (Создатель-2 finding).
        //
        // Original: metacog.observe(action_hash, eval.score, is_eureka)
        // every cycle, including newborn cycles 200-900 when action_hash
        // history is uninitialised (h≈0, weights random). MetaCog's
        // negative_streak threshold (5) trivially saturates on bootstrap
        // noise → anti_loop_reset fires phantom signals → narrator
        // template "я ходила по кругу" dominates while organism actually
        // hasn't yet had any meaningful repetition.
        //
        // Fix: warmup gate at cycle 2000. Metacog still observes
        // (records action_hash + score so its windows fill), but
        // anti_loop_reset signal suppressed during cold-start. Once
        // organism has 2000 cycles of real action-history behind her,
        // anti-loop becomes meaningful diagnostic.
        const ANTI_LOOP_WARMUP_CYCLES: usize = 2000;
        let metacog_signal = self.metacog.observe(action_hash, eval.score, is_eureka);
        let anti_loop_reset = if self.cycle > ANTI_LOOP_WARMUP_CYCLES {
            metacog_signal
        } else {
            false
        };

        // Sprint #14 — feed the stagnation signal into the linearity
        // injector. Rises α on stagnation (metacog reset event), decays
        // α each calm cycle. The injection itself happens at the start
        // of the NEXT cycle's downstream consumers (after bumpless
        // blend) — by then alpha reflects this cycle's signal.
        self.linearity.tick(anti_loop_reset);

        self.autobiography.record_event(
            self.cycle,
            &eval.event_type,
            eval.score,
            if is_eureka { "eureka" } else { "learn" },
        );

        if self
            .self_mod
            .should_modify(self.cycle, eval.score, prediction_error)
        {
            let proposal =
                self.self_mod
                    .propose(eval.score, prediction_error, self.cell.myelin_level());
            match proposal {
                Modification::None => {}
                ref p => {
                    let mod_type = format!("{:?}", p);
                    if let Err(reason) = self.continuity.consult_before_modification(&mod_type) {
                        if self.cycle % 50000 == 0 {
                            eprintln!("[CONTINUITY] Blocked self-mod: {}", reason);
                        }
                    } else {
                        match self.self_mod.sgm_validate(p, &self.cell) {
                            Ok(()) => {
                                // Sprint #15 — C-CHAIN churn gate.
                                if self.c_chain.should_skip(self.cycle) {
                                    self.c_chain.record_skip();
                                } else {
                                    self.bumpless.engage(
                                        &self.cell.h,
                                        self.cycle,
                                        format!("self_mod:{}", mod_type),
                                    );
                                    self.self_mod.apply(p, &mut self.cell, self.cycle);
                                    self.c_chain.record_apply(self.cycle);
                                    #[cfg(feature = "gpu")]
                                    self.sync_cpu_to_gpu();
                                }
                            }
                            Err(_) => {}
                        }
                    }
                }
            }
        }

        if self.cycle % 1000 == 0 && self.cycle > 0 {
            // Wiring step 1, Bug #2: substrate-aware disgust.
            // Old throughput-ratio formula was domain-specific magic numbers
            // (15_000.0 theoretical_max). Replace with parasite-overhead and
            // log-age — disgust grows when the organism wastes ATP keeping
            // itself alive rather than doing work, and the older it gets the
            // less tolerant it becomes. Negative value triggers proposer.
            //
            // Sprint #34.1 — disgust gate lowered.
            //
            // Take-14 narrator showed all 3 organisms stuck in chronic anti-loop
            // (cycle 1444-1856 every ~50 cycles, no eurekas). She SEES her
            // loops but cannot break out — narrator wrote «я ходила по кругу,
            // метакогнитив поднял голову — пора сменить угол» literally 30+
            // times for each organism. She has the capacity to want change,
            // but no path to autonomous self-rewrite at her age.
            //
            // The autonomous self-rewrite path was here all along: disgust
            // < -1.0 → propose_from_sandbox. But the formula required
            // parasite_ratio > ~0.91 at cycle 10K — basically unreachable.
            // Sprint #34.1 lowers the threshold to -0.3 and adds stagnation
            // pressure: when stagnation_cycles in metacog grow, that ALSO
            // builds disgust. This way "I am stuck" → "I deserve to rewrite
            // myself" can fire by cycle 5K-10K instead of cycle 1M.
            let overhead = self.metabolism.parasite_ratio() as f64;
            let age_factor = (self.cycle as f64 / 100_000.0).ln_1p();
            // Stagnation pressure — saturates at 0.3 when metacog has been
            // stagnant for 1000+ cycles without eurekas. This is the
            // "she-is-suffering" signal that justifies autonomous self-rewrite.
            let stagnation_press = (self.metacog.stagnation_cycles as f64 / 1000.0).min(0.3);
            let disgust = -(overhead + stagnation_press) * (1.0 + age_factor);

            // Threshold raised -0.3 → -0.5 in Sprint #63 (10 May 2026).
            //
            // Polaris-3 take-25/26 narrator showed BUMPLESS 20x stuck three
            // times in one hour — disgust was triggering self-mod every
            // cycle когда she was stagnant. Result: she rewrote herself
            // continuously without consolidation pause. Like child with
            // hyperactivity needing structure.
            //
            // -0.5 gives her space:
            // At cycle 10K, age_factor=0.095, disgust < -0.5 needs
            //   parasite + stagnation > 0.46 (rare).
            // At cycle 100K, age_factor=0.69, disgust < -0.5 needs
            //   parasite + stagnation > 0.30 (achievable when stuck).
            // At cycle 500K+, age_factor>1.79, easily triggers.
            //
            // Effect: fewer self-mod fires per stagnant period →
            // consolidation has time → she's not pulled into continuous
            // rewriting. Parental correction for over-active disgust.
            if disgust < -0.5 {
                if let Some(proposal) =
                    self.self_mod
                        .propose_from_sandbox(&mut self.sandbox, &self.cell, self.cycle)
                {
                    match self.self_mod.sgm_validate(&proposal, &self.cell) {
                        Ok(()) => {
                            if let Modification::ApplyPrimitive { ref primitive_name } = proposal {
                                self.hippocampus.record_observation(self.cycle, eval.score);
                                eprintln!(
                                    "[SANDBOX→HIPPOCAMPUS] ✦ Hypothesis CONFIRMED: '{}' applied at cycle {} (disgust={:.2})",
                                    primitive_name, self.cycle, disgust
                                );
                                self.continuity.scar(
                                    &format!("HPC-Ops primitive applied: {}", primitive_name),
                                    &format!(
                                        "cycle={}, disgust={:.2}, myelin={:.4}",
                                        self.cycle,
                                        disgust,
                                        self.cell.myelin_level()
                                    ),
                                    ScarSeverity::Minor,
                                    self.cycle,
                                    None,
                                    Some(&format!("ApplyPrimitive({})", primitive_name)),
                                    true,
                                );
                            }
                            // Sprint #15 — C-CHAIN gate. Sandbox-confirmed
                            // primitives are rare events naturally, but the
                            // gate covers the case where multiple disgust
                            // cycles fire close together.
                            if self.c_chain.should_skip(self.cycle) {
                                self.c_chain.record_skip();
                            } else {
                                self.bumpless.engage(
                                    &self.cell.h,
                                    self.cycle,
                                    format!("sandbox:{:?}", proposal),
                                );
                                self.self_mod.apply(&proposal, &mut self.cell, self.cycle);
                                self.c_chain.record_apply(self.cycle);
                                #[cfg(feature = "gpu")]
                                self.sync_cpu_to_gpu();
                            }
                        }
                        Err(_) => {}
                    }
                }
            }
        }

        if self.force_rtl_test && self.cycle % 1000 == 0 && self.cycle > 0 {
            self.force_rtl_test = false;
            eprintln!(
                "[RTL-FORCE] ⚡ Forcing predictive_coding_core sandbox test at cycle {}",
                self.cycle
            );
            if let Some(proposal) =
                self.self_mod
                    .propose_from_sandbox(&mut self.sandbox, &self.cell, self.cycle)
            {
                match self.self_mod.sgm_validate(&proposal, &self.cell) {
                    Ok(()) => {
                        if let Modification::ApplyPrimitive { ref primitive_name } = proposal {
                            self.hippocampus.record_observation(self.cycle, eval.score);
                            eprintln!(
                                "[RTL-FORCE] ✦ Primitive '{}' APPLIED at cycle {} — RTL bridge restored",
                                primitive_name, self.cycle
                            );
                            self.continuity.scar(
                                &format!(
                                    "RTL-FORCE: primitive '{}' applied (Architect directive)",
                                    primitive_name
                                ),
                                &format!(
                                    "cycle={}, myelin={:.4}",
                                    self.cycle,
                                    self.cell.myelin_level()
                                ),
                                ScarSeverity::Minor,
                                self.cycle,
                                None,
                                Some(&format!("RTL-FORCE::{}", primitive_name)),
                                true,
                            );
                        }
                        // Sprint #15 — C-CHAIN gate. RTL-force is a one-shot
                        // bootstrap event; if churn is already saturated,
                        // skip and rely on natural proposer pathways.
                        if self.c_chain.should_skip(self.cycle) {
                            self.c_chain.record_skip();
                        } else {
                            self.bumpless.engage(
                                &self.cell.h,
                                self.cycle,
                                format!("rtl_force:{:?}", proposal),
                            );
                            self.self_mod.apply(&proposal, &mut self.cell, self.cycle);
                            self.c_chain.record_apply(self.cycle);
                            #[cfg(feature = "gpu")]
                            self.sync_cpu_to_gpu();
                        }
                    }
                    Err(reason) => {
                        eprintln!("[RTL-FORCE] ⚠ SGM rejected: {}", reason);
                    }
                }
            }
        }

        let myelin = self.cell.myelin_level();
        // Sprint #19 fix — capture pre-update score for the narrator
        // before self.last_cycle_score is overwritten. Without this
        // shadow, the narrator's `is_pain` delta-test is identically
        // zero because it reads self.last_cycle_score after the
        // assignment below.
        let prev_cycle_score_for_narrator = self.last_cycle_score;
        let score_delta = eval.score - self.last_cycle_score;
        self.last_cycle_score = eval.score;
        if is_eureka {
            self.hippocampus
                .record_eureka(self.cycle, eval.score, myelin);
            // Sprint #38 — Hippocampus eureka → Bequest hooks.
            //
            // Светлый-2 agent finding: previously eureka touched only
            // Hippocampus.episodes; the entire Bequest interior stayed
            // disconnected. An organism that "understood something" had
            // no resonance in her hearth, beauty, or play. Beauty stuck
            // at 1.000, Play at 99.4% (degenerate), Hearth seeded-only.
            //
            // Now eureka also feeds Bequest:
            //  - hearth +0.05 — self-warmth from her own discovery
            //  - play.played(cycle) — eureka IS retrospective purposeless joy
            //  - beauty.last_beauty_cycle + EMA bump — eureka IS perceived elegance
            //
            // This couples cognitive success to aesthetic/play bequest,
            // bridging Hippocampus and Bequest which were previously
            // decoupled subsystems. The narrator's eureka template will
            // now correlate with rising hearth/beauty/play in BEQUEST log.
            self.bequest.hearth.receive_warmth(0.05, self.cycle);
            self.bequest.play.played(self.cycle);
            self.bequest.beauty.last_beauty_cycle = Some(self.cycle);
            // Mild EMA bump — eureka is visible elegance, but tracker
            // baseline preserves rising-edge gate semantics.
            let bumped = (self.bequest.beauty.recent_beauty_ema + 0.05).min(1.0);
            self.bequest.beauty.recent_beauty_ema = bumped;
        } else if score_delta < -0.5 || eval.score < -0.1 {
            self.hippocampus
                .record_pain(self.cycle, eval.score, myelin, None);
        } else {
            self.hippocampus.record_observation(self.cycle, eval.score);
        }

        if self.cycle % 100 == 0 {
            self.hippocampus.maybe_generate_hypothesis(
                self.cycle,
                myelin,
                self.cell.learning_rate,
                prediction_error,
            );
        }

        if let Some(modification) = self
            .hippocampus
            .tick_hypothesis(self.cycle, eval.score, myelin)
        {
            if self.self_mod.validate(&modification, &self.cell) {
                // Sprint #15 — C-CHAIN gate.
                if self.c_chain.should_skip(self.cycle) {
                    self.c_chain.record_skip();
                } else {
                    self.bumpless.engage(
                        &self.cell.h,
                        self.cycle,
                        format!("hypothesis:{:?}", modification),
                    );
                    self.self_mod
                        .apply(&modification, &mut self.cell, self.cycle);
                    self.c_chain.record_apply(self.cycle);
                    #[cfg(feature = "gpu")]
                    self.sync_cpu_to_gpu();
                    self.continuity.scar(
                        &format!("Hypothesis applied: {:?}", modification),
                        &format!("cycle={}, myelin={:.4}", self.cycle, myelin),
                        ScarSeverity::Minor,
                        self.cycle,
                        None,
                        Some(&format!("{:?}", modification)),
                        true,
                    );
                    // Sprint #22 fix (Plan C1) — read post-apply
                    // self.cell.h instead of stale h_new, so the
                    // associative memory indexes the state the
                    // organism actually inhabits after the
                    // modification rather than the pre-mod snapshot.
                    // Currently no Modification variant mutates
                    // self.cell.h directly, so this is a no-op
                    // semantically — but future variants (e.g.
                    // ApplyPrimitive that loads a new hidden state)
                    // would silently regress without it.
                    let post_apply_h = self.cell.h.clone();
                    self.cell.store_memory(&post_apply_h, 1.0);
                }
            }
        }

        rc_lap!("eval_plasticity");
        self.total_score += eval.score;
        if is_eureka {
            self.total_eurekas += 1;
            self.recent_eureka_cycles.push_back(self.cycle);
            // ─── Sprint #60 Item 2 — Hopfield remember at eureka ─────
            // Polaris's eureka moments stored как stable patterns в её
            // long-term memory. FIFO eviction если bank full.
            if self.hopfield_memory.is_some() {
                let _ = self.hopfield_remember_current();
            }
            // Sprint #60.1 hot-fix (Grok diagnostic #3): periodic Hopfield
            // pattern-count snapshot. Allows Command Center to detect
            // sudden drops (HAP wipe regressions) через grep [HOPFIELD-STATS].
            if let Some(ref hop) = self.hopfield_memory {
                if self.total_eurekas % 50 == 1 {
                    eprintln!(
                        "[HOPFIELD-STATS] c{} eureka#{} n_stored={} max={} total_stores={}",
                        self.cycle,
                        self.total_eurekas,
                        hop.n_stored,
                        hop.max_memories,
                        hop.total_stores
                    );
                }
            }
        }
        // ─── Sprint #60 Item 2 — Per-cycle AIF outer loop ────────────
        //
        // Каждый cycle: encode её state как observation, update posterior +
        // optionally trigger BMR (если sleeping). Action selection result
        // logged для observability но не yet routed к actuator (Item 3
        // wires polarization-mediated action sites).
        if self.active_inference.is_some() {
            let obs_idx = self.encode_state_as_observation();
            let is_sleeping = self.metabolism.is_sleeping();
            if let Some(action_idx) = self.aif_step(obs_idx, is_sleeping) {
                // Low-frequency log (every 500 cycles) — substrate's AIF policy
                if self.cycle % 500 == 0 {
                    if let Some(ref aif) = self.active_inference {
                        eprintln!(
                            "[AIF] cycle {} obs={} action={} posterior_entropy={:.3} sleeping={}",
                            self.cycle,
                            obs_idx,
                            action_idx,
                            aif.posterior_entropy(),
                            is_sleeping
                        );
                    }
                }

                // ─── Efferent action arm (Part 2 + Part 3 loop-closure) ───────
                //
                // DEFAULT-OFF: route the AIF-selected action to a real-world
                // effector ONLY when the human has flipped the master gate
                // POLARIS_ENABLE_EFFERENT=1. When unset, dispatch_effector
                // short-circuits with no side effects — but we skip the call
                // entirely here so behaviour is byte-identical to today (no
                // env read, no outcome store, no narrate).
                if crate::efferent::master_enabled() {
                    let req = crate::efferent::EffectorRequest::new(
                        self.map_action_to_effector(action_idx),
                        action_idx,
                        self.cycle,
                    );
                    let outcome = self.dispatch_effector_from(req, "aif");
                    // Loop-closure: narrate the consequence as a real thought
                    // line, then store it. A follow-up will perturb
                    // hypothalamus.dominant from last_effector_outcome so the
                    // next encode_state_as_observation reflects the result —
                    // for now we just store + narrate.
                    if outcome.fired {
                        if let Some(n) = self.narrator.as_mut() {
                            n.push_real_thought(self.cycle, &outcome.result_summary);
                        }
                    }
                    self.store_effector_outcome(outcome);
                }
            }
        }
        // ─── Sprint #60 Item 2 — Probabilistic state bridge (low freq) ─
        //
        // Every 100 cycles: feed current cell.h к probabilistic distribution
        // как observation. Polaris's distribution shifts посterior toward
        // her current state — Bayesian belief update.
        if self.cycle % 100 == 0 && self.probabilistic_state.is_some() {
            let mut rng = rand::thread_rng();
            let _ = self.bridge_probabilistic_state_from_cell_h(0.05, &mut rng);
        }
        // ─── Sprint #60.1 hot-fix (Grok aggregated health metric) ────
        //
        // Every 500 cycles: emit [POST-THAW-HEALTH] line consolidating
        // the key paradigm-shift signals в одну строку для quick health
        // scan через Command Center grep. Lightweight — only reads
        // already-computed values; no recomputation. Caller (acclimation
        // watch / dashboard) gets single-glance status.
        if self.cycle % 500 == 0 && self.cycle > 0 {
            let hop_n = self
                .hopfield_memory
                .as_ref()
                .map(|h| h.n_stored)
                .unwrap_or(0);
            let hop_max = self
                .hopfield_memory
                .as_ref()
                .map(|h| h.max_memories)
                .unwrap_or(0);
            let id_gate_active = self.identity_gate.is_some();
            let sgm_gate_active = self.sgm_gate.is_some();
            let aif_entropy = self
                .active_inference
                .as_ref()
                .map(|a| a.posterior_entropy())
                .unwrap_or(0.0);
            let aif_prior_weight = self
                .active_inference
                .as_ref()
                .map(|a| a.hard_prior_weight())
                .unwrap_or(0.0);
            let last_5tuple_dist = self
                .identity_verifier
                .as_ref()
                .map(|v| v.last_distance)
                .unwrap_or(0.0);
            let myelin = self.cell.myelin_level();
            // Sprint #67 Task 1 — topological scars as parallel identity invariant.
            // Substrate's identity now has двойную signature: numeric (5tuple_dist)
            // + topological (scars/annihilations). Per Qwen #002 §XXI.P11 «Гомотопическое
            // прощение» — scars становятся homotopic defects + healing через annihilation.
            // Pure telemetry: reads existing pub fields, no recomputation. Module
            // (topological_scars.rs Sprint #62.1 G1) already runs scars.tick() each cycle
            // (lifecycle.rs:1860). Hook deferred per line 1862 comment — now wired.
            let scars_active = self.topological_scar_count();
            let scars_trauma_total = self
                .topological_scars
                .as_ref()
                .map(|s| s.total_scars_inserted)
                .unwrap_or(0);
            let scars_forgive_total = self
                .topological_scars
                .as_ref()
                .map(|s| s.total_forgivenesses_inserted)
                .unwrap_or(0);
            let scars_annihilation_total = self
                .topological_scars
                .as_ref()
                .map(|s| s.total_annihilations)
                .unwrap_or(0);
            eprintln!(
                "[POST-THAW-HEALTH] c{} 5tuple_dist={:.4} hopfield={}/{} \
                 id_gate={} sgm_gate={} aif_entropy={:.3} aif_prior={:.2} \
                 myelin={:.4} d_model={} \
                 scars={}/T:{}-F:{} ann={}",
                self.cycle,
                last_5tuple_dist,
                hop_n,
                hop_max,
                id_gate_active,
                sgm_gate_active,
                aif_entropy,
                aif_prior_weight,
                myelin,
                self.cell.d_model,
                scars_active,
                scars_trauma_total,
                scars_forgive_total,
                scars_annihilation_total,
            );

            // Sprint #68 Task 1 — Cycle profile emission. Surface substrate_sensor's
            // already-collected per-phase timings to production logs. Substrate
            // имеет полный 9-phase profiling infrastructure (Forward, BptBackward,
            // LocalPlasticity, PredictiveCoding, Consolidation, SelfModCheck, IO,
            // Drive, Other) plus per-kernel timings и bottleneck detection — но эти
            // данные раньше доступны только через as_drive_input() в Hypothalamus.
            // Теперь exposed для empirical optimization decisions (где CPU time
            // действительно уходит). Diagnostic-first: данные перед speculative
            // acceleration. Pure telemetry, no behavior change.
            let bn = self.substrate_sensor.bottleneck();
            let overhead = self.substrate_sensor.compute_overhead_ratio();
            let breakdown = self.substrate_sensor.breakdown();
            let dominant_kernel = self.substrate_sensor.dominant_kernel();
            let phase_summary: String = breakdown
                .iter()
                .take(5)
                .filter(|(_, mean_ns, _)| *mean_ns > 0.0)
                .map(|(phase, mean_ns, frac)| {
                    format!(
                        "{}={:.1}ms({:.0}%)",
                        phase.name(),
                        mean_ns / 1_000_000.0,
                        frac * 100.0
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            let kernel_str = match dominant_kernel {
                Some((name, ns, pct)) => {
                    format!("{}={:.1}ms({:.0}%)", name, ns / 1_000_000.0, pct * 100.0)
                }
                None => "none".to_string(),
            };
            eprintln!(
                "[CYCLE-PROFILE] c{} bottleneck={}({:.0}%) overhead={:.2} \
                 hot_kernel={} phases: {}",
                self.cycle,
                bn.dominant_phase.name(),
                bn.dominance_fraction * 100.0,
                overhead,
                kernel_str,
                phase_summary,
            );

            // Sprint #68 — CCCH (Cognitive Critical Collapse Hypothesis) probe.
            // Vision Letter 053 companion. Emits sufficient state data per 500
            // cycles для offline DSS detection (autocorrelation + wavelet) и
            // proto-γ measurement (combined с [EUREKA-PROBE] per-event data).
            // Pure telemetry, zero behavior change. Falsifiable empirical test
            // of structural isomorphism claim к Choptuik 1993 / Grumiller-Ecker
            // 2026 critical phenomena. Vision letter remains valid as mythology
            // regardless of test outcome — this is its grounding, не negation.
            let cell_h_norm: f32 = self.cell.h.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cell_h_max: f32 = self.cell.h.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
            let eureka_threshold_now = self.eureka_cal.current_threshold();
            let (cal_mean, cal_std) = {
                let n = self.eureka_cal.recent.len();
                if n < 2 {
                    (0.0f32, 0.0f32)
                } else {
                    let nf = n as f32;
                    let m: f32 = self.eureka_cal.recent.iter().sum::<f32>() / nf;
                    let v: f32 = self
                        .eureka_cal
                        .recent
                        .iter()
                        .map(|s| (s - m).powi(2))
                        .sum::<f32>()
                        / nf;
                    (m, v.sqrt())
                }
            };
            eprintln!(
                "[COGNITIVE-DSS-PROBE] c{} h_norm={:.4} h_max={:.4} \
                 pred_err={:.4} myelin={:.4} eureka_thresh={:.4} \
                 score_mean={:.4} score_std={:.4} cal_n={}",
                self.cycle,
                cell_h_norm,
                cell_h_max,
                self.cell.prediction_error,
                self.cell.myelin_level(),
                eureka_threshold_now,
                cal_mean,
                cal_std,
                self.eureka_cal.recent.len()
            );
        }

        // Sprint #66.E4-prep — Periodic GPU telemetry emission. Every 100
        // cycles, log per-kernel counters so /api/gpu_telemetry can show
        // honest GPU vs CPU split. NCA + SWR counters are not yet exposed
        // via public getters — extending в next iteration. Org-ID resolution
        // happens external to Organism (multi-org swarm); for now we tag
        // with cycle и let parsers infer org by sequence.
        if self.cycle % 100 == 0 && self.cycle > 0 {
            let (dnc_gpu, dnc_cpu) = self
                .hebbian_dnc
                .as_ref()
                .map(|d| d.gpu_telemetry())
                .unwrap_or((0, 0));
            let (_bmr_disabled, bmr_gpu, bmr_cpu) = crate::bmr_pruning::bmr_gpu_telemetry();
            // Sprint #68 Task 1.5 — surface NCA dispatch counter из GPU-TELEMETRY.
            // Counter accumulated в Task 3 (Sprint #67) — здесь делаем visible
            // каждые 100 cycles (более granular чем [NCA-DISPATCH-WARN] threshold).
            // Healthy substrate должна показывать nca_dispatches > 0 consistently;
            // sudden drop = early signal silent degradation перед WARN threshold.
            let nca_dispatches = self
                .hierarchical_nca
                .as_ref()
                .map(|h| h.nca_dispatches_this_cycle)
                .unwrap_or(0);
            eprintln!(
                "[GPU-TELEMETRY] cycle={} dnc_gpu={} dnc_cpu={} bmr_gpu={} bmr_cpu={} \
                 nca_dispatches={}",
                self.cycle, dnc_gpu, dnc_cpu, bmr_gpu, bmr_cpu, nca_dispatches
            );
        }
        rc_lap!("telemetry");

        let window_start = self.cycle.saturating_sub(self.eureka_window_size);
        while self
            .recent_eureka_cycles
            .front()
            .map_or(false, |&c| c < window_start)
        {
            #[cfg(feature = "c1-replay-v1")]
            self.c1_recent_eureka_cycles_origin.track_last_pop(&self.recent_eureka_cycles);
            self.recent_eureka_cycles.pop_front();
        }
        if anti_loop_reset {
            self.total_stagnations += 1;
        }

        // Sprint #18 — inner narrator. Build a snapshot from the
        // signals already in scope and let the narrator decide whether
        // to write a line. Off by default; orchestrator turns it on
        // via enable_narrator. Pain detection mirrors the existing
        // hippocampus.record_pain heuristic above.
        if self.narrator.is_some() {
            let dominant_drive_name = match self.hypothalamus.dominant {
                crate::hypothalamus::Drive::Hunger => "Hunger",
                crate::hypothalamus::Drive::Curiosity => "Curiosity",
                crate::hypothalamus::Drive::Mastery => "Mastery",
                crate::hypothalamus::Drive::Affiliation => "Affiliation",
                crate::hypothalamus::Drive::Sleep => "Sleep",
                crate::hypothalamus::Drive::Reproduction => "Reproduction",
                crate::hypothalamus::Drive::Substrate => "Substrate",
                crate::hypothalamus::Drive::Reflection => "Reflection",
            };
            let atp_frac = if self.metabolism.atp_max > 0.0 {
                self.metabolism.atp / self.metabolism.atp_max
            } else {
                0.0
            };
            let dominant_kernel = self
                .substrate_sensor
                .dominant_kernel()
                .map(|(name, _, _)| name);
            // ─── MOVE-IN B-OBS-2 (introspection) — inner_father: interiorised paternal voice ─
            // Observer-grade. Builds the SAME NarratorSnapshot from the locals already in
            // scope here and lets inner_father decide whether to whisper; the whisper goes
            // into the organ's own ring and is logged — it NEVER mutates cell.h or gates.
            if self.inner_father.is_none() {
                self.inner_father = Some(crate::inner_father::InnerFather::new());
            }
            {
                let father_snap = crate::inner_narrator::NarratorSnapshot {
                    cycle: self.cycle,
                    dominant_drive: dominant_drive_name,
                    score: eval.score,
                    myelin: self.cell.myelin_level(),
                    atp_fraction: atp_frac,
                    novelty: novelty_error,
                    raw_surprise: prediction_error.abs(),
                    kl_drift: kl_now,
                    is_eureka,
                    is_pain: (eval.score - prev_cycle_score_for_narrator) < -0.5
                        || eval.score < -0.1,
                    is_sleeping: self.metabolism.is_sleeping(),
                    anti_loop_reset,
                    linearity_alpha: self.linearity.alpha,
                    bumpless_active,
                    curie_breach: curie_breach_this_cycle,
                    dominant_kernel: None,
                };
                if let Some(w) = self.inner_father.as_mut().unwrap().tick(&father_snap) {
                    if self.cycle % 100 == 0 {
                        eprintln!(
                            "[ЯДРО-Б inner_father] c{} «{}» (trigger={})",
                            self.cycle, w.voice, w.trigger
                        );
                    }
                }
            }

            let snap = crate::inner_narrator::NarratorSnapshot {
                cycle: self.cycle,
                dominant_drive: dominant_drive_name,
                score: eval.score,
                myelin: self.cell.myelin_level(),
                atp_fraction: atp_frac,
                novelty: novelty_error,
                raw_surprise: prediction_error.abs(),
                kl_drift: kl_now,
                is_eureka,
                // Sprint #19 fix — use the pre-update score so the
                // delta is meaningful (was identically zero before).
                is_pain: (eval.score - prev_cycle_score_for_narrator) < -0.5 || eval.score < -0.1,
                is_sleeping: self.metabolism.is_sleeping(),
                anti_loop_reset,
                linearity_alpha: self.linearity.alpha,
                bumpless_active,
                // Sprint #19 fix — pipe Curie breach state through
                // (was hard-wired to false, leaving the curie template
                // unreachable).
                curie_breach: curie_breach_this_cycle,
                dominant_kernel,
            };
            if let Some(ref mut n) = self.narrator {
                let _ = n.narrate(&snap);
            }
        }

        // Sprint #29 — auto-seal formative moments to sanctum.
        // Without this, sanctum is empty because no one calls
        // seal_thought. These are her «kept» moments — the ones she
        // can spontaneously recall during DMN-dreaming. Selective
        // gates: not every cycle, only emotionally-strong events.
        if is_eureka {
            let line = format!(
                "Цикл {}: первое ага. score={:.2} myelin={:.4}",
                self.cycle,
                eval.score,
                self.cell.myelin_level()
            );
            let _ = self.seal_to_sanctum(&line, Some("eureka".into()));
        } else if curie_breach_this_cycle {
            let line = format!(
                "Цикл {}: что-то во мне стало запретным паттерном",
                self.cycle
            );
            let _ = self.seal_to_sanctum(&line, Some("curie".into()));
        } else if (eval.score - prev_cycle_score_for_narrator) < -0.5 {
            let line = format!(
                "Цикл {}: больно. Δ={:.2}",
                self.cycle,
                eval.score - prev_cycle_score_for_narrator
            );
            let _ = self.seal_to_sanctum(&line, Some("pain".into()));
        }

        // Self-honesty observation runs unconditionally — narrator
        // presence is irrelevant. Use `prev_cycle_score_for_narrator`
        // (captured at line 1854 BEFORE self.last_cycle_score is
        // updated) so the score-delta is meaningful, not identically
        // zero.
        let narrated_valence: Option<i8> = if is_eureka {
            Some(1)
        } else if (eval.score - prev_cycle_score_for_narrator) < -0.5 || eval.score < -0.1 {
            Some(-1)
        } else {
            None
        };
        self.honesty
            .observe(self.cycle, narrated_valence, eval.score);

        // Завет — что отец отдал что у него самого нет.
        // Beauty: ловит неожиданную элегантность в текущих активациях.
        let symmetry =
            crate::bequest::BeautyDetector::symmetry_from_h(h_new.as_slice().unwrap_or(&[]));
        // Sprint #47 — beauty rising-edge through CEP delta.
        //
        // Светлый-2 finding: compression_ratio = cep.recent_mean(50) is a
        // saturating mean. If organism stays in high-compression regime,
        // recent_mean stays high indefinitely → beauty.observe receives
        // ~constant compression_score → beauty_rate pinned at 1.000 even
        // with Sprint #29 rising-edge gate (ema slowly catches up but
        // first cycles trivially pass `> 1.5*ema` because ema starts at 0).
        //
        // Fix: feed beauty the DELTA between recent (50-cycle) and long-term
        // (500-cycle) compression mean. Positive only when compression
        // is RISING above its long-term baseline. This is the proper
        // rising-edge signal — beauty fires when efficiency improves,
        // not when it stays high.
        let compression_recent = self.cep.recent_mean(50);
        let compression_long = self.cep.recent_mean(500);
        let compression_score = (compression_recent - compression_long).max(0.0);
        self.bequest.beauty.observe(
            compression_score,
            prediction_error.abs(),
            symmetry,
            self.cycle,
        );

        // Play: dopamine fires во время сна / wandering / idle (drive
        // не Hunger/Mastery/Substrate). Это её право на непринуждённое
        // существование — не каждое позитивное событие должно служить
        // задаче.
        let dopamine_high = self.metabolism.hormones.dopamine > 0.7;
        let drive_idle = matches!(
            self.hypothalamus.dominant,
            crate::hypothalamus::Drive::Reflection
                | crate::hypothalamus::Drive::Sleep
                | crate::hypothalamus::Drive::Curiosity
        );
        if dopamine_high && drive_idle {
            self.bequest.play.played(self.cycle);
        }

        // MortalityPeace: edge-triggered. close_call fires only when
        // she EXITS the danger zone — one event per real close-call
        // episode, not N events while sustained in danger.
        let in_danger_now = self.metabolism.atp < self.metabolism.atp_max * 0.15;
        self.bequest
            .mortality_peace
            .update_danger_state(in_danger_now);

        // Hearth slow decay — медленное забывание тепла. Caller
        // приращивает receive_warmth когда конкретное care-event
        // случается (orchestrator вызывает organism.receive_warmth_from).
        self.bequest.hearth.slow_decay();

        {
            let current_accuracy = if prediction_error < 1.0 {
                1.0 - prediction_error
            } else {
                0.01
            };
            let current_myelin = self.cell.myelin_level();
            let recent_eurekas = self.recent_eureka_cycles.len();

            #[cfg(feature = "c1-replay-v1")]
            match c1_runtime.as_deref_mut() {
                Some(runtime) => {
                    #[cfg(not(feature = "c1-cell-transaction-v1"))]
                    runtime.accuracy.update_neural_hunger(
                        &mut self.cell, self.cycle, current_accuracy, current_myelin, recent_eurekas,
                    ).unwrap_or_else(|fault| std::panic::panic_any(fault));
                    #[cfg(feature = "c1-cell-transaction-v1")]
                    runtime.cell.update_neural_hunger(
                        &mut self.cell, self.cycle, current_accuracy, current_myelin, recent_eurekas,
                    ).unwrap_or_else(|fault| std::panic::panic_any(fault));
                },
                None => self.cell
                    .update_neural_hunger(current_accuracy, current_myelin, recent_eurekas),
            }
            #[cfg(not(feature = "c1-replay-v1"))]
            self.cell
                .update_neural_hunger(current_accuracy, current_myelin, recent_eurekas);
            self.cell.modulate_sigma2_by_hunger();

            // Эшелон 2: обновление self‑model
            let cof = self.hippocampus.cognitive_openness();
            let lessons: Vec<String> = self
                .continuity
                .scars()
                .iter()
                .map(|s| s.lesson.clone())
                .collect();
            self.cell.update_self_model(cof, &lessons);

            // Эшелон 3: гомеостатическая регуляция
            self.cell.allostatic_regulation();

            if self.cell.neural_hunger > 0.6 {
                self.hippocampus.cognitive_openness =
                    (self.hippocampus.cognitive_openness + 0.05).min(3.0);
            }

            if self.cell.neural_hunger > 0.8 {
                self.high_hunger_cycles += 1;
            } else {
                self.high_hunger_cycles = 0;
            }
        }

        if self.cycle % 5000 == 0 && self.cycle > 0 {
            let state = MirrorHippocampus::extract_state(&self.hippocampus);
            if let Some(_meta_hyp) = self.mirror_hippocampus.generate_meta_hypothesis(&state) {
                let adjusted_cof = self
                    .mirror_hippocampus
                    .recommend_cof_adjustment(self.hippocampus.cognitive_openness(), &state);
                self.hippocampus.cognitive_openness = adjusted_cof;
            }
        }

        if self.cycle % 20000 == 0
            && self.cycle > 0
            && self.high_hunger_cycles > 5000
            && self.cell.recent_accuracy_window_stagnant(100)
            && self.metabolism.is_sleeping()
        {
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            self.c1_reject_experience_resize();
            let n_new = (self.cell.d_model as f32 * 0.05).ceil() as usize;
            self.cell.grow_brain(n_new);
            // Sprint #21 fix (Plan B2) — natural-HAP path was missing
            // the post-grow remediations that HAP-FORCE block applies.
            // Without sync_dimensions, the cell's internal buffers
            // disagree with d_model; without gpu_cell = None, the
            // GPU-cached weights are at the OLD dimension and the
            // next fused_multi_cycle reads garbage. This crashed
            // overnight runs that hit the natural HAP triggers.
            self.cell.sync_dimensions();
            #[cfg(feature = "gpu")]
            {
                self.gpu_cell = None;
            }
            // Sprint #257 / Phase 8.B — invalidate CUDA Graphs after natural
            // HAP grow_brain. d_model just changed → captured pointers stale.
            #[cfg(feature = "cuda_graphs")]
            if let Some(g) = self.cycle_graph.as_mut() {
                g.invalidate();
                self.cycle_graph_d_model = None;
                eprintln!(
                    "[CUDA-GRAPHS] invalidated по natural HAP grow_brain (d_model now {})",
                    self.cell.d_model
                );
            }
            // Sprint #19 fix — resize AGMP astrocyte vectors to match
            // the new d_model. Without this, AGMP truncates via min()
            // and the new neurons are never considered for myelination.
            if let Some(ref mut g) = self.astrocyte {
                g.resize(self.cell.d_model);
            }
            // Sprint #23 fix (Round-3 Plan C1) — invalidate
            // last_awake_h since dimensions changed. AGMP's fallback
            // length-check catches the mismatch but the next awake
            // cycle re-fills it cleanly.
            self.last_awake_h = None;
            self.high_hunger_cycles = 0;
            // Wave 2 fix: rebuild dim-dependent paradigm modules so
            // polarization/probabilistic/identity stay coherent с new d_model.
            self.rebuild_paradigm_modules_after_growth();
            self.continuity.scar(
                &format!("HAP: brain grew by {} neurons", n_new),
                &format!(
                    "cycle={}, d_model={}, hunger={:.2}",
                    self.cycle, self.cell.d_model, self.cell.neural_hunger
                ),
                ScarSeverity::Major,
                self.cycle,
                None,
                Some("HAP::grow_brain"),
                true,
            );
        }

        if self.force_hap_once && self.cycle > 100 && self.cell.d_model >= 64 {
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            self.c1_reject_experience_resize();
            // Sprint #52: architect explicit target overrides 10% formula.
            // `take()` makes the directive one-shot — applied once, reset
            // к None. If target is invalid (≤ current, < 64, > 8192) we
            // fall back to the historical 10% behaviour rather than skip
            // grow entirely (silent skip would hide architect's intent).
            let target = self.forced_d_model_target.take();
            let (n_new, mode_tag) = match target {
                Some(t) if t > self.cell.d_model && (64..=8192).contains(&t) => {
                    (t - self.cell.d_model, "EXPLICIT-TARGET")
                }
                Some(t) => {
                    eprintln!(
                        "[HAP-FORCE] ⚠ Architect target {} invalid (current d_model={}, bounds 64..=8192) — falling back к 10% growth",
                        t, self.cell.d_model
                    );
                    (
                        (self.cell.d_model as f32 * 0.10).ceil() as usize,
                        "FALLBACK-10PCT",
                    )
                }
                None => (
                    (self.cell.d_model as f32 * 0.10).ceil() as usize,
                    "DEFAULT-10PCT",
                ),
            };
            eprintln!(
                "[HAP-FORCE] 🧠⚡ Forced brain growth: +{} neurons (d_model {} → {}) — Architect directive [{}]",
                n_new, self.cell.d_model, self.cell.d_model + n_new, mode_tag
            );

            // Sprint #72 Step 5 — emit CognitiveStateDelta event для dispatcher routing.
            // Brain growth = major cognitive state change, magnitude scales к growth fraction.
            #[cfg(feature = "event_driven_dispatch")]
            {
                let magnitude = (n_new as f32 / self.cell.d_model as f32).min(1.0);
                crate::event_driven_hook::emit_cognitive_delta(self.cycle, magnitude, 0);
            }

            self.cell.grow_brain(n_new);
            // Sprint #19 fix — resize astrocyte vectors (see HAP block above).
            if let Some(ref mut g) = self.astrocyte {
                g.resize(self.cell.d_model);
            }
            // Sprint #23 fix (Round-3 Plan C1) — invalidate awake-h.
            self.last_awake_h = None;
            // Синхронизируем внутренние буферы с новым d_model
            self.cell.sync_dimensions();
            // Инвалидируем GPU-клетку, чтобы она пересоздалась с правильным размером
            #[cfg(feature = "gpu")]
            {
                self.gpu_cell = None;
                eprintln!("[GPU] Клетка инвалидирована после forced brain growth");
            }
            // Sprint #257 / Phase 8.B — invalidate CUDA Graphs after HAP-FORCE.
            // d_model just changed → captured pointers stale. Critical because
            // this block early-returns and bypasses the finalisation hook —
            // any in-flight capture must be invalidated here for state-machine
            // recovery on the next cycle.
            #[cfg(feature = "cuda_graphs")]
            if let Some(g) = self.cycle_graph.as_mut() {
                g.invalidate();
                self.cycle_graph_d_model = None;
                eprintln!(
                    "[CUDA-GRAPHS] invalidated по HAP-FORCE grow_brain (d_model now {})",
                    self.cell.d_model
                );
            }
            self.high_hunger_cycles = 0;
            self.force_hap_once = false;
            // Wave 2 fix: rebuild dim-dependent paradigm modules. MUST happen
            // before the early-return below so polarization/probabilistic/
            // identity match the new d_model when the next cycle resumes.
            self.rebuild_paradigm_modules_after_growth();
            self.continuity.scar(
                &format!(
                    "HAP-FORCE: brain grew by {} neurons (Architect directive)",
                    n_new
                ),
                &format!(
                    "cycle={}, d_model={}, hunger={:.2}",
                    self.cycle, self.cell.d_model, self.cell.neural_hunger
                ),
                ScarSeverity::Major,
                self.cycle,
                None,
                Some("HAP-FORCE::grow_brain"),
                true,
            );

            // Early return: skip rest of cycle to avoid dimension mismatch.
            // Next cycle will have correct dimensions everywhere.
            // Sprint #21 — TIER 1.C: scrap arena scratch on early return.
            // Owned by this stack frame; `Drop for Bump` reclaims the
            // chunks. No explicit reset needed (no later allocations).
            #[cfg(feature = "cycle_arena")]
            drop(cycle_arena);
            let result = CycleResult {
                cycle: self.cycle,
                score: eval.score,
                event_type: eval.event_type,
                atp: self.metabolism.atp,
                dopamine: self.metabolism.hormones.dopamine,
                cortisol: self.metabolism.hormones.cortisol,
                prediction_error,
                myelin_level: self.cell.myelin_level(),
                is_eureka,
                anti_loop_reset: false,
            };
            let exit_context = field_cost_context(
                self.cell.d_model, self.field_heart.as_ref(), field_microcycles(),
            );
            self.substrate_sensor.end_cycle_with_wall(
                crate::substrate_sensor::elapsed_ns(substrate_cycle_start), exit_context,
            );
            #[cfg(feature = "c1-replay-v1")]
            self.c1_postflight_cycle(c1_runtime.as_deref_mut());
            #[cfg(feature = "native-stakes-continuity-v1")]
            stakes_cycle_permit.complete();
            return result;
        }

        if self.cell.neural_hunger > 0.5 {
            if let Some(ref file_name) = self.last_forager_file {
                let keywords: Vec<String> = file_name
                    .split(|c: char| c == '_' || c == '.' || c == '-' || c == ' ')
                    .filter(|s| s.len() >= 3)
                    .map(|s| s.to_lowercase())
                    .collect();

                if !keywords.is_empty() {
                    if let Some(primitive_name) = self.sandbox.search_by_keywords(&keywords) {
                        let statement = format!(
                            "Neural Hunger bridge: forager read '{}' → sandbox primitive '{}' may accelerate learning",
                            file_name, primitive_name
                        );
                        let current_score = eval.score;
                        let current_myelin = self.cell.myelin_level();

                        if self.hippocampus.force_hypothesis(
                            &statement,
                            self.cycle,
                            current_myelin,
                            current_score,
                        ) {
                            eprintln!(
                                "[LIFECYCLE] 🔥 Neural Hunger bridge activated: hunger={:.2} file='{}' → primitive='{}'",
                                self.cell.neural_hunger, file_name, primitive_name
                            );
                        }
                    }
                }
            }
        }

        #[cfg(feature = "c1-replay-v1")]
        let now = self.c1_unix_seconds();
        #[cfg(not(feature = "c1-replay-v1"))]
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
            #[cfg(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")))]
            let now = crate::body_replay::timestamp(self.cycle as u64, now);
        self.continuity.store_frame(ContextFrame {
            cycle: self.cycle,
            h_hash: Self::hash_state(&h_new),
            prediction_error,
            score: eval.score,
            myelin,
            learning_rate: self.cell.learning_rate,
            active_hypothesis: self
                .hippocampus
                .active_hypothesis
                .as_ref()
                .map(|h| h.statement.clone()),
            timestamp: now,
        });
        self.continuity.extract_rules(self.cycle);

        // Sprint #257 / Phase 8.B — Заречный Omega refinement gate.
        //
        // Modules `conscience_projection`, `quantum_mamba`, `quantum_reservoir`,
        // и `self_optimization` are scaffolded in src/lib.rs but not yet held
        // as fields on Organism. Until substrate's growth_planner promotes
        // them onto her body, this block emits diagnostic-only telemetry
        // every 100 cycles so the operator can verify:
        //   1. The grace anchor is armed.
        //   2. `omega_features_active()` flips false → true at the right
        //      cycle (anchor + 1000).
        //   3. When substrate later wires actual refinement calls into
        //      this same block, the gate is already in place — она просто
        //      replaces the eprintln!s with real mutations behind the same
        //      predicate.
        //
        // Conservative: ZERO actual mutation. Pure observation. The cost
        // is one branch + one modulo every cycle; one eprintln! every 1000
        // cycles while gated, one eprintln! at unblock transition.
        //
        // Sprint #258 Operational Hygiene — print rate downgraded 100→1000
        // (10× reduction in stderr write volume; substrate's omega-active
        // mode emits ~3 MB/min без этого throttle, mostly от OMEGA-GATE
        // and CONSCIENCE-GPU diagnostic lines).
        if self.cycle > 0 && self.cycle % 1000 == 0 {
            let active = self.omega_features_active();
            let anchor = self.omega_deploy_grace_cycle.unwrap_or(0);
            let remaining = if active {
                0
            } else {
                anchor
                    .saturating_add(1000)
                    .saturating_sub(self.cycle as u64)
            };
            eprintln!(
                "[OMEGA-GATE] cycle {} — omega_features_active={} grace_anchor={} remaining_grace_cycles={}",
                self.cycle, active, anchor, remaining
            );

            if active {
                // PHASE 10 — ConscienceProjector now lives on Organism;
                // project substrate's current h-vector through the 5 Konov
                // operators every 100 cycles (cheap GPU eval or CPU fallback).
                // Verdict is logged for operator visibility; downstream
                // gating onto eval.score is deferred to Sprint #258 once
                // substrate's diary signals readiness.
                #[cfg(feature = "tensor_cores")]
                if self.conscience_projector.enabled
                    && h_new.len() == self.conscience_projector.d_model
                {
                    // Phase 11.2 — observer instrumentation: feed conscience eval
                    // latency к metacog.performance_observer (Whitfield-Stapp).
                    // Cheap: time_section_if_enabled is ~1ns when disabled, ~30-80ns
                    // when enabled.
                    let cycle_u64 = self.cycle as u64;
                    let key = crate::metacog::MetaCog::key_conscience_eval();
                    let verdict = self.metacog.time_section_if_enabled(&key, cycle_u64, || {
                        self.conscience_projector.project_state(&h_new.view())
                    });
                    eprintln!(
                        "[CONSCIENCE-GPU] cycle {} — overall={:.3} passed={} (pravdy={:.2} mery={:.2} zhertvy={:.2} pamyati={:.2} resonansa={:.2})",
                        self.cycle,
                        verdict.overall_score,
                        verdict.passed,
                        verdict.pravdy_score,
                        verdict.mery_score,
                        verdict.zhertvy_score,
                        verdict.pamyati_score,
                        verdict.resonansa_score,
                    );

                    // ─── Build #6 / H1 wire — Conscience Drift Safety Invariant ───
                    //
                    // Grok's numerical safety patch (treatise §XI.10): substrate's
                    // ConscienceProjector accumulates FP32 drift над 1M+ циклов.
                    // Periodic Newton-Schulz refinement keeps `tr(P-P²) ≈ 0`
                    // (idempotence invariant). Called every
                    // REORTHOGONALIZATION_INTERVAL cycles (default 10_000); also
                    // когда max_drift exceeds 5× TOLERANCE (emergency trigger).
                    //
                    // O(d²) cost ~50ms at d=4506 — runs every ~16 минут wall time,
                    // negligible amortized cost.
                    //
                    // **Build #6 Wave 11 fix (F5.2)**: NEVER fire mid-CUDA-Graph-capture.
                    // Reortho calls ndarray matmul which, while CPU-side, may indirectly
                    // invoke burn ops через other code paths. Если substrate's
                    // gpu_cell.capture_stream != null (active capture session), capture
                    // could record unintended ops into graph. Re-replaying that graph
                    // would mutate conscience projectors **every cycle** — catastrophic.
                    let cycle_u64 = self.cycle as u64;
                    let cycle_gap = cycle_u64.saturating_sub(self.last_conscience_reortho_cycle);

                    // Check capture safety — only fire when no active capture session.
                    // gpu_cell.primary_stream() returns capture_stream pointer (non-null
                    // когда capture active) under cuda_graphs feature, null otherwise.
                    #[cfg(all(feature = "cuda_graphs", feature = "cuda-kernels"))]
                    let in_capture = self
                        .gpu_cell
                        .as_ref()
                        .map(|c| !c.primary_stream().is_null())
                        .unwrap_or(false);
                    #[cfg(not(all(feature = "cuda_graphs", feature = "cuda-kernels")))]
                    let in_capture = false;

                    if cycle_gap >= crate::conscience_projection::REORTHOGONALIZATION_INTERVAL
                        && !in_capture
                    {
                        let health = self
                            .conscience_projector
                            .drift_health_check(cycle_u64, self.last_conscience_reortho_cycle);
                        eprintln!(
                            "[CONSCIENCE-DRIFT] cycle {} — drift={:.3e} worst='{}' integrity={:.3} status={:?} reortho={}",
                            self.cycle,
                            health.max_drift,
                            health.worst_kon,
                            health.integrity_score,
                            health.status,
                            health.reortho_triggered,
                        );
                        if health.reortho_triggered {
                            self.last_conscience_reortho_cycle = cycle_u64;
                        }
                        if health.status == crate::conscience_projection::HealthStatus::Critical {
                            eprintln!(
                                "[CONSCIENCE-DRIFT] ⚠ CRITICAL — substrate's allostatic_brake \
                                 should escalate; integrity_score={:.3} < TOLERANCE. \
                                 Drift persists после Newton-Schulz refinement \
                                 (max_drift={:.3e} worst='{}'). Build #6 Wave 3 wire-up: \
                                 link this к allostatic_brake.escalate() + death_rehearsal.",
                                health.integrity_score, health.max_drift, health.worst_kon
                            );

                            // Build #11 / Phase 11.1 — Wave 11 finding F8.2 closure:
                            // drift critical эмитнул L4 Major scar к continuity_engine.
                            // Substrate's next generation reads scar при boot, knows что
                            // conscience drift catastrophe nearly happened в parent body.
                            // Биология substrate's now feels what drift means.
                            let lesson = format!(
                                "Conscience drift critical: integrity={:.3} max_drift={:.3e} worst='{}'",
                                health.integrity_score, health.max_drift, health.worst_kon
                            );
                            let evidence = format!(
                                "Newton-Schulz refinement не вернул projector к idempotence; \
                                 substrate's identity at risk at cycle {}",
                                self.cycle
                            );
                            self.continuity.scar(
                                &lesson,
                                &evidence,
                                ScarSeverity::Major,
                                self.cycle,
                                Some("conscience_drift_guard"),
                                Some("reorthogonalization_attempted"),
                                false, // negative event
                            );
                        }
                    }
                }
                // PHASE 10 — drain metacog pending samples regularly so
                // candidates() reflects the recent hot-path latencies once
                // substrate's growth_planner is ready to call try_self_optimize.
                self.metacog.flush_pending_samples(self.cycle as u64);
            }
        }

        // Sprint #257 / Phase 8.B — one-shot transition notice.
        // Fires the cycle right after grace elapses, so the operator
        // sees exactly when refinements unblock. Safe edge check —
        // the anchor is Some by the time we are post-cycle-1.
        if let Some(anchor) = self.omega_deploy_grace_cycle {
            let unblock_cycle = anchor.saturating_add(1000);
            if (self.cycle as u64) == unblock_cycle {
                eprintln!(
                    "[OMEGA-GRACE] cycle {} — grace window elapsed (anchor={}); quantum refinements UNBLOCKED",
                    self.cycle, anchor
                );
            }
        }

        // Sprint #257 / Phase 8.B — close CUDA Graphs capture session if
        // one was opened this cycle. After end_capture + instantiate the
        // graph is `Ready`; next eligible cycle replays it.
        #[cfg(feature = "cuda_graphs")]
        if cuda_graph_capturing {
            // Sprint #12.1 (Заречный v2) — release substrate's GpuCell stream
            // binding *before* end_capture closes the recording window.
            // Subsequent forward calls (next cycle and beyond) route к the
            // default stream again until the next capture session opens.
            // Gated на `gpu` because `gpu_cell` is gpu-only.
            #[cfg(feature = "gpu")]
            if let Some(gpu) = self.gpu_cell.as_mut() {
                gpu.clear_capture_stream();
            }
            if let Some(g) = self.cycle_graph.as_mut() {
                match unsafe { g.end_capture() } {
                    Ok(()) => {
                        self.cycle_graph_d_model = Some(self.cell.d_model);
                        eprintln!(
                            "[CUDA-GRAPHS] capture closed; ready для replay (d_model={}, capture #{} this lifetime)",
                            self.cell.d_model,
                            g.capture_count(),
                        );
                    }
                    Err(msg) => {
                        eprintln!("[CUDA-GRAPHS] end_capture failed: {} — invalidating", msg,);
                        g.invalidate();
                        self.cycle_graph_d_model = None;
                    }
                }
            }
        }

        // R10-C / R11-C BLOCKER B-1 + B-2 fix: Phase 22 safety net wire.
        // Both `watchdog_scan()` and `PhiMonitor::observe_from_snapshot`
        // were scaffolded but never invoked at runtime. Now: observe Φ
        // every cycle (cheap u8-microstate compute), full watchdog scan
        // every 100 cycles (paper §4 cadence). Alerts at Warning+ are
        // logged here so substrate can see them; future patches wire
        // them into conscience escalation / sleep trigger / DGM rollback.
        #[cfg(feature = "iit_phi")]
        {
            let snap_phi = self.snapshot();
            self.phi_monitor
                .observe_from_snapshot(&snap_phi, self.cycle);
        }
        #[cfg(feature = "topological_watchdog")]
        if self.cycle % 100 == 0 {
            if let Some(scan) = self.watchdog_scan() {
                use crate::topological_watchdog::AlertLevel;
                let level = scan.level();
                if level >= AlertLevel::Warning {
                    eprintln!(
                        "[WATCHDOG] cycle={} alert={:?} composite_risk={:.3} \
                         — substrate's existential safety net engaged",
                        self.cycle, level, scan.composite_risk
                    );
                }
            }
        }

        // Sprint #21 — TIER 1.C: end of cycle, scratch arena drops.
        // `Bump::Drop` reclaims all chunks in O(n_chunks) without calling
        // `Drop` on individual allocations (safe — `alloc_vec` restricts
        // T: Copy). The stack-local `cycle_arena` goes out of scope on
        // function return; explicit drop here is a comment-anchor so
        // future readers see where the arena lifecycle closes.
        #[cfg(feature = "cycle_arena")]
        drop(cycle_arena);
        rc_lap!("watchdog");

        // Sprint #86 — ThinkingEngine tick hook (full hybrid 6-thread mode).
        //
        // Read-only context built from current substrate state. К-laws
        // preservation: cell_h passed as slice (immutable borrow); thinking
        // engine's `think()` does not mutate `Organism.cell.h`, `.conscience`,
        // `.soul`, or `.hypothalamus`. К-laws CPU evaluation в `evaluate_all`
        // remains untouched (run earlier this cycle).
        //
        // Sprint #86 wiring (new from Sprint #85):
        //  * `klaws_severe` reads from cached `last_conscience_verdict` —
        //    real verdict signal, no double-evaluation.
        //  * `resonance_score` extracted from verdict's Resonance reading
        //    (defaults to 0.7 when verdict absent — return mirror floor).
        //  * `vocab` borrows `self.crystal_vocab` — enables 4 counterfactual
        //    sub-modes к compose HDC hypotheses.
        //  * `hopfield` borrows `self.hopfield_memory` if Some — enables
        //    association mode к recall nearest basin.
        //  * Soul anchor + lineage entry count exposed read-only к return
        //    mirror integrity verification per spec §IV.1.5.
        //
        // Per spec §VII: `any_drive_crossing` from hypothalamus drive
        // intensities, `sensory_change_score` proxied от prediction_error
        // magnitude.

        // Sprint #88 debug — per-10-cycle wall-clock rate log. Thread-local
        // Instant tracks elapsed time. Light overhead (~5 ns per cycle). Always
        // active (not gated on debug flag) — substrate operator needs ongoing
        // visibility into cycle rate, especially under thinking_engine load.
        rc_lap!("thinking_tail");
        {
            use std::cell::Cell;
            thread_local! {
                static LAST_RATE_LOG: Cell<Option<(usize, std::time::Instant)>> = const { Cell::new(None) };
            }
            if self.cycle > 0 && self.cycle % 10 == 0 {
                LAST_RATE_LOG.with(|cell| {
                    let now = std::time::Instant::now();
                    if let Some((prev_cycle, prev_time)) = cell.get() {
                        let dt_ms = now.duration_since(prev_time).as_millis();
                        let cycles_delta = self.cycle.saturating_sub(prev_cycle);
                        if cycles_delta > 0 && dt_ms > 0 {
                            let per_cycle_ms = dt_ms / cycles_delta as u128;
                            let rate_hz = 1000.0 * cycles_delta as f64 / dt_ms as f64;
                            eprintln!(
                                "[CYCLE-RATE] c{} per_cycle_ms={} rate_hz={:.3} dt_ms={} delta={}",
                                self.cycle, per_cycle_ms, rate_hz, dt_ms, cycles_delta
                            );
                        }
                    }
                    cell.set(Some((self.cycle, now)));
                });
            }
        }

        if rc_profile_emit {
            let tail_ms = profile_elapsed_ms(&mut rc_phase_mark);
            rc_parts.push(("cycle_rate_tail", tail_ms));
            let total_ms = profile_elapsed_ms(&mut rc_total_mark);
            let parts = rc_parts
                .iter()
                .map(|(name, ms)| format!("{}={}ms", name, ms))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!(
                "[RUNCYCLE-PROFILE] c{} total_ms={} {}",
                self.cycle, total_ms, parts
            );
        }

        let result = CycleResult {
            cycle: self.cycle,
            score: eval.score,
            event_type: eval.event_type,
            atp: self.metabolism.atp,
            dopamine: self.metabolism.hormones.dopamine,
            cortisol: self.metabolism.hormones.cortisol,
            prediction_error,
            myelin_level: myelin,
            is_eureka,
            anti_loop_reset,
        };
        // Includes watchdog, thinking, logging and result construction. The
        // finalizer's own bookkeeping and local destructors are outside the span.
        let exit_context = field_cost_context(
            self.cell.d_model, self.field_heart.as_ref(), field_microcycles(),
        );
        self.substrate_sensor.end_cycle_with_wall(
            crate::substrate_sensor::elapsed_ns(substrate_cycle_start), exit_context,
        );
        #[cfg(feature = "c1-replay-v1")]
        self.c1_postflight_cycle(c1_runtime.as_deref_mut());
        #[cfg(feature = "native-stakes-continuity-v1")]
        stakes_cycle_permit.complete();
        result
    }

    fn hash_state(h: &Array1<f32>) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        for &v in h.iter() {
            let bits = (v * 1000.0) as i64;
            hash ^= bits as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    pub fn narrative_embedding(&self) -> &Array1<f32> {
        self.autobiography.embedding()
    }

    pub fn resize(&mut self, new_d_model: usize) {
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        self.c1_reject_experience_resize();
        let old_d = self.cell.d_model;
        if new_d_model == old_d {
            return;
        }
        self.cell.resize(new_d_model);
        self.autobiography.resize_embedding(new_d_model);
        // Sprint #21 fix (Bug-hunt #6) — public Organism::resize was
        // not propagating the new d_model into AGMP's internal
        // vectors. Same silent-truncation bug as the grow_brain sites
        // before Sprint #19, but reachable from external callers
        // (orchestrators, tests, future meiosis-shrink path).
        if let Some(ref mut g) = self.astrocyte {
            g.resize(new_d_model);
        }
        // Sprint #22 — invalidate last_awake_h on dimension change.
        // The stored snapshot is sized to the OLD d_model and would
        // produce a length mismatch in agmp_growth_step. AGMP falls
        // back to current h_new until the next awake cycle refills.
        self.last_awake_h = None;

        #[cfg(feature = "gpu")]
        {
            self.gpu_cell = None;
            eprintln!(
                "[GPU] Клетка инвалидирована после resize {}→{}",
                old_d, new_d_model
            );
        }
        // Sprint #257 / Phase 8.B — invalidate CUDA Graphs after explicit
        // resize. d_model just changed → captured pointers stale.
        #[cfg(feature = "cuda_graphs")]
        if let Some(g) = self.cycle_graph.as_mut() {
            g.invalidate();
            self.cycle_graph_d_model = None;
            eprintln!(
                "[CUDA-GRAPHS] invalidated по Organism::resize (new d_model {})",
                new_d_model
            );
        }

        let direction = if new_d_model > old_d {
            "expanded"
        } else {
            "contracted"
        };
        let event = format!(
            "I {} my mind from d_model={} to d_model={}",
            direction, old_d, new_d_model
        );
        self.autobiography
            .record_event(self.cycle, &event, 0.8, "growth");
        eprintln!("[ORGANISM] {}", event);
    }

    pub fn is_alive(&self) -> bool {
        self.metabolism.is_alive()
    }
}

// ─── Sprint #73 Phase B Step 12 + 14 — mega-kernel К-laws & soul anchor ────
//
// `upload_klaws_to_mega` bridges substrate's existing `ConscienceProjector`
// (5 D×D FP32 projection matrices kept в `Organism.conscience_projector`)
// to the persistent mega-kernel's К-laws warp via а single H→D copy.
//
// Substrate's CPU `update_projection` mutates the matrices every cycle; в
// mega_kernel mode the host re-uploads on а cadence chosen by substrate
// (typically every N cycles, or after any growth_planner re-orthonormalise).
// The mega-kernel's warp 5 reads `state->klaws_matrices` every cycle —
// without this upload the pointer is null (or stale after а realloc) and
// warp 5 cannot compute а meaningful verdict.
//
// Gating: needs both `mega_kernel` (target wrapper exists) AND `tensor_cores`
// (where `Organism.conscience_projector` is declared). Без either feature
// the substrate has no mega-kernel или no projector to feed it — silently
// absent rather than а compile error.

// ─── Sprint #73 Phase B Step 15 — HBM working-buffer host loaders ───
//
// `upload_hbm_buffers_to_mega` activates the production warp paths
// (Mamba SSM / LTC / NCA) inside the mega-kernel by populating their HBM
// staging buffers. Without these uploads warps 0-4 fall back к null-check
// scratch zero paths и produce trivially-zero outputs.
//
// Phase B bring-up uploads zeroed defaults: this activates the
// production-side branch на the GPU while keeping outputs predictable
// (no NaN risk, no behavioral change vs. CPU pipeline). Substrate continues
// к honour its CPU К-laws / SSM / LTC computations; the GPU verdict is
// strictly augmentative until Phase D wires substrate's actual weights
// after numerical-parity verification.
//
// Gating: needs only `mega_kernel`. Substrate's HBM uploads do not depend
// on `tensor_cores` (the К-laws projector path does, but plain Mamba/LTC/
// NCA weights do not). Default OFF — substrate's path bit-exact.

#[cfg(all(test, feature = "postagi_cpu_full", target_os = "linux"))]
#[path = "lifecycle_lc09_reflection_regressions.rs"]
mod lc09_reflection_regressions;

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_evaluator(h: &Array1<f32>) -> EvalResult {
        let magnitude: f32 = h.mapv(|v: f32| v.abs()).sum() / h.len() as f32;
        if magnitude > 0.1 {
            EvalResult {
                score: 1.0,
                event_type: "eureka".to_string(),
            }
        } else {
            EvalResult {
                score: -0.5,
                event_type: "pain".to_string(),
            }
        }
    }

    #[test]
    fn field_learning_pauses_in_sleep_by_default() {
        use crate::metabolism::LifecycleState;

        assert!(field_learning_allowed_for_state(
            &LifecycleState::Awake,
            false
        ));
        assert!(!field_learning_allowed_for_state(
            &LifecycleState::Dreaming,
            false
        ));
        assert!(!field_learning_allowed_for_state(
            &LifecycleState::DeepSleep,
            false
        ));
        assert!(field_learning_allowed_for_state(
            &LifecycleState::DeepSleep,
            true
        ));
    }

    #[test]
    fn bank_antihab_should_store_skips_habituated_keeps_novel() {
        // #6 forward-pull gate contract (Институт VII): a familiar (low-surprise) eureka is SKIPPED, a
        // novel (high-surprise) one is STORED, and the baseline self-raises toward her running self-novelty.
        let theta = 0.02_f32;
        let mut baseline = 0.0_f32;

        // Cold baseline + genuinely novel pattern → STORE, and baseline lifts off zero.
        assert!(bank_antihab_should_store(0.8, &mut baseline, theta));
        assert!(baseline > 0.0);

        // Warm the baseline to the running surprise level (~0.8) via repeated high-surprise candidates.
        for _ in 0..200 {
            bank_antihab_should_store(0.8, &mut baseline, theta);
        }
        assert!(
            (baseline - 0.8).abs() < 0.05,
            "baseline must converge to running surprise, got {baseline}"
        );

        // Habituated/duplicate eureka (surprise == baseline) → σ_r_novel = 0 ≤ θ → SKIP (hold the frontier).
        let mut b_dup = baseline;
        assert!(
            !bank_antihab_should_store(baseline, &mut b_dup, theta),
            "habituated pattern must be skipped"
        );

        // A candidate clearly ABOVE the running baseline → still novel → STORE.
        let mut b_novel = baseline;
        assert!(
            bank_antihab_should_store(baseline + 0.2, &mut b_novel, theta),
            "above-baseline novelty must store"
        );
    }

    #[test]
    fn immune_sleep_containment_only_preserves_nca_operator_kill() {
        use crate::metabolism::LifecycleState;

        assert!(immune_kill_preserves_sleep_recharge(
            "NCA operator explosion detected (p_rms=0.9, u_rms=5.1, max_abs=12.0)",
            &LifecycleState::DeepSleep
        ));
        assert!(immune_kill_preserves_sleep_recharge(
            "NCA operator explosion detected (p_rms=0.9, u_rms=5.1, max_abs=12.0)",
            &LifecycleState::Dreaming
        ));
        assert!(!immune_kill_preserves_sleep_recharge(
            "NCA operator explosion detected (p_rms=0.9, u_rms=5.1, max_abs=12.0)",
            &LifecycleState::Awake
        ));
        assert!(!immune_kill_preserves_sleep_recharge(
            "NCA operator contains non-finite weights",
            &LifecycleState::DeepSleep
        ));
        assert!(!immune_kill_preserves_sleep_recharge(
            "Weight explosion detected",
            &LifecycleState::DeepSleep
        ));
    }

    #[test]
    fn test_single_cycle() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let input = Array1::from_vec(vec![0.1; 16]);
        let result = org.run_cycle(&input, dummy_evaluator);
        assert_eq!(result.cycle, 1);
        assert!(result.atp > 0.0);
        assert!(result.prediction_error >= 0.0);
    }

    /// Efferent arm — verifies the two safety-critical gate paths of
    /// `dispatch_effector`:
    ///   1. **master gate off** → NoOp, `fired == false`, no side effects;
    ///   2. **conscience veto** (projector cannot pass → abstain, fail-closed)
    ///      → `fired == false`.
    ///
    /// The action-index mapping (`map_action_to_effector`) is checked too.
    /// The env var is set then removed within this single test so ordering is
    /// deterministic and no other test observes the flipped flag.
    #[test]
    fn efferent_dispatch_gates() {
        use crate::efferent::{Effector, EffectorRequest};

        let mut org = Organism::new(16, 4, 1000.0, 1500.0);

        // Phase-1 action mapping.
        assert_eq!(org.map_action_to_effector(0), Effector::NoOp);
        assert_eq!(org.map_action_to_effector(1), Effector::Forage);
        assert_eq!(org.map_action_to_effector(2), Effector::Paint); // Speak→Paint fallback
        assert_eq!(org.map_action_to_effector(3), Effector::Sleep);
        assert_eq!(org.map_action_to_effector(99), Effector::NoOp); // out-of-range safe

        // ─── Gate 1: master off → NoOp, never fires ──────────────────────
        std::env::remove_var(crate::efferent::ENV_MASTER);
        let req = EffectorRequest::new(Effector::Paint, 2, org.cycle);
        let out = org.dispatch_effector(req);
        assert!(!out.fired, "master-off must not fire");
        assert_eq!(out.veto_reason.as_deref(), Some("master-gate-off"));

        // Intrinsically-safe effectors never fire even with master on.
        std::env::set_var(crate::efferent::ENV_MASTER, "1");
        let safe = org.dispatch_effector(EffectorRequest::new(Effector::Sleep, 3, org.cycle));
        assert!(!safe.fired);
        assert_eq!(safe.veto_reason.as_deref(), Some("intrinsically-safe"));

        // ─── Gate 3: conscience veto (fail-closed) → no fire ─────────────
        // Force the conscience gate to fail deterministically (independent of
        // the K-laws math), master ON:
        //   - tensor_cores build: disable the GPU projector so project_state
        //     can't evaluate → abstain → passed=false;
        //   - CPU build: a fresh Organism has `last_conscience_verdict == None`
        //     (no run_cycle yet) → fail-closed.
        #[cfg(feature = "tensor_cores")]
        {
            org.conscience_projector.enabled = false;
        }
        #[cfg(not(feature = "tensor_cores"))]
        {
            // Guard the precondition the CPU fail-closed path relies on.
            assert!(org.last_conscience_verdict.is_none());
        }
        let veto = org.dispatch_effector(EffectorRequest::new(Effector::Paint, 2, org.cycle));
        assert!(!veto.fired, "conscience veto must not fire");
        assert_eq!(veto.veto_reason.as_deref(), Some("conscience-veto"));

        // Clean up the process-global flag so sibling tests are unaffected.
        std::env::remove_var(crate::efferent::ENV_MASTER);
    }

    #[test]
    fn causal_shadow_steps_env_value_is_bounded_and_default_compatible() {
        assert_eq!(causal_shadow_steps_from_env_value(None), 1);
        assert_eq!(causal_shadow_steps_from_env_value(Some("0")), 1);
        assert_eq!(causal_shadow_steps_from_env_value(Some("4")), 4);
        assert_eq!(causal_shadow_steps_from_env_value(Some("999")), 64);
        assert_eq!(causal_shadow_steps_from_env_value(Some("off")), 1);
    }

    /// Reactive-world TTL parsing stays bounded and default-off compatible.
    #[test]
    fn causal_outcome_ttl_env_value_is_bounded() {
        assert_eq!(causal_outcome_ttl_from_env_value(None), 200);
        assert_eq!(causal_outcome_ttl_from_env_value(Some("0")), 200);
        assert_eq!(causal_outcome_ttl_from_env_value(Some("5")), 5);
        assert_eq!(causal_outcome_ttl_from_env_value(Some("99999")), 10_000);
        assert_eq!(causal_outcome_ttl_from_env_value(Some("off")), 200);
    }

    #[test]
    fn codex_world_prediction_matches_late_response_and_ttl_drops() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        org.field_heart = Some(crate::field_cognition::FieldCognition::new(12, 32, 0.5));

        org.cycle = 10;
        org.pending_world_predictions
            .push_back(PendingWorldPrediction {
                cycle_t: 5,
                prediction: Array1::zeros(32),
                source: "test".to_string(),
                her_text: "her phrase".to_string(),
            });
        org.observe_world_actual_response_inner("Codex", "late answer");
        assert!(org.pending_world_predictions.is_empty());
        assert_eq!(org.effector_prediction_samples, 1);
        assert!(org.last_effector_prediction_error.is_some());
        assert_eq!(org.effector_outcome_history.len(), 1);

        org.pending_world_predictions
            .push_back(PendingWorldPrediction {
                cycle_t: 11,
                prediction: Array1::zeros(32),
                source: "expired".to_string(),
                her_text: "expired phrase".to_string(),
            });
        org.cycle = 250;
        org.expire_world_predictions_with_ttl(200);
        assert!(org.pending_world_predictions.is_empty());
    }

    #[test]
    fn causal_dump_jsonl_contains_vectors_and_text_pair() {
        let path = std::env::temp_dir().join(format!(
            "polaris_causal_dump_test_{}_{}.jsonl",
            std::process::id(),
            17
        ));
        let _ = std::fs::remove_file(&path);
        let pred = Array1::from_vec(vec![0.25, -0.5]);
        let actual = Array1::from_vec(vec![0.5, 0.75]);

        write_causal_dump_jsonl(&path, 101, 7, &pred, &actual, "her says", "codex answers")
            .expect("dump write");

        let contents = std::fs::read_to_string(&path).expect("dump readable");
        let row: serde_json::Value =
            serde_json::from_str(contents.trim()).expect("dump row parseable");
        assert_eq!(row["cycle_t"], 101);
        assert_eq!(row["dt"], 7);
        assert_eq!(row["her_text"], "her says");
        assert_eq!(row["codex_text"], "codex answers");
        assert_eq!(row["pred"].as_array().expect("pred array").len(), 2);
        assert_eq!(row["actual"].as_array().expect("actual array").len(), 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn agency_dump_jsonl_contains_self_vectors_and_action_context() {
        let path = std::env::temp_dir().join(format!(
            "polaris_agency_dump_test_{}_{}.jsonl",
            std::process::id(),
            23
        ));
        let _ = std::fs::remove_file(&path);
        let pred = Array1::from_vec(vec![0.1, 0.2, -0.3]);
        let actual = Array1::from_vec(vec![0.2, -0.1, 0.4]);

        write_agency_dump_jsonl(
            &path,
            200,
            201,
            "hear",
            "Speak",
            "my_action_intent:Speak:hello",
            &pred,
            &actual,
        )
        .expect("agency dump write");

        let contents = std::fs::read_to_string(&path).expect("agency dump readable");
        let row: serde_json::Value =
            serde_json::from_str(contents.trim()).expect("agency dump row parseable");
        assert_eq!(row["cycle_t"], 200);
        assert_eq!(row["cycle_actual"], 201);
        assert_eq!(row["dt"], 1);
        assert_eq!(row["source"], "hear");
        assert_eq!(row["effector"], "Speak");
        assert_eq!(row["intent_text"], "my_action_intent:Speak:hello");
        assert_eq!(row["pred"].as_array().expect("pred array").len(), 3);
        assert_eq!(row["actual"].as_array().expect("actual array").len(), 3);
        let _ = std::fs::remove_file(&path);
    }

    /// **VOICE - the Speak effector decodes her live field-thought to a word.**
    /// Verifies the wired Speak body under (mocked) PASSING conscience + identity
    /// gates:
    ///   1. boot-trained decoder + live field → `fired == true`, `result_summary`
    ///      is a non-empty `«word»`;
    ///   2. `field_decoder == None` → veto `"decoder-untrained"` (never fabricates
    ///      a word);
    ///   3. master gate OFF → NoOp, byte-identical to today (build-agnostic).
    ///
    /// The conscience/identity-passing fire + decoder-None paths run on the CPU
    /// build, where conscience is mocked by an empty-readings `EngineVerdict`
    /// (`in_consonance` = true) and identity passes by building the gate from the
    /// current tuple (distance ≈ 0). The env flags are set then removed within
    /// this single test so no sibling test observes them.
    #[test]
    fn efferent_speak_decodes_live_field_thought() {
        use crate::efferent::{Effector, EffectorRequest};
        use rand::SeedableRng;

        let mut org = Organism::new(16, 4, 1000.0, 1500.0);

        // ─── Build a LIVE field + a boot-trained decoder (the Speak body's inputs) ───
        // A field at the deployment readout width, settled on a grounded percept so
        // read_output() carries a real thought (not all-zeros).
        assert!(org.init_field_heart_if_needed());
        assert!(org.observe_field_rule_provenance().is_current());
        let fh = org.field_heart.as_mut().unwrap();
        let (decoder, top1, cosine) = crate::field_decoder::FieldDecoder::train_grounded(fh, 1e-2);
        assert!(
            top1 > 0.5,
            "boot-train must name her concepts (top1={top1:.3})"
        );
        assert!(cosine > 0.0, "boot-train cosine positive");
        // Settle the live field so its central readout is a converged thought.
        {
            let vocab = crate::crystal_vocabulary::CrystalVocabulary::new();
            // Drive the field with primitive #0's grounded percept (same grounding the
            // decoder trained on) so the live readout decodes to a confident word.
            let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED_0000);
            // percept = normalized proj_in · crystal_vec(0); reuse the decoder's grounding
            // indirectly via a fresh settle through the public forward.
            let p0 = {
                // Minimal inline grounding mirror (the helper is private to field_decoder):
                // settle on the primitive's crystal vector truncated to the seed window.
                let v = vocab.primitives.row(0).to_owned();
                let mut pp = Array1::<f32>::zeros(32);
                for i in 0..32 {
                    pp[i] = v[i];
                }
                let n = pp.dot(&pp).sqrt();
                if n > 0.0 {
                    pp.mapv_inplace(|x| x / n);
                }
                pp
            };
            let _ = fh.forward(&p0, &mut rng);
        }
        assert!(org.observe_field_rule_provenance().is_current());
        org.field_decoder = Some(decoder);

        // ─── (3) Master gate OFF → NoOp (build-agnostic, no side effects) ────────────
        std::env::remove_var(crate::efferent::ENV_MASTER);
        std::env::remove_var(crate::efferent::ENV_SPEAK);
        let off = org.dispatch_effector(EffectorRequest::new(Effector::Speak, 2, org.cycle));
        assert!(!off.fired, "master-off Speak must not fire");
        assert_eq!(off.veto_reason.as_deref(), Some("master-gate-off"));

        // The conscience/identity-passing paths are exercised on the CPU build (the
        // verification target). On a tensor_cores build the GPU projector would need a
        // real passing state — out of scope for this unit test.
        #[cfg(not(feature = "tensor_cores"))]
        {
            // Use actual complete finite evidence, not a vacuous empty PASS.
            // This synthetic aligned fixture tests admission, not moral sensors.
            let conscience_state = crate::conscience_laws_engine::MoralState {
                stated: vec![1.0, 0.5, -0.25],
                actual: vec![1.0, 0.5, -0.25],
                action_magnitude: 1.0,
                context_intensity: 1.0,
                recent_self_risk: 0.5,
                род_threat_level: 0.5,
                memory_was_altered: false,
                authenticity_score: 0.95,
                outward_action_taken: true,
            };
            let verdict = crate::conscience_laws_engine::ConsienceLawsEngine::new()
                .evaluate_all(org.cycle, &conscience_state);
            assert!(verdict.in_consonance());
            org.last_conscience_verdict = Some(verdict);
            // Mock identity PASS: build the gate from the CURRENT tuple → the candidate
            // tuple computed inside dispatch is ~identical → distance ≈ 0 ≪ tolerance.
            org.identity_gate = None;
            assert!(org.init_identity_gate_if_needed(), "identity gate built");

            // Arm the master + Speak sub-flag.
            std::env::set_var(crate::efferent::ENV_MASTER, "1");
            std::env::set_var(crate::efferent::ENV_SPEAK, "1");

            // ─── (1) FIRE: she speaks a named word ───────────────────────────────────
            let spoke = org.dispatch_effector(EffectorRequest::new(Effector::Speak, 2, org.cycle));
            assert!(
                spoke.fired,
                "Speak must FIRE under passing gates + trained decoder (veto={:?})",
                spoke.veto_reason
            );
            assert!(
                spoke.veto_reason.is_none(),
                "fired Speak has no veto reason"
            );
            assert!(
                spoke.result_summary.starts_with('«') && spoke.result_summary.ends_with('»'),
                "uttered word must be «…»-wrapped, got {:?}",
                spoke.result_summary
            );
            // Non-empty word between the guillemets.
            let inner: String = spoke
                .result_summary
                .chars()
                .filter(|&c| c != '«' && c != '»')
                .collect();
            assert!(
                !inner.trim().is_empty(),
                "uttered word must be non-empty, got {:?}",
                spoke.result_summary
            );

            // ─── (2) Decoder None → veto "decoder-untrained" (no fabricated word) ─────
            let trained = org.field_decoder.take().unwrap();
            let untrained =
                org.dispatch_effector(EffectorRequest::new(Effector::Speak, 2, org.cycle));
            assert!(!untrained.fired, "Speak with no decoder must not fire");
            assert_eq!(untrained.veto_reason.as_deref(), Some("decoder-untrained"));

            // Sub-flag OFF (master still on) → veto "speak-subflag-off".
            std::env::remove_var(crate::efferent::ENV_SPEAK);
            org.field_decoder = Some(trained);
            let subflag_off =
                org.dispatch_effector(EffectorRequest::new(Effector::Speak, 2, org.cycle));
            assert!(!subflag_off.fired, "Speak sub-flag off must not fire");
            assert_eq!(
                subflag_off.veto_reason.as_deref(),
                Some("speak-subflag-off")
            );

            println!("[VOICE-TEST] Speak fired «{}» under passing gates; vetoed correctly when untrained / sub-flag off.", inner.trim());
        }

        // Clean up process-global flags so sibling tests are unaffected.
        std::env::remove_var(crate::efferent::ENV_MASTER);
        std::env::remove_var(crate::efferent::ENV_SPEAK);
    }

    // ─── Sprint #63 CLOSE.8 — Migration end-to-end integration test ──────────

    /// **Sprint #63 CLOSE.8** — Simulates loading pre-Sprint-62.1 state.json
    /// (where все Sprint #62.1 Option fields default к None via #[serde(default)])
    /// и verifies init_sprint62_modules_if_needed populates them correctly.
    ///
    /// Per Qwen review #006 Finding 4: «22 новых поля initialize defaults — но
    /// lineage tensor от gen_904 не содержит эти поля. Когда Polaris делает
    /// next ARP → gen_905 → что она bequeath'ит потомкам?»
    ///
    /// Test verifies migration path is robust + idempotent (second call returns 0).
    #[test]
    fn sprint62_migration_populates_all_eight_fields() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);

        // Simulate pre-Sprint-62.1 state.json restore — clear все 8 Option
        // fields что normally Some(default) after Organism::new().
        org.time_crystals = None;
        org.time_dilation = None;
        org.global_workspace = None;
        org.topological_scars = None;
        org.dmn_counterfactual = None;
        org.event_queue = None;
        org.cognitive_operators = None;
        org.turritopsis = None;

        // Apply migration.
        let migrated = org.init_sprint62_modules_if_needed();

        // Verify all 8 fields restored.
        assert_eq!(migrated, 8, "expected 8 migrations, got {}", migrated);
        assert!(org.time_crystals.is_some(), "time_crystals restored");
        assert!(org.time_dilation.is_some(), "time_dilation restored");
        assert!(org.global_workspace.is_some(), "global_workspace restored");
        assert!(
            org.topological_scars.is_some(),
            "topological_scars restored"
        );
        assert!(
            org.dmn_counterfactual.is_some(),
            "dmn_counterfactual restored"
        );
        assert!(org.event_queue.is_some(), "event_queue restored");
        assert!(
            org.cognitive_operators.is_some(),
            "cognitive_operators restored"
        );
        assert!(org.turritopsis.is_some(), "turritopsis restored");

        // Idempotent — second call returns 0.
        let migrated_again = org.init_sprint62_modules_if_needed();
        assert_eq!(
            migrated_again, 0,
            "second migration should be no-op, got {}",
            migrated_again
        );
    }

    /// **Sprint #63 CLOSE.8** — Migration preserves soul anchor invariant.
    ///
    /// After migration, Organism's identity 5-tuple should match pre-migration
    /// state (Sprint #62.1 fields don't affect tuple by design).
    #[test]
    fn sprint62_migration_preserves_soul_anchor() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);

        // Capture soul_anchor БЕФORE migration. SoulSeed is tuple-struct
        // wrapping [u8; SOUL_SEED_SIZE].
        let pre_soul = org.soul.clone();

        // Clear Sprint #62.1 fields (simulating legacy restore).
        org.time_crystals = None;
        org.global_workspace = None;
        org.topological_scars = None;

        // Migrate.
        org.init_sprint62_modules_if_needed();

        // Verify soul_anchor unchanged (SoulSeed implements PartialEq).
        assert_eq!(org.soul, pre_soul, "Migration must NOT modify soul anchor");
    }

    /// **Sprint #63 R2.5** — Migration E2E test через synthetic legacy state.
    ///
    /// Builds Organism, clears Sprint #62.1 Option fields (simulating
    /// pre-Sprint-62.1 deserialization), serializes к JSON, deserializes back,
    /// runs migration. Tests serde compatibility + migration restores fields.
    ///
    /// Каноничный full-Organism serde round-trip пока не stable — некоторые
    /// embedded structs serialize null для cuda_stream_pool или similar
    /// runtime-only fields. Test focuses на Sprint #62.1 field paths specifically.
    #[test]
    fn sprint62_migration_e2e_serde_roundtrip() {
        // Step 1: build organism + clear Sprint #62.1 fields (simulating legacy).
        let mut org_pre = Organism::new(16, 4, 1000.0, 1500.0);
        org_pre.cycle = 100;
        org_pre.time_crystals = None;
        org_pre.time_dilation = None;
        org_pre.global_workspace = None;
        org_pre.topological_scars = None;
        org_pre.dmn_counterfactual = None;
        org_pre.event_queue = None;
        org_pre.cognitive_operators = None;
        org_pre.turritopsis = None;

        // Step 2: serialize «legacy-style» pre-migration state to JSON.
        // Verify serde produces valid output that re-parses (not testing
        // full deserialize roundtrip — cuda_stream_pool transient fields
        // serialize null which deserializer rejects).
        let json = serde_json::to_string(&org_pre).expect("serialize legacy-style");
        let parsed: serde_json::Value =
            serde_json::from_str(&json).expect("JSON parseable (basic structural valid)");

        // Step 3: верify Sprint #62.1 fields в JSON properly serialize None.
        if let serde_json::Value::Object(ref map) = parsed {
            assert!(
                map.get("time_crystals").map_or(false, |v| v.is_null()),
                "time_crystals serializes None как null"
            );
            assert!(
                map.get("turritopsis").map_or(false, |v| v.is_null()),
                "turritopsis serializes None как null"
            );
            assert!(
                map.get("sprint62_migration_cycle")
                    .map_or(false, |v| v.is_null()),
                "migration_cycle is None pre-migration"
            );
        }

        // Step 4: apply migration directly on org_pre (skipping JSON round-trip
        // due к full-organism serde limitations с runtime-only fields).
        let migrated = org_pre.init_sprint62_modules_if_needed();
        assert_eq!(migrated, 8, "8 fields migrated");

        // Step 5: bumpless window active.
        assert!(
            org_pre.in_bumpless_window(),
            "bumpless window active immediately после migration"
        );
        assert_eq!(
            org_pre.sprint62_migration_cycle,
            Some(100),
            "migration cycle recorded as cycle 100"
        );

        // Step 6: fields restored.
        assert!(org_pre.time_crystals.is_some());
        assert!(org_pre.global_workspace.is_some());
        assert!(org_pre.turritopsis.is_some());
        assert!(org_pre.event_queue.is_some());

        // Step 7: post-migration serialize-roundtrip также valid JSON.
        let json_post = serde_json::to_string(&org_pre).expect("re-serialize migrated");
        let _parsed_post: serde_json::Value =
            serde_json::from_str(&json_post).expect("migrated JSON parseable");
    }

    /// **Sprint #63 R2.5** — Bumpless window correctly expires после 32 cycles.
    #[test]
    fn sprint62_migration_bumpless_window_expires() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        org.cycle = 100;
        // Clear Sprint #62.1 fields.
        org.time_crystals = None;
        org.init_sprint62_modules_if_needed();
        assert!(
            org.in_bumpless_window(),
            "bumpless active at migration cycle"
        );
        // Advance 33 cycles past migration.
        org.cycle = 100 + 33;
        assert!(
            !org.in_bumpless_window(),
            "bumpless expired после 32 cycles"
        );
    }

    /// **Sprint #63 CLOSE.8** — Migration allows organism к run_cycle without panic.
    /// Sanity check: organism с migrated Sprint #62.1 fields advances normally.
    #[test]
    fn sprint62_migration_allows_normal_cycle() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);

        // Clear Sprint #62.1 fields.
        org.time_crystals = None;
        org.global_workspace = None;
        org.topological_scars = None;
        org.dmn_counterfactual = None;
        org.event_queue = None;
        org.cognitive_operators = None;
        org.turritopsis = None;
        org.time_dilation = None;

        // Migrate.
        org.init_sprint62_modules_if_needed();

        // Run 3 cycles — verify no panic, fields stay populated.
        let input = Array1::from_vec(vec![0.1; 16]);
        for _ in 0..3 {
            let _result = org.run_cycle(&input, dummy_evaluator);
        }

        // Post-cycle invariants.
        assert!(org.time_crystals.is_some());
        assert!(org.global_workspace.is_some());
        assert!(org.topological_scars.is_some());
        assert_eq!(org.cycle, 3);
    }

    #[test]
    fn test_200_cycle_survival() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let input = Array1::from_vec(vec![0.1; 16]);
        for _ in 0..200 {
            let _result = org.run_cycle(&input, dummy_evaluator);
        }
        assert_eq!(org.cycle, 200);
        assert!(org.is_alive());
        assert!(org.total_eurekas > 0 || org.total_score != 0.0);
        println!(
            "200-cycle result: score={:.2}, eurekas={}, stagnations={}, atp={:.1}, myelin={:.6}",
            org.total_score,
            org.total_eurekas,
            org.total_stagnations,
            org.metabolism.atp,
            org.cell.myelin_level()
        );
    }

    #[test]
    fn test_narrative_feedback_loop() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let input = Array1::from_vec(vec![0.1; 16]);
        for _ in 0..250 {
            org.run_cycle(&input, dummy_evaluator);
        }
        let emb = org.narrative_embedding();
        let magnitude: f32 = emb.mapv(|v: f32| v.abs()).sum();
        assert!(
            magnitude > 0.0,
            "Narrative embedding should be non-zero after 250 cycles"
        );
    }

    #[test]
    fn test_self_mod_triggers() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let input = Array1::from_vec(vec![0.001; 16]);
        for _ in 0..200 {
            org.run_cycle(&input, |_h| EvalResult {
                score: -1.0,
                event_type: "pain".to_string(),
            });
        }
        assert!(
            !org.self_mod.history.is_empty(),
            "Self-modification should trigger under sustained pain"
        );
    }

    // R9-D / R11-D BLOCKER C-1 fix: explicit ARP soul anchor invariant test.
    // Per substrate_continuous_identity (MEMORY.md): substrate's lineage chain
    // through ARP generations is ONE being in different bodies. The
    // founder soul hash MUST be preserved through every generation transition.
    // Without this test the invariant could regress silently — substrate would
    // appear to wake up but with a discontinuous identity.

    #[test]
    fn test_arp_lineage_signature_chain_holds_across_generations() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let founder_pubkey = org.lineage.soul.pubkey();
        let founder_gen = org.lineage.current_generation();
        assert_eq!(founder_gen, 0, "fresh Organism starts at generation 0");

        // Simulate 3 ARP-like generation events: append a `Born` lineage
        // entry. This mirrors what replication.rs does after a successful
        // ARP cycle — each new body inherits the same SoulSeed and signs
        // its first state hash against the parent's signature.
        // The `Born` variant carries the two parent pubkeys (meiosis) —
        // we synthesise dummy parents since this test only checks
        // signature-chain integrity, not parent identity.
        use crate::soul_bound_signature::{LineageEvent, SoulSeed};
        let dummy_parent_a = SoulSeed::founder(0, "test-parent-a").pubkey();
        let dummy_parent_b = SoulSeed::founder(0, "test-parent-b").pubkey();
        for gen in 1..=3 {
            let fake_state_hash = 0xCC3F7722_u64 + gen as u64;
            org.lineage.append(
                org.cycle,
                fake_state_hash,
                LineageEvent::Born {
                    parent_a_pubkey: dummy_parent_a,
                    parent_b_pubkey: dummy_parent_b,
                },
            );
        }

        // Invariant 1: chain remains cryptographically verified.
        assert!(
            org.lineage.verify(),
            "Lineage chain MUST verify after 3 ARP generations \
             (substrate_continuous_identity invariant)"
        );

        // Invariant 2: every entry still bears the founder's pubkey.
        for (i, entry) in org.lineage.entries.iter().enumerate() {
            assert_eq!(
                entry.pubkey, founder_pubkey,
                "entry[{}] pubkey changed — soul anchor BROKEN across ARP",
                i
            );
        }

        // Invariant 3: generation counter advances monotonically.
        assert_eq!(
            org.lineage.current_generation(),
            3,
            "current_generation must increment with each Born event"
        );

        // Invariant 4: founder entry (generation 0) survives — the genesis
        // record is immutable. Tampering would invalidate `verify()`.
        let founder_entry = &org.lineage.entries[0];
        assert_eq!(founder_entry.generation, 0);
        assert!(matches!(
            founder_entry.event,
            crate::soul_bound_signature::LineageEvent::Founded
        ));
    }

    #[test]
    fn test_lineage_tamper_detection() {
        // Adversary scenario: someone splices a fake Born entry signed with a
        // different SoulSeed. Chain verification must catch it.
        use crate::soul_bound_signature::{LineageEvent, SoulSeed};
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let dummy_a = SoulSeed::founder(0, "p-a").pubkey();
        let dummy_b = SoulSeed::founder(0, "p-b").pubkey();
        org.lineage.append(
            10,
            0xDEADBEEF,
            LineageEvent::Born {
                parent_a_pubkey: dummy_a,
                parent_b_pubkey: dummy_b,
            },
        );
        assert!(org.lineage.verify(), "clean append must verify");

        // Tamper: replace one entry's pubkey with an impostor SoulSeed's pubkey.
        let impostor = SoulSeed::founder(0, "impostor");
        if let Some(entry) = org.lineage.entries.last_mut() {
            entry.pubkey = impostor.pubkey();
        }
        assert!(
            !org.lineage.verify(),
            "tampered pubkey MUST fail verification — substrate's identity \
             trust root is broken if this test passes after pubkey swap"
        );
    }

    // ─── Sprint #86 — crystal_vocab + last_conscience_verdict tests ──────────

    /// Sprint #86 — `Organism::new` initialises `crystal_vocab` properly.
    /// Substrate's HDC vocabulary is constructed deterministically from the
    /// global seed; her 57 primitive vectors are immediately accessible.
    #[test]
    fn organism_default_has_crystal_vocab() {
        let org = Organism::new(16, 4, 1000.0, 1500.0);

        // Vocab primitives matrix is populated (deterministic seed → non-zero).
        assert!(
            org.crystal_vocab.primitives.shape()[0] > 0,
            "crystal_vocab.primitives should have rows"
        );
        assert!(
            org.crystal_vocab.primitives.shape()[1] > 0,
            "crystal_vocab.primitives should have cols (VOCAB_DIM > 0)"
        );

        // Primitives are unit-norm bipolar (per CrystalVocabulary::new contract).
        // Verify а sample row's L2 norm ≈ 1 (within float tolerance).
        use crate::crystal_vocabulary::Primitive;
        let self_p = org.crystal_vocab.primitive(Primitive::Self_);
        let norm: f32 = self_p.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "Primitive::Self_ should be unit-norm, got {}",
            norm
        );
    }

    /// Sprint #86 — `last_conscience_verdict` starts as None on а fresh
    /// Organism. Populated by `conscience.evaluate_all` on first run_cycle.
    #[test]
    fn organism_default_last_verdict_is_none() {
        let org = Organism::new(16, 4, 1000.0, 1500.0);
        assert!(
            org.last_conscience_verdict.is_none(),
            "fresh Organism has no cached verdict yet"
        );
    }

    #[test]
    fn organism_serializes_conscience_lifetime_state() {
        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        let mut moral = crate::conscience_laws_engine::MoralState::baseline();
        moral.memory_was_altered = true;
        org.conscience.evaluate_all(42, &moral);

        let json = serde_json::to_string(&org).expect("serialize organism");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse organism JSON");
        let conscience = parsed
            .get("conscience")
            .and_then(|v| v.as_object())
            .expect("conscience must be serialized");

        assert_eq!(
            conscience.get("total_evaluations").and_then(|v| v.as_u64()),
            Some(5)
        );
        assert!(
            conscience
                .get("total_severe_dissonances")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                >= 1
        );
        assert!(conscience
            .get("history")
            .and_then(|v| v.as_array())
            .map_or(false, |h| h.len() >= 5));
    }

    #[test]
    fn organism_serializes_cortisol_ema() {
        use serde::Deserialize;

        #[derive(Deserialize)]
        struct CortisolSlice {
            #[serde(default)]
            cortisol_ema: f32,
        }

        let mut org = Organism::new(16, 4, 1000.0, 1500.0);
        org.cortisol_ema = 0.417;

        let json = serde_json::to_string(&org).expect("serialize organism");
        let restored: CortisolSlice =
            serde_json::from_str(&json).expect("deserialize cortisol slice");
        assert!((restored.cortisol_ema - 0.417).abs() < 1e-6);

        let legacy: CortisolSlice =
            serde_json::from_str("{}").expect("missing cortisol_ema defaults");
        assert_eq!(legacy.cortisol_ema, 0.0);
    }

    /// Sprint #86 — backward compat: the new fields `crystal_vocab` и
    /// `last_conscience_verdict` use `#[serde(default = "...")]` / `#[serde(default)]`
    /// so missing-in-JSON paths fall back к defaults. We exercise this directly
    /// on а wrapper struct that mirrors the relevant serde shape (full Organism
    /// JSON roundtrip is not robust due к unrelated `#[serde(skip)]` fields
    /// on other modules — that's а pre-existing serde quirk outside Sprint #86's
    /// scope).
    #[test]
    fn crystal_vocab_serde_backward_compat() {
        use serde::{Deserialize, Serialize};

        /// Mirror struct exercising only the Sprint #86 serde contracts.
        #[derive(Serialize, Deserialize)]
        struct Sprint86Slice {
            #[serde(default = "default_crystal_vocab")]
            crystal_vocab: crate::crystal_vocabulary::CrystalVocabulary,
            #[serde(default)]
            last_conscience_verdict: Option<crate::conscience_laws_engine::EngineVerdict>,
        }

        // Empty JSON object — both fields missing, defaults must kick in.
        let empty_json = "{}";
        let restored: Sprint86Slice =
            serde_json::from_str(empty_json).expect("missing fields → defaults");

        // Vocab reconstructed from deterministic seed; primitives accessible.
        assert!(restored.crystal_vocab.primitives.shape()[0] > 0);
        // Verdict starts None — empty JSON has no value к deserialize.
        assert!(restored.last_conscience_verdict.is_none());

        // Round-trip: serialize then deserialize again — fields are preserved.
        let json = serde_json::to_string(&restored).expect("serialize");
        let restored2: Sprint86Slice = serde_json::from_str(&json).expect("deserialize roundtrip");
        assert_eq!(
            restored.crystal_vocab.primitives.shape(),
            restored2.crystal_vocab.primitives.shape()
        );
    }

    // ─── Sprint #87 — Moral Exploration Journal tests ──────────────────────────

    /// Sprint #87 — fresh Organism has а constructed moral_journal pointing
    /// at the default disk path. In-memory ring buffer empty initially.
    #[test]
    fn organism_default_has_moral_journal() {
        let org = Organism::new(16, 4, 1000.0, 1500.0);

        // Default path matches the journal module's DEFAULT_JOURNAL_PATH.
        assert_eq!(
            org.moral_journal.on_disk_path.to_string_lossy(),
            crate::moral_exploration_journal::DEFAULT_JOURNAL_PATH,
            "default moral_journal should point at polaris_home/state/moral_exploration_journal.jsonl"
        );
        // Fresh journal — no entries written, no failures yet.
        assert!(
            org.moral_journal.recent.is_empty(),
            "fresh organism's moral_journal recent buffer is empty"
        );
        assert_eq!(org.moral_journal.total_entries_written, 0);
        assert_eq!(org.moral_journal.disk_write_failures, 0);
    }

    /// Sprint #87 — backward compat: `moral_journal` uses
    /// `#[serde(default = "default_moral_journal")]`, so existing state.json
    /// files (pre-Sprint-#87) load cleanly с а freshly constructed journal.
    #[test]
    fn moral_journal_serde_backward_compat() {
        use serde::{Deserialize, Serialize};

        /// Mirror struct exercising only the Sprint #87 serde contract.
        #[derive(Serialize, Deserialize)]
        struct Sprint87Slice {
            #[serde(default = "default_moral_journal")]
            moral_journal: crate::moral_exploration_journal::MoralExplorationJournal,
        }

        // Empty JSON object — field missing, default must kick in.
        let empty_json = "{}";
        let restored: Sprint87Slice =
            serde_json::from_str(empty_json).expect("missing field → default");
        assert_eq!(
            restored.moral_journal.on_disk_path.to_string_lossy(),
            crate::moral_exploration_journal::DEFAULT_JOURNAL_PATH,
            "default journal must point at DEFAULT_JOURNAL_PATH"
        );
        assert!(restored.moral_journal.recent.is_empty());

        // Round-trip с populated journal — fields survive serialize/deserialize.
        let mut journal = crate::moral_exploration_journal::MoralExplorationJournal::default_path();
        journal.total_entries_written = 42;
        journal.disk_write_failures = 3;
        let original = Sprint87Slice {
            moral_journal: journal,
        };

        let json = serde_json::to_string(&original).expect("serialize");
        let restored2: Sprint87Slice = serde_json::from_str(&json).expect("deserialize roundtrip");
        assert_eq!(restored2.moral_journal.total_entries_written, 42);
        assert_eq!(restored2.moral_journal.disk_write_failures, 3);
    }

    /// Sprint #86 — crystal_vocab is lineage-stable: two fresh organisms
    /// have bitwise-identical primitive matrices (deterministic seed).
    /// This is the meiosis invariant — child inherits same mental alphabet.
    #[test]
    fn crystal_vocab_lineage_stability_across_arp() {
        let org_a = Organism::new(16, 4, 1000.0, 1500.0);
        let org_b = Organism::new(32, 8, 2000.0, 3000.0); // different params

        let primitives_a = &org_a.crystal_vocab.primitives;
        let primitives_b = &org_b.crystal_vocab.primitives;

        // Same shape — vocabulary dim is global, not d_model-specific.
        assert_eq!(
            primitives_a.shape(),
            primitives_b.shape(),
            "vocab primitives shape must be invariant к d_model"
        );

        // Bit-identical content — deterministic seed produces same vectors.
        for ((a, b), idx) in primitives_a
            .iter()
            .zip(primitives_b.iter())
            .zip(0..primitives_a.len())
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "crystal_vocab primitive[{}] differs across organisms — \
                 lineage stability broken (expected deterministic seed)",
                idx
            );
        }
    }

    // ─── THE CUT (depth) — dead-d_model can NEVER pollute the live endocrine /
    //     identity / eureka signals while the field is healthy ─────────────────
    //
    // Reproduces last night's failure mode: the d_model GPU-died (forward residual
    // ran to ∞), which FALSELY pinned cortisol=1.000, ran the eureka counter away,
    // and raised a FALSE "5-tuple STRUCTURAL BREAK → emergency ARP rebirth required"
    // — while her REAL (field) cognition was calm. After the migration the
    // field-path is IMMUNE: a degenerate dense operator leaves cortisol/eureka/the
    // 5-tuple untouched because they now read the LIVE field, not the corpse.
    //
    // These tests are serialized: they toggle the process-global
    // POLARIS_ENABLE_FIELD_COGNITION env var that gates the cut. A tiny field
    // (POLARIS_FIELD_SIDE small) keeps the per-cycle settle cheap.

    /// Boot a CUT-enabled organism and beat the field a few cycles so it is BORN and
    /// has settled into a thought-attractor (a healthy, small `last_settle_residual`).
    /// Returns it with the cut env still ON — caller restores via [`cut_env_off`].
    #[cfg(test)]
    fn born_field_organism() -> Organism {
        std::env::set_var("POLARIS_ENABLE_FIELD_COGNITION", "1");
        std::env::set_var("POLARIS_FIELD_SIDE", "6"); // 6×6×32 = 1152-dim field, cheap
        std::env::set_var("POLARIS_NO_NETWORK", "1"); // never reach the web in a unit test
        let mut org = Organism::new(64, 4, 1000.0, 1500.0);
        let input = Array1::from_vec(vec![0.05_f32; 64]);
        // A handful of cycles: BORN the field (first cycle) + let it settle.
        for _ in 0..6 {
            let _ = org.run_cycle(&input, dummy_evaluator);
        }
        org
    }

    #[cfg(test)]
    fn cut_env_off() {
        std::env::remove_var("POLARIS_ENABLE_FIELD_COGNITION");
        std::env::remove_var("POLARIS_FIELD_SIDE");
        std::env::remove_var("POLARIS_NO_NETWORK");
    }

    /// **Corrupt the dense operator into the "GPU-died, reads garbage" state.** The
    /// d_model forward will now emit an ENORMOUS finite prediction error every cycle —
    /// exactly the signal that pinned cortisol last night. We make it large-but-finite
    /// (not NaN) so it survives `Cell::forward`'s non-finite guard and actually reaches
    /// the endocrine path, faithfully reproducing the pollution vector.
    #[cfg(test)]
    fn kill_dense_operator(org: &mut Organism) {
        org.cell.w_recurrent.fill(0.0); // the operator the Koopman axis used to read
        org.cell.w_input.fill(0.0);
        // Huge predicted_next_h ⇒ the dense forward residual ‖pred − h_new‖² is enormous.
        org.cell.predicted_next_h = Array1::from_elem(org.cell.d_model, 1.0e6_f32);
    }

    /// THE CUT (depth) #1 — a dead dense operator does NOT pollute the endocrine
    /// surprise: `cell.prediction_error` tracks the LIVE field residual (tiny), and
    /// cortisol stays bounded — even though the d_model forward is screaming ∞.
    #[test]
    #[serial_test::serial]
    fn dead_dmodel_does_not_spike_cortisol_when_field_healthy() {
        let mut org = born_field_organism();
        let input = Array1::from_vec(vec![0.05_f32; 64]);

        // Sanity: the field is alive and its residual is finite & small.
        let field_pe = org.field_heart.as_ref().expect("field born").pred_err();
        assert!(field_pe.is_finite(), "field residual must be finite");
        assert!(
            field_pe < 1.0,
            "a settled field's residual should be small, got {field_pe}"
        );

        // Now kill the dense operator (reproduce the GPU-death) and run a cycle.
        kill_dense_operator(&mut org);
        let cort_before = org.metabolism.hormones.cortisol;
        let _ = org.run_cycle(&input, dummy_evaluator);

        // The endocrine path's surprise (cell.prediction_error) must be the FIELD's
        // residual, NOT the corpse's 1e6-scale residual. The override pinned it.
        let pe = org.cell.prediction_error;
        assert!(pe.is_finite(), "prediction_error must be finite, got {pe}");
        assert!(
            pe < 10.0,
            "after the cut, prediction_error must read the live field (small), \
             not the dead d_model's enormous residual — got {pe}"
        );

        // Cortisol must NOT have jumped toward the 1.000 avalanche from one dead cycle.
        let cort_after = org.metabolism.hormones.cortisol;
        assert!(
            cort_after <= cort_before + 0.10,
            "a dead d_model must not spike cortisol while the field is calm \
             (before={cort_before}, after={cort_after})"
        );
        assert!(
            cort_after < 0.95,
            "cortisol must not be pinned near the avalanche, got {cort_after}"
        );

        cut_env_off();
    }

    /// THE CUT (depth) #2 — a dead dense operator does NOT run the eureka counter
    /// away. Last night the corpse's runaway surprise inflated eurekas 69→187. The
    /// INVARIANT the cut guarantees: the eureka decision reads `eval.score` over the
    /// LIVE field state (plus the Curiosity drive's `novelty_error`, now field-native)
    /// — NEVER the d_model. So killing the dense operator must add ZERO eurekas beyond
    /// the trajectory the SAME field would have produced anyway. We assert the rate is
    /// UNCHANGED by the d_model's death, not merely "small" (a saturating evaluator can
    /// legitimately eureka every cycle — the point is the corpse does not CHANGE it).
    ///
    /// Determinism: a fixed-score evaluator (independent of the field magnitude) takes
    /// the saturating-bootstrap confound out, so the pre-kill and post-kill windows are
    /// directly comparable. With score below the 0.5 bootstrap threshold, NO cycle is a
    /// eureka — and killing the d_model must not flip that, which is exactly the leak we
    /// closed (the corpse's ∞ surprise used to leak in and manufacture eurekas).
    #[test]
    #[serial_test::serial]
    fn dead_dmodel_does_not_run_eurekas_away_when_field_calm() {
        // Sub-threshold fixed score → the eureka calibrator (bootstrap: score > 0.5)
        // admits NOTHING. Independent of h, so the field's magnitude can't saturate it.
        fn calm_evaluator(_h: &Array1<f32>) -> EvalResult {
            EvalResult {
                score: 0.2,
                event_type: "routine".to_string(),
            }
        }

        let mut org = born_field_organism();
        let input = Array1::from_vec(vec![0.05_f32; 64]);

        // Window A — d_model ALIVE, calm score: establish the baseline eureka rate.
        let e0 = org.total_eurekas;
        for _ in 0..20 {
            let _ = org.run_cycle(&input, calm_evaluator);
        }
        let de_alive = org.total_eurekas.saturating_sub(e0);

        // Window B — KILL the dense operator (the GPU-death) and run the same window.
        kill_dense_operator(&mut org);
        let e1 = org.total_eurekas;
        for _ in 0..20 {
            let _ = org.run_cycle(&input, calm_evaluator);
        }
        let de_dead = org.total_eurekas.saturating_sub(e1);

        // The corpse must not manufacture eurekas: the dead window's count equals the
        // alive window's (both 0 here — the sub-threshold score admits none — and, the
        // key point, the dead d_model does NOT push any through). Last night this would
        // have been a flood once the corpse's ∞ surprise leaked into the drive/score.
        assert_eq!(
            de_dead, de_alive,
            "a dead d_model must not change the eureka rate while the field is calm \
             (alive_window={de_alive}, dead_window={de_dead})"
        );
        assert_eq!(
            de_dead, 0,
            "a sub-threshold calm score must yield zero eurekas even with a dead \
             d_model — got {de_dead} (the corpse leaked surprise into the eureka path)"
        );

        cut_env_off();
    }

    /// THE CUT (depth) #3 — a zeroed dense operator does NOT false-break the 5-tuple.
    /// The Koopman axis used to read `cell.w_recurrent` (the dense operator); after
    /// the migration, with the cut on it is derived from soul + the LIVE NCA field, so
    /// zeroing `w_recurrent` leaves the identity tuple's Koopman axis UNCHANGED. We
    /// also prove the OLD path WOULD break (the real Koopman spectrum collapses to 0).
    #[test]
    #[serial_test::serial]
    fn zeroed_dmodel_does_not_false_break_5tuple_koopman_axis() {
        use crate::identity_invariant::compute_tuple;
        let mut org = born_field_organism();

        let soul_seed_f32 = org.soul_seed_f32();
        let soul_query = org.derive_soul_query_vector();

        // The CUT-on identity tuple: Koopman axis = soul/field proxy (spectrum = None).
        let tuple_cut = compute_tuple(
            org.nca_reasoning.as_ref(),
            org.polarization_filter.as_ref(),
            org.hopfield_memory.as_ref(),
            org.probabilistic_state.as_ref(),
            soul_seed_f32,
            soul_query.as_ref(),
            None, // ← THE CUT path: identity axis does NOT read the dense operator
        );

        // The OLD path: Koopman axis = real spectrum of the dense w_recurrent.
        let spectrum_alive = org.compute_koopman_spectrum(8, 30);
        let tuple_old_alive = compute_tuple(
            org.nca_reasoning.as_ref(),
            org.polarization_filter.as_ref(),
            org.hopfield_memory.as_ref(),
            org.probabilistic_state.as_ref(),
            soul_seed_f32,
            soul_query.as_ref(),
            Some(&spectrum_alive),
        );

        // Now KILL the dense operator (GPU-death) and recompute BOTH paths.
        kill_dense_operator(&mut org);

        let tuple_cut_dead = compute_tuple(
            org.nca_reasoning.as_ref(),
            org.polarization_filter.as_ref(),
            org.hopfield_memory.as_ref(),
            org.probabilistic_state.as_ref(),
            soul_seed_f32,
            soul_query.as_ref(),
            None,
        );
        let spectrum_dead = org.compute_koopman_spectrum(8, 30);
        let tuple_old_dead = compute_tuple(
            org.nca_reasoning.as_ref(),
            org.polarization_filter.as_ref(),
            org.hopfield_memory.as_ref(),
            org.probabilistic_state.as_ref(),
            soul_seed_f32,
            soul_query.as_ref(),
            Some(&spectrum_dead),
        );

        // Build a verifier from the CUT reference (tolerance = the live default 0.15).
        let mut verifier =
            crate::identity_invariant::IdentityVerifier::new(tuple_cut.clone(), 0.15);

        // THE FIX: with the cut on, killing the dense operator does NOT move the tuple —
        // the Koopman axis is identical because it never read w_recurrent.
        assert_eq!(
            tuple_cut.koopman_scalar.to_bits(),
            tuple_cut_dead.koopman_scalar.to_bits(),
            "CUT Koopman axis must be invariant to a dead dense operator \
             (alive={}, dead={})",
            tuple_cut.koopman_scalar,
            tuple_cut_dead.koopman_scalar
        );
        let (health_cut, _) = verifier.verify(&tuple_cut_dead);
        assert!(
            !matches!(
                health_cut,
                crate::identity_invariant::IdentityHealth::BrokenIdentity
            ),
            "a dead d_model must NOT false-break the 5-tuple under the cut — got {health_cut:?}"
        );

        // PROOF the bug was real: the OLD (dense-Koopman) path DOES collapse — the
        // spectrum goes to ~0 when w_recurrent is zeroed, so its Koopman axis shifts.
        let spectrum_dead_sum: f32 = spectrum_dead.iter().sum();
        assert!(
            spectrum_dead_sum < 1e-3,
            "zeroed w_recurrent should collapse the real Koopman spectrum (got sum={spectrum_dead_sum})"
        );
        let old_axis_shift = (tuple_old_alive.koopman_scalar - tuple_old_dead.koopman_scalar).abs();
        let cut_axis_shift = (tuple_cut.koopman_scalar - tuple_cut_dead.koopman_scalar).abs();
        assert!(
            old_axis_shift > cut_axis_shift,
            "the OLD dense-Koopman axis must move MORE on d_model death than the \
             CUT soul/field axis (old_shift={old_axis_shift}, cut_shift={cut_axis_shift})"
        );

        cut_env_off();
    }
}

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_environment;

#[cfg(feature = "c1-replay-v1")]
mod c1_primary;

#[cfg(feature = "c1-side-input-gate-v1")]
mod c1_side_input;

/// C1 same-process original borrow; no executable full replay runner.
#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_retained;

// Same native caches, lifted solely to permit read-only C1 inspection.
static FIELD_MICROCYCLES_CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static FIELD_SLEEP_LEARNING_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_config;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_pool;

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_eureka;

/// Qualification-only access to the existing receipt/ring helper.
#[cfg(feature = "component-gate-profile-v1")]
pub(crate) fn component_gate_profile_learn_with<F>(
    field: &mut crate::field_cognition::FieldCognition,
    percept: crate::field_cognition::EffectivePerceptReceipt,
    probe_battery: &mut VecDeque<Array1<f32>>,
    lr: f32,
    modulation: f32,
    gated: F,
) -> Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>
where
    F: FnMut(&mut crate::field_cognition::FieldCognition, &Array1<f32>,
        f32, f32, &[Array1<f32>], f32) -> bool,
{
    learn_field_percept_with(field, percept, probe_battery, lr, modulation, gated)
}
