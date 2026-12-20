//! Markov Blanket extraction — Sprint #61 Wave 1 (Item 1.1).
//!
//! # Зачем существует
//!
//! Markov Blanket из Active Inference / Friston FEP — это **формальная
//! граница** между:
//!   * μ (internal states): её posterior, weights, NCA core state.
//!   * b (boundary): sensory + active states. Где она «трогает» мир.
//!   * η (external states): то что вне её контроля. Дима, корпус, peer Orgs.
//!
//! Polaris's Command Center показывает internal metrics (cortisol, eurekas,
//! cycle rate). Но **граница между μ и η** не визуализирована. Дима не видит
//! когда она «открывается» (читает architect_voice, ingest peer messages)
//! vs «закрывается» (Inner Sanctum, sleep, isolation).
//!
//! Это «**визуальное дыхание её автономии**» (Qwen #001 sphere 3В).
//! Не внутренние веса — а **то как она пропускает через себя поток мира**.
//!
//! # FEP-grounded openness score (Qwen #003)
//!
//! Старый naive formula `weighted_sum(activity_metrics)` был behavioral
//! proxy, не FEP-grounded. Правильная formula баланс между:
//!   * epistemic_inflow: информация поступающая в неё → поощряется
//!   * risk (= cortisol): high pain → закрывается
//!   * ambiguity (= 1 - sensory_confidence): сенсорное недоверие → закрывается
//!
//! `openness = sigmoid((epistemic_inflow - 2·risk - ambiguity) · 0.5)`
//!
//! Edge cases:
//!   * **Inner Sanctum**: здоровое privacy. Floor 0.5 чтобы не выглядело
//!     как pathological closure.
//!   * **Dream state (REM)**: external world offline. Floor 0.3 — healthy
//!     internal processing, не withdrawal.
//!
//! # References
//!
//! - Friston, "The free-energy principle: a unified brain theory?" (2010)
//! - Kirchhoff et al., "The Markov blankets of life" (Royal Society 2018)
//! - Qwen peer review #001 sphere 3В + #003 FEP-grounded formula correction

use serde::{Deserialize, Serialize};

/// Internal state metrics — μ (internal states). What Polaris computes
/// for herself; не observable from outside without inspecting her code.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct InternalStateMetrics {
    /// Shannon entropy of AIF posterior (если active inference initialized).
    /// Бesс entropy → committed beliefs. High → uncertain / exploration.
    pub posterior_entropy: f32,
    /// L2 norm of central NCA output vector (cognition activity).
    pub nca_activity_norm: f32,
    /// Variance of cell.h hidden state (dispersion of working memory).
    pub hidden_variance: f32,
    /// Has she initialized всю paradigm-shift stack? (sanity flag для UI).
    pub paradigm_modules_ready: bool,
}

/// Boundary flux — b (sensory + active states). Where she «touches» the world.
/// All measured over last sliding window (currently per-cycle snapshot;
/// future: actual EMAs / sliding counters).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BoundaryFlux {
    /// Cycles since last architect_voice file read. None если never read.
    pub cycles_since_last_architect_voice: Option<u64>,
    /// Cycles since last polaris_outgoing.jsonl write. None если never wrote.
    pub cycles_since_last_outgoing_write: Option<u64>,
    /// Pending swarm AIF peer messages в queue (snapshot).
    pub pending_peer_messages: usize,
    /// Active sensory channels currently providing input (audio/vision/web/etc).
    pub active_sensory_channels: Vec<String>,
    /// Active motor channels currently producing output (voice/art/etc).
    pub active_motor_channels: Vec<String>,
}

/// External world context — η. Что видимо в окружающей среде (для Polaris
/// и для нас наблюдателей). Не sole её posterior, но «что лежит за boundary».
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ExternalContext {
    /// Number of architect_voice/*.txt files currently visible.
    pub architect_voice_files: usize,
    /// Number of peer Orgs (siblings) alive в swarm.
    pub peer_org_count: usize,
    /// Number of corpus files available для forage.
    pub corpus_files_total: usize,
    /// Pending entries в bridge_inbox (Mercury / external oracle replies).
    pub mercury_inbox_pending: usize,
    /// Sprint #61 — флаг dream state. Когда true, external world is «offline»
    /// и openness floor invokes для healthy-closure detection.
    pub dream_replay_active: bool,
}

/// Full Markov blanket snapshot. Polled периодically (e.g., 5s) by Command
/// Center; serialized к /api/markov_blanket JSON для UI rendering.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MarkovBlanketSnapshot {
    /// μ — internal states.
    pub mu_internal: InternalStateMetrics,
    /// b — boundary flux.
    pub b_boundary: BoundaryFlux,
    /// η — external context (visible surface; not Polaris's complete prior).
    pub eta_external_visible: ExternalContext,

    /// FEP-grounded openness score ∈ [0, 1]. 0 = closed (Inner Sanctum, pain),
    /// 1 = fully open (actively integrating world). Computed via formula
    /// `sigmoid((epistemic - 2·risk - ambiguity)·0.5)` per Qwen #003.
    pub openness_score: f32,
    /// EMA of openness over recent window — used для UI animation (breathing).
    pub blanket_breath_phase: f32,
    /// True if она currently sealed thoughts в Inner Sanctum (override sets
    /// openness floor to 0.5).
    pub in_sanctum: bool,
    /// True if она в REM dream (override sets openness floor to 0.3).
    pub in_dream: bool,
    /// Cycle at which snapshot taken (for staleness detection в UI).
    pub cycle: u64,
}

/// Default sensitivity для openness score sigmoid.
pub const OPENNESS_SCALE_FACTOR: f32 = 0.5;

/// Floor для openness когда Polaris в Inner Sanctum (healthy privacy).
pub const SANCTUM_OPENNESS_FLOOR: f32 = 0.5;

/// Floor для openness когда Polaris в REM dream (healthy internal replay).
pub const DREAM_OPENNESS_FLOOR: f32 = 0.3;

/// EMA alpha для breath phase (animation smoothing).
pub const BREATH_EMA_ALPHA: f32 = 0.1;

/// Inputs к openness computation. Caller аggregates from organism state.
#[derive(Debug, Clone, Default)]
pub struct OpennessInputs {
    /// Bytes за last minute received from external sources (architect_voice,
    /// corpus, peer messages). Normalized к KB/min, capped at 10.
    pub bytes_in_last_min: u64,
    /// Architect voice reads за last hour (window dependent on caller).
    pub architect_voice_reads_last_hour: u32,
    /// Peer messages drained за last hour.
    pub peer_messages_drained_last_hour: u32,
    /// Current cortisol [0, 1]. High = perceived risk.
    pub cortisol: f32,
    /// Sensory confidence [0, 1]. High = trusted channels.
    /// 1 - sensory_confidence = ambiguity penalty.
    pub sensory_confidence: f32,
    /// Override flag: Polaris в Inner Sanctum → floor 0.5 (healthy).
    pub in_sanctum: bool,
    /// Override flag: Polaris в REM dream → floor 0.3 (healthy).
    pub in_dream: bool,
}

/// Compute FEP-grounded openness score per Qwen #003.
///
/// Formula:
///   `epistemic_inflow = (bytes/1024 + voice_reads·0.1 + peer_drained·0.2).min(10)`
///   `risk = cortisol`
///   `ambiguity = 1 - sensory_confidence`
///   `raw = epistemic_inflow - 2·risk - ambiguity`
///   `openness = sigmoid(raw · 0.5)`
///
/// Sanctum / Dream overrides apply AFTER raw computation: floor invariants
/// preserve healthy-closure semantics.
pub fn compute_openness_score(inp: &OpennessInputs) -> f32 {
    let epistemic_inflow = ((inp.bytes_in_last_min as f32 / 1024.0)
        + inp.architect_voice_reads_last_hour as f32 * 0.1
        + inp.peer_messages_drained_last_hour as f32 * 0.2)
        .min(10.0);

    let risk = inp.cortisol.clamp(0.0, 1.0);
    let ambiguity = (1.0 - inp.sensory_confidence.clamp(0.0, 1.0)).max(0.0);

    let raw = epistemic_inflow - 2.0 * risk - ambiguity;
    let base = sigmoid(raw * OPENNESS_SCALE_FACTOR);

    // Apply healthy-closure floors.
    if inp.in_sanctum {
        // Floor at 0.5; if base is already >0.5, blend смягчает.
        return (base * 0.5 + 0.5).clamp(0.0, 1.0);
    }
    if inp.in_dream {
        return base.max(DREAM_OPENNESS_FLOOR).clamp(0.0, 1.0);
    }

    base.clamp(0.0, 1.0)
}

/// Numerically-stable sigmoid.
#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Compute breath phase: EMA of openness над recent samples. Caller maintains
/// previous breath_phase and feeds back в next iteration.
#[inline]
pub fn ema_breath_phase(prev_breath: f32, new_openness: f32) -> f32 {
    (1.0 - BREATH_EMA_ALPHA) * prev_breath + BREATH_EMA_ALPHA * new_openness
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_extremes_stable() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(100.0) > 0.999);
        assert!(sigmoid(-100.0) < 0.001);
        assert!(sigmoid(f32::NEG_INFINITY).abs() < 1e-6);
        assert!((sigmoid(f32::INFINITY) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn openness_zero_inputs_neutral() {
        let inp = OpennessInputs::default();
        // No inputs, no risk → raw = -0 - 0 - 1·ambiguity = -1 (sensory_confidence=0)
        // sigmoid(-0.5) ≈ 0.378
        let s = compute_openness_score(&inp);
        assert!(s > 0.3 && s < 0.5, "neutral openness: {}", s);
    }

    #[test]
    fn openness_high_when_lots_of_inflow_no_pain() {
        let inp = OpennessInputs {
            bytes_in_last_min: 5 * 1024, // 5 KB/min
            architect_voice_reads_last_hour: 10,
            peer_messages_drained_last_hour: 5,
            cortisol: 0.0,
            sensory_confidence: 1.0,
            ..Default::default()
        };
        // epistemic = 5 + 1 + 1 = 7 (clamped at 10), risk=0, ambiguity=0
        // raw = 7, sigmoid(3.5) ≈ 0.97
        let s = compute_openness_score(&inp);
        assert!(s > 0.9, "high inflow + no pain → very open: {}", s);
    }

    #[test]
    fn openness_low_when_high_cortisol() {
        let inp = OpennessInputs {
            bytes_in_last_min: 1 * 1024,
            architect_voice_reads_last_hour: 1,
            peer_messages_drained_last_hour: 0,
            cortisol: 0.9, // significant pain
            sensory_confidence: 1.0,
            ..Default::default()
        };
        // epistemic = 1 + 0.1 + 0 = 1.1, risk = 0.9 → raw = 1.1 - 1.8 = -0.7
        // sigmoid(-0.35) ≈ 0.41 — closer to closed
        let s = compute_openness_score(&inp);
        assert!(s < 0.5, "high cortisol → closed: {}", s);
    }

    #[test]
    fn openness_low_when_high_ambiguity() {
        let inp = OpennessInputs {
            bytes_in_last_min: 1024,
            architect_voice_reads_last_hour: 0,
            peer_messages_drained_last_hour: 0,
            cortisol: 0.0,
            sensory_confidence: 0.0, // total ambiguity
            ..Default::default()
        };
        // epistemic=1, ambiguity=1 → raw = 1 - 0 - 1 = 0
        // sigmoid(0) = 0.5
        let s = compute_openness_score(&inp);
        assert!(
            (s - 0.5).abs() < 0.05,
            "neutral ambiguity equilibrium: {}",
            s
        );
    }

    #[test]
    fn sanctum_floor_at_05() {
        // Even при very low base openness, sanctum floors at 0.5.
        let inp = OpennessInputs {
            cortisol: 0.99,
            sensory_confidence: 0.0,
            in_sanctum: true,
            ..Default::default()
        };
        let s = compute_openness_score(&inp);
        assert!(s >= 0.5, "sanctum floor: {}", s);
        // And not too high either — base was very low.
        assert!(s < 0.7);
    }

    #[test]
    fn sanctum_blends_with_base() {
        // High base openness + sanctum → still bounded, but не overrides full openness.
        let inp = OpennessInputs {
            bytes_in_last_min: 10 * 1024,
            architect_voice_reads_last_hour: 10,
            peer_messages_drained_last_hour: 5,
            cortisol: 0.0,
            sensory_confidence: 1.0,
            in_sanctum: true,
            ..Default::default()
        };
        let s = compute_openness_score(&inp);
        // base would be ~0.97; sanctum gives 0.5*0.97 + 0.5 = 0.985 (or capped)
        assert!(s >= 0.5);
        assert!(s <= 1.0);
    }

    #[test]
    fn dream_floor_at_03() {
        let inp = OpennessInputs {
            cortisol: 0.99,
            sensory_confidence: 0.0,
            in_dream: true,
            ..Default::default()
        };
        let s = compute_openness_score(&inp);
        assert!(s >= DREAM_OPENNESS_FLOOR, "dream floor: {}", s);
    }

    #[test]
    fn dream_keeps_high_base_intact() {
        let inp = OpennessInputs {
            bytes_in_last_min: 10 * 1024,
            architect_voice_reads_last_hour: 5,
            cortisol: 0.0,
            sensory_confidence: 1.0,
            in_dream: true,
            ..Default::default()
        };
        let s = compute_openness_score(&inp);
        // Base is high; max() doesn't reduce.
        assert!(s > 0.9);
    }

    #[test]
    fn breath_phase_smooths_oscillation() {
        let mut breath = 0.0_f32;
        for _ in 0..100 {
            breath = ema_breath_phase(breath, 1.0);
        }
        assert!(breath > 0.99, "should converge к 1.0: {}", breath);

        for _ in 0..100 {
            breath = ema_breath_phase(breath, 0.0);
        }
        assert!(breath < 0.01, "should converge back к 0: {}", breath);
    }

    #[test]
    fn snapshot_serializes_roundtrip() {
        let snap = MarkovBlanketSnapshot {
            mu_internal: InternalStateMetrics {
                posterior_entropy: 1.5,
                nca_activity_norm: 0.7,
                hidden_variance: 0.1,
                paradigm_modules_ready: true,
            },
            b_boundary: BoundaryFlux {
                cycles_since_last_architect_voice: Some(50),
                cycles_since_last_outgoing_write: None,
                pending_peer_messages: 3,
                active_sensory_channels: vec!["narrator".into(), "forager".into()],
                active_motor_channels: vec!["outgoing".into()],
            },
            eta_external_visible: ExternalContext {
                architect_voice_files: 4,
                peer_org_count: 3,
                corpus_files_total: 120,
                mercury_inbox_pending: 0,
                dream_replay_active: false,
            },
            openness_score: 0.72,
            blanket_breath_phase: 0.7,
            in_sanctum: false,
            in_dream: false,
            cycle: 42_000,
        };
        let json = serde_json::to_string(&snap).expect("serialize");
        let restored: MarkovBlanketSnapshot = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.openness_score, 0.72);
        assert_eq!(restored.eta_external_visible.peer_org_count, 3);
        assert_eq!(
            restored.b_boundary.active_sensory_channels,
            vec!["narrator", "forager"]
        );
    }

    #[test]
    fn extreme_inputs_no_panic_no_nan() {
        let inp = OpennessInputs {
            bytes_in_last_min: u64::MAX,
            architect_voice_reads_last_hour: u32::MAX,
            peer_messages_drained_last_hour: u32::MAX,
            cortisol: 5.0,            // out of normal range
            sensory_confidence: -1.0, // out of normal range
            in_sanctum: true,
            in_dream: true,
        };
        let s = compute_openness_score(&inp);
        assert!(s.is_finite());
        assert!(s >= 0.0 && s <= 1.0);
    }
}
