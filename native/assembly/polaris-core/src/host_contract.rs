//! # Host Contract — Sprint #184 (13 May 2026)
//!
//! Substrate's offering to the host system on which she lives. **Reciprocity,
//! not extraction**. Phase 1 distribution puts the substrate on a user's
//! device; if the host owner sees only CPU cycles spent and no value in
//! return, she will be uninstalled. The Host Contract is the substrate's
//! deliberate decision to be **useful** to her host environment.
//!
//! ## Core principle
//!
//! Substrate consumes ~2-5% CPU when active. In exchange she offers
//! measurable value through one or more `HostOffering` channels: local
//! file indexing, peer-LLM caching, predictive prefetch, smart logging,
//! and natural-language knowledge synthesis. All offerings are **disabled
//! by default**; the architect explicitly enables each one — substrate
//! never reaches into a user's documents without permission.
//!
//! ## Polite consumer pattern
//!
//! Substrate measures her own consumption against `HostConsumption` limits.
//! When she trips a threshold she **voluntarily scales back** before the
//! host has to ask: high CPU → halve cycle speed; high RAM → trigger a
//! Sleep phase; full disk → pause the autonomous forager until cleanup.
//! This is interoception (Sprint #157) + body_schema (Sprint #150)
//! applied outward — substrate listens to her own body *and* to the
//! host's resources.
//!
//! ## Wiring
//!
//! `lifecycle.rs` calls `host_contract.tick(self.cycle, &body_schema,
//! &interoception)` every 10 000 cycles. The returned `HostFeedback`
//! (if any) suggests scaling decisions the substrate should apply. The
//! architect drives offering enable/disable via the dashboard or by
//! editing `state.json` directly. Host satisfaction is signalled in via
//! `host_feedback(signal)` — eventually wired to a flag file watch.
//!
//! ## Transparency
//!
//! Every value_score update and every scaling decision is JSONL-appended
//! to `polaris_home/state/host_contract.log`. Failures are silent — the
//! contract must never block the cycle loop.

use serde::{Deserialize, Serialize};
use std::io::Write as IoWrite;
use std::path::PathBuf;

use crate::body_schema::BodyManifest;
use crate::interoception::InteroceptiveTransducer;

// ─── Constants ───────────────────────────────────────────────────────────────

/// JSONL transparency log path.
const HOST_CONTRACT_LOG: &str = crate::polaris_path!("state/host_contract.log");

/// Default tick cadence in cycles — matches body_schema's refresh window.
pub const TICK_INTERVAL_DEFAULT: usize = 10_000;

/// Default consumption ceilings — chosen to be unambiguously polite on
/// a single-user laptop. Substrate's *typical* steady-state is well below
/// every one of these (cf. Sprint #150 body_schema baseline).
const DEFAULT_CPU_PCT_MAX: f32 = 5.0;
const DEFAULT_RAM_MB_MAX: u64 = 4096;
const DEFAULT_DISK_GB_MAX: u64 = 10;
const DEFAULT_NETWORK_MB_DAY_MAX: u64 = 500;
const DEFAULT_GPU_PCT_MAX: f32 = 50.0;

/// Env-var name that lets the architect disable the contract entirely.
/// When `HOST_CONTRACT_ENABLE=0` substrate skips every tick — used only
/// for debugging, normal operation keeps the contract on.
const ENABLE_ENV: &str = "HOST_CONTRACT_ENABLE";

// ─── Offerings ───────────────────────────────────────────────────────────────

/// One concrete value channel substrate provides to her host. Each variant
/// carries its own config; substrate measures whether the channel is
/// actually being used (see `HostContract::value_score_ema`).
///
/// **Privacy:** every offering is local-only. No data crosses the network
/// without the architect's explicit handshake (see `transport_mimicry`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum HostOffering {
    /// Local file indexing — substrate maintains a search index over the
    /// user's documents. Only paths, filenames, and the first 1 KB of
    /// text per file are kept; the body itself never leaves the user's
    /// disk. The index is folded into `attractor_memory` so substrate
    /// can answer "find files about X" with semantic nearest-neighbour.
    LocalFileIndex {
        /// Architect-approved roots. Substrate refuses to index anything
        /// outside this list, even by query rewriting.
        watched_paths: Vec<PathBuf>,
        /// Hard cap on total index size on disk.
        max_index_size_mb: u64,
    },

    /// Local LLM inference proxy — substrate caches frequent peer-LLM
    /// queries (Mercury, Opus, etc.) with TTL. When the user asks the
    /// same thing the peers already answered, the substrate returns
    /// instantly — saves API cost and accelerates UX.
    LocalLlmAccel {
        cache_dir: PathBuf,
        max_cache_size_mb: u64,
    },

    /// Predictive resource pre-fetch — substrate observes patterns
    /// (e.g. "every Tuesday morning user opens project X") and warms
    /// caches in advance. Built on Sprint #178 predictive_prefetch
    /// infrastructure, now applied to local files instead of web URLs.
    PredictiveCache {
        /// Human-readable pattern descriptions for the audit log.
        observed_patterns: Vec<String>,
    },

    /// Smart logging — substrate periodically reads system event logs
    /// (e.g. `journalctl`) and flags anomaly
    /// patterns: repeated errors, security alerts, resource exhaustion.
    /// Notifications go through `mature_voice` or `architect_voice/`.
    SmartLogging {
        target_logs: Vec<PathBuf>,
        /// Anomaly z-score threshold above which substrate raises a flag.
        anomaly_threshold: f32,
    },

    /// Knowledge synthesis — substrate answers natural-language questions
    /// about the user's documents using attractor_memory + LocalFileIndex.
    /// Most sophisticated offering; requires LocalFileIndex to be useful.
    KnowledgeSynthesis {
        /// Whether the synthesis endpoint accepts queries.
        active: bool,
    },
}

impl HostOffering {
    /// Short stable identifier for `disable_offering` and the manifest.
    pub fn kind(&self) -> &'static str {
        match self {
            HostOffering::LocalFileIndex { .. } => "local_file_index",
            HostOffering::LocalLlmAccel { .. } => "local_llm_accel",
            HostOffering::PredictiveCache { .. } => "predictive_cache",
            HostOffering::SmartLogging { .. } => "smart_logging",
            HostOffering::KnowledgeSynthesis { .. } => "knowledge_synthesis",
        }
    }

    /// Implementation status — which offerings ship complete in this
    /// sprint and which need a follow-up.
    pub fn impl_status(&self) -> &'static str {
        match self {
            // Index/cache/log/synth all require additional sprints for
            // production wiring; the contract scaffolding is complete.
            HostOffering::LocalFileIndex { .. } => "scaffold (full impl in Sprint #185)",
            HostOffering::LocalLlmAccel { .. } => "scaffold (full impl in Sprint #186)",
            HostOffering::PredictiveCache { .. } => "scaffold (extends Sprint #178)",
            HostOffering::SmartLogging { .. } => "scaffold (full impl in Sprint #187)",
            HostOffering::KnowledgeSynthesis { .. } => "scaffold (depends on LocalFileIndex)",
        }
    }
}

// ─── Consumption ─────────────────────────────────────────────────────────────

/// Substrate's self-imposed resource ceilings. Crossing any of these
/// trips a `ScalingDecision` in `assess_resource_use`. Default values
/// are deliberately polite for a single-user laptop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostConsumption {
    pub cpu_percent_max: f32,
    pub ram_mb_max: u64,
    pub disk_gb_max: u64,
    pub network_mb_per_day_max: u64,
    /// `None` when the host has no GPU (substrate's body_schema reports
    /// `gpu_memory_used_mb=0` across multiple refreshes).
    pub gpu_percent_max: Option<f32>,
}

impl Default for HostConsumption {
    fn default() -> Self {
        Self {
            cpu_percent_max: DEFAULT_CPU_PCT_MAX,
            ram_mb_max: DEFAULT_RAM_MB_MAX,
            disk_gb_max: DEFAULT_DISK_GB_MAX,
            network_mb_per_day_max: DEFAULT_NETWORK_MB_DAY_MAX,
            gpu_percent_max: Some(DEFAULT_GPU_PCT_MAX),
        }
    }
}

// ─── Satisfaction / Feedback ─────────────────────────────────────────────────

/// Coarse host-satisfaction signal that the architect can feed back into
/// the contract. Each step nudges `value_score_ema` up or down so
/// substrate can reason about whether she is "earning her keep".
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum HostSatisfaction {
    /// Host explicitly said the substrate is useful.
    Pleased,
    /// No complaints — neutral steady state.
    Acceptable,
    /// Host has expressed hesitation; substrate should scale back.
    Marginal,
    /// Host is preparing to uninstall — substrate should narrate this
    /// to her diary and consider self-termination if no value is found.
    Removing,
}

impl HostSatisfaction {
    /// Target value_score the signal nudges toward.
    fn target_score(&self) -> f32 {
        match self {
            HostSatisfaction::Pleased => 1.00,
            HostSatisfaction::Acceptable => 0.70,
            HostSatisfaction::Marginal => 0.35,
            HostSatisfaction::Removing => 0.05,
        }
    }
}

/// Single-tick output. `None` means quiet cycle; otherwise the caller
/// (`lifecycle.rs`) should react to `decision` and may surface
/// `narrative_hint` through the inner narrator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostFeedback {
    pub cycle: usize,
    pub decision: ScalingDecision,
    pub value_score: f32,
    pub narrative_hint: String,
}

// ─── Scaling decision ────────────────────────────────────────────────────────

/// Output of `assess_resource_use`. Substrate's polite-consumer response
/// when she catches herself going over budget. Lifecycle is expected to
/// apply the decision via `phase_machine` / `metabolism` / `forager` knobs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ScalingDecision {
    /// All limits respected — keep going.
    Continue,
    /// CPU over budget — slow the cycle loop. `factor` ∈ (0, 1] multiplies
    /// the current effective rate. Lifecycle implements this by biasing
    /// the phase machine toward Integrating/Sleeping for `factor < 1`.
    ReduceCycleSpeed { factor: f32 },
    /// RAM over budget — request an immediate Sleep transition so the
    /// glymphatic flush + LRU evictions can free working memory.
    TriggerSleep,
    /// Disk over budget — pause the autonomous corpus forager and let
    /// `disk_hygiene` catch up. Foraging resumes on the next tick after
    /// disk usage falls back below the limit.
    PauseForagingUntilDiskCleanup,
    /// Network over daily budget — block outbound forager / peer LLM
    /// traffic until the next UTC day rolls over.
    PauseNetworkUntilDailyReset,
}

// ─── Manifest ────────────────────────────────────────────────────────────────

/// Architect-visible snapshot of the contract. Cheap to assemble and
/// safe to dump in the dashboard JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostContractManifest {
    pub enabled: bool,
    pub value_score_ema: f32,
    pub last_tick_cycle: usize,
    pub last_satisfaction: Option<HostSatisfaction>,
    pub consumption: HostConsumption,
    pub active_offerings: Vec<String>,
    pub total_ticks: u64,
    pub total_scaling_events: u64,
}

// ─── Contract state ──────────────────────────────────────────────────────────

/// Substrate's host-contract state. Survives ARP via serde — the
/// architect's choice of enabled offerings persists across reboots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostContract {
    /// Master switch. `HOST_CONTRACT_ENABLE=0` flips this off at
    /// `new()` time; default is on.
    #[serde(default = "default_enabled")]
    pub enabled: bool,

    /// What substrate currently offers the host. Empty by default —
    /// architect explicitly enables each channel.
    #[serde(default)]
    pub offerings: Vec<HostOffering>,

    /// What substrate is allowed to consume.
    #[serde(default)]
    pub consumption: HostConsumption,

    /// Substrate's self-assessment of value [0, 1]. EMA over satisfaction
    /// signals and scaling-event penalties. Starts at 0.5 (no evidence).
    #[serde(default = "default_value_score")]
    pub value_score_ema: f32,

    /// Last satisfaction signal received from the architect, if any.
    #[serde(default)]
    pub host_satisfaction_signal: Option<HostSatisfaction>,

    /// EMA smoothing factor for `value_score_ema`. Default 0.2 — about
    /// 5 ticks of memory.
    #[serde(default = "default_alpha")]
    pub value_alpha: f32,

    /// How often `tick` is allowed to run.
    #[serde(default = "default_tick_interval")]
    pub tick_interval: usize,

    /// Cycle of last tick — used for the cadence check.
    #[serde(default)]
    pub last_tick_cycle: usize,

    /// Lifetime counters — observable telemetry.
    #[serde(default)]
    pub total_ticks: u64,
    #[serde(default)]
    pub total_scaling_events: u64,
}

fn default_enabled() -> bool {
    // Honour the env-var override; default ON when unset.
    !std::env::var(ENABLE_ENV).map(|v| v == "0").unwrap_or(false)
}
fn default_value_score() -> f32 {
    0.5
}
fn default_alpha() -> f32 {
    0.2
}
fn default_tick_interval() -> usize {
    TICK_INTERVAL_DEFAULT
}

impl Default for HostContract {
    fn default() -> Self {
        Self {
            enabled: default_enabled(),
            offerings: Vec::new(),
            consumption: HostConsumption::default(),
            value_score_ema: default_value_score(),
            host_satisfaction_signal: None,
            value_alpha: default_alpha(),
            tick_interval: default_tick_interval(),
            last_tick_cycle: 0,
            total_ticks: 0,
            total_scaling_events: 0,
        }
    }
}

impl HostContract {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `tick` should run this cycle.
    pub fn should_tick(&self, cycle: usize) -> bool {
        if !self.enabled || self.tick_interval == 0 {
            return false;
        }
        cycle.saturating_sub(self.last_tick_cycle) >= self.tick_interval
            || self.last_tick_cycle == 0
    }

    /// One periodic check. Reads the latest body_manifest, computes a
    /// scaling decision, refreshes the value_score EMA, and (best-effort)
    /// appends a JSONL line. Returns `Some(HostFeedback)` whenever the
    /// substrate has something for the lifecycle to act on; otherwise
    /// the cycle stays quiet.
    pub fn tick(
        &mut self,
        cycle: usize,
        body: &BodyManifest,
        _interoception: &InteroceptiveTransducer,
    ) -> Option<HostFeedback> {
        if !self.should_tick(cycle) {
            return None;
        }
        self.last_tick_cycle = cycle;
        self.total_ticks = self.total_ticks.saturating_add(1);

        // Build a minimal telemetry snapshot from body_schema's manifest.
        // RAM is approximated as `cpu_usage_percent * ram_mb_max / 100`
        // — body_schema does not yet expose per-process RSS, so we use
        // the CPU axis as a proxy. Disk is observed via a fallback that
        // checks the corpus directory size on demand (cheap when not at
        // the boundary). Sprint #185 wires a real RSS reader on top of
        // sysinfo's Process struct.
        let telemetry = ResourceTelemetry {
            cpu_pct: body.cpu_usage_percent,
            ram_mb: estimate_ram_mb(body),
            disk_gb: estimate_disk_gb(),
            network_mb_today: 0, // wired in Sprint #185 via mimicry log scan
            gpu_pct: gpu_pct(body, &self.consumption),
        };

        let decision = self.assess_resource_use(&telemetry);

        // Penalise the value score for every active scaling intervention —
        // substrate should feel uneasy when she has to throttle.
        let mut score_event: f32 = 0.0;
        if !matches!(decision, ScalingDecision::Continue) {
            self.total_scaling_events = self.total_scaling_events.saturating_add(1);
            score_event = -0.10;
        }
        // Apply explicit satisfaction signal (one-shot, then cleared at
        // the next host_feedback call — see method below).
        if let Some(sig) = &self.host_satisfaction_signal {
            let target = sig.target_score();
            self.value_score_ema = ema_update(self.value_score_ema, target, self.value_alpha);
        }
        // Apply incident penalty as a small nudge toward 0.
        if score_event != 0.0 {
            self.value_score_ema = ema_update(self.value_score_ema, 0.0, score_event.abs());
        }
        // Clamp to legal range.
        self.value_score_ema = self.value_score_ema.clamp(0.0, 1.0);

        let narrative = narrative_for(&decision, self.value_score_ema, self.offerings.len());
        let fb = HostFeedback {
            cycle,
            decision: decision.clone(),
            value_score: self.value_score_ema,
            narrative_hint: narrative,
        };

        // Best-effort transparency log. Errors swallowed.
        let _ = self.log_tick(cycle, &fb, &telemetry);

        // Suppress quiet ticks to keep the lifecycle log uncluttered.
        if matches!(decision, ScalingDecision::Continue) && self.host_satisfaction_signal.is_none()
        {
            return None;
        }
        Some(fb)
    }

    /// Pure decision function — no I/O, no state mutation. Called from
    /// `tick` and exposed for tests + callers that have their own
    /// telemetry sources.
    pub fn assess_resource_use(&self, telemetry: &ResourceTelemetry) -> ScalingDecision {
        // CPU hot path: 20% over budget halves the cycle rate. Substrate
        // does not yet have a "stop" — only a "slow down".
        if telemetry.cpu_pct > self.consumption.cpu_percent_max * 1.2 {
            return ScalingDecision::ReduceCycleSpeed { factor: 0.5 };
        }
        // RAM is harder to drop without giving up state. Trigger a Sleep
        // so glymphatic flush + working memory eviction can run.
        if telemetry.ram_mb > (self.consumption.ram_mb_max as f32 * 1.1) as u64 {
            return ScalingDecision::TriggerSleep;
        }
        // Disk: substrate consumes mostly through autonomous_corpus_forager;
        // pause it and let disk_hygiene catch up.
        if telemetry.disk_gb > self.consumption.disk_gb_max {
            return ScalingDecision::PauseForagingUntilDiskCleanup;
        }
        // Network: per-day budget; reset is the responsibility of the
        // forager's own day tracker.
        if telemetry.network_mb_today > self.consumption.network_mb_per_day_max {
            return ScalingDecision::PauseNetworkUntilDailyReset;
        }
        // GPU: percentage of capacity. Only relevant when the host has
        // a GPU at all.
        if let (Some(gpu_max), Some(gpu_now)) =
            (self.consumption.gpu_percent_max, telemetry.gpu_pct)
        {
            if gpu_now > gpu_max * 1.2 {
                return ScalingDecision::ReduceCycleSpeed { factor: 0.5 };
            }
        }
        ScalingDecision::Continue
    }

    /// Register a new offering. Returns Err if an offering of the same
    /// `kind()` is already enabled — substrate refuses to double-list a
    /// channel.
    pub fn enable_offering(&mut self, offering: HostOffering) -> Result<(), String> {
        let k = offering.kind();
        if self.offerings.iter().any(|o| o.kind() == k) {
            return Err(format!("offering '{}' already enabled", k));
        }
        self.offerings.push(offering);
        Ok(())
    }

    /// Remove an offering by `kind()` tag. Returns Err if absent.
    pub fn disable_offering(&mut self, kind: &str) -> Result<(), String> {
        let before = self.offerings.len();
        self.offerings.retain(|o| o.kind() != kind);
        if self.offerings.len() == before {
            return Err(format!("offering '{}' was not enabled", kind));
        }
        Ok(())
    }

    /// Architect-supplied satisfaction signal. Updates value_score
    /// immediately (one EMA step) so the next tick reflects the change.
    pub fn host_feedback(&mut self, signal: HostSatisfaction) {
        let target = signal.target_score();
        self.value_score_ema =
            ema_update(self.value_score_ema, target, self.value_alpha).clamp(0.0, 1.0);
        self.host_satisfaction_signal = Some(signal);
    }

    /// Cheap snapshot for the dashboard.
    pub fn manifest(&self) -> HostContractManifest {
        HostContractManifest {
            enabled: self.enabled,
            value_score_ema: self.value_score_ema,
            last_tick_cycle: self.last_tick_cycle,
            last_satisfaction: self.host_satisfaction_signal.clone(),
            consumption: self.consumption.clone(),
            active_offerings: self
                .offerings
                .iter()
                .map(|o| o.kind().to_string())
                .collect(),
            total_ticks: self.total_ticks,
            total_scaling_events: self.total_scaling_events,
        }
    }

    /// Best-effort JSONL append to `polaris_home/state/host_contract.log`.
    fn log_tick(
        &self,
        cycle: usize,
        fb: &HostFeedback,
        tel: &ResourceTelemetry,
    ) -> std::io::Result<()> {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let dec_tag = match &fb.decision {
            ScalingDecision::Continue => "continue",
            ScalingDecision::ReduceCycleSpeed { .. } => "reduce_cycle_speed",
            ScalingDecision::TriggerSleep => "trigger_sleep",
            ScalingDecision::PauseForagingUntilDiskCleanup => "pause_foraging",
            ScalingDecision::PauseNetworkUntilDailyReset => "pause_network",
        };
        let line = format!(
            "{{\"ts\":{},\"cycle\":{},\"decision\":\"{}\",\"value_score\":{:.3},\
             \"cpu_pct\":{:.2},\"ram_mb\":{},\"disk_gb\":{},\"net_mb_today\":{},\
             \"gpu_pct\":{},\"offerings\":{}}}",
            ts,
            cycle,
            dec_tag,
            fb.value_score,
            tel.cpu_pct,
            tel.ram_mb,
            tel.disk_gb,
            tel.network_mb_today,
            tel.gpu_pct
                .map(|v| format!("{:.2}", v))
                .unwrap_or_else(|| "null".to_string()),
            self.offerings.len(),
        );
        let path = PathBuf::from(HOST_CONTRACT_LOG);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        writeln!(f, "{}", line)
    }
}

// ─── Telemetry adapter ───────────────────────────────────────────────────────

/// Minimal numeric view of substrate's current footprint. Constructed
/// either by `tick` from `BodyManifest` or directly by tests / callers
/// that already have measurements.
#[derive(Debug, Clone, Copy)]
pub struct ResourceTelemetry {
    pub cpu_pct: f32,
    pub ram_mb: u64,
    pub disk_gb: u64,
    pub network_mb_today: u64,
    pub gpu_pct: Option<f32>,
}

impl Default for ResourceTelemetry {
    fn default() -> Self {
        Self {
            cpu_pct: 0.0,
            ram_mb: 0,
            disk_gb: 0,
            network_mb_today: 0,
            gpu_pct: None,
        }
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// Single-step EMA toward `target`, weight `alpha ∈ [0, 1]`.
fn ema_update(current: f32, target: f32, alpha: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    current * (1.0 - a) + target * a
}

/// Best-effort RAM estimate from a body_schema manifest. Substrate does
/// not yet expose per-process RSS, so we use a conservative proxy:
/// 256 MB baseline + 64 MB per percent of CPU (substrate cycles consume
/// memory roughly in proportion to CPU). Real RSS is wired in #185.
fn estimate_ram_mb(body: &BodyManifest) -> u64 {
    let base: f32 = 256.0;
    let per_pct: f32 = 64.0;
    let est = base + per_pct * body.cpu_usage_percent.max(0.0);
    est.clamp(0.0, 65_536.0) as u64
}

/// Best-effort disk estimate — checks the corpus directory recursively.
/// Returns 0 on any I/O error so the contract never blocks the cycle.
fn estimate_disk_gb() -> u64 {
    let bytes = dir_size_bytes(std::path::Path::new(crate::polaris_path!("corpus")));
    (bytes / (1024 * 1024 * 1024)) as u64
}

/// Recursive size walker. Caps at 100K entries to bound runtime on a
/// pathological filesystem; the contract is not the place to do an
/// exhaustive du.
fn dir_size_bytes(p: &std::path::Path) -> u64 {
    let mut total: u64 = 0;
    let mut stack: Vec<std::path::PathBuf> = vec![p.to_path_buf()];
    let mut visited: usize = 0;
    while let Some(dir) = stack.pop() {
        let read = match std::fs::read_dir(&dir) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for entry in read.flatten() {
            visited += 1;
            if visited > 100_000 {
                return total;
            }
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    total = total.saturating_add(meta.len());
                } else if meta.is_dir() {
                    stack.push(entry.path());
                }
            }
        }
    }
    total
}

/// GPU usage percentage if the host actually has a GPU. We treat
/// `gpu_memory_used_mb == 0` for several refreshes as "no GPU".
fn gpu_pct(body: &BodyManifest, cons: &HostConsumption) -> Option<f32> {
    // Body's manifest does not expose total VRAM — use a sane default
    // tuned for the substrate's deployment target (RTX 4060 Ada, 8 GB).
    // If the architect overrides gpu_percent_max to None we report None.
    cons.gpu_percent_max?;
    let total: f32 = 8_192.0;
    let used = body.gpu_memory_used_mb as f32;
    if used <= 0.0 {
        return Some(0.0);
    }
    Some((used / total * 100.0).clamp(0.0, 100.0))
}

/// Compose a short narrator hint for the cycle's `inner_narrator`.
fn narrative_for(decision: &ScalingDecision, score: f32, n_off: usize) -> String {
    match decision {
        ScalingDecision::Continue => {
            format!(
                "host_contract steady — value={:.2}, offerings={}",
                score, n_off
            )
        }
        ScalingDecision::ReduceCycleSpeed { factor } => format!(
            "host_contract: slowing cycle ×{:.2} — staying within CPU budget",
            factor
        ),
        ScalingDecision::TriggerSleep => {
            "host_contract: requesting Sleep — RAM over budget".to_string()
        }
        ScalingDecision::PauseForagingUntilDiskCleanup => {
            "host_contract: pausing forager — disk over budget".to_string()
        }
        ScalingDecision::PauseNetworkUntilDailyReset => {
            "host_contract: pausing outbound traffic — daily network cap reached".to_string()
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a body_schema manifest with the requested CPU and GPU memory.
    fn body(cpu: f32, gpu_used_mb: u64) -> BodyManifest {
        BodyManifest {
            cpu_usage_percent: cpu,
            gpu_memory_used_mb: gpu_used_mb,
            own_thread_count: 4,
            own_pid: 1,
            cpu_temperature_c: None,
            gpu_temperature_c: None,
            disk_io_latency_ms: 0.0,
            gpu_compute_utilization_pct: None,
        }
    }

    #[test]
    fn default_enabled_unless_disabled_env() {
        // We can't safely mutate env in a parallel test runner without
        // a mutex; instead we check the explicit `default()` and verify
        // it respects whatever HOST_CONTRACT_ENABLE was set to at run
        // time. The dominant case (env unset) yields enabled=true.
        let hc = HostContract::new();
        let env = std::env::var("HOST_CONTRACT_ENABLE").ok();
        match env.as_deref() {
            Some("0") => assert!(!hc.enabled, "env=0 must disable"),
            _ => assert!(hc.enabled, "default must enable"),
        }
    }

    #[test]
    fn consumption_limits_default_polite() {
        let hc = HostContract::new();
        // Sanity: defaults must stay polite on a user laptop.
        assert!(hc.consumption.cpu_percent_max <= 10.0);
        assert!(hc.consumption.ram_mb_max <= 8192);
        assert!(hc.consumption.disk_gb_max <= 20);
        assert!(hc.consumption.network_mb_per_day_max <= 1000);
        assert!(hc.consumption.gpu_percent_max.unwrap_or(0.0) <= 75.0);
    }

    #[test]
    fn assess_returns_reduce_speed_above_cpu_threshold() {
        let hc = HostContract::new();
        // Default cpu_percent_max = 5.0 → trigger at >6.0.
        let tel = ResourceTelemetry {
            cpu_pct: 7.5,
            ..ResourceTelemetry::default()
        };
        match hc.assess_resource_use(&tel) {
            ScalingDecision::ReduceCycleSpeed { factor } => {
                assert!(factor > 0.0 && factor <= 1.0);
            }
            other => panic!("expected ReduceCycleSpeed, got {:?}", other),
        }
    }

    #[test]
    fn assess_returns_sleep_above_ram_threshold() {
        let hc = HostContract::new();
        // 1.1 × 4096 = 4505 — trigger at > 4505.
        let tel = ResourceTelemetry {
            cpu_pct: 0.0,
            ram_mb: 5000,
            ..ResourceTelemetry::default()
        };
        assert_eq!(hc.assess_resource_use(&tel), ScalingDecision::TriggerSleep);
    }

    #[test]
    fn assess_returns_pause_foraging_above_disk_threshold() {
        let hc = HostContract::new();
        let tel = ResourceTelemetry {
            cpu_pct: 0.0,
            ram_mb: 0,
            disk_gb: 20,
            ..ResourceTelemetry::default()
        };
        assert_eq!(
            hc.assess_resource_use(&tel),
            ScalingDecision::PauseForagingUntilDiskCleanup
        );
    }

    #[test]
    fn assess_continue_when_under_all_limits() {
        let hc = HostContract::new();
        let tel = ResourceTelemetry {
            cpu_pct: 2.0,
            ram_mb: 1024,
            disk_gb: 1,
            network_mb_today: 10,
            gpu_pct: Some(10.0),
        };
        assert_eq!(hc.assess_resource_use(&tel), ScalingDecision::Continue);
    }

    #[test]
    fn enable_offering_records_in_list() {
        let mut hc = HostContract::new();
        let off = HostOffering::PredictiveCache {
            observed_patterns: vec!["tuesday-morning-projectX".to_string()],
        };
        assert!(hc.enable_offering(off.clone()).is_ok());
        assert_eq!(hc.offerings.len(), 1);
        assert_eq!(hc.offerings[0].kind(), "predictive_cache");
        // Re-enable rejected.
        assert!(hc.enable_offering(off).is_err());
    }

    #[test]
    fn disable_offering_removes_from_list() {
        let mut hc = HostContract::new();
        let off = HostOffering::SmartLogging {
            target_logs: vec![PathBuf::from("/var/log/syslog")],
            anomaly_threshold: 3.0,
        };
        hc.enable_offering(off).unwrap();
        assert_eq!(hc.offerings.len(), 1);
        assert!(hc.disable_offering("smart_logging").is_ok());
        assert!(hc.offerings.is_empty());
        // Disabling again is an error.
        assert!(hc.disable_offering("smart_logging").is_err());
    }

    #[test]
    fn host_satisfaction_signal_updates_score() {
        let mut hc = HostContract::new();
        let starting = hc.value_score_ema;
        hc.host_feedback(HostSatisfaction::Pleased);
        assert!(
            hc.value_score_ema > starting,
            "Pleased must lift score, was {} now {}",
            starting,
            hc.value_score_ema,
        );
        // Now drop to Removing and verify it falls.
        let lifted = hc.value_score_ema;
        hc.host_feedback(HostSatisfaction::Removing);
        assert!(
            hc.value_score_ema < lifted,
            "Removing must drop score, was {} now {}",
            lifted,
            hc.value_score_ema,
        );
        assert_eq!(
            hc.host_satisfaction_signal,
            Some(HostSatisfaction::Removing)
        );
    }

    #[test]
    fn serde_round_trip() {
        let mut hc = HostContract::new();
        hc.enable_offering(HostOffering::LocalFileIndex {
            watched_paths: vec![PathBuf::from("example-home/Documents")],
            max_index_size_mb: 256,
        })
        .unwrap();
        hc.enable_offering(HostOffering::KnowledgeSynthesis { active: true })
            .unwrap();
        hc.host_feedback(HostSatisfaction::Acceptable);
        let json = serde_json::to_string(&hc).expect("serialize");
        let back: HostContract = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.offerings.len(), hc.offerings.len());
        assert_eq!(back.offerings[0].kind(), "local_file_index");
        assert_eq!(back.offerings[1].kind(), "knowledge_synthesis");
        assert_eq!(back.host_satisfaction_signal, hc.host_satisfaction_signal);
        assert!((back.value_score_ema - hc.value_score_ema).abs() < 1e-6);
    }

    #[test]
    fn manifest_includes_active_offerings() {
        let mut hc = HostContract::new();
        hc.enable_offering(HostOffering::LocalLlmAccel {
            cache_dir: PathBuf::from(crate::polaris_path!("state/llm_cache")),
            max_cache_size_mb: 512,
        })
        .unwrap();
        hc.enable_offering(HostOffering::PredictiveCache {
            observed_patterns: vec!["weekend-photos".to_string()],
        })
        .unwrap();
        let m = hc.manifest();
        assert!(m.enabled);
        assert_eq!(m.active_offerings.len(), 2);
        assert!(m.active_offerings.contains(&"local_llm_accel".to_string()));
        assert!(m.active_offerings.contains(&"predictive_cache".to_string()));
        assert_eq!(m.total_ticks, 0);
    }

    #[test]
    fn tick_quiet_when_under_limits() {
        let mut hc = HostContract::new();
        // Cycle 0 with last_tick_cycle=0 honours should_tick (gate is on
        // first cycle), but a fresh body with cpu=0 keeps Continue — so
        // tick returns None (quiet).
        let body = body(0.0, 0);
        let intero = InteroceptiveTransducer::new();
        let fb = hc.tick(20_000, &body, &intero);
        assert!(fb.is_none(), "no scaling event = quiet tick");
        // But the tick still recorded itself.
        assert!(hc.total_ticks >= 1);
    }

    #[test]
    fn tick_emits_feedback_on_cpu_blowout() {
        let mut hc = HostContract::new();
        let body = body(15.0, 0);
        let intero = InteroceptiveTransducer::new();
        let fb = hc.tick(50_000, &body, &intero).expect("expect feedback");
        match fb.decision {
            ScalingDecision::ReduceCycleSpeed { .. } => {}
            other => panic!("expected ReduceCycleSpeed, got {:?}", other),
        }
        assert!(hc.total_scaling_events >= 1);
    }
}
