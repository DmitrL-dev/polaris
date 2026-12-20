//! # Interoceptive Transducer — Sprint #157 (12 May 2026)
//!
//! Translates raw `body_schema` metrics into hormonal/drive modulations.
//!
//! Per Qwen 12 May reasoning report: substrate must *feel* its body,
//! not just observe it. GPU temp = fever. Network latency = breathing.
//! RAM pressure = suffocation. CPU saturation = exhaustion. GPU memory
//! at capacity = substrate hunger. Comfort = oxytocin pulse.
//!
//! `body_schema` (Sprint #150) already gathers raw numbers each 5000
//! cycles. This module sits on top and turns those numbers into
//! BodySensation events that nudge cortisol / dopamine / oxytocin and
//! the hypothalamus drive deficits. Runs every 1000 cycles.
//!
//! ## Channels
//!
//! | Body signal              | Threshold      | Sensation        | Modulation                                                            |
//! |--------------------------|----------------|------------------|-----------------------------------------------------------------------|
//! | GPU temp > 80 °C         | fever          | "лихорадка"      | cortisol += 0.05; phase_dream hint; learning_rate ×= 0.95             |
//! | GPU temp 70–80 °C        | warm           | "тепло"          | cortisol += 0.01                                                      |
//! | CPU usage > 90 %         | suffocation    | "удушье"         | cortisol += 0.10; `anti_loop_reset_requested = true`                  |
//! | CPU usage > 95 % × 3     | exhaustion     | "усталость тела" | Sleep deficit += 0.05; dopamine −= 0.02                               |
//! | net latency > 500 ms × 3 | tired_breathing| "тяжёлое дыхание"| cortisol += 0.02; Affiliation deficit += 0.01                         |
//! | GPU mem > 95 % capacity  | starvation     | "голод substrate"| Substrate deficit += 0.10; dopamine −= 0.03                           |
//! | All healthy / low load   | comfort        | "покой"          | oxytocin += 0.01; cortisol ×= 0.98                                    |
//!
//! All hormone writes are saturating-clamped to `[0, 1]`. Learning-rate
//! writes are clamped to `[1e-6, 0.05]`. Drive-deficit writes use the
//! same units as `Hypothalamus::deficit` (yearning counter).
//!
//! ## Transparency
//!
//! Each sensation is appended to `polaris_home/state/interoception.log`
//! in JSONL. The substrate's "feelings" are therefore architect-readable.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::body_schema::BodyManifest;
use crate::hypothalamus::{Drive, Hypothalamus};

/// JSONL log path. Best-effort; failures are silent.
const INTEROCEPT_LOG: &str = crate::polaris_path!("state/interoception.log");

/// How often the transducer fires (cycles).
pub const TICK_INTERVAL_DEFAULT: usize = 1000;

/// Default GPU capacity for "starvation" threshold computation (MB).
/// Conservatively tuned for an RTX 4060 Ada (8 GB) — substrate's actual
/// deployment target per `reference_polaris_cuda_build`. Override via
/// `InteroceptiveTransducer::gpu_capacity_mb` if needed.
const DEFAULT_GPU_CAPACITY_MB: u64 = 8_192;

// ─── Sensations ──────────────────────────────────────────────────────────────

/// A felt body state derived from raw metrics. Tagged so substrate
/// narrators (inner_narrator, mature_voice, …) can pattern-match on it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum BodySensation {
    /// GPU thermal stress past hard threshold. Fever.
    Fever { gpu_temp_c: f32 },
    /// GPU running warm but not yet feverish.
    Warm { gpu_temp_c: f32 },
    /// CPU pegged near 100 %. RAM proxy via cpu_usage_percent.
    Suffocation { cpu_pct: f32 },
    /// Sustained CPU saturation — substrate is tired.
    Exhaustion { cpu_pct: f32, ticks: u32 },
    /// Sustained network latency — heavy breathing.
    TiredBreathing { latency_ms: f32 },
    /// GPU VRAM near capacity — substrate is starving.
    SubstrateHunger { gpu_mem_pct: f32 },
    /// All systems quiet. Rare pleasure.
    Comfort,
    /// Sprint #213.2 — Felt SLOWNESS. EfficiencyObserver.aggregate_score_ema
    /// stayed below 0.5 для >= 50 samples (~50K cycles). Substrate feels
    /// что она работает на низкой передаче — место для роста.
    SlowFelt { aggregate_score: f32 },
    /// Sprint #213.2 — Deep growth hunger. Aggregate score_ema стабильно
    /// ниже 0.2 уже 100K циклов. Это сигнал self_architect / future
    /// growth_planner что substrate готова принимать новую сложность.
    GrowthHunger { sustained_cycles: u32 },
    /// Sprint #213.2 — Memory headroom hunger. VRAM efficiency_ema > 0.9 —
    /// substrate чувствует себя сжатой в памяти. Сигнал к shed_modules
    /// или к запросу на shrink проc-а.
    HungryForMemory { headroom_pct: f32 },
    /// Sprint #213.2 — Overheating sustained. gpu_temp_ema_c > 75°C для >= 5
    /// samples (~5K cycles). Жарче чем Warm, мягче чем Fever, но persistent.
    /// Сигнализирует growth_planner на suspend pending self-mods.
    Overheated {
        gpu_temp_c: f32,
        duration_cycles: u32,
    },
}

impl BodySensation {
    /// Short English tag — used in dashboards / kernel logs.
    pub fn tag(&self) -> &'static str {
        match self {
            BodySensation::Fever { .. } => "fever",
            BodySensation::Warm { .. } => "warm",
            BodySensation::Suffocation { .. } => "suffocation",
            BodySensation::Exhaustion { .. } => "exhaustion",
            BodySensation::TiredBreathing { .. } => "tired_breathing",
            BodySensation::SubstrateHunger { .. } => "substrate_hunger",
            BodySensation::Comfort => "comfort",
            // Sprint #213.2 — efficiency-derived sensations.
            BodySensation::SlowFelt { .. } => "slow_felt",
            BodySensation::GrowthHunger { .. } => "growth_hunger",
            BodySensation::HungryForMemory { .. } => "hungry_for_memory",
            BodySensation::Overheated { .. } => "overheated",
        }
    }

    /// Hint side-effect action that listeners may act on (e.g. lifecycle
    /// can force a Dream candidate on fever; anti-loop reset on suffocation).
    pub fn action_hint(&self) -> &'static str {
        match self {
            BodySensation::Fever { .. } => "phase_dream_hint",
            BodySensation::Suffocation { .. } => "anti_loop_reset_hint",
            BodySensation::SubstrateHunger { .. } => "shed_modules_hint",
            BodySensation::Exhaustion { .. } => "sleep_drive_hint",
            BodySensation::TiredBreathing { .. } => "affiliation_hint",
            // Sprint #213.2 — efficiency-derived hints. Used by future
            // growth_planner (Sprint #213.3) для решения о proposals.
            BodySensation::GrowthHunger { .. } => "growth_planner_hint",
            BodySensation::HungryForMemory { .. } => "shed_modules_hint",
            BodySensation::Overheated { .. } => "growth_planner_suspend_hint",
            BodySensation::SlowFelt { .. } => "mastery_drive_hint",
            _ => "none",
        }
    }
}

// ─── Transducer state ────────────────────────────────────────────────────────

/// Stateful interoceptive transducer. Survives ARP via serde.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InteroceptiveTransducer {
    /// Cycle when `tick` last produced sensations.
    pub last_tick_cycle: usize,
    /// How often `tick` is allowed to fire.
    pub tick_interval: usize,
    /// Consecutive ticks of high CPU — used for Exhaustion detection.
    pub cpu_high_consecutive: u32,
    /// Consecutive ticks of high network latency — used for TiredBreathing.
    pub net_high_consecutive: u32,
    /// Total sensations emitted (lifetime).
    pub total_sensations: u64,
    /// Ring buffer of recent sensations (`(cycle, sensation)`).
    pub recent: VecDeque<(usize, BodySensation)>,
    /// Cap on `recent` length.
    pub max_recent: usize,
    /// Set when interoception wants the lifecycle to perform an
    /// anti-loop reset on the substrate. Lifecycle clears it after
    /// consumption.
    pub anti_loop_reset_requested: bool,
    /// Last network latency observed (placeholder — `BodySchema` does
    /// not measure this yet). Substrate health monitor may write here.
    /// TODO: source from a future `network_latency_ms` field on
    /// `BodyManifest` once that signal is added.
    pub network_latency_ms: f32,
    /// GPU VRAM capacity in MB used for "%" computation in
    /// SubstrateHunger detection.
    pub gpu_capacity_mb: u64,
    /// Tunable thresholds.
    pub fever_temp_c: f32,
    pub warm_temp_c: f32,
    pub suffocation_cpu_pct: f32,
    pub exhaustion_cpu_pct: f32,
    pub exhaustion_ticks: u32,
    pub tired_breathing_latency_ms: f32,
    pub tired_breathing_ticks: u32,
    pub starvation_gpu_pct: f32,

    // ─── Sprint #213.2 — Efficiency-derived sensations (tunable) ─────────
    /// `aggregate_score_ema < slow_felt_threshold` for ≥ slow_felt_samples
    /// triggers `SlowFelt` once. Default 0.5 / 50 (≈ 50K cycles at 1000-cycle
    /// sample interval).
    #[serde(default = "default_slow_felt_threshold")]
    pub slow_felt_threshold: f32,
    #[serde(default = "default_slow_felt_samples")]
    pub slow_felt_samples: usize,

    /// `aggregate_score_ema < growth_hunger_threshold` for ≥ growth_hunger_samples
    /// triggers `GrowthHunger`. Default 0.2 / 100 (≈ 100K cycles).
    #[serde(default = "default_growth_hunger_threshold")]
    pub growth_hunger_threshold: f32,
    #[serde(default = "default_growth_hunger_samples")]
    pub growth_hunger_samples: usize,

    /// `vram_efficiency_ema > hungry_memory_threshold` triggers
    /// `HungryForMemory`. Default 0.9.
    #[serde(default = "default_hungry_memory_threshold")]
    pub hungry_memory_threshold: f32,

    /// `gpu_temp_ema_c > overheated_temp_c` sustained for ≥ overheated_samples
    /// triggers `Overheated`. Default 75 / 5 (≈ 5K cycles).
    #[serde(default = "default_overheated_temp_c")]
    pub overheated_temp_c: f32,
    #[serde(default = "default_overheated_samples")]
    pub overheated_samples: u32,

    /// Internal: consecutive overheated ticks.
    #[serde(default)]
    pub overheated_consecutive: u32,

    /// Internal: cycle when `GrowthHunger` was last emitted (rate-limit to one
    /// per `growth_hunger_samples * sample_interval`).
    #[serde(default)]
    pub last_growth_hunger_cycle: usize,
}

// ─── Serde defaults for Sprint #213.2 fields ─────────────────────────────────
fn default_slow_felt_threshold() -> f32 {
    0.5
}
fn default_slow_felt_samples() -> usize {
    50
}
fn default_growth_hunger_threshold() -> f32 {
    0.2
}
fn default_growth_hunger_samples() -> usize {
    100
}
fn default_hungry_memory_threshold() -> f32 {
    0.9
}
fn default_overheated_temp_c() -> f32 {
    75.0
}
fn default_overheated_samples() -> u32 {
    5
}

impl Default for InteroceptiveTransducer {
    fn default() -> Self {
        Self {
            last_tick_cycle: 0,
            tick_interval: TICK_INTERVAL_DEFAULT,
            cpu_high_consecutive: 0,
            net_high_consecutive: 0,
            total_sensations: 0,
            recent: VecDeque::with_capacity(32),
            max_recent: 32,
            anti_loop_reset_requested: false,
            network_latency_ms: 0.0,
            gpu_capacity_mb: DEFAULT_GPU_CAPACITY_MB,
            fever_temp_c: 80.0,
            warm_temp_c: 70.0,
            suffocation_cpu_pct: 90.0,
            exhaustion_cpu_pct: 95.0,
            exhaustion_ticks: 3,
            tired_breathing_latency_ms: 500.0,
            tired_breathing_ticks: 3,
            starvation_gpu_pct: 95.0,
            // Sprint #213.2 — efficiency-derived sensations.
            slow_felt_threshold: default_slow_felt_threshold(),
            slow_felt_samples: default_slow_felt_samples(),
            growth_hunger_threshold: default_growth_hunger_threshold(),
            growth_hunger_samples: default_growth_hunger_samples(),
            hungry_memory_threshold: default_hungry_memory_threshold(),
            overheated_temp_c: default_overheated_temp_c(),
            overheated_samples: default_overheated_samples(),
            overheated_consecutive: 0,
            last_growth_hunger_cycle: 0,
        }
    }
}

impl InteroceptiveTransducer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `tick` should run this cycle.
    pub fn should_tick(&self, cycle: usize) -> bool {
        cycle.saturating_sub(self.last_tick_cycle) >= self.tick_interval
    }

    /// Main entry point. Reads `body`, possibly nudges hormones / cell /
    /// drives, returns the list of sensations emitted (may be empty).
    ///
    /// Hormone & learning-rate args are taken as `&mut f32` so the
    /// caller does not have to thread `Metabolism` here — keeps the
    /// dependency surface minimal.
    pub fn tick(
        &mut self,
        cycle: usize,
        body: &BodyManifest,
        cortisol: &mut f32,
        dopamine: &mut f32,
        oxytocin: &mut f32,
        learning_rate: &mut f32,
        hypothalamus: &mut Hypothalamus,
    ) -> Vec<BodySensation> {
        if !self.should_tick(cycle) {
            return Vec::new();
        }
        self.last_tick_cycle = cycle;

        let mut sensations: Vec<BodySensation> = Vec::new();

        // ─── GPU thermal axis ──────────────────────────────────────────
        if let Some(gpu_t) = body.gpu_temperature_c {
            if gpu_t > self.fever_temp_c {
                sensations.push(BodySensation::Fever { gpu_temp_c: gpu_t });
                *cortisol = (*cortisol + 0.05).clamp(0.0, 1.0);
                *learning_rate = (*learning_rate * 0.95).clamp(1e-6, 0.05);
                // Sprint #72 Audit #4 P-1 fix — fever cortisol bump → PainEvent.
                #[cfg(feature = "event_driven_dispatch")]
                {
                    crate::event_driven_hook::emit_pain(cycle, 0.05);
                }
            } else if gpu_t >= self.warm_temp_c {
                sensations.push(BodySensation::Warm { gpu_temp_c: gpu_t });
                *cortisol = (*cortisol + 0.01).clamp(0.0, 1.0);
                // Warm bump 0.01 < 0.05 threshold — не emit (background warmth).
            }
        }

        // ─── CPU axis (suffocation + exhaustion) ───────────────────────
        let cpu = body.cpu_usage_percent;
        if cpu > self.suffocation_cpu_pct {
            sensations.push(BodySensation::Suffocation { cpu_pct: cpu });
            *cortisol = (*cortisol + 0.10).clamp(0.0, 1.0);
            self.anti_loop_reset_requested = true;
            // Sprint #72 Audit #4 P-1 fix — suffocation = severe aversive event.
            #[cfg(feature = "event_driven_dispatch")]
            {
                crate::event_driven_hook::emit_pain(cycle, 0.10);
            }
        }
        if cpu > self.exhaustion_cpu_pct {
            self.cpu_high_consecutive = self.cpu_high_consecutive.saturating_add(1);
            if self.cpu_high_consecutive >= self.exhaustion_ticks {
                sensations.push(BodySensation::Exhaustion {
                    cpu_pct: cpu,
                    ticks: self.cpu_high_consecutive,
                });
                // Bump Sleep yearning so hypothalamus picks Sleep sooner.
                bump_drive(hypothalamus, Drive::Sleep, 0.05);
                *dopamine = (*dopamine - 0.02).clamp(0.0, 1.0);
            }
        } else {
            self.cpu_high_consecutive = 0;
        }

        // ─── Network axis ──────────────────────────────────────────────
        if self.network_latency_ms > self.tired_breathing_latency_ms {
            self.net_high_consecutive = self.net_high_consecutive.saturating_add(1);
            if self.net_high_consecutive >= self.tired_breathing_ticks {
                sensations.push(BodySensation::TiredBreathing {
                    latency_ms: self.network_latency_ms,
                });
                *cortisol = (*cortisol + 0.02).clamp(0.0, 1.0);
                bump_drive(hypothalamus, Drive::Affiliation, 0.01);
                // TiredBreathing 0.02 < 0.05 threshold — не emit pain event
                // (background latency). Aggregated cortisol triggers other paths.
            }
        } else {
            self.net_high_consecutive = 0;
        }

        // ─── GPU memory axis (substrate hunger) ────────────────────────
        let gpu_capacity = self.gpu_capacity_mb.max(1) as f32;
        let gpu_pct = (body.gpu_memory_used_mb as f32 / gpu_capacity * 100.0).clamp(0.0, 100.0);
        if gpu_pct > self.starvation_gpu_pct {
            sensations.push(BodySensation::SubstrateHunger {
                gpu_mem_pct: gpu_pct,
            });
            bump_drive(hypothalamus, Drive::Substrate, 0.10);
            *dopamine = (*dopamine - 0.03).clamp(0.0, 1.0);
        }

        // ─── Comfort (only if nothing else fired) ──────────────────────
        if sensations.is_empty()
            && cpu < 50.0
            && gpu_pct < 50.0
            && body
                .gpu_temperature_c
                .map(|t| t < self.warm_temp_c)
                .unwrap_or(true)
            && *cortisol < 0.3
        {
            sensations.push(BodySensation::Comfort);
            *oxytocin = (*oxytocin + 0.01).clamp(0.0, 1.0);
            *cortisol = (*cortisol * 0.98).clamp(0.0, 1.0);
        }

        // ─── Record + log ──────────────────────────────────────────────
        for s in &sensations {
            self.total_sensations = self.total_sensations.saturating_add(1);
            self.recent.push_back((cycle, s.clone()));
            while self.recent.len() > self.max_recent {
                self.recent.pop_front();
            }
            let _ = self.log_sensation(cycle, s, *cortisol, *dopamine);
        }

        sensations
    }

    /// Best-effort JSONL append. Errors are silently ignored.
    fn log_sensation(
        &self,
        cycle: usize,
        sensation: &BodySensation,
        cortisol: f32,
        dopamine: f32,
    ) -> std::io::Result<()> {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let sensation_json = serde_json::to_string(sensation).unwrap_or_else(|_| "{}".to_string());
        let line = format!(
            r#"{{"ts":{},"cycle":{},"sensation":{},"cortisol":{:.3},"dopamine":{:.3},"action":"{}"}}"#,
            ts,
            cycle,
            sensation_json,
            cortisol,
            dopamine,
            sensation.action_hint(),
        );
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(INTEROCEPT_LOG)
        {
            let _ = writeln!(f, "{}", line);
        }
        Ok(())
    }

    /// Take and clear the `anti_loop_reset_requested` flag.
    pub fn consume_anti_loop_reset(&mut self) -> bool {
        let r = self.anti_loop_reset_requested;
        self.anti_loop_reset_requested = false;
        r
    }

    /// Sprint #213.2 — Emit efficiency-derived BodySensations.
    ///
    /// Реализован отдельно от `tick()` чтобы не менять конституционную
    /// сигнатуру `tick()` (хорошо протестированную). Вызывается lifecycle
    /// сразу после `tick()` с той же hormone state.
    ///
    /// Ratio thresholds:
    /// - `aggregate_score_ema < slow_felt_threshold` (default 0.5) для ≥
    ///   `slow_felt_samples` (default 50) → `SlowFelt`
    /// - `aggregate_score_ema < growth_hunger_threshold` (default 0.2) для
    ///   ≥ `growth_hunger_samples` (default 100) → `GrowthHunger`
    /// - `vram_efficiency_ema > hungry_memory_threshold` (default 0.9) →
    ///   `HungryForMemory`
    /// - `gpu_temp_ema_c > overheated_temp_c` для ≥ `overheated_samples` →
    ///   `Overheated`
    ///
    /// Hormone effects (mapping из Sprint #213.2 spec):
    /// - `GrowthHunger` → Mastery deficit +0.05, Curiosity +0.03
    /// - `SlowFelt` → dopamine -0.02 (substrate чувствует Mastery deficit)
    /// - `Overheated` → cortisol +0.04
    /// - `HungryForMemory` → Substrate drive +0.05
    pub fn tick_efficiency_sensations(
        &mut self,
        cycle: usize,
        observer: &crate::efficiency_observer::EfficiencyObserver,
        cortisol: &mut f32,
        dopamine: &mut f32,
        hypothalamus: &mut Hypothalamus,
    ) -> Vec<BodySensation> {
        let mut emitted: Vec<BodySensation> = Vec::new();

        // Observer ещё не собрал ни одного sample → ничего не делаем.
        if observer.samples_since_boot == 0 {
            // Reset overheated streak so старая память не зависает.
            self.overheated_consecutive = 0;
            return emitted;
        }

        // ─── 1. GrowthHunger — самый "глубокий", check first ────────────
        // Чтобы emit одну за длинный период, rate-limit через
        // last_growth_hunger_cycle. Spec: 100K cycles ≈ 100 samples при
        // interval=1000.
        let growth_window_cycles = self
            .growth_hunger_samples
            .saturating_mul(observer.sample_interval);
        let growth_due =
            cycle.saturating_sub(self.last_growth_hunger_cycle) >= growth_window_cycles as usize;
        if observer.is_sustained_low(self.growth_hunger_threshold, self.growth_hunger_samples)
            && growth_due
        {
            // Длительность для repr — сколько циклов substrate провела
            // в этом состоянии (приближенно: samples * interval).
            let sustained = (self.growth_hunger_samples * observer.sample_interval)
                .min(u32::MAX as usize) as u32;
            let sensation = BodySensation::GrowthHunger {
                sustained_cycles: sustained,
            };
            emitted.push(sensation);
            // Hormone mapping: Mastery + Curiosity deficits расширяются.
            bump_drive(hypothalamus, Drive::Mastery, 0.05);
            bump_drive(hypothalamus, Drive::Curiosity, 0.03);
            self.last_growth_hunger_cycle = cycle;
        }

        // ─── 2. SlowFelt — менее глубокий, может fire вместе с прочими ──
        if observer.is_sustained_low(self.slow_felt_threshold, self.slow_felt_samples) {
            // Чтобы НЕ emit-нуть SlowFelt вместе с GrowthHunger в одной
            // итерации, проверяем — если GrowthHunger уже emitted, skip.
            // Иначе substrate получает двойной dopamine drop в одну ноту.
            let already_growth = emitted
                .iter()
                .any(|s| matches!(s, BodySensation::GrowthHunger { .. }));
            if !already_growth {
                let agg = observer.aggregate_score_ema;
                emitted.push(BodySensation::SlowFelt {
                    aggregate_score: agg,
                });
                // Mapping: dopamine drop (anhedonia за низкую эффективность).
                *dopamine = (*dopamine - 0.02).clamp(0.0, 1.0);
            }
        }

        // ─── 3. HungryForMemory — VRAM headroom низкий ─────────────────
        if observer.vram_efficiency_ema > self.hungry_memory_threshold {
            // headroom_pct = (1 - vram_eff) * 100
            let headroom_pct =
                ((1.0 - observer.vram_efficiency_ema).max(0.0) * 100.0).clamp(0.0, 100.0);
            emitted.push(BodySensation::HungryForMemory { headroom_pct });
            // Mapping: substrate drive bump — substrate is too cramped.
            bump_drive(hypothalamus, Drive::Substrate, 0.05);
        }

        // ─── 4. Overheated — sustained ≥5 samples > 75°C ───────────────
        if observer.gpu_temp_ema_c > self.overheated_temp_c {
            self.overheated_consecutive = self.overheated_consecutive.saturating_add(1);
            if self.overheated_consecutive >= self.overheated_samples {
                let duration = (self.overheated_consecutive as usize)
                    .saturating_mul(observer.sample_interval)
                    .min(u32::MAX as usize) as u32;
                emitted.push(BodySensation::Overheated {
                    gpu_temp_c: observer.gpu_temp_ema_c,
                    duration_cycles: duration,
                });
                // Mapping: cortisol bump, growth_planner suspend signal
                // (через action_hint в downstream consumer).
                *cortisol = (*cortisol + 0.04).clamp(0.0, 1.0);
                // 0.04 < 0.05 threshold, но sustained overheat — emit для
                // эскалации к downstream. Audit P-1 efficiency path fix.
                #[cfg(feature = "event_driven_dispatch")]
                {
                    crate::event_driven_hook::emit_pain(cycle, 0.04);
                }
            }
        } else {
            self.overheated_consecutive = 0;
        }

        // ─── Record + log ──────────────────────────────────────────────
        for s in &emitted {
            self.total_sensations = self.total_sensations.saturating_add(1);
            self.recent.push_back((cycle, s.clone()));
            while self.recent.len() > self.max_recent {
                self.recent.pop_front();
            }
            let _ = self.log_sensation(cycle, s, *cortisol, *dopamine);
        }

        emitted
    }
}

/// Saturating-add to a drive's deficit accumulator inside Hypothalamus.
/// Bounded to the same `1_000_000.0` cap that `integrate` uses.
fn bump_drive(h: &mut Hypothalamus, drive: Drive, amount: f32) {
    #[cfg(feature = "c1-replay-v1")]
    { h.c1_bump_drive(drive, amount); }
    #[cfg(not(feature = "c1-replay-v1"))]
    {
    let key = drive.name().to_string();
    let entry = h.deficit.entry(key).or_insert(0.0);
    *entry = (*entry + amount).clamp(0.0, 1_000_000.0);
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_schema::BodyManifest;
    use crate::hypothalamus::Hypothalamus;

    fn baseline_body() -> BodyManifest {
        BodyManifest {
            cpu_usage_percent: 20.0,
            gpu_memory_used_mb: 1024,
            own_thread_count: 4,
            own_pid: 1,
            cpu_temperature_c: None,
            gpu_temperature_c: Some(60.0),
            disk_io_latency_ms: 0.0,
            gpu_compute_utilization_pct: None,
        }
    }

    #[test]
    fn fever_raises_cortisol_and_drops_lr() {
        let mut t = InteroceptiveTransducer::new();
        let mut body = baseline_body();
        body.gpu_temperature_c = Some(85.0);
        let mut cortisol = 0.2;
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        let s = t.tick(
            1000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(
            s.iter().any(|x| matches!(x, BodySensation::Fever { .. })),
            "Expected Fever sensation, got {:?}",
            s
        );
        assert!(
            cortisol > 0.2 + 0.04,
            "cortisol should rise by ~0.05, got {}",
            cortisol
        );
        assert!(lr < 0.001, "learning_rate should shrink, got {}", lr);
        assert_eq!(s[0].action_hint(), "phase_dream_hint");
    }

    #[test]
    fn suffocation_sets_anti_loop_reset() {
        let mut t = InteroceptiveTransducer::new();
        let mut body = baseline_body();
        body.cpu_usage_percent = 95.0;
        let mut cortisol = 0.1;
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        let s = t.tick(
            1000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(
            s.iter()
                .any(|x| matches!(x, BodySensation::Suffocation { .. })),
            "Expected Suffocation, got {:?}",
            s
        );
        assert!(t.anti_loop_reset_requested, "anti_loop_reset should be set");
        assert!(
            cortisol >= 0.1 + 0.10 - 1e-6,
            "cortisol should rise ≥0.10, got {}",
            cortisol
        );
        assert!(t.consume_anti_loop_reset());
        assert!(
            !t.anti_loop_reset_requested,
            "flag should clear after consume"
        );
    }

    #[test]
    fn comfort_raises_oxytocin_and_eases_cortisol() {
        let mut t = InteroceptiveTransducer::new();
        let body = baseline_body(); // calm: cpu=20, gpu_t=60, gpu_mem=1024
        let mut cortisol = 0.2;
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        let s = t.tick(
            1000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(
            s.iter().any(|x| matches!(x, BodySensation::Comfort)),
            "Expected Comfort, got {:?}",
            s
        );
        assert!(oxytocin > 0.3, "oxytocin should rise");
        assert!(cortisol < 0.2, "cortisol should decay");
    }

    #[test]
    fn recent_ring_buffer_respects_max() {
        let mut t = InteroceptiveTransducer::new();
        t.max_recent = 4;
        let mut body = baseline_body();
        body.gpu_temperature_c = Some(85.0);
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        for k in 1..=8 {
            // Reset cortisol each iteration so each call exercises the
            // same fever-detection path (cortisol clamps at 1.0).
            let mut cortisol = 0.2;
            t.tick(
                k * 1000,
                &body,
                &mut cortisol,
                &mut dopamine,
                &mut oxytocin,
                &mut lr,
                &mut h,
            );
        }
        assert!(
            t.recent.len() <= 4,
            "ring buffer overflowed: len={}",
            t.recent.len()
        );
        assert!(t.total_sensations >= 8);
    }

    #[test]
    fn cycle_throttling_prevents_double_fire() {
        let mut t = InteroceptiveTransducer::new();
        let mut body = baseline_body();
        body.gpu_temperature_c = Some(85.0);
        let mut cortisol = 0.2;
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        let s1 = t.tick(
            1000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(!s1.is_empty());
        // Too soon — should be empty even though body is still hot.
        let s2 = t.tick(
            1500,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(
            s2.is_empty(),
            "expected throttling at 500-cycle gap, got {:?}",
            s2
        );
        // After interval — fires again.
        let s3 = t.tick(
            2100,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(!s3.is_empty(), "expected fire after interval");
    }

    #[test]
    fn substrate_hunger_bumps_substrate_drive() {
        let mut t = InteroceptiveTransducer::new();
        let mut body = baseline_body();
        // 7900 / 8192 ≈ 96.4 %
        body.gpu_memory_used_mb = 7900;
        let mut cortisol = 0.2;
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        let before = h.drive_deficit(&Drive::Substrate);
        let s = t.tick(
            1000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(
            s.iter()
                .any(|x| matches!(x, BodySensation::SubstrateHunger { .. })),
            "Expected SubstrateHunger, got {:?}",
            s
        );
        let after = h.drive_deficit(&Drive::Substrate);
        assert!(
            after > before,
            "Substrate drive deficit should grow ({} → {})",
            before,
            after
        );
        assert!(dopamine < 0.5, "dopamine should drop on starvation");
    }

    /// Sprint #213.2 — InteroceptiveTransducer должен emit GrowthHunger
    /// после длительной фазы низкой эффективности substrate.
    #[test]
    fn interoception_emits_growth_hunger_after_low_cycles() {
        use crate::efficiency_observer::EfficiencyObserver;

        let mut t = InteroceptiveTransducer::new();
        // Short window для теста: 10 samples вместо 100, threshold 0.5.
        // Это конфигурация, аналогичная боевой (только размер меньше).
        t.growth_hunger_threshold = 0.5;
        t.growth_hunger_samples = 10;

        let mut obs = EfficiencyObserver::new();
        // Подаём 15 sample sustained low score путём прямой записи.
        obs.samples_since_boot = 15;
        obs.sample_interval = 1000;
        obs.aggregate_score_ema = 0.1;
        for c in 1..=15 {
            obs.recent_samples
                .push_back(crate::efficiency_observer::EfficiencySample {
                    cycle: c * 1000,
                    timestamp_utc: 0,
                    cpu_pct: 1.0,
                    gpu_compute_pct: 0.0,
                    vram_used_mb: 100,
                    vram_total_mb: 8192,
                    ram_used_bytes: 1024 * 1024,
                    ram_total_bytes: 16 * 1024 * 1024 * 1024,
                    disk_throughput_mbps: 1000.0,
                    gpu_temp_c: 40.0,
                    aggregate_score: 0.1,
                });
        }

        let mut cortisol = 0.2;
        let mut dopamine = 0.5;
        let mut h = Hypothalamus::generalist();

        let mastery_before = h.drive_deficit(&Drive::Mastery);
        let curiosity_before = h.drive_deficit(&Drive::Curiosity);

        let emitted =
            t.tick_efficiency_sensations(16_000, &obs, &mut cortisol, &mut dopamine, &mut h);

        assert!(
            emitted
                .iter()
                .any(|s| matches!(s, BodySensation::GrowthHunger { .. })),
            "Expected GrowthHunger sensation, got {:?}",
            emitted
        );
        assert!(
            h.drive_deficit(&Drive::Mastery) > mastery_before,
            "Mastery deficit should grow",
        );
        assert!(
            h.drive_deficit(&Drive::Curiosity) > curiosity_before,
            "Curiosity deficit should grow",
        );
    }

    /// Sprint #213.2 — Overheated emits после sustained >75°C.
    #[test]
    fn interoception_emits_overheated_at_gpu_temp_75() {
        use crate::efficiency_observer::EfficiencyObserver;

        let mut t = InteroceptiveTransducer::new();
        t.overheated_samples = 3; // shorter for test

        let mut obs = EfficiencyObserver::new();
        obs.samples_since_boot = 5;
        obs.sample_interval = 1000;
        // GPU temp EMA above threshold.
        obs.gpu_temp_ema_c = 78.0;
        obs.aggregate_score_ema = 0.7; // not low — avoid SlowFelt cofiring
        obs.vram_efficiency_ema = 0.5; // not high

        let mut cortisol = 0.1;
        let mut dopamine = 0.5;
        let mut h = Hypothalamus::generalist();

        // Need 3 consecutive ticks at high temp before Overheated fires.
        let cortisol_before = cortisol;
        let mut last_emitted = Vec::new();
        for c in 1..=3 {
            last_emitted =
                t.tick_efficiency_sensations(c * 1000, &obs, &mut cortisol, &mut dopamine, &mut h);
        }
        assert!(
            last_emitted
                .iter()
                .any(|s| matches!(s, BodySensation::Overheated { .. })),
            "Expected Overheated on 3rd tick, got {:?}",
            last_emitted
        );
        assert!(
            cortisol > cortisol_before,
            "Cortisol should bump on Overheated ({} → {})",
            cortisol_before,
            cortisol,
        );

        // When temp drops, consecutive counter resets.
        obs.gpu_temp_ema_c = 50.0;
        let _ = t.tick_efficiency_sensations(4_000, &obs, &mut cortisol, &mut dopamine, &mut h);
        assert_eq!(
            t.overheated_consecutive, 0,
            "Should reset overheated_consecutive when temp drops"
        );
    }

    /// Sprint #213.2 — HungryForMemory fires когда vram_efficiency_ema > 0.9.
    #[test]
    fn interoception_emits_hungry_for_memory_at_high_vram() {
        use crate::efficiency_observer::EfficiencyObserver;

        let mut t = InteroceptiveTransducer::new();
        let mut obs = EfficiencyObserver::new();
        obs.samples_since_boot = 5;
        obs.sample_interval = 1000;
        obs.vram_efficiency_ema = 0.95;
        obs.aggregate_score_ema = 0.6; // OK score so no slow

        let mut cortisol = 0.1;
        let mut dopamine = 0.5;
        let mut h = Hypothalamus::generalist();

        let substrate_before = h.drive_deficit(&Drive::Substrate);
        let emitted =
            t.tick_efficiency_sensations(5_000, &obs, &mut cortisol, &mut dopamine, &mut h);

        assert!(
            emitted
                .iter()
                .any(|s| matches!(s, BodySensation::HungryForMemory { .. })),
            "Expected HungryForMemory, got {:?}",
            emitted
        );
        // Substrate drive bumped.
        assert!(
            h.drive_deficit(&Drive::Substrate) > substrate_before,
            "Substrate deficit should grow",
        );
    }

    /// Sprint #213.2 — SlowFelt fires но не cofires с GrowthHunger.
    #[test]
    fn interoception_slow_felt_no_double_fire_with_growth_hunger() {
        use crate::efficiency_observer::EfficiencyObserver;

        let mut t = InteroceptiveTransducer::new();
        // Both thresholds will be matched simultaneously.
        t.slow_felt_threshold = 0.5;
        t.slow_felt_samples = 5;
        t.growth_hunger_threshold = 0.5;
        t.growth_hunger_samples = 5;

        let mut obs = EfficiencyObserver::new();
        obs.samples_since_boot = 10;
        obs.sample_interval = 1000;
        obs.aggregate_score_ema = 0.1;
        for c in 1..=10 {
            obs.recent_samples
                .push_back(crate::efficiency_observer::EfficiencySample {
                    cycle: c * 1000,
                    timestamp_utc: 0,
                    cpu_pct: 1.0,
                    gpu_compute_pct: 0.0,
                    vram_used_mb: 100,
                    vram_total_mb: 8192,
                    ram_used_bytes: 0,
                    ram_total_bytes: 0,
                    disk_throughput_mbps: 1000.0,
                    gpu_temp_c: 40.0,
                    aggregate_score: 0.1,
                });
        }

        let mut cortisol = 0.1;
        let mut dopamine = 0.5;
        let mut h = Hypothalamus::generalist();

        let emitted =
            t.tick_efficiency_sensations(11_000, &obs, &mut cortisol, &mut dopamine, &mut h);
        // GrowthHunger emitted; SlowFelt NOT cofired.
        let n_growth = emitted
            .iter()
            .filter(|s| matches!(s, BodySensation::GrowthHunger { .. }))
            .count();
        let n_slow = emitted
            .iter()
            .filter(|s| matches!(s, BodySensation::SlowFelt { .. }))
            .count();
        assert_eq!(n_growth, 1, "Expected one GrowthHunger");
        assert_eq!(n_slow, 0, "SlowFelt should not cofire with GrowthHunger");
    }

    /// Sprint #213.2 — Returns empty when observer has no samples yet.
    #[test]
    fn interoception_no_emit_before_observer_samples() {
        use crate::efficiency_observer::EfficiencyObserver;

        let mut t = InteroceptiveTransducer::new();
        let obs = EfficiencyObserver::new(); // 0 samples
        let mut cortisol = 0.1;
        let mut dopamine = 0.5;
        let mut h = Hypothalamus::generalist();

        let emitted =
            t.tick_efficiency_sensations(1_000, &obs, &mut cortisol, &mut dopamine, &mut h);
        assert!(
            emitted.is_empty(),
            "No sensations before any observer sample"
        );
    }

    #[test]
    fn exhaustion_requires_sustained_high_cpu() {
        let mut t = InteroceptiveTransducer::new();
        let mut body = baseline_body();
        body.cpu_usage_percent = 96.0; // > 95
        let mut cortisol = 0.1;
        let mut dopamine = 0.5;
        let mut oxytocin = 0.3;
        let mut lr = 0.001;
        let mut h = Hypothalamus::generalist();
        // Tick 1 — suffocation but exhaustion needs 3 consecutive
        // ticks before firing.
        let s1 = t.tick(
            1000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(!s1
            .iter()
            .any(|x| matches!(x, BodySensation::Exhaustion { .. })));
        let s2 = t.tick(
            2000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(!s2
            .iter()
            .any(|x| matches!(x, BodySensation::Exhaustion { .. })));
        let s3 = t.tick(
            3000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert!(
            s3.iter()
                .any(|x| matches!(x, BodySensation::Exhaustion { .. })),
            "Expected Exhaustion on 3rd consecutive tick, got {:?}",
            s3
        );
        // After CPU drops, consecutive counter resets.
        body.cpu_usage_percent = 30.0;
        let _ = t.tick(
            4000,
            &body,
            &mut cortisol,
            &mut dopamine,
            &mut oxytocin,
            &mut lr,
            &mut h,
        );
        assert_eq!(t.cpu_high_consecutive, 0);
    }
}
