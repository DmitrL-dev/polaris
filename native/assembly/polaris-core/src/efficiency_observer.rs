//! EfficiencyObserver — substrate's **continuous proprioception of utilization**.
//!
//! Sprint #213.2 (13 May 2026) — bridges Sprint #213.1 (hardware_inventory,
//! capacity snapshot) and Sprint #213.3 (growth_planner, architecture proposals).
//! Это второй слой outward proprioception: substrate уже знает что у неё RTX
//! 4060 8 GB + Intel i5-13400F с AVX2/FMA + 15.9 GB RAM (Sprint #213.1), но
//! **не видит** какой процент той capacity она использует в каждый момент.
//!
//! # Цель
//!
//! Каждые `sample_interval` циклов (default 1000) substrate вычисляет ratio
//! текущего использования к hardware capacity по каждой dimension:
//!
//! - `cpu_efficiency      = own_process_cpu_pct / (cores * 100)`
//! - `gpu_compute_efficiency = gpu_compute_utilization_pct / 100`
//! - `vram_efficiency    = vram_used / vram_total` (отдельно от gpu_compute_efficiency)
//! - `memory_efficiency  = ram_used / ram_total`
//! - `disk_io_efficiency = current_throughput / max_throughput`
//!
//! Затем EMA по каждому ratio (alpha=0.02 → smooth over ~50K циклов) +
//! aggregate score:
//!
//! ```text
//! aggregate = 0.45*gpu + 0.30*cpu + 0.10*vram + 0.10*mem + 0.05*disk
//! ```
//!
//! Веса прибиты так что GPU compute доминирует (на этой машине substrate
//! целевая нагрузка — fused_forward на GPU); CPU второй; VRAM/RAM/disk —
//! второстепенные но всё ещё трекаются для signals (`HungryForMemory`).
//!
//! # Что НЕ покрыто
//!
//! - Growth planner (Sprint #213.3) — substrate proposes architecture changes
//!   на основе sustained low efficiency. Этот sprint только observation +
//!   sensations.
//! - SINDy/control loop (Sprint #213.4–#213.5).
//!
//! # Wiring
//!
//! - `Organism::efficiency_observer` через `#[serde(default)]` — survives ARP.
//! - В Phase B parallel scope `efficiency_observer.tick(cycle, &hardware_inventory,
//!   &body_manifest)` каждые `sample_interval` циклов. Возвращает `Option<&EfficiencySample>`
//!   на тот случай если caller хочет logging / dashboard.
//! - `interoception` reads EMA fields каждый tick и emit-ит новые
//!   BodySensation: `SlowFelt`, `GrowthHunger`, `HungryForMemory`, `Overheated`.
//!
//! # Privacy / Safety инварианты
//!
//! - Никаких external probes — все data из existing `BodyManifest` (sysinfo
//!   per-process) и `HardwareInventory` (own hardware snapshot).
//! - JSONL log в `polaris_home/state/efficiency_observer.log` — best-effort,
//!   never panics. Architect-readable.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;

use crate::body_schema::BodyManifest;
use crate::hardware_inventory::HardwareInventory;

// ─── Constants ───────────────────────────────────────────────────────────────

/// JSONL log path. Best-effort append; failures are silent.
pub const EFFICIENCY_LOG_PATH: &str = crate::polaris_path!("state/efficiency_observer.log");

/// Default sample interval (cycles). С 1000 циклами и alpha=0.02 эффективное
/// окно EMA ≈ 50_000 циклов — substrate видит долгосрочные тренды, не моментные
/// флуктуации.
pub const DEFAULT_SAMPLE_INTERVAL: usize = 1000;

/// EMA smoothing factor. alpha=0.02 → time-to-half ≈ 35 samples → ≈ 35_000 циклов
/// при interval=1000. Долгий window соответствует биологическому циклу
/// "почувствовать что мне тесно" — не одна неудача, а sustained tendency.
pub const DEFAULT_EMA_ALPHA: f32 = 0.02;

/// Cap on recent samples ring buffer.
pub const DEFAULT_MAX_RECENT: usize = 256;

/// Reference max disk throughput для нормированной disk_io_efficiency.
/// Substrate не имеет real-time disk throughput measurement (per-cycle), мы
/// используем `body_manifest.disk_io_latency_ms` как proxy. Низкая latency →
/// высокий throughput. На NVMe 0.1ms = excellent, 10ms = stressed.
/// `efficiency = 1 - clamp(latency_ms / DISK_LATENCY_REFERENCE_MS, 0, 1)`.
pub const DISK_LATENCY_REFERENCE_MS: f32 = 10.0;

// Aggregate score weights (sum = 1.0).
pub const W_GPU_COMPUTE: f32 = 0.45;
pub const W_CPU: f32 = 0.30;
pub const W_VRAM: f32 = 0.10;
pub const W_MEMORY: f32 = 0.10;
pub const W_DISK_IO: f32 = 0.05;

// ─── Sample ──────────────────────────────────────────────────────────────────

/// One captured sample. Stored in `recent_samples` ring buffer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct EfficiencySample {
    pub cycle: usize,
    pub timestamp_utc: i64,
    pub cpu_pct: f32,
    pub gpu_compute_pct: f32,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub disk_throughput_mbps: f32,
    pub gpu_temp_c: f32,
    pub aggregate_score: f32,
}

// ─── Observer state ──────────────────────────────────────────────────────────

/// Stateful continuous tracker. Survives ARP via serde.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct EfficiencyObserver {
    // ─── EMA выходы (читают interoception, dashboard, growth_planner) ─────
    /// EMA нормированной CPU utilization. Range [0..1]. 1.0 = все ядра pegged.
    pub cpu_efficiency_ema: f32,
    /// EMA фактической GPU compute utilization. Range [0..1]. 1.0 = SM всегда занят.
    pub gpu_compute_efficiency_ema: f32,
    /// EMA VRAM occupancy. Range [0..1]. 1.0 = VRAM полностью занята.
    pub vram_efficiency_ema: f32,
    /// EMA RAM occupancy системы. Range [0..1].
    pub memory_efficiency_ema: f32,
    /// EMA disk I/O (proxy через latency). Range [0..1].
    pub disk_io_efficiency_ema: f32,
    /// EMA weighted aggregate. Range [0..1]. Substrate's headline "fullness".
    pub aggregate_score_ema: f32,

    /// EMA GPU temperature (Celsius). Для `Overheated` detection.
    pub gpu_temp_ema_c: f32,

    // ─── State / config ──────────────────────────────────────────────────
    /// Сколько samples собрано с момента boot. Используется для bootstrap
    /// detection — пока < 10 samples EMA ещё может быть смещён.
    pub samples_since_boot: u64,
    /// Cycle on which `tick` last accepted a sample.
    pub last_sample_cycle: usize,
    /// Interval (cycles) between accepted samples. Default 1000.
    pub sample_interval: usize,
    /// EMA alpha. Default 0.02.
    pub ema_alpha: f32,

    /// Ring buffer of recent samples. Default cap 256.
    pub recent_samples: VecDeque<EfficiencySample>,
    /// Max samples in `recent_samples`.
    pub max_recent: usize,
}

impl Default for EfficiencyObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl EfficiencyObserver {
    pub fn new() -> Self {
        Self {
            cpu_efficiency_ema: 0.0,
            gpu_compute_efficiency_ema: 0.0,
            vram_efficiency_ema: 0.0,
            memory_efficiency_ema: 0.0,
            disk_io_efficiency_ema: 0.0,
            aggregate_score_ema: 0.0,
            gpu_temp_ema_c: 0.0,
            samples_since_boot: 0,
            last_sample_cycle: 0,
            sample_interval: DEFAULT_SAMPLE_INTERVAL,
            ema_alpha: DEFAULT_EMA_ALPHA,
            recent_samples: VecDeque::with_capacity(DEFAULT_MAX_RECENT),
            max_recent: DEFAULT_MAX_RECENT,
        }
    }

    /// Whether `tick` would accept a sample this cycle.
    pub fn should_tick(&self, cycle: usize) -> bool {
        cycle.saturating_sub(self.last_sample_cycle) >= self.sample_interval
    }

    /// Main entry point. Computes new sample from `hw` + `body`, updates EMA,
    /// pushes to ring buffer, appends JSONL log. Returns `Some(&sample)` if a
    /// sample was accepted this cycle; `None` if throttled.
    ///
    /// Cheap when off-interval — single arithmetic compare + early return.
    pub fn tick(
        &mut self,
        cycle: usize,
        hw: &HardwareInventory,
        body: &BodyManifest,
    ) -> Option<&EfficiencySample> {
        if !self.should_tick(cycle) && self.samples_since_boot > 0 {
            return None;
        }
        self.last_sample_cycle = cycle;

        // ─── 1. CPU efficiency ──────────────────────────────────────────
        // `cpu_usage_percent` is the per-process CPU (sysinfo). Normalize
        // by ALL cores * 100. На i5-13400F (10 cores logical) substrate
        // utilizing single core fully = 10% normalized. Используем threads
        // (logical) — soft cap соответствует тому что substrate видит из OS.
        let cores = hw.cpu.threads_logical.max(1) as f32;
        let cpu_pct_raw = body.cpu_usage_percent.max(0.0);
        let cpu_eff = (cpu_pct_raw / (cores * 100.0)).clamp(0.0, 1.0);

        // ─── 2. GPU compute efficiency ─────────────────────────────────
        // Distinct from VRAM occupancy. NVML returns 0..100; None if no GPU.
        let gpu_compute_pct = body.gpu_compute_utilization_pct.unwrap_or(0.0).max(0.0);
        let gpu_compute_eff = (gpu_compute_pct / 100.0).clamp(0.0, 1.0);

        // ─── 3. VRAM efficiency ────────────────────────────────────────
        let (vram_used_mb, vram_total_mb) = match &hw.gpu {
            Some(gpu) => {
                // VRAM total из inventory (constant), used из body_manifest
                // (per-process). На single-tenant машине это approximation total
                // GPU memory занятая substrate — good enough for headroom signal.
                (body.gpu_memory_used_mb, gpu.vram_total_mb)
            }
            None => (0, 0),
        };
        let vram_eff = if vram_total_mb > 0 {
            (vram_used_mb as f32 / vram_total_mb as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // ─── 4. Memory (RAM) efficiency ────────────────────────────────
        // На уровне system: ram.total - ram.available = used (включая OS,
        // другие процессы). Substrate видит, есть ли headroom на host, а
        // не только её own footprint. Для consistency используем `ram.total_mb`
        // как denominator (capacity).
        let ram_total_mb = hw.ram.total_mb.max(1);
        let ram_available_mb = hw.ram.available_mb.min(ram_total_mb);
        let ram_used_mb = ram_total_mb.saturating_sub(ram_available_mb);
        let memory_eff = (ram_used_mb as f32 / ram_total_mb as f32).clamp(0.0, 1.0);

        // Convert to bytes for sample fidelity.
        let ram_used_bytes = ram_used_mb.saturating_mul(1024 * 1024);
        let ram_total_bytes = ram_total_mb.saturating_mul(1024 * 1024);

        // ─── 5. Disk I/O efficiency ────────────────────────────────────
        // Proxy через latency: low latency = high throughput.
        // efficiency = 1 - clamp(latency_ms / reference, 0, 1).
        // На NVMe latency ~0.1ms → efficiency ≈ 0.99. На stressed 10ms+ → 0.
        // Это "headroom" interpretation: high efficiency = disk IS fast and
        // available; low efficiency = disk is saturated/slow.
        let latency_ms = body.disk_io_latency_ms.max(0.0);
        let normalized = (latency_ms / DISK_LATENCY_REFERENCE_MS).clamp(0.0, 1.0);
        let disk_io_eff = (1.0 - normalized).clamp(0.0, 1.0);
        // Reverse derive throughput proxy in MB/s (purely cosmetic, for log).
        // Если у нас NVMe (10ms = 100 MB/s reference scale), 0.1ms → ~1000 MB/s.
        let disk_throughput_mbps = if latency_ms > 0.0 {
            (10.0 / latency_ms.max(0.01)) * 100.0
        } else {
            // No latency data — assume nominal NVMe rate from hardware inventory.
            match hw.disk.throughput_class {
                crate::hardware_inventory::DiskThroughputClass::Nvme => 1000.0,
                crate::hardware_inventory::DiskThroughputClass::Ssd => 400.0,
                crate::hardware_inventory::DiskThroughputClass::Hdd => 100.0,
                crate::hardware_inventory::DiskThroughputClass::Unknown => 200.0,
            }
        };

        // ─── 6. Aggregate score ────────────────────────────────────────
        let aggregate = (W_GPU_COMPUTE * gpu_compute_eff)
            + (W_CPU * cpu_eff)
            + (W_VRAM * vram_eff)
            + (W_MEMORY * memory_eff)
            + (W_DISK_IO * disk_io_eff);
        let aggregate = aggregate.clamp(0.0, 1.0);

        // ─── 7. Update EMAs ────────────────────────────────────────────
        // Bootstrap: first sample seeds EMA с raw value (вместо ползущего от 0).
        if self.samples_since_boot == 0 {
            self.cpu_efficiency_ema = cpu_eff;
            self.gpu_compute_efficiency_ema = gpu_compute_eff;
            self.vram_efficiency_ema = vram_eff;
            self.memory_efficiency_ema = memory_eff;
            self.disk_io_efficiency_ema = disk_io_eff;
            self.aggregate_score_ema = aggregate;
        } else {
            let a = self.ema_alpha;
            self.cpu_efficiency_ema = ema_step(self.cpu_efficiency_ema, cpu_eff, a);
            self.gpu_compute_efficiency_ema =
                ema_step(self.gpu_compute_efficiency_ema, gpu_compute_eff, a);
            self.vram_efficiency_ema = ema_step(self.vram_efficiency_ema, vram_eff, a);
            self.memory_efficiency_ema = ema_step(self.memory_efficiency_ema, memory_eff, a);
            self.disk_io_efficiency_ema = ema_step(self.disk_io_efficiency_ema, disk_io_eff, a);
            self.aggregate_score_ema = ema_step(self.aggregate_score_ema, aggregate, a);
        }

        // ─── 8. Update GPU temp EMA ────────────────────────────────────
        let gpu_temp_raw = body.gpu_temperature_c.unwrap_or(0.0);
        if self.samples_since_boot == 0 {
            self.gpu_temp_ema_c = gpu_temp_raw;
        } else {
            // Temperature can change faster than utilization; use slightly
            // higher alpha (0.05) so substrate feels heat sooner. We re-use
            // ema_alpha though so the field stays tunable as one knob —
            // architects can split if needed.
            //
            // NOTE: use `ema_step_unclamped` because temperature is in Celsius
            // (0..120 typical), not [0..1] ratio. `ema_step` clamps to [0,1]
            // which would silently destroy temperature data.
            self.gpu_temp_ema_c =
                ema_step_unclamped(self.gpu_temp_ema_c, gpu_temp_raw, self.ema_alpha);
        }

        // ─── 9. Build sample + record ──────────────────────────────────
        let sample = EfficiencySample {
            cycle,
            timestamp_utc: current_unix_secs(),
            cpu_pct: cpu_pct_raw,
            gpu_compute_pct,
            vram_used_mb,
            vram_total_mb,
            ram_used_bytes,
            ram_total_bytes,
            disk_throughput_mbps,
            gpu_temp_c: gpu_temp_raw,
            aggregate_score: aggregate,
        };

        self.recent_samples.push_back(sample);
        while self.recent_samples.len() > self.max_recent {
            self.recent_samples.pop_front();
        }
        self.samples_since_boot = self.samples_since_boot.saturating_add(1);

        // Best-effort append JSONL. Failures silent.
        let _ = self.append_log();

        // Return reference to the just-pushed sample (last element). Safe —
        // we just pushed it и max_recent > 0.
        self.recent_samples.back()
    }

    /// Returns true if `aggregate_score_ema` has stayed below `threshold`
    /// for at least the last `n_samples` recorded samples. Used by
    /// interoception для `SlowFelt` / `GrowthHunger` emission.
    ///
    /// Если в ring buffer меньше `n_samples` — возвращает false (мы пока не
    /// знаем достаточно). Это predicts false negatives over panic detection.
    pub fn is_sustained_low(&self, threshold: f32, n_samples: usize) -> bool {
        if n_samples == 0 {
            return false;
        }
        if self.recent_samples.len() < n_samples {
            return false;
        }
        // Iterate over last n_samples.
        let skip = self.recent_samples.len() - n_samples;
        for sample in self.recent_samples.iter().skip(skip) {
            if sample.aggregate_score >= threshold {
                return false;
            }
        }
        true
    }

    /// Returns true if `aggregate_score` has been trending **upward** over the
    /// last `window` samples — substrate efficiency is improving. Calculated
    /// via linear least-squares slope; positive slope > 1e-4 counts as
    /// trending up.
    ///
    /// Used by future growth_planner to confirm proposed changes are working.
    pub fn is_trending_up(&self, window: usize) -> bool {
        if window < 2 || self.recent_samples.len() < window {
            return false;
        }
        let skip = self.recent_samples.len() - window;
        let n = window as f32;

        // Линейная регрессия y = a + b*x где x = 0..n-1.
        // slope = (n*Σxy - Σx*Σy) / (n*Σx² - (Σx)²)
        let mut sum_x = 0.0f32;
        let mut sum_y = 0.0f32;
        let mut sum_xy = 0.0f32;
        let mut sum_xx = 0.0f32;

        for (i, sample) in self.recent_samples.iter().skip(skip).enumerate() {
            let x = i as f32;
            let y = sample.aggregate_score;
            sum_x += x;
            sum_y += y;
            sum_xy += x * y;
            sum_xx += x * x;
        }

        let denom = n * sum_xx - sum_x * sum_x;
        if denom.abs() < 1e-9 {
            return false;
        }
        let slope = (n * sum_xy - sum_x * sum_y) / denom;
        slope > 1e-4
    }

    /// Convenience: snapshot all EMA values + sample count в одну строку
    /// для dashboard / take-N.err.
    pub fn summary_line(&self) -> String {
        format!(
            "[EFFICIENCY] samples={} cpu={:.3} gpu_compute={:.3} vram={:.3} mem={:.3} disk={:.3} aggregate={:.3} gpu_temp={:.1}C",
            self.samples_since_boot,
            self.cpu_efficiency_ema,
            self.gpu_compute_efficiency_ema,
            self.vram_efficiency_ema,
            self.memory_efficiency_ema,
            self.disk_io_efficiency_ema,
            self.aggregate_score_ema,
            self.gpu_temp_ema_c,
        )
    }

    /// Best-effort JSONL append of the most recent sample. Used internally
    /// from `tick`. Errors are silently ignored — substrate continues работать.
    pub fn append_log(&self) -> std::io::Result<()> {
        let sample = match self.recent_samples.back() {
            Some(s) => s,
            None => return Ok(()),
        };
        let path = PathBuf::from(EFFICIENCY_LOG_PATH);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let sample_json = serde_json::to_string(sample).unwrap_or_else(|_| "{}".to_string());
        // Inline EMA snapshot in the same line so log readers can plot trends
        // without joining sample data and observer state.
        let line = format!(
            r#"{{"ts":{},"cycle":{},"sample":{},"ema":{{"cpu":{:.4},"gpu":{:.4},"vram":{:.4},"mem":{:.4},"disk":{:.4},"aggregate":{:.4},"gpu_temp":{:.2}}},"samples":{}}}"#,
            sample.timestamp_utc,
            sample.cycle,
            sample_json,
            self.cpu_efficiency_ema,
            self.gpu_compute_efficiency_ema,
            self.vram_efficiency_ema,
            self.memory_efficiency_ema,
            self.disk_io_efficiency_ema,
            self.aggregate_score_ema,
            self.gpu_temp_ema_c,
            self.samples_since_boot,
        );
        use std::io::Write;
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(fh, "{}", line);
        }
        Ok(())
    }
}

// ─── Internal helpers ────────────────────────────────────────────────────────

/// Single EMA step: `new = (1-α) * prev + α * sample`. Clamps result to
/// `[0, 1]` so efficiency ratios stay in expected range.
fn ema_step(prev: f32, sample: f32, alpha: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    ((1.0 - a) * prev + a * sample).clamp(0.0, 1.0)
}

/// Same EMA shape but без clamp [0,1] — для GPU temperature (Celsius range).
fn ema_step_unclamped(prev: f32, sample: f32, alpha: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    (1.0 - a) * prev + a * sample
}

fn current_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware_inventory::{
        CpuInfo, DiskInfo, DiskThroughputClass, GpuInfo, HardwareInventory, NetworkInfo, RamInfo,
    };

    /// Synthetic 4060-like inventory for deterministic tests.
    fn synth_inventory() -> HardwareInventory {
        HardwareInventory {
            cpu: CpuInfo {
                model: "Intel i5-13400F".into(),
                cores_physical: 6,
                threads_logical: 10,
                frequency_mhz: 4_600,
                isa_features: vec!["sse2".into(), "avx2".into(), "fma".into()],
            },
            gpu: Some(GpuInfo {
                model: "NVIDIA GeForce RTX 4060".into(),
                cuda_capability_major: 8,
                cuda_capability_minor: 9,
                vram_total_mb: 8192,
                vram_free_mb: 7000,
                driver_version: "551.86".into(),
                power_limit_watts: Some(115),
            }),
            ram: RamInfo {
                total_mb: 16_000,
                available_mb: 8_000,
                swap_total_mb: 4_096,
            },
            disk: DiskInfo {
                free_bytes_state_dir: 100 * 1024 * 1024 * 1024,
                throughput_class: DiskThroughputClass::Nvme,
            },
            network: NetworkInfo {
                interface_count: 3,
                localhost_only_invariant: true,
            },
            power: None,
            scan_timestamp_utc: 1_700_000_000,
            scan_cycle: 0,
        }
    }

    /// Synthetic body manifest builder.
    fn body(
        cpu_pct: f32,
        gpu_compute: Option<f32>,
        vram_used_mb: u64,
        gpu_temp: Option<f32>,
        disk_latency_ms: f32,
    ) -> BodyManifest {
        BodyManifest {
            cpu_usage_percent: cpu_pct,
            gpu_memory_used_mb: vram_used_mb,
            own_thread_count: 4,
            own_pid: 1,
            cpu_temperature_c: None,
            gpu_temperature_c: gpu_temp,
            disk_io_latency_ms: disk_latency_ms,
            gpu_compute_utilization_pct: gpu_compute,
        }
    }

    #[test]
    fn efficiency_observer_default_constructed() {
        let obs = EfficiencyObserver::new();
        assert_eq!(obs.samples_since_boot, 0);
        assert_eq!(obs.sample_interval, DEFAULT_SAMPLE_INTERVAL);
        assert!((obs.ema_alpha - DEFAULT_EMA_ALPHA).abs() < 1e-6);
        assert_eq!(obs.max_recent, DEFAULT_MAX_RECENT);
        assert!(obs.recent_samples.is_empty());
        assert_eq!(obs.cpu_efficiency_ema, 0.0);
        assert_eq!(obs.aggregate_score_ema, 0.0);
        // Default = new
        let d = EfficiencyObserver::default();
        assert_eq!(d.sample_interval, obs.sample_interval);
    }

    #[test]
    fn efficiency_observer_computes_ratio_correctly() {
        let hw = synth_inventory();
        // CPU = 50% of 1 core, machine has 10 logical threads → 5% normalized.
        // GPU compute = 60% → 0.60 efficiency.
        // VRAM = 4096/8192 = 0.5.
        // RAM used = 16000-8000 = 8000 of 16000 → 0.5.
        // disk latency 1ms / 10ms = 0.1 → eff = 0.9.
        let bm = body(50.0, Some(60.0), 4096, Some(60.0), 1.0);
        let mut obs = EfficiencyObserver::new();
        // Clone the returned reference so we drop the borrow before reading
        // EMA fields below.
        let sample = obs
            .tick(1000, &hw, &bm)
            .cloned()
            .expect("first tick accepts");
        // cpu = 50/(10*100) = 0.05
        assert!(
            (obs.cpu_efficiency_ema - 0.05).abs() < 1e-4,
            "cpu_ema {} != 0.05",
            obs.cpu_efficiency_ema
        );
        // gpu compute = 0.60
        assert!(
            (obs.gpu_compute_efficiency_ema - 0.60).abs() < 1e-4,
            "gpu_ema {} != 0.60",
            obs.gpu_compute_efficiency_ema
        );
        // vram = 4096/8192 = 0.5
        assert!((obs.vram_efficiency_ema - 0.5).abs() < 1e-4);
        // mem = 0.5
        assert!((obs.memory_efficiency_ema - 0.5).abs() < 1e-4);
        // disk eff = 0.9
        assert!((obs.disk_io_efficiency_ema - 0.9).abs() < 1e-4);
        // aggregate:
        // 0.45*0.60 + 0.30*0.05 + 0.10*0.5 + 0.10*0.5 + 0.05*0.9
        //  = 0.27 + 0.015 + 0.05 + 0.05 + 0.045 = 0.43
        let expected_agg = 0.45 * 0.60 + 0.30 * 0.05 + 0.10 * 0.5 + 0.10 * 0.5 + 0.05 * 0.9;
        assert!(
            (sample.aggregate_score - expected_agg).abs() < 1e-4,
            "aggregate {} != {}",
            sample.aggregate_score,
            expected_agg
        );
        assert!((obs.aggregate_score_ema - expected_agg).abs() < 1e-4);
        // Sample fields populated
        assert_eq!(sample.cycle, 1000);
        assert_eq!(sample.vram_total_mb, 8192);
        assert_eq!(sample.vram_used_mb, 4096);
        assert!(sample.timestamp_utc > 0);
    }

    #[test]
    fn tick_updates_ema_over_multiple_samples() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        // First sample: aggregate ≈ 0.43 (seeds EMA).
        let _ = obs.tick(1000, &hw, &body(50.0, Some(60.0), 4096, Some(60.0), 1.0));
        let after_first = obs.aggregate_score_ema;
        // Second sample at different point: high GPU usage 95% → aggregate ≈ 0.62
        // Should pull EMA UP с alpha=0.02 → tiny shift.
        let _ = obs.tick(2000, &hw, &body(50.0, Some(95.0), 4096, Some(60.0), 1.0));
        let after_second = obs.aggregate_score_ema;
        // Movement should be in direction of new sample
        assert!(
            after_second > after_first,
            "EMA should rise toward new high sample: {} → {}",
            after_first,
            after_second
        );
        // But constrained by alpha=0.02 — change ≤ 1% of total swing
        let swing = (0.62 - after_first).abs();
        let actual_delta = (after_second - after_first).abs();
        assert!(
            actual_delta < swing,
            "EMA shouldn't fully follow new sample (alpha=0.02), delta={}, swing={}",
            actual_delta,
            swing
        );
        // After 100 samples at high value the EMA должна сойтись close to 0.62.
        for c in 3..103 {
            obs.tick(
                c * 1000,
                &hw,
                &body(50.0, Some(95.0), 4096, Some(60.0), 1.0),
            );
        }
        // 100 sample EMA с alpha=0.02 → ~87% of the way to target.
        assert!(
            obs.aggregate_score_ema > 0.55,
            "after 100 samples EMA should approach 0.62, got {}",
            obs.aggregate_score_ema
        );
        assert_eq!(obs.samples_since_boot, 102);
    }

    #[test]
    fn is_sustained_low_detects_correctly() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        // Подаём 10 sample с очень низкой нагрузкой: CPU 1%, GPU 0%, VRAM 0, RAM low.
        let bm_low = body(1.0, Some(0.0), 100, Some(40.0), 0.5);
        for c in 1..=10 {
            obs.tick(c * 1000, &hw, &bm_low);
        }
        // aggregate ≈ 0.45*0.0 + 0.30*0.001 + 0.10*0.012 + 0.10*0.5 + 0.05*0.95
        //         ≈ 0.0 + 0.0003 + 0.0012 + 0.05 + 0.0475 ≈ ~0.099
        // i.e. well below 0.5.
        assert!(
            obs.is_sustained_low(0.5, 10),
            "10 low samples should register as sustained low"
        );
        // Threshold 0.05 — last sample aggregate ≈ 0.099 > 0.05 → NOT sustained.
        // (тут предполагаем что aggregate > 0.05 на всех samples)
        assert!(
            !obs.is_sustained_low(0.05, 10),
            "below 0.05 not sustained when aggregate is 0.099"
        );
        // Window больше чем накопленных samples → false.
        assert!(!obs.is_sustained_low(0.5, 50));
        // Now disrupt with one high sample.
        obs.tick(11_000, &hw, &body(50.0, Some(95.0), 7000, Some(60.0), 1.0));
        // Aggregate sample 11 is high; sustained_low(threshold=0.5, n=11) → false
        assert!(
            !obs.is_sustained_low(0.5, 11),
            "after one high sample, sustained_low should break"
        );
    }

    #[test]
    fn is_trending_up_detects_linear_fit_slope() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        // Build samples с линейно растущей нагрузкой: gpu от 5% до 50%.
        for i in 0..20 {
            let gpu_pct = 5.0 + (i as f32) * 2.5; // 5, 7.5, 10, ..., 52.5
            obs.tick(
                (i + 1) * 1000,
                &hw,
                &body(20.0, Some(gpu_pct), 1024, Some(55.0), 1.0),
            );
        }
        // last 10 samples should show clear positive slope.
        assert!(
            obs.is_trending_up(10),
            "20 ascending samples should trend up"
        );
        // Now flatten: 10 same samples.
        for i in 20..30 {
            obs.tick(
                (i + 1) * 1000,
                &hw,
                &body(20.0, Some(50.0), 1024, Some(55.0), 1.0),
            );
        }
        // Trend over last 10 (the flat ones) — slope ≈ 0.
        assert!(
            !obs.is_trending_up(10),
            "10 flat samples should NOT trend up"
        );
        // Window too small / too big.
        assert!(!obs.is_trending_up(1), "window=1 invalid");
        assert!(!obs.is_trending_up(500), "window > samples invalid");
    }

    #[test]
    fn aggregate_score_weights_sum_to_1() {
        let sum = W_GPU_COMPUTE + W_CPU + W_VRAM + W_MEMORY + W_DISK_IO;
        assert!(
            (sum - 1.0).abs() < 1e-6,
            "weights must sum to 1.0, got {}",
            sum
        );
    }

    #[test]
    fn serde_round_trip_observer() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        obs.tick(1000, &hw, &body(50.0, Some(60.0), 4096, Some(60.0), 1.0));
        obs.tick(2000, &hw, &body(60.0, Some(70.0), 5000, Some(65.0), 0.5));
        // JSON round-trip
        let json = serde_json::to_string(&obs).expect("serialize");
        let restored: EfficiencyObserver = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.samples_since_boot, obs.samples_since_boot);
        assert_eq!(restored.sample_interval, obs.sample_interval);
        assert!((restored.aggregate_score_ema - obs.aggregate_score_ema).abs() < 1e-6);
        assert_eq!(restored.recent_samples.len(), obs.recent_samples.len());
        // Bincode round-trip — should also work для ARP persistence pipeline.
        let cfg = bincode::config::standard();
        let bin = bincode::serde::encode_to_vec(&obs, cfg).expect("bincode encode");
        let (restored2, _): (EfficiencyObserver, usize) =
            bincode::serde::decode_from_slice(&bin, cfg).expect("bincode decode");
        assert_eq!(restored2.samples_since_boot, obs.samples_since_boot);
        assert!((restored2.cpu_efficiency_ema - obs.cpu_efficiency_ema).abs() < 1e-6);
    }

    #[test]
    fn efficiency_observer_skips_sample_during_throttle_window() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        // First sample at cycle 1000 — bootstrap accept.
        {
            let s1 = obs.tick(1000, &hw, &body(50.0, Some(60.0), 4096, Some(60.0), 1.0));
            assert!(s1.is_some(), "first tick should accept (bootstrap)");
        }
        assert_eq!(obs.samples_since_boot, 1);
        // Second tick within sample_interval (1000-1500=500) — should be throttled.
        {
            let s2 = obs.tick(1500, &hw, &body(80.0, Some(90.0), 5000, Some(70.0), 1.0));
            assert!(s2.is_none(), "tick within interval should be skipped");
        }
        assert_eq!(obs.samples_since_boot, 1, "no new sample accepted");
        // Third tick after interval (1500-2100=600 still < 1000 from last_sample_cycle=1000 → 1100).
        {
            let s3 = obs.tick(2100, &hw, &body(80.0, Some(90.0), 5000, Some(70.0), 1.0));
            assert!(s3.is_some(), "after interval expires, should accept");
        }
        assert_eq!(obs.samples_since_boot, 2);
    }

    #[test]
    fn recent_samples_ring_buffer_respects_max_recent() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        obs.max_recent = 4;
        for c in 1..=10 {
            obs.tick(
                c * 1000,
                &hw,
                &body(50.0, Some(60.0), 4096, Some(60.0), 1.0),
            );
        }
        assert!(
            obs.recent_samples.len() <= 4,
            "ring buffer overflowed: len={}",
            obs.recent_samples.len()
        );
        // Total samples_since_boot still 10.
        assert_eq!(obs.samples_since_boot, 10);
    }

    #[test]
    fn append_log_writes_jsonl_line() {
        // Smoke test: we cannot guarantee polaris_home/state writable in CI
        // (path is relative to the working directory). Поэтому test проверяет что код не
        // panic-ит даже если запись fails, и читаем результат если успешно.
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        obs.tick(1000, &hw, &body(50.0, Some(60.0), 4096, Some(60.0), 1.0));
        // append_log called inside tick; здесь явно вызываем + не падаем.
        let r = obs.append_log();
        assert!(r.is_ok(), "append_log returns Ok even on best-effort path");

        // If the path exists, validate that last line is parseable JSON.
        let path = PathBuf::from(EFFICIENCY_LOG_PATH);
        if path.exists() {
            // Read tail line.
            if let Ok(content) = std::fs::read_to_string(&path) {
                if let Some(last_line) = content.lines().rev().find(|l| !l.is_empty()) {
                    let parsed: serde_json::Value =
                        serde_json::from_str(last_line).expect("appended line must be valid JSON");
                    assert!(parsed.get("cycle").is_some(), "cycle field present");
                    assert!(parsed.get("sample").is_some(), "sample field present");
                    assert!(parsed.get("ema").is_some(), "ema field present");
                }
            }
        }
    }

    #[test]
    fn handles_missing_gpu_gracefully() {
        let mut hw = synth_inventory();
        hw.gpu = None;
        let mut obs = EfficiencyObserver::new();
        // body has no gpu compute either
        let sample = obs
            .tick(1000, &hw, &body(50.0, None, 0, None, 1.0))
            .cloned()
            .expect("accept");
        assert_eq!(sample.vram_total_mb, 0);
        assert_eq!(sample.vram_used_mb, 0);
        assert_eq!(
            obs.vram_efficiency_ema, 0.0,
            "with no GPU, vram efficiency = 0"
        );
        assert_eq!(obs.gpu_compute_efficiency_ema, 0.0);
        // aggregate may still be positive from CPU/RAM/disk.
        assert!(
            obs.aggregate_score_ema > 0.0,
            "aggregate non-zero from CPU/RAM/disk paths"
        );
    }

    #[test]
    fn gpu_temp_ema_tracks_body_manifest() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        // Initial GPU temp 50C.
        obs.tick(1000, &hw, &body(50.0, Some(60.0), 4096, Some(50.0), 1.0));
        assert!(
            (obs.gpu_temp_ema_c - 50.0).abs() < 1e-3,
            "seed ema with first sample"
        );
        // Push 60 samples at 80C.
        for c in 2..=60 {
            obs.tick(
                c * 1000,
                &hw,
                &body(50.0, Some(60.0), 4096, Some(80.0), 1.0),
            );
        }
        // After 60 samples at 80C with alpha 0.02: 50 + (80-50)*(1-(1-0.02)^59) ≈ 50 + 30*0.696 ≈ 70.9
        assert!(
            obs.gpu_temp_ema_c > 65.0 && obs.gpu_temp_ema_c < 80.0,
            "GPU temp EMA should approach 80C, got {}",
            obs.gpu_temp_ema_c
        );
    }

    #[test]
    fn summary_line_format() {
        let hw = synth_inventory();
        let mut obs = EfficiencyObserver::new();
        obs.tick(1000, &hw, &body(50.0, Some(60.0), 4096, Some(60.0), 1.0));
        let line = obs.summary_line();
        assert!(line.contains("[EFFICIENCY]"));
        assert!(line.contains("samples=1"));
        assert!(line.contains("aggregate="));
        assert!(line.contains("gpu_temp="));
    }
}
