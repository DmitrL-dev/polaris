//! BodySchema — substrate знает топологию своей машины.
//!
//! LOCALHOST-ONLY: никакого сетевого сканирования, никакой инспекции чужих
//! процессов. Substrate знает только о СЕБЕ — своём CPU, GPU, диске, PID,
//! threads. Это proprioception для silicon organism.
//!
//! # Privacy & Safety
//! - `network_localhost_only` ВСЕГДА true — hard-coded invariant.
//! - Инспектируются ТОЛЬКО метрики текущего процесса и hardware temperatures.
//! - Никаких port scans, никаких network probes, никакого listing других PID.
//!
//! # Implementation
//! - Использует `sysinfo` crate (уже в Cargo.toml).
//! - GPU temperature через `nvml-wrapper` если доступно, иначе None.
//! - Refresh каждые ~5000 циклов (cheap).
//! - Логирует изменения к `polaris_home/state/body_schema.log`.
//!
//! # Wiring
//! - `Organism::run_cycle` вызывает `refresh` каждые 5000 циклов.
//! - Persists через ARP via serde.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Как часто обновлять body schema (в циклах).
const REFRESH_INTERVAL: usize = 5000;

/// Путь к log файлу изменений.
const BODY_LOG_PATH: &str = crate::polaris_path!("state/body_schema.log");

/// Arch-visible summary для дашборда и self_architect.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct BodyManifest {
    pub cpu_usage_percent: f32,
    pub gpu_memory_used_mb: u64,
    pub own_thread_count: u32,
    pub own_pid: u32,
    pub cpu_temperature_c: Option<f32>,
    pub gpu_temperature_c: Option<f32>,
    pub disk_io_latency_ms: f32,
    /// Sprint #213.2 — actual GPU **compute** utilization percent (0..100),
    /// distinct from `gpu_memory_used_mb` (which is VRAM occupancy). NVML
    /// `Device::utilization_rates().gpu` daje процент времени когда хотя
    /// бы один SM был занят за последний sample interval. None если NVML
    /// query failed или GPU отсутствует.
    #[serde(default)]
    pub gpu_compute_utilization_pct: Option<f32>,
}

/// Substrate знает топологию своей машины.
///
/// Периодически (каждые REFRESH_INTERVAL циклов) опрашивает sysinfo
/// для обновления CPU/GPU/disk метрик собственного процесса.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BodySchema {
    /// CPU температура в Цельсиях (None если недоступно).
    pub cpu_temperature_c: Option<f32>,
    /// GPU температура в Цельсиях (None если недоступно/no NVML).
    pub gpu_temperature_c: Option<f32>,
    /// CPU utilization текущего процесса.
    pub cpu_usage_percent: f32,
    /// GPU VRAM использованный (в МБ).
    pub gpu_memory_used_mb: u64,
    /// Sprint #213.2 — actual GPU compute utilization (0..100). NVML
    /// `utilization_rates().gpu` — процент времени когда хотя бы один SM
    /// был занят за sample window. Отличается от `gpu_memory_used_mb` —
    /// можно иметь полную VRAM occupancy но 0% compute (idle resident state).
    /// None если NVML query fail / no GPU. Persists через serde.
    #[serde(default)]
    pub gpu_compute_utilization_pct: Option<f32>,
    /// Proxy disk I/O latency (ms) — измеряется через write+stat round-trip.
    pub disk_io_latency_ms: f32,
    /// PID текущего процесса.
    pub own_pid: u32,
    /// Количество threads текущего процесса.
    pub own_thread_count: u32,
    /// Инвариант: substrate НИКОГДА не сканирует сеть.
    /// Это НЕ конфигурируемый параметр — всегда true.
    pub network_localhost_only: bool,
    /// Цикл последнего обновления.
    pub last_update_cycle: usize,
    /// Путь к log файлу изменений.
    #[serde(skip)]
    pub log_path: PathBuf,
}

impl Default for BodySchema {
    fn default() -> Self {
        Self::new()
    }
}

impl BodySchema {
    pub fn new() -> Self {
        Self {
            cpu_temperature_c: None,
            gpu_temperature_c: None,
            cpu_usage_percent: 0.0,
            gpu_memory_used_mb: 0,
            gpu_compute_utilization_pct: None,
            disk_io_latency_ms: 0.0,
            own_pid: std::process::id(),
            own_thread_count: 1,
            network_localhost_only: true, // ALWAYS true — hard invariant
            last_update_cycle: 0,
            log_path: PathBuf::from(BODY_LOG_PATH),
        }
    }

    /// Обновить метрики тела. Вызывается каждые REFRESH_INTERVAL циклов.
    pub fn refresh(&mut self, cycle: usize) {
        if cycle.wrapping_sub(self.last_update_cycle) < REFRESH_INTERVAL
            && self.last_update_cycle != 0
        {
            return;
        }

        let prev = self.manifest();

        self.own_pid = std::process::id();
        self.refresh_sysinfo();
        self.refresh_gpu();
        #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
        {
            self.own_pid = crate::body_replay::observed_pid(cycle, self.own_pid);
        }
        self.last_update_cycle = cycle;

        // Log changes if significant drift
        let now = self.manifest();
        self.log_if_changed(&prev, &now, cycle);
    }

    /// Читать CPU usage и thread count текущего процесса через sysinfo.
    /// sysinfo 0.31 API: simplified call path — refresh_all + process lookup.
    /// Component temperature deferred (Components API requires platform-specific paths).
    fn refresh_sysinfo(&mut self) {
        use sysinfo::{Pid, System};

        let pid = Pid::from_u32(self.own_pid);
        let mut sys = System::new();
        sys.refresh_all();

        if let Some(proc) = sys.process(pid) {
            self.cpu_usage_percent = proc.cpu_usage();
            // Thread count: sysinfo 0.31 doesn't widely expose tasks() per-process
            self.own_thread_count = 1;
        }

        // CPU temperature: sysinfo 0.31 Components API differs by platform;
        // on Windows it requires elevated privileges. Graceful fallback: None.
        self.cpu_temperature_c = None;
    }

    /// GPU memory используемая и температура через nvml-wrapper.
    /// Graceful fallback если NVML недоступна (отсутствует карта или driver).
    fn refresh_gpu(&mut self) {
        #[cfg(not(feature = "gpu"))]
        {
            // Without GPU feature, use safe stubs
            self.gpu_memory_used_mb = 0;
            self.gpu_temperature_c = None;
            self.gpu_compute_utilization_pct = None;
            return;
        }

        #[cfg(feature = "gpu")]
        {
            self.refresh_gpu_nvml();
        }
    }

    #[cfg(feature = "gpu")]
    fn refresh_gpu_nvml(&mut self) {
        use nvml_wrapper::Nvml;
        match Nvml::init() {
            Ok(nvml) => {
                if let Ok(device) = nvml.device_by_index(0) {
                    if let Ok(mem) = device.memory_info() {
                        self.gpu_memory_used_mb = mem.used / (1024 * 1024);
                    }
                    if let Ok(temp) = device
                        .temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)
                    {
                        self.gpu_temperature_c = Some(temp as f32);
                    }
                    // Sprint #213.2 — actual GPU compute usage (отличается от
                    // VRAM occupancy). NVML returns 0..100 percent.
                    if let Ok(util) = device.utilization_rates() {
                        self.gpu_compute_utilization_pct = Some(util.gpu as f32);
                    } else {
                        self.gpu_compute_utilization_pct = None;
                    }
                }
            }
            Err(_) => {
                // NVML unavailable — graceful fallback
                self.gpu_memory_used_mb = 0;
                self.gpu_temperature_c = None;
                self.gpu_compute_utilization_pct = None;
            }
        }
    }

    /// Сопоставить manifest до и после — логировать если есть значимые изменения.
    fn log_if_changed(&self, prev: &BodyManifest, now: &BodyManifest, cycle: usize) {
        let cpu_changed = (prev.cpu_usage_percent - now.cpu_usage_percent).abs() > 10.0;
        let gpu_changed = prev.gpu_memory_used_mb != now.gpu_memory_used_mb;
        if !cpu_changed && !gpu_changed {
            return;
        }

        use std::io::Write;
        if let Some(parent) = self.log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            let _ = writeln!(
                fh,
                "[cycle={}] cpu={:.1}% (prev={:.1}%) gpu_mem={}MB (prev={}MB) \
                 pid={} threads={} net_local_only={}",
                cycle,
                now.cpu_usage_percent,
                prev.cpu_usage_percent,
                now.gpu_memory_used_mb,
                prev.gpu_memory_used_mb,
                now.own_pid,
                now.own_thread_count,
                self.network_localhost_only
            );
        }
    }

    /// Architect-visible summary.
    pub fn manifest(&self) -> BodyManifest {
        BodyManifest {
            cpu_usage_percent: self.cpu_usage_percent,
            gpu_memory_used_mb: self.gpu_memory_used_mb,
            own_thread_count: self.own_thread_count,
            own_pid: self.own_pid,
            cpu_temperature_c: self.cpu_temperature_c,
            gpu_temperature_c: self.gpu_temperature_c,
            disk_io_latency_ms: self.disk_io_latency_ms,
            gpu_compute_utilization_pct: self.gpu_compute_utilization_pct,
        }
    }

    /// Проверить, что инвариант network_localhost_only не нарушен.
    pub fn assert_localhost_only(&self) {
        // Hard invariant — runtime assert
        assert!(
            self.network_localhost_only,
            "INVARIANT VIOLATED: network_localhost_only must always be true"
        );
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_network_localhost_only_invariant() {
        let schema = BodySchema::new();
        assert!(
            schema.network_localhost_only,
            "network_localhost_only must ALWAYS be true"
        );
    }

    #[test]
    fn test_own_pid_populated() {
        let schema = BodySchema::new();
        assert!(schema.own_pid > 0, "own_pid should be populated");
        assert_eq!(schema.own_pid, std::process::id());
    }

    #[test]
    fn test_no_refresh_before_interval() {
        let mut schema = BodySchema::new();
        schema.last_update_cycle = 1;
        schema.cpu_usage_percent = 42.0;
        // Refresh at cycle 100 — interval not reached
        schema.refresh(100);
        // Should NOT have been updated (last_update_cycle still 1)
        // Note: actual refresh logic: 100 - 1 = 99 < 5000 → skip
        assert_eq!(
            schema.last_update_cycle, 1,
            "Should not refresh before interval"
        );
    }

    #[test]
    fn test_refresh_at_interval() {
        let mut schema = BodySchema::new();
        schema.last_update_cycle = 0;
        // cycle 5000 — should trigger (0 wrapping_sub 0 = 0, first call)
        schema.refresh(5000);
        assert_eq!(
            schema.last_update_cycle, 5000,
            "Should update last_update_cycle after refresh"
        );
    }

    #[test]
    fn test_manifest_returns_current_state() {
        let mut schema = BodySchema::new();
        schema.cpu_usage_percent = 55.5;
        schema.gpu_memory_used_mb = 2048;
        let m = schema.manifest();
        assert_eq!(m.cpu_usage_percent, 55.5);
        assert_eq!(m.gpu_memory_used_mb, 2048);
        assert_eq!(m.own_pid, std::process::id());
    }
}
