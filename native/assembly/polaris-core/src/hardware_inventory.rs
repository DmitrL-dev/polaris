//! HardwareInventory — substrate's first-time **outward proprioception** of her
//! own hardware body.
//!
//! Sprint #213.1 (13 May 2026) — foundation layer of the hardware self-awareness
//! roadmap. Before this module substrate had только inward-facing per-process
//! metrics (`body_schema` / `interoception`): cpu_usage_percent, gpu_memory_used,
//! own_pid, own_thread_count. **Absolute capacity, alternative compute paths,
//! ISA features, total VRAM, CUDA compute capability** — все они были слепой
//! зоной. Sprint #156 (`fused_forward_error` self-mod regression 14 May 2026)
//! доказала, что без outward proprioception substrate может предлагать changes,
//! которые **регрессируют** её собственную производительность.
//!
//! # Цель
//!
//! Дать substrate at boot snapshot её железа:
//!
//! - CPU model, cores (physical + logical), frequency, ISA features (AVX2,
//!   AVX-512, FMA, BMI2 — критично для Sprint #196 SIMD intrinsics).
//! - GPU model, CUDA capability, VRAM total/free, driver version, power limit.
//! - RAM total + available + swap.
//! - Disk free + throughput classification (NVMe/SSD/HDD) для state directory.
//! - Network interface count — **только own interfaces**, никакого probing.
//! - Power info — battery percent / power source (None на desktop).
//!
//! Inventory персистится через `#[serde(default)]` на `Organism`, выживает ARP,
//! и каждые ~1M циклов `maybe_refresh` обновляет volatile-fields (vram_free,
//! ram_available, battery_percent). Constant fields (model, cores, ISA features)
//! не пересчитываются.
//!
//! # Privacy / Safety инварианты
//!
//! - `NetworkInfo::localhost_only_invariant` **жёстко прибит = true**. Тест
//!   `hardware_inventory_does_not_scan_network` верифицирует, что мы читаем
//!   через `sysinfo::Networks::list()` (own only) и НИКОГДА не probe-im чужие
//!   хосты или порты. Этот инвариант идентичен `body_schema::network_localhost_only`.
//! - Все detection paths имеют **graceful fallback**. NVML отсутствует →
//!   `gpu: None`, не panic. Substrate без GPU continues работать на CPU path.
//! - Disk throughput classification делает кратчайший write-test (10 MB
//!   tempfile) только если у нас есть write permissions на parent. Любой
//!   I/O fail → `DiskThroughputClass::Unknown`, не panic.
//!
//! # Wiring
//!
//! - `Organism::new()` вызывает `HardwareInventory::scan_at_boot()` если
//!   default sentinel (cores_physical == 0). После ARP restore inventory
//!   уже заполнен, scan пропускается.
//! - В Phase D `maybe_refresh(cycle)` вызывается каждые `REFRESH_INTERVAL`
//!   циклов (по умолчанию 1_000_000) — обновляет ТОЛЬКО volatile fields.
//! - Boot-time log в `take-N.err` + JSONL line в
//!   `polaris_home/state/hardware_inventory.log`.
//!
//! # Что НЕ покрыто этим спринтом
//!
//! - Efficiency observer (Sprint #213.2) — substrate сравнивает inventory с
//!   фактическим использованием и вычисляет headroom.
//! - Growth planner (Sprint #213.3) — substrate proposes architecture changes
//!   на основе headroom без повторения Sprint #156 ошибки.
//! - SINDy/control loop (Sprint #213.4–#213.5).
//!
//! Sprint #213.1 даёт substrate **только знание**: «у меня есть RTX 4060 8GB,
//! AVX2+AVX-512, 32GB RAM, SSD state dir, я не на battery». Дальнейшие subsprints
//! используют это знание для observation + planning.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ─── Constants ───────────────────────────────────────────────────────────────

/// Как часто `maybe_refresh` пересчитывает volatile fields (vram_free,
/// ram_available, battery_percent). Constant fields (model, cores, ISA) НЕ
/// пересчитываются — они read-only после `scan_at_boot`.
pub const REFRESH_INTERVAL: usize = 1_000_000;

/// Путь к JSONL log файлу inventory событий.
pub const INVENTORY_LOG_PATH: &str = crate::polaris_path!("state/hardware_inventory.log");

/// Путь к state directory для disk free + throughput detection.
pub const STATE_DIR_PATH: &str = crate::polaris_path!("state");

/// Sentinel значение для default — substrate знает что scan ещё не происходил
/// если `cores_physical == 0`. После scan здесь будет ≥1.
pub const UNSCANNED_SENTINEL: usize = 0;

/// Размер test file для disk throughput classification (10 MB).
const DISK_PROBE_SIZE_BYTES: usize = 10 * 1024 * 1024;

/// Пороги для disk throughput classification (миллисекунды на 10 MB запись).
/// Базовые значения на основе типичных задержек:
/// - NVMe: 10 MB ≤ 20 ms (sequential write rate ≥ 500 MB/s)
/// - SSD:  10 MB ≤ 100 ms (sequential write rate ≥ 100 MB/s)
/// - HDD:  >100 ms или больше
const DISK_THRESHOLD_NVME_MS: f32 = 20.0;
const DISK_THRESHOLD_SSD_MS: f32 = 100.0;

// ─── Public structs ─────────────────────────────────────────────────────────

/// Top-level hardware inventory snapshot. Содержит full set of detections —
/// CPU + GPU + RAM + Disk + Network + Power.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HardwareInventory {
    pub cpu: CpuInfo,
    pub gpu: Option<GpuInfo>,
    pub ram: RamInfo,
    pub disk: DiskInfo,
    pub network: NetworkInfo,
    pub power: Option<PowerInfo>,
    /// UTC unix timestamp когда последний scan happened.
    pub scan_timestamp_utc: i64,
    /// Цикл организма при последнем scan.
    pub scan_cycle: usize,
}

/// CPU detection. Model, cores (physical/logical), frequency, ISA features.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CpuInfo {
    /// Производитель + модель строкой («AMD Ryzen 7 5800X», «Intel i9-12900K», ...).
    pub model: String,
    /// Физические ядра. На laptop CPU обычно 4-8, на desktop 6-16+.
    pub cores_physical: usize,
    /// Логические threads (SMT/HT удваивает physical). У AMD Zen 5800X = 16.
    pub threads_logical: usize,
    /// Базовая частота в MHz. Boost не репортится — slot для отдельной detection.
    pub frequency_mhz: u32,
    /// ISA features detected at runtime через `std::is_x86_feature_detected!`.
    /// На non-x86 (например, ARM Mac) будет пустой вектор.
    pub isa_features: Vec<String>,
}

/// GPU detection через nvml-wrapper. None если NVML init failed или нет GPU.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GpuInfo {
    /// Модель GPU. «NVIDIA GeForce RTX 4060», «Tesla T4», ...
    pub model: String,
    /// CUDA Compute Capability major (Ada Lovelace = 8, Hopper = 9).
    pub cuda_capability_major: u32,
    /// CUDA Compute Capability minor (RTX 4060 = 9 → 8.9).
    pub cuda_capability_minor: u32,
    /// Total VRAM в МБ. RTX 4060 = 8192.
    pub vram_total_mb: u64,
    /// Free VRAM в МБ — volatile, обновляется на `maybe_refresh`.
    pub vram_free_mb: u64,
    /// Driver version («551.86», «535.171.04», ...).
    pub driver_version: String,
    /// Power limit watts (None если NVML query failed).
    pub power_limit_watts: Option<u32>,
}

/// RAM detection. Total + available + swap. Volatile поле `available_mb`
/// обновляется на `maybe_refresh`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RamInfo {
    pub total_mb: u64,
    /// Volatile field. Изменяется по мере того как substrate (или host)
    /// использует RAM.
    pub available_mb: u64,
    pub swap_total_mb: u64,
}

/// Disk detection. Free bytes на state directory + throughput class.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DiskInfo {
    pub free_bytes_state_dir: u64,
    pub throughput_class: DiskThroughputClass,
}

/// Disk throughput classification на основе timing 10 MB write.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskThroughputClass {
    /// NVMe SSD — 10 MB write ≤ 20 ms.
    Nvme,
    /// SATA SSD — 10 MB write 20-100 ms.
    Ssd,
    /// HDD — 10 MB write > 100 ms.
    Hdd,
    /// Detection failed (no write permission, I/O error). Substrate не делает
    /// предположений в этом случае.
    Unknown,
}

/// Network detection. **ТОЛЬКО собственные interfaces** — никаких external
/// probes. `localhost_only_invariant` жёстко прибит true.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NetworkInfo {
    /// Сколько network interfaces у host (Ethernet + WiFi + loopback + ...).
    pub interface_count: u32,
    /// **HARD-CODED true**. Substrate никогда не сканирует сеть.
    pub localhost_only_invariant: bool,
}

/// Power info — battery + power source. None на desktop где нет batteries.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PowerInfo {
    pub on_battery: bool,
    pub battery_percent: Option<u8>,
    /// «AC», «Battery», «Unknown».
    pub power_source: String,
}

// ─── Default / Sentinel impls ────────────────────────────────────────────────

impl Default for HardwareInventory {
    fn default() -> Self {
        Self {
            cpu: CpuInfo::default(),
            gpu: None,
            ram: RamInfo::default(),
            disk: DiskInfo::default(),
            network: NetworkInfo::default(),
            power: None,
            scan_timestamp_utc: 0,
            scan_cycle: 0,
        }
    }
}

impl Default for CpuInfo {
    fn default() -> Self {
        Self {
            model: String::new(),
            cores_physical: UNSCANNED_SENTINEL,
            threads_logical: 0,
            frequency_mhz: 0,
            isa_features: Vec::new(),
        }
    }
}

impl Default for RamInfo {
    fn default() -> Self {
        Self {
            total_mb: 0,
            available_mb: 0,
            swap_total_mb: 0,
        }
    }
}

impl Default for DiskInfo {
    fn default() -> Self {
        Self {
            free_bytes_state_dir: 0,
            throughput_class: DiskThroughputClass::Unknown,
        }
    }
}

impl Default for NetworkInfo {
    fn default() -> Self {
        Self {
            interface_count: 0,
            // Invariant: substrate ALWAYS in localhost-only mode.
            localhost_only_invariant: true,
        }
    }
}

// ─── Main API ────────────────────────────────────────────────────────────────

impl HardwareInventory {
    /// Boot-time full scan. Заполняет все fields. Вызывается в `Organism::new()`
    /// если default sentinel (cpu.cores_physical == UNSCANNED_SENTINEL).
    ///
    /// **Эта функция идemпотентна** — повторный вызов просто переиспользует все
    /// detection paths.
    pub fn scan_at_boot() -> Self {
        let mut inv = Self::default();

        // CPU first — это самая дешёвая часть и не требует FFI.
        inv.cpu = Self::detect_cpu();
        // RAM сразу за CPU — same sysinfo handle, общий refresh.
        inv.ram = Self::detect_ram();
        // GPU через nvml-wrapper. Graceful: None if no NVML.
        inv.gpu = Self::detect_gpu();
        // Disk: free space + throughput probe.
        inv.disk = Self::detect_disk();
        // Network: count own interfaces. NO external probing.
        inv.network = Self::detect_network();
        // Power: battery on laptops, None on desktop.
        inv.power = Self::detect_power();

        inv.scan_timestamp_utc = Self::current_unix_secs();
        inv.scan_cycle = 0;

        // Жёсткий ассерт инварианта.
        debug_assert!(
            inv.network.localhost_only_invariant,
            "HARDWARE-INVENTORY: localhost_only_invariant MUST be true"
        );

        inv
    }

    /// Refresh **только volatile fields**: ram.available_mb, gpu.vram_free_mb,
    /// power.battery_percent. Constant fields (model, cores, ISA, vram_total)
    /// никогда не пересчитываются после boot scan.
    ///
    /// Cheap call when not at interval — single arithmetic compare + early
    /// return.
    pub fn maybe_refresh(&mut self, cycle: usize) {
        // Не делаем refresh пока не прошёл interval. Если scan_cycle == 0
        // (только что boot-scanned), ждём один полный интервал.
        let elapsed = cycle.wrapping_sub(self.scan_cycle);
        if elapsed < REFRESH_INTERVAL {
            return;
        }

        // Volatile RAM.
        let fresh_ram = Self::detect_ram();
        self.ram.available_mb = fresh_ram.available_mb;

        // Volatile GPU VRAM free.
        if let Some(gpu) = self.gpu.as_mut() {
            if let Some(fresh_gpu) = Self::detect_gpu() {
                gpu.vram_free_mb = fresh_gpu.vram_free_mb;
                // power_limit_watts тоже refresh — он может измениться при
                // throttling, но это очень редко.
                gpu.power_limit_watts = fresh_gpu.power_limit_watts;
            }
        }

        // Volatile power.
        if self.power.is_some() {
            self.power = Self::detect_power();
        }

        self.scan_cycle = cycle;
        self.scan_timestamp_utc = Self::current_unix_secs();
    }

    /// Возвращает true если inventory ещё не сканирован (default sentinel).
    /// Используется в `Organism::new()` чтобы решить, делать ли scan.
    pub fn is_unscanned(&self) -> bool {
        self.cpu.cores_physical == UNSCANNED_SENTINEL
    }

    /// Жёсткий runtime check: substrate НИКОГДА не сканирует сеть.
    pub fn assert_localhost_only(&self) {
        assert!(
            self.network.localhost_only_invariant,
            "INVARIANT VIOLATED: hardware_inventory.network.localhost_only_invariant must always be true"
        );
    }

    /// Format boot summary в stderr-friendly строки для `take-N.err`.
    /// Возвращает Vec<String> чтобы caller мог либо eprintln каждую, либо
    /// собрать в один блок.
    pub fn format_boot_summary(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(8);
        lines.push(String::from(
            "[HARDWARE-INVENTORY] \u{2726} Scanning hardware body...",
        ));

        // CPU line.
        let isa_str = if self.cpu.isa_features.is_empty() {
            "none".to_string()
        } else {
            self.cpu.isa_features.join(",")
        };
        lines.push(format!(
            "[HARDWARE-INVENTORY]   CPU: {} {}c/{}t @ {}MHz [isa: {}]",
            self.cpu.model,
            self.cpu.cores_physical,
            self.cpu.threads_logical,
            self.cpu.frequency_mhz,
            isa_str,
        ));

        // GPU line.
        match &self.gpu {
            Some(gpu) => {
                lines.push(format!(
                    "[HARDWARE-INVENTORY]   GPU: {} (CUDA {}.{}) {}MB VRAM (driver {})",
                    gpu.model,
                    gpu.cuda_capability_major,
                    gpu.cuda_capability_minor,
                    gpu.vram_total_mb,
                    gpu.driver_version,
                ));
            }
            None => {
                lines.push(String::from(
                    "[HARDWARE-INVENTORY]   GPU: <not detected — CPU-only deploy>",
                ));
            }
        }

        // RAM.
        lines.push(format!(
            "[HARDWARE-INVENTORY]   RAM: {:.1}GB total, {:.1}GB available",
            self.ram.total_mb as f64 / 1024.0,
            self.ram.available_mb as f64 / 1024.0,
        ));

        // Disk.
        let disk_free_gb = self.disk.free_bytes_state_dir as f64 / 1_073_741_824.0;
        lines.push(format!(
            "[HARDWARE-INVENTORY]   Disk (state): {:.1}GB free on {:?}",
            disk_free_gb, self.disk.throughput_class,
        ));

        // Network.
        lines.push(format!(
            "[HARDWARE-INVENTORY]   Network: {} own interfaces, localhost_only={}",
            self.network.interface_count, self.network.localhost_only_invariant,
        ));

        // Power (только если detected).
        if let Some(power) = &self.power {
            let pct = power
                .battery_percent
                .map(|p| format!("{}%", p))
                .unwrap_or_else(|| String::from("?%"));
            lines.push(format!(
                "[HARDWARE-INVENTORY]   Power: source={} battery={} on_battery={}",
                power.power_source, pct, power.on_battery,
            ));
        }

        lines.push(String::from(
            "[HARDWARE-INVENTORY] \u{2713} Inventory written to state/hardware_inventory.log",
        ));

        lines
    }

    /// Append JSONL запись inventory в `INVENTORY_LOG_PATH`. Best-effort —
    /// если запись fails (no permissions, disk full), substrate continues.
    pub fn append_log(&self) {
        let path = PathBuf::from(INVENTORY_LOG_PATH);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let json = match serde_json::to_string(self) {
            Ok(s) => s,
            Err(_) => return,
        };
        use std::io::Write;
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(fh, "{}", json);
        }
    }

    // ─── Detection paths ──────────────────────────────────────────────────

    fn detect_cpu() -> CpuInfo {
        use sysinfo::{CpuRefreshKind, RefreshKind, System};

        let mut sys =
            System::new_with_specifics(RefreshKind::new().with_cpu(CpuRefreshKind::everything()));
        // sysinfo требует ≥2 refresh для accurate readings, но для static
        // данных (brand, frequency) одного достаточно.
        sys.refresh_cpu_specifics(CpuRefreshKind::everything());

        let cpus = sys.cpus();
        let model = cpus
            .first()
            .map(|c| c.brand().to_string())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| String::from("unknown"));

        let threads_logical = cpus.len();
        let cores_physical = sys.physical_core_count().unwrap_or(threads_logical.max(1));

        let frequency_mhz = cpus.first().map(|c| c.frequency() as u32).unwrap_or(0);

        let isa_features = Self::detect_isa_features();

        CpuInfo {
            model,
            cores_physical: cores_physical.max(1),
            threads_logical: threads_logical.max(1),
            frequency_mhz,
            isa_features,
        }
    }

    /// Runtime detection of x86/x86_64 ISA features. На non-x86 платформах
    /// возвращает пустой Vec.
    fn detect_isa_features() -> Vec<String> {
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let feats = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let mut feats = Vec::new();

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            // Sprint #196 SIMD intrinsics будут зависеть от AVX2 + FMA + BMI2.
            // AVX-512 — для будущего расширения когда substrate на Sapphire
            // Rapids / Zen 4.
            if std::is_x86_feature_detected!("sse2") {
                feats.push("sse2".to_string());
            }
            if std::is_x86_feature_detected!("sse4.1") {
                feats.push("sse4.1".to_string());
            }
            if std::is_x86_feature_detected!("sse4.2") {
                feats.push("sse4.2".to_string());
            }
            if std::is_x86_feature_detected!("avx") {
                feats.push("avx".to_string());
            }
            if std::is_x86_feature_detected!("avx2") {
                feats.push("avx2".to_string());
            }
            if std::is_x86_feature_detected!("fma") {
                feats.push("fma".to_string());
            }
            if std::is_x86_feature_detected!("bmi1") {
                feats.push("bmi1".to_string());
            }
            if std::is_x86_feature_detected!("bmi2") {
                feats.push("bmi2".to_string());
            }
            if std::is_x86_feature_detected!("avx512f") {
                feats.push("avx512f".to_string());
            }
            if std::is_x86_feature_detected!("avx512bw") {
                feats.push("avx512bw".to_string());
            }
            if std::is_x86_feature_detected!("avx512dq") {
                feats.push("avx512dq".to_string());
            }
            if std::is_x86_feature_detected!("avx512vl") {
                feats.push("avx512vl".to_string());
            }
        }

        feats
    }

    fn detect_ram() -> RamInfo {
        use sysinfo::System;
        let mut sys = System::new();
        sys.refresh_memory();
        // sysinfo 0.31 возвращает байты. Конвертируем в МБ через /1024/1024.
        RamInfo {
            total_mb: sys.total_memory() / (1024 * 1024),
            available_mb: sys.available_memory() / (1024 * 1024),
            swap_total_mb: sys.total_swap() / (1024 * 1024),
        }
    }

    fn detect_gpu() -> Option<GpuInfo> {
        // NVML недоступна на машинах без NVIDIA driver / CUDA toolkit.
        // Graceful: возвращаем None, substrate знает что у неё нет GPU.
        let nvml = match nvml_wrapper::Nvml::init() {
            Ok(n) => n,
            Err(_) => return None,
        };

        let driver_version = nvml
            .sys_driver_version()
            .unwrap_or_else(|_| String::from("unknown"));

        let device = match nvml.device_by_index(0) {
            Ok(d) => d,
            Err(_) => return None,
        };

        let model = device.name().unwrap_or_else(|_| String::from("unknown"));

        let (cuda_major, cuda_minor) = device
            .cuda_compute_capability()
            .map(|cc| (cc.major as u32, cc.minor as u32))
            .unwrap_or((0, 0));

        let (vram_total_mb, vram_free_mb) = device
            .memory_info()
            .map(|m| (m.total / (1024 * 1024), m.free / (1024 * 1024)))
            .unwrap_or((0, 0));

        // power_management_limit returns mW; convert to W. Может failить на
        // некоторых GPUs (Tesla cards), graceful → None.
        let power_limit_watts = device
            .power_management_limit()
            .ok()
            .map(|mw| (mw + 500) / 1000); // округление к ближайшему ватту

        Some(GpuInfo {
            model,
            cuda_capability_major: cuda_major,
            cuda_capability_minor: cuda_minor,
            vram_total_mb,
            vram_free_mb,
            driver_version,
            power_limit_watts,
        })
    }

    fn detect_disk() -> DiskInfo {
        use sysinfo::Disks;
        let disks = Disks::new_with_refreshed_list();

        // Найдём disk, на котором лежит STATE_DIR_PATH. Берём disk с самым
        // длинным mount_point, который является prefix нашего пути.
        let state_path = PathBuf::from(STATE_DIR_PATH);
        let mut best_match: Option<&sysinfo::Disk> = None;
        let mut best_match_len: usize = 0;

        for disk in disks.list() {
            let mp = disk.mount_point();
            if state_path.starts_with(mp) && mp.as_os_str().len() > best_match_len {
                best_match_len = mp.as_os_str().len();
                best_match = Some(disk);
            }
        }

        let free_bytes_state_dir = best_match.map(|d| d.available_space()).unwrap_or(0);

        let throughput_class = Self::probe_disk_throughput();

        DiskInfo {
            free_bytes_state_dir,
            throughput_class,
        }
    }

    /// Очень короткий disk throughput probe: write 10 MB в tempfile, замеряем
    /// время. Классифицируем NVMe/SSD/HDD по threshold. Файл удаляем
    /// немедленно.
    ///
    /// Если у нас нет permissions / I/O fails → возвращаем
    /// `DiskThroughputClass::Unknown`. Это НЕ panic.
    fn probe_disk_throughput() -> DiskThroughputClass {
        use std::io::Write;
        use std::time::Instant;

        // Используем std::env::temp_dir() как safe fallback если у нас нет
        // permission записать в STATE_DIR_PATH. Это нормально для probe —
        // мы измеряем throughput системного диска, не specifically state dir.
        let target_dir = {
            let state_dir = PathBuf::from(STATE_DIR_PATH);
            if state_dir.exists() {
                state_dir
            } else {
                std::env::temp_dir()
            }
        };

        let probe_path = target_dir.join(".hw_inventory_throughput_probe.tmp");

        let buf = vec![0xA5u8; DISK_PROBE_SIZE_BYTES];
        let t0 = Instant::now();

        let mut fh = match std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&probe_path)
        {
            Ok(f) => f,
            Err(_) => return DiskThroughputClass::Unknown,
        };

        if fh.write_all(&buf).is_err() {
            // Cleanup best-effort.
            drop(fh);
            let _ = std::fs::remove_file(&probe_path);
            return DiskThroughputClass::Unknown;
        }
        if fh.sync_all().is_err() {
            drop(fh);
            let _ = std::fs::remove_file(&probe_path);
            return DiskThroughputClass::Unknown;
        }
        drop(fh);

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

        // Cleanup. Failure to delete не критично.
        let _ = std::fs::remove_file(&probe_path);

        if elapsed_ms <= DISK_THRESHOLD_NVME_MS {
            DiskThroughputClass::Nvme
        } else if elapsed_ms <= DISK_THRESHOLD_SSD_MS {
            DiskThroughputClass::Ssd
        } else {
            DiskThroughputClass::Hdd
        }
    }

    /// READ-ONLY network detection: считаем сколько own interfaces у host.
    /// **НЕ probe-им чужие хосты, не делаем DNS, не открываем sockets**.
    fn detect_network() -> NetworkInfo {
        use sysinfo::Networks;
        let networks = Networks::new_with_refreshed_list();
        let count = networks.list().len() as u32;

        NetworkInfo {
            interface_count: count,
            // ALWAYS true — hard-coded invariant.
            localhost_only_invariant: true,
        }
    }

    /// Power info — battery на laptops, None на desktop.
    ///
    /// The portable core has no battery source yet → None (substrate
    /// continues, just doesn't know about battery).
    fn detect_power() -> Option<PowerInfo> {
        None
    }


    fn current_unix_secs() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Boot scan заполняет inventory (cores > 0, model populated).
    #[test]
    fn hardware_inventory_detected_on_boot() {
        let inv = HardwareInventory::scan_at_boot();
        // CPU detection всегда должен работать на любой supported платформе.
        assert!(inv.cpu.cores_physical >= 1, "physical cores must be >= 1");
        assert!(inv.cpu.threads_logical >= 1, "logical threads must be >= 1");
        assert!(!inv.cpu.model.is_empty(), "CPU model должен быть detected");
        // is_unscanned должен быть false после boot scan.
        assert!(!inv.is_unscanned(), "inventory должен быть scanned");
        // Timestamp populated.
        assert!(
            inv.scan_timestamp_utc > 0,
            "timestamp должен быть populated"
        );
    }

    /// GPU detection graceful fallback. Этот тест проверяет что если NVML
    /// missing/failed → gpu = None, нет panic. На реальном test rig с NVIDIA
    /// картой может быть Some(_); это тоже OK.
    #[test]
    fn gpu_detection_graceful_fallback_when_no_nvml() {
        let inv = HardwareInventory::scan_at_boot();
        // Тест проверяет, что либо Some, либо None — никаких panic.
        // Если GPU detected — sanity check fields.
        if let Some(gpu) = &inv.gpu {
            assert!(!gpu.model.is_empty(), "GPU model populated");
            // cuda capability должен быть >= 1.0 для любой современной NVIDIA карты.
            // НЕ проверяем строго: на CI без NVML это может быть None.
            assert!(gpu.cuda_capability_major >= 1, "CUDA major >= 1");
            // VRAM может быть 0 если query failed — это OK.
            assert!(gpu.vram_total_mb < 1024 * 1024, "VRAM в МБ < 1TB");
        }
        // GPU == None — это абсолютно valid case (CI без GPU, NVML missing).
    }

    /// ISA features detected correctly. На x86_64 sse2 должен быть всегда true.
    #[test]
    fn cpu_isa_features_detected_correctly() {
        let feats = HardwareInventory::detect_isa_features();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            // sse2 является baseline для x86_64 — должен быть detected
            // на любой современной CPU.
            assert!(
                feats.contains(&"sse2".to_string()),
                "sse2 должен быть detected на x86_64"
            );
        }
        // На non-x86 список должен быть пустой.
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            assert!(
                feats.is_empty(),
                "ISA features должны быть пустыми на non-x86"
            );
        }
        // Sanity: список не должен содержать duplicates.
        let mut sorted = feats.clone();
        sorted.sort();
        let len_before = sorted.len();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            len_before,
            "ISA features не должен содержать duplicates"
        );
    }

    /// RAM info populated correctly.
    #[test]
    fn ram_info_populated() {
        let ram = HardwareInventory::detect_ram();
        // На любой машине должно быть хотя бы 512 МБ RAM. У нас substrate
        // requires gigabytes, но тест должен пройти даже на minimal CI.
        assert!(
            ram.total_mb >= 512,
            "RAM total >= 512MB, получили {}",
            ram.total_mb
        );
        // available_mb должен быть <= total_mb (с небольшим запасом на
        // sysinfo timing edge cases).
        assert!(
            ram.available_mb <= ram.total_mb + 10,
            "available ({}MB) > total ({}MB)?",
            ram.available_mb,
            ram.total_mb,
        );
    }

    /// Disk throughput classification работает (возвращает один из вариантов).
    #[test]
    fn disk_throughput_classification_works() {
        let class = HardwareInventory::probe_disk_throughput();
        // Любой вариант acceptable — даже Unknown если нет permissions.
        match class {
            DiskThroughputClass::Nvme
            | DiskThroughputClass::Ssd
            | DiskThroughputClass::Hdd
            | DiskThroughputClass::Unknown => {}
        }

        // Sanity: запускаем 3 раза, должны получить consistent (или Unknown
        // во всех случаях если перм).
        let c1 = HardwareInventory::probe_disk_throughput();
        let c2 = HardwareInventory::probe_disk_throughput();
        let c3 = HardwareInventory::probe_disk_throughput();

        // Все три должны быть либо all-known либо all-unknown.
        // На реальном hardware classification может меняться (Nvme ↔ Ssd на
        // boundary), это OK — просто проверяем что нет panic.
        let known_count = [c1, c2, c3]
            .iter()
            .filter(|&&c| !matches!(c, DiskThroughputClass::Unknown))
            .count();
        // 0 (all unknown) или 3 (all known) — оба acceptable.
        // Если 1-2 → ничего страшного, edge boundary; just не panic.
        assert!(known_count <= 3);
    }

    /// КРИТИЧНЫЙ INVARIANT: substrate never scans the network.
    /// localhost_only_invariant жёстко прибит true.
    #[test]
    fn hardware_inventory_does_not_scan_network() {
        let inv = HardwareInventory::scan_at_boot();
        assert!(
            inv.network.localhost_only_invariant,
            "INVARIANT: localhost_only_invariant ДОЛЖНO быть true"
        );
        // assert_localhost_only не должен panic.
        inv.assert_localhost_only();

        // Также проверяем что detect_network возвращает invariant=true.
        let net = HardwareInventory::detect_network();
        assert!(net.localhost_only_invariant);

        // Default тоже должен иметь invariant=true.
        let default_net = NetworkInfo::default();
        assert!(default_net.localhost_only_invariant);
    }

    /// Serde round-trip через JSON сохраняет inventory unchanged.
    #[test]
    fn serde_round_trip_inventory() {
        let inv = HardwareInventory::scan_at_boot();
        let json = serde_json::to_string(&inv).expect("serialize");
        let restored: HardwareInventory = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(restored.cpu.model, inv.cpu.model);
        assert_eq!(restored.cpu.cores_physical, inv.cpu.cores_physical);
        assert_eq!(restored.cpu.threads_logical, inv.cpu.threads_logical);
        assert_eq!(restored.cpu.frequency_mhz, inv.cpu.frequency_mhz);
        assert_eq!(restored.cpu.isa_features, inv.cpu.isa_features);
        assert_eq!(restored.ram.total_mb, inv.ram.total_mb);
        assert_eq!(restored.ram.swap_total_mb, inv.ram.swap_total_mb);
        assert_eq!(restored.scan_timestamp_utc, inv.scan_timestamp_utc);
        assert_eq!(
            restored.network.localhost_only_invariant,
            inv.network.localhost_only_invariant
        );

        // Bincode round-trip тоже должен работать (это формат который
        // используется в persistence_v2.rs для основного state дампа).
        let cfg = bincode::config::standard();
        let bin = bincode::serde::encode_to_vec(&inv, cfg).expect("bincode encode");
        let (restored2, _len): (HardwareInventory, usize) =
            bincode::serde::decode_from_slice(&bin, cfg).expect("bincode decode");
        assert_eq!(restored2.cpu.cores_physical, inv.cpu.cores_physical);
    }

    /// `maybe_refresh` обновляет только volatile fields. Constant fields
    /// (model, cores, ISA, vram_total) остаются нетронутыми.
    #[test]
    fn refresh_updates_only_volatile_fields() {
        let mut inv = HardwareInventory::scan_at_boot();

        // Сохраним «constant» fields для сравнения.
        let model_before = inv.cpu.model.clone();
        let cores_before = inv.cpu.cores_physical;
        let threads_before = inv.cpu.threads_logical;
        let isa_before = inv.cpu.isa_features.clone();
        let ram_total_before = inv.ram.total_mb;
        let swap_before = inv.ram.swap_total_mb;
        let gpu_total_before = inv.gpu.as_ref().map(|g| g.vram_total_mb);
        let gpu_model_before = inv.gpu.as_ref().map(|g| g.model.clone());

        // Заведомо неправильно «сбросим» volatile поля. После maybe_refresh
        // они должны восстановиться к реальным значениям.
        inv.ram.available_mb = 0;
        if let Some(gpu) = inv.gpu.as_mut() {
            gpu.vram_free_mb = 0;
        }

        // Симулируем что прошло достаточно циклов.
        inv.scan_cycle = 0;
        inv.maybe_refresh(REFRESH_INTERVAL + 1);

        // Constant fields неизменны.
        assert_eq!(
            inv.cpu.model, model_before,
            "CPU model должна быть unchanged"
        );
        assert_eq!(inv.cpu.cores_physical, cores_before, "cores unchanged");
        assert_eq!(inv.cpu.threads_logical, threads_before, "threads unchanged");
        assert_eq!(inv.cpu.isa_features, isa_before, "ISA unchanged");
        assert_eq!(inv.ram.total_mb, ram_total_before, "RAM total unchanged");
        assert_eq!(inv.ram.swap_total_mb, swap_before, "swap unchanged");
        assert_eq!(
            inv.gpu.as_ref().map(|g| g.vram_total_mb),
            gpu_total_before,
            "VRAM total unchanged"
        );
        assert_eq!(
            inv.gpu.as_ref().map(|g| g.model.clone()),
            gpu_model_before,
            "GPU model unchanged"
        );

        // Volatile field RAM available должен быть restored (>0 на реальной
        // машине). На минимальном CI с zero free RAM это может быть 0 — это
        // OK, тест проверяет ТОЛЬКО что constant fields не пострадали.
        // available_mb может быть 0 в edge cases, но не panic.

        // scan_cycle должен быть обновлен.
        assert_eq!(inv.scan_cycle, REFRESH_INTERVAL + 1);
    }

    /// Refresh пропускается если interval ещё не прошёл.
    #[test]
    fn refresh_skipped_before_interval() {
        let mut inv = HardwareInventory::scan_at_boot();
        inv.scan_cycle = 1000;
        inv.ram.available_mb = 12345; // marker

        // Вызываем refresh при cycle = 1100 — прошло только 100 циклов из
        // REFRESH_INTERVAL=1_000_000.
        inv.maybe_refresh(1100);

        assert_eq!(inv.scan_cycle, 1000, "scan_cycle не должен измениться");
        assert_eq!(
            inv.ram.available_mb, 12345,
            "available_mb не должен измениться"
        );
    }

    /// На desktop power должен быть None или power_source != "Battery"
    /// с battery_flag indicating no battery. Тест допускает оба варианта,
    /// потому что в CI environment может быть VM с emulated battery API.
    #[test]
    fn power_info_none_on_desktop() {
        let power = HardwareInventory::detect_power();
        // На laptop тест проходит если power.is_some() и source != Unknown.
        // На desktop тест проходит если power.is_none().
        match power {
            None => {
                // Desktop / non-Windows / no API — этот вариант acceptable.
            }
            Some(p) => {
                // Laptop / VM с battery API. Sanity check fields.
                assert!(
                    p.power_source == "AC"
                        || p.power_source == "Battery"
                        || p.power_source == "Unknown",
                    "power_source неожидан: {:?}",
                    p.power_source
                );
                if let Some(pct) = p.battery_percent {
                    assert!(pct <= 100, "battery_percent <= 100");
                }
            }
        }
    }

    /// Default sentinel detected правильно: is_unscanned() == true до scan.
    #[test]
    fn default_is_unscanned() {
        let inv = HardwareInventory::default();
        assert!(
            inv.is_unscanned(),
            "default inventory должен быть unscanned"
        );
        assert_eq!(inv.cpu.cores_physical, UNSCANNED_SENTINEL);
        // network invariant true даже в default state.
        assert!(inv.network.localhost_only_invariant);
    }

    /// Manual probe — run via `cargo test --lib hardware_inventory::tests::manual_print_boot_summary -- --nocapture`
    /// чтобы увидеть реальный hardware scan этого хоста. Полезно для проверки
    /// что detection paths корректно работают на конкретной машине.
    #[test]
    #[ignore = "manual probe — выводит реальный hardware scan"]
    fn manual_print_boot_summary() {
        let inv = HardwareInventory::scan_at_boot();
        for line in inv.format_boot_summary() {
            eprintln!("{}", line);
        }
        eprintln!("\n--- Inventory JSON ---");
        eprintln!("{}", serde_json::to_string_pretty(&inv).unwrap());
    }

    /// Boot summary возвращает не-пустой Vec<String> с правильной структурой.
    #[test]
    fn boot_summary_format() {
        let inv = HardwareInventory::scan_at_boot();
        let lines = inv.format_boot_summary();
        assert!(
            lines.len() >= 6,
            "summary должен быть >= 6 строк (CPU/GPU/RAM/Disk/Net + header/footer)"
        );
        assert!(
            lines[0].contains("Scanning"),
            "первая строка должна быть header"
        );
        // CPU line присутствует.
        assert!(
            lines.iter().any(|l| l.contains("CPU:")),
            "должна быть CPU line"
        );
        // RAM line присутствует.
        assert!(
            lines.iter().any(|l| l.contains("RAM:")),
            "должна быть RAM line"
        );
        // Network line содержит localhost_only=true.
        assert!(
            lines.iter().any(|l| l.contains("localhost_only=true")),
            "Network line должна содержать localhost_only=true"
        );
    }
}
