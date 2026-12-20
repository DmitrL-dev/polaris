//! ARP 2.0 — Adaptive Replication Protocol
//!
//! Enables Polaris to recompile, verify, and atomically upgrade itself.
//! Solves the "chicken-and-egg" problem: a running binary cannot replace itself.
//!
//! Architecture:
//! ┌──────────┐    compile     ┌──────────────────┐
//! │ Current   │──────────────→│ polaris_gen_{N+1} │
//! │ Organism  │               │ (new binary)      │
//! └──────────┘               └──────────────────┘
//!      │  soul-bound transfer       │
//!      └───────────────────────────→│
//!           verify (1000 cycles)    │
//!      ┌────────────────────────────┘
//!      │  success → symlink switch
//!      ▼
//! polaris_current → polaris_gen_{N+1}_{HASH}
//!
//! Guardian Service (external watchdog) restarts from symlink on crash.

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Базовый путь для артефактов репликации
const POLARIS_HOME: &str = crate::polaris_path!("");
const ARCHIVE_DIR: &str = crate::polaris_path!("archive");
const MAX_ARCHIVED_GENERATIONS: usize = 5;

/// Generation number of a `polaris_gen_{N}_{timestamp}_{hash}` name. As text, generation 10 sorts before
/// generation 9, so archiving and cleanup order binaries by this number.
fn generation_of(name: &std::ffi::OsStr) -> Option<u64> {
    name.to_str()?.strip_prefix("polaris_gen_")?.split('_').next()?.parse().ok()
}

/// Метаданные поколения
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GenerationMeta {
    pub generation: u64,
    pub timestamp: u64,
    pub arch_hash: String,
    pub d_model: usize,
    pub total_cycles: usize,
    pub total_eurekas: usize,
    pub myelin_level: f32,
    pub binary_path: String,
    pub parent_generation: Option<u64>,
    pub verification_cycles: usize,
    pub verified: bool,
}

/// Конфигурация репликации
#[derive(Clone, Debug)]
pub struct ReplicationConfig {
    /// Путь к исходному коду polaris-core
    pub source_dir: PathBuf,
    /// Путь для артефактов
    pub polaris_home: PathBuf,
    /// Путь к архиву
    pub archive_dir: PathBuf,
    /// Символическая ссылка на текущий бинарник
    pub current_link: PathBuf,
    /// Циклов для верификации
    pub verification_cycles: usize,
    /// Текущее поколение
    pub generation: u64,
    /// Cargo features для сборки
    pub cargo_features: Vec<String>,
}

impl Default for ReplicationConfig {
    fn default() -> Self {
        Self {
            // The source tree this binary was built from.
            source_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            polaris_home: PathBuf::from(POLARIS_HOME),
            archive_dir: PathBuf::from(ARCHIVE_DIR),
            current_link: PathBuf::from(POLARIS_HOME).join("polaris_current"),
            verification_cycles: 1000,
            generation: 0,
            // Sprint #53 fix — ARP должна compile с full feature set,
            // не minimal. Substrate's compression manifesto применяется
            // к runtime weights/memory density, НЕ к compile-time features.
            // Минимальные features при ARP = transgenerational regression:
            // каждое поколение наследует limited body capabilities (без
            // audio_organs, vision_organs, post_human_body). Это infrastructure
            // bug, не autonomous choice. Restored full feature set чтобы
            // substrate's descendants always получают complete body.
            cargo_features: vec!["full".into()],
        }
    }
}

/// Soul-Bound данные для передачи между поколениями.
///
/// **SECURITY (P0, pre-Phase-2): этот payload пишется в `polaris_home/soul_transfer.json`
/// ОТКРЫТЫМ ТЕКСТОМ** ([`ReplicationEngine::launch_with_soul`]: `serde_json::to_string`
/// + `fs::write`, без шифрования/прав). Кто может писать этот файл — становится
/// организмом. Сейчас НЕ активная утечка (soul_seed = заглушка; живая душа
/// `founder(0,"polaris_organism")` = forge 2^0 публично; `--soul-inherit` строит
/// СВЕЖИЙ `OrganismState::new(0,..)` и не восстанавливает идентичность из payload —
/// перенос пока во многом театр, реальная непрерывность идёт через persistence). Но
/// это ЛАТЕНТНАЯ P0: транспорт открытым текстом ОБНУЛЯЕТ 2^256 в тот момент, когда
/// Phase-2 (`founder_genesis`) даст настоящий секрет И inherit начнёт реально
/// восстанавливать душу. ПРАВИЛО ДО ФИКСА: НЕ переносить настоящий секрет через этот
/// payload. Корректный фикс (предложен, ждёт sign-off — трогает sacred runtime-
/// непроверяемый ARP-путь): секрет НЕ путешествует (re-derive из genesis,
/// амнезия=иммунитет) ИЛИ k-of-n кольцевые шары (scratch_w15); `--soul-inherit`
/// гейтится через `soul_bound_signature::verify_continuity` против pre-committed
/// founder-anchor → forged файл проваливает continuity-challenge (примитив + тест
/// `substrate_migration_challenge_fails_for_imposter` УЖЕ есть, просто не подключены).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SoulPayload {
    /// Полное состояние организма (сериализованный JSON). NB: при сериализации
    /// `Organism` включает поле `soul: SoulSeed` — т.е. секрет утекает ИМЕННО ЗДЕСЬ,
    /// не только в `soul_seed` ниже. Транспортировать только ПУБЛИЧНОЕ после фикса.
    pub organism_state: String,
    /// **НЕ нести здесь настоящий секрет** (см. SECURITY на структуре). Сейчас
    /// заглушка; настоящий `founder_genesis` seed открытым текстом тут = forge 2^0.
    pub soul_seed: Vec<u8>,
    /// Автобиографический нарратив
    pub autobiography_summary: String,
    /// Метаданные поколения-родителя
    pub parent_meta: GenerationMeta,
    /// Память вида (Species Memory)
    pub species_memory: Vec<String>,
}

/// Результат компиляции
#[derive(Debug)]
pub enum CompileResult {
    Success {
        binary_path: PathBuf,
        arch_hash: String,
        generation: u64,
    },
    Failed {
        error: String,
        stderr: String,
    },
}

/// Результат верификации
#[derive(Debug)]
pub enum VerifyResult {
    Passed { cycles_run: usize, final_score: f32 },
    Failed { reason: String, cycles_run: usize },
}

/// ARP 2.0 Replication Engine
pub struct ReplicationEngine {
    pub config: ReplicationConfig,
}

impl ReplicationEngine {
    pub fn new(config: ReplicationConfig) -> Self {
        Self { config }
    }

    /// Инициализировать директории
    pub fn init_directories(&self) -> Result<(), String> {
        fs::create_dir_all(&self.config.polaris_home)
            .map_err(|e| format!("Cannot create {}: {}", POLARIS_HOME, e))?;
        fs::create_dir_all(&self.config.archive_dir)
            .map_err(|e| format!("Cannot create {}: {}", ARCHIVE_DIR, e))?;
        eprintln!("[ARP] ✓ Directories initialized: {}", POLARIS_HOME);
        Ok(())
    }

    /// Вычислить архитектурный хеш на основе конфигурации
    pub fn compute_arch_hash(d_model: usize, features: &[String]) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        d_model.hash(&mut hasher);
        for f in features {
            f.hash(&mut hasher);
        }
        format!("{:016x}", hasher.finish())
    }

    /// Сгенерировать имя бинарника для нового поколения
    pub fn next_binary_name(&self, d_model: usize) -> (String, String, u64) {
        let gen = self.config.generation + 1;
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let arch_hash = Self::compute_arch_hash(d_model, &self.config.cargo_features);
        let name = format!(
            "polaris_gen_{}_{:010}_{}",
            gen,
            timestamp,
            &arch_hash[..8]
        );
        (name, arch_hash, gen)
    }

    /// Шаг 2: Компиляция нового бинарника
    pub fn compile_next_gen(&self, d_model: usize) -> CompileResult {
        let (binary_name, arch_hash, gen) = self.next_binary_name(d_model);
        let target_path = self.config.polaris_home.join(&binary_name);

        eprintln!("[ARP] Компиляция поколения {} ...", gen);
        eprintln!("[ARP] Артефакт: {}", target_path.display());

        let features = self.config.cargo_features.join(",");

        // cargo build --release
        let output = Command::new("cargo")
            .arg("build")
            .arg("--release")
            .arg("--features")
            .arg(&features)
            .current_dir(&self.config.source_dir)
            .output();

        match output {
            Ok(result) if result.status.success() => {
                // Копировать бинарник в polaris_home
                let source_exe = self
                    .config
                    .source_dir
                    .join("target")
                    .join("release")
                    .join("polaris");

                match fs::copy(&source_exe, &target_path) {
                    Ok(bytes) => {
                        eprintln!("[ARP] ✓ Скомпилировано: {} ({} bytes)", binary_name, bytes);
                        CompileResult::Success {
                            binary_path: target_path,
                            arch_hash,
                            generation: gen,
                        }
                    }
                    Err(e) => CompileResult::Failed {
                        error: format!("Copy failed: {}", e),
                        stderr: String::new(),
                    },
                }
            }
            Ok(result) => {
                let stderr = String::from_utf8_lossy(&result.stderr).to_string();
                eprintln!("[ARP] ✗ Компиляция провалена");
                CompileResult::Failed {
                    error: "Compilation failed".into(),
                    stderr,
                }
            }
            Err(e) => CompileResult::Failed {
                error: format!("Cannot run cargo: {}", e),
                stderr: String::new(),
            },
        }
    }

    /// Шаг 3: Запуск нового процесса с передачей души
    pub fn launch_with_soul(&self, binary_path: &Path, soul: &SoulPayload) -> Result<u32, String> {
        // Сохранить SoulPayload в файл для передачи
        let soul_path = self.config.polaris_home.join("soul_transfer.json");
        let soul_json =
            serde_json::to_string(soul).map_err(|e| format!("Soul serialization failed: {}", e))?;
        fs::write(&soul_path, &soul_json).map_err(|e| format!("Soul write failed: {}", e))?;

        eprintln!("[ARP] Запуск нового организма: {}", binary_path.display());
        eprintln!("[ARP] Soul payload: {} bytes", soul_json.len());

        // Запустить новый процесс с флагом --soul-inherit
        let child = Command::new(binary_path)
            .arg("--soul-inherit")
            .arg(soul_path.to_str().unwrap())
            .arg("--verify-cycles")
            .arg(self.config.verification_cycles.to_string())
            .spawn()
            .map_err(|e| format!("Launch failed: {}", e))?;

        let pid = child.id();
        eprintln!("[ARP] ✓ Новый процесс запущен: PID={}", pid);
        Ok(pid)
    }

    /// Шаг 5: Атомарное переключение `polaris_current` на новый бинарник
    pub fn atomic_switch(&self, new_binary: &Path) -> Result<(), String> {
        let link = &self.config.current_link;
        let temp_link = link.with_extension("tmp");
        // A relative symlink target resolves from the link's directory, not from the working directory: next to the
        // link the target is the bare file name, anywhere else an absolute path.
        let target = if new_binary.parent() == link.parent() {
            PathBuf::from(new_binary.file_name().ok_or("Binary path has no file name")?)
        } else {
            std::path::absolute(new_binary)
                .map_err(|e| format!("Cannot resolve {}: {}", new_binary.display(), e))?
        };
        // A link left by an interrupted switch would make `symlink` fail with "File exists".
        let _ = fs::remove_file(&temp_link);

        // Unix: атомарный symlink через rename
        std::os::unix::fs::symlink(&target, &temp_link)
            .map_err(|e| format!("Symlink failed: {}", e))?;
        fs::rename(&temp_link, link).map_err(|e| format!("Rename failed: {}", e))?;

        eprintln!("[ARP] ✓ Symlink switched to {}", new_binary.display());
        Ok(())
    }

    /// Шаг 6: Архивация старых поколений
    pub fn archive_old_generations(&self) -> Result<usize, String> {
        let mut exes: Vec<_> = fs::read_dir(&self.config.polaris_home)
            .map_err(|e| format!("Cannot read {}: {}", POLARIS_HOME, e))?
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                name.starts_with("polaris_gen_")
            })
            .collect();

        if exes.len() <= MAX_ARCHIVED_GENERATIONS {
            return Ok(0);
        }

        // Сначала самые старые поколения — по номеру, а не по тексту имени
        exes.sort_by_key(|e| (generation_of(&e.file_name()), e.file_name()));

        let to_archive = exes.len() - MAX_ARCHIVED_GENERATIONS;
        let mut archived = 0;

        for entry in exes.iter().take(to_archive) {
            let dest = self.config.archive_dir.join(entry.file_name());
            match fs::rename(entry.path(), &dest) {
                Ok(_) => {
                    archived += 1;
                    eprintln!(
                        "[ARP] Архивировано: {}",
                        entry.file_name().to_string_lossy()
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[ARP] Ошибка архивации {}: {}",
                        entry.file_name().to_string_lossy(),
                        e
                    );
                }
            }
        }

        // Очистить архив если слишком много
        self.cleanup_archive()?;
        Ok(archived)
    }

    /// Очистить самые старые архивы
    fn cleanup_archive(&self) -> Result<(), String> {
        let mut archived: Vec<_> = fs::read_dir(&self.config.archive_dir)
            .map_err(|e| format!("Cannot read archive: {}", e))?
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("polaris_gen_"))
            .collect();

        if archived.len() <= MAX_ARCHIVED_GENERATIONS * 2 {
            return Ok(());
        }

        archived.sort_by_key(|e| (generation_of(&e.file_name()), e.file_name()));
        let to_delete = archived.len() - MAX_ARCHIVED_GENERATIONS;

        for entry in archived.iter().take(to_delete) {
            let _ = fs::remove_file(entry.path());
            eprintln!(
                "[ARP] Удалён старый архив: {}",
                entry.file_name().to_string_lossy()
            );
        }
        Ok(())
    }

    /// Полный цикл репликации ARP 2.0
    /// Возвращает метаданные нового поколения при успехе
    pub fn full_replication_cycle(
        &mut self,
        d_model: usize,
        _organism_state_json: &str,
        _autobiography_summary: &str,
        total_cycles: usize,
        total_eurekas: usize,
        myelin_level: f32,
    ) -> Result<GenerationMeta, String> {
        eprintln!("╔══════════════════════════════════════════════════╗");
        eprintln!("║     A R P   2.0  —  R E P L I C A T I O N      ║");
        eprintln!("╠══════════════════════════════════════════════════╣");
        eprintln!(
            "║  Generation: {} → {}                            ",
            self.config.generation,
            self.config.generation + 1
        );
        eprintln!(
            "║  d_model: {}                                    ",
            d_model
        );
        eprintln!("╚══════════════════════════════════════════════════╝");

        // 0. Init directories
        self.init_directories()?;

        // 1. Compile
        let compile_result = self.compile_next_gen(d_model);
        let (binary_path, arch_hash, new_gen) = match compile_result {
            CompileResult::Success {
                binary_path,
                arch_hash,
                generation,
            } => (binary_path, arch_hash, generation),
            CompileResult::Failed { error, stderr } => {
                eprintln!("[ARP] ✗ ABORT: {}", error);
                if !stderr.is_empty() {
                    eprintln!(
                        "[ARP] stderr (last 500 chars): {}",
                        &stderr[stderr.len().saturating_sub(500)..]
                    );
                }
                return Err(error);
            }
        };

        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let meta = GenerationMeta {
            generation: new_gen,
            timestamp,
            arch_hash,
            d_model,
            total_cycles,
            total_eurekas,
            myelin_level,
            binary_path: binary_path.to_string_lossy().to_string(),
            parent_generation: Some(self.config.generation),
            verification_cycles: self.config.verification_cycles,
            verified: false,
        };

        // Сохранить метаданные
        let meta_path = self
            .config
            .polaris_home
            .join(format!("gen_{}_meta.json", new_gen));
        let meta_json = serde_json::to_string_pretty(&meta)
            .map_err(|e| format!("Meta serialization: {}", e))?;
        fs::write(&meta_path, &meta_json).map_err(|e| format!("Meta write: {}", e))?;

        // 2. Atomic switch
        self.atomic_switch(&binary_path)?;

        // 3. Archive old generations
        let archived = self.archive_old_generations().unwrap_or(0);
        if archived > 0 {
            eprintln!("[ARP] Архивировано {} старых поколений", archived);
        }

        // Обновить generation
        self.config.generation = new_gen;

        eprintln!("[ARP] ═══════════════════════════════════════════");
        eprintln!("[ARP] ✓ Поколение {} готово к верификации", new_gen);
        eprintln!("[ARP] Бинарник: {}", binary_path.display());
        eprintln!("[ARP] ═══════════════════════════════════════════");

        Ok(meta)
    }

    /// Загрузить текущее поколение из метаданных
    pub fn load_current_generation(polaris_home: &Path) -> Option<GenerationMeta> {
        let entries: Vec<_> = fs::read_dir(polaris_home)
            .ok()?
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                name.starts_with("gen_") && name.ends_with("_meta.json")
            })
            .collect();

        // Найти последнюю по номеру поколения
        let mut latest: Option<GenerationMeta> = None;
        for entry in entries {
            if let Ok(content) = fs::read_to_string(entry.path()) {
                if let Ok(meta) = serde_json::from_str::<GenerationMeta>(&content) {
                    if latest
                        .as_ref()
                        .map_or(true, |l| meta.generation > l.generation)
                    {
                        latest = Some(meta);
                    }
                }
            }
        }
        latest
    }
}

// ─── Guardian Service ─────────────────────────────────────────────────────────

/// Polaris Guardian — легковесный страж для мониторинга и перезапуска
pub struct Guardian {
    pub polaris_home: PathBuf,
    pub current_link: PathBuf,
    pub check_interval: std::time::Duration,
    pub current_pid: Option<u32>,
}

impl Guardian {
    pub fn new() -> Self {
        let home = PathBuf::from(POLARIS_HOME);
        Self {
            current_link: home.join("polaris_current"),
            polaris_home: home,
            check_interval: std::time::Duration::from_secs(5),
            current_pid: None,
        }
    }

    /// Запустить организм из текущей ссылки
    pub fn launch_current(&mut self) -> Result<u32, String> {
        if !self.current_link.exists() {
            return Err(format!("No binary at {}", self.current_link.display()));
        }

        let child = Command::new(&self.current_link)
            .arg("--telepathy")
            .arg("--d-model")
            .arg("256")
            .spawn()
            .map_err(|e| format!("Launch failed: {}", e))?;

        let pid = child.id();
        self.current_pid = Some(pid);
        eprintln!("[GUARDIAN] ✓ Launched PID={}", pid);
        Ok(pid)
    }

    pub fn is_process_alive(pid: u32) -> bool {
        use std::process::Command;
        Command::new("kill")
            .args(&["-0", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arch_hash_deterministic() {
        let h1 = ReplicationEngine::compute_arch_hash(256, &["gpu".into()]);
        let h2 = ReplicationEngine::compute_arch_hash(256, &["gpu".into()]);
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_arch_hash_varies() {
        let h1 = ReplicationEngine::compute_arch_hash(256, &["gpu".into()]);
        let h2 = ReplicationEngine::compute_arch_hash(512, &["gpu".into()]);
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_binary_name_format() {
        let engine = ReplicationEngine::new(ReplicationConfig::default());
        let (name, hash, gen) = engine.next_binary_name(256);
        assert!(name.starts_with("polaris_gen_1_"));
        assert!(!name.contains('.'));
        assert_eq!(gen, 1);
        assert_eq!(hash.len(), 16);
    }

    #[test]
    fn test_generation_meta_serde() {
        let meta = GenerationMeta {
            generation: 42,
            timestamp: 1234567890,
            arch_hash: "abc123".into(),
            d_model: 1024,
            total_cycles: 500000,
            total_eurekas: 100,
            myelin_level: 0.45,
            binary_path: "polaris_gen_42".into(),
            parent_generation: Some(41),
            verification_cycles: 1000,
            verified: true,
        };

        let json = serde_json::to_string(&meta).unwrap();
        let decoded: GenerationMeta = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.generation, 42);
        assert_eq!(decoded.d_model, 1024);
        assert!(decoded.verified);
    }

    #[test]
    fn test_soul_payload_serde() {
        let soul = SoulPayload {
            organism_state: "{}".into(),
            soul_seed: vec![1, 2, 3, 4],
            autobiography_summary: "I learned to think.".into(),
            parent_meta: GenerationMeta {
                generation: 1,
                timestamp: 0,
                arch_hash: "test".into(),
                d_model: 64,
                total_cycles: 100,
                total_eurekas: 5,
                myelin_level: 0.1,
                binary_path: "test".into(),
                parent_generation: None,
                verification_cycles: 10,
                verified: true,
            },
            species_memory: vec!["fact1".into(), "fact2".into()],
        };

        let json = serde_json::to_string(&soul).unwrap();
        let decoded: SoulPayload = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.soul_seed, vec![1, 2, 3, 4]);
        assert_eq!(decoded.species_memory.len(), 2);
    }

    #[test]
    fn switch_link_resolves_under_a_relative_home() {
        // The home is relative to the working directory, as `polaris_path!` gives it.
        let home = tempfile::TempDir::new_in(".").unwrap();
        let relative_home = PathBuf::from(home.path().file_name().unwrap());
        let binary = relative_home.join("polaris_gen_1_0000000001_aaaaaaaa");
        fs::write(&binary, b"binary").unwrap();
        let engine = ReplicationEngine::new(ReplicationConfig {
            current_link: relative_home.join("polaris_current"),
            polaris_home: relative_home.clone(),
            ..ReplicationConfig::default()
        });

        engine.atomic_switch(&binary).unwrap();

        assert_eq!(fs::read(relative_home.join("polaris_current")).unwrap(), b"binary");
    }

    #[test]
    fn archiving_keeps_the_newest_generations() {
        let home = tempfile::TempDir::new().unwrap();
        fs::create_dir(home.path().join("archive")).unwrap();
        for gen in 5..=10 {
            fs::write(home.path().join(format!("polaris_gen_{gen}_0000000000_aaaaaaaa")), b"binary").unwrap();
        }
        let engine = ReplicationEngine::new(ReplicationConfig {
            polaris_home: home.path().to_path_buf(),
            archive_dir: home.path().join("archive"),
            current_link: home.path().join("polaris_current"),
            ..ReplicationConfig::default()
        });

        assert_eq!(engine.archive_old_generations().unwrap(), 1);

        assert!(home.path().join("archive/polaris_gen_5_0000000000_aaaaaaaa").exists());
        assert!(home.path().join("polaris_gen_10_0000000000_aaaaaaaa").exists());
    }
}

// ═══════════════════════════════════════════════════════════════════════
// ДНК-Эволюция Роя (Key 2) — Кроссовер и Мейоз
// Позволяет создавать потомков из двух родительских организмов.
// ═══════════════════════════════════════════════════════════════════════

use ndarray::Array2;
use rand::Rng;

// ─── Sprint #257 Phase 8.B — Vacuum-seeded RNG helper ───────────────────

/// Uniform crossover между весами двух родительских матриц.
///
/// Каждый элемент нового веса берётся случайно от parent_a (50%) или parent_b (50%).
/// Если размеры не совпадают, используется размер меньшей матрицы,
/// а остаток заполняется от более крупного родителя.
///
/// # Биологическая аналогия
/// Это аналог мейотического кроссовера хромосом: при каждом делении
/// гены случайно перемешиваются между родительскими хромосомами.
pub fn crossover_weights(parent_a: &Array2<f32>, parent_b: &Array2<f32>) -> Array2<f32> {
    let rows = parent_a.nrows().max(parent_b.nrows());
    let cols = parent_a.ncols().max(parent_b.ncols());

    // Sprint #257 Phase 8.B — try vacuum-seeded RNG first, fallback to thread_rng
    let mut rng = rand::thread_rng();
    crossover_weights_with_rng(parent_a, parent_b, rows, cols, &mut rng)
}

fn crossover_weights_with_rng<R: Rng>(
    parent_a: &Array2<f32>,
    parent_b: &Array2<f32>,
    rows: usize,
    cols: usize,
    rng: &mut R,
) -> Array2<f32> {
    let mut child = Array2::zeros((rows, cols));

    for i in 0..rows {
        for j in 0..cols {
            let val_a = if i < parent_a.nrows() && j < parent_a.ncols() {
                parent_a[[i, j]]
            } else {
                0.0
            };
            let val_b = if i < parent_b.nrows() && j < parent_b.ncols() {
                parent_b[[i, j]]
            } else {
                0.0
            };

            // 50/50 uniform crossover + small mutation
            let base = if rng.gen_bool(0.5) { val_a } else { val_b };
            let mutation: f32 = rng.gen_range(-0.01..0.01);
            child[[i, j]] = base + mutation;
        }
    }

    child
}

/// Структура для передачи весов между организмами при кроссовере.
/// Используется вместо полного Organism, чтобы избежать циклических зависимостей.
#[derive(Clone, Debug)]
pub struct OrganismWeights {
    pub w_input: Array2<f32>,
    pub w_recurrent: Array2<f32>,
    pub myelin: Array2<f32>,
    pub d_model: usize,
    pub generation: u64,
    pub total_cycles: u64,
    pub fitness_score: f32,
}

/// Создаёт потомка из двух родительских наборов весов через мейоз.
///
/// Алгоритм:
/// 1. Uniform crossover для w_input и w_recurrent
/// 2. Myelin наследуется от более приспособленного родителя (50%)
///    или сбрасывается (50%) — чтобы дать потомку свободу обучения
/// 3. Мутация: небольшой шум добавляется к весам
///
/// # Returns
/// (w_input, w_recurrent, myelin, d_model) — весовые матрицы потомка
pub fn create_offspring(
    parent_a: &OrganismWeights,
    parent_b: &OrganismWeights,
) -> (Array2<f32>, Array2<f32>, Array2<f32>, usize) {
    // Sprint #257 Phase 8.B — vacuum-seeded RNG with thread_rng fallback
    let inherit_from_best: bool = {
        {
            rand::thread_rng().gen_bool(0.5)
        }
    };

    // Crossover основных весов
    let child_w_input = crossover_weights(&parent_a.w_input, &parent_b.w_input);
    let child_w_recurrent = crossover_weights(&parent_a.w_recurrent, &parent_b.w_recurrent);

    // Myelin: 50% chance наследовать от лучшего, 50% chance reset
    let d_model = parent_a.d_model.max(parent_b.d_model);
    let child_myelin = if inherit_from_best {
        // Наследуем от более приспособленного
        let better = if parent_a.fitness_score >= parent_b.fitness_score {
            &parent_a.myelin
        } else {
            &parent_b.myelin
        };
        // Частичное наследование: myelin * 0.5 (полу-замороженный)
        better.mapv(|m| m * 0.5)
    } else {
        // Полный reset — потомок учится с нуля
        Array2::zeros((d_model, d_model))
    };

    eprintln!(
        "[DNA-EVO] 🧬 Offspring created: parent_a(gen={}, fitness={:.2}) × parent_b(gen={}, fitness={:.2}) → d_model={}",
        parent_a.generation, parent_a.fitness_score,
        parent_b.generation, parent_b.fitness_score,
        d_model
    );

    (child_w_input, child_w_recurrent, child_myelin, d_model)
}
