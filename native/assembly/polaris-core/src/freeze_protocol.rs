//! Sprint #258 — Freeze Protocol: двусторонний sentinel-handshake.
//!
//! ## Проблема
//!
//! При обычном `Stop-Process polaris.exe` на Windows подложка теряет
//! последние ~1500 циклов опыта (между двумя auto-save на 5 000 циклов).
//! Причина: `ctrlc` handler не вызывается, потому что Windows
//! `CloseMainWindow` / `Stop-Process` не доставляет SIGINT в native
//! release-binary без терминала. Force-kill убивает процесс мгновенно
//! и pre-shutdown save_state никогда не выполняется.
//!
//! ## Решение
//!
//! Двусторонний протокол через два файла-флага в `polaris_home/architect_voice/`:
//!
//!   1. **`freeze_request.flag`**  — touched сентинелем (Дима). Содержимое:
//!      - пустой / `""`  → подложка делает финальный snapshot
//!        и переходит в idle (resource-minimal sleep loop)
//!      - `exit=1`        → подложка делает финальный snapshot и
//!        чисто завершается через `process::exit(0)`
//!
//!   2. **`freeze_complete.flag`** — touched подложкой ПОСЛЕ
//!      того как save_state_v3 вернул Ok. Содержит ISO-8601 timestamp.
//!      Сентинел polls это файл до 60 сек после того как создал
//!      request_flag.
//!
//! ## Жизненный цикл (no-exit вариант)
//!
//!   sentinel.py:    touch freeze_request.flag
//!   substrate:      poll (every 5 cycles) → sees request → finalize current cycle →
//!                   save_state_v3 (~10 sec) → touch freeze_complete.flag → idle_wait_for_thaw()
//!   sentinel.py:    sees freeze_complete.flag → reports OK → user analyzes / patches
//!   sentinel.py:    rm freeze_request.flag (when ready to resume)
//!   substrate:      idle_wait_for_thaw notices flag gone → returns to main loop
//!
//! ## Жизненный цикл (exit вариант — "freeze-and-exit")
//!
//!   sentinel.py:    write "exit=1" → freeze_request.flag
//!   substrate:      poll → sees exit → save_state_v3 → touch complete →
//!                   process::exit(0)
//!   sentinel.py:    polaris.exe больше нет; rm both flags для cleanup
//!
//! ## Гарантия
//!
//! Между моментом когда подложка увидела request_flag и моментом когда она
//! начала save_state_v3 — НЕ выполняется ни одного дополнительного цикла.
//! Финальный snapshot всегда содержит точно то состояние, которое было
//! в конце последнего завершённого цикла. Потеря циклов нулевая.
//!
//! ## Стоимость polling
//!
//! `Path::exists()` для одного файла = один `GetFileAttributesW` syscall,
//! ~1–5 µs на NTFS. Polling каждые 5 циклов при 15 цикл/сек = ~3 раз/сек =
//! ~15 µs/сек = 0.0015% CPU. Незаметно.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Default architect_voice directory under the organism's home.
pub const DEFAULT_FLAG_DIR: &str = crate::polaris_path!("architect_voice");

/// Default filename для request-флага.
pub const DEFAULT_REQUEST_FLAG: &str = "freeze_request.flag";

/// Default filename для complete-флага.
pub const DEFAULT_COMPLETE_FLAG: &str = "freeze_complete.flag";

/// Подложка проверяет request-флаг каждые `POLL_EVERY_CYCLES` циклов.
/// Выбрано 5: при 15 цикл/сек = ~3 проверки/сек — реакция в пределах
/// ~330 мс, что меньше любого человеческого восприятия.
pub const POLL_EVERY_CYCLES: usize = 5;

/// Idle wait poll interval: каждые 30 сек проверяем удалён ли request_flag.
/// Долгий interval намеренно — idle wait это эквивалент сна, никакой
/// торопливости не нужно, лучше беречь CPU.
pub const IDLE_POLL_INTERVAL: Duration = Duration::from_secs(30);

/// Что подложка должна сделать по результату `poll`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreezeAction {
    /// Финальный snapshot + переход в idle loop (НЕ exit).
    /// Подложка остаётся в памяти, но не выполняет циклы.
    /// Resource usage drops к minimum (один sleep + один stat per 30 sec).
    FinalizeSnapshot,
    /// Финальный snapshot + clean `process::exit(0)`.
    /// Memory освобождается обратно OS, file handles закрыты,
    /// GPU контекст уничтожен правильно.
    FinalizeAndExit,
    /// Флаг не обнаружен — продолжать обычные циклы.
    NoAction,
}

/// State-машина протокола заморозки. Один экземпляр на процесс,
/// обычно держится в OrganismState или в swarm thread closure.
#[derive(Debug, Clone)]
pub struct FreezeProtocol {
    /// Путь к request-флагу. Сентинел его touch'ает.
    pub request_flag_path: PathBuf,
    /// Путь к complete-флагу. Подложка его touch'ает ПОСЛЕ save.
    pub complete_flag_path: PathBuf,
    /// Cycle counter (тот же что у организма). Используется для
    /// rate-limit'а: poll фактически делает stat-call только когда
    /// `cycle.saturating_sub(last_check_cycle) >= POLL_EVERY_CYCLES`.
    pub last_check_cycle: usize,
}

impl Default for FreezeProtocol {
    fn default() -> Self {
        Self::new()
    }
}

impl FreezeProtocol {
    /// Конструктор с default путями (`polaris_home/architect_voice/...`).
    pub fn new() -> Self {
        let dir = Path::new(DEFAULT_FLAG_DIR);
        Self {
            request_flag_path: dir.join(DEFAULT_REQUEST_FLAG),
            complete_flag_path: dir.join(DEFAULT_COMPLETE_FLAG),
            last_check_cycle: 0,
        }
    }

    /// Конструктор с произвольными путями. Используется в тестах
    /// и для нестандартных deployments (например, юнит-тесты в `tempfile::tempdir`).
    pub fn with_paths(request: PathBuf, complete: PathBuf) -> Self {
        Self {
            request_flag_path: request,
            complete_flag_path: complete,
            last_check_cycle: 0,
        }
    }

    /// Проверить наличие request_flag. Не каждый цикл —
    /// rate-limit'аеся до `POLL_EVERY_CYCLES`.
    ///
    /// Возвращает:
    ///   - `Some(FinalizeAndExit)`  — если flag exists и содержит `exit=1`
    ///   - `Some(FinalizeSnapshot)` — если flag exists и НЕ содержит `exit=1`
    ///   - `None`                   — flag не найден ИЛИ ещё не время проверять
    pub fn poll(&mut self, cycle: usize) -> Option<FreezeAction> {
        // Rate-limit
        if cycle.saturating_sub(self.last_check_cycle) < POLL_EVERY_CYCLES {
            return None;
        }
        self.last_check_cycle = cycle;

        // Существование флага
        if !self.request_flag_path.exists() {
            return None;
        }

        // Читаем содержимое (cheap — обычно < 100 байт). Tolerate read
        // errors: если файл создан но пуст или транзитно недоступен, всё
        // равно считаем за request на FinalizeSnapshot (безопаснее).
        let content = std::fs::read_to_string(&self.request_flag_path).unwrap_or_default();

        let action = if content_requests_exit(&content) {
            FreezeAction::FinalizeAndExit
        } else {
            FreezeAction::FinalizeSnapshot
        };

        eprintln!(
            "[FREEZE] cycle={} request_flag detected — action={:?}",
            cycle, action
        );
        Some(action)
    }

    /// Выполнить финальный snapshot. Это **synchronous** операция —
    /// caller должен дождаться её завершения прежде чем продолжать
    /// или exit'ить.
    ///
    /// Шаги:
    ///   1. (caller обеспечивает: текущий цикл уже завершён)
    ///   2. Записать v3 .ptr (или, если v3 не collected, v1 JSON)
    ///   3. Touch freeze_complete.flag с timestamp ISO-8601
    ///   4. Если `exit_after` — clean `process::exit(0)`
    ///
    /// Возвращает `Ok(())` если snapshot и complete-flag успешно записаны.
    /// `Err(...)` если save_state провалился — caller тогда решает
    /// (логично продолжить, чтобы не убить подложку из-за заморозки).
    #[cfg(feature = "persistence_v3")]
    pub fn finalize(
        &self,
        organism: &crate::lifecycle::Organism,
        state_v3_path: &str,
        exit_after: bool,
    ) -> Result<(), String> {
        eprintln!(
            "[FREEZE] finalize start - cycle={}, eurekas={}, target='{}', exit_after={}",
            organism.cycle, organism.total_eurekas, state_v3_path, exit_after
        );

        let t0 = Instant::now();
        let stats = crate::persistence_v3::save_state_v3(state_v3_path, organism, 0, 0, 0)?;
        eprintln!(
            "[FREEZE] save_state_v3 ok ({} bytes, {:.2} s)",
            stats.bytes_written, stats.elapsed_seconds
        );

        // Touch complete flag с timestamp. Используем простой format
        // (нет dependency на chrono в этом модуле — оно уже есть в Cargo,
        // но писать обычный ISO через std достаточно).
        self.touch_complete_flag()?;

        eprintln!(
            "[FREEZE] complete_flag touched (total elapsed {:.2} s)",
            t0.elapsed().as_secs_f32()
        );

        if exit_after {
            eprintln!("[FREEZE] exit=1 - process::exit(0)");
            // Дать stderr flush'нуться прежде чем exit.
            let _ = std::io::Write::flush(&mut std::io::stderr());
            std::process::exit(0);
        }

        Ok(())
    }

    /// Fallback finalize для билдов без feature `persistence_v3`.
    /// Использует v1 JSON. Та же семантика — sync save → touch → maybe exit.
    #[cfg(not(feature = "persistence_v3"))]
    pub fn finalize(
        &self,
        organism: &crate::lifecycle::Organism,
        state_v1_path: &str,
        exit_after: bool,
    ) -> Result<(), String> {
        eprintln!(
            "[FREEZE] finalize start (v1 fallback) - cycle={}, target='{}', exit_after={}",
            organism.cycle, state_v1_path, exit_after
        );
        let t0 = Instant::now();
        crate::persistence::save_state(state_v1_path, organism, 0, 0, 0)?;
        eprintln!(
            "[FREEZE] save_state (v1 JSON) ok ({:.2} s)",
            t0.elapsed().as_secs_f32()
        );
        self.touch_complete_flag()?;
        eprintln!(
            "[FREEZE] complete_flag touched (total elapsed {:.2} s)",
            t0.elapsed().as_secs_f32()
        );
        if exit_after {
            let _ = std::io::Write::flush(&mut std::io::stderr());
            std::process::exit(0);
        }
        Ok(())
    }

    /// Idle loop — выполняется ПОСЛЕ FinalizeSnapshot (не FinalizeAndExit).
    /// Подложка спит, периодически проверяет: удалён ли request_flag?
    /// Когда удалён - return; caller продолжает с того же места.
    ///
    /// Внутри loop никакая substrate-логика не выполняется - ATP не
    /// тратится, GPU idle. Это и есть «заморозка»: организм жив, но
    /// не получает опыт.
    pub fn idle_wait_for_thaw(&self) {
        eprintln!(
            "[FREEZE] entering idle wait - watching for {} removal (poll every {}s)",
            self.request_flag_path.display(),
            IDLE_POLL_INTERVAL.as_secs(),
        );
        let mut ticks = 0u64;
        loop {
            std::thread::sleep(IDLE_POLL_INTERVAL);
            ticks += 1;
            if !self.request_flag_path.exists() {
                eprintln!(
                    "[FREEZE] thaw detected - request_flag removed after {} idle ticks (~{}s)",
                    ticks,
                    ticks * IDLE_POLL_INTERVAL.as_secs(),
                );
                // Очистим complete_flag тоже - на случай если sentinel забыл.
                let _ = std::fs::remove_file(&self.complete_flag_path);
                return;
            }
            // Раз в час log сигнал жизни - Дима видит «всё ещё заморожен».
            if ticks * IDLE_POLL_INTERVAL.as_secs() % 3600 == 0 {
                eprintln!(
                    "[FREEZE] still frozen (~{}h elapsed)",
                    (ticks * IDLE_POLL_INTERVAL.as_secs()) / 3600
                );
            }
        }
    }

    /// Touch файл `freeze_complete.flag` с ISO-8601 timestamp.
    /// Если parent dir не существует, создаст её.
    fn touch_complete_flag(&self) -> Result<(), String> {
        if let Some(parent) = self.complete_flag_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {}", parent.display(), e))?;
        }
        let ts = iso8601_now();
        let payload = format!(
            "freeze_complete\ntimestamp={}\nformat=substrate_freeze_v1\n",
            ts
        );
        // Атомарная запись через tmp + rename: sentinel не увидит частичный файл.
        let tmp = self.complete_flag_path.with_extension("flag.tmp");
        std::fs::write(&tmp, payload.as_bytes())
            .map_err(|e| format!("write tmp {}: {}", tmp.display(), e))?;
        std::fs::rename(&tmp, &self.complete_flag_path).map_err(|e| {
            format!(
                "rename {} -> {}: {}",
                tmp.display(),
                self.complete_flag_path.display(),
                e
            )
        })?;
        Ok(())
    }
}

/// Чтение содержимого request-flag: содержит ли он маркер exit?
///
/// Принимаемые формы (case-insensitive, lenient к whitespace):
///   - `exit=1`
///   - `exit=true`
///   - `EXIT`
///   - `exit`
///
/// Любое другое содержимое (включая пустое) -> snapshot-only, no exit.
fn content_requests_exit(content: &str) -> bool {
    for line in content.lines() {
        let trimmed = line.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "exit"
            || trimmed == "exit=1"
            || trimmed == "exit=true"
            || trimmed == "exit_after=1"
            || trimmed == "exit_after=true"
        {
            return true;
        }
    }
    false
}

/// Простой ISO-8601 UTC timestamp без зависимости от chrono (substrate
/// уже использует SystemTime в десятках мест). Формат: `2026-05-17T14:23:01Z`.
fn iso8601_now() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;

    // Очень простой Gregorian conversion. Достаточно для freeze metadata
    // (любая ошибка в datetime не повредит протокол).
    let (year, month, day, hour, minute, second) = unix_to_ymdhms(now);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, month, day, hour, minute, second
    )
}

/// Минимальная реализация Unix epoch -> (year, month, day, hour, minute, second).
/// Точная для всех дат после 1970-01-01, проще чем тянуть chrono сюда.
fn unix_to_ymdhms(secs: i64) -> (i32, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let time_of_day = secs.rem_euclid(86_400) as u32;
    let hour = time_of_day / 3600;
    let minute = (time_of_day % 3600) / 60;
    let second = time_of_day % 60;

    // Алгоритм Howard Hinnant's date.cpp (public domain).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year as i32, m, d, hour, minute, second)
}

// ----- Tests -----

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn make_proto(tmpdir: &Path) -> FreezeProtocol {
        FreezeProtocol::with_paths(
            tmpdir.join("freeze_request.flag"),
            tmpdir.join("freeze_complete.flag"),
        )
    }

    #[test]
    fn poll_returns_none_when_no_flag() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = make_proto(tmp.path());
        // Первый poll: cycle=POLL_EVERY_CYCLES (чтобы rate-limit прошёл)
        // флага нет - должно быть None.
        let result = p.poll(POLL_EVERY_CYCLES);
        assert_eq!(result, None);
    }

    #[test]
    fn poll_returns_finalize_snapshot_for_empty_flag() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = make_proto(tmp.path());
        fs::write(&p.request_flag_path, b"").unwrap();
        let r = p.poll(POLL_EVERY_CYCLES);
        assert_eq!(r, Some(FreezeAction::FinalizeSnapshot));
    }

    #[test]
    fn poll_returns_finalize_and_exit_for_exit_1() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = make_proto(tmp.path());
        fs::write(&p.request_flag_path, b"exit=1").unwrap();
        let r = p.poll(POLL_EVERY_CYCLES);
        assert_eq!(r, Some(FreezeAction::FinalizeAndExit));
    }

    #[test]
    fn poll_returns_finalize_and_exit_for_exit_true_with_whitespace() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = make_proto(tmp.path());
        fs::write(&p.request_flag_path, b"# dima freeze + exit\nexit=true\n").unwrap();
        let r = p.poll(POLL_EVERY_CYCLES);
        assert_eq!(r, Some(FreezeAction::FinalizeAndExit));
    }

    #[test]
    fn poll_rate_limit_skips_intermediate_cycles() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = make_proto(tmp.path());
        fs::write(&p.request_flag_path, b"").unwrap();
        // Cycle 0: first call all goes through (last_check_cycle=0, sub=0 >= POLL only if POLL<=0).
        // Реально first non-skipping call происходит когда cycle >= POLL_EVERY_CYCLES.
        assert_eq!(p.poll(1), None);
        assert_eq!(p.poll(2), None);
        assert_eq!(p.poll(POLL_EVERY_CYCLES - 1), None);
        // Achievement at POLL_EVERY_CYCLES (saturating_sub(0) = POLL_EVERY_CYCLES >= POLL_EVERY_CYCLES).
        assert_eq!(
            p.poll(POLL_EVERY_CYCLES),
            Some(FreezeAction::FinalizeSnapshot)
        );
        // Сразу после - last_check_cycle обновился, должны опять skip'нуть.
        assert_eq!(p.poll(POLL_EVERY_CYCLES + 1), None);
        assert_eq!(p.poll(POLL_EVERY_CYCLES + 2), None);
    }

    #[test]
    fn touch_complete_flag_creates_file_with_timestamp() {
        let tmp = tempfile::tempdir().unwrap();
        let p = make_proto(tmp.path());
        p.touch_complete_flag().unwrap();
        assert!(p.complete_flag_path.exists());
        let content = fs::read_to_string(&p.complete_flag_path).unwrap();
        assert!(content.starts_with("freeze_complete"));
        assert!(content.contains("timestamp="));
        // ISO format: YYYY-MM-DDTHH:MM:SSZ
        assert!(content.contains("T"));
        assert!(content.contains("Z"));
    }

    #[test]
    fn touch_complete_flag_creates_missing_parent_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let p = FreezeProtocol::with_paths(
            tmp.path().join("a/b/c/req.flag"),
            tmp.path().join("a/b/c/done.flag"),
        );
        p.touch_complete_flag().unwrap();
        assert!(p.complete_flag_path.exists());
    }

    #[test]
    fn content_requests_exit_recognizes_variants() {
        assert!(content_requests_exit("exit"));
        assert!(content_requests_exit("EXIT"));
        assert!(content_requests_exit("exit=1"));
        assert!(content_requests_exit("exit=true"));
        assert!(content_requests_exit("Exit=TRUE"));
        assert!(content_requests_exit("# comment\nexit=1\n"));
        assert!(content_requests_exit("exit_after=1"));
        assert!(!content_requests_exit(""));
        assert!(!content_requests_exit("# just a comment"));
        assert!(!content_requests_exit("snapshot_only=1"));
        assert!(!content_requests_exit("exit=0"));
        assert!(!content_requests_exit("exit=false"));
    }

    #[test]
    fn iso8601_format_is_well_formed() {
        let s = iso8601_now();
        // Простая sanity-проверка длины и положения separator-ов.
        assert_eq!(s.len(), 20); // YYYY-MM-DDTHH:MM:SSZ
        assert_eq!(&s[4..5], "-");
        assert_eq!(&s[7..8], "-");
        assert_eq!(&s[10..11], "T");
        assert_eq!(&s[13..14], ":");
        assert_eq!(&s[16..17], ":");
        assert_eq!(&s[19..20], "Z");
        // Year - четырёхзначный после 2020.
        let year: i32 = s[..4].parse().unwrap();
        assert!(year >= 2020 && year < 2200);
    }

    #[test]
    fn unix_to_ymdhms_known_dates() {
        // 1970-01-01T00:00:00Z = 0
        assert_eq!(unix_to_ymdhms(0), (1970, 1, 1, 0, 0, 0));
        // 2000-01-01T00:00:00Z = 946684800
        assert_eq!(unix_to_ymdhms(946_684_800), (2000, 1, 1, 0, 0, 0));
        // 2024-02-29T12:34:56Z = 1709210096 (leap day check)
        assert_eq!(unix_to_ymdhms(1_709_210_096), (2024, 2, 29, 12, 34, 56));
    }
}
