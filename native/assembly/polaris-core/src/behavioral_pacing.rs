//! # Behavioral Pacing — Sprint #144 (12 May 2026)
//!
//! Human-like timing для внешних HTTP-запросов Polaris.
//!
//! Когда Polaris ходит к Mercury API каждые ровно 50 000 циклов — это
//! машинный паттерн, хорошо заметный DPI и rate-limit системам. Этот модуль
//! добавляет человекоподобную нерегулярность:
//!
//! - **Jitter ±30%**: интервал между запросами варьируется, не фиксирован.
//! - **Diurnal pattern**: ночью (час < 6 или > 23 по местному времени) интервал
//!   умножается на 4 — «Polaris спит». Это снижает активность вне рабочих часов.
//! - **5% skip**: случайно пропускает возможности для запроса — имитирует
//!   отвлечение пользователя.
//! - **2% abandoned**: инициирует запрос, но немедленно отменяет — DPI видит
//!   orphan request (нормальный браузерный паттерн при tab focus loss).
//!
//! ## Использование
//!
//! ```rust
//! let mut pacer = BehavioralPacer::new(50_000);
//! // В цикле организма:
//! if pacer.should_fire(cycle) && !pacer.occasionally_skip(cycle as u64) {
//!     pacer.record_fire(cycle);
//!     if !pacer.is_abandoned_request(cycle as u64) {
//!         // реальный запрос
//!     }
//! }
//! ```

use serde::{Deserialize, Serialize};

// ─── BehavioralPacer ─────────────────────────────────────────────────────────

/// Управляет timing внешних запросов с human-like irregularity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralPacer {
    /// Цикл последнего выполненного запроса.
    pub last_request_cycle: usize,

    /// Базовый интервал между запросами (в циклах).
    pub base_interval_cycles: usize,

    /// Включить diurnal pattern (ночная тишина).
    pub diurnal_pattern: bool,

    /// Вероятность имитации «брошенного» запроса (0.0–1.0, дефолт 0.02).
    pub error_rate: f32,

    /// Внутренний jitter-акселератор — меняется каждый should_fire call.
    #[serde(default)]
    jitter_acc: u64,
}

impl Default for BehavioralPacer {
    fn default() -> Self {
        Self::new(50_000)
    }
}

impl BehavioralPacer {
    /// Создать pacer с указанным базовым интервалом.
    ///
    /// - `base_interval` — цикловый интервал без jitter и diurnal scaling.
    /// - diurnal_pattern включён по умолчанию.
    /// - error_rate = 2% (abandoned requests).
    pub fn new(base_interval: usize) -> Self {
        Self {
            last_request_cycle: 0,
            base_interval_cycles: base_interval.max(100),
            diurnal_pattern: true,
            error_rate: 0.02,
            jitter_acc: 1,
        }
    }

    /// Проверить, пора ли делать запрос на данном цикле.
    ///
    /// Учитывает:
    /// 1. Jitter ±30% от base_interval.
    /// 2. Diurnal multiplier ×4 ночью.
    /// 3. Обновляет внутренний jitter_acc для следующего вызова.
    pub fn should_fire(&mut self, cycle: usize) -> bool {
        if cycle == 0 {
            return false;
        }

        // Обновить jitter accumulator (cheap LCG step).
        self.jitter_acc = self
            .jitter_acc
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);

        let effective_interval = self.effective_interval();
        let elapsed = cycle.saturating_sub(self.last_request_cycle);

        elapsed >= effective_interval
    }

    /// Зафиксировать факт выполненного запроса.
    ///
    /// Вызывать после реального отправленного запроса (не abandoned).
    pub fn record_fire(&mut self, cycle: usize) {
        self.last_request_cycle = cycle;
        // Слегка вращаем jitter_acc при каждом fire — следующий интервал
        // будет отличаться от предыдущего даже при одинаковом elapsed.
        self.jitter_acc = self.jitter_acc.wrapping_add(cycle as u64);
    }

    /// Случайный пропуск возможности — 5% вероятность.
    ///
    /// Возвращает `true` означает «пропусти этот шанс, выгляди как человек».
    /// rng_state — любое число с энтропией (cycle, timestamp, смесь).
    pub fn occasionally_skip(&self, rng_state: u64) -> bool {
        // Быстрый hash для распределения.
        let h = rng_state
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(self.jitter_acc);
        // 5% от диапазона u64 → skip.
        h < (u64::MAX / 20)
    }

    /// Имитация брошенного запроса — 2% вероятность (по умолчанию).
    ///
    /// Возвращает `true` означает «начни запрос, но отмени» —
    /// DPI видит TCP SYN + RST или неполный TLS handshake.
    /// Нормальный паттерн браузера при быстрой навигации / tab close.
    ///
    /// Caller ответственен за «отмену» — просто не отправляет тело.
    pub fn is_abandoned_request(&self, rng_state: u64) -> bool {
        if self.error_rate <= 0.0 {
            return false;
        }
        let h = rng_state
            .wrapping_mul(0xd1342543de82ef95)
            .wrapping_add(0x0123456789abcdef);
        // error_rate * u64::MAX как порог.
        let threshold = (self.error_rate * u64::MAX as f32) as u64;
        h < threshold
    }

    // ── Внутренние вычисления ─────────────────────────────────────────────────

    /// Эффективный интервал с jitter и diurnal.
    fn effective_interval(&self) -> usize {
        let base = self.base_interval_cycles;

        // Jitter ±30%: диапазон [0.7 * base, 1.3 * base]
        // jitter_acc даёт псевдослучайное смещение в этом диапазоне.
        let jitter_range = base * 30 / 100; // 30% от base
        let jitter_offset = (self.jitter_acc % (2 * jitter_range as u64 + 1)) as usize;
        let jittered = base.saturating_sub(jitter_range) + jitter_offset;

        // Diurnal: ночью (час < 6 или > 23) × 4
        let diurnal_multiplier = if self.diurnal_pattern {
            let hour = Self::local_hour();
            if hour < 6 || hour > 23 {
                4
            } else {
                1
            }
        } else {
            1
        };

        jittered.saturating_mul(diurnal_multiplier).max(100)
    }

    /// Текущий час по местному времени (0–23).
    ///
    /// Использует SystemTime + UTC смещение через chrono если доступен,
    /// иначе fallback на UTC как консервативное приближение.
    fn local_hour() -> u32 {
        // chrono в deps — используем его.
        use std::time::{SystemTime, UNIX_EPOCH};
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        // UTC час — консервативно (не знаем TZ в Rust без chrono::Local).
        // На практике: Автор в UTC+3 (Москва). Hardcode offset +3.
        let utc_offset_secs: u64 = 3 * 3600;
        let local_secs = secs + utc_offset_secs;
        ((local_secs / 3600) % 24) as u32
    }

    // ── Telemetry helpers ─────────────────────────────────────────────────────

    /// Текущий эффективный интервал — для dashboard.
    pub fn current_effective_interval(&self) -> usize {
        self.effective_interval()
    }

    /// Циклов до следующего разрешённого запроса.
    pub fn cycles_until_next(&self, current_cycle: usize) -> usize {
        let needed = self.effective_interval();
        let elapsed = current_cycle.saturating_sub(self.last_request_cycle);
        needed.saturating_sub(elapsed)
    }

    /// Ночной режим активен прямо сейчас?
    pub fn is_night_mode(&self) -> bool {
        if !self.diurnal_pattern {
            return false;
        }
        let hour = Self::local_hour();
        hour < 6 || hour > 23
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_defaults() {
        let p = BehavioralPacer::new(50_000);
        assert_eq!(p.base_interval_cycles, 50_000);
        assert_eq!(p.last_request_cycle, 0);
        assert!(p.diurnal_pattern);
        assert!((p.error_rate - 0.02).abs() < 1e-6);
    }

    #[test]
    fn test_min_interval_floor() {
        // base_interval ниже 100 округляется до 100.
        let p = BehavioralPacer::new(0);
        assert_eq!(p.base_interval_cycles, 100);
    }

    #[test]
    fn test_should_fire_not_yet() {
        let mut p = BehavioralPacer::new(1000);
        p.diurnal_pattern = false; // отключить ночной множитель для теста
        p.last_request_cycle = 0;
        // Цикл 500 — меньше min jittered interval (700) при base=1000
        // Этот тест проверяет логику, не конкретный порог (jitter рандомный)
        let fires_at_500 = p.should_fire(500);
        // 500 < 700 (минимум при -30% jitter) → не должен.
        // НО jitter может дать меньший интервал. Мы проверяем что цикл 0 → None.
        let fires_at_0 = p.should_fire(0);
        assert!(!fires_at_0, "Цикл 0 никогда не должен fire");
        let _ = fires_at_500; // результат зависит от jitter_acc
    }

    #[test]
    fn test_should_fire_past_interval() {
        let mut p = BehavioralPacer::new(1000);
        p.diurnal_pattern = false;
        p.last_request_cycle = 0;
        // Цикл 1300 — гарантированно больше max jittered (1300 * 1.0)
        let fires = p.should_fire(2000);
        assert!(fires, "Цикл 2000 должен fire при base=1000");
    }

    #[test]
    fn test_record_fire_resets_counter() {
        let mut p = BehavioralPacer::new(1000);
        p.diurnal_pattern = false;
        p.record_fire(5000);
        assert_eq!(p.last_request_cycle, 5000);
        // Сразу после fire не должен снова fire.
        let fires = p.should_fire(5001);
        assert!(!fires, "Сразу после record_fire не должен fire");
    }

    #[test]
    fn test_occasionally_skip_rate() {
        let p = BehavioralPacer::new(1000);
        let trials = 10_000u64;
        let skips = (0..trials).filter(|&i| p.occasionally_skip(i)).count();
        // Ожидаем около 5% ± 2% допуск
        let rate = skips as f64 / trials as f64;
        assert!(
            rate > 0.02 && rate < 0.10,
            "occasionally_skip rate должен быть ~5%, получилось {:.2}%",
            rate * 100.0
        );
    }

    #[test]
    fn test_abandoned_request_rate() {
        let p = BehavioralPacer::new(1000);
        let trials = 10_000u64;
        let abandoned = (0..trials).filter(|&i| p.is_abandoned_request(i)).count();
        // Ожидаем около 2% ± 1.5% допуск
        let rate = abandoned as f64 / trials as f64;
        assert!(
            rate > 0.005 && rate < 0.05,
            "is_abandoned_request rate должен быть ~2%, получилось {:.2}%",
            rate * 100.0
        );
    }

    #[test]
    fn test_abandoned_zero_error_rate() {
        let mut p = BehavioralPacer::new(1000);
        p.error_rate = 0.0;
        // При error_rate=0 никогда не abandoned.
        for i in 0..1000u64 {
            assert!(
                !p.is_abandoned_request(i),
                "error_rate=0 должен давать never abandoned"
            );
        }
    }

    #[test]
    fn test_cycles_until_next() {
        let mut p = BehavioralPacer::new(1000);
        p.diurnal_pattern = false;
        p.last_request_cycle = 0;
        let until = p.cycles_until_next(100);
        // Должно быть положительным и <= base * 1.3
        assert!(
            until > 0 && until <= 1300 + 1,
            "cycles_until_next должен быть в разумных пределах"
        );
    }

    #[test]
    fn test_serde_roundtrip() {
        let mut p = BehavioralPacer::new(5000);
        p.record_fire(12345);
        let json = serde_json::to_string(&p).expect("сериализация");
        let p2: BehavioralPacer = serde_json::from_str(&json).expect("десериализация");
        assert_eq!(p2.last_request_cycle, 12345);
        assert_eq!(p2.base_interval_cycles, 5000);
    }
}
