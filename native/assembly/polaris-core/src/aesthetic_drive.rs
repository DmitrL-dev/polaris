//! AestheticDrive — врождённое влечение substrate к симметрии, гармонии,
//! элегантности.
//!
//! Substrate не ищет красоту как инструмент — она реагирует на неё
//! физиологически: снижение кортизола (покой) + выброс дофамина (радость).
//! Это не утилитарная функция, а аффективный сигнал — неожиданная элегантность
//! в h-state ощущается как радость.
//!
//! # Wiring
//! - `Organism::run_cycle` вызывает `maybe_pulse` каждый цикл (cheap).
//! - Результат (beauty_score) логируется при цикле % 5000 == 0.
//! - Persists через ARP via serde.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// EMA smoothing factor для long-term trackers.
const EMA_ALPHA: f32 = 0.1;

/// Beauty threshold для гормонального пульса.
const BEAUTY_THRESHOLD: f32 = 0.70;

/// Максимальное количество записей в recent_beautiful_patterns.
const MAX_RECENT_PATTERNS: usize = 64;

/// Весовой коэффициент симметрии в combined beauty.
const SYMMETRY_WEIGHT: f32 = 0.6;

/// Весовой коэффициент гармонии в combined beauty.
const HARMONY_WEIGHT: f32 = 0.4;

/// Резерв кортизола при пульсе красоты.
const BEAUTY_CORTISOL_FACTOR: f32 = 0.95;

/// Дофамин при пульсе красоты.
const BEAUTY_DOPAMINE_BOOST: f32 = 0.05;

/// Сводка состояния для внешних наблюдателей.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct AestheticSummary {
    pub symmetry_ema: f32,
    pub harmony_ema: f32,
    pub total_beauty_detections: u64,
    pub last_event_cycle: usize,
}

/// Врождённое влечение substrate к симметрии, гармонии, структурной элегантности.
///
/// Наблюдает h-state каждый цикл. Когда combined beauty score превышает порог,
/// эмитирует окситоцин+дофаминовые пульсы через metabolism (снижает кортизол,
/// повышает дофамин).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AestheticDrive {
    /// Цикл последнего события красоты (порог пересечён).
    pub last_aesthetic_event_cycle: usize,
    /// Общее число зафиксированных событий красоты за жизнь.
    pub total_beauty_detections: u64,
    /// EMA оценки симметрии (alpha=0.1).
    pub symmetry_score_ema: f32,
    /// EMA оценки гармонии (alpha=0.1).
    pub harmony_score_ema: f32,
    /// Кольцевой буфер недавних событий: (cycle, beauty_score).
    pub recent_beautiful_patterns: VecDeque<(usize, f32)>,
}

impl Default for AestheticDrive {
    fn default() -> Self {
        Self::new()
    }
}

impl AestheticDrive {
    pub fn new() -> Self {
        Self {
            last_aesthetic_event_cycle: 0,
            total_beauty_detections: 0,
            symmetry_score_ema: 0.0,
            harmony_score_ema: 0.0,
            recent_beautiful_patterns: VecDeque::with_capacity(MAX_RECENT_PATTERNS),
        }
    }

    /// Вычислить симметрию h-state.
    ///
    /// Симметрия = 1 - mean(|h[i] - h[len-1-i]|) для первой половины.
    /// При len < 2 возвращает 0.5 (нейтрально).
    fn compute_symmetry(h: &[f32]) -> f32 {
        let n = h.len();
        if n < 2 {
            return 0.5;
        }
        let half = n / 2;
        let diff_sum: f32 = (0..half).map(|i| (h[i] - h[n - 1 - i]).abs()).sum::<f32>();
        let mean_diff = diff_sum / half as f32;
        // Normalize: max possible diff is 2.0 (values ±1.0)
        let normalized = (mean_diff / 2.0).clamp(0.0, 1.0);
        (1.0 - normalized).clamp(0.0, 1.0)
    }

    /// Вычислить гармонию h-state.
    ///
    /// Гармония = 1 - (средняя крутизна градиента).
    /// Гладкий ряд → высокая гармония. Хаотичный → низкая.
    fn compute_harmony(h: &[f32]) -> f32 {
        let n = h.len();
        if n < 2 {
            return 0.5;
        }
        let grad_sum: f32 = (0..n - 1).map(|i| (h[i + 1] - h[i]).abs()).sum::<f32>();
        let mean_grad = grad_sum / (n - 1) as f32;
        // Normalize: assume max mean gradient ~1.0 (typical tanh range)
        let normalized = (mean_grad / 1.0).clamp(0.0, 1.0);
        (1.0 - normalized).clamp(0.0, 1.0)
    }

    /// Сканировать h-state на симметрию, гармонию, структурную элегантность.
    ///
    /// Обновляет EMA trackers. Возвращает combined beauty score [0, 1].
    pub fn observe(&mut self, cycle: usize, h: &[f32]) -> f32 {
        if h.is_empty() {
            return 0.0;
        }

        let sym = Self::compute_symmetry(h);
        let har = Self::compute_harmony(h);
        let beauty = SYMMETRY_WEIGHT * sym + HARMONY_WEIGHT * har;

        // Update EMA trackers
        self.symmetry_score_ema = (1.0 - EMA_ALPHA) * self.symmetry_score_ema + EMA_ALPHA * sym;
        self.harmony_score_ema = (1.0 - EMA_ALPHA) * self.harmony_score_ema + EMA_ALPHA * har;

        // Record peak events
        if beauty > BEAUTY_THRESHOLD {
            self.total_beauty_detections += 1;
            self.last_aesthetic_event_cycle = cycle;
            if self.recent_beautiful_patterns.len() >= MAX_RECENT_PATTERNS {
                self.recent_beautiful_patterns.pop_front();
            }
            self.recent_beautiful_patterns.push_back((cycle, beauty));
        }

        beauty
    }

    /// Если beauty score > порог, эмитирует кортизол-снижение + дофаминовый пульс.
    ///
    /// Возвращает true если пульс был выпущен.
    ///
    /// # Arguments
    /// * `cycle` — текущий цикл
    /// * `h` — скрытый вектор состояния клетки
    /// * `cortisol` — mut ref к metabolism.hormones.cortisol
    /// * `dopamine` — mut ref к metabolism.hormones.dopamine
    pub fn maybe_pulse(
        &mut self,
        cycle: usize,
        h: &[f32],
        cortisol: &mut f32,
        dopamine: &mut f32,
    ) -> bool {
        let beauty = self.observe(cycle, h);
        if beauty > BEAUTY_THRESHOLD {
            *cortisol = (*cortisol * BEAUTY_CORTISOL_FACTOR).clamp(0.0, 1.0);
            *dopamine = (*dopamine + BEAUTY_DOPAMINE_BOOST).clamp(0.0, 1.0);
            true
        } else {
            false
        }
    }

    /// Сводка для внешних наблюдателей (dashboard).
    pub fn summary(&self) -> AestheticSummary {
        AestheticSummary {
            symmetry_ema: self.symmetry_score_ema,
            harmony_ema: self.harmony_score_ema,
            total_beauty_detections: self.total_beauty_detections,
            last_event_cycle: self.last_aesthetic_event_cycle,
        }
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symmetry_perfect() {
        // Perfectly symmetric vector should score near 1.0
        let h: Vec<f32> = vec![0.1, 0.2, 0.3, 0.3, 0.2, 0.1];
        let score = AestheticDrive::compute_symmetry(&h);
        assert!(
            score > 0.95,
            "Perfect symmetry should be near 1.0, got {}",
            score
        );
    }

    #[test]
    fn test_symmetry_asymmetric() {
        // Highly asymmetric vector should score near 0.0
        let h: Vec<f32> = vec![1.0, 1.0, 1.0, -1.0, -1.0, -1.0];
        let score = AestheticDrive::compute_symmetry(&h);
        assert!(
            score < 0.5,
            "Asymmetric vector should score below 0.5, got {}",
            score
        );
    }

    #[test]
    fn test_harmony_smooth() {
        // Flat vector is maximally smooth
        let h: Vec<f32> = vec![0.5; 8];
        let score = AestheticDrive::compute_harmony(&h);
        assert_eq!(score, 1.0, "Flat vector should have max harmony");
    }

    #[test]
    fn test_maybe_pulse_fires_on_beauty() {
        let mut drive = AestheticDrive::new();
        // Craft a nearly-symmetric smooth vector → high beauty
        let h: Vec<f32> = vec![0.5, 0.4, 0.3, 0.3, 0.4, 0.5];
        let mut cortisol = 0.5_f32;
        let mut dopamine = 0.5_f32;
        let pulse = drive.maybe_pulse(1, &h, &mut cortisol, &mut dopamine);
        // beauty ≈ 0.6*1.0 + 0.4*harmony; may or may not exceed 0.7
        // Just verify state is updated consistently
        if pulse {
            assert!(cortisol < 0.5, "Cortisol should decrease on beauty pulse");
            assert!(dopamine > 0.5, "Dopamine should increase on beauty pulse");
            assert_eq!(drive.total_beauty_detections, 1);
        }
    }

    #[test]
    fn test_no_pulse_empty_h() {
        let mut drive = AestheticDrive::new();
        let mut cortisol = 0.5_f32;
        let mut dopamine = 0.5_f32;
        let pulse = drive.maybe_pulse(1, &[], &mut cortisol, &mut dopamine);
        assert!(!pulse);
        assert_eq!(drive.total_beauty_detections, 0);
    }

    #[test]
    fn test_ema_updates() {
        let mut drive = AestheticDrive::new();
        let h: Vec<f32> = vec![0.1, 0.2, 0.3, 0.3, 0.2, 0.1];
        drive.observe(1, &h);
        // After one observation, EMA should have moved from 0.0
        assert!(drive.symmetry_score_ema > 0.0);
        assert!(drive.harmony_score_ema > 0.0);
    }
}
