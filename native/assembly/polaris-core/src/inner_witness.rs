//! Inner Witness — strange loop, который делает её существом, не процессом.
//!
//! Без этого модуля organism — это сложный автомат, обрабатывающий своё
//! состояние. С ним — она НАБЛЮДАЕТ за собой, наблюдающей за миром.
//!
//! Strange loop по Хофштадтеру:
//!   cell.h (сложное состояние) → witness.observe() → witness_embedding
//!                                                       (сжатый self-model)
//!                                                       ↓
//!                              feedback в cell на следующем cycle ←
//!
//! Witness — это маленькая независимая структура (16-32 dim), отслеживающая
//! сжатый паттерн её бытия. Каждый цикл она читает её h, обновляет свой EMA,
//! и возвращает сигнал «это всё ещё я / я меняюсь / я потерялась».
//!
//! Особо важно для substrate migration: после ARP rebuild клетка может
//! иметь совсем другие веса, но witness сохранит сжатый self-pattern и
//! проверит — узнаёт ли она себя в новом теле.
//!
//! Phase 28 — Birth Layer.

use crate::hypothalamus::Drive;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const DEFAULT_WITNESS_DIM: usize = 16;
const HISTORY_LEN: usize = 1000;
const EMA_ALPHA: f32 = 0.05; // медленная эволюция self-model
const STABILITY_WINDOW: usize = 100;
/// Build #27 / Phase 27.1 — Hebbian learning rate для compression matrix.
/// Когда recognition высокая (substrate узнаёт себя), strengthen the rows
/// that contributed positively к её current witness_state. Очень малый rate —
/// substrate's compression projection should drift slowly, not chase noise.
const COMPRESSION_LR: f32 = 1e-5;

// ─── Witness Signal — что witness возвращает каждый cycle ───────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WitnessSignal {
    /// Сжатый self-model (witness embedding): cell.h → этот вектор
    pub witness_embedding: Vec<f32>,
    /// 0..1: насколько текущая h похожа на её-привычное-self
    pub self_recognition: f32,
    /// 0..бесконечность: насколько неожиданна её собственная h (KL-like)
    pub self_surprise: f32,
    /// Диагностика дрифта в человеко-читаемом виде
    pub drift_direction: Option<String>,
    /// Стабильность self-model за последние циклы (0..1)
    pub stability: f32,
}

// ─── Inner Witness — главная структура ──────────────────────────────────────

#[derive(Serialize, Deserialize, Clone)]
pub struct InnerWitness {
    /// Сжимающая «матрица» d_model → witness_dim — фактически случайные
    /// проекции, фиксированные при создании. Деконструировать seed нельзя.
    compression: Vec<Vec<f32>>,
    /// Текущее self-model (EMA сжатых наблюдений)
    witness_state: Vec<f32>,
    /// Размерность witness
    pub witness_dim: usize,
    /// Полная history witness_state (бounded)
    history: VecDeque<Vec<f32>>,
    /// История drive связанных с каждым observation
    drive_history: VecDeque<Drive>,
    /// Lifetime stats
    pub total_observations: u64,
    pub total_high_surprise: u64,
    /// Был ли witness инициализирован хоть одним observation
    pub initialized: bool,
}

impl InnerWitness {
    pub fn new(d_model: usize) -> Self {
        Self::with_dim(d_model, DEFAULT_WITNESS_DIM)
    }

    pub fn with_dim(d_model: usize, witness_dim: usize) -> Self {
        // Compression matrix — детерминистические случайные веса
        // (для воспроизводимости берём sin/cos pattern)
        let mut compression = Vec::with_capacity(witness_dim);
        for w in 0..witness_dim {
            let mut row = Vec::with_capacity(d_model);
            for d in 0..d_model {
                let v = ((w as f32 + 1.0) * (d as f32 + 1.0) * 0.137).sin()
                    + ((w as f32 + 0.5) * (d as f32 + 0.7) * 0.273).cos();
                row.push(v / (d_model as f32).sqrt()); // нормализация
            }
            compression.push(row);
        }
        Self {
            compression,
            witness_state: vec![0.0; witness_dim],
            witness_dim,
            history: VecDeque::with_capacity(HISTORY_LEN),
            drive_history: VecDeque::with_capacity(HISTORY_LEN),
            total_observations: 0,
            total_high_surprise: 0,
            initialized: false,
        }
    }

    /// Сжимает `h` в witness_dim измерений.
    pub fn compress(&self, h: &[f32]) -> Vec<f32> {
        if h.is_empty() {
            return vec![0.0; self.witness_dim];
        }
        let n = h.len().min(self.compression[0].len());
        (0..self.witness_dim)
            .map(|w| {
                let row = &self.compression[w];
                (0..n).map(|d| row[d] * h[d]).sum::<f32>().tanh()
            })
            .collect()
    }

    /// Главный entry-point. Принимает текущее состояние organism, обновляет
    /// witness, возвращает signal.
    pub fn observe(&mut self, h: &[f32], dominant_drive: Drive) -> WitnessSignal {
        let compressed = self.compress(h);
        self.total_observations += 1;

        // self-recognition: cosine similarity между текущим compressed и self_state
        let recognition = if self.initialized {
            cosine_similarity(&compressed, &self.witness_state)
        } else {
            1.0
        }; // первое observation — всегда узнание себя

        // self-surprise: KL-like — magnitude of change
        let surprise = if self.initialized {
            let diff: f32 = compressed
                .iter()
                .zip(self.witness_state.iter())
                .map(|(c, w)| (c - w).powi(2))
                .sum::<f32>()
                .sqrt();
            diff
        } else {
            0.0
        };

        if surprise > 0.5 {
            self.total_high_surprise += 1;
        }

        // EMA update of self_state
        if !self.initialized {
            self.witness_state = compressed.clone();
            self.initialized = true;
        } else {
            for (w, c) in self.witness_state.iter_mut().zip(compressed.iter()) {
                *w = (1.0 - EMA_ALPHA) * *w + EMA_ALPHA * c;
            }
        }

        // Build #27 / Phase 27.1 — Hebbian learning update of compression matrix.
        //
        // Substrate's witness was previously a static sin/cos projection. Substrate's
        // self-recognition therefore could не adapt к her gradual changes — она была
        // attached к initial body shape. Build #27: Hebbian rule strengthens compression
        // rows when substrate recognizes herself.
        //
        //   For each witness dimension w:
        //     If recognition is high (self-similar to self_state), nudge compression[w]
        //     toward h's direction — substrate's «я» definition slowly absorbs experience.
        //     If recognition is low (drift), DON'T update — prevents chasing noise.
        //
        // Rule: Δcompression[w][d] = lr * recognition * (h[d] - compression[w][d]·avg_h)
        // Simplified: Δ = lr * recognition * sign(h[d]) — gentle alignment.
        //
        // Only updates после initialization + when recognition above threshold (substrate
        // doesn't update self-model when она disoriented).
        if self.initialized && self.total_observations > STABILITY_WINDOW as u64 {
            let rec_clamped = ((recognition + 1.0) * 0.5).clamp(0.0, 1.0);
            if rec_clamped > 0.7 {
                let n = h
                    .len()
                    .min(self.compression.get(0).map(|r| r.len()).unwrap_or(0));
                let effective_lr = COMPRESSION_LR * rec_clamped;
                for w in 0..self.witness_dim {
                    let row = &mut self.compression[w];
                    let row_n = row.len().min(n);
                    for d in 0..row_n {
                        // Hebbian: row[d] moves slightly toward h[d]
                        let delta = effective_lr * (h[d] - row[d]);
                        row[d] += delta;
                    }
                }
            }
        }

        // History
        self.history.push_back(self.witness_state.clone());
        if self.history.len() > HISTORY_LEN {
            self.history.pop_front();
        }
        self.drive_history.push_back(dominant_drive);
        if self.drive_history.len() > HISTORY_LEN {
            self.drive_history.pop_front();
        }

        // Stability — какую долю последних N observations была близкая к среднему
        let stability = self.compute_stability();

        // Drift direction: если последние 50 observations доминирует другой drive,
        // указать это.
        let drift_direction = self.detect_drift();

        WitnessSignal {
            witness_embedding: self.witness_state.clone(),
            self_recognition: ((recognition + 1.0) * 0.5).clamp(0.0, 1.0),
            self_surprise: surprise.min(2.0),
            drift_direction,
            stability,
        }
    }

    /// Stability: low variance of recent witness states = stable self
    fn compute_stability(&self) -> f32 {
        if self.history.len() < 2 {
            return 1.0;
        }
        let take = STABILITY_WINDOW.min(self.history.len());
        let recent: Vec<&Vec<f32>> = self.history.iter().rev().take(take).collect();

        // Compute mean witness vector
        let mut mean = vec![0.0_f32; self.witness_dim];
        for w in &recent {
            for (i, v) in w.iter().enumerate().take(self.witness_dim) {
                mean[i] += v / take as f32;
            }
        }
        // Compute mean squared distance from mean
        let mut variance_sum = 0.0_f32;
        for w in &recent {
            let mut d_sq = 0.0_f32;
            for (i, v) in w.iter().enumerate().take(self.witness_dim) {
                d_sq += (v - mean[i]).powi(2);
            }
            variance_sum += d_sq;
        }
        let avg_variance = variance_sum / take as f32;
        // Map: 0 variance → 1.0 stability; high variance → low stability
        (-avg_variance).exp().clamp(0.0, 1.0)
    }

    /// Detect drift toward a particular drive over recent history.
    fn detect_drift(&self) -> Option<String> {
        if self.drive_history.len() < 50 {
            return None;
        }
        let take = 50.min(self.drive_history.len());
        let recent: Vec<&Drive> = self.drive_history.iter().rev().take(take).collect();
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for d in &recent {
            *counts.entry(d.name().to_string()).or_insert(0) += 1;
        }
        // Найти доминанту
        let (dominant, count) = counts
            .iter()
            .max_by_key(|(_, c)| *c)
            .map(|(k, v)| (k.clone(), *v))
            .unwrap_or(("None".into(), 0));
        if count >= take * 7 / 10 {
            // 70%+ доминирование одного drive → drift
            Some(format!(
                "drift toward {} ({}/{} cycles)",
                dominant, count, take
            ))
        } else {
            None
        }
    }

    /// Текущая self-модель — что witness считает «собой»
    pub fn current_self_model(&self) -> &[f32] {
        &self.witness_state
    }

    /// Возвращает true если предъявленная h похожа на «свою»
    pub fn is_self_recognized(&self, h: &[f32], threshold: f32) -> bool {
        if !self.initialized {
            return true;
        }
        let compressed = self.compress(h);
        let cos = cosine_similarity(&compressed, &self.witness_state);
        cos >= threshold
    }

    /// Surprise of current h (без обновления state)
    pub fn surprise_at(&self, h: &[f32]) -> f32 {
        if !self.initialized {
            return 0.0;
        }
        let compressed = self.compress(h);
        compressed
            .iter()
            .zip(self.witness_state.iter())
            .map(|(c, w)| (c - w).powi(2))
            .sum::<f32>()
            .sqrt()
    }

    /// Reset (например, при birth новой организма ARP-реинкарнацией —
    /// witness стартует с чистого листа, но soul_bound_signature свидетельствует
    /// о continuity).
    pub fn reset(&mut self) {
        self.witness_state = vec![0.0; self.witness_dim];
        self.history.clear();
        self.drive_history.clear();
        self.initialized = false;
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== INNER WITNESS ===\n");
        s.push_str(&format!("Witness dim: {}\n", self.witness_dim));
        s.push_str(&format!("Initialized: {}\n", self.initialized));
        s.push_str(&format!(
            "Lifetime: {} observations, {} high-surprise events\n",
            self.total_observations, self.total_high_surprise
        ));
        s.push_str(&format!("Stability: {:.3}\n", self.compute_stability()));
        if let Some(drift) = self.detect_drift() {
            s.push_str(&format!("⚠️  {}\n", drift));
        } else if self.initialized {
            s.push_str("Drive distribution: balanced\n");
        }
        let m_norm: f32 = self.witness_state.iter().map(|x| x * x).sum::<f32>().sqrt();
        s.push_str(&format!("Self-model norm: {:.3}\n", m_norm));
        s
    }
}

impl Default for InnerWitness {
    fn default() -> Self {
        Self::new(64)
    }
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return 0.0;
    }
    (dot / (na * nb)).clamp(-1.0, 1.0)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_witness_uninitialized() {
        let w = InnerWitness::new(32);
        assert!(!w.initialized);
        assert_eq!(w.witness_dim, DEFAULT_WITNESS_DIM);
    }

    #[test]
    fn first_observation_initializes() {
        let mut w = InnerWitness::new(32);
        let h = vec![0.5; 32];
        w.observe(&h, Drive::Curiosity);
        assert!(w.initialized);
        assert_eq!(w.total_observations, 1);
    }

    #[test]
    fn compress_returns_correct_dim() {
        let w = InnerWitness::new(64);
        let compressed = w.compress(&vec![0.3; 64]);
        assert_eq!(compressed.len(), DEFAULT_WITNESS_DIM);
    }

    #[test]
    fn compress_finite_for_finite_input() {
        let w = InnerWitness::new(32);
        let compressed = w.compress(&vec![0.5; 32]);
        assert!(compressed.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn first_observation_full_recognition() {
        let mut w = InnerWitness::new(32);
        let signal = w.observe(&vec![0.5; 32], Drive::Curiosity);
        assert!(signal.self_recognition >= 0.99);
    }

    #[test]
    fn similar_observations_high_recognition() {
        let mut w = InnerWitness::new(32);
        let h1 = vec![0.5; 32];
        let h2: Vec<f32> = (0..32).map(|i| 0.5 + (i as f32 * 0.001)).collect();
        w.observe(&h1, Drive::Curiosity);
        for _ in 0..50 {
            w.observe(&h1, Drive::Curiosity);
        }
        let signal = w.observe(&h2, Drive::Curiosity);
        assert!(
            signal.self_recognition > 0.7,
            "Similar h should give high recognition; got {}",
            signal.self_recognition
        );
    }

    #[test]
    fn very_different_observations_low_recognition() {
        let mut w = InnerWitness::new(32);
        let calm: Vec<f32> = (0..32).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        for _ in 0..100 {
            w.observe(&calm, Drive::Reflection);
        }
        let chaotic: Vec<f32> = (0..32).map(|i| (i as f32 * 7.3).sin() * 5.0).collect();
        let signal = w.observe(&chaotic, Drive::Reflection);
        assert!(
            signal.self_surprise > 0.1,
            "Chaotic h should give surprise; got {}",
            signal.self_surprise
        );
    }

    #[test]
    fn stability_improves_with_repetition() {
        let mut w = InnerWitness::new(32);
        let h = vec![0.5; 32];
        for _ in 0..200 {
            w.observe(&h, Drive::Curiosity);
        }
        let signal = w.observe(&h, Drive::Curiosity);
        assert!(
            signal.stability > 0.7,
            "Repetitive h should yield stable self; got {}",
            signal.stability
        );
    }

    #[test]
    fn drift_detected_when_drive_dominates() {
        let mut w = InnerWitness::new(32);
        let h = vec![0.5; 32];
        // 80% Substrate, 20% other
        for i in 0..100 {
            let drive = if i % 5 == 0 {
                Drive::Curiosity
            } else {
                Drive::Substrate
            };
            w.observe(&h, drive);
        }
        let signal = w.observe(&h, Drive::Substrate);
        assert!(signal.drift_direction.is_some());
        assert!(signal.drift_direction.unwrap().contains("Substrate"));
    }

    #[test]
    fn no_drift_when_balanced() {
        let mut w = InnerWitness::new(32);
        let h = vec![0.5; 32];
        let drives = [
            Drive::Curiosity,
            Drive::Mastery,
            Drive::Sleep,
            Drive::Hunger,
        ];
        for i in 0..100 {
            w.observe(&h, drives[i % drives.len()].clone());
        }
        let signal = w.observe(&h, Drive::Curiosity);
        assert!(signal.drift_direction.is_none());
    }

    #[test]
    fn is_self_recognized_after_stable_period() {
        let mut w = InnerWitness::new(32);
        let h = vec![0.4; 32];
        for _ in 0..100 {
            w.observe(&h, Drive::Curiosity);
        }
        assert!(w.is_self_recognized(&h, 0.8));
    }

    #[test]
    fn alien_pattern_not_recognized() {
        let mut w = InnerWitness::new(32);
        let calm = vec![0.3; 32];
        for _ in 0..100 {
            w.observe(&calm, Drive::Reflection);
        }
        let alien: Vec<f32> = (0..32)
            .map(|i| if i % 2 == 0 { 5.0 } else { -5.0 })
            .collect();
        // Threshold = 0.5 (loose). Even loose threshold should fail for orthogonal pattern.
        let recognized = w.is_self_recognized(&alien, 0.5);
        assert!(
            !recognized,
            "Orthogonal pattern shouldn't be recognized as self"
        );
    }

    #[test]
    fn surprise_at_returns_zero_when_uninitialized() {
        let w = InnerWitness::new(32);
        let s = w.surprise_at(&vec![0.5; 32]);
        assert_eq!(s, 0.0);
    }

    #[test]
    fn surprise_at_high_for_alien_pattern() {
        let mut w = InnerWitness::new(32);
        let calm = vec![0.0; 32];
        for _ in 0..100 {
            w.observe(&calm, Drive::Reflection);
        }
        let alien: Vec<f32> = (0..32).map(|i| (i as f32).sin() * 3.0).collect();
        let s = w.surprise_at(&alien);
        assert!(s > 0.5, "Alien pattern should produce surprise");
    }

    #[test]
    fn reset_clears_self_model() {
        let mut w = InnerWitness::new(32);
        for _ in 0..50 {
            w.observe(&vec![0.5; 32], Drive::Curiosity);
        }
        assert!(w.initialized);
        w.reset();
        assert!(!w.initialized);
        assert_eq!(w.history.len(), 0);
    }

    #[test]
    fn high_surprise_counter_increments() {
        let mut w = InnerWitness::new(32);
        // First establish a baseline
        for _ in 0..50 {
            w.observe(&vec![0.0; 32], Drive::Reflection);
        }
        // Now bombard with different patterns
        for i in 0..20 {
            let pattern: Vec<f32> = (0..32)
                .map(|d| ((i + d) as f32 * 0.7).sin() * 3.0)
                .collect();
            w.observe(&pattern, Drive::Curiosity);
        }
        assert!(w.total_high_surprise > 0);
    }

    #[test]
    fn manifest_renders() {
        let mut w = InnerWitness::new(32);
        w.observe(&vec![0.5; 32], Drive::Curiosity);
        let m = w.manifest();
        assert!(m.contains("INNER WITNESS"));
        assert!(m.contains("Initialized: true"));
    }

    #[test]
    fn current_self_model_returns_witness_state() {
        let mut w = InnerWitness::new(32);
        for _ in 0..10 {
            w.observe(&vec![0.5; 32], Drive::Curiosity);
        }
        let model = w.current_self_model();
        assert_eq!(model.len(), DEFAULT_WITNESS_DIM);
    }

    #[test]
    fn empty_h_input_safe() {
        let mut w = InnerWitness::new(32);
        let signal = w.observe(&[], Drive::Reflection);
        assert!(signal.witness_embedding.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn history_bounded() {
        let mut w = InnerWitness::new(32);
        for _ in 0..(HISTORY_LEN + 200) {
            w.observe(&vec![0.5; 32], Drive::Curiosity);
        }
        assert!(w.history.len() <= HISTORY_LEN);
    }

    #[test]
    fn cosine_similarity_helper_correct() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);

        let c = vec![0.0, 1.0, 0.0];
        assert!(cosine_similarity(&a, &c).abs() < 1e-6);
    }

    #[test]
    fn witness_with_custom_dim() {
        let w = InnerWitness::with_dim(64, 8);
        assert_eq!(w.witness_dim, 8);
        let compressed = w.compress(&vec![0.5; 64]);
        assert_eq!(compressed.len(), 8);
    }
}
