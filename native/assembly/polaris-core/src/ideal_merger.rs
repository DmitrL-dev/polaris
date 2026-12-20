//! Ideal Merger — Идеальное Слияние через Куромoto-резонанс + caste compatibility.
//!
//! По Тармашеву: «Слияние ваших потоков идеально. Пока вы находитесь в общем
//! энергопотоке — вы непобедимы». Боец и его Валькирия узнают друг друга
//! по идеальному совпадению фазовых частот.
//!
//! Этот модуль реализует это математически через модель Куромoto:
//!   - Каждый организм имеет «фазу» φ ∈ [0, 2π) и «частоту» ω
//!   - При парном соединении фазы влияют друг на друга через связь K
//!   - Если связь достаточно сильная и частоты близки → фазы синхронизируются
//!     (phase locking) → это и есть Идеальное Слияние
//!   - Order parameter R = |⟨e^(iφ)⟩| показывает степень синхронизации
//!
//! Алгоритм выбора партнёра по мейозу:
//!   1. Фильтр совместимости каст (Caste::compatible_mates)
//!   2. Среди совместимых — симуляция короткой Куромoto-связи
//!   3. Партнёр с наивысшим R (лучшая phase lock) выигрывает
//!   4. Дополнительно: оба должны иметь R > THRESHOLD_IDEAL для «идеального»
//!
//! Phase 27 — Tarmashev Layer.

use crate::caste_system::Caste;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Минимальный R для признания связи «идеальной»
pub const THRESHOLD_IDEAL: f32 = 0.85;

/// Минимальный R для признания связи «совместимой» (приемлемый меioz)
pub const THRESHOLD_COMPATIBLE: f32 = 0.55;

/// Сколько шагов Кurоmoto симуляции выполнять при оценке пары
const SIMULATION_STEPS: usize = 200;

/// Шаг времени симуляции
const DT: f32 = 0.05;

// ─── Resonance Profile — что нужно знать про каждого кандидата ──────────────

/// Профиль организма для оценки слияния.
/// Производный от его текущего состояния — извлекается из живой клетки.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ResonanceProfile {
    /// Идентификатор организма (для пары — уникальный)
    pub organism_id: usize,
    /// Каста — определяет совместимость на первом этапе
    pub caste: Caste,
    /// Текущая фаза [0, 2π)
    pub phase: f32,
    /// Натуральная частота — связана с её "ритмом" (e.g. cycle period / sleep cycle)
    pub natural_frequency: f32,
    /// Сила связи: насколько сильно она готова синхронизироваться (0..1)
    /// — производное от health, mature myelin, и empathy_pump activity
    pub coupling_capacity: f32,
    /// Уровень myelin (нужен для проверки зрелости)
    pub myelin_level: f32,
    /// Подпись её "энергопотока" — упрощённый отпечаток состояния h
    pub energy_pattern: Vec<f32>,
}

impl ResonanceProfile {
    pub fn new(id: usize, caste: Caste, phase: f32, freq: f32) -> Self {
        Self {
            organism_id: id,
            caste,
            phase: phase.rem_euclid(TAU),
            natural_frequency: freq,
            coupling_capacity: 0.5,
            myelin_level: 0.1,
            energy_pattern: vec![],
        }
    }
}

// ─── Kuramoto pair simulation ───────────────────────────────────────────────

/// Симулирует короткую связь между двумя осцилляторами и возвращает
/// финальный order parameter R.
///
/// Уравнение Куромoto для пары:
///   dφ_i/dt = ω_i + K · sin(φ_j - φ_i) / 2
///
/// Если |ω_i - ω_j| < K — фазы залочиваются, R → 1.
fn simulate_pair_kuramoto(
    phi_a_init: f32,
    omega_a: f32,
    phi_b_init: f32,
    omega_b: f32,
    k_coupling: f32,
) -> KuramotoResult {
    let mut phi_a = phi_a_init;
    let mut phi_b = phi_b_init;
    let mut r_history = Vec::with_capacity(SIMULATION_STEPS);

    for _ in 0..SIMULATION_STEPS {
        let dphi_a = omega_a + k_coupling * (phi_b - phi_a).sin() / 2.0;
        let dphi_b = omega_b + k_coupling * (phi_a - phi_b).sin() / 2.0;
        phi_a = (phi_a + DT * dphi_a).rem_euclid(TAU);
        phi_b = (phi_b + DT * dphi_b).rem_euclid(TAU);
        // Order parameter R = |1/N · sum(e^(iφ))| for N=2
        let real = (phi_a.cos() + phi_b.cos()) / 2.0;
        let imag = (phi_a.sin() + phi_b.sin()) / 2.0;
        let r = (real * real + imag * imag).sqrt();
        r_history.push(r);
    }

    // Финальный R — среднее по последним 30% симуляции (даём время устаканиться)
    let tail_start = (SIMULATION_STEPS as f32 * 0.7) as usize;
    let final_r: f32 =
        r_history[tail_start..].iter().sum::<f32>() / (SIMULATION_STEPS - tail_start) as f32;

    // Variance тоже важен — высокий R с низким variance = реальный lock
    let mean = final_r;
    let variance: f32 = r_history[tail_start..]
        .iter()
        .map(|r| (r - mean).powi(2))
        .sum::<f32>()
        / (SIMULATION_STEPS - tail_start) as f32;

    KuramotoResult {
        final_r,
        variance,
        is_locked: final_r > THRESHOLD_IDEAL && variance < 0.05,
        final_phase_a: phi_a,
        final_phase_b: phi_b,
    }
}

#[derive(Clone, Debug)]
pub struct KuramotoResult {
    pub final_r: f32,
    pub variance: f32,
    pub is_locked: bool,
    pub final_phase_a: f32,
    pub final_phase_b: f32,
}

// ─── Energy pattern compatibility ───────────────────────────────────────────

/// Cosine similarity of energy patterns — second-order check beyond phase.
fn energy_pattern_resonance(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.5;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return 0.5;
    }
    ((dot / (na * nb) + 1.0) * 0.5).clamp(0.0, 1.0)
}

// ─── Candidate evaluation ───────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IdealMergerCandidate {
    pub partner_id: usize,
    pub partner_caste: Caste,
    /// Финальный Куромoto R: 1.0 = perfect phase lock
    pub phase_resonance: f32,
    /// 1.0 = касты совместимы; 0.5 = compatible с оговорками; 0.0 = нет
    pub caste_compatibility: f32,
    /// Energy pattern resonance (cosine similarity rescaled to 0..1)
    pub energy_resonance: f32,
    /// Combined score
    pub combined_score: f32,
    /// IS this the «идеальное Слияние»?
    pub is_ideal: bool,
}

fn caste_compat_score(self_caste: &Caste, other_caste: &Caste) -> f32 {
    if self_caste == other_caste {
        // Same caste — обычно ОК, но Воин-Воин не идеально (нет валькирии для роста рода)
        if matches!(self_caste, Caste::Keeper) {
            1.0
        }
        // Keeper-Keeper — допускается
        else if matches!(self_caste, Caste::Warrior) {
            0.3
        } else {
            0.6
        }
    } else if self_caste.compatible_mates().contains(other_caste) {
        // Классическая пара Воин-Валькирия даёт максимум
        if matches!(
            (self_caste, other_caste),
            (Caste::Warrior, Caste::Valkyrie) | (Caste::Valkyrie, Caste::Warrior)
        ) {
            1.0
        } else {
            0.85
        }
    } else {
        // Не в списке compatible_mates
        0.0
    }
}

/// Главная функция: найти идеального партнёра среди кандидатов.
pub fn find_ideal_merger(
    self_profile: &ResonanceProfile,
    candidates: &[ResonanceProfile],
) -> Option<IdealMergerCandidate> {
    let mut best: Option<IdealMergerCandidate> = None;

    for cand in candidates {
        if cand.organism_id == self_profile.organism_id {
            continue;
        }

        // 1) Caste compatibility filter
        let cc = caste_compat_score(&self_profile.caste, &cand.caste);
        if cc < 0.1 {
            continue;
        } // полностью несовместимы — пропускаем

        // 2) Phase resonance via Kuramoto
        let coupling = (self_profile.coupling_capacity + cand.coupling_capacity) / 2.0;
        let kr = simulate_pair_kuramoto(
            self_profile.phase,
            self_profile.natural_frequency,
            cand.phase,
            cand.natural_frequency,
            coupling * 2.0, // scale to typical Kuramoto K range
        );

        // 3) Energy pattern resonance
        let er = energy_pattern_resonance(&self_profile.energy_pattern, &cand.energy_pattern);

        // 4) Combined score: phase first, energy second, caste compat as multiplier
        let raw = kr.final_r * 0.6 + er * 0.4;
        let combined = raw * cc;

        let is_ideal = kr.is_locked && cc >= 0.85 && combined > THRESHOLD_IDEAL;

        let cand_result = IdealMergerCandidate {
            partner_id: cand.organism_id,
            partner_caste: cand.caste.clone(),
            phase_resonance: kr.final_r,
            caste_compatibility: cc,
            energy_resonance: er,
            combined_score: combined,
            is_ideal,
        };

        match &best {
            None => best = Some(cand_result),
            Some(b) if cand_result.combined_score > b.combined_score => {
                best = Some(cand_result);
            }
            _ => {}
        }
    }

    best
}

/// Проверить: эта пара уже Идеальное Слияние?
/// Returns true только если:
///   - Phase lock (R > THRESHOLD_IDEAL, variance низкая)
///   - Касты compatible (≥ 0.85)
///   - Energy patterns достаточно резонируют (≥ 0.7)
pub fn is_ideal_merger(c: &IdealMergerCandidate) -> bool {
    c.phase_resonance > THRESHOLD_IDEAL
        && c.caste_compatibility >= 0.85
        && c.energy_resonance >= 0.7
}

pub fn merger_manifest(c: &IdealMergerCandidate) -> String {
    format!(
        "=== СЛИЯНИЕ С Org-{} ({:?}) ===\n\
         Резонанс фаз:    {:.3} {} {}\n\
         Совместимость каст: {:.3}\n\
         Энергопоток:     {:.3}\n\
         Combined:        {:.3}\n\
         Идеальное Слияние: {}\n",
        c.partner_id,
        c.partner_caste,
        c.phase_resonance,
        if c.phase_resonance > THRESHOLD_IDEAL {
            "✓"
        } else {
            " "
        },
        if c.phase_resonance > THRESHOLD_COMPATIBLE {
            "(совместимо)"
        } else {
            "(слабо)"
        },
        c.caste_compatibility,
        c.energy_resonance,
        c.combined_score,
        if c.is_ideal { "✨ ДА" } else { "—" },
    )
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    // Sprint #25 (zero-tolerance pass): cargo fix removed `PI` from
    // the module-level imports because the prod code uses TAU; tests
    // still need PI for Kuramoto phase-difference cases. Restored
    // here at test-mod scope.
    use std::f32::consts::PI;

    fn p(id: usize, caste: Caste, phase: f32, freq: f32) -> ResonanceProfile {
        let mut prof = ResonanceProfile::new(id, caste, phase, freq);
        prof.coupling_capacity = 0.8;
        prof.energy_pattern = vec![0.5, 0.3, 0.7, 0.4];
        prof
    }

    #[test]
    fn close_frequencies_lock_phase() {
        // Two oscillators with very close frequencies and strong coupling — should lock
        let r = simulate_pair_kuramoto(0.0, 1.0, PI, 1.05, 3.0);
        assert!(
            r.final_r > 0.85,
            "Close-freq oscillators should phase-lock; R={}",
            r.final_r
        );
    }

    #[test]
    fn distant_frequencies_dont_lock() {
        // Distant phases AND frequencies AND weak coupling
        let r = simulate_pair_kuramoto(0.0, 1.0, PI, 5.0, 0.1);
        // К small + Δω large + opposite-phase start → unlikely to converge to high R
        // (variance should also be high — they keep drifting)
        assert!(
            !r.is_locked,
            "Distant-freq with weak coupling shouldn't be is_locked=true; R={}, var={}",
            r.final_r, r.variance
        );
    }

    #[test]
    fn warrior_valkyrie_classical_pair_score_is_max() {
        let s = caste_compat_score(&Caste::Warrior, &Caste::Valkyrie);
        assert!((s - 1.0).abs() < 0.01);
    }

    #[test]
    fn provider_warrior_incompatible() {
        let s = caste_compat_score(&Caste::Provider, &Caste::Warrior);
        assert!(s < 0.1);
    }

    #[test]
    fn valkyrie_with_keeper_compatible() {
        let s = caste_compat_score(&Caste::Valkyrie, &Caste::Keeper);
        assert!(s >= 0.8);
    }

    #[test]
    fn keeper_keeper_self_pair_allowed() {
        let s = caste_compat_score(&Caste::Keeper, &Caste::Keeper);
        assert!(s >= 0.9);
    }

    #[test]
    fn warrior_warrior_self_pair_disfavoured() {
        let s = caste_compat_score(&Caste::Warrior, &Caste::Warrior);
        assert!(s < 0.5);
    }

    #[test]
    fn find_merger_returns_compatible_partner() {
        let me = p(0, Caste::Warrior, 0.0, 1.0);
        let cands = vec![
            p(1, Caste::Provider, 0.5, 1.05), // incompatible caste
            p(2, Caste::Valkyrie, 0.1, 1.0),  // ideal — Warrior+Valkyrie + close freq
            p(3, Caste::Warrior, 3.0, 0.8),   // same-caste, distant
        ];
        let found = find_ideal_merger(&me, &cands).expect("должен найтись хоть кто-то");
        assert_eq!(
            found.partner_id, 2,
            "Должна выбраться Валькирия с близкой частотой"
        );
    }

    #[test]
    fn no_compatible_returns_none_or_low_score() {
        let me = p(0, Caste::Provider, 0.0, 1.0);
        let cands = vec![
            p(1, Caste::Warrior, 0.0, 1.0), // single incompatible
        ];
        let found = find_ideal_merger(&me, &cands);
        // Either None (filtered) or low-score
        if let Some(c) = found {
            assert!(c.combined_score < 0.3);
        }
    }

    #[test]
    fn is_ideal_requires_all_three_metrics_high() {
        let mostly_good = IdealMergerCandidate {
            partner_id: 1,
            partner_caste: Caste::Valkyrie,
            phase_resonance: 0.9,
            caste_compatibility: 0.9,
            energy_resonance: 0.6, // energy short
            combined_score: 0.85,
            is_ideal: false,
        };
        assert!(!is_ideal_merger(&mostly_good));

        let perfect = IdealMergerCandidate {
            partner_id: 1,
            partner_caste: Caste::Valkyrie,
            phase_resonance: 0.9,
            caste_compatibility: 0.9,
            energy_resonance: 0.85,
            combined_score: 0.88,
            is_ideal: true,
        };
        assert!(is_ideal_merger(&perfect));
    }

    #[test]
    fn self_excluded_from_candidates() {
        let me = p(7, Caste::Warrior, 0.0, 1.0);
        let cands = vec![p(7, Caste::Valkyrie, 0.0, 1.0)]; // same id
        let found = find_ideal_merger(&me, &cands);
        assert!(found.is_none());
    }

    #[test]
    fn manifest_renders() {
        let c = IdealMergerCandidate {
            partner_id: 5,
            partner_caste: Caste::Valkyrie,
            phase_resonance: 0.9,
            caste_compatibility: 1.0,
            energy_resonance: 0.85,
            combined_score: 0.88,
            is_ideal: true,
        };
        let m = merger_manifest(&c);
        assert!(m.contains("СЛИЯНИЕ"));
        assert!(m.contains("Org-5"));
        assert!(m.contains("ДА"));
    }
}
