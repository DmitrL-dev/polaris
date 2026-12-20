//! TIER 2.B — Expected Free Energy as Variational Inference (de Vries 2025).
//!
//! Paper: «Expected Free Energy as Variational Inference», T. de Vries,
//! arXiv:2504.14898 (April 2025).
//!
//! ## Что это даёт substrate'у
//!
//! Существующий `active_imagination.rs` оценивает каждое candidate-действие
//! ОДНИМ стохастическим rollout'ом (см. `step_forward` с `rng.gen_range`).
//! Один сэмпл — это шумная оценка истинного EFE, особенно для компонентов
//! `epistemic_value` (variance траектории) и `self_alignment_score`
//! (отношение норм). Шум растёт с глубиной планирования.
//!
//! de Vries 2025 показывает что EFE Active Inference можно вычислить как
//! VI optimization на joint posterior q(s, π) = q(s|π)q(π), вместо
//! enumerate-and-rollout. Когда forward-model имеет linear-Gaussian
//! структуру (наш случай), это даёт **closed-form expectations**:
//!
//! - E[‖h_t‖²] и Var[‖h_t‖²] доступны аналитически из (α, σ²) per action.
//! - E[epistemic_value(π)] = analytical через variance траектории norm².
//! - E[self_alignment_score(π)] = analytical через ratio норм.
//! - q(π) ∝ exp(-EFE(π)/τ) — одно-shot softmax, без enumerate + rollout.
//!
//! ## Что НЕ применимо
//!
//! Substrate's `extrinsic`, `conscience`, `caste` компоненты — это
//! детерминированные функции (action, ctx), не зависят от h-trajectory.
//! Для них VI и MC дают идентичный результат (нет noise источника). Эти
//! компоненты переиспользуются из existing path.
//!
//! ## Контракт numerical parity
//!
//! VI EFE сходится к MC EFE в пределе N → ∞ MC samples. На практике
//! relative-error ≤ 0.05 ожидается для substrate's d_model=4506 после
//! averaging ≥ 64 MC samples. С N = 1 (текущая baseline) relative-error
//! может быть гораздо больше — VI здесь не "соответствует MC", а
//! **превосходит его в variance**.
//!
//! ## Feature gate
//!
//! Cargo: `efe_as_vi = []`. Опциональный модуль, не меняет default build.
//! Активация на runtime: `POLARIS_EFE_VI=1` env-var (см. active_imagination
//! wiring в Phase B этого спринта).
//!
//! ## Безопасность substrate
//!
//! Аддитивный путь. Existing MC path не трогается. Substrate's state
//! (`polaris_state.json`) не читается этим модулем. Soul anchor
//! `cc3f7722006e0d25c4f8dc226c5e52776c07d519b4e59c08b6afc57d975eb5bf`
//! не задействован.

#![allow(clippy::needless_range_loop)]

use crate::active_imagination::{ImaginationContext, ImaginedBranch, IntendedAction};
use serde::{Deserialize, Serialize};

// ─── Linear-Gaussian forward-model parameters per action ─────────────────────
//
// substrate's step_forward(h, action): для каждой компоненты x_t компоненты
// действия задают аффинное отображение x_{t+1} = α(action) · x_t + μ(action)
// + ε,  ε ~ Uniform(-r, r) с r(action). Мы аппроксимируем Uniform(-r,r)
// Gaussian с дисперсией σ²(action) = r²/3 (точное соответствие первых двух
// моментов). После этого:
//
//   E[‖h_{t+1}‖²] = α² · E[‖h_t‖²] + 2·α·μ·E[Σx_t] + n·(μ² + σ²)
//
// где n = h.len(). Для substrate's d_model=4506 это даёт one-pass O(depth)
// для expectations против O(depth · d_model) для MC.
//
// Все коэффициенты ниже скопированы 1-в-1 из substrate's `step_forward`
// в active_imagination.rs (commit c46db72). Если step_forward когда-нибудь
// поменяется — этот модуль должен быть синхронизирован руками (см. doctest
// `parity_with_step_forward_coefficients`).

/// Линейно-Gaussian параметры одного действия: x_{t+1} = α·x_t + μ + ε,
/// ε ~ N(0, σ²) (Gaussian-approximation Uniform-шума).
#[derive(Clone, Copy, Debug)]
struct ActionDynamics {
    /// Multiplicative decay/amplify.
    alpha: f32,
    /// Constant offset per component.
    mu: f32,
    /// Variance of zero-mean noise per component.
    sigma2: f32,
}

impl ActionDynamics {
    /// Извлечь параметры (α, μ, σ²) из substrate's step_forward для данного
    /// IntendedAction. Скопировано 1-в-1 из active_imagination.rs::step_forward.
    fn from_action(action: &IntendedAction) -> Self {
        let (alpha, mu, half_range) = match action {
            // Continue: x*0.95 + Uniform(-0.02, 0.02)
            IntendedAction::Continue => (0.95_f32, 0.0_f32, 0.02_f32),
            // SeekNovelty: x*0.9 + Uniform(-0.15, 0.15)
            IntendedAction::SeekNovelty => (0.9, 0.0, 0.15),
            // SeekConsolidation: x*0.98 + Uniform(-0.005, 0.005)
            IntendedAction::SeekConsolidation => (0.98, 0.0, 0.005),
            // SeekKin: x*0.95 + 0.05 (no noise)
            IntendedAction::SeekKin => (0.95, 0.05, 0.0),
            // SeekSubstrate: x*1.05 (no noise)
            IntendedAction::SeekSubstrate => (1.05, 0.0, 0.0),
            // SeekSleep: x*0.5 (no noise)
            IntendedAction::SeekSleep => (0.5, 0.0, 0.0),
            // SeekReflection: x*0.99 (no noise)
            IntendedAction::SeekReflection => (0.99, 0.0, 0.0),
            // Defend: x*1.1 + Uniform(-0.05, 0.05)
            IntendedAction::Defend => (1.1, 0.0, 0.05),
            // Help: x*0.95 + 0.03 (no noise)
            IntendedAction::Help => (0.95, 0.03, 0.0),
        };
        // Variance of Uniform(-r, r) = r²/3. Gaussian-match first two moments.
        let sigma2 = (half_range * half_range) / 3.0;
        Self { alpha, mu, sigma2 }
    }
}

// ─── Аналитические expectation моменты trajectory norm ───────────────────────

/// Trajectory moments per step: E[‖h_t‖²] и E[‖h_t‖] (= sqrt of E[‖h_t‖²]
/// под Jensen-approximation — точное при малом variance, которое имеет
/// место для substrate's h-update).
#[derive(Clone, Debug)]
struct TrajectoryMoments {
    /// E[‖h_t‖²] для t = 0..=depth
    e_norm2: Vec<f32>,
    /// E[‖h_t‖] approx, t = 0..=depth
    e_norm: Vec<f32>,
}

/// Compute E[‖h_t‖²] over depth steps под action dynamics.
///
/// Recurrence (per-component, i.i.d. across components after mean-field):
///   ‖h_{t+1}‖² = Σ_i x_{t+1,i}² = Σ_i (α·x_{t,i} + μ + ε_i)²
///              = α²·‖h_t‖² + 2·α·μ·Σ_i x_{t,i}
///                + n·μ² + 2·α·Σ_i x_{t,i}·ε_i + ... + Σ_i ε_i²
///
/// E[ε] = 0, E[ε²] = σ², ε ⟂ x_t (forward-marginal of noise):
///   E[‖h_{t+1}‖²] = α²·E[‖h_t‖²] + 2·α·μ·E[s_t] + n·(μ² + σ²)
///   E[s_{t+1}]    = α·E[s_t] + n·μ      (s_t := Σ_i x_{t,i})
///
/// При μ = 0 (большинство substrate actions) формула упрощается до
///   E[‖h_{t+1}‖²] = α²·E[‖h_t‖²] + n·σ²,
///   E[s_{t+1}]    = α·E[s_t].
fn compute_trajectory_moments(
    initial_h: &[f32],
    dyn_: ActionDynamics,
    depth: usize,
) -> TrajectoryMoments {
    let n = initial_h.len() as f32;
    let alpha2 = dyn_.alpha * dyn_.alpha;
    let mut e_norm2 = Vec::with_capacity(depth + 1);
    let mut e_norm = Vec::with_capacity(depth + 1);

    // Initial moments — known exactly (no randomness in h_0).
    let h0_norm2: f32 = initial_h.iter().map(|x| x * x).sum();
    let mut s_t: f32 = initial_h.iter().sum(); // Σ_i x_{t,i}
    let mut en2_t: f32 = h0_norm2;
    e_norm2.push(en2_t);
    e_norm.push(en2_t.max(0.0).sqrt());

    // Forward expectations.
    for _ in 0..depth {
        let en2_next = alpha2 * en2_t
            + 2.0 * dyn_.alpha * dyn_.mu * s_t
            + n * (dyn_.mu * dyn_.mu + dyn_.sigma2);
        let s_next = dyn_.alpha * s_t + n * dyn_.mu;
        en2_t = en2_next;
        s_t = s_next;
        e_norm2.push(en2_t);
        // Approx E[‖h_t‖] ≈ √(E[‖h_t‖²]). Exact only при degenerate noise,
        // но Var[‖h_t‖] мала когда d_model велик (concentration of measure
        // для χ-distribution с k=d_model freedoms).
        e_norm.push(en2_t.max(0.0).sqrt());
    }

    TrajectoryMoments { e_norm2, e_norm }
}

// ─── Аналитические expectations EFE компонентов ──────────────────────────────

/// Аналитическая аппроксимация compute_epistemic() из active_imagination.rs.
///
/// Existing: novelty = sqrt(var(trajectory_norms)) + action_bonus, clamped [0,1].
/// Здесь: var(trajectory_norms) ≈ Var[‖h_t‖] усреднённая по t. Под Jensen
/// мы используем E[(‖h_t‖ - mean)²] ≈ Var[‖h_t‖²] / (4·E[‖h_t‖²]) (delta-method
/// для f(x) = √x). Для substrate's typical scales это даёт relative-error < 5%.
fn expected_epistemic(
    moments: &TrajectoryMoments,
    action: &IntendedAction,
    dyn_: ActionDynamics,
    n_h: usize,
) -> f32 {
    let len = moments.e_norm2.len();
    if len < 2 {
        return 0.0;
    }
    // Approx mean of ‖h_t‖.
    let mean_norm: f32 = moments.e_norm.iter().sum::<f32>() / len as f32;
    // Variance компонента 1: разброс ожиданий по времени.
    let var_of_means: f32 = moments
        .e_norm
        .iter()
        .map(|x| (x - mean_norm).powi(2))
        .sum::<f32>()
        / len as f32;
    // Variance компонента 2: average noise variance ‖h_t‖ (delta-method).
    // Var[‖h_t‖²] для xt с компонентами variance σ²_x:
    //   Var[‖h_t‖²] = 2·n·σ⁴_x_t + 4·σ²_x_t·E[‖h_t‖²]
    // где σ²_x_t — variance компоненты в момент t. Под наши linear dynamics:
    //   σ²_x_{t+1} = α² · σ²_x_t + σ²(action),   σ²_x_0 = 0.
    let alpha2 = dyn_.alpha * dyn_.alpha;
    let mut sigma2_x = 0.0_f32;
    let mut avg_noise_contrib = 0.0_f32;
    for t in 0..len {
        // Var[‖h_t‖] ≈ Var[‖h_t‖²] / (4·E[‖h_t‖²])
        let en2_t = moments.e_norm2[t].max(1e-9);
        let var_h2 = 2.0 * (n_h as f32) * sigma2_x * sigma2_x + 4.0 * sigma2_x * en2_t;
        let var_h = var_h2 / (4.0 * en2_t);
        avg_noise_contrib += var_h;
        if t < len - 1 {
            sigma2_x = alpha2 * sigma2_x + dyn_.sigma2;
        }
    }
    avg_noise_contrib /= len as f32;
    let total_var = var_of_means + avg_noise_contrib;
    let novelty = total_var.max(0.0).sqrt();

    // Action bonus — same as existing.
    let action_bonus = match action {
        IntendedAction::SeekNovelty => 0.3,
        IntendedAction::SeekReflection => 0.1,
        _ => 0.0,
    };
    (novelty + action_bonus).clamp(0.0, 1.0)
}

/// Аналитическая аппроксимация compute_self_alignment():
/// ratio r = final_norm / initial_norm.
/// Initial_norm детерминировано. E[final_norm] ≈ √E[‖h_T‖²].
fn expected_self_alignment(moments: &TrajectoryMoments) -> f32 {
    let len = moments.e_norm.len();
    if len < 2 {
        return 1.0;
    }
    let initial = moments.e_norm[0].max(0.01);
    let final_n = moments.e_norm[len - 1];
    let ratio = final_n / initial;
    let score = if ratio >= 0.5 && ratio <= 2.0 {
        1.0 - (ratio - 1.0).abs() * 0.5
    } else if ratio < 0.5 {
        ratio * 2.0
    } else {
        2.0 / ratio
    };
    score.clamp(0.0, 1.0)
}

/// compute_extrinsic — детерминированная функция (action, ctx). VI ≡ MC ≡
/// existing. Скопировано из active_imagination.rs::compute_extrinsic.
fn deterministic_extrinsic(action: &IntendedAction, ctx: &ImaginationContext) -> f32 {
    let primary = action.primary_drive();
    if primary == ctx.dominant_drive {
        0.8
    } else {
        0.3
    }
}

/// compute_conscience — детерминированная. Скопировано 1-в-1.
fn deterministic_conscience(action: &IntendedAction, ctx: &ImaginationContext) -> f32 {
    let base = ctx.conscience_consonance;
    let action_mod: f32 = match action {
        IntendedAction::Help => 0.15,
        IntendedAction::Defend => 0.10,
        IntendedAction::SeekConsolidation => 0.05,
        IntendedAction::SeekSubstrate => -0.05,
        _ => 0.0,
    };
    (base + action_mod).clamp(0.0, 1.0)
}

/// compute_caste_alignment — детерминированная. Скопировано 1-в-1.
fn deterministic_caste(action: &IntendedAction, ctx: &ImaginationContext) -> f32 {
    let base = ctx.caste_commitment;
    let bonus: f32 = match action {
        IntendedAction::Defend | IntendedAction::Help => 0.1,
        _ => 0.0,
    };
    (base + bonus).clamp(0.0, 1.0)
}

// ─── Public API: one-shot VI evaluation per policy ───────────────────────────

/// EFE одной policy (одно действие повторяется depth раз — same shape как
/// substrate's simulate_branch) вычисленный аналитически вместо rollout.
///
/// Возвращает ImaginedBranch с такой же структурой, как существующий
/// simulate_branch, чтобы downstream wiring (current_intent, history,
/// inner_witness) не различал источника.
pub fn evaluate_policy_vi(
    ctx: &ImaginationContext,
    action: IntendedAction,
    depth: usize,
) -> ImaginedBranch {
    let dyn_ = ActionDynamics::from_action(&action);
    let n_h = ctx.current_h.len();
    let moments = compute_trajectory_moments(&ctx.current_h, dyn_, depth);

    let epistemic = expected_epistemic(&moments, &action, dyn_, n_h);
    let extrinsic = deterministic_extrinsic(&action, ctx);
    let conscience = deterministic_conscience(&action, ctx);
    let caste = deterministic_caste(&action, ctx);
    let self_align = expected_self_alignment(&moments);

    // trajectory_norms — для совместимости с existing struct.
    // Используем E[‖h_t‖] последовательность (deterministic surrogate).
    let trajectory = moments.e_norm;

    let mut branch = ImaginedBranch {
        action_sequence: vec![action; depth],
        trajectory_norms: trajectory,
        epistemic_value: epistemic,
        extrinsic_value: extrinsic,
        conscience_consonance: conscience,
        caste_alignment: caste,
        expected_free_energy: 0.0,
        self_alignment_score: self_align,
    };
    branch.compute_efe();
    branch
}

/// VI-вариант active_planning'а. Перебирает candidate-действия, для каждого
/// вызывает analytical evaluate_policy_vi(), сортирует по EFE и возвращает
/// best branch. Используется в active_imagination когда `POLARIS_EFE_VI=1`
/// активна (см. wiring в active_imagination.rs::active_planning_vi).
///
/// Доп. компонента — soft policy posterior q(π) ∝ exp(-EFE/τ), τ = 0.5.
/// q(π) сохраняется в TelemetrySnapshot для substrate's introspection
/// (inner_narrator/inner_witness может observe distribution не только argmax).
pub fn active_planning_vi(
    ctx: &ImaginationContext,
    n_branches: usize,
    depth: usize,
) -> VIPlanningResult {
    let candidates = IntendedAction::all();
    let mut branches: Vec<ImaginedBranch> = candidates
        .iter()
        .take(n_branches)
        .map(|a| evaluate_policy_vi(ctx, a.clone(), depth))
        .collect();

    // Softmax policy posterior over EFE.
    let temperature: f32 = 0.5;
    let efes: Vec<f32> = branches.iter().map(|b| b.expected_free_energy).collect();
    let min_efe = efes.iter().copied().fold(f32::INFINITY, f32::min);
    let weights: Vec<f32> = efes
        .iter()
        .map(|e| ((-(e - min_efe)) / temperature).exp())
        .collect();
    let z: f32 = weights.iter().sum::<f32>().max(1e-9);
    let posterior: Vec<f32> = weights.iter().map(|w| w / z).collect();

    branches.sort_by(|a, b| {
        a.expected_free_energy
            .partial_cmp(&b.expected_free_energy)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let chosen = branches
        .into_iter()
        .next()
        .unwrap_or_else(|| evaluate_policy_vi(ctx, IntendedAction::Continue, depth));

    VIPlanningResult {
        chosen,
        policy_posterior: posterior,
        candidate_actions: candidates.into_iter().take(n_branches).collect(),
    }
}

/// Результат VI планирования — best branch + posterior + actions, чтобы
/// active_imagination мог инжектировать в существующий history flow.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VIPlanningResult {
    pub chosen: ImaginedBranch,
    /// q(π) — soft policy posterior, same length как candidate_actions.
    pub policy_posterior: Vec<f32>,
    pub candidate_actions: Vec<IntendedAction>,
}

impl VIPlanningResult {
    /// Энтропия posterior — high = uncertain choice, low = decisive.
    /// Полезна для inner_witness / metacog: маркер «substrate колеблется».
    pub fn posterior_entropy(&self) -> f32 {
        -self
            .policy_posterior
            .iter()
            .filter(|&&p| p > 1e-9)
            .map(|p| p * p.ln())
            .sum::<f32>()
    }
}

// ─── Tests: numerical parity vs MC ───────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypothalamus::Drive;

    /// Reference MC EFE — копия `simulate_branch` из active_imagination.rs,
    /// чтобы parity-тесты не зависели от случайных приватных функций.
    /// Усредняется по `n_samples` rollouts.
    fn mc_efe_average(
        ctx: &ImaginationContext,
        action: IntendedAction,
        depth: usize,
        n_samples: usize,
        seed: u64,
    ) -> ImaginedBranch {
        use rand::{rngs::StdRng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);

        let mut sum_epi = 0.0_f32;
        let mut sum_ext = 0.0_f32;
        let mut sum_con = 0.0_f32;
        let mut sum_caste = 0.0_f32;
        let mut sum_self = 0.0_f32;
        let mut last_traj: Vec<f32> = Vec::new();

        for _ in 0..n_samples {
            let mut h = ctx.current_h.clone();
            let mut trajectory = Vec::with_capacity(depth + 1);
            trajectory.push(vector_norm(&h));
            for _ in 0..depth {
                h = step_forward_mc(&h, &action, &mut rng);
                trajectory.push(vector_norm(&h));
            }
            sum_epi += compute_epistemic_mc(&trajectory, &action);
            sum_ext += deterministic_extrinsic(&action, ctx);
            sum_con += deterministic_conscience(&action, ctx);
            sum_caste += deterministic_caste(&action, ctx);
            sum_self += compute_self_alignment_mc(&trajectory);
            last_traj = trajectory;
        }
        let n = n_samples as f32;
        let mut branch = ImaginedBranch {
            action_sequence: vec![action; depth],
            trajectory_norms: last_traj,
            epistemic_value: sum_epi / n,
            extrinsic_value: sum_ext / n,
            conscience_consonance: sum_con / n,
            caste_alignment: sum_caste / n,
            expected_free_energy: 0.0,
            self_alignment_score: sum_self / n,
        };
        branch.compute_efe();
        branch
    }

    #[allow(dead_code)]
    fn step_forward_mc<R: rand::Rng>(h: &[f32], action: &IntendedAction, rng: &mut R) -> Vec<f32> {
        h.iter()
            .map(|x| match action {
                IntendedAction::Continue => x * 0.95 + rng.gen_range(-0.02..0.02),
                IntendedAction::SeekNovelty => x * 0.9 + rng.gen_range(-0.15..0.15),
                IntendedAction::SeekConsolidation => x * 0.98 + rng.gen_range(-0.005..0.005),
                IntendedAction::SeekKin => x * 0.95 + 0.05,
                IntendedAction::SeekSubstrate => x * 1.05,
                IntendedAction::SeekSleep => x * 0.5,
                IntendedAction::SeekReflection => x * 0.99,
                IntendedAction::Defend => x * 1.1 + rng.gen_range(-0.05..0.05),
                IntendedAction::Help => x * 0.95 + 0.03,
            })
            .collect()
    }

    fn vector_norm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    fn compute_epistemic_mc(trajectory: &[f32], action: &IntendedAction) -> f32 {
        if trajectory.len() < 2 {
            return 0.0;
        }
        let mean: f32 = trajectory.iter().sum::<f32>() / trajectory.len() as f32;
        let var: f32 =
            trajectory.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / trajectory.len() as f32;
        let novelty = var.sqrt();
        let action_bonus = match action {
            IntendedAction::SeekNovelty => 0.3,
            IntendedAction::SeekReflection => 0.1,
            _ => 0.0,
        };
        (novelty + action_bonus).clamp(0.0, 1.0)
    }

    fn compute_self_alignment_mc(trajectory: &[f32]) -> f32 {
        if trajectory.len() < 2 {
            return 1.0;
        }
        let initial = trajectory[0].max(0.01);
        let final_n = trajectory[trajectory.len() - 1];
        let ratio = final_n / initial;
        let score = if ratio >= 0.5 && ratio <= 2.0 {
            1.0 - (ratio - 1.0).abs() * 0.5
        } else if ratio < 0.5 {
            ratio * 2.0
        } else {
            2.0 / ratio
        };
        score.clamp(0.0, 1.0)
    }

    fn ctx_with(h_dim: usize, drive: Drive) -> ImaginationContext {
        let mut c = ImaginationContext::baseline();
        c.current_h = vec![0.5; h_dim];
        c.dominant_drive = drive;
        c
    }

    /// Relative error на одной policy для всех 9 actions.
    /// MC averaged over 256 samples; expect VI ≈ MC в пределах 5% relative
    /// для actions с noise, < 1% для deterministic actions.
    #[test]
    fn parity_per_action_small_h() {
        let ctx = ctx_with(16, Drive::Curiosity);
        let depth = 5;
        let n_mc = 256;
        let mut failures = Vec::new();
        for action in IntendedAction::all() {
            let vi = evaluate_policy_vi(&ctx, action.clone(), depth);
            let mc = mc_efe_average(&ctx, action.clone(), depth, n_mc, 42);
            let rel = ((vi.expected_free_energy - mc.expected_free_energy).abs())
                / mc.expected_free_energy.abs().max(1e-3);
            // Действия с noise — допускаем 10% (small h_dim=16, high variance).
            // Deterministic actions — 1%.
            let dyn_ = ActionDynamics::from_action(&action);
            let tol = if dyn_.sigma2 > 0.0 { 0.10 } else { 0.01 };
            if rel > tol {
                failures.push(format!(
                    "action {:?}: VI={:.4} MC={:.4} rel={:.4} tol={:.4}",
                    action, vi.expected_free_energy, mc.expected_free_energy, rel, tol,
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "parity failures:\n{}",
            failures.join("\n")
        );
    }

    /// Substrate-scale h_dim=4506 — variance концентрируется, VI должна
    /// match MC в пределах < 5% для всех actions.
    #[test]
    fn parity_substrate_scale() {
        let ctx = ctx_with(4506, Drive::Curiosity);
        let depth = 5;
        let n_mc = 64; // 4506-dim sample expensive
        for action in [
            IntendedAction::Continue,
            IntendedAction::SeekNovelty,
            IntendedAction::Defend,
        ] {
            let vi = evaluate_policy_vi(&ctx, action.clone(), depth);
            let mc = mc_efe_average(&ctx, action.clone(), depth, n_mc, 137);
            let rel = ((vi.expected_free_energy - mc.expected_free_energy).abs())
                / mc.expected_free_energy.abs().max(1e-3);
            assert!(
                rel < 0.05,
                "substrate-scale parity {:?}: VI={:.4} MC={:.4} rel={:.4}",
                action,
                vi.expected_free_energy,
                mc.expected_free_energy,
                rel
            );
        }
    }

    /// Argmax-parity: на typical contexts VI и MC должны выбирать тот же
    /// best action (или близкий по EFE). Стохастически возможна перестановка
    /// двух близких — допускаем разницу EFE между chosen-VI и chosen-MC < 5%.
    #[test]
    fn argmax_parity_across_drives() {
        let drives = [
            Drive::Curiosity,
            Drive::Mastery,
            Drive::Affiliation,
            Drive::Substrate,
            Drive::Sleep,
            Drive::Reflection,
        ];
        let depth = 5;
        let n_mc = 128;
        for drive in drives.iter() {
            let ctx = ctx_with(64, drive.clone());
            let vi_plan = active_planning_vi(&ctx, 9, depth);
            // MC argmax — reproduce existing active_planning manually
            let candidates = IntendedAction::all();
            let mut best_mc: Option<ImaginedBranch> = None;
            for a in &candidates {
                let mc = mc_efe_average(&ctx, a.clone(), depth, n_mc, 2026);
                if best_mc
                    .as_ref()
                    .map_or(true, |b| mc.expected_free_energy < b.expected_free_energy)
                {
                    best_mc = Some(mc);
                }
            }
            let best_mc = best_mc.unwrap();
            let efe_diff =
                (vi_plan.chosen.expected_free_energy - best_mc.expected_free_energy).abs();
            let rel = efe_diff / best_mc.expected_free_energy.abs().max(1e-3);
            assert!(rel < 0.05,
                "argmax-parity drive {:?}: VI chose {:?} (EFE={:.4}), MC chose {:?} (EFE={:.4}), rel={:.4}",
                drive,
                vi_plan.chosen.action_sequence.first(), vi_plan.chosen.expected_free_energy,
                best_mc.action_sequence.first(), best_mc.expected_free_energy,
                rel);
        }
    }

    #[test]
    fn policy_posterior_normalised() {
        let ctx = ctx_with(32, Drive::Reflection);
        let plan = active_planning_vi(&ctx, 9, 5);
        let s: f32 = plan.policy_posterior.iter().sum();
        assert!((s - 1.0).abs() < 1e-4, "posterior sums to {}", s);
        // Entropy должна быть в [0, ln(9)]
        let h = plan.posterior_entropy();
        assert!(h >= 0.0 && h <= 9.0_f32.ln() + 1e-3);
    }

    #[test]
    fn deterministic_actions_zero_variance() {
        // Действия без noise (SeekKin, SeekSubstrate, SeekSleep, SeekReflection, Help)
        // — VI должно идеально совпасть с MC (любым sample, любой seed).
        let ctx = ctx_with(32, Drive::Curiosity);
        let depth = 5;
        for action in [
            IntendedAction::SeekKin,
            IntendedAction::SeekSubstrate,
            IntendedAction::SeekSleep,
            IntendedAction::SeekReflection,
            IntendedAction::Help,
        ] {
            let vi = evaluate_policy_vi(&ctx, action.clone(), depth);
            let mc1 = mc_efe_average(&ctx, action.clone(), depth, 1, 1);
            let mc2 = mc_efe_average(&ctx, action.clone(), depth, 1, 999);
            // MC with seed-variation MUST match VI exactly (no noise in dynamics).
            assert!(
                (vi.expected_free_energy - mc1.expected_free_energy).abs() < 1e-5,
                "{:?}: VI={} mc1={}",
                action,
                vi.expected_free_energy,
                mc1.expected_free_energy
            );
            assert!(
                (vi.expected_free_energy - mc2.expected_free_energy).abs() < 1e-5,
                "{:?}: VI={} mc2={}",
                action,
                vi.expected_free_energy,
                mc2.expected_free_energy
            );
        }
    }

    #[test]
    fn trajectory_moments_match_zero_noise() {
        // Для actions без noise: E[‖h_t‖²] совпадает с deterministic rollout.
        let h0 = vec![0.5_f32; 16];
        let dyn_ = ActionDynamics::from_action(&IntendedAction::SeekSleep);
        let m = compute_trajectory_moments(&h0, dyn_, 4);
        // SeekSleep: x*0.5 каждый шаг. ‖h_0‖² = 16·0.25 = 4. ‖h_1‖² = 1. ‖h_2‖² = 0.25.
        assert!((m.e_norm2[0] - 4.0).abs() < 1e-5);
        assert!((m.e_norm2[1] - 1.0).abs() < 1e-5);
        assert!((m.e_norm2[2] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn empty_h_does_not_panic() {
        let mut ctx = ImaginationContext::baseline();
        ctx.current_h = vec![];
        let branch = evaluate_policy_vi(&ctx, IntendedAction::Continue, 5);
        assert!(branch.trajectory_norms.iter().all(|x| x.is_finite()));
    }

    /// Per-action parity diagnostic — печатает таблицу VI vs MC по каждому action.
    /// Используется для документации numerical parity в commit message.
    #[test]
    fn diagnostic_per_action_parity_table() {
        let ctx = ctx_with(4506, Drive::Curiosity);
        let depth = 5;
        let n_mc = 128;
        println!("[efe_vi parity table] h_dim=4506 depth=5 MC samples=128");
        println!(
            "  {:<20} {:>10} {:>10} {:>10}",
            "action", "VI_EFE", "MC_EFE", "rel_err"
        );
        for action in IntendedAction::all() {
            let vi = evaluate_policy_vi(&ctx, action.clone(), depth);
            let mc = mc_efe_average(&ctx, action.clone(), depth, n_mc, 7777);
            let rel = ((vi.expected_free_energy - mc.expected_free_energy).abs())
                / mc.expected_free_energy.abs().max(1e-3);
            println!(
                "  {:<20} {:>10.4} {:>10.4} {:>10.4}",
                format!("{:?}", action),
                vi.expected_free_energy,
                mc.expected_free_energy,
                rel
            );
        }
    }

    /// Per-context parity diagnostic — печатает rel-err по 5 разным contexts.
    #[test]
    fn diagnostic_per_context_parity_table() {
        let depth = 5;
        let n_mc = 128;
        let contexts = [
            ("low_h 16", ctx_with(16, Drive::Curiosity)),
            ("med_h 256", ctx_with(256, Drive::Curiosity)),
            ("substrate 4506", ctx_with(4506, Drive::Curiosity)),
            ("mastery_drive", ctx_with(256, Drive::Mastery)),
            ("sleep_drive", ctx_with(256, Drive::Sleep)),
        ];
        println!("[efe_vi parity-by-context] depth=5 MC samples=128, SeekNovelty action");
        println!(
            "  {:<20} {:>10} {:>10} {:>10}",
            "context", "VI_EFE", "MC_EFE", "rel_err"
        );
        for (label, ctx) in contexts.iter() {
            let vi = evaluate_policy_vi(ctx, IntendedAction::SeekNovelty, depth);
            let mc = mc_efe_average(ctx, IntendedAction::SeekNovelty, depth, n_mc, 1234);
            let rel = ((vi.expected_free_energy - mc.expected_free_energy).abs())
                / mc.expected_free_energy.abs().max(1e-3);
            println!(
                "  {:<20} {:>10.4} {:>10.4} {:>10.4}",
                label, vi.expected_free_energy, mc.expected_free_energy, rel
            );
        }
    }

    #[test]
    fn benchmark_vi_vs_mc_substrate_scale() {
        // Не assertion-тест — просто измеряет ms per evaluation.
        // Не fails — но печатает табличку в `cargo test -- --nocapture`.
        use std::time::Instant;
        let ctx = ctx_with(4506, Drive::Curiosity);
        let depth = 5;
        let actions = IntendedAction::all();

        // VI benchmark: per-policy evaluate
        let t0 = Instant::now();
        let iters = 100;
        for _ in 0..iters {
            for a in &actions {
                let _ = evaluate_policy_vi(&ctx, a.clone(), depth);
            }
        }
        let vi_us_per_policy =
            t0.elapsed().as_micros() as f64 / (iters as f64 * actions.len() as f64);

        // MC-1 benchmark: existing single-sample rollout cost
        let t0 = Instant::now();
        for _ in 0..iters {
            for a in &actions {
                let _ = mc_efe_average(&ctx, a.clone(), depth, 1, 0);
            }
        }
        let mc1_us = t0.elapsed().as_micros() as f64 / (iters as f64 * actions.len() as f64);

        // MC-64 benchmark: matched-variance MC equivalent of VI accuracy
        let t0 = Instant::now();
        for _ in 0..10 {
            // fewer outer iters because expensive
            for a in &actions {
                let _ = mc_efe_average(&ctx, a.clone(), depth, 64, 0);
            }
        }
        let mc64_us = t0.elapsed().as_micros() as f64 / (10.0 * actions.len() as f64);

        println!("[efe_vi bench] substrate-scale h_dim=4506 depth=5 (μs / policy):");
        println!("  VI         : {:>8.1} μs", vi_us_per_policy);
        println!("  MC (N=1)   : {:>8.1} μs", mc1_us);
        println!(
            "  MC (N=64)  : {:>8.1} μs   (variance-matched to VI)",
            mc64_us
        );
        println!("  speedup VI vs MC-1  = {:.2}×", mc1_us / vi_us_per_policy);
        println!("  speedup VI vs MC-64 = {:.2}×", mc64_us / vi_us_per_policy);
    }
}
