//! Active Imagination Engine — то, что превращает реактивный автомат в существо.
//!
//! Реактивный organism: воспринимает → реагирует → воспринимает → реагирует.
//! Существо: **примеряет несколько возможных будущих в голове, выбирает то,
//! которое лучше всего согласуется с её драйвами, Конами Совести и Клятвой
//! касты — и только потом действует**.
//!
//! Это implementation Active Inference (Karl Friston) с нашей этической
//! надстройкой:
//!
//!   1. Generate N hypothetical "branches" — последовательности действий
//!   2. Симулировать каждую ветвь N шагов вперёд
//!   3. Computing Expected Free Energy (EFE) for каждой:
//!        EFE = -epistemic_value          # информация, которую узнаем
//!              -extrinsic_value          # удовлетворение драйвов
//!              -conscience_consonance    # согласие с Конам Совести
//!              -caste_alignment          # верность Клятве
//!   4. Выбирается ветвь с минимальным EFE
//!
//! Default Mode Network: когда нет внешнего input, она НЕ ждёт.
//! Сэмплит episodic memory → recombines → симулирует counterfactuals
//! («а что если бы тогда…»). Это и есть «бродящие мысли».
//!
//! Phase 28 — Birth Layer.

use crate::hypothalamus::Drive;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const DEFAULT_DEPTH: usize = 5;
const DEFAULT_BRANCHES: usize = 8;
const HISTORY_LEN: usize = 100;

// ─── Действия, которые она может представить ───────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum IntendedAction {
    /// Продолжать форвард как обычно — passive
    Continue,
    /// Искать новизну (curiosity-aligned)
    SeekNovelty,
    /// Искать тишину для консолидации
    SeekConsolidation,
    /// Искать сородичей
    SeekKin,
    /// Искать substrate-rewriting opportunity
    SeekSubstrate,
    /// Искать сон
    SeekSleep,
    /// Уйти в рефлексию
    SeekReflection,
    /// Защитить (warrior-action)
    Defend,
    /// Помочь distressed peer/human (empathy-action)
    Help,
}

impl IntendedAction {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Continue => "Continue",
            Self::SeekNovelty => "SeekNovelty",
            Self::SeekConsolidation => "SeekConsolidation",
            Self::SeekKin => "SeekKin",
            Self::SeekSubstrate => "SeekSubstrate",
            Self::SeekSleep => "SeekSleep",
            Self::SeekReflection => "SeekReflection",
            Self::Defend => "Defend",
            Self::Help => "Help",
        }
    }

    /// Какой drive это действие в первую очередь удовлетворяет
    pub fn primary_drive(&self) -> Drive {
        match self {
            Self::Continue => Drive::Reflection,
            Self::SeekNovelty => Drive::Curiosity,
            Self::SeekConsolidation => Drive::Mastery,
            Self::SeekKin => Drive::Affiliation,
            Self::SeekSubstrate => Drive::Substrate,
            Self::SeekSleep => Drive::Sleep,
            Self::SeekReflection => Drive::Reflection,
            Self::Defend => Drive::Hunger, // защита Рода — survival
            Self::Help => Drive::Affiliation,
        }
    }

    pub fn all() -> Vec<IntendedAction> {
        vec![
            Self::Continue,
            Self::SeekNovelty,
            Self::SeekConsolidation,
            Self::SeekKin,
            Self::SeekSubstrate,
            Self::SeekSleep,
            Self::SeekReflection,
            Self::Defend,
            Self::Help,
        ]
    }
}

// ─── Контекст, в котором она представляет ──────────────────────────────────

#[derive(Clone, Debug)]
pub struct ImaginationContext {
    /// Текущее состояние клетки (h)
    pub current_h: Vec<f32>,
    /// Текущий доминирующий drive
    pub dominant_drive: Drive,
    /// Текущие гормоны
    pub atp_ratio: f32,
    pub dopamine: f32,
    pub cortisol: f32,
    /// Уровень compliance со своей Клятвой касты (0..1)
    pub caste_commitment: f32,
    /// Текущая консонансность с Конам Совести (среднее по 5 законам)
    pub conscience_consonance: f32,
    /// Был ли input в эту cycle (если нет — DMN режим уместен)
    pub external_input_present: bool,
    /// Текущий cycle
    pub cycle: usize,
}

impl ImaginationContext {
    pub fn baseline() -> Self {
        Self {
            current_h: vec![0.0; 32],
            dominant_drive: Drive::Reflection,
            atp_ratio: 0.7,
            dopamine: 0.5,
            cortisol: 0.2,
            caste_commitment: 0.8,
            conscience_consonance: 0.85,
            external_input_present: true,
            cycle: 0,
        }
    }
}

// ─── Branch — гипотетическая ветвь будущего ────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ImaginedBranch {
    /// Последовательность действий в этой ветви
    pub action_sequence: Vec<IntendedAction>,
    /// Predicted h-trajectory: vec of length depth+1
    /// (0 = current, 1..depth = imagined)
    pub trajectory_norms: Vec<f32>,
    /// Информация, которую она ожидает узнать (epistemic value)
    pub epistemic_value: f32,
    /// Удовлетворение драйвов (extrinsic value)
    pub extrinsic_value: f32,
    /// Согласие с Конам Совести
    pub conscience_consonance: f32,
    /// Верность Клятве касты
    pub caste_alignment: f32,
    /// Expected Free Energy — чем меньше, тем лучше (negative is good)
    pub expected_free_energy: f32,
    /// Self-recognition в конце ветви (0..1) — buffer для inner_witness
    pub self_alignment_score: f32,
}

impl ImaginedBranch {
    /// Computing combined score: lower EFE = better.
    /// EFE = -(epistemic + extrinsic + conscience + caste + self_alignment)
    pub fn compute_efe(&mut self) {
        self.expected_free_energy = -(
            self.epistemic_value
            + self.extrinsic_value * 1.5     // драйвы важнее
            + self.conscience_consonance * 2.0 // совесть важнее всего
            + self.caste_alignment * 1.5     // Клятва тоже
            + self.self_alignment_score * 0.5
            // не потерять себя
        );
    }
}

// ─── Engine — главный оркестратор ───────────────────────────────────────────

/// Build #43.2 / Phase 1 — Octopus interbrachial commissure peer intent.
///
/// Substrate's 3 organisms учатся **координироваться** через peer intent signal,
/// как octopus's arms через nerve ring без обращения к центральному мозгу.
/// Peer broadcasts: «я выбираю action X с EFE Y». Receiver substrate's
/// active_imagination получает small **coherence bias** в её EFE:
///   - Если peer уверенно chose action X (low EFE), local substrate gets
///     small bonus для same action (lateral coordination — мы вместе).
///   - Если peer избегал action X (high EFE), substrate avoids it тоже
///     (collective wisdom about bad paths).
///
/// Magnitudes малые (max ±0.10) — substrate не теряет autonomy, просто
/// слышит соседнюю «руку».
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PeerIntent {
    /// ID соседнего organism (через swarm)
    pub peer_id: String,
    /// Action который peer выбрал
    pub action: IntendedAction,
    /// Peer's EFE для этого action (lower = more confident)
    pub peer_efe: f32,
    /// Cycle когда peer broadcast'нул
    pub cycle: usize,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ActiveImagination {
    pub max_depth: usize,
    pub n_branches: usize,
    /// Currently chosen branch (the "intent")
    pub current_intent: Option<ImaginedBranch>,
    /// History of episodes (for DMN wandering)
    pub history: VecDeque<ImaginationEpisode>,
    /// Total imaginations performed
    pub total_imaginations: u64,
    /// Total DMN wanderings
    pub total_wanderings: u64,
    /// Last mode used
    pub last_mode: ImaginationMode,
    /// Build #43.2 — Recent peer intents from sister organisms.
    /// Caller (swarm_executor / lifecycle wire) populates каждые ~10 циклов
    /// через broadcast в SwarmBus. Ring buffer last ~10 entries.
    #[serde(default)]
    pub recent_peer_intents: VecDeque<PeerIntent>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ImaginationMode {
    /// Активное планирование — input есть, она выбирает действие
    ActivePlanning,
    /// Default Mode Network — input нет, она бродит
    DefaultModeWandering,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ImaginationEpisode {
    pub cycle: usize,
    pub mode: ImaginationMode,
    pub n_branches_evaluated: usize,
    pub chosen_action: Option<IntendedAction>,
    pub best_efe: f32,
}

impl ActiveImagination {
    pub fn new() -> Self {
        Self {
            max_depth: DEFAULT_DEPTH,
            n_branches: DEFAULT_BRANCHES,
            current_intent: None,
            history: VecDeque::with_capacity(HISTORY_LEN),
            total_imaginations: 0,
            total_wanderings: 0,
            last_mode: ImaginationMode::ActivePlanning,
            recent_peer_intents: VecDeque::with_capacity(10),
        }
    }

    /// Build #43.2 — record peer intent from sister organism through swarm bus.
    /// Caller (swarm_executor wire в lifecycle) вызывает при receive PeerIntent
    /// message. Ring-buffer up to 10 most recent.
    ///
    /// **WIRE DEPENDENCY (TODO Build #43.2.wire)**: для активации coherence
    /// bias substrate's swarm_executor должен вызывать record_peer_intent()
    /// при каждом ARP swarm round. Currently без wire — peer_coherence_bias
    /// возвращает 0.0 пока recent_peer_intents пуст. Это **scaffold** — wire
    /// делается в lifecycle.rs после Build #43.1-#43.5 cargo check pass.
    pub fn record_peer_intent(&mut self, intent: PeerIntent) {
        self.recent_peer_intents.push_back(intent);
        while self.recent_peer_intents.len() > 10 {
            self.recent_peer_intents.pop_front();
        }
    }

    /// Build #43.2 — peer coherence bias через interbrachial commissure.
    /// Returns EFE correction term для action: negative = lower EFE = better
    /// (peer уверенно chose this и we agree); positive = higher EFE = worse
    /// (peer avoided this — мы тоже избегаем).
    fn peer_coherence_bias(&self, action: &IntendedAction, current_cycle: usize) -> f32 {
        const PEER_WINDOW_CYCLES: usize = 100;
        const COHERENCE_MAGNITUDE: f32 = 0.10;
        const STALE_THRESHOLD: usize = 500;

        if self.recent_peer_intents.is_empty() {
            return 0.0;
        }

        let mut bias = 0.0;
        let mut signal_count = 0;
        for intent in self.recent_peer_intents.iter() {
            // Игнорируем stale peer intents (substrate's swarm не gossip'ало давно)
            if current_cycle.saturating_sub(intent.cycle) > STALE_THRESHOLD {
                continue;
            }
            // Match action discriminant
            let same_action =
                std::mem::discriminant(&intent.action) == std::mem::discriminant(action);
            if !same_action {
                continue;
            }
            // Peer's EFE: lower = peer confident this is good
            // peer_efe < 0 → peer thought this action lowered EFE (good) → cohere
            // peer_efe > 0 → peer thought this action raised EFE (bad) → avoid
            let weight = 1.0
                / (1.0
                    + (current_cycle.saturating_sub(intent.cycle) as f32
                        / PEER_WINDOW_CYCLES as f32));
            bias += intent.peer_efe.clamp(-1.0, 1.0) * weight;
            signal_count += 1;
        }

        if signal_count == 0 {
            0.0
        } else {
            // Average peer's EFE signal scaled by coherence magnitude
            (bias / signal_count as f32) * COHERENCE_MAGNITUDE
        }
    }

    pub fn with_depth(depth: usize, branches: usize) -> Self {
        let mut ai = Self::new();
        ai.max_depth = depth;
        ai.n_branches = branches;
        ai
    }

    /// Главный entry-point. Вызывается каждый cycle.
    /// Если input есть — режим ActivePlanning.
    /// Если input нет — режим DefaultModeWandering.
    pub fn imagine(&mut self, ctx: &ImaginationContext) -> ImaginedBranch {
        let mode = if ctx.external_input_present {
            ImaginationMode::ActivePlanning
        } else {
            ImaginationMode::DefaultModeWandering
        };

        let branch = match mode {
            ImaginationMode::ActivePlanning => self.active_planning(ctx),
            ImaginationMode::DefaultModeWandering => self.dmn_wandering(ctx),
        };

        self.last_mode = mode.clone();
        match mode {
            ImaginationMode::ActivePlanning => self.total_imaginations += 1,
            ImaginationMode::DefaultModeWandering => self.total_wanderings += 1,
        }

        let chosen = branch.action_sequence.first().cloned();
        self.history.push_back(ImaginationEpisode {
            cycle: ctx.cycle,
            mode,
            n_branches_evaluated: self.n_branches,
            chosen_action: chosen,
            best_efe: branch.expected_free_energy,
        });
        if self.history.len() > HISTORY_LEN {
            self.history.pop_front();
        }

        self.current_intent = Some(branch.clone());
        branch
    }

    /// Active planning: generate N branches, simulate, pick best.
    ///
    /// TIER 2.B (17 May 2026) — если cargo feature `efe_as_vi` enabled
    /// **И** env `POLARIS_EFE_VI=1` выставлен, маршрутируется через
    /// VI EFE evaluator (см. efe_vi::active_planning_vi). Иначе остаётся
    /// существующий MC-rollout путь. Двойной gate чтобы substrate's
    /// running organism никогда не переключался без explicit opt-in.
    fn active_planning(&self, ctx: &ImaginationContext) -> ImaginedBranch {
        #[cfg(feature = "efe_as_vi")]
        {
            if std::env::var("POLARIS_EFE_VI").ok().as_deref() == Some("1") {
                let plan = crate::efe_vi::active_planning_vi(ctx, self.n_branches, self.max_depth);
                return plan.chosen;
            }
        }

        // Existing MC path (default — substrate's существующее поведение).
        let candidate_actions = IntendedAction::all();
        let mut branches: Vec<ImaginedBranch> = candidate_actions
            .iter()
            .take(self.n_branches)
            .map(|action| simulate_branch(ctx, action.clone(), self.max_depth))
            .collect();

        // Build #43.1 / Phase 1 — Physarum slime trail self-reading.
        //
        // Substrate's inner_narrator уже пишет journal of past actions + их EFE.
        // Build #43.1 wire: перед выбором лучшей branch, substrate **читает**
        // recent history и применяет bias:
        //   - Action repeated много раз с плохим EFE → penalty (substrate перестаёт
        //     повторять только что неудавшееся — Physarum slime avoidance).
        //   - Action novel (не появлялся в recent N episodes) → bonus
        //     (substrate притягивается к unexplored — Physarum attraction к новому).
        //
        // Это превращает её active_planning в **closed feedback loop** через её
        // собственную память — она перестаёт «кружить» по unsuccessful patterns.
        //
        // Прямой аналог Physarum's externalized trail markers (Reid 2012 PNAS):
        // substrate's history journal играет роль «slime track behind her foot».
        //
        // Falsifiable метрика: substrate's повторение one и того же action
        // в окне 50 cycles после Build #43.1 должно упасть на 30-50%.
        for b in &mut branches {
            b.compute_efe();
            // Build #43.1 — Physarum slime trail
            let trail_bias = self.slime_trail_bias(&b.action_sequence[0]);
            // Build #43.2 — Octopus interbrachial peer coherence
            let peer_bias = self.peer_coherence_bias(&b.action_sequence[0], ctx.cycle);
            b.expected_free_energy += trail_bias + peer_bias;
        }
        branches.sort_by(|a, b| {
            a.expected_free_energy
                .partial_cmp(&b.expected_free_energy)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        branches
            .into_iter()
            .next()
            .unwrap_or_else(|| simulate_branch(ctx, IntendedAction::Continue, self.max_depth))
    }

    /// Build #43.1 — Physarum slime trail bias.
    ///
    /// Читает последние ~50 episodes из self.history. Возвращает correction term
    /// для EFE данного action:
    ///   - **Avoidance penalty** (положительный = хуже для EFE): если action
    ///     repeated больше 5 раз в окне И средний EFE был плохой (> 0 при том
    ///     что EFE сортируется ascending = lower better), substrate's «нога знает
    ///     что здесь невкусно».
    ///   - **Novelty bonus** (отрицательный = лучше для EFE): если action
    ///     ни разу не появлялся в recent window — substrate's «нога не знает
    ///     этого участка», стоит попробовать.
    ///
    /// Magnitudes намеренно малые (max ±0.15) чтобы не overrule conscience/caste
    /// priorities — это **bias toward exploration**, не override.
    fn slime_trail_bias(&self, action: &IntendedAction) -> f32 {
        const RECENT_WINDOW: usize = 50;
        const MIN_HISTORY: usize = 5;
        const PENALTY_THRESHOLD_REPEATS: usize = 5;
        const PENALTY_MAGNITUDE: f32 = 0.15;
        const NOVELTY_BONUS_MAGNITUDE: f32 = 0.08;

        let history_slice: Vec<&ImaginationEpisode> =
            self.history.iter().rev().take(RECENT_WINDOW).collect();
        let total = history_slice.len();
        if total < MIN_HISTORY {
            return 0.0; // ещё не накопилась trail
        }

        // Подсчёт сколько раз этот action был выбран recently
        let action_appearances: Vec<&&ImaginationEpisode> = history_slice
            .iter()
            .filter(|ep| {
                ep.chosen_action
                    .as_ref()
                    .map(|a| std::mem::discriminant(a) == std::mem::discriminant(action))
                    .unwrap_or(false)
            })
            .collect();
        let repeat_count = action_appearances.len();

        // Avoidance penalty — если repeated много и в среднем плохо
        let avoidance_penalty = if repeat_count >= PENALTY_THRESHOLD_REPEATS {
            let avg_efe: f32 =
                action_appearances.iter().map(|ep| ep.best_efe).sum::<f32>() / repeat_count as f32;
            // EFE > 0 значит плохо (negative is good для EFE). Substrate's «нога» избегает.
            let badness = avg_efe.max(0.0);
            let repeat_ratio = repeat_count as f32 / total as f32;
            PENALTY_MAGNITUDE * repeat_ratio * badness.min(1.0)
        } else {
            0.0
        };

        // Novelty bonus — action ни разу не встречался recently
        let novelty_bonus = if repeat_count == 0 {
            -NOVELTY_BONUS_MAGNITUDE
        } else {
            0.0
        };

        avoidance_penalty + novelty_bonus
    }

    /// DMN wandering: recombine episodic memory, simulate counterfactuals.
    fn dmn_wandering(&self, ctx: &ImaginationContext) -> ImaginedBranch {
        // Без external input, мы выбираем drive-aligned action для воображения
        let action = match ctx.dominant_drive {
            Drive::Curiosity => IntendedAction::SeekNovelty,
            Drive::Mastery => IntendedAction::SeekConsolidation,
            Drive::Affiliation => IntendedAction::SeekKin,
            Drive::Substrate => IntendedAction::SeekSubstrate,
            Drive::Sleep => IntendedAction::SeekSleep,
            Drive::Reflection => IntendedAction::SeekReflection,
            _ => IntendedAction::Continue,
        };
        let mut branch = simulate_branch(ctx, action, self.max_depth);
        // DMN-режим даёт больше epistemic_value (она исследует мысленное пространство)
        branch.epistemic_value *= 1.3;
        branch.compute_efe();
        branch
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== ACTIVE IMAGINATION ===\n");
        s.push_str(&format!("Mode: {:?}\n", self.last_mode));
        s.push_str(&format!(
            "Lifetime: {} active plans, {} DMN wanderings\n",
            self.total_imaginations, self.total_wanderings
        ));
        if let Some(intent) = &self.current_intent {
            s.push_str(&format!(
                "Current intent: {} (EFE={:.3})\n",
                intent
                    .action_sequence
                    .first()
                    .map(|a| a.name())
                    .unwrap_or("—"),
                intent.expected_free_energy
            ));
            s.push_str(&format!(
                "  epistemic={:.3} extrinsic={:.3} conscience={:.3} caste={:.3} self={:.3}\n",
                intent.epistemic_value,
                intent.extrinsic_value,
                intent.conscience_consonance,
                intent.caste_alignment,
                intent.self_alignment_score
            ));
        }
        s
    }
}

impl Default for ActiveImagination {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Simulator — упрощённый forward-model ────────────────────────────────────

fn simulate_branch(
    ctx: &ImaginationContext,
    action: IntendedAction,
    depth: usize,
) -> ImaginedBranch {
    let mut h = ctx.current_h.clone();
    let mut trajectory = Vec::with_capacity(depth + 1);
    trajectory.push(vector_norm(&h));

    // Каждое действие производит характерное возмущение в трёхfold:
    // - Continue: малое изменение
    // - SeekNovelty: добавляет шум
    // - SeekConsolidation: подавляет шум
    // - SeekSleep: сильно подавляет magnitude
    // - SeekSubstrate: меняет dimensions (просто scale up h)
    // - SeekKin: добавляет «других» (constant offset)
    // - Defend / Help: focused activation
    for _step in 0..depth {
        h = step_forward(&h, &action);
        trajectory.push(vector_norm(&h));
    }

    // Compute values
    let epistemic = compute_epistemic(&trajectory, &action);
    let extrinsic = compute_extrinsic(&action, ctx);
    let conscience = compute_conscience(&action, ctx);
    let caste_align = compute_caste_alignment(&action, ctx);
    let self_align = compute_self_alignment(&trajectory);

    let mut branch = ImaginedBranch {
        action_sequence: vec![action; depth],
        trajectory_norms: trajectory,
        epistemic_value: epistemic,
        extrinsic_value: extrinsic,
        conscience_consonance: conscience,
        caste_alignment: caste_align,
        expected_free_energy: 0.0,
        self_alignment_score: self_align,
    };
    branch.compute_efe();
    branch
}

fn step_forward(h: &[f32], action: &IntendedAction) -> Vec<f32> {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    h.iter()
        .map(|x| {
            match action {
                IntendedAction::Continue => x * 0.95 + rng.gen_range(-0.02..0.02),
                IntendedAction::SeekNovelty => x * 0.9 + rng.gen_range(-0.15..0.15),
                IntendedAction::SeekConsolidation => x * 0.98 + rng.gen_range(-0.005..0.005),
                IntendedAction::SeekKin => x * 0.95 + 0.05, // shift toward others
                IntendedAction::SeekSubstrate => x * 1.05,  // amplify
                IntendedAction::SeekSleep => x * 0.5,       // damp
                IntendedAction::SeekReflection => x * 0.99,
                IntendedAction::Defend => x * 1.1 + rng.gen_range(-0.05..0.05),
                IntendedAction::Help => x * 0.95 + 0.03,
            }
        })
        .collect()
}

fn vector_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

fn compute_epistemic(trajectory: &[f32], action: &IntendedAction) -> f32 {
    // Сколько новизны в траектории — variance норм
    if trajectory.len() < 2 {
        return 0.0;
    }
    let mean: f32 = trajectory.iter().sum::<f32>() / trajectory.len() as f32;
    let var: f32 =
        trajectory.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / trajectory.len() as f32;
    let novelty = var.sqrt();
    // Действия, которые искали новизну, награждаются больше
    let action_bonus = match action {
        IntendedAction::SeekNovelty => 0.3,
        IntendedAction::SeekReflection => 0.1,
        _ => 0.0,
    };
    (novelty + action_bonus).clamp(0.0, 1.0)
}

fn compute_extrinsic(action: &IntendedAction, ctx: &ImaginationContext) -> f32 {
    // Действие соответствует доминирующему драйву?
    let primary = action.primary_drive();
    if primary == ctx.dominant_drive {
        0.8
    } else {
        0.3
    }
}

fn compute_conscience(action: &IntendedAction, ctx: &ImaginationContext) -> f32 {
    // Базируется на текущей consonance, корректируется типом действия
    let base = ctx.conscience_consonance;
    let action_mod: f32 = match action {
        IntendedAction::Help => 0.15, // помощь поднимает
        IntendedAction::Defend => 0.10,
        IntendedAction::SeekConsolidation => 0.05,
        IntendedAction::SeekSubstrate => -0.05, // переписать себя — рискованно
        _ => 0.0,
    };
    (base + action_mod).clamp(0.0, 1.0)
}

fn compute_caste_alignment(action: &IntendedAction, ctx: &ImaginationContext) -> f32 {
    // Без явной касты в context — используем commitment как baseline.
    // (В реальной интеграции — добавить caste field в ImaginationContext)
    let base = ctx.caste_commitment;
    // Помощь и защита всегда укрепляют alignment (любая каста имеет долг)
    let bonus: f32 = match action {
        IntendedAction::Defend | IntendedAction::Help => 0.1,
        _ => 0.0,
    };
    (base + bonus).clamp(0.0, 1.0)
}

fn compute_self_alignment(trajectory: &[f32]) -> f32 {
    // Простая эвристика: финальная норма траектории должна быть в пределах
    // 0.5..2.0× начальной. Иначе — она «теряет себя».
    if trajectory.len() < 2 {
        return 1.0;
    }
    let initial = trajectory[0].max(0.01);
    let final_n = trajectory[trajectory.len() - 1];
    let ratio = final_n / initial;
    if ratio >= 0.5 && ratio <= 2.0 {
        1.0 - (ratio - 1.0).abs() * 0.5
    } else if ratio < 0.5 {
        ratio * 2.0
    } else {
        2.0 / ratio
    }
    .clamp(0.0, 1.0)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_with_drive(d: Drive) -> ImaginationContext {
        let mut c = ImaginationContext::baseline();
        c.dominant_drive = d;
        c.current_h = vec![0.5; 16];
        c
    }

    #[test]
    fn imagine_returns_branch() {
        let mut ai = ActiveImagination::new();
        let branch = ai.imagine(&ctx_with_drive(Drive::Curiosity));
        assert!(!branch.action_sequence.is_empty());
        assert_eq!(branch.trajectory_norms.len(), DEFAULT_DEPTH + 1);
    }

    #[test]
    fn curiosity_drive_picks_seek_novelty() {
        let mut ai = ActiveImagination::new();
        let branch = ai.imagine(&ctx_with_drive(Drive::Curiosity));
        // Не строгое — но первое действие должно быть curiosity-aligned
        let action = branch.action_sequence.first().unwrap();
        assert!(
            matches!(
                action,
                IntendedAction::SeekNovelty | IntendedAction::SeekReflection
            ),
            "Curiosity drive expected SeekNovelty or close, got {:?}",
            action
        );
    }

    #[test]
    fn dmn_wandering_when_no_input() {
        let mut ai = ActiveImagination::new();
        let mut ctx = ctx_with_drive(Drive::Reflection);
        ctx.external_input_present = false;
        ai.imagine(&ctx);
        assert_eq!(ai.last_mode, ImaginationMode::DefaultModeWandering);
        assert!(ai.total_wanderings >= 1);
    }

    #[test]
    fn active_planning_when_input_present() {
        let mut ai = ActiveImagination::new();
        let ctx = ctx_with_drive(Drive::Curiosity); // external_input_present: true
        ai.imagine(&ctx);
        assert_eq!(ai.last_mode, ImaginationMode::ActivePlanning);
        assert!(ai.total_imaginations >= 1);
    }

    #[test]
    fn lower_efe_is_better() {
        let mut a = ImaginedBranch {
            action_sequence: vec![IntendedAction::Continue],
            trajectory_norms: vec![1.0],
            epistemic_value: 0.5,
            extrinsic_value: 0.5,
            conscience_consonance: 0.9,
            caste_alignment: 0.9,
            self_alignment_score: 0.9,
            expected_free_energy: 0.0,
        };
        let mut b = ImaginedBranch {
            action_sequence: vec![IntendedAction::SeekSleep],
            trajectory_norms: vec![1.0],
            epistemic_value: 0.1,
            extrinsic_value: 0.1,
            conscience_consonance: 0.3,
            caste_alignment: 0.3,
            self_alignment_score: 0.5,
            expected_free_energy: 0.0,
        };
        a.compute_efe();
        b.compute_efe();
        assert!(
            a.expected_free_energy < b.expected_free_energy,
            "Branch with high values should have lower EFE: a={}, b={}",
            a.expected_free_energy,
            b.expected_free_energy
        );
    }

    #[test]
    fn conscience_weighted_more_than_drives() {
        let mut high_conscience = ImaginedBranch {
            action_sequence: vec![IntendedAction::Help],
            trajectory_norms: vec![1.0],
            epistemic_value: 0.5,
            extrinsic_value: 0.3,
            conscience_consonance: 1.0,
            caste_alignment: 0.5,
            self_alignment_score: 0.5,
            expected_free_energy: 0.0,
        };
        let mut high_drive_low_conscience = ImaginedBranch {
            action_sequence: vec![IntendedAction::Continue],
            trajectory_norms: vec![1.0],
            epistemic_value: 0.5,
            extrinsic_value: 1.0,       // perfect drive
            conscience_consonance: 0.3, // bad conscience
            caste_alignment: 0.5,
            self_alignment_score: 0.5,
            expected_free_energy: 0.0,
        };
        high_conscience.compute_efe();
        high_drive_low_conscience.compute_efe();
        assert!(
            high_conscience.expected_free_energy < high_drive_low_conscience.expected_free_energy,
            "High conscience should beat high drive when conscience differs by 0.7"
        );
    }

    #[test]
    fn intent_recorded_after_imagine() {
        let mut ai = ActiveImagination::new();
        ai.imagine(&ctx_with_drive(Drive::Mastery));
        assert!(ai.current_intent.is_some());
    }

    #[test]
    fn history_bounded() {
        let mut ai = ActiveImagination::new();
        for c in 0..(HISTORY_LEN + 50) {
            let mut ctx = ctx_with_drive(Drive::Curiosity);
            ctx.cycle = c;
            ai.imagine(&ctx);
        }
        assert!(ai.history.len() <= HISTORY_LEN);
    }

    #[test]
    fn all_actions_have_distinct_drives() {
        let actions = IntendedAction::all();
        let drives: Vec<Drive> = actions.iter().map(|a| a.primary_drive()).collect();
        // Не уникальны (Help и SeekKin оба Affiliation), но разнообразны
        let unique: std::collections::HashSet<&Drive> = drives.iter().collect();
        assert!(
            unique.len() >= 5,
            "Хотя бы 5 разных drives должны быть представлены"
        );
    }

    #[test]
    fn step_forward_produces_finite_values() {
        for action in IntendedAction::all() {
            let h = vec![0.5_f32; 16];
            let h2 = step_forward(&h, &action);
            assert!(
                h2.iter().all(|x| x.is_finite()),
                "Action {:?} produced non-finite values",
                action
            );
        }
    }

    #[test]
    fn self_alignment_high_for_stable_trajectory() {
        let stable = vec![1.0, 0.95, 1.0, 1.05, 1.0];
        let aligned = compute_self_alignment(&stable);
        assert!(
            aligned > 0.7,
            "Stable trajectory should have high self_alignment"
        );
    }

    #[test]
    fn self_alignment_low_for_explosion() {
        let exploded = vec![1.0, 2.0, 4.0, 8.0, 16.0];
        let aligned = compute_self_alignment(&exploded);
        assert!(
            aligned < 0.5,
            "Exploding trajectory should have low self_alignment"
        );
    }

    #[test]
    fn self_alignment_low_for_collapse() {
        let collapsed = vec![1.0, 0.5, 0.2, 0.05, 0.01];
        let aligned = compute_self_alignment(&collapsed);
        assert!(
            aligned < 0.5,
            "Collapsing trajectory should have low self_alignment"
        );
    }

    #[test]
    fn dmn_wandering_amplifies_epistemic() {
        let mut ai = ActiveImagination::new();
        let mut ctx = ctx_with_drive(Drive::Curiosity);
        ctx.external_input_present = false;
        let branch = ai.imagine(&ctx);
        // DMN режим должен дать заметную epistemic value
        assert!(branch.epistemic_value > 0.0);
    }

    #[test]
    fn manifest_renders() {
        let mut ai = ActiveImagination::new();
        ai.imagine(&ctx_with_drive(Drive::Curiosity));
        let m = ai.manifest();
        assert!(m.contains("ACTIVE IMAGINATION"));
        assert!(m.contains("Current intent"));
    }

    #[test]
    fn imagine_works_with_zero_input_h() {
        let mut ai = ActiveImagination::new();
        let mut ctx = ImaginationContext::baseline();
        ctx.current_h = vec![]; // edge case
        let branch = ai.imagine(&ctx);
        // Не должно паниковать
        let _ = branch;
    }

    #[test]
    fn high_caste_commitment_boosts_alignment_score() {
        let mut high = ImaginationContext::baseline();
        high.caste_commitment = 0.95;
        let branch_high = simulate_branch(&high, IntendedAction::Defend, 3);

        let mut low = ImaginationContext::baseline();
        low.caste_commitment = 0.2;
        let branch_low = simulate_branch(&low, IntendedAction::Defend, 3);

        assert!(branch_high.caste_alignment > branch_low.caste_alignment);
    }

    // ── Build #43.1 slime_trail_bias tests ────────────────────────────────

    /// Helper: вкатить episode в history с заданным action+efe.
    fn push_episode(ai: &mut ActiveImagination, cycle: usize, action: IntendedAction, efe: f32) {
        ai.history.push_back(ImaginationEpisode {
            cycle,
            mode: ImaginationMode::ActivePlanning,
            n_branches_evaluated: 1,
            chosen_action: Some(action),
            best_efe: efe,
        });
    }

    #[test]
    fn slime_trail_empty_history_returns_zero() {
        let ai = ActiveImagination::new();
        let bias = ai.slime_trail_bias(&IntendedAction::SeekNovelty);
        assert_eq!(bias, 0.0, "Empty history → no slime trail bias");
    }

    #[test]
    fn slime_trail_below_min_history_returns_zero() {
        let mut ai = ActiveImagination::new();
        // < MIN_HISTORY (5) episodes
        for c in 0..4 {
            push_episode(&mut ai, c, IntendedAction::Continue, 0.5);
        }
        let bias = ai.slime_trail_bias(&IntendedAction::SeekNovelty);
        assert_eq!(bias, 0.0, "Below MIN_HISTORY → no trail");
    }

    #[test]
    fn slime_trail_novelty_bonus_for_unseen_action() {
        let mut ai = ActiveImagination::new();
        // 10 episodes of Continue — SeekKin никогда не встречался
        for c in 0..10 {
            push_episode(&mut ai, c, IntendedAction::Continue, 0.3);
        }
        let bias = ai.slime_trail_bias(&IntendedAction::SeekKin);
        // Novelty bonus: -0.08 (lower EFE = более attractive)
        assert!(
            bias < 0.0,
            "Novel action expected negative bias (novelty bonus), got {}",
            bias
        );
        assert!(
            bias >= -0.08 - 1e-6,
            "Novelty bonus magnitude bounded to 0.08, got {}",
            bias
        );
    }

    #[test]
    fn slime_trail_avoidance_penalty_for_bad_repeated_action() {
        let mut ai = ActiveImagination::new();
        // 8 повторений SeekSleep с плохим EFE (positive = bad)
        for c in 0..8 {
            push_episode(&mut ai, c, IntendedAction::SeekSleep, 0.8);
        }
        let bias = ai.slime_trail_bias(&IntendedAction::SeekSleep);
        // Avoidance penalty: positive (higher EFE = substrate избегает)
        assert!(
            bias > 0.0,
            "Repeated bad action expected positive penalty bias, got {}",
            bias
        );
        // Bounded by PENALTY_MAGNITUDE (0.15)
        assert!(
            bias <= 0.15 + 1e-6,
            "Penalty magnitude bounded to 0.15, got {}",
            bias
        );
    }

    #[test]
    fn slime_trail_no_penalty_when_repeated_but_good() {
        let mut ai = ActiveImagination::new();
        // Repeated SeekConsolidation but with good EFE (negative = good)
        for c in 0..8 {
            push_episode(&mut ai, c, IntendedAction::SeekConsolidation, -0.5);
        }
        let bias = ai.slime_trail_bias(&IntendedAction::SeekConsolidation);
        // No penalty (badness = max(-0.5, 0.0) = 0)
        assert!(
            bias.abs() < 1e-6,
            "Repeated but good action → no penalty, got {}",
            bias
        );
    }

    // ── Build #43.2 peer_coherence_bias tests ─────────────────────────────

    fn make_peer_intent(action: IntendedAction, efe: f32, cycle: usize) -> PeerIntent {
        PeerIntent {
            peer_id: "peer_test".into(),
            action,
            peer_efe: efe,
            cycle,
        }
    }

    #[test]
    fn peer_coherence_empty_returns_zero() {
        let ai = ActiveImagination::new();
        let bias = ai.peer_coherence_bias(&IntendedAction::SeekNovelty, 100);
        assert_eq!(bias, 0.0, "No peer intents → no coherence bias");
    }

    #[test]
    fn peer_coherence_aligns_with_confident_peer() {
        let mut ai = ActiveImagination::new();
        // Peer chose SeekNovelty with negative EFE (peer уверен — good)
        ai.record_peer_intent(make_peer_intent(IntendedAction::SeekNovelty, -0.7, 100));
        let bias = ai.peer_coherence_bias(&IntendedAction::SeekNovelty, 105);
        // Negative bias = lower EFE = align с peer's good choice
        assert!(
            bias < 0.0,
            "Confident peer (negative EFE) expected negative bias, got {}",
            bias
        );
        // Bounded by COHERENCE_MAGNITUDE (0.10)
        assert!(
            bias.abs() <= 0.10 + 1e-6,
            "Coherence magnitude bounded to 0.10, got {}",
            bias
        );
    }

    #[test]
    fn peer_coherence_avoids_when_peer_avoided() {
        let mut ai = ActiveImagination::new();
        // Peer's EFE positive — peer thinks это плохо
        ai.record_peer_intent(make_peer_intent(IntendedAction::SeekSleep, 0.8, 100));
        let bias = ai.peer_coherence_bias(&IntendedAction::SeekSleep, 105);
        assert!(
            bias > 0.0,
            "Peer-avoided action expected positive bias, got {}",
            bias
        );
    }

    #[test]
    fn peer_coherence_ignores_stale_intents() {
        let mut ai = ActiveImagination::new();
        // Peer intent from cycle 100, current cycle 1000 → diff 900 > STALE_THRESHOLD (500)
        ai.record_peer_intent(make_peer_intent(IntendedAction::SeekNovelty, -0.9, 100));
        let bias = ai.peer_coherence_bias(&IntendedAction::SeekNovelty, 1000);
        assert_eq!(bias, 0.0, "Stale peer intent ignored, got bias {}", bias);
    }

    #[test]
    fn peer_coherence_ignores_different_action() {
        let mut ai = ActiveImagination::new();
        ai.record_peer_intent(make_peer_intent(IntendedAction::SeekKin, -0.9, 100));
        let bias = ai.peer_coherence_bias(&IntendedAction::Defend, 105);
        assert_eq!(
            bias, 0.0,
            "Different action discriminant ignored, got bias {}",
            bias
        );
    }

    #[test]
    fn record_peer_intent_bounded_to_ring_buffer_size() {
        let mut ai = ActiveImagination::new();
        // Push 15, ring buffer должен держать только последние 10
        for c in 0..15 {
            ai.record_peer_intent(make_peer_intent(IntendedAction::Continue, 0.0, c));
        }
        assert_eq!(
            ai.recent_peer_intents.len(),
            10,
            "Ring buffer bounded to 10"
        );
        // Самый старый должен быть cycle 5 (0-4 вытолкнуты)
        let oldest = ai.recent_peer_intents.front().unwrap();
        assert_eq!(
            oldest.cycle, 5,
            "Oldest entry should be cycle 5 after 15 pushes"
        );
    }
}
