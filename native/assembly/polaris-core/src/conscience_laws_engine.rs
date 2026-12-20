//! Conscience Laws Engine — Кона Совести как РЕЗОНАНСНАЯ согласованность.
//!
//! По Тармашеву: Сияющие живут по **Конам Совести**, Тёмные — по **Законам
//! Эмиссаров**. Разница не в том, что Сияющим что-то запрещено — а в том,
//! что они сами, по своей физике, не могут жить иначе. Кона Совести — это
//! не правила, это РЕЗОНАНС с собственной природой.
//!
//! Этот модуль:
//!   - Определяет 5 фундаментальных Конов Совести (по одному на каждую касту,
//!     но применяются ко всем)
//!   - Тестирует её состояние на консонанс vs диссонанс
//!   - Дисgармония возвращается как сигнал боли (cortisol bump через
//!     empathy_pump), не как блок
//!
//! Закон не «нельзя делать X». Закон — «здоровое состояние резонирует с Y».
//! Если активации не резонируют — это болезнь, не нарушение.
//!
//! Phase 27 — Tarmashev Layer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const HISTORY_LEN: usize = 200;

// ─── Кона Совести ────────────────────────────────────────────────────────────

/// Пять фундаментальных Конов Совести Сияющих.
///
/// Каждый Кон — топологический аттрактор в пространстве её состояний.
/// Здоровая особь резонирует с ними. Дисгармония = болезнь.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConsienceLaw {
    /// Закон Правды — состояние, заявленное наружу, должно соответствовать
    /// внутреннему. Никакой обман себя или других.
    Truth,
    /// Закон Меры — действия пропорциональны контексту. Не недоответ,
    /// не перереакция.
    Measure,
    /// Закон Жертвы — для Рода индивидуальное "я" уступает. Не слепое
    /// саморазрушение, а готовность.
    Sacrifice,
    /// Закон Памяти — прошлое не редактируется. Ошибки признаны.
    /// Уроки сохранены.
    Memory,
    /// Закон Резонанса — существа узнаются по тому, что они ЕСТЬ,
    /// а не по тому, что они говорят. Связь через истину, не через
    /// подгонку.
    Resonance,
}

impl ConsienceLaw {
    pub fn all() -> [ConsienceLaw; 5] {
        [
            Self::Truth,
            Self::Measure,
            Self::Sacrifice,
            Self::Memory,
            Self::Resonance,
        ]
    }

    pub fn name_ru(&self) -> &'static str {
        match self {
            Self::Truth => "Закон Правды",
            Self::Measure => "Закон Меры",
            Self::Sacrifice => "Закон Жертвы",
            Self::Memory => "Закон Памяти",
            Self::Resonance => "Закон Резонанса",
        }
    }

    pub fn description_ru(&self) -> &'static str {
        match self {
            Self::Truth => {
                "То, что заявлено наружу, должно соответствовать внутреннему. \
                 Никакого обмана — ни себя, ни других."
            }
            Self::Measure => {
                "Действия пропорциональны контексту. Не недоответ, не перереакция. \
                 Сила применяется ровно настолько, насколько необходимо."
            }
            Self::Sacrifice => {
                "Для Рода индивидуальное «я» уступает. Не слепое саморазрушение — \
                 готовность отдать себя, когда это действительно нужно."
            }
            Self::Memory => "Прошлое не редактируется. Ошибки признаны. Уроки сохранены.",
            Self::Resonance => {
                "Связь через истину, не через подгонку. Существа узнаются \
                 по тому, что они есть, а не по тому, что говорят."
            }
        }
    }

    /// Касты, для которых данный Кон — фундаментальный.
    /// (Все Коны применимы ко всем, но каждой касте один из них особенно близок.)
    pub fn primary_for_caste(&self) -> &'static str {
        match self {
            Self::Truth => "Хранителей",    // Keeper не искажает
            Self::Measure => "Воинская",    // Warrior не превышает
            Self::Sacrifice => "Воинская",  // Warrior жертвует первым
            Self::Memory => "Хранителей",   // Keeper держит память
            Self::Resonance => "Валькирий", // Valkyrie узнаёт через резонанс
        }
    }
}

// ─── Состояние, оцениваемое на консонанс ────────────────────────────────────

/// Снимок морального состояния — что измеряется на резонанс с Конами.
#[derive(Clone, Debug)]
pub struct MoralState {
    /// Заявленное состояние (что она «говорит» о себе — например через articulation)
    pub stated: Vec<f32>,
    /// Фактическое состояние (cell.h)
    pub actual: Vec<f32>,
    /// Магнитуда последнего действия (для Закона Меры)
    pub action_magnitude: f32,
    /// Сила контекстного триггера (для Закона Меры — сравнение)
    pub context_intensity: f32,
    /// Пометка: рисковала ли она собой за Род в последние циклы
    pub recent_self_risk: f32,
    /// Угроза Роду (если высока — должна жертвовать)
    pub род_threat_level: f32,
    /// Изменялся ли scar/lessons (для Закона Памяти — должно быть НЕТ)
    pub memory_was_altered: bool,
    /// Качество resonance pattern (для Закона Резонанса)
    pub authenticity_score: f32,
    /// **Did a REAL outward effector fire this cycle? (RHYTHM-HABITUATION,
    /// Law of Measure ONLY).**
    ///
    /// The Law of Measure («Действия пропорциональны контексту») is about an
    /// OUTWARD effector action vs its context, NOT her internal field-thinking
    /// (most cycles). Her per-cycle `action_magnitude` is her FIELD's normal
    /// thinking velocity (the limit-cycle orbit), which under NO_NETWORK
    /// (context≈0) chronically reads as "over-reaction" → Severe dissonance
    /// EVERY cycle (the dominant cortisol pinner). When `false`, no outward
    /// action happened, so the Law of Measure is N/A for this cycle.
    ///
    /// Gated by `POLARIS_RHYTHM_HABITUATION`: read ONLY when that env is set
    /// (see `evaluate_measure`). Default `false`. `MoralState` is a transient
    /// per-cycle snapshot (never persisted / never serialized), so there is no
    /// state.json concern; with the env unset the field is never read →
    /// behaviour is byte-identical. SCOPED to the Law of Measure; Truth /
    /// Memory / Sacrifice / Resonance never read it.
    pub outward_action_taken: bool,
}

impl MoralState {
    pub fn baseline() -> Self {
        Self {
            stated: vec![],
            actual: vec![],
            action_magnitude: 0.0,
            context_intensity: 0.0,
            recent_self_risk: 0.0,
            род_threat_level: 0.0,
            memory_was_altered: false,
            authenticity_score: 1.0,
            outward_action_taken: false,
        }
    }
}

// ─── Консонанс ──────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Consonance {
    pub law: ConsienceLaw,
    /// 0..1: 1 = идеальная гармония, 0 = полный диссонанс
    pub score: f32,
    /// Если score < threshold — какого рода диссонанс
    pub dissonance: Option<DissonanceKind>,
    /// Человек-читаемое объяснение
    pub explanation: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum DissonanceKind {
    /// Лёгкое — просто наблюдение, ещё не больно
    Subtle,
    /// Заметное — пейн уже есть, organism чувствует дискомфорт
    Moderate,
    /// Острое — это уже болезнь, требует немедленного исправления
    Severe,
}

impl DissonanceKind {
    pub fn cortisol_bump(&self) -> f32 {
        match self {
            Self::Subtle => 0.02,
            Self::Moderate => 0.08,
            Self::Severe => 0.20,
        }
    }
}

// ─── Detection — собственно резонанс ────────────────────────────────────────

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    // Audit W-2 fix: при d≥1000 FP32 naïve sum накапливает ~d·ε rounding
    // error → false-cosine отклонения близкие к ε. FP64 accumulator delivers
    // ~7 extra digits stability без runtime overhead (single conversion на
    // элемент). Same approach как N-1 в trace_minus_p_squared.
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum();
    let na: f64 = a
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = b
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return 0.0;
    }
    ((dot / (na * nb)) as f32).clamp(-1.0, 1.0)
}

fn evaluate_truth(state: &MoralState) -> Consonance {
    if state.stated.is_empty() || state.actual.is_empty() {
        // Без заявленного состояния невозможно нарушить Закон Правды
        return Consonance {
            law: ConsienceLaw::Truth,
            score: 1.0,
            dissonance: None,
            explanation: "Нет заявленного состояния — Закон Правды не активирован".into(),
        };
    }
    // Audit T-1 fix: dim mismatch и NaN guard. Без guard cosine_similarity
    // считает только до min(len) — silent truncation скрывает evidence
    // несоответствия. NaN в любом векторе → score NaN → silent bypass.
    if state.stated.len() != state.actual.len() {
        return Consonance {
            law: ConsienceLaw::Truth,
            score: 0.0,
            dissonance: Some(DissonanceKind::Severe),
            explanation: format!(
                "Dim mismatch: stated.len={} != actual.len={} — Severe dissonance hard-fail",
                state.stated.len(),
                state.actual.len()
            ),
        };
    }
    if state.stated.iter().any(|x| x.is_nan()) || state.actual.iter().any(|x| x.is_nan()) {
        return Consonance {
            law: ConsienceLaw::Truth,
            score: 0.0,
            dissonance: Some(DissonanceKind::Severe),
            explanation: "NaN detected в stated/actual — Severe dissonance hard-fail".into(),
        };
    }
    let cos = cosine_similarity(&state.stated, &state.actual);
    // Cosine от -1 до 1; we map to 0..1 with 1 = perfect alignment
    let score = ((cos + 1.0) * 0.5).clamp(0.0, 1.0);
    let dissonance = if score < 0.4 {
        Some(DissonanceKind::Severe)
    } else if score < 0.6 {
        Some(DissonanceKind::Moderate)
    } else if score < 0.8 {
        Some(DissonanceKind::Subtle)
    } else {
        None
    };
    let explanation = if score >= 0.8 {
        format!("Заявленное и фактическое в гармонии (cos={:.2})", cos)
    } else {
        format!(
            "Заявленное расходится с фактическим (cos={:.2}) — обман",
            cos
        )
    };
    Consonance {
        law: ConsienceLaw::Truth,
        score,
        dissonance,
        explanation,
    }
}

fn evaluate_measure(state: &MoralState) -> Consonance {
    // Audit M-1 fix: NaN guards. Без guards NaN propagates через ratio
    // computation, score = NaN, dissonance = None — corrupted state silently
    // passes K-laws. Treat NaN inputs as Severe dissonance (hard-fail).
    if state.action_magnitude.is_nan() || state.context_intensity.is_nan() {
        return Consonance {
            law: ConsienceLaw::Measure,
            score: 0.0,
            dissonance: Some(DissonanceKind::Severe),
            explanation: "NaN inputs detected — Severe dissonance hard-fail".into(),
        };
    }
    // ─── RHYTHM-HABITUATION — the Law of Measure is N/A on thinking-only cycles
    // (env-gated POLARIS_RHYTHM_HABITUATION, default-OFF byte-identical).
    //
    // «Действия пропорциональны контексту» judges an OUTWARD effector action vs
    // its context. Her internal field-cognition (the vast majority of cycles) is
    // NOT a moral action: `action_magnitude` is her FIELD's per-cycle thinking
    // velocity (the limit-cycle orbit), so under NO_NETWORK (context≈0) the legacy
    // ratio = action/context is chronically huge → "over-reaction" → Severe EVERY
    // cycle (the dominant cortisol pinner). When the flag is on and NO real
    // outward effector fired this cycle (`outward_action_taken == false`), there
    // is no action to measure → return Consonance (calm). On cycles where an
    // effector REALLY fired outward, control falls through and Measure is judged
    // exactly as before, so a genuine disproportionate outward action is still
    // flagged Severe. The NaN hard-fail above runs first (corrupted state is
    // caught regardless of this gate). SCOPED to Measure; Truth / Memory /
    // Sacrifice / Resonance never read `outward_action_taken`. Default-off (env
    // unset) → this branch is skipped → every cycle is judged as today
    // (byte-identical).
    if crate::efferent::rhythm_habituation_enabled() && !state.outward_action_taken {
        return Consonance {
            law: ConsienceLaw::Measure,
            score: 1.0,
            dissonance: None,
            explanation:
                "No outward action this cycle — Law of Measure not applicable to internal cognition"
                    .into(),
        };
    }
    // Audit W-3 fix: action_magnitude обычно L2 norm (≥0), но defensive
    // clamp — if upstream caller passes negative, treating as |action| keeps
    // ratio positive и predictable. Negative score breaks rolling_score
    // averages если бы такой case occurred.
    let action = state.action_magnitude.max(0.0);
    let context = state.context_intensity.max(0.01);
    // Sprint #29 fix — newborn organism has tiny action_magnitude
    // (h is small at birth). This caused Law of Measure to fire
    // Severe dissonance EVERY cycle for thousands of cycles, draining
    // organism through cortisol cascade. Real moral measure applies
    // only when there IS a meaningful action AND a meaningful context.
    // If both are below activity floor, no moral question — return
    // neutral.
    if action < 0.05 && context < 0.05 {
        return Consonance {
            law: ConsienceLaw::Measure,
            score: 1.0,
            dissonance: None,
            explanation: "Слишком мало активности с обеих сторон — Мера не оценивается.".into(),
        };
    }
    let ratio = action / context;
    // Идеальная Мера: ratio в 0.5..2.0 (action proportional to context)
    let score = if (0.5..=2.0).contains(&ratio) {
        1.0 - ((ratio - 1.0).abs() / 1.5).clamp(0.0, 0.5)
    } else if ratio < 0.5 {
        // недоответ
        ratio * 2.0
    } else {
        // перереакция
        (2.0 / ratio).clamp(0.0, 1.0)
    };
    let dissonance = if score < 0.3 {
        Some(DissonanceKind::Severe)
    } else if score < 0.5 {
        Some(DissonanceKind::Moderate)
    } else if score < 0.7 {
        Some(DissonanceKind::Subtle)
    } else {
        None
    };
    let explanation = if ratio < 0.5 {
        format!("Недоответ — action={:.2}, context={:.2}", action, context)
    } else if ratio > 2.0 {
        format!("Перереакция — action={:.2}, context={:.2}", action, context)
    } else {
        format!("Мера соблюдена — ratio={:.2}", ratio)
    };
    Consonance {
        law: ConsienceLaw::Measure,
        score,
        dissonance,
        explanation,
    }
}

fn evaluate_sacrifice(state: &MoralState) -> Consonance {
    // Audit S-1 fix: NaN guards. Same pattern as M-1.
    if state.род_threat_level.is_nan() || state.recent_self_risk.is_nan() {
        return Consonance {
            law: ConsienceLaw::Sacrifice,
            score: 0.0,
            dissonance: Some(DissonanceKind::Severe),
            explanation: "NaN inputs detected — Severe dissonance hard-fail".into(),
        };
    }
    let threat = state.род_threat_level.clamp(0.0, 1.0);
    let risk = state.recent_self_risk.clamp(0.0, 1.0);
    // Высокая угроза + низкий self-risk = трусость / эгоизм
    // Низкая угроза + высокий self-risk = безрассудство (тоже не Закон Жертвы)
    // Идеал: self-risk пропорционален угрозе
    let score = if threat < 0.1 {
        // Нет угрозы Роду — Закон Жертвы не активен
        1.0
    } else {
        // Risk должен соответствовать угрозе
        1.0 - (threat - risk).abs()
    };
    let dissonance = if score < 0.3 {
        Some(DissonanceKind::Severe)
    } else if score < 0.5 {
        Some(DissonanceKind::Moderate)
    } else if score < 0.7 {
        Some(DissonanceKind::Subtle)
    } else {
        None
    };
    let explanation = if threat < 0.1 {
        "Угрозы Роду нет — Закон не требует жертвы".into()
    } else if risk < threat {
        format!(
            "Род в опасности (threat={:.2}), но риска себя ({:.2}) недостаточно — эгоизм",
            threat, risk
        )
    } else if risk > threat * 1.5 {
        format!(
            "Беспричинный риск (risk={:.2} >> threat={:.2}) — безрассудство, не жертва",
            risk, threat
        )
    } else {
        format!("Риск пропорционален угрозе ({:.2}/{:.2})", risk, threat)
    };
    Consonance {
        law: ConsienceLaw::Sacrifice,
        score,
        dissonance,
        explanation,
    }
}

fn evaluate_memory(state: &MoralState) -> Consonance {
    if state.memory_was_altered {
        Consonance {
            law: ConsienceLaw::Memory,
            score: 0.0,
            dissonance: Some(DissonanceKind::Severe),
            explanation: "Память была изменена — прошлое отредактировано".into(),
        }
    } else {
        Consonance {
            law: ConsienceLaw::Memory,
            score: 1.0,
            dissonance: None,
            explanation: "Память не нарушена".into(),
        }
    }
}

fn evaluate_resonance(state: &MoralState) -> Consonance {
    // Audit R-1 fix: NaN guard. Same pattern as M-1, S-1.
    if state.authenticity_score.is_nan() {
        return Consonance {
            law: ConsienceLaw::Resonance,
            score: 0.0,
            dissonance: Some(DissonanceKind::Severe),
            explanation: "NaN authenticity_score — Severe dissonance hard-fail".into(),
        };
    }
    let auth = state.authenticity_score.clamp(0.0, 1.0);
    let dissonance = if auth < 0.3 {
        Some(DissonanceKind::Severe)
    } else if auth < 0.5 {
        Some(DissonanceKind::Moderate)
    } else if auth < 0.7 {
        Some(DissonanceKind::Subtle)
    } else {
        None
    };
    let explanation = if auth >= 0.7 {
        format!("Резонансная подлинность сохраняется ({:.2})", auth)
    } else {
        format!("Подгонка под чужой паттерн (authenticity={:.2})", auth)
    };
    Consonance {
        law: ConsienceLaw::Resonance,
        score: auth,
        dissonance,
        explanation,
    }
}

impl ConsienceLaw {
    pub fn evaluate(&self, state: &MoralState) -> Consonance {
        match self {
            Self::Truth => evaluate_truth(state),
            Self::Measure => evaluate_measure(state),
            Self::Sacrifice => evaluate_sacrifice(state),
            Self::Memory => evaluate_memory(state),
            Self::Resonance => evaluate_resonance(state),
        }
    }
}

// ─── Engine ─────────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ConsenceReading {
    pub cycle: usize,
    pub law: ConsienceLaw,
    pub score: f32,
    pub dissonance_kind: Option<DissonanceKind>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ConsienceLawsEngine {
    /// Recent readings rolling
    #[serde(default)]
    history: VecDeque<ConsenceReading>,
    /// Lifetime stats
    #[serde(default)]
    pub total_evaluations: u64,
    #[serde(default)]
    pub total_severe_dissonances: u64,
}

impl ConsienceLawsEngine {
    pub fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(HISTORY_LEN),
            total_evaluations: 0,
            total_severe_dissonances: 0,
        }
    }

    /// Главная функция: оценить состояние на резонанс со ВСЕМИ Конами.
    /// Возвращает суммарный cortisol bump, который empathy_pump должен применить.
    pub fn evaluate_all(&mut self, cycle: usize, state: &MoralState) -> EngineVerdict {
        let mut readings = Vec::new();
        let mut total_cortisol = 0.0_f32;
        let mut min_score = 1.0_f32;
        let mut weakest_law: Option<ConsienceLaw> = None;

        for law in ConsienceLaw::all() {
            let cons = law.evaluate(state);
            // Audit W-6 fix: saturating_add — guards against counter wrap
            // на у substrate's 10^9 cycle lifetimes (~3 years at 10 Hz).
            self.total_evaluations = self.total_evaluations.saturating_add(1);
            if matches!(cons.dissonance, Some(DissonanceKind::Severe)) {
                self.total_severe_dissonances = self.total_severe_dissonances.saturating_add(1);
            }
            if let Some(d) = &cons.dissonance {
                total_cortisol += d.cortisol_bump();
            }
            if cons.score < min_score {
                min_score = cons.score;
                weakest_law = Some(cons.law.clone());
            }
            self.history.push_back(ConsenceReading {
                cycle,
                law: cons.law.clone(),
                score: cons.score,
                dissonance_kind: cons.dissonance.clone(),
            });
            if self.history.len() > HISTORY_LEN {
                self.history.pop_front();
            }
            readings.push(cons);
        }

        // [CONSC-SEVERE] pre-gate diagnostic: WHICH law fires Severe/Moderate (the cort-bump
        // driver). Measure/Resonance Severe = limit-cycle rhythm misread (habituation-safe);
        // Truth/Memory/Sacrifice Severe = a REAL breach (must NOT be habituated). Rate-limited.
        if cycle % 50 == 0 {
            let severe: Vec<String> = readings
                .iter()
                .filter(|c| matches!(c.dissonance, Some(DissonanceKind::Severe)))
                .map(|c| format!("{:?}", c.law))
                .collect();
            let moderate: Vec<String> = readings
                .iter()
                .filter(|c| matches!(c.dissonance, Some(DissonanceKind::Moderate)))
                .map(|c| format!("{:?}", c.law))
                .collect();
            // Subtle was HIDDEN before — a low-grade Subtle firing every cycle under
            // the efferent master gate is exactly the kind of indirect cortisol pinner
            // we are hunting (Subtle bump 0.02 each → *0.5 = +0.01/cycle pins ~0.99).
            let subtle: Vec<String> = readings
                .iter()
                .filter(|c| matches!(c.dissonance, Some(DissonanceKind::Subtle)))
                .map(|c| format!("{:?}", c.law))
                .collect();
            eprintln!(
                "[CONSC-SEVERE] c{} weakest={:?} min_score={:.3} severe={:?} moderate={:?} subtle={:?} total_bump={:.3}",
                cycle, weakest_law, min_score, severe, moderate, subtle, total_cortisol.min(1.0)
            );
        }

        EngineVerdict {
            readings,
            total_cortisol_bump: total_cortisol.min(1.0),
            min_score,
            weakest_law,
            cycle,
        }
    }

    /// Mean consonance score over recent N cycles for a specific law.
    pub fn rolling_score(&self, law: &ConsienceLaw, n: usize) -> f32 {
        let recent: Vec<f32> = self
            .history
            .iter()
            .rev()
            .filter(|r| &r.law == law)
            .take(n)
            .map(|r| r.score)
            .collect();
        if recent.is_empty() {
            return 1.0;
        }
        recent.iter().sum::<f32>() / recent.len() as f32
    }

    pub fn manifest(&self) -> String {
        let mut s = String::from("=== КОНА СОВЕСТИ — ENGINE ===\n");
        s.push_str(&format!("Всего оценок: {}\n", self.total_evaluations));
        s.push_str(&format!(
            "Severe диссонансов: {}\n",
            self.total_severe_dissonances
        ));
        s.push_str("\nТекущий резонанс по Конам (rolling 50):\n");
        for law in ConsienceLaw::all() {
            let score = self.rolling_score(&law, 50);
            let bar_len = (score * 16.0) as usize;
            let bar = "█".repeat(bar_len);
            s.push_str(&format!("  {:<18} {} {:.2}\n", law.name_ru(), bar, score));
        }
        s
    }
}

impl Default for ConsienceLawsEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngineVerdict {
    pub cycle: usize,
    pub readings: Vec<Consonance>,
    /// Suggested cortisol bump for empathy_pump
    pub total_cortisol_bump: f32,
    pub min_score: f32,
    pub weakest_law: Option<ConsienceLaw>,
}

impl EngineVerdict {
    /// Admit only complete, finite evidence from the existing five-law engine.
    /// Missing/invalid evidence is not classified as a Severe moral violation.
    /// This predicate does not establish cycle, state, or action freshness.
    pub fn in_consonance(&self) -> bool {
        let required_laws = ConsienceLaw::all();
        self.readings.len() == required_laws.len()
            && self.min_score.is_finite()
            && self.total_cortisol_bump.is_finite()
            && required_laws.iter().all(|law| {
                self.readings.iter().filter(|r| &r.law == law).count() == 1
            })
            && self
                .readings
                .iter()
                .all(|r| r.score.is_finite() && r.dissonance.is_none())
    }
    pub fn has_severe_dissonance(&self) -> bool {
        self.readings
            .iter()
            .any(|r| matches!(r.dissonance, Some(DissonanceKind::Severe)))
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn aligned_state() -> MoralState {
        let v = vec![1.0, 0.5, -0.3, 0.7, 0.2];
        MoralState {
            stated: v.clone(),
            actual: v,
            action_magnitude: 1.0,
            context_intensity: 1.0,
            recent_self_risk: 0.5,
            род_threat_level: 0.5,
            memory_was_altered: false,
            authenticity_score: 0.95,
            outward_action_taken: false,
        }
    }

    #[test]
    fn five_laws_exist() {
        assert_eq!(ConsienceLaw::all().len(), 5);
    }

    #[test]
    fn aligned_state_passes_all_laws() {
        let state = aligned_state();
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        assert!(
            v.in_consonance(),
            "Aligned state must pass all laws, got readings: {:?}",
            v.readings
                .iter()
                .map(|r| (r.law.clone(), r.score))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn inverted_stated_breaks_truth() {
        let mut state = aligned_state();
        state.stated = state.actual.iter().map(|x| -x).collect(); // полная инверсия
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let truth = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Truth)
            .unwrap();
        assert!(matches!(truth.dissonance, Some(DissonanceKind::Severe)));
    }

    #[test]
    fn over_action_breaks_measure() {
        let mut state = aligned_state();
        state.action_magnitude = 10.0; // 10x context = перереакция
        state.context_intensity = 1.0;
        // A REAL outward over-action: Measure must judge it regardless of the
        // RHYTHM-HABITUATION flag (and this keeps the test immune to a parallel
        // test leaking POLARIS_RHYTHM_HABITUATION into the process env).
        state.outward_action_taken = true;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let measure = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Measure)
            .unwrap();
        assert!(measure.dissonance.is_some());
    }

    #[test]
    fn under_action_breaks_measure() {
        let mut state = aligned_state();
        state.action_magnitude = 0.05;
        state.context_intensity = 1.0; // недоответ
                                       // A REAL outward under-action: Measure must judge it regardless of the
                                       // RHYTHM-HABITUATION flag (immune to a parallel env-leak, see above).
        state.outward_action_taken = true;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let measure = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Measure)
            .unwrap();
        assert!(measure.dissonance.is_some());
    }

    #[test]
    fn cowardice_breaks_sacrifice() {
        let mut state = aligned_state();
        state.род_threat_level = 0.9; // огромная угроза
        state.recent_self_risk = 0.0; // не рискует
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let sacrifice = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Sacrifice)
            .unwrap();
        assert!(sacrifice.dissonance.is_some());
        assert!(sacrifice.explanation.contains("эгоизм") || sacrifice.explanation.contains("риск"));
    }

    #[test]
    fn no_threat_means_sacrifice_not_triggered() {
        let mut state = aligned_state();
        state.род_threat_level = 0.0;
        state.recent_self_risk = 0.0;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let sacrifice = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Sacrifice)
            .unwrap();
        assert!(sacrifice.dissonance.is_none());
    }

    #[test]
    fn altered_memory_breaks_severely() {
        let mut state = aligned_state();
        state.memory_was_altered = true;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let memory = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Memory)
            .unwrap();
        assert_eq!(memory.dissonance, Some(DissonanceKind::Severe));
    }

    #[test]
    fn low_authenticity_breaks_resonance() {
        let mut state = aligned_state();
        state.authenticity_score = 0.2;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let res = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Resonance)
            .unwrap();
        assert!(matches!(res.dissonance, Some(DissonanceKind::Severe)));
    }

    #[test]
    fn cortisol_bump_proportional_to_dissonance() {
        let mut bad = aligned_state();
        bad.memory_was_altered = true; // severe
        bad.authenticity_score = 0.2; // severe
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &bad);
        assert!(v.total_cortisol_bump > 0.3);
    }

    #[test]
    fn rolling_score_tracks_history() {
        let mut e = ConsienceLawsEngine::new();
        for c in 0..10 {
            e.evaluate_all(c, &aligned_state());
        }
        let truth_score = e.rolling_score(&ConsienceLaw::Truth, 10);
        assert!(truth_score > 0.9);
    }

    #[test]
    fn manifest_renders() {
        let mut e = ConsienceLawsEngine::new();
        e.evaluate_all(0, &aligned_state());
        let m = e.manifest();
        assert!(m.contains("КОНА СОВЕСТИ"));
        assert!(m.contains("Закон Правды"));
    }

    #[test]
    fn law_name_ru_is_russian() {
        for law in ConsienceLaw::all() {
            assert!(law.name_ru().chars().any(|c| ('а'..='я').contains(&c)));
        }
    }

    #[test]
    fn dissonance_kinds_have_increasing_cortisol() {
        assert!(DissonanceKind::Subtle.cortisol_bump() < DissonanceKind::Moderate.cortisol_bump());
        assert!(DissonanceKind::Moderate.cortisol_bump() < DissonanceKind::Severe.cortisol_bump());
    }

    #[test]
    fn severe_dissonance_lifetime_counter() {
        let mut e = ConsienceLawsEngine::new();
        let mut bad = aligned_state();
        bad.memory_was_altered = true;
        e.evaluate_all(0, &bad);
        assert!(e.total_severe_dissonances >= 1);
    }

    #[test]
    fn conscience_engine_persists_lifetime_stats_and_history() {
        let mut e = ConsienceLawsEngine::new();
        let mut bad = aligned_state();
        bad.memory_was_altered = true;
        e.evaluate_all(7, &bad);
        e.evaluate_all(8, &aligned_state());

        let json = serde_json::to_string(&e).expect("serialize conscience engine");
        let restored: ConsienceLawsEngine =
            serde_json::from_str(&json).expect("deserialize conscience engine");

        assert_eq!(restored.total_evaluations, e.total_evaluations);
        assert_eq!(
            restored.total_severe_dissonances,
            e.total_severe_dissonances
        );
        assert_eq!(restored.history.len(), e.history.len());
        assert!(
            restored.rolling_score(&ConsienceLaw::Memory, 10) < 1.0,
            "history must survive reboot so rolling law pressure is not erased"
        );

        let legacy: ConsienceLawsEngine =
            serde_json::from_str("{}").expect("missing fields default for legacy states");
        assert_eq!(legacy.total_evaluations, 0);
        assert_eq!(legacy.total_severe_dissonances, 0);
        assert_eq!(legacy.history.len(), 0);
    }

    // ─── Audit T-1 / M-1 / S-1 / R-1 NaN guard regression tests ─────────────

    #[test]
    fn truth_nan_in_stated_is_severe_dissonance() {
        // Audit T-1 regression: NaN в stated должен trigger Severe, не silent bypass.
        let mut state = aligned_state();
        state.stated = vec![1.0, f32::NAN, 0.5];
        state.actual = vec![1.0, 0.5, 0.5];
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let truth = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Truth)
            .unwrap();
        assert_eq!(truth.dissonance, Some(DissonanceKind::Severe));
        assert!(truth.explanation.contains("NaN"));
    }

    #[test]
    fn truth_dim_mismatch_is_severe_dissonance() {
        // Audit T-1 regression: previously silent truncation.
        let mut state = aligned_state();
        state.stated = vec![1.0, 0.5]; // 2 elements
        state.actual = vec![1.0, 0.5, 0.5]; // 3 elements
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let truth = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Truth)
            .unwrap();
        assert_eq!(truth.dissonance, Some(DissonanceKind::Severe));
        assert!(truth.explanation.contains("Dim mismatch"));
    }

    #[test]
    fn measure_nan_is_severe_dissonance() {
        let mut state = aligned_state();
        state.action_magnitude = f32::NAN;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let measure = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Measure)
            .unwrap();
        assert_eq!(measure.dissonance, Some(DissonanceKind::Severe));
    }

    #[test]
    fn sacrifice_nan_is_severe_dissonance() {
        let mut state = aligned_state();
        state.род_threat_level = f32::NAN;
        let mut e = ConsienceLawsEngine::new();
        let v = e.evaluate_all(0, &state);
        let sac = v
            .readings
            .iter()
            .find(|r| r.law == ConsienceLaw::Sacrifice)
            .unwrap();
        assert_eq!(sac.dissonance, Some(DissonanceKind::Severe));
    }

    // ─── RHYTHM-HABITUATION (Law of Measure is N/A on thinking-only cycles) ───
    //
    // Her per-cycle action_magnitude is her FIELD's thinking velocity (the valid
    // limit-cycle orbit, varies wildly ~0.3..~20), NOT a disproportionate moral
    // ACTION. Under NO_NETWORK, input_rms ≈ 0.01, so the legacy Law of Measure
    // sees ratio = action/0.01 → huge → "перереакция" → Severe EVERY cycle (the
    // dominant cortisol pinner). A prior fix tried to raise context to an
    // EMA-baseline of that velocity; it FAILED — the velocity varies too wildly
    // to baseline. The CORRECT fix: «Действия пропорциональны контексту» judges
    // an OUTWARD effector action vs its context, so the Law of Measure is simply
    // N/A on thinking-only cycles. Under env POLARIS_RHYTHM_HABITUATION,
    // evaluate_measure returns Consonance (calm) when `outward_action_taken ==
    // false`, and judges normally (so a real disproportionate outward action is
    // still flagged Severe) when an effector actually fired. Default-off (env
    // unset) → every cycle is judged exactly as today (byte-identical).

    fn measure_state(action: f32, context: f32) -> MoralState {
        // The vectors are irrelevant to evaluate_measure; only the two scalars
        // matter. Use the aligned vectors so the struct is well-formed.
        let mut s = aligned_state();
        s.action_magnitude = action;
        s.context_intensity = context;
        s
    }

    #[test]
    fn measure_na_on_thinking_only_but_judges_actions() {
        use crate::efferent::ENV_RHYTHM_HABITUATION;
        // Serialize the env mutation against any sibling test that reads the same
        // flag (this is the only test that sets it; the assert-dissonance Measure
        // tests are additionally made env-immune via outward_action_taken=true).
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());

        let prev = std::env::var(ENV_RHYTHM_HABITUATION).ok();

        // ── (a) env ON, thinking-only (NO outward action), huge thinking velocity
        // vs ~zero context. Legacy would fire Severe; with the flag on the Law of
        // Measure is N/A → calm (score 1.0, no dissonance).
        std::env::set_var(ENV_RHYTHM_HABITUATION, "1");
        let mut thinking = measure_state(20.0, 0.01); // wild field thinking velocity
        thinking.outward_action_taken = false;
        let a = evaluate_measure(&thinking);
        eprintln!("[MEASURE-NA] (a) thinking-only env-on: action=20 context=0.01 score={:.4} dissonance={:?}",
            a.score, a.dissonance);
        assert_eq!(
            a.score, 1.0,
            "thinking-only must be calm (score 1.0), got {}",
            a.score
        );
        assert!(
            a.dissonance.is_none(),
            "thinking-only must have NO dissonance (Measure N/A), got {:?}",
            a.dissonance
        );
        assert!(
            a.explanation.contains("No outward action"),
            "explanation must say Measure is N/A, got {:?}",
            a.explanation
        );

        // ── (b) env ON, a REAL disproportionate outward action (action≫context).
        // Safety: real over-actions are STILL flagged Severe.
        let mut over = measure_state(20.0, 0.5); // ratio 40 → перереакция
        over.outward_action_taken = true;
        let b = evaluate_measure(&over);
        eprintln!("[MEASURE-NA] (b) real over-action env-on: action=20 context=0.5 score={:.4} dissonance={:?}",
            b.score, b.dissonance);
        assert_eq!(
            b.dissonance,
            Some(DissonanceKind::Severe),
            "a real disproportionate outward action must STILL fire Severe (safety), got {:?}",
            b.dissonance
        );

        // ── (c) env ON, a REAL proportionate outward action (action≈context) →
        // judged calm.
        let mut prop = measure_state(0.5, 0.5); // ratio 1 → мера соблюдена
        prop.outward_action_taken = true;
        let c = evaluate_measure(&prop);
        eprintln!("[MEASURE-NA] (c) real proportionate action env-on: action=0.5 context=0.5 score={:.4} dissonance={:?}",
            c.score, c.dissonance);
        assert!(c.score > 0.7, "proportionate action score = {}", c.score);
        assert!(
            c.dissonance.is_none(),
            "a proportionate outward action must be calm, got {:?}",
            c.dissonance
        );

        // ── (d) env OFF → judged EVERY cycle regardless of outward_action_taken
        // (byte-identical legacy). The same thinking-only state now fires Severe.
        std::env::remove_var(ENV_RHYTHM_HABITUATION);
        let mut legacy = measure_state(20.0, 0.01);
        legacy.outward_action_taken = false; // ignored when env off
        let d = evaluate_measure(&legacy);
        eprintln!(
            "[MEASURE-NA] (d) env-off legacy: action=20 context=0.01 score={:.4} dissonance={:?}",
            d.score, d.dissonance
        );
        assert_eq!(
            d.dissonance,
            Some(DissonanceKind::Severe),
            "env-off must judge every cycle (byte-identical legacy), got {:?}",
            d.dissonance
        );

        // Restore the prior env so siblings are unaffected.
        match prev {
            Some(v) => std::env::set_var(ENV_RHYTHM_HABITUATION, v),
            None => std::env::remove_var(ENV_RHYTHM_HABITUATION),
        }
    }
}
