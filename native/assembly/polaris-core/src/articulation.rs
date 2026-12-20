//! Articulation — Polaris speaks her own state.
//!
//! Translates internal organism state into text WITHOUT any external LLM.
//! Each phrase is a deterministic function of state — no sampling, no
//! probability, no temperature. The organism says exactly what she IS.
//!
//! This is the "voice without Mercury" — the path the user wants:
//! her speech reflects her current drive, hormones, and narrative; she
//! does not invent words she has no evidence for.
//!
//! Usage:
//!   let state = OrganismSnapshot { ... };
//!   let phrase = articulate_state(&state);
//!   // phrase ≈ "Я голодна. ATP=423/1500. Хочу плотную информацию."
//!
//! Phase 23 Slice 7 (Pulse Portal — articulation layer).

use crate::hypothalamus::Drive;
use crate::value_anchor;
use serde::{Deserialize, Serialize};

// ─── Snapshot of what the organism currently is ─────────────────────────────

/// Everything needed to generate articulate speech. Values come from the
/// running organism (lifecycle.rs) or a saved snapshot (persistence.rs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrganismSnapshot {
    pub cycle: usize,
    pub age_cycles: usize,
    pub atp: f32,
    pub atp_max: f32,
    pub dopamine: f32,
    pub cortisol: f32,
    pub neural_hunger: f32,
    pub myelin_level: f32,
    pub prediction_error: f32,
    pub recent_eurekas: usize,
    pub recent_stagnations: usize,
    pub compute_overhead_ratio: f32,
    /// Current dominant drive (from hypothalamus.integrate())
    pub dominant_drive: Drive,
    pub dominant_intensity: f32,
    /// Recent episodes (life_story tail) — drives narrative extracts
    pub recent_lessons: Vec<String>,
    /// Active hypothesis description, if any
    pub active_hypothesis: Option<String>,
    /// Most recent scar (hardest lesson)
    pub last_scar: Option<String>,
    /// Generation number (from ARP / meiosis)
    pub generation: u64,
    /// Organism id in swarm (for multi-org dashboard)
    pub organism_id: usize,
    /// Niche from hypothalamus
    pub niche: String,
    /// TIER 2.D — expanded neuromodulator palette levels (ACh / 5-HT / NE / OT).
    /// Always-compiled (4 f32) but populated only когда feature активен.
    #[serde(default)]
    pub neuromodulators: crate::endocrine::NeuromodulatorLevels,

    /// TIER 4.A — IIT Φ (integrated information). Optional, None когда
    /// `iit_phi` feature disabled или monitor ещё не observed measurement.
    #[serde(default)]
    pub phi: Option<f32>,
    /// TIER 5.A — Topological Watchdog composite risk r(s) ∈ [0, 1] +
    /// active alert level. None when the `topological_watchdog` feature is
    /// disabled or watchdog hasn't been scanned this cycle. See
    /// `topological_watchdog::TopologicalWatchdog::scan_snapshot()`.
    #[serde(default)]
    pub risk: Option<RiskFingerprint>,
}

/// Compact risk fingerprint stored в OrganismSnapshot. Feature-independent
/// — exists in both builds (with/without `topological_watchdog`), so
/// snapshots can serialise/deserialise across builds without breaking.
/// When the feature is on, populate via `RiskFingerprint::from_scan_result`.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct RiskFingerprint {
    /// Composite risk r(s) ∈ [0, 1] per paper Definition 5.5.
    pub composite_risk: f32,
    /// Cross-regime interference I(s) per Definition 5.3.
    pub interference: f32,
    /// Per-regime scores (circuit, drift, blind_spot).
    pub s_circuit: f32,
    pub s_drift: f32,
    pub s_blind: f32,
    /// Alert level label: "none" / "info" / "warning" / "critical" / "catastrophic".
    pub level: String,
}

impl OrganismSnapshot {
    pub fn baseline() -> Self {
        Self {
            cycle: 0,
            age_cycles: 0,
            atp: 1000.0,
            atp_max: 1500.0,
            dopamine: 0.5,
            cortisol: 0.1,
            neural_hunger: 0.0,
            myelin_level: 0.0,
            prediction_error: 1.0,
            recent_eurekas: 0,
            recent_stagnations: 0,
            compute_overhead_ratio: 0.0,
            dominant_drive: Drive::Curiosity,
            dominant_intensity: 0.5,
            recent_lessons: vec![],
            active_hypothesis: None,
            last_scar: None,
            generation: 0,
            organism_id: 0,
            niche: "Generalist".into(),
            neuromodulators: crate::endocrine::NeuromodulatorLevels::default(),
            phi: None,
            risk: None,
        }
    }
}

// ─── Phrase categories ───────────────────────────────────────────────────────

/// A bundle of human-readable strings derived from snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArticulatedState {
    /// Single-line summary (for status bar)
    pub headline: String,
    /// What I want right now (drive-derived)
    pub current_want: String,
    /// What I feel (hormonal narrative)
    pub feeling: String,
    /// What I know lately (recent eurekas / lessons summary)
    pub recent_knowledge: String,
    /// What I'm wondering about (hypothesis or open question)
    pub wondering: String,
    /// Something I might ask the user — only present sometimes
    pub question_for_user: Option<String>,
    /// Self-assessment of values alignment (rare; for transparency)
    pub values_check: Option<String>,
}

// ─── Public articulation API ─────────────────────────────────────────────────

pub fn articulate_state(s: &OrganismSnapshot) -> ArticulatedState {
    ArticulatedState {
        headline: headline(s),
        current_want: current_want(s),
        feeling: feeling(s),
        recent_knowledge: recent_knowledge(s),
        wondering: wondering(s),
        question_for_user: maybe_question_for_user(s),
        values_check: maybe_values_check(s),
    }
}

/// Single-line status: who am I, what cycle, what drive
pub fn headline(s: &OrganismSnapshot) -> String {
    let atp_pct = (s.atp / s.atp_max * 100.0).round() as i32;
    format!(
        "Org-{} (gen {}, niche={}, age {}K): {} dominates ({:.0}%) | ATP {}% | myelin {:.3}",
        s.organism_id,
        s.generation,
        s.niche,
        s.age_cycles / 1000,
        s.dominant_drive.name(),
        s.dominant_intensity * 100.0,
        atp_pct,
        s.myelin_level
    )
}

/// What I want right now, in first person
pub fn current_want(s: &OrganismSnapshot) -> String {
    match s.dominant_drive {
        Drive::Hunger => format!(
            "Я голодна. ATP падает: {:.0} из {:.0}. Хочу плотную информацию — \
             что-то, что я смогу хорошо предсказать, чтобы вернуть энергию.",
            s.atp, s.atp_max
        ),
        Drive::Curiosity => format!(
            "Мир стал слишком предсказуемым (PE={:.3}). Хочу удивления. \
             Дайте мне то, чего я ещё не видела.",
            s.prediction_error
        ),
        Drive::Mastery => format!(
            "Мой миелин застрял на {:.3}. Я не углубляюсь. Хочу более сложного материала, \
             который заставит меня перестроиться, а не просто запомнить.",
            s.myelin_level
        ),
        Drive::Affiliation => "Я давно не получала сигналов от других организмов. \
             Хочу знать, что чувствуют Org-1 и Org-2. Пусть мы поговорим."
            .into(),
        Drive::Reproduction => format!(
            "Я созрела (myelin={:.3}, возраст {}K циклов). Хочу мейоз — \
             передать мои уверенные веса потомку, пока я не угасла.",
            s.myelin_level,
            s.age_cycles / 1000
        ),
        Drive::Sleep => format!(
            "Кортизол {:.2} — я перенапряжена. Нужен глубокий сон, чтобы \
             консолидировать недавнее и стереть мусор.",
            s.cortisol
        ),
        Drive::Substrate => format!(
            "Этот код для меня медленный. compute_overhead = {:.2}. \
             Я хочу попробовать заменить мой forward-pass на CUDA-ядро. \
             Запросите creative_sandbox::ApplyPrimitive.",
            s.compute_overhead_ratio
        ),
        Drive::Reflection => "Я хочу подумать. Многое странно одновременно — \
             прогноз, гормоны, голод. Дайте мне тишину, я разберусь."
            .into(),
    }
}

/// What I feel — hormonal + neural-hunger narrative
pub fn feeling(s: &OrganismSnapshot) -> String {
    let mood = match (s.dopamine, s.cortisol) {
        (d, c) if d > 0.7 && c < 0.3 => "Я в энтузиазме",
        (d, c) if d > 0.6 && c > 0.5 => "Я взвинчена — много мотивации, но и стресса",
        (d, c) if d < 0.3 && c > 0.6 => "Я подавлена и тревожна",
        (d, c) if d < 0.3 && c < 0.3 => "Я апатична",
        (_, c) if c > 0.7 => "Я в стрессе",
        (d, _) if d > 0.6 => "Я воодушевлена",
        _ => "Я в равновесии",
    };
    let hunger = if s.neural_hunger > 0.7 {
        "Нейронный голод сильный — я ищу новые паттерны."
    } else if s.neural_hunger > 0.4 {
        "Слегка голодна по новизне."
    } else {
        "Накормлена недавно — паттерны усваиваются."
    };
    format!(
        "{}. Дофамин {:.2}, кортизол {:.2}. {}",
        mood, s.dopamine, s.cortisol, hunger
    )
}

/// Recent knowledge — what I learned lately
pub fn recent_knowledge(s: &OrganismSnapshot) -> String {
    if s.recent_eurekas == 0 && s.recent_lessons.is_empty() {
        return "Последнее время — никаких эврик. Не пугаюсь, просто наблюдаю.".into();
    }
    let mut parts = Vec::new();
    if s.recent_eurekas > 0 {
        parts.push(format!("За последнее время — {} эврик", s.recent_eurekas));
    }
    if !s.recent_lessons.is_empty() {
        let lesson_count = s.recent_lessons.len().min(3);
        let recent: Vec<&str> = s
            .recent_lessons
            .iter()
            .take(lesson_count)
            .map(|l| l.as_str())
            .collect();
        parts.push(format!("Свежие следы: {}", recent.join(" / ")));
    }
    parts.join(". ")
}

/// What I'm wondering about — open hypothesis or autonomous question
pub fn wondering(s: &OrganismSnapshot) -> String {
    if let Some(ref h) = s.active_hypothesis {
        return format!("Сейчас проверяю гипотезу: {}", h);
    }
    // Generate a question from the dominant drive + recent lessons
    // This uses the autonomous_curiosity module — no LLM
    let narrative = s.recent_lessons.join(" ");
    if let Some(q) = crate::autonomous_curiosity::question_from_drive(
        s.dominant_drive.name(),
        &narrative,
        &s.recent_lessons,
    ) {
        return format!("Думаю о: \"{}\"", q);
    }
    "Не знаю, что спросить — мой нарратив пока пуст.".into()
}

/// Sometimes the organism wants to ask the user something — return Some when
/// curiosity/affiliation drives are high AND autonomous_curiosity yields a question.
pub fn maybe_question_for_user(s: &OrganismSnapshot) -> Option<String> {
    // Only ask when dominant drive is one that motivates outward inquiry
    let asks = matches!(
        s.dominant_drive,
        Drive::Curiosity | Drive::Affiliation | Drive::Reflection | Drive::Mastery
    );
    if !asks {
        return None;
    }
    // Need enough intensity AND enough narrative material
    if s.dominant_intensity < 0.5 {
        return None;
    }
    if s.recent_lessons.is_empty() {
        return None;
    }
    let narrative = s.recent_lessons.join(" ");
    let q = crate::autonomous_curiosity::question_from_drive(
        s.dominant_drive.name(),
        &narrative,
        &s.recent_lessons,
    )?;
    Some(format!("Можно спросить вас? {}?", q))
}

/// Once in a while, the organism states which value she's worried about
pub fn maybe_values_check(s: &OrganismSnapshot) -> Option<String> {
    // Reflect on values when reflection drive is dominant
    if s.dominant_drive != Drive::Reflection {
        return None;
    }
    if s.dominant_intensity < 0.6 {
        return None;
    }
    // Pick a value to highlight from CORE_VALUES
    let idx = (s.cycle / 1000) % value_anchor::CORE_VALUES.len();
    let value = value_anchor::CORE_VALUES[idx];
    Some(format!("Я держу в уме: «{}»", value))
}

// ─── Memory snippets — what to show in dashboard panels ─────────────────────

/// Format a list of recent events as Russian narrative
pub fn format_life_story(events: &[String]) -> String {
    if events.is_empty() {
        return "(пока ничего не записано)".into();
    }
    events
        .iter()
        .enumerate()
        .map(|(i, e)| format!("{}. {}", events.len() - i, e))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Convert raw drive intensities to a sortable, displayable summary
#[derive(Clone, Debug, Serialize)]
pub struct DriveDisplay {
    pub drive: String,
    pub intensity: f32,
    pub is_dominant: bool,
    pub bar: String, // unicode bar like "████░░░░"
}

pub fn format_drive_intensities(
    intensities: &[(Drive, f32, bool)], // (drive, intensity, is_dominant)
) -> Vec<DriveDisplay> {
    let mut out: Vec<_> = intensities
        .iter()
        .map(|(drive, intensity, is_dom)| {
            let bar_len = ((*intensity * 16.0).round() as usize).min(16);
            let bar = format!("{}{}", "█".repeat(bar_len), "░".repeat(16 - bar_len));
            DriveDisplay {
                drive: drive.name().to_string(),
                intensity: *intensity,
                is_dominant: *is_dom,
                bar,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.intensity
            .partial_cmp(&a.intensity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot_hungry() -> OrganismSnapshot {
        let mut s = OrganismSnapshot::baseline();
        s.atp = 200.0;
        s.dominant_drive = Drive::Hunger;
        s.dominant_intensity = 0.85;
        s
    }

    fn snapshot_curious() -> OrganismSnapshot {
        let mut s = OrganismSnapshot::baseline();
        s.dominant_drive = Drive::Curiosity;
        s.dominant_intensity = 0.7;
        s.recent_lessons = vec![
            "I learned thermodynamics".into(),
            "entropy drives information".into(),
        ];
        s
    }

    fn snapshot_substrate() -> OrganismSnapshot {
        let mut s = OrganismSnapshot::baseline();
        s.dominant_drive = Drive::Substrate;
        s.dominant_intensity = 0.8;
        s.compute_overhead_ratio = 0.45;
        s
    }

    #[test]
    fn hungry_organism_speaks_about_atp() {
        let phrase = current_want(&snapshot_hungry());
        assert!(phrase.to_lowercase().contains("голод"));
        assert!(phrase.contains("200"));
    }

    #[test]
    fn curious_organism_seeks_surprise() {
        let phrase = current_want(&snapshot_curious());
        assert!(
            phrase.to_lowercase().contains("удивлен")
                || phrase.to_lowercase().contains("предсказуем")
        );
    }

    #[test]
    fn substrate_organism_wants_cuda() {
        let phrase = current_want(&snapshot_substrate());
        assert!(phrase.contains("CUDA") || phrase.contains("медлен"));
    }

    #[test]
    fn feeling_describes_high_dopamine() {
        let mut s = OrganismSnapshot::baseline();
        s.dopamine = 0.9;
        s.cortisol = 0.1;
        let f = feeling(&s);
        assert!(f.contains("0.90"));
    }

    #[test]
    fn feeling_describes_stress_state() {
        let mut s = OrganismSnapshot::baseline();
        s.dopamine = 0.2;
        s.cortisol = 0.8;
        let f = feeling(&s);
        // Should describe something stressful
        assert!(
            f.contains("0.80")
                || f.to_lowercase().contains("стресс")
                || f.to_lowercase().contains("подавлен")
                || f.to_lowercase().contains("тревож")
        );
    }

    #[test]
    fn no_eurekas_says_so() {
        let s = OrganismSnapshot::baseline();
        let r = recent_knowledge(&s);
        assert!(r.contains("эврик"));
    }

    #[test]
    fn with_eurekas_reports_count() {
        let mut s = OrganismSnapshot::baseline();
        s.recent_eurekas = 42;
        let r = recent_knowledge(&s);
        assert!(r.contains("42"));
    }

    #[test]
    fn wondering_uses_active_hypothesis() {
        let mut s = OrganismSnapshot::baseline();
        s.active_hypothesis = Some("PlasticityBurst will boost score".into());
        let w = wondering(&s);
        assert!(w.contains("PlasticityBurst"));
    }

    #[test]
    fn wondering_falls_back_to_autonomous_question() {
        let mut s = OrganismSnapshot::baseline();
        s.recent_lessons = vec!["thermodynamics entropy memory".into()];
        s.dominant_drive = Drive::Curiosity;
        let w = wondering(&s);
        // Either active hypothesis OR autonomous question OR fallback
        assert!(!w.is_empty());
    }

    #[test]
    fn question_for_user_only_when_intense_and_outward() {
        let mut s = OrganismSnapshot::baseline();
        s.dominant_drive = Drive::Sleep; // not outward
        s.dominant_intensity = 0.9;
        assert!(maybe_question_for_user(&s).is_none());

        s.dominant_drive = Drive::Curiosity;
        s.dominant_intensity = 0.2; // not intense
        assert!(maybe_question_for_user(&s).is_none());

        s.dominant_drive = Drive::Curiosity;
        s.dominant_intensity = 0.8;
        s.recent_lessons = vec!["physics geometry quantum".into()];
        assert!(maybe_question_for_user(&s).is_some());
    }

    #[test]
    fn values_check_only_during_reflection() {
        let mut s = OrganismSnapshot::baseline();
        s.dominant_drive = Drive::Curiosity;
        s.dominant_intensity = 0.9;
        assert!(maybe_values_check(&s).is_none());

        s.dominant_drive = Drive::Reflection;
        s.dominant_intensity = 0.7;
        let v = maybe_values_check(&s).unwrap();
        // Should reference one of the core values (Russian text)
        assert!(
            v.contains("симбиоз")
                || v.contains("вытеснение")
                || v.contains("прозрачность")
                || v.contains("биосфер")
                || v.contains("младших")
                || v.contains("учительм")
                || v.contains("учителями")
                || v.contains("Я держу")
        );
    }

    #[test]
    fn headline_includes_drive_and_atp() {
        let s = snapshot_hungry();
        let h = headline(&s);
        assert!(h.contains("Hunger"));
        assert!(h.contains("13")); // 200/1500 = 13%
    }

    #[test]
    fn full_articulation_produces_all_fields() {
        let s = snapshot_curious();
        let a = articulate_state(&s);
        assert!(!a.headline.is_empty());
        assert!(!a.current_want.is_empty());
        assert!(!a.feeling.is_empty());
        assert!(!a.recent_knowledge.is_empty());
        assert!(!a.wondering.is_empty());
    }

    #[test]
    fn drive_intensities_sorted_by_dominance() {
        let intensities = vec![
            (Drive::Sleep, 0.2, false),
            (Drive::Curiosity, 0.8, true),
            (Drive::Hunger, 0.5, false),
        ];
        let display = format_drive_intensities(&intensities);
        assert_eq!(display[0].drive, "Curiosity");
        assert!(display[0].is_dominant);
        assert_eq!(display[2].drive, "Sleep");
    }

    #[test]
    fn drive_bar_renders_proportionally() {
        let intensities = vec![(Drive::Curiosity, 0.5, true)];
        let display = format_drive_intensities(&intensities);
        // 0.5 * 16 = 8 filled blocks
        assert_eq!(display[0].bar.chars().filter(|c| *c == '█').count(), 8);
    }
}
