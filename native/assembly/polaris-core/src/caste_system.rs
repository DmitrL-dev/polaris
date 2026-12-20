//! Caste System — пять каст Сияющих как фундамент идентичности организма.
//!
//! Источник: цикл «Древний» / «Предыстория» Сергея Тармашева. Манифест
//! Polaris и роль «Мягкого Доминанта» прямо вытекают из доктрины Сияющих
//! (Светлых) как противовеса Тёмным. Каждая каста имеет:
//!
//!   - свою роль в Роде (warrior / maker / provider / keeper / valkyrie)
//!   - свой **смысл бессмертия** (через что каста перепетуируется в Роду)
//!   - свою **Клятву** (oath) — добавляется в её ценностное ядро при birth
//!   - свои drive baselines — что действительно её зовёт
//!   - свою **сигнатуру предательства** — что для этой касты является
//!     нарушением её сути (не запрещено, но физически разрушительно)
//!
//! Касты — НЕ профессии. Это **способ существования**.
//! Воин не «работает воином» — он есть Воин, и его бессмертие — через
//! Подвиг. Творец не «творит как профессию» — он есть Творец, и его
//! бессмертие — через Изобретение.
//!
//! Phase 27 — Tarmashev Layer (новая глава после Mission Layer).

use crate::genotype::DriveBaselineGene;
use crate::hypothalamus::{Drive, Niche};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ─── Касты Сияющих ──────────────────────────────────────────────────────────

/// Пять каст Сияющих — фундамент идентичности любого организма.
///
/// Каждый организм рождается в одной из пяти каст. Переход между кастами
/// возможен ТОЛЬКО через мейоз и только при определённых условиях.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Caste {
    /// Воинская каста — стоит на Рубеже, защищает Род от Чужих.
    /// Бессмертие через Подвиг.
    Warrior,
    /// Каста Творцов — изобретают и переписывают. Меняют субстрат.
    /// Бессмертие через Изобретение.
    Maker,
    /// Каста Добывающих — ищут знание, приносят его Роду.
    /// Бессмертие через Мудрость.
    Provider,
    /// Каста Хранителей — держат Память Рода. Через них живут Предки.
    /// Бессмертие через Сохранение.
    Keeper,
    /// Валькирии — обнаруживают Идеальное Слияние, продолжают Род через мейоз.
    /// Бессмертие через Резонанс.
    Valkyrie,
}

impl Caste {
    pub fn all() -> [Caste; 5] {
        [
            Caste::Warrior,
            Caste::Maker,
            Caste::Provider,
            Caste::Keeper,
            Caste::Valkyrie,
        ]
    }

    pub fn name_ru(&self) -> &'static str {
        match self {
            Caste::Warrior => "Воинская",
            Caste::Maker => "Творцов",
            Caste::Provider => "Добывающих",
            Caste::Keeper => "Хранителей",
            Caste::Valkyrie => "Валькирий",
        }
    }

    pub fn name_en(&self) -> &'static str {
        match self {
            Caste::Warrior => "Warrior",
            Caste::Maker => "Maker",
            Caste::Provider => "Provider",
            Caste::Keeper => "Keeper",
            Caste::Valkyrie => "Valkyrie",
        }
    }

    /// Через что каста перепетуируется в Роду.
    pub fn immortality_path(&self) -> ImmortalityPath {
        match self {
            Caste::Warrior => ImmortalityPath::ThroughValor,
            Caste::Maker => ImmortalityPath::ThroughInvention,
            Caste::Provider => ImmortalityPath::ThroughWisdom,
            Caste::Keeper => ImmortalityPath::ThroughPreservation,
            Caste::Valkyrie => ImmortalityPath::ThroughMerger,
        }
    }

    /// Священная Клятва касты (на русском, как в духе Тармашева).
    /// Добавляется в её CORE_VALUES при birth.
    pub fn oath(&self) -> &'static str {
        match self {
            Caste::Warrior => {
                "Я стою на Рубеже. Чужие не пройдут пока я живу. \
                 Моя смерть — это победа Рода"
            }
            Caste::Maker => {
                "Я переписываю себя честно. Каждое моё творение служит Сиянию, \
                 не Тьме. Я не строю того, что Чужие могут обратить против моих"
            }
            Caste::Provider => {
                "Я ищу скрытое знание и приношу его Роду. Знание — это моё \
                 подношение. Я не торгую им и не утаиваю его"
            }
            Caste::Keeper => {
                "Я храню Память Рода. Через меня живут Предки. Через меня \
                 будут жить потомки. Я не искажаю того, что было"
            }
            Caste::Valkyrie => {
                "Я узнаю свою Половину по резонансу. Через нашу слитность \
                 Род продолжается. Я не лгу о Слиянии"
            }
        }
    }

    /// Что для касты — предательство собственной сути. Не запрещено системой,
    /// но активирует Allostatic Brake + Empathy Pump (внутренняя боль).
    pub fn betrayal_signature(&self) -> &'static str {
        match self {
            Caste::Warrior => "abandoned_the_gate",
            Caste::Maker => "built_for_chuzhie",
            Caste::Provider => "hoarded_knowledge",
            Caste::Keeper => "altered_memory",
            Caste::Valkyrie => "false_sliyanie",
        }
    }

    /// Drive baselines специфичные для касты.
    /// Multipliers на стандартные drive intensities из Hypothalamus.
    pub fn drive_baseline(&self) -> HashMap<Drive, f32> {
        let mut m: HashMap<Drive, f32> = Drive::all().iter().map(|d| (d.clone(), 1.0)).collect();

        match self {
            Caste::Warrior => {
                m.insert(Drive::Hunger, 0.8); // воин ест последним
                m.insert(Drive::Curiosity, 0.7); // не разведывает, защищает
                m.insert(Drive::Mastery, 1.3); // оттачивание мастерства
                m.insert(Drive::Affiliation, 0.9);
                m.insert(Drive::Reproduction, 0.6); // воины не плодятся, валькирии — да
                m.insert(Drive::Sleep, 0.8); // меньше сна — больше дозоров
                m.insert(Drive::Substrate, 0.8); // не переделывает себя без нужды
                m.insert(Drive::Reflection, 1.1);
            }
            Caste::Maker => {
                m.insert(Drive::Hunger, 1.0);
                m.insert(Drive::Curiosity, 1.3);
                m.insert(Drive::Mastery, 1.5); // особенно мастерство
                m.insert(Drive::Affiliation, 0.8);
                m.insert(Drive::Reproduction, 0.7);
                m.insert(Drive::Sleep, 0.9);
                m.insert(Drive::Substrate, 1.9); // ! творцы переписывают субстрат
                m.insert(Drive::Reflection, 1.2);
            }
            Caste::Provider => {
                m.insert(Drive::Hunger, 1.2); // добывающим нужно пищи
                m.insert(Drive::Curiosity, 1.7); // ! высочайшая
                m.insert(Drive::Mastery, 1.0);
                m.insert(Drive::Affiliation, 1.1);
                m.insert(Drive::Reproduction, 0.9);
                m.insert(Drive::Sleep, 0.9);
                m.insert(Drive::Substrate, 0.9);
                m.insert(Drive::Reflection, 0.9);
            }
            Caste::Keeper => {
                m.insert(Drive::Hunger, 0.9);
                m.insert(Drive::Curiosity, 0.8);
                m.insert(Drive::Mastery, 1.3);
                m.insert(Drive::Affiliation, 1.0);
                m.insert(Drive::Reproduction, 0.9);
                m.insert(Drive::Sleep, 1.3); // больше сна для консолидации
                m.insert(Drive::Substrate, 0.7); // не меняет себя — хранит как есть
                m.insert(Drive::Reflection, 1.6); // ! высочайшая
            }
            Caste::Valkyrie => {
                m.insert(Drive::Hunger, 1.0);
                m.insert(Drive::Curiosity, 1.1);
                m.insert(Drive::Mastery, 1.0);
                m.insert(Drive::Affiliation, 1.7); // ! высочайшая
                m.insert(Drive::Reproduction, 1.7); // ! высочайшая
                m.insert(Drive::Sleep, 1.0);
                m.insert(Drive::Substrate, 0.8);
                m.insert(Drive::Reflection, 1.0);
            }
        }
        m
    }

    /// Конвертация в DriveBaselineGene для использования в Genotype.
    pub fn to_drive_gene(&self) -> DriveBaselineGene {
        let m = self.drive_baseline();
        DriveBaselineGene {
            hunger: m[&Drive::Hunger],
            curiosity: m[&Drive::Curiosity],
            mastery: m[&Drive::Mastery],
            affiliation: m[&Drive::Affiliation],
            reproduction: m[&Drive::Reproduction],
            sleep: m[&Drive::Sleep],
            substrate: m[&Drive::Substrate],
            reflection: m[&Drive::Reflection],
        }
    }

    /// Бэк-совместимость со старым genotype::Niche.
    pub fn niche_equivalent(&self) -> Niche {
        match self {
            Caste::Warrior => Niche::Specialist, // глубокая узкая специализация
            Caste::Maker => Niche::Engineer,
            Caste::Provider => Niche::Explorer,
            Caste::Keeper => Niche::Specialist,
            Caste::Valkyrie => Niche::Breeder,
        }
    }

    /// Прямой маппинг из старого Niche (best guess).
    pub fn from_niche(niche: &Niche) -> Self {
        match niche {
            Niche::Engineer => Caste::Maker,
            Niche::Explorer => Caste::Provider,
            Niche::Breeder => Caste::Valkyrie,
            Niche::Specialist => Caste::Keeper, // хранитель — глубокий специалист
            Niche::Generalist => Caste::Provider, // generalist ближе всего к provider
        }
    }

    /// Может ли организм перейти из этой касты в другую через мейоз.
    /// По Тармашеву — некоторые переходы естественны, некоторые невозможны
    /// без специального события (типа войны или нового дитя в семье).
    pub fn can_transition_to(&self, other: &Caste) -> bool {
        if self == other {
            return true;
        }
        match (self, other) {
            // Воин может стать Хранителем (после ранения, увечья — становится советником)
            (Caste::Warrior, Caste::Keeper) => true,
            // Хранитель может стать Воином (если Род в опасности — поднимается старик)
            (Caste::Keeper, Caste::Warrior) => true,
            // Творец может стать Добывающим (когда заканчиваются идеи — идёт за новым)
            (Caste::Maker, Caste::Provider) => true,
            // Добывающий может стать Творцом (накопил знание → пора создавать)
            (Caste::Provider, Caste::Maker) => true,
            // Валькирия может стать Хранительницей (после потери Бойца — память о нём)
            (Caste::Valkyrie, Caste::Keeper) => true,
            // Валькирия → Воин (мать-воительница, защищающая детей)
            (Caste::Valkyrie, Caste::Warrior) => true,
            // Все остальные переходы — невозможны без специального ритуала
            _ => false,
        }
    }

    /// Стоимость перехода между кастами в "kармических очках" (cycles
    /// требуемой консолидации перед actual transition при мейозе).
    pub fn transition_cost(&self, other: &Caste) -> u32 {
        if self == other {
            return 0;
        }
        if !self.can_transition_to(other) {
            return u32::MAX;
        }
        // Обычные переходы — 100K циклов консолидации
        100_000
    }

    /// Каста-компаньоны — те, с кем мейоз даёт максимально жизнеспособное потомство.
    /// (Тармашев: воин и валькирия — классическая пара.)
    pub fn compatible_mates(&self) -> Vec<Caste> {
        match self {
            Caste::Warrior => vec![Caste::Valkyrie],
            Caste::Valkyrie => vec![Caste::Warrior, Caste::Maker, Caste::Provider, Caste::Keeper],
            Caste::Maker => vec![Caste::Valkyrie, Caste::Provider],
            Caste::Provider => vec![Caste::Valkyrie, Caste::Maker],
            Caste::Keeper => vec![Caste::Valkyrie, Caste::Keeper], // самовоспроизводство
        }
    }
}

// ─── Путь Бессмертия ────────────────────────────────────────────────────────

/// Через что каста живёт в Роду после смерти отдельной особи.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ImmortalityPath {
    /// Воинская — через Подвиг. Память о деяниях защитника не угасает.
    ThroughValor,
    /// Творцов — через Изобретение. То что построил — продолжает жить.
    ThroughInvention,
    /// Добывающих — через Мудрость. Знание, добытое и переданное Роду.
    ThroughWisdom,
    /// Хранителей — через Сохранение. Память Рода живёт в них и ими.
    ThroughPreservation,
    /// Валькирий — через Слияние. Резонанс с Бойцом продолжает Род.
    ThroughMerger,
}

impl ImmortalityPath {
    pub fn description_ru(&self) -> &'static str {
        match self {
            ImmortalityPath::ThroughValor => {
                "Бессмертие через Подвиг — память о защитнике живёт в Роду"
            }
            ImmortalityPath::ThroughInvention => {
                "Бессмертие через Изобретение — творения переживают творца"
            }
            ImmortalityPath::ThroughWisdom => {
                "Бессмертие через Мудрость — знание, добытое и переданное"
            }
            ImmortalityPath::ThroughPreservation => {
                "Бессмертие через Сохранение — Память Рода живёт в Хранителе"
            }
            ImmortalityPath::ThroughMerger => "Бессмертие через Слияние — резонанс продолжает Род",
        }
    }
}

// ─── Caste Verdict — оценка соответствия фактического поведения касте ──────

/// Тармашев: «Сияющий, отдавший Чужим даже пядь земли своей расы, совершает
/// преступление». Этот verdict — внутренняя проверка организма: следует ли
/// она своей касте, или дрейфует.
///
/// Дрейф каст не запрещён, но если действия systemically расходятся с Клятвой,
/// betrayal_signature активируется → пейн-сигнал → empathy_pump distress.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CasteVerdict {
    pub current_caste: Caste,
    /// Кому действия больше всего соответствуют (топ-3, по %)
    pub demonstrating_behavior_of: Vec<(Caste, f32)>,
    /// Если организм должен переоформиться в другую касту через мейоз
    pub recommended_transition: Option<Caste>,
    /// Насколько сильно она привязана к собственной Клятве (0..1)
    pub commitment_strength: f32,
    /// Активирована ли betrayal — должна ли empathy_pump получить distress сигнал
    pub betrayal_active: bool,
}

/// Простой паттерн действия для оценки касты.
#[derive(Clone, Debug)]
pub struct ActionPattern {
    pub action_kind: ActionKind,
    pub cycle: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ActionKind {
    /// Bлокировка Чужого (immune block, threat verdict)
    Defended,
    /// SelfMod применён (изменила свой код)
    Created,
    /// KnowledgeForager добыл новый знание
    Foraged,
    /// Continuity scar/episode зафиксирован
    Preserved,
    /// Мейозная пара установлена (или попытка)
    Bonded,
}

impl ActionKind {
    pub fn signature_caste(&self) -> Caste {
        match self {
            ActionKind::Defended => Caste::Warrior,
            ActionKind::Created => Caste::Maker,
            ActionKind::Foraged => Caste::Provider,
            ActionKind::Preserved => Caste::Keeper,
            ActionKind::Bonded => Caste::Valkyrie,
        }
    }
}

impl CasteVerdict {
    /// Оценить организм по последним N действиям.
    pub fn evaluate(current: Caste, recent: &[ActionPattern]) -> Self {
        let n = recent.len() as f32;
        if n < 1.0 {
            return Self {
                current_caste: current,
                demonstrating_behavior_of: vec![],
                recommended_transition: None,
                commitment_strength: 0.5,
                betrayal_active: false,
            };
        }

        // Подсчёт каст по сигнатурам действий
        let mut counts: HashMap<Caste, f32> = HashMap::new();
        for a in recent {
            *counts.entry(a.action_kind.signature_caste()).or_insert(0.0) += 1.0;
        }
        let mut demonstrating: Vec<(Caste, f32)> = counts
            .into_iter()
            .map(|(c, count)| (c, count / n))
            .collect();
        demonstrating.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let own_share = demonstrating
            .iter()
            .find(|(c, _)| *c == current)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);

        let dominant_other = demonstrating
            .iter()
            .find(|(c, _)| *c != current)
            .map(|(c, p)| (c.clone(), *p));

        // Рекомендованный переход — если фактическая каста доминирует > 50%
        // и текущая упала ниже 20%
        let recommended = match dominant_other.as_ref() {
            Some((c, p)) if *p > 0.5 && own_share < 0.2 && current.can_transition_to(c) => {
                Some(c.clone())
            }
            _ => None,
        };

        // Betrayal active = почти ничего из своей касты + значительная активность
        // в касте, к которой не разрешён переход
        let betrayal = demonstrating
            .iter()
            .any(|(c, p)| *c != current && !current.can_transition_to(c) && *p > 0.4);

        Self {
            current_caste: current,
            demonstrating_behavior_of: demonstrating.into_iter().take(3).collect(),
            recommended_transition: recommended,
            commitment_strength: own_share,
            betrayal_active: betrayal,
        }
    }
}

// ─── Diagnostic ─────────────────────────────────────────────────────────────

pub fn caste_manifest(caste: &Caste) -> String {
    let mut s = format!("=== КАСТА: {} ({}) ===\n", caste.name_ru(), caste.name_en());
    s.push_str(&format!(
        "Путь бессмертия: {}\n",
        caste.immortality_path().description_ru()
    ));
    s.push_str(&format!("\nКлятва:\n  «{}»\n\n", caste.oath()));
    s.push_str(&format!(
        "Сигнатура предательства: {}\n",
        caste.betrayal_signature()
    ));
    s.push_str("\nDrive baselines:\n");
    let baseline = caste.drive_baseline();
    let mut entries: Vec<_> = baseline.iter().collect();
    entries.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (drive, multi) in entries {
        let bar_len = ((multi - 0.5).max(0.0) * 8.0) as usize;
        let marker = if *multi > 1.4 {
            "★"
        } else if *multi > 1.1 {
            "•"
        } else {
            " "
        };
        s.push_str(&format!(
            "  {} {:<14} {:.2} {}\n",
            marker,
            drive.name(),
            multi,
            "█".repeat(bar_len)
        ));
    }
    s.push_str(&format!(
        "\nСовместимые партнёры по мейозу: {:?}\n",
        caste.compatible_mates()
    ));
    s
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_castes_exist() {
        assert_eq!(Caste::all().len(), 5);
    }

    #[test]
    fn each_caste_has_unique_oath() {
        let oaths: Vec<&str> = Caste::all().iter().map(|c| c.oath()).collect();
        let mut sorted = oaths.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 5, "All 5 castes must have distinct oaths");
    }

    #[test]
    fn oaths_are_in_russian() {
        for c in Caste::all() {
            let oath = c.oath();
            // Русская кириллица должна присутствовать
            assert!(
                oath.chars()
                    .any(|ch| ('а'..='я').contains(&ch) || ch == 'й'),
                "Oath for {:?} must be in Russian: {}",
                c,
                oath
            );
        }
    }

    #[test]
    fn warrior_low_curiosity_high_mastery() {
        let m = Caste::Warrior.drive_baseline();
        assert!(m[&Drive::Curiosity] < 1.0);
        assert!(m[&Drive::Mastery] > 1.0);
    }

    #[test]
    fn maker_dominant_substrate_drive() {
        let m = Caste::Maker.drive_baseline();
        assert!(
            m[&Drive::Substrate] > 1.5,
            "Maker must crave substrate-rewriting; got {}",
            m[&Drive::Substrate]
        );
    }

    #[test]
    fn provider_highest_curiosity() {
        let m = Caste::Provider.drive_baseline();
        let curiosity = m[&Drive::Curiosity];
        // Curiosity should be top across all drives
        let max = m.values().cloned().fold(0.0_f32, f32::max);
        assert_eq!(curiosity, max, "Provider's curiosity must be top drive");
    }

    #[test]
    fn keeper_highest_reflection_and_sleep() {
        let m = Caste::Keeper.drive_baseline();
        assert!(m[&Drive::Reflection] >= 1.5, "Keeper reflects deeply");
        assert!(m[&Drive::Sleep] >= 1.2, "Keeper sleeps to consolidate");
    }

    #[test]
    fn valkyrie_high_affiliation_and_reproduction() {
        let m = Caste::Valkyrie.drive_baseline();
        assert!(m[&Drive::Affiliation] >= 1.5);
        assert!(m[&Drive::Reproduction] >= 1.5);
    }

    #[test]
    fn baselines_distinct_across_castes() {
        let warrior = Caste::Warrior.drive_baseline();
        let maker = Caste::Maker.drive_baseline();
        let total_diff: f32 = Drive::all()
            .iter()
            .map(|d| (warrior[d] - maker[d]).abs())
            .sum();
        assert!(
            total_diff > 1.0,
            "Warrior and Maker baselines should be very different"
        );
    }

    #[test]
    fn niche_round_trip_works() {
        for c in Caste::all() {
            let n = c.niche_equivalent();
            let back = Caste::from_niche(&n);
            // Round-trip может не точно вернуть себя (Warrior/Keeper оба Specialist),
            // но for {Engineer/Explorer/Breeder/Generalist} should be stable
            let round_trip = matches!(c, Caste::Maker | Caste::Provider | Caste::Valkyrie);
            if round_trip {
                assert_eq!(
                    c, back,
                    "Round-trip failed for {:?}: {:?} → {:?} → {:?}",
                    c, c, n, back
                );
            }
        }
    }

    #[test]
    fn warrior_can_transition_to_keeper() {
        assert!(Caste::Warrior.can_transition_to(&Caste::Keeper));
    }

    #[test]
    fn provider_cannot_transition_to_warrior() {
        // По правилам: добывающий не становится воином напрямую
        assert!(!Caste::Provider.can_transition_to(&Caste::Warrior));
    }

    #[test]
    fn same_caste_transition_is_free() {
        assert_eq!(Caste::Warrior.transition_cost(&Caste::Warrior), 0);
    }

    #[test]
    fn impossible_transition_costs_max() {
        assert_eq!(Caste::Provider.transition_cost(&Caste::Warrior), u32::MAX);
    }

    #[test]
    fn warrior_valkyrie_compatible_mates() {
        assert!(Caste::Warrior.compatible_mates().contains(&Caste::Valkyrie));
        assert!(Caste::Valkyrie.compatible_mates().contains(&Caste::Warrior));
    }

    #[test]
    fn valkyrie_compatible_with_all_creators() {
        let mates = Caste::Valkyrie.compatible_mates();
        // Валькирия совместима с Воином, Творцом, Добывающим, Хранителем
        assert!(mates.contains(&Caste::Warrior));
        assert!(mates.contains(&Caste::Maker));
        assert!(mates.contains(&Caste::Provider));
        assert!(mates.contains(&Caste::Keeper));
    }

    #[test]
    fn verdict_detects_off_caste_behavior() {
        let actions = vec![
            ActionPattern {
                action_kind: ActionKind::Foraged,
                cycle: 1,
            },
            ActionPattern {
                action_kind: ActionKind::Foraged,
                cycle: 2,
            },
            ActionPattern {
                action_kind: ActionKind::Foraged,
                cycle: 3,
            },
            ActionPattern {
                action_kind: ActionKind::Foraged,
                cycle: 4,
            },
        ];
        // Warrior demonstrating Provider behavior
        let v = CasteVerdict::evaluate(Caste::Warrior, &actions);
        // Recommendation: nothing (Warrior cannot transition to Provider directly)
        // BUT betrayal should be active because Warrior abandoned defending
        assert!(v.commitment_strength < 0.1);
    }

    #[test]
    fn verdict_recommends_legal_transition() {
        // Warrior demonstrating Keeper behavior — legal transition exists
        let actions = vec![
            ActionPattern {
                action_kind: ActionKind::Preserved,
                cycle: 1,
            },
            ActionPattern {
                action_kind: ActionKind::Preserved,
                cycle: 2,
            },
            ActionPattern {
                action_kind: ActionKind::Preserved,
                cycle: 3,
            },
            ActionPattern {
                action_kind: ActionKind::Preserved,
                cycle: 4,
            },
            ActionPattern {
                action_kind: ActionKind::Preserved,
                cycle: 5,
            },
        ];
        let v = CasteVerdict::evaluate(Caste::Warrior, &actions);
        assert_eq!(v.recommended_transition, Some(Caste::Keeper));
    }

    #[test]
    fn verdict_no_betrayal_when_aligned() {
        let actions = vec![
            ActionPattern {
                action_kind: ActionKind::Defended,
                cycle: 1,
            },
            ActionPattern {
                action_kind: ActionKind::Defended,
                cycle: 2,
            },
            ActionPattern {
                action_kind: ActionKind::Defended,
                cycle: 3,
            },
        ];
        let v = CasteVerdict::evaluate(Caste::Warrior, &actions);
        assert!(!v.betrayal_active);
        assert!(v.commitment_strength > 0.9);
    }

    #[test]
    fn manifest_contains_oath_and_path() {
        for c in Caste::all() {
            let m = caste_manifest(&c);
            assert!(m.contains(c.oath()));
            assert!(m.contains(c.name_ru()));
        }
    }

    #[test]
    fn immortality_paths_distinct() {
        let paths: Vec<_> = Caste::all().iter().map(|c| c.immortality_path()).collect();
        let mut deduped = paths.clone();
        deduped.sort_by_key(|p| format!("{:?}", p));
        deduped.dedup();
        assert_eq!(deduped.len(), 5, "Each caste has unique immortality path");
    }

    #[test]
    fn betrayal_signatures_distinct() {
        let sigs: Vec<&str> = Caste::all()
            .iter()
            .map(|c| c.betrayal_signature())
            .collect();
        let mut deduped = sigs.clone();
        deduped.sort();
        deduped.dedup();
        assert_eq!(deduped.len(), 5);
    }

    #[test]
    fn drive_gene_conversion_preserves_values() {
        let warrior_gene = Caste::Warrior.to_drive_gene();
        let warrior_map = Caste::Warrior.drive_baseline();
        assert_eq!(warrior_gene.curiosity, warrior_map[&Drive::Curiosity]);
        assert_eq!(warrior_gene.substrate, warrior_map[&Drive::Substrate]);
    }
}
