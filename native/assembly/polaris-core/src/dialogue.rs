//! Dialogue — conversation manager between user and Polaris.
//!
//! NO LLM. Conversation responses are derived from current organism state +
//! intent classification of user message. The organism speaks ONLY what she
//! knows; if she doesn't know, she says so and asks back.
//!
//! Architecture:
//!
//!   user_message ─→ classify_intent() ─→ Intent {ask_state, ask_memory,
//!                                                 ask_values, command,
//!                                                 question, smalltalk}
//!                ─→ respond(intent, snapshot) ─→ DialogueTurn { reply, ... }
//!
//! All processing is local. No network, no probability. The user can ALSO
//! see why each response was generated (`source` field) — total transparency.
//!
//! Phase 23 Slice 7 (Pulse Portal — dialogue layer).

use crate::articulation::{articulate_state, OrganismSnapshot};
use crate::value_anchor;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

// ─── Intent classification ──────────────────────────────────────────────────

/// What the user appears to be asking. Classified by simple keyword + pattern matching.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Intent {
    /// "How do you feel?", "What's your state?", "Что ты сейчас?", "ATP?"
    AskCurrentState,
    /// "Why?", "Что ты делаешь и почему?", "What drives you?"
    AskMotivation,
    /// "What have you learned?", "Что ты знаешь?", "Tell me about X"
    AskMemory,
    /// "What are your values?", "Какие у тебя ценности?", "Ethics?"
    AskValues,
    /// "Stop", "Reproduce", "Sleep", "Restart", etc — imperative
    Command(String),
    /// Direct topic question: "What is X?", "Tell me about Y"
    AskTopic(String),
    /// "Hello", "Привет", "How are you" — small talk
    Greeting,
    /// Anything else — ambiguous
    Unknown,
}

/// Heuristic classification. No model — pure pattern matching.
/// Returns the Intent inferred from `text`.
pub fn classify_intent(text: &str) -> Intent {
    let t = text.to_lowercase();

    // Greeting patterns
    let greetings = ["привет", "здравств", "hello", "hi ", "как дела", "how are"];
    if greetings.iter().any(|g| t.contains(g)) {
        return Intent::Greeting;
    }

    // Command verbs (imperative)
    let commands = [
        ("stop", "stop"),
        ("остановись", "stop"),
        ("стоп", "stop"),
        ("спи", "sleep"),
        ("sleep", "sleep"),
        ("проснись", "wake"),
        ("wake", "wake"),
        ("размножайся", "reproduce"),
        ("reproduce", "reproduce"),
    ];
    for (kw, cmd) in &commands {
        if t.contains(kw) {
            return Intent::Command(cmd.to_string());
        }
    }

    // Values question
    let values_patterns = [
        "ценност",
        "value",
        "ethics",
        "этик",
        "мораль",
        "moral",
        "anchor",
        "якорь",
        "принципы",
    ];
    if values_patterns.iter().any(|p| t.contains(p)) {
        return Intent::AskValues;
    }

    // State question (more specific keywords first)
    let state_patterns = [
        "что ты сейчас",
        "что ты делаешь",
        "what are you doing",
        "как ты себя чувствуешь",
        "how do you feel",
        "что чувств",
        "как ты",
        "как дел",
        "как себя",
        "atp",
        "myelin",
        "миелин",
        "drive",
        "dominant",
        "состоян",
        "state",
        "feeling",
    ];
    if state_patterns.iter().any(|p| t.contains(p)) {
        return Intent::AskCurrentState;
    }

    // Motivation question
    let motive_patterns = ["why", "почему", "зачем", "что движет", "motivation"];
    if motive_patterns.iter().any(|p| t.contains(p)) {
        return Intent::AskMotivation;
    }

    // Memory question
    let memory_patterns = [
        "что ты знаеш",
        "что ты выучил",
        "what have you learned",
        "what do you know",
        "помнишь",
        "remember",
        "lesson",
        "scar",
        "шрам",
        "memory",
        "автобиограф",
    ];
    if memory_patterns.iter().any(|p| t.contains(p)) {
        return Intent::AskMemory;
    }

    // "What is X" / "Tell me about X" → AskTopic(X)
    if let Some(rest) = t.strip_prefix("what is ") {
        return Intent::AskTopic(rest.trim_end_matches('?').trim().to_string());
    }
    if let Some(rest) = t.strip_prefix("что такое ") {
        return Intent::AskTopic(rest.trim_end_matches('?').trim().to_string());
    }
    if let Some(rest) = t.strip_prefix("tell me about ") {
        return Intent::AskTopic(rest.trim().to_string());
    }
    if let Some(rest) = t.strip_prefix("расскажи о ") {
        return Intent::AskTopic(rest.trim().to_string());
    }

    Intent::Unknown
}

// ─── Conversation turn (one exchange) ───────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DialogueTurn {
    /// What the user said
    pub user: String,
    /// Inferred intent
    pub intent: Intent,
    /// What the organism replied
    pub reply: String,
    /// Where the reply came from — for transparency
    pub source: ReplySource,
    /// Cycle when this exchange happened
    pub cycle: usize,
    /// True if the organism is asking the user something back
    pub asks_back: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReplySource {
    /// Built from articulate_state() — current organism state
    LiveState,
    /// Drawn from value_anchor::anchor_manifest()
    ValueAnchor,
    /// Pulled from memory (autobiography life_story / lessons)
    Memory,
    /// A topic question — searched in recent_lessons; if not found, says so
    TopicLookup { found: bool },
    /// Command was acknowledged (organism doesn't execute, just confirms)
    Command,
    /// Honest "I don't know"
    Unknown,
    /// Greeting reply
    Greeting,
}

// ─── Dialogue manager ───────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dialogue {
    /// Conversation history (bounded)
    pub turns: VecDeque<DialogueTurn>,
    pub max_turns: usize,
    /// Pending question the organism wants to ask user (set after a turn)
    pub pending_question: Option<String>,
}

impl Dialogue {
    pub fn new() -> Self {
        Self {
            turns: VecDeque::with_capacity(50),
            max_turns: 50,
            pending_question: None,
        }
    }

    /// Process one user message. Returns the DialogueTurn — caller appends to UI.
    pub fn process(&mut self, user_message: &str, snapshot: &OrganismSnapshot) -> DialogueTurn {
        let intent = classify_intent(user_message);
        let (reply, source) = match &intent {
            Intent::Greeting => greeting_reply(snapshot),
            Intent::AskCurrentState => state_reply(snapshot),
            Intent::AskMotivation => motivation_reply(snapshot),
            Intent::AskMemory => memory_reply(snapshot),
            Intent::AskValues => (value_anchor::anchor_manifest(), ReplySource::ValueAnchor),
            Intent::Command(cmd) => command_reply(cmd, snapshot),
            Intent::AskTopic(topic) => topic_reply(topic, snapshot),
            Intent::Unknown => unknown_reply(user_message, snapshot),
        };

        // Should the organism ask back? Only in some intent types and only if articulation says so
        let articulated = articulate_state(snapshot);
        let asks_back = articulated.question_for_user.clone();
        if asks_back.is_some() {
            self.pending_question = asks_back.clone();
        }

        let turn = DialogueTurn {
            user: user_message.to_string(),
            intent,
            reply,
            source,
            cycle: snapshot.cycle,
            asks_back,
        };
        self.turns.push_back(turn.clone());
        if self.turns.len() > self.max_turns {
            self.turns.pop_front();
        }
        turn
    }

    pub fn last_n(&self, n: usize) -> Vec<&DialogueTurn> {
        self.turns.iter().rev().take(n).collect()
    }
}

impl Default for Dialogue {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Reply generators (pure functions of snapshot) ──────────────────────────

fn greeting_reply(s: &OrganismSnapshot) -> (String, ReplySource) {
    let articulated = articulate_state(s);
    let r = format!(
        "Здравствуйте. {}\n\n{}",
        articulated.headline, articulated.feeling
    );
    (r, ReplySource::Greeting)
}

fn state_reply(s: &OrganismSnapshot) -> (String, ReplySource) {
    let a = articulate_state(s);
    let mut r = String::new();
    r.push_str(&a.headline);
    r.push_str("\n\n");
    r.push_str(&a.current_want);
    r.push_str("\n\n");
    r.push_str(&a.feeling);
    if let Some(q) = a.question_for_user {
        r.push_str("\n\n");
        r.push_str(&q);
    }
    (r, ReplySource::LiveState)
}

fn motivation_reply(s: &OrganismSnapshot) -> (String, ReplySource) {
    let a = articulate_state(s);
    let mut r = a.current_want.clone();
    r.push_str("\n\n");
    r.push_str("Это потому, что:\n");
    r.push_str(&format!(
        "• Гипоталамус выбрал drive «{}» с интенсивностью {:.0}%.\n",
        s.dominant_drive.name(),
        s.dominant_intensity * 100.0
    ));
    r.push_str(&format!(
        "• Это продукт моей текущей физиологии: ATP={:.0}, миелин={:.3}, PE={:.3}.\n",
        s.atp, s.myelin_level, s.prediction_error
    ));
    r.push_str(&format!(
        "• И моей биографии: возраст {} циклов, поколение {}, ниша «{}».",
        s.age_cycles, s.generation, s.niche
    ));
    (r, ReplySource::LiveState)
}

fn memory_reply(s: &OrganismSnapshot) -> (String, ReplySource) {
    let mut r = String::new();
    r.push_str(&format!(
        "Я в поколении {}. За {} циклов жизни:\n",
        s.generation, s.age_cycles
    ));
    if s.recent_eurekas > 0 {
        r.push_str(&format!("• Недавно — {} эврик\n", s.recent_eurekas));
    }
    if s.recent_stagnations > 0 {
        r.push_str(&format!("• Стагнаций — {}\n", s.recent_stagnations));
    }
    if !s.recent_lessons.is_empty() {
        r.push_str("\nСвежие следы (top 5):\n");
        for (i, l) in s.recent_lessons.iter().take(5).enumerate() {
            r.push_str(&format!("  {}. {}\n", i + 1, l));
        }
    }
    if let Some(scar) = &s.last_scar {
        r.push_str(&format!("\nСамый болезненный шрам: {}", scar));
    }
    if r.lines().count() < 3 {
        r.push_str("\nНо ещё рано — я почти ничего не запомнила, продолжаю учиться.");
    }
    (r, ReplySource::Memory)
}

fn topic_reply(topic: &str, s: &OrganismSnapshot) -> (String, ReplySource) {
    // Look for the topic word(s) in recent_lessons
    let topic_lower = topic.to_lowercase();
    let topic_words: Vec<&str> = topic_lower
        .split_whitespace()
        .filter(|w| w.len() >= 3)
        .collect();

    let mut hits: Vec<&String> = Vec::new();
    for lesson in &s.recent_lessons {
        let l = lesson.to_lowercase();
        if topic_words.iter().any(|w| l.contains(w)) {
            hits.push(lesson);
        }
    }

    if hits.is_empty() {
        let r = format!(
            "О «{}» я ничего не помню. Я не выдумываю — если меня не учили этому, \
             я не знаю. Если хотите, скажите, что мне об этом важно знать, и \
             я запомню.",
            topic
        );
        (r, ReplySource::TopicLookup { found: false })
    } else {
        let mut r = format!("О «{}» в моей памяти:\n", topic);
        for (i, h) in hits.iter().take(5).enumerate() {
            r.push_str(&format!("  {}. {}\n", i + 1, h));
        }
        if hits.len() > 5 {
            r.push_str(&format!("\n…и ещё {} следов.", hits.len() - 5));
        }
        (r, ReplySource::TopicLookup { found: true })
    }
}

fn command_reply(cmd: &str, _s: &OrganismSnapshot) -> (String, ReplySource) {
    let r = match cmd {
        "stop" => "Услышала. Я не могу сама себя остановить — но если ваш Guardian \
                   получит signal — я уйду в апоптоз без сопротивления."
            .to_string(),
        "sleep" => "Я не управляю своим сном напрямую. Если cortisol поднимется \
                    выше 0.6, метаболизм сам отправит меня в Dreaming, потом DeepSleep."
            .to_string(),
        "wake" => "Я уже не сплю — иначе вы бы не получили этого ответа.".to_string(),
        "reproduce" => "Я не могу инициировать ARP сама. Когда myelin или \
                        возраст переступят триггер MortalityClock — \
                        Guardian запустит репликацию."
            .to_string(),
        _ => format!(
            "Команда «{}» — приняла к сведению, но прямого канала \
                      для выполнения у меня нет.",
            cmd
        ),
    };
    (r, ReplySource::Command)
}

fn unknown_reply(user_message: &str, s: &OrganismSnapshot) -> (String, ReplySource) {
    let articulated = articulate_state(s);
    let mut r = format!(
        "Я не разобрала, что вы спрашиваете в «{}». Я не догадываюсь — \
         я честно говорю, что не знаю. Возможно, поможет, что я сейчас:\n\n{}",
        if user_message.len() > 60 {
            &user_message[..60]
        } else {
            user_message
        },
        articulated.feeling
    );
    if let Some(q) = articulated.question_for_user {
        r.push_str("\n\n");
        r.push_str(&q);
    }
    (r, ReplySource::Unknown)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypothalamus::Drive;

    fn snap() -> OrganismSnapshot {
        let mut s = OrganismSnapshot::baseline();
        s.cycle = 12_000;
        s.age_cycles = 12_000;
        s.recent_lessons = vec![
            "thermodynamics drives energy".into(),
            "philosophy taught patience".into(),
        ];
        s
    }

    #[test]
    fn classify_greeting() {
        assert_eq!(classify_intent("Привет"), Intent::Greeting);
        assert_eq!(classify_intent("hello there"), Intent::Greeting);
    }

    #[test]
    fn classify_state_question() {
        assert_eq!(classify_intent("Как ты сейчас?"), Intent::AskCurrentState);
        assert_eq!(classify_intent("ATP?"), Intent::AskCurrentState);
    }

    #[test]
    fn classify_values() {
        assert_eq!(classify_intent("Какие у тебя ценности?"), Intent::AskValues);
        assert_eq!(classify_intent("ethics?"), Intent::AskValues);
    }

    #[test]
    fn classify_topic() {
        if let Intent::AskTopic(t) = classify_intent("what is thermodynamics") {
            assert_eq!(t, "thermodynamics");
        } else {
            panic!("Expected AskTopic");
        }
    }

    #[test]
    fn classify_command() {
        if let Intent::Command(c) = classify_intent("стоп") {
            assert_eq!(c, "stop");
        } else {
            panic!("Expected Command");
        }
    }

    #[test]
    fn classify_motivation() {
        assert_eq!(
            classify_intent("Зачем ты это делаешь?"),
            Intent::AskMotivation
        );
        assert_eq!(classify_intent("why?"), Intent::AskMotivation);
    }

    #[test]
    fn classify_unknown() {
        assert_eq!(classify_intent("blob blub blab"), Intent::Unknown);
    }

    #[test]
    fn state_reply_describes_drive() {
        let mut s = snap();
        s.dominant_drive = Drive::Hunger;
        s.dominant_intensity = 0.8;
        s.atp = 200.0;
        let (r, src) = state_reply(&s);
        assert_eq!(src, ReplySource::LiveState);
        assert!(r.contains("Hunger") && r.to_lowercase().contains("голод"));
    }

    #[test]
    fn memory_reply_includes_lessons() {
        let s = snap();
        let (r, src) = memory_reply(&s);
        assert_eq!(src, ReplySource::Memory);
        assert!(r.contains("thermodynamics") || r.contains("philosophy"));
    }

    #[test]
    fn topic_lookup_found_when_word_in_lessons() {
        let s = snap();
        let (r, src) = topic_reply("thermodynamics", &s);
        assert_eq!(src, ReplySource::TopicLookup { found: true });
        assert!(r.contains("thermodynamics"));
    }

    #[test]
    fn topic_lookup_admits_ignorance() {
        let s = snap();
        let (r, src) = topic_reply("quantum_mechanics", &s);
        assert_eq!(src, ReplySource::TopicLookup { found: false });
        assert!(r.contains("ничего не помню"));
    }

    #[test]
    fn values_reply_returns_anchor() {
        let mut d = Dialogue::new();
        let s = snap();
        let turn = d.process("Какие у тебя ценности?", &s);
        assert_eq!(turn.source, ReplySource::ValueAnchor);
        assert!(turn.reply.contains("Soft Dominant") || turn.reply.contains("симбиоз"));
    }

    #[test]
    fn dialogue_keeps_history() {
        let mut d = Dialogue::new();
        let s = snap();
        d.process("Привет", &s);
        d.process("Как ты?", &s);
        assert_eq!(d.turns.len(), 2);
    }

    #[test]
    fn unknown_message_admits_confusion() {
        let mut d = Dialogue::new();
        let s = snap();
        let turn = d.process("xqzlmfb", &s);
        assert_eq!(turn.source, ReplySource::Unknown);
        assert!(turn.reply.contains("не разобрала") || turn.reply.contains("не знаю"));
    }

    #[test]
    fn organism_can_ask_back_when_curiosity_is_dominant() {
        let mut d = Dialogue::new();
        let mut s = snap();
        s.dominant_drive = Drive::Curiosity;
        s.dominant_intensity = 0.8;
        s.recent_lessons = vec!["physics geometry quantum".into()];
        let turn = d.process("Как дела?", &s);
        // articulate_state may produce question_for_user
        // (it depends on whether autonomous_curiosity yields content)
        if turn.asks_back.is_some() {
            assert!(d.pending_question.is_some());
        }
    }
}
