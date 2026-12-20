//! Open Questions — self-generated curiosity.
//!
//! Sprint #83 (11 May 2026).
//!
//! Hypothalamus drives + IntrinsicMotivation SELECT among options. But
//! a genius FORMULATES a question that nobody asked. This module gives
//! her the ability to generate questions from her own life history.
//!
//! Triggers:
//!   1. Recurring narrator paraphrase without eureka resolution
//!      → «Почему {pattern} повторяется без insight?»
//!   2. Gap between expected and actual myelin growth
//!      → «Почему миелин не растёт когда я ожидаю?»
//!   3. Crossed concepts that don't share a centroid yet
//!      → «Что общего у {concept_a} и {concept_b}?»
//!
//! Questions queued by priority. She can re-encounter them when drive
//! shifts to Curiosity or Reflection.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct OpenQuestion {
    pub id: u32,
    pub cycle_birth: usize,
    pub text: String,
    pub priority: f32,
    pub asked_count: u32,
    pub resolved: bool,
    pub resolution_note: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct QuestionGenerator {
    pub questions: VecDeque<OpenQuestion>,
    pub max_questions: usize,
    pub next_id: u32,
    /// Track recently observed narrator lines for repetition detection.
    pub recent_voices: VecDeque<String>,
    pub voice_window: usize,
}

impl QuestionGenerator {
    pub fn new() -> Self {
        Self {
            questions: VecDeque::with_capacity(64),
            max_questions: 64,
            next_id: 0,
            recent_voices: VecDeque::with_capacity(50),
            voice_window: 50,
        }
    }

    /// Feed a narrator line. May generate a question if pattern emerges.
    pub fn observe_voice(&mut self, cycle: usize, voice: &str) -> Option<u32> {
        self.recent_voices.push_back(voice.to_string());
        while self.recent_voices.len() > self.voice_window {
            self.recent_voices.pop_front();
        }
        // Detect repetition: count exact matches in window.
        let count = self.recent_voices.iter().filter(|&v| v == voice).count();
        if count >= 5 {
            // Generate question.
            return Some(self.generate(
                cycle,
                format!("Почему «{}» повторяется без insight?", voice),
                0.7,
            ));
        }
        None
    }

    /// Direct question creation.
    pub fn generate(&mut self, cycle: usize, text: String, priority: f32) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        let q = OpenQuestion {
            id,
            cycle_birth: cycle,
            text,
            priority,
            asked_count: 0,
            resolved: false,
            resolution_note: None,
        };
        self.questions.push_back(q);
        while self.questions.len() > self.max_questions {
            self.questions.pop_front();
        }
        id
    }

    /// Cross-concept question: «what links A and B?»
    pub fn cross_concept_question(&mut self, cycle: usize, label_a: &str, label_b: &str) -> u32 {
        self.generate(
            cycle,
            format!("Что общего у {} и {}?", label_a, label_b),
            0.5,
        )
    }

    /// Highest-priority unresolved.
    pub fn next_priority(&self) -> Option<&OpenQuestion> {
        self.questions
            .iter()
            .filter(|q| !q.resolved)
            .max_by(|a, b| {
                a.priority
                    .partial_cmp(&b.priority)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }

    /// Mark resolved with note.
    pub fn resolve(&mut self, id: u32, note: String) -> bool {
        for q in &mut self.questions {
            if q.id == id {
                q.resolved = true;
                q.resolution_note = Some(note);
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_returns_unique_ids() {
        let mut g = QuestionGenerator::new();
        let id1 = g.generate(100, "q1".into(), 0.5);
        let id2 = g.generate(200, "q2".into(), 0.6);
        assert_ne!(id1, id2);
    }

    #[test]
    fn next_priority_picks_highest() {
        let mut g = QuestionGenerator::new();
        g.generate(100, "low".into(), 0.2);
        g.generate(200, "high".into(), 0.9);
        g.generate(300, "mid".into(), 0.5);
        let next = g.next_priority().unwrap();
        assert_eq!(next.text, "high");
    }

    #[test]
    fn repetition_triggers_question() {
        let mut g = QuestionGenerator::new();
        for c in 0..10 {
            g.observe_voice(c, "повторяющаяся фраза");
        }
        assert!(g.questions.len() >= 1);
    }

    #[test]
    fn resolve_marks_resolved() {
        let mut g = QuestionGenerator::new();
        let id = g.generate(100, "x".into(), 0.5);
        assert!(g.resolve(id, "answered".into()));
        assert!(g.next_priority().is_none());
    }
}
