//! Autonomous Curiosity — LLM-free question generator.
//!
//! Replaces `CuriosityEngine::build_question_prompt` (which sends to external
//! LLM) with a local algorithm that derives a search query from the organism's
//! own narrative + recent prediction errors.
//!
//! Algorithm:
//!   1. Tokenize recent life_story entries (whitespace + punctuation split).
//!   2. Filter stop words (RU + EN).
//!   3. Score each surviving token by:
//!        novelty  = 1 / (frequency_in_corpus + 1)   [needs corpus stats]
//!        salience = log(1 + length_in_chars)        [proxy for content-word]
//!   4. Pick top 3 tokens by salience+novelty composite.
//!   5. Join into a query string — that's the question.
//!
//! For Phase 23, we use a simplified frequency heuristic: rare tokens within
//! the recent narrative are preferred (no corpus stats needed). When integrated
//! with knowledge_forager, real corpus frequencies can be plugged in.

use std::collections::HashMap;

const STOP_WORDS_RU: &[&str] = &[
    "и",
    "в",
    "не",
    "на",
    "я",
    "что",
    "с",
    "по",
    "это",
    "к",
    "но",
    "а",
    "за",
    "из",
    "от",
    "до",
    "у",
    "о",
    "так",
    "же",
    "был",
    "была",
    "было",
    "быть",
    "его",
    "её",
    "их",
    "мой",
    "моя",
    "себя",
    "себе",
    "собой",
    "тебе",
    "вас",
    "вы",
    "мы",
    "они",
    "он",
    "она",
    "оно",
    "ты",
    "ну",
    "ли",
    "то",
    "те",
    "если",
    "когда",
    "тогда",
    "уже",
    "ещё",
    "только",
    "там",
    "тут",
    "здесь",
    "очень",
    "более",
    "менее",
    "как",
    "чем",
    "что-то",
    "кто",
    "где",
    "куда",
];

const STOP_WORDS_EN: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "must",
    "shall", "and", "but", "or", "if", "then", "else", "when", "where", "what", "who", "whom",
    "whose", "which", "why", "how", "this", "that", "these", "those", "i", "you", "he", "she",
    "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
    "their", "of", "to", "in", "for", "with", "by", "at", "on", "from", "as", "about", "into",
    "through", "between", "no", "not", "only", "very", "so", "such", "much", "more",
];

const MIN_TOKEN_LEN: usize = 3;
const MAX_TOKEN_LEN: usize = 30;
const MAX_QUERY_TOKENS: usize = 4;

/// Generate a Wikipedia-search-friendly query from the organism's narrative.
/// Returns None if the narrative is too sparse to derive a meaningful question.
pub fn question_from_narrative(narrative: &str, recent_lessons: &[String]) -> Option<String> {
    // Concatenate everything that's recent
    let mut corpus = String::with_capacity(narrative.len() + 256);
    corpus.push_str(narrative);
    for lesson in recent_lessons.iter().take(5) {
        corpus.push(' ');
        corpus.push_str(lesson);
    }

    let tokens = tokenize(&corpus);
    if tokens.is_empty() {
        return None;
    }

    let scored = score_tokens(&tokens);
    if scored.is_empty() {
        return None;
    }

    let top: Vec<&String> = scored
        .iter()
        .take(MAX_QUERY_TOKENS)
        .map(|(t, _)| t)
        .collect();

    if top.is_empty() {
        return None;
    }
    Some(top.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" "))
}

/// Generate a question prefixed by a Drive-specific framing.
/// E.g. dominant=Curiosity → "what is X Y Z"; dominant=Mastery → "advanced X Y Z"
pub fn question_from_drive(
    drive_name: &str,
    narrative: &str,
    recent_lessons: &[String],
) -> Option<String> {
    let core = question_from_narrative(narrative, recent_lessons)?;
    let prefixed = match drive_name {
        "Curiosity" => format!("what is {}", core),
        "Mastery" => format!("advanced {}", core),
        "Reflection" => format!("philosophy of {}", core),
        "Substrate" => format!("optimization {}", core),
        "Affiliation" => format!("history of {}", core),
        "Reproduction" => format!("evolution {}", core),
        _ => core,
    };
    Some(prefixed)
}

// ─── Internal helpers ───────────────────────────────────────────────────────

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| {
            s.len() >= MIN_TOKEN_LEN
                && s.len() <= MAX_TOKEN_LEN
                && !is_stop_word(s)
                && !s.chars().all(|c| c.is_ascii_digit())
        })
        .collect()
}

fn is_stop_word(token: &str) -> bool {
    STOP_WORDS_RU.contains(&token) || STOP_WORDS_EN.contains(&token)
}

/// Score tokens — higher score = better question candidate.
/// Composite score: rare-in-recent + length-bonus (proxy for content-word).
fn score_tokens(tokens: &[String]) -> Vec<(String, f32)> {
    let mut freq: HashMap<&String, usize> = HashMap::new();
    for t in tokens {
        *freq.entry(t).or_insert(0) += 1;
    }

    let mut scored: Vec<(String, f32)> = freq
        .iter()
        .map(|(t, count)| {
            let novelty = 1.0 / (*count as f32);
            let length_bonus = ((t.len() as f32) - 2.0).max(0.0).ln_1p();
            let score = novelty * 0.6 + length_bonus * 0.4;
            ((*t).clone(), score)
        })
        .collect();
    // Sort by score descending; tie-break by token name to make iteration
    // order deterministic across calls. Without the tie-break, HashMap's
    // randomised iteration order produced different question selections
    // on identical input → diary write_all returned was_written=true on
    // the second identical call, breaking the unchanged-content contract.
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    scored
}

/// Diagnostic — given a narrative, returns the ranked candidates with scores
pub fn diagnose(narrative: &str, recent_lessons: &[String]) -> Vec<(String, f32)> {
    let mut corpus = String::with_capacity(narrative.len() + 256);
    corpus.push_str(narrative);
    for lesson in recent_lessons.iter().take(5) {
        corpus.push(' ');
        corpus.push_str(lesson);
    }
    score_tokens(&tokenize(&corpus))
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_strips_stop_words() {
        let toks = tokenize("the quick brown fox jumps over a lazy dog");
        assert!(!toks.contains(&"the".to_string()));
        assert!(!toks.contains(&"a".to_string()));
        assert!(toks.contains(&"quick".to_string()));
        assert!(toks.contains(&"brown".to_string()));
    }

    #[test]
    fn tokenize_filters_short_tokens() {
        let toks = tokenize("X Y AI ML data");
        // X, Y, AI, ML are < 3 chars
        assert!(!toks.contains(&"x".to_string()));
        assert!(!toks.contains(&"ai".to_string()));
        assert!(toks.contains(&"data".to_string()));
    }

    #[test]
    fn tokenize_handles_russian() {
        let toks = tokenize("я познаю себя через метаболизм и сны");
        assert!(toks.contains(&"познаю".to_string()));
        assert!(toks.contains(&"метаболизм".to_string()));
        assert!(!toks.contains(&"я".to_string()));
        assert!(!toks.contains(&"и".to_string()));
    }

    #[test]
    fn question_from_empty_narrative_is_none() {
        assert!(question_from_narrative("", &[]).is_none());
        assert!(question_from_narrative("a the of", &[]).is_none());
    }

    #[test]
    fn question_from_narrative_picks_content_words() {
        let q = question_from_narrative(
            "I learned about thermodynamics and entropy from reading philosophy and physics textbooks today",
            &[]
        ).unwrap();
        // Should contain content words like thermodynamics, entropy, philosophy, physics
        let has_content = [
            "thermodynamics",
            "entropy",
            "philosophy",
            "physics",
            "textbooks",
        ]
        .iter()
        .any(|w| q.contains(w));
        assert!(has_content, "Query '{}' should contain a content word", q);
    }

    #[test]
    fn drive_prefix_changes_query_framing() {
        let narr = "metabolism dopamine synapse hippocampus learning";
        let curiosity = question_from_drive("Curiosity", narr, &[]).unwrap();
        let mastery = question_from_drive("Mastery", narr, &[]).unwrap();
        assert!(curiosity.starts_with("what is"));
        assert!(mastery.starts_with("advanced"));
    }

    #[test]
    fn rare_tokens_score_higher() {
        // 'metabolism' appears once, 'learn' appears 5 times — metabolism should rank higher
        let scored = diagnose("learn learn learn learn learn metabolism", &[]);
        let metab_score = scored.iter().find(|(t, _)| t == "metabolism").unwrap().1;
        let learn_score = scored.iter().find(|(t, _)| t == "learn").unwrap().1;
        assert!(
            metab_score > learn_score,
            "metabolism ({}) should rank higher than learn ({})",
            metab_score,
            learn_score
        );
    }

    #[test]
    fn integrates_recent_lessons() {
        let q = question_from_narrative(
            "I have lived",
            &["thermodynamics taught me efficiency".to_string()],
        )
        .unwrap();
        assert!(q.contains("thermodynamics") || q.contains("efficiency") || q.contains("taught"));
    }

    #[test]
    fn lowercases_consistently() {
        let q = question_from_narrative("Quantum Mechanics ENTROPY", &[]).unwrap();
        assert_eq!(q, q.to_lowercase());
    }
}
