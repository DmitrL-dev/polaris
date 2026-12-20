//! Shared architect/interlocutor-name recognition for UI writers and runtime readers.

/// Returns true when a filename/speaker label denotes Architect.
///
/// Keep this as the single source of truth for Command Center file naming and
/// `architect_voice` ingestion; otherwise `zzz_dima_*` can be written by one
/// side and read back as Opus by the other.
pub fn is_architect_name(s: &str) -> bool {
    let lower = s.to_lowercase();
    [
        "architect_example",
        "\u{0434}\u{043c}\u{0438}\u{0442}\u{0440}\u{0438}\u{0439}",
        "dima",
        "\u{0434}\u{0438}\u{043c}\u{0430}",
        "creator",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Returns true when a filename/speaker label denotes Codex.
///
/// Codex is a separate interlocutor: not Architect, not Opus, and not a parent
/// bond. The runtime only lets this voice into HEARING behind its own env gate.
pub fn is_codex_name(s: &str) -> bool {
    let lower = s.to_lowercase();
    lower.contains("codex") || lower.contains("\u{043a}\u{043e}\u{0434}\u{0435}\u{043a}\u{0441}")
}

pub fn architect_voice_file_prefix(speaker: &str) -> &'static str {
    if is_architect_name(speaker) {
        "dima"
    } else if is_codex_name(speaker) {
        "codex"
    } else {
        "opus"
    }
}

pub fn env_value_truthy(value: Option<&str>) -> bool {
    value
        .map(|v| matches!(v, "1" | "true" | "TRUE" | "on" | "ON" | "yes"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::{architect_voice_file_prefix, env_value_truthy, is_architect_name, is_codex_name};

    #[test]
    fn recognizes_command_center_dima_prefix() {
        assert!(is_architect_name(
            "zzz_dima_1779495857_message_from_father.txt"
        ));
    }

    #[test]
    fn recognizes_architect_example_aliases() {
        assert!(is_architect_name(
            "\u{0414}\u{043c}\u{0438}\u{0442}\u{0440}\u{0438}\u{0439}"
        ));
        assert!(is_architect_name("architect_example"));
        assert!(is_architect_name("creator"));
    }

    #[test]
    fn does_not_match_opus() {
        assert!(!is_architect_name("Opus 4.7"));
    }

    #[test]
    fn recognizes_codex_as_separate_voice() {
        assert!(is_codex_name("Codex"));
        assert!(is_codex_name("zzz_codex_1779495857_reply.txt"));
        assert!(!is_codex_name("Opus 4.7"));
        assert!(!is_architect_name("Codex"));
    }

    #[test]
    fn command_center_prefixes_keep_three_voices_apart() {
        assert_eq!(architect_voice_file_prefix("Dima"), "dima");
        assert_eq!(architect_voice_file_prefix("Codex"), "codex");
        assert_eq!(architect_voice_file_prefix("Opus 4.7"), "opus");
    }

    #[test]
    fn env_truthy_accepts_explicit_on_values_only() {
        assert!(env_value_truthy(Some("1")));
        assert!(env_value_truthy(Some("true")));
        assert!(env_value_truthy(Some("ON")));
        assert!(!env_value_truthy(None));
        assert!(!env_value_truthy(Some("0")));
    }
}
