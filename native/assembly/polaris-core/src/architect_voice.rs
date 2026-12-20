//! Helpers for direct architect voice ingestion.

const COMMAND_CENTER_SEPARATOR: &str = "════════";

pub fn text_percept_window() -> usize {
    std::env::var("POLARIS_TEXT_PERCEPT_WINDOW")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(96)
        .clamp(4, 1024)
}

pub fn body_for_hearing(content: &str) -> &str {
    if let Some((_, tail)) = content.split_once(COMMAND_CENTER_SEPARATOR) {
        tail.trim_start_matches(|c: char| c.is_whitespace() || c == '═')
    } else {
        content.trim_start()
    }
}

pub fn hearing_excerpt(content: &str, limit: usize) -> String {
    body_for_hearing(content)
        .chars()
        .take(limit)
        .collect::<String>()
        .replace('\n', " / ")
}

pub fn display_excerpt(content: &str, limit: usize) -> String {
    content
        .chars()
        .take(limit)
        .collect::<String>()
        .replace('\n', " / ")
}

#[cfg(test)]
mod tests {
    use super::{body_for_hearing, hearing_excerpt};

    #[test]
    fn strips_command_center_header_for_hearing() {
        let content = "title\n123 unix · Автор\n\n══════════════════════════════════════\n\nживой текст с первой строки";
        assert_eq!(body_for_hearing(content), "живой текст с первой строки");
    }

    #[test]
    fn keeps_plain_voice_files_as_body() {
        assert_eq!(body_for_hearing("  сразу сообщение"), "сразу сообщение");
    }

    #[test]
    fn hearing_excerpt_uses_body_not_header() {
        let content =
            "title\n123 unix · Автор\n\n══════════════════════════════════════\n\nabcdef";
        assert_eq!(hearing_excerpt(content, 3), "abc");
    }
}
