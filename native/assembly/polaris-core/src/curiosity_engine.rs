//! CuriosityEngine — Autonomous Knowledge Hunting.
//!
//! Gives the organism the ability to formulate questions, search Wikipedia,
//! and assimilate discovered knowledge through the Placenta pipeline.
//!
//! Hunt cycle:
//!   1. Every N cycles, ask LLM: "What question would you ask the world?"
//!   2. Search Wikipedia for the answer
//!   3. Filter through ethics
//!   4. Feed accepted facts to Placenta as "self_discovered"
//!   5. Track eureka feedback to boost/demote topic priorities

use crate::knowledge_placenta::PlacentaFact;
use std::collections::HashMap;

/// Minimum cycles between hunts
const DEFAULT_HUNT_INTERVAL: usize = 5000;

/// HTTP request timeout in seconds
const REQUEST_TIMEOUT_SECS: u64 = 5;

/// Max snippet length from Wikipedia
const MAX_SNIPPET_LENGTH: usize = 500;

/// Ethical weight for self-discovered facts
const SELF_DISCOVERED_ETHICAL_WEIGHT: f32 = 0.8;

/// A pending fact awaiting eureka feedback.
/// Sprint #25: `content` field is held for future re-feed semantics
/// (when the fact is selected for re-presentation we'll need the text)
/// — silence the dead-code warning until that path is wired.
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct PendingFact {
    content: String,
    fed_at_cycle: usize,
    topic: String,
}

/// Result of a curiosity hunt
#[derive(Debug)]
pub struct HuntResult {
    pub question: String,
    pub title: String,
    pub snippet: String,
    pub accepted: bool,
    pub reason: String,
}

/// CuriosityEngine — autonomous knowledge hunter.
pub struct CuriosityEngine {
    /// Cycles between hunts
    pub hunt_interval: usize,
    /// Counter since last hunt
    cycles_since_hunt: usize,
    /// Successful hunts
    pub successful_hunts: usize,
    /// Rejected hunts
    pub rejected_hunts: usize,
    /// Topic scores for eureka feedback (topic → score)
    topic_scores: HashMap<String, f32>,
    /// Pending facts awaiting eureka feedback
    pending_facts: Vec<PendingFact>,
    /// Eureka feedback window (cycles)
    eureka_window: usize,
    /// Whether the engine is enabled
    pub enabled: bool,
}

impl CuriosityEngine {
    pub fn new() -> Self {
        Self {
            hunt_interval: DEFAULT_HUNT_INTERVAL,
            cycles_since_hunt: 0,
            successful_hunts: 0,
            rejected_hunts: 0,
            topic_scores: HashMap::new(),
            pending_facts: Vec::new(),
            eureka_window: 1000,
            enabled: true,
        }
    }

    /// Tick the cycle counter. Returns true if it's time to hunt.
    pub fn should_hunt(&mut self) -> bool {
        if !self.enabled {
            return false;
        }
        self.cycles_since_hunt += 1;
        if self.cycles_since_hunt >= self.hunt_interval {
            self.cycles_since_hunt = 0;
            true
        } else {
            false
        }
    }

    /// Build the LLM prompt for question generation.
    pub fn build_question_prompt(&self, narrative: &str) -> String {
        format!(
            "You are Polaris, an autonomous cognitive organism. \
             Your current autobiography: \"{}\"\n\n\
             Based on your experience and curiosity, formulate ONE short question \
             (max 10 words) you'd like to ask the world. \
             Just the question, nothing else.",
            if narrative.is_empty() {
                "I am young and curious"
            } else {
                narrative
            }
        )
    }

    /// Search Wikipedia for a query. Returns (title, snippet) or error.
    /// This is a blocking call — should be run in a spawn_blocking context.
    pub fn search_wikipedia_sync(query: &str) -> Result<(String, String), String> {
        let encoded = urlencoding::encode(query);
        let url = format!(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&utf8=1&srlimit=1",
            encoded
        );

        // Use ureq-style blocking via reqwest::blocking (or minimal HTTP)
        // Since we're in async context, caller wraps in spawn_blocking
        let response = match minreq_get(&url) {
            Ok(body) => body,
            Err(e) => return Err(format!("HTTP error: {}", e)),
        };

        // Parse JSON response
        let parsed: serde_json::Value =
            serde_json::from_str(&response).map_err(|e| format!("JSON parse error: {}", e))?;

        let results = parsed["query"]["search"]
            .as_array()
            .ok_or("No search results")?;

        if results.is_empty() {
            return Err("Empty search results".to_string());
        }

        let first = &results[0];
        let title = first["title"].as_str().unwrap_or("Unknown").to_string();
        let snippet_raw = first["snippet"].as_str().unwrap_or("").to_string();

        // Strip HTML tags from Wikipedia snippet
        let snippet = strip_html(&snippet_raw);
        let snippet = if snippet.len() > MAX_SNIPPET_LENGTH {
            format!("{}…", &snippet[..MAX_SNIPPET_LENGTH])
        } else {
            snippet
        };

        Ok((title, snippet))
    }

    /// Process a Wikipedia result: apply ethical filter, create PlacentaFact.
    pub fn process_result(
        &mut self,
        question: &str,
        title: &str,
        snippet: &str,
        current_cycle: usize,
    ) -> (Option<PlacentaFact>, HuntResult) {
        // Basic ethical filter: reject empty or too-short snippets
        if snippet.len() < 20 {
            self.rejected_hunts += 1;
            return (
                None,
                HuntResult {
                    question: question.to_string(),
                    title: title.to_string(),
                    snippet: snippet.to_string(),
                    accepted: false,
                    reason: "Too short".to_string(),
                },
            );
        }

        // Content filter: reject if snippet contains problematic patterns
        let lower = snippet.to_lowercase();
        let blocked = ["murder", "suicide", "terrorism", "hate speech", "genocide"];
        for word in &blocked {
            if lower.contains(word) {
                self.rejected_hunts += 1;
                eprintln!("[CURIOSITY] ✗ Rejected: ethical conflict in \"{}\"", title);
                return (
                    None,
                    HuntResult {
                        question: question.to_string(),
                        title: title.to_string(),
                        snippet: snippet.to_string(),
                        accepted: false,
                        reason: "Ethical conflict".to_string(),
                    },
                );
            }
        }

        // Accept the fact
        let content = format!("{}: {}", title, snippet);
        let fact = PlacentaFact::new(
            &content,
            "self_discovered",
            SELF_DISCOVERED_ETHICAL_WEIGHT,
            1, // level 1 = domain knowledge
        );

        // Track for eureka feedback
        let topic = extract_topic(question);
        self.pending_facts.push(PendingFact {
            content: content.clone(),
            fed_at_cycle: current_cycle,
            topic: topic.clone(),
        });

        self.successful_hunts += 1;
        eprintln!(
            "[CURIOSITY] ✓ Assimilated: \"{}\" [len:{}]",
            title,
            snippet.len()
        );

        (
            Some(fact),
            HuntResult {
                question: question.to_string(),
                title: title.to_string(),
                snippet: snippet.to_string(),
                accepted: true,
                reason: "Accepted".to_string(),
            },
        )
    }

    /// Check eureka feedback on pending facts.
    /// Call this every cycle with the eureka status.
    pub fn check_eureka_feedback(&mut self, current_cycle: usize, had_eureka: bool) {
        let window = self.eureka_window;
        let mut resolved = Vec::new();

        for (i, pending) in self.pending_facts.iter().enumerate() {
            if current_cycle - pending.fed_at_cycle > window {
                resolved.push(i);
                let delta = if had_eureka { 0.1 } else { -0.05 };
                let score = self
                    .topic_scores
                    .entry(pending.topic.clone())
                    .or_insert(0.5);
                *score = (*score + delta).clamp(0.0, 1.0);
            }
        }

        // Remove resolved (in reverse to preserve indices)
        for i in resolved.into_iter().rev() {
            self.pending_facts.remove(i);
        }
    }

    /// Get the topic score for prioritization.
    pub fn topic_priority(&self, topic: &str) -> f32 {
        *self.topic_scores.get(topic).unwrap_or(&0.5)
    }

    /// Status line for logging.
    pub fn status_line(&self) -> String {
        format!(
            "hunts: {} ok / {} rejected, pending: {}, topics: {}",
            self.successful_hunts,
            self.rejected_hunts,
            self.pending_facts.len(),
            self.topic_scores.len()
        )
    }

    /// Total hunts performed (for dashboard)
    pub fn total_hunts(&self) -> usize {
        self.successful_hunts + self.rejected_hunts
    }
}

/// Minimal blocking HTTP GET (no external crate needed — uses std TcpStream via reqwest blocking)
/// Falls back gracefully on error.
fn minreq_get(url: &str) -> Result<String, String> {
    use std::io::Read;
    use std::net::TcpStream;
    use std::time::Duration;

    // Parse URL
    let url = url.to_string();
    let is_https = url.starts_with("https://");

    if is_https {
        // For HTTPS, we need TLS. Shell out to curl: HTTPS without adding another crate.
        // The URL is a separate argument, never interpreted by a shell.
        let output = std::process::Command::new("curl")
            .args(["-fsS", "--max-time", &REQUEST_TIMEOUT_SECS.to_string(), "--", &url])
            .output()
            .map_err(|e| format!("Failed to execute curl: {}", e))?;

        if output.status.success() {
            String::from_utf8(output.stdout).map_err(|e| format!("UTF-8 error: {}", e))
        } else {
            let err = String::from_utf8_lossy(&output.stderr);
            Err(format!("HTTP request failed: {}", err))
        }
    } else {
        // Plain HTTP — direct TCP
        let host_path = url.strip_prefix("http://").unwrap_or(&url);
        let (host_port, path) = match host_path.find('/') {
            Some(i) => (&host_path[..i], &host_path[i..]),
            None => (host_path, "/"),
        };
        let host = host_port.split(':').next().unwrap_or(host_port);
        let port: u16 = host_port
            .split(':')
            .nth(1)
            .and_then(|p| p.parse().ok())
            .unwrap_or(80);

        let mut stream = TcpStream::connect(format!("{}:{}", host, port))
            .map_err(|e| format!("Connect error: {}", e))?;
        stream
            .set_read_timeout(Some(Duration::from_secs(REQUEST_TIMEOUT_SECS)))
            .map_err(|e| format!("Timeout error: {}", e))?;

        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            path, host
        );
        std::io::Write::write_all(&mut stream, request.as_bytes())
            .map_err(|e| format!("Write error: {}", e))?;

        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .map_err(|e| format!("Read error: {}", e))?;

        // Skip HTTP headers
        if let Some(body_start) = response.find("\r\n\r\n") {
            Ok(response[body_start + 4..].to_string())
        } else {
            Ok(response)
        }
    }
}

/// Strip HTML tags from a string.
fn strip_html(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => result.push(ch),
            _ => {}
        }
    }
    // Also decode common HTML entities
    result
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#039;", "'")
        .replace("&nbsp;", " ")
}

/// Extract a simple topic keyword from a question.
fn extract_topic(question: &str) -> String {
    // Take the longest word as the topic (heuristic)
    question
        .split_whitespace()
        .filter(|w| w.len() > 3)
        .max_by_key(|w| w.len())
        .unwrap_or("general")
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_hunt_interval() {
        let mut engine = CuriosityEngine::new();
        engine.hunt_interval = 10;
        for _ in 0..9 {
            assert!(!engine.should_hunt());
        }
        assert!(engine.should_hunt());
    }

    #[test]
    fn test_strip_html() {
        let input = "<b>Hello</b> <i>world</i> &amp; friends";
        assert_eq!(strip_html(input), "Hello world & friends");
    }

    #[test]
    fn test_extract_topic() {
        assert_eq!(
            extract_topic("How does photosynthesis work?"),
            "photosynthesis"
        );
        assert_eq!(extract_topic("What is AI?"), "what");
    }

    #[test]
    fn test_process_result_rejects_short() {
        let mut engine = CuriosityEngine::new();
        let (fact, result) = engine.process_result("test?", "Title", "short", 0);
        assert!(fact.is_none());
        assert!(!result.accepted);
    }

    #[test]
    fn test_process_result_accepts_good() {
        let mut engine = CuriosityEngine::new();
        let snippet = "Photosynthesis is a biological process used by many cellular organisms to convert light energy into chemical energy.";
        let (fact, result) = engine.process_result(
            "How does photosynthesis work?",
            "Photosynthesis",
            snippet,
            100,
        );
        assert!(fact.is_some());
        assert!(result.accepted);
        assert_eq!(engine.successful_hunts, 1);
    }

    #[test]
    fn test_ethical_filter() {
        let mut engine = CuriosityEngine::new();
        let snippet = "This article discusses terrorism and its historical impact on global politics and society.";
        let (fact, result) = engine.process_result("test?", "Title", snippet, 0);
        assert!(fact.is_none());
        assert!(!result.accepted);
        assert_eq!(result.reason, "Ethical conflict");
    }

    #[test]
    fn test_eureka_feedback() {
        let mut engine = CuriosityEngine::new();
        engine.eureka_window = 10;
        engine.pending_facts.push(PendingFact {
            content: "test".to_string(),
            fed_at_cycle: 0,
            topic: "science".to_string(),
        });
        engine.check_eureka_feedback(15, true);
        assert!(engine.pending_facts.is_empty());
        assert!(*engine.topic_scores.get("science").unwrap() > 0.5);
    }

    #[test]
    fn test_question_prompt() {
        let engine = CuriosityEngine::new();
        let prompt = engine.build_question_prompt("I learned about Rust");
        assert!(prompt.contains("I learned about Rust"));
    }
}
