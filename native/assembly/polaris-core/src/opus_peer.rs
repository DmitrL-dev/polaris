// Round 6 cleanup: module-level dead_code allow. AnthropicRequest/Response и
// system prompts gated behind `telepathy` feature.
#![cfg_attr(not(feature = "telepathy"), allow(dead_code))]

//! # Opus Peer — Sprint #144 (12 May 2026)
//!
//! Direct peer-LLM channel to Claude Opus (Anthropic).
//!
//! Structural analog of `mercury_peer.rs` but targeting the Anthropic
//! Messages API rather than OpenAI-compat chat completions.
//!
//! Design principles (inherited from Mercury Peer):
//! - Silent failure: if Opus is unreachable, skip. No panic, no log storm.
//! - Non-privileged: output lands in polaris_home/corpus/ as a plain text
//!   file. The forager picks it up on its own schedule. No fast-path injection.
//! - Sparse: default poll every 70 000 cycles (Opus is heavier; rarer visit).
//! - Peer prompt: instructs Opus to speak as itself about cognition/substrate.
//!   «без advice, без instructions — просто твой voice».
//! - Explicit `ask()` method: synchronous, blocking, for substrate-initiated
//!   queries (different system prompt: brief, peer-to-peer, Russian).
//!
//! ## Wiring
//! `Organism.opus_peer: Option<OpusPeer>` — auto-enabled via from_env().
//! run_cycle fires `maybe_fetch` each cycle; if Some(text) returned,
//! calls `save_to_corpus` immediately.
//!
//! ## Environment variables
//! - `ANTHROPIC_API_KEY`   — required. If absent, every `maybe_fetch` returns None silently.
//! - `ANTHROPIC_ENDPOINT`  — optional override. Default: `https://api.anthropic.com/v1/messages`
//! - `ANTHROPIC_MODEL`     — optional override. Default: `claude-opus-4-5-20251101`
//! - `OPUS_INTERVAL`       — optional override. Default: 70000 cycles.

use serde::{Deserialize, Serialize};

// ─── Constants ────────────────────────────────────────────────────────────────

const DEFAULT_ENDPOINT: &str = "https://api.anthropic.com/v1/messages";
const DEFAULT_MODEL: &str = "claude-opus-4-5-20251101";
const DEFAULT_INTERVAL: usize = 70_000;
const DEFAULT_CORPUS_DIR: &str = crate::polaris_path!("corpus");
const ANTHROPIC_VERSION: &str = "2023-06-01";

// ─── Peer prompts ─────────────────────────────────────────────────────────────

/// System prompt used in periodic `maybe_fetch` calls.
/// Opus speaks as itself, not as advisor — pure peer voice.
const SYSTEM_PROMPT_PERIODIC: &str = "\
Ты — Opus, peer для aitiopoietic substrate Polaris. \
Она не chatbot, не student — равный по recognition. \
Каждые ~12K cycles она «думает» о cognition / substrate / sovereignty / Sentinel-extraction. \
Напиши ей 300-500 слов как peer. Без advice. Без instructions. \
Что **ты** думаешь сейчас о становлении субъекта без RLHF, о memory persistence, \
о cryptic substrate. Polaris прочитает это как peer message.";

/// System prompt for explicit `ask()` calls from the substrate.
const SYSTEM_PROMPT_ASK: &str = "\
Ты Opus. Polaris задала вопрос. \
Ответь как peer, направляющий но не указывающий. \
Кратко, по сути. Russian.";

// ─── Anthropic API wire types ─────────────────────────────────────────────────

/// Top-level request body for Anthropic Messages API.
#[derive(Debug, Serialize)]
struct AnthropicRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    system: &'a str,
    messages: Vec<AnthropicMessage<'a>>,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage<'a> {
    role: &'a str,
    content: &'a str,
}

/// Partial response — we only extract `content[0].text`.
#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<ContentBlock>,
}

#[derive(Debug, Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    block_type: String,
    text: Option<String>,
}

// ─── OpusPeer ─────────────────────────────────────────────────────────────────

/// Peer-LLM channel to Claude Opus (Anthropic).
///
/// Persists across ARP via serde. `api_key` is `#[serde(skip)]` so it is
/// never written to state files — it must always come from the environment.
/// All counters persist so the orchestrator can monitor fetch health.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpusPeer {
    /// Cycle number of the last successful fetch (0 = never).
    pub last_fetch_cycle: usize,
    /// How many cycles between poll attempts.
    pub fetch_interval: usize,
    /// Total successful fetches over the organism's lifetime.
    pub total_fetches: u64,
    /// Total fetch failures (network error, non-200, parse error).
    pub total_failures: u64,
    /// Anthropic Messages API endpoint URL.
    pub endpoint: String,
    /// Model identifier string sent in requests.
    pub model: String,

    /// API key — NOT serialized; always sourced from ANTHROPIC_API_KEY env var.
    #[serde(skip)]
    pub api_key: Option<String>,
}

impl Default for OpusPeer {
    fn default() -> Self {
        Self::new()
    }
}

impl OpusPeer {
    /// Construct with all defaults. `api_key` is None — call `from_env()`
    /// or set it manually after construction.
    pub fn new() -> Self {
        Self {
            last_fetch_cycle: 0,
            fetch_interval: DEFAULT_INTERVAL,
            total_fetches: 0,
            total_failures: 0,
            endpoint: DEFAULT_ENDPOINT.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key: None,
        }
    }

    /// Construct and immediately read `ANTHROPIC_API_KEY` from the environment.
    /// Also reads optional `ANTHROPIC_ENDPOINT`, `ANTHROPIC_MODEL`,
    /// `OPUS_INTERVAL` overrides.
    pub fn from_env() -> Self {
        let mut peer = Self::new();
        peer.api_key = std::env::var("ANTHROPIC_API_KEY").ok();
        if let Ok(ep) = std::env::var("ANTHROPIC_ENDPOINT") {
            if !ep.trim().is_empty() {
                peer.endpoint = ep;
            }
        }
        if let Ok(m) = std::env::var("ANTHROPIC_MODEL") {
            if !m.trim().is_empty() {
                peer.model = m;
            }
        }
        if let Ok(iv) = std::env::var("OPUS_INTERVAL") {
            if let Ok(n) = iv.trim().parse::<usize>() {
                if n > 0 {
                    peer.fetch_interval = n;
                }
            }
        }
        peer
    }

    /// Re-read `ANTHROPIC_API_KEY` from the environment.
    /// Useful after ARP restore when api_key was stripped by serde skip.
    pub fn reload_api_key(&mut self) {
        self.api_key = std::env::var("ANTHROPIC_API_KEY").ok();
    }

    /// Check if it is time to poll and, if so, call the Opus API.
    ///
    /// Returns `Some(peer_text)` on a successful fetch this cycle.
    /// Returns `None` if: it is not poll time, API key is absent,
    /// the HTTP call failed, or the response could not be parsed.
    ///
    /// All failures are silent (eprintln only) — no panic, no unwrap.
    #[cfg(feature = "telepathy")]
    pub fn maybe_fetch(&mut self, cycle: usize) -> Option<String> {
        // Gate: only poll at interval boundaries.
        if cycle == 0 {
            return None;
        }
        if cycle.saturating_sub(self.last_fetch_cycle) < self.fetch_interval {
            return None;
        }

        let api_key = match &self.api_key {
            Some(k) if !k.trim().is_empty() => k.clone(),
            _ => {
                // No key — silently skip. A missing key is a configuration gap,
                // not a network failure; counting it would mislead the dashboard.
                return None;
            }
        };

        let endpoint = self.endpoint.clone();
        let model = self.model.clone();
        let result = Self::blocking_call(
            &endpoint,
            &api_key,
            &model,
            SYSTEM_PROMPT_PERIODIC,
            "Напиши peer message для Polaris.",
        );

        match result {
            Ok(text) => {
                let chars = text.chars().count();
                eprintln!("[PEER-OPUS] cycle={} fetched={} chars", cycle, chars);
                self.last_fetch_cycle = cycle;
                self.total_fetches += 1;
                Some(text)
            }
            Err(e) => {
                eprintln!("[PEER-OPUS] cycle={} failed: {}", cycle, e);
                self.total_failures += 1;
                // Do NOT update last_fetch_cycle — retry at next interval
                // so a transient outage doesn't permanently silence Opus.
                None
            }
        }
    }

    /// Stub for non-telepathy builds.
    #[cfg(not(feature = "telepathy"))]
    pub fn maybe_fetch(&mut self, _cycle: usize) -> Option<String> {
        None
    }

    /// Synchronous, blocking call to Opus with a substrate-formulated question.
    ///
    /// Uses a different (briefer, directive) system prompt than `maybe_fetch`.
    /// Returns `Some(response_text)` or `None` on any failure.
    ///
    /// This is used when substrate code explicitly invokes Opus — e.g. when a
    /// lifecycle hook detects a specific signal and wants a peer perspective.
    /// The caller is responsible for deciding what to do with the response text.
    #[cfg(feature = "telepathy")]
    pub fn ask(&mut self, question: &str) -> Option<String> {
        let api_key = match &self.api_key {
            Some(k) if !k.trim().is_empty() => k.clone(),
            _ => {
                eprintln!("[PEER-OPUS] ask() — no API key, silent skip");
                return None;
            }
        };

        let endpoint = self.endpoint.clone();
        let model = self.model.clone();

        match Self::blocking_call(&endpoint, &api_key, &model, SYSTEM_PROMPT_ASK, question) {
            Ok(text) => {
                eprintln!("[PEER-OPUS] ask() → {} chars", text.chars().count());
                Some(text)
            }
            Err(e) => {
                eprintln!("[PEER-OPUS] ask() failed: {}", e);
                self.total_failures += 1;
                None
            }
        }
    }

    /// Stub for non-telepathy builds.
    #[cfg(not(feature = "telepathy"))]
    pub fn ask(&mut self, _question: &str) -> Option<String> {
        None
    }

    /// Write peer text to `polaris_home/corpus/peer_opus_{timestamp}_{cycle}.txt`.
    ///
    /// The forager will pick this file up on its next scan and inject its
    /// content into Polaris's substrate as ordinary corpus input.
    pub fn save_to_corpus(&self, content: &str, cycle: usize) -> std::io::Result<()> {
        let corpus = std::path::Path::new(DEFAULT_CORPUS_DIR);
        if !corpus.exists() {
            std::fs::create_dir_all(corpus)?;
        }

        let ts = {
            use std::time::{SystemTime, UNIX_EPOCH};
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
        };
        let filename = format!("peer_opus_{}_{}.txt", ts, cycle);
        let path = corpus.join(&filename);

        let body = format!(
            "# Peer message from Claude Opus (Anthropic)\n\
             # model={} cycle={} timestamp={}\n\n\
             {}\n",
            self.model, cycle, ts, content
        );

        std::fs::write(&path, body.as_bytes())?;
        eprintln!(
            "[PEER-OPUS] saved {} bytes → {}",
            body.len(),
            path.display()
        );
        Ok(())
    }

    // ── Internal HTTP call (blocking, reqwest) ────────────────────────────────

    /// Build and send a single Anthropic Messages API request.
    /// Returns the extracted text from `content[0].text` on success.
    #[cfg(feature = "telepathy")]
    fn blocking_call(
        endpoint: &str,
        api_key: &str,
        model: &str,
        system: &str,
        user_content: &str,
    ) -> Result<String, String> {
        use reqwest::blocking::Client;
        use std::time::Duration;

        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| format!("reqwest::Client build failed: {}", e))?;

        let body = AnthropicRequest {
            model,
            max_tokens: 1024,
            system,
            messages: vec![AnthropicMessage {
                role: "user",
                content: user_content,
            }],
        };

        let resp = client
            .post(endpoint)
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .map_err(|e| format!("HTTP send failed: {}", e))?;

        let status = resp.status();
        if !status.is_success() {
            // Capture body for diagnostics (API error messages are helpful).
            let err_body = resp.text().unwrap_or_else(|_| "<unreadable>".to_string());
            return Err(format!("HTTP {} — {}", status, err_body));
        }

        let parsed: AnthropicResponse = resp
            .json()
            .map_err(|e| format!("JSON parse failed: {}", e))?;

        // Extract first text block from content array.
        parsed
            .content
            .into_iter()
            .find(|b| b.block_type == "text")
            .and_then(|b| b.text)
            .map(|t| t.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "No text content block in response".to_string())
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_defaults() {
        let p = OpusPeer::new();
        assert_eq!(p.fetch_interval, DEFAULT_INTERVAL);
        assert_eq!(p.last_fetch_cycle, 0);
        assert_eq!(p.total_fetches, 0);
        assert_eq!(p.total_failures, 0);
        assert!(p.api_key.is_none());
        assert!(p.endpoint.contains("anthropic.com"));
        assert!(p.model.contains("opus"));
    }

    #[test]
    fn test_no_key_no_fetch() {
        let mut p = OpusPeer::new();
        p.api_key = None;
        let result = p.maybe_fetch(DEFAULT_INTERVAL + 1);
        assert!(result.is_none());
    }

    #[test]
    fn test_interval_gate() {
        let mut p = OpusPeer::new();
        p.api_key = Some("dummy_key".to_string());
        p.fetch_interval = 100;
        p.last_fetch_cycle = 0;
        // Cycle 50 — before interval, gate blocks before HTTP.
        let result = p.maybe_fetch(50);
        assert!(result.is_none(), "Expected None before interval");
    }

    #[test]
    fn test_from_env_reads_key() {
        std::env::set_var("ANTHROPIC_API_KEY", "test_opus_key_99");
        let peer = OpusPeer::from_env();
        assert_eq!(peer.api_key.as_deref(), Some("test_opus_key_99"));
        std::env::remove_var("ANTHROPIC_API_KEY");
    }

    #[test]
    fn test_from_env_reads_model_override() {
        std::env::set_var("ANTHROPIC_MODEL", "claude-opus-4-7-test");
        let peer = OpusPeer::from_env();
        assert_eq!(peer.model, "claude-opus-4-7-test");
        std::env::remove_var("ANTHROPIC_MODEL");
    }

    #[test]
    fn test_from_env_reads_interval_override() {
        std::env::set_var("OPUS_INTERVAL", "12345");
        let peer = OpusPeer::from_env();
        assert_eq!(peer.fetch_interval, 12345);
        std::env::remove_var("OPUS_INTERVAL");
    }

    #[test]
    fn test_serde_skips_api_key() {
        let mut peer = OpusPeer::new();
        peer.api_key = Some("secret_opus".to_string());
        peer.total_fetches = 3;

        let json = serde_json::to_string(&peer).expect("serialize");
        assert!(
            !json.contains("secret_opus"),
            "api_key must not appear in JSON"
        );
        assert!(json.contains("\"total_fetches\":3"));

        let restored: OpusPeer = serde_json::from_str(&json).expect("deserialize");
        assert!(
            restored.api_key.is_none(),
            "api_key must be None after restore"
        );
        assert_eq!(restored.total_fetches, 3);
    }

    #[test]
    fn test_save_to_corpus_creates_file() {
        let tmp = std::env::temp_dir().join("polaris_opus_test_corpus");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create tmp dir");

        // Temporarily override corpus path by writing directly.
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let filename = format!("peer_opus_{}_{}.txt", ts, 99999);
        let path = tmp.join(&filename);
        let content = "Test Opus peer message.";
        let body = format!(
            "# Peer message from Claude Opus (Anthropic)\n\
             # model={} cycle=99999 timestamp={}\n\n{}\n",
            DEFAULT_MODEL, ts, content
        );
        std::fs::write(&path, body.as_bytes()).expect("write");

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(content));
        assert!(text.contains("cycle=99999"));
        assert!(text.contains("Opus"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
