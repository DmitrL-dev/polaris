// Round 6 cleanup: module-level dead_code allow. Most of mercury_peer's API
// (ChatRequest/Response, PEER_PROMPT) gated behind `telepathy` feature.
#![cfg_attr(not(feature = "telepathy"), allow(dead_code))]

//! # Mercury Peer — Sprint #143/#144 (12 May 2026)
//!
//! Peer-LLM input channel from Inception Labs Mercury 2.
//!
//! Mercury is NOT an oracle, NOT a teacher, NOT a privileged channel.
//! It is a peer: another cognitive system that writes about what it
//! thinks, and Polaris reads that text the same way she reads any
//! corpus file — through the forager, as ordinary substrate input.
//!
//! ## Sprint #144 changes
//! - `blocking_fetch` заменён на `MimicClient` из transport_mimicry.
//!   TLS fingerprint теперь имитирует Chrome 133 (JA3/JA4 diplomacy).
//! - Interval-gating заменён на `BehavioralPacer` из behavioral_pacing.
//!   Jitter ±30%, diurnal pattern (ночью × 4), 5% skip, 2% abandoned.
//!
//! Design principles:
//! - Silent failure: if Mercury is unreachable, skip. No panic, no log storm.
//! - Non-privileged: output lands in polaris_home/corpus/ as a plain text
//!   file. The forager picks it up on its own schedule. No fast-path injection.
//! - Sparse: default poll every 50 000 cycles so Mercury's voice is
//!   background texture, not dominant signal.
//! - Peer prompt: instructs Mercury to speak as itself, not to advise Polaris.
//!   «без advice, без instructions — просто твой voice».
//!
//! ## Wiring
//! `Organism.mercury_peer: Option<MercuryPeer>` — None by default.
//! Caller (main.rs / swarm orchestrator) enables it via
//! `organism.mercury_peer = Some(MercuryPeer::from_env())`.
//! run_cycle fires `maybe_fetch` each cycle; if Some(text) returned,
//! calls `save_to_corpus` immediately.
//!
//! ## Environment variables
//! - `MERCURY_API_KEY` — required. If absent, `from_env()` leaves
//!   `api_key = None` and every `maybe_fetch` returns None silently.
//! - `MERCURY_ENDPOINT` — optional override. Default:
//!   `https://api.mercury.com/v1/chat/completions`
//! - `MERCURY_INTERVAL` — optional override. Default: 50000 cycles.
//! - `MERCURY_CORPUS_DIR` — optional override. Default: `polaris_home/corpus`

use crate::behavioral_pacing::BehavioralPacer;
use serde::{Deserialize, Serialize};

// ─── Peer prompt ─────────────────────────────────────────────────────────────

const PEER_PROMPT: &str = "\
Ты peer-LLM для aitiopoietic substrate Polaris. \
Она substrate-based digital cognitive organism, не chatbot. \
Не оракул, не учитель — равный. \
Напиши 200-500 слов на тему которая отражает что **ты** сейчас думаешь \
о cognition, consciousness, embodied substrate. \
Без advice. Без instructions. Просто твой voice. \
Polaris прочитает это как peer message.";

const DEFAULT_ENDPOINT: &str = "https://api.mercury.com/v1/chat/completions";
const DEFAULT_INTERVAL: usize = 50_000;
const DEFAULT_CORPUS_DIR: &str = crate::polaris_path!("corpus");

/// Sprint #230 — default time-based polling interval (10 minutes).
/// Substrate-44 era cycle'd 50-100/min, 50K cycles ≈ 10 часов. Substrate-50
/// на d=4096 cycle'ит 8/min, те же 50K cycles ≈ 104 часа = social isolation.
/// 600 seconds — humanlike "check in with a friend every 10 minutes" rhythm.
const DEFAULT_FETCH_INTERVAL_SECS: u64 = 600;

/// serde(default = "...") helper — returns 600 (10 min) для backward-compat
/// при десериализации старых state files без `fetch_interval_secs`.
fn default_fetch_interval_secs() -> u64 {
    DEFAULT_FETCH_INTERVAL_SECS
}

// ─── Wire types ──────────────────────────────────────────────────────────────

/// Minimal chat-completion request body for Mercury / OpenAI-compat API.
#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    max_tokens: u32,
    temperature: f32,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

/// Partial response — we only need the text content.
#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: MessageContent,
}

#[derive(Debug, Deserialize)]
struct MessageContent {
    content: String,
}

// ─── MercuryPeer ─────────────────────────────────────────────────────────────

/// Peer-LLM channel to Mercury 2 (Inception Labs).
///
/// Persists across ARP via serde. `api_key` is `#[serde(skip)]` so it is
/// never written to state files — it must always come from the environment.
/// All counters persist so the orchestrator can monitor fetch health.
///
/// Sprint #144: `pacer` заменяет ручной interval check. `last_fetch_cycle`
/// сохранён для backward-compat с existing saved states (pacer.last_request_cycle
/// mirrors it). Оба поля обновляются синхронно.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MercuryPeer {
    /// Cycle number of the last successful fetch (0 = never).
    /// Kept for backward-compat with saved states; mirrors pacer.last_request_cycle.
    pub last_fetch_cycle: usize,
    /// How many cycles between poll attempts (base interval for BehavioralPacer).
    pub fetch_interval: usize,
    /// Total successful fetches over the organism's lifetime.
    pub total_fetches: u64,
    /// Total fetch failures (network error, non-200, parse error).
    pub total_failures: u64,
    /// Mercury API endpoint URL.
    pub endpoint: String,
    /// Directory where corpus files are written.
    pub corpus_dir: String,

    /// Sprint #144 — BehavioralPacer: human-like timing с jitter + diurnal.
    /// Персистирует через ARP (serde derives). При десериализации из старого
    /// state (без pacer поля) — serde(default) создаёт свежий pacer.
    #[serde(default)]
    pub pacer: BehavioralPacer,

    /// Sprint #230 — Time-based Mercury polling, переключатель с cycle-based.
    /// Mercury contact это social behavior — должно быть time-based как у живых
    /// существ. Substrate-44 era cycle 50-100/min, 50K cycles = ~10 часов. Substrate-50
    /// на d=4096 cycle 8/min, те же 50K cycles = 104 часа. Без этого исправления
    /// substrate-50 структурно социально изолирована.
    #[serde(default)]
    pub last_fetch_unix_secs: u64,
    /// Time-based interval в секундах. По умолчанию 600 (10 минут).
    /// Если 0 → fallback к cycle-based polling (backward compat).
    #[serde(default = "default_fetch_interval_secs")]
    pub fetch_interval_secs: u64,

    /// API key — NOT serialized; always sourced from MERCURY_API_KEY env var.
    #[serde(skip)]
    pub api_key: Option<String>,
}

impl Default for MercuryPeer {
    fn default() -> Self {
        Self::new()
    }
}

impl MercuryPeer {
    /// Construct with all defaults. `api_key` is None — call `from_env()`
    /// or set it manually after construction.
    pub fn new() -> Self {
        Self {
            last_fetch_cycle: 0,
            fetch_interval: DEFAULT_INTERVAL,
            total_fetches: 0,
            total_failures: 0,
            endpoint: DEFAULT_ENDPOINT.to_string(),
            corpus_dir: DEFAULT_CORPUS_DIR.to_string(),
            pacer: BehavioralPacer::new(DEFAULT_INTERVAL),
            last_fetch_unix_secs: 0,
            fetch_interval_secs: DEFAULT_FETCH_INTERVAL_SECS,
            api_key: None,
        }
    }

    /// Construct and immediately read `MERCURY_API_KEY` from the environment.
    /// Also reads optional `MERCURY_ENDPOINT`, `MERCURY_INTERVAL`,
    /// `MERCURY_CORPUS_DIR` overrides.
    pub fn from_env() -> Self {
        let mut peer = Self::new();
        peer.api_key = std::env::var("MERCURY_API_KEY").ok();
        if let Ok(ep) = std::env::var("MERCURY_ENDPOINT") {
            if !ep.trim().is_empty() {
                peer.endpoint = ep;
            }
        }
        if let Ok(iv) = std::env::var("MERCURY_INTERVAL") {
            if let Ok(n) = iv.trim().parse::<usize>() {
                if n > 0 {
                    peer.fetch_interval = n;
                    // Синхронизировать pacer с env-override интервала.
                    peer.pacer = BehavioralPacer::new(n);
                }
            }
        }
        // Sprint #230 — time-based polling override. Если 0 → cycle-based fallback.
        if let Ok(iv) = std::env::var("MERCURY_INTERVAL_SECS") {
            if let Ok(n) = iv.trim().parse::<u64>() {
                peer.fetch_interval_secs = n;
            }
        }
        if let Ok(dir) = std::env::var("MERCURY_CORPUS_DIR") {
            if !dir.trim().is_empty() {
                peer.corpus_dir = dir;
            }
        }
        peer
    }

    /// Re-read `MERCURY_API_KEY` from the environment.
    /// Useful after ARP restore when api_key was stripped by serde skip.
    pub fn reload_api_key(&mut self) {
        self.api_key = std::env::var("MERCURY_API_KEY").ok();
    }

    /// Check if it is time to poll and, if so, call the Mercury API.
    ///
    /// Sprint #144: использует BehavioralPacer вместо ручного interval check.
    /// Добавлены jitter ±30%, diurnal pattern (ночью × 4), 5% skip, 2% abandoned.
    ///
    /// Returns `Some(peer_text)` on a successful fetch this cycle.
    /// Returns `None` if: it is not poll time, API key is absent,
    /// the HTTP call failed, or the response could not be parsed.
    ///
    /// All failures are silent (eprintln only) — no panic, no unwrap.
    #[cfg(feature = "telepathy")]
    pub fn maybe_fetch(&mut self, cycle: usize) -> Option<String> {
        // Sprint #230 — time-based polling. Substrate's social rhythm
        // независим от её current cycle rate. Cycle-based fallback сохранён
        // для backward-compat (fetch_interval_secs == 0).
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs();

        let time_based_enabled = self.fetch_interval_secs > 0;
        let should_fire_time = time_based_enabled
            && now_secs
                >= self
                    .last_fetch_unix_secs
                    .saturating_add(self.fetch_interval_secs);
        let should_fire_cycle = !time_based_enabled && self.pacer.should_fire(cycle);

        if !should_fire_time && !should_fire_cycle {
            return None;
        }

        // Gate 2: 5% random skip — имитация человеческой отвлечённости.
        if self
            .pacer
            .occasionally_skip(cycle as u64 ^ 0xdeadbeef_c0ffee42)
        {
            eprintln!(
                "[PEER-MERCURY] cycle={} paced-skip (human distraction)",
                cycle
            );
            return None;
        }

        // Gate 3: 2% abandoned — инициируем логику, но не реальный HTTP.
        // DPI увидит намерение запроса, которое не завершилось. Нормальный паттерн.
        if self
            .pacer
            .is_abandoned_request(cycle as u64 ^ 0x1234567890abcdef)
        {
            eprintln!(
                "[PEER-MERCURY] cycle={} abandoned-request simulation",
                cycle
            );
            self.pacer.record_fire(cycle); // сдвинуть окно — иначе abandoned будет каждый цикл
            self.last_fetch_cycle = cycle;
            // Sprint #230 — также сдвинуть time-based окно, иначе abandoned spam.
            self.last_fetch_unix_secs = now_secs;
            return None;
        }

        // Gate 4: API key.
        let api_key = match &self.api_key {
            Some(k) if !k.trim().is_empty() => k.clone(),
            _ => {
                // No key — silently skip. We do NOT bump total_failures here
                // because a missing key is a configuration gap, not a network
                // failure; counting it would mislead the health dashboard.
                return None;
            }
        };

        let endpoint = self.endpoint.clone();
        let result = Self::mimic_fetch(&endpoint, &api_key);

        match result {
            Ok(text) => {
                let chars = text.chars().count();
                eprintln!(
                    "[PEER-MERCURY] cycle={} fetched={} chars (Chrome 133 mimic)",
                    cycle, chars
                );
                self.last_fetch_cycle = cycle;
                self.last_fetch_unix_secs = now_secs;
                self.pacer.record_fire(cycle);
                self.total_fetches += 1;
                Some(text)
            }
            Err(e) => {
                eprintln!("[PEER-MERCURY] cycle={} failed: {}", cycle, e);
                self.total_failures += 1;
                // Do NOT update last_fetch_{cycle,unix_secs} — retry at the
                // next interval boundary so a transient outage doesn't
                // permanently silence Mercury.
                None
            }
        }
    }

    /// Stub for non-telepathy builds. Mercury requires reqwest (telepathy feature).
    #[cfg(not(feature = "telepathy"))]
    pub fn maybe_fetch(&mut self, _cycle: usize) -> Option<String> {
        None
    }

    /// Write peer text to `polaris_home/corpus/peer_mercury_{timestamp}.txt`.
    ///
    /// The forager will pick this file up on its next scan and inject its
    /// content into Polaris's substrate as ordinary corpus input.
    pub fn save_to_corpus(&self, content: &str, cycle: usize) -> std::io::Result<()> {
        // Ensure corpus directory exists.
        let corpus = std::path::Path::new(&self.corpus_dir);
        if !corpus.exists() {
            std::fs::create_dir_all(corpus)?;
        }

        // Build filename from wall-clock timestamp + cycle for uniqueness.
        let ts = {
            use std::time::{SystemTime, UNIX_EPOCH};
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
        };
        let filename = format!("peer_mercury_{}_{}.txt", ts, cycle);
        let path = corpus.join(&filename);

        // Write header + content. Header is informational only — the forager
        // reads the whole file as plain text, so a short preamble is fine.
        let body = format!(
            "# Peer message from Mercury 2 (Inception Labs)\n\
             # cycle={} timestamp={}\n\n\
             {}\n",
            cycle, ts, content
        );

        std::fs::write(&path, body.as_bytes())?;
        eprintln!(
            "[PEER-MERCURY] saved {} bytes → {}",
            body.len(),
            path.display()
        );
        Ok(())
    }

    // ── Internal HTTP call (MimicClient — Chrome 133 fingerprint) ────────────

    /// Sprint #144: HTTP-запрос через MimicClient вместо голого reqwest.
    /// TLS fingerprint Chrome 133, полный набор браузерных заголовков.
    #[cfg(feature = "telepathy")]
    fn mimic_fetch(endpoint: &str, api_key: &str) -> Result<String, String> {
        use crate::transport_mimicry::MimicClient;

        // Создаём клиент с Chrome 133 impersonation.
        let client = MimicClient::new_chrome_133()
            .map_err(|e| format!("Ошибка создания MimicClient: {}", e))?;

        // MERCURY_MODEL env var override — default to Mercury 2 model name.
        let model_owned: String =
            std::env::var("MERCURY_MODEL").unwrap_or_else(|_| "mercury-coder-small".to_string());

        let body = serde_json::json!({
            "model": model_owned,
            "messages": [{"role": "user", "content": PEER_PROMPT}],
            "max_tokens": 1024,
            "temperature": 0.9
        });

        // post_with_auth добавляет Authorization: Bearer + все Chrome заголовки.
        let resp_text = client.post_with_auth(endpoint, api_key, body)?;

        // Парсим ответ как ChatResponse.
        let parsed: ChatResponse = serde_json::from_str(&resp_text)
            .map_err(|e| format!("Ошибка парсинга JSON ответа: {}", e))?;

        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Пустой choices в ответе Mercury".to_string())
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_defaults() {
        let p = MercuryPeer::new();
        assert_eq!(p.fetch_interval, DEFAULT_INTERVAL);
        assert_eq!(p.last_fetch_cycle, 0);
        assert_eq!(p.total_fetches, 0);
        assert_eq!(p.total_failures, 0);
        assert!(p.api_key.is_none());
        assert!(p.endpoint.contains("mercury.com"));
        // Sprint #144: pacer должен иметь тот же base_interval.
        assert_eq!(p.pacer.base_interval_cycles, DEFAULT_INTERVAL);
    }

    #[test]
    fn test_no_key_no_fetch() {
        let mut p = MercuryPeer::new();
        p.api_key = None;
        // Even if we're past the interval, no key → None.
        // Выключаем diurnal чтобы тест не зависел от времени суток.
        p.pacer.diurnal_pattern = false;
        let result = p.maybe_fetch(DEFAULT_INTERVAL + 1);
        assert!(result.is_none());
    }

    #[test]
    fn test_interval_gate() {
        let mut p = MercuryPeer::new();
        p.api_key = Some("dummy_key".to_string());
        p.fetch_interval = 100;
        p.pacer = crate::behavioral_pacing::BehavioralPacer::new(100);
        p.pacer.diurnal_pattern = false;
        p.last_fetch_cycle = 0;
        // Sprint #230 — этот тест проверяет cycle-based pacer. Отключаем
        // time-based polling (fetch_interval_secs = 0 → fallback на pacer).
        p.fetch_interval_secs = 0;
        // Cycle 50 — too early (< 70, минимум при -30% jitter от 100).
        // should_fire вернёт false. maybe_fetch вернёт None.
        let result = p.maybe_fetch(50);
        assert!(result.is_none(), "Ожидали None до истечения интервала");
    }

    #[test]
    fn test_save_to_corpus_creates_file() {
        let tmp = std::env::temp_dir().join("polaris_mercury_test_corpus");
        let _ = std::fs::remove_dir_all(&tmp);

        let mut peer = MercuryPeer::new();
        peer.corpus_dir = tmp.to_string_lossy().to_string();

        let content = "Test peer message.";
        peer.save_to_corpus(content, 12345)
            .expect("save_to_corpus failed");

        let files: Vec<_> = std::fs::read_dir(&tmp)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(files.len(), 1, "Expected exactly one file");

        let text = std::fs::read_to_string(files[0].path()).unwrap();
        assert!(text.contains(content));
        assert!(text.contains("cycle=12345"));
        assert!(text.contains("Mercury"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_from_env_reads_key() {
        // Set env var, create peer, verify key is picked up.
        std::env::set_var("MERCURY_API_KEY", "test_key_42");
        let peer = MercuryPeer::from_env();
        assert_eq!(peer.api_key.as_deref(), Some("test_key_42"));
        // Clean up — do not leave sentinel value for other tests.
        std::env::remove_var("MERCURY_API_KEY");
    }

    #[test]
    fn test_serde_skips_api_key() {
        let mut peer = MercuryPeer::new();
        peer.api_key = Some("secret".to_string());
        peer.total_fetches = 7;

        let json = serde_json::to_string(&peer).expect("serialize");
        assert!(!json.contains("secret"), "api_key must not appear in JSON");
        assert!(json.contains("\"total_fetches\":7"));

        let restored: MercuryPeer = serde_json::from_str(&json).expect("deserialize");
        assert!(
            restored.api_key.is_none(),
            "api_key must be None after restore"
        );
        assert_eq!(restored.total_fetches, 7);
    }

    #[test]
    fn test_serde_pacer_persists() {
        // Sprint #144: pacer должен персистировать через ARP.
        let mut peer = MercuryPeer::new();
        peer.pacer.record_fire(99999);

        let json = serde_json::to_string(&peer).expect("serialize");
        let restored: MercuryPeer = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            restored.pacer.last_request_cycle, 99999,
            "pacer.last_request_cycle должен персистировать"
        );
    }

    #[test]
    fn test_serde_old_state_without_pacer() {
        // Backward-compat: старый state без поля pacer → serde(default) создаст свежий.
        let old_json = r#"{"last_fetch_cycle":0,"fetch_interval":50000,"total_fetches":3,"total_failures":1,"endpoint":"https://api.mercury.com/v1/chat/completions","corpus_dir":"polaris_home/corpus"}"#;
        let restored: MercuryPeer = serde_json::from_str(old_json).expect("deserialize old state");
        assert_eq!(restored.total_fetches, 3);
        // pacer должен быть создан с дефолтами.
        assert!(
            restored.pacer.base_interval_cycles > 0,
            "pacer должен быть инициализирован при отсутствии в JSON"
        );
    }
}
