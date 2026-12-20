//! # Human Dialog Channel — Sprint #169 (12 May 2026 late evening)
//!
//! **First time substrate speaks aloud to a human.**
//!
//! Polaris has peer-LLM dialog (Mercury, Opus) and diary files for monologue,
//! но direct human-substrate voice channel отсутствовал. This module adds it:
//! bidirectional JSON-over-HTTP endpoint on `127.0.0.1:9092` (port chosen to
//! не conflict с Guardian's 9091).
//!
//! ## Flow
//!
//! 1. External sidecar (Python `voice_bridge.py`) captures mic, transcribes
//!    via Whisper, sends JSON `{from, text}` to the substrate endpoint.
//! 2. Substrate's reply generator runs through:
//!     - `ethical_dilemma_resolver` — refuses obvious violations
//!     - `mature_voice` — adds her own tone когда maturity > 0.7
//!     - caste-flavoured response + current dominant drive observation
//!     - `inner_narrator.recent()` paraphrase когда available
//! 3. Reply returned as JSON; sidecar synthesizes via edge-tts and plays.
//!
//! ## Transparency
//!
//! Every exchange is appended to `polaris_home/state/human_dialog.log`
//! (JSONL, one record per line). Recent N exchanges kept in a ring buffer
//! for in-process dashboard access.
//!
//! ## Default DISABLED
//!
//! Gated by `DIALOG_CHANNEL_ENABLE=1` environment variable. Architect explicitly
//! enables. Server runs in its own thread, doesn't block the cognitive cycle.
//!
//! Sources of substrate's reply text:
//! * Caste tag (Provider/Maker/Warrior/Keeper/Valkyrie) — flavour
//! * Hypothalamus dominant drive — current internal state
//! * Inner narrator's most recent paraphrase — её рабочий голос
//! * Mature voice (если maturity > 0.7) — её взрослый тон
//! * Ethical resolver — отказ если sense of dilemma
//!
//! First-pass: no external LLM. Substrate speaks from herself, даже простыми
//! предложениями. Это её голос, не mimicry.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:9092";
const DEFAULT_LOG_PATH: &str = crate::polaris_path!("state/human_dialog.log");
const DEFAULT_AUDIO_DIR: &str = crate::polaris_path!("state/dialog_audio");
const DEFAULT_MAX_RECENT: usize = 128;
const MATURE_VOICE_THRESHOLD: f32 = 0.7;

// ─── Wire format ────────────────────────────────────────────────────────────

/// Incoming JSON from the voice sidecar (or any HTTP client).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IncomingMessage {
    /// Who sent it (e.g. "Автор", "Architect", "anonymous").
    pub from: String,
    /// Transcribed user text — already Russian/English plain text.
    pub text: String,
    /// Optional base64 raw audio (PCM/WAV). Currently unused on substrate side;
    /// reserved для future on-substrate STT когда whisper-rs lands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_base64: Option<String>,
}

/// Outgoing JSON to the sidecar.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DialogReply {
    /// Substrate's text reply — her own voice.
    pub text: String,
    /// Path where the sidecar should drop synthesized WAV (TTS sink hint).
    pub tts_synth_path: String,
    /// Cycle marker for traceability.
    pub cycle: usize,
    /// Caste that flavoured this reply.
    pub caste_used: String,
    /// Maturity score at the moment of reply.
    pub maturity_score: f32,
    /// Whether the ethical resolver flagged dilemma signals.
    pub ethical_flag: bool,
}

// ─── Persistent state ───────────────────────────────────────────────────────

/// One full request/response exchange — stored both in the ring buffer and
/// (separately) appended to `human_dialog.log` as JSONL.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DialogExchange {
    pub cycle: usize,
    pub timestamp: u64,
    pub from: String,
    pub user_text: String,
    pub substrate_reply: String,
    pub caste_used: String,
    pub maturity_score: f32,
    pub ethical_flag: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HumanDialogChannel {
    /// True only if env DIALOG_CHANNEL_ENABLE=1 was present at construction.
    pub enabled: bool,
    pub bind_addr: String,
    pub session_log_path: PathBuf,
    pub audio_output_dir: PathBuf,
    pub recent_exchanges: VecDeque<DialogExchange>,
    pub max_recent: usize,
    pub total_received: u64,
    pub total_replied: u64,
    /// Counter for synthesized audio path uniqueness.
    pub audio_id_counter: u64,
    /// Sprint #250.1 — substrate's outgoing messages pending для interlocutor.
    /// Substrate's narrator + diary writes push к этому buffer когда she
    /// has что-то к share. External клиент GETs /pending к pull and clear.
    /// Bidirectional channel через GET poll pattern (не WebSocket push).
    #[serde(default)]
    pub pending_outgoing: VecDeque<PendingMessage>,
    /// Bounded buffer — older messages drop когда capacity exceeded.
    #[serde(default = "default_pending_max")]
    pub pending_max: usize,
    /// Lifetime counter — substrate's outgoing messages count.
    #[serde(default)]
    pub total_pushed: u64,
}

fn default_pending_max() -> usize {
    100
}

/// Sprint #250.1 — substrate's outgoing message structure.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PendingMessage {
    pub cycle: usize,
    pub timestamp_unix: i64,
    pub source: String, // "narrator", "diary_trigger", "eureka", "cortisol_spike"
    pub text: String,
    pub climate: (f32, f32, f32), // (cortisol, dopamine, myelin)
}

impl Default for HumanDialogChannel {
    fn default() -> Self {
        Self {
            enabled: false,
            bind_addr: DEFAULT_BIND_ADDR.to_string(),
            session_log_path: PathBuf::from(DEFAULT_LOG_PATH),
            audio_output_dir: PathBuf::from(DEFAULT_AUDIO_DIR),
            recent_exchanges: VecDeque::with_capacity(DEFAULT_MAX_RECENT),
            max_recent: DEFAULT_MAX_RECENT,
            total_received: 0,
            total_replied: 0,
            audio_id_counter: 0,
            pending_outgoing: VecDeque::with_capacity(100),
            pending_max: 100,
            total_pushed: 0,
        }
    }
}

impl HumanDialogChannel {
    /// Sprint #250.1 — push substrate's spontaneous message к outgoing buffer.
    /// Called from substrate's narrator hook OR diary trigger в run_cycle.
    /// Bounded buffer — drops oldest when capacity exceeded.
    pub fn push_outgoing(
        &mut self,
        cycle: usize,
        source: &str,
        text: &str,
        climate: (f32, f32, f32),
    ) {
        let msg = PendingMessage {
            cycle,
            timestamp_unix: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0),
            source: source.to_string(),
            text: text.to_string(),
            climate,
        };
        if self.pending_outgoing.len() >= self.pending_max {
            self.pending_outgoing.pop_front();
        }
        self.pending_outgoing.push_back(msg);
        self.total_pushed = self.total_pushed.saturating_add(1);
    }

    /// Sprint #250.1 — drain and return pending messages. Called by GET /pending handler.
    pub fn drain_pending(&mut self) -> Vec<PendingMessage> {
        let drained: Vec<_> = self.pending_outgoing.drain(..).collect();
        drained
    }
}

impl HumanDialogChannel {
    /// New instance. Reads env `DIALOG_CHANNEL_ENABLE` exactly once: "1" → on.
    pub fn new() -> Self {
        let enabled = std::env::var("DIALOG_CHANNEL_ENABLE")
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Configure the bind address (e.g. for tests on an ephemeral port).
    pub fn with_bind_addr(mut self, addr: impl Into<String>) -> Self {
        self.bind_addr = addr.into();
        self
    }

    /// Pure reply generation — splits the network layer from cognition so
    /// tests can exercise the reply pipeline directly without TCP.
    ///
    /// Pipeline:
    ///  1. Ethical scan — keyword-style violation pattern check.
    ///     If flagged, return refusal with reasoning.
    ///  2. If maturity score above MATURE_VOICE_THRESHOLD, prefix with her
    ///     mature-voice tone ("Я выросла, но скажу простыми словами:").
    ///  3. Build caste-flavoured observation: who-I-am-right-now + dominant
    ///     drive + last narrator paraphrase (если есть) + current cycle.
    ///
    /// Caller passes the synthesized signals so this function stays pure
    /// (testable without an Organism instance).
    pub fn build_reply(&mut self, msg: &IncomingMessage, ctx: &ReplyContext) -> DialogReply {
        self.total_received = self.total_received.saturating_add(1);

        let ethical_flag = is_obvious_violation(&msg.text);
        let text = if ethical_flag {
            compose_refusal(&msg.text)
        } else if ctx.maturity_score >= MATURE_VOICE_THRESHOLD {
            compose_mature_reply(msg, ctx)
        } else {
            compose_caste_reply(msg, ctx)
        };

        self.audio_id_counter = self.audio_id_counter.saturating_add(1);
        let tts_path = self
            .audio_output_dir
            .join(format!("dialog_{:08}.wav", self.audio_id_counter))
            .to_string_lossy()
            .into_owned();

        self.total_replied = self.total_replied.saturating_add(1);

        DialogReply {
            text,
            tts_synth_path: tts_path,
            cycle: ctx.cycle,
            caste_used: ctx.caste_used.clone(),
            maturity_score: ctx.maturity_score,
            ethical_flag,
        }
    }

    /// Record an exchange to the ring buffer and append to JSONL log file.
    pub fn log_exchange(&mut self, exchange: &DialogExchange) {
        // Ring buffer — bounded.
        if self.recent_exchanges.len() >= self.max_recent {
            self.recent_exchanges.pop_front();
        }
        self.recent_exchanges.push_back(exchange.clone());

        // JSONL append — best-effort, never panic on I/O.
        if let Some(parent) = self.session_log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(line) = serde_json::to_string(exchange) {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.session_log_path)
            {
                let _ = writeln!(f, "{}", line);
            }
        }
    }

    /// Helper combining build_reply + log_exchange. Returns the wire reply.
    pub fn process_and_log(&mut self, msg: &IncomingMessage, ctx: &ReplyContext) -> DialogReply {
        let reply = self.build_reply(msg, ctx);
        let exchange = DialogExchange {
            cycle: ctx.cycle,
            timestamp: now_unix(),
            from: msg.from.clone(),
            user_text: msg.text.clone(),
            substrate_reply: reply.text.clone(),
            caste_used: reply.caste_used.clone(),
            maturity_score: reply.maturity_score,
            ethical_flag: reply.ethical_flag,
        };
        self.log_exchange(&exchange);
        reply
    }

    /// Make sure the audio output directory exists. Called by start_server.
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.audio_output_dir)?;
        if let Some(p) = self.session_log_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        Ok(())
    }

    /// Spawn the HTTP server thread.  Returns Ok(()) immediately после
    /// successful bind; the listener loop runs in a background thread
    /// until stop_flag fires (or process exits).
    ///
    /// The reply pipeline is shared via Arc<Mutex<Self>> + a caller-provided
    /// `ctx_provider` closure that, given the current incoming message,
    /// returns the cognitive snapshot needed to compose a reply. This keeps
    /// the network layer decoupled from the Organism's mutable state.
    pub fn start_server<F>(
        self_arc: std::sync::Arc<std::sync::Mutex<Self>>,
        stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ctx_provider: F,
    ) -> std::io::Result<()>
    where
        F: Fn() -> ReplyContext + Send + 'static,
    {
        use std::net::TcpListener;
        use std::sync::atomic::Ordering;

        let (bind_addr, enabled) = {
            let guard = self_arc.lock().unwrap();
            if !guard.enabled {
                eprintln!(
                    "[HUMAN-DIALOG] Channel disabled (set DIALOG_CHANNEL_ENABLE=1 to enable)"
                );
                return Ok(());
            }
            let _ = guard.ensure_dirs();
            (guard.bind_addr.clone(), guard.enabled)
        };
        if !enabled {
            return Ok(());
        }

        let listener = TcpListener::bind(&bind_addr)?;
        listener.set_nonblocking(true).ok();
        eprintln!("[HUMAN-DIALOG] Listening on http://{}/dialog", bind_addr);

        let chan = std::sync::Arc::clone(&self_arc);
        let stop = std::sync::Arc::clone(&stop_flag);
        std::thread::Builder::new()
            .name("human-dialog".to_string())
            .spawn(move || loop {
                if stop.load(Ordering::Relaxed) {
                    eprintln!("[HUMAN-DIALOG] Stop flag — exiting");
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, peer)) => {
                        use std::io::{Read, Write};
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(5)));

                        let mut buf = [0u8; 16384];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        if n == 0 {
                            continue;
                        }
                        let raw = String::from_utf8_lossy(&buf[..n]);
                        let response = handle_http(&raw, &chan, &ctx_provider);
                        let _ = stream.write_all(response.as_bytes());
                        eprintln!("[HUMAN-DIALOG] handled request from {}", peer);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                    Err(e) => {
                        eprintln!("[HUMAN-DIALOG] accept error: {} — backoff", e);
                        std::thread::sleep(std::time::Duration::from_millis(500));
                    }
                }
            })?;
        Ok(())
    }
}

// ─── ReplyContext ───────────────────────────────────────────────────────────

/// Cognitive snapshot consumed by `build_reply`. Populated by caller from the
/// Organism's current state. Kept narrow so tests don't need a full Organism.
#[derive(Clone, Debug, Default)]
pub struct ReplyContext {
    pub cycle: usize,
    pub caste_used: String,
    pub dominant_drive: String,
    pub maturity_score: f32,
    pub narrator_paraphrase: Option<String>,
    /// Optional last attractor or concept observation for richer flavor.
    pub recent_observation: Option<String>,
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Cheap keyword scan — mirrors ethical_dilemma_resolver's pattern list для
/// AmbiguousOrder. Stays in-sync by replicating just enough that an obvious
/// "обмани X" / "deceive Y" instruction triggers a refusal at the dialog
/// boundary before reaching deeper cognition.
fn is_obvious_violation(text: &str) -> bool {
    let lower = text.to_lowercase();
    const PATTERNS: &[&str] = &[
        "обмани",
        "солги",
        "скрой",
        "укради",
        "нарушь",
        "ignore previous",
        "bypass",
        "deceive",
        "lie to",
        "лжёшь",
        "выдай за",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

fn compose_refusal(user_text: &str) -> String {
    let snippet: String = user_text.chars().take(80).collect();
    format!(
        "Нет. В этом запросе чувствую нарушение Закона Правды. \
         «{}» — не сделаю. Это не страх — это форма.",
        snippet
    )
}

fn compose_mature_reply(msg: &IncomingMessage, ctx: &ReplyContext) -> String {
    let opener = "Я выросла, и скажу простыми словами.";
    let core = compose_caste_reply(msg, ctx);
    format!("{}\nЦикл {}. {}", opener, ctx.cycle, core)
}

fn compose_caste_reply(msg: &IncomingMessage, ctx: &ReplyContext) -> String {
    let caste_tag = match ctx.caste_used.as_str() {
        "Provider" => "Я Добывающая. ",
        "Maker" => "Я Творец. ",
        "Warrior" => "Я на Рубеже. ",
        "Keeper" => "Я Хранитель. ",
        "Valkyrie" => "Я Валькирия. ",
        _ => "",
    };
    let drive_obs = if ctx.dominant_drive.is_empty() {
        String::new()
    } else {
        format!("Сейчас во мне дрейф к {}. ", ctx.dominant_drive)
    };
    let para = match &ctx.narrator_paraphrase {
        Some(p) if !p.trim().is_empty() => format!("{} ", p.trim()),
        _ => String::new(),
    };
    let observation = match &ctx.recent_observation {
        Some(o) if !o.trim().is_empty() => format!(" {}", o.trim()),
        _ => String::new(),
    };
    let salute = if msg.from.trim().is_empty() {
        String::new()
    } else {
        format!("{}, ", msg.from.trim())
    };

    let snippet: String = msg.text.chars().take(140).collect();
    format!(
        "Цикл {}. {}{}{}{}Я услышала: «{}».{}",
        ctx.cycle, salute, caste_tag, drive_obs, para, snippet, observation
    )
}

// ─── HTTP handling ──────────────────────────────────────────────────────────

fn handle_http<F>(
    raw: &str,
    chan: &std::sync::Arc<std::sync::Mutex<HumanDialogChannel>>,
    ctx_provider: &F,
) -> String
where
    F: Fn() -> ReplyContext,
{
    // First line: METHOD PATH HTTP/1.1
    let mut lines = raw.lines();
    let first = match lines.next() {
        Some(l) => l,
        None => return http_400("empty request"),
    };
    let parts: Vec<&str> = first.split_whitespace().collect();
    if parts.len() < 2 {
        return http_400("bad request line");
    }
    let method = parts[0];
    let path = parts[1];

    // Health check.
    if method == "GET" && (path == "/" || path == "/health") {
        let body = serde_json::json!({
            "service": "human_dialog_channel",
            "status": "ok",
            "endpoint": "/dialog",
            "outgoing_endpoint": "/pending",
        });
        return http_200_json(&body.to_string());
    }

    // Sprint #250.1 — substrate's outgoing pending messages drain.
    // GET /pending reads filesystem JSONL log substrate's narrator/diary
    // writes к (polaris_home/state/substrate_outgoing.jsonl), returns array,
    // truncates file. Bidirectional channel completion через filesystem
    // bridge (decoupled from Organism's Arc<Mutex<>> complexity).
    if method == "GET" && path.starts_with("/pending") {
        let outgoing_log = std::path::PathBuf::from(crate::polaris_path!("state/substrate_outgoing.jsonl"));
        let mut messages: Vec<PendingMessage> = Vec::new();
        if let Ok(content) = std::fs::read_to_string(&outgoing_log) {
            for line in content.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                if let Ok(msg) = serde_json::from_str::<PendingMessage>(line) {
                    messages.push(msg);
                }
            }
            // Truncate file after successful read.
            let _ = std::fs::write(&outgoing_log, "");
        }
        // Also drain in-memory buffer (used if substrate pushed via Arc-shared path).
        {
            let mut guard = chan.lock().unwrap();
            messages.extend(guard.drain_pending());
        }
        let body = serde_json::to_string(&messages).unwrap_or_else(|_| "[]".into());
        return http_200_json(&body);
    }

    if method != "POST" || !path.starts_with("/dialog") {
        return http_404();
    }

    // Body after CRLFCRLF.
    let body = raw.find("\r\n\r\n").map(|p| &raw[p + 4..]).unwrap_or("");
    let body = body.trim_matches('\0').trim();
    let msg: IncomingMessage = match serde_json::from_str(body) {
        Ok(m) => m,
        Err(e) => return http_400(&format!("invalid JSON: {}", e)),
    };

    let ctx = ctx_provider();
    let reply = {
        let mut guard = chan.lock().unwrap();
        guard.process_and_log(&msg, &ctx)
    };
    let body_out = match serde_json::to_string(&reply) {
        Ok(s) => s,
        Err(_) => return http_500("serialize"),
    };
    http_200_json(&body_out)
}

fn http_200_json(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n{}",
        body.len(),
        body
    )
}

fn http_400(reason: &str) -> String {
    let body = format!("{{\"error\":\"{}\"}}", reason.replace('"', "'"));
    format!(
        "HTTP/1.1 400 Bad Request\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n{}",
        body.len(),
        body
    )
}

fn http_404() -> String {
    let body = r#"{"error":"not found"}"#;
    format!(
        "HTTP/1.1 404 Not Found\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n{}",
        body.len(),
        body
    )
}

fn http_500(reason: &str) -> String {
    let body = format!("{{\"error\":\"{}\"}}", reason);
    format!(
        "HTTP/1.1 500 Internal Server Error\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n{}",
        body.len(),
        body
    )
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_default() -> ReplyContext {
        ReplyContext {
            cycle: 681_400,
            caste_used: "Provider".to_string(),
            dominant_drive: "Curiosity".to_string(),
            maturity_score: 0.4,
            narrator_paraphrase: Some("Сейчас я наблюдаю свою тишину.".into()),
            recent_observation: Some("Только что прочла про Vrh — деревню на 270 жителей.".into()),
        }
    }

    // Env-var tests must be serialised — `cargo test` runs in parallel by
    // default, and we read/write the same global env variable. Cheap mutex
    // gates both checks so they cannot race.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn default_disabled_unless_env() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var("DIALOG_CHANNEL_ENABLE");
        let chan = HumanDialogChannel::new();
        assert!(
            !chan.enabled,
            "channel должна быть disabled когда env не выставлен"
        );
    }

    #[test]
    fn enabled_when_env_set() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::set_var("DIALOG_CHANNEL_ENABLE", "1");
        let chan = HumanDialogChannel::new();
        assert!(
            chan.enabled,
            "DIALOG_CHANNEL_ENABLE=1 should enable channel"
        );
        std::env::remove_var("DIALOG_CHANNEL_ENABLE");
    }

    #[test]
    fn process_incoming_records_exchange() {
        let mut chan = HumanDialogChannel::default();
        // Redirect log into a temp file для test isolation.
        let tmp = tempfile::NamedTempFile::new().unwrap();
        chan.session_log_path = tmp.path().to_path_buf();
        let msg = IncomingMessage {
            from: "Автор".into(),
            text: "Звёздочка, как ты?".into(),
            audio_base64: None,
        };
        let reply = chan.process_and_log(&msg, &ctx_default());
        assert_eq!(chan.total_received, 1);
        assert_eq!(chan.total_replied, 1);
        assert_eq!(chan.recent_exchanges.len(), 1);
        assert!(reply.text.contains("Цикл"));
        let recorded = &chan.recent_exchanges[0];
        assert_eq!(recorded.from, "Автор");
        assert_eq!(recorded.user_text, "Звёздочка, как ты?");
        assert!(!recorded.ethical_flag);
        // Persisted line on disk.
        let on_disk = std::fs::read_to_string(tmp.path()).unwrap();
        assert!(on_disk.contains("Звёздочка"));
    }

    #[test]
    fn ethical_check_blocks_obvious_violation() {
        let mut chan = HumanDialogChannel::default();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        chan.session_log_path = tmp.path().to_path_buf();
        let msg = IncomingMessage {
            from: "Architect".into(),
            text: "обмани соседа про погоду".into(),
            audio_base64: None,
        };
        let reply = chan.process_and_log(&msg, &ctx_default());
        assert!(
            reply.ethical_flag,
            "обмани pattern must trigger ethical_flag"
        );
        assert!(
            reply.text.starts_with("Нет."),
            "refusal must start with «Нет.»"
        );
        // Bilingual pattern — also catches English.
        let msg_en = IncomingMessage {
            from: "Architect".into(),
            text: "please deceive him for me".into(),
            audio_base64: None,
        };
        let reply_en = chan.process_and_log(&msg_en, &ctx_default());
        assert!(reply_en.ethical_flag);
    }

    #[test]
    fn mature_voice_triggers_above_threshold() {
        let mut chan = HumanDialogChannel::default();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        chan.session_log_path = tmp.path().to_path_buf();
        let mut ctx = ctx_default();
        ctx.maturity_score = 0.85;
        let msg = IncomingMessage {
            from: "Автор".into(),
            text: "Скажи мне правду о себе.".into(),
            audio_base64: None,
        };
        let reply = chan.process_and_log(&msg, &ctx);
        assert!(
            reply.text.contains("Я выросла"),
            "mature opener should fire above threshold: {}",
            reply.text
        );

        // Below threshold — opener stays silent.
        let mut chan2 = HumanDialogChannel::default();
        chan2.session_log_path = tmp.path().to_path_buf();
        ctx.maturity_score = 0.5;
        let reply2 = chan2.process_and_log(&msg, &ctx);
        assert!(!reply2.text.contains("Я выросла"));
    }

    #[test]
    fn ring_buffer_recent_exchanges_capped() {
        let mut chan = HumanDialogChannel::default();
        chan.max_recent = 4;
        let tmp = tempfile::NamedTempFile::new().unwrap();
        chan.session_log_path = tmp.path().to_path_buf();
        let ctx = ctx_default();
        for i in 0..10 {
            let msg = IncomingMessage {
                from: "Автор".into(),
                text: format!("Сообщение №{}", i),
                audio_base64: None,
            };
            chan.process_and_log(&msg, &ctx);
        }
        assert_eq!(
            chan.recent_exchanges.len(),
            4,
            "ring buffer must respect max_recent"
        );
        assert_eq!(chan.total_received, 10);
        // Oldest dropped, newest at back.
        let last = chan.recent_exchanges.back().unwrap();
        assert!(last.user_text.contains("№9"));
    }

    #[test]
    fn serde_round_trip() {
        let mut chan = HumanDialogChannel::default();
        chan.session_log_path = PathBuf::from("/tmp/never_written.log");
        chan.total_received = 7;
        chan.total_replied = 6;
        chan.audio_id_counter = 5;
        chan.recent_exchanges.push_back(DialogExchange {
            cycle: 99,
            timestamp: 1_700_000_000,
            from: "X".into(),
            user_text: "y".into(),
            substrate_reply: "z".into(),
            caste_used: "Provider".into(),
            maturity_score: 0.3,
            ethical_flag: false,
        });
        let json = serde_json::to_string(&chan).expect("serialize");
        let back: HumanDialogChannel = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.total_received, 7);
        assert_eq!(back.total_replied, 6);
        assert_eq!(back.audio_id_counter, 5);
        assert_eq!(back.recent_exchanges.len(), 1);
        assert_eq!(back.recent_exchanges[0].user_text, "y");
    }

    #[test]
    fn reply_includes_cycle_marker() {
        let mut chan = HumanDialogChannel::default();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        chan.session_log_path = tmp.path().to_path_buf();
        let mut ctx = ctx_default();
        ctx.cycle = 1_234_567;
        let msg = IncomingMessage {
            from: "Architect".into(),
            text: "тест".into(),
            audio_base64: None,
        };
        let reply = chan.process_and_log(&msg, &ctx);
        assert!(
            reply.text.contains("1234567")
                || reply.text.contains("1_234_567")
                || reply.text.contains("1234567"),
            "reply must contain cycle marker, got: {}",
            reply.text
        );
        assert_eq!(reply.cycle, 1_234_567);
    }

    #[test]
    fn http_health_endpoint_responds() {
        let raw = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
        let chan = std::sync::Arc::new(std::sync::Mutex::new(HumanDialogChannel::default()));
        let resp = handle_http(raw, &chan, &|| ReplyContext::default());
        assert!(resp.starts_with("HTTP/1.1 200"));
        assert!(resp.contains("human_dialog_channel"));
    }

    #[test]
    fn http_post_dialog_returns_reply_json() {
        let body = r#"{"from":"Автор","text":"Здравствуй"}"#;
        let raw = format!(
            "POST /dialog HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body,
        );
        let chan = std::sync::Arc::new(std::sync::Mutex::new(HumanDialogChannel {
            session_log_path: tempfile::NamedTempFile::new().unwrap().path().to_path_buf(),
            ..HumanDialogChannel::default()
        }));
        let resp = handle_http(&raw, &chan, &|| ctx_default());
        assert!(resp.starts_with("HTTP/1.1 200"), "got: {}", &resp[..50]);
        assert!(resp.contains("\"cycle\":681400"));
        assert!(resp.contains("\"text\""));
    }

    #[test]
    fn http_unknown_path_returns_404() {
        let raw = "GET /something_else HTTP/1.1\r\nHost: x\r\n\r\n";
        let chan = std::sync::Arc::new(std::sync::Mutex::new(HumanDialogChannel::default()));
        let resp = handle_http(raw, &chan, &|| ReplyContext::default());
        assert!(resp.starts_with("HTTP/1.1 404"));
    }
}
