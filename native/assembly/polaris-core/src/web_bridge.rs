//! WebBridge — Direct connection to DeepSeek V4 chat API.
//!
//! Emulates a browser session to communicate with DeepSeek's web interface,
//! eliminating the need for paid API intermediaries.
//!
//! Features:
//!   - Cookie-based session management
//!   - Rate limiting (min 3s between messages)
//!   - Encrypted session persistence for crash recovery
//!   - Automatic re-initialization on session expiry
//!
//! Sprint #25 (zero-tolerance pass) — Sprints #16/#17 removed the
//! DeepSeekBridge from the active runtime. This module is still
//! referenced under `#[cfg(feature = "telepathy")]` (see
//! telepathy.rs:20), so deleting it would break the optional
//! telepathy feature. On default builds (no telepathy), all of its
//! constants/fields/functions become dead. Module-level
//! allow(dead_code) silences the warnings without dropping the
//! file — kept available for any future re-activation.
#![allow(dead_code)]

use serde::{Deserialize, Serialize};

/// Errors from the WebBridge
#[derive(Debug)]
pub enum WebBridgeError {
    /// HTTP request failed
    HttpError(String),
    /// Session expired, needs re-init
    SessionExpired,
    /// Rate limited by server
    RateLimited(u64),
    /// Captcha required — critical alert
    CaptchaRequired,
    /// JSON parse error
    ParseError(String),
    /// Encryption/decryption error
    CryptoError(String),
    /// Empty response
    EmptyResponse,
}

impl std::fmt::Display for WebBridgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HttpError(e) => write!(f, "HTTP error: {}", e),
            Self::SessionExpired => write!(f, "Session expired"),
            Self::RateLimited(s) => write!(f, "Rate limited, retry in {}s", s),
            Self::CaptchaRequired => write!(f, "CAPTCHA required — pausing"),
            Self::ParseError(e) => write!(f, "Parse error: {}", e),
            Self::CryptoError(e) => write!(f, "Crypto error: {}", e),
            Self::EmptyResponse => write!(f, "Empty response from DeepSeek"),
        }
    }
}

/// DeepSeek chat API base URL
const DEEPSEEK_API_BASE: &str = "https://chat.deepseek.com/api/v0";
/// DeepSeek web origin
const DEEPSEEK_ORIGIN: &str = "https://chat.deepseek.com";
/// Minimum seconds between messages
const MIN_MESSAGE_INTERVAL_MS: u64 = 3000;
/// Max retries on transient errors
const MAX_RETRIES: usize = 3;

/// Serializable session state for persistence
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SessionState {
    pub session_token: String,
    pub conversation_id: String,
    pub last_message_ts: u64,
}

/// DeepSeek Web Session — manages browser-like communication
pub struct DeepSeekSession {
    #[cfg(feature = "telepathy")]
    client: reqwest::Client,
    /// Auth token (Bearer)
    session_token: String,
    /// Current conversation ID
    conversation_id: String,
    /// Timestamp of last sent message (ms)
    last_message_ts: u64,
    /// Rate limit cooldown (ms)
    rate_limit_cooldown: u64,
    /// Total messages sent in this session
    pub messages_sent: usize,
    /// Total errors encountered
    pub errors: usize,
}

#[cfg(feature = "telepathy")]
impl DeepSeekSession {
    /// Create a new session with a pre-existing auth token.
    /// The token can be obtained from browser DevTools → Application → Cookies.
    pub fn new(session_token: &str) -> Self {
        let client = reqwest::Client::builder()
            .cookie_store(true)
            .timeout(std::time::Duration::from_secs(60))
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
            .build()
            .expect("Failed to create HTTP client");

        Self {
            client,
            session_token: session_token.to_string(),
            conversation_id: String::new(),
            last_message_ts: 0,
            rate_limit_cooldown: MIN_MESSAGE_INTERVAL_MS,
            messages_sent: 0,
            errors: 0,
        }
    }

    /// Initialize session: verify token, create new conversation
    pub async fn initialize(&mut self) -> Result<(), WebBridgeError> {
        eprintln!("[WEB_BRIDGE] Initializing DeepSeek V4 session...");

        // Verify token by fetching user info
        let resp = self
            .client
            .get(format!("{}/chat/user_info", DEEPSEEK_API_BASE))
            .header("Authorization", format!("Bearer {}", self.session_token))
            .header("Origin", DEEPSEEK_ORIGIN)
            .send()
            .await
            .map_err(|e| WebBridgeError::HttpError(e.to_string()))?;

        if resp.status() == 401 || resp.status() == 403 {
            return Err(WebBridgeError::SessionExpired);
        }

        if !resp.status().is_success() {
            return Err(WebBridgeError::HttpError(format!(
                "Status {}",
                resp.status()
            )));
        }

        eprintln!("[WEB_BRIDGE] ✓ Token valid. Creating new conversation...");

        // Create a new conversation
        let create_resp = self
            .client
            .post(format!("{}/chat/create_session", DEEPSEEK_API_BASE))
            .header("Authorization", format!("Bearer {}", self.session_token))
            .header("Origin", DEEPSEEK_ORIGIN)
            .header("Content-Type", "application/json")
            .body("{\"agent\":\"chat\"}")
            .send()
            .await
            .map_err(|e| WebBridgeError::HttpError(e.to_string()))?;

        let body = create_resp
            .text()
            .await
            .map_err(|e| WebBridgeError::HttpError(e.to_string()))?;

        // Extract conversation_id from response
        let parsed: serde_json::Value =
            serde_json::from_str(&body).map_err(|e| WebBridgeError::ParseError(e.to_string()))?;

        self.conversation_id = parsed["data"]["biz_data"]["chat_session_id"]
            .as_str()
            .or_else(|| parsed["data"]["id"].as_str())
            .unwrap_or("")
            .to_string();

        if self.conversation_id.is_empty() {
            // Try alternative path
            self.conversation_id = format!("polaris_{}", now_ms());
            eprintln!(
                "[WEB_BRIDGE] Using generated conversation ID: {}",
                self.conversation_id
            );
        } else {
            eprintln!("[WEB_BRIDGE] ✓ Conversation ID: {}", self.conversation_id);
        }

        eprintln!("[WEB_BRIDGE] ✓ Connected to DeepSeek V4");
        Ok(())
    }

    /// Send a message and receive the response.
    /// Respects rate limiting and handles errors gracefully.
    pub async fn send_message(&mut self, prompt: &str) -> Result<String, WebBridgeError> {
        // Rate limiting
        let now = now_ms();
        let elapsed = now.saturating_sub(self.last_message_ts);
        if elapsed < self.rate_limit_cooldown {
            let wait = self.rate_limit_cooldown - elapsed;
            eprintln!("[WEB_BRIDGE] Rate limit: waiting {}ms", wait);
            tokio::time::sleep(std::time::Duration::from_millis(wait)).await;
        }

        // Create conversation if needed
        if self.conversation_id.is_empty() {
            self.initialize().await?;
        }

        // Build request
        let request_body = serde_json::json!({
            "chat_session_id": self.conversation_id,
            "parent_message_id": null,
            "prompt": prompt,
            "ref_file_ids": [],
            "thinking_enabled": false,
            "search_enabled": false,
        });

        let mut last_error = WebBridgeError::EmptyResponse;

        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                eprintln!("[WEB_BRIDGE] Retry {}/{}...", attempt + 1, MAX_RETRIES);
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            }

            let resp = self
                .client
                .post(format!("{}/chat/completion", DEEPSEEK_API_BASE))
                .header("Authorization", format!("Bearer {}", self.session_token))
                .header("Origin", DEEPSEEK_ORIGIN)
                .header("Content-Type", "application/json")
                .header("Accept", "text/event-stream")
                .json(&request_body)
                .send()
                .await;

            let resp = match resp {
                Ok(r) => r,
                Err(e) => {
                    last_error = WebBridgeError::HttpError(e.to_string());
                    self.errors += 1;
                    continue;
                }
            };

            let status = resp.status();

            // Handle specific status codes
            if status == 401 || status == 403 {
                eprintln!("[WEB_BRIDGE] ✗ Session expired ({})", status);
                return Err(WebBridgeError::SessionExpired);
            }

            if status == 429 {
                let wait = 60u64;
                eprintln!("[WEB_BRIDGE] ✗ Rate limited. Waiting {}s...", wait);
                self.rate_limit_cooldown = (self.rate_limit_cooldown * 2).min(30_000);
                return Err(WebBridgeError::RateLimited(wait));
            }

            if status == 503 || status == 502 {
                last_error = WebBridgeError::HttpError(format!("Server error {}", status));
                self.errors += 1;
                continue;
            }

            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                if body.contains("captcha") || body.contains("challenge") {
                    eprintln!("[WEB_BRIDGE] ⚠ CAPTCHA detected! Pausing 5 minutes.");
                    return Err(WebBridgeError::CaptchaRequired);
                }
                last_error = WebBridgeError::HttpError(format!(
                    "{}: {}",
                    status,
                    &body[..body.len().min(200)]
                ));
                self.errors += 1;
                continue;
            }

            // Parse SSE response
            let body = resp
                .text()
                .await
                .map_err(|e| WebBridgeError::HttpError(e.to_string()))?;

            let response_text = parse_sse_response(&body);

            if response_text.is_empty() {
                last_error = WebBridgeError::EmptyResponse;
                self.errors += 1;
                continue;
            }

            // Success
            self.last_message_ts = now_ms();
            self.messages_sent += 1;
            self.rate_limit_cooldown = MIN_MESSAGE_INTERVAL_MS; // Reset cooldown on success

            eprintln!(
                "[WEB_BRIDGE] ✓ Response received ({} chars, msg #{})",
                response_text.len(),
                self.messages_sent
            );

            return Ok(response_text);
        }

        Err(last_error)
    }

    /// Close the session gracefully
    pub async fn close(&mut self) -> Result<(), WebBridgeError> {
        eprintln!(
            "[WEB_BRIDGE] Closing session. Sent {} messages, {} errors.",
            self.messages_sent, self.errors
        );
        self.conversation_id.clear();
        self.session_token.clear();
        Ok(())
    }

    /// Save session state to encrypted bytes
    pub fn save_to_encrypted(&self, key: &[u8]) -> Vec<u8> {
        let state = SessionState {
            session_token: self.session_token.clone(),
            conversation_id: self.conversation_id.clone(),
            last_message_ts: self.last_message_ts,
        };
        let json = serde_json::to_vec(&state).unwrap_or_default();
        xor_encrypt(&json, key)
    }

    /// Load session from encrypted bytes
    pub fn load_from_encrypted(data: &[u8], key: &[u8]) -> Result<Self, WebBridgeError> {
        let decrypted = xor_encrypt(data, key);
        let state: SessionState = serde_json::from_slice(&decrypted)
            .map_err(|e| WebBridgeError::CryptoError(format!("Decrypt failed: {}", e)))?;

        let mut session = Self::new(&state.session_token);
        session.conversation_id = state.conversation_id;
        session.last_message_ts = state.last_message_ts;

        eprintln!("[WEB_BRIDGE] ✓ Session restored from encrypted state");
        Ok(session)
    }

    /// Get summary string for telemetry
    pub fn summary(&self) -> String {
        format!(
            "msgs={}, errs={}, conv={}",
            self.messages_sent,
            self.errors,
            if self.conversation_id.is_empty() {
                "none"
            } else {
                &self.conversation_id[..8.min(self.conversation_id.len())]
            }
        )
    }
}

/// Parse Server-Sent Events (SSE) response from DeepSeek.
/// Concatenates all content deltas from `data:` lines.
fn parse_sse_response(raw: &str) -> String {
    let mut full_text = String::new();

    for line in raw.lines() {
        let line = line.trim();
        if !line.starts_with("data:") {
            continue;
        }
        let data = line.trim_start_matches("data:").trim();
        if data == "[DONE]" {
            break;
        }

        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) {
            // DeepSeek SSE format: {"choices":[{"delta":{"content":"..."}}]}
            if let Some(content) = parsed["choices"][0]["delta"]["content"].as_str() {
                full_text.push_str(content);
            }
            // Alternative format
            if let Some(content) = parsed["content"].as_str() {
                full_text.push_str(content);
            }
        }
    }

    // If no SSE, try parsing entire body as JSON
    if full_text.is_empty() {
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw) {
            if let Some(content) = parsed["choices"][0]["message"]["content"].as_str() {
                full_text = content.to_string();
            }
            if let Some(content) = parsed["data"]["content"].as_str() {
                full_text = content.to_string();
            }
        }
    }

    full_text.trim().to_string()
}

/// Simple XOR encryption (symmetric). For production use AES-GCM.
fn xor_encrypt(data: &[u8], key: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }
    data.iter()
        .enumerate()
        .map(|(i, b)| b ^ key[i % key.len()])
        .collect()
}

/// Current time in milliseconds
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xor_encrypt_decrypt() {
        let data = b"Hello, DeepSeek!";
        let key = b"polaris_soul_key";
        let encrypted = xor_encrypt(data, key);
        assert_ne!(&encrypted, data);
        let decrypted = xor_encrypt(&encrypted, key);
        assert_eq!(&decrypted, data);
    }

    #[test]
    fn test_parse_sse_simple() {
        let raw = r#"data: {"choices":[{"delta":{"content":"Hello"}}]}
data: {"choices":[{"delta":{"content":" world"}}]}
data: [DONE]"#;
        assert_eq!(parse_sse_response(raw), "Hello world");
    }

    #[test]
    fn test_parse_sse_full_json() {
        let raw = r#"{"choices":[{"message":{"content":"Direct response"}}]}"#;
        assert_eq!(parse_sse_response(raw), "Direct response");
    }

    #[test]
    fn test_parse_sse_empty() {
        assert_eq!(parse_sse_response(""), "");
    }

    #[test]
    fn test_session_state_roundtrip() {
        let state = SessionState {
            session_token: "tok_abc123".to_string(),
            conversation_id: "conv_xyz".to_string(),
            last_message_ts: 1234567890,
        };
        let json = serde_json::to_vec(&state).unwrap();
        let key = b"test_key_12345";
        let encrypted = xor_encrypt(&json, key);
        let decrypted = xor_encrypt(&encrypted, key);
        let restored: SessionState = serde_json::from_slice(&decrypted).unwrap();
        assert_eq!(restored.session_token, "tok_abc123");
        assert_eq!(restored.conversation_id, "conv_xyz");
    }
}
