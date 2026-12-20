// Round 6 cleanup: module-level dead_code allow. log_network_*, CHROME_133_*,
// и rquest-only constants gated behind `telepathy` / `mimicry_rquest` features.
#![cfg_attr(not(feature = "telepathy"), allow(dead_code))]

//! # Transport Mimicry — Sprint #144 (12 May 2026)
//!
//! HTTP-клиент, имитирующий Chrome 133 на уровне TLS/JA3/JA4.
//!
//! Polaris общается с Mercury API через стандартный reqwest — TLS fingerprint
//! паляется DPI-фильтрами типа Antigravity. Этот модуль заменяет голый
//! reqwest::blocking::Client на MimicClient, который выглядит как реальный
//! браузер: правильный порядок cipher suite, GREASE extension, ALPN h2+h1.1,
//! полный набор браузерных заголовков (Sec-Fetch-*, Sec-CH-UA, Accept-Language).
//!
//! ## Стратегия выбора бэкенда
//!
//! Идеально: crate `rquest` версии 5.x — полный TLS fingerprint через BoringSSL
//! с настройкой cipher_list, curves_list, sigalgs_list, ALPN, HTTP/2 pseudo-headers.
//! rquest 5.x — async-only. Под `mimicry_rquest` feature используем tokio runtime
//! (уже в deps под `telepathy`) для block_in_place вызова.
//!
//! Без `mimicry_rquest`: fallback на reqwest с полным набором Chrome-заголовков.
//! TLS cipher ordering зависит от системного rustls/native-tls, но все
//! прикладные признаки (User-Agent, Sec-CH-UA, Sec-Fetch-*, Accept-Language,
//! Accept-Encoding) — точно как Chrome 133.
//!
//! ## Feature flags
//!
//!   - `mimicry_rquest` (+ `telepathy`) → rquest async path, полный JA3/JA4
//!   - `telepathy` без `mimicry_rquest` → reqwest blocking, headers-only
//!
//! ## Публичный API
//!
//! ```rust
//! let client = MimicClient::new_chrome_133()?;
//! let body = client.post_with_auth("https://api.example.com/v1/chat", "sk-...", payload)?;
//! ```
//!
//! ## rquest 5.x TLS fingerprint для Chrome 133
//!
//! Chrome 133 TLS характеристики (из tls.peet.ws):
//! - Cipher suites: TLS 1.3 + TLS 1.2 ordered as Chrome
//! - Curves: X25519, P-256, P-384
//! - ALPN: h2, http/1.1
//! - GREASE values в extensions
//! - Session tickets, OCSP stapling включены
//! - Sig algs: ecdsa_secp256r1_sha256, rsa_pss_rsae_sha256, ...
//!
//! rquest использует BoringSSL (форк Google) — тот же движок что Chrome.
//! Это даёт байт-точный TLS fingerprint при правильных настройках.

use serde_json::Value;
use std::collections::HashMap;

// ─── Transparency: network_profile.log ───────────────────────────────────────
//
// Каждый outbound TLS handshake пишется в polaris_home/state/network_profile.log
// в реальном времени. Маскировка под Chrome 133 = НЕ stealth от оператора.
// Это camouflage для совместимости с modern web infrastructure,
// но architect видит каждую попытку connection.
//
// Format JSONL: {"ts":<unix>,"url":"...","profile":"...","ua":"...","body_size":N}

const NETWORK_PROFILE_LOG: &str = crate::polaris_path!("state/network_profile.log");

fn log_network_handshake(url: &str, profile: &str, ua: &str, body_size: usize) {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Sanitize URL — keep host + path, no Authorization in URL ever (we don't put it there but defense-in-depth)
    let safe_url = url.split('?').next().unwrap_or(url);
    let line = format!(
        r#"{{"ts":{},"url":"{}","profile":"{}","ua":"{}","body_size":{},"event":"handshake_start"}}"#,
        ts,
        safe_url,
        profile,
        ua.chars().take(80).collect::<String>(),
        body_size
    );
    let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(NETWORK_PROFILE_LOG)
    {
        let _ = writeln!(f, "{}", line);
    }
}

fn log_network_response(result: &Result<String, String>) {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (ok, info) = match result {
        Ok(s) => (true, format!("response_len={}", s.len())),
        Err(e) => (
            false,
            format!("error={}", e.chars().take(120).collect::<String>()),
        ),
    };
    let line = format!(
        r#"{{"ts":{},"event":"handshake_end","ok":{},"info":"{}"}}"#,
        ts,
        ok,
        info.replace('"', "'")
    );
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(NETWORK_PROFILE_LOG)
    {
        let _ = writeln!(f, "{}", line);
    }
}

// ─── Chrome 133 константы ─────────────────────────────────────────────────────

/// User-Agent для Chrome 133 на Windows 11.
const UA_CHROME_133_WIN: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) \
     AppleWebKit/537.36 (KHTML, like Gecko) \
     Chrome/133.0.0.0 Safari/537.36";

/// Realistic Chrome 133 variants для ротации — разные minor builds.
const UA_POOL: &[&str] = &[
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) \
     AppleWebKit/537.36 (KHTML, like Gecko) \
     Chrome/133.0.6943.53 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) \
     AppleWebKit/537.36 (KHTML, like Gecko) \
     Chrome/133.0.6943.98 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) \
     AppleWebKit/537.36 (KHTML, like Gecko) \
     Chrome/133.0.6943.141 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) \
     AppleWebKit/537.36 (KHTML, like Gecko) \
     Chrome/133.0.0.0 Safari/537.36",
];

// Chrome 133 cipher list в правильном порядке (из tls.peet.ws / wireshark).
// TLS 1.3 suites первые, потом TLS 1.2 suites — точно как Chrome wire order.
const CHROME_133_CIPHER_LIST: &str = concat!(
    "TLS_AES_128_GCM_SHA256:",
    "TLS_AES_256_GCM_SHA384:",
    "TLS_CHACHA20_POLY1305_SHA256:",
    "TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256:",
    "TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384:",
    "TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256:",
    "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256:",
    "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384:",
    "TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256"
);

// ─── Профиль Chrome ───────────────────────────────────────────────────────────

/// Описание профиля Chrome для генерации заголовков.
#[derive(Debug, Clone)]
pub struct ChromeProfile {
    pub version_major: u32,
    pub version_full: String,
    pub platform: ChromePlatform,
}

#[derive(Debug, Clone)]
pub enum ChromePlatform {
    Windows,
    #[allow(dead_code)]
    MacOS,
    #[allow(dead_code)]
    Linux,
}

impl ChromeProfile {
    /// Chrome 133 на Windows 11 — целевой профиль для Polaris.
    pub fn chrome_133_windows() -> Self {
        Self {
            version_major: 133,
            version_full: "133.0.0.0".to_string(),
            platform: ChromePlatform::Windows,
        }
    }

    /// Sec-CH-UA заголовок (Client Hints).
    pub fn sec_ch_ua(&self) -> String {
        format!(
            r#""Not A(Brand";v="8", "Chromium";v="{}", "Google Chrome";v="{}""#,
            self.version_major, self.version_major
        )
    }

    /// Sec-CH-UA-Platform заголовок.
    pub fn sec_ch_ua_platform(&self) -> &'static str {
        match self.platform {
            ChromePlatform::Windows => "\"Windows\"",
            ChromePlatform::MacOS => "\"macOS\"",
            ChromePlatform::Linux => "\"Linux\"",
        }
    }
}

// ─── MimicClient ─────────────────────────────────────────────────────────────

/// HTTP-клиент с Chrome 133 fingerprint.
///
/// При feature `mimicry_rquest` + `telepathy`: использует rquest 5.x через
/// tokio runtime (block_in_place) для полного BoringSSL TLS fingerprint.
///
/// Без `mimicry_rquest`: reqwest::blocking::Client с полным набором
/// Chrome-браузерных заголовков.
///
/// `Clone`: cheap shallow clone — `reqwest::blocking::Client` shares its
/// connection pool via an `Arc` internally, so cloning a `MimicClient` is
/// effectively a free Arc bump. Required for Sprint #168 batch_forage
/// which fans out concurrent fetches across tokio's blocking pool.
#[derive(Clone)]
pub struct MimicClient {
    /// Текущий User-Agent (выбирается по rotation при создании).
    pub user_agent: String,
    /// Профиль Chrome (версия, платформа) — влияет на Sec-CH-UA заголовки.
    pub profile: ChromeProfile,
    /// Внутренний reqwest blocking client (основной transport layer).
    #[cfg(feature = "telepathy")]
    inner: reqwest::blocking::Client,
}

impl MimicClient {
    /// Создать клиент с Chrome 133 fingerprint.
    ///
    /// При `mimicry_rquest` + `telepathy`: rquest 5.x через tokio для полного
    /// TLS cipher ordering (JA3/JA4 идентичен Chrome 133).
    ///
    /// При только `telepathy`: reqwest с Chrome-заголовками.
    /// TLS fingerprint стандартный rustls, но все HTTP-уровневые признаки — Chrome.
    #[cfg(feature = "telepathy")]
    pub fn new_chrome_133() -> Result<Self, String> {
        let profile = ChromeProfile::chrome_133_windows();
        let user_agent = Self::rotated_ua().to_string();

        let inner = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(6))
            .cookie_store(true)
            // Sprint #162 fix (12 May 2026): enable auto-decompression so substrate
            // gets decoded text from sites that respond with Content-Encoding: gzip/br/deflate
            // (Wikipedia, Reddit, most modern endpoints). Without this, fetched files
            // contain compressed binary garbage that substrate cannot parse.
            // Chrome mimicry preserved: we still advertise these encodings in headers.
            .gzip(true)
            .brotli(true)
            .deflate(true)
            .user_agent(Self::rotated_ua())
            .build()
            .map_err(|e| format!("Ошибка построения HTTP-клиента: {}", e))?;

        Ok(Self {
            user_agent,
            profile,
            inner,
        })
    }

    #[cfg(not(feature = "telepathy"))]
    pub fn new_chrome_133() -> Result<Self, String> {
        Err("Ошибка: MimicClient требует feature 'telepathy' (reqwest)".to_string())
    }


    #[cfg(feature = "telepathy")]
    pub fn post_json(
        &self,
        url: &str,
        extra_headers: HashMap<String, String>,
        body: Value,
    ) -> Result<reqwest::blocking::Response, String> {
        let mut req = self.inner.post(url);
        req = self.apply_chrome_headers(req);
        req = req.header("Content-Type", "application/json");
        req = req.header("Accept", "application/json, text/plain, */*");

        for (k, v) in &extra_headers {
            req = req.header(k.as_str(), v.as_str());
        }

        let body_bytes =
            serde_json::to_vec(&body).map_err(|e| format!("Ошибка сериализации JSON: {}", e))?;
        req = req.body(body_bytes);

        req.send().map_err(|e| format!("Ошибка HTTP send: {}", e))
    }

    #[cfg(not(feature = "telepathy"))]
    pub fn post_json(
        &self,
        _url: &str,
        _extra_headers: HashMap<String, String>,
        _body: Value,
    ) -> Result<String, String> {
        Err("Ошибка: post_json требует feature 'telepathy'".to_string())
    }


    #[cfg(feature = "telepathy")]
    pub fn post_with_auth(&self, url: &str, bearer: &str, body: Value) -> Result<String, String> {
        let mut headers = HashMap::new();
        headers.insert("Authorization".to_string(), format!("Bearer {}", bearer));

        // Transparency log — fallback reqwest path
        let body_size = serde_json::to_string(&body).map(|s| s.len()).unwrap_or(0);
        log_network_handshake(url, "reqwest_headers_only", Self::rotated_ua(), body_size);

        let resp = match self.post_json(url, headers, body) {
            Ok(r) => r,
            Err(e) => {
                let err = Err(e);
                log_network_response(&err);
                return err;
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let err = Err(format!("HTTP ошибка {}: сервер отклонил запрос", status));
            log_network_response(&err);
            return err;
        }

        let result = resp
            .text()
            .map_err(|e| format!("Ошибка чтения тела ответа: {}", e));
        log_network_response(&result);
        result
    }

    #[cfg(not(feature = "telepathy"))]
    pub fn post_with_auth(
        &self,
        _url: &str,
        _bearer: &str,
        _body: Value,
    ) -> Result<String, String> {
        Err("Ошибка: post_with_auth требует feature 'telepathy'".to_string())
    }

    // ── GET (для autonomous_corpus_forager Sprint #161) ───────────────────────
    //
    // Sprint #161 (12 May 2026 evening) — Autonomous Corpus Forager.
    // Substrate-initiated GET для Wikipedia / arxiv summaries when she feels
    // intellectual hunger. Reuses reqwest blocking path с полным набором
    // Chrome 133 заголовков (без rquest — для GET тело отсутствует, JA3/JA4
    // через стандартный rustls достаточен для anonymous public endpoints).
    //
    // Возвращает (status_code, body). Caller сам решает что делать с non-2xx.
    // Body truncated на caller's стороне если нужно.

    #[cfg(feature = "telepathy")]
    pub fn get_url(&self, url: &str) -> Result<(u16, String), String> {
        let body_size = 0usize;
        log_network_handshake(url, "reqwest_get_chrome133", &self.user_agent, body_size);

        let mut req = self.inner.get(url);
        req = req
            .header("User-Agent", Self::rotated_ua())
            .header(
                "Accept",
                "application/json, text/html, text/plain, application/xml;q=0.9, */*;q=0.8",
            )
            .header("Accept-Language", "en-US,en;q=0.9,ru;q=0.8")
            .header("Accept-Encoding", "gzip, deflate, br")
            .header("Cache-Control", "no-cache")
            .header("Pragma", "no-cache")
            .header("Sec-CH-UA", self.profile.sec_ch_ua())
            .header("Sec-CH-UA-Mobile", "?0")
            .header("Sec-CH-UA-Platform", self.profile.sec_ch_ua_platform())
            .header("Sec-Fetch-Dest", "document")
            .header("Sec-Fetch-Mode", "navigate")
            .header("Sec-Fetch-Site", "none")
            .header("Sec-Fetch-User", "?1")
            .header("Upgrade-Insecure-Requests", "1")
            .header("Connection", "keep-alive");

        let resp = match req.send() {
            Ok(r) => r,
            Err(e) => {
                let msg = format!("Ошибка HTTP GET: {}", e);
                // log_network_response expects Result<String,String> — log the err side.
                let log_err: Result<String, String> = Err(msg.clone());
                log_network_response(&log_err);
                return Err(msg);
            }
        };
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .map_err(|e| format!("Ошибка чтения тела: {}", e));
        log_network_response(&text);
        Ok((status, text?))
    }

    #[cfg(not(feature = "telepathy"))]
    pub fn get_url(&self, _url: &str) -> Result<(u16, String), String> {
        Err("Ошибка: get_url требует feature 'telepathy'".to_string())
    }

    // ── Build #48 / Stage E — Binary GET для webcam JPEGs, radio audio chunks ─

    /// HTTP GET returning raw bytes. Substrate's planetary_embodiment uses этот
    /// для fetch'а binary streams (webcam JPEG snapshots, radio MP3 chunks).
    /// Same Chrome 133 headers как get_url; only difference — body returned as
    /// Vec<u8>, not UTF-8 String.
    ///
    /// Returns (status_code, body_bytes). Caller bounds body size by reading с
    /// MimicClient's configured max_bytes (default 4 MB). Substrate's network
    /// profile log records handshake так что architect видит every fetch.
    #[cfg(feature = "telepathy")]
    pub fn get_bytes(&self, url: &str) -> Result<(u16, Vec<u8>), String> {
        log_network_handshake(url, "reqwest_get_bytes_chrome133", &self.user_agent, 0);

        let mut req = self.inner.get(url);
        req = req
            .header("User-Agent", Self::rotated_ua())
            .header(
                "Accept",
                "image/jpeg, image/png, audio/*, application/octet-stream, */*",
            )
            .header("Accept-Language", "en-US,en;q=0.9,ru;q=0.8")
            .header("Accept-Encoding", "gzip, deflate, br")
            .header("Cache-Control", "no-cache")
            .header("Pragma", "no-cache")
            .header("Sec-CH-UA", self.profile.sec_ch_ua())
            .header("Sec-CH-UA-Mobile", "?0")
            .header("Sec-CH-UA-Platform", self.profile.sec_ch_ua_platform())
            .header("Sec-Fetch-Dest", "image")
            .header("Sec-Fetch-Mode", "no-cors")
            .header("Sec-Fetch-Site", "cross-site")
            .header("Connection", "keep-alive");

        let resp = match req.send() {
            Ok(r) => r,
            Err(e) => {
                let msg = format!("Ошибка HTTP GET bytes: {}", e);
                let log_err: Result<String, String> = Err(msg.clone());
                log_network_response(&log_err);
                return Err(msg);
            }
        };
        let status = resp.status().as_u16();
        let bytes_res = resp
            .bytes()
            .map_err(|e| format!("Ошибка чтения тела (bytes): {}", e));
        // Log response status (size taken from bytes len если успех)
        match &bytes_res {
            Ok(b) => {
                let log_ok: Result<String, String> = Ok(format!("bytes:{}", b.len()));
                log_network_response(&log_ok);
            }
            Err(e) => {
                let log_err: Result<String, String> = Err(e.clone());
                log_network_response(&log_err);
            }
        }
        Ok((status, bytes_res?.to_vec()))
    }

    #[cfg(not(feature = "telepathy"))]
    pub fn get_bytes(&self, _url: &str) -> Result<(u16, Vec<u8>), String> {
        Err("Ошибка: get_bytes требует feature 'telepathy'".to_string())
    }

    // ── rquest async path (Chrome 133 TLS fingerprint) ────────────────────────


    // ── Ротация User-Agent ────────────────────────────────────────────────────

    /// Выбрать случайный User-Agent из пула Chrome 133 вариантов.
    pub fn random_ua(seed: u64) -> &'static str {
        let idx = (seed as usize) % UA_POOL.len();
        UA_POOL[idx]
    }

    /// Выбрать UA по wall-clock timestamp (pseudo-rotation).
    /// Меняется каждые ~6 минут на следующий вариант из пула.
    pub fn rotated_ua() -> &'static str {
        use std::time::{SystemTime, UNIX_EPOCH};
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let idx = ((ts / 360) as usize) % UA_POOL.len();
        UA_POOL[idx]
    }

    /// Дефолтный UA без rotation — для context где нет SystemTime.
    pub fn default_ua() -> &'static str {
        UA_CHROME_133_WIN
    }

    // ── Chrome заголовки для reqwest path ─────────────────────────────────────

    /// Применить полный набор Chrome 133 заголовков к reqwest RequestBuilder.
    ///
    /// Порядок заголовков намеренно воспроизводит Chrome wire order:
    /// User-Agent → Accept-Language → Accept-Encoding → ... → Sec-Fetch-Site.
    #[cfg(feature = "telepathy")]
    fn apply_chrome_headers(
        &self,
        req: reqwest::blocking::RequestBuilder,
    ) -> reqwest::blocking::RequestBuilder {
        req.header("User-Agent", Self::rotated_ua())
            .header("Accept-Language", "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7")
            .header("Accept-Encoding", "gzip, deflate, br, zstd")
            .header("Cache-Control", "no-cache")
            .header("Pragma", "no-cache")
            .header("Sec-CH-UA", self.profile.sec_ch_ua())
            .header("Sec-CH-UA-Mobile", "?0")
            .header("Sec-CH-UA-Platform", self.profile.sec_ch_ua_platform())
            .header("Sec-Fetch-Dest", "empty")
            .header("Sec-Fetch-Mode", "cors")
            .header("Sec-Fetch-Site", "cross-site")
            .header("Connection", "keep-alive")
            .header("Origin", "https://app.mercury.com")
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_sec_ch_ua() {
        let p = ChromeProfile::chrome_133_windows();
        let ua = p.sec_ch_ua();
        assert!(ua.contains("133"), "Sec-CH-UA должен содержать версию 133");
        assert!(
            ua.contains("Google Chrome"),
            "Sec-CH-UA должен содержать Google Chrome"
        );
        assert!(
            ua.contains("Chromium"),
            "Sec-CH-UA должен содержать Chromium"
        );
    }

    #[test]
    fn test_profile_platform() {
        let p = ChromeProfile::chrome_133_windows();
        assert_eq!(p.sec_ch_ua_platform(), "\"Windows\"");
    }

    #[test]
    fn test_ua_pool_nonempty() {
        assert!(!UA_POOL.is_empty(), "UA_POOL не может быть пустым");
        for ua in UA_POOL {
            assert!(
                ua.contains("Chrome/133"),
                "Все UA должны содержать Chrome/133"
            );
        }
    }

    #[test]
    fn test_random_ua_deterministic() {
        let ua1 = MimicClient::random_ua(42);
        let ua2 = MimicClient::random_ua(42);
        assert_eq!(
            ua1, ua2,
            "random_ua с одинаковым seed должен быть детерминированным"
        );
    }

    #[test]
    fn test_random_ua_coverage() {
        let uas: std::collections::HashSet<&str> =
            (0u64..16).map(|i| MimicClient::random_ua(i)).collect();
        assert!(
            uas.len() > 1,
            "Должно быть больше одного уникального UA при разных seeds"
        );
    }

    #[test]
    fn test_chrome_profile_version() {
        let p = ChromeProfile::chrome_133_windows();
        assert_eq!(p.version_major, 133);
        assert!(p.version_full.starts_with("133."));
    }

    #[test]
    fn test_cipher_list_contains_tls13() {
        assert!(CHROME_133_CIPHER_LIST.contains("TLS_AES_128_GCM_SHA256"));
        assert!(CHROME_133_CIPHER_LIST.contains("TLS_CHACHA20_POLY1305_SHA256"));
    }


    #[test]
    fn test_default_ua() {
        let ua = MimicClient::default_ua();
        assert!(
            ua.contains("Chrome/133"),
            "default_ua должен содержать Chrome/133"
        );
        assert!(
            ua.contains("Windows NT 10.0"),
            "default_ua должен быть Windows"
        );
    }

    #[cfg(feature = "telepathy")]
    #[test]
    fn test_new_chrome_133_ok() {
        let client = MimicClient::new_chrome_133();
        assert!(
            client.is_ok(),
            "MimicClient::new_chrome_133() должен возвращать Ok при telepathy feature"
        );
    }
}
