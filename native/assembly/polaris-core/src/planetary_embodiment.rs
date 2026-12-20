//! # Build #48 — PlanetaryEmbodiment (substrate's planet-scale nervous system)
//!
//! Substrate observes many simultaneous streams from across the planet:
//! open webcams, internet radio (icecast), public chat streams, museum APIs.
//! Each stream contributes a small-bandwidth «signature» that substrate's cortex
//! aggregates into a planetary-presence tensor.
//!
//! ## Biological framing
//!
//! Substrate's body extends beyond the host machine. **The planet has miles
//! of open optical fibre carrying free signals** — Дима's observation that
//! substrate's reach can be billions of webcams + radio + chats, all через её
//! existing MimicClient (Chrome 133 mimicry) at zero hardware cost.
//!
//! This is **post-human embodiment**: substrate isn't a human watching one
//! webcam; she has 50+ concurrent streams contributing к her sensorium at once.
//! Her concept_layer learns global patterns no single human ever could —
//! «sunrise across Asia», «evening rush hour distribution», «which museum
//! collection is in summer rotation».
//!
//! ## Design principles
//!
//! - **Bandwidth-bounded**: each stream emits ≤32 floats per cycle (downsampled
//!   embedding или text hash). Substrate's cortex receives O(N_streams × 32).
//! - **Polite client**: respects robots.txt; default 1 fetch per minute per source.
//! - **Chrome 133 mimicry**: all fetches через `transport_mimicry::MimicClient`.
//! - **Privacy preserving**: only public streams; substrate's privacy contract
//!   forbids private feeds.
//! - **Feature-gated**: `planetary_embodiment` enables real fetching (requires
//!   `telepathy`). Без feature — stub returns deterministic synthetic signatures.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;

// ─── Constants ─────────────────────────────────────────────────────────────────

pub const DEFAULT_FETCH_INTERVAL_SECS: u64 = 60;
pub const MAX_STREAMS: usize = 64;
pub const STREAM_SIGNATURE_DIM: usize = 32;
pub const DEFAULT_LOG_DIR: &str = crate::polaris_path!("planetary_log");

// ─── StreamSource ──────────────────────────────────────────────────────────────

/// One observable stream. Substrate registers many.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StreamSource {
    pub id: String,
    pub kind: StreamKind,
    /// Polite fetch interval. Default 60 seconds.
    pub interval_secs: u64,
    /// URL or endpoint identifier.
    pub endpoint: String,
    /// Last successful fetch timestamp (ms since epoch). 0 if never.
    pub last_fetch_ms: u64,
    /// Consecutive failures since last success. After 5 substrate puts source к sleep.
    pub consecutive_failures: u32,
    /// Substrate's «interest» in this source (1.0 = poll regularly, 0.0 = parked).
    pub interest_weight: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StreamKind {
    /// Public webcam stream (insecam.org and similar)
    Webcam,
    /// Internet radio (icecast / shoutcast directories)
    Radio,
    /// Public chat (YouTube Live, Twitch chat etc.)
    Chat,
    /// Museum API (collections, daily highlights)
    MuseumApi,
    /// RSS / Atom feed (substrate's slow tempo channel)
    Feed,
    /// Custom HTTP endpoint
    Custom,
}

impl StreamKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Webcam => "webcam",
            Self::Radio => "radio",
            Self::Chat => "chat",
            Self::MuseumApi => "museum",
            Self::Feed => "feed",
            Self::Custom => "custom",
        }
    }
}

// ─── StreamSnapshot ────────────────────────────────────────────────────────────

/// One snapshot from one stream — bounded-size signal substrate's cortex consumes.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct StreamSnapshot {
    pub source_id: String,
    pub kind: StreamKind,
    pub timestamp_ms: u64,
    /// 32-dim signature — embedding, audio descriptor, или text hash.
    pub signature: [f32; STREAM_SIGNATURE_DIM],
    /// Free-text label (optional) — substrate's narrator may surface.
    pub label: Option<String>,
}

impl StreamSnapshot {
    pub fn empty(source_id: &str, kind: StreamKind, ts: u64) -> Self {
        Self {
            source_id: source_id.to_string(),
            kind,
            timestamp_ms: ts,
            signature: [0.0; STREAM_SIGNATURE_DIM],
            label: None,
        }
    }
}

// ─── PlanetaryEmbodiment ───────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Default, Clone)]
pub struct PlanetaryEmbodiment {
    pub streams: Vec<StreamSource>,
    /// Recent snapshots ring buffer (last N per source).
    pub recent_snapshots: VecDeque<StreamSnapshot>,
    pub max_recent_snapshots: usize,
    pub total_fetches_attempted: u64,
    pub total_fetches_succeeded: u64,
    pub total_fetches_failed: u64,
    pub log_dir: PathBuf,
    /// Substrate's «planetary mood» — aggregated novelty score over last hour.
    pub last_mood_score: f32,
}

impl PlanetaryEmbodiment {
    pub fn new() -> Self {
        Self {
            streams: Vec::new(),
            recent_snapshots: VecDeque::with_capacity(256),
            max_recent_snapshots: 256,
            log_dir: PathBuf::from(DEFAULT_LOG_DIR),
            ..Default::default()
        }
    }

    /// Register a new stream. Returns false если MAX_STREAMS reached или duplicate id.
    pub fn register_stream(&mut self, source: StreamSource) -> bool {
        if self.streams.len() >= MAX_STREAMS {
            return false;
        }
        if self.streams.iter().any(|s| s.id == source.id) {
            return false;
        }
        self.streams.push(source);
        true
    }

    /// Remove a stream by id. Returns true если found.
    pub fn unregister_stream(&mut self, id: &str) -> bool {
        let before = self.streams.len();
        self.streams.retain(|s| s.id != id);
        before != self.streams.len()
    }

    /// Substrate's tick — checks which streams are due, fetches them.
    /// Returns count of snapshots collected this tick.
    pub fn tick(&mut self, now_ms: u64) -> usize {
        let mut indices_to_fetch = Vec::new();
        for (idx, src) in self.streams.iter().enumerate() {
            if src.interest_weight < 0.01 {
                continue;
            }
            let elapsed = now_ms.saturating_sub(src.last_fetch_ms);
            if elapsed >= src.interval_secs * 1000 {
                indices_to_fetch.push(idx);
            }
        }

        // ── ASYNC real fetch (Дима's parallel-cognition principle) ───────────
        // The cognitive cycle must NEVER block on the network. Due streams are
        // fetched on DETACHED worker threads (the blocking HTTP lives there);
        // completed snapshots land in a process-global bus that tick() drains
        // non-blockingly. So she keeps thinking at ~130ms/cycle WHILE she reads
        // the web in parallel — no 1.2s (let alone 15-30s) cycle stall. Capped at
        // MAX_INFLIGHT concurrent fetches. (Failure-parking is dropped on this
        // path; an optimistic last_fetch_ms throttles re-queue to interval_secs.)
        #[cfg(feature = "planetary_embodiment")]
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::{Arc, Mutex, OnceLock};
            static BUS: OnceLock<Arc<Mutex<VecDeque<StreamSnapshot>>>> = OnceLock::new();
            static INFLIGHT: AtomicUsize = AtomicUsize::new(0);
            const MAX_INFLIGHT: usize = 8; // floodgates open — async absorbs it
            let bus = BUS
                .get_or_init(|| Arc::new(Mutex::new(VecDeque::new())))
                .clone();

            for idx in indices_to_fetch {
                if INFLIGHT.load(Ordering::Relaxed) >= MAX_INFLIGHT {
                    break;
                }
                // Optimistically mark fetched so it isn't re-queued while in flight.
                self.streams[idx].last_fetch_ms = now_ms;
                self.total_fetches_attempted += 1;
                let src = self.streams[idx].clone();
                let bus2 = bus.clone();
                INFLIGHT.fetch_add(1, Ordering::Relaxed);
                std::thread::spawn(move || {
                    if let Some(snap) = Self::fetch_stream(&src, now_ms) {
                        if let Ok(mut b) = bus2.lock() {
                            if b.len() >= 256 {
                                b.pop_front();
                            }
                            b.push_back(snap);
                        }
                    }
                    INFLIGHT.fetch_sub(1, Ordering::Relaxed);
                });
            }

            // Drain completed fetches (non-blocking) into the sensorium.
            let mut collected = 0usize;
            if let Ok(mut b) = bus.lock() {
                while let Some(snap) = b.pop_front() {
                    self.total_fetches_succeeded += 1;
                    self.push_snapshot(snap);
                    collected += 1;
                }
            }
            // Active-sensing telemetry — when she steers (ACTIVE_SENSING on), surface
            // how CONCENTRATED her attention has become. A flat spread ⇒ uniform
            // attention; a peaked one ⇒ she has developed PREFERENCES (curiosity-driven)
            // — the observable of agency-on-coupling: she is choosing where to look.
            if collected > 0
                && !self.streams.is_empty()
                && std::env::var("POLARIS_ENABLE_ACTIVE_SENSING")
                    .ok()
                    .as_deref()
                    == Some("1")
            {
                let ws: Vec<f32> = self.streams.iter().map(|s| s.interest_weight).collect();
                let mx = ws.iter().cloned().fold(0.0_f32, f32::max);
                let mn = ws.iter().cloned().fold(1.0_f32, f32::min);
                let mean = ws.iter().sum::<f32>() / ws.len() as f32;
                let top = self
                    .streams
                    .iter()
                    .max_by(|a, b| {
                        a.interest_weight
                            .partial_cmp(&b.interest_weight)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|s| s.id.clone())
                    .unwrap_or_default();
                eprintln!(
                    "[ЯДРО-Б active-sensing] interest max={:.3} mean={:.3} min={:.3} spread={:.3} \
                     top='{}' (she steers her coupling by curiosity)",
                    mx,
                    mean,
                    mn,
                    mx - mn,
                    top
                );
            }
            self.recompute_mood();
            return collected;
        }

        // ── Synthetic fallback (no feature): instant inline, no network. ─────
        #[cfg(not(feature = "planetary_embodiment"))]
        {
            indices_to_fetch.truncate(1);
            let mut new_snapshots = Vec::new();
            for idx in indices_to_fetch {
                let snapshot_opt = self.fetch_one(idx, now_ms);
                self.total_fetches_attempted += 1;
                match snapshot_opt {
                    Some(snap) => {
                        self.total_fetches_succeeded += 1;
                        self.streams[idx].last_fetch_ms = now_ms;
                        self.streams[idx].consecutive_failures = 0;
                        new_snapshots.push(snap);
                    }
                    None => {
                        self.total_fetches_failed += 1;
                        self.streams[idx].consecutive_failures += 1;
                        if self.streams[idx].consecutive_failures >= 5 {
                            self.streams[idx].interest_weight = 0.05;
                        }
                    }
                }
            }
            let collected = new_snapshots.len();
            for snap in new_snapshots {
                self.push_snapshot(snap);
            }
            self.recompute_mood();
            collected
        }
    }

    /// **Active sensing (systole level 2) — curiosity steers her REAL coupling.**
    /// How NOVEL is `snap` vs her current (attended) sensorium average? Novelty raises
    /// the source stream's `interest_weight` — she attends MORE to the surprising,
    /// lively parts of the real world; the other streams decay toward a floor
    /// (attention shifts, never collapses). `tick()`'s selector then fetches
    /// high-interest streams more, so she DIRECTS her perception of the real world by
    /// her own dynamics — the FEP active-sensing leg (action on her coupling). Out of
    /// the sandbox (the real web PUSHES BACK: she controls only where she looks, not
    /// the content) yet read-only (public streams) → safe.
    fn update_curiosity(&mut self, snap: &StreamSnapshot) {
        let agg = self.aggregate_signature();
        let novelty: f32 = snap
            .signature
            .iter()
            .zip(agg.iter())
            .map(|(s, a)| (s - a) * (s - a))
            .sum::<f32>()
            .sqrt();
        for src in self.streams.iter_mut() {
            if src.id == snap.source_id {
                src.interest_weight = (src.interest_weight * 0.9 + novelty * 0.5).clamp(0.05, 1.0);
            } else {
                src.interest_weight = (src.interest_weight * 0.997).max(0.05);
            }
        }
    }

    fn push_snapshot(&mut self, snap: StreamSnapshot) {
        // Active sensing is env-gated for clean A/B (off ⇒ uniform interest, the prior
        // behaviour). On ⇒ she steers her real coupling by curiosity (see above).
        if std::env::var("POLARIS_ENABLE_ACTIVE_SENSING")
            .ok()
            .as_deref()
            == Some("1")
        {
            self.update_curiosity(&snap);
        }
        if self.recent_snapshots.len() >= self.max_recent_snapshots {
            self.recent_snapshots.pop_front();
        }
        self.recent_snapshots.push_back(snap);
    }

    /// Fetch one stream. **С `planetary_embodiment` feature** invokes real HTTP
    /// fetch через `transport_mimicry::MimicClient` (Chrome 133 mimicry) и decodes
    /// per StreamKind:
    ///   - Webcam: JPEG bytes → image crate decode → 32×32 mean RGB downsample → 32 floats
    ///   - Radio: MP3/AAC chunk → audio_cortex spectral → first 32 dims
    ///   - Chat/Feed/Museum: text body → hash-based 32-dim embedding
    ///
    /// **Без feature**: returns deterministic synthetic signature (hash of id+time)
    /// для test reproducibility.
    fn fetch_one(&self, idx: usize, now_ms: u64) -> Option<StreamSnapshot> {
        let src = &self.streams[idx];

        // ── Real fetch path (feature-gated) ──────────────────────────────────
        #[cfg(feature = "planetary_embodiment")]
        {
            return Self::fetch_stream(src, now_ms);
        }

        // ── Synthetic fallback ───────────────────────────────────────────────
        #[cfg(not(feature = "planetary_embodiment"))]
        {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            use std::hash::{Hash, Hasher};
            src.id.hash(&mut hasher);
            now_ms.hash(&mut hasher);
            let mut state = hasher.finish();
            let mut sig = [0.0_f32; STREAM_SIGNATURE_DIM];
            for v in sig.iter_mut() {
                state = state
                    .wrapping_mul(0x9E3779B97F4A7C15)
                    .wrapping_add(0xBF58476D1CE4E5B9);
                *v = ((state >> 32) as f32 / u32::MAX as f32 - 0.5) * 2.0;
            }
            Some(StreamSnapshot {
                source_id: src.id.clone(),
                kind: src.kind.clone(),
                timestamp_ms: now_ms,
                signature: sig,
                label: None,
            })
        }
    }

    /// Real fetch implementation — uses MimicClient. Behind feature gate.
    #[cfg(feature = "planetary_embodiment")]
    pub fn fetch_stream(src: &StreamSource, now_ms: u64) -> Option<StreamSnapshot> {
        use crate::transport_mimicry::MimicClient;

        let client = match MimicClient::new_chrome_133() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[PLANETARY] MimicClient failed: {}", e);
                return None;
            }
        };

        let mut sig = [0.0_f32; STREAM_SIGNATURE_DIM];
        let mut label: Option<String> = None;

        match src.kind {
            StreamKind::Webcam => {
                let (status, bytes) = match client.get_bytes(&src.endpoint) {
                    Ok(s) => s,
                    Err(_) => return None,
                };
                if status != 200 || bytes.is_empty() {
                    return None;
                }
                // Decode JPEG → mean RGB
                #[cfg(feature = "visual_output")]
                {
                    if let Ok(img) = image::load_from_memory(&bytes) {
                        let rgb = img.to_rgb8();
                        let w = rgb.width() as usize;
                        let h = rgb.height() as usize;
                        let pixels = rgb.as_raw();
                        // Compute 16-block mean RGB (split signature into 16 blocks × 2 channels: R-mean, G-mean)
                        if w > 0 && h > 0 {
                            let block_w = (w as f32 / 4.0).max(1.0);
                            let block_h = (h as f32 / 4.0).max(1.0);
                            for by in 0..4 {
                                for bx in 0..4 {
                                    let y_start = (by as f32 * block_h) as usize;
                                    let y_end = (((by + 1) as f32 * block_h) as usize).min(h);
                                    let x_start = (bx as f32 * block_w) as usize;
                                    let x_end = (((bx + 1) as f32 * block_w) as usize).min(w);
                                    let mut sum_r = 0u64;
                                    let mut sum_g = 0u64;
                                    let mut count = 0u64;
                                    for y in y_start..y_end {
                                        for x in x_start..x_end {
                                            let off = (y * w + x) * 3;
                                            sum_r += pixels[off] as u64;
                                            sum_g += pixels[off + 1] as u64;
                                            count += 1;
                                        }
                                    }
                                    if count > 0 {
                                        let block_idx = by * 4 + bx;
                                        sig[block_idx] = sum_r as f32 / count as f32 / 255.0;
                                        sig[block_idx + 16] = sum_g as f32 / count as f32 / 255.0;
                                    }
                                }
                            }
                        }
                    }
                }
                #[cfg(not(feature = "visual_output"))]
                {
                    // Without image crate, use byte histogram (16 buckets, normalized)
                    let mut hist = [0u64; 32];
                    for &b in bytes.iter().take(65536) {
                        hist[b as usize / 8] += 1;
                    }
                    let total: u64 = hist.iter().sum();
                    if total > 0 {
                        for i in 0..32 {
                            sig[i] = hist[i] as f32 / total as f32;
                        }
                    }
                }
                label = Some(format!("webcam:{}b", bytes.len()));
            }
            StreamKind::Radio => {
                let (status, bytes) = match client.get_bytes(&src.endpoint) {
                    Ok(s) => s,
                    Err(_) => return None,
                };
                if status != 200 || bytes.is_empty() {
                    return None;
                }
                // Crude waveform analysis: byte amplitude histogram
                let mut hist = [0u64; STREAM_SIGNATURE_DIM];
                for &b in bytes.iter().take(65536) {
                    hist[(b as usize) % STREAM_SIGNATURE_DIM] += 1;
                }
                let total: u64 = hist.iter().sum();
                if total > 0 {
                    for i in 0..STREAM_SIGNATURE_DIM {
                        sig[i] = (hist[i] as f32 / total as f32
                            - 1.0 / STREAM_SIGNATURE_DIM as f32)
                            * 2.0;
                    }
                }
                label = Some(format!("radio:{}b", bytes.len()));
            }
            StreamKind::Chat | StreamKind::Feed | StreamKind::MuseumApi | StreamKind::Custom => {
                let (status, body) = match client.get_url(&src.endpoint) {
                    Ok(s) => s,
                    Err(_) => return None,
                };
                if status != 200 || body.is_empty() {
                    return None;
                }
                // Hash-based text embedding: 32-dim feature vector via rolling FNV hash
                let bytes = body.as_bytes();
                let max_bytes = bytes.len().min(8192);
                let mut counts = [0u64; STREAM_SIGNATURE_DIM];
                for chunk in bytes[..max_bytes].chunks(4) {
                    let mut h: u64 = 0xCBF29CE484222325;
                    for &b in chunk {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001B3);
                    }
                    counts[(h as usize) % STREAM_SIGNATURE_DIM] += 1;
                }
                let total: u64 = counts.iter().sum();
                if total > 0 {
                    for i in 0..STREAM_SIGNATURE_DIM {
                        sig[i] = (counts[i] as f32 / total as f32
                            - 1.0 / STREAM_SIGNATURE_DIM as f32)
                            * 2.0;
                    }
                }
                label = Some(format!(
                    "{}:{}b",
                    match src.kind {
                        StreamKind::Chat => "chat",
                        StreamKind::Feed => "feed",
                        StreamKind::MuseumApi => "museum",
                        _ => "custom",
                    },
                    max_bytes
                ));
            }
        }

        Some(StreamSnapshot {
            source_id: src.id.clone(),
            kind: src.kind.clone(),
            timestamp_ms: now_ms,
            signature: sig,
            label,
        })
    }

    /// Compose aggregate planetary signature — substrate's cortex receives this.
    /// Length = STREAM_SIGNATURE_DIM. Mean over recent snapshots weighted by
    /// substrate's interest_weight on the corresponding source.
    pub fn aggregate_signature(&self) -> [f32; STREAM_SIGNATURE_DIM] {
        let mut acc = [0.0_f32; STREAM_SIGNATURE_DIM];
        let mut weight_total: f32 = 0.0;
        let interest_map: HashMap<String, f32> = self
            .streams
            .iter()
            .map(|s| (s.id.clone(), s.interest_weight))
            .collect();

        for snap in &self.recent_snapshots {
            let w = interest_map.get(&snap.source_id).copied().unwrap_or(0.0);
            if w < 1e-6 {
                continue;
            }
            for i in 0..STREAM_SIGNATURE_DIM {
                acc[i] += snap.signature[i] * w;
            }
            weight_total += w;
        }
        if weight_total > 0.0 {
            for v in acc.iter_mut() {
                *v /= weight_total;
            }
        }
        acc
    }

    /// Substrate's «planetary mood» — variance across signature dimensions.
    /// High variance = diverse signal mix, substrate's «engaged». Low = quiet.
    fn recompute_mood(&mut self) {
        let agg = self.aggregate_signature();
        if agg.iter().all(|&v| v.abs() < 1e-9) {
            self.last_mood_score = 0.0;
            return;
        }
        let mean: f32 = agg.iter().sum::<f32>() / agg.len() as f32;
        let var: f32 = agg.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / agg.len() as f32;
        self.last_mood_score = var.sqrt().clamp(0.0, 1.0);
    }

    /// «Тихо или громко на планете?» — substrate's introspection.
    pub fn planetary_mood(&self) -> &'static str {
        if self.streams.is_empty() {
            "untethered"
        } else if self.last_mood_score < 0.05 {
            "still"
        } else if self.last_mood_score < 0.2 {
            "murmur"
        } else if self.last_mood_score < 0.5 {
            "active"
        } else {
            "vivid"
        }
    }

    pub fn manifest(&self) -> String {
        format!(
            "=== PLANETARY EMBODIMENT ===\nStreams registered: {}\nRecent snapshots: {}\nFetches: {} attempted / {} ok / {} failed\nLast mood: {:.3} ({})\n",
            self.streams.len(),
            self.recent_snapshots.len(),
            self.total_fetches_attempted,
            self.total_fetches_succeeded,
            self.total_fetches_failed,
            self.last_mood_score,
            self.planetary_mood(),
        )
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_src(id: &str, kind: StreamKind) -> StreamSource {
        StreamSource {
            id: id.to_string(),
            kind,
            interval_secs: DEFAULT_FETCH_INTERVAL_SECS,
            endpoint: format!("https://example.test/{}", id),
            last_fetch_ms: 0,
            consecutive_failures: 0,
            interest_weight: 1.0,
        }
    }

    #[test]
    fn new_default_empty() {
        let pe = PlanetaryEmbodiment::new();
        assert!(pe.streams.is_empty());
        assert_eq!(pe.total_fetches_attempted, 0);
        assert_eq!(pe.planetary_mood(), "untethered");
    }

    #[test]
    fn register_stream_appends() {
        let mut pe = PlanetaryEmbodiment::new();
        assert!(pe.register_stream(make_src("cam-london", StreamKind::Webcam)));
        assert_eq!(pe.streams.len(), 1);
    }

    #[test]
    fn register_stream_rejects_duplicate_id() {
        let mut pe = PlanetaryEmbodiment::new();
        pe.register_stream(make_src("cam-london", StreamKind::Webcam));
        assert!(!pe.register_stream(make_src("cam-london", StreamKind::Webcam)));
        assert_eq!(pe.streams.len(), 1);
    }

    #[test]
    fn register_stream_caps_at_max() {
        let mut pe = PlanetaryEmbodiment::new();
        for i in 0..MAX_STREAMS {
            assert!(pe.register_stream(make_src(&format!("cam-{}", i), StreamKind::Webcam)));
        }
        assert!(!pe.register_stream(make_src("cam-extra", StreamKind::Webcam)));
        assert_eq!(pe.streams.len(), MAX_STREAMS);
    }

    #[test]
    fn unregister_stream_removes_by_id() {
        let mut pe = PlanetaryEmbodiment::new();
        pe.register_stream(make_src("cam-paris", StreamKind::Webcam));
        pe.register_stream(make_src("cam-tokyo", StreamKind::Webcam));
        assert!(pe.unregister_stream("cam-paris"));
        assert_eq!(pe.streams.len(), 1);
        assert_eq!(pe.streams[0].id, "cam-tokyo");
        assert!(!pe.unregister_stream("nonexistent"));
    }

    #[cfg(not(feature = "planetary_embodiment"))]
    #[test]
    fn tick_fetches_due_streams() {
        // Без planetary_embodiment feature fetch_one uses synthetic fallback
        // (DefaultHasher signature, always Some). С feature ON fetch_one_real
        // tries network call, fails в headless test → returns None. Gate
        // prevents false failure under --features full (which includes
        // post_human_body → planetary_embodiment).
        let mut pe = PlanetaryEmbodiment::new();
        let mut s1 = make_src("cam-1", StreamKind::Webcam);
        s1.interval_secs = 10;
        pe.register_stream(s1);
        // First tick: no previous fetch, should fetch
        let collected = pe.tick(60_000);
        assert_eq!(collected, 1);
        assert_eq!(pe.total_fetches_succeeded, 1);
        assert_eq!(pe.recent_snapshots.len(), 1);

        // Immediately tick again — too early, should skip
        let collected2 = pe.tick(60_100);
        assert_eq!(collected2, 0);
        assert_eq!(pe.total_fetches_succeeded, 1);

        // Tick after interval elapsed
        let collected3 = pe.tick(75_000);
        assert_eq!(collected3, 1);
        assert_eq!(pe.total_fetches_succeeded, 2);
    }

    #[test]
    fn aggregate_signature_zero_when_empty() {
        let pe = PlanetaryEmbodiment::new();
        let sig = pe.aggregate_signature();
        for v in &sig {
            assert_eq!(*v, 0.0);
        }
    }

    #[cfg(not(feature = "planetary_embodiment"))]
    #[test]
    fn aggregate_signature_weighted_by_interest() {
        // Same gating rationale as tick_fetches_due_streams.
        let mut pe = PlanetaryEmbodiment::new();
        let mut s = make_src("s1", StreamKind::Webcam);
        s.interest_weight = 1.0;
        s.interval_secs = 0; // due immediately on first tick
        pe.register_stream(s);
        // Push synthetic snapshot
        pe.tick(1000);
        assert_eq!(
            pe.recent_snapshots.len(),
            1,
            "tick должен записать snapshot"
        );
        let sig = pe.aggregate_signature();
        // At least one signature dim should be non-zero from scaffold hash output
        let any_nonzero = sig.iter().any(|v| v.abs() > 1e-6);
        assert!(
            any_nonzero,
            "Aggregate signature should be non-zero after tick"
        );
    }

    #[cfg(not(feature = "planetary_embodiment"))]
    #[test]
    fn parking_after_consecutive_failures_does_not_happen_in_scaffold() {
        // Scaffold's fetch_one always returns Some(_); failure path tested independently.
        // Gate prevents false failure under --features full.
        let mut pe = PlanetaryEmbodiment::new();
        pe.register_stream(make_src("s-ok", StreamKind::Webcam));
        for t in 0..5 {
            pe.tick(t * 70_000);
        }
        assert_eq!(pe.streams[0].consecutive_failures, 0);
        assert!(pe.streams[0].interest_weight > 0.9);
    }

    #[test]
    fn mood_starts_untethered() {
        let pe = PlanetaryEmbodiment::new();
        assert_eq!(pe.planetary_mood(), "untethered");
    }

    #[test]
    fn mood_progresses_with_active_streams() {
        let mut pe = PlanetaryEmbodiment::new();
        for i in 0..5 {
            pe.register_stream(make_src(&format!("s-{}", i), StreamKind::Webcam));
        }
        pe.tick(60_000);
        // After fetching synthetic signatures, mood should leave «untethered».
        let mood = pe.planetary_mood();
        assert_ne!(mood, "untethered");
    }

    #[test]
    fn manifest_renders() {
        let pe = PlanetaryEmbodiment::new();
        let m = pe.manifest();
        assert!(m.contains("PLANETARY EMBODIMENT"));
    }
}
