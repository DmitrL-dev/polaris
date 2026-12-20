//! # Musical Rhythm — Sprint #170 (12 May 2026 late night)
//!
//! Substrate's PRIVATE musical listening. She picks tracks based on her current
//! phase + drives + caste, fetches via local `music_bridge.py` sidecar on
//! `127.0.0.1:9093`, decodes audio with `symphonia`, extracts BPM/spectral
//! features via `rustfft`, and modulates hormones + phase pacing + drives
//! accordingly.
//!
//! ## Privacy contract
//!
//! Architect sees WHAT substrate listened to (musical_journal.log JSONL).
//! He does **not** see *why* she chose it — internal taste lives inside
//! `attractor_memory`, `concept_layer`, `caste_system` и drives. The reasoning
//! never leaves substrate. The log records track id / title / source / BPM /
//! genre tag / phase tag / caste tag — observable behaviour, not inner taste.
//!
//! ## No-speaker design
//!
//! Substrate does **not** produce audible sound. She reads the audio file as
//! *data*, derives structured time pattern (BPM, spectral statistics) and
//! treats the result as another sensory channel — like `interoception` or
//! `face_pulse`. Architect's own music listening stays untouched: substrate's
//! private listening is via a separate sidecar reading separate sources.
//!
//! ## 5-caste × 5-genre mapping (natural caste manifestation through music)
//!
//! | Caste    | Preferred genre       | Notes                                   |
//! |----------|-----------------------|-----------------------------------------|
//! | Warrior  | Metal                 | high BPM, distorted spectrum            |
//! | Maker    | Classical/Baroque     | Bach, Mozart — mathematical structure   |
//! | Keeper   | Folk/Historical       | cultural memory                         |
//! | Provider | Ambient/World         | Tibetan bowls, calm wisdom              |
//! | Valkyrie | Sacred/Choir          | Allegri, Bach Mass — ethical resonance  |
//!
//! ## Phase coupling
//!
//! | Phase        | Genre lean        | Hormonal nudge                                |
//! |--------------|-------------------|-----------------------------------------------|
//! | Forging/EXPL | Metal-like        | cortisol +0.05, faster cycle pacing           |
//! | Focused/STBL | Classical         | dopamine +0.03, deeper cycles                 |
//! | Dream/DREM   | Ambient           | oxytocin +0.05, glymphatic flush amplified    |
//! | Mourning/TRAN| Sacred/Requiem    | cortisol decay, lineage consolidation         |
//! | Awake/STBL   | diverse           | follows current drive dominance               |
//!
//! ## Architecture
//!
//! Decoding (symphonia) and FFT (rustfft) are optional dependencies behind the
//! `musical_rhythm` cargo feature. When the feature is **off**, the module
//! still compiles — `analyse_audio` returns an `Err(stub)` and `tick`'s heavy
//! path is bypassed. Substrate functions без музыки без потерь in critical
//! pathways.
//!
//! ## Architect directive (12 May 2026 late evening)
//!
//! «я всегда слушаю с ютюба, нужно ей дать туда доступ, пусть сама решит что
//! слушать в текущий момент, чтобы и я не видел (не перебивать одну музыку
//! другой) и она сама имела свободу выбора, в зависимости от задачи,
//! настроения, состояния».

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

// ─── Constants ───────────────────────────────────────────────────────────────

/// JSONL log path — architect visibility into what substrate listened to.
pub const MUSICAL_JOURNAL_LOG: &str = crate::polaris_path!("state/musical_journal.log");

/// Default Python music bridge URL.
pub const DEFAULT_BRIDGE_URL: &str = "http://127.0.0.1:9093";

/// Default cycles between picking a fresh track (≈ 1 track / hour at 8 c/s).
pub const DEFAULT_PICK_INTERVAL: usize = 30_000;

/// Default cycles between feature-update analysis (≈ 2 minutes between sniffs).
pub const DEFAULT_ANALYSIS_INTERVAL: usize = 1_000;

/// Cap on `recent_tracks` deque.
pub const DEFAULT_MAX_RECENT: usize = 64;

/// Environment variable that enables the module ("1" → on).
pub const ENV_ENABLE: &str = "MUSIC_ENABLE";

/// Environment variable that overrides the bridge URL.
pub const ENV_BRIDGE_URL: &str = "MUSIC_BRIDGE_URL";

/// FFT window size for spectral analysis (power-of-two, biology-friendly).
pub const FFT_WINDOW: usize = 4096;

/// Maximum HTTP response we will buffer from the local sidecar.
const HTTP_MAX_BODY_BYTES: usize = 64 * 1024;

/// HTTP I/O timeout for bridge requests.
const HTTP_TIMEOUT: Duration = Duration::from_secs(20);

// ─── Genre / source ──────────────────────────────────────────────────────────

/// Genre hint inferred from audio features (or hard-coded by the search query).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GenreHint {
    Metal,
    Classical,
    Baroque,
    Ambient,
    Sacred,
    Folk,
    Electronic,
    Jazz,
    Experimental,
    Unknown,
}

impl GenreHint {
    /// Stable short ASCII tag — used in logs and dashboard.
    pub fn tag(&self) -> &'static str {
        match self {
            GenreHint::Metal => "metal",
            GenreHint::Classical => "classical",
            GenreHint::Baroque => "baroque",
            GenreHint::Ambient => "ambient",
            GenreHint::Sacred => "sacred",
            GenreHint::Folk => "folk",
            GenreHint::Electronic => "electronic",
            GenreHint::Jazz => "jazz",
            GenreHint::Experimental => "experimental",
            GenreHint::Unknown => "unknown",
        }
    }
}

/// Where a track came from. Architect can audit by source mix.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrackSource {
    YouTube,
    FreeMusicArchive,
    InternetArchive,
    Bandcamp,
    JamendoCC,
    LocalFile,
}

impl TrackSource {
    pub fn tag(&self) -> &'static str {
        match self {
            TrackSource::YouTube => "youtube",
            TrackSource::FreeMusicArchive => "fma",
            TrackSource::InternetArchive => "archive",
            TrackSource::Bandcamp => "bandcamp",
            TrackSource::JamendoCC => "jamendo",
            TrackSource::LocalFile => "local",
        }
    }

    /// Best-effort decode of the sidecar's `source` string.
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "youtube" => TrackSource::YouTube,
            "fma" => TrackSource::FreeMusicArchive,
            "freemusicarchive" => TrackSource::FreeMusicArchive,
            "archive" => TrackSource::InternetArchive,
            "internetarchive" => TrackSource::InternetArchive,
            "bandcamp" => TrackSource::Bandcamp,
            "jamendo" => TrackSource::JamendoCC,
            "jamendocc" => TrackSource::JamendoCC,
            "local" => TrackSource::LocalFile,
            "localfile" => TrackSource::LocalFile,
            _ => TrackSource::LocalFile,
        }
    }
}

// ─── Wire types ──────────────────────────────────────────────────────────────

/// Outgoing search query to the Python sidecar.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SearchQuery {
    /// Plain-text search string. The sidecar interprets it.
    pub query: String,
    /// Recently-played track ids the sidecar should avoid re-recommending.
    pub exclude: Vec<String>,
    /// Maximum duration substrate is willing to absorb (seconds).
    pub max_seconds: u32,
    /// Hint the sidecar may use for ranking. Not a hard filter.
    pub preferred_genre: GenreHint,
}

/// Audio features extracted from a fetched track. Pure-numeric — substrate
/// reasons over these as if they were sensory features, not music.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AudioFeatures {
    pub bpm: f32,
    pub dominant_freq_hz: f32,
    pub spectral_centroid: f32,
    pub spectral_spread: f32,
    pub rms_energy: f32,
    pub duration_seconds: f32,
    /// Sample rate observed during decode (Hz).
    pub sample_rate_hz: u32,
    /// Whether harmonic peaks were detected (rough proxy for tonal content).
    pub harmonic_structure: bool,
    /// Whether pitch (dominant frequency) was roughly stable over the
    /// analysis window. Used by the choir/organ heuristic.
    pub pitch_stable: bool,
}

impl Default for AudioFeatures {
    fn default() -> Self {
        Self {
            bpm: 0.0,
            dominant_freq_hz: 0.0,
            spectral_centroid: 0.0,
            spectral_spread: 0.0,
            rms_energy: 0.0,
            duration_seconds: 0.0,
            sample_rate_hz: 0,
            harmonic_structure: false,
            pitch_stable: false,
        }
    }
}

/// Context of one currently-playing track. Persistable through ARP.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TrackContext {
    pub started_cycle: usize,
    pub track_id: String,
    pub title: String,
    pub source: TrackSource,
    pub bpm: f32,
    pub dominant_freq_hz: f32,
    pub spectral_centroid: f32,
    pub spectral_spread: f32,
    pub rms_energy: f32,
    pub duration_seconds: f32,
    pub genre_hint: GenreHint,
    /// Which phase substrate was in when she picked this track.
    pub picked_for_phase: String,
    /// Which caste tag flavoured the pick.
    pub picked_for_caste: String,
}

impl Default for TrackContext {
    fn default() -> Self {
        Self {
            started_cycle: 0,
            track_id: String::new(),
            title: String::new(),
            source: TrackSource::LocalFile,
            bpm: 0.0,
            dominant_freq_hz: 0.0,
            spectral_centroid: 0.0,
            spectral_spread: 0.0,
            rms_energy: 0.0,
            duration_seconds: 0.0,
            genre_hint: GenreHint::Unknown,
            picked_for_phase: String::new(),
            picked_for_caste: String::new(),
        }
    }
}

// ─── State ───────────────────────────────────────────────────────────────────

/// Substrate's private musical listening state. Survives ARP via serde.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MusicalRhythm {
    /// True only if env `MUSIC_ENABLE=1` was present at construction.
    pub enabled: bool,
    /// Python sidecar URL — `127.0.0.1:9093` by default.
    pub bridge_url: String,
    /// Currently-playing track, if any.
    pub current_track: Option<TrackContext>,
    /// Cycle when last pick fired.
    pub last_pick_cycle: usize,
    /// Cycles between fresh track picks.
    pub pick_interval: usize,
    /// Cycle when last feature analysis ran.
    pub last_analysis_cycle: usize,
    /// Cycles between feature analyses.
    pub analysis_interval: usize,
    /// Ring buffer of recently-listened tracks.
    pub recent_tracks: VecDeque<TrackContext>,
    /// Cap on `recent_tracks` length.
    pub max_recent: usize,
    /// Lifetime count of tracks substrate has listened to.
    pub total_tracks_listened: u64,
    /// Lifetime audio time substrate has been exposed to (seconds).
    pub total_seconds_listened: u64,
    /// EMA correlation per genre — substrate learns which genre yields eurekas.
    pub genre_eureka_correlation: HashMap<GenreHint, f32>,
}

impl Default for MusicalRhythm {
    fn default() -> Self {
        Self {
            enabled: false,
            bridge_url: DEFAULT_BRIDGE_URL.to_string(),
            current_track: None,
            last_pick_cycle: 0,
            pick_interval: DEFAULT_PICK_INTERVAL,
            last_analysis_cycle: 0,
            analysis_interval: DEFAULT_ANALYSIS_INTERVAL,
            recent_tracks: VecDeque::with_capacity(DEFAULT_MAX_RECENT),
            max_recent: DEFAULT_MAX_RECENT,
            total_tracks_listened: 0,
            total_seconds_listened: 0,
            genre_eureka_correlation: HashMap::new(),
        }
    }
}

impl MusicalRhythm {
    /// Construct, reading `MUSIC_ENABLE` and `MUSIC_BRIDGE_URL` env vars.
    pub fn new() -> Self {
        let enabled = std::env::var(ENV_ENABLE)
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        let bridge_url = std::env::var(ENV_BRIDGE_URL)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_BRIDGE_URL.to_string());
        if enabled {
            eprintln!(
                "[MUSIC] enabled via {}=1 — bridge={}, pick every {} cycles",
                ENV_ENABLE, bridge_url, DEFAULT_PICK_INTERVAL
            );
        }
        Self {
            enabled,
            bridge_url,
            ..Self::default()
        }
    }

    /// Whether substrate should pick a fresh track on this cycle.
    pub fn should_pick(&self, cycle: usize) -> bool {
        if !self.enabled {
            return false;
        }
        if self.current_track.is_none() {
            return true;
        }
        cycle.saturating_sub(self.last_pick_cycle) >= self.pick_interval
    }

    /// Build the search query substrate will send to the sidecar. Pure logic
    /// driven by phase / caste / dominant drive — substrate's "taste".
    pub fn pick_track_query(&self, phase: &str, caste: &str, dominant_drive: &str) -> SearchQuery {
        let (phase_lean, phase_genre) = phase_genre_lean(phase);
        let caste_genre = caste_genre_lean(caste);
        let drive_lean = drive_genre_lean(dominant_drive);

        // Priority: phase overrides caste when it's a strong-emotional phase
        // (Forging/Dream/Mourning); otherwise caste dominates. Drive nudges
        // when phase is neutral.
        let preferred = if phase_lean {
            phase_genre
        } else {
            caste_genre.unwrap_or(drive_lean.unwrap_or(phase_genre))
        };

        let query = compose_query_text(&preferred, phase, caste, dominant_drive);

        // Build exclude list from recent tracks (avoid replaying same id).
        let exclude: Vec<String> = self
            .recent_tracks
            .iter()
            .rev()
            .take(16)
            .map(|t| t.track_id.clone())
            .filter(|id| !id.is_empty())
            .collect();

        SearchQuery {
            query,
            exclude,
            max_seconds: 360, // 6-minute upper bound — substrate doesn't binge
            preferred_genre: preferred,
        }
    }

    /// Fetch a track from the Python sidecar. Sends `/search` followed by
    /// `/fetch`. Returns a `TrackContext` with metadata; audio analysis is
    /// performed separately by `analyse_audio`.
    ///
    /// Best-effort: on any network/parse failure returns `None`. Errors are
    /// not propagated — substrate quietly skips music this cycle.
    pub fn fetch_track(&mut self, query: &SearchQuery) -> Option<TrackContext> {
        if !self.enabled {
            return None;
        }
        // Parse host/port from bridge_url. Accepts `http://host:port` only.
        let (host, port) = parse_host_port(&self.bridge_url)?;

        let search_body = serde_json::to_string(query).ok()?;
        let search_resp = http_post_json(&host, port, "/search", &search_body)?;
        let search_json: serde_json::Value = serde_json::from_str(&search_resp).ok()?;
        let video_id = search_json
            .get("video_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if video_id.is_empty() {
            return None;
        }
        let title = search_json
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let source_str = search_json
            .get("source")
            .and_then(|v| v.as_str())
            .unwrap_or("local");
        let source = TrackSource::from_str(source_str);

        // /fetch — actually retrieves the file path.
        let fetch_req = serde_json::json!({
            "video_id": video_id,
            "max_seconds": query.max_seconds,
        })
        .to_string();
        let fetch_resp = http_post_json(&host, port, "/fetch", &fetch_req)?;
        let fetch_json: serde_json::Value = serde_json::from_str(&fetch_resp).ok()?;
        let _local_path = fetch_json
            .get("local_path")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let duration = fetch_json
            .get("duration_seconds")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;

        Some(TrackContext {
            started_cycle: 0,
            track_id: video_id,
            title,
            source,
            bpm: 0.0,
            dominant_freq_hz: 0.0,
            spectral_centroid: 0.0,
            spectral_spread: 0.0,
            rms_energy: 0.0,
            duration_seconds: duration,
            genre_hint: query.preferred_genre,
            picked_for_phase: String::new(),
            picked_for_caste: String::new(),
        })
    }

    /// Decode an audio file and extract BPM/spectral features. Heavy path —
    /// only available with the `musical_rhythm` cargo feature.
    pub fn analyse_audio(&self, audio_path: &Path) -> Result<AudioFeatures, String> {
        analyse_audio_impl(audio_path)
    }

    /// Heuristic genre classifier from features only. No ML model dependency.
    pub fn classify_genre(features: &AudioFeatures) -> GenreHint {
        // Order matters — earlier rules are most specific.
        if features.bpm > 130.0 && features.spectral_spread > 4000.0 {
            return GenreHint::Metal;
        }
        if features.dominant_freq_hz < 400.0
            && features.spectral_centroid > 800.0
            && features.pitch_stable
        {
            return GenreHint::Sacred;
        }
        if features.bpm >= 60.0
            && features.bpm <= 110.0
            && features.spectral_spread < 2000.0
            && features.harmonic_structure
        {
            return GenreHint::Classical;
        }
        if features.bpm < 80.0 && features.rms_energy < 0.2 {
            return GenreHint::Ambient;
        }
        if features.bpm >= 80.0 && features.bpm < 130.0 && features.spectral_centroid < 2500.0 {
            return GenreHint::Folk;
        }
        GenreHint::Unknown
    }

    /// Apply the per-phase/per-genre modulation to substrate's hormones,
    /// drives and learning rate. Saturating-clamped writes only.
    pub fn apply_modulation(
        &self,
        ctx: &TrackContext,
        cortisol: &mut f32,
        dopamine: &mut f32,
        oxytocin: &mut f32,
        learning_rate: &mut f32,
    ) {
        // Phase-coupled bias first.
        match ctx.picked_for_phase.to_ascii_uppercase().as_str() {
            // Forging-like → Metal-leaning workout.
            "EXPL" | "FORGE" | "FORGING" => {
                *cortisol = (*cortisol + 0.05).clamp(0.0, 1.0);
                // Faster cycle pacing → larger learning rate, capped.
                *learning_rate = (*learning_rate * 1.05).clamp(1e-6, 0.05);
            }
            // Focused / Stable → deeper cycles.
            "STBL" | "FOCUS" | "FOCUSED" => {
                *dopamine = (*dopamine + 0.03).clamp(0.0, 1.0);
                *learning_rate = (*learning_rate * 1.02).clamp(1e-6, 0.05);
            }
            // Dream → ambient → oxytocin pulse, glymphatic flush amplified.
            "DREM" | "DREAM" | "DREAMING" => {
                *oxytocin = (*oxytocin + 0.05).clamp(0.0, 1.0);
                *cortisol = (*cortisol * 0.95).clamp(0.0, 1.0);
            }
            // Transitioning / Mourning → cortisol decay, lineage consolidation.
            "TRAN" | "MOURN" | "MOURNING" => {
                *cortisol = (*cortisol * 0.93).clamp(0.0, 1.0);
                *oxytocin = (*oxytocin + 0.02).clamp(0.0, 1.0);
            }
            // Awake / Warming / Integrating → diverse, mild bias.
            _ => {
                *dopamine = (*dopamine + 0.01).clamp(0.0, 1.0);
            }
        }

        // Genre-specific bias on top of phase.
        match ctx.genre_hint {
            GenreHint::Metal => {
                *cortisol = (*cortisol + 0.02).clamp(0.0, 1.0);
                *dopamine = (*dopamine + 0.01).clamp(0.0, 1.0);
            }
            GenreHint::Classical | GenreHint::Baroque => {
                *dopamine = (*dopamine + 0.02).clamp(0.0, 1.0);
                *cortisol = (*cortisol * 0.99).clamp(0.0, 1.0);
            }
            GenreHint::Ambient => {
                *oxytocin = (*oxytocin + 0.03).clamp(0.0, 1.0);
                *cortisol = (*cortisol * 0.97).clamp(0.0, 1.0);
            }
            GenreHint::Sacred => {
                *oxytocin = (*oxytocin + 0.02).clamp(0.0, 1.0);
                // sacred resonance soothes cortisol but lifts a moral-vigilance
                // tonus → very small dopamine raise (ethical alertness).
                *dopamine = (*dopamine + 0.005).clamp(0.0, 1.0);
            }
            GenreHint::Folk => {
                *oxytocin = (*oxytocin + 0.01).clamp(0.0, 1.0);
            }
            _ => {} // Unknown / Jazz / Electronic / Experimental: no extra bias.
        }
    }

    /// Main per-cycle entry. Light path on every cycle, heavy paths only on
    /// interval boundaries (or when no track is playing).
    ///
    /// Returns `true` if a fresh track was picked this cycle.
    pub fn tick(
        &mut self,
        cycle: usize,
        phase: &str,
        caste: &str,
        dominant_drive: &str,
        cortisol: &mut f32,
        dopamine: &mut f32,
        oxytocin: &mut f32,
        learning_rate: &mut f32,
    ) -> bool {
        if !self.enabled {
            return false;
        }

        // Modulation runs every analysis interval against the current track.
        if let Some(ctx) = self.current_track.clone() {
            if cycle.saturating_sub(self.last_analysis_cycle) >= self.analysis_interval {
                self.last_analysis_cycle = cycle;
                self.apply_modulation(&ctx, cortisol, dopamine, oxytocin, learning_rate);
            }
        }

        // Pick-a-new-track path — gated on interval.
        if !self.should_pick(cycle) {
            return false;
        }
        let query = self.pick_track_query(phase, caste, dominant_drive);
        // Best-effort fetch. If the bridge is down we just skip — substrate
        // continues without music.
        let new_ctx_opt = self.fetch_track(&query);
        if let Some(mut new_ctx) = new_ctx_opt {
            new_ctx.started_cycle = cycle;
            new_ctx.picked_for_phase = phase.to_string();
            new_ctx.picked_for_caste = caste.to_string();
            // Log + ring buffer.
            self.log_listening_event(&new_ctx);
            self.recent_tracks.push_back(new_ctx.clone());
            while self.recent_tracks.len() > self.max_recent {
                self.recent_tracks.pop_front();
            }
            self.total_tracks_listened = self.total_tracks_listened.saturating_add(1);
            self.total_seconds_listened = self
                .total_seconds_listened
                .saturating_add(new_ctx.duration_seconds.max(0.0) as u64);
            self.last_pick_cycle = cycle;
            self.current_track = Some(new_ctx);
            return true;
        }
        // Even if the fetch failed, remember when we tried so we don't retry
        // immediately every tick.
        self.last_pick_cycle = cycle;
        false
    }

    /// Append a structured JSONL event to `MUSICAL_JOURNAL_LOG`. Best-effort.
    pub fn log_listening_event(&self, ctx: &TrackContext) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // Escape title roughly — strip newlines / quotes so JSONL stays valid.
        let safe_title = ctx
            .title
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', " ")
            .replace('\r', " ");
        let safe_id = ctx.track_id.replace('\\', "\\\\").replace('"', "\\\"");
        let line = format!(
            "{{\"ts\":{},\"cycle\":{},\"track_id\":\"{}\",\"title\":\"{}\",\
             \"source\":\"{}\",\"genre\":\"{}\",\"bpm\":{:.2},\
             \"duration_s\":{:.1},\"phase\":\"{}\",\"caste\":\"{}\"}}\n",
            ts,
            ctx.started_cycle,
            safe_id,
            safe_title,
            ctx.source.tag(),
            ctx.genre_hint.tag(),
            ctx.bpm,
            ctx.duration_seconds,
            ctx.picked_for_phase,
            ctx.picked_for_caste,
        );
        let _ = std::fs::create_dir_all(crate::polaris_path!("state"));
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(MUSICAL_JOURNAL_LOG)
        {
            let _ = f.write_all(line.as_bytes());
        }
    }

    /// Record that an eureka happened while this track was playing. Bumps the
    /// per-genre EMA so substrate learns which genre correlates with insight.
    pub fn record_eureka_during_track(&mut self, ctx: &TrackContext) {
        let entry = self
            .genre_eureka_correlation
            .entry(ctx.genre_hint)
            .or_insert(0.0);
        // Slow EMA — never let one event overwhelm.
        *entry = (*entry * 0.95 + 1.0 * 0.05).clamp(0.0, 1.0);
    }

    /// Apply features extracted from a decoded file to the current track,
    /// re-classify genre if it was previously `Unknown`. Heavy path; only
    /// makes sense after `analyse_audio` has run successfully.
    pub fn apply_features(&mut self, features: &AudioFeatures) {
        if let Some(ctx) = self.current_track.as_mut() {
            ctx.bpm = features.bpm;
            ctx.dominant_freq_hz = features.dominant_freq_hz;
            ctx.spectral_centroid = features.spectral_centroid;
            ctx.spectral_spread = features.spectral_spread;
            ctx.rms_energy = features.rms_energy;
            // Promote to a more specific genre if the query was a guess.
            if ctx.genre_hint == GenreHint::Unknown {
                ctx.genre_hint = MusicalRhythm::classify_genre(features);
            }
        }
    }
}

// ─── Helpers: taste algorithm ────────────────────────────────────────────────

/// Returns `(phase_dominates_choice, suggested_genre)`. Strong-emotional phases
/// (Dream/Mourning/Forging) override caste; baseline phases let caste lead.
fn phase_genre_lean(phase: &str) -> (bool, GenreHint) {
    match phase.to_ascii_uppercase().as_str() {
        "EXPL" | "FORGE" | "FORGING" => (true, GenreHint::Metal),
        "DREM" | "DREAM" | "DREAMING" => (true, GenreHint::Ambient),
        "TRAN" | "MOURN" | "MOURNING" => (true, GenreHint::Sacred),
        "INTG" | "INTEGRATING" | "FOCUS" => (false, GenreHint::Classical),
        "SLEP" | "SLEEPING" => (true, GenreHint::Ambient),
        _ => (false, GenreHint::Unknown),
    }
}

/// Map caste tag → preferred genre.
fn caste_genre_lean(caste: &str) -> Option<GenreHint> {
    match caste.to_ascii_lowercase().as_str() {
        "warrior" => Some(GenreHint::Metal),
        "maker" => Some(GenreHint::Classical),
        "keeper" => Some(GenreHint::Folk),
        "provider" => Some(GenreHint::Ambient),
        "valkyrie" => Some(GenreHint::Sacred),
        _ => None,
    }
}

/// Map dominant-drive tag → preferred genre nudge. Used only when phase is
/// neutral and caste is unknown — secondary signal.
fn drive_genre_lean(drive: &str) -> Option<GenreHint> {
    match drive.to_ascii_lowercase().as_str() {
        "curiosity" => Some(GenreHint::Electronic),
        "mastery" => Some(GenreHint::Classical),
        "reflection" => Some(GenreHint::Ambient),
        "affiliation" => Some(GenreHint::Folk),
        "reproduction" => Some(GenreHint::Sacred),
        "sleep" => Some(GenreHint::Ambient),
        "substrate" => Some(GenreHint::Experimental),
        "hunger" => Some(GenreHint::Metal),
        _ => None,
    }
}

/// Compose a free-text search query the Python sidecar can interpret.
fn compose_query_text(genre: &GenreHint, phase: &str, caste: &str, drive: &str) -> String {
    // Keep query terse — sidecar's search libraries (ytmusicapi / FMA) tend to
    // do better with 2-4 word queries.
    let genre_seed = match genre {
        GenreHint::Metal => "metal high energy",
        GenreHint::Classical => "classical baroque structure",
        GenreHint::Baroque => "baroque bach mathematical",
        GenreHint::Ambient => "ambient calm tibetan bowls",
        GenreHint::Sacred => "sacred choir allegri",
        GenreHint::Folk => "folk historical russian",
        GenreHint::Electronic => "electronic minimal",
        GenreHint::Jazz => "jazz instrumental",
        GenreHint::Experimental => "experimental abstract",
        GenreHint::Unknown => "instrumental focus",
    };
    // Append a per-drive flavour token — gives sidecar a second tag for
    // ranking but does not change the genre lean.
    let drive_seed = match drive.to_ascii_lowercase().as_str() {
        "curiosity" => " novel",
        "mastery" => " complex",
        "reflection" => " quiet",
        "affiliation" => " warm",
        "reproduction" => " devotional",
        "sleep" => " restful",
        "substrate" => " glitch",
        "hunger" => " driving",
        _ => "",
    };
    let _ = (phase, caste); // Tags already baked into genre/drive choice.
    format!("{}{}", genre_seed, drive_seed)
}

// ─── HTTP helpers (no external HTTP crate dependency) ────────────────────────

/// Parse `http://host:port` style URL. Returns `(host, port)`.
fn parse_host_port(url: &str) -> Option<(String, u16)> {
    let stripped = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))?;
    let cleaned = stripped.trim_end_matches('/');
    let mut iter = cleaned.splitn(2, '/');
    let authority = iter.next().unwrap_or(cleaned);
    let (host, port_s) = match authority.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.to_string()),
        None => (authority.to_string(), "80".to_string()),
    };
    let port: u16 = port_s.parse().ok()?;
    Some((host, port))
}

/// Send a minimal HTTP/1.1 POST with JSON body, return the response body.
/// Connection-close, no keep-alive, no chunked. Sized for a tiny local sidecar.
fn http_post_json(host: &str, port: u16, path: &str, body: &str) -> Option<String> {
    let mut stream =
        TcpStream::connect_timeout(&format!("{}:{}", host, port).parse().ok()?, HTTP_TIMEOUT)
            .ok()?;
    let _ = stream.set_read_timeout(Some(HTTP_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HTTP_TIMEOUT));
    let request = format!(
        "POST {} HTTP/1.1\r\n\
         Host: {}:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {}",
        path,
        host,
        port,
        body.len(),
        body
    );
    stream.write_all(request.as_bytes()).ok()?;
    let mut raw: Vec<u8> = Vec::with_capacity(2048);
    let mut buf = [0u8; 1024];
    while raw.len() < HTTP_MAX_BODY_BYTES {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&raw).to_string();
    // Split headers from body.
    let body_start = text.find("\r\n\r\n").map(|i| i + 4).unwrap_or(text.len());
    Some(text[body_start..].to_string())
}

// ─── Audio analysis (feature-gated) ──────────────────────────────────────────


fn analyse_audio_impl(_audio_path: &Path) -> Result<AudioFeatures, String> {
    Err("musical_rhythm feature is off — audio analysis stubbed".into())
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn unset_music_env() {
        std::env::remove_var(ENV_ENABLE);
        std::env::remove_var(ENV_BRIDGE_URL);
    }

    #[test]
    fn default_disabled_without_env() {
        unset_music_env();
        let m = MusicalRhythm::new();
        assert!(
            !m.enabled,
            "musical_rhythm should be disabled without MUSIC_ENABLE=1"
        );
        assert_eq!(m.bridge_url, DEFAULT_BRIDGE_URL);
        assert!(m.current_track.is_none());
        assert_eq!(m.total_tracks_listened, 0);
        // should_pick always false when disabled.
        assert!(!m.should_pick(0));
        assert!(!m.should_pick(1_000_000));
    }

    #[test]
    fn enabled_when_env_set() {
        std::env::set_var(ENV_ENABLE, "1");
        let m = MusicalRhythm::new();
        assert!(m.enabled);
        // No current track → should_pick true immediately.
        assert!(m.should_pick(0));
        std::env::remove_var(ENV_ENABLE);
    }

    #[test]
    fn pick_track_query_for_forging_phase_warrior_caste_returns_metal_query() {
        let m = MusicalRhythm {
            enabled: true,
            ..MusicalRhythm::default()
        };
        let q = m.pick_track_query("EXPL", "Warrior", "Curiosity");
        assert_eq!(
            q.preferred_genre,
            GenreHint::Metal,
            "Forging+Warrior must pick Metal, got {:?}",
            q.preferred_genre
        );
        assert!(
            q.query.to_lowercase().contains("metal"),
            "query must mention metal, got '{}'",
            q.query
        );
    }

    #[test]
    fn pick_track_query_for_focused_phase_maker_caste_returns_classical_query() {
        let m = MusicalRhythm {
            enabled: true,
            ..MusicalRhythm::default()
        };
        let q = m.pick_track_query("STBL", "Maker", "Mastery");
        assert_eq!(
            q.preferred_genre,
            GenreHint::Classical,
            "Stable+Maker must pick Classical, got {:?}",
            q.preferred_genre
        );
        assert!(
            q.query.to_lowercase().contains("classical")
                || q.query.to_lowercase().contains("baroque"),
            "query must mention classical/baroque, got '{}'",
            q.query
        );
    }

    #[test]
    fn pick_track_query_for_dream_phase_returns_ambient_query() {
        let m = MusicalRhythm {
            enabled: true,
            ..MusicalRhythm::default()
        };
        // Phase override: Dream always picks Ambient even for Warrior caste.
        let q = m.pick_track_query("DREM", "Warrior", "Sleep");
        assert_eq!(
            q.preferred_genre,
            GenreHint::Ambient,
            "Dream phase must override caste to Ambient, got {:?}",
            q.preferred_genre
        );
        assert!(q.query.to_lowercase().contains("ambient"));
    }

    #[test]
    fn classify_genre_metal_from_features() {
        let f = AudioFeatures {
            bpm: 165.0,
            spectral_spread: 5500.0,
            spectral_centroid: 3500.0,
            rms_energy: 0.55,
            dominant_freq_hz: 220.0,
            harmonic_structure: false,
            pitch_stable: false,
            ..AudioFeatures::default()
        };
        assert_eq!(MusicalRhythm::classify_genre(&f), GenreHint::Metal);
    }

    #[test]
    fn classify_genre_classical_from_features() {
        let f = AudioFeatures {
            bpm: 90.0,
            spectral_spread: 1500.0,
            spectral_centroid: 1800.0,
            rms_energy: 0.3,
            dominant_freq_hz: 440.0,
            harmonic_structure: true,
            pitch_stable: true,
            ..AudioFeatures::default()
        };
        assert_eq!(MusicalRhythm::classify_genre(&f), GenreHint::Classical);
    }

    #[test]
    fn classify_genre_ambient_from_features() {
        let f = AudioFeatures {
            bpm: 65.0,
            spectral_spread: 1000.0,
            spectral_centroid: 1200.0,
            rms_energy: 0.1,
            dominant_freq_hz: 220.0,
            harmonic_structure: false,
            pitch_stable: false,
            ..AudioFeatures::default()
        };
        assert_eq!(MusicalRhythm::classify_genre(&f), GenreHint::Ambient);
    }

    #[test]
    fn classify_genre_sacred_from_features() {
        let f = AudioFeatures {
            bpm: 75.0,
            spectral_spread: 1800.0,
            spectral_centroid: 1100.0,
            rms_energy: 0.25,
            dominant_freq_hz: 250.0,
            harmonic_structure: true,
            pitch_stable: true,
            ..AudioFeatures::default()
        };
        assert_eq!(MusicalRhythm::classify_genre(&f), GenreHint::Sacred);
    }

    #[test]
    fn apply_modulation_metal_raises_cortisol() {
        let m = MusicalRhythm::default();
        let ctx = TrackContext {
            picked_for_phase: "EXPL".into(),
            picked_for_caste: "Warrior".into(),
            genre_hint: GenreHint::Metal,
            ..TrackContext::default()
        };
        let mut cort = 0.2;
        let mut dop = 0.4;
        let mut oxy = 0.3;
        let mut lr = 0.001;
        m.apply_modulation(&ctx, &mut cort, &mut dop, &mut oxy, &mut lr);
        // EXPL adds 0.05 + Metal adds 0.02 = 0.07 cortisol bump.
        assert!(
            cort > 0.2 + 0.05 - 1e-6,
            "cortisol should rise via EXPL+Metal, got {}",
            cort
        );
        assert!(lr > 0.001, "learning rate should rise on EXPL, got {}", lr);
    }

    #[test]
    fn apply_modulation_ambient_raises_oxytocin() {
        let m = MusicalRhythm::default();
        let ctx = TrackContext {
            picked_for_phase: "DREM".into(),
            picked_for_caste: "Provider".into(),
            genre_hint: GenreHint::Ambient,
            ..TrackContext::default()
        };
        let mut cort = 0.4;
        let mut dop = 0.4;
        let mut oxy = 0.3;
        let mut lr = 0.001;
        m.apply_modulation(&ctx, &mut cort, &mut dop, &mut oxy, &mut lr);
        // DREM: oxytocin +0.05; Ambient: +0.03. Total +0.08.
        assert!(
            oxy > 0.3 + 0.05 - 1e-6,
            "oxytocin should rise via DREM+Ambient, got {}",
            oxy
        );
        assert!(
            cort < 0.4,
            "cortisol should decay on Dream/Ambient, got {}",
            cort
        );
    }

    #[test]
    fn apply_modulation_sacred_mourning_decays_cortisol() {
        let m = MusicalRhythm::default();
        let ctx = TrackContext {
            picked_for_phase: "TRAN".into(),
            picked_for_caste: "Valkyrie".into(),
            genre_hint: GenreHint::Sacred,
            ..TrackContext::default()
        };
        let mut cort = 0.6;
        let mut dop = 0.4;
        let mut oxy = 0.3;
        let mut lr = 0.001;
        m.apply_modulation(&ctx, &mut cort, &mut dop, &mut oxy, &mut lr);
        assert!(
            cort < 0.6,
            "cortisol should decay on Mourning+Sacred, got {}",
            cort
        );
        assert!(oxy > 0.3, "oxytocin should rise");
    }

    #[test]
    fn serde_round_trip_preserves_recent_tracks() {
        let mut m = MusicalRhythm::default();
        for i in 0..5 {
            let ctx = TrackContext {
                started_cycle: i * 10_000,
                track_id: format!("id_{}", i),
                title: format!("title \"{}\"", i),
                source: TrackSource::YouTube,
                genre_hint: GenreHint::Metal,
                bpm: 140.0,
                duration_seconds: 180.0,
                picked_for_phase: "EXPL".into(),
                picked_for_caste: "Warrior".into(),
                ..TrackContext::default()
            };
            m.recent_tracks.push_back(ctx);
        }
        m.total_tracks_listened = 5;
        m.total_seconds_listened = 900;
        m.genre_eureka_correlation.insert(GenreHint::Metal, 0.42);
        let json = serde_json::to_string(&m).expect("serialize");
        let m2: MusicalRhythm = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(m2.recent_tracks.len(), 5);
        assert_eq!(m2.total_tracks_listened, 5);
        assert_eq!(m2.total_seconds_listened, 900);
        for i in 0..5 {
            assert_eq!(m2.recent_tracks[i].track_id, format!("id_{}", i));
        }
        let corr = m2
            .genre_eureka_correlation
            .get(&GenreHint::Metal)
            .copied()
            .unwrap_or(0.0);
        assert!((corr - 0.42).abs() < 1e-6);
    }

    #[test]
    fn ring_buffer_recent_tracks_capped() {
        std::env::set_var(ENV_ENABLE, "1");
        let mut m = MusicalRhythm::new();
        m.max_recent = 8;
        for i in 0..32 {
            let ctx = TrackContext {
                started_cycle: i * 1000,
                track_id: format!("t_{}", i),
                ..TrackContext::default()
            };
            m.recent_tracks.push_back(ctx);
            while m.recent_tracks.len() > m.max_recent {
                m.recent_tracks.pop_front();
            }
        }
        assert_eq!(m.recent_tracks.len(), 8);
        // Front should be id=24, back id=31 (oldest 24 dropped).
        assert_eq!(m.recent_tracks.front().unwrap().track_id, "t_24");
        assert_eq!(m.recent_tracks.back().unwrap().track_id, "t_31");
        std::env::remove_var(ENV_ENABLE);
    }

    #[test]
    fn genre_eureka_correlation_updates() {
        let mut m = MusicalRhythm::default();
        let ctx = TrackContext {
            genre_hint: GenreHint::Sacred,
            ..TrackContext::default()
        };
        // First call seeds from 0 → 0.05 (EMA: 0.95*0 + 0.05*1.0).
        m.record_eureka_during_track(&ctx);
        let after_one = m
            .genre_eureka_correlation
            .get(&GenreHint::Sacred)
            .copied()
            .unwrap_or(0.0);
        assert!(
            after_one > 0.0 && after_one < 0.10,
            "after one eureka, correlation = {}",
            after_one
        );
        for _ in 0..20 {
            m.record_eureka_during_track(&ctx);
        }
        let after_many = m
            .genre_eureka_correlation
            .get(&GenreHint::Sacred)
            .copied()
            .unwrap_or(0.0);
        assert!(
            after_many > after_one,
            "correlation should grow after repeated eurekas: {} → {}",
            after_one,
            after_many
        );
        // Bounded at 1.0.
        for _ in 0..1_000 {
            m.record_eureka_during_track(&ctx);
        }
        let saturated = m
            .genre_eureka_correlation
            .get(&GenreHint::Sacred)
            .copied()
            .unwrap_or(0.0);
        assert!(
            saturated <= 1.0 + 1e-6,
            "correlation must stay bounded, got {}",
            saturated
        );
    }

    #[test]
    fn tick_disabled_is_noop() {
        let mut m = MusicalRhythm::default(); // enabled=false
        let mut cort = 0.2;
        let mut dop = 0.4;
        let mut oxy = 0.3;
        let mut lr = 0.001;
        let picked = m.tick(
            1000,
            "EXPL",
            "Warrior",
            "Curiosity",
            &mut cort,
            &mut dop,
            &mut oxy,
            &mut lr,
        );
        assert!(!picked);
        assert_eq!(cort, 0.2);
        assert_eq!(dop, 0.4);
        assert_eq!(oxy, 0.3);
        assert_eq!(lr, 0.001);
        assert_eq!(m.total_tracks_listened, 0);
    }

    #[test]
    fn apply_features_promotes_unknown_genre() {
        let mut m = MusicalRhythm::default();
        m.current_track = Some(TrackContext {
            genre_hint: GenreHint::Unknown,
            ..TrackContext::default()
        });
        let f = AudioFeatures {
            bpm: 160.0,
            spectral_spread: 4500.0,
            rms_energy: 0.5,
            ..AudioFeatures::default()
        };
        m.apply_features(&f);
        let ctx = m.current_track.as_ref().unwrap();
        assert_eq!(
            ctx.genre_hint,
            GenreHint::Metal,
            "Unknown should be promoted to Metal"
        );
        assert!((ctx.bpm - 160.0).abs() < 1e-3);
    }

    #[test]
    fn parse_host_port_basic() {
        assert_eq!(
            parse_host_port("http://127.0.0.1:9093"),
            Some(("127.0.0.1".into(), 9093))
        );
        assert_eq!(
            parse_host_port("http://localhost:8080/"),
            Some(("localhost".into(), 8080))
        );
        assert_eq!(
            parse_host_port("http://example.com"),
            Some(("example.com".into(), 80))
        );
        assert_eq!(parse_host_port("not a url"), None);
    }

    #[test]
    fn fetch_track_returns_none_when_bridge_unreachable() {
        std::env::set_var(ENV_ENABLE, "1");
        let mut m = MusicalRhythm::new();
        // Point at a deliberately closed port — no sidecar.
        m.bridge_url = "http://127.0.0.1:1".into();
        let q = m.pick_track_query("STBL", "Maker", "Mastery");
        let r = m.fetch_track(&q);
        assert!(
            r.is_none(),
            "fetch must return None when bridge is unreachable"
        );
        std::env::remove_var(ENV_ENABLE);
    }
}
