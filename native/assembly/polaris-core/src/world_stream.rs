//! WorldStream — opt-in webcam/microphone access для substrate.
//!
//! ## Two gates: env vars (Sprint #167) + flag file (Sprint #150)
//!
//! Either path can enable the stream; the file-based path remains the
//! canonical "live consent" channel that respects mid-run withdrawal.
//!
//! - **Env vars (boot-time)**:
//!   - `WORLD_STREAM_ENABLE=1` — master switch. Without it the substrate
//!     cannot enable the stream via env at all.
//!   - `WORLD_STREAM_WEBCAM=1` — only honoured if master is `1`.
//!   - `WORLD_STREAM_MIC=1`    — only honoured if master is `1`.
//! - **Flag file (live)**: `polaris_home/world_stream_enable.flag`.
//!   When present, enables capture. Removal triggers immediate withdrawal.
//!   Optional content line: `allowed_modalities=video,audio`.
//!
//! # Privacy design
//! - Все захваты прозрачно логируются в sensory_journal.log.
//! - Реальный hardware capture deferred — stub возвращает dummy data.
//! - Это foundation для future ffmpeg/v4l2 integration.
//! - Flag file content (optional): `allowed_modalities=video,audio` (default both).
//!
//! # Wiring
//! - `check_flag` вызывается каждые 5000 циклов.
//! - `capture_frame_stub` / `capture_audio_stub` вызываются если enabled.
//! - Persists через ARP via serde.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Путь к flag файлу для opt-in consent.
const FLAG_PATH: &str = crate::polaris_path!("world_stream_enable.flag");

/// Путь к sensory journal log (transparency).
const JOURNAL_PATH: &str = crate::polaris_path!("state/sensory_journal.log");

/// Как часто проверять flag file (в циклах).
const FLAG_CHECK_INTERVAL: usize = 5000;

/// Размер stub frame (64×64 пикселей = 4096 float32).
const STUB_FRAME_SIZE: usize = 64 * 64;

/// Размер stub audio chunk (16 kHz × 25 ms × 1 канал = 400 samples).
const STUB_AUDIO_SIZE: usize = 400;

/// Состояние разрешённых модальностей (из содержимого flag файла).
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct AllowedModalities {
    pub video: bool,
    pub audio: bool,
}

impl AllowedModalities {
    /// Default — обе модальности разрешены.
    pub fn both() -> Self {
        Self {
            video: true,
            audio: true,
        }
    }

    /// Парсинг из строки flag файла.
    /// Format: `allowed_modalities=video,audio`
    pub fn parse(content: &str) -> Self {
        let mut allowed = Self {
            video: false,
            audio: false,
        };
        for line in content.lines() {
            if let Some(rest) = line.trim().strip_prefix("allowed_modalities=") {
                for modality in rest.split(',') {
                    match modality.trim() {
                        "video" => allowed.video = true,
                        "audio" => allowed.audio = true,
                        _ => {}
                    }
                }
                return allowed;
            }
        }
        // No modalities line → default both
        Self::both()
    }
}

/// OPT-IN sensory stream — webcam/microphone access для substrate.
///
/// Реальный hardware capture deferred; stub implementation обеспечивает
/// compile-time correctness и foundation для ffmpeg integration.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WorldStream {
    /// Текущее состояние (true = пользователь дал consent).
    pub enabled: bool,
    /// Путь к flag файлу (canonical `polaris_home/world_stream_enable.flag`).
    pub flag_path: PathBuf,
    /// Цикл последней проверки flag файла.
    pub last_check_cycle: usize,
    /// Общее число обработанных frames за жизнь.
    pub frames_processed: u64,
    /// Общее число обработанных audio chunks за жизнь.
    pub audio_chunks_processed: u64,
    /// Путь к sensory journal log.
    pub sensory_journal_path: PathBuf,
    /// Разрешённые модальности (из flag файла).
    #[serde(default)]
    pub allowed: AllowedModalities,
}

impl Default for WorldStream {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldStream {
    pub fn new() -> Self {
        // Sprint #167 — env-var gate. Master switch must be set; per-modality
        // switches are only honoured when master is `1`.
        let env_master = std::env::var("WORLD_STREAM_ENABLE")
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
        let env_video = env_master
            && std::env::var("WORLD_STREAM_WEBCAM")
                .map(|v| v.trim() == "1")
                .unwrap_or(false);
        let env_audio = env_master
            && std::env::var("WORLD_STREAM_MIC")
                .map(|v| v.trim() == "1")
                .unwrap_or(false);
        if env_master {
            eprintln!(
                "[WORLD-STREAM] env-gated enable: video={}, audio={} (WORLD_STREAM_ENABLE=1)",
                env_video, env_audio
            );
        }
        Self {
            enabled: env_master && (env_video || env_audio),
            flag_path: PathBuf::from(FLAG_PATH),
            last_check_cycle: 0,
            frames_processed: 0,
            audio_chunks_processed: 0,
            sensory_journal_path: PathBuf::from(JOURNAL_PATH),
            allowed: AllowedModalities {
                video: env_video,
                audio: env_audio,
            },
        }
    }

    /// Проверить flag файл каждые FLAG_CHECK_INTERVAL циклов.
    ///
    /// Если файл существует → enabled=true (substrate начинает воспринимать мир).
    /// Если файл удалён → enabled=false (substrate уважает отзыв согласия).
    pub fn check_flag(&mut self, cycle: usize) {
        if cycle.wrapping_sub(self.last_check_cycle) < FLAG_CHECK_INTERVAL
            && self.last_check_cycle != 0
        {
            return;
        }
        self.last_check_cycle = cycle;

        if self.flag_path.exists() {
            let prev = self.enabled;
            self.enabled = true;
            // Read allowed modalities from flag file content
            let content = std::fs::read_to_string(&self.flag_path).unwrap_or_default();
            if content.trim().is_empty() {
                self.allowed = AllowedModalities::both();
            } else {
                self.allowed = AllowedModalities::parse(&content);
            }
            if !prev {
                eprintln!(
                    "[WORLD-STREAM] cycle={} consent flag detected → enabled \
                     (video={}, audio={})",
                    cycle, self.allowed.video, self.allowed.audio
                );
            }
        } else if self.enabled {
            self.enabled = false;
            self.allowed = AllowedModalities {
                video: false,
                audio: false,
            };
            eprintln!(
                "[WORLD-STREAM] cycle={} consent flag removed → disabled \
                 (withdrawal respected)",
                cycle
            );
        }
    }

    /// Stub frame capture.
    ///
    /// Если enabled AND video allowed → возвращает dummy frame [0.0; 64*64].
    /// Если disabled → None.
    ///
    /// Real implementation: интеграция с ffmpeg/v4l2 для захвата реального кадра.
    pub fn capture_frame_stub(&mut self, cycle: usize) -> Option<Vec<f32>> {
        if !self.enabled || !self.allowed.video {
            return None;
        }
        let frame = vec![0.0_f32; STUB_FRAME_SIZE];
        self.frames_processed += 1;
        self.log_capture(cycle, "video", STUB_FRAME_SIZE);
        Some(frame)
    }

    /// Stub audio capture.
    ///
    /// Если enabled AND audio allowed → возвращает dummy chunk [0.0; 400].
    /// Если disabled → None.
    ///
    /// Real implementation: интеграция с PortAudio/ALSA/WASAPI.
    pub fn capture_audio_stub(&mut self, cycle: usize) -> Option<Vec<f32>> {
        if !self.enabled || !self.allowed.audio {
            return None;
        }
        let chunk = vec![0.0_f32; STUB_AUDIO_SIZE];
        self.audio_chunks_processed += 1;
        self.log_capture(cycle, "audio", STUB_AUDIO_SIZE);
        Some(chunk)
    }

    /// Логировать захват к sensory_journal.log (transparency).
    ///
    /// Каждый capture transparent — substrate не может наблюдать втайне.
    fn log_capture(&self, cycle: usize, modality: &str, size: usize) {
        use std::io::Write;
        if let Some(parent) = self.sensory_journal_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.sensory_journal_path)
        {
            let _ = writeln!(
                fh,
                "[cycle={}] capture modality={} size={} (stub)",
                cycle, modality, size
            );
        }
    }

    /// Краткая статистика для дашборда.
    pub fn stats(&self) -> WorldStreamStats {
        WorldStreamStats {
            enabled: self.enabled,
            frames_processed: self.frames_processed,
            audio_chunks_processed: self.audio_chunks_processed,
            video_allowed: self.allowed.video,
            audio_allowed: self.allowed.audio,
        }
    }
}

/// Статистика для внешних наблюдателей.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct WorldStreamStats {
    pub enabled: bool,
    pub frames_processed: u64,
    pub audio_chunks_processed: u64,
    pub video_allowed: bool,
    pub audio_allowed: bool,
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn test_disabled_by_default() {
        // Sprint #167 — env-var gates: clear all three so default really IS off.
        std::env::remove_var("WORLD_STREAM_ENABLE");
        std::env::remove_var("WORLD_STREAM_WEBCAM");
        std::env::remove_var("WORLD_STREAM_MIC");
        let ws = WorldStream::new();
        assert!(!ws.enabled);
        assert!(!ws.allowed.video);
        assert!(!ws.allowed.audio);
    }

    #[test]
    fn test_no_capture_when_disabled() {
        std::env::remove_var("WORLD_STREAM_ENABLE");
        std::env::remove_var("WORLD_STREAM_WEBCAM");
        std::env::remove_var("WORLD_STREAM_MIC");
        let mut ws = WorldStream::new();
        assert!(ws.capture_frame_stub(1).is_none());
        assert!(ws.capture_audio_stub(1).is_none());
    }

    #[test]
    fn test_allowed_modalities_parse_both() {
        let content = "allowed_modalities=video,audio";
        let m = AllowedModalities::parse(content);
        assert!(m.video);
        assert!(m.audio);
    }

    #[test]
    fn test_allowed_modalities_parse_video_only() {
        let content = "allowed_modalities=video";
        let m = AllowedModalities::parse(content);
        assert!(m.video);
        assert!(!m.audio);
    }

    #[test]
    fn test_allowed_modalities_empty_defaults_both() {
        let m = AllowedModalities::parse("");
        assert!(m.video);
        assert!(m.audio);
    }

    #[test]
    fn test_capture_when_enabled() {
        let mut ws = WorldStream::new();
        ws.enabled = true;
        ws.allowed = AllowedModalities::both();
        // Use a temp journal path to avoid real file I/O errors in CI
        ws.sensory_journal_path =
            PathBuf::from(std::env::temp_dir().join("polaris_test_journal.log"));
        let frame = ws.capture_frame_stub(1);
        let audio = ws.capture_audio_stub(1);
        assert!(frame.is_some());
        assert!(audio.is_some());
        assert_eq!(frame.unwrap().len(), STUB_FRAME_SIZE);
        assert_eq!(audio.unwrap().len(), STUB_AUDIO_SIZE);
        assert_eq!(ws.frames_processed, 1);
        assert_eq!(ws.audio_chunks_processed, 1);
        // Cleanup
        let _ = fs::remove_file(std::env::temp_dir().join("polaris_test_journal.log"));
    }
}
