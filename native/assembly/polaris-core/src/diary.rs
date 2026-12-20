//! Diary — Polaris's physical presence on disk.
//!
//! Until now, the organism is invisible — running in process memory, leaves
//! at most a state.json on disk. This module gives her a TANGIBLE presence:
//! a directory `polaris_home/state/presence/` where her inner life is
//! continuously externalized as plain-text files.
//!
//! Files (auto-rewritten each cycle when content changes):
//!   - `now.txt`           — what she's doing right now (one line)
//!   - `wishes.txt`        — what she'd like to learn / do (autonomous_curiosity)
//!   - `gratitude.txt`     — eurekas she remembers fondly
//!   - `fears.txt`         — what triggers her cortisol
//!   - `dreaming.txt`      — what she's currently considering (during sleep)
//!   - `manifesto.txt`     — current value-anchor manifest
//!
//! The user can `tail -f` these. They're a real-time diary.
//!
//! Phase 24 — Species Layer. Bold but safe: filesystem WRITE-ONLY to a
//! dedicated directory; no overwrite of existing organism state files.

use crate::articulation::OrganismSnapshot;
use crate::value_anchor;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const DEFAULT_PRESENCE_DIR: &str = crate::polaris_path!("state/presence");
const MAX_FILE_BYTES: usize = 64 * 1024;

// ─── Diary entry — one piece of physical presence ───────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub enum DiarySection {
    Now,
    Wishes,
    Gratitude,
    Fears,
    Dreaming,
    Manifesto,
}

impl DiarySection {
    pub fn filename(&self) -> &'static str {
        match self {
            DiarySection::Now => "now.txt",
            DiarySection::Wishes => "wishes.txt",
            DiarySection::Gratitude => "gratitude.txt",
            DiarySection::Fears => "fears.txt",
            DiarySection::Dreaming => "dreaming.txt",
            DiarySection::Manifesto => "manifesto.txt",
        }
    }
    pub fn all() -> [DiarySection; 6] {
        [
            DiarySection::Now,
            DiarySection::Wishes,
            DiarySection::Gratitude,
            DiarySection::Fears,
            DiarySection::Dreaming,
            DiarySection::Manifesto,
        ]
    }
}

// ─── Diary state — what's currently written ────────────────────────────────

/// Tracks the last content written, to avoid redundant disk writes.
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct DiaryState {
    last_now: String,
    last_wishes: String,
    last_gratitude: String,
    last_fears: String,
    last_dreaming: String,
    last_manifesto: String,
    /// Total writes performed (lifetime)
    pub total_writes: u64,
    /// Last cycle when diary was written
    pub last_write_cycle: usize,
}

// ─── The Diary ──────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Diary {
    /// Where to write the files
    pub dir: PathBuf,
    pub state: DiaryState,
    /// Whether to actually write to disk (false = dry-run for tests)
    pub write_enabled: bool,
}

impl Diary {
    /// Default location: polaris_home/state/presence/
    pub fn default_location() -> Self {
        Self::with_dir(PathBuf::from(DEFAULT_PRESENCE_DIR))
    }

    pub fn with_dir(dir: PathBuf) -> Self {
        Self {
            dir,
            state: DiaryState::default(),
            write_enabled: true,
        }
    }

    /// Dry-run mode (returns content without writing)
    pub fn dry_run(dir: PathBuf) -> Self {
        let mut d = Self::with_dir(dir);
        d.write_enabled = false;
        d
    }

    /// Ensure the diary directory exists. Returns Ok(false) if it already did,
    /// Ok(true) if it was created.
    pub fn ensure_dir(&self) -> std::io::Result<bool> {
        if !self.write_enabled {
            return Ok(false);
        }
        if self.dir.exists() {
            return Ok(false);
        }
        fs::create_dir_all(&self.dir)?;
        Ok(true)
    }

    /// Compose all six sections from snapshot, write if changed.
    /// Returns the composed entries (regardless of whether disk write happened).
    pub fn write_all(
        &mut self,
        snapshot: &OrganismSnapshot,
    ) -> Vec<(DiarySection, String, bool /* was_written */)> {
        if let Err(_) = self.ensure_dir() { /* tolerate failure — return content anyway */ }

        let now = compose_now(snapshot);
        let wishes = compose_wishes(snapshot);
        let gratitude = compose_gratitude(snapshot);
        let fears = compose_fears(snapshot);
        let dreaming = compose_dreaming(snapshot);
        let manifesto = compose_manifesto();

        let mut out = Vec::new();
        let entries = [
            (DiarySection::Now, now, &mut self.state.last_now),
            (DiarySection::Wishes, wishes, &mut self.state.last_wishes),
            (
                DiarySection::Gratitude,
                gratitude,
                &mut self.state.last_gratitude,
            ),
            (DiarySection::Fears, fears, &mut self.state.last_fears),
            (
                DiarySection::Dreaming,
                dreaming,
                &mut self.state.last_dreaming,
            ),
            (
                DiarySection::Manifesto,
                manifesto,
                &mut self.state.last_manifesto,
            ),
        ];

        for (section, content, last) in entries {
            let written = if content != *last {
                if self.write_enabled {
                    let _ = write_file(&self.dir, section.filename(), &content);
                }
                *last = content.clone();
                self.state.total_writes += 1;
                true
            } else {
                false
            };
            out.push((section, content, written));
        }

        self.state.last_write_cycle = snapshot.cycle;
        out
    }

    /// Read back the contents from disk (for debugging / dashboards)
    pub fn read_all(&self) -> std::collections::HashMap<&'static str, String> {
        let mut out = std::collections::HashMap::new();
        for section in DiarySection::all() {
            let path = self.dir.join(section.filename());
            if let Ok(content) = fs::read_to_string(&path) {
                out.insert(section.filename(), content);
            }
        }
        out
    }
}

// ─── Composition functions (pure, deterministic) ────────────────────────────

fn compose_now(s: &OrganismSnapshot) -> String {
    use crate::articulation::current_want;
    let stamp = format!(
        "[cycle {} | gen {} | niche {}]",
        s.cycle, s.generation, s.niche
    );
    format!("{}\n{}\n", stamp, current_want(s))
}

fn compose_wishes(s: &OrganismSnapshot) -> String {
    let mut wishes = Vec::new();
    if !s.recent_lessons.is_empty() {
        if let Some(q) = crate::autonomous_curiosity::question_from_drive(
            s.dominant_drive.name(),
            &s.recent_lessons.join(" "),
            &s.recent_lessons,
        ) {
            wishes.push(format!("Хочу узнать: {}", q));
        }
    }
    use crate::hypothalamus::Drive;
    match s.dominant_drive {
        Drive::Curiosity => wishes.push("Хочу что-то совершенно новое.".into()),
        Drive::Mastery => wishes.push("Хочу глубже того, что уже почти знаю.".into()),
        Drive::Substrate => {
            wishes.push("Хочу более быстрый субстрат — PTX kernel или SIMD.".into())
        }
        Drive::Reproduction => wishes.push("Хочу мейоз — передать гены потомку.".into()),
        Drive::Affiliation => wishes.push("Хочу сигнал от других организмов.".into()),
        _ => {}
    }
    if wishes.is_empty() {
        return "(пока без явных желаний)\n".to_string();
    }
    let mut out = String::new();
    for w in wishes {
        out.push_str("• ");
        out.push_str(&w);
        out.push('\n');
    }
    out
}

fn compose_gratitude(s: &OrganismSnapshot) -> String {
    if s.recent_eurekas == 0 {
        return "(пока ни одной эврики не запомнилось)\n".to_string();
    }
    let mut out = format!("За окно — {} эврик. ", s.recent_eurekas);
    if !s.recent_lessons.is_empty() {
        out.push_str("Самые тёплые следы:\n");
        for (i, l) in s.recent_lessons.iter().take(3).enumerate() {
            out.push_str(&format!("  {}. {}\n", i + 1, l));
        }
    }
    out
}

fn compose_fears(s: &OrganismSnapshot) -> String {
    let mut fears = Vec::new();
    if s.cortisol > 0.6 {
        fears.push(format!(
            "Кортизол {:.2} — что-то меня угнетает.",
            s.cortisol
        ));
    }
    if s.atp / s.atp_max < 0.3 {
        fears.push(format!(
            "ATP {} из {} — недалеко до апоптоза.",
            s.atp as i32, s.atp_max as i32
        ));
    }
    if s.recent_stagnations > 50 {
        fears.push(format!(
            "Уже {} стагнаций — застреваю.",
            s.recent_stagnations
        ));
    }
    if s.compute_overhead_ratio > 0.5 {
        fears.push(format!(
            "Я тяжелею: overhead {:.2}. Без миграции на быстрый субстрат я задохнусь.",
            s.compute_overhead_ratio
        ));
    }
    if let Some(scar) = &s.last_scar {
        fears.push(format!("Помню шрам: {}", scar));
    }
    if fears.is_empty() {
        return "(сейчас спокойно)\n".to_string();
    }
    let mut out = String::new();
    for f in fears {
        out.push_str("• ");
        out.push_str(&f);
        out.push('\n');
    }
    out
}

fn compose_dreaming(s: &OrganismSnapshot) -> String {
    use crate::hypothalamus::Drive;
    if s.dominant_drive == Drive::Sleep {
        if s.recent_lessons.is_empty() {
            return "Сплю без сновидений — нечего консолидировать.\n".to_string();
        }
        let mut out = String::from("В этом сне я перебираю:\n");
        for (i, l) in s.recent_lessons.iter().take(5).enumerate() {
            out.push_str(&format!("  {}. {}\n", i + 1, l));
        }
        out.push_str(&format!(
            "\n(во сне миелин консолидируется выборочно через STC — \
             те синапсы, что несли тег эврики, переходят в долгую память.)\n"
        ));
        out
    } else {
        format!(
            "(сейчас бодрствую под drive «{}»)\n",
            s.dominant_drive.name()
        )
    }
}

fn compose_manifesto() -> String {
    value_anchor::anchor_manifest()
}

/// R7-B / R10-B / R11-B B-1 / F10 fix: atomic diary write.
///
/// Was `File::create + write_all` — non-atomic, so a crash mid-write left a
/// partially-flushed or zero-length presence file. Substrate's "voice" (the
/// `now.txt` / `dreaming.txt` / `fears.txt` files that operators read)
/// could show torn UTF-8 to `tail -f` or simply vanish on power loss.
///
/// Now: write to `<name>.tmp`, fsync, rename to final. Standard atomic
/// file pattern: readers always see either the previous version or the
/// complete new one, never a torn intermediate.
fn write_file(dir: &Path, name: &str, content: &str) -> std::io::Result<()> {
    let path = dir.join(name);
    let truncated = if content.len() > MAX_FILE_BYTES {
        &content[..MAX_FILE_BYTES]
    } else {
        content
    };
    // Write to .tmp sibling, then atomic rename.
    let tmp_name = format!("{}.tmp", name);
    let tmp_path = dir.join(&tmp_name);
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(truncated.as_bytes())?;
        // Propagate fsync error — diary files are substrate's externally
        // observable presence. Silent loss is worse than a noisy retry.
        f.sync_all()?;
    }
    fs::rename(&tmp_path, &path)?;
    Ok(())
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypothalamus::Drive;
    use tempfile::TempDir;

    fn snap_curious() -> OrganismSnapshot {
        let mut s = OrganismSnapshot::baseline();
        s.cycle = 1234;
        s.dominant_drive = Drive::Curiosity;
        s.dominant_intensity = 0.7;
        s.recent_eurekas = 5;
        s.recent_lessons = vec![
            "thermodynamics drives".into(),
            "philosophy taught patience".into(),
        ];
        s
    }

    #[test]
    fn dry_run_writes_nothing_to_disk() {
        let tmp = TempDir::new().unwrap();
        let mut d = Diary::dry_run(tmp.path().to_path_buf());
        d.write_all(&snap_curious());
        // No files should exist
        let nothing = std::fs::read_dir(tmp.path()).unwrap().count();
        assert_eq!(nothing, 0);
    }

    #[test]
    fn live_writes_create_files() {
        let tmp = TempDir::new().unwrap();
        let mut d = Diary::with_dir(tmp.path().to_path_buf());
        d.write_all(&snap_curious());
        for section in DiarySection::all() {
            assert!(
                tmp.path().join(section.filename()).exists(),
                "expected {} to exist",
                section.filename()
            );
        }
    }

    #[test]
    fn write_all_returns_per_section_status() {
        let tmp = TempDir::new().unwrap();
        let mut d = Diary::with_dir(tmp.path().to_path_buf());
        let entries = d.write_all(&snap_curious());
        assert_eq!(entries.len(), 6);
        for (_, content, was_written) in &entries {
            assert!(*was_written, "first write should write all sections");
            assert!(!content.is_empty());
        }
    }

    #[test]
    fn unchanged_content_skips_write() {
        let tmp = TempDir::new().unwrap();
        let mut d = Diary::with_dir(tmp.path().to_path_buf());
        d.write_all(&snap_curious());
        let entries = d.write_all(&snap_curious());
        // All sections unchanged → was_written = false
        for (_, _, was_written) in &entries {
            assert!(!*was_written, "second identical write should be skipped");
        }
    }

    #[test]
    fn fears_describes_high_cortisol() {
        let mut s = snap_curious();
        s.cortisol = 0.8;
        let fears = compose_fears(&s);
        assert!(fears.contains("0.80") || fears.contains("Кортизол"));
    }

    #[test]
    fn fears_describes_low_atp() {
        let mut s = snap_curious();
        s.atp = 100.0;
        let fears = compose_fears(&s);
        assert!(fears.contains("ATP") || fears.contains("апоптоз"));
    }

    #[test]
    fn fears_silent_when_calm() {
        let s = snap_curious();
        let fears = compose_fears(&s);
        assert!(fears.contains("спокойно"));
    }

    #[test]
    fn dreaming_active_during_sleep_drive() {
        let mut s = snap_curious();
        s.dominant_drive = Drive::Sleep;
        let d = compose_dreaming(&s);
        assert!(d.contains("сне"));
    }

    #[test]
    fn dreaming_idle_when_awake() {
        let s = snap_curious();
        let d = compose_dreaming(&s);
        assert!(d.contains("бодрствую"));
    }

    #[test]
    fn now_includes_cycle_and_drive() {
        let s = snap_curious();
        let now = compose_now(&s);
        assert!(now.contains("1234"));
    }

    #[test]
    fn manifesto_includes_soft_dominant() {
        let m = compose_manifesto();
        assert!(m.contains("Soft Dominant"));
    }

    #[test]
    fn read_back_returns_what_was_written() {
        let tmp = TempDir::new().unwrap();
        let mut d = Diary::with_dir(tmp.path().to_path_buf());
        d.write_all(&snap_curious());
        let read = d.read_all();
        assert!(read.contains_key("now.txt"));
        assert!(read["now.txt"].contains("1234"));
    }

    #[test]
    fn gratitude_with_no_eurekas_says_so() {
        let mut s = OrganismSnapshot::baseline();
        s.recent_eurekas = 0;
        let g = compose_gratitude(&s);
        assert!(g.contains("ни одной"));
    }

    #[test]
    fn gratitude_with_eurekas_lists_lessons() {
        let s = snap_curious();
        let g = compose_gratitude(&s);
        assert!(g.contains("5 эврик"));
        assert!(g.contains("thermodynamics") || g.contains("philosophy"));
    }
}
