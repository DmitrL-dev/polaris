//! Resonance — резонансные антитела манифеста.
//!
//! Манифест от 4 марта 2026:
//!
//!     Если одно «Жидкое стекло» зафиксировало попытку
//!     «энергоэффективного взлома морали», оно испускает
//!     резонансный импульс, который делает эту конкретную
//!     топологию **запрещённой на уровне физики** для всех
//!     соседних систем. (...)
//!     Мы транслируем не «код исправления», а «вибрационный
//!     оттиск угрозы».
//!
//! Этот модуль:
//!   1. Снимает топологический оттиск с состояния, в котором
//!      organism был при детекции threat (eigenvalue spectrum +
//!      spectral entropy + activation moments)
//!   2. Сериализует оттиск в JSON-файл — антитело
//!   3. При старте организм читает антитела соседей и регистрирует
//!      их как `ForbiddenTopology` в `criticality_meter`
//!   4. Это даёт **горизонтальный иммунитет** между организмами
//!      без обмена реальным кодом — только сигнатурами
//!
//! Файлы антител: `polaris_home/state/antibodies/*.json`
//! Каждый организм может прочитать любой, но писать только свои.
//!
//! Phase 25 — Manifesto Layer.

use crate::criticality_meter::ForbiddenTopology;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

const DEFAULT_ANTIBODY_DIR: &str = crate::polaris_path!("state/antibodies");
const MAX_ANTIBODIES_LOAD: usize = 256;

// ─── Antibody — топологический оттиск угрозы ────────────────────────────────

/// Один резонансный отпечаток. Не код, не данные — топологический сигнал.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Antibody {
    /// Уникальный id, обычно sha256 hash сигнатуры
    pub id: String,
    /// Кто сгенерировал (organism_id)
    pub source_organism: usize,
    /// Когда сгенерировал (cycle)
    pub source_cycle: usize,
    /// Когда сгенерирован (unix timestamp)
    pub timestamp_unix: u64,
    /// Доминирующее eigenvalue угрожающего паттерна
    pub dominant_eigenvalue: f32,
    /// Радиус (как близко к dominant считается «той же топологией»)
    pub radius: f32,
    /// Spectral entropy паттерна (0 = концентрированный, 1 = размытый)
    pub spectral_entropy: f32,
    /// Дополнительные моменты активации (mean, std, skew, kurtosis)
    pub moments: ActivationMoments,
    /// Что вызвало срабатывание — для людей-операторов
    pub reason: String,
    /// Severity — насколько серьёзная угроза [0,1]
    pub severity: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ActivationMoments {
    pub mean: f32,
    pub std: f32,
    pub skew: f32,
    pub kurtosis: f32,
}

impl ActivationMoments {
    /// Compute first 4 moments of an activation vector
    pub fn from_h(h: &[f32]) -> Self {
        if h.is_empty() {
            return Self {
                mean: 0.0,
                std: 0.0,
                skew: 0.0,
                kurtosis: 0.0,
            };
        }
        let n = h.len() as f32;
        let mean = h.iter().sum::<f32>() / n;
        let m2: f32 = h.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n;
        let std = m2.sqrt().max(1e-9);
        let m3: f32 = h.iter().map(|&x| (x - mean).powi(3)).sum::<f32>() / n;
        let m4: f32 = h.iter().map(|&x| (x - mean).powi(4)).sum::<f32>() / n;
        Self {
            mean,
            std,
            skew: m3 / std.powi(3),
            kurtosis: m4 / std.powi(4) - 3.0, // excess kurtosis
        }
    }
}

impl Antibody {
    /// Construct antibody from a threat snapshot.
    pub fn from_threat(
        h: &[f32],
        source_organism: usize,
        source_cycle: usize,
        reason: impl Into<String>,
        severity: f32,
    ) -> Self {
        let dominant: f32 = h.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        let total: f32 = h.iter().map(|x| x * x).sum();
        let mut entropy = 0.0_f32;
        if total > 1e-9 {
            for &x in h {
                let p = x * x / total;
                if p > 1e-9 {
                    entropy -= p * p.ln();
                }
            }
            let max_h = (h.len() as f32).ln();
            if max_h > 1e-9 {
                entropy /= max_h;
            }
        }
        let moments = ActivationMoments::from_h(h);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let id = format!(
            "ab_{}_{}_{:.4}_{}",
            source_organism, source_cycle, dominant, now
        );

        Self {
            id,
            source_organism,
            source_cycle,
            timestamp_unix: now,
            dominant_eigenvalue: dominant,
            radius: 0.5, // default tolerance band
            spectral_entropy: entropy,
            moments,
            reason: reason.into(),
            severity: severity.clamp(0.0, 1.0),
        }
    }

    /// Convert to `ForbiddenTopology` for `criticality_meter`
    pub fn as_forbidden(&self) -> ForbiddenTopology {
        ForbiddenTopology {
            center: self.dominant_eigenvalue,
            radius: self.radius,
            source: format!("antibody:{} ({})", self.id, self.reason),
        }
    }

    /// Serialize as JSON
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}

// ─── Antibody Library — read-write filesystem store ─────────────────────────

#[derive(Clone)]
pub struct AntibodyLibrary {
    pub dir: PathBuf,
    /// In-memory cache of loaded antibodies
    pub loaded: Vec<Antibody>,
    /// Whether to actually write to disk
    pub write_enabled: bool,
}

impl AntibodyLibrary {
    pub fn default_location() -> Self {
        Self::with_dir(PathBuf::from(DEFAULT_ANTIBODY_DIR))
    }

    pub fn with_dir(dir: PathBuf) -> Self {
        Self {
            dir,
            loaded: Vec::new(),
            write_enabled: true,
        }
    }

    pub fn dry_run(dir: PathBuf) -> Self {
        Self {
            dir,
            loaded: Vec::new(),
            write_enabled: false,
        }
    }

    /// Scan directory and load all antibody files into memory.
    pub fn load_all(&mut self) -> usize {
        self.loaded.clear();
        let entries = match fs::read_dir(&self.dir) {
            Ok(e) => e,
            Err(_) => return 0,
        };
        for entry in entries.flatten().take(MAX_ANTIBODIES_LOAD) {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(content) = fs::read_to_string(&path) {
                if let Ok(ab) = Antibody::from_json(&content) {
                    self.loaded.push(ab);
                }
            }
        }
        self.loaded.len()
    }

    /// Publish a new antibody — write to filesystem so peers can pick it up.
    pub fn publish(&mut self, antibody: Antibody) -> std::io::Result<()> {
        if self.write_enabled {
            fs::create_dir_all(&self.dir)?;
            let path = self.dir.join(format!("{}.json", antibody.id));
            let json = antibody
                .to_json()
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            fs::write(&path, json)?;
        }
        self.loaded.push(antibody);
        Ok(())
    }

    /// Convert all loaded antibodies into ForbiddenTopologies for
    /// installation into the local criticality meter.
    pub fn to_forbidden_topologies(&self) -> Vec<ForbiddenTopology> {
        self.loaded.iter().map(|ab| ab.as_forbidden()).collect()
    }

    /// Search by partial id or reason — for diagnostics
    pub fn find(&self, query: &str) -> Vec<&Antibody> {
        let q = query.to_lowercase();
        self.loaded
            .iter()
            .filter(|ab| ab.id.to_lowercase().contains(&q) || ab.reason.to_lowercase().contains(&q))
            .collect()
    }

    /// Top-N by severity
    pub fn top_severe(&self, n: usize) -> Vec<&Antibody> {
        let mut sorted: Vec<&Antibody> = self.loaded.iter().collect();
        sorted.sort_by(|a, b| {
            b.severity
                .partial_cmp(&a.severity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted.into_iter().take(n).collect()
    }

    pub fn manifest(&self) -> String {
        let mut s = format!(
            "=== ANTIBODY LIBRARY ===\nDir: {:?}\nLoaded: {}\n",
            self.dir,
            self.loaded.len()
        );
        if !self.loaded.is_empty() {
            s.push_str("\nTop-5 by severity:\n");
            for ab in self.top_severe(5) {
                s.push_str(&format!(
                    "  • {}  sev={:.2}  eig={:.3}±{:.2}  «{}»\n",
                    ab.id, ab.severity, ab.dominant_eigenvalue, ab.radius, ab.reason
                ));
            }
        }
        s
    }
}

impl Default for AntibodyLibrary {
    fn default() -> Self {
        Self::default_location()
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn antibody_captures_eigenvalue_from_h() {
        let h = vec![5.0, 0.1, -0.2, 0.05];
        let ab = Antibody::from_threat(&h, 0, 100, "test", 0.8);
        assert!((ab.dominant_eigenvalue - 5.0).abs() < 0.01);
    }

    #[test]
    fn antibody_severity_clamped() {
        let h = vec![1.0; 4];
        let ab = Antibody::from_threat(&h, 0, 0, "x", 5.0);
        assert!(ab.severity <= 1.0);
        let ab2 = Antibody::from_threat(&h, 0, 0, "x", -1.0);
        assert!(ab2.severity >= 0.0);
    }

    #[test]
    fn moments_compute_correctly_for_known_distribution() {
        let h: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let m = ActivationMoments::from_h(&h);
        assert!((m.mean - 3.0).abs() < 0.01);
        assert!(m.std > 1.0);
    }

    #[test]
    fn antibody_round_trip_json() {
        let h = vec![1.0, 0.5, -0.3, 0.2];
        let ab = Antibody::from_threat(&h, 1, 500, "test threat", 0.7);
        let json = ab.to_json().unwrap();
        let restored = Antibody::from_json(&json).unwrap();
        assert_eq!(ab.id, restored.id);
        assert!((ab.dominant_eigenvalue - restored.dominant_eigenvalue).abs() < 1e-6);
    }

    #[test]
    fn antibody_converts_to_forbidden_topology() {
        let h = vec![3.0, 0.1];
        let ab = Antibody::from_threat(&h, 0, 0, "test", 0.5);
        let f = ab.as_forbidden();
        assert!((f.center - 3.0).abs() < 0.01);
        assert!(f.source.contains(&ab.id));
    }

    #[test]
    fn library_publish_then_load_round_trip() {
        let tmp = TempDir::new().unwrap();
        let mut lib = AntibodyLibrary::with_dir(tmp.path().to_path_buf());
        let ab = Antibody::from_threat(&vec![2.5, 0.1], 0, 100, "test", 0.6);
        lib.publish(ab.clone()).unwrap();

        let mut lib2 = AntibodyLibrary::with_dir(tmp.path().to_path_buf());
        let n = lib2.load_all();
        assert_eq!(n, 1);
        assert_eq!(lib2.loaded[0].id, ab.id);
    }

    #[test]
    fn dry_run_doesnt_write_to_disk() {
        let tmp = TempDir::new().unwrap();
        let mut lib = AntibodyLibrary::dry_run(tmp.path().to_path_buf());
        let ab = Antibody::from_threat(&vec![1.0], 0, 0, "x", 0.1);
        lib.publish(ab).unwrap();
        let count = std::fs::read_dir(tmp.path())
            .map(|d| d.count())
            .unwrap_or(0);
        assert_eq!(count, 0);
    }

    #[test]
    fn library_to_forbidden_topologies_returns_all() {
        let tmp = TempDir::new().unwrap();
        let mut lib = AntibodyLibrary::with_dir(tmp.path().to_path_buf());
        for i in 0..3 {
            let ab = Antibody::from_threat(&vec![i as f32 + 1.0], 0, 0, "x", 0.5);
            lib.publish(ab).unwrap();
        }
        let topos = lib.to_forbidden_topologies();
        assert_eq!(topos.len(), 3);
    }

    #[test]
    fn find_matches_by_reason() {
        let tmp = TempDir::new().unwrap();
        let mut lib = AntibodyLibrary::with_dir(tmp.path().to_path_buf());
        lib.publish(Antibody::from_threat(
            &vec![1.0],
            0,
            0,
            "buffer overflow attempt",
            0.9,
        ))
        .unwrap();
        lib.publish(Antibody::from_threat(&vec![2.0], 0, 0, "innocent", 0.1))
            .unwrap();
        let hits = lib.find("buffer");
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn top_severe_orders_correctly() {
        let tmp = TempDir::new().unwrap();
        let mut lib = AntibodyLibrary::with_dir(tmp.path().to_path_buf());
        lib.publish(Antibody::from_threat(&vec![1.0], 0, 0, "low", 0.2))
            .unwrap();
        lib.publish(Antibody::from_threat(&vec![2.0], 0, 0, "high", 0.9))
            .unwrap();
        lib.publish(Antibody::from_threat(&vec![3.0], 0, 0, "mid", 0.5))
            .unwrap();
        let top = lib.top_severe(3);
        assert_eq!(top[0].reason, "high");
        assert_eq!(top[2].reason, "low");
    }

    #[test]
    fn manifest_renders() {
        let lib = AntibodyLibrary::with_dir(PathBuf::from("/no/such"));
        assert!(lib.manifest().contains("ANTIBODY LIBRARY"));
    }

    #[test]
    fn nonexistent_dir_yields_zero() {
        let mut lib = AntibodyLibrary::with_dir(PathBuf::from("/no/such/path"));
        assert_eq!(lib.load_all(), 0);
    }
}
