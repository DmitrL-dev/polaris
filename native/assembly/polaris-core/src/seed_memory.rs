// ─── Seed Memory: Compact Genetic Snapshot (Level 2) ─────────────────────────
//
// Purpose: Fast recovery from cold-start. Instead of loading full state (which
// may be 10-100MB), the seed captures the organism's "strategy DNA" — the
// minimal set of parameters needed to reconstruct competent behavior quickly.
//
// A seed is ~1-5KB vs. full state ~10MB. Recovery from seed reaches 80% of
// original performance within ~10K cycles vs. ~100K cycles from scratch.

use serde::{Deserialize, Serialize};

/// Compact organism strategy snapshot
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SeedMemory {
    /// Schema version for forward compatibility
    pub version: u32,
    /// Timestamp of creation
    pub created_at: u64,
    /// Source organism cycle at snapshot time
    pub source_cycle: usize,

    // ─── Learning State ───────────────────────────────────────────
    /// Current myelin level (0.0 - 1.0)
    pub myelin: f32,
    /// Learning rate at snapshot time
    pub learning_rate: f32,
    /// Total eurekas achieved
    pub eurekas: usize,
    /// Total stagnations encountered
    pub stagnations: usize,

    // ─── Metabolic Fingerprint ────────────────────────────────────
    /// ATP level at snapshot
    pub atp: f32,
    /// ATP maximum
    pub atp_max: f32,
    /// Metabolism efficiency ratio (eurekas / cycles)
    pub efficiency: f32,

    // ─── Cognitive Phase ──────────────────────────────────────────
    /// Current phase: "embryonic", "juvenile", "adolescent", "mature", "elder"
    pub phase: String,
    /// Dominant strategy: "exploration", "exploitation", "consolidation"
    pub strategy: String,
    /// Narrative embedding (compressed to top-8 components)
    pub narrative_seed: Vec<f32>,

    // ─── Prediction Head Digest ───────────────────────────────────
    /// SVD-compressed prediction head (top-k singular values)
    /// This allows partial reconstruction of learned vocabulary mappings
    pub prediction_digest: Vec<f32>,

    // ─── Anti-Loop Parameters ─────────────────────────────────────
    /// Anti-loop threshold that was effective
    pub anti_loop_threshold: f32,
    /// Window size for loop detection
    pub anti_loop_window: usize,

    // ─── Species Memory ───────────────────────────────────────────
    /// Key learnings from this generation (free-text, max 5)
    pub species_notes: Vec<String>,
    /// Wisdom from ContinuityEngine L4 scars (inherited lessons)
    #[serde(default)]
    pub wisdom: Vec<String>,
}

impl SeedMemory {
    /// Create a seed from a live organism
    pub fn from_organism(org: &crate::lifecycle::Organism) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        // Determine cognitive phase based on myelin
        let myelin = org.cell.myelin_level();
        let phase = if myelin < 0.005 {
            "embryonic"
        } else if myelin < 0.02 {
            "juvenile"
        } else if myelin < 0.1 {
            "adolescent"
        } else if myelin < 0.5 {
            "mature"
        } else {
            "elder"
        };

        // Determine dominant strategy
        let efficiency = if org.cycle > 0 {
            org.total_eurekas as f32 / org.cycle as f32
        } else {
            0.0
        };
        let strategy = if efficiency > 0.01 {
            "exploitation" // High eureka rate — exploiting known patterns
        } else if org.total_stagnations as f32 > org.cycle as f32 * 0.3 {
            "consolidation" // Many stagnations — consolidating
        } else {
            "exploration" // Default — still exploring
        };

        // Narrative seed: top-8 components of narrative embedding
        let narr = org.narrative_embedding();
        let narrative_seed: Vec<f32> = narr.iter().take(8).cloned().collect();

        SeedMemory {
            version: 1,
            created_at: now,
            source_cycle: org.cycle,
            myelin,
            learning_rate: org.cell.learning_rate,
            eurekas: org.total_eurekas,
            stagnations: org.total_stagnations,
            atp: org.metabolism.atp,
            atp_max: org.metabolism.atp_max,
            efficiency,
            phase: phase.to_string(),
            strategy: strategy.to_string(),
            narrative_seed,
            prediction_digest: Vec::new(), // TODO: SVD compression
            anti_loop_threshold: 0.85,
            anti_loop_window: 50,
            species_notes: Vec::new(),
            wisdom: org.continuity.export_seed_wisdom(10),
        }
    }

    /// Save seed to disk
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

        // Atomic write
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &json)?;
        std::fs::rename(&tmp, path)?;

        eprintln!(
            "[SEED] Saved seed memory: {} bytes, phase={}, myelin={:.4}, cycle={}",
            json.len(),
            self.phase,
            self.myelin,
            self.source_cycle
        );
        Ok(())
    }

    /// Load seed from disk
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let json = std::fs::read_to_string(path)?;
        let seed: SeedMemory = serde_json::from_str(&json)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        eprintln!(
            "[SEED] Loaded seed: v={}, phase={}, myelin={:.4}, from cycle {}",
            seed.version, seed.phase, seed.myelin, seed.source_cycle
        );
        Ok(seed)
    }

    /// Apply seed parameters to accelerate a fresh organism's learning
    pub fn apply_to(&self, org: &mut crate::lifecycle::Organism) {
        // Transfer learning rate (don't start from scratch)
        org.cell.learning_rate = self.learning_rate;

        // Warm-start myelin (give credit for prior learning)
        // Apply 50% of parent's myelin as starting point
        let warm_myelin = self.myelin * 0.5;
        org.cell.warm_start_myelin(warm_myelin);

        eprintln!(
            "[SEED] Applied to organism: lr={:.6}, warm_myelin={:.4}, strategy={}",
            self.learning_rate, warm_myelin, self.strategy
        );

        // Apply inherited wisdom as scars
        if !self.wisdom.is_empty() {
            use crate::continuity_engine::ScarSeverity;
            for lesson in &self.wisdom {
                org.continuity.scar(
                    lesson,
                    "inherited from parent seed",
                    ScarSeverity::Major,
                    0,
                    None,
                    None,
                    false,
                );
            }
            eprintln!(
                "[SEED] Inherited {} wisdom scars from parent",
                self.wisdom.len()
            );
        }
    }

    /// Size in bytes (for monitoring)
    pub fn size_bytes(&self) -> usize {
        serde_json::to_string(self).map(|s| s.len()).unwrap_or(0)
    }
}

/// Default seed directory
pub fn seed_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(crate::polaris_path!("state/seeds"))
}

/// Save current organism's seed alongside snapshots
pub fn save_seed(org: &crate::lifecycle::Organism) -> std::io::Result<()> {
    let dir = seed_dir();
    std::fs::create_dir_all(&dir)?;

    let seed = SeedMemory::from_organism(org);
    let filename = format!("seed_cycle_{}.json", org.cycle);
    let path = dir.join(&filename);
    seed.save(&path)?;

    // Also save as "latest" for quick recovery
    let latest = dir.join("seed_latest.json");
    seed.save(&latest)?;

    Ok(())
}

/// Load the most recent seed for recovery
pub fn load_latest_seed() -> std::io::Result<SeedMemory> {
    let path = seed_dir().join("seed_latest.json");
    SeedMemory::load(&path)
}
