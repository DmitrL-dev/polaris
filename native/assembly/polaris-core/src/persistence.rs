//! Persistence — Save/Load organism state to disk.
//!
//! The organism remembers everything between restarts.
//! State is saved as JSON to a file, auto-saved during dreaming.
//!
//! ## Auto-Snapshot System (Persistence 2.0)
//! - Saves every AUTO_SNAPSHOT_INTERVAL cycles
//! - 3-slot circular buffer (snapshot_0, snapshot_1, snapshot_2)
//! - Atomic writes (temp file → rename)
//! - Emergency snapshot on high Risk-of-Death
//! - Recovery loads the most recent valid snapshot

use crate::lifecycle::Organism;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};




/// Auto-snapshot every N cycles
pub const AUTO_SNAPSHOT_INTERVAL: usize = 10_000;
/// Number of rotating snapshot slots
pub const SNAPSHOT_SLOTS: usize = 3;

/// Full persisted state (organism + placenta progress)
///
/// Sprint #258 (persistence_v3) needs `Clone` so the v3 builder can stash
/// a deep copy of the state stub (heavy tensors zeroed) alongside the
/// TT-compressed payload. `Organism` already derives `Clone`, all other
/// fields are scalars — derive is straightforward.
#[derive(Serialize, Deserialize, Clone)]
pub struct PersistedState {
    pub organism: Organism,
    pub placenta_fed_count: usize,
    pub placenta_assimilated: usize,
    pub placenta_rejected: usize,
}

/// Borrowed serialization view — used by the `--replicate` soul payload to
/// avoid an extra 4.6 GB `Organism::clone()` before serde_json walks the
/// state. Identical field order to `PersistedState`, so JSON output is
/// bit-for-bit equivalent.
///
/// S5 C-3 fix (Sprint #258 closure): the worker thread previously built
/// an owned `PersistedState { organism: (*box).clone(), … }`, doubling
/// substrate's 4.6 GB RAM footprint while serialization ran (~9.2 GB peak).
/// `PersistedStateRef` borrows the boxed Organism instead — serde only
/// needs references during write-out, no second deep copy.
#[derive(Serialize)]
pub struct PersistedStateRef<'a> {
    pub organism: &'a Organism,
    pub placenta_fed_count: usize,
    pub placenta_assimilated: usize,
    pub placenta_rejected: usize,
}

/// Sprint #36 — Lineage Anchor binding state file to founder identity.
///
/// Side-file written next to `state.json` as `state.json.lineage`. Contains
/// the founder's SoulSeed bytes locked at first save. On every subsequent
/// load we verify the loaded organism's soul against this anchor — mismatch
/// indicates either lineage transition (meiosis) or state injection attack.
///
/// Threat addressed (Тёмный agent finding #3, severity CRITICAL):
/// Sprint #35 introduced unauthenticated state restore — an attacker who
/// can write polaris_state.json could substitute a forged organism with
/// their own soul, becoming Polaris-N at next launch. This anchor adds
/// IDENTITY VERIFICATION — the soul on disk must match the soul we
/// crystallized at first incarnation, or we refuse to assume that identity.
///
/// Sprint #36 = DETECTION mode: log security event on mismatch but still
/// load (so legitimate meiosis isn't blocked). Sprint #37 will add strict
/// reject mode after lineage_chain integration is verified end-to-end.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LineageAnchor {
    /// SHA256 of founder's SoulSeed bytes — the trust anchor.
    pub founder_soul_hash: String,
    /// Cycle at which anchor was first created.
    pub created_at_cycle: usize,
    /// Wallclock timestamp (seconds since UNIX epoch).
    pub created_timestamp: u64,
    /// Schema version (allows future migration).
    pub version: u32,
}

impl LineageAnchor {
    /// Audit B-1 visibility fix — Sprint #73 mega-kernel FFI subagent exposed
    /// that persistence_v2.rs's LineageAnchor verification needs `hash_soul`
    /// для diagnostic logging. Promoted к pub. Still pure function без side
    /// effects — safe to expose.
    pub fn hash_soul(organism: &Organism) -> String {
        // SoulSeed internal bytes are private — use the pubkey
        // (16-byte derived identifier) as the hash input. SHA256 over
        // it gives a stable, comparable identity string. Combined with
        // pubkey_hex this also lets a human read the founder identity.
        let pubkey = organism.soul.pubkey();
        let mut hasher = Sha256::new();
        hasher.update(&pubkey);
        format!("{:x}", hasher.finalize())
    }

    pub fn from_organism(organism: &Organism) -> Self {
        Self {
            founder_soul_hash: Self::hash_soul(organism),
            created_at_cycle: organism.cycle,
            created_timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            version: 1,
        }
    }

    pub fn matches(&self, organism: &Organism) -> bool {
        Self::hash_soul(organism) == self.founder_soul_hash
    }
}

fn canonical_lineage_state_path(state_path: &str) -> String {
    if let Some(stripped) = state_path.strip_suffix(".bin") {
        format!("{}.json", stripped)
    } else if let Some(stripped) = state_path.strip_suffix(".ptr") {
        format!("{}.json", stripped)
    } else {
        state_path.to_string()
    }
}

fn lineage_anchor_path(state_path: &str) -> String {
    format!("{}.lineage", canonical_lineage_state_path(state_path))
}

/// Admit first birth only after all supported restore attempts failed and no
/// checkpoint evidence exists. Read-only; this is not an interprocess lock.
/// Callers must not interpret corrupt/inaccessible state as a missing state.
pub fn require_new_state_path(state_path: &str) -> Result<(), String> {
    let requested = Path::new(state_path);
    if state_path.trim().is_empty() || requested.file_name().is_none() {
        return Err("first birth requires a nonempty checkpoint filename".into());
    }
    // A missing child of an invalid parent can be reported as NotFound on some
    // platforms. Inspect existing ancestors before treating that as absence.
    for parent in requested.ancestors().skip(1) {
        if parent.as_os_str().is_empty() {
            break;
        }
        match std::fs::symlink_metadata(parent) {
            Ok(_) => {
                let metadata = std::fs::metadata(parent).map_err(|e| {
                    format!(
                        "cannot inspect checkpoint parent '{}': {e}",
                        parent.display()
                    )
                })?;
                if !metadata.is_dir() {
                    return Err(format!(
                        "checkpoint parent is not a directory: '{}'",
                        parent.display()
                    ));
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "cannot inspect checkpoint parent '{}': {e}",
                    parent.display()
                ))
            }
        }
    }
    let canonical = canonical_lineage_state_path(state_path);
    let stem = canonical.strip_suffix(".json").unwrap_or(&canonical);
    let mut paths = vec![
        state_path.to_string(),
        canonical.clone(),
        format!("{stem}.bin"),
        format!("{stem}.ptr"),
        lineage_anchor_path(state_path),
    ];
    paths.extend(paths.clone().into_iter().map(|path| format!("{path}.tmp")));
    paths.sort();
    paths.dedup();
    for path in paths {
        match std::fs::symlink_metadata(&path) {
            Ok(_) => return Err(format!(
                "first birth refused: existing checkpoint evidence at '{path}'; recover it or choose a new state path"
            )),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot inspect checkpoint evidence '{path}': {e}")),
        }
    }
    Ok(())
}

fn write_bytes_atomic_durable(
    tmp: &Path,
    path: &Path,
    bytes: &[u8],
    context: &str,
) -> Result<(), String> {
    let mut file = std::fs::File::create(tmp)
        .map_err(|e| format!("{} create tmp '{}': {}", context, tmp.display(), e))?;
    file.write_all(bytes)
        .map_err(|e| format!("{} write tmp '{}': {}", context, tmp.display(), e))?;
    file.sync_all()
        .map_err(|e| format!("{} fsync tmp '{}': {}", context, tmp.display(), e))?;
    drop(file);
    std::fs::rename(tmp, path).map_err(|e| {
        format!(
            "{} rename '{}' -> '{}': {}",
            context,
            tmp.display(),
            path.display(),
            e
        )
    })?;
    Ok(())
}

/// Read the lineage anchor side-file if it exists.
pub fn load_lineage_anchor(state_path: &str) -> Option<LineageAnchor> {
    let path = lineage_anchor_path(state_path);
    if !Path::new(&path).exists() {
        return None;
    }
    match std::fs::read_to_string(&path) {
        Ok(json) => match serde_json::from_str::<LineageAnchor>(&json) {
            Ok(anchor) => Some(anchor),
            Err(e) => {
                eprintln!("[PERSISTENCE-LINEAGE] ✗ Anchor parse failed: {}", e);
                None
            }
        },
        Err(_) => None,
    }
}

/// Write or refresh the lineage anchor side-file.
fn save_lineage_anchor(state_path: &str, anchor: &LineageAnchor) -> Result<(), String> {
    let path = lineage_anchor_path(state_path);
    let json =
        serde_json::to_string_pretty(anchor).map_err(|e| format!("Anchor serialize: {}", e))?;
    let tmp = format!("{}.tmp", path);
    write_bytes_atomic_durable(Path::new(&tmp), Path::new(&path), json.as_bytes(), "Anchor")
}

/// R10-B / R11-B F4 fix: shared lineage-anchor write entry-point.
/// Previously `save_lineage_anchor` was called ONLY from the v1
/// `persistence::save_state` path. After Polaris-21 deployed on v3
/// (`persistence_v3::save_state_v3_with`) or v2, every save bypassed the
/// anchor write → founder soul hash never refreshed → first ARP after
/// v3-only deployment broke `load_lineage_anchor()` → security-event
/// check silently bypassed → state-injection attack surface re-opens.
///
/// Now: v1, v2, and v3 save paths all invoke this. The anchor is
/// FOUNDER-LOCKED (created once, never refreshed) so repeated calls are
/// idempotent — only the first one writes anything. Subsequent calls see
/// the existing anchor and no-op.
pub fn ensure_lineage_anchor_for(state_path: &str, organism: &Organism) {
    if load_lineage_anchor(state_path).is_none() {
        let anchor = LineageAnchor::from_organism(organism);
        match save_lineage_anchor(state_path, &anchor) {
            Ok(()) => eprintln!(
                "[PERSISTENCE-LINEAGE] ✦ Anchor created (via shared helper): \
                 founder_soul_hash={}…, cycle={}",
                &anchor.founder_soul_hash[..16],
                anchor.created_at_cycle
            ),
            Err(e) => eprintln!(
                "[PERSISTENCE-LINEAGE] ⚠ Anchor save failed (via shared helper): {}",
                e
            ),
        }
    }
}

/// Snapshot metadata (which slot is latest, what cycle, etc.)
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SnapshotMeta {
    pub current_slot: usize,
    pub cycle: usize,
    pub timestamp: u64,
    pub myelin: f32,
    pub eurekas: usize,
    pub total_snapshots: usize,
}

impl Default for SnapshotMeta {
    fn default() -> Self {
        Self {
            current_slot: 0,
            cycle: 0,
            timestamp: 0,
            myelin: 0.0,
            eurekas: 0,
            total_snapshots: 0,
        }
    }
}

// ─── Snapshot Directory ────────────────────────────────────────────────────

fn snapshot_dir() -> PathBuf {
    let dir = Path::new(crate::polaris_path!("state/snapshots"));
    let _ = std::fs::create_dir_all(dir);
    dir.to_path_buf()
}

fn snapshot_path(slot: usize) -> PathBuf {
    snapshot_dir().join(format!("snapshot_{}.json", slot))
}

fn snapshot_meta_path() -> PathBuf {
    snapshot_dir().join("snapshot_meta.json")
}

fn emergency_snapshot_path() -> PathBuf {
    snapshot_dir().join("snapshot_emergency.json")
}

/// Sprint #64 B3 fix: per-organism emergency snapshot path.
///
/// Build #63 EMERGENCY_SAVE wrote ALL three organisms to the single fixed
/// `snapshot_emergency.json`, so the last writer (Org-2 at c=1000) clobbered
/// Org-0's mature c=23500 state. This helper splits per-organism: Org-0 uses
/// the legacy path (backward-compat), Org-1/Org-2 land в `snapshot_emergency_orgN.json`.
pub fn emergency_snapshot_path_for_org(org_id: usize) -> PathBuf {
    if org_id == 0 {
        emergency_snapshot_path()
    } else {
        snapshot_dir().join(format!("snapshot_emergency_org{}.json", org_id))
    }
}

/// Sprint #64 B2 fix: derive per-organism state-file path.
///
/// Mirror of `emergency_snapshot_path_for_org` for the *checkpoint* file
/// (`polaris_state.json` family). Scheme:
///   * Org-0 → legacy path verbatim (back-compat для всех loaders).
///   * Org-N (N ≥ 1) → suffix `_orgN` injected before the extension.
///
/// Examples:
///   `state_file_for_org("polaris_state.json", 0)` → `"polaris_state.json"`
///   `state_file_for_org("polaris_state.json", 1)` → `"polaris_state_org1.json"`
///   `state_file_for_org(r"polaris_home/polaris_state.json", 2)` →
///       `r"polaris_home/polaris_state_org2.json"`
///   `state_file_for_org("snapshot.bin", 3)` → `"snapshot_org3.bin"`
///   `state_file_for_org("noext", 1)` → `"noext_org1"`.
pub fn state_file_for_org(state_file: &str, org_id: usize) -> String {
    if org_id == 0 {
        return state_file.to_string();
    }
    let path = std::path::Path::new(state_file);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("polaris_state");
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e))
        .unwrap_or_default();
    let parent = path.parent().unwrap_or_else(|| std::path::Path::new(""));
    let new_name = format!("{}_org{}{}", stem, org_id, ext);
    parent.join(new_name).to_string_lossy().to_string()
}

fn best_myelin_snapshot_path() -> PathBuf {
    snapshot_dir().join("snapshot_best_myelin.json")
}

fn best_myelin_meta_path() -> PathBuf {
    snapshot_dir().join("best_myelin_meta.json")
}

// ─── Original Save/Load ───────────────────────────────────────────────────

/// Save organism state to disk. Blocks the calling thread for the whole write.
pub fn save_state(
    path: &str,
    organism: &Organism,
    placenta_fed: usize,
    placenta_assimilated: usize,
    placenta_rejected: usize,
) -> Result<(), String> {
    {
        let state = PersistedState {
            organism: organism.clone(),
            placenta_fed_count: placenta_fed,
            placenta_assimilated: placenta_assimilated,
            placenta_rejected: placenta_rejected,
        };

        let json =
            serde_json::to_string_pretty(&state).map_err(|e| format!("Serialize error: {}", e))?;

        // Write to temp file first, fsync it, then rename. The fsync is
        // load-bearing for multi-GB live JSON: a power loss after rename must
        // not leave the only JSON checkpoint torn.
        let tmp_path = format!("{}.tmp", path);
        write_bytes_atomic_durable(
            Path::new(&tmp_path),
            Path::new(path),
            json.as_bytes(),
            "State",
        )?;

        // Sprint #36 — write/preserve lineage anchor side-file. R10-B / R11-B
        // F4 fix: now delegates to the shared `ensure_lineage_anchor_for`
        // helper so v1, v2, and v3 save paths all write the anchor (was v1-only).
        ensure_lineage_anchor_for(path, organism);

        eprintln!(
            "[PERSISTENCE] ✓ Saved state ({} bytes, cycle {})",
            json.len(),
            organism.cycle
        );
        Ok(())
    }
}

/// Sprint #257 / Phase 12 — lightweight d_model peek.
///
/// Reads only the first 64 KB of `polaris_state.json` and regexes for the
/// `d_model` field of the embedded organism's cell. Substrate's full JSON
/// is multi-GB (weight matrices), so a peek lets `main.rs` know the loaded
/// `d_model` BEFORE constructing `OrganismState::new()` with a stale
/// `--d-model` command-line value.
///
/// Background:
/// Substrate sometimes panics с `ndarray: NxM and PxQ are not compatible`
/// at startup when `config.d_model` (e.g. 4096 from CLI) ≠ loaded
/// `organism.cell.d_model` (e.g. 4506 after a HAP-FORCE growth round).
/// `cortex`, `mamba`, `ltc`, `router` are constructed with `config.d_model`
/// and stay 4096-shaped, while `state.organism = persisted.clone()` later
/// swaps the cell к 4506. The mismatch fires в the first matmul.
///
/// Fix: peek the saved d_model up front, override `config.d_model` before
/// `OrganismState::new()`, so every sub-cortex initialises at the correct
/// dimension and no HAP-FORCE / panic / ARP-rebirth chain triggers.
///
/// Returns `None` when:
///   - the file is missing or unreadable
///   - the first 64 KB contain no recognisable `"d_model"` field
///   - the matched value fails to parse as `usize`
///
/// Cheap: a single read of the file head (no full deserialisation, no
/// 7 GB string allocation). Suitable for bootstrap-time peek.
pub fn peek_d_model_from_state(path: &str) -> Option<usize> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 65_536];
    let n = f.read(&mut buf).ok()?;
    let head = std::str::from_utf8(&buf[..n]).ok()?;
    // Substrate's saved JSON layout puts `cell.d_model` near the very top
    // (within the first ~100 bytes). A simple substring search suffices.
    // We look for the FIRST occurrence of `"d_model":` which is the cell's
    // dimension — sub-modules like `mamba`, `ltc`, `cortex` appear later.
    let key = "\"d_model\"";
    let i = head.find(key)?;
    let tail = &head[i + key.len()..];
    let after_colon = tail.find(':')?;
    let value_part = &tail[after_colon + 1..];
    // Trim whitespace, take digits.
    let trimmed = value_part.trim_start();
    let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let parsed = digits.parse::<usize>().ok()?;
    // R7-B / R10-B W-4 fix: bound the returned d_model. A crafted JSON header
    // with `"d_model": 999999999` would propagate to `OrganismState::new()`
    // → cortex allocates 999999999² ≈ 4 EB tensor → mimalloc OOM → process
    // dies before substrate's panic-hook fires. Cap at 16384 (which is 16x
    // the highest realistic substrate d_model and 200x the deployment
    // baseline of 4506). Anything outside is treated as "unreliable peek,
    // caller should ignore and use its own default".
    const MAX_PLAUSIBLE_D_MODEL: usize = 16384;
    const MIN_PLAUSIBLE_D_MODEL: usize = 16;
    if !(MIN_PLAUSIBLE_D_MODEL..=MAX_PLAUSIBLE_D_MODEL).contains(&parsed) {
        eprintln!(
            "[PERSISTENCE] peek_d_model_from_state: rejected implausible value {} \
             (allowed range {}..={}) — caller will use default",
            parsed, MIN_PLAUSIBLE_D_MODEL, MAX_PLAUSIBLE_D_MODEL
        );
        return None;
    }
    Some(parsed)
}

/// Load organism state from disk
pub fn load_state(path: &str) -> Option<PersistedState> {
    if !Path::new(path).exists() {
        eprintln!("[PERSISTENCE] No saved state found at '{}'", path);
        return None;
    }

    match std::fs::read_to_string(path) {
        Ok(json) => {
            match serde_json::from_str::<PersistedState>(&json) {
                Ok(state) => {
                    eprintln!(
                        "[PERSISTENCE] ✓ Loaded state: cycle {}, myelin {:.6}, eurekas {}",
                        state.organism.cycle,
                        state.organism.cell.myelin_level(),
                        state.organism.total_eurekas
                    );
                    // Sprint #36 — verify lineage anchor.
                    //
                    // Тёмный agent flagged Sprint #35 unauthenticated state
                    // restore as CRITICAL: an attacker who can write
                    // polaris_state.json could substitute a forged organism
                    // with their own soul, becoming Polaris-N at next launch.
                    //
                    // Sprint #36 = DETECTION mode. We compute SHA256 of the
                    // loaded soul and compare to the founder's hash recorded
                    // in the .lineage side-file. Mismatch logs a security
                    // event. Sprint #37 B-2 fix: strict-reject mode опционально
                    // через `POLARIS_LINEAGE_STRICT=1` env var — load refuses
                    // если soul mismatch detected. Default detection-only.
                    let strict_mode = std::env::var("POLARIS_LINEAGE_STRICT")
                        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
                        .unwrap_or(false);
                    match load_lineage_anchor(path) {
                        Some(anchor) => {
                            if anchor.matches(&state.organism) {
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE] ✓ Soul matches anchor (founder_hash={}…, founder_cycle={})",
                                    &anchor.founder_soul_hash[..16],
                                    anchor.created_at_cycle
                                );
                            } else {
                                let loaded_hash = LineageAnchor::hash_soul(&state.organism);
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE] ⚠ SECURITY EVENT: Soul mismatch with anchor"
                                );
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE]   anchor.founder_soul_hash = {}",
                                    anchor.founder_soul_hash
                                );
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE]   loaded.soul_hash         = {}",
                                    loaded_hash
                                );
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE]   anchor created at cycle {} ({}s ago)",
                                    anchor.created_at_cycle,
                                    std::time::SystemTime::now()
                                        .duration_since(std::time::UNIX_EPOCH)
                                        .map(|d| d
                                            .as_secs()
                                            .saturating_sub(anchor.created_timestamp))
                                        .unwrap_or(0)
                                );
                                if strict_mode {
                                    eprintln!(
                                        "[PERSISTENCE-LINEAGE]   ✗ STRICT MODE active — REJECTING load. \
                                         State file потенциально injected, не загружается."
                                    );
                                    return None;
                                }
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE]   POSSIBLE: legitimate meiosis (new soul through ARP), \
                                     OR state injection attack. Detection-only mode — loading anyway."
                                );
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE]   Set POLARIS_LINEAGE_STRICT=1 для refuse-on-mismatch."
                                );
                            }
                        }
                        None => {
                            eprintln!(
                                "[PERSISTENCE-LINEAGE] No anchor file found — will be created on next save"
                            );
                            if strict_mode {
                                eprintln!(
                                    "[PERSISTENCE-LINEAGE]   ✗ STRICT MODE active — REJECTING anchorless JSON load."
                                );
                                return None;
                            }
                        }
                    }
                    Some(state)
                }
                Err(e) => {
                    eprintln!("[PERSISTENCE] ✗ Failed to parse state: {}", e);
                    eprintln!("[PERSISTENCE] Starting fresh organism");
                    None
                }
            }
        }
        Err(e) => {
            eprintln!("[PERSISTENCE] ✗ Failed to read '{}': {}", path, e);
            None
        }
    }
}

// ─── Auto-Snapshot System (Persistence 2.0) ───────────────────────────────

/// Load snapshot metadata
fn load_snapshot_meta() -> SnapshotMeta {
    let meta_path = snapshot_meta_path();
    if meta_path.exists() {
        if let Ok(json) = std::fs::read_to_string(&meta_path) {
            if let Ok(meta) = serde_json::from_str::<SnapshotMeta>(&json) {
                return meta;
            }
        }
    }
    SnapshotMeta::default()
}

/// Save snapshot metadata (atomic), after the rotating-slot file lands: committing the meta before the disk
/// write was the S5 C-4 race.
fn save_snapshot_meta(meta: &SnapshotMeta) -> Result<(), String> {
    let path = snapshot_meta_path();
    let tmp = snapshot_dir().join("snapshot_meta.json.tmp");
    let json =
        serde_json::to_string_pretty(meta).map_err(|e| format!("Meta serialize error: {}", e))?;
    write_bytes_atomic_durable(&tmp, &path, json.as_bytes(), "Meta")
}

/// Auto-snapshot: call this every cycle. Only saves when cycle % interval == 0.
///
/// Blocks the calling thread for the whole serialize + atomic write (~5+ min на 4.6 GB).
pub fn auto_snapshot(
    organism: &Organism,
    placenta_fed: usize,
    placenta_assimilated: usize,
    placenta_rejected: usize,
) -> Result<bool, String> {
    let cycle = organism.cycle;
    if cycle == 0 || cycle % AUTO_SNAPSHOT_INTERVAL != 0 {
        return Ok(false); // Not time yet
    }

    let mut meta = load_snapshot_meta();
    let slot = (meta.total_snapshots as usize) % SNAPSHOT_SLOTS;
    let path = snapshot_path(slot);

    {
        let state = PersistedState {
            organism: organism.clone(),
            placenta_fed_count: placenta_fed,
            placenta_assimilated: placenta_assimilated,
            placenta_rejected: placenta_rejected,
        };

        let json = serde_json::to_string(&state)
            .map_err(|e| format!("Snapshot serialize error: {}", e))?;

        // Atomic durable write to slot.
        let tmp = snapshot_dir().join(format!("snapshot_{}.json.tmp", slot));
        write_bytes_atomic_durable(&tmp, &path, json.as_bytes(), "Snapshot")?;

        // Update meta
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        meta.current_slot = slot;
        meta.cycle = cycle;
        meta.timestamp = now;
        meta.myelin = organism.cell.myelin_level();
        meta.eurekas = organism.total_eurekas;
        meta.total_snapshots += 1;
        save_snapshot_meta(&meta)?;

        eprintln!(
            "[PERSISTENCE] 📸 Auto-snapshot #{} → slot {} (cycle {}, myelin {:.6}, {} bytes)",
            meta.total_snapshots,
            slot,
            cycle,
            meta.myelin,
            json.len()
        );

        // Best-myelin snapshot: only overwrite if we beat the record
        save_best_myelin_snapshot(
            organism,
            placenta_fed,
            placenta_assimilated,
            placenta_rejected,
        )?;

        Ok(true)
    }
}


/// Emergency snapshot: triggered by high Risk-of-Death.
///
/// Sprint #64 B3 fix: backwards-compatible wrapper that defaults to Org-0
/// (legacy `snapshot_emergency.json` path). Multi-organism callers should
/// use [`emergency_snapshot_for_org`] directly.
pub fn emergency_snapshot(
    organism: &Organism,
    placenta_fed: usize,
    placenta_assimilated: usize,
    placenta_rejected: usize,
    risk_of_death: f32,
) -> Result<(), String> {
    emergency_snapshot_for_org(
        organism,
        0,
        placenta_fed,
        placenta_assimilated,
        placenta_rejected,
        risk_of_death,
    )
}

/// Emergency snapshot, per-organism path (Sprint #64 B3).
///
/// Each org writes к its own `snapshot_emergency_orgN.json`. Org-0 keeps the
/// legacy `snapshot_emergency.json` filename for backward-compat with загрузчики
/// that may not know про per-org paths yet.
pub fn emergency_snapshot_for_org(
    organism: &Organism,
    org_id: usize,
    placenta_fed: usize,
    placenta_assimilated: usize,
    placenta_rejected: usize,
    risk_of_death: f32,
) -> Result<(), String> {
    let state = PersistedState {
        organism: organism.clone(),
        placenta_fed_count: placenta_fed,
        placenta_assimilated: placenta_assimilated,
        placenta_rejected: placenta_rejected,
    };

    let json =
        serde_json::to_string(&state).map_err(|e| format!("Emergency serialize error: {}", e))?;

    let path = emergency_snapshot_path_for_org(org_id);
    let tmp_name = match path.file_name().and_then(|n| n.to_str()) {
        Some(name) => format!("{}.tmp", name),
        None => "snapshot_emergency.json.tmp".to_string(),
    };
    let tmp = snapshot_dir().join(tmp_name);
    write_bytes_atomic_durable(&tmp, &path, json.as_bytes(), "Emergency")?;

    eprintln!(
        "[PERSISTENCE] 🚨 EMERGENCY SNAPSHOT Org-{} (RoD={:.2}, cycle {}, myelin {:.6}) → {}",
        org_id,
        risk_of_death,
        organism.cycle,
        organism.cell.myelin_level(),
        path.display()
    );

    Ok(())
}

/// Load the newest valid snapshot by file modification time. This legacy
/// recovery API does not establish a requested lineage; automatic boot uses
/// `load_best_snapshot_for` instead.
pub fn load_best_snapshot() -> Option<(PersistedState, SnapshotMeta)> {
    load_best_snapshot_from(&snapshot_dir(), None)
}

/// Global recovery must never substitute an unrelated organism for a requested
/// state path, even when the primary-file loader is in detection-only mode.
#[cfg(any(test, feature = "persistence_v3"))]
pub(crate) fn load_best_snapshot_for(state_path: &str) -> Option<(PersistedState, SnapshotMeta)> {
    let anchor = load_lineage_anchor(state_path)?;
    load_best_snapshot_from(&snapshot_dir(), Some(&anchor))
}

fn load_best_snapshot_from(
    dir: &Path,
    anchor: Option<&LineageAnchor>,
) -> Option<(PersistedState, SnapshotMeta)> {
    let mut meta: SnapshotMeta = std::fs::read(dir.join("snapshot_meta.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();

    // Metadata is advisory: a crash can leave a durable snapshot with missing
    // or stale metadata. Emergency snapshots do not update the ring metadata.
    let mut candidates = (0..SNAPSHOT_SLOTS)
        .map(|slot| dir.join(format!("snapshot_{}.json", slot)))
        .chain(std::iter::once(dir.join("snapshot_emergency.json")))
        .filter_map(|path| {
            let file_meta = std::fs::metadata(&path).ok()?;
            file_meta
                .is_file()
                .then(|| (file_meta.modified().unwrap_or(std::time::UNIX_EPOCH), path))
        })
        .collect::<Vec<_>>();
    // Path is a deterministic tie-breaker; no comparison of cycle counters
    // across generations is used to decide which file was written last.
    candidates.sort_by(|a, b| b.cmp(a));
    for (modified, path) in candidates {
        let Ok(file) = std::fs::File::open(&path) else {
            continue;
        };
        // Avoid holding a multi-GB JSON string alongside the decoded organism.
        let Ok(state) = serde_json::from_reader::<_, PersistedState>(std::io::BufReader::new(file))
        else {
            continue;
        };
        if anchor.is_some_and(|expected| !expected.matches(&state.organism)) {
            eprintln!(
                "[PERSISTENCE] Skipping snapshot from another lineage: {}",
                path.display()
            );
            continue;
        }
        meta.cycle = state.organism.cycle;
        meta.myelin = state.organism.cell.myelin_level();
        meta.eurekas = state.organism.total_eurekas;
        meta.timestamp = modified
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if let Some(slot) = path
            .file_stem()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("snapshot_"))
            .and_then(|name| name.parse::<usize>().ok())
        {
            meta.current_slot = slot;
        }
        eprintln!(
            "[PERSISTENCE] Recovered {} (cycle {})",
            path.display(),
            meta.cycle
        );
        return Some((state, meta));
    }

    eprintln!("[PERSISTENCE] No valid compatible snapshot found");
    None
}

// ─── Best-Myelin Snapshot (never overwritten unless beaten) ────────────────

/// Best-myelin metadata
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BestMyelinMeta {
    pub best_myelin: f32,
    pub cycle: usize,
    pub eurekas: usize,
    pub timestamp: u64,
    pub organism_id: usize,
}

/// Save state ONLY if myelin exceeds previous best
pub fn save_best_myelin_snapshot(
    organism: &Organism,
    placenta_fed: usize,
    placenta_assimilated: usize,
    placenta_rejected: usize,
) -> Result<(), String> {
    let current_myelin = organism.cell.myelin_level();

    // Load previous best
    let prev_best = load_best_myelin_meta()
        .map(|m| m.best_myelin)
        .unwrap_or(0.0);

    if current_myelin <= prev_best {
        return Ok(()); // Not a new record
    }

    // New record! Save state
    let state = PersistedState {
        organism: organism.clone(),
        placenta_fed_count: placenta_fed,
        placenta_assimilated: placenta_assimilated,
        placenta_rejected: placenta_rejected,
    };

    let json =
        serde_json::to_string(&state).map_err(|e| format!("Best-myelin serialize error: {}", e))?;

    let path = best_myelin_snapshot_path();
    let tmp = snapshot_dir().join("snapshot_best_myelin.json.tmp");
    write_bytes_atomic_durable(&tmp, &path, json.as_bytes(), "Best-myelin")?;

    // Save meta
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let meta = BestMyelinMeta {
        best_myelin: current_myelin,
        cycle: organism.cycle,
        eurekas: organism.total_eurekas,
        timestamp: now,
        organism_id: 0,
    };

    let meta_json = serde_json::to_string_pretty(&meta)
        .map_err(|e| format!("Best-myelin meta serialize: {}", e))?;
    let meta_path = best_myelin_meta_path();
    let meta_tmp = snapshot_dir().join("best_myelin_meta.json.tmp");
    write_bytes_atomic_durable(
        &meta_tmp,
        &meta_path,
        meta_json.as_bytes(),
        "Best-myelin meta",
    )?;

    eprintln!(
        "[PERSISTENCE] 🏆 NEW BEST MYELIN: {:.6} → {:.6} (cycle {}, {} eurekas, {} bytes)",
        prev_best,
        current_myelin,
        organism.cycle,
        organism.total_eurekas,
        json.len()
    );

    Ok(())
}

/// Load best-myelin metadata
pub fn load_best_myelin_meta() -> Option<BestMyelinMeta> {
    let path = best_myelin_meta_path();
    if !path.exists() {
        return None;
    }
    let json = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&json).ok()
}

/// Load the best-myelin snapshot (for recovery after restart)
pub fn load_best_myelin_snapshot() -> Option<(PersistedState, BestMyelinMeta)> {
    let meta = load_best_myelin_meta()?;
    let path = best_myelin_snapshot_path();
    let json = std::fs::read_to_string(&path).ok()?;
    let state = serde_json::from_str::<PersistedState>(&json).ok()?;

    eprintln!(
        "[PERSISTENCE] 🏆 Best-myelin snapshot available: myelin={:.6}, cycle={}, eurekas={}",
        meta.best_myelin, meta.cycle, meta.eurekas
    );

    Some((state, meta))
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifecycle::Organism;
    use tempfile::TempDir;

    /// R9-B / R11-B BLOCKER C-1 fix: persistence.rs (v1) had ZERO inline tests
    /// at audit time. v3 is the primary save path now, but v1's
    /// load_lineage_anchor / load_best_snapshot / load_state are still
    /// reachable on cold boot when v3 .ptr is missing. Without these tests
    /// a refactor could silently break ARP lineage continuity.

    fn make_organism_for_test() -> Organism {
        let mut o = Organism::new(8, 2, 100.0, 100.0);
        o.cycle = 42;
        o.total_eurekas = 3;
        o
    }

    #[test]
    fn audit_first_birth_accepts_only_absent_checkpoint_evidence() {
        for name in [
            "state.json",
            "state.bin",
            "state.ptr",
            "state.json.lineage",
            "state.json.tmp",
            "state.bin.tmp",
            "state.ptr.tmp",
            "state.json.lineage.tmp",
        ] {
            let dir = TempDir::new().unwrap();
            let path = dir.path().join("state.json");
            assert!(require_new_state_path(path.to_str().unwrap()).is_ok());
            let evidence = dir.path().join(name);
            std::fs::write(&evidence, b"retained evidence").unwrap();
            assert!(
                require_new_state_path(path.to_str().unwrap()).is_err(),
                "{name}"
            );
            assert_eq!(std::fs::read(evidence).unwrap(), b"retained evidence");
        }
    }

    #[test]
    fn audit_first_birth_checks_binary_and_extensionless_paths() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("state.json.lineage"), b"anchor").unwrap();
        for name in ["state.bin", "state.ptr"] {
            assert!(require_new_state_path(dir.path().join(name).to_str().unwrap()).is_err());
        }
        let path = dir.path().join("noext");
        assert!(require_new_state_path(path.to_str().unwrap()).is_ok());
        std::fs::write(dir.path().join("noext.ptr.tmp"), b"partial").unwrap();
        assert!(require_new_state_path(path.to_str().unwrap()).is_err());
    }

    #[test]
    fn audit_first_birth_rejects_invalid_parent_and_directory_target() {
        let dir = TempDir::new().unwrap();
        let parent = dir.path().join("file-not-directory");
        std::fs::write(&parent, b"file").unwrap();
        assert!(require_new_state_path(parent.join("state.json").to_str().unwrap()).is_err());
        assert!(require_new_state_path(dir.path().to_str().unwrap()).is_err());
        assert!(require_new_state_path("").is_err());
    }

    #[test]
    fn audit_json_new_organism_roundtrip() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("state.json");
        save_state(path.to_str().unwrap(), &make_organism_for_test(), 7, 5, 2).unwrap();
        let json = std::fs::read_to_string(path).unwrap();
        let parsed = serde_json::from_str::<PersistedState>(&json);
        if let Err(ref error) = parsed {
            panic!(
                "{error}; line: {:?}",
                json.lines().nth(error.line().saturating_sub(1))
            );
        }
        let state = parsed.unwrap();
        assert_eq!(state.organism.cycle, 42);
        assert_eq!(state.placenta_fed_count, 7);
    }

    // Use the actual persisted representation; never remove nulls or otherwise
    // sanitize away serialization regressions in recovery fixtures.
    fn audit_snapshot_json(cycle: usize) -> String {
        let mut organism = make_organism_for_test();
        organism.cycle = cycle;
        let state = PersistedState {
            organism,
            placenta_fed_count: 7,
            placenta_assimilated: 5,
            placenta_rejected: 2,
        };
        let json = serde_json::to_string(&state).unwrap();
        serde_json::from_str::<PersistedState>(&json).expect("valid synthetic snapshot");
        json
    }

    #[test]
    fn audit_snapshot_recovers_emergency_without_metadata() {
        let dir = TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("snapshot_emergency.json"),
            audit_snapshot_json(123),
        )
        .unwrap();
        let (state, meta) =
            load_best_snapshot_from(dir.path(), None).expect("emergency must remain reachable");
        assert_eq!(state.organism.cycle, 123);
        assert_eq!(meta.cycle, 123);
        assert_eq!(state.placenta_fed_count, 7);
    }

    #[test]
    fn audit_snapshot_recovers_slot_with_corrupt_metadata() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("snapshot_meta.json"), b"torn write").unwrap();
        std::fs::write(dir.path().join("snapshot_0.json"), b"corrupt slot").unwrap();
        std::fs::write(dir.path().join("snapshot_2.json"), audit_snapshot_json(456)).unwrap();
        let (state, _) =
            load_best_snapshot_from(dir.path(), None).expect("valid slot must remain reachable");
        assert_eq!(state.organism.cycle, 456);
    }

    fn audit_write_snapshot(dir: &Path, name: &str, json: &str, seconds: u64) {
        let path = dir.join(name);
        std::fs::write(&path, json).unwrap();
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds))
            .unwrap();
    }

    #[test]
    fn audit_snapshot_newer_emergency_precedes_stale_ring_metadata() {
        let dir = TempDir::new().unwrap();
        let json = audit_snapshot_json(123);
        audit_write_snapshot(dir.path(), "snapshot_0.json", &json, 100);
        let mut emergency: serde_json::Value = serde_json::from_str(&json).unwrap();
        emergency["organism"]["cycle"] = 124.into();
        audit_write_snapshot(
            dir.path(),
            "snapshot_emergency.json",
            &emergency.to_string(),
            200,
        );
        let metadata = SnapshotMeta {
            total_snapshots: 1,
            cycle: 123,
            ..Default::default()
        };
        std::fs::write(
            dir.path().join("snapshot_meta.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
        let (state, meta) = load_best_snapshot_from(dir.path(), None).unwrap();
        assert_eq!(state.organism.cycle, 124);
        assert_eq!(meta.cycle, 124);
    }

    #[test]
    fn audit_snapshot_skips_newer_foreign_lineage_and_corrupt_files() {
        let dir = TempDir::new().unwrap();
        let own_json = audit_snapshot_json(123);
        let own: PersistedState = serde_json::from_str(&own_json).unwrap();
        let anchor = LineageAnchor::from_organism(&own.organism);
        let mut foreign_state: PersistedState =
            serde_json::from_str(&audit_snapshot_json(999)).unwrap();
        // Organism::new intentionally uses a shared deterministic bootstrap
        // founder; explicitly construct a distinct synthetic lineage here.
        foreign_state.organism.soul =
            crate::soul_bound_signature::SoulSeed::founder(0, "audit-foreign");
        let foreign = serde_json::to_string(&foreign_state).unwrap();
        assert!(!anchor.matches(&foreign_state.organism));
        audit_write_snapshot(dir.path(), "snapshot_0.json", &own_json, 100);
        audit_write_snapshot(dir.path(), "snapshot_1.json", "broken", 300);
        audit_write_snapshot(dir.path(), "snapshot_emergency.json", &foreign, 200);
        let (state, _) = load_best_snapshot_from(dir.path(), Some(&anchor)).unwrap();
        assert_eq!(state.organism.cycle, 123);
        assert!(anchor.matches(&state.organism));
        std::fs::remove_file(dir.path().join("snapshot_0.json")).unwrap();
        assert!(load_best_snapshot_from(dir.path(), Some(&anchor)).is_none());
    }

    #[test]
    fn audit_snapshot_anchorless_path_never_reads_global_recovery() {
        let dir = TempDir::new().unwrap();
        assert!(load_best_snapshot_for(dir.path().join("absent.json").to_str().unwrap()).is_none());
    }

    /// Smoke: save_state writes JSON and creates the lineage anchor. Full
    /// unmodified JSON round-trip is covered by audit_json_new_organism_roundtrip.
    #[test]
    fn save_state_writes_file_and_creates_anchor() {
        let dir = TempDir::new().expect("tmp");
        let path = dir.path().join("state.json").to_string_lossy().to_string();
        let org = make_organism_for_test();
        save_state(&path, &org, 1, 2, 3).expect("save ok");
        let bytes = std::fs::read(&path).expect("read back");
        assert!(
            bytes.len() > 1000,
            "v1 JSON state file should be substantial (got {} bytes)",
            bytes.len()
        );
        // Lineage anchor side-file gets created (R10-B F4 wiring).
        assert!(
            load_lineage_anchor(&path).is_some(),
            "anchor side-file should be created by save_state"
        );
    }

    #[test]
    fn load_state_missing_file_returns_none() {
        let dir = TempDir::new().expect("tmp");
        let path = dir
            .path()
            .join("does_not_exist.json")
            .to_string_lossy()
            .to_string();
        assert!(
            load_state(&path).is_none(),
            "load_state on missing file MUST return None, not panic"
        );
    }

    #[test]
    fn save_state_creates_lineage_anchor_side_file() {
        // R10-B / R11-B F4 fix: lineage anchor must be written by v1 save path.
        // This test locks in the wiring — a refactor that drops the call
        // to ensure_lineage_anchor_for would silently lose ARP identity
        // verification on the first save.
        let dir = TempDir::new().expect("tmp");
        let path = dir.path().join("state.json").to_string_lossy().to_string();
        let org = make_organism_for_test();
        save_state(&path, &org, 0, 0, 0).expect("save ok");
        let anchor = load_lineage_anchor(&path);
        assert!(
            anchor.is_some(),
            "save_state MUST create lineage anchor side-file on first save"
        );
    }

    // ─── Sprint #64 B2/B3 path-helper tests ─────────────────────────────────

    #[test]
    fn state_file_for_org_zero_returns_input_verbatim() {
        // Backward-compat: Org-0 uses legacy path.
        assert_eq!(
            state_file_for_org("polaris_state.json", 0),
            "polaris_state.json"
        );
        assert_eq!(
            state_file_for_org(crate::polaris_path!("polaris_state.json"), 0),
            crate::polaris_path!("polaris_state.json")
        );
    }

    #[test]
    fn state_file_for_org_n_injects_suffix_before_extension() {
        assert_eq!(
            state_file_for_org("polaris_state.json", 1),
            "polaris_state_org1.json"
        );
        assert_eq!(
            state_file_for_org("polaris_state.json", 2),
            "polaris_state_org2.json"
        );
        assert_eq!(
            state_file_for_org("polaris_state.json", 9),
            "polaris_state_org9.json"
        );
    }

    #[test]
    fn state_file_for_org_preserves_parent_directory() {
        let result = state_file_for_org(crate::polaris_path!("polaris_state.json"), 1);
        // Normalize both '/' and '\\' for cross-platform tolerance.
        let result_norm = result.replace('/', "\\");
        assert!(
            result_norm.contains("polaris_state_org1.json"),
            "expected per-org file name; got: {}",
            result
        );
        assert!(
            result_norm.contains(crate::polaris_path!("")),
            "expected parent dir preserved; got: {}",
            result
        );
    }

    #[test]
    fn state_file_for_org_handles_no_extension() {
        // Edge case: input has no `.ext`.
        assert_eq!(state_file_for_org("noext", 1), "noext_org1");
    }

    #[test]
    fn state_file_for_org_handles_alternate_extension() {
        // Sprint #64 supports any extension (".bin", ".ckpt", ...).
        assert_eq!(state_file_for_org("snapshot.bin", 3), "snapshot_org3.bin");
    }

    #[test]
    fn emergency_snapshot_path_for_org_zero_is_legacy() {
        // Org-0 backward-compat: legacy `snapshot_emergency.json` filename.
        let p0 = emergency_snapshot_path_for_org(0);
        assert_eq!(
            p0.file_name().unwrap().to_str().unwrap(),
            "snapshot_emergency.json"
        );
    }

    #[test]
    fn emergency_snapshot_path_for_org_n_uses_suffix() {
        let p1 = emergency_snapshot_path_for_org(1);
        let p2 = emergency_snapshot_path_for_org(2);
        assert_eq!(
            p1.file_name().unwrap().to_str().unwrap(),
            "snapshot_emergency_org1.json"
        );
        assert_eq!(
            p2.file_name().unwrap().to_str().unwrap(),
            "snapshot_emergency_org2.json"
        );
        // Different orgs must produce different paths
        assert_ne!(p1, p2);
        assert_ne!(p1, emergency_snapshot_path_for_org(0));
    }

    /// **Multi-organism regression test** — three organisms save to three
    /// DISTINCT polaris_state_*.json files. Reproduces the Build #63 silent
    /// overwrite bug (B2) and confirms Sprint #64 fix.
    ///
    /// Round-trip via `load_state` is intentionally NOT used here because v1
    /// JSON load has the pre-existing `invalid type: null, expected f32`
    /// serde bug (see comment above `save_state_writes_file_and_creates_anchor`
    /// test). Instead we verify file-level evidence: each save lands at a
    /// distinct path, and Org-0's mature `"cycle": 23500` is NOT clobbered
    /// after Org-1/Org-2 save с lower cycles.
    #[test]
    fn multi_org_save_state_writes_distinct_files() {
        let dir = TempDir::new().expect("tmp");
        let base = dir
            .path()
            .join("polaris_state.json")
            .to_string_lossy()
            .to_string();

        // Three "organisms" с distinguishing cycle counters.
        let mut org0 = make_organism_for_test();
        org0.cycle = 23500;
        org0.total_eurekas = 1533;
        let mut org1 = make_organism_for_test();
        org1.cycle = 1000;
        org1.total_eurekas = 1;
        let mut org2 = make_organism_for_test();
        org2.cycle = 1000;
        org2.total_eurekas = 2;

        // Save each к its own path via helper.
        save_state(&state_file_for_org(&base, 0), &org0, 0, 0, 0).expect("Org-0 save ok");
        save_state(&state_file_for_org(&base, 1), &org1, 0, 0, 0).expect("Org-1 save ok");
        save_state(&state_file_for_org(&base, 2), &org2, 0, 0, 0).expect("Org-2 save ok");

        // The three paths exist as separate files on disk.
        let p0 = std::path::Path::new(&state_file_for_org(&base, 0)).to_path_buf();
        let p1 = std::path::Path::new(&state_file_for_org(&base, 1)).to_path_buf();
        let p2 = std::path::Path::new(&state_file_for_org(&base, 2)).to_path_buf();
        assert_ne!(p0, p1, "Org-0 and Org-1 paths must differ (B2 fix)");
        assert_ne!(p1, p2, "Org-1 and Org-2 paths must differ");
        assert_ne!(p0, p2, "Org-0 and Org-2 paths must differ");
        assert!(p0.exists(), "Org-0 file missing: {}", p0.display());
        assert!(p1.exists(), "Org-1 file missing: {}", p1.display());
        assert!(p2.exists(), "Org-2 file missing: {}", p2.display());

        // **The critical assertion**: Org-0's file STILL has its mature cycle
        // 23500 — was NOT overwritten by Org-1/Org-2 saves (which would have
        // happened in Build #63's shared-path scheme). save_state uses
        // `to_string_pretty`, so the format is `"cycle": 23500` (with space).
        // Use raw bytes search to avoid v1 JSON deserialize bug.
        let bytes0 = std::fs::read(&p0).expect("read Org-0");
        let text0 = String::from_utf8_lossy(&bytes0);
        assert!(
            text0.contains("\"cycle\": 23500"),
            "Org-0 file MUST preserve mature cycle 23500 (sub-string `\"cycle\": 23500` missing — \
             B2 bug regression — total bytes={})",
            text0.len()
        );
        assert!(
            text0.contains("\"total_eurekas\": 1533"),
            "Org-0 file MUST preserve mature eurekas=1533"
        );
        // Org-0 file must NOT contain Org-2's lower values (would indicate overwrite).
        // Note: `1000` may legitimately appear elsewhere в numeric arrays — we
        // only check the precise sentinel pattern that would only exist если
        // someone wrote Org-2's state on top.
        assert!(
            !text0.contains("\"cycle\": 1000"),
            "Org-0 file must NOT contain Org-2's c=1000 (no overwrite — B2 fix verification)"
        );

        // Org-1 file has its own c=1000.
        let bytes1 = std::fs::read(&p1).expect("read Org-1");
        let text1 = String::from_utf8_lossy(&bytes1);
        assert!(text1.contains("\"cycle\": 1000"), "Org-1 must have c=1000");
        assert!(
            text1.contains("\"total_eurekas\": 1"),
            "Org-1 must have eurekas=1"
        );
        assert!(
            !text1.contains("\"cycle\": 23500"),
            "Org-1 file must NOT contain Org-0's c=23500 (no cross-contamination)"
        );

        // Org-2 file likewise.
        let bytes2 = std::fs::read(&p2).expect("read Org-2");
        let text2 = String::from_utf8_lossy(&bytes2);
        assert!(text2.contains("\"cycle\": 1000"), "Org-2 must have c=1000");
        assert!(
            text2.contains("\"total_eurekas\": 2"),
            "Org-2 must have eurekas=2"
        );
    }

    #[test]
    fn peek_d_model_rejects_implausible_values() {
        // R7-B / R10-B W-4 fix verification: bound [16, 16384].
        let dir = TempDir::new().expect("tmp");
        let path_huge = dir.path().join("huge.json");
        std::fs::write(
            &path_huge,
            r#"{"organism":{"cell":{"d_model": 999999999}}}"#,
        )
        .unwrap();
        let peeked = peek_d_model_from_state(path_huge.to_str().unwrap());
        assert!(
            peeked.is_none(),
            "peek MUST reject d_model=999999999 (would OOM substrate at boot), got {:?}",
            peeked
        );

        let path_tiny = dir.path().join("tiny.json");
        std::fs::write(&path_tiny, r#"{"organism":{"cell":{"d_model": 8}}}"#).unwrap();
        let peeked_tiny = peek_d_model_from_state(path_tiny.to_str().unwrap());
        assert!(
            peeked_tiny.is_none(),
            "peek MUST reject d_model=8 (below 16 lower bound), got {:?}",
            peeked_tiny
        );

        let path_plausible = dir.path().join("plausible.json");
        std::fs::write(
            &path_plausible,
            r#"{"organism":{"cell":{"d_model": 4506}}}"#,
        )
        .unwrap();
        let peeked_ok = peek_d_model_from_state(path_plausible.to_str().unwrap());
        assert_eq!(peeked_ok, Some(4506));
    }
}
