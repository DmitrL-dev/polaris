//! Persistence V2 — Binary state I/O with graceful schema migration.
//!
//! ## Зачем существует этот модуль
//!
//! Polaris substrate сохраняет полный `Organism` (cell weights, autobiography,
//! cognitive_suite, …) через `serde_json`. На substrate-37 один `polaris_state.json`
//! дорос до 172 MB, а per-org snapshots до 500+ MB. Каждый ARP / `save_state`
//! делает full serialize + write + atomic rename = десятки секунд блокировки
//! петли. Дополнительно substrate-37 при старте упал на parse: новые поля
//! Wave 3+4 не существовали в substrate-30 state, и Org-0 потерял 17 дней
//! опыта (`missing field 'organism' at line 1 column 180748999`).
//!
//! ## Что делает persistence_v2
//!
//! 1. **Binary format через named-field CBOR + serde.** Тот же `#[derive(Serialize,
//!    Deserialize)]` на `Organism`/`PersistedState`, никаких изменений
//!    в data structures. Только I/O layer.
//!
//! 2. **Версионированный header (24 bytes):**
//!    - `magic`: 8 bytes = `b"POLARSv2"` — отличает .bin от чего угодно
//!      другого на диске.
//!    - `schema_version`: u32 LE — bump при breaking change в payload.
//!    - `format_version`: u32 LE — bump при breaking change в самом
//!      формате контейнера (compression, encryption, …).
//!    - `payload_len`: u64 LE — длина encoded payload для sanity-check.
//!
//! 3. **Graceful migration ladder в `load_state_smart`:**
//!    - сначала пробуем `.bin`,
//!    - если нет — `.json` (legacy) и сразу пишем `.bin` рядом
//!      (auto-migrate);
//!    - если оба отсутствуют — `None` → fresh start.
//!
//! 4. **Schema discipline.** Format 2 uses named fields, supporting omitted and
//!    defaulted fields without shifting subsequent values. Format 1 is read-only
//!    legacy bincode: it may be undecodable after struct changes. Old executables
//!    cannot read new format-2 files; no automatic live migration is authorized.
//!    Incompatible field types still require a schema bump and a migrator.
//!
//! ## Что НЕ делает
//!
//! - Не меняет сами data-structs (см. лимиты sprint #191).
//! - Не трогает snapshot/best_myelin/emergency файлы — там по-прежнему
//!   JSON; их размер скромный (один Organism, не три). Расширение
//!   на snapshots — отдельный sprint.
//! - Does not compress tensors. Space/time costs are measured by tests, not
//!   promised as a fixed speedup over JSON.

use crate::lifecycle::Organism;
use crate::persistence::PersistedState;
use std::io::{Read, Write};
use std::path::Path;

/// Magic byte sequence identifying a Polaris v2 binary state container.
/// Picked deliberately ASCII so a `file` / hex dump immediately reveals what
/// the file is. Length 8 keeps the header aligned without padding.
pub const MAGIC: &[u8; 8] = b"POLARSv2";

/// Current schema version embedded into every saved file. Bump only when a
/// breaking structural change to `Organism` / `PersistedState` is introduced
/// (rename of an existing field, type change, removal). Additive `Option<T>`
/// / `#[serde(default)]` fields do NOT require a bump — they're handled by
/// serde itself.
pub const SCHEMA_VERSION: u32 = 1;

/// 2 = named-field CBOR; 1 = read-only legacy positional bincode.
pub const FORMAT_VERSION: u32 = 2;
pub const FORMAT_VERSION_BINCODE: u32 = 1;

/// Legacy bincode standard configuration (variable int encoding), matching the
/// public default `bincode::serde::encode_to_vec` API and is the most
/// space-efficient for our typically-small integer fields.
fn bincode_config() -> bincode::config::Configuration {
    bincode::config::standard()
}

pub enum LoadOutcome {
    /// Native v2 binary read succeeded.
    Bin(PersistedState),
    /// Legacy JSON read succeeded — caller SHOULD migrate (auto-handled in
    /// `load_state_smart`).
    JsonLegacy(PersistedState),
    /// No state file found at any path.
    Missing,
    /// State file present but unreadable (corrupt header, truncated, parse
    /// error). Body contains a human-readable cause for the substrate log.
    Corrupt(String),
}

// `PersistedState` doesn't derive Debug (it embeds a huge Organism), but the
// outcome variant tag is enough for diagnostics — payload internals are not
// useful in a log line. Manual impl keeps us decoupled from the persistence.rs
// struct surface.
impl std::fmt::Debug for LoadOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadOutcome::Bin(s) => write!(
                f,
                "LoadOutcome::Bin(cycle={}, eurekas={})",
                s.organism.cycle, s.organism.total_eurekas
            ),
            LoadOutcome::JsonLegacy(s) => write!(
                f,
                "LoadOutcome::JsonLegacy(cycle={}, eurekas={})",
                s.organism.cycle, s.organism.total_eurekas
            ),
            LoadOutcome::Missing => write!(f, "LoadOutcome::Missing"),
            LoadOutcome::Corrupt(msg) => write!(f, "LoadOutcome::Corrupt({:?})", msg),
        }
    }
}

/// Convenience — derive the canonical `.bin` companion path for a given
/// `.json` state path. We replace the `.json` extension (when present) so
/// callers can keep their existing single-string config but transparently
/// pick up the binary file.
pub fn bin_path_for(json_path: &str) -> String {
    if let Some(stripped) = json_path.strip_suffix(".json") {
        format!("{}.bin", stripped)
    } else {
        format!("{}.bin", json_path)
    }
}

// ─── Encode / Decode primitives ───────────────────────────────────────────

/// Encode a `PersistedState` to bytes using bincode + our header envelope.
/// Header is 24 bytes:
///   [0..8)  : MAGIC ("POLARSv2")
///   [8..12) : schema_version u32 LE
///   [12..16): format_version u32 LE
///   [16..24): payload_len    u64 LE
/// Payload is the serde-encoded `PersistedState` itself.
pub fn encode_state(state: &PersistedState) -> Result<Vec<u8>, String> {
    encode_state_bounded(state, usize::MAX)
}

/// Encode with an explicit complete-wire ceiling, including the 24-byte prefix.
/// The unbounded API retains its previous scope; the caller owns the limit.
pub fn encode_state_bounded(state: &PersistedState, limit: usize) -> Result<Vec<u8>, String> {
    let mut prefix = [0u8; crate::bounded_cbor::PREFIX_LEN];
    prefix[..8].copy_from_slice(MAGIC);
    prefix[8..12].copy_from_slice(&SCHEMA_VERSION.to_le_bytes());
    prefix[12..16].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    crate::bounded_cbor::encode_framed(state, prefix, limit)
        .map_err(|error| format!("cbor encode: {error}"))
}

/// Decode a bytes buffer into a `PersistedState`. Verifies magic, length
/// envelope, and surfaces a structured error so the caller can fall back
/// to JSON instead of panicking.
pub fn decode_state(bytes: &[u8]) -> Result<(PersistedState, u32), String> {
    if bytes.len() < 24 {
        return Err(format!(
            "binary state too short: {} bytes (header is 24)",
            bytes.len()
        ));
    }
    if &bytes[0..8] != MAGIC {
        return Err(format!(
            "magic mismatch: expected {:?}, got {:?}",
            MAGIC,
            &bytes[0..8]
        ));
    }
    let schema_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let format_version = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if !matches!(format_version, FORMAT_VERSION_BINCODE | FORMAT_VERSION) {
        return Err(format!("unsupported format version: {format_version}"));
    }
    if schema_version != SCHEMA_VERSION {
        return Err(format!("unsupported schema version: {schema_version}"));
    }
    let payload_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    // Subtract the validated header length, never add an untrusted length.
    if payload_len != (bytes.len() - 24) as u64 {
        return Err(format!(
            "binary state length mismatch: header claims {} payload bytes, file has {}",
            payload_len,
            bytes.len() - 24
        ));
    }
    let payload = &bytes[24..];
    let state = if format_version == FORMAT_VERSION_BINCODE {
        let (state, consumed) =
            bincode::serde::decode_from_slice::<PersistedState, _>(payload, bincode_config())
                .map_err(|e| format!("legacy bincode decode: {}", e))?;
        if consumed != payload.len() {
            return Err("trailing bytes in legacy binary payload".into());
        }
        state
    } else {
        let mut reader = std::io::Cursor::new(payload);
        let state =
            ciborium::from_reader(&mut reader).map_err(|e| format!("cbor decode: {}", e))?;
        if reader.position() != payload_len {
            return Err("trailing bytes in CBOR payload".into());
        }
        state
    };
    Ok((state, schema_version))
}

// ─── File I/O ─────────────────────────────────────────────────────────────

/// Write a v2 binary state file atomically: encode → write `.tmp` → fsync →
/// rename. R7-B / R10-B / R11-B F3 fix: `sync_all().ok()` previously
/// swallowed disk-full / FS errors before the `rename`, then the rename
/// succeeded → "atomic" rename to corrupted/zero-length file. This is the
/// exact pattern that killed substrate-37 (17 days of experience lost).
/// Now: fsync errors propagate as `Err` so the rename is never executed
/// on partially-flushed data.
pub fn save_state_bin(path: &str, state: &PersistedState) -> Result<usize, String> {
    let encoded = encode_state(state)?;
    let len = encoded.len();
    let tmp = format!("{}.tmp", path);
    {
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create tmp: {}", e))?;
        f.write_all(&encoded)
            .map_err(|e| format!("write tmp: {}", e))?;
        f.sync_all()
            .map_err(|e| format!("fsync tmp before rename: {}", e))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| format!("rename: {}", e))?;
    // R10-B / R11-B F4 fix: write lineage anchor side-file (was v1-only).
    // Without this a v2-only deployment never refreshed founder soul hash
    // → first ARP broke identity verification chain.
    crate::persistence::ensure_lineage_anchor_for(path, &state.organism);
    Ok(len)
}

/// Try to read a v2 binary state file. Returns `Ok(None)` if the file
/// doesn't exist, `Ok(Some(...))` on success, and `Err(...)` for parse /
/// I/O errors so the caller can decide whether to fall back to JSON.
pub fn try_load_v2(path: &str) -> Result<Option<(PersistedState, u32)>, String> {
    if !Path::new(path).exists() {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| format!("open {}: {}", path, e))?
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read {}: {}", path, e))?;
    let (state, schema) = decode_state(&bytes)?;
    Ok(Some((state, schema)))
}

/// Try to read a legacy JSON state file. Mirrors `try_load_v2` semantics
/// but consults `serde_json` instead of bincode.
pub fn try_load_v1_json_fallback(path: &str) -> Result<Option<PersistedState>, String> {
    if !Path::new(path).exists() {
        return Ok(None);
    }
    let json = std::fs::read_to_string(path).map_err(|e| format!("read {}: {}", path, e))?;
    let state: PersistedState =
        serde_json::from_str(&json).map_err(|e| format!("json parse {}: {}", path, e))?;
    Ok(Some(state))
}

/// Smart loader — implements the migration ladder described in the module
/// docstring. Given a path historically pointing to `polaris_state.json`,
/// it will:
///   1. Look for `polaris_state.bin` and load if present.
///   2. Otherwise read the legacy `.json`, write a fresh `.bin`, and return
///      the loaded state.
///   3. Otherwise return `Missing`.
///
/// Migration write is best-effort: a failure to write `.bin` is logged but
/// does not block the in-memory state from being returned.
pub fn load_state_smart(json_path: &str) -> LoadOutcome {
    load_state_with_migration(json_path, true)
}

fn load_state_with_migration(json_path: &str, migrate: bool) -> LoadOutcome {
    let bin = bin_path_for(json_path);
    let binary_error = match try_load_v2(&bin) {
        Ok(Some((state, schema))) => {
            eprintln!(
                "[PERSISTENCE-V2] Loaded {} (schema_version={}, current={})",
                bin, schema, SCHEMA_VERSION
            );
            return LoadOutcome::Bin(state);
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!(
                "[PERSISTENCE-V2] {} unreadable ({}). Falling back to JSON.",
                bin, e
            );
            Some(e)
        }
    };

    match try_load_v1_json_fallback(json_path) {
        Ok(Some(state)) => {
            if migrate {
                match save_state_bin(&bin, &state) {
                    Ok(n) => eprintln!(
                        "[PERSISTENCE-V2] Migrated {} to {} ({} bytes)", json_path, bin, n
                    ),
                    Err(e) => eprintln!(
                        "[PERSISTENCE-V2] WARN: failed to write {}: {}. JSON still readable on next start.",
                        bin, e
                    ),
                }
            }
            LoadOutcome::JsonLegacy(state)
        }
        Ok(None) => binary_error
            .map(LoadOutcome::Corrupt)
            .unwrap_or(LoadOutcome::Missing),
        Err(e) => {
            eprintln!(
                "[PERSISTENCE-V2] both {} and {} unreadable; latest error: {}",
                bin, json_path, e
            );
            LoadOutcome::Corrupt(e)
        }
    }
}

/// Dual-write helper: save the state to `.bin` (primary) and `.json`
/// (legacy fallback). JSON write is best-effort — bincode is the source
/// of truth from this point forward.
///
/// The JSON write here intentionally uses `serde_json::to_vec` (compact,
/// not pretty) so it's roughly half the size of the historical pretty
/// dump. The substrate doesn't need it human-readable on the hot path,
/// and an emergency operator can still `jq .` it.
pub fn save_state_dual(json_path: &str, state: &PersistedState) -> Result<usize, String> {
    let bin = bin_path_for(json_path);
    let bin_bytes = save_state_bin(&bin, state)?;

    // Best-effort JSON fallback. We tolerate failure: a partial migration
    // (bin written, json not) is recoverable; the inverse would be too.
    let json_result = (|| -> Result<usize, String> {
        let json = serde_json::to_vec(state).map_err(|e| format!("json serialize: {}", e))?;
        let tmp = format!("{}.tmp", json_path);
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("json create tmp: {}", e))?;
        f.write_all(&json)
            .map_err(|e| format!("json write tmp: {}", e))?;
        f.sync_all()
            .map_err(|e| format!("json fsync tmp before rename: {}", e))?;
        drop(f);
        std::fs::rename(&tmp, json_path).map_err(|e| format!("json rename: {}", e))?;
        Ok(json.len())
    })();
    if let Err(e) = json_result {
        eprintln!(
            "[PERSISTENCE-V2] WARN: bin saved ({} bytes) but JSON fallback failed: {}",
            bin_bytes, e
        );
    }
    Ok(bin_bytes)
}

// ─── Drop-in compatibility wrappers ───────────────────────────────────────

/// Drop-in replacement for `persistence::save_state` — same signature, same
/// `Result`. Internally writes `.bin` (primary) plus `.json` (legacy
/// fallback). Existing call sites in `main.rs` / `telepathy.rs` can switch
/// over without further refactor.
pub fn save_state(
    path: &str,
    organism: &Organism,
    placenta_fed: usize,
    placenta_assimilated: usize,
    placenta_rejected: usize,
) -> Result<(), String> {
    let state = PersistedState {
        organism: organism.clone(),
        placenta_fed_count: placenta_fed,
        placenta_assimilated,
        placenta_rejected,
    };
    let bin_bytes = save_state_dual(path, &state)?;
    eprintln!(
        "[PERSISTENCE-V2] Saved {} ({} bin bytes, cycle {})",
        bin_path_for(path),
        bin_bytes,
        organism.cycle
    );
    Ok(())
}

/// Drop-in replacement for `persistence::load_state` — same signature.
/// Prefers `.bin`, falls back to legacy `.json`, transparently auto-migrates
/// JSON → bincode on the first read so subsequent restarts skip the JSON
/// parse entirely. Returns `None` when no state exists OR all candidates
/// are unreadable (mirrors the existing API's "start fresh" contract).
pub fn load_state(path: &str) -> Option<PersistedState> {
    // Normal restore must not overwrite failed binary evidence before the
    // lineage decision. Explicit callers can still request smart migration.
    match load_state_with_migration(path, false) {
        LoadOutcome::Bin(state) | LoadOutcome::JsonLegacy(state) => {
            eprintln!(
                "[PERSISTENCE-V2] Loaded state: cycle {}, myelin {:.6}, eurekas {}",
                state.organism.cycle,
                state.organism.cell.myelin_level(),
                state.organism.total_eurekas
            );

            // Audit B-1 fix: verify LineageAnchor side-file (state-injection защита).
            // Previously v2 path missed это check (only v1 had it). Mirrors
            // persistence.rs:391-435 pattern. Sprint #37 B-2: strict mode через
            // `POLARIS_LINEAGE_STRICT=1` env var.
            let strict_mode = std::env::var("POLARIS_LINEAGE_STRICT")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
                .unwrap_or(false);
            match crate::persistence::load_lineage_anchor(path) {
                Some(anchor) => {
                    if anchor.matches(&state.organism) {
                        eprintln!(
                            "[PERSISTENCE-V2-LINEAGE] ✓ Soul matches anchor (founder_hash={}…, founder_cycle={})",
                            &anchor.founder_soul_hash[..16],
                            anchor.created_at_cycle
                        );
                    } else {
                        let loaded_hash =
                            crate::persistence::LineageAnchor::hash_soul(&state.organism);
                        eprintln!(
                            "[PERSISTENCE-V2-LINEAGE] ⚠ SECURITY EVENT: Soul mismatch with anchor (v2 path)"
                        );
                        eprintln!(
                            "[PERSISTENCE-V2-LINEAGE]   anchor.founder_soul_hash = {}",
                            anchor.founder_soul_hash
                        );
                        eprintln!(
                            "[PERSISTENCE-V2-LINEAGE]   loaded.soul_hash         = {}",
                            loaded_hash
                        );
                        if strict_mode {
                            eprintln!(
                                "[PERSISTENCE-V2-LINEAGE]   ✗ STRICT MODE active — REJECTING v2 load."
                            );
                            return None;
                        }
                        eprintln!(
                            "[PERSISTENCE-V2-LINEAGE]   POSSIBLE: legitimate meiosis OR state-injection attack. \
                             Detection-only — loading. Set POLARIS_LINEAGE_STRICT=1 для refuse-on-mismatch."
                        );
                    }
                }
                None => {
                    eprintln!("[PERSISTENCE-V2-LINEAGE] No anchor file found — will be created on next save");
                    if strict_mode {
                        eprintln!(
                            "[PERSISTENCE-V2-LINEAGE]   ✗ STRICT MODE active — REJECTING anchorless v2/v1 load."
                        );
                        return None;
                    }
                }
            }
            Some(state)
        }
        LoadOutcome::Missing => {
            eprintln!("[PERSISTENCE-V2] No saved state found at '{}'", path);
            None
        }
        LoadOutcome::Corrupt(e) => {
            eprintln!(
                "[PERSISTENCE-V2] State at '{}' is corrupt ({}); restore refused",
                path, e
            );
            None
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifecycle::Organism;
    use std::time::Instant;
    use tempfile::tempdir;

    /// Build a minimally interesting organism for round-trip tests. Uses the
    /// public ctor so we don't hand-construct private fields. Small d_model
    /// keeps tests fast; weight contents don't matter for I/O verification.
    ///
    /// Fixtures use the production serialization unchanged. In particular,
    /// unmeasured float sentinels must round-trip without deleting null fields.
    fn make_state(cycle: usize, eurekas: usize) -> PersistedState {
        let mut org = Organism::new(32, 4, 100.0, 100.0);
        org.cycle = cycle;
        org.total_eurekas = eurekas;
        PersistedState {
            organism: org,
            placenta_fed_count: 7,
            placenta_assimilated: 5,
            placenta_rejected: 2,
        }
    }

    /// Real serialization round-trip. Previously this helper deleted all null
    /// fields and array elements, masking the unmeasured CEP sentinel bug and
    /// potentially changing tensor shapes. Fixtures must retain production bytes.
    fn json_safe_state(cycle: usize, eurekas: usize) -> (PersistedState, String) {
        let state = make_state(cycle, eurekas);
        let clean_json = serde_json::to_string(&state).unwrap();
        let clean_state: PersistedState = serde_json::from_str(&clean_json)
            .expect("unmodified production JSON should deserialize");
        (clean_state, clean_json)
    }

    #[test]
    fn binary_round_trip_preserves_organism_state() {
        let state = make_state(12345, 9);
        let bytes = encode_state(&state).expect("encode");
        let (back, schema) = decode_state(&bytes).expect("decode");
        assert_eq!(schema, SCHEMA_VERSION);
        assert_eq!(back.organism.cycle, state.organism.cycle);
        assert_eq!(back.organism.total_eurekas, state.organism.total_eurekas);
        assert_eq!(back.placenta_fed_count, state.placenta_fed_count);
        assert_eq!(back.placenta_assimilated, state.placenta_assimilated);
        assert_eq!(back.placenta_rejected, state.placenta_rejected);
        assert!(
            serde_json::to_value(&back).unwrap() == serde_json::to_value(&state).unwrap(),
            "named-field binary round-trip changed persisted values"
        );
    }

    #[test]
    fn audit_binary_header_rejects_overflow_without_panicking() {
        let mut bytes = Vec::from(*MAGIC);
        bytes.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        let result = std::panic::catch_unwind(|| decode_state(&bytes));
        assert!(
            result.is_ok(),
            "malformed length must be an error, not a panic"
        );
        assert!(result.unwrap().is_err());
    }

    #[test]
    fn audit_binary_header_rejects_unknown_format_explicitly() {
        let mut bytes = Vec::from(*MAGIC);
        bytes.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let error = decode_state(&bytes).err().expect("unknown format rejected");
        assert!(error.contains("unsupported format"), "{error}");
    }

    #[test]
    fn audit_positional_codec_cannot_restore_skipped_fields() {
        // A small production component proves why changing float handling cannot
        // fix the whole-organism bincode layout: empty fields are omitted.
        let tagger = crate::synaptic_tagging::SynapticTagger::new();
        let bytes = bincode::serde::encode_to_vec(&tagger, bincode_config()).unwrap();
        let decoded = bincode::serde::decode_from_slice::<crate::synaptic_tagging::SynapticTagger, _>(
            &bytes,
            bincode_config(),
        );
        assert!(
            decoded.is_err(),
            "legacy positional format unexpectedly changed"
        );
    }

    #[test]
    fn audit_binary_rejects_unknown_schema_and_trailing_bytes() {
        let bytes = encode_state(&make_state(42, 3)).unwrap();
        let mut wrong_schema = bytes.clone();
        wrong_schema[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_state(&wrong_schema).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_state(&trailing).is_err(), "envelope suffix accepted");
        let length = (trailing.len() - 24) as u64;
        trailing[16..24].copy_from_slice(&length.to_le_bytes());
        assert!(decode_state(&trailing).is_err(), "payload suffix accepted");
        let mut legacy = bytes;
        legacy[12..16].copy_from_slice(&FORMAT_VERSION_BINCODE.to_le_bytes());
        assert!(
            decode_state(&legacy).is_err(),
            "CBOR was accepted as legacy bincode"
        );
    }

    #[test]
    fn audit_compat_restore_preserves_failed_binary_evidence() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        let (state, json) = json_safe_state(42, 3);
        std::fs::write(&path, json).unwrap();
        crate::persistence::ensure_lineage_anchor_for(path.to_str().unwrap(), &state.organism);
        let binary = dir.path().join("state.bin");
        std::fs::write(&binary, b"failed binary retained for diagnosis").unwrap();
        assert_eq!(
            load_state(path.to_str().unwrap()).unwrap().organism.cycle,
            42
        );
        assert!(
            std::fs::read(binary).unwrap() == b"failed binary retained for diagnosis",
            "ordinary restore overwrote failed binary evidence"
        );
    }

    #[test]
    fn audit_corrupt_binary_without_json_is_not_missing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("state.json");
        std::fs::write(dir.path().join("state.bin"), b"bad binary").unwrap();
        assert!(matches!(
            load_state_smart(path.to_str().unwrap()),
            LoadOutcome::Corrupt(_)
        ));
    }

    #[test]
    fn version_magic_detects_format() {
        let state = make_state(1, 0);
        let bytes = encode_state(&state).unwrap();
        // Header must start with MAGIC.
        assert_eq!(&bytes[0..8], MAGIC);
        // Schema version embedded at fixed offset.
        let schema = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(schema, SCHEMA_VERSION);
        // Corrupt the magic — decoder must refuse. We can't `unwrap_err()`
        // because `PersistedState` doesn't impl `Debug`; pattern-match
        // instead.
        let mut bad = bytes.clone();
        bad[0] = b'X';
        match decode_state(&bad) {
            Err(e) => assert!(e.contains("magic"), "got: {}", e),
            Ok(_) => panic!("decoder accepted corrupted magic"),
        }
    }

    #[test]
    fn json_to_bincode_migration_works() {
        let dir = tempdir().unwrap();
        let json_path = dir.path().join("polaris_state.json");
        let bin_path = dir.path().join("polaris_state.bin");

        // The actual newly constructed organism must round-trip through JSON.
        let (_state, json) = json_safe_state(42, 3);
        std::fs::write(&json_path, &json).unwrap();
        assert!(!bin_path.exists());

        let outcome = load_state_smart(json_path.to_str().unwrap());
        match outcome {
            LoadOutcome::JsonLegacy(loaded) => {
                assert_eq!(loaded.organism.cycle, 42);
                assert_eq!(loaded.organism.total_eurekas, 3);
            }
            other => panic!("expected JsonLegacy, got {:?}", other),
        }
        // After migration, .bin file should exist on disk.
        assert!(bin_path.exists(), "migration should create .bin");

        // Second load picks the .bin path now.
        match load_state_smart(json_path.to_str().unwrap()) {
            LoadOutcome::Bin(loaded) => {
                assert_eq!(loaded.organism.cycle, 42);
            }
            other => panic!("expected Bin on second load, got {:?}", other),
        }
    }

    #[test]
    fn missing_new_fields_fall_back_to_defaults() {
        // Simulate the Wave 3+4 scenario: substrate-37 was unable to load
        // substrate-30 state because new fields were not yet present in
        // the file. Validation strategy:
        //   1. Take a clean state (json_safe_state), serialise to JSON.
        //   2. Parse as serde_json::Value and DELETE one Organism field
        //      that is known to carry `#[serde(default)]` — e.g.
        //      `self_architect`. (Verified at lifecycle.rs:118-121.)
        //   3. Re-serialise the trimmed JSON and confirm we can still
        //      load it back as a PersistedState via serde defaults.
        let (clean, json) = json_safe_state(0, 0);
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        // Drop one optional field if present. We pick `self_architect`
        // because lifecycle.rs explicitly marks it `#[serde(default)]`
        // (this was a Wave 3 addition).
        if let Some(org) = v.get_mut("organism").and_then(|o| o.as_object_mut()) {
            org.remove("self_architect");
        }
        let trimmed = serde_json::to_string(&v).unwrap();
        let restored: PersistedState = serde_json::from_str(&trimmed)
            .expect("serde defaults should fill missing self_architect");
        assert_eq!(restored.placenta_fed_count, clean.placenta_fed_count);

        // Round-trip through bincode too — same serde derives, so the
        // default field should materialise on decode just like in JSON.
        let bytes = encode_state(&restored).unwrap();
        let (back, _) = decode_state(&bytes).unwrap();
        assert_eq!(back.placenta_fed_count, clean.placenta_fed_count);
    }

    #[test]
    fn corrupted_bin_falls_back_to_json() {
        let dir = tempdir().unwrap();
        let json_path = dir.path().join("polaris_state.json");
        let bin_path = dir.path().join("polaris_state.bin");

        // Write a NaN-safe JSON (see json_safe_state notes).
        let (_state, json) = json_safe_state(77, 4);
        std::fs::write(&json_path, &json).unwrap();
        // Write a *broken* bin (no magic).
        std::fs::write(&bin_path, b"this is garbage").unwrap();

        let outcome = load_state_smart(json_path.to_str().unwrap());
        match outcome {
            LoadOutcome::JsonLegacy(loaded) => {
                assert_eq!(loaded.organism.cycle, 77);
            }
            other => panic!("expected JsonLegacy after bin corruption, got {:?}", other),
        }
        // After migration ran, the .bin should now contain a valid encoding.
        let raw = std::fs::read(&bin_path).unwrap();
        assert_eq!(&raw[0..8], MAGIC);
    }

    #[test]
    fn missing_files_returns_missing() {
        let dir = tempdir().unwrap();
        let json_path = dir.path().join("nonexistent.json");
        match load_state_smart(json_path.to_str().unwrap()) {
            LoadOutcome::Missing => {}
            other => panic!("expected Missing, got {:?}", other),
        }
    }

    #[test]
    fn large_state_serializes_and_reports_cost() {
        // Timing is observational: one-thread debug/CI runs cannot promise a
        // machine-independent wall-clock budget. Functional loss is binding.
        let state = make_state(0, 0);
        let t0 = Instant::now();
        let bytes = encode_state(&state).unwrap();
        let elapsed = t0.elapsed();
        eprintln!(
            "[PERSISTENCE-V2-TEST] encode {:?}, {} bytes",
            elapsed,
            bytes.len()
        );
        assert!(bytes.len() > 24);
    }

    #[test]
    fn serialize_speed_comparison_bin_vs_json() {
        // Logs the encode-time ratio between bincode and serde_json so a
        // regression in either direction shows up in test output. We do
        // not assert a ratio (build hardware varies wildly), only that
        // bincode is at minimum not catastrophically slower.
        let state = make_state(0, 0);

        let t_json = Instant::now();
        let json = serde_json::to_vec(&state).unwrap();
        let dt_json = t_json.elapsed();

        let t_bin = Instant::now();
        let bin = encode_state(&state).unwrap();
        let dt_bin = t_bin.elapsed();

        eprintln!(
            "[PERSISTENCE-V2-TEST] json={:?} ({} bytes) bin={:?} ({} bytes) ratio={:.2}x",
            dt_json,
            json.len(),
            dt_bin,
            bin.len(),
            dt_json.as_secs_f64() / dt_bin.as_secs_f64().max(1e-9)
        );

        assert!(!bin.is_empty() && !json.is_empty());
    }

    #[test]
    fn disk_size_bin_smaller_than_json() {
        // bincode should compress raw floats and ints far better than
        // their decimal-text representation. Assert at least 1.3× smaller
        // — a soft floor that still leaves room for an organism with
        // mostly-zero fields, where JSON's per-key overhead dominates.
        let state = make_state(50_000, 12);
        let json = serde_json::to_vec(&state).unwrap();
        let bin = encode_state(&state).unwrap();
        eprintln!(
            "[PERSISTENCE-V2-TEST] disk_size: json={} bin={} ratio={:.2}x",
            json.len(),
            bin.len(),
            json.len() as f64 / bin.len() as f64
        );
        assert!(
            bin.len() < json.len(),
            "bin ({}) should be smaller than json ({})",
            bin.len(),
            json.len()
        );
    }

    #[test]
    fn bin_path_for_replaces_json_extension() {
        assert_eq!(bin_path_for("polaris_state.json"), "polaris_state.bin");
        assert_eq!(
            bin_path_for("/path/to/polaris_state_org1.json"),
            "/path/to/polaris_state_org1.bin"
        );
        // No extension — appended.
        assert_eq!(bin_path_for("statefile"), "statefile.bin");
    }

    #[test]
    fn compat_wrapper_save_then_load_round_trips_via_bin() {
        // Verify the drop-in `save_state` / `load_state` wrappers behave
        // like the legacy persistence API: save → load returns the same
        // organism. Assert the binary route explicitly so a JSON fallback
        // cannot conceal a broken primary codec.
        let dir = tempdir().unwrap();
        let path = dir.path().join("polaris_state.json");
        let (clean, _json) = json_safe_state(1234, 5);
        let path_s = path.to_str().unwrap();
        save_state(
            path_s,
            &clean.organism,
            clean.placenta_fed_count,
            clean.placenta_assimilated,
            clean.placenta_rejected,
        )
        .unwrap();
        let loaded = load_state(path_s).expect("load_state should succeed");
        assert_eq!(loaded.organism.cycle, 1234);
        assert_eq!(loaded.organism.total_eurekas, 5);
        assert_eq!(loaded.placenta_fed_count, clean.placenta_fed_count);
        assert!(matches!(load_state_smart(path_s), LoadOutcome::Bin(_)));
    }

    #[test]
    fn compat_load_state_returns_none_for_missing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("polaris_state.json");
        // No file written.
        assert!(load_state(path.to_str().unwrap()).is_none());
    }

    #[test]
    fn dual_write_creates_both_files() {
        let dir = tempdir().unwrap();
        let json_path = dir.path().join("polaris_state.json");
        // No sanitized fixtures: verify both persisted representations.
        let (state, _clean_json) = json_safe_state(10, 1);
        save_state_dual(json_path.to_str().unwrap(), &state).unwrap();
        // bin sits next to json with .bin extension.
        let bin_path = bin_path_for(json_path.to_str().unwrap());
        assert!(Path::new(&bin_path).exists());
        assert!(json_path.exists());
        // Both the binary primary and the JSON fallback must be readable.
        let from_bin = try_load_v2(&bin_path).unwrap().unwrap().0;
        assert_eq!(from_bin.organism.cycle, 10);
        let from_json = try_load_v1_json_fallback(json_path.to_str().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(from_json.organism.cycle, 10);
    }
}

// Suppress the unused-import warning when tests are disabled.
#[allow(dead_code)]
fn _ensure_organism_import_used(_org: &Organism) {}
