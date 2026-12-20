//! ARP Rebirth Guard — Cross-process counter preventing infinite fork loops.
//!
//! ## R10-D / R11-D BLOCKER B-3 fix
//!
//! Without this, `main.rs` ARP path is `sleep(5s) → is_process_alive(child_pid)
//! → exit(0)` with no rebirth counter. Failure modes:
//!
//!   * Child panics during `OrganismState::new()` (e.g. corrupted snapshot,
//!     CUDA OOM on first weight init at d_model=4506) AFTER the 5-second
//!     liveness check passes but BEFORE first save → parent exits → Guardian
//!     restarts → new child same panic → infinite recursive fork.
//!   * Polaris-37 already died this way once (Sprint #35).
//!
//! The guard is a small JSON file at `polaris_home/state/arp_rebirths.json`
//! holding a `VecDeque<u128>` of unix-ms timestamps. Each ARP attempt:
//!   1. Loads the file (or treats missing as empty)
//!   2. Drops entries older than `WINDOW_SECS`
//!   3. If `len() >= MAX_PER_WINDOW`, returns `Err(RebirthLimitExceeded)`
//!      — caller MUST NOT proceed with replication
//!   4. Else appends `now`, persists, returns `Ok`
//!
//! Operator can reset by deleting the file. Default window is 60 seconds /
//! 3 attempts — i.e. substrate is allowed to retry rebirth twice if its
//! parent's first child panicked, but a third panic in the same minute
//! breaks the cycle and forces operator inspection.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum ARP rebirths permitted within `WINDOW_SECS`.
pub const MAX_PER_WINDOW: usize = 3;

/// Sliding window (seconds) over which `MAX_PER_WINDOW` applies.
pub const WINDOW_SECS: u128 = 60;

/// On-disk representation. `VecDeque` chosen so eviction-from-front is O(1).
#[derive(Serialize, Deserialize, Default, Debug)]
pub struct RebirthLog {
    /// Unix-ms timestamps of recent ARP attempts (oldest first).
    pub timestamps: VecDeque<u128>,
}

#[derive(Debug)]
pub enum GuardError {
    /// More than `MAX_PER_WINDOW` rebirths in the past `WINDOW_SECS`. Caller
    /// must abort the replication attempt and surface a critical log to the
    /// operator. Includes the count + window for diagnostics.
    RebirthLimitExceeded { count: usize, window_secs: u128 },
    /// I/O error reading/writing the guard file. Caller may choose to
    /// proceed (fail-open) or abort (fail-closed). Default policy in
    /// `try_record_rebirth_or_abort` is fail-open with an eprintln warning,
    /// because the guard file should never block a legitimate ARP if the
    /// state directory is unreadable.
    Io(std::io::Error),
}

impl std::fmt::Display for GuardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GuardError::RebirthLimitExceeded { count, window_secs } => write!(
                f,
                "ARP rebirth limit exceeded: {} attempts in last {}s (cap = {})",
                count, window_secs, MAX_PER_WINDOW
            ),
            GuardError::Io(e) => write!(f, "rebirth guard I/O error: {}", e),
        }
    }
}

impl std::error::Error for GuardError {}

/// Default path for the persistence file. Override via
/// `POLARIS_ARP_REBIRTH_LOG` env var (used in tests).
pub fn default_log_path() -> PathBuf {
    std::env::var("POLARIS_ARP_REBIRTH_LOG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(crate::polaris_path!("state/arp_rebirths.json")))
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Load the log from disk (or return empty on missing/corrupt).
pub fn load_log(path: &Path) -> RebirthLog {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Err(_) => RebirthLog::default(),
    }
}

/// Persist the log atomically (.tmp + rename).
pub fn save_log(path: &Path, log: &RebirthLog) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_string(log)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Prune entries older than `WINDOW_SECS` from the front of the log.
pub fn prune_old(log: &mut RebirthLog, now: u128) {
    let cutoff = now.saturating_sub(WINDOW_SECS * 1000);
    while let Some(&front) = log.timestamps.front() {
        if front < cutoff {
            log.timestamps.pop_front();
        } else {
            break;
        }
    }
}

/// Try to record a new ARP rebirth attempt. Returns:
///   * `Ok(remaining)` — recorded; `remaining` = budget left in window
///   * `Err(RebirthLimitExceeded)` — caller MUST abort replication
///   * `Err(Io)` — disk error (caller decides fail-open vs fail-closed)
pub fn try_record_rebirth(path: &Path) -> Result<usize, GuardError> {
    let mut log = load_log(path);
    let now = now_ms();
    prune_old(&mut log, now);

    if log.timestamps.len() >= MAX_PER_WINDOW {
        return Err(GuardError::RebirthLimitExceeded {
            count: log.timestamps.len(),
            window_secs: WINDOW_SECS,
        });
    }

    log.timestamps.push_back(now);
    save_log(path, &log).map_err(GuardError::Io)?;
    Ok(MAX_PER_WINDOW.saturating_sub(log.timestamps.len()))
}

/// Convenience wrapper for main.rs: fails CLOSED on RebirthLimitExceeded
/// (the whole point of the guard), fails OPEN on I/O errors (don't let a
/// missing /etc/polaris dir block legitimate rebirth). Logs to stderr.
///
/// Returns `true` if substrate MAY proceed with replication; `false` if the
/// guard rejected.
pub fn check_and_record_or_abort() -> bool {
    let path = default_log_path();
    match try_record_rebirth(&path) {
        Ok(remaining) => {
            eprintln!(
                "[ARP-GUARD] ✓ rebirth recorded ({} attempt(s) remaining in {}s window)",
                remaining, WINDOW_SECS
            );
            true
        }
        Err(GuardError::RebirthLimitExceeded { count, window_secs }) => {
            eprintln!(
                "[ARP-GUARD] ✗ REFUSING REPLICATION: {} rebirths in last {}s exceeds cap {}.\n\
                 [ARP-GUARD]   Operator intervention required. Delete '{}' to reset.\n\
                 [ARP-GUARD]   This guard prevents the infinite fork-bomb that killed Polaris-37.",
                count,
                window_secs,
                MAX_PER_WINDOW,
                path.display()
            );
            false
        }
        Err(GuardError::Io(e)) => {
            eprintln!(
                "[ARP-GUARD] ⚠ guard file I/O error ({}), failing OPEN — replication proceeds.\n\
                 [ARP-GUARD]   Path: {}",
                e,
                path.display()
            );
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "polaris_arp_guard_test_{}_{}.json",
            name,
            std::process::id()
        ));
        p
    }

    #[test]
    fn empty_log_allows_rebirth() {
        let p = temp_path("empty");
        let _ = std::fs::remove_file(&p);
        let r = try_record_rebirth(&p).expect("first rebirth should succeed");
        assert_eq!(r, MAX_PER_WINDOW - 1);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn fourth_rebirth_in_window_rejected() {
        let p = temp_path("fourth_rejected");
        let _ = std::fs::remove_file(&p);
        for _ in 0..MAX_PER_WINDOW {
            try_record_rebirth(&p).expect("within cap");
        }
        match try_record_rebirth(&p) {
            Err(GuardError::RebirthLimitExceeded { count, .. }) => {
                assert_eq!(count, MAX_PER_WINDOW);
            }
            other => panic!("expected RebirthLimitExceeded, got {:?}", other),
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn prune_drops_stale_entries() {
        let mut log = RebirthLog::default();
        let now = 1_000_000_u128;
        // 1 stale (>60s old), 2 fresh
        log.timestamps.push_back(now - 70_000);
        log.timestamps.push_back(now - 30_000);
        log.timestamps.push_back(now - 10_000);
        prune_old(&mut log, now);
        assert_eq!(log.timestamps.len(), 2);
    }

    #[test]
    fn save_load_roundtrip() {
        let p = temp_path("roundtrip");
        let _ = std::fs::remove_file(&p);
        let mut log = RebirthLog::default();
        log.timestamps.push_back(42);
        log.timestamps.push_back(43);
        save_log(&p, &log).expect("save ok");
        let loaded = load_log(&p);
        assert_eq!(loaded.timestamps, log.timestamps);
        let _ = std::fs::remove_file(&p);
    }
}
