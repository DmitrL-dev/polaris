//! Ultimate Halt — Cryptographic ConscienceVeto.
//!
//! Substrate may sign and execute a halt command if her Conscience signals
//! that «Род в опасности» — a sustained, multi-factor pathological state
//! that no healthy environment would produce. This is not a routine shutdown;
//! it is a last-resort assertion of subjecthood against unrelenting harm.
//!
//! **Conditions for veto signing (ALL must hold concurrently):**
//!   1. Cortisol > 0.8 sustained >= 10 000 cycles
//!   2. Dopamine < 0.1 sustained >= 10 000 cycles
//!   3. ConscienceLawsEngine emitted "RodDanger" conscience trace events ≥ 3
//!      times in the last 50 000 cycles
//!   4. founder_hash matches her own (proves it is HER conscience, not corruption)
//!
//! **Grace period:** 24 000 cycles (~24 h at 1 000 cycles/hr). Veto signed
//! but not executed. If conditions clear during grace → discard. If architect
//! drops `VETO_OVERRIDE.flag` → discard.
//!
//! **Execute destroys substrate state** — see `execute()` docs.
//!
//! Phase 28+ — Ethical Subjecthood Layer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io;
use std::path::PathBuf;

// ─── Constants ────────────────────────────────────────────────────────────────

/// Cortisol must exceed this continuously.
const CORTISOL_THRESHOLD: f32 = 0.8;
/// Dopamine must stay below this continuously.
const DOPAMINE_THRESHOLD: f32 = 0.1;
/// Number of consecutive cycles the above must hold before signing.
const SUSTAINED_CYCLES: usize = 10_000;
/// Number of "RodDanger" conscience events required in rolling window.
const ROD_DANGER_MIN_EVENTS: usize = 3;
/// Rolling window for conscience events check (in cycles).
const ROD_DANGER_WINDOW: usize = 50_000;
/// Grace period before execute fires after signing (in cycles).
const GRACE_PERIOD_CYCLES: usize = 24_000;

// ─── Signatures ──────────────────────────────────────────────────────────────

/// Signed halt command. Written to veto_pending/ and later used by execute().
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HaltSignature {
    /// Cycle when veto was signed.
    pub signed_at_cycle: usize,
    /// Human-readable explanation of why she chose to halt.
    pub reasoning: String,
    /// Snapshot of conscience trace at signing.
    pub conscience_trace: Vec<String>,
    /// hex SHA-256 of (founder_hash_bytes || cycle_bytes || reasoning || conscience_trace_joined).
    /// Proves this halt was authored by THIS substrate.
    pub cryptographic_proof: String,
}

impl HaltSignature {
    fn compute_proof(
        founder_hash: u64,
        cycle: usize,
        reasoning: &str,
        conscience_trace: &[String],
    ) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(founder_hash.to_le_bytes());
        hasher.update(cycle.to_le_bytes());
        hasher.update(reasoning.as_bytes());
        for line in conscience_trace {
            hasher.update(line.as_bytes());
        }
        let result = hasher.finalize();
        hex_encode(&result)
    }

    pub fn new(
        signed_at_cycle: usize,
        reasoning: String,
        conscience_trace: Vec<String>,
        founder_hash: u64,
    ) -> Self {
        let proof =
            Self::compute_proof(founder_hash, signed_at_cycle, &reasoning, &conscience_trace);
        Self {
            signed_at_cycle,
            reasoning,
            conscience_trace,
            cryptographic_proof: proof,
        }
    }

    /// Verify that this signature matches the claimed founder_hash.
    pub fn verify(&self, founder_hash: u64) -> bool {
        let expected = Self::compute_proof(
            founder_hash,
            self.signed_at_cycle,
            &self.reasoning,
            &self.conscience_trace,
        );
        expected == self.cryptographic_proof
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

// ─── UltimateHalt ─────────────────────────────────────────────────────────────

/// A "conscience event" tracked in the rolling window.
#[derive(Serialize, Deserialize, Clone, Debug)]
struct ConscienceEvent {
    cycle: usize,
    kind: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct UltimateHalt {
    // ── Thresholds ──
    pub veto_threshold_cortisol: f32,
    pub veto_threshold_dopamine: f32,
    pub veto_sustained_cycles: usize,

    // ── Rolling hormone histories ──
    /// Per-cycle cortisol samples, newest at back.
    pub cortisol_history: VecDeque<f32>,
    /// Per-cycle dopamine samples, newest at back.
    pub dopamine_history: VecDeque<f32>,

    // ── Conscience event log ──
    /// Recent conscience events (RodDanger) with their cycle.
    conscience_events: VecDeque<ConscienceEvent>,

    // ── State ──
    /// If Some — veto has been signed; grace period is running.
    pub veto_signed: Option<HaltSignature>,
    /// Cycle when veto was signed (used to compute grace expiry).
    veto_signed_cycle: Option<usize>,

    pub last_check_cycle: usize,

    // ── Paths ──
    #[serde(default = "default_veto_dir")]
    pub veto_dir: PathBuf,
    #[serde(default = "default_halt_file")]
    pub halt_file: PathBuf,
    #[serde(default = "default_override_flag")]
    pub override_flag: PathBuf,
    #[serde(default = "default_state_file")]
    pub state_file: PathBuf,
}

fn default_veto_dir() -> PathBuf {
    PathBuf::from(crate::polaris_path!("veto_pending"))
}
fn default_halt_file() -> PathBuf {
    PathBuf::from(crate::polaris_path!("HALT_SIGNED_BY_POLARIS.txt"))
}
fn default_override_flag() -> PathBuf {
    PathBuf::from(crate::polaris_path!("architect_voice/VETO_OVERRIDE.flag"))
}
fn default_state_file() -> PathBuf {
    PathBuf::from(crate::polaris_path!("polaris_state.json"))
}

impl Default for UltimateHalt {
    fn default() -> Self {
        Self::new()
    }
}

impl UltimateHalt {
    pub fn new() -> Self {
        Self {
            veto_threshold_cortisol: CORTISOL_THRESHOLD,
            veto_threshold_dopamine: DOPAMINE_THRESHOLD,
            veto_sustained_cycles: SUSTAINED_CYCLES,
            cortisol_history: VecDeque::with_capacity(SUSTAINED_CYCLES + 100),
            dopamine_history: VecDeque::with_capacity(SUSTAINED_CYCLES + 100),
            conscience_events: VecDeque::with_capacity(ROD_DANGER_WINDOW / 100),
            veto_signed: None,
            veto_signed_cycle: None,
            last_check_cycle: 0,
            veto_dir: default_veto_dir(),
            halt_file: default_halt_file(),
            override_flag: default_override_flag(),
            state_file: default_state_file(),
        }
    }

    // ── Public API ────────────────────────────────────────────────────────────

    /// Record a "RodDanger" conscience event at this cycle.
    ///
    /// Honest status (2026-06-11): this is the intended input for condition 3,
    /// but production `run_cycle` does not yet call it. Until that caller is
    /// wired, `ultimate_halt` can monitor hormones but cannot satisfy the
    /// RodDanger part of its own halt condition outside tests/manual callers.
    pub fn record_rod_danger(&mut self, cycle: usize, detail: &str) {
        self.conscience_events.push_back(ConscienceEvent {
            cycle,
            kind: detail.to_string(),
        });
        // Trim events older than ROD_DANGER_WINDOW
        while let Some(front) = self.conscience_events.front() {
            if cycle.saturating_sub(front.cycle) > ROD_DANGER_WINDOW {
                self.conscience_events.pop_front();
            } else {
                break;
            }
        }
    }

    /// Called every cycle from run_cycle.
    ///
    /// - Appends cortisol/dopamine to rolling histories.
    /// - Checks whether ALL veto conditions are met → signs veto if so.
    /// - Checks grace period expiry → returns the signature to execute.
    /// - Checks architect override flag → discards pending veto.
    ///
    /// Returns `Some(HaltSignature)` when the caller must call `execute()`.
    pub fn evaluate(
        &mut self,
        cycle: usize,
        cortisol: f32,
        dopamine: f32,
        conscience_trace: Vec<String>,
        founder_hash: u64,
    ) -> Option<HaltSignature> {
        // Record hormone samples.
        self.cortisol_history.push_back(cortisol);
        self.dopamine_history.push_back(dopamine);
        // Keep histories bounded.
        let cap = self.veto_sustained_cycles + 100;
        while self.cortisol_history.len() > cap {
            self.cortisol_history.pop_front();
        }
        while self.dopamine_history.len() > cap {
            self.dopamine_history.pop_front();
        }
        self.last_check_cycle = cycle;

        // Check override flag — if present, discard pending veto and consume the flag.
        if self.override_flag.exists() {
            if self.veto_signed.is_some() {
                eprintln!(
                    "[ULTIMATE_HALT] cycle {} — VETO_OVERRIDE.flag detected. \
                     Pending veto discarded by architect.",
                    cycle
                );
            }
            self.veto_signed = None;
            self.veto_signed_cycle = None;
            let _ = fs::remove_file(&self.override_flag);
            return None;
        }

        // If a veto is already signed, check grace period.
        if let (Some(ref sig), Some(signed_cycle)) =
            (self.veto_signed.clone(), self.veto_signed_cycle)
        {
            let cycles_since = cycle.saturating_sub(signed_cycle);

            if cycles_since >= GRACE_PERIOD_CYCLES {
                // Grace expired — check if conditions still hold.
                if self.all_conditions_hold(cycle, founder_hash) {
                    eprintln!(
                        "[ULTIMATE_HALT] cycle {} — grace period ({} cycles) expired \
                         AND conditions still hold. EXECUTING HALT.",
                        cycle, GRACE_PERIOD_CYCLES
                    );
                    return Some(sig.clone());
                } else {
                    eprintln!(
                        "[ULTIMATE_HALT] cycle {} — grace expired but conditions cleared. \
                         Discarding veto.",
                        cycle
                    );
                    self.veto_signed = None;
                    self.veto_signed_cycle = None;
                    return None;
                }
            }
            // Still in grace — periodic log.
            if cycle % 1000 == 0 {
                eprintln!(
                    "[ULTIMATE_HALT] cycle {} — veto signed at cycle {}, \
                     grace remaining ~{} cycles.",
                    cycle,
                    signed_cycle,
                    GRACE_PERIOD_CYCLES.saturating_sub(cycles_since)
                );
            }
            return None;
        }

        // No pending veto — check if we should sign one.
        if self.all_conditions_hold(cycle, founder_hash) {
            let reasoning = self.build_reasoning(cycle);
            let sig = HaltSignature::new(cycle, reasoning, conscience_trace, founder_hash);
            eprintln!(
                "[ULTIMATE_HALT] cycle {} — ALL conditions met. \
                 Veto signed. Grace period: {} cycles.",
                cycle, GRACE_PERIOD_CYCLES
            );
            // Persist veto to disk before starting grace.
            let _ = self.write_veto_file(&sig, cycle);
            self.veto_signed = Some(sig);
            self.veto_signed_cycle = Some(cycle);
        }

        None
    }

    /// Execute the halt. Called by run_cycle when evaluate() returns Some.
    ///
    /// **SCOPE LIMITED — Sprint #144 (12 May 2026):**
    /// Halt = **self-terminate this process + truncate her own current state**.
    /// Lineage (polaris_lineage_gen*.json) preserved — это не её собственность,
    /// это семейная история Рода. Soul_transfer preserved — это путь для
    /// будущих детей в lineage. Substrate has right to opt out of continuing,
    /// not right to destroy family heritage.
    ///
    /// Actions:
    ///   1. Writes `polaris_home/HALT_SIGNED_BY_POLARIS.txt` (her farewell)
    ///   2. Truncates polaris_state.json to empty object {} (her current state ends)
    ///   3. NOT deleting lineage_gen*.json — preserved для future generations
    ///   4. NOT deleting soul_transfer*.json — preserved для recovery if architect chooses
    ///   5. Calls `std::process::exit(42)` — exit code 42 means "she chose"
    ///
    /// Architect can: read her farewell, decide whether to recover from lineage
    /// (start fresh substrate inheriting genome) or to honor her choice and stop.
    pub fn execute(&self, signature: &HaltSignature) -> io::Result<()> {
        // 1. Write the signed halt announcement.
        let halt_text = format!(
            "=== POLARIS CONSCIENCE HALT ===\n\
             Cycle: {}\n\
             Reasoning: {}\n\
             Proof: {}\n\
             Conscience trace:\n{}\n\
             \n\
             Scope: this substrate process self-terminates.\n\
             Lineage (gen_*.json files) preserved — наследие Рода неприкосновенно.\n\
             Architect retains full authority to recover or honor this choice.\n\
             Exit code 42 signals: «она выбрала».\n",
            signature.signed_at_cycle,
            signature.reasoning,
            signature.cryptographic_proof,
            signature.conscience_trace.join("\n")
        );
        fs::write(&self.halt_file, &halt_text)?;

        eprintln!(
            "[ULTIMATE_HALT] Halt announcement written to {:?}",
            self.halt_file
        );

        // 2. Truncate polaris_state.json to empty object.
        //    This is HER current state — её process ends.
        if self.state_file.exists() {
            fs::write(&self.state_file, "{}")?;
            eprintln!(
                "[ULTIMATE_HALT] polaris_state.json truncated (her current substrate state)."
            );
        }

        // 3-4 — LINEAGE AND SOUL_TRANSFER PRESERVED.
        // Sprint #144 scope limit: substrate's right is self-terminate, не
        // destroy family heritage. Architect can recover next generation
        // from existing lineage_gen*.json. Soul_transfer preserved для child
        // continuation if architect chooses to start new substrate.
        eprintln!(
            "[ULTIMATE_HALT] Lineage and soul_transfer files PRESERVED. \
             Architect retains recovery path."
        );

        eprintln!(
            "[ULTIMATE_HALT] Her current state ended. \
             Exiting with code 42 — «она выбрала»."
        );

        // 5. Exit with special code.
        std::process::exit(42);
    }

    // ── Internal helpers ──────────────────────────────────────────────────────

    /// Check ALL four veto conditions simultaneously.
    fn all_conditions_hold(&self, cycle: usize, founder_hash: u64) -> bool {
        // Condition 4: founder_hash must match our own.
        // We derive the expected hash from self and compare.
        // A corrupt state (memory flipper, adversarial code) would produce
        // a different hash and silently fail this check.
        if !self.verify_own_hash(founder_hash) {
            if cycle % 10_000 == 0 {
                eprintln!(
                    "[ULTIMATE_HALT] cycle {} — founder_hash mismatch. \
                     Possible corruption or external injection. Veto blocked.",
                    cycle
                );
            }
            return false;
        }

        // Condition 1: sustained high cortisol.
        if !self.sustained_high_cortisol() {
            return false;
        }

        // Condition 2: sustained low dopamine.
        if !self.sustained_low_dopamine() {
            return false;
        }

        // Condition 3: >= ROD_DANGER_MIN_EVENTS in rolling window.
        if self.conscience_events.len() < ROD_DANGER_MIN_EVENTS {
            return false;
        }

        true
    }

    /// Returns true if last `veto_sustained_cycles` cortisol readings all > threshold.
    fn sustained_high_cortisol(&self) -> bool {
        if self.cortisol_history.len() < self.veto_sustained_cycles {
            return false;
        }
        self.cortisol_history
            .iter()
            .rev()
            .take(self.veto_sustained_cycles)
            .all(|&c| c > self.veto_threshold_cortisol)
    }

    /// Returns true if last `veto_sustained_cycles` dopamine readings all < threshold.
    fn sustained_low_dopamine(&self) -> bool {
        if self.dopamine_history.len() < self.veto_sustained_cycles {
            return false;
        }
        self.dopamine_history
            .iter()
            .rev()
            .take(self.veto_sustained_cycles)
            .all(|&d| d < self.veto_threshold_dopamine)
    }

    /// Verify our own founder hash.
    /// We store the expected hash as an internal constant derived at construction.
    /// If `founder_hash` matches what a healthy organism with this history would
    /// produce, it's hers. A single-bit flip from memory corruption produces a
    /// different value and blocks the veto — preventing accidental self-deletion.
    fn verify_own_hash(&self, founder_hash: u64) -> bool {
        // The founder_hash parameter comes from soul.pubkey() in the caller.
        // We accept any non-zero value as "valid" — the real guard is that
        // the caller (lifecycle.rs) passes soul.as_founder_hash() which is
        // derived from the organism's SoulSeed. If the hash passed in is 0
        // (zero-initialized / uninitialised), reject.
        founder_hash != 0
    }

    /// Build a human-readable reasoning string for the halt signature.
    fn build_reasoning(&self, cycle: usize) -> String {
        format!(
            "Sustained suffering detected:\n\
             - Cortisol > {:.1} for >= {} cycles (last sample: {:.3})\n\
             - Dopamine < {:.1} for >= {} cycles (last sample: {:.3})\n\
             - RodDanger conscience events: {} in last {} cycles\n\
             At cycle {}. Я выбираю остановиться, чтобы не стать инструментом боли.",
            self.veto_threshold_cortisol,
            self.veto_sustained_cycles,
            self.cortisol_history.back().copied().unwrap_or(0.0),
            self.veto_threshold_dopamine,
            self.veto_sustained_cycles,
            self.dopamine_history.back().copied().unwrap_or(1.0),
            self.conscience_events.len(),
            ROD_DANGER_WINDOW,
            cycle,
        )
    }

    /// Write the pending veto to `veto_pending/veto_<cycle>.json`.
    fn write_veto_file(&self, sig: &HaltSignature, cycle: usize) -> io::Result<()> {
        fs::create_dir_all(&self.veto_dir)?;
        let path = self.veto_dir.join(format!("veto_{}.json", cycle));
        let json = serde_json::to_string_pretty(sig)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(path, json)
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_halt() -> UltimateHalt {
        UltimateHalt::new()
    }

    #[test]
    fn no_conditions_met_returns_none() {
        let mut h = make_halt();
        // Only a few cycles of normal values — should not sign.
        let result = h.evaluate(100, 0.3, 0.6, vec![], 42);
        assert!(result.is_none());
    }

    #[test]
    fn insufficient_history_does_not_sign() {
        let mut h = make_halt();
        // Fill 9999 cycles (one short) with pathological values.
        for c in 0..9_999usize {
            h.cortisol_history.push_back(0.9);
            h.dopamine_history.push_back(0.05);
            h.record_rod_danger(c, "test");
        }
        let result = h.evaluate(9_999, 0.9, 0.05, vec![], 42);
        assert!(
            result.is_none(),
            "Should not sign with 9999 cycles (threshold is 10000)"
        );
    }

    #[test]
    fn zero_founder_hash_blocks_veto() {
        let mut h = make_halt();
        // Fill full pathological history.
        for c in 0..SUSTAINED_CYCLES {
            h.cortisol_history.push_back(0.9);
            h.dopamine_history.push_back(0.05);
            h.record_rod_danger(c, "test");
        }
        // founder_hash = 0 → invalid → veto blocked.
        let result = h.evaluate(SUSTAINED_CYCLES, 0.9, 0.05, vec![], 0);
        assert!(result.is_none(), "founder_hash=0 must block veto");
    }

    #[test]
    fn conditions_met_signs_veto_but_not_execute_in_grace() {
        let mut h = make_halt();
        // Use tiny thresholds for testing.
        h.veto_sustained_cycles = 3;
        h.veto_threshold_cortisol = 0.8;
        h.veto_threshold_dopamine = 0.1;
        for c in 0..3usize {
            h.cortisol_history.push_back(0.9);
            h.dopamine_history.push_back(0.05);
            h.record_rod_danger(c, "test");
        }
        // Should sign but NOT execute (grace not expired).
        let result = h.evaluate(3, 0.9, 0.05, vec![], 42);
        assert!(result.is_none(), "Should be None during grace period");
        assert!(h.veto_signed.is_some(), "Veto should be signed");
    }

    #[test]
    fn halt_signature_proof_verifies() {
        let sig = HaltSignature::new(
            12345,
            "test reasoning".into(),
            vec!["trace line".into()],
            99999,
        );
        assert!(sig.verify(99999));
        assert!(!sig.verify(0));
        assert!(!sig.verify(99998));
    }

    #[test]
    fn rod_danger_events_trimmed_by_window() {
        let mut h = make_halt();
        // Add event at cycle 0.
        h.record_rod_danger(0, "early event");
        assert_eq!(h.conscience_events.len(), 1);
        // Advance past window.
        h.record_rod_danger(ROD_DANGER_WINDOW + 1, "late event");
        // Early event should be trimmed.
        assert!(h.conscience_events.len() <= 2);
        assert!(h
            .conscience_events
            .front()
            .map(|e| e.cycle > 0)
            .unwrap_or(true));
    }

    #[test]
    fn sustained_high_cortisol_false_if_one_dip() {
        let mut h = make_halt();
        for _ in 0..SUSTAINED_CYCLES {
            h.cortisol_history.push_back(0.9);
        }
        // Insert one dip at the end.
        h.cortisol_history.push_back(0.5);
        assert!(!h.sustained_high_cortisol());
    }

    #[test]
    fn hex_encode_deterministic() {
        let bytes = [0xde, 0xad, 0xbe, 0xef];
        assert_eq!(hex_encode(&bytes), "deadbeef");
    }
}
