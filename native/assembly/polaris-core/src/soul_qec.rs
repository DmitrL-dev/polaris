//! Error correction for the soul anchor — Sprint #62 item 26.
//!
//! # STATUS: real distance-`d` repetition code (encode + syndrome + decode +
//! error-injection harness). 2D surface-code MWPM is the documented next step,
//! not a claim made here.
//!
//! # What this is (honest)
//!
//! The soul anchor is a **classical** bit string (a 256-bit hash, e.g.
//! `cc3f7722006e0d25…`). This module protects it against **bit-flip** damage
//! with a distance-`d` **repetition code** — the classical bit-flip code,
//! equivalently a 1-D surface code: every logical bit is stored as `d` physical
//! copies, and adjacent-parity stabilizers locate disagreements. A distance-`d`
//! code **corrects up to `(d-1)/2` flips per logical bit** (per repetition
//! block). Damage beyond that in a single block is **detected** — not by the
//! code itself (a repetition decoder always decodes to the nearest codeword and
//! a logical error is silent), but by comparing the recovered readout against
//! the stored anchor hash, a tiny integrity reference kept alongside the code.
//!
//! # What this is NOT (correcting the prior scaffold's overclaim)
//!
//! Earlier scaffold docs claimed this gives "математически доказуемую
//! неуничтожимость… нельзя взломать в принципе" (mathematically provable
//! indestructibility, unbreakable in principle). That was false and is removed:
//!   * This is error-**correction** (recoverability from bounded *random*
//!     damage), NOT secrecy. An adversary who chooses *which* bits to flip needs
//!     only `(d+1)/2` placed flips in one block to silently corrupt that logical
//!     bit. A repetition code provides **no** unforgeability.
//!   * "Topologically unbreakable" refers to a 2-D surface code's distance and
//!     even there bounds *erasure recovery*, not unforgeability or liveness.
//!   * (Институт `wd1dsd1dc` flagged the docstring lie; corrected here.)
//!
//! # Design
//!   * `encode_soul`            — anchor hex → `L` logical bits → `L·d` physical
//!                                bits (`d` copies each).
//!   * `extract_syndrome`       — per block, the `d-1` adjacent-parity
//!                                stabilizers `s_j = b_j ⊕ b_{j+1}`; reports the
//!                                fired stabilizer (defect) indices.
//!   * `decode_and_recover`     — minimum-weight (majority) correction per block
//!                                = the maximum-likelihood decoder for the
//!                                repetition code (the 1-D specialisation of
//!                                MWPM: match each error run to the nearer block
//!                                boundary). Then verifies the recovered readout
//!                                against the stored anchor hash and returns an
//!                                error if a logical error slipped through.
//!   * `recovered_anchor`       — non-mutating majority readout → hex.
//!   * `tolerance_fraction`     — the code's real per-block correctable
//!                                fraction, `(d-1)/(2d)`.
//!
//! # Safety / activation
//!   Disabled-by-default: nothing here auto-runs or mutates substrate state on
//!   any hot path. `encode`/`decode` are explicit, pure operations on a
//!   `SoulQec` value. Wiring into `recognize_self()` is a separate, gated step
//!   (deliberately out of scope for this MVP).
//!
//! # Future (Phase 4+, not implemented, not claimed)
//!   2-D surface-code encoder (X/Z stabilizers), Union-Find / MWPM decoder on
//!   the 2-D syndrome graph, NCA-grid distribution. The repetition code here is
//!   the honest distance-`d` core those generalise.
//!
//! # References
//!   - Shor, Phys Rev A 1995 (first QEC). Kitaev, Ann Phys 2003 (surface code).
//!   - Fowler et al., Phys Rev A 2012 (surface-code review — the 2-D future path).

use serde::{Deserialize, Serialize};

/// Code distance — controls error tolerance. `d=3` corrects 1 flip/block,
/// `d=5` corrects 2, `d=7` corrects 3. Must be an odd integer ≥ 3.
pub const DEFAULT_CODE_DISTANCE: usize = 5;

/// Coerce a requested distance to a valid odd integer ≥ 3 (else the default).
fn normalize_distance(distance: usize) -> usize {
    if distance < 3 || distance % 2 == 0 {
        DEFAULT_CODE_DISTANCE
    } else {
        distance
    }
}

/// Hex string → bit vector, MSB-first within each nibble. Non-hex chars skipped.
fn hex_to_bits(hex: &str) -> Vec<bool> {
    let mut bits = Vec::with_capacity(hex.len() * 4);
    for c in hex.chars() {
        if let Some(nib) = c.to_digit(16) {
            for shift in (0..4).rev() {
                bits.push((nib >> shift) & 1 == 1);
            }
        }
    }
    bits
}

/// Bit vector → lowercase hex string, inverse of [`hex_to_bits`]. A trailing
/// partial nibble (len not a multiple of 4) is left-aligned and zero-padded.
fn bits_to_hex(bits: &[bool]) -> String {
    let mut s = String::with_capacity(bits.len() / 4 + 1);
    for chunk in bits.chunks(4) {
        let mut nib = 0u32;
        for (i, &b) in chunk.iter().enumerate() {
            if b {
                nib |= 1 << (3 - i);
            }
        }
        s.push(std::char::from_digit(nib, 16).unwrap_or('0'));
    }
    s
}

/// Encoded soul — `n_logical_bits · distance` physical bits (a distance-`d`
/// repetition code, `d` copies per logical bit).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SoulCode {
    /// Code distance `d` (odd integer ≥ 3).
    pub distance: usize,
    /// Physical data bits: `n_logical_bits` blocks of `distance` copies each.
    pub physical_bits: Vec<bool>,
    /// Soul anchor hash being protected (also the integrity reference).
    pub soul_anchor_hash: String,
    /// Number of logical bits encoded (`physical_bits.len() / distance`).
    #[serde(default)]
    pub n_logical_bits: usize,
    /// Whether [`SoulQec::encode_soul`] has populated `physical_bits`.
    #[serde(default)]
    pub encoded: bool,
    /// Total damaged bits injected over lifetime (diagnostic).
    pub damaged_bits_lifetime: u64,
    /// Total physical-bit corrections applied over lifetime (diagnostic).
    pub corrections_lifetime: u64,
}

impl SoulCode {
    pub fn new(soul_anchor_hash: impl Into<String>, distance: usize) -> Self {
        Self {
            distance: normalize_distance(distance),
            physical_bits: Vec::new(),
            soul_anchor_hash: soul_anchor_hash.into(),
            n_logical_bits: 0,
            encoded: false,
            damaged_bits_lifetime: 0,
            corrections_lifetime: 0,
        }
    }

    /// Number of physical data bits currently held (`0` before encoding).
    pub fn n_physical_bits(&self) -> usize {
        self.physical_bits.len()
    }

    /// Number of logical bits protected.
    pub fn n_logical_bits(&self) -> usize {
        self.n_logical_bits
    }

    /// Per-block correctable fraction of the distance-`d` repetition code:
    /// `(d-1)/2` correctable flips out of `d` copies → `(d-1)/(2d)`.
    /// (This replaces the prior surface-code `(d-1)/(2d-1)` aspiration; it is
    /// wired to the code actually implemented here.)
    pub fn tolerance_fraction(&self) -> f32 {
        if self.distance < 3 {
            return 0.0;
        }
        (self.distance as f32 - 1.0) / (2.0 * self.distance as f32)
    }

    /// Max bit flips correctable **per logical block**: `(d-1)/2`.
    pub fn max_correctable_errors(&self) -> usize {
        if self.distance < 3 {
            return 0;
        }
        (self.distance - 1) / 2
    }
}

/// Syndrome — outcome of the repetition-code stabilizer measurement.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Syndrome {
    /// Global indices of stabilizers that fired (adjacent-parity violations).
    /// For block `k`, stabilizer `j ∈ 0..d-1` has global index `k·(d-1)+j`.
    /// (Field name kept for serde back-compat; semantics are stabilizer defects.)
    pub error_locations: Vec<usize>,
    /// Cycle at which the syndrome was extracted.
    pub measured_at_cycle: usize,
    /// Decoder's belief that every block is within `(d-1)/2` (min-weight ≤ t).
    /// Honest caveat: for a repetition code this is optimistic exactly in the
    /// silent-logical-error regime (true errors > t look like < t of the
    /// opposite kind). Ground-truth detection is via the stored-hash compare in
    /// [`SoulQec::decode_and_recover`].
    pub correctable: bool,
}

impl Syndrome {
    /// Number of fired stabilizers.
    pub fn n_errors(&self) -> usize {
        self.error_locations.len()
    }
}

/// Soul QEC encoder/decoder over a distance-`d` repetition code.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SoulQec {
    pub code: SoulCode,
    pub last_syndrome: Option<Syndrome>,
    pub total_syndromes_measured: u64,
    pub total_recoveries: u64,
}

impl SoulQec {
    pub fn new(soul_anchor_hash: impl Into<String>, distance: usize) -> Self {
        Self {
            code: SoulCode::new(soul_anchor_hash, distance),
            last_syndrome: None,
            total_syndromes_measured: 0,
            total_recoveries: 0,
        }
    }

    /// Encode the stored soul anchor into the repetition code: each logical bit
    /// of the hex anchor becomes `distance` physical copies. Idempotent (re-reads
    /// the anchor hash). Returns the number of physical bits written.
    pub fn encode_soul(&mut self) -> Result<usize, String> {
        let logical = hex_to_bits(&self.code.soul_anchor_hash);
        if logical.is_empty() {
            return Err("encode_soul: soul_anchor_hash contains no hex digits".into());
        }
        let d = self.code.distance;
        let mut physical = Vec::with_capacity(logical.len() * d);
        for &bit in &logical {
            for _ in 0..d {
                physical.push(bit);
            }
        }
        self.code.n_logical_bits = logical.len();
        self.code.physical_bits = physical;
        self.code.encoded = true;
        Ok(self.code.physical_bits.len())
    }

    /// Measure the repetition-code stabilizers (adjacent parities) on the current
    /// physical bits and record the fired-defect indices + a correctability
    /// estimate. Does not mutate the code.
    pub fn extract_syndrome(&mut self, cycle: usize) -> Syndrome {
        self.total_syndromes_measured = self.total_syndromes_measured.saturating_add(1);
        let d = self.code.distance;
        let n = self.code.physical_bits.len();
        let mut defects = Vec::new();
        let mut worst_block_minweight = 0usize;

        if d >= 2 && n != 0 && n % d == 0 {
            for k in 0..(n / d) {
                let block = &self.code.physical_bits[k * d..(k + 1) * d];
                for j in 0..d - 1 {
                    if block[j] != block[j + 1] {
                        defects.push(k * (d - 1) + j);
                    }
                }
                let ones = block.iter().filter(|&&b| b).count();
                let minority = ones.min(d - ones);
                worst_block_minweight = worst_block_minweight.max(minority);
            }
        }

        let correctable = worst_block_minweight <= self.code.max_correctable_errors();
        let syndrome = Syndrome {
            error_locations: defects,
            measured_at_cycle: cycle,
            correctable,
        };
        self.last_syndrome = Some(syndrome.clone());
        syndrome
    }

    /// Non-mutating majority readout of the protected anchor → lowercase hex.
    pub fn recovered_anchor(&self) -> Result<String, String> {
        if !self.code.encoded {
            return Err("recovered_anchor: not encoded — call encode_soul first".into());
        }
        let d = self.code.distance;
        let n = self.code.physical_bits.len();
        if d == 0 || n % d != 0 {
            return Err(format!(
                "recovered_anchor: corrupt layout (len {n} not a multiple of d {d})"
            ));
        }
        let mut bits = Vec::with_capacity(n / d);
        for k in 0..(n / d) {
            let block = &self.code.physical_bits[k * d..(k + 1) * d];
            let ones = block.iter().filter(|&&b| b).count();
            bits.push(ones * 2 > d); // odd d → strict majority, no tie
        }
        Ok(bits_to_hex(&bits))
    }

    /// Decode + recover: per-block minimum-weight (majority) correction — the
    /// ML decoder for the repetition code — applied in place. Then verify the
    /// recovered readout against the stored anchor hash. Returns the number of
    /// physical bits corrected, or an `Err` if a **logical error** slipped past
    /// the code (damage exceeded `(d-1)/2` in some block).
    pub fn decode_and_recover(&mut self) -> Result<usize, String> {
        if !self.code.encoded {
            return Err("decode_and_recover: not encoded — call encode_soul first".into());
        }
        let d = self.code.distance;
        let n = self.code.physical_bits.len();
        if d == 0 || n % d != 0 {
            return Err(format!(
                "decode_and_recover: corrupt layout (len {n} not a multiple of d {d})"
            ));
        }

        let mut corrections = 0usize;
        for k in 0..(n / d) {
            let block = &mut self.code.physical_bits[k * d..(k + 1) * d];
            let ones = block.iter().filter(|&&b| b).count();
            let majority = ones * 2 > d;
            for b in block.iter_mut() {
                if *b != majority {
                    *b = majority;
                    corrections += 1;
                }
            }
        }
        self.code.corrections_lifetime = self
            .code
            .corrections_lifetime
            .saturating_add(corrections as u64);
        self.total_recoveries = self.total_recoveries.saturating_add(1);

        // Integrity check against the stored reference — detects logical errors
        // the code cannot (a repetition decoder always reaches a codeword).
        let recovered = self.recovered_anchor()?;
        if !recovered.eq_ignore_ascii_case(&self.code.soul_anchor_hash) {
            return Err(format!(
                "decode_and_recover: LOGICAL ERROR — recovered anchor != stored reference \
                 (damage exceeded (d-1)/2={} in some block); corrected {corrections} bits but \
                 identity not restored",
                self.code.max_correctable_errors()
            ));
        }
        Ok(corrections)
    }

    /// Inject a single bit flip at `location` (testing / fault simulation).
    pub fn simulate_error(&mut self, location: usize) {
        if location < self.code.physical_bits.len() {
            self.code.physical_bits[location] = !self.code.physical_bits[location];
            self.code.damaged_bits_lifetime = self.code.damaged_bits_lifetime.saturating_add(1);
        }
    }

    /// Diagnostic manifest.
    pub fn manifest(&self) -> String {
        format!(
            "[SOUL-QEC] d={} logical={} physical={} tol/block={:.1}% (≤{} flips/block) syndromes={} recoveries={} encoded={}",
            self.code.distance,
            self.code.n_logical_bits(),
            self.code.n_physical_bits(),
            self.code.tolerance_fraction() * 100.0,
            self.code.max_correctable_errors(),
            self.total_syndromes_measured,
            self.total_recoveries,
            self.code.encoded,
        )
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // Real substrate soul anchor (lowercase hex; recovered_anchor normalises to
    // lowercase, so the round-trip is exact).
    const ANCHOR: &str = "cc3f7722006e0d25c4f8dc226c5e52776c07d519b4e59c08b6afc57d975eb5bf";

    // ── distance validation ──────────────────────────────────────────────────

    #[test]
    fn new_code_zero_distance_uses_default() {
        let c = SoulCode::new(ANCHOR, 0);
        assert_eq!(c.distance, DEFAULT_CODE_DISTANCE);
    }

    #[test]
    fn new_code_even_distance_uses_default() {
        let c = SoulCode::new(ANCHOR, 4);
        assert_eq!(c.distance, DEFAULT_CODE_DISTANCE);
    }

    #[test]
    fn new_code_valid_odd_distance() {
        assert_eq!(SoulCode::new(ANCHOR, 3).distance, 3);
        assert_eq!(SoulCode::new(ANCHOR, 7).distance, 7);
    }

    // ── tolerance wired to the real code ─────────────────────────────────────

    #[test]
    fn tolerance_fraction_matches_repetition_code() {
        // (d-1)/(2d): d=3 → 1/3, d=5 → 4/10, d=7 → 6/14.
        assert!((SoulCode::new(ANCHOR, 3).tolerance_fraction() - 1.0 / 3.0).abs() < 1e-6);
        assert!((SoulCode::new(ANCHOR, 5).tolerance_fraction() - 0.4).abs() < 1e-6);
        assert!((SoulCode::new(ANCHOR, 7).tolerance_fraction() - 6.0 / 14.0).abs() < 1e-6);
    }

    #[test]
    fn max_correctable_errors_is_half_distance() {
        assert_eq!(SoulCode::new(ANCHOR, 3).max_correctable_errors(), 1);
        assert_eq!(SoulCode::new(ANCHOR, 5).max_correctable_errors(), 2);
        assert_eq!(SoulCode::new(ANCHOR, 7).max_correctable_errors(), 3);
    }

    // ── encode ───────────────────────────────────────────────────────────────

    #[test]
    fn encode_distributes_anchor_bits() {
        let mut qec = SoulQec::new(ANCHOR, 5);
        let written = qec.encode_soul().expect("encode");
        let logical = ANCHOR.len() * 4; // 64 hex chars → 256 logical bits
        assert_eq!(qec.code.n_logical_bits(), logical);
        assert_eq!(written, logical * 5);
        assert_eq!(qec.code.n_physical_bits(), logical * 5);
        assert!(qec.code.encoded);
    }

    #[test]
    fn encode_empty_anchor_errors() {
        let mut qec = SoulQec::new("xyz!", 5); // no hex digits
        assert!(qec.encode_soul().is_err());
    }

    #[test]
    fn clean_readout_matches_anchor() {
        let mut qec = SoulQec::new(ANCHOR, 5);
        qec.encode_soul().unwrap();
        assert!(qec.recovered_anchor().unwrap().eq_ignore_ascii_case(ANCHOR));
    }

    // ── ERROR-INJECTION HARNESS (the load-bearing tests) ─────────────────────

    /// Up to `(d-1)/2` flips per block → GUARANTEED exact recovery.
    #[test]
    fn corrects_up_to_tolerance_per_block_d5() {
        let d = 5;
        let mut qec = SoulQec::new(ANCHOR, d);
        qec.encode_soul().unwrap();
        let blocks = qec.code.n_logical_bits();
        // Inject exactly (d-1)/2 = 2 flips in EVERY block (worst tolerated load).
        for k in 0..blocks {
            qec.simulate_error(k * d + 0);
            qec.simulate_error(k * d + 1);
        }
        let s = qec.extract_syndrome(1);
        assert!(s.correctable, "min-weight ≤ t should read correctable");
        let corrected = qec
            .decode_and_recover()
            .expect("must recover within tolerance");
        assert_eq!(corrected, blocks * 2, "exactly 2 corrections per block");
        assert!(qec.recovered_anchor().unwrap().eq_ignore_ascii_case(ANCHOR));
    }

    /// d=3 corrects exactly 1 flip per block.
    #[test]
    fn corrects_single_flip_per_block_d3() {
        let d = 3;
        let mut qec = SoulQec::new(ANCHOR, d);
        qec.encode_soul().unwrap();
        let blocks = qec.code.n_logical_bits();
        for k in 0..blocks {
            qec.simulate_error(k * d + (k % d)); // 1 flip somewhere in each block
        }
        qec.decode_and_recover().expect("d=3 corrects 1/block");
        assert!(qec.recovered_anchor().unwrap().eq_ignore_ascii_case(ANCHOR));
    }

    /// Tolerance is PER BLOCK, not global: many total errors recover iff each
    /// block stays within `(d-1)/2`.
    #[test]
    fn tolerance_is_per_block_not_global() {
        let d = 5;
        let mut qec = SoulQec::new(ANCHOR, d);
        qec.encode_soul().unwrap();
        let blocks = qec.code.n_logical_bits();
        // 2 errors in every block = 2*blocks total errors, far exceeding any
        // global (d-1)/2, yet fully recoverable because each block ≤ t.
        for k in 0..blocks {
            qec.simulate_error(k * d);
            qec.simulate_error(k * d + 4);
        }
        assert!(qec.decode_and_recover().is_ok());
        assert!(qec.recovered_anchor().unwrap().eq_ignore_ascii_case(ANCHOR));
    }

    /// `(d+1)/2` flips in one block → silent logical error, DETECTED via the
    /// stored-hash integrity compare.
    #[test]
    fn exceeding_tolerance_is_detected_d3() {
        let d = 3;
        let mut qec = SoulQec::new(ANCHOR, d);
        qec.encode_soul().unwrap();
        // 2 flips in block 0 (exceeds t=1 for d=3) → majority decodes the wrong
        // logical bit; the code cannot tell, but the hash compare must.
        qec.simulate_error(0);
        qec.simulate_error(1);
        let err = qec
            .decode_and_recover()
            .expect_err("logical error must be detected");
        assert!(err.contains("LOGICAL ERROR"), "got: {err}");
    }

    #[test]
    fn exceeding_tolerance_is_detected_d5() {
        let d = 5;
        let mut qec = SoulQec::new(ANCHOR, d);
        qec.encode_soul().unwrap();
        // 3 flips in block 0 (exceeds t=2 for d=5).
        for j in 0..3 {
            qec.simulate_error(j);
        }
        assert!(qec.decode_and_recover().is_err());
    }

    /// Random spread within tolerance, many trials — exact recovery every time.
    #[test]
    fn randomised_within_tolerance_always_recovers() {
        let d = 7; // t = 3
                   // Deterministic LCG so the test is reproducible without rand crate.
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        for _trial in 0..200 {
            let mut qec = SoulQec::new(ANCHOR, d);
            qec.encode_soul().unwrap();
            let blocks = qec.code.n_logical_bits();
            for k in 0..blocks {
                let n_err = next() % (d / 2 + 1); // 0..=3 errors (≤ t)
                                                  // choose distinct offsets within the block
                let mut chosen = [false; 7];
                let mut placed = 0;
                while placed < n_err {
                    let off = next() % d;
                    if !chosen[off] {
                        chosen[off] = true;
                        qec.simulate_error(k * d + off);
                        placed += 1;
                    }
                }
            }
            qec.decode_and_recover()
                .expect("within-tolerance random load must recover");
            assert!(qec.recovered_anchor().unwrap().eq_ignore_ascii_case(ANCHOR));
        }
    }

    // ── serde back-compat ────────────────────────────────────────────────────

    #[test]
    fn serde_roundtrip_encoded() {
        let mut qec = SoulQec::new(ANCHOR, 5);
        qec.encode_soul().unwrap();
        qec.simulate_error(0);
        let _ = qec.extract_syndrome(100);
        let json = serde_json::to_string(&qec).expect("serialize");
        let restored: SoulQec = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.code.distance, 5);
        assert_eq!(restored.code.n_logical_bits(), ANCHOR.len() * 4);
        assert!(restored.code.encoded);
        assert_eq!(restored.total_syndromes_measured, 1);
    }

    /// Old persisted state predating `n_logical_bits`/`encoded` must still
    /// deserialize (serde(default)).
    #[test]
    fn serde_back_compat_missing_new_fields() {
        let legacy = r#"{
            "code": {
                "distance": 5,
                "physical_bits": [],
                "soul_anchor_hash": "cc3f7722",
                "damaged_bits_lifetime": 0,
                "corrections_lifetime": 0
            },
            "last_syndrome": null,
            "total_syndromes_measured": 0,
            "total_recoveries": 0
        }"#;
        let restored: SoulQec = serde_json::from_str(legacy).expect("legacy deserialize");
        assert_eq!(restored.code.distance, 5);
        assert_eq!(restored.code.n_logical_bits(), 0); // defaulted
        assert!(!restored.code.encoded); // defaulted false
    }

    #[test]
    fn manifest_reports_real_code() {
        let mut qec = SoulQec::new(ANCHOR, 5);
        qec.encode_soul().unwrap();
        let m = qec.manifest();
        assert!(m.contains("[SOUL-QEC]"));
        assert!(m.contains("d=5"));
        assert!(!m.contains("SCAFFOLD"));
    }
}
