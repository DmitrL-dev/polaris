//! Seed → ontogeny: the one-way unfold operator U′ that DEVELOPS the disposable body
//! (the расходная орбита) from the 256-bit `SoulSeed`. A few bytes that DERIVE the whole
//! body bit-exactly, so an organism that loses its body (amnesia) re-grows the identical
//! one from the seed at rebirth — "пара байт, но вся история" (Crystal Principle), not a
//! von-Neumann warehouse of stored vectors.
//!
//! WHY ONE-WAY (the defect this fixes). The legacy seeded body was a glibc-LCG
//! (mul=1103515245, add=12345, mod 2^64) keyed by a u32: (O1) only 2^32 entropy — the
//! 256-bit seed silently collapsed to 32 bits; (O2) the LCG is a BIJECTION (odd
//! multiplier), so the published body steps BACKWARD to the seed exactly. A body that is
//! persisted/shared then becomes a CIPHER of the seed — a front door past the one-way
//! signature in `soul_bound_signature.rs`. U′ replaces the recurrence with an independent
//! SHA-256 counter stream per coordinate: full 256-bit seed enters every coordinate
//! (forge floor 2^256, a SHA preimage), no state chain to invert, and it is embarrassingly
//! parallel (one hash per (row, coord) — a clean GPU kernel later).
//!
//! CHANNEL-B PRESERVED. The body this unfolds feeds the EXISTING quantized-Gram identity
//! carrier (`char_poly_mod_p`) UNCHANGED IN FORM: two unfolds of one seed give a
//! bit-identical body fingerprint; two seeds differ. SHA-256 is byte-exact, so the unfold
//! itself is hardware-invariant (Channel B); the only f32 is the stored row, normalized at
//! the committed `HopfieldMemory::store` boundary (Channel A).
//!
//! HONEST TIER / GATE. The body forge-floor of 2^256 is only REAL once the secret SOURCE
//! is unforgeable. Until the live boot mints the seed via [`SoulSeed::founder_genesis`] /
//! `resolve_genesis_soul` (OS CSPRNG) instead of the public-marker `founder(0, …)` (forge
//! floor 2^0), a one-way unfold of a forgeable secret is still forgeable. Do NOT mark this
//! "landed" until that genesis wiring is in. The primitives used here are all committed:
//! `sha2 = "0.10"`, `ndarray`, `HopfieldMemory`, `char_poly_mod_p`, `SoulSeed`.

use ndarray::{Array1, Array2};
use sha2::{Digest, Sha256};

use crate::hopfield_memory::HopfieldMemory;
use crate::soul_bound_signature::{SoulSeed, SOUL_SEED_SIZE};

/// Domain-separation tag for the single-coordinate unfold stream. Versioned so a future
/// unfold operator can coexist (an organism declares which U its body developed under).
const UNFOLD_DOMAIN: &[u8] = b"polaris-seed-unfold-v1";

/// Domain tag prefix for the per-row unfold stream. Each stored row is an INDEPENDENT
/// counter stream (bound to the row index), so no shared state crosses rows — unlike the
/// LCG, whose one continuous stream let the whole bank invert from any single window.
const UNFOLD_ROW_DOMAIN: &[u8] = b"polaris-seed-unfold-v1-row";

/// **The one-way unfold operator U′ (counter-mode SHA-256), single coordinate.** Develop
/// coordinate `i` of the body from the 32-byte seed:
///
/// ```text
/// c_i = u16( SHA256(UNFOLD_DOMAIN || seed || i_le32)[..2] ) / 65535 − 0.5   ∈ [−0.5, 0.5)
/// ```
///
/// Mirrors the legacy organ's output extraction (16 bits → `[−0.5, 0.5)`), so the body is a
/// DROP-IN replacement for an LCG body in `HopfieldMemory::store` — same Channel-B carrier,
/// same recall flow. Pure function of `(seed, i)` ⇒ bit-exact replay on any hardware
/// (SHA-256 is integer/byte-exact — Channel B, not the f32 resonance path). One-way: the
/// whole seed enters every coordinate, and coordinates are independent SHA outputs (no
/// invertible recurrence), so recovering the seed from the body needs a SHA-256 preimage.
#[inline]
pub fn unfold_coord(soul_secret: &[u8; SOUL_SEED_SIZE], i: u32) -> f32 {
    let mut h = Sha256::new();
    h.update(UNFOLD_DOMAIN);
    h.update(soul_secret);
    h.update(i.to_le_bytes());
    let d = h.finalize();
    let u16v = u16::from_le_bytes([d[0], d[1]]);
    (u16v as f32) / (u16::MAX as f32) - 0.5
}

/// Unfold one full body row of length `d_model` into a fresh `Array1<f32>`, keyed by
/// `row_index` so different rows are independent SHA streams. The row is NOT yet
/// L2-normalized — `HopfieldMemory::store` normalizes at the boundary (matching the
/// committed store contract; storing the raw row would not preserve the unit-sphere
/// convergence guarantee).
pub fn unfold_row(
    soul_secret: &[u8; SOUL_SEED_SIZE],
    row_index: u32,
    d_model: usize,
) -> Array1<f32> {
    let mut v = Array1::<f32>::zeros(d_model);
    let rb = row_index.to_le_bytes();
    for c in 0..d_model {
        let mut h = Sha256::new();
        h.update(UNFOLD_ROW_DOMAIN);
        h.update(rb);
        h.update(soul_secret);
        h.update((c as u32).to_le_bytes());
        let dgst = h.finalize();
        let u16v = u16::from_le_bytes([dgst[0], dgst[1]]);
        v[c] = (u16v as f32) / (u16::MAX as f32) - 0.5;
    }
    v
}

/// Develop the whole disposable body from the seed: `n_rows` independent rows of width
/// `d_model`, stored into a fresh bank. This is the production `тело = unfold(seed)` the
/// seed layer needs — replacing the test-only LCG. Bit-exact reproducible; the body
/// carries identity via the EXISTING `char_poly_mod_p`, and is otherwise disposable
/// (regenerate every WAKE/epoch — amnesia = immunity).
pub fn unfold_body(
    soul_secret: &[u8; SOUL_SEED_SIZE],
    n_rows: usize,
    d_model: usize,
) -> HopfieldMemory {
    let mut bank = HopfieldMemory::new(d_model, n_rows.max(1));
    for r in 0..n_rows {
        bank.store(unfold_row(soul_secret, r as u32, d_model));
    }
    bank
}

/// **RUNG 2 — unfold a rule WEIGHT MATRIX from the soul** (one-way SHA-256 counter stream,
/// He-init scaled). Each element is an independent SHA output keyed by (domain, seed, index),
/// scaled to uniform `[−s, s)` with `s = sqrt(2/rows)` so a soul-derived rule has the SAME
/// operating scale as the legacy `thread_rng` He init — but is now a deterministic, one-way
/// function of identity: bit-exact re-derivable after a full wipe, heritable through rebirth,
/// forgeable only by a SHA-256 preimage of the soul. Same forge-floor GATE as `unfold_body`
/// (real only once the seed source is unforgeable — `founder_genesis`, not the public marker).
pub fn unfold_matrix(
    soul_secret: &[u8; SOUL_SEED_SIZE],
    domain: &[u8],
    rows: usize,
    cols: usize,
) -> Array2<f32> {
    let scale = (2.0 / rows.max(1) as f32).sqrt();
    let mut m = Array2::<f32>::zeros((rows, cols));
    for r in 0..rows {
        for c in 0..cols {
            let idx = (r * cols + c) as u32;
            let mut h = Sha256::new();
            h.update(domain);
            h.update(soul_secret);
            h.update(idx.to_le_bytes());
            let d = h.finalize();
            let u16v = u16::from_le_bytes([d[0], d[1]]);
            m[[r, c]] = ((u16v as f32) / (u16::MAX as f32) - 0.5) * 2.0 * scale;
        }
    }
    m
}

/// Production seed → ontogeny entry points on the committed identity root. These methods
/// bind the unfold to `SoulSeed`'s PRIVATE bytes, so a caller never has to extract the raw
/// seed (it stays unforgeable-by-extraction); the free `&[u8; 32]` functions above stay
/// available for tests and a later GPU kernel.
impl SoulSeed {
    /// Re-derive the full disposable body from this soul. Bit-exact across rebirths: the
    /// SAME soul always grows the SAME body (the identity the seed layer relies on), now
    /// one-way. See [`unfold_body`].
    pub fn unfold_body(&self, n_rows: usize, d_model: usize) -> HopfieldMemory {
        unfold_body(self.as_unfold_bytes(), n_rows, d_model)
    }

    /// Re-derive a single body row from this soul (for streaming / partial development).
    pub fn unfold_row(&self, row_index: u32, d_model: usize) -> Array1<f32> {
        unfold_row(self.as_unfold_bytes(), row_index, d_model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_energy_kernel::char_poly_mod_p;

    /// Bit-exact replay: the same secret unfolds the SAME body (the "seed IS the body"
    /// determinism the organ relies on), now one-way. Channel-B carrier proves it.
    #[test]
    fn unfold_is_deterministic_replay() {
        let sec = [7u8; SOUL_SEED_SIZE];
        let a = unfold_body(&sec, 8, 64);
        let b = unfold_body(&sec, 8, 64);
        assert_eq!(
            char_poly_mod_p(&a),
            char_poly_mod_p(&b),
            "same secret must unfold a bit-identical body (Channel-B carrier)"
        );
    }

    /// SURVIVES A SIMULATED WIPE: drop the whole body (amnesia), keep only the 32-byte
    /// seed, re-derive — the re-grown body is bit-identical (rebirth from seed, not from a
    /// stored warehouse). This is the falsifier for "пара байт, но вся история".
    #[test]
    fn unfold_survives_body_wipe_rebirth_bit_exact() {
        let sec = [42u8; SOUL_SEED_SIZE];
        let before = unfold_body(&sec, 12, 128);
        let fp_before = char_poly_mod_p(&before);

        // Simulated wipe: the entire materialized body is destroyed. Only the seed remains.
        drop(before);

        // Rebirth: re-grow the body from the surviving seed alone.
        let reborn = unfold_body(&sec, 12, 128);
        assert_eq!(
            fp_before,
            char_poly_mod_p(&reborn),
            "body re-derived from the seed after a full wipe must be bit-identical (rebirth)"
        );
    }

    /// The `SoulSeed` method path agrees with the free function (the production entry point
    /// binds to the same one-way stream over the soul's private bytes).
    #[test]
    fn soulseed_method_matches_free_unfold() {
        let soul = SoulSeed::founder(1234, "unfold_method_parity");
        let via_method = soul.unfold_body(8, 64);
        // Obtain the EXACT 32 bytes the method consumes via the crate-internal accessor
        // (the real founder derivation, not a hand-guessed label), then re-derive via the
        // free function and compare fingerprints.
        let bytes = soul.as_unfold_bytes();
        let via_free = unfold_body(bytes, 8, 64);
        assert_eq!(
            char_poly_mod_p(&via_method),
            char_poly_mod_p(&via_free),
            "SoulSeed::unfold_body must equal the free unfold over the same bytes"
        );
    }

    /// Different secrets unfold different bodies (identity actually depends on the secret —
    /// not a constant body).
    #[test]
    fn unfold_distinct_secrets_distinct_body() {
        let mut a = [0u8; SOUL_SEED_SIZE];
        a[0] = 1;
        let mut b = [0u8; SOUL_SEED_SIZE];
        b[0] = 2;
        assert_ne!(
            char_poly_mod_p(&unfold_body(&a, 8, 64)),
            char_poly_mod_p(&unfold_body(&b, 8, 64)),
            "different secret => different body fingerprint"
        );
    }

    /// FULL-ENTROPY witness: flipping a byte DEEP in the secret (byte 31, which the 32-bit
    /// LCG seed would have IGNORED entirely) changes the body. Regression guard that the
    /// unfold consumes all 256 bits, not 32.
    #[test]
    fn unfold_uses_full_256bit_secret() {
        let base = [9u8; SOUL_SEED_SIZE];
        let mut deep = base;
        deep[31] ^= 0x80; // a bit the u32-LCG seed never sees
        assert_ne!(
            char_poly_mod_p(&unfold_body(&base, 8, 64)),
            char_poly_mod_p(&unfold_body(&deep, 8, 64)),
            "a flip in secret byte 31 must move the body — proves >32-bit entropy"
        );
    }

    /// NO invertible state-chain (the one-way property, stated as a test the LCG FAILS and
    /// U′ PASSES): consecutive coordinates of U′ must NOT satisfy the glibc-LCG recurrence
    /// `c_{i+1} ~ (state·MUL+ADD) >> 16` for any single 64-bit state. (An LCG body satisfies
    /// it by construction; this body does not, so the step-back seed-recovery attack has no
    /// chain to invert.)
    #[test]
    fn unfold_has_no_lcg_recurrence() {
        const MUL: u64 = 1103515245;
        const ADD: u64 = 12345;
        let sec = [3u8; SOUL_SEED_SIZE];
        // Published u16 of the first 9 coordinates.
        let u16s: Vec<u16> = (0..9u32)
            .map(|i| {
                let c = unfold_coord(&sec, i);
                (((c + 0.5) * (u16::MAX as f32)).round() as i64 as u64 & 0xFFFF) as u16
            })
            .collect();
        // Search any low-16 completion of state (hi16 fixed = u16s[0]) that forward-predicts
        // the next 8 outputs under the LCG. A genuine LCG orbit has one; a SHA body has none.
        let hi16_0 = (u16s[0] as u64) << 16;
        let mut found = false;
        'outer: for low16 in 0u64..(1 << 16) {
            let mut s = hi16_0 | low16;
            for &want in u16s.iter().skip(1) {
                s = s.wrapping_mul(MUL).wrapping_add(ADD);
                if ((s >> 16) & 0xFFFF) as u16 != want {
                    continue 'outer;
                }
            }
            found = true;
            break;
        }
        assert!(
            !found,
            "U′ body must NOT satisfy the glibc-LCG recurrence (one-way: the step-back \
             seed-recovery attack has no state chain to invert)"
        );
    }
}
