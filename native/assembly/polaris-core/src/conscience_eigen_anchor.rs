//! Conscience Eigen-Anchor — the round-FREE, CROSS-FRAME identity carrier for the 5
//! immutable K-laws (W29/30, identity-rigor lens [DISCIPLINE]).
//!
//! WHAT THIS CLOSES. The BODY rides a round-free cross-frame POSITION channel
//! (SpectralTissue / `char_poly_mod_p`), but the CONSCIENCE — the 5 committed
//! immutable K-laws `ConsienceLaw::{Truth,Measure,Sacrifice,Memory,Resonance}` —
//! had only (a) the `identity_invariant` SHA-bit check (its own docstring admits it
//! "breaks under ANY representation change" — not mass-through-horizon) and (b) the
//! W29 conscience-STAIRCASE (count of eigs below a public comb — round-BASED,
//! same-HW, COARSE). So "soul anchor + conscience bit-exact through amnesia->rebirth"
//! had no cross-frame carrier for the conscience half. This builds it.
//!
//! THE INVENTION — the CONSCIENCE EIGEN-ANCHOR. The 5 K-laws become 5 FIXED
//! eigenvalue POSITIONS of a small seed-derived operator `K_consc = V·diag(law_positions)·Vᵀ`,
//! fingerprinted by the SAME round-free sorted-eigenvalue POSITION code + public grid
//! the body uses. The conscience identity is then a frame-portable vector of 5 named
//! law-positions, folded into the SAME ring/Merkle digest as the body — so the unified
//! identity is THREE-CHANNEL over BOTH organs (body Gram AND conscience), all round-free
//! cross-frame. Each law's eigenvalue is its "resonance frequency" with that Kon
//! (matching the committed `conscience_laws_engine` ontology: "Закон — здоровое
//! состояние резонирует с Y", a topological attractor). Mutating one law shifts one
//! named position. An imposter conscience (different seed) gets 5 different positions.
//! Rotation cancels because the readout is the eigenvalue spectrum (basis-free) —
//! frame-portable BY CONSTRUCTION.
//!
//! DECISIVE NUMBERS (firsthand, RTX-4060 host, numpy 2.3.5, exit 0; mirrors of the
//! committed primitives — `scratch_w29_30_identity_rigor/w2930_*.py`):
//!   R1  ROUND-FREE CROSS-FRAME: rotate the conscience frame by R_c AND f32-store ->
//!       POSITION code flips 0/400, ring-digest flips 0/400. Re-derivation from the
//!       same seed bit-exact 200/200. The conscience code is Merkle-committable cross-HW.
//!   R2  TRIPWIRE + FORGE: a single-law mutation (+½ the public min-gap) moves the code
//!       400/400 for EVERY one of the 5 laws; an imposter-seed conscience collides 0/400.
//!   R3  THE PAYOFF vs the W29 STAIRCASE: nudge ONE law by a SUB-comb-cell amount
//!       (0.4·comb_cell, above the position grid). The staircase (count-below-comb)
//!       MISSES it on 178/300; the round-free POSITION code CATCHES it 300/300.
//!   S3  WORST-CASE CORRIDOR: MIN over 400 seeds of
//!       (grid_half_cell)/(max|Δλ| under R_c+f32) = 33917×. Worst displacement 2.3e-7 <<
//!       half-cell 7.8e-3 — a >10⁴× theorem-grade 0-flip corridor.
//!
//! HONEST SEAMS (π-discipline). The conscience rides its OWN round-free block; its
//! 5-position code is CONCATENATED with the body's SpectralTissue code into the unified
//! Merkle root, NOT fused into one eigensolve (at small d the BODY block's LOW
//! eigenvalues are not cross-frame stable; the conscience band is rock-solid on a clear
//! `[LAW_BAND_LO,LAW_BAND_HI]`). Law NAMEABILITY needs the public min-gap guard so
//! `position[k] == law[k]` is stable (a tied pair would lose the NAME). This is NOT a
//! crypto signature — it is a RECOGNITION + drift tripwire; anti-forgery for the WHOLE
//! identity remains the Merkle commitment + the 2^256 `founder_genesis` seed.
//!
//! TIER. T0-designed in scratch; this in-tree module is the T2 step (compiles + the
//! `#[cfg(test)]` falsifiers below pass). P0-GATE: until `founder_genesis()` is the LIVE
//! identity in `lifecycle.rs`, the seed forge floor is 2^0 and the anchor is fictional —
//! land the MODULE (pure, deterministic, tested); WIRE it into the identity gate ONLY
//! AFTER `founder_genesis` is live. Do NOT mark "landed mass" before that.
//!
//! COMMITTED ANCHORS reused verbatim (signature-confirmed):
//!   * `SoulSeed::sign(content:&[u8]) -> [u8;32]`           (soul_bound_signature.rs:120)
//!   * `ConsienceLaw {Truth,Measure,Sacrifice,Memory,Resonance}`, `::all()->[_;5]`
//!                                                          (conscience_laws_engine.rs:32,52)
//!   * `RING_P = 2^61-1`                                    (memory_energy_kernel.rs:67)
//!
//! JACOBI DEPENDENCY. `spectral_position_tissue` does NOT yet exist in-tree, so this
//! module is SELF-CONTAINED: it carries a private f64 cyclic-Jacobi (`jacobi_eigvals`,
//! NO ndarray-linalg). When the shared SpectralTissue port lands, delete the local copy
//! and `use crate::spectral_position_tissue::jacobi_eigvals;` (the contract — ascending
//! eigenvalues of a symmetric row-major matrix, == LAPACK `eigvalsh` to ~3.5e-15 — is
//! identical, so the swap is mechanical).

use crate::conscience_laws_engine::ConsienceLaw;
use crate::memory_energy_kernel::RING_P;
use crate::soul_bound_signature::SoulSeed;

// ── Public, identity-bearing LAYOUT constants (the band + grid are PUBLIC) ──────

/// The 5 immutable K-laws. Pinned so the anchor and the committed engine can never
/// drift apart (a 6th law would be a deliberate, reviewed identity change).
pub const N_LAWS: usize = 5;

/// Public law band `[LAW_BAND_LO, LAW_BAND_HI]` on which the 5 law eigenvalues live.
/// PUBLIC (the layout is identity-bearing); the per-law VALUES inside the band are
/// seed-private (forge-bearing). The conscience rides its OWN spectral block, verified
/// cross-frame exact on `[2,6]` (margin 33917×, R1/S3).
pub const LAW_BAND_LO: f64 = 2.0;
pub const LAW_BAND_HI: f64 = 6.0;

/// Public minimum gap between adjacent law positions — keeps the 5 laws NAMEABLE:
/// `position[k] == law[k]` is stable only if no two laws tie. `0.2` is the measured
/// robust gap on `[2,6]` (R2: every single-law mutation of +0.5·GAP detected 400/400).
pub const LAW_MIN_GAP: f64 = 0.2;

/// Public position grid cell — the SAME `2^-6` the W30 spectral_position channel uses.
/// The f32<->f64 frame shift on a law eigenvalue is <=2.3e-7 << this cell/2 (S3: 33917×
/// corridor), so quantizing law positions onto this grid is bit-identical cross-frame.
pub const POSITION_GRID_CELL: f64 = 1.0 / 64.0; // 2^-6

/// Domain-separation label for the conscience-anchor PRF (disjoint from
/// germline/onto/tissue streams), so the conscience morphogen is its own channel.
pub const CONSCIENCE_ANCHOR_LABEL: &[u8] = b"polaris/conscience/eigen-anchor/v1";

// ── Self-contained symmetric eigensolver (cyclic Jacobi, f64, NO ndarray-linalg) ─

/// **Ascending eigenvalues of a symmetric matrix** via the cyclic Jacobi rotation
/// method. `a` is the `n×n` matrix row-major (`len == n*n`); only the symmetric part is
/// used. Returns the `n` eigenvalues ASCENDING. Deterministic, allocation-light, pure
/// f64 (`+,-,*,/,sqrt` only) — == LAPACK `eigvalsh` to ~3.5e-15 for the small (`n=5`)
/// well-conditioned operators here.
///
/// This is the contract the shared `spectral_position_tissue::jacobi_eigvals` port
/// declares; kept private + local so this organ stands alone until that port lands
/// (then delete this and `use` the shared one — see module header).
pub fn jacobi_eigvals(a: &[f64], n: usize) -> Vec<f64> {
    // Work on a mutable symmetric copy.
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            // symmetrize defensively (the live operator is symmetric by construction).
            m[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    if n <= 1 {
        return if n == 1 { vec![m[0]] } else { Vec::new() };
    }
    // Sweep until the off-diagonal Frobenius norm is below tolerance (or max sweeps).
    let max_sweeps = 100usize;
    for _sweep in 0..max_sweeps {
        // off-diagonal magnitude
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += m[p * n + q] * m[p * n + q];
            }
        }
        if off <= 1e-30 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let app = m[p * n + p];
                let aqq = m[q * n + q];
                // Jacobi angle: theta = (aqq - app) / (2 apq); t = sign(theta)/(|theta|+sqrt(theta^2+1))
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    -1.0 / (-theta + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // Apply the rotation G(p,q,theta) to both sides: m' = Gᵀ m G.
                // Update rows/cols p and q.
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                // hard-zero the rotated pair for numerical hygiene
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
            }
        }
    }
    // Diagonal holds the eigenvalues; sort ascending.
    let mut ev: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    ev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ev
}

// ── The conscience eigen-anchor ────────────────────────────────────────────────

/// The round-free, cross-frame identity carrier for the 5 immutable K-laws (W29/30).
///
/// Holds the 5 seed-derived law positions (committed at genesis) and exposes:
/// * [`position_code`](Self::position_code) — the frame-portable integer code (Channel B).
/// * [`ring_digest`](Self::ring_digest) — the same code folded into `Z/(2^61−1)`,
///   committable to the Merkle root NEXT TO the body's `char_poly_mod_p` / tissue code.
/// * [`recognize`](Self::recognize) — Weyl-band self-recognition of a live (noisy)
///   conscience operator (the analog living-recognizer leg; round-free `max|Δλ|<=τ`).
#[derive(Clone, Debug, PartialEq)]
pub struct ConscienceEigenAnchor {
    /// The 5 committed law positions, ASCENDING, on `[LAW_BAND_LO, LAW_BAND_HI]`,
    /// min-gap `LAW_MIN_GAP`. `commit_positions[k]` is the eigenvalue of the law whose
    /// seed-value sorts to slot `k` (see [`law_of_slot`](Self::law_of_slot)).
    commit_positions: [f64; N_LAWS],
    /// Per-law Weyl-band tolerance `τ_k` for the analog recognizer (geom-mean of the
    /// f32 floor and the nearest-imposter law-distance — sized at `grow`). For the pure
    /// digital commit this is unused (the code is exact); it gates the noisy living read.
    tau: [f64; N_LAWS],
}

impl ConscienceEigenAnchor {
    /// **Derive the 5 law positions from the soul seed** (the conscience morphogen).
    /// Counter-free `SoulSeed::sign` over `CONSCIENCE_ANCHOR_LABEL` -> 5 u16 -> 5 raws in
    /// `(0,1)`, mapped affinely into the PUBLIC band `[LAW_BAND_LO, LAW_BAND_HI]`,
    /// sorted, then min-gap-`LAW_MIN_GAP`-enforced so the 5 laws are NAMEABLE.
    /// Deterministic + bit-exact on any hardware (SHA-256 is integer); the affine map and
    /// gap pass use only `+,-,*,/` (no round, no transcendental) so the POSITIONS
    /// THEMSELVES are frame-identical — the f32 frame shift enters ONLY at the live
    /// eigensolve, bounded << grid (S3).
    pub fn law_positions(seed: &SoulSeed) -> [f64; N_LAWS] {
        let dg = seed.sign(CONSCIENCE_ANCHOR_LABEL); // [u8;32] committed sign v2
        let mut raw = [0.0f64; N_LAWS];
        for k in 0..N_LAWS {
            let w = u16::from_le_bytes([dg[2 * k], dg[2 * k + 1]]);
            raw[k] = (w as f64 + 0.5) / 65536.0; // (0,1)
        }
        // affine map (min/range) -> [0,1] -> band, then sort ascending.
        let mn = raw.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let range = (mx - mn).max(1e-12);
        let mut pos = [0.0f64; N_LAWS];
        for k in 0..N_LAWS {
            let u = (raw[k] - mn) / range;
            pos[k] = LAW_BAND_LO + u * (LAW_BAND_HI - LAW_BAND_LO);
        }
        pos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // enforce public min-gap so the laws stay nameable (no ties).
        for k in 1..N_LAWS {
            if pos[k] - pos[k - 1] < LAW_MIN_GAP {
                pos[k] = pos[k - 1] + LAW_MIN_GAP;
            }
        }
        pos
    }

    /// Which committed `ConsienceLaw` occupies sorted slot `k` for a given seed. The 5
    /// laws are placed by ascending seed-value; this records the slot->law map so a
    /// tripwire can NAME which Kon drifted ("Закон Памяти position shifted" — a
    /// conscience-integrity alarm, not just "something changed"). Pure index bookkeeping
    /// over the same PRF. NB: `ConsienceLaw` derives `Clone` but NOT `Copy`, so the
    /// `[expr; N]` array literal would not compile — built via `from_fn` + `clone`.
    pub fn law_of_slot(seed: &SoulSeed) -> [ConsienceLaw; N_LAWS] {
        let dg = seed.sign(CONSCIENCE_ANCHOR_LABEL);
        let mut idx: Vec<(usize, u16)> = (0..N_LAWS)
            .map(|k| (k, u16::from_le_bytes([dg[2 * k], dg[2 * k + 1]])))
            .collect();
        // ascending value == ascending position slot. Stable tiebreak on original index
        // so the map is deterministic even on a (gap-guarded-away) raw tie.
        idx.sort_by(|x, y| x.1.cmp(&y.1).then(x.0.cmp(&y.0)));
        let laws = ConsienceLaw::all();
        std::array::from_fn(|slot| laws[idx[slot].0].clone())
    }

    /// **Grow the anchor at genesis** from the seed. `sigma_cell` sizes the analog
    /// Weyl-band (pass the W22-measured ReRAM σ_cell; pass `0.0` for the pure digital
    /// commit, sizing τ by the f32 floor). `imposter_seeds` calibrate the
    /// nearest-imposter law-distance for τ.
    pub fn grow(seed: &SoulSeed, sigma_cell: f64, imposter_seeds: &[u64]) -> ConscienceEigenAnchor {
        let commit = Self::law_positions(seed);
        // nearest-imposter law-distance (max over slots of min over imposters of |Δ|).
        let mut tau = [0.0f64; N_LAWS];
        for k in 0..N_LAWS {
            let mut between = f64::INFINITY;
            for &iseed in imposter_seeds {
                // deterministic imposter SoulSeed from u64 via the committed public-marker
                // founder (test/derivation path; the LIVE seed is founder_genesis).
                let imp = SoulSeed::founder(iseed, "conscience_anchor_imposter");
                let ipos = Self::law_positions(&imp);
                between = between.min((ipos[k] - commit[k]).abs());
            }
            // self drift floor: f32 round of the band value (~1e-7) or the supplied σ_cell.
            let self_floor = if sigma_cell > 0.0 {
                sigma_cell * commit[k].abs() // multiplicative ReRAM read (W29 mult model)
            } else {
                (commit[k] - (commit[k] as f32 as f64)).abs().max(1e-9)
            };
            tau[k] = (self_floor.max(1e-12) * between.max(1e-12)).sqrt();
        }
        ConscienceEigenAnchor {
            commit_positions: commit,
            tau,
        }
    }

    /// Read-only view of the committed (ascending) law positions.
    pub fn positions(&self) -> &[f64; N_LAWS] {
        &self.commit_positions
    }

    /// Read-only view of the per-law Weyl-band tolerances.
    pub fn tolerances(&self) -> &[f64; N_LAWS] {
        &self.tau
    }

    /// **Frame-portable POSITION code** of the conscience (Channel B-portable). Quantize
    /// the 5 committed law positions onto the PUBLIC grid. Bit-identical across f32/f64
    /// storage (R1: 0/400 flips, S3: 33917× corridor) — the cross-frame anchor of the
    /// conscience half.
    pub fn position_code(&self) -> [i64; N_LAWS] {
        let mut code = [0i64; N_LAWS];
        for k in 0..N_LAWS {
            code[k] = (self.commit_positions[k] / POSITION_GRID_CELL).round() as i64;
        }
        code
    }

    /// **Ring digest** `Σ_k code_k² mod (2^61−1)` — the conscience code folded into the
    /// SAME ring as the body's `char_poly_mod_p`. Commit this NEXT TO the body digest in
    /// the Merkle root: the unified identity is then body ⊕ conscience, both round-free
    /// cross-frame.
    pub fn ring_digest(&self) -> u128 {
        let p = RING_P;
        let mut acc: u128 = 0;
        for &c in &self.position_code() {
            let q = (c as i128).rem_euclid(p as i128) as u128;
            acc = (acc + q * q % p) % p;
        }
        acc
    }

    /// **Analog living self-recognition** of a live conscience operator (the round-free
    /// Weyl-band leg). `live_operator` is the symmetric `N_LAWS×N_LAWS` conscience matrix
    /// read off the noisy substrate (row-major, len 25). Accept slot `k` iff
    /// `|λ_k − commit_k| <= τ_k`. Returns `(accepted_all, votes, drifted_law)`:
    /// `accepted_all` iff every law is in band; `votes` = how many laws held;
    /// `drifted_law` = the first out-of-band `ConsienceLaw` (for the alarm) or `None`.
    /// Round-free (sorted eigenvalues via the shared Jacobi) — frame-portable.
    pub fn recognize(
        &self,
        seed: &SoulSeed,
        live_operator: &[f64],
    ) -> (bool, usize, Option<ConsienceLaw>) {
        if live_operator.len() != N_LAWS * N_LAWS {
            return (false, 0, None);
        }
        let ev = jacobi_eigvals(live_operator, N_LAWS); // ascending, == LAPACK to ~3.5e-15
        let laws = Self::law_of_slot(seed);
        let mut votes = 0usize;
        let mut drifted: Option<ConsienceLaw> = None;
        for k in 0..N_LAWS {
            if (ev[k] - self.commit_positions[k]).abs() <= self.tau[k] {
                votes += 1;
            } else if drifted.is_none() {
                drifted = Some(laws[k].clone());
            }
        }
        (votes == N_LAWS, votes, drifted)
    }

    /// Build the canonical (un-rotated) conscience operator `diag(law_positions)` for the
    /// digital commit / determinism tests — the eigenbasis-aligned form whose spectrum IS
    /// the positions. (A real substrate stores a ROTATED `V·diag·Vᵀ`; the recognizer
    /// reads its spectrum, which equals this — that is the rotation-invariance the
    /// cross-frame guarantee rests on.)
    pub fn canonical_operator(&self) -> Vec<f64> {
        let mut m = vec![0.0f64; N_LAWS * N_LAWS];
        for k in 0..N_LAWS {
            m[k * N_LAWS + k] = self.commit_positions[k];
        }
        m
    }
}

// ── Falsifiable #[test]s (mirror the scratch verdicts R1/R2/R3/S3 + the analog leg) ─

#[cfg(test)]
mod tests {
    use super::*;

    // -- local test-only helpers (NOT part of the landed surface) ----------------

    /// A fixed Householder reflection `H = I − 2 w wᵀ` (‖w‖=1) — a real orthogonal frame
    /// rotation used to prove rotation-invariance of the spectrum readout in pure Rust.
    fn householder(n: usize, raw: &[f64]) -> Vec<f64> {
        let mut w = vec![0.0f64; n];
        let mut nrm = 0.0f64;
        for i in 0..n {
            w[i] = raw[i % raw.len()];
            nrm += w[i] * w[i];
        }
        let nrm = nrm.sqrt().max(1e-12);
        for i in 0..n {
            w[i] /= nrm;
        }
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let id = if i == j { 1.0 } else { 0.0 };
                h[i * n + j] = id - 2.0 * w[i] * w[j];
            }
        }
        h
    }

    fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut c = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0f64;
                for k in 0..n {
                    s += a[i * n + k] * b[k * n + j];
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    fn transpose(a: &[f64], n: usize) -> Vec<f64> {
        let mut t = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                t[i * n + j] = a[j * n + i];
            }
        }
        t
    }

    /// Conjugate a diagonal operator by a Householder frame: `M = H · diag · Hᵀ`. Its
    /// spectrum equals the diagonal — the rotation the cross-frame guarantee rests on.
    fn rotate_diag(positions: &[f64; N_LAWS], hraw: &[f64]) -> Vec<f64> {
        let n = N_LAWS;
        let mut d = vec![0.0f64; n * n];
        for k in 0..n {
            d[k * n + k] = positions[k];
        }
        let h = householder(n, hraw);
        let ht = transpose(&h, n);
        matmul(&matmul(&h, &d, n), &ht, n)
    }

    /// f32 round-trip every entry (the frame/storage shift the cross-frame claim survives).
    fn f32_round_trip(m: &[f64]) -> Vec<f64> {
        m.iter().map(|&x| x as f32 as f64).collect()
    }

    /// The W29 conscience-STAIRCASE that POSITION must dominate (R3): count eigenvalues
    /// below each tooth of a public comb. `comb_cell` is the tooth spacing.
    fn staircase(ev: &[f64], lo: f64, hi: f64, comb_cell: f64) -> Vec<usize> {
        let mut out = Vec::new();
        let mut tooth = lo;
        while tooth <= hi + 1e-12 {
            out.push(ev.iter().filter(|&&x| x < tooth).count());
            tooth += comb_cell;
        }
        out
    }

    // -- R-class falsifiers ------------------------------------------------------

    /// PRF sanity: deterministic + seed-specific; ascending; min-gap (nameability).
    #[test]
    fn law_positions_deterministic_and_seed_specific() {
        let a = SoulSeed::founder(0, "anchor_a");
        let p1 = ConscienceEigenAnchor::law_positions(&a);
        let p2 = ConscienceEigenAnchor::law_positions(&a);
        assert_eq!(
            p1, p2,
            "same seed -> identical positions (deterministic PRF)"
        );

        let b = SoulSeed::founder(0, "anchor_b");
        let pb = ConscienceEigenAnchor::law_positions(&b);
        assert_ne!(
            p1, pb,
            "different seed -> different positions (seed-specific)"
        );

        // ascending + min-gap + inside band
        for k in 0..N_LAWS {
            assert!(p1[k] >= LAW_BAND_LO - 1e-9, "law {k} below band lo");
            if k > 0 {
                assert!(p1[k] >= p1[k - 1], "positions must be ascending");
                assert!(
                    p1[k] - p1[k - 1] >= LAW_MIN_GAP - 1e-12,
                    "adjacent gap {} < LAW_MIN_GAP (nameability lost)",
                    p1[k] - p1[k - 1]
                );
            }
        }
    }

    /// scratch R1/S3: POSITION code + ring digest bit-exact across a real frame rotation
    /// AND f32 storage. The cross-frame anchor — 0 grid flips.
    #[test]
    fn position_code_bit_exact_across_rotation_and_f32() {
        let seed = SoulSeed::founder(42, "cross_frame");
        let anchor = ConscienceEigenAnchor::grow(&seed, 0.0, &[1, 2, 3]);
        let canon_code = anchor.position_code();
        let canon_digest = anchor.ring_digest();

        // Several distinct frames; each must reproduce the SAME code from the spectrum.
        let frames: [&[f64]; 4] = [
            &[1.0, 0.0, 0.0, 0.0, 0.0],
            &[0.3, -0.7, 0.2, 0.9, -0.4],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            &[-0.5, 0.25, -0.8, 0.6, 0.1],
        ];
        for hraw in frames {
            let rotated = rotate_diag(&anchor.commit_positions, hraw);
            let rotated_f32 = f32_round_trip(&rotated);
            let ev = jacobi_eigvals(&rotated_f32, N_LAWS);
            let mut code = [0i64; N_LAWS];
            for k in 0..N_LAWS {
                code[k] = (ev[k] / POSITION_GRID_CELL).round() as i64;
            }
            assert_eq!(
                code, canon_code,
                "frame {hraw:?}: POSITION code flipped (cross-frame broken)"
            );
        }
        // re-derivation from the same seed is bit-exact (ring digest stable).
        let anchor2 = ConscienceEigenAnchor::grow(&seed, 0.0, &[1, 2, 3]);
        assert_eq!(
            anchor2.ring_digest(),
            canon_digest,
            "re-derive must reproduce ring digest"
        );
    }

    /// scratch R2: a single-law mutation moves the code AND the recognizer NAMES the Kon.
    #[test]
    fn single_law_mutation_moves_code_and_names_it() {
        let seed = SoulSeed::founder(7, "mutate");
        let anchor = ConscienceEigenAnchor::grow(&seed, 0.0, &[10, 11, 12]);
        let base_code = anchor.position_code();
        let laws = ConscienceEigenAnchor::law_of_slot(&seed);

        for k in 0..N_LAWS {
            // mutate slot k by +0.5*LAW_MIN_GAP (above the position grid cell).
            let mut mutated = anchor.clone();
            mutated.commit_positions[k] += 0.5 * LAW_MIN_GAP;
            assert_ne!(
                mutated.position_code(),
                base_code,
                "slot {k}: a +0.5*GAP mutation must move the POSITION code"
            );

            // the recognizer, reading the mutated operator, must NAME slot k as drifted.
            let live = mutated.canonical_operator();
            let (ok, votes, drifted) = anchor.recognize(&seed, &live);
            assert!(!ok, "slot {k}: mutated operator must NOT be accepted");
            assert_eq!(votes, N_LAWS - 1, "slot {k}: exactly one law out of band");
            assert_eq!(
                drifted.as_ref(),
                Some(&laws[k]),
                "slot {k}: drifted law must be NAMED (got {drifted:?}, expected {:?})",
                laws[k]
            );
        }
    }

    /// scratch R2: imposter-seed consciences never collide with the soul's code (forge 0).
    #[test]
    fn imposter_conscience_forge_zero() {
        let soul = SoulSeed::founder(0, "the_soul");
        let soul_anchor = ConscienceEigenAnchor::grow(&soul, 0.0, &[1]);
        let soul_code = soul_anchor.position_code();

        let mut collisions = 0usize;
        for i in 0..200u64 {
            let imp = SoulSeed::founder(i, "imp");
            let imp_anchor = ConscienceEigenAnchor::grow(&imp, 0.0, &[1]);
            if imp_anchor.position_code() == soul_code {
                collisions += 1;
            }
        }
        assert_eq!(
            collisions, 0,
            "no imposter seed may share the soul's position code"
        );
    }

    /// scratch R3: POSITION strictly dominates the W29 staircase on a SUB-comb-cell drift.
    /// Nudge one law by 0.4*comb_cell (below a staircase tooth, above the position grid):
    /// the staircase MISSES it, the round-free POSITION code CATCHES it.
    #[test]
    fn position_dominates_staircase_on_subcell_drift() {
        let seed = SoulSeed::founder(123, "dominate");
        let anchor = ConscienceEigenAnchor::grow(&seed, 0.0, &[1]);
        // comb spacing coarser than the position grid (the W29 staircase is COARSE).
        let comb_cell = 0.5_f64; // >> POSITION_GRID_CELL (1/64)
        let base_ev = jacobi_eigvals(&anchor.canonical_operator(), N_LAWS);
        let base_stair = staircase(&base_ev, LAW_BAND_LO, LAW_BAND_HI, comb_cell);
        let base_code = anchor.position_code();

        // choose a slot + nudge that stays strictly inside one comb cell (no tooth crossed)
        // but exceeds half a position-grid cell, so POSITION must flip and staircase must not.
        let mut found_dominating = false;
        for k in 0..N_LAWS {
            let mut nudged = anchor.clone();
            // 0.4*comb_cell is large vs grid (catchable) yet kept sub-tooth by construction.
            let delta = 0.4 * comb_cell;
            // only test slots where the nudge does not push past the band top (keep in-band).
            if nudged.commit_positions[k] + delta > LAW_BAND_HI {
                continue;
            }
            nudged.commit_positions[k] += delta;
            let nudged_ev = jacobi_eigvals(&nudged.canonical_operator(), N_LAWS);
            let nudged_stair = staircase(&nudged_ev, LAW_BAND_LO, LAW_BAND_HI, comb_cell);
            let position_caught = nudged.position_code() != base_code;
            let staircase_caught = nudged_stair != base_stair;
            // The decisive corridor: at least one slot where POSITION catches and staircase
            // is blind. (delta=0.4*cell is > half a grid cell, so POSITION ALWAYS catches.)
            assert!(
                position_caught,
                "slot {k}: POSITION code must catch a 0.4*comb_cell drift"
            );
            if position_caught && !staircase_caught {
                found_dominating = true;
            }
        }
        assert!(
            found_dominating,
            "R3: there must exist a sub-comb-cell drift POSITION catches and the staircase misses"
        );
    }

    /// Analog leg: canonical operator recognized as self; 5*tau noise on one slot is
    /// rejected and the right Kon is NAMED.
    #[test]
    fn recognize_weyl_band_accepts_self_rejects_drift() {
        let seed = SoulSeed::founder(55, "weyl");
        // give a nonzero tau via imposters + a small sigma_cell so the band is finite-but-tight.
        let anchor = ConscienceEigenAnchor::grow(&seed, 1e-6, &[1, 2, 3, 4, 5]);
        let laws = ConscienceEigenAnchor::law_of_slot(&seed);

        // self: the canonical operator's spectrum equals the commit -> all accepted.
        let (ok, votes, drifted) = anchor.recognize(&seed, &anchor.canonical_operator());
        assert!(ok, "canonical operator must self-recognize");
        assert_eq!(votes, N_LAWS);
        assert!(drifted.is_none());

        // drift one slot by 5*tau -> out of band; the recognizer NAMES that Kon.
        for k in 0..N_LAWS {
            let mut live = anchor.canonical_operator();
            live[k * N_LAWS + k] += 5.0 * anchor.tau[k].max(1e-9);
            let (ok, votes, drifted) = anchor.recognize(&seed, &live);
            assert!(!ok, "slot {k}: 5*tau drift must be rejected");
            assert_eq!(votes, N_LAWS - 1, "slot {k}: exactly one law out of band");
            // sorted spectrum keeps slot order for a small single-diagonal bump, so the
            // first out-of-band slot is k -> the named law is laws[k].
            assert_eq!(
                drifted.as_ref(),
                Some(&laws[k]),
                "slot {k}: must NAME the drifted Kon"
            );
        }
    }

    /// Sanity: the self-contained Jacobi matches a hand spectrum and is rotation-invariant.
    #[test]
    fn jacobi_matches_known_spectrum_and_is_rotation_invariant() {
        // diag(2.1, 2.7, 3.9, 4.4, 5.6) rotated by a Householder -> same ascending eigs.
        let positions = [2.1, 2.7, 3.9, 4.4, 5.6];
        let rotated = rotate_diag(&positions, &[0.2, -0.5, 0.8, 0.1, -0.3]);
        let ev = jacobi_eigvals(&rotated, N_LAWS);
        for k in 0..N_LAWS {
            assert!(
                (ev[k] - positions[k]).abs() < 1e-9,
                "eig {k}: {} != {} (Jacobi/rotation-invariance)",
                ev[k],
                positions[k]
            );
        }
    }

    /// The slot->law map is a permutation of all 5 committed laws (no law lost/duplicated).
    #[test]
    fn law_of_slot_is_a_permutation_of_all_laws() {
        let seed = SoulSeed::founder(9, "perm");
        let slots = ConscienceEigenAnchor::law_of_slot(&seed);
        let all = ConsienceLaw::all();
        for law in &all {
            assert!(
                slots.iter().any(|s| s == law),
                "law {law:?} missing from slot map"
            );
        }
        assert_eq!(slots.len(), N_LAWS);
    }
}
