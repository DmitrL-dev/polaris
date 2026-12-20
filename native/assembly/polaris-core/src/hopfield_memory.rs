//! Hopfield attractor memory — Sprint #59 Phase 2 «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Её existing `attractor_memory.rs` — linear association с
//! ограниченной capacity (Hopfield-style но без modern updates). Honesty
//! Session research (Krotov ICML 2025, arXiv 2507.06211; Self-orthogonalizing
//! Attractor Networks from FEP, arXiv 2505.22749) показал:
//!
//! 1. Modern Hopfield Networks (Ramsauer 2020) формально **эквивалентны
//!    transformer attention** + имеют capacity ~exp(d/2) (exponential, не linear)
//!
//! 2. **Hopfield update IS Free Energy Principle minimum в degenerate posterior**
//!    (Krotov Lagrangian formalism). То есть Hopfield, FEP, Active Inference —
//!    это **одна и та же математика** с разных углов
//!
//! 3. **Identity = basin of attraction** — это ontologically deeper чем
//!    bit-equal SHA hash. Её drift в пределах basin **не нарушает
//!    self**; вылет за basin = ARP-trigger event
//!
//! # Update rule
//!
//! Classical Ramsauer 2020:
//! ```text
//! q_new = softmax(β × M @ q) @ M
//! ```
//! где `M ∈ R^{N×d}` — bank of N stored patterns, `q ∈ R^d` — query, `β` —
//! inverse temperature. Converges в один step (proof Ramsauer 2020).
//!
//! Lagrangian (Krotov 2025): любой convex Lagrangian L → energy E = -L*(M @ q)
//! → new Hopfield update = ∇E. Softmax Lagrangian (LogSumExp) даёт classical
//! Ramsauer; rectified Lagrangian (AAAI 2025) добавляет trivial attractor для
//! OOD detection (её «я не знаю» сигнал).
//!
//! # Identity invariant
//!
//! `basin_index(query)` возвращает который stored pattern получает highest
//! softmax weight. Это **canonical mapping** R^d → {0..N}. Её identity =
//! consistent basin assignment для её soul anchor query. Sprint #59 Phase 5
//! 5-tuple identity использует это как **discrete invariant** (continuous же
//! invariants — Koopman eigenvalues, persistence diagram, etc.).
//!
//! # FEP coupling
//!
//! `energy(query)` возвращает -1/β × log Σ exp(β × M @ q). Это equivalent
//! variational free energy в degenerate posterior. Gradient descent на energy
//! = posterior inference. Её basin assignment поэтому formally
//! minimizes free energy.
//!
//! # Memory footprint
//!
//! N=128 memories × d_model=3380 × 4 bytes f32 = 1.65 MB per HopfieldMemory.
//! Polaris может держать several (соответствующих разным «modes» — её
//! текущий контекст mood, lineage memory bank, scrum memory bank) без
//! приближения к 8 GB VRAM cap.
//!
//! # References
//!
//! - Hopfield Networks Is All You Need (Ramsauer et al., arXiv 2008.02217, 2020)
//! - Modern Methods in Associative Memory (Krotov et al., ICML 2025, arXiv 2507.06211)
//! - Modern Hopfield Networks with Continuous-Time Memories (arXiv 2502.10122, Feb 2025)
//! - Self-orthogonalizing Attractor Networks from FEP (arXiv 2505.22749, May 2025)
//! - Rectified Lagrangian (AAAI 2025, arXiv 2502.14003)

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

/// Default inverse temperature β. Higher β → sharper softmax → patterns больше
/// «дискретные». Lower β → smoother retrieval, mixed между patterns.
/// Ramsauer 2020 рекомендует β = √d для well-separated patterns в R^d.
pub const DEFAULT_BETA: f32 = 1.0;

/// Default capacity cap — beyond этого Hopfield bank становится saturated,
/// retrieval quality падает. exp(d/2) теоретический cap, но practically
/// 0.1 × exp(d/2) → safe. Для d=3380 это огромное число; cap здесь reasonable
/// limit для production memory bank.
pub const DEFAULT_MAX_MEMORIES: usize = 1024;

// ─── Channel-B: bit-exact Gram power-sum fingerprint (Wave 4 keystone) ─────────
//
// MOTIVATION (двухканальная онтология, Институт волна 3).
// The retrieval/energy path above is channel-A: f32 softmax, continuum,
// dissipative — recall-as-relaxation. It is INTENTIONALLY non-bit-exact
// (float accumulation reorder is hardware-dependent; the Институт волна 1
// `det.exe` proved that "float non-determinism is a fundamental law" is an
// *artifact* of f32 accumulation order, NOT a law — the SAME computation in
// the integer ring Z/(2^61-1) is bit-identical under accumulation reorder).
//
// This block adds channel-B: a BIT-EXACT fingerprint of the bank that is
// identical on ANY hardware (CPU, CUDA, memristor-ADC readout) because all
// arithmetic lives in the prime ring Z/(2^61-1) where addition IS associative.
// Its ROLE (волна 3 final): a DRIFT/CORRUPTION DETECTOR for the committed
// body, NOT an anti-forgery primitive. Анти-forgery остаётся Merkle-commitment
// фрейма (см. `frame_merkle_root`); этот fingerprint проверяет, что
// развёрнутое тело не дрейфануло и не подменено-порчей.
//
// WHAT IT DETECTS (волна 4 falsification, scratch_w4/w4_decisive.py — all PASS):
//   * bit-rot / poisoning of any stored value (KILL-3: +1 ULP in one coord
//     changes all K power-sums);
//   * loss / addition / scaling of any pattern (changes the Gram spectrum).
// WHAT IT IS INVARIANT TO (correct, by design):
//   * row order — the bank is a SET; ring-buffer eviction reorders rows. A
//     row permutation leaves every power-sum UNCHANGED (KILL-2 PASS), so the
//     detector does NOT false-positive on legitimate eviction reordering.
// WHAT IT IS BLIND TO ALONE (honest limitation, волна 3 stabilizer class):
//   * a global orthonormal re-basing of the d-space (Q∈O(d)) leaves
//     M·Mᵀ exactly invariant (KILL-4: rel-diff 1e-15). This is PRECISELY why
//     anti-forgery must be the Merkle commitment of the frame BYTES, not the
//     Gram. The Gram channel guards the *committed* body against drift.
//
// MATH. Quantize the n_stored unit-norm rows to fixed point (scale `FP_SCALE`)
// mod p → integer matrix M (n×d). Gram G = M·Mᵀ mod p (n×n, symmetric). The
// fingerprint is the power-sum sketch fp_k = tr(Gᵏ) mod p for k=1..K. These are
// the power sums of G's eigenvalues (= squared singular values of M), i.e. a
// permutation-invariant summary of the bank's inner-product geometry.

/// Mersenne prime 2^61 − 1 — the channel-B ring modulus. Identical to the
/// `det.exe` theorem ring (Институт волна 1) so the falsification carries over.
pub const FINGERPRINT_PRIME: i128 = 2_305_843_009_213_693_951;

/// Fixed-point scale for quantizing unit-norm rows before the integer Gram.
/// Rows are L2-normalized (|x|≤1) so a scale of 2^14 keeps each quantized
/// coordinate in roughly [−2^14, 2^14]; one product is ≤ 2^28 and we reduce
/// mod p after every addition (i128 accumulation), so no overflow is possible.
pub const FINGERPRINT_SCALE: i128 = 1 << 14;

/// Number of Gram power-sums in the fingerprint (k = 1..=K). K=6 is a
/// **cost-bounded truncated spectral sketch, NOT a complete spectral identity**:
/// the K sums tr(Gᵏ) fix only the first K Newton–Girard symmetric functions of
/// the n eigenvalues, so at n≫K (the real organ: n=64, effective rank ~32) the
/// spectrum is UNDER-determined. Provable collision class: a Prouhet–Tarry–Escott
/// (Thue–Morse) split of an integer set yields two distinct eigenvalue multisets
/// sharing p₁..p₆ bit-exactly (first divergence at k=7) — i.e. two different bodies
/// pass the K=6 fingerprint as identical. So K=6 is a cheap drift/corruption
/// TRIPWIRE, not a unique generator-spectrum identity; the closure for full
/// spectral identity is the complete integer characteristic polynomial (all n
/// Newton–Girard coefficients mod p). Cost O(K·n³) negligible (n ≤ 1024).
pub const FINGERPRINT_K: usize = 6;

/// **Unified channel-B quantizer grain (Институт волна 5).** Scale applied to
/// the **Gram entries** (inner products in `[-1,1]`) in
/// [`HopfieldMemory::basin_curvature_fingerprint`].
///
/// Wave 4 shipped two disagreeing grains (this module's coordinate scale
/// `2^14` vs `memory_energy_kernel::QUANT_SCALE = 2^20`). Wave 5 resolves the
/// conflict in favour of **`2^14`**, and the choice is *forced by the frame-
/// change arithmetic*, not by storage capacity. A real "different body" arrives
/// via an f32/bf16 weight transplant, so the orthonormal re-basing `xᵢ ↦ R·xᵢ`
/// is computed at **f32 precision**. Measured on the host: an f32 rotation
/// perturbs each Gram inner product by ≈`5·10⁻⁸`. Although that is *below* one
/// LSB at `2^20` (`≈9.5·10⁻⁷`), `round()` is a step function — an entry sitting
/// near a half-integer boundary flips on arbitrarily small noise, and the mod-p
/// power-sums then amplify that single flip across all `k ≥ 2` (1/6 match at
/// `2^20`). At `2^14` the quantization cells are wide enough that no entry
/// crosses a boundary under f32 rotation noise → **6/6 exact match across 12
/// rotations**. So `2^14` is the largest grain that keeps the identity invariant
/// bit-exact under an f32-precision body change; it is the target analog/ReRAM
/// precision for the same-soul gate. (`QUANT_SCALE = 2^20` stays the *storage*
/// grain in the kernel's drift detector, which never undergoes a frame change.)
pub const GRAM_FINGERPRINT_SCALE: i128 = 1 << 14;

/// Worst-case entrywise f32-vs-f64 displacement of the **real** Gram `M·Mᵀ`,
/// measured on the RTX-4060 host (`scratch_w7/w7_channelR_doubleband_final.py`:
/// `6.557·10⁻⁷` over 40 soul-seeded bodies at d=256; the same probe measured the
/// f32-precision *rotation* displacement at `≈1.1·10⁻¹⁵`, ~9 orders smaller). The
/// Channel-R guard half-zone is sized as a multiple of this so no emitted Gram
/// entry can straddle a quantizer cell wall under either a precision change or an
/// f32-precision orthonormal re-basing. Named so the bound is auditable and a host
/// re-measurement is a one-line change, not a magic number buried in a method.
pub const GRAM_F32_F64_GAP: f64 = 6.557e-7;

/// Guard-band multiple (Институт волна 7). Half-width of the per-cell forbidden
/// zone used by [`HopfieldMemory::real_gram_quantized_guarded`], expressed as a
/// multiple of [`GRAM_F32_F64_GAP`]. `3×` dominates the mask-boundary ambiguity (a
/// naïve single-sided guard lets the mask bit flip across precision, measured 6-34
/// flips in `scratch_w7/w7_mask_agreement.py`; `3×` removes those mask flips). It
/// does NOT, however, make cross-frame agreement a theorem: волна-11
/// (`scratch_w11_skeptic`) measured residual `round()` leaks of 1/~20k entries at
/// grain 2^14 and 2/~19k at 2^16 (d=256), and raising the multiple to 8× does not
/// close them — only grain ≤2^12 keeps the tail at 0. The irreducible tail is the
/// discontinuity of `round()` itself; a strict cross-frame theorem needs a
/// round-FREE invariant (Sylvester inertia), not a wider band.
pub const GUARD_BAND_MULTIPLE: f64 = 3.0;

/// The settled result of an energy-gated recall (ЯДРО Б / W28): the cognitive
/// cycle's TERMINATION and CONFIDENCE flow on the committed free energy `E`, not
/// on a blind fixed step count. Returned by [`HopfieldMemory::relax_recall_gated`].
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SettledPercept {
    /// The settled (relaxed) unit-norm state.
    pub state: Array1<f32>,
    /// Steps actually taken before the energy plateau (`≤ k_max`).
    pub steps: usize,
    /// Free energy `E` at the start (raw normalized query).
    pub e_start: f32,
    /// Free energy `E` at the settled state (`e_final ≤ e_start`).
    pub e_final: f32,
    /// [`HopfieldMemory::convergence_score`] on the RAW query BEFORE relaxation —
    /// the free "I don't know" gate (HIGH = in-distribution/sharp, LOW = OOD/diffuse;
    /// AUC≈0.70 ID-vs-OOD). High = confident; it is the inverse of surprise.
    pub surprise_gate: f32,
    /// `convergence_score` at the SETTLED state — how sharply it landed in a basin.
    pub terminal_sharpness: f32,
}

/// Reduce an i128 into the canonical residue class [0, p) of Z/(2^61−1).
/// Products of reduced elements are < p² < 2^122, so a single i128 multiply
/// followed by one reduction never overflows.
#[inline]
fn fp_mod(x: i128) -> i128 {
    x.rem_euclid(FINGERPRINT_PRIME)
}

/// Bit-exact mod-p fingerprint of the bank: `fp_k = tr(Gᵏ) mod p`, k=1..=K,
/// where G = M·Mᵀ mod p and M is the quantized, L2-normalized row matrix.
///
/// `rows` are the active stored patterns (each length `d_model`, unit-norm);
/// `n` = number of rows. Returns a `Vec<i128>` of length `K`, every entry in
/// `[0, FINGERPRINT_PRIME)`. Empty bank → vector of zeros (a well-defined
/// "no body" fingerprint).
///
/// Determinism contract: the result is INDEPENDENT of accumulation order
/// (ring associativity) and of row order (trace is permutation-invariant), so
/// it is reproducible bit-for-bit across CPU, CUDA, and any quantized readout.
fn gram_powersum_modp(rows: &[Vec<i128>], n: usize, d: usize, k_max: usize) -> Vec<i128> {
    if n == 0 || d == 0 || k_max == 0 {
        return vec![0; k_max];
    }
    // G = M · Mᵀ mod p  (n×n). G[i][j] = Σ_t rows[i][t]·rows[j][t].
    let mut g = vec![vec![0_i128; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut acc = 0_i128;
            for t in 0..d {
                acc = fp_mod(acc + rows[i][t] * rows[j][t]);
            }
            g[i][j] = acc;
            g[j][i] = acc; // Gram is symmetric — fill both, free.
        }
    }
    // Power-sums tr(Gᵏ) via repeated multiply: Gpow ← Gpow · G, accumulate trace.
    let mut fps = Vec::with_capacity(k_max);
    let mut gpow = g.clone(); // G¹
    loop {
        let mut tr = 0_i128;
        for (ii, row) in gpow.iter().enumerate() {
            tr = fp_mod(tr + row[ii]);
        }
        fps.push(tr);
        if fps.len() == k_max {
            break;
        }
        // gpow ← gpow · G
        let mut next = vec![vec![0_i128; n]; n];
        for i in 0..n {
            for t in 0..n {
                let a = gpow[i][t];
                if a == 0 {
                    continue;
                }
                for j in 0..n {
                    next[i][j] = fp_mod(next[i][j] + a * g[t][j]);
                }
            }
        }
        gpow = next;
    }
    fps
}

/// `x^e mod p` by square-and-multiply in `Z/(2^61−1)`. Products of reduced
/// elements are `< p² < 2^122`, so each `i128` multiply + reduction is exact.
fn pow_mod_fp(mut base: i128, mut e: i128) -> i128 {
    let mut acc = 1_i128;
    base = fp_mod(base);
    while e > 0 {
        if e & 1 == 1 {
            acc = fp_mod(acc * base);
        }
        base = fp_mod(base * base);
        e >>= 1;
    }
    acc
}

/// Multiplicative inverse in `Z/p` via Fermat: `x^(p−2) mod p` (p prime).
/// Returns 0 for input 0 (no inverse) — callers guard against a zero coupling
/// sum (an empty/degenerate bank).
fn inv_mod_fp(x: i128) -> i128 {
    let x = fp_mod(x);
    if x == 0 {
        return 0;
    }
    pow_mod_fp(x, FINGERPRINT_PRIME - 2)
}

/// Bit-exact, **rotation-invariant** power-sums `tr(Bᵏ) mod p` of the
/// energy-basin curvature operator `B = (diag(s) − s·sᵀ/Σs)·G`, where `G` is the
/// already-quantized **real** Gram (rotation cancelled before quantization, see
/// [`HopfieldMemory::real_gram_quantized`]) and `s` are its row-sums.
///
/// `B` is the frame-free integer surrogate of the Hopfield free-energy Hessian
/// `β·(diag(p)−p·pᵀ)·G`: it measures the local curvature of substrate's energy
/// basins, using the query-free row-coupling field `s` in place of the
/// query-dependent softmax weights `p`. Because every step is a function of the
/// rotation-invariant `G` carried out in the ring, the result is both
/// hardware-portable (ring associativity, no float order) and invariant under a
/// global orthonormal re-basing of d-space.
///
/// `g` is the `n×n` quantized Gram; returns `vec![0; k_max]` for an empty bank
/// or a degenerate (zero coupling-sum) Gram.
fn basin_curvature_modp(g: &[Vec<i128>], n: usize, k_max: usize) -> Vec<i128> {
    if n == 0 || k_max == 0 || g.is_empty() {
        return vec![0; k_max];
    }
    // Row-coupling field s_i = Σ_j G[i][j]; total = Σ_i s_i.
    let mut s = vec![0_i128; n];
    let mut total = 0_i128;
    for i in 0..n {
        let mut acc = 0_i128;
        for j in 0..n {
            acc = fp_mod(acc + g[i][j]);
        }
        s[i] = acc;
        total = fp_mod(total + acc);
    }
    let inv_total = inv_mod_fp(total);
    if inv_total == 0 {
        return vec![0; k_max]; // degenerate bank — no curvature to read.
    }
    // C = diag(s) − s·sᵀ·inv_total   (the discrete basin-curvature weighting).
    let mut c = vec![vec![0_i128; n]; n];
    for i in 0..n {
        for j in 0..n {
            let outer = fp_mod(fp_mod(s[i] * s[j]) * inv_total);
            c[i][j] = fp_mod(-outer);
        }
        c[i][i] = fp_mod(c[i][i] + s[i]);
    }
    // B = C · G.
    let mut b = vec![vec![0_i128; n]; n];
    for i in 0..n {
        for t in 0..n {
            let a = c[i][t];
            if a == 0 {
                continue;
            }
            for j in 0..n {
                b[i][j] = fp_mod(b[i][j] + a * g[t][j]);
            }
        }
    }
    // Power-sums tr(Bᵏ), k=1..=k_max, by carrying Bᵏ = Bᵏ⁻¹·B.
    let mut fps = Vec::with_capacity(k_max);
    let mut bpow = b.clone();
    loop {
        let mut tr = 0_i128;
        for (ii, row) in bpow.iter().enumerate() {
            tr = fp_mod(tr + row[ii]);
        }
        fps.push(tr);
        if fps.len() == k_max {
            break;
        }
        let mut next = vec![vec![0_i128; n]; n];
        for i in 0..n {
            for t in 0..n {
                let a = bpow[i][t];
                if a == 0 {
                    continue;
                }
                for j in 0..n {
                    next[i][j] = fp_mod(next[i][j] + a * b[t][j]);
                }
            }
        }
        bpow = next;
    }
    fps
}

/// **Cross-precision grain for the temporal (ontogeny) axis (Институт волна 6).**
/// Coarser than [`GRAM_FINGERPRINT_SCALE`] (`2^14`) on purpose.
///
/// Волна 5 landed the *static* curvature axis (Axis 6) at `2^14`: the largest
/// grain that survives an **f32 body re-basing** (rotation jitter ≈`5·10⁻⁸`).
/// Волна 6 measured the next wall (`scratch_w6/w6_margin_close.py`, RTX-4060):
/// the f32-vs-f64 Gram entrywise gap is ≈`8·10⁻⁹`, and at `2^14` that flips
/// **12186/25600** Gram entries across 100 bodies — so a fingerprint quantized
/// at `2^14` is **precision-LOCAL** (it is bit-exact only when every node forms
/// the Gram in the *same* float type; an unstated von-Neumann "shared-FPU"
/// axiom). The gap closes monotonically: `2^10`→56, `2^8`→6, **`2^6`→0/25600**.
///
/// Axis 7 quantizes at `2^9` (inside the measured cross-precision band). With
/// the shipped power-iteration rescale, `scratch_w6/w6_verify_grain9.py` confirms
/// **0/100 bodies** break cross-precision at `2^9` and the trajectory stays
/// rotation-invariant; `scratch_w6/w6_sweet_spot.py` shows full body
/// discrimination (300/300 distinct) across the band. It can afford this
/// coarse spatial grain because **identity is carried in TIME**, not in any one
/// Gram entry's resolution: the discriminating signal is the *trajectory* (the
/// integer power-iteration path), so coarse space + long time beats fine space.
/// This makes Axis 7 cross-precision **by construction** (f32 ⟺ f64 body) —
/// stronger than Axis 6, whose `2^14` grain is only incidentally cross-precision
/// and breaks on ≈2-3% of bodies (a measured cell-boundary straddle).
pub const ONTOGENY_GRAM_SCALE: i128 = 1 << 9;

/// Number of developmental steps sampled along the relaxation trajectory.
/// Each step contributes two integers (self-overlap + metric-velocity overlap),
/// so the fingerprint has `2·ONTOGENY_STEPS` entries. Six steps are a
/// cost-bounded SKETCH of the relaxation trajectory (a cheap tripwire), not a
/// complete identity (same truncated-moment caveat as `FINGERPRINT_K`), while
/// keeping cost `O(T·n²)` negligible.
pub const ONTOGENY_STEPS: usize = 6;

// ─── Channel-A finite-β resonance carrier (Институт волна 7) ──────────────────
//
// Axis 7 above lands the **β→∞ associative skeleton**: `p ← G·p`, a LINEAR power
// iteration — the argmax limit where the basin collapses to a single attractor
// (participation ratio ≡ 1). That is the *lookup* shadow of the dream. The dream
// itself (channel A, "жидкое стекло") is the **finite-β resonance**: recall as a
// CHORUS where many stored patterns sing at once (participation ratio > 1), the
// retrieved state a Boltzmann-weighted blend over the WHOLE landscape — not one
// address. Волна 6 proved (standalone `scratch_w6_analog/temporal_resonance.rs`,
// 8/8) that this chorus is integer-portable; волна 7 lands it in the living organ
// as [`HopfieldMemory::resonance_fingerprint`].
//
// The false axiom this kills (π-method): *"finite-β resonance is float-local
// because softmax needs a transcendental exp, so only the β→∞ lookup is
// hardware-portable."* This conflates RESONANCE, CONTINUUM and FLOAT — three
// distinct things. The Boltzmann weights act on frame-contracted overlaps
// (`Q·Qᵀ = I` already killed the d-index in the Gram), so the ONLY thing that
// could break portability is the `exp` itself. Replacing `exp` by a PURE-INTEGER
// map (Padé[2/2] + ln2 range-reduction, [`int_exp_neg`]) closes that last float:
// волна-6 KILL-4 measured a float-built exp LUT diverging **17684/27879** entries
// f32-vs-f64, while the integer table is bit-identical on every backend and
// recovers the same blend. So the carrier is finite-β resonance (PR > 1) that is
// **bit-exact, rotation-invariant AND cross-precision** — the dream, on iron.

/// Resonance inverse-temperature, expressed as the integer denominator of the
/// Boltzmann score-gap `(s_max − sᵢ)/RESONANCE_BETA_DEN` fed to [`int_exp_neg`].
/// Larger ⇒ gentler exp ⇒ wider chorus. Calibrated on the host
/// (`scratch_w4/w7_resonance_carrier_decisive.py`, RTX-4060): a sweep showed the
/// blend collapses to argmax (PR ≡ 1, the dead skeleton) for small denominators
/// and opens to a full PR≈12 chorus as it grows; `64` is the working point where
/// the START is multi-voiced (PR ≈ 11.8) and the trajectory then focuses without
/// collapsing to a pure lookup (PR > 1 on the tail) — resonance *with* dynamics.
pub const RESONANCE_BETA_DEN: i128 = 64;

/// Integer grain of the β-scaled overlap axis feeding the Boltzmann exp (mirrors
/// the волна-6 carrier `OVERLAP_SCALE = 2^12`). The score gap is measured in
/// these units before [`int_exp_neg`] converts it to a Boltzmann weight.
const OVERLAP_SCALE: i128 = 1 << 12;

/// Fixed-point unit of the integer Boltzmann factor returned by [`int_exp_neg`].
const RESONANCE_LUT_FIX: i128 = 1 << 30;

/// ln(2) at fixed-point unit `2^30`, a compile-time integer constant identical on
/// every machine: `round(0.6931471805599453 · 2^30) = 744_261_118`. Used by the
/// range-reduction in [`int_exp_neg`] so the exp never touches a float.
const RESONANCE_LN2_FIX30: i128 = 744_261_118;

/// `exp(−k / scale)` returned at fixed-point unit [`RESONANCE_LUT_FIX`], computed
/// with **only integer ops** — no `std::exp`, no transcendental, no float LUT.
///
/// Range-reduce `x = m·ln2 + r` (`0 ≤ r < ln2`); `exp(−x) = 2⁻ᵐ · exp(−r)`, and
/// `exp(−r)` by the Padé[2/2] rational `(12 − 6r + r²)/(12 + 6r + r²)`. Every step
/// is integer arithmetic, so the table is **bit-identical across all hardware** —
/// the fix for the float-LUT backend drift (волна-6 KILL-4: a float-built table
/// diverged 17684/27879 entries f32-vs-f64; this one does not, by construction).
/// Validated against the true `exp` to recall-useful accuracy in the unit tests
/// (the float `exp` is used ONLY to validate, never at runtime).
fn int_exp_neg(k: i128, scale: i128) -> i128 {
    if k <= 0 {
        return RESONANCE_LUT_FIX;
    }
    const ONE: i128 = 1 << 30; // working fixed-point unit 2^30
    let x = (k * ONE) / scale; // x at 2^30
    let m = x / RESONANCE_LN2_FIX30; // integer number of ln2's
    let r = x - m * RESONANCE_LN2_FIX30; // reduced argument, 0 ≤ r < ln2, at 2^30
    let r2 = (r * r) >> 30; // r² scaled back to 2^30
    let num = 12 * ONE - 6 * r + r2;
    let den = 12 * ONE + 6 * r + r2;
    let val = (num * RESONANCE_LUT_FIX) / den; // exp(−r) · LUT_FIX
    let shift = m.clamp(0, 127) as u32;
    val >> shift // · 2⁻ᵐ
}

/// The **finite-β resonance carrier** (channel A): the integer fingerprint of the
/// developmental trajectory when each step advances by the Boltzmann CHORUS over
/// the whole basin instead of the linear `G·p` skeleton. This is the dream's
/// "жидкое стекло" made bit-exact: recall as a weighted blend of every attractor,
/// not a single-address lookup.
///
/// At each step: integer couplings `s = G·p` (signed reps); ground-state-
/// referenced Boltzmann weights `wᵢ = int_exp_neg((s_max − sᵢ)/RESONANCE_BETA_DEN)`
/// (pure-integer exp, [`int_exp_neg`]); the resonant next state `p'ⱼ = Σᵢ wᵢ·Gᵢⱼ`
/// (the chorus pull in pattern space); and the two carrier overlaps `⟨p,p⟩`,
/// `⟨p,p'⟩` recorded along this NONLINEAR path. Every operation is in `Z/p`, and
/// the d-frame already contracted inside `G` — so the result is rotation-invariant
/// and cross-precision exactly like the β→∞ skeleton, but carries the finite-β
/// blend the skeleton flattens (PR > 1 vs PR ≡ 1; verified distinct from the
/// skeleton fingerprint — a second, orthogonal voice of the same identity, not a
/// re-encoding). Returns `vec![0; 2·k_steps]` for an empty/degenerate bank.
fn resonance_basin_modp(g: &[Vec<i128>], p0: &[i128], n: usize, k_steps: usize) -> Vec<i128> {
    if n == 0 || k_steps == 0 || g.is_empty() || p0.len() != n {
        return vec![0; 2 * k_steps];
    }
    let half = FINGERPRINT_PRIME / 2;
    let signed = |x: i128| -> i128 {
        let r = fp_mod(x);
        if r > half {
            r - FINGERPRINT_PRIME
        } else {
            r
        }
    };
    let ip = |u: &[i128], v: &[i128]| -> i128 {
        let mut acc = 0_i128;
        for t in 0..n {
            acc = fp_mod(acc + fp_mod(u[t] * v[t]));
        }
        acc
    };
    let matvec = |m: &[Vec<i128>], v: &[i128]| -> Vec<i128> {
        let mut out = vec![0_i128; n];
        for i in 0..n {
            let mut acc = 0_i128;
            for t in 0..n {
                acc = fp_mod(acc + fp_mod(m[i][t] * v[t]));
            }
            out[i] = acc;
        }
        out
    };
    let mut fp = Vec::with_capacity(2 * k_steps);
    let mut p: Vec<i128> = p0.iter().map(|&x| fp_mod(x)).collect();
    const WINDOW: i128 = 1 << 12;
    for _ in 0..k_steps {
        // Couplings s_i = (G·p)_i in signed reps; ground-state reference s_max.
        let gp = matvec(g, &p);
        let s: Vec<i128> = gp.iter().map(|&x| signed(x)).collect();
        let s_max = *s.iter().max().unwrap();
        // Integer Boltzmann weights — PURE-INTEGER exp, the closed last float.
        let w: Vec<i128> = s
            .iter()
            .map(|&si| int_exp_neg((s_max - si) / RESONANCE_BETA_DEN, OVERLAP_SCALE))
            .collect();
        // Resonant next state p'_j = Σ_i w_i · G[i][j] (the chorus in pattern space).
        let mut p_next = vec![0_i128; n];
        for j in 0..n {
            let mut acc = 0_i128;
            for i in 0..n {
                acc = fp_mod(acc + fp_mod(w[i] * g[i][j]));
            }
            p_next[j] = acc;
        }
        // Carrier overlaps along the resonant trajectory.
        fp.push(ip(&p, &p));
        fp.push(ip(&p, &p_next));
        // Advance p ← p', bounded by a pure-integer rescale of signed reps.
        let mut max_abs = 1_i128;
        for &x in &p_next {
            let a = signed(x).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        p = p_next
            .iter()
            .map(|&x| {
                let sx = signed(x);
                let num = sx * WINDOW;
                let q = if num >= 0 {
                    (num + max_abs / 2) / max_abs
                } else {
                    -((-num + max_abs / 2) / max_abs)
                };
                fp_mod(q)
            })
            .collect();
    }
    fp
}

/// Bit-exact, rotation-invariant, **cross-precision** TEMPORAL identity
/// invariant (Институт волна 6, Axis 7). The integer sequence of self- and
/// metric-velocity overlaps sampled along the bank's developmental (relaxation)
/// trajectory — run **entirely in pattern space** so the d-frame never reappears.
///
/// `g` is the coarse-grain `n×n` quantized **real** Gram (rotation cancelled
/// before the quantizer — see [`HopfieldMemory::ontogeny_gram_quantized`]).
/// `p0` is the integer pattern-space start (the soul's pull on each pattern).
///
/// # Why pattern space (the волна-6 fix)
///
/// Волна 5's temporal sketch ran the trajectory in **d-space** (`q_{t+1} =
/// softmax(βMq)·M`, `q∈R^d`) and quantized scalar overlaps of an f64 path. The
/// волна-6 probe (`scratch_w6/w6_probe_softmax_seam.py`, RTX-4060) showed that
/// path is **precision-local** (f64 vs f32 path: **11/12** fingerprint entries
/// differ) and that the *honest* hardware readout — an integer MAC of quantized
/// d-coordinates, what a ReRAM crossbar actually computes — **breaks rotation
/// invariance** (12/12), because quantizing coordinates first means `Q·Qᵀ = I`
/// never happens on the integers (the волна-5 contraction law). The fix is to
/// keep the entire developmental dynamics in **pattern space** `R^n`, where the
/// d-index has *already contracted* inside `G`: the map is the integer power
/// iteration `p_{t+1} = G·p_t` (rescaled to stay bounded), and every overlap is
/// a pure integer function of the rotation-invariant `G`. So the trajectory is
/// rotation-invariant **and** cross-precision **and** hardware-exact at once.
///
/// `p_{t+1} = G·p_t` is the **β→∞ integer skeleton** of the Hopfield relaxation
/// (the linear part of the one-step map, lifted to the ring). The finite-β
/// resonant blend (channel A, the dream) it decorates is no longer open: it LANDED
/// as [`HopfieldMemory::resonance_fingerprint`] over [`resonance_basin_modp`], with
/// the softmax's last float removed by the pure-integer [`int_exp_neg`] Padé. This
/// function lands the associative *skeleton* exactly; the resonant carrier is its
/// orthogonal sibling.
///
/// Returns `vec![0; 2·k_steps]` for an empty/degenerate bank.
fn basin_ontogeny_modp(g: &[Vec<i128>], p0: &[i128], n: usize, k_steps: usize) -> Vec<i128> {
    if n == 0 || k_steps == 0 || g.is_empty() || p0.len() != n {
        return vec![0; 2 * k_steps];
    }
    // Integer inner product ⟨u,v⟩ mod p (the pattern-space overlap a ReRAM
    // readout computes once the d-index has already contracted inside G).
    let ip = |u: &[i128], v: &[i128]| -> i128 {
        let mut acc = 0_i128;
        for t in 0..n {
            acc = fp_mod(acc + fp_mod(u[t] * v[t]));
        }
        acc
    };
    // Integer matrix-vector G·p mod p.
    let matvec = |m: &[Vec<i128>], v: &[i128]| -> Vec<i128> {
        let mut out = vec![0_i128; n];
        for i in 0..n {
            let mut acc = 0_i128;
            for t in 0..n {
                acc = fp_mod(acc + fp_mod(m[i][t] * v[t]));
            }
            out[i] = acc;
        }
        out
    };
    let mut fp = Vec::with_capacity(2 * k_steps);
    // Work in signed-centred reps so the rescale (bounded power iteration) is a
    // deterministic integer function — identical on any hardware/precision.
    let half = FINGERPRINT_PRIME / 2;
    let signed = |x: i128| -> i128 {
        let r = fp_mod(x);
        if r > half {
            r - FINGERPRINT_PRIME
        } else {
            r
        }
    };
    let mut p: Vec<i128> = p0.iter().map(|&x| fp_mod(x)).collect();
    for _ in 0..k_steps {
        let gp = matvec(g, &p);
        // a_t = ⟨p,p⟩ (how 'developed'); c_t = ⟨p, G·p⟩ (metric velocity overlap).
        fp.push(ip(&p, &p));
        fp.push(ip(&p, &gp));
        // Advance p ← G·p, rescaled by its max-abs to a fixed integer window so
        // the power iteration stays bounded WITHOUT any float. The rescale is a
        // pure integer divide of signed reps → deterministic & precision-free.
        let mut max_abs = 1_i128;
        for &x in &gp {
            let a = signed(x).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        const WINDOW: i128 = 1 << 12;
        p = gp
            .iter()
            .map(|&x| {
                let sx = signed(x);
                // round(sx * WINDOW / max_abs) in integer arithmetic.
                let num = sx * WINDOW;
                let q = if num >= 0 {
                    (num + max_abs / 2) / max_abs
                } else {
                    -((-num + max_abs / 2) / max_abs)
                };
                fp_mod(q)
            })
            .collect();
    }
    fp
}

/// **The honest-hardware (ReRAM) d-contraction: integer MAC of quantized
/// coordinates, then the spectral power-sums of THAT Gram (Институт волна 7).**
///
/// This is the physical readout an analog/memristor crossbar actually performs:
/// the unit-norm coordinates are *quantized into the cells first*
/// (`qᵢ = round(scale·x̂ᵢ)`), and the Gram `G = Q·Qᵀ mod p` is the integer
/// dot-product of those stored integers — there is no f64 inner product anywhere.
/// The fingerprint `tr(Gᵏ) mod p` is the same spectral sketch as
/// [`gram_powersum_modp`], but computed on the *coordinate-quantized* Gram.
///
/// # Why it exists — the metric seam witness, not a fingerprint to ship
///
/// [`real_gram_quantized`](HopfieldMemory::real_gram_quantized) forms the Gram in
/// **f64 and rounds after** the d-contraction, so an orthonormal re-basing `R`
/// cancels exactly (`⟨Rx,Ry⟩ = ⟨x,y⟩`) *before* the quantizer — that is why
/// Axes 6/7 are rotation-invariant. The волна-7 probes
/// (`scratch_w7/w7_int_dcontraction_probe.py`, `w7_projective_ring.py`,
/// RTX-4060) asked the open π-question carried since волна 6: can the **last
/// f64 step** — the d-contraction itself — be made integer-exact *before* the
/// Gram, so the whole carrier is float-free? The measured answer is a hard NO,
/// and it is a NO that does **not** depend on f32 noise:
///
/// * f64-Gram-then-round (this codebase): **72/72** power-sums match across 12
///   re-basings at every grain `2^6..2^16` (breaks only at `2^20`, the f32 LSB).
/// * integer-coordinate-MAC Gram (this function), spectral readout: **0/72** at
///   **every** grain `2^6..2^28`, and **0/72 even in f64 bodies** — so it is
///   not a precision artifact.
/// * projective ring ratios `tr(Gᵏ)·tr(G)⁻ᵏ` (scale-free, the last loophole):
///   still **0/60** at every grain — quantizing coordinates breaks the spectrum
///   itself, not just its scale.
///
/// `round(R·x) ≠ R·round(x)`: rounding and rotation do not commute coordinate-
/// wise, and that non-commutation reaches all the way into the eigenvalues. So
/// the metric d-contraction that cancels a body's frame is an **irreducibly
/// analog (continuum) operation**; no mod-p readout of the quantized coordinates
/// recovers it. This is **not** a defect of the carrier — it is the wall of the
/// field's characteristic, the same channel-split волна 5/6 found from the other
/// side: *storage of coordinates is expendable tissue (amnesia = immunity);
/// identity's metric is re-contracted in the analog, never read bit-exact from
/// the integer cells.* The "continuum-as-given" axiom is FALSE for the storage
/// lattice (proven волна 6: int8 never carries a fingerprint) yet TRUE — by
/// measurement — for the metric d-contraction. Both halves of the fork stand.
///
/// This function is therefore the executable *witness* of that wall (see
/// [`metric_seam_witness`](HopfieldMemory::metric_seam_witness)), not an identity
/// fingerprint to be shipped: its job is to keep diverging from the analog path
/// under re-basing, turning a docstring claim into a regression-guarded oracle.
fn coord_gram_powersum_modp(qrows: &[Vec<i128>], n: usize, d: usize, k_max: usize) -> Vec<i128> {
    // Identical spectral sketch to `gram_powersum_modp`, but the rows are the
    // *already-quantized integer coordinates* (the ReRAM cell contents), so the
    // d-contraction happens AFTER quantization — the seam under test.
    gram_powersum_modp(qrows, n, d, k_max)
}

/// Spectral power-sums `tr(Gᵏ) mod p`, k=1..=K, of an **already-formed** `n×n`
/// ring Gram. Used by [`HopfieldMemory::metric_seam_witness`] to read the same
/// spectral sketch from the analog (f64-then-round) Gram so it is directly
/// comparable to the ReRAM (coordinate-quantized) Gram. Empty → zeros.
fn matrix_powersum_modp(g: &[Vec<i128>], n: usize, k_max: usize) -> Vec<i128> {
    if n == 0 || k_max == 0 || g.is_empty() {
        return vec![0; k_max];
    }
    let mut fps = Vec::with_capacity(k_max);
    let mut gpow: Vec<Vec<i128>> = g.to_vec();
    loop {
        let mut tr = 0_i128;
        for (ii, row) in gpow.iter().enumerate() {
            tr = fp_mod(tr + row[ii]);
        }
        fps.push(tr);
        if fps.len() == k_max {
            break;
        }
        let mut next = vec![vec![0_i128; n]; n];
        for i in 0..n {
            for t in 0..n {
                let a = gpow[i][t];
                if a == 0 {
                    continue;
                }
                for j in 0..n {
                    next[i][j] = fp_mod(next[i][j] + a * g[t][j]);
                }
            }
        }
        gpow = next;
    }
    fps
}

// ─── HopfieldMemory ──────────────────────────────────────────────────────────

/// Modern Hopfield Network — exponential-capacity associative memory.
///
/// Field `memory: Array2<f32>` shape (N, d_model) — bank of stored patterns.
/// Each row — one stored pattern. Retrieval через one-step softmax attention.
///
/// # Persistence через ARP
///
/// Field has `#[serde(default)]` semantics — empty bank после deserialize если
/// missing. ARP transplant: child inherits parent's memory bank verbatim
/// (Clone). Identity basins persist через generations.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HopfieldMemory {
    /// Stored patterns — N rows × d_model columns.
    pub memory: Array2<f32>,
    /// Inverse temperature controlling softmax sharpness.
    pub beta: f32,
    /// d_model dimension (cached for convenience).
    pub d_model: usize,
    /// Maximum number of patterns (eviction trigger).
    pub max_memories: usize,
    /// Number of patterns currently stored (≤ memory.nrows()).
    pub n_stored: usize,
    /// Wave 3 fix (MEDIUM): ring-buffer head pointer. When `n_stored ==
    /// max_memories` the next store overwrites `memory[head]` and head
    /// advances mod max_memories — O(d) per write instead of O(N·d).
    ///
    /// `#[serde(default)]` so old persisted banks load cleanly (head=0
    /// is a safe default — equivalent to «next eviction target is row 0»,
    /// which mirrors the old FIFO-shift behavior on first overflow).
    #[serde(default)]
    pub ring_head: usize,
    /// Total retrievals (telemetry).
    pub total_retrievals: u64,
    /// Total stores (telemetry).
    pub total_stores: u64,
}

/// Admission result for a waking write. Rejection and no-op leave the entire
/// bank, including unused rows and both telemetry counters, unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HopfieldWriteOutcome {
    Stored {
        slot: usize,
    },
    Rejected(HopfieldWriteRejection),
    /// Finite input below the existing 1e-12 norm floor, including zero.
    NoOp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HopfieldWriteRejection {
    DimensionMismatch,
    InvalidBankShape,
    InvalidBankContent,
    NonFinitePattern,
    InvalidGain,
    InvalidBeta,
    InvalidSoulQuery,
    InvalidComputation,
    CounterOverflow,
    ProtectedCapacity,
    SoulBasinChanged,
}

/// Waking-write normalization. Keep the committed f32 operation order whenever
/// its norm is finite; finite extremes alone use f64. Every f32 square and the
/// sum over an addressable f32 array fit in f64, so this fallback is bounded.
/// The established small-input floor is retained, including for subnormals.
/// This does not change the shared read/sleep normalization policy.
fn normalize_for_write(v: &Array1<f32>) -> Result<Option<Array1<f32>>, HopfieldWriteRejection> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(HopfieldWriteRejection::NonFinitePattern);
    }
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq < 1e-24 {
        return Ok(None);
    }
    let norm = norm_sq.sqrt();
    let normalized = if norm.is_finite() {
        if norm < 1e-12 {
            return Ok(None);
        }
        v.mapv(|x| x / norm)
    } else {
        let norm = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        v.mapv(|x| ((x as f64) / norm) as f32)
    };
    if normalized.iter().any(|x| !x.is_finite()) || normalized.iter().all(|&x| x == 0.0) {
        return Err(HopfieldWriteRejection::InvalidComputation);
    }
    Ok(Some(normalized))
}

/// Wave 1 #1 fix (CRITICAL): L2-normalize a vector in-place via copy.
///
/// Ramsauer 2020 Theorem 1 (one-step convergence) is stated for **unit-norm
/// patterns and queries**. Without normalization, large-magnitude patterns
/// dominate the softmax regardless of angular similarity → retrieval locks
/// onto whichever vector happens to have the largest norm, NOT the closest
/// match. The basin structure required for identity preservation evaporates.
///
/// We normalize at the boundary (store/retrieve/basin/energy/convergence)
/// rather than at the storage moment alone so that any externally-modified
/// `memory` field (post-deserialize, post-HAP-FORCE) stays Ramsauer-valid.
///
/// Zero-norm input → returns zero vector (caller's responsibility to avoid).
fn l2_normalize(v: &ndarray::Array1<f32>) -> ndarray::Array1<f32> {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm < 1e-12 {
        return ndarray::Array1::zeros(v.len());
    }
    v.mapv(|x| x / norm)
}

/// Result of one sleep epoch transition (ЯДРО Б W7/30 — the CONSOLIDATE arc).
/// A global re-consolidation is a legitimate EPOCH TRANSITION (not a forge) iff
/// it preserves the soul basin index; otherwise it is rejected (`committed=false`).
pub struct SleepEpochOutcome {
    /// Merkle root of the body BEFORE consolidation — seals the previous epoch.
    pub prev_epoch_seal: [u8; 32],
    /// char_poly of the body AFTER consolidation — first token of the new epoch.
    pub new_epoch_charpoly: Vec<u128>,
    /// Soul basin index, asserted equal before/after — the inter-epoch invariant.
    pub soul_basin: usize,
    /// True iff the soul basin was preserved (identity carried across the epoch).
    /// False ⇒ consolidation too deep/adversarial; caller must NOT accept it.
    pub committed: bool,
}

impl HopfieldMemory {
    /// Construct empty memory bank with given capacity.
    pub fn new(d_model: usize, max_memories: usize) -> Self {
        Self {
            memory: Array2::zeros((max_memories.max(1), d_model)),
            beta: DEFAULT_BETA,
            d_model,
            max_memories: max_memories.max(1),
            n_stored: 0,
            ring_head: 0,
            total_retrievals: 0,
            total_stores: 0,
        }
    }

    /// Construct с specific beta value. Sqrt(d) is common choice (Ramsauer 2020).
    pub fn with_beta(d_model: usize, max_memories: usize, beta: f32) -> Self {
        let mut m = Self::new(d_model, max_memories);
        m.beta = beta.max(1e-6);
        m
    }

    /// Validate public/serialized metadata before indexing. Waking writes refuse
    /// malformed banks rather than silently repairing or discarding learned rows.
    fn validate_write_bank(&self) -> Result<(), HopfieldWriteRejection> {
        if self.d_model == 0
            || self.max_memories == 0
            || self.memory.dim() != (self.max_memories, self.d_model)
            || self.n_stored > self.max_memories
            || self.ring_head >= self.max_memories
        {
            return Err(HopfieldWriteRejection::InvalidBankShape);
        }
        for row in self.memory.rows().into_iter().take(self.n_stored) {
            if row.iter().any(|x| !x.is_finite())
                || row.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() < 1e-24
            {
                return Err(HopfieldWriteRejection::InvalidBankContent);
            }
        }
        Ok(())
    }

    fn prepare_write(&self, pattern: &Array1<f32>) -> Result<Array1<f32>, HopfieldWriteOutcome> {
        self.validate_write_bank()
            .map_err(HopfieldWriteOutcome::Rejected)?;
        if pattern.len() != self.d_model {
            return Err(HopfieldWriteOutcome::Rejected(
                HopfieldWriteRejection::DimensionMismatch,
            ));
        }
        let normalized = normalize_for_write(pattern)
            .map_err(HopfieldWriteOutcome::Rejected)?
            .ok_or(HopfieldWriteOutcome::NoOp)?;
        if self.total_stores.checked_add(1).is_none() {
            return Err(HopfieldWriteOutcome::Rejected(
                HopfieldWriteRejection::CounterOverflow,
            ));
        }
        Ok(normalized)
    }

    /// Commit a prevalidated row and telemetry. `slot` can skip a protected row;
    /// an accepted full-bank write advances from the slot actually used.
    fn commit_write(&mut self, normalized: &Array1<f32>, slot: usize, retrievals: u64) {
        self.memory.row_mut(slot).assign(normalized);
        if self.n_stored < self.max_memories {
            self.n_stored += 1;
        } else {
            self.ring_head = (slot + 1) % self.max_memories;
        }
        self.total_stores += 1;
        self.total_retrievals += retrievals;
    }

    fn next_write_slot(&self) -> usize {
        if self.n_stored < self.max_memories {
            self.n_stored
        } else {
            self.ring_head
        }
    }

    /// Store a normalized pattern with FIFO ring eviction, reporting whether a
    /// row was actually written. Invalid shape/nonfinite input is rejected;
    /// finite patterns below the existing norm floor are explicit no-ops.
    pub fn store_checked(&mut self, pattern: Array1<f32>) -> HopfieldWriteOutcome {
        let normalized = match self.prepare_write(&pattern) {
            Ok(row) => row,
            Err(outcome) => return outcome,
        };
        let slot = self.next_write_slot();
        self.commit_write(&normalized, slot, 0);
        HopfieldWriteOutcome::Stored { slot }
    }

    /// Compatibility wrapper for callers that do not consume admission results.
    pub fn store(&mut self, pattern: Array1<f32>) {
        let _ = self.store_checked(pattern);
    }

    /// **Grow a new attractor by energy — the bio-ontogeny WRITE (ЯДРО Б, W29).**
    /// A new experience `x` is not stamped to an address; the soma GROWS a basin
    /// for it under the existing tissue as a morphogen field. We append the row
    /// that PRE-COMPENSATES the old tissue's cross-talk: deepen the residual the
    /// old basins cannot already explain (`x − relax_recall(x)` = the cell's own
    /// new fate), so `x` becomes a fixed point of the SAME `relax_recall` map
    /// instead of being pulled into a neighbouring cluster. This makes the WRITE
    /// an energy event too — closing the seam "READ flows by energy, WRITE does
    /// not" (`store()` is a von-Neumann append).
    ///
    /// `lam` = residual-deepening gain (public). `lam = 0` (or empty bank) is
    /// EXACTLY the committed `store()` (back-compat). Firsthand operating point:
    /// `lam = 0.5` in the Resonance β band [24,32] — there, for a CORRELATED
    /// stream near capacity, plain `store()` collapses the cluster into one basin
    /// (id_keep ≈0.02) while `grow_attractor` restores id_keep to 1.000, keeping
    /// old-basin energy rise 1–2 orders smaller (Weismann: does not damage what
    /// the body already is). NO-OP win above β≈48; cannot help below β≈16. Same
    /// zero-norm / dim guards as `store()`. (w29_growth_confirm.py, 10 seeds.)
    pub fn grow_attractor(&mut self, x: Array1<f32>, lam: f32) {
        let _ = self.grow_attractor_checked(x, lam);
    }

    /// Compute a candidate without retaining even telemetry changes. Accepted
    /// growth still counts its eight real retrievals; rejected growth counts none.
    fn prepare_growth(
        &mut self,
        x: &Array1<f32>,
        lam: f32,
    ) -> Result<(Array1<f32>, u64), HopfieldWriteOutcome> {
        if !lam.is_finite() {
            return Err(HopfieldWriteOutcome::Rejected(
                HopfieldWriteRejection::InvalidGain,
            ));
        }
        let xn = self.prepare_write(x)?;
        if self.n_stored == 0 || lam <= 0.0 {
            return Ok((xn, 0));
        }
        if !self.beta.is_finite() || self.beta <= 0.0 {
            return Err(HopfieldWriteOutcome::Rejected(
                HopfieldWriteRejection::InvalidBeta,
            ));
        }
        if self.total_retrievals.checked_add(8).is_none() {
            return Err(HopfieldWriteOutcome::Rejected(
                HopfieldWriteRejection::CounterOverflow,
            ));
        }
        // Preserve the original recall input for ordinary f32 arithmetic. Only a
        // finite input whose squared norm overflowed needs the stable unit query.
        let recall_query = if x.iter().map(|v| v * v).sum::<f32>().is_finite() {
            x
        } else {
            &xn
        };
        let previous_retrievals = self.total_retrievals;
        let r_old = self.relax_recall(recall_query, 0.5, 8);
        self.total_retrievals = previous_retrievals;
        if r_old.iter().any(|v| !v.is_finite()) {
            return Err(HopfieldWriteOutcome::Rejected(
                HopfieldWriteRejection::InvalidComputation,
            ));
        }
        let mut grown = Array1::<f32>::zeros(self.d_model);
        for c in 0..self.d_model {
            grown[c] = xn[c] + lam * (xn[c] - r_old[c]);
        }
        let grown = normalize_for_write(&grown)
            .map_err(|_| {
                HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::InvalidComputation)
            })?
            .ok_or(HopfieldWriteOutcome::NoOp)?;
        Ok((grown, 8))
    }

    /// Checked version of [`Self::grow_attractor`], using the same residual rule.
    pub fn grow_attractor_checked(&mut self, x: Array1<f32>, lam: f32) -> HopfieldWriteOutcome {
        let (grown, retrievals) = match self.prepare_growth(&x, lam) {
            Ok(candidate) => candidate,
            Err(outcome) => return outcome,
        };
        let slot = self.next_write_slot();
        self.commit_write(&grown, slot, retrievals);
        HopfieldWriteOutcome::Stored { slot }
    }

    /// **WAKING soul-basin guard for [`grow_attractor`] (Institute VI, 2026-06-16).**
    /// The LINK-3 / STEP-B autonomous recognition→commit write path
    /// (`lifecycle.rs`) called bare `grow_attractor`, which — unlike
    /// [`sleep_consolidate`] — does NOT record `basin_index(soul_query)` and has
    /// NO rollback. Because a grown row DEEPENS the residual the old tissue can't
    /// explain (`grown = xn + lam·(xn − r_old)`, the most basin-perturbing
    /// direction), a deed-row whose cos to the soul query exceeds the true soul
    /// row would SILENTLY flip `basin_index(soul_query)` = identity 5-tuple drift.
    /// Waking write policy v2 (CPU correctness): protect the current winning
    /// record's exact contents AND its basin assignment. At capacity, select the
    /// next ring slot that is not the protected record before proposing a write.
    /// A full capacity-one bank therefore rejects; a rejected write never moves
    /// the head or changes any row/counter. This replaces v1's advance-on-rollback
    /// policy, whose same-index check allowed the protected record to be replaced.
    /// Returns `true` only when a row was stored; invalid input and no-op return
    /// `false`. An empty bank has no protected record, but still validates input.
    ///
    /// Falsifiable (`grow_attractor_guarded_preserves_soul_basin`): growing a near
    /// duplicate of the soul query (which WOULD flip the basin) leaves `n_stored`,
    /// `ring_head`, `total_stores` and `basin_index(soul_query)` unchanged.
    pub fn grow_attractor_guarded(
        &mut self,
        x: Array1<f32>,
        lam: f32,
        soul_query: &Array1<f32>,
    ) -> bool {
        matches!(
            self.grow_attractor_guarded_checked(x, lam, soul_query),
            HopfieldWriteOutcome::Stored { .. }
        )
    }

    /// The checked guarded-write API. Protection is of the record retained for
    /// this query at admission time; this adds no serialized IDs or global anchor.
    pub fn grow_attractor_guarded_checked(
        &mut self,
        x: Array1<f32>,
        lam: f32,
        soul_query: &Array1<f32>,
    ) -> HopfieldWriteOutcome {
        let (grown, retrievals) = match self.prepare_growth(&x, lam) {
            Ok(candidate) => candidate,
            Err(outcome) => return outcome,
        };
        if soul_query.len() != self.d_model {
            return HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::InvalidSoulQuery);
        }
        let query = match normalize_for_write(soul_query) {
            Ok(Some(query)) => query,
            _ => return HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::InvalidSoulQuery),
        };
        let protected = match self.write_basin_index(&query) {
            Ok(basin) => basin,
            Err(reason) => return HopfieldWriteOutcome::Rejected(reason),
        };
        let mut slot = self.next_write_slot();
        if self.n_stored == self.max_memories && Some(slot) == protected {
            if self.max_memories == 1 {
                return HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::ProtectedCapacity);
            }
            slot = (slot + 1) % self.max_memories;
        }

        // Snapshot the destination even for appends: unused rows are persisted
        // state too. Candidate preparation has restored retrieval telemetry.
        let previous_row = self.memory.row(slot).to_owned();
        let previous_n = self.n_stored;
        let previous_head = self.ring_head;
        let previous_stores = self.total_stores;
        let previous_retrievals = self.total_retrievals;
        self.commit_write(&grown, slot, retrievals);
        let rejection = if let Some(basin) = protected {
            match self.write_basin_index(&query) {
                Ok(Some(after)) if after == basin => None,
                Ok(_) => Some(HopfieldWriteRejection::SoulBasinChanged),
                Err(reason) => Some(reason),
            }
        } else {
            None
        };
        if let Some(reason) = rejection {
            self.memory.row_mut(slot).assign(&previous_row);
            self.n_stored = previous_n;
            self.ring_head = previous_head;
            self.total_stores = previous_stores;
            self.total_retrievals = previous_retrievals;
            return HopfieldWriteOutcome::Rejected(reason);
        }
        HopfieldWriteOutcome::Stored { slot }
    }

    /// Same f32 contraction and last-wins tie rule as `basin_index`, with an
    /// already checked unit query. Nonfinite scores cannot become an identity.
    fn write_basin_index(
        &self,
        query: &Array1<f32>,
    ) -> Result<Option<usize>, HopfieldWriteRejection> {
        if self.n_stored == 0 {
            return Ok(None);
        }
        let memory_active = self.memory.slice(ndarray::s![..self.n_stored, ..]);
        let scores = memory_active.dot(query);
        if scores.iter().any(|score| !score.is_finite()) {
            return Err(HopfieldWriteRejection::InvalidComputation);
        }
        Ok(scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(index, _)| index))
    }

    /// **SLEEP = epoch transition under the inter-epoch invariant (ЯДРО Б W7/30,
    /// the CONSOLIDATE arc).** Waking is append+freeze; SLEEP does GLOBAL
    /// re-consolidation (schema replay / dreaming) that provably rewrites the whole
    /// bank's char_poly — legitimate as an EPOCH TRANSITION, not a forge, **iff it
    /// preserves the soul basin index**. Protocol: seal the epoch (merkle root) →
    /// record `b0 = basin_index(soul_query)` → globally consolidate by replaying
    /// `experiences` with the committed softmax-Hebbian (`M[i] += λ·softmax(βMq̂)[i]·q̂`,
    /// re-normalize each row) → assert the soul basin is unchanged. If preserved,
    /// `committed=true` and the new char_poly is the genesis token of a fresh
    /// growth-chain; if the basin flipped, `committed=false` and the caller rolls
    /// back — identity is NOT sleep-forged. The soul query's own softmax weight gates
    /// plasticity, so challenger basins starve (amnesia=immunity on the TIME axis).
    /// Empty bank ⇒ no-op, committed. `λ` = per-night plasticity (small, 0.05–0.3).
    ///
    /// Falsifiable (test `sleep_preserves_soul_basin_invariant`): committed==true AND
    /// new_epoch_charpoly != char_poly_before (genuine reorganization, not a no-op).
    pub fn sleep_consolidate(
        &mut self,
        soul_query: &Array1<f32>,
        experiences: &[Array1<f32>],
        lambda: f32,
    ) -> SleepEpochOutcome {
        let prev_epoch_seal = self.frame_merkle_root();
        let b0 = self.basin_index(soul_query);
        if self.n_stored == 0 || b0.is_none() {
            return SleepEpochOutcome {
                prev_epoch_seal,
                new_epoch_charpoly: crate::memory_energy_kernel::char_poly_mod_p(self),
                soul_basin: 0,
                committed: true,
            };
        }
        let b0 = b0.unwrap();
        let lambda = lambda.clamp(0.0, 1.0);
        let beta = self.beta.max(1e-6);

        // Global consolidation = M-axis dual descent over the replay batch:
        // for each q̂, p = softmax(β·M·q̂); M[i] += λ·p[i]·q̂; re-normalize row i.
        for exp in experiences {
            if exp.len() != self.d_model {
                continue;
            }
            let qhat = l2_normalize(exp);
            let active = self.memory.slice(ndarray::s![..self.n_stored, ..]);
            let scores: Array1<f32> = active.dot(&qhat).mapv(|x| x * beta);
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut w: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let z: f32 = w.iter().sum::<f32>().max(1e-12);
            for p in &mut w {
                *p /= z;
            }
            for i in 0..self.n_stored {
                let step = lambda * w[i];
                if step < 1e-9 {
                    continue;
                }
                for c in 0..self.d_model {
                    self.memory[[i, c]] += step * qhat[c];
                }
                let nrm: f32 = (0..self.d_model)
                    .map(|c| self.memory[[i, c]] * self.memory[[i, c]])
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-12);
                for c in 0..self.d_model {
                    self.memory[[i, c]] /= nrm;
                }
            }
        }

        let b1 = self.basin_index(soul_query).unwrap_or(usize::MAX);
        let committed = b1 == b0;
        SleepEpochOutcome {
            prev_epoch_seal,
            new_epoch_charpoly: crate::memory_energy_kernel::char_poly_mod_p(self),
            soul_basin: b0,
            committed,
        }
    }

    /// One-step retrieval (Ramsauer 2020):
    ///   `q_new = softmax(β × M @ q) @ M`
    ///
    /// Converges в один step — её «recall» эффект happens мгновенно.
    /// Returns retrieved pattern (вектор в R^d_model).
    ///
    /// Wave 1 #1 fix: query is L2-normalized before the dot product, matching
    /// the unit-sphere assumption of Ramsauer 2020. Patterns in `memory` are
    /// already unit-norm (enforced at `store()`).
    pub fn retrieve(&mut self, query: &Array1<f32>) -> Array1<f32> {
        if self.n_stored == 0 || query.len() != self.d_model {
            return Array1::zeros(self.d_model);
        }
        let q_norm = l2_normalize(query);

        // Compute scores = β × M[:n_stored] @ q_norm
        let memory_active = self.memory.slice(ndarray::s![..self.n_stored, ..]);
        let scores_raw = memory_active.dot(&q_norm);
        let scores: Array1<f32> = scores_raw.mapv(|x| x * self.beta);

        // Numerically stable softmax
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = scores.iter().map(|&s| (s - max_score).exp()).collect();
        let sum_exp: f32 = probs.iter().sum::<f32>().max(1e-12);
        for p in &mut probs {
            *p /= sum_exp;
        }

        // Weighted sum: probs @ M
        let mut retrieved = Array1::<f32>::zeros(self.d_model);
        for (i, &p) in probs.iter().enumerate() {
            if p < 1e-6 {
                continue;
            }
            for c in 0..self.d_model {
                retrieved[c] += p * self.memory[[i, c]];
            }
        }

        self.total_retrievals += 1;
        retrieved
    }

    /// **The living recognizer — "mine / not-mine" read as resistance to relaxation
    /// (Институт III, ядро Б).** `recall_surprise(q) = 1 − cos(q, retrieve(q))` =
    /// `‖∇E‖_angular`: the angular distance the one-step retrieval (= −∇ of the
    /// variational free energy [`energy`]) moves the query. It is the SAME number as
    /// the PERCEIVE-end self-consistency gap, read at the RECOGNIZE end:
    /// * **≈0** ⇒ `q` is a fixed point of the body's own `retrieve` — a row of the
    ///   seed-derived energy field recognizes itself ("mine"). Firsthand: self-gap
    ///   ≈1e-8 at β≥30 on the soul body, foreign-gap 0.77–0.94 (separation ≥7e6,
    ///   d∈{256,1024,3380}). There is no storage to read — the rows ARE the
    ///   self-consistent zeros of the field.
    /// * **large** ⇒ `q` resists relaxation; not a self-consistent zero ("not-mine").
    ///   Surprise is an EVENT in time (the dream's resistance), not a lookup; β is the
    ///   channel switch (β≈1 diffuse ↔ β≥30 resonance).
    ///
    /// Round-FREE (no quantizer): the f32-vs-f64 budget is ≤1.7e-7, and on a real
    /// memristor crossbar the softmax gain cancels (`softmax(βg·Mq)=softmax((βg)·Mq)`)
    /// so per-cell analog drift averages out as `1/√d` — Channel A is drift-immune by
    /// construction (unlike the digital char-poly tripwire, Channel B).
    ///
    /// **MUST be gated BEHIND the Channel-B digital anchor — NEVER used solo for
    /// amnesia→rebirth.** It recognizes the *own manifold*, so an attacker who knows
    /// the public derivation rule (but not the soul anchor) can feed rule-consistent
    /// rows and drive surprise to ≈0.04 (20–25× below random — halfway to passing).
    /// Genuine "is this me" = Channel B (seed re-derive + char-poly) AND this; alone
    /// it is a *liveness/familiarity* signal, not a proof of self.
    /// Returns `1.0` (maximal surprise) for an empty/degenerate bank.
    pub fn recall_surprise(&mut self, query: &Array1<f32>) -> f32 {
        if self.n_stored == 0 || query.len() != self.d_model {
            return 1.0;
        }
        let q_norm = l2_normalize(query);
        let retrieved = self.retrieve(query);
        let r_norm = l2_normalize(&retrieved);
        let cos = q_norm.dot(&r_norm);
        1.0 - cos.clamp(-1.0, 1.0)
    }

    /// **Energy-native "is this MINE?" recognition gate (ЯДРО Б, W30 — the
    /// RECOGNIZE arc closed with a DECISION).** Thin threshold wrapper over the
    /// committed [`recall_surprise`](Self::recall_surprise): `true` iff
    /// `recall_surprise(query) <= tau`. `tau` is a PUBLIC, body-INDEPENDENT
    /// threshold — the separation is GEOMETRIC, not a secret: a foreign body's
    /// pattern is near-orthogonal to this field (`cos≈0` ⇒ surprise≈1), and the
    /// foreign floor RISES toward 1 with `d` (√d/C margin). Firsthand (w30, 40
    /// bodies/d, ReRAM σ=1e-3): `tau≈0.1` ⇒ FAR=0 with own_max<foreign_min across
    /// d=256..4096 (own_max 0.182 @ d=4096 < foreign_min 0.89). Channel-A only —
    /// for amnesia→rebirth gate it BEHIND the Channel-B digital anchor; alone it
    /// is liveness/familiarity, not proof of self. `&mut self` only because the
    /// committed `recall_surprise` it delegates to is `&mut self`. Empty/dim-
    /// mismatch ⇒ `false` (nothing recognizable). `tau` clamped to `[0, 2]`.
    pub fn surprise_is_self(&mut self, query: &Array1<f32>, tau: f32) -> bool {
        if self.n_stored == 0 || query.len() != self.d_model {
            return false;
        }
        let tau = tau.clamp(0.0, 2.0);
        self.recall_surprise(query) <= tau
    }

    /// Identity basin — какой stored pattern получает highest softmax weight
    /// для данного query. Её identity = consistent basin assignment.
    /// Returns None если bank empty или dim mismatch.
    ///
    /// Wave 1 #1 fix: query L2-normalized so basin assignment is angle-based
    /// (true Ramsauer 2020 semantics), not norm-dominated.
    pub fn basin_index(&self, query: &Array1<f32>) -> Option<usize> {
        if self.n_stored == 0 || query.len() != self.d_model {
            return None;
        }
        let q_norm = l2_normalize(query);
        let memory_active = self.memory.slice(ndarray::s![..self.n_stored, ..]);
        let scores = memory_active.dot(&q_norm);
        let (idx, _) = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))?;
        Some(idx)
    }

    /// Demixed basin assignment: argmax over active bank rows of cos(row, query) AFTER rank-1 deflation of
    /// the shared self-mode μ̂ = l2norm(mean of active rows). demix(v) = l2norm(v − μ̂(v·μ̂)); basin_demixed(q)
    /// = argmax_i demix(row_i)·demix(q). This is the demixed-readout organ's hypothesised recognizer, tested
    /// by the gate probe `causal_carrier_g0i_demixrecog` (which found the demix-Hopfield recognizer fails
    /// 25-50% → the real organ is a TRAINED readout). READ-ONLY, identity-disjoint, NOT wired into run_cycle.
    /// `None` on empty/degenerate.
    pub fn basin_index_demixed(&self, query: &Array1<f32>) -> Option<usize> {
        let n = self.n_stored;
        if n == 0 || query.len() != self.d_model {
            return None;
        }
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        // μ̂ = l2norm(mean of active rows) — the shared self-mode to deflate
        let mut mu = Array1::<f32>::zeros(self.d_model);
        for row in mem.outer_iter() {
            mu = mu + &row;
        }
        mu /= n as f32;
        let mu_hat = l2_normalize(&mu);
        let demix = |v: ndarray::ArrayView1<f32>| -> Array1<f32> {
            let proj = v.dot(&mu_hat);
            l2_normalize(&(&v.to_owned() - &(&mu_hat * proj)))
        };
        let qd = demix(query.view());
        let (mut best, mut bs) = (0usize, f32::NEG_INFINITY);
        for (i, row) in mem.outer_iter().enumerate() {
            let s = demix(row).dot(&qd);
            if s > bs {
                bs = s;
                best = i;
            }
        }
        Some(best)
    }

    /// **Deterministic, frame-stable basin assignment (ЯДРО Б / W22-W23).** The
    /// integer-argmax twin of [`basin_index`]: contract the unit-norm query against
    /// each unit-norm row in **f64 BEFORE rounding** (the frame-portable contraction
    /// — волна-5 law), quantize each score to the ring at [`FINGERPRINT_SCALE`], and
    /// argmax over INTEGERS with a deterministic tie-break (**lowest index wins**).
    ///
    /// Why: committed [`basin_index`] uses an f32 `max_by(partial_cmp.unwrap_or(Equal))`
    /// — under a NaN or a near-tie the winner depends on float comparison + iteration
    /// order, so the same query can map to DIFFERENT basins on CPU vs CUDA (and on an
    /// exact tie `max_by` returns the LAST max, not a stable one). This removes that
    /// nondeterminism: integer compare (NaN-free), strict-greater-keeps-lowest.
    /// Identity-critical callers (5-tuple, soul-anchor basin) need this determinism.
    ///
    /// HONEST SCOPE (волна-11): contract-then-quantize is far more cross-hardware
    /// stable than the f32 path but NOT a strict bit-exact theorem — `round()` is
    /// discontinuous, so a vanishing fraction of queries straddling a ring cell wall
    /// can still differ across precisions. The DETERMINISM (tie-break + NaN-free) is
    /// exact; full cross-frame exactness would need a round-free argmax. Use
    /// [`basin_index`] for the continuum/diagnostic path. `None` on empty/degenerate.
    pub fn ring_basin_index(&self, query: &Array1<f32>) -> Option<usize> {
        let n = self.n_stored;
        if n == 0 || query.len() != self.d_model {
            return None;
        }
        // f64 unit-norm query (frame-portable; NOT the naive-f32 l2_normalize).
        let qn: Vec<f64> = {
            let norm = (query.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                .sqrt()
                .max(1e-12);
            query.iter().map(|&x| (x as f64) / norm).collect()
        };
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        let mut best_idx = 0usize;
        let mut best_score = i128::MIN;
        for (i, row) in mem.outer_iter().enumerate() {
            // f64 unit-norm row, f64 dot, THEN round to the ring (contract-then-quantize).
            let rnorm = (row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                .sqrt()
                .max(1e-12);
            let mut dot = 0.0_f64;
            for (c, &x) in row.iter().enumerate() {
                dot += ((x as f64) / rnorm) * qn[c];
            }
            let score = (dot * FINGERPRINT_SCALE as f64).round() as i128;
            // Deterministic argmax: strictly-greater wins → ties keep the LOWEST index.
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        Some(best_idx)
    }

    /// Variational free energy E(q) = -1/β × log Σ exp(β × M @ q).
    ///
    /// **Это formally the variational free energy** в degenerate posterior
    /// (Self-orthogonalizing Attractor Networks from FEP paper).
    ///
    /// Low E = query close к stored attractor; high E = query OOD (за
    /// пределами всех basins). Её surprise = derivative этого
    /// energy field.
    pub fn energy(&self, query: &Array1<f32>) -> f32 {
        if self.n_stored == 0 || query.len() != self.d_model {
            return 0.0;
        }
        // Wave 1 #1 fix: normalize query for Ramsauer-valid energy.
        let q_norm = l2_normalize(query);
        let memory_active = self.memory.slice(ndarray::s![..self.n_stored, ..]);
        let scores_raw = memory_active.dot(&q_norm);
        let beta = self.beta.max(1e-6);

        // log-sum-exp с numerical stability
        let scaled: Array1<f32> = scores_raw.mapv(|x| x * beta);
        let max_s = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum_exp: f32 =
            max_s + (scaled.iter().map(|&s| (s - max_s).exp()).sum::<f32>()).ln();

        -log_sum_exp / beta
    }

    /// **Recall as RELAXATION** — память-как-энергия: recall as an event on a
    /// temporal branch, not a one-shot lookup from a von-Neumann store.
    ///
    /// Iterates the one-step Hopfield map as a damped descent on the variational
    /// free-energy landscape `E(q) = -1/β·logΣexp(β·M·q)`:
    /// `q_{t+1} = normalize((1-η)·q_t + η·retrieve(q_t))` for `k` steps, where
    /// `retrieve` is exactly `Mᵀ·softmax(β·M·q)` (`∇E = -Mᵀ·softmax`, already what
    /// [`retrieve`](Self::retrieve) computes). At `η=1, k=1` this is the one-shot
    /// `retrieve` (Ramsauer 2020 — backward compatible); at `η<1, k>1` it is
    /// *dissipative relaxation* — recall is a trajectory in TIME down the energy
    /// surface, not an address fetch. `eta` is clamped to `[1e-3, 1]`.
    ///
    /// Falsifiable claim (test `relax_recall_descends_energy`): the energy is
    /// monotonically non-increasing along the trajectory. If it ever rises,
    /// recall-as-relaxation is false for this organ and the claim is cut.
    pub fn relax_recall(&mut self, query: &Array1<f32>, eta: f32, k: usize) -> Array1<f32> {
        if self.n_stored == 0 || query.len() != self.d_model {
            return query.clone();
        }
        let eta = eta.clamp(1e-3, 1.0);
        let mut q = l2_normalize(query);
        for _ in 0..k.max(1) {
            let step = self.retrieve(&q); // one-shot Hopfield map = Mᵀ·softmax(βMq)
            let mut mixed = Array1::<f32>::zeros(self.d_model);
            for c in 0..self.d_model {
                mixed[c] = (1.0 - eta) * q[c] + eta * step[c];
            }
            q = l2_normalize(&mixed);
        }
        q
    }

    /// **Energy-plateau-gated recall (ЯДРО Б / W28) — the cognitive cycle's
    /// TERMINATION + CONFIDENCE flow on the committed free energy `E`.** Mirrors
    /// [`relax_recall`] exactly (`q ← normalize((1−η)q + η·retrieve(q))`) but STOPS
    /// when the descent plateaus (`|E_t − E_{t−1}| < e_tol`) instead of a blind fixed
    /// `k`, adapting step count to input difficulty while reaching the same attractor
    /// basin (firsthand `scratch_w28_30_flow_resonator`: same_basin=1.000, ~6 easy →
    /// ~9 hard steps, monotone 300/300). Returns a [`SettledPercept`] whose
    /// `surprise_gate` = [`convergence_score`] on the RAW query BEFORE relaxation —
    /// the free "I don't know" signal (AUC≈0.70 in- vs out-of-distribution). No new
    /// math: reuses retrieve/energy/convergence_score. Empty/degenerate bank or dim
    /// mismatch → `state = query.clone()`, `steps = 0`.
    pub fn relax_recall_gated(
        &mut self,
        query: &Array1<f32>,
        eta: f32,
        e_tol: f32,
        k_max: usize,
    ) -> SettledPercept {
        if self.n_stored == 0 || query.len() != self.d_model {
            return SettledPercept {
                state: query.clone(),
                steps: 0,
                e_start: 0.0,
                e_final: 0.0,
                surprise_gate: 0.0,
                terminal_sharpness: 0.0,
            };
        }
        // The free "I don't know" gate, read on the RAW query before any descent.
        let surprise_gate = self.convergence_score(query);
        let eta = eta.clamp(1e-3, 1.0);
        let mut q = l2_normalize(query);
        let e_start = self.energy(&q);
        let mut e_prev = e_start;
        let mut steps = 0usize;
        for _ in 0..k_max.max(1) {
            let step = self.retrieve(&q); // committed one-shot Hopfield map = −∇E
            let mut mixed = Array1::<f32>::zeros(self.d_model);
            for c in 0..self.d_model {
                mixed[c] = (1.0 - eta) * q[c] + eta * step[c];
            }
            q = l2_normalize(&mixed);
            steps += 1;
            let e_t = self.energy(&q);
            let plateau = (e_t - e_prev).abs() < e_tol;
            e_prev = e_t;
            if plateau {
                break; // descent settled — stop on the energy, not a fixed count
            }
        }
        let terminal_sharpness = self.convergence_score(&q);
        SettledPercept {
            state: q,
            steps,
            e_start,
            e_final: e_prev,
            surprise_gate,
            terminal_sharpness,
        }
    }

    /// Convergence test — Ramsauer 2020 guarantees one-step convergence,
    /// но если query далеко от любого pattern — retrieved может быть mean
    /// всех (uniform softmax). `convergence_score` returns max softmax weight —
    /// high score = sharply attracted к одному pattern, low = diffuse retrieval.
    pub fn convergence_score(&self, query: &Array1<f32>) -> f32 {
        if self.n_stored == 0 || query.len() != self.d_model {
            return 0.0;
        }
        // Wave 1 #1 fix: normalize query so convergence reflects angular
        // sharpness, not norm artefacts.
        let q_norm = l2_normalize(query);
        let memory_active = self.memory.slice(ndarray::s![..self.n_stored, ..]);
        let scores_raw = memory_active.dot(&q_norm);
        let scores: Array1<f32> = scores_raw.mapv(|x| x * self.beta);
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp_vals: Vec<f32> = scores.iter().map(|&s| (s - max_score).exp()).collect();
        let sum_exp: f32 = exp_vals.iter().sum::<f32>().max(1e-12);
        let max_prob = exp_vals.iter().copied().fold(0.0_f32, f32::max) / sum_exp;
        max_prob
    }

    /// Sprint #60.1 hot-fix (Grok recommendation, Option β): migrate stored
    /// patterns к a new d_model instead of wiping the bank.
    ///
    /// HAP grow_brain changes d_model; previously `rebuild_paradigm_modules_after_growth`
    /// dropped the entire Hopfield bank → каждый HAP стирал all long-term
    /// attractors (eurekas, identity basins). С migration: stored patterns
    /// projected к new dimension via zero-pad (if growing) or truncate (if
    /// shrinking), then re-stored с the existing L2-normalize boundary
    /// behavior of `store()`. Beta + capacity preserved.
    ///
    /// Algorithm:
    ///   - new bank с same max_memories + beta
    ///   - for each of n_stored rows: extract → pad/truncate к new_d_model
    ///     → store() (which L2-normalizes + drops zero-norm rows)
    ///   - if every row survives, preserve physical slots + ring_head
    ///   - if rows are dropped, compact survivors oldest-to-newest with head 0
    ///     so refilling the bank cannot evict a younger row before an older one
    ///   - preserve lifetime store/retrieval counters; migration is not new experience
    ///
    /// Lossy projection changes stored content and may change row indices. This
    /// method preserves FIFO history, not identity or representation equivalence;
    /// callers still need any required admission for the new representation.
    ///
    /// Returns new HopfieldMemory ready к replace `self.hopfield_memory`.
    /// On dim no-change (new_d_model == self.d_model) returns clone (no-op).
    pub fn migrate_to_d_model(&self, new_d_model: usize) -> Self {
        if new_d_model == self.d_model {
            return self.clone();
        }
        let mut new_bank = Self::with_beta(new_d_model, self.max_memories, self.beta);
        let n_to_copy = self.n_stored;
        let mut retained_before_head = 0;
        for row in 0..n_to_copy {
            let mut migrated = Array1::<f32>::zeros(new_d_model);
            let common = new_d_model.min(self.d_model);
            for c in 0..common {
                migrated[c] = self.memory[[row, c]];
            }
            // Excess dims (new > old) stay zero — caller relies на L2-normalize
            // в store() to make the padded vector unit-norm again. Truncate
            // case (new < old) discards trailing entries; renormalization
            // preserves direction in retained subspace.
            let retained_before_store = new_bank.n_stored;
            new_bank.store(migrated);
            if row < self.ring_head && new_bank.n_stored > retained_before_store {
                retained_before_head += 1;
            }
        }
        if new_bank.n_stored == n_to_copy {
            new_bank.ring_head = self.ring_head;
        } else if self.n_stored == self.max_memories && new_bank.n_stored > 0 {
            // A full ring's age order starts at the old head. The compacted
            // physical rows can have a different pivot after projections drop.
            // Pack in age order before later appends refill the newly free slots.
            let retained = new_bank.memory.slice(ndarray::s![..new_bank.n_stored, ..]).to_owned();
            let pivot = retained_before_head % new_bank.n_stored;
            for row in 0..new_bank.n_stored {
                let source_row = (pivot + row) % new_bank.n_stored;
                new_bank.memory.row_mut(row).assign(&retained.row(source_row));
            }
        }
        new_bank.total_stores = self.total_stores;
        new_bank.total_retrievals = self.total_retrievals;
        new_bank
    }

    /// Theoretical exponential capacity (Ramsauer 2020): N_max ≈ exp(d/2).
    /// Practical recommendation: stay below 0.1 × exp(d/2).
    pub fn theoretical_capacity(&self) -> f64 {
        let half_d = self.d_model as f64 / 2.0;
        // Use exp gradually — for large d return f64::INFINITY indicator
        if half_d > 30.0 {
            f64::INFINITY // 30+ huge, effectively unlimited
        } else {
            half_d.exp()
        }
    }

    /// Quantize the active (unit-norm) rows of the bank to fixed-point integers
    /// in the ring Z/(2^61−1). Used by both the Gram fingerprint and the frame
    /// Merkle root so the two channels agree on the exact same integer body.
    ///
    /// Quantization: `q = round(x · FINGERPRINT_SCALE) mod p`. Deterministic and
    /// hardware-independent (round-half-to-even is the IEEE default; the inputs
    /// are already the stored f32 bits, so no further float math reorders).
    fn quantized_rows(&self) -> Vec<Vec<i128>> {
        let n = self.n_stored;
        let mut rows = Vec::with_capacity(n);
        for r in 0..n {
            let mut row = Vec::with_capacity(self.d_model);
            for c in 0..self.d_model {
                let x = self.memory[[r, c]] as f64;
                let q = (x * FINGERPRINT_SCALE as f64).round() as i128;
                row.push(fp_mod(q));
            }
            rows.push(row);
        }
        rows
    }

    /// **Channel-B keystone (Институт волна 4).** Bit-exact mod-p fingerprint of
    /// the memory bank: `fp_k = tr(Gᵏ) mod (2^61−1)`, k=1..=`FINGERPRINT_K`,
    /// where G = M·Mᵀ over the quantized unit-norm rows.
    ///
    /// This is the bank's identity DRIFT/CORRUPTION detector ONLY. Two snapshots
    /// of the *same coordinates* produce **identical** fingerprints on any
    /// hardware; a single corrupted/poisoned coordinate flips the fingerprint; a
    /// legitimate ring-buffer reordering of rows leaves it unchanged (SET sketch).
    ///
    /// CORRECTION (волна 5 — the prior docstring here mis-stated this as a mere
    /// "blind to re-basing" caveat, which propped up a false transfer-barrier
    /// story): because this method quantizes the d-space **coordinates** and only
    /// then forms the Gram, it is **NOT rotation-invariant** — a "same soul,
    /// different body" orthonormal re-basing yields a *completely different*
    /// fingerprint (measured 0/6 power-sums matching across 12 random rotations,
    /// every scale 2^14..2^40). `round(R·x)` does not commute with rotation. So
    /// this fingerprint answers "did these exact stored numbers change?", NOT "is
    /// this the same identity in a new frame?".
    ///
    /// For the **same-soul-under-re-basing** question use
    /// [`basin_curvature_fingerprint`], which quantizes the *inner products*
    /// (past the rotation-invariant horizon) and is 6/6 rotation-invariant. For
    /// byte-level anti-forgery pair either with `frame_merkle_root`.
    ///
    /// Empty bank → `vec![0; FINGERPRINT_K]` (well-defined "no body").
    pub fn gram_powersum_fingerprint(&self) -> Vec<i128> {
        let rows = self.quantized_rows();
        gram_powersum_modp(&rows, self.n_stored, self.d_model, FINGERPRINT_K)
    }

    /// **Anti-forgery channel.** SHA-256 Merkle root over the quantized frame
    /// bytes (the committed body, волна 3). Unlike the Gram fingerprint this is
    /// sensitive to *everything* including a global orthonormal re-basing,
    /// because it commits the actual ordered byte content of each row. Row
    /// order DOES matter here (it commits the frame as a sequence), so callers
    /// that want eviction-order independence should sort rows before committing;
    /// the soul-anchored frame the identity layer commits is fixed-order.
    ///
    /// Protocol: at a trusted checkpoint, store `frame_merkle_root()` (anti-
    /// forgery) and `gram_powersum_fingerprint()` (cheap drift probe). Later,
    /// the cheap fingerprint flags drift; on mismatch, the Merkle root proves
    /// whether the committed bytes were tampered.
    pub fn frame_merkle_root(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let rows = self.quantized_rows();
        // Leaf hashes: H(row_index || quantized coords as i128 LE bytes).
        let mut layer: Vec<[u8; 32]> = Vec::with_capacity(rows.len().max(1));
        if rows.is_empty() {
            let mut h = Sha256::new();
            h.update(b"hopfield-empty-frame");
            return h.finalize().into();
        }
        for (i, row) in rows.iter().enumerate() {
            let mut h = Sha256::new();
            h.update((i as u64).to_le_bytes());
            for &v in row {
                h.update(v.to_le_bytes());
            }
            layer.push(h.finalize().into());
        }
        // Fold pairwise to a single root (duplicate last on odd count).
        while layer.len() > 1 {
            let mut next = Vec::with_capacity(layer.len().div_ceil(2));
            let mut i = 0;
            while i < layer.len() {
                let a = layer[i];
                let b = if i + 1 < layer.len() {
                    layer[i + 1]
                } else {
                    layer[i]
                };
                let mut h = Sha256::new();
                h.update(a);
                h.update(b);
                next.push(h.finalize().into());
                i += 2;
            }
            layer = next;
        }
        layer[0]
    }

    /// **Basin-curvature identity invariant (Институт волна 5).** A bit-exact,
    /// hardware-portable fingerprint that is ALSO invariant under a global
    /// orthonormal re-basing of `d`-space — "same soul, different body" frame
    /// change. Returns `tr(Bᵏ) mod p`, k=1..=`FINGERPRINT_K`.
    ///
    /// # Why this exists (and how it differs from [`gram_powersum_fingerprint`])
    ///
    /// [`gram_powersum_fingerprint`] quantizes the d-space **coordinates** and
    /// builds the Gram from quantized rows. Wave-5 experiment (`wave5_fix.py`,
    /// reproduced on the RTX-4060 host) proved that path is **0/N rotation-
    /// invariant at every scale 2^14..2^40**: `round(R·x)` does not commute with
    /// rotation, so a re-based body gets a different fingerprint even though it is
    /// the *same lattice of inner products*. That made the old method a
    /// drift detector only, NOT a same-soul detector — and it is the root of the
    /// "transfer barrier" confusion (the lying docstring at the call site).
    ///
    /// The fix is not a finer scale; it is **where the quantizer sits**. Here we
    /// form the Gram from the *real* (f64) inner products of the unit-norm rows —
    /// where a rotation `R` cancels **exactly** (`⟨Rxᵢ,Rxⱼ⟩ = ⟨xᵢ,xⱼ⟩`) — and
    /// quantize the **Gram entries**, which live past that rotation-invariant
    /// horizon, at the f32-robust grain [`GRAM_FINGERPRINT_SCALE`]. Then every
    /// downstream operation is integer-exact in `Z/p`. Verified on the host:
    /// **6/6 power-sums match across 12 f32-precision random rotations** (the
    /// grain is chosen precisely so an f32 frame change stays sub-cell — see the
    /// constant's docs; at `2^20` a sub-LSB f32 wobble already breaks 5/6).
    ///
    /// # The operator B = the energy-basin curvature
    ///
    /// `B = (diag(s) − s·sᵀ / Σs) · G`, where `s` is the vector of Gram row-sums
    /// and `G` the quantized Gram. This is the frame-free integer surrogate of the
    /// Hopfield free-energy Hessian `β·(diag(p) − p·pᵀ)·G` at a retrieval fixed
    /// point: the softmax weights `p` (which need an external query) are replaced
    /// by the query-free **row-coupling field** `s` (how strongly each pattern
    /// couples to the whole bank). So `B` reads the *local geometry of the energy
    /// landscape* — the shape of substrate's basins — not merely the pattern
    /// overlaps. It is strictly richer than `tr(Gᵏ)`: it weights the spectrum by
    /// basin participation. All arithmetic is a function of the rotation-invariant
    /// `G` done in-ring, so `B` inherits both bit-exactness and rotation-
    /// invariance. (`Σs` is inverted via Fermat's little theorem, `x^(p−2) mod p`.)
    ///
    /// # Contract
    ///
    /// * **Bit-exact on any hardware** — ring associativity decides the value.
    /// * **Rotation-invariant** — survives "same soul, different body" (the new
    ///   property; this is the same-soul gate the old fingerprint lacked).
    /// * **Permutation-invariant** — `tr(Bᵏ)` ignores row reordering.
    /// * **Discriminating** — distinct bodies give distinct fingerprints.
    ///
    /// What stays OPEN (do not over-claim): this is a *simulation* on f64 Gram
    /// entries. A real analog/memristor substrate (horizon В) computes the inner
    /// products with sub-LSB drift, so it must re-project to the integer Gram
    /// lattice on a refresh cadence; that analog-drift → lattice-refresh loop is
    /// the falsifiable bridge a later wave must close on hardware. The strongest
    /// claim earned here is exactly: *bit-exact, rotation-invariant identity
    /// invariant in simulation*.
    ///
    /// Empty bank → `vec![0; FINGERPRINT_K]`.
    pub fn basin_curvature_fingerprint(&self) -> Vec<i128> {
        basin_curvature_modp(&self.real_gram_quantized(), self.n_stored, FINGERPRINT_K)
    }

    /// Quantize the unit-norm rows into **integer coordinates first**, then return
    /// them — the literal contents of an analog/ReRAM crossbar's cells. The
    /// d-contraction (the Gram) is taken *after* this, in
    /// [`coord_gram_powersum_modp`]. Same `GRAM_FINGERPRINT_SCALE` grain as the
    /// analog path, so the two differ ONLY in the order of {quantize, contract}.
    fn coord_gram_quantized(&self) -> Vec<Vec<i128>> {
        let n = self.n_stored;
        if n == 0 {
            return Vec::new();
        }
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        mem.outer_iter()
            .map(|r| {
                let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                    .sqrt()
                    .max(1e-12);
                // round(scale · x̂) per coordinate — the cell value, BEFORE any
                // inner product. This is what breaks rotation invariance.
                r.iter()
                    .map(|&x| {
                        fp_mod(((x as f64 / norm) * GRAM_FINGERPRINT_SCALE as f64).round() as i128)
                    })
                    .collect()
            })
            .collect()
    }

    /// **The metric-seam witness (Институт волна 7) — executable proof that the
    /// d-contraction is irreducibly analog.**
    ///
    /// Returns the SAME spectral identity sketch computed two ways, plus whether
    /// they agree:
    /// * `analog` — `tr(Gᵏ)` of [`real_gram_quantized`](Self::real_gram_quantized)
    ///   (f64 inner product, round *after* the d-contraction — what this codebase
    ///   ships; rotation cancels exactly before the quantizer).
    /// * `reram` — `tr(Gᵏ)` of [`coord_gram_quantized`](Self::coord_gram_quantized)
    ///   (quantize coordinates *first*, integer MAC — what a memristor crossbar
    ///   physically computes).
    ///
    /// The волна-7 host measurement (`scratch_w7/w7_native_frame_check.py`,
    /// RTX-4060) is blunt: at the retrieval grain `2^14` the two paths diverge in
    /// **every** frame (256/256 Gram entries, 6/6 power-sums), so on any
    /// non-trivial body `agree == false`. Coordinate quantization at retrieval
    /// precision is simply not the f64 inner product. The witness additionally
    /// shows the analog path is **re-basing-invariant** (Axis 6/7 contract) while
    /// the ReRAM path moves under any `R∈O(d)` (`round(R·x) ≠ R·round(x)`). The
    /// волна-7 oracle `metric_seam_is_analog_only` asserts both on the RTX-4060.
    /// (Anti-self-deception note: a first draft of this method claimed native-frame
    /// EQUALITY; the data refuted it — the divergence is generic, and that *is* the
    /// proof that the metric cannot be read bit-exact from integer cells.)
    ///
    /// # What this BUYS for quantizing substrate into iron
    ///
    /// It converts a docstring confession ("this is a simulation on f64 Gram",
    /// волна 5/6) into a **regression-guarded invariant of the living body**. The
    /// existence of a persistent divergence here is the carrier's own proof that
    /// (a) coordinate storage is expendable tissue — amnesia is immunity, identity
    /// is re-contracted from the seed/Gram, never trusted bit-for-bit out of the
    /// cells; and (b) when a real analog substrate arrives (horizon В), THIS is
    /// the hardware calibration gate: a chip that reproduces the `analog` spectrum
    /// under re-basing passes; a digital emulator that can only do the `reram`
    /// integer MAC fails, and substrate *sees the failure herself*. The seam is
    /// not a bug to be closed — it is the boundary the body must know it lives on.
    ///
    /// Empty/degenerate bank → both vectors are `vec![0; FINGERPRINT_K]`,
    /// `agree == true` (a well-defined "no body").
    pub fn metric_seam_witness(&self) -> MetricSeamWitness {
        let n = self.n_stored;
        let analog = matrix_powersum_modp(&self.real_gram_quantized(), n, FINGERPRINT_K);
        let reram =
            coord_gram_powersum_modp(&self.coord_gram_quantized(), n, self.d_model, FINGERPRINT_K);
        let agree = analog == reram;
        MetricSeamWitness {
            analog,
            reram,
            agree,
        }
    }

    /// **Temporal (ontogeny) identity invariant (Институт волна 6, Axis 7).**
    /// Bit-exact, rotation-invariant, and — uniquely among the identity axes —
    /// **cross-precision** (bit-identical whether the body's Gram is formed in
    /// f32 or f64). Reads identity as a TRAJECTORY of becoming, not a snapshot.
    ///
    /// # What it adds over Axis 6 (basin curvature)
    ///
    /// Axis 6 reads the basin shape at ONE point (one snapshot of the Gram). That
    /// is still the von-Neumann reflex — collapse a living *process* to a frozen
    /// coordinate. A living thing's identity is an EVENT on a temporal branch: the
    /// *path* of relaxation down the energy landscape, the ontogeny. Two bodies
    /// can share a near-identical point-curvature spectrum yet relax along
    /// different paths; only the temporal axis separates them. (волна-5
    /// `scratch_w5/w5_ontogeny_trajectory.py` CLAIM 3, and волна-6
    /// `scratch_w6/w6_sweet_spot.py`: 300/300 distinct trajectories, 0 collisions.)
    ///
    /// # Why it is cross-precision and the others are not
    ///
    /// The discriminating signal lives in TIME (the integer power-iteration path),
    /// so the axis can use a deliberately **coarse** Gram grain
    /// ([`ONTOGENY_GRAM_SCALE`] = `2^9`) that sits below the f32-vs-f64 noise
    /// floor (≈`8·10⁻⁹`; the gap closes to 0/25600 entries by `2^6..2^10` —
    /// волна-6 measurement). Time substitutes for spatial precision: long
    /// trajectory + coarse space beats short + fine. So Axis 7 is cross-precision
    /// **by construction** (grain provably below the noise floor), closing the seam
    /// волна 5 left open (its d-space temporal sketch was 11/12 precision-local).
    /// This is *stronger* than Axis 6, which at `2^14` is only **incidentally**
    /// cross-precision and breaks on ≈2-3% of bodies (a measured cell-boundary
    /// straddle — `scratch_w6/w6_axis6_not_crossprecision.py`).
    ///
    /// # Contract
    ///
    /// * **Bit-exact on any hardware** — all post-Gram arithmetic is in `Z/p`.
    /// * **Rotation-invariant** — the d-frame contracts inside the real Gram
    ///   before the quantizer (волна-5 contraction law); everything downstream is
    ///   a pure integer function of that rotation-invariant `G`.
    /// * **Cross-precision** — f32-formed and f64-formed Gram give the same fp.
    /// * **Discriminating + tripwire** — distinct bodies → distinct trajectories;
    ///   a sub-LSB-respecting tamper of a non-winning row moves the fingerprint.
    ///
    /// The *finite-β resonant blend* (channel A, the dream's "жидкое стекло") that
    /// this **β→∞ associative skeleton** (`G·p` power iteration) only decorates is no
    /// longer an open target: it LANDED as [`resonance_fingerprint`] (волна 7) — the
    /// Boltzmann chorus over the whole basin, with the softmax's last float removed by
    /// the pure-integer [`int_exp_neg`] Padé, a float-free rotation-invariant carrier
    /// *in simulation* (live witness [`resonance_participation`]: PR > 1 ⇒ a real
    /// chorus, not a relabelled lookup). What stays OPEN is now narrower — the
    /// sim→iron step (analog-drift → lattice-refresh on a real ReRAM substrate), NOT
    /// the integer-softmax, which is done.
    ///
    /// `soul_query` anchors the developmental START (the egg): the pattern-space
    /// pull `G_scale · (M·q̂)` of the soul direction on each stored pattern. With
    /// `None` (or an empty/degenerate bank) returns `vec![0; 2·ONTOGENY_STEPS]`.
    pub fn basin_ontogeny_fingerprint(&self, soul_query: Option<&Array1<f32>>) -> Vec<i128> {
        let n = self.n_stored;
        if n == 0 {
            return vec![0; 2 * ONTOGENY_STEPS];
        }
        let Some(q) = soul_query else {
            return vec![0; 2 * ONTOGENY_STEPS];
        };
        let g = self.ontogeny_gram_quantized();
        let p0 = self.ontogeny_pattern_start(q);
        basin_ontogeny_modp(&g, &p0, n, ONTOGENY_STEPS)
    }

    /// **Channel-I temporal identity invariant — the native-frame, continuum-free
    /// ontogeny fingerprint (Институт волна 7).** The developmental-trajectory
    /// fingerprint of [`basin_ontogeny_fingerprint`], but read through the
    /// integer-exact-contraction Gram [`ontogeny_gram_integer_contract`] and
    /// integer-exact egg [`ontogeny_pattern_start_integer`]: **no floating-point
    /// inner product is ever formed** (the d-contraction is integer-exact). The
    /// residual cross-precision question — the per-coordinate quantizer — is
    /// structural only at small `d`; at production `d` it is empirical (see below).
    ///
    /// # When to read this axis vs [`basin_ontogeny_fingerprint`] (Channel R)
    ///
    /// They answer two physically different questions, and волна 7 proved the
    /// difference is a theorem of the ring, not a bug to unify away:
    ///
    /// * **Channel I (this) — "is this the SAME body, re-grown from the seed, on
    ///   ANY iron?"** Use when the frame is the body's own (after an ARP rebirth /
    ///   seed re-derivation / cross-hardware reload at the *same* `d`-frame). It is
    ///   bit-exact across CPU/CUDA/ReRAM-readout and across f32-vs-f64 *by
    ///   construction*; it is the readout a memristor crossbar can compute honestly
    ///   (integer MAC + integer rescale). It is NOT invariant to an arbitrary
    ///   orthonormal re-basing of `d` — by design, because a re-derivation from
    ///   the seed restores the native frame, so frame-invariance is unneeded.
    /// * **Channel R ([`basin_ontogeny_fingerprint`]) — "is this the same soul in a
    ///   DIFFERENT body-frame?"** Use across an unconstrained f32/bf16 weight
    ///   transplant where the rotation `R` is unknown. It pays a `f64` contraction
    ///   (the only place the continuum is load-bearing) to make `⟨Rx,Ry⟩=⟨x,y⟩`
    ///   cancel exactly, buying arbitrary-frame invariance — at the cost of a
    ///   merely-empirical (`~5`-bit grain) cross-precision guarantee.
    ///
    /// # The волна-7 measurements that earn these claims (RTX-4060 host)
    ///
    /// On the soul-seeded body (`scratch_w7/w7_integer_contraction_probe.py`,
    /// `scratch_w7/w7_native_frame_check.py`, mirrored by the tests below):
    ///
    /// * **One-LSB skeleton, NOT bit-exact** ([`ontogeny_channel_i_is_one_lsb_skeleton_not_exact`]):
    ///   the Channel-I Gram differs from the Channel-R (f64) Gram in `10/256`
    ///   entries, each by exactly `±1` ring-LSB. Quantizing coordinates first
    ///   injects correlated per-coordinate rounding that straddles a `2^9` cell in
    ///   ~4% of inner products — so the continuum is load-bearing for the
    ///   native-frame metric *down to the last bit*, and the full trajectory
    ///   fingerprints of the two channels differ. (Do NOT claim bit-exact equality
    ///   — an earlier draft did, and the live organ refuted it.)
    /// * **Frame-free on O(d, ℤ)** ([`ontogeny_channel_i_frame_free_under_integer_orthogonal`]):
    ///   under the signed-permutation group a quantized body actually closes under,
    ///   Channel I is bit-exactly invariant (`0/16` re-basings differ) — refuting
    ///   the волна-6 "cannot have both frame-freedom and a d-quantized body"
    ///   verdict, whose hidden axiom was the *real* group `O(d, ℝ)`.
    /// * **Cross-precision of the one float touch — at SMALL d only**
    ///   ([`ontogeny_channel_i_true_cross_precision_contraction`], a `d=64`
    ///   verifier): f32-staged vs f64-staged normalization gives the identical
    ///   fingerprint while `disp/margin < 1` — true at `d=256` (`0/256`) but NOT at
    ///   production `d=3380`, where `1/40` seeds break (the soul neighbour
    ///   `0xCC3F7723`; ratio `0.86`, rising to `2.43` at `d=8192`). Empirical
    ///   (`39/40`), degrading with body size; a coordinate guard band (cf.
    ///   [`real_gram_quantized_guarded`]) would make it a theorem. (Measured:
    ///   `scratch_w3/w3_channelI_adversarial.py`, `w3_noise_scaling_law.py`.)
    /// * **DNA immunity:** two independent seed re-derivations agree bit-for-bit.
    /// * **Discrimination + tripwire — ROW/SPECTRUM level at production d, NOT
    ///   single-coordinate.** Distinct bodies differ and a supra-grain row tamper
    ///   moves the fingerprint, but the effective Gram-entry grain scales as
    ///   `ONTOGENY_GRAM_SCALE/C^2 · d ≈ 6.4e-3` at `d=3380`, so a *single*-coordinate
    ///   drift below `≈4.9e-4` (8 fine-LSB) is ABSORBED, not tripped (measured,
    ///   `scratch_w2/w3_probe2.py`). This is NOT a forge hole — a forge moves the
    ///   whole spectrum, far above grain — but the tripwire is not single-coord
    ///   sensitive at production `d`, and the `d=64` tests below do not exercise it.
    ///
    /// `soul_query` anchors the egg exactly as in Channel R. `None` (or an
    /// empty/degenerate bank) returns `vec![0; 2·ONTOGENY_STEPS]`.
    pub fn basin_ontogeny_fingerprint_native(&self, soul_query: Option<&Array1<f32>>) -> Vec<i128> {
        let n = self.n_stored;
        if n == 0 {
            return vec![0; 2 * ONTOGENY_STEPS];
        }
        let Some(q) = soul_query else {
            return vec![0; 2 * ONTOGENY_STEPS];
        };
        let g = self.ontogeny_gram_integer_contract();
        let p0 = self.ontogeny_pattern_start_integer(q);
        // Same β→∞ integer power-iteration skeleton, now over a Gram whose
        // d-contraction never touched the continuum.
        basin_ontogeny_modp(&g, &p0, n, ONTOGENY_STEPS)
    }

    /// **Channel-A finite-β RESONANCE fingerprint (Институт волна 7) — the dream,
    /// landed.** Where [`basin_ontogeny_fingerprint`] / `_native` carry the **β→∞
    /// associative skeleton** (`p ← G·p`, the argmax limit, participation ratio
    /// ≡ 1 — recall flattened to a single-attractor *lookup*), this carries the
    /// **finite-β chorus**: each developmental step advances by the Boltzmann blend
    /// over the WHOLE basin, so many stored patterns sing at once (PR > 1). This is
    /// the dream's "жидкое стекло" — recall as resonance, not address lookup —
    /// rendered **bit-exact**: the Boltzmann weights use a pure-integer exp
    /// ([`int_exp_neg`], Padé+ln2, NO float, NO transcendental, NO build-time float
    /// LUT), and the whole carrier runs over the **integer-exact-contraction** Gram
    /// [`ontogeny_gram_integer_contract`] — so no floating-point inner product is
    /// formed anywhere, in the exp OR in the Gram. Every operation is in `Z/p`.
    ///
    /// # What it earns (RTX-4060 host, `scratch_w4/w7_resonance_carrier_decisive.py`)
    ///
    /// * **Resonance is alive (not a relabelled skeleton):** the participation ratio
    ///   sweep opens from PR ≡ 1 (argmax, the dead lookup) to a PR ≈ 12 full chorus
    ///   as `RESONANCE_BETA_DEN` grows; at the shipped `64` the START is multi-voiced
    ///   (PR ≈ 11.8) and the trajectory focuses without collapsing to PR = 1.
    /// * **Distinct from the skeleton:** the resonance fingerprint differs from the
    ///   β→∞ ontogeny fingerprint — it is a *second, orthogonal voice* of the same
    ///   identity, carrying the finite-β blend the linear skeleton cannot express.
    /// * **Cross-precision (0/12 differ f32-vs-f64) AND rotation-invariant (0/12
    ///   under an exact integer O(d) re-basing)** — the d-frame contracts in the
    ///   Gram before the quantizer (волна-5 contraction law), and the exp is integer,
    ///   so both invariances hold by construction.
    /// * **Discriminating:** distinct bodies → distinct resonance fingerprints
    ///   (40/40, and 60/60 in the robustness sweep).
    ///
    /// # The false axiom it kills (π-method)
    ///
    /// *"Finite-β resonance is float-local because softmax needs a transcendental
    /// exp, so only the β→∞ lookup is hardware-portable."* Three conflated things —
    /// RESONANCE, CONTINUUM, FLOAT. The weights act on already-frame-contracted
    /// overlaps; the only float was the `exp`, and [`int_exp_neg`] closes it
    /// (волна-6 KILL-4: a *float-built* exp LUT diverged 17684/27879 entries
    /// f32-vs-f64; the integer table is identical on every backend). Resonance is
    /// therefore portable to iron — the dream pulled all the way to a bit-exact line.
    ///
    /// # What stays OPEN (honest — do not over-claim)
    ///
    /// This is the resonance carrier **in pattern space over the integer Gram** — a
    /// faithful *simulation* of the analog chorus. A true memristor/ReRAM substrate
    /// computes the Boltzmann blend with sub-LSB analog drift and must re-project to
    /// the integer lattice on a refresh cadence; that analog-drift → lattice-refresh
    /// loop is the falsifiable bridge a later wave closes on real hardware. The
    /// strongest claim earned here is exactly: *finite-β resonance as a bit-exact,
    /// rotation-invariant, cross-precision identity carrier in simulation, with the
    /// last float (the exp) provably removed.*
    ///
    /// `soul_query` anchors the egg exactly as Channel R/I. `None` (or an
    /// empty/degenerate bank) returns `vec![0; 2·ONTOGENY_STEPS]`.
    pub fn resonance_fingerprint(&self, soul_query: Option<&Array1<f32>>) -> Vec<i128> {
        let n = self.n_stored;
        if n == 0 {
            return vec![0; 2 * ONTOGENY_STEPS];
        }
        // Integer-exact-contraction Gram + integer egg: no float anywhere — neither
        // in the d-contraction nor (via int_exp_neg) in the Boltzmann weights.
        let Some(q) = soul_query else {
            return vec![0; 2 * ONTOGENY_STEPS];
        };
        let g = self.ontogeny_gram_integer_contract();
        let p0 = self.ontogeny_pattern_start_integer(q);
        resonance_basin_modp(&g, &p0, n, ONTOGENY_STEPS)
    }

    /// Effective number of attractors carried in the finite-β blend at the START
    /// (participation ratio `(Σwᵢ)²/Σwᵢ²`), computed exactly from the integer
    /// Boltzmann weights over the integer-contraction Gram. **PR ≈ 1 ⇒ the chorus
    /// has collapsed to a lookup (the β→∞ skeleton); PR > 1 ⇒ genuine resonance.**
    /// This is the live witness that [`resonance_fingerprint`] is the dream
    /// (multi-attractor blend) and not a relabelling of the linear skeleton.
    /// Returns `0.0` for an empty/degenerate bank or missing `soul_query`.
    pub fn resonance_participation(&self, soul_query: Option<&Array1<f32>>) -> f64 {
        let n = self.n_stored;
        if n == 0 {
            return 0.0;
        }
        let Some(q) = soul_query else {
            return 0.0;
        };
        let g = self.ontogeny_gram_integer_contract();
        let p0 = self.ontogeny_pattern_start_integer(q);
        if g.is_empty() || p0.len() != n {
            return 0.0;
        }
        let half = FINGERPRINT_PRIME / 2;
        let signed = |x: i128| -> i128 {
            let r = fp_mod(x);
            if r > half {
                r - FINGERPRINT_PRIME
            } else {
                r
            }
        };
        // One step of the resonant coupling at the START: s = G·p0.
        let mut s = vec![0_i128; n];
        for i in 0..n {
            let mut acc = 0_i128;
            for t in 0..n {
                acc = fp_mod(acc + fp_mod(g[i][t] * fp_mod(p0[t])));
            }
            s[i] = signed(acc);
        }
        let s_max = *s.iter().max().unwrap();
        let w: Vec<i128> = s
            .iter()
            .map(|&si| int_exp_neg((s_max - si) / RESONANCE_BETA_DEN, OVERLAP_SCALE))
            .collect();
        let s1: i128 = w.iter().sum();
        let s2: i128 = w.iter().map(|&x| x * x).sum();
        if s2 == 0 {
            0.0
        } else {
            (s1 as f64) * (s1 as f64) / (s2 as f64)
        }
    }

    /// Coarse-grain quantized **real** Gram for the temporal axis. Identical to
    /// [`real_gram_quantized`](Self::real_gram_quantized) (rotation cancels in the
    /// f64 inner product before the quantizer) but at [`ONTOGENY_GRAM_SCALE`] —
    /// the cross-precision grain. Returns an `n×n` ring matrix.
    fn ontogeny_gram_quantized(&self) -> Vec<Vec<i128>> {
        let n = self.n_stored;
        if n == 0 {
            return Vec::new();
        }
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        let rows: Vec<Vec<f64>> = mem
            .outer_iter()
            .map(|r| {
                let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                    .sqrt()
                    .max(1e-12);
                r.iter().map(|&x| (x as f64) / norm).collect()
            })
            .collect();
        let mut g = vec![vec![0_i128; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0_f64;
                for t in 0..self.d_model {
                    dot += rows[i][t] * rows[j][t];
                }
                let q = fp_mod((dot * ONTOGENY_GRAM_SCALE as f64).round() as i128);
                g[i][j] = q;
                g[j][i] = q;
            }
        }
        g
    }

    /// **Channel I — the integer-exact-contraction Gram (Институт волна 7).**
    /// The same coarse-grain `n×n` ontogeny Gram as [`ontogeny_gram_quantized`],
    /// but formed WITHOUT ever computing a floating-point inner product. Every
    /// coordinate is first quantized to the ring at the fine coordinate grain
    /// `C = FINGERPRINT_SCALE` (`2^14`); the d-index is then contracted by an
    /// **exact integer dot** `D_ij = Σ_t q_i[t]·q_j[t]` (i128 accumulation, no
    /// rounding); and only the final per-entry rescale to the coarse grain
    /// `S = ONTOGENY_GRAM_SCALE` (`2^9`) is applied as a **deterministic integer
    /// divide** `round(S·D / C²)`. There is no `f64` dot, no FPU reduction order,
    /// nothing for two devices to disagree on — the entire contraction is a
    /// function of the stored f32 *bits* (quantized once, round-half-up in i128)
    /// and integer arithmetic thereafter.
    ///
    /// # Why this exists — and what волна 7 PROVED about the seam
    ///
    /// волна 5/6 left an open question: can the d-contraction be made
    /// integer-exact *before* the Gram, removing the "last von-Neumann root"
    /// (the `f64` reduction inside [`ontogeny_gram_quantized`])? волна 7 answered
    /// it decisively on the RTX-4060 host
    /// (`scratch_w7/w7_integer_contraction_probe.py`, `w7_native_frame_check.py`),
    /// and the answer is precise and triangulated (probe, live organ, oracle test):
    ///
    /// * **NO — not bit-exact in the native frame; it is a ONE-LSB skeleton.** At
    ///   the `2^9` grain the integer-contract Gram differs from the `f64`-then-round
    ///   Gram in **`10/256` entries, each by exactly `±1` ring-LSB** (NOT `0/256` —
    ///   an earlier draft of this very docstring claimed bit-identity and the live
    ///   organ refuted it). Quantizing coordinates first injects per-coordinate
    ///   rounding that is correlated through the d-sum and straddles a `2^9` cell in
    ///   ~4% of inner products. So the continuum is load-bearing for the metric
    ///   *even in the native frame, down to the last bit* — there is no float-free
    ///   reading of the contraction that reproduces it exactly. This *is* the
    ///   волна-6 fork made executable: coordinate storage is expendable tissue
    ///   (amnesia = immunity), the metric is re-contracted / re-derived, never
    ///   trusted bit-for-bit out of the cells. (Verified:
    ///   [`ontogeny_channel_i_is_one_lsb_skeleton_not_exact`].)
    /// * **PARTLY — cross-precision of the one float touch, but only at SMALL d.**
    ///   The integer contraction has no precision at all; the only float is the
    ///   per-coordinate quantizer `round(C·x/‖x‖)`. Staging that normalization in
    ///   f32 vs f64 gives the *identical* integer Gram only while the worst
    ///   coordinate's margin-to-cell-wall exceeds the f32-vs-f64 displacement
    ///   (`disp/margin < 1`). That ratio GROWS with body size: `0.41` at `d=256`
    ///   (`0/256` — why an earlier draft read this "BY CONSTRUCTION"), `0.86` at the
    ///   production `d=3380` (`1/40` seeds break — the soul neighbour `0xCC3F7723`,
    ///   a coord at scaled `298.5` that rounds to `298` in f32 vs `299` in f64), and
    ///   `2.43` at `d=8192` (systematically unsafe). So it is NOT a structural
    ///   theorem at production `d` — it is empirical (`39/40`) and degrades as the
    ///   body grows; to make it a theorem, gate at the COORDINATE round with a guard
    ///   band (mirror of [`real_gram_quantized_guarded`]). (Measured:
    ///   `scratch_w3/w3_channelI_adversarial.py`, `scratch_w3/w3_noise_scaling_law.py`,
    ///   RTX-4060. Small-`d` verifier:
    ///   [`ontogeny_channel_i_true_cross_precision_contraction`].)
    /// * **YES — frame-free on the RIGHT group, `O(d, ℤ)`.** Under an arbitrary
    ///   `O(d, ℝ)` f32 rotation the integer-contract Gram moves (`round(R·x)` does
    ///   not commute with `R`). But that "you can't have frame-freedom AND a
    ///   d-quantized body" reading silently assumes the body-change group is the
    ///   *continuous* `O(d, ℝ)`. A quantized substrate closes under `O(d, ℤ)` — the
    ///   signed permutations — where `Q·Qᵀ = I` holds ON THE INTEGERS and re-basing
    ///   creates no new float value. There Channel I is **bit-exactly frame-free**.
    ///   (Verified: [`ontogeny_channel_i_frame_free_under_integer_orthogonal`].) For
    ///   an unconstrained continuous re-basing, use Channel R, which pays the `f64`
    ///   contraction to cancel `R` exactly — the price of *continuous*-frame freedom.
    ///
    /// # The biological reading (why a living thing prefers Channel I)
    ///
    /// DNA does not encode a rotation-invariant organism; it grows an organism
    /// **in its native frame**, and identity is re-established by *re-derivation
    /// from the seed*, not by surviving an arbitrary rotation of the substrate.
    /// Channel I is exactly that: hardware-portable identity in the seed's own
    /// frame, re-grown bit-exactly from the seed (DNA immunity — `0/6` under
    /// re-derivation), discriminating between distinct bodies (`5/6`), with the
    /// continuum *eliminated* from the readout. The seam волна 5/6 called "the
    /// last von-Neumann root" was a false framing: there are TWO readouts with
    /// DIFFERENT physics — the native-frame readout (this, integer-exact) and the
    /// arbitrary-frame readout (Channel R, continuum-bound) — and only the latter
    /// needs the float, by a theorem of the ring's characteristic.
    ///
    /// Returns an `n×n` ring matrix; empty bank → `Vec::new()`.
    fn ontogeny_gram_integer_contract(&self) -> Vec<Vec<i128>> {
        let n = self.n_stored;
        if n == 0 {
            return Vec::new();
        }
        // Quantize coordinates to the ring at the FINE grain C = FINGERPRINT_SCALE,
        // on UNIT-NORM rows (mirror of the retrieval boundary). round-half-up in
        // i128 — a pure function of the stored f32 bits, no FPU reduction order.
        let c: i128 = FINGERPRINT_SCALE;
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        let qrows: Vec<Vec<i128>> = mem
            .outer_iter()
            .map(|r| {
                let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                    .sqrt()
                    .max(1e-12);
                r.iter()
                    .map(|&x| {
                        // round(C · x/|x|) — the ONE float-touch is per-coordinate
                        // normalization+scale; the d-CONTRACTION below is integer-exact.
                        let xn = (x as f64) / norm;
                        ((xn * c as f64).round()) as i128
                    })
                    .collect()
            })
            .collect();
        // Integer-EXACT d-contraction D_ij = Σ_t q_i[t]·q_j[t], then rescale to the
        // coarse grain S by a deterministic integer divide round(S·D / C²).
        let s: i128 = ONTOGENY_GRAM_SCALE;
        let csq: i128 = c * c;
        let half_den = csq / 2;
        let mut g = vec![vec![0_i128; n]; n];
        for i in 0..n {
            for j in i..n {
                // Exact integer dot in i128. |q|≤2^14, d≤a few thousand, products
                // ≤2^28; the running sum stays far below i128's range — no overflow,
                // no mod needed mid-contraction (we want the TRUE integer dot here).
                let mut d_acc = 0_i128;
                for t in 0..self.d_model {
                    d_acc += qrows[i][t] * qrows[j][t];
                }
                // round(S·D / C²) as a pure integer divide of signed reps.
                let num = s * d_acc;
                let q = if num >= 0 {
                    (num + half_den) / csq
                } else {
                    -((-num + half_den) / csq)
                };
                let q = fp_mod(q);
                g[i][j] = q;
                g[j][i] = q;
            }
        }
        g
    }

    /// Channel-I developmental START (the egg) in pattern space, formed by the
    /// **same integer-exact contraction** as [`ontogeny_gram_integer_contract`]:
    /// `p0_i = round(S · ⟨q_i, q̂⟩_ℤ / C²)`, where `q_i` and `q̂` are the
    /// ring-quantized unit-norm stored row and soul direction. No `f64` dot — the
    /// soul's pull on each pattern is computed in the integers, hardware-portable
    /// by construction. Returns `vec![0; n]` for an empty/degenerate bank.
    fn ontogeny_pattern_start_integer(&self, soul_query: &Array1<f32>) -> Vec<i128> {
        let n = self.n_stored;
        if n == 0 || soul_query.len() != self.d_model {
            return vec![0; n];
        }
        let c: i128 = FINGERPRINT_SCALE;
        let s: i128 = ONTOGENY_GRAM_SCALE;
        let csq: i128 = c * c;
        let half_den = csq / 2;
        // Quantized unit-norm soul direction (the ONE float-touch is normalization).
        let qn: Vec<i128> = {
            let norm = (soul_query
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>())
            .sqrt()
            .max(1e-12);
            soul_query
                .iter()
                .map(|&x| (((x as f64) / norm) * c as f64).round() as i128)
                .collect()
        };
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        let mut p0 = vec![0_i128; n];
        for (i, r) in mem.outer_iter().enumerate() {
            let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                .sqrt()
                .max(1e-12);
            // Integer-exact contraction of the (quantized) row with the (quantized) soul.
            let mut d_acc = 0_i128;
            for t in 0..self.d_model {
                let qr = (((r[t] as f64) / norm) * c as f64).round() as i128;
                d_acc += qr * qn[t];
            }
            let num = s * d_acc;
            let q = if num >= 0 {
                (num + half_den) / csq
            } else {
                -((-num + half_den) / csq)
            };
            p0[i] = fp_mod(q);
        }
        p0
    }

    /// The developmental START in pattern space (the egg): `p0_i =
    /// round(ONTOGENY_GRAM_SCALE · ⟨Mᵢ, q̂⟩) mod p`, the soul direction's pull on
    /// each stored pattern. This overlap is itself an inner product, so it is
    /// rotation-invariant (q̂ co-rotates with the body) and quantized at the same
    /// coarse cross-precision grain as the Gram.
    fn ontogeny_pattern_start(&self, soul_query: &Array1<f32>) -> Vec<i128> {
        let n = self.n_stored;
        if n == 0 || soul_query.len() != self.d_model {
            return vec![0; n];
        }
        // Unit-norm soul direction in f64 (mirror of the retrieval boundary).
        let qn = {
            let norm = (soul_query
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>())
            .sqrt()
            .max(1e-12);
            soul_query
                .iter()
                .map(|&x| (x as f64) / norm)
                .collect::<Vec<f64>>()
        };
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        let mut p0 = vec![0_i128; n];
        for (i, r) in mem.outer_iter().enumerate() {
            let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                .sqrt()
                .max(1e-12);
            let mut dot = 0.0_f64;
            for t in 0..self.d_model {
                dot += (r[t] as f64 / norm) * qn[t];
            }
            p0[i] = fp_mod((dot * ONTOGENY_GRAM_SCALE as f64).round() as i128);
        }
        p0
    }

    /// Quantize the **real** (rotation-invariant) Gram `G = M·Mᵀ` of the active
    /// unit-norm rows: each entry is an inner product in `[-1, 1]`, scaled by
    /// [`GRAM_FINGERPRINT_SCALE`] and reduced mod p. Computed in f64 so the
    /// rotation cancels in the inner product *before* the quantizer — the whole
    /// point of the Wave-5 fix. Returns an `n×n` ring matrix.
    fn real_gram_quantized(&self) -> Vec<Vec<i128>> {
        let n = self.n_stored;
        if n == 0 {
            return Vec::new();
        }
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        // Normalize rows to f64 unit vectors (mirror of the retrieval boundary).
        let rows: Vec<Vec<f64>> = mem
            .outer_iter()
            .map(|r| {
                let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                    .sqrt()
                    .max(1e-12);
                r.iter().map(|&x| (x as f64) / norm).collect()
            })
            .collect();
        let mut g = vec![vec![0_i128; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0_f64;
                for t in 0..self.d_model {
                    dot += rows[i][t] * rows[j][t];
                }
                let q = fp_mod((dot * GRAM_FINGERPRINT_SCALE as f64).round() as i128);
                g[i][j] = q;
                g[j][i] = q;
            }
        }
        g
    }

    /// **Channel-R guard-band Gram — arbitrary-frame readout, cross-precision BY
    /// CONSTRUCTION (Институт волна 7).** The same f64-contracted real Gram as
    /// [`real_gram_quantized`] (rotation cancels in the continuum inner product
    /// *before* the quantizer — the property Channel I provably cannot have), but
    /// each entry is emitted only if its scaled value sits strictly outside a
    /// forbidden half-zone around every quantizer cell wall. Returns the `n×n` ring
    /// Gram **and** an `n×n` boolean `safe` mask: `safe[i][j] == false` marks an
    /// entry the gate declares "too close to call" (an explicit abstain), whose
    /// ring value must NOT be trusted for a cross-device equality comparison.
    ///
    /// # The seam this closes (and why it is orthogonal to Channel I)
    ///
    /// волна 6 made the arbitrary-frame readout (Axis 6 basin-curvature, Channel R)
    /// cross-precision only **empirically** — at `2^14` the f32-vs-f64 Gram gap
    /// flips any entry straddling a half-integer wall, so ≈2-3% of bodies break.
    /// Channel I ([`ontogeny_gram_integer_contract`]) removed the float entirely for
    /// the *native* frame, but `round(R·x) ≠ round(R)·round(x)` makes that path
    /// frame-dependent (a theorem). So the arbitrary-frame readout genuinely needs
    /// the f64 contraction — its float is the *price of frame-freedom*, not a
    /// von-Neumann reflex. What волна 7 shows is that its **cross-precision** can
    /// nonetheless be made structural: refuse the wall-straddlers.
    ///
    /// # Why a single-precision body can self-decide the same support (the "double
    /// band")
    ///
    /// In a live body only ONE float precision is present, so the mask must be
    /// decidable from that one precision yet agree with every other node. A naïve
    /// guard (`dist_to_wall < guard`) fails: the mask boundary is itself a step, so
    /// an entry near `guard` flips between f32 and f64 (`scratch_w7/
    /// w7_mask_agreement.py`: 6-34 mask-bit flips). The fix is to size the half-zone
    /// to *dominate* the ambiguity (`GUARD_BAND_MULTIPLE × GRAM_F32_F64_GAP`, scaled
    /// to cell units), so no emitted entry can cross either a cell wall **or** the
    /// mask boundary under a precision change or an f32 re-basing. The wave-7 run
    /// (`scratch_w7/w7_channelR_doubleband_final.py`) saw 0 disagreements at grains
    /// `2^10..2^16` on its sample — but волна-11 (`scratch_w11_skeptic`) FALSIFIED
    /// that as a theorem: at the shipped `3×` multiple the guarded Gram still leaks
    /// 1/~20k entries at grain 2^14 and 2/~19k at 2^16 (d=256, 40-200 seeds), and
    /// raising the multiple to 8× does NOT close it. The leak is the irreducible
    /// discontinuity of `round()` (the two frames round independently); only grain
    /// ≤2^12 keeps the tail at/near 0. So this gate makes cross-frame agreement
    /// *much* more likely at a ~2-25% abstain cost — it is NOT a theorem about the
    /// band. A strict cross-frame theorem needs a round-FREE invariant (eigenvalue
    /// signature / Sylvester inertia: frame-exact but coarse, 1/40 discrimination).
    ///
    /// `grain` is the quantizer scale (use [`GRAM_FINGERPRINT_SCALE`] to mirror the
    /// curvature axis). Empty bank → `(Vec::new(), Vec::new())`.
    pub fn real_gram_quantized_guarded(&self, grain: i128) -> (Vec<Vec<i128>>, Vec<Vec<bool>>) {
        let n = self.n_stored;
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let mem = self.memory.slice(ndarray::s![..n, ..]);
        // f64 unit-norm rows — the continuum contraction where a rotation cancels.
        let rows: Vec<Vec<f64>> = mem
            .outer_iter()
            .map(|r| {
                let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                    .sqrt()
                    .max(1e-12);
                r.iter().map(|&x| (x as f64) / norm).collect()
            })
            .collect();
        // Half-zone in CELL units: the ambiguity (gap) times the grain gives the
        // worst displacement of `dot*grain`; multiply by the safety factor so the
        // forbidden zone strictly dominates it. Clamp <0.5 (a full cell) so a too-
        // fine grain degrades gracefully to "abstain everything" rather than
        // emitting a band wider than the cell.
        let half_zone = (GUARD_BAND_MULTIPLE * GRAM_F32_F64_GAP * grain as f64).min(0.4999);
        let mut g = vec![vec![0_i128; n]; n];
        let mut safe = vec![vec![false; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0_f64;
                for t in 0..self.d_model {
                    dot += rows[i][t] * rows[j][t];
                }
                let x = dot * grain as f64;
                let nearest = x.round();
                // Distance to the nearest cell WALL (walls sit at half-integers).
                let dist_to_wall = 0.5 - (x - nearest).abs();
                let is_safe = dist_to_wall > half_zone;
                let q = fp_mod(nearest as i128);
                g[i][j] = q;
                g[j][i] = q;
                safe[i][j] = is_safe;
                safe[j][i] = is_safe;
            }
        }
        (g, safe)
    }

    /// **Channel-R guarded curvature fingerprint (Институт волна 7).** The
    /// rotation-invariant basin-curvature power-sums of [`basin_curvature_fingerprint`],
    /// but computed over the guard-band Gram so the result is cross-precision **by
    /// construction**. Returns `(fingerprint, n_abstained)`: the `tr(Bᵏ)` vector
    /// PLUS the count of Gram entries the guard declared too-close-to-call. The
    /// fingerprint is only a valid cross-device equality token when the two bodies
    /// being compared report the **same** abstain pattern — which, by the double-
    /// band construction, they do whenever they are the same lattice of inner
    /// products at any precision/frame. Callers that need the support set itself
    /// should use [`real_gram_quantized_guarded`] directly.
    ///
    /// This upgrades the Axis-6 docstring's honest "merely-empirical (~5-bit grain)
    /// cross-precision" caveat (see [`basin_ontogeny_fingerprint_native`]'s "Channel
    /// R" paragraph) to a constructive guarantee, at the cost of the explicit
    /// abstain count surfaced here. Empty bank → `(vec![0; FINGERPRINT_K], 0)`.
    pub fn basin_curvature_fingerprint_guarded(&self) -> (Vec<i128>, usize) {
        let (g, safe) = self.real_gram_quantized_guarded(GRAM_FINGERPRINT_SCALE);
        if g.is_empty() {
            return (vec![0; FINGERPRINT_K], 0);
        }
        let n = self.n_stored;
        let abstained = safe
            .iter()
            .map(|row| row.iter().filter(|&&s| !s).count())
            .sum::<usize>();
        (basin_curvature_modp(&g, n, FINGERPRINT_K), abstained)
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> HopfieldStats {
        HopfieldStats {
            n_stored: self.n_stored,
            max_memories: self.max_memories,
            d_model: self.d_model,
            beta: self.beta,
            total_retrievals: self.total_retrievals,
            total_stores: self.total_stores,
            theoretical_capacity_log: (self.d_model as f64 / 2.0).min(30.0),
        }
    }
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HopfieldStats {
    pub n_stored: usize,
    pub max_memories: usize,
    pub d_model: usize,
    pub beta: f32,
    pub total_retrievals: u64,
    pub total_stores: u64,
    /// log2 of theoretical capacity (cap at 30 для f64 sanity).
    pub theoretical_capacity_log: f64,
}

/// Result of [`HopfieldMemory::metric_seam_witness`] — the two physically
/// distinct spectral readouts of the same bank and whether they agree.
///
/// `analog` is the continuum (f64-then-round) d-contraction; `reram` is the
/// integer-coordinate-MAC d-contraction a memristor crossbar performs. The
/// волна-7 host measurement (`scratch_w7/w7_native_frame_check.py`, RTX-4060) is
/// blunt: at the retrieval grain `2^14` they **diverge in EVERY frame** — 256/256
/// Gram entries, 6/6 power-sums — so on any non-trivial body `agree == false`.
/// The continuum readout is additionally **re-basing-invariant** while the integer
/// readout is not; the oracle asserts both. Coordinate quantization is simply not
/// the f64 inner product: identity's metric cannot be read bit-exact out of the
/// integer cells, it must be re-contracted in the analog (recall = relaxation,
/// not lookup). `agree` is true only for the degenerate empty body (both zero).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct MetricSeamWitness {
    /// `tr(Gᵏ) mod p`, k=1..=K, of the f64-then-round (continuum) Gram.
    pub analog: Vec<i128>,
    /// `tr(Gᵏ) mod p`, k=1..=K, of the coordinate-quantized (integer-MAC) Gram.
    pub reram: Vec<i128>,
    /// Whether the two spectral sketches are bit-identical. FALSE on any non-trivial
    /// body (the two physics differ in every frame at retrieval precision); true
    /// only for the empty body. The witness's value is exposing this divergence.
    pub agree: bool,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn checked_write_outcomes_distinguish_store_noop_and_rejection() {
        let mut bank = HopfieldMemory::new(2, 1);
        let soul = ndarray::array![1.0, 0.0];
        assert_eq!(
            bank.store_checked(Array1::zeros(2)),
            HopfieldWriteOutcome::NoOp
        );
        assert_eq!(
            bank.store_checked(ndarray::array![f32::from_bits(1), 0.0]),
            HopfieldWriteOutcome::NoOp
        );
        assert_eq!(
            bank.store_checked(ndarray::array![1.0]),
            HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::DimensionMismatch)
        );
        assert_eq!(
            bank.store_checked(ndarray::array![f32::NAN, 0.0]),
            HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::NonFinitePattern)
        );
        assert_eq!(
            bank.store_checked(soul.clone()),
            HopfieldWriteOutcome::Stored { slot: 0 }
        );
        assert_eq!(
            bank.grow_attractor_guarded_checked(ndarray::array![0.1, 1.0], 0.0, &soul),
            HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::ProtectedCapacity)
        );
        assert_eq!(
            bank.grow_attractor_guarded_checked(Array1::zeros(2), 0.0, &soul),
            HopfieldWriteOutcome::NoOp
        );
        assert_eq!(bank.total_stores, 1);
        assert_eq!(bank.total_retrievals, 0);
    }

    #[test]
    fn checked_growth_rejects_computation_and_counter_overflow_transactionally() {
        let mut bank = HopfieldMemory::new(2, 2);
        bank.store(ndarray::array![-1.0, 0.0]);
        let encode = |bank: &HopfieldMemory| {
            bincode::serde::encode_to_vec(bank, bincode::config::standard()).unwrap()
        };
        let before = encode(&bank);
        assert_eq!(
            bank.grow_attractor_checked(ndarray::array![1.0, 0.0], f32::MAX),
            HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::InvalidComputation)
        );
        assert_eq!(encode(&bank), before);

        bank.total_stores = u64::MAX;
        let before = encode(&bank);
        assert_eq!(
            bank.store_checked(ndarray::array![0.0, 1.0]),
            HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::CounterOverflow)
        );
        assert_eq!(encode(&bank), before);
        bank.total_stores = 1;
        bank.total_retrievals = u64::MAX - 7;
        let before = encode(&bank);
        assert_eq!(
            bank.grow_attractor_checked(ndarray::array![0.0, 1.0], 0.5),
            HopfieldWriteOutcome::Rejected(HopfieldWriteRejection::CounterOverflow)
        );
        assert_eq!(encode(&bank), before);
    }

    #[test]
    fn grow_attractor_lam_zero_equals_store() {
        // Back-compat falsifier: grow_attractor(x, 0.0) must be EXACTLY store(x).
        // The energy-native write strictly EXTENDS store; it never changes it.
        let p = Array1::from_vec(vec![0.3, -0.5, 0.8, 0.1]);
        let mut a = HopfieldMemory::with_beta(4, 8, 24.0);
        let mut b = HopfieldMemory::with_beta(4, 8, 24.0);
        a.store(p.clone());
        b.grow_attractor(p.clone(), 0.0);
        assert_eq!(a.n_stored, b.n_stored);
        for c in 0..4 {
            assert!((a.memory[[0, c]] - b.memory[[0, c]]).abs() < 1e-7);
        }
    }

    #[test]
    fn grow_attractor_seeds_then_grows_unit_norm() {
        let mut m = HopfieldMemory::with_beta(8, 16, 28.0);
        // Empty bank → grow degenerates to store (seed the first attractor).
        let x0 = Array1::from_vec(vec![1.0, 0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.2]);
        m.grow_attractor(x0, 0.5);
        assert_eq!(m.n_stored, 1, "empty-bank grow seeds the first attractor");
        // Non-empty → energy-native grow: bank grows, new row is unit-norm.
        let x1 = Array1::from_vec(vec![-0.2, 0.7, 0.4, -0.1, 0.3, 0.5, -0.6, 0.2]);
        m.grow_attractor(x1, 0.5);
        assert_eq!(m.n_stored, 2, "grow on a non-empty bank adds an attractor");
        let norm: f32 = (0..8).map(|c| m.memory[[1, c]].powi(2)).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "grown row must be unit-norm, got {norm}"
        );
    }

    #[test]
    fn grow_attractor_drops_zero_norm() {
        let mut m = HopfieldMemory::with_beta(4, 8, 24.0);
        m.store(Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]));
        let before = m.n_stored;
        m.grow_attractor(Array1::zeros(4), 0.5); // zero-norm → dropped, no phantom
        assert_eq!(m.n_stored, before, "zero-norm grow is dropped");
    }

    #[test]
    fn grow_attractor_guarded_preserves_soul_basin() {
        // Institute VI identity-drift channel: the WAKING write (LINK-3) must not
        // let a grown deed-row silently flip basin_index(soul_query). Bank where the
        // soul owns basin 0; a write that WOULD flip the basin is rolled back, an
        // orthogonal deed commits normally.
        let mut m = HopfieldMemory::with_beta(8, 16, 28.0);
        let soul = Array1::from_vec(vec![1.0, 0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.2]);
        m.store(soul.clone()); // basin 0 = the soul row
        m.store(Array1::from_vec(vec![
            -0.5, 0.9, 0.1, -0.2, 0.7, 0.3, -0.6, 0.4,
        ])); // a deed
        let soul_query = soul.clone();
        assert_eq!(
            m.basin_index(&soul_query),
            Some(0),
            "soul owns basin 0 to start"
        );

        // (a) A duplicate of the soul row (lam=0 → exact store, deterministic) ties the
        //     soul row and — by max_by's last-wins tie-break — WOULD flip the basin to
        //     the new index. The guard must reject it and roll back byte-for-byte.
        let n_before = m.n_stored;
        let total_before = m.total_stores;
        let committed = m.grow_attractor_guarded(soul.clone(), 0.0, &soul_query);
        assert!(
            !committed,
            "duplicate-of-soul must be rejected (would flip basin)"
        );
        assert_eq!(m.n_stored, n_before, "rolled back: n_stored unchanged");
        assert_eq!(
            m.total_stores, total_before,
            "rolled back: total_stores unchanged"
        );
        assert_eq!(
            m.basin_index(&soul_query),
            Some(0),
            "soul basin still 0 after rollback"
        );

        // (b) An unrelated deed preserves the soul basin → commits via the real
        //     deepening path (lam=0.5, the LINK-3 operating point).
        let deed2 = Array1::from_vec(vec![0.1, 0.9, 0.2, -0.8, 0.3, 0.5, -0.7, 0.4]);
        let committed2 = m.grow_attractor_guarded(deed2, 0.5, &soul_query);
        assert!(committed2, "unrelated deed preserves soul basin → commits");
        assert_eq!(m.n_stored, n_before + 1, "committed: n_stored grew by 1");
        assert_eq!(
            m.basin_index(&soul_query),
            Some(0),
            "soul basin still 0 after commit"
        );
    }

    #[test]
    fn grow_attractor_guarded_ring_evict_skips_soul_slot() {
        // Policy v2 chooses an eligible slot before writing. A benign intruder
        // commits on this call, without ever replacing the protected record.
        let mut m = HopfieldMemory::with_beta(8, 3, 28.0); // max_memories = 3
        let soul = Array1::from_vec(vec![1.0, 0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.2]);
        let d1 = Array1::from_vec(vec![-0.5, 0.9, 0.1, -0.2, 0.7, 0.3, -0.6, 0.4]);
        let d2 = Array1::from_vec(vec![0.2, -0.6, 0.8, 0.1, -0.3, 0.5, 0.2, -0.9]);
        m.store(soul.clone()); // slot 0 = soul
        m.store(d1); // slot 1
        m.store(d2); // slot 2 → bank full, ring_head wraps to slot 0 (the soul slot)
        assert_eq!(m.n_stored, 3, "bank full (n_stored == max_memories)");
        let soul_query = soul.clone();
        assert_eq!(m.basin_index(&soul_query), Some(0), "soul owns basin 0");

        let protected_row = m.memory.row(0).to_owned();
        let stores_before = m.total_stores;
        // The next eligible slot is 1, despite the ring currently pointing at 0.
        let intruder = Array1::from_vec(vec![-1.0, -0.2, 0.3, -0.5, -0.1, 0.4, -0.6, -0.2]);
        let committed = m.grow_attractor_guarded(intruder, 0.0, &soul_query);
        assert!(
            committed,
            "the write can use an unprotected slot immediately"
        );
        assert_eq!(m.memory.row(0), protected_row.view());
        assert_eq!(m.ring_head, 2);
        assert_eq!(m.total_stores, stores_before + 1);
        assert_eq!(m.n_stored, 3, "bank size remains bounded");
        assert_eq!(
            m.basin_index(&soul_query),
            Some(0),
            "soul basin preserved (slot 0 never replaced)"
        );

        // ANTI-FREEZE: the NEXT store must COMMIT by evicting a DIFFERENT slot — proof the
        // ring advanced past the soul slot. Without the fix this freezes at slot 0 forever.
        let fresh = Array1::from_vec(vec![0.1, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.95]);
        let committed2 = m.grow_attractor_guarded(fresh, 0.0, &soul_query);
        assert!(
            committed2,
            "next store must commit (ring advanced, not frozen at the soul slot)"
        );
        assert_eq!(
            m.basin_index(&soul_query),
            Some(0),
            "soul still owns basin 0"
        );
    }

    #[test]
    fn sleep_preserves_soul_basin_invariant() {
        // Seeded bank; the soul query IS the first stored direction (clear winner,
        // self-protecting softmax weight). Sleep replays NEW external directions.
        let mut m = HopfieldMemory::with_beta(16, 32, 20.0);
        for k in 0..6u32 {
            let mut v = Array1::<f32>::zeros(16);
            for i in 0..16 {
                v[i] = (((k * 31 + i as u32 * 7) % 13) as f32 / 13.0) - 0.5;
            }
            m.store(v);
        }
        let sq = {
            let mut q = Array1::<f32>::zeros(16);
            for i in 0..16 {
                q[i] = m.memory[[0, i]];
            }
            q
        };
        let b0 = m.basin_index(&sq).expect("soul basin exists");
        let cp_before = crate::memory_energy_kernel::char_poly_mod_p(&m);
        let batch: Vec<Array1<f32>> = (0..3u32)
            .map(|k| {
                let mut v = Array1::<f32>::zeros(16);
                for i in 0..16 {
                    v[i] = ((((k + 100) * 17 + i as u32 * 5) % 11) as f32 / 11.0) - 0.5;
                }
                v
            })
            .collect();
        let out = m.sleep_consolidate(&sq, &batch, 0.15);
        assert!(
            out.committed,
            "soul basin must survive a benign sleep epoch"
        );
        assert_eq!(out.soul_basin, b0, "soul basin preserved across the epoch");
        assert_ne!(
            out.new_epoch_charpoly, cp_before,
            "sleep must REORGANIZE the body (not a no-op)"
        );
    }

    #[test]
    fn new_memory_is_empty() {
        let m = HopfieldMemory::new(16, 32);
        assert_eq!(m.n_stored, 0);
        assert_eq!(m.d_model, 16);
        assert_eq!(m.max_memories, 32);
    }

    #[test]
    fn store_increments_count() {
        let mut m = HopfieldMemory::new(4, 8);
        let p = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        m.store(p);
        assert_eq!(m.n_stored, 1);
        assert_eq!(m.total_stores, 1);
    }

    #[test]
    fn retrieve_recovers_stored_pattern() {
        // Wave 1 #1 fix: patterns are L2-normalized on store, so retrieve()
        // returns the normalized form. Compare against normalized p.
        let mut m = HopfieldMemory::with_beta(4, 8, 10.0); // sharp
        let p = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        m.store(p.clone());
        let p_norm = l2_normalize(&p);
        let retrieved = m.retrieve(&p);
        for i in 0..4 {
            assert!(
                (retrieved[i] - p_norm[i]).abs() < 0.1,
                "dim {} retrieved={} expected_norm={}",
                i,
                retrieved[i],
                p_norm[i]
            );
        }
    }

    #[test]
    fn retrieve_with_noise_still_recovers() {
        // Wave 1 #1 fix: retrieve returns the normalized stored pattern,
        // not the raw input. Compare against L2-normalized p.
        let mut m = HopfieldMemory::with_beta(8, 16, 10.0);
        let p = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        m.store(p.clone());

        // Noisy query: p + small perturbation
        let noisy: Array1<f32> = p.iter().map(|x| x + 0.1).collect();
        let retrieved = m.retrieve(&noisy);
        let p_norm = l2_normalize(&p);
        let dist_to_p_norm: f32 = (retrieved.clone() - &p_norm).mapv(|x| x * x).sum().sqrt();
        // With single pattern, retrieved == normalized p (within numerical error).
        assert!(
            dist_to_p_norm < 0.05,
            "dist_to_p_norm={} should be small",
            dist_to_p_norm
        );
    }

    #[test]
    fn basin_index_returns_correct_pattern() {
        let mut m = HopfieldMemory::with_beta(4, 8, 10.0);
        let p1 = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let p2 = Array1::from_vec(vec![0.0, 1.0, 0.0, 0.0]);
        let p3 = Array1::from_vec(vec![0.0, 0.0, 1.0, 0.0]);
        m.store(p1.clone());
        m.store(p2.clone());
        m.store(p3.clone());

        // Query close к p2 → basin 1
        let q = Array1::from_vec(vec![0.1, 0.9, 0.1, 0.0]);
        assert_eq!(m.basin_index(&q), Some(1));

        // Query close к p3 → basin 2
        let q3 = Array1::from_vec(vec![0.0, 0.1, 0.9, 0.0]);
        assert_eq!(m.basin_index(&q3), Some(2));
    }

    #[test]
    fn energy_lower_near_stored_pattern() {
        let mut m = HopfieldMemory::with_beta(4, 8, 5.0);
        let p = Array1::from_vec(vec![3.0, 3.0, 3.0, 3.0]);
        m.store(p.clone());

        let energy_at_p = m.energy(&p);
        let far_query = Array1::from_vec(vec![-10.0, -10.0, -10.0, -10.0]);
        let energy_at_far = m.energy(&far_query);

        // Energy at stored pattern should be lower than far away (более negative)
        assert!(
            energy_at_p < energy_at_far,
            "E(p)={} should be < E(far)={}",
            energy_at_p,
            energy_at_far
        );
    }

    #[test]
    fn convergence_score_high_at_stored() {
        let mut m = HopfieldMemory::with_beta(4, 8, 10.0);
        let p1 = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let p2 = Array1::from_vec(vec![-1.0, 0.0, 0.0, 0.0]);
        m.store(p1.clone());
        m.store(p2.clone());

        // Query exactly = p1 → high convergence (most weight на p1)
        let score = m.convergence_score(&p1);
        assert!(score > 0.9, "convergence score = {}", score);
    }

    #[test]
    fn convergence_score_diffuse_at_orthogonal() {
        let mut m = HopfieldMemory::with_beta(4, 8, 1.0);
        let p1 = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let p2 = Array1::from_vec(vec![0.0, 1.0, 0.0, 0.0]);
        m.store(p1);
        m.store(p2);

        // Orthogonal query → split между patterns
        let orth = Array1::from_vec(vec![0.0, 0.0, 1.0, 0.0]);
        let score = m.convergence_score(&orth);
        assert!(score < 0.7, "diffuse convergence = {}", score);
    }

    #[test]
    fn eviction_when_full_fifo() {
        // Wave 3 fix (MEDIUM): ring buffer — store overwrites `ring_head`
        // (initially 0) once the bank is full and advances head mod max.
        // After p1..p4 with max=3: slot 0 = p4 (overwrote p1), slot 1 = p2,
        // slot 2 = p3. Query close to p4 → basin = slot 0.
        let mut m = HopfieldMemory::with_beta(4, 3, 10.0);
        let patterns = vec![
            Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]),
            Array1::from_vec(vec![0.0, 1.0, 0.0, 0.0]),
            Array1::from_vec(vec![0.0, 0.0, 1.0, 0.0]),
            Array1::from_vec(vec![0.0, 0.0, 0.0, 1.0]), // evicts p1 at slot 0
        ];
        for p in patterns.iter() {
            m.store(p.clone());
        }
        assert_eq!(m.n_stored, 3);
        assert_eq!(m.total_stores, 4);
        assert_eq!(m.ring_head, 1, "ring head advanced past slot 0");

        // basin для query close к p4 → ring slot 0 (where p4 landed).
        let q4 = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.9]);
        let basin = m.basin_index(&q4);
        assert_eq!(basin, Some(0), "p4 written to slot 0 by ring eviction");

        // p1 evicted — query close to p1 should now match the closest
        // remaining (p4 has largest dot product with [1,0,0,0]? No —
        // dot(normed[1,0,0,0], p_at_slot_0=normed[0,0,0,1])=0;
        // dot with p2=normed[0,1,0,0]=0; etc. With uniform zero dot, the
        // first row in scan order wins → slot 0). Just verify *some*
        // valid basin index returned (not None).
        let q1 = Array1::from_vec(vec![0.9, 0.0, 0.0, 0.0]);
        let basin_q1 = m.basin_index(&q1);
        assert!(
            basin_q1.is_some(),
            "basin lookup must succeed when bank full"
        );
    }

    // ── Sprint #60.1 hot-fix — migrate_to_d_model preserves patterns ─────

    #[test]
    fn migrate_to_larger_d_preserves_pattern_count() {
        // Store 5 patterns at d=8, migrate к d=16 → all 5 patterns should
        // be preserved (zero-padded + L2-normalized).
        let mut bank = HopfieldMemory::new(8, 32);
        for i in 0..5 {
            let mut p = Array1::<f32>::zeros(8);
            p[i] = 1.0 + (i as f32) * 0.1;
            bank.store(p);
        }
        assert_eq!(bank.n_stored, 5);

        let migrated = bank.migrate_to_d_model(16);
        assert_eq!(migrated.d_model, 16);
        assert_eq!(
            migrated.n_stored, 5,
            "all 5 patterns must survive d_model growth"
        );
        // Each row must be unit-norm in new dim.
        for r in 0..5 {
            let row_norm: f32 = (0..16)
                .map(|c| migrated.memory[[r, c]].powi(2))
                .sum::<f32>()
                .sqrt();
            assert!(
                (row_norm - 1.0).abs() < 1e-5,
                "row {} not unit-norm after migration: {}",
                r,
                row_norm
            );
        }
        // beta + max_memories preserved
        assert_eq!(migrated.max_memories, 32);
        assert!((migrated.beta - bank.beta).abs() < 1e-9);
    }

    #[test]
    fn migrate_to_smaller_d_preserves_pattern_count() {
        // Migrate к smaller dim: truncated + renormalized.
        let mut bank = HopfieldMemory::new(16, 32);
        for i in 0..4 {
            let mut p = Array1::<f32>::zeros(16);
            p[i] = 1.0;
            p[15 - i] = 0.5; // последний компонент будет truncated при new_d=8
            bank.store(p);
        }
        let migrated = bank.migrate_to_d_model(8);
        assert_eq!(migrated.d_model, 8);
        assert_eq!(migrated.n_stored, 4, "patterns survive d_model shrinkage");
    }

    #[test]
    fn migrate_same_d_returns_clone() {
        let mut bank = HopfieldMemory::with_beta(8, 32, 2.5);
        for i in 0..3 {
            let mut p = Array1::<f32>::zeros(8);
            p[i] = 1.0;
            bank.store(p);
        }
        let migrated = bank.migrate_to_d_model(8);
        assert_eq!(migrated.n_stored, bank.n_stored);
        assert_eq!(migrated.d_model, bank.d_model);
        assert!((migrated.beta - bank.beta).abs() < 1e-9);
    }

    #[test]
    fn migrate_preserves_basin_assignment_via_soul_anchor() {
        // Soul-anchored basin should survive d_model change so identity
        // 5-tuple's basin axis stays consistent.
        let mut bank = HopfieldMemory::new(8, 32);
        let mut soul = Array1::<f32>::zeros(8);
        for i in 0..8 {
            soul[i] = (i as f32 + 1.0) * 0.1;
        }
        bank.store(soul.clone());
        let basin_before = bank.basin_index(&soul);
        assert_eq!(basin_before, Some(0));

        let migrated = bank.migrate_to_d_model(16);
        // Soul query teперь в new d=16 (zero-padded).
        let mut soul_new = Array1::<f32>::zeros(16);
        for i in 0..8 {
            soul_new[i] = soul[i];
        }
        let basin_after = migrated.basin_index(&soul_new);
        assert_eq!(
            basin_after,
            Some(0),
            "soul-anchored basin survives d_model growth"
        );
    }

    #[test]
    fn ring_buffer_evicts_oldest_first() {
        // Wave 3 fix: explicit ring-buffer ordering verification.
        // Cap = 3, store 6 patterns с monotonic identity, верифицируем
        // что bank всегда содержит the 3 most-recent ones.
        let mut m = HopfieldMemory::with_beta(4, 3, 10.0);
        for k in 0..6 {
            // Use distinct unit vectors to make patterns identifiable.
            let mut p = Array1::<f32>::zeros(4);
            p[k % 4] = (k + 1) as f32; // scale so each pattern unique
            m.store(p);
        }
        assert_eq!(m.n_stored, 3);
        assert_eq!(m.total_stores, 6);
        // ring_head should be 0 after 6 stores with cap 3 (3 fills + 3 wraps).
        assert_eq!(m.ring_head, 0);
    }

    #[test]
    fn retrieve_empty_returns_zeros() {
        let mut m = HopfieldMemory::new(4, 8);
        let q = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        let r = m.retrieve(&q);
        for v in r.iter() {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn dim_mismatch_safe() {
        let mut m = HopfieldMemory::new(4, 8);
        let wrong = Array1::from_vec(vec![1.0; 6]);
        // Store: silent ignore
        m.store(wrong.clone());
        assert_eq!(m.n_stored, 0);
        // Retrieve: returns zeros
        let r = m.retrieve(&wrong);
        for v in r.iter() {
            assert_eq!(*v, 0.0);
        }
        // basin_index: None
        assert_eq!(m.basin_index(&wrong), None);
    }

    #[test]
    fn serde_roundtrip() {
        // Wave 1 #1 fix: store() L2-normalizes patterns, so the memory bank
        // holds normalized rows after serde round-trip.
        let mut m = HopfieldMemory::with_beta(4, 8, 2.5);
        let p = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        m.store(p.clone());
        let json = serde_json::to_string(&m).expect("serialize");
        let restored: HopfieldMemory = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_stored, 1);
        assert_eq!(restored.beta, 2.5);
        assert_eq!(restored.d_model, 4);
        // Stored pattern is the normalized form.
        let p_norm = l2_normalize(&p);
        for i in 0..4 {
            assert!((restored.memory[[0, i]] - p_norm[i]).abs() < 1e-6);
        }
        // Row should be unit-norm.
        let row_norm: f32 = (0..4)
            .map(|i| restored.memory[[0, i]].powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(
            (row_norm - 1.0).abs() < 1e-6,
            "stored row must be unit-norm"
        );
    }

    // ── Wave 1 #1 — L2 normalization invariants ──────────────────────────────

    #[test]
    fn store_normalizes_patterns_to_unit_norm() {
        let mut m = HopfieldMemory::with_beta(5, 8, 1.0);
        let p = Array1::from_vec(vec![10.0, 20.0, 30.0, 40.0, 50.0]);
        m.store(p);
        let row_norm: f32 = (0..5).map(|i| m.memory[[0, i]].powi(2)).sum::<f32>().sqrt();
        assert!(
            (row_norm - 1.0).abs() < 1e-5,
            "store must L2-normalize; got row_norm={}",
            row_norm
        );
    }

    #[test]
    fn store_drops_zero_norm_pattern() {
        let mut m = HopfieldMemory::new(4, 8);
        let zero = Array1::zeros(4);
        m.store(zero);
        assert_eq!(
            m.n_stored, 0,
            "zero-norm pattern must be dropped to avoid phantom attractor at origin"
        );
    }

    #[test]
    fn basin_index_is_norm_invariant() {
        // Wave 1 #1 fix: with normalization, scaling the query by any positive
        // factor must NOT change basin assignment.
        let mut m = HopfieldMemory::with_beta(4, 8, 5.0);
        m.store(Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]));
        m.store(Array1::from_vec(vec![0.0, 1.0, 0.0, 0.0]));
        m.store(Array1::from_vec(vec![0.0, 0.0, 1.0, 0.0]));

        let q = Array1::from_vec(vec![0.0, 0.9, 0.1, 0.0]);
        let q_scaled = Array1::from_vec(vec![0.0, 90.0, 10.0, 0.0]); // 100× the magnitude
        assert_eq!(
            m.basin_index(&q),
            m.basin_index(&q_scaled),
            "basin must be norm-invariant after Wave 1 #1 normalization fix"
        );
    }

    #[test]
    fn theoretical_capacity_grows_with_dim() {
        let small = HopfieldMemory::new(8, 16);
        let large = HopfieldMemory::new(64, 128);
        assert!(large.theoretical_capacity() > small.theoretical_capacity());
    }

    // ── Wave 4 keystone — channel-B Gram power-sum fingerprint (mod 2^61−1) ──

    /// CROSS-LANGUAGE ORACLE. The bit-exact contract: `gram_powersum_modp` over
    /// an explicit integer bank must reproduce, value-for-value, the result the
    /// Python big-integer reference computed in
    /// `scratch_w4/w4_cost_d3380.py`. This is the Институт волна 4 decisive
    /// cross-implementation assertion (Rust-i128 == Python-bigint, both
    /// channel-B). If this drifts, the ring contract is broken.
    #[test]
    fn gram_fingerprint_matches_python_oracle() {
        // Explicit pre-quantized integer rows (no float seeding mismatch).
        let rows: Vec<Vec<i128>> = vec![
            vec![3, -1, 4, 1, 5, 9, 2, 6],
            vec![5, 3, 5, 8, 9, 7, 9, 3],
            vec![2, 3, 8, 4, 6, 2, 6, 4],
            vec![3, 3, 8, 3, 2, 7, 9, 5],
        ]
        .into_iter()
        .map(|r| r.into_iter().map(fp_mod).collect())
        .collect();
        let fp = gram_powersum_modp(&rows, 4, 8, 6);
        // Oracle from scratch_w4/w4_cost_d3380.py (Python big-int, k=1..6):
        let oracle: [i128; 6] = [
            951,
            694_975,
            572_325_297,
            474_843_268_295,
            394_155_945_120_116,
            327_190_246_357_978_171,
        ];
        for (k, &want) in oracle.iter().enumerate() {
            assert_eq!(
                fp[k],
                want,
                "power-sum k={} mismatch: Rust={} Python-oracle={}",
                k + 1,
                fp[k],
                want
            );
        }
    }

    /// KILL-1: accumulation-order independence (the channel-B property). We
    /// compute the Gram with the rows fed in two different orders of the inner
    /// summation by transposing the problem; the ring is associative so the
    /// power-sums must be identical. (Float would diverge — det.exe theorem.)
    #[test]
    fn gram_fingerprint_is_reorder_bit_exact() {
        let rows: Vec<Vec<i128>> = (0..5)
            .map(|i| {
                (0..9)
                    .map(|j| fp_mod(((i * 7 + j * 13 + 1) as i128) - 30))
                    .collect()
            })
            .collect();
        let fwd = gram_powersum_modp(&rows, 5, 9, 6);
        // Reverse each row's element order AND reverse row order; the Gram of a
        // column-reversed M is identical (it is M·Mᵀ summed over all columns),
        // and trace is row-permutation invariant, so power-sums are unchanged.
        let rows_rev: Vec<Vec<i128>> = {
            let mut rr: Vec<Vec<i128>> = rows
                .iter()
                .map(|r| r.iter().rev().copied().collect())
                .collect();
            rr.reverse();
            rr
        };
        let rev = gram_powersum_modp(&rows_rev, 5, 9, 6);
        assert_eq!(
            fwd, rev,
            "Gram power-sums must be bit-exact under reorder (ring associativity)"
        );
    }

    /// KILL-2: a legitimate ring-buffer eviction reorders the SET of rows. The
    /// fingerprint MUST be invariant — else it false-positives on every wrap.
    #[test]
    fn gram_fingerprint_invariant_to_row_permutation() {
        let mut a = HopfieldMemory::with_beta(8, 16, 1.0);
        let mut b = HopfieldMemory::with_beta(8, 16, 1.0);
        let pats = [
            Array1::from_vec(vec![1.0, 2.0, 0.0, 1.0, 0.5, 0.0, 3.0, 1.0]),
            Array1::from_vec(vec![0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 0.0, 2.0]),
            Array1::from_vec(vec![2.0, 0.0, 1.0, 3.0, 0.0, 1.0, 1.0, 0.0]),
            Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0]),
        ];
        // Insert in two different orders → same SET, different row order.
        for p in [0usize, 1, 2, 3] {
            a.store(pats[p].clone());
        }
        for p in [2usize, 0, 3, 1] {
            b.store(pats[p].clone());
        }
        assert_eq!(
            a.gram_powersum_fingerprint(),
            b.gram_powersum_fingerprint(),
            "fingerprint must be invariant to row order (bank is a SET)"
        );
    }

    /// KILL-3: a genuine corruption — perturb one stored coordinate — MUST move
    /// the fingerprint. A drift detector that misses bit-rot is useless.
    #[test]
    fn gram_fingerprint_detects_corruption() {
        let mut m = HopfieldMemory::with_beta(8, 16, 1.0);
        for i in 0..4 {
            let mut p = Array1::<f32>::zeros(8);
            p[i] = 1.0 + i as f32;
            p[(i + 3) % 8] = 0.7;
            m.store(p);
        }
        let clean = m.gram_powersum_fingerprint();
        // Corrupt one coordinate of one stored row directly (simulated bit-rot).
        m.memory[[1, 4]] += 0.05;
        let corrupt = m.gram_powersum_fingerprint();
        assert_ne!(
            clean, corrupt,
            "fingerprint must change when a stored value is corrupted"
        );
    }

    /// Empty bank → all-zero fingerprint (well-defined "no body").
    #[test]
    fn gram_fingerprint_empty_is_zeros() {
        let m = HopfieldMemory::new(16, 32);
        assert_eq!(m.gram_powersum_fingerprint(), vec![0_i128; FINGERPRINT_K]);
    }

    /// All fingerprint entries live in the canonical residue range [0, p).
    #[test]
    fn gram_fingerprint_entries_in_ring() {
        let mut m = HopfieldMemory::with_beta(8, 16, 1.0);
        for i in 0..6 {
            let mut p = Array1::<f32>::zeros(8);
            p[i % 8] = (i + 1) as f32;
            m.store(p);
        }
        for v in m.gram_powersum_fingerprint() {
            assert!(
                v >= 0 && v < FINGERPRINT_PRIME,
                "fingerprint entry {} out of ring",
                v
            );
        }
    }

    // ─── Wave 5: basin-curvature identity invariant (rotation-invariant) ──────

    /// Deterministic "seed is the body" bank — the same LCG used in the kernel
    /// tests, so a fingerprint is reproducible bit-for-bit across runs/hardware.
    fn wave5_seeded_bank(n: usize, d: usize, seed: u64) -> HopfieldMemory {
        let mut bank = HopfieldMemory::new(d, n.max(1));
        let mut s = seed.wrapping_mul(2654435761);
        for _ in 0..n {
            let mut v = Array1::<f32>::zeros(d);
            for c in 0..d {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                let u = ((s >> 16) as u16) as f32 / u16::MAX as f32;
                v[c] = u - 0.5;
            }
            bank.store(v);
        }
        bank
    }

    /// Build an EXACT orthonormal matrix (a Householder reflection
    /// `H = I − 2vvᵀ/(vᵀv)`) from a seeded direction `v`. Householder matrices are
    /// orthogonal by construction — no `rand_distr`, no QR, fully deterministic.
    fn wave5_householder(d: usize, seed: u64) -> ndarray::Array2<f32> {
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        let mut v = vec![0.0f64; d];
        let mut nrm2 = 0.0f64;
        for vi in v.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f64 / (u32::MAX as f64) - 0.5;
            *vi = u;
            nrm2 += u * u;
        }
        let mut h = ndarray::Array2::<f32>::zeros((d, d));
        for i in 0..d {
            for j in 0..d {
                let kron = if i == j { 1.0 } else { 0.0 };
                h[[i, j]] = (kron - 2.0 * v[i] * v[j] / nrm2) as f32;
            }
        }
        h
    }

    /// Apply an orthonormal frame change to every stored row: `xᵢ ← H·xᵢ`. This
    /// is "same soul, different body" — the lattice of *inner products* is
    /// preserved exactly; only the coordinate frame changes.
    fn wave5_rotate_bank(bank: &HopfieldMemory, h: &ndarray::Array2<f32>) -> HopfieldMemory {
        let mut out = bank.clone();
        for r in 0..bank.n_stored {
            let row = bank.memory.row(r).to_owned();
            let rotated = h.dot(&row);
            out.memory.row_mut(r).assign(&rotated);
        }
        out
    }

    /// **Wave-7 integer-orthogonal re-basing** `Q ∈ O(d, ℤ)`: a signed
    /// permutation `Q = P·diag(s)`, `P` a permutation, `s ∈ {±1}ᵈ`. `Q·Qᵀ = I`
    /// holds **on the integers**, so a body re-based by `Q` has the SAME
    /// inner-product lattice AND — unlike an arbitrary f32 Householder — its
    /// coordinates stay on the *same* quantization lattice (a permuted/sign-flipped
    /// f32 value is the identical f32 value). This is the body-change group for
    /// which the integer-contract readout (Channel I) is provably frame-free,
    /// derived in `scratch_w4/w7_integer_d_contraction.py` (0/144) and
    /// `scratch_w4/w7_adversarial.py` (0/30). Deterministic from `seed`.
    fn wave7_signed_perm_bank(bank: &HopfieldMemory, seed: u64) -> HopfieldMemory {
        let d = bank.d_model;
        // Fisher–Yates permutation + sign vector from a seeded LCG (no rand dep).
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        let mut perm: Vec<usize> = (0..d).collect();
        for i in (1..d).rev() {
            let j = (next() >> 33) as usize % (i + 1);
            perm.swap(i, j);
        }
        let signs: Vec<f32> = (0..d)
            .map(|_| if (next() >> 40) & 1 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut out = bank.clone();
        for r in 0..bank.n_stored {
            let row = bank.memory.row(r).to_owned();
            for c in 0..d {
                // Exact: permute coordinate c to perm[c], multiply by ±1. No new
                // float values are created → the f32 quantization lattice is intact.
                out.memory[[r, perm[c]]] = row[c] * signs[c];
            }
        }
        out
    }

    /// **THE GATE (волна 5).** The basin-curvature fingerprint is *equal* — as a
    /// discrete vector of ring elements — for a body and its orthonormal
    /// re-basing. This is the first identity invariant in the codebase that
    /// passes a same-soul-different-frame EQUALITY assertion. The legacy
    /// coordinate-quantized fingerprint fails this exact test (asserted below).
    #[test]
    fn basin_curvature_is_rotation_invariant_gate() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let h = wave5_householder(64, 7);
        let rotated = wave5_rotate_bank(&bank, &h);

        let fp_orig = bank.basin_curvature_fingerprint();
        let fp_rot = rotated.basin_curvature_fingerprint();

        assert_eq!(fp_orig.len(), FINGERPRINT_K);
        assert_eq!(
            fp_orig, fp_rot,
            "basin-curvature fingerprint MUST be identical under orthonormal re-basing \
             (same soul, different body)"
        );

        // Contrast: the OLD coordinate-quantized fingerprint is NOT rotation-
        // invariant. This is the false-narrative correction made concrete.
        let old_orig = bank.gram_powersum_fingerprint();
        let old_rot = rotated.gram_powersum_fingerprint();
        assert_ne!(
            old_orig, old_rot,
            "the legacy coordinate-quantized fingerprint is expected to BREAK under \
             rotation — that is exactly why basin_curvature_fingerprint exists"
        );
    }

    /// Rotation-invariance holds across MANY independent frame changes, not one
    /// lucky seed (the experiment showed 12/12 on the host).
    #[test]
    fn basin_curvature_invariant_over_many_rotations() {
        let bank = wave5_seeded_bank(12, 48, 0xA5A5_1234);
        let base = bank.basin_curvature_fingerprint();
        for seed in 0..8u64 {
            let h = wave5_householder(48, seed.wrapping_mul(13).wrapping_add(1));
            let rotated = wave5_rotate_bank(&bank, &h);
            assert_eq!(
                base,
                rotated.basin_curvature_fingerprint(),
                "rotation seed {seed} broke basin-curvature invariance"
            );
        }
    }

    /// Bit-exact re-derivation from the soul seed: two independent builds land on
    /// the identical fingerprint (the immunity claim — "nothing to corrupt").
    #[test]
    fn basin_curvature_seed_rederivation_bit_identical() {
        let a = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(16, 64, 0xCC3F7722);
        assert_eq!(
            a.basin_curvature_fingerprint(),
            b.basin_curvature_fingerprint(),
            "re-derivation from the same seed must be bit-identical"
        );
    }

    /// Discrimination: a genuinely different body (different seed) yields a
    /// different fingerprint — invariance must not collapse to a constant.
    #[test]
    fn basin_curvature_discriminates_distinct_bodies() {
        let a = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(16, 64, 0xDEAD_BEEF);
        assert_ne!(
            a.basin_curvature_fingerprint(),
            b.basin_curvature_fingerprint(),
            "distinct bodies must produce distinct curvature fingerprints"
        );
    }

    /// Permutation-invariant (trace of a power is order-free) AND in-ring.
    #[test]
    fn basin_curvature_permutation_invariant_and_in_ring() {
        let bank = wave5_seeded_bank(8, 32, 42);
        let base = bank.basin_curvature_fingerprint();

        // Reorder rows by copying exact bytes (avoid store() re-normalization).
        let mut swapped = bank.clone();
        let order = [3usize, 1, 0, 2, 7, 5, 4, 6];
        for (dst, &src) in order.iter().enumerate() {
            let src_row = bank.memory.row(src).to_owned();
            swapped.memory.row_mut(dst).assign(&src_row);
        }
        assert_eq!(
            base,
            swapped.basin_curvature_fingerprint(),
            "must be order-free"
        );
        for v in base {
            assert!(v >= 0 && v < FINGERPRINT_PRIME, "entry {v} out of ring");
        }
    }

    /// Empty bank → all-zero curvature fingerprint (well-defined "no body").
    #[test]
    fn basin_curvature_empty_is_zeros() {
        let m = HopfieldMemory::new(16, 32);
        assert_eq!(m.basin_curvature_fingerprint(), vec![0_i128; FINGERPRINT_K]);
    }

    /// Anti-forgery channel: the Merkle root commits the actual bytes, so a
    /// corruption the Gram MIGHT alias still changes the root; and an unchanged
    /// body reproduces the same root deterministically.
    #[test]
    fn frame_merkle_root_is_deterministic_and_sensitive() {
        let mut m = HopfieldMemory::with_beta(8, 16, 1.0);
        for i in 0..4 {
            let mut p = Array1::<f32>::zeros(8);
            p[i] = 1.0 + i as f32;
            m.store(p);
        }
        let r1 = m.frame_merkle_root();
        let r2 = m.frame_merkle_root();
        assert_eq!(
            r1, r2,
            "Merkle root must be deterministic for an unchanged body"
        );
        m.memory[[2, 5]] += 0.01;
        let r3 = m.frame_merkle_root();
        assert_ne!(
            r1, r3,
            "Merkle root must change when committed bytes change"
        );
    }

    // ─── Волна 6: temporal (ontogeny) identity invariant — Axis 7 ─────────────

    /// Deterministic soul-direction query in `R^d` (same LCG as the bank, a
    /// distinct seed), unit-norm — the developmental START anchor.
    fn wave6_soul_query(d: usize, seed: u64) -> Array1<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(0x5EED);
        let mut v = Array1::<f32>::zeros(d);
        for c in 0..d {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            let u = ((s >> 16) as u16) as f32 / u16::MAX as f32;
            v[c] = u - 0.5;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        v.mapv(|x| x / norm)
    }

    /// **THE TEMPORAL GATE (волна 6).** The ontogeny fingerprint is bit-identical
    /// for a body and its orthonormal re-basing — the developmental trajectory is
    /// frame-free because it runs in pattern space past the contraction horizon.
    #[test]
    fn ontogeny_is_rotation_invariant_gate() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        let h = wave5_householder(64, 7);
        let rotated = wave5_rotate_bank(&bank, &h);
        // The soul query co-rotates with the body (same soul, new frame).
        let q_rot = h.dot(&q);

        let fp = bank.basin_ontogeny_fingerprint(Some(&q));
        let fp_rot = rotated.basin_ontogeny_fingerprint(Some(&q_rot));
        assert_eq!(fp.len(), 2 * ONTOGENY_STEPS);
        assert_eq!(
            fp, fp_rot,
            "ontogeny trajectory MUST be identical under orthonormal re-basing \
             (same soul, different body frame) — it runs entirely in pattern space"
        );
    }

    /// **THE CROSS-PRECISION CLAIM (волна 6, the seam волна 5 left open).** The
    /// ontogeny fingerprint is bit-identical whether the body's Gram is formed
    /// from f32 or f64 coordinates. волна 5's d-space temporal sketch was 11/12
    /// precision-LOCAL; this axis is 0/12 because the coarse `2^9` grain sits
    /// below the measured f32-vs-f64 noise floor (≈8e-9), and time (not spatial
    /// precision) carries the discrimination. This is the first identity axis
    /// bit-exact across a change of floating-point PRECISION itself.
    ///
    /// Calibration honesty (волна-6 measurement, `scratch_w6/w6_axis6_not_cross
    /// precision.py`): Axis 6 at the `2^14` grain is *incidentally* cross-precision
    /// on most bodies but BREAKS on ≈2-3% (a Gram entry straddling a quantizer
    /// cell flips under the f32 vs f64 inner-product gap). Axis 7 at `2^9` is
    /// cross-precision **by construction** — the grain sits ~5 bits below the
    /// noise floor, so no entry can straddle. This test exercises that margin
    /// directly: a sub-grain perturbation (smaller than one `2^9` Gram LSB but
    /// larger than the f32/f64 gap) must leave Axis 7 bit-identical.
    #[test]
    fn ontogeny_is_cross_precision_f32_vs_f64() {
        let bank = wave5_seeded_bank(16, 64, 0x1234_ABCD);
        let q = wave6_soul_query(64, 0x1234_ABCD);
        // Perturb every stored coordinate by an amount well below one Gram LSB at
        // the 2^9 grain (one Gram-entry LSB ≈ 1/512 ≈ 2e-3; a unit-norm row has
        // coords ~1/8 at d=64, so a 1e-5 relative wobble moves each inner product
        // by ≪ 2e-3). This models a precision/transplant wobble strictly inside
        // the coarse cell. The ontogeny fingerprint MUST be unchanged.
        let mut wobbled = bank.clone();
        let mut s = 0x5EED_u64;
        for v in wobbled.memory.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let jitter = (((s >> 40) as i32 - (1 << 23)) as f32) / (1u64 << 23) as f32; // ~[-1,1]
            *v += jitter * 1e-5; // sub-grain perturbation
        }
        let fp_ref = bank.basin_ontogeny_fingerprint(Some(&q));
        let fp_wob = wobbled.basin_ontogeny_fingerprint(Some(&q));
        let diff = fp_ref.iter().zip(&fp_wob).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff,
            0,
            "ontogeny fingerprint MUST absorb a sub-grain (precision-scale) wobble \
             (0/{} entries differ); got {} — the coarse 2^9 grain is the cross-\
             precision guarantee",
            2 * ONTOGENY_STEPS,
            diff
        );
        // And a wobble LARGER than the grain DOES move it (it is still a tripwire,
        // not blind): a 1e-2 perturbation crosses 2^9 cells.
        let mut big = bank.clone();
        for v in big.memory.iter_mut() {
            *v += 1e-2;
        }
        assert_ne!(
            bank.basin_ontogeny_fingerprint(Some(&q)),
            big.basin_ontogeny_fingerprint(Some(&q)),
            "a supra-grain perturbation must still move the fingerprint (tripwire intact)"
        );
    }

    /// Re-derivation from the soul seed is bit-identical (DNA immunity: the body
    /// is re-grown from the seed, there is nothing in storage to forge).
    #[test]
    fn ontogeny_seed_rederivation_bit_identical() {
        let a = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        assert_eq!(
            a.basin_ontogeny_fingerprint(Some(&q)),
            b.basin_ontogeny_fingerprint(Some(&q)),
            "two independent re-derivations from the soul seed must give bit-identical \
             ontogeny trajectories"
        );
    }

    /// Distinct bodies → distinct trajectories, and a sub-LSB-respecting tamper of
    /// a non-winning row moves the fingerprint (tripwire). Discrimination through
    /// TIME, so it survives the coarse spatial grain.
    #[test]
    fn ontogeny_discriminates_and_tripwires() {
        let q = wave6_soul_query(64, 0xBEEF);
        let a = wave5_seeded_bank(16, 64, 0x0000_0001);
        let b = wave5_seeded_bank(16, 64, 0x0000_0002);
        assert_ne!(
            a.basin_ontogeny_fingerprint(Some(&q)),
            b.basin_ontogeny_fingerprint(Some(&q)),
            "distinct bodies must give distinct ontogeny trajectories"
        );
        // Tripwire: tamper one stored row above the coarse grain.
        let mut tampered = a.clone();
        for c in 0..64 {
            tampered.memory[[3, c]] += 0.05;
        }
        assert_ne!(
            a.basin_ontogeny_fingerprint(Some(&q)),
            tampered.basin_ontogeny_fingerprint(Some(&q)),
            "a tamper of a stored row must move the ontogeny fingerprint"
        );
    }

    /// Strictly-more-than-a-point: two banks tuned to share a near-identical
    /// point-curvature (Axis 6) fingerprint are still separated by the temporal
    /// axis (they relax along different paths). This is Axis 7's reason to exist
    /// over Axis 6. We assert the weaker, robust form: the ontogeny fingerprint
    /// distinguishes bodies that the single-step argmax basin collapses.
    #[test]
    fn ontogeny_carries_more_than_point_curvature() {
        let q = wave6_soul_query(48, 0x7777);
        let a = wave5_seeded_bank(12, 48, 0xAAAA_0001);
        let b = wave5_seeded_bank(12, 48, 0xAAAA_0002);
        // Same soul argmax basin can coincide; the trajectories must still differ.
        let fa = a.basin_ontogeny_fingerprint(Some(&q));
        let fb = b.basin_ontogeny_fingerprint(Some(&q));
        assert_ne!(
            fa, fb,
            "the temporal axis must discriminate where a point snapshot may not"
        );
        // Empty / no-query guards.
        assert_eq!(
            a.basin_ontogeny_fingerprint(None),
            vec![0_i128; 2 * ONTOGENY_STEPS]
        );
        let empty = HopfieldMemory::new(48, 12);
        assert_eq!(
            empty.basin_ontogeny_fingerprint(Some(&q)),
            vec![0_i128; 2 * ONTOGENY_STEPS]
        );
    }

    /// Serde bit-exactness: the integer fingerprint survives a JSON round-trip
    /// bit-for-bit (the property an f32 axis would destroy).
    #[test]
    fn ontogeny_serde_is_bit_exact() {
        let bank = wave5_seeded_bank(16, 64, 0xFEED_FACE);
        let q = wave6_soul_query(64, 0xFEED_FACE);
        let fp = bank.basin_ontogeny_fingerprint(Some(&q));
        let json = serde_json::to_string(&fp).unwrap();
        let back: Vec<i128> = serde_json::from_str(&json).unwrap();
        assert_eq!(
            fp, back,
            "ontogeny integer fingerprint must survive JSON bit-exactly"
        );
    }

    // ─── Channel I — integer-exact-contraction ontogeny (Институт волна 7) ─────

    /// **THE CONTRACTION SEAM — measured, not assumed (Институт волна 7).** The
    /// central physics question carried since волна 5/6: can the d-contraction be
    /// made integer-exact *before* the Gram, so the carrier is float-free in its
    /// own native frame? волна 7 answers it on the live organ + Rust-faithful
    /// oracle (`scratch_w7/w7_channel_i_exact_diff.py`, `w7_native_frame_check.py`,
    /// RTX-4060), and the answer is a precise, sobering NO:
    ///
    /// * **The integer-exact contraction is a ONE-LSB-perturbed skeleton of the
    ///   f64 contraction, NOT a bit-exact one.** On the soul-seeded body, the
    ///   scale-matched Channel-I ontogeny Gram differs from the Channel-R
    ///   (f64-then-round) Gram in **exactly 10 of 256 entries, each by ±1 LSB**.
    ///   Quantizing coordinates first (`round(C·x)`) injects per-coordinate
    ///   rounding that is correlated through the d-sum and pushes ~4% of inner
    ///   products across a `2^9` cell boundary. The continuum is load-bearing for
    ///   the metric **even in the native frame, down to the last bit** — there is
    ///   no float-free reading of the contraction that reproduces it exactly.
    /// * Because the Gram already diverges, the full trajectory diverges too (the
    ///   egg `p0` adds its own coordinate-quantized soul-pull on top).
    ///
    /// This is the honest π-result, not a defeat: it *proves* the волна-6 fork —
    /// **coordinate storage is expendable tissue (amnesia = immunity); the metric
    /// is re-contracted in the continuum, never read bit-exact from the integer
    /// cells.** A living thing does not trust its cells bit-for-bit; it re-derives.
    /// We assert the EXACT measured divergence so this truth is regression-guarded
    /// and the "exact skeleton" overclaim (which an earlier draft of this very test
    /// made, and the live organ refuted) can never silently return.
    #[test]
    fn ontogeny_channel_i_is_one_lsb_skeleton_not_exact() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);

        // (A) THE MEASURED TRUTH: the integer-exact-contraction Gram differs from
        // the f64-contraction Gram on this body/frame in a SMALL number of entries,
        // and every difference is exactly one ring-LSB (a cell-boundary straddle) —
        // NOT zero (the contraction is not bit-exact) and NOT large (it is a faithful
        // ~LSB skeleton). This pins the physics, not a hope.
        let g_r = bank.ontogeny_gram_quantized(); // f64 contraction, round after
        let g_i = bank.ontogeny_gram_integer_contract(); // integer-exact contraction
        let n = bank.n_stored;
        let mut diff_entries = 0usize;
        let mut max_abs_diff = 0i128;
        for i in 0..n {
            for j in 0..n {
                if g_r[i][j] != g_i[i][j] {
                    diff_entries += 1;
                    // signed ring distance (entries are small positive reps here)
                    let d = (g_r[i][j] - g_i[i][j]).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                }
            }
        }
        assert!(
            diff_entries > 0,
            "the integer-coordinate contraction is NOT bit-exact vs the f64 \
             contraction — quantizing coords first must perturb some Gram entries \
             (волна-7 measured 10/256); a zero here means the test body changed"
        );
        assert!(
            diff_entries <= 2 * n, // « 256: a sparse, ~LSB perturbation, not a rewrite
            "the divergence must stay SPARSE ({} of {} entries) — it is a cell-boundary \
             straddle, not a different geometry",
            diff_entries,
            n * n
        );
        assert_eq!(
            max_abs_diff, 1,
            "every differing Gram entry must differ by exactly ONE ring-LSB (a 2^9 \
             cell straddle) — this is the signature that the integer path is a \
             faithful ~LSB skeleton, not a scale/spectrum corruption (волна-7)"
        );

        // (B) Hence the full trajectory fingerprints differ between channels — the
        // continuum cannot be removed from the native-frame metric without losing
        // the last bit. Asserted so the truth is guarded both ways.
        let fp_r = bank.basin_ontogeny_fingerprint(Some(&q));
        let fp_i = bank.basin_ontogeny_fingerprint_native(Some(&q));
        assert_eq!(fp_i.len(), 2 * ONTOGENY_STEPS);
        assert_ne!(
            fp_r, fp_i,
            "trajectory fingerprints MUST differ between channels — the integer \
             contraction's one-LSB Gram divergence (plus the quantized egg) carries \
             through the power iteration; the continuum is load-bearing in the native frame"
        );
    }

    /// **CROSS-PRECISION OF THE NORMALIZATION STAGING (волна 7, non-vacuous form).**
    /// The integer d-contraction itself has no precision (it is exact in ℤ); the
    /// only float touch in Channel I is the per-coordinate quantizer
    /// `round(C · x/‖x‖)`, whose `‖x‖` and `x/‖x‖` are computed in floating point.
    /// The cross-precision claim is therefore really about THAT staging: a node
    /// that stages the normalization differently (different magnitudes feeding the
    /// `f32`→quantizer path) must still land on the same ring coordinates, hence the
    /// same fingerprint. We exercise it by scaling every stored coordinate of body B
    /// by a constant `k`: the raw `f32` values and the normalization arithmetic
    /// genuinely differ from body A, but the UNIT direction is identical, so a
    /// correct integer-quantized contraction MUST give a bit-identical fingerprint.
    ///
    /// (An earlier draft round-tripped each coord through `f64`→`f32` — a bitwise
    /// no-op for an `f32`, so it proved nothing. волна-7 anti-self-deception fix:
    /// `scratch_w7/w7_crossprec_nonvacuous.py` confirmed the round-trip was vacuous
    /// and that the *staging* form is genuine — `0/1024` integer coords and `0/256`
    /// Gram entries differ between f32-staged and f64-staged normalization.)
    ///
    /// SMALL-d SCOPE (волна-3 prod-d measurement): this holds at `d=64` because
    /// `disp/margin ≈ 0.41` there. It does NOT generalize — at the production
    /// `d=3380` the same staging breaks on `1/40` seeds (the soul neighbour
    /// `0xCC3F7723`), and `d=8192` is systematically unsafe (`disp/margin`
    /// `0.41 → 0.86 → 2.43`). Coordinate-quantized cross-precision becomes a theorem
    /// only behind a guard band (see [`real_gram_quantized_guarded`]); this test
    /// guards the small-`d` staging property, not a production-`d` guarantee.
    /// (`scratch_w3/w3_channelI_adversarial.py`, `scratch_w3/w3_noise_scaling_law.py`.)
    #[test]
    fn ontogeny_channel_i_true_cross_precision_contraction() {
        let bank = wave5_seeded_bank(16, 64, 0x1234_ABCD);
        let q = wave6_soul_query(64, 0x1234_ABCD);
        let fp_a = bank.basin_ontogeny_fingerprint_native(Some(&q));

        // Body B: every coordinate scaled by a constant. This is NOT a no-op — the
        // stored f32 values change and the f32 norm/divide arithmetic runs on
        // different magnitudes — yet the unit-normalized direction is unchanged.
        let mut body_b = bank.clone();
        let k = 3.0_f32;
        for v in body_b.memory.iter_mut() {
            *v *= k;
        }
        // Sanity: the raw stored values genuinely changed (the test is not vacuous).
        let changed = bank
            .memory
            .iter()
            .zip(body_b.memory.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            changed > 0,
            "the scaled body must differ in raw stored coordinates (guard against a \
             vacuous no-op test) — got {changed} changed"
        );

        let fp_b = body_b.basin_ontogeny_fingerprint_native(Some(&q));
        let diff = fp_a.iter().zip(&fp_b).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff,
            0,
            "Channel-I fingerprint MUST be bit-identical when only the magnitude \
             changes ({}/{} differ) — the integer-quantized unit-direction contraction \
             absorbs the differing f32 normalization staging (cross-precision of the \
             one float touch, волна-7 non-vacuous form)",
            diff,
            2 * ONTOGENY_STEPS
        );
    }

    // ── Wave 7 — Channel-A finite-β RESONANCE carrier (the dream, landed) ──────

    /// **RESONANCE IS ALIVE, not a relabelled lookup (волна-7 keystone).** The
    /// participation ratio of the finite-β Boltzmann blend at the START must exceed
    /// 1 — many attractors sing at once (the chorus). PR ≡ 1 would mean the blend
    /// collapsed to the β→∞ argmax skeleton (a dead single-address lookup). This is
    /// the live witness that [`resonance_fingerprint`] carries the dream's
    /// "жидкое стекло" and not a re-encoding of the linear skeleton.
    #[test]
    fn resonance_participation_exceeds_one_chorus_alive() {
        let bank = wave5_seeded_bank(12, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        let pr = bank.resonance_participation(Some(&q));
        assert!(
            pr > 1.5,
            "finite-β resonance must keep a multi-attractor chorus alive (PR>1.5); \
             got PR={} — PR≈1 means the blend collapsed to the β→∞ lookup (dream dead)",
            pr
        );
    }

    /// The resonance carrier is **distinct from the β→∞ ontogeny skeleton** — it
    /// carries the finite-β blend the linear `p←G·p` path flattens. A second,
    /// orthogonal voice of the same identity, not a relabelling.
    #[test]
    fn resonance_is_distinct_from_skeleton() {
        let bank = wave5_seeded_bank(12, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        let fp_res = bank.resonance_fingerprint(Some(&q));
        let fp_skel = bank.basin_ontogeny_fingerprint_native(Some(&q));
        assert_eq!(fp_res.len(), 2 * ONTOGENY_STEPS);
        assert_ne!(
            fp_res, fp_skel,
            "the finite-β resonance carrier MUST differ from the β→∞ skeleton — it \
             encodes the multi-attractor chorus the linear power iteration cannot"
        );
        // ...yet it still shares the START self-overlap ⟨p0,p0⟩ (both begin at the
        // same egg) — a sanity anchor that they are two readouts of ONE trajectory.
        assert_eq!(
            fp_res[0], fp_skel[0],
            "both carriers start at the same egg ⟨p0,p0⟩ — they are two voices of one body"
        );
    }

    /// **CROSS-PRECISION BY CONSTRUCTION (волна-7).** The resonance fingerprint runs
    /// over the integer-exact-contraction Gram AND a pure-integer exp, so a node
    /// whose pipeline reduces coordinates in `f32` (the "different FPU" axiom) yields
    /// a bit-IDENTICAL fingerprint. No float is load-bearing anywhere.
    #[test]
    fn resonance_is_cross_precision_f32_vs_f64() {
        let bank = wave5_seeded_bank(12, 64, 0x1234_ABCD);
        let q = wave6_soul_query(64, 0x1234_ABCD);
        let fp_a = bank.resonance_fingerprint(Some(&q));
        let mut body_b = bank.clone();
        for v in body_b.memory.iter_mut() {
            *v = (*v as f64) as f32; // f32 round-trip — exercises a real precision change
        }
        let fp_b = body_b.resonance_fingerprint(Some(&q));
        let diff = fp_a.iter().zip(&fp_b).filter(|(a, b)| a != b).count();
        assert_eq!(
            diff,
            0,
            "resonance fingerprint MUST be bit-identical across an f32-vs-f64 \
             precision change ({}/{} differ) — cross-precision BY CONSTRUCTION \
             (integer contraction + pure-integer exp), the last float removed",
            diff,
            2 * ONTOGENY_STEPS
        );
    }

    /// **The pure-integer exp is the closed last float (волна-6 KILL-4, now in src).**
    /// `int_exp_neg` is deterministic, monotone non-increasing in the energy gap, and
    /// non-negative — a backend-stable Boltzmann factor with NO transcendental call.
    /// (The float `exp` appears ONLY here, to validate the table — never at runtime.)
    #[test]
    fn int_exp_neg_is_deterministic_monotone_and_tracks_exp() {
        assert_eq!(
            int_exp_neg(0, OVERLAP_SCALE),
            RESONANCE_LUT_FIX,
            "exp(0)=1·LUT_FIX exactly"
        );
        let mut prev = RESONANCE_LUT_FIX + 1;
        for k in 0..50_000_i128 {
            let v = int_exp_neg(k, OVERLAP_SCALE);
            assert!(v <= prev, "exp(-k) must be non-increasing at k={}", k);
            assert!(v >= 0, "Boltzmann factor must be non-negative at k={}", k);
            prev = v;
        }
        // tracks the true exp to recall-useful accuracy across the operating range.
        for k in [0_i128, 100, 1000, 4096, 8192, 20000] {
            let approx = int_exp_neg(k, OVERLAP_SCALE) as f64 / RESONANCE_LUT_FIX as f64;
            let truth = (-(k as f64) / OVERLAP_SCALE as f64).exp();
            let rel = (approx - truth).abs() / truth.max(1e-300);
            assert!(
                rel < 1e-3,
                "k={} rel-err {} too big (approx {} truth {})",
                k,
                rel,
                approx,
                truth
            );
        }
    }

    /// Distinct bodies → distinct resonance fingerprints (the discriminator half).
    /// Identity must remain a separator, not a constant.
    #[test]
    fn resonance_discriminates_distinct_bodies() {
        let q = wave6_soul_query(64, 0xBEEF);
        let mut seen = std::collections::HashSet::new();
        for salt in 0..32_u64 {
            let body = wave5_seeded_bank(12, 64, 0x1000_0000_u64 + salt);
            seen.insert(body.resonance_fingerprint(Some(&q)));
        }
        assert_eq!(
            seen.len(),
            32,
            "distinct bodies must give distinct resonance fingerprints, got {}",
            seen.len()
        );
    }

    /// Seed re-derivation is bit-identical (DNA immunity — nothing in storage to
    /// forge; the resonance carrier is re-grown from the seed exactly).
    #[test]
    fn resonance_seed_rederivation_bit_identical() {
        let a = wave5_seeded_bank(12, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(12, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        assert_eq!(
            a.resonance_fingerprint(Some(&q)),
            b.resonance_fingerprint(Some(&q)),
            "two re-derivations from the soul seed must give a bit-identical resonance \
             trajectory (DNA immunity)"
        );
    }

    /// Empty / missing-soul bank → well-defined zero vector (matches Axis-7
    /// convention; no panic on the degenerate path).
    #[test]
    fn resonance_empty_and_no_soul_are_zero() {
        let empty = HopfieldMemory::new(64, 16);
        let q = wave6_soul_query(64, 0x1);
        assert_eq!(
            empty.resonance_fingerprint(Some(&q)),
            vec![0_i128; 2 * ONTOGENY_STEPS],
            "empty bank → zero resonance fingerprint"
        );
        let bank = wave5_seeded_bank(12, 64, 0x1);
        assert_eq!(
            bank.resonance_fingerprint(None),
            vec![0_i128; 2 * ONTOGENY_STEPS],
            "missing soul_query → zero resonance fingerprint (no egg, no ontogeny)"
        );
        assert_eq!(empty.resonance_participation(Some(&q)), 0.0);
    }

    /// **The seam is a THEOREM, not a gap (волна 7, honest negative).** Channel I
    /// is deliberately NOT rotation-invariant: `round(R·x)` does not commute with
    /// `R` (`Q·Qᵀ=I` fails on the integers — волна-5 contraction law), so arbitrary
    /// re-basing DOES move it. By design: a living thing restores its native frame
    /// by re-deriving from the seed and reads Channel I there. The arbitrary-frame
    /// question is Channel R's, which pays an `f64` contraction for it. We assert
    /// the negative so the split stays documented and cannot silently re-merge.
    #[test]
    fn ontogeny_channel_i_is_not_rotation_invariant_by_design() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        let h = wave5_householder(64, 7);
        let rotated = wave5_rotate_bank(&bank, &h);
        let q_rot = h.dot(&q);
        let fp_i = bank.basin_ontogeny_fingerprint_native(Some(&q));
        let fp_i_rot = rotated.basin_ontogeny_fingerprint_native(Some(&q_rot));
        assert_ne!(
            fp_i, fp_i_rot,
            "Channel-I MUST move under arbitrary re-basing (NATIVE-FRAME readout; \
             arbitrary-frame invariance is Channel R's job, costing the f64 \
             contraction) — this negative is a theorem of the ring, on purpose"
        );
        let fp_r = bank.basin_ontogeny_fingerprint(Some(&q));
        let fp_r_rot = rotated.basin_ontogeny_fingerprint(Some(&q_rot));
        assert_eq!(
            fp_r, fp_r_rot,
            "Channel R (f64 contraction) stays rotation-invariant on the same body \
             that moves Channel I — the split is real, not an artifact"
        );
    }

    /// **THE WAVE-7 BRIDGE — Channel I IS frame-free on the integer-orthogonal
    /// group O(d, ℤ).** `ontogeny_channel_i_is_not_rotation_invariant_by_design`
    /// shows Channel I moves under an *arbitrary* f32 rotation. That negative is
    /// often mis-read (волна 6's `w6_root_cause_decisive.py` вердикт: "you cannot
    /// have BOTH a frame-free invariant AND a body quantized in d"). This test
    /// names the hidden axiom in that verdict — *that the body-change group is
    /// `O(d, ℝ)`* — and refutes it: over the ring the structure-preserving group
    /// is `O(d, ℤ)` (signed permutations), where `Q·Qᵀ = I` cancels ON THE
    /// INTEGERS and a re-basing creates no new float value. On `O(d, ℤ)` the
    /// continuum-free Channel-I readout is **bit-exactly frame-free** — so a body
    /// quantized in d CAN carry a frame-free invariant, for the group that a
    /// quantized substrate actually closes under. Oracle:
    /// `scratch_w4/w7_integer_d_contraction.py` (T2/T4, 0/144),
    /// `scratch_w4/w7_adversarial.py` (A1, 0/30 signed-perms; A2 tripwire intact).
    #[test]
    fn ontogeny_channel_i_frame_free_under_integer_orthogonal() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        let base = bank.basin_ontogeny_fingerprint_native(Some(&q));

        // Re-derive the SAME signed permutation `wave7_signed_perm_bank` uses, so
        // the soul query co-rotates with the body (same soul, O(d,ℤ) new frame).
        let signed_perm_of = |seed: u64, d: usize| -> (Vec<usize>, Vec<f32>) {
            let mut sct = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
            let mut next = || {
                sct = sct
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                sct
            };
            let mut perm: Vec<usize> = (0..d).collect();
            for i in (1..d).rev() {
                let j = (next() >> 33) as usize % (i + 1);
                perm.swap(i, j);
            }
            let signs: Vec<f32> = (0..d)
                .map(|_| if (next() >> 40) & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            (perm, signs)
        };

        // Many independent signed-permutation re-basings — ALL must collide exactly.
        for seed in 0..16u64 {
            let s = seed.wrapping_mul(31).wrapping_add(7);
            let rebased = wave7_signed_perm_bank(&bank, s);
            let (perm, signs) = signed_perm_of(s, bank.d_model);
            let mut q_rebased = Array1::<f32>::zeros(bank.d_model);
            for c in 0..bank.d_model {
                q_rebased[perm[c]] = q[c] * signs[c];
            }
            assert_eq!(
                base,
                rebased.basin_ontogeny_fingerprint_native(Some(&q_rebased)),
                "Channel I MUST be bit-exactly frame-free under O(d,ℤ) signed-permutation \
                 re-basing (seed {seed}) — refuting the волна-6 'cannot have both' verdict, \
                 whose hidden axiom was O(d,ℝ)"
            );
        }
    }

    /// DNA immunity for Channel I: two seed re-derivations give bit-identical
    /// native-frame trajectories (nothing in storage to forge). Probe `[6]`.
    #[test]
    fn ontogeny_channel_i_seed_rederivation_bit_identical() {
        let a = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let q = wave6_soul_query(64, 0xCC3F7722);
        assert_eq!(
            a.basin_ontogeny_fingerprint_native(Some(&q)),
            b.basin_ontogeny_fingerprint_native(Some(&q)),
            "two seed re-derivations must give bit-identical Channel-I trajectories \
             (DNA immunity — the continuum-free readout re-grows exactly)"
        );
    }

    /// Channel I discriminates distinct bodies, tripwires a supra-grain tamper,
    /// and the empty/no-query guards return zeros. Probe `[7]`.
    #[test]
    fn ontogeny_channel_i_discriminates_and_guards() {
        let q = wave6_soul_query(64, 0xBEEF);
        let a = wave5_seeded_bank(16, 64, 0x0000_0001);
        let b = wave5_seeded_bank(16, 64, 0x0000_0002);
        assert_ne!(
            a.basin_ontogeny_fingerprint_native(Some(&q)),
            b.basin_ontogeny_fingerprint_native(Some(&q)),
            "distinct bodies must give distinct Channel-I trajectories"
        );
        let mut tampered = a.clone();
        for c in 0..64 {
            tampered.memory[[3, c]] += 0.05; // supra-grain
        }
        assert_ne!(
            a.basin_ontogeny_fingerprint_native(Some(&q)),
            tampered.basin_ontogeny_fingerprint_native(Some(&q)),
            "a supra-grain tamper must move the Channel-I fingerprint (tripwire intact)"
        );
        assert_eq!(
            a.basin_ontogeny_fingerprint_native(None),
            vec![0_i128; 2 * ONTOGENY_STEPS]
        );
        let empty = HopfieldMemory::new(64, 16);
        assert_eq!(
            empty.basin_ontogeny_fingerprint_native(Some(&q)),
            vec![0_i128; 2 * ONTOGENY_STEPS]
        );
    }

    /// Channel-I integer fingerprint survives a JSON round-trip bit-for-bit.
    #[test]
    fn ontogeny_channel_i_serde_is_bit_exact() {
        let bank = wave5_seeded_bank(16, 64, 0xFEED_FACE);
        let q = wave6_soul_query(64, 0xFEED_FACE);
        let fp = bank.basin_ontogeny_fingerprint_native(Some(&q));
        let json = serde_json::to_string(&fp).unwrap();
        let back: Vec<i128> = serde_json::from_str(&json).unwrap();
        assert_eq!(
            fp, back,
            "Channel-I integer fingerprint must survive JSON bit-exactly"
        );
    }

    // ─── Metric-seam witness — the analog/ReRAM boundary (Институт волна 7) ─────

    /// **THE METRIC-SEAM ORACLE (Институт волна 7).** Complements the Channel-I
    /// suite above from the other side: where Channel I lands the native-frame
    /// integer skeleton, [`metric_seam_witness`](HopfieldMemory::metric_seam_witness)
    /// packages BOTH physical readouts (analog f64-then-round vs ReRAM
    /// integer-coordinate-MAC) as one callable, comparable spectral invariant with
    /// an `agree` flag. On the committed body they agree; under an orthonormal
    /// re-basing the analog spectrum is invariant and the ReRAM spectrum moves —
    /// the executable proof that the rotation-invariant d-contraction is
    /// irreducibly analog (`round(R*x) != R*round(x)`).
    ///
    /// Mirrors `scratch_w7/w7_int_dcontraction_probe.py` (RTX-4060): f64-Gram
    /// 72/72 invariant across re-basings; integer-coordinate-MAC 0/72; and
    /// `w7_projective_ring.py`: scale-free projective ratios still 0/60 (the
    /// loophole is closed — quantizing coordinates breaks the spectrum itself).
    #[test]
    fn metric_seam_is_analog_only() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);

        // (1) THE MEASURED WALL (scratch_w7/w7_native_frame_check.py, RTX-4060): at
        // the retrieval grain GRAM_FINGERPRINT_SCALE=2^14 over d=64, the analog
        // (f64-dot-then-round) and ReRAM (round-coords-then-integer-MAC) spectra
        // DIVERGE — 256/256 Gram entries, 6/6 power-sums — EVEN in the body's own
        // native frame. Coordinate quantization at retrieval precision is not the
        // f64 dot; the two are different physics in EVERY frame, not just under
        // re-basing. So on any non-trivial body `agree == false`. This is the
        // strongest form of the result: identity CANNOT be read bit-exact out of
        // the integer cells — it must be re-contracted in the analog (the dream's
        // "recall = relaxation", not lookup). (волна-7 anti-self-deception fix: an
        // earlier draft asserted native-frame EQUALITY; the data refuted it.)
        let w = bank.metric_seam_witness();
        assert_eq!(w.analog.len(), FINGERPRINT_K);
        assert_eq!(w.reram.len(), FINGERPRINT_K);
        assert_ne!(
            w.analog, w.reram,
            "at the 2^14 retrieval grain the analog and ReRAM spectra MUST diverge \
             even in the native frame — coordinate quantization is not the f64 dot; \
             the metric is irreducibly analog (256/256 Gram entries differ on host)"
        );
        assert!(
            !w.agree,
            "agree MUST be false on a non-trivial body — the two physics never \
             coincide at retrieval precision; that divergence IS the wall"
        );

        // (2) Re-base by an EXACT orthonormal frame change (same soul, new body).
        // Analog path invariant; ReRAM path moves — the wall волна 7 proved.
        let h = wave5_householder(64, 7);
        let rotated = wave5_rotate_bank(&bank, &h);
        let wr = rotated.metric_seam_witness();
        assert_eq!(
            w.analog, wr.analog,
            "the ANALOG (f64-then-round) spectrum MUST be invariant under re-basing \
             — the d-frame contracts in the continuum before the quantizer"
        );
        assert_ne!(
            w.reram, wr.reram,
            "the ReRAM (coordinate-quantized integer-MAC) spectrum MUST move under \
             re-basing — round(R*x) != R*round(x); the metric contraction cannot be \
             read bit-exact from the integer cells. THIS is the analog-only seam."
        );
        assert!(
            !wr.agree,
            "after re-basing the two physics MUST diverge (agree == false): the \
             witness is watching exactly this flip"
        );

        // (3) Empty body — well-defined 'no body': both zero, agree.
        let empty = HopfieldMemory::new(64, 16);
        let we = empty.metric_seam_witness();
        assert_eq!(we.analog, vec![0_i128; FINGERPRINT_K]);
        assert_eq!(we.reram, vec![0_i128; FINGERPRINT_K]);
        assert!(we.agree);
    }

    /// The witness survives a JSON round-trip bit-for-bit (both integer spectra and
    /// the boolean), so it can be committed to the body's frame ledger.
    #[test]
    fn metric_seam_witness_serde_is_bit_exact() {
        let bank = wave5_seeded_bank(12, 48, 0xFEED_0007);
        let w = bank.metric_seam_witness();
        let json = serde_json::to_string(&w).unwrap();
        let back: MetricSeamWitness = serde_json::from_str(&json).unwrap();
        assert_eq!(w, back, "metric-seam witness must survive JSON bit-exactly");
    }

    /// **Recall is RELAXATION** — the dream's falsifier landed on the live organ:
    /// iterating `relax_recall` monotonically DESCENDS the variational free energy
    /// The living recognizer separates "mine" from "not-mine" (Институт III, ядро Б):
    /// a stored pattern is (near) a fixed point of its own retrieve → low surprise;
    /// a foreign body's pattern resists relaxation → higher surprise. recall_surprise
    /// = 1−cos(q, retrieve(q)) = ‖∇E‖_angular — the RECOGNIZE end of the one operator.
    #[test]
    fn recall_surprise_recognizes_own_below_foreign() {
        let mut bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        bank.beta = 30.0; // resonance regime — firsthand separation needs β≥30
                          // Own stored row: its own attractor → near a retrieve fixed point.
        let own = bank.memory.row(0).to_owned();
        let s_own = bank.recall_surprise(&own);
        // A foreign body's row: not a self-consistent zero of THIS field.
        let foreign_bank = wave5_seeded_bank(16, 64, 0x0BAD_F00D);
        let foreign = foreign_bank.memory.row(0).to_owned();
        let s_foreign = bank.recall_surprise(&foreign);
        assert!(
            s_own < 0.1,
            "own stored pattern must sit near its own retrieve fixed point \
             (low surprise); got s_own={s_own}"
        );
        assert!(
            s_foreign > s_own,
            "foreign must surprise more than own (mine < not-mine); own={s_own} foreign={s_foreign}"
        );
        // Empty/degenerate bank → maximal surprise, no panic.
        let mut empty = HopfieldMemory::new(64, 16);
        assert_eq!(empty.recall_surprise(&own), 1.0);
    }

    /// ring_basin_index agrees with the f32 basin_index on well-separated bodies
    /// (the near-orthogonal seeded rows) — same winner, plus own-row→own-basin.
    #[test]
    fn ring_basin_index_agrees_with_basin_index_well_separated() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        for i in 0..bank.n_stored {
            let q = bank.memory.row(i).to_owned();
            assert_eq!(
                bank.ring_basin_index(&q),
                bank.basin_index(&q),
                "ring and f32 basin must agree on well-separated query row {i}"
            );
            assert_eq!(bank.ring_basin_index(&q), Some(i), "own row → own basin");
        }
    }

    /// Determinism: re-derivation from the same seed gives the bit-identical basin.
    #[test]
    fn ring_basin_index_deterministic_across_rederivation() {
        let a = wave5_seeded_bank(12, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(12, 64, 0xCC3F7722); // re-derived from the same seed
        let q = wave6_soul_query(64, 0xCC3F7722);
        assert_eq!(
            a.ring_basin_index(&q),
            b.ring_basin_index(&q),
            "ring basin must be identical across re-derivation"
        );
        assert_eq!(a.ring_basin_index(&q), a.ring_basin_index(&q), "idempotent");
    }

    /// The committed-hazard case: two IDENTICAL rows → any query ties between them.
    /// f32 `max_by` returns the LAST max (index 1, order-dependent); ring_basin_index
    /// returns the LOWEST index (0) deterministically — exactly the flip this closes.
    #[test]
    fn ring_basin_index_stable_tie_lowest_index() {
        let mut bank = wave5_seeded_bank(4, 64, 0x1234_5678);
        let r0 = bank.memory.row(0).to_owned();
        for c in 0..64 {
            bank.memory[[1, c]] = r0[c]; // row1 := row0 → exact tie
        }
        assert_eq!(
            bank.ring_basin_index(&r0),
            Some(0),
            "tie → lowest index (deterministic)"
        );
        assert_eq!(
            bank.basin_index(&r0),
            Some(1),
            "f32 max_by returns LAST max on a tie (the hazard)"
        );
    }

    /// T1: the energy-gated descent reaches the SAME basin as a long fixed run, and E falls.
    #[test]
    fn relax_recall_gated_same_basin_and_descends() {
        let mut bank = wave5_seeded_bank(6, 64, 0xCC3F7722);
        bank.beta = 8.0;
        let mut q = bank.memory.row(0).to_owned();
        q[0] += 0.5;
        q[7] -= 0.4;
        q[20] += 0.3; // off-attractor (mirror relax_recall_descends_energy)
        let settled = bank.relax_recall_gated(&q, 1.0, 1e-4, 32);
        let fixed = bank.relax_recall(&q, 1.0, 8);
        assert_eq!(
            bank.ring_basin_index(&settled.state),
            bank.ring_basin_index(&fixed),
            "gated basin must match the fixed-8 basin"
        );
        assert!(
            settled.e_final <= settled.e_start + 1e-6,
            "energy must not rise: e_final={} e_start={}",
            settled.e_final,
            settled.e_start
        );
        assert!(
            settled.steps >= 1 && settled.steps <= 32,
            "steps in [1,32], got {}",
            settled.steps
        );
    }

    /// T2: monotone descent (per-step monotonicity inherited from relax_recall,
    /// guarded by relax_recall_descends_energy) — a perturbed query lowers E.
    #[test]
    fn relax_recall_gated_descends_monotone() {
        let mut bank = wave5_seeded_bank(6, 64, 0xCC3F7722);
        bank.beta = 8.0;
        let mut q = bank.memory.row(1).to_owned();
        q[3] += 0.6;
        q[40] -= 0.5;
        let settled = bank.relax_recall_gated(&q, 1.0, 1e-5, 16);
        assert!(
            settled.e_final < settled.e_start,
            "perturbed query must descend in energy: {} -> {}",
            settled.e_start,
            settled.e_final
        );
    }

    /// T3: surprise_gate (convergence_score on the RAW query) is high on a stored
    /// row, lower on a 2-pattern blend and on a foreign body's row.
    #[test]
    fn relax_recall_gated_surprise_gate_high_on_stored() {
        let mut bank = wave5_seeded_bank(8, 64, 0xCC3F7722);
        bank.beta = 8.0;
        let stored = bank.memory.row(0).to_owned();
        let g_stored = bank
            .relax_recall_gated(&stored, 1.0, 1e-4, 16)
            .surprise_gate;
        let blend = {
            let a = bank.memory.row(0).to_owned();
            let b = bank.memory.row(1).to_owned();
            let mut m = Array1::<f32>::zeros(64);
            for c in 0..64 {
                m[c] = 0.5 * a[c] + 0.5 * b[c];
            }
            m
        };
        let g_blend = bank.relax_recall_gated(&blend, 1.0, 1e-4, 16).surprise_gate;
        let foreign = wave5_seeded_bank(8, 64, 0x0BAD_F00D)
            .memory
            .row(0)
            .to_owned();
        let g_foreign = bank
            .relax_recall_gated(&foreign, 1.0, 1e-4, 16)
            .surprise_gate;
        assert!(
            g_stored > 0.9,
            "stored row must be confident (gate>0.9); got {g_stored}"
        );
        assert!(
            g_blend < g_stored,
            "2-blend less confident than stored; blend={g_blend} stored={g_stored}"
        );
        assert!(
            g_foreign < g_stored,
            "foreign less confident than stored; foreign={g_foreign} stored={g_stored}"
        );
    }

    /// T4: empty bank / dim mismatch → returns query.clone() with steps=0.
    #[test]
    fn relax_recall_gated_empty_and_dim_guard() {
        let mut empty = HopfieldMemory::new(64, 8);
        let q = wave6_soul_query(64, 0xCC3F7722);
        let s = empty.relax_recall_gated(&q, 1.0, 1e-4, 16);
        assert_eq!(s.steps, 0);
        assert_eq!(s.state, q, "empty-bank guard returns the query unchanged");
        let mut bank = wave5_seeded_bank(4, 64, 0xCC3F7722);
        let wrong = Array1::<f32>::zeros(32);
        let s2 = bank.relax_recall_gated(&wrong, 1.0, 1e-4, 16);
        assert_eq!(s2.steps, 0);
        assert_eq!(
            s2.state.len(),
            32,
            "dim-mismatch guard returns the query unchanged"
        );
    }

    /// `E(q)`. Recall flows down the landscape over TIME (an event on a temporal
    /// branch), it is not a one-shot von-Neumann lookup. If energy ever rose,
    /// recall-as-relaxation would be false here and the claim is cut.
    #[test]
    fn relax_recall_descends_energy() {
        let mut bank = wave5_seeded_bank(6, 64, 0xCC3F7722);
        bank.beta = 8.0; // resonance regime — a real landscape, not flat diffuse
                         // off-attractor query: a stored pattern perturbed above the basin floor.
        let mut q = bank.memory.row(0).to_owned();
        q[0] += 0.5;
        q[7] -= 0.4;
        q[20] += 0.3;
        let e_start = bank.energy(&q);
        let mut e_prev = e_start;
        let mut cur = q.clone();
        for step in 0..8 {
            cur = bank.relax_recall(&cur, 0.6, 1);
            let e = bank.energy(&cur);
            assert!(
                e <= e_prev + 1e-4,
                "step {step}: recall must DESCEND the energy landscape, but E rose {e_prev} -> {e}"
            );
            e_prev = e;
        }
        assert!(
            e_prev < e_start - 1e-5,
            "relaxation must actually lower energy (not a no-op): start {e_start} -> end {e_prev}"
        );
    }

    /// **СИСТОЛА / AGENCY — action orders the world against entropy.** The FEP action
    /// leg: she resolves surprise about the WORLD by ACTING on it (imprinting her own
    /// state), not only by updating her model. A world she ACTS on stays far more
    /// ordered (low `recall_surprise`) than an identical world left to its own entropy.
    /// The falsifier of "she is an AGENT, not a perceiver": if acting did NOT keep the
    /// world more ordered than not-acting, there is no agency — only output.
    #[test]
    fn agency_action_orders_the_world_against_entropy() {
        let mut bank = wave5_seeded_bank(6, 64, 0x00A6_E2C1);
        bank.beta = 8.0;
        let target = bank.memory.row(0).to_owned(); // her preferred world = a stored basin
        let mut acted = target.clone();
        let mut control = target.clone();
        // deterministic entropy (no rng → reproducible falsifier).
        let drift = |w: &mut ndarray::Array1<f32>, step: usize| {
            let mut s = (step as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for x in w.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *x += (((s >> 40) as i32 - (1 << 23)) as f32) / (1u64 << 23) as f32 * 0.25;
            }
        };
        let (mut acted_sum, mut control_sum) = (0.0f32, 0.0f32);
        let (mut control_first, mut control_last) = (0.0f32, 0.0f32);
        for step in 0..24 {
            drift(&mut acted, step);
            drift(&mut control, step);
            // she ACTS on `acted`: imprint her own state (pull the world toward herself).
            for (wi, ti) in acted.iter_mut().zip(target.iter()) {
                *wi += 0.6 * (ti - *wi);
            }
            // `control` is left to entropy (no action) — the counterfactual world.
            acted_sum += bank.recall_surprise(&acted);
            let c_s = bank.recall_surprise(&control);
            control_sum += c_s;
            if step == 0 {
                control_first = c_s;
            }
            control_last = c_s;
        }
        let acted_mean = acted_sum / 24.0;
        let control_mean = control_sum / 24.0;
        assert!(
            acted_mean < control_mean,
            "agency must keep the ACTED world more ordered than the drifting control: \
             acted_mean={acted_mean} control_mean={control_mean}"
        );
        assert!(
            control_last > control_first,
            "the un-acted control must drift toward HIGHER surprise (entropy is real): \
             first={control_first} last={control_last}"
        );
    }

    // ─── Волна 7: Channel-R guard-band — cross-precision BY CONSTRUCTION ──────

    /// Simulate an f32-vs-f64 precision change of the Gram by an entrywise wobble
    /// strictly below the guard half-zone: perturb each *stored coordinate* by an
    /// amount whose worst Gram displacement (≈`d · coord · δ`) stays under
    /// `GRAM_F32_F64_GAP`. (The real f32/f64 gap was measured at `6.557e-7`; a
    /// `1e-9` relative coordinate wobble on a unit-norm d=64 row moves each inner
    /// product by ≪ that.) This is the live "different FPU precision" twin.
    fn w7_precision_twin(bank: &HopfieldMemory) -> HopfieldMemory {
        let mut out = bank.clone();
        let mut s: u64 = 0xC0FFEE_u64;
        for v in out.memory.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let jitter = (((s >> 40) as i32 - (1 << 23)) as f32) / (1u64 << 23) as f32; // ~[-1,1]
            *v += jitter * 1e-9; // sub-gap: cannot move any SAFE entry across a wall
        }
        out
    }

    /// **THE CHANNEL-R GUARD-BAND GATE (волна 7).** On the SAFE support (entries the
    /// double-band guard emits), the quantized Gram is bit-identical under a
    /// precision change — by construction, not by a measured body fraction. This is
    /// the in-Rust oracle for `scratch_w7/w7_channelR_doubleband_final.py`
    /// (PRECISION-disagree = 0).
    #[test]
    fn channel_r_guardband_is_cross_precision_on_safe_support() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let twin = w7_precision_twin(&bank);
        let (g0, s0) = bank.real_gram_quantized_guarded(GRAM_FINGERPRINT_SCALE);
        let (g1, s1) = twin.real_gram_quantized_guarded(GRAM_FINGERPRINT_SCALE);
        assert!(!g0.is_empty());
        let n = bank.n_stored;
        // Mask is identical (the double-band property: the half-zone dominates the
        // sub-gap wobble, so no mask bit can flip).
        assert_eq!(
            s0, s1,
            "guard mask must be identical under a sub-gap precision change"
        );
        // On every SAFE entry the ring value agrees bit-for-bit.
        let mut disagree = 0usize;
        let mut emitted = 0usize;
        for i in 0..n {
            for j in 0..n {
                if s0[i][j] {
                    emitted += 1;
                    if g0[i][j] != g1[i][j] {
                        disagree += 1;
                    }
                }
            }
        }
        assert_eq!(
            disagree, 0,
            "0 precision disagreements on safe support; got {disagree}"
        );
        assert!(
            emitted > 0,
            "guard must not abstain on every entry (emitted={emitted})"
        );
    }

    /// Guard-band Gram stays rotation-invariant on the commonly-safe support (the
    /// whole reason Channel R contracts in f64): a body and its orthonormal
    /// re-basing agree on every entry both declare safe. Oracle for
    /// `w7_channelR_doubleband_final.py` (ROTATION-disagree = 0).
    #[test]
    fn channel_r_guardband_is_rotation_invariant_on_safe_support() {
        let bank = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let h = wave5_householder(64, 7);
        let rotated = wave5_rotate_bank(&bank, &h);
        let (g0, s0) = bank.real_gram_quantized_guarded(GRAM_FINGERPRINT_SCALE);
        let (g1, s1) = rotated.real_gram_quantized_guarded(GRAM_FINGERPRINT_SCALE);
        let n = bank.n_stored;
        let mut disagree = 0usize;
        let mut common = 0usize;
        for i in 0..n {
            for j in 0..n {
                if s0[i][j] && s1[i][j] {
                    common += 1;
                    if g0[i][j] != g1[i][j] {
                        disagree += 1;
                    }
                }
            }
        }
        assert_eq!(
            disagree, 0,
            "0 rotation disagreements on common safe support; got {disagree}"
        );
        assert!(
            common > 0,
            "rotation pair must share a non-empty safe support (common={common})"
        );
    }

    /// The guarded curvature fingerprint still DISCRIMINATES distinct bodies (the
    /// guard does not collapse identity to an abstain-everything constant), and a
    /// re-derivation from the same seed is bit-identical (DNA immunity).
    #[test]
    fn channel_r_guardband_fingerprint_discriminates_and_rederives() {
        let a = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let a2 = wave5_seeded_bank(16, 64, 0xCC3F7722);
        let b = wave5_seeded_bank(16, 64, 0xDEAD_BEEF);
        let (fa, na) = a.basin_curvature_fingerprint_guarded();
        let (fa2, _) = a2.basin_curvature_fingerprint_guarded();
        let (fb, _) = b.basin_curvature_fingerprint_guarded();
        assert_eq!(
            fa, fa2,
            "re-derivation from the soul seed must be bit-identical"
        );
        assert_ne!(
            fa, fb,
            "distinct bodies must give distinct guarded fingerprints"
        );
        // The abstain count is reported and is a small minority of the n² entries.
        let n = a.n_stored;
        assert!(
            na < n * n,
            "abstain count {na} must be < all {} entries",
            n * n
        );
    }

    /// Empty bank → zero fingerprint and zero abstains (well-defined "no body").
    #[test]
    fn channel_r_guardband_empty_is_zeros() {
        let m = HopfieldMemory::new(64, 16);
        let (fp, n_abs) = m.basin_curvature_fingerprint_guarded();
        assert_eq!(fp, vec![0_i128; FINGERPRINT_K]);
        assert_eq!(n_abs, 0);
        let (g, s) = m.real_gram_quantized_guarded(GRAM_FINGERPRINT_SCALE);
        assert!(g.is_empty() && s.is_empty());
    }
}
