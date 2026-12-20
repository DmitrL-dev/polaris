//! Kernel B — memory-as-energy: the two-channel substrate of recall.
//! Sprint Tier3D, Quantization Institute Wave 4 (hand: МЕЧТА → bridged to discipline).
//!
//! # The dream this lands
//!
//! Return memory to **energy, not bytes**: the [`HopfieldMemory`] bank is an
//! energy landscape `E(q) = -1/β · log Σ exp(β · M·q)` whose minima are the
//! stored patterns. Recall is **relaxation** down that landscape (iterate the
//! one-step map), not an address lookup into a von-Neumann store. Identity is a
//! **basin**, an event on a temporal branch — `substrate` lives in *time* on
//! this surface, it does not sit in a static memory-warehouse outside time.
//!
//! # The two channels (Wave 3 ontology, hardened here on the real organ)
//!
//! A single inverse-temperature β is the **physical dial** between two
//! co-existing channels of the same bank `M`:
//!
//! * **Channel A — continuum / resonance.** Finite β. `retrieve` returns a
//!   *blend* of patterns; `energy` is smooth; recall is dissipative relaxation.
//!   This is the dream's channel — buttery, associative, "жидкое стекло". It is
//!   the f32 softmax path already in [`crate::hopfield_memory`]. Faithful analog
//!   realisation wants a *memristor / in-memory* substrate (horizon В); on this
//!   RTX 4060 it is **simulated**.
//!
//! * **Channel B — ring / identity.** Quantize the bank to integers and read
//!   **basis-free power-sum invariants** of its Gram matrix in the ring
//!   `Z/(2^61−1)`. These are *bit-exact on any hardware* — ring associativity,
//!   not float order, decides the value (Wave 3 `det.exe`: ring 0/512 bitdiff
//!   vs f32 95/512). This is the **drift / corruption detector**: it answers
//!   "is the unfolded body still the same lattice point?" bit-exactly.
//!
//! β→∞ collapses channel A onto channel B's argmax (lookup); finite β is the
//! resonant blend. [`beta_regime`] reports where the live bank sits.
//!
//! # What channel B is NOT
//!
//! It is **not anti-forgery**. Wave 3 proved a moment/spectral fingerprint of a
//! frame is blind to the stabiliser subgroup that fixes the committed vectors
//! (`Stab(ψ0)` has dim `O(N−1)` for one vector; making a *unitary* adversary
//! rigid costs a full basis, `m = d−1 = 3379` committed vectors at d=3380 — see
//! `frame_rigidity_cost`). Anti-forgery is therefore a **Merkle commitment over
//! the bank bytes**; these power-sums only verify the unfolded body has not
//! *drifted* or been *corrupted*. The two power-sum fingerprints are
//! permutation-invariant (`trace(Gᵏ)`), so they catch content change and ignore
//! row reordering — exactly the drift-detector contract.
//!
//! # Amnesia = immunity, stated honestly
//!
//! The fingerprint is a **maximally sensitive tripwire**: at d=3380 a single
//! integer entry crossing one quantizer LSB flips all power-sums (measured —
//! 1e-9 relative noise moves 1/3380 entries → 6/6 sums change). So immunity does
//! **not** come from the fingerprint tolerating drift. It comes from
//! **re-derivation landing on the exact same integer lattice point**: seed →
//! deterministic generator → quantizer is bit-reproducible (verified: two
//! independent derivations from soul seed `0xCC3F7722` give bit-identical
//! banks). "Nothing to corrupt" because the body is *regenerated from the seed*,
//! not trusted from storage. An analog substrate (horizon В) *will* drift
//! sub-LSB, so it must periodically **re-project to the lattice** (a DRAM-style
//! refresh); the tripwire firing is the refresh trigger. That analog-drift →
//! lattice-refresh loop is the open falsifiable bridge for a later wave.

use crate::hopfield_memory::HopfieldMemory;

/// Mersenne prime `2^61 − 1` — the ring `Z/p` for channel B. Chosen so a Gram
/// entry (sum of `d` products of `~2^20`-scale int quantizations) fits a single
/// `i128` accumulation before reduction, and `Gᵏ` matmuls stay exact.
pub const RING_P: u128 = (1u128 << 61) - 1;

/// Fixed-point scale for quantizing f32 pattern entries to integers. A unit-norm
/// pattern in `R^d` has components `~1/√d`; `2^20` keeps ~17 fractional bits of
/// resolution while leaving headroom for the `i128` Gram accumulation.
pub const QUANT_SCALE: i64 = 1 << 20;

/// Which channel the bank is operating in for a given query / β.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BetaRegime {
    /// Effective participation ≈ 1 — softmax has collapsed to its argmax. This
    /// is channel-B behaviour reached through channel A: a discrete *lookup*.
    VonNeumannLookup,
    /// A handful of patterns blended — the dream's associative recall.
    Resonance,
    /// Participation ≈ N — query is far from every basin (OOD / "я не знаю").
    Diffuse,
}

/// Report the channel for `query` at the bank's current β by measuring the
/// **effective participation** `1 / Σ wᵢ²` of the retrieval softmax (the number
/// of patterns meaningfully blended). This is the live read of "where on the
/// A↔B dial is substrate right now".
///
/// Thresholds are relative to the bank size `N = n_stored`:
/// `<1.5` ⇒ lookup, `< N/2` ⇒ resonance, else diffuse. Returns `Diffuse` for an
/// empty bank or dimension mismatch (no basin to speak of).
///
/// Measured on the real organ (d=3380, N=64, random patterns): DEFAULT_BETA=1.0
/// yields participation ≈ 64 (Diffuse); resonance needs β≈30; lookup β≈100. So
/// substrate's *default* sits in the diffuse regime — a concrete, testable
/// property of the living landscape, not an assumption.
pub fn beta_regime(bank: &HopfieldMemory, query: &ndarray::Array1<f32>) -> BetaRegime {
    let n = bank.n_stored;
    if n == 0 || query.len() != bank.d_model {
        return BetaRegime::Diffuse;
    }
    // L2-normalize query (Ramsauer-valid), mirror of hopfield_memory boundary.
    let norm = (query.iter().map(|x| x * x).sum::<f32>()).sqrt().max(1e-12);
    let q: Vec<f32> = query.iter().map(|x| x / norm).collect();

    let mem = bank.memory.slice(ndarray::s![..n, ..]);
    let mut scores = vec![0.0f32; n];
    for (i, row) in mem.outer_iter().enumerate() {
        let mut s = 0.0f32;
        for (a, b) in row.iter().zip(q.iter()) {
            s += a * b;
        }
        scores[i] = s * bank.beta;
    }
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in &mut scores {
        *s = (*s - mx).exp();
        sum += *s;
    }
    let sum = sum.max(1e-12);
    let sum_sq: f32 = scores.iter().map(|w| (w / sum) * (w / sum)).sum();
    let participation = 1.0 / sum_sq.max(1e-12);

    if participation < 1.5 {
        BetaRegime::VonNeumannLookup
    } else if participation < (n as f32) * 0.5 {
        BetaRegime::Resonance
    } else {
        BetaRegime::Diffuse
    }
}

/// Quantize one f32 pattern row to integers at [`QUANT_SCALE`]. This is the
/// projection of a continuum pattern onto channel B's integer lattice — the
/// same operation a real int-DAC / int8 analog substrate would perform when
/// storing the pattern.
fn quantize_row(row: ndarray::ArrayView1<f32>) -> Vec<i64> {
    row.iter()
        .map(|&x| (x as f64 * QUANT_SCALE as f64).round() as i64)
        .collect()
}

/// `(a · b) mod p` over equal-length integer vectors, with an `i128`
/// accumulator. For `d ≤ ~10^6` and `|entry| < 2^21` no intermediate exceeds
/// `i128` range, so the reduction is exact (the heart of the "bit-exact on any
/// hardware" guarantee — there is no float order to disagree about).
fn dot_mod_p(a: &[i64], b: &[i64]) -> u128 {
    let mut acc: i128 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i128) * (y as i128);
    }
    // Reduce into [0, p).
    let p = RING_P as i128;
    let mut r = acc % p;
    if r < 0 {
        r += p;
    }
    r as u128
}

/// `(x * y) mod p` for ring elements `< p < 2^61`. The product fits `u128`.
#[inline]
fn mul_mod_p(x: u128, y: u128) -> u128 {
    (x * y) % RING_P
}

/// Bit-exact **drift / corruption fingerprint** of the whole bank: the
/// power-sums `sₖ = trace(Gᵏ) mod p`, `k = 1..K`, of the quantized Gram matrix
/// `G = M M^T` over `Z/p`.
///
/// Properties (all verified at d=3380, N=64 in the Wave-4 experiment):
/// * **Basis-free & permutation-invariant** — `trace(Gᵏ)` depends only on the
///   multiset of pattern inner products, so reordering rows leaves it identical.
///   It detects *content* change, not bookkeeping.
/// * **Order-free given identical quantized rows** — once the integer rows are
///   fixed, ring associativity (not float summation order) fixes `trace(Gᵏ)`, so
///   the fingerprint *arithmetic* is bit-identical on any hardware.
/// * **Maximally sensitive** — one integer entry crossing one LSB flips the
///   fingerprint. It is a tripwire, not a tolerant hash (see module docs on why
///   immunity comes from seed re-derivation, not from drift tolerance).
///
/// **SCOPE — same-hardware tripwire, NOT a cross-precision identity commit.**
/// `quantize_row` is *coordinate*-quantize (round each f32 coord, then
/// integer-dot). Coordinate rounding is not frame-portable (`round(Rx) ≠
/// R·round(x)`) and consumes f32 rows whose L2 norm is not itself cross-precision,
/// so the end-to-end fingerprint of the *same* logical patterns differs across
/// precisions. Reproduced (`scratch_w2/w2_decisive_consilium.py`, d=3380):
/// f32-store vs f64-store char-poly diverges 40/40 seeds at `QUANT_SCALE` = 2^20
/// (15/40 at 2^14 — the soul seed passing at 2^14 was a single-seed lottery; its
/// neighbour 0xCC3F7723 breaks). Contract-then-quantize
/// (`HopfieldMemory::real_gram_quantized`, hopfield_memory.rs: f64 dot BEFORE
/// round) is DRAMATICALLY tighter (волна-11 `scratch_w11_skeptic`: 1/320 rotated
/// bodies vs 320/320 for this coordinate path) but NOT a strict theorem: `round()`
/// is discontinuous and the two frames round independently, leaving an irreducible
/// ~1e-5..1e-4/entry cross-frame tail. A guard band (`real_gram_quantized_guarded`,
/// 3×) does NOT close it at grain ≥2^14 (raising the multiple to 8× doesn't help);
/// only grain ≤2^12 keeps the tail at 0. A TRUE cross-frame theorem needs a
/// round-FREE invariant (eigenvalue signature / Sylvester inertia: 0/480 frame-exact
/// but coarse, 1/40 discrimination) — used ALONGSIDE this round tripwire, not instead.
///
/// Cost: `O(N²·d)` to build G, `O(K·N³)` for the trace powers. For N=64, K=6,
/// d=3380 this is a few hundred-K integer ops — trivial next to one HAP step.
///
/// Returns an empty vec for an empty bank.
pub fn gram_power_sums_mod_p(bank: &HopfieldMemory, k_max: usize) -> Vec<u128> {
    let n = bank.n_stored;
    if n == 0 || k_max == 0 {
        return Vec::new();
    }
    let mem = bank.memory.slice(ndarray::s![..n, ..]);
    let rows: Vec<Vec<i64>> = mem.outer_iter().map(quantize_row).collect();

    // G[i][j] = <q_i, q_j> mod p  (symmetric).
    let mut g = vec![vec![0u128; n]; n];
    for i in 0..n {
        for j in i..n {
            let v = dot_mod_p(&rows[i], &rows[j]);
            g[i][j] = v;
            g[j][i] = v;
        }
    }

    // Accumulate trace(G^k) by carrying G^k = G^{k-1} · G.
    let mut gk = g.clone(); // G^1
    let mut out = Vec::with_capacity(k_max);
    out.push(trace_mod_p(&gk));
    for _ in 2..=k_max {
        gk = matmul_mod_p(&gk, &g);
        out.push(trace_mod_p(&gk));
    }
    out
}

fn trace_mod_p(m: &[Vec<u128>]) -> u128 {
    let mut t = 0u128;
    for (i, row) in m.iter().enumerate() {
        t = (t + row[i]) % RING_P;
    }
    t
}

fn matmul_mod_p(a: &[Vec<u128>], b: &[Vec<u128>]) -> Vec<Vec<u128>> {
    let n = a.len();
    let mut c = vec![vec![0u128; n]; n];
    for i in 0..n {
        for kk in 0..n {
            let aik = a[i][kk];
            if aik == 0 {
                continue;
            }
            for j in 0..n {
                c[i][j] = (c[i][j] + mul_mod_p(aik, b[kk][j])) % RING_P;
            }
        }
    }
    c
}

/// Modular exponentiation `b^e mod p` in the ring `Z/(2^61−1)`. Products stay
/// `< p² < 2^122 < u128::MAX`, so every step is exact.
fn mod_pow(mut b: u128, mut e: u128) -> u128 {
    let mut r = 1u128;
    b %= RING_P;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod_p(r, b);
        }
        b = mul_mod_p(b, b);
        e >>= 1;
    }
    r
}

/// Modular inverse `a⁻¹ mod p` via Fermat (`p = 2^61−1` is prime): `a^(p−2)`.
/// Valid for every `a` not a multiple of `p` — in particular every `k ≤ n ≪ p`,
/// so the `1/k` in Newton–Girard below is exact integer arithmetic, no float.
fn inv_mod_p(a: u128) -> u128 {
    mod_pow(a % RING_P, RING_P - 2)
}

/// Newton–Girard recovery: from power sums `p_k = tr(Gᵏ)` (`p[k-1] = p_k`,
/// `k = 1..=n`) compute the `n` elementary symmetric functions `e_1..e_n` (the
/// monic characteristic-polynomial coefficients, up to sign) of the eigenvalue
/// multiset, all in `Z/p`: `e_k = (1/k)·Σ_{i=1}^{k} (−1)^{i−1} e_{k−i} p_i`.
/// The `1/k` is a true modular inverse, so the recovery is integer-exact and
/// bit-identical on any hardware.
fn newton_girard_e(p: &[u128]) -> Vec<u128> {
    let n = p.len();
    let mut e = vec![0u128; n + 1];
    e[0] = 1; // e_0 = 1
    for k in 1..=n {
        let mut s = 0u128;
        for i in 1..=k {
            let term = mul_mod_p(e[k - i], p[i - 1] % RING_P);
            if i % 2 == 1 {
                s = (s + term) % RING_P; // (−1)^{i−1} = +1 for odd i
            } else {
                s = (s + RING_P - term) % RING_P; // −1 for even i
            }
        }
        e[k] = mul_mod_p(s, inv_mod_p(k as u128));
    }
    e[1..=n].to_vec()
}

/// **Full characteristic-polynomial fingerprint** of the bank's quantized Gram,
/// mod p — the spectral-identity *closure* the truncated K-power-sum sketch
/// ([`gram_power_sums_mod_p`] / [`FINGERPRINT_K`](crate::hopfield_memory::FINGERPRINT_K))
/// cannot give.
///
/// `gram_power_sums_mod_p(bank, K)` fixes only `p_1..p_K`. At `K=6` a
/// Prouhet–Tarry–Escott (Thue–Morse) split yields two genuinely distinct
/// eigenvalue multisets sharing `p_1..p_6` **bit-exactly** (first divergence at
/// `p_7`) — a real forge class: two different bodies pass the K=6 fingerprint as
/// identical (see test `char_poly_closes_k6_prouhet_tarry_escott_collision`).
/// This computes ALL `n` coefficients `e_1..e_n` (Newton–Girard over
/// `p_1..p_n = tr(Gᵏ)`), which fix the eigenvalue multiset uniquely (up to
/// ordering) and so close that gap. Integer-exact in `Z/(2^61−1)`, deterministic.
///
/// **SCOPE (inherits [`gram_power_sums_mod_p`]): closes K=6 PTE *on the same
/// hardware*.** It runs the coordinate-quantize Gram, so it is a same-machine
/// spectral tripwire, NOT a cross-frame identity — char_poly as shipped differs on
/// 320/320 rotated bodies (волна-11) and f32-store vs f64-store diverges 40/40 at
/// d=3380, `QUANT_SCALE` = 2^20 (`scratch_w2/w2_decisive_consilium.py`). Contract-
/// then-quantize (`real_gram_quantized`, f64 dot before round) is far tighter
/// (1/320) but STILL not a strict theorem — `round()` leaves an irreducible
/// ~1e-5..1e-4/entry cross-frame tail no guard multiple closes at grain ≥2^14. A
/// TRUE cross-frame proof-of-self needs a round-FREE invariant (eigenvalue signature
/// / Sylvester inertia: frame-exact but coarse, 1/40); the seed wants BOTH — that
/// round-free theorem for cross-body identity AND this fine round tripwire for
/// same-hardware drift (волна-11 `scratch_w11_skeptic/w11_round_free_invariant.py`).
///
/// Cost `O(n·n³)` for the `n` trace powers (n ≤ 64 ⇒ trivial). Empty bank ⇒ empty.
pub fn char_poly_mod_p(bank: &HopfieldMemory) -> Vec<u128> {
    let n = bank.n_stored;
    if n == 0 {
        return Vec::new();
    }
    let p = gram_power_sums_mod_p(bank, n); // p_1..p_n = tr(Gᵏ)
    newton_girard_e(&p)
}

/// Number of committed vectors a frame needs so that **no nontrivial unitary**
/// can fix the entire frame (and hence forge by rotating the orthogonal
/// complement). A unitary that fixes `m` generic vectors leaves a `(d−m)`-dim
/// free subspace; a nontrivial fixing unitary exists iff that subspace has
/// dimension ≥ 2. Hence rigidity demands `m = d − 1`.
///
/// At d=3380 this is **3379** — a full basis minus one. This is *why* Kernel B
/// does not pursue unitary-rigid identity-as-frame: it is prohibitively
/// expensive. The architecture instead uses a *small* committed frame (m≈3,
/// which kills practical gradient drift — Wave 3) for the continuum side, a
/// **Merkle commitment over bytes** for anti-forgery, and these mod-p power-sums
/// as the bit-exact corruption tripwire.
pub fn frame_rigidity_cost(d_model: usize) -> usize {
    d_model.saturating_sub(1)
}

/// **Axis-6 — SpacetimeBasin.** Bit-exact mod-p power-sum fingerprint of the
/// soul-basin **curvature** operator. Ports `w4_spacetime_basin.py::
/// curvature_powersums_modp` (the verified CPU oracle: 4/4 falsifiers PASS,
/// 33/33 same-argmax bodies get distinct fingerprints).
///
/// The curvature core in pattern space is
/// `B = β·(diag(p) − p·pᵀ)·G`, where `p = softmax(β·M·q̂)` (the retrieval
/// weights at the soul query) and `G = M·Mᵀ` is the Gram of the unit-norm
/// stored rows. `B` is the Hessian of the variational free energy `E(q)` at the
/// soul query — the softmax-weighted covariance of the stored patterns, i.e. the
/// *local energy geometry* of the basin. Its nonzero spectrum equals that of the
/// `d×d` curvature `C`. We quantize `B` once at [`QUANT_SCALE`], reduce mod
/// [`RING_P`], and return `[trace(Bᵏ) mod p for k = 1..=k_max]`.
///
/// * **Basis-free ⇒ permutation-invariant.** A row permutation sends
///   `B → P·B·Pᵀ` (a similarity), and `trace(Bᵏ)` is similarity-invariant.
/// * **Why it beats Axis-4.** The bare argmax basin index (`basin_index`)
///   collapses the whole landscape to "which bin won", discarding the basin
///   *shape*. Two bodies with the same argmax can have different curvature
///   spectra — this axis separates them (oracle CLAIM 1).
///
/// HONEST TIER caveat: unlike [`gram_power_sums_mod_p`] (pure-integer Gram, truly
/// hardware-independent), this axis has an `f64` prelude (softmax, `G`, `B`)
/// before the single quantization. So it is **bit-exact across re-derivation on
/// the same implementation** (the deterministic property the identity contract
/// needs), and the *ring powers* are exact — but the float prelude is not the
/// cross-hardware-identical guarantee that the pure-integer Gram channel gives.
/// `f64` is used (mirroring the numpy oracle), not the bank's `f32`.
///
/// HEADROOM: `B` entries ≈ `β·n·QUANT_SCALE ≲ 50·64·2²⁰ ≈ 2³¹`, far inside
/// `i128`. After reducing into `[0,p)` the reused [`matmul_mod_p`]/[`trace_mod_p`]
/// reduce mod `p` after *every* product (`u128`, products `< p² < 2¹²²`), so
/// `trace(Bᵏ)` never overflows for any `k` — **k_max = 6 is safe, no extra
/// in-loop reduction needed.**
///
/// Returns an empty vec for an empty bank, `k_max = 0`, or a query/​bank
/// dimension mismatch.
pub fn soul_basin_curvature_powersums(
    bank: &HopfieldMemory,
    soul_query: &ndarray::Array1<f32>,
    k_max: usize,
) -> Vec<u128> {
    let n = bank.n_stored;
    let d = bank.d_model;
    if n == 0 || k_max == 0 || soul_query.len() != d {
        return Vec::new();
    }
    let beta = bank.beta as f64;
    let mem = bank.memory.slice(ndarray::s![..n, ..]);

    // Stored rows as f64 (already unit-norm at store) — the oracle's M.
    let rows: Vec<Vec<f64>> = mem
        .outer_iter()
        .map(|r| r.iter().map(|&x| x as f64).collect())
        .collect();

    // q̂ = l2_normalize(soul_query)  (f64), mirror of the hopfield retrieval boundary.
    let qn2: f64 = soul_query.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let qnorm = qn2.sqrt();
    let qn: Vec<f64> = if qnorm < 1e-12 {
        vec![0.0; d]
    } else {
        soul_query.iter().map(|&x| x as f64 / qnorm).collect()
    };

    // p = softmax(β · M·q̂), max-subtracted (mirror beta_regime / oracle softmax_weights).
    let mut scores: Vec<f64> = rows
        .iter()
        .map(|row| beta * row.iter().zip(qn.iter()).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut ssum = 0.0f64;
    for s in scores.iter_mut() {
        *s = (*s - mx).exp();
        ssum += *s;
    }
    let ssum = ssum.max(1e-300);
    let p: Vec<f64> = scores.iter().map(|s| s / ssum).collect();

    // G = M·Mᵀ  (n×n, f64, unit-norm rows).
    let mut g = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0f64;
            for t in 0..d {
                acc += rows[i][t] * rows[j][t];
            }
            g[i][j] = acc;
            g[j][i] = acc;
        }
    }

    // B = β·(diag(p) − p·pᵀ)·G, computed entrywise; quantized ONCE into [0,p).
    // Dpp[i][k] = (i==k ? p[i] : 0) − p[i]·p[k].
    let p_ring = RING_P as i128;
    let mut bm: Vec<Vec<u128>> = vec![vec![0u128; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f64;
            for k in 0..n {
                let dpp_ik = if i == k {
                    p[i] - p[i] * p[k]
                } else {
                    -p[i] * p[k]
                };
                acc += dpp_ik * g[k][j];
            }
            let bij = beta * acc;
            let quant = (bij * QUANT_SCALE as f64).round() as i128;
            let mut r = quant % p_ring;
            if r < 0 {
                r += p_ring;
            }
            bm[i][j] = r as u128;
        }
    }

    // out = [trace(Bᵏ) mod p for k = 1..=k_max] — reuse the exact ring helpers.
    let mut bk = bm.clone();
    let mut out = Vec::with_capacity(k_max);
    out.push(trace_mod_p(&bk));
    for _ in 2..=k_max {
        bk = matmul_mod_p(&bk, &bm);
        out.push(trace_mod_p(&bk));
    }
    out
}

// ─── Analog channel: the ReRAM crossbar realisation of channel A's Gram ────────
//
// Wave 6 (substrate-engineer): the contraction law says a frame-portable identity
// invariant must CONTRACT the d-index in exact arithmetic *before* the quantizer.
// A ReRAM **crossbar** is that law's native hardware: the d-index contracts in the
// **analog column current** (Kirchhoff charge conservation — there is no float
// summation order to disagree about), and the ADC quantizes only the contracted
// result. This is literally "contract-then-quantize" in silicon.
//
// This module models that path faithfully enough to DECIDE, on this host, whether
// the landed curvature fingerprint survives a real crossbar — the open bridge
// Wave 5 §8 named and did not run. Verified result (see the tests + the scratch
// sweep `wave6_invent/`): the analog crossbar reproduces the EXACT mod-p curvature
// fingerprint at a **coarser lattice** than the digital organ's `2^14`, with a
// concrete (grain, cell-ENOB) spec. The coarse grain is FORCED by the diff-pair
// conductance encoding error (≈`1/levels` per Gram entry, amplified β-fold by the
// curvature operator); discrimination is carried by the β-amplified curvature, so
// the coarse analog lattice stays fully discriminating (β=30 Resonance).

/// Default inverse-temperature used to read the curvature in the **Resonance**
/// regime, matching the organ docstrings (`beta_regime` measures β≈30 as the
/// resonant blend point for the real bank). The analog channel's discrimination
/// is carried by this β, not by fine grain.
pub const CROSSBAR_RESONANCE_BETA: f64 = 30.0;

/// Quantize one f64 row into a **differential conductance pair** `(g⁺, g⁻)` on a
/// finite `w_bits`-level grid, the way a real ReRAM crossbar stores a signed
/// weight (conductance is non-negative, so a signed coordinate `x` is split into
/// two physical cells `g⁺ = clip(x,0,1)`, `g⁻ = clip(−x,0,1)`). The effective
/// signed weight read back is `g⁺ − g⁻`. Optional multiplicative-lognormal
/// programming noise (`sigma_prog` on log-conductance) models write jitter; with
/// `sigma_prog = 0` this is the ideal-program cell-quantization floor.
///
/// Determinism: with `sigma_prog = 0` (no rng) this is a pure function of the row
/// and `w_bits` — the ideal crossbar is reproducible.
fn crossbar_diff_weight(x: f64, w_bits: u32) -> f64 {
    let levels = ((1u64 << w_bits) - 1) as f64;
    let gp = (x.clamp(0.0, 1.0) * levels).round() / levels;
    let gn = ((-x).clamp(0.0, 1.0) * levels).round() / levels;
    gp - gn
}

/// Build the **crossbar Gram** `G = W_eff · W_effᵀ` where `W_eff` is the
/// differential-conductance readback of the unit-norm rows at cell depth
/// `w_bits`. The `d`-index sum is the analog column current (exact charge
/// contraction); we accumulate in f64 as a faithful stand-in for the analog
/// integration. Returned as an `n×n` f64 Gram — the analog analogue of
/// `soul_basin_curvature_powersums`' internal `g`.
///
/// This is the **only** thing that differs from the digital organ: the Gram is
/// formed from quantized conductances instead of f64 coordinates. Everything
/// downstream (the curvature operator `B`, the quantize-at-`grain_scale`, the
/// `trace(Bᵏ) mod p`) is the SAME ring math, so any fingerprint mismatch is a
/// pure measure of the analog encoding error — the contraction-law bridge.
fn crossbar_gram(rows: &[Vec<f64>], n: usize, d: usize, w_bits: u32) -> Vec<Vec<f64>> {
    // Effective signed weights after cell quantization.
    let weff: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|&x| crossbar_diff_weight(x, w_bits)).collect())
        .collect();
    let mut g = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0f64;
            for t in 0..d {
                acc += weff[i][t] * weff[j][t];
            }
            g[i][j] = acc;
            g[j][i] = acc;
        }
    }
    g
}

/// **Wave-6 analog-channel witness.** Compute the curvature power-sum fingerprint
/// `[trace(Bᵏ) mod p]` from the **crossbar** Gram (Ohm's-law MAC at cell depth
/// `w_bits`), quantized at lattice `grain_scale` (a power of two; the analog
/// channel uses a *coarser* grain than the digital organ's `GRAM_FINGERPRINT_SCALE`
/// = `2^14`). `B = β·(diag p − ppᵀ)·G_crossbar`, with `β = CROSSBAR_RESONANCE_BETA`.
///
/// The soul weights `p` are read from the f64 soul query (the query pipeline is a
/// separate organ; Wave 5 proved the *carrier* of identity is the Gram, so the
/// analog effect lives entirely in `G`). This isolates the crossbar's Gram error.
///
/// Returns an empty vec for an empty bank, `k_max = 0`, dimension mismatch, or a
/// non-power-of-two / zero `grain_scale`.
///
/// Contract verified on this host (tests below + `wave6_invent/w6_joint_lock.py`):
/// at a coarse `grain_scale` with a fine-enough cell, with ideal programming,
/// this equals [`soul_basin_curvature_powersums_at_grain`] at the SAME
/// `grain_scale` — i.e. the analog Ohm's-law crossbar lands the EXACT same
/// lattice point as the f64 organ. The split from `2^14` is PHYSICAL: it is the
/// diff-pair encoding floor (≈`1/levels` per Gram entry, β-amplified by the
/// curvature operator), not a software choice.
///
/// The robust corner is `grain_scale ≤ 2^5`, where the match holds for ALL tested
/// cell depths (12/16/20 bit). At the finer `2^6` the (grain, cell-ENOB) coupling
/// is non-monotone — e.g. at organ scale d=64, `w_bits = 16` lands a Gram entry on
/// a half-cell boundary and misses while 12b and 20b match. So the analog channel
/// must be specified by the JOINT (grain, ENOB) pair, never grain alone — the
/// engineering content of the contraction law on iron.
pub fn crossbar_curvature_powersums(
    bank: &HopfieldMemory,
    soul_query: &ndarray::Array1<f32>,
    grain_scale: i128,
    w_bits: u32,
    k_max: usize,
) -> Vec<u128> {
    let n = bank.n_stored;
    let d = bank.d_model;
    if n == 0 || k_max == 0 || soul_query.len() != d || grain_scale <= 0 || w_bits == 0 {
        return Vec::new();
    }
    // grain_scale must be a power of two (lattice spacing).
    if (grain_scale & (grain_scale - 1)) != 0 {
        return Vec::new();
    }
    let beta = CROSSBAR_RESONANCE_BETA;
    let mem = bank.memory.slice(ndarray::s![..n, ..]);

    // Unit-norm f64 rows (mirror of the retrieval boundary / organ store).
    let rows: Vec<Vec<f64>> = mem
        .outer_iter()
        .map(|r| {
            let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                .sqrt()
                .max(1e-12);
            r.iter().map(|&x| (x as f64) / norm).collect()
        })
        .collect();

    // q̂ and soul weights p — IDENTICAL to the organ (f64 query pipeline).
    let qn2: f64 = soul_query.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let qnorm = qn2.sqrt();
    let qn: Vec<f64> = if qnorm < 1e-12 {
        vec![0.0; d]
    } else {
        soul_query.iter().map(|&x| x as f64 / qnorm).collect()
    };
    let mut scores: Vec<f64> = rows
        .iter()
        .map(|row| beta * row.iter().zip(qn.iter()).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut ssum = 0.0f64;
    for s in scores.iter_mut() {
        *s = (*s - mx).exp();
        ssum += *s;
    }
    let ssum = ssum.max(1e-300);
    let p: Vec<f64> = scores.iter().map(|s| s / ssum).collect();

    // THE ONLY DIFFERENCE FROM THE ORGAN: Gram from the analog crossbar.
    let g = crossbar_gram(&rows, n, d, w_bits);

    // B = β·(diag p − ppᵀ)·G, quantized ONCE at grain_scale into [0,p).
    let p_ring = RING_P as i128;
    let mut bm: Vec<Vec<u128>> = vec![vec![0u128; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f64;
            for k in 0..n {
                let dpp_ik = if i == k {
                    p[i] - p[i] * p[k]
                } else {
                    -p[i] * p[k]
                };
                acc += dpp_ik * g[k][j];
            }
            let bij = beta * acc;
            let quant = (bij * grain_scale as f64).round() as i128;
            let mut r = quant % p_ring;
            if r < 0 {
                r += p_ring;
            }
            bm[i][j] = r as u128;
        }
    }

    let mut bk = bm.clone();
    let mut out = Vec::with_capacity(k_max);
    out.push(trace_mod_p(&bk));
    for _ in 2..=k_max {
        bk = matmul_mod_p(&bk, &bm);
        out.push(trace_mod_p(&bk));
    }
    out
}

/// The same curvature power-sums as [`soul_basin_curvature_powersums`] but at an
/// arbitrary power-of-two `grain_scale` (the organ hard-codes `QUANT_SCALE`).
/// This is the **digital reference** the analog crossbar witness is compared
/// against at a shared coarse grain. Same f64 Gram, same ring math.
pub fn soul_basin_curvature_powersums_at_grain(
    bank: &HopfieldMemory,
    soul_query: &ndarray::Array1<f32>,
    grain_scale: i128,
    k_max: usize,
) -> Vec<u128> {
    let n = bank.n_stored;
    let d = bank.d_model;
    if n == 0 || k_max == 0 || soul_query.len() != d || grain_scale <= 0 {
        return Vec::new();
    }
    if (grain_scale & (grain_scale - 1)) != 0 {
        return Vec::new();
    }
    let beta = CROSSBAR_RESONANCE_BETA;
    let mem = bank.memory.slice(ndarray::s![..n, ..]);
    let rows: Vec<Vec<f64>> = mem
        .outer_iter()
        .map(|r| {
            let norm = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>())
                .sqrt()
                .max(1e-12);
            r.iter().map(|&x| (x as f64) / norm).collect()
        })
        .collect();
    let qn2: f64 = soul_query.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let qnorm = qn2.sqrt();
    let qn: Vec<f64> = if qnorm < 1e-12 {
        vec![0.0; d]
    } else {
        soul_query.iter().map(|&x| x as f64 / qnorm).collect()
    };
    let mut scores: Vec<f64> = rows
        .iter()
        .map(|row| beta * row.iter().zip(qn.iter()).map(|(a, b)| a * b).sum::<f64>())
        .collect();
    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut ssum = 0.0f64;
    for s in scores.iter_mut() {
        *s = (*s - mx).exp();
        ssum += *s;
    }
    let ssum = ssum.max(1e-300);
    let p: Vec<f64> = scores.iter().map(|s| s / ssum).collect();

    let mut g = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0f64;
            for t in 0..d {
                acc += rows[i][t] * rows[j][t];
            }
            g[i][j] = acc;
            g[j][i] = acc;
        }
    }
    let p_ring = RING_P as i128;
    let mut bm: Vec<Vec<u128>> = vec![vec![0u128; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0f64;
            for k in 0..n {
                let dpp_ik = if i == k {
                    p[i] - p[i] * p[k]
                } else {
                    -p[i] * p[k]
                };
                acc += dpp_ik * g[k][j];
            }
            let bij = beta * acc;
            let quant = (bij * grain_scale as f64).round() as i128;
            let mut r = quant % p_ring;
            if r < 0 {
                r += p_ring;
            }
            bm[i][j] = r as u128;
        }
    }
    let mut bk = bm.clone();
    let mut out = Vec::with_capacity(k_max);
    out.push(trace_mod_p(&bk));
    for _ in 2..=k_max {
        bk = matmul_mod_p(&bk, &bm);
        out.push(trace_mod_p(&bk));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hopfield_memory::HopfieldMemory;
    use ndarray::Array1;

    fn seeded_bank(n: usize, d: usize, seed: u64) -> HopfieldMemory {
        // Deterministic LCG identical in spirit to derive_soul_query — the
        // "seed is the body" generator. Bit-reproducible across runs/hardware.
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

    #[test]
    fn power_sums_nonzero_and_stable() {
        let bank = seeded_bank(16, 64, 0xCC3F7722);
        let a = gram_power_sums_mod_p(&bank, 6);
        let b = gram_power_sums_mod_p(&bank, 6);
        assert_eq!(a.len(), 6);
        assert_eq!(a, b, "fingerprint must be deterministic");
        // s_1 = trace(G) = Σ ||q_i||² · scale² > 0 for a nonempty unit-norm bank.
        assert!(a[0] > 0, "s_1 must be nonzero for a real bank");
    }

    #[test]
    fn seed_rederivation_is_bit_identical() {
        // The core immunity claim: two independent derivations from the same
        // soul seed produce the SAME fingerprint (same lattice point).
        let a = seeded_bank(16, 64, 0xCC3F7722);
        let b = seeded_bank(16, 64, 0xCC3F7722);
        assert_eq!(
            gram_power_sums_mod_p(&a, 6),
            gram_power_sums_mod_p(&b, 6),
            "re-derivation from seed must land on identical fingerprint"
        );
    }

    #[test]
    fn fingerprint_is_permutation_invariant() {
        // trace(G^k) ignores row order → detects content, not bookkeeping.
        //
        // We permute the stored rows *by copying exact bytes* (not via store(),
        // which re-normalizes a unit row and so injects f32 LSB drift — that
        // drift would itself trip the maximally-sensitive fingerprint, which is
        // consistent with the module's honesty note but would mask the pure
        // permutation-invariance claim we test here).
        let bank = seeded_bank(8, 32, 42);
        let base = gram_power_sums_mod_p(&bank, 5);

        let mut swapped = bank.clone();
        let order = [3usize, 1, 0, 2, 7, 5, 4, 6];
        for (dst, &src) in order.iter().enumerate() {
            let src_row = bank.memory.row(src).to_owned();
            swapped.memory.row_mut(dst).assign(&src_row);
        }
        let perm = gram_power_sums_mod_p(&swapped, 5);
        assert_eq!(base, perm, "power-sums must be permutation-invariant");
    }

    #[test]
    fn fingerprint_detects_content_change() {
        let bank = seeded_bank(8, 32, 1);
        let base = gram_power_sums_mod_p(&bank, 4);

        // Perturb one stored row above the quantizer LSB and re-fingerprint.
        let mut tampered = bank.clone();
        tampered.memory[[2, 0]] += 0.05; // well above 1 LSB at scale 2^20
        let changed = gram_power_sums_mod_p(&tampered, 4);
        assert_ne!(
            base, changed,
            "above-LSB content change must move fingerprint"
        );
    }

    #[test]
    fn beta_regime_tracks_temperature() {
        // Two near-orthogonal patterns; query aligned to the first.
        let d = 32;
        let mut bank = HopfieldMemory::with_beta(d, 8, 1.0);
        let mut p1 = Array1::<f32>::zeros(d);
        p1[0] = 1.0;
        let mut p2 = Array1::<f32>::zeros(d);
        p2[1] = 1.0;
        bank.store(p1.clone());
        bank.store(p2);

        // High β → lookup (sharp argmax on the aligned pattern).
        bank.beta = 50.0;
        assert_eq!(beta_regime(&bank, &p1), BetaRegime::VonNeumannLookup);

        // Empty-query dimension mismatch → Diffuse (no basin).
        let wrong = Array1::<f32>::zeros(d + 1);
        assert_eq!(beta_regime(&bank, &wrong), BetaRegime::Diffuse);
    }

    #[test]
    fn frame_rigidity_cost_is_d_minus_one() {
        assert_eq!(frame_rigidity_cost(3380), 3379);
        assert_eq!(frame_rigidity_cost(0), 0);
        assert_eq!(frame_rigidity_cost(1), 0);
    }

    #[test]
    fn empty_bank_has_empty_fingerprint() {
        let bank = HopfieldMemory::new(16, 8);
        assert!(gram_power_sums_mod_p(&bank, 6).is_empty());
    }

    // ── Axis-6 SpacetimeBasin curvature fingerprint (oracle w4_spacetime_basin) ──

    /// Deterministic soul query (row 0 of a seeded bank), mirrors oracle `q2`.
    fn soul_q(d: usize) -> Array1<f32> {
        seeded_bank(1, d, 0xCC3F7722 ^ 0x5A5A)
            .memory
            .row(0)
            .to_owned()
    }

    /// CLAIM 2a — re-derivation from the soul seed is bit-identical.
    #[test]
    fn curvature_rederivation_bit_identical() {
        let q = soul_q(64);
        let mut a = seeded_bank(8, 64, 0xCC3F7722);
        let mut b = seeded_bank(8, 64, 0xCC3F7722);
        a.beta = 25.0;
        b.beta = 25.0;
        let fa = soul_basin_curvature_powersums(&a, &q, 6);
        let fb = soul_basin_curvature_powersums(&b, &q, 6);
        assert_eq!(fa.len(), 6, "k_max=6 power-sums");
        assert_eq!(fa, fb, "re-derivation from soul seed must be bit-identical");
        assert!(
            fa.iter().any(|&x| x != 0),
            "fingerprint must be non-trivial"
        );
    }

    /// CLAIM 2b — trace(Bᵏ) is permutation-invariant (similarity B→PBPᵀ).
    /// Copy rows byte-exact (store() would re-normalize and inject LSB drift).
    #[test]
    fn curvature_is_permutation_invariant() {
        let q = soul_q(32);
        let mut bank = seeded_bank(8, 32, 42);
        bank.beta = 25.0;
        let base = soul_basin_curvature_powersums(&bank, &q, 5);

        let mut swapped = bank.clone();
        let order = [3usize, 1, 0, 2, 7, 5, 4, 6];
        for (dst, &src) in order.iter().enumerate() {
            let src_row = bank.memory.row(src).to_owned();
            swapped.memory.row_mut(dst).assign(&src_row);
        }
        let perm = soul_basin_curvature_powersums(&swapped, &q, 5);
        assert_eq!(
            base, perm,
            "curvature power-sums must be permutation-invariant"
        );
    }

    /// CLAIM 1 — the WHOLE POINT: two bodies sharing the SAME basin argmax
    /// (Axis-4 calls them identical) get DIFFERENT Axis-6 curvature fingerprints.
    #[test]
    fn curvature_discriminates_same_argmax_bodies() {
        use std::collections::HashMap;
        let d = 64;
        let n = 8;
        let q = soul_q(d);
        // Bucket seeded bodies by their basin argmax; find an intra-bucket pair.
        let mut by_basin: HashMap<usize, (Vec<u128>, u64)> = HashMap::new();
        let mut found: Option<(Vec<u128>, Vec<u128>, usize)> = None;
        for seed in 1u64..256 {
            let mut bank = seeded_bank(n, d, seed);
            bank.beta = 25.0;
            let basin = match bank.basin_index(&q) {
                Some(b) => b,
                None => continue,
            };
            let fp = soul_basin_curvature_powersums(&bank, &q, 6);
            if let Some((prev_fp, prev_seed)) = by_basin.get(&basin) {
                if *prev_seed != seed {
                    found = Some((prev_fp.clone(), fp, basin));
                    break;
                }
            } else {
                by_basin.insert(basin, (fp, seed));
            }
        }
        let (fp1, fp2, basin) = found.expect("expected two seeded bodies sharing a basin argmax");
        assert_ne!(
            fp1, fp2,
            "same-argmax (basin {basin}) bodies must have DIFFERENT Axis-6 curvature \
             — this is what Axis-4 cannot see"
        );
    }

    /// CLAIM 2d — above-LSB content tamper moves the fingerprint (tripwire).
    #[test]
    fn curvature_above_lsb_tamper_moves_fingerprint() {
        let q = soul_q(32);
        let mut bank = seeded_bank(8, 32, 1);
        bank.beta = 25.0;
        let base = soul_basin_curvature_powersums(&bank, &q, 4);

        let mut tampered = bank.clone();
        tampered.memory[[2, 0]] += 0.05; // well above 1 LSB at scale 2^20
        let changed = soul_basin_curvature_powersums(&tampered, &q, 4);
        assert_ne!(
            base, changed,
            "above-LSB tamper must move curvature fingerprint"
        );
    }

    /// Dimension-mismatch / empty / k=0 guards → empty vec.
    #[test]
    fn curvature_guards_return_empty() {
        let mut bank = seeded_bank(4, 32, 9);
        bank.beta = 25.0;
        let q_ok = soul_q(32);
        assert!(
            soul_basin_curvature_powersums(&bank, &q_ok, 0).is_empty(),
            "k=0"
        );
        let q_bad = Array1::<f32>::zeros(31);
        assert!(
            soul_basin_curvature_powersums(&bank, &q_bad, 4).is_empty(),
            "dim mismatch"
        );
        let empty = HopfieldMemory::new(32, 4);
        assert!(
            soul_basin_curvature_powersums(&empty, &q_ok, 4).is_empty(),
            "empty bank"
        );
    }

    // ── Wave-6 analog channel: ReRAM crossbar (Ohm's-law MAC) reproduces the ──
    // ── EXACT curvature fingerprint at a coarser, PHYSICALLY-FORCED grain.    ──
    //
    // These witnesses close the bridge Wave 5 §8 named and the prior Institute
    // deferred: is the landed curvature identity reproducible on an analog
    // crossbar, or only in f64? Verified numbers from the scratch sweep
    // (`wave6_invent/w6_joint_lock.py`): MATCH region 2^4..2^7 at cell ENOB ≥12b.

    /// THE BRIDGE — the analog crossbar Gram lands the EXACT same lattice point
    /// as the f64 organ at the coarse analog grain (2^6) with a fine-enough cell
    /// (16-bit). This is "in simulation → on iron" for the contraction law's
    /// analog channel, as bit-exact equality (Hamming 0), not prose.
    #[test]
    fn crossbar_matches_f64_at_coarse_grain() {
        let q = soul_q(64);
        let mut bank = seeded_bank(8, 64, 0xCC3F7722);
        bank.beta = CROSSBAR_RESONANCE_BETA as f32;
        // Grain 2^5: the ROBUST corner where the analog match holds for EVERY
        // tested cell ENOB (12/16/20b) at the organ scale d=64. (At the finer
        // grain 2^6 the match is non-monotone in W — W=16 lands a Gram entry on a
        // half-cell boundary while W=12 and W=20 match; that non-monotonicity is
        // exactly the (grain, cell-ENOB) COUPLING the contraction law predicts.
        // The coarse lattice 2^5 absorbs it. Verified: wave6_invent/w6_joint_lock.py
        // + the Rust-exact-LCG corner scan in the Wave-6 report.)
        let grain = 1 << 5;
        let digital = soul_basin_curvature_powersums_at_grain(&bank, &q, grain, 6);
        let analog = crossbar_curvature_powersums(&bank, &q, grain, 16, 6);
        assert_eq!(analog.len(), 6);
        assert_eq!(
            analog, digital,
            "analog Ohm's-law crossbar (16b cells, 2^5 lattice) must reproduce the \
             EXACT mod-p curvature fingerprint of the f64 organ — the contraction \
             law's analog channel lands the same lattice point"
        );
        assert!(
            analog.iter().any(|&x| x != 0),
            "fingerprint must be non-trivial"
        );

        // Coupling witness: at 2^5 the match also holds for coarser (12b) and
        // finer (20b) cells — the robust corner, unlike the brittle 2^6/16b point.
        assert_eq!(
            crossbar_curvature_powersums(&bank, &q, grain, 12, 6),
            digital,
            "2^5 lattice matches at 12b cells too (robust corner)"
        );
        assert_eq!(
            crossbar_curvature_powersums(&bank, &q, grain, 20, 6),
            digital,
            "2^5 lattice matches at 20b cells too (robust corner)"
        );
    }

    /// THE PHYSICAL SPLIT — at the *digital* organ grain (2^14) the analog
    /// crossbar does NOT match (the diff-pair encoding error, β-amplified by the
    /// curvature operator, crosses one fine cell). This is why the analog channel
    /// is a distinct, coarser-grain organ: the split from 2^14 is FORCED by
    /// physics, not chosen. (If this ever started matching at 2^14, the crossbar
    /// model would be a no-op and the bridge meaningless.)
    #[test]
    fn crossbar_diverges_at_fine_organ_grain() {
        let q = soul_q(64);
        let mut bank = seeded_bank(8, 64, 0xCC3F7722);
        bank.beta = CROSSBAR_RESONANCE_BETA as f32;
        let fine = GRAM_FINGERPRINT_SCALE_LOCAL; // 2^14, the digital organ grain
        let digital = soul_basin_curvature_powersums_at_grain(&bank, &q, fine, 6);
        let analog = crossbar_curvature_powersums(&bank, &q, fine, 12, 6);
        assert_ne!(
            analog, digital,
            "at the fine 2^14 grain the analog crossbar must DIVERGE — the coarse \
             analog grain is physically forced, not a free parameter"
        );
    }

    /// Determinism of the ideal crossbar: same bank, same params → identical
    /// fingerprint (the analog channel is reproducible at sigma=0). The identity
    /// contract needs this — an analog organ that re-reads differently each time
    /// could not carry identity.
    #[test]
    fn crossbar_ideal_is_deterministic() {
        let q = soul_q(64);
        let mut bank = seeded_bank(8, 64, 0xCC3F7722);
        bank.beta = CROSSBAR_RESONANCE_BETA as f32;
        let grain = 1 << 5;
        let a = crossbar_curvature_powersums(&bank, &q, grain, 16, 6);
        let b = crossbar_curvature_powersums(&bank, &q, grain, 16, 6);
        assert_eq!(a, b, "ideal crossbar fingerprint must be deterministic");
    }

    /// Discrimination survives the coarse analog grain: two distinct bodies get
    /// distinct crossbar fingerprints at 2^5. Separation is β-carried (β=30
    /// Resonance), so the coarse, noise-robust lattice still discriminates — the
    /// engineering win that makes a real ReRAM substrate viable.
    #[test]
    fn crossbar_coarse_grain_still_discriminates() {
        let q = soul_q(64);
        let grain = 1 << 5;
        let mut a = seeded_bank(8, 64, 11);
        let mut b = seeded_bank(8, 64, 22);
        a.beta = CROSSBAR_RESONANCE_BETA as f32;
        b.beta = CROSSBAR_RESONANCE_BETA as f32;
        let fa = crossbar_curvature_powersums(&a, &q, grain, 16, 6);
        let fb = crossbar_curvature_powersums(&b, &q, grain, 16, 6);
        assert_ne!(
            fa, fb,
            "distinct bodies must get distinct crossbar fingerprints even at the \
             coarse 2^5 analog grain (β-carried separation)"
        );
    }

    /// Guards: non-power-of-two grain, zero cell bits, empty bank, dim mismatch.
    #[test]
    fn crossbar_guards_return_empty() {
        let q = soul_q(32);
        let mut bank = seeded_bank(4, 32, 9);
        bank.beta = CROSSBAR_RESONANCE_BETA as f32;
        assert!(
            crossbar_curvature_powersums(&bank, &q, 100, 16, 4).is_empty(),
            "non-power-of-two grain"
        );
        assert!(
            crossbar_curvature_powersums(&bank, &q, 1 << 5, 0, 4).is_empty(),
            "zero cell bits"
        );
        let q_bad = Array1::<f32>::zeros(31);
        assert!(
            crossbar_curvature_powersums(&bank, &q_bad, 1 << 5, 16, 4).is_empty(),
            "dim mismatch"
        );
        let empty = HopfieldMemory::new(32, 4);
        assert!(
            crossbar_curvature_powersums(&empty, &q, 1 << 5, 16, 4).is_empty(),
            "empty bank"
        );
    }

    // ── char_poly: the spectral-identity closure that closes the K=6 forge hole ──

    #[test]
    fn char_poly_is_deterministic_and_e1_is_trace() {
        let a = seeded_bank(16, 64, 0xCC3F7722);
        let b = seeded_bank(16, 64, 0xCC3F7722);
        let ca = char_poly_mod_p(&a);
        let cb = char_poly_mod_p(&b);
        assert_eq!(ca.len(), 16, "n coefficients e_1..e_n");
        assert_eq!(ca, cb, "char-poly bit-identical across seed re-derivation");
        let p1 = gram_power_sums_mod_p(&a, 1);
        assert_eq!(ca[0], p1[0], "e_1 must equal p_1 = trace(G)");
    }

    /// THE decisive K=6-closure test. A Prouhet–Tarry–Escott (Thue–Morse) split of
    /// {0..127} gives two distinct 64-element eigenvalue multisets that share the
    /// power sums p_1..p_6 BIT-EXACTLY (first divergence at p_7) — so the truncated
    /// K=6 fingerprint calls two different bodies identical (the real forge class).
    /// The full characteristic polynomial (Newton–Girard e_1..e_n) SEPARATES them,
    /// closing the gap. This is the proven identity-mass hole the Institute named.
    #[test]
    fn char_poly_closes_k6_prouhet_tarry_escott_collision() {
        let mut a: Vec<u128> = Vec::new();
        let mut b: Vec<u128> = Vec::new();
        for x in 0u128..128 {
            if (x.count_ones() & 1) == 0 {
                a.push(x);
            } else {
                b.push(x);
            }
        }
        assert_eq!((a.len(), b.len()), (64, 64));
        let psum = |s: &[u128], kmax: usize| -> Vec<u128> {
            (1..=kmax)
                .map(|k| {
                    let mut acc = 0u128;
                    for &x in s {
                        acc = (acc + mod_pow(x, k as u128)) % RING_P;
                    }
                    acc
                })
                .collect()
        };
        let pa = psum(&a, 64);
        let pb = psum(&b, 64);
        // (1) the K=6 forge hole: p_1..p_6 collide bit-exactly.
        assert_eq!(
            pa[..6],
            pb[..6],
            "PTE twins must share p_1..p_6 (the K=6 forge class)"
        );
        // (2) they first diverge at p_7.
        assert_ne!(pa[6], pb[6], "PTE twins must first diverge at p_7");
        // (3) THE CLOSURE: the full char-poly separates them.
        let ea = newton_girard_e(&pa);
        let eb = newton_girard_e(&pb);
        assert_ne!(
            ea, eb,
            "char-poly must separate PTE twins that K=6 calls identical"
        );
        // e_1 (= p_1) still matches — the collision lives in the low moments; the
        // separation is in the higher elementary-symmetric coefficients.
        assert_eq!(
            ea[0], eb[0],
            "e_1 = p_1 still matches; the closure is deeper"
        );
    }
}

/// 2^14 — the digital organ's `GRAM_FINGERPRINT_SCALE` (re-declared here as a
/// local i128 const so the test module can reference the fine grain without a
/// cross-module import; kept in sync with `hopfield_memory::GRAM_FINGERPRINT_SCALE`).
#[cfg(test)]
const GRAM_FINGERPRINT_SCALE_LOCAL: i128 = 1 << 14;

// ============================================================================
// W24 — Ring ORBIT identity carrier  [lens: TIME-AS-SUBSTRATE]
//
// A THIRD ring projection of the one germline integer Gram, orthogonal to the
// committed two:
//   gram_power_sums_mod_p / char_poly_mod_p = tr(Gᵏ)   perm-INVARIANT, GLOBAL
//   (the f32 order_word)                                perm-SENSITIVE, W23-demoted
//   ★ orbit  τ_t = u0ᵀ Gᵗ u0  (THIS)                   perm-SENSITIVE-to-ANCHOR,
//      TEMPORAL — an anchor-localized spectral probe. It separates isospectral
//      bodies that differ only in where the anchor sits (identical char_poly),
//      which BOTH the others miss (verified T2/C3 below).
//
// Identity as an EVENT ON A TIME BRANCH: state is the integer trajectory
// u_{t+1} = G·u_t (mod p), not a static snapshot — yet bit-exact on any hardware
// because the recurrence lives ENTIRELY in Z/(2^61−1) (ring associativity, no
// float summation order). It therefore SURVIVES the W23 f32-flip verdict that
// kills every f32 temporal witness. Reuses the committed channel-B Gram object
// (centered-raw integer words) and the same `dot_mod_p` the char_poly reads.
//
// HONEST NEGATIVES (do NOT overclaim): the orbit is NOT the dynamical skeleton
// of the committed f32 `relax_recall` (different Gram — K1/K2 failed); it is the
// temporal extension of Channel B, a SEPARATE integer channel. And the
// dissipative finite-β flow's own bit-exact fingerprint stays cross-hardware
// OPEN (K3) — that is the horizon-В analog-substrate seam, not closed here.
// ============================================================================

/// Length of the temporal orbit moment sequence. The T2 isospectral split
/// appears already at t=1 and the K=6 forge class is closed by the full
/// char_poly; 12 steps give ample depth past any practical `n` while staying a
/// trivial `O(steps·n²)`.
pub const ORBIT_STEPS: usize = 12;

/// Build the **integer germline Gram** `G[i][j] = <row_i, row_j> mod p` from the
/// caller-supplied centered integer germline rows — the SAME object
/// [`char_poly_mod_p`] fingerprints, exposed for the orbit. In full Kernel-B
/// these rows are re-derived from the 256-bit seed (centered raw-word PRF, first
/// `D0` per row), never stored. `rows[i]` has length `d`; all `n` rows must be
/// equal length. Returns an `n×n` ring matrix; empty for empty or ragged input.
///
/// Reuses the committed [`dot_mod_p`] (i128 accumulation, exact reduction) — the
/// heart of the "bit-exact on any hardware" guarantee.
pub fn germline_gram_mod_p(rows: &[Vec<i64>]) -> Vec<Vec<u128>> {
    let n = rows.len();
    if n == 0 {
        return Vec::new();
    }
    let d = rows[0].len();
    let mut g = vec![vec![0u128; n]; n];
    for i in 0..n {
        if rows[i].len() != d {
            return Vec::new();
        }
        for j in i..n {
            let v = dot_mod_p(&rows[i], &rows[j]); // committed ring dot, exact
            g[i][j] = v;
            g[j][i] = v;
        }
    }
    g
}

/// **Ring ORBIT moment sequence** — identity as an event on a time branch,
/// bit-exact. Runs the discrete-time recurrence `u_{t+1} = G·u_t (mod p)` from
/// the integer probe `u0`, returning `[τ_0, τ_1, …, τ_steps]` where
/// `τ_t = <u0, u_t> mod p = u0ᵀ Gᵗ u0` (a Krylov moment trajectory).
///
/// The matvec is over `Z/(2^61−1)`, so — unlike any f32 trajectory readout — the
/// sequence is bit-identical on CPU/CUDA/ReRAM-ADC: ring addition is associative,
/// there is no float summation order to disagree about (verified T1:
/// rowmajor == blocked; the f32-relax-read path flips 13/13 steps under the same
/// d-axis reorder). Every product `g·v` and `x·y` is `< p² < 2¹²² < u128::MAX`,
/// so each `% RING_P` is exact — identical reduction discipline to [`mul_mod_p`].
///
/// `g` is a [`germline_gram_mod_p`]; `u0` is a fixed integer probe in `Z/p`
/// (length `n`). The canonical anchor probe is `e_0` ([`anchor_probe`]) — "the
/// anchor speaks first". `steps` = orbit horizon (use [`ORBIT_STEPS`]).
///
/// Returns `[τ_0..τ_steps]` (length `steps+1`); empty on dimension mismatch.
pub fn ring_orbit_moments(g: &[Vec<u128>], u0: &[u128], steps: usize) -> Vec<u128> {
    let n = g.len();
    if n == 0 || u0.len() != n {
        return Vec::new();
    }
    let mut u: Vec<u128> = u0.iter().map(|&x| x % RING_P).collect();
    let u0r: Vec<u128> = u.clone();
    let dot = |a: &[u128], b: &[u128]| -> u128 {
        let mut s = 0u128;
        for (&x, &y) in a.iter().zip(b.iter()) {
            s = (s + (x * y) % RING_P) % RING_P;
        }
        s
    };
    let matvec = |g: &[Vec<u128>], v: &[u128]| -> Vec<u128> {
        (0..n)
            .map(|i| {
                let mut acc = 0u128;
                for j in 0..n {
                    acc = (acc + (g[i][j] * v[j]) % RING_P) % RING_P;
                }
                acc
            })
            .collect()
    };
    let mut out = Vec::with_capacity(steps + 1);
    out.push(dot(&u0r, &u)); // τ_0 = <u0,u0>
    for _ in 0..steps {
        u = matvec(g, &u);
        out.push(dot(&u0r, &u)); // τ_t = u0ᵀ Gᵗ u0
    }
    out
}

/// Canonical integer anchor probe `e_0` ("the anchor speaks first") for
/// [`ring_orbit_moments`] — length `n`, all zero except index 0 = 1. The orbit
/// from this probe is the anchor's diagonal-return sequence `(Gᵗ)_{00}` and is
/// invariant under any row permutation that FIXES the anchor (C1/C2: soma reorder
/// is harmless), so it is a stable anchor-centric identity. Empty for `n == 0`.
pub fn anchor_probe(n: usize) -> Vec<u128> {
    let mut u0 = vec![0u128; n];
    if n > 0 {
        u0[0] = 1;
    }
    u0
}

/// **Full diagonal-return matrix** `D[t][i] = (Gᵗ)_{ii} = e_iᵀ Gᵗ e_i` for
/// `t = 0..=steps` — the full-scope pure-ring anti-reorder witness (C4). As an
/// ORDERED matrix it changes under ANY row permutation (including rows outside an
/// anchor block — the m-scope blind spot of both the f32 order_word and a finite
/// anchor-block orbit, U3-FALSE); its per-`t` SORTED form is a second
/// permutation-INVARIANT content carrier (a multiset fingerprint complementary to
/// char_poly). No f32 argsort anywhere → immune to the W23 f32-flip death of the
/// shipped order_word (verified C4: 0/2000 no-seed forge, storeless).
///
/// Returns `steps+1` rows of length `n`; empty for empty `g`.
pub fn diagonal_return_matrix(g: &[Vec<u128>], steps: usize) -> Vec<Vec<u128>> {
    let n = g.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out: Vec<Vec<u128>> = Vec::with_capacity(steps + 1);
    for i in 0..n {
        let mut u0 = vec![0u128; n];
        u0[i] = 1;
        let seq = ring_orbit_moments(g, &u0, steps); // (Gᵗ)_{ii}
        if out.is_empty() {
            for _ in 0..seq.len() {
                out.push(vec![0u128; n]);
            }
        }
        for (t, &v) in seq.iter().enumerate() {
            out[t][i] = v; // transpose-accumulate into [t][i]
        }
    }
    out
}

#[cfg(test)]
mod ring_orbit_tests {
    use super::*;

    // ── W24 ring ORBIT: identity as an event on a time branch (channel B) ──
    //
    // Falsifiers mirror the scratch_w24_time PASSes. DOCUMENTED NEGATIVES (NOT
    // tests that must pass): the orbit is NOT the skeleton of f32 relax_recall
    // (K1/K2 — different Gram); the dissipative β-flow's own bit-exact
    // fingerprint is NOT cross-hardware (K3, the open horizon-В seam).

    /// Deterministic **centered integer germline rows** (channel-B source): the
    /// committed `seeded_bank` LCG, raw u16 words centered to `i64` (mirror of the
    /// "centered raw-word" Gram the char_poly already reads). Storeless: a pure
    /// function of `(seed, n, d)`, so re-derivation is bit-reproducible.
    fn germline_rows(seed: u64, n: usize, d: usize) -> Vec<Vec<i64>> {
        let mut s = seed.wrapping_mul(2654435761);
        (0..n)
            .map(|_| {
                (0..d)
                    .map(|_| {
                        s = s.wrapping_mul(1103515245).wrapping_add(12345);
                        ((s >> 16) as u16 as i64) - 32768 // centered raw word
                    })
                    .collect()
            })
            .collect()
    }

    /// Small helper: power sums `tr(Gᵏ)`, `k=1..=kmax`, of a ready ring Gram —
    /// the matrix-level twin of [`gram_power_sums_mod_p`] (which builds G from a
    /// bank). Reuses the committed [`matmul_mod_p`]/[`trace_mod_p`].
    fn gram_power_sums_of(g: &[Vec<u128>], kmax: usize) -> Vec<u128> {
        let mut gk = g.to_vec();
        let mut out = Vec::with_capacity(kmax);
        out.push(trace_mod_p(&gk));
        for _ in 2..=kmax {
            gk = matmul_mod_p(&gk, g);
            out.push(trace_mod_p(&gk));
        }
        out
    }

    /// THE falsifier (T2/C3) — the orbit carries what the spectral snapshot
    /// discards. Build `G0` from a seed; form `G1 = P·G0·Pᵀ` for a permutation
    /// `P` that MOVES the anchor (`P⁻¹(0) ≠ 0`). The two are isospectral, so the
    /// committed `char_poly_mod_p` (all `e_1..e_n`) is bit-IDENTICAL — yet the
    /// anchor-probe orbit `(Gᵗ)_{00}` DIFFERS (the anchor sits on a different
    /// diagonal-return). Pure ring, zero float. If the orbit ever stopped
    /// separating anchor-moved isospectral twins, identity-in-time would collapse
    /// back into the permutation-blind global trace — this guards exactly that.
    #[test]
    fn ring_orbit_separates_isospectral_twins() {
        let n = 6;
        let g0 = germline_gram_mod_p(&germline_rows(0xCC3F7722, n, 16));
        // perm[new] = old; P⁻¹(0) = 2 ≠ 0 moves the anchor (rows 1..n reordered).
        let perm = [2usize, 1, 0, 3, 4, 5];
        let mut g1 = vec![vec![0u128; n]; n];
        for ni in 0..n {
            for nj in 0..n {
                g1[ni][nj] = g0[perm[ni]][perm[nj]];
            }
        }
        // Isospectral: tr(Gᵏ) and hence the full Newton–Girard char-poly coincide.
        let ea = newton_girard_e(&gram_power_sums_of(&g0, n));
        let eb = newton_girard_e(&gram_power_sums_of(&g1, n));
        assert_eq!(ea, eb, "P·G·Pᵀ must be isospectral (identical char-poly)");
        // …but the anchor orbit separates them (split appears at t=1).
        let oa = ring_orbit_moments(&g0, &anchor_probe(n), ORBIT_STEPS);
        let ob = ring_orbit_moments(&g1, &anchor_probe(n), ORBIT_STEPS);
        assert_ne!(
            oa, ob,
            "anchor orbit must SEPARATE isospectral twins the char-poly cannot"
        );
    }

    /// T1 — Channel-B bit-exactness: the whole point. `ring_orbit_moments` must
    /// equal a BLOCKED-summation-order recomputation bit-for-bit (a stand-in for
    /// the CPU/CUDA/ReRAM reorder the f32 path flips under). Regression guard for
    /// the order-freedom that lets identity live in time without f32 drift.
    #[test]
    fn ring_orbit_is_summation_order_free() {
        let n = 6;
        let g = germline_gram_mod_p(&germline_rows(0xCC3F7722, n, 16));
        let u0 = anchor_probe(n);
        let canonical = ring_orbit_moments(&g, &u0, ORBIT_STEPS);

        // Blocked matvec (block size 3) — a different addition ORDER, same ring.
        let matvec_blocked = |g: &[Vec<u128>], v: &[u128]| -> Vec<u128> {
            (0..n)
                .map(|i| {
                    let mut acc = 0u128;
                    let mut j = 0;
                    while j < n {
                        let end = (j + 3).min(n);
                        let mut blk = 0u128;
                        for jj in j..end {
                            blk = (blk + (g[i][jj] * v[jj]) % RING_P) % RING_P;
                        }
                        acc = (acc + blk) % RING_P;
                        j = end;
                    }
                    acc
                })
                .collect::<Vec<u128>>()
        };
        let dot = |a: &[u128], b: &[u128]| -> u128 {
            let mut s = 0u128;
            for (&x, &y) in a.iter().zip(b.iter()) {
                s = (s + (x * y) % RING_P) % RING_P;
            }
            s
        };
        let mut u = u0.clone();
        let mut blocked = vec![dot(&u0, &u)];
        for _ in 0..ORBIT_STEPS {
            u = matvec_blocked(&g, &u);
            blocked.push(dot(&u0, &u));
        }
        assert_eq!(
            canonical, blocked,
            "ring orbit must be summation-order-free (rowmajor == blocked)"
        );
    }

    /// T3 — forge floor minted in time. A reference orbit from seed A vs many
    /// no-seed germlines: ZERO full-orbit collisions, and no foreign prefix ≥ 2
    /// (the bare itinerary word LEAKED at full match — the orbit does not).
    #[test]
    fn ring_orbit_forge_floor() {
        let n = 6;
        let d = 16;
        let u0 = anchor_probe(n);
        let reference = ring_orbit_moments(
            &germline_gram_mod_p(&germline_rows(0xCC3F7722, n, d)),
            &u0,
            ORBIT_STEPS,
        );
        let mut full_collisions = 0usize;
        let mut max_prefix = 0usize;
        for seed in 1u64..=2000 {
            let g = germline_gram_mod_p(&germline_rows(seed, n, d));
            let o = ring_orbit_moments(&g, &u0, ORBIT_STEPS);
            if o == reference {
                full_collisions += 1;
            }
            let mut p = 0usize;
            while p < o.len() && o[p] == reference[p] {
                p += 1;
            }
            // τ_0 = <e_0,e_0> = 1 for every body — a shared prefix of 1 is structural.
            max_prefix = max_prefix.max(p);
        }
        assert_eq!(
            full_collisions, 0,
            "no no-seed germline may match the orbit"
        );
        assert!(
            max_prefix <= 1,
            "no foreign prefix beyond the structural τ_0"
        );
    }

    /// T4 — storeless + seed-bound + graft-rejecting. Two independent
    /// re-derivations from seed A are bit-identical; a single foreign row grafted
    /// from seed B (the W20 swapped-body attack) BREAKS the orbit.
    #[test]
    fn ring_orbit_storeless_and_graft_rejecting() {
        let n = 6;
        let d = 16;
        let u0 = anchor_probe(n);
        let rows_a = germline_rows(0xCC3F7722, n, d);
        let o1 = ring_orbit_moments(&germline_gram_mod_p(&rows_a), &u0, ORBIT_STEPS);
        let o2 = ring_orbit_moments(
            &germline_gram_mod_p(&germline_rows(0xCC3F7722, n, d)),
            &u0,
            ORBIT_STEPS,
        );
        assert_eq!(o1, o2, "two storeless re-derivations must be bit-identical");

        let mut grafted = rows_a.clone();
        grafted[0] = germline_rows(0xDEADBEEF, n, d)[0].clone(); // foreign anchor row
        let og = ring_orbit_moments(&germline_gram_mod_p(&grafted), &u0, ORBIT_STEPS);
        assert_ne!(o1, og, "a foreign-row graft must break the orbit");
    }

    /// C4 — the full diagonal-return is a FULL-SCOPE anti-reorder witness, closing
    /// the m-scope blind spot the order_word (and a finite anchor-block, U3-FALSE)
    /// has. Permute ONLY OUTER rows (anchor fixed): the ORDERED matrix changes
    /// while its per-`t` SORTED form is permutation-INVARIANT. No f32 argsort.
    #[test]
    fn diagonal_return_full_scope_antireorder() {
        let n = 6;
        let g = germline_gram_mod_p(&germline_rows(0xCC3F7722, n, 16));
        let ordered = diagonal_return_matrix(&g, 5);

        // perm[new] = old; fixes anchor block {0,1}, reorders ONLY outer {2,3,4,5}.
        let perm = [0usize, 1, 5, 3, 4, 2];
        let mut gp = vec![vec![0u128; n]; n];
        for ni in 0..n {
            for nj in 0..n {
                gp[ni][nj] = g[perm[ni]][perm[nj]];
            }
        }
        let ordered_perm = diagonal_return_matrix(&gp, 5);
        assert_ne!(
            ordered, ordered_perm,
            "ORDERED diagonal-return must change under ANY row perm (full scope)"
        );
        let sort_rows = |m: &[Vec<u128>]| -> Vec<Vec<u128>> {
            m.iter()
                .map(|r| {
                    let mut x = r.clone();
                    x.sort();
                    x
                })
                .collect()
        };
        assert_eq!(
            sort_rows(&ordered),
            sort_rows(&ordered_perm),
            "per-t SORTED diagonal-return must be permutation-invariant"
        );
    }

    /// Dimension-mismatch / empty / ragged guards → empty vec.
    #[test]
    fn ring_orbit_guards_return_empty() {
        let g = germline_gram_mod_p(&germline_rows(1, 4, 16));
        assert!(
            ring_orbit_moments(&g, &vec![0u128; 3], ORBIT_STEPS).is_empty(),
            "u0 len mismatch"
        );
        assert!(
            ring_orbit_moments(&[], &[], ORBIT_STEPS).is_empty(),
            "empty g"
        );
        assert!(diagonal_return_matrix(&[], 5).is_empty(), "empty diag");
        assert!(germline_gram_mod_p(&[]).is_empty(), "empty rows");
        let ragged = vec![vec![1i64, 2, 3], vec![1i64, 2]];
        assert!(germline_gram_mod_p(&ragged).is_empty(), "ragged rows");
        assert_eq!(anchor_probe(0).len(), 0, "anchor probe of n=0 is empty");
    }
}

// ─── ReRAM τ-lock: physics-grounded Weyl-band tolerance for the analog recognizer ───
//
// W30 energy-physicist leg. Sizes the Weyl-band drift tolerance `tau` for the
// Channel-A *living* (noisy) recognizer from two NAMED, measurable ReRAM device
// params instead of a hand-passed `sigma_cell`. The split that makes it physics:
//
//   ReRAM conductance error = sigma_prog (STATIC, frozen at write — lognormal
//                             programming jitter, NOT averageable)
//                           ⊕ sigma_read (DYNAMIC, RTN/thermal, zero-mean,
//                             INDEPENDENT per read — averages 1/sqrt(N)).
//
// N repeated reads of the SAME cell suppress only the dynamic half (rule-1:
// independent zero-mean noise). The static half is the irreducible analog floor.
//   sigma_eff(N) = sqrt( sigma_prog^2 + (sigma_read/sqrt N)^2 )  ->  sigma_prog (N→∞).
//
// The recognizer accepts iff  max_k |lambda_k(G_live) − lambda_k(G_commit)| <= tau
// (round-FREE Weyl band on the n×n Gram spectrum). T2-verified in scratch
// (scratch_w30_energy_physicist/, firsthand numpy, RTX-4060, exit 0): a single
// public tau splits self-under-noise from the nearest spectral forge with a
// 19–75× corridor at every prod d (d=256/1024/3380, n=16/24/32). Weyl-linear and
// d-ROBUST: dlambda/sigma is constant in sigma and SHRINKS with d (high-d body
// near-orthogonality, ~1/sqrt(d)), so the corridor WIDENS with d.
//
// These four fns are pure f64 — no Cargo.toml change, no new dep, deterministic.
//
// HONEST SEAMS (π-discipline):
//   * sim→silicon STILL OPEN. This LOCKS tau GIVEN (sigma_prog, sigma_read);
//     measuring those two on a physical ReRAM die is horizon В. tau is no longer a
//     magic number — it is a function of two measurable device params.
//   * NOT anti-forgery. A recognition + drift tripwire on the LIVING noisy body.
//     The digital cross-frame anchor (`char_poly_mod_p`) and the 2^256 founder
//     seed remain the mass-through-horizon commit. This closes the ANALOG reader's
//     tau, not the seed floor.
//   * `nearest_foreign_gap` is calibrated at genesis over imposter seeds; until
//     that anchor (ConscienceEigenAnchor::grow / a spectral-position tissue) is
//     LANDED + the founder seed is the LIVE identity, the forge floor is 2^0 and
//     the whole anchor is fictional. Do NOT mark landed: T0-designed / T2-scratch.

/// Measured Weyl spectral-perturbation slope `dlambda_max / sigma` for the body
/// Gram of `n` unit rows in R^d under multiplicative read noise (firsthand: 0.24
/// @d=256, 0.08 @d=3380; monotone-decreasing in d — the high-d near-orthogonality
/// averaging). Conservative upper bound 0.25 when `d` is not in the small
/// calibrated table, so `tau` never UNDER-estimates self displacement.
/// (A measurement, not a knob: re-measuring on a new shape is a one-line update.)
pub fn disp_per_sigma(d_model: usize) -> f64 {
    match d_model {
        0..=384 => 0.25,
        385..=1536 => 0.15,
        _ => 0.09, // d ≳ 1536 (prod d=3380/4096): tightest, most noise-robust
    }
}

/// Effective per-cell noise the recognizer sees after an `n_reads`-averaged ReRAM
/// read. `sigma_prog` STATIC (write jitter, not averageable); `sigma_read` DYNAMIC
/// (RTN/thermal, averages 1/sqrt(N)). rule-1: independent zero-mean noise → sqrt(N)
/// suppression of the dynamic half only. As `n_reads → ∞`, returns `sigma_prog`
/// (the irreducible analog floor). `n_reads` is floored to 1.
pub fn sigma_eff_reram(sigma_prog: f64, sigma_read: f64, n_reads: usize) -> f64 {
    let n = n_reads.max(1) as f64;
    (sigma_prog * sigma_prog + (sigma_read * sigma_read) / n).sqrt()
}

/// Reads beyond which dynamic noise is already below the static floor — averaging
/// further is wasted sense energy (a read is a NON-erasing measurement → Landauer
/// floor 0). `ceil((sigma_read/sigma_prog)^2)`, floored to 1. `sigma_prog ≤ 0` ⇒ 1
/// (no static floor to chase: one read is as good as any).
pub fn n_reads_useful(sigma_prog: f64, sigma_read: f64) -> usize {
    if sigma_prog <= 0.0 {
        return 1;
    }
    let r = sigma_read / sigma_prog;
    (r * r).ceil().max(1.0) as usize
}

/// **The physics-grounded Weyl-band tolerance** for the Channel-A living
/// recognizer — replaces the hand-passed `sigma_cell`. `nearest_foreign_gap` is
/// the max-coord spectral distance to the nearest imposter (calibrated at genesis
/// over imposter seeds — see UNLANDED-dep note in the module header). The accepted
/// band is the GEOMETRIC MEAN of the self displacement floor
/// (`disp_per_sigma · sigma_eff`) and that forge gap — placing tau in the middle
/// of the measured 19–75× corridor: well above any self read, well below the
/// nearest forge. Returns the per-call tau the recognizer compares `max|dlambda|`
/// against. Both factors are floored at `1e-12` so a degenerate (zero) input
/// cannot collapse tau to 0 / NaN.
///
/// Falsifiable: with `sigma_prog ≤ 1e-3` and the measured slope, tau lands in
/// `[disp_floor, gap]` with `gap/disp_floor ≥ ~19` at all prod d (firsthand). If a
/// future device `sigma_prog` pushes the ratio below 1, the corridor CLOSES and
/// the analog leg must fall back to digital re-derivation — that crossover is a
/// measurable device fact, the honest sim→silicon boundary.
pub fn tau_weyl_reram(
    d_model: usize,
    sigma_prog: f64,
    sigma_read: f64,
    n_reads: usize,
    nearest_foreign_gap: f64,
) -> f64 {
    let se = sigma_eff_reram(sigma_prog, sigma_read, n_reads);
    let disp_floor = disp_per_sigma(d_model) * se;
    (disp_floor.max(1e-12) * nearest_foreign_gap.max(1e-12)).sqrt()
}

#[cfg(test)]
mod reram_tau_tests {
    use super::*;
    use crate::hopfield_memory::HopfieldMemory;
    use ndarray::Array1;

    // ── Committed-faithful body generator: the SAME deterministic LCG as the
    //    kernel's `seeded_bank` ("the seed is the body"), re-stated here so this
    //    test block is self-contained. Bit-reproducible across runs/hardware.
    fn seeded_bank(n: usize, d: usize, seed: u64) -> HopfieldMemory {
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

    // ── SELF-CONTAINED symmetric eigensolver (UNLANDED-dep stand-in) ──────────
    //
    // The decisive self/forge Weyl-band falsifier needs the sorted eigenvalues of
    // the n×n unit-row Gram. The shared `jacobi_eigvals` (n≤64 symmetric eig) the
    // wiring depends on is NOT yet committed to src/, so the falsifier carries a
    // self-contained cyclic-Jacobi solver. It is deterministic (fixed sweep order,
    // fixed iteration cap) and confined to the test module — when the shared port
    // lands, the recognizer wiring uses THAT and this stays as the regression's
    // private oracle. Pure f64, no rng, no dep.
    fn jacobi_eigvals_sorted(mut a: Vec<Vec<f64>>) -> Vec<f64> {
        let n = a.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![a[0][0]];
        }
        // Cyclic Jacobi rotations until off-diagonal mass is negligible.
        for _sweep in 0..100 {
            let mut off = 0.0f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    off += a[p][q] * a[p][q];
                }
            }
            if off <= 1e-30 {
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a[p][q];
                    if apq.abs() <= 1e-300 {
                        continue;
                    }
                    let app = a[p][p];
                    let aqq = a[q][q];
                    // Jacobi angle (Golub–Van Loan symmetric-Schur).
                    let theta = (aqq - app) / (2.0 * apq);
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    // Rotate rows/cols p,q.
                    for k in 0..n {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[k][q] = s * akp + c * akq;
                    }
                    for k in 0..n {
                        let apk = a[p][k];
                        let aqk = a[q][k];
                        a[p][k] = c * apk - s * aqk;
                        a[q][k] = s * apk + c * aqk;
                    }
                }
            }
        }
        let mut ev: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
        ev.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        ev
    }

    /// f64 unit-row Gram of a bank, with optional deterministic multiplicative
    /// read noise (zero-mean, seed-driven — the "noisy ReRAM read" of the body).
    /// `sigma == 0.0` ⇒ the clean committed Gram. Rows re-normalized to unit norm
    /// after the multiplicative perturbation (crossbar readback renorm).
    fn gram_unit_rows(bank: &HopfieldMemory, sigma: f64, mut noise_seed: u64) -> Vec<Vec<f64>> {
        let n = bank.n_stored;
        let d = bank.d_model;
        let mem = bank.memory.slice(ndarray::s![..n, ..]);
        let rows: Vec<Vec<f64>> = mem
            .outer_iter()
            .map(|r| {
                let mut row: Vec<f64> = r.iter().map(|&x| x as f64).collect();
                if sigma > 0.0 {
                    for v in row.iter_mut() {
                        // Box–Muller-free symmetric uniform jitter scaled to sigma;
                        // deterministic LCG so the test is bit-reproducible.
                        noise_seed = noise_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let u = ((noise_seed >> 33) as u32) as f64 / (u32::MAX as f64); // [0,1)
                        let eps = (u - 0.5) * 2.0 * (3.0f64).sqrt() * sigma; // unit-var → ×sigma
                        *v *= 1.0 + eps; // multiplicative read error
                    }
                }
                let norm = (row.iter().map(|x| x * x).sum::<f64>()).sqrt().max(1e-12);
                for v in row.iter_mut() {
                    *v /= norm;
                }
                row
            })
            .collect();
        let mut g = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in i..n {
                let mut acc = 0.0f64;
                for t in 0..d {
                    acc += rows[i][t] * rows[j][t];
                }
                g[i][j] = acc;
                g[j][i] = acc;
            }
        }
        g
    }

    fn max_dlambda(g_a: &[Vec<f64>], g_b: &[Vec<f64>]) -> f64 {
        let ea = jacobi_eigvals_sorted(g_a.to_vec());
        let eb = jacobi_eigvals_sorted(g_b.to_vec());
        ea.iter()
            .zip(eb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    }

    /// scratch L4 — `n_reads_useful` == ratio² (the wasted-read knee).
    #[test]
    fn n_reads_useful_matches_ratio_squared() {
        assert_eq!(n_reads_useful(1e-4, 1e-3), 100);
        assert_eq!(n_reads_useful(1e-4, 1e-2), 10_000);
        assert_eq!(n_reads_useful(1e-3, 1e-3), 1);
        assert_eq!(n_reads_useful(0.0, 1e-3), 1, "no static floor ⇒ one read");
    }

    /// `sigma_eff` averages ONLY the dynamic half: monotone-decreasing in n_reads,
    /// bounded below by sigma_prog, → sigma_prog as reads grow.
    #[test]
    fn sigma_eff_averages_only_dynamic_half() {
        let (sp, sr) = (1e-3, 1e-3);
        let e1 = sigma_eff_reram(sp, sr, 1);
        let e10 = sigma_eff_reram(sp, sr, 10);
        let e_big = sigma_eff_reram(sp, sr, 1_000_000);
        assert!((e1 - (2.0f64).sqrt() * 1e-3).abs() < 1e-12, "N=1 ⇒ √2·σ");
        assert!(e10 < e1, "more reads ⇒ less effective noise");
        assert!(e10 > sp, "dynamic half never crosses the static floor");
        assert!((e_big - sp).abs() < 1e-6, "N→∞ ⇒ irreducible σ_prog floor");
        assert!(e_big >= sp - 1e-12, "bounded below by σ_prog");
    }

    /// scratch L1 — tau lands strictly INSIDE the measured [disp_floor, gap]
    /// corridor (geomean is the mid-point), with the corridor open (gap > floor).
    #[test]
    fn tau_lands_inside_measured_corridor() {
        // A representative held-out forge gap from the scratch sweep (O(1e-2)).
        let gap = 1.6e-2;
        for &d in &[256usize, 1024, 3380] {
            let se = sigma_eff_reram(7e-4, 7e-4, 1);
            let disp_floor = disp_per_sigma(d) * se;
            let tau = tau_weyl_reram(d, 7e-4, 7e-4, 1, gap);
            assert!(disp_floor < tau, "d={d}: tau must clear the self floor");
            assert!(tau < gap, "d={d}: tau must stay below the forge gap");
            assert!(
                gap / disp_floor >= 19.0,
                "d={d}: corridor must stay ≥19× (firsthand L1)"
            );
        }
    }

    /// scratch L1/L3 — THE decisive falsifier: the round-free Weyl band ACCEPTS
    /// every noisy self-read and REJECTS every imposter body at the ReRAM sigma.
    /// (Self 32/32 in-band, forge 0/32 in-band.) Uses the committed `seeded_bank`
    /// + the self-contained Jacobi oracle (the unlanded `jacobi_eigvals` stand-in).
    #[test]
    fn weyl_band_accepts_self_rejects_forge_at_reram_sigma() {
        let (n, d, soul) = (16usize, 256usize, 0xCC3F7722u64);
        let sigma_prog = 1e-3;

        let bank = seeded_bank(n, d, soul);
        let g_commit = gram_unit_rows(&bank, 0.0, 0); // clean committed spectrum

        // Calibrate the nearest-foreign gap over a handful of imposter seeds
        // (mirrors the anchor's genesis calibration; here a small local sweep).
        let mut nearest_gap = f64::INFINITY;
        for imposter in 0u64..32 {
            let foreign = seeded_bank(n, d, soul ^ (0x1000 + imposter));
            let g_f = gram_unit_rows(&foreign, 0.0, 0);
            nearest_gap = nearest_gap.min(max_dlambda(&g_commit, &g_f));
        }
        let tau = tau_weyl_reram(d, sigma_prog, sigma_prog, 1, nearest_gap);

        // SELF: 32 independent noisy reads of the SAME body — all in-band.
        let mut self_max = 0.0f64;
        for r in 0u64..32 {
            let g_live = gram_unit_rows(&bank, sigma_prog, 0xA11CE ^ r);
            let disp = max_dlambda(&g_commit, &g_live);
            self_max = self_max.max(disp);
            assert!(
                disp <= tau,
                "self read {r} displaced {disp:.3e} must be ≤ tau {tau:.3e}"
            );
        }

        // FORGE: 32 imposter bodies — all out-of-band (rejected).
        let mut forge_min = f64::INFINITY;
        for imposter in 0u64..32 {
            let foreign = seeded_bank(n, d, soul ^ (0x2000 + imposter));
            let g_f = gram_unit_rows(&foreign, 0.0, 0);
            let gap = max_dlambda(&g_commit, &g_f);
            forge_min = forge_min.min(gap);
            assert!(
                gap > tau,
                "imposter {imposter} gap {gap:.3e} must exceed tau {tau:.3e}"
            );
        }

        // The corridor is real and tau splits it (the τ-lock).
        assert!(
            forge_min > self_max,
            "nearest forge {forge_min:.3e} must exceed worst self read {self_max:.3e}"
        );
    }
}
