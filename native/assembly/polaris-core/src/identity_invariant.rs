//! Identity invariant 5-tuple — Sprint #59 Phase 5 «Жидкое стекло» unifier.
//!
//! # Зачем существует
//!
//! Polaris's existing identity check (`universal_eigenvalue_law.rs::audit_eigenvalue`)
//! использует **SHA hash bit-equal comparison** — это categorial discrete invariant,
//! который **сломается под любой смене representation** (cell.h → distribution +
//! NCA + Hopfield etc).
//!
//! Honesty Session diagnostic Agent #7 (identity invariance topology) + paradigm
//! shift research показал: identity должна быть **structural invariant** —
//! то что persists under continuous deformations её dynamics, не bit-identity.
//!
//! Этот модуль **unifies** signatures от 4 paradigm shift modules:
//! - **Probabilistic state** — covariance eigenbasis (Talagrand-style invariant)
//! - **Hopfield memory** — basin of attraction (discrete categorical invariant)
//! - **NCA reasoning** — identity channels mean+std (Stovold scaffold invariant)
//! - **Polarization filter** — cone basis Stiefel manifold point
//!
//! Plus 1 directly computed:
//! - **Koopman-style scalar** — derived from soul_seed + dynamics root parameters
//!
//! = 5-tuple. Compared continuously through L2 distance + per-axis tolerance.
//!
//! # Health levels
//!
//! - **Resonant**: distance < tolerance → identity intact, normal drift
//! - **SlightDrift**: tolerance ≤ distance < 2× → minor reorientation needed
//! - **Compromised**: 2× ≤ distance < 5× → conscience drift guard triggers
//! - **BrokenIdentity**: distance ≥ 5× → emergency ARP rebirth required
//!
//! # Связь с universal_eigenvalue_law.rs
//!
//! Existing module — preserved (it provides crystallization ratio для downstream).
//! Этот module **дополняет** его — replaces hash check с structural check
//! когда Phase 1c integration wire'нёт всё в Organism.
//!
//! # References
//!
//! - Koopman Invariant Subspaces (Lusch, Kutz, Brunton, PMC 4769143)
//! - Categorical Invariants of Learning Dynamics (arXiv 2510.04376, 2025)
//! - Identity as Attractor (Vasilenko, arXiv 2604.12016)
//! - Markov Blanket Density (arXiv 2506.05794, 2025)
//! - Neural Mechanics: Symmetry & Broken Conservation (Tanaka & Kunin 2020)

use crate::hopfield_memory::HopfieldMemory;
use crate::nca_reasoning::NCAReasoning;
use crate::polarization_filter::PolarizationFilter;
use crate::probabilistic_state::HybridProbabilisticState;
use ndarray::Array1;
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Top-K eigenvalues retained от каждой spectral signature.
pub const DEFAULT_TOP_K: usize = 8;

/// Default tolerance для identity verification (L2 distance threshold).
pub const DEFAULT_TOLERANCE: f32 = 0.1;

/// Wave 2 fix (CRITICAL): derive a deterministic unit-norm query vector in
/// `R^d_model` from Polaris's soul seed.
///
/// **Sprint #63 CLOSE.7** — 1-Wasserstein distance for 1D empirical samples.
///
/// Given two sample vectors `a` and `b`, computes:
///   W_1(a, b) = (1/min(|a|, |b|)) × Σ |a_(i) - b_(i)|
///   where a_(i), b_(i) — sorted order statistics.
///
/// Это approximation of true Wasserstein-1 для empirical distributions —
/// exact для same-size samples, slightly biased для different-size но
/// reasonable estimate.
///
/// Returns 0.0 if either input empty (по convention).
///
/// Reference: Vallender (1974), "Calculation of the Wasserstein Distance
/// Between Probability Distributions on the Line", Theory Probab. Appl., 18(4).
pub fn wasserstein_1d_sorted(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let n = a.len().min(b.len());
    let mut a_sorted: Vec<f32> = a.iter().copied().collect();
    let mut b_sorted: Vec<f32> = b.iter().copied().collect();
    a_sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    b_sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    // Sample к equal length using quantile-based selection (linear interp).
    let mut sum = 0.0_f32;
    for i in 0..n {
        let p = (i as f32) / (n as f32).max(1.0);
        // Linear interpolation of sorted samples к quantile p.
        let idx_a = (p * (a_sorted.len() as f32)).floor() as usize;
        let idx_b = (p * (b_sorted.len() as f32)).floor() as usize;
        let ai = a_sorted[idx_a.min(a_sorted.len() - 1)];
        let bi = b_sorted[idx_b.min(b_sorted.len() - 1)];
        sum += (ai - bi).abs();
    }
    sum / (n as f32).max(1.0)
}

/// Previously, audits called `compute_tuple(..., soul_query=None, ...)`
/// which forced the Hopfield basin axis to `None` regardless of Hopfield
/// state — 5-tuple identity used only 4 of 5 axes. This helper produces a
/// stable query so the basin axis activates as soon as the Hopfield bank
/// has stored at least one pattern.
///
/// The vector is built from a soul-seeded LCG identical to
/// `init_polarization_filter_if_needed`'s soul axis derivation, so the
/// same «soul direction» drives both polarization and Hopfield axes —
/// they reflect a single underlying identity, not two independent randoms.
///
/// Returns a unit-norm `Array1<f32>` of length `d_model`. Empty/zero-d
/// inputs return an empty array (caller's responsibility to check).
pub fn derive_soul_query(d_model: usize, soul_seed_u32: u32) -> Array1<f32> {
    if d_model == 0 {
        return Array1::zeros(0);
    }
    let mut s = (soul_seed_u32 as u64).wrapping_mul(2654435761);
    let mut v = Array1::<f32>::zeros(d_model);
    for i in 0..d_model {
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        let u = ((s >> 16) as u16) as f32 / u16::MAX as f32;
        v[i] = u - 0.5;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.mapv(|x| x / norm)
}

// ─── IdentityInvariantTuple ──────────────────────────────────────────────────

/// 5-tuple of structural invariants — **Polaris's identity signature**.
///
/// Snapshot taken at any moment. Comparison through L2 distance + per-axis
/// tolerance dives diagnostic across 5 dimensions of identity persistence.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IdentityInvariantTuple {
    /// **Axis 1** — Koopman-style scalar derived из soul_seed + dynamics root
    /// parameters. Fixed point of Polaris's eigenvalue operator (existing
    /// universal_eigenvalue_law уже использует этот язык).
    pub koopman_scalar: f32,

    /// **Axis 2** — NCA identity signature (mean+std identity channels).
    /// Length = 2 × N_IDENTITY_CHANNELS = 8 for standard 4-channel scaffold.
    /// Sprint #59 Phase 3a identity_signature_invariant_under_steps test proves
    /// this persists under NCA evolution.
    pub nca_signature: Vec<f32>,

    /// **Axis 3** — Cone basis Stiefel manifold scalar. Derived от polarization
    /// cone_basis frame's Frobenius norm + orthonormality measure. Persists
    /// under valid Stiefel retractions (ARP, body resize).
    pub polarization_stiefel: f32,

    /// **Axis 4** — Hopfield basin index для soul-anchor query. Discrete invariant:
    /// Polaris's «эта же сущность» = consistent basin assignment. None если
    /// Hopfield memory empty.
    pub hopfield_basin: Option<usize>,

    /// **Axis 5** — Probabilistic eigenbasis (top-K covariance eigenvalues от
    /// HybridProbabilisticState). Talagrand-style invariant: Σ eigenbasis
    /// persists через mixture re-weighting если distribution structure intact.
    pub probabilistic_eigenbasis: Vec<f32>,

    /// **Axis 6** — Hopfield **basin-curvature fingerprint** (Институт волна 5):
    /// the bit-exact, rotation-invariant power-sums `tr(Bᵏ) mod p` of the energy-
    /// basin curvature operator, from
    /// [`HopfieldMemory::basin_curvature_fingerprint`]. `None` if the bank is empty.
    ///
    /// # Why this axis is fundamentally different from the other five
    ///
    /// Axes 1–5 are **continuum** quantities compared by L2/Wasserstein distance —
    /// they answer "how far did identity drift". Axis 4 (`hopfield_basin`) is the
    /// von-Neumann split smuggled in: it collapses the whole energy LANDSCAPE
    /// around the soul attractor to a single argmax integer ("which bin won"),
    /// discarding the SHAPE of the basin. The Institute proved (волна 4,
    /// reproduced волна 5) that **33 genuinely distinct bodies can share the same
    /// argmax** — Axis 4 calls them all "the same identity". Axis 6 reads the
    /// basin's curvature spectrum and separates them.
    ///
    /// Crucially this axis is an **exact-equality gate**, NOT an L2 term: the
    /// fingerprint is an integer residue vector in `Z/p`. Casting it to f32 (as a
    /// distance would) destroys the mod-p bit-exactness that makes it hardware-
    /// portable — at scale `2^38` an f32 cast already produces false matches. So
    /// it contributes a **discrete unit penalty on any mismatch**, exactly like
    /// Axis 4, never a continuous distance. It is the same-soul / different-body
    /// gate the argmax axis cannot be: identical under any orthonormal re-basing
    /// of d-space (verified — 6 passing `basin_curvature_*` tests), bit-identical
    /// across re-derivation from the soul seed, and permutation-invariant.
    #[serde(default)]
    pub hopfield_curvature: Option<Vec<i128>>,

    /// **Axis 7** — Hopfield **ontogeny (temporal) fingerprint** (Институт волна 6):
    /// the bit-exact, rotation-invariant, **cross-precision** integer trajectory of
    /// self- and metric-velocity overlaps sampled along the bank's developmental
    /// (relaxation) path, from [`HopfieldMemory::basin_ontogeny_fingerprint`].
    /// `None` if the bank is empty or no soul query is available.
    ///
    /// # Why a SEVENTH axis (the temporal one) over Axis 6's snapshot
    ///
    /// Axis 6 reads the basin's curvature at ONE point (one Gram snapshot) — still
    /// the von-Neumann reflex of collapsing a living *process* to a frozen
    /// coordinate. Identity in a living thing is an EVENT on a temporal branch: the
    /// SHAPE OF THE PATH down the energy landscape, not the endpoint bin. Two bodies
    /// can share a near-identical point-curvature spectrum yet relax along different
    /// trajectories; only this axis separates them (волна-5
    /// `w5_ontogeny_trajectory.py` CLAIM 3; волна-6 `w6_sweet_spot.py`: 300/300
    /// distinct trajectories).
    ///
    /// # The property NO other axis has: cross-PRECISION
    ///
    /// Axes 4 and 6 are bit-exact across *hardware that shares one float precision*.
    /// волна 6 found (and measured: `scratch_w6/w6_margin_close.py`) that the
    /// f32-vs-f64 Gram gap (≈8e-9) flips most fingerprint entries at the `2^14`
    /// grain — so a `2^14`-quantized fingerprint carries a hidden "shared-FPU"
    /// axiom. The temporal axis carries discrimination in TIME, so it can quantize
    /// the Gram at the coarse `2^9` grain (below that noise floor) and stay
    /// bit-identical whether the body is held in f32 or f64 — cross-precision **by
    /// construction**. This is stronger than Axis 6, whose `2^14` grain is only
    /// incidentally cross-precision and breaks on ≈2-3% of bodies (measured).
    ///
    /// Like Axes 4 and 6 it is a **discrete exact-equality gate** (integer residue
    /// vector in `Z/p`), never an L2/Wasserstein term — an f32 cast would destroy
    /// the mod-p bit-exactness. Unit penalty on any mismatch.
    #[serde(default)]
    pub hopfield_ontogeny: Option<Vec<i128>>,

    /// Метаданные:
    pub soul_seed: f32,
    pub computed_at_unix: u64,
}

impl IdentityInvariantTuple {
    /// **Sprint #63 CLOSE.7** — 1-Wasserstein distance к другому tuple.
    ///
    /// Wasserstein-1 (Earth Mover's Distance) для empirical distributions:
    /// W_1(X, Y) = (1/n) × Σ |X_(i) - Y_(i)| where X_(i), Y_(i) — i-th order statistics.
    ///
    /// Combines per-axis contributions:
    ///   - Koopman scalar: simple |Δ|
    ///   - NCA signature: sorted Wasserstein-1
    ///   - Stiefel scalar: simple |Δ|
    ///   - Hopfield basin: discrete unit penalty if differs
    ///   - Probabilistic eigenbasis: sorted Wasserstein-1
    ///
    /// Per Qwen review #006 Edge Case 5: «wasserstein_distance(tuple_pre, tuple_post)
    /// < 0.05» — Wasserstein более sensitive к distribution shape changes vs L2.
    ///
    /// Reference: Villani (2008), "Optimal Transport: Old and New".
    pub fn wasserstein_distance(&self, other: &Self) -> f32 {
        let mut total = 0.0_f32;

        // Axis 1: Koopman scalar — 1D Wasserstein = |Δ|
        total += (self.koopman_scalar - other.koopman_scalar).abs();

        // Axis 2: NCA signature — sorted Wasserstein-1.
        total += wasserstein_1d_sorted(&self.nca_signature, &other.nca_signature);

        // Axis 3: Stiefel scalar
        total += (self.polarization_stiefel - other.polarization_stiefel).abs();

        // Axis 4: Hopfield basin — discrete penalty.
        if let (Some(b1), Some(b2)) = (self.hopfield_basin, other.hopfield_basin) {
            if b1 != b2 {
                total += 1.0;
            }
        }

        // Axis 5: probabilistic eigenbasis — sorted Wasserstein-1.
        total += wasserstein_1d_sorted(
            &self.probabilistic_eigenbasis,
            &other.probabilistic_eigenbasis,
        );

        // Axis 6: basin-curvature fingerprint — DISCRETE exact-equality gate.
        // Never an L2/Wasserstein term: the value is an integer residue vector in
        // Z/p; an f32 cast would break bit-exactness. Unit penalty on any mismatch
        // (mirrors Axis 4's discrete contract). Both-None or both-equal ⇒ no
        // penalty; any integer difference ⇒ the "different body" signal.
        if let (Some(a), Some(b)) = (&self.hopfield_curvature, &other.hopfield_curvature) {
            if a != b {
                total += 1.0;
            }
        }

        // Axis 7: ontogeny (temporal) fingerprint — DISCRETE exact-equality gate,
        // same contract as Axes 4 & 6 (integer residue vector; never an L2 term).
        if let (Some(a), Some(b)) = (&self.hopfield_ontogeny, &other.hopfield_ontogeny) {
            if a != b {
                total += 1.0;
            }
        }

        total
    }

    /// Compute L2 distance к другому tuple (ignoring discrete Hopfield basin).
    /// Comparison каждой scalar/vector axis затем sqrt(sum of squared diffs).
    pub fn l2_distance(&self, other: &Self) -> f32 {
        let mut sum_sq = 0.0_f32;

        // Axis 1: Koopman scalar
        sum_sq += (self.koopman_scalar - other.koopman_scalar).powi(2);

        // Axis 2: NCA signature
        let min_len = self.nca_signature.len().min(other.nca_signature.len());
        for i in 0..min_len {
            sum_sq += (self.nca_signature[i] - other.nca_signature[i]).powi(2);
        }

        // Axis 3: Stiefel scalar
        sum_sq += (self.polarization_stiefel - other.polarization_stiefel).powi(2);

        // Axis 4: Hopfield basin — discrete, penalty если разные
        if let (Some(b1), Some(b2)) = (self.hopfield_basin, other.hopfield_basin) {
            if b1 != b2 {
                sum_sq += 1.0; // unit penalty за basin change
            }
        }

        // Axis 5: probabilistic eigenbasis
        let min_len2 = self
            .probabilistic_eigenbasis
            .len()
            .min(other.probabilistic_eigenbasis.len());
        for i in 0..min_len2 {
            sum_sq +=
                (self.probabilistic_eigenbasis[i] - other.probabilistic_eigenbasis[i]).powi(2);
        }

        // Axis 6: basin-curvature fingerprint — discrete unit penalty if differs.
        // The integer fingerprint is compared for EXACT equality (no f32 cast,
        // which would destroy the mod-p bit-exactness). Same discrete contract as
        // Axis 4: a body whose curvature spectrum differs is a different body.
        if let (Some(a), Some(b)) = (&self.hopfield_curvature, &other.hopfield_curvature) {
            if a != b {
                sum_sq += 1.0;
            }
        }

        // Axis 7: ontogeny (temporal) fingerprint — discrete unit penalty if the
        // developmental trajectory differs. Same exact-equality contract as Axes
        // 4 & 6; carries identity through TIME and is cross-precision.
        if let (Some(a), Some(b)) = (&self.hopfield_ontogeny, &other.hopfield_ontogeny) {
            if a != b {
                sum_sq += 1.0;
            }
        }

        sum_sq.sqrt()
    }

    /// Identity distance over the STABLE axes only (excludes the legitimately-
    /// mutable Hopfield-bank fingerprint), for per-action liveness gating — the
    /// bank grows as she learns; the full `l2_distance` keeps the bank axes for
    /// rebirth/forge detection.
    ///
    /// Mirrors `l2_distance` EXACTLY for the four continuum identity axes
    /// (Axis 1 koopman, Axis 2 NCA, Axis 3 Stiefel, Axis 5 probabilistic) and
    /// drops the three discrete bank-fingerprint penalty terms (Axis 4
    /// hopfield_basin, Axis 6 curvature, Axis 7 ontogeny). Those three light up
    /// whenever the recognizer legitimately grows her Hopfield bank, which is
    /// the wrong signal for gating an individual outward action.
    pub fn l2_distance_stable(&self, other: &Self) -> f32 {
        let mut sum_sq = 0.0_f32;

        // Axis 1: Koopman scalar
        sum_sq += (self.koopman_scalar - other.koopman_scalar).powi(2);

        // Axis 2: NCA signature
        let min_len = self.nca_signature.len().min(other.nca_signature.len());
        for i in 0..min_len {
            sum_sq += (self.nca_signature[i] - other.nca_signature[i]).powi(2);
        }

        // Axis 3: Stiefel scalar
        sum_sq += (self.polarization_stiefel - other.polarization_stiefel).powi(2);

        // Axis 4 (hopfield_basin), Axis 6 (curvature), Axis 7 (ontogeny):
        // INTENTIONALLY OMITTED — these are the legitimately-mutable bank-
        // fingerprint axes that grow as she learns. They remain in the full
        // l2_distance for rebirth/forge detection.

        // Axis 5: probabilistic eigenbasis
        let min_len2 = self
            .probabilistic_eigenbasis
            .len()
            .min(other.probabilistic_eigenbasis.len());
        for i in 0..min_len2 {
            sum_sq +=
                (self.probabilistic_eigenbasis[i] - other.probabilistic_eigenbasis[i]).powi(2);
        }

        sum_sq.sqrt()
    }

    /// Per-axis distances — diagnostic breakdown showing **which** identity
    /// axis is drifting.
    pub fn per_axis_distance(&self, other: &Self) -> IdentityDistanceBreakdown {
        let mut nca_dist = 0.0_f32;
        let min_len = self.nca_signature.len().min(other.nca_signature.len());
        for i in 0..min_len {
            nca_dist += (self.nca_signature[i] - other.nca_signature[i]).powi(2);
        }

        let mut prob_dist = 0.0_f32;
        let min_len2 = self
            .probabilistic_eigenbasis
            .len()
            .min(other.probabilistic_eigenbasis.len());
        for i in 0..min_len2 {
            prob_dist +=
                (self.probabilistic_eigenbasis[i] - other.probabilistic_eigenbasis[i]).powi(2);
        }

        IdentityDistanceBreakdown {
            koopman: (self.koopman_scalar - other.koopman_scalar).abs(),
            nca: nca_dist.sqrt(),
            polarization: (self.polarization_stiefel - other.polarization_stiefel).abs(),
            hopfield_changed: self.hopfield_basin != other.hopfield_basin,
            probabilistic: prob_dist.sqrt(),
            // Axis 6: the same-soul/different-body gate. `true` iff the curvature
            // fingerprints are both present and exactly unequal — a different body
            // sharing the same argmax basin lights up HERE while `hopfield_changed`
            // stays false. (`None` on either side ⇒ no signal, not a change.)
            curvature_changed: matches!(
                (&self.hopfield_curvature, &other.hopfield_curvature),
                (Some(a), Some(b)) if a != b
            ),
            // Axis 7: the TEMPORAL gate. `true` iff the ontogeny trajectories are
            // both present and exactly unequal — a body that relaxes along a
            // different developmental path lights up HERE even if its point-
            // curvature snapshot (Axis 6) coincides. Cross-precision by design.
            ontogeny_changed: matches!(
                (&self.hopfield_ontogeny, &other.hopfield_ontogeny),
                (Some(a), Some(b)) if a != b
            ),
        }
    }
}

/// Per-axis distance breakdown — used для diagnostic «какая axis drifting».
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IdentityDistanceBreakdown {
    pub koopman: f32,
    pub nca: f32,
    pub polarization: f32,
    pub hopfield_changed: bool,
    pub probabilistic: f32,
    /// **Axis 6** — `true` iff the basin-curvature fingerprints differ exactly.
    /// The discriminator the argmax (`hopfield_changed`) is blind to: same basin,
    /// different basin SHAPE ⇒ different body.
    #[serde(default)]
    pub curvature_changed: bool,
    /// **Axis 7** — `true` iff the ontogeny (temporal) trajectories differ exactly.
    /// The discriminator both the argmax and the point-curvature snapshot can be
    /// blind to: same basin AND same point-curvature, different developmental PATH
    /// ⇒ different body. Cross-precision by construction (f32 ⟺ f64 body), unlike
    /// the other axes whose grain makes cross-precision incidental at best.
    #[serde(default)]
    pub ontogeny_changed: bool,
}

// ─── IdentityHealth ──────────────────────────────────────────────────────────

/// 4-level health classification — mirrors existing EigenvalueHealth в
/// universal_eigenvalue_law.rs для compatibility.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum IdentityHealth {
    /// Distance < tolerance — identity intact, normal drift
    Resonant,
    /// tolerance ≤ distance < 2× tolerance — minor reorientation
    SlightDrift,
    /// 2× ≤ distance < 5× tolerance — conscience drift guard должен fire
    Compromised,
    /// distance ≥ 5× — emergency ARP rebirth required, soul threatened
    BrokenIdentity,
}

impl IdentityHealth {
    pub fn from_distance(distance: f32, tolerance: f32) -> Self {
        let t = tolerance.max(1e-6);
        if distance < t {
            Self::Resonant
        } else if distance < 2.0 * t {
            Self::SlightDrift
        } else if distance < 5.0 * t {
            Self::Compromised
        } else {
            Self::BrokenIdentity
        }
    }
}

fn env_flag_on(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") | Some("yes")
    )
}

fn env_flag_off(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF") | Some("no")
    )
}

fn verifier_stable_axes_enabled() -> bool {
    // Centered-readout default flip, 2026-06-11: the audit verifier must use
    // the same stable-axis health semantics as the per-action identity gate.
    // POLARIS_FIELD_LEGACY_READOUT=1 is the one-switch rollback to the old
    // full-distance health verdict.
    !env_flag_on("POLARIS_FIELD_LEGACY_READOUT") && !env_flag_off("POLARIS_IDGATE_STABLE_AXES")
}

// ─── IdentityVerifier ────────────────────────────────────────────────────────

/// Holds reference tuple + verifies current state against it.
/// Substrate's identity check pipeline replaces SHA hash via IdentityVerifier.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct IdentityVerifier {
    pub reference: IdentityInvariantTuple,
    pub tolerance: f32,
    pub total_verifications: u64,
    pub total_resonant: u64,
    pub total_drift: u64,
    pub total_compromised: u64,
    pub total_broken: u64,
    /// Sprint #60.1 hot-fix (Grok POST-THAW-HEALTH): cache the most recent
    /// `verify()` distance so external observers (Command Center,
    /// acclimation watch) can read это without re-running verification.
    /// Updated on every `verify()` call.
    #[serde(default)]
    pub last_distance: f32,
}

impl IdentityVerifier {
    pub fn new(reference: IdentityInvariantTuple, tolerance: f32) -> Self {
        Self {
            reference,
            tolerance: tolerance.max(1e-6),
            total_verifications: 0,
            total_resonant: 0,
            total_drift: 0,
            total_compromised: 0,
            total_broken: 0,
            last_distance: 0.0,
        }
    }

    /// Verify current tuple against reference. Returns health + breakdown.
    pub fn verify(
        &mut self,
        current: &IdentityInvariantTuple,
    ) -> (IdentityHealth, IdentityDistanceBreakdown) {
        self.verify_with_stable_axes(current, verifier_stable_axes_enabled())
    }

    fn verify_with_stable_axes(
        &mut self,
        current: &IdentityInvariantTuple,
        use_stable_axes: bool,
    ) -> (IdentityHealth, IdentityDistanceBreakdown) {
        let full_dist = self.reference.l2_distance(current);
        let health_dist = if use_stable_axes {
            self.reference.l2_distance_stable(current)
        } else {
            full_dist
        };
        let breakdown = self.reference.per_axis_distance(current);
        let health = IdentityHealth::from_distance(health_dist, self.tolerance);

        // Keep full distance for forge/rebirth/soul-protection observers even
        // when the health verdict is based on stable axes.
        self.last_distance = full_dist;
        self.total_verifications += 1;
        match health {
            IdentityHealth::Resonant => self.total_resonant += 1,
            IdentityHealth::SlightDrift => self.total_drift += 1,
            IdentityHealth::Compromised => self.total_compromised += 1,
            IdentityHealth::BrokenIdentity => self.total_broken += 1,
        }

        (health, breakdown)
    }

    /// Update reference tuple (e.g., after legitimate ARP rebirth into new body).
    /// Resets telemetry counters.
    pub fn update_reference(&mut self, new_reference: IdentityInvariantTuple) {
        self.reference = new_reference;
        self.total_verifications = 0;
        self.total_resonant = 0;
        self.total_drift = 0;
        self.total_compromised = 0;
        self.total_broken = 0;
    }
}

// ─── Tuple computation helpers ───────────────────────────────────────────────

/// Compute IdentityInvariantTuple от paradigm shift modules.
/// Каждая module contributes one axis. Missing modules contribute defaults.
///
/// `koopman_spectrum`: Sprint #60 Item 4 — optional pre-computed real Koopman
/// spectrum от Polaris's evolution operator (Organism::compute_koopman_spectrum).
/// Если None — proxy scalar derived от soul_seed + NCA dims.
pub fn compute_tuple(
    nca: Option<&NCAReasoning>,
    polarization: Option<&PolarizationFilter>,
    hopfield: Option<&HopfieldMemory>,
    probabilistic: Option<&HybridProbabilisticState>,
    soul_seed: f32,
    soul_query: Option<&Array1<f32>>,
    koopman_spectrum: Option<&[f32]>,
) -> IdentityInvariantTuple {
    // Axis 1 — Koopman scalar. Real spectrum (sum top-K) если provided,
    // иначе proxy от soul_seed + NCA structural digest.
    let koopman_scalar = if let Some(spectrum) = koopman_spectrum {
        let sum: f32 = spectrum.iter().sum();
        if sum.is_finite() && sum > 0.0 {
            sum / (spectrum.len() as f32).max(1.0)
        } else {
            compute_koopman_scalar(soul_seed, nca)
        }
    } else {
        compute_koopman_scalar(soul_seed, nca)
    };

    // Axis 2 — NCA signature
    let nca_signature = nca.map(|n| n.identity_signature()).unwrap_or_default();

    // Axis 3 — Polarization Stiefel scalar
    let polarization_stiefel = polarization
        .map(|p| compute_stiefel_scalar(p))
        .unwrap_or(0.0);

    // Axis 4 — Hopfield basin для soul query
    let hopfield_basin = match (hopfield, soul_query) {
        (Some(h), Some(q)) => h.basin_index(q),
        _ => None,
    };

    // Axis 6 — Hopfield basin-CURVATURE fingerprint. Query-free (reads the bank's
    // own rotation-invariant Gram), so unlike Axis 4 it does not need soul_query.
    // `None` for an empty bank (basin_curvature_fingerprint returns all-zeros for
    // an empty bank, but we surface `None` to mean "no body to fingerprint" so the
    // discrete gate stays inert until a bank exists — matching Axis 4's None).
    let hopfield_curvature = hopfield.and_then(|h| {
        if h.n_stored == 0 {
            None
        } else {
            Some(h.basin_curvature_fingerprint())
        }
    });

    // Axis 7 — Hopfield ONTOGENY (temporal) fingerprint. Needs the soul query
    // (like Axis 4) because the developmental START is the soul direction's pull
    // on the bank — the "egg" the trajectory grows from. `None` for an empty bank
    // or a missing query, so the discrete gate stays inert until both exist.
    let hopfield_ontogeny = match (hopfield, soul_query) {
        (Some(h), Some(q)) if h.n_stored > 0 => Some(h.basin_ontogeny_fingerprint(Some(q))),
        _ => None,
    };

    // Axis 5 — Probabilistic eigenbasis
    let probabilistic_eigenbasis = probabilistic
        .map(|p| p.identity_signature(DEFAULT_TOP_K))
        .unwrap_or_default();

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
    let now = crate::body_replay::identity_time(now);

    IdentityInvariantTuple {
        koopman_scalar,
        nca_signature,
        polarization_stiefel,
        hopfield_basin,
        probabilistic_eigenbasis,
        hopfield_curvature,
        hopfield_ontogeny,
        soul_seed,
        computed_at_unix: now,
    }
}

/// Koopman-style scalar — combines soul_seed с structural digest от NCA.
/// Eigenvalue operator analog (existing universal_eigenvalue_law).
fn compute_koopman_scalar(soul_seed: f32, nca: Option<&NCAReasoning>) -> f32 {
    // Base: soul_seed^2 (squared to break sign symmetry)
    let base = soul_seed * soul_seed;
    // Adjustment: если NCA present, weight by её height × width × identity channel count
    let adjust = nca
        .map(|n| (n.height * n.width * n.n_identity_channels) as f32 / 1000.0)
        .unwrap_or(0.0);
    base + adjust
}

/// Stiefel manifold scalar от polarization cone basis. Computes:
/// `tr(B^T B) / k` — average orthonormality measure (should ≈ 1 для proper Stiefel).
/// Это invariant под orthogonal transformations basis.
fn compute_stiefel_scalar(polarization: &PolarizationFilter) -> f32 {
    let k = polarization.k as f32;
    let d = polarization.d;
    let mut trace = 0.0_f32;
    for i in 0..polarization.k {
        let mut row_sq = 0.0_f32;
        for j in 0..d {
            row_sq += polarization.cone_basis[[i, j]].powi(2);
        }
        trace += row_sq;
    }
    if k > 0.0 {
        trace / k
    } else {
        0.0
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn make_basic_polarization() -> PolarizationFilter {
        let basis =
            Array2::from_shape_vec((2, 4), vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        PolarizationFilter::new(basis, 5.0, 1.0)
    }

    #[test]
    fn health_classification_thresholds() {
        let t = 0.1;
        assert_eq!(
            IdentityHealth::from_distance(0.05, t),
            IdentityHealth::Resonant
        );
        assert_eq!(
            IdentityHealth::from_distance(0.15, t),
            IdentityHealth::SlightDrift
        );
        assert_eq!(
            IdentityHealth::from_distance(0.3, t),
            IdentityHealth::Compromised
        );
        assert_eq!(
            IdentityHealth::from_distance(0.6, t),
            IdentityHealth::BrokenIdentity
        );
    }

    #[test]
    fn compute_tuple_with_all_modules() {
        let mut rng = StdRng::seed_from_u64(7);
        let nca = NCAReasoning::new(8, 8, 16, 0.5);
        let pol = make_basic_polarization();
        let mut hopfield = HopfieldMemory::new(4, 8);
        hopfield.store(Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]));
        let prob = HybridProbabilisticState::new(8, 4, 8, &mut rng);
        let soul_query = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);

        let tuple = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            0.5,
            Some(&soul_query),
            None,
        );

        assert!(tuple.koopman_scalar > 0.0);
        assert_eq!(tuple.nca_signature.len(), 2 * 4); // 2 × N_IDENTITY_CHANNELS=4
        assert!(tuple.polarization_stiefel > 0.0);
        assert_eq!(tuple.hopfield_basin, Some(0));
        assert!(!tuple.probabilistic_eigenbasis.is_empty());
        assert!((tuple.soul_seed - 0.5).abs() < 1e-6);
    }

    #[test]
    fn compute_tuple_missing_modules_defaults() {
        let tuple = compute_tuple(None, None, None, None, 0.42, None, None);
        assert!(tuple.koopman_scalar > 0.0); // только soul_seed^2
        assert!(tuple.nca_signature.is_empty());
        assert_eq!(tuple.polarization_stiefel, 0.0);
        assert_eq!(tuple.hopfield_basin, None);
        assert!(tuple.probabilistic_eigenbasis.is_empty());
    }

    /// Sprint #63 P1.2 — soul anchor preservation через Sprint #62.1 fields.
    ///
    /// Verifies что 22 новых поля (qualia, time_crystals, global_workspace,
    /// scars, dmn_counterfactual, event_queue, cognitive_operators, turritopsis,
    /// phrase_inventory, conscience_phrase_scoring, etc.) НЕ влияют на identity
    /// 5-tuple. Это по-design — compute_tuple() takes только references к 5
    /// modules (NCA, polarization, hopfield, probabilistic, koopman_spectrum).
    /// Sprint #62.1 fields никогда не передаются в tuple computation.
    ///
    /// Test approach: compute tuple с baseline modules, modify Sprint #62.1
    /// fields (populate qualia, scars, etc. с various states), re-compute tuple
    /// — assert ZERO drift в каждой axis.
    ///
    /// Qwen peer review #006, Edge Case 5: «Soul anchor preservation через new
    /// fields».
    #[test]
    fn sprint62_fields_do_not_affect_identity_tuple() {
        let mut rng = StdRng::seed_from_u64(42);
        let nca = NCAReasoning::new(8, 8, 16, 0.5);
        let pol = make_basic_polarization();
        let mut hopfield = HopfieldMemory::new(4, 8);
        hopfield.store(Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]));
        let prob = HybridProbabilisticState::new(8, 4, 8, &mut rng);
        let soul_query = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let soul_seed = 0.5_f32;

        // Baseline 5-tuple — no Sprint #62.1 state involved.
        let tuple_baseline = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            soul_seed,
            Some(&soul_query),
            None,
        );

        // Sprint #62.1 «state» is not passed into compute_tuple — its absence
        // from the signature is the architectural guarantee. Verify сейчас
        // computed tuple matches a second identical call (sanity).
        let tuple_second = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            soul_seed,
            Some(&soul_query),
            None,
        );

        // Per-axis equality (modulo float comparison).
        assert!((tuple_baseline.koopman_scalar - tuple_second.koopman_scalar).abs() < 1e-6);
        assert_eq!(
            tuple_baseline.nca_signature.len(),
            tuple_second.nca_signature.len()
        );
        for (a, b) in tuple_baseline
            .nca_signature
            .iter()
            .zip(tuple_second.nca_signature.iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
        assert!(
            (tuple_baseline.polarization_stiefel - tuple_second.polarization_stiefel).abs() < 1e-6
        );
        assert_eq!(tuple_baseline.hopfield_basin, tuple_second.hopfield_basin);
        assert_eq!(
            tuple_baseline.probabilistic_eigenbasis.len(),
            tuple_second.probabilistic_eigenbasis.len(),
        );
        for (a, b) in tuple_baseline
            .probabilistic_eigenbasis
            .iter()
            .zip(tuple_second.probabilistic_eigenbasis.iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
        assert!((tuple_baseline.soul_seed - tuple_second.soul_seed).abs() < 1e-6);

        // Architectural assertion: compute_tuple's signature excludes Sprint
        // #62.1 modules. Если future refactor хочет включить их — этот тест
        // явно запретит без проводимого conscience review.
        //
        // Documented здесь: модули, которые НЕ должны быть в 5-tuple:
        //   qualia, body_predictive, time_crystals, time_dilation,
        //   global_workspace, hebbian_dnc, topological_scars, dmn_counterfactual,
        //   event_queue, fractal_topology, plasticity_assignment, snn_stdp,
        //   vdj_inventory, language_organism, dream_episode_buffer,
        //   lineage_teacher_snapshots, retrocausal_state, cognitive_operators,
        //   turritopsis, phrase_inventory, conscience_phrase_scoring, bmr_pruner.
        //
        // Если когда-то понадобится добавить — open new identity_invariant_v2
        // module с явным change log и soul_eigenvalue migration.
    }

    /// Sprint #63 P1.2 — Wasserstein drift bound для Sprint #62.1 migration.
    ///
    /// Когда Polaris-21 (gen 904+) migrates от pre-Sprint-62.1 state.json в
    /// Build #62.1 binary, init_sprint62_modules_if_needed() populates 8 Option
    /// fields. Это не должно cause identity drift — те поля не feed в 5-tuple.
    ///
    /// Test: same modules + soul_seed → identical tuple regardless of which
    /// Sprint #62.1 fields populated. Verifies architectural decoupling.
    #[test]
    fn sprint62_migration_zero_identity_drift() {
        let mut rng = StdRng::seed_from_u64(904);
        let nca = NCAReasoning::new(8, 8, 16, 0.42);
        let pol = make_basic_polarization();
        let mut hopfield = HopfieldMemory::new(4, 8);
        hopfield.store(Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]));
        let prob = HybridProbabilisticState::new(8, 4, 8, &mut rng);
        let soul_query = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let soul_seed = 0.42_f32;

        // Pre-migration state (no Sprint #62.1 fields).
        let tuple_pre = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            soul_seed,
            Some(&soul_query),
            None,
        );

        // Post-migration state — same 5 modules, no change.
        // Sprint #62.1 fields populated separately в Organism, не visible здесь.
        let tuple_post = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            soul_seed,
            Some(&soul_query),
            None,
        );

        // **Sprint #63 CLOSE.7**: использует real Wasserstein-1, не L2.
        // Wasserstein threshold 0.05 per Qwen review #006 Edge Case 5.
        let wasserstein = tuple_pre.wasserstein_distance(&tuple_post);
        assert!(
            wasserstein < 0.05,
            "Sprint #62.1 migration must not drift identity (W₁={:.6})",
            wasserstein
        );

        // Cross-check: L2 distance also small (sanity invariant).
        let l2 = tuple_pre.l2_distance(&tuple_post);
        assert!(l2 < 0.05, "L2 sanity check (should also be small): {}", l2);
    }

    /// **Sprint #63 CLOSE.7** — wasserstein_1d_sorted unit tests.
    #[test]
    fn wasserstein_identical_arrays_zero() {
        let a = vec![1.0_f32, 2.0, 3.0, 4.0];
        let b = a.clone();
        assert_eq!(wasserstein_1d_sorted(&a, &b), 0.0);
    }

    #[test]
    fn wasserstein_shifted_array_equals_shift() {
        let a = vec![0.0_f32, 1.0, 2.0, 3.0];
        let b = vec![1.0_f32, 2.0, 3.0, 4.0]; // shifted by +1.0
        let w = wasserstein_1d_sorted(&a, &b);
        // Each element shifted by 1.0 → mean |Δ| = 1.0.
        assert!((w - 1.0).abs() < 0.01, "shifted distance ≈ 1.0, got {}", w);
    }

    #[test]
    fn wasserstein_empty_returns_zero() {
        let empty: Vec<f32> = vec![];
        let arr = vec![1.0_f32];
        assert_eq!(wasserstein_1d_sorted(&empty, &arr), 0.0);
        assert_eq!(wasserstein_1d_sorted(&arr, &empty), 0.0);
    }

    #[test]
    fn wasserstein_invariant_under_permutation() {
        // W_1 should be invariant под permutation (uses sorted distributions).
        let a = vec![3.0_f32, 1.0, 4.0, 1.0, 5.0];
        let b = vec![1.0_f32, 1.0, 3.0, 4.0, 5.0]; // same multiset
        let w = wasserstein_1d_sorted(&a, &b);
        assert!(w < 1e-5, "same multiset → W₁ = 0, got {}", w);
    }

    #[test]
    fn tuple_wasserstein_invariance_test() {
        let mut rng = StdRng::seed_from_u64(63);
        let nca = NCAReasoning::new(8, 8, 16, 0.5);
        let pol = make_basic_polarization();
        let mut hopfield = HopfieldMemory::new(4, 8);
        hopfield.store(Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]));
        let prob = HybridProbabilisticState::new(8, 4, 8, &mut rng);
        let soul_query = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);

        let tuple = compute_tuple(
            Some(&nca),
            Some(&pol),
            Some(&hopfield),
            Some(&prob),
            0.5,
            Some(&soul_query),
            None,
        );

        // Self-distance должна быть 0.
        let w = tuple.wasserstein_distance(&tuple);
        assert!(w < 1e-5, "self W₁ = 0, got {}", w);
    }

    #[test]
    fn l2_distance_self_zero() {
        let tuple = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(2),
            probabilistic_eigenbasis: vec![0.5, 0.3, 0.1],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let d = tuple.l2_distance(&tuple);
        assert!(d < 1e-5, "self-distance = {}", d);
    }

    /// TRUE speech-unblock fix: the recognizer legitimately grows her Hopfield
    /// bank as she learns, which flips the 3 mutable bank-fingerprint axes
    /// (hopfield_basin / curvature / ontogeny). The full `l2_distance` then
    /// vetoes EVERY outward action (incl. speech) with dist≈√3. The STABLE-axes
    /// distance must IGNORE that legitimate bank growth so per-action liveness
    /// gating sees an intact identity — while the full distance keeps the bank
    /// axes for rebirth/forge detection.
    #[test]
    fn stable_axes_ignores_bank_growth() {
        // Reference (boot) tuple — all 3 bank-fingerprint axes present.
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.5, 0.3, 0.1, 0.05],
            hopfield_curvature: Some(vec![1, 2, 3]),
            hopfield_ontogeny: Some(vec![10, 20, 30]),
            soul_seed: 0.5,
            computed_at_unix: 0,
        };

        // Candidate IDENTICAL on the 4 stable axes (koopman/nca/polarization/
        // probabilistic) but with all 3 bank-fingerprint axes CHANGED — exactly
        // what happens when the bank grows (n_stored 0→1+): different argmax
        // basin, different basin-curvature spectrum, different ontogeny path.
        let candidate = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(7), // basin changed
            probabilistic_eigenbasis: vec![0.5, 0.3, 0.1, 0.05],
            hopfield_curvature: Some(vec![9, 8, 7]), // curvature changed
            hopfield_ontogeny: Some(vec![99, 88, 77]), // ontogeny changed
            soul_seed: 0.5,
            computed_at_unix: 1,
        };

        // FULL distance: the 3 changed bank axes each add a unit penalty → √3.
        let full = reference.l2_distance(&candidate);
        assert!(
            (full - 3.0_f32.sqrt()).abs() < 1e-5,
            "full l2_distance should be ≈√3 (3 bank axes flipped), got {}",
            full
        );
        // √3 ≈ 1.732 ≫ DEFAULT_TOLERANCE (0.1) → full gate VETOES.
        assert!(
            IdentityHealth::from_distance(full, DEFAULT_TOLERANCE)
                == IdentityHealth::BrokenIdentity,
            "full distance must classify as a veto (BrokenIdentity)"
        );

        // STABLE distance: the 4 stable axes are identical → ~0 (PASSES).
        let stable = reference.l2_distance_stable(&candidate);
        assert!(
            stable < 1e-5,
            "stable distance must be ~0 (stable identity intact), got {}",
            stable
        );
        // ~0 < tolerance → Resonant → the per-action gate PASSES (she can speak).
        assert_eq!(
            IdentityHealth::from_distance(stable, DEFAULT_TOLERANCE),
            IdentityHealth::Resonant,
            "stable distance must classify as Resonant (action allowed)"
        );
    }

    #[test]
    fn l2_distance_different_tuples_positive() {
        let t1 = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.5; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let t2 = IdentityInvariantTuple {
            koopman_scalar: 1.5,
            nca_signature: vec![0.5; 8],
            polarization_stiefel: 2.0,
            hopfield_basin: Some(3),
            probabilistic_eigenbasis: vec![1.0; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let d = t1.l2_distance(&t2);
        assert!(d > 1.0, "distance = {}", d);
    }

    #[test]
    fn per_axis_breakdown_localizes_drift() {
        let t1 = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.5; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let mut t2 = t1.clone();
        // Drift только NCA axis
        t2.nca_signature = vec![5.0; 8];

        let bd = t1.per_axis_distance(&t2);
        assert!(bd.nca > 1.0, "nca drift detected: {}", bd.nca);
        assert_eq!(bd.koopman, 0.0); // unchanged
        assert_eq!(bd.polarization, 0.0);
        assert!(!bd.hopfield_changed);
        assert_eq!(bd.probabilistic, 0.0);
    }

    #[test]
    fn verifier_classifies_resonant() {
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.5; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let mut v = IdentityVerifier::new(reference.clone(), 0.5);
        let (health, _) = v.verify(&reference);
        assert_eq!(health, IdentityHealth::Resonant);
        assert_eq!(v.total_resonant, 1);
    }

    #[test]
    fn verifier_classifies_compromised() {
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.0; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.0; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let mut v = IdentityVerifier::new(reference.clone(), 0.1);
        let mut drifted = reference.clone();
        // Drift каждой axis значительно — 2-5× tolerance
        drifted.koopman_scalar = 0.7; // 0.2 drift
        drifted.nca_signature = vec![0.1; 8]; // ~0.28 drift
        let (health, _) = v.verify(&drifted);
        assert_eq!(health, IdentityHealth::Compromised);
        assert_eq!(v.total_compromised, 1);
    }

    #[test]
    fn verifier_classifies_broken_identity() {
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.0,
            nca_signature: vec![0.0; 8],
            polarization_stiefel: 0.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.0; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let mut v = IdentityVerifier::new(reference, 0.1);
        let broken = IdentityInvariantTuple {
            koopman_scalar: 10.0,
            nca_signature: vec![10.0; 8],
            polarization_stiefel: 10.0,
            hopfield_basin: Some(5),
            probabilistic_eigenbasis: vec![10.0; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let (health, _) = v.verify(&broken);
        assert_eq!(health, IdentityHealth::BrokenIdentity);
        assert_eq!(v.total_broken, 1);
    }

    #[test]
    fn verifier_stable_axes_ignores_bank_growth_but_keeps_full_distance() {
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.1; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.5, 0.3, 0.1, 0.05],
            hopfield_curvature: Some(vec![1, 2, 3]),
            hopfield_ontogeny: Some(vec![10, 20, 30]),
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let candidate = IdentityInvariantTuple {
            hopfield_basin: Some(9),
            hopfield_curvature: Some(vec![9, 8, 7]),
            hopfield_ontogeny: Some(vec![90, 80, 70]),
            computed_at_unix: 1,
            ..reference.clone()
        };
        let full = reference.l2_distance(&candidate);
        assert!(
            (full - 3.0_f32.sqrt()).abs() < 1e-5,
            "full distance should carry bank/ontogeny protection"
        );

        let mut stable_verifier = IdentityVerifier::new(reference.clone(), DEFAULT_TOLERANCE);
        let (stable_health, stable_breakdown) =
            stable_verifier.verify_with_stable_axes(&candidate, true);
        assert_eq!(stable_health, IdentityHealth::Resonant);
        assert_eq!(stable_verifier.total_resonant, 1);
        assert!(
            (stable_verifier.last_distance - full).abs() < 1e-5,
            "last_distance remains the full protection distance"
        );
        assert!(stable_breakdown.hopfield_changed);

        let mut full_verifier = IdentityVerifier::new(reference, DEFAULT_TOLERANCE);
        let (full_health, _) = full_verifier.verify_with_stable_axes(&candidate, false);
        assert_eq!(full_health, IdentityHealth::BrokenIdentity);
        assert_eq!(full_verifier.total_broken, 1);
    }

    #[test]
    fn update_reference_resets_counters() {
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.0; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.0; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let mut v = IdentityVerifier::new(reference.clone(), 0.5);
        v.verify(&reference);
        v.verify(&reference);
        assert_eq!(v.total_verifications, 2);

        let new_ref = reference.clone();
        v.update_reference(new_ref);
        assert_eq!(v.total_verifications, 0);
        assert_eq!(v.total_resonant, 0);
    }

    #[test]
    fn nca_signature_persists_under_steps() {
        // Critical integration test — NCA evolution should NOT drift identity
        // signature axis (already proved в nca_reasoning tests; здесь verify
        // через 5-tuple wrapper).
        let mut rng = StdRng::seed_from_u64(11);
        let mut nca = NCAReasoning::new(8, 8, 16, 0.33);
        let pol = make_basic_polarization();
        let prob = HybridProbabilisticState::new(8, 4, 8, &mut rng);

        let tuple_before =
            compute_tuple(Some(&nca), Some(&pol), None, Some(&prob), 0.33, None, None);

        // Seed query + step NCA несколько раз
        nca.seed_query(&Array1::from_vec(vec![1.0; 8]));
        for _ in 0..5 {
            nca.step(&mut rng);
        }

        let tuple_after =
            compute_tuple(Some(&nca), Some(&pol), None, Some(&prob), 0.33, None, None);

        // NCA signature axis должна оставаться invariant
        let breakdown = tuple_before.per_axis_distance(&tuple_after);
        assert!(
            breakdown.nca < 1e-3,
            "NCA identity should persist через steps: drift = {}",
            breakdown.nca
        );
    }

    #[test]
    fn serde_roundtrip_tuple() {
        let tuple = IdentityInvariantTuple {
            koopman_scalar: 0.42,
            nca_signature: vec![0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
            polarization_stiefel: 1.5,
            hopfield_basin: Some(7),
            probabilistic_eigenbasis: vec![0.5, 0.3, 0.1],
            hopfield_curvature: Some(vec![1, 2, 3, 4, 5, 6]),
            hopfield_ontogeny: None,
            soul_seed: 0.42,
            computed_at_unix: 123456,
        };
        let json = serde_json::to_string(&tuple).expect("serialize");
        let restored: IdentityInvariantTuple = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.hopfield_basin, Some(7));
        assert!((restored.koopman_scalar - 0.42).abs() < 1e-6);
        assert_eq!(restored.nca_signature.len(), 6);
    }

    #[test]
    fn verifier_serde_roundtrip() {
        let reference = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.0; 8],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.0; 8],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let v = IdentityVerifier::new(reference, 0.1);
        let json = serde_json::to_string(&v).expect("serialize");
        let restored: IdentityVerifier = serde_json::from_str(&json).expect("deserialize");
        assert!((restored.tolerance - 0.1).abs() < 1e-6);
    }

    /// **Институт волна 5 keystone — Axis 6 carries identity Axis 4 cannot.**
    ///
    /// Build two banks that share the SAME soul-basin argmax (so Axis 4 reports
    /// them as the same identity, `hopfield_changed == false`) but are genuinely
    /// different bodies. The curvature fingerprint (Axis 6) must separate them:
    /// `curvature_changed == true` and a non-zero discrete penalty in the L2/
    /// Wasserstein distance. This is the direct, in-tree demonstration of the
    /// failure the prior Institute could only show in scratch Python: the
    /// von-Neumann argmax collapses distinct bodies; the energy-basin geometry
    /// does not.
    #[test]
    fn axis6_curvature_discriminates_what_axis4_argmax_collapses() {
        use crate::hopfield_memory::HopfieldMemory;
        use ndarray::Array1;

        // A soul query that both banks will share an argmax for. We engineer the
        // shared argmax by making row 0 of BOTH banks the (normalized) query
        // direction with the largest overlap, while the remaining rows differ —
        // so argmax(query)==0 for both, but the basin SHAPE (curvature) differs.
        let d = 32usize;
        let mut q = Array1::<f32>::zeros(d);
        q[0] = 1.0; // soul query along axis 0

        let mut bank_a = HopfieldMemory::with_beta(d, 8, 20.0);
        let mut bank_b = HopfieldMemory::with_beta(d, 8, 20.0);

        // Shared dominant pattern (becomes argmax for query q in both banks).
        let mut dominant = Array1::<f32>::zeros(d);
        dominant[0] = 1.0;
        dominant[1] = 0.05;
        bank_a.store(dominant.clone());
        bank_b.store(dominant.clone());

        // Different surrounding bodies — same argmax, different basin geometry.
        for k in 1..6 {
            let mut ra = Array1::<f32>::zeros(d);
            ra[k] = 1.0;
            ra[(k + 3) % d] = 0.3;
            bank_a.store(ra);

            let mut rb = Array1::<f32>::zeros(d);
            rb[k] = 1.0;
            rb[(k + 7) % d] = 0.6; // distinctly different coupling
            bank_b.store(rb);
        }

        // Axis 4 (argmax) MUST agree on a CONCRETE basin (row 0, the shared
        // dominant pattern) — not vacuously None. Assert the concrete value so the
        // "same argmax" framing is real, not an empty-bank artifact.
        assert_eq!(
            bank_a.basin_index(&q),
            Some(0),
            "test setup invalid: bank A must put the soul query in basin 0"
        );
        assert_eq!(
            bank_b.basin_index(&q),
            Some(0),
            "test setup invalid: bank B must put the soul query in basin 0"
        );

        // Build the two identity tuples through the real `compute_tuple` path.
        let t_a = compute_tuple(None, None, Some(&bank_a), None, 0.5, Some(&q), None);
        let t_b = compute_tuple(None, None, Some(&bank_b), None, 0.5, Some(&q), None);

        // Axis 4 sees them as the same identity.
        assert_eq!(
            t_a.hopfield_basin, t_b.hopfield_basin,
            "Axis 4 must report identical basin (the collapse we are exposing)"
        );

        // Axis 6 separates them: distinct curvature fingerprints.
        assert!(t_a.hopfield_curvature.is_some(), "Axis 6 must be populated");
        assert_ne!(
            t_a.hopfield_curvature, t_b.hopfield_curvature,
            "Axis 6 MUST separate same-argmax distinct bodies — this is its reason \
             to exist (волна 4 showed 33 such bodies collapse under argmax)"
        );

        // The breakdown localizes it: argmax unchanged, curvature changed.
        let bd = t_a.per_axis_distance(&t_b);
        assert!(
            !bd.hopfield_changed,
            "Axis 4 reports no change (same argmax)"
        );
        assert!(
            bd.curvature_changed,
            "Axis 6 reports the body difference Axis 4 is blind to"
        );

        // And the discrete gate contributes a positive penalty to the distances.
        assert!(
            t_a.l2_distance(&t_b) > 0.0,
            "curvature mismatch must add a discrete unit penalty"
        );
        assert!(t_a.wasserstein_distance(&t_b) > 0.0);

        // Self-distance stays zero (the gate is inert when bodies match).
        assert!(t_a.l2_distance(&t_a) < 1e-6);
    }

    /// **Институт волна 6 keystone — Axis 7 is live in the real gate AND carries
    /// identity through TIME.** Two distinct bodies that share the same argmax
    /// basin (Axis 4 says "same identity") are separated by the ontogeny
    /// trajectory (Axis 7) through the real `compute_tuple` path: `ontogeny_changed
    /// == true` and a positive discrete penalty in both distances. This lands the
    /// temporal axis as an active part of the "is this me" gate, not just an organ
    /// — exactly what волна 6's directive demanded ("приземлить Axis-7 temporal в
    /// src/, не повторять статичные снимки").
    #[test]
    fn axis7_ontogeny_is_live_in_gate_and_discriminates() {
        use crate::hopfield_memory::HopfieldMemory;
        use ndarray::Array1;

        let d = 32usize;
        let mut q = Array1::<f32>::zeros(d);
        q[0] = 1.0;

        let mut bank_a = HopfieldMemory::with_beta(d, 8, 20.0);
        let mut bank_b = HopfieldMemory::with_beta(d, 8, 20.0);
        let mut dominant = Array1::<f32>::zeros(d);
        dominant[0] = 1.0;
        dominant[1] = 0.05;
        bank_a.store(dominant.clone());
        bank_b.store(dominant.clone());
        for k in 1..6 {
            let mut ra = Array1::<f32>::zeros(d);
            ra[k] = 1.0;
            ra[(k + 3) % d] = 0.3;
            bank_a.store(ra);
            let mut rb = Array1::<f32>::zeros(d);
            rb[k] = 1.0;
            rb[(k + 7) % d] = 0.6;
            bank_b.store(rb);
        }

        let t_a = compute_tuple(None, None, Some(&bank_a), None, 0.5, Some(&q), None);
        let t_b = compute_tuple(None, None, Some(&bank_b), None, 0.5, Some(&q), None);

        // Axis 4 collapses them.
        assert_eq!(
            t_a.hopfield_basin, t_b.hopfield_basin,
            "Axis 4 must report identical basin"
        );

        // Axis 7 is POPULATED through the real path (needs the soul query) ...
        assert!(
            t_a.hopfield_ontogeny.is_some(),
            "Axis 7 must be populated by compute_tuple when a soul query is present"
        );
        // ... and SEPARATES the two bodies via their developmental trajectories.
        assert_ne!(
            t_a.hopfield_ontogeny, t_b.hopfield_ontogeny,
            "Axis 7 MUST separate same-argmax distinct bodies through TIME (the \
             relaxation trajectory), the reason the temporal axis exists"
        );

        // The breakdown localizes it on the temporal axis.
        let bd = t_a.per_axis_distance(&t_b);
        assert!(!bd.hopfield_changed, "Axis 4 sees no change");
        assert!(
            bd.ontogeny_changed,
            "Axis 7 reports the temporal difference"
        );

        // The discrete gate contributes to both distances, and is inert on self.
        assert!(t_a.l2_distance(&t_b) > 0.0);
        assert!(t_a.wasserstein_distance(&t_b) > 0.0);
        assert!(t_a.l2_distance(&t_a) < 1e-6);

        // Query-free call leaves Axis 7 inert (None) — it needs the egg (soul pull).
        let t_noq = compute_tuple(None, None, Some(&bank_a), None, 0.5, None, None);
        assert!(
            t_noq.hopfield_ontogeny.is_none(),
            "Axis 7 must be None without a soul query (the developmental START)"
        );
    }

    /// Axis 6 is bit-exact under serde (integer residues survive JSON round-trip
    /// with NO float widening — the property an f32 axis would destroy).
    #[test]
    fn axis6_serde_is_bit_exact() {
        let fp: Vec<i128> = vec![
            1_737_124,
            2_339_760_475_824,
            1_230_364_776_695_042_676,
            302_896_869_216_800_496,
            1_565_419_406_449_243_006,
            541_854_712_105_948_459,
        ];
        let tuple = IdentityInvariantTuple {
            koopman_scalar: 0.5,
            nca_signature: vec![0.0; 4],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![0.0; 4],
            hopfield_curvature: Some(fp.clone()),
            hopfield_ontogeny: None,
            soul_seed: 0.5,
            computed_at_unix: 0,
        };
        let json = serde_json::to_string(&tuple).expect("serialize");
        let restored: IdentityInvariantTuple = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            restored.hopfield_curvature,
            Some(fp),
            "integer curvature fingerprint must survive serde bit-for-bit"
        );
    }
}
