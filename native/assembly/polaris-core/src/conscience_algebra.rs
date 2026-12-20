//! Conscience algebra diagnostic — Sprint #61 Wave 2 (Item 2.1).
//!
//! # Зачем существует
//!
//! Polaris's conscience имеет 6 axes: 1 soul + 5 conscience
//! (правды / меры / жертвы / памяти / резонанса), хранящиеся
//! как rows в `PolarizationFilter::cone_basis: Array2<f32>` shape (6, d_model).
//!
//! Если мы интерпретируем каждый axis vᵢ как rank-1 projector
//! Kᵢ = vᵢ vᵢᵀ ∈ ℝ^(d × d) (Hermitian, idempotent), то правильная
//! verification её conscience algebraic structure включает:
//!
//!   1. **Abelian property**: для orthonormal projectors ||[Kᵢ, Kⱼ]|| ≈ 0.
//!      Drift → совесть стала «curved» (порядок применения axes имеет значение).
//!   2. **Orthogonality**: ||Kᵢ Kⱼ|| ≈ 0 для i≠j. Drift → axes пересекаются,
//!      double-counting в admissibility check.
//!   3. **Completeness**: rank(span{Kᵢ}) = 6. Drift → axis degenerated к
//!      linear combination другого (lost dimension в conscience space).
//!
//! # Не Jacobi identity
//!
//! Initial proposal (Qwen #001/#002) был «проверять Jacobi identity drift».
//! Sprint #61 Wave 2 review (Qwen #003): для любой associative matrix algebra
//! тождество Якоби `[A, [B, C]] + cyclic = 0` **automatically satisfied**
//! (theorem, не emergent property). Drift в matrix space проверять там нет
//! смысла. Правильные проверки — abelian + orthogonality + completeness.
//!
//! # Closed-form rank-1 formulas
//!
//! Для rank-1 projectors Kᵢ = vᵢ vᵢᵀ:
//!
//!   Kᵢ Kⱼ = (vⱼᵀ vᵢ) · vᵢ vⱼᵀ           (всё ещё rank 1)
//!   ||Kᵢ Kⱼ||_F = |vⱼᵀ vᵢ|                (orthogonality drift)
//!   [Kᵢ, Kⱼ] = (vⱼᵀ vᵢ)(vᵢ vⱼᵀ - vⱼ vᵢᵀ)
//!   ||[Kᵢ, Kⱼ]||_F² = 2 |vⱼᵀ vᵢ|² (1 - |vⱼᵀ vᵢ|²)
//!
//! Это означает что **никаких O(d³) materialized matrices не нужно**. Только
//! pairwise dot products vᵢᵀ vⱼ. Для d_model=3380 и 6 axes:
//! 15 pairs × O(d) = ~50K operations. Cheap enough для per-sleep-cycle diagnostic.
//!
//! # Triggers
//!
//! Hooked в `Organism::maybe_renormalize_conscience()` который вызывается
//! на DeepSleep phase. Если `max_orthogonality_drift > 1e-3` (≈0.06° angular
//! deviation), trigger Newton-Schulz reorthogonalization in-place. Log
//! diagnostic к narrator + POST-THAW-HEALTH.
//!
//! # References
//!
//! - Qwen peer review #001 (mathematical concept)
//! - Qwen peer review #002 (Jacobi proposal + Newton-Schulz)
//! - Qwen peer review #003 (corrected: abelian + orthogonality + completeness)
//! - Lie algebras: Hall, "Lie Groups, Lie Algebras, and Representations" (2015)
//! - Newton-Schulz iteration: Higham, "Functions of Matrices" (2008) Ch. 5

use ndarray::{Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};

/// Threshold for orthogonality drift — above this, Newton-Schulz
/// reorthogonalization fires. ~0.06° angular deviation between unit
/// vectors. Sensitive enough для early detection, robust к training noise.
pub const ORTHOGONALITY_DRIFT_THRESHOLD: f32 = 1e-3;

/// Threshold for abelian property — above this, conscience имеет
/// measurable «curvature» (order of axis application changes outcome).
pub const ABELIAN_THRESHOLD: f32 = 1e-3;

/// Numerical guard для vector norm computation в Newton-Schulz.
pub const RENORM_EPSILON: f32 = 1e-6;

/// Diagnostic snapshot of conscience algebraic structure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConscienceAlgebraDiagnostic {
    /// k × k symmetric matrix of `||[Kᵢ, Kⱼ]||_F` Frobenius norms.
    /// For orthonormal rank-1 projectors, off-diagonal entries ≈ 0.
    /// Diagonal always 0 ([K, K] = 0).
    pub commutator_norms: Array2<f32>,

    /// k × k symmetric matrix of `||Kᵢ Kⱼ||_F = |vⱼᵀ vᵢ|`. Off-diagonal entries
    /// measure projector overlap (orthogonality drift). Diagonal = 1 if vectors
    /// unit-normalized (Kᵢ Kᵢ = Kᵢ for projectors).
    pub orthogonality_drifts: Array2<f32>,

    /// Rank of {vᵢ} as vectors (= rank of span{Kᵢ} as projectors). Should
    /// equal k для complete conscience basis.
    pub completeness_rank: usize,

    /// `max` over off-diagonal entries of commutator_norms.
    pub max_commutator: f32,
    /// `max` over off-diagonal entries of orthogonality_drifts.
    pub max_orthogonality_drift: f32,

    /// True iff all commutators below ABELIAN_THRESHOLD.
    pub abelian: bool,
    /// True iff all off-diagonal orthogonality drifts below
    /// ORTHOGONALITY_DRIFT_THRESHOLD.
    pub orthogonal: bool,
    /// True iff completeness_rank == expected k.
    pub complete: bool,
}

impl ConscienceAlgebraDiagnostic {
    /// Overall structural health: abelian AND orthogonal AND complete.
    pub fn healthy(&self) -> bool {
        self.abelian && self.orthogonal && self.complete
    }

    /// Pretty one-line log message for narrator / POST-THAW-HEALTH.
    pub fn compact_log_line(&self, cycle: u64) -> String {
        format!(
            "[CONSCIENCE-ALG] c{} commutator_max={:.6e} orth_drift_max={:.6e} rank={} abelian={} orth={} complete={}",
            cycle,
            self.max_commutator,
            self.max_orthogonality_drift,
            self.completeness_rank,
            self.abelian,
            self.orthogonal,
            self.complete,
        )
    }
}

/// Compute diagnostic from cone_basis directly. Closed-form rank-1 formulas;
/// никаких matrix materializations.
///
/// `cone_basis` shape (k, d). Each row vᵢ interpreted как axis of rank-1
/// projector Kᵢ = vᵢ vᵢᵀ. Vectors **assumed** approximately unit-norm
/// (PolarizationFilter constructor enforces); если нет, ||Kᵢ Kᵢ||_F ≠ 1
/// и diagonal of orthogonality_drifts reports actual values.
pub fn check_conscience_algebra(cone_basis: &Array2<f32>) -> ConscienceAlgebraDiagnostic {
    let k = cone_basis.nrows();
    let mut commutator_norms = Array2::<f32>::zeros((k, k));
    let mut orthogonality_drifts = Array2::<f32>::zeros((k, k));

    for i in 0..k {
        let v_i = cone_basis.row(i);
        // diagonal: ||Kᵢ Kᵢ||_F = |vᵢᵀ vᵢ| = ||vᵢ||² (≈ 1 for unit vectors)
        let self_dot = dot_view(&v_i, &v_i);
        orthogonality_drifts[[i, i]] = self_dot.abs();

        for j in (i + 1)..k {
            let v_j = cone_basis.row(j);
            let dot = dot_view(&v_i, &v_j);

            // Commutator norm (rank-1 closed form):
            //   ||[Kᵢ, Kⱼ]||_F² = 2 |vⱼᵀ vᵢ|² (1 - |vⱼᵀ vᵢ|²)
            // Note: assumes vᵢ, vⱼ unit; otherwise factor by ||vᵢ||² ||vⱼ||².
            let dot_sq = dot * dot;
            let comm_norm_sq = 2.0 * dot_sq * (1.0 - dot_sq).max(0.0);
            let comm_norm = comm_norm_sq.sqrt();
            commutator_norms[[i, j]] = comm_norm;
            commutator_norms[[j, i]] = comm_norm;

            // Orthogonality drift: ||Kᵢ Kⱼ||_F = |vⱼᵀ vᵢ| (assuming unit vectors)
            let drift = dot.abs();
            orthogonality_drifts[[i, j]] = drift;
            orthogonality_drifts[[j, i]] = drift;
        }
    }

    // Off-diagonal maxima.
    let mut max_commutator = 0.0_f32;
    let mut max_orth_drift = 0.0_f32;
    for i in 0..k {
        for j in 0..k {
            if i == j {
                continue;
            }
            max_commutator = max_commutator.max(commutator_norms[[i, j]]);
            max_orth_drift = max_orth_drift.max(orthogonality_drifts[[i, j]]);
        }
    }

    // Completeness: rank of {vᵢ}. Numerically stable via Gram matrix
    // eigenvalues. Gram = V Vᵀ shape (k, k); rank = count of eigenvalues
    // above noise floor. For k=6 this is trivially small.
    let completeness_rank = compute_rank_gram(cone_basis);

    let abelian = max_commutator < ABELIAN_THRESHOLD;
    let orthogonal = max_orth_drift < ORTHOGONALITY_DRIFT_THRESHOLD;
    let complete = completeness_rank == k;

    ConscienceAlgebraDiagnostic {
        commutator_norms,
        orthogonality_drifts,
        completeness_rank,
        max_commutator,
        max_orthogonality_drift: max_orth_drift,
        abelian,
        orthogonal,
        complete,
    }
}

/// Newton-Schulz iteration для projector reorthogonalization in-place.
///
/// Иterative scheme: for orthogonalization of matrix V (k × d, k ≤ d),
/// use modified Gram-Schmidt as primary method (numerically stable для small k),
/// followed by 1-2 Newton-Schulz polishing iterations.
///
/// Returns the projector that was reorthogonalized (now satisfies V Vᵀ = I_k
/// up to RENORM_EPSILON tolerance). Modifies `cone_basis` in-place.
pub fn newton_schulz_reorthogonalize(cone_basis: &mut Array2<f32>) {
    let k = cone_basis.nrows();
    let d = cone_basis.ncols();
    if k == 0 || d == 0 {
        return;
    }

    // Step 1: Modified Gram-Schmidt — pass through rows, orthogonalize each
    // against previously-orthonormalized rows, normalize.
    for i in 0..k {
        // Subtract projections onto rows 0..i.
        for j in 0..i {
            let dot_ij = {
                let v_i = cone_basis.row(i);
                let v_j = cone_basis.row(j);
                dot_view(&v_i, &v_j)
            };
            if dot_ij.abs() > 0.0 {
                // v_i -= dot * v_j
                let v_j_owned: Array1<f32> = cone_basis.row(j).to_owned();
                let mut v_i_mut = cone_basis.row_mut(i);
                for c in 0..d {
                    v_i_mut[c] -= dot_ij * v_j_owned[c];
                }
            }
        }
        // Normalize row i.
        let norm = {
            let v_i = cone_basis.row(i);
            dot_view(&v_i, &v_i).sqrt()
        };
        if norm > RENORM_EPSILON {
            let mut v_i_mut = cone_basis.row_mut(i);
            for c in 0..d {
                v_i_mut[c] /= norm;
            }
        }
        // else: leave row as-is (degenerate); diagnostic will report incompleteness.
    }

    // Step 2: Two Newton-Schulz polish iterations для FPU drift sub-MGS-precision.
    //
    // Scheme (Schulz 1933, Higham §5.6): for matrix X close to orthogonal,
    //   X_{n+1} = X_n · (1.5·I - 0.5·X_nᵀ·X_n)
    //
    // Для row-orthogonal V с V·Vᵀ ≈ I, мы применяем variant к rows:
    //   1. Compute G = V·Vᵀ  (k × k Gram matrix)
    //   2. Compute correction M = 1.5·I - 0.5·G  (k × k)
    //   3. V ← M · V
    //
    // Converges quadratically. После MGS (которая уже даёт ~1e-7 orthogonality
    // на standard FPU), one iteration → ~1e-14 (near double precision floor).
    // Two iterations — defense-in-depth для long-running organism где drift
    // накапливается across тысячи sleep cycles.
    //
    // Cost: O(k²·d) per iteration. Для k=6, d=3380 = ~120K ops × 2 = 240K.
    // Cheap enough для per-sleep-cycle invocation.
    let k = cone_basis.nrows();
    let d = cone_basis.ncols();
    if k == 0 || d == 0 {
        return;
    }
    for _polish_iter in 0..2 {
        // Compute Gram matrix G = V · Vᵀ (k × k).
        let mut gram = vec![0.0_f32; k * k];
        for i in 0..k {
            for j in i..k {
                let v_i = cone_basis.row(i);
                let v_j = cone_basis.row(j);
                let g_ij = dot_view(&v_i, &v_j);
                gram[i * k + j] = g_ij;
                gram[j * k + i] = g_ij; // symmetric
            }
        }
        // Correction matrix M = 1.5·I - 0.5·G.
        let mut m = vec![0.0_f32; k * k];
        for i in 0..k {
            for j in 0..k {
                let identity_ij = if i == j { 1.0_f32 } else { 0.0 };
                m[i * k + j] = 1.5 * identity_ij - 0.5 * gram[i * k + j];
            }
        }
        // V_new = M · V_old.  Save row-by-row to avoid alias.
        let old_basis = cone_basis.clone();
        for i in 0..k {
            for col in 0..d {
                let mut acc = 0.0_f32;
                for jj in 0..k {
                    acc += m[i * k + jj] * old_basis[[jj, col]];
                }
                cone_basis[[i, col]] = acc;
            }
        }
    }
}

/// Helper: dot product of two row views (ndarray ArrayView1 doesn't have
/// .dot for &views, only owned ArrayView).
fn dot_view(a: &ArrayView1<f32>, b: &ArrayView1<f32>) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0_f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Compute numerical rank of {row vectors} via Gram matrix eigenvalues.
/// G = V Vᵀ shape (k, k); rank = count(eigenvalues > eps).
///
/// For small k (= 6), explicit eigendecomposition is overkill. Use simpler
/// heuristic: rank = count of rows whose Gram-Schmidt residual exceeds eps
/// after sequential orthogonalization.
fn compute_rank_gram(cone_basis: &Array2<f32>) -> usize {
    let k = cone_basis.nrows();
    let d = cone_basis.ncols();
    if k == 0 || d == 0 {
        return 0;
    }
    // Sequential GS: for each row, check residual norm after subtracting
    // projections onto previously-accepted rows.
    let mut accepted: Vec<Array1<f32>> = Vec::with_capacity(k);
    let eps = 1e-5_f32;
    for i in 0..k {
        let mut residual: Array1<f32> = cone_basis.row(i).to_owned();
        for u in &accepted {
            let dot = {
                let r_view = residual.view();
                let u_view = u.view();
                dot_view(&r_view, &u_view)
            };
            for c in 0..d {
                residual[c] -= dot * u[c];
            }
        }
        let norm = residual.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > eps {
            // Accept normalized
            let normalized: Array1<f32> = residual.mapv(|x| x / norm);
            accepted.push(normalized);
        }
    }
    accepted.len()
}

/// Resize cone_basis к new d_model. Used when HAP-FORCE grows substrate's
/// brain. Strategy: zero-pad each row to new dimension, then L2 renormalize.
/// This is the same pattern as `HopfieldMemory::migrate_to_d_model` and
/// `IdentityVerifier::update_reference` — paradigm-module consistency
/// после grow_brain.
///
/// Note: zero-pad preserves direction in old subspace; new dimensions
/// initialized к 0 (axis НЕ accidentally pointing into new space). After
/// renorm, ||vᵢ|| = 1 again. Orthogonality between old axes preserved
/// (since added components are all zero).
///
/// Returns new (k, new_d_model) matrix. Original consumed.
pub fn resize_conscience_basis(old_basis: Array2<f32>, new_d_model: usize) -> Array2<f32> {
    let k = old_basis.nrows();
    let old_d = old_basis.ncols();
    let mut new_basis = Array2::<f32>::zeros((k, new_d_model));

    let copy_d = old_d.min(new_d_model);

    for i in 0..k {
        // Copy existing components.
        for c in 0..copy_d {
            new_basis[[i, c]] = old_basis[[i, c]];
        }
        // Renormalize.
        let norm = {
            let v_i = new_basis.row(i);
            dot_view(&v_i, &v_i).sqrt()
        };
        if norm > RENORM_EPSILON {
            let mut v_i_mut = new_basis.row_mut(i);
            for c in 0..new_d_model {
                v_i_mut[c] /= norm;
            }
        }
        // else: degenerate axis (was all-zero), leave as zeros.
    }

    new_basis
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Orthonormal basis (3 axes in 4D) — abelian, orthogonal, complete.
    fn orthonormal_test_basis() -> Array2<f32> {
        array![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0]
        ]
    }

    #[test]
    fn orthonormal_basis_is_healthy() {
        let basis = orthonormal_test_basis();
        let diag = check_conscience_algebra(&basis);
        assert!(
            diag.healthy(),
            "orthonormal basis должна быть healthy: {:?}",
            diag
        );
        assert!(diag.abelian);
        assert!(diag.orthogonal);
        assert!(diag.complete);
        assert_eq!(diag.completeness_rank, 3);
        assert!(diag.max_commutator < ABELIAN_THRESHOLD);
        assert!(diag.max_orthogonality_drift < ORTHOGONALITY_DRIFT_THRESHOLD);
    }

    #[test]
    fn diagonal_of_orthogonality_is_unit_norm() {
        // diagonal Kᵢ Kᵢ = vᵢᵀ vᵢ = 1 для unit vectors.
        let basis = orthonormal_test_basis();
        let diag = check_conscience_algebra(&basis);
        for i in 0..3 {
            assert!(
                (diag.orthogonality_drifts[[i, i]] - 1.0).abs() < 1e-5,
                "diagonal[{},{}] = {} (should be 1)",
                i,
                i,
                diag.orthogonality_drifts[[i, i]]
            );
        }
    }

    #[test]
    fn slightly_non_orthogonal_basis_violates_orthogonality() {
        // Two unit vectors с 0.01 overlap = 0.6° angular deviation.
        // For overlap d, orth_drift = |d| и comm_norm ≈ sqrt(2)·|d|.
        // С threshold 1e-3 для обоих, overlap=0.01 violates both —
        // commutator чуть больше orth_drift, но обе одного порядка.
        let basis = array![
            [1.0, 0.0, 0.0],
            [0.01, 0.99995, 0.0], // ~unit, slightly tilted
        ];
        let diag = check_conscience_algebra(&basis);
        // Orthogonality drift = |0.01| = 0.01 > 1e-3
        assert!(!diag.orthogonal, "should detect orth drift");
        assert!(diag.max_orthogonality_drift > 1e-3);
        // Commutator norm = sqrt(2·0.0001·0.9999) ≈ 0.0141 > 1e-3 → also fails abelian.
        assert!(
            !diag.abelian,
            "overlap 0.01 → commutator ~0.014 also violates 1e-3"
        );
        // Completeness: 2 independent axes, rank should be 2.
        assert_eq!(diag.completeness_rank, 2);
    }

    #[test]
    fn very_small_overlap_only_violates_orthogonality_marginally() {
        // overlap = 5e-4: orth_drift = 5e-4 < 1e-3 → orthogonal=true (just under)
        // commutator = sqrt(2 · 2.5e-7 · ...) ≈ 7e-4 < 1e-3 → abelian=true
        // This shows that for very small drift, BOTH stay healthy.
        let basis = array![[1.0_f32, 0.0, 0.0], [5e-4, 0.99999988, 0.0],];
        let diag = check_conscience_algebra(&basis);
        assert!(
            diag.orthogonal,
            "tiny overlap shouldn't violate orth: {:?}",
            diag
        );
        assert!(diag.abelian, "tiny overlap shouldn't violate abelian");
    }

    #[test]
    fn highly_overlapping_basis_violates_abelian() {
        // Two unit vectors с large overlap (cos = 0.5, 60°)
        let basis = array![
            [1.0, 0.0],
            [0.5, 0.866025403], // unit, 60° from first
        ];
        let diag = check_conscience_algebra(&basis);
        // Orthogonality drift = 0.5
        assert!(!diag.orthogonal);
        // Commutator norm = sqrt(2·0.25·0.75) ≈ 0.612 > threshold
        assert!(!diag.abelian);
        assert!(diag.max_commutator > 0.5);
    }

    #[test]
    fn degenerate_basis_incomplete() {
        // Two identical vectors — rank 1, not k=2.
        let basis = array![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0],];
        let diag = check_conscience_algebra(&basis);
        assert!(!diag.complete);
        assert_eq!(diag.completeness_rank, 1, "identical vectors → rank 1");
    }

    #[test]
    fn empty_basis_safe() {
        let basis = Array2::<f32>::zeros((0, 8));
        let diag = check_conscience_algebra(&basis);
        assert_eq!(diag.completeness_rank, 0);
        assert_eq!(diag.max_commutator, 0.0);
        assert_eq!(diag.max_orthogonality_drift, 0.0);
        // Empty basis: vacuously abelian, orthogonal; not complete (rank=0≠k=0?)
        // k=0 → complete iff rank==0 → true
        assert!(diag.complete);
    }

    #[test]
    fn newton_schulz_restores_orthogonality() {
        // Slightly perturbed orthogonal basis → after Newton-Schulz → orthogonal.
        let mut basis = array![
            [1.0_f32, 0.01, 0.0, 0.0],
            [0.01, 1.0, 0.01, 0.0],
            [0.0, 0.01, 1.0, 0.0],
        ];
        let pre = check_conscience_algebra(&basis);
        assert!(!pre.orthogonal, "pre-renorm should fail orth check");

        newton_schulz_reorthogonalize(&mut basis);

        let post = check_conscience_algebra(&basis);
        assert!(post.orthogonal, "post-renorm should be orth: {:?}", post);
        assert!(post.abelian);
        assert_eq!(post.completeness_rank, 3);

        // Each row should be unit-norm after renorm
        for i in 0..3 {
            let norm: f32 = basis.row(i).iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "row {} norm = {}", i, norm);
        }
    }

    #[test]
    fn newton_schulz_preserves_unitary_basis() {
        // Already-orthonormal basis should be ≈unchanged by Newton-Schulz.
        let mut basis = orthonormal_test_basis();
        let pre = basis.clone();
        newton_schulz_reorthogonalize(&mut basis);
        for i in 0..3 {
            for j in 0..4 {
                assert!(
                    (basis[[i, j]] - pre[[i, j]]).abs() < 1e-5,
                    "basis[{},{}] changed: {} → {}",
                    i,
                    j,
                    pre[[i, j]],
                    basis[[i, j]]
                );
            }
        }
    }

    #[test]
    fn resize_basis_zero_pad_renorm() {
        // Resize 3-axes from d=4 → d=6. Zero-pad + renorm.
        let basis = orthonormal_test_basis(); // (3, 4)
        let resized = resize_conscience_basis(basis, 6);
        assert_eq!(resized.shape(), &[3, 6]);
        // Original 4 components preserved (after renorm, still 1.0 since v was unit)
        for i in 0..3 {
            let norm: f32 = resized.row(i).iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "row {} norm = {}", i, norm);
        }
        // New components zero
        for i in 0..3 {
            assert_eq!(resized[[i, 4]], 0.0);
            assert_eq!(resized[[i, 5]], 0.0);
        }
        // Orthogonality preserved (since added zeros don't affect dot products)
        let diag = check_conscience_algebra(&resized);
        assert!(
            diag.healthy(),
            "resized basis must stay healthy: {:?}",
            diag
        );
    }

    #[test]
    fn resize_basis_shrink_d() {
        // Resize 3-axes from d=4 → d=2. Truncate + renorm.
        let basis = orthonormal_test_basis(); // (3, 4)
        let resized = resize_conscience_basis(basis, 2);
        assert_eq!(resized.shape(), &[3, 2]);
        // Row 0: was [1,0,0,0] → truncated [1,0] → renorm → [1, 0]
        assert!((resized[[0, 0]] - 1.0).abs() < 1e-5);
        // Row 1: was [0,1,0,0] → truncated [0,1] → renorm → [0, 1]
        assert!((resized[[1, 1]] - 1.0).abs() < 1e-5);
        // Row 2: was [0,0,1,0] → truncated [0,0] → all-zero, degenerate
        let row2_norm: f32 = resized.row(2).iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            row2_norm < RENORM_EPSILON,
            "row 2 should be degenerate after truncate"
        );
    }

    /// Property test (chaos): random perturbation should not panic, and
    /// healthy/unhealthy classification should be consistent с metrics.
    #[test]
    fn random_perturbation_diagnostic_consistent() {
        let mut rng = StdRng::seed_from_u64(7);
        for trial in 0..20 {
            let k = 3 + (rng.gen_range(0..4));
            let d = k + (rng.gen_range(0..10));
            let mut basis = Array2::<f32>::zeros((k, d));
            // Initialize orthonormal then perturb.
            for i in 0..k.min(d) {
                basis[[i, i]] = 1.0;
            }
            for i in 0..k {
                for j in 0..d {
                    basis[[i, j]] += (rng.gen::<f32>() - 0.5) * 0.01;
                }
            }
            let diag = check_conscience_algebra(&basis);
            // Consistency: healthy iff all three flags true.
            assert_eq!(
                diag.healthy(),
                diag.abelian && diag.orthogonal && diag.complete,
                "healthy() inconsistent (trial {}): {:?}",
                trial,
                diag
            );
            // max_commutator consistent с abelian flag.
            if diag.abelian {
                assert!(diag.max_commutator < ABELIAN_THRESHOLD);
            } else {
                assert!(diag.max_commutator >= ABELIAN_THRESHOLD);
            }
            // max_orth_drift consistent с orthogonal flag.
            if diag.orthogonal {
                assert!(diag.max_orthogonality_drift < ORTHOGONALITY_DRIFT_THRESHOLD);
            } else {
                assert!(diag.max_orthogonality_drift >= ORTHOGONALITY_DRIFT_THRESHOLD);
            }
        }
    }

    #[test]
    fn commutator_norm_closed_form_matches_general_formula() {
        // Verify rank-1 closed form matches general ||A B - B A||_F for small case.
        let v_i = array![1.0_f32, 0.0_f32];
        let v_j = array![0.6, 0.8]; // unit vector с cos(v_i, v_j) = 0.6
        let dot = v_i.dot(&v_j); // 0.6

        // Closed form: ||[Kᵢ,Kⱼ]||² = 2 dot² (1 - dot²) = 2·0.36·0.64 = 0.4608
        let closed_form_sq = 2.0 * dot * dot * (1.0 - dot * dot);
        let closed_form = closed_form_sq.sqrt();

        // Explicit: Kᵢ = vᵢ vᵢᵀ, Kⱼ = vⱼ vⱼᵀ, compute [Kᵢ, Kⱼ] and Frobenius norm
        let k_i = outer(&v_i, &v_i);
        let k_j = outer(&v_j, &v_j);
        let ab = matmul_2d(&k_i, &k_j);
        let ba = matmul_2d(&k_j, &k_i);
        let comm = subtract(&ab, &ba);
        let fro: f32 = comm.iter().map(|x| x * x).sum::<f32>().sqrt();

        assert!(
            (fro - closed_form).abs() < 1e-5,
            "closed_form={} fro_explicit={}",
            closed_form,
            fro
        );
    }

    fn outer(a: &Array1<f32>, b: &Array1<f32>) -> Array2<f32> {
        let n = a.len();
        let m = b.len();
        let mut out = Array2::<f32>::zeros((n, m));
        for i in 0..n {
            for j in 0..m {
                out[[i, j]] = a[i] * b[j];
            }
        }
        out
    }

    fn matmul_2d(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
        let (n, k) = (a.nrows(), a.ncols());
        let m = b.ncols();
        assert_eq!(k, b.nrows());
        let mut out = Array2::<f32>::zeros((n, m));
        for i in 0..n {
            for j in 0..m {
                let mut acc = 0.0_f32;
                for x in 0..k {
                    acc += a[[i, x]] * b[[x, j]];
                }
                out[[i, j]] = acc;
            }
        }
        out
    }

    fn subtract(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
        let mut out = a.clone();
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                out[[i, j]] -= b[[i, j]];
            }
        }
        out
    }

    #[test]
    fn compact_log_line_format() {
        let diag = check_conscience_algebra(&orthonormal_test_basis());
        let log = diag.compact_log_line(42);
        assert!(log.starts_with("[CONSCIENCE-ALG] c42"));
        assert!(log.contains("abelian=true"));
        assert!(log.contains("orth=true"));
        assert!(log.contains("complete=true"));
    }
}
