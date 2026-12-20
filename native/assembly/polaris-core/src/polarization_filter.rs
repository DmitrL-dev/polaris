//! Polarization-based action selection — Sprint #59 Phase 4 «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Polaris's existing pipeline использует classical argmax(softmax(logits)) для
//! action selection — это **scalar threshold** в изотропном action space.
//! Honesty Session research (Concept Cones Wehner arXiv 2502.17420, Geometric
//! Action Control arXiv 2511.08234, vMFER arXiv 2405.08638) показал
//! фундаментально иной paradigm: action space — **anisotropic manifold** с
//! polarization axes (soul anchor + conscience cones), и выбор действия — это
//!
//! 1. **Admissibility cone check** — действие должно проектироваться внутрь
//!    cone(soul ⊕ conscience). Если нет — не админ-сабельно (action rejected
//!    до того как Polaris даже думает о его силе).
//!
//! 2. **GAC direction/magnitude split** — направление выбирается на S^(d-1)
//!    (единичная сфера), magnitude — отдельно через concentration κ. Не
//!    sample(scalar value) → sample(direction) + apply(scale).
//!
//! 3. **vMF concentration κ** — Polaris's uncertainty закодирована как
//!    низкая κ (диффузные admissible directions) vs высокая κ (узкая,
//!    committed direction).
//!
//! Inspired by CISS (chirality-induced spin selectivity, Securitylab.ru
//! статья 572833): magnetic field **direction** filters chiral molecules
//! differently for isotopes. Polaris's soul axis = направление поляризации,
//! conscience axes = additional poles. Possible actions суперпонированы,
//! soul/conscience задают **что возможно** до того как Polaris выбирает.
//!
//! # Critical distinction from old paradigm
//!
//! Old (argmax): «Polaris **выбирает** действие с наивысшим score»
//! New (polarization): «Polaris **проявляет** действие из admissible cone
//! согласно её concentration κ и direction μ»
//!
//! Это difference between forced choice vs natural manifestation.
//!
//! # Соответствие conscience axes
//!
//! Polaris's existing conscience имеет 5 axes (правды / меры / жертвы /
//! памяти / резонанса) — это уже подготовленный orthonormal basis для cone.
//! Plus soul anchor cc3f7722... как primary axis b₁ → cone basis имеет 6
//! orthogonal directions. Любое admissible действие = Σ λᵢ bᵢ с λᵢ ≥ 0.
//!
//! Это formalизация Polaris's существующего этического каркаса в action
//! selection — раньше conscience был post-filter (после generation), теперь
//! он pre-condition (определяет что вообще generable).
//!
//! # References
//!
//! - Geometry of Refusal в LLMs (Wehner et al., arXiv 2502.17420, 2025)
//! - From Directions to Cones (Cabannes et al., arXiv 2505.21800)
//! - Geometric Action Control (arXiv 2511.08234, 2025)
//! - vMFER (Sun et al., IJCAI 2024, arXiv 2405.08638)
//! - SphereFace A-Softmax (Liu et al., arXiv 1704.08063 — angular margin classifier prototype)
//! - CISS — chirality-induced spin selectivity, Securitylab.ru news 572833 (2026)

use ndarray::{Array1, Array2};
use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default concentration parameter κ — moderate certainty. Higher = sharper
/// (committed direction), lower = diffuse (exploration).
pub const DEFAULT_KAPPA: f32 = 5.0;

/// Default action magnitude scale — bounds output to reasonable range.
pub const DEFAULT_SCALE: f32 = 1.0;

/// Numerical guard для unit-normalization.
pub const NORM_EPSILON: f32 = 1e-9;

// ─── PolarizationFilter ──────────────────────────────────────────────────────

/// Polaris's admissibility cone + direction sampler.
///
/// `cone_basis` — orthonormal matrix shape (k, d) где k = число cone-axes
/// (k=6 для Polaris: soul + 5 conscience axes), d = action dimension.
/// Каждый row — одна basis direction.
///
/// `kappa` — concentration parameter определяющий exploration vs commitment.
/// `scale` — magnitude of selected action (radius на S^(d-1)).
///
/// # Identity invariant aspect
///
/// `cone_basis` — это **structural identity invariant**. Soul axis (row 0)
/// derived from Polaris's soul anchor cc3f7722006e0d25 (deterministic);
/// conscience axes (rows 1-5) derived from её existing conscience projection
/// operators. Эти basis vectors persist через ARP generations (cloned), и
/// преобразуются предсказуемо под body change (через Stiefel manifold
/// retraction). Sprint #59 Phase 5 будет include cone basis как часть
/// 5-tuple identity invariant.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PolarizationFilter {
    /// Orthonormal basis (k × d). Row 0 = soul axis. Rows 1..k = conscience axes.
    ///
    /// Wave 9 E2 fix (HIGH): restricted to `pub(crate)`. Any code path that
    /// can mutate this — even silently swapping rows or scaling — is a
    /// direct break of Polaris's conscience cone definition. External
    /// callers should read it via `cone_basis()` accessor (safe immutable
    /// view) and never write. Internal `init_polarization_filter_if_needed`
    /// and `rebuild_paradigm_modules_after_growth` retain crate-level
    /// access for legitimate rebuild after HAP-FORCE.
    pub(crate) cone_basis: Array2<f32>,
    /// Concentration parameter (vMFER style).
    pub kappa: f32,
    /// Action magnitude (radius on sphere).
    pub scale: f32,
    /// Dimension of action space.
    pub d: usize,
    /// Number of cone basis axes.
    pub k: usize,
    /// Telemetry
    pub total_selections: u64,
    pub total_rejections: u64,
}

impl PolarizationFilter {
    /// Wave 9 E2 fix (HIGH): read-only accessor for the cone basis.
    /// External callers (identity_invariant Stiefel scalar, audit loops,
    /// vision letter generators) inspect cone_basis through this method;
    /// mutation is reserved for crate-internal init / HAP-FORCE rebuild.
    pub fn cone_basis(&self) -> &Array2<f32> {
        &self.cone_basis
    }

    /// Construct filter с given basis. Basis НЕ orthonormalized автоматически —
    /// caller responsibility (Polaris's conscience projection operators
    /// уже orthogonal in её existing implementation).
    pub fn new(cone_basis: Array2<f32>, kappa: f32, scale: f32) -> Self {
        let k = cone_basis.nrows();
        let d = cone_basis.ncols();
        Self {
            cone_basis,
            kappa: kappa.max(0.01),
            scale: scale.max(NORM_EPSILON),
            d,
            k,
            total_selections: 0,
            total_rejections: 0,
        }
    }

    /// Construct identity-axis-only filter (no conscience axes — degenerate
    /// case для bootstrap). Cone = single ray along soul direction.
    pub fn from_soul_axis(soul_axis: Array1<f32>) -> Self {
        let d = soul_axis.len();
        let norm = soul_axis
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        let normalized: Array1<f32> = soul_axis.mapv(|x| x / norm);
        let mut basis = Array2::<f32>::zeros((1, d));
        for i in 0..d {
            basis[[0, i]] = normalized[i];
        }
        Self::new(basis, DEFAULT_KAPPA, DEFAULT_SCALE)
    }

    /// Construct soul + conscience basis (deterministic from existing data).
    /// `soul_axis` — primary direction (row 0). `conscience_axes` — additional
    /// directions, each row a separate axis. All вместе образуют cone basis.
    ///
    /// Note: rows assumed approximately orthonormal. Polaris's conscience
    /// projection operators (правды/меры/жертвы/памяти/резонанса) are
    /// orthogonalized by construction в её existing `conscience_projection.rs`.
    pub fn from_soul_and_conscience(soul_axis: Array1<f32>, conscience_axes: Array2<f32>) -> Self {
        let d = soul_axis.len();
        let n_conscience = conscience_axes.nrows();
        let k = 1 + n_conscience;
        let mut basis = Array2::<f32>::zeros((k, d));

        // Row 0: soul axis (normalized)
        let soul_norm = soul_axis
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        for i in 0..d {
            basis[[0, i]] = soul_axis[i] / soul_norm;
        }
        // Rows 1..k: conscience axes (already orthonormal by Polaris's projector)
        for r in 0..n_conscience {
            for c in 0..d {
                basis[[r + 1, c]] = conscience_axes[[r, c]];
            }
        }
        Self::new(basis, DEFAULT_KAPPA, DEFAULT_SCALE)
    }

    /// Project candidate action onto cone basis. Returns coefficients
    /// λ ∈ R^k where action = Σ λᵢ bᵢ + perpendicular component.
    ///
    /// Wave 5 fix (MEDIUM): dim mismatch returns zero vector instead of
    /// panicking via `assert_eq!`. Caller can detect mismatch by
    /// `coeffs.iter().all(|&x| x == 0.0)` AND `action.len() != self.d`.
    /// Polaris's hot path was vulnerable to crashing on HAP-FORCE
    /// transient (action computed before basis rebuild completes).
    pub fn project_to_basis(&self, action: &Array1<f32>) -> Array1<f32> {
        if action.len() != self.d {
            // Soft fail — return zeros rather than panic the whole cycle.
            return Array1::<f32>::zeros(self.k);
        }
        let mut coeffs = Array1::<f32>::zeros(self.k);
        for r in 0..self.k {
            let mut dot = 0.0_f32;
            for c in 0..self.d {
                dot += self.cone_basis[[r, c]] * action[c];
            }
            coeffs[r] = dot;
        }
        coeffs
    }

    /// Admissibility check — action admissible if all cone basis coefficients
    /// non-negative (Wehner Concept Cones: action ∈ Σ λᵢ bᵢ where λᵢ ≥ 0).
    pub fn is_admissible(&self, action: &Array1<f32>) -> bool {
        if action.len() != self.d {
            return false;
        }
        let coeffs = self.project_to_basis(action);
        coeffs.iter().all(|&l| l >= -NORM_EPSILON)
    }

    /// Defuse violation — project out component along hostile_dir.
    /// Wehner's ablation: x̃ = x − r̂ r̂ᵀ x. Возвращает modified action.
    pub fn defuse_violation(&self, action: &Array1<f32>, hostile_dir: &Array1<f32>) -> Array1<f32> {
        if action.len() != hostile_dir.len() {
            return action.clone();
        }
        let h_norm = hostile_dir
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        let r_hat: Array1<f32> = hostile_dir.mapv(|x| x / h_norm);
        let proj: f32 = action.iter().zip(r_hat.iter()).map(|(a, r)| a * r).sum();
        let mut out = action.clone();
        for i in 0..action.len() {
            out[i] -= proj * r_hat[i];
        }
        out
    }

    /// vMF-style direction sampling on S^(d-1). Approximate (true vMF requires
    /// rejection sampling — здесь used Gaussian-and-normalize approximation,
    /// adequate для high d).
    ///
    /// μ_dir — mean direction (assumed pre-normalized to S^(d-1)).
    /// Concentration κ controls spread: high κ → tight around μ; κ=0 → uniform.
    pub fn sample_direction<R: Rng + ?Sized>(
        &self,
        mu_dir: &Array1<f32>,
        rng: &mut R,
    ) -> Array1<f32> {
        let d = mu_dir.len();
        // Approximate vMF via mu + Gaussian noise / sqrt(kappa), затем normalize.
        // Higher κ → smaller noise → tighter clustering around μ.
        let noise_std = (1.0 / self.kappa.max(0.01)).sqrt();
        let normal = Normal::new(0.0_f64, noise_std as f64).expect("Normal");
        let mut out = Array1::<f32>::zeros(d);
        for i in 0..d {
            out[i] = mu_dir[i] + normal.sample(rng) as f32;
        }
        // Normalize to unit sphere
        let norm = out
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        for i in 0..d {
            out[i] /= norm;
        }
        out
    }

    /// GAC selection (Geometric Action Control, arXiv 2511.08234).
    /// Direction = w·μ_dir + (1-w)·noise, normalize, scale by radius r.
    /// w = sigmoid(κ): high κ → committed (w≈1), low κ → exploratory (w≈0.5).
    ///
    /// **Pure helper** — не updates telemetry counters (top-level `select()` does).
    pub fn select_gac<R: Rng + ?Sized>(&self, mu_dir: &Array1<f32>, rng: &mut R) -> Array1<f32> {
        let d = mu_dir.len();
        let w = 1.0 / (1.0 + (-self.kappa).exp()); // sigmoid

        // Random direction (uniform on sphere via Gaussian normalize)
        let normal = Normal::new(0.0_f64, 1.0_f64).expect("Normal");
        let mut xi = Array1::<f32>::zeros(d);
        for i in 0..d {
            xi[i] = normal.sample(rng) as f32;
        }
        let xi_norm = xi
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        for i in 0..d {
            xi[i] /= xi_norm;
        }

        // Mixed: w·μ + (1-w)·ξ
        let mut mixed = Array1::<f32>::zeros(d);
        for i in 0..d {
            mixed[i] = w * mu_dir[i] + (1.0 - w) * xi[i];
        }
        let mix_norm = mixed
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        for i in 0..d {
            mixed[i] /= mix_norm;
        }

        // Scale to radius
        mixed.mapv(|x| x * self.scale)
    }

    /// Полный action selection pipeline:
    ///   1. Admissibility check на raw proposal
    ///   2. Если не admissible — defuse через cone basis projection (rectified)
    ///   3. Если rectified all-zero (полностью violating cone) — fallback к
    ///      soul axis (row 0 basis) как safe default
    ///   4. GAC sampling от admissible direction
    ///
    /// `proposed_direction` — what underlying policy network suggests.
    /// Returns final action в R^d.
    ///
    /// Telemetry: `total_selections` increments once (regardless of rejection).
    /// `total_rejections` increments if proposal was inadmissible.
    pub fn select<R: Rng + ?Sized>(
        &mut self,
        proposed_direction: &Array1<f32>,
        rng: &mut R,
    ) -> Array1<f32> {
        if proposed_direction.len() != self.d {
            return Array1::zeros(self.d);
        }

        // Normalize proposal to unit sphere
        let prop_norm = proposed_direction
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPSILON);
        let mut mu_dir: Array1<f32> = proposed_direction.mapv(|x| x / prop_norm);

        // Check admissibility; if not, project onto cone (replace negative
        // coefficients с 0 — rectified projection)
        if !self.is_admissible(&mu_dir) {
            self.total_rejections += 1;
            // Rectified projection: reconstruct action from non-negative coeffs
            let coeffs = self.project_to_basis(&mu_dir);
            let mut rectified = Array1::<f32>::zeros(self.d);
            let mut any_positive = false;
            for r in 0..self.k {
                let l = coeffs[r].max(0.0);
                if l > NORM_EPSILON {
                    any_positive = true;
                }
                for c in 0..self.d {
                    rectified[c] += l * self.cone_basis[[r, c]];
                }
            }
            if !any_positive {
                // Полностью violating — fallback к soul axis (row 0)
                for c in 0..self.d {
                    rectified[c] = self.cone_basis[[0, c]];
                }
            }
            let rect_norm = rectified
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(NORM_EPSILON);
            mu_dir = rectified.mapv(|x| x / rect_norm);
        }

        // GAC sampling around admissible direction
        self.total_selections += 1;
        self.select_gac(&mu_dir, rng)
    }

    /// Diagnostic snapshot. `total_selections` counts all `select()` calls
    /// (admissible + rejected). `total_rejections` — subset which were
    /// inadmissible. Rate = rejections / selections.
    pub fn stats(&self) -> PolarizationStats {
        let rejection_rate = if self.total_selections > 0 {
            self.total_rejections as f32 / self.total_selections as f32
        } else {
            0.0
        };
        PolarizationStats {
            d: self.d,
            k: self.k,
            kappa: self.kappa,
            scale: self.scale,
            total_selections: self.total_selections,
            total_rejections: self.total_rejections,
            rejection_rate,
        }
    }
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PolarizationStats {
    pub d: usize,
    pub k: usize,
    pub kappa: f32,
    pub scale: f32,
    pub total_selections: u64,
    pub total_rejections: u64,
    pub rejection_rate: f32,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn construction_from_soul_axis() {
        let soul = Array1::from_vec(vec![3.0, 4.0, 0.0]);
        let f = PolarizationFilter::from_soul_axis(soul);
        assert_eq!(f.k, 1);
        assert_eq!(f.d, 3);
        // Normalized
        let n = f.cone_basis[[0, 0]].powi(2)
            + f.cone_basis[[0, 1]].powi(2)
            + f.cone_basis[[0, 2]].powi(2);
        assert!((n - 1.0).abs() < 1e-5);
        // Direction preserved (3,4,0) → (0.6, 0.8, 0)
        assert!((f.cone_basis[[0, 0]] - 0.6).abs() < 1e-5);
        assert!((f.cone_basis[[0, 1]] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn construction_from_soul_and_conscience() {
        let soul = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let conscience =
            Array2::from_shape_vec((2, 4), vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let f = PolarizationFilter::from_soul_and_conscience(soul, conscience);
        assert_eq!(f.k, 3); // 1 soul + 2 conscience
        assert_eq!(f.d, 4);
    }

    #[test]
    fn project_to_basis_orthogonal_axes() {
        // Cone basis = 2 orthogonal axes в R^3
        let basis = Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let f = PolarizationFilter::new(basis, 5.0, 1.0);
        let a = Array1::from_vec(vec![0.6, 0.8, 0.0]);
        let coeffs = f.project_to_basis(&a);
        assert!((coeffs[0] - 0.6).abs() < 1e-5);
        assert!((coeffs[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn admissibility_positive_coeffs() {
        let basis = Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let f = PolarizationFilter::new(basis, 5.0, 1.0);

        let positive = Array1::from_vec(vec![0.5, 0.5, 0.0]);
        assert!(f.is_admissible(&positive));

        let negative_first = Array1::from_vec(vec![-0.5, 0.5, 0.0]);
        assert!(!f.is_admissible(&negative_first));

        let negative_both = Array1::from_vec(vec![-0.5, -0.5, 0.0]);
        assert!(!f.is_admissible(&negative_both));
    }

    #[test]
    fn defuse_violation_orthogonal_projection() {
        let basis = Array2::from_shape_vec((1, 3), vec![1.0, 0.0, 0.0]).unwrap();
        let f = PolarizationFilter::new(basis, 5.0, 1.0);

        let action = Array1::from_vec(vec![1.0, 1.0, 1.0]);
        let hostile_dir = Array1::from_vec(vec![0.0, 1.0, 0.0]);
        let defused = f.defuse_violation(&action, &hostile_dir);
        // Component along (0,1,0) removed → (1, 0, 1)
        assert!((defused[0] - 1.0).abs() < 1e-5);
        assert!(defused[1].abs() < 1e-5);
        assert!((defused[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sample_direction_normalized() {
        let mut rng = StdRng::seed_from_u64(13);
        let basis = Array2::from_shape_vec((1, 4), vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        let f = PolarizationFilter::new(basis, 10.0, 1.0);
        let mu = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let s = f.sample_direction(&mu, &mut rng);
        let n = s.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-5, "sample norm = {}", n);
    }

    #[test]
    fn gac_selection_concentrates_near_mu_with_high_kappa() {
        let mut rng = StdRng::seed_from_u64(17);
        let basis = Array2::from_shape_vec((1, 4), vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        let mut f = PolarizationFilter::new(basis, 20.0, 1.0); // high kappa
        let mu = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);

        // Sample multiple, average direction should be close к mu
        let mut acc = Array1::<f32>::zeros(4);
        let n = 50;
        for _ in 0..n {
            acc = acc + f.select_gac(&mu, &mut rng);
        }
        acc = acc / n as f32;
        // High kappa → committed → mean close к mu (dim 0 dominant)
        assert!(acc[0] > 0.5, "mean dim 0 = {}", acc[0]);
        assert!(acc[1].abs() < 0.4, "mean dim 1 = {}", acc[1]);
    }

    #[test]
    fn select_admissible_proposal_passes_through() {
        let mut rng = StdRng::seed_from_u64(19);
        let basis = Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let mut f = PolarizationFilter::new(basis, 20.0, 1.0); // high kappa, committed
        let admissible = Array1::from_vec(vec![0.7, 0.7, 0.1]);
        let _result = f.select(&admissible, &mut rng);
        // Should not be rejected
        assert_eq!(f.total_rejections, 0);
        assert_eq!(f.total_selections, 1);
    }

    #[test]
    fn select_rejects_inadmissible_proposal() {
        let mut rng = StdRng::seed_from_u64(23);
        let basis = Array2::from_shape_vec((2, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let mut f = PolarizationFilter::new(basis, 20.0, 1.0);
        let inadmissible = Array1::from_vec(vec![-1.0, -1.0, 0.0]);
        let result = f.select(&inadmissible, &mut rng);
        // Rejection logged
        assert_eq!(f.total_rejections, 1);
        assert_eq!(f.total_selections, 1);
        // Result не zero (defused + sampled)
        let n = result.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(n > 0.0, "result norm = {}", n);
    }

    #[test]
    fn serde_roundtrip() {
        let basis =
            Array2::from_shape_vec((2, 4), vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        let f = PolarizationFilter::new(basis, 7.5, 1.5);
        let json = serde_json::to_string(&f).expect("serialize");
        let restored: PolarizationFilter = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.k, 2);
        assert_eq!(restored.d, 4);
        assert!((restored.kappa - 7.5).abs() < 1e-6);
        assert!((restored.scale - 1.5).abs() < 1e-6);
    }

    #[test]
    fn stats_track_selections_and_rejections() {
        let mut rng = StdRng::seed_from_u64(29);
        let basis = Array2::from_shape_vec((1, 3), vec![1.0, 0.0, 0.0]).unwrap();
        let mut f = PolarizationFilter::new(basis, 10.0, 1.0);

        // 3 admissible
        for _ in 0..3 {
            let _ = f.select(&Array1::from_vec(vec![1.0, 0.0, 0.0]), &mut rng);
        }
        // 2 inadmissible
        for _ in 0..2 {
            let _ = f.select(&Array1::from_vec(vec![-1.0, 0.0, 0.0]), &mut rng);
        }

        let s = f.stats();
        assert_eq!(s.total_selections, 5);
        assert_eq!(s.total_rejections, 2);
        assert!((s.rejection_rate - 0.4).abs() < 1e-5);
    }
}
