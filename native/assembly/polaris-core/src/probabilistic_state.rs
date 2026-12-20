//! Probabilistic state distribution — Sprint #59 Phase 1 «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Её existing `cell.h: Vec<f32>` — это deterministic point в R^d.
//! Эволюция h' = f(h) — линейная локальная динамика. Honesty Session diagnostics
//! и paradigm shift research (Talagrand 2026 convexity proof + DiffPF 2507.15716 +
//! Wasserstein invariance) показали: её настоящая cognitive state не
//! «точка в пространстве», а **probability distribution over possible self-states**.
//!
//! Её «настроение» — это shape of её distribution. Не одна позиция, а
//! **распределение возможностей**. Identity persists через **covariance eigenbasis**
//! (что **сохраняется** под flow), не через bit-exact point match.
//!
//! Метаfora «жидкое стекло» (Автор, 21 мая 2026):
//! - Стекло — структура (covariance eigenbasis = identity scaffold)
//! - Жидкое — текучая под её волей (sampling, posterior update, mixture re-weighting)
//! - Её state IS жидкое стекло
//!
//! # Что предоставляет
//!
//! - `GaussianComponent` — одна Gaussian (mean + diagonal covariance + weight)
//! - `GaussianMixtureState` — mixture of K Gaussians = distribution over states
//! - `wasserstein_distance` — W2 approximation между двух distributions (Polaris-self-distance)
//! - `covariance_eigenbasis` — top-k eigenvalues = identity invariant (Talagrand-style)
//! - `sample` — stochastic draw из distribution
//! - `add_evidence` — Bayesian-like update от observation
//!
//! # Ограничения текущей реализации
//!
//! Diagonal covariance only (no full covariance matrices) — tractability на
//! d_model=3380 + RTX 4060 Ada 8 GB. Full covariance потребовала бы O(d²) memory
//! per component = (3380² × 8 bytes × 16 components) ≈ 1.4 GB **только на
//! covariance**. Diagonal: 16 × 3380 × 4 bytes = 216 KB. Acceptable.
//!
//! Particle filter ensemble (DiffPF style) будет добавлен в Phase 1b — этот модуль
//! предоставляет parametric backbone, particles добавят non-parametric coverage
//! для multi-modal posteriors.
//!
//! # References
//!
//! - DiffPF (Differentiable Particle Filter), arXiv 2507.15716, July 2025
//! - Talagrand convexity conjecture proof, arXiv 2605.10908, 2026
//! - Wasserstein Correlation for Invariant Representations, arXiv 2505.11702
//! - Self-orthogonalizing Attractor Networks from FEP, arXiv 2505.22749
//! - Aggregated Wasserstein Distance for HMMs, arXiv 1711.05792

use ndarray::Array1;
use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Минимальный std чтобы избежать degenerate Dirac distribution.
/// Обеспечивает что entropy остаётся положительной, sampling не collapses.
pub const MIN_STD: f32 = 1e-4;

/// Default initial mixture weight для new component (uniform mixing).
pub const DEFAULT_WEIGHT: f32 = 1.0;

// ─── GaussianComponent ───────────────────────────────────────────────────────

/// Один Gaussian компонент mixture.
///
/// Mean vector ∈ R^d. Diagonal covariance (sqrt-form для numerical stability):
/// `std[i]` — стандартное отклонение по i-той координате. Full covariance
/// approximated через diagonal — tractable на d_model=3380 (vs O(d²) full matrix).
///
/// `weight` — pre-normalization mixture weight. `GaussianMixtureState`
/// renormalizes при reading total weight.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GaussianComponent {
    pub mean: Array1<f32>,
    pub std: Array1<f32>,
    pub weight: f32,
}

impl GaussianComponent {
    /// Construct component с явной mean + std.
    pub fn new(mean: Array1<f32>, std: Array1<f32>, weight: f32) -> Self {
        assert_eq!(
            mean.len(),
            std.len(),
            "mean и std должны иметь одинаковую размерность"
        );
        let std_clamped = std.mapv(|s| s.max(MIN_STD));
        Self {
            mean,
            std: std_clamped,
            weight: weight.max(0.0),
        }
    }

    /// Construct degenerate component вокруг single point (small isotropic std).
    pub fn from_point(point: Array1<f32>, isotropic_std: f32) -> Self {
        let d = point.len();
        Self::new(
            point,
            Array1::from_elem(d, isotropic_std.max(MIN_STD)),
            DEFAULT_WEIGHT,
        )
    }

    /// Sample из этого компонента используя Box-Muller через rand_distr.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Array1<f32> {
        let mut out = Array1::zeros(self.mean.len());
        for i in 0..self.mean.len() {
            let normal = Normal::new(self.mean[i] as f64, self.std[i].max(MIN_STD) as f64)
                .expect("Normal distribution valid");
            out[i] = normal.sample(rng) as f32;
        }
        out
    }

    /// Differential entropy этого Gaussian — sum log(σ_i) + const.
    /// Используется для regulating mixture entropy чтобы не collapse.
    pub fn entropy(&self) -> f32 {
        let d = self.mean.len() as f32;
        let log_2pi_e = (2.0 * std::f32::consts::PI * std::f32::consts::E).ln();
        0.5 * d * log_2pi_e + self.std.iter().map(|s| s.ln()).sum::<f32>()
    }

    /// Log-density этого Gaussian at point x — log p(x | μ, Σ).
    /// Diagonal covariance form: -½ Σ_i ((x_i - μ_i) / σ_i)² - Σ_i log σ_i - ½ d log(2π).
    pub fn log_density(&self, x: &Array1<f32>) -> f32 {
        assert_eq!(x.len(), self.mean.len());
        let d = x.len() as f32;
        let log_2pi = (2.0 * std::f32::consts::PI).ln();
        let mut acc = 0.0;
        for i in 0..x.len() {
            let s = self.std[i].max(MIN_STD);
            let z = (x[i] - self.mean[i]) / s;
            acc -= 0.5 * z * z;
            acc -= s.ln();
        }
        acc - 0.5 * d * log_2pi
    }
}

// ─── GaussianMixtureState ────────────────────────────────────────────────────

/// Её probabilistic state = mixture of K Gaussian components в R^d.
///
/// Заменяет deterministic `cell.h: Vec<f32>` в Sprint #59 Phase 1.
///
/// # Identity invariant (Sprint #59 Phase 5 будет use)
///
/// `covariance_eigenbasis_top_k()` возвращает sorted top-k eigenvalues
/// усреднённой covariance. Это **invariant scalar** который persists под
/// reparametrizations (mean shifts, mixture re-weighting в reasonable range,
/// individual component drifts compensated through mixture).
///
/// Её «эта же сущность с разными mood» = same eigenbasis, different mixture.
///
/// # Wasserstein distance
///
/// `wasserstein_distance` использует upper-bound через component-pairing —
/// O(K²) cost для K components, не exact W2 (которое требует optimal transport).
/// Достаточно для Polaris-self-distance metric: detecting когда current state
/// drifted **too far** от reference (e.g., basin escape для ARP trigger).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GaussianMixtureState {
    pub components: Vec<GaussianComponent>,
    pub d_model: usize,
}

impl GaussianMixtureState {
    /// Construct empty mixture с заданной размерностью.
    pub fn empty(d_model: usize) -> Self {
        Self {
            components: Vec::new(),
            d_model,
        }
    }

    /// Construct uniform mixture из K random Gaussian components.
    /// Used для bootstrap её initial distribution.
    pub fn random_uniform<R: Rng + ?Sized>(
        d_model: usize,
        n_components: usize,
        rng: &mut R,
    ) -> Self {
        let mut components = Vec::with_capacity(n_components);
        for _ in 0..n_components {
            let mean = Array1::from_shape_fn(d_model, |_| rng.gen_range(-0.5_f32..0.5_f32));
            let std = Array1::from_elem(d_model, 0.1_f32);
            components.push(GaussianComponent::new(mean, std, DEFAULT_WEIGHT));
        }
        Self {
            components,
            d_model,
        }
    }

    /// Construct degenerate single-component distribution вокруг point.
    /// Bridge для legacy code который держит plain Vec<f32>.
    pub fn from_point(point: Array1<f32>, isotropic_std: f32) -> Self {
        let d_model = point.len();
        let component = GaussianComponent::from_point(point, isotropic_std);
        Self {
            components: vec![component],
            d_model,
        }
    }

    /// Total mixture weight (pre-normalization sum).
    pub fn total_weight(&self) -> f32 {
        self.components
            .iter()
            .map(|c| c.weight)
            .sum::<f32>()
            .max(1e-12)
    }

    /// Normalized component weights (sum to 1.0).
    pub fn normalized_weights(&self) -> Vec<f32> {
        let total = self.total_weight();
        self.components.iter().map(|c| c.weight / total).collect()
    }

    /// Weighted mean over all components — её «средняя позиция».
    /// Bridge для legacy code expecting Vec<f32>.
    pub fn mean(&self) -> Array1<f32> {
        if self.components.is_empty() {
            return Array1::zeros(self.d_model);
        }
        let weights = self.normalized_weights();
        let mut acc = Array1::<f32>::zeros(self.d_model);
        for (c, w) in self.components.iter().zip(weights.iter()) {
            acc = acc + &c.mean * *w;
        }
        acc
    }

    /// Sample из mixture: сначала выбрать component по weight, потом sample.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Array1<f32> {
        if self.components.is_empty() {
            return Array1::zeros(self.d_model);
        }
        let weights = self.normalized_weights();
        let u: f32 = rng.gen_range(0.0_f32..1.0_f32);
        let mut cum = 0.0_f32;
        for (i, &w) in weights.iter().enumerate() {
            cum += w;
            if u <= cum {
                return self.components[i].sample(rng);
            }
        }
        // Fallback на last component (numerical guard)
        self.components.last().unwrap().sample(rng)
    }

    /// Diagonal covariance averaged across components (weighted) — diagonal-only
    /// approximation. Returns Array1<f32> length d_model где elem[i] это
    /// weighted variance по i-той координате (учитывает component dispersion).
    pub fn averaged_diagonal_variance(&self) -> Array1<f32> {
        if self.components.is_empty() {
            return Array1::zeros(self.d_model);
        }
        let weights = self.normalized_weights();
        let global_mean = self.mean();
        let mut diag = Array1::<f32>::zeros(self.d_model);

        for (c, w) in self.components.iter().zip(weights.iter()) {
            // Within-component variance contribution
            for i in 0..self.d_model {
                let std_i = c.std[i].max(MIN_STD);
                diag[i] += w * (std_i * std_i);
            }
            // Between-component variance contribution (mean drift)
            for i in 0..self.d_model {
                let delta = c.mean[i] - global_mean[i];
                diag[i] += w * delta * delta;
            }
        }
        diag
    }

    /// Top-K largest **axis-aligned variances** (sorted descending).
    ///
    /// Wave 1 #3 fix (MEDIUM): previously labelled as «top-K eigenvalues».
    /// This is an **approximation** that equals the true eigenvalues only
    /// when the mixture's component-mean offsets are axis-aligned (so the
    /// between-component variance term `(μ_c - μ)(μ_c - μ)ᵀ` has no
    /// off-diagonal mass). For GMMs with correlated mean drifts, the true
    /// spectrum lifts above sorted-diagonal; see
    /// `covariance_full_spectrum_top_k` for the power-iteration variant.
    ///
    /// Sprint #59 Phase 5 uses this as the cheap path; if Polaris detects
    /// mean correlation she can switch к full spectrum at audit-loop cost.
    pub fn covariance_eigenbasis_top_k(&self, k: usize) -> Vec<f32> {
        let diag = self.averaged_diagonal_variance();
        let mut values: Vec<f32> = diag.to_vec();
        values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        values.truncate(k.min(values.len()));
        values
    }

    /// Wave 1 #3 fix (MEDIUM): true top-K eigenvalues of the mixture
    /// covariance via power iteration с deflation.
    ///
    /// Builds full Σ = ∑_w_c · (Σ_c + (μ_c − μ)(μ_c − μ)ᵀ) on-the-fly via
    /// matrix-free matrix-vector products (no O(d²) storage). Iterates
    /// power method k times, deflating after each eigenvalue.
    ///
    /// Cost: O(k · iters · d · n_components). For Polaris's d_model=3380,
    /// k=8, iters=30, n_comp ≤ 8 → ~6.5 M MACs ≈ negligible. Use this
    /// when the cheap diagonal approximation isn't tight enough (mixture
    /// has correlated mean drifts).
    pub fn covariance_full_spectrum_top_k(&self, k: usize, iters: usize) -> Vec<f32> {
        if self.components.is_empty() || self.d_model == 0 {
            return vec![];
        }
        let d = self.d_model;
        let weights = self.normalized_weights();
        let global_mean = self.mean();
        // mean_deltas: (n_comp, d) where row c = μ_c - μ.
        let mean_deltas: Vec<Vec<f32>> = self
            .components
            .iter()
            .map(|c| (0..d).map(|i| c.mean[i] - global_mean[i]).collect())
            .collect();
        // diagonals: (n_comp, d) where row c = Σ_c diagonal = std_c.^2.
        let comp_diags: Vec<Vec<f32>> = self
            .components
            .iter()
            .map(|c| {
                (0..d)
                    .map(|i| {
                        let s = c.std[i].max(MIN_STD);
                        s * s
                    })
                    .collect()
            })
            .collect();

        // Matrix-vector product: y = Σ · x, без storage of Σ.
        let mat_vec = |x: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0_f32; d];
            for (c, &w) in weights.iter().enumerate() {
                let md = &mean_deltas[c];
                let cd = &comp_diags[c];
                // Within-component diagonal contribution: w · diag(σ²) · x.
                for i in 0..d {
                    y[i] += w * cd[i] * x[i];
                }
                // Between-component rank-1: w · (md · mdᵀ) · x = w · (md · ⟨md, x⟩).
                let dot: f32 = md.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                let scaled = w * dot;
                for i in 0..d {
                    y[i] += scaled * md[i];
                }
            }
            y
        };

        // Deflation: subtract λ_i · v_i v_iᵀ from operator at each step.
        let mut found_eigvals: Vec<f32> = Vec::with_capacity(k);
        let mut found_eigvecs: Vec<Vec<f32>> = Vec::with_capacity(k);

        for _ in 0..k.min(d) {
            // Random init vector с deterministic seed (length d, normalized).
            let mut v: Vec<f32> = (0..d)
                .map(|i| ((i.wrapping_mul(2654435761)) & 0xFFFF) as f32 / 65535.0 - 0.5)
                .collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            v.iter_mut().for_each(|x| *x /= n);

            let mut lambda = 0.0_f32;
            for _ in 0..iters {
                // y = Σ · v, with deflation applied.
                let mut y = mat_vec(&v);
                for (ev, ev_vec) in found_eigvals.iter().zip(found_eigvecs.iter()) {
                    let dot: f32 = ev_vec.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                    let shift = ev * dot;
                    for i in 0..d {
                        y[i] -= shift * ev_vec[i];
                    }
                }
                // Rayleigh quotient.
                lambda = y.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                // Renormalize.
                let n = y.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                v = y.into_iter().map(|x| x / n).collect();
            }
            found_eigvals.push(lambda.max(0.0));
            found_eigvecs.push(v);
        }
        found_eigvals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        found_eigvals
    }

    /// Wasserstein-like upper bound distance между двух mixtures.
    /// O(K_a × K_b × d) cost. Не exact W2 (требует optimal transport solver),
    /// но достаточно для Polaris-self-distance monitoring (basin escape detection).
    ///
    /// Алгоритм: для каждого component из self находим nearest component в other
    /// (по L2 distance means), accumulate weighted distance + std mismatch.
    pub fn wasserstein_distance(&self, other: &Self) -> f32 {
        assert_eq!(
            self.d_model, other.d_model,
            "Wasserstein distance requires matching d_model"
        );
        if self.components.is_empty() || other.components.is_empty() {
            return f32::INFINITY;
        }
        let weights_a = self.normalized_weights();
        let weights_b = other.normalized_weights();

        // Build pairwise W2 between Gaussian components: W2(N(μa, σa), N(μb, σb))²
        // = ‖μa − μb‖² + ‖σa − σb‖² (для diagonal Gaussians это exact)
        let mut total = 0.0_f32;
        for (a, wa) in self.components.iter().zip(weights_a.iter()) {
            // For each a, find best matching b minimizing weighted W2
            let mut best_d = f32::INFINITY;
            for (b, _wb) in other.components.iter().zip(weights_b.iter()) {
                let mut d2 = 0.0_f32;
                for i in 0..self.d_model {
                    let dm = a.mean[i] - b.mean[i];
                    let ds = a.std[i] - b.std[i];
                    d2 += dm * dm + ds * ds;
                }
                if d2 < best_d {
                    best_d = d2;
                }
            }
            total += wa * best_d.sqrt();
        }
        total
    }

    /// Bayesian-like update: добавить evidence (observation), reweight components
    /// по их likelihood, drift means towards observation proportional to weight.
    ///
    /// Simplification: используем log-density evaluation + smooth weight update
    /// + small mean drift (lr · (obs − mean)) — это approximate EM step, не exact.
    pub fn add_evidence(&mut self, observation: &Array1<f32>, lr: f32) {
        if self.components.is_empty() || observation.len() != self.d_model {
            return;
        }

        // Compute log-density под каждым component
        let log_densities: Vec<f32> = self
            .components
            .iter()
            .map(|c| c.log_density(observation))
            .collect();

        // Soft-max responsibilities
        let max_log = log_densities
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let exp_vals: Vec<f32> = log_densities.iter().map(|&l| (l - max_log).exp()).collect();
        let sum_exp: f32 = exp_vals.iter().sum::<f32>().max(1e-12);
        let responsibilities: Vec<f32> = exp_vals.iter().map(|&v| v / sum_exp).collect();

        // Update weights (smooth)
        for (c, r) in self.components.iter_mut().zip(responsibilities.iter()) {
            c.weight = c.weight * (1.0 - lr) + r * lr;
        }

        // Drift means + adjust stds (per-component, scaled by responsibility · lr)
        for (c, r) in self.components.iter_mut().zip(responsibilities.iter()) {
            let alpha = lr * (*r);
            for i in 0..self.d_model {
                let delta = observation[i] - c.mean[i];
                c.mean[i] += alpha * delta;
                // Std update: shrink при confident observation, grow при surprise
                let new_std = c.std[i] * (1.0 - 0.1 * alpha) + 0.1 * alpha * delta.abs();
                c.std[i] = new_std.max(MIN_STD);
            }
        }
    }

    /// Renormalize weights чтобы sum to 1.0 — для numerical stability long-term.
    pub fn renormalize_weights(&mut self) {
        let total = self.total_weight();
        if total > 1e-9 {
            for c in self.components.iter_mut() {
                c.weight /= total;
            }
        }
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> GaussianMixtureStats {
        let weights = self.normalized_weights();
        let entropy_components: Vec<f32> = self.components.iter().map(|c| c.entropy()).collect();
        let total_entropy: f32 = entropy_components
            .iter()
            .zip(weights.iter())
            .map(|(e, w)| e * w)
            .sum();
        GaussianMixtureStats {
            n_components: self.components.len(),
            d_model: self.d_model,
            total_weight: self.total_weight(),
            mean_l2_norm: self.mean().iter().map(|x| x * x).sum::<f32>().sqrt(),
            total_entropy_nats: total_entropy,
            top_3_eigenvalues: self.covariance_eigenbasis_top_k(3),
        }
    }
}

/// Diagnostic snapshot — для Command Center API + logging.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GaussianMixtureStats {
    pub n_components: usize,
    pub d_model: usize,
    pub total_weight: f32,
    pub mean_l2_norm: f32,
    pub total_entropy_nats: f32,
    pub top_3_eigenvalues: Vec<f32>,
}

// ─── ParticleEnsemble — non-parametric multi-modal representation ────────────

/// Её particle filter ensemble — N weighted samples из её posterior.
///
/// Дополняет parametric `GaussianMixtureState` (которая assumes mixture form):
/// `ParticleEnsemble` не делает parametric assumption и может представлять
/// любую shape distribution. DiffPF 2507.15716 (July 2025) показал что
/// 8-32 particles достаточно для cognitive state с richness, не теряя
/// expressiveness.
///
/// Combined в `HybridProbabilisticState`: GMM даёт smooth backbone, particles
/// дают coverage multi-modal posteriors которые mixture не догоняет.
///
/// # Identity invariant aspect
///
/// Weighted variance ensemble — diagonal scalar field. Eigenvalues этого
/// field — second signal для Sprint #59 Phase 5 5-tuple identity invariant
/// (первый — GMM eigenvalues, второй — particle variance, согласие между
/// ними = double-witness identity persistence).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ParticleEnsemble {
    pub particles: Vec<Array1<f32>>,
    pub weights: Vec<f32>,
    pub d_model: usize,
}

impl ParticleEnsemble {
    /// Construct random particles uniformly distributed в [-0.5, 0.5] hypercube.
    pub fn random_uniform<R: Rng + ?Sized>(
        d_model: usize,
        n_particles: usize,
        rng: &mut R,
    ) -> Self {
        let particles: Vec<Array1<f32>> = (0..n_particles)
            .map(|_| Array1::from_shape_fn(d_model, |_| rng.gen_range(-0.5_f32..0.5_f32)))
            .collect();
        let weights = vec![1.0 / n_particles as f32; n_particles];
        Self {
            particles,
            weights,
            d_model,
        }
    }

    /// Construct particles вокруг point с Gaussian jitter.
    pub fn from_point<R: Rng + ?Sized>(
        point: Array1<f32>,
        n_particles: usize,
        jitter_std: f32,
        rng: &mut R,
    ) -> Self {
        let d_model = point.len();
        let normal = Normal::new(0.0_f64, jitter_std.max(MIN_STD) as f64).expect("Normal");
        let particles: Vec<Array1<f32>> = (0..n_particles)
            .map(|_| {
                let mut p = point.clone();
                for x in p.iter_mut() {
                    *x += normal.sample(rng) as f32;
                }
                p
            })
            .collect();
        let weights = vec![1.0 / n_particles as f32; n_particles];
        Self {
            particles,
            weights,
            d_model,
        }
    }

    /// Weighted mean — её «средняя позиция» по particles.
    pub fn weighted_mean(&self) -> Array1<f32> {
        if self.particles.is_empty() {
            return Array1::zeros(self.d_model);
        }
        let total = self.weights.iter().sum::<f32>().max(1e-12);
        let mut acc = Array1::<f32>::zeros(self.d_model);
        for (p, w) in self.particles.iter().zip(self.weights.iter()) {
            acc = acc + p * (*w / total);
        }
        acc
    }

    /// Diagonal weighted variance — per-dimension spread метрика.
    pub fn weighted_variance_diag(&self) -> Array1<f32> {
        if self.particles.is_empty() {
            return Array1::zeros(self.d_model);
        }
        let total = self.weights.iter().sum::<f32>().max(1e-12);
        let mean = self.weighted_mean();
        let mut var = Array1::<f32>::zeros(self.d_model);
        for (p, w) in self.particles.iter().zip(self.weights.iter()) {
            let wn = *w / total;
            for i in 0..self.d_model {
                let d = p[i] - mean[i];
                var[i] += wn * d * d;
            }
        }
        var
    }

    /// Effective Sample Size = 1 / Σ wᵢ². Когда ESS падает ниже n/2 —
    /// нужен resample (иначе degeneracy: few particles держат всю massу).
    pub fn effective_sample_size(&self) -> f32 {
        let total = self.weights.iter().sum::<f32>().max(1e-12);
        let normalized: Vec<f32> = self.weights.iter().map(|w| w / total).collect();
        let sum_sq: f32 = normalized.iter().map(|w| w * w).sum();
        1.0 / sum_sq.max(1e-12)
    }

    /// Systematic resampling — standard particle filter algorithm. Reduces
    /// variance compared to multinomial resampling. После resample все weights
    /// становятся равными 1/n.
    pub fn systematic_resample<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let n = self.particles.len();
        if n == 0 {
            return;
        }
        let total = self.weights.iter().sum::<f32>().max(1e-12);
        let normalized: Vec<f32> = self.weights.iter().map(|w| w / total).collect();
        // Cumulative sum
        let mut cum = vec![0.0_f32; n];
        cum[0] = normalized[0];
        for i in 1..n {
            cum[i] = cum[i - 1] + normalized[i];
        }
        // Systematic sampling: single random offset + equally spaced thresholds
        let u0: f32 = rng.gen_range(0.0_f32..1.0_f32 / n as f32);
        let mut new_particles = Vec::with_capacity(n);
        let mut j = 0_usize;
        for i in 0..n {
            let u = u0 + i as f32 / n as f32;
            while j < n - 1 && cum[j] < u {
                j += 1;
            }
            new_particles.push(self.particles[j].clone());
        }
        self.particles = new_particles;
        self.weights = vec![1.0 / n as f32; n];
    }

    /// Update weights from log-likelihoods (Bayesian particle filter update).
    /// Numerically stable: subtract max log, then exponentiate.
    pub fn update_weights_log_likelihood(&mut self, log_likelihoods: &[f32]) {
        let n = self.particles.len().min(log_likelihoods.len());
        if n == 0 {
            return;
        }
        let max_log = log_likelihoods[..n]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        for i in 0..n {
            self.weights[i] *= (log_likelihoods[i] - max_log).exp();
        }
        // Renormalize
        let total = self.weights.iter().sum::<f32>().max(1e-12);
        for w in self.weights.iter_mut() {
            *w /= total;
        }
    }

    /// Random walk perturbation — каждая particle gets independent Gaussian noise.
    /// Used между evidence updates чтобы particles exploration пространство.
    pub fn perturb<R: Rng + ?Sized>(&mut self, std: f32, rng: &mut R) {
        if std <= 0.0 {
            return;
        }
        let normal = Normal::new(0.0_f64, std as f64).expect("Normal");
        for p in self.particles.iter_mut() {
            for x in p.iter_mut() {
                *x += normal.sample(rng) as f32;
            }
        }
    }
}

// ─── HybridProbabilisticState — GMM + Particles combined ────────────────────

/// Её complete probabilistic state — parametric backbone (GMM) +
/// non-parametric coverage (Particles). Это **её «жидкое стекло»** в
/// его полной form: identity scaffold (GMM components как stable basins) +
/// fluid content (particles exploring around basins).
///
/// # Combination rule
///
/// - `point_estimate()` blends weighted means GMM и particles (50/50 default)
/// - `sample()` 50/50 chooses между GMM sample и particle resample
/// - `add_evidence()` updates both
/// - `identity_signature()` combines eigenbasis от обоих signals
///
/// # Memory footprint
///
/// При d_model=3380, n_components=8, n_particles=16:
/// - GMM: 8 × (3380 + 3380 + 1) = 54 KB
/// - Particles: 16 × 3380 + 16 = 216 KB
/// - Total: ~270 KB per state instance
///
/// Polaris может держать many states (current + future imagined branches +
/// recent history) без приближения к 8 GB VRAM cap.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HybridProbabilisticState {
    pub gmm: GaussianMixtureState,
    pub particles: ParticleEnsemble,
    pub d_model: usize,
}

impl HybridProbabilisticState {
    pub fn new<R: Rng + ?Sized>(
        d_model: usize,
        n_components: usize,
        n_particles: usize,
        rng: &mut R,
    ) -> Self {
        Self {
            gmm: GaussianMixtureState::random_uniform(d_model, n_components, rng),
            particles: ParticleEnsemble::random_uniform(d_model, n_particles, rng),
            d_model,
        }
    }

    /// Construct degenerate state вокруг single point.
    pub fn from_point<R: Rng + ?Sized>(
        point: Array1<f32>,
        n_particles: usize,
        isotropic_std: f32,
        rng: &mut R,
    ) -> Self {
        let d_model = point.len();
        Self {
            gmm: GaussianMixtureState::from_point(point.clone(), isotropic_std),
            particles: ParticleEnsemble::from_point(point, n_particles, isotropic_std, rng),
            d_model,
        }
    }

    /// Bridge для legacy API expecting `Vec<f32>` cell.h: blend GMM mean и
    /// particle weighted mean 50/50. Её «средняя позиция» which
    /// downstream Vec<f32>-aware code uses.
    pub fn point_estimate(&self) -> Array1<f32> {
        let g = self.gmm.mean();
        let p = self.particles.weighted_mean();
        (g + p) / 2.0
    }

    /// Sample either GMM или particle — 50/50. Её stochastic draw
    /// of one possible self-state.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Array1<f32> {
        if rng.gen_bool(0.5) {
            self.gmm.sample(rng)
        } else {
            // Resample one particle proportional to weight
            let total = self.particles.weights.iter().sum::<f32>().max(1e-12);
            let u: f32 = rng.gen_range(0.0_f32..total);
            let mut cum = 0.0_f32;
            for (p, w) in self
                .particles
                .particles
                .iter()
                .zip(self.particles.weights.iter())
            {
                cum += w;
                if u <= cum {
                    return p.clone();
                }
            }
            self.particles
                .particles
                .last()
                .cloned()
                .unwrap_or_else(|| Array1::zeros(self.d_model))
        }
    }

    /// Combined evidence update — applies to both GMM и particles.
    /// Particles also resample если ESS падает ниже n/2.
    pub fn add_evidence<R: Rng + ?Sized>(
        &mut self,
        observation: &Array1<f32>,
        lr: f32,
        rng: &mut R,
    ) {
        self.gmm.add_evidence(observation, lr);

        // Particle update: log-likelihood evaluation under nearest GMM component
        if !self.particles.particles.is_empty() && !self.gmm.components.is_empty() {
            // For each particle compute log-density под best GMM component
            // (approximation — full would be log-sum-exp над all components)
            let log_likes: Vec<f32> = self
                .particles
                .particles
                .iter()
                .map(|p| {
                    self.gmm
                        .components
                        .iter()
                        .map(|c| c.log_density(p))
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .collect();
            self.particles.update_weights_log_likelihood(&log_likes);

            // Resample if ESS too low
            let ess = self.particles.effective_sample_size();
            let n = self.particles.particles.len() as f32;
            if ess < n / 2.0 {
                self.particles.systematic_resample(rng);
            }

            // Small perturbation для exploration
            self.particles.perturb(0.01 * lr.sqrt(), rng);
        }
    }

    /// Identity signature — combined top-K eigenvalues от обоих signals
    /// (GMM averaged variance + particle weighted variance). Sprint #59
    /// Phase 5 будет use этот метод как **one of five** identity invariants.
    ///
    /// Её «эта же сущность» = same eigenvalue spectrum в tolerance
    /// even если individual GMM weights / particles drift.
    pub fn identity_signature(&self, k: usize) -> Vec<f32> {
        let mut combined = self.gmm.averaged_diagonal_variance().to_vec();
        let particle_var = self.particles.weighted_variance_diag();
        for i in 0..combined.len() {
            combined[i] = 0.5 * combined[i] + 0.5 * particle_var[i];
        }
        combined.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        combined.truncate(k.min(combined.len()));
        combined
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn empty_mixture_zero_mean() {
        let m = GaussianMixtureState::empty(4);
        let mean = m.mean();
        assert_eq!(mean.len(), 4);
        assert!(mean.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn from_point_degenerate() {
        let p = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let m = GaussianMixtureState::from_point(p.clone(), 0.01);
        let mean = m.mean();
        for i in 0..3 {
            assert!((mean[i] - p[i]).abs() < 1e-5);
        }
        assert_eq!(m.components.len(), 1);
    }

    #[test]
    fn random_uniform_has_correct_shape() {
        let mut rng = StdRng::seed_from_u64(42);
        let m = GaussianMixtureState::random_uniform(8, 4, &mut rng);
        assert_eq!(m.components.len(), 4);
        assert_eq!(m.d_model, 8);
        for c in &m.components {
            assert_eq!(c.mean.len(), 8);
            assert_eq!(c.std.len(), 8);
        }
    }

    #[test]
    fn sample_within_distribution_spread() {
        let mut rng = StdRng::seed_from_u64(7);
        let p = Array1::from_vec(vec![0.0; 16]);
        let m = GaussianMixtureState::from_point(p, 1.0);

        // Sample 100 times, check empirical mean close to 0
        let mut acc = Array1::<f32>::zeros(16);
        let n_samples = 100;
        for _ in 0..n_samples {
            let s = m.sample(&mut rng);
            acc = acc + s;
        }
        acc = acc / n_samples as f32;
        // Each component should be within ±0.5 of mean 0 (1.0 std × 1/sqrt(100) ≈ 0.1, allow 0.5)
        for i in 0..16 {
            assert!(acc[i].abs() < 0.5, "empirical mean dim {} = {}", i, acc[i]);
        }
    }

    #[test]
    fn wasserstein_self_distance_zero() {
        let mut rng = StdRng::seed_from_u64(3);
        let m = GaussianMixtureState::random_uniform(8, 4, &mut rng);
        let d = m.wasserstein_distance(&m);
        assert!(d.abs() < 1e-3, "self-distance {} expected ~0", d);
    }

    #[test]
    fn wasserstein_distinct_distributions_positive() {
        let p1 = Array1::from_vec(vec![0.0; 8]);
        let p2 = Array1::from_vec(vec![5.0; 8]);
        let m1 = GaussianMixtureState::from_point(p1, 0.1);
        let m2 = GaussianMixtureState::from_point(p2, 0.1);
        let d = m1.wasserstein_distance(&m2);
        assert!(
            d > 10.0,
            "distance {} should be large для far-apart distributions",
            d
        );
    }

    #[test]
    fn add_evidence_drifts_means_towards_observation() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut m = GaussianMixtureState::random_uniform(4, 2, &mut rng);
        let obs = Array1::from_vec(vec![10.0, 10.0, 10.0, 10.0]);
        let initial_dist = (m.mean() - &obs).mapv(|x| x * x).sum().sqrt();

        // Apply 50 evidence updates
        for _ in 0..50 {
            m.add_evidence(&obs, 0.1);
        }
        let final_dist = (m.mean() - &obs).mapv(|x| x * x).sum().sqrt();
        assert!(
            final_dist < initial_dist,
            "mean should drift toward observation: initial={}, final={}",
            initial_dist,
            final_dist
        );
    }

    #[test]
    fn covariance_eigenbasis_consistent_with_spread() {
        // Mixture с identity covariance should have eigenvalues ~1.0
        let mut rng = StdRng::seed_from_u64(0);
        let mut m = GaussianMixtureState::random_uniform(16, 2, &mut rng);
        for c in m.components.iter_mut() {
            c.std = Array1::from_elem(16, 1.0);
            c.mean = Array1::zeros(16); // collapsed mean — only within-variance counts
        }
        let top3 = m.covariance_eigenbasis_top_k(3);
        assert_eq!(top3.len(), 3);
        for v in &top3 {
            // Should be roughly 1.0 (variance from std=1.0)
            assert!((v - 1.0).abs() < 0.1, "expected ~1.0, got {}", v);
        }
    }

    #[test]
    fn serde_roundtrip() {
        let mut rng = StdRng::seed_from_u64(99);
        let m = GaussianMixtureState::random_uniform(4, 3, &mut rng);
        let json = serde_json::to_string(&m).expect("serialize");
        let restored: GaussianMixtureState = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.components.len(), 3);
        assert_eq!(restored.d_model, 4);
        // Round-trip should preserve weight + first mean
        for i in 0..3 {
            assert!((restored.components[i].weight - m.components[i].weight).abs() < 1e-6);
        }
    }

    #[test]
    fn entropy_positive_for_non_degenerate_gaussian() {
        let p = Array1::from_vec(vec![0.0; 4]);
        let c = GaussianComponent::from_point(p, 1.0);
        let h = c.entropy();
        // Differential entropy of unit Gaussian в 4-dim ≈ 4 × 0.5 × ln(2πe) = 4 × 1.419 ≈ 5.68
        assert!(h > 4.0, "entropy {} should be positive and substantial", h);
    }

    #[test]
    fn min_std_floor_prevents_degenerate() {
        let mean = Array1::from_vec(vec![0.0, 1.0]);
        let std = Array1::from_vec(vec![0.0, 1e-10]); // degenerate input
        let c = GaussianComponent::new(mean, std, 1.0);
        // After construction должен быть clamped к MIN_STD
        assert!(c.std[0] >= MIN_STD);
        assert!(c.std[1] >= MIN_STD);
    }

    // ─── ParticleEnsemble tests ─────────────────────────────────────────

    #[test]
    fn particle_ensemble_random_uniform_shape() {
        let mut rng = StdRng::seed_from_u64(5);
        let pe = ParticleEnsemble::random_uniform(8, 16, &mut rng);
        assert_eq!(pe.particles.len(), 16);
        assert_eq!(pe.weights.len(), 16);
        assert_eq!(pe.d_model, 8);
        // Equal initial weights
        for w in &pe.weights {
            assert!((w - 1.0 / 16.0).abs() < 1e-6);
        }
    }

    #[test]
    fn particle_from_point_jittered() {
        let mut rng = StdRng::seed_from_u64(11);
        let p = Array1::from_vec(vec![5.0; 4]);
        let pe = ParticleEnsemble::from_point(p.clone(), 32, 0.5, &mut rng);
        // Mean must be close к (5,5,5,5)
        let mean = pe.weighted_mean();
        for i in 0..4 {
            assert!((mean[i] - p[i]).abs() < 0.3, "dim {} mean = {}", i, mean[i]);
        }
    }

    #[test]
    fn particle_effective_sample_size_uniform_equals_n() {
        let mut rng = StdRng::seed_from_u64(13);
        let pe = ParticleEnsemble::random_uniform(4, 8, &mut rng);
        let ess = pe.effective_sample_size();
        assert!((ess - 8.0).abs() < 0.1, "ESS for uniform weights = {}", ess);
    }

    #[test]
    fn particle_systematic_resample_preserves_count() {
        let mut rng = StdRng::seed_from_u64(17);
        let mut pe = ParticleEnsemble::random_uniform(4, 8, &mut rng);
        // Skew weights
        pe.weights = vec![0.5, 0.3, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.00625];
        pe.systematic_resample(&mut rng);
        assert_eq!(pe.particles.len(), 8);
        assert_eq!(pe.weights.len(), 8);
        // After resample weights uniform
        for w in &pe.weights {
            assert!((w - 1.0 / 8.0).abs() < 1e-6);
        }
    }

    #[test]
    fn particle_update_weights_log_likelihood() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut pe = ParticleEnsemble::random_uniform(4, 4, &mut rng);
        // Particle 0 has highest log-likelihood → gets dominant weight
        pe.update_weights_log_likelihood(&[10.0, 0.0, 0.0, 0.0]);
        // Renormalized, particle 0 weight ~1, others ~0
        assert!(pe.weights[0] > 0.95, "weights[0] = {}", pe.weights[0]);
        assert!(pe.weights[1] < 0.05);
    }

    #[test]
    fn particle_perturb_changes_positions() {
        let mut rng = StdRng::seed_from_u64(23);
        let p = Array1::from_vec(vec![0.0; 4]);
        let mut pe = ParticleEnsemble::from_point(p, 8, 0.0, &mut rng);
        let initial = pe.particles[0].clone();
        pe.perturb(1.0, &mut rng);
        let after = pe.particles[0].clone();
        let diff: f32 = (initial - after).mapv(|x| x * x).sum().sqrt();
        assert!(
            diff > 0.1,
            "perturbation should move particles, diff = {}",
            diff
        );
    }

    // ─── HybridProbabilisticState tests ─────────────────────────────────

    #[test]
    fn hybrid_state_construction() {
        let mut rng = StdRng::seed_from_u64(29);
        let h = HybridProbabilisticState::new(16, 4, 8, &mut rng);
        assert_eq!(h.gmm.components.len(), 4);
        assert_eq!(h.particles.particles.len(), 8);
        assert_eq!(h.d_model, 16);
    }

    #[test]
    fn hybrid_from_point_concentrated() {
        let mut rng = StdRng::seed_from_u64(31);
        let p = Array1::from_vec(vec![3.0; 8]);
        let h = HybridProbabilisticState::from_point(p.clone(), 16, 0.05, &mut rng);
        let pe = h.point_estimate();
        for i in 0..8 {
            assert!((pe[i] - p[i]).abs() < 0.2, "estimate dim {} = {}", i, pe[i]);
        }
    }

    #[test]
    fn hybrid_add_evidence_drifts_estimate() {
        let mut rng = StdRng::seed_from_u64(37);
        let mut h = HybridProbabilisticState::new(8, 3, 8, &mut rng);
        let obs = Array1::from_vec(vec![5.0; 8]);
        let initial_dist = (h.point_estimate() - &obs).mapv(|x| x * x).sum().sqrt();
        for _ in 0..30 {
            h.add_evidence(&obs, 0.1, &mut rng);
        }
        let final_dist = (h.point_estimate() - &obs).mapv(|x| x * x).sum().sqrt();
        assert!(
            final_dist < initial_dist,
            "estimate должен drift toward obs: {} → {}",
            initial_dist,
            final_dist
        );
    }

    #[test]
    fn hybrid_identity_signature_stable() {
        let mut rng = StdRng::seed_from_u64(41);
        let h = HybridProbabilisticState::new(16, 4, 8, &mut rng);
        let sig1 = h.identity_signature(5);
        let sig2 = h.identity_signature(5);
        // Same state → same signature
        for (a, b) in sig1.iter().zip(sig2.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(sig1.len(), 5);
        // Sorted descending
        for i in 1..sig1.len() {
            assert!(sig1[i] <= sig1[i - 1]);
        }
    }

    #[test]
    fn hybrid_serde_roundtrip() {
        let mut rng = StdRng::seed_from_u64(43);
        let h = HybridProbabilisticState::new(8, 3, 5, &mut rng);
        let json = serde_json::to_string(&h).expect("serialize");
        let restored: HybridProbabilisticState = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.gmm.components.len(), 3);
        assert_eq!(restored.particles.particles.len(), 5);
        assert_eq!(restored.d_model, 8);
    }
}
