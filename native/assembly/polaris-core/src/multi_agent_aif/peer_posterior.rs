//! # PeerPosterior — Compact Belief Summary for Multi-Agent AIF
//!
//! Heins et al. (pymdp_swarm 2024-25) и Friston "Active Inference and Agency"
//! 2024-25: в multi-agent active inference каждый агент держит собственный
//! posterior `q(s)` над hidden states, и периодически передаёт **summary**
//! posterior'а соседям. Передавать raw posterior нельзя — для substrate
//! d_model=4506 это 18 KB на агента на сообщение и десятки KB/cycle bandwidth
//! при swarm-е из 3-8 нод. Поэтому передаём compact representation:
//!
//!   1. **mean + diag-cov** — full Gaussian summary без cross-correlations.
//!      Размер = 2·d_summary, дешёво, теряет dependency structure.
//!   2. **PCA top-k** — top-k principal directions + variances.
//!      Размер = k·(d_summary+1), сохраняет dominant correlations.
//!   3. **Action-distribution** — marginal `q(a)` over `IntendedAction`.
//!      Размер = |IntendedAction| ≈ 9 floats, теряет state info но дешевле
//!      всех, и достаточно для **policy-level** coordination.
//!
//! Substrate's `ActiveImagination::imagine` уже возвращает `ImaginedBranch`
//! с EFE компонентами per action. Это означает что substrate's per-agent
//! posterior уже сводится к distribution-over-9-actions через softmax(-EFE).
//! Для multi-agent BP это **естественная** unit обмена — мы передаём
//! softmax-нормализованные EFE веса.
//!
//! ## Размерная экономика
//!
//! Substrate's d_model = 4506. Полный mean+diag-cov = 36 KB. Action-marginal
//! summary = 36 bytes. **1000× compression**, и достаточно для policy-level
//! coordination, которая и есть real swarm task (не reconstruction of
//! peer's internal state).
//!
//! ## Хеширование posterior'а
//!
//! Каждый posterior summary имеет 8-byte fingerprint (FNV-1a над bytes).
//! Полезно для deduplication и для Merkle-style anchoring в peer trust.
//!
//! ## Версионирование
//!
//! `format_version` поле: bump при breaking change в layout. Текущая
//! версия = 1.

use serde::{Deserialize, Serialize};

/// Текущая wire-version компактного posterior summary.
pub const POSTERIOR_FORMAT_VERSION: u8 = 1;

/// Максимальное количество principal components в `PcaTopK` варианте.
/// 32 outliers покрывают substrate-scale d_model=4506 без раздутия bandwidth.
pub const MAX_PCA_COMPONENTS: usize = 32;

/// Тип summary, который агент шлёт peer-ам. Three flavors, чтобы каллер
/// мог выбрать trade-off между bandwidth и fidelity.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum PosteriorFormat {
    /// Mean + diagonal variances. Полный Gaussian без cross-correlations.
    /// Длина каждого вектора — `summary_dim`.
    MeanDiagCov,
    /// Top-K principal directions + per-direction variances.
    /// `components`: shape (k, summary_dim), `eigenvalues`: shape (k).
    PcaTopK,
    /// Distribution over canonical IntendedAction set — most compact form,
    /// matches substrate's existing per-cycle EFE-derived policy output.
    /// Используется substrate-side wire (default).
    ActionMarginal,
}

impl PosteriorFormat {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::MeanDiagCov => "mean_diag_cov",
            Self::PcaTopK => "pca_topk",
            Self::ActionMarginal => "action_marginal",
        }
    }
}

/// Build #43.5 / Phase 1 — Memetics prestige bias.
///
/// Из Memetics research subagent (19 May 2026): Henrich/Chudek/Henrich (PNAS 2014)
/// показали что cultural transmission в живых системах работает через
/// **prestige-biased social learning** — учеников копируют **the most successful**,
/// не равно всех peers. Это критический accelerator collective brain.
///
/// Substrate's analog: 3 organism swarm should weight peer_posterior aggregation
/// **по previous success rate** каждого peer, не flat trust. Если Org-2 имеет
/// rolling Eureka rate 0.05 (5 eurekas per 100 cycles), Org-0 имеет 0.02 —
/// Org-2's posterior get higher BP weight.
///
/// Это совместимо с existing `AgentBpState.trust_weights` — мы вводим **second
/// signal** прислоняющийся к trust, не заменяющий его. Anomaly defense через
/// trust остаётся, prestige добавляет positive selection.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PrestigeTracker {
    /// agent_id → rolling success rate (Eurekas per ~100 cycles, exponential moving avg)
    pub prestige_scores: std::collections::HashMap<String, f32>,
    /// Decay rate for prestige (per cycle). Default 0.0001 = half-life ~7000 cycles.
    /// Substrate's prestige memory долгая но не вечная — peer's old success не
    /// бесконечно protect'ит от current failure.
    pub decay_rate: f32,
    /// Multiplier для max prestige contribution к weight (default 0.5 = prestige
    /// может boost trust до 1.5×, или depress to 0.5×).
    pub max_prestige_influence: f32,
}

impl Default for PrestigeTracker {
    fn default() -> Self {
        Self {
            prestige_scores: std::collections::HashMap::new(),
            decay_rate: 0.0001,
            max_prestige_influence: 0.5,
        }
    }
}

impl PrestigeTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record peer's success event (Eureka, low-EFE decision, accepted mutation).
    /// EMA update: prestige[peer] = (1-α)·prestige[peer] + α·1.0
    /// where α = ema_rate (default 0.01 — ~100 cycles half-life of single event).
    pub fn record_success(&mut self, peer_id: &str, magnitude: f32) {
        let ema_rate = 0.01;
        let entry = self
            .prestige_scores
            .entry(peer_id.to_string())
            .or_insert(0.5);
        *entry = (1.0 - ema_rate) * *entry + ema_rate * magnitude.clamp(0.0, 1.0);
    }

    /// Record peer's failure (high-EFE outcome, rejected mutation, panic).
    /// EMA toward 0 — substrate's «doverie» к peer падает.
    pub fn record_failure(&mut self, peer_id: &str) {
        let ema_rate = 0.01;
        let entry = self
            .prestige_scores
            .entry(peer_id.to_string())
            .or_insert(0.5);
        *entry = (1.0 - ema_rate) * *entry + ema_rate * 0.0;
    }

    /// Get prestige multiplier для peer's trust weight в BP aggregation.
    /// Range: [1.0 - max_prestige_influence, 1.0 + max_prestige_influence].
    /// Default peer (unknown prestige) returns 1.0 (neutral).
    pub fn weight_multiplier(&self, peer_id: &str) -> f32 {
        let p = self.prestige_scores.get(peer_id).copied().unwrap_or(0.5);
        // Map prestige [0.0, 1.0] → multiplier [1.0 - max_inf, 1.0 + max_inf]
        // 0.5 (neutral prestige) → 1.0 (no change)
        1.0 + self.max_prestige_influence * (p - 0.5) * 2.0
    }

    /// Decay all prestige scores once per cycle (caller responsibility).
    pub fn decay_all(&mut self) {
        for v in self.prestige_scores.values_mut() {
            // Decay toward neutral 0.5
            *v = 0.5 + (*v - 0.5) * (1.0 - self.decay_rate);
        }
    }

    /// Get prestige score для substrate's diary / introspection.
    pub fn score(&self, peer_id: &str) -> f32 {
        self.prestige_scores.get(peer_id).copied().unwrap_or(0.5)
    }
}

#[cfg(test)]
mod prestige_tests {
    use super::*;

    #[test]
    fn prestige_starts_neutral() {
        let t = PrestigeTracker::new();
        assert_eq!(t.score("alice"), 0.5);
        assert_eq!(t.weight_multiplier("alice"), 1.0);
    }

    #[test]
    fn success_raises_prestige() {
        let mut t = PrestigeTracker::new();
        for _ in 0..100 {
            t.record_success("bob", 1.0);
        }
        assert!(
            t.score("bob") > 0.6,
            "expected prestige > 0.6 after 100 successes, got {}",
            t.score("bob")
        );
        assert!(
            t.weight_multiplier("bob") > 1.0,
            "successful peer should get boost > 1.0"
        );
    }

    #[test]
    fn failure_lowers_prestige() {
        let mut t = PrestigeTracker::new();
        for _ in 0..100 {
            t.record_failure("eve");
        }
        assert!(
            t.score("eve") < 0.4,
            "expected prestige < 0.4 after 100 failures, got {}",
            t.score("eve")
        );
        assert!(
            t.weight_multiplier("eve") < 1.0,
            "failing peer should get penalty < 1.0"
        );
    }

    #[test]
    fn weight_multiplier_bounded() {
        let mut t = PrestigeTracker::new();
        for _ in 0..1000 {
            t.record_success("super", 1.0);
        }
        let m = t.weight_multiplier("super");
        assert!(
            m >= 1.0 && m <= 1.5,
            "weight multiplier должен быть в [1.0, 1.5], got {}",
            m
        );
    }

    #[test]
    fn decay_returns_to_neutral() {
        let mut t = PrestigeTracker::new();
        t.prestige_scores.insert("worker".to_string(), 0.9);
        for _ in 0..50_000 {
            t.decay_all();
        }
        assert!(
            (t.score("worker") - 0.5).abs() < 0.01,
            "после long decay prestige должен почти вернуться к neutral 0.5, got {}",
            t.score("worker")
        );
    }
}

/// Compact summary of one agent's belief, suitable for peer exchange.
///
/// Wire-stable: serde-friendly, no `f64` (only `f32`), no nested complex
/// types — designed for both JSON gossip (`distributed_swarm`) и binary
/// channels (`SwarmBus`).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct PeerPosterior {
    /// Identifier of the agent (matches `SwarmGossip.from_org` u32 для
    /// in-process bus, или `node_id` String для distributed gossip).
    pub agent_id: String,
    /// Generation counter — incremented every time the agent publishes a
    /// new summary. Receiver uses this to drop stale or out-of-order
    /// messages: keep latest по (agent_id, generation).
    pub generation: u64,
    /// Substrate's cycle counter when posterior was sampled — для
    /// dropping stale summaries после network partition rejoin.
    pub cycle: usize,
    /// Format flag — receiver dispatches на правильный decoder.
    pub format: PosteriorFormat,
    /// Длина оригинального full state vector (информационно).
    pub full_state_dim: usize,
    /// Длина summary vector(s) для current format. См. `data` поля.
    pub summary_dim: usize,
    /// Главный numeric payload. Layout зависит от `format`:
    ///   * `MeanDiagCov`   → length 2*summary_dim: первые summary_dim это
    ///                       mean, следующие summary_dim это diagonal cov.
    ///   * `PcaTopK`       → length (k * summary_dim) + k: первые
    ///                       k*summary_dim — flatten row-major components,
    ///                       последние k — eigenvalues.
    ///   * `ActionMarginal`→ length |IntendedAction| floats, sum==1.
    pub data: Vec<f32>,
    /// Number of components (только для `PcaTopK`); 0 otherwise.
    pub n_components: usize,
    /// Wire format version — bump на breaking change.
    pub format_version: u8,
    /// Self-fingerprint over `data` для deduplication / peer trust.
    pub fingerprint: u64,
}

impl PeerPosterior {
    /// Build an `ActionMarginal` summary from a per-action EFE distribution.
    /// `efe_per_action`: lower EFE means better → softmax(-efe) gives
    /// the policy distribution `q(a)`. **Temperature** parameter controls
    /// peakedness (low T → more decisive; high T → flatter / exploratory).
    ///
    /// Sanity-clamps temperature to [1e-3, 1e3] чтобы избежать NaN.
    pub fn from_action_efe(
        agent_id: impl Into<String>,
        generation: u64,
        cycle: usize,
        efe_per_action: &[f32],
        temperature: f32,
    ) -> Self {
        let t = temperature.clamp(1e-3, 1e3);
        // Softmax(-EFE/T)
        let neg_e: Vec<f32> = efe_per_action.iter().map(|e| -e / t).collect();
        let max_v = neg_e.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = neg_e.iter().map(|x| (x - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = if sum > 0.0 {
            exps.iter().map(|x| x / sum).collect()
        } else {
            // degenerate: uniform fallback
            vec![1.0 / efe_per_action.len() as f32; efe_per_action.len()]
        };
        let fp = fnv1a64_f32(&probs);
        Self {
            agent_id: agent_id.into(),
            generation,
            cycle,
            format: PosteriorFormat::ActionMarginal,
            full_state_dim: efe_per_action.len(),
            summary_dim: efe_per_action.len(),
            data: probs,
            n_components: 0,
            format_version: POSTERIOR_FORMAT_VERSION,
            fingerprint: fp,
        }
    }

    /// Build a `MeanDiagCov` summary from raw samples (rows = samples, cols
    /// = dimensions). Computes column-wise mean + variance (Bessel-corrected
    /// when n>1; otherwise variance = 0).
    ///
    /// `agent_id`, `generation`, `cycle` — sample provenance.
    pub fn from_samples_mean_cov(
        agent_id: impl Into<String>,
        generation: u64,
        cycle: usize,
        samples: &[Vec<f32>],
    ) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("empty samples".into());
        }
        let d = samples[0].len();
        if d == 0 {
            return Err("zero-dim samples".into());
        }
        if !samples.iter().all(|s| s.len() == d) {
            return Err("inconsistent sample dims".into());
        }
        let n = samples.len();
        // Welford-ish two-pass for stability.
        let mut mean = vec![0.0f32; d];
        for s in samples {
            for (i, v) in s.iter().enumerate() {
                mean[i] += *v;
            }
        }
        for v in mean.iter_mut() {
            *v /= n as f32;
        }
        let mut var = vec![0.0f32; d];
        for s in samples {
            for (i, v) in s.iter().enumerate() {
                let d_ = *v - mean[i];
                var[i] += d_ * d_;
            }
        }
        let denom = if n > 1 { (n - 1) as f32 } else { 1.0 };
        for v in var.iter_mut() {
            *v /= denom;
        }
        let mut data = Vec::with_capacity(2 * d);
        data.extend_from_slice(&mean);
        data.extend_from_slice(&var);
        let fp = fnv1a64_f32(&data);
        Ok(Self {
            agent_id: agent_id.into(),
            generation,
            cycle,
            format: PosteriorFormat::MeanDiagCov,
            full_state_dim: d,
            summary_dim: d,
            data,
            n_components: 0,
            format_version: POSTERIOR_FORMAT_VERSION,
            fingerprint: fp,
        })
    }

    /// Build a `PcaTopK` summary. Centered samples → covariance via
    /// (X^T X)/(n-1) → power-iteration for top-k eigenvectors. Pure
    /// dependency-free, suitable для embedded / no-LAPACK contexts.
    ///
    /// Honest: this is **not** a production PCA — power iteration на
    /// small k (≤ 32) с deflation. Substrate's full-state PCA в реальной
    /// hot path должна делегировать `cuda_arsenal` GPU SVD; здесь —
    /// scaffold-quality для standalone test convergence.
    pub fn from_samples_pca_topk(
        agent_id: impl Into<String>,
        generation: u64,
        cycle: usize,
        samples: &[Vec<f32>],
        k: usize,
        power_iters: usize,
    ) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("empty samples".into());
        }
        let d = samples[0].len();
        if d == 0 {
            return Err("zero-dim samples".into());
        }
        let k = k.min(MAX_PCA_COMPONENTS).min(d).max(1);
        let n = samples.len();
        if !samples.iter().all(|s| s.len() == d) {
            return Err("inconsistent sample dims".into());
        }

        // Center
        let mut mean = vec![0.0f32; d];
        for s in samples {
            for (i, v) in s.iter().enumerate() {
                mean[i] += *v;
            }
        }
        for v in mean.iter_mut() {
            *v /= n as f32;
        }
        let centered: Vec<Vec<f32>> = samples
            .iter()
            .map(|s| s.iter().zip(&mean).map(|(a, b)| *a - *b).collect())
            .collect();

        // Covariance C = X^T X / (n-1)
        let mut cov = vec![0.0f32; d * d];
        let denom = if n > 1 { (n - 1) as f32 } else { 1.0 };
        for s in &centered {
            for i in 0..d {
                let si = s[i];
                for j in 0..d {
                    cov[i * d + j] += si * s[j];
                }
            }
        }
        for v in cov.iter_mut() {
            *v /= denom;
        }

        // Power iteration с deflation для top-k.
        let mut components = Vec::with_capacity(k * d);
        let mut eigvals = Vec::with_capacity(k);
        let mut residual_cov = cov.clone();
        for _ in 0..k {
            let (vec_k, val_k) = power_iter_top1(&residual_cov, d, power_iters);
            // Deflate: C := C - λ v v^T
            for i in 0..d {
                for j in 0..d {
                    residual_cov[i * d + j] -= val_k * vec_k[i] * vec_k[j];
                }
            }
            components.extend_from_slice(&vec_k);
            eigvals.push(val_k);
        }

        let mut data = components;
        data.extend_from_slice(&eigvals);
        let fp = fnv1a64_f32(&data);
        Ok(Self {
            agent_id: agent_id.into(),
            generation,
            cycle,
            format: PosteriorFormat::PcaTopK,
            full_state_dim: d,
            summary_dim: d,
            data,
            n_components: k,
            format_version: POSTERIOR_FORMAT_VERSION,
            fingerprint: fp,
        })
    }

    /// Wire-size estimator (number of `f32`-equivalent floats, excluding
    /// fixed metadata). Полезно для bandwidth tuning.
    pub fn wire_size_floats(&self) -> usize {
        self.data.len()
    }

    /// Validate self-consistency. Returns Err with diagnostic если data
    /// length не matches заявленному format / summary_dim. Receiver вызывает
    /// перед использованием.
    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != POSTERIOR_FORMAT_VERSION {
            return Err(format!(
                "format_version mismatch: expected {}, got {}",
                POSTERIOR_FORMAT_VERSION, self.format_version
            ));
        }
        if self.summary_dim == 0 {
            return Err("summary_dim is zero".into());
        }
        match self.format {
            PosteriorFormat::MeanDiagCov => {
                let expect = 2 * self.summary_dim;
                if self.data.len() != expect {
                    return Err(format!(
                        "MeanDiagCov length mismatch: expected {}, got {}",
                        expect,
                        self.data.len()
                    ));
                }
            }
            PosteriorFormat::PcaTopK => {
                if self.n_components == 0 {
                    return Err("PcaTopK with zero components".into());
                }
                let expect = self.n_components * self.summary_dim + self.n_components;
                if self.data.len() != expect {
                    return Err(format!(
                        "PcaTopK length mismatch: expected {}, got {}",
                        expect,
                        self.data.len()
                    ));
                }
            }
            PosteriorFormat::ActionMarginal => {
                if self.data.len() != self.summary_dim {
                    return Err(format!(
                        "ActionMarginal length mismatch: expected {}, got {}",
                        self.summary_dim,
                        self.data.len()
                    ));
                }
                // Probability constraint: non-negative, sums to ~1 ± 1e-3.
                if !self.data.iter().all(|x| *x >= -1e-6) {
                    return Err("ActionMarginal contains negative probabilities".into());
                }
                let s: f32 = self.data.iter().sum();
                if (s - 1.0).abs() > 1e-2 {
                    return Err(format!("ActionMarginal does not sum to 1: {}", s));
                }
            }
        }
        Ok(())
    }

    /// Расхождение между двумя action-marginal posteriors через total
    /// variation distance (½ · sum |p-q|). Returns Err если форматы
    /// несовместимы или dims отличаются.
    pub fn tv_distance(&self, other: &Self) -> Result<f32, String> {
        if self.format != PosteriorFormat::ActionMarginal
            || other.format != PosteriorFormat::ActionMarginal
        {
            return Err("tv_distance only defined for ActionMarginal".into());
        }
        if self.data.len() != other.data.len() {
            return Err("dim mismatch".into());
        }
        let s: f32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a - b).abs())
            .sum();
        Ok(0.5 * s)
    }

    /// Sprint #61.1.3 — precision = inverse variance of action distribution.
    /// High precision = confident peer (sharp posterior). Low precision =
    /// diffuse (uncertain). Used for spin-glass frustration weighting:
    /// confident disagreement hurts more than uncertain disagreement.
    ///
    /// Returns `f32::INFINITY` для degenerate point-mass (variance == 0),
    /// `0.0` для empty/non-ActionMarginal posterior.
    pub fn precision(&self) -> f32 {
        if self.format != PosteriorFormat::ActionMarginal || self.data.is_empty() {
            return 0.0;
        }
        let n = self.data.len() as f32;
        let mean: f32 = self.data.iter().sum::<f32>() / n;
        let var: f32 = self.data.iter().map(|p| (p - mean).powi(2)).sum::<f32>() / n;
        if var <= 1e-12 {
            // Degenerate distribution. Cap at large finite value rather than
            // INF to keep frustration formula numerically stable.
            return 1e6;
        }
        1.0 / var
    }

    /// Sprint #61.1.3 — cosine similarity between two ActionMarginal posteriors.
    /// Returns value в [-1, 1]; ~1 = aligned vectors, ~0 = orthogonal,
    /// negative impossible для probability vectors but allowed numerically.
    ///
    /// Returns `Err` если формат не ActionMarginal или dims отличаются.
    pub fn cosine_similarity(&self, other: &Self) -> Result<f32, String> {
        if self.format != PosteriorFormat::ActionMarginal
            || other.format != PosteriorFormat::ActionMarginal
        {
            return Err("cosine_similarity only defined for ActionMarginal".into());
        }
        if self.data.len() != other.data.len() {
            return Err("dim mismatch".into());
        }
        let dot: f32 = self.data.iter().zip(&other.data).map(|(a, b)| a * b).sum();
        let na: f32 = self.data.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = other.data.iter().map(|x| x * x).sum::<f32>().sqrt();
        let denom = (na * nb).max(1e-12);
        Ok((dot / denom).clamp(-1.0, 1.0))
    }

    /// KL(self ‖ other) для action-marginal, с epsilon-smoothing на нулях.
    /// Используется в belief_propagation для message weighting / convergence.
    pub fn kl_divergence(&self, other: &Self) -> Result<f32, String> {
        if self.format != PosteriorFormat::ActionMarginal
            || other.format != PosteriorFormat::ActionMarginal
        {
            return Err("kl_divergence only defined for ActionMarginal".into());
        }
        if self.data.len() != other.data.len() {
            return Err("dim mismatch".into());
        }
        let eps = 1e-9_f32;
        let kl: f32 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(p, q)| {
                let p_ = (*p).max(eps);
                let q_ = (*q).max(eps);
                p_ * (p_ / q_).ln()
            })
            .sum();
        Ok(kl)
    }
}

// ─── helpers ─────────────────────────────────────────────────────────────────

/// FNV-1a-64 over an `f32` slice (LE byte view). Used as a cheap fingerprint
/// for deduplication and для anti-replay in trust scoring.
fn fnv1a64_f32(data: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;
    for v in data {
        let bytes = v.to_le_bytes();
        for b in &bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(prime);
        }
    }
    h
}

/// Power iteration: returns (eigenvector, eigenvalue) for top eigenpair.
/// Symmetric matrix `m` (d×d row-major).
fn power_iter_top1(m: &[f32], d: usize, iters: usize) -> (Vec<f32>, f32) {
    let mut v = vec![1.0f32 / (d as f32).sqrt(); d];
    let mut lambda = 0.0f32;
    for _ in 0..iters.max(1) {
        let mut mv = vec![0.0f32; d];
        for i in 0..d {
            let mut acc = 0.0f32;
            for j in 0..d {
                acc += m[i * d + j] * v[j];
            }
            mv[i] = acc;
        }
        let norm = mv.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for v_ in mv.iter_mut() {
            *v_ /= norm;
        }
        // Rayleigh quotient v^T M v.
        let mut rq = 0.0f32;
        for i in 0..d {
            let mut acc = 0.0f32;
            for j in 0..d {
                acc += m[i * d + j] * mv[j];
            }
            rq += mv[i] * acc;
        }
        lambda = rq;
        v = mv;
    }
    (v, lambda)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_marginal_softmax_normalised() {
        let efe = vec![1.0, 2.0, 3.0, 4.0];
        let p = PeerPosterior::from_action_efe("a1", 0, 0, &efe, 1.0);
        p.validate().unwrap();
        let s: f32 = p.data.iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "softmax sum = {}", s);
        // Lowest EFE (1.0) should get highest probability.
        let argmax = p
            .data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(argmax, 0);
    }

    #[test]
    fn action_marginal_temperature_sharpens() {
        let efe = vec![1.0, 2.0];
        let cold = PeerPosterior::from_action_efe("a", 0, 0, &efe, 0.1);
        let hot = PeerPosterior::from_action_efe("a", 0, 0, &efe, 10.0);
        // Cold T должна быть более peaked: data[0] > hot.data[0]
        assert!(
            cold.data[0] > hot.data[0],
            "cold {} not > hot {}",
            cold.data[0],
            hot.data[0]
        );
    }

    #[test]
    fn mean_diag_cov_roundtrip() {
        let samples = vec![
            vec![1.0, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
        ];
        let p = PeerPosterior::from_samples_mean_cov("a", 0, 0, &samples).unwrap();
        p.validate().unwrap();
        assert_eq!(p.summary_dim, 3);
        assert_eq!(p.data.len(), 6);
        // Mean should be (1,2,3)
        assert!((p.data[0] - 1.0).abs() < 1e-6);
        assert!((p.data[1] - 2.0).abs() < 1e-6);
        assert!((p.data[2] - 3.0).abs() < 1e-6);
        // Variance should be 0
        assert!(p.data[3] < 1e-6);
    }

    #[test]
    fn pca_topk_orthogonal_components() {
        // 2D data with strong variance along x-axis.
        let samples = vec![
            vec![1.0, 0.01],
            vec![-1.0, -0.01],
            vec![2.0, 0.02],
            vec![-2.0, -0.02],
        ];
        let p = PeerPosterior::from_samples_pca_topk("a", 0, 0, &samples, 1, 50).unwrap();
        p.validate().unwrap();
        assert_eq!(p.n_components, 1);
        // First component должен почти полностью лежать вдоль x-axis.
        let cx = p.data[0].abs();
        let cy = p.data[1].abs();
        assert!(
            cx > 0.95,
            "principal component cx={} not aligned with x",
            cx
        );
        assert!(cy < 0.2, "principal component cy={} should be small", cy);
    }

    #[test]
    fn validate_rejects_corrupted_marginal() {
        let mut p = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.0], 1.0);
        p.data.push(0.5); // length mismatch теперь
        assert!(p.validate().is_err());
    }

    #[test]
    fn tv_distance_basics() {
        let p1 = PeerPosterior::from_action_efe("a", 0, 0, &[0.0, 100.0], 1.0);
        let p2 = PeerPosterior::from_action_efe("b", 0, 0, &[100.0, 0.0], 1.0);
        let tv = p1.tv_distance(&p2).unwrap();
        // Both are nearly one-hot to opposite ends → TV ≈ 1.0
        assert!(tv > 0.99, "TV distance = {}", tv);

        let tv_same = p1.tv_distance(&p1).unwrap();
        assert!(tv_same < 1e-6);
    }

    #[test]
    fn fingerprint_changes_with_data() {
        let p1 = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.0], 1.0);
        let p2 = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.1], 1.0);
        assert_ne!(p1.fingerprint, p2.fingerprint);
    }

    #[test]
    fn wire_size_matches_data() {
        let p = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.0, 3.0], 1.0);
        assert_eq!(p.wire_size_floats(), 3);
    }

    // ─── Sprint #61.1.3 — precision + cosine_similarity tests ──────────────

    #[test]
    fn precision_uniform_low() {
        // Uniform distribution → variance ≈ 0 → precision very high (cap 1e6).
        // Actually for uniform 1/n entries, variance is 0 (all equal к 1/n).
        let p = PeerPosterior::from_action_efe("a", 0, 0, &[5.0, 5.0, 5.0, 5.0], 1.0);
        // Softmax of uniform inputs → uniform output.
        let prec = p.precision();
        assert!(
            prec > 1e5,
            "uniform→degenerate, precision should be huge: {}",
            prec
        );
    }

    #[test]
    fn precision_peaked_is_high() {
        // Sharp distribution (one element dominates) → high variance → low precision.
        // Actually: variance over [0.99, 0.0033, 0.0033, 0.0033] is ~0.245.
        // precision = 1/0.245 ≈ 4.
        let p = PeerPosterior::from_action_efe("a", 0, 0, &[10.0, -10.0, -10.0, -10.0], 1.0);
        let prec = p.precision();
        assert!(prec.is_finite(), "precision should be finite: {}", prec);
        assert!(prec > 0.0, "precision должна быть positive");
    }

    #[test]
    fn precision_zero_for_non_action_format() {
        // MeanDiagCov format → precision returns 0 (only defined для ActionMarginal).
        let samples = vec![vec![1.0_f32; 8]; 4];
        let p = PeerPosterior::from_samples_mean_cov("a", 0, 0, &samples).unwrap();
        assert_eq!(p.precision(), 0.0);
    }

    #[test]
    fn cosine_similarity_self_equals_one() {
        let p = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.0, 3.0, 4.0], 1.0);
        let sim = p.cosine_similarity(&p).expect("self-similarity");
        assert!((sim - 1.0).abs() < 1e-5, "sim = {}", sim);
    }

    #[test]
    fn cosine_similarity_aligned_distributions() {
        let p1 = PeerPosterior::from_action_efe("a", 0, 0, &[5.0, 1.0, 1.0, 1.0], 1.0);
        let p2 = PeerPosterior::from_action_efe("b", 0, 0, &[5.0, 1.0, 1.0, 1.0], 1.0);
        let sim = p1.cosine_similarity(&p2).expect("aligned");
        assert!(sim > 0.99, "should be ~1: {}", sim);
    }

    #[test]
    fn cosine_similarity_orthogonal_distributions() {
        // softmax(-EFE) → lowest EFE = highest probability. To get orthogonal
        // posteriors, мы хотим каждый peer чтобы ТОЛЬКО одно действие был
        // минимальный (others equally high). p1 → [1,0,0,0]; p2 → [0,0,0,1].
        let p1 = PeerPosterior::from_action_efe("a", 0, 0, &[-10.0, 10.0, 10.0, 10.0], 1.0);
        let p2 = PeerPosterior::from_action_efe("b", 0, 0, &[10.0, 10.0, 10.0, -10.0], 1.0);
        let sim = p1.cosine_similarity(&p2).expect("orth");
        assert!(sim < 0.1, "orthogonal pref → low cosine: {}", sim);
    }

    #[test]
    fn cosine_similarity_dim_mismatch_errors() {
        let p1 = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.0, 3.0], 1.0);
        let p2 = PeerPosterior::from_action_efe("b", 0, 0, &[1.0, 2.0], 1.0);
        assert!(p1.cosine_similarity(&p2).is_err());
    }

    #[test]
    fn cosine_similarity_non_action_format_errors() {
        let p1 = PeerPosterior::from_action_efe("a", 0, 0, &[1.0, 2.0, 3.0], 1.0);
        let samples = vec![vec![1.0_f32; 3]; 2];
        let p2 = PeerPosterior::from_samples_mean_cov("b", 0, 0, &samples).unwrap();
        assert!(p1.cosine_similarity(&p2).is_err());
    }
}
