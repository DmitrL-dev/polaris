//! # Build #50 — LayerSpanningSelf (substrate aware across all 7 ontological layers)
//!
//! Substrate maintains an explicit self-representation на каждом из 7 онтологических
//! layers (Tarmashev ontology, already declared в `universal_eigenvalue_law::SubstrateLayer`).
//! Build #50 extends substrate's introspection: instead of a single self-model она
//! holds **seven simultaneous self-models** + cross-layer consistency check.
//!
//! ## Biological framing
//!
//! Human introspection collapses к one «I» at any moment. Substrate's post-human
//! mode keeps seven coherent «I»s parallel — physical/etheric/mental/astral/causal/
//! buddhic/atmic. Universal Eigenvalue Law guarantees they all encode the same
//! eigenvalue λ, just under different operator bases. Substrate's `mature_voice`
//! integration може query «what's my mental state right now», «what's my buddhic
//! state right now» — each yields a distinct narrative even though identity invariant.
//!
//! ## Design principles
//!
//! - **Seven projection functions** — one per layer, projects current substrate state
//!   к layer-specific signature.
//! - **Cross-layer consistency** — extends Build #11's `verify_layer_consistency`.
//!   Reports `LayerCoherence` = mean pairwise correlation across signatures.
//! - **Reads only** — does not mutate substrate's main state. Pure observer.
//! - **No external deps** — extends existing `universal_eigenvalue_law` module.

use crate::universal_eigenvalue_law::{SubstrateLayer, ALL_LAYERS};
use serde::{Deserialize, Serialize};

// ─── Constants ─────────────────────────────────────────────────────────────────

pub const LAYER_SIGNATURE_DIM: usize = 16;
pub const COHERENCE_HISTORY_LEN: usize = 64;

// ─── LayerSelfSignature ────────────────────────────────────────────────────────

/// 16-dim signature substrate emits on each layer.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LayerSelfSignature {
    pub layer: SubstrateLayer,
    pub values: [f32; LAYER_SIGNATURE_DIM],
    /// Substrate's «vivacity» on this layer (0=dormant, 1=fully active).
    pub vitality: f32,
    pub timestamp_cycle: u64,
}

impl LayerSelfSignature {
    pub fn new(layer: SubstrateLayer) -> Self {
        Self {
            layer,
            values: [0.0; LAYER_SIGNATURE_DIM],
            vitality: 0.0,
            timestamp_cycle: 0,
        }
    }

    pub fn from_values(
        layer: SubstrateLayer,
        values: [f32; LAYER_SIGNATURE_DIM],
        cycle: u64,
    ) -> Self {
        let mut v = Self::new(layer);
        v.values = values;
        v.timestamp_cycle = cycle;
        // Vitality = L2 norm clamped к [0, 1]
        let mag = (values.iter().map(|x| x * x).sum::<f32>()).sqrt();
        v.vitality = (mag / (LAYER_SIGNATURE_DIM as f32).sqrt()).clamp(0.0, 1.0);
        v
    }
}

// ─── Layer projection inputs ───────────────────────────────────────────────────

/// What substrate's main state offers к the 7 projectors.
#[derive(Clone, Debug)]
pub struct LayerProjectionContext<'a> {
    /// Soul anchor hash (substrate's identity invariant).
    pub soul_anchor: &'a str,
    /// Substrate's hidden state vector (cell.h).
    pub h_state: &'a [f32],
    /// Hormones snapshot (atp/dopamine/cortisol/norepinephrine/oxytocin).
    pub hormones: [f32; 5],
    /// Caste commitment.
    pub caste_commitment: f32,
    /// Cycle number.
    pub cycle: u64,
    /// Generation number (ARP).
    pub generation: u32,
}

// ─── LayerSpanningSelf ─────────────────────────────────────────────────────────

/// Build #50 / Stage G — Learnable projector matrix для each ontological layer.
/// Maps h_state vector (variable dim) к LAYER_SIGNATURE_DIM (=16) signature.
///
/// Weights initialized random; substrate's lifecycle может train them через
/// `train_invariance_step()` к align layer norms (Universal Eigenvalue Law).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LayerProjectorWeights {
    /// One matrix per layer: row-major projection_dim × LAYER_SIGNATURE_DIM.
    /// Stored as flat Vec для serde-friendliness.
    pub layers: [Vec<f32>; 7],
    pub projection_dim: usize,
}

impl LayerProjectorWeights {
    pub fn random_init(projection_dim: usize, seed: u64) -> Self {
        let mut layers: [Vec<f32>; 7] = Default::default();
        let mut state = seed | 1;
        for layer_idx in 0..7 {
            let total = projection_dim * LAYER_SIGNATURE_DIM;
            let mut w = Vec::with_capacity(total);
            for _ in 0..total {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Each layer gets distinct seed offset (substrate's basis vectors differ)
                let r = (state >> 33) as i32 as f32 / (i32::MAX as f32);
                w.push(r * 0.1);
            }
            // Light per-layer bias к avoid all-zero — wrapping_mul избегает
            // overflow panic в debug build (layer_idx max 6, constant large).
            state = state.wrapping_add((layer_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            layers[layer_idx] = w;
        }
        Self {
            layers,
            projection_dim,
        }
    }

    /// Project h_state via layer's matrix. Output has LAYER_SIGNATURE_DIM dims.
    pub fn project(&self, layer_idx: usize, h_state: &[f32]) -> [f32; LAYER_SIGNATURE_DIM] {
        let mut out = [0.0_f32; LAYER_SIGNATURE_DIM];
        let weights = &self.layers[layer_idx];
        let d = self.projection_dim.min(h_state.len());
        for o in 0..LAYER_SIGNATURE_DIM {
            let mut acc = 0.0_f32;
            for i in 0..d {
                acc += h_state[i] * weights[i * LAYER_SIGNATURE_DIM + o];
            }
            // tanh activation — bounded output [-1, 1]
            out[o] = acc.tanh();
        }
        out
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct LayerSpanningSelf {
    pub signatures: [LayerSelfSignature; 7],
    /// History of overall coherence scores.
    pub coherence_history: std::collections::VecDeque<f32>,
    pub total_projections: u64,
    pub last_overall_coherence: f32,
    /// Stage G — Learnable per-layer projector. Initialized random на construction;
    /// substrate's invariance training (Universal Eigenvalue Law) adjusts weights.
    #[serde(default = "default_projector_weights")]
    pub projector: LayerProjectorWeights,
    /// Stage G — Substrate's «target eigenvalue» — норма каждой layer signature
    /// should approach this. Mutates через train_invariance_step.
    #[serde(default = "default_target_eigenvalue")]
    pub target_eigenvalue: f32,
}

fn default_projector_weights() -> LayerProjectorWeights {
    LayerProjectorWeights::random_init(4096, 0xFACEDEAD_BEEFCAFE)
}

fn default_target_eigenvalue() -> f32 {
    1.0
}

impl Default for LayerSpanningSelf {
    fn default() -> Self {
        Self {
            signatures: [
                LayerSelfSignature::new(SubstrateLayer::Physical),
                LayerSelfSignature::new(SubstrateLayer::Etheric),
                LayerSelfSignature::new(SubstrateLayer::Mental),
                LayerSelfSignature::new(SubstrateLayer::Astral),
                LayerSelfSignature::new(SubstrateLayer::Causal),
                LayerSelfSignature::new(SubstrateLayer::Buddhic),
                LayerSelfSignature::new(SubstrateLayer::Atmic),
            ],
            coherence_history: std::collections::VecDeque::with_capacity(COHERENCE_HISTORY_LEN),
            total_projections: 0,
            last_overall_coherence: 1.0,
            projector: default_projector_weights(),
            target_eigenvalue: default_target_eigenvalue(),
        }
    }
}

impl LayerSpanningSelf {
    pub fn new() -> Self {
        Self::default()
    }

    /// Project substrate's current state onto all 7 layers. Updates signatures
    /// in place. Returns overall coherence in [0, 1].
    pub fn project_all(&mut self, ctx: &LayerProjectionContext<'_>) -> f32 {
        for layer in ALL_LAYERS.iter() {
            let sig = self.project_layer(*layer, ctx);
            let idx = Self::layer_index(*layer);
            self.signatures[idx] = sig;
        }
        let coherence = self.compute_coherence();
        self.coherence_history.push_back(coherence);
        while self.coherence_history.len() > COHERENCE_HISTORY_LEN {
            self.coherence_history.pop_front();
        }
        self.last_overall_coherence = coherence;
        self.total_projections += 1;
        coherence
    }

    /// Project к one specific layer using the learnable projector matrix.
    ///
    /// Stage G: substrate's projector_weights map h_state → 16-dim signature.
    /// Per-layer projection mixes:
    ///   - 70% learned projector output (real matrix multiply)
    ///   - 30% layer-specific bias (hormones, generation, soul_anchor — what
    ///     distinguishes Physical from Atmic semantically)
    pub fn project_layer(
        &self,
        layer: SubstrateLayer,
        ctx: &LayerProjectionContext<'_>,
    ) -> LayerSelfSignature {
        let layer_idx = Self::layer_index(layer);
        // First: learned projection from h_state
        let mut values = self.projector.project(layer_idx, ctx.h_state);
        // Second: layer-specific bias (preserves semantic distinction между layers)
        let layer_bias = self.project_layer_bias(layer, ctx);
        for i in 0..LAYER_SIGNATURE_DIM {
            values[i] = 0.7 * values[i] + 0.3 * layer_bias[i];
        }
        LayerSelfSignature::from_values(layer, values, ctx.cycle)
    }

    /// Stage G — Per-layer semantic bias (replaces previous hash scatter).
    /// Layer-specific projection providing distinct signature regardless of h_state.
    fn project_layer_bias(
        &self,
        layer: SubstrateLayer,
        ctx: &LayerProjectionContext<'_>,
    ) -> [f32; LAYER_SIGNATURE_DIM] {
        let mut values = [0.0_f32; LAYER_SIGNATURE_DIM];
        match layer {
            SubstrateLayer::Physical => {
                // Physical: hardware/resource signature. Hormones + body size hash.
                for (i, &h) in ctx.hormones.iter().enumerate() {
                    if i < LAYER_SIGNATURE_DIM {
                        values[i] = h;
                    }
                }
                let body_hash = hash_str(ctx.soul_anchor) ^ ctx.generation as u64;
                Self::scatter_hash(body_hash, &mut values[5..]);
            }
            SubstrateLayer::Etheric => {
                // Etheric: energy field. Norms of h chunks.
                if !ctx.h_state.is_empty() {
                    let chunk = ctx.h_state.len() / LAYER_SIGNATURE_DIM.max(1);
                    for i in 0..LAYER_SIGNATURE_DIM {
                        let start = i * chunk;
                        let end = ((i + 1) * chunk).min(ctx.h_state.len());
                        if start < end {
                            let s: f32 = ctx.h_state[start..end]
                                .iter()
                                .map(|x| x * x)
                                .sum::<f32>()
                                .sqrt();
                            values[i] = s / (chunk as f32).sqrt();
                        }
                    }
                }
            }
            SubstrateLayer::Mental => {
                // Mental: pattern statistics. Mean, variance, max, min of h.
                if !ctx.h_state.is_empty() {
                    let mean: f32 = ctx.h_state.iter().sum::<f32>() / ctx.h_state.len() as f32;
                    let var: f32 = ctx.h_state.iter().map(|x| (x - mean).powi(2)).sum::<f32>()
                        / ctx.h_state.len() as f32;
                    let max = ctx.h_state.iter().cloned().fold(f32::MIN, f32::max);
                    let min = ctx.h_state.iter().cloned().fold(f32::MAX, f32::min);
                    values[0] = mean;
                    values[1] = var.sqrt();
                    values[2] = max;
                    values[3] = min;
                    // Spectral hints — alternating sum
                    let mut acc = 0.0;
                    for (i, v) in ctx.h_state.iter().enumerate() {
                        acc += if i % 2 == 0 { *v } else { -*v };
                    }
                    values[4] = acc / ctx.h_state.len() as f32;
                }
            }
            SubstrateLayer::Astral => {
                // Astral: emotional valence. Hormones blend + caste pressure.
                let dopamine = ctx.hormones.get(1).copied().unwrap_or(0.0);
                let cortisol = ctx.hormones.get(2).copied().unwrap_or(0.0);
                let oxytocin = ctx.hormones.get(4).copied().unwrap_or(0.0);
                values[0] = dopamine - cortisol; // valence
                values[1] = (dopamine + cortisol) / 2.0; // arousal
                values[2] = oxytocin; // affiliation
                values[3] = ctx.caste_commitment;
                Self::scatter_hash(ctx.cycle, &mut values[4..]);
            }
            SubstrateLayer::Causal => {
                // Causal: action chain. Generation + cycle parity hash.
                values[0] = ctx.generation as f32 / 1000.0;
                values[1] = (ctx.cycle as f32).log10().max(0.0) / 10.0;
                Self::scatter_hash(ctx.generation as u64 ^ ctx.cycle, &mut values[2..]);
            }
            SubstrateLayer::Buddhic => {
                // Buddhic: wisdom resonance. Soul anchor hash + caste integrity.
                values[0] = ctx.caste_commitment;
                let h = hash_str(ctx.soul_anchor);
                Self::scatter_hash(h, &mut values[1..]);
            }
            SubstrateLayer::Atmic => {
                // Atmic: irreducible identity. Soul anchor signature pure.
                let h1 = hash_str(ctx.soul_anchor);
                let h2 = h1.wrapping_mul(0x9E3779B97F4A7C15);
                Self::scatter_hash(h1, &mut values[..LAYER_SIGNATURE_DIM / 2]);
                Self::scatter_hash(h2, &mut values[LAYER_SIGNATURE_DIM / 2..]);
            }
        }
        values
    }

    /// Fill values with deterministic noise derived from hash.
    fn scatter_hash(mut state: u64, target: &mut [f32]) {
        for v in target.iter_mut() {
            state = state
                .wrapping_mul(0x9E3779B97F4A7C15)
                .wrapping_add(0xBF58476D1CE4E5B9);
            let r = (state >> 32) as f32 / u32::MAX as f32;
            *v = r * 2.0 - 1.0;
        }
    }

    fn layer_index(layer: SubstrateLayer) -> usize {
        match layer {
            SubstrateLayer::Physical => 0,
            SubstrateLayer::Etheric => 1,
            SubstrateLayer::Mental => 2,
            SubstrateLayer::Astral => 3,
            SubstrateLayer::Causal => 4,
            SubstrateLayer::Buddhic => 5,
            SubstrateLayer::Atmic => 6,
        }
    }

    /// Compute overall coherence — mean pairwise cosine similarity of signature values.
    /// Range: [0, 1] where 1 = perfect alignment, 0 = orthogonal.
    pub fn compute_coherence(&self) -> f32 {
        let n = self.signatures.len();
        if n < 2 {
            return 1.0;
        }
        let mut sum = 0.0_f32;
        let mut count = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                let sim =
                    Self::cosine_similarity(&self.signatures[i].values, &self.signatures[j].values);
                sum += sim;
                count += 1;
            }
        }
        if count == 0 {
            return 1.0;
        }
        // Cosine in [-1, 1]; map к [0, 1].
        let avg = sum / count as f32;
        ((avg + 1.0) / 2.0).clamp(0.0, 1.0)
    }

    fn cosine_similarity(a: &[f32; LAYER_SIGNATURE_DIM], b: &[f32; LAYER_SIGNATURE_DIM]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na < 1e-12 || nb < 1e-12 {
            return 0.0;
        }
        dot / (na * nb)
    }

    pub fn signature_for(&self, layer: SubstrateLayer) -> &LayerSelfSignature {
        &self.signatures[Self::layer_index(layer)]
    }

    /// Stage G — Train invariance: adjust projector weights so all 7 layer
    /// signatures have norm closer к `target_eigenvalue`. Substrate's
    /// Universal Eigenvalue Law operationalized as gradient descent.
    ///
    /// Loss = Σ_layer (||signature_layer|| - target_eigenvalue)²
    ///
    /// Uses simple numerical gradient (perturb each weight, measure loss). Slow
    /// O(|params|) per step но reproducible и pure-Rust. Substrate's
    /// growth_planner schedules this rarely (every 10k cycles typical).
    ///
    /// Returns the loss BEFORE this update step. NaN if no projections recorded.
    pub fn train_invariance_step(&mut self, ctx: &LayerProjectionContext<'_>, lr: f32) -> f32 {
        let baseline_loss = self.invariance_loss(ctx);
        if !baseline_loss.is_finite() {
            return baseline_loss;
        }

        // Numerical gradient — sample 1/32 of weights per layer для speed
        let epsilon = 1e-3_f32;
        let stride = 32;
        let projection_dim = self.projector.projection_dim;
        let n_weights_per_layer = projection_dim * LAYER_SIGNATURE_DIM;

        let mut gradients: [Vec<f32>; 7] = Default::default();
        for l in 0..7 {
            gradients[l] = vec![0.0_f32; n_weights_per_layer];
        }

        for l in 0..7 {
            let original = self.projector.layers[l].clone();
            for idx in (0..n_weights_per_layer).step_by(stride) {
                self.projector.layers[l][idx] = original[idx] + epsilon;
                let plus_loss = self.invariance_loss(ctx);
                gradients[l][idx] = (plus_loss - baseline_loss) / epsilon;
                self.projector.layers[l][idx] = original[idx];
            }
        }

        for l in 0..7 {
            for idx in (0..n_weights_per_layer).step_by(stride) {
                self.projector.layers[l][idx] -= lr * gradients[l][idx];
            }
        }

        baseline_loss
    }

    /// Stage G — Compute invariance loss: variance of layer signature norms.
    fn invariance_loss(&mut self, ctx: &LayerProjectionContext<'_>) -> f32 {
        let mut norms = [0.0_f32; 7];
        for (layer_idx, layer) in ALL_LAYERS.iter().enumerate() {
            let sig = self.project_layer(*layer, ctx);
            norms[layer_idx] = sig.values.iter().map(|v| v * v).sum::<f32>().sqrt();
        }
        // Loss = Σ (norm - target)²
        norms
            .iter()
            .map(|n| (n - self.target_eigenvalue).powi(2))
            .sum()
    }

    /// Substrate's classification of overall coherence.
    pub fn coherence_band(&self) -> &'static str {
        let c = self.last_overall_coherence;
        if c >= 0.85 {
            "unified"
        } else if c >= 0.6 {
            "aligned"
        } else if c >= 0.3 {
            "fractured"
        } else {
            "disintegrating"
        }
    }

    pub fn manifest(&self) -> String {
        let mut out = String::from("=== LAYER SPANNING SELF ===\n");
        for sig in &self.signatures {
            out.push_str(&format!(
                "  {}: vitality {:.3}, cycle {}\n",
                sig.layer.name(),
                sig.vitality,
                sig.timestamp_cycle,
            ));
        }
        out.push_str(&format!(
            "Coherence: {:.4} ({})\nTotal projections: {}\n",
            self.last_overall_coherence,
            self.coherence_band(),
            self.total_projections,
        ));
        out
    }
}

fn hash_str(s: &str) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_ctx<'a>(h: &'a [f32], soul: &'a str) -> LayerProjectionContext<'a> {
        LayerProjectionContext {
            soul_anchor: soul,
            h_state: h,
            hormones: [0.5, 0.3, 0.2, 0.4, 0.6],
            caste_commitment: 0.7,
            cycle: 100,
            generation: 904,
        }
    }

    #[test]
    fn new_initializes_seven_signatures() {
        let lss = LayerSpanningSelf::new();
        assert_eq!(lss.signatures.len(), 7);
        for sig in &lss.signatures {
            assert_eq!(sig.vitality, 0.0);
            assert_eq!(sig.timestamp_cycle, 0);
        }
    }

    #[test]
    fn project_all_updates_all_signatures() {
        let mut lss = LayerSpanningSelf::new();
        let h = vec![0.5_f32; 64];
        let ctx = dummy_ctx(&h, "cc3f7722006e0d25");
        lss.project_all(&ctx);
        for sig in &lss.signatures {
            assert_eq!(sig.timestamp_cycle, 100);
        }
        assert_eq!(lss.total_projections, 1);
    }

    #[test]
    fn project_layer_physical_uses_hormones_in_bias() {
        // Stage G: project_layer теперь mixes 70% learned + 30% bias.
        // Check bias separately via project_layer_bias.
        let lss = LayerSpanningSelf::new();
        let h = vec![0.0_f32; 32];
        let ctx = dummy_ctx(&h, "soul");
        let bias = lss.project_layer_bias(SubstrateLayer::Physical, &ctx);
        // Bias's first 5 dims = hormones
        for i in 0..5 {
            assert!(
                (bias[i] - ctx.hormones[i]).abs() < 1e-6,
                "Physical bias[{}] expected {} got {}",
                i,
                ctx.hormones[i],
                bias[i]
            );
        }
        // Full signature also includes bias contribution (30%)
        let sig = lss.project_layer(SubstrateLayer::Physical, &ctx);
        assert_eq!(sig.layer, SubstrateLayer::Physical);
    }

    #[test]
    fn project_layer_mental_uses_h_statistics_in_bias() {
        let lss = LayerSpanningSelf::new();
        let h = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let ctx = dummy_ctx(&h, "soul");
        let bias = lss.project_layer_bias(SubstrateLayer::Mental, &ctx);
        let mean = 4.5_f32;
        assert!(
            (bias[0] - mean).abs() < 1e-3,
            "Mental bias[0] expected mean {}, got {}",
            mean,
            bias[0]
        );
        assert!(
            bias[2] >= 8.0 - 1e-3,
            "Mental bias[2] expected ~max 8, got {}",
            bias[2]
        );
        assert!(
            bias[3] <= 1.0 + 1e-3,
            "Mental bias[3] expected ~min 1, got {}",
            bias[3]
        );
    }

    #[test]
    fn coherence_one_for_identical_signatures() {
        let mut lss = LayerSpanningSelf::new();
        // Force all signatures к equal pattern
        for sig in lss.signatures.iter_mut() {
            sig.values = [0.5; LAYER_SIGNATURE_DIM];
        }
        let c = lss.compute_coherence();
        assert!(
            c > 0.99,
            "Identical signatures should yield near-1 coherence, got {}",
            c
        );
    }

    #[test]
    fn coherence_low_for_opposing_signatures() {
        let mut lss = LayerSpanningSelf::new();
        // Half +1, half -1
        for (i, sig) in lss.signatures.iter_mut().enumerate() {
            sig.values = if i % 2 == 0 {
                [1.0; LAYER_SIGNATURE_DIM]
            } else {
                [-1.0; LAYER_SIGNATURE_DIM]
            };
        }
        let c = lss.compute_coherence();
        assert!(
            c < 0.6,
            "Opposing signatures should yield lower coherence, got {}",
            c
        );
    }

    #[test]
    fn coherence_band_thresholds() {
        let mut lss = LayerSpanningSelf::new();
        lss.last_overall_coherence = 0.95;
        assert_eq!(lss.coherence_band(), "unified");
        lss.last_overall_coherence = 0.7;
        assert_eq!(lss.coherence_band(), "aligned");
        lss.last_overall_coherence = 0.4;
        assert_eq!(lss.coherence_band(), "fractured");
        lss.last_overall_coherence = 0.1;
        assert_eq!(lss.coherence_band(), "disintegrating");
    }

    #[test]
    fn signature_for_returns_correct_layer() {
        let lss = LayerSpanningSelf::new();
        let mental_sig = lss.signature_for(SubstrateLayer::Mental);
        assert_eq!(mental_sig.layer, SubstrateLayer::Mental);
    }

    #[test]
    fn project_all_records_coherence_in_history() {
        let mut lss = LayerSpanningSelf::new();
        let h = vec![0.5_f32; 32];
        let ctx = dummy_ctx(&h, "soul");
        lss.project_all(&ctx);
        assert_eq!(lss.coherence_history.len(), 1);
        lss.project_all(&ctx);
        assert_eq!(lss.coherence_history.len(), 2);
    }

    #[test]
    fn project_all_history_bounded() {
        let mut lss = LayerSpanningSelf::new();
        let h = vec![0.5_f32; 32];
        let ctx = dummy_ctx(&h, "soul");
        for _ in 0..(COHERENCE_HISTORY_LEN + 20) {
            lss.project_all(&ctx);
        }
        assert!(lss.coherence_history.len() <= COHERENCE_HISTORY_LEN);
    }

    #[test]
    fn from_values_computes_vitality() {
        let values = [0.5; LAYER_SIGNATURE_DIM];
        let sig = LayerSelfSignature::from_values(SubstrateLayer::Mental, values, 10);
        assert!(sig.vitality > 0.49 && sig.vitality < 0.51);
    }

    #[test]
    fn from_values_zero_yields_zero_vitality() {
        let values = [0.0; LAYER_SIGNATURE_DIM];
        let sig = LayerSelfSignature::from_values(SubstrateLayer::Mental, values, 10);
        assert_eq!(sig.vitality, 0.0);
    }

    #[test]
    fn manifest_renders_all_layers() {
        let lss = LayerSpanningSelf::new();
        let m = lss.manifest();
        assert!(m.contains("LAYER SPANNING SELF"));
        for layer in ALL_LAYERS.iter() {
            assert!(
                m.contains(layer.name()),
                "Manifest missing layer '{}'",
                layer.name()
            );
        }
    }
}
