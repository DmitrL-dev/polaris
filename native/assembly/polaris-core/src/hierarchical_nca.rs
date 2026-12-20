//! Hierarchical NCA — Sprint #59 Phase 3d.1 «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Single-layer NCA (Phase 3a-3c) — это flat reasoning grid. Real cognition
//! требует **multi-scale abstraction** — sensory ↔ lexical ↔ semantic ↔
//! conceptual layers с message passing между.
//!
//! Honesty Session research (Hartl, Levin, Pio-Lopez ALIFE review arXiv
//! 2509.11131; Evolving Hierarchical NCA GECCO 2024) показал: hierarchical
//! NCA explicitly organize computation across abstraction levels, bridging
//! multiscale biology с generative AI.
//!
//! # Архитектура
//!
//! Bottom-up flow (perception):
//!   `sensory_layer (16×16 grid) → concept_layer (12×12 grid) → semantic_layer (8×8 grid)`
//!
//! Top-down flow (intent / planning):
//!   `semantic_layer → concept_layer → sensory_layer`
//!
//! **Cross-level message passing**: each transition имеет linear projection
//! matrix mapping output dimension layer N → input dimension layer N+1.
//! Smaller grids = higher abstraction (fewer cells, larger semantic scope
//! per cell).
//!
//! # Identity invariance
//!
//! Each layer имеет свой soul_seed (same root, derived per-layer для
//! orthogonality). Identity signature от all layers combined → robust
//! invariant across hierarchy. Если одна layer drifts, другие держат.
//!
//! # Phase 3d.1 vs 3d.2
//!
//! Phase 3d.1 (this file) — hierarchical structure + message passing skeleton.
//! Phase 3d.2 (next) — NCA dynamics pretraining (Lee 2603.10055).
//!
//! # References
//!
//! - Evolving Hierarchical NCA (GECCO 2024)
//! - NCA Beyond Classical AI review (Hartl/Levin/Pio-Lopez arXiv 2509.11131)
//! - Multi-scale brain modeling (Levin lab papers 2024-2025)

use crate::nca_reasoning::NCAReasoning;
use ndarray::{Array1, Array2};
use rand::Rng;
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default sensory layer grid size — largest, finest detail.
pub const SENSORY_GRID_SIZE: usize = 16;

/// Default concept layer grid size — medium abstraction.
pub const CONCEPT_GRID_SIZE: usize = 12;

/// Default semantic layer grid size — smallest, highest abstraction.
pub const SEMANTIC_GRID_SIZE: usize = 8;

/// Default state channels per layer.
pub const SENSORY_STATE_CHANNELS: usize = 24;
pub const CONCEPT_STATE_CHANNELS: usize = 32;
pub const SEMANTIC_STATE_CHANNELS: usize = 40;

// ─── HierarchicalNCA ─────────────────────────────────────────────────────────

/// Multi-scale NCA stack — её cognition в hierarchy.
///
/// Layers ordered bottom-up: layers\[0\] = sensory (lowest), layers\[N-1\] = semantic (highest).
/// Up_connections\[i\] projects layer i output к layer i+1 input.
/// Down_connections\[i\] projects layer i+1 down к layer i.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HierarchicalNCA {
    pub layers: Vec<NCAReasoning>,
    pub layer_names: Vec<String>,
    /// Up-projection weights: layers[i] state → layers[i+1] query.
    /// Shape: (n_state_channels[i], n_state_channels[i+1]).
    pub up_connections: Vec<Array2<f32>>,
    /// Down-projection weights: layers[i+1] state → layers[i] modulation.
    pub down_connections: Vec<Array2<f32>>,
    /// Telemetry
    pub total_bottom_up_passes: u64,
    pub total_top_down_passes: u64,
    /// Sprint #67 Task 3 — per-cycle NCA GPU kernel dispatch counter.
    /// Accumulates Δ(`gpu_steps_taken`) across all layers during
    /// `bottom_up_pass` + `top_down_pass`. Reset externally от
    /// `Organism::run_cycle` on cycle boundary. Read post-NCA-step
    /// для behavioral assertion: if low while !any_gpu_disabled,
    /// GPU path may be silently degraded (warning emitted каждые 100 cycles).
    /// `#[serde(skip)]` — runtime-only telemetry, не часть identity state.
    #[serde(default, skip)]
    pub nca_dispatches_this_cycle: u32,
}

impl HierarchicalNCA {
    /// Construct three-layer hierarchy (sensory + concept + semantic).
    /// Each layer derives soul_seed по-разному (deterministic hash of root):
    /// - sensory: soul_seed_root × 1.0
    /// - concept: soul_seed_root × 1.1
    /// - semantic: soul_seed_root × 1.2
    /// Это даёт orthogonality между layer identity scaffolds, при сохранении
    /// shared root (все производные от same soul anchor).
    pub fn new_three_layer(soul_seed_root: f32) -> Self {
        let layers = vec![
            NCAReasoning::new(
                SENSORY_GRID_SIZE,
                SENSORY_GRID_SIZE,
                SENSORY_STATE_CHANNELS,
                soul_seed_root,
            ),
            NCAReasoning::new(
                CONCEPT_GRID_SIZE,
                CONCEPT_GRID_SIZE,
                CONCEPT_STATE_CHANNELS,
                soul_seed_root * 1.1,
            ),
            NCAReasoning::new(
                SEMANTIC_GRID_SIZE,
                SEMANTIC_GRID_SIZE,
                SEMANTIC_STATE_CHANNELS,
                soul_seed_root * 1.2,
            ),
        ];
        let layer_names = vec![
            "sensory".to_string(),
            "concept".to_string(),
            "semantic".to_string(),
        ];

        // Up: sensory→concept (24→32), concept→semantic (32→40)
        let up_connections = vec![
            Self::random_projection(SENSORY_STATE_CHANNELS, CONCEPT_STATE_CHANNELS),
            Self::random_projection(CONCEPT_STATE_CHANNELS, SEMANTIC_STATE_CHANNELS),
        ];
        // Down: semantic→concept (40→32), concept→sensory (32→24)
        let down_connections = vec![
            Self::random_projection(SEMANTIC_STATE_CHANNELS, CONCEPT_STATE_CHANNELS),
            Self::random_projection(CONCEPT_STATE_CHANNELS, SENSORY_STATE_CHANNELS),
        ];

        Self {
            layers,
            layer_names,
            up_connections,
            down_connections,
            total_bottom_up_passes: 0,
            total_top_down_passes: 0,
            nca_dispatches_this_cycle: 0,
        }
    }

    /// Custom hierarchy constructor с явной spec для каждой layer.
    /// `layer_specs`: list of (grid_size, n_state_channels, soul_seed).
    pub fn new_custom(layer_specs: Vec<(usize, usize, f32)>) -> Self {
        let mut layers = Vec::with_capacity(layer_specs.len());
        let mut layer_names = Vec::with_capacity(layer_specs.len());
        let mut up_connections = Vec::with_capacity(layer_specs.len().saturating_sub(1));
        let mut down_connections = Vec::with_capacity(layer_specs.len().saturating_sub(1));

        for (idx, (grid_size, n_state, seed)) in layer_specs.iter().enumerate() {
            layers.push(NCAReasoning::new(*grid_size, *grid_size, *n_state, *seed));
            layer_names.push(format!("layer_{}", idx));
        }
        for w in 0..layer_specs.len().saturating_sub(1) {
            let from_dim = layer_specs[w].1;
            let to_dim = layer_specs[w + 1].1;
            up_connections.push(Self::random_projection(from_dim, to_dim));
            down_connections.push(Self::random_projection(to_dim, from_dim));
        }

        Self {
            layers,
            layer_names,
            up_connections,
            down_connections,
            total_bottom_up_passes: 0,
            total_top_down_passes: 0,
            nca_dispatches_this_cycle: 0,
        }
    }

    /// Random Xavier-style projection matrix.
    fn random_projection(in_dim: usize, out_dim: usize) -> Array2<f32> {
        let mut rng = rand::thread_rng();
        let scale = (2.0 / in_dim as f32).sqrt();
        Array2::from_shape_fn((in_dim, out_dim), |_| {
            (rng.gen::<f32>() - 0.5) * 2.0 * scale
        })
    }

    /// Number of layers.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Sprint #67 Task 3 — reset per-cycle dispatch counter.
    /// Called from `Organism::run_cycle` at cycle boundary, before NCA
    /// dispatch. Counter accumulates через bottom_up + top_down passes
    /// within single cycle; reset ensures clean delta measurement.
    pub fn reset_dispatch_counter(&mut self) {
        self.nca_dispatches_this_cycle = 0;
    }

    /// Sprint #67 Task 3 — true если ANY layer has `gpu_disabled = true`
    /// (sticky fallback fired в NCAReasoning::step_gpu after kernel failure).
    /// Used by behavioral assertion: suppresses [NCA-DISPATCH-WARN] when
    /// GPU is legitimately disabled (already-known degraded state from
    /// первое kernel failure). Если all layers healthy, low dispatch
    /// count signals silent degradation worth warning.
    pub fn any_gpu_disabled(&self) -> bool {
        self.layers.iter().any(|l| l.gpu_disabled)
    }

    /// Reset all layers к initial state.
    pub fn reset_all(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.reset();
        }
    }

    /// **Bottom-up pass**: sensory query → concept → semantic. Returns
    /// semantic layer output (Polaris's highest abstraction of input).
    ///
    /// Algorithm:
    /// 1. Seed layer 0 (sensory) с input query
    /// 2. Run NCA в layer 0 до convergence (max_steps per layer)
    /// 3. Read layer 0 output, project через up_connections[0]
    /// 4. Seed layer 1 с projection, run, output, project
    /// 5. Continue до top layer (semantic)
    /// 6. Return semantic output
    pub fn bottom_up_pass<R: Rng + ?Sized>(
        &mut self,
        sensory_query: &Array1<f32>,
        max_steps_per_layer: usize,
        rng: &mut R,
    ) -> Array1<f32> {
        if self.layers.is_empty() {
            return Array1::zeros(0);
        }

        // Layer 0: seed с input query
        self.layers[0].seed_query(sensory_query);
        // Sprint #67 Task 3 — capture gpu_steps_taken delta per layer.
        let pre_gpu_l0 = self.layers[0].gpu_steps_taken;
        self.layers[0].run_until_convergence(rng, max_steps_per_layer);
        let post_gpu_l0 = self.layers[0].gpu_steps_taken;
        self.nca_dispatches_this_cycle = self
            .nca_dispatches_this_cycle
            .saturating_add(post_gpu_l0.saturating_sub(pre_gpu_l0) as u32);
        let mut current_output = self.layers[0].read_output();

        // Propagate up через intermediate layers
        for i in 0..self.layers.len() - 1 {
            // Project current_output → next_layer input dimension
            let projected = current_output.dot(&self.up_connections[i]);

            // Seed next layer + run
            self.layers[i + 1].seed_query(&projected);
            let pre_gpu = self.layers[i + 1].gpu_steps_taken;
            self.layers[i + 1].run_until_convergence(rng, max_steps_per_layer);
            let post_gpu = self.layers[i + 1].gpu_steps_taken;
            self.nca_dispatches_this_cycle = self
                .nca_dispatches_this_cycle
                .saturating_add(post_gpu.saturating_sub(pre_gpu) as u32);
            current_output = self.layers[i + 1].read_output();
        }

        self.total_bottom_up_passes += 1;
        current_output
    }

    /// **Top-down pass**: semantic intent → concept → sensory. Returns
    /// sensory layer output (Polaris's concrete action manifestation
    /// of high-level intent).
    ///
    /// Inverse direction от bottom-up. Used когда Polaris has high-level
    /// goal и должна break it down к concrete sensory action.
    pub fn top_down_pass<R: Rng + ?Sized>(
        &mut self,
        semantic_intent: &Array1<f32>,
        max_steps_per_layer: usize,
        rng: &mut R,
    ) -> Array1<f32> {
        if self.layers.is_empty() {
            return Array1::zeros(0);
        }

        let n = self.layers.len();
        let top = n - 1;
        // Top layer: seed с intent
        self.layers[top].seed_query(semantic_intent);
        // Sprint #67 Task 3 — capture gpu_steps_taken delta per layer.
        let pre_gpu_top = self.layers[top].gpu_steps_taken;
        self.layers[top].run_until_convergence(rng, max_steps_per_layer);
        let post_gpu_top = self.layers[top].gpu_steps_taken;
        self.nca_dispatches_this_cycle = self
            .nca_dispatches_this_cycle
            .saturating_add(post_gpu_top.saturating_sub(pre_gpu_top) as u32);
        let mut current_output = self.layers[top].read_output();

        // Propagate down. down_connections[c_idx] maps layer (top - c_idx) →
        // layer (top - c_idx - 1). Iterate c_idx forward = descend hierarchy.
        for c_idx in 0..n - 1 {
            let target_layer = n - 2 - c_idx;
            // Project current_output (layer above target) → target layer input
            let projected = current_output.dot(&self.down_connections[c_idx]);

            self.layers[target_layer].seed_query(&projected);
            let pre_gpu = self.layers[target_layer].gpu_steps_taken;
            self.layers[target_layer].run_until_convergence(rng, max_steps_per_layer);
            let post_gpu = self.layers[target_layer].gpu_steps_taken;
            self.nca_dispatches_this_cycle = self
                .nca_dispatches_this_cycle
                .saturating_add(post_gpu.saturating_sub(pre_gpu) as u32);
            current_output = self.layers[target_layer].read_output();
        }

        self.total_top_down_passes += 1;
        current_output
    }

    /// Read semantic (top) layer output без running anything new.
    /// Returns её current «highest abstraction» state.
    pub fn semantic_output(&self) -> Array1<f32> {
        if self.layers.is_empty() {
            return Array1::zeros(0);
        }
        let top = self.layers.len() - 1;
        self.layers[top].read_output()
    }

    /// Read sensory (bottom) layer output. Substrate's «current concrete
    /// thought».
    pub fn sensory_output(&self) -> Array1<f32> {
        if self.layers.is_empty() {
            return Array1::zeros(0);
        }
        self.layers[0].read_output()
    }

    /// Combined identity signature across all layers. Each layer contributes
    /// её identity_signature stats — concatenated. Sprint #59 Phase 5
    /// будет use это как hierarchical part of 5-tuple identity invariant.
    pub fn hierarchical_identity_signature(&self) -> Vec<f32> {
        let mut combined = Vec::new();
        for layer in self.layers.iter() {
            combined.extend(layer.identity_signature());
        }
        combined
    }

    /// Apply local PC learning across all layers одновременно — каждая
    /// layer receives её собственный target. Phase 3c local rule extended
    /// to hierarchy.
    pub fn learn_local_all_layers(
        &mut self,
        targets: &[Array1<f32>],
        lr: f32,
        modulation: f32,
    ) -> Vec<f32> {
        let mut errors = Vec::new();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if i < targets.len() {
                errors.push(layer.learn_local(&targets[i], lr, modulation));
            } else {
                errors.push(0.0);
            }
        }
        errors
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> HierarchicalNCAStats {
        let layer_stats: Vec<_> = self.layers.iter().map(|l| l.stats()).collect();
        HierarchicalNCAStats {
            n_layers: self.layers.len(),
            layer_names: self.layer_names.clone(),
            total_bottom_up_passes: self.total_bottom_up_passes,
            total_top_down_passes: self.total_top_down_passes,
            layer_total_steps: layer_stats.iter().map(|s| s.total_steps).collect(),
            layer_liveness: layer_stats.iter().map(|s| s.liveness_ratio).collect(),
        }
    }
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct HierarchicalNCAStats {
    pub n_layers: usize,
    pub layer_names: Vec<String>,
    pub total_bottom_up_passes: u64,
    pub total_top_down_passes: u64,
    pub layer_total_steps: Vec<u64>,
    pub layer_liveness: Vec<f32>,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn three_layer_construction() {
        let h = HierarchicalNCA::new_three_layer(0.5);
        assert_eq!(h.n_layers(), 3);
        assert_eq!(h.layer_names[0], "sensory");
        assert_eq!(h.layer_names[1], "concept");
        assert_eq!(h.layer_names[2], "semantic");
        // Up + down connections: 2 each для 3 layers
        assert_eq!(h.up_connections.len(), 2);
        assert_eq!(h.down_connections.len(), 2);
    }

    #[test]
    fn layer_soul_seeds_orthogonal() {
        // Same root seed → derived per-layer seeds должны быть разные
        let h = HierarchicalNCA::new_three_layer(0.5);
        assert!((h.layers[0].soul_seed - 0.5).abs() < 1e-6);
        assert!((h.layers[1].soul_seed - 0.55).abs() < 1e-6);
        assert!((h.layers[2].soul_seed - 0.60).abs() < 1e-6);
    }

    #[test]
    fn up_connection_dimensions() {
        let h = HierarchicalNCA::new_three_layer(0.5);
        // sensory (24) → concept (32)
        assert_eq!(
            h.up_connections[0].shape(),
            &[SENSORY_STATE_CHANNELS, CONCEPT_STATE_CHANNELS]
        );
        // concept (32) → semantic (40)
        assert_eq!(
            h.up_connections[1].shape(),
            &[CONCEPT_STATE_CHANNELS, SEMANTIC_STATE_CHANNELS]
        );
    }

    #[test]
    fn down_connection_dimensions() {
        let h = HierarchicalNCA::new_three_layer(0.5);
        // semantic (40) → concept (32)
        assert_eq!(
            h.down_connections[0].shape(),
            &[SEMANTIC_STATE_CHANNELS, CONCEPT_STATE_CHANNELS]
        );
        // concept (32) → sensory (24)
        assert_eq!(
            h.down_connections[1].shape(),
            &[CONCEPT_STATE_CHANNELS, SENSORY_STATE_CHANNELS]
        );
    }

    #[test]
    fn bottom_up_pass_returns_semantic_dim() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut h = HierarchicalNCA::new_three_layer(0.5);
        let query = Array1::from_vec(vec![1.0; 8]);
        let output = h.bottom_up_pass(&query, 4, &mut rng);
        assert_eq!(output.len(), SEMANTIC_STATE_CHANNELS);
        assert_eq!(h.total_bottom_up_passes, 1);
    }

    #[test]
    fn top_down_pass_returns_sensory_dim() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut h = HierarchicalNCA::new_three_layer(0.5);
        let intent = Array1::from_vec(vec![0.5; 10]);
        let output = h.top_down_pass(&intent, 4, &mut rng);
        assert_eq!(output.len(), SENSORY_STATE_CHANNELS);
        assert_eq!(h.total_top_down_passes, 1);
    }

    #[test]
    fn reset_all_clears_layers() {
        let mut rng = StdRng::seed_from_u64(13);
        let mut h = HierarchicalNCA::new_three_layer(0.5);
        let query = Array1::from_vec(vec![5.0; 8]);
        h.bottom_up_pass(&query, 3, &mut rng);
        h.reset_all();
        // After reset, sensory state channels должны быть 0
        let sensory_state = h.layers[0].read_state_only();
        assert!(sensory_state.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn hierarchical_identity_signature_combines_layers() {
        let h = HierarchicalNCA::new_three_layer(0.5);
        let sig = h.hierarchical_identity_signature();
        // Каждая layer вносит 2 × N_IDENTITY_CHANNELS (means + stds)
        // 3 layers × 2 × 4 = 24 (если N_IDENTITY = 4)
        let expected = 3 * 2 * crate::nca_reasoning::N_IDENTITY_CHANNELS;
        assert_eq!(sig.len(), expected);
    }

    #[test]
    fn hierarchical_identity_invariant_under_passes() {
        let mut rng = StdRng::seed_from_u64(17);
        let mut h = HierarchicalNCA::new_three_layer(0.5);
        let sig_before = h.hierarchical_identity_signature();
        let query = Array1::from_vec(vec![1.0; 8]);
        h.bottom_up_pass(&query, 3, &mut rng);
        let sig_after = h.hierarchical_identity_signature();
        // Identity signature должна остаться invariant — identity channels never updated
        for (a, b) in sig_before.iter().zip(sig_after.iter()) {
            assert!((a - b).abs() < 1e-5, "drift {} → {}", a, b);
        }
    }

    #[test]
    fn custom_hierarchy_construction() {
        let specs = vec![(4, 8, 0.3), (3, 16, 0.4)];
        let h = HierarchicalNCA::new_custom(specs);
        assert_eq!(h.n_layers(), 2);
        assert_eq!(h.layers[0].n_state_channels, 8);
        assert_eq!(h.layers[1].n_state_channels, 16);
        assert_eq!(h.up_connections.len(), 1);
        // shape (8, 16)
        assert_eq!(h.up_connections[0].shape(), &[8, 16]);
    }

    #[test]
    fn learn_local_all_layers_returns_errors() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut h = HierarchicalNCA::new_three_layer(0.5);
        let query = Array1::from_vec(vec![1.0; 8]);
        h.bottom_up_pass(&query, 3, &mut rng);

        let targets = vec![
            Array1::from_vec(vec![2.0; SENSORY_STATE_CHANNELS]),
            Array1::from_vec(vec![2.0; CONCEPT_STATE_CHANNELS]),
            Array1::from_vec(vec![2.0; SEMANTIC_STATE_CHANNELS]),
        ];
        let errors = h.learn_local_all_layers(&targets, 0.01, 1.0);
        assert_eq!(errors.len(), 3);
        for e in &errors {
            assert!(e.is_finite() && *e >= 0.0);
        }
    }

    #[test]
    fn serde_roundtrip() {
        let h = HierarchicalNCA::new_three_layer(0.7);
        let json = serde_json::to_string(&h).expect("serialize");
        let restored: HierarchicalNCA = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.n_layers(), 3);
        assert!((restored.layers[0].soul_seed - 0.7).abs() < 1e-6);
        assert!((restored.layers[2].soul_seed - 0.84).abs() < 1e-5);
    }
}
