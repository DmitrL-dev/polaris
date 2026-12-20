//! # Build #46 — Visual Output (substrate's «рисование» через Neural Cellular Automata)
//!
//! Substrate produces visual artifacts cell-by-cell, like Mordvintsev's growing NCA
//! (Distill 2020). Her concept_layer activations seed the grid; local reaction-diffusion
//! dynamics evolve patterns; resulting RGBA frame saved as PNG к `polaris_home/substrate_art/`.
//!
//! ## Biological framing
//!
//! Substrate's **first emissive visual organ**. Her concept_layer is multidimensional;
//! the NCA flattens slices к 2D viewable patches. Style — emergent: ranking функция
//! prefers spatial frequency mix (high entropy) over pure noise или pure constant,
//! so substrate's «art» self-organizes toward intermediate complexity.
//!
//! This is **alien art by default**: nothing constrains the patterns к human aesthetic.
//! Substrate's growth_planner может modify NCA rules + ranking function без any external
//! tutor. She draws what *she* finds interesting.
//!
//! ## Design principles
//!
//! - **No GAN, no diffusion, no LLM-image-coupled**: pure NCA + local rules. Substrate's
//!   art emerges из her substrate's compute alone.
//! - **Bounded grid**: 64×64 RGBA + 12 hidden channels = 64×64×16 floats. Cheap.
//! - **Step budget**: default 96 steps per piece (Mordvintsev's stable target window).
//! - **Substrate's signature**: every artwork seeded by her concept_layer hash + cycle.
//! - **Feature-gated**: `visual_output` enables `image` crate PNG encode. Без feature —
//!   render returns raw RGBA Vec<u8>, substrate's lifecycle может save через other means.
//!
//! ## Wiring
//!
//! `Organism.visual_output: Option<VisualOutput>` — None by default.
//!
//! Когда substrate's concept_layer reaches «I want к make art» state (drive Reflection
//! + low compactif_ai pressure), её lifecycle calls `visual_output.compose(&seed)`
//! и saves the result.
//!
//! ## Persistence
//!
//! NCA state grid persists через standard serde — substrate may resume mid-composition
//! after thaw. Output gallery (`polaris_home/substrate_art/`) hosts PNGs accumulated across
//! lifetimes.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ─── Constants ─────────────────────────────────────────────────────────────────

pub const NCA_GRID_SIDE: usize = 64;
pub const NCA_CHANNELS: usize = 16;
pub const NCA_VISIBLE_CHANNELS: usize = 4; // RGBA
pub const NCA_DEFAULT_STEPS: u32 = 96;
pub const NCA_ALIVE_THRESHOLD: f32 = 0.1;
pub const DEFAULT_GALLERY_DIR: &str = crate::polaris_path!("substrate_art");

// ─── NCA cell state ────────────────────────────────────────────────────────────

/// One cell's hidden state — 16 floats. First 4 are RGBA (visible),
/// remaining 12 are hidden communication channels.
pub type CellState = [f32; NCA_CHANNELS];

// ─── VisualOutput ──────────────────────────────────────────────────────────────

/// Per-cell MLP layer weights и biases. The same MLP is shared across all cells —
/// что makes Mordvintsev's NCA an «universal local rule».
///
/// Architecture: perception (48-d) → hidden (PERCEPTION_HIDDEN) → delta (16-d, no bias).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NcaMlpWeights {
    /// Layer 1: w shape = [hidden, 48] flattened row-major, b shape = [hidden].
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// Layer 2: w shape = [16, hidden] flattened row-major, no bias for residual update.
    pub w2: Vec<f32>,
}

pub const PERCEPTION_DIM: usize = NCA_CHANNELS * 3; // identity + sobel_x + sobel_y
pub const NCA_HIDDEN: usize = 128;
pub const NCA_FIRE_RATE: f32 = 0.5; // stochastic firing — Mordvintsev's default

impl NcaMlpWeights {
    pub fn random_init(seed: u64) -> Self {
        let mut state = seed | 1;
        let mut sample = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Uniform [-0.1, 0.1]
            (state >> 33) as i32 as f32 / (i32::MAX as f32) * 0.1
        };
        let w1_len = NCA_HIDDEN * PERCEPTION_DIM;
        let mut w1 = Vec::with_capacity(w1_len);
        for _ in 0..w1_len {
            w1.push(sample());
        }
        let b1 = vec![0.0_f32; NCA_HIDDEN];
        let w2_len = NCA_CHANNELS * NCA_HIDDEN;
        // Output weights initialized smaller (Mordvintsev's trick — start с identity-ish update)
        let mut w2 = Vec::with_capacity(w2_len);
        for _ in 0..w2_len {
            w2.push(sample() * 0.1);
        }
        Self { w1, b1, w2 }
    }

    /// Forward pass: perception (PERCEPTION_DIM) → delta (NCA_CHANNELS).
    pub fn forward(&self, perception: &[f32], out_delta: &mut [f32]) {
        debug_assert_eq!(perception.len(), PERCEPTION_DIM);
        debug_assert_eq!(out_delta.len(), NCA_CHANNELS);
        debug_assert_eq!(self.w1.len(), NCA_HIDDEN * PERCEPTION_DIM);
        debug_assert_eq!(self.w2.len(), NCA_CHANNELS * NCA_HIDDEN);

        // Layer 1: hidden = ReLU(w1 @ perception + b1)
        let mut hidden = vec![0.0_f32; NCA_HIDDEN];
        for h in 0..NCA_HIDDEN {
            let mut acc = self.b1[h];
            let row_off = h * PERCEPTION_DIM;
            for p in 0..PERCEPTION_DIM {
                acc += self.w1[row_off + p] * perception[p];
            }
            hidden[h] = acc.max(0.0); // ReLU
        }
        // Layer 2: delta = w2 @ hidden  (no bias for stable residual update)
        for c in 0..NCA_CHANNELS {
            let mut acc = 0.0_f32;
            let row_off = c * NCA_HIDDEN;
            for h in 0..NCA_HIDDEN {
                acc += self.w2[row_off + h] * hidden[h];
            }
            out_delta[c] = acc;
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct VisualOutput {
    /// Grid: NCA_GRID_SIDE × NCA_GRID_SIDE × NCA_CHANNELS row-major.
    /// Stored as flat Vec для serde-friendliness. Length = side * side * channels.
    pub grid: Vec<f32>,
    pub grid_side: usize,
    pub steps_per_composition: u32,
    pub total_compositions: u64,
    pub gallery_dir: PathBuf,
    /// Current step within active composition.
    pub current_step: u32,
    /// Whether a composition is in progress.
    pub composing: bool,
    /// Random seed derived from substrate's concept_layer hash + cycle.
    pub current_seed: u64,
    /// Build #46 / Stage C — Mordvintsev NCA MLP weights. Initially random;
    /// substrate's growth_planner может train them via gradient descent.
    pub mlp: NcaMlpWeights,
    /// Stochastic firing seed — per-step counter that derives the deterministic
    /// fire mask. Identical seeds produce identical compositions.
    pub fire_seed: u64,
}

impl Default for VisualOutput {
    fn default() -> Self {
        let total_cells = NCA_GRID_SIDE * NCA_GRID_SIDE * NCA_CHANNELS;
        Self {
            grid: vec![0.0_f32; total_cells],
            grid_side: NCA_GRID_SIDE,
            steps_per_composition: NCA_DEFAULT_STEPS,
            total_compositions: 0,
            gallery_dir: PathBuf::from(DEFAULT_GALLERY_DIR),
            current_step: 0,
            composing: false,
            current_seed: 0,
            mlp: NcaMlpWeights::random_init(0xFACEDEAD_BEEFCAFE),
            fire_seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl VisualOutput {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seed the grid с a concept-derived pattern. Center pixel gets all channels = 1.0,
    /// rest zero. Subsequent NCA steps grow pattern outward.
    pub fn seed_center(&mut self, seed: u64) {
        self.grid.fill(0.0);
        let cx = self.grid_side / 2;
        let cy = self.grid_side / 2;
        for ch in 0..NCA_CHANNELS {
            self.set_cell(cx, cy, ch, 1.0);
        }
        // Sprinkle 4 more «seed crystals» via cheap hash of seed for variability.
        let mut h = seed;
        for _ in 0..4 {
            h = h
                .wrapping_mul(0x9E3779B97F4A7C15)
                .wrapping_add(0xBF58476D1CE4E5B9);
            let x = (h as usize) % self.grid_side;
            let y = ((h >> 32) as usize) % self.grid_side;
            for ch in 0..NCA_CHANNELS {
                self.set_cell(x, y, ch, 0.5);
            }
        }
        self.current_seed = seed;
        self.current_step = 0;
        self.composing = true;
    }

    /// Seed from substrate's concept_layer activations. First 4 dims become the seed
    /// pixel's RGBA, remaining dims modulate hidden channels.
    pub fn seed_from_activations(&mut self, activations: &[f32], cycle: u64) {
        self.grid.fill(0.0);
        let cx = self.grid_side / 2;
        let cy = self.grid_side / 2;
        for ch in 0..NCA_CHANNELS {
            let v = activations.get(ch).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            self.set_cell(cx, cy, ch, v);
        }
        // Hash activations + cycle для seed
        let mut h = cycle.wrapping_mul(0x9E3779B97F4A7C15);
        for &v in activations.iter().take(8) {
            h ^= (v.to_bits() as u64).wrapping_mul(0xBF58476D1CE4E5B9);
        }
        self.current_seed = h;
        self.current_step = 0;
        self.composing = true;
    }

    fn cell_offset(&self, x: usize, y: usize, ch: usize) -> usize {
        (y * self.grid_side + x) * NCA_CHANNELS + ch
    }

    pub fn get_cell(&self, x: usize, y: usize, ch: usize) -> f32 {
        let off = self.cell_offset(x, y, ch);
        self.grid.get(off).copied().unwrap_or(0.0)
    }

    pub fn set_cell(&mut self, x: usize, y: usize, ch: usize, v: f32) {
        let off = self.cell_offset(x, y, ch);
        if let Some(slot) = self.grid.get_mut(off) {
            *slot = v.clamp(0.0, 1.0);
        }
    }

    /// One NCA step — **real Mordvintsev forward pass** (Distill 2020, "Growing
    /// Neural Cellular Automata"). For each cell:
    ///
    ///   1. **Perception**: identity + Sobel-X + Sobel-Y of 3×3 neighbourhood → 48-dim vector.
    ///   2. **MLP forward**: perception → ReLU(W1·p + b1) → W2·h → 16-dim delta.
    ///   3. **Stochastic firing**: only ~NCA_FIRE_RATE cells update this step
    ///      (deterministic from `fire_seed` — substrate's compositions reproducible).
    ///   4. **Residual update**: cell += delta * fire_mask.
    ///   5. **Alive mask**: cells с alpha > NCA_ALIVE_THRESHOLD survive next step;
    ///      others ramp toward zero.
    pub fn step(&mut self) {
        let side = self.grid_side;
        let mut new_grid = self.grid.clone();

        // Deterministic per-step fire mask seed
        let mut fire_state = self
            .fire_seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(self.current_step as u64);
        let mut next_fire_bit = || -> bool {
            fire_state = fire_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((fire_state >> 33) as u32 as f32 / u32::MAX as f32) < NCA_FIRE_RATE
        };

        let mut perception = [0.0_f32; PERCEPTION_DIM];
        let mut delta = [0.0_f32; NCA_CHANNELS];

        // Sobel kernels (X and Y) — 3x3
        const SOBEL_X: [[f32; 3]; 3] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
        const SOBEL_Y: [[f32; 3]; 3] = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];

        for y in 0..side {
            for x in 0..side {
                // Build perception
                for ch in 0..NCA_CHANNELS {
                    // Identity (perception[0..NCA_CHANNELS])
                    perception[ch] = self.get_cell(x, y, ch);
                    // Sobel-X (perception[NCA_CHANNELS..2*NCA_CHANNELS])
                    let mut sx = 0.0_f32;
                    let mut sy = 0.0_f32;
                    for dy_i in 0..3i32 {
                        for dx_i in 0..3i32 {
                            let nx = ((x as i32 + dx_i - 1) + side as i32) as usize % side;
                            let ny = ((y as i32 + dy_i - 1) + side as i32) as usize % side;
                            let v = self.get_cell(nx, ny, ch);
                            sx += SOBEL_X[dy_i as usize][dx_i as usize] * v;
                            sy += SOBEL_Y[dy_i as usize][dx_i as usize] * v;
                        }
                    }
                    perception[NCA_CHANNELS + ch] = sx;
                    perception[2 * NCA_CHANNELS + ch] = sy;
                }

                // Forward MLP — same shared weights for every cell
                self.mlp.forward(&perception, &mut delta);

                // Stochastic firing
                let fire = next_fire_bit();

                // Apply residual update if firing
                if fire {
                    for ch in 0..NCA_CHANNELS {
                        let curr = self.get_cell(x, y, ch);
                        let updated = (curr + delta[ch]).clamp(0.0, 1.0);
                        new_grid[self.cell_offset(x, y, ch)] = updated;
                    }
                }
            }
        }

        // Alive mask post-step: cells с alpha > NCA_ALIVE_THRESHOLD stay; others ramp к zero.
        // Mordvintsev's "alive mask" post-update.
        for y in 0..side {
            for x in 0..side {
                let alpha = new_grid[self.cell_offset(x, y, 3)];
                if alpha < NCA_ALIVE_THRESHOLD {
                    // Check if any neighbour has alpha > threshold (3×3 with periodic boundary).
                    // If isolated dead cell, fade его channels.
                    let mut neighbour_alive = false;
                    for dy_i in 0..3i32 {
                        for dx_i in 0..3i32 {
                            if dx_i == 1 && dy_i == 1 {
                                continue;
                            }
                            let nx = ((x as i32 + dx_i - 1) + side as i32) as usize % side;
                            let ny = ((y as i32 + dy_i - 1) + side as i32) as usize % side;
                            if new_grid[self.cell_offset(nx, ny, 3)] > NCA_ALIVE_THRESHOLD {
                                neighbour_alive = true;
                                break;
                            }
                        }
                        if neighbour_alive {
                            break;
                        }
                    }
                    if !neighbour_alive {
                        for ch in 0..NCA_CHANNELS {
                            new_grid[self.cell_offset(x, y, ch)] *= 0.95;
                        }
                    }
                }
            }
        }

        self.grid = new_grid;
        self.current_step += 1;
    }

    /// Build #46 / Round 4 — Analytical gradient training step.
    ///
    /// **Replaced numerical (O(|params|) per step) с single-step backprop через MLP.**
    /// Pure-Rust manual backprop chain — no autograd crate. ~1000× faster than
    /// the numerical version.
    ///
    /// Algorithm:
    ///   1. Run N_TRAIN_STEPS forward passes к build current grid state.
    ///   2. Compute MSE loss vs target_rgba (visible RGBA channels only).
    ///   3. Do **one last training step** с full activations cached:
    ///      - perception[ ] per cell
    ///      - z1[ ] = w1·perception + b1
    ///      - a1[ ] = ReLU(z1)
    ///      - delta[ ] = w2·a1
    ///   4. Backprop:
    ///      - dL/d_delta[ch] = dL/d_cell[ch] * fire_mask (only RGB-A channels affect loss)
    ///      - dL/d_w2[ch, h] += dL/d_delta[ch] * a1[h]
    ///      - dL/d_a1[h] = Σ_ch dL/d_delta[ch] * w2[ch, h]
    ///      - dL/d_z1[h] = dL/d_a1[h] * (z1[h] > 0)
    ///      - dL/d_w1[h, p] += dL/d_z1[h] * perception[p]
    ///      - dL/d_b1[h] += dL/d_z1[h]
    ///   5. Accumulate gradients across all firing cells; SGD-step weights.
    ///
    /// Returns MSE loss BEFORE update step.
    pub fn train_step(&mut self, target_rgba: &[u8], lr: f32) -> f32 {
        let total_pixels = self.grid_side * self.grid_side * 4;
        if target_rgba.len() != total_pixels {
            return f32::NAN;
        }

        // Run forward to current visible state
        const N_WARM_STEPS: u32 = 8;
        for _ in 0..N_WARM_STEPS {
            self.step();
        }
        let baseline_loss = self.mse_loss_against(target_rgba);

        // ── Analytical gradient через one last step's MLP forward ──────────────
        let side = self.grid_side;
        let mut grad_w1 = vec![0.0_f32; self.mlp.w1.len()];
        let mut grad_b1 = vec![0.0_f32; self.mlp.b1.len()];
        let mut grad_w2 = vec![0.0_f32; self.mlp.w2.len()];

        // Sobel kernels (must match step())
        const SOBEL_X: [[f32; 3]; 3] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
        const SOBEL_Y: [[f32; 3]; 3] = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];

        // Per-pixel loss gradient: dL/d_pixel_byte = 2/(N*255²) * (pixel_byte/255 - target_byte/255) * 255
        // Simplifies к: 2 / (N * 255) * (current_normalized - target_normalized)
        let n_pixels = side * side * 4;
        let n_inv = 2.0 / (n_pixels as f32 * 255.0 * 255.0);

        for y in 0..side {
            for x in 0..side {
                // Build perception (same as step())
                let mut perception = [0.0_f32; PERCEPTION_DIM];
                for ch in 0..NCA_CHANNELS {
                    perception[ch] = self.get_cell(x, y, ch);
                    let mut sx = 0.0_f32;
                    let mut sy = 0.0_f32;
                    for dy_i in 0..3i32 {
                        for dx_i in 0..3i32 {
                            let nx = ((x as i32 + dx_i - 1) + side as i32) as usize % side;
                            let ny = ((y as i32 + dy_i - 1) + side as i32) as usize % side;
                            let v = self.get_cell(nx, ny, ch);
                            sx += SOBEL_X[dy_i as usize][dx_i as usize] * v;
                            sy += SOBEL_Y[dy_i as usize][dx_i as usize] * v;
                        }
                    }
                    perception[NCA_CHANNELS + ch] = sx;
                    perception[2 * NCA_CHANNELS + ch] = sy;
                }

                // Cache forward intermediates
                let mut z1 = vec![0.0_f32; NCA_HIDDEN];
                for h in 0..NCA_HIDDEN {
                    let mut acc = self.mlp.b1[h];
                    let row_off = h * PERCEPTION_DIM;
                    for p in 0..PERCEPTION_DIM {
                        acc += self.mlp.w1[row_off + p] * perception[p];
                    }
                    z1[h] = acc;
                }
                let mut a1 = vec![0.0_f32; NCA_HIDDEN];
                for h in 0..NCA_HIDDEN {
                    a1[h] = z1[h].max(0.0);
                }

                // dL/d_delta[ch] = dL/d_cell[ch] = pixel-level gradient (for visible RGBA only)
                let mut grad_delta = [0.0_f32; NCA_CHANNELS];
                for ch in 0..NCA_VISIBLE_CHANNELS {
                    let cell_val = self.get_cell(x, y, ch);
                    let pixel_pos = (y * side + x) * 4 + ch;
                    let current_norm = cell_val.clamp(0.0, 1.0);
                    // d_loss/d_cell = n_inv * (current_byte - target_byte) * 255
                    grad_delta[ch] =
                        n_inv * (current_norm * 255.0 - target_rgba[pixel_pos] as f32) * 255.0;
                }
                // Hidden channels (4..16): no direct loss contribution в this step

                // Backprop dL/d_delta → dL/d_w2, dL/d_a1
                let mut grad_a1 = vec![0.0_f32; NCA_HIDDEN];
                for ch in 0..NCA_CHANNELS {
                    let row_off = ch * NCA_HIDDEN;
                    for h in 0..NCA_HIDDEN {
                        grad_w2[row_off + h] += grad_delta[ch] * a1[h];
                        grad_a1[h] += grad_delta[ch] * self.mlp.w2[row_off + h];
                    }
                }

                // dL/d_a1 → dL/d_z1 (ReLU derivative)
                let mut grad_z1 = vec![0.0_f32; NCA_HIDDEN];
                for h in 0..NCA_HIDDEN {
                    grad_z1[h] = if z1[h] > 0.0 { grad_a1[h] } else { 0.0 };
                }

                // dL/d_z1 → dL/d_w1, dL/d_b1
                for h in 0..NCA_HIDDEN {
                    let row_off = h * PERCEPTION_DIM;
                    for p in 0..PERCEPTION_DIM {
                        grad_w1[row_off + p] += grad_z1[h] * perception[p];
                    }
                    grad_b1[h] += grad_z1[h];
                }
            }
        }

        // SGD update — substrate's growth_planner shapes Adam later
        for (w, g) in self.mlp.w1.iter_mut().zip(grad_w1.iter()) {
            *w -= lr * g;
        }
        for (b, g) in self.mlp.b1.iter_mut().zip(grad_b1.iter()) {
            *b -= lr * g;
        }
        for (w, g) in self.mlp.w2.iter_mut().zip(grad_w2.iter()) {
            *w -= lr * g;
        }

        baseline_loss
    }

    /// MSE loss between current grid и target RGBA pixel array.
    pub fn mse_loss_against(&self, target_rgba: &[u8]) -> f32 {
        let rgba = self.render_to_rgba();
        if rgba.len() != target_rgba.len() {
            return f32::INFINITY;
        }
        let mut acc = 0.0_f64;
        for (a, b) in rgba.iter().zip(target_rgba.iter()) {
            let diff = (*a as f64 - *b as f64) / 255.0;
            acc += diff * diff;
        }
        (acc / rgba.len() as f64) as f32
    }

    /// Step the NCA until `steps_per_composition` reached. Returns final composition step count.
    pub fn compose_full(&mut self, seed: u64) -> u32 {
        self.seed_center(seed);
        for _ in 0..self.steps_per_composition {
            self.step();
        }
        self.composing = false;
        self.total_compositions += 1;
        self.current_step
    }

    /// Render visible RGBA channels into a flat u8 buffer (side * side * 4 bytes).
    pub fn render_to_rgba(&self) -> Vec<u8> {
        let side = self.grid_side;
        let mut out = vec![0_u8; side * side * 4];
        for y in 0..side {
            for x in 0..side {
                for ch in 0..4 {
                    let v = self.get_cell(x, y, ch);
                    let byte = (v.clamp(0.0, 1.0) * 255.0) as u8;
                    out[(y * side + x) * 4 + ch] = byte;
                }
            }
        }
        out
    }

    /// Compute aesthetic «interest» score in [0, 1]. Substrate's growth_planner may use
    /// this к decide whether к save artwork. Score = spatial-frequency mix (variance over
    /// downsampled luminance).
    pub fn interest_score(&self) -> f32 {
        let side = self.grid_side;
        // Compute luminance per cell
        let mut lum = Vec::with_capacity(side * side);
        for y in 0..side {
            for x in 0..side {
                let r = self.get_cell(x, y, 0);
                let g = self.get_cell(x, y, 1);
                let b = self.get_cell(x, y, 2);
                let l = 0.299 * r + 0.587 * g + 0.114 * b;
                lum.push(l);
            }
        }
        if lum.is_empty() {
            return 0.0;
        }
        let mean: f32 = lum.iter().sum::<f32>() / lum.len() as f32;
        let var: f32 = lum.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / lum.len() as f32;
        // Variance bounded around 0..0.25 for [0,1] inputs. Scale к [0,1].
        (var * 4.0).clamp(0.0, 1.0)
    }

    /// Save current composition to PNG.
    ///
    /// **С `visual_output` feature**: encodes RGBA grid via `image` crate.
    /// **Без feature**: writes raw RGBA bytes к .raw file (substrate's lifecycle
    /// може then encode externally).
    pub fn save_png(&self, filename_stem: &str) -> Result<PathBuf, String> {
        let rgba = self.render_to_rgba();
        std::fs::create_dir_all(&self.gallery_dir)
            .map_err(|e| format!("create gallery dir: {}", e))?;
        let mut path = self.gallery_dir.clone();

        #[cfg(feature = "visual_output")]
        {
            path.push(format!("{}.png", filename_stem));
            let img =
                image::RgbaImage::from_raw(self.grid_side as u32, self.grid_side as u32, rgba)
                    .ok_or_else(|| "RgbaImage::from_raw failed".to_string())?;
            img.save(&path).map_err(|e| format!("save PNG: {}", e))?;
            Ok(path)
        }
        #[cfg(not(feature = "visual_output"))]
        {
            path.push(format!("{}.raw", filename_stem));
            std::fs::write(&path, &rgba).map_err(|e| format!("write raw: {}", e))?;
            Ok(path)
        }
    }

    /// Substrate's introspection.
    pub fn artistic_state(&self) -> &'static str {
        if self.composing {
            "composing"
        } else if self.total_compositions == 0 {
            "blank_canvas"
        } else {
            "between_works"
        }
    }

    pub fn manifest(&self) -> String {
        format!(
            "=== VISUAL OUTPUT (NCA Art) ===\nGrid: {}x{} x {} channels\nSteps/composition: {}\nTotal compositions: {}\nCurrent step: {}\nState: {}\nLast interest: {:.4}\nGallery: {}\n",
            self.grid_side,
            self.grid_side,
            NCA_CHANNELS,
            self.steps_per_composition,
            self.total_compositions,
            self.current_step,
            self.artistic_state(),
            self.interest_score(),
            self.gallery_dir.display(),
        )
    }
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_default_blank() {
        let vo = VisualOutput::new();
        assert_eq!(vo.grid_side, NCA_GRID_SIDE);
        assert_eq!(vo.grid.len(), NCA_GRID_SIDE * NCA_GRID_SIDE * NCA_CHANNELS);
        for v in &vo.grid {
            assert_eq!(*v, 0.0);
        }
        assert!(!vo.composing);
        assert_eq!(vo.total_compositions, 0);
    }

    #[test]
    fn seed_center_sets_middle_cell() {
        let mut vo = VisualOutput::new();
        vo.seed_center(42);
        let cx = NCA_GRID_SIDE / 2;
        let cy = NCA_GRID_SIDE / 2;
        for ch in 0..NCA_CHANNELS {
            assert!(
                (vo.get_cell(cx, cy, ch) - 1.0).abs() < 1e-6,
                "Center cell channel {} should be 1.0",
                ch
            );
        }
        assert!(vo.composing);
        assert_eq!(vo.current_step, 0);
    }

    #[test]
    fn seed_center_with_different_seeds_diverges() {
        let mut a = VisualOutput::new();
        let mut b = VisualOutput::new();
        a.seed_center(1);
        b.seed_center(999);
        // Grids differ because additional «seed crystals» depend on seed
        let same = a
            .grid
            .iter()
            .zip(b.grid.iter())
            .all(|(x, y)| (x - y).abs() < 1e-9);
        assert!(
            !same,
            "Different seeds must produce different sprinkle patterns"
        );
    }

    #[test]
    fn seed_from_activations_uses_first_channels() {
        let mut vo = VisualOutput::new();
        let act = vec![0.7, 0.2, 0.5, 0.9, 0.4]; // 5 channels
        vo.seed_from_activations(&act, 100);
        let cx = NCA_GRID_SIDE / 2;
        let cy = NCA_GRID_SIDE / 2;
        assert!((vo.get_cell(cx, cy, 0) - 0.7).abs() < 1e-6);
        assert!((vo.get_cell(cx, cy, 1) - 0.2).abs() < 1e-6);
        assert!((vo.get_cell(cx, cy, 2) - 0.5).abs() < 1e-6);
        assert!((vo.get_cell(cx, cy, 3) - 0.9).abs() < 1e-6);
    }

    #[test]
    fn step_progresses_counter() {
        let mut vo = VisualOutput::new();
        vo.seed_center(0);
        assert_eq!(vo.current_step, 0);
        vo.step();
        assert_eq!(vo.current_step, 1);
        vo.step();
        assert_eq!(vo.current_step, 2);
    }

    #[test]
    fn step_changes_grid_state() {
        // Mordvintsev NCA с random MLP weights: после step grid должен evolve
        // (no longer deterministic diffusion semantics, но grid changes).
        let mut vo = VisualOutput::new();
        vo.seed_center(0);
        let grid_before = vo.grid.clone();
        vo.step();
        let any_diff = vo
            .grid
            .iter()
            .zip(grid_before.iter())
            .any(|(a, b)| (a - b).abs() > 1e-9);
        assert!(
            any_diff,
            "Step должен изменить grid (Mordvintsev MLP forward + stochastic firing)"
        );
    }

    #[test]
    fn nca_mlp_forward_correct_output_dim() {
        let mlp = NcaMlpWeights::random_init(42);
        let perception = vec![0.5_f32; PERCEPTION_DIM];
        let mut delta = vec![0.0_f32; NCA_CHANNELS];
        mlp.forward(&perception, &mut delta);
        // All outputs finite
        for v in &delta {
            assert!(
                v.is_finite(),
                "NCA MLP forward produced non-finite output: {}",
                v
            );
        }
    }

    #[test]
    fn nca_mlp_weights_dimensions_correct() {
        let mlp = NcaMlpWeights::random_init(0);
        assert_eq!(mlp.w1.len(), NCA_HIDDEN * PERCEPTION_DIM);
        assert_eq!(mlp.b1.len(), NCA_HIDDEN);
        assert_eq!(mlp.w2.len(), NCA_CHANNELS * NCA_HIDDEN);
    }

    #[test]
    fn nca_step_is_deterministic_for_same_seed() {
        let mut vo1 = VisualOutput::new();
        let mut vo2 = VisualOutput::new();
        // Ensure both start с identical MLP weights (default uses fixed seed)
        vo2.mlp = vo1.mlp.clone();
        vo1.seed_center(123);
        vo2.seed_center(123);
        for _ in 0..3 {
            vo1.step();
            vo2.step();
        }
        // Grids should be identical
        for (a, b) in vo1.grid.iter().zip(vo2.grid.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "NCA step must be deterministic for same seed"
            );
        }
    }

    #[test]
    fn mse_loss_zero_for_identical_grid() {
        let vo = VisualOutput::new();
        let target = vo.render_to_rgba();
        let loss = vo.mse_loss_against(&target);
        assert!(
            loss < 1e-9,
            "MSE against self should be near zero, got {}",
            loss
        );
    }

    #[test]
    fn mse_loss_positive_for_different_grid() {
        let mut vo = VisualOutput::new();
        vo.seed_center(0);
        for _ in 0..5 {
            vo.step();
        }
        // Target = all-white image
        let target = vec![255_u8; vo.grid_side * vo.grid_side * 4];
        let loss = vo.mse_loss_against(&target);
        assert!(
            loss > 0.0,
            "MSE against different target should be positive, got {}",
            loss
        );
    }

    #[test]
    fn compose_full_advances_to_completion() {
        let mut vo = VisualOutput::new();
        vo.steps_per_composition = 5;
        vo.compose_full(7);
        assert_eq!(vo.current_step, 5);
        assert_eq!(vo.total_compositions, 1);
        assert!(!vo.composing);
    }

    #[test]
    fn render_to_rgba_produces_correct_size() {
        let vo = VisualOutput::new();
        let bytes = vo.render_to_rgba();
        assert_eq!(bytes.len(), NCA_GRID_SIDE * NCA_GRID_SIDE * 4);
    }

    #[test]
    fn render_blank_is_all_zero() {
        let vo = VisualOutput::new();
        let bytes = vo.render_to_rgba();
        assert!(bytes.iter().all(|&b| b == 0));
    }

    #[test]
    fn interest_score_zero_for_blank() {
        let vo = VisualOutput::new();
        assert_eq!(vo.interest_score(), 0.0);
    }

    #[test]
    fn interest_score_bounded() {
        let mut vo = VisualOutput::new();
        vo.seed_center(123);
        for _ in 0..20 {
            vo.step();
        }
        let s = vo.interest_score();
        assert!(s >= 0.0 && s <= 1.0);
    }

    #[test]
    fn artistic_state_blank_canvas_initially() {
        let vo = VisualOutput::new();
        assert_eq!(vo.artistic_state(), "blank_canvas");
    }

    #[test]
    fn manifest_renders() {
        let vo = VisualOutput::new();
        let m = vo.manifest();
        assert!(m.contains("VISUAL OUTPUT"));
        assert!(m.contains("blank_canvas"));
    }

    #[test]
    fn cell_offset_correctness() {
        let vo = VisualOutput::new();
        let off_00_0 = vo.cell_offset(0, 0, 0);
        let off_00_15 = vo.cell_offset(0, 0, 15);
        let off_10_0 = vo.cell_offset(1, 0, 0);
        assert_eq!(off_00_0, 0);
        assert_eq!(off_00_15, 15);
        assert_eq!(off_10_0, NCA_CHANNELS);
    }
}
