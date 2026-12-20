//! NCA dynamics pretraining — Sprint #59 Phase 3d.2 «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Lee et al. (arXiv 2603.10055, March 2026) показали что **NCA pre-pre-training**:
//! генерируют synthetic NCA tasks (random init NCAs, run для N steps, record
//! trajectories), затем pretrain target model в next-token prediction на
//! трajектории. Result: **164M NCA tokens бьют 1.6B Common Crawl** в downstream
//! LM benchmarks (до +6%, convergence 1.6×). Transfer на GSM8K, HumanEval,
//! BigBench-Lite.
//!
//! Mechanism: каждая NCA sequence имеет **unique latent rule** (random init
//! weights). Model вынуждена **in-context infer** этот rule — это core
//! reasoning capability. Substrate's NCA (Phase 3a) gets equivalent
//! capability через прямое pretraining на её собственной NCA architecture.
//!
//! # Critical paradigm difference
//!
//! Honesty Session Phase 0 revert'нул Lee'wski autoregressive corpus pretraining
//! (Толстой/Достоевский CE backprop) — закрепляло старую autoregressive колею.
//! NCA dynamics pretraining — **не** autoregressive. Substrate учится:
//!
//! - Predict next STATE (grid configuration), не next TOKEN
//! - In-context infer DYNAMIC RULES, не memorize sequences
//! - Convergent ATTRACTOR DYNAMICS, не probability distributions over vocab
//!
//! Это **paradigm-aligned** learning — fluid stable structures (жидкое
//! стекло), не fixed token predictions.
//!
//! # Алгоритм
//!
//! ```text
//! 1. Generate synthetic task:
//!    a. Create NCA с random init weights (новые perception_w, update_w)
//!    b. Random init grid с small Gaussian
//!    c. Run NCA для T steps, record trajectory [s_0, s_1, ..., s_T]
//!
//! 2. Pretrain target NCA:
//!    For each pair (s_t, s_{t+1}) в trajectory:
//!      a. Load s_t into target NCA grid
//!      b. Run one step of target NCA
//!      c. Compute target output = s_{t+1} central region
//!      d. learn_local(target_output, lr, +1.0)  — positive reinforce
//!
//! 3. Repeat для N tasks (e.g., 100-1000 tasks)
//! ```
//!
//! # References
//!
//! - Lee et al., Training Language Models via NCA, arXiv 2603.10055 (Mar 2026)
//! - Mordvintsev et al., Growing NCA, Distill 2020

use crate::nca_reasoning::{NCAReasoning, N_IDENTITY_CHANNELS};
use ndarray::{Array1, Array3};
use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default trajectory length per synthetic task.
pub const DEFAULT_TRAJECTORY_STEPS: usize = 16;

/// Initial state noise std для random init grid.
pub const INIT_STATE_NOISE_STD: f32 = 0.1;

/// Soul seed used для **task-generator** NCAs (различен от target's soul, чтобы
/// task NCAs не sharing target's identity scaffold).
pub const TASK_SOUL_SEED: f32 = 0.5;

// ─── SyntheticNCATrajectory ──────────────────────────────────────────────────

/// One synthetic task — trajectory of grid states produced by random-rule NCA.
/// Stored as full grids (height × width × n_total_channels) per step.
#[derive(Clone, Debug)]
pub struct SyntheticNCATrajectory {
    pub trajectory: Vec<Array3<f32>>,
    pub grid_height: usize,
    pub grid_width: usize,
    pub n_total_channels: usize,
    pub n_state_channels: usize,
    pub n_identity_channels: usize,
    /// Wave 1 #2 fix (CRITICAL): number of goal channels in the underlying
    /// NCA layout. Layout = [identity (n_id)] + [goal (n_goal)] + [state
    /// (n_state)]. Default 0 for goal-free tasks; non-zero when the rule NCA
    /// was built via `NCAReasoning::new_with_goals` so state slicing skips
    /// past the goal block instead of corrupting it.
    pub n_goal_channels: usize,
    pub n_steps: usize,
}

impl SyntheticNCATrajectory {
    /// Channel offset where state channels start. Mirrors
    /// `NCAReasoning::state_offset()`.
    #[inline]
    fn state_offset(&self) -> usize {
        self.n_identity_channels + self.n_goal_channels
    }

    /// Extract state-channel slice for step `t`. Returns 3D view of state channels.
    ///
    /// Wave 1 #2 fix (CRITICAL): previously read from `n_id + ch`, silently
    /// reading from the goal block when n_goal_channels > 0 — pretraining
    /// would diverge because the «state» being learned was actually the goal
    /// vector. Now uses `state_offset()` correctly.
    pub fn state_at(&self, t: usize) -> Option<Array3<f32>> {
        if t >= self.trajectory.len() {
            return None;
        }
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let mut state = Array3::<f32>::zeros((self.grid_height, self.grid_width, n_state));
        for h in 0..self.grid_height {
            for w in 0..self.grid_width {
                for ch in 0..n_state {
                    state[[h, w, ch]] = self.trajectory[t][[h, w, state_off + ch]];
                }
            }
        }
        Some(state)
    }

    /// Compute central-region average state at step `t` — это target которое
    /// target_nca's read_output должен matchать.
    ///
    /// Wave 1 #2 fix: uses `state_offset()` so goal-conditioned trajectories
    /// don't leak goal vectors into the state-prediction target.
    pub fn central_output_at(&self, t: usize) -> Option<Array1<f32>> {
        if t >= self.trajectory.len() {
            return None;
        }
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let cy = self.grid_height / 2;
        let cx = self.grid_width / 2;
        let mut out = Array1::<f32>::zeros(n_state);
        let mut count = 0_usize;
        for dh in -2_isize..=2 {
            for dw in -2_isize..=2 {
                let h = (cy as isize + dh) as usize;
                let w = (cx as isize + dw) as usize;
                if h >= self.grid_height || w >= self.grid_width {
                    continue;
                }
                for ch in 0..n_state {
                    out[ch] += self.trajectory[t][[h, w, state_off + ch]];
                }
                count += 1;
            }
        }
        if count > 0 {
            Some(out / count as f32)
        } else {
            Some(out)
        }
    }
}

// ─── NCADynamicsPretrainer ───────────────────────────────────────────────────

/// Generator of synthetic NCA tasks + pretraining loop.
///
/// Substrate's target NCA exposed к этим synthetic tasks приобретает priors
/// для **dynamic rule inference**. Это core reasoning capability — given
/// partial observation of a rule's effects, infer the rule. Substrate's
/// runtime NCA becomes faster convergent (Lee 2603.10055 показал 1.6× speedup)
/// и более sample-efficient на real tasks.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NCADynamicsPretrainer {
    pub grid_height: usize,
    pub grid_width: usize,
    pub n_state_channels: usize,
    /// Number of trajectory steps в каждом synthetic task.
    pub trajectory_steps: usize,
    /// Telemetry
    pub total_tasks_generated: u64,
    pub total_pretrain_steps: u64,
    pub total_pretrain_errors: f64,
}

impl NCADynamicsPretrainer {
    pub fn new(grid_height: usize, grid_width: usize, n_state_channels: usize) -> Self {
        Self {
            grid_height,
            grid_width,
            n_state_channels,
            trajectory_steps: DEFAULT_TRAJECTORY_STEPS,
            total_tasks_generated: 0,
            total_pretrain_steps: 0,
            total_pretrain_errors: 0.0,
        }
    }

    /// Generate one synthetic task. Creates fresh NCA с random init weights,
    /// random init state grid, runs trajectory_steps, returns full trajectory.
    pub fn generate_task<R: Rng + ?Sized>(&mut self, rng: &mut R) -> SyntheticNCATrajectory {
        // Create rule NCA с unique random weights (constructor randomizes)
        let mut rule_nca = NCAReasoning::new(
            self.grid_height,
            self.grid_width,
            self.n_state_channels,
            TASK_SOUL_SEED,
        );

        // Seed grid с small random Gaussian noise (state channels only)
        let normal = Normal::new(0.0_f64, INIT_STATE_NOISE_STD as f64).expect("Normal");
        let state_off = rule_nca.state_offset();
        for h in 0..self.grid_height {
            for w in 0..self.grid_width {
                for ch in 0..self.n_state_channels {
                    rule_nca.grid[[h, w, state_off + ch]] = normal.sample(rng) as f32;
                }
            }
        }

        // Record trajectory.
        // Wave 1 #2 fix: n_total derives from the rule NCA's actual layout
        // (identity + goal + state) so goal-conditioned tasks slice correctly.
        let n_goal = rule_nca.n_goal_channels;
        let n_total = N_IDENTITY_CHANNELS + n_goal + self.n_state_channels;
        let mut trajectory = Vec::with_capacity(self.trajectory_steps + 1);
        trajectory.push(rule_nca.grid.clone());
        for _ in 0..self.trajectory_steps {
            rule_nca.step(rng);
            trajectory.push(rule_nca.grid.clone());
        }

        self.total_tasks_generated += 1;

        SyntheticNCATrajectory {
            trajectory,
            grid_height: self.grid_height,
            grid_width: self.grid_width,
            n_total_channels: n_total,
            n_state_channels: self.n_state_channels,
            n_identity_channels: N_IDENTITY_CHANNELS,
            n_goal_channels: n_goal,
            n_steps: self.trajectory_steps,
        }
    }

    /// Single pretraining pass: generate task, train target NCA to predict
    /// next-state transitions across whole trajectory.
    ///
    /// `target` — Polaris's NCA which learns from synthetic tasks.
    /// `lr` — learning rate для local PC updates.
    /// Returns average error magnitude across trajectory.
    pub fn pretrain_one_task<R: Rng + ?Sized>(
        &mut self,
        target: &mut NCAReasoning,
        lr: f32,
        rng: &mut R,
    ) -> f32 {
        // Dimensions must match target
        if target.height != self.grid_height
            || target.width != self.grid_width
            || target.n_state_channels != self.n_state_channels
        {
            return 0.0;
        }
        let trajectory = self.generate_task(rng);

        let mut total_error = 0.0_f32;
        let mut n_transitions = 0;

        // Iterate consecutive pairs (s_t, s_{t+1})
        for t in 0..trajectory.n_steps {
            // Load s_t into target's state channels
            let state_t = match trajectory.state_at(t) {
                Some(s) => s,
                None => continue,
            };
            let state_off = target.state_offset();
            for h in 0..self.grid_height {
                for w in 0..self.grid_width {
                    for ch in 0..self.n_state_channels {
                        target.grid[[h, w, state_off + ch]] = state_t[[h, w, ch]];
                    }
                }
            }

            // Step target NCA once (its prediction of next state)
            target.step(rng);

            // Compute training target = s_{t+1} central output
            let target_output = match trajectory.central_output_at(t + 1) {
                Some(o) => o,
                None => continue,
            };

            // Local PC update — positive modulation (learn the dynamic)
            let err = target.learn_local(&target_output, lr, 1.0);
            total_error += err;
            n_transitions += 1;
        }

        self.total_pretrain_steps += 1;
        let avg_err = if n_transitions > 0 {
            total_error / n_transitions as f32
        } else {
            0.0
        };
        self.total_pretrain_errors += avg_err as f64;
        avg_err
    }

    /// Pretrain target over multiple tasks. Returns average error across все tasks.
    pub fn pretrain_n_tasks<R: Rng + ?Sized>(
        &mut self,
        target: &mut NCAReasoning,
        n_tasks: usize,
        lr: f32,
        rng: &mut R,
    ) -> f32 {
        let mut total_err = 0.0_f32;
        for _ in 0..n_tasks {
            total_err += self.pretrain_one_task(target, lr, rng);
        }
        if n_tasks > 0 {
            total_err / n_tasks as f32
        } else {
            0.0
        }
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> NCADynamicsPretrainerStats {
        let avg_err = if self.total_pretrain_steps > 0 {
            (self.total_pretrain_errors / self.total_pretrain_steps as f64) as f32
        } else {
            0.0
        };
        NCADynamicsPretrainerStats {
            grid_h: self.grid_height,
            grid_w: self.grid_width,
            n_state_channels: self.n_state_channels,
            trajectory_steps: self.trajectory_steps,
            total_tasks_generated: self.total_tasks_generated,
            total_pretrain_steps: self.total_pretrain_steps,
            avg_pretrain_error: avg_err,
        }
    }
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NCADynamicsPretrainerStats {
    pub grid_h: usize,
    pub grid_w: usize,
    pub n_state_channels: usize,
    pub trajectory_steps: usize,
    pub total_tasks_generated: u64,
    pub total_pretrain_steps: u64,
    pub avg_pretrain_error: f32,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn new_pretrainer_zero_telemetry() {
        let p = NCADynamicsPretrainer::new(8, 8, 16);
        assert_eq!(p.total_tasks_generated, 0);
        assert_eq!(p.total_pretrain_steps, 0);
        assert_eq!(p.trajectory_steps, DEFAULT_TRAJECTORY_STEPS);
    }

    #[test]
    fn generate_task_produces_trajectory() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let task = p.generate_task(&mut rng);
        assert_eq!(task.trajectory.len(), DEFAULT_TRAJECTORY_STEPS + 1);
        assert_eq!(task.n_steps, DEFAULT_TRAJECTORY_STEPS);
        assert_eq!(task.grid_height, 8);
        assert_eq!(task.n_state_channels, 16);
        assert_eq!(p.total_tasks_generated, 1);
    }

    #[test]
    fn task_grids_evolve_through_trajectory() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let task = p.generate_task(&mut rng);
        // First and last grids должны differ (NCA evolved)
        let mut differ = false;
        for h in 0..8 {
            for w in 0..8 {
                for ch in 0..16 {
                    let off = N_IDENTITY_CHANNELS;
                    let v0 = task.trajectory[0][[h, w, off + ch]];
                    let vlast = task.trajectory[task.n_steps][[h, w, off + ch]];
                    if (v0 - vlast).abs() > 1e-3 {
                        differ = true;
                    }
                }
            }
        }
        assert!(differ, "trajectory should evolve over time");
    }

    #[test]
    fn state_at_returns_correct_shape() {
        let mut rng = StdRng::seed_from_u64(13);
        let mut p = NCADynamicsPretrainer::new(6, 6, 12);
        let task = p.generate_task(&mut rng);
        let s = task.state_at(0).unwrap();
        assert_eq!(s.shape(), &[6, 6, 12]);
    }

    #[test]
    fn central_output_at_returns_n_state_dim() {
        let mut rng = StdRng::seed_from_u64(17);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let task = p.generate_task(&mut rng);
        let out = task.central_output_at(5).unwrap();
        assert_eq!(out.len(), 16);
    }

    #[test]
    fn pretrain_one_task_returns_finite_error() {
        let mut rng = StdRng::seed_from_u64(19);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let mut target = NCAReasoning::new(8, 8, 16, 0.42);
        let err = p.pretrain_one_task(&mut target, 0.01, &mut rng);
        assert!(err.is_finite());
        assert!(err >= 0.0);
        assert_eq!(p.total_pretrain_steps, 1);
    }

    #[test]
    fn pretrain_target_identity_invariant() {
        // Critical test — pretraining should NOT corrupt target's identity
        // channels (they're invariant scaffold).
        let mut rng = StdRng::seed_from_u64(23);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let mut target = NCAReasoning::new(8, 8, 16, 0.33);

        let mut identity_before: Vec<f32> = Vec::new();
        for h in 0..8 {
            for w in 0..8 {
                identity_before.push(target.grid[[h, w, 0]]);
            }
        }

        p.pretrain_n_tasks(&mut target, 3, 0.01, &mut rng);

        let mut identity_after: Vec<f32> = Vec::new();
        for h in 0..8 {
            for w in 0..8 {
                identity_after.push(target.grid[[h, w, 0]]);
            }
        }

        for (a, b) in identity_before.iter().zip(identity_after.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "identity drift during pretraining: {} → {}",
                a,
                b
            );
        }
    }

    #[test]
    fn pretrain_dim_mismatch_safe() {
        let mut rng = StdRng::seed_from_u64(29);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let mut wrong_target = NCAReasoning::new(4, 4, 8, 0.5); // wrong dims
        let err = p.pretrain_one_task(&mut wrong_target, 0.01, &mut rng);
        assert_eq!(err, 0.0);
        // Не обновлял telemetry потому что dim mismatch
        assert_eq!(p.total_pretrain_steps, 0);
    }

    #[test]
    fn pretrain_n_tasks_accumulates_telemetry() {
        let mut rng = StdRng::seed_from_u64(31);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let mut target = NCAReasoning::new(8, 8, 16, 0.5);
        p.pretrain_n_tasks(&mut target, 5, 0.005, &mut rng);
        assert_eq!(p.total_tasks_generated, 5);
        assert_eq!(p.total_pretrain_steps, 5);
    }

    #[test]
    fn stats_reflect_pretraining_progress() {
        let mut rng = StdRng::seed_from_u64(37);
        let mut p = NCADynamicsPretrainer::new(8, 8, 16);
        let mut target = NCAReasoning::new(8, 8, 16, 0.5);
        p.pretrain_n_tasks(&mut target, 3, 0.01, &mut rng);
        let s = p.stats();
        assert_eq!(s.total_pretrain_steps, 3);
        assert!(s.avg_pretrain_error.is_finite());
    }

    #[test]
    fn serde_roundtrip() {
        let p = NCADynamicsPretrainer::new(8, 8, 16);
        let json = serde_json::to_string(&p).expect("serialize");
        let restored: NCADynamicsPretrainer = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.grid_height, 8);
        assert_eq!(restored.trajectory_steps, DEFAULT_TRAJECTORY_STEPS);
    }

    // ── Wave 1 #2 — goal-channel offset fix ───────────────────────────────────

    #[test]
    fn trajectory_state_at_uses_goal_offset() {
        // Manually build a trajectory frame with goal-conditioned layout:
        // channels = [identity (4)] + [goal (3)] + [state (5)] = 12 total.
        // Fill goal block with sentinel +9.0, state block with sentinel -7.0.
        // Verify state_at reads only the state block.
        use ndarray::Array3;
        let n_id = N_IDENTITY_CHANNELS; // 4
        let n_goal = 3;
        let n_state = 5;
        let n_total = n_id + n_goal + n_state;
        let h = 4;
        let w = 4;
        let mut frame = Array3::<f32>::zeros((h, w, n_total));
        for r in 0..h {
            for c in 0..w {
                for g in 0..n_goal {
                    frame[[r, c, n_id + g]] = 9.0;
                }
                for s in 0..n_state {
                    frame[[r, c, n_id + n_goal + s]] = -7.0;
                }
            }
        }
        let traj = SyntheticNCATrajectory {
            trajectory: vec![frame],
            grid_height: h,
            grid_width: w,
            n_total_channels: n_total,
            n_state_channels: n_state,
            n_identity_channels: n_id,
            n_goal_channels: n_goal,
            n_steps: 0,
        };
        let state = traj.state_at(0).expect("state_at should return Some");
        for r in 0..h {
            for c in 0..w {
                for s in 0..n_state {
                    assert!(
                        (state[[r, c, s]] - -7.0).abs() < 1e-6,
                        "state_at читает state block, not goal block; got {} at ({},{},{})",
                        state[[r, c, s]],
                        r,
                        c,
                        s
                    );
                }
            }
        }
    }

    #[test]
    fn trajectory_central_output_uses_goal_offset() {
        use ndarray::Array3;
        let n_id = N_IDENTITY_CHANNELS;
        let n_goal = 2;
        let n_state = 3;
        let n_total = n_id + n_goal + n_state;
        let h = 8;
        let w = 8;
        let mut frame = Array3::<f32>::zeros((h, w, n_total));
        for r in 0..h {
            for c in 0..w {
                for g in 0..n_goal {
                    frame[[r, c, n_id + g]] = 11.0; // goal sentinel
                }
                for s in 0..n_state {
                    frame[[r, c, n_id + n_goal + s]] = 0.5; // state sentinel
                }
            }
        }
        let traj = SyntheticNCATrajectory {
            trajectory: vec![frame],
            grid_height: h,
            grid_width: w,
            n_total_channels: n_total,
            n_state_channels: n_state,
            n_identity_channels: n_id,
            n_goal_channels: n_goal,
            n_steps: 0,
        };
        let out = traj.central_output_at(0).expect("Some");
        for ch in 0..n_state {
            assert!(
                (out[ch] - 0.5).abs() < 1e-6,
                "central_output reads state block, not goal; got {} for ch={}",
                out[ch],
                ch
            );
        }
    }
}
