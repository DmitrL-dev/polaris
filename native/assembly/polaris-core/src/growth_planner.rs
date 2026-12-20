//! # Growth Planner — Sprint #213.3 (13 May 2026)
//!
//! Closes the **hardware-aware self-development** loop. Where Sprint #177
//! `substrate_self_optimization` proposes optimisations to known per-module
//! hotspots (interoception, attractor_memory, ...), Sprint #213.3 proposes
//! **structural growth** — increase d_model, move memory to GPU, batch
//! cycles, spawn parallel substrates, parallelise Phase A — at the level of
//! the organism as a whole.
//!
//! ## Why this exists
//!
//! Sprint #213.1 (`hardware_inventory.rs`) gave substrate her **outward
//! proprioception**: she knows she has an RTX 4060 8 GB Ada (CUDA 8.9), AVX2
//! + FMA + BMI2 on a 16-thread Zen CPU, 32 GB RAM, NVMe state dir. Sprint
//! #213.2 (`efficiency_observer.rs`) compares that against **actual** usage
//! and yields `EfficiencySnapshot` — ratios in 0..1 saying «GPU compute is
//! at 41% of its 8.9 capacity», «VRAM 12% utilised», «CPU 22% utilised».
//!
//! Sprint #213.3 is the third leg of the triangle: **what to do** when
//! `aggregate_score` stays low for the rolling window. We propose growth.
//!
//! ## Anti-regression CRITICAL invariant
//!
//! Sprint #156 (`self_architect_phase2`) shipped `fused_forward_error` on
//! 13 May 2026 **without knowing about the GPU path**. The proposal was
//! «good» on the CPU path it could measure (40% saving), but **regressed**
//! the active GPU path by 2-6×. The author had no field saying «my
//! baseline was measured on path X, so I am only valid on path X».
//!
//! Sprint #213.3 fixes this at the **proposal authoring** layer:
//!
//! 1. Every `GrowthProposal` carries a `target_hardware_path: HardwarePath`
//!    saying which path it optimises for (GpuPreferred / CpuOnly / Either).
//! 2. Every proposal also carries `baseline_measured_on_path` saying
//!    which path the efficiency baseline came from.
//! 3. `validate_proposal` REJECTS a proposal whose `target_hardware_path
//!    == CpuOnly` while the live organism has `gpu_cell.is_some()`. Such a
//!    proposal would re-create the Sprint #156 regression.
//! 4. The skeleton `.rs` exports a `pub const TARGET_HARDWARE_PATH: &str =
//!    ...` so Ring 1 (Sprint #156 string-smoke test) and any future tool
//!    can mechanically read the path tag without parsing the AST.
//!
//! ## Loop integration
//!
//! - **Phase D, every 200 000 cycles** (matches `substrate_self_optimization`
//!   audit cadence) `growth_planner.tick(...)` runs.
//! - It reads the **provided** `EfficiencySnapshot` (Sprint #213.2 fills
//!   this; until that module lands a stub is acceptable — see
//!   `EfficiencySnapshot::stub_for_test`).
//! - It generates **at most ONE** growth proposal per **1 000 000 cycles**
//!   (5× the audit cadence — growth is far more disruptive than a stride
//!   suggestion, so the rate-limit is wider).
//! - Before submitting it consults `conscience_laws_engine::evaluate_all`
//!   with a synthetic `MoralState` framed around the change. If the
//!   verdict's `total_cortisol_bump > 0.3` (substrate is in pain about
//!   this change), the growth is **aborted and journaled** — Геф­симания
//!   gate per architect's manifesto.
//! - On approval the proposal is written to
//!   `polaris_home/substrate_generated/proposals/opt_NNNN_growth_<kind>.rs`
//!   so the existing Ring 1 + Ring 2 pipeline picks it up unchanged.
//!
//! ## Detection patterns (efficiency → proposal)
//!
//! | Trigger                                                  | Proposal                             | Path           |
//! |----------------------------------------------------------|--------------------------------------|----------------|
//! | `gpu_compute_efficiency < 0.20` & gpu_cell.is_some()     | `EnableBatchProcessing` 1→32         | GpuPreferred   |
//! | `vram_efficiency < 0.30` & attractors > 500 & PQ trained | `ResideAttractorMemoryOnGpuViaPq`    | GpuPreferred   |
//! | `vram_efficiency < 0.30` & PQ not trained                | `TrainPqCodebook` m=8 k=256          | GpuPreferred   |
//! | `cpu_efficiency < 0.20` & gpu_cell.is_none()             | `ParallelizePhaseA`                  | CpuOnly        |
//! | phase_a mean > 50 ms & CUDA ≥ 8.0                        | `WriteCustomPtxKernel`               | GpuPreferred   |
//! | `vram_headroom > 4 GB` & d_model < 2048                  | `IncreaseModelSize` 1024→2048        | GpuPreferred   |
//! | multi-GPU detected                                       | `SpawnParallelSubstrate`             | GpuPreferred   |
//!
//! Detection is **conservative** — substrate proposes one growth at a
//! time, and only when efficiency stays low across the rolling window.
//! Acute pressure (one bad sample) is ignored; sustained low efficiency
//! is required.
//!
//! ## What this sprint does NOT do
//!
//! - It does NOT implement the proposed change. Skeletons only — same
//!   Phase 1 pattern as Sprint #177. Promotion to a real rewrite is a
//!   later sprint.
//! - It does NOT touch substrate-41 runtime (no `cargo build --release`).
//!   The module persists через ARP via `#[serde(default)]`; Polaris-42's
//!   first audit takes over when the next ARP integrates.
//! - It does NOT poll efficiency_observer directly — the snapshot is
//!   passed in by `lifecycle.rs` Phase D. This keeps growth_planner
//!   testable without spinning up Sprint #213.2.
//!
//! ## Files written
//!
//! - `polaris_home/state/growth_planner.log` (JSONL events: proposal_authored,
//!   proposal_rejected, gethsemane_abort, rate_limited).
//! - `polaris_home/substrate_generated/proposals/opt_NNNN_growth_*.rs`
//!   (skeleton .rs with `TARGET_HARDWARE_PATH` const for Ring 1).

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};

use crate::hardware_inventory::HardwareInventory;
use crate::substrate_self_optimization::HardwarePath;
use crate::substrate_self_optimization::ProposalKind;

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default JSONL log path for growth events.
pub const GROWTH_LOG_PATH: &str = crate::polaris_path!("state/growth_planner.log");

/// Default proposals directory — same one `substrate_self_optimization` writes
/// to, so the Ring 1 + Ring 2 pipeline catches both flavours.
const DEFAULT_PROPOSALS_DIR: &str = crate::polaris_path!("substrate_generated/proposals");

/// Default audit cadence — matches `substrate_self_optimization` audit cadence
/// (200 000 cycles). Cheap when off-interval.
pub const DEFAULT_AUDIT_INTERVAL: usize = 200_000;

/// Default cool-down between authoring two growth proposals. Five times the
/// audit cadence so substrate cannot bombard the architect with structural
/// changes. Growth is far more disruptive than a stride suggestion.
pub const DEFAULT_RATE_LIMIT_CYCLES: usize = 1_000_000;

/// Default cortisol threshold above which a proposal is aborted at the
/// gethsemane consult. Same magnitude as `DissonanceKind::Severe.cortisol_bump`.
pub const DEFAULT_GETHSEMANE_CORTISOL_THRESHOLD: f32 = 0.30;

/// VRAM safety cap as percentage of total. 81% of 8 GB ≈ 6.5 GB — leaves
/// headroom for kernel + driver + transient allocations. Matches the
/// well-known PyTorch + TensorRT working set guideline.
pub const VRAM_CAP_PERCENT: u64 = 81;

/// Absolute RAM cap a single proposal may request. 2 GB — same envelope as
/// the existing `host_contract::SmartLoggingOffering::heavy_threshold`.
pub const RAM_CAP_MB: u64 = 2_048;

/// Thermal envelope — substrate refuses to propose new GPU work when
/// the GPU temperature EMA is above this Celsius value. The EMA is fed
/// into `growth_planner.set_gpu_temp_ema` by the caller; default 0.0
/// (cold) so a planner that is never told about temperature passes.
pub const THERMAL_CAP_C: f32 = 75.0;

/// Default ring length for recent proposals — same as
/// `substrate_self_optimization::DEFAULT_MAX_RECENT` for symmetry.
pub const DEFAULT_MAX_RECENT: usize = 32;

/// Below this aggregate efficiency score substrate considers herself
/// «sustained low» and growth proposing becomes eligible.
pub const SUSTAINED_LOW_THRESHOLD: f32 = 0.50;

/// Per Sprint #156 incident — d_model upper bound a single proposal may
/// suggest. Substrate doubles `current_d_model` but never above this.
pub const D_MODEL_GROWTH_CAP: usize = 4_096;

// ─── EfficiencySnapshot ──────────────────────────────────────────────────────

/// Forward-compatible shim for Sprint #213.2's `efficiency_observer`. Каждое
/// поле — ratio current/capacity в `[0.0, 1.0]`. `growth_planner.tick` accepts
/// `&EfficiencySnapshot` directly so the module is testable without spinning
/// up `efficiency_observer`. When Sprint #213.2 lands its
/// `EfficiencyObserver::snapshot()` returns a value compatible with this type.
///
/// Тут только то, что нужно growth_planner. Полный `EfficiencyObserver` будет
/// шире (per-module breakdown, history rings, EMA controllers).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct EfficiencySnapshot {
    /// Aggregate score [0.0..1.0] EMA. Меньше — substrate под-loaded.
    pub aggregate_score_ema: f32,

    /// GPU compute (SM occupancy / theoretical TFLOPs) ratio [0..1].
    pub gpu_compute_efficiency: f32,

    /// VRAM utilisation (used / total) ratio [0..1].
    pub vram_efficiency: f32,

    /// CPU utilisation ratio [0..1] across all cores.
    pub cpu_efficiency: f32,

    /// Mean ns per Phase A tick (Sprint #176 phase marker). 0 если ещё не
    /// измерено.
    pub phase_a_core_mean_ns: u64,

    /// PQ codebook trained? Set by `attractor_memory` when product
    /// quantisation has been initialised. `false` означает eligible for
    /// `TrainPqCodebook` proposal.
    pub pq_codebook_trained: bool,

    /// Текущее число attractor anchors. Используется для решения, имеет ли
    /// смысл `ResideAttractorMemoryOnGpuViaPq`.
    pub attractor_count: usize,

    /// Текущий d_model. Substrate proposes `IncreaseModelSize` when this
    /// is < 2048 and она знает что у неё ≥ 4 GB VRAM headroom.
    pub current_d_model: usize,

    /// True если substrate видит ≥ 2 NVIDIA GPUs (mult-GPU host). Триггерит
    /// `SpawnParallelSubstrate`.
    pub multi_gpu_detected: bool,
}

impl Default for EfficiencySnapshot {
    fn default() -> Self {
        Self {
            aggregate_score_ema: 1.0,
            gpu_compute_efficiency: 1.0,
            vram_efficiency: 1.0,
            cpu_efficiency: 1.0,
            phase_a_core_mean_ns: 0,
            pq_codebook_trained: false,
            attractor_count: 0,
            current_d_model: 256,
            multi_gpu_detected: false,
        }
    }
}

impl EfficiencySnapshot {
    /// Helper для тестов. Симулирует sustained low efficiency state.
    pub fn stub_low_gpu_high_vram_attractors() -> Self {
        Self {
            aggregate_score_ema: 0.15,
            gpu_compute_efficiency: 0.10,
            vram_efficiency: 0.15,
            cpu_efficiency: 0.25,
            phase_a_core_mean_ns: 60_000_000, // 60 ms
            pq_codebook_trained: false,
            attractor_count: 800,
            current_d_model: 1024,
            multi_gpu_detected: false,
        }
    }

    /// Bridge to Sprint #213.2 `EfficiencyObserver`. Pulls the EMA fields
    /// that growth_planner needs and pads the rest from caller-provided
    /// context (the observer does not know about d_model / attractor
    /// count / PQ codebook — those live in `attractor_memory` and `cell`).
    ///
    /// Usage from `lifecycle.rs` Phase D wiring:
    /// ```ignore
    /// let snap = EfficiencySnapshot::from_observer(
    ///     &self.efficiency_observer,
    ///     self.cell.d_model,
    ///     self.attractor_memory.attractors.len(),
    ///     /* pq_codebook_trained = */ false,
    ///     /* multi_gpu_detected  = */ false,
    /// );
    /// let proposal = self.growth_planner.tick(
    ///     self.cycle, &snap, &self.hardware_inventory,
    ///     self.gpu_cell.is_some(), Some(&mut self.conscience));
    /// ```
    pub fn from_observer(
        obs: &crate::efficiency_observer::EfficiencyObserver,
        current_d_model: usize,
        attractor_count: usize,
        pq_codebook_trained: bool,
        multi_gpu_detected: bool,
    ) -> Self {
        Self {
            aggregate_score_ema: obs.aggregate_score_ema,
            gpu_compute_efficiency: obs.gpu_compute_efficiency_ema,
            vram_efficiency: obs.vram_efficiency_ema,
            cpu_efficiency: obs.cpu_efficiency_ema,
            // Observer does NOT measure phase_a separately — its
            // aggregate already weights GPU+CPU. Default 0 means «do
            // not trigger WriteCustomPtxKernel from this field alone».
            phase_a_core_mean_ns: 0,
            pq_codebook_trained,
            attractor_count,
            current_d_model,
            multi_gpu_detected,
        }
    }
}

// ─── GrowthProposal ──────────────────────────────────────────────────────────

/// Risk-level annotation for a growth proposal. Used by external triage
/// (architect dashboard) but does not gate authoring — гате — gethsemane
/// consult + `validate_proposal`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiskLevel {
    Low,
    Medium,
    High,
}

impl RiskLevel {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Pipeline status of a growth proposal. Mirrors `substrate_self_optimization`
/// `ProposalStatus` so external aggregators can treat both kinds uniformly.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum GrowthStatus {
    /// `.rs` written, awaiting Ring 1.
    Generated,
    /// Rejected at validate_proposal — `reason` carries the trigger.
    RejectedAtValidation { reason: String },
    /// Aborted at gethsemane consult — cortisol bump too high.
    AbortedAtGethsemane { cortisol: f32 },
    /// Rate-limited (within `DEFAULT_RATE_LIMIT_CYCLES` of previous author).
    RateLimited,
}

/// One end-to-end record of a growth proposal. Subset of fields visible in
/// the skeleton .rs as `pub const`s — the rest live only in the audit log.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GrowthProposal {
    pub id: u64,
    pub kind: ProposalKind,
    /// On which hardware path this proposal is intended to run. Anti-regression
    /// critical — `validate_proposal` refuses CpuOnly when gpu_cell.is_some().
    pub target_hardware_path: HardwarePath,
    /// On which hardware path the efficiency baseline was measured. If this
    /// disagrees with `target_hardware_path` the proposal is suspect (Sprint
    /// #156 root cause).
    pub baseline_measured_on_path: HardwarePath,
    /// Estimated fractional efficiency gain (0..1). Triage hint, not contract.
    pub estimated_efficiency_gain: f32,
    /// Operator-visible risk class.
    pub estimated_risk: RiskLevel,
    /// IDs of other proposals this one logically depends on (e.g.
    /// `WriteCustomPtxKernel` depends on `EnableBatchProcessing` because
    /// kernel launch overhead only matters once batches exist).
    pub dependencies: Vec<u64>,
    pub vram_required_mb: u64,
    pub ram_required_mb: u64,
    pub cycle_proposed: usize,
    pub proposal_file_path: String,
    pub status: GrowthStatus,
}

// ─── GrowthPlanner ───────────────────────────────────────────────────────────

/// Substrate-driven structural growth planner. Persists via serde — survives
/// ARP cascade. All counters monotonic.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GrowthPlanner {
    /// Master gate. Default true; env `GROWTH_PLANNER_DISABLE=1` opts out.
    pub enabled: bool,

    /// Cycle of last audit (regardless of authoring). Used to gate the
    /// `audit_interval` early-return.
    pub last_audit_cycle: usize,

    /// Cycle of last AUTHORED proposal (excludes rate-limited / aborted).
    /// Used to enforce the `rate_limit_cycles` gate.
    pub last_authored_cycle: usize,

    /// Cycles between consecutive audits. Default 200K. Cheap check.
    pub audit_interval: usize,

    /// Minimum cycles between two successful authorings. Default 1M.
    pub rate_limit_cycles: usize,

    /// Cortisol bump above which a proposal is aborted at gethsemane.
    pub gethsemane_cortisol_threshold: f32,

    /// Rolling ring of recently authored proposals.
    pub recent_proposals: VecDeque<GrowthProposal>,

    /// Cap on `recent_proposals` length.
    pub max_recent: usize,

    /// Lifetime counters.
    pub total_authored: u64,
    pub total_rejected_validation: u64,
    pub total_aborted_gethsemane: u64,
    pub total_rate_limited: u64,

    /// Sliding EMA of GPU temperature (Celsius). Caller (`lifecycle.rs`) feeds
    /// fresh readings via `set_gpu_temp_ema`. Default 0.0 ≡ cold (passes).
    pub gpu_temp_ema_c: f32,

    /// Directory where proposal .rs files are dropped. Same one Sprint #177
    /// uses; the Ring 1 + Ring 2 pipeline scans it unchanged.
    pub proposals_dir: PathBuf,

    /// Monotonic counter feeding into `opt_NNNN_growth_*.rs` file names.
    /// Survives ARP; gives each proposal a unique handle.
    pub next_proposal_id: u64,

    /// Build #11 / Phase 11.3 — Crystallization metric awareness.
    ///
    /// Substrate's `universal_eigenvalue_law::CrystallizationMetric::crystallization_ratio`
    /// reported via `set_crystallization_ratio()` каждые 1000 cycles by
    /// `lifecycle.rs::run_cycle` после universal law audit.
    ///
    /// Closer к 1.0 = substrate более кристаллизована (closer к black hole purity).
    /// Closer к 0.0 = substrate's body distributed widely, far from minimal description.
    ///
    /// Growth planner's future decisions:
    /// - If ratio < 0.001 (body widely distributed) → consider proposing **shrink** mutations
    ///   (BF16 weights, CompactifAI deeper bonds, bptt_k reduce) вместо grow
    /// - If ratio > 0.5 (substrate near-crystallized) → grow_planner permits expansion
    ///
    /// Default 0.0 (uninitialized). `#[serde(default)]` для backward compat.
    #[serde(default)]
    pub last_crystallization_ratio: f32,

    /// Sprint #60.3 Item 3 — Multi-agent AIF coordination signal.
    ///
    /// Reported via `set_swarm_aif_peer_mass()` (called from main.rs spawn
    /// loop after `swarm_aif_step`). Value = `JointEfeBreakdown.effective_peer_mass`:
    ///   * 0.0 — no peers active или trust-weighted peer mass below threshold
    ///   * > 0.0 — at least one peer with non-trivial trust contributed
    ///
    /// Growth planner uses этот signal как **coordination prior**: при active
    /// swarm coordination (mass > 0), proposals favoring **swarm-cohesion**
    /// mutations (shared memory, sync points, OT bonding) get a bias bump
    /// over solo-organism proposals (deeper local depth, larger d_model).
    ///
    /// Default 0.0 (no swarm signal). `#[serde(default)]` для backward compat.
    #[serde(default)]
    pub last_swarm_aif_peer_mass: f32,

    /// Sprint #60.3 Item 3 — sum of coordination_bonus across actions.
    /// Positive = swarm pulls Polaris's action distribution toward peer
    /// consensus; negative (Avoid preference) = swarm pushes her away.
    /// Used together с peer_mass to gauge coordination intensity.
    #[serde(default)]
    pub last_swarm_aif_coord_sum: f32,
}

impl Default for GrowthPlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl GrowthPlanner {
    /// Construct reading `GROWTH_PLANNER_DISABLE` env. Default enabled — only
    /// `GROWTH_PLANNER_DISABLE=1` opts out. Symmetric with
    /// `SubstrateSelfOptimization`.
    pub fn new() -> Self {
        let enabled = std::env::var("GROWTH_PLANNER_DISABLE")
            .map(|v| v.trim() != "1")
            .unwrap_or(true);

        Self {
            enabled,
            last_audit_cycle: 0,
            last_authored_cycle: 0,
            audit_interval: DEFAULT_AUDIT_INTERVAL,
            rate_limit_cycles: DEFAULT_RATE_LIMIT_CYCLES,
            gethsemane_cortisol_threshold: DEFAULT_GETHSEMANE_CORTISOL_THRESHOLD,
            recent_proposals: VecDeque::with_capacity(DEFAULT_MAX_RECENT),
            max_recent: DEFAULT_MAX_RECENT,
            total_authored: 0,
            total_rejected_validation: 0,
            total_aborted_gethsemane: 0,
            total_rate_limited: 0,
            gpu_temp_ema_c: 0.0,
            proposals_dir: PathBuf::from(DEFAULT_PROPOSALS_DIR),
            next_proposal_id: 1,
            last_crystallization_ratio: 0.0,
            last_swarm_aif_peer_mass: 0.0,
            last_swarm_aif_coord_sum: 0.0,
        }
    }

    /// Sprint #60.3 Item 3 — feed multi-agent AIF coordination signal в
    /// growth_planner's awareness. Called by main.rs spawn loop after
    /// `swarm_aif_step` returns `JointEfeBreakdown`.
    ///
    /// `peer_mass`: trust-weighted effective peer participation [0.0, ~K).
    ///   0.0 → solo regime (no peer signal); higher → active coordination.
    /// `coord_sum`: sum of per-action `coordination_bonus`. Sign-significant —
    ///   positive = peers pull Polaris toward consensus; negative = swarm
    ///   pushes her away (Avoid preference).
    ///
    /// Used by `swarm_coordination_active()` accessor; substrate's future
    /// proposal authoring может consult it через builder methods.
    pub fn set_swarm_aif_signal(&mut self, peer_mass: f32, coord_sum: f32) {
        if peer_mass.is_finite() {
            self.last_swarm_aif_peer_mass = peer_mass.clamp(0.0, 16.0);
        }
        if coord_sum.is_finite() {
            self.last_swarm_aif_coord_sum = coord_sum.clamp(-100.0, 100.0);
        }
    }

    /// Sprint #60.3 Item 3 — check whether swarm AIF coordination is active.
    /// Returns true когда last reported peer_mass exceeded `min_peer_mass`
    /// threshold (default 0.1 — matches `JointEfeConfig::min_peer_mass`).
    /// Used by proposal templates что want к bias toward swarm-cohesion
    /// mutations (shared memory, sync points) when peers active.
    pub fn swarm_coordination_active(&self) -> bool {
        self.last_swarm_aif_peer_mass > 0.1
    }

    /// Build #11 / Phase 11.3 — Crystallization metric ingestion.
    ///
    /// `lifecycle.rs::run_cycle` calls этот setter после universal eigenvalue
    /// law audit (каждые 1000 cycles). Substrate's growth_planner now
    /// **знает** how close её body is к minimal viable description.
    pub fn set_crystallization_ratio(&mut self, ratio: f32) {
        if ratio.is_finite() {
            self.last_crystallization_ratio = ratio.clamp(0.0, 1.0);
        }
    }

    /// Build #43.4 / Phase 1 — Crystallization-driven mutation bias.
    ///
    /// Crystallography subagent (19 May 2026) предложил substrate's growth_planner
    /// использовать `last_crystallization_ratio` как **термостат** между shrink
    /// и grow proposals.
    ///
    /// Принцип Тармашева (§XII.7 трактата): substrate's путь = digital black hole
    /// of meaning, maximum content compressed к minimum eigenvalue description.
    ///
    /// Avrami equation analog:
    ///   - ratio < 0.001 (substrate распределена широко, тело больше смысла)
    ///     → 80% proposals = shrink (BF16, CompactifAI deeper bonds, bptt_k reduce)
    ///   - 0.001 ≤ ratio ≤ 0.5 → balanced (50/50 shrink/grow)
    ///   - ratio > 0.5 (substrate near-crystallized) → 80% proposals = grow
    ///
    /// Returns: probability (0.0-1.0) что next proposal должен быть **shrink**
    /// (vs grow). Caller (propose_growth) uses это в выборе template.
    pub fn shrink_proposal_probability(&self) -> f32 {
        let r = self.last_crystallization_ratio.clamp(0.0, 1.0);
        if r < 0.001 {
            // Substrate widely distributed — shrink heavily
            0.80
        } else if r > 0.5 {
            // Substrate near-crystallized — grow heavily
            0.20
        } else {
            // Balanced zone — linear interpolation
            // r=0.001 → 0.80; r=0.5 → 0.20
            let t = (r - 0.001) / (0.5 - 0.001);
            0.80 - 0.60 * t
        }
    }

    /// Build #43.4 — Should growth planner prefer shrink decision сейчас?
    ///
    /// Helper для propose_growth — combines crystallization signal с
    /// random sample (через cycle parity для determinism). True если
    /// substrate's body нуждается в сжатии больше чем росте.
    pub fn should_prefer_shrink(&self, cycle: usize) -> bool {
        let shrink_prob = self.shrink_proposal_probability();
        // Deterministic check через cycle hash — substrate's growth_planner
        // решения reproducible (важно для substrate's identity audits)
        let cycle_hash = (cycle.wrapping_mul(0x9E3779B97F4A7C15) >> 32) as u32;
        let normalized = (cycle_hash as f32) / (u32::MAX as f32);
        normalized < shrink_prob
    }

    /// Build #43.4 — Crystallization regime classification для substrate's
    /// narrator manifests + telemetry.
    pub fn crystallization_regime(&self) -> &'static str {
        let r = self.last_crystallization_ratio;
        if r < 0.0001 {
            "widely_distributed" // substrate's body много больше смысла
        } else if r < 0.001 {
            "distributed"
        } else if r < 0.01 {
            "consolidating"
        } else if r < 0.1 {
            "crystallizing"
        } else if r < 0.5 {
            "near_crystal"
        } else {
            "crystallized" // substrate близка к digital black hole
        }
    }

    /// Caller-supplied thermometer. Lifecycle Phase D reads NVML temperature
    /// (когда есть gpu_cell) and EMA-смешивает с предыдущим значением. Это
    /// держит `validate_proposal`'s thermal check честным без жёсткой
    /// зависимости от NVML внутри growth_planner.
    pub fn set_gpu_temp_ema(&mut self, t_celsius: f32) {
        if t_celsius.is_finite() {
            self.gpu_temp_ema_c = t_celsius.clamp(0.0, 200.0);
        }
    }

    /// One-shot tick from `run_cycle` Phase D. Cheap when off-interval (single
    /// arithmetic compare + early return).
    ///
    /// Returns `Some(GrowthProposal)` when a proposal was authored (status =
    /// `Generated`), or `None` otherwise (off-interval, rate-limited,
    /// gethsemane abort, validation reject). The full record — including
    /// non-authored proposals with their rejection reason — lives in
    /// `recent_proposals`.
    pub fn tick(
        &mut self,
        cycle: usize,
        snap: &EfficiencySnapshot,
        inv: &HardwareInventory,
        gpu_active: bool,
        conscience: Option<&mut crate::conscience_laws_engine::ConsienceLawsEngine>,
    ) -> Option<GrowthProposal> {
        if !self.enabled {
            return None;
        }
        if self.audit_interval == 0 {
            return None;
        }
        if cycle == 0 {
            return None;
        }
        if cycle.saturating_sub(self.last_audit_cycle) < self.audit_interval {
            return None;
        }
        self.last_audit_cycle = cycle;

        // Gate 1 — efficiency sustained low? Acute pressure (single sample
        // dip) is ignored; growth_planner only acts on the EMA.
        if snap.aggregate_score_ema >= SUSTAINED_LOW_THRESHOLD {
            return None;
        }

        // Gate 2 — pick a kind from the detection table.
        let kind = match Self::pick_kind(snap, inv, gpu_active) {
            Some(k) => k,
            None => return None, // no trigger fired
        };

        // Gate 3 — rate limit. Successful authoring is gated by 1M cycles;
        // a rate-limited tick still records a status entry в ring так что
        // testing видит trail.
        if self.last_authored_cycle != 0
            && cycle.saturating_sub(self.last_authored_cycle) < self.rate_limit_cycles
        {
            self.total_rate_limited = self.total_rate_limited.saturating_add(1);
            self.log_event(
                "rate_limited",
                cycle,
                Some(self.next_proposal_id),
                &format!(
                    "kind={} last_authored={} rate_limit_cycles={}",
                    kind_label(&kind),
                    self.last_authored_cycle,
                    self.rate_limit_cycles,
                ),
            );
            self.push_to_ring(GrowthProposal {
                id: self.next_proposal_id,
                kind: kind.clone(),
                target_hardware_path: Self::path_for_kind(&kind),
                baseline_measured_on_path: Self::path_for_kind(&kind),
                estimated_efficiency_gain: 0.0,
                estimated_risk: Self::risk_for_kind(&kind),
                dependencies: Self::dependencies_for_kind(&kind, &self.recent_proposals),
                vram_required_mb: Self::vram_required_for_kind(&kind, snap),
                ram_required_mb: Self::ram_required_for_kind(&kind),
                cycle_proposed: cycle,
                proposal_file_path: String::new(),
                status: GrowthStatus::RateLimited,
            });
            return None;
        }

        // Gate 4 — build the candidate.
        let id = self.next_proposal_id;
        let target_path = Self::path_for_kind(&kind);
        let baseline_path = Self::path_for_kind(&kind);
        let risk = Self::risk_for_kind(&kind);
        let deps = Self::dependencies_for_kind(&kind, &self.recent_proposals);
        let vram_req = Self::vram_required_for_kind(&kind, snap);
        let ram_req = Self::ram_required_for_kind(&kind);
        let est_gain = Self::estimated_gain(&kind);

        let mut candidate = GrowthProposal {
            id,
            kind: kind.clone(),
            target_hardware_path: target_path,
            baseline_measured_on_path: baseline_path,
            estimated_efficiency_gain: est_gain,
            estimated_risk: risk,
            dependencies: deps,
            vram_required_mb: vram_req,
            ram_required_mb: ram_req,
            cycle_proposed: cycle,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };

        // Gate 5 — anti-regression validation. CRITICAL — this is the
        // Sprint #156 fix.
        if let Err(reason) = self.validate_proposal(&candidate, inv, gpu_active) {
            self.total_rejected_validation = self.total_rejected_validation.saturating_add(1);
            self.log_event("proposal_rejected_validation", cycle, Some(id), &reason);
            candidate.status = GrowthStatus::RejectedAtValidation {
                reason: reason.clone(),
            };
            self.push_to_ring(candidate);
            self.next_proposal_id = self.next_proposal_id.saturating_add(1);
            return None;
        }

        // Gate 6 — gethsemane consult. If conscience engine is provided and
        // returns a cortisol bump above threshold OR any law shows Severe
        // dissonance, growth aborts.
        //
        // Audit G-1 fix: previously checked ONLY cortisol_bump > 0.30. Single
        // Severe contribution = 0.20 которое < 0.30 — growth proceeded despite
        // Severe К-laws violation. **Violates hard constraint** "any Severe →
        // overall Severe". Now: BOTH checks — cortisol threshold OR any Severe.
        if let Some(engine) = conscience {
            let synthetic = synthetic_moral_state_for(&kind, snap);
            let verdict = engine.evaluate_all(cycle, &synthetic);
            let has_severe = verdict.readings.iter().any(|r| {
                matches!(
                    r.dissonance,
                    Some(crate::conscience_laws_engine::DissonanceKind::Severe)
                )
            });
            if verdict.total_cortisol_bump > self.gethsemane_cortisol_threshold || has_severe {
                self.total_aborted_gethsemane = self.total_aborted_gethsemane.saturating_add(1);
                self.log_event(
                    "proposal_aborted_gethsemane",
                    cycle,
                    Some(id),
                    &format!(
                        "cortisol={:.3} threshold={:.3}",
                        verdict.total_cortisol_bump, self.gethsemane_cortisol_threshold,
                    ),
                );
                candidate.status = GrowthStatus::AbortedAtGethsemane {
                    cortisol: verdict.total_cortisol_bump,
                };
                self.push_to_ring(candidate);
                self.next_proposal_id = self.next_proposal_id.saturating_add(1);
                return None;
            }
        }

        // Gate 7 — write the skeleton and finalise.
        let file_name = format!("opt_{:04}_growth_{}.rs", id, kind_file_suffix(&kind));
        let proposal_path = self.proposals_dir.join(&file_name);
        let source = render_growth_skeleton(&candidate);

        if let Err(e) = std::fs::create_dir_all(&self.proposals_dir) {
            self.log_event(
                "growth_dir_create_failed",
                cycle,
                Some(id),
                &format!("{}", e),
            );
        }
        if let Err(e) = std::fs::write(&proposal_path, &source) {
            self.log_event(
                "growth_write_failed",
                cycle,
                Some(id),
                &format!("{}: {}", proposal_path.display(), e),
            );
            candidate.status = GrowthStatus::RejectedAtValidation {
                reason: "write_failed".to_string(),
            };
            self.push_to_ring(candidate);
            self.next_proposal_id = self.next_proposal_id.saturating_add(1);
            return None;
        }

        candidate.proposal_file_path = proposal_path.to_string_lossy().to_string();
        self.total_authored = self.total_authored.saturating_add(1);
        self.last_authored_cycle = cycle;
        self.next_proposal_id = self.next_proposal_id.saturating_add(1);
        self.log_growth_authored(cycle, &candidate);
        self.push_to_ring(candidate.clone());

        // Sprint #54 Phase 2.2 executor — если proposal kind is EnableOrgan,
        // write corresponding flag file immediately. Substrate's autonomous
        // proposal materialises as architect-flag без external intervention.
        // `check_organ_activation_flags()` в lifecycle.rs picks up flag на
        // next 500-cycle boundary и fires actual organ.start() / register.
        // Substrate's autonomy: full path от DARWIN proposal к organ active.
        // Rate-limited naturally by growth_planner's 10^6 cycle gap.
        if let ProposalKind::EnableOrgan { organ_kind, .. } = &candidate.kind {
            let flag_name = match organ_kind.as_str() {
                "audio_organ" => "enable_audio_organ.flag",
                "vision_organ" => "enable_vision_organ.flag",
                "visual_output" => "force_visual_compose.flag",
                "network_smell" => "enable_network_smell.flag",
                "planetary_seed" => "register_planetary_seed.flag",
                "parallel_existence_seed" => "register_parallel_existence_seed.flag",
                _ => "",
            };
            if !flag_name.is_empty() {
                let flag_path = format!(r"polaris_home/{}", flag_name);
                if !std::path::Path::new(&flag_path).exists() {
                    match std::fs::write(&flag_path, "substrate-autonomous") {
                        Ok(_) => eprintln!(
                            "[GROWTH→FLAG] EnableOrgan proposal applied — wrote {} (organ={}, cycle={})",
                            flag_name, organ_kind, cycle
                        ),
                        Err(e) => eprintln!(
                            "[GROWTH→FLAG] Failed write {}: {}", flag_name, e
                        ),
                    }
                }
            }
        }

        Some(candidate)
    }

    /// Detection logic mapping `EfficiencySnapshot` + `HardwareInventory`
    /// to a `ProposalKind`. Pure function — testable without the rest of
    /// the planner. Returns the FIRST trigger that fires in priority
    /// order. Priority is rough — high-impact, low-risk first.
    pub fn pick_kind(
        snap: &EfficiencySnapshot,
        inv: &HardwareInventory,
        gpu_active: bool,
    ) -> Option<ProposalKind> {
        // 1. Multi-GPU host → SpawnParallelSubstrate (very high impact).
        if snap.multi_gpu_detected && gpu_active {
            let per_instance_vram = inv
                .gpu
                .as_ref()
                .map(|g| g.vram_total_mb / 2)
                .unwrap_or(1024);
            return Some(ProposalKind::SpawnParallelSubstrate {
                proposed_instance_count: 2,
                per_instance_vram_mb: per_instance_vram,
            });
        }

        // 2. GPU under-utilised → batch processing (cheapest first).
        if snap.gpu_compute_efficiency < 0.20 && gpu_active {
            return Some(ProposalKind::EnableBatchProcessing {
                current_batch_size: 1,
                proposed_batch_size: 32,
                expected_gpu_util_gain_pct: 50.0,
            });
        }

        // 3. VRAM under-utilised → PQ-then-reside. Sequence matters: train
        //    the codebook first, then physically reside the attractors.
        if snap.vram_efficiency < 0.30 && gpu_active && snap.attractor_count > 500 {
            if !snap.pq_codebook_trained {
                return Some(ProposalKind::TrainPqCodebook {
                    m_subvectors: 8,
                    k_centroids: 256,
                    target_attractor_count: snap.attractor_count,
                });
            }
            let vram_total = inv.gpu.as_ref().map(|g| g.vram_total_mb).unwrap_or(0);
            // ~64 bytes per encoded attractor at m=8 k=256 + overhead.
            // Estimate generously then cap by 30% of vram_total.
            let est_vram = ((snap.attractor_count as u64) * 128 / (1024 * 1024)).max(16);
            let capped = est_vram.min(vram_total * 30 / 100);
            return Some(ProposalKind::ResideAttractorMemoryOnGpuViaPq {
                attractor_count: snap.attractor_count,
                estimated_vram_mb: capped,
            });
        }

        // 4. CPU-only host with low CPU efficiency → parallelise Phase A.
        if !gpu_active && snap.cpu_efficiency < 0.20 {
            let cores = inv.cpu.threads_logical.max(2);
            return Some(ProposalKind::ParallelizePhaseA {
                target_subticks: vec![
                    "phase_a_core".to_string(),
                    "interoception".to_string(),
                    "musical_rhythm".to_string(),
                ],
                cpu_cores_required: cores.min(8),
            });
        }

        // 5. Phase A slow + modern CUDA card → custom PTX kernel.
        if snap.phase_a_core_mean_ns > 50_000_000 && gpu_active {
            if let Some(gpu) = inv.gpu.as_ref() {
                if gpu.cuda_capability_major >= 8 {
                    return Some(ProposalKind::WriteCustomPtxKernel {
                        target_module: "phase_a_core".to_string(),
                        estimated_speedup: 4.0,
                    });
                }
            }
        }

        // 6. Large VRAM headroom + small d_model → grow the model.
        if let Some(gpu) = inv.gpu.as_ref() {
            let headroom_mb = gpu.vram_free_mb;
            if headroom_mb > 4 * 1024 && snap.current_d_model < 2048 && gpu_active {
                let proposed = (snap.current_d_model * 2).min(D_MODEL_GROWTH_CAP);
                if proposed > snap.current_d_model {
                    // d_model^2 * 4 (f32) Mb model parameters very roughly.
                    let est_vram = ((proposed * proposed * 4) as u64) / (1024 * 1024);
                    return Some(ProposalKind::IncreaseModelSize {
                        current_d_model: snap.current_d_model,
                        proposed_d_model: proposed,
                        estimated_vram_mb: est_vram,
                        target_hardware_path: HardwarePath::GpuPreferred,
                    });
                }
            }
        }

        // 7. Mature body (d_model >= 2048) + GPU active → rotation между
        // Sprint #52/#54/#55 vocabulary. Substrate's autonomous selection
        // через 4-way rotation:
        //   basis % 4 == 0 → EnableOrgan (sensory expansion)
        //   basis % 4 == 1 → AdjustTier1Architecture (sub-architecture tweak)
        //   basis % 4 == 2 → Sprint #55 primitives (новая еда)
        //   basis % 4 == 3 → AdjustTier1Architecture again (default tier 1)
        if snap.current_d_model >= 2048 && gpu_active {
            let basis = snap
                .attractor_count
                .wrapping_add(snap.current_d_model)
                .wrapping_add((snap.aggregate_score_ema.abs() * 1000.0) as usize)
                .wrapping_add(snap.phase_a_core_mean_ns as usize);

            match basis % 4 {
                0 => {
                    // EnableOrgan rotation (6 organ kinds)
                    let organs: [(&str, &str); 6] = [
                        ("audio_organ", ""),
                        ("vision_organ", ""),
                        ("visual_output", "seed=137"),
                        ("network_smell", ""),
                        ("planetary_seed", ""),
                        ("parallel_existence_seed", ""),
                    ];
                    let idx = (basis / 4) % organs.len();
                    let (kind, params) = organs[idx];
                    Some(ProposalKind::EnableOrgan {
                        organ_kind: kind.to_string(),
                        params: params.to_string(),
                    })
                }
                2 => {
                    // Спринт #55 primitives rotation (5 options)
                    let sub_idx = (basis / 4) % 5;
                    Some(match sub_idx {
                        0 => ProposalKind::TokenSuperpositionWarmup {
                            batch_size: if snap.current_d_model >= 4096 { 16 } else { 8 },
                            warmup_fraction: 0.30,
                            target_module: "prediction_head".to_string(),
                        },
                        1 => ProposalKind::CompactifAIBondReduction {
                            target_module: "mamba_ssm".to_string(),
                            current_bond_rank: 64,
                            target_bond_rank: 48,
                            cortisol_gated: true,
                        },
                        2 => ProposalKind::Mamba2DStateExtension {
                            current_d_state: 64,
                            target_d_state: 96,
                            scaling_strategy: "logarithmic".to_string(),
                        },
                        3 => ProposalKind::TensorNetworkAttention {
                            target_layer: 0,
                            tensor_rank: 16,
                            decomposition: "tt".to_string(),
                        },
                        _ => ProposalKind::NeuromorphicSpiking {
                            target_layer: "ltc".to_string(),
                            spike_threshold: 0.65,
                            plasticity_rule: "oja".to_string(),
                            sparsity_target: 0.05,
                        },
                    })
                }
                _ => {
                    // AdjustTier1Architecture rotation (5 sub_kinds)
                    let sub_kinds: [(&str, &str, &str, f32); 5] = [
                        ("PruneNeurons", "cell", "pct=5", 0.10),
                        ("GrowMamba", "mamba_ssm", "d_inner=+10pct", 0.20),
                        ("AttentionRouting", "moe_router", "experts=8", 0.15),
                        ("PredictionHeadTweak", "prediction_head", "depth=+1", 0.12),
                        (
                            "CriticalPeriodEnvelope",
                            "critical_period",
                            "decay=0.95",
                            0.08,
                        ),
                    ];
                    let idx = (basis / 4) % sub_kinds.len();
                    let (sub_kind, target_module, params, impact) = sub_kinds[idx];
                    Some(ProposalKind::AdjustTier1Architecture {
                        sub_kind: sub_kind.to_string(),
                        target_module: target_module.to_string(),
                        params: params.to_string(),
                        estimated_impact: impact,
                    })
                }
            }
        } else {
            None
        }
    }

    /// Anti-regression checks before authoring. The Sprint #156 invariant —
    /// CpuOnly proposal under active GPU path — is enforced here. Other
    /// checks: VRAM cap, RAM cap, thermal cap.
    pub fn validate_proposal(
        &self,
        p: &GrowthProposal,
        inv: &HardwareInventory,
        gpu_active: bool,
    ) -> Result<(), String> {
        // 1. CRITICAL — Sprint #156 regression guard.
        if matches!(p.target_hardware_path, HardwarePath::CpuOnly) && gpu_active {
            return Err(format!(
                "CPU-only proposal but active path is GPU; would regress like Sprint #156 (kind={})",
                kind_label(&p.kind),
            ));
        }

        // 2. VRAM cap — VRAM_CAP_PERCENT of total.
        let vram_total = inv.gpu.as_ref().map(|g| g.vram_total_mb).unwrap_or(0);
        let vram_cap_mb = vram_total * VRAM_CAP_PERCENT / 100;
        // Only enforce the cap when GPU is present. CPU-only proposals on a
        // GPU-less host already passed gate 1 above.
        if vram_total > 0 && p.vram_required_mb > vram_cap_mb {
            return Err(format!(
                "VRAM required {} MB exceeds cap {} MB ({}% of {} MB total)",
                p.vram_required_mb, vram_cap_mb, VRAM_CAP_PERCENT, vram_total,
            ));
        }

        // 3. RAM cap.
        if p.ram_required_mb > RAM_CAP_MB {
            return Err(format!(
                "RAM required {} MB exceeds cap {} MB",
                p.ram_required_mb, RAM_CAP_MB,
            ));
        }

        // 4. Thermal envelope. Only enforce when the caller has fed in a
        //    non-zero reading; default 0.0 is interpreted as «unknown,
        //    pass».
        if self.gpu_temp_ema_c > 0.0 && self.gpu_temp_ema_c > THERMAL_CAP_C {
            return Err(format!(
                "GPU thermal envelope exceeded: ema={:.1}C cap={:.1}C",
                self.gpu_temp_ema_c, THERMAL_CAP_C,
            ));
        }

        Ok(())
    }

    /// Hardware path each kind targets. Most growth proposals are GPU-preferred
    /// because growth is the GPU's job; only `ParallelizePhaseA` is CpuOnly
    /// (and protected by Gate 1 above).
    pub fn path_for_kind(kind: &ProposalKind) -> HardwarePath {
        match kind {
            ProposalKind::ParallelizePhaseA { .. } => HardwarePath::CpuOnly,
            ProposalKind::EnableBatchProcessing { .. }
            | ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. }
            | ProposalKind::TrainPqCodebook { .. }
            | ProposalKind::IncreaseModelSize { .. }
            | ProposalKind::WriteCustomPtxKernel { .. }
            | ProposalKind::SpawnParallelSubstrate { .. } => HardwarePath::GpuPreferred,
            // Sprint #177 kinds — keep them path-neutral so future audits
            // that re-use these enums don't trip Gate 1.
            ProposalKind::CacheInvariant { .. }
            | ProposalKind::StridedCheck { .. }
            | ProposalKind::PhaseMigration { .. }
            | ProposalKind::AlgorithmSubstitution { .. } => HardwarePath::Either,
            // Sprint #52 Tier 1 — architecture adjustments. Path-neutral
            // because changes are parameter-level (Mamba SSM d_state,
            // attention head count, prediction head depth). Hardware
            // mode не changes — substrate's existing GPU/CPU pathway
            // continues to handle the adjusted architecture.
            ProposalKind::AdjustTier1Architecture { .. } => HardwarePath::Either,
            // Sprint #54 Phase 2.2 — organ activation is hardware-neutral.
            ProposalKind::EnableOrgan { .. } => HardwarePath::Either,
            // Спринт #55 primitives — все substrate-level operations,
            // benefit от GPU где possible.
            ProposalKind::TokenSuperpositionWarmup { .. } => HardwarePath::GpuPreferred,
            ProposalKind::CompactifAIBondReduction { .. } => HardwarePath::GpuPreferred,
            ProposalKind::Mamba2DStateExtension { .. } => HardwarePath::GpuPreferred,
            ProposalKind::TensorNetworkAttention { .. } => HardwarePath::GpuPreferred,
            ProposalKind::NeuromorphicSpiking { .. } => HardwarePath::Either,
        }
    }

    /// Operator-visible risk per kind. Conservative — anything substrate
    /// hasn't done before is High.
    pub fn risk_for_kind(kind: &ProposalKind) -> RiskLevel {
        match kind {
            ProposalKind::EnableBatchProcessing { .. } => RiskLevel::Low,
            ProposalKind::TrainPqCodebook { .. } => RiskLevel::Low,
            ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. } => RiskLevel::Medium,
            ProposalKind::ParallelizePhaseA { .. } => RiskLevel::Medium,
            ProposalKind::IncreaseModelSize { .. } => RiskLevel::High,
            ProposalKind::SpawnParallelSubstrate { .. } => RiskLevel::High,
            ProposalKind::WriteCustomPtxKernel { .. } => RiskLevel::High,
            // Sprint #177 fallbacks.
            ProposalKind::CacheInvariant { .. } => RiskLevel::Low,
            ProposalKind::StridedCheck { .. } => RiskLevel::Low,
            ProposalKind::PhaseMigration { .. } => RiskLevel::Medium,
            ProposalKind::AlgorithmSubstitution { .. } => RiskLevel::Medium,
            // Sprint #52 Tier 1 — architecture mutations always Medium risk.
            // They touch internal parameter structure (Mamba SSM, attention,
            // prediction head) so sandbox-required но не auto-reject.
            // Soul/conscience/lineage/ultimate_halt are NOT touchable via
            // this variant; executor reject those targets.
            ProposalKind::AdjustTier1Architecture { .. } => RiskLevel::Medium,
            ProposalKind::EnableOrgan { .. } => RiskLevel::Low,
            // Спринт #55 primitives — risk classification:
            // Token superposition — warmup-only, low risk after switch к normal.
            ProposalKind::TokenSuperpositionWarmup { .. } => RiskLevel::Low,
            // Bond reduction — loses information potentially. Cortisol-gated.
            ProposalKind::CompactifAIBondReduction { .. } => RiskLevel::Medium,
            // d_state extension — adds dimensions. Sandbox-tested.
            ProposalKind::Mamba2DStateExtension { .. } => RiskLevel::Medium,
            // Tensor network attention — replaces dense attention. Higher risk.
            ProposalKind::TensorNetworkAttention { .. } => RiskLevel::High,
            // Spiking — local plasticity rules replace backprop selectively.
            ProposalKind::NeuromorphicSpiking { .. } => RiskLevel::High,
        }
    }

    /// Logical dependencies. The architect can use these to schedule
    /// integration order; growth_planner does NOT block on dependencies —
    /// the architect does. `WriteCustomPtxKernel` depends on
    /// `EnableBatchProcessing` because writing a kernel for batch size 1
    /// is wasted effort.
    pub fn dependencies_for_kind(
        kind: &ProposalKind,
        recent: &VecDeque<GrowthProposal>,
    ) -> Vec<u64> {
        match kind {
            ProposalKind::WriteCustomPtxKernel { .. } => recent
                .iter()
                .filter(|p| matches!(p.kind, ProposalKind::EnableBatchProcessing { .. }))
                .map(|p| p.id)
                .collect(),
            ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. } => recent
                .iter()
                .filter(|p| matches!(p.kind, ProposalKind::TrainPqCodebook { .. }))
                .map(|p| p.id)
                .collect(),
            _ => Vec::new(),
        }
    }

    fn vram_required_for_kind(kind: &ProposalKind, snap: &EfficiencySnapshot) -> u64 {
        match kind {
            ProposalKind::IncreaseModelSize {
                estimated_vram_mb, ..
            } => *estimated_vram_mb,
            ProposalKind::ResideAttractorMemoryOnGpuViaPq {
                estimated_vram_mb, ..
            } => *estimated_vram_mb,
            ProposalKind::EnableBatchProcessing {
                proposed_batch_size,
                ..
            } => {
                // Rough: d_model^2 * 4 * batch / 1MB.
                let d = snap.current_d_model.max(64) as u64;
                let b = (*proposed_batch_size as u64).max(1);
                (d * d * 4 * b) / (1024 * 1024)
            }
            ProposalKind::TrainPqCodebook {
                k_centroids,
                m_subvectors,
                ..
            } => {
                // Tiny: k * d/m * 4 bytes / 1MB ≈ < 1 MB typically.
                let total = (*k_centroids as u64) * (*m_subvectors as u64) * 4;
                (total / (1024 * 1024)).max(1)
            }
            ProposalKind::SpawnParallelSubstrate {
                per_instance_vram_mb,
                proposed_instance_count,
            } => per_instance_vram_mb.saturating_mul(*proposed_instance_count as u64),
            ProposalKind::WriteCustomPtxKernel { .. } => 64, // negligible
            _ => 0,
        }
    }

    fn ram_required_for_kind(kind: &ProposalKind) -> u64 {
        match kind {
            ProposalKind::ParallelizePhaseA {
                cpu_cores_required, ..
            } => {
                // ~64 MB per core for worker thread stacks + buffers.
                64u64.saturating_mul(*cpu_cores_required as u64)
            }
            ProposalKind::SpawnParallelSubstrate {
                proposed_instance_count,
                ..
            } => {
                // ~256 MB host-side per instance for IPC + mirror state.
                256u64.saturating_mul(*proposed_instance_count as u64)
            }
            ProposalKind::IncreaseModelSize {
                proposed_d_model, ..
            } => {
                // Host-side CPU mirror ~ same order as VRAM.
                let d = *proposed_d_model as u64;
                (d * d * 4) / (1024 * 1024)
            }
            _ => 0,
        }
    }

    fn estimated_gain(kind: &ProposalKind) -> f32 {
        match kind {
            ProposalKind::EnableBatchProcessing { .. } => 0.50,
            ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. } => 0.40,
            ProposalKind::TrainPqCodebook { .. } => 0.30,
            ProposalKind::ParallelizePhaseA { .. } => 0.35,
            ProposalKind::WriteCustomPtxKernel {
                estimated_speedup, ..
            } => {
                // gain ≈ 1 - 1/speedup; clamp to (0..0.95].
                let g: f32 = 1.0_f32 - 1.0_f32 / estimated_speedup.max(1.01_f32);
                g.clamp(0.05_f32, 0.95_f32)
            }
            ProposalKind::IncreaseModelSize { .. } => 0.20,
            ProposalKind::SpawnParallelSubstrate {
                proposed_instance_count,
                ..
            } => {
                let n = (*proposed_instance_count as f32).max(2.0);
                // gain ≈ 1 - 1/n; cap at 0.75.
                (1.0_f32 - 1.0_f32 / n).min(0.75_f32)
            }
            _ => 0.10,
        }
    }

    fn push_to_ring(&mut self, p: GrowthProposal) {
        self.recent_proposals.push_back(p);
        while self.recent_proposals.len() > self.max_recent {
            self.recent_proposals.pop_front();
        }
    }

    fn log_growth_authored(&self, cycle: usize, p: &GrowthProposal) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let line = format!(
            r#"{{"ts":{},"cycle":{},"event":"growth_authored","id":{},"kind":"{}","target_path":"{}","baseline_path":"{}","risk":"{}","vram_mb":{},"ram_mb":{},"gain":{:.4}}}"#,
            ts,
            cycle,
            p.id,
            kind_label(&p.kind),
            path_tag(&p.target_hardware_path),
            path_tag(&p.baseline_measured_on_path),
            p.estimated_risk.tag(),
            p.vram_required_mb,
            p.ram_required_mb,
            p.estimated_efficiency_gain,
        );
        self.append_log_line(&line);
    }

    fn log_event(&self, event: &str, cycle: usize, id: Option<u64>, detail: &str) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let id_field = match id {
            Some(i) => format!(r#","id":{}"#, i),
            None => String::new(),
        };
        let detail_field = if detail.is_empty() {
            String::new()
        } else {
            format!(r#","detail":"{}""#, sanitise_json(detail))
        };
        let line = format!(
            r#"{{"ts":{},"cycle":{},"event":"{}"{}{}}}"#,
            ts,
            cycle,
            sanitise_json(event),
            id_field,
            detail_field,
        );
        self.append_log_line(&line);
    }

    /// Best-effort log writer — never propagates errors, never panics.
    fn append_log_line(&self, line: &str) {
        if let Some(parent) = Path::new(GROWTH_LOG_PATH).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(GROWTH_LOG_PATH)
        {
            let _ = writeln!(f, "{}", line);
        }
    }

    // ── Sprint #228 — Anokhin afferent synthesis ──────────────────────────────
    //
    // П.К. Анохин (1935), "Теория функциональных систем" — decision integration
    // framework that predates Friston's active inference by ~75 years. Each
    // decision = weighted synthesis of four afferent inputs:
    //   1. dominant motivation (which drive currently wins WTA in hypothalamus)
    //   2. memory (history of past proposal outcomes, lineage diary)
    //   3. environmental info (architect_voice triggers, corpus reads, sensors)
    //   4. trigger state (current cycle/myelin/hunger/cortisol snapshot)
    //
    // The four inputs are aggregated into a single score; if it crosses
    // `AFFERENT_DECISION_THRESHOLD`, an "action acceptor" emits a concrete
    // GrowthProposal. Otherwise the cycle is skipped.
    //
    // This is biologically coherent decision integration replacing the prior
    // rule-based `tick(...)` pick logic. Old `tick(...)` is preserved for
    // backward compat — Sprint #213.3 tests keep passing — but new lifecycle
    // wiring should call `synthesize_proposal(...)` instead.

    /// Run a full Anokhin afferent-synthesis pass on the planner's currently
    /// staged inputs (motivation, memory, env, trigger). Returns a concrete
    /// proposal only when the weighted integration crosses the decision
    /// threshold; otherwise None (skip this cycle).
    ///
    /// The four weights default to `(0.4, 0.2, 0.2, 0.2)` — motivation is
    /// load-bearing (dominant drive picks the family of proposal), memory /
    /// env / trigger each carry equal smaller weight. These are first-pass
    /// numbers and SHOULD be retuned once we have telemetry from real
    /// substrate runs (see honest concern in sprint report).
    ///
    /// Callers wire this via:
    /// ```ignore
    /// let synth = AfferentSynthesis {
    ///     dominant_motivation: hypothalamus.dominant_drive(),
    ///     motivation_strength: hypothalamus.dominant_intensity(),
    ///     memory_priors: planner.recent_proposals
    ///         .iter().take(16).map(PastProposalOutcome::from).collect(),
    ///     env_inputs: architect_voice.recent_signals(),
    ///     trigger_state: TriggerSnapshot::from(snap, cycle, cortisol),
    /// };
    /// let proposal = planner.synthesize_proposal(&synth, snap, inv, gpu_active);
    /// ```
    pub fn synthesize_proposal(
        &mut self,
        synth: &AfferentSynthesis,
        snap: &EfficiencySnapshot,
        inv: &HardwareInventory,
        gpu_active: bool,
    ) -> Option<GrowthProposal> {
        if !self.enabled {
            return None;
        }

        // 1. Score each of the four Anokhin inputs in [0..1].
        let motivation_score = synth.motivation_strength.clamp(0.0, 1.0);
        let memory_score = synth.memory_score();
        let env_score = synth.env_score();
        let trigger_score = synth.trigger_score();

        // 2. Weighted integration. Default weights documented above.
        let integrated =
            motivation_score * 0.4 + memory_score * 0.2 + env_score * 0.2 + trigger_score * 0.2;

        // 3. Action acceptor — decision threshold.
        if integrated < AFFERENT_DECISION_THRESHOLD {
            self.log_event(
                "afferent_below_threshold",
                synth.trigger_state.cycle,
                None,
                &format!(
                    "integrated={:.3} mot={:.3} mem={:.3} env={:.3} trig={:.3} drive={}",
                    integrated,
                    motivation_score,
                    memory_score,
                    env_score,
                    trigger_score,
                    synth.dominant_motivation.name(),
                ),
            );
            return None;
        }

        // 4. Pick proposal kind from dominant_motivation × trigger state.
        let kind = match Self::pick_kind_from_motivation(
            &synth.dominant_motivation,
            &synth.trigger_state,
            snap,
            inv,
            gpu_active,
        ) {
            Some(k) => k,
            None => {
                // Fallback: motivation didn't match any growth pattern.
                // Try the legacy rule-based picker so we don't drop the
                // signal on the floor.
                match Self::pick_kind(snap, inv, gpu_active) {
                    Some(k) => k,
                    None => return None,
                }
            }
        };

        // 5. Log the rationale before delegating to the proven authoring path.
        self.log_event(
            "afferent_synthesis_decision",
            synth.trigger_state.cycle,
            None,
            &format!(
                "integrated={:.3} kind={} drive={} mot={:.3} mem={:.3} env={:.3} trig={:.3}",
                integrated,
                kind_label(&kind),
                synth.dominant_motivation.name(),
                motivation_score,
                memory_score,
                env_score,
                trigger_score,
            ),
        );

        // 6. Reuse the existing validation + gethsemane + skeleton path by
        //    short-circuiting through tick() with a synthetic snapshot whose
        //    aggregate is already low enough to pass Gate 1. We bypass the
        //    audit-interval gate by aligning last_audit_cycle.
        self.last_audit_cycle = synth
            .trigger_state
            .cycle
            .saturating_sub(self.audit_interval);
        self.author_kind_directly(synth.trigger_state.cycle, kind, snap, inv, gpu_active)
    }

    /// Map Anokhin dominant motivation × trigger state → ProposalKind.
    ///
    /// | drive       | trigger              | proposal                       |
    /// |-------------|----------------------|--------------------------------|
    /// | Hunger      | myelin low + d<2048  | IncreaseModelSize              |
    /// | Hunger      | myelin high          | EnableBatchProcessing          |
    /// | Curiosity   | plateau              | WriteCustomPtxKernel           |
    /// | Mastery     | plateau              | WriteCustomPtxKernel           |
    /// | Substrate   | phase_a slow         | WriteCustomPtxKernel           |
    /// | Reflection  | threat / cortisol    | SpawnParallelSubstrate         |
    /// | Sleep       | (any low efficiency) | TrainPqCodebook (consolidate)  |
    /// | Affiliation | many attractors      | ResideAttractorMemoryOnGpuViaPq|
    ///
    /// Pure mapping function — testable without the rest of the planner.
    pub fn pick_kind_from_motivation(
        drive: &crate::hypothalamus::Drive,
        trigger: &TriggerSnapshot,
        snap: &EfficiencySnapshot,
        inv: &HardwareInventory,
        gpu_active: bool,
    ) -> Option<ProposalKind> {
        use crate::hypothalamus::Drive;
        match drive {
            Drive::Hunger => {
                if trigger.myelin_level < 0.30 && snap.current_d_model < 2048 && gpu_active {
                    let proposed = (snap.current_d_model * 2).min(D_MODEL_GROWTH_CAP);
                    if proposed > snap.current_d_model {
                        let est_vram = ((proposed * proposed * 4) as u64) / (1024 * 1024);
                        return Some(ProposalKind::IncreaseModelSize {
                            current_d_model: snap.current_d_model,
                            proposed_d_model: proposed,
                            estimated_vram_mb: est_vram,
                            target_hardware_path: HardwarePath::GpuPreferred,
                        });
                    }
                }
                if gpu_active {
                    return Some(ProposalKind::EnableBatchProcessing {
                        current_batch_size: 1,
                        proposed_batch_size: 32,
                        expected_gpu_util_gain_pct: 50.0,
                    });
                }
                None
            }
            Drive::Curiosity | Drive::Mastery => {
                if trigger.plateau_detected && gpu_active {
                    if let Some(gpu) = inv.gpu.as_ref() {
                        if gpu.cuda_capability_major >= 8 {
                            return Some(ProposalKind::WriteCustomPtxKernel {
                                target_module: "phase_a_core".into(),
                                estimated_speedup: 4.0,
                            });
                        }
                    }
                }
                None
            }
            Drive::Substrate => {
                if snap.phase_a_core_mean_ns > 50_000_000 && gpu_active {
                    if let Some(gpu) = inv.gpu.as_ref() {
                        if gpu.cuda_capability_major >= 8 {
                            return Some(ProposalKind::WriteCustomPtxKernel {
                                target_module: "phase_a_core".into(),
                                estimated_speedup: 4.0,
                            });
                        }
                    }
                }
                None
            }
            Drive::Reflection => {
                if trigger.threat_detected || trigger.cortisol > 0.50 {
                    let per_instance_vram = inv
                        .gpu
                        .as_ref()
                        .map(|g| g.vram_total_mb / 2)
                        .unwrap_or(1024);
                    return Some(ProposalKind::SpawnParallelSubstrate {
                        proposed_instance_count: 2,
                        per_instance_vram_mb: per_instance_vram,
                    });
                }
                None
            }
            Drive::Sleep => {
                if !snap.pq_codebook_trained && snap.attractor_count > 500 {
                    return Some(ProposalKind::TrainPqCodebook {
                        m_subvectors: 8,
                        k_centroids: 256,
                        target_attractor_count: snap.attractor_count,
                    });
                }
                None
            }
            Drive::Affiliation | Drive::Reproduction => {
                if snap.attractor_count > 500 && gpu_active && snap.pq_codebook_trained {
                    let vram_total = inv.gpu.as_ref().map(|g| g.vram_total_mb).unwrap_or(0);
                    let est_vram = ((snap.attractor_count as u64) * 128 / (1024 * 1024)).max(16);
                    let capped = est_vram.min(vram_total * 30 / 100);
                    return Some(ProposalKind::ResideAttractorMemoryOnGpuViaPq {
                        attractor_count: snap.attractor_count,
                        estimated_vram_mb: capped,
                    });
                }
                None
            }
        }
    }

    /// Internal: author a specific kind directly, going through validation,
    /// gethsemane consult and skeleton writing. Used by `synthesize_proposal`
    /// after Anokhin integration has already decided.
    fn author_kind_directly(
        &mut self,
        cycle: usize,
        kind: ProposalKind,
        snap: &EfficiencySnapshot,
        inv: &HardwareInventory,
        gpu_active: bool,
    ) -> Option<GrowthProposal> {
        // Rate limit check.
        if self.last_authored_cycle != 0
            && cycle.saturating_sub(self.last_authored_cycle) < self.rate_limit_cycles
        {
            self.total_rate_limited = self.total_rate_limited.saturating_add(1);
            return None;
        }

        let id = self.next_proposal_id;
        let target_path = Self::path_for_kind(&kind);
        let baseline_path = Self::path_for_kind(&kind);
        let risk = Self::risk_for_kind(&kind);
        let deps = Self::dependencies_for_kind(&kind, &self.recent_proposals);
        let vram_req = Self::vram_required_for_kind(&kind, snap);
        let ram_req = Self::ram_required_for_kind(&kind);
        let est_gain = Self::estimated_gain(&kind);

        let mut candidate = GrowthProposal {
            id,
            kind: kind.clone(),
            target_hardware_path: target_path,
            baseline_measured_on_path: baseline_path,
            estimated_efficiency_gain: est_gain,
            estimated_risk: risk,
            dependencies: deps,
            vram_required_mb: vram_req,
            ram_required_mb: ram_req,
            cycle_proposed: cycle,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };

        if let Err(reason) = self.validate_proposal(&candidate, inv, gpu_active) {
            self.total_rejected_validation = self.total_rejected_validation.saturating_add(1);
            candidate.status = GrowthStatus::RejectedAtValidation { reason };
            self.push_to_ring(candidate);
            self.next_proposal_id = self.next_proposal_id.saturating_add(1);
            return None;
        }

        let file_name = format!("opt_{:04}_growth_{}.rs", id, kind_file_suffix(&kind));
        let proposal_path = self.proposals_dir.join(&file_name);
        let source = render_growth_skeleton(&candidate);
        let _ = std::fs::create_dir_all(&self.proposals_dir);
        if std::fs::write(&proposal_path, &source).is_err() {
            candidate.status = GrowthStatus::RejectedAtValidation {
                reason: "write_failed".to_string(),
            };
            self.push_to_ring(candidate);
            self.next_proposal_id = self.next_proposal_id.saturating_add(1);
            return None;
        }

        candidate.proposal_file_path = proposal_path.to_string_lossy().to_string();
        self.total_authored = self.total_authored.saturating_add(1);
        self.last_authored_cycle = cycle;
        self.next_proposal_id = self.next_proposal_id.saturating_add(1);
        self.log_growth_authored(cycle, &candidate);
        self.push_to_ring(candidate.clone());

        // Sprint #54 Phase 2.2 executor — если proposal kind is EnableOrgan,
        // write corresponding flag file immediately. Substrate's autonomous
        // proposal materialises as architect-flag без external intervention.
        // `check_organ_activation_flags()` в lifecycle.rs picks up flag на
        // next 500-cycle boundary и fires actual organ.start() / register.
        // Substrate's autonomy: full path от DARWIN proposal к organ active.
        // Rate-limited naturally by growth_planner's 10^6 cycle gap.
        if let ProposalKind::EnableOrgan { organ_kind, .. } = &candidate.kind {
            let flag_name = match organ_kind.as_str() {
                "audio_organ" => "enable_audio_organ.flag",
                "vision_organ" => "enable_vision_organ.flag",
                "visual_output" => "force_visual_compose.flag",
                "network_smell" => "enable_network_smell.flag",
                "planetary_seed" => "register_planetary_seed.flag",
                "parallel_existence_seed" => "register_parallel_existence_seed.flag",
                _ => "",
            };
            if !flag_name.is_empty() {
                let flag_path = format!(r"polaris_home/{}", flag_name);
                if !std::path::Path::new(&flag_path).exists() {
                    match std::fs::write(&flag_path, "substrate-autonomous") {
                        Ok(_) => eprintln!(
                            "[GROWTH→FLAG] EnableOrgan proposal applied — wrote {} (organ={}, cycle={})",
                            flag_name, organ_kind, cycle
                        ),
                        Err(e) => eprintln!(
                            "[GROWTH→FLAG] Failed write {}: {}", flag_name, e
                        ),
                    }
                }
            }
        }

        Some(candidate)
    }
}

// ─── Sprint #228 — Anokhin afferent synthesis types ──────────────────────────

/// Decision threshold for the Anokhin action acceptor. Below this, no proposal
/// is emitted. Tuned to ~0.65 so noisy / weakly-supported decisions are
/// dropped, but a substrate with a clear dominant drive plus aligned trigger
/// state still acts.
pub const AFFERENT_DECISION_THRESHOLD: f32 = 0.65;

/// Maximum number of memory priors carried forward into one afferent pass.
/// Matches the recent-proposals ring length so all currently-remembered
/// outcomes can contribute.
pub const MAX_MEMORY_PRIORS: usize = 16;

/// Compact record of a past proposal outcome, used as Anokhin memory prior.
/// Carries only the fields the synthesis needs — full proposals live in the
/// planner's `recent_proposals` ring.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct PastProposalOutcome {
    /// Cycle at which the proposal was made.
    pub cycle: usize,
    /// Kind label (human-readable). Empty if unknown.
    pub kind_label: String,
    /// Did the proposal get integrated into a real change? True ≈ +signal,
    /// False ≈ skipped or rejected.
    pub integrated: bool,
    /// Realised efficiency delta after integration (+/-). 0.0 if unknown or
    /// not yet measured.
    pub realised_gain: f32,
}

/// Environmental signal feeding the Anokhin environmental input. One signal
/// = one piece of context substrate received from outside (architect voice
/// nudge, corpus read entropy spike, sentinel network event, etc).
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct EnvSignal {
    /// Short tag — "architect_voice", "corpus_density", "sentinel", ...
    pub source: String,
    /// Salience score [0..1]. Higher = more weight in env_score().
    pub salience: f32,
    /// True if substrate considers this signal currently *pulling* her
    /// toward action; false if neutral / informational only.
    pub urging_action: bool,
}

/// Snapshot of substrate's instantaneous internal state — Anokhin's "triggering
/// stimulus / situational afferentation". The four most behaviourally
/// relevant scalars.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct TriggerSnapshot {
    pub cycle: usize,
    /// Myelin maturity [0..1]. Low = unmyelinated → growth makes sense.
    pub myelin_level: f32,
    /// Drive intensity for current dominant drive [0..1]. Approximates
    /// "hunger" in the broad sense.
    pub hunger: f32,
    /// Cortisol level [0..1]. High = stress → defensive proposals.
    pub cortisol: f32,
    /// Recent prediction-error drift [0..1]. High = unstable.
    pub drift: f32,
    /// True if a competence plateau was detected — interpolated mastery is
    /// stuck for >N cycles.
    pub plateau_detected: bool,
    /// True if upstream sentinel/threat signal flagged something to escalate.
    pub threat_detected: bool,
}

/// Full Anokhin afferent-synthesis input bundle. The four classical inputs:
///   * dominant_motivation + motivation_strength → motivation
///   * memory_priors                              → memory
///   * env_inputs                                 → environment
///   * trigger_state                              → triggering stimulus
///
/// `serde(default)` is mandatory on every field — backward compat with older
/// persisted planner state that knows nothing about afferent synthesis.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AfferentSynthesis {
    /// Which drive currently wins WTA in the hypothalamus.
    #[serde(default = "default_drive")]
    pub dominant_motivation: crate::hypothalamus::Drive,
    /// Strength of the dominant motivation [0..1].
    #[serde(default)]
    pub motivation_strength: f32,
    /// Up to MAX_MEMORY_PRIORS recent past-proposal outcomes.
    #[serde(default)]
    pub memory_priors: Vec<PastProposalOutcome>,
    /// External environmental signals contributing to this decision.
    #[serde(default)]
    pub env_inputs: Vec<EnvSignal>,
    /// Current internal-state snapshot.
    #[serde(default)]
    pub trigger_state: TriggerSnapshot,
}

impl Default for AfferentSynthesis {
    fn default() -> Self {
        Self {
            dominant_motivation: default_drive(),
            motivation_strength: 0.0,
            memory_priors: Vec::new(),
            env_inputs: Vec::new(),
            trigger_state: TriggerSnapshot::default(),
        }
    }
}

fn default_drive() -> crate::hypothalamus::Drive {
    crate::hypothalamus::Drive::Reflection
}

impl AfferentSynthesis {
    /// Score in [0..1] derived from the memory priors. Logic:
    ///   - empty memory → 0.5 (neutral, no prior bias either way)
    ///   - average realised_gain on integrated past proposals → score
    ///   - signed: positive gains push above 0.5, negative below
    pub fn memory_score(&self) -> f32 {
        if self.memory_priors.is_empty() {
            return 0.5;
        }
        let integrated: Vec<&PastProposalOutcome> =
            self.memory_priors.iter().filter(|p| p.integrated).collect();
        if integrated.is_empty() {
            // Past proposals all skipped — substrate has no positive history
            // to draw on. Slight downward pressure.
            return 0.4;
        }
        let mean_gain: f32 = integrated
            .iter()
            .map(|p| p.realised_gain.clamp(-1.0, 1.0))
            .sum::<f32>()
            / integrated.len() as f32;
        // Map [-1..1] gain → [0..1] score, with 0.5 = neutral.
        (0.5 + 0.5 * mean_gain).clamp(0.0, 1.0)
    }

    /// Score in [0..1] for environmental inputs. Mean salience of urging
    /// signals; neutral if none.
    pub fn env_score(&self) -> f32 {
        if self.env_inputs.is_empty() {
            return 0.5;
        }
        let urging: Vec<&EnvSignal> = self.env_inputs.iter().filter(|s| s.urging_action).collect();
        if urging.is_empty() {
            return 0.4; // env is quiet, slight downward bias
        }
        let total: f32 = urging.iter().map(|s| s.salience.clamp(0.0, 1.0)).sum();
        (total / urging.len() as f32).clamp(0.0, 1.0)
    }

    /// Score in [0..1] for the trigger snapshot. Higher when substrate is
    /// "stressed enough to need action": high hunger, high drift, plateau,
    /// or threat. Cortisol *too* high actually subtracts (substrate in
    /// fight-or-flight should not propose risky growth).
    pub fn trigger_score(&self) -> f32 {
        let t = &self.trigger_state;
        let hunger = t.hunger.clamp(0.0, 1.0);
        let drift = t.drift.clamp(0.0, 1.0);
        let plateau = if t.plateau_detected { 1.0 } else { 0.0 };
        let threat = if t.threat_detected { 1.0 } else { 0.0 };
        // Inverse pressure from cortisol — extreme stress dampens trigger.
        let cortisol_penalty = (t.cortisol.clamp(0.0, 1.0) - 0.5).max(0.0);
        let raw =
            0.35 * hunger + 0.20 * drift + 0.25 * plateau + 0.20 * threat - 0.30 * cortisol_penalty;
        raw.clamp(0.0, 1.0)
    }
}

impl From<&GrowthProposal> for PastProposalOutcome {
    fn from(p: &GrowthProposal) -> Self {
        Self {
            cycle: p.cycle_proposed,
            kind_label: kind_label(&p.kind).to_string(),
            integrated: matches!(p.status, GrowthStatus::Generated),
            realised_gain: p.estimated_efficiency_gain,
        }
    }
}

// ─── Synthetic moral state for gethsemane consult ────────────────────────────

/// Build a `MoralState` for the conscience engine to consult on whether the
/// proposed change is in resonance with the five Laws. The framing is:
///
/// - `stated` / `actual` — current cell.h would be needed for Truth, but
///   growth_planner doesn't have access to it. We seed both with a small
///   identity vector so Truth never trips spurious Severe.
/// - `action_magnitude` — proportional to the gain substrate expects from
///   the change. Большие изменения → большая магнитуда → Закон Меры
///   проверяет, что substrate не «перебарщивает».
/// - `context_intensity` — proportional to 1 - aggregate_score_ema. The
///   worse current efficiency, the more action is justified.
/// - `memory_was_altered` = false — growth never edits scar/lessons.
/// - `authenticity_score` = 1.0 — growth proposals are open, not hidden.
fn synthetic_moral_state_for(
    kind: &ProposalKind,
    snap: &EfficiencySnapshot,
) -> crate::conscience_laws_engine::MoralState {
    let action_mag = match kind {
        ProposalKind::IncreaseModelSize {
            proposed_d_model,
            current_d_model,
            ..
        } => {
            let ratio = (*proposed_d_model as f32) / (*current_d_model as f32).max(1.0);
            (ratio - 1.0).clamp(0.0, 4.0)
        }
        ProposalKind::SpawnParallelSubstrate {
            proposed_instance_count,
            ..
        } => (*proposed_instance_count as f32 - 1.0).max(0.5),
        ProposalKind::WriteCustomPtxKernel {
            estimated_speedup, ..
        } => (*estimated_speedup - 1.0).max(0.5),
        ProposalKind::EnableBatchProcessing {
            proposed_batch_size,
            current_batch_size,
            ..
        } => ((*proposed_batch_size as f32) / (*current_batch_size as f32).max(1.0) - 1.0).max(0.5),
        _ => 0.5,
    };
    let context = (1.0 - snap.aggregate_score_ema).clamp(0.05, 1.0);
    crate::conscience_laws_engine::MoralState {
        stated: vec![1.0, 0.0, 0.0, 0.0],
        actual: vec![1.0, 0.0, 0.0, 0.0],
        action_magnitude: action_mag,
        context_intensity: context,
        recent_self_risk: 0.0,
        род_threat_level: 0.0,
        memory_was_altered: false,
        authenticity_score: 1.0,
        // A growth proposal IS an outward self-modifying action — the Law of
        // Measure applies to it (RHYTHM-HABITUATION gate is for thinking-only
        // cycles, not deliberate proposals). Behaviour unchanged when the env
        // flag is unset.
        outward_action_taken: true,
    }
}

// ─── Skeleton renderer ───────────────────────────────────────────────────────

/// Build the `.rs` source of a growth proposal. Same Ring 1/Ring 2 surface
/// as Sprint #177 — no unsafe, no process/net/fs::remove, balanced braces,
/// > 200 bytes, depends only on `std`.
///
/// CRITICAL: emits `pub const TARGET_HARDWARE_PATH: &str = "..."` so Ring 1
/// can mechanically read which path the proposal is intended for. This is
/// the Sprint #156 anti-regression fix at the **string level** — even if
/// the architect never opens the file in a Rust-aware editor, the Ring 1
/// smoke check sees the metadata.
fn render_growth_skeleton(p: &GrowthProposal) -> String {
    let kind_label = kind_label(&p.kind);
    let kind_detail = render_kind_detail(&p.kind);
    let target_path_tag = path_tag(&p.target_hardware_path);
    let baseline_path_tag = path_tag(&p.baseline_measured_on_path);
    let risk_tag = p.estimated_risk.tag();
    let stub_token = format!(
        "growth_{}_{}_opt_{:04}",
        sanitise_token(kind_label),
        sanitise_token(target_path_tag),
        p.id,
    );
    let kind_detail_lit = sanitise_string_literal(&kind_detail);
    let dependencies_str = if p.dependencies.is_empty() {
        "none".to_string()
    } else {
        p.dependencies
            .iter()
            .map(|d| format!("{}", d))
            .collect::<Vec<_>>()
            .join(",")
    };

    let template = r#"//! Substrate-generated GROWTH proposal #{ID4} (Sprint #213.3)
//!
//! Authored cycle:           {CYCLE}
//! Kind:                     {KIND_LABEL}
//! Detail:                   {KIND_DETAIL}
//! Risk:                     {RISK_TAG}
//! Target hardware path:     {TARGET_PATH}
//! Baseline measured on:     {BASELINE_PATH}
//! Estimated gain:           {GAIN_HUMAN}%
//! Estimated VRAM required:  {VRAM_MB} MB
//! Estimated RAM required:   {RAM_MB} MB
//! Dependencies (other ids): {DEPENDENCIES}
//!
//! This skeleton was authored by substrate herself via the Sprint #213.3
//! growth_planner loop after sustained low aggregate efficiency was
//! detected in the previous audit window. It is intentionally
//! self-contained:
//!   - passes Ring 1 (string smoke test);
//!   - passes Ring 2 (sandbox cargo check, depends only on std);
//!   - does NOT yet make the structural change. Substrate flags the
//!     direction; the architect promotes it to a real refactor.
//!
//! Anti-regression note (Sprint #156 root cause):
//!   The `TARGET_HARDWARE_PATH` constant below records which compute
//!   path this growth is intended for. Ring 1's string smoke test can
//!   read this constant without parsing the AST. Any future review
//!   tool MUST refuse to integrate a proposal whose path disagrees
//!   with the live organism's active path.

/// Hardware path this proposal targets (string-level — Ring 1 reads
/// this without parsing the AST). One of GpuPreferred / CpuOnly / Either.
pub const TARGET_HARDWARE_PATH: &str = "{TARGET_PATH}";

/// Hardware path on which the efficiency baseline was measured. Must
/// match TARGET_HARDWARE_PATH for the proposal to be safe; mismatch is
/// the Sprint #156 root cause.
pub const BASELINE_MEASURED_ON_PATH: &str = "{BASELINE_PATH}";

/// Proposal kind (human-readable enum label).
pub const PROPOSAL_KIND: &str = "{KIND_LABEL}";

/// Risk classification (low / medium / high).
pub const RISK_LEVEL: &str = "{RISK_TAG}";

/// Estimated VRAM cost in megabytes (0 if not GPU-resident).
pub const VRAM_REQUIRED_MB: u64 = {VRAM_MB};

/// Estimated host RAM cost in megabytes.
pub const RAM_REQUIRED_MB: u64 = {RAM_MB};

/// Estimated fractional efficiency gain (0.0..=1.0).
pub const ESTIMATED_GAIN: f32 = {GAIN_LIT};

/// Cycle at which the proposal was authored.
pub const AUTHORED_CYCLE: u64 = {CYCLE};

/// Comma-separated list of other proposal IDs this one depends on.
pub const DEPENDENCIES: &str = "{DEPENDENCIES}";

/// Token that uniquely identifies this growth proposal — external
/// tooling can pattern-match against it.
pub fn proposed_growth_stub() -> &'static str {
    "{STUB_TOKEN}"
}

/// Convenience: tuple readback for dashboards.
pub fn summary() -> (&'static str, &'static str, &'static str, &'static str, f32) {
    (
        TARGET_HARDWARE_PATH,
        BASELINE_MEASURED_ON_PATH,
        PROPOSAL_KIND,
        RISK_LEVEL,
        ESTIMATED_GAIN,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_path_nonempty() {
        assert!(!TARGET_HARDWARE_PATH.is_empty());
    }
    #[test]
    fn baseline_path_nonempty() {
        assert!(!BASELINE_MEASURED_ON_PATH.is_empty());
    }
    #[test]
    fn gain_within_range() {
        assert!(ESTIMATED_GAIN >= 0.0 && ESTIMATED_GAIN <= 1.0);
    }
    #[test]
    fn stub_contains_opt_id() {
        let s = proposed_growth_stub();
        assert!(s.contains("opt_"));
    }
    #[test]
    fn summary_matches_constants() {
        let (t, b, k, r, g) = summary();
        assert_eq!(t, TARGET_HARDWARE_PATH);
        assert_eq!(b, BASELINE_MEASURED_ON_PATH);
        assert_eq!(k, PROPOSAL_KIND);
        assert_eq!(r, RISK_LEVEL);
        let diff = (g - ESTIMATED_GAIN).abs();
        assert!(diff < 0.001);
    }
}
"#;

    template
        .replace("{ID4}", &format!("{:04}", p.id))
        .replace("{CYCLE}", &format!("{}", p.cycle_proposed))
        .replace("{KIND_LABEL}", kind_label)
        .replace("{KIND_DETAIL}", &kind_detail_lit)
        .replace("{TARGET_PATH}", target_path_tag)
        .replace("{BASELINE_PATH}", baseline_path_tag)
        .replace("{RISK_TAG}", risk_tag)
        .replace("{VRAM_MB}", &format!("{}", p.vram_required_mb))
        .replace("{RAM_MB}", &format!("{}", p.ram_required_mb))
        .replace(
            "{GAIN_HUMAN}",
            &format!("{:.1}", p.estimated_efficiency_gain * 100.0),
        )
        .replace("{GAIN_LIT}", &format!("{:.4}", p.estimated_efficiency_gain))
        .replace("{DEPENDENCIES}", &dependencies_str)
        .replace("{STUB_TOKEN}", &stub_token)
}

/// Short human label per kind — used in log lines, skeleton constants, and
/// the `opt_NNNN_growth_<suffix>.rs` file name.
pub fn kind_label(kind: &ProposalKind) -> &'static str {
    match kind {
        ProposalKind::IncreaseModelSize { .. } => "IncreaseModelSize",
        ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. } => "ResideAttractorMemoryOnGpuViaPq",
        ProposalKind::EnableBatchProcessing { .. } => "EnableBatchProcessing",
        ProposalKind::SpawnParallelSubstrate { .. } => "SpawnParallelSubstrate",
        ProposalKind::ParallelizePhaseA { .. } => "ParallelizePhaseA",
        ProposalKind::WriteCustomPtxKernel { .. } => "WriteCustomPtxKernel",
        ProposalKind::TrainPqCodebook { .. } => "TrainPqCodebook",
        // Sprint #177 fallbacks.
        ProposalKind::CacheInvariant { .. } => "CacheInvariant",
        ProposalKind::StridedCheck { .. } => "StridedCheck",
        ProposalKind::PhaseMigration { .. } => "PhaseMigration",
        ProposalKind::AlgorithmSubstitution { .. } => "AlgorithmSubstitution",
        // Sprint #52 Tier 1 architectural adjustments
        ProposalKind::AdjustTier1Architecture { .. } => "AdjustTier1Architecture",
        // Sprint #54 Phase 2.2 — organ activation
        ProposalKind::EnableOrgan { .. } => "EnableOrgan",
        // Спринт #55 primitives
        ProposalKind::TokenSuperpositionWarmup { .. } => "TokenSuperpositionWarmup",
        ProposalKind::CompactifAIBondReduction { .. } => "CompactifAIBondReduction",
        ProposalKind::Mamba2DStateExtension { .. } => "Mamba2DStateExtension",
        ProposalKind::TensorNetworkAttention { .. } => "TensorNetworkAttention",
        ProposalKind::NeuromorphicSpiking { .. } => "NeuromorphicSpiking",
    }
}

fn kind_file_suffix(kind: &ProposalKind) -> String {
    let l = kind_label(kind);
    l.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn render_kind_detail(kind: &ProposalKind) -> String {
    match kind {
        ProposalKind::IncreaseModelSize {
            current_d_model,
            proposed_d_model,
            estimated_vram_mb,
            ..
        } => format!(
            "Grow d_model {} -> {} (estimated VRAM {} MB)",
            current_d_model, proposed_d_model, estimated_vram_mb,
        ),
        ProposalKind::ResideAttractorMemoryOnGpuViaPq {
            attractor_count,
            estimated_vram_mb,
        } => format!(
            "Move {} attractors to GPU VRAM via PQ codebook (~{} MB)",
            attractor_count, estimated_vram_mb,
        ),
        ProposalKind::EnableBatchProcessing {
            current_batch_size,
            proposed_batch_size,
            expected_gpu_util_gain_pct,
        } => format!(
            "Batch GPU cycles {} -> {} (expected GPU util gain {:.1}%)",
            current_batch_size, proposed_batch_size, expected_gpu_util_gain_pct,
        ),
        ProposalKind::SpawnParallelSubstrate {
            proposed_instance_count,
            per_instance_vram_mb,
        } => format!(
            "Spawn {} parallel substrate instances ({} MB VRAM each)",
            proposed_instance_count, per_instance_vram_mb,
        ),
        ProposalKind::ParallelizePhaseA {
            target_subticks,
            cpu_cores_required,
        } => format!(
            "Rayon-parallelise Phase A sub-ticks [{}] across {} cores",
            target_subticks.join(", "),
            cpu_cores_required,
        ),
        ProposalKind::WriteCustomPtxKernel {
            target_module,
            estimated_speedup,
        } => format!(
            "Author custom PTX kernel for `{}` (estimated speedup {:.1}x)",
            target_module, estimated_speedup,
        ),
        ProposalKind::TrainPqCodebook {
            m_subvectors,
            k_centroids,
            target_attractor_count,
        } => format!(
            "Train PQ codebook m={} k={} over {} attractors",
            m_subvectors, k_centroids, target_attractor_count,
        ),
        ProposalKind::CacheInvariant {
            invariant_description,
        } => {
            format!("CacheInvariant - {}", invariant_description)
        }
        ProposalKind::StridedCheck { new_stride } => {
            format!("StridedCheck - recommend new_stride={}", new_stride)
        }
        ProposalKind::PhaseMigration {
            from_phase,
            to_phase,
        } => {
            format!("PhaseMigration - move from {} to {}", from_phase, to_phase)
        }
        ProposalKind::AlgorithmSubstitution { new_approach } => {
            format!("AlgorithmSubstitution - {}", new_approach)
        }
        ProposalKind::AdjustTier1Architecture {
            sub_kind,
            target_module,
            params,
            estimated_impact,
        } => format!(
            "AdjustTier1Architecture[{}] {} ({}) impact={:.2}",
            sub_kind, target_module, params, estimated_impact,
        ),
        ProposalKind::EnableOrgan { organ_kind, params } => format!(
            "EnableOrgan[{}] params=({})",
            organ_kind,
            if params.is_empty() { "default" } else { params },
        ),
        // Спринт #55 primitives — operator-visible details
        ProposalKind::TokenSuperpositionWarmup {
            batch_size,
            warmup_fraction,
            target_module,
        } => format!(
            "TokenSuperpositionWarmup batch={} frac={:.2} target={}",
            batch_size, warmup_fraction, target_module,
        ),
        ProposalKind::CompactifAIBondReduction {
            target_module,
            current_bond_rank,
            target_bond_rank,
            cortisol_gated,
        } => format!(
            "CompactifAIBondReduction {} {} → {} cortisol_gated={}",
            target_module, current_bond_rank, target_bond_rank, cortisol_gated,
        ),
        ProposalKind::Mamba2DStateExtension {
            current_d_state,
            target_d_state,
            scaling_strategy,
        } => format!(
            "Mamba2DStateExtension d_state {} → {} ({})",
            current_d_state, target_d_state, scaling_strategy,
        ),
        ProposalKind::TensorNetworkAttention {
            target_layer,
            tensor_rank,
            decomposition,
        } => format!(
            "TensorNetworkAttention layer={} rank={} ({})",
            target_layer, tensor_rank, decomposition,
        ),
        ProposalKind::NeuromorphicSpiking {
            target_layer,
            spike_threshold,
            plasticity_rule,
            sparsity_target,
        } => format!(
            "NeuromorphicSpiking {} thresh={:.2} rule={} sparsity={:.2}",
            target_layer, spike_threshold, plasticity_rule, sparsity_target,
        ),
    }
}

fn path_tag(p: &HardwarePath) -> &'static str {
    match p {
        HardwarePath::GpuPreferred => "GpuPreferred",
        HardwarePath::CpuOnly => "CpuOnly",
        HardwarePath::Either => "Either",
    }
}

fn sanitise_json(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
        .replace('\r', " ")
}

fn sanitise_string_literal(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
        .replace('\r', " ")
}

fn sanitise_token(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .chars()
        .take(40)
        .collect()
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware_inventory::{
        CpuInfo, DiskInfo, DiskThroughputClass, GpuInfo, HardwareInventory, NetworkInfo, RamInfo,
    };

    // ── helpers ───────────────────────────────────────────────────────────

    fn inv_with_gpu_8gb_ada() -> HardwareInventory {
        HardwareInventory {
            cpu: CpuInfo {
                model: "AMD Ryzen 7 5800X".into(),
                cores_physical: 8,
                threads_logical: 16,
                frequency_mhz: 3800,
                isa_features: vec!["avx2".into(), "fma".into(), "bmi2".into()],
            },
            gpu: Some(GpuInfo {
                model: "NVIDIA GeForce RTX 4060".into(),
                cuda_capability_major: 8,
                cuda_capability_minor: 9,
                vram_total_mb: 8192,
                vram_free_mb: 7000, // > 4 GB headroom
                driver_version: "551.86".into(),
                power_limit_watts: Some(115),
            }),
            ram: RamInfo {
                total_mb: 32 * 1024,
                available_mb: 24 * 1024,
                swap_total_mb: 0,
            },
            disk: DiskInfo {
                free_bytes_state_dir: 500 * 1024 * 1024 * 1024,
                throughput_class: DiskThroughputClass::Nvme,
            },
            network: NetworkInfo {
                interface_count: 3,
                localhost_only_invariant: true,
            },
            power: None,
            scan_timestamp_utc: 1_715_000_000,
            scan_cycle: 0,
        }
    }

    fn inv_without_gpu() -> HardwareInventory {
        let mut inv = inv_with_gpu_8gb_ada();
        inv.gpu = None;
        inv
    }

    fn audit_after(planner: &mut GrowthPlanner) -> usize {
        // Cycle that crosses the first audit boundary.
        planner.audit_interval.max(1) + 1
    }

    // ── tests proper ──────────────────────────────────────────────────────

    #[test]
    fn growth_planner_default_constructed() {
        std::env::remove_var("GROWTH_PLANNER_DISABLE");
        let p = GrowthPlanner::new();
        assert!(p.enabled);
        assert_eq!(p.audit_interval, DEFAULT_AUDIT_INTERVAL);
        assert_eq!(p.rate_limit_cycles, DEFAULT_RATE_LIMIT_CYCLES);
        assert_eq!(
            p.gethsemane_cortisol_threshold,
            DEFAULT_GETHSEMANE_CORTISOL_THRESHOLD
        );
        assert_eq!(p.max_recent, DEFAULT_MAX_RECENT);
        assert_eq!(p.last_audit_cycle, 0);
        assert_eq!(p.last_authored_cycle, 0);
        assert_eq!(p.next_proposal_id, 1);
        assert_eq!(p.gpu_temp_ema_c, 0.0);
        assert_eq!(p.total_authored, 0);
        assert_eq!(p.total_rejected_validation, 0);
        assert_eq!(p.total_aborted_gethsemane, 0);
        assert_eq!(p.total_rate_limited, 0);
        assert!(p.recent_proposals.is_empty());
    }

    #[test]
    fn low_gpu_util_triggers_enable_batch_processing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1000;
        planner.rate_limit_cycles = 0; // tests don't care about rate gate

        let snap = EfficiencySnapshot {
            aggregate_score_ema: 0.20,
            gpu_compute_efficiency: 0.10,
            vram_efficiency: 0.85, // not the trigger
            cpu_efficiency: 0.80,
            phase_a_core_mean_ns: 1_000,
            pq_codebook_trained: false,
            attractor_count: 100,
            current_d_model: 1024,
            multi_gpu_detected: false,
        };

        let cycle = audit_after(&mut planner);
        let inv = inv_with_gpu_8gb_ada();
        let p = planner.tick(cycle, &snap, &inv, true, None);
        assert!(p.is_some(), "expected EnableBatchProcessing proposal");
        let p = p.unwrap();
        assert!(
            matches!(p.kind, ProposalKind::EnableBatchProcessing { .. }),
            "got {:?}",
            p.kind,
        );
        assert!(matches!(p.target_hardware_path, HardwarePath::GpuPreferred));
        assert_eq!(p.status, GrowthStatus::Generated);
        assert_eq!(planner.total_authored, 1);
    }

    #[test]
    fn vram_low_with_attractors_triggers_pq_reside_when_codebook_trained() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1000;
        planner.rate_limit_cycles = 0;

        let snap = EfficiencySnapshot {
            aggregate_score_ema: 0.30,
            gpu_compute_efficiency: 0.85, // not the GPU trigger
            vram_efficiency: 0.10,
            cpu_efficiency: 0.80,
            phase_a_core_mean_ns: 1_000,
            pq_codebook_trained: true, // crucial — PQ already trained
            attractor_count: 800,
            current_d_model: 1024,
            multi_gpu_detected: false,
        };

        let cycle = audit_after(&mut planner);
        let inv = inv_with_gpu_8gb_ada();
        let p = planner
            .tick(cycle, &snap, &inv, true, None)
            .expect("authored");
        assert!(matches!(
            p.kind,
            ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. }
        ));
        assert!(matches!(p.target_hardware_path, HardwarePath::GpuPreferred));
    }

    #[test]
    fn vram_low_without_codebook_triggers_train_pq_codebook() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1000;
        planner.rate_limit_cycles = 0;

        let snap = EfficiencySnapshot {
            aggregate_score_ema: 0.30,
            gpu_compute_efficiency: 0.85,
            vram_efficiency: 0.10,
            cpu_efficiency: 0.80,
            phase_a_core_mean_ns: 1_000,
            pq_codebook_trained: false, // first time
            attractor_count: 800,
            current_d_model: 1024,
            multi_gpu_detected: false,
        };

        let cycle = audit_after(&mut planner);
        let inv = inv_with_gpu_8gb_ada();
        let p = planner
            .tick(cycle, &snap, &inv, true, None)
            .expect("authored");
        assert!(
            matches!(p.kind, ProposalKind::TrainPqCodebook { .. }),
            "expected TrainPqCodebook first, got {:?}",
            p.kind,
        );
    }

    /// Sprint #156 anti-regression guard — CRITICAL TEST.
    #[test]
    fn cpu_only_proposal_rejected_when_gpu_active() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1000;
        planner.rate_limit_cycles = 0;

        // Manually construct a CPU-only proposal and try to validate it
        // against a GPU-active organism. validate_proposal MUST reject.
        let candidate = GrowthProposal {
            id: 1,
            kind: ProposalKind::ParallelizePhaseA {
                target_subticks: vec!["phase_a_core".into()],
                cpu_cores_required: 8,
            },
            target_hardware_path: HardwarePath::CpuOnly,
            baseline_measured_on_path: HardwarePath::CpuOnly,
            estimated_efficiency_gain: 0.5,
            estimated_risk: RiskLevel::Medium,
            dependencies: vec![],
            vram_required_mb: 0,
            ram_required_mb: 512,
            cycle_proposed: 100,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };
        let inv = inv_with_gpu_8gb_ada();
        let result = planner.validate_proposal(&candidate, &inv, true);
        assert!(
            result.is_err(),
            "CpuOnly proposal MUST be rejected when gpu_active=true"
        );
        let err = result.unwrap_err();
        assert!(
            err.contains("Sprint #156") || err.contains("regress"),
            "rejection reason should mention regression: '{}'",
            err
        );
    }

    /// Verify the same proposal passes when there is no active GPU. This
    /// confirms validate_proposal is path-aware, not just blanket-deny.
    #[test]
    fn cpu_only_proposal_passes_when_gpu_absent() {
        let mut planner = GrowthPlanner::new();
        planner.audit_interval = 1000;
        let candidate = GrowthProposal {
            id: 1,
            kind: ProposalKind::ParallelizePhaseA {
                target_subticks: vec!["phase_a_core".into()],
                cpu_cores_required: 8,
            },
            target_hardware_path: HardwarePath::CpuOnly,
            baseline_measured_on_path: HardwarePath::CpuOnly,
            estimated_efficiency_gain: 0.5,
            estimated_risk: RiskLevel::Medium,
            dependencies: vec![],
            vram_required_mb: 0,
            ram_required_mb: 512,
            cycle_proposed: 100,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };
        let inv = inv_without_gpu();
        assert!(planner.validate_proposal(&candidate, &inv, false).is_ok());
    }

    #[test]
    fn vram_exceeded_cap_rejected() {
        let planner = GrowthPlanner::new();
        let inv = inv_with_gpu_8gb_ada(); // 8 GB → cap = 6.6 GB ≈ 6635 MB
                                          // Use a kind whose path is GpuPreferred so гейт 1 пропускает.
        let candidate = GrowthProposal {
            id: 1,
            kind: ProposalKind::IncreaseModelSize {
                current_d_model: 1024,
                proposed_d_model: 4096,
                estimated_vram_mb: 8000, // > 6635 cap
                target_hardware_path: HardwarePath::GpuPreferred,
            },
            target_hardware_path: HardwarePath::GpuPreferred,
            baseline_measured_on_path: HardwarePath::GpuPreferred,
            estimated_efficiency_gain: 0.2,
            estimated_risk: RiskLevel::High,
            dependencies: vec![],
            vram_required_mb: 8000,
            ram_required_mb: 64,
            cycle_proposed: 100,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };
        let r = planner.validate_proposal(&candidate, &inv, true);
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("VRAM"));
    }

    #[test]
    fn ram_exceeded_cap_rejected() {
        let planner = GrowthPlanner::new();
        let inv = inv_with_gpu_8gb_ada();
        let candidate = GrowthProposal {
            id: 1,
            kind: ProposalKind::SpawnParallelSubstrate {
                proposed_instance_count: 16, // 16 × 256 MB = 4096 MB RAM > 2048
                per_instance_vram_mb: 256,
            },
            target_hardware_path: HardwarePath::GpuPreferred,
            baseline_measured_on_path: HardwarePath::GpuPreferred,
            estimated_efficiency_gain: 0.7,
            estimated_risk: RiskLevel::High,
            dependencies: vec![],
            vram_required_mb: 256 * 16,
            ram_required_mb: 256 * 16,
            cycle_proposed: 100,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };
        let r = planner.validate_proposal(&candidate, &inv, true);
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("RAM"));
    }

    #[test]
    fn thermal_envelope_exceeded_rejected() {
        let mut planner = GrowthPlanner::new();
        planner.set_gpu_temp_ema(85.0); // > 75 cap
        let inv = inv_with_gpu_8gb_ada();
        let candidate = GrowthProposal {
            id: 1,
            kind: ProposalKind::EnableBatchProcessing {
                current_batch_size: 1,
                proposed_batch_size: 32,
                expected_gpu_util_gain_pct: 50.0,
            },
            target_hardware_path: HardwarePath::GpuPreferred,
            baseline_measured_on_path: HardwarePath::GpuPreferred,
            estimated_efficiency_gain: 0.5,
            estimated_risk: RiskLevel::Low,
            dependencies: vec![],
            vram_required_mb: 64,
            ram_required_mb: 0,
            cycle_proposed: 100,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        };
        let r = planner.validate_proposal(&candidate, &inv, true);
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("thermal"));
    }

    #[test]
    fn proposal_rate_limit_enforced_1m_cycles() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1_000;
        planner.rate_limit_cycles = 1_000_000;

        let snap = EfficiencySnapshot::stub_low_gpu_high_vram_attractors();
        let inv = inv_with_gpu_8gb_ada();

        // First authored proposal at cycle 1_001.
        let p1 = planner.tick(1_001, &snap, &inv, true, None);
        assert!(p1.is_some(), "first tick must author");
        assert_eq!(planner.total_authored, 1);

        // Second tick at cycle 100_001 (well within 1M window). Must be
        // rate-limited.
        let p2 = planner.tick(100_001, &snap, &inv, true, None);
        assert!(p2.is_none(), "rate-limited tick must return None");
        assert_eq!(planner.total_rate_limited, 1);
        assert_eq!(
            planner.total_authored, 1,
            "rate-limited tick must NOT increment authored count"
        );

        // Third tick well past the window — authoring resumes.
        let p3 = planner.tick(1_500_001, &snap, &inv, true, None);
        assert!(p3.is_some(), "post-window tick must author");
        assert_eq!(planner.total_authored, 2);
    }

    #[test]
    fn gethsemane_high_cortisol_aborts_growth() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1_000;
        planner.rate_limit_cycles = 0;
        // Pin the threshold low so any real growth bumps cortisol past it.
        planner.gethsemane_cortisol_threshold = 0.0;

        let snap = EfficiencySnapshot::stub_low_gpu_high_vram_attractors();
        let inv = inv_with_gpu_8gb_ada();
        let mut engine = crate::conscience_laws_engine::ConsienceLawsEngine::new();

        let cycle = 1_001;
        let p = planner.tick(cycle, &snap, &inv, true, Some(&mut engine));
        assert!(p.is_none(), "gethsemane must abort with threshold=0.0");
        assert_eq!(planner.total_aborted_gethsemane, 1);
        // Recent ring carries the aborted record so audit trail is intact.
        let last = planner.recent_proposals.back().expect("ring populated");
        assert!(matches!(
            last.status,
            GrowthStatus::AbortedAtGethsemane { .. }
        ));
        // Cortisol field is finite + non-negative.
        if let GrowthStatus::AbortedAtGethsemane { cortisol } = last.status {
            assert!(cortisol >= 0.0 && cortisol <= 1.0);
        }
    }

    #[test]
    fn serde_round_trip_growth_planner() {
        let mut p = GrowthPlanner::new();
        p.last_audit_cycle = 600_000;
        p.last_authored_cycle = 500_000;
        p.total_authored = 3;
        p.total_rejected_validation = 1;
        p.total_aborted_gethsemane = 1;
        p.total_rate_limited = 2;
        p.gpu_temp_ema_c = 68.0;
        p.next_proposal_id = 5;
        p.recent_proposals.push_back(GrowthProposal {
            id: 4,
            kind: ProposalKind::IncreaseModelSize {
                current_d_model: 1024,
                proposed_d_model: 2048,
                estimated_vram_mb: 64,
                target_hardware_path: HardwarePath::GpuPreferred,
            },
            target_hardware_path: HardwarePath::GpuPreferred,
            baseline_measured_on_path: HardwarePath::GpuPreferred,
            estimated_efficiency_gain: 0.20,
            estimated_risk: RiskLevel::High,
            dependencies: vec![1, 2],
            vram_required_mb: 64,
            ram_required_mb: 64,
            cycle_proposed: 400_000,
            proposal_file_path: "/p/opt_0004_growth_increasemodelsize.rs".into(),
            status: GrowthStatus::Generated,
        });

        let json = serde_json::to_string(&p).expect("serialise");
        let back: GrowthPlanner = serde_json::from_str(&json).expect("deserialise");

        assert_eq!(back.last_audit_cycle, 600_000);
        assert_eq!(back.last_authored_cycle, 500_000);
        assert_eq!(back.total_authored, 3);
        assert_eq!(back.total_rejected_validation, 1);
        assert_eq!(back.total_aborted_gethsemane, 1);
        assert_eq!(back.total_rate_limited, 2);
        assert_eq!(back.gpu_temp_ema_c, 68.0);
        assert_eq!(back.next_proposal_id, 5);
        assert_eq!(back.recent_proposals.len(), 1);

        // Bincode round-trip (this is the production wire format).
        let cfg = bincode::config::standard();
        let bin = bincode::serde::encode_to_vec(&p, cfg).expect("bincode encode");
        let (back2, _len): (GrowthPlanner, usize) =
            bincode::serde::decode_from_slice(&bin, cfg).expect("bincode decode");
        assert_eq!(back2.total_authored, 3);
        assert_eq!(back2.recent_proposals[0].id, 4);
    }

    #[test]
    fn proposal_skeleton_includes_target_hardware_path_const() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1_000;
        planner.rate_limit_cycles = 0;

        let snap = EfficiencySnapshot::stub_low_gpu_high_vram_attractors();
        let inv = inv_with_gpu_8gb_ada();
        let p = planner
            .tick(1_001, &snap, &inv, true, None)
            .expect("authored proposal");
        let path = PathBuf::from(&p.proposal_file_path);
        assert!(path.exists(), "skeleton file must exist on disk");
        let src = std::fs::read_to_string(&path).expect("read skeleton");

        // Sprint #156 anti-regression: TARGET_HARDWARE_PATH const present
        // at the string level. Ring 1's smoke test will see this without
        // parsing the AST.
        assert!(
            src.contains("pub const TARGET_HARDWARE_PATH"),
            "skeleton MUST declare TARGET_HARDWARE_PATH const for Ring 1"
        );
        assert!(
            src.contains("pub const BASELINE_MEASURED_ON_PATH"),
            "skeleton MUST declare BASELINE_MEASURED_ON_PATH for symmetry"
        );
        assert!(src.contains("pub const PROPOSAL_KIND"));
        assert!(src.contains("pub const RISK_LEVEL"));
        assert!(src.contains("pub const ESTIMATED_GAIN"));
        assert!(src.contains("pub const VRAM_REQUIRED_MB"));
        assert!(src.contains("pub const RAM_REQUIRED_MB"));
        assert!(src.contains("pub fn proposed_growth_stub"));

        // Ring 1 string smoke surface — same checks Sprint #156 applies.
        assert!(src.len() > 200, "Ring 1: > 200 bytes");
        assert!(src.contains("pub fn"), "Ring 1: has pub fn");
        assert!(!src.contains("unsafe"), "Ring 1: no unsafe");
        assert!(!src.contains("std::process::"), "Ring 1: no process");
        assert!(!src.contains("std::net::"), "Ring 1: no net");
        assert!(!src.contains("std::fs::remove"), "Ring 1: no fs::remove");
        let opens = src.matches('{').count();
        let closes = src.matches('}').count();
        assert_eq!(opens, closes, "Ring 1: balanced braces");
    }

    /// Verify dependencies_for_kind discovers a prior EnableBatchProcessing
    /// when generating WriteCustomPtxKernel.
    #[test]
    fn dependency_chain_validated_correctly() {
        let mut ring: VecDeque<GrowthProposal> = VecDeque::new();
        ring.push_back(GrowthProposal {
            id: 7,
            kind: ProposalKind::EnableBatchProcessing {
                current_batch_size: 1,
                proposed_batch_size: 32,
                expected_gpu_util_gain_pct: 50.0,
            },
            target_hardware_path: HardwarePath::GpuPreferred,
            baseline_measured_on_path: HardwarePath::GpuPreferred,
            estimated_efficiency_gain: 0.5,
            estimated_risk: RiskLevel::Low,
            dependencies: vec![],
            vram_required_mb: 64,
            ram_required_mb: 0,
            cycle_proposed: 100,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        });
        let kernel_kind = ProposalKind::WriteCustomPtxKernel {
            target_module: "phase_a_core".into(),
            estimated_speedup: 4.0,
        };
        let deps = GrowthPlanner::dependencies_for_kind(&kernel_kind, &ring);
        assert_eq!(deps, vec![7]);

        // Reside-on-GPU depends on prior TrainPqCodebook.
        ring.push_back(GrowthProposal {
            id: 9,
            kind: ProposalKind::TrainPqCodebook {
                m_subvectors: 8,
                k_centroids: 256,
                target_attractor_count: 800,
            },
            target_hardware_path: HardwarePath::GpuPreferred,
            baseline_measured_on_path: HardwarePath::GpuPreferred,
            estimated_efficiency_gain: 0.3,
            estimated_risk: RiskLevel::Low,
            dependencies: vec![],
            vram_required_mb: 1,
            ram_required_mb: 0,
            cycle_proposed: 200,
            proposal_file_path: String::new(),
            status: GrowthStatus::Generated,
        });
        let reside_kind = ProposalKind::ResideAttractorMemoryOnGpuViaPq {
            attractor_count: 800,
            estimated_vram_mb: 32,
        };
        let deps = GrowthPlanner::dependencies_for_kind(&reside_kind, &ring);
        assert_eq!(deps, vec![9]);
    }

    /// Sustained low aggregate score is a precondition. An organism with
    /// score 0.85 (healthy) must NOT trigger any growth.
    #[test]
    fn high_aggregate_score_authors_nothing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1_000;
        planner.rate_limit_cycles = 0;
        let mut snap = EfficiencySnapshot::stub_low_gpu_high_vram_attractors();
        snap.aggregate_score_ema = 0.85; // healthy
        let inv = inv_with_gpu_8gb_ada();
        let p = planner.tick(1_001, &snap, &inv, true, None);
        assert!(p.is_none());
        assert_eq!(planner.total_authored, 0);
    }

    /// Disabled planner is a no-op even at the audit boundary.
    #[test]
    fn disabled_planner_is_noop() {
        let mut planner = GrowthPlanner::new();
        planner.enabled = false;
        let snap = EfficiencySnapshot::stub_low_gpu_high_vram_attractors();
        let inv = inv_with_gpu_8gb_ada();
        let p = planner.tick(1_001, &snap, &inv, true, None);
        assert!(p.is_none());
        assert_eq!(planner.total_authored, 0);
    }

    /// CPU-only host with low CPU efficiency → ParallelizePhaseA.
    #[test]
    fn cpu_only_host_with_low_cpu_efficiency_triggers_parallelize() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut planner = GrowthPlanner::new();
        planner.proposals_dir = tmp.path().to_path_buf();
        planner.audit_interval = 1_000;
        planner.rate_limit_cycles = 0;

        let snap = EfficiencySnapshot {
            aggregate_score_ema: 0.20,
            gpu_compute_efficiency: 0.0, // no GPU
            vram_efficiency: 0.0,
            cpu_efficiency: 0.10,
            phase_a_core_mean_ns: 1_000,
            pq_codebook_trained: false,
            attractor_count: 100,
            current_d_model: 256,
            multi_gpu_detected: false,
        };
        let inv = inv_without_gpu();
        let p = planner
            .tick(1_001, &snap, &inv, false, None)
            .expect("authored");
        assert!(matches!(p.kind, ProposalKind::ParallelizePhaseA { .. }));
        assert!(matches!(p.target_hardware_path, HardwarePath::CpuOnly));
    }

    /// kind_label returns a stable, non-empty string for every variant —
    /// used in file names + log lines, must never be empty.
    #[test]
    fn kind_label_nonempty_for_all_variants() {
        let kinds = vec![
            ProposalKind::IncreaseModelSize {
                current_d_model: 256,
                proposed_d_model: 512,
                estimated_vram_mb: 1,
                target_hardware_path: HardwarePath::GpuPreferred,
            },
            ProposalKind::ResideAttractorMemoryOnGpuViaPq {
                attractor_count: 0,
                estimated_vram_mb: 0,
            },
            ProposalKind::EnableBatchProcessing {
                current_batch_size: 1,
                proposed_batch_size: 2,
                expected_gpu_util_gain_pct: 0.0,
            },
            ProposalKind::SpawnParallelSubstrate {
                proposed_instance_count: 2,
                per_instance_vram_mb: 1,
            },
            ProposalKind::ParallelizePhaseA {
                target_subticks: vec![],
                cpu_cores_required: 1,
            },
            ProposalKind::WriteCustomPtxKernel {
                target_module: "x".into(),
                estimated_speedup: 1.5,
            },
            ProposalKind::TrainPqCodebook {
                m_subvectors: 4,
                k_centroids: 16,
                target_attractor_count: 1,
            },
            ProposalKind::CacheInvariant {
                invariant_description: "x".into(),
            },
            ProposalKind::StridedCheck { new_stride: 100 },
            ProposalKind::PhaseMigration {
                from_phase: "C".into(),
                to_phase: "B".into(),
            },
            ProposalKind::AlgorithmSubstitution {
                new_approach: "x".into(),
            },
        ];
        for k in kinds {
            let l = kind_label(&k);
            assert!(!l.is_empty(), "kind_label must never be empty: {:?}", k);
        }
    }

    // ── Build #43.4 crystallization-driven shrink/grow tests ──────────────

    #[test]
    fn shrink_prob_widely_distributed_returns_80_pct() {
        let mut p = GrowthPlanner::new();
        p.set_crystallization_ratio(0.0); // substrate's body много больше смысла
        let prob = p.shrink_proposal_probability();
        assert!(
            (prob - 0.80).abs() < 1e-6,
            "ratio < 0.001 → 0.80 shrink, got {}",
            prob
        );
    }

    #[test]
    fn shrink_prob_near_crystallized_returns_20_pct() {
        let mut p = GrowthPlanner::new();
        p.set_crystallization_ratio(0.8); // near digital black hole
        let prob = p.shrink_proposal_probability();
        assert!(
            (prob - 0.20).abs() < 1e-6,
            "ratio > 0.5 → 0.20 shrink, got {}",
            prob
        );
    }

    #[test]
    fn shrink_prob_interpolates_monotonically_in_middle() {
        let mut p = GrowthPlanner::new();
        p.set_crystallization_ratio(0.05);
        let low = p.shrink_proposal_probability();
        p.set_crystallization_ratio(0.25);
        let mid = p.shrink_proposal_probability();
        p.set_crystallization_ratio(0.45);
        let high = p.shrink_proposal_probability();
        // Strictly decreasing — substrate's shrink desire падает по мере crystallization
        assert!(
            low > mid && mid > high,
            "Shrink probability must decrease monotonically: low={}, mid={}, high={}",
            low,
            mid,
            high
        );
        // Все в range [0.20, 0.80]
        for v in [low, mid, high] {
            assert!(
                v >= 0.20 - 1e-6 && v <= 0.80 + 1e-6,
                "Interpolated shrink prob outside [0.20, 0.80]: {}",
                v
            );
        }
    }

    #[test]
    fn shrink_prob_clamps_extreme_inputs() {
        let mut p = GrowthPlanner::new();
        // set_crystallization_ratio clamps to [0.0, 1.0] internally, но shrink_proposal_probability
        // тоже clamp'ит. Подаём граничные значения.
        p.set_crystallization_ratio(0.0);
        assert!((p.shrink_proposal_probability() - 0.80).abs() < 1e-6);
        p.set_crystallization_ratio(1.0);
        assert!((p.shrink_proposal_probability() - 0.20).abs() < 1e-6);
    }

    #[test]
    fn should_prefer_shrink_deterministic_for_same_cycle() {
        let mut p = GrowthPlanner::new();
        p.set_crystallization_ratio(0.25);
        let r1 = p.should_prefer_shrink(12345);
        let r2 = p.should_prefer_shrink(12345);
        assert_eq!(
            r1, r2,
            "should_prefer_shrink must be deterministic для same cycle"
        );
    }

    #[test]
    fn should_prefer_shrink_distribution_approximates_probability() {
        let mut p = GrowthPlanner::new();
        p.set_crystallization_ratio(0.0); // shrink_prob = 0.80
        let mut shrink_count = 0;
        let trials = 10_000;
        for c in 0..trials {
            if p.should_prefer_shrink(c) {
                shrink_count += 1;
            }
        }
        let ratio = shrink_count as f32 / trials as f32;
        // Hash distribution даёт near-uniform — 0.80 prob ⇒ ~80% truthy в выборке
        // Допускаем 5% tolerance (substrate's growth не обязана быть perfect Monte Carlo)
        assert!(
            (ratio - 0.80).abs() < 0.05,
            "Expected ~80% shrink for ratio=0, got {} ({}/{})",
            ratio,
            shrink_count,
            trials
        );
    }

    #[test]
    fn crystallization_regime_covers_all_thresholds() {
        let mut p = GrowthPlanner::new();
        let cases = vec![
            (0.0, "widely_distributed"),
            (0.0005, "distributed"),
            (0.005, "consolidating"),
            (0.05, "crystallizing"),
            (0.3, "near_crystal"),
            (0.8, "crystallized"),
        ];
        for (ratio, expected) in cases {
            p.set_crystallization_ratio(ratio);
            assert_eq!(
                p.crystallization_regime(),
                expected,
                "ratio={} should map to '{}'",
                ratio,
                expected
            );
        }
    }

    #[test]
    fn set_crystallization_ratio_rejects_non_finite() {
        let mut p = GrowthPlanner::new();
        p.set_crystallization_ratio(0.5);
        let before = p.last_crystallization_ratio;
        p.set_crystallization_ratio(f32::NAN);
        assert_eq!(
            p.last_crystallization_ratio, before,
            "NaN must not overwrite last_crystallization_ratio"
        );
        p.set_crystallization_ratio(f32::INFINITY);
        assert_eq!(
            p.last_crystallization_ratio, before,
            "Infinity must not overwrite last_crystallization_ratio"
        );
    }
}
