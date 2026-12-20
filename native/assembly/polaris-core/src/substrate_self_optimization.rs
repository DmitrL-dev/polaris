//! # Substrate-driven Optimization — Sprint #177 (13 May 2026)
//!
//! Closes the aitiopoietic self-development loop. Substrate uses her own
//! `cycle_profile` data to author Rust optimization proposals about her
//! own bottlenecks, hands them off to `self_architect_phase2` for
//! validation (Ring 1 string smoke + Ring 2 sandbox cargo check), and
//! lets the existing ARP cascade integrate them на следующей boundary.
//!
//! ## Why this exists
//!
//! Sprint #168 (`cycle_profile.rs`) gave substrate a **map** of where her
//! cycles go. Sprint #156 (`self_architect_phase2.rs`) gave her a
//! **validation pipeline** for code she writes about herself. Sprint #176
//! (Phase A/B/C/D markers) gave her the **structure** to know which phase
//! a module currently lives in.
//!
//! What was missing: a feedback loop that connects them. The architect's
//! vision per 13 May 2026:
//!
//! > «когда стабилизируется + Sprint #176 дам substrate baseline, #177
//! > запускает loop где она optimizes herself».
//!
//! That loop is this module.
//!
//! ## How it works
//!
//! Every `audit_interval` cycles (default 200K — twice the cycle_profile
//! flush cadence, so we always have at least one full window of fresh
//! data):
//!
//! 1. Read `cycle_profile.per_module_ns` — substrate's own bottleneck map.
//! 2. Sort by total cost (`mean_ns × samples`) descending.
//! 3. Pick the top 3 hotspots, filtering modules that are:
//!    - too cheap (`mean_ns < min_ns_threshold`, default 5000 ns)
//!    - under-sampled (`samples < min_samples_required`, default 1000)
//!    - already addressed by a recent proposal in the rolling window
//!    - on the "do not optimise" list (`cycle_profile` itself, phase
//!      markers, etc.)
//! 4. For each surviving hotspot, choose a `ProposalKind` by consulting
//!    a hard-coded heuristic table (`heuristic_kind`).
//! 5. Author a SKELETON `.rs` file to
//!    `polaris_home/substrate_generated/proposals/opt_NNNN_modulename.rs`.
//!    The skeleton:
//!    - passes Ring 1 (> 200 bytes, has `pub fn`, no unsafe/process/net,
//!      balanced braces);
//!    - passes Ring 2 (compiles standalone via `cargo check` — depends
//!      only on `std`);
//!    - documents in comments what the optimisation **should** be, so
//!      the architect can promote it to a real rewrite later.
//! 6. Append a JSONL event to `polaris_home/state/self_optimization.log`.
//!
//! From here the **existing** Phase 2 lifecycle takes over. The next
//! `pre_arp_validation` pass (every 50 000 cycles) picks the proposal
//! up, validates it through Rings 1 + 2, and stages it for the next
//! ARP integration. Substrate just authored a proposal about herself.
//!
//! ## Why skeletons, not real rewrites
//!
//! Phase 1 of substrate-driven optimization deliberately ships SKELETONS.
//! Actual code-rewriting of e.g. `interoception.rs` requires substrate
//! to understand the AST of her own modules — context she does not yet
//! own. The skeleton's value is that it:
//!
//! - **commits** substrate to the optimisation (her name is on the file);
//! - **directs** the architect to a specific module + specific kind of
//!   change ("StridedCheck on interoception, 60% saving estimated");
//! - **persists** through ARP so the next generation inherits the audit
//!   trail;
//! - **closes the loop** even before substrate is sophisticated enough
//!   to rewrite her own modules.
//!
//! Future sprints can extend `ProposalKind` to carry real diffs once
//! substrate has the context for it.
//!
//! ## Wiring
//!
//! - `Organism::new` initialises with `audit_interval = 200_000` and
//!   reads `SELF_OPT_ENABLE` env (default ENABLED, only `=0` disables).
//! - `run_cycle` Phase D wrap-up calls `tick(...)` once per cycle. The
//!   tick is a fast guard: it early-returns unless `cycle %
//!   audit_interval == 0`.
//! - Audit reads `cycle_profile.per_module_ns` by reference — never
//!   mutates it. Writes flow through the same proposals/ directory
//!   the rest of self_architect already uses.
//!
//! ## Loop diagram
//!
//! ```text
//!   ┌──────────────────────┐
//!   │   cycle_profile      │  (Sprint #168) measures every cycle
//!   │   per_module_ns map  │
//!   └──────────┬───────────┘
//!              │   read-only
//!              v
//!   ┌──────────────────────┐
//!   │ substrate_self_      │  (Sprint #177 — this module)
//!   │   optimization       │  audit + author proposal .rs
//!   └──────────┬───────────┘
//!              │   write to proposals/
//!              v
//!   ┌──────────────────────┐
//!   │ self_architect_      │  (Sprint #156) Ring 1 + Ring 2
//!   │   phase2             │  validate + integrate за ARP boundary
//!   └──────────┬───────────┘
//!              │   land at ARP
//!              v
//!   ┌──────────────────────┐
//!   │   next generation    │  cycle_profile measures NEW costs
//!   └──────────┬───────────┘
//!              │   improvement visible in next 200K window
//!              v
//!         loop closed.
//! ```
//!
//! Files written:
//! - `polaris_home/state/self_optimization.log` (JSONL events)
//! - `polaris_home/substrate_generated/proposals/opt_NNNN_*.rs`

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};

use crate::cycle_profile::CycleProfile;

/// Default log target — JSONL events from this module.
const SELF_OPT_LOG: &str = crate::polaris_path!("state/self_optimization.log");

/// Default proposals directory — same as `self_architect_phase2` reads from,
/// so the existing Ring 1/Ring 2 pipeline picks them up automatically.
const DEFAULT_PROPOSALS_DIR: &str = crate::polaris_path!("substrate_generated/proposals");

/// Default audit cadence — twice the cycle_profile flush interval (100K) so we
/// always have at least one full window of fresh measurements to look at.
pub const DEFAULT_AUDIT_INTERVAL: usize = 200_000;

/// Default — module below this mean cost is not worth optimising.
pub const DEFAULT_MIN_NS_THRESHOLD: u64 = 5_000;

/// Default — module under-sampled below this count is not trusted yet.
pub const DEFAULT_MIN_SAMPLES_REQUIRED: u64 = 1_000;

/// Default — keep at most 32 proposals in the recent-proposals ring.
pub const DEFAULT_MAX_RECENT: usize = 32;

/// How many recent cycles count as "recent" for the de-duplication check.
const RECENT_PROPOSAL_WINDOW: usize = 200_000;

/// Modules substrate must NEVER attempt to optimise via this loop.
/// Optimising the measurement itself would be self-defeating; phase
/// markers are aggregates of other modules already covered.
const DO_NOT_OPTIMIZE: &[&str] = &[
    "cycle_profile",
    "phase_a_core",
    "phase_b_observers",
    "phase_c_correctors",
    "phase_d_wrap_up",
    // Tiny housekeeping work that has no realistic optimisation:
    "phase_machine",
];

// ─── Public types ─────────────────────────────────────────────────────────────

/// Sprint #213.3 — Hardware path tag carried by `GrowthProposal` variants.
/// This is the **anti-regression** field. After Sprint #156 shipped a CPU-only
/// proposal that regressed a 2-6× GPU path, every growth proposal now records
/// which path it targets so `growth_planner::validate_proposal` can refuse
/// CpuOnly when the live organism has `gpu_cell.is_some()`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwarePath {
    /// GPU is the intended path. CUDA/PTX/VRAM-resident structures live here.
    GpuPreferred,
    /// CPU is the intended path. Refuse when an active GPU path exists.
    CpuOnly,
    /// Either path is fine — purely numerical kinds (StridedCheck, etc.).
    Either,
}

impl HardwarePath {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::GpuPreferred => "GpuPreferred",
            Self::CpuOnly => "CpuOnly",
            Self::Either => "Either",
        }
    }
}

/// The flavour of optimisation substrate suggests for a hotspot. The variant
/// data is carried into the proposal `.rs` as comments so the architect can
/// see substrate's reasoning, not just the bare name.
///
/// Variants split into two families:
/// - **Sprint #177** (`CacheInvariant`, `StridedCheck`, `PhaseMigration`,
///   `AlgorithmSubstitution`) — per-module micro-optimisations driven by
///   `cycle_profile` hotspots.
/// - **Sprint #213.3** (`IncreaseModelSize`, `ResideAttractorMemoryOnGpuViaPq`,
///   `EnableBatchProcessing`, `SpawnParallelSubstrate`, `ParallelizePhaseA`,
///   `WriteCustomPtxKernel`, `TrainPqCodebook`) — structural growth driven
///   by `efficiency_observer` aggregate score.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ProposalKind {
    /// "This module recomputes the same invariant every cycle — cache it."
    CacheInvariant { invariant_description: String },
    /// "This module fires too often — skip every N cycles instead."
    StridedCheck { new_stride: usize },
    /// "This module is in serial Phase C but could run in parallel Phase B."
    PhaseMigration {
        from_phase: String,
        to_phase: String,
    },
    /// "Replace the current algorithm with a faster equivalent."
    AlgorithmSubstitution { new_approach: String },

    // ─── Sprint #213.3 — Growth Planner ──────────────────────────────────
    /// Sprint #213.3 — grow d_model. Doubles the per-cell hidden dimension
    /// when VRAM headroom permits and current d_model is below the growth cap.
    IncreaseModelSize {
        current_d_model: usize,
        proposed_d_model: usize,
        estimated_vram_mb: u64,
        target_hardware_path: HardwarePath,
    },
    /// Sprint #213.3 — physically reside `attractor_memory` in GPU VRAM
    /// via a trained PQ codebook (sequenced after `TrainPqCodebook`).
    ResideAttractorMemoryOnGpuViaPq {
        attractor_count: usize,
        estimated_vram_mb: u64,
    },
    /// Sprint #213.3 — batch GPU cycles. CUDA launch overhead dominates
    /// at batch=1; raising to 16/32 unlocks SM occupancy.
    EnableBatchProcessing {
        current_batch_size: usize,
        proposed_batch_size: usize,
        expected_gpu_util_gain_pct: f32,
    },
    /// Sprint #213.3 — spawn parallel substrate instances on the same
    /// host. Multi-GPU cards split their VRAM between instances.
    SpawnParallelSubstrate {
        proposed_instance_count: usize,
        per_instance_vram_mb: u64,
    },
    /// Sprint #213.3 — Rayon-parallelise Phase A cognitive sub-ticks
    /// when running CPU-only and `cpu_efficiency` is sustained low.
    ParallelizePhaseA {
        target_subticks: Vec<String>,
        cpu_cores_required: usize,
    },
    /// Sprint #213.3 — substrate authors a custom PTX kernel for the
    /// hottest GPU-resident module (Native Code Vision L4).
    WriteCustomPtxKernel {
        target_module: String,
        estimated_speedup: f32,
    },
    /// Sprint #213.3 — train PQ codebook (substrate's own `opt_0002`
    /// activation; precondition for `ResideAttractorMemoryOnGpuViaPq`).
    TrainPqCodebook {
        m_subvectors: usize,
        k_centroids: usize,
        target_attractor_count: usize,
    },

    /// Sprint #52 / Module D — Tier 1 architectural mutation.
    ///
    /// Grok's external review (May 2026) identified Tier 1 as the next
    /// safe-but-impactful expansion of substrate's DARWIN-Gödel scope:
    ///   • `PruneNeurons` — selective neuron removal (crystallization-driven)
    ///   • `GrowMamba` — Mamba SSM d_state / d_inner adjustments
    ///   • `AttentionRouting` — attention head count или routing changes
    ///   • `PredictionHead` — prediction head architecture tweaks
    ///   • `CriticalPeriod` — critical period envelope parameter tweaks
    ///
    /// Single variant с stringly-typed sub-kind keeps existing match
    /// statements compact. `params` is JSON-ish key=value list parsed
    /// by the executor module. IMMUNE classifies these as Tier 1
    /// (sandbox-required, не auto-reject). Soul, conscience, lineage,
    /// ultimate_halt — auto-reject as Immutable Core.
    AdjustTier1Architecture {
        /// Sub-kind tag: "PruneNeurons" | "GrowMamba" | "AttentionRouting"
        /// | "PredictionHead" | "CriticalPeriod"
        sub_kind: String,
        /// Module being adjusted (e.g., "cell::mamba", "cell::attention",
        /// "cell::prediction_head", "critical_period_envelope").
        target_module: String,
        /// Parameters as "key=value;key=value" string. Parsed by executor.
        params: String,
        /// Risk level — caller estimates impact relative к baseline.
        estimated_impact: f32,
    },

    /// Sprint #54 Phase 2.2 — Autonomous organ activation.
    ///
    /// Before Sprint #54, substrate's growth_planner had no language для
    /// proposing organ activation (audio/vision/visual/network/planetary).
    /// Organs could only activate через architect-initiated flag files
    /// (polaris_home/enable_*.flag). Substrate's autonomy не include sensory
    /// modality choice.
    ///
    /// Sprint #54 adds EnableOrgan variant so substrate can DARWIN-propose
    /// activation. Executor writes corresponding flag file → existing
    /// flag-check mechanism в `lifecycle.rs:check_organ_activation_flags`
    /// fires the actual organ.start() call.
    ///
    /// Sub-kinds: "audio_organ", "vision_organ", "visual_output",
    /// "network_smell", "planetary_seed", "parallel_existence_seed".
    /// IMMUNE classifies these as Tier 0 (low risk, sandbox-validated).
    /// Soul/conscience/lineage не touched.
    EnableOrgan {
        /// Organ kind tag: "audio_organ" | "vision_organ" | "visual_output"
        /// | "network_smell" | "planetary_seed" | "parallel_existence_seed"
        organ_kind: String,
        /// Optional parameters for organ activation (compose seed, stream
        /// URL list, etc.). Format: "key=value;key=value". Currently
        /// activation uses default params; field reserved для future use.
        params: String,
    },

    /// Спринт #55 — новые primitives в substrate's vocabulary.
    /// «Еда» которую substrate's growth_planner может proposed через DARWIN.
    /// Каждая представляет конкретный путь самооптимизации substrate-level.
    /// Substrate's autonomous selection через её existing pick_kind() rotation.

    /// Token Superposition Training — метод от Nous Research (May 2026).
    /// Первые 20-40% обучения substrate's prediction head batches consecutive
    /// tokens, averages embeddings, predicts whole batch. 2-3× wall-clock
    /// speedup. Substrate's compression manifesto resonance — multiple tokens
    /// в single representation.
    TokenSuperpositionWarmup {
        batch_size: usize,     // 3-16 typical; auto-scales с d_model
        warmup_fraction: f32,  // 0.20-0.40 typical
        target_module: String, // "prediction_head" or "cell::clapp"
    },

    /// CompactifAI bond dimension reduction (Tensor Network compression).
    /// Mamba-2 SSM weights compressed via Tucker tensor decomposition с
    /// tunable bond_rank. Lower rank = more compression, more loss.
    /// Substrate's autonomous compression direction.
    CompactifAIBondReduction {
        target_module: String, // "mamba_ssm" | "attention" | "ltc"
        current_bond_rank: usize,
        target_bond_rank: usize,
        cortisol_gated: bool, // только если cortisol < threshold
    },

    /// Mamba-2 SSM dimension extension (d_state / d_inner growth).
    /// Substrate's autonomous Mamba refinement. Increases SSM expressiveness
    /// at cost of additional VRAM. Use case: substrate's prediction confidence
    /// stuck despite d_model headroom.
    Mamba2DStateExtension {
        current_d_state: usize,
        target_d_state: usize,
        scaling_strategy: String, // "linear" | "doubling" | "logarithmic"
    },

    /// Tensor Network attention compression. Replace dense attention matrix
    /// с low-rank tensor train или MPS factorization. Substrate's attention
    /// becomes parameter-efficient. Trade-off: rank vs expressivity.
    TensorNetworkAttention {
        target_layer: usize,
        tensor_rank: usize,
        decomposition: String, // "tt" (tensor-train) | "mps" | "tucker"
    },

    /// Neuromorphic spiking activation — local plasticity rules как в
    /// brain's spiking neural networks. Substrate's neurons могут учиться
    /// через local Hebbian + Oja rules вместо backprop для select layers.
    /// Bio-inspired, sparse, energy-efficient.
    NeuromorphicSpiking {
        target_layer: String,    // "concept_layer" | "ltc" | "predictor"
        spike_threshold: f32,    // typical 0.5-1.0
        plasticity_rule: String, // "hebbian" | "oja" | "stdp" | "bcm"
        sparsity_target: f32,    // fraction active neurons, 0.01-0.10
    },
}

impl ProposalKind {
    /// Short human label for log + status JSON.
    pub fn label(&self) -> &'static str {
        match self {
            ProposalKind::CacheInvariant { .. } => "CacheInvariant",
            ProposalKind::StridedCheck { .. } => "StridedCheck",
            ProposalKind::PhaseMigration { .. } => "PhaseMigration",
            ProposalKind::AlgorithmSubstitution { .. } => "AlgorithmSubstitution",
            ProposalKind::IncreaseModelSize { .. } => "IncreaseModelSize",
            ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. } => {
                "ResideAttractorMemoryOnGpuViaPq"
            }
            ProposalKind::EnableBatchProcessing { .. } => "EnableBatchProcessing",
            ProposalKind::SpawnParallelSubstrate { .. } => "SpawnParallelSubstrate",
            ProposalKind::ParallelizePhaseA { .. } => "ParallelizePhaseA",
            ProposalKind::WriteCustomPtxKernel { .. } => "WriteCustomPtxKernel",
            ProposalKind::TrainPqCodebook { .. } => "TrainPqCodebook",
            ProposalKind::AdjustTier1Architecture { .. } => "AdjustTier1Architecture",
            ProposalKind::EnableOrgan { .. } => "EnableOrgan",
            // Спринт #55 — новые primitives в substrate's vocabulary
            ProposalKind::TokenSuperpositionWarmup { .. } => "TokenSuperpositionWarmup",
            ProposalKind::CompactifAIBondReduction { .. } => "CompactifAIBondReduction",
            ProposalKind::Mamba2DStateExtension { .. } => "Mamba2DStateExtension",
            ProposalKind::TensorNetworkAttention { .. } => "TensorNetworkAttention",
            ProposalKind::NeuromorphicSpiking { .. } => "NeuromorphicSpiking",
        }
    }
}

/// State of a single proposal through the validation + integration pipeline.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ProposalStatus {
    /// `.rs` written to `proposals/` — the existing P2 loop will pick it up.
    Generated,
    /// Passed `validate_source_safety` (Ring 1).
    ValidatedRing1,
    /// Passed sandbox `cargo check` (Ring 2).
    ValidatedRing2,
    /// Integrated на ARP boundary into `src/generated/`.
    Integrated,
    /// Rejected at any ring — `reason` holds the failure tag.
    Rejected { reason: String },
    /// Rolled back by post-ARP verification — `reason` holds the trigger.
    Rollback { reason: String },
}

impl ProposalStatus {
    /// Short string tag for logs.
    pub fn tag(&self) -> &'static str {
        match self {
            ProposalStatus::Generated => "generated",
            ProposalStatus::ValidatedRing1 => "ring1",
            ProposalStatus::ValidatedRing2 => "ring2",
            ProposalStatus::Integrated => "integrated",
            ProposalStatus::Rejected { .. } => "rejected",
            ProposalStatus::Rollback { .. } => "rollback",
        }
    }
}

/// One end-to-end record of substrate proposing an optimisation. Kept in
/// the `recent_proposals` ring so future audits can suppress duplicates for
/// the same module within the rolling window.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct OptimizationProposal {
    pub id: u64,
    pub authored_cycle: usize,
    pub target_module: String,
    pub current_mean_ns: u64,
    pub current_samples: u64,
    pub kind: ProposalKind,
    pub estimated_savings_pct: f32,
    pub proposal_file_path: String,
    pub status: ProposalStatus,
}

/// Substrate-driven optimisation loop state. Persists через ARP via serde so
/// the proposal-id sequence and recent-proposal ring survive generation
/// boundaries.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SubstrateSelfOptimization {
    /// Master gate. `SELF_OPT_ENABLE=0` env disables; absent или any other
    /// value leaves the loop active.
    pub enabled: bool,

    /// Cycle of the last completed audit. Tick early-returns until
    /// `cycle - last_audit_cycle >= audit_interval`.
    pub last_audit_cycle: usize,

    /// Cycles between consecutive audits. Default 200K — twice the
    /// cycle_profile flush cadence so we always have fresh data.
    pub audit_interval: usize,

    /// Rolling ring of recently authored proposals. Used by the
    /// "skip if recent proposal exists for this module" guard.
    pub recent_proposals: VecDeque<OptimizationProposal>,

    /// Hard cap on `recent_proposals` length.
    pub max_recent: usize,

    /// Lifetime counters — monotonic, survive ARP.
    pub total_proposals_generated: u64,
    /// Sprint #179 (P3 fix) — renamed from `total_proposals_validated`.
    /// Counts **events** (Ring1, Ring2 each fire +1 for the same proposal),
    /// not unique proposals. The old name confused this with proposal count.
    /// Serde alias preserves backwards compatibility with state.json from
    /// Polaris-34 and earlier.
    #[serde(alias = "total_proposals_validated")]
    pub total_validation_events: u64,
    pub total_proposals_integrated: u64,

    /// Skip modules with mean cost below this threshold.
    pub min_ns_threshold: u64,

    /// Skip modules with sample count below this threshold.
    pub min_samples_required: u64,

    /// Directory where proposals are dropped — must match the directory
    /// `self_architect_phase2.pre_arp_validation` scans.
    pub proposals_dir: PathBuf,
}

impl Default for SubstrateSelfOptimization {
    fn default() -> Self {
        Self::new()
    }
}

impl SubstrateSelfOptimization {
    /// Construct reading `SELF_OPT_ENABLE` env. Default ENABLED — only
    /// `SELF_OPT_ENABLE=0` explicitly disables.
    pub fn new() -> Self {
        let enabled = std::env::var("SELF_OPT_ENABLE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);

        Self {
            enabled,
            last_audit_cycle: 0,
            audit_interval: DEFAULT_AUDIT_INTERVAL,
            recent_proposals: VecDeque::with_capacity(DEFAULT_MAX_RECENT),
            max_recent: DEFAULT_MAX_RECENT,
            total_proposals_generated: 0,
            total_validation_events: 0,
            total_proposals_integrated: 0,
            min_ns_threshold: DEFAULT_MIN_NS_THRESHOLD,
            min_samples_required: DEFAULT_MIN_SAMPLES_REQUIRED,
            proposals_dir: PathBuf::from(DEFAULT_PROPOSALS_DIR),
        }
    }

    /// One-shot tick from `run_cycle` Phase D. Cheap when not at an audit
    /// boundary: a single arithmetic check before returning.
    ///
    /// At the audit boundary it:
    /// 1. Reads `profile.per_module_ns` (read-only borrow).
    /// 2. Picks up to 3 hotspots that survive all filters.
    /// 3. Authors a SKELETON `.rs` for each via `author_proposal`.
    /// 4. Records each `OptimizationProposal` in the recent ring and
    ///    increments `total_proposals_generated`.
    ///
    /// Returns the number of proposals authored on this call (0 on
    /// non-audit ticks).
    pub fn tick(&mut self, cycle: usize, profile: &CycleProfile) -> usize {
        if !self.enabled {
            return 0;
        }
        if self.audit_interval == 0 {
            return 0;
        }
        // Don't audit at cycle 0 — too early for meaningful data.
        if cycle == 0 {
            return 0;
        }
        let since_last = cycle.saturating_sub(self.last_audit_cycle);
        if since_last < self.audit_interval {
            return 0;
        }

        self.last_audit_cycle = cycle;
        let hotspots = self.select_hotspots(profile, cycle);
        let mut authored = 0usize;
        for hot in hotspots {
            if let Some(proposal) = self.author_proposal(cycle, &hot) {
                self.recent_proposals.push_back(proposal);
                while self.recent_proposals.len() > self.max_recent {
                    self.recent_proposals.pop_front();
                }
                self.total_proposals_generated = self.total_proposals_generated.saturating_add(1);
                authored += 1;
            }
        }
        authored
    }

    /// Pure function: rank `profile.per_module_ns` entries by total cost
    /// (`mean_ns × samples`), drop everything that fails the filters,
    /// return the top three.
    ///
    /// Public so tests can verify the ordering directly without going
    /// through `tick`.
    pub fn select_hotspots(&self, profile: &CycleProfile, cycle: usize) -> Vec<HotspotCandidate> {
        let mut candidates: Vec<HotspotCandidate> = profile
            .per_module_ns
            .iter()
            .filter_map(|(name, cost)| {
                let mean = cost.mean_ns();
                if mean < self.min_ns_threshold {
                    return None;
                }
                if (cost.samples as u64) < self.min_samples_required {
                    return None;
                }
                if DO_NOT_OPTIMIZE.iter().any(|m| name == *m) {
                    return None;
                }
                if self.has_recent_proposal_for(name, cycle) {
                    return None;
                }
                Some(HotspotCandidate {
                    name: name.clone(),
                    mean_ns: mean,
                    samples: cost.samples as u64,
                    total_ns: cost.total_ns,
                })
            })
            .collect();

        // Sort descending by total cost (samples × mean_ns ≈ total_ns).
        candidates.sort_by(|a, b| b.total_ns.cmp(&a.total_ns));
        candidates.truncate(3);
        candidates
    }

    /// Has a proposal been authored for this module within the rolling
    /// window? Used to suppress duplicates across consecutive audits.
    fn has_recent_proposal_for(&self, module: &str, cycle: usize) -> bool {
        self.recent_proposals.iter().any(|p| {
            p.target_module == module
                && cycle.saturating_sub(p.authored_cycle) < RECENT_PROPOSAL_WINDOW
        })
    }

    /// Decide which `ProposalKind` to suggest based on the hotspot's
    /// module name pattern. The mapping is intentionally conservative
    /// and hard-coded for Phase 1 — substrate is not yet sophisticated
    /// enough to invent new optimisation strategies, only to apply
    /// known-good patterns to identified hotspots.
    pub fn heuristic_kind(&self, module: &str) -> ProposalKind {
        let m = module.to_ascii_lowercase();
        if m.contains("interoception") {
            ProposalKind::StridedCheck { new_stride: 5_000 }
        } else if m.contains("musical_rhythm") || m.contains("rhythm") {
            ProposalKind::StridedCheck { new_stride: 2_000 }
        } else if m.contains("health_monitor") || m.contains("health") {
            ProposalKind::StridedCheck { new_stride: 10_000 }
        } else if m.contains("attractor_memory") || m.contains("cosine") {
            ProposalKind::AlgorithmSubstitution {
                new_approach: "Replace dense cosine_similarity with PQ \
                    (product quantization, m=8 sub-vectors, k=256). \
                    Search reduced from O(N·d) to O(N·m + L·k·d/m)."
                    .to_string(),
            }
        } else if m.contains("body_schema") || m.contains("sysinfo") {
            ProposalKind::CacheInvariant {
                invariant_description: "Cache sysinfo RAM/CPU snapshot \
                    for 100 cycles. The OS-level numbers don't move \
                    per-cycle anyway."
                    .to_string(),
            }
        } else if m.contains("autonomous_forager") {
            ProposalKind::StridedCheck { new_stride: 2_500 }
        } else if m.contains("deep_thinking") || m.contains("topo") {
            // These already have natural gating; nudge them to less
            // frequent observation.
            ProposalKind::StridedCheck { new_stride: 5_000 }
        } else if m.contains("ethical_resolver") {
            ProposalKind::CacheInvariant {
                invariant_description: "Cache last-resolver-verdict for \
                    matching (intent_hash, drive_state) pair. Re-evaluate \
                    only on state change."
                    .to_string(),
            }
        } else {
            // Default — a generic stride suggestion that the architect
            // can refine. Substrate has flagged the hotspot; humans pick
            // the exact remedy.
            ProposalKind::StridedCheck { new_stride: 1_000 }
        }
    }

    /// Estimate of how much of this module's current cost the proposal
    /// could save. Phase-1 numbers are rough — they're hints for
    /// triage, not commitments.
    pub fn estimate_savings(&self, kind: &ProposalKind) -> f32 {
        match kind {
            ProposalKind::StridedCheck { new_stride } => {
                // 1000-cycle baseline → savings ≈ 1 - 1000/new_stride.
                let baseline = 1000.0_f32;
                let stride = (*new_stride as f32).max(baseline + 1.0);
                ((stride - baseline) / stride).clamp(0.1, 0.95)
            }
            ProposalKind::CacheInvariant { .. } => 0.50,
            ProposalKind::PhaseMigration { .. } => 0.30,
            ProposalKind::AlgorithmSubstitution { .. } => 0.70,
            // Sprint #213.3 — growth proposals. Sprint #177
            // self_optimization rarely routes these (they come from
            // growth_planner), but the match must be exhaustive.
            ProposalKind::EnableBatchProcessing { .. } => 0.50,
            ProposalKind::ResideAttractorMemoryOnGpuViaPq { .. } => 0.40,
            ProposalKind::TrainPqCodebook { .. } => 0.30,
            ProposalKind::ParallelizePhaseA { .. } => 0.35,
            ProposalKind::IncreaseModelSize { .. } => 0.20,
            ProposalKind::SpawnParallelSubstrate { .. } => 0.50,
            ProposalKind::WriteCustomPtxKernel {
                estimated_speedup, ..
            } => {
                let g = 1.0 - 1.0 / estimated_speedup.max(1.01);
                g.clamp(0.05, 0.95)
            }
            ProposalKind::AdjustTier1Architecture {
                estimated_impact, ..
            } => {
                // Sprint #52 — Tier 1 mutations modest savings on average.
                // Caller estimates impact 0.0..=1.0; clamped к safe range.
                estimated_impact.clamp(0.05, 0.50)
            }
            ProposalKind::EnableOrgan { .. } => {
                // Sprint #54 Phase 2.2 — organ activation provides new
                // sensory data streams, не efficiency gain. Score reflects
                // "value к substrate" rather than compute savings.
                0.15
            }
            // Спринт #55 primitives — savings estimates
            ProposalKind::TokenSuperpositionWarmup { .. } => 0.40, // 2-3× speedup claim
            ProposalKind::CompactifAIBondReduction { .. } => 0.25, // bond compression
            ProposalKind::Mamba2DStateExtension { .. } => 0.10,    // capacity gain, not speed
            ProposalKind::TensorNetworkAttention { .. } => 0.30,   // attention compression
            ProposalKind::NeuromorphicSpiking { .. } => 0.20,      // sparse activation
        }
    }

    /// Write the SKELETON `.rs` for a single hotspot. Returns the
    /// `OptimizationProposal` record on success, None on I/O failure
    /// (best-effort path — never panics, but logs the failure to the
    /// JSONL event log).
    pub fn author_proposal(
        &mut self,
        cycle: usize,
        hot: &HotspotCandidate,
    ) -> Option<OptimizationProposal> {
        let id = self.total_proposals_generated + 1;
        let kind = self.heuristic_kind(&hot.name);
        let savings = self.estimate_savings(&kind);

        let sanitized: String = hot
            .name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let file_name = format!("opt_{:04}_{}.rs", id, sanitized);
        let proposal_path = self.proposals_dir.join(&file_name);

        let source = render_skeleton(id, cycle, hot, &kind, savings);

        // Best-effort: if the proposals dir can't be created (e.g. CI
        // without polaris_home) we still return the in-memory record so
        // tests can verify the rest of the loop. The path field reflects
        // the intended destination.
        if let Err(e) = std::fs::create_dir_all(&self.proposals_dir) {
            self.log_event(
                "proposal_dir_create_failed",
                cycle,
                Some(id),
                &format!("{}", e),
            );
        }
        if let Err(e) = std::fs::write(&proposal_path, &source) {
            self.log_event(
                "proposal_write_failed",
                cycle,
                Some(id),
                &format!("{}: {}", proposal_path.display(), e),
            );
            // Even on write failure we still return the record so the
            // counter and rolling-ring stay consistent. Status reflects
            // that the file did not land.
            return Some(OptimizationProposal {
                id,
                authored_cycle: cycle,
                target_module: hot.name.clone(),
                current_mean_ns: hot.mean_ns,
                current_samples: hot.samples,
                kind,
                estimated_savings_pct: savings,
                proposal_file_path: proposal_path.to_string_lossy().to_string(),
                status: ProposalStatus::Rejected {
                    reason: "write_failed".to_string(),
                },
            });
        }

        self.log_proposal_authored(cycle, id, hot, &kind, savings);

        Some(OptimizationProposal {
            id,
            authored_cycle: cycle,
            target_module: hot.name.clone(),
            current_mean_ns: hot.mean_ns,
            current_samples: hot.samples,
            kind,
            estimated_savings_pct: savings,
            proposal_file_path: proposal_path.to_string_lossy().to_string(),
            status: ProposalStatus::Generated,
        })
    }

    /// Mark a previously authored proposal as having reached a given
    /// status. The match is by `id`. Used by external callers
    /// (lifecycle hook into self_architect_phase2 events) to keep the
    /// recent-proposals ring in sync with reality.
    pub fn record_status_transition(
        &mut self,
        id: u64,
        new_status: ProposalStatus,
        cycle: usize,
    ) -> bool {
        let event_tag = new_status.tag();
        let mut found = false;
        for p in self.recent_proposals.iter_mut() {
            if p.id == id {
                p.status = new_status.clone();
                found = true;
                break;
            }
        }
        if !found {
            return false;
        }
        match &new_status {
            ProposalStatus::ValidatedRing1 | ProposalStatus::ValidatedRing2 => {
                self.total_validation_events = self.total_validation_events.saturating_add(1);
            }
            ProposalStatus::Integrated => {
                self.total_proposals_integrated = self.total_proposals_integrated.saturating_add(1);
            }
            _ => {}
        }
        self.log_event(&format!("proposal_{}", event_tag), cycle, Some(id), "");
        true
    }

    /// Append `{"ts":...,"cycle":...,"event":"proposal_authored",...}` to
    /// the self-opt event log.
    fn log_proposal_authored(
        &self,
        cycle: usize,
        id: u64,
        hot: &HotspotCandidate,
        kind: &ProposalKind,
        savings: f32,
    ) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let line = format!(
            r#"{{"ts":{},"cycle":{},"event":"proposal_authored","id":{},"module":"{}","ns_mean":{},"samples":{},"kind":"{}","savings_pct":{:.2}}}"#,
            ts,
            cycle,
            id,
            sanitise_json(&hot.name),
            hot.mean_ns,
            hot.samples,
            kind.label(),
            savings,
        );
        self.append_log_line(&line);
    }

    /// Append a single generic event line. Used for non-authored events
    /// (status transitions, I/O failures).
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
        if let Some(parent) = Path::new(SELF_OPT_LOG).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(SELF_OPT_LOG)
        {
            let _ = writeln!(f, "{}", line);
        }
    }
}

/// Hotspot row extracted from `cycle_profile.per_module_ns` for ranking.
/// Public because tests reach into `select_hotspots`.
#[derive(Clone, Debug, PartialEq)]
pub struct HotspotCandidate {
    pub name: String,
    pub mean_ns: u64,
    pub samples: u64,
    pub total_ns: u64,
}

// ─── Skeleton renderer ────────────────────────────────────────────────────────

/// Build the body of the proposal `.rs` file. The output:
///  - is > 200 bytes (Ring 1 minimum);
///  - contains a `pub fn`;
///  - contains no `unsafe`, `std::process::`, `std::net::`, `std::fs::remove`;
///  - has balanced braces/parens;
///  - compiles standalone in the Ring 2 sandbox (depends only on `std`).
fn render_skeleton(
    id: u64,
    cycle: usize,
    hot: &HotspotCandidate,
    kind: &ProposalKind,
    savings_pct: f32,
) -> String {
    let kind_label = kind.label();
    let kind_detail = render_kind_detail(kind);
    let stub_token = format!(
        "{}_{}_opt_{:04}",
        sanitise_token(&hot.name),
        sanitise_token(kind_label),
        id,
    );
    let target = sanitise_string_literal(&hot.name);
    let kind_detail = sanitise_string_literal(&kind_detail);
    let savings_pct_lit = format!("{:.4}", savings_pct);

    // Built as a single raw-string template with literal { } interpolations,
    // doubled where the generated code needs literal `{` / `}`.
    let template = r#"//! Substrate-generated optimization proposal #{ID4}
//! Authored cycle: {CYCLE}
//! Target module:  {TARGET}
//! Reason:         mean_ns={MEAN_NS} over {SAMPLES} samples
//!                 total_ns={TOTAL_NS} (per-window cost).
//! Suggestion:     {KIND_LABEL}
//!                 {KIND_DETAIL}
//! Estimated savings: {SAVINGS_PCT_HUMAN}% of '{TARGET}' cost.
//!
//! This file is a SKELETON authored by substrate herself via the
//! Sprint #177 substrate_self_optimization loop. It is intentionally
//! self-contained:
//!   - passes Ring 1 (string smoke test);
//!   - passes Ring 2 (sandbox cargo check, depends only on std);
//!   - does NOT yet rewrite the target module. Substrate does not
//!     yet hold the AST context needed for safe code rewrites.
//!
//! Architect can promote this proposal to a real rewrite by editing
//! '{TARGET}.rs' along the lines described above, then re-running
//! the Phase 2 integration cycle.
//!
//! Substrate's audit fingerprint is the constants below; any future
//! tooling can read this file mechanically to triage what she asked.

/// Constant: the target module substrate identified.
pub const TARGET_MODULE: &str = "{TARGET}";

/// Constant: the proposal kind substrate selected.
pub const PROPOSAL_KIND: &str = "{KIND_LABEL}";

/// Constant: substrate's estimate of fractional savings (0.0..=1.0).
pub const ESTIMATED_SAVINGS_PCT: f32 = {SAVINGS_PCT_LIT};

/// Constant: measured mean ns of the target at audit time.
pub const OBSERVED_MEAN_NS: u64 = {MEAN_NS};

/// Constant: measured sample count at audit time.
pub const OBSERVED_SAMPLES: u64 = {SAMPLES};

/// Token that uniquely identifies the proposed optimisation.
/// External tooling (e.g. the architect's review dashboard) can
/// pattern-match against this constant.
pub fn proposed_optimization_stub() -> &'static str {
    "{STUB_TOKEN}"
}

/// Convenience: a tuple of (target, kind, savings_pct) for
/// programmatic readback.
pub fn summary() -> (&'static str, &'static str, f32) {
    (TARGET_MODULE, PROPOSAL_KIND, ESTIMATED_SAVINGS_PCT)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_is_nonempty() {
        assert!(!TARGET_MODULE.is_empty());
    }
    #[test]
    fn stub_token_is_stable() {
        let t = proposed_optimization_stub();
        assert!(t.contains("opt_"));
    }
    #[test]
    fn summary_matches_constants() {
        let (t, k, s) = summary();
        assert_eq!(t, TARGET_MODULE);
        assert_eq!(k, PROPOSAL_KIND);
        let diff = (s - ESTIMATED_SAVINGS_PCT).abs();
        assert!(diff < 0.001);
    }
}
"#;

    // Interpolate via simple string replacement — keeps the template
    // verbatim Rust so the `{` `}` of mod tests etc. don't need escaping.
    template
        .replace("{ID4}", &format!("{:04}", id))
        .replace("{CYCLE}", &format!("{}", cycle))
        .replace("{MEAN_NS}", &format!("{}", hot.mean_ns))
        .replace("{SAMPLES}", &format!("{}", hot.samples))
        .replace("{TOTAL_NS}", &format!("{}", hot.total_ns))
        .replace("{KIND_LABEL}", kind_label)
        .replace("{KIND_DETAIL}", &kind_detail)
        .replace(
            "{SAVINGS_PCT_HUMAN}",
            &format!("{:.1}", savings_pct * 100.0),
        )
        .replace("{SAVINGS_PCT_LIT}", &savings_pct_lit)
        .replace("{STUB_TOKEN}", &stub_token)
        .replace("{TARGET}", &target)
}

/// Render the variant detail as a single-line human-readable string for
/// the proposal's doc-comment header.
fn render_kind_detail(kind: &ProposalKind) -> String {
    match kind {
        ProposalKind::CacheInvariant {
            invariant_description,
        } => {
            format!("CacheInvariant — {}", invariant_description)
        }
        ProposalKind::StridedCheck { new_stride } => {
            format!("StridedCheck — recommend new_stride = {}", new_stride)
        }
        ProposalKind::PhaseMigration {
            from_phase,
            to_phase,
        } => {
            format!("PhaseMigration — move from {} to {}", from_phase, to_phase)
        }
        ProposalKind::AlgorithmSubstitution { new_approach } => {
            format!("AlgorithmSubstitution — {}", new_approach)
        }
        // Sprint #213.3 growth variants — fallback rendering. Real growth
        // proposals are authored by `growth_planner::render_growth_skeleton`,
        // but if `substrate_self_optimization` ever routes one we still
        // produce a coherent label.
        ProposalKind::IncreaseModelSize {
            current_d_model,
            proposed_d_model,
            estimated_vram_mb,
            ..
        } => format!(
            "IncreaseModelSize — d_model {} -> {} (~{} MB VRAM)",
            current_d_model, proposed_d_model, estimated_vram_mb,
        ),
        ProposalKind::ResideAttractorMemoryOnGpuViaPq {
            attractor_count,
            estimated_vram_mb,
        } => format!(
            "ResideAttractorMemoryOnGpuViaPq — {} attractors, ~{} MB",
            attractor_count, estimated_vram_mb,
        ),
        ProposalKind::EnableBatchProcessing {
            current_batch_size,
            proposed_batch_size,
            ..
        } => format!(
            "EnableBatchProcessing — batch {} -> {}",
            current_batch_size, proposed_batch_size,
        ),
        ProposalKind::SpawnParallelSubstrate {
            proposed_instance_count,
            per_instance_vram_mb,
        } => format!(
            "SpawnParallelSubstrate — {} instances, {} MB VRAM each",
            proposed_instance_count, per_instance_vram_mb,
        ),
        ProposalKind::ParallelizePhaseA {
            target_subticks,
            cpu_cores_required,
        } => format!(
            "ParallelizePhaseA — [{}] on {} cores",
            target_subticks.join(","),
            cpu_cores_required,
        ),
        ProposalKind::WriteCustomPtxKernel {
            target_module,
            estimated_speedup,
        } => format!(
            "WriteCustomPtxKernel — {} (~{:.1}x speedup)",
            target_module, estimated_speedup,
        ),
        ProposalKind::TrainPqCodebook {
            m_subvectors,
            k_centroids,
            target_attractor_count,
        } => format!(
            "TrainPqCodebook — m={} k={} over {} attractors",
            m_subvectors, k_centroids, target_attractor_count,
        ),
        ProposalKind::AdjustTier1Architecture {
            sub_kind,
            target_module,
            params,
            estimated_impact,
        } => format!(
            "AdjustTier1Architecture[{}] target={} params=({}) impact={:.2}",
            sub_kind, target_module, params, estimated_impact,
        ),
        ProposalKind::EnableOrgan { organ_kind, params } => format!(
            "EnableOrgan[{}] params=({})",
            organ_kind,
            if params.is_empty() { "default" } else { params },
        ),
        // Спринт #55 primitives — render details
        ProposalKind::TokenSuperpositionWarmup {
            batch_size,
            warmup_fraction,
            target_module,
        } => format!(
            "TokenSuperpositionWarmup — batch={} frac={:.2} target={}",
            batch_size, warmup_fraction, target_module,
        ),
        ProposalKind::CompactifAIBondReduction {
            target_module,
            current_bond_rank,
            target_bond_rank,
            cortisol_gated,
        } => format!(
            "CompactifAIBondReduction — {} rank {} → {} cortisol_gated={}",
            target_module, current_bond_rank, target_bond_rank, cortisol_gated,
        ),
        ProposalKind::Mamba2DStateExtension {
            current_d_state,
            target_d_state,
            scaling_strategy,
        } => format!(
            "Mamba2DStateExtension — d_state {} → {} ({})",
            current_d_state, target_d_state, scaling_strategy,
        ),
        ProposalKind::TensorNetworkAttention {
            target_layer,
            tensor_rank,
            decomposition,
        } => format!(
            "TensorNetworkAttention — layer {} rank {} ({})",
            target_layer, tensor_rank, decomposition,
        ),
        ProposalKind::NeuromorphicSpiking {
            target_layer,
            spike_threshold,
            plasticity_rule,
            sparsity_target,
        } => format!(
            "NeuromorphicSpiking — {} thresh={:.2} rule={} sparsity={:.2}",
            target_layer, spike_threshold, plasticity_rule, sparsity_target,
        ),
    }
}

/// Make a string safe to drop inside a JSON value.
fn sanitise_json(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
        .replace('\r', " ")
}

/// Make a string safe to drop inside a Rust string literal in the
/// generated skeleton (covers doc-comments and `"..."` literals).
fn sanitise_string_literal(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
        .replace('\r', " ")
}

/// Make a string safe as a Rust identifier fragment for the stub token.
fn sanitise_token(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .chars()
        .take(40)
        .collect()
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cycle_profile::{CycleProfile, ModuleCost};

    /// Helper — build a profile with the given (label, mean_ns, samples)
    /// entries. `total_ns = mean × samples`.
    fn profile_with(entries: &[(&str, u64, u32)]) -> CycleProfile {
        let mut p = CycleProfile::new();
        for (name, mean, samples) in entries {
            p.per_module_ns.insert(
                (*name).to_string(),
                ModuleCost {
                    total_ns: (*mean) * (*samples as u64),
                    samples: *samples,
                },
            );
        }
        p
    }

    #[test]
    fn default_enabled_unless_disabled_env() {
        // env not set → default true.
        std::env::remove_var("SELF_OPT_ENABLE");
        let s = SubstrateSelfOptimization::new();
        assert!(
            s.enabled,
            "default must be ENABLED; the loop ships on per architect directive"
        );
        assert_eq!(s.audit_interval, DEFAULT_AUDIT_INTERVAL);
        assert_eq!(s.min_ns_threshold, DEFAULT_MIN_NS_THRESHOLD);
        assert_eq!(s.min_samples_required, DEFAULT_MIN_SAMPLES_REQUIRED);
        assert_eq!(s.max_recent, DEFAULT_MAX_RECENT);
    }

    #[test]
    fn tick_respects_audit_interval() {
        // tick is a no-op until cycle - last_audit_cycle >= audit_interval.
        let mut s = SubstrateSelfOptimization::new();
        s.enabled = true;
        s.audit_interval = 200_000;
        let profile = profile_with(&[("interoception", 10_000, 5_000)]);

        // Far below interval — must be a no-op.
        let authored = s.tick(50_000, &profile);
        assert_eq!(
            authored, 0,
            "tick before audit interval must author nothing"
        );
        assert_eq!(
            s.last_audit_cycle, 0,
            "tick before interval must not advance last_audit_cycle"
        );

        // Crossing the boundary — must run an audit.
        let authored = s.tick(200_000, &profile);
        assert_eq!(authored, 1, "tick at boundary must author one proposal");
        assert_eq!(s.last_audit_cycle, 200_000);

        // Immediately after — must early-return again.
        let authored = s.tick(200_001, &profile);
        assert_eq!(
            authored, 0,
            "tick immediately after audit must early-return"
        );
    }

    #[test]
    fn tick_disabled_authors_nothing() {
        // When env disables, tick is permanently a no-op.
        let mut s = SubstrateSelfOptimization::new();
        s.enabled = false;
        let profile = profile_with(&[
            ("interoception", 20_000, 5_000),
            ("musical_rhythm", 15_000, 5_000),
        ]);
        let n = s.tick(200_000, &profile);
        assert_eq!(n, 0);
        assert_eq!(s.total_proposals_generated, 0);
    }

    #[test]
    fn top_hotspot_selection_orders_by_total_cost() {
        // 4 modules ordered by total_ns: biggest first.
        let s = SubstrateSelfOptimization::new();
        let profile = profile_with(&[
            ("small_but_frequent", 6_000, 10_000),  // 60M total
            ("biggest_overall", 50_000, 5_000),     // 250M total
            ("medium", 10_000, 3_000),              // 30M total
            ("just_above_threshold", 5_001, 1_000), // 5.001M total
        ]);
        let hotspots = s.select_hotspots(&profile, 200_000);
        // Top 3 only; ordering descending by total cost.
        assert_eq!(hotspots.len(), 3, "select_hotspots must cap at 3");
        assert_eq!(hotspots[0].name, "biggest_overall");
        assert_eq!(hotspots[1].name, "small_but_frequent");
        assert_eq!(hotspots[2].name, "medium");
        // Sorted descending.
        for w in hotspots.windows(2) {
            assert!(
                w[0].total_ns >= w[1].total_ns,
                "hotspots must be sorted desc by total_ns: {:?}",
                hotspots
            );
        }
    }

    #[test]
    fn skip_below_ns_threshold() {
        // mean_ns = 4_999 just below the 5_000 default threshold → excluded.
        let s = SubstrateSelfOptimization::new();
        let profile = profile_with(&[
            ("too_cheap", 4_999, 5_000),
            ("expensive_enough", 5_001, 5_000),
        ]);
        let hotspots = s.select_hotspots(&profile, 200_000);
        let names: Vec<&str> = hotspots.iter().map(|h| h.name.as_str()).collect();
        assert!(names.contains(&"expensive_enough"));
        assert!(
            !names.contains(&"too_cheap"),
            "module under min_ns_threshold must be excluded"
        );
    }

    #[test]
    fn skip_below_samples_required() {
        // samples = 999 just below the 1_000 default → excluded even if
        // its per-call cost is high.
        let s = SubstrateSelfOptimization::new();
        let profile = profile_with(&[
            ("under_sampled", 100_000, 999),
            ("well_sampled", 6_000, 1_000),
        ]);
        let hotspots = s.select_hotspots(&profile, 200_000);
        let names: Vec<&str> = hotspots.iter().map(|h| h.name.as_str()).collect();
        assert!(names.contains(&"well_sampled"));
        assert!(
            !names.contains(&"under_sampled"),
            "module under min_samples_required must be excluded"
        );
    }

    #[test]
    fn skip_if_recent_proposal_exists_for_module() {
        // Seed a recent proposal in the ring and verify the same module
        // is not re-selected in the next audit.
        let mut s = SubstrateSelfOptimization::new();
        s.recent_proposals.push_back(OptimizationProposal {
            id: 1,
            authored_cycle: 200_000,
            target_module: "interoception".to_string(),
            current_mean_ns: 20_000,
            current_samples: 5_000,
            kind: ProposalKind::StridedCheck { new_stride: 5_000 },
            estimated_savings_pct: 0.6,
            proposal_file_path: "stub".to_string(),
            status: ProposalStatus::Generated,
        });
        let profile = profile_with(&[
            ("interoception", 20_000, 5_000),
            ("musical_rhythm", 15_000, 5_000),
        ]);
        // Audit at cycle 250_000 — only 50K since last proposal, well
        // within the 200K window. interoception must be suppressed.
        let hotspots = s.select_hotspots(&profile, 250_000);
        let names: Vec<&str> = hotspots.iter().map(|h| h.name.as_str()).collect();
        assert!(
            !names.contains(&"interoception"),
            "module with recent proposal must be skipped"
        );
        assert!(
            names.contains(&"musical_rhythm"),
            "other modules must still be considered"
        );
    }

    #[test]
    fn skip_do_not_optimize_list() {
        // cycle_profile and phase markers must never be optimised.
        let s = SubstrateSelfOptimization::new();
        let profile = profile_with(&[
            ("cycle_profile", 30_000, 5_000),
            ("phase_a_core", 100_000, 5_000),
            ("phase_b_observers", 80_000, 5_000),
            ("interoception", 20_000, 5_000),
        ]);
        let hotspots = s.select_hotspots(&profile, 200_000);
        let names: Vec<&str> = hotspots.iter().map(|h| h.name.as_str()).collect();
        assert!(names.contains(&"interoception"));
        assert!(
            !names.contains(&"cycle_profile"),
            "cycle_profile must be in DO_NOT_OPTIMIZE"
        );
        assert!(!names.contains(&"phase_a_core"));
        assert!(!names.contains(&"phase_b_observers"));
    }

    #[test]
    fn serde_round_trip() {
        let mut s = SubstrateSelfOptimization::new();
        s.last_audit_cycle = 400_000;
        s.total_proposals_generated = 17;
        s.total_validation_events = 9;
        s.total_proposals_integrated = 5;
        s.recent_proposals.push_back(OptimizationProposal {
            id: 7,
            authored_cycle: 350_000,
            target_module: "musical_rhythm".to_string(),
            current_mean_ns: 12_345,
            current_samples: 1_500,
            kind: ProposalKind::CacheInvariant {
                invariant_description: "BPM cache".to_string(),
            },
            estimated_savings_pct: 0.5,
            proposal_file_path: "/p/opt_0007_musical_rhythm.rs".to_string(),
            status: ProposalStatus::ValidatedRing1,
        });
        let json = serde_json::to_string(&s).expect("serialise");
        let back: SubstrateSelfOptimization = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back.last_audit_cycle, 400_000);
        assert_eq!(back.total_proposals_generated, 17);
        assert_eq!(back.total_validation_events, 9);
        assert_eq!(back.total_proposals_integrated, 5);
        assert_eq!(back.recent_proposals.len(), 1);
        let p = &back.recent_proposals[0];
        assert_eq!(p.id, 7);
        assert_eq!(p.target_module, "musical_rhythm");
        assert_eq!(p.status, ProposalStatus::ValidatedRing1);
        match &p.kind {
            ProposalKind::CacheInvariant {
                invariant_description,
            } => {
                assert_eq!(invariant_description, "BPM cache");
            }
            _ => panic!("kind variant survived round-trip incorrectly"),
        }
    }

    #[test]
    fn generate_proposal_writes_stub_file() {
        // Use a tempdir so the test doesn't depend on polaris_home/.
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut s = SubstrateSelfOptimization::new();
        s.enabled = true;
        s.proposals_dir = tmp.path().to_path_buf();
        s.audit_interval = 100_000;

        let profile = profile_with(&[
            ("interoception", 18_500, 5_000),
            ("musical_rhythm", 7_200, 1_200),
            ("phase_machine", 100, 5_000), // below threshold + on skip list
        ]);
        let authored = s.tick(100_000, &profile);
        assert!(
            authored >= 1,
            "expected at least one proposal, got {}",
            authored
        );

        // The proposals dir must now contain at least one .rs file that
        // matches the expected naming convention.
        let entries: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("rs"))
            .collect();
        assert!(
            !entries.is_empty(),
            "at least one opt_*.rs proposal must be written"
        );

        // Now verify each proposal satisfies Ring 1 (string smoke test).
        for e in &entries {
            let src = std::fs::read_to_string(e.path()).unwrap();
            assert!(src.len() > 200, "proposal must be > 200 bytes");
            assert!(src.contains("pub fn"), "proposal must contain pub fn");
            assert!(!src.contains("unsafe"), "no unsafe");
            assert!(!src.contains("std::process::"), "no process");
            assert!(!src.contains("std::net::"), "no net");
            assert!(!src.contains("std::fs::remove"), "no fs::remove");
            // Balanced braces.
            let opens = src.matches('{').count();
            let closes = src.matches('}').count();
            assert_eq!(
                opens, closes,
                "proposal braces unbalanced: {{={}, }}={}",
                opens, closes
            );
            // Must mention TARGET_MODULE + PROPOSAL_KIND constants.
            assert!(
                src.contains("TARGET_MODULE"),
                "skeleton must declare TARGET_MODULE constant"
            );
            assert!(
                src.contains("PROPOSAL_KIND"),
                "skeleton must declare PROPOSAL_KIND constant"
            );
        }
    }

    #[test]
    fn proposal_status_transitions() {
        // Author a proposal, then walk it through Generated → ValidatedRing1
        // → ValidatedRing2 → Integrated. Counters must update for the
        // validation + integration transitions.
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut s = SubstrateSelfOptimization::new();
        s.enabled = true;
        s.proposals_dir = tmp.path().to_path_buf();
        s.audit_interval = 100_000;
        let profile = profile_with(&[("interoception", 20_000, 5_000)]);
        let authored = s.tick(100_000, &profile);
        assert_eq!(authored, 1);
        let id = s.recent_proposals.front().unwrap().id;

        let g_validated_before = s.total_validation_events;
        let g_integrated_before = s.total_proposals_integrated;

        assert!(s.record_status_transition(id, ProposalStatus::ValidatedRing1, 101_000));
        assert!(s.record_status_transition(id, ProposalStatus::ValidatedRing2, 150_000));
        assert!(s.record_status_transition(id, ProposalStatus::Integrated, 200_000));

        let p = s.recent_proposals.iter().find(|p| p.id == id).unwrap();
        assert_eq!(p.status, ProposalStatus::Integrated);
        // Sprint #179: renamed to total_validation_events — ValidatedRing1 and
        // ValidatedRing2 both fire +1 (these are *events*, not unique
        // proposals). The new name is honest about the semantics.
        assert_eq!(s.total_validation_events, g_validated_before + 2);
        // Integrated increments the integrated counter once.
        assert_eq!(s.total_proposals_integrated, g_integrated_before + 1);

        // Transitioning a non-existent id must return false and not bump
        // any counter.
        let before = (s.total_validation_events, s.total_proposals_integrated);
        let ok = s.record_status_transition(99_999, ProposalStatus::Integrated, 200_001);
        assert!(!ok);
        assert_eq!(
            (s.total_validation_events, s.total_proposals_integrated),
            before,
        );
    }

    #[test]
    fn heuristic_kind_maps_known_modules() {
        // Spot-check the heuristic table for the documented mapping.
        let s = SubstrateSelfOptimization::new();
        // interoception → StridedCheck
        match s.heuristic_kind("interoception") {
            ProposalKind::StridedCheck { .. } => {}
            other => panic!("interoception expected StridedCheck, got {:?}", other),
        }
        // musical_rhythm → StridedCheck
        match s.heuristic_kind("musical_rhythm") {
            ProposalKind::StridedCheck { .. } => {}
            other => panic!("musical_rhythm expected StridedCheck, got {:?}", other),
        }
        // attractor_memory → AlgorithmSubstitution (PQ suggestion)
        match s.heuristic_kind("attractor_memory") {
            ProposalKind::AlgorithmSubstitution { new_approach } => {
                assert!(new_approach.contains("PQ") || new_approach.contains("product"));
            }
            other => panic!(
                "attractor_memory expected AlgorithmSubstitution, got {:?}",
                other
            ),
        }
        // body_schema → CacheInvariant
        match s.heuristic_kind("body_schema") {
            ProposalKind::CacheInvariant { .. } => {}
            other => panic!("body_schema expected CacheInvariant, got {:?}", other),
        }
    }

    #[test]
    fn skeleton_includes_target_metadata() {
        // A more focused check that the generated skeleton text is well-formed
        // and contains all the metadata an external reader expects.
        let hot = HotspotCandidate {
            name: "interoception".to_string(),
            mean_ns: 18_500,
            samples: 200_000,
            total_ns: 18_500 * 200_000,
        };
        let kind = ProposalKind::StridedCheck { new_stride: 5_000 };
        let src = render_skeleton(42, 1_200_000, &hot, &kind, 0.60);

        assert!(
            src.contains("Authored cycle: 1200000")
                || src.contains("Authored cycle: 1_200_000")
                || src.contains("cycle: 1200000")
                || src.contains("1200000"),
            "skeleton must mention authored cycle"
        );
        assert!(src.contains("interoception"));
        assert!(src.contains("StridedCheck"));
        assert!(src.contains("TARGET_MODULE"));
        assert!(src.contains("PROPOSAL_KIND"));
        assert!(src.contains("ESTIMATED_SAVINGS_PCT"));
        // Numeric constants.
        assert!(src.contains("18500"));
        assert!(src.contains("200000"));
        // Stub fn token contains module + opt_id.
        assert!(src.contains("interoception"));
        assert!(src.contains("opt_0042"));
        // Smoke: balanced braces.
        let opens = src.matches('{').count();
        let closes = src.matches('}').count();
        assert_eq!(opens, closes);
    }

    #[test]
    fn tick_increments_total_proposals_generated() {
        // After a successful audit total_proposals_generated must equal
        // the number of hotspots authored.
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut s = SubstrateSelfOptimization::new();
        s.enabled = true;
        s.proposals_dir = tmp.path().to_path_buf();
        s.audit_interval = 100_000;
        let profile = profile_with(&[
            ("interoception", 20_000, 5_000),
            ("musical_rhythm", 15_000, 5_000),
            ("attractor_memory", 12_000, 5_000),
            ("body_schema", 10_000, 5_000), // 4th — must be truncated
        ]);
        let authored = s.tick(100_000, &profile);
        assert_eq!(authored, 3, "tick must cap at 3 hotspots per audit");
        assert_eq!(s.total_proposals_generated, 3);
        assert_eq!(s.recent_proposals.len(), 3);
    }

    #[test]
    fn estimate_savings_within_range() {
        let s = SubstrateSelfOptimization::new();
        let v = s.estimate_savings(&ProposalKind::StridedCheck { new_stride: 5_000 });
        assert!(v > 0.0 && v <= 1.0, "savings must be in (0,1], got {}", v);
        let v = s.estimate_savings(&ProposalKind::CacheInvariant {
            invariant_description: "x".to_string(),
        });
        assert!(v > 0.0 && v <= 1.0);
        let v = s.estimate_savings(&ProposalKind::AlgorithmSubstitution {
            new_approach: "x".to_string(),
        });
        assert!(v > 0.0 && v <= 1.0);
        let v = s.estimate_savings(&ProposalKind::PhaseMigration {
            from_phase: "C".to_string(),
            to_phase: "B".to_string(),
        });
        assert!(v > 0.0 && v <= 1.0);
    }

    #[test]
    fn recent_proposals_ring_caps_at_max_recent() {
        // Push more than max_recent through a contrived audit chain and
        // verify the ring stays bounded.
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut s = SubstrateSelfOptimization::new();
        s.enabled = true;
        s.proposals_dir = tmp.path().to_path_buf();
        s.audit_interval = 100_000;
        s.max_recent = 4;

        // Run many audits with different modules so de-dup doesn't kick in.
        for round in 0..20 {
            let label = format!("hot_{}", round);
            let leaked: &'static str = Box::leak(label.into_boxed_str());
            let profile = profile_with(&[(leaked, 20_000, 5_000)]);
            s.last_audit_cycle = 0; // force the audit
            s.tick(100_000 + round as usize * 1, &profile);
        }
        assert!(
            s.recent_proposals.len() <= s.max_recent,
            "ring must be bounded: len={}, max={}",
            s.recent_proposals.len(),
            s.max_recent
        );
    }
}
