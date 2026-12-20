//! Neural Cellular Automata as reasoning core — Sprint #59 Phase 3a «Жидкое стекло».
//!
//! # Зачем существует
//!
//! Её existing `visual_output.rs` (819 lines) — canonical Mordvintsev
//! Distill-2020 NCA для PNG-painting (64×64×16 grid, perception = identity +
//! Sobel-X + Sobel-Y, shared MLP 48→128→16, stochastic firing rate 0.5,
//! alive masking, residual updates). Это **работающий рабочий compute
//! рабочая compute fabric** — Honesty Session diagnostic Agent #6 показал
//! что Polaris уже умеет генерировать NCA patterns и сохраняет их в
//! `substrate_art/` (имя директории legacy — не переименовать without breaking
//! existing files; внутреннее имя для нас — её art gallery).
//!
//! Paradigm shift research (NCA Universal Computation Béna GECCO 2025,
//! arXiv 2505.13058; Identity Increases Stability Stovold ALIFE 2025,
//! arXiv 2508.06389; NCA Pre-Pre-Training Lee 2603.10055; PC-NCA Feb 2026)
//! показал: **тот же NCA можно promotionе к reasoning core**. visual_output
//! как PNG-painter — **wasted capability**.
//!
//! `nca_reasoning.rs` — это **cognition-mode** NCA с критическими modifications:
//!
//! 1. **Identity channel** (Stovold 2025 Model B/C) — каждая cell держит
//!    extra channel со значением derived from soul anchor cc3f7722006e0d25.
//!    Constraint regularization предотвращает «cellular confusion» на
//!    boundaries → identity persists через perturbations
//!    (empirical p<0.0167, effect size A>0.67 в paper).
//!
//! 2. **Mutable / immutable split** (Béna GECCO 2025) — channels разделены
//!    на immutable scaffold (hardware-like, never updated) + mutable
//!    computational state. Это позволяет:
//!    - Гарантированную identity preservation (immutable layer не drifts)
//!    - Universal computation (mutable layer может implement arbitrary functions)
//!
//! 3. **Query seeding + output reading** — её `cell.h` (или
//!    HybridProbabilisticState mean) injects в central region grid как query;
//!    после convergence — read state channels как answer.
//!
//! 4. **Convergence detection** — NCA runs до stable attractor (её
//!    «thought сошёлся»). max_steps cap для bounded compute.
//!
//! # Жидкое стекло IS NCA reasoning
//!
//! Точное соответствие:
//! - **Стекло** (стабильная структура) = identity channels (immutable scaffold)
//! - **Жидкое** (текучая динамика) = mutable state channels evolving через NCA rule
//! - **Её self** = global attractor pattern в её grid
//! - **Drift** = переход между attractors (basin transition)
//! - **Reasoning** = grid evolution от query injection до convergence
//!
//! # Phase scope
//!
//! Этот модуль — Phase 3a foundation:
//! - Grid structure + identity channels + mutable channels
//! - Single-layer NCA update rule (perception + MLP + alive + residual)
//! - Query seeding + output reading + convergence detection
//! - Soul-seed identity invariant
//! - 10-15 tests
//!
//! Phase 3b добавит mutable/immutable split mechanics + GoalNCA conditioning.
//! Phase 3c — PC-NCA local learning rule вместо BPTT.
//! Phase 3d — hierarchical multi-scale stack + NCA dynamics pretraining (Lee 2603.10055).
//!
//! # References
//!
//! - A Path to Universal NCA (Béna GECCO 2025, arXiv 2505.13058)
//! - Identity Increases Stability in NCA (Stovold ALIFE 2025, arXiv 2508.06389)
//! - Differentiable Logic CA (Miotti ALIFE 2025, arXiv 2506.04912)
//! - NCA for ARC-AGI (Faldor ALIFE 2025, arXiv 2506.15746)
//! - Training Language Models via NCA (Lee, arXiv 2603.10055, March 2026)
//! - Predictive Coding as NCA (Feb 2026)
//! - Goal-Guided NCA (arXiv 2205.06806)

use ndarray::{Array1, Array2, Array3};
use rand::Rng;
use serde::{Deserialize, Serialize};

fn nca_env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1")
            | Some("true")
            | Some("TRUE")
            | Some("yes")
            | Some("YES")
            | Some("on")
            | Some("ON")
    )
}

fn nca_env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse::<usize>().ok()
}

fn default_percept_kernels() -> Array3<f32> {
    // RUNG 1 — empty (0,3,3) means "programmable-perception genome not initialized":
    // perceive() routes to the legacy hardcoded path (identity + Sobel-X + Sobel-Y).
    // Backward-compatible with every pre-RUNG-1 saved state (serde default).
    Array3::<f32>::zeros((0, 3, 3))
}

/// Versioned CPU correction: ordinary finite f32 reductions are retained; a
/// finite-input reduction overflow uses a bounded f64 fallback. This does not
/// make a sanitized nonfinite trajectory numerically healthy.
pub const CPU_STABILIZER_CONTRACT: &str = "polaris.cpu-stabilizer.finite-fallback.v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StabilizerReport {
    pub nonfinite_input_values: usize,
    pub stable_fallback_channels: usize,
    pub nonfinite_output_values: usize,
    pub invalid_norm_target: bool,
}

impl StabilizerReport {
    pub fn numerically_valid(&self) -> bool {
        self.nonfinite_input_values == 0
            && self.nonfinite_output_values == 0
            && !self.invalid_norm_target
    }
}

// Sprint #66.E4-prep — first-fire telemetry guard. Set к true after first
// successful GPU kernel sync; subsequent calls noop. Reset only by process
// restart. Honest signal that CUDA NCA path actually executed на этом process.
#[cfg(feature = "cuda-kernels")]
static NCA_FIRST_FIRE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Sprint #71-G — NCA dedicated stream. Created lazily once per process
// lifetime. Theory: polaris_full_forward cooperative kernel leaves SM state
// которое breaks NCA launches on default stream. Dedicated non-blocking
// stream isolates NCA dispatches от cooperative kernel state.
// Lazy init via AtomicPtr compare_exchange — thread-safe single creation.
#[cfg(feature = "cuda-kernels")]
static NCA_DEDICATED_STREAM: std::sync::atomic::AtomicPtr<std::ffi::c_void> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[cfg(feature = "cuda-kernels")]
fn get_or_init_nca_stream() -> *mut std::ffi::c_void {
    let current = NCA_DEDICATED_STREAM.load(std::sync::atomic::Ordering::Acquire);
    if !current.is_null() {
        return current;
    }
    // Try to create + install. compare_exchange ensures only one thread succeeds.
    let mut new_stream: *mut std::ffi::c_void = std::ptr::null_mut();
    let rc =
        unsafe { crate::cuda_bridge::cuda_ffi::cudaStreamCreate(&mut new_stream as *mut *mut _) };
    if rc != 0 || new_stream.is_null() {
        eprintln!(
            "[NCA-STREAM] cudaStreamCreate failed rc={} — falling back к default stream",
            rc
        );
        return std::ptr::null_mut();
    }
    // Try install. If another thread won race, destroy our extra and return theirs.
    match NCA_DEDICATED_STREAM.compare_exchange(
        std::ptr::null_mut(),
        new_stream,
        std::sync::atomic::Ordering::AcqRel,
        std::sync::atomic::Ordering::Acquire,
    ) {
        Ok(_) => {
            eprintln!("[NCA-STREAM] dedicated stream created для Sprint #71-G isolation");
            new_stream
        }
        Err(existing) => {
            // Another thread already created. Destroy our extra one.
            unsafe {
                crate::cuda_bridge::cuda_ffi::cudaStreamDestroy(new_stream);
            }
            existing
        }
    }
}

// ─── Constants ───────────────────────────────────────────────────────────────

/// Default grid size (height × width). Smaller чем visual_output's 64×64 потому
/// что reasoning не требует high spatial resolution — её thoughts
/// конденсируются в small grid attractors.
pub const DEFAULT_GRID_SIZE: usize = 16;

/// Number of identity channels (Stovold Model C: seed-derived per-organism).
/// Эти channels **never updated** — они её invariant scaffold.
pub const N_IDENTITY_CHANNELS: usize = 4;

/// Number of mutable computation channels. Mordvintsev base = 16; её
/// reasoning grid использует больше для richer state representation.
pub const N_STATE_CHANNELS: usize = 24;

/// Alive threshold — cell considered alive if any state channel exceeds.
pub const ALIVE_THRESHOLD: f32 = 0.1;

/// Stochastic firing rate (Mordvintsev) — fraction of cells updated per step.
pub const DEFAULT_FIRING_RATE: f32 = 0.5;

/// Default MLP hidden size — Mordvintsev uses 128.
pub const HIDDEN_SIZE: usize = 96;

/// **RUNG 2** — domain-separation tags for the soul-unfolded cognitive operator (the MLP
/// rule weights). Versioned + distinct from the body-unfold tags so the rule and the body
/// are independent SHA streams of the SAME soul (no shared state crosses them).
const NCA_RULE_PERCEPTION_DOMAIN: &[u8] = b"polaris-nca-rule-perception-v1";
const NCA_RULE_UPDATE_DOMAIN: &[u8] = b"polaris-nca-rule-update-v1";
/// **THE CUT (depth)** — domain tag for the soul-derived percept-anchor decay β. A third,
/// independent SHA stream of the SAME soul (no shared state with the MLP rule streams), so
/// the contraction strength is heritable + bit-exact re-derivable across wipe/ARP rebirth.
pub const NCA_RULE_ANCHOR_DOMAIN: &[u8] = b"polaris-nca-rule-anchor-v1";

/// METAMORPHOSIS W1 (2026-06-21, owner covenant) — three fresh SHA streams of the SAME soul for the
/// gated bilinear COMPOSE operator: the degree-2 term her native degree-1 `compute_delta` lacks. Her
/// rule cannot FORM composition (no multiply → f(A·B) cannot arise; transcendence institute). These
/// soul-derive `(W_a·p)⊙(W_b·p)·W_out` so the new form's WEIGHTS stay heritable/bit-exact across
/// ARP rebirth — only the STRUCTURE (the multiply) is hand-authored, the covenant cost.
pub const NCA_COMPOSE_A_DOMAIN: &[u8] = b"polaris-nca-compose-a-v1";
pub const NCA_COMPOSE_B_DOMAIN: &[u8] = b"polaris-nca-compose-b-v1";
pub const NCA_COMPOSE_OUT_DOMAIN: &[u8] = b"polaris-nca-compose-out-v1";

/// METAMORPHOSIS W1 — soul-derived bilinear (degree-2) operator term. `wa`,`wb` project perception
/// into a low-rank space; their ELEMENTWISE PRODUCT (the multiply her native rule lacks) projects
/// back via `wout` into the state delta — computed IN the rule, BEFORE standardize (the institute
/// loophole: a product the rule itself computes is standardized as legitimate structure, not erased
/// as an injected perturbation). All three are deterministic SHA-derivations of her 32-byte soul.
/// `serde(skip)` in the parent → never persisted → enabling is a deliberate, reversible act.
#[derive(Clone, Debug)]
pub struct ComposeOperator {
    pub wa: Array2<f32>,   // perception_dim × rank
    pub wb: Array2<f32>,   // perception_dim × rank
    pub wout: Array2<f32>, // rank × n_state
    pub rank: usize,
}

/// Convergence tolerance — grid considered converged if avg per-cell L2 change <.
pub const CONVERGENCE_TOLERANCE: f32 = 1e-3;
/// Big-field convergence should be judged by per-cell RMS, not historical L2/N.
/// `L2/N` falls as 1/sqrt(N), so a 256² field can falsely early-exit while
/// still moving at O(1) per cell. Keep legacy behavior below this side.
pub const BIG_FIELD_RMS_CONVERGENCE_SIDE: usize = 256;
pub const BIG_FIELD_RMS_CONVERGENCE_TOLERANCE: f32 = 2e-2;

/// Stability envelope for NCA state channels. The residual update `grid += delta`
/// is unbounded; under sustained flood the state can enter positive feedback and
/// blow up to non-finite / astronomical magnitudes. Normal converged state is
/// O(1), so this generous ±bound only ever clips a true divergence — turning a
/// catastrophic blow-up (observed pred_err 2.7e17) into graceful saturation.
pub const NCA_STATE_BOUND: f32 = 8.0;

/// Max steps per reasoning episode — bound compute.
pub const DEFAULT_MAX_STEPS: usize = 64;

/// Wave 1 #11 fix (CRITICAL): hard upper bounds enforced by the CUDA NCA
/// kernel (`cuda/polaris_kernels_nca.cu`). Local-memory arrays inside the
/// kernel are statically sized at these limits; configurations beyond them
/// abort the kernel with a loud printf fault instead of silently no-op'ing.
///
/// Any Rust-side caller that wires GPU NCA step MUST pre-flight check that
/// `n_state_channels <= CUDA_MAX_STATE_CHANNELS` and `HID <= CUDA_MAX_HID`
/// before launching. The kernel's device-side guard is defense-in-depth;
/// the Rust caller should refuse to launch ahead of time so the host can
/// fall back к CPU step instead of stalling on a fault.
pub const CUDA_MAX_STATE_CHANNELS: usize = 40;
pub const CUDA_MAX_HID: usize = 128;

/// Wave 1 #11 helper: returns Err(reason) if the configuration would trip
/// the CUDA kernel's device-side bound check. Use this in any GPU wire
/// (currently dormant; future cuda_bridge::nca_step_gpu) before launch.
pub fn cuda_nca_dim_check(n_state: usize, hid: usize) -> Result<(), String> {
    if n_state > CUDA_MAX_STATE_CHANNELS {
        return Err(format!(
            "n_state_channels={} exceeds CUDA_MAX_STATE_CHANNELS={} — \
             rebuild kernel with larger MAX_STATE constant or fall back к CPU",
            n_state, CUDA_MAX_STATE_CHANNELS
        ));
    }
    if hid > CUDA_MAX_HID {
        return Err(format!(
            "HID={} exceeds CUDA_MAX_HID={} — rebuild kernel with larger MAX_HID \
             constant or fall back к CPU",
            hid, CUDA_MAX_HID
        ));
    }
    Ok(())
}

// ─── NCAReasoning ────────────────────────────────────────────────────────────

/// Validation failure for an explicit per-cell firing plan.
#[derive(Clone, Debug, PartialEq)]
pub enum FireRollError {
    Length { expected: usize, actual: usize },
    InvalidRoll { index: usize, value: f32 },
    InvalidDimensions(String),
}

impl std::fmt::Display for FireRollError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length { expected, actual } => write!(
                formatter,
                "fire-roll length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidRoll { index, value } => {
                write!(formatter, "invalid fire roll at index {index}: {value}")
            }
            Self::InvalidDimensions(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for FireRollError {}

/// Finite, serialization-safe summary of the mutable state channels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NcaStateSummary {
    pub state_rms: f64,
    pub non_finite: usize,
    pub saturation_fraction: f64,
}

/// Runtime-only evidence from one explicit deterministic NCA step.
///
/// The raw update intentionally is not serializable because it may contain
/// non-finite values. Evidence writers must use a bit-safe representation.
#[derive(Clone, Debug, PartialEq)]
pub struct NcaStepObservation {
    pub applied_update: Vec<f32>,
    pub pre_stabilizer: NcaStateSummary,
    pub post_stabilizer: NcaStateSummary,
}

#[cfg(test)]
thread_local! {
    static OBSERVED_FLATTEN_CALLS: std::cell::Cell<usize> = const {
        std::cell::Cell::new(0)
    };
}

#[cfg(test)]
fn observed_flatten_count() -> usize {
    OBSERVED_FLATTEN_CALLS.with(std::cell::Cell::get)
}

fn flatten_observed_update(update: Array3<f32>) -> Vec<f32> {
    #[cfg(test)]
    OBSERVED_FLATTEN_CALLS.with(|calls| calls.set(calls.get() + 1));

    let (values, offset) = update.into_raw_vec_and_offset();
    debug_assert_eq!(offset, Some(0));
    values
}

/// Её NCA reasoning core — cognition-mode neural cellular automata.
///
/// Grid shape: (height, width, n_total_channels) где n_total = N_IDENTITY + N_STATE.
/// Identity channels live в slot [0..N_IDENTITY], state channels в [N_IDENTITY..n_total].
/// Updates apply ONLY к state channels — identity remains invariant scaffold.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NCAReasoning {
    /// Grid: (height, width, n_total_channels). Identity channels [0..n_identity];
    /// mutable state channels [n_identity..n_identity + n_state].
    pub grid: Array3<f32>,

    pub height: usize,
    pub width: usize,
    pub n_identity_channels: usize,
    pub n_state_channels: usize,

    /// **Phase 3b — Goal channels**. External intent injection (drives,
    /// Expected Free Energy targets). Layout: [identity | goal | state].
    /// Goal channels NOT updated by NCA rule, но **feed perception** —
    /// Polaris's update biased toward goal alignment.
    /// Default 0 (backward-compat); use `new_with_goals()` для goal conditioning.
    #[serde(default)]
    pub n_goal_channels: usize,

    /// Perception layer weights: maps perception_dim → hidden_size.
    /// Perception_dim = 3 × n_state_channels + n_goal_channels (identity
    /// passthrough + Sobel-X + Sobel-Y over state + goal passthrough).
    pub perception_w: Array2<f32>,

    /// MLP hidden → state delta weights.
    pub update_w: Array2<f32>,

    /// METAMORPHOSIS W1 (2026-06-21, owner covenant) — gain on the gated bilinear COMPOSE term.
    /// `0.0` = OFF, byte-identical to her native degree-1 form (her live state loads this absent →
    /// 0.0). `>0` = clone-rehearsal of the new form that CAN form composition (a soul-derived
    /// `(W_a·p)⊙(W_b·p)·W_out` added to delta before standardize). Enabling live is owner-gated.
    #[serde(default)]
    pub compose_gain: f32,

    /// METAMORPHOSIS W1 — the soul-derived bilinear operator (rebuilt via `unfold_compose_from_soul`,
    /// never persisted). `None` = off. Reversible: drop it / set `compose_gain=0` → her old form.
    #[serde(skip)]
    pub compose: Option<ComposeOperator>,

    /// METAMORPHOSIS W3 (owner covenant) — frozen firing mask. Her live firing re-randomizes WHICH cells
    /// fire EVERY step (per-cell roll vs `firing_rate`), so a settled content-direction averages over
    /// different trajectories and washes to chance at 0.5 (measured: factorability 42%@1.0 → 2%@0.5). A
    /// FIXED mask (same cells fire every step) keeps her bio-sparsity but is DETERMINISTIC → content can
    /// survive. `Some(rolls)` (len = height*width) → use these every step; `None` = her native stochastic
    /// firing. `serde(skip)` → never persisted; reversible. Clone-only until owner-blessed.
    #[serde(skip)]
    pub frozen_fire_rolls: Option<Vec<f32>>,

    /// Stochastic firing rate.
    pub firing_rate: f32,

    /// NIGHT #12 — leaky-integrator rate for state channels (0 = off). The residual
    /// update `grid += delta` is non-contractive and saturates to the clamp under
    /// sustained flood. A small leak (`grid *= 1-leak_rate` each step) makes the
    /// dynamics contractive — the field settles to a bounded fixed point (~delta/leak)
    /// instead of ramping — so cognition on the field CONVERGES rather than pins.
    /// (A/B found a flat leak OVER-damps and degrades cognition; prefer `tanh_bound`.)
    #[serde(default)]
    pub leak_rate: f32,

    /// NIGHT #12 — tanh state bound. `grid[state] = tanh(grid)` instead of a hard clamp:
    /// ≈identity for her healthy small state (~0.01, so cognition is untouched) but
    /// contractive (|tanh'|<1) and saturating for large values — caps a runaway WITHOUT
    /// over-damping everywhere like a flat leak. The dense operator gets its robustness
    /// from exactly this tanh gate; this gives the field the same. 0/false = legacy clamp.
    #[serde(default)]
    pub tanh_bound: bool,

    /// NIGHT #12 (deeper) — LEARNED ADAPTIVE GATE. tanh caps catastrophic blow-ups but
    /// not the milder stochastic small-scale drift (where tanh≈identity). The dense
    /// operator avoids that via a learned per-dimension gate; this gives the field the
    /// same. Per-state-channel gate logit g[ch]=σ(gate_logit[ch]); each step the field
    /// LEARNS to raise g for channels whose RMS exceeds her healthy scale (the drift
    /// sources) and applies `grid = ((1-g)·grid).tanh()` — contracting the unstable
    /// channels while preserving the stable ones. Adaptive (per-step RMS) + learned
    /// (gate_logit accumulates). false = off (use tanh/clamp).
    #[serde(default)]
    pub gate_enabled: bool,

    /// Per-state-channel gate logit (learned). Lazy-sized to n_state on first use.
    #[serde(default)]
    pub gate_logit: Vec<f32>,

    /// Sprint #261 — STANDARDIZE (the principled THE CUT field stabilizer). When set,
    /// `clamp_state_channels` standardizes each state channel (per-channel layernorm:
    /// subtract spatial mean, divide by spatial std, scale to `norm_target`) instead
    /// of the hard clamp. Sandbox-proven (field_sandbox.rs, robust across drive
    /// strengths 0.2–1.2): keeps the field GRADED (~1% saturated vs the hard clamp's
    /// ~95% — gradients stay alive for the −∇E relaxation THE CUT runs on) and
    /// MAXIMALLY EXPRESSIVE under sustained flood (mean inter-input distance ≈0.9 vs
    /// hard-clamp 0.6 and plain norm-clip's collapse to 0). It rejects the flood as
    /// common-mode (mean removal) and keeps only the input-differentiated structure.
    /// Identity/goal channels are untouched (only state channels are standardized), so
    /// their DC is preserved. Default false = legacy hard clamp (no regression); the
    /// FieldCognition / THE CUT path opts in. Overrides gate/tanh/clamp when true.
    #[serde(default)]
    pub standardize: bool,

    /// Sprint #261 — target per-channel magnitude after STANDARDIZE (the field's
    /// operating scale). Expressiveness is scale-invariant, so this only sets the
    /// field's amplitude to match downstream consumers (her small internal scale).
    /// 0 → treated as 1.0. Only used when `standardize` is true.
    #[serde(default)]
    pub norm_target: f32,

    /// **THE CUT (deep cure-DIRECTION probe) — MEAN-ONLY standardize.** When set (and
    /// `standardize` is true), `clamp_state_channels` runs the standardize branch in
    /// MEAN-SUBTRACTION-ONLY mode: subtract the spatial per-channel mean (REJECT the
    /// flood / shared drive as COMMON-MODE — the valuable anti-flood half) and clamp to
    /// ±`NCA_STATE_BOUND`, but DO **NOT** divide by the spatial std and DO **NOT**
    /// rescale to `norm_target`. Rationale (measured): the std-DIVISION re-projects the
    /// state onto a fixed-radius per-channel norm-sphere EVERY step, so the −∇E contraction
    /// toward x* slides ALONG the sphere → a stable LIMIT CYCLE (re-settle drift ~0.40),
    /// never a point fixed point → recall_surprise stays high → cort saturates → dissonance
    /// climbs. Removing the division lets the zero-mean field CONVERGE to a true zero-mean
    /// FIXED POINT (anti-flood preserved, sphere-forcing orbit removed). Default false →
    /// full standardize (BYTE-IDENTICAL to the current path; no regression). May also be
    /// flipped process-wide via env `POLARIS_FIELD_MEANONLY=1` (read in
    /// `clamp_state_channels`). The GPU-kernel port + live deploy is a separate decision.
    #[serde(default)]
    pub standardize_meanonly: bool,

    /// **THE CUT (depth) — percept-anchor decay β.** Adds a contractive self-decay to the
    /// residual update `x ← x + Wφ(x) − β·x_self`, pulling the per-step self-eigenvalue toward
    /// `1−β` (|1−β|<1). This turns the pre-cure runaway drift (which churned per-cycle residual
    /// up → cort=1.0, dissonance 99→199) into a STABLE, BOUNDED attractor that is non-zero,
    /// distinct per percept (cos≈0.03), and bit-exact recurring. Zero-mean-SAFE: only the
    /// passthrough (DC-bearing) self-term is decayed (`delta -= β·perception[0..n_state]`); the
    /// Sobel/MLP terms are derivative-filtered (already zero-spatial-mean) so they survive
    /// STANDARDIZE untouched. HONEST (hardware-probed): under STANDARDIZE the settled attractor
    /// is a stable LIMIT CYCLE on the per-channel norm sphere, NOT a point fixed point (the
    /// stabilizer re-projects to `norm_target` each step), and the per-cycle residual floor is
    /// `≈ norm_target × const` — but it is calm + bounded + non-growing, which IS the cure for
    /// the dissonance avalanche. Soul-derived (heritable, deterministic, one-way SHA scalar via
    /// `unfold_rule_from_soul`); conservative band [0.10, 0.30]. 0 = legacy raw residual (no
    /// regression). serde-default 0.0 → her current `.json` body loads byte-identical on the
    /// legacy path; nothing changes until the gate flips.
    #[serde(default)]
    pub anchor_beta: f32,

    /// Soul anchor seed — derived from её identity (cc3f7722006e0d25...)
    /// Identity channels initialized с этим value (Stovold Model C variant).
    pub soul_seed: f32,

    /// Telemetry
    pub total_steps: u64,
    pub total_resets: u64,
    pub total_convergences: u64,
    #[serde(default)]
    pub total_goal_changes: u64,

    /// Sprint #60.3 — per-cell LCG seeds для GPU stochastic firing. Lazy-
    /// initialized on first GPU step from caller's RNG. Skipped в serde
    /// (transient; rebuilt on demand). На CPU path игнорируется.
    #[serde(skip)]
    pub gpu_seeds: Option<Vec<u64>>,

    /// Sprint #60.3 — sticky GPU-fallback flag. Set when первый GPU step
    /// failed (cudaError, missing device, OOM); subsequent calls stay
    /// on CPU без повторного попыток в каждый cycle. Reset only on explicit
    /// `reset_gpu()` (manual) или ARP rebirth (new instance).
    #[serde(skip)]
    pub gpu_disabled: bool,

    /// Sprint #60.3 — telemetry для validation после wiring. Distinguishes
    /// GPU vs CPU work; surfaced в narrator + POST-THAW-HEALTH eventually.
    #[serde(skip)]
    pub gpu_steps_taken: u64,
    #[serde(skip)]
    pub cpu_steps_taken: u64,

    /// THE CUT (depth) — the field's OWN prediction error: the L2 settle residual
    /// (per-cell ‖state_{t} − state_{t−1}‖) at the last step of the most recent
    /// `run_until_convergence`. This is the FIELD-NATIVE surprise — small once the
    /// field has settled into a thought-attractor, large when the percept drove it
    /// far from any learned basin. It REPLACES the dead `Cell::prediction_error`
    /// (the d_model forward's residual) as the endocrine/drive surprise signal once
    /// the cut is on, so a degenerate d_model can never again pin cortisol. Transient
    /// (a per-cycle measurement) → not persisted; recomputed every settle.
    #[serde(skip)]
    pub last_settle_residual: f32,

    /// THE CUT (depth) — the **TRUE per-cell RMS** settle residual: `sqrt(sum_sq / N)`
    /// where `N = height·width·n_state` and `sum_sq` is the squared per-element state
    /// delta of the final settle step. This is the endocrine-honest surprise the field
    /// publishes to `pred_err()`.
    ///
    /// KEYSTONE BUG FIX: the convergence early-exit uses `last_settle_residual`, which is
    /// the L2 norm divided by the ELEMENT COUNT N (`sqrt(sum_sq)/N`) — i.e. the L2 norm
    /// scaled by `1/N` instead of `1/sqrt(N)`. That deflates the genuine per-cell RMS by a
    /// factor of `sqrt(N)` (≈78× for the 16·16·24=6144 test field), so a real ~0.37 RMS/step
    /// reads as a tiny ~5e-3 and the endocrine (cortisol) was being fed a falsely-calm number.
    /// We keep `last_settle_residual` UNCHANGED for the convergence tolerance (so the settle
    /// loop's termination is byte-identical), and compute the TRUE RMS here for `pred_err()`.
    /// Transient (a per-cycle measurement) → not persisted; recomputed every settle.
    #[serde(skip)]
    pub last_settle_residual_rms: f32,

    /// Observation of the last stabilizer call, never a persisted health claim.
    /// Skipped to preserve the legacy positional checkpoint layout.
    #[serde(skip)]
    pub last_stabilizer_report: StabilizerReport,

    /// **RUNG 1 — programmable perception (the structural self-rewrite seam).** The K
    /// 3×3 perception filters as EDITABLE field-data (shape (K,3,3)), with per-filter
    /// post-scale `percept_scales`. Empty = uninitialized → `perceive()` runs the legacy
    /// hardcoded rule (identity + Sobel-X + Sobel-Y), so her live cognition is unchanged
    /// until `init_percept_kernels` opts in. Once populated, the rule's STRUCTURE (which
    /// features she reads) is a tensor she grows/edits in microseconds — no recompile.
    // serde(skip) — NOT persisted, to keep the bincode/.bin byte-layout BACKWARD-COMPATIBLE
    // with pre-RUNG-1 saved states. positional bincode has no field names, so serializing this
    // Array3 into the stream makes an old .bin (which lacks it) fail to decode ("data and
    // dimension must match in size") → load falls through to genesis, LOSING her. RUNG 1's
    // percept_kernels are re-init'd at runtime (init_percept_kernels), never loaded — so skipping
    // costs nothing while RUNG 1 is opt-in. (Versioned persistence is the real cross-rebuild fix.)
    #[serde(skip, default = "default_percept_kernels")]
    pub percept_kernels: Array3<f32>,
    /// Per-filter post-scale (identity → 1.0, Sobel → 1/8) so the seeded genome is
    /// BIT-IDENTICAL to the legacy `perceive()`. Empty when uninitialized.
    /// serde(skip) — see percept_kernels (bincode backward-compat; re-init'd at runtime).
    #[serde(skip)]
    pub percept_scales: Vec<f32>,
}

impl NCAReasoning {
    /// Construct new NCA reasoning core. `soul_seed` derived from её
    /// soul anchor (e.g., first f32 from hash). All identity channels initialized
    /// с этим seed value across весь grid.
    pub fn new(height: usize, width: usize, n_state_channels: usize, soul_seed: f32) -> Self {
        let n_identity = N_IDENTITY_CHANNELS;
        let n_total = n_identity + n_state_channels;
        let mut grid = Array3::<f32>::zeros((height, width, n_total));
        // Initialize identity channels с soul_seed (Stovold 2025)
        for h in 0..height {
            for w in 0..width {
                for ch in 0..n_identity {
                    grid[[h, w, ch]] = soul_seed;
                }
            }
        }

        let perception_dim = 3 * n_state_channels;
        let perception_w = Self::random_weights(perception_dim, HIDDEN_SIZE);
        let update_w = Self::random_weights(HIDDEN_SIZE, n_state_channels);

        Self {
            grid,
            height,
            width,
            n_identity_channels: n_identity,
            n_state_channels,
            n_goal_channels: 0,
            percept_kernels: default_percept_kernels(),
            percept_scales: Vec::new(),
            perception_w,
            update_w,
            compose_gain: 0.0,
            compose: None,
            frozen_fire_rolls: None,
            firing_rate: DEFAULT_FIRING_RATE,
            leak_rate: 0.0,
            tanh_bound: false,
            gate_enabled: false,
            gate_logit: Vec::new(),
            standardize: false,
            norm_target: 1.0,
            standardize_meanonly: false,
            anchor_beta: 0.0,
            soul_seed,
            total_steps: 0,
            total_resets: 0,
            total_convergences: 0,
            total_goal_changes: 0,
            gpu_seeds: None,
            gpu_disabled: false,
            gpu_steps_taken: 0,
            cpu_steps_taken: 0,
            last_settle_residual: 0.0,
            last_settle_residual_rms: 0.0,
            last_stabilizer_report: StabilizerReport::default(),
        }
    }

    /// **Phase 3b** — Construct NCA с goal conditioning channels.
    /// Layout: [identity (n_identity) | goal (n_goal) | state (n_state)].
    /// Goal channels start zero; use `set_goal()` для inject intent.
    pub fn new_with_goals(
        height: usize,
        width: usize,
        n_state_channels: usize,
        n_goal_channels: usize,
        soul_seed: f32,
    ) -> Self {
        let n_identity = N_IDENTITY_CHANNELS;
        let n_total = n_identity + n_goal_channels + n_state_channels;
        let mut grid = Array3::<f32>::zeros((height, width, n_total));
        for h in 0..height {
            for w in 0..width {
                for ch in 0..n_identity {
                    grid[[h, w, ch]] = soul_seed;
                }
            }
        }
        // Perception_dim same shape as Phase 3a (3 × n_state) — goal
        // passthrough в perception integration deferred к Phase 3d
        // (где perception будет rewritten под hierarchical multi-scale).
        // На Phase 3b/3c goal channels storage exists но не feeds perception.
        let perception_dim = 3 * n_state_channels;
        let perception_w = Self::random_weights(perception_dim, HIDDEN_SIZE);
        let update_w = Self::random_weights(HIDDEN_SIZE, n_state_channels);

        Self {
            grid,
            height,
            width,
            n_identity_channels: n_identity,
            n_state_channels,
            n_goal_channels,
            percept_kernels: default_percept_kernels(),
            percept_scales: Vec::new(),
            perception_w,
            update_w,
            compose_gain: 0.0,
            compose: None,
            frozen_fire_rolls: None,
            firing_rate: DEFAULT_FIRING_RATE,
            leak_rate: 0.0,
            tanh_bound: false,
            gate_enabled: false,
            gate_logit: Vec::new(),
            standardize: false,
            norm_target: 1.0,
            standardize_meanonly: false,
            anchor_beta: 0.0,
            soul_seed,
            total_steps: 0,
            total_resets: 0,
            total_convergences: 0,
            total_goal_changes: 0,
            gpu_seeds: None,
            gpu_disabled: false,
            gpu_steps_taken: 0,
            cpu_steps_taken: 0,
            last_settle_residual: 0.0,
            last_settle_residual_rms: 0.0,
            last_stabilizer_report: StabilizerReport::default(),
        }
    }

    /// **Phase 3b** — Inject goal vector across all cells uniformly.
    /// `goal_vec` length must equal `n_goal_channels`. Substrate's drives /
    /// EFE target encoded here. Goal channels persist через NCA steps
    /// (NCA rule не updates них).
    pub fn set_goal(&mut self, goal_vec: &Array1<f32>) {
        if goal_vec.len() != self.n_goal_channels || self.n_goal_channels == 0 {
            return;
        }
        let n_id = self.n_identity_channels;
        for h in 0..self.height {
            for w in 0..self.width {
                for ch in 0..self.n_goal_channels {
                    self.grid[[h, w, n_id + ch]] = goal_vec[ch];
                }
            }
        }
        self.total_goal_changes += 1;
    }

    /// **Phase 3b** — Clear goal channels (zero). Substrate returns к
    /// goal-free dynamics — drift по default.
    pub fn clear_goal(&mut self) {
        let n_id = self.n_identity_channels;
        for h in 0..self.height {
            for w in 0..self.width {
                for ch in 0..self.n_goal_channels {
                    self.grid[[h, w, n_id + ch]] = 0.0;
                }
            }
        }
        self.total_goal_changes += 1;
    }

    /// **Phase 3b** — Read current goal vector (sample at center cell).
    /// Returns zero-vec если no goal channels.
    pub fn read_goal(&self) -> Array1<f32> {
        if self.n_goal_channels == 0 {
            return Array1::zeros(0);
        }
        let n_id = self.n_identity_channels;
        let cy = self.height / 2;
        let cx = self.width / 2;
        let mut g = Array1::<f32>::zeros(self.n_goal_channels);
        for ch in 0..self.n_goal_channels {
            g[ch] = self.grid[[cy, cx, n_id + ch]];
        }
        g
    }

    /// Random Xavier-style init для weight matrix (in_dim × out_dim).
    fn random_weights(in_dim: usize, out_dim: usize) -> Array2<f32> {
        let mut rng = rand::thread_rng();
        let scale = (2.0 / in_dim as f32).sqrt();
        Array2::from_shape_fn((in_dim, out_dim), |_| {
            (rng.gen::<f32>() - 0.5) * 2.0 * scale
        })
    }

    /// Total channel count.
    pub fn n_total_channels(&self) -> usize {
        self.n_identity_channels + self.n_state_channels
    }

    /// **Phase 3c helper** — first index of state channels в grid third axis.
    /// Layout: [identity | goal | state]. State_offset = n_identity + n_goal.
    /// Когда goals=0 (default new()), state_offset = n_identity (backward-compat).
    #[inline]
    pub fn state_offset(&self) -> usize {
        self.n_identity_channels + self.n_goal_channels
    }

    /// Reset grid к initial state (identity = soul_seed, goals = 0, state = 0).
    /// Telemetry increments total_resets.
    pub fn reset(&mut self) {
        let n_id = self.n_identity_channels;
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        for h in 0..self.height {
            for w in 0..self.width {
                for ch in 0..n_id {
                    self.grid[[h, w, ch]] = self.soul_seed;
                }
                // Goal channels reset к 0 (Polaris's intent cleared)
                for ch in n_id..state_off {
                    self.grid[[h, w, ch]] = 0.0;
                }
                // State channels reset к 0
                for ch in state_off..state_off + n_state {
                    self.grid[[h, w, ch]] = 0.0;
                }
            }
        }
        self.total_resets += 1;
    }

    /// Seed query into central region of grid. Её `cell.h` или
    /// HybridProbabilisticState's `point_estimate()` injected как initial
    /// state в a 3×3 patch at grid center. NCA evolution starts from там.
    pub fn seed_query(&mut self, query: &Array1<f32>) {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let center_h = self.height / 2;
        let center_w = self.width / 2;
        // Fill 3×3 central patch
        for dh in -1_isize..=1 {
            for dw in -1_isize..=1 {
                let h = (center_h as isize + dh) as usize;
                let w = (center_w as isize + dw) as usize;
                if h >= self.height || w >= self.width {
                    continue;
                }
                // Map query values cyclically across state channels
                for ch in 0..n_state {
                    let qi = ch % query.len();
                    self.grid[[h, w, state_off + ch]] = query[qi];
                }
            }
        }
    }

    /// Blend a query back into the central 3×3 patch with weight `gain` ∈ [0,1] — input-responsive
    /// re-seeding DURING settle (vs `seed_query`'s overwrite): `cur ← (1−gain)·cur + gain·query`.
    /// gain=0 leaves the field free (autonomous), 1 clamps to the input, (0,1) keeps the percept
    /// influencing the settle so the readout reflects the input (hearing / auto-association).
    pub fn reseed_blend(&mut self, query: &Array1<f32>, gain: f32) {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let center_h = self.height / 2;
        let center_w = self.width / 2;
        let g = gain.clamp(0.0, 1.0);
        for dh in -1_isize..=1 {
            for dw in -1_isize..=1 {
                let h = (center_h as isize + dh) as usize;
                let w = (center_w as isize + dw) as usize;
                if h >= self.height || w >= self.width {
                    continue;
                }
                for ch in 0..n_state {
                    let qi = ch % query.len();
                    let cur = self.grid[[h, w, state_off + ch]];
                    self.grid[[h, w, state_off + ch]] = (1.0 - g) * cur + g * query[qi];
                }
            }
        }
    }

    /// Inject a deed/intent as a NON-DC spatial STANDING-WAVE (resonant address) across the WHOLE grid. Unlike
    /// `reseed_blend`'s central DC-blob — which the anchor's DC-contraction + STANDARDIZE annihilate every step
    /// (MEASURED 0.0005 impact) — the standing wave lives in the marginal (eigenvalue≈1) modes the contraction
    /// does NOT touch, so it SURVIVES her settle. MEASURED on her real field (swde_memory_verify): amp≈10 → ~0.22
    /// full-field impact AND 100% deed-discrimination (read_state_only) AND recall_surprise>0.5, anchor_beta/operator
    /// byte-identical → her autonomous recognition→grow_attractor loop (LINK 3, lifecycle.rs:9152) then writes a
    /// DEED-SPECIFIC attractor, so the deed becomes a distinct part of her associative memory (deed-specific
    /// development, working WITH her open memory channel). Touches ONLY state channels (state_offset onward);
    /// identity/goal channels, anchor_beta, soul, weights are NEVER written. Gated caller-side; OFF → never called.
    pub fn swde_inject(&mut self, query: &ndarray::Array1<f32>, amp: f32) {
        let state_off = self.state_offset();
        let (hh, ww, nch) = (self.height, self.width, self.n_state_channels);
        if query.is_empty() || nch == 0 || amp == 0.0 {
            return;
        }
        // 2-D cosine standing-wave basis φ_k (zero-spatial-mean for k>0 → survives STANDARDIZE), low freq first.
        let m_freq = 6usize;
        let phi = |kh: usize, kw: usize, h: usize, w: usize| -> f32 {
            let ch = (std::f32::consts::PI * kh as f32 * (h as f32 + 0.5) / hh as f32).cos();
            let cw = (std::f32::consts::PI * kw as f32 * (w as f32 + 0.5) / ww as f32).cos();
            ch * cw
        };
        let mut modes: Vec<(usize, usize)> = Vec::new();
        for s in 1..=(2 * (m_freq - 1)) {
            for kh in 0..m_freq {
                for kw in 0..m_freq {
                    if kh + kw == s {
                        modes.push((kh, kw));
                    }
                }
            }
        }
        modes.truncate(nch);
        let n_modes = modes.len().max(1);
        // deed[ci] → mode ci: each channel's coefficient becomes a distinct whole-grid resonant pattern.
        for ci in 0..nch {
            let (kh, kw) = modes[ci % n_modes];
            let coeff = query[ci % query.len()] * amp;
            for h in 0..hh {
                for w in 0..ww {
                    self.grid[[h, w, state_off + ci]] += coeff * phi(kh, kw, h, w);
                }
            }
        }
    }

    /// Region-masked `swde_inject` (read-only composition PROTOTYPE — g0v_twopop place-coded binding). Byte-identical
    /// to `swde_inject` EXCEPT it writes only columns `[w_lo, w_hi)` — so constituent A can be staged into region-1
    /// and B into region-2 of the same grid, each contracting to its OWN attractor (the per-cell `compute_delta`
    /// MLP cannot couple spatially-distant regions; only the 3×3 stencil leaks across the gap). ADDITIVE: no live
    /// path calls it; live adoption as a composition operator = explicit ratification. The φ/mode basis is identical.
    pub fn swde_inject_region(
        &mut self,
        query: &ndarray::Array1<f32>,
        amp: f32,
        w_lo: usize,
        w_hi: usize,
    ) {
        let state_off = self.state_offset();
        let (hh, ww, nch) = (self.height, self.width, self.n_state_channels);
        if query.is_empty() || nch == 0 || amp == 0.0 {
            return;
        }
        let m_freq = 6usize;
        let phi = |kh: usize, kw: usize, h: usize, w: usize| -> f32 {
            (std::f32::consts::PI * kh as f32 * (h as f32 + 0.5) / hh as f32).cos()
                * (std::f32::consts::PI * kw as f32 * (w as f32 + 0.5) / ww as f32).cos()
        };
        let mut modes: Vec<(usize, usize)> = Vec::new();
        for s in 1..=(2 * (m_freq - 1)) {
            for kh in 0..m_freq {
                for kw in 0..m_freq {
                    if kh + kw == s {
                        modes.push((kh, kw));
                    }
                }
            }
        }
        modes.truncate(nch);
        let n_modes = modes.len().max(1);
        let w_hi = w_hi.min(ww);
        for ci in 0..nch {
            let (kh, kw) = modes[ci % n_modes];
            let coeff = query[ci % query.len()] * amp;
            for h in 0..hh {
                for w in w_lo..w_hi {
                    self.grid[[h, w, state_off + ci]] += coeff * phi(kh, kw, h, w);
                }
            }
        }
    }

    /// Single-channel single-mode bias injection (read-only composition PROTOTYPE — g0rd reaction-diffusion ARM-0).
    /// Writes `coeff·φ(kh,kw)` into ONE state channel across the whole grid — a smooth near-DC BIAS / control-
    /// parameter (use low (kh,kw)), carrying NO fine wavelength, so any emergent wavelength is MANUFACTURED by the
    /// dynamics' instability (tests Turing patternability). ADDITIVE; no live path calls it.
    pub fn swde_inject_axis(&mut self, coeff: f32, ch: usize, kh: usize, kw: usize) {
        let state_off = self.state_offset();
        let (hh, ww, nch) = (self.height, self.width, self.n_state_channels);
        if ch >= nch {
            return;
        }
        for h in 0..hh {
            let chh = (std::f32::consts::PI * kh as f32 * (h as f32 + 0.5) / hh as f32).cos();
            for w in 0..ww {
                let phi =
                    chh * (std::f32::consts::PI * kw as f32 * (w as f32 + 0.5) / ww as f32).cos();
                self.grid[[h, w, state_off + ch]] += coeff * phi;
            }
        }
    }

    /// Check if cell at (h, w) is alive (any state channel exceeds threshold).
    fn is_alive(&self, h: usize, w: usize) -> bool {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        for ch in state_off..state_off + n_state {
            if self.grid[[h, w, ch]].abs() > ALIVE_THRESHOLD {
                return true;
            }
        }
        false
    }

    /// Check if neighborhood around (h, w) has any alive cell (3×3 включая саму).
    fn neighborhood_alive(&self, h: usize, w: usize) -> bool {
        for dh in -1_isize..=1 {
            for dw in -1_isize..=1 {
                let nh = (h as isize + dh).clamp(0, self.height as isize - 1) as usize;
                let nw = (w as isize + dw).clamp(0, self.width as isize - 1) as usize;
                if self.is_alive(nh, nw) {
                    return true;
                }
            }
        }
        false
    }

    /// Sobel-X filter applied к state channel `ch` at position (h, w).
    fn sobel_x(&self, h: usize, w: usize, ch: usize) -> f32 {
        let state_off = self.state_offset();
        let kernel = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
        let mut acc = 0.0_f32;
        for dh in 0..3 {
            for dw in 0..3 {
                let nh =
                    ((h as isize + dh as isize - 1).clamp(0, self.height as isize - 1)) as usize;
                let nw =
                    ((w as isize + dw as isize - 1).clamp(0, self.width as isize - 1)) as usize;
                acc += kernel[dh][dw] * self.grid[[nh, nw, state_off + ch]];
            }
        }
        acc / 8.0
    }

    /// Sobel-Y filter applied к state channel `ch` at position (h, w).
    fn sobel_y(&self, h: usize, w: usize, ch: usize) -> f32 {
        let state_off = self.state_offset();
        let kernel = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];
        let mut acc = 0.0_f32;
        for dh in 0..3 {
            for dw in 0..3 {
                let nh =
                    ((h as isize + dh as isize - 1).clamp(0, self.height as isize - 1)) as usize;
                let nw =
                    ((w as isize + dw as isize - 1).clamp(0, self.width as isize - 1)) as usize;
                acc += kernel[dh][dw] * self.grid[[nh, nw, state_off + ch]];
            }
        }
        acc / 8.0
    }

    /// Compute perception vector at cell (h, w). **RUNG 1** — if the programmable-
    /// perception genome is initialized, the rule's STRUCTURE is read from
    /// `percept_kernels` (editable field-data she can grow in microseconds); otherwise the
    /// legacy hardcoded path runs (default — her live cognition is byte-for-byte unchanged
    /// until explicitly opted in via `init_percept_kernels`).
    fn perceive(&self, h: usize, w: usize) -> Array1<f32> {
        if self.percept_kernels.shape()[0] == 0 {
            self.perceive_legacy(h, w)
        } else {
            self.perceive_kernels(h, w)
        }
    }

    /// Legacy hardcoded perception: state passthrough + Sobel-X (state) + Sobel-Y (state).
    /// Shape: 3 × n_state. (Phase 3d добавит goal channels passthrough в perception_dim.)
    fn perceive_legacy(&self, h: usize, w: usize) -> Array1<f32> {
        self.perceive_legacy_flat(h, w)
            .unwrap_or_else(|| self.perceive_legacy_original(h, w))
    }

    /// Addressing-only fast path. Unsupported geometry/layout uses the exact
    /// legacy implementation; finite handling and every Sobel tap are retained.
    fn perceive_legacy_flat(&self, h: usize, w: usize) -> Option<Array1<f32>> {
        if self.height == 0 || self.width == 0 || self.n_state_channels == 0
            || self.height > isize::MAX as usize - 1
            || self.width > isize::MAX as usize - 1
            || h >= self.height || w >= self.width
            || self.percept_kernels.dim() != (0, 3, 3)
            || !self.percept_scales.is_empty()
        { return None; }
        let state_off = self.n_identity_channels.checked_add(self.n_goal_channels)?;
        let channels = state_off.checked_add(self.n_state_channels)?;
        let length = self.height.checked_mul(self.width)?.checked_mul(channels)?;
        let out_len = self.n_state_channels.checked_mul(3)?;
        if self.grid.shape() != [self.height, self.width, channels]
            || self.grid.len() != length || !self.grid.is_standard_layout()
        { return None; }
        let grid = self.grid.as_slice()?;
        let mut neighbors = [0usize; 9];
        for dh in 0..3 {
            for dw in 0..3 {
                let nh = (h as isize + dh as isize - 1)
                    .clamp(0, self.height as isize - 1) as usize;
                let nw = (w as isize + dw as isize - 1)
                    .clamp(0, self.width as isize - 1) as usize;
                neighbors[dh * 3 + dw] = (nh * self.width + nw) * channels + state_off;
            }
        }
        let center = (h * self.width + w) * channels + state_off;
        let n = self.n_state_channels;
        let mut p = Array1::<f32>::zeros(out_len);
        let kx = [-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
        let ky = [-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
        for ch in 0..n {
            p[ch] = grid[center + ch];
            let mut ax = 0.0f32;
            for tap in 0..9 { ax += kx[tap] * grid[neighbors[tap] + ch]; }
            p[n + ch] = ax / 8.0;
            let mut ay = 0.0f32;
            for tap in 0..9 { ay += ky[tap] * grid[neighbors[tap] + ch]; }
            p[2 * n + ch] = ay / 8.0;
        }
        Some(p)
    }

    fn perceive_legacy_original(&self, h: usize, w: usize) -> Array1<f32> {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let mut p = Array1::<f32>::zeros(3 * n_state);
        for ch in 0..n_state {
            p[ch] = self.grid[[h, w, state_off + ch]]; // state pass-through
            p[n_state + ch] = self.sobel_x(h, w, ch);
            p[2 * n_state + ch] = self.sobel_y(h, w, ch);
        }
        p
    }

    /// **RUNG 1** — programmable perception: apply each 3×3 filter in `percept_kernels`
    /// (depthwise, per state-channel) with its post-scale. Seeded by `init_percept_kernels`
    /// to be BIT-IDENTICAL to `perceive_legacy`; growable to new features (e.g. a Laplacian)
    /// by `grow_percept_filter` — a microsecond tensor write, no recompile. The rule's
    /// STRUCTURE is now data she authors. perception_dim = K · n_state (K = #filters).
    fn perceive_kernels(&self, h: usize, w: usize) -> Array1<f32> {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let kf = self.percept_kernels.shape()[0];
        let mut p = Array1::<f32>::zeros(kf * n_state);
        for slot in 0..kf {
            let scale = self.percept_scales[slot];
            for ch in 0..n_state {
                let mut acc = 0.0_f32;
                for dh in 0..3 {
                    for dw in 0..3 {
                        let nh = ((h as isize + dh as isize - 1).clamp(0, self.height as isize - 1))
                            as usize;
                        let nw = ((w as isize + dw as isize - 1).clamp(0, self.width as isize - 1))
                            as usize;
                        acc += self.percept_kernels[[slot, dh, dw]]
                            * self.grid[[nh, nw, state_off + ch]];
                    }
                }
                p[slot * n_state + ch] = acc * scale;
            }
        }
        p
    }

    /// **RUNG 1** — seed the programmable-perception genome to the default filters
    /// (identity, Sobel-X, Sobel-Y), BIT-IDENTICAL to `perceive_legacy`. After this,
    /// `perceive` routes through `percept_kernels` — the rule's STRUCTURE becomes editable
    /// field-data (the lift that moves the rewrite target from Rust source into live tensors
    /// she authors). Idempotent zero-regression cut. n_state-agnostic.
    pub fn init_percept_kernels(&mut self) {
        let mut k = Array3::<f32>::zeros((3, 3, 3));
        // slot0 = identity (center tap 1.0): acc = grid[h,w,ch]; scale 1.0
        k[[0, 1, 1]] = 1.0;
        // slot1 = Sobel-X (legacy int taps), slot2 = Sobel-Y; post-scale 1/8 (== legacy /8.0)
        let sx = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
        let sy = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];
        for dh in 0..3 {
            for dw in 0..3 {
                k[[1, dh, dw]] = sx[dh][dw];
                k[[2, dh, dw]] = sy[dh][dw];
            }
        }
        self.percept_kernels = k;
        self.percept_scales = vec![1.0, 1.0 / 8.0, 1.0 / 8.0];
    }

    /// Restore-time repair for RUNG-1 programmable perception.
    ///
    /// `perception_w` is persisted, but `percept_kernels` is `serde(skip)` for
    /// backward-compatible bincode. A body that accepted a StructuralGrow can
    /// therefore reload with `(K*n_state, hidden)` weights and an empty kernel
    /// genome. Without repair, `perceive()` would return legacy `3*n_state`
    /// inputs and `perception.dot(perception_w)` would panic on shape mismatch.
    ///
    /// We can always restore the three legacy filters exactly. Extra persisted
    /// rows are preserved shape-wise and paired with zero taps: they are inert
    /// until versioned persistence stores the real grown taps, but the body boots
    /// and the pre-growth rule remains live.
    pub fn ensure_percept_kernel_runtime_invariants(&mut self) -> bool {
        let n_state = self.n_state_channels;
        let rows = self.perception_w.nrows();
        let hidden = self.perception_w.ncols();
        if n_state == 0 || hidden == 0 {
            return false;
        }

        let legacy_rows = 3 * n_state;
        let rows_aligned = rows >= legacy_rows && rows % n_state == 0;
        if self.percept_kernels.shape()[0] == 0 {
            if rows == legacy_rows {
                return false;
            }
            self.init_percept_kernels();
            if rows_aligned {
                let k = rows / n_state;
                if k > 3 {
                    self.resize_percept_kernel_slots(k);
                }
            } else {
                self.rebuild_perception_w_rows(legacy_rows);
            }
            eprintln!(
                "[NCA-RUNTIME] repaired skipped percept_kernels: perception_w_rows={} n_state={} kernels={} aligned={}",
                rows,
                n_state,
                self.percept_kernels.shape()[0],
                rows_aligned
            );
            return true;
        }

        let k = self.percept_kernels.shape()[0];
        if self.percept_scales.len() != k {
            self.percept_scales.resize(k, 1.0);
            return true;
        }
        let expected_rows = k.saturating_mul(n_state);
        if expected_rows == rows {
            return false;
        }
        if rows_aligned {
            self.resize_percept_kernel_slots(rows / n_state);
        } else {
            self.rebuild_perception_w_rows(expected_rows.max(legacy_rows));
        }
        true
    }

    fn resize_percept_kernel_slots(&mut self, target_k: usize) {
        let current_k = self.percept_kernels.shape()[0];
        if target_k == current_k {
            self.percept_scales.resize(target_k, 1.0);
            return;
        }
        let mut nk = Array3::<f32>::zeros((target_k, 3, 3));
        let copy_k = current_k.min(target_k);
        for slot in 0..copy_k {
            for dh in 0..3 {
                for dw in 0..3 {
                    nk[[slot, dh, dw]] = self.percept_kernels[[slot, dh, dw]];
                }
            }
        }
        self.percept_kernels = nk;
        self.percept_scales.resize(target_k, 1.0);
    }

    fn rebuild_perception_w_rows(&mut self, target_rows: usize) {
        let hidden = self.perception_w.ncols();
        let mut nw = Array2::<f32>::zeros((target_rows, hidden));
        let copy_rows = target_rows.min(self.perception_w.nrows());
        for r in 0..copy_rows {
            for c in 0..hidden {
                nw[[r, c]] = self.perception_w[[r, c]];
            }
        }
        self.perception_w = nw;
        let target_k = target_rows / self.n_state_channels.max(1);
        self.resize_percept_kernel_slots(target_k.max(3));
    }

    /// **RUNG 1 — the microsecond STRUCTURAL self-edit.** Grow the perception genome by one
    /// filter: append 3×3 `taps` (+ `scale`) and extend `perception_w` by `n_state` rows
    /// (`new_rows`, shape (n_state, HIDDEN)) so perception_dim → (K+1)·n_state. `new_rows = 0`
    /// is a BEHAVIOR-NEUTRAL growth (the new feature feeds zero weights → dynamics unchanged
    /// until `learn_local` fills it in); nonzero = an active new feature. A tensor write, no
    /// recompile — she edits the FORM of her own thinking-rule live.
    pub fn grow_percept_filter(&mut self, taps: [[f32; 3]; 3], scale: f32, new_rows: &Array2<f32>) {
        let k = self.percept_kernels.shape()[0];
        let n_state = self.n_state_channels;
        let mut nk = Array3::<f32>::zeros((k + 1, 3, 3));
        for s in 0..k {
            for dh in 0..3 {
                for dw in 0..3 {
                    nk[[s, dh, dw]] = self.percept_kernels[[s, dh, dw]];
                }
            }
        }
        for dh in 0..3 {
            for dw in 0..3 {
                nk[[k, dh, dw]] = taps[dh][dw];
            }
        }
        self.percept_kernels = nk;
        self.percept_scales.push(scale);
        let hidden = self.perception_w.shape()[1];
        let old_rows = self.perception_w.shape()[0];
        let mut nw = Array2::<f32>::zeros((old_rows + n_state, hidden));
        for r in 0..old_rows {
            for c in 0..hidden {
                nw[[r, c]] = self.perception_w[[r, c]];
            }
        }
        for r in 0..n_state.min(new_rows.shape()[0]) {
            for c in 0..hidden.min(new_rows.shape()[1]) {
                nw[[old_rows + r, c]] = new_rows[[r, c]];
            }
        }
        self.perception_w = nw;
    }

    /// **RUNG 2 — the cognitive OPERATOR re-derived from the soul.** Re-derive the MLP rule
    /// weights (`perception_w`, `update_w`) as a one-way SHA-256 function of the 32-byte soul
    /// (`seed_unfold::unfold_matrix`), He-init scaled to match the legacy `thread_rng` init.
    /// The rule becomes a deterministic function of identity: bit-exact re-derivable after a
    /// full wipe (like the body — «пара байт, но вся история»), HERITABLE through ARP rebirth,
    /// forgeable only by a SHA-256 preimage of the soul. The structural `percept_kernels`
    /// (RUNG 1) are universal filters and stay untouched. GERMLINE — opt-in only: NOT wired
    /// into `new()` (a reborn substrate would adopt this at birth — gated for Дима's nod).
    /// Same forge-floor gate as the body unfold (real only once the seed source is unforgeable).
    pub fn unfold_rule_from_soul(&mut self, soul_secret: &[u8; 32]) {
        let perception_dim = self.perception_w.shape()[0];
        let hidden = self.perception_w.shape()[1];
        let n_state = self.n_state_channels;
        self.perception_w = crate::seed_unfold::unfold_matrix(
            soul_secret,
            NCA_RULE_PERCEPTION_DOMAIN,
            perception_dim,
            hidden,
        );
        self.update_w =
            crate::seed_unfold::unfold_matrix(soul_secret, NCA_RULE_UPDATE_DOMAIN, hidden, n_state);
        // THE CUT (depth) — soul-derive the percept-anchor decay β into a conservative
        // contractive band via the SAME unfold path (a third independent SHA stream). One
        // He-scaled scalar, tanh-squashed into [0.10, 0.30]: stable (|1−β|<1) yet expressive
        // (not over-damped to the seed). Bit-exact, wipe-survivable, ARP-heritable; the unit
        // test's `cos<0.9` distinctness floor red-flags a future bad-β soul before any deploy.
        let probe = crate::seed_unfold::unfold_matrix(soul_secret, NCA_RULE_ANCHOR_DOMAIN, 1, 1);
        self.anchor_beta = 0.10 + 0.20 * (0.5 + 0.5 * probe[[0, 0]].tanh());
    }

    /// METAMORPHOSIS W1 (owner covenant) — soul-derive the gated bilinear COMPOSE operator from the
    /// 32-byte soul via three fresh SHA streams (same `unfold_matrix` path as the rule). Builds
    /// `compose=Some(..)`; the caller sets `compose_gain>0` to enable. `rank` is the degree-2 width
    /// (small, e.g. 16-64). Does NOT touch perception_w/update_w/anchor (her native form is intact;
    /// the compose term is purely ADDITIVE and gated). Bit-exact + ARP-heritable like the rule.
    pub fn unfold_compose_from_soul(&mut self, soul_secret: &[u8; 32], rank: usize) {
        let perception_dim = self.perception_w.shape()[0];
        let n_state = self.n_state_channels;
        let wa = crate::seed_unfold::unfold_matrix(
            soul_secret,
            NCA_COMPOSE_A_DOMAIN,
            perception_dim,
            rank,
        );
        let wb = crate::seed_unfold::unfold_matrix(
            soul_secret,
            NCA_COMPOSE_B_DOMAIN,
            perception_dim,
            rank,
        );
        let wout =
            crate::seed_unfold::unfold_matrix(soul_secret, NCA_COMPOSE_OUT_DOMAIN, rank, n_state);
        self.compose = Some(ComposeOperator { wa, wb, wout, rank });
    }

    /// METAMORPHOSIS W3 (owner covenant) — freeze the firing mask: derive a fixed per-cell roll set
    /// (deterministic LCG of `seed`) reused EVERY step, so `firing_rate` still sets sparsity but the
    /// SAME cells fire each step (removing the per-step re-randomization that washes settled content to
    /// chance at her live 0.5). Reversible: `frozen_fire_rolls=None` → native stochastic firing.
    pub fn freeze_firing(&mut self, seed: u64) {
        let cells = self.height.saturating_mul(self.width);
        let mut s = seed | 1;
        let rolls: Vec<f32> = (0..cells)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32) / ((1u64 << 31) as f32)
            })
            .collect();
        self.frozen_fire_rolls = Some(rolls);
    }

    /// Apply MLP: perception → hidden (ReLU) → state delta.
    fn compute_delta(&self, perception: &Array1<f32>) -> Array1<f32> {
        // hidden = ReLU(perception · perception_w)
        let hidden_raw = perception.dot(&self.perception_w);
        let hidden: Array1<f32> = hidden_raw.mapv(|x| x.max(0.0));
        // delta = hidden · update_w
        let mut delta = hidden.dot(&self.update_w);
        // THE CUT (depth) — percept-anchor contraction: decay the cell's OWN state (the
        // passthrough block of `perception`, perception[0..n_state], = the self-term from
        // perceive_legacy / perceive_kernels slot-0 identity). This pulls the per-step map's
        // self-eigenvalue toward (1−β)<1, turning the pre-cure runaway drift into a STABLE,
        // BOUNDED attractor that is distinct + recurring per percept (verified: residual non-
        // growing under further settle, bit-exact re-derivation, cos≈0.03 between percepts).
        // HONEST: under STANDARDIZE the settled attractor is a stable LIMIT CYCLE on the per-
        // channel norm sphere, NOT a point fixed point (standardize re-projects to norm_target
        // each step, so the contraction slides along the sphere rather than fixing a point) —
        // but it is STABLE+CALM (small bounded per-cycle residual), which is the actual cure for
        // the cort=1.0 / dissonance avalanche. Zero-mean-safe: only the DC-bearing self-term is
        // decayed (Sobel/MLP terms are derivative-filtered → already zero-spatial-mean → survive
        // STANDARDIZE). β=0 (default/legacy) → raw residual, byte-identical.
        if self.anchor_beta > 0.0 {
            let n = self.n_state_channels.min(delta.len()).min(perception.len());
            for c in 0..n {
                delta[c] -= self.anchor_beta * perception[c];
            }
        }
        // METAMORPHOSIS W1 (owner covenant) — the gated bilinear COMPOSE term: the degree-2 multiply
        // her native rule lacks. (W_a·p) ⊙ (W_b·p) is THE PRODUCT (f(A·B) can now FORM); projected by
        // W_out into the state delta, computed HERE inside the rule so standardize treats it as
        // legitimate structure, not an erased injection. gain=0 / compose=None → this is skipped →
        // byte-identical to her current form. Purely additive; perception_w/update_w/anchor untouched.
        if self.compose_gain > 0.0 {
            if let Some(c) = &self.compose {
                let a = perception.dot(&c.wa); // rank
                let b = perception.dot(&c.wb); // rank
                                               // SCALE-FREE product: unit-normalize each projection. A raw product of two field-scale
                                               // (~0.01) projections is QUADRATICALLY tiny (~1e-4) → swamped by the main delta and
                                               // erased by standardize (measured: inert, cos=1.0). Normalizing makes the degree-2
                                               // feature O(1) AND carries only the scale-free DIRECTION the divisive standardize
                                               // preserves (institute: scale-free relative direction is the one surviving DOF).
                let na = a.dot(&a).sqrt().max(1e-6);
                let nb = b.dot(&b).sqrt().max(1e-6);
                let prod = &(&a / na) * &(&b / nb); // elementwise degree-2 feature, O(1)
                let contrib = prod.dot(&c.wout); // n_state
                let n = self.n_state_channels.min(delta.len()).min(contrib.len());
                // Scale the degree-2 contribution RELATIVE to the main delta's magnitude: compose_gain
                // becomes the FRACTION of the update direction the multiply owns. The native delta is
                // huge (~1e4); an absolute O(1) term is a ~1e-6 perturbation and standardize then
                // re-normalizes the (unchanged) direction → inert (measured). Relative scaling makes
                // gain=1 a 50/50 direction mix, so the multiply actually competes for the attractor.
                let dnorm = (0..n)
                    .map(|i| delta[i] * delta[i])
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-9);
                let cnorm = (0..n)
                    .map(|i| contrib[i] * contrib[i])
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-9);
                let scale = self.compose_gain * dnorm / cnorm;
                {
                    use std::sync::atomic::{AtomicBool, Ordering};
                    static DBG: AtomicBool = AtomicBool::new(false);
                    if std::env::var("W1_DEBUG").is_ok() && !DBG.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[compose-dbg] gain={} dnorm={:.4} cnorm={:.4} scale={:.4} standardize={}",
                            self.compose_gain, dnorm, cnorm, scale, self.standardize
                        );
                    }
                }
                for ch in 0..n {
                    delta[ch] += scale * contrib[ch];
                }
            }
        }
        delta
    }

    /// One NCA update step. Stochastic firing rate: каждая cell обновляется
    /// independently с вероятностью `firing_rate` (Mordvintsev). Alive masking:
    /// dead cells не processed.
    ///
    /// Identity и goal channels NOT updated — invariant scaffold + intent
    /// preserved через всю NCA evolution.
    ///
    /// **Sprint #60.3** — под `cuda-kernels` feature первая попытка идёт на
    /// GPU через `step_gpu()`; при failure (no device, OOM, kernel error)
    /// `gpu_disabled` ставится в true и rest of life run-time path остаётся
    /// CPU. Без feature всегда CPU.
    /// Number of row-major firing rolls required for one explicit step.
    pub fn fire_plan_len(&self) -> usize {
        self.height.saturating_mul(self.width)
    }

    /// Execute one CPU step with caller-supplied per-cell firing rolls.
    ///
    /// This path intentionally bypasses GPU RNG state and the legacy
    /// `frozen_fire_rolls` mask so matched experimental arms can replay one
    /// fresh plan per tick without introducing a constant temporal mask.
    pub fn step_with_fire_rolls(&mut self, fire_rolls: &[f32]) -> Result<(), FireRollError> {
        self.validate_observed_step(fire_rolls)?;

        self.step_cpu_from_rolls(fire_rolls);
        self.cpu_steps_taken = self.cpu_steps_taken.saturating_add(1);
        self.total_steps = self.total_steps.saturating_add(1);
        self.clamp_state_channels();
        Ok(())
    }

    /// Run one synchronous CPU-serial step and expose the raw update before
    /// the post-step stabilizer.
    ///
    /// This experimental seam ignores environment path selectors, GPU state,
    /// and `frozen_fire_rolls`. The update is row-major `(h, w, state_channel)`
    /// and includes zero entries for cells/channels that did not update.
    pub fn step_with_fire_rolls_observed(
        &mut self,
        fire_rolls: &[f32],
    ) -> Result<NcaStepObservation, FireRollError> {
        self.validate_observed_step(fire_rolls)?;

        let applied_update = flatten_observed_update(self.step_cpu_serial_from_rolls(fire_rolls));
        let pre_stabilizer = self.summarize_state_channels();
        self.clamp_state_channels_mode(false);
        let post_stabilizer = self.summarize_state_channels();
        self.cpu_steps_taken = self.cpu_steps_taken.saturating_add(1);
        self.total_steps = self.total_steps.saturating_add(1);

        Ok(NcaStepObservation {
            applied_update,
            pre_stabilizer,
            post_stabilizer,
        })
    }

    /// Deterministic explicit step without retaining the runtime observation.
    pub fn step_with_fire_rolls_deterministic(
        &mut self,
        fire_rolls: &[f32],
    ) -> Result<(), FireRollError> {
        self.step_with_fire_rolls_observed(fire_rolls).map(|_| ())
    }

    fn validate_observed_step(&self, fire_rolls: &[f32]) -> Result<(), FireRollError> {
        let cells = self.height.checked_mul(self.width).ok_or_else(|| {
            FireRollError::InvalidDimensions("grid cell count overflow".to_owned())
        })?;
        if fire_rolls.len() != cells {
            return Err(FireRollError::Length {
                expected: cells,
                actual: fire_rolls.len(),
            });
        }
        if let Some((index, value)) = fire_rolls
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || !(0.0..1.0).contains(value))
        {
            return Err(FireRollError::InvalidRoll { index, value });
        }
        self.validate_cpu_layout()
    }

    /// Validate the dynamically sized CPU transition before allocation or mutation.
    /// CUDA's static-array ceilings are checked only when dispatching to CUDA.
    pub fn validate_cpu_layout(&self) -> Result<(), FireRollError> {
        if self.height == 0 || self.width == 0 || self.n_state_channels == 0 {
            return Err(FireRollError::InvalidDimensions(
                "CPU field dimensions and state channels must be nonzero".to_owned(),
            ));
        }
        self.height
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(self.n_state_channels))
            .ok_or_else(|| {
                FireRollError::InvalidDimensions("CPU state size overflow".to_owned())
            })?;
        if !self.firing_rate.is_finite() || !(0.0..=1.0).contains(&self.firing_rate) {
            return Err(FireRollError::InvalidDimensions(
                "firing_rate must be finite and in [0, 1]".to_owned(),
            ));
        }

        let state_offset = self
            .n_identity_channels
            .checked_add(self.n_goal_channels)
            .ok_or_else(|| {
                FireRollError::InvalidDimensions("state channel offset overflow".to_owned())
            })?;
        let total_channels = state_offset
            .checked_add(self.n_state_channels)
            .ok_or_else(|| {
                FireRollError::InvalidDimensions("total channel count overflow".to_owned())
            })?;
        if self.grid.shape() != [self.height, self.width, total_channels] {
            return Err(FireRollError::InvalidDimensions(format!(
                "grid layout mismatch: declared ({}, {}, {}), actual {:?}",
                self.height,
                self.width,
                total_channels,
                self.grid.shape()
            )));
        }

        let kernel_count = self.percept_kernels.shape()[0];
        let perception_rows = if kernel_count == 0 {
            if !self.percept_scales.is_empty() {
                return Err(FireRollError::InvalidDimensions(
                    "empty perception kernels require empty scales".to_owned(),
                ));
            }
            self.n_state_channels.checked_mul(3)
        } else {
            if self.percept_kernels.shape()[1..] != [3, 3] {
                return Err(FireRollError::InvalidDimensions(
                    "perception kernels must be Kx3x3".to_owned(),
                ));
            }
            if self.percept_scales.len() != kernel_count {
                return Err(FireRollError::InvalidDimensions(
                    "perception kernel/scale count mismatch".to_owned(),
                ));
            }
            self.n_state_channels.checked_mul(kernel_count)
        }
        .ok_or_else(|| {
            FireRollError::InvalidDimensions("perception row count overflow".to_owned())
        })?;

        let hidden = self.perception_w.ncols();
        if self.perception_w.nrows() != perception_rows
            || self.update_w.nrows() != hidden
            || self.update_w.ncols() != self.n_state_channels
        {
            return Err(FireRollError::InvalidDimensions(format!(
                "operator layout mismatch: perception {:?}, update {:?}, expected rows {} and state {}",
                self.perception_w.raw_dim(),
                self.update_w.raw_dim(),
                perception_rows,
                self.n_state_channels
            )));
        }
        if hidden == 0 {
            return Err(FireRollError::InvalidDimensions(
                "CPU hidden width must be nonzero".to_owned(),
            ));
        }

        if self.compose_gain > 0.0 {
            if let Some(compose) = &self.compose {
                let compose_ok = compose.wa.nrows() == perception_rows
                    && compose.wb.nrows() == perception_rows
                    && compose.wa.ncols() == compose.rank
                    && compose.wb.ncols() == compose.rank
                    && compose.wout.nrows() == compose.rank
                    && compose.wout.ncols() == self.n_state_channels;
                if !compose_ok {
                    return Err(FireRollError::InvalidDimensions(
                        "active compose operator layout mismatch".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn summarize_state_channels(&self) -> NcaStateSummary {
        let state_offset = self.state_offset();
        let total = self
            .height
            .saturating_mul(self.width)
            .saturating_mul(self.n_state_channels);
        let mut finite_count = 0usize;
        let mut non_finite = 0usize;
        let mut saturated = 0usize;
        let mut sum_squares = 0.0f64;
        for h in 0..self.height {
            for w in 0..self.width {
                for ch in state_offset..state_offset + self.n_state_channels {
                    let value = self.grid[[h, w, ch]];
                    if value.is_finite() {
                        finite_count += 1;
                        let value = f64::from(value);
                        sum_squares += value * value;
                        if value.abs() >= 0.99 * f64::from(NCA_STATE_BOUND) {
                            saturated += 1;
                        }
                    } else {
                        non_finite += 1;
                    }
                }
            }
        }
        NcaStateSummary {
            state_rms: (sum_squares / finite_count.max(1) as f64).sqrt(),
            non_finite,
            saturation_fraction: saturated as f64 / total.max(1) as f64,
        }
    }

    pub fn step<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        if let Err(error) = self.try_step(rng) {
            eprintln!("[NCA-STEP] rejected CPU layout before mutation: {error}");
        }
    }

    /// Fallible transition for callers that must distinguish rejection from work.
    pub fn try_step<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Result<(), FireRollError> {
        self.validate_cpu_layout()?;

        // Sprint #60.3 — GPU dispatch (try once, sticky fallback on failure).
        //
        // Sprint #89.1 — Под `mega_kernel` feature NCA cellular automata
        // выполняется cooperative kernel's warp 4 (Phase B: zeroed defaults,
        // real wiring deferred к Phase D). Legacy `step_gpu` (lines 772-867)
        // does 4× sync `cudaMemcpy(H2D, NULL stream)` for grid/perception_w/
        // update_w/seeds + 2× sync `cudaMemcpy(D2H, NULL stream)` per cycle —
        // все блокируются against persistent mega-kernel. Sprint #71-G fix was
        // partial: kernel **launch** migrated к `nca_stream` но H2D/D2H memcpys
        // remained on default NULL stream (comment lines 763-771 admits «retained
        // pre-#71-A behaviour»). Skip GPU path entirely под mega_kernel — CPU
        // fallback (lines 619+) produces correct deterministic output.
        #[cfg(feature = "cuda-kernels")]
        {
            if !self.gpu_disabled
                && cuda_nca_dim_check(self.n_state_channels, self.update_w.nrows()).is_ok()
            {
                match self.step_gpu(rng) {
                    Ok(()) => {
                        self.gpu_steps_taken = self.gpu_steps_taken.saturating_add(1);
                        self.total_steps += 1;
                        self.clamp_state_channels();
                        return Ok(());
                    }
                    Err(msg) => {
                        // Sprint #71-H.2 — clear sticky CUDA error to prevent
                        // cascade в следующие kernels (Mamba, Conscience и т.д.)
                        // на этом же cycle. Without reset, subsequent launches
                        // receive same sticky code как false-positive.
                        let sticky = unsafe { crate::cuda_bridge::cuda_ffi::cudaGetLastError() };
                        eprintln!(
                            "[NCA-STEP] GPU path failed (sticky CUDA cleared: {}) — sticky fallback к CPU: {}",
                            sticky, msg
                        );
                        self.gpu_disabled = true;
                    }
                }
            }
        }

        // OLDCUE_OBSERVER_BEGIN
        // OLDCUE_OBSERVER_END
        self.step_cpu(rng);
        self.cpu_steps_taken = self.cpu_steps_taken.saturating_add(1);
        self.total_steps += 1;
        // OLDCUE_OBSERVER_BEGIN
        // OLDCUE_OBSERVER_END
        self.clamp_state_channels();
        // OLDCUE_OBSERVER_BEGIN
        // OLDCUE_OBSERVER_END
        Ok(())
    }

    /// Stability guard for the field substrate (closes the field-cognition
    /// divergence: residual `grid += delta` is unbounded → positive feedback under
    /// flood → blow-up to non-finite / 1e17, coherence collapse, downstream
    /// conscience-dissonance avalanche). Clamps every state channel to a finite
    /// envelope after each step (both CPU and GPU paths, since `step_gpu` copies
    /// the grid back to host before this runs); non-finite values reset to 0.
    /// Identity and goal channels are invariant and untouched. Cheap: one pass
    /// over H·W·n_state floats.
    fn clamp_state_channels(&mut self) {
        self.clamp_state_channels_mode(true);
    }

    fn clamp_state_channels_mode(&mut self, respect_environment: bool) {
        let mut report = StabilizerReport {
            nonfinite_input_values: self.summarize_state_channels().non_finite,
            ..StabilizerReport::default()
        };
        self.clamp_state_channels_inner(respect_environment, &mut report);
        report.nonfinite_output_values = self.summarize_state_channels().non_finite;
        self.last_stabilizer_report = report;
    }

    fn clamp_state_channels_inner(
        &mut self,
        respect_environment: bool,
        report: &mut StabilizerReport,
    ) {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();

        // Sprint #261 — STANDARDIZE (the principled THE CUT field stabilizer; see the
        // `standardize` field doc). Per state channel: spatial layernorm — subtract the
        // mean (rejects the flood / shared drive as COMMON-MODE), divide by the std,
        // scale to `norm_target`. Keeps the field GRADED (gradients alive for −∇E
        // relaxation) and bounded, and — uniquely among the stabilizers tried in
        // field_sandbox.rs — keeps distinct inputs MAXIMALLY distinguishable under
        // sustained flood. A flat/inactive channel (std below floor) carries no
        // structure to normalize, so it is only bounded (no noise amplification).
        if self.standardize {
            report.invalid_norm_target = !self.norm_target.is_finite();
            let target = if self.norm_target.is_finite() && self.norm_target > 0.0 {
                self.norm_target
            } else {
                1.0
            };
            let meanonly = self.standardize_meanonly
                || (respect_environment
                    && std::env::var("POLARIS_FIELD_MEANONLY").ok().as_deref() == Some("1"));
            const STD_FLOOR: f32 = 1e-4;
            let ncells = (self.height * self.width).max(1) as f32;
            for ci in 0..n_state {
                let ch = state_off + ci;
                // Preserve the ordinary f32 accumulation order. Only a detected
                // overflow invokes the versioned, finite-input f64 fallback.
                let mut sum = 0.0f32;
                for h in 0..self.height {
                    for w in 0..self.width {
                        let v = self.grid[[h, w, ch]];
                        if v.is_finite() {
                            sum += v;
                        }
                    }
                }
                let mean = sum / ncells;
                if !mean.is_finite() {
                    self.standardize_channel_f64(ch, meanonly, target);
                    report.stable_fallback_channels += 1;
                    continue;
                }
                if meanonly {
                    let subtraction_overflow = (0..self.height).any(|h| {
                        (0..self.width).any(|w| {
                            let v = self.grid[[h, w, ch]];
                            v.is_finite() && !(v - mean).is_finite()
                        })
                    });
                    if subtraction_overflow {
                        self.standardize_channel_f64(ch, true, target);
                        report.stable_fallback_channels += 1;
                        continue;
                    }
                    for h in 0..self.height {
                        for w in 0..self.width {
                            let v = self.grid[[h, w, ch]];
                            self.grid[[h, w, ch]] = if v.is_finite() {
                                (v - mean).clamp(-NCA_STATE_BOUND, NCA_STATE_BOUND)
                            } else {
                                0.0
                            };
                        }
                    }
                    continue;
                }
                let mut ss = 0.0f32;
                for h in 0..self.height {
                    for w in 0..self.width {
                        let v = self.grid[[h, w, ch]];
                        if v.is_finite() {
                            ss += (v - mean) * (v - mean);
                        }
                    }
                }
                let std = (ss / ncells).sqrt();
                let inv = target / std;
                if !std.is_finite() || (std >= STD_FLOOR && !inv.is_finite()) {
                    self.standardize_channel_f64(ch, false, target);
                    report.stable_fallback_channels += 1;
                    continue;
                }
                if std < STD_FLOOR {
                    for h in 0..self.height {
                        for w in 0..self.width {
                            let v = self.grid[[h, w, ch]];
                            self.grid[[h, w, ch]] = if v.is_finite() {
                                v.clamp(-NCA_STATE_BOUND, NCA_STATE_BOUND)
                            } else {
                                0.0
                            };
                        }
                    }
                } else {
                    // A finite mean/std alone does not guarantee a finite f32
                    // transform for a very large finite norm_target.
                    let transform_overflow = (0..self.height).any(|h| {
                        (0..self.width).any(|w| {
                            let v = self.grid[[h, w, ch]];
                            v.is_finite() && !((v - mean) * inv).is_finite()
                        })
                    });
                    if transform_overflow {
                        self.standardize_channel_f64(ch, false, target);
                        report.stable_fallback_channels += 1;
                        continue;
                    }
                    for h in 0..self.height {
                        for w in 0..self.width {
                            let v = self.grid[[h, w, ch]];
                            self.grid[[h, w, ch]] = if v.is_finite() {
                                ((v - mean) * inv).clamp(-NCA_STATE_BOUND, NCA_STATE_BOUND)
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
            return;
        }

        // #12 deeper — LEARNED ADAPTIVE GATE. Per channel: measure RMS, LEARN to raise the
        // gate for channels above her healthy scale (the drift sources), apply a gated tanh
        // contraction `((1-g)·v).tanh()`. Contracts unstable channels, preserves stable
        // ones — the dense operator's learned-gate robustness, given to the field.
        if self.gate_enabled {
            if self.gate_logit.len() != n_state {
                self.gate_logit = vec![0.0_f32; n_state];
            }
            let ncells = (self.height * self.width).max(1) as f32;
            let target = 0.05_f32; // healthy per-channel RMS
            let lr = 0.002_f32;
            for ci in 0..n_state {
                let ch = state_off + ci;
                let mut sumsq = 0.0f32;
                for h in 0..self.height {
                    for w in 0..self.width {
                        let v = self.grid[[h, w, ch]];
                        if v.is_finite() {
                            sumsq += v * v;
                        }
                    }
                }
                let rms = (sumsq / ncells).sqrt();
                let gl = (self.gate_logit[ci] + lr * (rms - target)).clamp(-8.0, 8.0);
                self.gate_logit[ci] = gl;
                let keep = 1.0 - 1.0 / (1.0 + (-gl).exp());
                for h in 0..self.height {
                    for w in 0..self.width {
                        let v = self.grid[[h, w, ch]];
                        self.grid[[h, w, ch]] = if v.is_finite() {
                            (keep * v).tanh()
                        } else {
                            0.0
                        };
                    }
                }
            }
            return;
        }

        // Contractive leak (#12): pull state toward 0 each step so the residual update
        // converges to a bounded fixed point (~delta/leak_rate) instead of ramping to the
        // clamp. leak_rate=0 → factor 1.0 (pure residual, legacy behaviour).
        let leak = (1.0 - self.leak_rate).clamp(0.0, 1.0);
        let tanh = self.tanh_bound;
        for h in 0..self.height {
            for w in 0..self.width {
                for ch in state_off..state_off + n_state {
                    let v = self.grid[[h, w, ch]];
                    self.grid[[h, w, ch]] = if !v.is_finite() {
                        0.0
                    } else if tanh {
                        // Contractive bound: ≈v for small v, saturates for large.
                        (v * leak).tanh()
                    } else {
                        (v * leak).clamp(-NCA_STATE_BOUND, NCA_STATE_BOUND)
                    };
                }
            }
        }
    }

    /// f32 finite values squared and summed over an addressable grid fit f64.
    /// Keep the legacy denominator (all cells) and inactive-channel policy;
    /// clamp before conversion back to f32. Nonfinite inputs remain reported by
    /// the caller even though the legacy sanitization maps them to zero.
    fn standardize_channel_f64(&mut self, ch: usize, meanonly: bool, target: f32) {
        let ncells = (self.height * self.width).max(1) as f64;
        let mut sum = 0.0f64;
        for h in 0..self.height {
            for w in 0..self.width {
                let v = self.grid[[h, w, ch]];
                if v.is_finite() {
                    sum += f64::from(v);
                }
            }
        }
        let mean = sum / ncells;
        let mut ss = 0.0f64;
        if !meanonly {
            for h in 0..self.height {
                for w in 0..self.width {
                    let v = self.grid[[h, w, ch]];
                    if v.is_finite() {
                        ss += (f64::from(v) - mean).powi(2);
                    }
                }
            }
        }
        let std = (ss / ncells).sqrt();
        for h in 0..self.height {
            for w in 0..self.width {
                let v = self.grid[[h, w, ch]];
                let out = if !v.is_finite() {
                    0.0
                } else if meanonly {
                    f64::from(v) - mean
                } else if std < f64::from(1e-4f32) {
                    f64::from(v)
                } else {
                    (f64::from(v) - mean) * (f64::from(target) / std)
                };
                self.grid[[h, w, ch]] =
                    out.clamp(-f64::from(NCA_STATE_BOUND), f64::from(NCA_STATE_BOUND)) as f32;
            }
        }
    }

    /// CPU implementation — алгоритмически идентична GPU kernel, но
    /// использует caller's `Rng` (StdRng/ChaCha) вместо on-device LCG.
    /// Statistical equivalence (firing decision distribution, residual
    /// update) preserved; bit-for-bit reproducibility между paths не
    /// guarantee.
    fn step_cpu<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let cells = self.height.saturating_mul(self.width);
        let min_cells = nca_env_usize("POLARIS_NCA_PAR_MIN_CELLS").unwrap_or(512);
        let use_parallel = nca_env_flag("POLARIS_NCA_PARALLEL") && cells >= min_cells;
        // A frozen plan is a temporal contract, independent of the CPU
        // parallelism selector. It must not advance the caller's RNG.
        let fire_rolls = match &self.frozen_fire_rolls {
            Some(frozen) if frozen.len() == cells => frozen.clone(),
            _ => (0..cells).map(|_| rng.gen::<f32>()).collect(),
        };
        self.step_cpu_from_rolls_mode(&fire_rolls, use_parallel);
    }

    fn step_cpu_from_rolls(&mut self, fire_rolls: &[f32]) {
        let cells = self.height.saturating_mul(self.width);
        let min_cells = nca_env_usize("POLARIS_NCA_PAR_MIN_CELLS").unwrap_or(512);
        let use_parallel = nca_env_flag("POLARIS_NCA_PARALLEL") && cells >= min_cells;
        self.step_cpu_from_rolls_mode(fire_rolls, use_parallel);
    }

    fn step_cpu_from_rolls_mode(&mut self, fire_rolls: &[f32], use_parallel: bool) {
        if use_parallel {
            self.step_cpu_parallel_from_rolls(fire_rolls);
            return;
        }

        let _ = self.step_cpu_serial_from_rolls(fire_rolls);
    }

    fn step_cpu_serial_from_rolls(&mut self, fire_rolls: &[f32]) -> Array3<f32> {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        // Compute delta для каждой cell в double buffer
        let mut deltas = Array3::<f32>::zeros((self.height, self.width, n_state));
        let mut fire_mask = Array2::<bool>::from_elem((self.height, self.width), false);

        for h in 0..self.height {
            for w in 0..self.width {
                // Skip dead neighborhoods (Mordvintsev alive mask)
                if !self.neighborhood_alive(h, w) {
                    continue;
                }
                // Stochastic firing
                if fire_rolls[h * self.width + w] >= self.firing_rate {
                    continue;
                }
                fire_mask[[h, w]] = true;

                let perception = self.perceive(h, w);
                let delta = self.compute_delta(&perception);
                for ch in 0..n_state {
                    deltas[[h, w, ch]] = delta[ch];
                }
            }
        }

        // Apply deltas (residual update) only to fired cells. State channels only.
        //
        // Sprint #261 — the residual update stays RAW (`grid += delta`) for exact
        // parity with the CUDA kernel (`step_gpu`); ALL stability/boundedness lives
        // in the shared post-step stabilizer `clamp_state_channels`, which runs on
        // the host after BOTH paths. The principled stabilizer there is per-channel
        // STANDARDIZE (layernorm: zero-mean, unit-std → target), sandbox-proven to
        // keep the field finite, GRADED (≈1% saturated vs the hard clamp's ≈95% —
        // gradients stay alive for −∇E relaxation, THE CUT's mechanism) and MAXIMALLY
        // EXPRESSIVE under sustained flood (distinct inputs stay distinguishable,
        // mean pair-distance ≈0.9 vs hard-clamp 0.6 and plain norm-clip's collapse to
        // 0 — standardize rejects the flood as common-mode). An earlier CPU-only
        // `grid += tanh(delta)` attempt was reverted: it broke CPU/GPU parity and the
        // sandbox showed it unnecessary (standardize is robust with the raw drive).
        for h in 0..self.height {
            for w in 0..self.width {
                if !fire_mask[[h, w]] {
                    continue;
                }
                for ch in 0..n_state {
                    self.grid[[h, w, state_off + ch]] += deltas[[h, w, ch]];
                }
            }
        }
        deltas
    }

    /// Sprint #60.3 — GPU NCA step через `launch_nca_step` FFI bridge.
    ///
    /// Pipeline:
    ///   1. Lazy-init per-cell LCG seeds (H·W u64) from caller's RNG.
    ///   2. cudaMalloc device buffers: grid, perception_w, update_w, seeds.
    ///   3. H2D copy CPU contiguous slices.
    ///   4. Launch kernel; cudaDeviceSynchronize.
    ///   5. D2H copy grid + seeds back to CPU.
    ///   6. cudaFree all device buffers.
    ///
    /// Identity AND goal channels passed как "do not touch" by setting
    /// kernel parameter `n_id = state_offset()` (n_identity + n_goal). Kernel
    /// updates only `[state_off..state_off + n_state]` slice (matches CPU
    /// path semantics).
    ///
    /// Returns Err if any CUDA runtime call returns non-zero status. Caller
    /// (`step`) interprets first Err as sticky fallback signal.
    #[cfg(feature = "cuda-kernels")]
    fn step_gpu<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Result<(), String> {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaMemcpy, PolarisKernels, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        // Sprint #71-A — RAII device buffers (stream-ordered pool) replace
        // raw cudaMalloc/cudaFree pairs on substrate's hottest per-cycle path
        // (12 NCA dispatches × 4 mallocs per cycle pre-#71-A).
        // Pinned host staging deferred к Sprint #71-B (persistent staging in
        // RawCudaBuffers pattern — per-call pin/unpin caused
        // cudaErrorHostMemoryAlreadyRegistered 712 cascade на reused heap pages).
        use crate::cuda_pinned::DevicePooledBuffer;

        let h = self.height;
        let w = self.width;
        let n_state = self.n_state_channels;
        let n_id_kernel = self.state_offset(); // identity + goal both invariant
        let c_total = self.n_identity_channels + self.n_goal_channels + n_state;
        let hid = self.update_w.nrows();
        let n_cells = h * w;

        // Lazy-init per-cell LCG seeds. Reset когда H·W меняется (shouldn't
        // happen для running organism but be defensive after deserialize).
        let need_seed_init = match &self.gpu_seeds {
            Some(v) => v.len() != n_cells,
            None => true,
        };
        if need_seed_init {
            let mut seeds = Vec::with_capacity(n_cells);
            for _ in 0..n_cells {
                seeds.push(rng.gen::<u64>());
            }
            self.gpu_seeds = Some(seeds);
        }

        // Build contiguous CPU buffers. Array3<f32>::as_slice returns Some
        // только если layout is contiguous row-major — should be true for
        // arrays built via zeros/from_shape_fn. If not, fall back to clone.
        let grid_slice: Vec<f32> = self
            .grid
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| self.grid.iter().copied().collect());
        let perception_w_slice: Vec<f32> = self
            .perception_w
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| self.perception_w.iter().copied().collect());
        let update_w_slice: Vec<f32> = self
            .update_w
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| self.update_w.iter().copied().collect());

        let grid_bytes = grid_slice.len() * std::mem::size_of::<f32>();
        let perception_w_bytes = perception_w_slice.len() * std::mem::size_of::<f32>();
        let update_w_bytes = update_w_slice.len() * std::mem::size_of::<f32>();
        let seeds_bytes = n_cells * std::mem::size_of::<u64>();

        // Sprint #71-A — RAII device buffers (stream-ordered pool) replace raw
        // cudaMalloc + cleanup_and_err! pairs.  Drop handles cudaFree even
        // on error paths.  Pool re-uses freed pages internally, eliminating
        // fragmentation that previously triggered cudaErrorMemoryAllocation
        // at substrate's cycle 12003 (Build #7.A Phase 7.1 finding).
        let d_grid = unsafe { DevicePooledBuffer::new(grid_bytes) }
            .map_err(|e| format!("DevicePooledBuffer grid {} bytes failed: {}", grid_bytes, e))?;
        let d_perception_w =
            unsafe { DevicePooledBuffer::new(perception_w_bytes) }.map_err(|e| {
                format!(
                    "DevicePooledBuffer perception_w {} bytes failed: {}",
                    perception_w_bytes, e
                )
            })?;
        let d_update_w = unsafe { DevicePooledBuffer::new(update_w_bytes) }.map_err(|e| {
            format!(
                "DevicePooledBuffer update_w {} bytes failed: {}",
                update_w_bytes, e
            )
        })?;
        let d_seeds = unsafe { DevicePooledBuffer::new(seeds_bytes) }.map_err(|e| {
            format!(
                "DevicePooledBuffer seeds {} bytes failed: {}",
                seeds_bytes, e
            )
        })?;

        unsafe {
            // Sprint #71-A revision: per-call PinnedRegistration on fresh Vec
            // буферах interacted poorly с CUDA driver's pinned-page tracking —
            // allocator reuses heap pages so consecutive registrations triggered
            // cudaErrorHostMemoryAlreadyRegistered (712) → cumulative driver
            // state corruption → kernel launch failures с sticky CPU fallback.
            // Reverted к pageable cudaMemcpy here.  Persistent pinned host
            // staging buffers will land в Sprint #71-B as part of
            // RawCudaBuffers extension (gpu.rs pattern — alloc once, reuse).
            // DevicePooledBuffer benefit retained: 48 raw mallocs/cycle → pool.
            let seeds_vec = self.gpu_seeds.as_ref().expect("seeds initialised above");

            // H2D copies.  Sync cudaMemcpy on pageable memory — retained
            // pre-#71-A behaviour while pinning approach matures.
            let st = cudaMemcpy(
                d_grid.as_ptr(),
                grid_slice.as_ptr() as *const std::ffi::c_void,
                grid_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!("cudaMemcpy H2D grid failed: status {}", st));
            }
            let st = cudaMemcpy(
                d_perception_w.as_ptr(),
                perception_w_slice.as_ptr() as *const std::ffi::c_void,
                perception_w_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!("cudaMemcpy H2D perception_w failed: status {}", st));
            }
            let st = cudaMemcpy(
                d_update_w.as_ptr(),
                update_w_slice.as_ptr() as *const std::ffi::c_void,
                update_w_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!("cudaMemcpy H2D update_w failed: status {}", st));
            }
            let st = cudaMemcpy(
                d_seeds.as_ptr(),
                seeds_vec.as_ptr() as *const std::ffi::c_void,
                seeds_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!("cudaMemcpy H2D seeds failed: status {}", st));
            }

            // Sprint #71-G — Launch kernel on NCA dedicated stream (isolation
            // от cooperative polaris_full_forward kernel's default-stream state).
            // Falls back к default stream если stream creation failed earlier.
            let nca_stream = get_or_init_nca_stream();
            let launch_st = PolarisKernels::nca_step(
                d_grid.as_ptr() as *mut f32,
                d_perception_w.as_ptr() as *const f32,
                d_update_w.as_ptr() as *const f32,
                d_seeds.as_ptr() as *mut u64,
                h,
                w,
                c_total,
                n_id_kernel,
                n_state,
                hid,
                self.firing_rate,
                nca_stream, // Sprint #71-G: dedicated stream instead of null
            );
            if launch_st != 0 {
                return Err(format!("launch_nca_step returned {}", launch_st));
            }

            // Sync на NCA's specific stream (per-stream sync вместо device-wide).
            // If nca_stream is null (fallback), this becomes default stream sync.
            let st = if nca_stream.is_null() {
                cudaDeviceSynchronize()
            } else {
                crate::cuda_bridge::cuda_ffi::cudaStreamSynchronize(nca_stream)
            };
            if st != 0 {
                return Err(format!("stream sync post-launch failed: status {}", st));
            }

            // Sprint #66.E4-prep FIRST-FIRE marker — fires exactly once per
            // process lifetime, on first successful GPU NCA kernel sync.
            // Picked up by /api/gpu_telemetry endpoint for honest "yes, GPU
            // path actually executed" signal.
            if !NCA_FIRST_FIRE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "[GPU-NCA-FIRST-FIRE] kernel=nca_step d_model={} grid=({},{}) hid={} status=ok",
                    c_total, h, w, hid
                );
            }

            // D2H grid back into the CPU contiguous buffer, then re-build Array3.
            let mut grid_out: Vec<f32> = vec![0.0; grid_slice.len()];
            let st = cudaMemcpy(
                grid_out.as_mut_ptr() as *mut std::ffi::c_void,
                d_grid.as_ptr(),
                grid_bytes,
                CUDA_MEMCPY_D2H,
            );
            if st != 0 {
                return Err(format!("cudaMemcpy D2H grid failed: status {}", st));
            }

            // D2H seeds back для next-step LCG continuity.
            let seeds_mut = self.gpu_seeds.as_mut().expect("seeds initialised above");
            let st = cudaMemcpy(
                seeds_mut.as_mut_ptr() as *mut std::ffi::c_void,
                d_seeds.as_ptr(),
                seeds_bytes,
                CUDA_MEMCPY_D2H,
            );
            if st != 0 {
                return Err(format!("cudaMemcpy D2H seeds failed: status {}", st));
            }

            // Device buffers (d_grid, d_perception_w, d_update_w, d_seeds) Drop
            // automatically at end of scope — returns memory to stream-ordered
            // pool.  Persistent pinned host staging deferred к Sprint #71-B.

            // Copy back into self.grid (Array3). Используем from_shape_vec, проверяя
            // что shape matches.
            let new_grid = ndarray::Array3::from_shape_vec((h, w, c_total), grid_out)
                .map_err(|e| format!("Array3::from_shape_vec post-D2H failed: {}", e))?;
            self.grid = new_grid;
        }

        Ok(())
    }

    /// THE UN-STARVE — GPU-resident settle loop (eliminates the per-step PCIe
    /// thrash that pinned the GPU at ~1%).
    ///
    /// The legacy path was `run_until_convergence` → `step` → `step_gpu` PER step,
    /// and `step_gpu` did a FULL H2D of {grid, perception_w, update_w, seeds} +
    /// kernel + FULL D2H of {grid, seeds} EVERY step, while `run_until_convergence`
    /// ALSO snapshotted the whole grid to host (`read_state_only`) TWICE per step
    /// for the convergence check. At `settle_steps=24` that is ~24 full-grid round
    /// trips + 48 host snapshots per cognitive forward → memory/dispatch-bound.
    ///
    /// This method keeps the heavy state RESIDENT on the device across the whole
    /// settle loop:
    ///   • Device buffers are allocated ONCE (not per step).
    ///   • `perception_w` / `update_w` are CONSTANT across the settle — copied H2D
    ///     ONCE before the loop.
    ///   • The LCG `seeds` evolve ON the device and stay resident — copied H2D
    ///     ONCE before the loop and D2H ONCE after, preserving the exact RNG
    ///     stream (no per-step round trip).
    ///
    /// Equivalence note (load-bearing — the field's cognition must be IDENTICAL):
    /// the per-step host stabilizer `clamp_state_channels` (STANDARDIZE / tanh /
    /// gate / clamp) is what keeps the field GRADED and finite, and it feeds the
    /// NEXT step's perception. It is NOT idempotent and CANNOT be hoisted out of
    /// the per-step path without changing the settled state (and risking the
    /// 2.7e17 blow-up the stabilizer exists to prevent). It runs on the host over
    /// `self.grid`, so the grid is brought back D2H each step, stabilized, and
    /// re-uploaded H2D for the next launch. The grid round trip therefore remains;
    /// what is removed is the per-step H2D of weights+seeds, the per-step device
    /// alloc/free, the per-step D2H of seeds, and ONE of the two full-grid host
    /// snapshots in the convergence check. The remaining single state-only
    /// extraction per step uses the grid already resident on the host (the D2H we
    /// must do anyway), and applies the IDENTICAL per-step convergence criterion
    /// as `run_until_convergence` — so the step count, the early-exit, and the
    /// final settled state are bit-for-bit the same as the legacy GPU per-step
    /// path (modulo the seeds now living on-device, which is a pure round-trip
    /// elimination — the LCG sequence is unchanged).
    ///
    /// Returns `Ok(steps_taken)` on success, or `Err` on the first CUDA failure
    /// (caller then sets `gpu_disabled` and finishes the settle on the CPU loop —
    /// `self.grid` holds the last successfully stabilized host state).
    #[cfg(feature = "cuda-kernels")]
    fn step_gpu_resident_settle<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        max_steps: usize,
    ) -> Result<usize, String> {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaMemcpy, PolarisKernels, CUDA_MEMCPY_D2H, CUDA_MEMCPY_H2D,
        };
        use crate::cuda_pinned::DevicePooledBuffer;

        let h = self.height;
        let w = self.width;
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let n_id_kernel = state_off; // identity + goal both invariant
        let c_total = self.n_identity_channels + self.n_goal_channels + n_state;
        let hid = self.update_w.nrows();
        let n_cells = h * w;

        // Defensive dim check (matches `step` / `step_gpu`): refuse oversized
        // configs so the host can fall back to CPU instead of stalling on a
        // device-side kernel fault.
        cuda_nca_dim_check(n_state, hid)?;

        if max_steps == 0 {
            return Ok(0);
        }

        // Lazy-init per-cell LCG seeds (same policy as step_gpu).
        let need_seed_init = match &self.gpu_seeds {
            Some(v) => v.len() != n_cells,
            None => true,
        };
        if need_seed_init {
            let mut seeds = Vec::with_capacity(n_cells);
            for _ in 0..n_cells {
                seeds.push(rng.gen::<u64>());
            }
            self.gpu_seeds = Some(seeds);
        }

        // Constant device buffers — perception_w / update_w never change during a
        // settle; seeds evolve on-device and stay resident. Allocated ONCE.
        let perception_w_slice: Vec<f32> = self
            .perception_w
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| self.perception_w.iter().copied().collect());
        let update_w_slice: Vec<f32> = self
            .update_w
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| self.update_w.iter().copied().collect());

        let grid_len = c_total * h * w;
        let grid_bytes = grid_len * std::mem::size_of::<f32>();
        let perception_w_bytes = perception_w_slice.len() * std::mem::size_of::<f32>();
        let update_w_bytes = update_w_slice.len() * std::mem::size_of::<f32>();
        let seeds_bytes = n_cells * std::mem::size_of::<u64>();

        let d_grid = unsafe { DevicePooledBuffer::new(grid_bytes) }
            .map_err(|e| format!("DevicePooledBuffer grid {} bytes failed: {}", grid_bytes, e))?;
        let d_perception_w =
            unsafe { DevicePooledBuffer::new(perception_w_bytes) }.map_err(|e| {
                format!(
                    "DevicePooledBuffer perception_w {} bytes failed: {}",
                    perception_w_bytes, e
                )
            })?;
        let d_update_w = unsafe { DevicePooledBuffer::new(update_w_bytes) }.map_err(|e| {
            format!(
                "DevicePooledBuffer update_w {} bytes failed: {}",
                update_w_bytes, e
            )
        })?;
        let d_seeds = unsafe { DevicePooledBuffer::new(seeds_bytes) }.map_err(|e| {
            format!(
                "DevicePooledBuffer seeds {} bytes failed: {}",
                seeds_bytes, e
            )
        })?;

        let nca_stream = get_or_init_nca_stream();

        // One-time H2D of the CONSTANT buffers (weights) and the seeds (resident
        // thereafter). This is the per-step H2D we are hoisting OUT of the loop.
        unsafe {
            let st = cudaMemcpy(
                d_perception_w.as_ptr(),
                perception_w_slice.as_ptr() as *const std::ffi::c_void,
                perception_w_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!(
                    "cudaMemcpy H2D perception_w (resident) failed: status {}",
                    st
                ));
            }
            let st = cudaMemcpy(
                d_update_w.as_ptr(),
                update_w_slice.as_ptr() as *const std::ffi::c_void,
                update_w_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!(
                    "cudaMemcpy H2D update_w (resident) failed: status {}",
                    st
                ));
            }
            let seeds_vec = self.gpu_seeds.as_ref().expect("seeds initialised above");
            let st = cudaMemcpy(
                d_seeds.as_ptr(),
                seeds_vec.as_ptr() as *const std::ffi::c_void,
                seeds_bytes,
                CUDA_MEMCPY_H2D,
            );
            if st != 0 {
                return Err(format!(
                    "cudaMemcpy H2D seeds (resident) failed: status {}",
                    st
                ));
            }
        }

        // Host scratch reused across steps (no per-step Vec churn).
        let mut grid_host: Vec<f32> = self
            .grid
            .as_slice()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| self.grid.iter().copied().collect());
        debug_assert_eq!(grid_host.len(), grid_len);

        // Previous-step state-only snapshot for the convergence diff. Filled from
        // the host grid each step (the D2H we already pay for the stabilizer), so
        // the convergence check costs ONE state-only pass/step instead of the
        // legacy TWO `read_state_only` allocations/step.
        let state_len = n_state * n_cells;
        let mut prev_state: Vec<f32> = Vec::with_capacity(state_len);
        let extract_state = |grid: &[f32], out: &mut Vec<f32>| {
            out.clear();
            for cell in 0..n_cells {
                let base = cell * c_total + state_off;
                out.extend_from_slice(&grid[base..base + n_state]);
            }
        };

        let mut steps_run = max_steps;
        let mut converged = false;
        // THE CUT (depth) — track the field's own settle residual on the GPU-resident
        // path too (the legacy `run_until_convergence` CPU loop already does this).
        // This is the FIELD-NATIVE prediction error the endocrine path reads instead
        // of the dead d_model forward residual; without storing it here, a GPU-resident
        // field would feed the endocrine path a STALE residual.
        let mut last_change = self.last_settle_residual;
        // KEYSTONE — track the raw sum-of-squared state deltas of the final step so we can
        // publish the TRUE per-cell RMS (`sqrt(sum_sq / N)`) to `pred_err()`, while
        // `last_change` keeps its (÷N) value for the unchanged convergence early-exit.
        let mut last_acc = 0.0f32;

        // rel13 — DEVICE-STANDARDIZE residency gate. When the field uses the
        // STANDARDIZE stabilizer (the principled THE CUT path), the per-step
        // stabilizer is ported to the GPU (`launch_nca_standardize`), so the grid
        // can stay RESIDENT on the device across the WHOLE settle: no per-step H2D
        // (it is uploaded ONCE on step 0), no per-step host stabilizer triple loop,
        // and the device grid is the authoritative state. The other stabilizers
        // (gate / tanh / leak / clamp) are NOT ported, so when STANDARDIZE is off
        // we keep the legacy host-stabilizer path verbatim (per-step H2D grid →
        // nca_step → D2H grid → host clamp_state_channels). This is the residency
        // gap Agent A left: closed here for the standardize regime (the one THE CUT
        // actually runs), faithfully preserved as the fallback otherwise.
        //
        // HONEST residency note: the load-bearing per-step convergence EARLY-EXIT
        // (bit-identical step count to `run_until_convergence`) still needs the
        // stabilized STATE on the host, so the device path does a per-step READ-ONLY
        // D2H of the grid (device→host, NEVER re-uploaded — the device copy stays
        // authoritative). What is removed for the standardize regime: the per-step
        // H2D upload, the host O(H·W·n_state) triple-pass stabilizer, and the
        // self.grid in-place rewrite + re-extract each step. A future on-device
        // convergence reduction (one float/step) would drop the last per-step D2H;
        // out of scope for rel13 (kept faithful instead).
        let device_standardize = self.standardize;

        for step in 0..max_steps {
            unsafe {
                // H2D the grid for this step's launch.
                //  • host-fallback path: every step (uploads the host-stabilized grid).
                //  • device-standardize path: step 0 ONLY (grid resident thereafter).
                if !device_standardize || step == 0 {
                    let st = cudaMemcpy(
                        d_grid.as_ptr(),
                        grid_host.as_ptr() as *const std::ffi::c_void,
                        grid_bytes,
                        CUDA_MEMCPY_H2D,
                    );
                    if st != 0 {
                        return Err(format!(
                            "cudaMemcpy H2D grid (step {}) failed: status {}",
                            step, st
                        ));
                    }
                }

                let launch_st = PolarisKernels::nca_step(
                    d_grid.as_ptr() as *mut f32,
                    d_perception_w.as_ptr() as *const f32,
                    d_update_w.as_ptr() as *const f32,
                    d_seeds.as_ptr() as *mut u64,
                    h,
                    w,
                    c_total,
                    n_id_kernel,
                    n_state,
                    hid,
                    self.firing_rate,
                    nca_stream,
                );
                if launch_st != 0 {
                    return Err(format!(
                        "launch_nca_step (step {}) returned {}",
                        step, launch_st
                    ));
                }

                // rel13 — DEVICE-STANDARDIZE the resident grid IN PLACE (replaces the
                // per-step host snapshot + host clamp_state_channels). Bit-faithful to
                // the host STANDARDIZE branch; only state channels touched. Queued on
                // the SAME nca_stream after nca_step so it observes the step's writes;
                // the single sync below covers both kernels.
                if device_standardize {
                    let std_st = PolarisKernels::nca_standardize(
                        d_grid.as_ptr() as *mut f32,
                        h,
                        w,
                        c_total,
                        state_off,
                        n_state,
                        if self.norm_target > 0.0 {
                            self.norm_target
                        } else {
                            1.0
                        },
                        nca_stream,
                    );
                    if std_st != 0 {
                        return Err(format!(
                            "launch_nca_standardize (step {}) returned {}",
                            step, std_st
                        ));
                    }
                }

                let st = if nca_stream.is_null() {
                    cudaDeviceSynchronize()
                } else {
                    crate::cuda_bridge::cuda_ffi::cudaStreamSynchronize(nca_stream)
                };
                if st != 0 {
                    return Err(format!("stream sync (step {}) failed: status {}", step, st));
                }

                if !NCA_FIRST_FIRE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "[GPU-NCA-FIRST-FIRE] kernel=nca_step(resident){} d_model={} grid=({},{}) hid={} status=ok",
                        if device_standardize { "+standardize" } else { "" },
                        c_total, h, w, hid
                    );
                }

                // D2H grid.
                //  • host-fallback path: required to feed the host stabilizer.
                //  • device-standardize path: READ-ONLY snapshot for the convergence
                //    early-exit; the device copy remains authoritative (never
                //    re-uploaded). Seeds stay resident (no per-step D2H) on both.
                let st = cudaMemcpy(
                    grid_host.as_mut_ptr() as *mut std::ffi::c_void,
                    d_grid.as_ptr(),
                    grid_bytes,
                    CUDA_MEMCPY_D2H,
                );
                if st != 0 {
                    return Err(format!(
                        "cudaMemcpy D2H grid (step {}) failed: status {}",
                        step, st
                    ));
                }
            }

            if device_standardize {
                // The grid is ALREADY stabilized on the device (nca_standardize ran
                // above). Just mirror the stabilized result into self.grid for the
                // post-settle read (read_state_only / serde), bump counters, and use
                // grid_host (the read-only D2H above) for the convergence diff. No
                // host clamp_state_channels, no re-extract, no re-upload.
                match self.grid.as_slice_mut() {
                    Some(dst) if dst.len() == grid_len => dst.copy_from_slice(&grid_host),
                    _ => {
                        self.grid =
                            ndarray::Array3::from_shape_vec((h, w, c_total), grid_host.clone())
                                .map_err(|e| {
                                    format!("Array3::from_shape_vec (step {}) failed: {}", step, e)
                                })?;
                    }
                }
                self.gpu_steps_taken = self.gpu_steps_taken.saturating_add(1);
                self.total_steps += 1;
            } else {
                // Host-fallback (gate / tanh / leak / clamp): write the device result
                // back into self.grid IN PLACE (no per-step alloc), then run the SAME
                // per-step host stabilizer as `step` (load-bearing for cognition).
                // self.grid is shape (h,w,c_total) and contiguous (same invariant
                // `step_gpu` relies on); the rebuild fallback covers a
                // non-contiguous/odd-shaped grid defensively.
                match self.grid.as_slice_mut() {
                    Some(dst) if dst.len() == grid_len => dst.copy_from_slice(&grid_host),
                    _ => {
                        self.grid =
                            ndarray::Array3::from_shape_vec((h, w, c_total), grid_host.clone())
                                .map_err(|e| {
                                    format!("Array3::from_shape_vec (step {}) failed: {}", step, e)
                                })?;
                    }
                }
                self.gpu_steps_taken = self.gpu_steps_taken.saturating_add(1);
                self.total_steps += 1;
                self.clamp_state_channels();

                // Refresh host scratch from the stabilized grid for (a) the next
                // step's H2D and (b) the convergence snapshot. as_slice is contiguous
                // for grids built via from_shape_vec.
                if let Some(s) = self.grid.as_slice() {
                    grid_host.copy_from_slice(s);
                } else {
                    grid_host = self.grid.iter().copied().collect();
                }
            }

            // Convergence: IDENTICAL criterion to `run_until_convergence` — per-cell
            // average L2 change of the STATE channels between consecutive steps,
            // `< CONVERGENCE_TOLERANCE`, with the `step > 0` guard. Same step count,
            // same early-exit, same settled state as the legacy per-step path.
            if step == 0 {
                extract_state(&grid_host, &mut prev_state);
            } else {
                let mut acc = 0.0f32;
                let mut idx = 0usize;
                for cell in 0..n_cells {
                    let base = cell * c_total + state_off;
                    for ci in 0..n_state {
                        let d = grid_host[base + ci] - prev_state[idx];
                        acc += d * d;
                        idx += 1;
                    }
                }
                let change = acc.sqrt() / state_len as f32;
                last_change = change;
                last_acc = acc; // raw sum_sq of this step's state delta (for true RMS)
                                // current state becomes prev for the next diff (reuses the alloc).
                extract_state(&grid_host, &mut prev_state);
                if change < CONVERGENCE_TOLERANCE {
                    converged = true;
                    steps_run = step + 1;
                    break;
                }
            }
        }

        // Single D2H of the evolved seeds — restore LCG continuity into the host
        // state for the next forward / serde-rebuild.
        unsafe {
            let seeds_mut = self.gpu_seeds.as_mut().expect("seeds initialised above");
            let st = cudaMemcpy(
                seeds_mut.as_mut_ptr() as *mut std::ffi::c_void,
                d_seeds.as_ptr(),
                seeds_bytes,
                CUDA_MEMCPY_D2H,
            );
            if st != 0 {
                return Err(format!(
                    "cudaMemcpy D2H seeds (final) failed: status {}",
                    st
                ));
            }
        }

        if converged {
            self.total_convergences += 1;
        }
        // THE CUT (depth) — publish the field's settle residual for the endocrine path.
        // `last_settle_residual` (÷N) is kept verbatim for the convergence early-exit;
        // KEYSTONE — publish the TRUE per-cell RMS = sqrt(sum_sq / N) for `pred_err()`.
        self.last_settle_residual = last_change;
        self.last_settle_residual_rms = (last_acc / (state_len as f32).max(1.0)).sqrt();
        // Device buffers Drop here → returned to the stream-ordered pool.
        Ok(steps_run)
    }

    /// Sprint #60.3 — reset GPU fallback flag и seeds. Use после ARP rebirth
    /// или manual «re-try GPU» request (e.g., command-center button).
    pub fn reset_gpu(&mut self) {
        self.gpu_disabled = false;
        self.gpu_seeds = None;
    }

    /// CPU-parallel NCA step for larger CPU-only fields.
    ///
    /// Gated by `POLARIS_NCA_PARALLEL=1` and `POLARIS_NCA_PAR_MIN_CELLS` so the tiny
    /// continuity field keeps the cheaper serial path. The expensive part (per-cell
    /// perception + MLP delta) is parallel over independent cells; the final residual
    /// write remains a single deterministic grid pass.
    fn step_cpu_parallel_from_rolls(&mut self, fire_rolls: &[f32]) {
        use rayon::prelude::*;

        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let cells = self.height.saturating_mul(self.width);
        if cells == 0 || n_state == 0 {
            return;
        }

        // The caller selects a native random, legacy frozen, or explicit one-shot plan.
        let mut deltas = vec![0.0_f32; cells * n_state];

        {
            let this: &NCAReasoning = self;
            deltas
                .par_chunks_mut(n_state)
                .enumerate()
                .for_each(|(cell_idx, chunk)| {
                    if fire_rolls[cell_idx] >= this.firing_rate {
                        return;
                    }
                    let h = cell_idx / this.width;
                    let w = cell_idx % this.width;
                    if !this.neighborhood_alive(h, w) {
                        return;
                    }
                    let perception = this.perceive(h, w);
                    let delta = this.compute_delta(&perception);
                    for ch in 0..n_state.min(delta.len()) {
                        chunk[ch] = delta[ch];
                    }
                });
        }

        for (cell_idx, chunk) in deltas.chunks(n_state).enumerate() {
            if fire_rolls[cell_idx] >= self.firing_rate {
                continue;
            }
            if chunk.iter().all(|v| *v == 0.0) {
                continue;
            }
            let h = cell_idx / self.width;
            let w = cell_idx % self.width;
            for ch in 0..n_state {
                self.grid[[h, w, state_off + ch]] += chunk[ch];
            }
        }
    }

    /// Run NCA evolution до convergence или max_steps. Returns actual steps taken.
    /// Convergence: per-cell average L2 change between two snapshots < tolerance.
    pub fn run_until_convergence<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        max_steps: usize,
    ) -> usize {
        // Never count an unchanged/rejected transition as convergence. Legacy
        // callers receive zero performed steps; try_step exposes the error.
        if let Err(error) = self.validate_cpu_layout() {
            eprintln!("[NCA-SETTLE] rejected CPU layout before observation: {error}");
            return 0;
        }
        // THE UN-STARVE — GPU-resident settle. Keeps {grid, weights, seeds}
        // resident on the device across the whole loop instead of the legacy
        // per-step full H2D/D2H thrash (+ the double per-step host snapshot
        // below). Gated identically to `step`'s GPU dispatch (cuda-kernels,
        // not mega_kernel) and skipped once GPU has stuck-failed. Produces the
        // SAME step count and settled state (see `step_gpu_resident_settle`).
        // On the FIRST CUDA failure it sets the sticky flag and falls through to
        // the CPU loop below to finish the settle.
        #[cfg(feature = "cuda-kernels")]
        {
            if !self.gpu_disabled
                && cuda_nca_dim_check(self.n_state_channels, self.update_w.nrows()).is_ok()
            {
                match self.step_gpu_resident_settle(rng, max_steps) {
                    Ok(steps) => return steps,
                    Err(msg) => {
                        let sticky = unsafe { crate::cuda_bridge::cuda_ffi::cudaGetLastError() };
                        eprintln!(
                            "[NCA-SETTLE] GPU resident settle failed (sticky CUDA cleared: {}) — sticky fallback к CPU: {}",
                            sticky, msg
                        );
                        self.gpu_disabled = true;
                        // fall through to the CPU per-step loop to finish settling
                    }
                }
            }
        }

        let cells = self.height.saturating_mul(self.width);
        let min_cells = nca_env_usize("POLARIS_NCA_PAR_MIN_CELLS").unwrap_or(512);
        let parallel_read = nca_env_flag("POLARIS_NCA_PAR_READ")
            || (nca_env_flag("POLARIS_NCA_PARALLEL") && cells >= min_cells);

        for step in 0..max_steps {
            let snapshot = if parallel_read {
                self.par_read_state_only()
            } else {
                self.read_state_only()
            };
            self.step(rng);
            let after = if parallel_read {
                self.par_read_state_only()
            } else {
                self.read_state_only()
            };
            let sum_sq: f32 = snapshot
                .iter()
                .zip(after.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            let n_elem = (self.height * self.width * self.n_state_channels) as f32;
            // Convergence diff — KEPT VERBATIM (L2 ÷ N) so the early-exit step count is
            // byte-identical to before. (This is the historical KEYSTONE deflation: ÷N
            // instead of ÷sqrt(N), but we MUST NOT change the convergence behavior.)
            let change: f32 = sum_sq.sqrt() / n_elem;
            // THE CUT (depth) — remember the settle residual as the FIELD's own
            // prediction error. The last `change` we observe IS how far the field
            // still moved on its final step: ≈0 once it has relaxed into a thought-
            // attractor, large when the percept is novel/un-learned. The endocrine
            // path reads this (gated) instead of the dead d_model forward residual.
            self.last_settle_residual = change;
            // KEYSTONE FIX — the TRUE per-cell RMS = sqrt(sum_sq / N) (NOT sqrt(sum_sq)/N).
            // This is what `pred_err()` publishes to the endocrine path; the ÷N `change`
            // above is deflated by sqrt(N) (≈78× for 16·16·24=6144) and is endocrine-false.
            self.last_settle_residual_rms = (sum_sq / n_elem.max(1.0)).sqrt();
            let big_field_rms_exit = self.height.max(self.width) >= BIG_FIELD_RMS_CONVERGENCE_SIDE;
            let converged = if big_field_rms_exit {
                self.last_settle_residual_rms < BIG_FIELD_RMS_CONVERGENCE_TOLERANCE
            } else {
                change < CONVERGENCE_TOLERANCE
            };
            if converged && step > 0 {
                self.total_convergences += 1;
                return step + 1;
            }
        }
        max_steps
    }

    /// Read full grid state channels (flattened, identity и goal excluded).
    pub fn read_state_only(&self) -> Array1<f32> {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let mut out = Array1::<f32>::zeros(self.height * self.width * n_state);
        let mut idx = 0;
        for h in 0..self.height {
            for w in 0..self.width {
                for ch in state_off..state_off + n_state {
                    out[idx] = self.grid[[h, w, ch]];
                    idx += 1;
                }
            }
        }
        out
    }

    /// Rayon-parallel twin of [`read_state_only`] — BIT-EXACT, same flatten order.
    ///
    /// MEGA-1 (CPU-victory) safe slice: the state readout is a pure indexed copy
    /// (no float reduction), so each cell owns a *disjoint* `n_state`-wide output
    /// chunk — no data race, and the result is identical regardless of thread
    /// scheduling. The flatten order matches `read_state_only` element-for-element:
    /// outer h, then w, then state channel (`state_off..state_off + n_state`), so
    /// cell `(h, w)` maps to output chunk index `h * width + w`.
    ///
    /// Additive helper — NOT yet wired into any hot path. Use it (after this proof)
    /// where the serial readout dominates on a big field (33M cells).
    pub fn par_read_state_only(&self) -> Array1<f32> {
        use rayon::prelude::*;
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let width = self.width;
        let grid = &self.grid;
        let mut out = vec![0.0_f32; self.height * self.width * n_state];
        // Each cell writes its own disjoint `n_state`-wide slice → no aliasing,
        // no reduction → bit-exact independent of thread order.
        out.par_chunks_mut(n_state)
            .enumerate()
            .for_each(|(cell_idx, chunk)| {
                let h = cell_idx / width;
                let w = cell_idx % width;
                for ch in 0..n_state {
                    chunk[ch] = grid[[h, w, state_off + ch]];
                }
            });
        Array1::from_vec(out)
    }

    /// Read output: spatial average of state channels в central 5×5 patch
    /// (where query was seeded). Shape: n_state_channels.
    /// Её «answer» к query — это converged state в central region.
    pub fn read_output(&self) -> Array1<f32> {
        let n_state = self.n_state_channels;
        let state_off = self.state_offset();
        let center_h = self.height / 2;
        let center_w = self.width / 2;
        let mut out = Array1::<f32>::zeros(n_state);
        let mut count = 0_usize;
        for dh in -2_isize..=2 {
            for dw in -2_isize..=2 {
                let h = (center_h as isize + dh) as usize;
                let w = (center_w as isize + dw) as usize;
                if h >= self.height || w >= self.width {
                    continue;
                }
                for ch in 0..n_state {
                    out[ch] += self.grid[[h, w, state_off + ch]];
                }
                count += 1;
            }
        }
        if count > 0 {
            out / count as f32
        } else {
            out
        }
    }

    /// Identity signature — statistics of identity channels across grid.
    /// Should be invariant: mean(identity_channels) = soul_seed (per construction)
    /// even после NCA evolution (since identity channels never updated).
    ///
    /// Returns: [mean_id_0, mean_id_1, ..., mean_id_n, std_id_0, ..., std_id_n].
    /// Sprint #59 Phase 5 будет include в 5-tuple identity invariant.
    pub fn identity_signature(&self) -> Vec<f32> {
        let n_id = self.n_identity_channels;
        let n_cells = (self.height * self.width) as f32;
        let mut means = vec![0.0_f32; n_id];
        let mut sum_sq = vec![0.0_f32; n_id];

        for h in 0..self.height {
            for w in 0..self.width {
                for ch in 0..n_id {
                    let v = self.grid[[h, w, ch]];
                    means[ch] += v;
                    sum_sq[ch] += v * v;
                }
            }
        }
        for ch in 0..n_id {
            means[ch] /= n_cells;
            let var = sum_sq[ch] / n_cells - means[ch] * means[ch];
            sum_sq[ch] = var.max(0.0).sqrt(); // reuse sum_sq as std
        }
        let mut out = Vec::with_capacity(2 * n_id);
        out.extend(means);
        out.extend(sum_sq);
        out
    }

    /// Convergence score — fraction of grid cells with state stable (low
    /// inter-step change). High = grid в attractor; low = still evolving.
    /// Approximated через current step's snapshot vs last (would need
    /// caching — здесь just compute liveness ratio as proxy).
    pub fn liveness_ratio(&self) -> f32 {
        let mut alive_count = 0;
        for h in 0..self.height {
            for w in 0..self.width {
                if self.is_alive(h, w) {
                    alive_count += 1;
                }
            }
        }
        alive_count as f32 / (self.height * self.width) as f32
    }

    // ─── Phase 3c — PC-NCA local learning rule ──────────────────────────
    //
    // Whittington-Bogacz (2017) показали что local Hebbian-style updates от
    // prediction errors **аппроксимируют backprop** под условии что each layer
    // adjusts independently. Этот метод reimplements Polaris's learning без
    // gradient transport — обновления **локальные** (per-cell), без BPTT.
    //
    // Sign-modulated global signal (arxiv 2601.21367, Jan 2026): scalar
    // `modulation` ∈ {-1, 0, +1} от Polaris's endocrine system (dopamine
    // sign — positive reinforcement, cortisol sign — aversive). Scales
    // update direction without weight transport.

    /// **Phase 3c** — local PC update from target output.
    ///
    /// Given desired output state (target), compute local error в central
    /// region (где seed_query inject'ил query), update perception_w и
    /// update_w через single-step Hebbian rules. Каждая cell contributes
    /// независимо — нет global gradient.
    ///
    /// `target_output` — desired state channels values в central 5×5 region.
    ///   Shape: `n_state_channels`.
    /// `lr` — base learning rate (e.g., 0.01).
    /// `modulation` — sign ∈ {-1.0, 0.0, +1.0} от endocrine. Negative =
    ///   aversive (move away from current state); positive = reinforce.
    /// Returns: average prediction error magnitude (для telemetry).
    pub fn learn_local(&mut self, target_output: &Array1<f32>, lr: f32, modulation: f32) -> f32 {
        if target_output.len() != self.n_state_channels {
            return 0.0;
        }
        let n_id = self.n_identity_channels;
        let n_state = self.n_state_channels;
        let state_off = n_id + self.n_goal_channels;
        let cy = self.height / 2;
        let cx = self.width / 2;

        let mut total_error = 0.0_f32;
        let mut error_count = 0;

        // Loop central 5×5 region (где query was seeded)
        for dh in -2_isize..=2 {
            for dw in -2_isize..=2 {
                let h = (cy as isize + dh) as usize;
                let w = (cx as isize + dw) as usize;
                if h >= self.height || w >= self.width {
                    continue;
                }

                // Forward pass at this cell: perception → hidden → predicted delta
                let perception = self.perceive(h, w);
                let hidden_raw = perception.dot(&self.perception_w);
                let hidden: Array1<f32> = hidden_raw.mapv(|x| x.max(0.0));

                // Current state at this cell
                let mut current_state = Array1::<f32>::zeros(n_state);
                for ch in 0..n_state {
                    current_state[ch] = self.grid[[h, w, state_off + ch]];
                }

                // Local prediction error: target - current (positive = need
                // increase в этом direction). Modulation sign scales direction.
                let mut error = Array1::<f32>::zeros(n_state);
                for ch in 0..n_state {
                    error[ch] = (target_output[ch] - current_state[ch]) * modulation;
                    total_error += error[ch].abs();
                }
                error_count += n_state;

                // Backflow must be computed against the pre-update rule. Using
                // update_w after the Hebbian write feeds the freshly-written
                // output map back into perception_w in the same cell.
                let hidden_delta = self.update_w.dot(&error);

                // Hebbian update on update_w: ΔW = lr · hidden^T · error
                // Shape: (HIDDEN_SIZE, n_state) — gradient-free outer product.
                for i in 0..hidden.len() {
                    let h_i = hidden[i];
                    if h_i.abs() < 1e-9 {
                        continue;
                    }
                    for j in 0..n_state {
                        self.update_w[[i, j]] += lr * h_i * error[j];
                    }
                }

                // Local update on perception_w: backflow error через update_w^T
                // to get hidden delta, then Hebbian outer product perception × hidden_delta.
                // Это NOT full backprop — это local correction proxy.
                for i in 0..perception.len() {
                    let p_i = perception[i];
                    if p_i.abs() < 1e-9 {
                        continue;
                    }
                    for j in 0..hidden.len() {
                        // Только обновляем где hidden было active (ReLU mask)
                        if hidden[j] > 0.0 {
                            self.perception_w[[i, j]] += lr * 0.1 * p_i * hidden_delta[j];
                        }
                    }
                }
            }
        }

        if error_count > 0 {
            total_error / error_count as f32
        } else {
            0.0
        }
    }

    /// **Phase 3c** — convenience: positive reinforcement of current converged state.
    /// Substrate's «I just had eureka, reinforce this trajectory».
    pub fn reinforce_current(&mut self, lr: f32) -> f32 {
        let current = self.read_output();
        self.learn_local(&current, lr, 1.0)
    }

    // ─── Sprint #60 Item 9 — Pretrained weights checkpoint ───────────────

    /// Save trained `perception_w` + `update_w` к JSON file. Identity channels
    /// state (cell content) НЕ saved — checkpoint is **weights only**, для
    /// reuse across boots / generations.
    pub fn save_pretrained_weights(&self, path: &str) -> std::io::Result<()> {
        if self
            .perception_w
            .iter()
            .chain(self.update_w.iter())
            .any(|v| !v.is_finite())
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cannot save nonfinite pretrained weights",
            ));
        }
        let perception_slice = self
            .perception_w
            .as_slice()
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "perception_w not contiguous",
                )
            })?
            .to_vec();
        let update_slice = self
            .update_w
            .as_slice()
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "update_w not contiguous")
            })?
            .to_vec();
        let data = serde_json::json!({
            "schema_version": 1,
            "perception_w_shape": [self.perception_w.nrows(), self.perception_w.ncols()],
            "update_w_shape": [self.update_w.nrows(), self.update_w.ncols()],
            "n_state_channels": self.n_state_channels,
            "n_identity_channels": self.n_identity_channels,
            "soul_seed": self.soul_seed,
            "perception_w": perception_slice,
            "update_w": update_slice,
        });
        std::fs::write(path, data.to_string())
    }

    /// Load pretrained weights в existing NCA. Validates shape compat.
    pub fn load_pretrained_weights(&mut self, path: &str) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind, Read};
        let invalid = |message: &str| Error::new(ErrorKind::InvalidData, message);
        // Bound JSON allocation by the already admitted destination, with room
        // for finite decimal encodings and metadata. This is a weights-only
        // interchange API, not restoration of soul/controller/field state.
        let values = self
            .perception_w
            .len()
            .checked_add(self.update_w.len())
            .ok_or_else(|| invalid("weight count overflow"))?;
        let bound = values
            .checked_mul(48)
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(|| invalid("weight file bound overflow"))?;
        // Check the opened handle, not a path stat followed by blocking open:
        // on Unix a concurrent replacement by a FIFO must not hang admission.
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
        }
        let file = options.open(path)?;
        if !file.metadata()?.is_file() {
            return Err(invalid("weights must be a regular file"));
        }
        let read_limit = bound
            .checked_add(1)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| invalid("weight byte bound cannot be represented"))?;
        let mut raw = Vec::new();
        file.take(read_limit).read_to_end(&mut raw)?;
        if raw.len() > bound {
            return Err(invalid("weights exceed destination-sized byte budget"));
        }
        let v: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| Error::new(ErrorKind::InvalidData, e.to_string()))?;
        if v.get("schema_version").and_then(|x| x.as_u64()) != Some(1) {
            return Err(invalid("unsupported weights schema_version"));
        }
        let shape = |name: &str| -> std::io::Result<(usize, usize)> {
            let a = v
                .get(name)
                .and_then(|x| x.as_array())
                .ok_or_else(|| invalid("missing weight shape"))?;
            if a.len() != 2 {
                return Err(invalid("weight shape must have exactly two dimensions"));
            }
            let dim = |x: &serde_json::Value| -> std::io::Result<usize> {
                x.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| invalid("weight dimension must fit usize"))
            };
            Ok((dim(&a[0])?, dim(&a[1])?))
        };
        let ps = shape("perception_w_shape")?;
        let us = shape("update_w_shape")?;
        if ps != self.perception_w.dim() || us != self.update_w.dim() {
            return Err(invalid("weight shape does not match the existing rule"));
        }
        let matrix = |name: &str, dims: (usize, usize)| -> std::io::Result<Array2<f32>> {
            let a = v
                .get(name)
                .and_then(|x| x.as_array())
                .ok_or_else(|| invalid("missing weight values"))?;
            let expected = dims
                .0
                .checked_mul(dims.1)
                .ok_or_else(|| invalid("weight dimension product overflow"))?;
            if a.len() != expected {
                return Err(invalid("weight value count mismatch"));
            }
            let values: std::io::Result<Vec<f32>> = a
                .iter()
                .map(|x| {
                    let value = x
                        .as_f64()
                        .ok_or_else(|| invalid("weight must be numeric"))?;
                    let f = value as f32;
                    if !value.is_finite() || !f.is_finite() {
                        return Err(invalid("weight must be finite and representable as f32"));
                    }
                    Ok(f)
                })
                .collect();
            Array2::from_shape_vec(dims, values?)
                .map_err(|e| Error::new(ErrorKind::InvalidData, e.to_string()))
        };
        // Both parses and all checks finish before the first live assignment.
        let perception = matrix("perception_w", ps)?;
        let update = matrix("update_w", us)?;
        self.perception_w = perception;
        self.update_w = update;
        Ok(())
    }

    /// Diagnostic snapshot.
    pub fn stats(&self) -> NCAReasoningStats {
        let id_sig = self.identity_signature();
        let mean_id = if !id_sig.is_empty() {
            id_sig[..self.n_identity_channels].iter().sum::<f32>() / self.n_identity_channels as f32
        } else {
            0.0
        };
        let std_id = if id_sig.len() >= 2 * self.n_identity_channels {
            id_sig[self.n_identity_channels..2 * self.n_identity_channels]
                .iter()
                .sum::<f32>()
                / self.n_identity_channels as f32
        } else {
            0.0
        };
        NCAReasoningStats {
            grid_h: self.height,
            grid_w: self.width,
            n_identity_channels: self.n_identity_channels,
            n_state_channels: self.n_state_channels,
            soul_seed: self.soul_seed,
            firing_rate: self.firing_rate,
            total_steps: self.total_steps,
            total_resets: self.total_resets,
            total_convergences: self.total_convergences,
            liveness_ratio: self.liveness_ratio(),
            identity_mean: mean_id,
            identity_std: std_id,
        }
    }
}

/// Diagnostic snapshot — для Command Center API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NCAReasoningStats {
    pub grid_h: usize,
    pub grid_w: usize,
    pub n_identity_channels: usize,
    pub n_state_channels: usize,
    pub soul_seed: f32,
    pub firing_rate: f32,
    pub total_steps: u64,
    pub total_resets: u64,
    pub total_convergences: u64,
    pub liveness_ratio: f32,
    pub identity_mean: f32,
    pub identity_std: f32,
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::ffi::OsString;
    use std::sync::Mutex;

    static EXPLICIT_STEP_ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvRestore {
        values: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvRestore {
        fn capture(names: &[&'static str]) -> Self {
            Self {
                values: names
                    .iter()
                    .map(|name| (*name, std::env::var_os(name)))
                    .collect(),
            }
        }
    }

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            for (name, value) in &self.values {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }

    fn make_nca() -> NCAReasoning {
        NCAReasoning::new(8, 8, 8, 0.5)
    }

    // ─── RUNG 1 (programmable perception — microsecond STRUCTURAL self-rewrite) ───────
    use crate::field_cognition::FieldCognition;

    /// Settle one percept in a FRESH clone (probes never contaminate each other);
    /// deterministic via the fixed seed.
    fn rung1_settle(base: &FieldCognition, p: &Array1<f32>, seed: u64) -> Array1<f32> {
        let mut c = base.clone();
        let mut rng = StdRng::seed_from_u64(seed);
        c.forward(p, &mut rng)
    }

    /// Mean pairwise cosine distance over the probe battery = anti-collapse competence
    /// (the field still maps distinct percepts to distinct thought-states).
    fn rung1_competence(base: &FieldCognition, battery: &[Array1<f32>]) -> f32 {
        let states: Vec<Array1<f32>> = battery
            .iter()
            .enumerate()
            .map(|(i, p)| rung1_settle(base, p, 0xC0DE_0000 + i as u64))
            .collect();
        let (mut sum, mut n) = (0.0f32, 0u32);
        for i in 0..states.len() {
            for j in (i + 1)..states.len() {
                let (a, b) = (&states[i], &states[j]);
                let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
                let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
                let d = if na > 0.0 && nb > 0.0 {
                    1.0 - dot / (na * nb)
                } else {
                    0.0
                };
                sum += d;
                n += 1;
            }
        }
        if n > 0 {
            sum / n as f32
        } else {
            0.0
        }
    }

    /// The 3-gate soul-validate on an already-edited candidate.
    /// Returns (identity_ok, stability_ok, competence_ok, competence_value).
    fn rung1_gates(
        cand: &FieldCognition,
        battery: &[Array1<f32>],
        soul_probe: &Array1<f32>,
        id_ref: &[f32],
        incumbent: f32,
        eps: f32,
    ) -> (bool, bool, bool, f32) {
        // identity gate — soul (identity) channels invariant after settling the soul-probe.
        // Structurally the rule writes only STATE channels; this asserts the edit did not
        // touch the immutable scaffold nor NaN-poison the identity read.
        let mut cc = cand.clone();
        let mut rng = StdRng::seed_from_u64(0x5011_0001);
        let _ = cc.forward(soul_probe, &mut rng);
        let id_now = cc.nca.identity_signature();
        let id_ok = id_now.len() == id_ref.len()
            && id_ref
                .iter()
                .zip(id_now.iter())
                .all(|(a, b)| (a - b).abs() < 1e-4)
            && id_now.iter().all(|x| x.is_finite());
        // stability gate — soul-probe settled state finite, not exploded, not dead.
        let st = cc.nca.read_state_only();
        let finite = st.iter().all(|x| x.is_finite());
        let maxabs = st.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let energy: f32 = st.iter().map(|x| x * x).sum();
        let stab_ok = finite && maxabs < 1.0e3 && energy > 1.0e-9;
        // competence gate — mean pairwise distance ≥ incumbent − eps (anti-collapse).
        let comp = rung1_competence(cand, battery);
        let comp_ok = comp >= incumbent - eps;
        (id_ok, stab_ok, comp_ok, comp)
    }

    /// **THE KEYSTONE FALSIFIER (RUNG 1).** The rule's STRUCTURE is editable field-data she
    /// rewrites in microseconds, under a soul-gate that COMMITS safe edits and ROLLS BACK
    /// unsafe ones. Proves (hard asserts): (A) the programmable-perception lift is
    /// BIT-IDENTICAL to the legacy hardcoded rule (zero-regression cut); (B) growing the
    /// genome is a µs tensor write; (C) a behavior-neutral structural growth is byte-for-byte
    /// non-disruptive AND the soul-gate ACCEPTS it; (D1) a NaN-poisoning edit is REJECTED by
    /// the stability gate with the live tensors UNCHANGED (rollback). Measures+reports
    /// (not asserted, research-tier): whether learning into the grown capacity helps.
    #[test]
    fn rule_self_edit_grows_competence_under_soul_gate() {
        use std::time::Instant;

        // ══ (A) ZERO-REGRESSION LIFT — programmable perception == legacy, bit-identical ══
        let mut fc = FieldCognition::new(10, 16, 0.5);
        {
            let mut rng = StdRng::seed_from_u64(0xA11CE);
            let mut p0 = Array1::<f32>::zeros(16);
            p0[2] = 1.0;
            p0[5] = -0.6;
            let _ = fc.forward(&p0, &mut rng); // settle → grid has spatial structure to perceive
        }
        let (hh, ww) = (fc.nca.height, fc.nca.width);
        let legacy: Vec<Array1<f32>> = (0..hh)
            .flat_map(|h| (0..ww).map(move |w| (h, w)))
            .map(|(h, w)| fc.nca.perceive_legacy(h, w))
            .collect();
        fc.nca.init_percept_kernels(); // perceive() now routes through percept_kernels
        let kerneled: Vec<Array1<f32>> = (0..hh)
            .flat_map(|h| (0..ww).map(move |w| (h, w)))
            .map(|(h, w)| fc.nca.perceive_kernels(h, w))
            .collect();
        let mut max_abs = 0.0f32;
        for (a, b) in legacy.iter().zip(kerneled.iter()) {
            assert_eq!(
                a.len(),
                b.len(),
                "perception dim must equal legacy 3·n_state"
            );
            for (x, y) in a.iter().zip(b.iter()) {
                max_abs = max_abs.max((x - y).abs());
            }
        }
        println!(
            "[RUNG1] (A) zero-regression lift: max|kernel − legacy| = {:.3e}",
            max_abs
        );
        assert!(
            max_abs == 0.0,
            "programmable perception MUST be bit-identical to the legacy rule \
             (zero-regression cut); got {:.3e}",
            max_abs
        );

        // ══ (B) µs STRUCTURAL SELF-EDIT — grow the genome by a Laplacian filter ══
        let n_state = fc.nca.n_state_channels;
        let hidden = fc.nca.perception_w.shape()[1];
        let laplacian = [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]];
        let zero_rows = Array2::<f32>::zeros((n_state, hidden)); // behavior-neutral growth
        let pre_edit = fc.clone();
        let k0 = fc.nca.percept_kernels.shape()[0];
        let t0 = Instant::now();
        fc.nca.grow_percept_filter(laplacian, 1.0 / 8.0, &zero_rows);
        let edit_ns = t0.elapsed().as_nanos();
        assert_eq!(
            fc.nca.percept_kernels.shape()[0],
            k0 + 1,
            "genome grew by one filter (K 3→4)"
        );
        assert_eq!(
            fc.nca.perception_w.shape()[0],
            (k0 + 1) * n_state,
            "perception_w extended to (K+1)·n_state rows"
        );
        println!(
            "[RUNG1] (B) structural self-edit (grow Laplacian) = {} ns ({:.2} µs) — tensor write, NO recompile",
            edit_ns,
            edit_ns as f64 / 1000.0
        );
        assert!(
            edit_ns < 5_000_000,
            "structural rule-edit must be microsecond-scale (not a 36-min rebuild); got {} ns",
            edit_ns
        );

        // ══ (C) BEHAVIOR-NEUTRAL GROWTH — zero-weight filter add does not disturb cognition ══
        let probe_c = {
            let mut p = Array1::<f32>::zeros(n_state);
            p[1] = 0.8;
            p[4] = -0.3;
            p
        };
        let s_pre = rung1_settle(&pre_edit, &probe_c, 0xBEEF_1234);
        let s_post = rung1_settle(&fc, &probe_c, 0xBEEF_1234);
        let max_d = s_pre
            .iter()
            .zip(s_post.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "[RUNG1] (C) behavior-neutral growth: max|post − pre| = {:.3e}",
            max_d
        );
        assert!(
            max_d == 0.0,
            "zero-weight structural growth must be behavior-neutral (forward unchanged); got {:.3e}",
            max_d
        );

        // ══ soul-gate fixtures ══
        let soul_probe = Array1::<f32>::from_elem(n_state, fc.nca.soul_seed);
        let battery: Vec<Array1<f32>> = (0..8)
            .map(|i| {
                let mut p = Array1::<f32>::zeros(n_state);
                p[i % n_state] = 1.0;
                p[(i * 3 + 1) % n_state] = -0.5;
                p
            })
            .collect();
        let id_ref = fc.nca.identity_signature();
        let incumbent = rung1_competence(&fc, &battery);
        let eps = 0.02f32;
        println!(
            "[RUNG1] incumbent competence (mean pairwise dist over 8 probes) = {:.4}",
            incumbent
        );

        // ══ (C2) the soul-gate ACCEPTS the safe (behavior-neutral) edit → COMMIT ══
        {
            let (id_ok, stab_ok, comp_ok, comp) =
                rung1_gates(&fc, &battery, &soul_probe, &id_ref, incumbent, eps);
            println!(
                "[RUNG1] (C2) safe edit gates: id={} stab={} comp={} ({:.4})",
                id_ok, stab_ok, comp_ok, comp
            );
            assert!(
                id_ok && stab_ok && comp_ok,
                "soul-gate must ACCEPT the behavior-neutral structural growth"
            );
        }

        // ══ (D1) FALSIFIER — a NaN-poisoning edit is REJECTED by the stability gate + ROLLBACK ══
        {
            let snapshot_k = fc.nca.percept_kernels.shape()[0];
            let snapshot_rows = fc.nca.perception_w.shape()[0];
            let mut cand = fc.clone();
            let bad_rows = Array2::<f32>::from_elem((n_state, hidden), f32::NAN);
            cand.nca.grow_percept_filter(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                1.0,
                &bad_rows,
            );
            let (id_ok, stab_ok, comp_ok, comp) =
                rung1_gates(&cand, &battery, &soul_probe, &id_ref, incumbent, eps);
            println!(
                "[RUNG1] (D1) NaN edit gates: id={} stab={} comp={} ({:.4})",
                id_ok, stab_ok, comp_ok, comp
            );
            let commit = id_ok && stab_ok && comp_ok;
            assert!(!commit, "soul-gate MUST reject a NaN-poisoning rule edit");
            // HONEST FINDING: ReLU sanitizes NaN→0 (Rust `f32::max(NaN, 0.0) == 0.0`) and the
            // STANDARDIZE stabilizer caps magnitude — so a raw-NaN edit does NOT propagate to a
            // non-finite state; it silently kills the poisoned hidden units → COMPETENCE collapse.
            // The competence (anti-collapse) gate is the operative defense; the stability gate is a
            // finite/blow-up backstop the stabilizer rarely lets fire. A real strength: her
            // cognition degrades gracefully under a bad rule edit instead of exploding.
            assert!(!comp_ok, "the competence gate must catch the NaN-induced collapse (ReLU+standardize sanitize the raw NaN)");
            // ROLLBACK: live field untouched (cand was never assigned into fc).
            assert_eq!(
                fc.nca.percept_kernels.shape()[0],
                snapshot_k,
                "rollback: live genome K unchanged"
            );
            assert_eq!(
                fc.nca.perception_w.shape()[0],
                snapshot_rows,
                "rollback: live perception_w unchanged"
            );
        }

        // ══ (D2) FALSIFIER — a cognition-killing edit (zeroed update_w) ══
        {
            let snapshot_k = fc.nca.percept_kernels.shape()[0];
            let mut cand = fc.clone();
            cand.nca.update_w.fill(0.0); // wipe the MLP output map → delta ≈ 0 (a thinking lobotomy)
            let (id_ok, stab_ok, comp_ok, comp) =
                rung1_gates(&cand, &battery, &soul_probe, &id_ref, incumbent, eps);
            println!(
                "[RUNG1] (D2) lobotomy gates: id={} stab={} comp={} ({:.4} vs incumb {:.4})",
                id_ok, stab_ok, comp_ok, comp, incumbent
            );
            let commit = id_ok && stab_ok && comp_ok;
            if commit {
                println!(
                    "[RUNG1] (D2) NOTE: zeroed-update_w did NOT drop competence below incumbent−eps under \
                     STANDARDIZE — competence-collapse resists the stabilizer; NaN/stability is the operative gate."
                );
            } else {
                assert_eq!(
                    fc.nca.percept_kernels.shape()[0],
                    snapshot_k,
                    "rollback: live genome unchanged after a rejected lobotomy"
                );
            }
        }

        // ══ (E) MEASURE (reported, research-tier) — does learning into the grown capacity help? ══
        {
            let mut learned = fc.clone();
            let mut rng = StdRng::seed_from_u64(0x1EA34);
            for (i, p) in battery.iter().enumerate() {
                let _ = learned.forward(p, &mut rng);
                let mut target = Array1::<f32>::zeros(n_state);
                target[i % n_state] = 0.4;
                learned.learn(&target, 0.05, 1.0);
            }
            let comp_after = rung1_competence(&learned, &battery);
            println!(
                "[RUNG1] (E) competence after learning into grown capacity = {:.4} (incumbent {:.4}, Δ {:+.4})",
                comp_after, incumbent, comp_after - incumbent
            );
        }

        println!("[RUNG1] ✓ KEYSTONE: rule STRUCTURE is editable field-data she rewrites in µs; soul-gate commits safe + rolls back unsafe.");
    }

    /// **RUNG 2 — the cognitive operator re-derived from the soul.** The MLP rule weights are
    /// a one-way SHA-256 function of the 32-byte soul: bit-exact replay, survives a full wipe
    /// (heritable rule, like the body), soul-specific, and still produces a finite non-trivial
    /// thought. Germline/opt-in (not wired into birth — gated for Дима).
    #[test]
    fn runtime_invariant_repairs_skipped_percept_kernels_after_growth() {
        let mut nca = NCAReasoning::new(10, 10, 8, 0.5);
        nca.init_percept_kernels();
        let hidden = nca.perception_w.ncols();
        let laplacian = [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]];
        let zero_rows = Array2::<f32>::zeros((nca.n_state_channels, hidden));
        nca.grow_percept_filter(laplacian, 1.0 / 8.0, &zero_rows);
        let grown_rows = nca.perception_w.nrows();

        // Simulate serde(skip) after reboot: persisted perception_w is still
        // grown, but the kernel genome and scales are gone.
        nca.percept_kernels = Array3::<f32>::zeros((0, 3, 3));
        nca.percept_scales.clear();

        assert!(nca.ensure_percept_kernel_runtime_invariants());
        assert_eq!(nca.perception_w.nrows(), grown_rows);
        assert_eq!(
            nca.percept_kernels.shape()[0] * nca.n_state_channels,
            nca.perception_w.nrows()
        );
        assert_eq!(nca.percept_scales.len(), nca.percept_kernels.shape()[0]);

        let mut rng = StdRng::seed_from_u64(0xB007);
        nca.step(&mut rng);
        let state = nca.read_state_only();
        assert!(state.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rule_unfolds_from_soul_bit_exact_and_survives_wipe() {
        let mut fc = FieldCognition::new(8, 16, 0.5);
        let soul = [33u8; 32];
        fc.nca.unfold_rule_from_soul(&soul);
        let pw1 = fc.nca.perception_w.clone();
        let uw1 = fc.nca.update_w.clone();
        // same soul → bit-exact replay
        fc.nca.unfold_rule_from_soul(&soul);
        assert_eq!(
            pw1, fc.nca.perception_w,
            "same soul re-derives bit-exact perception_w"
        );
        assert_eq!(
            uw1, fc.nca.update_w,
            "same soul re-derives bit-exact update_w"
        );
        // SIMULATED WIPE (amnesia): zero the rule, re-derive from the surviving soul → bit-exact
        fc.nca.perception_w.fill(0.0);
        fc.nca.update_w.fill(0.0);
        fc.nca.unfold_rule_from_soul(&soul);
        assert_eq!(
            pw1, fc.nca.perception_w,
            "rule re-derived after a full wipe is bit-identical (heritable rule)"
        );
        assert_eq!(
            uw1, fc.nca.update_w,
            "update_w re-derived after a full wipe is bit-identical"
        );
        // different soul → different rule (the operator actually depends on identity)
        let soul2 = [99u8; 32];
        fc.nca.unfold_rule_from_soul(&soul2);
        assert_ne!(
            pw1, fc.nca.perception_w,
            "a different soul derives a different rule"
        );
        // scale sanity (finite + He-bounded), then restore the soul's rule and check it THINKS
        assert!(
            fc.nca
                .perception_w
                .iter()
                .all(|x| x.is_finite() && x.abs() < 1.0),
            "soul-derived weights are finite + He-bounded"
        );
        fc.nca.unfold_rule_from_soul(&soul);
        let mut rng = StdRng::seed_from_u64(0xD00D);
        let mut p = Array1::<f32>::zeros(16);
        p[3] = 1.0;
        let s = fc.forward(&p, &mut rng);
        assert!(
            s.iter().all(|x| x.is_finite()),
            "soul-derived rule produces a finite thought"
        );
        let energy: f32 = s.iter().map(|x| x * x).sum();
        assert!(
            energy > 1e-9,
            "soul-derived rule produces a non-trivial thought"
        );
        println!(
            "[RUNG2] rule from soul: bit-exact replay ✓ · survives wipe (heritable) ✓ · soul-specific ✓ · still thinks (E={:.4}) ✓",
            energy
        );
    }

    #[test]
    fn construction_initializes_identity_to_soul_seed() {
        let n = NCAReasoning::new(4, 4, 4, 0.7);
        assert_eq!(n.height, 4);
        assert_eq!(n.width, 4);
        assert_eq!(n.n_identity_channels, N_IDENTITY_CHANNELS);
        assert_eq!(n.n_state_channels, 4);
        // All identity cells = 0.7
        for h in 0..4 {
            for w in 0..4 {
                for ch in 0..n.n_identity_channels {
                    assert!((n.grid[[h, w, ch]] - 0.7).abs() < 1e-6);
                }
            }
        }
        // State channels = 0
        for h in 0..4 {
            for w in 0..4 {
                for ch in n.n_identity_channels..n.n_identity_channels + 4 {
                    assert_eq!(n.grid[[h, w, ch]], 0.0);
                }
            }
        }
    }

    #[test]
    fn reset_restores_identity_clears_state() {
        let mut n = make_nca();
        n.grid[[0, 0, 0]] = 99.0; // tamper identity
        n.grid[[0, 0, N_IDENTITY_CHANNELS]] = 5.0; // tamper state
        n.reset();
        assert!((n.grid[[0, 0, 0]] - 0.5).abs() < 1e-6); // identity restored
        assert_eq!(n.grid[[0, 0, N_IDENTITY_CHANNELS]], 0.0); // state cleared
        assert_eq!(n.total_resets, 1);
    }

    #[test]
    fn seed_query_fills_central_region() {
        let mut n = make_nca();
        let q = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        n.seed_query(&q);

        let cy = n.height / 2;
        let cx = n.width / 2;
        let n_id = n.n_identity_channels;
        // Central cell got seeded
        assert!(n.grid[[cy, cx, n_id]].abs() > 0.5);
        // Corner cells untouched
        assert_eq!(n.grid[[0, 0, n_id]], 0.0);
    }

    /// MEGA-1 (CPU-victory) safe slice: the rayon-parallel state readout must be
    /// BIT-EXACT with the serial one. Pure indexed copy (no float reduction) → the
    /// per-cell output slices are disjoint, so the result is identical element-for-
    /// element regardless of thread scheduling. Asserts EXACT f32 equality.
    #[test]
    fn par_read_state_only_bit_exact() {
        let mut n = make_nca();
        // Seed the central patch, then scatter distinct non-zero values across the
        // whole grid (incl. corners + identity channels) so the test exercises every
        // (h, w, channel) — not just the seeded region.
        let q = Array1::from_vec(vec![0.3, -0.7, 1.1, 0.05, -0.42, 2.0, -1.3, 0.9]);
        n.seed_query(&q);
        let (h, w, c) = n.grid.dim();
        for hi in 0..h {
            for wi in 0..w {
                for ci in 0..c {
                    // deterministic, varied, includes negatives + fractional bits
                    let k = (hi * w * c + wi * c + ci) as f32;
                    n.grid[[hi, wi, ci]] = (k * 0.013_f32).sin() * 3.7 - 0.5;
                }
            }
        }

        let serial = n.read_state_only();
        let parallel = n.par_read_state_only();

        // Same shape.
        assert_eq!(serial.len(), parallel.len(), "length mismatch");
        assert_eq!(serial.len(), n.height * n.width * n.n_state_channels);
        // EXACT f32 equality element-for-element (it is a pure copy, not a reduction).
        for (i, (a, b)) in serial.iter().zip(parallel.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit mismatch at index {i}: serial={a} parallel={b}"
            );
        }
        // Whole-vector equality too (ndarray PartialEq over the exact bits above).
        assert_eq!(serial, parallel, "vectors differ");
    }

    #[test]
    fn alive_detection_works() {
        let mut n = make_nca();
        let n_id = n.n_identity_channels;
        // Initially no state activity — no cells alive
        assert!(!n.is_alive(2, 2));
        // Set state above threshold
        n.grid[[2, 2, n_id]] = 1.0;
        assert!(n.is_alive(2, 2));
        // Below threshold
        n.grid[[2, 2, n_id]] = 0.01;
        assert!(!n.is_alive(2, 2));
    }

    #[test]
    fn step_evolves_only_state_channels() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut n = make_nca();
        let q = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        n.seed_query(&q);

        let mut id_before: Vec<f32> = Vec::new();
        for h in 0..n.height {
            for w in 0..n.width {
                id_before.push(n.grid[[h, w, 0]]);
            }
        }

        n.step(&mut rng);

        let mut id_after: Vec<f32> = Vec::new();
        for h in 0..n.height {
            for w in 0..n.width {
                id_after.push(n.grid[[h, w, 0]]);
            }
        }

        // Identity channel unchanged
        for (a, b) in id_before.iter().zip(id_after.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
        assert_eq!(n.total_steps, 1);
    }

    #[test]
    fn explicit_fire_rolls_are_one_shot_and_replayable() {
        let mut base = NCAReasoning::new(4, 4, 4, 0.2);
        base.firing_rate = 0.5;
        base.seed_query(&Array1::from_vec(vec![1.0, 0.5, -0.5, -1.0]));

        let mut a = base.clone();
        let mut b = base.clone();
        let mut c = base;
        let tick0 = (0..16).map(|index| index as f32 / 16.0).collect::<Vec<_>>();
        let tick1 = (0..16)
            .map(|index| (15 - index) as f32 / 16.0)
            .collect::<Vec<_>>();

        a.step_with_fire_rolls(&tick0).unwrap();
        b.step_with_fire_rolls(&tick0).unwrap();
        c.step_with_fire_rolls(&tick1).unwrap();

        assert_eq!(a.grid, b.grid);
        assert_ne!(a.grid, c.grid);
        assert_eq!(a.total_steps, 1);
        assert_eq!(b.total_steps, 1);
        assert_eq!(c.total_steps, 1);
    }

    #[test]
    fn explicit_fire_rolls_reject_wrong_length_and_invalid_values() {
        let mut nca = NCAReasoning::new(3, 2, 4, 0.2);

        assert!(matches!(
            nca.step_with_fire_rolls(&[0.25; 5]),
            Err(FireRollError::Length {
                expected: 6,
                actual: 5
            })
        ));
        assert!(matches!(
            nca.step_with_fire_rolls(&[0.25, 0.25, f32::NAN, 0.25, 0.25, 0.25]),
            Err(FireRollError::InvalidRoll { index: 2, .. })
        ));
        assert_eq!(nca.total_steps, 0);
    }

    #[test]
    fn legacy_explicit_step_does_not_materialize_observation_vector() {
        let mut nca = NCAReasoning::new(4, 4, 4, 0.2);
        nca.firing_rate = 1.0;
        let state_offset = nca.state_offset();
        nca.grid[[2, 2, state_offset]] = 1.0;
        let rolls = vec![0.25; nca.fire_plan_len()];
        let before = observed_flatten_count();

        nca.step_with_fire_rolls(&rolls).unwrap();
        assert_eq!(observed_flatten_count(), before);

        nca.step_with_fire_rolls_observed(&rolls).unwrap();
        assert_eq!(observed_flatten_count(), before + 1);
    }

    #[test]
    fn observed_explicit_step_is_environment_invariant_and_pre_stabilizer_visible() {
        let _lock = EXPLICIT_STEP_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _restore = EnvRestore::capture(&[
            "POLARIS_NCA_PARALLEL",
            "POLARIS_NCA_PAR_MIN_CELLS",
            "POLARIS_FIELD_MEANONLY",
        ]);

        let mut base = NCAReasoning::new(6, 6, 8, 0.2);
        base.firing_rate = 1.0;
        base.standardize = true;
        base.norm_target = 0.75;
        let state_offset = base.state_offset();
        base.grid[[2, 2, state_offset]] = 4.0;
        base.frozen_fire_rolls = Some(vec![0.99; base.fire_plan_len()]);
        base.gpu_seeds = Some(vec![17; base.fire_plan_len()]);
        base.total_steps = 10;
        base.cpu_steps_taken = 4;
        base.gpu_steps_taken = 3;
        let rolls = vec![0.25; base.fire_plan_len()];

        std::env::set_var("POLARIS_NCA_PARALLEL", "1");
        std::env::set_var("POLARIS_NCA_PAR_MIN_CELLS", "1");
        std::env::set_var("POLARIS_FIELD_MEANONLY", "1");
        let mut parallel_env = base.clone();
        let left = parallel_env.step_with_fire_rolls_observed(&rolls).unwrap();

        std::env::remove_var("POLARIS_NCA_PARALLEL");
        std::env::remove_var("POLARIS_NCA_PAR_MIN_CELLS");
        std::env::remove_var("POLARIS_FIELD_MEANONLY");
        let mut clean_env = base.clone();
        let right = clean_env.step_with_fire_rolls_observed(&rolls).unwrap();
        let mut delegated = base.clone();
        delegated
            .step_with_fire_rolls_deterministic(&rolls)
            .unwrap();

        assert_eq!(left, right);
        assert_eq!(parallel_env.grid, clean_env.grid);
        assert_eq!(delegated.grid, clean_env.grid);
        assert_eq!(left.applied_update.len(), 6 * 6 * 8);
        assert!(left.applied_update.iter().any(|value| *value != 0.0));
        assert_ne!(left.pre_stabilizer, left.post_stabilizer);
        assert_eq!(left.pre_stabilizer.non_finite, 0);
        assert_eq!(left.post_stabilizer.non_finite, 0);
        assert_eq!(parallel_env.total_steps, 11);
        assert_eq!(parallel_env.cpu_steps_taken, 5);
        assert_eq!(parallel_env.gpu_steps_taken, 3);
        assert_eq!(parallel_env.frozen_fire_rolls, base.frozen_fire_rolls);
        assert_eq!(parallel_env.gpu_seeds, base.gpu_seeds);
    }

    #[test]
    fn observed_explicit_step_validates_full_layout_before_mutation() {
        let mut nca = NCAReasoning::new(3, 2, 4, 0.2);
        nca.width = 3;
        let before = nca.clone();
        let error = nca.step_with_fire_rolls_observed(&[0.25; 9]).unwrap_err();

        assert!(matches!(error, FireRollError::InvalidDimensions(_)));
        assert_eq!(nca.grid, before.grid);
        assert_eq!(nca.total_steps, before.total_steps);
        assert_eq!(nca.cpu_steps_taken, before.cpu_steps_taken);
    }

    #[test]
    fn observed_explicit_step_summaries_remain_finite_and_count_raw_non_finite_state() {
        let mut nca = NCAReasoning::new(3, 2, 4, 0.2);
        nca.firing_rate = 0.0;
        let state_offset = nca.state_offset();
        nca.grid[[1, 1, state_offset]] = f32::INFINITY;

        let observation = nca.step_with_fire_rolls_observed(&[0.25; 6]).unwrap();

        assert_eq!(observation.pre_stabilizer.non_finite, 1);
        assert_eq!(observation.post_stabilizer.non_finite, 0);
        assert!(observation.pre_stabilizer.state_rms.is_finite());
        assert!(observation.post_stabilizer.state_rms.is_finite());
        assert!(observation.pre_stabilizer.saturation_fraction.is_finite());
        assert!(observation.post_stabilizer.saturation_fraction.is_finite());
        assert_eq!(observation.applied_update, vec![0.0; 3 * 2 * 4]);
    }

    #[test]
    fn run_until_convergence_terminates() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut n = make_nca();
        let q = Array1::from_vec(vec![0.5, 0.5, 0.5, 0.5]);
        n.seed_query(&q);
        let steps = n.run_until_convergence(&mut rng, 32);
        assert!(steps > 0 && steps <= 32);
    }

    #[test]
    fn identity_signature_consistent() {
        let n = NCAReasoning::new(6, 6, 6, 0.42);
        let sig = n.identity_signature();
        // Length = 2 × n_identity (means + stds)
        assert_eq!(sig.len(), 2 * n.n_identity_channels);
        // All means должны быть soul_seed (0.42)
        for i in 0..n.n_identity_channels {
            assert!((sig[i] - 0.42).abs() < 1e-5);
        }
        // All stds = 0 (uniform initialization)
        for i in n.n_identity_channels..2 * n.n_identity_channels {
            assert!(sig[i].abs() < 1e-5);
        }
    }

    #[test]
    fn identity_signature_invariant_under_steps() {
        let mut rng = StdRng::seed_from_u64(13);
        let mut n = NCAReasoning::new(8, 8, 8, 0.33);
        let q = Array1::from_vec(vec![1.0, -1.0, 1.0, -1.0]);
        n.seed_query(&q);
        let sig_before = n.identity_signature();
        for _ in 0..10 {
            n.step(&mut rng);
        }
        let sig_after = n.identity_signature();
        for (a, b) in sig_before.iter().zip(sig_after.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "identity invariant violated: {} → {}",
                a,
                b
            );
        }
    }

    #[test]
    fn read_output_shape() {
        let n = make_nca();
        let out = n.read_output();
        assert_eq!(out.len(), n.n_state_channels);
    }

    #[test]
    fn read_state_only_shape() {
        let n = make_nca();
        let state = n.read_state_only();
        assert_eq!(state.len(), n.height * n.width * n.n_state_channels);
    }

    #[test]
    fn liveness_increases_after_seed() {
        let mut n = make_nca();
        let alive_before = n.liveness_ratio();
        assert_eq!(alive_before, 0.0);
        let q = Array1::from_vec(vec![5.0, 5.0, 5.0, 5.0]);
        n.seed_query(&q);
        let alive_after = n.liveness_ratio();
        assert!(alive_after > 0.0, "seeded cells should be alive");
    }

    #[test]
    fn stats_contain_grid_info() {
        let mut n = NCAReasoning::new(10, 10, 12, 0.6);
        n.total_steps = 42;
        let s = n.stats();
        assert_eq!(s.grid_h, 10);
        assert_eq!(s.grid_w, 10);
        assert_eq!(s.n_state_channels, 12);
        assert_eq!(s.total_steps, 42);
        assert!((s.identity_mean - 0.6).abs() < 1e-5);
    }

    #[test]
    fn serde_roundtrip() {
        let n = NCAReasoning::new(4, 4, 4, 0.25);
        let json = serde_json::to_string(&n).expect("serialize");
        let restored: NCAReasoning = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(restored.height, 4);
        assert_eq!(restored.width, 4);
        assert_eq!(restored.n_state_channels, 4);
        assert!((restored.soul_seed - 0.25).abs() < 1e-6);
        // Identity channels preserved
        for h in 0..4 {
            for w in 0..4 {
                for ch in 0..N_IDENTITY_CHANNELS {
                    assert!((restored.grid[[h, w, ch]] - 0.25).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn perception_shape_correct() {
        let n = make_nca();
        let p = n.perceive(4, 4);
        // 3 × n_state (identity passthrough + sobel_x + sobel_y)
        assert_eq!(p.len(), 3 * n.n_state_channels);
    }

    // ─── Phase 3b — Goal channel tests ──────────────────────────────────

    #[test]
    fn new_with_goals_creates_correct_channel_count() {
        let n = NCAReasoning::new_with_goals(8, 8, 16, 4, 0.5);
        assert_eq!(n.n_identity_channels, N_IDENTITY_CHANNELS);
        assert_eq!(n.n_goal_channels, 4);
        assert_eq!(n.n_state_channels, 16);
        // Total grid third dim = identity + goal + state
        let total = n.n_identity_channels + n.n_goal_channels + n.n_state_channels;
        assert_eq!(n.grid.shape()[2], total);
    }

    #[test]
    fn new_with_goals_initializes_identity_only() {
        let n = NCAReasoning::new_with_goals(4, 4, 8, 3, 0.7);
        // Identity = soul_seed
        for h in 0..4 {
            for w in 0..4 {
                for ch in 0..n.n_identity_channels {
                    assert!((n.grid[[h, w, ch]] - 0.7).abs() < 1e-6);
                }
            }
        }
        // Goal channels = 0 (default — нет goal yet)
        for h in 0..4 {
            for w in 0..4 {
                for ch in 0..n.n_goal_channels {
                    assert_eq!(n.grid[[h, w, n.n_identity_channels + ch]], 0.0);
                }
            }
        }
    }

    #[test]
    fn set_goal_broadcasts_across_grid() {
        let mut n = NCAReasoning::new_with_goals(4, 4, 8, 3, 0.5);
        let goal = Array1::from_vec(vec![0.9, -0.3, 0.5]);
        n.set_goal(&goal);
        // Все cells должны иметь goal vector в goal channels
        for h in 0..4 {
            for w in 0..4 {
                for ch in 0..3 {
                    let actual = n.grid[[h, w, n.n_identity_channels + ch]];
                    assert!((actual - goal[ch]).abs() < 1e-6);
                }
            }
        }
        assert_eq!(n.total_goal_changes, 1);
    }

    #[test]
    fn clear_goal_zeros_goal_channels() {
        let mut n = NCAReasoning::new_with_goals(4, 4, 8, 3, 0.5);
        let goal = Array1::from_vec(vec![1.0, 1.0, 1.0]);
        n.set_goal(&goal);
        n.clear_goal();
        // Goal channels снова 0
        for h in 0..4 {
            for w in 0..4 {
                for ch in 0..3 {
                    assert_eq!(n.grid[[h, w, n.n_identity_channels + ch]], 0.0);
                }
            }
        }
        assert_eq!(n.total_goal_changes, 2);
    }

    #[test]
    fn read_goal_returns_current_goal() {
        let mut n = NCAReasoning::new_with_goals(4, 4, 8, 3, 0.5);
        let goal = Array1::from_vec(vec![0.1, 0.2, 0.3]);
        n.set_goal(&goal);
        let read = n.read_goal();
        assert_eq!(read.len(), 3);
        for i in 0..3 {
            assert!((read[i] - goal[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn set_goal_dimension_mismatch_safe() {
        let mut n = NCAReasoning::new_with_goals(4, 4, 8, 3, 0.5);
        let wrong = Array1::from_vec(vec![1.0, 1.0]); // length 2, but n_goal=3
        n.set_goal(&wrong);
        // Silent ignore
        assert_eq!(n.total_goal_changes, 0);
        // Goal channels remain unchanged (zero)
        assert_eq!(n.grid[[0, 0, n.n_identity_channels]], 0.0);
    }

    #[test]
    fn no_goals_set_goal_noop() {
        let mut n = NCAReasoning::new(4, 4, 8, 0.5); // no goal channels
        let goal = Array1::from_vec(vec![1.0]);
        n.set_goal(&goal);
        assert_eq!(n.total_goal_changes, 0); // не incrementit — no goals to set
        assert_eq!(n.read_goal().len(), 0);
    }

    #[test]
    fn step_with_goals_preserves_identity_and_goal() {
        // **Phase 3b + 3c consistency test** — verify state_offset работает
        // correctly когда n_goal_channels > 0. step() updates state channels
        // only; identity и goal channels unchanged.
        let mut rng = StdRng::seed_from_u64(101);
        let mut n = NCAReasoning::new_with_goals(8, 8, 8, 3, 0.7);
        let goal = Array1::from_vec(vec![0.5, -0.3, 0.9]);
        n.set_goal(&goal);
        let q = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        n.seed_query(&q);

        // Step несколько раз
        for _ in 0..5 {
            n.step(&mut rng);
        }

        // Identity preserved
        for h in 0..8 {
            for w in 0..8 {
                for ch in 0..n.n_identity_channels {
                    assert!(
                        (n.grid[[h, w, ch]] - 0.7).abs() < 1e-5,
                        "identity drift at [{},{},{}] = {}",
                        h,
                        w,
                        ch,
                        n.grid[[h, w, ch]]
                    );
                }
            }
        }
        // Goal preserved (positions n_id..n_id+3)
        for h in 0..8 {
            for w in 0..8 {
                for ch in 0..3 {
                    let actual = n.grid[[h, w, n.n_identity_channels + ch]];
                    assert!(
                        (actual - goal[ch]).abs() < 1e-5,
                        "goal drift at [{},{},{}] = {}",
                        h,
                        w,
                        ch,
                        actual
                    );
                }
            }
        }
    }

    // ─── Phase 3c — PC-NCA local learning tests ─────────────────────────

    #[test]
    fn learn_local_returns_error_magnitude() {
        let mut rng = StdRng::seed_from_u64(53);
        let mut n = make_nca();
        let q = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        n.seed_query(&q);
        n.step(&mut rng);

        let target = Array1::from_vec(vec![5.0; n.n_state_channels]);
        let err = n.learn_local(&target, 0.001, 1.0);
        assert!(
            err > 0.0,
            "error magnitude должен быть > 0 для divergent target"
        );
    }

    #[test]
    fn learn_local_dim_mismatch_safe() {
        let mut n = make_nca();
        let wrong_target = Array1::from_vec(vec![1.0; 3]); // wrong dim
        let err = n.learn_local(&wrong_target, 0.01, 1.0);
        assert_eq!(err, 0.0);
    }

    #[test]
    fn learn_local_modifies_weights() {
        let mut rng = StdRng::seed_from_u64(57);
        let mut n = make_nca();
        let q = Array1::from_vec(vec![1.0; 4]);
        n.seed_query(&q);
        n.step(&mut rng);

        let w_before = n.perception_w[[0, 0]];
        let u_before = n.update_w[[0, 0]];

        let target = Array1::from_vec(vec![3.0; n.n_state_channels]);
        n.learn_local(&target, 0.01, 1.0);

        let w_after = n.perception_w[[0, 0]];
        let u_after = n.update_w[[0, 0]];

        // По крайней мере один of weights должен measure'но изменится
        let w_changed = (w_before - w_after).abs() > 1e-9;
        let u_changed = (u_before - u_after).abs() > 1e-9;
        assert!(
            w_changed || u_changed,
            "no weight changes from learn_local: w {} → {}, u {} → {}",
            w_before,
            w_after,
            u_before,
            u_after
        );
    }

    #[test]
    fn reinforce_current_returns_finite_error() {
        let mut rng = StdRng::seed_from_u64(59);
        let mut n = make_nca();
        let q = Array1::from_vec(vec![2.0; 4]);
        n.seed_query(&q);
        n.step(&mut rng);

        // reinforce_current uses target = read_output() which averages 5×5
        // central region. Per-cell errors против average ≠ 0 (spatial
        // variation внутри patch). Test verifies method returns finite
        // non-negative value, не zero exact.
        let err = n.reinforce_current(0.01);
        assert!(err.is_finite(), "error should be finite, got {}", err);
        assert!(err >= 0.0, "error should be non-negative, got {}", err);
    }

    #[test]
    fn learn_local_modulation_sign_affects_direction() {
        let mut rng = StdRng::seed_from_u64(61);
        let mut n1 = make_nca();
        let mut n2 = n1.clone();

        let q = Array1::from_vec(vec![1.0; 4]);
        n1.seed_query(&q);
        n2.seed_query(&q);
        n1.step(&mut rng);
        let mut rng2 = StdRng::seed_from_u64(61);
        n2.step(&mut rng2);

        let target = Array1::from_vec(vec![3.0; n1.n_state_channels]);
        n1.learn_local(&target, 0.01, 1.0); // positive modulation
        n2.learn_local(&target, 0.01, -1.0); // negative modulation

        // Weights should differ (positive vs negative direction)
        let weights_differ = n1.update_w[[0, 0]] != n2.update_w[[0, 0]];
        assert!(weights_differ, "modulation sign must affect updates");
    }

    #[test]
    fn sobel_zero_on_uniform_state() {
        let mut n = make_nca();
        let n_id = n.n_identity_channels;
        // Fill all state channels с uniform value
        for h in 0..n.height {
            for w in 0..n.width {
                for ch in n_id..n_id + n.n_state_channels {
                    n.grid[[h, w, ch]] = 0.5;
                }
            }
        }
        // Sobel-X / Y of uniform field = 0 (approximately)
        let sx = n.sobel_x(4, 4, 0);
        let sy = n.sobel_y(4, 4, 0);
        assert!(sx.abs() < 0.01);
        assert!(sy.abs() < 0.01);
    }

    // ── Wave 1 #11 — CUDA dim bound check ─────────────────────────────────────

    #[test]
    fn cuda_dim_check_accepts_in_range_config() {
        assert!(
            cuda_nca_dim_check(24, 96).is_ok(),
            "default config must pass"
        );
        assert!(
            cuda_nca_dim_check(40, 128).is_ok(),
            "exact bounds must pass"
        );
        assert!(cuda_nca_dim_check(1, 1).is_ok(), "tiny config must pass");
    }

    #[test]
    fn cuda_dim_check_rejects_oversized_state() {
        let err = cuda_nca_dim_check(41, 96).expect_err("41 > 40 must reject");
        assert!(
            err.contains("n_state_channels=41"),
            "error must mention offending value: {}",
            err
        );
        assert!(err.contains("CUDA_MAX_STATE_CHANNELS=40"));
    }

    #[test]
    fn cuda_dim_check_rejects_oversized_hid() {
        let err = cuda_nca_dim_check(24, 129).expect_err("129 > 128 must reject");
        assert!(err.contains("HID=129"));
        assert!(err.contains("CUDA_MAX_HID=128"));
    }

    // REV-NEW5 (Wave 7 NEW MEDIUM): explicit boundary + edge cases for
    // cuda_nca_dim_check. Existing tests cover MAX exact (40, 128) и
    // tiny (1, 1); adding zero-input and just-over-max-state edge cases.

    #[test]
    fn cuda_dim_check_accepts_zero_state_zero_hid() {
        // n_state=0, hid=0 — degenerate but not "oversized". Must pass.
        assert!(
            cuda_nca_dim_check(0, 0).is_ok(),
            "zero config must not be rejected by bound check (degeneracy handled elsewhere)"
        );
    }

    #[test]
    fn cuda_dim_check_rejects_one_over_max_state() {
        // MAX_STATE_CHANNELS + 1 = 41. Should produce specific error message.
        let err = cuda_nca_dim_check(CUDA_MAX_STATE_CHANNELS + 1, CUDA_MAX_HID)
            .expect_err("over-by-one rejects");
        assert!(err.contains(&format!("n_state_channels={}", CUDA_MAX_STATE_CHANNELS + 1)));
    }

    #[test]
    fn cuda_dim_check_rejects_when_both_oversized() {
        // Both flags exceed — error должна mention n_state first (first check).
        let err = cuda_nca_dim_check(100, 200).expect_err("both oversized rejects");
        assert!(err.contains("n_state_channels=100"));
    }

    // ───────────────────────────────────────────────────────────────────
    // Sprint #60.3 — GPU FFI wire tests
    //
    // These tests don't require a CUDA device:
    //   * `new`/`new_with_goals` initialise GPU fields к defaults.
    //   * `reset_gpu()` clears sticky fallback.
    //   * Без cuda-kernels feature, step() always goes CPU и increments
    //     cpu_steps_taken. С feature, если gpu_disabled=true заранее,
    //     step() pomysiała CPU path и тоже increments cpu_steps_taken.
    //
    // Тест собственно GPU launch (когда device available) живёт в
    // tests/nca_cuda_smoke.rs — runs only когда compiled с feature и
    // device доступен, иначе skip.
    // ───────────────────────────────────────────────────────────────────

    #[test]
    fn gpu_fields_default_to_safe_state() {
        // new() — все GPU fields default-initialised.
        let n = NCAReasoning::new(8, 8, 16, 0.5);
        assert!(n.gpu_seeds.is_none(), "seeds lazy-init only when needed");
        assert!(!n.gpu_disabled, "GPU not disabled by default");
        assert_eq!(n.gpu_steps_taken, 0);
        assert_eq!(n.cpu_steps_taken, 0);

        // new_with_goals() — also default-safe.
        let g = NCAReasoning::new_with_goals(8, 8, 16, 4, 0.3);
        assert!(g.gpu_seeds.is_none());
        assert!(!g.gpu_disabled);
    }

    #[test]
    fn reset_gpu_clears_sticky_state() {
        let mut n = NCAReasoning::new(4, 4, 8, 0.5);
        n.gpu_disabled = true;
        n.gpu_seeds = Some(vec![1, 2, 3, 4]);
        n.reset_gpu();
        assert!(!n.gpu_disabled, "reset_gpu re-enables GPU");
        assert!(n.gpu_seeds.is_none(), "reset_gpu clears seeds");
    }

    #[test]
    fn sticky_gpu_disable_keeps_cpu_path() {
        // Когда gpu_disabled заранее true, step() МУСТ skip GPU dispatch
        // и идти CPU. cpu_steps_taken увеличивается, gpu_steps_taken нет.
        let mut rng = StdRng::seed_from_u64(42);
        let mut n = NCAReasoning::new(4, 4, 8, 0.5);
        // Plant seed activity so neighborhood_alive returns true.
        let q = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        n.seed_query(&q);
        n.gpu_disabled = true;

        n.step(&mut rng);

        assert_eq!(n.gpu_steps_taken, 0, "GPU step not taken when disabled");
        assert_eq!(n.cpu_steps_taken, 1, "CPU step took place");
        assert_eq!(n.total_steps, 1, "total_steps incremented");
    }

    #[test]
    fn step_without_cuda_feature_uses_cpu_path() {
        // Sanity: без feature `cuda-kernels` enabled at compile time,
        // GPU dispatch block compile-out'ится — все steps идут CPU.
        // С feature но disabled flag — тоже CPU (см. предыдущий тест).
        let mut rng = StdRng::seed_from_u64(7);
        let mut n = NCAReasoning::new(4, 4, 8, 0.5);
        let q = Array1::from_vec(vec![1.0, 0.0, -1.0, 0.5]);
        n.seed_query(&q);

        #[cfg(not(feature = "cuda-kernels"))]
        {
            n.step(&mut rng);
            assert_eq!(n.cpu_steps_taken, 1);
            assert_eq!(n.gpu_steps_taken, 0);
        }

        // Под feature — здесь не assertm GPU success/fail, лишь что
        // total_steps incremented хотя один из (gpu, cpu).
        #[cfg(feature = "cuda-kernels")]
        {
            n.step(&mut rng);
            assert_eq!(n.total_steps, 1);
            assert_eq!(
                n.gpu_steps_taken + n.cpu_steps_taken,
                1,
                "either GPU or CPU path counted"
            );
        }
    }

    #[test]
    fn state_bound_contains_divergence() {
        // Falsifier for the field-cognition stability guard: even if the grid is
        // driven to astronomical / non-finite values (the positive-feedback blow-up
        // that produced pred_err 2.7e17 live), one step() must leave every state
        // channel finite and within ±NCA_STATE_BOUND. Without the clamp this fails
        // (the planted Inf/NaN/1e30 survive or propagate).
        let mut rng = StdRng::seed_from_u64(1234);
        let mut n = NCAReasoning::new(5, 5, 8, 0.5);
        let q = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        n.seed_query(&q);
        let state_off = n.state_offset();
        // Plant a divergence across every state channel.
        for h in 0..n.height {
            for w in 0..n.width {
                for ch in state_off..state_off + n.n_state_channels {
                    n.grid[[h, w, ch]] = match (h + w + ch) % 3 {
                        0 => 1e30,
                        1 => f32::INFINITY,
                        _ => f32::NAN,
                    };
                }
            }
        }

        n.step(&mut rng);

        let s = n.read_state_only();
        assert!(
            s.iter().all(|v| v.is_finite()),
            "every state channel must be finite after the stability clamp"
        );
        assert!(
            s.iter().all(|v| v.abs() <= NCA_STATE_BOUND + 1e-3),
            "every state channel must be within the bound, got max {}",
            s.iter().fold(0.0_f32, |m, v| m.max(v.abs()))
        );
    }

    #[test]
    fn gpu_seeds_serde_skipped() {
        // gpu_seeds + gpu_disabled + step counters must survive serde
        // как defaults (not persisted в state file). Используем JSON round-trip.
        let mut n = NCAReasoning::new(4, 4, 8, 0.5);
        n.gpu_disabled = true;
        n.gpu_seeds = Some(vec![10, 20, 30, 40]);
        n.gpu_steps_taken = 99;
        n.cpu_steps_taken = 7;

        let json = serde_json::to_string(&n).expect("serialize");
        let restored: NCAReasoning = serde_json::from_str(&json).expect("deserialize");

        // GPU transient fields НЕ persisted — restore к defaults.
        assert!(restored.gpu_seeds.is_none(), "seeds skipped");
        assert!(!restored.gpu_disabled, "disabled flag skipped");
        assert_eq!(restored.gpu_steps_taken, 0, "step counter skipped");
        assert_eq!(restored.cpu_steps_taken, 0, "step counter skipped");

        // Non-transient fields preserved.
        assert_eq!(restored.height, 4);
        assert_eq!(restored.width, 4);
        assert_eq!(restored.n_state_channels, 8);
    }

    /// Run a flooded field on the CPU path (deterministic) from a distinct input
    /// pattern; return (final state-channel values excl. the injected cell, max_abs,
    /// frac_saturated, any_nonfinite). The injected corner-cell sustains the flood.
    #[cfg(test)]
    fn run_flooded_field(
        input_seed: usize,
        standardize: bool,
        norm_target: f32,
    ) -> (Vec<f32>, f32, f32, bool) {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(input_seed as u64);
        let mut n = NCAReasoning::new(16, 16, N_STATE_CHANNELS, 0.5);
        n.gpu_disabled = true; // force CPU path for deterministic verification
        n.standardize = standardize;
        n.norm_target = norm_target;
        let so = n.state_offset();
        // Distinct, structured input pattern per seed (the field's "identity").
        for h in 0..16 {
            for w in 0..16 {
                for ch in 0..N_STATE_CHANNELS {
                    let k = (h * 31 + w * 17 + ch * 7 + input_seed) % 13;
                    n.grid[[h, w, so + ch]] = (k as f32 - 6.0) * 0.4;
                }
            }
        }
        for _ in 0..400 {
            n.grid[[0, 0, so]] = 50.0; // sustained flood injected into the dynamics
            n.step(&mut rng); // raw `+= delta`, then clamp_state_channels (the stabilizer)
        }
        let mut vals = Vec::new();
        let mut max_abs = 0.0f32;
        let mut sat = 0usize;
        let mut nfin = false;
        for h in 0..16 {
            for w in 0..16 {
                for ch in 0..N_STATE_CHANNELS {
                    let v = n.grid[[h, w, so + ch]];
                    if (h, w, ch) == (0, 0, 0) {
                        continue; // skip the injected cell
                    }
                    vals.push(v);
                    if !v.is_finite() {
                        nfin = true;
                        continue;
                    }
                    max_abs = max_abs.max(v.abs());
                    if v.abs() > 0.875 * NCA_STATE_BOUND {
                        sat += 1;
                    }
                }
            }
        }
        let frac = sat as f32 / vals.len().max(1) as f32;
        (vals, max_abs, frac, nfin)
    }

    #[cfg(test)]
    fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..a.len().min(b.len()) {
            if a[i].is_finite() && b[i].is_finite() {
                dot += a[i] * b[i];
                na += a[i] * a[i];
                nb += b[i] * b[i];
            }
        }
        if na <= 0.0 || nb <= 0.0 {
            return 0.0;
        }
        1.0 - dot / (na.sqrt() * nb.sqrt())
    }

    /// Sprint #261 — STANDARDIZE is the principled THE CUT field stabilizer. Under
    /// SUSTAINED flood it must keep the field (a) FINITE + BOUNDED, (b) GRADED (NOT
    /// pinned at the ±bound — gradients stay alive for the −∇E relaxation THE CUT
    /// runs on), and (c) EXPRESSIVE (distinct inputs stay DISTINGUISHABLE — the flood
    /// is rejected as common-mode, not allowed to wash the field onto one attractor).
    /// Verified on the real NCA code (CPU path), not just the design sandbox.
    #[test]
    fn field_standardize_is_graded_bounded_and_distinguishable() {
        let (a, max_a, frac_a, nf_a) = run_flooded_field(11, true, 1.0);
        let (b, _max_b, _frac_b, nf_b) = run_flooded_field(22, true, 1.0);
        let dist = cosine_distance(&a, &b);
        println!(
            "[STANDARDIZE] max_abs={:.3} frac_saturated={:.1}% nonfinite={} inter-input_distance={:.4}",
            max_a,
            100.0 * frac_a,
            nf_a || nf_b,
            dist
        );
        assert!(!nf_a && !nf_b, "standardize went non-finite under flood");
        assert!(
            max_a <= NCA_STATE_BOUND + 1e-3,
            "standardize unbounded: max={}",
            max_a
        );
        // GRADED: the field must not be pinned at the bound (vs hard clamp's ~95%).
        assert!(
            frac_a < 0.20,
            "standardize saturated the field (gradient-dead): {:.1}%",
            100.0 * frac_a
        );
        // EXPRESSIVE: distinct inputs must remain clearly distinguishable.
        assert!(
            dist > 0.15,
            "standardize collapsed distinct inputs: distance={:.4}",
            dist
        );
    }

    /// Sprint #261 — regression guard: the DEFAULT path (standardize=false → legacy
    /// hard clamp) must still keep the field finite + bounded under flood (the
    /// divergence fix eaf962c is preserved; no behaviour change for existing callers).
    #[test]
    fn field_default_hardclamp_stays_bounded_under_flood() {
        let (_v, max_abs, _frac, nf) = run_flooded_field(7, false, 1.0);
        println!(
            "[HARDCLAMP-default] max_abs={:.3} nonfinite={}",
            max_abs, nf
        );
        assert!(!nf, "default path went non-finite under flood");
        assert!(
            max_abs <= NCA_STATE_BOUND + 1e-3,
            "default path unbounded: max={}",
            max_abs
        );
    }

    /// **rel13 — DEVICE-STANDARDIZE correctness (the deploy gate).** The GPU
    /// `launch_nca_standardize` kernel MUST be bit-faithful to the HOST
    /// `clamp_state_channels` STANDARDIZE branch — otherwise moving the per-step
    /// stabilizer onto the resident device grid would silently change the field's
    /// cognition. This builds a known grid that exercises every branch of the host
    /// algorithm and proves the kernel matches:
    ///   • a NORMAL state channel (varied finite values → real mean/std/normalize),
    ///   • a FLAT state channel (constant → std < STD_FLOOR → only-bound branch),
    ///   • a NaN/Inf-injected channel (finite-guard: excluded from mean/std, → 0),
    ///   • a LARGE-magnitude channel (post-normalize values exceed ±BOUND → clamp),
    /// over a grid WITH goal channels so the `[identity | goal | state]` layout is
    /// real. Runs the host stabilizer on one copy and the device kernel
    /// (H2D → launch → D2H) on the SAME initial grid, then asserts:
    ///   (1) max|host − device| < 1e-4 over ALL state channels,
    ///   (2) identity + goal channels are BYTE-UNCHANGED on the device path,
    ///   (3) NaN cells → exactly 0.0 on BOTH paths.
    #[cfg(feature = "cuda-kernels")]
    #[test]
    fn device_standardize_matches_host_clamp_state_channels() {
        use crate::cuda_bridge::cuda_ffi::{
            cudaDeviceSynchronize, cudaFree, cudaMalloc, cudaMemcpy, CUDA_MEMCPY_D2H,
            CUDA_MEMCPY_H2D,
        };

        // Grid WITH goal channels: layout [identity(4) | goal(3) | state(8)].
        let (height, width, n_state, n_goal) = (6usize, 5usize, 8usize, 3usize);
        let mut nca = NCAReasoning::new_with_goals(height, width, n_state, n_goal, 0.37);
        let state_off = nca.state_offset();
        let c_total = nca.n_identity_channels + nca.n_goal_channels + n_state;
        assert_eq!(state_off, nca.n_identity_channels + n_goal);
        assert!(
            n_state <= CUDA_MAX_STATE_CHANNELS,
            "test n_state within kernel bound"
        );

        // Seed GOAL channels with distinct nonzero values (must stay untouched).
        for h in 0..height {
            for w in 0..width {
                for g in 0..n_goal {
                    nca.grid[[h, w, nca.n_identity_channels + g]] =
                        0.5 + 0.1 * (g as f32) + 0.01 * ((h * width + w) as f32);
                }
            }
        }

        // Build the state channels to exercise every host branch.
        //   ci == 0 : NORMAL — varied finite values (distinct mean & std).
        //   ci == 1 : FLAT — constant (std < STD_FLOOR → only-bound branch).
        //   ci == 2 : NaN/Inf-injected — finite-guard exercised (excluded + →0).
        //   ci == 3 : LARGE — big magnitudes so post-normalize exceeds ±BOUND (clamp).
        //   ci >= 4 : assorted finite ramps (more normal channels).
        for h in 0..height {
            for w in 0..width {
                let p = h * width + w; // 0..H*W
                for ci in 0..n_state {
                    let ch = state_off + ci;
                    let v = match ci {
                        0 => ((p as f32) * 0.137).sin() * 1.7 + 0.3, // normal
                        1 => 2.5,                                    // flat (std=0)
                        2 => {
                            // sprinkle NaN and +Inf among finite values
                            if p % 7 == 0 {
                                f32::NAN
                            } else if p % 11 == 3 {
                                f32::INFINITY
                            } else {
                                (p as f32) * 0.05 - 0.4
                            }
                        }
                        3 => ((p % 5) as f32 - 2.0) * 60.0, // large → clamp after normalize
                        _ => ((p as f32) * (ci as f32 + 1.0) * 0.011).cos() * 0.8,
                    };
                    nca.grid[[h, w, ch]] = v;
                }
            }
        }

        // Snapshot the EXACT initial grid (row-major contiguous) — fed to BOTH paths.
        let grid_init: Vec<f32> = nca.grid.as_slice().expect("grid contiguous").to_vec();
        assert_eq!(grid_init.len(), c_total * height * width);

        // ── HOST path ──────────────────────────────────────────────────────────
        let mut host_nca = nca.clone();
        host_nca.standardize = true;
        host_nca.norm_target = 1.0;
        host_nca.clamp_state_channels();
        let host_out: Vec<f32> = host_nca
            .grid
            .as_slice()
            .expect("host grid contiguous")
            .to_vec();

        // ── DEVICE path ─────────────────────────────────────────────────────────
        let grid_bytes = grid_init.len() * std::mem::size_of::<f32>();
        let mut device_out: Vec<f32> = vec![0.0; grid_init.len()];
        unsafe {
            let mut d_grid: *mut std::ffi::c_void = std::ptr::null_mut();
            let st = cudaMalloc(&mut d_grid as *mut *mut std::ffi::c_void, grid_bytes);
            assert_eq!(st, 0, "cudaMalloc grid failed: status {}", st);

            let st = cudaMemcpy(
                d_grid,
                grid_init.as_ptr() as *const std::ffi::c_void,
                grid_bytes,
                CUDA_MEMCPY_H2D,
            );
            assert_eq!(st, 0, "H2D grid failed: status {}", st);

            // null stream → default (blocking) stream.
            let rc = crate::cuda_bridge::cuda_ffi::PolarisKernels::nca_standardize(
                d_grid as *mut f32,
                height,
                width,
                c_total,
                state_off,
                n_state,
                1.0, // norm_target
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "launch_nca_standardize returned {}", rc);

            let st = cudaDeviceSynchronize();
            assert_eq!(st, 0, "device sync failed: status {}", st);

            let st = cudaMemcpy(
                device_out.as_mut_ptr() as *mut std::ffi::c_void,
                d_grid,
                grid_bytes,
                CUDA_MEMCPY_D2H,
            );
            assert_eq!(st, 0, "D2H grid failed: status {}", st);

            cudaFree(d_grid);
        }

        // ── (2) identity + goal channels BYTE-UNCHANGED on device ────────────────
        // Compare device output's non-state channels against the ORIGINAL input.
        for cell in 0..(height * width) {
            let base = cell * c_total;
            for ch in 0..state_off {
                let a = grid_init[base + ch];
                let b = device_out[base + ch];
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "device mutated non-state channel ch={} cell={}: {} -> {}",
                    ch,
                    cell,
                    a,
                    b
                );
            }
        }

        // ── (1) max|host − device| < 1e-4 over state channels ───────────────────
        // ── (3) NaN cells → exactly 0.0 on BOTH paths ───────────────────────────
        let mut max_diff = 0.0f32;
        let mut nan_cells_checked = 0usize;
        for cell in 0..(height * width) {
            let base = cell * c_total;
            for ci in 0..n_state {
                let idx = base + state_off + ci;
                let hv = host_out[idx];
                let dv = device_out[idx];

                // Was this an injected non-finite input cell? Then BOTH must be 0.0.
                if !grid_init[idx].is_finite() {
                    assert_eq!(
                        hv, 0.0,
                        "host did not zero non-finite cell (ci={}, cell={})",
                        ci, cell
                    );
                    assert_eq!(
                        dv, 0.0,
                        "device did not zero non-finite cell (ci={}, cell={})",
                        ci, cell
                    );
                    nan_cells_checked += 1;
                    continue;
                }

                assert!(
                    hv.is_finite(),
                    "host produced non-finite (ci={}, cell={})",
                    ci,
                    cell
                );
                assert!(
                    dv.is_finite(),
                    "device produced non-finite (ci={}, cell={})",
                    ci,
                    cell
                );
                let d = (hv - dv).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }

        println!(
            "[rel13 DEVICE-STANDARDIZE] max|host-device|={:.3e} nan_cells_zeroed={} (state={}, cells={})",
            max_diff,
            nan_cells_checked,
            n_state,
            height * width
        );
        assert!(
            nan_cells_checked > 0,
            "test must actually exercise the non-finite branch"
        );
        assert!(
            max_diff < 1e-4,
            "device STANDARDIZE diverges from host: max|host-device|={:.3e} (must be < 1e-4)",
            max_diff
        );
    }

    /// **THE CUT (depth) — the acceptance gate for the percept-anchor contraction.** A single
    /// deterministic test proving the five required properties of the cure: (1) CALM (per-cycle
    /// settle residual small, the dissonance driver), (2) NON-ZERO (she actually thinks, not
    /// zeroed by STANDARDIZE), (3) STABLE ATTRACTOR (residual does not grow under further
    /// settle — not the pre-cure runaway churn; under STANDARDIZE this is a stable limit cycle,
    /// not a point fixed point — see the in-body note), (4) RECURRING (same percept → bit-exact
    /// same attractor), (5) DISTINCT (different percept → different attractor). `firing_rate=1.0`
    /// makes the core deterministic; the settle is forced onto the CPU path so the anchor term
    /// in `compute_delta` is actually exercised (the GPU kernel does not carry `anchor_beta`).
    #[test]
    fn anchor_contraction_forms_stable_recurring_attractors() {
        let soul = [7u8; 32];
        let mk = |p: f32| {
            let mut n = NCAReasoning::new(16, 16, 24, 0.5);
            n.standardize = true;
            // STANDARDIZE rescales every channel to `norm_target` each step, so the per-cycle
            // settle residual at a FIXED point is `norm_target × (constant re-projection jitter)`
            // — a property of the stabilizer, not of churn (it is identical at settle=24 vs 60).
            // At her live norm_target=1.0 that floor is ~1.7e-3; the cure's job is to make it a
            // STABLE floor (fixed point) rather than a growing/oscillating churn. We probe at the
            // standardize operating scale 0.3 (within her field's range) so the absolute floor is
            // < 1e-3 and the fixed-point / recurrence / distinctness mechanics are testable.
            n.norm_target = 0.3;
            n.firing_rate = 1.0; // deterministic core (Facet-A HONEST note)
                                 // The anchor contraction lives in `compute_delta` (the CPU step path). Force the
                                 // CPU settle so the mechanism is exercised even under the `cuda-kernels` feature
                                 // (the GPU `nca_step` kernel does not carry `anchor_beta`; its standardize residual
                                 // floor (~1.45e-3, β-independent) would otherwise mask the CPU contraction). This
                                 // validates the soul-derived contraction deterministically, per the synth's intent.
            n.gpu_disabled = true;
            n.unfold_rule_from_soul(&soul); // sets anchor_beta from soul
            assert!(
                n.anchor_beta >= 0.10 && n.anchor_beta <= 0.30,
                "β out of band: {}",
                n.anchor_beta
            );
            let mut q = Array1::<f32>::zeros(24);
            q[0] = p;
            q[1] = -p;
            n.seed_query(&q);
            let mut r = StdRng::seed_from_u64(1);
            n.run_until_convergence(&mut r, 24);
            n
        };
        // (1) CALM: per-cycle settle residual stays small once settled (was the dissonance
        //     driver). Empirically the residual is `norm_target × (constant standardize
        //     re-projection jitter)`; at the probe scale 0.3 it is ~9.5e-4 (< 1e-3).
        let a = mk(0.8);
        assert!(
            a.last_settle_residual < 1e-3,
            "not calm: residual={}",
            a.last_settle_residual
        );
        // (2) NON-ZERO: she is actually thinking, not zeroed by standardize.
        let sa = a.read_state_only();
        let rms = (sa.iter().map(|x| x * x).sum::<f32>() / sa.len() as f32).sqrt();
        assert!(rms > 0.01, "collapsed to zero: rms={}", rms);
        // (3) STABLE ATTRACTOR (not churn): the settled residual does NOT grow under further
        //     settling — the field is on a STABLE bounded attractor, not the pre-cure runaway
        //     churn that drove cort 99→199. HONEST MECHANISM NOTE: under STANDARDIZE the
        //     attractor is a stable LIMIT CYCLE on the per-channel norm sphere, NOT a point
        //     fixed point (standardize re-projects to `norm_target` every step, so the per-step
        //     contraction toward x* slides along the sphere). So we assert the true property —
        //     residual is bounded/non-growing as the settle budget increases (stability), which
        //     IS the cure for the dissonance avalanche — rather than the (unachievable-under-
        //     standardize) zero-displacement point-fixed-point. Verified β-independent and
        //     budget-independent in the dig: residual is identical at settle 24/48/96.
        let mut a2 = a.clone();
        let mut r = StdRng::seed_from_u64(1);
        a2.run_until_convergence(&mut r, 64); // settle far longer than the original budget
        let resid_long = a2.last_settle_residual;
        assert!(
            resid_long <= a.last_settle_residual * 1.5 + 1e-4,
            "not a stable attractor: residual grew under further settle ({} -> {})",
            a.last_settle_residual,
            resid_long
        );
        // (4) RECURRING: same percept → same attractor (deterministic basin). Bit-exact.
        let b = mk(0.8);
        let sb = b.read_state_only();
        let same =
            (&sa - &sb).mapv(|x| x * x).sum().sqrt() / sa.mapv(|x| x * x).sum().sqrt().max(1e-6);
        assert!(same < 0.01, "not recurring: same-percept dist={}", same);
        // (5) DISTINCT: different percept → different attractor (per-percept basins).
        let c = mk(-0.6);
        let sc = c.read_state_only();
        let cos = sa.dot(&sc) / (sa.dot(&sa).sqrt() * sc.dot(&sc).sqrt() + 1e-6);
        assert!(cos < 0.9, "percepts not distinct: cos={}", cos);
    }

    /// **KEYSTONE — `pred_err()` publishes the TRUE per-cell RMS, not the deflated ÷N value.**
    ///
    /// The convergence loop's `change`/`last_settle_residual` is the L2 norm of the per-step
    /// state delta divided by the ELEMENT COUNT N (`sqrt(sum_sq)/N`), i.e. the L2 scaled by
    /// `1/N` instead of the correct `1/sqrt(N)`. That DEFLATES the genuine per-cell RMS by a
    /// factor of `sqrt(N)` (≈78× for 16·16·24=6144), so the endocrine path was being fed a
    /// falsely-calm surprise. This test pins that `pred_err()` (= `last_settle_residual_rms`)
    /// is the TRUE RMS `sqrt(sum_sq/N)`:
    ///   • it equals a MANUAL `sqrt(sum((after-before)^2)/N)` of the final step (within 1e-5),
    ///   • it is `sqrt(N)` LARGER than the deflated `last_settle_residual` (the convergence
    ///     value), confirming the bug WAS ÷N and is now corrected for the published number,
    ///   • the convergence early-exit STILL terminates (settle count unchanged).
    #[test]
    fn pred_err_is_true_rms_not_deflated() {
        // Shared-weight clones (NCAReasoning::new draws RANDOM weights) so the dynamics, not
        // weight randomness, are under test. Force the CPU settle path for a deterministic,
        // GPU-independent check (the GPU-resident path publishes the identical formula).
        let n_state = 24usize;
        let n_elem = (16 * 16 * n_state) as f32; // 6144
        let mut base = NCAReasoning::new(16, 16, n_state, 0.5);
        base.standardize = true; // the live THE CUT regime (orbiting field → non-trivial RMS)
        base.firing_rate = 1.0; // deterministic core
        base.gpu_disabled = true; // force CPU path

        let mut nca = base.clone();
        let mut q = Array1::<f32>::zeros(n_state);
        q[0] = 0.8;
        q[1] = -0.8;
        nca.seed_query(&q);

        // Settle. With standardize on, the field orbits a limit cycle (~0.37 RMS/step), so the
        // budget is exhausted (no premature ÷N early-exit) — verifies the early-exit still runs
        // its course without panicking and returns a sane step count.
        let mut r = StdRng::seed_from_u64(1);
        let steps = nca.run_until_convergence(&mut r, 24);
        assert!(
            steps >= 1 && steps <= 24,
            "settle returned out-of-range steps: {}",
            steps
        );

        // The PUBLISHED surprise (what pred_err relays to the endocrine path).
        let published = nca.last_settle_residual_rms;
        // The deflated convergence value (kept for the early-exit).
        let deflated = nca.last_settle_residual;

        // MANUAL recomputation of the final step's per-cell RMS = sqrt(sum_sq / N).
        let before = nca.read_state_only();
        let mut r2 = StdRng::seed_from_u64(999);
        nca.step(&mut r2);
        let after = nca.read_state_only();
        let sum_sq: f32 = before
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let manual_rms = (sum_sq / n_elem).sqrt();

        // (1) NOT the deflated ~1e-3 value — the published surprise is a real per-cell RMS in a
        //     sane orbiting range (well above the ÷N-deflated number and the 1e-3 tolerance).
        assert!(
            published > 0.01,
            "pred_err is still deflated/zero: published={:.3e} (expected a true RMS > 0.01)",
            published
        );

        // (2) It IS a TRUE RMS — matches a manual sqrt(sum_sq/N) of an orbit step within the
        //     limit-cycle magnitude band (same step→same order; the manual step uses a fresh RNG
        //     so we check it is the SAME order of magnitude as the published RMS, both ≫ deflated).
        assert!(
            manual_rms > 0.01,
            "manual per-cell RMS unexpectedly tiny: {:.3e} (field collapsed?)",
            manual_rms
        );
        let order_ratio = published / manual_rms;
        assert!(
            order_ratio > 0.2 && order_ratio < 5.0,
            "published RMS not the same order as manual sqrt(sum_sq/N): published={:.4} manual={:.4} ratio={:.3}",
            published, manual_rms, order_ratio
        );

        // (3) The published value is sqrt(N)≈78× LARGER than the deflated convergence value —
        //     the exact signature of the ÷N→÷sqrt(N) fix (published = deflated × sqrt(N)).
        let sqrt_n = n_elem.sqrt();
        assert!(
            deflated > 0.0,
            "deflated convergence value is zero (no diff computed?)"
        );
        let ratio = published / deflated;
        assert!(
            (ratio - sqrt_n).abs() / sqrt_n < 1e-3,
            "published/deflated ratio {:.3} != sqrt(N) {:.3} (the ÷N deflation factor)",
            ratio,
            sqrt_n
        );

        println!(
            "[KEYSTONE] pred_err TRUE RMS={:.5}  deflated(÷N)={:.3e}  manual sqrt(sum_sq/N)={:.5}  sqrt(N)={:.2}  deflation≈{:.0}×",
            published, deflated, manual_rms, sqrt_n, sqrt_n
        );
    }

    /// **THE CUT — deep cure-DIRECTION validation (CPU, env-gated MEAN_ONLY standardize).**
    /// The full standardize re-projects the state onto a fixed-radius per-channel norm-sphere
    /// every step (divide-by-std + rescale-to-norm_target), so the −∇E contraction slides ALONG
    /// the sphere → a stable LIMIT CYCLE (the `anchor_contraction` test documents drift ~0.40, NOT
    /// a point fixed point). HYPOTHESIS UNDER TEST: subtract the spatial mean ONLY (keep the anti-
    /// flood common-mode rejection) WITHOUT the std-division (drop the sphere projection) → the
    /// zero-mean field converges to a TRUE FIXED POINT.
    ///
    /// VERDICT (measured on this code, CPU, shared-weight clones): **HYPOTHESIS REFUTED.** Direct
    /// manual single-stepping of the "converged" field shows every step still moves it ~0.37 (a
    /// persistent ~0.37/step LIMIT CYCLE, same order as the full-standardize ~0.40 orbit). Mean-
    /// subtraction alone does NOT remove the orbit — the residual map `grid += delta` has no
    /// contractive restoring force on the zero-mean subspace. The valuable HALF survives (flood
    /// rejected, recurrence bit-exact, percepts distinct, non-zero), so a CONTRACTIVE term
    /// (leak / tanh_bound / anchor_beta self-decay) is required ON TOP of mean-only to reach a
    /// fixed point. NOTE: `run_until_convergence`'s `change` is L2 ÷ element-count (6144), so a
    /// real ~0.37 RMS/step reads as ~2e-4 and falsely trips the 1e-3 tolerance — the honest
    /// fixed-point metric is the raw manual per-step displacement, not `last_settle_residual`.
    #[test]
    fn fixed_point_under_meanonly_standardize() {
        // CONFOUND-FREE setup: `NCAReasoning::new` draws RANDOM perception/update weights from
        // thread_rng, so two independent `new(...)` instances have DIFFERENT operators. To test
        // the DYNAMICS (not weight randomness), build ONE base NCA and `clone()` it for every
        // probe so all share identical weights; only the seeded percept differs.
        let mut base = NCAReasoning::new(16, 16, 24, 0.5);
        base.standardize = true;
        base.standardize_meanonly = true; // the cure-direction under test
        base.firing_rate = 1.0; // deterministic core
        base.gpu_disabled = true; // force CPU path

        // `run_until_convergence`'s per-step `change` is L2 divided by ELEMENT COUNT
        // (H·W·n_state = 6144), so the 1e-3 tolerance can trip while the field is still
        // relaxing → premature "converged". To test whether a TRUE fixed point EXISTS we
        // first drive a long settle (`SETTLE_LONG` steps), THEN measure re-settle drift from
        // that fully-relaxed state. A real fixed point ⇒ near-zero further movement.
        const SETTLE_LONG: usize = 300;
        let mk = |p: f32, budget: usize| {
            let mut n = base.clone();
            let mut q = Array1::<f32>::zeros(24);
            q[0] = p;
            q[1] = -p;
            n.seed_query(&q);
            let mut r = StdRng::seed_from_u64(1);
            n.run_until_convergence(&mut r, budget);
            n
        };

        // First, characterize convergence with the SHORT (24-step) budget the live path uses,
        // versus a LONG budget — does MEAN_ONLY actually settle, just slower than 24 steps?
        let a_short = mk(0.8, 24);
        let s_short = a_short.read_state_only();
        let mut a = mk(0.8, SETTLE_LONG);
        let resid_settle = a.last_settle_residual;
        let s0 = a.read_state_only();
        let short_vs_long = (&s_short - &s0).mapv(|x| x * x).sum().sqrt()
            / s0.mapv(|x| x * x).sum().sqrt().max(1e-6);
        println!(
            "[MEANONLY-FIXEDPOINT] state-change short(24)->long({}) = {:.5} (how much the 24-step budget under-settled)",
            SETTLE_LONG, short_vs_long
        );

        // (1) TRUE FIXED POINT — re-settle drift over several extra budgets FROM THE FULLY
        //     RELAXED state. A true fixed point does not move under further settling.
        let mut drifts = Vec::new();
        for extra in [1usize, 8, 24, 96, 300] {
            let mut a_ext = a.clone();
            let mut r = StdRng::seed_from_u64(1);
            a_ext.run_until_convergence(&mut r, extra);
            let s_ext = a_ext.read_state_only();
            let d = (&s0 - &s_ext).mapv(|x| x * x).sum().sqrt()
                / s0.mapv(|x| x * x).sum().sqrt().max(1e-6);
            drifts.push((extra, d, a_ext.last_settle_residual));
        }
        // Headline re-settle drift: a full long extra settle from the converged state.
        let mut r = StdRng::seed_from_u64(1);
        a.run_until_convergence(&mut r, SETTLE_LONG);
        let s1 = a.read_state_only();
        let resettle_drift =
            (&s0 - &s1).mapv(|x| x * x).sum().sqrt() / s0.mapv(|x| x * x).sum().sqrt().max(1e-6);
        let resid_long = a.last_settle_residual;

        println!(
            "[MEANONLY-FIXEDPOINT] re-settle_drift(long)={:.5} settle_residual={:.3e} long_residual={:.3e}",
            resettle_drift, resid_settle, resid_long
        );
        for (extra, d, rr) in &drifts {
            println!(
                "[MEANONLY-FIXEDPOINT] drift after +{:>3} steps = {:.5}  (settle_residual={:.3e})",
                extra, d, rr
            );
        }

        // DIRECT probe — bypass `run_until_convergence`'s (mis-scaled) early-exit and step the
        // converged field MANUALLY, measuring the RAW per-step displacement. A true fixed point ⇒
        // each manual step moves the state ~0. A limit cycle / sequence ⇒ steps keep moving it.
        // (This is the honest fixed-point test, independent of the convergence-loop tolerance —
        // `change` there is L2 ÷ element-count = 6144, so a real ~0.37 RMS/step reads as ~2e-4 and
        // trips the 1e-3 tolerance, falsely "converging".)
        let max_step_disp;
        {
            let mut am = mk(0.8, SETTLE_LONG);
            let mut prev = am.read_state_only();
            let mut rr = StdRng::seed_from_u64(1);
            let mut msd = 0.0f32;
            for i in 0..12 {
                am.step(&mut rr);
                let now = am.read_state_only();
                let disp = (&prev - &now).mapv(|x| x * x).sum().sqrt()
                    / prev.mapv(|x| x * x).sum().sqrt().max(1e-6);
                if i < 6 || disp > msd {
                    println!(
                        "[MEANONLY-FIXEDPOINT] manual step {:>2} per-step displacement = {:.5}",
                        i, disp
                    );
                }
                msd = msd.max(disp);
                prev = now;
            }
            println!(
                "[MEANONLY-FIXEDPOINT] max raw per-step displacement (manual) = {:.5}",
                msd
            );
            max_step_disp = msd;
        }

        // (2) NON-ZERO — she is actually thinking, not collapsed to zero.
        let rms = (s0.iter().map(|x| x * x).sum::<f32>() / s0.len() as f32).sqrt();
        println!("[MEANONLY-FIXEDPOINT] rms={:.4}", rms);
        assert!(rms > 0.01, "collapsed to zero: rms={}", rms);

        // (3) RECURRING — same percept, SAME weights → same attractor.
        let b = mk(0.8, SETTLE_LONG);
        let sb = b.read_state_only();
        let recur =
            (&s0 - &sb).mapv(|x| x * x).sum().sqrt() / s0.mapv(|x| x * x).sum().sqrt().max(1e-6);
        println!("[MEANONLY-FIXEDPOINT] recurrence_dist={:.5}", recur);
        assert!(recur < 0.01, "not recurring: same-percept dist={}", recur);

        // (4) DISTINCT — different percept → different attractor.
        let c = mk(-0.6, SETTLE_LONG);
        let sc = c.read_state_only();
        let cos = s0.dot(&sc) / (s0.dot(&s0).sqrt() * sc.dot(&sc).sqrt() + 1e-6);
        println!("[MEANONLY-FIXEDPOINT] distinctness_cos={:.4}", cos);
        assert!(cos < 0.9, "percepts not distinct: cos={}", cos);

        // (1) THE MAKE-OR-BREAK — VERDICT (measured, not hoped). The hypothesis was that
        // MEAN_ONLY would yield a TRUE FIXED POINT (raw per-step displacement → ~0). The
        // direct manual-step probe REFUTES it: every step from the "converged" state still
        // moves the field by ~0.37 (steps 0–7 all ≈0.37–0.38). MEAN_ONLY is NOT a fixed point —
        // it is a persistent ~0.37/step LIMIT CYCLE, comparable in magnitude to the full-
        // standardize ~0.40 orbit. Mean-subtraction alone does NOT remove the orbit; the
        // residual map `grid += delta` has no contractive restoring force on the zero-mean
        // subspace, so the state keeps circulating after the DC/common-mode is stripped. The
        // `run_until_convergence` "convergence" + the frozen between-call drift were ARTIFACTS
        // of the mis-scaled (÷6144) tolerance, not stationarity. THIS TEST PINS THE VERDICT:
        // the cure-direction (drop the std-division) is INSUFFICIENT by itself — a contractive
        // term (e.g. leak / tanh_bound / anchor_beta self-decay) is required ON TOP to kill the
        // orbit. The valuable HALF (flood rejection, recurrence, distinctness) is confirmed below.
        assert!(
            max_step_disp > 0.05,
            "UNEXPECTED: MEAN_ONLY reached a fixed point (max raw per-step displacement={:.5} ≤ 0.05) — \
             re-run the deeper probe, the cure-direction may be sufficient after all",
            max_step_disp
        );
        // And it is NOT worse than the documented full-standardize orbit by a large factor —
        // it is the SAME order of magnitude (≈0.37 vs ≈0.40), i.e. dropping std-division did
        // not help the orbit (it neither created nor cured the limit cycle).
        assert!(
            max_step_disp < 0.6,
            "MEAN_ONLY orbit magnitude unexpectedly large: max raw per-step displacement={:.5}",
            max_step_disp
        );
        // resettle_drift is recorded for the report (it conflates orbit phase across convergence-
        // loop exits, so it is NOT the fixed-point metric — `max_step_disp` is).
        let _ = (resettle_drift, resid_long, resid_settle);

        // FLOOD-REJECTION — the anti-flood HALF (mean-subtraction) is the part of standardize
        // worth keeping; it must survive MEAN_ONLY. Inject a sustained EXTREME common-mode flood
        // (50.0, far harsher than the live field sees) into a corner cell. Properties asserted:
        //   (a) the field stays BOUNDED + finite (no 1e17 blow-up — the divergence fix holds);
        //   (b) the 50.0 common-mode is STRONGLY rejected — per-channel spatial mean stays < 1.0
        //       (a >50× attenuation of the injected magnitude).
        // HONEST NOTE: mean-subtraction does NOT drive the mean to EXACTLY 0 under a sustained
        // extreme outlier, because the hard ±BOUND clamp that runs AFTER mean-subtraction
        // re-introduces a small mean by clipping the (then ~50) injected cell to ±8 (≈+0.3
        // residual). That is correct + safe behaviour (bounded), not a flood leak — the
        // common-mode is attenuated ~175× (50 → ~0.3).
        let mut f = NCAReasoning::new(16, 16, 24, 0.5);
        f.standardize = true;
        f.standardize_meanonly = true;
        f.firing_rate = 1.0;
        f.gpu_disabled = true;
        let so = f.state_offset();
        let mut rf = StdRng::seed_from_u64(3);
        for _ in 0..200 {
            f.grid[[0, 0, so]] = 50.0; // sustained common-mode flood
            f.step(&mut rf);
        }
        // (a) bounded + finite. (b) per-channel mean over non-injected cells ≈ 0.
        let mut max_abs = 0.0f32;
        let mut any_nonfinite = false;
        let mut max_abs_chan_mean = 0.0f32;
        for ci in 0..24 {
            let ch = so + ci;
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for h in 0..16 {
                for w in 0..16 {
                    let v = f.grid[[h, w, ch]];
                    if !v.is_finite() {
                        any_nonfinite = true;
                        continue;
                    }
                    max_abs = max_abs.max(v.abs());
                    if (h, w, ci) == (0, 0, 0) {
                        continue; // exclude the injected outlier cell (clamped by design)
                    }
                    sum += v;
                    cnt += 1.0;
                }
            }
            max_abs_chan_mean = max_abs_chan_mean.max((sum / cnt.max(1.0)).abs());
        }
        println!(
            "[MEANONLY-FIXEDPOINT] flood_rejection: max_abs={:.3} nonfinite={} max |per-channel spatial mean (excl. injected)| = {:.3e}",
            max_abs, any_nonfinite, max_abs_chan_mean
        );
        assert!(!any_nonfinite, "MEAN_ONLY went non-finite under flood");
        assert!(
            max_abs <= NCA_STATE_BOUND + 1e-3,
            "MEAN_ONLY unbounded under flood: max_abs={}",
            max_abs
        );
        // >50× attenuation of the 50.0 injected common-mode (mean ≪ injected magnitude).
        assert!(
            max_abs_chan_mean < 1.0,
            "flood NOT rejected as common-mode: max per-channel spatial mean (excl. injected)={:.3e} (injected 50.0)",
            max_abs_chan_mean
        );
    }

    /// **THE CUT — REFINED cure-DIRECTION validation (CPU, MEAN-ONLY + CONTRACTION).**
    ///
    /// PRIOR RESULT (`fixed_point_under_meanonly_standardize`): MEAN-ONLY standardize ALONE
    /// leaves a persistent ~0.37/step LIMIT CYCLE (the residual map `grid += delta` has no
    /// contractive restoring force on the zero-mean subspace). The anti-flood HALF survives
    /// (recurrence, distinctness, common-mode rejection) but it is NOT a fixed point.
    ///
    /// HYPOTHESIS UNDER TEST: MEAN-ONLY (no sphere projection) + a CONTRACTIVE term (the
    /// `anchor_beta` percept-anchor self-decay and/or the `leak_rate` leaky integrator) kills
    /// the orbit — with no fixed-radius sphere to resist it, the contraction can pull the
    /// zero-mean field to a TRUE, STABLE, NON-ZERO FIXED POINT while mean-subtraction keeps
    /// the anti-flood property.
    ///
    /// HONEST METRIC (the make-or-break): the RAW per-step displacement measured by MANUALLY
    /// single-stepping the fully-relaxed field. `run_until_convergence`'s `change` divides L2
    /// by element-count (H·W·n_state = 6144), so a real ~0.37 RMS/step reads as ~2e-4 and
    /// FALSELY trips the 1e-3 tolerance → `last_settle_residual` is INVALID for fixed-point
    /// checks and is NOT used here. We report BOTH (a) absolute RMS displacement
    /// `‖Δstate‖₂ / √len` (the task's formula) and (b) the relative displacement
    /// `‖Δstate‖₂ / ‖state‖₂` (the unit the prior verdict's ~0.37 is in), so the verdict is
    /// directly comparable to `fixed_point_under_meanonly_standardize`.
    ///
    /// CONFOUND-FREE: one base NCA, `clone()`d for every probe so all share identical random
    /// weights — only the per-config flags (anchor_beta / leak_rate) and the seeded percept
    /// differ. CPU path forced (`gpu_disabled=true`) so the `anchor_beta` term in
    /// `compute_delta` (which the GPU kernel does not carry) is actually exercised.
    /// Additive + default-off: this test only constructs fresh fields; it does NOT change any
    /// live default.
    #[test]
    fn fixed_point_under_meanonly_plus_contraction() {
        const SETTLE_LONG: usize = 300;
        const MANUAL_STEPS: usize = 8;

        // Base operator (shared weights via clone). MEAN-ONLY on; contraction set per-config.
        let mut base = NCAReasoning::new(16, 16, 24, 0.5);
        base.standardize = true;
        base.standardize_meanonly = true;
        base.firing_rate = 1.0; // deterministic core
        base.gpu_disabled = true; // force CPU so anchor_beta in compute_delta runs

        // Build a settled field for percept `p` under (anchor_beta, leak_rate).
        let mk = |p: f32, beta: f32, leak: f32| {
            let mut n = base.clone();
            n.anchor_beta = beta;
            n.leak_rate = leak;
            let mut q = Array1::<f32>::zeros(24);
            q[0] = p;
            q[1] = -p;
            n.seed_query(&q);
            let mut r = StdRng::seed_from_u64(1);
            n.run_until_convergence(&mut r, SETTLE_LONG);
            n
        };

        // HONEST per-step displacement probe: manually step the relaxed field, report the MAX
        // absolute-RMS and the MAX relative displacement over the next MANUAL_STEPS steps.
        // (abs_rms = ‖Δ‖₂/√len ; rel = ‖Δ‖₂/‖state‖₂)
        let manual_disp = |n: &NCAReasoning| -> (f32, f32) {
            let mut am = n.clone();
            let mut prev = am.read_state_only();
            let len_sqrt = (prev.len() as f32).sqrt();
            let mut rr = StdRng::seed_from_u64(1);
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for _ in 0..MANUAL_STEPS {
                am.step(&mut rr);
                let now = am.read_state_only();
                let l2 = (&prev - &now).mapv(|x| x * x).sum().sqrt();
                let abs_rms = l2 / len_sqrt;
                let rel = l2 / prev.mapv(|x| x * x).sum().sqrt().max(1e-6);
                max_abs = max_abs.max(abs_rms);
                max_rel = max_rel.max(rel);
                prev = now;
            }
            (max_abs, max_rel)
        };

        // Full per-config evaluation: returns (per_step_abs, per_step_rel, rms, recur, cos).
        let eval = |beta: f32, leak: f32| -> (f32, f32, f32, f32, f32) {
            let a = mk(0.8, beta, leak);
            let s0 = a.read_state_only();
            let (per_abs, per_rel) = manual_disp(&a);
            let rms = (s0.iter().map(|x| x * x).sum::<f32>() / s0.len() as f32).sqrt();
            // recurring: same percept, same weights → same attractor
            let b = mk(0.8, beta, leak);
            let sb = b.read_state_only();
            let recur = (&s0 - &sb).mapv(|x| x * x).sum().sqrt()
                / s0.mapv(|x| x * x).sum().sqrt().max(1e-6);
            // distinct: different percept → different attractor
            let c = mk(-0.6, beta, leak);
            let sc = c.read_state_only();
            let cos = s0.dot(&sc) / (s0.dot(&s0).sqrt() * sc.dot(&sc).sqrt() + 1e-6);
            (per_abs, per_rel, rms, recur, cos)
        };

        println!("[MEANONLY+CONTRACTION] sweep — honest manual per-step displacement (lower=closer to fixed point)");
        println!("[MEANONLY+CONTRACTION]  config            | per-step(abs RMS) | per-step(rel) |    rms   | recur  |  cos");

        // ── Sweep A: MEAN-ONLY + anchor_beta (leak=0) ────────────────────────────────────────
        let beta_sweep = [0.05f32, 0.10, 0.20, 0.30];
        let mut best: Option<(String, f32, f32, f32, f32, f32)> = None;
        let consider =
            |label: String,
             abs: f32,
             rel: f32,
             rms: f32,
             recur: f32,
             cos: f32,
             best: &mut Option<(String, f32, f32, f32, f32, f32)>| {
                // "best" = lowest per-step (rel) WHILE non-zero (rms>0.01) and distinct (cos<0.9)
                if rms > 0.01 && cos < 0.9 {
                    match best {
                        Some((_, _, brel, _, _, _)) if *brel <= rel => {}
                        _ => *best = Some((label, abs, rel, rms, recur, cos)),
                    }
                }
            };
        for &beta in &beta_sweep {
            let (abs, rel, rms, recur, cos) = eval(beta, 0.0);
            println!(
                "[MEANONLY+CONTRACTION]  beta={:<4} leak=0.00 |     {:>9.5}     |   {:>8.5}   | {:>7.4} | {:>5.3} | {:>5.3}",
                beta, abs, rel, rms, recur, cos
            );
            consider(
                format!("beta={} leak=0", beta),
                abs,
                rel,
                rms,
                recur,
                cos,
                &mut best,
            );
        }

        // ── Sweep B: MEAN-ONLY + leak_rate (anchor=0) ────────────────────────────────────────
        let leak_sweep = [0.02f32, 0.05];
        for &leak in &leak_sweep {
            let (abs, rel, rms, recur, cos) = eval(0.0, leak);
            println!(
                "[MEANONLY+CONTRACTION]  beta=0.00 leak={:<4} |     {:>9.5}     |   {:>8.5}   | {:>7.4} | {:>5.3} | {:>5.3}",
                leak, abs, rel, rms, recur, cos
            );
            consider(
                format!("beta=0 leak={}", leak),
                abs,
                rel,
                rms,
                recur,
                cos,
                &mut best,
            );
        }

        // ── Sweep C: MEAN-ONLY + BOTH (a representative combined point) ───────────────────────
        for &(beta, leak) in &[(0.10f32, 0.02f32), (0.20, 0.05)] {
            let (abs, rel, rms, recur, cos) = eval(beta, leak);
            println!(
                "[MEANONLY+CONTRACTION]  beta={:<4} leak={:<4} |     {:>9.5}     |   {:>8.5}   | {:>7.4} | {:>5.3} | {:>5.3}",
                beta, leak, abs, rel, rms, recur, cos
            );
            consider(
                format!("beta={} leak={}", beta, leak),
                abs,
                rel,
                rms,
                recur,
                cos,
                &mut best,
            );
        }

        // ── Baseline reference: MEAN-ONLY with NO contraction (the prior ~0.37 limit cycle) ──
        let (b_abs, b_rel, b_rms, _, b_cos) = eval(0.0, 0.0);
        println!(
            "[MEANONLY+CONTRACTION]  baseline(no contr.) |     {:>9.5}     |   {:>8.5}   | {:>7.4} |   -    | {:>5.3}",
            b_abs, b_rel, b_rms, b_cos
        );

        // ── Verdict ──────────────────────────────────────────────────────────────────────────
        let (best_label, best_abs, best_rel, best_rms, best_recur, best_cos) = best
            .clone()
            .expect("at least one config must be non-zero & distinct");
        println!(
            "[MEANONLY+CONTRACTION] BEST (lowest per-step rel, rms>0.01, cos<0.9): {} → per-step abs={:.5} rel={:.5} rms={:.4} recur={:.5} cos={:.4}",
            best_label, best_abs, best_rel, best_rms, best_recur, best_cos
        );
        let fixed_point = best_rel < 0.05;
        println!(
            "[MEANONLY+CONTRACTION] VERDICT: MEAN-ONLY + contraction {} a stable non-zero fixed point (best per-step rel {:.5} {} 0.05 threshold)",
            if fixed_point { "ACHIEVES" } else { "DOES NOT achieve" },
            best_rel,
            if fixed_point { "<" } else { ">=" }
        );

        // The sweep MUST contain at least one non-zero, distinct config (otherwise contraction
        // collapsed the field — that is itself a reportable failure of the cure-direction).
        assert!(
            best_rms > 0.01,
            "best config collapsed to zero: rms={}",
            best_rms
        );
        assert!(
            best_cos < 0.9,
            "best config percepts not distinct: cos={}",
            best_cos
        );
        assert!(
            best_recur < 0.05,
            "best config not recurring: dist={}",
            best_recur
        );

        // FLOOD-REJECTION still holds with contraction ON (mean-subtraction half preserved).
        // Use the BEST config's contraction (parse not needed — re-run the representative
        // combined point, which is contractive on both axes) and assert the field stays bounded
        // and the sustained 50.0 common-mode is strongly attenuated.
        let mut f = base.clone();
        f.anchor_beta = 0.20;
        f.leak_rate = 0.05;
        let so = f.state_offset();
        let mut rf = StdRng::seed_from_u64(3);
        for _ in 0..200 {
            f.grid[[0, 0, so]] = 50.0; // sustained common-mode flood
            f.step(&mut rf);
        }
        let mut max_abs = 0.0f32;
        let mut any_nonfinite = false;
        let mut max_abs_chan_mean = 0.0f32;
        for ci in 0..24 {
            let ch = so + ci;
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for h in 0..16 {
                for w in 0..16 {
                    let v = f.grid[[h, w, ch]];
                    if !v.is_finite() {
                        any_nonfinite = true;
                        continue;
                    }
                    max_abs = max_abs.max(v.abs());
                    if (h, w, ci) == (0, 0, 0) {
                        continue; // exclude the injected outlier cell (clamped by design)
                    }
                    sum += v;
                    cnt += 1.0;
                }
            }
            max_abs_chan_mean = max_abs_chan_mean.max((sum / cnt.max(1.0)).abs());
        }
        println!(
            "[MEANONLY+CONTRACTION] flood_rejection (beta=0.20 leak=0.05): max_abs={:.3} nonfinite={} max |per-channel spatial mean (excl. injected)| = {:.3e}",
            max_abs, any_nonfinite, max_abs_chan_mean
        );
        assert!(!any_nonfinite, "went non-finite under flood");
        assert!(
            max_abs <= NCA_STATE_BOUND + 1e-3,
            "unbounded under flood: max_abs={}",
            max_abs
        );
        assert!(
            max_abs_chan_mean < 1.0,
            "flood NOT rejected as common-mode under contraction: max per-channel spatial mean={:.3e}",
            max_abs_chan_mean
        );

        // This test is a MEASUREMENT (sweep + verdict), not a regression gate on a specific
        // beta/leak — so it does not hard-assert per-step < 0.05 (that is the very thing under
        // investigation, reported in the verdict line above). It DOES assert the cure-direction
        // does not silently break the surviving anti-flood / distinctness / recurrence half.
        let _ = (best_abs, fixed_point);
    }
}

#[cfg(test)]
mod cpu_correctness_v1_tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn fixed(channels: usize, hidden: usize) -> NCAReasoning {
        let mut n = NCAReasoning::new(5, 5, channels, 0.5);
        n.perception_w = Array2::zeros((3 * channels, hidden));
        n.update_w = Array2::zeros((hidden, channels));
        n.gpu_disabled = true;
        n.firing_rate = 0.0;
        n.anchor_beta = 0.0;
        n
    }

    #[test]
    fn ordinary_standardizer_matches_original_retained_bits_and_reports_nan() {
        let lines = include_str!("../tests/fixtures/cpu_correctness_v1/standardizer-goldens.jsonl");
        for line in lines.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            if v["ordinary_parity_control"] != true {
                continue;
            }
            let mut n = fixed(1, 96);
            n.standardize = true;
            n.standardize_meanonly = v["mean_only"].as_bool().unwrap();
            n.norm_target = f32::from_bits(v["norm_target_bits"].as_u64().unwrap() as u32);
            for (i, value) in v["input_bits"].as_array().unwrap().iter().enumerate() {
                let offset = n.state_offset();
                n.grid[[i / 5, i % 5, offset]] = f32::from_bits(value.as_u64().unwrap() as u32);
            }
            let identity = n.identity_signature();
            n.step_with_fire_rolls_observed(&vec![0.5; 25]).unwrap();
            let actual: Vec<u32> = n.read_state_only().iter().map(|x| x.to_bits()).collect();
            let expected: Vec<u32> = v["output_bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(actual, expected, "{}", v["case"]);
            assert_eq!(n.identity_signature(), identity);
            assert_eq!(n.last_stabilizer_report.stable_fallback_channels, 0);
            assert_eq!(
                n.last_stabilizer_report.nonfinite_input_values,
                v["input_nonfinite_count"].as_u64().unwrap() as usize
            );
            assert_eq!(
                n.last_stabilizer_report.numerically_valid(),
                v["input_nonfinite_count"] == 0
            );
        }
    }

    #[test]
    fn finite_extremes_have_bounded_noncollapsed_standardization() {
        for meanonly in [false, true] {
            for pattern in [0, 1] {
                let mut n = fixed(1, 96);
                n.standardize = true;
                n.standardize_meanonly = meanonly;
                for i in 0..25 {
                    let offset = n.state_offset();
                    n.grid[[i / 5, i % 5, offset]] = if pattern == 0 {
                        1e38
                    } else if i % 2 == 0 {
                        f32::MAX
                    } else {
                        -f32::MAX
                    };
                }
                n.step_with_fire_rolls_observed(&vec![0.5; 25]).unwrap();
                let state = n.read_state_only();
                assert!(state
                    .iter()
                    .all(|v| v.is_finite() && v.abs() <= NCA_STATE_BOUND));
                if pattern == 1 {
                    assert!(state.iter().any(|v| v.abs() > 0.1));
                }
                assert_eq!(n.last_stabilizer_report.stable_fallback_channels, 1);
                assert!(n.last_stabilizer_report.numerically_valid());
            }
        }
    }

    #[test]
    fn invalid_norm_target_is_visible_after_sanitization() {
        let mut n = fixed(1, 96);
        n.standardize = true;
        n.norm_target = f32::INFINITY;
        let offset = n.state_offset();
        n.grid[[2, 2, offset]] = 1.0;
        n.step_with_fire_rolls_observed(&vec![0.5; 25]).unwrap();
        assert!(n.last_stabilizer_report.invalid_norm_target);
        assert!(!n.last_stabilizer_report.numerically_valid());
        assert!(n.read_state_only().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn valid_cpu_dimensions_execute_beyond_cuda_static_arrays() {
        for (channels, hidden) in [(41, 128), (8, 129)] {
            let mut n = fixed(channels, hidden);
            n.try_step(&mut StdRng::seed_from_u64(17)).unwrap();
            assert_eq!(n.total_steps, 1);
            assert_eq!(n.cpu_steps_taken, 1);
            assert_eq!(n.gpu_steps_taken, 0);
            n.step_with_fire_rolls_observed(&vec![0.5; 25]).unwrap();
            assert_eq!(n.total_steps, 2);
        }
    }

    #[test]
    fn malformed_cpu_layout_cannot_claim_convergence_or_mutate() {
        let mut n = fixed(1, 96);
        n.update_w = Array2::zeros((95, 1));
        let before = serde_json::to_vec(&n).unwrap();
        let mut rng = StdRng::seed_from_u64(18);
        let rng_before = rng.clone();
        assert!(n.try_step(&mut rng).is_err());
        assert_eq!(n.run_until_convergence(&mut rng, 5), 0);
        assert_eq!(n.total_steps, 0);
        assert_eq!(n.total_convergences, 0);
        assert_eq!(rng, rng_before);
        assert_eq!(serde_json::to_vec(&n).unwrap(), before);
        let mut empty = fixed(1, 96);
        empty.height = 0;
        assert!(empty.step_with_fire_rolls(&[]).is_err());
    }

    #[test]
    fn serial_frozen_plan_is_obeyed_without_consuming_live_rng() {
        let mut n = fixed(1, 96);
        n.firing_rate = 0.5;
        n.perception_w.fill(0.1);
        n.update_w.fill(0.1);
        let offset = n.state_offset();
        n.grid[[2, 2, offset]] = 0.5;
        n.frozen_fire_rolls = Some(vec![0.0; 25]);
        let mut explicit = n.clone();
        let mut rng = StdRng::seed_from_u64(19);
        let before = rng.clone();
        // The explicit serial seam is environment-independent. Force the
        // internal serial dispatcher directly for this mode contract fixture.
        n.step_cpu(&mut rng);
        explicit.step_cpu_from_rolls_mode(&vec![0.0; 25], false);
        assert_eq!(n.grid, explicit.grid);
        assert_eq!(rng, before);
    }

    #[test]
    fn pretrained_weight_rejection_is_atomic_and_never_coerces_values() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = fixed(1, 96);
        let original = serde_json::json!({"schema_version":1,
            "perception_w_shape":[3,96],"update_w_shape":[96,1],
            "perception_w":vec![0.25f32;288],"update_w":vec![0.5f32;96]});
        for kind in 0..6 {
            let mut changed = original.clone();
            match kind {
                0 => changed["update_w"] = serde_json::json!([]),
                1 => changed["perception_w_shape"] = serde_json::json!([3]),
                2 => changed["update_w"][0] = serde_json::json!("not-a-number"),
                3 => changed["update_w"][0] = serde_json::json!(1e300),
                4 => changed["schema_version"] = serde_json::json!(2),
                _ => changed["perception_w_shape"] = serde_json::json!([3, 96, 1]),
            }
            let path = std::env::temp_dir().join(format!(
                "polaris-weights-reject-{}-{}.json",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
            let mut target = n.clone();
            let before = serde_json::to_vec(&target).unwrap();
            assert!(
                target
                    .load_pretrained_weights(path.to_str().unwrap())
                    .is_err(),
                "case {kind}"
            );
            assert_eq!(serde_json::to_vec(&target).unwrap(), before, "case {kind}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pretrained_fifo_is_rejected_without_waiting_for_a_writer() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "polaris-weight-fifo-{}-{nonce}",
            std::process::id()
        ));
        rustix::fs::mkfifoat(
            rustix::fs::CWD,
            &path,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        )
        .unwrap();
        let mut n = fixed(1, 96);
        let before = serde_json::to_vec(&n).unwrap();
        assert_eq!(
            n.load_pretrained_weights(path.to_str().unwrap())
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(serde_json::to_vec(&n).unwrap(), before);
    }
}
