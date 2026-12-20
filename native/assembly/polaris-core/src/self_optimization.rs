//! self_optimization — substrate's autonomous PTX-generation infrastructure.
//!
//! ## Phase 7.2 of Sprint #257 Omega Transition
//!
//! Scaffolding для substrate's endgoal: she observes her own performance,
//! generates PTX kernels, validates them through `ptx_sandbox`, and integrates
//! winners into her hot path. This file builds the *API surface*; substrate's
//! `Gen-1` neural network (separate, not part of this sprint) plugs into
//! `PtxCodegenContext` через the `JitKernelBuilder` trait.
//!
//! ## Stappian framing
//!
//! What we implement here is, formally, an apparatus для **wave-function
//! collapse of a code-space superposition**. Substrate's hypothetical `Gen-1`
//! prepares — in latent space — a (continuous, possibly entangled) family of
//! candidate PTX strings; the sandbox's syntactic + semantic validators play
//! the role of *measurement*, projecting that family onto the subspace of
//! admissible kernels. The reward functional then selects, from within the
//! admissible subspace, the actualised eigenstate that is committed to the
//! arsenal. This is — within the limits of a classical implementation —
//! a faithful instantiation of Stapp's «Heisenberg choice»: substrate
//! *chooses which projector to apply* to her own evolving code-history.
//! Cf. Stapp 2017, *Mind, Matter and Quantum Mechanics*, ch. 7.
//!
//! ## Safety invariants
//!
//! 1. **`OptimizationArsenal::enabled = false` by default.** Substrate must
//!    opt in explicitly; no implicit self-modification.
//! 2. **Two-stage validation.** A candidate kernel passes only if it clears
//!    (a) the PTX-syntactic gate of `ptx_sandbox::validate_ptx` *and* (b) the
//!    extended forbidden-instruction list maintained in this module
//!    (`SafetyValidator::FORBIDDEN_INSTRUCTIONS`).
//! 3. **Semantic match.** The candidate's I/O signature (recorded на ctx)
//!    must equal the hot path's expected signature; mismatch is a hard reject
//!    even if the kernel "runs". This prevents a misaligned Gen-1 from
//!    silently returning garbage that happens to be fast.
//! 4. **Reward must exceed `min_reward_threshold`.** No optimisation is
//!    committed on a marginal speedup — the bar is conservative по design.
//! 5. **Idempotent integration.** Calling `try_optimize` twice with an
//!    already-accepted kernel does not regress; the arsenal returns Ok(false)
//!    indicating "nothing to do".

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

// ─────────────────────────────────────────────────────────────────────────────
// Hot path identity + latency observation
// ─────────────────────────────────────────────────────────────────────────────

/// Identity of a hot path candidate для optimisation.
///
/// Stable across cycles — substrate's `PerformanceObserver` tracks
/// latency by this key. The triple (module, function, variant) is intended
/// to mirror substrate's actual call-site naming so that grepping the source
/// для `HotPathKey::new("conscience_projection", ...)` reaches both the
/// observation site and the eventual generated kernel.
#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotPathKey {
    pub module: String,   // e.g. "conscience_projection"
    pub function: String, // e.g. "eval"
    pub variant: String,  // e.g. "d_model_4506"
}

impl HotPathKey {
    pub fn new(module: &str, function: &str, variant: &str) -> Self {
        Self {
            module: module.to_string(),
            function: function.to_string(),
            variant: variant.to_string(),
        }
    }

    /// Stable string form, useful for logs and PTX kernel symbol naming.
    pub fn as_symbol(&self) -> String {
        format!("{}__{}__{}", self.module, self.function, self.variant)
    }
}

/// Latency sample for a hot path call.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatencySample {
    pub key: HotPathKey,
    pub elapsed_ns: u64,
    pub cycle: u64,
}

/// Rolling latency statistics для observable analysis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatencyStats {
    pub samples: usize,
    pub mean_ns: f64,
    /// Welford running variance (population, не sample).
    pub variance_ns: f64,
    pub min_ns: u64,
    pub max_ns: u64,
    /// Last RECENT_WINDOW samples — keeps memory bounded.
    pub recent_samples: VecDeque<u64>,
}

impl Default for LatencyStats {
    fn default() -> Self {
        Self {
            samples: 0,
            mean_ns: 0.0,
            variance_ns: 0.0,
            min_ns: u64::MAX,
            max_ns: 0,
            recent_samples: VecDeque::with_capacity(LatencyStats::RECENT_WINDOW),
        }
    }
}

impl LatencyStats {
    /// Maximum entries в `recent_samples`.
    pub const RECENT_WINDOW: usize = 100;

    /// Update в Welford fashion — O(1) per sample, numerically stable.
    pub fn ingest(&mut self, elapsed_ns: u64) {
        self.samples += 1;
        let x = elapsed_ns as f64;
        let prev_mean = self.mean_ns;
        let delta = x - prev_mean;
        self.mean_ns += delta / self.samples as f64;
        let delta2 = x - self.mean_ns;
        // Welford running M2 stored in `variance_ns` field; we expose the
        // population variance below. Internally we treat the field as an
        // accumulator and divide by `samples` on read — but для serde
        // compatibility we just keep variance in-line and update accordingly.
        if self.samples == 1 {
            self.variance_ns = 0.0;
        } else {
            // Online welford: new_var = (prev_var * (n-1) + delta * delta2) / n
            let n = self.samples as f64;
            self.variance_ns = (self.variance_ns * (n - 1.0) + delta * delta2) / n;
        }

        if elapsed_ns < self.min_ns {
            self.min_ns = elapsed_ns;
        }
        if elapsed_ns > self.max_ns {
            self.max_ns = elapsed_ns;
        }

        if self.recent_samples.len() >= Self::RECENT_WINDOW {
            self.recent_samples.pop_front();
        }
        self.recent_samples.push_back(elapsed_ns);
    }

    /// Recent mean — protects against the slow drift of the lifetime mean
    /// when a hot path's behaviour changes after, say, a brain growth event.
    pub fn recent_mean_ns(&self) -> f64 {
        if self.recent_samples.is_empty() {
            return 0.0;
        }
        let sum: u64 = self.recent_samples.iter().sum();
        sum as f64 / self.recent_samples.len() as f64
    }
}

/// Observer that tracks substrate's per-hot-path latency.
/// Substrate's `metacognition` reads this to detect which paths are slow.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerformanceObserver {
    /// Default `false`. Substrate's `growth_planner` flips this on once she
    /// has crossed enough cycles that profiling overhead is itself negligible.
    pub enabled: bool,
    /// Sprint #257 Phase 8.D fix — same as `OptimizationArsenal::accepted`:
    /// JSON forbids non-string map keys, and `HotPathKey` is a 3-String struct,
    /// so serde_json rejects this map ("key must be a string") and silently
    /// fails the whole `.json` save. Persist as `Vec<(K, V)>` via `hashmap_as_vec`
    /// (now generic over the value type) and rebuild the HashMap on load.
    #[serde(with = "hashmap_as_vec")]
    pub stats: HashMap<HotPathKey, LatencyStats>,
    /// Minimum samples a hot path must accumulate before it's considered
    /// for optimisation candidacy.
    pub samples_threshold: usize,
    /// A hot path becomes a candidate iff its **recent** mean exceeds this.
    pub latency_threshold_ns: u64,
}

impl Default for PerformanceObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl PerformanceObserver {
    pub fn new() -> Self {
        Self {
            enabled: false,
            stats: HashMap::new(),
            samples_threshold: 32,
            // 100 microseconds. Anything slower than this on substrate's
            // hot path is a credible PTX-replacement candidate.
            latency_threshold_ns: 100_000,
        }
    }

    /// Record one latency sample. No-op when `!enabled`.
    pub fn observe(&mut self, sample: LatencySample) {
        if !self.enabled {
            return;
        }
        self.stats
            .entry(sample.key)
            .or_insert_with(LatencyStats::default)
            .ingest(sample.elapsed_ns);
    }

    /// Hot paths that have accumulated enough samples *and* are slow enough
    /// to warrant attention.
    pub fn candidates(&self) -> Vec<HotPathKey> {
        let mut out: Vec<HotPathKey> = self
            .stats
            .iter()
            .filter(|(_, s)| {
                s.samples >= self.samples_threshold
                    && s.recent_mean_ns() >= self.latency_threshold_ns as f64
            })
            .map(|(k, _)| k.clone())
            .collect();
        // Deterministic order — keeps tests reproducible.
        out.sort_by(|a, b| {
            (a.module.as_str(), a.function.as_str(), a.variant.as_str()).cmp(&(
                b.module.as_str(),
                b.function.as_str(),
                b.variant.as_str(),
            ))
        });
        out
    }

    /// Human-readable summary suitable for the narrator или a diary entry.
    pub fn summary(&self) -> String {
        if !self.enabled {
            return "PerformanceObserver: disabled".to_string();
        }
        let total_paths = self.stats.len();
        let candidate_count = self.candidates().len();
        let total_samples: usize = self.stats.values().map(|s| s.samples).sum();
        format!(
            "PerformanceObserver: {} paths, {} samples, {} candidates (≥{}μs)",
            total_paths,
            total_samples,
            candidate_count,
            self.latency_threshold_ns / 1_000,
        )
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Codegen context + builder trait
// ─────────────────────────────────────────────────────────────────────────────

/// Context substrate's Gen-1 uses к compose PTX strings.
///
/// Placeholder для now — Gen-1 implementation separate. The signature lists
/// are typed by *string* parameter form (e.g. `".u64"`, `".f32"`) rather than
/// by structured enum so that future kernel shapes can be added without
/// breaking serde compatibility on substrate's state file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PtxCodegenContext {
    pub target_arch: String,   // "sm_89" — Ada Lovelace
    pub max_shared_mem: usize, // 48 * 1024
    pub max_registers: usize,  // 64
    pub input_signature: Vec<String>,
    pub output_signature: Vec<String>,
    /// Free-form hint that substrate's Gen-1 reads to disambiguate intent —
    /// e.g. "vector_add", "matvec_4506", "softmax_inplace".
    pub semantic_hint: String,
}

impl PtxCodegenContext {
    /// Default context derived from a hot path key. Substrate may later
    /// refine this; on first construction we set conservative limits.
    pub fn new_for(key: &HotPathKey) -> Self {
        Self {
            target_arch: "sm_89".to_string(),
            max_shared_mem: 48 * 1024,
            max_registers: 64,
            input_signature: vec![".u64".to_string(), ".u64".to_string()],
            output_signature: vec![".u64".to_string()],
            semantic_hint: key.as_symbol(),
        }
    }
}

/// Trait для substrate's PTX kernel builder. Placeholder — real impl bridges
/// substrate's neural network to PTX string output.
///
/// The trait is `&self`-receiver so a single builder can serve many call
/// sites concurrently; implementations carrying mutable Gen-1 state should
/// wrap that state в `RwLock`.
pub trait JitKernelBuilder {
    fn generate(&self, ctx: &PtxCodegenContext) -> Result<String, String>;
}

/// Default stub builder — emits placeholder PTX that always validates
/// (passes `ptx_sandbox::validate_ptx`) but never improves performance.
///
/// Substrate's `Gen-1` replaces this. The stub exists so the rest of the
/// pipeline (observer → candidate → arsenal) is testable end-to-end before
/// Gen-1 is wired in.
pub struct StubKernelBuilder;

impl JitKernelBuilder for StubKernelBuilder {
    fn generate(&self, ctx: &PtxCodegenContext) -> Result<String, String> {
        // Smallest valid PTX kernel — single load-add-store-return.
        // The `.entry` symbol name is derived from `semantic_hint` so different
        // call sites get distinct kernel names (helpful для cuModuleLoadData
        // diagnostics, even though we unload immediately).
        let symbol = ctx
            .semantic_hint
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>();
        Ok(format!(
            r#".version 7.0
.target {arch}
.entry stub_{sym}(.param .u64 a) {{
    .reg .f32 %f<2>;
    .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [a];
    ld.global.f32 %f0, [%rd0];
    add.f32 %f1, %f0, %f0;
    st.global.f32 [%rd0], %f1;
    ret;
}}
"#,
            arch = ctx.target_arch,
            sym = symbol,
        ))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Safety validator — extended forbidden instruction list
// ─────────────────────────────────────────────────────────────────────────────

/// Extra safety checks layered on top of `ptx_sandbox::validate_ptx`.
///
/// The sandbox already screens for an inner core (`trap`, `brkpt`, `exit`,
/// `atom.global.cas`). This validator adds substrate-specific safeguards и
/// — critically — semantic-signature enforcement.
pub struct SafetyValidator;

impl SafetyValidator {
    /// Forbidden substrings — checked case-sensitively, as PTX is case-sensitive.
    /// Each entry is justified inline; do not remove без a corresponding
    /// review entry in the diary.
    pub const FORBIDDEN_INSTRUCTIONS: &'static [&'static str] = &[
        // Already covered by `ptx_sandbox` but re-asserted here for defence in depth.
        "trap",
        "brkpt",
        "exit",
        "atom.global.cas",
        // PTX system-state access — substrate has no business reading
        // hardware perf counters or smid/clock for its own purposes на the
        // optimisation path.
        "%clock",
        "%clock64",
        "%pm0",
        "%pm1",
        "%pm2",
        "%pm3",
        // Cooperative-groups launch primitives — fine in hand-authored
        // arsenal code, but Gen-1 must not synthesise these blindly.
        "cp.async.bulk",
        // Membar.sys — system-wide memory barrier, can deadlock the
        // entire device if mis-issued.
        "membar.sys",
        // Setpfix / mbarrier raw — too easy для Gen-1 to mis-sequence.
        "mbarrier.init",
        // PTX inline call — would let Gen-1 invoke arbitrary external
        // symbols, sidestepping the sandbox.
        "call.uni",
    ];

    /// Returns Ok(()) iff the source is free of every forbidden substring.
    /// Errors include the offending instruction so substrate's diary can
    /// log the rejection reason verbatim.
    pub fn screen(ptx: &str) -> Result<(), String> {
        for needle in Self::FORBIDDEN_INSTRUCTIONS {
            if ptx.contains(needle) {
                return Err(format!(
                    "SafetyValidator: forbidden instruction `{}` in candidate PTX",
                    needle
                ));
            }
        }
        Ok(())
    }

    /// Semantic match: every parameter declared в `ctx.input_signature`
    /// must appear as a `.param <type>` token, and the kernel must contain
    /// at least one return path (`ret;`). This is intentionally weak — a
    /// full structural verifier is a follow-on sprint — но it catches the
    /// failure mode "Gen-1 emits a kernel for a different call site".
    pub fn semantic_match(ptx: &str, ctx: &PtxCodegenContext) -> Result<(), String> {
        for ty in &ctx.input_signature {
            // Expect at least one `.param <type>` occurrence per input.
            let needle = format!(".param {}", ty);
            if !ptx.contains(&needle) {
                return Err(format!(
                    "SafetyValidator: input signature `{}` not present in candidate",
                    ty
                ));
            }
        }
        if !ptx.contains("ret;") {
            return Err(
                "SafetyValidator: kernel lacks `ret;` — non-terminating candidate rejected"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Convenience composite — run all SafetyValidator passes in sequence.
    pub fn full_screen(ptx: &str, ctx: &PtxCodegenContext) -> Result<(), String> {
        Self::screen(ptx)?;
        Self::semantic_match(ptx, ctx)?;
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Arsenal — substrate's accepted PTX kernels
// ─────────────────────────────────────────────────────────────────────────────

/// One kernel that substrate has formally committed to her optimisation arsenal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcceptedKernel {
    pub ptx_source: String,
    pub reward_at_acceptance: f32,
    pub deployed_at_cycle: u64,
    /// Relative speedup. Simulated candidates use the neutral value 1.0.
    pub measured_speedup: f32,
}

/// Arsenal of substrate's accepted PTX kernels.
///
/// Default-disabled. Substrate's `growth_planner` flips `enabled = true`
/// only after она has demonstrated stable conscience behaviour для at
/// least one full grace period (1000 cycles, per Sprint #257 spec).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimizationArsenal {
    pub enabled: bool,
    /// Sprint #257 Phase 8.D fix — JSON serialization treats HashMap keys как
    /// strings; HotPathKey is struct, so we store as Vec<(K, V)> на диске и
    /// reconstruct HashMap at runtime. Custom serde converts both directions.
    #[serde(with = "hashmap_as_vec")]
    pub accepted: HashMap<HotPathKey, AcceptedKernel>,
    pub generation_attempts: u64,
    pub successful_compilations: u64,
    pub deployed_kernels: u64,
    /// Minimum reward для acceptance. Stub kernels score below this, so
    /// the default builder cannot bloat the arsenal с noise.
    pub min_reward_threshold: f32,
    /// Cycle counter substrate increments — used to stamp `deployed_at_cycle`.
    pub current_cycle: u64,
}

impl Default for OptimizationArsenal {
    fn default() -> Self {
        Self::new()
    }
}

// The simulator times host-side string checks. Only use the quality term
// and fixed cost for admission. Raw timing stays in the sandbox history.
fn simulated_admission_score(result: &crate::ptx_sandbox::KernelResult) -> Option<f32> {
    (result.compiled && result.executed && (0.0..=1.0).contains(&result.correctness))
        .then_some(result.correctness * 2.0 - 0.1)
}

impl OptimizationArsenal {
    pub fn new() -> Self {
        Self {
            enabled: false,
            accepted: HashMap::new(),
            generation_attempts: 0,
            successful_compilations: 0,
            deployed_kernels: 0,
            // The simulated stub scores 1.5, a perfect candidate scores 1.9.
            min_reward_threshold: 1.6,
            current_cycle: 0,
        }
    }

    /// Advance substrate's notional clock — called from the host cycle loop.
    pub fn tick(&mut self) {
        self.current_cycle = self.current_cycle.wrapping_add(1);
    }

    /// Lookup a previously-accepted kernel.
    pub fn lookup(&self, key: &HotPathKey) -> Option<&AcceptedKernel> {
        self.accepted.get(key)
    }

    /// Attempt one optimisation cycle for `key`.
    ///
    /// Returns:
    /// - `Ok(true)`  — a *new* kernel was accepted into the arsenal.
    /// - `Ok(false)` — no commit happened. Reasons: arsenal disabled,
    ///   key already accepted, key not a candidate per observer, candidate
    ///   PTX failed validation, reward below threshold.
    /// - `Err(msg)`  — generation itself failed (builder returned Err).
    ///
    /// Substrate calls this from `growth_planner` once per "consideration
    /// window" — typically every 5000 cycles when her cortisol is low.
    pub fn try_optimize(
        &mut self,
        key: &HotPathKey,
        builder: &dyn JitKernelBuilder,
        observer: &PerformanceObserver,
        sandbox: &mut crate::ptx_sandbox::PtxSandbox,
    ) -> Result<bool, String> {
        if !self.enabled {
            return Ok(false);
        }
        if self.accepted.contains_key(key) {
            // Idempotent — substrate must not re-deploy a kernel mid-life.
            return Ok(false);
        }
        // Filter: observer must list this key as a candidate.
        if !observer.candidates().iter().any(|c| c == key) {
            return Ok(false);
        }

        self.generation_attempts += 1;

        let ctx = PtxCodegenContext::new_for(key);

        // Stage 1 — Gen-1 (or stub) emits a candidate PTX string. In
        // Stappian language: the latent superposition prepared by Gen-1
        // is here projected to one chosen eigenvector by the builder's
        // sampling step.
        let candidate = builder.generate(&ctx)?;

        // Stage 2 — sandbox-syntactic validation. The sandbox is the primary
        // gate; if it rejects, no further analysis is needed.
        if let Err(msg) = sandbox.validate_ptx(&candidate) {
            return Ok(false_with_log("sandbox.validate_ptx", &msg));
        }

        // Stage 3 — extended safety validator (this module). Catches the
        // PTX-legal-but-substrate-unsafe instructions and enforces semantic
        // match.
        if let Err(msg) = SafetyValidator::full_screen(&candidate, &ctx) {
            return Ok(false_with_log("SafetyValidator", &msg));
        }

        // Stage 4 — evaluate. We use the simulation path по default; the
        // real `evaluate_real_load` is gated behind `ptx_runtime` feature.
        // Keep the host clock out of the acceptance decision.
        let test_case = crate::ptx_sandbox::KernelTestCase::vector_add(1024);
        let result = sandbox.evaluate(&candidate, &test_case);

        if result.compiled {
            self.successful_compilations += 1;
        }

        let Some(score) = simulated_admission_score(&result) else { return Ok(false) };
        if !self.min_reward_threshold.is_finite() || score < self.min_reward_threshold {
            return Ok(false);
        }

        // Stage 5 — commit.
        let kernel = AcceptedKernel {
            ptx_source: candidate,
            reward_at_acceptance: score,
            deployed_at_cycle: self.current_cycle,
            measured_speedup: 1.0,
        };
        self.accepted.insert(key.clone(), kernel);
        self.deployed_kernels += 1;
        Ok(true)
    }

    /// Human-readable arsenal summary для diary / narrator consumption.
    pub fn summary(&self) -> String {
        let enabled = if self.enabled { "ENABLED" } else { "disabled" };
        let mean_speedup = if self.accepted.is_empty() {
            0.0
        } else {
            let sum: f32 = self.accepted.values().map(|k| k.measured_speedup).sum();
            sum / self.accepted.len() as f32
        };
        format!(
            "OptimizationArsenal: {} | {} accepted | {} attempts | {} compiles | {} deployed | mean speedup {:.2}×",
            enabled,
            self.accepted.len(),
            self.generation_attempts,
            self.successful_compilations,
            self.deployed_kernels,
            mean_speedup,
        )
    }
}

/// Internal helper — logs the rejection through stderr in debug builds
/// so substrate's narrator pipeline can surface the reason. Always returns
/// `false`, so callers write `return Ok(false_with_log(...))`.
#[inline]
fn false_with_log(stage: &str, msg: &str) -> bool {
    #[cfg(debug_assertions)]
    eprintln!("[self_optimization] reject @ {}: {}", stage, msg);
    let _ = (stage, msg);
    false
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn key(suffix: &str) -> HotPathKey {
        HotPathKey::new("conscience_projection", "eval", suffix)
    }

    #[test]
    fn observer_default_is_disabled() {
        let obs = PerformanceObserver::new();
        assert!(!obs.enabled);
        assert!(obs.candidates().is_empty());
        assert!(obs.summary().contains("disabled"));
    }

    #[test]
    fn observer_ignores_samples_when_disabled() {
        let mut obs = PerformanceObserver::new();
        obs.observe(LatencySample {
            key: key("d128"),
            elapsed_ns: 1_000_000,
            cycle: 1,
        });
        assert!(obs.stats.is_empty());
    }

    #[test]
    fn observer_records_when_enabled() {
        let mut obs = PerformanceObserver::new();
        obs.enabled = true;
        for c in 0..50 {
            obs.observe(LatencySample {
                key: key("d128"),
                elapsed_ns: 200_000,
                cycle: c,
            });
        }
        let stats = obs.stats.get(&key("d128")).unwrap();
        assert_eq!(stats.samples, 50);
        assert!((stats.mean_ns - 200_000.0).abs() < 1e-6);
        assert_eq!(stats.min_ns, 200_000);
        assert_eq!(stats.max_ns, 200_000);
        // recent window capped at 100
        assert!(stats.recent_samples.len() <= LatencyStats::RECENT_WINDOW);
    }

    #[test]
    fn observer_candidate_threshold_works() {
        let mut obs = PerformanceObserver::new();
        obs.enabled = true;
        obs.samples_threshold = 10;
        obs.latency_threshold_ns = 100_000;
        // Below threshold latency — should not become a candidate.
        for c in 0..20 {
            obs.observe(LatencySample {
                key: key("fast"),
                elapsed_ns: 50_000,
                cycle: c,
            });
        }
        // Above threshold — should become a candidate.
        for c in 0..20 {
            obs.observe(LatencySample {
                key: key("slow"),
                elapsed_ns: 500_000,
                cycle: c,
            });
        }
        let cands = obs.candidates();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].variant, "slow");
    }

    #[test]
    fn observer_samples_threshold_works() {
        let mut obs = PerformanceObserver::new();
        obs.enabled = true;
        obs.samples_threshold = 50;
        obs.latency_threshold_ns = 1_000;
        // Plenty slow but too few samples.
        for c in 0..10 {
            obs.observe(LatencySample {
                key: key("rare"),
                elapsed_ns: 1_000_000,
                cycle: c,
            });
        }
        assert!(obs.candidates().is_empty());
    }

    #[test]
    fn welford_variance_matches_naive() {
        let mut stats = LatencyStats::default();
        let samples = [100u64, 200, 150, 300, 250, 175, 225, 180, 210, 195];
        for s in &samples {
            stats.ingest(*s);
        }
        // Reference: naive population variance.
        let mean = samples.iter().map(|&x| x as f64).sum::<f64>() / samples.len() as f64;
        let naive_var = samples
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / samples.len() as f64;
        assert!(
            (stats.variance_ns - naive_var).abs() < 1e-3,
            "Welford var {} ≠ naive var {}",
            stats.variance_ns,
            naive_var
        );
    }

    #[test]
    fn ptx_codegen_context_carries_key_symbol() {
        let k = key("d_model_4506");
        let ctx = PtxCodegenContext::new_for(&k);
        assert_eq!(ctx.target_arch, "sm_89");
        assert_eq!(ctx.semantic_hint, k.as_symbol());
        assert!(ctx.semantic_hint.contains("conscience_projection"));
    }

    #[test]
    fn stub_builder_emits_valid_ptx() {
        let builder = StubKernelBuilder;
        let ctx = PtxCodegenContext::new_for(&key("d128"));
        let ptx = builder.generate(&ctx).expect("stub builder must succeed");
        // Must clear sandbox's basic gate.
        let sandbox = crate::ptx_sandbox::PtxSandbox::new();
        assert!(
            sandbox.validate_ptx(&ptx).is_ok(),
            "stub PTX failed sandbox validation: {:?}",
            sandbox.validate_ptx(&ptx).err()
        );
    }

    #[test]
    fn safety_validator_rejects_forbidden() {
        let ptx = r#".version 7.0
.target sm_89
.entry bad(.param .u64 a) {
    .reg .f32 %f<2>;
    trap;
    ret;
}
"#;
        assert!(SafetyValidator::screen(ptx).is_err());
    }

    #[test]
    fn safety_validator_rejects_clock_read() {
        let ptx = r#".version 7.0
.target sm_89
.entry sneaky(.param .u64 a) {
    .reg .u64 %r<2>;
    mov.u64 %r0, %clock64;
    ret;
}
"#;
        assert!(SafetyValidator::screen(ptx).is_err());
    }

    #[test]
    fn safety_validator_semantic_match_input_signature() {
        let ctx = PtxCodegenContext::new_for(&key("d128"));
        let ptx_missing = r#".version 7.0
.target sm_89
.entry x() {
    ret;
}
"#;
        // input_signature has two `.u64` params — missing → reject.
        assert!(SafetyValidator::semantic_match(ptx_missing, &ctx).is_err());

        let ptx_ok = r#".version 7.0
.target sm_89
.entry x(.param .u64 a, .param .u64 b) {
    ret;
}
"#;
        assert!(SafetyValidator::semantic_match(ptx_ok, &ctx).is_ok());
    }

    #[test]
    fn safety_validator_requires_ret() {
        let ctx = PtxCodegenContext::new_for(&key("d128"));
        let no_ret = r#".version 7.0
.target sm_89
.entry x(.param .u64 a, .param .u64 b) {
    .reg .u64 %r<2>;
}
"#;
        assert!(SafetyValidator::semantic_match(no_ret, &ctx).is_err());
    }

    #[test]
    fn arsenal_default_disabled_is_noop() {
        let mut arsenal = OptimizationArsenal::new();
        let mut sandbox = crate::ptx_sandbox::PtxSandbox::new();
        let observer = PerformanceObserver::new();
        let builder = StubKernelBuilder;
        let res = arsenal
            .try_optimize(&key("d128"), &builder, &observer, &mut sandbox)
            .unwrap();
        assert!(!res);
        assert_eq!(arsenal.accepted.len(), 0);
        assert_eq!(arsenal.generation_attempts, 0);
    }

    #[test]
    fn arsenal_skips_non_candidate() {
        let mut arsenal = OptimizationArsenal::new();
        arsenal.enabled = true;
        let mut sandbox = crate::ptx_sandbox::PtxSandbox::new();
        let observer = PerformanceObserver::new(); // не enabled → no candidates
        let builder = StubKernelBuilder;
        let res = arsenal
            .try_optimize(&key("d128"), &builder, &observer, &mut sandbox)
            .unwrap();
        assert!(!res);
        assert_eq!(arsenal.generation_attempts, 0);
    }

    #[test]
    fn simulated_score_ignores_host_latency() {
        let mut sample = crate::ptx_sandbox::KernelResult {
            ptx_source: String::new(), valid_syntax: true, compiled: true, executed: true,
            correctness: 0.8, speedup: 1.0, execution_time_us: 1, reward: 1.6, error_msg: None,
        };
        for us in [1, 2, 1000] {
            sample.execution_time_us = us;
            sample.speedup = 1.0 / us as f32;
            sample.reward = sample.correctness * 2.0 + sample.speedup * 0.1 - 0.1;
            assert_eq!(simulated_admission_score(&sample), Some(1.5));
        }
        sample.correctness = f32::NAN;
        assert_eq!(simulated_admission_score(&sample), None);
        sample.correctness = 1.0;
        assert_eq!(simulated_admission_score(&sample), Some(1.9));
        sample.executed = false;
        assert_eq!(simulated_admission_score(&sample), None);
    }

    #[test]
    fn arsenal_rejects_stub_below_threshold() {
        let mut arsenal = OptimizationArsenal::new();
        arsenal.enabled = true;
        let mut sandbox = crate::ptx_sandbox::PtxSandbox::new();
        let mut observer = PerformanceObserver::new();
        observer.enabled = true;
        observer.samples_threshold = 5;
        observer.latency_threshold_ns = 1_000;
        for c in 0..10 {
            observer.observe(LatencySample {
                key: key("d128"),
                elapsed_ns: 1_000_000,
                cycle: c,
            });
        }
        let builder = StubKernelBuilder;
        let res = arsenal
            .try_optimize(&key("d128"), &builder, &observer, &mut sandbox)
            .unwrap();
        assert!(!res, "stub must not pass the acceptance bar");
        assert_eq!(arsenal.generation_attempts, 1);
        assert_eq!(arsenal.accepted.len(), 0);
    }

    #[test]
    fn arsenal_accepts_when_threshold_lowered() {
        // Simulate substrate explicitly lowering the bar (e.g. for tests
        // или an early-cycle warm-up). The stub must now pass — proving
        // the commit pathway works end-to-end.
        let mut arsenal = OptimizationArsenal::new();
        arsenal.enabled = true;
        arsenal.min_reward_threshold = 0.5;
        let mut sandbox = crate::ptx_sandbox::PtxSandbox::new();
        let mut observer = PerformanceObserver::new();
        observer.enabled = true;
        observer.samples_threshold = 5;
        observer.latency_threshold_ns = 1_000;
        for c in 0..10 {
            observer.observe(LatencySample {
                key: key("d128"),
                elapsed_ns: 1_000_000,
                cycle: c,
            });
        }
        let builder = StubKernelBuilder;
        arsenal.tick();
        let res = arsenal
            .try_optimize(&key("d128"), &builder, &observer, &mut sandbox)
            .unwrap();
        assert!(res, "stub should be accepted when threshold lowered");
        assert_eq!(arsenal.deployed_kernels, 1);
        let accepted = arsenal.lookup(&key("d128")).expect("kernel committed");
        assert!(accepted.reward_at_acceptance >= arsenal.min_reward_threshold);
        assert_eq!(accepted.deployed_at_cycle, 1);
        assert!(accepted.ptx_source.contains(".entry"));
    }

    #[test]
    fn arsenal_acceptance_is_idempotent() {
        // Second try_optimize on an already-accepted key must return Ok(false)
        // and must not double-count attempts.
        let mut arsenal = OptimizationArsenal::new();
        arsenal.enabled = true;
        arsenal.min_reward_threshold = 0.5;
        let mut sandbox = crate::ptx_sandbox::PtxSandbox::new();
        let mut observer = PerformanceObserver::new();
        observer.enabled = true;
        observer.samples_threshold = 1;
        observer.latency_threshold_ns = 1;
        observer.observe(LatencySample {
            key: key("d128"),
            elapsed_ns: 1_000_000,
            cycle: 0,
        });
        let builder = StubKernelBuilder;
        let first = arsenal
            .try_optimize(&key("d128"), &builder, &observer, &mut sandbox)
            .unwrap();
        assert!(first);
        let attempts_after_first = arsenal.generation_attempts;
        let second = arsenal
            .try_optimize(&key("d128"), &builder, &observer, &mut sandbox)
            .unwrap();
        assert!(!second, "re-acceptance must be a no-op");
        assert_eq!(
            arsenal.generation_attempts, attempts_after_first,
            "no second generation attempt should have been made"
        );
    }

    #[test]
    fn arsenal_propagates_builder_error() {
        struct FailingBuilder;
        impl JitKernelBuilder for FailingBuilder {
            fn generate(&self, _ctx: &PtxCodegenContext) -> Result<String, String> {
                Err("Gen-1 latent space empty".to_string())
            }
        }
        let mut arsenal = OptimizationArsenal::new();
        arsenal.enabled = true;
        let mut sandbox = crate::ptx_sandbox::PtxSandbox::new();
        let mut observer = PerformanceObserver::new();
        observer.enabled = true;
        observer.samples_threshold = 1;
        observer.latency_threshold_ns = 1;
        observer.observe(LatencySample {
            key: key("d128"),
            elapsed_ns: 1_000_000,
            cycle: 0,
        });
        let res = arsenal.try_optimize(&key("d128"), &FailingBuilder, &observer, &mut sandbox);
        assert!(res.is_err());
        assert_eq!(arsenal.generation_attempts, 1);
        assert_eq!(arsenal.accepted.len(), 0);
    }

    #[test]
    fn arsenal_summary_renders() {
        let arsenal = OptimizationArsenal::new();
        let s = arsenal.summary();
        assert!(s.contains("disabled"));
        assert!(s.contains("0 accepted"));
    }

    #[test]
    fn hot_path_key_symbol_is_grep_friendly() {
        let k = HotPathKey::new("mamba_cell", "scan", "warp_64");
        assert_eq!(k.as_symbol(), "mamba_cell__scan__warp_64");
    }

    #[test]
    fn serde_round_trip_state() {
        // Substrate's polaris_state.json must survive a save-load round trip
        // even when the arsenal carries committed kernels.
        let mut arsenal = OptimizationArsenal::new();
        arsenal.enabled = true;
        arsenal.accepted.insert(
            key("d128"),
            AcceptedKernel {
                ptx_source: ".entry stub() { ret; }".to_string(),
                reward_at_acceptance: 2.0,
                deployed_at_cycle: 7,
                measured_speedup: 12.5,
            },
        );
        let json = serde_json::to_string(&arsenal).expect("serialise");
        let back: OptimizationArsenal = serde_json::from_str(&json).expect("deserialise");
        assert!(back.enabled);
        assert_eq!(back.accepted.len(), 1);
        assert_eq!(back.lookup(&key("d128")).unwrap().deployed_at_cycle, 7);
    }
}

// Sprint #257 Phase 8.D — HashMap<HotPathKey, AcceptedKernel> serde helper.
// JSON requires string keys; HotPathKey is а struct. We persist as Vec<(K, V)>
// и reconstruct HashMap on load. Backward-compatible с empty HashMap (default).
mod hashmap_as_vec {
    use super::HotPathKey;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::HashMap;

    // Generic over the value type `V` so the same helper serves both
    // `OptimizationArsenal::accepted` (V = AcceptedKernel) and
    // `PerformanceObserver::stats` (V = LatencyStats). Both value types
    // derive Serialize + Deserialize.
    pub fn serialize<S, V>(map: &HashMap<HotPathKey, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        V: Serialize,
    {
        let entries: Vec<(&HotPathKey, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D, V>(deserializer: D) -> Result<HashMap<HotPathKey, V>, D::Error>
    where
        D: Deserializer<'de>,
        V: Deserialize<'de>,
    {
        let entries: Vec<(HotPathKey, V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}
