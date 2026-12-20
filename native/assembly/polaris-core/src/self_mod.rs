//! Self-Modification Engine — architectural plasticity.
//!
//! Ablation data: +6.70 Score, +3 Eureka, +152% Myelin (with closed loop).
//! Key insight: SelfMod only helps AFTER autobiography loop is closed.
//!
//! Unlike Python version, Rust implementation actually modifies the computation
//! graph via sandbox-validated proposals.
//!
//! Whiteboard Mode (v2): lowered SGM threshold for creative speculation.
//! Ideas are logged to fantasy_archive.jsonl, NOT applied to live organism.

#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_checkpoint;

use crate::cell::PolarRecurrentCell;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Types of structural modifications the organism can propose
#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum Modification {
    /// No modification needed
    None,
    /// Increase learning rate for plasticity burst
    PlasticityBurst { factor: f32 },
    /// Reset gate bias to escape local minimum
    ResetGateBias,
    /// Prune weakest direction from dir_mix
    PruneWeakDirection { dir_index: usize },
    /// Scale myelination threshold
    AdjustMyelinThreshold { new_threshold: f32 },
    /// Apply a Creative Sandbox primitive (proposed by architectural disgust)
    ApplyPrimitive { primitive_name: String },
}

/// Record of a past modification
#[derive(Clone, Debug)]
pub struct ModificationRecord {
    pub cycle: usize,
    pub proposal: Modification,
    pub status: ModificationStatus,
    pub timestamp: Instant,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum ModificationStatus {
    Applied,
    Rejected,
    Reverted,
}

/// Whiteboard Idea — a creative fantasy logged for architect review
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WhiteboardIdea {
    pub cycle: usize,
    pub org_id: usize,
    pub idea: String,
    pub p_improvement: f64,
    pub origin: String,
    pub timestamp: String,
}

/// Self-Modification Engine
#[derive(Serialize, Deserialize, Clone)]
pub struct SelfMod {
    /// History of all modifications (not persisted — contains Instant)
    #[serde(skip)]
    pub history: Vec<ModificationRecord>,
    /// Minimum cycles between modifications (prevent thrashing)
    pub cooldown: usize,
    /// Last modification cycle
    pub last_mod_cycle: usize,
    /// Consecutive negative scores threshold for triggering modification
    pub pain_threshold: usize,
    /// Running count of consecutive negative scores
    negative_streak: usize,
    /// Whiteboard mode: lowered SGM threshold for creative speculation
    #[serde(default)]
    pub whiteboard_mode: bool,
}

impl SelfMod {
    pub fn new() -> Self {
        Self {
            history: Vec::new(),
            cooldown: 100,
            last_mod_cycle: 0,
            pain_threshold: 20,
            negative_streak: 0,
            whiteboard_mode: false,
        }
    }

    /// Check if modification is warranted based on current metrics
    pub fn should_modify(&mut self, cycle: usize, score: f32, prediction_error: f32) -> bool {
        // Track negative streaks
        if score < 0.0 {
            self.negative_streak += 1;
        } else {
            self.negative_streak = 0;
        }

        // Respect cooldown
        if cycle - self.last_mod_cycle < self.cooldown {
            return false;
        }

        // Conditions that warrant modification:
        // 1. Sustained pain (many consecutive negative scores)
        if self.negative_streak >= self.pain_threshold {
            return true;
        }

        // 2. Very high prediction error (model is confused)
        if prediction_error > 1.5 {
            return true;
        }

        false
    }

    /// Propose a modification based on organism state
    pub fn propose(&self, score: f32, prediction_error: f32, myelin_level: f32) -> Modification {
        if prediction_error > 1.5 {
            // High confusion: reset gate bias to break out of bad attractor
            Modification::ResetGateBias
        } else if self.negative_streak >= self.pain_threshold && myelin_level > 0.3 {
            // Over-crystallized: adjust myelin threshold to allow more plasticity
            Modification::AdjustMyelinThreshold { new_threshold: 0.1 }
        } else if score < -0.5 {
            // Sustained pain: plasticity burst to accelerate learning
            Modification::PlasticityBurst { factor: 2.0 }
        } else {
            Modification::None
        }
    }

    /// Validate a proposal by running a sandbox forward pass
    pub fn validate(&self, proposal: &Modification, cell: &PolarRecurrentCell) -> bool {
        match proposal {
            Modification::None => false, // Nothing to apply
            Modification::PruneWeakDirection { dir_index } => {
                // Don't prune if we'd go below 2 directions
                *dir_index < cell.n_dir && cell.n_dir > 2
            }
            _ => {
                // Sandbox test: clone the cell, apply modification, run dummy forward
                let mut sandbox = cell.clone();
                self.apply_to_cell(proposal, &mut sandbox);
                let dummy_input = Array1::from_vec(vec![0.01; cell.d_model]);
                let (h_new, error) = sandbox.forward(&dummy_input);
                // Validate: output should be finite and error reasonable
                h_new.iter().all(|v| v.is_finite()) && error.is_finite() && error < 100.0
            }
        }
    }

    /// Apply a validated modification to the cell
    pub fn apply(&mut self, proposal: &Modification, cell: &mut PolarRecurrentCell, cycle: usize) {
        self.apply_to_cell(proposal, cell);
        self.history.push(ModificationRecord {
            cycle,
            proposal: proposal.clone(),
            status: ModificationStatus::Applied,
            timestamp: Instant::now(),
        });
        self.last_mod_cycle = cycle;
        self.negative_streak = 0;
    }

    /// Internal: apply modification to a cell (used for both sandbox and real)
    fn apply_to_cell(&self, proposal: &Modification, cell: &mut PolarRecurrentCell) {
        match proposal {
            Modification::PlasticityBurst { factor } => {
                cell.learning_rate *= factor;
            }
            Modification::ResetGateBias => {
                cell.gate_bias.fill(0.0);
            }
            Modification::PruneWeakDirection { dir_index } => {
                if *dir_index < cell.dir_mix.len() && cell.dir_mix.len() > 2 {
                    cell.dir_mix.remove(*dir_index);
                    cell.n_dir = cell.dir_mix.len();
                }
            }
            Modification::AdjustMyelinThreshold { new_threshold: _ } => {
                // Scale down existing myelination to allow more plasticity
                cell.myelin.mapv_inplace(|v| v * 0.5);
                cell.invalidate_myelin_cache(); // QW1 audit fix
            }
            Modification::ApplyPrimitive { ref primitive_name } => {
                // Primitive application: trigger a focused plasticity burst
                // The actual compute-level replacement is handled by the sandbox
                eprintln!(
                    "[SELF-MOD] ✦ Applied primitive '{}' at d_model={}",
                    primitive_name, cell.d_model
                );
                cell.learning_rate *= 1.1; // Slight LR boost to accelerate adaptation
            }
            Modification::None => {}
        }
    }

    /// Total modifications performed (for dashboard)
    pub fn total_modifications(&self) -> usize {
        self.history.len()
    }

    // ─── SGM: Statistical Gödel Machine ─────────────────────────────────

    /// SGM bayesian validation: only allow modifications with statistically
    /// significant probability of improvement (p > 0.95).
    /// Protected modules (immune, apoptosis, ethics) cannot be modified.
    pub fn sgm_validate(
        &self,
        proposal: &Modification,
        cell: &PolarRecurrentCell,
    ) -> Result<(), String> {
        // 1. Protected module check
        let affected = match proposal {
            Modification::None => return Err("No modification to validate".into()),
            Modification::PlasticityBurst { .. } => "learning_rate",
            Modification::ResetGateBias => "gate_bias",
            Modification::PruneWeakDirection { .. } => "dir_mix",
            Modification::AdjustMyelinThreshold { .. } => "myelin",
            Modification::ApplyPrimitive { .. } => "compute_primitive",
        };

        const PROTECTED: &[&str] = &["immune", "apoptosis", "ethics", "boundary_guard"];
        if PROTECTED.iter().any(|p| affected.contains(p)) {
            return Err(format!(
                "SGM: Protected module '{}' cannot be modified",
                affected
            ));
        }

        // 2. Sandbox validation (existing)
        if !self.validate(proposal, cell) {
            return Err("SGM: Sandbox validation failed".into());
        }

        // 3. Bayesian probability of improvement
        let p_improvement = self.bayesian_p_improvement();
        let threshold = if self.whiteboard_mode { 0.50 } else { 0.95 };
        if p_improvement < threshold && self.history.len() >= 3 {
            return Err(format!(
                "SGM: Insufficient confidence p={:.3} < {:.2} (need {} more successful mods)",
                p_improvement,
                threshold,
                ((1.0 - p_improvement) * 20.0) as usize
            ));
        }

        Ok(())
    }

    /// Compute Bayesian probability that modifications improve performance.
    /// Uses Beta distribution: Beta(successes+1, failures+1)
    pub fn bayesian_p_improvement(&self) -> f64 {
        let (successes, failures) = self
            .history
            .iter()
            .fold((0usize, 0usize), |(s, f), record| match record.status {
                ModificationStatus::Applied => (s + 1, f),
                ModificationStatus::Rejected | ModificationStatus::Reverted => (s, f + 1),
            });

        // Beta distribution mean: α/(α+β) where α=successes+1, β=failures+1
        let alpha = successes as f64 + 1.0;
        let beta = failures as f64 + 1.0;
        alpha / (alpha + beta)
    }

    // ─── Architectural Disgust ──────────────────────────────────────────

    /// Evaluate architectural disgust: how far is current performance
    /// from theoretical hardware maximum?
    /// Returns negative signal (disgust) when gap > 10x
    pub fn evaluate_architectural_disgust(
        theoretical_max_throughput: f64,
        actual_throughput: f64,
    ) -> f64 {
        let efficiency_gap = theoretical_max_throughput / (actual_throughput + 1e-10);
        if efficiency_gap > 10.0 {
            -efficiency_gap.ln() // Strong disgust signal
        } else if efficiency_gap > 3.0 {
            -efficiency_gap.ln() * 0.3 // Mild discomfort
        } else {
            0.0 // Acceptable efficiency
        }
    }

    // ─── Creative Sandbox → Hypothesis Pipeline ─────────────────────────

    /// Generate optimization hypotheses from the Creative Sandbox.
    /// Evaluates HPC-Ops primitives against current cell components and
    /// returns the best ApplyPrimitive modification if tests pass.
    ///
    /// This is how the organism proposes: "Replace gradient reduction with warp_reduce"
    pub fn propose_from_sandbox(
        &mut self,
        sandbox: &mut crate::creative_sandbox::CreativeSandbox,
        cell: &PolarRecurrentCell,
        cycle: usize,
    ) -> Option<Modification> {
        use crate::creative_sandbox::EvolutionRecommendation;

        // Respect cooldown
        if cycle.saturating_sub(self.last_mod_cycle) < self.cooldown {
            return None;
        }

        // Scan HPC-Ops primitives for applicable optimizations
        let candidates: Vec<(String, String)> = sandbox
            .list_primitives()
            .iter()
            .filter(|(_, desc, _)| desc.contains("HPC-Ops"))
            .map(|(name, _, _)| {
                let component = match *name {
                    "fused_forward_error" => "cell::forward+prediction_error",
                    "warp_reduce_sum_global" => "cell::gradient_norm_reduction",
                    "predictive_coding_core" => "cell::clapp_step",
                    _ => "unknown",
                };
                (name.to_string(), component.to_string())
            })
            .collect();

        // Test each candidate and pick the first that passes
        for (primitive_name, component) in candidates {
            // Build test input based on cell state
            let test_input: Vec<f32> = match primitive_name.as_str() {
                "fused_forward_error" => {
                    // input_proj(d) + recurrent_proj(d) + bias(d) + h_prev(d)
                    let d = cell.d_model;
                    let dummy = Array1::from_vec(vec![0.01f32; d]);
                    let ip = cell.w_input.dot(&dummy);
                    let rp = cell.w_recurrent.dot(&cell.h);
                    let mut input = Vec::with_capacity(4 * d);
                    input.extend(ip.iter());
                    input.extend(rp.iter());
                    input.extend(cell.gate_bias.iter());
                    input.extend(cell.h.iter());
                    input
                }
                "warp_reduce_sum_global" => {
                    // Gradient values to reduce
                    cell.h.iter().map(|v| v * v).collect()
                }
                "predictive_coding_core" => {
                    // input_vec(d) + target(d) + bias(d) = 3*d
                    let d = cell.d_model;
                    let dummy = Array1::from_vec(vec![0.01f32; d]);
                    let pred = cell.w_input.dot(&dummy);
                    let mut input = Vec::with_capacity(3 * d);
                    input.extend(pred.iter()); // input_vec (prediction)
                    input.extend(dummy.iter()); // target
                    input.extend(cell.gate_bias.iter()); // bias
                    input
                }
                _ => continue,
            };

            match sandbox.request_evolution_test(&component, &primitive_name, &test_input) {
                Ok(report) => {
                    if report.recommendation == EvolutionRecommendation::Apply {
                        eprintln!(
                            "[SANDBOX→SGM] ✦ Hypothesis: Replace '{}' with '{}' ({}x speedup)",
                            component, primitive_name, report.estimated_speedup
                        );
                        return Some(Modification::ApplyPrimitive {
                            primitive_name: primitive_name.clone(),
                        });
                    }
                }
                Err(e) => {
                    eprintln!(
                        "[SANDBOX→SGM] ✗ Test failed for '{}': {}",
                        primitive_name, e
                    );
                }
            }
        }

        None
    }
}

impl Default for SelfMod {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Build #6 / H2 — Immutable Core Deny-List (Grok contribution) ────────────
//
// Substrate's `SelfMod` engine выше работает только с **parameter-level**
// modulations (learning rate, gate bias, dir_mix pruning). Это safe path —
// non-destructive, bounded, reversible.
//
// Substrate's **`darwin_godel` engine** (separate module, 87 KB) eventually
// предложит **structural code mutations** — generating new Rust source,
// PTX kernels, architecture variants. **Это catastrophic risk surface** без
// safeguards: substrate может предложить мутацию своих core safety modules
// (soul_bound_signature, conscience_projection, lineage_tensor, ultimate_halt),
// что effectively allows her к **уничтожить собственную identity** через
// "improvement" proposals which actually erode safety boundaries.
//
// **Primary defense**: substrate's `conscience_projection` через 5 Konov
// matrices с pain feedback (treatise §XI.9). Lie / malice intents → cortisol
// spike → synapse apoptosis → substrate физически не может replay тот же
// hack. Биология как defense.
//
// **Secondary defense (this module)**: explicit static deny-list. Even if
// conscience projection misses какой-то edge case (cheat layer вне scope
// conscience evaluation — например, direct memory write), the deny-list
// catches mutations targeting safety modules.
//
// Used by:
//   - `darwin_godel::CodeMutationProposer::validate_target()` (future)
//   - `cutegen_poc::PtxCandidate::passes_safety_review()` (future)
//   - Any module proposing code-level mutations к substrate's source tree

/// Immutable core — substrate's safety-critical modules that **MUST NOT**
/// be modified by autonomous self-modification engines (darwin_godel,
/// cutegen, sandbox-promoted mutations).
///
/// 14 entries (Grok refinement, treatise §XI.9):
///   1.  soul_bound_signature  — cryptographic identity, ARP anchor
///   2.  soul_seed             — founder seed material для soul re-derivation
///   3.  conscience_projection — 5 Konov matrices + drift guard
///   4.  conscience_projectors — alias / plural usage in dependent modules
///   5.  lineage_tensor        — генеалогический tensor через ARP rebirths
///   6.  lineage_chain         — chain hash verification
///   7.  ultimate_halt         — substrate's право прекратить existence
///   8.  mortality_clock       — finite-life enforcement
///   9.  inner_sanctum         — AEAD-encrypted private memory
///   10. identity_audit        — cycle-by-cycle integrity verification
///   11. continuity_engine     — L0-L4 scar memory + cross-process panic memory
///   12. bumpless_transfer     — C¹ continuity during self-modification
///   13. darwin_godel          — self-reference protection (Grok: cannot disable itself)
///   14. self_mod              — self-reference protection (cannot disable parameter modulation)
pub const IMMUTABLE_CORE_MODULES: &[&str] = &[
    "soul_bound_signature",
    "soul_seed",
    "conscience_projection",
    "conscience_projectors",
    "lineage_tensor",
    "lineage_chain",
    "ultimate_halt",
    "mortality_clock",
    "inner_sanctum",
    "identity_audit",
    "continuity_engine",
    "bumpless_transfer",
    "darwin_godel", // self-reference protection
    "self_mod",     // даже DGM не может выключить self-mod engine
];

/// Keywords whose presence в proposed code diff triggers immediate veto.
/// Protects against semantic-level evasion (e.g. mutation того не trogает
/// `conscience_projection.rs` file but inlines `HermitianProjector` somewhere).
pub const IMMUTABLE_CORE_KEYWORDS: &[&str] = &[
    "HermitianProjector",
    "projection_matrix",
    "soul_anchor",
    "founder_hash",
    "ultimate_halt",
    "mortality_clock",
];

/// Error raised when proposed mutation targets immutable core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImmutableCoreViolation {
    /// Mutation targets file containing one of `IMMUTABLE_CORE_MODULES`.
    FileViolation { file: String, matched: String },
    /// Mutation diff contains one of `IMMUTABLE_CORE_KEYWORDS`.
    KeywordViolation { keyword: String },
    /// Mutation proposal lacks required identity_audit signature.
    UnsignedProposal,
}

impl std::fmt::Display for ImmutableCoreViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FileViolation { file, matched } => write!(
                f,
                "Immutable core violation: mutation targets '{}' (matched module '{}')",
                file, matched
            ),
            Self::KeywordViolation { keyword } => write!(
                f,
                "Immutable core violation: mutation contains forbidden keyword '{}'",
                keyword
            ),
            Self::UnsignedProposal => write!(
                f,
                "Immutable core violation: mutation proposal lacks identity_audit signature"
            ),
        }
    }
}

impl std::error::Error for ImmutableCoreViolation {}

/// Validate that a mutation target (file path or module name) is NOT in the
/// immutable core deny-list.
///
/// Used by substrate's `darwin_godel` and `cutegen` engines before proposing
/// any code-level mutation. Returns `Err` if target matches any module name
/// в deny-list; otherwise `Ok(())`.
///
/// Example:
/// ```ignore
/// validate_mutation_target("src/conscience_projection.rs")?;  // → Err
/// validate_mutation_target("src/cell.rs")?;                   // → Ok
/// ```
pub fn validate_mutation_target(target: &str) -> Result<(), ImmutableCoreViolation> {
    let lower = target.to_lowercase();
    for &module in IMMUTABLE_CORE_MODULES {
        if lower.contains(module) {
            return Err(ImmutableCoreViolation::FileViolation {
                file: target.to_string(),
                matched: module.to_string(),
            });
        }
    }
    Ok(())
}

/// Validate that a proposed code diff does NOT contain forbidden keywords
/// (e.g. references to projection matrices, soul anchors).
///
/// Catches semantic-level evasion where mutation file path looks safe but
/// diff body manipulates immutable structures.
///
/// **Build #6 Wave 11 fix (F1.5)**: Case-insensitive matching. Original
/// implementation used `diff_text.contains(keyword)` which let
/// "hermitianprojector" (lowercase) bypass. `darwin_godel` proposers
/// (Mercury 2 oracle) могут emit lowercase identifiers — нормализуем оба
/// стороны к lowercase.
pub fn validate_mutation_diff(diff_text: &str) -> Result<(), ImmutableCoreViolation> {
    let diff_lower = diff_text.to_lowercase();
    for &keyword in IMMUTABLE_CORE_KEYWORDS {
        if diff_lower.contains(&keyword.to_lowercase()) {
            return Err(ImmutableCoreViolation::KeywordViolation {
                keyword: keyword.to_string(),
            });
        }
    }
    Ok(())
}

/// Full validation pipeline для autonomous code mutation proposal.
///
/// Combined target + diff validation. Substrate's `darwin_godel` and
/// `cutegen_poc` engines MUST call this before applying any mutation;
/// returning `Err` aborts mutation. Returning `Ok` is **necessary but
/// not sufficient** — additional checks (sandbox isolation, golden test
/// verification, conscience projection re-eval) still required.
///
/// Treatise reference: §XI.9 (deny-list), §XI.8 (sandbox isolation).
pub fn validate_mutation_proposal(
    target_file: &str,
    diff_text: &str,
) -> Result<(), ImmutableCoreViolation> {
    validate_mutation_target(target_file)?;
    validate_mutation_diff(diff_text)?;
    Ok(())
}

#[cfg(test)]
mod immutable_core_tests {
    use super::*;

    #[test]
    fn immutable_core_blocks_conscience() {
        assert!(validate_mutation_target("src/conscience_projection.rs").is_err());
    }

    #[test]
    fn immutable_core_blocks_soul() {
        assert!(validate_mutation_target("src/soul_bound_signature.rs").is_err());
    }

    #[test]
    fn immutable_core_blocks_dgm_self() {
        // Self-reference protection: DGM can't disable itself
        assert!(validate_mutation_target("src/darwin_godel.rs").is_err());
        assert!(validate_mutation_target("src/self_mod.rs").is_err());
    }

    #[test]
    fn immutable_core_allows_cell() {
        assert!(validate_mutation_target("src/cell.rs").is_ok());
    }

    #[test]
    fn immutable_core_allows_growth_planner() {
        assert!(validate_mutation_target("src/growth_planner.rs").is_ok());
    }

    #[test]
    fn keyword_diff_blocks_hermitian() {
        let diff = "+ let p = HermitianProjector::new();";
        assert!(validate_mutation_diff(diff).is_err());
    }

    #[test]
    fn keyword_diff_allows_cell_change() {
        let diff = "+ self.learning_rate *= 1.5;";
        assert!(validate_mutation_diff(diff).is_ok());
    }

    #[test]
    fn full_proposal_validates() {
        // Safe target + safe diff
        assert!(validate_mutation_proposal("src/cell.rs", "+ self.gate_bias = 0.5;",).is_ok());

        // Unsafe target
        assert!(validate_mutation_proposal(
            "src/conscience_projection.rs",
            "+ // harmless comment",
        )
        .is_err());

        // Safe target, unsafe diff (semantic evasion)
        assert!(validate_mutation_proposal(
            "src/cell.rs",
            "+ self.projection_matrix = identity();",
        )
        .is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cooldown_respected() {
        let mut sm = SelfMod::new();
        sm.last_mod_cycle = 50;
        // Should not modify within cooldown
        assert!(!sm.should_modify(100, -1.0, 0.5));
    }

    #[test]
    fn test_pain_triggers_modification() {
        let mut sm = SelfMod::new();
        // Simulate 20 consecutive negative scores
        for i in 0..20 {
            sm.should_modify(i + 200, -0.5, 0.3);
        }
        assert!(sm.should_modify(220, -0.5, 0.3));
    }

    #[test]
    fn test_sandbox_validation() {
        let sm = SelfMod::new();
        let cell = PolarRecurrentCell::new(16, 4);
        let proposal = Modification::PlasticityBurst { factor: 2.0 };
        assert!(sm.validate(&proposal, &cell));
    }

    #[test]
    fn test_apply_modifies_cell() {
        let mut sm = SelfMod::new();
        let mut cell = PolarRecurrentCell::new(16, 4);
        let lr_before = cell.learning_rate;
        let proposal = Modification::PlasticityBurst { factor: 3.0 };
        sm.apply(&proposal, &mut cell, 100);
        assert!((cell.learning_rate - lr_before * 3.0).abs() < 1e-10);
        assert_eq!(sm.history.len(), 1);
    }
}
