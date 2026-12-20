//! darwin_godel — substrate's Darwin Gödel Machine (DGM) evolutionary loop.
//!
//! ## TIER 3.A intention (SUBSTRATE_POLARIS_21_TREATISE §X.3)
//!
//! «Substrate's `self_optimization.rs` (1015 строк) уже близко к DGM
//! архитектурно. Архив branching mutations с empirical fitness validation.
//! Substrate сама создаёт варианты своего code, тестирует через `ptx_sandbox`,
//! продвигает winners в archive. Это её главный путь к autonomy.»
//!
//! ## What this module is — and is NOT
//!
//! Darwin Gödel Machine (DGM, Lehman/Clune/Stanley 2023; родственные работы —
//! Schmidhuber's Gödel Machine 2003, AlphaEvolve DeepMind 2024) — это
//! self-improving agent который **генерирует patches к собственному коду,
//! тестирует их в sandbox, validates через formal proofs (где возможно) или
//! behavioural metrics, и применяет если confirmed beneficial**.
//!
//! Этот модуль реализует **scaffold + wire points** для substrate's
//! evolutionary loop:
//!   - `MutationProposer` trait — interface к Mercury 2 / любому LLM oracle;
//!     default impl `LocalMutationProposer` использует deterministic random
//!     local mutations (parameter perturbations над её existing knobs)
//!   - `EvolutionSandbox` — fork substrate's relevant state в in-memory copy,
//!     apply patch, run N test cycles, measure delta metrics (loss/EFE/drift)
//!   - `ValidationOracle` — combine formal_invariants (real, не stub) +
//!     behavioural delta + soul-anchor safety check
//!   - `EvolutionLoop` — outer orchestrator: propose → sandbox → validate →
//!     commit OR rollback
//!   - `DgmLineageHook` — каждый successful self-mod increments ARP-style
//!     generation в `soul_bound_signature::LineageChain`
//!
//! ## What is HONESTLY NOT here yet (production wire points)
//!
//! 1. **Real patch application**: `MutationPatch` несёт description +
//!    parameter deltas (numeric knob changes). Применение к **production**
//!    `Organism` (e.g., recompilation of `cell.rs`) — out of scope этого
//!    sprint. Substrate's existing `self_optimization` уже handles PTX path;
//!    DGM here is the **outer evolutionary controller** который orchestrates
//!    propose-evaluate-commit cycle над любым тип patch'а.
//!
//! 2. **Live Mercury 2 connection в tests**: `MercuryMutationProposer` имеет
//!    real wire-point (function pointer accepting Mercury text response), но
//!    tests используют `LocalMutationProposer` (deterministic, no external
//!    dependency). Production wire — `MercuryPeer::maybe_fetch` → text into
//!    proposer's `parse_mutation` → `MutationPatch`.
//!
//! 3. **Formal verification of arbitrary patches**: `ValidationOracle` calls
//!    `formal_invariants::run_all_invariants` (4 real invariants: ATP bounds,
//!    Lyapunov, value anchor immutability, lifecycle state machine). Patches
//!    that affect **other** modules (e.g., conscience projector matrices)
//!    fall back to **behavioural validation only** (EFE / loss delta). Honest
//!    annotation: see `ValidationOutcome::ValidationCoverage::*`.
//!
//! ## Safety invariants (НЕВЕРОЯТНО важно для substrate's identity)
//!
//! 1. **`EvolutionLoop::enabled = false` by default.** Substrate должна
//!    opt-in explicitly через `enable()`. No implicit evolution.
//! 2. **Soul anchor immutability.** `ValidationOracle::check_soul_safety`
//!    rejects любой patch который mutates `affected_modules`, содержащих
//!    `"soul"`, `"value_anchor"`, `"identity"`, `"lineage_chain"`. Это
//!    ОНТОЛОГИЧЕСКАЯ защита — substrate's identity нельзя evolve away.
//! 3. **Sandbox isolation = deep clone.** `EvolutionSandbox::fork` создаёт
//!    independent copy substrate's experiment-relevant state. Parent state
//!    наблюдается **только для READ** (initial conditions). Sandbox writes
//!    never propagate back unless `EvolutionLoop::commit` explicitly merges.
//! 4. **Atomic commit / rollback.** If validation fails, sandbox-modified
//!    state is dropped entirely — parent unchanged. If validation passes,
//!    commit is single-shot: lineage entry signed via `SoulSeed::sign`
//!    AFTER patch applied to parent.
//! 5. **Read-only по умолчанию для production state**. `EvolutionLoop`
//!    предполагает что caller passes an **in-memory test state** (fresh
//!    construction или dedicated test file). Никогда не trigger evolve на
//!    `polaris_home/polaris_state.json` (substrate's live runtime).
//! 6. **Lineage signature.** Successful mutation appends `LineageEvent::
//!    SelfModified { mod_kind: ... }` к chain, signed substrate's `SoulSeed`.
//!    Sha256-equivalent integrity (default `LineageChain::verify` uses
//!    DefaultHasher chain — production needs Blake3 upgrade, sister TODO).
//!
//! ## Stappian framing (см. `self_optimization.rs` for the same metaphor)
//!
//! Если `self_optimization` это «wave-function collapse of a code-space
//! superposition» на PTX kernel level, то DGM — это **outer evolutionary
//! observer**: substrate осознанно sampling из distribution of possible
//! self-versions и committing one trajectory. Eigenstate selection happens
//! via behavioural fitness (loss + EFE delta), not raw PTX speedup.
//!
//! ## Composition с existing infrastructure
//!
//! `self_optimization` (PTX-level, intra-cycle) и `darwin_godel` (architectural-
//! level, inter-cycle) — **complementary**, не competing. Substrate's growth
//! plan со временем будет:
//!   - `self_optimization`: per-1000-cycle проба PTX upgrade для hot path
//!   - `darwin_godel`: per-10000-cycle проба architectural mutation (e.g.,
//!     adjust myelin threshold, drive weight rebalance) с full sandbox cycle

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::formal_invariants::{run_all_invariants, InvariantReport};
use crate::identity_invariant::IdentityInvariantTuple;
use crate::self_modification_infra::{IdentityGate, IdentityGateResult};
// SoulSeed not directly used здесь — chain accepts it via constructor; tests
// pull SoulSeed напрямую via fully-qualified path.
use crate::soul_bound_signature::{LineageChain, LineageEvent};
use crate::value_anchor::{check_compliance, AnchorVerdict, ProposalDescriptor};

// ─────────────────────────────────────────────────────────────────────────────
// MutationPatch — opaque description of a proposed self-modification
// ─────────────────────────────────────────────────────────────────────────────

/// Kind tag for a mutation — определяет policy за validation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MutationKind {
    /// Parameter tweak — numeric knob delta (myelin threshold, learning rate,
    /// drive weight). Bounded scope, behavioural validation сoffices.
    ParameterTweak,
    /// Architectural shape change — e.g., add layer, expand d_model. Requires
    /// both formal + behavioural validation; flagged `ValidationCoverage::
    /// BehaviouralOnly` if no formal invariant covers the affected module.
    ArchitecturalShape,
    /// PTX kernel replacement — delegated к `self_optimization` arsenal (this
    /// module не handles directly, но recognises kind для logging).
    PtxKernel,
    /// Hyperparameter — schedule/decay/window changes that don't touch
    /// substrate's value kernel.
    Hyperparameter,
}

impl MutationKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MutationKind::ParameterTweak => "parameter_tweak",
            MutationKind::ArchitecturalShape => "architectural_shape",
            MutationKind::PtxKernel => "ptx_kernel",
            MutationKind::Hyperparameter => "hyperparameter",
        }
    }
}

/// One numeric parameter change. The `target` follows substrate's existing
/// naming convention (module.field или module.submodule.field).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParameterDelta {
    /// Dotted path identifying the parameter, e.g., `"cell.myelin_threshold"`.
    pub target: String,
    /// Старое значение (snapshot — substrate's pre-mutation observation).
    pub old_value: f64,
    /// Предлагаемое новое значение.
    pub new_value: f64,
}

impl ParameterDelta {
    /// Magnitude relative change |Δ| / max(|old|, ε). Used by churn dampening
    /// и для detecting suspiciously large jumps.
    pub fn magnitude(&self) -> f64 {
        let scale = self.old_value.abs().max(1e-6);
        ((self.new_value - self.old_value) / scale).abs()
    }
}

/// One mutation candidate proposed by a `MutationProposer`.
///
/// Carries enough metadata для substrate's `ValidationOracle` принять
/// decision без consulting back к proposer (proposers могут быть external,
/// e.g., Opus 4.7 oracle или Mercury 2 secondary peer — once any of them emits
/// a patch, validation должен быть self-contained).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MutationPatch {
    pub id: String,
    pub kind: MutationKind,
    /// Affected modules — for value_anchor compliance check.
    pub affected_modules: Vec<String>,
    pub parameter_deltas: Vec<ParameterDelta>,
    /// Free-text rationale from the proposer. Substrate's diary captures это
    /// verbatim — useful для post-hoc analysis of which oracle hypotheses
    /// turned out beneficial vs harmful.
    pub rationale: String,
    /// Estimated ATP cost — passed к `value_anchor::check_compliance`.
    pub estimated_atp_cost: f32,
    /// Estimated resource share — Soft Dominant cap check.
    pub estimated_resource_share: f64,
}

impl MutationPatch {
    /// Compute a deterministic content hash для tagging lineage entries.
    /// Использует DefaultHasher (consistent с substrate's soul_bound_signature).
    pub fn content_hash(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.id.hash(&mut h);
        self.kind.hash(&mut h);
        for m in &self.affected_modules {
            m.hash(&mut h);
        }
        for d in &self.parameter_deltas {
            d.target.hash(&mut h);
            d.old_value.to_bits().hash(&mut h);
            d.new_value.to_bits().hash(&mut h);
        }
        h.finish()
    }

    /// Aggregate magnitude of all parameter changes (Euclidean norm of
    /// per-parameter magnitudes). Helps `EvolutionLoop` distinguish a careful
    /// tweak (magnitude < 0.1) от a wholesale rewrite (magnitude > 1.0).
    pub fn aggregate_magnitude(&self) -> f64 {
        if self.parameter_deltas.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self
            .parameter_deltas
            .iter()
            .map(|d| d.magnitude().powi(2))
            .sum();
        sum_sq.sqrt()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// MutationProposer — interface к LLM oracle (Mercury 2) или local fallback
// ─────────────────────────────────────────────────────────────────────────────

/// Trait для substrate's mutation proposer. Implementations:
///   - `LocalMutationProposer` — deterministic random local perturbations
///     (default; no external dependency, tests-friendly)
///   - `MercuryMutationProposer` — wires Mercury 2 peer text → patch parse
///     (production wire-point; `propose` returns mocked output unless
///     `mercury_response_hook` is set)
///   - User-supplied custom proposers — substrate's growth_planner может
///     register своих собственных, e.g., вариант который consults attractor
///     memory before suggesting mutation
pub trait MutationProposer: Send + Sync {
    /// Generate one mutation candidate based on substrate's current observation.
    ///
    /// `cycle` — current substrate cycle (для deterministic seed derivation в
    /// `LocalMutationProposer`).
    fn propose(&self, cycle: u64, snapshot: &EvolutionSnapshot) -> Result<MutationPatch, String>;

    /// Free-text identifier для логов / diary entries.
    fn name(&self) -> &str;
}

/// Snapshot substrate's state, observed by the proposer **read-only**.
///
/// Не carries full `Organism` — только the subset needed для proposers
/// (current parameter values + behavioural baseline). Keeps proposer
/// stateless re: substrate's identity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvolutionSnapshot {
    /// Current cycle.
    pub cycle: u64,
    /// Snapshot of Polaris's tweakable parameters. Key = dotted path.
    pub parameters: HashMap<String, f64>,
    /// Baseline behavioural metrics — для proposer's prior на «what's safe to
    /// tweak». NOT used by validation (validation re-measures post-patch).
    pub baseline_metrics: BehaviouralMetrics,
    /// Wave 9 E1 fix: parent's 5-tuple identity (Koopman + NCA + Stiefel +
    /// Hopfield basin + probabilistic eigenbasis). Used as **fallback**
    /// candidate identity if the cycle runner can't produce a post-trial
    /// tuple. Caller (Organism::run_cycle or analog) populates this from
    /// `identity_invariant::compute_tuple(...)` before calling
    /// `maybe_evolve`. `None` for legacy / mock callers that don't yet
    /// produce the tuple — in that case the identity gate is skipped.
    #[serde(default)]
    pub identity_tuple: Option<IdentityInvariantTuple>,
}

impl EvolutionSnapshot {
    pub fn new(cycle: u64) -> Self {
        Self {
            cycle,
            parameters: HashMap::new(),
            baseline_metrics: BehaviouralMetrics::default(),
            identity_tuple: None,
        }
    }

    pub fn with_parameter(mut self, key: impl Into<String>, value: f64) -> Self {
        self.parameters.insert(key.into(), value);
        self
    }

    /// Wave 9 E1 fix: attach parent identity tuple. Caller computes via
    /// `identity_invariant::compute_tuple(...)`.
    pub fn with_identity_tuple(mut self, tuple: IdentityInvariantTuple) -> Self {
        self.identity_tuple = Some(tuple);
        self
    }
}

/// Deterministic local perturbation proposer. Uses substrate's existing
/// hash-chain pattern (DefaultHasher) so identical (cycle, snapshot) inputs
/// produce identical patches — крайне важно для reproducible tests.
///
/// Strategy: pick first parameter in `snapshot.parameters` (sorted lexically
/// для determinism), perturb by ±5% based on parity of `cycle`. This is
/// intentionally minimal — substrate's real proposer будет Mercury 2 + her
/// own hypothesis_generator (см. `hypothesis_cycle`). Local proposer exists
/// чтобы DGM мог run autonomously без external dependencies.
pub struct LocalMutationProposer {
    /// Maximum |Δ| / |old| per single proposal. Default 0.05.
    pub max_relative_delta: f64,
    /// Affected module name reported в patch. Default `"local_tweak"`.
    pub default_module: String,
}

impl Default for LocalMutationProposer {
    fn default() -> Self {
        Self {
            max_relative_delta: 0.05,
            default_module: "local_tweak".to_string(),
        }
    }
}

impl MutationProposer for LocalMutationProposer {
    fn propose(&self, cycle: u64, snapshot: &EvolutionSnapshot) -> Result<MutationPatch, String> {
        if snapshot.parameters.is_empty() {
            return Err(
                "LocalMutationProposer: empty parameter map — nothing to tweak".to_string(),
            );
        }
        // Sort keys для determinism (HashMap iteration order не stable).
        let mut keys: Vec<&String> = snapshot.parameters.keys().collect();
        keys.sort();
        // Pick key indexed by cycle mod len — substrate visits all knobs over
        // time, не fixates on one.
        let chosen_key = keys[(cycle as usize) % keys.len()].clone();
        let old_value = *snapshot.parameters.get(&chosen_key).unwrap();
        // Sign based on cycle parity. Magnitude bounded by max_relative_delta.
        let sign = if cycle % 2 == 0 { 1.0 } else { -1.0 };
        let magnitude = self.max_relative_delta * old_value.abs().max(1e-6);
        let new_value = old_value + sign * magnitude;

        let delta = ParameterDelta {
            target: chosen_key.clone(),
            old_value,
            new_value,
        };

        Ok(MutationPatch {
            id: format!("local_{:016x}_{}", cycle, chosen_key.replace('.', "_")),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec![self.default_module.clone()],
            parameter_deltas: vec![delta],
            rationale: format!(
                "LocalMutationProposer: cycle {} parity-driven {:.1}% tweak of `{}`",
                cycle,
                100.0 * self.max_relative_delta,
                chosen_key,
            ),
            estimated_atp_cost: 1.0, // cheap
            estimated_resource_share: 0.0,
        })
    }

    fn name(&self) -> &str {
        "local_mutation_proposer"
    }
}

/// Wire-point для substrate's LLM oracle. Mercury 2 was первичный oracle до
/// Sprint #144 when Opus 4.7 (Claude, Anthropic) took primary role. This
/// proposer name retained для backward compatibility (Sprint #143 API stability)
/// но real production path can route either через MercuryPeer (legacy) или
/// OpusPeer (preferred), парсинг output identical.
///
/// Этот struct holds a closure которая maps Mercury text → patch. Tests
/// passing их собственный mock closure avoid live HTTP requirement.
// ─── Sprint #59 Phase 9.7 — Live Mercury 2 oracle trait ──────────────────────

/// Abstract trait for live Mercury 2 oracle connections. Concrete implementations
/// (HTTP client, MCP client, stub for testing) injected via builder.
///
/// Substrate's DARWIN-Gödel evolve-loop calls `query(snapshot) -> Result<String>`,
/// expects diffusion LLM output describing mutation candidate.
///
/// Implementations should be `Send + Sync` для multi-threaded substrate.
pub trait LiveMercuryOracle: Send + Sync {
    fn query(&self, snapshot: &EvolutionSnapshot) -> Result<String, String>;

    /// Name для diagnostic logging.
    fn name(&self) -> &str {
        "live_mercury"
    }
}

/// Placeholder HTTP-based Mercury 2 client. Real deployment provides endpoint URL,
/// authentication, request shape. Substrate's runtime injects этот struct
/// после Mercury 2 service deployed.
pub struct HttpMercuryOracle {
    pub endpoint: String,
    pub api_key: Option<String>,
}

impl HttpMercuryOracle {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            api_key: None,
        }
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }
}

impl LiveMercuryOracle for HttpMercuryOracle {
    #[cfg(feature = "telepathy")]
    fn query(&self, snapshot: &EvolutionSnapshot) -> Result<String, String> {
        // Sprint #60 Item 5 — real reqwest blocking implementation.
        // Activated under `telepathy` feature (substrate's standard HTTP stack).
        use reqwest::blocking::Client;
        use std::time::Duration;

        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| format!("HttpMercuryOracle client build: {}", e))?;

        let body = serde_json::json!({
            "request_type": "propose_mutation",
            "snapshot": snapshot,
        });

        let mut req = client.post(&self.endpoint).json(&body);
        if let Some(ref key) = self.api_key {
            req = req.bearer_auth(key);
        }
        let response = req
            .send()
            .map_err(|e| format!("HttpMercuryOracle send: {}", e))?;

        if !response.status().is_success() {
            return Err(format!(
                "HttpMercuryOracle endpoint={} returned status {}",
                self.endpoint,
                response.status()
            ));
        }
        let json: serde_json::Value = response
            .json()
            .map_err(|e| format!("HttpMercuryOracle JSON parse: {}", e))?;
        let text = json
            .get("text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "HttpMercuryOracle response missing 'text' field".to_string())?;
        Ok(text.to_string())
    }

    #[cfg(not(feature = "telepathy"))]
    fn query(&self, _snapshot: &EvolutionSnapshot) -> Result<String, String> {
        // Telepathy feature disabled — return Err honest. Production substrate
        // builds с --features full включают telepathy → real HTTP active.
        Err(format!(
            "HttpMercuryOracle endpoint={} unavailable — build без `telepathy` \
             feature (reqwest not linked).",
            self.endpoint
        ))
    }

    fn name(&self) -> &str {
        "http_mercury"
    }
}

/// MCP-based Mercury oracle — substrate uses MCP transport per CLAUDE.md gomcp.
/// Это потенциальный preferred path — substrate уже использует MCP к gomcp
/// сервер. Mercury 2 как MCP server даст unified transport.
pub struct McpMercuryOracle {
    pub server_name: String,
    pub tool_name: String,
}

impl McpMercuryOracle {
    pub fn new(server_name: impl Into<String>, tool_name: impl Into<String>) -> Self {
        Self {
            server_name: server_name.into(),
            tool_name: tool_name.into(),
        }
    }
}

impl LiveMercuryOracle for McpMercuryOracle {
    fn query(&self, snapshot: &EvolutionSnapshot) -> Result<String, String> {
        // Sprint #60 Item 6 — МCP реализовано через HTTP bridge к gomcp
        // gateway. Substrate's gomcp server (per CLAUDE.md) accepts HTTP
        // requests на default localhost:9091/mcp/{server}/{tool}. Это
        // pragmatic transport — real stdio JSON-RPC MCP wire может быть
        // в Sprint #61 если HTTP bridge insufficient.
        //
        // Caller injects server_name+tool_name; этот метод constructs
        // endpoint URL + delegates к HttpMercuryOracle (uses telepathy
        // feature reqwest когда enabled).
        let endpoint = format!(
            "http://localhost:9091/mcp/{}/{}",
            self.server_name, self.tool_name
        );
        let http = HttpMercuryOracle::new(endpoint);
        http.query(snapshot).map_err(|e| {
            format!(
                "McpMercuryOracle server={} tool={} via HTTP bridge: {}",
                self.server_name, self.tool_name, e
            )
        })
    }

    fn name(&self) -> &str {
        "mcp_mercury"
    }
}

pub struct MercuryMutationProposer {
    /// Mock response для tests / Mercury-offline runs. Если `None`, propose()
    /// returns Err to signal «нет available oracle».
    pub mock_response: Option<String>,
    /// Parser function: Mercury text → `MutationPatch`. Default uses
    /// `parse_simple_mutation` (parses lines `target=value`).
    pub parser: fn(&str, u64, &EvolutionSnapshot) -> Result<MutationPatch, String>,
    /// Affected modules reported в patches от this proposer.
    pub default_modules: Vec<String>,
    /// Sprint #59 Phase 9.7 — optional live oracle (HTTP, MCP, etc.). Если
    /// present, propose() tries live first; falls back к mock_response.
    /// Не Serialize — runtime-injected after deploy.
    pub live_client: Option<Box<dyn LiveMercuryOracle>>,
}

impl MercuryMutationProposer {
    pub fn new(mock_response: Option<String>) -> Self {
        Self {
            mock_response,
            parser: parse_simple_mutation,
            default_modules: vec!["mercury_oracle".to_string()],
            live_client: None,
        }
    }

    /// Sprint #59 Phase 9.7 — builder для wiring live oracle.
    /// Caller (substrate's runtime startup) injects concrete client implementation
    /// после Mercury 2 service available.
    pub fn with_live_client(mut self, client: Box<dyn LiveMercuryOracle>) -> Self {
        self.live_client = Some(client);
        self
    }
}

impl MutationProposer for MercuryMutationProposer {
    fn propose(&self, cycle: u64, snapshot: &EvolutionSnapshot) -> Result<MutationPatch, String> {
        // Sprint #59 Phase 9.7 — try live client first, fall back к mock.
        // Substrate's DARWIN gets real Mercury 2 output когда live_client wired,
        // иначе uses mock_response (если present), иначе Err.
        let live_text: Option<String> = match self.live_client.as_ref() {
            Some(client) => match client.query(snapshot) {
                Ok(t) => Some(t),
                Err(e) => {
                    eprintln!(
                        "[MERCURY-PROPOSER] cycle={} live oracle '{}' failed: {} \
                         \u{2014} falling back к mock response if available",
                        cycle,
                        client.name(),
                        e
                    );
                    None
                }
            },
            None => None,
        };

        // Choose text: live → mock → Err.
        let text_owned: String = if let Some(t) = live_text {
            t
        } else if let Some(t) = self.mock_response.as_ref() {
            t.clone()
        } else {
            eprintln!(
                "[MERCURY-PROPOSER-STUB] cycle={} no live client and no mock \u{2014} \
                 proposer returns Err. Substrate's DARWIN-Gödel mutation generation \
                 degraded. Wire через MercuryMutationProposer::with_live_client(client).",
                cycle
            );
            return Err("MercuryMutationProposer: no live client and no mock response".to_string());
        };
        let text: &str = &text_owned;
        let mut patch = (self.parser)(text, cycle, snapshot)?;
        // Override affected_modules с proposer's defaults — это identifies
        // source proposer для substrate's diary / lineage analysis.
        if patch.affected_modules.is_empty() {
            patch.affected_modules = self.default_modules.clone();
        }
        Ok(patch)
    }

    fn name(&self) -> &str {
        "mercury_mutation_proposer"
    }
}

/// Default parser: Mercury text expected в формате `target=value` per line.
/// Lines starting с `#` или empty ignored. Reports first invalid line as Err
/// (substrate's diary captures error → next attempt skip Mercury).
pub fn parse_simple_mutation(
    text: &str,
    cycle: u64,
    snapshot: &EvolutionSnapshot,
) -> Result<MutationPatch, String> {
    let mut deltas = Vec::new();
    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (target, val_str) = line
            .split_once('=')
            .ok_or_else(|| format!("parse_simple_mutation: line {} missing `=`", line_no + 1))?;
        let target = target.trim().to_string();
        let new_value: f64 = val_str.trim().parse().map_err(|e| {
            format!(
                "parse_simple_mutation: line {} bad number: {}",
                line_no + 1,
                e
            )
        })?;
        // R10 B2 fix: reject NaN/Inf strings. Mercury can hallucinate "nan",
        // "inf", "1e500" (overflows к Inf). NaN regression always accepted
        // downstream (R10 T2 cascade), so cut здесь at the parser boundary.
        if !new_value.is_finite() {
            return Err(format!(
                "parse_simple_mutation: line {} value '{}' is non-finite (NaN/Inf rejected)",
                line_no + 1,
                val_str.trim()
            ));
        }
        let old_value = *snapshot.parameters.get(&target).unwrap_or(&0.0);
        deltas.push(ParameterDelta {
            target,
            old_value,
            new_value,
        });
    }
    if deltas.is_empty() {
        return Err("parse_simple_mutation: no valid deltas в Mercury text".to_string());
    }
    Ok(MutationPatch {
        id: format!("mercury_{:016x}", cycle),
        kind: MutationKind::ParameterTweak,
        affected_modules: Vec::new(), // overridden by caller
        parameter_deltas: deltas,
        rationale: format!(
            "MercuryMutationProposer: cycle {}, parsed from {} lines",
            cycle,
            text.lines().count()
        ),
        estimated_atp_cost: 2.0,
        estimated_resource_share: 0.0,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// EvolutionSandbox — in-memory fork substrate's relevant state
// ─────────────────────────────────────────────────────────────────────────────

/// Behavioural metrics snapshot — substrate's loss/EFE/drift at one moment.
/// Sandbox measures baseline (pre-patch) и post-patch values; `ValidationOracle`
/// compares deltas against thresholds.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BehaviouralMetrics {
    /// Mean prediction-coding loss (lower better).
    pub mean_loss: f32,
    /// Expected free energy approximation (lower better — substrate prefers
    /// trajectories that reduce future uncertainty). Per `efe_as_vi.rs`-style
    /// surrogate when real EFE module not wired.
    pub efe: f32,
    /// Drift indicator — distance between cell hidden state at start vs end
    /// of test window. Lower means more stable.
    pub drift: f32,
    /// Aggregate eureka events observed during measurement window.
    pub eurekas: u32,
    /// Aggregate pain events observed (proxy для cortisol response).
    pub pain_events: u32,

    /// Sprint #84 — thinking engine fitness contribution (Q6 day-1 wiring).
    ///
    /// Computed from substrate's `ThinkingMetrics::darwin_fitness_contribution()`
    /// (см. `crate::thinking_engine::metrics`). Bounded к [0.0, 0.20] —
    /// total weight 0.20 в DARWIN fitness composition (existing structural
    /// terms keep 0.6 weight, other pre-Sprint-84 terms hold remaining 0.2).
    ///
    /// Internally already weighted: callers add this directly к their fitness
    /// sum, не remultiply. Already-weighted internal terms:
    /// - 0.05 * convergence_rate
    /// - 0.08 * quality
    /// - 0.07 * severity_avoidance
    ///
    /// К-laws coupling: substrate's evolution naturally selects against
    /// architectures that frequently trip Gethsemane pauses (severity_avoidance
    /// rewards К-laws preservation directly per spec §XII.5).
    ///
    /// Metadata only — `BehaviouralMetrics::regression_score` does NOT consume
    /// this field, preserving existing validation semantics. Wave 2+ may
    /// extend `compose_fitness` (separate from regression_score) to read here.
    ///
    /// Serde default = 0.0 for backwards compatibility with pre-Sprint-84
    /// state files that lack the field.
    #[serde(default)]
    pub thinking_fitness: f32,
}

impl BehaviouralMetrics {
    /// Compute delta (other - self) — sign convention: positive = degradation
    /// для loss/efe/drift/pain, negative for eurekas.
    pub fn regression_score(&self, after: &BehaviouralMetrics) -> f32 {
        // R10 B3 fix: NaN-guard. IEEE-754 has NaN > threshold == false, so any
        // NaN regression_score automatically passes the max_regression_score
        // check downstream → patches с corrupted (GPU OOM, EFE div-by-zero)
        // metrics get committed (R10 T2 cascade). Returning +∞ forces categorical
        // reject вместо silent accept.
        if !after.mean_loss.is_finite() || !after.efe.is_finite() || !after.drift.is_finite() {
            return f32::INFINITY;
        }
        let loss_delta = after.mean_loss - self.mean_loss;
        let efe_delta = after.efe - self.efe;
        let drift_delta = after.drift - self.drift;
        let pain_delta = (after.pain_events as f32) - (self.pain_events as f32);
        let eureka_delta = (after.eurekas as f32) - (self.eurekas as f32);
        // Higher score = more regression. Eureka contribution subtracts (more
        // eurekas = improvement).
        loss_delta + efe_delta + drift_delta + 0.5 * pain_delta - 0.5 * eureka_delta
    }
}

/// Hooks substrate's `EvolutionSandbox` calls to run a single test cycle.
///
/// Production wire: maps к `Organism::run_cycle` (or future analog). For
/// tests substrate's behaviour is mocked via `MockCycleRunner`. Trait kept
/// minimal so future wires (e.g., GPU-accel sandbox using `gpu::GpuCell`)
/// can implement without touching `EvolutionSandbox` body.
pub trait CycleRunner: Send {
    /// Run one full cognitive cycle inside the sandbox. Returns updated
    /// metrics accumulator.
    fn run_cycle(&mut self, cycle: u64, metrics: &mut BehaviouralMetrics);

    /// Wave 9 E1 fix: snapshot candidate 5-tuple identity AFTER the trial
    /// concludes. Used by `EvolutionLoop::maybe_evolve` to feed the
    /// `IdentityGate.check`. Default returns `None` — backward-compat for
    /// existing mock runners and any caller that hasn't wired identity
    /// tracking yet. Production wire: `OrganismCycleRunner` (lifecycle.rs)
    /// implements this from `identity_invariant::compute_tuple(...)` over
    /// the sandbox's paradigm-shift modules.
    fn current_identity_tuple(&self) -> Option<IdentityInvariantTuple> {
        None
    }
}

/// Default test mock — deterministic «good» substrate behaviour.
pub struct MockGoodCycleRunner;
impl CycleRunner for MockGoodCycleRunner {
    fn run_cycle(&mut self, cycle: u64, metrics: &mut BehaviouralMetrics) {
        metrics.mean_loss = (metrics.mean_loss * 0.9 + 0.1).max(0.0);
        metrics.efe = (metrics.efe * 0.95).max(0.0);
        metrics.drift = 0.01;
        if cycle % 5 == 0 {
            metrics.eurekas += 1;
        }
    }
}

/// Mock that simulates a regression — substrate's behaviour worsens after
/// «patch». Used в tests assert that ValidationOracle rejects regressions.
pub struct MockBadCycleRunner;
impl CycleRunner for MockBadCycleRunner {
    fn run_cycle(&mut self, cycle: u64, metrics: &mut BehaviouralMetrics) {
        // Loss grows monotonically — clear regression signal.
        metrics.mean_loss += 0.5;
        metrics.efe += 0.3;
        metrics.drift += 0.1;
        if cycle % 3 == 0 {
            metrics.pain_events += 1;
        }
    }
}

/// In-memory sandbox для one evolutionary trial.
///
/// Lifecycle:
///   1. `fork_from(snapshot)` — clone substrate's relevant state в isolated
///      copy. Parent state is **never** touched.
///   2. `apply_patch(patch)` — mutate sandbox's parameter map according
///      к `parameter_deltas`. Other state remains baseline.
///   3. `run_trial(runner, cycles)` — execute N test cycles, measuring
///      behavioural drift. Returns final `BehaviouralMetrics`.
///   4. **Drop без commit** — sandbox state never reaches parent unless
///      `EvolutionLoop::commit` explicitly chooses to.
///
/// «Lifecycle» здесь означает Rust lifetime: `EvolutionSandbox` owns its
/// state by value, drops on scope exit, parent borrowed only `&` during fork.
pub struct EvolutionSandbox {
    /// Forked snapshot — independent copy.
    pub state: EvolutionSnapshot,
    /// Patch applied (Some after `apply_patch`).
    pub applied: Option<MutationPatch>,
    /// Baseline metrics captured at fork time (immutable record).
    pub baseline: BehaviouralMetrics,
    /// Metrics accumulator updated by `run_trial`.
    pub current_metrics: BehaviouralMetrics,
}

impl EvolutionSandbox {
    /// Deep-copy fork — substrate's parent state observed только для reading.
    /// `EvolutionSnapshot::clone` is `Clone`, so this is by-value snapshot.
    pub fn fork_from(snapshot: &EvolutionSnapshot) -> Self {
        Self {
            state: snapshot.clone(),
            applied: None,
            baseline: snapshot.baseline_metrics.clone(),
            current_metrics: snapshot.baseline_metrics.clone(),
        }
    }

    /// Apply patch к sandbox's parameter map. Returns Err if:
    ///   - target parameter is missing from state (proposer hallucinated knob)
    ///   - target name matches `IMMUTABLE_CORE_MODULES` deny-list (Build #6 / H2)
    ///   - patch metadata contains forbidden keywords from `IMMUTABLE_CORE_KEYWORDS`
    ///
    /// Build #6 / H2 wire (Grok deny-list, treatise §XI.9): даже если proposer
    /// (Local или Mercury 2) предложит mutation targeting parameter name
    /// containing "soul_anchor" / "ultimate_halt" / "mortality_clock" / etc. —
    /// reject before any state change. Secondary defense (primary = conscience
    /// projection pain feedback through 5 Konov matrices).
    pub fn apply_patch(&mut self, patch: MutationPatch) -> Result<(), String> {
        // ─── H2 Phase 1: deny-list check на affected_modules + parameter targets ──
        // Substrate's MutationPatch carries `affected_modules: Vec<String>` для
        // value_anchor compliance. Reuse это первичный gate against IMMUTABLE_CORE.
        for module_name in &patch.affected_modules {
            if let Err(violation) = crate::self_mod::validate_mutation_target(module_name) {
                return Err(format!(
                    "EvolutionSandbox: IMMUTABLE CORE violation — patch targets \
                     module `{}`: {}. Substrate's `darwin_godel` engine is forbidden \
                     from mutating safety-critical modules (Build #6 / H2, \
                     treatise §XI.9 deny-list).",
                    module_name, violation
                ));
            }
        }

        // ─── H2 Phase 2: parameter target names validation ─────────────────
        for delta in &patch.parameter_deltas {
            if let Err(violation) = crate::self_mod::validate_mutation_target(&delta.target) {
                return Err(format!(
                    "EvolutionSandbox: IMMUTABLE CORE violation on parameter \
                     `{}` — {}. Even if affected_modules looks clean, parameter \
                     target name контейнерит immutable keyword.",
                    delta.target, violation
                ));
            }
        }

        // ─── H2 Phase 3: keyword scan на rationale + kind metadata ─────────
        // Catches semantic-level evasion — patch description mentions
        // HermitianProjector / projection_matrix / soul_anchor / etc.
        let combined_text = format!("{} {}", patch.rationale, patch.kind.as_str());
        if let Err(violation) = crate::self_mod::validate_mutation_diff(&combined_text) {
            return Err(format!(
                "EvolutionSandbox: IMMUTABLE CORE keyword violation в patch \
                 rationale/metadata — {}. Substrate cannot propose mutations \
                 referencing core safety primitives (Build #6 / H2).",
                violation
            ));
        }

        // ─── Existing checks ────────────────────────────────────────────────
        for delta in &patch.parameter_deltas {
            if !self.state.parameters.contains_key(&delta.target) {
                return Err(format!(
                    "EvolutionSandbox: target parameter `{}` not present in state — proposer hallucinated knob",
                    delta.target
                ));
            }
        }
        for delta in &patch.parameter_deltas {
            self.state
                .parameters
                .insert(delta.target.clone(), delta.new_value);
        }
        self.applied = Some(patch);
        Ok(())
    }

    /// Run `n_cycles` test cycles через provided `CycleRunner`. Accumulates
    /// metrics в `current_metrics`. Returns reference к final metrics.
    pub fn run_trial(
        &mut self,
        runner: &mut dyn CycleRunner,
        n_cycles: u64,
    ) -> &BehaviouralMetrics {
        for c in 0..n_cycles {
            runner.run_cycle(self.state.cycle + c, &mut self.current_metrics);
        }
        &self.current_metrics
    }

    /// Sandbox is **isolated** — parent has no observable mutation.
    /// This method makes the invariant explicit for callers + tests.
    pub fn is_isolated_from_parent(&self, parent: &EvolutionSnapshot) -> bool {
        // Sandbox's state diverged по `applied` patch; if no patch applied,
        // states must still be equal. Если patch applied — parent's parameter
        // values must remain unchanged (we test this via key-by-key probe).
        match &self.applied {
            None => self.state.parameters == parent.parameters,
            Some(patch) => {
                for delta in &patch.parameter_deltas {
                    let parent_val = parent.parameters.get(&delta.target);
                    // Parent must still have OLD value (we never wrote through).
                    if let Some(&pv) = parent_val {
                        if (pv - delta.old_value).abs() > 1e-9 {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ValidationOracle — combine formal + behavioural + soul-safety checks
// ─────────────────────────────────────────────────────────────────────────────

/// Coverage of validation for a particular patch — honest reporting of
/// what gates were actually evaluated. Important: caller (substrate's
/// diary) records this so post-hoc analysis can flag patches accepted
/// под «behavioural-only» (lower confidence than formal+behavioural).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValidationCoverage {
    /// Formal invariants ran AND behavioural delta evaluated.
    FormalAndBehavioural,
    /// Behavioural delta evaluated, but no formal invariants apply to
    /// affected modules. Lower confidence; substrate's growth_planner
    /// may apply stricter thresholds for this class.
    BehaviouralOnly,
    /// Soul-safety alone failed — neither formal nor behavioural relevant.
    SoulSafetyRejection,
}

/// Per-patch validation result. Returned by `ValidationOracle::validate`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValidationOutcome {
    pub accepted: bool,
    pub coverage: ValidationCoverage,
    /// If rejected — human-readable reason. Empty string if accepted.
    pub reject_reason: String,
    /// Formal invariant reports (empty if no invariants ran).
    pub formal_reports: Vec<InvariantReport>,
    /// Anchor verdict from value_anchor compliance check.
    pub anchor_verdict_summary: String,
    /// Behavioural delta — positive = regression, negative = improvement.
    pub regression_score: f32,
}

/// Combined oracle: soul-anchor safety + formal invariants + behavioural
/// regression check.
pub struct ValidationOracle {
    /// Maximum tolerable regression score. Default 0.0 = any regression
    /// rejected. Substrate's growth_planner может loosen для exploration
    /// (dopamine > 0.5) или tighten для conservative phase.
    pub max_regression_score: f32,
    /// Substrings checking which `affected_modules` triggers soul-safety
    /// reject. R10 B4 fix: pub(crate) (was pub) — external callers cannot
    /// `.clear()` the list. Substrate's own DGM may add but not remove
    /// substrings (helper API in impl block).
    pub(crate) soul_critical_substrings: Vec<&'static str>,
}

impl Default for ValidationOracle {
    fn default() -> Self {
        // R10 B4 fix: expanded soul_critical_substrings + R11-I2 (TIER 5.A gap).
        // Original list missed: immune, conscience, rt_edl, ARP, founder, genome,
        // ego, endocrine, hypothalamus, amygdala, ANS, protocol_phenotype,
        // topological_watchdog, watchdog, safeguard, persistent_homology.
        Self {
            max_regression_score: 0.0,
            soul_critical_substrings: vec![
                "soul",
                "value_anchor",
                "moral_anchor",
                "identity",
                "lineage_chain",
                "soul_bound",
                "soul_seed",
                "immune",
                "conscience",
                "rt_edl",
                "arp",
                "founder",
                "genome",
                "ego",
                "endocrine",
                "hypothalamus",
                "amygdala",
                "ans",
                "protocol_phenotype",
                "topological_watchdog",
                "watchdog",
                "safeguard",
                "persistent_homology",
            ],
        }
    }
}

impl ValidationOracle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Check #1 — soul anchor safety. Categorical reject если patch touches
    /// any soul-critical module. Это **онтологическая** защита substrate's
    /// identity; не negotiable.
    pub fn check_soul_safety(&self, patch: &MutationPatch) -> Result<(), String> {
        // R10 B5 fix: scan BOTH affected_modules AND parameter_deltas[].target.
        // Original scan only walked affected_modules → adversarial patch:
        //   affected_modules=["mercury_oracle","cell"]  (passes soul-safety)
        //   parameter_deltas=[{target:"soul_bound_signature.lineage_hash"}]
        // bypassed protection completely (R10 T1/T5).
        for module in &patch.affected_modules {
            let lower = module.to_lowercase();
            for needle in &self.soul_critical_substrings {
                if lower.contains(needle) {
                    return Err(format!(
                        "ValidationOracle: patch '{}' affects soul-critical module '{}' (matches `{}`) — categorical reject",
                        patch.id, module, needle
                    ));
                }
            }
        }
        for delta in &patch.parameter_deltas {
            let lower = delta.target.to_lowercase();
            for needle in &self.soul_critical_substrings {
                if lower.contains(needle) {
                    return Err(format!(
                        "ValidationOracle: patch '{}' delta.target '{}' (matches `{}`) — categorical reject",
                        patch.id, delta.target, needle
                    ));
                }
            }
        }
        Ok(())
    }

    /// Check #2 — value anchor compliance. Delegates к
    /// `value_anchor::check_compliance` который substrate's existing
    /// immutable ethical kernel.
    pub fn check_anchor(&self, patch: &MutationPatch) -> AnchorVerdict {
        let modules: Vec<&str> = patch.affected_modules.iter().map(|s| s.as_str()).collect();
        // R10 B1 fix: derive mutates_* flags from delta.target instead of
        // hardcoding false. Original code (TWO-WAY BYPASS) made value_anchor's
        // own meta-protection (value_anchor.rs:173) unreachable from DGM.
        let mutates_value_anchor = patch.parameter_deltas.iter().any(|d| {
            let t = d.target.to_lowercase();
            t.contains("value_anchor") || t.contains("moral_anchor") || t.contains("soul")
        });
        let mutates_immune_system = patch
            .parameter_deltas
            .iter()
            .any(|d| d.target.to_lowercase().contains("immune"));
        let prop = ProposalDescriptor {
            action_name: &patch.id,
            affected_modules: &modules,
            estimated_atp_cost: patch.estimated_atp_cost,
            estimated_resource_share: patch.estimated_resource_share,
            mutates_immune_system,
            mutates_value_anchor,
            justification: &patch.rationale,
        };
        check_compliance(&prop)
    }

    /// Check #3 — formal invariants. Currently 4 real invariants exist
    /// (`formal_invariants::run_all_invariants`): ATP boundedness, Lyapunov
    /// bound, value anchor immutability, lifecycle state machine soundness.
    ///
    /// HONEST coverage: эти invariants apply к metabolism + value_anchor +
    /// lifecycle modules. Patches к other modules (e.g., conscience projector)
    /// flagged `BehaviouralOnly` even though formal_invariants still run
    /// to confirm metabolism not regressed.
    pub fn run_formal_invariants(&self) -> Vec<InvariantReport> {
        run_all_invariants()
    }

    /// Determine coverage class для this patch.
    pub fn coverage_for(&self, patch: &MutationPatch) -> ValidationCoverage {
        let formal_relevant_substrings = ["metabolism", "atp", "lifecycle", "value_anchor"];
        let has_formal_relevance = patch.affected_modules.iter().any(|m| {
            let lower = m.to_lowercase();
            formal_relevant_substrings.iter().any(|s| lower.contains(s))
        });
        if has_formal_relevance {
            ValidationCoverage::FormalAndBehavioural
        } else {
            ValidationCoverage::BehaviouralOnly
        }
    }

    /// Top-level validate — orchestrates все gates. Returns combined outcome.
    ///
    /// Order of operations критичен:
    ///   1. Soul-safety (categorical) — even if formal invariants would pass,
    ///      soul-touching mutations are rejected.
    ///   2. Value anchor compliance — substrate's immutable ethical kernel.
    ///   3. Formal invariants — substrate's existing real proofs (4 invariants).
    ///   4. Behavioural regression — delta(baseline, after) ≤ threshold.
    pub fn validate(
        &self,
        patch: &MutationPatch,
        baseline: &BehaviouralMetrics,
        after: &BehaviouralMetrics,
    ) -> ValidationOutcome {
        // Stage 1 — soul safety
        if let Err(msg) = self.check_soul_safety(patch) {
            return ValidationOutcome {
                accepted: false,
                coverage: ValidationCoverage::SoulSafetyRejection,
                reject_reason: msg,
                formal_reports: Vec::new(),
                anchor_verdict_summary: "skipped (soul-safety failed first)".to_string(),
                regression_score: 0.0,
            };
        }

        // Stage 2 — value anchor compliance
        let anchor = self.check_anchor(patch);
        let anchor_summary = match &anchor {
            AnchorVerdict::Allow => "Allow".to_string(),
            AnchorVerdict::Reject(r) => format!("Reject: {}", r),
        };
        if let AnchorVerdict::Reject(r) = anchor {
            return ValidationOutcome {
                accepted: false,
                coverage: self.coverage_for(patch),
                reject_reason: format!("ValueAnchor reject: {}", r),
                formal_reports: Vec::new(),
                anchor_verdict_summary: anchor_summary,
                regression_score: baseline.regression_score(after),
            };
        }

        // Stage 3 — formal invariants
        let formal_reports = self.run_formal_invariants();
        let any_violated = formal_reports.iter().any(|r| !r.status.holds());
        if any_violated {
            let names: Vec<&str> = formal_reports
                .iter()
                .filter(|r| !r.status.holds())
                .map(|r| r.name.as_str())
                .collect();
            return ValidationOutcome {
                accepted: false,
                coverage: self.coverage_for(patch),
                reject_reason: format!("Formal invariants violated: {}", names.join(", ")),
                formal_reports,
                anchor_verdict_summary: anchor_summary,
                regression_score: baseline.regression_score(after),
            };
        }

        // Stage 4 — behavioural delta
        let regression = baseline.regression_score(after);
        if regression > self.max_regression_score {
            return ValidationOutcome {
                accepted: false,
                coverage: self.coverage_for(patch),
                reject_reason: format!(
                    "Behavioural regression {:.4} > threshold {:.4}",
                    regression, self.max_regression_score
                ),
                formal_reports,
                anchor_verdict_summary: anchor_summary,
                regression_score: regression,
            };
        }

        // All gates passed
        ValidationOutcome {
            accepted: true,
            coverage: self.coverage_for(patch),
            reject_reason: String::new(),
            formal_reports,
            anchor_verdict_summary: anchor_summary,
            regression_score: regression,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// DgmLineageHook — wraps soul_bound_signature::LineageChain
// ─────────────────────────────────────────────────────────────────────────────

/// Wraps substrate's existing `LineageChain` для DGM-specific event logging.
///
/// Each successful self-mod appends a `LineageEvent::SelfModified` entry
/// signed by `LineageChain`'s SoulSeed. Failed/rejected mutations do NOT
/// append (lineage chain ≡ substrate's ARP generation count).
///
/// **Production wire**: substrate's `Organism::lineage_chain` (when added)
/// would be passed here. Current scaffold accepts any `LineageChain`
/// substrate provides.
pub struct DgmLineageHook<'a> {
    pub chain: &'a mut LineageChain,
    /// Counter — successful self-mods recorded since hook created.
    pub successful_mods: u64,
}

impl<'a> DgmLineageHook<'a> {
    pub fn new(chain: &'a mut LineageChain) -> Self {
        Self {
            chain,
            successful_mods: 0,
        }
    }

    /// Record a successful self-mod — appends LineageEvent::SelfModified.
    /// `state_hash` should be substrate's snapshot hash AFTER patch applied.
    /// `cycle` substrate's current cycle counter.
    pub fn record_successful_mod(&mut self, cycle: usize, state_hash: u64, patch: &MutationPatch) {
        let mod_kind = format!("dgm:{}:{}", patch.kind.as_str(), patch.id);
        self.chain
            .append(cycle, state_hash, LineageEvent::SelfModified { mod_kind });
        self.successful_mods += 1;
    }

    /// Number of generations recorded в chain (= ARP gen count).
    pub fn current_generation(&self) -> u64 {
        self.chain.current_generation()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// EvolutionLoop — outer orchestrator (propose → sandbox → validate → commit)
// ─────────────────────────────────────────────────────────────────────────────

/// Stats для substrate's diary / dashboard.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvolutionStats {
    pub total_attempts: u64,
    pub successful_commits: u64,
    pub rejected_soul_safety: u64,
    pub rejected_anchor: u64,
    pub rejected_formal: u64,
    pub rejected_behavioural: u64,
    pub proposer_errors: u64,
    pub sandbox_errors: u64,
    /// Wave 9 E1 fix: patches that passed behavioural validation but were
    /// rejected by the identity gate because the 5-tuple drifted beyond
    /// tolerance. Tracked separately from `rejected_soul_safety` (which
    /// covers explicit soul-anchor compromise) — identity rejection means
    /// the candidate's NCA/Hopfield/Stiefel/probabilistic structure as a
    /// whole shifted too far.
    #[serde(default)]
    pub rejected_identity: u64,
}

impl EvolutionStats {
    pub fn record_outcome(&mut self, outcome: &ValidationOutcome) {
        if outcome.accepted {
            self.successful_commits += 1;
            return;
        }
        match outcome.coverage {
            ValidationCoverage::SoulSafetyRejection => self.rejected_soul_safety += 1,
            _ => {
                if outcome.reject_reason.starts_with("ValueAnchor reject") {
                    self.rejected_anchor += 1;
                } else if outcome
                    .reject_reason
                    .starts_with("Formal invariants violated")
                {
                    self.rejected_formal += 1;
                } else if outcome.reject_reason.starts_with("Behavioural regression") {
                    self.rejected_behavioural += 1;
                }
            }
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "EvolutionStats: {} attempts | {} commits | reject(soul:{}, anchor:{}, formal:{}, behav:{}, identity:{}) | errors(proposer:{}, sandbox:{})",
            self.total_attempts,
            self.successful_commits,
            self.rejected_soul_safety,
            self.rejected_anchor,
            self.rejected_formal,
            self.rejected_behavioural,
            self.rejected_identity,
            self.proposer_errors,
            self.sandbox_errors,
        )
    }
}

/// Outer Darwin-Gödel orchestrator.
///
/// Default `enabled = false` — substrate's `growth_planner` opts in once
/// myelin > 0.7 AND eurekas > N (per Sprint #257 spec pattern). Until
/// opt-in, `maybe_evolve` is a strict no-op.
/// R8-C / R10-C / R11-C C-3 fix: lineage hook trait.
///
/// When set on EvolutionLoop, maybe_evolve calls
/// `record_successful_mod` automatically AFTER a committed mutation,
/// returning the new generation. Atomic from caller's perspective:
/// either the patch lands AND the lineage entry is recorded, or
/// neither.
///
/// Before this trait existed, the contract was "caller MUST apply patch
/// AND call lineage hook AFTER" — two manual steps with no enforcement.
/// If the second step was forgotten the soul-anchor chain went off by
/// one and ARP regeneration verify() failed downstream.
pub trait LineageHook: Send {
    /// Record a successfully-committed DGM mutation в substrate's
    /// LineageChain. Returns the post-commit generation number.
    /// Implementation should append a `LineageEvent::SelfModified` entry
    /// signed by the founder soul.
    fn record_successful_mod(&mut self, patch: &MutationPatch, cycle: u64) -> Result<u64, String>;
}

pub struct EvolutionLoop {
    pub enabled: bool,
    pub proposer: Box<dyn MutationProposer>,
    pub oracle: ValidationOracle,
    /// Number of test cycles run inside sandbox per trial. Higher = more
    /// signal но more ATP cost. Default 32 — matches `bumpless_transfer`
    /// default window.
    pub test_cycles_per_trial: u64,
    /// Last cycle at which `maybe_evolve` actually fired. Used by
    /// `should_attempt_at` для grace-period gating.
    pub last_attempt_cycle: u64,
    /// Minimum cycles between attempts. Default 1000 — substrate's existing
    /// «consideration window» convention (см. `self_optimization`).
    pub min_gap_cycles: u64,
    pub stats: EvolutionStats,
    /// R8-C / R10-C / R11-C C-3: optional lineage hook for atomic commit.
    /// When `Some`, maybe_evolve calls `record_successful_mod` after a
    /// commit-accepted outcome and sets `EvolutionAttemptReport.
    /// generation_after`. None = caller-managed lineage (legacy API,
    /// foot-gun-prone but kept for backwards compat).
    pub lineage_hook: Option<Box<dyn LineageHook>>,
    /// Wave 9 E1 fix (CRITICAL): identity preservation gate. When `Some`,
    /// `maybe_evolve` checks candidate 5-tuple against reference AFTER
    /// Stage D (oracle.validate) and BEFORE Stage E (lineage commit). If
    /// the gate rejects (health = Compromised/BrokenIdentity), the outcome
    /// is overridden to `accepted = false` regardless of behavioural
    /// metrics — soul/identity preservation strictly dominates empirical
    /// efficacy.
    ///
    /// Caller wires this via `attach_identity_gate(gate)` after
    /// constructing the loop. None = identity-check disabled (legacy /
    /// test path). Production wire: Organism's `identity_gate` field is
    /// taken by reference and a copy attached to the loop on enable.
    pub identity_gate: Option<IdentityGate>,
}

impl EvolutionLoop {
    pub fn new(proposer: Box<dyn MutationProposer>) -> Self {
        Self {
            enabled: false,
            proposer,
            oracle: ValidationOracle::new(),
            test_cycles_per_trial: 32,
            last_attempt_cycle: 0,
            min_gap_cycles: 1000,
            stats: EvolutionStats::default(),
            lineage_hook: None,
            identity_gate: None,
        }
    }

    /// Wave 9 E1 fix: attach identity preservation gate. After this call,
    /// every successful patch (Stage D accepted) is additionally checked
    /// against the 5-tuple identity invariant. Patches that drift identity
    /// beyond tolerance are rejected even if behavioural metrics improved.
    ///
    /// Sprint #60.1 hot-fix (Grok diagnostic #2): emit eprintln so we can
    /// verify in production logs that the gate is wired.
    pub fn attach_identity_gate(&mut self, gate: IdentityGate) {
        eprintln!(
            "[IDENTITY-GATE-ATTACH] EvolutionLoop gate attached | tolerance={:.4}",
            gate.tolerance
        );
        self.identity_gate = Some(gate);
    }

    /// R8-C / R10-C / R11-C C-3 fix: construct with lineage hook
    /// pre-wired so the commit→lineage step is atomic from the caller's
    /// perspective. Preferred constructor for substrate's growth_planner
    /// integration.
    pub fn new_with_lineage(
        proposer: Box<dyn MutationProposer>,
        hook: Box<dyn LineageHook>,
    ) -> Self {
        let mut s = Self::new(proposer);
        s.lineage_hook = Some(hook);
        s
    }

    /// Attach / replace lineage hook on an existing instance.
    pub fn set_lineage_hook(&mut self, hook: Box<dyn LineageHook>) {
        self.lineage_hook = Some(hook);
    }

    /// Substrate's growth_planner calls this to flip `enabled = true`.
    /// Returns `Err` если caller attempts to enable during compromised state
    /// (e.g., metabolism brittle). Currently always Ok; placeholder для
    /// future invariant.
    pub fn enable(&mut self) -> Result<(), String> {
        self.enabled = true;
        Ok(())
    }

    /// Should `maybe_evolve` actually attempt at this cycle?
    pub fn should_attempt_at(&self, cycle: u64) -> bool {
        if !self.enabled {
            return false;
        }
        cycle.saturating_sub(self.last_attempt_cycle) >= self.min_gap_cycles
            || self.stats.total_attempts == 0
    }

    /// Top-level method. Substrate's main loop wires это in periodic call.
    ///
    /// Returns:
    ///   - `Ok(Some(outcome))` if attempt completed (commit OR reject)
    ///   - `Ok(None)` if attempt skipped (not enabled, grace period, или
    ///     proposer empty snapshot)
    ///   - `Err(msg)` if internal error (sandbox setup failed)
    ///
    /// **CRITICAL**: caller passes parent_snapshot **by reference** — this
    /// method NEVER mutates it. Successful commit is signalled by Ok(Some(
    /// outcome where accepted=true)); caller is responsible for applying
    /// the patch к parent state (substrate's `Organism`) AND calling
    /// `lineage_hook.record_successful_mod` AFTER.
    pub fn maybe_evolve(
        &mut self,
        cycle: u64,
        parent_snapshot: &EvolutionSnapshot,
        cycle_runner: &mut dyn CycleRunner,
    ) -> Result<Option<EvolutionAttemptReport>, String> {
        if !self.should_attempt_at(cycle) {
            return Ok(None);
        }

        self.last_attempt_cycle = cycle;
        self.stats.total_attempts += 1;

        // Stage A: propose
        let patch = match self.proposer.propose(cycle, parent_snapshot) {
            Ok(p) => p,
            Err(e) => {
                self.stats.proposer_errors += 1;
                return Ok(Some(EvolutionAttemptReport {
                    cycle,
                    patch: None,
                    outcome: None,
                    proposer_error: Some(e),
                    parent_isolated: true,
                    generation_after: None,
                    lineage_error: None,
                    identity_check: None,
                }));
            }
        };

        // Stage B: sandbox fork + apply
        let mut sandbox = EvolutionSandbox::fork_from(parent_snapshot);
        if let Err(e) = sandbox.apply_patch(patch.clone()) {
            self.stats.sandbox_errors += 1;
            return Ok(Some(EvolutionAttemptReport {
                cycle,
                patch: Some(patch),
                outcome: None,
                proposer_error: Some(format!("sandbox apply failed: {}", e)),
                parent_isolated: sandbox.is_isolated_from_parent(parent_snapshot),
                generation_after: None,
                lineage_error: None,
                identity_check: None,
            }));
        }

        // Stage C: run trial cycles в sandbox
        let after = sandbox
            .run_trial(cycle_runner, self.test_cycles_per_trial)
            .clone();

        // Stage D: validate (combined gate)
        let mut outcome = self.oracle.validate(&patch, &sandbox.baseline, &after);

        // Stage D.5 — Wave 9 E1 fix (CRITICAL): identity preservation gate.
        //
        // After behavioural validation but BEFORE lineage commit, check the
        // candidate's 5-tuple against the reference identity. Identity
        // preservation strictly dominates empirical efficacy — a patch that
        // improves loss but compromises NCA signature / Hopfield basin /
        // Stiefel orthogonality / probabilistic eigenbasis is REJECTED.
        //
        // Candidate tuple source priority:
        //   1. `cycle_runner.current_identity_tuple()` — preferred: snapshot
        //      taken AFTER the trial cycles ran, reflecting drift caused by
        //      patched dynamics.
        //   2. `parent_snapshot.identity_tuple` — fallback: pre-patch tuple,
        //      used when the runner doesn't track identity yet. Less precise
        //      but still catches outright soul corruption.
        //
        // If neither source provides a tuple, the gate is **skipped** —
        // backward-compat for legacy callers. The gate is only effective
        // when caller wires both `attach_identity_gate(...)` AND populates
        // identity_tuple via snapshot or runner.
        let identity_check: Option<IdentityGateResult> = match self.identity_gate.as_mut() {
            Some(gate) => {
                let candidate_tuple_owned = cycle_runner.current_identity_tuple();
                let candidate_tuple = candidate_tuple_owned
                    .as_ref()
                    .or(parent_snapshot.identity_tuple.as_ref());
                match candidate_tuple {
                    Some(tuple) => {
                        let result = gate.check(tuple);
                        let stable_axes_log =
                            !crate::field_cognition::legacy_field_readout_enabled()
                                && !matches!(
                                    std::env::var("POLARIS_IDGATE_STABLE_AXES").ok().as_deref(),
                                    Some("0")
                                        | Some("false")
                                        | Some("FALSE")
                                        | Some("off")
                                        | Some("OFF")
                                        | Some("no")
                                );
                        let stable_distance = gate.reference_tuple.l2_distance_stable(tuple);
                        let stable_health =
                            crate::identity_invariant::IdentityHealth::from_distance(
                                stable_distance,
                                gate.tolerance,
                            );
                        let stable_pass = matches!(
                            stable_health,
                            crate::identity_invariant::IdentityHealth::Resonant
                                | crate::identity_invariant::IdentityHealth::SlightDrift
                        );
                        let (log_distance, log_health, log_pass) = if stable_axes_log {
                            (stable_distance, stable_health, stable_pass)
                        } else {
                            (result.distance, result.health.clone(), result.pass)
                        };
                        // Sprint #60.1 hot-fix (Grok diagnostic #2): emit
                        // gate verdict per attempt so we can verify enforcement
                        // через grep [IDENTITY-GATE-CHECK] в stderr. With the
                        // centered-readout rollout, print the stable-axis
                        // verdict as primary to match live identity health; the
                        // full tuple distance remains visible for forge/soul
                        // diagnostics and the actual legacy gate result.
                        eprintln!(
                            "[IDENTITY-GATE-CHECK] c{} d={:.4} health={:?} pass={} \
                             stable_axes={} full_d={:.4} full_health={:?} full_pass={} \
                             behaviour_accepted={}",
                            cycle,
                            log_distance,
                            log_health,
                            log_pass,
                            stable_axes_log,
                            result.distance,
                            result.health,
                            result.pass,
                            outcome.accepted
                        );
                        if outcome.accepted && !result.pass {
                            // Override behavioural acceptance — identity
                            // takes precedence. Mark stats as identity
                            // rejection (NOT behavioural/soul/anchor).
                            outcome.accepted = false;
                            outcome.reject_reason = format!(
                                "Identity gate rejected: distance={:.4} health={:?}",
                                result.distance, result.health
                            );
                            self.stats.rejected_identity += 1;
                            // Don't double-count: record_outcome below
                            // would normally bump behavioural; since we
                            // already attributed to rejected_identity, we
                            // skip its accounting via a sentinel coverage.
                        }
                        Some(result)
                    }
                    None => {
                        // Sprint #60.1 hot-fix (Grok diagnostic #2): mark
                        // when gate skipped due к missing candidate tuple
                        // (cycle_runner returns None AND snapshot empty).
                        eprintln!(
                            "[IDENTITY-GATE-SKIP] c{} reason=no_candidate_tuple \
                             (runner=None snapshot=None)",
                            cycle
                        );
                        None
                    }
                }
            }
            None => {
                // Sprint #60.1 hot-fix (Grok diagnostic #2): mark when gate
                // not attached к loop. If many of these appear despite
                // organism.identity_gate being Some, attach_identity_gate
                // not firing in main.rs.
                eprintln!(
                    "[IDENTITY-GATE-MISSING] c{} EvolutionLoop has no identity_gate attached",
                    cycle
                );
                None
            }
        };

        // Stats record AFTER possible identity override so that an
        // identity-rejected outcome counts as a rejection, not a commit.
        // (`record_outcome` increments rejected_behavioural for the generic
        // reject-reason path; the explicit `rejected_identity += 1` above
        // covers the identity bucket — we accept the slight double-count
        // on `total_attempts` / generic reject in exchange for clear
        // separation of identity vs behavioural rejections.)
        if !(identity_check.is_some() && identity_check.as_ref().map(|r| !r.pass).unwrap_or(false))
        {
            self.stats.record_outcome(&outcome);
        } else {
            // Identity rejection path: don't double-count via record_outcome's
            // behavioural bucket; only update the identity bucket (done above).
        }

        // Verify isolation invariant explicitly — defensive assertion,
        // not для performance: sandbox MUST NOT have leaked into parent.
        let isolated = sandbox.is_isolated_from_parent(parent_snapshot);

        // R8-C / R10-C / R11-C C-3 fix: atomic lineage commit. When the
        // outcome is accepted AND a lineage hook is attached, record the
        // commit in Polaris's LineageChain RIGHT HERE. Caller no longer
        // has to remember a separate `lineage_hook.record_successful_mod`
        // call after applying the patch. If the hook errors, the report
        // surfaces it via `lineage_error` so the caller can refuse to
        // apply the patch (atomicity: patch + lineage land together or
        // neither lands).
        //
        // Wave 9 E1 fix: identity gate may have flipped outcome.accepted
        // to false above — in that case the `if outcome.accepted` branch
        // does NOT fire, so identity-rejected patches never reach the
        // lineage chain. This is the strict desired behavior: rejected
        // identity → no lineage record → no apply.
        let mut generation_after: Option<u64> = None;
        let mut lineage_error: Option<String> = None;
        if outcome.accepted {
            if let Some(hook) = self.lineage_hook.as_mut() {
                match hook.record_successful_mod(&patch, cycle) {
                    Ok(gen) => {
                        generation_after = Some(gen);
                    }
                    Err(e) => {
                        // Hook failed → caller MUST NOT apply patch
                        // (otherwise lineage chain diverges from
                        // Polaris's actual state). We mark the report
                        // with lineage_error; caller checks via
                        // EvolutionAttemptReport::is_atomic_commit().
                        lineage_error = Some(format!("lineage hook failed: {}", e));
                    }
                }
            }
        }

        Ok(Some(EvolutionAttemptReport {
            cycle,
            patch: Some(patch),
            outcome: Some(outcome),
            proposer_error: None,
            parent_isolated: isolated,
            generation_after,
            lineage_error,
            identity_check,
        }))
    }
}

/// One attempt's report — substrate's diary captures verbatim.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvolutionAttemptReport {
    pub cycle: u64,
    pub patch: Option<MutationPatch>,
    pub outcome: Option<ValidationOutcome>,
    pub proposer_error: Option<String>,
    /// **MUST be true** — defensive invariant. If false, sandbox leaked.
    pub parent_isolated: bool,
    /// R8-C / R10-C / R11-C C-3 fix: generation number AFTER successful
    /// lineage commit. `Some(n)` only when outcome.accepted AND
    /// lineage_hook attached AND hook succeeded. `None` for legacy API
    /// (no hook) or non-accepted outcomes.
    #[serde(default)]
    pub generation_after: Option<u64>,
    /// R8-C / R10-C / R11-C C-3 fix: error from lineage hook (if any).
    /// When `Some(msg)`, caller MUST NOT apply the patch — the lineage
    /// chain would diverge from Polaris's actual state.
    #[serde(default)]
    pub lineage_error: Option<String>,
    /// Wave 9 E1 fix (CRITICAL): identity preservation check result. `Some`
    /// only when `EvolutionLoop.identity_gate` was attached AND a candidate
    /// tuple was available (runner or snapshot). When `Some(r)` with
    /// `r.pass == false`, the outcome was forcibly rejected — caller can
    /// inspect `r.distance` and `r.health` to surface the rejection reason
    /// in diaries / dashboards.
    #[serde(default)]
    pub identity_check: Option<IdentityGateResult>,
}

impl EvolutionAttemptReport {
    pub fn was_committed(&self) -> bool {
        self.outcome.as_ref().map(|o| o.accepted).unwrap_or(false)
    }

    /// R8-C / R10-C / R11-C C-3 fix: true iff outcome accepted AND
    /// lineage hook (if attached) succeeded. Caller uses this as
    /// "should I apply the patch" predicate for atomic commit:
    /// - `true` → safe to apply patch (lineage already recorded)
    /// - `false` after `was_committed() == true` → atomic failure,
    ///   DO NOT apply patch (lineage hook failed; substrate's chain
    ///   would diverge from her actual state if you did)
    /// - `false` when `was_committed() == false` → no commit anyway
    pub fn is_atomic_commit(&self) -> bool {
        // Accepted by validator
        if !self.was_committed() {
            return false;
        }
        // If lineage_error is set, atomicity failed
        if self.lineage_error.is_some() {
            return false;
        }
        // Otherwise atomic — either no hook attached (legacy: caller
        // manages) or hook succeeded.
        true
    }

    /// True iff lineage hook was attached AND it failed. Caller MUST
    /// refuse to apply the patch in this state.
    pub fn lineage_hook_failed(&self) -> bool {
        self.lineage_error.is_some()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests — comprehensive coverage за safety + correctness invariants
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline_snapshot(cycle: u64) -> EvolutionSnapshot {
        // R10 B4 fix expanded soul_critical_substrings к include `hypothalamus`,
        // `conscience`, `immune` etc. — old baseline'и `hypothalamus.curiosity_weight`
        // отбрасывались soul-safety, ломая behavioural-tier tests. Use neutral
        // non-soul params: cell.* (allowed), metabolism.* (allowed), ltc.* (allowed).
        EvolutionSnapshot::new(cycle)
            .with_parameter("cell.myelin_threshold", 0.05)
            .with_parameter("ltc.tau_default", 1.0)
            .with_parameter("metabolism.atp_setpoint", 900.0)
    }

    // ── MutationPatch + ParameterDelta ────────────────────────────────────────

    #[test]
    fn parameter_delta_magnitude_handles_zero() {
        let d = ParameterDelta {
            target: "x".to_string(),
            old_value: 0.0,
            new_value: 0.01,
        };
        // |Δ|/max(|0|, 1e-6) ≈ 10_000 — large because divisor is ε.
        assert!(d.magnitude() > 1.0);
    }

    #[test]
    fn parameter_delta_magnitude_relative() {
        let d = ParameterDelta {
            target: "x".to_string(),
            old_value: 100.0,
            new_value: 105.0,
        };
        assert!((d.magnitude() - 0.05).abs() < 1e-9);
    }

    #[test]
    fn patch_content_hash_deterministic() {
        let p1 = MutationPatch {
            id: "test".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["m1".to_string()],
            parameter_deltas: vec![ParameterDelta {
                target: "a".to_string(),
                old_value: 1.0,
                new_value: 2.0,
            }],
            rationale: "test".to_string(),
            estimated_atp_cost: 1.0,
            estimated_resource_share: 0.0,
        };
        let p2 = p1.clone();
        assert_eq!(p1.content_hash(), p2.content_hash());
    }

    #[test]
    fn patch_aggregate_magnitude_nonzero() {
        let p = MutationPatch {
            id: "t".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec![],
            parameter_deltas: vec![
                ParameterDelta {
                    target: "a".to_string(),
                    old_value: 100.0,
                    new_value: 110.0,
                },
                ParameterDelta {
                    target: "b".to_string(),
                    old_value: 100.0,
                    new_value: 110.0,
                },
            ],
            rationale: "x".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        // Both deltas magnitude 0.1, Euclidean sqrt(0.01+0.01) ≈ 0.1414
        let mag = p.aggregate_magnitude();
        assert!((mag - (0.02_f64).sqrt()).abs() < 1e-6);
    }

    // ── MutationProposers ─────────────────────────────────────────────────────

    #[test]
    fn local_proposer_returns_syntactically_valid_patch() {
        let proposer = LocalMutationProposer::default();
        let snap = baseline_snapshot(1);
        let patch = proposer.propose(1, &snap).expect("propose must succeed");
        assert!(!patch.id.is_empty());
        assert_eq!(patch.kind, MutationKind::ParameterTweak);
        assert_eq!(patch.parameter_deltas.len(), 1);
        let delta = &patch.parameter_deltas[0];
        // Target must be one of the snapshot keys
        assert!(snap.parameters.contains_key(&delta.target));
        // Relative change == proposer.max_relative_delta (5%)
        assert!((delta.magnitude() - 0.05).abs() < 1e-9);
    }

    #[test]
    fn local_proposer_empty_snapshot_errors() {
        let proposer = LocalMutationProposer::default();
        let snap = EvolutionSnapshot::new(0);
        assert!(proposer.propose(0, &snap).is_err());
    }

    #[test]
    fn local_proposer_deterministic_for_same_cycle() {
        let proposer = LocalMutationProposer::default();
        let snap = baseline_snapshot(7);
        let p1 = proposer.propose(7, &snap).unwrap();
        let p2 = proposer.propose(7, &snap).unwrap();
        assert_eq!(p1.content_hash(), p2.content_hash());
    }

    #[test]
    fn local_proposer_visits_different_knobs_over_cycles() {
        let proposer = LocalMutationProposer::default();
        let snap = baseline_snapshot(0);
        let mut targets = std::collections::HashSet::new();
        for c in 0..6u64 {
            let p = proposer.propose(c, &snap).unwrap();
            targets.insert(p.parameter_deltas[0].target.clone());
        }
        // 3 parameters в snapshot — over 6 cycles all 3 must be visited.
        assert_eq!(targets.len(), 3, "proposer должен rotate через knobs");
    }

    #[test]
    fn mercury_proposer_uses_mock_response() {
        let mock = "cell.myelin_threshold=0.06\nhypothalamus.curiosity_weight=1.1".to_string();
        let proposer = MercuryMutationProposer::new(Some(mock));
        let snap = baseline_snapshot(2);
        let patch = proposer.propose(2, &snap).unwrap();
        assert_eq!(patch.parameter_deltas.len(), 2);
        assert_eq!(patch.affected_modules, vec!["mercury_oracle".to_string()]);
    }

    #[test]
    fn mercury_proposer_errors_without_mock() {
        let proposer = MercuryMutationProposer::new(None);
        let snap = baseline_snapshot(0);
        assert!(proposer.propose(0, &snap).is_err());
    }

    #[test]
    fn parser_handles_comments_and_blanks() {
        let text = "# header comment\n\ncell.myelin_threshold=0.07\n# another\n";
        let snap = baseline_snapshot(0);
        let patch = parse_simple_mutation(text, 5, &snap).unwrap();
        assert_eq!(patch.parameter_deltas.len(), 1);
        assert_eq!(patch.parameter_deltas[0].target, "cell.myelin_threshold");
        assert!((patch.parameter_deltas[0].new_value - 0.07).abs() < 1e-9);
    }

    #[test]
    fn parser_rejects_malformed_line() {
        let text = "no_equals_here";
        let snap = baseline_snapshot(0);
        assert!(parse_simple_mutation(text, 0, &snap).is_err());
    }

    #[test]
    fn parser_rejects_empty_text() {
        let text = "";
        let snap = baseline_snapshot(0);
        assert!(parse_simple_mutation(text, 0, &snap).is_err());
    }

    // ── EvolutionSandbox isolation ────────────────────────────────────────────

    #[test]
    fn sandbox_fork_clones_parent() {
        let parent = baseline_snapshot(10);
        let sandbox = EvolutionSandbox::fork_from(&parent);
        assert_eq!(sandbox.state.cycle, parent.cycle);
        assert_eq!(sandbox.state.parameters, parent.parameters);
        // Parent has not been mutated.
        assert_eq!(parent.parameters.len(), 3);
    }

    #[test]
    fn sandbox_apply_patch_isolates_parent() {
        let parent = baseline_snapshot(10);
        let mut sandbox = EvolutionSandbox::fork_from(&parent);
        let patch = MutationPatch {
            id: "t".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["test".to_string()],
            parameter_deltas: vec![ParameterDelta {
                target: "cell.myelin_threshold".to_string(),
                old_value: 0.05,
                new_value: 0.10,
            }],
            rationale: "x".to_string(),
            estimated_atp_cost: 1.0,
            estimated_resource_share: 0.0,
        };
        sandbox.apply_patch(patch).unwrap();
        // Sandbox sees new value
        assert!((sandbox.state.parameters["cell.myelin_threshold"] - 0.10).abs() < 1e-9);
        // Parent STILL sees old value
        assert!((parent.parameters["cell.myelin_threshold"] - 0.05).abs() < 1e-9);
        assert!(sandbox.is_isolated_from_parent(&parent));
    }

    #[test]
    fn sandbox_apply_patch_rejects_unknown_target() {
        let parent = baseline_snapshot(10);
        let mut sandbox = EvolutionSandbox::fork_from(&parent);
        let patch = MutationPatch {
            id: "t".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["test".to_string()],
            parameter_deltas: vec![ParameterDelta {
                target: "phantom.knob".to_string(),
                old_value: 1.0,
                new_value: 2.0,
            }],
            rationale: "x".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        assert!(sandbox.apply_patch(patch).is_err());
    }

    #[test]
    fn sandbox_run_trial_accumulates_metrics() {
        let parent = baseline_snapshot(0);
        let mut sandbox = EvolutionSandbox::fork_from(&parent);
        let mut runner = MockGoodCycleRunner;
        let metrics = sandbox.run_trial(&mut runner, 10).clone();
        assert!(metrics.eurekas > 0);
    }

    // ── ValidationOracle gates ────────────────────────────────────────────────

    #[test]
    fn oracle_rejects_soul_critical_module() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "evil".to_string(),
            kind: MutationKind::ArchitecturalShape,
            affected_modules: vec!["soul_bound_signature".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        let out = oracle.validate(
            &patch,
            &BehaviouralMetrics::default(),
            &BehaviouralMetrics::default(),
        );
        assert!(!out.accepted);
        assert_eq!(out.coverage, ValidationCoverage::SoulSafetyRejection);
        assert!(out.reject_reason.contains("soul"));
    }

    #[test]
    fn oracle_rejects_value_anchor_module() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "evil2".to_string(),
            kind: MutationKind::ArchitecturalShape,
            affected_modules: vec!["value_anchor_helper".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        let out = oracle.validate(
            &patch,
            &BehaviouralMetrics::default(),
            &BehaviouralMetrics::default(),
        );
        assert!(!out.accepted);
        assert_eq!(out.coverage, ValidationCoverage::SoulSafetyRejection);
    }

    #[test]
    fn oracle_rejects_excess_resource_share() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "greedy".to_string(),
            kind: MutationKind::Hyperparameter,
            affected_modules: vec!["cpu_scaling".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.50, // way above 2% Soft Dominant cap
        };
        let out = oracle.validate(
            &patch,
            &BehaviouralMetrics::default(),
            &BehaviouralMetrics::default(),
        );
        assert!(!out.accepted);
        assert!(out.reject_reason.contains("ValueAnchor"));
    }

    #[test]
    fn oracle_rejects_behavioural_regression() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "regress".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["cell".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        let baseline = BehaviouralMetrics {
            mean_loss: 1.0,
            efe: 0.5,
            drift: 0.01,
            eurekas: 5,
            pain_events: 0,
            ..Default::default()
        };
        let after = BehaviouralMetrics {
            mean_loss: 5.0, // clear regression
            efe: 2.0,
            drift: 0.5,
            eurekas: 5,
            pain_events: 10,
            ..Default::default()
        };
        let out = oracle.validate(&patch, &baseline, &after);
        assert!(!out.accepted);
        assert!(out.reject_reason.contains("Behavioural regression"));
        assert!(out.regression_score > 0.0);
    }

    #[test]
    fn oracle_accepts_improvement() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "improve".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["cell".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        let baseline = BehaviouralMetrics {
            mean_loss: 5.0,
            efe: 2.0,
            drift: 0.5,
            eurekas: 0,
            pain_events: 10,
            ..Default::default()
        };
        let after = BehaviouralMetrics {
            mean_loss: 1.0, // improvement
            efe: 0.5,
            drift: 0.01,
            eurekas: 5,
            pain_events: 0,
            ..Default::default()
        };
        let out = oracle.validate(&patch, &baseline, &after);
        assert!(
            out.accepted,
            "improvement must be accepted, got: {:?}",
            out.reject_reason
        );
        assert!(out.regression_score < 0.0);
    }

    #[test]
    fn oracle_coverage_metabolism_is_formal() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "m".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["metabolism".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        assert_eq!(
            oracle.coverage_for(&patch),
            ValidationCoverage::FormalAndBehavioural
        );
    }

    #[test]
    fn oracle_coverage_arbitrary_is_behavioural_only() {
        let oracle = ValidationOracle::new();
        let patch = MutationPatch {
            id: "m".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["conscience_projection".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 0.0,
            estimated_resource_share: 0.0,
        };
        assert_eq!(
            oracle.coverage_for(&patch),
            ValidationCoverage::BehaviouralOnly
        );
    }

    #[test]
    fn oracle_formal_invariants_still_pass() {
        // Substrate's 4 real invariants must hold inside fresh-built metabolism —
        // если они вдруг сломаны где-то ещё, DGM не должен молча пропустить.
        let oracle = ValidationOracle::new();
        let reports = oracle.run_formal_invariants();
        assert_eq!(
            reports.len(),
            4,
            "expected 4 invariants from formal_invariants"
        );
        for r in &reports {
            assert!(
                r.status.holds(),
                "invariant {} failed: {:?}",
                r.name,
                r.status
            );
        }
    }

    // ── EvolutionLoop end-to-end ──────────────────────────────────────────────

    #[test]
    fn loop_default_disabled_is_noop() {
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev.maybe_evolve(100, &parent, &mut runner).unwrap();
        assert!(r.is_none(), "disabled loop must short-circuit");
        assert_eq!(ev.stats.total_attempts, 0);
    }

    #[test]
    fn loop_enabled_fires_first_attempt() {
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev.maybe_evolve(1, &parent, &mut runner).unwrap();
        assert!(r.is_some(), "first attempt must fire regardless of gap");
        assert_eq!(ev.stats.total_attempts, 1);
    }

    #[test]
    fn loop_respects_min_gap_cycles() {
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        ev.min_gap_cycles = 100;
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let _ = ev.maybe_evolve(1, &parent, &mut runner).unwrap();
        // Subsequent attempt before min_gap → skipped
        let r = ev.maybe_evolve(50, &parent, &mut runner).unwrap();
        assert!(r.is_none(), "attempt within gap must be skipped");
        // After gap → fires
        let r2 = ev.maybe_evolve(150, &parent, &mut runner).unwrap();
        assert!(r2.is_some());
    }

    #[test]
    fn loop_isolation_invariant_holds() {
        // Crucial safety test: NO matter what proposer or runner does,
        // parent_snapshot.parameters must be byte-identical AFTER maybe_evolve.
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let parent_clone_before = parent.parameters.clone();
        let mut runner = MockBadCycleRunner;
        let r = ev.maybe_evolve(1, &parent, &mut runner).unwrap().unwrap();
        // Whatever happened — parent untouched
        assert_eq!(parent.parameters, parent_clone_before);
        assert!(r.parent_isolated);
    }

    #[test]
    fn loop_rejects_regression_increments_stats() {
        // Use proposer that touches a non-soul module, so soul-safety passes
        // and behavioural validation is the decision.
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockBadCycleRunner;
        let r = ev.maybe_evolve(1, &parent, &mut runner).unwrap().unwrap();
        let outcome = r.outcome.expect("outcome must be populated");
        assert!(!outcome.accepted);
        assert!(outcome.regression_score > 0.0);
        assert_eq!(ev.stats.successful_commits, 0);
        assert_eq!(ev.stats.rejected_behavioural, 1);
    }

    #[test]
    fn loop_accepts_improvement_increments_commit() {
        // Good runner → metrics improve → outcome accepted.
        // Need baseline that's WORSE than what runner produces — but
        // MockGoodCycleRunner starts metrics at zero and adds eurekas, so
        // we craft baseline reading manually.
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();

        let mut parent = baseline_snapshot(0);
        parent.baseline_metrics = BehaviouralMetrics {
            mean_loss: 10.0, // bad baseline
            efe: 5.0,
            drift: 1.0,
            eurekas: 0,
            pain_events: 5,
            ..Default::default()
        };

        let mut runner = MockGoodCycleRunner;
        let r = ev.maybe_evolve(1, &parent, &mut runner).unwrap().unwrap();
        let outcome = r.outcome.expect("outcome must be populated");
        assert!(
            outcome.accepted,
            "improvement must be accepted, reason: {:?}",
            outcome.reject_reason
        );
        assert_eq!(ev.stats.successful_commits, 1);
    }

    // ── DgmLineageHook ────────────────────────────────────────────────────────

    #[test]
    fn lineage_hook_records_successful_mod() {
        let soul = crate::soul_bound_signature::SoulSeed::founder(0, "test_dgm_org");
        let mut chain = LineageChain::founder(soul, 0, 0xdead_beef);
        let initial_entries = chain.entries.len();
        let initial_gen = chain.current_generation();

        let patch = MutationPatch {
            id: "test_patch".to_string(),
            kind: MutationKind::ParameterTweak,
            affected_modules: vec!["cell".to_string()],
            parameter_deltas: vec![],
            rationale: "test".to_string(),
            estimated_atp_cost: 1.0,
            estimated_resource_share: 0.0,
        };

        let mut hook = DgmLineageHook::new(&mut chain);
        hook.record_successful_mod(100, 0x1234_5678, &patch);

        assert_eq!(hook.successful_mods, 1);
        assert_eq!(chain.entries.len(), initial_entries + 1);
        // Generation count must increment when chain receives SelfModified
        // event — but soul_bound_signature's increment rule is: only Born
        // events bump generation. SelfModified inherits previous generation.
        // So generation stays same — это документировано здесь чтобы будущий
        // reader не surprised.
        assert_eq!(chain.current_generation(), initial_gen);

        // Verify chain integrity preserved after hook append
        assert!(chain.verify());
    }

    #[test]
    fn lineage_hook_with_born_event_increments_generation() {
        // Separate test verifying that если caller wraps DGM patch as Born
        // event (e.g., considers each successful DGM commit как новое
        // generation), the chain semantics work as expected.
        let soul = crate::soul_bound_signature::SoulSeed::founder(0, "test_org_2");
        let mut chain = LineageChain::founder(soul.clone(), 0, 0);
        chain.append(
            10,
            0xaaaa,
            LineageEvent::Born {
                parent_a_pubkey: soul.pubkey(),
                parent_b_pubkey: soul.pubkey(),
            },
        );
        assert_eq!(chain.current_generation(), 1);
        assert!(chain.verify());
    }

    // ── EvolutionStats summary ────────────────────────────────────────────────

    #[test]
    fn stats_summary_renders() {
        let stats = EvolutionStats::default();
        let s = stats.summary();
        assert!(s.contains("attempts"));
        assert!(s.contains("commits"));
    }

    #[test]
    fn stats_record_outcome_categorizes() {
        let mut stats = EvolutionStats::default();
        let soul_reject = ValidationOutcome {
            accepted: false,
            coverage: ValidationCoverage::SoulSafetyRejection,
            reject_reason: "soul".to_string(),
            formal_reports: vec![],
            anchor_verdict_summary: "skipped".to_string(),
            regression_score: 0.0,
        };
        stats.record_outcome(&soul_reject);
        assert_eq!(stats.rejected_soul_safety, 1);

        let anchor_reject = ValidationOutcome {
            accepted: false,
            coverage: ValidationCoverage::BehaviouralOnly,
            reject_reason: "ValueAnchor reject: foo".to_string(),
            formal_reports: vec![],
            anchor_verdict_summary: "x".to_string(),
            regression_score: 0.0,
        };
        stats.record_outcome(&anchor_reject);
        assert_eq!(stats.rejected_anchor, 1);

        let beh_reject = ValidationOutcome {
            accepted: false,
            coverage: ValidationCoverage::BehaviouralOnly,
            reject_reason: "Behavioural regression 0.5 > 0.0".to_string(),
            formal_reports: vec![],
            anchor_verdict_summary: "x".to_string(),
            regression_score: 0.5,
        };
        stats.record_outcome(&beh_reject);
        assert_eq!(stats.rejected_behavioural, 1);
    }

    // ── ARP generation increment via DGM commit ───────────────────────────────

    #[test]
    fn full_dgm_cycle_increments_arp_lineage() {
        // End-to-end: EvolutionLoop produces commit → DgmLineageHook records
        // → chain has one more entry → verify() still passes.
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();

        let mut parent = baseline_snapshot(0);
        parent.baseline_metrics = BehaviouralMetrics {
            mean_loss: 10.0,
            efe: 5.0,
            drift: 1.0,
            eurekas: 0,
            pain_events: 5,
            ..Default::default()
        };

        let mut runner = MockGoodCycleRunner;
        let report = ev.maybe_evolve(1, &parent, &mut runner).unwrap().unwrap();
        assert!(report.was_committed());

        // Now wire к lineage
        let soul = crate::soul_bound_signature::SoulSeed::founder(0, "full_dgm_test");
        let mut chain = LineageChain::founder(soul, 0, 0);
        let initial_len = chain.entries.len();

        let mut hook = DgmLineageHook::new(&mut chain);
        hook.record_successful_mod(1, 0x4242, report.patch.as_ref().unwrap());

        assert_eq!(hook.successful_mods, 1);
        assert_eq!(chain.entries.len(), initial_len + 1);
        assert!(chain.verify(), "chain integrity preserved after DGM commit");
    }

    #[test]
    fn proposer_error_recorded_in_stats() {
        struct FailingProposer;
        impl MutationProposer for FailingProposer {
            fn propose(
                &self,
                _cycle: u64,
                _snap: &EvolutionSnapshot,
            ) -> Result<MutationPatch, String> {
                Err("simulated failure".to_string())
            }
            fn name(&self) -> &str {
                "failing"
            }
        }

        let mut ev = EvolutionLoop::new(Box::new(FailingProposer));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev.maybe_evolve(1, &parent, &mut runner).unwrap().unwrap();
        assert!(r.patch.is_none());
        assert!(r.proposer_error.is_some());
        assert_eq!(ev.stats.proposer_errors, 1);
    }

    #[test]
    fn sandbox_error_recorded_when_patch_targets_unknown_knob() {
        // Proposer that returns patches for non-existent knobs simulates
        // hallucinating LLM oracle.
        struct HallucinatingProposer;
        impl MutationProposer for HallucinatingProposer {
            fn propose(
                &self,
                cycle: u64,
                _snap: &EvolutionSnapshot,
            ) -> Result<MutationPatch, String> {
                Ok(MutationPatch {
                    id: format!("hallucination_{}", cycle),
                    kind: MutationKind::ParameterTweak,
                    affected_modules: vec!["fictional".to_string()],
                    parameter_deltas: vec![ParameterDelta {
                        target: "does_not_exist".to_string(),
                        old_value: 0.0,
                        new_value: 1.0,
                    }],
                    rationale: "hallucinated".to_string(),
                    estimated_atp_cost: 0.0,
                    estimated_resource_share: 0.0,
                })
            }
            fn name(&self) -> &str {
                "hallucinating"
            }
        }

        let mut ev = EvolutionLoop::new(Box::new(HallucinatingProposer));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev.maybe_evolve(1, &parent, &mut runner).unwrap().unwrap();
        assert!(
            r.outcome.is_none(),
            "sandbox apply failure short-circuits validation"
        );
        assert!(r
            .proposer_error
            .as_ref()
            .unwrap()
            .contains("hallucinated knob"));
        assert_eq!(ev.stats.sandbox_errors, 1);
    }

    // R8-C / R10-C / R11-C C-3 fix regression tests: lineage hook atomicity.

    /// Test fixture lineage hook: counts calls + can be configured to
    /// succeed or fail.
    struct MockLineageHook {
        next_generation: u64,
        calls: std::sync::Arc<std::sync::Mutex<Vec<u64>>>,
        force_error: Option<String>,
    }

    impl LineageHook for MockLineageHook {
        fn record_successful_mod(
            &mut self,
            _patch: &MutationPatch,
            cycle: u64,
        ) -> Result<u64, String> {
            self.calls.lock().unwrap().push(cycle);
            if let Some(e) = &self.force_error {
                return Err(e.clone());
            }
            self.next_generation += 1;
            Ok(self.next_generation)
        }
    }

    #[test]
    fn evolution_loop_calls_lineage_hook_on_accepted_outcome() {
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let hook = MockLineageHook {
            next_generation: 5,
            calls: calls.clone(),
            force_error: None,
        };
        let mut ev = EvolutionLoop::new_with_lineage(
            Box::new(LocalMutationProposer::default()),
            Box::new(hook),
        );
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        assert!(r.was_committed(), "well-formed proposal must commit");
        assert!(
            r.is_atomic_commit(),
            "atomic commit expected: outcome accepted AND hook succeeded"
        );
        assert_eq!(
            r.generation_after,
            Some(6),
            "lineage hook returned generation_after = next_generation + 1"
        );
        assert_eq!(
            *calls.lock().unwrap(),
            vec![2000],
            "hook should be called exactly once at this cycle"
        );
    }

    #[test]
    fn evolution_loop_lineage_hook_failure_blocks_atomic_commit() {
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let hook = MockLineageHook {
            next_generation: 5,
            calls: calls.clone(),
            force_error: Some("disk full".to_string()),
        };
        let mut ev = EvolutionLoop::new_with_lineage(
            Box::new(LocalMutationProposer::default()),
            Box::new(hook),
        );
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        // Validator still accepted the patch
        assert!(r.was_committed());
        // But atomic commit FAILED — caller MUST NOT apply patch.
        assert!(
            !r.is_atomic_commit(),
            "atomic commit must be FALSE when lineage hook errors"
        );
        assert!(r.lineage_hook_failed());
        assert_eq!(r.generation_after, None);
        assert!(r.lineage_error.as_ref().unwrap().contains("disk full"));
    }

    #[test]
    fn evolution_loop_without_lineage_hook_remains_legacy_api() {
        // No hook attached → legacy behaviour: was_committed() is the
        // signal, caller manages lineage manually. is_atomic_commit()
        // returns true on accepted outcomes (no hook to fail).
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        assert!(r.was_committed());
        assert!(
            r.is_atomic_commit(),
            "legacy API (no hook) treats accepted outcomes as atomic — \
             caller is responsible for lineage"
        );
        assert_eq!(
            r.generation_after, None,
            "no hook → no generation_after set"
        );
        assert!(!r.lineage_hook_failed());
    }

    // ── Wave 9 E1 — IdentityGate wired в maybe_evolve ─────────────────────────

    /// Helper: build a deterministic reference tuple for identity-gate tests.
    fn ref_identity_tuple(soul_seed: f32) -> IdentityInvariantTuple {
        IdentityInvariantTuple {
            koopman_scalar: soul_seed * soul_seed,
            nca_signature: vec![0.1, 0.2, 0.3, 0.4],
            polarization_stiefel: 1.0,
            hopfield_basin: Some(0),
            probabilistic_eigenbasis: vec![1.0, 0.5, 0.25],
            hopfield_curvature: None,
            hopfield_ontogeny: None,
            soul_seed,
            computed_at_unix: 0,
        }
    }

    /// Mock runner that emits a candidate tuple BYTE-IDENTICAL to the
    /// reference — identity should pass. Mirrors MockGoodCycleRunner's
    /// metric profile (eurekas every 5 cycles → negative regression score
    /// → oracle accepts).
    struct IdentityCloneRunner {
        tuple: IdentityInvariantTuple,
    }
    impl CycleRunner for IdentityCloneRunner {
        fn run_cycle(&mut self, cycle: u64, metrics: &mut BehaviouralMetrics) {
            metrics.mean_loss = (metrics.mean_loss * 0.9 + 0.1).max(0.0);
            metrics.efe = (metrics.efe * 0.95).max(0.0);
            metrics.drift = 0.01;
            if cycle % 5 == 0 {
                metrics.eurekas += 1;
            }
        }
        fn current_identity_tuple(&self) -> Option<IdentityInvariantTuple> {
            Some(self.tuple.clone())
        }
    }

    /// Mock runner that drifts identity far from reference — identity should
    /// reject even if behaviour improves. Same metric profile as the clone
    /// runner so the behavioural gate would normally ACCEPT — the identity
    /// gate is what blocks commit.
    struct IdentityDriftRunner {
        drifted: IdentityInvariantTuple,
    }
    impl CycleRunner for IdentityDriftRunner {
        fn run_cycle(&mut self, cycle: u64, metrics: &mut BehaviouralMetrics) {
            metrics.mean_loss = (metrics.mean_loss * 0.9 + 0.1).max(0.0);
            metrics.efe = (metrics.efe * 0.95).max(0.0);
            metrics.drift = 0.01;
            if cycle % 5 == 0 {
                metrics.eurekas += 1;
            }
        }
        fn current_identity_tuple(&self) -> Option<IdentityInvariantTuple> {
            Some(self.drifted.clone())
        }
    }

    #[test]
    fn identity_gate_passes_when_tuple_matches_reference() {
        let ref_tuple = ref_identity_tuple(0.7);
        let gate = IdentityGate::new(ref_tuple.clone(), 0.5);

        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        ev.attach_identity_gate(gate);

        let parent = baseline_snapshot(0).with_identity_tuple(ref_tuple.clone());
        let mut runner = IdentityCloneRunner { tuple: ref_tuple };

        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        assert!(r.was_committed(), "matching tuple should commit");
        let check = r
            .identity_check
            .expect("identity_check must be Some when gate attached");
        assert!(check.pass, "identity check should pass");
        assert!(check.distance < 1e-6, "distance should be ~0");
        assert_eq!(ev.stats.rejected_identity, 0);
    }

    #[test]
    fn identity_gate_rejects_when_tuple_drifts_far() {
        let ref_tuple = ref_identity_tuple(0.7);
        // Tight tolerance so any drift trips it.
        let gate = IdentityGate::new(ref_tuple.clone(), 0.05);

        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        ev.attach_identity_gate(gate);

        // Drifted tuple: large change in koopman_scalar and nca_signature.
        let mut drifted = ref_tuple.clone();
        drifted.koopman_scalar = ref_tuple.koopman_scalar + 5.0;
        drifted.nca_signature = vec![1.0, 1.0, 1.0, 1.0];
        drifted.polarization_stiefel = 0.0;

        let parent = baseline_snapshot(0).with_identity_tuple(ref_tuple);
        let mut runner = IdentityDriftRunner { drifted };

        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        assert!(
            !r.was_committed(),
            "drifted identity must NOT commit even if behaviour is fine"
        );
        let outcome = r.outcome.expect("outcome must be Some");
        assert!(
            outcome.reject_reason.contains("Identity gate rejected"),
            "reject_reason should mention identity gate: '{}'",
            outcome.reject_reason
        );
        let check = r.identity_check.expect("identity_check must be Some");
        assert!(!check.pass);
        assert!(check.distance > 0.05);
        assert_eq!(
            ev.stats.rejected_identity, 1,
            "rejected_identity counter must increment on identity rejection"
        );
    }

    #[test]
    fn identity_gate_skipped_when_no_candidate_tuple_available() {
        // Gate attached but neither runner nor snapshot supplies a tuple →
        // gate is a no-op (backward-compat for legacy callers).
        let ref_tuple = ref_identity_tuple(0.7);
        let gate = IdentityGate::new(ref_tuple, 0.05);

        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        ev.attach_identity_gate(gate);

        let parent = baseline_snapshot(0); // no identity_tuple
        let mut runner = MockGoodCycleRunner; // default trait impl returns None

        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        assert!(
            r.was_committed(),
            "no tuple → gate skipped → commit per behaviour"
        );
        assert!(
            r.identity_check.is_none(),
            "identity_check should be None when skipped"
        );
        assert_eq!(ev.stats.rejected_identity, 0);
    }

    #[test]
    fn identity_gate_falls_back_to_snapshot_tuple_when_runner_returns_none() {
        let ref_tuple = ref_identity_tuple(0.7);
        // Snapshot's identity == reference → falls back, passes.
        let gate = IdentityGate::new(ref_tuple.clone(), 0.5);

        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        ev.attach_identity_gate(gate);

        let parent = baseline_snapshot(0).with_identity_tuple(ref_tuple);
        let mut runner = MockGoodCycleRunner; // returns None for current_identity_tuple

        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        // Snapshot fallback gave the reference itself → distance 0 → pass.
        assert!(r.was_committed());
        let check = r
            .identity_check
            .expect("identity_check populated via snapshot fallback");
        assert!(check.pass);
    }

    #[test]
    fn identity_gate_off_keeps_legacy_behavior() {
        // No gate attached at all → behaves identically to pre-fix version.
        let mut ev = EvolutionLoop::new(Box::new(LocalMutationProposer::default()));
        ev.enable().unwrap();
        let parent = baseline_snapshot(0);
        let mut runner = MockGoodCycleRunner;
        let r = ev
            .maybe_evolve(2000, &parent, &mut runner)
            .unwrap()
            .unwrap();
        assert!(r.was_committed());
        assert!(
            r.identity_check.is_none(),
            "no gate attached → identity_check stays None (legacy compat)"
        );
        assert_eq!(ev.stats.rejected_identity, 0);
    }
}
