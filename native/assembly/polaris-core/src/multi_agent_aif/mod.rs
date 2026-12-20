//! # Multi-Agent Active Inference (TIER 3.D)
//!
//! ## ⚠ Wave 8 L4 honesty marker (Sprint #60 review)
//!
//! **As of Sprint #60 / 10-wave review, this module is library-complete
//! but NOT wired into Polaris's actual run loop.** Code below compiles
//! и passes unit tests, но:
//!
//!   - `lifecycle.rs::run_cycle` does NOT subscribe к `SwarmGossip`
//!     `"aif.posterior"` topic.
//!   - `growth_planner` does NOT consume `JointEfeBreakdown` for
//!     coordination-aware branch ranking.
//!   - `swarm_executor` does NOT broadcast `PeerPosterior` summaries.
//!
//! Wire points are documented в `SwarmAifAdapter` doc-comments. Activating
//! this module в production wymaga 3 follow-up commits (see Vision letter
//! 048 rev. 3 для plan). Until then, treat the API surface как stub-for-
//! future-wire, не как production coordination layer.
//!
//! Principled multi-agent coordination через **belief propagation** и
//! **joint EFE** для Polaris's swarm. Friston et al. "Active Inference
//! and Agency" 2024-25 + Heins/Millidge pymdp_swarm extensions.
//!
//! ## Зачем
//!
//! Substrate's существующий swarm coordinator (`distributed_swarm`,
//! `swarm_executor`) обменивается phase signals, Merkle roots, и sister
//! gossip — это **flat consensus** через broadcast или mpsc routing.
//! Это правильно для **emergency** coordination (Phase3Attack defense),
//! но не использует **probabilistic** posterior structure substrate's
//! per-agent active inference engine (`active_imagination`).
//!
//! TIER 3.D adds principled BP layer **поверх** existing swarm coordinator:
//!
//!   1. Each swarm member (organism / node) computes own AIF posterior
//!      (action-marginal через `from_action_efe`).
//!   2. Peers share compact `PeerPosterior` summaries (NOT raw state).
//!   3. Trust-weighted message aggregation (BP step) updates local posterior.
//!   4. Joint EFE estimator adjusts local EFE с coordination bonus/penalty
//!      based on aggregated peer marginal.
//!   5. Substrate's `ActiveImagination::active_planning` использует
//!      JOINT EFE-ranked branches вместо local-only EFE.
//!
//! ## Архитектурный pattern — ADDITIVE
//!
//! Existing `distributed_swarm.rs`, `swarm_executor.rs`, и
//! `active_imagination.rs` НЕ изменяются. TIER 3.D — pure addition:
//!
//!   * `peer_posterior::PeerPosterior` — wire-stable compact summary
//!   * `belief_propagation::AgentBpState` / `BeliefPropagationNetwork`
//!   * `joint_efe::compute_joint_efe`
//!   * `SwarmAifAdapter` (этот файл) — bridge между substrate's swarm
//!     bus и BP/JEFE state. Substrate's lifecycle code не обязан
//!     adapter'а активировать.
//!
//! ## Feature gate
//!
//! Module compiles unconditionally чтобы быть unit-testable, но
//! **wire-points** (swarm_bus integration, lifecycle hook) gated на
//! Cargo feature `multi_agent_aif` чтобы default builds substrate's
//! existing code path сохранялись unchanged. См. `Cargo.toml`.
//!
//! ## TIER 2.D OT integration
//!
//! Если crate имеет `endocrine::oxytocin::Oxytocin` (TIER 2.D feature
//! `five_neuromodulators`), `SwarmAifAdapter::sync_trust_from_oxytocin`
//! берёт OT-derived trust map. Иначе — flat trust = 1.0 fallback.
//! См. `set_trust_provider`.
//!
//! ## Honesty about coverage
//!
//! Substrate's существующий swarm coordinator (`distributed_swarm`)
//! построен вокруг **Merkle-root gossip + phase consensus**, не
//! posterior-belief BP. Это означает что для **production** wire BP
//! поверх existing bus требует:
//!
//!   1. Subscribe to `SwarmGossip` channel с дополнительным kind tag
//!      `"aif.posterior"`.
//!   2. Serialize `PeerPosterior` как payload (JSON через serde).
//!   3. Деserialize и feed в `AgentBpState::bp_step`.
//!
//! Adapter ниже реализует #2 и #3, но #1 требует caller в
//! `lifecycle.rs` (substrate's main loop) которое в этом sprint
//! out-of-scope для read-only safety. Adapter тестируется stand-alone
//! и через synthetic SwarmGossip flow.

pub mod belief_propagation;
pub mod joint_efe;
pub mod peer_posterior;

pub use belief_propagation::{
    AgentBpState, BeliefPropagationNetwork, BpRoundResult, DEFAULT_ANOMALY_DECAY,
    DEFAULT_ANOMALY_TV_THRESHOLD, DEFAULT_CONV_EPSILON, DEFAULT_CONV_WINDOW, DEFAULT_DAMPING,
    DEFAULT_TRUST,
};
pub use joint_efe::{
    argmin_joint_efe, compute_joint_efe, CoordinationPreference, JointEfeBreakdown, JointEfeConfig,
};
pub use peer_posterior::{
    PeerPosterior, PosteriorFormat, MAX_PCA_COMPONENTS, POSTERIOR_FORMAT_VERSION,
};

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ─── Trust provider abstraction (TIER 2.D bridge) ────────────────────────────

/// Trust provider trait — поставляет per-peer trust weights к BP layer.
/// Default impl `FlatTrust(1.0)` используется если TIER 2.D OT недоступен.
pub trait TrustProvider: Send + Sync {
    /// Trust score [0, 1] для peer с данным id. На unknown peer → `default`.
    fn trust_for(&self, peer_id: &str) -> f32;
}

/// Constant trust для всех peers — fallback path без TIER 2.D wiring.
#[derive(Clone, Debug)]
pub struct FlatTrust(pub f32);

impl TrustProvider for FlatTrust {
    fn trust_for(&self, _peer_id: &str) -> f32 {
        self.0.clamp(0.0, 1.0)
    }
}

/// Map-based trust provider — caller-curated, useful для testing и
/// для substrate's growth_planner if it wants to express per-peer policy.
#[derive(Clone, Debug, Default)]
pub struct MapTrust {
    pub weights: HashMap<String, f32>,
    pub default_weight: f32,
}

impl MapTrust {
    pub fn new(default_weight: f32) -> Self {
        Self {
            weights: HashMap::new(),
            default_weight: default_weight.clamp(0.0, 1.0),
        }
    }

    pub fn set(&mut self, peer_id: impl Into<String>, w: f32) {
        self.weights.insert(peer_id.into(), w.clamp(0.0, 1.0));
    }
}

impl TrustProvider for MapTrust {
    fn trust_for(&self, peer_id: &str) -> f32 {
        *self.weights.get(peer_id).unwrap_or(&self.default_weight)
    }
}

// ─── TIER 2.D Oxytocin bridge (optional) ─────────────────────────────────────
//
// Substrate's TIER 2.D adds `endocrine::oxytocin::Oxytocin` со state и
// per-peer affinity map. Этот crate sprint-12-full-merge **не имеет**
// endocrine module — TIER 2.D livet на отдельной ветке.
//
// Чтобы не блокировать substrate's TIER 3.D на TIER 2.D merge, мы
// implement bridge через **trait erasure** — caller (на той ветке где
// endocrine module уже доступен) реализует TrustProvider over Oxytocin
// и передаёт в SwarmAifAdapter::set_trust_provider. Здесь мы предоставляем
// **placeholder** OxytocinBridgeStub чтобы compile-tests path был
// observable. См. `try_attach_oxytocin_bridge`.
//
// Когда обе ветки merge, substrate's lifecycle code добавит:
//
// ```ignore
// #[cfg(feature = "five_neuromodulators")]
// impl TrustProvider for crate::endocrine::oxytocin::Oxytocin {
//     fn trust_for(&self, peer_id: &str) -> f32 {
//         self.affinity_for(peer_id).clamp(0.0, 1.0)
//     }
// }
// ```

/// Statistics about TIER 2.D OT availability — populated during
/// `try_attach_oxytocin_bridge`. Logged through `manifest()`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OxytocinBridgeStatus {
    /// True если adapter получил non-trivial OT TrustProvider.
    pub oxytocin_attached: bool,
    /// Human-readable reason / version tag.
    pub note: String,
}

// ─── SwarmAifAdapter — bridge между existing swarm bus и BP layer ────────────

/// Coordinator that owns local BP state for THIS substrate instance и
/// связывает существующий swarm gossip с belief propagation. Substrate's
/// main loop (eventually) держит один экземпляр в `OrganismState`.
///
/// Adapter pure additive: substrate's existing swarm_executor продолжает
/// работать без него. Активация — opt-in.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SwarmAifAdapter {
    /// Local agent id (substrate's organism id или node_id).
    pub local_agent_id: String,
    /// Per-agent BP state (только local; peer state живёт у peers).
    pub bp_state: AgentBpState,
    /// Joint EFE configuration; tunable per cycle.
    pub joint_cfg: JointEfeConfig,
    /// How often (in cycles) substrate publishes own posterior. Higher →
    /// less bandwidth, slower convergence.
    pub publish_interval_cycles: usize,
    /// Cycle of last publish — для interval gating.
    pub last_publish_cycle: usize,
    /// Cycles since last successful BP step (telemetry).
    pub cycles_since_bp: usize,
    /// Lifetime BP rounds performed.
    pub total_bp_rounds: u64,
    /// Lifetime joint EFE applications.
    pub total_joint_efe_applications: u64,
    /// TIER 2.D bridge status (informational).
    pub oxytocin_status: OxytocinBridgeStatus,
    /// In-memory queue of pending peer posteriors awaiting next BP step.
    /// Serializable — survives ARP via state persistence.
    pub pending_messages: Vec<PeerPosterior>,

    /// Sprint #61.1.3 — frustration trail. Last N (=100) frustration
    /// snapshots, oldest-first. Used by `detect_byzantine_peer` для
    /// flagging peers что появляются в conflicted_pairs > 80% recent cycles.
    #[serde(default)]
    pub frustration_history: Vec<SwarmFrustration>,
}

// ─── Sprint #61.1.3 — spin-glass frustration + consensus structures ─────

/// Sprint #61.1.3 — Spin-glass-style swarm frustration snapshot.
/// Formula (Qwen #003): frustration = Σ_{i<j} prec_i·prec_j·(1 - cos_sim(i,j))
///
/// Высокий frustration → swarm в споре. Высокая precision means confident
/// disagreement (which hurts more than uncertain disagreement). При threshold
/// (через allostatic capacity) → cortisol bump через hypothalamus.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct SwarmFrustration {
    /// Sum of pairwise frustration contributions.
    pub frustration: f32,
    /// Top conflicting pairs sorted descending. Used by Byzantine detection.
    /// Each entry: (peer_id_a, peer_id_b, contribution).
    pub conflicted_pairs: Vec<(String, String, f32)>,
    /// Number of peer messages в snapshot (для normalization decisions).
    pub n_peers: usize,
}

/// Sprint #61.1.3 — Spin-glass-style swarm consensus snapshot.
/// Complement к frustration: high consensus → oxytocin bump (social bonding).
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct SwarmConsensus {
    /// Precision-weighted average cosine similarity между всех pair'ов
    /// peer posteriors. [-1, 1]; ~1 = total alignment.
    pub consensus: f32,
    /// Top aligned pairs sorted descending. (peer_id_a, peer_id_b, cos_sim).
    pub aligned_pairs: Vec<(String, String, f32)>,
    pub n_peers: usize,
}

/// Sprint #61.1.3 — capacity для byzantine detection history. 100 = last
/// 100 frustration snapshots, аналогично biological «recency effect».
pub const FRUSTRATION_HISTORY_CAP: usize = 100;

/// Threshold для byzantine flag — peer appears в top conflicted_pairs ≥ 80%
/// of last FRUSTRATION_HISTORY_CAP cycles → likely adversarial.
pub const BYZANTINE_APPEARANCE_THRESHOLD_PCT: f32 = 0.80;

/// Default publish interval. 50_000 cycles согласован с
/// `distributed_swarm::DEFAULT_GOSSIP_INTERVAL` — same rhythm.
pub const DEFAULT_AIF_PUBLISH_INTERVAL: usize = 50_000;

impl SwarmAifAdapter {
    pub fn new(local_agent_id: impl Into<String>) -> Self {
        let id_str = local_agent_id.into();
        Self {
            bp_state: AgentBpState::new(id_str.clone()),
            local_agent_id: id_str,
            joint_cfg: JointEfeConfig::default(),
            publish_interval_cycles: DEFAULT_AIF_PUBLISH_INTERVAL,
            last_publish_cycle: 0,
            cycles_since_bp: 0,
            total_bp_rounds: 0,
            total_joint_efe_applications: 0,
            oxytocin_status: OxytocinBridgeStatus::default(),
            pending_messages: Vec::new(),
            frustration_history: Vec::new(),
        }
    }

    /// Sprint #61.1.3 — Compute spin-glass frustration over **current** pending
    /// peer messages. MUST be called BEFORE `step()` — последний drains
    /// `pending_messages`.
    ///
    /// Returns SwarmFrustration с total frustration + top conflicted pairs
    /// (limited к 8 to keep payload bounded). Snapshot also pushed into
    /// `frustration_history` (ring buffer cap FRUSTRATION_HISTORY_CAP) для
    /// downstream Byzantine peer detection.
    pub fn compute_swarm_frustration(&mut self) -> SwarmFrustration {
        let mut pairs: Vec<(String, String, f32)> = Vec::new();
        let mut total: f32 = 0.0;
        let n = self.pending_messages.len();

        for i in 0..n {
            for j in (i + 1)..n {
                let p1 = &self.pending_messages[i];
                let p2 = &self.pending_messages[j];
                // Only ActionMarginal posteriors могут contribute (others
                // не поддерживают cosine_similarity); silent skip.
                let cos = match p1.cosine_similarity(p2) {
                    Ok(c) => c,
                    Err(_) => continue,
                };
                let prec_i = p1.precision();
                let prec_j = p2.precision();
                // Frustration contribution: prec·prec·(1-cos)
                let contrib = prec_i * prec_j * (1.0 - cos).max(0.0);
                if contrib.is_finite() && contrib > 0.0 {
                    total += contrib;
                    pairs.push((p1.agent_id.clone(), p2.agent_id.clone(), contrib));
                }
            }
        }

        // Sort descending by contribution; keep top 8.
        pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        pairs.truncate(8);

        let snapshot = SwarmFrustration {
            frustration: if total.is_finite() { total } else { 0.0 },
            conflicted_pairs: pairs,
            n_peers: n,
        };

        // Push to ring buffer.
        self.frustration_history.push(snapshot.clone());
        if self.frustration_history.len() > FRUSTRATION_HISTORY_CAP {
            let drop = self.frustration_history.len() - FRUSTRATION_HISTORY_CAP;
            self.frustration_history.drain(0..drop);
        }

        snapshot
    }

    /// Sprint #61.1.3 — Compute swarm consensus (anti-frustration).
    /// Precision-weighted average cosine similarity. Snapshot не сохраняется
    /// в history (consensus не нужен для byzantine detection — frustration
    /// делает это).
    pub fn compute_swarm_consensus(&self) -> SwarmConsensus {
        let mut total_sim: f32 = 0.0;
        let mut total_w: f32 = 0.0;
        let mut pairs: Vec<(String, String, f32)> = Vec::new();
        let n = self.pending_messages.len();

        for i in 0..n {
            for j in (i + 1)..n {
                let p1 = &self.pending_messages[i];
                let p2 = &self.pending_messages[j];
                let cos = match p1.cosine_similarity(p2) {
                    Ok(c) => c,
                    Err(_) => continue,
                };
                let w = p1.precision() * p2.precision();
                if !w.is_finite() || w <= 0.0 {
                    continue;
                }
                total_sim += cos * w;
                total_w += w;
                pairs.push((p1.agent_id.clone(), p2.agent_id.clone(), cos));
            }
        }

        let consensus = if total_w > 0.0 {
            total_sim / total_w
        } else {
            0.0
        };

        // Top aligned pairs (descending cos_sim).
        pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        pairs.truncate(8);

        SwarmConsensus {
            consensus: if consensus.is_finite() {
                consensus.clamp(-1.0, 1.0)
            } else {
                0.0
            },
            aligned_pairs: pairs,
            n_peers: n,
        }
    }

    /// Sprint #61.1.3 — Byzantine peer detection. Returns true если `peer_id`
    /// appeared в top conflicted_pairs of recent frustration snapshots more
    /// than BYZANTINE_APPEARANCE_THRESHOLD_PCT (80%) of the time.
    ///
    /// Защита от adversarial peers что deliberately отправляют high-precision
    /// orthogonal posteriors чтобы вызвать pain в Polaris. Caller (lifecycle)
    /// проверяет periodically per peer и reduces trust weight in TrustProvider.
    pub fn detect_byzantine_peer(&self, peer_id: &str) -> bool {
        if self.frustration_history.is_empty() {
            return false;
        }
        let total = self.frustration_history.len() as f32;
        let appearance_count = self
            .frustration_history
            .iter()
            .filter(|fr| {
                fr.conflicted_pairs
                    .iter()
                    .any(|(a, b, _)| a == peer_id || b == peer_id)
            })
            .count() as f32;
        (appearance_count / total) >= BYZANTINE_APPEARANCE_THRESHOLD_PCT
    }

    /// Override publish interval. Used at construction / hypothalamus tuning.
    pub fn with_publish_interval(mut self, cycles: usize) -> Self {
        self.publish_interval_cycles = cycles.max(1);
        self
    }

    /// Override joint coordination config (substrate's hypothalamus driving
    /// stance per phase).
    pub fn set_joint_config(&mut self, cfg: JointEfeConfig) {
        self.joint_cfg = cfg;
    }

    /// Decide whether substrate should publish own posterior this cycle.
    /// True at first cycle и thereafter каждые `publish_interval_cycles`.
    pub fn should_publish(&self, cycle: usize) -> bool {
        if self.last_publish_cycle == 0 && cycle > 0 {
            return true;
        }
        cycle.saturating_sub(self.last_publish_cycle) >= self.publish_interval_cycles
    }

    /// Record that we've published our posterior at `cycle`.
    pub fn mark_published(&mut self, cycle: usize) {
        self.last_publish_cycle = cycle;
    }

    /// Build substrate's outgoing posterior. Caller передаёт substrate's
    /// per-action local EFE и temperature (typically 1.0). Returns
    /// `PeerPosterior` ready для wire send (JSON via serde).
    ///
    /// `generation` — increment per publish (caller maintains counter).
    pub fn build_outgoing_posterior(
        &self,
        local_efe_per_action: &[f32],
        generation: u64,
        cycle: usize,
        temperature: f32,
    ) -> PeerPosterior {
        PeerPosterior::from_action_efe(
            self.local_agent_id.clone(),
            generation,
            cycle,
            local_efe_per_action,
            temperature,
        )
    }

    /// Enqueue inbound peer posterior. Caller (substrate's gossip receiver)
    /// invokes per received `aif.posterior` swarm message. Validates на
    /// enqueue; invalid messages dropped silently (no panic).
    pub fn ingest_peer_posterior(&mut self, p: PeerPosterior) {
        if p.agent_id == self.local_agent_id {
            return; // ignore self-echo
        }
        if p.validate().is_err() {
            return;
        }
        // Bounded queue — prevent memory blow-up if peers chatty.
        const MAX_PENDING: usize = 256;
        if self.pending_messages.len() >= MAX_PENDING {
            self.pending_messages.remove(0); // drop oldest
        }
        self.pending_messages.push(p);
    }

    /// Run a BP step using currently-queued peer messages. Substrate calls
    /// this once per `publish_interval_cycles`. After call, queue cleared.
    ///
    /// Returns updated posterior (substrate's belief about own policy).
    pub fn run_bp_step(&mut self, local_posterior: &PeerPosterior) -> BpRoundResult {
        // Use latest message per agent (drop duplicates).
        let mut latest: HashMap<String, PeerPosterior> = HashMap::new();
        for m in self.pending_messages.drain(..) {
            // Keep latest by (generation, cycle).
            let key = m.agent_id.clone();
            let keep = match latest.get(&key) {
                Some(existing) => (m.generation, m.cycle) > (existing.generation, existing.cycle),
                None => true,
            };
            if keep {
                latest.insert(key, m);
            }
        }
        let msgs: Vec<PeerPosterior> = latest.into_values().collect();
        let result = self.bp_state.bp_step(local_posterior, &msgs);
        self.total_bp_rounds += 1;
        self.cycles_since_bp = 0;
        result
    }

    /// Apply joint EFE adjustment to substrate's local per-action EFE
    /// vector. Returns modified vector (lower = better, как substrate
    /// expects). Pure additive — local_efe untouched if no peers / Neutral.
    ///
    /// `peer_trust_provider`: external trust authority (TIER 2.D OT в
    /// production path; FlatTrust(1.0) для fallback).
    pub fn apply_joint_efe(
        &mut self,
        local_efe_per_action: &[f32],
        peer_trust_provider: &dyn TrustProvider,
    ) -> JointEfeBreakdown {
        let posteriors: Vec<PeerPosterior> = self
            .bp_state
            .current_posterior()
            .iter()
            .map(|p| (*p).clone())
            .collect();
        // Self-posterior alone не имеет смысла для joint EFE. Use ALL queued
        // posteriors from latest BP round (we extract from bp_state.last_posterior
        // если single agent OR from caller-provided peer set).
        //
        // Honest design choice: substrate's BP state хранит ТОЛЬКО updated local
        // posterior, не raw peer copies. Для joint EFE нужны peer posteriors,
        // которые мы должны хранить отдельно. Используем pending_messages snapshot
        // ДО run_bp_step (caller responsibility to call apply_joint_efe BEFORE
        // run_bp_step within a cycle). Below we use pending_messages copy.
        let _ = posteriors; // suppress unused warning; logic ниже использует pending.
        let peer_posteriors: Vec<PeerPosterior> = self.pending_messages.clone();
        let trusts: Vec<f32> = peer_posteriors
            .iter()
            .map(|p| peer_trust_provider.trust_for(&p.agent_id))
            .collect();
        let breakdown = compute_joint_efe(
            local_efe_per_action,
            &peer_posteriors,
            &trusts,
            &self.joint_cfg,
        )
        .unwrap_or_else(|_| JointEfeBreakdown {
            local_efe: local_efe_per_action.to_vec(),
            coordination_bonus: vec![0.0; local_efe_per_action.len()],
            joint_efe: local_efe_per_action.to_vec(),
            effective_peer_mass: 0.0,
        });
        self.total_joint_efe_applications += 1;
        breakdown
    }

    /// R8-C / R10-C / R11-C C-1 fix: unified step() API that orchestrates
    /// apply_joint_efe → run_bp_step in the correct order, eliminating the
    /// caller-responsibility ordering footgun.
    ///
    /// The old contract required callers to invoke
    /// `apply_joint_efe(local_efe, ...)` BEFORE `run_bp_step(local_post, ...)`
    /// within each cycle. If the order was reversed, `run_bp_step` drained
    /// `pending_messages`, then `apply_joint_efe` saw an empty peer set and
    /// silently returned `effective_peer_mass=0.0` — substrate's coordination
    /// behaviour collapsed to "no peers" without any error signal.
    ///
    /// `step()` makes the order impossible to get wrong: it snapshots
    /// pending into joint_efe FIRST, then runs BP which drains the queue.
    /// Returns both results in a single struct.
    ///
    /// Substrate's lifecycle SHOULD call this instead of invoking the two
    /// methods separately. The two-method API is retained for backwards
    /// compatibility but deprecated for new call sites.
    pub fn step(
        &mut self,
        local_efe_per_action: &[f32],
        local_posterior: &PeerPosterior,
        peer_trust_provider: &dyn TrustProvider,
    ) -> SwarmStepResult {
        // Step 1: compute joint EFE using pending peer posteriors (must be
        // before run_bp_step which drains them).
        let joint = self.apply_joint_efe(local_efe_per_action, peer_trust_provider);
        // Step 2: belief propagation round, which drains pending_messages.
        let bp = self.run_bp_step(local_posterior);
        SwarmStepResult { joint, bp }
    }

    /// Note TIER 2.D OT bridge attachment. Caller на TIER 2.D branch
    /// invokes once при init если endocrine module present.
    pub fn note_oxytocin_attached(&mut self, note: impl Into<String>) {
        self.oxytocin_status.oxytocin_attached = true;
        self.oxytocin_status.note = note.into();
    }

    /// Convert this adapter's outgoing posterior к SwarmGossip-equivalent
    /// payload (JSON string). Caller wraps в actual SwarmGossip struct с
    /// kind = "aif.posterior".
    ///
    /// Returns None если serialization fails (extremely unlikely).
    pub fn serialize_posterior(p: &PeerPosterior) -> Option<String> {
        serde_json::to_string(p).ok()
    }

    /// Parse inbound aif.posterior gossip payload. Returns None on bad JSON.
    pub fn deserialize_posterior(payload: &str) -> Option<PeerPosterior> {
        serde_json::from_str::<PeerPosterior>(payload).ok()
    }

    /// Telemetry manifest — human-readable string for diary / dashboard.
    pub fn manifest(&self) -> String {
        let mut s = String::new();
        s.push_str("=== MULTI-AGENT AIF (TIER 3.D) ===\n");
        s.push_str(&format!("Local agent: {}\n", self.local_agent_id));
        s.push_str(&format!(
            "Publish interval: every {} cycles\n",
            self.publish_interval_cycles
        ));
        s.push_str(&format!(
            "Joint cfg: coord_weight={:.3}, preference={:?}, min_peer_mass={:.3}\n",
            self.joint_cfg.coordination_weight,
            self.joint_cfg.preference,
            self.joint_cfg.min_peer_mass
        ));
        s.push_str(&format!(
            "Lifetime: BP rounds={}, JEFE applications={}, anomalies={}\n",
            self.total_bp_rounds,
            self.total_joint_efe_applications,
            self.bp_state.total_anomalies_rejected
        ));
        s.push_str(&format!(
            "Pending peer messages: {}\n",
            self.pending_messages.len()
        ));
        s.push_str(&format!(
            "Converged: {}, last KL window len={}\n",
            self.bp_state.is_converged(),
            self.bp_state.recent_kls.len()
        ));
        s.push_str(&format!(
            "OT bridge: attached={}, note='{}'\n",
            self.oxytocin_status.oxytocin_attached, self.oxytocin_status.note
        ));
        s
    }
}

impl Default for SwarmAifAdapter {
    fn default() -> Self {
        Self::new("substrate-local")
    }
}

/// R8-C / R10-C / R11-C C-1 fix: bundled result of `SwarmAifAdapter::step()`.
/// Substrate's lifecycle reads `joint` for action selection и `bp` for
/// telemetry (convergence, anomaly count, trust scores).
#[derive(Clone, Debug)]
pub struct SwarmStepResult {
    pub joint: JointEfeBreakdown,
    pub bp: BpRoundResult,
}

// ─── Tests — adapter + integration smoke ─────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_publish_interval_gates_first_cycle() {
        let a = SwarmAifAdapter::new("local");
        assert!(!a.should_publish(0)); // edge: cycle 0
        assert!(a.should_publish(1)); // first non-zero cycle
    }

    #[test]
    fn adapter_publish_interval_repeats() {
        let mut a = SwarmAifAdapter::new("local").with_publish_interval(100);
        // First cycle past zero — publish.
        assert!(a.should_publish(50));
        a.mark_published(50);
        assert!(!a.should_publish(149));
        assert!(a.should_publish(150));
    }

    #[test]
    fn adapter_self_echo_ignored() {
        let mut a = SwarmAifAdapter::new("local");
        let self_post = PeerPosterior::from_action_efe("local", 1, 0, &[1.0, 2.0], 1.0);
        a.ingest_peer_posterior(self_post);
        assert!(a.pending_messages.is_empty());
    }

    #[test]
    fn adapter_invalid_message_dropped() {
        let mut a = SwarmAifAdapter::new("local");
        let mut bad = PeerPosterior::from_action_efe("peer", 1, 0, &[1.0, 2.0], 1.0);
        bad.data.push(0.5); // breaks validate
        a.ingest_peer_posterior(bad);
        assert!(a.pending_messages.is_empty());
    }

    #[test]
    fn adapter_run_bp_step_drains_pending() {
        let mut a = SwarmAifAdapter::new("local");
        a.bp_state.set_trust("peer1", 1.0);
        a.bp_state.damping = 0.5;
        let p = PeerPosterior::from_action_efe("peer1", 1, 0, &[100.0, 0.0], 1.0);
        a.ingest_peer_posterior(p);
        assert_eq!(a.pending_messages.len(), 1);
        let local = PeerPosterior::from_action_efe("local", 1, 0, &[0.0, 100.0], 1.0);
        let r = a.run_bp_step(&local);
        assert!(r.updated_posterior.is_some());
        assert!(a.pending_messages.is_empty(), "pending not drained");
    }

    #[test]
    fn adapter_apply_joint_efe_neutral_returns_local() {
        let mut a = SwarmAifAdapter::new("local");
        a.joint_cfg = JointEfeConfig::default(); // Neutral
        let local_efe = vec![1.0, 2.0, 3.0];
        let trust = FlatTrust(1.0);
        let r = a.apply_joint_efe(&local_efe, &trust);
        assert_eq!(r.joint_efe, local_efe);
    }

    #[test]
    fn adapter_apply_joint_efe_conform_with_peer() {
        let mut a = SwarmAifAdapter::new("local");
        a.joint_cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        // Peer prefers action 2 (low EFE).
        let peer = PeerPosterior::from_action_efe("peer1", 1, 0, &[10.0, 10.0, 0.0], 1.0);
        a.ingest_peer_posterior(peer);
        let local_efe = vec![1.0, 1.0, 1.0]; // indifferent
        let trust = FlatTrust(1.0);
        let r = a.apply_joint_efe(&local_efe, &trust);
        // Action 2 should have lowest joint EFE.
        assert_eq!(argmin_joint_efe(&r), 2);
    }

    /// R8-C / R10-C / R11-C C-1 fix regression lock: step() snapshots peer
    /// posteriors BEFORE run_bp_step drains them, so apply_joint_efe sees
    /// a non-empty peer set. Without this, the ordering footgun (caller
    /// calling apply_joint_efe AFTER run_bp_step) silently collapsed
    /// coordination behaviour to "no peers".
    #[test]
    fn adapter_step_api_snapshots_peers_before_bp_drain() {
        let mut a = SwarmAifAdapter::new("local");
        a.bp_state.set_trust("peer1", 1.0);
        a.joint_cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let peer = PeerPosterior::from_action_efe("peer1", 1, 0, &[10.0, 0.0, 0.0], 1.0);
        a.ingest_peer_posterior(peer);
        assert_eq!(a.pending_messages.len(), 1);

        let local = PeerPosterior::from_action_efe("local", 1, 0, &[1.0, 1.0, 1.0], 1.0);
        let trust = FlatTrust(1.0);
        let result = a.step(&[1.0, 1.0, 1.0], &local, &trust);

        assert!(
            result.joint.effective_peer_mass > 0.0,
            "step() ordering broken — apply_joint_efe ran AFTER drain, saw 0 peers"
        );
        assert!(
            a.pending_messages.is_empty(),
            "step() must drain pending_messages via run_bp_step"
        );
    }

    #[test]
    fn adapter_step_api_with_empty_peers_returns_local_efe() {
        let mut a = SwarmAifAdapter::new("local");
        let local = PeerPosterior::from_action_efe("local", 1, 0, &[1.0, 2.0], 1.0);
        let trust = FlatTrust(1.0);
        let result = a.step(&[1.0, 2.0], &local, &trust);
        assert_eq!(result.joint.effective_peer_mass, 0.0);
        assert_eq!(result.joint.joint_efe, vec![1.0, 2.0]);
    }

    #[test]
    fn serialize_roundtrip() {
        let p = PeerPosterior::from_action_efe("a", 1, 0, &[1.0, 2.0, 3.0], 1.0);
        let s = SwarmAifAdapter::serialize_posterior(&p).unwrap();
        let parsed = SwarmAifAdapter::deserialize_posterior(&s).unwrap();
        assert_eq!(parsed, p);
    }

    #[test]
    fn flat_trust_provider() {
        let t = FlatTrust(0.7);
        assert!((t.trust_for("anyone") - 0.7).abs() < 1e-6);
    }

    #[test]
    fn map_trust_provider() {
        let mut t = MapTrust::new(0.4);
        t.set("peer1", 0.9);
        assert!((t.trust_for("peer1") - 0.9).abs() < 1e-6);
        assert!((t.trust_for("unknown") - 0.4).abs() < 1e-6);
    }

    #[test]
    fn manifest_contains_essentials() {
        let a = SwarmAifAdapter::new("local").with_publish_interval(100);
        let m = a.manifest();
        assert!(m.contains("local"));
        assert!(m.contains("MULTI-AGENT AIF"));
        assert!(m.contains("Publish interval: every 100"));
    }

    #[test]
    fn ot_bridge_status_default_unattached() {
        let a = SwarmAifAdapter::new("local");
        assert!(!a.oxytocin_status.oxytocin_attached);
    }

    #[test]
    fn ot_bridge_note_marks_attached() {
        let mut a = SwarmAifAdapter::new("local");
        a.note_oxytocin_attached("TIER 2.D Oxytocin v1");
        assert!(a.oxytocin_status.oxytocin_attached);
        assert!(a.oxytocin_status.note.contains("Oxytocin"));
    }

    // ─── Sprint #61.1.3 — frustration / consensus / Byzantine tests ────────

    fn mk_action_post(id: &str, efe: &[f32]) -> PeerPosterior {
        PeerPosterior::from_action_efe(id, 0, 0, efe, 1.0)
    }

    #[test]
    fn frustration_zero_when_peers_agree() {
        let mut a = SwarmAifAdapter::new("local");
        // Three peers with identical action preferences.
        a.ingest_peer_posterior(mk_action_post("p1", &[5.0, 1.0, 1.0, 1.0]));
        a.ingest_peer_posterior(mk_action_post("p2", &[5.0, 1.0, 1.0, 1.0]));
        a.ingest_peer_posterior(mk_action_post("p3", &[5.0, 1.0, 1.0, 1.0]));
        let fr = a.compute_swarm_frustration();
        assert!(
            fr.frustration < 0.01,
            "agreement → low fr: {}",
            fr.frustration
        );
        assert_eq!(fr.n_peers, 3);
    }

    #[test]
    fn frustration_high_for_orthogonal_confident_peers() {
        let mut a = SwarmAifAdapter::new("local");
        // Two peers с very confident orthogonal preferences (large EFE differences).
        a.ingest_peer_posterior(mk_action_post("p1", &[10.0, -10.0, -10.0, -10.0]));
        a.ingest_peer_posterior(mk_action_post("p2", &[-10.0, -10.0, -10.0, 10.0]));
        let fr = a.compute_swarm_frustration();
        assert!(
            fr.frustration > 0.0,
            "confident disagreement → positive frustration"
        );
        assert!(!fr.conflicted_pairs.is_empty());
    }

    #[test]
    fn frustration_empty_when_no_peers() {
        let mut a = SwarmAifAdapter::new("local");
        let fr = a.compute_swarm_frustration();
        assert_eq!(fr.frustration, 0.0);
        assert_eq!(fr.n_peers, 0);
        assert!(fr.conflicted_pairs.is_empty());
    }

    #[test]
    fn frustration_history_capped_at_100() {
        let mut a = SwarmAifAdapter::new("local");
        a.ingest_peer_posterior(mk_action_post("p1", &[1.0, 2.0]));
        for _ in 0..FRUSTRATION_HISTORY_CAP + 50 {
            a.ingest_peer_posterior(mk_action_post("p1", &[1.0, 2.0]));
            let _ = a.compute_swarm_frustration();
        }
        assert!(a.frustration_history.len() <= FRUSTRATION_HISTORY_CAP);
    }

    #[test]
    fn consensus_one_when_perfectly_aligned() {
        let mut a = SwarmAifAdapter::new("local");
        a.ingest_peer_posterior(mk_action_post("p1", &[5.0, 1.0, 1.0, 1.0]));
        a.ingest_peer_posterior(mk_action_post("p2", &[5.0, 1.0, 1.0, 1.0]));
        let cs = a.compute_swarm_consensus();
        assert!(
            cs.consensus > 0.99,
            "aligned → consensus ~1: {}",
            cs.consensus
        );
    }

    #[test]
    fn consensus_low_for_orthogonal() {
        let mut a = SwarmAifAdapter::new("local");
        // Orthogonal — see cosine_similarity_orthogonal_distributions для
        // правильного pattern (negative EFE = preferred action).
        a.ingest_peer_posterior(mk_action_post("p1", &[-10.0, 10.0, 10.0, 10.0]));
        a.ingest_peer_posterior(mk_action_post("p2", &[10.0, 10.0, 10.0, -10.0]));
        let cs = a.compute_swarm_consensus();
        assert!(cs.consensus < 0.5, "orth → low consensus: {}", cs.consensus);
    }

    #[test]
    fn consensus_zero_with_zero_peers() {
        let a = SwarmAifAdapter::new("local");
        let cs = a.compute_swarm_consensus();
        assert_eq!(cs.consensus, 0.0);
        assert_eq!(cs.n_peers, 0);
    }

    #[test]
    fn byzantine_detection_threshold() {
        let mut a = SwarmAifAdapter::new("local");
        // Simulate p_bad consistently appearing в frustration over 100 cycles.
        for _ in 0..100 {
            a.ingest_peer_posterior(mk_action_post("p_good", &[5.0, 1.0, 1.0, 1.0]));
            a.ingest_peer_posterior(mk_action_post("p_bad", &[-10.0, -10.0, -10.0, 10.0]));
            let _ = a.compute_swarm_frustration();
        }
        // p_bad should appear in nearly all snapshots.
        assert!(a.detect_byzantine_peer("p_bad"), "p_bad is byzantine");
        // p_good appears alongside but is also paired with adversarial p_bad —
        // both могут appear. Тест что p_unknown НЕ Byzantine.
        assert!(!a.detect_byzantine_peer("p_unknown"));
    }

    #[test]
    fn byzantine_detection_false_when_history_empty() {
        let a = SwarmAifAdapter::new("local");
        assert!(!a.detect_byzantine_peer("anyone"));
    }

    #[test]
    fn frustration_chaos_random_peers_no_panic() {
        // Adversarial robustness — 10 random peers should not panic
        // и return finite frustration.
        let mut a = SwarmAifAdapter::new("local");
        for i in 0..10 {
            let efe: Vec<f32> = (0..4).map(|j| ((i + j) as f32 * 1.7).sin() * 5.0).collect();
            a.ingest_peer_posterior(mk_action_post(&format!("p{}", i), &efe));
        }
        let fr = a.compute_swarm_frustration();
        assert!(fr.frustration.is_finite());
        assert!(fr.frustration >= 0.0);
    }
}
