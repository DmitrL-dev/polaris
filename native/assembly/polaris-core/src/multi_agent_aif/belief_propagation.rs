//! # Belief Propagation — Multi-Agent AIF Message Passing
//!
//! Friston et al. (2024-25) и Heins/Millidge pymdp_swarm: в multi-agent
//! active inference агенты обмениваются posterior summaries и обновляют
//! свой prior через trust-weighted aggregation. Это **loopy** BP — нет
//! гарантии convergence в general graph topology, но эмпирически сходится
//! в trust-weighted regime если граф связный и trust > некоторого porog.
//!
//! ## Алгоритм
//!
//! Каждый агент `i` держит:
//!   * собственный posterior `q_i` (action-marginal в substrate case)
//!   * trust map `w_{i,j}` для каждого peer `j` ∈ [0, 1]
//!   * received messages от peers, агрегированные с trust weights
//!
//! Per BP cycle:
//!   1. Receive: собираем `{(q_j, w_{i,j})}` от всех known peers.
//!   2. Aggregate: `m_i = Σ_j w_{i,j} * q_j  /  Σ_j w_{i,j}` (weighted mixture).
//!   3. Update: `q_i^{new} = (1-α) * q_i^{old} + α * m_i`, where α —
//!      damping factor [0, 1]. α=0 → no peer influence (independent agent),
//!      α=1 → full overwrite (rare; usually degrades).
//!   4. Validate: ensure q_i^{new} sums to 1, no NaN. На ошибке —
//!      keep old posterior (graceful degrade).
//!
//! ## Сходимость
//!
//! Lyapunov-style monitor: weighted KL between successive posteriors.
//! Convergence когда `mean_kl < epsilon` over последние N rounds.
//!
//! ## Network partition tolerance
//!
//! Если в раунде нет peer messages (partition), `aggregate` возвращает
//! `q_i` без изменений (single-agent fallback). Substrate's local action
//! selection продолжает работать без сбоев — это principled isolation.
//!
//! ## Byzantine peer protection
//!
//! Trust weights настраиваются externally (OT-driven в TIER 2.D wire),
//! но также имеют local **anomaly decay**: если peer's posterior далёк от
//! local posterior (TV distance > threshold), trust score decays
//! экспоненциально. Не replaces TIER 2.D но adds safety net.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::peer_posterior::{PeerPosterior, PosteriorFormat};

/// Default damping factor — empirically stable. Substrate's swarm может
/// override.
pub const DEFAULT_DAMPING: f32 = 0.3;
/// Default convergence epsilon (mean KL between successive posteriors).
pub const DEFAULT_CONV_EPSILON: f32 = 1e-3;
/// Default trust weight for unknown peer (medium-low).
pub const DEFAULT_TRUST: f32 = 0.5;
/// Default anomaly decay rate per cycle for outlier peer.
pub const DEFAULT_ANOMALY_DECAY: f32 = 0.95;
/// TV distance threshold above which peer считается "anomaly" (Byzantine).
pub const DEFAULT_ANOMALY_TV_THRESHOLD: f32 = 0.7;
/// Window size для convergence check (number of recent BP rounds).
pub const DEFAULT_CONV_WINDOW: usize = 8;

/// Result of one BP round for a single agent. Returned by `bp_step` для
/// telemetry / convergence monitoring.
#[derive(Clone, Debug, PartialEq)]
pub struct BpRoundResult {
    /// Updated posterior after this round (None if no valid peers).
    pub updated_posterior: Option<PeerPosterior>,
    /// KL(new ‖ old) — convergence indicator (lower = more converged).
    pub kl_to_previous: f32,
    /// Number of peer messages actually used (после trust + validate filter).
    pub effective_peers: usize,
    /// Number of peer messages rejected as anomaly (Byzantine guard).
    pub anomalies_rejected: usize,
    /// Whether convergence считается достигнутой по recent window.
    pub converged: bool,
}

/// Local BP state for one agent. Owned by the agent's swarm coordinator
/// thread; not shared. Trust weights и posterior history live here.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct AgentBpState {
    /// This agent's id.
    pub agent_id: String,
    /// Local trust map per peer (NOT включая self). Updated externally
    /// (OT-driven в TIER 2.D path) и/или внутренне (anomaly decay).
    pub trust_weights: HashMap<String, f32>,
    /// Damping factor [0, 1]; tunable.
    pub damping: f32,
    /// Last computed posterior (cached для KL update).
    pub last_posterior: Option<PeerPosterior>,
    /// Rolling window of last N KL values для convergence check.
    pub recent_kls: Vec<f32>,
    /// Window cap.
    pub conv_window: usize,
    /// Convergence epsilon.
    pub conv_epsilon: f32,
    /// Anomaly decay rate.
    pub anomaly_decay: f32,
    /// TV threshold выше которого peer flagged anomaly.
    pub anomaly_tv_threshold: f32,
    /// Total BP rounds processed.
    pub total_rounds: u64,
    /// Total anomalies rejected lifetime.
    pub total_anomalies_rejected: u64,
}

impl AgentBpState {
    pub fn new(agent_id: impl Into<String>) -> Self {
        Self {
            agent_id: agent_id.into(),
            trust_weights: HashMap::new(),
            damping: DEFAULT_DAMPING,
            last_posterior: None,
            recent_kls: Vec::new(),
            conv_window: DEFAULT_CONV_WINDOW,
            conv_epsilon: DEFAULT_CONV_EPSILON,
            anomaly_decay: DEFAULT_ANOMALY_DECAY,
            anomaly_tv_threshold: DEFAULT_ANOMALY_TV_THRESHOLD,
            total_rounds: 0,
            total_anomalies_rejected: 0,
        }
    }

    /// Override damping factor (caller-curated; substrate's growth_planner
    /// adjusts based on swarm size / observed convergence).
    pub fn with_damping(mut self, damping: f32) -> Self {
        self.damping = damping.clamp(0.0, 1.0);
        self
    }

    /// Set / overwrite trust score для конкретного peer. Используется внешним
    /// trust authority (OT в TIER 2.D, или flat=1.0 fallback).
    pub fn set_trust(&mut self, peer_id: &str, weight: f32) {
        self.trust_weights
            .insert(peer_id.to_string(), weight.clamp(0.0, 1.0));
    }

    /// Get trust weight для peer; default `DEFAULT_TRUST` если unknown.
    pub fn trust_for(&self, peer_id: &str) -> f32 {
        *self.trust_weights.get(peer_id).unwrap_or(&DEFAULT_TRUST)
    }

    /// Decay trust для outlier peer (anomaly guard). Multiplies current
    /// trust by `anomaly_decay`. Floor at 0.0.
    fn decay_trust(&mut self, peer_id: &str) {
        let current = self.trust_for(peer_id);
        let new = (current * self.anomaly_decay).max(0.0);
        self.trust_weights.insert(peer_id.to_string(), new);
    }

    /// One BP step: aggregate peer posteriors, update own posterior.
    /// `peer_msgs`: messages received this round (раз in `gossip_interval`).
    /// `local_posterior`: substrate's freshly-computed local posterior
    /// (action-marginal в текущей wire). Result encapsulates updated
    /// posterior + telemetry. Никогда не паникует.
    pub fn bp_step(
        &mut self,
        local_posterior: &PeerPosterior,
        peer_msgs: &[PeerPosterior],
    ) -> BpRoundResult {
        self.total_rounds += 1;
        // Defensive: validate local first; on error fall back to last_posterior or local as-is.
        if local_posterior.validate().is_err() {
            // Cannot safely update; return previous if any.
            return BpRoundResult {
                updated_posterior: self.last_posterior.clone(),
                kl_to_previous: 0.0,
                effective_peers: 0,
                anomalies_rejected: 0,
                converged: self.is_converged(),
            };
        }
        if local_posterior.format != PosteriorFormat::ActionMarginal {
            // BP в текущей реализации только для action-marginal.
            // Возвращаем local as-is (passthrough).
            self.last_posterior = Some(local_posterior.clone());
            return BpRoundResult {
                updated_posterior: Some(local_posterior.clone()),
                kl_to_previous: 0.0,
                effective_peers: 0,
                anomalies_rejected: 0,
                converged: self.is_converged(),
            };
        }

        let dim = local_posterior.data.len();
        let mut mixture = vec![0.0f32; dim];
        let mut total_weight = 0.0f32;
        let mut effective = 0usize;
        let mut anomalies = 0usize;

        for msg in peer_msgs {
            if msg.agent_id == self.agent_id {
                continue; // ignore self-echo через bus broadcast
            }
            if msg.validate().is_err() {
                continue;
            }
            if msg.format != PosteriorFormat::ActionMarginal {
                continue;
            }
            if msg.data.len() != dim {
                continue;
            }
            let tv = local_posterior.tv_distance(msg).unwrap_or(0.0);
            if tv > self.anomaly_tv_threshold {
                anomalies += 1;
                self.total_anomalies_rejected += 1;
                self.decay_trust(&msg.agent_id);
                continue;
            }
            let w = self.trust_for(&msg.agent_id);
            if w <= 0.0 {
                continue;
            }
            for (i, v) in msg.data.iter().enumerate() {
                mixture[i] += w * *v;
            }
            total_weight += w;
            effective += 1;
        }

        let updated = if total_weight <= 0.0 {
            // No peer influence — return local unchanged (network partition / no trust).
            local_posterior.clone()
        } else {
            // Normalize mixture
            for v in mixture.iter_mut() {
                *v /= total_weight;
            }
            // Damped update: q_new = (1-α) q_local + α m
            let alpha = self.damping;
            let mut q_new = vec![0.0f32; dim];
            for i in 0..dim {
                q_new[i] = (1.0 - alpha) * local_posterior.data[i] + alpha * mixture[i];
            }
            // Re-normalize для numerical drift защиты (sum should be already 1).
            let s: f32 = q_new.iter().sum();
            if s > 0.0 {
                for v in q_new.iter_mut() {
                    *v /= s;
                }
            }
            // Re-fingerprint
            let fp = fnv1a64_f32_local(&q_new);
            PeerPosterior {
                agent_id: local_posterior.agent_id.clone(),
                generation: local_posterior.generation,
                cycle: local_posterior.cycle,
                format: PosteriorFormat::ActionMarginal,
                full_state_dim: local_posterior.full_state_dim,
                summary_dim: local_posterior.summary_dim,
                data: q_new,
                n_components: 0,
                format_version: local_posterior.format_version,
                fingerprint: fp,
            }
        };

        // KL to previous posterior (если был); else 0.
        let kl = if let Some(prev) = &self.last_posterior {
            updated.kl_divergence(prev).unwrap_or(0.0).max(0.0)
        } else {
            0.0
        };
        self.recent_kls.push(kl);
        while self.recent_kls.len() > self.conv_window {
            self.recent_kls.remove(0);
        }
        let converged = self.is_converged();

        self.last_posterior = Some(updated.clone());

        BpRoundResult {
            updated_posterior: Some(updated),
            kl_to_previous: kl,
            effective_peers: effective,
            anomalies_rejected: anomalies,
            converged,
        }
    }

    /// Check if mean KL over recent_kls window below epsilon.
    /// Returns false until window is half-full.
    pub fn is_converged(&self) -> bool {
        if self.recent_kls.len() < self.conv_window.max(2) / 2 {
            return false;
        }
        let mean: f32 = self.recent_kls.iter().sum::<f32>() / self.recent_kls.len() as f32;
        mean < self.conv_epsilon
    }

    /// Snapshot current posterior для wire send (substrate's swarm
    /// coordinator извлекает через эту функцию).
    pub fn current_posterior(&self) -> Option<&PeerPosterior> {
        self.last_posterior.as_ref()
    }
}

// ─── BeliefPropagationNetwork — coordinator across multiple agents ───────────

/// Coordinator that owns BP state for a set of agents и facilitates
/// message exchange. Используется в standalone simulation tests
/// (3-agent benchmark) и опционально в swarm_executor wire-point
/// для in-process gossip.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct BeliefPropagationNetwork {
    /// Agent BP states keyed by agent_id.
    pub agents: HashMap<String, AgentBpState>,
    /// Topology: agent_id → list of peer ids (visible neighbors).
    /// Partition simulation = remove edges из этой таблицы.
    pub topology: HashMap<String, Vec<String>>,
    /// Round counter.
    pub round: u64,
}

impl Default for BeliefPropagationNetwork {
    fn default() -> Self {
        Self::new()
    }
}

impl BeliefPropagationNetwork {
    pub fn new() -> Self {
        Self {
            agents: HashMap::new(),
            topology: HashMap::new(),
            round: 0,
        }
    }

    /// Add agent to network. Existing entry — no-op.
    pub fn add_agent(&mut self, agent_id: impl Into<String>) -> &mut AgentBpState {
        let id = agent_id.into();
        self.topology.entry(id.clone()).or_insert_with(Vec::new);
        self.agents
            .entry(id.clone())
            .or_insert_with(|| AgentBpState::new(id))
    }

    /// Make `a` and `b` neighbors (bidirectional). No-op если duplicate.
    pub fn connect(&mut self, a: &str, b: &str) {
        for (x, y) in [(a, b), (b, a)] {
            let entry = self.topology.entry(x.to_string()).or_insert_with(Vec::new);
            if !entry.iter().any(|p| p == y) {
                entry.push(y.to_string());
            }
        }
    }

    /// Disconnect `a` and `b` (simulates partition / peer dropout).
    pub fn disconnect(&mut self, a: &str, b: &str) {
        for (x, y) in [(a, b), (b, a)] {
            if let Some(entry) = self.topology.get_mut(x) {
                entry.retain(|p| p != y);
            }
        }
    }

    /// Set flat trust weights во всей сети (используется fallback path
    /// если TIER 2.D OT отсутствует). Каждый agent видит каждого peer с
    /// весом `w`.
    pub fn set_flat_trust(&mut self, w: f32) {
        let agent_ids: Vec<String> = self.agents.keys().cloned().collect();
        for id in &agent_ids {
            if let Some(state) = self.agents.get_mut(id) {
                for peer in &agent_ids {
                    if peer != id {
                        state.set_trust(peer, w);
                    }
                }
            }
        }
    }

    /// One synchronous BP round across all agents. `local_posteriors`:
    /// freshly-computed posterior per agent (action-marginal). Returns
    /// per-agent result map.
    pub fn step_round(
        &mut self,
        local_posteriors: &HashMap<String, PeerPosterior>,
    ) -> HashMap<String, BpRoundResult> {
        self.round += 1;
        let mut results = HashMap::new();
        // Snapshot всех previous posteriors как messages (sync round —
        // every agent видит others' POSTERIOR BEFORE update; это equiv
        // to gossip-then-update pattern).
        let messages_pool: HashMap<String, PeerPosterior> = self
            .agents
            .iter()
            .filter_map(|(id, state)| {
                state
                    .current_posterior()
                    .or_else(|| local_posteriors.get(id))
                    .cloned()
                    .map(|p| (id.clone(), p))
            })
            .collect();
        // For each agent, gather messages from its topology neighbors.
        let agent_ids: Vec<String> = self.agents.keys().cloned().collect();
        for id in &agent_ids {
            let neighbors = self.topology.get(id).cloned().unwrap_or_default();
            let local = match local_posteriors.get(id) {
                Some(p) => p.clone(),
                None => continue,
            };
            let msgs: Vec<PeerPosterior> = neighbors
                .iter()
                .filter_map(|n| messages_pool.get(n).cloned())
                .collect();
            if let Some(state) = self.agents.get_mut(id) {
                let res = state.bp_step(&local, &msgs);
                results.insert(id.clone(), res);
            }
        }
        results
    }

    /// Have all agents converged?
    pub fn all_converged(&self) -> bool {
        !self.agents.is_empty() && self.agents.values().all(|s| s.is_converged())
    }
}

// ─── helpers ─────────────────────────────────────────────────────────────────

/// Local copy of FNV-1a-64 used after BP update (avoids cross-module pub).
fn fnv1a64_f32_local(data: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;
    for v in data {
        let bytes = v.to_le_bytes();
        for b in &bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(prime);
        }
    }
    h
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_action_posterior(id: &str, gen_: u64, efe: &[f32], t: f32) -> PeerPosterior {
        PeerPosterior::from_action_efe(id, gen_, 0, efe, t)
    }

    #[test]
    fn agent_bp_no_peers_returns_local() {
        let mut s = AgentBpState::new("a");
        let local = mk_action_posterior("a", 1, &[1.0, 2.0], 1.0);
        let res = s.bp_step(&local, &[]);
        assert!(res.updated_posterior.is_some());
        assert_eq!(res.effective_peers, 0);
        // First round — KL is 0 (no prior).
        assert_eq!(res.kl_to_previous, 0.0);
    }

    #[test]
    fn agent_bp_blends_with_peer() {
        let mut s = AgentBpState::new("a");
        s.set_trust("b", 1.0);
        s.damping = 0.5;
        // TV between one-hot opposites = 1.0; threshold > 1.0 disables guard.
        s.anomaly_tv_threshold = 1.5;
        // Local: prefers action 0. Peer: prefers action 1.
        let local = mk_action_posterior("a", 1, &[0.0, 100.0], 1.0); // p ~ [1, 0]
        let peer = mk_action_posterior("b", 1, &[100.0, 0.0], 1.0); // p ~ [0, 1]
        let res = s.bp_step(&local, &[peer]);
        let updated = res.updated_posterior.unwrap();
        // With α=0.5, expect approximately (0.5, 0.5).
        assert!(
            (updated.data[0] - 0.5).abs() < 0.05,
            "data[0]={} expected ~0.5; data={:?}; effective_peers={}",
            updated.data[0],
            updated.data,
            res.effective_peers
        );
        assert!((updated.data[1] - 0.5).abs() < 0.05);
        assert_eq!(res.effective_peers, 1);
    }

    #[test]
    fn agent_bp_rejects_byzantine_outlier() {
        // Setup: 2 actions так что softmax с extreme EFE даёт near-one-hot,
        // и TV(local, byzantine) близок к 1.0.
        let mut s = AgentBpState::new("a");
        s.set_trust("byzantine", 1.0);
        s.anomaly_tv_threshold = 0.5;
        // Local prefers action 0 strongly; byzantine prefers action 1 strongly.
        let local = mk_action_posterior("a", 1, &[0.0, 100.0], 1.0); // p ~ [1, 0]
        let byzantine = mk_action_posterior("byzantine", 1, &[100.0, 0.0], 1.0); // p ~ [0, 1]
        let res = s.bp_step(&local, &[byzantine]);
        assert_eq!(res.anomalies_rejected, 1);
        // Trust для byzantine должен decay.
        assert!(s.trust_for("byzantine") < 1.0);
    }

    #[test]
    fn agent_bp_partition_returns_local_unchanged() {
        let mut s = AgentBpState::new("a");
        s.set_trust("b", 1.0);
        let local = mk_action_posterior("a", 1, &[1.0, 2.0], 1.0);
        // No peer messages — partition.
        let res = s.bp_step(&local, &[]);
        let updated = res.updated_posterior.unwrap();
        for (a, b) in updated.data.iter().zip(local.data.iter()) {
            assert!((a - b).abs() < 1e-6, "partition altered local belief");
        }
    }

    #[test]
    fn network_3_agents_converges() {
        // Triangle topology, similar but not identical initial beliefs.
        let mut net = BeliefPropagationNetwork::new();
        for id in ["a", "b", "c"] {
            net.add_agent(id);
        }
        net.connect("a", "b");
        net.connect("b", "c");
        net.connect("a", "c");
        net.set_flat_trust(1.0);
        // Lower damping для faster convergence in test
        for s in net.agents.values_mut() {
            s.damping = 0.5;
            s.conv_epsilon = 1e-2;
            s.conv_window = 4;
            s.anomaly_tv_threshold = 0.99;
        }
        // Initial beliefs around action 0 with small perturbation.
        let efe_a = vec![0.0, 1.0, 2.0];
        let efe_b = vec![0.1, 1.1, 2.1];
        let efe_c = vec![0.2, 1.2, 2.2];
        for round in 0..32 {
            let mut locals = HashMap::new();
            locals.insert(
                "a".to_string(),
                mk_action_posterior("a", round, &efe_a, 1.0),
            );
            locals.insert(
                "b".to_string(),
                mk_action_posterior("b", round, &efe_b, 1.0),
            );
            locals.insert(
                "c".to_string(),
                mk_action_posterior("c", round, &efe_c, 1.0),
            );
            let _ = net.step_round(&locals);
        }
        assert!(net.all_converged(), "BP did not converge in 32 rounds");
    }

    #[test]
    fn network_dropout_preserves_remaining() {
        let mut net = BeliefPropagationNetwork::new();
        for id in ["a", "b", "c"] {
            net.add_agent(id);
        }
        net.connect("a", "b");
        net.connect("b", "c");
        net.set_flat_trust(0.8);
        // Disconnect b from c (b becomes leaf seen only от a).
        net.disconnect("b", "c");
        // c now isolated.
        assert!(net.topology["c"].is_empty());
        // a still sees b.
        assert!(net.topology["a"].contains(&"b".to_string()));
    }

    #[test]
    fn flat_trust_sets_all_pairs() {
        let mut net = BeliefPropagationNetwork::new();
        net.add_agent("a");
        net.add_agent("b");
        net.add_agent("c");
        net.set_flat_trust(0.7);
        for id in ["a", "b", "c"] {
            let s = net.agents.get(id).unwrap();
            for peer in ["a", "b", "c"] {
                if peer == id {
                    continue;
                }
                assert!((s.trust_for(peer) - 0.7).abs() < 1e-6);
            }
        }
    }
}
