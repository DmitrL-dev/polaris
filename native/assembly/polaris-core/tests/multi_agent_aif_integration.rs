//! # Multi-Agent AIF Integration Tests (TIER 3.D)
//!
//! End-to-end проверки BP swarm-а из 3 агентов с synthetic shared
//! environment. Tests:
//!
//!   1. `three_agent_swarm_converges` — BP сходится в connected triangle
//!      topology (поднимает ту же гипотезу из unit test, но на уровне
//!      integration tests где compile path = production).
//!   2. `coordination_beats_independent` — toy benchmark: 3-agent task
//!      где конформный consensus даёт лучше total team utility, чем
//!      independent action selection.
//!   3. `partition_tolerance` — disconnect одного агента; remaining two
//!      продолжают coordinate без crash.
//!   4. `byzantine_peer_decays` — malicious peer (always opposite belief)
//!      получает trust decay; eventual influence → near-zero.
//!   5. `swarm_aif_adapter_roundtrip_via_json` — wire serialization путь
//!      `serialize_posterior → deserialize_posterior` returns identical
//!      summary (бит-точно).

use polaris_core::multi_agent_aif::{
    argmin_joint_efe, compute_joint_efe, AgentBpState, BeliefPropagationNetwork,
    CoordinationPreference, FlatTrust, JointEfeConfig, PeerPosterior, SwarmAifAdapter,
};
use std::collections::HashMap;

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// Create an action-marginal posterior из per-action EFE с temp 1.0.
fn mk_post(id: &str, gen_: u64, efe: &[f32]) -> PeerPosterior {
    PeerPosterior::from_action_efe(id, gen_, gen_ as usize, efe, 1.0)
}

/// Simulate one BP round over a network using fixed initial EFE per agent.
/// Returns updated posterior per agent.
fn step_network_once(
    net: &mut BeliefPropagationNetwork,
    efe_per_agent: &HashMap<String, Vec<f32>>,
    gen_: u64,
) -> HashMap<String, PeerPosterior> {
    let locals: HashMap<String, PeerPosterior> = efe_per_agent
        .iter()
        .map(|(id, efe)| (id.clone(), mk_post(id, gen_, efe)))
        .collect();
    let results = net.step_round(&locals);
    results
        .into_iter()
        .filter_map(|(id, r)| r.updated_posterior.map(|p| (id, p)))
        .collect()
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[test]
fn three_agent_swarm_converges() {
    let mut net = BeliefPropagationNetwork::new();
    for id in ["alpha", "beta", "gamma"] {
        net.add_agent(id);
    }
    net.connect("alpha", "beta");
    net.connect("beta", "gamma");
    net.connect("alpha", "gamma");
    net.set_flat_trust(1.0);
    for s in net.agents.values_mut() {
        s.damping = 0.4;
        s.conv_epsilon = 5e-3;
        s.conv_window = 5;
        s.anomaly_tv_threshold = 0.99;
    }
    // All three agents slightly disagree on the same direction.
    let mut efe = HashMap::new();
    efe.insert("alpha".to_string(), vec![0.0, 1.0, 2.0]);
    efe.insert("beta".to_string(), vec![0.1, 1.0, 2.0]);
    efe.insert("gamma".to_string(), vec![0.2, 0.9, 2.1]);

    let mut last_updated: HashMap<String, PeerPosterior> = HashMap::new();
    for round in 0..40 {
        last_updated = step_network_once(&mut net, &efe, round as u64);
    }
    assert!(
        net.all_converged(),
        "BP did not converge in 40 rounds: \
         alpha kls={:?} beta kls={:?} gamma kls={:?}",
        net.agents["alpha"].recent_kls,
        net.agents["beta"].recent_kls,
        net.agents["gamma"].recent_kls
    );
    // All three should agree on action 0 (lowest local EFE для всех).
    for id in ["alpha", "beta", "gamma"] {
        let p = &last_updated[id];
        let argmax = p
            .data
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(
            argmax, 0,
            "agent {} did not converge to consensus action 0",
            id
        );
    }
}

#[test]
fn coordination_beats_independent() {
    // Toy: 3 agents, 3 actions. Reward = high if at least 2 agents pick same
    // action (team coordination bonus). Independent baseline = each picks
    // local-argmin EFE → tends to pick different actions if EFE noisy.
    //
    // Setup: 2 agents (a, b) strongly prefer action 0; 1 agent (c) slightly
    // prefers action 1. Independent → a, b → 0, c → 1 (fragmentation).
    // Coordinated с sufficient coordination_weight → c flips к 0 (consensus).

    let mut net = BeliefPropagationNetwork::new();
    for id in ["a", "b", "c"] {
        net.add_agent(id);
    }
    net.connect("a", "b");
    net.connect("b", "c");
    net.connect("a", "c");
    net.set_flat_trust(1.0);
    for s in net.agents.values_mut() {
        s.damping = 0.5;
        s.anomaly_tv_threshold = 1.5; // disable anomaly guard
    }

    // a and b strongly prefer action 0; c weakly prefers action 1.
    // Use moderate EFE separations so softmax не too peaked, чтобы тест
    // exercises real BP blending не corner one-hot.
    let efe_a = vec![0.0, 2.0, 4.0]; // strongly action 0
    let efe_b = vec![0.0, 2.0, 4.0]; // strongly action 0
    let efe_c = vec![0.5, 0.0, 1.0]; // weakly action 1

    // ── Independent: each picks local argmin.
    let team_actions_independent: Vec<usize> = vec![&efe_a, &efe_b, &efe_c]
        .iter()
        .map(|efe| {
            efe.iter()
                .enumerate()
                .min_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
                .unwrap()
                .0
        })
        .collect();
    // Verify diagnostic: independent team fragments (a=0, b=0, c=1).
    assert_eq!(team_actions_independent[0], 0);
    assert_eq!(team_actions_independent[1], 0);
    assert_eq!(team_actions_independent[2], 1);

    // ── Coordinated: run several BP rounds → consensus posterior; pick argmax.
    let mut efe_map = HashMap::new();
    efe_map.insert("a".to_string(), efe_a.clone());
    efe_map.insert("b".to_string(), efe_b.clone());
    efe_map.insert("c".to_string(), efe_c.clone());
    let mut final_posts = HashMap::new();
    for round in 0..30 {
        final_posts = step_network_once(&mut net, &efe_map, round as u64);
    }
    // After BP, apply joint EFE Conform per agent с large coordination weight
    // so peer pressure flips c's argmin.
    let jcfg = JointEfeConfig {
        coordination_weight: 2.0,
        preference: CoordinationPreference::Conform,
        min_peer_mass: 0.1,
    };
    let mut team_actions_coord: Vec<usize> = Vec::new();
    for id in ["a", "b", "c"] {
        let local_efe = efe_map[id].clone();
        let peer_posteriors: Vec<PeerPosterior> = ["a", "b", "c"]
            .iter()
            .filter(|p| **p != id)
            .filter_map(|p| final_posts.get(*p).cloned())
            .collect();
        let trusts: Vec<f32> = peer_posteriors.iter().map(|_| 1.0).collect();
        let r = compute_joint_efe(&local_efe, &peer_posteriors, &trusts, &jcfg).unwrap();
        team_actions_coord.push(argmin_joint_efe(&r));
    }
    // Coordinated team should be unanimous on action 0.
    let consensus = team_actions_coord[0];
    assert!(
        team_actions_coord.iter().all(|a| *a == consensus),
        "coordinated team should reach consensus; got {:?}",
        team_actions_coord
    );
    assert_eq!(
        consensus, 0,
        "consensus action should be 0 (majority preference)"
    );
}

#[test]
fn partition_tolerance() {
    let mut net = BeliefPropagationNetwork::new();
    for id in ["a", "b", "c"] {
        net.add_agent(id);
    }
    net.connect("a", "b");
    net.connect("b", "c");
    net.connect("a", "c");
    net.set_flat_trust(1.0);
    for s in net.agents.values_mut() {
        s.damping = 0.5;
        s.anomaly_tv_threshold = 0.99;
    }
    // Disconnect c — становится isolated peer.
    net.disconnect("a", "c");
    net.disconnect("b", "c");
    assert!(net.topology["c"].is_empty(), "c should be isolated");

    let mut efe = HashMap::new();
    efe.insert("a".to_string(), vec![0.0, 1.0]);
    efe.insert("b".to_string(), vec![0.0, 1.0]);
    efe.insert("c".to_string(), vec![1.0, 0.0]); // opposite preference

    let mut updated = HashMap::new();
    for round in 0..15 {
        updated = step_network_once(&mut net, &efe, round as u64);
    }
    // a and b converged to consensus (action 0).
    for id in ["a", "b"] {
        let p = &updated[id];
        assert!(p.data[0] > p.data[1], "{} should prefer action 0", id);
    }
    // c — isolated, stays close to local belief (action 1).
    let p_c = &updated["c"];
    assert!(
        p_c.data[1] > p_c.data[0],
        "isolated c should keep own preference"
    );
}

#[test]
fn byzantine_peer_decays() {
    let mut s = AgentBpState::new("honest");
    s.set_trust("byzantine", 1.0);
    s.anomaly_tv_threshold = 0.5;
    s.anomaly_decay = 0.5; // aggressive decay для теста
                           // 2D action space: honest strongly prefers action 0, byzantine prefers 1.
                           // After softmax с large EFE separation → posteriors close to [1,0] vs [0,1];
                           // TV distance ≈ 1.0 > 0.5 → anomaly flag fires.
    let local = mk_post("honest", 1, &[0.0, 100.0]); // p ~ [1, 0]
    let byzantine = mk_post("byzantine", 1, &[100.0, 0.0]); // p ~ [0, 1]

    for _ in 0..5 {
        let _ = s.bp_step(&local, &[byzantine.clone()]);
    }
    // Trust для byzantine должна decay close to zero.
    let final_trust = s.trust_for("byzantine");
    assert!(
        final_trust < 0.1,
        "byzantine trust should decay; got {}",
        final_trust
    );
    // Anomalies rejected counter ≥ 5.
    assert!(s.total_anomalies_rejected >= 5);
}

#[test]
fn swarm_aif_adapter_roundtrip_via_json() {
    let p = PeerPosterior::from_action_efe("alpha", 7, 12345, &[0.5, 1.5, 2.5], 1.0);
    let serialized = SwarmAifAdapter::serialize_posterior(&p).unwrap();
    let parsed = SwarmAifAdapter::deserialize_posterior(&serialized).unwrap();
    assert_eq!(parsed, p, "JSON roundtrip altered posterior");
}

#[test]
fn swarm_aif_adapter_apply_joint_efe_with_flat_trust() {
    let mut a = SwarmAifAdapter::new("local");
    a.joint_cfg = JointEfeConfig {
        coordination_weight: 1.0,
        preference: CoordinationPreference::Conform,
        min_peer_mass: 0.1,
    };
    // Two peers vote for action 0.
    let p1 = PeerPosterior::from_action_efe("peer1", 1, 0, &[0.0, 5.0], 1.0);
    let p2 = PeerPosterior::from_action_efe("peer2", 1, 0, &[0.0, 5.0], 1.0);
    a.ingest_peer_posterior(p1);
    a.ingest_peer_posterior(p2);
    let local_efe = vec![2.0, 1.0]; // local prefers action 1
    let trust = FlatTrust(1.0);
    let r = a.apply_joint_efe(&local_efe, &trust);
    // λ·bonus should be enough to flip local's preference to action 0.
    assert_eq!(argmin_joint_efe(&r), 0);
}

#[test]
fn swarm_aif_adapter_partition_safe_no_peers() {
    let mut a = SwarmAifAdapter::new("solitary");
    a.joint_cfg = JointEfeConfig {
        coordination_weight: 2.0,
        preference: CoordinationPreference::Conform,
        min_peer_mass: 0.1,
    };
    let local_efe = vec![1.0, 2.0, 3.0];
    let trust = FlatTrust(1.0);
    let r = a.apply_joint_efe(&local_efe, &trust);
    // No peers → no bonus → joint_efe == local.
    assert_eq!(r.joint_efe, local_efe);
}
