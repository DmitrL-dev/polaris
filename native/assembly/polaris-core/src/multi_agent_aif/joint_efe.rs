//! # Joint EFE — Multi-Agent Expected Free Energy
//!
//! Friston et al. "Active inference and agency" 2024-25: каждый агент
//! минимизирует **own** EFE. В multi-agent setting joint policy quality
//! captures expected joint surprise — но joint EFE экспоненциально expensive
//! (|A|^N policies). Поэтому используем **mean-field** factored joint EFE:
//!
//!   `JEFE_i(a_i) = EFE_local(a_i)  -  λ · coordination_bonus(a_i, q_peers)`
//!
//! где `q_peers` — collected peer marginal posteriors после BP, и
//! `coordination_bonus` rewards actions, которые **aligned** с peer
//! consensus (или explicitly **diverge** в context где specialization
//! preferred — это конфигурируется через `CoordinationPreference`).
//!
//! ## CoordinationPreference
//!
//! * `Conform` — bonus for actions that match peer modal action.
//!   Used in swarm-defense scenarios (substrate's `Phase3Attack`).
//! * `Diverge` — bonus for actions different from peers' modal action.
//!   Used in exploration / load-balancing scenarios.
//! * `Neutral` — no joint bonus (single-agent reduction). Used when
//!   substrate intentionally wants independent action selection.
//!
//! ## Additive prior
//!
//! Result is **additive** to substrate's existing EFE — joint EFE adjusts
//! local EFE; final policy is softmax(-(EFE_local + λ·bonus)). Substrate's
//! action selection logic в `active_imagination::active_planning` остаётся
//! intact — она увидит модифицированный EFE per branch.
//!
//! ## λ — joint coordination weight
//!
//! Tunable. Defaults from manifest:
//!   * λ = 0 → independent agent (baseline)
//!   * λ = 0.5 → moderate coordination
//!   * λ = 2.0 → strong consensus pressure
//!
//! Substrate's hypothalamus (eventually) драйвит λ через neuromodulator
//! state: высокий cortisol + active threat → λ↑ (conform для defense);
//! высокий dopamine + low cortisol → λ↓ (independent exploration).

use serde::{Deserialize, Serialize};

use super::peer_posterior::{PeerPosterior, PosteriorFormat};

/// Coordination stance: how does this agent want its action to relate to
/// peers' modal action.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordinationPreference {
    /// Reward alignment with peer consensus.
    Conform,
    /// Reward divergence from peer consensus.
    Diverge,
    /// No joint adjustment (independent agent fallback).
    Neutral,
}

impl Default for CoordinationPreference {
    fn default() -> Self {
        Self::Neutral
    }
}

/// Configuration for joint EFE estimation. Read-only после construction;
/// substrate's swarm coordinator может swap config per cycle если
/// hypothalamus signals shift.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct JointEfeConfig {
    /// Coordination weight λ ∈ [0, ∞). Default 0.5.
    pub coordination_weight: f32,
    /// Coordination stance.
    pub preference: CoordinationPreference,
    /// Minimum trust-weighted peer mass below which joint bonus is zeroed
    /// (partition guard — don't pretend to coordinate с одиноким peer-ом).
    pub min_peer_mass: f32,
}

impl Default for JointEfeConfig {
    fn default() -> Self {
        Self {
            coordination_weight: 0.5,
            preference: CoordinationPreference::Neutral,
            min_peer_mass: 0.1,
        }
    }
}

/// Per-action joint EFE breakdown. Returned by `compute_joint_efe`.
#[derive(Clone, Debug, PartialEq)]
pub struct JointEfeBreakdown {
    /// Original substrate-side EFE (lower = better).
    pub local_efe: Vec<f32>,
    /// Joint adjustment per action: positive = penalty (action drifts away
    /// from coordination goal). Will be subtracted from local for the
    /// final score: `joint = local - λ·bonus` — but here we store the
    /// raw bonus (positive = reward).
    pub coordination_bonus: Vec<f32>,
    /// Final per-action joint EFE: `local - λ·bonus`. **Lower = better.**
    pub joint_efe: Vec<f32>,
    /// Peer-mass weight actually used (sum of trust weights × valid posteriors).
    pub effective_peer_mass: f32,
}

/// Compute joint EFE per action. `local_efe` — substrate's per-action EFE
/// vector (e.g. from `ActiveImagination::active_planning` ImaginedBranch'es,
/// в порядке IntendedAction::all()). `peer_posteriors` — collected
/// posteriors после BP round. `peer_trust` — per-peer trust weight (parallel
/// vector того же длины; pass flat 1.0 если no OT). `cfg` — coordination
/// stance.
///
/// Returns breakdown с raw bonus, final joint EFE, и effective peer mass.
/// На partition / no peers / Neutral preference → bonus всё нулевое и
/// joint_efe == local_efe (graceful degrade).
pub fn compute_joint_efe(
    local_efe: &[f32],
    peer_posteriors: &[PeerPosterior],
    peer_trust: &[f32],
    cfg: &JointEfeConfig,
) -> Result<JointEfeBreakdown, String> {
    let n_actions = local_efe.len();
    if n_actions == 0 {
        return Err("empty local_efe".into());
    }
    if peer_posteriors.len() != peer_trust.len() {
        return Err(format!(
            "peer_posteriors ({}) and peer_trust ({}) length mismatch",
            peer_posteriors.len(),
            peer_trust.len()
        ));
    }

    // Compute weighted peer marginal q_peer(a)
    let mut q_peer = vec![0.0f32; n_actions];
    let mut total_w = 0.0f32;
    for (p, w) in peer_posteriors.iter().zip(peer_trust.iter()) {
        if p.format != PosteriorFormat::ActionMarginal {
            continue;
        }
        if p.data.len() != n_actions {
            continue;
        }
        if *w <= 0.0 {
            continue;
        }
        if p.validate().is_err() {
            continue;
        }
        for (i, v) in p.data.iter().enumerate() {
            q_peer[i] += *w * *v;
        }
        total_w += *w;
    }

    // Empty / partition / Neutral → no bonus.
    let bonus_active =
        total_w >= cfg.min_peer_mass && cfg.preference != CoordinationPreference::Neutral;

    let mut bonus = vec![0.0f32; n_actions];
    if bonus_active {
        // Normalize peer mixture.
        for v in q_peer.iter_mut() {
            *v /= total_w;
        }
        // Identify peer modal action.
        let peer_modal = q_peer
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);

        match cfg.preference {
            CoordinationPreference::Conform => {
                // Bonus = peer marginal probability of action `a`. Higher
                // = peers more confident в этом action; we reward matching.
                for a in 0..n_actions {
                    bonus[a] = q_peer[a];
                }
                // Optional extra spike for exact modal match — boosts
                // decisiveness когда peer consensus very tight.
                if q_peer[peer_modal] > 0.6 {
                    bonus[peer_modal] += 0.2 * q_peer[peer_modal];
                }
            }
            CoordinationPreference::Diverge => {
                // Bonus = 1 - peer marginal. Higher → fewer peers wanted this action.
                for a in 0..n_actions {
                    bonus[a] = 1.0 - q_peer[a];
                }
                // Extra penalty (negative bonus) для exact modal match — prevents
                // explicit conflict spike.
                bonus[peer_modal] -= 0.1;
            }
            CoordinationPreference::Neutral => unreachable!(),
        }
    }

    // Final joint EFE: local - λ·bonus
    let lambda = cfg.coordination_weight.max(0.0);
    let joint_efe: Vec<f32> = local_efe
        .iter()
        .zip(bonus.iter())
        .map(|(le, b)| le - lambda * b)
        .collect();

    Ok(JointEfeBreakdown {
        local_efe: local_efe.to_vec(),
        coordination_bonus: bonus,
        joint_efe,
        effective_peer_mass: total_w,
    })
}

/// Convenience: pick argmin joint EFE. Returns action index. На empty input
/// → 0. Используется substrate's swarm coordinator для final action choice
/// после joint EFE adjustment.
pub fn argmin_joint_efe(breakdown: &JointEfeBreakdown) -> usize {
    breakdown
        .joint_efe
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_posterior(id: &str, probs: Vec<f32>) -> PeerPosterior {
        let s: f32 = probs.iter().sum();
        let normed: Vec<f32> = probs.iter().map(|x| x / s).collect();
        let fp = {
            let mut h: u64 = 0xcbf29ce484222325;
            let prime: u64 = 0x100000001b3;
            for v in &normed {
                for b in &v.to_le_bytes() {
                    h ^= *b as u64;
                    h = h.wrapping_mul(prime);
                }
            }
            h
        };
        PeerPosterior {
            agent_id: id.to_string(),
            generation: 1,
            cycle: 0,
            format: PosteriorFormat::ActionMarginal,
            full_state_dim: normed.len(),
            summary_dim: normed.len(),
            data: normed,
            n_components: 0,
            format_version: crate::multi_agent_aif::peer_posterior::POSTERIOR_FORMAT_VERSION,
            fingerprint: fp,
        }
    }

    #[test]
    fn neutral_preference_returns_local() {
        let local = vec![1.0, 2.0, 3.0];
        let peer = mk_posterior("b", vec![1.0, 0.0, 0.0]);
        let cfg = JointEfeConfig::default(); // neutral
        let r = compute_joint_efe(&local, &[peer], &[1.0], &cfg).unwrap();
        assert_eq!(r.joint_efe, local);
        for b in r.coordination_bonus {
            assert_eq!(b, 0.0);
        }
    }

    #[test]
    fn conform_rewards_matching_action() {
        let local = vec![1.0, 1.0, 1.0]; // indifferent
        let peer = mk_posterior("b", vec![10.0, 0.0, 0.0]); // strong for action 0
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[peer], &[1.0], &cfg).unwrap();
        // Action 0 should have the LOWEST joint EFE.
        assert_eq!(argmin_joint_efe(&r), 0);
    }

    #[test]
    fn diverge_rewards_other_action() {
        let local = vec![1.0, 1.0, 1.0]; // indifferent
        let peer = mk_posterior("b", vec![10.0, 0.0, 0.0]); // strong for action 0
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Diverge,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[peer], &[1.0], &cfg).unwrap();
        // Action 0 should NOT be the argmin (peers want it; we want different).
        assert_ne!(argmin_joint_efe(&r), 0);
    }

    #[test]
    fn partition_no_peer_mass_no_bonus() {
        let local = vec![1.0, 2.0, 3.0];
        // No peers
        let cfg = JointEfeConfig {
            coordination_weight: 2.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[], &[], &cfg).unwrap();
        assert_eq!(r.joint_efe, local);
        assert_eq!(r.effective_peer_mass, 0.0);
    }

    #[test]
    fn low_trust_peer_zero_mass() {
        let local = vec![1.0, 1.0, 1.0];
        let peer = mk_posterior("b", vec![10.0, 0.0, 0.0]);
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.5,
        };
        // Trust = 0.1 — below min_peer_mass 0.5 → no bonus.
        let r = compute_joint_efe(&local, &[peer], &[0.1], &cfg).unwrap();
        for b in &r.coordination_bonus {
            assert_eq!(*b, 0.0);
        }
    }

    #[test]
    fn local_efe_unchanged_in_breakdown() {
        let local = vec![1.0, 2.0, 3.0];
        let peer = mk_posterior("b", vec![0.5, 0.3, 0.2]);
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[peer], &[1.0], &cfg).unwrap();
        assert_eq!(r.local_efe, local);
    }

    // R9-C / R11-C WARNING fix: joint_efe NaN guard regression tests.
    // peer_posterior.validate() catches NaN/Inf, but the joint_efe loop
    // relies on the `if p.validate().is_err() { continue }` early-skip
    // (line 145). Without these tests, a refactor that drops the validate
    // call would silently fold NaN into q_peer and propagate it through
    // softmax → all-NaN joint_efe → substrate's argmin returns garbage.

    #[test]
    fn drops_peer_posterior_with_nan() {
        let local = vec![1.0, 1.0, 1.0];
        // Build a NaN-poisoned posterior manually (mk_posterior would have
        // normalized away the NaN by division — we want raw NaN).
        let nan_peer = PeerPosterior {
            agent_id: "nan-attacker".into(),
            generation: 1,
            cycle: 0,
            format: PosteriorFormat::ActionMarginal,
            full_state_dim: 3,
            summary_dim: 3,
            data: vec![f32::NAN, 0.5, 0.5],
            n_components: 0,
            format_version: crate::multi_agent_aif::peer_posterior::POSTERIOR_FORMAT_VERSION,
            fingerprint: 0,
        };
        let good_peer = mk_posterior("good", vec![1.0, 0.0, 0.0]);
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[nan_peer, good_peer], &[1.0, 1.0], &cfg).unwrap();
        // Result must be entirely finite — NaN peer dropped via validate().
        for v in &r.joint_efe {
            assert!(
                v.is_finite(),
                "joint_efe must be finite when NaN peer present, got {:?}",
                v
            );
        }
        for v in &r.coordination_bonus {
            assert!(
                v.is_finite(),
                "coordination_bonus must be finite, got {:?}",
                v
            );
        }
    }

    #[test]
    fn drops_peer_posterior_with_inf() {
        let local = vec![1.0, 1.0, 1.0];
        let inf_peer = PeerPosterior {
            agent_id: "inf-attacker".into(),
            generation: 1,
            cycle: 0,
            format: PosteriorFormat::ActionMarginal,
            full_state_dim: 3,
            summary_dim: 3,
            data: vec![f32::INFINITY, 0.0, 0.0],
            n_components: 0,
            format_version: crate::multi_agent_aif::peer_posterior::POSTERIOR_FORMAT_VERSION,
            fingerprint: 0,
        };
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[inf_peer], &[1.0], &cfg).unwrap();
        // Inf-only peer dropped → no effective peer mass → no bonus → joint == local.
        assert_eq!(
            r.effective_peer_mass, 0.0,
            "Inf peer must be dropped, effective_peer_mass should be 0"
        );
        assert_eq!(
            r.joint_efe, local,
            "with no valid peers, joint_efe == local_efe"
        );
    }

    #[test]
    fn rejects_mismatched_trust_length() {
        let local = vec![1.0, 2.0];
        let peer = mk_posterior("b", vec![0.5, 0.5]);
        let cfg = JointEfeConfig::default();
        let err = compute_joint_efe(&local, &[peer], &[1.0, 1.0], &cfg);
        assert!(err.is_err());
    }

    #[test]
    fn multi_peer_aggregation_weighted() {
        let local = vec![1.0, 1.0, 1.0];
        // Peer 1 (low trust) prefers action 0
        let p1 = mk_posterior("b", vec![10.0, 0.0, 0.0]);
        // Peer 2 (high trust) prefers action 2
        let p2 = mk_posterior("c", vec![0.0, 0.0, 10.0]);
        let cfg = JointEfeConfig {
            coordination_weight: 1.0,
            preference: CoordinationPreference::Conform,
            min_peer_mass: 0.1,
        };
        let r = compute_joint_efe(&local, &[p1, p2], &[0.1, 0.9], &cfg).unwrap();
        // Trust-weighted modal action should be 2.
        assert_eq!(argmin_joint_efe(&r), 2);
    }
}
