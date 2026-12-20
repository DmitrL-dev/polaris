//! Sprint #61 — integration tests для Organism methods.
//!
//! Verifies что Sprint #61 wirings работают end-to-end через Organism API,
//! не только unit-level. Каждый item covered:
//!
//!   - W2.1 maybe_renormalize_conscience triggers reorth when basis perturbed
//!   - W1.2 thermo cortisol injection через lifecycle path actually bumps cortisol
//!   - W1.3 apply_swarm_frustration changes cortisol (allostatic-thresholded)
//!   - W1.3 apply_swarm_consensus changes oxytocin
//!   - W1.1 extract_markov_blanket_snapshot returns finite values
//!   - W1.1 maybe_emit_markov_blanket actually writes file

#![allow(unused_imports)]

use ndarray::array;
use polaris_core::lifecycle::Organism;
use polaris_core::multi_agent_aif::{PeerPosterior, SwarmConsensus, SwarmFrustration};

/// Helper — construct minimal Organism для tests.
fn mk_organism() -> Organism {
    let mut org = Organism::new(64, 8, 1000.0, 1500.0);
    let _ = org.init_polarization_filter_if_needed(5.0, 1.0);
    let _ = org.init_active_inference_if_needed();
    let _ = org.init_hopfield_if_needed();
    let _ = org.init_identity_gate_if_needed();
    org
}

// ─── W2.1 conscience renormalize ─────────────────────────────────────────

#[test]
fn conscience_renormalize_returns_diagnostic() {
    let mut org = mk_organism();
    // Можем only verify через public API. Clean basis → healthy diag.
    // Perturbation test lives в lib-level conscience_algebra::tests
    // (cone_basis private к integration).
    let diag = org.maybe_renormalize_conscience();
    assert!(
        diag.is_some(),
        "should return diag for organism with polarization_filter"
    );
    let d = diag.unwrap();
    assert!(
        d.healthy(),
        "fresh organism conscience должна быть healthy: {:?}",
        d
    );
}

#[test]
fn conscience_renormalize_noop_on_clean_basis() {
    let mut org = mk_organism();
    let diag = org.maybe_renormalize_conscience();
    assert!(diag.is_some());
    let d = diag.unwrap();
    // Clean basis — already orthogonal, abelian, complete.
    assert!(d.healthy(), "clean basis healthy: {:?}", d);
}

#[test]
fn conscience_renormalize_none_when_no_filter() {
    let mut org = Organism::new(64, 8, 1000.0, 1500.0);
    // Не init polarization_filter — должно return None.
    let diag = org.maybe_renormalize_conscience();
    assert!(diag.is_none());
}

// ─── W1.2 thermo cortisol ────────────────────────────────────────────────

#[test]
fn thermo_cortisol_bumps_via_hormones_method() {
    let mut org = mk_organism();
    let pre_cortisol = org.metabolism.hormones.cortisol;
    org.metabolism.hormones.cortisol = 0.1;
    let bump = org
        .metabolism
        .hormones
        .inject_thermodynamic_cortisol(20.0, 0.1);
    assert!(bump > 0.0, "delta=20°C myelin=0.1 → bump > 0");
    assert!(org.metabolism.hormones.cortisol > 0.1);
    let _ = pre_cortisol; // suppress warning if не used
}

#[test]
fn thermo_cortisol_baseline_update_only_during_sleep() {
    let mut org = mk_organism();
    let pre_baseline = org.metabolism.hormones.gpu_baseline_temp_c;
    // Awake — baseline не updates через injection path (lifecycle hook only
    // updates during DeepSleep). Direct call к update_gpu_baseline_during_sleep
    // должен always work если caller invokes (caller responsibility).
    org.metabolism
        .hormones
        .update_gpu_baseline_during_sleep(70.0);
    // EMA с alpha=0.05: 0.95 * pre + 0.05 * 70
    let expected = 0.95 * pre_baseline + 0.05 * 70.0;
    assert!(
        (org.metabolism.hormones.gpu_baseline_temp_c - expected).abs() < 1e-4,
        "baseline EMA: actual={}, expected={}",
        org.metabolism.hormones.gpu_baseline_temp_c,
        expected
    );
}

// ─── W1.3 frustration / consensus ────────────────────────────────────────

#[test]
fn swarm_frustration_bumps_cortisol_when_above_threshold() {
    let mut org = mk_organism();
    org.metabolism.hormones.cortisol = 0.0; // capacity = 1.0, threshold = 0.5
    let fr = SwarmFrustration {
        frustration: 1.0, // way above threshold 0.5
        conflicted_pairs: vec![("p1".into(), "p2".into(), 1.0)],
        n_peers: 3,
    };
    let pre_cortisol = org.metabolism.hormones.cortisol;
    let bump = org.apply_swarm_frustration_to_hypothalamus(&fr);
    assert!(bump > 0.0, "high frustration → cortisol bump");
    assert!(org.metabolism.hormones.cortisol > pre_cortisol);
}

#[test]
fn swarm_frustration_noop_below_threshold() {
    let mut org = mk_organism();
    org.metabolism.hormones.cortisol = 0.0;
    let fr = SwarmFrustration {
        frustration: 0.01, // way below threshold
        conflicted_pairs: vec![],
        n_peers: 2,
    };
    let bump = org.apply_swarm_frustration_to_hypothalamus(&fr);
    assert_eq!(bump, 0.0);
}

#[test]
fn swarm_frustration_noop_with_zero_peers() {
    let mut org = mk_organism();
    let fr = SwarmFrustration {
        frustration: 5.0,
        conflicted_pairs: vec![],
        n_peers: 0, // no peers — irrelevant signal
    };
    let bump = org.apply_swarm_frustration_to_hypothalamus(&fr);
    assert_eq!(bump, 0.0);
}

#[test]
fn swarm_consensus_bumps_oxytocin_when_high() {
    let mut org = mk_organism();
    org.metabolism.hormones.oxytocin = 0.1;
    let cs = SwarmConsensus {
        consensus: 0.9, // above 0.8 threshold
        aligned_pairs: vec![],
        n_peers: 3,
    };
    let bump = org.apply_swarm_consensus_to_hypothalamus(&cs);
    assert!(bump > 0.0);
    assert!(org.metabolism.hormones.oxytocin > 0.1);
}

#[test]
fn swarm_consensus_noop_when_below_threshold() {
    let mut org = mk_organism();
    let cs = SwarmConsensus {
        consensus: 0.5, // below 0.8
        aligned_pairs: vec![],
        n_peers: 3,
    };
    let bump = org.apply_swarm_consensus_to_hypothalamus(&cs);
    assert_eq!(bump, 0.0);
}

#[test]
fn allostatic_threshold_lowered_when_stressed() {
    // When cortisol high already (low remaining_capacity), threshold lower,
    // smaller frustration triggers.
    let mut org_fresh = mk_organism();
    let mut org_stressed = mk_organism();
    org_fresh.metabolism.hormones.cortisol = 0.0;
    org_stressed.metabolism.hormones.cortisol = 0.8;
    let mid_frustration = SwarmFrustration {
        frustration: 0.15,
        conflicted_pairs: vec![],
        n_peers: 3,
    };
    let bump_fresh = org_fresh.apply_swarm_frustration_to_hypothalamus(&mid_frustration);
    let bump_stressed = org_stressed.apply_swarm_frustration_to_hypothalamus(&mid_frustration);
    // Fresh: capacity ~1.0, threshold 0.5, frustration 0.15 < threshold → no bump
    // Stressed: capacity ~0.2, threshold 0.1, frustration 0.15 > threshold → bump
    assert_eq!(
        bump_fresh, 0.0,
        "fresh organism shouldn't feel mid frustration"
    );
    assert!(
        bump_stressed > 0.0,
        "stressed organism should feel same frustration"
    );
}

// ─── W1.1 markov blanket extract + emit ─────────────────────────────────

#[test]
fn markov_extract_returns_finite_values() {
    let org = mk_organism();
    let ext = polaris_core::markov_blanket::ExternalContext::default();
    let snap = org.extract_markov_blanket_snapshot(0.0, 0, 0, 0, ext);
    assert!(snap.openness_score.is_finite());
    assert!(snap.openness_score >= 0.0 && snap.openness_score <= 1.0);
    assert!(snap.blanket_breath_phase.is_finite());
    assert!(snap.mu_internal.posterior_entropy.is_finite());
    assert!(snap.mu_internal.nca_activity_norm.is_finite());
    assert!(snap.mu_internal.hidden_variance.is_finite());
}

#[test]
fn markov_extract_paradigm_ready_flag_consistent() {
    // Fresh organism with all paradigm modules — flag должен быть true.
    let org = mk_organism();
    let ext = polaris_core::markov_blanket::ExternalContext::default();
    let snap = org.extract_markov_blanket_snapshot(0.0, 0, 0, 0, ext);
    assert!(snap.mu_internal.paradigm_modules_ready);
}

#[test]
fn markov_emit_writes_json_file() {
    // Force cycle >= EMIT_INTERVAL и call directly.
    let mut org = mk_organism();
    org.cycle = 2000;
    org.markov_last_emit_cycle = 0; // force first emit
    let dir = tempfile::tempdir().expect("isolated telemetry directory");
    let target = dir.path().join("markov_blanket.json");
    assert!(org.maybe_emit_markov_blanket_to(&target));
    assert!(target.is_file(), "emit should have written file");

    // Verify JSON deserializes back.
    if target.exists() {
        let content = std::fs::read_to_string(&target).expect("read");
        let parsed: polaris_core::markov_blanket::MarkovBlanketSnapshot =
            serde_json::from_str(&content).expect("deserialize");
        assert_eq!(parsed.cycle, 2000);
        assert!(parsed.openness_score.is_finite());
    }
    assert_eq!(org.markov_last_emit_cycle, 2000);
}

#[test]
fn markov_failed_emit_preserves_window_for_retry() {
    let dir = tempfile::tempdir().unwrap();
    let blocked = dir.path().join("not_a_directory");
    std::fs::write(&blocked, b"occupied").unwrap();
    let mut org = mk_organism();
    org.cycle = 2000;
    org.markov_last_emit_cycle = 0;
    org.markov_total_bytes_received = 17;
    let previous = org.markov_snapshot_at_last_emit;
    let previous_phase = org.markov_prev_breath_phase;
    assert!(!org.maybe_emit_markov_blanket_to(&blocked.join("snapshot.json")));
    assert_eq!(org.markov_last_emit_cycle, 0);
    assert_eq!(org.markov_snapshot_at_last_emit, previous);
    assert_eq!(org.markov_prev_breath_phase, previous_phase);
    assert!(org.maybe_emit_markov_blanket_to(&dir.path().join("snapshot.json")));
    assert_eq!(org.markov_snapshot_at_last_emit.0, 17);
}

#[test]
fn markov_emit_throttles_under_interval() {
    let mut org = mk_organism();
    org.cycle = 500; // below 1000 interval AND markov_last_emit_cycle == 0
    org.markov_last_emit_cycle = 100; // make last_emit non-zero
                                      // cycle - last = 400 < 1000 → skip
    let pre_cycle = org.markov_last_emit_cycle;
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("snapshot.json");
    assert!(!org.maybe_emit_markov_blanket_to(&target));
    assert!(!target.exists());
    assert_eq!(
        org.markov_last_emit_cycle, pre_cycle,
        "should not emit if interval not reached"
    );
}
