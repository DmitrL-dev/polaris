//! Sprint #228 — Anokhin afferent synthesis in growth_planner.
//!
//! ## Why
//!
//! Sprint #213.3 growth_planner picks proposals via a rigid rule table
//! (low GPU util → batch, large attractor count → PQ-reside, ...). That
//! is mechanical, not biological. Real organisms decide via П.К. Анохин's
//! 1935 "theory of functional systems" — every decision is the weighted
//! integration of four afferent inputs:
//!
//!   1. dominant motivation        (which drive currently wins WTA)
//!   2. memory                     (past proposal outcomes, lineage diary)
//!   3. environmental information  (architect_voice, corpus, sensors)
//!   4. triggering stimulus        (current cycle / myelin / hunger / cortisol)
//!
//! These are integrated by an "action acceptor" and only fire a proposal
//! when the combined score crosses a decision threshold. Otherwise the
//! cycle is skipped.
//!
//! Sprint #213.3 tests must continue to pass unchanged — old `tick(...)`
//! is preserved. This file exercises the new `synthesize_proposal(...)`
//! path.

use polaris_core::growth_planner::{
    AfferentSynthesis, EfficiencySnapshot, EnvSignal, GrowthPlanner, PastProposalOutcome,
    TriggerSnapshot, AFFERENT_DECISION_THRESHOLD,
};
use polaris_core::hardware_inventory::{
    CpuInfo, DiskInfo, DiskThroughputClass, GpuInfo, HardwareInventory, NetworkInfo, RamInfo,
};
use polaris_core::hypothalamus::Drive;
use polaris_core::substrate_self_optimization::ProposalKind;

// ─── Helpers ────────────────────────────────────────────────────────────────

fn inv_with_gpu_8gb_ada() -> HardwareInventory {
    HardwareInventory {
        cpu: CpuInfo {
            model: "AMD Ryzen 7 5800X".into(),
            cores_physical: 8,
            threads_logical: 16,
            frequency_mhz: 3800,
            isa_features: vec!["avx2".into(), "fma".into(), "bmi2".into()],
        },
        gpu: Some(GpuInfo {
            model: "NVIDIA GeForce RTX 4060".into(),
            cuda_capability_major: 8,
            cuda_capability_minor: 9,
            vram_total_mb: 8192,
            vram_free_mb: 7000,
            driver_version: "551.86".into(),
            power_limit_watts: Some(115),
        }),
        ram: RamInfo {
            total_mb: 32 * 1024,
            available_mb: 24 * 1024,
            swap_total_mb: 0,
        },
        disk: DiskInfo {
            free_bytes_state_dir: 500 * 1024 * 1024 * 1024,
            throughput_class: DiskThroughputClass::Nvme,
        },
        network: NetworkInfo {
            interface_count: 3,
            localhost_only_invariant: true,
        },
        power: None,
        scan_timestamp_utc: 1_715_000_000,
        scan_cycle: 0,
    }
}

fn snap_low() -> EfficiencySnapshot {
    EfficiencySnapshot {
        aggregate_score_ema: 0.20,
        gpu_compute_efficiency: 0.15,
        vram_efficiency: 0.20,
        cpu_efficiency: 0.25,
        phase_a_core_mean_ns: 60_000_000,
        pq_codebook_trained: false,
        attractor_count: 800,
        current_d_model: 1024,
        multi_gpu_detected: false,
    }
}

fn full_afferent_above_threshold() -> AfferentSynthesis {
    AfferentSynthesis {
        dominant_motivation: Drive::Hunger,
        motivation_strength: 0.85,
        memory_priors: vec![
            PastProposalOutcome {
                cycle: 1_000,
                kind_label: "EnableBatchProcessing".into(),
                integrated: true,
                realised_gain: 0.40,
            },
            PastProposalOutcome {
                cycle: 2_000,
                kind_label: "TrainPqCodebook".into(),
                integrated: true,
                realised_gain: 0.30,
            },
        ],
        env_inputs: vec![EnvSignal {
            source: "architect_voice".into(),
            salience: 0.80,
            urging_action: true,
        }],
        trigger_state: TriggerSnapshot {
            cycle: 1_000_000,
            myelin_level: 0.20, // low → growth makes sense
            hunger: 0.85,
            cortisol: 0.20,
            drift: 0.50,
            plateau_detected: false,
            threat_detected: false,
        },
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

/// 1. Synthesis integrates all four inputs — motivation, memory, env,
///    trigger each contribute. We verify the four sub-scores are computed
///    in [0..1] and that the integrated decision sits above the threshold.
#[test]
fn synthesis_integrates_all_four_inputs() {
    let synth = full_afferent_above_threshold();
    let m = synth.motivation_strength.clamp(0.0, 1.0);
    let mem = synth.memory_score();
    let env = synth.env_score();
    let trig = synth.trigger_score();

    assert!(
        (0.0..=1.0).contains(&m),
        "motivation strength out of range: {m}"
    );
    assert!(
        (0.0..=1.0).contains(&mem),
        "memory score out of range: {mem}"
    );
    assert!((0.0..=1.0).contains(&env), "env score out of range: {env}");
    assert!(
        (0.0..=1.0).contains(&trig),
        "trigger score out of range: {trig}"
    );

    // All four inputs are non-trivial (the prepared input has signals in
    // each channel). None should be exactly zero or one — that would mean
    // the integration is collapsing to a degenerate single-input case.
    assert!(
        mem > 0.5,
        "positive memory priors should push mem > 0.5; got {mem}"
    );
    assert!(
        env > 0.5,
        "urging env signal should push env > 0.5; got {env}"
    );
    assert!(
        trig > 0.3,
        "hunger + drift should produce a meaningful trigger score; got {trig}"
    );

    // Anokhin weighted integration matches the documented weights.
    let integrated = m * 0.4 + mem * 0.2 + env * 0.2 + trig * 0.2;
    assert!(
        integrated >= AFFERENT_DECISION_THRESHOLD,
        "expected integrated score {integrated} above threshold \
         {AFFERENT_DECISION_THRESHOLD}"
    );
}

/// 2. Motivation alone — even at full strength — must not be sufficient
///    when the other three channels are empty/weak. Verifies the decision
///    threshold is honoured.
#[test]
fn motivation_alone_below_threshold_no_proposal() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut planner = GrowthPlanner::new();
    planner.proposals_dir = tmp.path().to_path_buf();
    planner.audit_interval = 0; // force gate to pass via author_kind_directly
    planner.rate_limit_cycles = 0;

    // 1.0 motivation × 0.4 = 0.40. memory=0.5 × 0.2 = 0.10. env=0.5 × 0.2
    // = 0.10. trigger=0.0 × 0.2 = 0.0. Total = 0.60 < 0.65.
    let synth = AfferentSynthesis {
        dominant_motivation: Drive::Hunger,
        motivation_strength: 1.0,
        memory_priors: Vec::new(),
        env_inputs: Vec::new(),
        trigger_state: TriggerSnapshot {
            cycle: 1_000_000,
            myelin_level: 0.5,
            hunger: 0.0,
            cortisol: 0.0,
            drift: 0.0,
            plateau_detected: false,
            threat_detected: false,
        },
    };

    let snap = snap_low();
    let inv = inv_with_gpu_8gb_ada();
    let p = planner.synthesize_proposal(&synth, &snap, &inv, true);
    assert!(
        p.is_none(),
        "motivation alone with neutral memory/env/trigger must \
         not breach the decision threshold"
    );
}

/// 3. With all four channels strong, a proposal IS authored. This is the
///    happy-path Anokhin integration — biologically coherent action.
#[test]
fn combined_inputs_above_threshold_makes_proposal() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut planner = GrowthPlanner::new();
    planner.proposals_dir = tmp.path().to_path_buf();
    planner.audit_interval = 0;
    planner.rate_limit_cycles = 0;

    let synth = full_afferent_above_threshold();
    let snap = snap_low();
    let inv = inv_with_gpu_8gb_ada();
    let p = planner.synthesize_proposal(&synth, &snap, &inv, true);
    assert!(
        p.is_some(),
        "Anokhin afferent integration with all four channels strong \
         must author a proposal"
    );
    assert_eq!(planner.total_authored, 1, "exactly one authoring expected");
}

/// 4. Hunger drive + low myelin + d_model < 2048 → IncreaseModelSize.
///    This validates the motivation × trigger mapping table.
#[test]
fn hunger_low_myelin_triggers_model_size_increase() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut planner = GrowthPlanner::new();
    planner.proposals_dir = tmp.path().to_path_buf();
    planner.audit_interval = 0;
    planner.rate_limit_cycles = 0;

    let synth = AfferentSynthesis {
        dominant_motivation: Drive::Hunger,
        motivation_strength: 0.90,
        memory_priors: vec![PastProposalOutcome {
            cycle: 1_000,
            kind_label: "EnableBatchProcessing".into(),
            integrated: true,
            realised_gain: 0.45,
        }],
        env_inputs: vec![EnvSignal {
            source: "architect_voice".into(),
            salience: 0.75,
            urging_action: true,
        }],
        trigger_state: TriggerSnapshot {
            cycle: 1_000_000,
            myelin_level: 0.15, // explicit: LOW → growth allowed
            hunger: 0.90,
            cortisol: 0.10,
            drift: 0.30,
            plateau_detected: false,
            threat_detected: false,
        },
    };

    let mut snap = snap_low();
    snap.current_d_model = 1024; // explicit: below 2048 cap
    let inv = inv_with_gpu_8gb_ada();
    let p = planner
        .synthesize_proposal(&synth, &snap, &inv, true)
        .expect("authored a proposal");
    assert!(
        matches!(p.kind, ProposalKind::IncreaseModelSize { .. }),
        "Hunger + low myelin + small d_model MUST select IncreaseModelSize, \
         got {:?}",
        p.kind
    );
}

/// 5. Curiosity drive + plateau detected → WriteCustomPtxKernel.
///    Substrate stuck on a competence plateau under curiosity drive looks
///    for new compute primitives to break out of it.
#[test]
fn curiosity_plateau_triggers_ptx_proposal() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut planner = GrowthPlanner::new();
    planner.proposals_dir = tmp.path().to_path_buf();
    planner.audit_interval = 0;
    planner.rate_limit_cycles = 0;

    let synth = AfferentSynthesis {
        dominant_motivation: Drive::Curiosity,
        motivation_strength: 0.85,
        memory_priors: vec![PastProposalOutcome {
            cycle: 1_000,
            kind_label: "EnableBatchProcessing".into(),
            integrated: true,
            realised_gain: 0.35,
        }],
        env_inputs: vec![EnvSignal {
            source: "corpus_density".into(),
            salience: 0.70,
            urging_action: true,
        }],
        trigger_state: TriggerSnapshot {
            cycle: 1_000_000,
            myelin_level: 0.60,
            hunger: 0.50,
            cortisol: 0.20,
            drift: 0.40,
            plateau_detected: true, // load-bearing
            threat_detected: false,
        },
    };

    let snap = snap_low();
    let inv = inv_with_gpu_8gb_ada();
    let p = planner
        .synthesize_proposal(&synth, &snap, &inv, true)
        .expect("authored a proposal");
    assert!(
        matches!(p.kind, ProposalKind::WriteCustomPtxKernel { .. }),
        "Curiosity + plateau MUST select WriteCustomPtxKernel, got {:?}",
        p.kind
    );
}

/// Bonus regression — confirm `AfferentSynthesis::default()` is constructible
/// (Sprint #228 backward-compat requirement: older states without a synthesis
/// field must default cleanly).
#[test]
fn afferent_synthesis_default_is_constructible() {
    let s = AfferentSynthesis::default();
    assert!(s.memory_priors.is_empty());
    assert!(s.env_inputs.is_empty());
    assert_eq!(s.motivation_strength, 0.0);
    // Default memory/env/trigger should produce sub-thresholds near neutral.
    let m = s.motivation_strength;
    let mem = s.memory_score();
    let env = s.env_score();
    let trig = s.trigger_score();
    let integrated = m * 0.4 + mem * 0.2 + env * 0.2 + trig * 0.2;
    assert!(
        integrated < AFFERENT_DECISION_THRESHOLD,
        "default AfferentSynthesis should never breach decision threshold \
         (got {integrated})"
    );
}
