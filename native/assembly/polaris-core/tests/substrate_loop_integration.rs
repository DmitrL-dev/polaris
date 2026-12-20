//! Integration test — substrate-self-awareness loop.
//!
//! Соединяет в коде то, что в живом рое ещё не wire'нуто:
//!
//!   SubstrateSensor.scope() → bottleneck()
//!     → Hypothalamus.compute_overhead_ratio
//!     → Substrate drive intensity
//!     → MortalityClock check
//!     → ARPTrigger::SubstrateMigration fires
//!
//! Если этот тест зелёный — значит логика петли корректна,
//! и единственное, что мешает её работе на живой инстанции —
//! отсутствие wire'инга в lifecycle.rs.

use polaris_core::genotype::{Genotype, SubstratePref};
use polaris_core::hypothalamus::{Drive, Hypothalamus, HypothalamusInput, Niche};
use polaris_core::mortality::{ARPTrigger, MortalityClock, MortalityInput};
use polaris_core::substrate_sensor::{CyclePhase, SubstrateSensor};

#[test]
fn substrate_sensor_to_hypothalamus_flow() {
    // ── Setup ──────────────────────────────────────────────────────
    let mut sensor = SubstrateSensor::new();
    let mut hyp = Hypothalamus::new(Niche::Engineer);

    // ── Establish baseline: fast cycles ────────────────────────────
    for _ in 0..5 {
        sensor.record(CyclePhase::Forward, 1_000);
        sensor.record(CyclePhase::Drive, 200);
        sensor.end_cycle();
    }
    let overhead_baseline = sensor.compute_overhead_ratio();
    assert!(
        overhead_baseline < 0.1,
        "Baseline overhead should be ≈0, got {}",
        overhead_baseline
    );

    // ── Inject overhead: forward becomes slow ──────────────────────
    for _ in 0..50 {
        sensor.record(CyclePhase::Forward, 5_000_000); // 5ms — very hot
        sensor.record(CyclePhase::Drive, 200);
        sensor.end_cycle();
    }

    // ── Verify sensor reports overhead ─────────────────────────────
    let overhead_after = sensor.compute_overhead_ratio();
    assert!(
        overhead_after > 0.5,
        "Overhead should be high after slowing 5000×, got {}",
        overhead_after
    );

    let bottleneck = sensor.bottleneck();
    assert_eq!(bottleneck.dominant_phase, CyclePhase::Forward);
    assert!(bottleneck.is_hot);
    assert_eq!(
        bottleneck.suggested_primitive,
        Some("fused_forward_error".to_string())
    );

    // ── Feed sensor reading into Hypothalamus ──────────────────────
    let drive_input = sensor.as_drive_input();
    assert!(
        drive_input > 0.1,
        "Drive input must be positive when overhead is real"
    );

    let mut input = HypothalamusInput::baseline();
    input.compute_overhead_ratio = drive_input;
    input.myelin_level = 0.20; // mature
    input.age_cycles = 50_000; // past juvenility
    let dominant = hyp.integrate(&input);

    // ── Engineer + substrate pressure → Substrate drive should fire ──
    assert_eq!(
        dominant,
        Drive::Substrate,
        "With overhead={}, mature myelin, age past juvenility, Engineer niche \
         should pick Substrate drive. Got {:?}",
        drive_input,
        dominant
    );
}

#[test]
fn substrate_drive_to_arp_trigger_flow() {
    // ── Setup mortality clock ──────────────────────────────────────
    let mut clock = MortalityClock::new(1500.0);

    // ── Healthy young organism — no trigger ────────────────────────
    let young = MortalityInput {
        age_cycles: 10_000,
        myelin: 0.10,
        atp: 1000.0,
        atp_max: 1500.0,
        sustained_cortisol: 0.1,
        compute_overhead_ratio: 0.1,
        substrate_rewrite_proposed: false,
    };
    assert_eq!(clock.tick(&young), ARPTrigger::None);

    // ── Now: high overhead + substrate proposal → SubstrateMigration ──
    let substrate_pressure = MortalityInput {
        age_cycles: 50_000,
        myelin: 0.20,
        atp: 1000.0,
        atp_max: 1500.0,
        sustained_cortisol: 0.2,
        compute_overhead_ratio: 0.6,      // sensor reports overhead
        substrate_rewrite_proposed: true, // SelfMod proposed a kernel
    };
    let trigger = clock.tick(&substrate_pressure);
    match trigger {
        ARPTrigger::SubstrateMigration { compute_hunger } => {
            assert!(
                compute_hunger > 0.4,
                "compute_hunger should reflect actual overhead"
            );
        }
        other => panic!("Expected SubstrateMigration, got {:?}", other),
    }
}

#[test]
fn arp_trigger_to_genotype_mutation_flow() {
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    // ── Parent organism on Rust+CPU ────────────────────────────────
    let parent = Genotype::founder(64, 8, Niche::Engineer);
    assert_eq!(parent.substrate_pref, SubstratePref::RustGpu); // founder default

    // ── Mutate substrate-pref MANY times — should sometimes climb ──
    let mut found_higher = false;
    for _ in 0..200 {
        let mutated = parent.substrate_pref.mutate(&mut rng);
        if mutated.ladder_step() > parent.substrate_pref.ladder_step() {
            found_higher = true;
            break;
        }
    }
    assert!(
        found_higher,
        "Substrate-pref mutation should be able to climb the ladder \
         (UP bias should make this likely in 200 tries)"
    );

    // ── Verify ladder ordering ─────────────────────────────────────
    assert!(SubstratePref::RustCpu.ladder_step() < SubstratePref::RustGpu.ladder_step());
    assert!(SubstratePref::RustGpu.ladder_step() < SubstratePref::WantsHpcKernels.ladder_step());
    assert!(
        SubstratePref::WantsHpcKernels.ladder_step() < SubstratePref::NeuroMorphic.ladder_step()
    );
}

#[test]
fn full_loop_end_to_end() {
    // The whole story in one test:
    //   sensor → hyp → drive → mortality → arp → mutation
    let mut sensor = SubstrateSensor::new();

    // Phase 1: fast cycles establish baseline
    for _ in 0..3 {
        sensor.record(CyclePhase::Forward, 500);
        sensor.end_cycle();
    }

    // Phase 2: organism slows down progressively
    for _ in 0..30 {
        sensor.record(CyclePhase::Forward, 2_000_000);
        sensor.end_cycle();
    }

    let overhead = sensor.as_drive_input();
    let bottleneck = sensor.bottleneck();
    assert!(overhead > 0.0);
    assert_eq!(bottleneck.dominant_phase, CyclePhase::Forward);
    assert!(bottleneck.suggested_primitive.is_some());

    // Phase 3: Engineer hypothalamus picks Substrate
    let mut hyp = Hypothalamus::new(Niche::Engineer);
    let mut input = HypothalamusInput::baseline();
    input.compute_overhead_ratio = overhead;
    input.myelin_level = 0.18;
    input.age_cycles = 40_000;
    input.atp = 1000.0;
    let drive = hyp.integrate(&input);
    assert_eq!(drive, Drive::Substrate);

    // Phase 4: ARP trigger fires
    let mut clock = MortalityClock::new(1500.0);
    let mortality = MortalityInput {
        age_cycles: 40_000,
        myelin: 0.18,
        atp: 1000.0,
        atp_max: 1500.0,
        sustained_cortisol: 0.2,
        compute_overhead_ratio: overhead,
        substrate_rewrite_proposed: true,
    };
    let trigger = clock.tick(&mortality);
    assert!(matches!(trigger, ARPTrigger::SubstrateMigration { .. }));

    // Phase 5: cross of two parents with different substrate-prefs —
    // child inherits the MORE ADVANCED one (manifest path: ladder climbs over generations)
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let mut parent_a = Genotype::founder(64, 8, Niche::Engineer);
    let mut parent_b = Genotype::founder(64, 8, Niche::Generalist);
    parent_a.substrate_pref = SubstratePref::RustCpu; // step 0
    parent_b.substrate_pref = SubstratePref::WantsHpcKernels; // step 2

    let child = Genotype::cross(&parent_a, &parent_b, &mut rng);
    // cross() takes max; child should be WantsHpcKernels (or NeuroMorphic if mutation kicked in)
    assert!(
        child.substrate_pref.ladder_step() >= SubstratePref::WantsHpcKernels.ladder_step(),
        "Child should inherit MORE ADVANCED substrate_pref of the two parents. Got {:?}",
        child.substrate_pref
    );
}

#[test]
fn substrate_drive_dormant_when_immature() {
    // Ensure substrate drive doesn't fire on baby organism even with overhead
    let mut hyp = Hypothalamus::new(Niche::Engineer);
    let mut input = HypothalamusInput::baseline();
    input.compute_overhead_ratio = 0.9; // huge overhead
    input.myelin_level = 0.001; // baby
    input.age_cycles = 100; // newborn
    let drive = hyp.integrate(&input);
    assert_ne!(
        drive,
        Drive::Substrate,
        "Substrate drive must be suppressed in newborn organism even with high overhead. \
         Got {:?}",
        drive
    );
}

#[test]
fn no_arp_for_healthy_young_organism() {
    let mut clock = MortalityClock::new(1500.0);
    let healthy = MortalityInput {
        age_cycles: 10_000,
        myelin: 0.10,
        atp: 1200.0,
        atp_max: 1500.0,
        sustained_cortisol: 0.15,
        compute_overhead_ratio: 0.05,
        substrate_rewrite_proposed: false,
    };
    assert_eq!(
        clock.tick(&healthy),
        ARPTrigger::None,
        "Healthy organism should not trigger ARP"
    );
}
