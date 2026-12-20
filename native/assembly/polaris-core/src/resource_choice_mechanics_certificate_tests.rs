//! Source-only certificate specifications; no owner or lifecycle construction.
use super::*;

fn fixed(world: &InternalResourceV1, m: &Metabolism, action: Action) -> FixedRequest {
    FixedRequest { expected_revision: world.revision(), cycle: m.cycle, action }
}

#[test]
fn certificate_is_pure_and_validates_the_actual_binary_effects() {
    for (action, condition, expected_cost, expected_credit) in [
        (Action::Idle, TransferCondition::Blocked, 0, 0),
        (Action::Idle, TransferCondition::Available, 0, 0),
        (Action::RequestLocalAbsorption, TransferCondition::Blocked, 1, 0),
        (Action::RequestLocalAbsorption, TransferCondition::Available, 1, 10),
    ] {
        let mut m = Metabolism::new(100.0, 1500.0);
        m.cycle = 3;
        let mut world = InternalResourceV1::new(&m).unwrap();
        let before_world = world.checkpoint(&m);
        let before_m = serde_json::to_vec(&m).unwrap();
        let certificate = world.full_batch_certificate(&m, world.revision()).unwrap();
        assert_eq!(world.checkpoint(&m), before_world);
        assert_eq!(serde_json::to_vec(&m).unwrap(), before_m);
        assert_eq!(certificate.revision(), 0);
        assert_eq!(certificate.atp_ticks(), 100 * TICKS_PER_ENERGY);
        assert_eq!(certificate.capacity_ticks(), 1500 * TICKS_PER_ENERGY);
        let request = fixed(&world, &m, action);
        let actual = world.apply(&mut m, request, condition).unwrap();
        assert_eq!(actual.actual_cost_ticks, expected_cost * TICKS_PER_ENERGY);
        assert_eq!(actual.actual_received_ticks, expected_credit * TICKS_PER_ENERGY);
        assert_eq!(certificate.validate_receipt(&actual), Ok(()));
    }
}

#[test]
fn exact_full_credit_ending_at_capacity_is_admitted() {
    let mut m = Metabolism::new(91.0, 100.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    let certificate = world.full_batch_certificate(&m, 0).unwrap();
    let request = fixed(&world, &m, Action::RequestLocalAbsorption);
    let actual = world.apply(&mut m, request, TransferCondition::Available).unwrap();
    assert_eq!(actual.actual_received_ticks, 10 * TICKS_PER_ENERGY);
    assert_eq!(m.atp.to_bits(), m.atp_max.to_bits());
    assert_eq!(certificate.validate_receipt(&actual), Ok(()));
}

#[test]
fn certificate_rejects_every_individually_changed_receipt_field() {
    let mutations: [fn(&mut Receipt); 13] = [
        |r| r.cycle += 1,
        |r| r.revision_before += 1,
        |r| r.revision_after += 1,
        |r| r.action = match r.action {
            Action::Idle => Action::RequestLocalAbsorption,
            Action::RequestLocalAbsorption => Action::Idle,
        },
        |r| r.outcome = match r.outcome {
            Outcome::Idle => Outcome::Blocked,
            _ => Outcome::Idle,
        },
        |r| r.atp_before_bits ^= 1,
        |r| r.atp_after_bits ^= 1,
        |r| r.actual_cost_ticks += 1,
        |r| r.actual_received_ticks += 1,
        |r| r.reserve_before_ticks += 1,
        |r| r.reserve_after_ticks += 1,
        |r| r.dissipated_before_ticks += 1,
        |r| r.dissipated_after_ticks += 1,
    ];
    for (action, condition) in [
        (Action::Idle, TransferCondition::Available),
        (Action::RequestLocalAbsorption, TransferCondition::Blocked),
        (Action::RequestLocalAbsorption, TransferCondition::Available),
    ] {
        let mut m = Metabolism::new(100.0, 1500.0);
        let mut world = InternalResourceV1::new(&m).unwrap();
        let certificate = world.full_batch_certificate(&m, 0).unwrap();
        let request = fixed(&world, &m, action);
        let actual = world.apply(&mut m, request, condition).unwrap();
        for mutate in mutations {
            let mut altered = actual;
            mutate(&mut altered);
            assert_eq!(certificate.validate_receipt(&altered), Err(Error::PostconditionViolation));
        }
    }
}

#[test]
fn certificate_rejects_insufficient_cost_clipping_and_nonexact_credit() {
    for (atp, capacity) in [
        (0.5, 1500.0),
        (99.5, 100.0),
        (100.0, 100.0),
        // Enough nominal headroom, but the f32 full-credit endpoint rounds.
        (f32::from_bits(2.0_f32.to_bits() + 1), 1500.0),
    ] {
        let m = Metabolism::new(atp, capacity);
        let world = InternalResourceV1::new(&m).unwrap();
        assert!(matches!(world.full_batch_certificate(&m, 0), Err(Error::PreparationFailed)));
        assert_eq!(world.revision(), 0);
        assert_eq!(world.reserve_ticks(), INITIAL_RESERVE_TICKS);
        assert_eq!(world.dissipated_ticks(), 0);
        assert_eq!(m.atp.to_bits(), atp.to_bits());
    }
}

#[test]
fn certificate_rejects_genuine_depletion_and_partial_batch_residue() {
    let mut m = Metabolism::new(100.0, 1500.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    for revision in 0..2 {
        let certificate = world.full_batch_certificate(&m, revision).unwrap();
        let request = fixed(&world, &m, Action::RequestLocalAbsorption);
        let actual = world.apply(&mut m, request, TransferCondition::Available).unwrap();
        certificate.validate_receipt(&actual).unwrap();
        m.cycle += 1;
    }
    assert_eq!(world.reserve_ticks(), 0);
    assert!(matches!(world.full_batch_certificate(&m, 2), Err(Error::PreparationFailed)));

    let mut m = Metabolism::new(99.5, 100.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    let request = fixed(&world, &m, Action::RequestLocalAbsorption);
    let partial = world.apply(&mut m, request, TransferCondition::Available).unwrap();
    assert_eq!(partial.actual_received_ticks, 3 * TICKS_PER_ENERGY / 2);
    // Restore ample headroom through actual component mechanics. The world
    // still has 18.5 units, which is outside the declared whole-batch domain.
    m.drain(20.0);
    m.cycle += 1;
    assert!(world.reserve_ticks() > MAX_PORTION_TICKS);
    assert!(matches!(world.full_batch_certificate(&m, 1), Err(Error::PreparationFailed)));
}

#[test]
fn certificate_rejects_revision_cycle_and_poison_mismatches() {
    let mut m = Metabolism::new(100.0, 1500.0);
    m.cycle = 5;
    let mut world = InternalResourceV1::new(&m).unwrap();
    assert!(matches!(world.full_batch_certificate(&m, 1), Err(Error::RevisionMismatch)));
    m.cycle = 4;
    assert!(matches!(world.full_batch_certificate(&m, 0), Err(Error::CycleMismatch)));
    m.cycle = 5;
    let request = fixed(&world, &m, Action::Idle);
    world.apply(&mut m, request, TransferCondition::Available).unwrap();
    assert!(matches!(world.full_batch_certificate(&m, 1), Err(Error::DuplicateOrOlderCycle)));
    m.cycle += 1;
    assert!(world.full_batch_certificate(&m, 1).is_ok());
    // An explicit negative fixture, never model evidence or a live restore.
    world.poison = Some(PoisonRecord {
        stage: CommitStage::Balance,
        atp_before_bits: m.atp.to_bits(),
        expected_atp_bits: m.atp.to_bits(),
        observed_atp_bits: m.atp.to_bits(),
        reserve_before_ticks: world.reserve_ticks(),
        dissipated_before_ticks: world.dissipated_ticks(),
    });
    assert!(matches!(world.full_batch_certificate(&m, 1), Err(Error::Poisoned)));
}

#[test]
fn certificate_rejects_invalid_world_ledgers() {
    // These malformed worlds are rejection fixtures, not synthetic evidence.
    let mutations: [fn(&mut InternalResourceV1); 4] = [
        |world| world.reserve_ticks = INITIAL_RESERVE_TICKS + 1,
        |world| world.dissipated_ticks = 1,
        |world| world.dissipated_ticks = ATTEMPT_COST_TICKS,
        |world| world.reserve_ticks = MAX_PORTION_TICKS,
    ];
    let m = Metabolism::new(100.0, 1500.0);
    for mutate in mutations {
        let mut world = InternalResourceV1::new(&m).unwrap();
        mutate(&mut world);
        assert!(matches!(world.full_batch_certificate(&m, 0), Err(Error::InvalidLedger)));
    }
}

#[test]
fn certificate_rejects_a_genuine_receipt_from_changed_physical_state() {
    let mut m = Metabolism::new(100.0, 1500.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    let certificate = world.full_batch_certificate(&m, 0).unwrap();
    m.drain(1.0);
    let request = fixed(&world, &m, Action::RequestLocalAbsorption);
    let actual = world.apply(&mut m, request, TransferCondition::Available).unwrap();
    assert_eq!(certificate.validate_receipt(&actual), Err(Error::PostconditionViolation));
}
