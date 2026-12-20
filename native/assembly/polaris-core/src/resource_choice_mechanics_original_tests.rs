//! SOURCE ONLY: these tests have not been compiled or run.
//! All constructed state is a Metabolism component fixture; no owner or keys.

use super::*;

fn request(world: &InternalResourceV1, metabolism: &Metabolism, action: Action) -> FixedRequest {
    FixedRequest { expected_revision: world.revision(), cycle: metabolism.cycle, action }
}

fn energy(ticks: u64) -> f64 { ticks as f64 / 16_777_216.0 }

// Independently observe the real component, rather than calling production
// conversion/preparation helpers as an oracle. Values in these fixtures and
// totals are small dyadic rationals, so all f64 equalities here are exact.
fn check_receipt(before: f32, after: &Metabolism, world: &InternalResourceV1, receipt: Receipt) {
    assert_eq!(receipt.atp_before_bits, before.to_bits());
    assert_eq!(receipt.atp_after_bits, after.atp.to_bits());
    assert_eq!(receipt.reserve_after_ticks, world.reserve_ticks());
    assert_eq!(receipt.dissipated_after_ticks, world.dissipated_ticks());
    assert_eq!(receipt.reserve_before_ticks - receipt.reserve_after_ticks,
        receipt.actual_received_ticks);
    assert_eq!(receipt.dissipated_after_ticks - receipt.dissipated_before_ticks,
        receipt.actual_cost_ticks);
    assert_eq!(f64::from(after.atp) - f64::from(before),
        energy(receipt.actual_received_ticks) - energy(receipt.actual_cost_ticks));
    assert_eq!(f64::from(before) + energy(receipt.reserve_before_ticks)
        + energy(receipt.dissipated_before_ticks),
        f64::from(after.atp) + energy(receipt.reserve_after_ticks)
        + energy(receipt.dissipated_after_ticks));
    assert!(receipt.actual_received_ticks <= 10 * 16_777_216);
    assert!(world.reserve_ticks() <= 20 * 16_777_216);
    assert_eq!(world.poison(), None);
}

fn non_atp_state(m: &Metabolism) -> String {
    format!("{:?}|{:?}|{:?}",
        (m.atp_max.to_bits(), &m.state, &m.hormones, m.cycle),
        (m.sleep_threshold.to_bits(), m.wake_threshold.to_bits(),
         m.cognitive_time_ns, m.overhead_time_ns),
        (m.adenosine.to_bits(), m.last_deep_sleep_cycle,
         m.pred_err_baseline.to_bits(), m.pred_err_band.to_bits()))
}

#[cfg_attr(test, test)]
fn fixed_same_action_pays_same_actual_cost_in_available_and_blocked_worlds() {
    let fixed_action = Action::RequestLocalAbsorption;
    for (condition, expected_atp, expected_reserve, expected_outcome) in [
        (TransferCondition::Available, 109.0, 10.0, Outcome::Absorbed),
        (TransferCondition::Blocked, 99.0, 20.0, Outcome::Blocked),
    ] {
        let mut m = Metabolism::new(100.0, 1500.0);
        let mut world = InternalResourceV1::new(&m).unwrap();
        let fixed_request = request(&world, &m, fixed_action);
        let other_fields = non_atp_state(&m);
        let receipt = world.apply(&mut m, fixed_request, condition).unwrap();
        assert_eq!(m.atp, expected_atp);
        assert_eq!(energy(world.reserve_ticks()), expected_reserve);
        assert_eq!(energy(receipt.actual_cost_ticks), 1.0);
        assert_eq!(energy(world.dissipated_ticks()), 1.0);
        assert_eq!(receipt.outcome, expected_outcome);
        assert_eq!(non_atp_state(&m), other_fields);
        check_receipt(100.0, &m, &world, receipt);
    }
}

#[cfg_attr(test, test)]
fn idle_preserves_all_energy_and_physiology_in_both_conditions() {
    for condition in [TransferCondition::Available, TransferCondition::Blocked] {
        let mut m = Metabolism::new(1003.2001953125, 1500.0);
        m.cycle = 8;
        let before = m.atp;
        let other_fields = non_atp_state(&m);
        let mut world = InternalResourceV1::new(&m).unwrap();
        let fixed = request(&world, &m, Action::Idle);
        let receipt = world.apply(&mut m, fixed, condition).unwrap();
        assert_eq!(m.atp.to_bits(), before.to_bits());
        assert_eq!(non_atp_state(&m), other_fields);
        assert_eq!(receipt.outcome, Outcome::Idle);
        assert_eq!(receipt.actual_cost_ticks, 0);
        assert_eq!(receipt.actual_received_ticks, 0);
        assert_eq!(world.revision(), 1);
        check_receipt(before, &m, &world, receipt);
    }
}

#[cfg_attr(test, test)]
fn capacity_clipping_debits_only_actual_one_and_a_half_units() {
    let mut m = Metabolism::new(1499.5, 1500.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    let fixed = request(&world, &m, Action::RequestLocalAbsorption);
    let receipt = world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
    assert_eq!(m.atp, 1500.0);
    assert_eq!(energy(receipt.actual_received_ticks), 1.5);
    assert_eq!(energy(world.reserve_ticks()), 18.5);
    check_receipt(1499.5, &m, &world, receipt);
}

#[cfg_attr(test, test)]
fn f32_rounding_keeps_unreceived_fraction_in_reserve_and_can_leave_dust() {
    let initial = f32::from_bits(2.0_f32.to_bits() + 1);
    let mut m = Metabolism::new(initial, 1500.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    let fixed = request(&world, &m, Action::RequestLocalAbsorption);
    let first = world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
    assert_eq!(m.atp, 11.0);
    // The actual received amount is 10 - 2^-22, not nominal 10.
    assert_eq!(first.actual_received_ticks, 10 * 16_777_216 - 4);
    assert_eq!(world.reserve_ticks(), 10 * 16_777_216 + 4);
    check_receipt(initial, &m, &world, first);
    m.cycle += 1; // Test slot change only; no metabolic tick or warmup.
    let fixed = request(&world, &m, Action::RequestLocalAbsorption);
    let second = world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
    assert_eq!(m.atp, 20.0);
    assert_eq!(world.reserve_ticks(), 4);
    check_receipt(11.0, &m, &world, second);
    m.cycle += 1;
    let fixed = request(&world, &m, Action::RequestLocalAbsorption);
    let third = world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
    assert_eq!(m.atp, 19.0);
    assert_eq!(world.reserve_ticks(), 4);
    assert_eq!(third.outcome, Outcome::NoRepresentableCredit);
    assert_eq!(third.actual_received_ticks, 0);
    check_receipt(20.0, &m, &world, third);
}

#[cfg_attr(test, test)]
fn exhausted_reserve_still_charges_attempt_without_replenishment() {
    let mut m = Metabolism::new(1000.0, 1500.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    for (cycle, expected_atp, expected_reserve, expected_outcome) in [
        (0, 1009.0, 10.0, Outcome::Absorbed),
        (1, 1018.0, 0.0, Outcome::Absorbed),
        (2, 1017.0, 0.0, Outcome::ReserveExhausted),
    ] {
        m.cycle = cycle;
        let before = m.atp;
        let fixed = request(&world, &m, Action::RequestLocalAbsorption);
        let receipt = world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
        assert_eq!(m.atp, expected_atp);
        assert_eq!(energy(world.reserve_ticks()), expected_reserve);
        assert_eq!(receipt.outcome, expected_outcome);
        assert_eq!(energy(receipt.actual_cost_ticks), 1.0);
        check_receipt(before, &m, &world, receipt);
        assert_eq!(f64::from(m.atp) + energy(world.reserve_ticks())
            + energy(world.dissipated_ticks()), 1020.0);
    }
}

#[cfg_attr(test, test)]
fn insufficient_cost_never_partially_drains_or_credits_in_either_condition() {
    for initial in [0.0_f32, 0.5, f32::from_bits(1.0_f32.to_bits() - 1)] {
        for condition in [TransferCondition::Available, TransferCondition::Blocked] {
            let mut m = Metabolism::new(initial, 1500.0);
            let mut world = InternalResourceV1::new(&m).unwrap();
            let fixed = request(&world, &m, Action::RequestLocalAbsorption);
            let receipt = world.apply(&mut m, fixed, condition).unwrap();
            assert_eq!(m.atp.to_bits(), initial.to_bits());
            assert_eq!(receipt.outcome, Outcome::InsufficientCost);
            assert_eq!(receipt.actual_cost_ticks, 0);
            assert_eq!(receipt.actual_received_ticks, 0);
            check_receipt(initial, &m, &world, receipt);
        }
    }
}

#[cfg_attr(test, test)]
fn unsupported_numbers_are_refused_before_any_mutation() {
    let invalid = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, -0.0,
        4096.0, f32::from_bits(1), 1.0 / 33_554_432.0];
    for value in invalid {
        for (atp, max) in [(value, 1500.0), (0.0, value)] {
            let mut m = Metabolism::new(atp, max);
            assert!(matches!(InternalResourceV1::new(&m), Err(Error::UnsupportedAtp)));
            let valid = Metabolism::new(10.0, 1500.0);
            let mut world = InternalResourceV1::new(&valid).unwrap();
            let fixed = request(&world, &m, Action::RequestLocalAbsorption);
            let before_bits = m.atp.to_bits();
            let other_fields = non_atp_state(&m);
            assert_eq!(world.apply(&mut m, fixed, TransferCondition::Available),
                Err(Error::UnsupportedAtp));
            assert_eq!(m.atp.to_bits(), before_bits);
            assert_eq!(non_atp_state(&m), other_fields);
            assert_eq!((world.reserve_ticks(), world.dissipated_ticks(), world.revision()),
                (20 * 16_777_216, 0, 0));
        }
    }
    assert!(matches!(InternalResourceV1::new(&Metabolism::new(11.0, 10.0)),
        Err(Error::UnsupportedAtp)));
    assert_eq!(Action::try_from(2), Err(Error::InvalidAction));
}

#[cfg_attr(test, test)]
fn stale_revision_duplicate_and_wrong_cycle_cannot_mutate_energy() {
    let mut m = Metabolism::new(100.0, 1500.0);
    m.cycle = 8;
    let mut world = InternalResourceV1::new(&m).unwrap();
    let fixed = request(&world, &m, Action::Idle);
    let mut wrong_cycle = fixed;
    wrong_cycle.cycle = 9;
    assert_eq!(world.apply(&mut m, wrong_cycle, TransferCondition::Available),
        Err(Error::CycleMismatch));
    let mut wrong_revision = fixed;
    wrong_revision.expected_revision = 1;
    assert_eq!(world.apply(&mut m, wrong_revision, TransferCondition::Available),
        Err(Error::RevisionMismatch));
    world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
    assert_eq!(world.apply(&mut m, fixed, TransferCondition::Available),
        Err(Error::DuplicateOrOlderCycle));
    m.cycle = 9;
    let stale = FixedRequest { cycle: 9, ..fixed };
    assert_eq!(world.apply(&mut m, stale, TransferCondition::Available),
        Err(Error::RevisionMismatch));
    m.cycle = 7;
    let old = request(&world, &m, Action::RequestLocalAbsorption);
    assert_eq!(world.apply(&mut m, old, TransferCondition::Available),
        Err(Error::CycleMismatch));
    assert_eq!(m.atp, 100.0);
    assert_eq!((world.reserve_ticks(), world.dissipated_ticks(), world.revision()),
        (20 * 16_777_216, 0, 1));
}

#[cfg_attr(test, test)]
fn exponent_boundaries_preserve_observed_energy_without_requantizing() {
    for power in 0..=11 {
        let base = (1_u32 << power) as f32;
        for bits in [base.to_bits() - 1, base.to_bits(), base.to_bits() + 1] {
            let initial = f32::from_bits(bits);
            if initial > 2048.0 { continue; }
            let mut m = Metabolism::new(initial, 2048.0);
            let mut world = InternalResourceV1::new(&m).unwrap();
            assert_eq!(m.atp.to_bits(), bits);
            for cycle in 0..3 {
                m.cycle = cycle;
                let before = m.atp;
                let fixed = request(&world, &m, Action::RequestLocalAbsorption);
                let receipt = world.apply(&mut m, fixed, TransferCondition::Available).unwrap();
                check_receipt(before, &m, &world, receipt);
                assert_eq!(f64::from(m.atp) + energy(world.reserve_ticks())
                    + energy(world.dissipated_ticks()), f64::from(initial) + 20.0);
            }
        }
    }
}

#[cfg_attr(test, test)]
fn corrupt_ledger_and_overflows_are_rejected_before_mutation() {
    // Private-field fault fixtures; production exposes no setters/import path.
    for kind in 0..3 {
        let mut m = Metabolism::new(100.0, 1500.0);
        let mut world = InternalResourceV1::new(&m).unwrap();
        let expected = match kind {
            0 => { world.reserve_ticks = INITIAL_RESERVE_TICKS + 1; Error::InvalidLedger }
            1 => { world.revision = u64::MAX; Error::Overflow }
            _ => { world.dissipated_ticks = u64::MAX; Error::Overflow }
        };
        let initial = (world.reserve_ticks, world.dissipated_ticks, world.revision);
        let fixed = request(&world, &m, Action::RequestLocalAbsorption);
        assert_eq!(world.apply(&mut m, fixed, TransferCondition::Available), Err(expected));
        assert_eq!(m.atp, 100.0);
        assert_eq!((world.reserve_ticks, world.dissipated_ticks, world.revision), initial);
    }
}

#[cfg_attr(test, test)]
fn poison_records_observed_change_and_refuses_further_mechanics() {
    // Exercise the failure boundary directly. This is not a claim of injecting
    // a failure into the accepted deterministic drain/recharge implementations.
    let mut m = Metabolism::new(100.0, 1500.0);
    let mut world = InternalResourceV1::new(&m).unwrap();
    m.drain(2.0); // Simulated unexpected component effect, on this fixture only.
    assert_eq!(world.mark_poison(CommitStage::Drain, 100.0_f32.to_bits(), 99.0,
        m.atp, INITIAL_RESERVE_TICKS, 0), Error::PostconditionViolation);
    let record = world.poison().unwrap();
    assert_eq!(record.observed_atp_bits, 98.0_f32.to_bits());
    let fixed = request(&world, &m, Action::Idle);
    assert_eq!(world.apply(&mut m, fixed, TransferCondition::Available), Err(Error::Poisoned));
    assert_eq!(m.atp, 98.0);
    assert_eq!(world.poison(), Some(record));
}
