//! SOURCE_ONLY / NOT_RUN. Pure component contracts; no Organism is constructed,
//! restored or advanced. Fixture actions are assigned, not organism decisions.
//! Successful mechanical receipts prove component arithmetic only, not custody.
use super::*;
use super::super::{ChannelKind, Choice, ExperienceChoiceReason, Pending, PolicyRng,
    TransferCondition, Outcome, InternalResourceV1, FixedRequest, TICKS_PER_ENERGY};

fn component(atp: f32, capacity: f32, cycle: usize) -> (Controller, Metabolism) {
    let mut m = Metabolism::new(atp, capacity);
    m.cycle = cycle;
    let world = InternalResourceV1::new(&m).unwrap();
    (Controller { owner_key: "component-fixture-no-owner".into(), activated_cycle: cycle,
        last_choice_cycle: cycle, rows: Vec::new(), rng: PolicyRng::new(73),
        pending: None, retired: false, world,
        #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None,
        #[cfg(feature = "aif-resource-beta-v1")] aif_profile_present: false,
        #[cfg(feature = "aif-resource-beta-v1")] aif_step: None }, m)
}
fn context(need: Need) -> Vec<f64> {
    let mut result = vec![0.0; FIELD_LEN];
    result.extend_from_slice(&need.coordinates());
    result
}
fn freeze(c: &mut Controller, m: &mut Metabolism, action: Action) -> Choice {
    assert!(c.pending.is_none());
    m.cycle += 1; // fixture metadata only, no physiology or native call
    let need = Need::observe(m).unwrap();
    let choice = Choice { channel: ChannelKind::InternalResourceChoiceV1,
        sequence: c.rows.len() as u64 + 1, cycle: m.cycle, action,
        reason: ExperienceChoiceReason::NoExperience, score: None, need };
    c.rows.reserve(1);
    c.pending = Some(Pending { choice: choice.clone(), context: context(need),
        draws: c.rng.next_choice().unwrap(), memory_revision: c.rows.len() as u64,
        atp_bits: m.atp.to_bits(), capacity_bits: m.atp_max.to_bits(),
        world_revision: c.world.revision(), reserve_before: c.world.reserve_ticks(),
        dissipated_before: c.world.dissipated_ticks(), observed: None });
    c.last_choice_cycle = m.cycle;
    choice
}
fn commit(c: &mut Controller, m: &mut Metabolism, action: Action, condition: TransferCondition) {
    let choice = freeze(c, m, action);
    c.apply_pending_mechanics(m, &choice, condition).unwrap();
}
fn ambient() -> Vec<f32> {
    let mut input = vec![0.0; 1024];
    for (i, value) in input[..32].iter_mut().enumerate() {
        *value = if i % 2 == 0 { 0.125 } else { -0.125 };
    }
    input[77] = -0.0;
    input[1023] = 7.5;
    input
}
fn bits(input: &[f32]) -> Vec<u32> { input.iter().map(|v| v.to_bits()).collect() }
fn encoded(metadata: ResourcePerceptMetadata, variant: PerceptInputVariant) -> Vec<f32> {
    let mut input = ambient();
    encode_values(&mut input, 1024, metadata, variant).unwrap();
    input
}
fn state_bytes(c: &Controller, m: &Metabolism) -> Vec<u8> {
    serde_json::to_vec(&c.checkpoint_component(m).unwrap()).unwrap()
}

#[cfg_attr(test, test)]
fn missing_observation_is_not_a_committed_idle() {
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    let missing = observe_component(&c, &m).unwrap();
    assert_eq!(missing.previous, None);
    commit(&mut c, &mut m, Action::Idle, TransferCondition::Blocked);
    let idle = observe_component(&c, &m).unwrap();
    let observed = idle.previous.unwrap();
    assert_eq!(observed.action(), Action::Idle);
    assert_eq!((observed.cost_ticks(), observed.received_ticks(), observed.net_ticks()), (0, 0, 0));
    assert_eq!(missing.need, idle.need);
    let a = encoded(missing, PerceptInputVariant::CoupledV1);
    let b = encoded(idle, PerceptInputVariant::CoupledV1);
    assert_eq!(bits(&a[..30]), bits(&b[..30]));
    assert_eq!(&a[30..32], &[0.0, -0.0]);
    assert_eq!(&b[30..32], &[0.125, -0.125]);
}

#[cfg_attr(test, test)]
fn need_coordinates_keep_the_existing_normalization_and_bounds() {
    for (atp, capacity) in [(512.0, 2048.0), (0.0, 2048.0),
        (2048.0, 2048.0), (0.0, 0.0), (1500.0, 1500.0)] {
        let (c, m) = component(atp, capacity, 0);
        let metadata = observe_component(&c, &m).unwrap();
        let input = encoded(metadata, PerceptInputVariant::CoupledV1);
        let old = metadata.need.coordinates();
        assert_eq!(input[18].to_bits(), ((old[0] * 0.125) as f32).to_bits());
        assert_eq!(input[20].to_bits(), ((old[1] * 0.125) as f32).to_bits());
        assert!(input[18..32].iter().all(|v| v.abs() <= 0.125));
        for pair in input[18..32].chunks_exact(2) {
            assert_eq!(pair[0].to_bits() ^ (1 << 31), pair[1].to_bits());
        }
    }
    let (c, m) = component(512.0, 2048.0, 0);
    let input = encoded(observe_component(&c, &m).unwrap(), PerceptInputVariant::CoupledV1);
    assert_eq!(&input[18..22], &[0.03125, -0.03125, 0.09375, -0.09375]);
}

#[cfg_attr(test, test)]
fn actual_received_cost_and_signed_net_use_exact_ticks_then_f32_readout() {
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut m, Action::RequestLocalAbsorption, TransferCondition::Available);
    let metadata = observe_component(&c, &m).unwrap();
    let observed = metadata.previous.unwrap();
    assert_eq!(observed.received_ticks(), 10 * TICKS_PER_ENERGY);
    assert_eq!(observed.cost_ticks(), TICKS_PER_ENERGY);
    assert_eq!(observed.net_ticks(), 9 * TICKS_PER_ENERGY as i64);
    assert_eq!(metadata.need.atp_ticks, 109 * TICKS_PER_ENERGY);
    let input = encoded(metadata, PerceptInputVariant::CoupledV1);
    assert_eq!(&input[22..32], &[0.125, -0.125, 0.125, -0.125,
        (0.9_f64 * 0.125) as f32, (-0.9_f64 * 0.125) as f32,
        0.125, -0.125, 0.125, -0.125]);
    commit(&mut c, &mut m, Action::RequestLocalAbsorption, TransferCondition::Blocked);
    let input = encoded(observe_component(&c, &m).unwrap(), PerceptInputVariant::CoupledV1);
    assert_eq!(&input[26..28], &[(-0.1_f64 * 0.125) as f32, (0.1_f64 * 0.125) as f32]);
}

#[cfg_attr(test, test)]
fn fractional_receipt_keeps_exact_metadata_without_claiming_lossless_input() {
    let (mut c, mut m) = component(1499.875, 1500.0, 0);
    commit(&mut c, &mut m, Action::RequestLocalAbsorption, TransferCondition::Available);
    let metadata = observe_component(&c, &m).unwrap();
    assert_eq!(metadata.previous.unwrap().received_ticks(), TICKS_PER_ENERGY + TICKS_PER_ENERGY / 8);
    assert_eq!(metadata.previous.unwrap().net_ticks(), (TICKS_PER_ENERGY / 8) as i64);
    let input = encoded(metadata, PerceptInputVariant::CoupledV1);
    assert_eq!(input[22].to_bits(), ((1.125_f64 / 10.0 * 0.125) as f32).to_bits());
    assert_eq!(input[26].to_bits(), ((0.125_f64 / 10.0 * 0.125) as f32).to_bits());
}

#[cfg_attr(test, test)]
fn blocked_and_exhausted_with_equal_observables_have_identical_input() {
    let (mut blocked, mut a) = component(118.0, 1500.0, 0);
    commit(&mut blocked, &mut a, Action::Idle, TransferCondition::Available);
    commit(&mut blocked, &mut a, Action::Idle, TransferCondition::Available);
    commit(&mut blocked, &mut a, Action::RequestLocalAbsorption, TransferCondition::Blocked);
    let (mut exhausted, mut b) = component(100.0, 1500.0, 0);
    for _ in 0..3 {
        commit(&mut exhausted, &mut b, Action::RequestLocalAbsorption, TransferCondition::Available);
    }
    assert_eq!(blocked.rows.last().unwrap().actual.outcome, Outcome::Blocked);
    assert_eq!(exhausted.rows.last().unwrap().actual.outcome, Outcome::ReserveExhausted);
    assert_ne!(blocked.world.reserve_ticks(), exhausted.world.reserve_ticks());
    let ma = observe_component(&blocked, &a).unwrap();
    let mb = observe_component(&exhausted, &b).unwrap();
    assert_eq!(ma.need, mb.need);
    assert_eq!(ma.previous, mb.previous);
    assert_eq!(bits(&encoded(ma, PerceptInputVariant::CoupledV1)),
        bits(&encoded(mb, PerceptInputVariant::CoupledV1)));
    let data = serde_json::to_value(ma.previous.unwrap()).unwrap();
    let mut keys: Vec<_> = data.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["action", "cost_ticks", "net_ticks", "received_ticks"]);
}

#[cfg_attr(test, test)]
fn original_ambient_exact_sham_and_unassigned_channels_are_preserved() {
    let (c, m) = component(100.0, 1500.0, 0);
    let metadata = observe_component(&c, &m).unwrap();
    let original = ambient();
    assert_eq!(bits(&original), bits(&encoded(metadata, PerceptInputVariant::AmbientBaseline)));
    let actual = encoded(metadata, PerceptInputVariant::CoupledV1);
    let sham = encoded(metadata, PerceptInputVariant::ExactCoupledShamV1);
    assert_eq!(bits(&actual), bits(&sham));
    assert_eq!(bits(&original[..18]), bits(&actual[..18]));
    assert_eq!(bits(&original[32..]), bits(&actual[32..]));
}

#[cfg_attr(test, test)]
fn counter_and_identity_metadata_never_become_features() {
    let (mut c, mut a) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut a, Action::Idle, TransferCondition::Available);
    let (mut d, mut b) = component(100.0, 1500.0, 50);
    d.owner_key = "another-component-label-not-an-owner".into();
    commit(&mut d, &mut b, Action::Idle, TransferCondition::Available);
    commit(&mut d, &mut b, Action::Idle, TransferCondition::Available);
    let ma = observe_component(&c, &a).unwrap();
    let mb = observe_component(&d, &b).unwrap();
    assert_ne!(ma.completed_cycle, mb.completed_cycle);
    assert_ne!(ma.committed_revision, mb.committed_revision);
    assert_eq!(ma.need, mb.need); assert_eq!(ma.previous, mb.previous);
    assert_eq!(bits(&encoded(ma, PerceptInputVariant::CoupledV1)),
        bits(&encoded(mb, PerceptInputVariant::CoupledV1)));
    // This private component seam does not validate an Organism/key binding.
    // The public getter always calls check_owner first; actual-owner qualification remains open.
}

#[cfg_attr(test, test)]
fn nonfinite_or_wrong_input_shape_is_refused_without_partial_writes() {
    let (c, m) = component(100.0, 1500.0, 0);
    let metadata = observe_component(&c, &m).unwrap();
    for variant in [PerceptInputVariant::AmbientBaseline, PerceptInputVariant::CoupledV1,
        PerceptInputVariant::ExactCoupledShamV1] {
        for index in [0, 18, 31, 1023] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut input = ambient(); input[index] = value;
                let before = bits(&input);
                assert_eq!(encode_values(&mut input, 1024, metadata, variant), Err(Error::NonFinite));
                assert_eq!(bits(&input), before);
            }
        }
        for len in [0, 31, 32, 1023, 1025] {
            let mut input = vec![0.125; len]; let before = bits(&input);
            assert_eq!(encode_values(&mut input, 1024, metadata, variant), Err(Error::Shape));
            assert_eq!(bits(&input), before);
        }
    }
}

#[cfg_attr(test, test)]
fn invalid_need_and_receipt_scalars_cannot_be_encoded() {
    let (c, m) = component(100.0, 1500.0, 0);
    let metadata = observe_component(&c, &m).unwrap();
    for variant in 0..8 {
        let mut bad = metadata;
        match variant {
            0 => bad.need.capacity_ticks = MAX_TICKS + 1,
            1 => bad.need.atp_ticks = bad.need.capacity_ticks + 1,
            2 => bad.need.deficit_ticks += 1,
            3 => bad.need.desired_net_ticks += 1,
            4 => bad.previous = Some(ObservedConsequence { action: Action::Idle,
                cost_ticks: 1, received_ticks: 0, net_ticks: -1 }),
            5 => bad.previous = Some(ObservedConsequence { action: Action::RequestLocalAbsorption,
                cost_ticks: ATTEMPT_COST_TICKS + 1, received_ticks: 0, net_ticks: -1 }),
            6 => bad.previous = Some(ObservedConsequence { action: Action::RequestLocalAbsorption,
                cost_ticks: ATTEMPT_COST_TICKS, received_ticks: MAX_PORTION_TICKS + 1,
                net_ticks: MAX_NET_TICKS }),
            7 => bad.previous = Some(ObservedConsequence { action: Action::RequestLocalAbsorption,
                cost_ticks: ATTEMPT_COST_TICKS, received_ticks: 0, net_ticks: 0 }),
            _ => unreachable!(),
        }
        let mut input = ambient(); let before = bits(&input);
        assert!(encode_values(&mut input, 1024, bad, PerceptInputVariant::CoupledV1).is_err());
        assert_eq!(bits(&input), before);
    }
}

#[cfg_attr(test, test)]
fn stale_cycle_energy_capacity_and_nonfinite_body_are_refused() {
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut m, Action::Idle, TransferCondition::Available);
    for variant in 0..7 {
        let mut bad = m.clone();
        match variant {
            0 => bad.cycle += 1,
            1 => bad.cycle -= 1,
            2 => bad.atp -= 1.0,
            3 => bad.atp_max += 1.0,
            4 => bad.atp = f32::NAN,
            5 => bad.atp_max = f32::INFINITY,
            6 => bad.atp = -0.0,
            _ => unreachable!(),
        }
        assert!(observe_component(&c, &bad).is_err(), "variant {variant}");
    }
    let (empty, mut initial) = component(100.0, 1500.0, 0);
    initial.cycle += 1;
    assert_eq!(observe_component(&empty, &initial), Err(Error::Cycle));
}

#[cfg_attr(test, test)]
fn pending_rejected_commit_and_retired_evidence_never_becomes_absence() {
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    let chosen = freeze(&mut c, &mut m, Action::RequestLocalAbsorption);
    assert_eq!(observe_component(&c, &m), Err(Error::Pending));
    let mut wrong = chosen.clone(); wrong.action = Action::Idle;
    assert_eq!(c.apply_pending_mechanics(&mut m, &wrong, TransferCondition::Available), Err(Error::Mismatch));
    let before = state_bytes(&c, &m);
    assert_eq!(observe_component(&c, &m), Err(Error::Pending));
    assert_eq!(state_bytes(&c, &m), before);
    assert!(c.rows.is_empty()); assert_eq!(m.atp, 100.0);
    // A real mechanical effect is still not a COMMITTED controller row. This
    // fixture deliberately stops before row admission, preserving pending evidence.
    let cycle = m.cycle;
    let actual = c.world.apply(&mut m, FixedRequest { cycle, expected_revision: 0,
        action: chosen.action }, TransferCondition::Available).unwrap();
    c.pending.as_mut().unwrap().observed = Some(actual);
    let before = state_bytes(&c, &m);
    assert_eq!(observe_component(&c, &m), Err(Error::Pending));
    assert_eq!(state_bytes(&c, &m), before);
    assert!(c.rows.is_empty()); assert_eq!(m.atp, 109.0);
    c.retire_after_harness_failure();
    let before = state_bytes(&c, &m);
    assert_eq!(observe_component(&c, &m), Err(Error::Retired));
    assert_eq!(state_bytes(&c, &m), before);
}

#[cfg_attr(test, test)]
fn malformed_last_committed_data_is_refused() {
    for variant in 0..12 {
        let (mut c, mut m) = component(100.0, 1500.0, 0);
        commit(&mut c, &mut m, Action::RequestLocalAbsorption, TransferCondition::Available);
        let last = c.rows.last_mut().unwrap();
        match variant {
            0 => last.actual.cycle += 1,
            1 => last.actual.revision_after += 1,
            2 => last.choice.sequence += 1,
            3 => last.actual.atp_after_bits = 110.0_f32.to_bits(),
            4 => last.actual.action = Action::Idle,
            5 => last.actual.actual_received_ticks += 1,
            6 => last.net.0 += 1,
            7 => last.actual.reserve_after_ticks += 1,
            8 => last.actual.dissipated_after_ticks += 1,
            9 => last.choice.need.deficit_ticks += 1,
            10 => last.context[0] = f64::NAN,
            11 => { last.context.pop(); },
            _ => unreachable!(),
        }
        assert!(observe_component(&c, &m).is_err(), "variant {variant}");
    }
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut m, Action::Idle, TransferCondition::Available);
    c.rows.clear(); // malformed fixture only: world revision can no longer match.
    assert_eq!(observe_component(&c, &m), Err(Error::Mismatch));
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut m, Action::Idle, TransferCondition::Available);
    c.rng.next_choice().unwrap(); // fixture-only RNG/revision corruption
    assert_eq!(observe_component(&c, &m), Err(Error::Rng));
}

#[cfg_attr(test, test)]
fn stale_normalized_field_context_and_wrong_need_are_refused() {
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut m, Action::RequestLocalAbsorption, TransferCondition::Available);
    let need = observe_component(&c, &m).unwrap().need;
    let current = context(need);
    assert_eq!(validate_current_context(&c, &current, need), Ok(()));
    let mut changed = current.clone(); changed[0] = 0.5;
    assert_eq!(validate_current_context(&c, &changed, need), Err(Error::Mismatch));
    let mut changed = current.clone(); changed[FIELD_LEN] += 0.01;
    assert!(validate_current_context(&c, &changed, need).is_err());
    let mut changed = current.clone(); changed[0] = f64::NAN;
    assert_eq!(validate_current_context(&c, &changed, need), Err(Error::NonFinite));
    assert!(validate_current_context(&c, &current[..FIELD_LEN], need).is_err());
}

#[cfg_attr(test, test)]
fn repeated_read_and_encode_preserve_body_history_rng_and_world() {
    let (mut c, mut m) = component(100.0, 1500.0, 0);
    commit(&mut c, &mut m, Action::RequestLocalAbsorption, TransferCondition::Blocked);
    let before = state_bytes(&c, &m);
    let metabolism_before = serde_json::to_vec(&m).unwrap();
    for variant in [PerceptInputVariant::CoupledV1, PerceptInputVariant::ExactCoupledShamV1,
        PerceptInputVariant::AmbientBaseline] {
        let metadata = observe_component(&c, &m).unwrap();
        validate_current_context(&c, &context(metadata.need), metadata.need).unwrap();
        encoded(metadata, variant);
    }
    assert_eq!(state_bytes(&c, &m), before);
    assert_eq!(serde_json::to_vec(&m).unwrap(), metabolism_before);
}
