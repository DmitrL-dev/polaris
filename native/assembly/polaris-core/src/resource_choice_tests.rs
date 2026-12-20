//! SOURCE_ONLY / NOT_RUN. Metabolism component fixtures only, never an Organism.
//! Private fixture assembly is not a production row-import or acquisition claim.
use super::*;

fn zero_field_context(need: Need) -> Vec<f64> {
    let mut values = vec![0.0; FIELD_LEN];
    values.extend_from_slice(&need.coordinates());
    values
}
fn component(atp: f32) -> (Controller, Metabolism) {
    let m = Metabolism::new(atp, 1500.0);
    let world = InternalResourceV1::new(&m).unwrap();
    (Controller { owner_key: "component-fixture-no-owner".into(), activated_cycle: m.cycle,
        last_choice_cycle: m.cycle, rows: Vec::new(), rng: PolicyRng::new(73),
        pending: None, retired: false, world,
        #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None,
        #[cfg(feature = "aif-resource-beta-v1")] aif_profile_present: false,
        #[cfg(feature = "aif-resource-beta-v1")] aif_step: None }, m)
}
fn freeze_component(c: &mut Controller, m: &Metabolism, action: Action) -> Choice {
    assert!(c.pending.is_none());
    let need = Need::observe(m).unwrap();
    let choice = Choice { channel: ChannelKind::InternalResourceChoiceV1, sequence: c.rows.len() as u64 + 1, cycle: m.cycle,
        action, reason: ExperienceChoiceReason::NoExperience, score: None, need };
    c.rows.reserve(1);
    c.pending = Some(Pending { choice: choice.clone(), context: zero_field_context(need),
        draws: c.rng.next_choice().unwrap(), memory_revision: c.rows.len() as u64,
        atp_bits: m.atp.to_bits(), capacity_bits: m.atp_max.to_bits(),
        world_revision: c.world.revision(), reserve_before: c.world.reserve_ticks(),
        dissipated_before: c.world.dissipated_ticks(), observed: None });
    choice
}
fn actual_component_row(atp: f32, action: Action, condition: TransferCondition) -> Row {
    let (mut c, mut m) = component(atp);
    let choice = freeze_component(&mut c, &m, action);
    c.apply_pending_mechanics(&mut m, &choice, condition).unwrap();
    c.rows.remove(0)
}
fn memory_draws() -> Draws { Draws { explore: u64::MAX, tie: 0, babble: 0 } }

#[cfg_attr(test, test)]
fn exactly_one_row_after_actual_and_never_for_duplicate_or_mismatched_choice() {
    let (mut c, mut m) = component(100.0);
    let choice = freeze_component(&mut c, &m, Action::RequestLocalAbsorption);
    assert!(c.rows.is_empty()); // selecting alone never creates experience.
    let mut wrong = choice.clone(); wrong.action = Action::Idle;
    assert_eq!(c.apply_pending_mechanics(&mut m, &wrong, TransferCondition::Available), Err(Error::Mismatch));
    assert_eq!(m.atp, 100.0); assert!(c.rows.is_empty()); assert_eq!(c.world.revision(), 0);
    let report = c.apply_pending_mechanics(&mut m, &choice, TransferCondition::Available).unwrap();
    assert_eq!(report.actual_net_ticks, 9 * TICKS_PER_ENERGY as i64);
    assert_eq!(report.channel, CHANNEL); assert_eq!(c.rows.len(), 1); assert_eq!(m.atp, 109.0);
    assert_eq!(c.rows[0].actual, report.actual);
    assert_eq!(c.apply_pending_mechanics(&mut m, &choice, TransferCondition::Available), Err(Error::NoPending));
    assert_eq!(m.atp, 109.0); assert_eq!(c.rows.len(), 1); assert_eq!(c.world.revision(), 1);
}

#[cfg_attr(test, test)]
fn blocked_actual_cost_is_negative_experience_without_resource_credit() {
    let (mut c, mut m) = component(100.0);
    let choice = freeze_component(&mut c, &m, Action::RequestLocalAbsorption);
    let report = c.apply_pending_mechanics(&mut m, &choice, TransferCondition::Blocked).unwrap();
    assert_eq!(m.atp, 99.0); assert_eq!(report.actual.outcome, Outcome::Blocked);
    assert_eq!(report.actual.actual_received_ticks, 0);
    assert_eq!(report.actual_net_ticks, -(TICKS_PER_ENERGY as i64));
    assert_eq!(report.actual.reserve_before_ticks, report.actual.reserve_after_ticks);
    assert_eq!(c.rows[0].net, NetEnergy(-(TICKS_PER_ENERGY as i64)));
}

#[cfg_attr(test, test)]
fn stale_world_or_changed_energy_cannot_commit_or_consume_more_draws() {
    let (mut c, mut m) = component(100.0);
    let choice = freeze_component(&mut c, &m, Action::Idle);
    let recipe = serde_json::to_vec(&c.rng.recipe()).unwrap();
    m.atp = 99.0; // synthetic component change, never a production repair.
    assert_eq!(c.apply_pending_mechanics(&mut m, &choice, TransferCondition::Blocked), Err(Error::Mismatch));
    assert!(c.rows.is_empty()); assert_eq!(c.world.revision(), 0);
    assert_eq!(serde_json::to_vec(&c.rng.recipe()).unwrap(), recipe);
    assert!(c.pending.is_some()); // no silent abort/reset of a frozen choice.
}

#[cfg_attr(test, test)]
fn unmatched_immediate_readback_and_fabricated_cost_are_rejected() {
    let (mut c, mut m) = component(100.0);
    let choice = freeze_component(&mut c, &m, Action::RequestLocalAbsorption);
    let cycle = m.cycle;
    let r = c.world.apply(&mut m, FixedRequest { cycle,
        expected_revision: 0, action: choice.action }, TransferCondition::Blocked).unwrap();
    let p = c.pending.as_ref().unwrap();
    let mut fake = r; fake.actual_received_ticks = TICKS_PER_ENERGY;
    assert_eq!(validate_actual(p, &fake, &m, &c.world), Err(Error::Mismatch));
    m.atp = 98.0;
    assert_eq!(validate_actual(p, &r, &m, &c.world), Err(Error::Mismatch));
    assert!(c.rows.is_empty());
}

#[cfg_attr(test, test)]
fn quantitative_need_changes_context_choice_even_with_same_saturated_goal() {
    // Both real component outcomes net zero. Their physical contexts differ.
    let rows = vec![actual_component_row(100.0, Action::Idle, TransferCondition::Available),
        actual_component_row(1500.0, Action::RequestLocalAbsorption, TransferCondition::Available)];
    assert_eq!(rows[0].net, rows[1].net);
    let low = Need::observe(&Metabolism::new(100.0, 1500.0)).unwrap();
    let high = Need::observe(&Metabolism::new(1490.0, 1500.0)).unwrap();
    assert_eq!(low.desired_net_ticks, high.desired_net_ticks);
    assert_ne!(low.coordinates(), high.coordinates());
    assert_eq!(select(&rows, &zero_field_context(low), low, memory_draws()).unwrap().0, Action::Idle);
    assert_eq!(select(&rows, &zero_field_context(high), high, memory_draws()).unwrap().0,
        Action::RequestLocalAbsorption);
}

#[cfg_attr(test, test)]
fn shortfall_goal_changes_score_with_identical_supplied_context() {
    let rows = vec![actual_component_row(100.0, Action::Idle, TransferCondition::Available),
        actual_component_row(100.0, Action::RequestLocalAbsorption, TransferCondition::Available)];
    let empty = Need::observe(&Metabolism::new(1500.0, 1500.0)).unwrap();
    let needy = Need::observe(&Metabolism::new(100.0, 1500.0)).unwrap();
    let held_context = zero_field_context(needy);
    // Pure query-only isolation: production always derives context and goal together.
    assert_eq!(select(&rows, &held_context, empty, memory_draws()).unwrap().0, Action::Idle);
    assert_eq!(select(&rows, &held_context, needy, memory_draws()).unwrap().0, Action::RequestLocalAbsorption);
}

#[cfg_attr(test, test)]
fn same_draw_memory_off_and_identical_sham_are_decision_controls_not_efficacy() {
    let rows = vec![actual_component_row(100.0, Action::Idle, TransferCondition::Available),
        actual_component_row(100.0, Action::RequestLocalAbsorption, TransferCondition::Available)];
    let need = rows[0].choice.need; let ctx = zero_field_context(need); let draws = memory_draws();
    let memory = select(&rows, &ctx, need, draws).unwrap();
    let off = select(&[], &ctx, need, draws).unwrap();
    assert_eq!(memory.0, Action::RequestLocalAbsorption);
    assert_eq!(off.0, Action::Idle); assert_eq!(off.1, ExperienceChoiceReason::NoExperience);
    let sham = select(&rows, &ctx, need, draws).unwrap();
    assert_eq!(sham, memory);
    // Same decisions do not establish useful adaptation; real D1/PA1 may fail.
}

#[cfg_attr(test, test)]
fn exploration_and_empty_memory_keep_existing_threshold_and_draw_meanings() {
    let rows = vec![actual_component_row(100.0, Action::Idle, TransferCondition::Available)];
    let need = rows[0].choice.need; let ctx = zero_field_context(need);
    let draws = Draws { explore: EXPERIENCE_EXPLORATION_THRESHOLD - 1, tie: 0, babble: 1 };
    assert_eq!(select(&rows, &ctx, need, draws).unwrap(),
        (Action::RequestLocalAbsorption, ExperienceChoiceReason::Exploration, None));
    assert_eq!(select(&[], &ctx, need, draws).unwrap(),
        (Action::RequestLocalAbsorption, ExperienceChoiceReason::NoExperience, None));
}

#[cfg_attr(test, test)]
fn checkpoint_contains_pending_memory_world_and_rng_without_defaults() {
    let (mut c, m) = component(100.0);
    freeze_component(&mut c, &m, Action::Idle);
    let data = serde_json::to_value(c.checkpoint_component(&m).unwrap()).unwrap();
    assert!(data["pending"].is_object()); assert!(data["world"].is_object());
    assert_eq!(data["rng"]["count"], 3); assert_eq!(data["rows"].as_array().unwrap().len(), 0);
    for field in ["rng", "rows", "pending", "world", "schema", "owner_key"] {
        let mut missing = data.clone(); missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<Checkpoint>(missing).is_err());
    }
    let mut missing_observed = data.clone();
    missing_observed["pending"]["data"].as_object_mut().unwrap().remove("observed");
    assert!(serde_json::from_value::<Checkpoint>(missing_observed).is_err());
}

#[cfg_attr(test, test)]
fn same_memory_and_replayed_draws_reproduce_next_query_choice() {
    let rows = vec![actual_component_row(100.0, Action::Idle, TransferCondition::Available),
        actual_component_row(100.0, Action::RequestLocalAbsorption, TransferCondition::Available)];
    let need = rows[0].choice.need; let context = zero_field_context(need);
    let mut live = PolicyRng::new(73);
    for _ in 0..7 { live.next_choice().unwrap(); }
    let bytes = serde_json::to_vec(&live.recipe()).unwrap();
    let recipe = serde_json::from_slice(&bytes).unwrap();
    let mut replayed = PolicyRng::replay(&recipe).unwrap();
    let a = live.next_choice().unwrap(); let b = replayed.next_choice().unwrap();
    assert_eq!(a, b);
    assert_eq!(select(&rows, &context, need, a).unwrap(), select(&rows, &context, need, b).unwrap());
    // Component RNG replay is not atomic whole-owner restoration.
}


// Component-only actual policy acquisition. Advancing fixture cycle metadata
// does not run physiology; no owner, key, field forward or private input exists.
fn freeze_policy_component(c: &mut Controller, m: &mut Metabolism) -> Choice {
    m.cycle += 1;
    let need = Need::observe(m).unwrap(); let context = zero_field_context(need);
    let draws = c.rng.next_choice().unwrap();
    let (action, reason, score) = select(&c.rows, &context, need, draws).unwrap();
    let choice = Choice { channel: ChannelKind::InternalResourceChoiceV1,
        sequence: c.rows.len() as u64 + 1, cycle: m.cycle, action, reason, score, need };
    c.rows.reserve(1);
    c.last_choice_cycle = m.cycle;
    c.pending = Some(Pending { choice: choice.clone(), context, draws,
        memory_revision: c.rows.len() as u64, atp_bits: m.atp.to_bits(), capacity_bits: m.atp_max.to_bits(),
        world_revision: c.world.revision(), reserve_before: c.world.reserve_ticks(),
        dissipated_before: c.world.dissipated_ticks(), observed: None });
    choice
}
fn acquired_component_history() -> (Controller, Metabolism) {
    let (mut c, mut m) = component(100.0);
    for condition in [TransferCondition::Available, TransferCondition::Blocked,
        TransferCondition::Available, TransferCondition::Available] {
        let choice = freeze_policy_component(&mut c, &mut m);
        c.apply_pending_mechanics(&mut m, &choice, condition).unwrap();
    }
    (c, m)
}
fn checkpoint_copy(c: &Controller, m: &Metabolism) -> Checkpoint {
    serde_json::from_slice(&serde_json::to_vec(&c.checkpoint_component(m).unwrap()).unwrap()).unwrap()
}

#[cfg_attr(test, test)]
fn validated_idle_restore_preserves_complete_history_world_rng_and_next_choice() {
    let (mut c, m) = acquired_component_history();
    let data = checkpoint_copy(&c, &m);
    let before = serde_json::to_vec(&data).unwrap();
    let mut restored = Controller::restore_component_data(&c.owner_key, &m, &data).unwrap();
    assert_eq!(serde_json::to_vec(&restored.checkpoint_component(&m).unwrap()).unwrap(), before);
    assert_eq!(serde_json::to_vec(&data).unwrap(), before); // borrowed evidence unchanged
    let need = Need::observe(&m).unwrap(); let context = zero_field_context(need);
    assert_eq!(restored.committed_count(), 4);
    assert!(restored.validate_harness_binding(0, 73, 4).is_ok());
    assert!(restored.validate_harness_binding(0, 74, 4).is_err());
    assert!(restored.validate_harness_binding(1, 73, 4).is_err());
    let live_draws = c.rng.next_choice().unwrap(); let resumed_draws = restored.rng.next_choice().unwrap();
    assert_eq!(live_draws, resumed_draws);
    assert_eq!(select(&c.rows, &context, need, live_draws).unwrap(),
        select(&restored.rows, &context, need, resumed_draws).unwrap());
    assert_eq!(c.world.checkpoint(&m), restored.world.checkpoint(&m));
}

#[cfg_attr(test, test)]
fn restore_refuses_pending_retired_and_changed_binding_without_erasing_evidence() {
    let (mut c, mut m) = acquired_component_history();
    freeze_policy_component(&mut c, &mut m);
    let mut data = checkpoint_copy(&c, &m);
    let before = serde_json::to_vec(&data).unwrap();
    assert!(matches!(Controller::restore_component_data(&c.owner_key, &m, &data), Err(Error::Pending)));
    assert_eq!(serde_json::to_vec(&data).unwrap(), before);
    data.retired = true;
    assert!(matches!(Controller::restore_component_data(&c.owner_key, &m, &data), Err(Error::Retired)));
    let (c, mut m) = acquired_component_history(); let data = checkpoint_copy(&c, &m);
    let mut advanced = m.clone(); advanced.cycle += 1;
    let diagnostic = c.checkpoint_component(&advanced).unwrap();
    assert!(Controller::restore_component_data(&c.owner_key, &advanced, &diagnostic).is_err());
    assert!(Controller::restore_component_data("different-owner", &m, &data).is_err());
    m.atp += 1.0; // component-only mismatch, never a production owner edit.
    assert!(Controller::restore_component_data(&c.owner_key, &m, &data).is_err());
    let (mut c, m) = acquired_component_history();
    let before = serde_json::to_value(c.checkpoint_component(&m).unwrap()).unwrap();
    c.retire_after_harness_failure();
    let after = serde_json::to_value(c.checkpoint_component(&m).unwrap()).unwrap();
    for field in ["rows", "rng", "pending", "world"] { assert_eq!(before[field], after[field]); }
    assert_eq!(after["retired"], true);
    c.retire_after_harness_failure();
    assert_eq!(after, serde_json::to_value(c.checkpoint_component(&m).unwrap()).unwrap());
}

#[cfg_attr(test, test)]
fn restore_rejects_context_need_outcome_sequence_rng_and_ledger_tampering() {
    let (c, m) = acquired_component_history();
    for variant in 0..14 {
        let mut data = checkpoint_copy(&c, &m);
        match variant {
            0 => data.rows[0].context.pop().map(|_| ()).unwrap(),
            1 => data.rows[0].context[0] = f64::NAN,
            2 => data.rows[0].context[0] = 2.0,
            3 => data.rows[0].context[FIELD_LEN] = -0.0,
            4 => data.rows[0].choice.need.deficit_ticks += 1,
            5 => data.rows[0].choice.sequence = 9,
            6 => data.rows[1].choice.cycle = data.rows[0].choice.cycle,
            7 => data.rows[0].actual.outcome = Outcome::ReserveExhausted,
            8 => data.rows[0].actual.actual_received_ticks += 1,
            9 => data.rows[0].net.0 += 1,
            10 => data.rows[0].draws.tie ^= 1,
            11 => data.rows[0].choice.score = Some(f64::NAN),
            12 => data.last_choice_cycle += 1,
            13 => data.world.reserve_ticks += 1,
            _ => unreachable!(),
        }
        assert!(Controller::restore_component_data(&c.owner_key, &m, &data).is_err(), "variant {variant}");
    }
    let mut value = serde_json::to_value(checkpoint_copy(&c, &m)).unwrap();
    value["rng"]["seed"] = serde_json::json!(74);
    let changed: Checkpoint = serde_json::from_value(value).unwrap();
    assert!(Controller::restore_component_data(&c.owner_key, &m, &changed).is_err());
}

#[cfg_attr(test, test)]
fn identical_sham_controls_are_read_only_and_reuse_frozen_draws() {
    let (mut c, mut m) = acquired_component_history();
    let choice = freeze_policy_component(&mut c, &mut m);
    let before = serde_json::to_vec(&c.checkpoint_component(&m).unwrap()).unwrap();
    let controls = decision_controls(&c.rows, c.pending.as_ref().unwrap()).unwrap();
    assert_eq!(controls.sham_action, choice.action);
    assert_eq!(controls.sham_reason, choice.reason);
    assert_eq!(controls.sham_score.map(f64::to_bits), choice.score.map(f64::to_bits));
    assert_eq!(controls.memory_off_action,
        if c.pending.as_ref().unwrap().draws.babble & 1 == 0 { Action::Idle }
        else { Action::RequestLocalAbsorption });
    assert_eq!(serde_json::to_vec(&c.checkpoint_component(&m).unwrap()).unwrap(), before);
}
