//! Genuine sequential controller/world receipts; no imported training rows.
//! Forced single-capability training is an intervention, not autonomous history.
use super::*;
use crate::active_inference::{ActiveInferenceLoop, resource::{CostBound,
    LocalCapabilities, PreparedResourceStep, StationaryContext, Support}};

fn component(atp: f32, capacity: f32, max_paid: u64, floor: u64)
    -> (Controller, Metabolism, ActiveInferenceLoop, StationaryContext) {
    let m = Metabolism::new(atp, capacity);
    let world = InternalResourceV1::new(&m).unwrap();
    let mut c = Controller { owner_key: "synthetic-component-only".into(),
        activated_cycle: m.cycle, last_choice_cycle: m.cycle, rows: Vec::new(),
        rng: PolicyRng::new(73), pending: None, retired: false, world,
        #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None,
        aif_profile_present: false, aif_step: None };
    let mut aif = ActiveInferenceLoop::new(8, 8, 4);
    let context = StationaryContext::component(1);
    c.prepare_aif_component(&mut aif, context.clone(), CostBound {
        max_paid_attempts: max_paid, minimum_post_attempt_atp_ticks: floor }).unwrap();
    (c, m, aif, context)
}
fn both() -> LocalCapabilities { LocalCapabilities { idle: true, absorption: true } }
fn forced_request() -> LocalCapabilities { LocalCapabilities { idle: false, absorption: true } }
fn committed(c: &mut Controller, m: &mut Metabolism, aif: &mut ActiveInferenceLoop,
    context: &StationaryContext, caps: LocalCapabilities, condition: TransferCondition) -> Report {
    m.cycle += 1; // component metadata only: no tick, forced ATP, age or lifecycle.
    let (choice, _) = c.choose_aif_component(m, aif, context.clone(), caps).unwrap();
    c.apply_aif_component(m, aif, &choice, condition).unwrap()
}

#[test]
fn sequential_real_effects_change_parameter_model_at_identical_current_query() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 1500.0, 64, TICKS_PER_ENERGY);
    let original_drive_posterior = aif.posterior.clone();
    let original_identity = aif.hard_prior.clone();
    for _ in 0..13 {
        let r = committed(&mut c, &mut m, &mut aif, &ctx, forced_request(), TransferCondition::Blocked);
        assert_eq!(r.actual_net_ticks, -(TICKS_PER_ENERGY as i64));
    }
    let genuine_prefix = aif.resource_factor.as_ref().unwrap().clone();
    // At the genuine prefix, compare eta=1 and eta=0 on one identical future
    // component boundary, without changing the world or consuming RNG draws.
    let mut query_m = Metabolism::new(m.atp, m.atp_max);
    query_m.cycle = m.cycle + 1;
    let prefix_query = PreparedResourceStep { context: ctx.clone(),
        certificate: c.world.full_batch_certificate(&query_m, c.world.revision()).unwrap().into() };
    let prefix_on = aif.decide_resource(&c.owner_key, c.world.revision(), &prefix_query, both(), 0, true).unwrap();
    let prefix_off = aif.decide_resource(&c.owner_key, c.world.revision(), &prefix_query, both(), 0, false).unwrap();
    assert_eq!(prefix_on.action, Action::RequestLocalAbsorption);
    assert_eq!(prefix_off.action, Action::Idle);
    assert_eq!(prefix_on.predicted_success, prefix_off.predicted_success);
    assert_eq!(prefix_on.extrinsic_request_minus_idle, prefix_off.extrinsic_request_minus_idle);
    assert_eq!(c.world.revision(), 13);
    committed(&mut c, &mut m, &mut aif, &ctx, forced_request(), TransferCondition::Available);
    for _ in 0..14 {
        committed(&mut c, &mut m, &mut aif, &ctx, forced_request(), TransferCondition::Blocked);
    }
    assert_eq!(m.atp, 82.0); // 100 - 28 attempts + 10 actual resource credit.
    assert_eq!(c.world.reserve_ticks(), 10 * TICKS_PER_ENERGY);
    assert_eq!(c.world.dissipated_ticks(), 28 * TICKS_PER_ENERGY);
    for (i, row) in c.rows.iter().enumerate() {
        assert_eq!(row.actual.revision_before, i as u64);
        assert_eq!(row.actual.revision_after, i as u64 + 1);
        if i != 0 {
            assert_eq!(row.actual.atp_before_bits, c.rows[i-1].actual.atp_after_bits);
            assert_eq!(row.actual.reserve_before_ticks, c.rows[i-1].actual.reserve_after_ticks);
        }
    }
    m.cycle += 1;
    let (choice, current) = c.choose_aif_component(&m, &mut aif, ctx, both()).unwrap();
    let step = c.aif_step.as_ref().unwrap();
    let tie = c.pending.as_ref().unwrap().draws.tie;
    let model = aif.resource_factor.as_ref().unwrap();
    let prior_model = model.previous_model_control(&genuine_prefix, &c.owner_key,
        c.world.revision(), step, both(), tie).unwrap();
    let sham = aif.decide_resource(&c.owner_key, c.world.revision(), step, both(), tie, true).unwrap();
    let eta_zero = aif.decide_resource(&c.owner_key, c.world.revision(), step, both(), tie, false).unwrap();
    assert_eq!(current, sham);
    assert_eq!(current.predicted_success, prior_model.predicted_success);
    assert_eq!(current.extrinsic_request_minus_idle, prior_model.extrinsic_request_minus_idle);
    assert!(prior_model.parameter_information_nats > current.parameter_information_nats);
    assert_eq!(prior_model.action, Action::RequestLocalAbsorption);
    assert_eq!(current.action, Action::Idle);
    assert_eq!(eta_zero.action, Action::Idle);
    assert_eq!(eta_zero.epistemic_coefficient, 0.0);
    assert_eq!(eta_zero.parameter_information_nats, current.parameter_information_nats);
    assert_eq!(current.support, Support::Observed { successes: 1, failures: 27 });
    assert!(current.extrinsic_request_minus_idle > 0.0);
    // Pure model controls do not perform alternative effects or add observations.
    assert_eq!(c.world.revision(), 28);
    assert_eq!(model.observation_count(), 28);
    assert_eq!(aif.posterior, original_drive_posterior);
    assert_eq!(aif.hard_prior, original_identity);
    let report = c.apply_aif_component(&mut m, &mut aif, &choice, TransferCondition::Available).unwrap();
    assert_eq!(report.actual.action, Action::Idle);
    assert_eq!(m.atp, 82.0);
    assert_eq!(aif.resource_factor.as_ref().unwrap().observation_count(), 29);
}

#[test]
fn actual_credit_and_feedback_are_exactly_once_without_reward_atp() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 1500.0, 4, TICKS_PER_ENERGY);
    let report = committed(&mut c, &mut m, &mut aif, &ctx, both(), TransferCondition::Available);
    assert_eq!(m.atp, 109.0);
    assert_eq!(report.channel, "aif_beta_resource_v1");
    assert_eq!(report.choice.reason, ExperienceChoiceReason::AifParameterPrior);
    assert_eq!(aif.resource_factor.as_ref().unwrap().observation_count(), 1);
    assert!(c.apply_aif_component(&mut m, &mut aif, &report.choice, TransferCondition::Available).is_err());
    assert_eq!(m.atp, 109.0);
    assert!(c.deliver_aif_commit(&mut aif, &report).is_err());
    assert!(c.retired);
    assert_eq!(c.rows.len(), 1);
    assert_eq!(aif.resource_factor.as_ref().unwrap().observation_count(), 1);
    assert_eq!(m.atp, 109.0);
}

#[test]
fn failed_post_effect_feedback_retains_real_row_and_retires_without_retry() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 1500.0, 4, TICKS_PER_ENERGY);
    m.cycle += 1;
    let (choice, _) = c.choose_aif_component(&m, &mut aif, ctx, both()).unwrap();
    // Exercise the exact split between the existing commit and new feedback.
    let report = c.apply_pending_mechanics(&mut m, &choice, TransferCondition::Available).unwrap();
    let mut missing_profile = ActiveInferenceLoop::new(8, 8, 4);
    assert_eq!(c.deliver_aif_commit(&mut missing_profile, &report), Err(Error::AifUnknown));
    assert!(c.retired && c.aif_step.is_some());
    assert_eq!(c.rows[0].actual, report.actual);
    assert_eq!(m.atp, 109.0);
    assert_eq!(aif.resource_factor.as_ref().unwrap().observation_count(), 0);
    assert_eq!(c.deliver_aif_commit(&mut aif, &report), Err(Error::Retired));
    assert_eq!(c.apply_aif_component(&mut m, &mut aif, &choice, TransferCondition::Available), Err(Error::Retired));
    assert_eq!(m.atp, 109.0);
}

#[test]
fn different_context_or_physiological_floor_refuses_without_draw_or_effect() {
    let (mut c, mut m, mut aif, ctx) = component(2.0, 1500.0, 4, 2*TICKS_PER_ENERGY);
    m.cycle += 1;
    assert!(c.choose_aif_component(&m, &mut aif, ctx, both()).is_err());
    assert_eq!(c.rng.draw_count(), 0);
    assert_eq!(m.atp, 2.0);
    let (mut c, mut m, mut aif, _) = component(100.0, 1500.0, 4, TICKS_PER_ENERGY);
    m.cycle += 1;
    assert!(c.choose_aif_component(&m, &mut aif, StationaryContext::component(2), both()).is_err());
    assert_eq!(c.rng.draw_count(), 0);
    assert_eq!(c.world.revision(), 0);
    assert!(c.pending.is_none());
}

#[test]
fn declared_paid_budget_stops_without_an_extra_attempt() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 1500.0, 1, TICKS_PER_ENERGY);
    committed(&mut c, &mut m, &mut aif, &ctx, forced_request(), TransferCondition::Blocked);
    m.cycle += 1;
    assert!(c.choose_aif_component(&m, &mut aif, ctx, both()).is_err());
    assert_eq!(m.atp, 99.0);
    assert_eq!(c.rng.draw_count(), 3);
    assert_eq!(c.world.revision(), 1);
}

#[test]
fn finite_twenty_unit_source_stops_after_two_full_successes() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 1500.0, 64, TICKS_PER_ENERGY);
    for _ in 0..2 {
        committed(&mut c, &mut m, &mut aif, &ctx, both(), TransferCondition::Available);
    }
    assert_eq!(m.atp, 118.0);
    assert_eq!(c.world.reserve_ticks(), 0);
    m.cycle += 1;
    assert!(c.choose_aif_component(&m, &mut aif, ctx, both()).is_err());
    assert_eq!(c.world.revision(), 2);
    assert_eq!(c.rng.draw_count(), 6);
}

#[test]
fn saturation_net_zero_and_rounding_partial_are_outside_binary_model() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 100.0, 4, TICKS_PER_ENERGY);
    m.cycle += 1;
    assert!(c.choose_aif_component(&m, &mut aif, ctx, both()).is_err());
    let actual = c.world.apply(&mut m, FixedRequest { expected_revision: 0,
        cycle: 1, action: Action::RequestLocalAbsorption }, TransferCondition::Available).unwrap();
    assert_eq!(actual.actual_cost_ticks, TICKS_PER_ENERGY);
    assert_eq!(actual.actual_received_ticks, TICKS_PER_ENERGY);
    assert_eq!(m.atp, 100.0); // consumes source/dissipation, despite zero net ATP.
    let atp = f32::from_bits(1024.0_f32.to_bits()-1);
    let (mut c, mut m, mut aif, ctx) = component(atp, 1500.0, 4, TICKS_PER_ENERGY);
    m.cycle += 1;
    assert!(c.choose_aif_component(&m, &mut aif, ctx, both()).is_err());
    assert_eq!(m.atp.to_bits(), atp.to_bits());
    assert_eq!(c.rng.draw_count(), 0);
}

#[test]
fn present_zero_row_profile_blocks_legacy_channel_export() {
    let (c, m, aif, _) = component(100.0, 1500.0, 4, TICKS_PER_ENERGY);
    assert_eq!(c.rows.len(), 0);
    assert_eq!(aif.resource_factor.as_ref().unwrap().observation_count(), 0);
    assert!(matches!(c.checkpoint_component(&m), Err(Error::IncompatibleCheckpoint)));
    assert_eq!(c.reject_present_aif(Some(&aif)), Err(Error::IncompatibleCheckpoint));
    let m = Metabolism::new(100.0, 1500.0);
    let mut empty = Controller { owner_key: "synthetic-component-only".into(),
        activated_cycle: 0, last_choice_cycle: 0, rows: Vec::new(),
        rng: PolicyRng::new(73), pending: None, retired: false,
        world: InternalResourceV1::new(&m).unwrap(), aif_profile_present: false, aif_step: None,
        #[cfg(feature = "native-repair-boundary-v1")] boundary_debits: None };
    assert!(!empty.aif_profile_present);
    assert_eq!(empty.reject_present_aif(Some(&aif)), Err(Error::IncompatibleCheckpoint));
    // Deserialized factor is inactive, but its presence still closes old export.
    let bytes = serde_json::to_vec(aif.resource_factor.as_ref().unwrap()).unwrap();
    let mut restored = ActiveInferenceLoop::new(8, 8, 4);
    restored.resource_factor = Some(serde_json::from_slice(&bytes).unwrap());
    assert_eq!(empty.reject_present_aif(Some(&restored)), Err(Error::IncompatibleCheckpoint));
    empty.aif_profile_present = true;
    assert!(empty.checkpoint_component(&m).is_err());
}

#[test]
fn foreign_model_prefix_is_not_admitted_as_memory_control() {
    let (mut c, mut m, mut aif, ctx) = component(100.0, 1500.0, 4, TICKS_PER_ENERGY);
    committed(&mut c, &mut m, &mut aif, &ctx, both(), TransferCondition::Blocked);
    let mut foreign_aif = ActiveInferenceLoop::new(8, 8, 4);
    foreign_aif.prepare_resource_profile("different-component".into(), 0, ctx.clone(),
        CostBound { max_paid_attempts: 4, minimum_post_attempt_atp_ticks: TICKS_PER_ENERGY }).unwrap();
    let foreign = foreign_aif.resource_factor.as_ref().unwrap();
    assert!(foreign.active());
    assert_eq!(foreign.observation_count(), 0);
    m.cycle += 1;
    let step = PreparedResourceStep { context: ctx,
        certificate: c.world.full_batch_certificate(&m, c.world.revision()).unwrap().into() };
    assert!(aif.resource_factor.as_ref().unwrap().previous_model_control(foreign,
        &c.owner_key, c.world.revision(), &step, both(), 0).is_err());
}
