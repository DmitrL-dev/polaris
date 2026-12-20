//! Narrow no-Organism CPU fixtures for the production timing seams.
//! Compile with rustc --test against the reviewed library; avoid Cargo's bin tests.
use ndarray::Array1;
use polaris_core::field_cognition::{FieldCognition, FieldPerceptSources};
use polaris_core::lifecycle::{
    field_cost_context, forward_field_percept, learn_field_percept, timed_forward_field_percept,
    timed_learn_field_percept,
};
use polaris_core::substrate_sensor::{elapsed_ns, CyclePhase, SubstrateSensor};
use rand::{RngCore, SeedableRng};
use std::collections::VecDeque;
use std::time::Instant;

fn fixture() -> FieldCognition {
    let mut field = FieldCognition::new(4, 4, 0.3);
    field.settle_steps = 2;
    field.input_gain = 0.0;
    field.nca.gpu_disabled = true;
    field.nca.unfold_rule_from_soul(&[11; 32]);
    field
}

fn bits<'a>(values: impl Iterator<Item = &'a f32>) -> Vec<u32> {
    values.map(|v| v.to_bits()).collect()
}

#[test]
fn actual_forward_and_learning_spans_recur_and_absent_learning_is_zero() {
    let mut field = fixture();
    let mut sensor = SubstrateSensor::new();
    let mut rng = rand::rngs::StdRng::seed_from_u64(29);
    let input = Array1::from_vec(vec![0.2, 0.4, 0.1, -0.2]);
    let mut battery = VecDeque::new();
    for cycle in 0..3 {
        let outer = Instant::now();
        let context = field_cost_context(4, Some(&field), 1);
        sensor.begin_cycle(context);
        let forward = timed_forward_field_percept(
            &mut sensor,
            4,
            &mut field,
            &input,
            None,
            FieldPerceptSources::default(),
            1,
            &mut rng,
        );
        if cycle != 1 {
            timed_learn_field_percept(
                &mut sensor,
                4,
                &mut field,
                forward.percept,
                &mut battery,
                0.01,
                1.0,
            )
            .unwrap();
        }
        // This deliberate tail lies outside all instrumented phases.
        let tail_start = Instant::now();
        while tail_start.elapsed().as_micros() < 20 {
            std::hint::spin_loop();
        }
        let wall = elapsed_ns(outer);
        sensor.end_cycle_with_wall(wall, field_cost_context(4, Some(&field), 1));
        let receipt = sensor.last_completed().unwrap();
        assert_eq!(receipt.phase_calls(CyclePhase::FieldForward), 1);
        assert!(receipt.phase_ns(CyclePhase::FieldForward) > 0);
        assert_eq!(
            receipt.phase_calls(CyclePhase::FieldLearning),
            u64::from(cycle != 1)
        );
        if cycle == 1 {
            assert_eq!(receipt.phase_ns(CyclePhase::FieldLearning), 0);
        } else {
            assert!(receipt.phase_ns(CyclePhase::FieldLearning) > 0);
        }
        assert_eq!(receipt.whole_wall_ns, Some(wall));
        assert!(elapsed_ns(outer) >= wall);
        assert!(receipt.uninstrumented_wall_ns.unwrap() >= 20_000);
        assert!(receipt.comparable);
    }
    assert_eq!(
        sensor
            .invocation_stats(CyclePhase::FieldForward)
            .unwrap()
            .n_samples,
        3
    );
    assert_eq!(
        sensor
            .invocation_stats(CyclePhase::FieldLearning)
            .unwrap()
            .n_samples,
        2
    );
}

#[test]
fn timing_preserves_field_output_state_learning_and_caller_rng() {
    let mut timed = fixture();
    let mut plain = timed.clone();
    let mut timed_rng = rand::rngs::StdRng::seed_from_u64(721);
    let mut plain_rng = timed_rng.clone();
    let mut timed_battery = VecDeque::new();
    let mut plain_battery = VecDeque::new();
    let mut sensor = SubstrateSensor::new();
    for cycle in 0..6 {
        let input = Array1::from_vec(vec![0.2 + cycle as f32 * 0.05, 0.4, -0.1, 0.3]);
        sensor.begin_cycle(field_cost_context(4, Some(&timed), 2));
        let instrumented = timed_forward_field_percept(
            &mut sensor,
            4,
            &mut timed,
            &input,
            None,
            FieldPerceptSources::default(),
            2,
            &mut timed_rng,
        );
        let control = forward_field_percept(
            &mut plain,
            &input,
            None,
            FieldPerceptSources::default(),
            2,
            &mut plain_rng,
        );
        assert_eq!(bits(instrumented.state.iter()), bits(control.state.iter()));
        assert_eq!(
            bits(instrumented.percept.seed().iter()),
            bits(control.percept.seed().iter())
        );
        let got = timed_learn_field_percept(
            &mut sensor,
            4,
            &mut timed,
            instrumented.percept,
            &mut timed_battery,
            0.01,
            1.0,
        )
        .unwrap();
        let expected =
            learn_field_percept(&mut plain, control.percept, &mut plain_battery, 0.01, 1.0)
                .unwrap();
        assert_eq!(got, expected);
        assert_eq!(bits(timed.nca.grid.iter()), bits(plain.nca.grid.iter()));
        assert_eq!(
            bits(timed.nca.perception_w.iter()),
            bits(plain.nca.perception_w.iter())
        );
        assert_eq!(
            bits(timed.nca.update_w.iter()),
            bits(plain.nca.update_w.iter())
        );
        assert_eq!(timed_rng.next_u64(), plain_rng.next_u64());
        sensor.end_cycle();
    }
}

#[test]
fn actual_temporary_text_gain_is_retained_as_mixed_and_abstains() {
    let mut field = fixture();
    let input = Array1::from_vec(vec![0.2, 0.4, 0.1, -0.2]);
    let text = Array1::from_vec(vec![0.4, -0.2, 0.3, 0.1]);
    let mut sensor = SubstrateSensor::new();
    let mut rng = rand::rngs::StdRng::seed_from_u64(13);
    sensor.begin_cycle(field_cost_context(4, Some(&field), 1));
    let before = field.input_gain.to_bits();
    let result = timed_forward_field_percept(
        &mut sensor,
        4,
        &mut field,
        &input,
        Some(&text),
        FieldPerceptSources::default(),
        1,
        &mut rng,
    );
    assert_eq!(field.input_gain.to_bits(), before);
    assert!(result.percept.config().effective_input_gain_bits != before);
    assert!(!sensor.slowdown_is_valid());
    sensor.end_cycle_with_wall(u64::MAX, field_cost_context(4, Some(&field), 1));
    assert!(sensor.last_completed().unwrap().mixed_configuration);
    let executed = sensor
        .last_completed()
        .unwrap()
        .field_forward_context
        .as_ref()
        .unwrap()
        .field
        .as_ref()
        .unwrap();
    assert!(executed.text_blended);
    assert_eq!(
        executed.input_gain_bits,
        result.percept.config().effective_input_gain_bits
    );
    assert!(!sensor.last_completed().unwrap().comparable);
    assert!(
        sensor
            .last_completed()
            .unwrap()
            .phase_ns(CyclePhase::FieldForward)
            > 0
    );
}

#[test]
fn context_uses_shapes_and_modes_but_not_learned_values() {
    let mut field = fixture();
    let initial = field_cost_context(4, Some(&field), 1);
    field.nca.grid.mapv_inplace(|x| x * 0.9);
    field.nca.perception_w.mapv_inplace(|x| x * 0.9);
    assert_eq!(initial, field_cost_context(4, Some(&field), 1));
    assert_ne!(initial, field_cost_context(5, Some(&field), 1));
    assert_ne!(initial, field_cost_context(4, Some(&field), 2));
    field.nca.standardize_meanonly = !field.nca.standardize_meanonly;
    assert_ne!(initial, field_cost_context(4, Some(&field), 1));
    assert_eq!(
        field_cost_context(4, Some(&field), 0),
        field_cost_context(4, Some(&field), 1)
    );
}

#[test]
fn both_actual_run_cycle_returns_close_after_result_and_normal_tail() {
    let source = include_str!("../src/lifecycle.rs");
    let run = source
        .split("pub fn run_cycle<F>")
        .nth(1)
        .unwrap()
        .split("fn hash_state")
        .next()
        .unwrap();
    assert_eq!(
        run.matches("let substrate_cycle_start = Instant::now()")
            .count(),
        1
    );
    assert_eq!(run.matches(".end_cycle_with_wall(").count(), 2);
    assert!(!run.contains("self.substrate_sensor.end_cycle();"));
    let early_close = run.find(".end_cycle_with_wall(").unwrap();
    let early_return = run.find("return result;").unwrap();
    assert!(early_close < early_return);
    assert!(run[..early_close]
        .rfind("let result = CycleResult")
        .is_some());
    let final_close = run.rfind(".end_cycle_with_wall(").unwrap();
    assert!(run.find("rc_lap!(\"thinking_tail\")").unwrap() < final_close);
    assert!(run.rfind("[RUNCYCLE-PROFILE]").unwrap() < final_close);
    assert!(run.rfind("let result = CycleResult").unwrap() < final_close);
    assert_eq!(run.matches("timed_forward_field_percept(").count(), 1);
    assert_eq!(run.matches("timed_learn_field_percept(").count(), 1);
}

#[test]
fn birth_growth_and_rejected_learning_do_not_admit_a_false_baseline() {
    let mut field = fixture();
    let input = Array1::from_vec(vec![0.2, 0.4, 0.1, -0.2]);
    let mut sensor = SubstrateSensor::new();
    let mut rng = rand::rngs::StdRng::seed_from_u64(97);
    sensor.begin_cycle(field_cost_context(4, None, 1));
    let forward = timed_forward_field_percept(
        &mut sensor,
        4,
        &mut field,
        &input,
        None,
        FieldPerceptSources::default(),
        1,
        &mut rng,
    );
    sensor.end_cycle_with_wall(u64::MAX, field_cost_context(4, Some(&field), 1));
    assert!(sensor.last_completed().unwrap().mixed_configuration);
    assert!(!sensor.last_completed().unwrap().comparable);
    sensor.begin_cycle(field_cost_context(4, Some(&field), 1));
    let mut larger = FieldCognition::new(5, 4, 0.3);
    let mut battery = VecDeque::new();
    let result = timed_learn_field_percept(
        &mut sensor,
        4,
        &mut larger,
        forward.percept,
        &mut battery,
        0.01,
        1.0,
    );
    assert!(result.is_err());
    assert!(battery.is_empty());
    sensor.end_cycle_with_wall(u64::MAX, field_cost_context(4, Some(&larger), 1));
    assert!(sensor.last_completed().unwrap().mixed_configuration);
    assert_eq!(
        sensor
            .last_completed()
            .unwrap()
            .phase_calls(CyclePhase::FieldLearning),
        0
    );
    assert_eq!(
        sensor
            .last_completed()
            .unwrap()
            .phase_ns(CyclePhase::FieldLearning),
        0
    );
}

#[test]
fn same_shape_resurrection_and_scalar_modes_reset_context() {
    let mut field = fixture();
    let before = field_cost_context(4, Some(&field), 1);
    field.resurrect_from_soul(&[11; 32]);
    let reborn = field_cost_context(4, Some(&field), 1);
    assert_ne!(before, reborn);
    assert_eq!(
        before.field.as_ref().unwrap().dimensions,
        reborn.field.as_ref().unwrap().dimensions
    );
    assert_eq!(reborn.field.as_ref().unwrap().reset_generation, 1);
    let mut sensor = SubstrateSensor::new();
    sensor.begin_cycle(before);
    sensor.record(CyclePhase::FieldForward, 1);
    sensor.end_cycle();
    sensor.begin_cycle(reborn.clone());
    assert_eq!(sensor.comparable_cycle_count(), 0);
    assert_eq!(sensor.best_cycle_ns, u64::MAX);
    field.nca.anchor_beta = 0.2;
    assert_ne!(reborn, field_cost_context(4, Some(&field), 1));
    let anchored = field_cost_context(4, Some(&field), 1);
    field.nca.norm_target = 0.5;
    assert_ne!(anchored, field_cost_context(4, Some(&field), 1));
}
