//! One prospective paired supervised-readout ablation on one shared field stream.
//! Source proposal only; neither the old readout nor the forecast policy is changed.

use super::*;

const LABLATE_SEED: u64 = 0x4C41_424C_4154_4531; // LABLATE1.
const ABLATION_TRIALS: usize = 32;
const ABLATION_FORWARDS: usize = TRAIN_TRIALS + 6 * ABLATION_TRIALS;
const LEARNING_GAIN_GATE: f64 = 0.125;

fn head_decision(readout: &mut CueReadout, state: &Array1<f32>) -> ArmDecision {
    let values = state.as_slice().expect("contiguous state");
    let witness = shadow(readout, values);
    let decision = readout.decide(values).expect("head decision");
    assert_eq!(decision.score.to_bits(), witness.score.to_bits());
    assert_eq!(decision.action,
               if decision.score >= 0.0 { Action::A } else { Action::B });
    ArmDecision { action: decision.action, score: decision.score, witness,
                  raw_bits: raw_bits(values) }
}

fn train_head(decision: &ArmDecision, target: Action, updates: usize,
              after_weights: &[u64], forwards: usize) -> Value {
    let mut value = readout_json(decision, updates, target, forwards);
    value["target"] = json!(name(target));
    value["weights_after_bits"] = json!(after_weights);
    value
}

struct EvaluatedHead {
    main_action: Action,
    omission_action: Action,
    main_score: f64,
    omission_score: f64,
    arithmetic_error: f64,
    record: Value,
}

fn evaluate_head(readout: &mut CueReadout,
                 main_rule: &mut ForecastCueRule,
                 omission_rule: &mut ForecastCueRule,
                 main_state: &Array1<f32>, main_grid: &[u32],
                 forecast_state: &Array1<f32>, forecast_grid: &[u32],
                 omission_state: &Array1<f32>, omission_grid: &[u32],
                 frozen: &[u64]) -> EvaluatedHead {
    assert_eq!(readout.weight_bits(), frozen);
    let main_witness = shadow(readout, main_state.as_slice().unwrap());
    let forecast_witness = shadow(readout, forecast_state.as_slice().unwrap());
    let omission_witness = shadow(readout, omission_state.as_slice().unwrap());
    let (main_action, main_terminal, main_score) =
        main_rule.act(readout, main_state.as_slice().unwrap());
    let (omission_action, omission_terminal, omission_score) =
        omission_rule.act(readout, omission_state.as_slice().unwrap());
    main_rule.clear(); omission_rule.clear();
    assert_eq!(main_terminal.to_bits(), main_witness.score.to_bits());
    assert_eq!(omission_terminal.to_bits(), forecast_witness.score.to_bits());
    assert_eq!(omission_witness.score.to_bits(), forecast_witness.score.to_bits());
    assert_eq!(omission_score.to_bits(), 0.0_f64.to_bits());
    assert_eq!(omission_action, Action::A);
    let (alternative, error) = alternate_difference(
        &forecast_witness, &main_witness, frozen, main_score);
    assert_eq!(readout.weight_bits(), frozen);
    let record = json!({
        "baseline_score_bits": forecast_witness.score.to_bits(),
        "main_terminal_score_bits": main_terminal.to_bits(),
        "main_score_bits": main_score.to_bits(),
        "main_alternate_score_bits": alternative.to_bits(),
        "main_arithmetic_error_bits": error.to_bits(),
        "main_action": name(main_action), "main_exact_tie": main_score == 0.0,
        "main_ambiguous": main_score.abs() <= NUMERICAL_GUARD,
        "omission_terminal_score_bits": omission_terminal.to_bits(),
        "omission_score_bits": omission_score.to_bits(),
        "omission_action": name(omission_action), "omission_exact_tie": true,
        "updates": readout.updates(), "weights_before_bits": frozen,
        "main_state": state_evidence(main_state, main_grid, readout),
        "forecast_state": state_evidence(forecast_state, forecast_grid, readout),
        "omission_state": state_evidence(omission_state, omission_grid, readout),
    });
    EvaluatedHead { main_action, omission_action, main_score,
                    omission_score, arithmetic_error: error, record }
}

#[test]
#[ignore = "one separately reviewed paired supervised-readout H1 component packet"]
fn h1_supervised_readout_learning_ablation_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels")
            && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_H1_LEARNING_ABLATION").as_deref(),
               Ok("paired-opposite-supervision-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_H1_LEARNING_ABLATION" |
                     "POLARIS_CUE_OUTPUT" | "POLARIS_FORWARD_MODEL" |
                     "POLARIS_CUE_H0_REFERENCE"));
        }
    }
    let output_name = std::env::var("POLARIS_CUE_OUTPUT").unwrap();
    let reference_name = std::env::var("POLARIS_CUE_H0_REFERENCE").unwrap();
    let output = Path::new(&output_name);
    let reference = Path::new(&reference_name);
    assert!(output.is_absolute() && output.is_dir());
    assert!(fs::read_dir(output).unwrap().next().is_none());
    let (old_initial, old_rows, _old_outcome) = read_reference(reference);

    write_new(&output.join("START.json"), &json!({
        "schema": "h1-learning-ablation-v1", "train_trials": TRAIN_TRIALS,
        "eval_trials": ABLATION_TRIALS, "forwards_max": ABLATION_FORWARDS,
        "nca_steps_max": 5 * ABLATION_FORWARDS,
        "expected_u32_per_forward": EXPECTED_U32_PER_FORWARD,
        "field_initializations": 1, "field_clones": 2 * ABLATION_TRIALS,
        "readout_instances": 3, "supervised_updates_total": 2 * TRAIN_TRIALS,
        "whole_organism_births": 0,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED,
        "eval_seed": LABLATE_SEED, "action_gate": ACTION_GATE,
        "learning_gain_gate": LEARNING_GAIN_GATE,
        "numerical_guard": NUMERICAL_GUARD, "reference_path": reference_name,
        "one_fixed_sequence_no_seed_or_checkpoint_search": true,
        "supervised_readout_not_nca_or_whole_organism_learning": true,
    }));

    let mut field = FieldCognition::new(4, 32, 0.5);
    field.nca.unfold_rule_from_soul(&[55_u8; 32]);
    field.nca.gpu_disabled = true;
    field.settle_steps = 5;
    field.input_gain = 0.35;
    assert_eq!((field.nca.height, field.nca.width, field.nca.n_state_channels),
               (4, 4, 32));
    assert_eq!(field.action_forward_model_descriptor()[0], 0);
    assert!(!field.action_owner().is_bound());
    assert!(field.nca.compose.is_none() && field.nca.frozen_fire_rolls.is_none());
    let initial = serde_json::to_value(&field).unwrap();
    assert_eq!(initial, old_initial, "initial field differs from accepted N");
    let initial_grid = field.nca.grid.clone();
    let layout = (field.nca.n_identity_channels, field.nca.n_goal_channels,
                  field.nca.n_state_channels);
    let settings = active_settings(&field);
    let operators = operator_bits(&field);
    write_new(&output.join("INITIAL_FIELD.json"), &json!({
        "field": initial, "active_settings": &settings,
        "initial_grid_bits": grid_bits(&field),
    }));

    let mut main = Arm::new(field); // Identity mapping owns the unchanged original head.
    let mut reverse = CueReadout::new();
    let mut zero = CueReadout::new();
    zero.freeze().unwrap();
    assert_eq!(zero.updates(), 0);
    assert!(zero.weight_bits().iter().all(|x| *x == 0.0_f64.to_bits()));
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut eval_rng = StdRng::seed_from_u64(LABLATE_SEED);
    let neutral = Array1::<f32>::zeros(32);
    assert!(neutral.iter().all(|x| x.to_bits() == 0.0_f32.to_bits()));
    let mut trials = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut train_events = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRAIN_EVENTS.jsonl")).unwrap();
    let mut policy_events = OpenOptions::new().write(true).create_new(true)
        .open(output.join("POLICY_EVENTS.jsonl")).unwrap();
    let mut total_forwards = 0usize;

    for ordinal in 0..TRAIN_TRIALS {
        let mut trial = Trial::draw(&mut train_rng);
        let observed = trial.observation();
        let tape = main.advance(&observed, None);
        total_forwards += 1;
        check_shape_and_identity(&main.field, &initial_grid, layout);
        assert_eq!(active_settings(&main.field), settings);
        assert_eq!(operator_bits(&main.field), operators);
        let grid_before_heads = grid_bits(&main.field);
        let rng_before_heads = main.rng.inner.clone();
        let identity_decision = decide(&mut main);
        let reverse_decision = head_decision(&mut reverse, &main.state);
        let zero_decision = head_decision(&mut zero, &main.state);
        assert_eq!(zero_decision.score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(zero_decision.action, Action::A);
        event_line(&mut train_events, &json!({
            "ordinal": ordinal, "event_index": 3 * ordinal,
            "event": "actions_committed", "forward_clock": total_forwards,
            "identity_action": name(identity_decision.action),
            "reverse_action": name(reverse_decision.action),
            "zero_action": name(zero_decision.action),
        }));
        let (identity_correct, identity_target) = trial.evaluate(identity_decision.action);
        let reverse_target = other(identity_target);
        assert_eq!(identity_correct, identity_decision.action == identity_target);
        let buffer_identity = if observed[0] == 1.0 { Action::A } else { Action::B };
        let mut positive = Trial { cue: identity_target, consumed: false };
        let mut negative = Trial { cue: identity_target, consumed: false };
        assert!(positive.evaluate(buffer_identity).0);
        assert!(!negative.evaluate(other(buffer_identity)).0);
        event_line(&mut train_events, &json!({
            "ordinal": ordinal, "event_index": 3 * ordinal + 1,
            "event": "teaching_revealed", "forward_clock": total_forwards,
            "identity_target": name(identity_target),
            "reverse_target": name(reverse_target),
        }));
        main.readout.feedback(identity_target).unwrap();
        reverse.feedback(reverse_target).unwrap();
        assert_eq!(zero.updates(), 0);
        assert!(zero.weight_bits().iter().all(|x| *x == 0.0_f64.to_bits()));
        let identity_after = main.readout.weight_bits();
        let reverse_after = reverse.weight_bits();
        let zero_after = zero.weight_bits();
        old_reference(&old_rows[ordinal], ordinal, identity_target,
                      &main, &identity_decision);
        assert_eq!(grid_bits(&main.field), grid_before_heads);
        sampled_rng_equal(&rng_before_heads, &main.rng.inner);
        event_line(&mut train_events, &json!({
            "ordinal": ordinal, "event_index": 3 * ordinal + 2,
            "event": "feedback_applied", "forward_clock": total_forwards,
            "identity_updates": main.readout.updates(),
            "reverse_updates": reverse.updates(), "zero_updates": zero.updates(),
        }));
        let row = json!({
            "ordinal": ordinal, "phase": "train", "horizon": 0,
            "identity_target": name(identity_target),
            "reverse_target": name(reverse_target),
            "sensor_cue_bits": bits(observed.iter().copied()),
            "raw_state_bits": raw_bits(main.state.as_slice().unwrap()),
            "rng_tape_main_u32": tape, "global_forward_clock": total_forwards,
            "heads": {
                "I": train_head(&identity_decision, identity_target,
                                main.readout.updates(), &identity_after, main.forwards),
                "R": train_head(&reverse_decision, reverse_target,
                                reverse.updates(), &reverse_after, main.forwards),
                "Z": train_head(&zero_decision, identity_target,
                                zero.updates(), &zero_after, main.forwards),
            },
            "zero_correct_reverse": zero_decision.action == reverse_target,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap(); trials.flush().unwrap();
    }
    main.readout.freeze().unwrap();
    reverse.freeze().unwrap();
    let identity_frozen = main.readout.weight_bits();
    let reverse_frozen = reverse.weight_bits();
    let zero_frozen = zero.weight_bits();
    assert_eq!(json!(&identity_frozen), old_rows[TRAIN_TRIALS]["weights_before_bits"]);
    assert_eq!((main.readout.updates(), reverse.updates(), zero.updates()),
               (TRAIN_TRIALS, TRAIN_TRIALS, 0));
    assert!(zero_frozen.iter().all(|x| *x == 0.0_f64.to_bits()));
    let mirror_bits_after_negation = identity_frozen.iter().zip(reverse_frozen.iter())
        .all(|(a, b)| *a == (-f64::from_bits(*b)).to_bits());

    let mut i_main = ForecastCueRule::new();
    let mut r_main = ForecastCueRule::new();
    let mut z_main = ForecastCueRule::new();
    let mut i_omission = ForecastCueRule::new();
    let mut r_omission = ForecastCueRule::new();
    let mut z_omission = ForecastCueRule::new();
    let mut identity_counts = Counts::default();
    let mut reverse_counts = Counts::default();
    let mut zero_identity_counts = Counts::default();
    let mut zero_reverse_counts = Counts::default();
    let mut identity_cross = Counts::default();
    let mut reverse_cross = Counts::default();
    let mut identity_omission = Counts::default();
    let mut reverse_omission = Counts::default();
    let mut zero_identity_omission = Counts::default();
    let mut zero_reverse_omission = Counts::default();
    let mut buffer_identity_counts = Counts::default();
    let mut buffer_reverse_counts = Counts::default();
    let mut inverse_identity_counts = Counts::default();
    let mut inverse_reverse_counts = Counts::default();
    let mut constant_a_identity = Counts::default();
    let mut constant_a_reverse = Counts::default();
    let mut constant_b_identity = Counts::default();
    let mut constant_b_reverse = Counts::default();
    let mut time_identity = Counts::default();
    let mut time_reverse = Counts::default();
    let mut ambiguous = Vec::new();
    let mut max_arithmetic_error = 0.0_f64;
    let mut clones = 0usize;

    for ordinal in TRAIN_TRIALS..TRAIN_TRIALS + ABLATION_TRIALS {
        let i = ordinal - TRAIN_TRIALS;
        assert_eq!(main.forwards, TRAIN_TRIALS + 2 * i);
        assert_eq!(main.readout.weight_bits(), identity_frozen);
        assert_eq!(reverse.weight_bits(), reverse_frozen);
        assert_eq!(zero.weight_bits(), zero_frozen);
        let pre_grid = grid_bits(&main.field);
        let rng_before = main.rng.inner.clone();
        let pre_state = main.field.nca.read_state_only();
        assert_eq!(raw_bits(pre_state.as_slice().unwrap()),
                   raw_bits(main.state.as_slice().unwrap()));
        let forecast = i_main.prepare(&main.field, &rng_before, &mut main.readout);
        clones += 1; total_forwards += 2;
        let r_baseline = head_decision(&mut reverse, &forecast.final_state).score;
        let z_baseline = head_decision(&mut zero, &forecast.final_state).score;
        assert_eq!(z_baseline.to_bits(), 0.0_f64.to_bits());
        r_main.arm_with_baseline(r_baseline);
        z_main.arm_with_baseline(z_baseline);
        i_omission.arm_with_baseline(forecast.baseline);
        r_omission.arm_with_baseline(r_baseline);
        z_omission.arm_with_baseline(z_baseline);
        assert_eq!(grid_bits(&main.field), pre_grid);
        assert_eq!(active_settings(&main.field), settings);
        assert_eq!(operator_bits(&main.field), operators);
        sampled_rng_equal(&rng_before, &main.rng.inner);
        let mut omitted_field = main.field.clone();
        clones += 1;
        let mut omitted_rng = TapeRng { inner: rng_before.clone(), tape: Vec::new() };
        assert_eq!(grid_bits(&omitted_field), pre_grid);

        event_line(&mut policy_events, &json!({
            "ordinal": ordinal, "event_index": 4 * i,
            "event": "forecast_ready", "forward_clock": total_forwards,
            "baseline_I_bits": forecast.baseline.to_bits(),
            "baseline_R_bits": r_baseline.to_bits(),
            "baseline_Z_bits": z_baseline.to_bits(),
        }));
        let mut trial = Trial::draw(&mut eval_rng);
        let observed = trial.observation();
        event_line(&mut policy_events, &json!({
            "ordinal": ordinal, "event_index": 4 * i + 1,
            "event": "trial_drawn", "forward_clock": total_forwards,
            "sensor_cue_bits": bits(observed.iter().copied()),
        }));
        let buffer_identity = if observed[0] == 1.0 { Action::A } else { Action::B };
        let (main_first_tape, main_first_grid) = main_step(&mut main, &observed);
        total_forwards += 1;
        let main_first = main.state.clone();
        let (main_final_tape, main_final_grid) = main_step(&mut main, &neutral);
        total_forwards += 1;
        let (omit_first, omit_first_tape, omit_first_grid) =
            field_step(&mut omitted_field, &mut omitted_rng, &neutral);
        total_forwards += 1;
        let (omit_final, omit_final_tape, omit_final_grid) =
            field_step(&mut omitted_field, &mut omitted_rng, &neutral);
        total_forwards += 1;
        assert_eq!(main_first_tape, forecast.first_tape);
        assert_eq!(main_final_tape, forecast.final_tape);
        assert_eq!(omit_first_tape, forecast.first_tape);
        assert_eq!(omit_final_tape, forecast.final_tape);
        assert_eq!(raw_bits(omit_first.as_slice().unwrap()),
                   raw_bits(forecast.first.as_slice().unwrap()));
        assert_eq!(raw_bits(omit_final.as_slice().unwrap()),
                   raw_bits(forecast.final_state.as_slice().unwrap()));
        assert_eq!(omit_first_grid, forecast.first_grid);
        assert_eq!(omit_final_grid, forecast.final_grid);
        for field in [&main.field, &omitted_field] {
            check_shape_and_identity(field, &initial_grid, layout);
            assert_eq!(active_settings(field), settings);
            assert_eq!(operator_bits(field), operators);
        }
        let mut i_result = evaluate_head(&mut main.readout, &mut i_main, &mut i_omission,
            &main.state, &main_final_grid, &forecast.final_state, &forecast.final_grid,
            &omit_final, &omit_final_grid, &identity_frozen);
        let mut r_result = evaluate_head(&mut reverse, &mut r_main, &mut r_omission,
            &main.state, &main_final_grid, &forecast.final_state, &forecast.final_grid,
            &omit_final, &omit_final_grid, &reverse_frozen);
        let mut z_result = evaluate_head(&mut zero, &mut z_main, &mut z_omission,
            &main.state, &main_final_grid, &forecast.final_state, &forecast.final_grid,
            &omit_final, &omit_final_grid, &zero_frozen);
        assert_eq!(z_result.main_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(z_result.omission_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(z_result.main_action, Action::A);
        max_arithmetic_error = max_arithmetic_error
            .max(i_result.arithmetic_error).max(r_result.arithmetic_error)
            .max(z_result.arithmetic_error);
        if i_result.main_score.abs() <= NUMERICAL_GUARD ||
           r_result.main_score.abs() <= NUMERICAL_GUARD { ambiguous.push(ordinal); }
        event_line(&mut policy_events, &json!({
            "ordinal": ordinal, "event_index": 4 * i + 2,
            "event": "actions_committed", "forward_clock": total_forwards,
            "main_I": name(i_result.main_action), "main_R": name(r_result.main_action),
            "main_Z": name(z_result.main_action),
            "omission_I": name(i_result.omission_action),
            "omission_R": name(r_result.omission_action),
            "omission_Z": name(z_result.omission_action),
        }));
        let (_, identity_target) = trial.evaluate(i_result.main_action);
        let reverse_target = other(identity_target);
        event_line(&mut policy_events, &json!({
            "ordinal": ordinal, "event_index": 4 * i + 3,
            "event": "targets_revealed", "forward_clock": total_forwards,
            "identity_target": name(identity_target),
            "reverse_target": name(reverse_target),
        }));
        assert_eq!(buffer_identity, identity_target);
        identity_counts.add(identity_target, i_result.main_action);
        reverse_counts.add(reverse_target, r_result.main_action);
        zero_identity_counts.add(identity_target, z_result.main_action);
        zero_reverse_counts.add(reverse_target, z_result.main_action);
        identity_cross.add(reverse_target, i_result.main_action);
        reverse_cross.add(identity_target, r_result.main_action);
        identity_omission.add(identity_target, i_result.omission_action);
        reverse_omission.add(reverse_target, r_result.omission_action);
        zero_identity_omission.add(identity_target, z_result.omission_action);
        zero_reverse_omission.add(reverse_target, z_result.omission_action);
        buffer_identity_counts.add(identity_target, buffer_identity);
        buffer_reverse_counts.add(reverse_target, other(buffer_identity));
        inverse_identity_counts.add(identity_target, other(buffer_identity));
        inverse_reverse_counts.add(reverse_target, buffer_identity);
        constant_a_identity.add(identity_target, Action::A);
        constant_a_reverse.add(reverse_target, Action::A);
        constant_b_identity.add(identity_target, Action::B);
        constant_b_reverse.add(reverse_target, Action::B);
        let time_action = if ordinal & 1 == 0 { Action::A } else { Action::B };
        time_identity.add(identity_target, time_action);
        time_reverse.add(reverse_target, time_action);
        for (result, weights, updates) in [
            (&mut i_result, &identity_frozen, TRAIN_TRIALS),
            (&mut r_result, &reverse_frozen, TRAIN_TRIALS),
            (&mut z_result, &zero_frozen, 0)] {
            result.record["correct_identity"] = json!(result.main_action == identity_target);
            result.record["correct_reverse"] = json!(result.main_action == reverse_target);
            result.record["omission_correct_identity"] =
                json!(result.omission_action == identity_target);
            result.record["omission_correct_reverse"] =
                json!(result.omission_action == reverse_target);
            assert_eq!(result.record["weights_before_bits"], json!(weights));
            assert_eq!(result.record["updates"], json!(updates));
        }
        assert_eq!(main.readout.weight_bits(), identity_frozen);
        assert_eq!(reverse.weight_bits(), reverse_frozen);
        assert_eq!(zero.weight_bits(), zero_frozen);
        assert_eq!((main.readout.updates(), reverse.updates(), zero.updates()),
                   (TRAIN_TRIALS, TRAIN_TRIALS, 0));
        let row = json!({
            "ordinal": ordinal, "phase": "evaluation", "horizon": 1,
            "identity_target": name(identity_target), "reverse_target": name(reverse_target),
            "forecast_ready_before_trial_draw": true,
            "sensor_main_cue_bits": bits(observed.iter().copied()),
            "sensor_main_neutral_bits": bits(neutral.iter().copied()),
            "pre": state_evidence(&pre_state, &pre_grid, &main.readout),
            "main_after_cue": state_evidence(&main_first, &main_first_grid, &main.readout),
            "forecast_after_first_zero": state_evidence(
                &forecast.first, &forecast.first_grid, &main.readout),
            "omission_after_first_zero": state_evidence(
                &omit_first, &omit_first_grid, &main.readout),
            "heads": {"I": i_result.record, "R": r_result.record,
                      "Z": z_result.record},
            "controls": {
                "buffer_identity": name(buffer_identity),
                "buffer_reverse": name(other(buffer_identity)),
                "inverse_identity": name(other(buffer_identity)),
                "inverse_reverse": name(buffer_identity),
                "constant_A": "A", "constant_B": "B",
                "time_alternation": name(time_action),
            },
            "rng_tapes": {
                "main_cue_u32": main_first_tape, "main_neutral_u32": main_final_tape,
                "forecast_first_u32": forecast.first_tape,
                "forecast_final_u32": forecast.final_tape,
                "omission_first_u32": omit_first_tape,
                "omission_final_u32": omit_final_tape,
            },
            "clocks": {
                "forecast_first": total_forwards - 5,
                "forecast_final": total_forwards - 4,
                "trial_draw_after_forecast_clock": total_forwards - 4,
                "main_after_cue": total_forwards - 3,
                "main_after_neutral": total_forwards - 2,
                "omission_after_first_zero": total_forwards - 1,
                "omission_after_final_zero": total_forwards,
                "main_arm_forwards": main.forwards,
            },
            "frozen_weights_bits": {
                "I": &identity_frozen, "R": &reverse_frozen, "Z": &zero_frozen,
            },
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap(); trials.flush().unwrap();
    }

    assert_eq!(total_forwards, ABLATION_FORWARDS);
    assert_eq!(main.forwards, TRAIN_TRIALS + 2 * ABLATION_TRIALS);
    assert_eq!(clones, 2 * ABLATION_TRIALS);
    assert_eq!(main.readout.weight_bits(), identity_frozen);
    assert_eq!(reverse.weight_bits(), reverse_frozen);
    assert_eq!(zero.weight_bits(), zero_frozen);
    let i_ba = identity_counts.balanced_accuracy();
    let r_ba = reverse_counts.balanced_accuracy();
    let z_i_ba = zero_identity_counts.balanced_accuracy();
    let z_r_ba = zero_reverse_counts.balanced_accuracy();
    let gain_i = i_ba.zip(z_i_ba).map(|(active, frozen)| active - frozen);
    let gain_r = r_ba.zip(z_r_ba).map(|(active, frozen)| active - frozen);
    if i_ba.is_some() {
        assert_eq!((z_i_ba, z_r_ba), (Some(0.5), Some(0.5)));
        assert_eq!(identity_omission.balanced_accuracy(), Some(0.5));
        assert_eq!(reverse_omission.balanced_accuracy(), Some(0.5));
    }
    assert_eq!(buffer_identity_counts.confusion[0][1] +
               buffer_identity_counts.confusion[1][0], 0);
    assert_eq!(buffer_reverse_counts.confusion[0][1] +
               buffer_reverse_counts.confusion[1][0], 0);
    assert_eq!(inverse_identity_counts.confusion[0][0] +
               inverse_identity_counts.confusion[1][1], 0);
    assert_eq!(inverse_reverse_counts.confusion[0][0] +
               inverse_reverse_counts.confusion[1][1], 0);
    let status = if i_ba.is_none() || r_ba.is_none() {
        "INCONCLUSIVE_CLASS_COVERAGE"
    } else if !ambiguous.is_empty() {
        "INCONCLUSIVE_NUMERICAL_MARGIN"
    } else if i_ba.unwrap() < ACTION_GATE || r_ba.unwrap() < ACTION_GATE {
        "LEARNING_ABLATION_BELOW_ACTION_GATE"
    } else if gain_i.unwrap() < LEARNING_GAIN_GATE ||
              gain_r.unwrap() < LEARNING_GAIN_GATE {
        "LEARNING_ABLATION_NO_LEARNING_GAIN"
    } else {
        "READOUT_LEARNING_COMPONENT_GATE_PASSED"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "one_paired_supervised_readout_component_H1_trajectory",
        "main_I_identity": identity_counts.value(),
        "main_R_reverse": reverse_counts.value(),
        "main_Z_identity": zero_identity_counts.value(),
        "main_Z_reverse": zero_reverse_counts.value(),
        "main_I_reverse": identity_cross.value(),
        "main_R_identity": reverse_cross.value(),
        "omission_I_identity": identity_omission.value(),
        "omission_R_reverse": reverse_omission.value(),
        "omission_Z_identity": zero_identity_omission.value(),
        "omission_Z_reverse": zero_reverse_omission.value(),
        "buffer_identity": buffer_identity_counts.value(),
        "buffer_reverse": buffer_reverse_counts.value(),
        "inverse_identity": inverse_identity_counts.value(),
        "inverse_reverse": inverse_reverse_counts.value(),
        "constant_A_identity": constant_a_identity.value(),
        "constant_A_reverse": constant_a_reverse.value(),
        "constant_B_identity": constant_b_identity.value(),
        "constant_B_reverse": constant_b_reverse.value(),
        "time_alternation_identity": time_identity.value(),
        "time_alternation_reverse": time_reverse.value(),
        "balanced_accuracy_I_identity": i_ba,
        "balanced_accuracy_R_reverse": r_ba,
        "balanced_accuracy_Z_identity": z_i_ba,
        "balanced_accuracy_Z_reverse": z_r_ba,
        "minimum_active_balanced_accuracy": i_ba.zip(r_ba).map(|(a, b)| a.min(b)),
        "learning_gain_I": gain_i, "learning_gain_R": gain_r,
        "action_gate": ACTION_GATE, "learning_gain_gate": LEARNING_GAIN_GATE,
        "numerical_guard": NUMERICAL_GUARD, "ambiguous_active_ordinals": ambiguous,
        "max_two_path_arithmetic_error_bits": max_arithmetic_error.to_bits(),
        "forwards": total_forwards, "nca_steps_expected_from_tape": 5 * total_forwards,
        "field_initializations": 1, "field_clones": clones,
        "readout_instances": 3, "supervised_updates_total":
            main.readout.updates() + reverse.updates(),
        "readout_updates": {"I": main.readout.updates(),
                            "R": reverse.updates(), "Z": zero.updates()},
        "frozen_weights_bits": {"I": identity_frozen, "R": reverse_frozen,
                                "Z": zero_frozen},
        "mirror_bits_after_negation": mirror_bits_after_negation,
        "whole_organism_births": 0,
        "supervised_readout_not_nca_or_whole_organism_learning": true,
    }));
}
