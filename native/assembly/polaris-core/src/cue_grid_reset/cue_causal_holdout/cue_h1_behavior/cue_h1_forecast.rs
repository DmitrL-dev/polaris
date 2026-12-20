//! Prospective two-step background forecast. Source proposal; not typechecked or run.

use super::*;
#[path = "cue_h1_forecast/cue_h1_learning_ablation.rs"]
mod learning_ablation;
#[path = "cue_h1_forecast/cue_reward_feedback.rs"]
mod reward_feedback;

const FORECAST_SEED: u64 = 0x4846_4341_5354_3031; // HFCAST01.
const FORECAST_TRIALS: usize = 32;
const FORECAST_FORWARDS: usize = TRAIN_TRIALS + 6 * FORECAST_TRIALS;

// The policy retains only a one-use scalar. Neither future cue nor label is an input.
struct ForecastCueRule { baseline: Option<f64> }

struct ForecastEvidence {
    first: Array1<f32>, final_state: Array1<f32>,
    first_grid: Vec<u32>, final_grid: Vec<u32>,
    first_tape: Vec<u32>, final_tape: Vec<u32>, baseline: f64,
}

impl ForecastCueRule {
    fn new() -> Self { Self { baseline: None } }

    fn prepare(&mut self, field: &FieldCognition, rng: &StdRng,
               readout: &mut CueReadout) -> ForecastEvidence {
        assert!(self.baseline.is_none(), "forecast is one-use");
        let expected_settings = active_settings(field);
        let expected_operators = operator_bits(field);
        let mut private_field = field.clone();
        let mut private_rng = TapeRng { inner: rng.clone(), tape: Vec::new() };
        let neutral = Array1::<f32>::zeros(32);
        let (first, first_tape, first_grid) =
            field_step(&mut private_field, &mut private_rng, &neutral);
        assert_eq!(active_settings(&private_field), expected_settings);
        assert_eq!(operator_bits(&private_field), expected_operators);
        let (final_state, final_tape, final_grid) =
            field_step(&mut private_field, &mut private_rng, &neutral);
        assert_eq!(active_settings(&private_field), expected_settings);
        assert_eq!(operator_bits(&private_field), expected_operators);
        let witness = shadow(readout, final_state.as_slice().unwrap());
        let baseline = readout.decide(final_state.as_slice().unwrap())
            .expect("frozen forecast readout").score;
        assert_eq!(baseline.to_bits(), witness.score.to_bits());
        assert!(baseline.is_finite());
        self.baseline = Some(baseline);
        ForecastEvidence { first, final_state, first_grid, final_grid,
                           first_tape, final_tape, baseline }
    }

    fn arm_with_baseline(&mut self, baseline: f64) {
        assert!(self.baseline.is_none() && baseline.is_finite());
        self.baseline = Some(baseline);
    }

    fn act(&mut self, readout: &mut CueReadout, post: &[f32]) -> (Action, f64, f64) {
        let baseline = self.baseline.take().expect("forecast must precede action");
        let terminal = readout.decide(post).expect("frozen terminal readout").score;
        let score = terminal - baseline;
        assert!(terminal.is_finite() && score.is_finite());
        (if score >= 0.0 { Action::A } else { Action::B }, terminal, score)
    }

    fn clear(&self) { assert!(self.baseline.is_none()); }
}

fn event_line(log: &mut impl Write, value: &Value) {
    serde_json::to_writer(&mut *log, value).unwrap();
    log.write_all(b"\n").unwrap();
    log.flush().unwrap();
}

#[test]
#[ignore = "one separately reviewed prospective forecast H1 component packet"]
fn h1_forecast_background_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels")
            && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CAUSAL_H1_FORECAST").as_deref(),
               Ok("two-zero-background-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CAUSAL_H1_FORECAST" |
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
        "schema": "h1-forecast-background-v1", "train_trials": TRAIN_TRIALS,
        "forecast_trials": FORECAST_TRIALS, "field_initializations": 1,
        "field_clones": 2 * FORECAST_TRIALS, "whole_organism_births": 0,
        "forwards_max": FORECAST_FORWARDS, "nca_steps_max": 5 * FORECAST_FORWARDS,
        "expected_u32_per_forward": EXPECTED_U32_PER_FORWARD,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED,
        "forecast_seed": FORECAST_SEED, "action_gate": ACTION_GATE,
        "causal_contrast": CAUSAL_CONTRAST, "numerical_guard": NUMERICAL_GUARD,
        "reference_path": reference_name,
        "one_fixed_sequence_no_horizon_or_seed_search": true,
        "model_based_controller_not_nca_learning_or_whole_organism_proof": true,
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

    let mut main = Arm::new(field);
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut forecast_rng = StdRng::seed_from_u64(FORECAST_SEED);
    let neutral = Array1::<f32>::zeros(32);
    assert!(neutral.iter().all(|x| x.to_bits() == 0.0_f32.to_bits()));
    let mut trials = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut events = OpenOptions::new().write(true).create_new(true)
        .open(output.join("POLICY_EVENTS.jsonl")).unwrap();
    let mut total_forwards = 0usize;
    // This train body and its N row binding are copied from accepted H1.
    for ordinal in 0..TRAIN_TRIALS {
        let mut trial = Trial::draw(&mut train_rng);
        let observed = trial.observation();
        let tape = main.advance(&observed, None);
        total_forwards += 1;
        check_shape_and_identity(&main.field, &initial_grid, layout);
        assert_eq!(active_settings(&main.field), settings);
        assert_eq!(operator_bits(&main.field), operators);
        let decision = decide(&mut main);
        let (correct, label) = trial.evaluate(decision.action);
        let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
        let mut positive = Trial { cue: label, consumed: false };
        let mut negative = Trial { cue: label, consumed: false };
        assert!(positive.evaluate(buffer).0);
        assert!(!negative.evaluate(other(buffer)).0);
        assert_eq!(correct, decision.action == label);
        main.readout.feedback(label).unwrap();
        old_reference(&old_rows[ordinal], ordinal, label, &main, &decision);
        let row = json!({
            "ordinal": ordinal, "phase": "train", "horizon": 0,
            "label": name(label),
            "main": readout_json(&decision, main.readout.updates(), label, main.forwards),
            "pre": Value::Null, "intermediate": Value::Null,
            "forecast": Value::Null, "omission": Value::Null,
            "sensor_cue_bits": bits(observed.iter().copied()),
            "rng_tape_main_u32": tape, "global_forward_clock": total_forwards,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
    }
    main.readout.freeze().unwrap();
    let frozen = main.readout.weight_bits();
    assert_eq!(frozen.len(), STATE_LEN + 1);
    assert_eq!(json!(&frozen), old_rows[TRAIN_TRIALS]["weights_before_bits"]);
    assert_eq!(main.forwards, TRAIN_TRIALS);
    let mut forecast_policy = ForecastCueRule::new();
    let mut omission_policy = ForecastCueRule::new();
    let mut old_policy = CausalCueRule::new();
    let mut main_counts = Counts::default();
    let mut omission_counts = Counts::default();
    let mut old_counts = Counts::default();
    let mut buffer_counts = Counts::default();
    let mut inverse_counts = Counts::default();
    let mut constant_a = Counts::default();
    let mut constant_b = Counts::default();
    let mut time_alternation = Counts::default();
    let mut main_errors = Vec::new();
    let mut omission_errors = Vec::new();
    let mut numerical_ambiguity = Vec::new();
    let mut max_arithmetic_error = 0.0_f64;
    let mut clones = 0usize;

    for ordinal in TRAIN_TRIALS..TRAIN_TRIALS + FORECAST_TRIALS {
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(main.readout.updates(), TRAIN_TRIALS);
        assert_eq!(main.forwards, TRAIN_TRIALS + 2 * (ordinal - TRAIN_TRIALS));
        let pre_grid = grid_bits(&main.field);
        let rng_before = main.rng.inner.clone();
        let pre_state = main.field.nca.read_state_only();
        assert_eq!(raw_bits(pre_state.as_slice().unwrap()),
                   raw_bits(main.state.as_slice().unwrap()));
        let pre_shadow = shadow(&main.readout, pre_state.as_slice().unwrap());
        // No Trial::draw has occurred here; prepare has no cue or label argument.
        let forecast = forecast_policy.prepare(&main.field, &rng_before,
                                               &mut main.readout);
        clones += 1;
        total_forwards += 2;
        let clock_forecast_first = total_forwards - 1;
        let clock_forecast_final = total_forwards;
        let old_pre = old_policy.begin(&mut main.readout, pre_state.as_slice().unwrap());
        assert_eq!(old_pre.to_bits(), pre_shadow.score.to_bits());
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(grid_bits(&main.field), pre_grid);
        assert_eq!(active_settings(&main.field), settings);
        assert_eq!(operator_bits(&main.field), operators);
        sampled_rng_equal(&rng_before, &main.rng.inner);
        omission_policy.arm_with_baseline(forecast.baseline);
        let mut omitted_field = main.field.clone();
        clones += 1;
        let mut omitted_rng = TapeRng { inner: rng_before.clone(), tape: Vec::new() };
        assert_eq!(grid_bits(&omitted_field), pre_grid);

        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 4 * (ordinal - TRAIN_TRIALS),
            "event": "forecast_ready", "forward_clock": clock_forecast_final,
            "baseline_score_bits": forecast.baseline.to_bits(),
        }));

        let mut trial = Trial::draw(&mut forecast_rng);
        let observed = trial.observation();
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 4 * (ordinal - TRAIN_TRIALS) + 1,
            "event": "trial_drawn", "forward_clock": clock_forecast_final,
            "sensor_cue_bits": bits(observed.iter().copied()),
        }));
        let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
        let (main_first_tape, main_first_grid) = main_step(&mut main, &observed);
        total_forwards += 1;
        let main_first = main.state.clone();
        let clock_main_first = total_forwards;
        let (main_final_tape, main_final_grid) = main_step(&mut main, &neutral);
        total_forwards += 1;
        let clock_main_final = total_forwards;
        let (omit_first, omit_first_tape, omit_first_grid) =
            field_step(&mut omitted_field, &mut omitted_rng, &neutral);
        total_forwards += 1;
        let clock_omit_first = total_forwards;
        let (omit_final, omit_final_tape, omit_final_grid) =
            field_step(&mut omitted_field, &mut omitted_rng, &neutral);
        total_forwards += 1;
        let clock_omit_final = total_forwards;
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
        assert_eq!(main.readout.weight_bits(), frozen);
        let main_shadow = shadow(&main.readout, main.state.as_slice().unwrap());
        let omit_shadow = shadow(&main.readout, omit_final.as_slice().unwrap());
        let forecast_shadow = shadow(&main.readout, forecast.final_state.as_slice().unwrap());
        assert_eq!(forecast.baseline.to_bits(), forecast_shadow.score.to_bits());
        assert_eq!(omit_shadow.score.to_bits(), forecast.baseline.to_bits());
        let (main_action, main_terminal, main_score) =
            forecast_policy.act(&mut main.readout, main.state.as_slice().unwrap());
        let (omit_action, omit_terminal, omit_score) =
            omission_policy.act(&mut main.readout, omit_final.as_slice().unwrap());
        let (old_action, old_terminal, old_score) =
            old_policy.act(&mut main.readout, main.state.as_slice().unwrap());
        forecast_policy.clear(); omission_policy.clear(); old_policy.clear();
        assert_eq!(main_terminal.to_bits(), main_shadow.score.to_bits());
        assert_eq!(omit_terminal.to_bits(), forecast.baseline.to_bits());
        assert_eq!(old_terminal.to_bits(), main_terminal.to_bits());
        assert_eq!(omit_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(omit_action, Action::A);
        let (old_alternate, old_error) =
            alternate_difference(&pre_shadow, &main_shadow, &frozen, old_score);
        let (main_alternate, main_error) =
            alternate_difference(&forecast_shadow, &main_shadow, &frozen, main_score);
        max_arithmetic_error = max_arithmetic_error.max(old_error).max(main_error);
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(main.readout.updates(), TRAIN_TRIALS);

        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 4 * (ordinal - TRAIN_TRIALS) + 2,
            "event": "actions_committed", "forward_clock": clock_omit_final,
            "main_action": name(main_action), "omission_action": name(omit_action),
            "old_action": name(old_action),
            "main_score_bits": main_score.to_bits(),
            "omission_score_bits": omit_score.to_bits(),
            "old_score_bits": old_score.to_bits(),
        }));

        // The hidden label is first revealed after all three policy actions.
        let (main_correct, label) = trial.evaluate(main_action);
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 4 * (ordinal - TRAIN_TRIALS) + 3,
            "event": "label_revealed", "forward_clock": clock_omit_final,
            "label": name(label),
        }));
        let mut positive = Trial { cue: label, consumed: false };
        let mut negative = Trial { cue: label, consumed: false };
        assert!(positive.evaluate(buffer).0);
        assert!(!negative.evaluate(other(buffer)).0);
        assert_eq!(main_correct, main_action == label);
        main_counts.add(label, main_action);
        omission_counts.add(label, omit_action);
        old_counts.add(label, old_action);
        buffer_counts.add(label, buffer);
        inverse_counts.add(label, other(buffer));
        constant_a.add(label, Action::A);
        constant_b.add(label, Action::B);
        let time_action = if ordinal & 1 == 0 { Action::A } else { Action::B };
        time_alternation.add(label, time_action);
        if main_action != label { main_errors.push(ordinal); }
        if omit_action != label { omission_errors.push(ordinal); }
        if main_score.abs() <= NUMERICAL_GUARD { numerical_ambiguity.push(ordinal); }
        let row = json!({
            "ordinal": ordinal, "phase": "evaluation", "horizon": 1,
            "label": name(label), "forecast_ready_before_trial_draw": true,
            "sensor_main_cue_bits": bits(observed.iter().copied()),
            "sensor_main_neutral_bits": bits(neutral.iter().copied()),
            "sensor_forecast_first_bits": bits(neutral.iter().copied()),
            "sensor_forecast_final_bits": bits(neutral.iter().copied()),
            "sensor_omission_first_bits": bits(neutral.iter().copied()),
            "sensor_omission_final_bits": bits(neutral.iter().copied()),
            "pre": state_evidence(&pre_state, &pre_grid, &main.readout),
            "intermediate": {
                "main_after_cue": state_evidence(&main_first, &main_first_grid, &main.readout),
                "forecast_after_first_zero": state_evidence(&forecast.first, &forecast.first_grid, &main.readout),
                "omission_after_first_zero": state_evidence(&omit_first, &omit_first_grid, &main.readout),
            },
            "main": state_evidence(&main.state, &main_final_grid, &main.readout),
            "forecast": state_evidence(&forecast.final_state, &forecast.final_grid, &main.readout),
            "omission": state_evidence(&omit_final, &omit_final_grid, &main.readout),
            "policy": {
                "baseline_score_bits": forecast.baseline.to_bits(),
                "main_terminal_score_bits": main_terminal.to_bits(),
                "omission_terminal_score_bits": omit_terminal.to_bits(),
                "main_score_bits": main_score.to_bits(),
                "omission_score_bits": omit_score.to_bits(),
                "old_pre_score_bits": old_pre.to_bits(),
                "old_terminal_score_bits": old_terminal.to_bits(),
                "old_score_bits": old_score.to_bits(),
                "main_alternate_score_bits": main_alternate.to_bits(),
                "old_alternate_score_bits": old_alternate.to_bits(),
                "main_arithmetic_error_bits": main_error.to_bits(),
                "old_arithmetic_error_bits": old_error.to_bits(),
                "main_action": name(main_action), "omission_action": name(omit_action),
                "old_action": name(old_action),
                "main_correct": main_correct, "omission_correct": omit_action == label,
                "old_correct": old_action == label,
                "main_exact_tie": main_score == 0.0,
                "omission_exact_tie": true,
                "main_ambiguous": main_score.abs() <= NUMERICAL_GUARD,
            },
            "controls": {
                "buffer_action": name(buffer), "inverse_buffer_action": name(other(buffer)),
                "constant_A_action": "A", "constant_B_action": "B",
                "time_alternation_action": name(time_action),
            },
            "rng_tapes": {
                "main_cue_u32": main_first_tape, "main_neutral_u32": main_final_tape,
                "forecast_first_u32": forecast.first_tape, "forecast_final_u32": forecast.final_tape,
                "omission_first_u32": omit_first_tape, "omission_final_u32": omit_final_tape,
            },
            "clocks": {
                "forecast_first": clock_forecast_first, "forecast_final": clock_forecast_final,
                "trial_draw_after_forecast_clock": clock_forecast_final,
                "main_after_cue": clock_main_first, "main_after_neutral": clock_main_final,
                "omission_after_first_zero": clock_omit_first,
                "omission_after_final_zero": clock_omit_final,
                "main_arm_forwards": main.forwards,
            },
            "frozen_weights_bits": &frozen,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
    }

    assert_eq!(main.forwards, TRAIN_TRIALS + 2 * FORECAST_TRIALS);
    assert_eq!(total_forwards, FORECAST_FORWARDS);
    assert_eq!(clones, 2 * FORECAST_TRIALS);
    assert_eq!(main.readout.weight_bits(), frozen);
    assert_eq!(main.readout.updates(), TRAIN_TRIALS);
    assert_eq!(buffer_counts.confusion[0][1] + buffer_counts.confusion[1][0], 0);
    assert_eq!(inverse_counts.confusion[0][0] + inverse_counts.confusion[1][1], 0);
    let main_ba = main_counts.balanced_accuracy();
    let omission_ba = omission_counts.balanced_accuracy();
    let contrast = main_ba.zip(omission_ba).map(|(a, b)| a - b);
    if main_ba.is_some() {
        assert_eq!(omission_ba, Some(0.5));
    }
    let status = if main_ba.is_none() {
        "INCONCLUSIVE_CLASS_COVERAGE"
    } else if !numerical_ambiguity.is_empty() {
        "INCONCLUSIVE_NUMERICAL_MARGIN"
    } else if main_ba.unwrap() < ACTION_GATE {
        "FORECAST_H1_BELOW_ACTION_GATE"
    } else if contrast.unwrap() < CAUSAL_CONTRAST {
        "FORECAST_H1_ACTION_ONLY"
    } else {
        "FORECAST_H1_COMPONENT_GATE_PASSED"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "one_prospective_model_based_component_H1_trajectory",
        "main_h1": main_counts.value(), "omission_h1": omission_counts.value(),
        "old_causal_rule": old_counts.value(),
        "buffer_positive": buffer_counts.value(), "buffer_inverse": inverse_counts.value(),
        "constant_A": constant_a.value(), "constant_B": constant_b.value(),
        "time_alternation": time_alternation.value(),
        "main_balanced_accuracy": main_ba, "omission_balanced_accuracy": omission_ba,
        "causal_contrast": contrast, "action_gate": ACTION_GATE,
        "causal_contrast_gate": CAUSAL_CONTRAST,
        "main_error_ordinals": main_errors, "omission_error_ordinals": omission_errors,
        "numerically_ambiguous_ordinals": numerical_ambiguity,
        "omission_exact_ties": FORECAST_TRIALS,
        "max_two_path_arithmetic_error_bits": max_arithmetic_error.to_bits(),
        "forwards": total_forwards, "nca_steps_expected_from_tape": 5 * total_forwards,
        "field_initializations": 1, "field_clones": clones,
        "whole_organism_births": 0, "train_updates": main.readout.updates(),
        "frozen_weights_bits": frozen,
        "one_temporary_scalar_forecast_per_policy": true,
        "no_eval_feedback_or_nca_learning_or_whole_organism_proof": true,
    }));
}
