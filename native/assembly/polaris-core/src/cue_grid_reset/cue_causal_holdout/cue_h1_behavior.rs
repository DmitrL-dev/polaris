//! One prospective H1 component trial. The accepted causal policy is reused unchanged.
//! Only the previous cue differs between main and omission; both end on zero input.

use super::*;
#[path = "cue_h1_behavior/cue_h1_forecast.rs"]
mod forecast;

const H1_SEED: u64 = 0x4831_4E45_5530_3031; // H1NEU001, fixed before any H1 draw.
const H1_TRIALS: usize = 32;
const TOTAL_H1_FORWARDS: usize = TRAIN_TRIALS + 4 * H1_TRIALS;
const ACTION_GATE: f64 = 0.75;
const CAUSAL_CONTRAST: f64 = 0.125;

fn bits(values: impl Iterator<Item = f32>) -> Vec<u32> {
    values.map(f32::to_bits).collect()
}

fn grid_bits(field: &FieldCognition) -> Vec<u32> {
    bits(field.nca.grid.iter().copied())
}

fn field_step(field: &mut FieldCognition, rng: &mut TapeRng,
              input: &Array1<f32>) -> (Array1<f32>, Vec<u32>, Vec<u32>) {
    assert_eq!(input.len(), 32);
    assert!(input.iter().all(|x| x.is_finite()));
    rng.begin();
    let state = field.forward(input, rng);
    let tape = rng.finish();
    assert_eq!(state.len(), STATE_LEN);
    assert!(state.iter().all(|x| x.is_finite()));
    assert_eq!(field.settle_steps, 5);
    assert_eq!(field.input_gain.to_bits(), 0.35_f32.to_bits());
    assert!(field.nca.gpu_disabled);
    assert!(!field.action_owner().is_bound());
    assert_eq!(field.action_forward_model_descriptor()[0], 0);
    (state, tape, grid_bits(field))
}

fn main_step(main: &mut Arm, input: &Array1<f32>) -> (Vec<u32>, Vec<u32>) {
    assert!(main.forwards < TRAIN_TRIALS + 2 * H1_TRIALS);
    let (state, tape, grid) = field_step(&mut main.field, &mut main.rng, input);
    main.state = state;
    main.forwards += 1;
    (tape, grid)
}

fn state_evidence(state: &Array1<f32>, grid: &[u32], readout: &CueReadout) -> Value {
    let witness = shadow(readout, state.as_slice().expect("contiguous field state"));
    json!({
        "raw_state_bits": bits(state.iter().copied()), "full_grid_bits": grid,
        "norm_bits": witness.norm.to_bits(),
        "normalized_features_bits": witness.features.iter()
            .map(|x| x.to_bits()).collect::<Vec<_>>(),
        "weights_before_bits": witness.weights_before_bits,
        "state_dot_bits": witness.dot.to_bits(), "bias_bits": witness.bias.to_bits(),
        "shadow_score_bits": witness.score.to_bits(),
    })
}

fn alternate_difference(pre: &Shadow, post: &Shadow, weights_bits: &[u64],
                        recorded: f64) -> (f64, f64) {
    let alternate = weights_bits[..STATE_LEN].iter()
        .zip(post.features.iter().zip(pre.features.iter()))
        .map(|(weight, (after, before))|
             f64::from_bits(*weight) * (after - before)).sum::<f64>();
    let error = (recorded - alternate).abs();
    assert!(alternate.is_finite() && error.is_finite() && error <= 2e-12,
            "two fixed-coefficient arithmetic paths differ");
    if recorded.abs() > NUMERICAL_GUARD {
        assert_eq!(recorded >= 0.0, alternate >= 0.0,
                   "non-ambiguous sign differs between arithmetic paths");
    }
    (alternate, error)
}

#[test]
#[ignore = "one separately reviewed prospective H1 component packet"]
fn h1_causal_one_neutral_forward_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels")
            && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CAUSAL_H1_DIAGNOSTIC").as_deref(),
               Ok("one-neutral-forward-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CAUSAL_H1_DIAGNOSTIC" |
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
        "schema": "h1-causal-one-neutral-forward-v1",
        "train_trials": TRAIN_TRIALS, "h1_trials": H1_TRIALS,
        "field_initializations": 1, "field_clones": H1_TRIALS,
        "whole_organism_births": 0, "forwards_max": TOTAL_H1_FORWARDS,
        "nca_steps_max": 5 * TOTAL_H1_FORWARDS,
        "expected_u32_per_forward": EXPECTED_U32_PER_FORWARD,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED,
        "h1_seed": H1_SEED, "numerical_guard": NUMERICAL_GUARD,
        "action_gate": ACTION_GATE, "causal_contrast": CAUSAL_CONTRAST,
        "reference_path": reference_name,
        "one_fixed_sequence_no_seed_search_or_higher_horizon": true,
        "not_whole_organism_or_nca_learning_proof": true,
    }));

    let mut field = FieldCognition::new(4, 32, 0.5);
    field.nca.unfold_rule_from_soul(&[55_u8; 32]);
    field.nca.gpu_disabled = true;
    field.settle_steps = 5;
    field.input_gain = 0.35;
    assert_eq!((field.nca.height, field.nca.width, field.nca.n_state_channels), (4, 4, 32));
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
    let mut h1_rng = StdRng::seed_from_u64(H1_SEED);
    let neutral = Array1::<f32>::zeros(32);
    assert!(neutral.iter().all(|value| value.to_bits() == 0.0_f32.to_bits()));
    let mut trials = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut total_forwards = 0usize;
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
            "omission": Value::Null, "causal": Value::Null,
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
    assert_eq!(json!(&frozen), old_rows[TRAIN_TRIALS]["weights_before_bits"],
               "frozen readout differs from accepted N ordinal 128");
    assert_eq!(main.forwards, TRAIN_TRIALS);
    let mut main_policy = CausalCueRule::new();
    let mut omission_policy = CausalCueRule::new();
    let mut main_counts = Counts::default();
    let mut omission_counts = Counts::default();
    let mut buffer_counts = Counts::default();
    let mut inverse_counts = Counts::default();
    let mut constant_a = Counts::default();
    let mut constant_b = Counts::default();
    let mut time_alternation = Counts::default();
    let mut main_errors = Vec::new();
    let mut omission_errors = Vec::new();
    let mut numerically_ambiguous = Vec::new();
    let mut max_arithmetic_error = 0.0_f64;
    let mut clones = 0usize;

    for ordinal in TRAIN_TRIALS..TRAIN_TRIALS + H1_TRIALS {
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(main.readout.updates(), TRAIN_TRIALS);
        let pre_grid = grid_bits(&main.field);
        let rng_before = main.rng.inner.clone();
        let pre_state = main.field.nca.read_state_only(); // No forward or new sensor input.
        assert_eq!(raw_bits(pre_state.as_slice().unwrap()),
                   raw_bits(main.state.as_slice().unwrap()),
                   "pre-state is not previous main terminal post-state");
        let mut omitted_field = main.field.clone();
        clones += 1;
        let mut omitted_rng = TapeRng { inner: rng_before.clone(), tape: Vec::new() };
        assert_eq!(grid_bits(&omitted_field), pre_grid);
        assert_eq!(active_settings(&omitted_field), settings);
        assert_eq!(operator_bits(&omitted_field), operators);
        let pre_shadow = shadow(&main.readout, pre_state.as_slice().unwrap());
        let pre_main = main_policy.begin(&mut main.readout, pre_state.as_slice().unwrap());
        let pre_omit = omission_policy.begin(&mut main.readout, pre_state.as_slice().unwrap());
        assert_eq!(pre_main.to_bits(), pre_omit.to_bits());
        assert_eq!(pre_main.to_bits(), pre_shadow.score.to_bits());
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(grid_bits(&main.field), pre_grid);
        sampled_rng_equal(&rng_before, &main.rng.inner);
        assert_eq!(main.forwards, TRAIN_TRIALS + 2 * (ordinal - TRAIN_TRIALS));

        // No H1 cue has been drawn before both one-use policies captured pre-state.
        let mut trial = Trial::draw(&mut h1_rng);
        let observed = trial.observation();
        let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
        let (tape_main_cue, grid_main_cue) = main_step(&mut main, &observed);
        total_forwards += 1;
        let main_cue_state = main.state.clone();
        let clock_main_cue = total_forwards;
        let (tape_main_neutral, grid_main_post) = main_step(&mut main, &neutral);
        total_forwards += 1;
        let clock_main_post = total_forwards;
        let (omit_cue_state, tape_omit_first, grid_omit_first) =
            field_step(&mut omitted_field, &mut omitted_rng, &neutral);
        total_forwards += 1;
        let clock_omit_first = total_forwards;
        let (omit_post_state, tape_omit_second, grid_omit_post) =
            field_step(&mut omitted_field, &mut omitted_rng, &neutral);
        total_forwards += 1;
        let clock_omit_post = total_forwards;
        assert_eq!(tape_main_cue, tape_omit_first);
        assert_eq!(tape_main_neutral, tape_omit_second);
        for field in [&main.field, &omitted_field] {
            check_shape_and_identity(field, &initial_grid, layout);
            assert_eq!(active_settings(field), settings);
            assert_eq!(operator_bits(field), operators);
        }
        let main_post = main.state.as_slice().unwrap();
        let omit_post = omit_post_state.as_slice().unwrap();
        let main_shadow = shadow(&main.readout, main_post);
        let omit_shadow = shadow(&main.readout, omit_post);
        let (main_action, main_post_score, main_score) =
            main_policy.act(&mut main.readout, main_post);
        let (omit_action, omit_post_score, omit_score) =
            omission_policy.act(&mut main.readout, omit_post);
        main_policy.clear();
        omission_policy.clear();
        assert_eq!(main_post_score.to_bits(), main_shadow.score.to_bits());
        assert_eq!(omit_post_score.to_bits(), omit_shadow.score.to_bits());
        let (main_alt, main_error) =
            alternate_difference(&pre_shadow, &main_shadow, &frozen, main_score);
        let (omit_alt, omit_error) =
            alternate_difference(&pre_shadow, &omit_shadow, &frozen, omit_score);
        max_arithmetic_error = max_arithmetic_error.max(main_error).max(omit_error);
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(main.readout.updates(), TRAIN_TRIALS);

        // The evaluator reveals the label only after both frozen-policy actions.
        let (main_correct, label) = trial.evaluate(main_action);
        let mut positive = Trial { cue: label, consumed: false };
        let mut negative = Trial { cue: label, consumed: false };
        assert!(positive.evaluate(buffer).0);
        assert!(!negative.evaluate(other(buffer)).0);
        assert_eq!(main_correct, main_action == label);
        main_counts.add(label, main_action);
        omission_counts.add(label, omit_action);
        buffer_counts.add(label, buffer);
        inverse_counts.add(label, other(buffer));
        constant_a.add(label, Action::A);
        constant_b.add(label, Action::B);
        let time_action = if ordinal & 1 == 0 { Action::A } else { Action::B };
        time_alternation.add(label, time_action);
        if main_action != label { main_errors.push(ordinal); }
        if omit_action != label { omission_errors.push(ordinal); }
        if main_score.abs() <= NUMERICAL_GUARD || omit_score.abs() <= NUMERICAL_GUARD {
            numerically_ambiguous.push(ordinal);
        }
        let row = json!({
            "ordinal": ordinal, "phase": "evaluation", "horizon": 1,
            "label": name(label),
            "sensor_main_cue_bits": bits(observed.iter().copied()),
            "sensor_main_neutral_bits": bits(neutral.iter().copied()),
            "sensor_omission_first_bits": bits(neutral.iter().copied()),
            "sensor_omission_final_bits": bits(neutral.iter().copied()),
            "pre": state_evidence(&pre_state, &pre_grid, &main.readout),
            "intermediate": {
                "main_after_cue": state_evidence(&main_cue_state, &grid_main_cue, &main.readout),
                "omission_after_zero": state_evidence(&omit_cue_state, &grid_omit_first, &main.readout),
            },
            "main": state_evidence(&main.state, &grid_main_post, &main.readout),
            "omission": state_evidence(&omit_post_state, &grid_omit_post, &main.readout),
            "causal": {
                "pre_score_bits": pre_main.to_bits(),
                "main_post_score_bits": main_post_score.to_bits(),
                "omission_post_score_bits": omit_post_score.to_bits(),
                "main_score_bits": main_score.to_bits(),
                "omission_score_bits": omit_score.to_bits(),
                "main_alternate_score_bits": main_alt.to_bits(),
                "omission_alternate_score_bits": omit_alt.to_bits(),
                "main_arithmetic_error_bits": main_error.to_bits(),
                "omission_arithmetic_error_bits": omit_error.to_bits(),
                "main_action": name(main_action), "omission_action": name(omit_action),
                "main_correct": main_correct, "omission_correct": omit_action == label,
                "main_exact_tie": main_score == 0.0,
                "omission_exact_tie": omit_score == 0.0,
                "main_ambiguous": main_score.abs() <= NUMERICAL_GUARD,
                "omission_ambiguous": omit_score.abs() <= NUMERICAL_GUARD,
            },
            "controls": {
                "buffer_action": name(buffer), "inverse_buffer_action": name(other(buffer)),
                "constant_A_action": "A", "constant_B_action": "B",
                "time_alternation_action": name(time_action),
            },
            "rng_tapes": {
                "main_cue_u32": tape_main_cue, "main_neutral_u32": tape_main_neutral,
                "omission_first_u32": tape_omit_first,
                "omission_final_u32": tape_omit_second,
            },
            "clocks": {
                "main_after_cue": clock_main_cue, "main_after_neutral": clock_main_post,
                "omission_after_first_zero": clock_omit_first,
                "omission_after_final_zero": clock_omit_post,
                "main_arm_forwards": main.forwards,
            },
            "frozen_weights_bits": &frozen,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
    }

    assert_eq!(main.forwards, TRAIN_TRIALS + 2 * H1_TRIALS);
    assert_eq!(total_forwards, TOTAL_H1_FORWARDS);
    assert_eq!(clones, H1_TRIALS);
    assert_eq!(main.readout.weight_bits(), frozen);
    assert_eq!(main.readout.updates(), TRAIN_TRIALS);
    assert_eq!(buffer_counts.confusion[0][1] + buffer_counts.confusion[1][0], 0);
    assert_eq!(inverse_counts.confusion[0][0] + inverse_counts.confusion[1][1], 0);
    let main_ba = main_counts.balanced_accuracy();
    let omission_ba = omission_counts.balanced_accuracy();
    let contrast = main_ba.zip(omission_ba).map(|(a, b)| a - b);
    let status = if main_ba.is_none() || omission_ba.is_none() {
        "INCONCLUSIVE_CLASS_COVERAGE"
    } else if !numerically_ambiguous.is_empty() {
        "INCONCLUSIVE_NUMERICAL_MARGIN"
    } else if main_ba.unwrap() < ACTION_GATE {
        "H1_BELOW_ACTION_GATE"
    } else if contrast.unwrap() < CAUSAL_CONTRAST {
        "H1_ACTION_GATE_PASSED_CAUSAL_CONTRAST_NOT_QUALIFIED"
    } else {
        "H1_USEFUL_CUE_TRACE_DIAGNOSTIC"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "one_prospective_component_H1_trajectory",
        "main_h1": main_counts.value(), "omission_h1": omission_counts.value(),
        "buffer_positive": buffer_counts.value(), "buffer_inverse": inverse_counts.value(),
        "constant_A": constant_a.value(), "constant_B": constant_b.value(),
        "time_alternation": time_alternation.value(),
        "main_balanced_accuracy": main_ba, "omission_balanced_accuracy": omission_ba,
        "causal_contrast": contrast, "action_gate": ACTION_GATE,
        "causal_contrast_gate": CAUSAL_CONTRAST,
        "main_error_ordinals": main_errors, "omission_error_ordinals": omission_errors,
        "numerically_ambiguous_ordinals": numerically_ambiguous,
        "max_two_path_arithmetic_error_bits": max_arithmetic_error.to_bits(),
        "forwards": total_forwards, "nca_steps_expected_from_tape": 5 * total_forwards,
        "field_initializations": 1, "field_clones": clones,
        "whole_organism_births": 0, "train_updates": main.readout.updates(),
        "frozen_weights_bits": frozen,
        "one_temporary_scalar_pre_score_per_policy": true,
        "no_eval_feedback_or_nca_learning_or_whole_organism_proof": true,
    }));
}
