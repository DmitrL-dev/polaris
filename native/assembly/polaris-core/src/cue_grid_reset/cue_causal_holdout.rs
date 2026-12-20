//! One prospective H0 holdout of a causal, previous-state score difference.
//! The original CueReadout, FieldCognition and NCA implementations are unchanged.

use super::*;
#[path = "cue_causal_holdout/cue_h1_behavior.rs"]
mod h1_behavior;

const NEW_H0_SEED: u64 = 0x484F_4C44_3032_3031; // HOLD0201, fixed before execution.
const NUMERICAL_GUARD: f64 = 4e-12;
const TOTAL_FORWARDS: usize = TRAIN_TRIALS + 2 * H0_TRIALS;

// No cue, label, ordinal, clock, RNG or field borrow is held by this policy.
struct CausalCueRule { pre_score: Option<f64> }

impl CausalCueRule {
    fn new() -> Self { Self { pre_score: None } }

    fn begin(&mut self, readout: &mut CueReadout, pre: &[f32]) -> f64 {
        assert!(self.pre_score.is_none(), "causal begin requires an empty one-use slot");
        let score = readout.decide(pre).expect("frozen pre-state readout").score;
        assert!(score.is_finite());
        self.pre_score = Some(score);
        score
    }

    fn act(&mut self, readout: &mut CueReadout, post: &[f32]) -> (Action, f64, f64) {
        let pre = self.pre_score.take().expect("causal act requires one prior begin");
        let post_score = readout.decide(post).expect("frozen post-state readout").score;
        let difference = post_score - pre;
        assert!(post_score.is_finite() && difference.is_finite());
        (if difference >= 0.0 { Action::A } else { Action::B }, post_score, difference)
    }

    fn clear(&self) { assert!(self.pre_score.is_none(), "unconsumed pre-score"); }
}

fn raw_bits(state: &[f32]) -> Vec<u32> { state.iter().map(|x| x.to_bits()).collect() }

fn readout_json(decision: &ArmDecision, updates: usize, label: Action,
                forwards: usize) -> Value {
    let witness = &decision.witness;
    json!({
        "raw_state_bits": &decision.raw_bits,
        "norm_bits": witness.norm.to_bits(),
        "normalized_features_bits": witness.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "weights_before_bits": &witness.weights_before_bits,
        "state_dot_bits": witness.dot.to_bits(), "bias_bits": witness.bias.to_bits(),
        "score_bits": decision.score.to_bits(),
        "recomputed_score_bits": witness.score.to_bits(),
        "action": name(decision.action), "correct": decision.action == label,
        "score_tie": decision.score == 0.0, "updates": updates, "forwards": forwards,
    })
}

fn sampled_rng_equal(before: &StdRng, after: &StdRng) {
    let mut left = before.clone();
    let mut right = after.clone();
    for _ in 0..EXPECTED_U32_PER_FORWARD {
        assert_eq!(left.next_u32(), right.next_u32(),
                   "pre-readout changed continuing FIELD RNG");
    }
}

#[test]
#[ignore = "one separately reviewed prospective H0 source/build/native packet"]
fn h0_causal_previous_state_holdout_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels")
            && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CAUSAL_H0_DIAGNOSTIC").as_deref(),
               Ok("previous-state-holdout-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CAUSAL_H0_DIAGNOSTIC" |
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
        "schema": "h0-causal-previous-state-holdout-v1",
        "train_trials": TRAIN_TRIALS, "h0_trials": H0_TRIALS,
        "field_initializations": 1, "field_clones": 1,
        "whole_organism_births": 0, "forwards_max": TOTAL_FORWARDS,
        "nca_steps_max": 5 * TOTAL_FORWARDS,
        "expected_u32_per_forward": EXPECTED_U32_PER_FORWARD,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED,
        "new_h0_seed": NEW_H0_SEED, "numerical_guard": NUMERICAL_GUARD,
        "reference_path": reference_name,
        "one_prospective_sequence_no_h1_or_seed_search": true,
        "not_whole_organism_memory_or_nca_learning_proof": true,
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
    assert_eq!(initial, old_initial, "initial field differs from saved H0");
    let initial_grid = field.nca.grid.clone();
    let layout = (field.nca.n_identity_channels, field.nca.n_goal_channels,
                  field.nca.n_state_channels);
    let settings = active_settings(&field);
    let operators = operator_bits(&field);
    write_new(&output.join("INITIAL_FIELD.json"), &json!({
        "field": initial, "active_settings": &settings,
        "initial_grid_bits": field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    }));

    let mut main = Arm::new(field);
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut trials = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut previous_label: Option<Action> = None;
    for ordinal in 0..TRAIN_TRIALS {
        let mut trial = Trial::draw(&mut train_rng);
        let observed = trial.observation();
        let tape = main.advance(&observed, None);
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
            "label": name(label), "repeat_previous_cue": previous_label.map(|x| x == label),
            "main": readout_json(&decision, main.readout.updates(), label, main.forwards),
            "pre": Value::Null, "sham": Value::Null, "causal": Value::Null,
            "rng_tape_main_u32": tape,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
        previous_label = Some(label);
    }
    main.readout.freeze().unwrap();
    let frozen = main.readout.weight_bits();
    assert_eq!(frozen.len(), STATE_LEN + 1);
    let mut sham = Arm::new(main.field.clone());
    sham.rng = TapeRng { inner: main.rng.inner.clone(), tape: Vec::new() };
    assert_eq!(main.field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
               sham.field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let mut policy = CausalCueRule::new();
    let mut h0_rng = StdRng::seed_from_u64(NEW_H0_SEED);
    let mut new_counts = Counts::default();
    let mut old_counts = Counts::default();
    let mut constant_b = Counts::default();
    let mut buffer_counts = Counts::default();
    let mut numerical_ambiguity = 0usize;
    let mut repeat = 0usize;
    let mut change = 0usize;
    let mut max_arithmetic_error = 0.0_f64;

    for ordinal in TRAIN_TRIALS..ROWS {
        assert_eq!(main.readout.weight_bits(), frozen);
        let grid_before = main.field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let rng_before = main.rng.inner.clone();
        let pre_state = main.field.nca.read_state_only();
        let pre_values = pre_state.as_slice().expect("contiguous pre-state");
        assert_eq!(raw_bits(pre_values), raw_bits(main.state.as_slice().unwrap()),
                   "pre-state is not previous main post-state");
        let pre_witness = shadow(&main.readout, pre_values);
        let pre_score = policy.begin(&mut main.readout, pre_values);
        assert_eq!(pre_score.to_bits(), pre_witness.score.to_bits());
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(main.field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   grid_before, "pre-readout changed field");
        sampled_rng_equal(&rng_before, &main.rng.inner);

        // The new current cue is obtained only after begin consumed the prior state.
        let mut trial = Trial::draw(&mut h0_rng);
        let observed = trial.observation();
        let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
        let tape_main = main.advance(&observed, None);
        let tape_sham = sham.advance(&observed, None);
        assert_eq!(tape_main, tape_sham);
        assert_eq!(raw_bits(main.state.as_slice().unwrap()),
                   raw_bits(sham.state.as_slice().unwrap()));
        let grid_main = main.field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let grid_sham = sham.field.nca.grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(grid_main, grid_sham, "main/sham complete numeric grids differ");
        for arm in [&main, &sham] {
            check_shape_and_identity(&arm.field, &initial_grid, layout);
            assert_eq!(active_settings(&arm.field), settings);
            assert_eq!(operator_bits(&arm.field), operators);
        }
        let post_values = main.state.as_slice().unwrap();
        let post_witness = shadow(&main.readout, post_values);
        let (new_action, post_score, new_score) = policy.act(&mut main.readout, post_values);
        policy.clear();
        assert_eq!(post_score.to_bits(), post_witness.score.to_bits());
        let old_action = if post_score >= 0.0 { Action::A } else { Action::B };
        let old_decision = ArmDecision { action: old_action, score: post_score,
            witness: post_witness, raw_bits: raw_bits(post_values) };
        let sham_witness = shadow(&main.readout, sham.state.as_slice().unwrap());
        assert_eq!(sham_witness.score.to_bits(), post_score.to_bits());
        assert_eq!(sham_witness.weights_before_bits, frozen);
        let (correct, label) = trial.evaluate(new_action);
        let mut positive = Trial { cue: label, consumed: false };
        let mut negative = Trial { cue: label, consumed: false };
        assert!(positive.evaluate(buffer).0);
        assert!(!negative.evaluate(other(buffer)).0);
        assert_eq!(correct, new_action == label);
        let same_previous = previous_label.expect("train has a last cue") == label;
        if same_previous { repeat += 1; } else { change += 1; }
        previous_label = Some(label);
        new_counts.add(label, new_action);
        old_counts.add(label, old_action);
        constant_b.add(label, Action::B);
        buffer_counts.add(label, buffer);
        if new_score.abs() <= NUMERICAL_GUARD { numerical_ambiguity += 1; }
        let weights = frozen.iter().map(|bits| f64::from_bits(*bits)).collect::<Vec<_>>();
        let alt = weights[..STATE_LEN].iter()
            .zip(old_decision.witness.features.iter().zip(pre_witness.features.iter()))
            .map(|(weight, (post, pre))| weight * (post - pre)).sum::<f64>();
        let error = (new_score - alt).abs();
        assert!(alt.is_finite() && error.is_finite() && error <= 2e-12,
                "two arithmetic paths differ");
        max_arithmetic_error = max_arithmetic_error.max(error);
        assert_eq!(main.readout.weight_bits(), frozen);
        assert_eq!(main.readout.updates(), TRAIN_TRIALS);
        let row = json!({
            "ordinal": ordinal, "phase": "evaluation", "horizon": 0,
            "label": name(label), "repeat_previous_cue": same_previous,
            "pre": {
                "raw_state_bits": raw_bits(pre_values),
                "norm_bits": pre_witness.norm.to_bits(),
                "normalized_features_bits": pre_witness.features.iter()
                    .map(|x| x.to_bits()).collect::<Vec<_>>(),
                "weights_before_bits": &pre_witness.weights_before_bits,
                "state_dot_bits": pre_witness.dot.to_bits(),
                "bias_bits": pre_witness.bias.to_bits(),
                "score_bits": pre_score.to_bits(),
            },
            "main": readout_json(&old_decision, main.readout.updates(), label, main.forwards),
            "sham": {
                "raw_state_bits": raw_bits(sham.state.as_slice().unwrap()),
                "score_bits": sham_witness.score.to_bits(),
                "weights_before_bits": &sham_witness.weights_before_bits,
                "forwards": sham.forwards,
            },
            "causal": {
                "score_pre_bits": pre_score.to_bits(),
                "score_post_bits": post_score.to_bits(),
                "score_new_bits": new_score.to_bits(),
                "second_arithmetic_bits": alt.to_bits(),
                "arithmetic_error_bits": error.to_bits(),
                "action": name(new_action), "correct": correct,
                "exact_tie": new_score == 0.0,
                "numerically_ambiguous": new_score.abs() <= NUMERICAL_GUARD,
            },
            "old_action": name(old_action), "constant_B_action": "B",
            "current_cue_buffer_action": name(buffer),
            "rng_tape_main_u32": tape_main, "rng_tape_sham_u32": tape_sham,
            "grid_main_bits": grid_main, "grid_sham_bits": grid_sham,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
    }
    policy.clear();
    assert_eq!(main.forwards, ROWS);
    assert_eq!(sham.forwards, H0_TRIALS);
    assert_eq!(main.forwards + sham.forwards, TOTAL_FORWARDS);
    assert_eq!(main.readout.weight_bits(), frozen);
    assert_eq!(repeat + change, H0_TRIALS);
    assert_eq!(buffer_counts.confusion, [[buffer_counts.confusion[0][0], 0],
                                        [0, buffer_counts.confusion[1][1]]]);
    let new_ba = new_counts.balanced_accuracy();
    let old_ba = old_counts.balanced_accuracy();
    let status = if new_ba.is_none() {
        "INCONCLUSIVE_CLASS_COVERAGE"
    } else if numerical_ambiguity > 0 {
        "INCONCLUSIVE_NUMERICAL_MARGIN"
    } else if new_ba.unwrap() >= 0.75 {
        "H0_HELDOUT_GATE_PASSED"
    } else {
        "H0_HELDOUT_BELOW_GATE"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "one_prospective_component_H0_trajectory",
        "field_initializations": 1, "field_clones": 1,
        "whole_organism_births": 0, "forwards": TOTAL_FORWARDS,
        "nca_steps_expected_from_tape": 5 * TOTAL_FORWARDS,
        "train_updates": main.readout.updates(), "frozen_weights_bits": frozen,
        "causal_h0": new_counts.value(), "old_head_h0": old_counts.value(),
        "constant_B_h0": constant_b.value(),
        "current_cue_buffer_h0": buffer_counts.value(),
        "causal_balanced_accuracy": new_ba, "old_head_balanced_accuracy": old_ba,
        "numerically_ambiguous_rows": numerical_ambiguity,
        "max_two_path_arithmetic_error_bits": max_arithmetic_error.to_bits(),
        "cue_repeat_previous": repeat, "cue_change_previous": change,
        "one_temporary_scalar_pre_score": true,
        "not_memory_or_whole_organism_or_nca_learning_proof": true,
    }));
}
