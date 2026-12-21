//! SOURCE PROPOSAL: paired current-cue H0 readback from one continuous field.
//! Branches are ephemeral Clone snapshots; only the main trajectory receives feedback.

use super::*;

const PAIRS: usize = 32;
const TOTAL_FORWARDS: usize = TRAIN_TRIALS + PAIRS * 4;
const CONTRAST_GUARD: f64 = 4e-12;

struct Branch {
    field: FieldCognition,
    state: Array1<f32>,
    tape: Vec<u32>,
    decision: ArmDecision,
}

fn input_for(cue: Action) -> Array1<f32> {
    let mut input = Array1::zeros(32);
    input[if cue == Action::A { 0 } else { 1 }] = 1.0;
    input
}

fn grid_bits(field: &FieldCognition) -> Vec<u32> {
    field.nca.grid.iter().map(|x| x.to_bits()).collect()
}

fn decide_state(readout: &mut CueReadout, state: &Array1<f32>) -> ArmDecision {
    let values = state.as_slice().expect("contiguous field readout");
    let witness = shadow(readout, values);
    let decision = readout.decide(values).expect("frozen readout decision");
    assert_eq!(decision.score.to_bits(), witness.score.to_bits());
    assert_eq!(decision.action,
               if decision.score >= 0.0 { Action::A } else { Action::B });
    ArmDecision { action: decision.action, score: decision.score, witness,
                  raw_bits: values.iter().map(|x| x.to_bits()).collect() }
}

fn branch(readout: &mut CueReadout, current_field: &FieldCognition, current_rng: &StdRng,
          cue: Action, settings: &Value, operators: &Value,
          initial_grid: &Array3<f32>, layout: (usize, usize, usize),
          prestate_grid: &[u32], frozen_weights: &[u64]) -> Branch {
    let mut field = current_field.clone();
    assert_eq!(grid_bits(&field), prestate_grid, "Clone changed numeric prestate");
    let mut rng = TapeRng { inner: current_rng.clone(), tape: Vec::new() };
    rng.begin();
    let state = field.forward(&input_for(cue), &mut rng);
    let tape = rng.finish();
    assert_eq!(state.len(), STATE_LEN);
    assert!(state.iter().all(|x| x.is_finite()));
    assert!(field.nca.grid.iter().all(|x| x.is_finite()));
    check_shape_and_identity(&field, initial_grid, layout);
    assert_eq!(active_settings(&field), *settings);
    assert_eq!(operator_bits(&field), *operators);
    assert!(!field.action_owner().is_bound());
    assert_eq!(field.action_forward_model_descriptor()[0], 0);
    let decision = decide_state(readout, &state);
    assert_eq!(readout.weight_bits(), frozen_weights,
               "branch decision changed frozen readout");
    assert_eq!(readout.updates(), TRAIN_TRIALS);
    Branch { field, state, tape, decision }
}

fn branch_json(branch: &Branch, true_cue: Action, updates: usize) -> Value {
    let w = &branch.decision.witness;
    json!({
        "raw_state_bits": &branch.decision.raw_bits,
        "norm_bits": w.norm.to_bits(),
        "normalized_features_bits": w.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "weights_before_bits": &w.weights_before_bits,
        "state_dot_bits": w.dot.to_bits(), "bias_bits": w.bias.to_bits(),
        "score_bits": branch.decision.score.to_bits(),
        "recomputed_score_bits": w.score.to_bits(),
        "action": name(branch.decision.action),
        "correct": branch.decision.action == true_cue,
        "score_tie": branch.decision.score == 0.0,
        "updates": updates, "branch_forwards": 1,
        "rng_tape_u32": &branch.tape,
    })
}

#[derive(Default)]
struct PairPatterns {
    both_correct: usize,
    both_a: usize,
    both_b: usize,
    reversed: usize,
    positive: usize,
    negative: usize,
    unresolved: usize,
    matched_main_errors: usize,
    main_h0_ties: usize,
}

#[test]
#[ignore = "requires one separately reviewed paired-cue build and native diagnostic"]
fn h0_paired_current_cue_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels")
            && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CUE_PAIR_DIAGNOSTIC").as_deref(),
               Ok("paired-current-cue-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CUE_PAIR_DIAGNOSTIC" |
                     "POLARIS_CUE_OUTPUT" | "POLARIS_FORWARD_MODEL" |
                     "POLARIS_CUE_PAIR_REFERENCE"));
        }
    }
    let output_name = std::env::var("POLARIS_CUE_OUTPUT").unwrap();
    let reference_name = std::env::var("POLARIS_CUE_PAIR_REFERENCE").unwrap();
    let output = Path::new(&output_name);
    let reference = Path::new(&reference_name);
    assert!(output.is_absolute() && output.is_dir());
    assert!(fs::read_dir(output).unwrap().next().is_none());
    let (old_initial, old_rows, old_outcome) = read_reference(reference);
    write_new(&output.join("START.json"), &json!({
        "schema": "h0-paired-current-cue-v1",
        "scope": "one_post_hoc_paired_current_cue_diagnostic",
        "train_trials": TRAIN_TRIALS, "h0_trials": PAIRS,
        "field_initializations": 1, "ephemeral_field_clones": PAIRS * 3,
        "independent_lives": 1, "whole_organism_births": 0,
        "forwards_max": TOTAL_FORWARDS, "nca_steps_max": TOTAL_FORWARDS * 5,
        "expected_u32_per_forward": EXPECTED_U32_PER_FORWARD,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED, "h0_seed": H0_SEED,
        "reference_path": reference_name,
        "contrast_guard": CONTRAST_GUARD,
        "not_independent_confirmation_or_memory_proof": true,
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
    let serialized_initial = serde_json::to_value(&field).unwrap();
    assert_eq!(serialized_initial, old_initial, "initial field differs from saved H0");
    let initial_grid = field.nca.grid.clone();
    let layout = (field.nca.n_identity_channels, field.nca.n_goal_channels,
                  field.nca.n_state_channels);
    let settings = active_settings(&field);
    let operators = operator_bits(&field);
    write_new(&output.join("INITIAL_FIELD.json"), &json!({
        "field": serialized_initial, "active_settings": &settings,
        "initial_grid_bits": grid_bits(&field),
    }));

    let mut main = Arm::new(field);
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut h0_rng = StdRng::seed_from_u64(H0_SEED);
    let mut trials = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut pairs = OpenOptions::new().write(true).create_new(true)
        .open(output.join("PAIRS.jsonl")).unwrap();
    let mut main_counts = Counts::default();
    let mut pair_counts = Counts::default();
    let mut patterns = PairPatterns::default();
    let mut deltas = Vec::with_capacity(PAIRS);
    let mut centers = Vec::with_capacity(PAIRS);
    let mut frozen_bits: Option<Vec<u64>> = None;
    let mut branch_forwards = 0usize;

    for ordinal in 0..ROWS {
        let training = ordinal < TRAIN_TRIALS;
        let mut trial = if training { Trial::draw(&mut train_rng) }
                        else { Trial::draw(&mut h0_rng) };
        let observed = trial.observation();
        let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
        let branches = if training { None } else {
            let frozen = frozen_bits.as_ref().expect("readout frozen after 128 train");
            assert_eq!(main.readout.weight_bits(), *frozen);
            let prestate_grid = grid_bits(&main.field);
            let before_rng = main.rng.inner.clone();
            let a = branch(&mut main.readout, &main.field, &main.rng.inner, Action::A,
                           &settings, &operators, &initial_grid, layout,
                           &prestate_grid, frozen);
            let b = branch(&mut main.readout, &main.field, &main.rng.inner, Action::B,
                           &settings, &operators, &initial_grid, layout,
                           &prestate_grid, frozen);
            let sham = branch(&mut main.readout, &main.field, &main.rng.inner, Action::A,
                              &settings, &operators, &initial_grid, layout,
                              &prestate_grid, frozen);
            branch_forwards += 3;
            assert_eq!(grid_bits(&main.field), prestate_grid,
                       "branch changed main pre-forward grid");
            // Compare copies only; this does not advance the main RNG.
            let mut before_probe = before_rng;
            let mut after_probe = main.rng.inner.clone();
            for _ in 0..EXPECTED_U32_PER_FORWARD {
                assert_eq!(before_probe.next_u32(), after_probe.next_u32(),
                           "branch changed main RNG state");
            }
            assert_eq!(a.tape, b.tape);
            assert_eq!(a.tape, sham.tape);
            assert_eq!(a.decision.raw_bits, sham.decision.raw_bits);
            assert_eq!(a.decision.score.to_bits(), sham.decision.score.to_bits());
            assert_eq!(a.decision.witness.weights_before_bits,
                       sham.decision.witness.weights_before_bits);
            assert_eq!(a.decision.witness.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                       sham.decision.witness.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(a.decision.action, sham.decision.action);
            assert_eq!(a.state.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                       sham.state.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(main.readout.weight_bits(), *frozen);
            Some((a, b, sham, prestate_grid))
        };
        let tape_main = main.advance(&observed, None);
        assert!(main.field.nca.grid.iter().all(|x| x.is_finite()));
        check_shape_and_identity(&main.field, &initial_grid, layout);
        assert_eq!(active_settings(&main.field), settings);
        assert_eq!(operator_bits(&main.field), operators);
        let decision_main = decide(&mut main);
        let (main_correct, label) = trial.evaluate(decision_main.action);
        let mut positive = Trial { cue: label, consumed: false };
        let mut negative = Trial { cue: label, consumed: false };
        assert!(positive.evaluate(buffer).0);
        assert!(!negative.evaluate(other(buffer)).0);
        assert_eq!(main_correct, decision_main.action == label);

        if let Some((a, b, sham, prestate_grid)) = branches {
            let frozen = frozen_bits.as_ref().unwrap();
            assert_eq!(main.readout.weight_bits(), *frozen);
            assert_eq!(a.tape, tape_main);
            let matched = if label == Action::A { &a } else { &b };
            assert_eq!(grid_bits(&matched.field), grid_bits(&main.field), "matched cue grid diverged");
            assert_eq!(decision_main.raw_bits, matched.decision.raw_bits);
            assert_eq!(decision_main.score.to_bits(), matched.decision.score.to_bits());
            assert_eq!(decision_main.witness.weights_before_bits,
                       matched.decision.witness.weights_before_bits);
            assert_eq!(decision_main.witness.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                       matched.decision.witness.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(decision_main.action, matched.decision.action);
            let mut pair_a = Trial { cue: Action::A, consumed: false };
            let mut pair_b = Trial { cue: Action::B, consumed: false };
            let correct_a = pair_a.evaluate(a.decision.action).0;
            let correct_b = pair_b.evaluate(b.decision.action).0;
            pair_counts.add(Action::A, a.decision.action);
            pair_counts.add(Action::B, b.decision.action);
            if correct_a && correct_b { patterns.both_correct += 1; }
            else if a.decision.action == Action::A && b.decision.action == Action::A {
                patterns.both_a += 1;
            } else if a.decision.action == Action::B && b.decision.action == Action::B {
                patterns.both_b += 1;
            } else { patterns.reversed += 1; }
            if !main_correct { patterns.matched_main_errors += 1; }
            if decision_main.score == 0.0 { patterns.main_h0_ties += 1; }
            let delta = a.decision.score - b.decision.score;
            let center = (a.decision.score + b.decision.score) / 2.0;
            assert!(delta.is_finite() && center.is_finite());
            deltas.push(delta);
            centers.push(center);
            if delta < -CONTRAST_GUARD { patterns.negative += 1; }
            else if delta.abs() <= CONTRAST_GUARD { patterns.unresolved += 1; }
            else { patterns.positive += 1; }
            let row = json!({
                "ordinal": ordinal, "label": name(label),
                "prestate_grid_bits": prestate_grid,
                "branch_A": branch_json(&a, Action::A, main.readout.updates()),
                "branch_B": branch_json(&b, Action::B, main.readout.updates()),
                "branch_A_sham": branch_json(&sham, Action::A, main.readout.updates()),
                "main": arm_json(&main, &decision_main, label),
                "rng_tape_main_u32": tape_main,
                "delta_bits": delta.to_bits(), "center_bits": center.to_bits(),
                "matched_main_error": !main_correct,
                "pattern": if correct_a && correct_b { "both_correct" }
                           else if a.decision.action == Action::A && b.decision.action == Action::A { "both_A" }
                           else if a.decision.action == Action::B && b.decision.action == Action::B { "both_B" }
                           else { "reversed" },
            });
            serde_json::to_writer(&mut pairs, &row).unwrap();
            pairs.write_all(b"\n").unwrap();
            pairs.flush().unwrap();
            main_counts.add(label, decision_main.action);
        } else {
            main.readout.feedback(label).unwrap();
        }
        old_reference(&old_rows[ordinal], ordinal, label, &main, &decision_main);
        let trial_row = json!({
            "ordinal": ordinal, "phase": if training { "train" } else { "evaluation" },
            "horizon": 0, "label": name(label),
            "main": arm_json(&main, &decision_main, label),
            "rng_tape_main_u32": tape_main,
        });
        serde_json::to_writer(&mut trials, &trial_row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
        if ordinal + 1 == TRAIN_TRIALS {
            main.readout.freeze().unwrap();
            frozen_bits = Some(main.readout.weight_bits());
        }
    }

    let frozen = frozen_bits.expect("readout trained and frozen");
    assert_eq!(main.forwards + branch_forwards, TOTAL_FORWARDS);
    assert_eq!(main.forwards, ROWS);
    assert_eq!(branch_forwards, PAIRS * 3);
    assert_eq!(main.readout.updates(), TRAIN_TRIALS);
    assert_eq!(main.readout.weight_bits(), frozen);
    assert_eq!(operator_bits(&main.field), operators);
    assert_eq!(active_settings(&main.field), settings);
    assert_eq!(old_outcome["actor_h0"], main_counts.value());
    let main_ba = main_counts.balanced_accuracy().expect("both main H0 classes");
    let pair_ba = pair_counts.balanced_accuracy().expect("paired A/B classes");
    assert!(main_ba < 0.75, "saved H0 failure not reproduced");
    assert_eq!(patterns.positive + patterns.negative + patterns.unresolved, PAIRS);
    assert_eq!(patterns.both_correct + patterns.both_a + patterns.both_b + patterns.reversed, PAIRS);
    assert_eq!((deltas.len(), centers.len()), (PAIRS, PAIRS));
    let delta_min = deltas.iter().copied().fold(f64::INFINITY, f64::min);
    let delta_max = deltas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let center_min = centers.iter().copied().fold(f64::INFINITY, f64::min);
    let center_max = centers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let status = if patterns.negative > 0 { "PAIRED_CUE_ORDER_REVERSAL" }
                 else if patterns.unresolved > 0 { "PAIRED_CUE_CONTRAST_UNRESOLVED" }
                 else if patterns.both_a + patterns.both_b > 0 {
                     "ORDER_PRESERVED_WITH_OFFSET_ERRORS"
                 } else { "ALL_PAIRED_CUES_CORRECT" };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "one_paired_current_cue_mechanistic_diagnostic",
        "main_h0": main_counts.value(), "paired_64": pair_counts.value(),
        "main_balanced_accuracy": main_ba, "paired_balanced_accuracy": pair_ba,
        "pair_patterns": {
            "both_correct": patterns.both_correct,
            "both_A": patterns.both_a, "both_B": patterns.both_b,
            "reversed": patterns.reversed,
            "positive_contrast": patterns.positive,
            "negative_contrast": patterns.negative,
            "unresolved_contrast": patterns.unresolved,
            "matched_main_errors": patterns.matched_main_errors,
            "main_h0_ties": patterns.main_h0_ties,
        },
        "delta_min_bits": delta_min.to_bits(), "delta_max_bits": delta_max.to_bits(),
        "center_min_bits": center_min.to_bits(), "center_max_bits": center_max.to_bits(),
        "frozen_readout_weights_bits": frozen,
        "forward_count": TOTAL_FORWARDS, "nca_steps_expected_from_tape": TOTAL_FORWARDS * 5,
        "field_initializations": 1, "ephemeral_field_clones": PAIRS * 3,
        "independent_lives": 1, "whole_organism_births": 0,
        "main_trace_matches_saved_H0": true, "A_sham_exact": true,
        "branch_and_main_rng_tapes_equal": true,
        "not_independent_confirmation_or_memory_proof": true,
    }));
}
