//! REWARD01 source proposal, not compiled or executed.
//! Protocol SHA256 cd682056f71a0f3a8f81aba6c1098ccd5f2103a27c63410fadf9d10bac424063.

use super::*;
#[path = "cue_reward_feedback/learner.rs"]
mod learner;
use learner::{RewardDecision, RewardReadout, REWARD_RATE, REWARD_BASELINE, DELTA_FLOOR};

const REWARD_TRAIN: usize = 256;
const REWARD_EVAL: usize = 64;
const REWARD_ROWS: usize = REWARD_TRAIN + REWARD_EVAL;
const REWARD_FORWARDS: usize = 4 * REWARD_TRAIN + 6 * REWARD_EVAL;
const REWARD_CLONES: usize = REWARD_ROWS + REWARD_EVAL;
const REWARD_MAPPING_SEED: u64 = 0x524D_4150_3030_3031;
const REWARD_TRAIN_CUE_SEED: u64 = 0x5254_5241_494E_3031;
const REWARD_EVAL_CUE_SEED: u64 = 0x5245_5641_4C30_3031;
const REWARD_POLICY_SEED: u64 = 0x5241_4354_3030_3031;
const REWARD_TRAIN_TASK_SEED: u64 = 0x5254_5257_4430_3031;
const REWARD_EVAL_TASK_SEED: u64 = 0x5245_5257_4430_3031;
const REWARD_SHAM_SEED: u64 = 0x5253_4841_4D30_3031;
const REWARD_GATE: f64 = 0.75;
const REWARD_CONTRAST: f64 = 0.125;
const HEAD_NAMES: [&str; 3] = ["L", "S", "Z"];

fn uniform53(rng: &mut StdRng) -> f64 {
    ((rng.next_u64() >> 11) as f64) / 9_007_199_254_740_992.0
}

fn action_index(action: Action) -> usize {
    if action == Action::A { 0 } else { 1 }
}

fn hidden_target(cue: Action, reverse: bool) -> Action {
    if reverse { other(cue) } else { cue }
}

fn expected_reward(action: Action, target: Action) -> f64 {
    if action == target { 0.8 } else { 0.2 }
}

fn bit64(values: impl Iterator<Item = f64>) -> Vec<u64> {
    values.map(f64::to_bits).collect()
}

struct Step {
    state: Array1<f32>, tape: Vec<u32>, grid: Vec<u32>,
}

impl Step {
    fn value(&self, clock: usize) -> Value {
        json!({"raw_state_bits": raw_bits(self.state.as_slice().unwrap()),
               "full_grid_bits": &self.grid, "rng_tape_u32": &self.tape,
               "global_forward_clock": clock})
    }
}

fn checked_step(field: &mut FieldCognition, rng: &mut TapeRng,
                input: &Array1<f32>, settings: &Value, operators: &Value,
                initial_grid: &Array3<f32>, layout: (usize, usize, usize)) -> Step {
    let (state, tape, grid) = field_step(field, rng, input);
    check_shape_and_identity(field, initial_grid, layout);
    assert_eq!(&active_settings(field), settings);
    assert_eq!(&operator_bits(field), operators);
    Step { state, tape, grid }
}

// Physical state has no CueReadout; there are exactly three reward heads.
struct RewardPhysical {
    field: FieldCognition, rng: TapeRng, state: Array1<f32>, forwards: usize,
}

impl RewardPhysical {
    fn new(field: FieldCognition) -> Self {
        Self { field, rng: TapeRng::new(), state: Array1::zeros(STATE_LEN), forwards: 0 }
    }

    fn step(&mut self, input: &Array1<f32>, settings: &Value, operators: &Value,
            initial_grid: &Array3<f32>, layout: (usize, usize, usize)) -> Step {
        assert!(self.forwards < 2 * REWARD_ROWS);
        let step = checked_step(&mut self.field, &mut self.rng, input,
                                settings, operators, initial_grid, layout);
        self.state = step.state.clone();
        self.forwards += 1;
        step
    }
}

#[derive(Default)]
struct RewardMetric {
    counts: Counts, actual_reward_sum: usize, expected_reward_sum: f64,
}

impl RewardMetric {
    fn add(&mut self, target: Action, action: Action, actual_reward: u8) {
        self.counts.add(target, action);
        self.actual_reward_sum += usize::from(actual_reward);
        self.expected_reward_sum += expected_reward(action, target);
    }

    fn value(&self) -> Value {
        let c = &self.counts.confusion;
        json!({"confusion_true_by_pred": c,
               "balanced_accuracy": self.counts.balanced_accuracy(),
               "true_A": c[0][0] + c[0][1], "true_B": c[1][0] + c[1][1],
               "predicted_A": c[0][0] + c[1][0],
               "predicted_B": c[0][1] + c[1][1],
               "correct": c[0][0] + c[1][1],
               "actual_reward_sum": self.actual_reward_sum,
               "expected_reward_sum": self.expected_reward_sum})
    }
}

fn decision_json(decision: &RewardDecision, weights_after: &[u64],
                 updates: usize, task_reward: u8, feedback_reward: Option<u8>,
                 target: Action) -> Value {
    json!({
        "action": name(decision.action), "correct": decision.action == target,
        "forecast_norm_bits": decision.forecast.norm.to_bits(),
        "forecast_features_bits": bit64(decision.forecast.values.iter().copied()),
        "post_norm_bits": decision.post.norm.to_bits(),
        "post_features_bits": bit64(decision.post.values.iter().copied()),
        "psi_bits": bit64(decision.psi.iter().copied()),
        "d_norm_bits": decision.d_norm.to_bits(),
        "exact_zero_d": decision.exact_zero,
        "small_nonzero_d": decision.small_nonzero,
        "weights_before_bits": &decision.weights_before_bits,
        "weights_after_bits": weights_after,
        "score_bits": decision.z.to_bits(), "p_bits": decision.p.to_bits(),
        "uniform_bits": decision.u.to_bits(),
        "task_reward": task_reward, "feedback_reward": feedback_reward,
        "updates_after": updates,
    })
}

#[test]
#[ignore = "one separately reviewed REWARD01 component packet"]
fn reward_feedback_component_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels")
            && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_REWARD_FEEDBACK").as_deref(), Ok("reward01-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_REWARD_FEEDBACK" |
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
    assert!(reference.is_absolute() && reference.is_dir());
    let old_initial: Value = serde_json::from_slice(
        &fs::read(reference.join("INITIAL_FIELD.json")).unwrap()).unwrap();

    write_new(&output.join("START.json"), &json!({
        "schema": "reward01-feedback-component-v1", "protocol_sha256":
            "cd682056f71a0f3a8f81aba6c1098ccd5f2103a27c63410fadf9d10bac424063",
        "train_trials": REWARD_TRAIN, "eval_trials": REWARD_EVAL,
        "forwards_max": REWARD_FORWARDS, "nca_steps_max": 5 * REWARD_FORWARDS,
        "field_clones": REWARD_CLONES,
        "temporary_frozen_head_clones": 3 * REWARD_EVAL,
        "field_initializations": 1,
        "whole_organism_births": 0, "reward_heads": HEAD_NAMES,
        "field_seed": FIELD_SEED, "mapping_seed": REWARD_MAPPING_SEED,
        "train_cue_seed": REWARD_TRAIN_CUE_SEED,
        "eval_cue_seed": REWARD_EVAL_CUE_SEED,
        "policy_uniform_seed": REWARD_POLICY_SEED,
        "train_task_reward_seed": REWARD_TRAIN_TASK_SEED,
        "eval_task_reward_seed": REWARD_EVAL_TASK_SEED,
        "sham_train_reward_seed": REWARD_SHAM_SEED,
        "rate": REWARD_RATE, "baseline": REWARD_BASELINE,
        "delta_floor": DELTA_FLOOR, "action_gate": REWARD_GATE,
        "gain_gate": REWARD_CONTRAST,
        "policy_uniform_draws": REWARD_ROWS,
        "task_reward_u53_draws_train": 2 * REWARD_TRAIN,
        "task_reward_u53_draws_eval": 2 * REWARD_EVAL,
        "sham_reward_u53_draws_train": REWARD_TRAIN,
        "sham_reward_u53_draws_eval": 0,
        "reference_path": reference_name,
        "actor_api_excludes_cue_target_mapping_and_reward_potentials": true,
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
        "operator_bits": &operators, "initial_grid_bits": grid_bits(&field),
    }));

    let mut main = RewardPhysical::new(field);
    let neutral = Array1::<f32>::zeros(32);
    let mut heads = [RewardReadout::new(), RewardReadout::new(), RewardReadout::new()];
    heads[2].freeze(); // Z is zero-weight and frozen before any trial.
    let mut mapping_rng = StdRng::seed_from_u64(REWARD_MAPPING_SEED);
    let mapping_reverse = mapping_rng.next_u32() & 1 != 0;
    let mut train_cue_rng = StdRng::seed_from_u64(REWARD_TRAIN_CUE_SEED);
    let mut eval_cue_rng = StdRng::seed_from_u64(REWARD_EVAL_CUE_SEED);
    let mut policy_rng = StdRng::seed_from_u64(REWARD_POLICY_SEED);
    let mut train_task_rng = StdRng::seed_from_u64(REWARD_TRAIN_TASK_SEED);
    let mut eval_task_rng = StdRng::seed_from_u64(REWARD_EVAL_TASK_SEED);
    let mut sham_rng = StdRng::seed_from_u64(REWARD_SHAM_SEED);
    let mut trials = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut events = OpenOptions::new().write(true).create_new(true)
        .open(output.join("POLICY_EVENTS.jsonl")).unwrap();
    let mut total_forwards = 0usize;
    let mut clone_count = 0usize;
    let mut head_clone_count = 0usize;
    let mut policy_draws = 0usize;
    let mut task_draws_train = 0usize;
    let mut task_draws_eval = 0usize;
    let mut sham_draws = 0usize;
    let mut main_exact_zero = 0usize;
    let mut main_small_nonzero = 0usize;
    let mut train_metrics: [RewardMetric; 3] = std::array::from_fn(|_| RewardMetric::default());
    let mut eval_metrics: [RewardMetric; 3] = std::array::from_fn(|_| RewardMetric::default());
    let mut omission_metrics: [RewardMetric; 3] = std::array::from_fn(|_| RewardMetric::default());
    let mut control_metrics: [RewardMetric; 5] = std::array::from_fn(|_| RewardMetric::default());

    for ordinal in 0..REWARD_ROWS {
        let training = ordinal < REWARD_TRAIN;
        if ordinal == REWARD_TRAIN {
            heads[0].freeze();
            heads[1].freeze();
            assert_eq!((heads[0].updates, heads[1].updates, heads[2].updates),
                       (REWARD_TRAIN, REWARD_TRAIN, 0));
            write_new(&output.join("FROZEN_POLICIES.json"), &json!({
                "ordinal": ordinal, "L_weights_bits": heads[0].weight_bits(),
                "S_weights_bits": heads[1].weight_bits(),
                "Z_weights_bits": heads[2].weight_bits(),
                "L_updates": heads[0].updates, "S_updates": heads[1].updates,
                "Z_updates": heads[2].updates,
            }));
        }
        assert_eq!(main.forwards, 2 * ordinal);
        for head in &heads { head.clear(); }
        let pre_grid = grid_bits(&main.field);
        let before_rng = main.rng.inner.clone();
        let mut forecast_field = main.field.clone();
        clone_count += 1;
        let mut forecast_rng = TapeRng { inner: before_rng.clone(), tape: Vec::new() };
        let forecast_first = checked_step(&mut forecast_field, &mut forecast_rng,
            &neutral, &settings, &operators, &initial_grid, layout);
        total_forwards += 1;
        let forecast_first_clock = total_forwards;
        let forecast_final = checked_step(&mut forecast_field, &mut forecast_rng,
            &neutral, &settings, &operators, &initial_grid, layout);
        total_forwards += 1;
        let forecast_final_clock = total_forwards;
        assert_eq!(grid_bits(&main.field), pre_grid);
        assert_eq!(active_settings(&main.field), settings);
        assert_eq!(operator_bits(&main.field), operators);
        sampled_rng_equal(&before_rng, &main.rng.inner);
        let forecast_slice = forecast_final.state.as_slice().unwrap();
        let baseline = heads[0].begin(forecast_slice);
        for head in &mut heads[1..] {
            let other_baseline = head.begin(forecast_slice);
            assert_eq!(bit64(other_baseline.values.iter().copied()),
                       bit64(baseline.values.iter().copied()));
        }
        let mut omitted_heads = if training { None } else {
            head_clone_count += 3;
            Some(heads.clone())
        };
        let mut omitted_field = if training { None } else {
            clone_count += 1;
            Some(main.field.clone())
        };
        let mut omitted_rng = if training { None } else {
            Some(TapeRng { inner: before_rng.clone(), tape: Vec::new() })
        };
        let uniform = uniform53(&mut policy_rng);
        policy_draws += 1;
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 5 * ordinal,
            "event": "forecast_ready", "forward_clock": forecast_final_clock,
            "policy_uniform_bits": uniform.to_bits(),
        }));

        // The cue is drawn only after all three forecast baselines are armed.
        let mut trial = if training { Trial::draw(&mut train_cue_rng) }
                        else { Trial::draw(&mut eval_cue_rng) };
        let observed = trial.observation();
        assert_eq!(observed.len(), 32);
        let sensor_cue = if observed[0].to_bits() == 1.0_f32.to_bits()
            && observed[1].to_bits() == 0.0_f32.to_bits() { Action::A }
            else if observed[0].to_bits() == 0.0_f32.to_bits()
                 && observed[1].to_bits() == 1.0_f32.to_bits() { Action::B }
            else { panic!("cue is not one-hot in the first two channels") };
        assert!(observed.iter().skip(2).all(|x| x.to_bits() == 0.0_f32.to_bits()));
        let buffer_action = hidden_target(sensor_cue, mapping_reverse);
        let control_actions = [buffer_action, other(buffer_action), Action::A, Action::B,
            if ordinal & 1 == 0 { Action::A } else { Action::B }];
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 5 * ordinal + 1,
            "event": "trial_drawn", "forward_clock": forecast_final_clock,
            "sensor_cue_bits": bits(observed.iter().copied()),
        }));
        let main_first = main.step(&observed, &settings, &operators,
                                   &initial_grid, layout);
        total_forwards += 1;
        let main_first_clock = total_forwards;
        let main_final = main.step(&neutral, &settings, &operators,
                                   &initial_grid, layout);
        total_forwards += 1;
        let main_final_clock = total_forwards;
        assert_eq!(main_first.tape, forecast_first.tape);
        assert_eq!(main_final.tape, forecast_final.tape);
        sampled_rng_equal(&forecast_rng.inner, &main.rng.inner);
        let omission = if let (Some(field), Some(rng)) =
            (omitted_field.as_mut(), omitted_rng.as_mut()) {
            let first = checked_step(field, rng, &neutral,
                &settings, &operators, &initial_grid, layout);
            total_forwards += 1;
            let first_clock = total_forwards;
            let final_step = checked_step(field, rng, &neutral,
                &settings, &operators, &initial_grid, layout);
            total_forwards += 1;
            let final_clock = total_forwards;
            assert_eq!(first.tape, forecast_first.tape);
            assert_eq!(final_step.tape, forecast_final.tape);
            assert_eq!(first.grid, forecast_first.grid);
            assert_eq!(final_step.grid, forecast_final.grid);
            assert_eq!(raw_bits(first.state.as_slice().unwrap()),
                       raw_bits(forecast_first.state.as_slice().unwrap()));
            assert_eq!(raw_bits(final_step.state.as_slice().unwrap()),
                       raw_bits(forecast_final.state.as_slice().unwrap()));
            sampled_rng_equal(&rng.inner, &forecast_rng.inner);
            Some((first, first_clock, final_step, final_clock))
        } else { None };
        let decisions: Vec<RewardDecision> = heads.iter_mut()
            .map(|head| head.act(main_final.state.as_slice().unwrap(), uniform)).collect();
        let omitted_decisions: Option<Vec<RewardDecision>> = omitted_heads.as_mut().map(|copy| {
            let state = omission.as_ref().unwrap().2.state.as_slice().unwrap();
            copy.iter_mut().map(|head| head.act(state, uniform)).collect()
        });
        for decision in decisions.iter().skip(1) {
            assert_eq!(decision.psi.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                       decisions[0].psi.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        if let Some(copy) = &omitted_decisions {
            for decision in copy {
                assert!(decision.exact_zero && !decision.small_nonzero);
                assert_eq!(decision.p.to_bits(), 0.5_f64.to_bits());
            }
        }
        if decisions[0].exact_zero { main_exact_zero += 1; }
        if decisions[0].small_nonzero { main_small_nonzero += 1; }
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 5 * ordinal + 2,
            "event": "actions_committed", "forward_clock": total_forwards,
            "L": name(decisions[0].action), "S": name(decisions[1].action),
            "Z": name(decisions[2].action),
            "omission": omitted_decisions.as_ref().map(|items|
                items.iter().map(|item| name(item.action)).collect::<Vec<_>>()),
            "controls": if training { Value::Null } else { json!({
                "known_mapping_buffer": name(control_actions[0]),
                "inverse_buffer": name(control_actions[1]),
                "constant_A": name(control_actions[2]),
                "constant_B": name(control_actions[3]),
                "time_alternation": name(control_actions[4]),
            })},
        }));

        // Evaluator-only mapping and potential outcomes are revealed after action commit.
        let cue = trial.cue;
        assert!(trial.evaluate(cue).0);
        let target = hidden_target(cue, mapping_reverse);
        assert_eq!(sensor_cue, cue);
        assert_eq!(control_actions[0], target);
        assert_eq!(control_actions[1], other(target));
        let task_rng = if training { &mut train_task_rng } else { &mut eval_task_rng };
        let reward_u_a = uniform53(task_rng);
        let reward_u_b = uniform53(task_rng);
        if training { task_draws_train += 2; } else { task_draws_eval += 2; }
        let task_rewards: [u8; 2] = [
            u8::from(reward_u_a < expected_reward(Action::A, target)),
            u8::from(reward_u_b < expected_reward(Action::B, target)),
        ];
        let actual: [u8; 3] = std::array::from_fn(|i|
            task_rewards[action_index(decisions[i].action)]);
        let sham_u = if training {
            sham_draws += 1;
            Some(uniform53(&mut sham_rng))
        } else { None };
        let sham_reward = sham_u.map(|u| u8::from(u < 0.5));
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 5 * ordinal + 3,
            "event": "rewards_recorded", "forward_clock": total_forwards,
            "cue": name(cue), "target": name(target),
            "mapping_reverse": mapping_reverse,
            "task_u_A_bits": reward_u_a.to_bits(),
            "task_u_B_bits": reward_u_b.to_bits(),
            "task_reward_A": task_rewards[0], "task_reward_B": task_rewards[1],
            "L_task_reward": actual[0], "S_task_reward": actual[1],
            "Z_task_reward": actual[2],
            "S_sham_train_u_bits": sham_u.map(f64::to_bits),
            "S_sham_train_reward": sham_reward,
        }));

        let mut after = Vec::with_capacity(3);
        if training {
            after.push(heads[0].feedback(actual[0]));
            after.push(heads[1].feedback(sham_reward.unwrap()));
            after.push(heads[2].weight_bits());
        } else {
            for head in &heads { after.push(head.weight_bits()); }
        }
        assert_eq!(heads[2].updates, 0);
        for head in &heads { head.clear(); }
        event_line(&mut events, &json!({
            "ordinal": ordinal, "event_index": 5 * ordinal + 4,
            "event": if training { "feedback_applied" } else { "frozen_no_update" },
            "forward_clock": total_forwards,
            "L_updates": heads[0].updates, "S_updates": heads[1].updates,
            "Z_updates": heads[2].updates,
            "L_reward_used_for_update": if training { Some(actual[0]) } else { None },
            "S_reward_used_for_update": sham_reward,
            "Z_reward_used_for_update": Value::Null,
        }));

        let head_values: Vec<Value> = (0..3).map(|i| decision_json(
            &decisions[i], &after[i], heads[i].updates,
            actual[i], if training {
                if i == 0 { Some(actual[0]) } else if i == 1 { sham_reward } else { None }
            } else { None }, target)).collect();
        let omission_values: Option<Vec<Value>> = omitted_decisions.as_ref().map(|items| {
            items.iter().enumerate().map(|(i, item)| decision_json(
                item, &omitted_heads.as_ref().unwrap()[i].weight_bits(),
                omitted_heads.as_ref().unwrap()[i].updates,
                task_rewards[action_index(item.action)], None, target)).collect()
        });
        if training {
            for i in 0..3 {
                train_metrics[i].add(target, decisions[i].action, actual[i]);
            }
        } else {
            for i in 0..3 {
                eval_metrics[i].add(target, decisions[i].action, actual[i]);
                omission_metrics[i].add(target, omitted_decisions.as_ref().unwrap()[i].action,
                    task_rewards[action_index(omitted_decisions.as_ref().unwrap()[i].action)]);
            }
            for i in 0..5 {
                control_metrics[i].add(target, control_actions[i],
                    task_rewards[action_index(control_actions[i])]);
            }
        }
        let row = json!({
            "ordinal": ordinal,
            "phase": if training { "train" } else { "evaluation" },
            "cue": name(cue), "target": name(target),
            "mapping_reverse": mapping_reverse,
            "sensor_cue_bits": bits(observed.iter().copied()),
            "policy_uniform_bits": uniform.to_bits(),
            "pre_grid_bits": pre_grid,
            "forecast_first": forecast_first.value(forecast_first_clock),
            "forecast_final": forecast_final.value(forecast_final_clock),
            "main_first": main_first.value(main_first_clock),
            "main_final": main_final.value(main_final_clock),
            "omission_first": omission.as_ref().map(|x| x.0.value(x.1)),
            "omission_final": omission.as_ref().map(|x| x.2.value(x.3)),
            "L": &head_values[0], "S": &head_values[1], "Z": &head_values[2],
            "omission_L": omission_values.as_ref().map(|x| &x[0]),
            "omission_S": omission_values.as_ref().map(|x| &x[1]),
            "omission_Z": omission_values.as_ref().map(|x| &x[2]),
            "task_u_A_bits": reward_u_a.to_bits(),
            "task_u_B_bits": reward_u_b.to_bits(),
            "task_reward_A": task_rewards[0], "task_reward_B": task_rewards[1],
            "S_sham_train_u_bits": sham_u.map(f64::to_bits),
            "S_sham_train_reward": sham_reward,
            "controls": if training { Value::Null } else { json!({
                "known_mapping_buffer": name(control_actions[0]),
                "inverse_buffer": name(control_actions[1]),
                "constant_A": name(control_actions[2]),
                "constant_B": name(control_actions[3]),
                "time_alternation": name(control_actions[4]),
            })},
            "global_forward_clock": total_forwards,
            "main_forward_clock": main.forwards,
        });
        serde_json::to_writer(&mut trials, &row).unwrap();
        trials.write_all(b"\n").unwrap();
        trials.flush().unwrap();
    }

    assert_eq!(main.forwards, 2 * REWARD_ROWS);
    assert_eq!(total_forwards, REWARD_FORWARDS);
    assert_eq!(clone_count, REWARD_CLONES);
    assert_eq!(head_clone_count, 3 * REWARD_EVAL);
    assert_eq!((policy_draws, task_draws_train, task_draws_eval, sham_draws),
               (REWARD_ROWS, 2 * REWARD_TRAIN, 2 * REWARD_EVAL, REWARD_TRAIN));
    assert_eq!((heads[0].updates, heads[1].updates, heads[2].updates),
               (REWARD_TRAIN, REWARD_TRAIN, 0));
    assert!(heads.iter().all(|head| head.frozen));
    assert!(heads[2].weight_bits().iter().all(|x| *x == 0.0_f64.to_bits()));
    assert_eq!(active_settings(&main.field), settings);
    assert_eq!(operator_bits(&main.field), operators);
    let ba_l = eval_metrics[0].counts.balanced_accuracy();
    let ba_s = eval_metrics[1].counts.balanced_accuracy();
    let ba_z = eval_metrics[2].counts.balanced_accuracy();
    let ba_omit_l = omission_metrics[0].counts.balanced_accuracy();
    let status = if ba_l.is_none() {
        "INCONCLUSIVE_CLASS_COVERAGE"
    } else if main_small_nonzero > 0 {
        "INCONCLUSIVE_NUMERICAL_MARGIN"
    } else if ba_l.unwrap() < REWARD_GATE {
        "REWARD_LEARNING_BELOW_ACTION_GATE"
    } else if ba_l.unwrap() - ba_z.unwrap() < REWARD_CONTRAST
           || ba_l.unwrap() - ba_s.unwrap() < REWARD_CONTRAST
           || ba_l.unwrap() - ba_omit_l.unwrap() < REWARD_CONTRAST {
        "REWARD_LEARNING_NO_IDENTIFIED_GAIN"
    } else {
        "REWARD_READOUT_COMPONENT_GATE_PASSED"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "schema": "reward01-feedback-outcome-v1", "status": status,
        "mapping": if mapping_reverse { "reverse" } else { "identity" },
        "main_L": eval_metrics[0].value(), "main_S": eval_metrics[1].value(),
        "main_Z": eval_metrics[2].value(),
        "omission_L_counterfactual": omission_metrics[0].value(),
        "omission_S_counterfactual": omission_metrics[1].value(),
        "omission_Z_counterfactual": omission_metrics[2].value(),
        "known_mapping_buffer_counterfactual": control_metrics[0].value(),
        "inverse_buffer_counterfactual": control_metrics[1].value(),
        "constant_A_counterfactual": control_metrics[2].value(),
        "constant_B_counterfactual": control_metrics[3].value(),
        "time_alternation_counterfactual": control_metrics[4].value(),
        "train_L": train_metrics[0].value(),
        "train_S": train_metrics[1].value(),
        "train_Z": train_metrics[2].value(),
        "BA_L_minus_Z": ba_l.zip(ba_z).map(|(l, z)| l - z),
        "BA_L_minus_S": ba_l.zip(ba_s).map(|(l, s)| l - s),
        "BA_L_minus_L_omission": ba_l.zip(ba_omit_l).map(|(l, o)| l - o),
        "main_exact_zero_d": main_exact_zero,
        "main_nonzero_d_at_or_below_floor": main_small_nonzero,
        "L_weights_bits": heads[0].weight_bits(),
        "S_weights_bits": heads[1].weight_bits(),
        "Z_weights_bits": heads[2].weight_bits(),
        "L_updates": heads[0].updates, "S_updates": heads[1].updates,
        "Z_updates": heads[2].updates,
        "forwards": total_forwards, "nca_steps": 5 * total_forwards,
        "field_clones": clone_count, "field_initializations": 1,
        "temporary_frozen_head_clones": head_clone_count,
        "whole_organism_births": 0,
        "policy_uniform_draws": policy_draws,
        "task_reward_u53_draws_train": task_draws_train,
        "task_reward_u53_draws_eval": task_draws_eval,
        "sham_reward_u53_draws_train": sham_draws,
        "sham_reward_u53_draws_eval": 0,
        "future_cues_and_physical_field_not_action_dependent": true,
        "reward_readout_only_not_NCA_or_whole_organism_learning_proof": true,
    }));
}
