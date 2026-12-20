//! One prepared, unexecuted H0 grid-reset control. No H1, organism, or NCA learning claim.
//! Three arms come from one initialized field. Only the reset arm copies initial grid values.

#[path = "cue_grid_reset/cue_pair_contrast.rs"]
mod pair_contrast;
#[path = "cue_grid_reset/cue_causal_holdout.rs"]
mod causal_holdout;

use super::cue_readout::{CueReadout, STATE_LEN, TRAIN_TRIALS};
use super::{name, other, write_new, Action, Counts, Trial, FIELD_SEED, H0_SEED, TRAIN_SEED};
use crate::field_cognition::FieldCognition;
use ndarray::{Array1, Array3};
use rand::{rngs::StdRng, RngCore, SeedableRng};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

const H0_TRIALS: usize = 32;
const ROWS: usize = TRAIN_TRIALS + H0_TRIALS;
const ARMS: usize = 3;
const FORWARDS: usize = ARMS * ROWS;
const EXPECTED_U32_PER_FORWARD: usize = 5 * 4 * 4;

// The wrapper delegates each caller operation exactly once. A tape is cleared per
// forward, while the underlying StdRng is NEVER reset. Unexpected calls are
// recorded and rejected, not silently converted into next_u32 operations.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Draw { U32(u32), U64(u64), Fill(Vec<u8>), TryFill(Vec<u8>) }

struct TapeRng { inner: StdRng, tape: Vec<Draw> }

impl TapeRng {
    fn new() -> Self { Self { inner: StdRng::seed_from_u64(FIELD_SEED), tape: Vec::new() } }
    fn begin(&mut self) { self.tape.clear(); }
    fn finish(&self) -> Vec<u32> {
        assert_eq!(self.tape.len(), EXPECTED_U32_PER_FORWARD,
                   "unexpected NCA draw count; no qualified grid-reset comparison");
        self.tape.iter().map(|draw| match draw {
            Draw::U32(word) => *word,
            _ => panic!("unexpected RNG operation; no qualified grid-reset comparison"),
        }).collect()
    }
}

impl RngCore for TapeRng {
    fn next_u32(&mut self) -> u32 {
        let word = self.inner.next_u32();
        self.tape.push(Draw::U32(word));
        word
    }
    fn next_u64(&mut self) -> u64 {
        let word = self.inner.next_u64();
        self.tape.push(Draw::U64(word));
        word
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.inner.fill_bytes(dest);
        self.tape.push(Draw::Fill(dest.to_vec()));
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
        self.inner.try_fill_bytes(dest)?;
        self.tape.push(Draw::TryFill(dest.to_vec()));
        Ok(())
    }
}

struct Arm {
    field: FieldCognition,
    readout: CueReadout,
    rng: TapeRng,
    state: Array1<f32>,
    forwards: usize,
}

impl Arm {
    fn new(field: FieldCognition) -> Self {
        assert!(!field.action_owner().is_bound());
        assert_eq!(field.action_forward_model_descriptor()[0], 0);
        Self { field, readout: CueReadout::new(), rng: TapeRng::new(),
               state: Array1::zeros(STATE_LEN), forwards: 0 }
    }

    fn advance(&mut self, input: &Array1<f32>, initial_grid: Option<&Array3<f32>>) -> Vec<u32> {
        assert!(self.forwards < ROWS);
        assert_eq!(input.len(), 32);
        assert!(input.iter().all(|value| value.is_finite()));
        if let Some(grid) = initial_grid {
            assert_eq!(self.field.nca.grid.shape(), grid.shape());
            self.field.nca.grid.assign(grid); // Numeric values ONLY; no serde/constructor/RNG reset.
            assert!(self.field.nca.grid.iter().zip(grid.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        self.rng.begin();
        self.state = self.field.forward(input, &mut self.rng);
        self.forwards += 1;
        let tape = self.rng.finish();
        assert_eq!(self.state.len(), STATE_LEN);
        assert!(self.state.iter().all(|x| x.is_finite()));
        assert_eq!(self.field.settle_steps, 5);
        assert_eq!(self.field.input_gain.to_bits(), 0.35_f32.to_bits());
        assert!(self.field.nca.gpu_disabled);
        assert!(!self.field.action_owner().is_bound());
        assert_eq!(self.field.action_forward_model_descriptor()[0], 0);
        tape
    }
}

struct Shadow {
    weights_before_bits: Vec<u64>,
    norm: f64,
    features: [f64; STATE_LEN],
    dot: f64,
    bias: f64,
    score: f64,
}

// Independent arithmetic witness; CueReadout::decide remains the production call.
fn shadow(readout: &CueReadout, state: &[f32]) -> Shadow {
    assert_eq!(state.len(), STATE_LEN);
    assert!(state.iter().all(|x| x.is_finite()));
    let weights_before_bits = readout.weight_bits();
    assert_eq!(weights_before_bits.len(), STATE_LEN + 1);
    let weights: Vec<f64> = weights_before_bits.iter()
        .map(|bits| f64::from_bits(*bits)).collect();
    let norm = state.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()
        .sqrt().max(1.0);
    let mut all_features = [0.0; STATE_LEN + 1];
    for (dst, src) in all_features.iter_mut().zip(state) { *dst = f64::from(*src) / norm; }
    all_features[STATE_LEN] = 1.0;
    let mut features = [0.0; STATE_LEN];
    features.copy_from_slice(&all_features[..STATE_LEN]);
    let dot = weights[..STATE_LEN].iter().zip(features.iter())
        .map(|(w, x)| w * x).sum::<f64>();
    let bias = weights[STATE_LEN];
    // Preserve the original 513-term iterator reduction order (bias is last).
    let score = weights.iter().zip(&all_features).map(|(w, x)| w * x).sum::<f64>();
    assert!(norm.is_finite() && dot.is_finite() && bias.is_finite() && score.is_finite());
    assert!(features.iter().all(|x| x.is_finite()));
    Shadow { weights_before_bits, norm, features, dot, bias, score }
}

struct ArmDecision {
    action: Action,
    score: f64,
    witness: Shadow,
    raw_bits: Vec<u32>,
}

fn decide(arm: &mut Arm) -> ArmDecision {
    let state = arm.state.as_slice().expect("contiguous 512-value field readout");
    let witness = shadow(&arm.readout, state);
    let decision = arm.readout.decide(state).expect("readout decision");
    assert_eq!(decision.score.to_bits(), witness.score.to_bits());
    assert_eq!(decision.action,
               if decision.score >= 0.0 { Action::A } else { Action::B });
    ArmDecision { action: decision.action, score: decision.score, witness,
                  raw_bits: state.iter().map(|x| x.to_bits()).collect() }
}

fn arm_json(arm: &Arm, decision: &ArmDecision, label: Action) -> Value {
    let w = &decision.witness;
    json!({
        "raw_state_bits": &decision.raw_bits,
        "norm_bits": w.norm.to_bits(),
        "normalized_features_bits": w.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "weights_before_bits": &w.weights_before_bits,
        "state_dot_bits": w.dot.to_bits(), "bias_bits": w.bias.to_bits(),
        "score_bits": decision.score.to_bits(), "recomputed_score_bits": w.score.to_bits(),
        "action": name(decision.action), "correct": decision.action == label,
        "score_tie": decision.score == 0.0,
        "updates": arm.readout.updates(), "forwards": arm.forwards,
    })
}

fn old_reference(row: &Value, ordinal: usize, label: Action,
                 arm: &Arm, decision: &ArmDecision) {
    assert_eq!(row["ordinal"].as_u64(), Some(ordinal as u64));
    assert_eq!(row["phase"].as_str(), Some(if ordinal < TRAIN_TRIALS { "train" } else { "evaluation" }));
    assert_eq!(row["horizon"].as_u64(), Some(0));
    assert_eq!(row["label"].as_str(), Some(name(label)));
    assert_eq!(row["actor_action"].as_str(), Some(name(decision.action)));
    assert_eq!(row["actor_correct"].as_bool(), Some(decision.action == label));
    assert_eq!(row["raw_state_bits"], json!(&decision.raw_bits));
    assert_eq!(row["actor_score_bits"].as_u64(), Some(decision.score.to_bits()));
    assert_eq!(row["weights_before_bits"], json!(&decision.witness.weights_before_bits));
    assert_eq!(row["forwards"].as_u64(), Some(arm.forwards as u64));
    assert_eq!(row["readout_updates"].as_u64(), Some(arm.readout.updates() as u64));
}

fn read_reference(path: &Path) -> (Value, Vec<Value>, Value) {
    assert!(path.is_absolute() && path.is_dir());
    let initial: Value = serde_json::from_slice(&fs::read(path.join("INITIAL_FIELD.json")).unwrap()).unwrap();
    let text = fs::read_to_string(path.join("TRIALS.jsonl")).unwrap();
    assert!(text.ends_with('\n'));
    let rows: Vec<Value> = text.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(rows.len(), ROWS);
    let outcome: Value = serde_json::from_slice(&fs::read(path.join("OUTCOME.json")).unwrap()).unwrap();
    (initial, rows, outcome)
}

fn operator_bits(field: &FieldCognition) -> Value {
    json!({
        "perception_w_shape": field.nca.perception_w.shape(),
        "perception_w_bits": field.nca.perception_w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "update_w_shape": field.nca.update_w.shape(),
        "update_w_bits": field.nca.update_w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "percept_kernel_shape": field.nca.percept_kernels.shape(),
        "percept_kernel_bits": field.nca.percept_kernels.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "percept_scale_bits": field.nca.percept_scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    })
}

fn check_shape_and_identity(field: &FieldCognition, initial_grid: &Array3<f32>,
                            identity_layout: (usize, usize, usize)) {
    let nca = &field.nca;
    assert_eq!((nca.n_identity_channels, nca.n_goal_channels, nca.n_state_channels),
               identity_layout);
    assert_eq!(nca.grid.shape(), initial_grid.shape());
    assert_eq!((nca.height, nca.width), (4, 4));
    for h in 0..nca.height {
        for w in 0..nca.width {
            for ch in 0..identity_layout.0 + identity_layout.1 {
                assert_eq!(nca.grid[[h, w, ch]].to_bits(), initial_grid[[h, w, ch]].to_bits(),
                           "identity/goal scaffold changed");
            }
        }
    }
}

fn active_settings(field: &FieldCognition) -> Value {
    json!({
        "settle_steps": field.settle_steps, "input_gain_bits": field.input_gain.to_bits(),
        "gpu_disabled": field.nca.gpu_disabled,
        "forward_model_descriptor": field.action_forward_model_descriptor(),
        "action_owner_bound": field.action_owner().is_bound(),
        "shape": [field.nca.height, field.nca.width, field.nca.n_state_channels],
        "n_identity_channels": field.nca.n_identity_channels,
        "n_goal_channels": field.nca.n_goal_channels,
        "compose_gain_bits": field.nca.compose_gain.to_bits(),
        "compose_present": field.nca.compose.is_some(),
        "frozen_fire_roll_bits": field.nca.frozen_fire_rolls.as_ref()
            .map(|rolls| rolls.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        "firing_rate_bits": field.nca.firing_rate.to_bits(),
        "leak_rate_bits": field.nca.leak_rate.to_bits(),
        "tanh_bound": field.nca.tanh_bound,
        "standardize": field.nca.standardize, "norm_target_bits": field.nca.norm_target.to_bits(),
        "standardize_meanonly": field.nca.standardize_meanonly,
        "anchor_beta_bits": field.nca.anchor_beta.to_bits(),
        "gate_enabled": field.nca.gate_enabled,
        "gate_logit_bits": field.nca.gate_logit.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "gpu_seeds_present": field.nca.gpu_seeds.is_some(),
        "perception_w_shape": field.nca.perception_w.shape(),
        "update_w_shape": field.nca.update_w.shape(),
        "perception_w_bits": field.nca.perception_w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "update_w_bits": field.nca.update_w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "percept_kernel_shape": field.nca.percept_kernels.shape(),
        "percept_kernel_bits": field.nca.percept_kernels.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "percept_scale_bits": field.nca.percept_scales.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    })
}

#[test]
#[ignore = "requires a separate approved build and one native diagnostic"]
fn h0_grid_reset_control_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels") && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CUE_DIAGNOSTIC").as_deref(), Ok("h0-grid-reset-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CUE_DIAGNOSTIC" | "POLARIS_CUE_OUTPUT"
                                     | "POLARIS_FORWARD_MODEL" | "POLARIS_GRID_RESET_REFERENCE"));
        }
    }
    let output_name = std::env::var("POLARIS_CUE_OUTPUT").unwrap();
    let reference_name = std::env::var("POLARIS_GRID_RESET_REFERENCE").unwrap();
    let output = Path::new(&output_name);
    let reference_path = Path::new(&reference_name);
    assert!(output.is_absolute() && output.is_dir());
    assert!(fs::read_dir(output).unwrap().next().is_none());
    let (old_initial, old_rows, old_outcome) = read_reference(reference_path);
    write_new(&output.join("START.json"), &json!({
        "schema": "h0-grid-reset-v1", "scope": "one_post_hoc_mechanistic_diagnostic",
        "train_trials": TRAIN_TRIALS, "h0_trials": H0_TRIALS,
        "arms": ["continuous_reference", "continuous_sham", "grid_reset"],
        "field_initializations": 1, "field_clones": 2, "independent_lives": 1,
        "forwards_max": FORWARDS, "nca_steps_max": 5 * FORWARDS,
        "expected_u32_per_forward": EXPECTED_U32_PER_FORWARD,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED, "h0_seed": H0_SEED,
        "reference_path": reference_name,
        "not_a_learning_memory_or_whole_organism_claim": true,
    }));

    let mut initial = FieldCognition::new(4, 32, 0.5);
    initial.nca.unfold_rule_from_soul(&[55_u8; 32]);
    initial.nca.gpu_disabled = true;
    initial.settle_steps = 5;
    initial.input_gain = 0.35;
    assert_eq!((initial.nca.height, initial.nca.width, initial.nca.n_state_channels), (4, 4, 32));
    assert_eq!(initial.action_forward_model_descriptor()[0], 0);
    assert!(!initial.action_owner().is_bound());
    assert!(initial.nca.compose.is_none());
    assert!(initial.nca.frozen_fire_rolls.is_none());
    let serialized_initial = serde_json::to_value(&initial).unwrap();
    assert_eq!(serialized_initial, old_initial, "new initial field differs from saved H0 field");
    let initial_grid = initial.nca.grid.clone();
    let identity_layout = (initial.nca.n_identity_channels, initial.nca.n_goal_channels,
                           initial.nca.n_state_channels);
    let initial_operators = operator_bits(&initial);
    let initial_settings = active_settings(&initial);
    write_new(&output.join("INITIAL_FIELD.json"), &json!({
        "field": serialized_initial, "active_settings": &initial_settings,
        "initial_grid_bits": initial_grid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    }));

    let sham = initial.clone();
    let reset = initial.clone();
    let mut arms = [Arm::new(initial), Arm::new(sham), Arm::new(reset)];
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut h0_rng = StdRng::seed_from_u64(H0_SEED);
    let mut log = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut counts = [Counts::default(), Counts::default(), Counts::default()];
    let mut h0_ties = [0usize; ARMS];
    let mut frozen_bits: Option<[Vec<u64>; ARMS]> = None;

    for ordinal in 0..ROWS {
        let training = ordinal < TRAIN_TRIALS;
        let mut trial = if training { Trial::draw(&mut train_rng) }
                        else { Trial::draw(&mut h0_rng) };
        let observed = trial.observation();
        let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
        let tape_ref = arms[0].advance(&observed, None);
        let tape_sham = arms[1].advance(&observed, None);
        let tape_reset = arms[2].advance(&observed, Some(&initial_grid));
        for arm in &arms {
            check_shape_and_identity(&arm.field, &initial_grid, identity_layout);
            assert_eq!(operator_bits(&arm.field), initial_operators,
                       "perception/update/percept kernels changed");
        }
        assert_eq!(tape_ref, tape_sham, "continuous sham consumed different RNG");
        assert_eq!(tape_ref, tape_reset, "reset arm consumed different RNG");
        let decisions = [decide(&mut arms[0]), decide(&mut arms[1]), decide(&mut arms[2])];
        assert_eq!(decisions[0].raw_bits, decisions[1].raw_bits);
        assert_eq!(decisions[0].score.to_bits(), decisions[1].score.to_bits());
        assert_eq!(decisions[0].witness.weights_before_bits,
                   decisions[1].witness.weights_before_bits);
        assert_eq!(decisions[0].action, decisions[1].action);
        assert_eq!(arms[0].forwards, arms[1].forwards);
        let (reference_correct, label) = trial.evaluate(decisions[0].action);
        let mut positive = Trial { cue: label, consumed: false };
        let mut negative = Trial { cue: label, consumed: false };
        assert!(positive.evaluate(buffer).0);
        assert!(!negative.evaluate(other(buffer)).0);
        if training {
            for arm in &mut arms { arm.readout.feedback(label).unwrap(); }
        } else {
            for i in 0..ARMS {
                counts[i].add(label, decisions[i].action);
                h0_ties[i] += if decisions[i].score == 0.0 { 1 } else { 0 };
            }
        }
        assert_eq!(reference_correct, decisions[0].action == label);
        assert_eq!(arms[0].readout.weight_bits(), arms[1].readout.weight_bits());
        assert_eq!(arms[0].readout.updates(), arms[1].readout.updates());
        old_reference(&old_rows[ordinal], ordinal, label, &arms[0], &decisions[0]);
        let row = json!({
            "ordinal": ordinal, "phase": if training { "train" } else { "evaluation" },
            "horizon": 0, "label": name(label),
            "continuous_reference": arm_json(&arms[0], &decisions[0], label),
            "continuous_sham": arm_json(&arms[1], &decisions[1], label),
            "grid_reset": arm_json(&arms[2], &decisions[2], label),
            "rng_tape_u32": tape_ref, "rng_next_u32": EXPECTED_U32_PER_FORWARD,
            "rng_next_u64": 0, "rng_fill_calls": 0,
        });
        serde_json::to_writer(&mut log, &row).unwrap();
        log.write_all(b"\n").unwrap();
        log.flush().unwrap();
        if ordinal + 1 == TRAIN_TRIALS {
            for arm in &mut arms { arm.readout.freeze().unwrap(); }
            frozen_bits = Some([
                arms[0].readout.weight_bits(), arms[1].readout.weight_bits(),
                arms[2].readout.weight_bits(),
            ]);
        }
    }

    let frozen_bits = frozen_bits.expect("all 128 supervised rows completed");
    assert_eq!(arms.iter().map(|arm| arm.forwards).sum::<usize>(), FORWARDS);
    for i in 0..ARMS {
        assert_eq!(arms[i].readout.updates(), TRAIN_TRIALS);
        assert_eq!(arms[i].readout.weight_bits(), frozen_bits[i]);
        assert_eq!(operator_bits(&arms[i].field), initial_operators);
        assert_eq!(active_settings(&arms[i].field), initial_settings,
                   "operative settings changed outside grid treatment");
        assert!(!arms[i].field.action_owner().is_bound());
        assert_eq!(arms[i].field.action_forward_model_descriptor()[0], 0);
    }
    assert_eq!(frozen_bits[0], frozen_bits[1]);
    assert_eq!(old_outcome["actor_h0"], counts[0].value());
    let ref_ba = counts[0].balanced_accuracy().expect("reference H0 classes");
    let sham_ba = counts[1].balanced_accuracy().expect("sham H0 classes");
    let reset_ba = counts[2].balanced_accuracy().expect("reset H0 classes");
    assert_eq!(ref_ba.to_bits(), sham_ba.to_bits());
    assert!(ref_ba < 0.75, "saved H0 failure not reproduced; no reset attribution");
    let status = if reset_ba >= 0.75 {
        "GRID_HISTORY_LIMITS_THIS_READOUT"
    } else {
        "GRID_RESET_DID_NOT_RESTORE_H0"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "one_post_hoc_mechanistic_diagnostic",
        "continuous_reference": counts[0].value(),
        "continuous_sham": counts[1].value(), "grid_reset": counts[2].value(),
        "h0_score_ties": h0_ties,
        "continuous_reference_weights_frozen": &frozen_bits[0],
        "continuous_sham_weights_frozen": &frozen_bits[1],
        "grid_reset_weights_frozen": &frozen_bits[2],
        "forward_count": FORWARDS, "nca_steps_expected_from_tape": 5 * FORWARDS,
        "field_initializations": 1, "field_clones": 2, "whole_organism_births": 0,
        "rng_tapes_matched": true, "continuous_sham_exact": true,
        "saved_reference_rows_exact": true,
        "only_grid_values_reset": true,
        "not_memory_learning_or_whole_organism_proof": true,
    }));
}
