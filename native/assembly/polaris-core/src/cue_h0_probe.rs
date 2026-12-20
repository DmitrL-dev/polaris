//! One prepared H0 diagnostic. This module is not part of the original cue pilot.
//! The nearest-centroid probe reads frozen field features and cannot act or update the field.

use super::cue_readout::{CueReadout, STATE_LEN, TRAIN_TRIALS};
use super::{index, name, other, write_new, Action, Controller, Counts, Trial, FIELD_SEED, H0_SEED,
    TRAIN_SEED};
use crate::field_cognition::FieldCognition;
use ndarray::Array1;
use rand::{rngs::StdRng, SeedableRng};
use serde_json::json;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

const H0_TRIALS: usize = 32;
const TOTAL_FORWARDS: usize = TRAIN_TRIALS + H0_TRIALS;

struct ShadowRecord {
    weights_before_bits: Vec<u64>,
    norm: f64,
    features: [f64; STATE_LEN],
    state_dot: f64,
    bias: f64,
    recomputed_score: f64,
}

// Repeat the original arithmetic without changing CueReadout::decide or its score expression.
fn shadow_actor_score(readout: &CueReadout, state: &[f32]) -> ShadowRecord {
    assert_eq!(state.len(), STATE_LEN);
    assert!(state.iter().all(|x| x.is_finite()));
    let weights_before_bits = readout.weight_bits();
    assert_eq!(weights_before_bits.len(), STATE_LEN + 1);
    let weights: Vec<f64> = weights_before_bits.iter().map(|bits| f64::from_bits(*bits)).collect();
    let norm = state.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()
        .sqrt().max(1.0);
    assert!(norm.is_finite());
    let mut features = [0.0; STATE_LEN + 1];
    for (dst, src) in features.iter_mut().zip(state) { *dst = f64::from(*src) / norm; }
    features[STATE_LEN] = 1.0;
    assert!(features.iter().all(|x| x.is_finite()));
    let recomputed_score = weights.iter().zip(&features).map(|(w, x)| w * x).sum::<f64>();
    let state_dot = weights[..STATE_LEN].iter().zip(&features[..STATE_LEN])
        .map(|(w, x)| w * x).sum::<f64>();
    let bias = weights[STATE_LEN];
    assert!(recomputed_score.is_finite() && state_dot.is_finite() && bias.is_finite());
    let mut state_features = [0.0; STATE_LEN];
    state_features.copy_from_slice(&features[..STATE_LEN]);
    ShadowRecord { weights_before_bits, norm, features: state_features, state_dot, bias,
        recomputed_score }
}

struct ClassSums {
    values: [[f64; STATE_LEN]; 2],
    counts: [usize; 2],
}

impl ClassSums {
    fn new() -> Self { Self { values: [[0.0; STATE_LEN]; 2], counts: [0; 2] } }

    // This is called only after the actor acted and the environment revealed the label.
    fn add_after_evaluation(&mut self, label: Action, features: &[f64; STATE_LEN]) {
        let class = index(label);
        self.counts[class] += 1;
        for (sum, feature) in self.values[class].iter_mut().zip(features) { *sum += *feature; }
        assert!(self.values[class].iter().all(|x| x.is_finite()));
    }

    fn freeze(&self) -> FrozenProbe {
        assert!(self.counts[0] > 0 && self.counts[1] > 0);
        assert_eq!(self.counts[0] + self.counts[1], TRAIN_TRIALS);
        let mut means = [[0.0; STATE_LEN]; 2];
        let mut weights = [0.0; STATE_LEN];
        for class in 0..2 {
            for (mean, sum) in means[class].iter_mut().zip(&self.values[class]) {
                *mean = *sum / self.counts[class] as f64;
            }
        }
        for i in 0..STATE_LEN { weights[i] = means[0][i] - means[1][i]; }
        let sq_a = means[0].iter().map(|x| x * x).sum::<f64>();
        let sq_b = means[1].iter().map(|x| x * x).sum::<f64>();
        let bias = -0.5 * (sq_a - sq_b);
        assert!(means.iter().flatten().chain(weights.iter()).all(|x| x.is_finite()));
        assert!(bias.is_finite());
        FrozenProbe { means, weights, bias, counts: self.counts }
    }
}

struct FrozenProbe {
    means: [[f64; STATE_LEN]; 2],
    weights: [f64; STATE_LEN],
    bias: f64,
    counts: [usize; 2],
}

impl FrozenProbe {
    fn decide(&self, features: &[f64; STATE_LEN]) -> (Action, f64) {
        let score = self.weights.iter().zip(features).map(|(w, x)| w * x).sum::<f64>()
            + self.bias;
        assert!(score.is_finite());
        (if score >= 0.0 { Action::A } else { Action::B }, score)
    }

    fn bits(&self) -> (Vec<u64>, Vec<u64>, Vec<u64>, u64, [usize; 2]) {
        (self.means[0].iter().map(|x| x.to_bits()).collect(),
         self.means[1].iter().map(|x| x.to_bits()).collect(),
         self.weights.iter().map(|x| x.to_bits()).collect(),
         self.bias.to_bits(), self.counts)
    }
}

fn episode(controller: &mut Controller, mut trial: Trial, training: bool, ordinal: usize,
           sums: &mut ClassSums, probe: Option<&FrozenProbe>, actor_h0: &mut Counts,
           probe_h0: &mut Counts, log: &mut impl Write) {
    assert!(controller.forwards < TOTAL_FORWARDS);
    let observed = trial.observation();
    let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
    controller.advance(&observed);
    let state = controller.last_state.as_slice().unwrap();
    let shadow = shadow_actor_score(&controller.readout, state);
    let decision = controller.readout.decide(state).unwrap();
    assert_eq!(decision.score.to_bits(), shadow.recomputed_score.to_bits());
    assert_eq!(decision.action, if decision.score >= 0.0 { Action::A } else { Action::B });
    // No label is available when the frozen probe chooses its action.
    let probe_decision = probe.map(|frozen| frozen.decide(&shadow.features));
    assert_eq!(training, probe_decision.is_none());
    let (correct, label) = trial.evaluate(decision.action);
    let mut positive = Trial { cue: label, consumed: false };
    let mut negative = Trial { cue: label, consumed: false };
    assert!(positive.evaluate(buffer).0);
    assert!(!negative.evaluate(other(buffer)).0);
    if training {
        sums.add_after_evaluation(label, &shadow.features);
        controller.readout.feedback(label).unwrap();
    } else {
        actor_h0.add(label, decision.action);
        probe_h0.add(label, probe_decision.unwrap().0);
    }
    let row = json!({
        "ordinal": ordinal, "phase": if training { "train" } else { "evaluation" },
        "horizon": 0, "label": name(label), "actor_action": name(decision.action),
        "actor_correct": correct, "actor_score_bits": decision.score.to_bits(),
        "weights_before_bits": shadow.weights_before_bits,
        "raw_state_bits": state.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "norm_bits": shadow.norm.to_bits(),
        "normalized_features_bits": shadow.features.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "state_dot_bits": shadow.state_dot.to_bits(), "bias_bits": shadow.bias.to_bits(),
        "recomputed_score_bits": shadow.recomputed_score.to_bits(),
        "probe_action": probe_decision.map(|(action, _)| name(action)),
        "probe_score_bits": probe_decision.map(|(_, score)| score.to_bits()),
        "probe_correct": probe_decision.map(|(action, _)| action == label),
        "readout_updates": controller.readout.updates(), "forwards": controller.forwards,
    });
    serde_json::to_writer(&mut *log, &row).unwrap();
    log.write_all(b"\n").unwrap();
    log.flush().unwrap();
}

#[test]
#[ignore = "requires a separate explicit build and native-run approval"]
fn h0_field_readout_probe_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels") && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CUE_DIAGNOSTIC").as_deref(), Ok("h0-field-readout-probe-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CUE_DIAGNOSTIC" | "POLARIS_CUE_OUTPUT" | "POLARIS_FORWARD_MODEL"));
        }
    }
    let output_name = std::env::var("POLARIS_CUE_OUTPUT").unwrap();
    let output = Path::new(&output_name);
    assert!(output.is_absolute() && output.is_dir());
    assert!(fs::read_dir(output).unwrap().next().is_none());
    write_new(&output.join("START.json"), &json!({
        "schema": "h0-field-readout-probe-v1", "kind": "single-instance-h0-diagnostic",
        "train_trials": TRAIN_TRIALS, "h0_trials": H0_TRIALS, "max_forwards": TOTAL_FORWARDS,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED, "h0_seed": H0_SEED,
        "initializations": 1, "whole_organism_births": 0,
        "constructor_entropy": "actual new initial field is retained; old field is not replayed",
        "not_a_learning_or_memory_claim": true,
    }));
    let mut field = FieldCognition::new(4, 32, 0.5);
    field.nca.unfold_rule_from_soul(&[55_u8; 32]);
    field.nca.gpu_disabled = true;
    field.settle_steps = 5;
    field.input_gain = 0.35;
    assert_eq!((field.nca.height, field.nca.width, field.nca.n_state_channels), (4, 4, 32));
    write_new(&output.join("INITIAL_FIELD.json"), &serde_json::to_value(&field).unwrap());
    let operator = (field.nca.perception_w.clone(), field.nca.update_w.clone());
    let mut controller = Controller { field, readout: CueReadout::new(),
        field_rng: StdRng::seed_from_u64(FIELD_SEED),
        last_state: Array1::zeros(STATE_LEN), forwards: 0 };
    let mut log = OpenOptions::new().write(true).create_new(true)
        .open(output.join("TRIALS.jsonl")).unwrap();
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut h0_rng = StdRng::seed_from_u64(H0_SEED);
    let mut sums = ClassSums::new();
    let mut actor_h0 = Counts::default();
    let mut probe_h0 = Counts::default();
    for ordinal in 0..TRAIN_TRIALS {
        episode(&mut controller, Trial::draw(&mut train_rng), true, ordinal, &mut sums,
            None, &mut actor_h0, &mut probe_h0, &mut log);
    }
    assert_eq!(controller.readout.updates(), TRAIN_TRIALS);
    controller.readout.freeze().unwrap();
    let actor_frozen_bits = controller.readout.weight_bits();
    let probe = sums.freeze();
    let probe_frozen_bits = probe.bits();
    write_new(&output.join("FROZEN_PROBE.json"), &json!({
        "class_counts": probe.counts,
        "mean_A_bits": &probe_frozen_bits.0, "mean_B_bits": &probe_frozen_bits.1,
        "weights_bits": &probe_frozen_bits.2, "bias_bits": probe_frozen_bits.3,
        "derived_only_from_128_training_rows": true,
    }));
    for ordinal in TRAIN_TRIALS..TOTAL_FORWARDS {
        episode(&mut controller, Trial::draw(&mut h0_rng), false, ordinal, &mut sums,
            Some(&probe), &mut actor_h0, &mut probe_h0, &mut log);
    }
    assert_eq!(controller.forwards, TOTAL_FORWARDS);
    assert_eq!(controller.readout.updates(), TRAIN_TRIALS);
    assert_eq!(controller.readout.weight_bits(), actor_frozen_bits);
    assert_eq!(probe.bits(), probe_frozen_bits);
    assert_eq!(controller.field.nca.perception_w, operator.0);
    assert_eq!(controller.field.nca.update_w, operator.1);
    let actor_ba = actor_h0.balanced_accuracy().expect("both H0 actor classes required");
    let probe_ba = probe_h0.balanced_accuracy().expect("both H0 probe classes required");
    assert_eq!(actor_h0.confusion.iter().flatten().sum::<usize>(), H0_TRIALS);
    assert_eq!(probe_h0.confusion.iter().flatten().sum::<usize>(), H0_TRIALS);
    let true_b = actor_h0.confusion[1][0] + actor_h0.confusion[1][1];
    let actor_predicted_b = actor_h0.confusion[0][1] + actor_h0.confusion[1][1];
    let actor_a_to_b = actor_h0.confusion[0][1];
    let probe_a_to_b = probe_h0.confusion[0][1];
    let status = if actor_ba >= 0.75 {
        "H0_FAILURE_NOT_REPRODUCED"
    } else if actor_predicted_b > true_b && probe_ba >= 0.75 && probe_a_to_b < actor_a_to_b {
        "READOUT_SPECIFIC_BOTTLENECK_OBSERVED"
    } else {
        "INCONCLUSIVE_FIELD_VS_READOUT"
    };
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": status, "scope": "diagnostic_only",
        "actor_h0": actor_h0.value(), "probe_h0": probe_h0.value(),
        "true_B": true_b, "actor_predicted_B": actor_predicted_b,
        "actor_B_excess": actor_predicted_b as isize - true_b as isize,
        "probe_predicted_B": probe_h0.confusion[0][1] + probe_h0.confusion[1][1],
        "probe_B_excess": (probe_h0.confusion[0][1] + probe_h0.confusion[1][1]) as isize - true_b as isize,
        "actor_A_to_B": actor_a_to_b, "probe_A_to_B": probe_a_to_b,
        "actor_frozen_weights_unchanged": true, "probe_frozen_coefficients_unchanged": true,
        "perception_w_and_update_w_unchanged": true,
        "train_trials": TRAIN_TRIALS, "h0_trials": H0_TRIALS, "forwards": controller.forwards,
        "field_initializations": 1, "births": 0,
        "memory_absence_proven": false, "NCA_learning_benefit_proven": false,
        "whole_organism_capability_proven": false,
    }));
}
