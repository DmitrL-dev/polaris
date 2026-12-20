//! SOURCE PROPOSAL. Not compiled or executed. One explicitly admitted diagnostic.
//! The controller owns the original FieldCognition and a new supervised readout.
//! No Organism constructor, run_cycle, restore, NCA learning helper or effector.
#[path = "cue_readout.rs"]
mod cue_readout;
#[path = "cue_h0_probe.rs"]
mod h0_probe;
#[path = "cue_grid_reset.rs"]
mod grid_reset;

use cue_readout::{CueReadout, STATE_LEN, TRAIN_TRIALS};
use crate::field_action_session::Action;
use crate::field_cognition::FieldCognition;
use ndarray::Array1;
use rand::{rngs::StdRng, RngCore, SeedableRng, seq::SliceRandom};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

const PER_HORIZON: usize = 32;
const DELAYS: [usize; 4] = [1, 2, 4, 8];
const MAX_FORWARDS: usize = 768;
const FIELD_SEED: u64 = 0x4355_4546_4945_4c44;
const TRAIN_SEED: u64 = 0x4355_4554_5241_494e;
const H0_SEED: u64 = 0x4355_4548_3030_3030;
const DELAY_CUE_SEED: u64 = 0x4355_4544_4355_4553;
const DELAY_ORDER_SEED: u64 = 0x4355_4544_4f52_4452;

struct Controller {
    field: FieldCognition,
    readout: CueReadout,
    field_rng: StdRng,
    last_state: Array1<f32>,
    forwards: usize,
}

impl Controller {
    fn advance(&mut self, input: &Array1<f32>) {
        assert!(self.forwards < MAX_FORWARDS);
        assert_eq!(input.len(), 32);
        assert!(input.iter().all(|x| x.is_finite()));
        self.last_state = self.field.forward(input, &mut self.field_rng);
        self.forwards += 1;
        assert_eq!(self.last_state.len(), STATE_LEN);
        assert!(self.last_state.iter().all(|x| x.is_finite()));
        assert_eq!(self.field.settle_steps, 5);
        assert_eq!(self.field.input_gain.to_bits(), 0.35_f32.to_bits());
    }
}

/// Environment data is never passed to CueReadout::decide.
struct Trial { cue: Action, consumed: bool }
impl Trial {
    fn draw(rng: &mut StdRng) -> Self {
        Self { cue: if rng.next_u64() & 1 == 0 { Action::A } else { Action::B }, consumed: false }
    }
    fn observation(&self) -> Array1<f32> {
        let mut input = Array1::zeros(32);
        input[index(self.cue)] = 1.0;
        input
    }
    fn evaluate(&mut self, action: Action) -> (bool, Action) {
        assert!(!self.consumed);
        self.consumed = true;
        (action == self.cue, self.cue)
    }
}

fn index(action: Action) -> usize { if action == Action::A { 0 } else { 1 } }
fn other(action: Action) -> Action { if action == Action::A { Action::B } else { Action::A } }
fn name(action: Action) -> &'static str { if action == Action::A { "A" } else { "B" } }

#[derive(Default)]
struct Counts { confusion: [[usize; 2]; 2] }
impl Counts {
    fn add(&mut self, label: Action, prediction: Action) {
        self.confusion[index(label)][index(prediction)] += 1;
    }
    fn balanced_accuracy(&self) -> Option<f64> {
        let [a, b] = self.confusion;
        if a[0] + a[1] == 0 || b[0] + b[1] == 0 { return None; }
        Some(0.5 * (a[0] as f64 / (a[0] + a[1]) as f64
            + b[1] as f64 / (b[0] + b[1]) as f64))
    }
    fn value(&self) -> Value {
        json!({"confusion_true_by_pred": self.confusion, "balanced_accuracy": self.balanced_accuracy()})
    }
}

fn write_new(path: &Path, value: &Value) {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path).unwrap();
    serde_json::to_writer(&mut file, value).unwrap();
    file.write_all(b"\n").unwrap();
    file.flush().unwrap();
}

fn episode(controller: &mut Controller, mut trial: Trial, horizon: usize,
           training: bool, ordinal: usize, log: &mut impl Write) -> (Action, Action) {
    let observed = trial.observation();
    // A one-symbol buffer receives the same visible cue, never the hidden label.
    let buffer = if observed[0] == 1.0 { Action::A } else { Action::B };
    controller.advance(&observed);
    for _ in 0..horizon { controller.advance(&Array1::zeros(32)); }
    let decision = controller.readout.decide(controller.last_state.as_slice().unwrap()).unwrap();
    let (correct, label) = trial.evaluate(decision.action);
    // Positive/negative environment checks do not choose the controller's action.
    let mut positive = Trial { cue: label, consumed: false };
    let mut negative = Trial { cue: label, consumed: false };
    assert!(positive.evaluate(buffer).0);
    assert!(!negative.evaluate(other(buffer)).0);
    if training { controller.readout.feedback(label).unwrap(); }
    let time_only = if ordinal & 1 == 0 { Action::A } else { Action::B };
    let row = json!({
        "ordinal": ordinal, "phase": if training { "train" } else { "evaluation" },
        "horizon": horizon, "label": name(label), "action": name(decision.action),
        "correct": correct, "score": decision.score, "forwards": controller.forwards,
        "readout_updates": controller.readout.updates(),
        "controls": {"buffer": name(buffer), "always_A": label == Action::A,
                     "always_B": label == Action::B, "time_alternation": time_only == label},
    });
    serde_json::to_writer(&mut *log, &row).unwrap();
    log.write_all(b"\n").unwrap();
    log.flush().unwrap();
    (label, decision.action)
}

#[test]
#[ignore = "requires a new explicit source/build/runtime approval; not covered by C1 approvals"]
fn cue_action_h0_then_delay_v1() {
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels") && !cfg!(feature = "tensor_cores"));
    assert_eq!(std::env::var("POLARIS_CUE_DIAGNOSTIC").as_deref(), Ok("action-cue-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    for (key, _) in std::env::vars() {
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_str(), "POLARIS_CUE_DIAGNOSTIC" | "POLARIS_CUE_OUTPUT" | "POLARIS_FORWARD_MODEL"));
        }
    }
    let output = std::env::var("POLARIS_CUE_OUTPUT").unwrap();
    let output = Path::new(&output);
    assert!(output.is_absolute() && output.is_dir());
    assert!(fs::read_dir(output).unwrap().next().is_none());
    write_new(&output.join("START.json"), &json!({
        "schema": "action-cue-v1", "kind": "diagnostic_reservoir_controller",
        "training": "supervised_readout_only", "initializations": 1,
        "train_trials": TRAIN_TRIALS, "per_horizon": PER_HORIZON, "delays": DELAYS,
        "field_seed": FIELD_SEED, "train_seed": TRAIN_SEED, "h0_seed": H0_SEED,
        "delay_cue_seed": DELAY_CUE_SEED, "delay_order_seed": DELAY_ORDER_SEED,
        "constructor_entropy": "actual initial field is retained; no seed-complete replay claim",
        "max_forwards": MAX_FORWARDS, "result_is_not_a_whole_organism_or_learning_benefit_claim": true,
    }));
    let mut field = FieldCognition::new(4, 32, 0.5);
    field.nca.unfold_rule_from_soul(&[55_u8; 32]);
    field.nca.gpu_disabled = true;
    field.settle_steps = 5;
    field.input_gain = 0.35;
    assert_eq!((field.nca.height, field.nca.width, field.nca.n_state_channels), (4, 4, 32));
    let initial = serde_json::to_value(&field).unwrap();
    write_new(&output.join("INITIAL_FIELD.json"), &initial);
    let operator = (field.nca.perception_w.clone(), field.nca.update_w.clone());
    let mut controller = Controller { field, readout: CueReadout::new(),
        field_rng: StdRng::seed_from_u64(FIELD_SEED), last_state: Array1::zeros(STATE_LEN), forwards: 0 };
    let mut log = OpenOptions::new().write(true).create_new(true).open(output.join("TRIALS.jsonl")).unwrap();
    let mut train_rng = StdRng::seed_from_u64(TRAIN_SEED);
    let mut h0_rng = StdRng::seed_from_u64(H0_SEED);
    let mut ordinal = 0;
    for _ in 0..TRAIN_TRIALS {
        episode(&mut controller, Trial::draw(&mut train_rng), 0, true, ordinal, &mut log);
        ordinal += 1;
    }
    assert_eq!(controller.readout.updates(), TRAIN_TRIALS);
    controller.readout.freeze().unwrap();
    let frozen = controller.readout.weight_bits();
    let mut h0 = Counts::default();
    for _ in 0..PER_HORIZON {
        let (label, action) = episode(&mut controller, Trial::draw(&mut h0_rng), 0, false, ordinal, &mut log);
        h0.add(label, action); ordinal += 1;
    }
    let h0_admitted = h0.balanced_accuracy().map_or(false, |x| x >= 0.75);
    let mut delayed: Vec<Counts> = DELAYS.iter().map(|_| Counts::default()).collect();
    if h0_admitted {
        let mut order: Vec<usize> = (0..DELAYS.len()).flat_map(|i| std::iter::repeat(i).take(PER_HORIZON)).collect();
        order.shuffle(&mut StdRng::seed_from_u64(DELAY_ORDER_SEED));
        let mut cues = StdRng::seed_from_u64(DELAY_CUE_SEED);
        for i in order {
            let (label, action) = episode(&mut controller, Trial::draw(&mut cues), DELAYS[i], false, ordinal, &mut log);
            delayed[i].add(label, action); ordinal += 1;
        }
    }
    assert_eq!(controller.readout.weight_bits(), frozen);
    assert_eq!(controller.field.nca.perception_w, operator.0);
    assert_eq!(controller.field.nca.update_w, operator.1);
    assert_eq!(controller.forwards, if h0_admitted { MAX_FORWARDS } else { TRAIN_TRIALS + PER_HORIZON });
    let delayed: Vec<Value> = DELAYS.iter().zip(delayed.iter()).map(|(h, counts)| {
        json!({"horizon": h, "status": if h0_admitted { "OBSERVED" } else { "NOT_STARTED_H0_NOT_QUALIFIED" },
               "measurement": counts.value()})
    }).collect();
    write_new(&output.join("OUTCOME.json"), &json!({
        "status": if h0_admitted { "DIAGNOSTIC_COMPLETED" } else { "H0_NOT_QUALIFIED_FOR_MEMORY_DIAGNOSIS" },
        "h0": h0.value(), "delayed": delayed, "forwards": controller.forwards,
        "readout_weight_bits": frozen,
        "perception_w_and_update_w_unchanged": true,
        "births": 0, "field_initializations": 1, "independent_lives_for_inference": 1,
        "memory_absence_proven": false, "NCA_learning_benefit_proven": false,
        "whole_organism_capability_proven": false,
    }));
}
