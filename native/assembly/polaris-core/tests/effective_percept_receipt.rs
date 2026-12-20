//! Bounded CPU contract fixtures; never construct or run an Organism.
//! Link this harness to the real CPU polaris_core library, using one test thread.
use ndarray::{array, Array1};
use polaris_core::field_cognition::{
    FieldCognition, FieldPerceptSources, HeardPerceptSource, EFFECTIVE_PERCEPT_LEARNING_CONTRACT,
};
use polaris_core::lifecycle::{
    forward_field_percept, learn_field_percept, timed_forward_field_percept,
    timed_learn_field_percept,
};
// The frozen baseline source uses this crate path.
pub use polaris_core::nca_reasoning;
use rand::{rngs::StdRng, RngCore, SeedableRng};
use std::collections::VecDeque;
use std::ffi::OsString;
use std::sync::{Mutex, MutexGuard};

#[allow(dead_code)]
#[path = "fixtures/field_cognition_ad799ef.rs"]
mod baseline;

static ENV: Mutex<()> = Mutex::new(());
struct TestEnv {
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}
impl TestEnv {
    fn new(overrides: &[(&'static str, &str)]) -> Self {
        let lock = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let names = [
            "POLARIS_FIELD_FOLD_PERCEPT",
            "POLARIS_FIELD_MIN_SEED_RMS",
            "POLARIS_FIELD_DEAD_GUARD",
            "POLARIS_FIELD_SETTLE_STEPS",
            "POLARIS_FIELD_INPUT_GAIN",
            "POLARIS_FIELD_GROWTH",
            "POLARIS_NCA_PAR_MIN_CELLS",
            "POLARIS_NCA_PAR_READ",
            "POLARIS_NCA_PARALLEL",
            "POLARIS_FORWARD_MODEL",
            "POLARIS_FORWARD_MODEL_STEPS",
            "POLARIS_FORWARD_MODEL_INTERVAL",
            "POLARIS_FORWARD_SHUFFLE_DEPTH",
            "POLARIS_TEXT_PERCEPT_WINDOW",
        ];
        let saved = names
            .into_iter()
            .map(|name| (name, std::env::var_os(name)))
            .collect();
        for name in names {
            std::env::remove_var(name);
        }
        // Identical in every test because baseline and live telemetry use OnceLock.
        std::env::set_var("POLARIS_FORWARD_MODEL", "1");
        std::env::set_var("POLARIS_FORWARD_MODEL_STEPS", "1");
        std::env::set_var("POLARIS_FORWARD_MODEL_INTERVAL", "1");
        std::env::set_var("POLARIS_FORWARD_SHUFFLE_DEPTH", "2");
        for (name, value) in overrides {
            std::env::set_var(name, value);
        }
        Self { saved, _lock: lock }
    }
}
impl Drop for TestEnv {
    fn drop(&mut self) {
        for (name, old) in &self.saved {
            if let Some(value) = old {
                std::env::set_var(name, value);
            } else {
                std::env::remove_var(name);
            }
        }
    }
}
fn bits<'a>(xs: impl IntoIterator<Item = &'a f32>) -> Vec<u32> {
    xs.into_iter().map(|x| x.to_bits()).collect()
}
fn field(nch: usize) -> FieldCognition {
    let mut f = FieldCognition::new(6, nch, 0.5);
    f.nca.gpu_disabled = true;
    f.nca.unfold_rule_from_soul(&[17u8; 32]);
    f.nca.standardize = false;
    f.nca.tanh_bound = true;
    f.nca.leak_rate = 0.02;
    f.nca.anchor_beta = 0.0;
    f.nca.firing_rate = 0.55;
    f.nca.reset();
    f.settle_steps = 2;
    f.input_gain = 0.0;
    f
}
fn frozen(f: &FieldCognition) -> baseline::FieldCognition {
    baseline::FieldCognition {
        nca: f.nca.clone(),
        settle_steps: f.settle_steps,
        input_gain: f.input_gain,
        forward_model: Default::default(),
    }
}
fn weights(f: &FieldCognition) -> (Vec<u32>, Vec<u32>) {
    (bits(f.nca.perception_w.iter()), bits(f.nca.update_w.iter()))
}
fn prefix(input: &Array1<f32>, nch: usize) -> Array1<f32> {
    let mut out = Array1::zeros(nch);
    for (a, b) in out.iter_mut().zip(input.iter()) {
        *a = *b;
    }
    out
}
fn heard_sources() -> FieldPerceptSources {
    FieldPerceptSources {
        heard: HeardPerceptSource::ExternalHeard,
        ..Default::default()
    }
}
fn combined(input: &Array1<f32>, text: Option<&Array1<f32>>) -> Array1<f32> {
    let mut out = input.clone();
    if let Some(text) = text {
        for (a, b) in out.iter_mut().zip(text.iter()) {
            *a = (*a + *b) * 0.5;
        }
    }
    out
}
fn baseline_forward(
    f: &mut baseline::FieldCognition,
    input: &Array1<f32>,
    text: Option<&Array1<f32>>,
    microcycles: usize,
    rng: &mut StdRng,
) -> Array1<f32> {
    if text.is_some() {
        let saved = f.input_gain;
        f.input_gain = saved.max(0.35);
        let state = f.forward_microcycles(&combined(input, text), microcycles, rng);
        f.input_gain = saved;
        state
    } else {
        f.forward_microcycles(input, microcycles, rng)
    }
}
fn assert_forward_parity(
    f: &FieldCognition,
    old: &baseline::FieldCognition,
    state: &Array1<f32>,
    old_state: &Array1<f32>,
    rng: &StdRng,
    old_rng: &StdRng,
) {
    assert_eq!(bits(state), bits(old_state), "full forward output changed");
    assert_eq!(
        bits(f.nca.grid.iter()),
        bits(old.nca.grid.iter()),
        "grid, identity or goal bits changed"
    );
    assert_eq!(
        bits(f.nca.perception_w.iter()),
        bits(old.nca.perception_w.iter())
    );
    assert_eq!(bits(f.nca.update_w.iter()), bits(old.nca.update_w.iter()));
    assert_eq!(
        f.nca.last_settle_residual.to_bits(),
        old.nca.last_settle_residual.to_bits()
    );
    assert_eq!(
        f.nca.last_settle_residual_rms.to_bits(),
        old.nca.last_settle_residual_rms.to_bits()
    );
    assert_eq!(f.input_gain.to_bits(), old.input_gain.to_bits());
    assert_eq!(f.settle_steps, old.settle_steps);
    assert_eq!(
        format!("{:?}", f.forward_model),
        format!("{:?}", old.forward_model)
    );
    let mut a = rng.clone();
    let mut b = old_rng.clone();
    for _ in 0..8 {
        assert_eq!(a.next_u64(), b.next_u64(), "forward consumed different RNG");
    }
}

/// Test the production lifecycle consumer, comparing actual parameter writes
/// with exact-seed learning and with the old raw-input target.
fn exercise_consumer(
    input: Array1<f32>,
    text: Option<Array1<f32>>,
    sources: FieldPerceptSources,
    known_seed: Option<Array1<f32>>,
    must_differ_from_raw: bool,
) {
    let mut f = field(2);
    let mut old = frozen(&f);
    let mut rng = StdRng::seed_from_u64(0xC0FFEE);
    let mut old_rng = rng.clone();
    let expected = old.seed_for_contract_test(&combined(&input, text.as_ref()));
    if let Some(known_seed) = known_seed {
        assert_eq!(bits(&expected), bits(&known_seed));
    }
    let mut sensor = polaris_core::substrate_sensor::SubstrateSensor::new();
    let output = timed_forward_field_percept(
        &mut sensor,
        input.len(),
        &mut f,
        &input,
        text.as_ref(),
        sources,
        2,
        &mut rng,
    );
    let old_output = baseline_forward(&mut old, &input, text.as_ref(), 2, &mut old_rng);
    assert_forward_parity(&f, &old, &output.state, &old_output, &rng, &old_rng);
    assert_eq!(bits(output.percept.seed()), bits(&expected));
    assert_eq!(
        output.percept.learning_contract(),
        EFFECTIVE_PERCEPT_LEARNING_CONTRACT
    );
    assert_eq!(output.percept.sources().heard, sources.heard);
    assert_eq!(output.percept.sources().reafferent, sources.reafferent);
    assert_eq!(
        output.percept.sources().text_blended,
        text.as_ref().is_some_and(|x| !x.is_empty()) && !input.is_empty()
    );
    let before = weights(&f);
    let mut expected_field = f.clone();
    expected_field.learn(&expected, 1e-5, 1.0);
    let mut raw_field = f.clone();
    raw_field.learn(&prefix(&input, 2), 1e-5, 1.0);
    let mut history = VecDeque::new();
    assert!(timed_learn_field_percept(
        &mut sensor,
        input.len(),
        &mut f,
        output.percept,
        &mut history,
        1e-5,
        1.0
    )
    .unwrap());
    assert_eq!(
        weights(&f),
        weights(&expected_field),
        "actual learning did not consume receipt"
    );
    assert_ne!(
        weights(&f),
        before,
        "fixture must exercise actual learning, not diagnostics"
    );
    assert_eq!(history.len(), 1);
    assert_eq!(
        bits(history.back().unwrap()),
        bits(&expected),
        "probe history lost observed seed"
    );
    if must_differ_from_raw {
        assert_ne!(bits(&expected), bits(&prefix(&input, 2)));
        assert_ne!(
            weights(&f),
            weights(&raw_field),
            "raw-input target substitution survived"
        );
    } else {
        assert_eq!(weights(&f), weights(&raw_field));
    }
}

#[test]
fn effective_percept_hearing_changes_actual_learning_and_probe_history() {
    let _env = TestEnv::new(&[]);
    exercise_consumer(
        array![2., -4., 6., -8.],
        Some(array![10., 20.]),
        heard_sources(),
        Some(array![6., 8.]),
        true,
    );
    exercise_consumer(
        array![2., -4., 6., -8.],
        Some(array![18., 28.]),
        heard_sources(),
        Some(array![10., 12.]),
        true,
    );
}
#[test]
fn effective_percept_ordinary_and_short_inputs_preserve_learning() {
    let _env = TestEnv::new(&[]);
    exercise_consumer(
        array![2., -4., 6., -8.],
        None,
        Default::default(),
        Some(array![2., -4.]),
        false,
    );
    exercise_consumer(
        array![0.7],
        None,
        Default::default(),
        Some(array![0.7, 0.]),
        false,
    );
}
#[test]
fn effective_percept_fold_consumes_tail_and_preserves_nondegenerate_prefix() {
    let _env = TestEnv::new(&[("POLARIS_FIELD_FOLD_PERCEPT", "1")]);
    exercise_consumer(
        array![0., 0., 4., -8.],
        None,
        Default::default(),
        Some(array![4. / 2f32.sqrt(), -8. / 2f32.sqrt()]),
        true,
    );
    exercise_consumer(
        array![2., -4., 6., -8.],
        None,
        Default::default(),
        Some(array![2., -4.]),
        false,
    );
}
#[test]
fn effective_percept_min_rms_and_hearing_use_observed_scaled_seed() {
    let _env = TestEnv::new(&[("POLARIS_FIELD_MIN_SEED_RMS", "0.1")]);
    exercise_consumer(array![0.02, -0.02], None, Default::default(), None, true);
    exercise_consumer(
        array![0., 0., 6., -8.],
        Some(array![0.04, -0.04]),
        heard_sources(),
        None,
        true,
    );
}
#[test]
fn effective_percept_receipts_are_owned_per_forward_and_provenance_is_retained() {
    let _env = TestEnv::new(&[]);
    let mut f = field(2);
    let mut rng = StdRng::seed_from_u64(3);
    let mut history = VecDeque::new();
    let sources = [
        heard_sources(),
        FieldPerceptSources {
            reafferent: true,
            ..Default::default()
        },
        FieldPerceptSources {
            heard: HeardPerceptSource::InjectedCausalProbe,
            reafferent: true,
            ..Default::default()
        },
        Default::default(),
    ];
    for (i, sources) in sources.into_iter().enumerate() {
        let input = array![i as f32 + 0.25, -0.75];
        let text = array![0.5, 0.8];
        let text = if i == 3 { None } else { Some(&text) };
        let expected = combined(&input, text);
        let result = forward_field_percept(&mut f, &input, text, sources, 1, &mut rng);
        assert_eq!(result.percept.sources().heard, sources.heard);
        assert_eq!(result.percept.sources().reafferent, sources.reafferent);
        assert!(learn_field_percept(&mut f, result.percept, &mut history, 1e-6, 1.0).unwrap());
        assert_eq!(bits(history.back().unwrap()), bits(&expected));
    }
    assert_eq!(history.len(), 4);
    assert_ne!(bits(&history[0]), bits(&history[3]));
}
#[test]
fn effective_percept_gated_consumer_preserves_gate_and_ring_capacity() {
    let _env = TestEnv::new(&[]);
    for len in [4, 8] {
        let mut f = field(2);
        let mut rng = StdRng::seed_from_u64(5);
        let mut history: VecDeque<_> = (0..len)
            .map(|i| array![0.2 + 0.05 * i as f32, -0.3])
            .collect();
        let old_history = history.clone();
        let result = forward_field_percept(
            &mut f,
            &array![0.2, -0.4],
            Some(&array![0.8, 0.2]),
            heard_sources(),
            1,
            &mut rng,
        );
        let seed = result.percept.seed().clone();
        let mut expected = f.clone();
        let probes: Vec<_> = history.iter().cloned().collect();
        let applied = expected.learn_gated(&seed, 1e-6, 1.0, &probes, 1e-3);
        assert_eq!(
            learn_field_percept(&mut f, result.percept, &mut history, 1e-6, 1.0).unwrap(),
            applied
        );
        assert_eq!(weights(&f), weights(&expected));
        assert_eq!(history.len(), (len + 1).min(8));
        assert_eq!(bits(history.back().unwrap()), bits(&seed));
        assert_eq!(
            history.front(),
            old_history.get(if len == 8 { 1 } else { 0 })
        );
    }
}
#[test]
fn effective_percept_forward_matches_frozen_source_across_runtime_branches() {
    let _env = TestEnv::new(&[]);
    for gain in [0.0, 0.4] {
        for microcycles in [0, 1, 3] {
            let mut f = field(2);
            f.input_gain = gain;
            let mut old = frozen(&f);
            let mut rng = StdRng::seed_from_u64(0xFACE);
            let mut old_rng = rng.clone();
            for i in 0..3 {
                let input = array![0.25 + i as f32 * 0.1, -0.6, 0.9];
                let result = forward_field_percept(
                    &mut f,
                    &input,
                    None,
                    Default::default(),
                    microcycles,
                    &mut rng,
                );
                let before = old.forward_microcycles(&input, microcycles, &mut old_rng);
                assert_forward_parity(&f, &old, &result.state, &before, &rng, &old_rng);
                assert_eq!(
                    result.percept.config().effective_microcycles,
                    microcycles.clamp(1, 256)
                );
                assert_eq!(
                    result.percept.config().effective_input_gain_bits,
                    gain.to_bits()
                );
            }
        }
    }
}
#[test]
fn effective_percept_runtime_gain_receipt_precedes_text_restore() {
    let _env = TestEnv::new(&[
        ("POLARIS_FIELD_INPUT_GAIN", "0.6"),
        ("POLARIS_FIELD_SETTLE_STEPS", "3"),
    ]);
    let mut f = field(2);
    f.input_gain = 0.1;
    let mut old = frozen(&f);
    let mut rng = StdRng::seed_from_u64(4);
    let mut old_rng = rng.clone();
    let input = array![0.2, -0.4];
    let text = array![0.6, 0.8];
    let result = forward_field_percept(&mut f, &input, Some(&text), heard_sources(), 2, &mut rng);
    let old_state = baseline_forward(&mut old, &input, Some(&text), 2, &mut old_rng);
    assert_forward_parity(&f, &old, &result.state, &old_state, &rng, &old_rng);
    assert_eq!(
        result.percept.config().effective_input_gain_bits,
        0.6f32.to_bits()
    );
    assert_eq!(result.percept.config().effective_settle_steps, 3);
    assert_eq!(f.input_gain.to_bits(), 0.1f32.to_bits());
}
#[test]
fn effective_percept_min_rms_replay_is_characterized_without_new_gate_policy() {
    let _env = TestEnv::new(&[("POLARIS_FIELD_MIN_SEED_RMS", "0.1")]);
    let mut f = field(2);
    let mut rng = StdRng::seed_from_u64(8);
    for input in [
        array![0., 0.],
        array![1e-10, -1e-10],
        array![0.02, -0.03],
        array![1e-8, -1e-8],
    ] {
        let result = forward_field_percept(&mut f, &input, None, Default::default(), 1, &mut rng);
        let stored = result.percept.seed().clone();
        let expected_replay = frozen(&f).seed_for_contract_test(&stored);
        let replay = f.forward_microcycles_with_receipt(&stored, 1, Default::default(), &mut rng);
        assert_eq!(bits(replay.percept.seed()), bits(&expected_replay));
        println!(
            "min-RMS replay input={:?} stored_bits={:?} replay_bits={:?}",
            input,
            bits(&stored),
            bits(replay.percept.seed())
        );
        if input[0] == 1e-8 {
            assert_ne!(
                bits(&stored),
                bits(replay.percept.seed()),
                "the 256x cap causes a second transform during existing probe replay"
            );
        }
        if input[0] <= 1e-10 {
            assert_eq!(bits(&stored), bits(&input));
        }
    }
}
#[test]
fn effective_percept_finite_handling_and_empty_seed_match_frozen_source() {
    let _env = TestEnv::new(&[("POLARIS_FIELD_FOLD_PERCEPT", "1")]);
    for (nch, input) in [
        (2, array![f32::NAN, 0., 4., f32::INFINITY]),
        (2, array![-0.0, 0.0]),
        (0, array![0.4, -0.6]),
    ] {
        let mut f = field(nch);
        let mut old = frozen(&f);
        let mut rng = StdRng::seed_from_u64(11);
        let mut old_rng = rng.clone();
        let seed = old.seed_for_contract_test(&input);
        let result = forward_field_percept(&mut f, &input, None, Default::default(), 1, &mut rng);
        let old_state = old.forward_microcycles(&input, 1, &mut old_rng);
        assert_eq!(bits(result.percept.seed()), bits(&seed));
        assert_forward_parity(&f, &old, &result.state, &old_state, &rng, &old_rng);
    }
}
#[test]
fn effective_percept_runtime_calls_the_consumers_not_only_diagnostics() {
    let src = include_str!("../src/lifecycle.rs");
    let runtime = src
        .split("pub fn run_cycle<F>")
        .nth(1)
        .expect("production run_cycle");
    let forward = runtime
        .split("let field_forward = timed_forward_field_percept(")
        .nth(1)
        .expect("runtime must call tested forward helper");
    assert!(forward.contains("field_percept_receipt = field_forward.percept;"));
    let learning = forward
        .split("let applied = match timed_learn_field_percept(")
        .nth(1)
        .expect("runtime must call tested learning consumer");
    let args = learning.split(");").next().unwrap();
    assert!(args.contains("field_percept_receipt"));
    assert!(args.contains("&mut self.field_probe_battery"));
    assert!(
        !args.contains("input"),
        "raw caller input must not reach this target consumer"
    );
    assert!(!forward
        .split("let applied = match timed_learn_field_percept(")
        .next()
        .unwrap()
        .contains("field_target[i] = input[i]"));
    assert!(src.contains("let had_pending_heard_text = self.pending_heard_text.is_some();"));
    assert!(src.contains("field_percept_sources.reafferent = true;"));
    assert!(src.contains("HeardPerceptSource::InjectedCausalProbe"));
    let timed_forward = src
        .split("pub fn timed_forward_field_percept<")
        .nth(1)
        .unwrap()
        .split("pub fn timed_learn_field_percept(")
        .next()
        .unwrap();
    assert!(timed_forward
        .contains("forward_field_percept(field, input, text_input, sources, microcycles, rng)"));
    let timed_learn = src
        .split("pub fn timed_learn_field_percept(")
        .nth(1)
        .unwrap()
        .split("pub fn forward_field_percept<")
        .next()
        .unwrap();
    assert!(
        timed_learn.contains("learn_field_percept(field, percept, probe_battery, lr, modulation)")
    );
}

#[test]
fn effective_percept_wrong_shape_rejects_before_weights_or_history_change() {
    let _env = TestEnv::new(&[]);
    let mut origin = field(2);
    let mut rng = StdRng::seed_from_u64(13);
    for changed_channels in [true, false] {
        let receipt = origin
            .forward_microcycles_with_receipt(&array![0.4, -0.6], 1, Default::default(), &mut rng)
            .percept;
        let mut target = if changed_channels {
            field(3)
        } else {
            let mut smaller = FieldCognition::new(4, 2, 0.5);
            smaller.nca.gpu_disabled = true;
            smaller
        };
        let before_weights = weights(&target);
        let before_grid = bits(target.nca.grid.iter());
        let mut history = VecDeque::from([array![0.7, 0.8]]);
        let before_history = history.clone();
        let error = learn_field_percept(&mut target, receipt, &mut history, 1e-4, 1.0).unwrap_err();
        assert_eq!(error.observed.state_channels, 2);
        assert_ne!(error.observed, error.target);
        assert_eq!(weights(&target), before_weights);
        assert_eq!(bits(target.nca.grid.iter()), before_grid);
        assert_eq!(history, before_history);
    }
}

#[test]
fn effective_percept_dead_guard_early_return_preserves_seed_state_and_rng() {
    let _env = TestEnv::new(&[
        ("POLARIS_FIELD_DEAD_GUARD", "1"),
        ("POLARIS_FIELD_MIN_SEED_RMS", "0.15"),
    ]);
    let mut f = field(2);
    f.nca.perception_w.fill(0.0);
    f.nca.update_w.fill(0.0);
    f.nca.anchor_beta = 1.0;
    f.nca.leak_rate = 0.0;
    f.nca.tanh_bound = false;
    f.nca.firing_rate = 1.0;
    let mut old = frozen(&f);
    let mut rng = StdRng::seed_from_u64(0xD15EA5E);
    let mut old_rng = rng.clone();
    let input = array![0.02, -0.02];
    let result = forward_field_percept(&mut f, &input, None, Default::default(), 1, &mut rng);
    let old_state = old.forward_microcycles(&input, 1, &mut old_rng);
    assert_forward_parity(&f, &old, &result.state, &old_state, &rng, &old_rng);
    assert_eq!(
        bits(result.percept.seed()),
        bits(&old.seed_for_contract_test(&input))
    );
    let mut just_seeded = f.nca.clone();
    just_seeded.reset();
    just_seeded.seed_query(result.percept.seed());
    assert_eq!(
        bits(&result.state),
        bits(&just_seeded.read_state_only()),
        "fixture must reach the dead-guard reseed return"
    );
    assert!(result.state.iter().any(|x| *x != 0.0));
}

#[test]
fn effective_percept_production_encoder_with_lifecycle_seed_and_window_reaches_consumer() {
    let _env = TestEnv::new(&[]);
    // Same constructor/seed expansion/default window as encode_text_percept.
    // That private Organism owner itself is deliberately not instantiated here.
    let mut x = (0.5f32.to_bits() as u64) ^ 0x9E37_79B9_7F4A_7C15;
    if x == 0 {
        x = 1;
    }
    let mut soul32 = [0u8; 32];
    for b in soul32.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 32) as u8;
    }
    let encoder = polaris_core::bulk_trainer::CorpusEncoder::new(&soul32, 2, 96);
    let encoded = encoder.encode_window("след после действия".as_bytes());
    assert!(encoded.iter().all(|x| x.is_finite()));
    exercise_consumer(
        array![0.2, -0.4, 0.6, -0.8],
        Some(encoded),
        heard_sources(),
        None,
        true,
    );
    let src = include_str!("../src/lifecycle.rs");
    let encoder_owner = src
        .split("fn encode_text_percept(")
        .nth(1)
        .unwrap()
        .split("pub fn encode_state_as_observation")
        .next()
        .unwrap();
    assert!(encoder_owner.contains("self.soul_seed_f32().to_bits() as u64"));
    assert!(encoder_owner.contains("text_percept_window()"));
    let window = src
        .split("fn text_percept_window()")
        .nth(1)
        .unwrap()
        .split("const ")
        .next()
        .unwrap();
    assert!(window.contains(".unwrap_or(96)"));
}

#[test]
fn effective_percept_unlearned_forward_cannot_become_next_cycle_target() {
    let _env = TestEnv::new(&[]);
    let mut f = field(2);
    let mut rng = StdRng::seed_from_u64(19);
    let history_before = VecDeque::from([array![0.7, 0.8]]);
    let mut history = history_before.clone();
    let skipped = forward_field_percept(
        &mut f,
        &array![0.2, -0.3],
        Some(&array![0.8, 0.7]),
        heard_sources(),
        1,
        &mut rng,
    );
    let old_seed = skipped.percept.seed().clone();
    let before = weights(&f);
    // A sleeping/no-learning branch simply drops this local receipt. There is
    // no global "latest seed" that could leak into a later wake's target.
    drop(skipped);
    assert_eq!(weights(&f), before);
    assert_eq!(history, history_before);
    let next = forward_field_percept(
        &mut f,
        &array![-0.4, 0.9],
        None,
        Default::default(),
        1,
        &mut rng,
    );
    let seed = next.percept.seed().clone();
    assert_ne!(bits(&seed), bits(&old_seed));
    learn_field_percept(&mut f, next.percept, &mut history, 1e-5, 1.0).unwrap();
    assert_eq!(bits(history.back().unwrap()), bits(&seed));
    assert_eq!(history.len(), history_before.len() + 1);
    let src = include_str!("../src/lifecycle.rs");
    let runtime = src.split("pub fn run_cycle<F>").nth(1).unwrap();
    let awake = runtime.split("if field_learning_awake {").nth(1).unwrap();
    assert!(awake
        .split("} else if self.cycle % 50 == 0")
        .next()
        .unwrap()
        .contains("timed_learn_field_percept("));
    assert!(runtime.contains("let field_percept_receipt;"));
}
