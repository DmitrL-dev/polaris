//! Authored, UNRUN actual-owner fixture. A separate admitted CPU integration-test
//! binary and a fresh isolated cwd are required. No run_cycle or persistence I/O.

use ndarray::{Array1, Array2};
use polaris_core::field_action_session::{Action, ActionSessionConfig, ActionSessionStatus};
use polaris_core::field_cognition::FieldCognition;
use polaris_core::lifecycle::Organism;
use polaris_core::nca_reasoning::NCAReasoning;
use rand::{rngs::StdRng, SeedableRng};

fn require_isolated_process() {
    assert!(cfg!(target_os = "linux"));
    assert!(!cfg!(feature = "gpu"));
    assert!(!cfg!(feature = "cuda-kernels"));
    assert!(!cfg!(feature = "tensor_cores"));
    assert!(!cfg!(feature = "audio_organs"));
    assert!(!cfg!(feature = "vision_organs"));
    assert!(!cfg!(feature = "network_smell"));
    assert_eq!(std::env::var("POLARIS_OWNER_FIXTURE").as_deref(), Ok("field-action-v1"));
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(cwd, std::path::PathBuf::from(std::env::var_os("POLARIS_OWNER_FIXTURE_CWD").unwrap()));
    assert!(std::fs::read_dir(&cwd).unwrap().next().is_none());
    for (key, _) in std::env::vars_os() {
        let key = key.to_string_lossy();
        if key.starts_with("POLARIS_") {
            assert!(matches!(key.as_ref(), "POLARIS_OWNER_FIXTURE" | "POLARIS_OWNER_FIXTURE_CWD" | "POLARIS_FORWARD_MODEL"));
        }
    }
}

fn static_field() -> FieldCognition {
    let mut nca = NCAReasoning::new(4, 4, 32, 0.5);
    // Constructor randomness is fully replaced before admission. This is an
    // authored plumbing fixture, not a trained representation or founder study.
    nca.perception_w = Array2::zeros((96, 96));
    nca.update_w = Array2::zeros((96, 32));
    nca.firing_rate = 1.0;
    nca.gpu_disabled = true;
    FieldCognition::from_parts(nca, 1, 0.0, Default::default())
}

fn computational_state(org: &Organism) -> Vec<u8> {
    let field = org.field_heart.as_ref().unwrap();
    let n = &field.nca;
    // Named serde covers all persisted field members; explicitly add every
    // admitted serde-skipped NCA datum and full forward-model telemetry.
    // Avoid ndarray Debug formatting, which can elide middle elements.
    assert!(n.compose.is_none() && n.frozen_fire_rolls.is_none() && n.gpu_seeds.is_none());
    let complete = serde_json::json!({
        "field": field,
        "grid_bits": n.grid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "perception_bits": n.perception_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "update_bits": n.update_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "forward_model": &field.forward_model,
        "gpu_disabled": n.gpu_disabled,
        "gpu_steps": n.gpu_steps_taken, "cpu_steps": n.cpu_steps_taken,
        "residual_bits": n.last_settle_residual.to_bits(),
        "residual_rms_bits": n.last_settle_residual_rms.to_bits(),
        "stabilizer": [n.last_stabilizer_report.nonfinite_input_values,
            n.last_stabilizer_report.stable_fallback_channels,
            n.last_stabilizer_report.nonfinite_output_values],
        "invalid_norm_target": n.last_stabilizer_report.invalid_norm_target,
        "kernels": &n.percept_kernels, "scales": &n.percept_scales,
        "session": serde_json::to_value(org).unwrap().get("field_action_session").unwrap(),
    });
    // Compare deterministic serialized bytes, not Value float equality (-0 == +0).
    serde_json::to_vec(&complete).unwrap()
}

#[test]
#[ignore = "requires separate admitted CPU binary, fresh empty Linux cwd and sanitized environment"]
fn actual_organism_field_action_owner_contract() {
    require_isolated_process();
    let mut org = Organism::new(16, 4, 1000.0, 1500.0);
    org.field_heart = Some(static_field());
    assert_eq!(org.field_action_status(), None);
    let off = serde_json::to_value(&org).unwrap();
    assert!(off.get("field_action_session").is_none());
    let old_named: Organism = serde_json::from_value(off).unwrap();
    assert_eq!(old_named.field_action_status(), None);

    let input = Array1::from_iter((0..32).map(|i| (i as f32 - 16.0) / 32.0));
    let mut rng = StdRng::seed_from_u64(0x4143_5449_4f4e_5631);
    org.start_field_action_sandbox(ActionSessionConfig::default()).unwrap();
    assert_eq!(org.field_action_status(), Some(ActionSessionStatus::Idle));
    let first = org.step_field_action_sandbox(&input, &mut rng).unwrap();
    assert_eq!(first.action, Action::A); // declared zero-head tie
    assert_eq!((first.before_position, first.after_position, first.observed_displacement), (0, -1, -1));
    assert_eq!(first.prediction.to_bits(), 0.0_f64.to_bits());
    assert_eq!(first.head_revision, 1);
    assert_eq!(org.field_action_head(Action::A).unwrap()[512].to_bits(), (-0.05_f64).to_bits());
    assert!(org.field_action_head(Action::B).unwrap().iter().all(|v| *v == 0.0));

    // Ordinary clone and both current named serde encodings keep learned data
    // but cannot act. No save_state, publication, main or external action called.
    // Constructor and fixture do make the declared read-only directory checks.
    let mut clone = org.clone();
    assert_eq!(clone.field_action_status(), Some(ActionSessionStatus::Unbound));
    assert_eq!(clone.field_action_head(Action::A), org.field_action_head(Action::A));
    assert_eq!(clone.field_action_position(), Some(-1));
    let before_rng = rng.clone();
    assert!(clone.step_field_action_sandbox(&input, &mut rng).is_err());
    assert_eq!(rng, before_rng);
    assert!(clone.start_field_action_sandbox(ActionSessionConfig::default()).is_err());
    let json = serde_json::to_vec(&org).unwrap();
    let json_copy: Organism = serde_json::from_slice(&json).unwrap();
    let mut cbor = Vec::new();
    ciborium::into_writer(&org, &mut cbor).unwrap();
    let cbor_copy: Organism = ciborium::from_reader(cbor.as_slice()).unwrap();
    for restored in [&json_copy, &cbor_copy] {
        assert_eq!(restored.field_action_status(), Some(ActionSessionStatus::Unbound));
        assert_eq!(restored.field_action_head(Action::A), org.field_action_head(Action::A));
        assert_eq!(restored.field_action_position(), org.field_action_position());
        assert_eq!(restored.field_action_counters(), org.field_action_counters());
    }
    assert_eq!(org.field_action_status(), Some(ActionSessionStatus::Idle));

    // Swapping identical cloned field bytes does not convey private authority.
    let foreign = org.field_heart.as_ref().unwrap().clone();
    let original = org.field_heart.replace(foreign).unwrap();
    assert_eq!(org.field_action_status(), Some(ActionSessionStatus::Unbound));
    let before = computational_state(&org);
    assert!(org.step_field_action_sandbox(&input, &mut rng).is_err());
    assert_eq!(before, computational_state(&org));
    assert_eq!(rng, before_rng);
    org.field_heart = Some(original); // same original owner instance, not rebind

    // Snapshot restores the declared computational subset and independent RNG;
    // resource telemetry is intentionally not rewound or equated to replay.
    let saved = org.snapshot_field_action_idle(&rng).unwrap();
    let second = org.step_field_action_sandbox(&input, &mut rng).unwrap();
    assert_eq!(second.action, Action::B);
    let after = computational_state(&org);
    let after_rng = rng.clone();
    org.restore_field_action_idle(saved, &mut rng).unwrap();
    let replay = org.step_field_action_sandbox(&input, &mut rng).unwrap();
    assert_eq!(second, replay);
    assert_eq!(after, computational_state(&org));
    assert_eq!(after_rng, rng);

    // Head-only blocks direct percept learning too; repair still has authority
    // to preserve the field and revokes its action binding before writing.
    let field = org.field_heart.as_mut().unwrap();
    let before_rule = field.nca.update_w.clone();
    assert!(field.learn(&input, 0.5, 1.0).is_nan());
    assert_eq!(field.nca.update_w, before_rule);
    field.nca.update_w[[0, 0]] = 2.0;
    assert!(field.repair_operator_magnitude(0.01, 0.01).is_some());
    assert_eq!(org.field_action_status(), Some(ActionSessionStatus::Unbound));
    assert!(org.field_action_head(Action::A).unwrap().iter().any(|v| *v != 0.0));
    assert!(std::fs::read_dir(std::env::current_dir().unwrap()).unwrap().next().is_none());
}

#[test]
fn original_lifecycle_consumes_the_same_action_adapter() {
    let source = include_str!("../src/lifecycle.rs");
    let cycle = source.split("pub fn run_cycle<F>").nth(1).unwrap();
    let producer = cycle.find("let field_forward = timed_forward_field_percept(").unwrap();
    let consumer = cycle.find("crate::organism_field_action::consume_owned_forward(").unwrap();
    let projection = cycle.find("let field_state = field_forward.state;").unwrap();
    assert!(producer < consumer && consumer < projection);
    assert!(cycle[..producer].contains("self.preflight_field_action_forward("));
    assert!(cycle.contains("let applied = if action_head_only { false } else {"));
    assert!(cycle.contains("&& !self.field_action_is_bound()"));
    let adapter = include_str!("../src/organism_field_action.rs");
    assert!(adapter.contains("let actual = timed_forward_field_percept("));
    assert!(adapter.contains("match consume_owned_forward(field, session, &actual)"));
    // This source assertion is a reachability check, not execution of run_cycle.
}
