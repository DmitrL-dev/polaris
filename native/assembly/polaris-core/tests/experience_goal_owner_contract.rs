//! Authored SOURCE-ONLY contract. Requires a separately admitted CPU binary,
//! empty Linux cwd and exact environment. This is not a learning cohort.
use ndarray::Array2;
use polaris_core::field_action_experience::GoalPosition;
use polaris_core::field_action_session::{
    Action, ActionSessionConfig, ActionSessionMode, ActionSessionStatus, ExperienceChoiceReason,
    EXPERIENCE_EXPLORATION_THRESHOLD,
};
use polaris_core::field_cognition::FieldCognition;
use polaris_core::lifecycle::Organism;
use polaris_core::nca_reasoning::NCAReasoning;
use polaris_core::organism_field_action::ExperienceGoalRngs;
use rand::{rngs::StdRng, RngCore, SeedableRng};

fn isolated_process() {
    assert!(cfg!(target_os = "linux"));
    assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels") && !cfg!(feature = "tensor_cores"));
    assert!(!cfg!(feature = "audio_organs") && !cfg!(feature = "vision_organs") && !cfg!(feature = "network_smell"));
    assert_eq!(std::env::var("POLARIS_OWNER_FIXTURE").as_deref(), Ok("experience-goal-v1"));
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

fn field() -> FieldCognition {
    let mut n = NCAReasoning::new(4, 4, 32, 0.5);
    n.perception_w = Array2::zeros((96, 96));
    n.update_w = Array2::zeros((96, 32));
    n.firing_rate = 1.0;
    n.gpu_disabled = true;
    FieldCognition::from_parts(n, 1, 0.0, Default::default())
}

fn state(org: &Organism) -> Vec<u8> {
    let f = org.field_heart.as_ref().unwrap();
    let n = &f.nca;
    assert!(n.compose.is_none() && n.frozen_fire_rolls.is_none() && n.gpu_seeds.is_none());
    let all = serde_json::json!({
        "field": f, "forward_model": &f.forward_model,
        "grid_bits": n.grid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "perception_bits": n.perception_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "update_bits": n.update_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "gpu_disabled": n.gpu_disabled, "gpu_steps": n.gpu_steps_taken,
        "cpu_steps": n.cpu_steps_taken,
        "residual_bits": n.last_settle_residual.to_bits(),
        "rms_bits": n.last_settle_residual_rms.to_bits(),
        "stabilizer": [n.last_stabilizer_report.nonfinite_input_values,
            n.last_stabilizer_report.stable_fallback_channels,
            n.last_stabilizer_report.nonfinite_output_values],
        "invalid_norm": n.last_stabilizer_report.invalid_norm_target,
        "kernels": &n.percept_kernels, "scales": &n.percept_scales,
        "session": serde_json::to_value(org).unwrap().get("field_action_session").unwrap(),
    });
    serde_json::to_vec(&all).unwrap()
}

/// Synthetic branch coverage only: inspect raw RNG bits, never observations,
/// goal correctness or performance. The real streams remain unconsumed.
fn fixture_rngs_memory_opposes_babble() -> ExperienceGoalRngs {
    for offset in 0..256_u64 {
        let streams = ExperienceGoalRngs::from_seed(0x4252_2026_1005 + offset);
        let mut policy = streams.policy_state().clone();
        let _first_explore = policy.next_u64();
        let _first_tie = policy.next_u64();
        let first_babble = policy.next_u64();
        let second_explore = policy.next_u64();
        let _second_tie = policy.next_u64();
        let second_babble = policy.next_u64();
        if first_babble & 1 == 1 && second_explore >= EXPERIENCE_EXPLORATION_THRESHOLD
            && second_babble & 1 == 0 {
            return streams;
        }
    }
    panic!("fixed synthetic branch-coverage seed range exhausted");
}

#[test]
#[ignore = "requires separately admitted CPU binary, fresh empty Linux cwd and sanitized environment"]
fn actual_experience_goal_owner_observes_records_and_restores() {
    isolated_process();
    let mut org = Organism::new(16, 4, 1000.0, 1500.0);
    org.field_heart = Some(field());
    assert_eq!(org.field_action_status(), None);
    assert_eq!(org.field_action_experience_memory(), None);
    org.start_experience_goal_sandbox(ActionSessionConfig::default()).unwrap();
    assert_eq!(org.field_action_mode(), Some(ActionSessionMode::ExperienceGoalV1));
    let mut rngs = fixture_rngs_memory_opposes_babble();
    let goal = GoalPosition::new(0).unwrap();
    let mut legacy_rng = StdRng::seed_from_u64(71);
    let before = state(&org);
    let legacy_before = legacy_rng.clone();
    assert!(org.step_field_action_sandbox(&ndarray::Array1::zeros(32), &mut legacy_rng).is_err());
    assert!(org.snapshot_field_action_idle(&legacy_rng).is_err());
    assert_eq!(before, state(&org));
    assert_eq!(legacy_before, legacy_rng);

    // Independent exact draw accounting: one genuine producer on a field clone
    // predicts the field stream; three raw draws predict the policy stream.
    let mut expected_field = org.field_heart.as_ref().unwrap().clone();
    let mut expected_field_rng = rngs.field_state().clone();
    let mut expected_policy_rng = rngs.policy_state().clone();
    for _ in 0..3 { expected_policy_rng.next_u64(); }
    polaris_core::lifecycle::timed_forward_field_percept(
        &mut polaris_core::substrate_sensor::SubstrateSensor::new(), 16,
        &mut expected_field, &ndarray::Array1::zeros(32), None,
        polaris_core::field_cognition::FieldPerceptSources { reafferent: true, ..Default::default() },
        1, &mut expected_field_rng);
    let first = org.step_experience_goal_sandbox(goal, &mut rngs).unwrap();
    assert_eq!(rngs.field_state(), &expected_field_rng);
    assert_eq!(rngs.policy_state(), &expected_policy_rng);
    assert_eq!(first.reason, ExperienceChoiceReason::NoExperience);
    assert_eq!(first.action, Action::B);
    assert_eq!(first.before_position, 0);
    assert_eq!(first.after_position.abs(), 1);
    assert_eq!(first.memory_len, 1);
    let bank = org.field_action_experience_memory().unwrap();
    assert!(bank.rows()[0].context().as_slice().iter().all(|v| *v == 0.0));
    assert_eq!(bank.rows()[0].action(), first.action);
    assert_eq!(bank.rows()[0].after_position(), first.after_position);

    for _ in 0..3 { expected_policy_rng.next_u64(); }
    let second = org.step_experience_goal_sandbox(goal, &mut rngs).unwrap();
    assert_eq!(rngs.policy_state(), &expected_policy_rng);
    // The sole genuinely acquired row contains B. The unused babble draw and
    // untouched Legacy head would choose A, so either bypass must fail this case.
    assert_eq!(second.reason, ExperienceChoiceReason::Memory);
    assert_eq!(second.action, Action::B);
    assert_eq!(second.before_position, first.after_position);
    assert_eq!(second.after_position, 2);
    let bank = org.field_action_experience_memory().unwrap();
    assert_eq!(bank.len(), 2);
    assert_eq!(bank.rows()[1].action(), Action::B);
    assert_eq!(bank.rows()[1].after_position(), 2);
    assert!(bank.rows()[1].context().as_slice().iter().any(|v| *v != 0.0),
            "actual world change must reach the next original field context");
    // Goal-mode experience learning does not train the unrelated old head.
    for action in [Action::A, Action::B] {
        assert!(org.field_action_head(action).unwrap().iter().all(|v| *v == 0.0));
    }

    let mut cloned = org.clone();
    assert_eq!(cloned.field_action_status(), Some(ActionSessionStatus::Unbound));
    assert_eq!(serde_json::to_vec(cloned.field_action_experience_memory().unwrap()).unwrap(),
               serde_json::to_vec(org.field_action_experience_memory().unwrap()).unwrap());
    let before_rngs = rngs.clone();
    assert!(cloned.step_experience_goal_sandbox(goal, &mut rngs).is_err());
    assert_eq!(before_rngs, rngs);
    assert!(cloned.start_experience_goal_sandbox(ActionSessionConfig::default()).is_err());
    let json = serde_json::to_vec(&org).unwrap();
    let loaded: Organism = serde_json::from_slice(&json).unwrap();
    assert_eq!(loaded.field_action_status(), Some(ActionSessionStatus::Unbound));
    assert_eq!(serde_json::to_vec(loaded.field_action_experience_memory().unwrap()).unwrap(),
               serde_json::to_vec(org.field_action_experience_memory().unwrap()).unwrap());
    let mut cbor = Vec::new();
    ciborium::into_writer(&org, &mut cbor).unwrap();
    let loaded_cbor: Organism = ciborium::from_reader(cbor.as_slice()).unwrap();
    assert_eq!(loaded_cbor.field_action_status(), Some(ActionSessionStatus::Unbound));
    assert_eq!(serde_json::to_vec(loaded_cbor.field_action_experience_memory().unwrap()).unwrap(),
               serde_json::to_vec(org.field_action_experience_memory().unwrap()).unwrap());

    let saved = org.snapshot_experience_goal_idle(&rngs).unwrap();
    let third = org.step_experience_goal_sandbox(goal, &mut rngs).unwrap();
    let after = state(&org);
    let after_rngs = rngs.clone();
    org.restore_experience_goal_idle(saved, &mut rngs).unwrap();
    let replay = org.step_experience_goal_sandbox(goal, &mut rngs).unwrap();
    assert_eq!(third, replay);
    assert_eq!(after, state(&org));
    assert_eq!(after_rngs, rngs);

    let foreign = org.field_heart.as_ref().unwrap().clone();
    let original = org.field_heart.replace(foreign).unwrap();
    let before = state(&org);
    let before_rngs = rngs.clone();
    assert!(org.step_experience_goal_sandbox(goal, &mut rngs).is_err());
    assert_eq!(before, state(&org));
    assert_eq!(before_rngs, rngs);
    org.field_heart = Some(original);
    assert!(std::fs::read_dir(std::env::current_dir().unwrap()).unwrap().next().is_none());
}

#[test]
fn goal_owner_source_uses_the_real_shared_consumer_and_no_solver() {
    let src = include_str!("../src/organism_field_action.rs");
    let goal = src.split("pub fn step_experience_goal_sandbox(").nth(1).unwrap()
        .split("pub fn field_action_status").next().unwrap();
    assert!(goal.contains("prepare_owned_goal_observation("));
    assert!(goal.contains("timed_forward_field_percept("));
    assert!(goal.contains("consume_owned_goal_forward("));
    assert!(src.matches("dispatch_and_observe(field, session, &binding, &choice)").count() == 2);
    assert!(src.contains("Goal mode requires the owned-world sensor API"));
    assert!(src.contains("session.commit_experience("));
    let retrieval = include_str!("../src/field_action_experience.rs");
    assert!(!retrieval.contains("crate::lifecycle") && !retrieval.contains("BoundedWorld"));
    // This is a narrow source check, not proof of efficacy or of all possible code paths.
}
