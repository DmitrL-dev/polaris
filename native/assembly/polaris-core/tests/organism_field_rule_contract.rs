//! Bounded engineering test of the real Organism owner, not a mock owner.
//!
//! This is deliberately ignored by default. Run the admitted CPU test binary
//! with --ignored --exact actual_organism_field_rule_owner_contract, in a fresh
//! empty Linux working directory and a sanitized environment (see README).
//! No Organism::run_cycle, device initialization, network, or save/load occurs.

use ndarray::{Array1, Array2};
use polaris_core::field_cognition::FieldCognition;
use polaris_core::field_decoder::{FieldDecoder, Projection};
use polaris_core::field_rule_contract::{
    parent_binding, ApplyMode, ApplyReceipt, ExplicitTrial, FieldRuleCandidate, FieldRuleSession,
    GeneratorIdentity, MatrixBits, MatrixSpace, RepresentationIdentity, RuleDecision, RuleError,
    RuleLimits, StateSpace,
};
use polaris_core::field_task::{FieldTask, RuleProposer};
use polaris_core::lifecycle::Organism;
use polaris_core::nca_reasoning::NCAReasoning;
use polaris_core::organism_field_rule::OrganismFieldRuleError;
use rand::{rngs::StdRng, SeedableRng};

const ROLLS: [f32; 12] = [0.0; 12];

fn limits() -> RuleLimits {
    RuleLimits {
        max_tensor_elements: 256,
        max_working_bytes: 8192,
        max_checkpoint_bytes: 4096,
    }
}

fn representation() -> RepresentationIdentity {
    RepresentationIdentity {
        space: StateSpace::FullSpatialField,
        encoder: [23; 32],
        readout: [29; 32],
    }
}

fn generator() -> GeneratorIdentity {
    GeneratorIdentity {
        kind: [31; 32],
        source: [37; 32],
        configuration: [41; 32],
    }
}

fn trial() -> ExplicitTrial<'static> {
    ExplicitTrial {
        trial_id: [43; 32],
        fire_rolls: &ROLLS,
    }
}

fn bits(values: impl Iterator<Item = f32>) -> Vec<u32> {
    values.map(f32::to_bits).collect()
}

fn immutable_channels(nca: &NCAReasoning) -> Vec<u32> {
    let mut out = Vec::new();
    for y in 0..nca.height {
        for x in 0..nca.width {
            for channel in 0..nca.n_identity_channels + nca.n_goal_channels {
                out.push(nca.grid[[y, x, channel]].to_bits());
            }
        }
    }
    out
}

fn encoded<T: serde::Serialize>(value: &T) -> Vec<u8> {
    bincode::serde::encode_to_vec(value, bincode::config::standard()).unwrap()
}

fn require_isolated_process() {
    assert!(
        cfg!(target_os = "linux"),
        "literal antibody path isolation is Linux-only"
    );
    assert!(!cfg!(feature = "gpu"));
    assert!(!cfg!(feature = "cuda-kernels"));
    assert!(!cfg!(feature = "tensor_cores"));
    assert!(!cfg!(feature = "audio_organs"));
    assert!(!cfg!(feature = "vision_organs"));
    assert!(!cfg!(feature = "network_smell"));
    assert_eq!(
        std::env::var("POLARIS_OWNER_FIXTURE").as_deref(),
        Ok("isolated-cpu-v1")
    );
    assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
    let cwd = std::env::current_dir().unwrap();
    assert_eq!(
        cwd,
        std::path::PathBuf::from(std::env::var_os("POLARIS_OWNER_FIXTURE_CWD").unwrap())
    );
    assert!(std::fs::read_dir(&cwd).unwrap().next().is_none());
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy();
        if name.starts_with("POLARIS_") {
            assert!(
                matches!(
                    name.as_ref(),
                    "POLARIS_OWNER_FIXTURE" | "POLARIS_OWNER_FIXTURE_CWD" | "POLARIS_FORWARD_MODEL"
                ),
                "unexpected runtime selector: {name}"
            );
        }
    }
}

fn field_fixture() -> FieldCognition {
    let mut nca = NCAReasoning::new_with_goals(4, 3, 2, 2, 0.5);
    // Replace all random rule coefficients with explicit tiny finite matrices.
    nca.perception_w = Array2::zeros((6, 2));
    nca.perception_w[[0, 0]] = 1.0;
    nca.perception_w[[1, 1]] = 1.0;
    nca.update_w = Array2::zeros((2, 2));
    nca.firing_rate = 1.0;
    nca.gpu_disabled = true;
    for y in 0..4 {
        for x in 0..3 {
            nca.grid[[y, x, 4]] = 0.125;
            nca.grid[[y, x, 5]] = -0.25;
            nca.grid[[y, x, 6]] = 0.25 + (y * 3 + x) as f32 * 0.01;
            nca.grid[[y, x, 7]] = 0.5;
        }
    }
    FieldCognition::from_parts(nca, 1, 0.0, Default::default())
}

fn legacy_fixture() -> NCAReasoning {
    let mut legacy = field_fixture().nca;
    legacy.soul_seed = 0.75;
    for y in 0..4 {
        for x in 0..3 {
            for channel in 0..legacy.n_identity_channels {
                legacy.grid[[y, x, channel]] = 0.75;
            }
        }
    }
    legacy.perception_w[[0, 0]] = 0.5;
    legacy.update_w[[0, 0]] = -0.125;
    legacy.update_w[[1, 1]] = -0.25;
    legacy
}

fn payload(field: &FieldCognition, changed: bool) -> (MatrixBits, MatrixBits) {
    let mut update = field.nca.update_w.clone();
    if changed {
        update[[0, 0]] = 0.25;
        update[[1, 1]] = 0.5;
    }
    (
        MatrixBits::from_array(
            MatrixSpace::PerceptionToHidden,
            &field.nca.perception_w,
            limits(),
        )
        .unwrap(),
        MatrixBits::from_array(MatrixSpace::HiddenToState, &update, limits()).unwrap(),
    )
}

fn candidate(org: &Organism, changed: bool) -> FieldRuleCandidate {
    let (perception, update) = payload(org.field_heart.as_ref().unwrap(), changed);
    org.prepare_engineering_field_rule(representation(), perception, update, generator(), limits())
        .unwrap()
}

fn apply(org: &mut Organism, candidate: FieldRuleCandidate, mode: ApplyMode) -> ApplyReceipt {
    org.assess_apply_engineering_field_rule(candidate, representation(), trial(), mode, limits())
        .unwrap()
}

fn next_forward(field: &mut FieldCognition) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(0x51ce);
    bits(
        field
            .forward_microcycles(&Array1::from_vec(vec![0.5, 0.25]), 1, &mut rng)
            .iter()
            .copied(),
    )
}

fn owner_next_forward(org: &mut Organism) -> Vec<u32> {
    next_forward(org.field_heart.as_mut().unwrap())
}

// Binary snapshot preserves finite/nonfinite f32 bits and compares the SAME
// object, so HashMap iteration and random constructor fields remain stable.
// Explicit captures add relevant serde-skipped field/controller/cache state.
// This is not a claim of whole-runtime restore or an exhaustive transient dump.
#[derive(PartialEq)]
struct OwnerSnapshot {
    persisted: Vec<u8>,
    field_transient: Option<String>,
    controller_transient: String,
    decoder: Option<(Vec<u8>, Vec<u32>, usize, String, usize)>,
    pending: (Option<String>, Vec<String>, Option<String>, Option<String>),
}

fn snapshot(org: &Organism) -> OwnerSnapshot {
    OwnerSnapshot {
        persisted: encoded(org),
        field_transient: org
            .field_heart
            .as_ref()
            .map(|field| format!("{:?} {:?}", field.nca, field.forward_model)),
        controller_transient: format!("{:?} {:?}", org.field_task, org.rule_proposer),
        decoder: org.field_decoder.as_ref().map(|decoder| {
            (
                encoded(&decoder.vocab),
                bits(decoder.p.iter().copied()),
                decoder.readout_dim,
                format!("{:?}", decoder.readout_source),
                decoder.p.as_ptr() as usize,
            )
        }),
        pending: (
            org.pending_heard_text.clone(),
            org.causal_probe_queue.iter().cloned().collect(),
            org.pending_effector_feedback_text.clone(),
            org.last_forager_file.clone(),
        ),
    }
}

fn assert_no_owner_change(org: &Organism, before: &OwnerSnapshot) {
    // Avoid printing multi-megabyte snapshots if a preservation assertion fails.
    assert!(
        &snapshot(org) == before,
        "owner bytes or derived/transient state changed"
    );
}

#[test]
#[ignore = "requires an admitted CPU-only binary in a fresh empty Linux cwd with sanitized environment"]
fn actual_organism_field_rule_owner_contract() {
    require_isolated_process();
    // One real owner for the entire suite. No body clone and no independent
    // random birth used as the equality oracle.
    let mut org = Organism::new(16, 4, 1000.0, 1500.0);
    org.field_heart = Some(field_fixture());
    org.nca_reasoning = Some(legacy_fixture());
    assert_ne!(
        encoded(&org.field_heart.as_ref().unwrap().nca),
        encoded(org.nca_reasoning.as_ref().unwrap())
    );
    org.field_decoder = Some(FieldDecoder::new(2, Projection::Identity));
    org.field_task = Some(FieldTask::auto_association(2, 2, 1, 47));
    org.rule_proposer = Some(RuleProposer::new(53));
    org.pending_heard_text = Some("owner-preservation sentinel".into());
    org.causal_probe_queue.push_back("queued sentinel".into());
    org.pending_effector_feedback_text = Some("feedback sentinel".into());
    org.last_forager_file = Some("sentinel-only; never opened".into());

    // Prepare itself is read-only. No-op and Disabled preserve the SAME decoder.
    let before = snapshot(&org);
    let unchanged = candidate(&org, false);
    assert_no_owner_change(&org, &before);
    let receipt = apply(&mut org, unchanged, ApplyMode::Apply);
    assert_eq!(receipt.decision, RuleDecision::Unchanged);
    assert_eq!(receipt.before, receipt.after);
    assert_no_owner_change(&org, &before);
    let changed = candidate(&org, true);
    let receipt = apply(&mut org, changed, ApplyMode::Disabled);
    assert_eq!(receipt.decision, RuleDecision::Disabled);
    assert_eq!(receipt.before, receipt.after);
    assert_no_owner_change(&org, &before);
    drop(before);

    // Errors at assessment preserve owner and derived cache exactly.
    for case in 0..6 {
        let changed = candidate(&org, true);
        let mut rep = representation();
        let mut trial_spec = trial();
        let mut bound = limits();
        let expected = match case {
            0 => {
                org.field_heart.as_mut().unwrap().nca.grid[[0, 0, 4]] += 0.125;
                RuleError::StaleState
            }
            1 => {
                org.field_heart.as_mut().unwrap().nca.update_w[[0, 0]] = 0.125;
                RuleError::StaleRule
            }
            2 => {
                org.field_heart.as_mut().unwrap().input_gain = 0.125;
                RuleError::StaleConfiguration
            }
            3 => {
                rep.encoder[0] ^= 1;
                RuleError::WrongRepresentation
            }
            4 => {
                trial_spec.fire_rolls = &ROLLS[..11];
                RuleError::InvalidFiringPlan
            }
            _ => {
                bound.max_working_bytes = 1;
                RuleError::AllocationBound
            }
        };
        let before = snapshot(&org);
        let result = org.assess_apply_engineering_field_rule(
            changed,
            rep,
            trial_spec,
            ApplyMode::Apply,
            bound,
        );
        assert_eq!(result.unwrap_err(), OrganismFieldRuleError::Rule(expected));
        assert_no_owner_change(&org, &before);
        org.field_heart = Some(field_fixture());
    }

    // Shape/space failures during prepare are also read-only.
    let before = snapshot(&org);
    let (perception, _) = payload(org.field_heart.as_ref().unwrap(), true);
    let wrong_shape =
        MatrixBits::new(MatrixSpace::HiddenToState, 1, 2, vec![0; 2], limits()).unwrap();
    assert_eq!(
        org.prepare_engineering_field_rule(
            representation(),
            perception,
            wrong_shape,
            generator(),
            limits()
        )
        .unwrap_err(),
        OrganismFieldRuleError::Rule(RuleError::Shape)
    );
    let (perception, update) = payload(org.field_heart.as_ref().unwrap(), true);
    let mut wrong_space = representation();
    wrong_space.space = StateSpace::CentralReadout;
    assert_eq!(
        org.prepare_engineering_field_rule(wrong_space, perception, update, generator(), limits())
            .unwrap_err(),
        OrganismFieldRuleError::Rule(RuleError::WrongSpace)
    );
    assert_no_owner_change(&org, &before);
    drop(before);

    // Both methods reject absent field_heart, even when legacy NCA and decoder
    // exist. No implicit birth or fallback to the wrong organ is permitted.
    let changed = candidate(&org, true);
    let field = org.field_heart.take().unwrap();
    let (perception, update) = payload(&field, true);
    let before = snapshot(&org);
    assert_eq!(
        org.prepare_engineering_field_rule(
            representation(),
            perception,
            update,
            generator(),
            limits()
        )
        .unwrap_err(),
        OrganismFieldRuleError::MissingFieldHeart
    );
    assert_eq!(
        org.assess_apply_engineering_field_rule(
            changed,
            representation(),
            trial(),
            ApplyMode::Apply,
            limits()
        )
        .unwrap_err(),
        OrganismFieldRuleError::MissingFieldHeart
    );
    assert_no_owner_change(&org, &before);
    drop(before);
    org.field_heart = Some(field);

    let mut expected = org.field_heart.as_ref().unwrap().clone();
    expected.nca.update_w[[0, 0]] = 0.25;
    expected.nca.update_w[[1, 1]] = 0.5;
    let expected_perception = bits(expected.nca.perception_w.iter().copied());
    let expected_update = bits(expected.nca.update_w.iter().copied());
    let expected_output = next_forward(&mut expected);

    // Metadata-only and wrong-owner mutants both operate on the actual owner.
    let proposed = candidate(&org, true);
    let assessment = {
        let session = FieldRuleSession::new(
            org.field_heart.as_mut().unwrap(),
            representation(),
            limits(),
        )
        .unwrap();
        session.assess(proposed, trial()).unwrap().receipt().clone()
    };
    let metadata_only =
        std::collections::BTreeMap::from([("assessed-candidate", assessment.candidate)]);
    assert_eq!(metadata_only.len(), 1);
    assert_ne!(
        owner_next_forward(&mut org),
        expected_output,
        "metadata is not field application"
    );
    org.field_heart = Some(field_fixture());
    {
        let wrong = org.nca_reasoning.as_mut().unwrap();
        wrong.perception_w = org.field_heart.as_ref().unwrap().nca.perception_w.clone();
        wrong.update_w[[0, 0]] = 0.25;
        wrong.update_w[[1, 1]] = 0.5;
    }
    assert_ne!(
        owner_next_forward(&mut org),
        expected_output,
        "legacy NCA assignment is not field application"
    );
    org.field_heart = Some(field_fixture());
    org.nca_reasoning = Some(legacy_fixture());

    // Positive control: exact commit into field_heart, actual next forward, and
    // full persisted-owner equality after masking ONLY the permitted matrices.
    let changed = candidate(&org, true);
    let before = snapshot(&org);
    let original_binding = parent_binding(
        org.field_heart.as_ref().unwrap(),
        representation(),
        limits(),
    )
    .unwrap();
    let legacy_before = encoded(org.nca_reasoning.as_ref().unwrap());
    let soul_before = encoded(&org.soul);
    let lineage_before = encoded(&org.lineage);
    let immutable_before = immutable_channels(&org.field_heart.as_ref().unwrap().nca);
    let old_perception = org.field_heart.as_ref().unwrap().nca.perception_w.clone();
    let old_update = org.field_heart.as_ref().unwrap().nca.update_w.clone();
    let receipt = apply(&mut org, changed, ApplyMode::Apply);
    assert_eq!(receipt.decision, RuleDecision::Committed);
    assert_ne!(receipt.before, receipt.after);
    assert!(org.field_decoder.is_none());
    let field = org.field_heart.as_ref().unwrap();
    let committed = parent_binding(field, representation(), limits()).unwrap();
    assert_eq!(
        bits(field.nca.perception_w.iter().copied()),
        expected_perception
    );
    assert_eq!(bits(field.nca.update_w.iter().copied()), expected_update);
    assert_eq!(committed.rule, receipt.after);
    assert_eq!(committed.state, original_binding.state);
    assert_eq!(committed.configuration, original_binding.configuration);
    assert_eq!(encoded(org.nca_reasoning.as_ref().unwrap()), legacy_before);
    assert_eq!(encoded(&org.soul), soul_before);
    assert_eq!(encoded(&org.lineage), lineage_before);
    assert_eq!(immutable_channels(&field.nca), immutable_before);
    {
        // Test-only reversible masking avoids cloning the whole Organism or
        // claiming serde covers every transient. Restore the candidate before
        // executing the positive forward assertion below.
        let field = org.field_heart.as_mut().unwrap();
        let committed_perception = std::mem::replace(&mut field.nca.perception_w, old_perception);
        let committed_update = std::mem::replace(&mut field.nca.update_w, old_update);
        let mut after = snapshot(&org);
        after.decoder = before.decoder.clone(); // only documented cache invalidation
        assert!(
            after == before,
            "commit changed owner state beyond matrices and decoder"
        );
        let field = org.field_heart.as_mut().unwrap();
        field.nca.perception_w = committed_perception;
        field.nca.update_w = committed_update;
    }
    assert_eq!(
        owner_next_forward(&mut org),
        expected_output,
        "the owned field forward must execute committed bits"
    );
    assert_eq!(encoded(org.nca_reasoning.as_ref().unwrap()), legacy_before);
    assert_eq!(encoded(&org.soul), soul_before);
    assert_eq!(encoded(&org.lineage), lineage_before);
    assert_eq!(
        immutable_channels(&org.field_heart.as_ref().unwrap().nca),
        immutable_before
    );
    assert!(org.field_decoder.is_none());
    assert!(std::fs::read_dir(std::env::current_dir().unwrap())
        .unwrap()
        .next()
        .is_none());
}
