// Source fixtures only; native execution is NOT authorized.
use super::*;

fn fixture() -> FieldCognition {
    let nca = NCAReasoning {
        grid: Array3::from_elem((2, 2, 3), 0.25),
        height: 2,
        width: 2,
        n_identity_channels: 1,
        n_state_channels: 2,
        n_goal_channels: 0,
        perception_w: Array2::from_elem((6, 4), 0.125),
        update_w: Array2::from_elem((4, 2), 0.5),
        compose_gain: 0.0,
        compose: None,
        frozen_fire_rolls: None,
        firing_rate: 0.5,
        leak_rate: 0.0,
        tanh_bound: false,
        gate_enabled: false,
        gate_logit: vec![0.0, -0.0],
        standardize: true,
        norm_target: 1.0,
        standardize_meanonly: false,
        anchor_beta: 0.2,
        soul_seed: 0.5,
        total_steps: 93,
        total_resets: 0,
        total_convergences: 7,
        total_goal_changes: 0,
        gpu_seeds: None,
        gpu_disabled: false,
        gpu_steps_taken: 0,
        cpu_steps_taken: 93,
        last_settle_residual: 0.125,
        last_settle_residual_rms: 0.25,
        last_stabilizer_report: StabilizerReport {
            nonfinite_input_values: 0,
            stable_fallback_channels: 1,
            nonfinite_output_values: 0,
            invalid_norm_target: false,
        },
        percept_kernels: Array3::zeros((0, 3, 3)),
        percept_scales: Vec::new(),
    };
    FieldCognition {
        nca,
        settle_steps: 24,
        input_gain: -0.0,
        forward_model: ForwardModelTelemetry {
            next_prediction: Some(Array1::from_vec(vec![0.25, 0.5])),
            actual_history: VecDeque::from(vec![
                Array1::from_vec(vec![0.125, 0.25]),
                Array1::from_vec(vec![0.5, 0.75]),
            ]),
            connected_err: Some(0.25),
            shuffled_err: None,
            prediction_rms: 0.5,
            samples: 2,
            shadow_seed: 0x1234_5678,
            ticks: 93,
        },
        action_owner: Default::default(),
    }
}

fn image(field: &FieldCognition) -> C1FieldImage {
    C1FieldImage::capture(field, 1_000_000).unwrap()
}

fn parse<'a>(bytes: &'a [u8], limit: usize) -> Result<FieldCognitionView<'a>> {
    let mut r = Reader::new(bytes, limit);
    r.expect(MAGIC)?;
    let view = read_fieldcognition(&mut r)?;
    r.finish()?;
    validate_layout(&view)?;
    Ok(view)
}

fn value_offset(bytes: &[u8], name: &str) -> usize {
    let mut label = vec![113];
    label.extend_from_slice(&(name.len() as u16).to_le_bytes());
    label.extend_from_slice(name.as_bytes());
    bytes.windows(label.len()).position(|v| v == label).unwrap() + label.len()
}

#[test]
fn roundtrip_restores_raw_values_in_the_existing_field_slot() {
    let mut field = fixture();
    let original_slot = &field as *const FieldCognition;
    let saved = image(&field);
    field.input_gain = 0.75;
    field.nca.grid.fill(0.625);
    field.nca.cpu_steps_taken = 95;
    field.forward_model.actual_history.rotate_left(1);
    field.forward_model.ticks = 95;
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    assert!(staged.allocated_heap_bytes() > 0);
    assert!(staged.allocated_heap_bytes() <= 1_000_000);
    staged.commit_into(&mut field).unwrap();
    assert_eq!(&field as *const FieldCognition, original_slot);
    assert_eq!(image(&field).canonical_bytes(), saved.canonical_bytes());
    assert_eq!(field.input_gain.to_bits(), 0x8000_0000);
    assert!(!field.action_owner.is_bound());
}

#[test]
fn skipped_values_options_kernels_and_telemetry_survive_roundtrip() {
    let mut field = fixture();
    field.nca.compose_gain = 0.5;
    field.nca.compose = Some(ComposeOperator {
        wa: Array2::from_elem((6, 1), -0.0), wb: Array2::from_elem((6, 1), 0.25),
        wout: Array2::from_elem((1, 2), 0.125), rank: 1,
    });
    field.nca.percept_kernels = Array3::from_elem((3, 3, 3), 0.25);
    field.nca.percept_scales = vec![0.125, 0.25, 0.5];
    field.nca.gpu_seeds = Some(vec![u64::MAX, 0, 17]);
    field.nca.gpu_disabled = true;
    field.nca.gpu_steps_taken = 17;
    field.nca.last_settle_residual = -0.0;
    field.nca.last_stabilizer_report.nonfinite_input_values = 7;
    field.forward_model.next_prediction = Some(Array1::zeros(0));
    field.forward_model.shuffled_err = Some(-0.0);
    field.forward_model.shadow_seed = u64::MAX;
    let saved = image(&field);
    field.nca.compose = None;
    field.nca.gpu_seeds = None;
    field.forward_model.next_prediction = None;
    field.forward_model.actual_history.clear();
    saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap().commit_into(&mut field).unwrap();
    assert_eq!(image(&field).canonical_bytes(), saved.canonical_bytes());
    assert_eq!(field.nca.last_stabilizer_report.nonfinite_input_values, 7);
    assert!(field.forward_model.next_prediction.as_ref().unwrap().is_empty());
    assert_eq!(field.forward_model.actual_history.len(), 2);
}

#[test]
fn preparing_and_dropping_staging_does_not_mutate_the_live_field() {
    let mut field = fixture();
    let saved = image(&field);
    field.nca.total_steps = 95;
    let current = image(&field);
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    assert_eq!(image(&field).canonical_bytes(), current.canonical_bytes());
    drop(staged);
    assert_eq!(image(&field).canonical_bytes(), current.canonical_bytes());
}

#[test]
fn public_prepare_requires_exact_captured_section_bytes() {
    let field = fixture();
    let saved = image(&field);
    let mut changed = saved.canonical_bytes().to_vec();
    changed[0] ^= 1;
    assert!(matches!(saved.prepare_restore(&changed, 1_000_000), Err(Error::ForeignSection)));
    let mut other = fixture();
    other.nca.total_steps += 1;
    assert!(matches!(saved.prepare_restore(image(&other).canonical_bytes(), 1_000_000), Err(Error::ForeignSection)));
    assert!(matches!(saved.prepare_restore(&saved.canonical_bytes()[1..], 1_000_000), Err(Error::ForeignSection)));
}

#[test]
fn parser_rejects_every_truncated_prefix_and_trailing_bytes() {
    let saved = image(&fixture());
    let bytes = saved.canonical_bytes();
    for end in 0..bytes.len() { assert!(parse(&bytes[..end], 1_000_000).is_err()); }
    let mut trailing = bytes.to_vec();
    trailing.push(0);
    assert!(matches!(parse(&trailing, 1_000_000), Err(Error::Wire)));
}

#[test]
fn strict_tags_labels_boolean_and_option_presence_are_not_coerced() {
    let saved = image(&fixture());
    for (name, within) in [("tanh_bound", 1), ("next_prediction", 1), ("action_owner", 1)] {
        let mut bad = saved.canonical_bytes().to_vec();
        let p = value_offset(&bad, name);
        bad[p + within] = 2;
        assert!(matches!(parse(&bad, 1_000_000), Err(Error::Wire)));
    }
    for within in [0, 1, 2, 3] {
        let mut bad = saved.canonical_bytes().to_vec();
        let p = value_offset(&bad, "grid");
        bad[p + within] = 99;
        assert!(matches!(parse(&bad, 1_000_000), Err(Error::Wire)));
    }
    let mut unknown = saved.canonical_bytes().to_vec();
    let p = value_offset(&unknown, "settle_steps");
    unknown[p - 1] ^= 1;
    assert!(matches!(parse(&unknown, 1_000_000), Err(Error::Wire)));
}

#[test]
fn zero_axis_does_not_hide_overflow_in_other_axes() {
    let mut bytes = vec![7, 3, 1, 1];
    for n in [0, u64::MAX, 1, 0] { bytes.extend_from_slice(&n.to_le_bytes()); }
    let mut reader = Reader::new(&bytes, 1_000_000);
    assert!(matches!(reader.array::<3>(), Err(Error::Overflow)));
    assert_eq!(reader.requested, 0);
}

#[test]
fn heap_grant_rejects_before_materialization_and_preserves_live_values() {
    let field = fixture();
    let saved = image(&field);
    assert!(matches!(saved.prepare_restore(saved.canonical_bytes(), 0), Err(Error::Budget)));
    assert!(matches!(saved.prepare_restore(saved.canonical_bytes(), MAX_STAGE_BYTES + 1), Err(Error::Budget)));
    assert_eq!(image(&field).canonical_bytes(), saved.canonical_bytes());
    let mut heap = Heap { used: usize::MAX, limit: usize::MAX };
    assert!(matches!(heap.vec::<f32>(1), Err(Error::Overflow)));
}

#[test]
fn nonfinite_scalars_arrays_vectors_and_telemetry_are_rejected_without_repair() {
    let mutations: [fn(&mut FieldCognition); 5] = [
        |f| f.input_gain = f32::INFINITY,
        |f| f.nca.grid[[0, 0, 0]] = f32::from_bits(0x7fc0_1234),
        |f| f.nca.gate_logit[0] = f32::NEG_INFINITY,
        |f| f.forward_model.connected_err = Some(f32::NAN),
        |f| f.forward_model.actual_history[0][0] = f32::INFINITY,
    ];
    for mutate in mutations {
        let mut field = fixture();
        mutate(&mut field);
        let saved = image(&field);
        assert!(matches!(saved.prepare_restore(saved.canonical_bytes(), 1_000_000), Err(Error::Nonfinite)));
        assert_eq!(image(&field).canonical_bytes(), saved.canonical_bytes());
    }
}

#[test]
fn shape_errors_frozen_mask_and_unsupported_schedule_fail_before_commit() {
    let mutations: [fn(&mut FieldCognition); 5] = [
        |f| f.nca.height = 3,
        |f| f.nca.firing_rate = 1.5,
        |f| f.nca.percept_scales = vec![1.0],
        |f| f.nca.frozen_fire_rolls = Some(Vec::new()),
        |f| f.settle_steps = 257,
    ];
    for mutate in mutations {
        let mut field = fixture();
        mutate(&mut field);
        let saved = image(&field);
        assert!(saved.prepare_restore(saved.canonical_bytes(), 1_000_000).is_err());
        assert_eq!(image(&field).canonical_bytes(), saved.canonical_bytes());
    }
}

#[test]
fn active_target_owner_rejects_commit_without_revocation_or_partial_write() {
    let mut field = fixture();
    let saved = image(&field);
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    field.nca.total_steps = 95;
    field.input_gain = 0.75;
    field.action_owner.mint().unwrap();
    assert!(matches!(staged.commit_into(&mut field), Err(Error::ActiveOwner)));
    assert!(field.action_owner.is_bound());
    assert_eq!(field.nca.total_steps, 95);
    assert_eq!(field.input_gain.to_bits(), 0.75f32.to_bits());
}

#[test]
fn impossible_queue_length_and_array_element_count_are_rejected() {
    let saved = image(&fixture());
    let mut queue = saved.canonical_bytes().to_vec();
    let p = value_offset(&queue, "actual_history");
    queue[p + 1..p + 9].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(parse(&queue, 1_000_000).is_err());
    let mut array = saved.canonical_bytes().to_vec();
    let p = value_offset(&array, "grid");
    array[p + 28..p + 36].copy_from_slice(&0u64.to_le_bytes());
    assert!(matches!(parse(&array, 1_000_000), Err(Error::Shape)));
}

#[test]
fn bound_field_commit_restores_the_selected_live_slot() {
    let mut field = fixture();
    let saved = image(&field);
    field.nca.total_steps = 95;
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    let bound = staged.bind_to(&mut field).unwrap();
    bound.commit();
    assert_eq!(image(&field).canonical_bytes(), saved.canonical_bytes());
    assert!(!field.action_owner.is_bound());
}

#[test]
fn dropping_bound_field_restore_keeps_branch_values() {
    let mut field = fixture();
    let saved = image(&field);
    field.nca.total_steps = 95;
    field.input_gain = 0.75;
    let before = image(&field);
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    drop(staged.bind_to(&mut field).unwrap());
    assert_eq!(image(&field).canonical_bytes(), before.canonical_bytes());
}

#[test]
fn binding_active_action_owner_fails_before_any_value_write() {
    let mut field = fixture();
    let saved = image(&field);
    field.nca.total_steps = 95;
    field.action_owner.mint().unwrap();
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    assert!(matches!(staged.bind_to(&mut field), Err(Error::ActiveOwner)));
    assert!(field.action_owner.is_bound());
    assert_eq!(field.nca.total_steps, 95);
}

#[test]
fn second_component_rejection_drops_first_binding_without_writes() {
    let mut field = fixture();
    let saved = image(&field);
    field.nca.total_steps = 95;
    let before = image(&field);
    let staged = saved.prepare_restore(saved.canonical_bytes(), 1_000_000).unwrap();
    // Synthetic absent provenance only; no Organism or authority is created.
    let mut provenance = crate::live_field_provenance::LiveFieldProvenance::default();
    let anchor = provenance.c1_capture_anchor().unwrap();
    let result = (|| -> Result<()> {
        let field = staged.bind_to(&mut field)?;
        let provenance = anchor.prepare_rewind(&mut provenance, b"corrupt section")
            .map_err(|_| Error::CanonicalMismatch)?;
        field.commit();
        provenance.commit();
        Ok(())
    })();
    assert!(matches!(result, Err(Error::CanonicalMismatch)));
    assert_eq!(image(&field).canonical_bytes(), before.canonical_bytes());
}
