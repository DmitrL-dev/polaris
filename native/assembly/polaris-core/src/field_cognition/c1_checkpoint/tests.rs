// Source fixtures only until separately authorized native test execution.
use super::*;
use ndarray::{Array1, Array2, Array3};
use std::collections::VecDeque;

// A value fixture, not a birth or a numerically admitted C1 organism.
// Explicit assembly avoids native constructors, RNG and runtime selectors.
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

fn bytes(field: &FieldCognition) -> Vec<u8> {
    C1FieldImage::capture(field, 1_000_000).unwrap().canonical_bytes().to_vec()
}

#[test]
fn capture_repeats_without_changing_raw_field_values() {
    let field = fixture();
    let first = bytes(&field);
    assert_eq!(&first[..8], b"C1FLD001");
    assert_eq!(bytes(&field), first);
    assert_eq!(field.input_gain.to_bits(), 0x8000_0000);
    assert_eq!(field.nca.gate_logit[1].to_bits(), 0x8000_0000);
    assert_eq!(field.nca.cpu_steps_taken, 93);
    assert_eq!(field.forward_model.ticks, 93);
    assert_eq!(field.forward_model.shadow_seed, 0x1234_5678);
    assert!(!field.action_owner.is_bound());
}

#[test]
fn every_skipped_nca_member_and_forward_model_changes_the_image() {
    let baseline = bytes(&fixture());
    let mutations: [fn(&mut FieldCognition); 12] = [
        |f| f.nca.compose = Some(ComposeOperator {
            wa: Array2::from_elem((6, 1), 0.5),
            wb: Array2::from_elem((6, 1), 0.25),
            wout: Array2::from_elem((1, 2), 0.125),
            rank: 1,
        }),
        |f| f.nca.frozen_fire_rolls = Some(vec![0.1; 4]),
        |f| f.nca.gpu_seeds = Some(vec![7; 4]),
        |f| f.nca.gpu_disabled = true,
        |f| f.nca.gpu_steps_taken = 1,
        |f| f.nca.cpu_steps_taken = 94,
        |f| f.nca.last_settle_residual = -0.0,
        |f| f.nca.last_settle_residual_rms = -0.0,
        |f| f.nca.last_stabilizer_report.invalid_norm_target = true,
        |f| f.nca.percept_kernels = Array3::from_elem((1, 3, 3), 0.5),
        |f| f.nca.percept_scales = vec![0.5],
        |f| f.forward_model.ticks = 94,
    ];
    for mutate in mutations {
        let mut field = fixture();
        mutate(&mut field);
        assert_ne!(bytes(&field), baseline);
    }
}

#[test]
fn telemetry_order_options_and_all_hidden_members_are_preserved() {
    let baseline = bytes(&fixture());
    let mutations: [fn(&mut FieldCognition); 8] = [
        |f| f.forward_model.next_prediction = Some(Array1::zeros(0)),
        |f| f.forward_model.actual_history.rotate_left(1),
        |f| f.forward_model.connected_err = None,
        |f| f.forward_model.shuffled_err = Some(-0.0),
        |f| f.forward_model.prediction_rms = 0.75,
        |f| f.forward_model.samples = 3,
        |f| f.forward_model.shadow_seed = 0x1234_5679,
        |f| f.forward_model.ticks = 94,
    ];
    for mutate in mutations {
        let mut field = fixture();
        mutate(&mut field);
        assert_ne!(bytes(&field), baseline);
    }
    let mut absent = fixture();
    absent.forward_model.next_prediction = None;
    let mut empty = fixture();
    empty.forward_model.next_prediction = Some(Array1::zeros(0));
    assert_ne!(bytes(&absent), bytes(&empty));
}

#[test]
fn float_wire_keeps_signed_zero_nan_payload_and_infinity() {
    let mut out = Buffer { bytes: Vec::with_capacity(20), expected: 20 };
    for bits in [0x0000_0000, 0x8000_0000, 0x7fc0_1234, 0xff80_0000] {
        emit_f32(&mut out, f32::from_bits(bits)).unwrap();
    }
    assert_eq!(out.bytes, vec![
        4, 0, 0, 0, 0,
        4, 0, 0, 0, 128,
        4, 52, 18, 192, 127,
        4, 0, 0, 128, 255,
    ]);
}

#[test]
fn array_shape_is_explicit_and_nonstandard_layout_is_rejected() {
    let mut field = fixture();
    let initial = bytes(&field);
    field.nca.grid = Array3::from_shape_vec((1, 4, 3), field.nca.grid.iter().copied().collect()).unwrap();
    assert_ne!(bytes(&field), initial);
    let mut field = fixture();
    field.nca.grid.swap_axes(0, 1);
    assert!(!field.nca.grid.is_standard_layout());
    assert!(matches!(C1FieldImage::capture(&field, 1_000_000), Err(C1FieldExportError::Layout)));
}

#[test]
fn budget_and_counter_overflow_fail_without_repairing_state() {
    let field = fixture();
    let before = bytes(&field);
    assert!(matches!(C1FieldImage::capture(&field, 0), Err(C1FieldExportError::Budget)));
    assert!(matches!(C1FieldImage::capture(&field, MAX_IMAGE_BYTES + 1), Err(C1FieldExportError::Budget)));
    let mut count = Count { len: usize::MAX, limit: usize::MAX };
    assert_eq!(count.append(&[1]), Err(C1FieldExportError::Overflow));
    assert_eq!(count.len, usize::MAX);
    assert_eq!(bytes(&field), before);
}

#[test]
fn active_action_owner_is_rejected_without_revocation() {
    let mut field = fixture();
    field.action_owner.mint().unwrap();
    assert!(matches!(C1FieldImage::capture(&field, 1_000_000), Err(C1FieldExportError::ActiveOwner)));
    assert!(field.action_owner.is_bound());
}

// L: live-vs-retained regression fixtures; NOT_RUN until native authorization.
#[test]
fn live_field_mismatch_survives_saved_getter_and_real_restore_recovers() {
    let mut field = fixture();
    let snapshot = C1FieldImage::capture(&field, 1_000_000).unwrap();
    let retained = snapshot.canonical_bytes().to_vec();
    assert_eq!(snapshot.matches_declared_values(&field), Ok(()));
    field.nca.grid[[0, 0, 0]] = 0.75;
    assert_eq!(snapshot.canonical_bytes(), retained.as_slice());
    assert_eq!(snapshot.matches_declared_values(&field), Err(C1FieldExportError::BaselineMismatch));
    assert_eq!(field.nca.grid[[0, 0, 0]].to_bits(), 0.75f32.to_bits());
    snapshot.prepare_restore(&retained, 1_000_000).unwrap()
        .bind_to(&mut field).unwrap().commit();
    assert_eq!(snapshot.matches_declared_values(&field), Ok(()));
    field.forward_model.shadow_seed ^= 1;
    assert_eq!(snapshot.matches_declared_values(&field), Err(C1FieldExportError::BaselineMismatch));
    assert_eq!(snapshot.canonical_bytes(), retained.as_slice());
}

#[test]
fn live_field_comparison_preserves_signed_zero_and_nan_payloads() {
    // Pure bit transport only. Nonfinite images are not admitted for restore.
    for (before, after) in [
        (0x0000_0000, 0x8000_0000),
        (0x7fc0_0001, 0x7fc0_0002),
        (0x7f80_0001, 0x7f80_0002),
    ] {
        let mut field = fixture();
        field.input_gain = f32::from_bits(before);
        let snapshot = C1FieldImage::capture(&field, 1_000_000).unwrap();
        assert_eq!(snapshot.matches_declared_values(&field), Ok(()));
        field.input_gain = f32::from_bits(after);
        assert_eq!(snapshot.matches_declared_values(&field), Err(C1FieldExportError::BaselineMismatch));
        assert_eq!(field.input_gain.to_bits(), after);
    }
}

#[test]
fn live_field_layout_options_and_image_extent_fail_closed() {
    let field = fixture();
    let snapshot = C1FieldImage::capture(&field, 1_000_000).unwrap();
    // Equal values in another object are accepted here: this leaf is not identity.
    assert_eq!(snapshot.matches_declared_values(&fixture()), Ok(()));
    let mut nonstandard = fixture();
    nonstandard.nca.grid.swap_axes(0, 1);
    assert_eq!(snapshot.matches_declared_values(&nonstandard), Err(C1FieldExportError::Layout));
    let mut reshaped = fixture();
    reshaped.nca.grid = Array3::from_elem((1, 4, 3), 0.25);
    assert_eq!(snapshot.matches_declared_values(&reshaped), Err(C1FieldExportError::BaselineMismatch));
    let mut option = fixture();
    option.forward_model.next_prediction = None;
    assert_eq!(snapshot.matches_declared_values(&option), Err(C1FieldExportError::BaselineMismatch));
    let mut truncated = snapshot.canonical_bytes().to_vec();
    truncated.pop();
    let mut trailing = snapshot.canonical_bytes().to_vec();
    trailing.push(0);
    for wire in [Vec::new(), truncated, trailing] {
        let corrupt = C1FieldImage { bytes: wire };
        assert_eq!(corrupt.matches_declared_values(&field), Err(C1FieldExportError::BaselineMismatch));
    }
}

// Current caller-buffer definitions NOT_RUN; manual value fixture, no native tick.
fn current_field_offset(wire: &[u8], name: &str) -> usize {
    let mut marker = vec![113]; marker.extend_from_slice(&(name.len() as u16).to_le_bytes());
    marker.extend_from_slice(name.as_bytes());
    wire.windows(marker.len()).position(|part| part == marker.as_slice()).unwrap() + marker.len()
}
#[test]
fn current_field_streams_live_ieee_bits_without_replacing_saved_image() {
    let mut field = fixture(); let baseline = C1FieldImage::capture(&field, 1_000_000).unwrap();
    let saved = baseline.canonical_bytes().to_vec();
    for bits in [0x8000_0000, 0x7fc1_2345, 0x7fa1_2345] {
        field.input_gain = f32::from_bits(bits); field.nca.total_steps += 1;
        let length = C1FieldImage::current_image_bytes(&field).unwrap();
        let mut output = vec![0xaa; length];
        for _ in 0..2 {
            C1FieldImage::current_image_into(&field, &mut output).unwrap();
            let offset = current_field_offset(&output, "input_gain");
            assert_eq!(output[offset], 4); assert_eq!(&output[offset + 1..offset + 5], &bits.to_le_bytes());
            assert_ne!(output, saved); assert_eq!(baseline.canonical_bytes(), saved.as_slice());
            assert_eq!(field.input_gain.to_bits(), bits);
        }
    }
}
#[test]
fn current_field_nonexact_length_and_unsupported_layout_refuse_before_write() {
    let mut field = fixture(); let length = C1FieldImage::current_image_bytes(&field).unwrap();
    for size in [length - 1, length + 1] {
        let mut output = vec![0xa5; size];
        assert_eq!(C1FieldImage::current_image_into(&field, &mut output), Err(C1FieldExportError::LengthMismatch));
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    field.nca.grid.swap_axes(0, 1);
    assert!(!field.nca.grid.is_standard_layout());
    let mut output = vec![0x5a; length];
    assert_eq!(C1FieldImage::current_image_into(&field, &mut output), Err(C1FieldExportError::Layout));
    assert!(output.iter().all(|&byte| byte == 0x5a));
}

// Prepared raw saved-Vec fixture, NOT_RUN; no native value construction.
#[test]
fn saved_field_image_parts_preserve_initialized_bytes_capacity_and_identity() {
    let mut bytes=Vec::with_capacity(37); bytes.extend_from_slice(&[0xff,0,0x80,7,0,0x7f]);
    let pointer=bytes.as_ptr() as usize; let capacity=bytes.capacity(); let expected=bytes.clone();
    assert!(capacity>bytes.len()); let image=C1FieldImage { bytes };
    let (slice,cap,identity)=image.saved_control_parts();
    assert_eq!(slice,expected); assert_eq!(cap,capacity); assert_eq!(identity,pointer);
    // Deliberately no valid image magic: the getter is raw, not a validator.
    assert_eq!(image.saved_control_parts(),(slice,cap,identity));
    assert_eq!(image.bytes.as_ptr() as usize,pointer); assert_eq!(image.bytes.capacity(),capacity);
    assert_eq!(image.bytes,expected);
}
