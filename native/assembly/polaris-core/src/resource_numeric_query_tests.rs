//! SOURCE_ONLY / NOT_RUN. Old tests remain verbatim in field_action_experience.
use super::*;

#[cfg_attr(test, test)]
fn numeric_position_mapping_is_bit_identical_to_legacy_at_all_supported_widths() {
    for width in [1, 512, 8192, 18434] {
        let current = vec![0.0; width];
        let mut stored = vec![7.450580596923828e-9; width];
        stored[0] = 1.0;
        for goal in [-8, 0, 8] { for after in [-8, 0, 8] {
            let legacy = query_rows(&current, GoalPosition::new(goal).unwrap(),
                [RowView { context: &stored, action: Action::B, after_position: after }].into_iter(), 0)
                .unwrap().unwrap();
            let numeric = query_numeric_rows(&current, f64::from(goal), 4.0, 16.0,
                [NumericRowView { context: &stored, action: Action::B, outcome: f64::from(after) }]
                    .into_iter(), 0).unwrap().unwrap();
            assert_eq!(legacy, numeric);
            // Independent old ordered arithmetic golden: the small addends
            // round away after the first 1.0, so context contributes exactly .25.
            let delta = (f64::from(after) - f64::from(goal)) / 16.0;
            assert_eq!(numeric.distance().to_bits(), (0.25 + delta * delta).to_bits());
        } }
    }
}

#[cfg_attr(test, test)]
fn duplicate_row_multiplicity_does_not_bias_exact_action_ties_in_numeric_kernel() {
    let context = [0.0];
    for draw in [0, 1, 2, 3, u64::MAX - 1, u64::MAX] {
        let legacy = query_rows(&context, GoalPosition::new(0).unwrap(), (0..64).map(|i|
            RowView { context: &context, action: if i == 63 { Action::B } else { Action::A },
                after_position: 0 }), draw).unwrap().unwrap();
        let numeric = query_numeric_rows(&context, 0.0, 4.0, 16.0, (0..64).map(|i|
            NumericRowView { context: &context, action: if i == 63 { Action::B } else { Action::A },
                outcome: 0.0 }), draw).unwrap().unwrap();
        assert_eq!(numeric, legacy);
        assert_eq!(numeric.unique_action_count(), 2);
        assert_eq!(numeric.action(), if draw & 1 == 0 { Action::A } else { Action::B });
    }
}

#[cfg_attr(test, test)]
fn legacy_shape_and_nonfinite_errors_still_precede_bad_position_error() {
    let goal = GoalPosition::new(0).unwrap();
    for (stored, expected) in [(&[0.0, 0.0][..], ExperienceMemoryError::ShapeMismatch),
        (&[f64::NAN][..], ExperienceMemoryError::NonFinite),
        (&[0.0][..], ExperienceMemoryError::PositionOutOfBounds)] {
        assert_eq!(query_rows(&[0.0], goal,
            [RowView { context: stored, action: Action::A, after_position: 9 }].into_iter(), 0), Err(expected));
    }
}

#[cfg_attr(test, test)]
fn numeric_boundaries_reject_invalid_scales_and_outcomes_without_position_coercion() {
    for (divisor, scale) in [(0.0, 10.0), (-1.0, 10.0), (6.0, 0.0), (6.0, f64::NAN)] {
        assert_eq!(query_numeric_rows(&[0.0], 0.0, divisor, scale, std::iter::empty(), 0),
            Err(ExperienceMemoryError::NonFinite));
    }
    for outcome in [f64::INFINITY, f64::NAN] {
        assert_eq!(query_numeric_rows(&[0.0], 0.0, 6.0, 10.0,
            [NumericRowView { context: &[0.0], action: Action::B, outcome }].into_iter(), 0),
            Err(ExperienceMemoryError::NonFinite));
    }
    let precise = -1.0 / (1_u64 << 24) as f64;
    let answer = query_numeric_rows(&[0.0], 0.0, 6.0, 10.0,
        [NumericRowView { context: &[0.0], action: Action::B, outcome: precise }].into_iter(), 0)
        .unwrap().unwrap();
    assert_eq!(answer.distance().to_bits(), ((precise / 10.0) * (precise / 10.0)).to_bits());
    assert_ne!(answer.distance(), 0.0); // no i8 quantization of sub-unit energy.
}
