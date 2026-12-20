//! Prepared local fixtures only: no Organism constructor or native cycle.
//! These do not certify a frozen input bank, complete DriverState, or sham.
use super::*;

#[test]
fn fixed_evaluator_does_not_depend_on_hidden_values_or_length() {
    for hidden in [Array1::zeros(0), Array1::zeros(1024),
                   Array1::from_vec(vec![f32::NAN, f32::INFINITY, -0.0, -123.0])] {
        let result = c1_task_evaluator(&hidden);
        assert_eq!(result.score.to_bits(), (-0.1_f32).to_bits());
        assert_eq!(result.event_type, "learn");
    }
}

#[test]
fn mismatched_input_or_native_dimensions_are_rejected_without_resizing() {
    let full = Array1::zeros(1024);
    assert_eq!(validate_c1_input(&full, 1023, 1024), Err(C1InputFault::ModelWidth));
    assert_eq!(validate_c1_input(&full, 1024, 1025), Err(C1InputFault::HiddenWidth));
    for length in [0, 1023, 1025] {
        let input = Array1::zeros(length);
        assert_eq!(validate_c1_input(&input, 1024, 1024), Err(C1InputFault::InputWidth));
        assert_eq!(input.len(), length);
    }
}

#[test]
fn nonfinite_input_is_rejected_at_both_ends_without_repair() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for index in [0, 1023] {
            let mut input = Array1::zeros(1024);
            input[index] = value;
            let before = input[index].to_bits();
            assert_eq!(validate_c1_input(&input, 1024, 1024), Err(C1InputFault::NonfiniteInput));
            assert_eq!(input[index].to_bits(), before);
        }
    }
}

#[test]
fn finite_input_bits_and_signed_zero_are_unchanged() {
    let mut input = Array1::zeros(1024);
    input[0] = -0.0;
    input[1] = f32::MAX;
    input[1023] = -f32::MAX;
    let before: Vec<u32> = input.iter().map(|value| value.to_bits()).collect();
    assert_eq!(validate_c1_input(&input, 1024, 1024), Ok(()));
    assert_eq!(input.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), before);
    assert_eq!(validate_c1_input(&Array1::zeros(1024), 1024, 1024), Ok(()));
}
