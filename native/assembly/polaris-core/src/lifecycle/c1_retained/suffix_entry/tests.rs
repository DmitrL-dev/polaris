//! Prepared protocol-coordinate fixtures only; NOT_RUN, no organism.
use super::*;

#[test]
fn all_eight_branches_have_the_prescribed_counterfactual_then_common_input() {
    use C1SensorBranch::*;
    let prescribed = [(R0, 0), (S0Pre, 0), (C1, 1), (C2, 2),
        (C3, 3), (C4, 4), (C5, 5), (S0Post, 0)];
    for (ordinal, (branch, class)) in prescribed.into_iter().enumerate() {
        assert_eq!(coordinates(ordinal, 93), Ok((branch, 88, class)));
        assert_eq!(coordinates(ordinal, 94), Ok((branch, 89, 0)));
    }
}

#[test]
fn invalid_ordinal_or_cycle_never_falls_back_to_reference_branch() {
    for ordinal in [8, usize::MAX] {
        assert_eq!(coordinates(ordinal, 93), Err(C1RetainedError::ReplayOrdinalMismatch));
    }
    for cycle in [0, 92, 95, usize::MAX] {
        assert_eq!(coordinates(0, cycle), Err(C1RetainedError::SuffixCycleMismatch));
    }
}

#[test]
fn invalid_readback_coordinate_is_rejected_before_sensor_lookup() {
    let sensor = SubstrateSensor::new();
    assert_eq!(check_after(&sensor, 8, 94), Err(C1RetainedError::ReplayOrdinalMismatch));
    assert_eq!(check_after(&sensor, 0, 93), Err(C1RetainedError::ReadbackBoundary));
    assert_eq!(check_after(&sensor, 0, 94),
        Err(C1RetainedError::SensorBranch(crate::substrate_sensor::c1_replay::C1SensorFault::NotFrozen)));
}
