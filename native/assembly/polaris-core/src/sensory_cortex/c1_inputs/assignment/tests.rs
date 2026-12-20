//! Prepared synthetic input fixtures; NOT_RUN. No Organism/native cycle.
use super::*;
use super::super::{tests::fixture, C1FrozenInputs};

#[test]
fn valid_task_coordinates_bind_all_six_first_inputs_and_the_fixed_second() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    for class in 0..6 {
        let input = bank.prepare_input(88, class).unwrap();
        assert_eq!(input.checked_suffix_assignment(88, class, 93), Ok(()));
    }
    let input = bank.prepare_input(89, 0).unwrap();
    assert_eq!(input.checked_suffix_assignment(89, 0, 94), Ok(()));
}

#[test]
fn identical_embedding_rows_do_not_make_different_classes_interchangeable() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    assert_eq!(bank.row_hash(0).unwrap(), bank.row_hash(1).unwrap());
    for class in 0..6 {
        let input = bank.prepare_input(88, class).unwrap();
        for expected in 0..6 {
            if class != expected {
                assert_eq!(input.checked_suffix_assignment(88, expected, 93),
                    Err(C1FrozenInputFault::BranchAssignment));
            }
        }
    }
}

#[test]
fn task_and_cycle_mismatch_have_no_implicit_relabeling() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut input = bank.prepare_input(88, 0).unwrap();
    assert_eq!(input.checked_suffix_assignment(89, 0, 93), Err(C1FrozenInputFault::BranchAssignment));
    assert_eq!(input.checked_suffix_assignment(88, 0, 94), Err(C1FrozenInputFault::OrganismCycle));
    input.before_cycle = 94;
    assert_eq!(input.checked_suffix_assignment(88, 0, 93), Err(C1FrozenInputFault::OrganismCycle));
}

#[test]
fn forged_out_of_domain_metadata_fails_before_matching_expected_values() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut input = bank.prepare_input(88, 0).unwrap();
    input.class = 6;
    assert_eq!(input.checked_suffix_assignment(88, 6, 93), Err(C1FrozenInputFault::Class));
    input.class = 1;
    input.task_t = 89;
    assert_eq!(input.checked_suffix_assignment(89, 1, 94), Err(C1FrozenInputFault::TaskStep));
}

#[test]
fn metadata_success_does_not_claim_byte_validation() {
    let cortex = fixture(36);
    let bank = C1FrozenInputs::capture(&cortex).unwrap();
    let mut input = bank.prepare_input(88, 0).unwrap();
    input.input[0] = f32::NAN;
    assert_eq!(input.checked_suffix_assignment(88, 0, 93), Ok(()));
    assert_eq!(input.checked_before_cycle(93).err(), Some(C1FrozenInputFault::Nonfinite));
}
