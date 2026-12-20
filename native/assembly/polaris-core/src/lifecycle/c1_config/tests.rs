use super::*;

fn pairs(phase: C1ConfigPhase) -> Vec<(&'static str, &'static str)> {
    let n = if phase == C1ConfigPhase::Boundary { BOUNDARY_KEYS } else { EXPECTED.len() };
    EXPECTED[..n].to_vec()
}

#[test]
fn accepts_boundary_and_task_profiles() {
    for phase in [C1ConfigPhase::Boundary, C1ConfigPhase::Task] {
        assert_eq!(validate_env(pairs(phase), phase), Ok(()));
    }
}

#[test]
fn proposer_flag_is_forbidden_even_with_a_disabled_value_in_both_phases() {
    // Pure environment pairs; the process environment is never written.
    for phase in [C1ConfigPhase::Boundary, C1ConfigPhase::Task] {
        for value in ["0", "1", "false", ""] {
            let mut input = pairs(phase);
            input.push(("POLARIS_ENABLE_RULE_PROPOSER", value));
            assert_eq!(validate_env(input, phase), Err(C1ConfigFault::UnknownPolarisKey));
        }
    }
}

#[test]
fn rejects_every_missing_required_variable() {
    for phase in [C1ConfigPhase::Boundary, C1ConfigPhase::Task] {
        let exact = pairs(phase);
        for index in 0..exact.len() {
            let mut input = exact.clone();
            let (name, _) = input.remove(index);
            assert_eq!(validate_env(input, phase), Err(C1ConfigFault::MissingExpected(name)));
        }
    }
}

#[test]
fn rejects_alias_spellings_and_duplicate_keys() {
    let phase = C1ConfigPhase::Task;
    let exact = pairs(phase);
    for index in 0..exact.len() {
        let mut input = exact.clone();
        input[index].1 = "01";
        assert_eq!(validate_env(input, phase), Err(C1ConfigFault::WrongValue(exact[index].0)));
        let mut input = exact.clone();
        input.push(exact[index]);
        assert_eq!(validate_env(input, phase), Err(C1ConfigFault::Duplicate(exact[index].0)));
    }
}

#[test]
fn task_flags_do_not_escape_call() {
    for pair in &EXPECTED[BOUNDARY_KEYS..] {
        let mut input = pairs(C1ConfigPhase::Boundary);
        input.push(*pair);
        assert_eq!(validate_env(input, C1ConfigPhase::Boundary), Err(C1ConfigFault::UnexpectedTaskFlag(pair.0)));
    }
}

#[test]
fn rejects_unknown_polaris_and_external_channels() {
    for name in ["POLARIS_RESEARCH_UNKNOWN", "POLARIS_FORWARD_MODEL", "POLARIS_FIELD_MYELIN"] {
        let mut input = pairs(C1ConfigPhase::Boundary);
        input.push((name, "0"));
        assert_eq!(validate_env(input, C1ConfigPhase::Boundary), Err(C1ConfigFault::UnknownPolarisKey));
    }
    for name in ["DIALOG_CHANNEL_ENABLE", "NETWORK_SMELL_ENABLE"] {
        let mut input = pairs(C1ConfigPhase::Boundary);
        input.push((name, "0"));
        assert_eq!(validate_env(input, C1ConfigPhase::Boundary), Err(C1ConfigFault::ForbiddenChannel(name)));
    }
}

#[cfg(unix)]
#[test]
fn ignores_unrelated_values_without_decoding() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let mut input: Vec<(OsString, OsString)> = pairs(C1ConfigPhase::Boundary).into_iter()
        .map(|(k, v)| (k.into(), v.into())).collect();
    input.push(("UNRELATED".into(), OsString::from_vec(vec![0xff])));
    assert_eq!(validate_env(input, C1ConfigPhase::Boundary), Ok(()));
}

#[cfg(unix)]
#[test]
fn rejects_non_utf8_keys() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let mut input: Vec<(OsString, OsString)> = pairs(C1ConfigPhase::Boundary).into_iter()
        .map(|(k, v)| (k.into(), v.into())).collect();
    input.push((OsString::from_vec(vec![0xff]), "1".into()));
    assert_eq!(validate_env(input, C1ConfigPhase::Boundary), Err(C1ConfigFault::NonUtf8Key));
}

#[test]
fn rejects_uninitialized_or_wrong_lifecycle_caches() {
    let field = C1FieldConfigSnapshot {
        crn_competence: Some(true), gate_from_start: Some(true),
        step_cap_bits: Some(Some(0.01_f32.to_bits())), forward_enabled: Some(true),
        forward_steps: Some(1), forward_interval: Some(200), shuffle_depth: Some(8),
    };
    let valid = C1ConfigSnapshot { field, microcycles: Some(1), sleep_learning: Some(false) };
    assert_eq!(valid.validate(), Ok(()));
    for (microcycles, expected) in [(None, C1ConfigFault::Uninitialized("field_microcycles")),
        (Some(2), C1ConfigFault::CacheMismatch("field_microcycles"))] {
        assert_eq!(C1ConfigSnapshot { microcycles, ..valid }.validate(), Err(expected));
    }
    for (sleep_learning, expected) in [(None, C1ConfigFault::Uninitialized("field_sleep_learning")),
        (Some(true), C1ConfigFault::CacheMismatch("field_sleep_learning"))] {
        assert_eq!(C1ConfigSnapshot { sleep_learning, ..valid }.validate(), Err(expected));
    }
}
