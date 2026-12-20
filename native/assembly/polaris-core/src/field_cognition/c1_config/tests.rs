use super::*;

fn valid() -> C1FieldConfigSnapshot {
    C1FieldConfigSnapshot {
        crn_competence: Some(true), gate_from_start: Some(true),
        step_cap_bits: Some(Some(0.01_f32.to_bits())), forward_enabled: Some(true),
        forward_steps: Some(1), forward_interval: Some(200), shuffle_depth: Some(8),
    }
}

#[test]
fn accepts_exact_initialized_defaults() {
    assert_eq!(valid().validate(), Ok(()));
}

#[test]
fn rejects_each_uninitialized_selector() {
    use C1FieldSetting::*;
    for key in [CrnCompetence, GateFromStart, StepCap, ForwardEnabled,
                ForwardSteps, ForwardInterval, ShuffleDepth] {
        let mut state = valid();
        match key {
            CrnCompetence => state.crn_competence = None,
            GateFromStart => state.gate_from_start = None,
            StepCap => state.step_cap_bits = None,
            ForwardEnabled => state.forward_enabled = None,
            ForwardSteps => state.forward_steps = None,
            ForwardInterval => state.forward_interval = None,
            ShuffleDepth => state.shuffle_depth = None,
        }
        assert_eq!(state.validate(), Err(C1FieldConfigFault::Uninitialized(key)));
    }
}

#[test]
fn rejects_wrong_research_booleans() {
    let mut state = valid();
    state.crn_competence = Some(false);
    assert_eq!(state.validate(), Err(C1FieldConfigFault::Mismatch(C1FieldSetting::CrnCompetence)));
    state = valid();
    state.gate_from_start = Some(false);
    assert_eq!(state.validate(), Err(C1FieldConfigFault::Mismatch(C1FieldSetting::GateFromStart)));
}

#[test]
fn rejects_unset_or_wrong_step_cap_bits() {
    for bits in [None, Some(0.01_f32.to_bits() + 1), Some(0.0_f32.to_bits()),
                 Some(f32::NAN.to_bits()), Some(f32::INFINITY.to_bits())] {
        let mut state = valid();
        state.step_cap_bits = Some(bits);
        assert_eq!(state.validate(), Err(C1FieldConfigFault::Mismatch(C1FieldSetting::StepCap)));
    }
}

#[test]
fn rejects_nondefault_forward_selectors() {
    use C1FieldSetting::*;
    for key in [ForwardEnabled, ForwardSteps, ForwardInterval, ShuffleDepth] {
        let mut state = valid();
        match key {
            ForwardEnabled => state.forward_enabled = Some(false),
            ForwardSteps => state.forward_steps = Some(2),
            ForwardInterval => state.forward_interval = Some(1),
            ShuffleDepth => state.shuffle_depth = Some(64),
            _ => unreachable!(),
        }
        assert_eq!(state.validate(), Err(C1FieldConfigFault::Mismatch(key)));
    }
}
