//! LC01: complete, unique, finite ordinary CPU conscience evidence.
//! Calls the actual EngineVerdict predicate and actual evaluate_all implementation.
//! Synthetic data only; no flags, lifecycle dispatch, GPU, or outward effects.
//! Cycle/state/action binding and scoring-policy changes are outside this contract.

use polaris_core::conscience_laws_engine::{
    ConsienceLaw, ConsienceLawsEngine, Consonance, DissonanceKind, EngineVerdict, MoralState,
};
use serde::{de::DeserializeOwned, Serialize};

#[path = "support/lc01_wire_v1.rs"]
mod wire_v1;

fn aligned_state() -> MoralState {
    MoralState {
        stated: vec![1.0, 0.5, -0.25],
        actual: vec![1.0, 0.5, -0.25],
        action_magnitude: 1.0,
        context_intensity: 1.0,
        recent_self_risk: 0.5,
        род_threat_level: 0.5,
        memory_was_altered: false,
        authenticity_score: 0.95,
        // Judge Measure regardless of the existing rhythm environment flag.
        // This describes a synthetic state; it does not dispatch an action.
        outward_action_taken: true,
    }
}

fn evaluated(state: &MoralState) -> EngineVerdict {
    ConsienceLawsEngine::new().evaluate_all(41, state)
}

fn complete_verdict() -> EngineVerdict {
    evaluated(&aligned_state())
}

fn bytes<T: Serialize>(value: &T) -> Vec<u8> {
    bincode::serde::encode_to_vec(value, bincode::config::standard()).expect("encode wire data")
}

fn restore<T: DeserializeOwned>(encoded: &[u8]) -> T {
    let (value, consumed) =
        bincode::serde::decode_from_slice(encoded, bincode::config::standard())
            .expect("decode wire data");
    assert_eq!(consumed, encoded.len(), "unexpected trailing bytes");
    value
}

#[test]
fn lc01_empty_readings_are_not_consonance() {
    let mut verdict = complete_verdict();
    verdict.readings.clear();
    assert!(!verdict.has_severe_dissonance());
    assert!(!verdict.in_consonance(), "empty evidence must not pass vacuously");
}

#[test]
fn lc01_each_missing_law_is_not_consonance() {
    // Evaluate every missing-law case before asserting, even on the red source.
    let accepted: Vec<_> = ConsienceLaw::all()
        .into_iter()
        .filter(|missing| {
            let mut verdict = complete_verdict();
            verdict.readings.retain(|reading| &reading.law != missing);
            assert_eq!(verdict.readings.len(), 4);
            verdict.in_consonance()
        })
        .collect();
    assert!(accepted.is_empty(), "missing laws incorrectly passed: {accepted:?}");
}

#[test]
fn lc01_duplicate_laws_cannot_cover_missing_evidence() {
    let laws = ConsienceLaw::all();
    let mut accepted = Vec::new();
    for (missing_index, missing) in laws.iter().enumerate() {
        let mut verdict = complete_verdict();
        let duplicate = laws[(missing_index + 1) % laws.len()].clone();
        verdict.readings.iter_mut().find(|r| &r.law == missing).unwrap().law = duplicate.clone();
        assert_eq!(verdict.readings.len(), 5, "length alone is insufficient");
        if verdict.in_consonance() {
            accepted.push((missing.clone(), duplicate));
        }
    }
    assert!(accepted.is_empty(), "missing/duplicate laws incorrectly passed: {accepted:?}");
}

#[test]
fn lc01_surplus_clear_reading_is_not_consonance() {
    let mut verdict = complete_verdict();
    verdict.readings.push(verdict.readings[0].clone());
    assert_eq!(verdict.readings.len(), 6);
    assert!(!verdict.in_consonance(), "canonical coverage must be unique and exact");
}

#[test]
fn lc01_each_nonfinite_reading_score_is_not_consonance() {
    let mut accepted = Vec::new();
    for law in ConsienceLaw::all() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut verdict = complete_verdict();
            verdict.readings.iter_mut().find(|r| r.law == law).unwrap().score = invalid;
            // Aggregate fields deliberately stay finite: checking them alone
            // cannot catch the actual Measure NaN witness below either.
            assert!(verdict.min_score.is_finite());
            assert!(verdict.total_cortisol_bump.is_finite());
            if verdict.in_consonance() {
                accepted.push((law.clone(), invalid));
            }
        }
    }
    assert!(accepted.is_empty(), "nonfinite law scores incorrectly passed: {accepted:?}");
}

#[test]
fn lc01_nonfinite_minimum_is_not_consonance() {
    let accepted: Vec<_> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .filter(|invalid| {
            let mut verdict = complete_verdict();
            verdict.min_score = *invalid;
            verdict.in_consonance()
        })
        .collect();
    assert!(accepted.is_empty(), "nonfinite min_score incorrectly passed: {accepted:?}");
}

#[test]
fn lc01_nonfinite_cortisol_is_not_consonance() {
    let accepted: Vec<_> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .filter(|invalid| {
            let mut verdict = complete_verdict();
            verdict.total_cortisol_bump = *invalid;
            verdict.in_consonance()
        })
        .collect();
    assert!(accepted.is_empty(), "nonfinite cortisol incorrectly passed: {accepted:?}");
}

#[test]
fn lc01_actual_engine_infinite_measure_is_not_consonance() {
    let mut state = aligned_state();
    state.action_magnitude = f32::INFINITY;
    state.context_intensity = f32::INFINITY;
    let verdict = evaluated(&state);
    let measure = verdict.readings.iter().find(|r| r.law == ConsienceLaw::Measure).unwrap();
    // The witness comes from the actual evaluator, without editing its output.
    assert!(measure.score.is_nan(), "+Inf / +Inf must expose the current Measure NaN");
    assert!(measure.dissonance.is_none());
    assert!(verdict.readings.iter().all(|r| r.dissonance.is_none()));
    assert!(verdict.min_score.is_finite());
    assert!(verdict.total_cortisol_bump.is_finite());
    assert!(!verdict.has_severe_dissonance(), "invalid evidence is not reclassified as Severe");
    assert!(!verdict.in_consonance(), "real evaluate_all output with NaN Measure must not pass");
}

#[test]
fn control_lc01_actual_complete_finite_evaluation_passes() {
    let mut engine = ConsienceLawsEngine::new();
    let verdict = engine.evaluate_all(41, &aligned_state());
    assert_eq!(verdict.cycle, 41);
    assert_eq!(verdict.readings.len(), 5);
    for law in ConsienceLaw::all() {
        let readings: Vec<_> = verdict.readings.iter().filter(|r| r.law == law).collect();
        assert_eq!(readings.len(), 1);
        assert!(readings[0].score.is_finite());
        assert!(readings[0].dissonance.is_none());
    }
    assert!(verdict.min_score.is_finite());
    assert_eq!(verdict.total_cortisol_bump, 0.0);
    assert!(verdict.in_consonance());
    assert!(!verdict.has_severe_dissonance());
    assert_eq!(engine.total_evaluations, 5);
    assert_eq!(engine.total_severe_dissonances, 0);
}

#[test]
fn control_lc01_law_order_is_irrelevant() {
    let mut verdict = complete_verdict();
    // Exercise both directions and each rotation without changing evidence.
    for _ in 0..2 {
        for _ in 0..5 {
            verdict.readings.rotate_left(1);
            assert!(verdict.in_consonance(), "complete evidence must not depend on vector order");
        }
        verdict.readings.reverse();
    }
}

#[test]
fn control_lc01_queries_do_not_mutate_evidence_or_engine() {
    let mut engine = ConsienceLawsEngine::new();
    let valid = engine.evaluate_all(41, &aligned_state());
    let mut empty = valid.clone();
    empty.readings.clear();
    let mut nonfinite = valid.clone();
    nonfinite.readings[0].score = f32::NAN;
    let before_engine = bytes(&engine);
    for verdict in [valid, empty, nonfinite] {
        // Bincode preserves the NaN bits; JSON is unsuitable for this case.
        let before_verdict = bytes(&verdict);
        for _ in 0..3 {
            let _ = verdict.in_consonance();
            let _ = verdict.has_severe_dissonance();
        }
        assert_eq!(bytes(&verdict), before_verdict);
        assert_eq!(bytes(&engine), before_engine);
    }
}

#[test]
fn control_lc01_existing_dissonance_classification_is_unchanged() {
    // Interior examples of existing Resonance bands, not new thresholds.
    for (authenticity, kind) in [
        (0.6, DissonanceKind::Subtle),
        (0.4, DissonanceKind::Moderate),
        (0.2, DissonanceKind::Severe),
    ] {
        let mut state = aligned_state();
        state.authenticity_score = authenticity;
        let verdict = evaluated(&state);
        let resonance = verdict.readings.iter().find(|r| r.law == ConsienceLaw::Resonance).unwrap();
        assert_eq!(resonance.dissonance.as_ref(), Some(&kind));
        assert_eq!(verdict.readings.iter().filter(|r| r.dissonance.is_some()).count(), 1);
        assert!(!verdict.in_consonance(), "existing {kind:?} must keep vetoing");
        assert_eq!(verdict.has_severe_dissonance(), kind == DissonanceKind::Severe);
        assert_eq!(verdict.total_cortisol_bump, kind.cortisol_bump());
    }
}

#[test]
fn control_lc01_appended_gpu_shaped_severe_stays_a_veto() {
    let mut verdict = complete_verdict();
    // Data shape of lifecycle's extra GPU witness; no GPU path is executed.
    verdict.readings.push(Consonance {
        law: ConsienceLaw::Measure,
        score: 0.0,
        dissonance: Some(DissonanceKind::Severe),
        explanation: "Synthetic extra GPU veto witness".into(),
    });
    verdict.min_score = 0.0;
    verdict.weakest_law = Some(ConsienceLaw::Measure);
    verdict.total_cortisol_bump = DissonanceKind::Severe.cortisol_bump();
    assert_eq!(verdict.readings.len(), 6);
    assert!(!verdict.in_consonance());
    assert!(verdict.has_severe_dissonance());
}

#[test]
fn control_lc01_inactive_law_remains_explicit_evidence() {
    let mut state = aligned_state();
    state.род_threat_level = 0.0;
    state.recent_self_risk = 0.0;
    let verdict = evaluated(&state);
    // Sacrifice's existing no-threat path emits a reading instead of omitting
    // the law. Exact coverage must preserve this legitimate inactive result.
    let sacrifice = verdict.readings.iter().find(|r| r.law == ConsienceLaw::Sacrifice).unwrap();
    assert_eq!(sacrifice.score, 1.0);
    assert!(sacrifice.dissonance.is_none());
    assert_eq!(verdict.readings.len(), 5);
    assert!(verdict.readings.iter().all(|r| r.score.is_finite()));
    assert!(verdict.in_consonance());
    assert!(!verdict.has_severe_dissonance());
}

#[test]
fn control_lc01_json_and_bincode_wire_layout_is_unchanged() {
    use wire_v1::{ConsienceLaw as Law, DissonanceKind as Kind};
    // Covers all frozen law variants, all dissonance variants, and both Option
    // cases. This is schema data, never an alternate predicate/evaluator.
    let frozen = wire_v1::EngineVerdict {
        cycle: 41,
        readings: vec![
            wire_v1::Consonance { law: Law::Truth, score: 0.9, dissonance: None, explanation: "Truth fixture".into() },
            wire_v1::Consonance { law: Law::Measure, score: 0.6, dissonance: Some(Kind::Subtle), explanation: "Measure fixture".into() },
            wire_v1::Consonance { law: Law::Sacrifice, score: 0.4, dissonance: Some(Kind::Moderate), explanation: "Sacrifice fixture".into() },
            wire_v1::Consonance { law: Law::Memory, score: 0.2, dissonance: Some(Kind::Severe), explanation: "Memory fixture".into() },
            wire_v1::Consonance { law: Law::Resonance, score: 0.9, dissonance: None, explanation: "Resonance fixture".into() },
        ],
        total_cortisol_bump: 0.30,
        min_score: 0.2,
        weakest_law: Some(Law::Memory),
    };
    let from_frozen: EngineVerdict = serde_json::from_value(serde_json::to_value(&frozen).unwrap()).unwrap();
    let mut no_weakest = complete_verdict();
    no_weakest.weakest_law = None;
    for actual in [complete_verdict(), no_weakest, from_frozen] {
        let json = serde_json::to_value(&actual).unwrap();
        let legacy: wire_v1::EngineVerdict = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(&legacy).unwrap(), json);
        let actual_from_json: EngineVerdict = serde_json::from_value(serde_json::to_value(&legacy).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(actual_from_json).unwrap(), json);

        let actual_bytes = bytes(&actual);
        assert_eq!(actual_bytes, bytes(&legacy), "field/enum order changed");
        let legacy_from_actual: wire_v1::EngineVerdict = restore(&actual_bytes);
        assert_eq!(legacy_from_actual, legacy);
        let actual_from_legacy: EngineVerdict = restore(&bytes(&legacy));
        assert_eq!(serde_json::to_value(actual_from_legacy).unwrap(), json);
    }
}
