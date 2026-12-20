//! Source-only regression specifications for the legacy AIF wire boundary.
//! This reference layout is independent of the feature-on implementation.

use super::resource::{CostBound, ResourceFactor, StationaryContext};
use super::ActiveInferenceLoop;
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

const SENTINEL: u64 = 0x0123_4567_89ab_cdef;
const LEGACY_FIELDS: [&str; 13] = [
    "n_states",
    "n_observations",
    "n_actions",
    "likelihood",
    "transitions",
    "preference",
    "posterior",
    "hard_prior",
    "hard_prior_weight",
    "total_observations",
    "total_efe_computations",
    "total_actions_selected",
    "total_bmr_passes",
];

// The archived derived layout, without adding an Option tag or profile field.
// Deserialization here is intentionally raw so clamp tests can encode values
// that the production AIF must normalize on read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename = "ActiveInferenceLoop")]
struct ArchivedLegacyAif {
    n_states: usize,
    n_observations: usize,
    n_actions: usize,
    likelihood: Array2<f32>,
    transitions: Vec<Array2<f32>>,
    preference: Array1<f32>,
    posterior: Array1<f32>,
    hard_prior: Array1<f32>,
    hard_prior_weight: f32,
    total_observations: u64,
    total_efe_computations: u64,
    total_actions_selected: u64,
    total_bmr_passes: u64,
}

impl From<&ActiveInferenceLoop> for ArchivedLegacyAif {
    fn from(aif: &ActiveInferenceLoop) -> Self {
        Self {
            n_states: aif.n_states,
            n_observations: aif.n_observations,
            n_actions: aif.n_actions,
            likelihood: aif.likelihood.clone(),
            transitions: aif.transitions.clone(),
            preference: aif.preference.clone(),
            posterior: aif.posterior.clone(),
            hard_prior: aif.hard_prior.clone(),
            hard_prior_weight: aif.hard_prior_weight,
            total_observations: aif.total_observations,
            total_efe_computations: aif.total_efe_computations,
            total_actions_selected: aif.total_actions_selected,
            total_bmr_passes: aif.total_bmr_passes,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ArchivedEnvelope {
    aif: ArchivedLegacyAif,
    sentinel: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct CurrentEnvelope {
    aif: ActiveInferenceLoop,
    sentinel: u64,
}

fn fixture() -> ActiveInferenceLoop {
    // Distinct sizes, nonuniform arrays, and distinct counters expose swaps.
    let mut aif = ActiveInferenceLoop::new(2, 3, 1);
    aif.likelihood = Array2::from_shape_vec(
        (2, 3),
        vec![0.125, 0.25, 0.625, 0.5, 0.375, 0.125],
    )
    .unwrap();
    aif.transitions = vec![
        Array2::from_shape_vec((2, 2), vec![0.75, 0.25, 0.125, 0.875]).unwrap(),
    ];
    aif.preference = Array1::from_vec(vec![0.5, 0.125, 0.375]);
    aif.posterior = Array1::from_vec(vec![0.25, 0.75]);
    aif.hard_prior = Array1::from_vec(vec![0.875, 0.125]);
    aif.hard_prior_weight = 0.625;
    aif.total_observations = 17;
    aif.total_efe_computations = 257;
    aif.total_actions_selected = 65_539;
    aif.total_bmr_passes = 4_294_967_301;
    assert!(!aif.resource_profile_present());
    aif
}

fn assert_restored(aif: &ActiveInferenceLoop, expected: &ArchivedLegacyAif) {
    assert!(!aif.resource_profile_present());
    assert!(aif.resource_factor.is_none());
    assert_eq!(&ArchivedLegacyAif::from(aif), expected);
}

fn cbor_bytes<T: Serialize>(value: &T) -> Vec<u8> {
    let mut bytes = Vec::new();
    ciborium::ser::into_writer(value, &mut bytes).unwrap();
    bytes
}

#[test]
fn absent_profile_json_is_exact_legacy_wire() {
    let aif = fixture();
    let archived = ArchivedLegacyAif::from(&aif);
    let expected = serde_json::to_vec(&archived).unwrap();
    let actual = serde_json::to_vec(&aif).unwrap();
    assert_eq!(actual, expected);
    let json = std::str::from_utf8(&actual).unwrap();
    let mut previous_end = 0;
    for name in LEGACY_FIELDS {
        let key = format!("\"{name}\":");
        let start = json.find(&key).unwrap();
        assert!(start >= previous_end, "legacy field order changed: {name}");
        previous_end = start + key.len();
    }
    assert!(!json.contains("resource_factor"));
    let restored: ActiveInferenceLoop = serde_json::from_slice(&expected).unwrap();
    assert_restored(&restored, &archived);
    let old_reader: ArchivedLegacyAif = serde_json::from_slice(&actual).unwrap();
    assert_eq!(old_reader, archived);
}

#[test]
fn absent_profile_cbor_is_exact_legacy_wire() {
    let aif = fixture();
    let archived = ArchivedLegacyAif::from(&aif);
    let expected = cbor_bytes(&archived);
    let actual = cbor_bytes(&aif);
    assert_eq!(actual, expected);
    let value: ciborium::Value = ciborium::de::from_reader(actual.as_slice()).unwrap();
    let ciborium::Value::Map(fields) = value else {
        panic!("legacy CBOR must retain its named struct map");
    };
    let keys: Vec<&str> = fields
        .iter()
        .map(|(key, _)| key.as_text().expect("named field"))
        .collect();
    assert_eq!(keys.as_slice(), LEGACY_FIELDS.as_slice());
    let restored: ActiveInferenceLoop =
        ciborium::de::from_reader(expected.as_slice()).unwrap();
    assert_restored(&restored, &archived);
    let old_reader: ArchivedLegacyAif = ciborium::de::from_reader(actual.as_slice()).unwrap();
    assert_eq!(old_reader, archived);
}

fn assert_bincode_sentinel<C: bincode::config::Config + Copy>(config: C) {
    let aif = fixture();
    let archived = ArchivedEnvelope {
        aif: ArchivedLegacyAif::from(&aif),
        sentinel: SENTINEL,
    };
    let current = CurrentEnvelope {
        aif,
        sentinel: SENTINEL,
    };
    let expected = bincode::serde::encode_to_vec(&archived, config).unwrap();
    let actual = bincode::serde::encode_to_vec(&current, config).unwrap();
    assert_eq!(actual, expected);
    let (restored, consumed): (CurrentEnvelope, usize) =
        bincode::serde::decode_from_slice(&expected, config).unwrap();
    assert_eq!(consumed, expected.len());
    assert_eq!(restored.sentinel, SENTINEL);
    assert_restored(&restored.aif, &archived.aif);
    let (old_reader, consumed): (ArchivedEnvelope, usize) =
        bincode::serde::decode_from_slice(&actual, config).unwrap();
    assert_eq!(consumed, actual.len());
    assert_eq!(old_reader.sentinel, SENTINEL);
    assert_eq!(old_reader.aif, archived.aif);
}

#[test]
fn absent_profile_bincode_standard_preserves_trailing_sentinel() {
    assert_bincode_sentinel(bincode::config::standard());
}

#[test]
fn absent_profile_bincode_legacy_preserves_trailing_sentinel() {
    assert_bincode_sentinel(bincode::config::legacy());
}

#[test]
fn absent_profile_postcard_preserves_trailing_sentinel() {
    let aif = fixture();
    let archived = ArchivedEnvelope {
        aif: ArchivedLegacyAif::from(&aif),
        sentinel: SENTINEL,
    };
    let current = CurrentEnvelope {
        aif,
        sentinel: SENTINEL,
    };
    let expected = postcard::to_allocvec(&archived).unwrap();
    let actual = postcard::to_allocvec(&current).unwrap();
    assert_eq!(actual, expected);
    let (restored, remaining): (CurrentEnvelope, &[u8]) =
        postcard::take_from_bytes(&expected).unwrap();
    assert!(remaining.is_empty());
    assert_eq!(restored.sentinel, SENTINEL);
    assert_restored(&restored.aif, &archived.aif);
    let (old_reader, remaining): (ArchivedEnvelope, &[u8]) =
        postcard::take_from_bytes(&actual).unwrap();
    assert!(remaining.is_empty());
    assert_eq!(old_reader.sentinel, SENTINEL);
    assert_eq!(old_reader.aif, archived.aif);
}

fn zero_row_profile() -> ResourceFactor {
    let factor = ResourceFactor::prepare(
        "component".into(),
        0,
        StationaryContext::component(1),
        CostBound {
            max_paid_attempts: 4,
            minimum_post_attempt_atp_ticks: 1 << 24,
        },
    )
    .unwrap();
    assert!(factor.active());
    assert_eq!(factor.observation_count(), 0);
    factor
}

fn assert_all_legacy_codecs_reject(aif: &ActiveInferenceLoop) {
    assert!(aif.resource_profile_present());
    let mut json = Vec::new();
    assert!(serde_json::to_writer(&mut json, aif).is_err());
    assert!(json.is_empty(), "reject before emitting legacy JSON fields");
    let mut cbor = Vec::new();
    assert!(ciborium::ser::into_writer(aif, &mut cbor).is_err());
    assert!(cbor.is_empty(), "reject before emitting legacy CBOR fields");
    assert!(bincode::serde::encode_to_vec(aif, bincode::config::standard()).is_err());
    assert!(bincode::serde::encode_to_vec(aif, bincode::config::legacy()).is_err());
    assert!(postcard::to_allocvec(aif).is_err());
}

#[test]
fn active_zero_row_profile_refuses_all_legacy_serialization() {
    let mut aif = fixture();
    aif.resource_factor = Some(zero_row_profile());
    assert_all_legacy_codecs_reject(&aif);
    assert!(aif.resource_factor.as_ref().unwrap().active());
    assert_eq!(aif.resource_factor.as_ref().unwrap().observation_count(), 0);
}

#[test]
fn inactive_zero_row_profile_refuses_all_legacy_serialization() {
    // Diagnostic factor decoding does not activate a channel, and is not a
    // composite AIF checkpoint. Inactivity must not permit legacy data loss.
    let diagnostic = serde_json::to_vec(&zero_row_profile()).unwrap();
    let inactive: ResourceFactor = serde_json::from_slice(&diagnostic).unwrap();
    assert!(!inactive.active());
    assert_eq!(inactive.observation_count(), 0);
    let mut aif = fixture();
    aif.resource_factor = Some(inactive);
    assert_all_legacy_codecs_reject(&aif);
    assert!(!aif.resource_factor.as_ref().unwrap().active());
}

fn assert_clamped(aif: &ActiveInferenceLoop, raw: f32) {
    let expected = if raw.is_finite() {
        raw.clamp(ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT, 1.0)
    } else {
        ActiveInferenceLoop::MIN_HARD_PRIOR_WEIGHT
    };
    assert_eq!(aif.hard_prior_weight(), expected);
    assert!(!aif.resource_profile_present());
}

#[test]
fn legacy_json_deserialization_preserves_hard_prior_clamp() {
    for raw in [0.0, -1.0, 0.625, 2.0] {
        let mut archived = ArchivedLegacyAif::from(&fixture());
        archived.hard_prior_weight = raw;
        let json = serde_json::to_vec(&archived).unwrap();
        let restored: ActiveInferenceLoop = serde_json::from_slice(&json).unwrap();
        assert_clamped(&restored, raw);
    }
}

#[test]
fn legacy_binary_deserialization_preserves_hard_prior_clamp() {
    for raw in [0.0, -1.0, 0.625, 2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut archived = ArchivedLegacyAif::from(&fixture());
        archived.hard_prior_weight = raw;
        let cbor = cbor_bytes(&archived);
        let restored: ActiveInferenceLoop = ciborium::de::from_reader(cbor.as_slice()).unwrap();
        assert_clamped(&restored, raw);
        let encoded =
            bincode::serde::encode_to_vec(&archived, bincode::config::standard()).unwrap();
        let (restored, consumed): (ActiveInferenceLoop, usize) =
            bincode::serde::decode_from_slice(&encoded, bincode::config::standard()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_clamped(&restored, raw);
        let encoded =
            bincode::serde::encode_to_vec(&archived, bincode::config::legacy()).unwrap();
        let (restored, consumed): (ActiveInferenceLoop, usize) =
            bincode::serde::decode_from_slice(&encoded, bincode::config::legacy()).unwrap();
        assert_eq!(consumed, encoded.len());
        assert_clamped(&restored, raw);
        let postcard = postcard::to_allocvec(&archived).unwrap();
        let (restored, remaining): (ActiveInferenceLoop, &[u8]) =
            postcard::take_from_bytes(&postcard).unwrap();
        assert!(remaining.is_empty());
        assert_clamped(&restored, raw);
    }
}

#[test]
fn named_json_profile_payload_is_rejected_instead_of_downgraded() {
    for profile in [serde_json::Value::Null, serde_json::to_value(zero_row_profile()).unwrap()] {
        let mut payload = serde_json::to_value(fixture()).unwrap();
        payload.as_object_mut().unwrap().insert("resource_factor".into(), profile);
        assert!(serde_json::from_value::<ActiveInferenceLoop>(payload).is_err());
    }
}

#[test]
fn named_cbor_profile_payload_is_rejected_instead_of_downgraded() {
    let legacy = cbor_bytes(&fixture());
    let mut value: ciborium::Value = ciborium::de::from_reader(legacy.as_slice()).unwrap();
    let ciborium::Value::Map(ref mut fields) = value else { panic!("legacy map"); };
    fields.push((ciborium::Value::Text("resource_factor".into()), ciborium::Value::Null));
    let encoded = cbor_bytes(&value);
    assert!(ciborium::de::from_reader::<ActiveInferenceLoop, _>(encoded.as_slice()).is_err());
}
