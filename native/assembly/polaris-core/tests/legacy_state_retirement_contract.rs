//! SOURCE-ONLY until separately admitted. Pure codec cases construct no Organism.
//! Owner cases stay ignored and require the reviewed CPU environment / empty cwd.
//! Positional checks prove only the local prefix-slot-suffix boundary, not whole
//! historical Organism compatibility. Enable persistence_v3 for postcard and v3.

#[path = "../src/legacy_stdp_archive.rs"]
mod legacy_stdp_archive;

use legacy_stdp_archive::LegacyStdpArchive;
use polaris_core::stdp::{SpikeEvent, StdpEngine};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::VecDeque;

fn old_payload(empty: bool) -> StdpEngine {
    StdpEngine {
        d_model: 7,
        spike_threshold: 0.375,
        window_cycles: 19,
        a_plus: 0.125,
        a_minus: -0.0625,
        tau_plus: 3.25,
        tau_minus: 9.5,
        recent_spikes: if empty { VecDeque::new() } else { VecDeque::from(vec![
            SpikeEvent { cycle: 9, neuron_idx: 3, magnitude: 0.75 },
            SpikeEvent { cycle: 4, neuron_idx: 1, magnitude: -0.25 },
            SpikeEvent { cycle: 9, neuron_idx: 3, magnitude: 0.75 },
        ]) },
        pending_delta: if empty { vec![] } else {
            vec![((3, 1), 0.25), ((1, 3), -0.5), ((3, 1), -0.0)]
        },
        events_processed: 0x1_0000_0007,
    }
}

fn cbor<T: Serialize>(value: &T) -> Vec<u8> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).unwrap();
    bytes
}

fn from_cbor<T: DeserializeOwned>(bytes: &[u8]) -> T {
    let mut cursor = std::io::Cursor::new(bytes);
    let value = ciborium::from_reader(&mut cursor).unwrap();
    assert_eq!(cursor.position() as usize, bytes.len());
    value
}

fn same_payload(a: &Option<StdpEngine>, b: &Option<StdpEngine>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.d_model == b.d_model && a.window_cycles == b.window_cycles
                && a.events_processed == b.events_processed
                && [a.spike_threshold, a.a_plus, a.a_minus, a.tau_plus, a.tau_minus]
                    .map(f32::to_bits)
                    == [b.spike_threshold, b.a_plus, b.a_minus, b.tau_plus, b.tau_minus]
                    .map(f32::to_bits)
                && a.recent_spikes.len() == b.recent_spikes.len()
                && a.recent_spikes.iter().zip(&b.recent_spikes).all(|(x, y)|
                    x.cycle == y.cycle && x.neuron_idx == y.neuron_idx
                        && x.magnitude.to_bits() == y.magnitude.to_bits())
                && a.pending_delta.len() == b.pending_delta.len()
                && a.pending_delta.iter().zip(&b.pending_delta).all(|(x, y)|
                    x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
        }
        _ => false,
    }
}

fn assert_payload(a: &Option<StdpEngine>, b: &Option<StdpEngine>) {
    assert!(same_payload(a, b), "legacy values, float bits, multiplicity or order changed: {a:?} vs {b:?}");
}

#[derive(Serialize, Deserialize)]
struct OldNamed {
    #[serde(default)]
    stdp_engine: Option<StdpEngine>,
}

#[derive(Clone, Serialize, Deserialize)]
struct NewNamed {
    #[serde(default, rename = "stdp_engine")]
    archive: LegacyStdpArchive,
}

#[test]
fn independent_old_engine_source_is_frozen() {
    use sha2::{Digest, Sha256};
    assert_eq!(format!("{:x}", Sha256::digest(include_bytes!("../src/stdp.rs"))),
        "93c08e27c0e46498a2a6f7e4a4b1fe525e281c682c9f40681e65557a83faebf8");
}

#[test]
fn named_json_cbor_none_empty_and_nonempty_preserve_every_value_and_clone() {
    for expected in [None, Some(old_payload(true)), Some(old_payload(false))] {
        let old = OldNamed { stdp_engine: expected.clone() };
        let json = serde_json::to_vec(&old).unwrap();
        let new: NewNamed = serde_json::from_slice(&json).unwrap();
        let emitted = serde_json::to_vec(&new.clone()).unwrap();
        assert_eq!(json, emitted);
        assert_payload(&expected, &serde_json::from_slice::<OldNamed>(&emitted).unwrap().stdp_engine);
        let old_bytes = cbor(&old);
        let new: NewNamed = from_cbor(&old_bytes);
        let new_bytes = cbor(&new.clone());
        assert_eq!(old_bytes, new_bytes);
        assert_payload(&expected, &from_cbor::<OldNamed>(&new_bytes).stdp_engine);
    }
}

#[test]
fn cbor_float_edges_use_only_old_cbor_codec_as_oracle() {
    let mut edge = old_payload(false);
    edge.spike_threshold = -0.0;
    edge.a_plus = f32::INFINITY;
    edge.a_minus = f32::NEG_INFINITY;
    edge.tau_plus = f32::from_bits(0x7fc0_1234);
    edge.tau_minus = f32::from_bits(1);
    edge.recent_spikes[0].magnitude = -0.0;
    edge.recent_spikes[1].magnitude = f32::from_bits(0xffc0_4321);
    edge.pending_delta[0].1 = f32::INFINITY;
    let input = cbor(&Some(edge));
    let oracle: Option<StdpEngine> = from_cbor(&input);
    // The original codec may canonicalize NaN. Compare to its decoded bits,
    // never to JSON or an assumption about preservation of NaN payload bits.
    let archive: LegacyStdpArchive = from_cbor(&input);
    let output = cbor(&archive.clone());
    assert_eq!(cbor(&oracle), output);
    assert_payload(&oracle, &from_cbor::<Option<StdpEngine>>(&output));
    assert_eq!(oracle.as_ref().unwrap().spike_threshold.to_bits(), (-0.0_f32).to_bits());
}

/// The Vec-backed CBOR map retains duplicates; the decoder sees raw map bytes.
fn raw_map(entries: Vec<(&str, Vec<u8>)>) -> Vec<u8> {
    let mut bytes = vec![0xbf];
    for (key, value) in entries {
        bytes.extend(cbor(&key));
        bytes.extend(value);
    }
    bytes.push(0xff);
    bytes
}

fn assert_json_parity(bytes: &[u8], accepted: bool) {
    let old = serde_json::from_slice::<OldNamed>(bytes);
    let new = serde_json::from_slice::<NewNamed>(bytes);
    assert_eq!(old.is_ok(), accepted, "old witness classification");
    assert_eq!(new.is_ok(), accepted, "archive classification");
    if let (Ok(old), Ok(new)) = (old, new) {
        let returned: OldNamed = serde_json::from_slice(&serde_json::to_vec(&new).unwrap()).unwrap();
        assert_payload(&old.stdp_engine, &returned.stdp_engine);
    }
}

fn assert_cbor_parity(bytes: &[u8], accepted: bool) {
    let old = ciborium::from_reader::<OldNamed, _>(bytes);
    let new = ciborium::from_reader::<NewNamed, _>(bytes);
    assert_eq!(old.is_ok(), accepted, "old witness classification");
    assert_eq!(new.is_ok(), accepted, "archive classification");
    if let (Ok(old), Ok(new)) = (old, new) {
        assert_payload(&old.stdp_engine, &from_cbor::<OldNamed>(&cbor(&new)).stdp_engine);
    }
}

#[test]
fn raw_json_missing_null_malformed_duplicate_and_unknown_keys_match_old() {
    let payload = serde_json::to_string(&old_payload(false)).unwrap();
    for valid in ["{}".to_owned(), "{\"stdp_engine\":null}".to_owned(),
        format!("{{\"stdp_engine\":{payload},\"unknown_owner_key\":42}}"),
        format!("{{\"stdp_engine\":{{\"unknown_payload_key\":42,{}}}}}", &payload[1..payload.len()-1]),
        format!("{{\"stdp_engine\":{}}}", payload.replacen("\"cycle\":9", "\"unknown_spike_key\":42,\"cycle\":9", 1)),
    ] { assert_json_parity(valid.as_bytes(), true); }
    let missing = payload.replacen("\"d_model\":7,", "", 1);
    let wrong_type = payload.replacen("\"d_model\":7", "\"d_model\":\"seven\"", 1);
    let duplicate = payload.replacen("\"d_model\":7", "\"d_model\":7,\"d_model\":8", 1);
    let spike_duplicate = payload.replacen("\"cycle\":9", "\"cycle\":9,\"cycle\":8", 1);
    let spike_missing = payload.replacen("\"cycle\":9,", "", 1);
    for invalid in ["{\"stdp_engine\":{}}".to_owned(), "{\"stdp_engine\":false}".to_owned(),
        "{\"stdp_engine\":null,\"stdp_engine\":null}".to_owned(),
        format!("{{\"stdp_engine\":null,\"stdp_engine\":{payload}}}"),
        format!("{{\"stdp_engine\":{payload},\"stdp_engine\":null}}"),
        format!("{{\"stdp_engine\":{missing}}}"), format!("{{\"stdp_engine\":{wrong_type}}}"),
        format!("{{\"stdp_engine\":{duplicate}}}"), format!("{{\"stdp_engine\":{spike_duplicate}}}"),
        format!("{{\"stdp_engine\":{spike_missing}}}"),
    ] { assert_json_parity(invalid.as_bytes(), false); }
    let missing: NewNamed = serde_json::from_str("{}").unwrap();
    assert_eq!(serde_json::to_string(&missing).unwrap(), "{\"stdp_engine\":null}");
}

#[test]
fn raw_cbor_missing_null_malformed_duplicate_and_unknown_keys_match_old() {
    use ciborium::value::Value;
    let payload = old_payload(false);
    let fields = match from_cbor::<Value>(&cbor(&payload)) { Value::Map(v) => v, _ => unreachable!() };
    let key = |v: &Value, name: &str| matches!(v, Value::Text(s) if s == name);
    assert_cbor_parity(&raw_map(vec![]), true);
    assert_cbor_parity(&raw_map(vec![("stdp_engine", cbor(&Option::<u8>::None))]), true);
    assert_cbor_parity(&raw_map(vec![("stdp_engine", cbor(&payload)), ("unknown_owner_key", cbor(&42))]), true);
    for null_first in [false, true] {
        let entries = if null_first { vec![("stdp_engine", vec![0xf6]), ("stdp_engine", cbor(&payload))] }
            else { vec![("stdp_engine", cbor(&payload)), ("stdp_engine", vec![0xf6])] };
        assert_cbor_parity(&raw_map(entries), false);
    }
    assert_cbor_parity(&raw_map(vec![("stdp_engine", vec![0xf6]), ("stdp_engine", vec![0xf6])]), false);
    assert_cbor_parity(&raw_map(vec![("stdp_engine", cbor(&false))]), false);
    assert_cbor_parity(&raw_map(vec![("stdp_engine", cbor(&Value::Map(vec![])))]), false);
    let mut missing = fields.clone();
    missing.retain(|(k, _)| !key(k, "d_model"));
    let mut wrong = fields.clone();
    wrong.iter_mut().find(|(k, _)| key(k, "d_model")).unwrap().1 = Value::Text("seven".into());
    let mut duplicate = fields.clone();
    duplicate.push((Value::Text("d_model".into()), Value::Integer(8.into())));
    let mut unknown = fields.clone();
    unknown.push((Value::Text("unknown_payload_key".into()), Value::Integer(42.into())));
    for (changed, accepted) in [(missing, false), (wrong, false), (duplicate, false), (unknown, true)] {
        assert_cbor_parity(&raw_map(vec![("stdp_engine", cbor(&Value::Map(changed)))]), accepted);
    }
    for change in ["duplicate", "missing", "unknown"] {
        let mut changed = fields.clone();
        let spikes = &mut changed.iter_mut().find(|(k, _)| key(k, "recent_spikes")).unwrap().1;
        let spike = match spikes { Value::Array(a) => &mut a[0], _ => unreachable!() };
        if let Value::Map(spike) = spike {
            match change {
                "duplicate" => spike.push((Value::Text("cycle".into()), Value::Integer(8.into()))),
                "missing" => spike.retain(|(k, _)| !key(k, "cycle")),
                _ => spike.push((Value::Text("unknown_spike_key".into()), Value::Integer(42.into()))),
            }
        } else { unreachable!() }
        assert_cbor_parity(&raw_map(vec![("stdp_engine", cbor(&Value::Map(changed)))]), change == "unknown");
    }
    let missing: NewNamed = from_cbor(&raw_map(vec![]));
    assert_eq!(cbor(&missing), cbor(&OldNamed { stdp_engine: None }));
}

#[derive(Serialize, Deserialize)]
struct OldPositional {
    prefix: u64,
    stdp_engine: Option<StdpEngine>,
    suffix: [u8; 5],
}

#[derive(Serialize, Deserialize)]
struct NewPositional {
    prefix: u64,
    archive: LegacyStdpArchive,
    suffix: [u8; 5],
}

fn positional_case(payload: Option<StdpEngine>) -> (OldPositional, NewPositional) {
    let new = NewPositional {
        prefix: 0x01_0203_0405_0607,
        archive: from_cbor(&cbor(&payload)),
        suffix: [0x13, 0x37, 0xab, 0xcd, 0xef],
    };
    let old = OldPositional { prefix: new.prefix, stdp_engine: payload, suffix: new.suffix };
    (old, new)
}

fn assert_envelope(old: &OldPositional, new: &NewPositional) {
    assert_eq!(old.prefix, new.prefix);
    assert_eq!(old.suffix, new.suffix);
    assert_payload(&old.stdp_engine, &from_cbor::<Option<StdpEngine>>(&cbor(&new.archive)));
}

#[test]
fn local_bincode_prefix_slot_suffix_is_equal_bidirectional_and_fully_consumed() {
    for payload in [None, Some(old_payload(true)), Some(old_payload(false))] {
        let (old, new) = positional_case(payload);
        let config = bincode::config::standard();
        let old_bytes = bincode::serde::encode_to_vec(&old, config).unwrap();
        let new_bytes = bincode::serde::encode_to_vec(&new, config).unwrap();
        assert_eq!(old_bytes, new_bytes);
        let (read_new, used): (NewPositional, _) = bincode::serde::decode_from_slice(&old_bytes, config).unwrap();
        assert_eq!(used, old_bytes.len());
        assert_envelope(&old, &read_new);
        let (read_old, used): (OldPositional, _) = bincode::serde::decode_from_slice(&new_bytes, config).unwrap();
        assert_eq!(used, new_bytes.len());
        assert_envelope(&read_old, &new);
    }
}

#[cfg(feature = "persistence_v3")]
#[test]
fn local_postcard_prefix_slot_suffix_is_equal_bidirectional_and_fully_consumed() {
    for payload in [None, Some(old_payload(true)), Some(old_payload(false))] {
        let (old, new) = positional_case(payload);
        let old_bytes = postcard::to_allocvec(&old).unwrap();
        let new_bytes = postcard::to_allocvec(&new).unwrap();
        assert_eq!(old_bytes, new_bytes);
        let (read_new, remainder): (NewPositional, _) = postcard::take_from_bytes(&old_bytes).unwrap();
        assert!(remainder.is_empty());
        assert_envelope(&old, &read_new);
        let (read_old, remainder): (OldPositional, _) = postcard::take_from_bytes(&new_bytes).unwrap();
        assert!(remainder.is_empty());
        assert_envelope(&read_old, &new);
    }
}

#[test]
fn payload_loss_rename_omission_and_reorder_controls_fail_the_same_oracles() {
    use serde::{Deserializer, Serializer};
    struct NoneInstead;
    impl Serialize for NoneInstead {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> { s.serialize_none() }
    }
    struct DiscardOnRead;
    impl<'de> Deserialize<'de> for DiscardOnRead {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let _ = Option::<StdpEngine>::deserialize(d)?;
            Ok(Self)
        }
    }
    impl Serialize for DiscardOnRead {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> { s.serialize_none() }
    }
    let expected = Some(old_payload(false));
    let archive: LegacyStdpArchive = from_cbor(&cbor(&expected));
    assert_payload(&expected, &from_cbor::<Option<StdpEngine>>(&cbor(&archive)));
    assert!(!same_payload(&expected, &from_cbor::<Option<StdpEngine>>(&cbor(&NoneInstead))));
    let discarded: DiscardOnRead = from_cbor(&cbor(&expected));
    assert!(!same_payload(&expected, &from_cbor::<Option<StdpEngine>>(&cbor(&discarded))));
    #[derive(Serialize)]
    struct WrongKey<'a> { legacy_stdp_archive: &'a LegacyStdpArchive }
    let renamed: OldNamed = from_cbor(&cbor(&WrongKey { legacy_stdp_archive: &archive }));
    let dropped: OldNamed = from_cbor(&raw_map(vec![]));
    assert!(!same_payload(&expected, &renamed.stdp_engine));
    assert!(!same_payload(&expected, &dropped.stdp_engine));
    // Swap the adjacent same-type a_plus/a_minus positional fields. Even a
    // successful decode with intact sentinels must fail the typed oracle.
    let (good, _) = positional_case(expected);
    let p = good.stdp_engine.as_ref().unwrap();
    // A tuple encodes exactly the old struct sequence in these codecs, except
    // this mutant deliberately writes a_minus before a_plus.
    let reordered = (p.d_model, p.spike_threshold, p.window_cycles, p.a_minus,
        p.a_plus, p.tau_plus, p.tau_minus, &p.recent_spikes, &p.pending_delta, p.events_processed);
    let bad = (good.prefix, Some(reordered), good.suffix);
    let config = bincode::config::standard();
    let bytes = bincode::serde::encode_to_vec(&bad, config).unwrap();
    assert_ne!(bytes, bincode::serde::encode_to_vec(&good, config).unwrap());
    let (decoded, used): (NewPositional, _) = bincode::serde::decode_from_slice(&bytes, config).unwrap();
    assert_eq!(used, bytes.len());
    assert_eq!(decoded.prefix, good.prefix);
    assert_eq!(decoded.suffix, good.suffix);
    assert!(!same_payload(&good.stdp_engine, &from_cbor::<Option<StdpEngine>>(&cbor(&decoded.archive))));
    #[cfg(feature = "persistence_v3")]
    {
        let bytes = postcard::to_allocvec(&bad).unwrap();
        assert_ne!(bytes, postcard::to_allocvec(&good).unwrap());
        let (decoded, rest): (NewPositional, _) = postcard::take_from_bytes(&bytes).unwrap();
        assert!(rest.is_empty());
        assert_eq!(decoded.prefix, good.prefix);
        assert_eq!(decoded.suffix, good.suffix);
        assert!(!same_payload(&good.stdp_engine, &from_cbor::<Option<StdpEngine>>(&cbor(&decoded.archive))));
    }
}

mod owners {
    use super::*;
    use ndarray::{Array1, Array2};
    use polaris_core::field_action_experience::GoalPosition;
    use polaris_core::field_action_session::{ActionSessionConfig, ActionSessionStatus};
    use polaris_core::field_cognition::FieldCognition;
    use polaris_core::lifecycle::Organism;
    use polaris_core::nca_reasoning::NCAReasoning;
    use polaris_core::organism_field_action::ExperienceGoalRngs;
    use polaris_core::persistence::{PersistedState, PersistedStateRef};

    fn isolated_process() {
        assert!(cfg!(target_os = "linux"));
        assert!(!cfg!(feature = "gpu") && !cfg!(feature = "cuda-kernels") && !cfg!(feature = "tensor_cores"));
        assert!(!cfg!(feature = "audio_organs") && !cfg!(feature = "vision_organs") && !cfg!(feature = "network_smell"));
        assert_eq!(std::env::var("POLARIS_OWNER_FIXTURE").as_deref(), Ok("legacy-state-retirement-v1"));
        assert_eq!(std::env::var("POLARIS_FORWARD_MODEL").as_deref(), Ok("0"));
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(cwd, std::path::PathBuf::from(std::env::var_os("POLARIS_OWNER_FIXTURE_CWD").unwrap()));
        assert!(std::fs::read_dir(&cwd).unwrap().next().is_none());
        for (key, _) in std::env::vars_os() {
            let key = key.to_string_lossy();
            if key.starts_with("POLARIS_") {
                assert!(matches!(key.as_ref(), "POLARIS_OWNER_FIXTURE" | "POLARIS_OWNER_FIXTURE_CWD" | "POLARIS_FORWARD_MODEL"));
            }
        }
    }

    fn assert_cwd_still_empty() {
        assert!(std::fs::read_dir(std::env::current_dir().unwrap()).unwrap().next().is_none());
    }

    fn live_owner() -> Organism {
        let fresh = Organism::new(16, 4, 1000.0, 1500.0);
        assert!(archived_payload(&fresh).is_none());
        // Test-only synthetic historical input precedes explicit creation of
        // this fixture's field/session. No production migration helper exists.
        let mut org: Organism = from_cbor(&legacy_cbor(&fresh));
        let mut n = NCAReasoning::new(4, 4, 32, 0.5);
        n.perception_w = Array2::zeros((96, 96));
        n.update_w = Array2::zeros((96, 32));
        n.firing_rate = 1.0;
        n.gpu_disabled = true;
        org.field_heart = Some(FieldCognition::from_parts(n, 1, 0.0, Default::default()));
        org.cycle = 37;
        org.total_eurekas = 11;
        org.stdp_w_baseline = 0.625;
        let mut bump = polaris_core::bump_attractor::BumpAttractor::new(16, 2);
        bump.activity = vec![0.25, 0.75];
        bump.content[0][2] = -0.5;
        bump.content[1][7] = 0.875;
        org.bump_attractor = Some(bump);
        org.cell.w_input = Array2::from_shape_fn((16, 16), |(i, j)| (i * 16 + j) as f32 / 1024.0);
        org.cell.w_recurrent = Array2::from_shape_fn((16, 16), |(i, j)| -((i * 16 + j + 1) as f32) / 2048.0);
        org.cell.dir_mix = (0..4).map(|k| Array2::from_elem((16, 16), (k + 1) as f32 / 8.0)).collect();
        org.cell.h = Array1::from_iter((0..16).map(|i| (i + 1) as f32 / 32.0));
        org.start_experience_goal_sandbox(ActionSessionConfig::default()).unwrap();
        let mut rngs = ExperienceGoalRngs::from_seed(0x6172_6368_6976_6501);
        org.step_experience_goal_sandbox(GoalPosition::new(0).unwrap(), &mut rngs).unwrap();
        assert_eq!(org.field_action_status(), Some(ActionSessionStatus::Idle));
        assert_eq!(org.field_action_experience_memory().unwrap().len(), 1);
        assert_payload(&Some(old_payload(false)), &archived_payload(&org));
        org
    }

    fn archived_payload(org: &Organism) -> Option<StdpEngine> {
        from_cbor::<OldNamed>(&cbor(org)).stdp_engine
    }

    fn legacy_json(org: &Organism) -> Vec<u8> {
        let mut value = serde_json::to_value(org).unwrap();
        let map = value.as_object_mut().unwrap();
        assert!(map.remove("stdp_engine").is_some());
        map.insert("stdp_engine".into(), serde_json::to_value(old_payload(false)).unwrap());
        // The former skipped cache must remain ignored, never action authority.
        map.insert("previous_input".into(), serde_json::json!([99.0, -99.0]));
        serde_json::to_vec(&value).unwrap()
    }

    fn legacy_cbor(org: &Organism) -> Vec<u8> {
        use ciborium::value::Value;
        let mut value: Value = from_cbor(&cbor(org));
        if let Value::Map(entries) = &mut value {
            let entry = entries.iter_mut().find(|(key, _)| matches!(key, Value::Text(s) if s == "stdp_engine")).unwrap();
            entry.1 = from_cbor(&cbor(&old_payload(false)));
        } else { unreachable!() }
        cbor(&value)
    }

    /// Persisted subset promised across restore. Skipped runtime fields and
    /// execution authority intentionally do not participate in this comparison.
    fn retained_data(org: &Organism) -> Vec<u8> {
        cbor(&(
            &org.cell, &org.field_heart, &org.bump_attractor,
            org.stdp_w_baseline.to_bits(), org.cycle, org.total_eurekas,
            org.field_action_experience_memory(), org.field_action_position(),
            org.field_action_head(polaris_core::field_action_session::Action::A).map(|h| h.as_slice()),
            org.field_action_head(polaris_core::field_action_session::Action::B).map(|h| h.as_slice()),
        ))
    }

    /// Complete declared computational subset for this rejection: persisted
    /// owner graph, all NCA skipped state/config, field forward telemetry, cell
    /// transient tagger/cache, substrate telemetry, and session status/counters.
    /// Compare only on the same already-restored/cloned owner around rejection.
    fn computational_state(org: &Organism) -> Vec<u8> {
        let field = org.field_heart.as_ref().unwrap();
        let n = &field.nca;
        assert!(n.compose.is_none() && n.frozen_fire_rolls.is_none() && n.gpu_seeds.is_none());
        cbor(&(
            org,
            &field.forward_model,
            (
                n.grid.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                n.perception_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                n.update_w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                n.gpu_disabled, n.gpu_steps_taken, n.cpu_steps_taken,
                n.last_settle_residual.to_bits(), n.last_settle_residual_rms.to_bits(),
                (n.last_stabilizer_report.nonfinite_input_values,
                 n.last_stabilizer_report.stable_fallback_channels,
                 n.last_stabilizer_report.nonfinite_output_values,
                 n.last_stabilizer_report.invalid_norm_target),
                n.percept_kernels.dim(),
                n.percept_kernels.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                n.percept_scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ),
            &org.cell.tagger,
            org.cell.myelin_sum_cache.get().map(f32::to_bits),
            &org.substrate_sensor,
            format!("{:?}", org.field_action_status()),
            format!("{:?}", org.field_action_counters()),
        ))
    }

    fn assert_restored(original: &Organism, restored: &mut Organism) {
        assert_payload(&Some(old_payload(false)), &archived_payload(restored));
        assert!(retained_data(original) == retained_data(restored),
            "restore changed the complete declared retained-data subset");
        assert_eq!(original.field_action_counters(), restored.field_action_counters());
        assert_eq!(restored.field_action_status(), Some(ActionSessionStatus::Unbound));
        let mut rngs = ExperienceGoalRngs::from_seed(0x7265_6a65_6374);
        let before = computational_state(restored);
        let before_rngs = rngs.clone();
        assert!(restored.step_experience_goal_sandbox(GoalPosition::new(0).unwrap(), &mut rngs).is_err());
        assert!(before == computational_state(restored),
            "rejected action changed the complete declared computational subset");
        assert_eq!(before_rngs.field_state(), rngs.field_state());
        assert_eq!(before_rngs.policy_state(), rngs.policy_state());
        assert_eq!(restored.field_action_status(), Some(ActionSessionStatus::Unbound));
    }

    fn persisted(org: Organism) -> PersistedState {
        PersistedState { organism: org, placenta_fed_count: 23, placenta_assimilated: 17, placenta_rejected: 6 }
    }

    fn assert_persisted(original: &Organism, state: &mut PersistedState) {
        assert_eq!((state.placenta_fed_count, state.placenta_assimilated, state.placenta_rejected), (23, 17, 6));
        assert_restored(original, &mut state.organism);
    }

    #[test]
    #[ignore = "requires separately admitted CPU binary, fresh empty Linux cwd and sanitized environment"]
    fn actual_organism_owned_borrowed_and_v2_restore_preserve_archive_and_reject_action() {
        isolated_process();
        let original = live_owner();
        assert_restored(&original, &mut original.clone());
        let mut json_owner: Organism = serde_json::from_slice(&legacy_json(&original)).unwrap();
        assert_restored(&original, &mut json_owner);
        let mut cbor_owner: Organism = from_cbor(&legacy_cbor(&original));
        assert_restored(&original, &mut cbor_owner);
        assert_restored(&original, &mut cbor_owner.clone());
        let state = persisted(cbor_owner);
        let mut owned_json: PersistedState = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        assert_persisted(&original, &mut owned_json);
        let mut owned_cbor: PersistedState = from_cbor(&cbor(&state));
        assert_persisted(&original, &mut owned_cbor);
        let borrowed = PersistedStateRef {
            organism: &state.organism, placenta_fed_count: state.placenta_fed_count,
            placenta_assimilated: state.placenta_assimilated, placenta_rejected: state.placenta_rejected,
        };
        let mut output = Vec::new();
        serde_json::to_writer(&mut output, &borrowed).unwrap();
        assert!(output == serde_json::to_vec(&state).unwrap(),
            "borrowed and owned persistence emitted different full JSON bytes");
        let mut borrowed_json: PersistedState = serde_json::from_slice(&output).unwrap();
        assert_persisted(&original, &mut borrowed_json);
        let mut borrowed_cbor: PersistedState = from_cbor(&cbor(&borrowed));
        assert_persisted(&original, &mut borrowed_cbor);
        let bytes = polaris_core::persistence_v2::encode_state(&state).unwrap();
        assert_eq!(&bytes[8..12], &1_u32.to_le_bytes());
        assert_eq!(&bytes[12..16], &2_u32.to_le_bytes());
        let (mut decoded, schema) = polaris_core::persistence_v2::decode_state(&bytes).unwrap();
        assert_eq!(schema, 1);
        assert_persisted(&original, &mut decoded);
        // Owner-level omission/rename controls use the same extraction oracle,
        // not just the small DTO. Retained learning data still decode normally.
        let valid = serde_json::to_value(&state.organism).unwrap();
        for rename in [false, true] {
            let mut mutant = valid.clone();
            let map = mutant.as_object_mut().unwrap();
            let removed = map.remove("stdp_engine").unwrap();
            assert!(!removed.is_null());
            if rename { map.insert("wrong_legacy_key".into(), removed); }
            let decoded: Organism = serde_json::from_value(mutant).unwrap();
            assert!(!same_payload(&Some(old_payload(false)), &archived_payload(&decoded)));
            assert!(retained_data(&original) == retained_data(&decoded),
                "archive negative control unexpectedly changed other retained data");
        }
        assert_cwd_still_empty();
    }

    #[cfg(feature = "persistence_v3")]
    #[test]
    #[ignore = "requires separately admitted CPU persistence_v3 binary, fresh empty Linux cwd and sanitized environment"]
    fn actual_v3_raw_stub_encode_decode_reconstruct_preserves_archive_and_rejects_action() {
        use polaris_core::persistence_v3::{
            CompressedTensor2, LifecycleMetadata, PersistedStateV3, TTCompressedWeights,
            encode_v3, decode_v3, reconstruct_state_from_v3,
        };
        isolated_process();
        let original = live_owner();
        let owner: Organism = from_cbor(&legacy_cbor(&original));
        let raw = |a: &Array2<f32>| CompressedTensor2::Raw {
            d_rows: a.nrows() as u32, d_cols: a.ncols() as u32, data: a.iter().copied().collect(),
        };
        let weights = TTCompressedWeights {
            w_input: Some(raw(&owner.cell.w_input)),
            w_recurrent: Some(raw(&owner.cell.w_recurrent)),
            dir_mix: owner.cell.dir_mix.iter().map(raw).collect(),
        };
        let mut stub = persisted(owner);
        assert_eq!((stub.organism.cell.d_model, stub.organism.cell.n_dir), (16, 4));
        assert_eq!(weights.dir_mix.len(), 4);
        stub.organism.cell.w_input = Array2::zeros((1, 1));
        stub.organism.cell.w_recurrent = Array2::zeros((1, 1));
        stub.organism.cell.dir_mix.clear();
        let v3 = PersistedStateV3 {
            schema_version: 1, weights_tt: weights,
            lifecycle_metadata: LifecycleMetadata { state_stub: stub, d_model: 16, n_dir: 4 },
        };
        let bytes = encode_v3(&v3, 0, false).unwrap();
        let (decoded, header) = decode_v3(&bytes).unwrap();
        assert_eq!((header.schema_version, header.format_version, header.tt_rank, header.flags), (1, 2, 0, 0));
        assert_eq!(decoded.schema_version, 1);
        assert_payload(&Some(old_payload(false)), &archived_payload(&decoded.lifecycle_metadata.state_stub.organism));
        let mut state = reconstruct_state_from_v3(&decoded).unwrap();
        assert_persisted(&original, &mut state);
        assert_eq!(state.organism.cell.w_input.dim(), (16, 16));
        assert_eq!(state.organism.cell.w_recurrent.dim(), (16, 16));
        assert_eq!(state.organism.cell.dir_mix.len(), 4);
        assert_cwd_still_empty();
    }
}
