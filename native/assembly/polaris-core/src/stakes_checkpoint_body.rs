//! SCONT1 body data codec. Private data decode grants no live rights by itself.
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use crate::restart_wire as wire;

fn check(value: bool, reason: &str) -> Result<(), String> {
    if value { Ok(()) } else { Err(reason.into()) }
}
fn digest(bytes: &[u8]) -> [u8; 32] { Sha256::digest(bytes).into() }
fn value<T: Serialize>(x: &T) -> Result<serde_json::Value, String> {
    serde_json::to_value(x).map_err(|e| e.to_string())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeEntropy {
    key: [u8; 32], stream: u64, position: [u64; 2],
}
impl NativeEntropy {
    fn capture(rng: &ChaCha12Rng) -> Self {
        let p = rng.get_word_pos();
        Self { key: rng.get_seed(), stream: rng.get_stream(), position: [p as u64, (p >> 64) as u64] }
    }
    fn restore(&self) -> Result<ChaCha12Rng, String> {
        check(self.stream == 0 && self.position[1] < 16, "native RNG stream/position")?;
        let mut rng = ChaCha12Rng::from_seed(self.key);
        rng.set_stream(self.stream);
        rng.set_word_pos(u128::from(self.position[0]) | (u128::from(self.position[1]) << 64));
        check(value(&Self::capture(&rng))? == value(self)?, "native RNG restore readback")?;
        Ok(rng)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyImage {
    schema: String, stakes_profile: bool,
    #[serde(with = "wire::bytes")]
    owner_bytes: Vec<u8>,
    owner_sha256: [u8; 32],
    runtime: crate::lifecycle::restart::RuntimeSidecar,
    tags: crate::synaptic_tagging::TaggerSnapshot,
    sensor: crate::substrate_sensor::SensorSnapshot,
    field: crate::field_cognition::restart::FieldRuntimeV1,
    native_rng: NativeEntropy,
    data: super::checkpoint_data::DataImage,
}

fn sensor_link(owner: &Organism) -> Result<(), String> {
    let context = crate::lifecycle::field_cost_context(owner.cell.d_model, owner.field_heart.as_ref(), 1);
    check(owner.substrate_sensor.total_cycles == owner.cycle as u64, "sensor cycle")?;
    match owner.substrate_sensor.completed_receipts().back() {
        Some(r) if r.cycle == owner.cycle as u64 && r.exit_context == context => Ok(()),
        None if owner.cycle == 0 => Ok(()),
        _ => Err("sensor quiescent boundary".into()),
    }
}

pub(super) fn admission(o: &Organism) -> Result<(), String> {
    check(!cfg!(any(feature = "gpu", feature = "cuda-kernels")), "CPU profile required")?;
    check(!std::env::vars_os().any(|(k, _)| k.to_string_lossy().starts_with("POLARIS_")), "POLARIS selectors refused")?;
    check(o.metabolism.life1_stakes_profile && o.stakes_native_rng.is_some()
        && o.stakes_cycle_guard.is_owned_ready(), "stakes/native entropy ready profile required")?;
    // An external architect directive is not an owned structural action. This
    // restart profile cannot close the RNG/runtime paths activated by it.
    check(!o.force_hap_once && o.forced_d_model_target.is_none() && !o.force_rtl_test,
        "external architect directives require a separate execution profile")?;
    check(o.cycle == o.metabolism.cycle, "owner/metabolism clocks")?;
    check(o.probabilistic_state.is_none() && o.world_surface.is_none() && !o.drive_reward_coupling,
        "unsupported probabilistic/world/cost reward path")?;
    check(o.active_inference.as_ref().map_or(true, |a| a.resource_factor.is_none()), "resource owner profile refused")?;
    check(!o.field_action_session.as_ref().is_some_and(|s| s.is_bound())
        && !o.field_heart.as_ref().is_some_and(|f| f.action_owner().is_bound()), "active action authority refused")?;
    sensor_link(o)
}

fn capture(session:&StakesLifeSession<'_>)->Result<BodyImage,String>{capture_lfp_cues(session,None)}
fn capture_lfp_cues(session: &StakesLifeSession<'_>, expected:Option<u64>) -> Result<BodyImage, String> {
    let o = &*session.owner;
    check(!session.poisoned, "in-flight/poisoned session capture refused")?;
    admission(o)?;
    check(session.cycle == o.cycle && session.dead == !o.is_alive(), "session/owner boundary")?;
    // Inspect the original owner before making any inert serialization copy.
    let runtime = crate::lifecycle::restart::export(o)?;
    let tags = o.cell.tagger.export_snapshot(o.cell.d_model, o.cycle)?;
    let sensor = o.substrate_sensor.export_snapshot()?;
    let field = crate::field_cognition::restart::FieldRuntimeV1::export(o.field_heart.as_ref().ok_or("field absent")?)?;
    let data = super::checkpoint_data::DataImage::capture_lfp_cues(&session.world, &session.controller, session.cycle, session.dead,expected)?;
    let native_rng = NativeEntropy::capture(o.stakes_native_rng.as_ref().ok_or("native RNG absent")?);
    let owner_bytes = crate::persistence_v2::encode_state_bounded(&crate::persistence::PersistedState {
        organism: o.clone(), placenta_fed_count: 0, placenta_assimilated: 0, placenta_rejected: 0,
    }, wire::MAX_BYTES)?;
    Ok(BodyImage { schema: "scont1-body-data-probe-v1-NO-AUTHORITY".into(), stakes_profile: true,
        owner_sha256: digest(&owner_bytes), owner_bytes, runtime, tags, sensor, field, native_rng, data })
}

fn decode_data(bytes:&[u8])->Result<(BodyImage,Organism),String>{decode_data_lfp_cues(bytes,None)}
fn decode_data_lfp_cues(bytes: &[u8],expected:Option<u64>) -> Result<(BodyImage, Organism), String> {
    wire::bounded_cbor(bytes)?;
    let e: BodyImage = ciborium::from_reader(bytes).map_err(|e| e.to_string())?;
    check(e.schema == "scont1-body-data-probe-v1-NO-AUTHORITY" && e.stakes_profile, "stakes body schema/profile")?;
    check(digest(&e.owner_bytes) == e.owner_sha256 && e.owner_bytes.len() >= 24
        && &e.owner_bytes[..8] == b"POLARSv2"
        && u32::from_le_bytes(e.owner_bytes[12..16].try_into().unwrap()) == 2, "owner payload identity")?;
    wire::bounded_cbor(&e.owner_bytes[24..])?;
    let (state, _) = crate::persistence_v2::decode_state(&e.owner_bytes)?;
    check(state.placenta_fed_count == 0 && state.placenta_assimilated == 0 && state.placenta_rejected == 0, "placenta counters")?;
    let mut o = state.organism;
    check(!o.metabolism.life1_stakes_profile && o.stakes_native_rng.is_none(), "unexpected legacy runtime profile")?;
    let (_, _, cycle, dead) = e.data.restore_data_lfp_cues(expected)?;
    check(cycle == o.cycle && cycle == o.metabolism.cycle && dead == !o.is_alive(), "restored session boundary")?;
    crate::lifecycle::restart::validate(&e.runtime, &o)?;
    e.field.validate_for(o.field_heart.as_ref().ok_or("decoded field absent")?)?;
    let tags = crate::synaptic_tagging::SynapticTagger::restore_snapshot(
        ciborium::from_reader(crate::bounded_cbor::encode_raw(&e.tags, wire::MAX_BYTES).map_err(|e| e.to_string())?.as_slice()).map_err(|e| e.to_string())?,
        o.cell.d_model, o.cycle)?;
    let sensor = crate::substrate_sensor::SubstrateSensor::restore_snapshot(
        ciborium::from_reader(crate::bounded_cbor::encode_raw(&e.sensor, wire::MAX_BYTES).map_err(|e| e.to_string())?.as_slice()).map_err(|e| e.to_string())?)?;
    let native_rng = e.native_rng.restore()?;
    crate::lifecycle::restart::restore(&e.runtime, &mut o)?;
    o.cell.tagger = tags; o.substrate_sensor = sensor;
    e.field.restore_into(o.field_heart.as_mut().ok_or("decoded field absent")?)?;
    o.metabolism.life1_stakes_profile = true;
    o.stakes_native_rng = Some(native_rng);
    o.stakes_cycle_guard = super::cycle_guard::CycleGuard::ready();
    admission(&o)?;
    Ok((e, o))
}

// Only the sibling live wrapper may combine these inert parts with an admitted
// canonical Lease. These functions are not exported from stakes_life.
pub(super) fn restore_parts(bytes: &[u8]) -> Result<(Organism, World, Controller, usize, bool), String> {
    let (e, o) = decode_data(bytes)?;
    let (world, controller, cycle, dead) = e.data.restore_data()?;
    Ok((o, world, controller, cycle, dead))
}
pub(super) fn encode_session(session: &StakesLifeSession<'_>) -> Result<Vec<u8>, String> {
    crate::bounded_cbor::encode_raw(&capture(session)?, wire::MAX_BYTES).map_err(|e| e.to_string())
}

/// Explicit data-codec contract; the caller derives the exact count from its admitted Image.
/// This returns inert parts and grants no authority. Default restore/encode stay strict.
#[cfg(feature = "native-resident-compute-v1")]
pub(super) fn restore_parts_lfp_cues(bytes:&[u8],expected:u64)->Result<(Organism,World,Controller,usize,bool),String>{
    let(e,o)=decode_data_lfp_cues(bytes,Some(expected))?;
    let(world,controller,cycle,dead)=e.data.restore_data_lfp_cues(Some(expected))?;
    Ok((o,world,controller,cycle,dead))
}
#[cfg(feature = "native-resident-compute-v1")]
pub(super) fn encode_session_lfp_cues(session:&StakesLifeSession<'_>,expected:u64)->Result<Vec<u8>,String>{
    crate::bounded_cbor::encode_raw(&capture_lfp_cues(session,Some(expected))?,wire::MAX_BYTES).map_err(|e|e.to_string())
}

pub(super) fn probe(session: &StakesLifeSession<'_>) -> Result<(Vec<u8>, serde_json::Value), String> {
    let e = capture(session)?;
    let bytes = crate::bounded_cbor::encode_raw(&e, wire::MAX_BYTES).map_err(|e| e.to_string())?;
    let (decoded, restored) = decode_data(&bytes)?;
    let original = &*session.owner;
    check(value(original)? == value(&restored)?, "serialized owner data changed")?;
    check(value(&crate::lifecycle::restart::export(&restored)?)? == value(&e.runtime)?, "runtime changed")?;
    check(value(&restored.cell.tagger.export_snapshot(restored.cell.d_model, restored.cycle)?)? == value(&e.tags)?, "tags changed")?;
    check(value(&restored.substrate_sensor.export_snapshot()?)? == value(&e.sensor)?, "sensor changed")?;
    check(value(&crate::field_cognition::restart::FieldRuntimeV1::export(restored.field_heart.as_ref().ok_or("field")?)?)? == value(&e.field)?, "field runtime changed")?;
    check(value(&NativeEntropy::capture(restored.stakes_native_rng.as_ref().ok_or("RNG")?))? == value(&e.native_rng)?, "native entropy changed")?;
    check(value(&decoded.data)? == value(&e.data)?, "world/controller data changed")?;
    // Neither copy can be returned as an executing owner by this API.
    let words = e.native_rng.position;
    let legacy_profile_was_omitted = {
        let (state, _) = crate::persistence_v2::decode_state(&e.owner_bytes)?;
        !state.organism.metabolism.life1_stakes_profile && state.organism.stakes_native_rng.is_none()
    };
    let mut wrong = capture(session)?; wrong.stakes_profile = false;
    let rejected_profile = decode_data(&crate::bounded_cbor::encode_raw(&wrong, wire::MAX_BYTES).map_err(|e| e.to_string())?).is_err();
    check(rejected_profile, "missing stakes semantics accepted")?;
    let mut wrong = capture(session)?; wrong.native_rng.position[1] = 16;
    let rejected_rng = decode_data(&crate::bounded_cbor::encode_raw(&wrong, wire::MAX_BYTES).map_err(|e| e.to_string())?).is_err();
    check(rejected_rng, "bad native RNG accepted")?;
    let report = serde_json::json!({"status":"BODY_DATA_ROUNDTRIP_VERIFIED", "cycle":session.cycle,
        "native_rng_words":words,"owner_bytes":e.owner_bytes.len(),"envelope_bytes":bytes.len(),
        "legacy_profile_was_omitted":legacy_profile_was_omitted,"profile_corruption_rejected":rejected_profile,
        "rng_corruption_rejected":rejected_rng,"native_calls_during_probe":0,
        "live_resume":false,"full_future_trajectory_equivalence":false});
    Ok((bytes, report))
}

#[cfg(test)]
#[test]
fn restart_component_contracts() -> Result<(), String> {
    wire::fixtures()?;
    crate::substrate_sensor::restart_fixtures()?;
    crate::synaptic_tagging::restart_fixtures()?;
    crate::field_cognition::restart::fixtures()?;
    crate::lifecycle::restart::fixtures()?;
    Ok(())
}
