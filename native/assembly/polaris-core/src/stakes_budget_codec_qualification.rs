//! Inert controlling-Image fixtures, never installed into a Lease or a live State.
use super::*;
#[path="stakes_budget_legacy_codec.rs"] mod legacy;
const FIXTURES:&str="/nonexistent/polaris-fixtures/20261030/nbudget_codec001/fixtures";
fn validate_pair(ctx:&Ctx,original:&[u8],candidate:&[u8])->Result<Value,String>{
 let old=Image::decode(ctx,original)?;let new=Image::decode(ctx,candidate)?;
 require(old.budget_policy.is_none(),"fixture parent already activated")?;
 let expected=action_budget_transition::Change::new(old.cycle,old.body_sha256,old.history_sha256)?;
 require(new.budget_policy.as_ref()==Some(&expected),"fixture policy mismatch")?;
 let base=serde_json::to_value(&old).map_err(|e|e.to_string())?;
 let mut changed=serde_json::to_value(&new).map_err(|e|e.to_string())?;
 changed.as_object_mut().ok_or("Image map")?.remove("budget_policy");
 require(base==changed,"fixture changed non-policy fields")?;
 require(new.encode()?==candidate&&old.encode()?==original,"Image CBOR roundtrip differs")?;
 old.verify_history(ctx)?;new.verify_history(ctx)?;
 require(legacy::roundtrip(original)?==original,"historical codec changed old Image bytes")?;
 let old_error=legacy::roundtrip(candidate).err().ok_or("historical codec accepted unknown budget field")?;
 require(old_error.contains("unknown field")&&old_error.contains("budget_policy"),"unrelated legacy rejection")?;
 let mut errors=Vec::new();
 for kind in ["version","future_cycle","zero_cycle","body","history"] {
  let mut bad=Image::decode(ctx,candidate)?;
  let c=bad.budget_policy.as_mut().ok_or("missing fixture policy")?;
  match kind {
   "version"=>c.version=2,"future_cycle"=>c.activated_after=old.cycle+1,
   "zero_cycle"=>c.activated_after=0,"body"=>c.previous_body[0]^=1,
   "history"=>c.previous_history[0]^=1,_=>unreachable!(),
  }
  let bytes=bad.encode()?;
  let reason=if matches!(kind,"body"|"history"){
   Image::decode(ctx,&bytes)?.verify_history(ctx).err().ok_or("corrupt policy boundary accepted")?
  }else{Image::decode(ctx,&bytes).err().ok_or("invalid policy accepted")?};
  let expected=if matches!(kind,"body"|"history"){ "action budget boundary differs from history" }else{ "action budget version/boundary/profile" };
  require(reason==expected,"unrelated fixture refusal")?;
  errors.push(json!({"case":kind,"reason":reason}));
 }
 let mut unknown:ciborium::value::Value=ciborium::from_reader(candidate).map_err(|e|e.to_string())?;
 match &mut unknown {
  ciborium::value::Value::Map(m)=>m.push((ciborium::value::Value::Text("unexpected_fixture_field".into()),ciborium::value::Value::Bool(true))),
  _=>return Err("Image is not a CBOR map".into()),
 }
 let bytes=crate::bounded_cbor::encode_raw(&unknown,MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())?;
 let reason=Image::decode(ctx,&bytes).err().ok_or("unknown Image field accepted")?;
 require(reason.contains("unknown field")&&reason.contains("unexpected_fixture_field"),"unrelated unknown-field refusal")?;
 errors.push(json!({"case":"unknown_cbor_field","reason":reason}));
 Ok(json!({"legacy_image_sha256":hex(&digest(original)),"legacy_image_bytes":original.len(),
  "fixture_image_sha256":hex(&digest(candidate)),"fixture_image_bytes":candidate.len(),
  "all_other_fields_equal":true,"exact_cbor_roundtrip":true,"historical_struct_refusal":old_error,
  "full_old_executable_new_image":"NOT_TESTED","negative_cases":errors,
  "body_sha256":hex(&old.body_sha256),"history_sha256":hex(&old.history_sha256),
  "generation":old.generation,"cycle":old.cycle,"status":"INERT_IMAGE_CODEC_PASS"}))
}
pub(super) fn run(ctx:&Ctx,image:&Image,export:bool)->Result<Value,String>{
 require(ctx.kind=="pilot"&&image.cycle==357&&image.budget_policy.is_none(),"fixed diagnostic parent required")?;
 let original=image.encode()?;
 let dir=Path::new(FIXTURES);let old_path=dir.join("legacy_image.cbor");let new_path=dir.join("budget_image_fixture.cbor");
 let candidate=if export {
  // Deliberately synthetic metadata on inert serialized data, NOT a legal activation.
  // There is no entered_image(), State construction, begin_invocation or commit here.
  let mut data=Image::decode(ctx,&original)?;
  data.budget_policy=Some(action_budget_transition::Change::new(image.cycle,image.body_sha256,image.history_sha256)?);
  let bytes=data.encode()?;validate_pair(ctx,&original,&bytes)?;
  require(!old_path.exists()&&!new_path.exists(),"fixture output already exists")?;
  write_new(&old_path,&original)?;write_new(&new_path,&bytes)?;bytes
 }else{
  require(read(&old_path,MAX_PAYLOAD_BYTES)?==original,"saved legacy fixture differs from current parent")?;
  read(&new_path,MAX_PAYLOAD_BYTES)?
 };
 let codec=validate_pair(ctx,&original,&candidate)?;
 let mut plans=Vec::new();
 for cycle in [67usize,68,357] {
  let bytes=read(&ctx.event_path(cycle),1024*1024)?;
  let event:Value=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;
  let n:NicheImage=serde_json::from_value(event["niche_after"].clone()).map_err(|e|e.to_string())?;
  n.validate(ctx.identity(),event["epoch"].as_u64().ok_or("event epoch")?,cycle,n.a_reserve())?;
  plans.push(json!({"cycle":cycle,"event_sha256":hex(&digest(&bytes)),"plan":n.qualify_budget_plan()?}));
 }
 require(image.encode()?==original,"qualification mutated canonical Image")?;
 Ok(json!({"status":"NBUDGET_DATA_QUALIFICATION_PASS","mode":if export{"export"}else{"reload"},
  "codec":codec,"plans":plans,"native_calls":0,"new_births":0,"owner_commits":0,
  "source_image_unchanged":true,"installed_into_owner":false,
  "activation_recovery":"NOT_TESTED","scope":"synthetic controlling-Image data; three historical B data probes per process; no effect dispatch"}))
}
