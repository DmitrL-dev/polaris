//! Qualification observations and one explicit after-effect interruption.
//! No new authority, alternate world, implicit initialization or dirty recovery.
use super::*;
use ciborium::value::Value as Cbor;

fn logical(value:&Cbor)->Result<[u8;32],String>{
    let mut h=Sha256::new();h.update(b"NREST-LOGICAL-CBOR-DIGEST-v1\0");
    match value {
        Cbor::Null=>h.update([0]),
        Cbor::Bool(b)=>h.update([1,u8::from(*b)]),
        Cbor::Integer(i)=>{h.update([2]);h.update(i128::from(*i).to_le_bytes());},
        Cbor::Float(f)=>{h.update([3]);h.update(f.to_bits().to_le_bytes());},
        Cbor::Bytes(b)=>{h.update([4]);h.update((b.len() as u64).to_le_bytes());h.update(b);},
        Cbor::Text(t)=>{h.update([5]);h.update((t.len() as u64).to_le_bytes());h.update(t.as_bytes());},
        Cbor::Array(a)=>{
            h.update([6]);h.update((a.len() as u64).to_le_bytes());
            for item in a {h.update(logical(item)?);}
        },
        Cbor::Map(m)=>{
            // Map allocation/iteration order is not organism state. Array order,
            // scalar type, IEEE sign and all values remain bound to the digest.
            let mut pairs=m.iter().map(|(k,v)|Ok((logical(k)?,logical(v)?)))
                .collect::<Result<Vec<_>,String>>()?;
            pairs.sort_unstable();
            h.update([7]);h.update((pairs.len() as u64).to_le_bytes());
            for (k,v) in pairs {h.update(k);h.update(v);}
        },
        Cbor::Tag(tag,inner)=>{h.update([8]);h.update(tag.to_le_bytes());h.update(logical(inner)?);},
        _=>return Err("unsupported CBOR observation type".into()),
    }
    Ok(h.finalize().into())
}
fn hex(bytes:[u8;32])->String {bytes.iter().map(|b|format!("{b:02x}")).collect()}
fn part<T:Serialize>(value:&T)->Result<String,String>{
    Ok(hex(logical(&Cbor::serialized(value).map_err(fail)?)?))
}

/// All fields admitted by the existing owner codec, separately keyed to make
/// any roundtrip mismatch locatable. Skipped supported runtime is separately
/// covered by the four sidecars. Process randomness/authority is not hashed as
/// a promise of same execution rights or a bitwise native future trajectory.
pub fn boundary(owner:&FencedOwner<'_>)->Result<Value,String>{
    owner.live()?;
    let history=owner.inner.restart_history_data().map_err(fail)?;
    let records=records::Records::capture(&owner.inner)?;
    validation::validate_records(&records,&history,owner.inner.session.owner)?;
    observe_profile(&owner.inner,&history,&records,&owner.restart_profile)
}
#[cfg(test)]
pub(super) fn observe(inner:&NativePaidOwner<'_>,history:&HistoryBoundary,
    records:&records::Records)->Result<Value,String> {
    observe_profile(inner,history,records,&RestartProfile::Ordinary)
}
pub(super) fn observe_profile(inner:&NativePaidOwner<'_>,history:&HistoryBoundary,
    records:&records::Records,restart_profile:&RestartProfile)->Result<Value,String> {
    let org=&*inner.session.owner;
    let head_observation=match restart_profile {
        RestartProfile::Ordinary if org.field_decoder.is_some()=>return Err("ordinary observation refuses used head".into()),
        RestartProfile::Ordinary=>Value::Null,
        RestartProfile::UsedHead(expected)=>{
            let sidecar=HeadSidecar::capture(org,expected,[0;32]).map_err(fail)?;
            sidecar.witness(org,expected,[0;32]).map_err(fail)?
        },
    };
    // The existing AIF serializer intentionally rejects a live resource factor.
    // Observe the same private codec projection as encode; factor/prior data
    // remain covered by the mandatory history digest and explicit active flags.
    let runtime=match restart_profile {RestartProfile::Ordinary=>crate::lifecycle::restart::export(org)?,
        RestartProfile::UsedHead(expected)=>crate::lifecycle::restart::export_used_head(org,expected)?};
    let mut codec_copy=org.clone();
    codec_copy.field_decoder=None;
    if codec_copy.active_inference.as_mut().ok_or("missing AIF in observation")?
        .resource_factor.take().is_none() {return Err("missing factor in observation".into());}
    let serialized=Cbor::serialized(&codec_copy).map_err(fail)?;
    // Runtime admission above inspected the original; this is serialization only.
    let Cbor::Map(fields)=&serialized else {return Err("owner observation is not a named map".into());};
    let mut field_hashes=serde_json::Map::new();
    for (key,value) in fields {
        let Cbor::Text(name)=key else {return Err("owner field name is not text".into());};
        if field_hashes.insert(name.clone(),json!(hex(logical(value)?))).is_some() {
            return Err("duplicate owner field in observation".into());
        }
    }
    let owner_hash=hex(logical(&serialized)?);
    drop(serialized);
    let tags=org.cell.tagger.export_snapshot(org.cell.d_model,org.cycle)?;
    sensor_link(&org.substrate_sensor,org)?;
    let sensor=org.substrate_sensor.export_snapshot()?;
    let field=crate::field_cognition::restart::FieldRuntimeV1::export(
        org.field_heart.as_ref().ok_or("field absent during observation")?)?;
    let value=json!({"digest_schema":"NREST-LOGICAL-CBOR-DIGEST-v1",
        "owner":owner_hash,"owner_fields":field_hashes,

        "runtime":part(&runtime)?,"tags":part(&tags)?,"sensor":part(&sensor)?,
        "field":part(&field)?,"history":part(&history)?,"records":part(&records)?,
        "factor_active":org.active_inference.as_ref().and_then(|a|a.resource_factor.as_ref())
            .is_some_and(|f|f.active()),"frozen_prior_active":inner.session.initial_factor.active(),
        "scope":"codec logical values and supported sidecars; excludes process RNG/addresses/authority"});
    let value=if head_observation.is_null(){value}else{let mut v=value;v["used_head"]=head_observation;v};
    #[cfg(feature="native-settlement-qualification-v1")]
    let value={
        // An explicitly named diagnostic projection, alongside the original
        // records digest; it never mutates the real owner or grants settlement.
        let encoded=cbor(records)?;
        let mut projected:records::Records=ciborium::from_reader(encoded.as_slice()).map_err(fail)?;
        if let Some(last)=projected.pending {
            if last.checked_add(1)!=Some(projected.operations.len())
                || projected.operations[last].stage!=records::OperationStageData::CompletedUndelivered {
                return Err("observation projection requires single last completed pending".into());
            }
            projected.operations[last].stage=records::OperationStageData::Delivered;
            projected.pending=None;
        }
        let mut value=value;
        value["records_after_local_settlement"]=json!(part(&projected)?);
        value
    };
    Ok(value)
}

/// An intentionally interrupted *real* Request. The accepted native method
/// retains CompletedUndelivered + pending after mechanics and AIF feedback.
/// No publish/settle/reset follows. The caller can export the live fault audit;
/// closing this lease leaves a dirty store which subsequent open must refuse.
pub fn deliberate_after_effect<F>(owner:&mut FencedOwner<'_>,token:FencedToken,id:u64,
    ambient:&Array1<f32>,variant:PerceptInputVariant,evaluate:F)->Result<(),String>
where F:Fn(&Array1<f32>)->EvalResult {
    owner.operation_preflight(token,id)?;
    let _transaction=owner.begin()?;
    match owner.inner.step(token.token,id,ambient,variant,evaluate,
        NativeDispatchCut::AfterCompletedEffectAndFeedback) {
        Err(NativeRepairError::Interrupted)=>Err("qualified after-effect interruption: Interrupted".into()),
        Err(error)=>Err(format!("unexpected fault-stage failure: {error:?}")),
        Ok(())=>Err("qualification cut failed to interrupt".into()),
    }
}

/// No model initialization or simulated action. These known cases establish
/// sensitivity/invariance of the observer used for whole-state comparison.
pub fn digest_controls()->Result<Value,String>{
    let a=Cbor::Map(vec![(Cbor::Text("a".into()),Cbor::Integer(1.into())),
        (Cbor::Text("b".into()),Cbor::Integer(2.into()))]);
    let mut b=a.clone();if let Cbor::Map(entries)=&mut b {entries.reverse();}
    let c=Cbor::Map(vec![(Cbor::Text("a".into()),Cbor::Integer(1.into())),
        (Cbor::Text("b".into()),Cbor::Integer(3.into()))]);
    let controls=[("map_order_irrelevant",logical(&a)?==logical(&b)?),
        ("one_value_change_detected",logical(&a)?!=logical(&c)?),
        ("array_order_preserved",logical(&Cbor::Array(vec![Cbor::Bool(false),Cbor::Bool(true)]))?
            !=logical(&Cbor::Array(vec![Cbor::Bool(true),Cbor::Bool(false)]))?),
        ("signed_zero_preserved",logical(&Cbor::Float(0.0))?!=logical(&Cbor::Float(-0.0))?),
        ("scalar_type_preserved",logical(&Cbor::Integer(1.into()))?!=logical(&Cbor::Float(1.0))?)];
    if controls.iter().any(|(_,pass)|!*pass){return Err("logical digest control failed".into());}
    Ok(json!({"checks":controls,"passed":controls.len(),"native_calls":0,"organism_births":0,
        "scope":"observer sensitivity only; not whole owner roundtrip"}))
}

/// Source-selected read-only decoder data before attachment; no authority grant.
pub fn used_head_outputs_for_org(org:&Organism,expected:&ExpectedBinding,probes:&[Array1<f32>])->Result<Value,String> {
    super::used_head_outputs_for_org(org,expected,probes)
}

/// Data-only mutations with recomputed envelope HEAD hash. No Lease/ResumePermit,
/// real owner mutation, effect, repair or learner delivery is issued here.
pub fn used_head_negative_controls(owner:&FencedOwner<'_>)->Result<Value,String> {
    let expected=match &owner.restart_profile {RestartProfile::UsedHead(e)=>e,
        RestartProfile::Ordinary=>return Err("used head controls require explicit profile".into())};
    #[cfg(feature="native-local-settlement-v1")]
    let bytes=if owner.inner.pending.is_some(){settlement::completed_bytes(owner)?}
        else{encode_profile(&owner.inner,owner.epoch,&owner.restart_profile)?};
    #[cfg(not(feature="native-local-settlement-v1"))]
    let bytes=encode_profile(&owner.inner,owner.epoch,&owner.restart_profile)?;
    let envelope:Envelope=ciborium::from_reader(bytes.as_slice()).map_err(fail)?;
    let head=Head{pending_operation:None,payload_size:bytes.len() as u64,payload_sha256:digest(&bytes),..owner.lease.head()};
    drop(decode_admitted_profile(&bytes,head,true,&owner.restart_profile)?);
    let original=serde_json::to_value(envelope.used_head.as_ref().ok_or("head sidecar absent")?).map_err(fail)?;
    let mut results=serde_json::Map::new();
    for name in ["missing_head","owner_digest","field_digest","primitive_order","normalization","realizer","head_bit_matrix_digest_recomputed","ordinary_profile"] {
        let mut changed:Envelope=ciborium::from_reader(bytes.as_slice()).map_err(fail)?;
        let mut sidecar=original.clone();
        match name {
            "missing_head"=>changed.used_head=None,
            "owner_digest"|"field_digest"=>{
                let key=if name=="owner_digest"{"owner_payload_sha256"}else{"field_sha256"};
                let n=sidecar[key][0].as_u64().ok_or("sidecar digest shape")?;
                sidecar[key][0]=json!(n^1);
            },
            "primitive_order"=>sidecar["binding"]["vocabulary"]["order"].as_array_mut()
                .ok_or("primitive order shape")?.swap(0,1),
            "normalization"|"realizer"=>{
                let old=sidecar["binding"][name].as_str().ok_or("binding string shape")?.to_owned();
                sidecar["binding"][name]=json!(format!("{old}:changed"));
            },
            "head_bit_matrix_digest_recomputed"=>{
                let bits=sidecar["head"]["p"]["bits"].as_array_mut().ok_or("matrix bits shape")?;
                let first=bits.first_mut().ok_or("empty matrix")?;
                *first=json!(first.as_u64().ok_or("matrix byte shape")?^1);
                let raw=bits.iter().map(|v|v.as_u64().and_then(|n|u8::try_from(n).ok()).ok_or("matrix byte range"))
                    .collect::<Result<Vec<_>,_>>()?;
                sidecar["head"]["p"]["sha256"]=json!(digest(&raw));
                // Keep outer head_sha256: this control tests layered consistency,
                // not authentication of an attacker-rehashed entire payload.
            },
            "ordinary_profile"=>{},
            _=>return Err("unknown used head control".into()),
        }
        if name!="missing_head" {changed.used_head=Some(serde_json::from_value(sidecar).map_err(fail)?);}
        let encoded=cbor(&changed)?;
        let h=Head{payload_size:encoded.len() as u64,payload_sha256:digest(&encoded),..head};
        let profile=if name=="ordinary_profile"{RestartProfile::Ordinary}else{RestartProfile::UsedHead(expected.clone())};
        let error=match decode_admitted_profile(&encoded,h,true,&profile) {
            Ok(_)=>return Err(format!("used head control accepted: {name}")),Err(error)=>error,
        };
        results.insert(name.into(),json!({"rejected":true,"reason":error}));
    }
    // An ordinary-schema payload cannot be adopted by a trusted used-head caller.
    let mut ordinary:Envelope=ciborium::from_reader(bytes.as_slice()).map_err(fail)?;
    ordinary.schema=if envelope.schema==USED_HEAD_SCHEMA{SCHEMA}else{RestartProfile::Ordinary.schema(true)}.into();
    ordinary.used_head=None;
    let encoded=cbor(&ordinary)?;let h=Head{payload_size:encoded.len() as u64,payload_sha256:digest(&encoded),..head};
    if decode_admitted_profile(&encoded,h,true,&owner.restart_profile).is_ok(){return Err("ordinary payload accepted as used-head profile".into());}
    results.insert("ordinary_payload".into(),json!({"rejected":true}));
    Ok(json!({"controls":results,"scope":"data-only exact decoder mutations; synthetic envelope hash updated; no active authority or native effects"}))
}

pub fn used_head_guard_controls(owner:&FencedOwner<'_>)->Result<Value,String> {
    let expected=match &owner.restart_profile {RestartProfile::UsedHead(e)=>e,
        RestartProfile::Ordinary=>return Err("used head guard controls require explicit profile".into())};
    crate::lifecycle::restart::used_head_guard_controls(owner.inner.session.owner,expected)
}

/// Read current persisted head data without with_prepared, ResumePermit, epoch
/// increment, publication, resource-factor activation or owning callback.
pub fn current_used_head_outputs(path:&Path,world:[u8;32],expected:&ExpectedBinding,
    probes:&[Array1<f32>])->Result<Value,String> {
    profile()?;
    let mut lease=Lease::open_existing(path,world).map_err(fail)?;
    let head=lease.head();
    let bytes=lease.payload().map_err(fail)?;
    let prepared=decode_admitted_profile(&bytes,head,false,&RestartProfile::UsedHead(expected.clone()))?;
    let envelope:Envelope=ciborium::from_reader(bytes.as_slice()).map_err(fail)?;
    let mut outputs=super::used_head_outputs_for_org(&prepared.org,expected,probes)?;
    outputs["binding"]=envelope.used_head.as_ref().ok_or("current used head sidecar absent")?
        .witness(&prepared.org,expected,envelope.owner_sha256).map_err(fail)?;
    if lease.head()!=head {return Err("read-only current head changed".into());}
    Ok(outputs)
}
