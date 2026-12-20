//! Passive writer qualification. No owner activation, Lease or ResumePermit.
//! Semantic normalization is restricted to one declared unordered tag sequence.
use super::*;
use ciborium::value::Value as Cbor;
use std::collections::{BTreeMap,BTreeSet};

const TAG_PATH:[&str;4]=["organism","cell","tagger","tags_v2"];
const DIGEST_DOMAIN:&[u8]=b"NBWR2-PERSISTED-LOGICAL-CBOR-v1\0";

fn need(ok:bool,why:&str)->Result<(),String>{if ok{Ok(())}else{Err(why.into())}}
fn hex(bytes:[u8;32])->String{bytes.iter().map(|b|format!("{b:02x}")).collect()}
fn pin(bytes:&[u8])->Value{json!({"bytes":bytes.len(),"sha256":hex(digest(bytes))})}
fn key<'a>(map:&'a[(Cbor,Cbor)],name:&str)->Result<&'a Cbor,String>{
    let mut values=map.iter().filter(|(k,_)|matches!(k,Cbor::Text(t) if t==name));
    let value=values.next().ok_or_else(||format!("missing logical field {name}"))?;
    need(values.next().is_none(),"duplicate named logical field")?;Ok(&value.1)
}
fn tag_key(entry:&Cbor)->Result<(u64,u64),String>{
    let Cbor::Map(fields)=entry else{return Err("tags_v2 entry is not a map".into())};
    need(fields.len()==3,"tags_v2 entry field count")?;
    let number=|name|->Result<u64,String>{
        let Cbor::Integer(n)=key(fields,name)? else{return Err("tag key is not integer".into())};
        u64::try_from(i128::from(*n)).map_err(|_|"tag key outside u64".into())
    };
    key(fields,"tag")?;Ok((number("i")?,number("j")?))
}
fn logical(value:&Cbor,path:&[String])->Result<[u8;32],String>{
    let mut h=Sha256::new();h.update(DIGEST_DOMAIN);
    match value{
        Cbor::Null=>h.update([0]),Cbor::Bool(b)=>h.update([1,u8::from(*b)]),
        Cbor::Integer(i)=>{h.update([2]);h.update(i128::from(*i).to_le_bytes());},
        Cbor::Float(f)=>{h.update([3]);h.update(f.to_bits().to_le_bytes());},
        Cbor::Bytes(b)=>{h.update([4]);h.update((b.len() as u64).to_le_bytes());h.update(b);},
        Cbor::Text(t)=>{h.update([5]);h.update((t.len() as u64).to_le_bytes());h.update(t.as_bytes());},
        Cbor::Array(a)=>{
            h.update([6]);h.update((a.len() as u64).to_le_bytes());
            let mut child=path.to_vec();child.push("<array-element>".into());
            if path.iter().map(String::as_str).eq(TAG_PATH){
                let mut entries=a.iter().map(|e|Ok((tag_key(e)?,e))).collect::<Result<Vec<_>,String>>()?;
                entries.sort_unstable_by_key(|(k,_)|*k);
                need(!entries.windows(2).any(|p|p[0].0==p[1].0),"duplicate tags_v2 (i,j)")?;
                for(_,entry)in entries{h.update(logical(entry,&child)?);}
            }else{for item in a{h.update(logical(item,&child)?);}}
        },
        Cbor::Map(m)=>{
            let mut pairs=Vec::with_capacity(m.len());
            for(k,v)in m{
                let mut child=path.to_vec();child.push(match k{Cbor::Text(t)=>t.clone(),_=>"<non-text-key>".into()});
                pairs.push((logical(k,&[])?,logical(v,&child)?));
            }
            pairs.sort_unstable();
            need(!pairs.windows(2).any(|p|p[0].0==p[1].0),"duplicate logical map key")?;
            h.update([7]);h.update((pairs.len() as u64).to_le_bytes());
            for(k,v)in pairs{h.update(k);h.update(v);}
        },
        Cbor::Tag(tag,inner)=>{h.update([8]);h.update(tag.to_le_bytes());h.update(logical(inner,path)?);},
        _=>return Err("unsupported logical CBOR type".into()),
    }
    Ok(h.finalize().into())
}
fn summary(state:&PersistedState)->Result<Value,String>{
    let serialized=Cbor::serialized(state).map_err(fail)?;
    let Cbor::Map(fields)=&serialized else{return Err("PersistedState is not a named map".into())};
    need(fields.len()==4,"PersistedState field coverage")?;
    let organism=key(fields,"organism")?;
    let Cbor::Map(owner)=organism else{return Err("organism is not a named map".into())};
    let mut owner_fields=BTreeMap::new();
    for(k,v)in owner{
        let Cbor::Text(name)=k else{return Err("non-text owner field".into())};
        let hash=hex(logical(v,&["organism".into(),name.clone()])?);
        need(owner_fields.insert(name.clone(),hash).is_none(),"duplicate owner field")?;
    }
    need(owner_fields.len()==173,"expected all 173 owner fields")?;
    let mut placenta_fields=BTreeMap::new();
    for name in ["placenta_fed_count","placenta_assimilated","placenta_rejected"]{
        let hash=hex(logical(key(fields,name)?,&[name.into()])?);placenta_fields.insert(name,hash);
    }
    Ok(json!({"persisted":hex(logical(&serialized,&[])?),"owner":hex(logical(organism,&["organism".into()])?),
        "owner_fields":owner_fields,"placenta_fields":placenta_fields}))
}
fn differences(a:&Value,b:&Value)->Result<Vec<String>,String>{
    let mut out=Vec::new();
    for group in ["owner_fields","placenta_fields"]{
        let left=a[group].as_object().ok_or("logical summary object absent")?;
        let right=b[group].as_object().ok_or("logical summary object absent")?;
        let names=left.keys().chain(right.keys()).cloned().collect::<BTreeSet<_>>();
        for name in names{if left.get(&name)!=right.get(&name){out.push(format!("{group}.{name}"));}}
    }
    if a["persisted"]!=b["persisted"]{out.push("persisted".into());}Ok(out)
}
fn legacy_encode(state:&PersistedState)->Result<Vec<u8>,String>{
    // Frozen old implementation, applied directly to the SAME &PersistedState.
    let mut payload=Vec::new();ciborium::into_writer(state,&mut payload).map_err(fail)?;
    let total=24usize.checked_add(payload.len()).ok_or("legacy reference length overflow")?;
    let size=u64::try_from(payload.len()).map_err(|_|"legacy reference u64 overflow")?;
    let mut out=Vec::with_capacity(total);out.extend_from_slice(persistence_v2::MAGIC);
    out.extend_from_slice(&persistence_v2::SCHEMA_VERSION.to_le_bytes());
    out.extend_from_slice(&persistence_v2::FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());out.extend_from_slice(&payload);Ok(out)
}
fn map(items:Vec<(&str,Cbor)>)->Cbor{Cbor::Map(items.into_iter().map(|(k,v)|(Cbor::Text(k.into()),v)).collect())}
fn tag(i:u64,j:u64,value:u64)->Cbor{map(vec![("i",Cbor::Integer(i.into())),("j",Cbor::Integer(j.into())),("tag",Cbor::Integer(value.into()))])}
fn at_tags(value:Cbor)->Cbor{
    let mut out=value;for name in TAG_PATH.iter().rev(){out=map(vec![(name,out)]);}out
}
fn controls()->Result<Value,String>{
    let hash=|v:&Cbor|logical(v,&[]);
    let a=map(vec![("a",Cbor::Integer(1.into())),("b",Cbor::Bool(true))]);
    let b=map(vec![("b",Cbor::Bool(true)),("a",Cbor::Integer(1.into()))]);
    let c=map(vec![("a",Cbor::Integer(2.into())),("b",Cbor::Bool(true))]);
    let tags=Cbor::Array(vec![tag(1,2,3),tag(4,5,6)]);
    let reversed=Cbor::Array(vec![tag(4,5,6),tag(1,2,3)]);
    let changed=Cbor::Array(vec![tag(1,2,4),tag(4,5,6)]);
    let wrong_key=Cbor::Array(vec![tag(2,2,3),tag(4,5,6)]);
    let duplicate=Cbor::Array(vec![tag(1,2,3),tag(1,2,4)]);
    let checks=BTreeMap::from([
        ("map_order_invariant",hash(&a)?==hash(&b)?),
        ("value_change_detected",hash(&a)?!=hash(&c)?),
        ("array_order_preserved",hash(&Cbor::Array(vec![a.clone(),c.clone()]))?!=hash(&Cbor::Array(vec![c,a]))?),
        ("signed_zero_preserved",hash(&Cbor::Float(0.0))?!=hash(&Cbor::Float(-0.0))?),
        ("nonfinite_not_null",hash(&Cbor::Float(f64::INFINITY))?!=hash(&Cbor::Null)?),
        ("nonfinite_sign_preserved",hash(&Cbor::Float(f64::INFINITY))?!=hash(&Cbor::Float(f64::NEG_INFINITY))?),
        ("nan_payload_preserved",hash(&Cbor::Float(f64::from_bits(0x7ff8000000000001)))?!=hash(&Cbor::Float(f64::from_bits(0x7ff8000000000002)))?),
        ("scalar_type_preserved",hash(&Cbor::Integer(1.into()))?!=hash(&Cbor::Float(1.0))?),
        ("exact_tag_path_reorder_invariant",hash(&at_tags(tags.clone()))?==hash(&at_tags(reversed.clone()))?),
        ("other_path_tag_order_preserved",hash(&map(vec![("other",tags.clone())]))?!=hash(&map(vec![("other",reversed)]))?),
        ("tag_value_change_detected",hash(&at_tags(tags.clone()))?!=hash(&at_tags(changed))?),
        ("tag_key_change_detected",hash(&at_tags(tags))?!=hash(&at_tags(wrong_key))?),
        ("duplicate_tag_keys_refused",hash(&at_tags(duplicate)).is_err()),
        ("duplicate_map_keys_refused",hash(&map(vec![("same",Cbor::Bool(true)),("same",Cbor::Bool(false))])).is_err()),
    ]);
    need(checks.values().all(|pass|*pass),"logical digest control failed")?;
    Ok(json!(checks))
}
fn guard_error(bytes:&[u8],head:Head,expected:&str)->Result<String,String>{
    match decode_admitted(bytes,head,true){
        Err(error)=>{need(error==expected,"decoder refusal reason changed")?;Ok(error)},
        Ok(_)=>Err("passive guard probe unexpectedly admitted payload".into()),
    }
}

/// Fixed saved inputs are parsed as data only; no active owner is returned.
/// The caller authenticates input payload and historical HEAD pins separately.
/// Head is descriptive data; this interface never opens an authority lease.
pub fn compare_codec_payload(bytes:&[u8],historical_head:Head)->Result<Value,String>{
    need(bytes.len()<=MAX_PAYLOAD_BYTES,"saved envelope store bound")?;wire::bounded_cbor(bytes)?;
    let envelope:Envelope=ciborium::from_reader(bytes).map_err(fail)?;
    need(digest(&envelope.owner_bytes)==envelope.owner_sha256,"saved internal owner digest")?;
    need(envelope.owner_bytes.len()>=24,"saved owner prefix length")?;
    need(&envelope.owner_bytes[..8]==persistence_v2::MAGIC,"saved owner magic")?;
    need(u32::from_le_bytes(envelope.owner_bytes[12..16].try_into().unwrap())==2,"saved owner format2 required")?;
    wire::bounded_cbor(&envelope.owner_bytes[24..])?;
    need(envelope.build!=build(),"saved NCOMP2 Build unexpectedly equals candidate Build")?;
    need(historical_head.pending_operation.is_none(),"historical guard HEAD must be clean")?;
    need(historical_head.world==envelope.records.world,"historical guard HEAD world mismatch")?;
    need(historical_head.payload_size==bytes.len() as u64
        && historical_head.payload_sha256==digest(bytes),"historical guard HEAD payload binding mismatch")?;
    let head=historical_head;
    let next=head.last_operation.checked_add(1).ok_or("historical guard pending overflow")?;
    let old_build_error=guard_error(bytes,head,"joint schema/build/owner binding mismatch")?;
    let pending_error=guard_error(bytes,Head{pending_operation:Some(next),..head},"payload/live clean HEAD mismatch")?;
    let mut wrong=head;wrong.payload_sha256[0]^=1;
    let payload_hash_error=guard_error(bytes,wrong,"payload/live clean HEAD mismatch")?;
    let input=json!({"bytes":bytes.len(),"sha256":hex(digest(bytes)),"owner_bytes":envelope.owner_bytes.len(),
        "owner_sha256":hex(envelope.owner_sha256),"source_schema":envelope.schema,"source_fencing_epoch":envelope.fencing_epoch});
    let legacy_outer=cbor(&envelope)?;
    let new_outer=encode_envelope_bounded(&envelope,MAX_PAYLOAD_BYTES)?;
    let outer_equal=legacy_outer==new_outer;
    let exact_outer=encode_envelope_bounded(&envelope,legacy_outer.len())?==legacy_outer;
    let below_outer=encode_envelope_bounded(&envelope,legacy_outer.len().checked_sub(1).ok_or("empty outer")?).is_err();
    need(outer_equal&&exact_outer&&below_outer,"outer envelope writer byte/limit mismatch")?;
    let outer=json!({"byte_equal":outer_equal,"exact_limit_equal":exact_outer,"one_below_refused":below_outer,
        "legacy":pin(&legacy_outer),"candidate":pin(&new_outer),"legacy_matches_input":legacy_outer==bytes});
    drop(legacy_outer);drop(new_outer);
    let(state,schema)=persistence_v2::decode_state(&envelope.owner_bytes)?;
    need(schema==1,"saved owner schema1 required")?;
    need(state.organism.active_inference.as_ref().ok_or("decoded AIF absent")?.resource_factor.is_none(),"codec resource guard projection changed")?;
    let original=summary(&state)?;
    let legacy=legacy_encode(&state)?;
    let unbounded=persistence_v2::encode_state(&state)?;
    let bounded=persistence_v2::encode_state_bounded(&state,MAX_PAYLOAD_BYTES)?;
    let equal_unbounded=legacy==unbounded;let equal_bounded=legacy==bounded;
    let exact_owner=persistence_v2::encode_state_bounded(&state,legacy.len())?==legacy;
    let below_owner=persistence_v2::encode_state_bounded(&state,legacy.len().checked_sub(1).ok_or("empty owner")?).is_err();
    need(equal_unbounded&&equal_bounded&&exact_owner&&below_owner,"owner writer byte/limit mismatch")?;
    let owner=json!({"legacy_vs_unbounded_equal":equal_unbounded,"legacy_vs_bounded_equal":equal_bounded,
        "exact_limit_equal":exact_owner,"one_below_refused":below_owner,"legacy":pin(&legacy),
        "unbounded":pin(&unbounded),"bounded":pin(&bounded)});
    drop(unbounded);drop(envelope);drop(state);
    let(restored,_)=persistence_v2::decode_state(&legacy)?;let legacy_logical=summary(&restored)?;drop(restored);drop(legacy);
    let(restored,_)=persistence_v2::decode_state(&bounded)?;let candidate_logical=summary(&restored)?;drop(restored);drop(bounded);
    let legacy_differences=differences(&original,&legacy_logical)?;
    let candidate_differences=differences(&original,&candidate_logical)?;
    let legacy_roundtrip_equal=legacy_differences.is_empty();let candidate_roundtrip_equal=candidate_differences.is_empty();
    // Probe the old-source decoder refusal again after all codec observations.
    let old_build_error_after=guard_error(bytes,head,"joint schema/build/owner binding mismatch")?;
    let status=if !legacy_roundtrip_equal{"BASELINE_SEMANTIC_MISMATCH_NOT_VERIFIED"}
        else if !candidate_roundtrip_equal{"CANDIDATE_SEMANTIC_MISMATCH_NOT_VERIFIED"}
        else{"VERIFIED_PASSIVE_CODEC_COMPATIBILITY_ONLY"};
    Ok(json!({"schema":"nbwr2.passive-codec-comparison.v1","status":status,"input":input,"envelope":outer,"owner":owner,
        "logical":{"digest_schema":"NBWR2-PERSISTED-LOGICAL-CBOR-v1","owner_field_count":173,"placenta_field_count":3,
            "unordered_sequence_path":"organism.cell.tagger.tags_v2","original":original,"legacy":legacy_logical,"candidate":candidate_logical,
            "legacy_roundtrip_equal":legacy_roundtrip_equal,"candidate_roundtrip_equal":candidate_roundtrip_equal,
            "mismatched_legacy_fields":legacy_differences,"mismatched_candidate_fields":candidate_differences},
        "controls":controls()?,"decoder_guards":{"old_build_refused":true,"old_build_error":old_build_error,
            "old_build_refused_after":true,"old_build_error_after":old_build_error_after,"pending_refused":true,"pending_error":pending_error,
            "payload_hash_refused":true,"payload_hash_error":payload_hash_error,"historical_head":{"world":hex(head.world),"revision":head.revision,"last_operation":head.last_operation,
                "pending_operation":head.pending_operation,"payload_size":head.payload_size,"payload_sha256":hex(head.payload_sha256)},"head_scope":"actual pinned clean historical HEAD; descriptive binding only, no authority"},
        "actual_native_calls":0,"actual_organism_initializations":0,"authority_grants":0,
        "scope":"passive persisted codec values only; no runtime sidecars, learner activation, migration, or recovery authority"}))
}
