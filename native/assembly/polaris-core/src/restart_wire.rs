//! Bounded byte-string transport for the joint owner payload. No model or owner.
#[cfg(test)]
use serde::{Serialize,Deserialize};
pub(crate) const MAX_BYTES:usize=128*1024*1024;
pub(crate) mod bytes {
 use super::*;
 pub fn serialize<S:serde::Serializer>(v:&Vec<u8>,s:S)->Result<S::Ok,S::Error>{
  if v.len()>MAX_BYTES{return Err(serde::ser::Error::custom("owner byte payload exceeds bound"));}
  s.serialize_bytes(v)
 }
 pub fn deserialize<'de,D:serde::Deserializer<'de>>(d:D)->Result<Vec<u8>,D::Error>{
  struct Visitor;
  impl<'de> serde::de::Visitor<'de> for Visitor {
   type Value=Vec<u8>;
   fn expecting(&self,f:&mut std::fmt::Formatter)->std::fmt::Result{f.write_str("a bounded CBOR byte string, never an integer array")}
   fn visit_bytes<E:serde::de::Error>(self,v:&[u8])->Result<Vec<u8>,E>{if v.len()>MAX_BYTES{return Err(E::custom("owner byte payload exceeds bound"));}Ok(v.to_vec())}
   fn visit_byte_buf<E:serde::de::Error>(self,v:Vec<u8>)->Result<Vec<u8>,E>{if v.len()>MAX_BYTES{return Err(E::custom("owner byte payload exceeds bound"));}Ok(v)}
  }
  d.deserialize_byte_buf(Visitor)
 }
}
// Allocation-free definite-length CBOR envelope preflight. Bounds declared
// collections by actual remaining input before serde can reserve their sizes.
pub(crate) fn bounded_cbor(bytes:&[u8])->Result<(),String>{
 if bytes.is_empty() || bytes.len()>MAX_BYTES{return Err("CBOR byte bound".into());}
 fn item(b:&[u8],p:&mut usize,depth:usize,nodes:&mut usize)->Result<(),String>{
  if depth>96 || *nodes>=20_000_000 || *p>=b.len(){return Err("CBOR depth/node/truncation bound".into());}
  *nodes+=1;let head=b[*p];*p+=1;let major=head>>5;let add=head&31;
  let n=match add{0..=23=>add as u64,24..=27=>{let size=1usize<<(add-24);if size>b.len()-*p{return Err("CBOR truncated length".into());}let mut n=0u64;for &x in &b[*p..*p+size]{n=(n<<8)|x as u64;}*p+=size;n},_=>return Err("indefinite/reserved CBOR refused".into())};
  match major{0|1=>{},2|3=>{let n=usize::try_from(n).map_err(|_|"CBOR length overflow")?;if n>b.len()-*p{return Err("CBOR string bound".into());}*p+=n;},4|5=>{
   let count=n.checked_mul(if major==5{2}else{1}).ok_or("CBOR count overflow")?;
   if count>(b.len()-*p) as u64{return Err("CBOR declared collection exceeds input".into());}
   for _ in 0..count{item(b,p,depth+1,nodes)?;}
  },6=>item(b,p,depth+1,nodes)?,7=>{if !matches!(add,20..=23|25..=27){return Err("unsupported CBOR simple value".into());}},_=>unreachable!()};Ok(())
 }
 let mut p=0;let mut nodes=0;item(bytes,&mut p,0,&mut nodes)?;
 if p!=bytes.len(){return Err("trailing CBOR bytes".into());}Ok(())
}

/// A realistic large transport fixture, independent of all model/owner state.
#[cfg(test)]
pub(crate) fn fixtures()->Result<serde_json::Value,String>{
 #[derive(Serialize,Deserialize)]struct Blob(#[serde(with="bytes")]Vec<u8>);
 let mut checks=Vec::new();
 let payload=vec![0u8;32*1024*1024];let mut encoded=Vec::new();
 ciborium::into_writer(&Blob(payload),&mut encoded).map_err(|e|e.to_string())?;
 if encoded[0]>>5!=2||encoded.len()!=32*1024*1024+5{return Err("payload is not compact32MiB byte string".into());}
 bounded_cbor(&encoded)?;
 let decoded:Blob=ciborium::from_reader(encoded.as_slice()).map_err(|e|e.to_string())?;
 if decoded.0.len()!=32*1024*1024||decoded.0.iter().any(|&x|x!=0){return Err("large byte string roundtrip mismatch".into());}
 checks.push("realistic_32mib_byte_string_roundtrip");drop(decoded);drop(encoded);
 if ciborium::from_reader::<Blob,_>(&[0x82u8,0,1][..]).is_ok(){return Err("integer array accepted as owner bytes".into());}
 checks.push("integer_array_type_rejected");
 let mut old=Vec::with_capacity(32*1024*1024+5);old.extend_from_slice(&[0x9a,0x02,0,0,0]);old.resize(32*1024*1024+5,0);
 if bounded_cbor(&old).is_ok(){return Err("legacy array did not hit unchanged node bound".into());}
 checks.push("old_array_hits_unchanged_node_limit");drop(old);
 if bounded_cbor(&[0x5a,0x02,0,0,0,0]).is_ok(){return Err("truncated byte string accepted".into());}
 checks.push("truncated_byte_string_rejected");
 if bounded_cbor(&[0x5a,0x08,0,0,1]).is_ok(){return Err("oversized declared byte string accepted".into());}
 checks.push("oversized_declared_byte_string_rejected");
 Ok(serde_json::json!({"schema":"JointRestartWireFixturesV1","passed":checks.len(),"failed":0,"checks":checks,
 "payload_bytes":32*1024*1024,"max_bytes":MAX_BYTES,"node_cap":20_000_000,"native_calls":0,"new_owners":0}))
}
