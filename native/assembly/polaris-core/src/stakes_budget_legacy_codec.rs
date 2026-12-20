//! Historical NSTORE1 Image declaration, renamed only; no owner/Lease acquisition.
use super::super::*;
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyImage {
    schema:String,identity:[u8;32],generation:u64,cycle:usize,
    body_sha256:[u8;32],body_bytes:usize,history_sha256:[u8;32],
    endpoint:port::Endpoint,request_cost:f32,received:f32,repair_cost:f32,
    base_cost:f32,compute_cost:f32,work:Work,denials:u64,tariff_ticks:u32,
    #[serde(default,skip_serializing_if="Option::is_none")]
    perception:Option<PerceptionLedger>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    niche:Option<NicheImage>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    tariff_change:Option<tariff_transition::Change>,
}
pub(super) fn roundtrip(bytes:&[u8])->Result<Vec<u8>,String>{
 wire::bounded_cbor(bytes)?;
 let image:LegacyImage=ciborium::from_reader(bytes).map_err(|e|e.to_string())?;
 crate::bounded_cbor::encode_raw(&image,MAX_PAYLOAD_BYTES).map_err(|e|e.to_string())
}
