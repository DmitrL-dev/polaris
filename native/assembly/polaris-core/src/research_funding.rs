//! A declared external research allocation; never a Lease or action capability.
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Grant {
    schema:String,id:String,source:String,recipient:String,atp:u32,
    contract_sha256:String,refund_policy:String,
}
#[cfg(test)]
pub(super) fn validate(raw:&[u8],recipient:&str,contract:&[u8])->Result<Grant,String>{validate_id(raw,recipient,contract,"NMLIFE1-START-001")}
/// NPLIFE1: the same contract with the grant id of the funded owner (NMLIFE1-START-001 or NPLIFE1-START-001).
pub(super) fn validate_id(raw:&[u8],recipient:&str,contract:&[u8],id:&str)->Result<Grant,String>{
    let g:Grant=serde_json::from_slice(raw).map_err(|e|e.to_string())?;
    let hash:String=Sha256::digest(contract).iter().map(|x|format!("{x:02x}")).collect();
    if g.schema!="polaris-research-grant-v1" || g.id!=id
        || g.source!="USER_AUTHORIZED_RESEARCH_ALLOCATION" || g.recipient!=recipient || g.atp!=40
        || g.contract_sha256!=hash || g.refund_policy!="NO_REGRANT_AFTER_INIT_ATTEMPT" {
        return Err("research grant binding/amount/contract".into());
    }
    Ok(g)
}
