//! Exact event bytes carried by the same committed Image as the body references.
//! This is retained evidence, not a capability or a second mutable authority.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, io::{ErrorKind, Read}, path::Path};
pub(super) const MAX_EVENT: usize = 1024 * 1024;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Capture { schema: String, event: Vec<u8> }
pub(super) struct Binding<'a> {
    pub identity: &'a str, pub cycle: usize, pub epoch: u64,
    pub history: &'a str, pub body: &'a str, pub body_bytes: usize,
}
fn require(ok: bool, why: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("EVENT_CAPTURE: {why}")) }
}
fn hash(b: &[u8]) -> String { Sha256::digest(b).iter().map(|b|format!("{b:02x}")).collect() }
impl Capture {
    pub fn new(event: &[u8]) -> Result<Self, String> {
        require(!event.is_empty() && event.len()<=MAX_EVENT,"event bounds")?;
        Ok(Self { schema:"polaris-event-capture-v1".into(), event:event.to_vec() })
    }
    pub fn validate(&self, b: &Binding<'_>) -> Result<(), String> {
        require(self.schema=="polaris-event-capture-v1","schema")?;
        require(!self.event.is_empty() && self.event.len()<=MAX_EVENT && b.cycle>0,"event/cycle bounds")?;
        require(hash(&self.event)==b.history,"exact history hash")?;
        let v:Value=serde_json::from_slice(&self.event).map_err(|e|format!("EVENT_CAPTURE: JSON {e}"))?;
        require(v["identity"]==b.identity && v["cycle"]==b.cycle,"identity/cycle")?;
        require(v["body_sha256"]==b.body && v["body_bytes"]==b.body_bytes,"body reference")?;
        let epoch=v["epoch"].as_u64().ok_or("EVENT_CAPTURE: epoch type")?;
        require(epoch>0 && epoch<=b.epoch,"event epoch")?;
        Ok(())
    }
    /// Existing bytes must agree exactly. Corrupt/partial/unreadable files do not
    /// fall back to the captured copy. Absence alone permits that retained copy.
    pub fn event_bytes(&self, path: &Path, b:&Binding<'_>) -> Result<Vec<u8>,String> {
        self.validate(b)?;
        match fs::symlink_metadata(path) {
            Err(e) if e.kind()==ErrorKind::NotFound=>Ok(self.event.clone()),
            Err(e)=>Err(e.to_string()),
            Ok(meta)=>{
                require(meta.is_file() && meta.len()==self.event.len() as u64,"event file type/size")?;
                let file=fs::File::open(path).map_err(|e|e.to_string())?;
                let mut bytes=Vec::new();file.take(MAX_EVENT as u64+1).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
                require(bytes==self.event,"event file conflicts with committed bytes")?;
                Ok(bytes)
            }
        }
    }
}
