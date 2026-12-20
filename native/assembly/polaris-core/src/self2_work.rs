//! Saved Self2 value state. The enclosing resident Lease remains the sole authority.
use super::{graph,intent_executor,port};
use serde::{Serialize,Deserialize};
use std::io::Cursor as IoCursor;
pub(super) type R<T> = Result<T,String>;
fn need(ok:bool,why:&str)->R<()> {if ok {Ok(())} else {Err(why.into())}}
fn hash(b:&[u8])->String {graph::GraphLife::checkpoint_hash(b)}
pub(super) fn cbor<T:Serialize>(v:&T)->R<Vec<u8>> {
    let mut b=Vec::new();ciborium::into_writer(v,&mut b).map_err(|e|e.to_string())?;Ok(b)
}
pub(super) fn decode<T:serde::de::DeserializeOwned>(b:&[u8])->R<T> {
    let mut r=IoCursor::new(b);let v=ciborium::from_reader(&mut r).map_err(|e|e.to_string())?;
    need(r.position()==b.len() as u64,"trailing CBOR")?;Ok(v)
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SampleRow {
    i:usize,j:usize,t:usize,surv:usize,atp_bits:u64,graph_sha:String,endpoint_sha:String,model_attempts:u64,
}
fn sample_row(i:usize,j:usize,g:&graph::GraphLife,ep:&port::Endpoint,n:u64)->R<SampleRow> {
    Ok(SampleRow{i,j,t:g.t(),surv:g.surv(),atp_bits:g.atp().to_bits(),
        graph_sha:hash(&g.checkpoint_witness()?),endpoint_sha:hash(&serde_json::to_vec(ep).map_err(|e|e.to_string())?),model_attempts:n})
}
#[path="self2_cursor.rs"] pub(super) mod cursor;
#[path="self2_job.rs"] pub(super) mod job;
#[path="self2_bound.rs"] pub(super) mod bound;
