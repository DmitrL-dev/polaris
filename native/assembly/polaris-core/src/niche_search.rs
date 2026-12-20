//! Search is paid construction, never a Request outcome or world-resource grant.
//! This data requires a validated canonical Lease before native use.
use super::endpoint;
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};
const PRICE:f32=2.0;
const REACH:f32=5.0;
const LIMIT:usize=4096;
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
enum Stage{Paid,Constructed,Active,Declined}
#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Receipt{pub id:u64,paid:f32,created:u8,stage:Stage}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum Cut{None,AfterPaid,AfterConstructed}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum Error{Corrupt,Pending,Duplicate,Known,Interrupted,Capacity,Unavailable}
#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Discovery{
 owner:[u8;32],epoch:u64,attempts:Vec<Receipt>,pending:Option<u64>,endpoint:Option<endpoint::Endpoint>
}
fn identity(owner:[u8;32])->[u8;32]{let mut h=Sha256::new();h.update(b"NNICHE1/source/B/endpoint");h.update(owner);h.finalize().into()}
impl Discovery{
 pub fn pending(&self)->bool{self.pending.is_some()}
 pub fn accounting(&self)->(f32,u64,u64,bool){
  (self.attempts.iter().map(|r|r.paid).sum(),self.endpoint.as_ref().map_or(0,|e|e.requests),
   self.endpoint.as_ref().map_or(0,|e|e.generation),self.attempts.last().is_some_and(|r|r.stage==Stage::Active))
 }
 pub fn new(owner:[u8;32],epoch:u64)->Self{Self{owner,epoch,attempts:vec![],pending:None,endpoint:None}}
 /// Validates inert data, including a known partial search. Never executes Search.
 pub fn validate(&self,owner:[u8;32],epoch:u64)->Result<(),Error>{
  if self.owner!=owner||self.epoch!=epoch||self.attempts.len()>LIMIT{return Err(Error::Corrupt)}
  let(mut last,mut constructed,mut pending,mut terminal)=(0,None,None,false);
  for (i,r) in self.attempts.iter().enumerate(){
   if r.id<=last||terminal{return Err(Error::Corrupt)}last=r.id;
   match r.stage{
    Stage::Declined if r.paid==0.0&&r.created==0=>(),
    Stage::Paid if r.paid==PRICE&&r.created==0=>{pending=Some(r.id);terminal=true},
    Stage::Constructed if r.paid==PRICE&&r.created==1=>{pending=Some(r.id);constructed=Some(i);terminal=true},
    Stage::Active if r.paid==PRICE&&r.created==1=>{constructed=Some(i);terminal=true},
    _=>return Err(Error::Corrupt)
   }
  }
  if pending!=self.pending||constructed.is_some()!=self.endpoint.is_some(){return Err(Error::Corrupt)}
  if let Some(e)=&self.endpoint{
   e.validate(identity(owner),epoch).map_err(|_|Error::Corrupt)?;
   if pending.is_some()&&(e.requests!=0||e.uses!=0||e.generation!=0||!e.repairs.is_empty()){
    return Err(Error::Corrupt)
   }
  }
  Ok(())
 }
 pub fn enter_epoch(&mut self,next:u64)->Result<(),Error>{
  if self.pending.is_some(){return Err(Error::Pending)}
  if self.epoch.checked_add(1)!=Some(next){return Err(Error::Corrupt)}
  if let Some(e)=&mut self.endpoint{e.enter_epoch(next).map_err(|_|Error::Pending)?;}
  self.epoch=next;Ok(())
 }
 pub fn endpoint(&mut self)->Result<&mut endpoint::Endpoint,Error>{
  if self.pending.is_some(){return Err(Error::Pending)}
  if !self.attempts.last().is_some_and(|r|r.stage==Stage::Active){return Err(Error::Unavailable)}
  self.endpoint.as_mut().ok_or(Error::Corrupt)
 }
 pub fn search(&mut self,id:u64,atp:&mut f32,cut:Cut)->Result<Receipt,Error>{
  self.validate(self.owner,self.epoch)?;
  let i=if let Some(i)=self.attempts.iter().position(|r|r.id==id){
   if self.pending.is_some()&&self.pending!=Some(id){return Err(Error::Pending)}
   if matches!(self.attempts[i].stage,Stage::Active|Stage::Declined){return Ok(self.attempts[i].clone())}i
  }else{
   if self.pending.is_some(){return Err(Error::Pending)}
   if self.endpoint.is_some(){return Err(Error::Known)}
   if id==0||self.attempts.last().is_some_and(|r|id<=r.id){return Err(Error::Duplicate)}
   if self.attempts.len()==LIMIT{return Err(Error::Capacity)}
   self.attempts.try_reserve(1).map_err(|_|Error::Capacity)?;
   if !atp.is_finite()||*atp<REACH{
    let r=Receipt{id,paid:0.0,created:0,stage:Stage::Declined};self.attempts.push(r.clone());return Ok(r)
   }
   // Allocation and rejection checks precede the debit; no teaching callback exists.
   *atp-=PRICE;self.attempts.push(Receipt{id,paid:PRICE,created:0,stage:Stage::Paid});self.pending=Some(id);
   if cut==Cut::AfterPaid{return Err(Error::Interrupted)}self.attempts.len()-1
  };
  if self.attempts[i].stage==Stage::Paid{
   self.endpoint=Some(endpoint::Endpoint::new_in_epoch(identity(self.owner),self.epoch));
   self.attempts[i].created=1;self.attempts[i].stage=Stage::Constructed;
   if cut==Cut::AfterConstructed{return Err(Error::Interrupted)}
  }
  if self.attempts[i].stage!=Stage::Constructed{return Err(Error::Corrupt)}
  self.attempts[i].stage=Stage::Active;self.pending=None;Ok(self.attempts[i].clone())
 }
}
#[cfg(test)]mod tests{
 use super::*;
 fn bytes(d:&Discovery,a:f32)->Vec<u8>{serde_json::to_vec(&(d,a)).unwrap()}
 #[test]fn paid_search_idempotent_and_not_a_request(){
  let mut d=Discovery::new([1;32],16);let mut a=10.0;let r=d.search(80,&mut a,Cut::None).unwrap();
  assert_eq!(a,8.0);assert_eq!(d.search(80,&mut a,Cut::None).unwrap(),r);assert_eq!(a,8.0);
  assert_eq!(d.search(81,&mut a,Cut::None),Err(Error::Known));
  let e=d.endpoint().unwrap();assert_eq!((e.requests,e.uses,e.generation,e.repairs.len()),(0,0,0,0));
  d.validate([1;32],16).unwrap();
 }
 #[test]fn both_cuts_roundtrip_no_charge_on_load_or_resume(){
  for cut in [Cut::AfterPaid,Cut::AfterConstructed]{
   let mut d=Discovery::new([2;32],16);let mut a=10.;assert_eq!(d.search(80,&mut a,cut),Err(Error::Interrupted));assert_eq!(a,8.);
   assert!(matches!(d.endpoint(),Err(Error::Pending)));assert_eq!(d.enter_epoch(17),Err(Error::Pending));
   assert_eq!(d.search(81,&mut a,Cut::None),Err(Error::Pending));
   let raw=bytes(&d,a);let(mut restored,mut a):(Discovery,f32)=serde_json::from_slice(&raw).unwrap();
   restored.validate([2;32],16).unwrap();assert_eq!(bytes(&restored,a),raw);
   restored.search(80,&mut a,Cut::None).unwrap();assert_eq!(a,8.);restored.validate([2;32],16).unwrap();
  }
 }
 #[test]fn declined_id_never_becomes_free_or_later_charged(){
  let mut d=Discovery::new([3;32],1);let mut a=4.0;let r=d.search(1,&mut a,Cut::None).unwrap();assert_eq!(r.stage,Stage::Declined);assert_eq!(a,4.);
  a=10.;assert_eq!(d.search(1,&mut a,Cut::None).unwrap(),r);assert_eq!(a,10.);assert!(matches!(d.endpoint(),Err(Error::Unavailable)));
  d.search(2,&mut a,Cut::None).unwrap();assert_eq!(a,8.);
 }
 #[test]fn old_foreign_tokens_and_pending_request_remain_blocked(){
  let mut d=Discovery::new([1;32],16);let mut a=10.;d.search(80,&mut a,Cut::None).unwrap();
  let foreign=endpoint::Endpoint::new_in_epoch([1;32],16).token().unwrap();let old=d.endpoint().unwrap().token().unwrap();
  assert_eq!(d.endpoint().unwrap().check(foreign),Err(endpoint::Error::Revoked));d.enter_epoch(17).unwrap();assert_eq!(d.endpoint().unwrap().check(old),Err(endpoint::Error::Revoked));
  let current=d.endpoint().unwrap().token().unwrap();d.endpoint().unwrap().begin_request(current,81).unwrap();
  assert_eq!(d.enter_epoch(18),Err(Error::Pending));assert_eq!(d.search(82,&mut a,Cut::None),Err(Error::Corrupt));
  d.endpoint().unwrap().finish_request(81).unwrap();d.validate([1;32],17).unwrap();assert_eq!(a,8.);
 }
 #[test]fn snapshots_cannot_invent_activation(){
  let mut d=Discovery::new([4;32],1);let mut a=10.;d.search(1,&mut a,Cut::None).unwrap();
  let good=serde_json::to_value(&d).unwrap();
  for field in ["paid","created"]{let mut v=good.clone();v["attempts"][0][field]=serde_json::json!(0);let bad:Discovery=serde_json::from_value(v).unwrap();assert!(bad.validate([4;32],1).is_err());}
  assert!(d.validate([5;32],1).is_err());assert!(d.validate([4;32],2).is_err());
 }
 #[test]fn constructed_endpoint_cannot_have_prior_use(){
  let mut d=Discovery::new([4;32],1);let mut a=10.;
  assert_eq!(d.search(1,&mut a,Cut::AfterConstructed),Err(Error::Interrupted));
  // Inject a coherent endpoint history that is illegal before Search activation.
  let e=d.endpoint.as_mut().unwrap();let t=e.token().unwrap();
  e.begin_request(t,2).unwrap();e.finish_request(2).unwrap();
  assert_eq!(d.validate([4;32],1),Err(Error::Corrupt));
  let before=bytes(&d,a);assert_eq!(d.search(1,&mut a,Cut::None),Err(Error::Corrupt));
  assert_eq!(bytes(&d,a),before);
 }
 #[test]fn admission_boundary_and_epoch_overflow(){
  for (initial,accepted) in [(f32::from_bits(REACH.to_bits()-1),false),(REACH,true)]{
   let mut d=Discovery::new([7;32],u64::MAX);let mut a=initial;
   let r=d.search(1,&mut a,Cut::None).unwrap();
   assert_eq!(r.stage==Stage::Active,accepted);
   assert_eq!(a,if accepted{initial-PRICE}else{initial});
   let before=bytes(&d,a);assert_eq!(d.enter_epoch(0),Err(Error::Corrupt));
   assert_eq!(bytes(&d,a),before);
  }
 }
}
