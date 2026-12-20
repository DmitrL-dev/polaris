//! Prospective policy metadata. Serialized data never grants an owner capability.
use serde::{Deserialize,Serialize};
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Change {
 pub version:u8,
 pub activated_after:usize,
 pub previous_body:[u8;32],
 pub previous_history:[u8;32],
}
impl Change {
 pub fn new(at:usize,body:[u8;32],history:[u8;32])->Result<Self,String>{
  let out=Self{version:1,activated_after:at,previous_body:body,previous_history:history};
  out.validate(at,1,true,true)?;Ok(out)
 }
 pub fn validate(&self,cycle:usize,tariff:u32,paid:bool,niche:bool)->Result<(),String>{
  if self.version!=1||self.activated_after==0||self.activated_after>cycle
   ||self.previous_body==[0;32]||self.previous_history==[0;32]||tariff!=1||!paid||!niche {
   return Err("action budget version/boundary/profile".into());
  }
  Ok(())
 }
 pub fn active(&self,cycle:usize)->bool{cycle>self.activated_after}
 pub fn boundary(&self,cycle:usize,body:[u8;32],history:[u8;32])->Result<(),String>{
  if cycle!=self.activated_after||body!=self.previous_body||history!=self.previous_history{
   return Err("action budget boundary differs from history".into());
  }
  Ok(())
}
}
