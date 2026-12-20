//! Pure resource accounting. Not an owner capability, actuator, or ATP credit.
#[derive(Clone,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Supply { pub a:u64,pub b:u64,cap:u64,pub tick:u64,
    opening:u128,pub inflow:u128,pub taken:u128,pub spill:u128 }
impl Supply {
 pub fn admit(a:u64,cap:u64,tick:u64)->Result<Self,&'static str>{
  if a>cap{return Err("reserve exceeds cap")};Ok(Self{a,b:0,cap,tick,opening:a.into(),inflow:0,taken:0,spill:0})
 }
 pub fn balanced(&self)->bool{
  let left=self.opening.checked_add(self.inflow);
  let right=u128::from(self.a).checked_add(self.b.into()).and_then(|x|x.checked_add(self.taken)).and_then(|x|x.checked_add(self.spill));
  left.is_some()&&left==right
 }
 pub fn validate(&self,tick:u64,activated:u64)->Result<(),&'static str>{
  let elapsed=tick.checked_sub(activated).ok_or("supply activation in future")?;
  if self.cap!=100||self.a>100||self.b>100||self.opening>100||self.tick!=tick
   ||self.inflow!=u128::from(elapsed)*3||!self.balanced(){return Err("supply snapshot")}
  Ok(())
 }
 pub fn advance(&mut self,next:u64,amount:u64)->Result<(),&'static str>{
  if self.tick.checked_add(1)!=Some(next){return Err("stale or skipped tick")}
  let da=amount.min(self.cap-self.a);let rest=amount-da;let db=rest.min(self.cap-self.b);
  let inflow=self.inflow.checked_add(amount.into()).ok_or("inflow overflow")?;
  let spill=self.spill.checked_add((rest-db).into()).ok_or("spill overflow")?;
  // Every fallible check precedes the first mutation.
  self.a+=da;self.b+=db;self.inflow=inflow;self.spill=spill;self.tick=next;
  assert!(self.balanced());Ok(())
 }
 /// Bookkeeping only. Caller must separately enforce paid source/owner admission.
 pub fn withdraw(&mut self,source:u8,amount:u64)->Result<u64,&'static str>{
  let available=match source{0=>self.a,1=>self.b,_=>return Err("unknown source")};
  let actual=available.min(amount);let taken=self.taken.checked_add(actual.into()).ok_or("taken overflow")?;
  if source==0{self.a-=actual}else{self.b-=actual}self.taken=taken;assert!(self.balanced());Ok(actual)
 }
}
