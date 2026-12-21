//! Canonical completed CPU timing state. Pending process-local spans are rejected.
use super::*;
use std::collections::BTreeMap;
#[derive(Clone,Serialize,Deserialize,PartialEq,Eq)]
#[serde(deny_unknown_fields)]
struct Wide { hi:u64,lo:u64 }
impl Wide {fn from(n:u128)->Self{Self{hi:(n>>64)as u64,lo:n as u64}}fn get(&self)->u128{((self.hi as u128)<<64)|self.lo as u128}}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Stats {samples:Vec<u64>,total_ns:u64,n_samples:u64}
impl Stats {
 fn from(s:&PhaseStats)->Self{Self{samples:s.samples.iter().copied().collect(),total_ns:s.total_ns,n_samples:s.n_samples}}
 fn validate(&self)->Result<(),String>{
  let sum=self.samples.iter().map(|&n|n as u128).sum::<u128>().min(u64::MAX as u128)as u64;
  if self.samples.len()>HISTORY_LEN||self.samples.len()!=self.n_samples.min(HISTORY_LEN as u64)as usize||self.total_ns<sum
   ||(self.n_samples<=HISTORY_LEN as u64&&self.total_ns!=sum)
   ||(self.n_samples==0&&self.total_ns!=0){return Err("invalid invocation statistics".into());}Ok(())
 }
 fn into_stats(self)->PhaseStats{PhaseStats{samples:self.samples.into(),total_ns:self.total_ns,n_samples:self.n_samples}}
}
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SensorSnapshot {
 version:u32,phases:Vec<(CyclePhase,Stats)>,kernel_stats:Vec<(String,Stats)>,
 total_cycles:u64,best_cycle_ns:u64,context:Option<CostContext>,epoch:u64,epoch_exhausted:bool,
 raw:Vec<CycleCostReceipt>,comparable:Vec<CycleCostReceipt>,
 phase_sums:[Wide;PHASE_COUNT],kernel_sums:Vec<(String,Wide)>,total_sum:Wide,
 abandoned_cycles:u64,dropped_kernel_calls:u64,
}
fn name_ok(n:&str)->bool{n.len()<=MAX_KERNEL_NAME_BYTES}
fn context_ok(c:&CostContext)->Result<(),String>{
 if c.dense_model_dim>2048||c.execution_profile!=0{return Err("unsupported sensor CPU context".into());}
 if let Some(f)=&c.field{
  let shapes=[f.grid_shape.0,f.grid_shape.1,f.grid_shape.2,f.percept_filter_shape.0,f.percept_filter_shape.1,f.percept_filter_shape.2,
   f.perception_shape.0,f.perception_shape.1,f.update_shape.0,f.update_shape.1];
  if f.dimensions.iter().chain(shapes.iter()).any(|&n|n>8192)||f.settle_steps>4096||!(1..=256).contains(&f.microcycles)
   ||[f.input_gain_bits,f.firing_rate_bits,f.norm_target_bits,f.anchor_beta_bits,f.composition_gain_bits,f.leak_rate_bits].iter().any(|&b|!f32::from_bits(b).is_finite())
   ||f.composition_shapes.is_some_and(|s|s.iter().any(|&(a,b)|a>8192||b>8192)){
   return Err("invalid field cost context".into());
  }
 }Ok(())
}
fn receipt_ok(r:&CycleCostReceipt,total:u64,epoch:u64)->Result<(),String>{
 context_ok(&r.entry_context)?;context_ok(&r.exit_context)?;if let Some(c)=&r.field_forward_context{context_ok(c)?;}
 let sum=r.phase_ns.iter().map(|&n|n as u128).sum::<u128>();
 let instrumented=sum.min(u64::MAX as u128)as u64;
 let remainder=r.whole_wall_ns.and_then(|w|w.checked_sub(instrumented));
 if r.cycle==0||r.cycle>total||r.epoch==0||r.epoch>epoch||r.kernel_ns.len()>MAX_KERNELS
  ||r.instrumented_wall_ns!=instrumented||r.uninstrumented_wall_ns!=remainder
  ||r.invalid_wall_envelope!=(r.whole_wall_ns.is_some()&&remainder.is_none())
  ||(sum>u64::MAX as u128&&!r.measurement_saturated)
  ||(r.entry_context!=r.exit_context&&!r.mixed_configuration)
  ||(r.comparable&&(r.mixed_configuration||r.invalid_wall_envelope||r.measurement_saturated))
  ||r.phase_ns.iter().zip(r.phase_calls).any(|(&n,c)|n>0&&c==0){return Err("invalid completed cost receipt".into());}
 let mut prior=None;for (name,_)in &r.kernel_ns{
  if !name_ok(name)||prior.is_some_and(|p:&String|p>=name){return Err("duplicate/noncanonical receipt kernel".into());}prior=Some(name);
 }Ok(())
}
fn canonical_receipt(r:&CycleCostReceipt)->CycleCostReceipt{let mut r=r.clone();r.kernel_ns.sort_by(|a,b|a.0.cmp(&b.0));r}
impl SensorSnapshot {
 pub(crate) fn validate(&self)->Result<(),String>{
  if self.version!=1||self.phases.len()!=PHASE_COUNT||self.kernel_stats.len()>MAX_KERNELS||self.kernel_sums.len()>MAX_KERNELS
   ||self.raw.len()>HISTORY_LEN||self.comparable.len()>HISTORY_LEN||self.total_cycles==u64::MAX
   ||self.raw.len()!=self.total_cycles.min(HISTORY_LEN as u64)as usize
   ||self.epoch_exhausted&&self.epoch!=u64::MAX{return Err("sensor version/capacity/clock bounds".into());}
  for (i,(phase,stats))in self.phases.iter().enumerate(){if phase.index()!=i{return Err("noncanonical sensor phases".into());}stats.validate()?;}
  let mut kernel_names=BTreeMap::new();let mut previous=None;
  for (n,s)in &self.kernel_stats{if !name_ok(n)||previous.is_some_and(|p:&String|p>=n){return Err("duplicate/noncanonical kernel stats".into());}s.validate()?;kernel_names.insert(n.clone(),());previous=Some(n);}
  if let Some(c)=&self.context{context_ok(c)?;}else if self.epoch!=0||self.total_cycles!=0{return Err("sensor context missing".into());}
  let mut previous=0;let mut previous_epoch=0;
  for r in &self.raw{receipt_ok(r,self.total_cycles,self.epoch)?;
   if r.cycle<=previous||r.epoch<previous_epoch{return Err("cost receipt order".into());}previous=r.cycle;previous_epoch=r.epoch;
   if r.kernel_ns.iter().any(|(n,_)|!kernel_names.contains_key(n)){return Err("kernel receipt without statistics".into());}
  }
  if self.raw.last().is_some_and(|r|r.cycle!=self.total_cycles){return Err("sensor tail cycle mismatch".into());}
  let expected:Vec<_>=self.raw.iter().filter(|r|r.epoch==self.epoch&&r.comparable).cloned().collect();
  if expected!=self.comparable{return Err("comparable window does not match completed history".into());}
  let mut phases=[0u128;PHASE_COUNT];let mut kernels:BTreeMap<String,u128>=BTreeMap::new();let mut total=0u128;let mut positive_min=u64::MAX;
  for r in &self.comparable{
   if self.context.as_ref()!=Some(&r.exit_context)||r.entry_context!=r.exit_context{return Err("comparable context mismatch".into());}
   for (s,n)in phases.iter_mut().zip(r.phase_ns){*s+=n as u128;}
   total+=r.instrumented_wall_ns as u128;if r.instrumented_wall_ns>0{positive_min=positive_min.min(r.instrumented_wall_ns);}
   for (n,v)in &r.kernel_ns{*kernels.entry(n.clone()).or_default()+=*v as u128;}
  }
  if self.phase_sums.iter().zip(phases).any(|(a,b)|a.get()!=b)||self.total_sum.get()!=total{return Err("inflated/inconsistent sensor sums".into());}
  let mut previous=None;
  for (n,v)in &self.kernel_sums{
   if !kernel_names.contains_key(n)||previous.is_some_and(|p:&String|p>=n)||v.get()!=kernels.remove(n).unwrap_or(0){return Err("invalid canonical kernel sum".into());}previous=Some(n);
  }
  if !kernels.is_empty(){return Err("missing kernel sums".into());}
  // When the entire current epoch is retained, its best is independently
  // derivable. For an older evicted prefix, retain the historical best with
  // the necessary bound rather than inventing a replacement from this window.
  let full_epoch=self.raw.first().is_none_or(|r|r.cycle==1||r.epoch<self.epoch);
  if full_epoch&&self.best_cycle_ns!=positive_min{return Err("best cycle differs from complete epoch history".into());}
  if self.best_cycle_ns==0||(positive_min!=u64::MAX&&self.best_cycle_ns>positive_min)
   ||(self.comparable.is_empty()&&self.best_cycle_ns!=u64::MAX){return Err("invalid historic best cycle".into());}
  Ok(())
 }
}
impl SubstrateSensor {
 pub(crate) fn export_snapshot(&self)->Result<SensorSnapshot,String>{
  let r=&self.runtime;
  if r.active.is_some()||r.last_observed.is_some()||r.field_forward_context.is_some()||r.mixed||r.pending_saturated
   ||r.pending_ns.iter().chain(r.pending_calls.iter()).any(|&n|n!=0)||!r.pending_kernels.is_empty(){return Err("sensor has pending/in-flight cost state".into());}
  let mut ks:Vec<_>=self.kernel_stats.iter().map(|(n,s)|(n.clone(),Stats::from(s))).collect();ks.sort_by(|a,b|a.0.cmp(&b.0));
  let mut sums:Vec<_>=r.kernel_sums.iter().map(|(n,&v)|(n.clone(),Wide::from(v))).collect();sums.sort_by(|a,b|a.0.cmp(&b.0));
  let phases=CyclePhase::all().into_iter().map(|p|self.phases.get(&p).map(|s|(p,Stats::from(s))).ok_or("missing sensor phase")).collect::<Result<Vec<_>,_>>()?;
  let s=SensorSnapshot{version:1,phases,kernel_stats:ks,total_cycles:self.total_cycles,best_cycle_ns:self.best_cycle_ns,
   context:r.context.clone(),epoch:r.epoch,epoch_exhausted:r.epoch_exhausted,raw:r.raw.iter().map(canonical_receipt).collect(),
   comparable:r.comparable.iter().map(canonical_receipt).collect(),phase_sums:std::array::from_fn(|i|Wide::from(r.phase_sums[i])),kernel_sums:sums,total_sum:Wide::from(r.total_sum),
   abandoned_cycles:r.abandoned_cycles,dropped_kernel_calls:r.dropped_kernel_calls};s.validate()?;Ok(s)
 }
 pub(crate) fn restore_snapshot(s:SensorSnapshot)->Result<Self,String>{
  s.validate()?;
  Ok(Self{phases:s.phases.into_iter().map(|(p,s)|(p,s.into_stats())).collect(),total_cycles:s.total_cycles,best_cycle_ns:s.best_cycle_ns,
   kernel_stats:s.kernel_stats.into_iter().map(|(n,s)|(n,s.into_stats())).collect(),runtime:RuntimeCosts{
    context:s.context,epoch:s.epoch,epoch_exhausted:s.epoch_exhausted,raw:s.raw.into(),comparable:s.comparable.into(),
    phase_sums:std::array::from_fn(|i|s.phase_sums[i].get()),kernel_sums:s.kernel_sums.into_iter().map(|(n,v)|(n,v.get())).collect(),total_sum:s.total_sum.get(),
    abandoned_cycles:s.abandoned_cycles,dropped_kernel_calls:s.dropped_kernel_calls,..RuntimeCosts::default()}})
 }
}
#[cfg(test)]
pub(crate) fn restart_fixtures()->Result<serde_json::Value,String>{
 let mut s=SubstrateSensor::new();let c=CostContext{dense_model_dim:8,..CostContext::default()};
 s.begin_cycle(c.clone());s.record(CyclePhase::Forward,20);s.record_kernel("kernel",7);s.end_cycle_with_wall(30,c.clone());
 s.begin_cycle(c.clone());s.record(CyclePhase::Forward,40);s.end_cycle_with_wall(50,c.clone());
 let dto=s.export_snapshot()?;let restored=SubstrateSensor::restore_snapshot(dto.clone())?;
 let mut checks=Vec::new();let mut check=|n:&str,b:bool|->Result<(),String>{if !b{return Err(format!("sensor restart fixture {n}"));}checks.push(n.to_owned());Ok(())};
 check("completed_runtime_roundtrip",serde_json::to_value(&dto).map_err(|e|e.to_string())?==serde_json::to_value(restored.export_snapshot()?).map_err(|e|e.to_string())?)?;
 check("slowdown_and_history_preserved",s.compute_overhead_ratio().to_bits()==restored.compute_overhead_ratio().to_bits()&&restored.completed_receipts().len()==2)?;
 let mut bad=dto.clone();bad.total_sum=Wide::from(61);check("inflated_sum_rejected",bad.validate().is_err())?;
 let mut bad=dto.clone();bad.best_cycle_ns=1;check("fabricated_best_rejected",bad.validate().is_err())?;
 let mut bad=dto.clone();bad.phases[0].1.total_ns+=1;check("inflated_invocation_total_rejected",bad.validate().is_err())?;
 let mut bad=dto.clone();bad.kernel_stats.push(bad.kernel_stats[0].clone());check("duplicate_kernel_rejected",bad.validate().is_err())?;
 let mut bad=dto.clone();bad.raw[1].cycle=1;check("replayed_receipt_rejected",bad.validate().is_err())?;
 let mut bad=dto.clone();bad.comparable.clear();check("missing_comparable_history_rejected",bad.validate().is_err())?;
 let mut bad=dto.clone();bad.raw[0].instrumented_wall_ns=21;check("receipt_sum_mismatch_rejected",bad.validate().is_err())?;
 s.begin_cycle(c);check("inflight_sensor_rejected",s.export_snapshot().is_err())?;
 check("empty_sensor_supported",SubstrateSensor::new().export_snapshot().is_ok())?;
 Ok(serde_json::json!({"schema":"SensorRestartFixturesV1","passed":checks.len(),"failed":0,"checks":checks,"native_calls":0,"new_owners":0}))
}
