//! Canonical bounded tag state; no clearing, defaulting, or synthetic authority.
use super::*;
use std::collections::BTreeSet;
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TaggerSnapshot {
    version:u32,
    tags:Vec<(usize,usize,Tag)>,
    total_tagged:u64,total_captured:u64,total_evaporated:u64,
    last_captures:Vec<Capture>,
}
impl TaggerSnapshot {
    pub(crate) fn validate(&self,dim:usize,cycle:usize)->Result<(),String>{
        if self.version!=1||dim==0||dim>2048||self.tags.len()>MAX_ACTIVE_TAGS||self.last_captures.len()>MAX_ACTIVE_TAGS {
            return Err("tag snapshot version/dimensions/capacity".into());
        }
        let mut previous=None;
        for (i,j,t) in &self.tags {
            if *i>=dim||*j>=dim||previous.is_some_and(|p|p>=(*i,*j))
                ||!t.intensity.is_finite()||!(TAG_PRUNE_THRESHOLD..=TAG_INITIAL).contains(&t.intensity)
                ||t.set_cycle>cycle||cycle-t.set_cycle>CAPTURE_WINDOW {
                return Err("invalid, duplicate, expired or noncanonical active tag".into());
            }
            previous=Some((*i,*j));
        }
        let mut captures=BTreeSet::new();
        for c in &self.last_captures {
            if c.i>=dim||c.j>=dim||!captures.insert((c.i,c.j))||!c.strength.is_finite()||c.strength<0.0||c.captured_cycle>cycle {
                return Err("invalid retained capture".into());
            }
        }
        let accounted=self.total_captured.checked_add(self.total_evaporated)
            .and_then(|n|n.checked_add(self.tags.len() as u64)).ok_or("tag accounting overflow")?;
        if accounted>self.total_tagged||self.last_captures.len() as u64>self.total_captured {
            return Err("inconsistent tag counters".into());
        }
        Ok(())
    }
}
impl SynapticTagger {
    pub(crate) fn export_snapshot(&self,dim:usize,cycle:usize)->Result<TaggerSnapshot,String>{
        let mut tags:Vec<_>=self.tags.iter().map(|(&(i,j),t)|(i,j,t.clone())).collect();
        tags.sort_by_key(|(i,j,_)|(*i,*j));
        let dto=TaggerSnapshot{version:1,tags,total_tagged:self.total_tagged,total_captured:self.total_captured,
            total_evaporated:self.total_evaporated,last_captures:self.last_captures.clone()};
        dto.validate(dim,cycle)?;Ok(dto)
    }
    pub(crate) fn restore_snapshot(dto:TaggerSnapshot,dim:usize,cycle:usize)->Result<Self,String>{
        dto.validate(dim,cycle)?;
        Ok(Self{tags:dto.tags.into_iter().map(|(i,j,t)|((i,j),t)).collect(),total_tagged:dto.total_tagged,
            total_captured:dto.total_captured,total_evaporated:dto.total_evaporated,last_captures:dto.last_captures,
            #[cfg(feature="c1-replay-v1")]
            c1_origin:super::c1_checkpoint::C1TaggerOrigin::Unproven})
    }
}
#[cfg(test)]
pub(crate) fn restart_fixtures()->Result<serde_json::Value,String>{
    let mut t=SynapticTagger::new();t.tag(3,2,TagReason::Pain,5);t.tag(1,2,TagReason::Eureka,5);t.tick(6);
    let original=t.export_snapshot(8,6)?;let restored=SynapticTagger::restore_snapshot(original.clone(),8,6)?;
    let mut checks=Vec::new();let mut check=|n:&str,b:bool|->Result<(),String>{if !b{return Err(format!("tag restart fixture {n}"));}checks.push(n.to_owned());Ok(())};
    check("nonempty_tags_preserved",restored.active_tag_count()==2&&serde_json::to_value(&original).map_err(|e|e.to_string())?==serde_json::to_value(restored.export_snapshot(8,6)?).map_err(|e|e.to_string())?)?;
    check("canonical_tag_order",original.tags[0].0==1&&original.tags[1].0==3)?;
    let mut bad=original.clone();bad.tags.push(bad.tags[0].clone());check("duplicate_tags_rejected",SynapticTagger::restore_snapshot(bad,8,6).is_err())?;
    let mut bad=original.clone();bad.tags[0].0=8;check("out_of_range_tags_rejected",bad.validate(8,6).is_err())?;
    let mut bad=original.clone();bad.tags[0].2.intensity=f32::NAN;check("nonfinite_tag_rejected",bad.validate(8,6).is_err())?;
    let mut bad=original.clone();bad.tags[0].2.set_cycle=7;check("future_tag_rejected",bad.validate(8,6).is_err())?;
    let mut bad=original.clone();bad.total_tagged=0;check("counter_inflation_rejected",bad.validate(8,6).is_err())?;
    t.fire_capture(6,1.0);let captured=t.export_snapshot(8,6)?;
    check("captures_and_lifetime_preserved",SynapticTagger::restore_snapshot(captured,8,6)?.last_captures().len()==2)?;
    check("expired_active_tags_rejected",original.validate(8,206).is_err())?;
    Ok(serde_json::json!({"schema":"TaggerRestartFixturesV1","passed":checks.len(),"failed":0,"checks":checks,"native_calls":0,"new_owners":0}))
}
