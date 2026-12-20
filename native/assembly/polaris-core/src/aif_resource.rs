//! New source-only physiological parameter factor of the existing AIF.
//! Declared Beta prior is not actual support. No production sensor/activation.
use crate::internal_resource_choice::{Action,Need,Receipt,CommittedForAif};
use crate::internal_resource_choice::mechanics::{BinaryCertificate,ATTEMPT_COST_TICKS,TICKS_PER_ENERGY};
use crate::field_action_session::ExperienceChoiceReason;
use serde::{Deserialize,Serialize};
const MAX_EVIDENCE:usize=64;
const LAMBDA:f64=0.05;
const MI_TOLERANCE:f64=1e-12;

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StationaryContext {
    sensor_schema:u64,sensor_epoch:u64,source_schema:u64,context_id:[u8;32],
}
impl StationaryContext {
    /// Only this session-owned, non-deserializable view admits the new stationary
    /// component ecology. Binding metadata is not a prediction or hidden cue.
    #[cfg(feature = "resource-session-v1")]
    pub(crate) fn from_session_view(
        view: &crate::internal_resource_choice::resource_session::ResourceView,
    ) -> Self {
        Self { sensor_schema: view.sensor_schema(), sensor_epoch: view.epoch(),
            source_schema: view.source_schema(), context_id: view.binding_id() }
    }

    /// Explicit synthetic component admission, never a hidden-world observation.
    #[cfg(test)]
    pub(crate) fn component(id:u8)->Self {
        Self{sensor_schema:1,sensor_epoch:1,source_schema:1,context_id:[id;32]}
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CostBound {
    pub max_paid_attempts:u64,pub minimum_post_attempt_atp_ticks:u64,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct LocalCapabilities {pub idle:bool,pub absorption:bool}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum Error {Inactive,Identity,UnknownContext,Sequence,Capacity,Evidence,
    BudgetExhausted,PhysiologicalBoundary,NoCapability,Numerical,OutsideModel}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum Support {PriorOnly,Observed{successes:u64,failures:u64}}
#[derive(Clone,Debug,PartialEq)]
pub(crate) struct Decision {
    pub action:Action,pub reason:ExperienceChoiceReason,pub score:f64,
    pub support:Support,pub predicted_success:f64,
    pub extrinsic_request_minus_idle:f64,pub parameter_information_nats:f64,
    pub total_request_minus_idle:f64,pub epistemic_coefficient:f64,
}
#[derive(Clone)]
pub(crate) enum ResourceCertificate {
    Binary(BinaryCertificate),
    #[cfg(feature = "native-nonabsorbing-continuation-v1")]
    Nonabsorbing(crate::internal_resource_choice::mechanics::NonabsorbingCertificate),
}
impl From<BinaryCertificate> for ResourceCertificate {
    fn from(value: BinaryCertificate) -> Self { Self::Binary(value) }
}
#[cfg(feature = "native-nonabsorbing-continuation-v1")]
impl From<crate::internal_resource_choice::mechanics::NonabsorbingCertificate> for ResourceCertificate {
    fn from(value: crate::internal_resource_choice::mechanics::NonabsorbingCertificate) -> Self {
        Self::Nonabsorbing(value)
    }
}
impl ResourceCertificate {
    fn revision(&self) -> u64 { match self {
        Self::Binary(c) => c.revision(),
        #[cfg(feature = "native-nonabsorbing-continuation-v1")]
        Self::Nonabsorbing(c) => c.revision(),
    }}
    fn atp_ticks(&self) -> u64 { match self {
        Self::Binary(c) => c.atp_ticks(),
        #[cfg(feature = "native-nonabsorbing-continuation-v1")]
        Self::Nonabsorbing(c) => c.atp_ticks(),
    }}
    fn capacity_ticks(&self) -> u64 { match self {
        Self::Binary(c) => c.capacity_ticks(),
        #[cfg(feature = "native-nonabsorbing-continuation-v1")]
        Self::Nonabsorbing(c) => c.capacity_ticks(),
    }}
    fn validate_receipt(&self, receipt: &Receipt) -> Result<(), crate::internal_resource_choice::mechanics::Error> {
        match self {
            Self::Binary(c) => c.validate_receipt(receipt),
            #[cfg(feature = "native-nonabsorbing-continuation-v1")]
            Self::Nonabsorbing(c) => c.validate_receipt(receipt),
        }
    }
    fn is_nonabsorbing(&self) -> bool { match self {
        Self::Binary(_) => false,
        #[cfg(feature = "native-nonabsorbing-continuation-v1")]
        Self::Nonabsorbing(_) => true,
    }}
    fn validate_capabilities(&self, caps: LocalCapabilities) -> Result<(), Error> {
        if self.is_nonabsorbing() && (!caps.idle || caps.absorption) {
            return Err(Error::NoCapability);
        }
        Ok(())
    }
}
#[derive(Clone)]
pub(crate) struct PreparedResourceStep {
    pub context:StationaryContext,pub certificate:ResourceCertificate,
}
#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence {sequence:u64,need:Need,receipt:Receipt}
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResourceFactor {
    schema:u32,owner_key:String,context:StationaryContext,
    start_revision:u64,last_revision:u64,successes:u64,failures:u64,paid_attempts:u64,
    cost_bound:CostBound,evidence:Vec<Evidence>,
    #[serde(skip)] active:bool,
}
impl ResourceFactor {
    pub(crate) fn prepare(owner_key:String,revision:u64,context:StationaryContext,
        cost_bound:CostBound)->Result<Self,Error> {
        if cost_bound.max_paid_attempts==0 || cost_bound.max_paid_attempts>MAX_EVIDENCE as u64
            || cost_bound.minimum_post_attempt_atp_ticks>2048*TICKS_PER_ENERGY {
            return Err(Error::BudgetExhausted);
        }
        Ok(Self{schema:1,owner_key,context,start_revision:revision,last_revision:revision,
            successes:0,failures:0,paid_attempts:0,cost_bound,evidence:Vec::new(),active:true})
    }
    pub(crate) fn active(&self)->bool {self.active}
    /// Exact validated wire bytes under a live canonical store Lease. This is
    /// state reactivation, not a learner event; counts/cursor/evidence stay exact.
    #[cfg(feature="native-resource-restart-v1")]
    pub(crate) fn resume_under_permit(mut self,
        permit:&crate::internal_resource_choice::resource_session::resource_owner_session::paid_repair::restart::ResumePermit<'_>)
        ->Result<Self,Error> {
        let bytes=serde_json::to_vec(&self).map_err(|_|Error::Evidence)?;
        if self.active || !permit.allows_factor(&bytes) {return Err(Error::Identity);}
        self.active=true;Ok(self)
    }
    pub(crate) fn observation_count(&self)->usize {self.evidence.len()}
    /// Read-only admission of an actual borrowed owner's completed boundary.
    /// No prospective physiology/certificate, allocation, reset or RNG draw.
    /// The next native call may leave the binary domain; only its actual result
    /// can be certified by full_batch_certificate afterwards.
    #[cfg(feature = "native-resource-episode-v1")]
    pub(crate) fn validate_owner_boundary(&self, owner:&str, revision:u64,
        context:&StationaryContext, bound:CostBound)->Result<(u64,u64,u64),Error> {
        if !self.active || self.schema!=1 {return Err(Error::Inactive);}
        if self.owner_key!=owner {return Err(Error::Identity);}
        if self.context!=*context {return Err(Error::UnknownContext);}
        if self.cost_bound!=bound || self.start_revision!=0 || self.last_revision!=revision
            || self.evidence.len()>MAX_EVIDENCE || self.evidence.len() as u64!=revision
            || self.successes.checked_add(self.failures)!=Some(self.paid_attempts)
            || self.paid_attempts>revision || self.paid_attempts>bound.max_paid_attempts {
            return Err(Error::Evidence);
        }
        Ok((self.successes,self.failures,self.paid_attempts))
    }
    /// Bounded inactive-wire validation only. This confers no activation or
    /// receipt authority; the session must still replay every genuine effect.
    #[cfg(feature = "resource-session-v1")]
    pub(crate) fn validate_session_snapshot(&self,owner:&str,context:&StationaryContext,
        bound:CostBound,revision:u64)->Result<(),Error> {
        if self.active || self.schema!=1 || self.owner_key!=owner || self.context!=*context
            || self.cost_bound!=bound || self.start_revision!=0 || self.last_revision!=revision
            || self.evidence.len()>MAX_EVIDENCE || self.evidence.len() as u64!=revision
            || self.successes.checked_add(self.failures)!=Some(self.paid_attempts)
            || self.paid_attempts>revision || self.paid_attempts>bound.max_paid_attempts
            || bound.max_paid_attempts==0 || bound.max_paid_attempts>MAX_EVIDENCE as u64
            || bound.minimum_post_attempt_atp_ticks>2048*TICKS_PER_ENERGY {
            return Err(Error::Evidence);
        }
        let(mut successes,mut failures)=(0_u64,0_u64);
        for(index,e) in self.evidence.iter().enumerate() {
            if e.sequence!=index as u64+1 || e.receipt.revision_before!=index as u64
                || e.receipt.revision_after!=e.sequence {return Err(Error::Evidence);}
            match e.receipt.action {
                Action::Idle if e.receipt.actual_cost_ticks==0
                    && e.receipt.actual_received_ticks==0=>{},
                Action::RequestLocalAbsorption if e.receipt.actual_cost_ticks==ATTEMPT_COST_TICKS=>{
                    if e.receipt.actual_received_ticks==10*TICKS_PER_ENERGY {successes+=1;}
                    else if e.receipt.actual_received_ticks==0 {failures+=1;}
                    else {return Err(Error::Evidence);}
                },
                _=>return Err(Error::Evidence),
            }
        }
        if(successes,failures)!=(self.successes,self.failures){return Err(Error::Evidence);}
        Ok(())
    }
    fn validate_query(&self,owner:&str,revision:u64,step:&PreparedResourceStep)->Result<(),Error> {
        if !self.active || self.schema!=1 {return Err(Error::Inactive);}
        if owner!=self.owner_key {return Err(Error::Identity);}
        if step.context!=self.context {return Err(Error::UnknownContext);}
        if revision!=self.last_revision || step.certificate.revision()!=revision
            || self.last_revision.checked_sub(self.start_revision)!=Some(self.evidence.len() as u64)
            || self.successes+self.failures!=self.paid_attempts {return Err(Error::Sequence);}
        if step.certificate.is_nonabsorbing() {
            if self.paid_attempts>self.cost_bound.max_paid_attempts {return Err(Error::BudgetExhausted);}
            if step.certificate.atp_ticks()<self.cost_bound.minimum_post_attempt_atp_ticks {
                return Err(Error::PhysiologicalBoundary);
            }
        } else {
            if self.paid_attempts>=self.cost_bound.max_paid_attempts {return Err(Error::BudgetExhausted);}
            if step.certificate.atp_ticks().checked_sub(ATTEMPT_COST_TICKS)
                .is_none_or(|x|x<self.cost_bound.minimum_post_attempt_atp_ticks) {
                return Err(Error::PhysiologicalBoundary);
            }
        }
        Ok(())
    }

    /// Inactive wire data must match the entire canonical completed history.
    /// This validates data only: no activation, effect replay or learner update.
    #[cfg(feature = "native-resource-restart-v1")]
    pub(crate) fn validate_restart_history(&self, owner:&str, context:&StationaryContext,
        bound:CostBound, history:&[(Need,Receipt)])->Result<(),Error> {
        self.validate_session_snapshot(owner,context,bound,history.len() as u64)?;
        for (e,(need,receipt)) in self.evidence.iter().zip(history) {
            if e.need!=*need || e.receipt!=*receipt {return Err(Error::Evidence);}
        }
        Ok(())
    }
    pub(crate) fn preflight(&mut self,owner:&str,revision:u64,step:&PreparedResourceStep)->Result<(),Error> {
        self.validate_query(owner,revision,step)?;
        if self.evidence.len()>=MAX_EVIDENCE {return Err(Error::Capacity);}
        self.evidence.try_reserve(1).map_err(|_|Error::Capacity)
    }
    pub(crate) fn decide(&self,owner:&str,revision:u64,step:&PreparedResourceStep,
        caps:LocalCapabilities,tie:u64,epistemic:bool)->Result<Decision,Error> {
        self.validate_query(owner,revision,step)?;
        step.certificate.validate_capabilities(caps)?;
        decision_from_counts(self.successes,self.failures,caps,tie,epistemic)
    }
    /// A read-only projection from a genuine earlier PREFIX. No cursor rewriting.
    pub(crate) fn previous_model_control(&self,previous:&Self,owner:&str,revision:u64,
        step:&PreparedResourceStep,caps:LocalCapabilities,tie:u64)->Result<Decision,Error> {
        self.validate_query(owner,revision,step)?;
        step.certificate.validate_capabilities(caps)?;
        if !previous.active || previous.schema!=self.schema || previous.owner_key!=self.owner_key
            || previous.context!=self.context || previous.start_revision!=self.start_revision
            || previous.last_revision>self.last_revision
            || previous.last_revision.checked_sub(previous.start_revision)!=Some(previous.evidence.len() as u64)
            || !self.evidence.starts_with(&previous.evidence) {return Err(Error::Evidence);}
        decision_from_counts(previous.successes,previous.failures,caps,tie,true)
    }
    pub(crate) fn observe_committed(&mut self,event:CommittedForAif<'_>)->Result<(),Error> {
        let(owner,sequence,need,step,receipt)=event.parts();
        self.validate_query(owner,receipt.revision_before,step)?;
        if sequence!=self.last_revision.checked_add(1).ok_or(Error::Sequence)?
            || receipt.revision_after!=sequence {return Err(Error::Sequence);}
        if self.evidence.len()>=MAX_EVIDENCE || self.evidence.capacity()<=self.evidence.len() {
            return Err(Error::Capacity);
        }
        step.certificate.validate_receipt(receipt).map_err(|_|Error::Evidence)?;
        if need.atp_ticks!=step.certificate.atp_ticks() || need.capacity_ticks!=step.certificate.capacity_ticks()
            || need.deficit_ticks!=need.capacity_ticks-need.atp_ticks
            || need.desired_net_ticks!=(need.deficit_ticks as i64).min(9*TICKS_PER_ENERGY as i64) {
            return Err(Error::Evidence);
        }
        if receipt.action==Action::RequestLocalAbsorption {
            if receipt.actual_received_ticks==10*TICKS_PER_ENERGY {self.successes+=1;}
            else if receipt.actual_received_ticks==0 {self.failures+=1;}
            else {return Err(Error::OutsideModel);}
            self.paid_attempts+=1;
        }
        self.evidence.push(Evidence{sequence,need,receipt:*receipt});self.last_revision=sequence;
        Ok(())
    }
}
fn decision_from_counts(s:u64,f:u64,caps:LocalCapabilities,tie:u64,epistemic:bool)->Result<Decision,Error> {
    if !caps.idle && !caps.absorption {return Err(Error::NoCapability);}
    let(p,mi)=beta_information(s,f)?;
    let extrinsic=LAMBDA*(1.0-10.0*p);let eta=if epistemic{1.0}else{0.0};let total=extrinsic-eta*mi;
    let action=match(caps.idle,caps.absorption) {
        (true,false)=>Action::Idle,(false,true)=>Action::RequestLocalAbsorption,
        (true,true)=>if total<0.0 {Action::RequestLocalAbsorption} else if total>0.0 {Action::Idle}
            else if tie&1==0 {Action::Idle} else {Action::RequestLocalAbsorption},
        _=>return Err(Error::NoCapability),
    };
    let support=if s+f==0 {Support::PriorOnly}else{Support::Observed{successes:s,failures:f}};
    Ok(Decision{action,reason:if s+f==0 {ExperienceChoiceReason::AifParameterPrior}
            else{ExperienceChoiceReason::AifParameterPosterior},
        score:if action==Action::Idle{0.0}else{total},support,predicted_success:p,
        extrinsic_request_minus_idle:extrinsic,parameter_information_nats:mi,
        total_request_minus_idle:total,epistemic_coefficient:eta})
}
/// I(theta; effect). Receipt metadata, cycle, identity and irreducible noise are not novelty.
fn beta_information(s:u64,f:u64)->Result<(f64,f64),Error> {
    if s.checked_add(f).is_none_or(|n|n>MAX_EVIDENCE as u64){return Err(Error::Capacity);}
    let a=s+1;let b=f+1;let total=a+b;let p=a as f64/total as f64;
    let h=-p*p.ln()-(1.0-p)*(1.0-p).ln();
    let mi=h+p*harmonic(a)+(1.0-p)*harmonic(b)-harmonic(total);
    if !mi.is_finite() || mi< -MI_TOLERANCE || mi>h+MI_TOLERANCE {return Err(Error::Numerical);}
    Ok((p,mi.max(0.0)))
}
fn harmonic(n:u64)->f64 {(1..=n).map(|k|1.0/k as f64).sum()}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn prior_is_declared_not_observed_support() {
        let d=decision_from_counts(0,0,LocalCapabilities{idle:true,absorption:true},0,true).unwrap();
        assert_eq!(d.support,Support::PriorOnly);assert_eq!(d.predicted_success,0.5);
        assert!((d.parameter_information_nats-(2.0_f64.ln()-0.5)).abs()<1e-12);
    }
    #[test] fn parameter_mi_decays_at_fixed_predictive_mean() {
        let(p,i)=beta_information(0,13).unwrap();let(q,j)=beta_information(1,27).unwrap();
        assert_eq!(p,q);assert!(j<i);let cost=LAMBDA*(1.0-10.0*p);
        assert!(cost>0.0 && cost-i<0.0 && cost-j>0.0);
    }
    #[test] fn uncertainty_differs_from_aleatoric_entropy() {
        let(p,i)=beta_information(1,1).unwrap();let(q,j)=beta_information(20,20).unwrap();
        assert_eq!(p,q);assert!(i>j);assert!((i-(2.0_f64.ln()-7.0/12.0)).abs()<1e-12);
        // The known-theta limit I=H-H=0 is illustrative algebra only. This
        // component implements finite Beta posteriors, not a known-theta mode.
    }
}
