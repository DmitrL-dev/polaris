//! Native Image extension and data-only transitions. No Lease, body call, policy choice or ATP grant.
use super::{graph,intent_executor,port,self2_work};
use self2_work::job::{Job,Proposal};
use serde::{Serialize,Deserialize};
use serde_json::Value;
type R<T> = Result<T,String>;
fn need(ok:bool,why:&str)->R<()> {if ok {Ok(())} else {Err(format!("NATIVE_THINK: {why}"))}}
fn val<T:Serialize>(v:&T)->R<Value> {serde_json::to_value(v).map_err(|e|e.to_string())}
fn hash<T:Serialize>(v:&T)->R<String> {Ok(graph::GraphLife::checkpoint_hash(&self2_work::cbor(v)?))}
fn num(v:&Value,key:&str)->R<u64> {v[key].as_u64().ok_or_else(||format!("NATIVE_THINK: missing {key}"))}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Terms {pub fee_half:u32,pub max_atoms_per_interval:u64}
impl Terms {
    fn validate(&self)->R<()> {
        need(self.fee_half>0 && self.fee_half<=400 && self.max_atoms_per_interval>0
            && self.max_atoms_per_interval<=1_000_000,"terms bounds")
    }
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Execution {
    pub schema:String,pub terms_sha:String,pub proposal:Proposal,pub interval:graph::ThinkRecord,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LastPaid {
    pub cycle:usize,pub epoch:u64,pub operation:u64,pub previous_history:String,pub execution:Execution,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    pub schema:String,pub terms:Terms,pub job:Job,pub paid_fee_half:u64,pub last_paid:Option<LastPaid>,
}
impl State {
    pub fn new(job:Job,terms:Terms)->R<Self> {
        need(job.attempts.is_empty() && job.work.total()==0,"entry cannot invent paid attempts or free prior work")?;
        let s=Self{schema:"polaris-native-thinking-v1".into(),terms,job,paid_fee_half:0,last_paid:None};
        s.validate()?;Ok(s)
    }
    pub fn validate(&self)->R<()> {
        need(self.schema=="polaris-native-thinking-v1","state schema")?;
        self.terms.validate()?;self.job.validate()?;
        let paid=(self.job.attempts.len() as u64).checked_mul(u64::from(self.terms.fee_half)).ok_or("fee sum overflow")?;
        need(self.paid_fee_half==paid,"paid interval accounting")?;
        need(self.job.attempts.iter().all(|a|a.proposal.cap<=self.terms.max_atoms_per_interval),"historical cap")?;
        match (&self.last_paid,self.job.attempts.last()) {
            (None,None)=>{},
            (Some(p),Some(a))=>{
                let x=&p.execution;
                need(x.schema=="polaris-native-think-execution-v1" && x.terms_sha==hash(&self.terms)?
                    && x.proposal==a.proposal && x.interval.fee_half==self.terms.fee_half
                    && p.cycle==x.interval.to && x.interval.from.checked_add(1)==Some(p.cycle)
                    && p.epoch>0 && p.operation>0 && p.previous_history.len()==64,"last paid binding")?;
                let r=x.interval.receipt.as_ref().ok_or("native Think requires receipt")?;
                need(r.consumer_cycle==p.cycle && r.consumer_epoch==p.epoch
                    && r.receipt.source_cycle==x.interval.from && r.receipt.source_event_sha256==p.previous_history,
                    "last paid receipt binding")?;
            },
            _=>return Err("NATIVE_THINK: missing/unearned paid interval".into()),
        }
        Ok(())
    }
    pub fn validate_owner(&self,identity:[u8;32],epoch:u64,cycle:usize)->R<()> {
        self.validate()?;let b=self.job.binding();
        need(b.identity==identity && b.epoch>0 && b.epoch<=epoch && b.for_cycle>0
            && b.for_cycle-1<=cycle,"job owner/source")?;
        if let Some(p)=&self.last_paid {need(p.cycle<=cycle && p.epoch<=epoch,"paid interval from future")?;}
        Ok(())
    }
    pub fn execution(&self,proposal:Proposal,interval:graph::ThinkRecord)->R<Execution> {
        self.validate()?;
        let x=Execution{schema:"polaris-native-think-execution-v1".into(),terms_sha:hash(&self.terms)?,proposal,interval};
        self.check_execution(&x)?;Ok(x)
    }
    fn check_execution(&self,x:&Execution)->R<()> {
        need(x.schema=="polaris-native-think-execution-v1" && x.terms_sha==hash(&self.terms)?
            && x.interval.fee_half==self.terms.fee_half && x.proposal.cap<=self.terms.max_atoms_per_interval,
            "execution terms")?;
        self.job.reserve(&x.proposal)?;Ok(())
    }
}

/// Ordinary life preserves the whole job, including a queued paid slice. Only a Think interval reserves work.
pub(super) fn next_for_event(before:&Option<State>,event:&Value)->R<Option<State>> {
    if before.is_none() && event["execution_v1"]["think_v1"].is_null() {
        need(event["action"]!="Think","untyped Think")?;return Ok(None);
    }
    let x:intent_executor::Execution=serde_json::from_value(event["execution_v1"].clone()).map_err(|e|e.to_string())?;
    match (&before,&x.think_v1) {
        (None,None)=>Ok(None),
        (Some(b),None)=>{b.validate()?;need(event["action"]!="Think","untyped Think")?;Ok(Some(b.clone()))},
        (None,Some(_))=>Err("NATIVE_THINK: requires explicit opt-in Image".into()),
        (Some(b),Some(t))=>{
            b.validate()?;b.check_execution(t)?;
            need(event["action"]=="Think" && t.interval.to as u64==num(event,"cycle")?
                && t.interval.from.checked_add(1)==Some(t.interval.to),"interval cycle/action")?;
            let r=t.interval.receipt.as_ref().ok_or("native Think receipt missing")?;
            need(val(r)?==event["receipt_consumption"] && r.consumer_epoch==num(event,"epoch")?
                && r.receipt.source_event_sha256==event["previous_sha256"].as_str().ok_or("previous history")?,
                "interval receipt")?;
            let mut n=b.clone();n.job=b.job.reserve(&t.proposal)?;
            n.paid_fee_half=n.paid_fee_half.checked_add(u64::from(n.terms.fee_half)).ok_or("fee overflow")?;
            n.last_paid=Some(LastPaid{cycle:t.interval.to,epoch:num(event,"epoch")?,operation:num(event,"operation")?,
                previous_history:r.receipt.source_event_sha256.clone(),execution:t.clone()});
            n.validate()?;Ok(Some(n))
        },
    }
}

/// Existing intent validation calls this after checking common operation, ledger, endpoint and learner bindings.
pub(super) fn check_effect(before:&port::Endpoint,after:&port::Endpoint,event:&Value,
    x:&intent_executor::Execution,pre:f64,post:f64,final_atp:f64)->R<()> {
    let t=x.think_v1.as_ref().ok_or("missing typed Think")?;let r=&t.interval;
    need(x.profile==intent_executor::TIMED_PROFILE && t.schema=="polaris-native-think-execution-v1"
        && event["action"]=="Think" && x.proposal.is_none() && x.repair.is_none(),"exclusive timed Think")?;
    need(r.schema=="scurt1-open-perception-interval-v1" && r.base_half==2 && r.fee_half>0
        && r.fee_half<=400 && pre>1.0+f64::from(r.fee_half)/2.0,"living paid interval")?;
    need(x.fee as f64==f64::from(r.fee_half)/2.0 && final_atp==post-x.fee as f64
        && r.atp_before_bits==pre.to_bits() && r.atp_after_bits==final_atp.to_bits(),"single BASE and fee")?;
    need(r.to as u64==num(event,"cycle")? && r.from.checked_add(1)==Some(r.to)
        && val(before)?==val(after)? && event["dead"]==false,"Think endpoint/time/death")?;
    let c=r.receipt.as_ref().ok_or("Think cannot skip receipt")?;
    need(c.observation_delivered && c.consumer_cycle==r.to && c.consumer_epoch==num(event,"epoch")?
        && c.receipt.source_cycle==r.from && event["previous_sha256"]==c.receipt.source_event_sha256
        && val(c)?==event["receipt_consumption"] && r.hm_before_fee==r.hm_after_fee
        && r.hm_after_fee==x.hm_after_service,"Think receipt/fee learner")?;
    Ok(())
}

/// Saved graph validation: no world advance, receipt delivery, learner update or model calculation.
pub(super) fn validate_graph(prior:&graph::GraphLife,next:&graph::GraphLife,anchor:&graph::ReceiptAnchor,
    previous_event:&[u8],event:&Value)->R<()> {
    let x:intent_executor::Execution=serde_json::from_value(event["execution_v1"].clone()).map_err(|e|e.to_string())?;
    let t=x.think_v1.as_ref().ok_or("typed Think missing")?;
    prior.verify_think_transition(next,&t.interval)?;
    let c=t.interval.receipt.as_ref().ok_or("native Think receipt missing")?;
    next.validate_consumption(prior,anchor,previous_event,c)?;
    need(prior.lineage_flags()==next.lineage_flags(),"Think must not apply a recommendation implicitly")?;
    need(next.clock_profile()==prior.clock_profile(),"Think cannot change clock")?;
    Ok(())
}

#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) enum WorkMode {StopOnRetentionV1}
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settlement {
    pub schema:String,pub before_image_sha:String,pub before_state_sha:String,pub proposal:Proposal,pub output:Option<Vec<u8>>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub mode:Option<WorkMode>,
}
const SETTLE_PREFIX:&[u8]=b"NTHINK1 settlement ";
impl Settlement {
    pub fn new(before:&State,before_image_sha:String,output:Option<Vec<u8>>)->R<Self> {
        before.validate()?;let proposal=before.job.pending().ok_or("no queued work")?.proposal.clone();
        need(before_image_sha.len()==64 && before_image_sha.bytes().all(|c|c.is_ascii_hexdigit()),"settlement Image hash")?;
        Ok(Self{schema:"polaris-native-think-settlement-v1".into(),before_image_sha,before_state_sha:hash(before)?,proposal,output,mode:None})
    }
    pub fn bytes(&self)->R<Vec<u8>> {
        let mut b=SETTLE_PREFIX.to_vec();b.extend(self2_work::cbor(self)?);
        need(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"settlement invocation size")?;Ok(b)
    }
    pub fn parse(b:&[u8])->R<Option<Self>> {
        let Some(raw)=b.strip_prefix(SETTLE_PREFIX) else {return Ok(None)};
        need(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"settlement invocation size")?;
        let r:Self=self2_work::decode(raw)?;need(r.schema=="polaris-native-think-settlement-v1" && r.bytes()?==b,"settlement schema/canonical bytes")?;
        Ok(Some(r))
    }
    pub fn apply(&self,before:&State)->R<State> {
        before.validate()?;
        need(self.schema=="polaris-native-think-settlement-v1" && self.before_state_sha==hash(before)?,"settlement exact predecessor")?;
        let mut next=before.clone();next.job=match self.mode {
            None=>before.job.settle(&self.proposal,self.output.clone())?,
            Some(WorkMode::StopOnRetentionV1)=>before.job.settle_retaining(&self.proposal,self.output.clone())?,
        };
        next.validate()?;Ok(next)
    }
}
