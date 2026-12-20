//! Cooperative Self2 work cursor. This module produces recommendations, never execution authority.
use super::{cbor,decode,graph,hash,intent_executor,need,port,sample_row,R,SampleRow};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub source_event:String,pub source_body:String,pub source_graph:String,pub previous_history:String,pub endpoint_sha:String,
    pub identity:[u8;32],pub epoch:u64,pub operation:u64,pub index:usize,
    pub for_cycle:usize,pub generation3:bool,
}
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {pub prepare:u64,pub model_attempt:u64,pub score:u64,pub finish:u64}
impl Work {
    pub fn total(self)->u64 {self.prepare+self.model_attempt+self.score+self.finish}
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Active {img:graph::GraphLife,ep:port::Endpoint,h:f64,draws:Vec<f64>,di:usize,operation:u64}
#[derive(Clone,Debug,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    pub flags:[bool;3],pub change:Option<Value>,pub means_bits:Vec<([bool;3],u64)>,
    pub trace:Vec<SampleRow>,pub model_attempts:u64,
}

#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionProof {
    pub schema:String,pub source:Binding,pub cursor_sha:String,pub work:Work,
    pub bound:super::bound::Bound,
}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cursor {
    schema:String,binding:Binding,source:graph::GraphLife,endpoint:port::Endpoint,
    source_witness:String,endpoint_witness:String,end:usize,current:[bool;3],
    i:usize,j:usize,sum:f64,means:Vec<([bool;3],f64)>,trace:Vec<SampleRow>,
    active:Option<Active>,work:Work,outcome:Option<Outcome>,failure:Option<String>,
}
impl Cursor {
    /// Does not fabricate a completed Outcome or reset spent work. A proof is data, not authority.
    pub fn retention_proof(&self)->R<Option<RetentionProof>> {
        self.validate()?;
        let Some(bound)=super::bound::retention(&self.means,self.current,self.source.self2_sample_upper()?)? else{return Ok(None)};
        Ok(Some(RetentionProof{schema:"self2-retention-proof-v1".into(),source:self.binding.clone(),
            cursor_sha:hash(&self.encode()?),work:self.work,bound}))
    }
    pub fn completed_samples(&self)->&[SampleRow] {&self.trace}
    pub fn completed_means_bits(&self)->Vec<([bool;3],u64)> {self.means.iter().map(|(f,x)|(*f,x.to_bits())).collect()}
    pub fn verify_retention(bytes:&[u8],expected_hash:&str,binding:&Binding,proof:&RetentionProof)->R<()> {
        let c=Self::restore(bytes,expected_hash,binding)?;
        need(c.retention_proof()?.as_ref()==Some(proof),"retention certificate conflict")
    }
    /// Explicit opt-in caller. Existing advance(), serialization and legacy completion stay unchanged.
    pub fn advance_until_retention(&mut self,budget:u64)->R<(u64,Option<RetentionProof>)> {
        self.validate()?;need(self.failure.is_none(),"cursor previously failed")?;
        if let Some(p)=self.retention_proof()? {return Ok((0,Some(p)));}
        let upper=self.source.self2_sample_upper()?;
        let mut used=0;
        while used<budget && self.outcome.is_none() {
            used+=1;
            if let Err(e)=self.atom(){self.failure=Some(e.clone());return Err(e);}
            // A completed six-sample mean is the only new evidence used by this certificate.
            if self.j==0 && self.active.is_none() {
                match super::bound::retention(&self.means,self.current,upper) {
                    Ok(Some(_))=>break, Ok(None)=>{},
                    Err(e)=>{self.failure=Some(e.clone());return Err(e);}
                }
            }
        }
        self.validate()?;
        Ok((used,self.retention_proof()?))
    }
    pub fn new(source:graph::GraphLife,endpoint:port::Endpoint,binding:Binding)->R<Self>{
        source.reject_environment_model()?;
        let end=source.temporal_horizon()?;
        let source_witness=hash(&source.checkpoint_witness()?);
        let endpoint_witness=hash(&serde_json::to_vec(&endpoint).map_err(|e|e.to_string())?);
        let current=source.lineage_flags();
        let s=Self{schema:"self2-cursor-v1".into(),binding,source,endpoint,source_witness,endpoint_witness,
            end,current,i:0,j:0,sum:0.0,means:Vec::new(),trace:Vec::new(),active:None,
            work:Work::default(),outcome:None,failure:None};
        s.validate()?;Ok(s)
    }
    pub fn work(&self)->Work {self.work}
    pub fn result(&self)->Option<&Outcome> {self.outcome.as_ref()}
    pub fn encode(&self)->R<Vec<u8>> {self.validate()?;cbor(self)}
    pub fn restore(bytes:&[u8],expected_hash:&str,binding:&Binding)->R<Self>{
        need(bytes.len()<=1024*1024 && hash(bytes)==expected_hash,"cursor size/hash")?;
        let s:Self=decode(bytes)?;need(s.binding==*binding,"cursor task binding")?;
        s.validate()?;Ok(s)
    }
    fn validate(&self)->R<()> {
        self.source.reject_environment_model()?;
        if let Some(a)=&self.active {a.img.reject_environment_model()?;}
        need(self.schema=="self2-cursor-v1","cursor schema")?;
        need(hash(&self.source.checkpoint_witness()?)==self.source_witness,"cursor source witness")?;
        let gb=graph::GraphBinding{identity:self.binding.identity.iter().map(|x|format!("{x:02x}")).collect(),cycle:self.source.t(),
            previous_history_sha256:self.binding.previous_history.clone(),body_sha256:self.binding.source_body.clone()};
        need(hash(&self.source.checkpoint_encode_timed(&gb,true)?)==self.binding.source_graph,"cursor source binding")?;
        need(hash(&serde_json::to_vec(&self.endpoint).map_err(|e|e.to_string())?)==self.endpoint_witness
            && self.endpoint_witness==self.binding.endpoint_sha,"cursor endpoint witness")?;
        need(!self.source.dead() && self.binding.for_cycle==self.source.t()+1 && self.end==self.source.temporal_horizon()?
            && self.current==self.source.lineage_flags(),"cursor source clock")?;
        need(self.i<=8 && self.j<6 && self.means.len()==self.i && self.trace.len()==self.i*6+self.j
            && self.sum.is_finite() && self.means.iter().all(|(_,x)|x.is_finite()),"cursor position")?;
        let finished=self.i==8;
        need(!finished || (self.j==0 && self.active.is_none()),"cursor finished position")?;
        let n=(self.i*6+self.j) as u64;
        need(self.work.prepare==n+u64::from(self.active.is_some()) && self.work.score==n
            && self.work.finish==u64::from(self.outcome.is_some()) && self.work.finish<=1,"cursor work counts")?;
        let max_attempts=u64::try_from(self.end-self.source.t()).map_err(|_|"cursor horizon overflow")?
            .checked_mul(48).ok_or("cursor work bound overflow")?;
        need(self.work.model_attempt<=max_attempts,"cursor work bound")?;
        need(self.outcome.is_none() || finished,"premature recommendation")?;
        let mut expected=self.trace.last().map_or(0,|r|r.model_attempts);
        if let Some(a)=&self.active {
            need(a.img.t()>=self.source.t() && a.img.t()<=self.end && a.draws.len()==self.end
                && a.di<=a.draws.len() && a.h.is_finite() && (0.0..=1.0).contains(&a.h),"cursor active state")?;
            let attempted=a.operation.checked_sub(self.binding.operation).ok_or("cursor operation underflow")?;
            need(attempted==u64::try_from(a.img.t()-self.source.t()).map_err(|_|"cursor clock overflow")?,"cursor attempt clock")?;
            need(a.di==if a.h>0.0 {attempted as usize}else{0},"cursor draw position")?;
            expected=expected.checked_add(attempted).ok_or("cursor count overflow")?;
        }
        need(self.work.model_attempt==expected,"cursor model count")?;
        Ok(())
    }
    // Stops only between bounded framework operations. It is not hard CPU preemption.
    pub fn advance(&mut self,budget:u64)->R<u64>{
        self.validate()?;need(self.failure.is_none(),"cursor previously failed")?;
        let mut used=0;
        while used<budget && self.outcome.is_none() {
            used+=1;
            if let Err(e)=self.atom(){self.failure=Some(e.clone());return Err(e);}
        }
        self.validate()?;Ok(used)
    }
    fn atom(&mut self)->R<()> {
        if self.i==8 {
            self.work.finish+=1;
            let cur=self.means.iter().find(|m|m.0==self.current).ok_or("current policy missing")?.1;
            let best=self.means.iter().cloned().fold(None::<([bool;3],f64)>,|b,m|match b {
                Some(x) if x.1>=m.1=>Some(x),_=>Some(m)}).ok_or("empty means")?;
            let changed=best.1>cur+1.0 && best.0!=self.current;
            let flags=if changed{best.0}else{self.current};
            let change=if changed{Some(json!({"t":self.binding.for_cycle,"from":self.current,"to":best.0,"u_current":cur,"u_best":best.1}))}else{None};
            self.outcome=Some(Outcome{flags,change,means_bits:self.means.iter().map(|(f,v)|(*f,v.to_bits())).collect(),
                trace:self.trace.clone(),model_attempts:self.work.model_attempt});return Ok(())
        }
        if self.active.is_none(){
            self.work.prepare+=1;
            let cfg=[self.i&1!=0,self.i&2!=0,self.i&4!=0];
            let (k,t,j)=(self.binding.index,self.binding.for_cycle,self.j);
            let (is,ss)=if self.binding.generation3 {
                (format!("NINHERIT1|imagine|NRGRAPH10|lineage|{k}|g3|{t}|{j}"),format!("NINHERIT1|swaps|NRGRAPH10|lineage|{k}|g3|{t}|{j}"))
            }else{(format!("NSWAP1|imagine|NRGRAPH10|lineage|{k}|{t}|{j}"),format!("NSWAP1|swaps|NRGRAPH10|lineage|{k}|{t}|{j}"))};
            let(img,h)=self.source.imagine_full(&is,cfg);
            let draws=graph::nl1_draws(&ss,self.end);
            let ep=serde_json::from_value(serde_json::to_value(&self.endpoint).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
            self.active=Some(Active{img,ep,h,draws,di:0,operation:self.binding.operation});return Ok(())
        }
        let a=self.active.as_mut().unwrap();
        if !a.img.dead() && a.img.t()<self.end {
            self.work.model_attempt+=1;
            if a.h>0.0 {let d=a.draws[a.di];a.di+=1;if d<a.h {a.img.swap_imagined_poison();}}
            a.operation=a.operation.checked_add(1).ok_or("cursor operation overflow")?;
            let auth=intent_executor::Authority{identity:self.binding.identity,epoch:self.binding.epoch,operation:a.operation};
            intent_executor::cycle_model_until(&mut a.img,&mut a.ep,auth,self.end)?;
            return Ok(())
        }
        self.work.score+=1;
        self.sum+=a.img.surv() as f64+a.img.atp().max(0.0)/1000.0;
        self.trace.push(sample_row(self.i,self.j,&a.img,&a.ep,self.work.model_attempt)?);
        self.active=None;self.j+=1;
        if self.j==6 {
            let cfg=[self.i&1!=0,self.i&2!=0,self.i&4!=0];
            self.means.push((cfg,self.sum/6.0));self.i+=1;self.j=0;self.sum=0.0;
        }
        Ok(())
    }
}
