//! Durable Think dispatch data. Preparing a plan advances only a private Graph value.
//! Decoding, event validation and orphan adoption never repeat observation or model work.
use super::{graph,intent_executor,native_think,port,self2_work};
use serde::{Serialize,Deserialize};
use serde_json::{json,Value};
type R<T> = Result<T,String>;
const PREFIX:&[u8]=b"NTHINK1 interval ";
fn need(b:bool,s:&str)->R<()> {if b {Ok(())}else{Err(format!("THINK_PLAN: {s}"))}}
fn val<T:Serialize>(v:&T)->R<Value> {serde_json::to_value(v).map_err(|e|e.to_string())}
fn hash(b:&[u8])->String {graph::GraphLife::checkpoint_hash(b)}

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    pub schema:String,pub before_image_sha:String,pub operation:u64,pub epoch:u64,
    pub binding:graph::GraphBinding,pub snapshot:Vec<u8>,pub execution:native_think::Execution,
}
impl Plan {
    pub fn prepare(image:&[u8],state:&native_think::State,prior:&graph::GraphLife,ep:&port::Endpoint,
        anchor:&graph::ReceiptAnchor,previous_event:&[u8],operation:u64,cap:u64)->R<Self> {
        need(prior.t()==anchor.cycle && anchor.cycle>0,"source cycle")?;
        ep.check_operation(operation).map_err(|e|format!("operation {e:?}"))?;
        let receipt=prior.receipt_from_committed(anchor,previous_event)?;
        let mut next:graph::GraphLife=self2_work::decode(&self2_work::cbor(prior)?)?;
        let interval=next.think_interval(state.terms.fee_half,&prior.think_digest()?,
            graph::ThinkIncoming::Committed(anchor,previous_event,&receipt))?;
        // No Cursor::advance here. This only reserves permission to do bounded work after publication.
        let execution=state.execution(state.job.proposal(cap),interval)?;
        let binding=graph::GraphBinding{identity:anchor.identity.clone(),cycle:next.t(),
            previous_history_sha256:anchor.history_sha256.clone(),body_sha256:anchor.body_sha256.clone()};
        // The old body is a source anchor, never a claim of a native successor body.
        let snapshot=next.checkpoint_encode_timed(&binding,true)?;
        let p=Self{schema:"polaris-native-think-plan-v1".into(),before_image_sha:hash(image),operation,
            epoch:anchor.current_epoch,binding,snapshot,execution};
        p.restore(image,state,prior,ep,anchor,previous_event,operation)?;
        p.bytes()?;Ok(p)
    }
    pub fn bytes(&self)->R<Vec<u8>> {
        let mut out=PREFIX.to_vec();out.extend(self2_work::cbor(self)?);
        need(out.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"invocation size")?;Ok(out)
    }
    pub fn parse(b:&[u8])->R<Option<Self>> {
        let Some(raw)=b.strip_prefix(PREFIX) else{return Ok(None)};
        need(b.len()<=native_restart_authority_v1::MAX_INVOCATION_BYTES,"invocation size")?;
        let p:Self=self2_work::decode(raw)?;
        need(p.schema=="polaris-native-think-plan-v1" && p.bytes()?==b,"schema/canonical bytes")?;Ok(Some(p))
    }
    pub fn execution(&self,ep:&port::Endpoint)->R<intent_executor::Execution> {
        let r=&self.execution.interval;
        Ok(intent_executor::Execution{profile:intent_executor::TIMED_PROFILE.into(),id:self.operation,
            proposal:None,endpoint_before:val(ep)?,endpoint_after:val(ep)?,fee:r.fee_half as f32/2.0,
            repair:None,hm_before_service:r.hm_before_fee.clone(),hm_after_service:r.hm_after_fee.clone(),
            think_v1:Some(self.execution.clone())})
    }
    pub fn reference(&self)->R<Value> {
        Ok(json!({"schema":self.schema,"request_sha256":hash(&self.bytes()?),
            "before_image_sha256":self.before_image_sha}))
    }
    /// Pure saved-data reader: checks the complete source, receipt and reservation before returning a value.
    pub fn restore(&self,image:&[u8],state:&native_think::State,prior:&graph::GraphLife,ep:&port::Endpoint,
        anchor:&graph::ReceiptAnchor,old:&[u8],operation:u64)->R<graph::GraphLife> {
        need(self.schema=="polaris-native-think-plan-v1" && self.before_image_sha==hash(image)
            && self.operation==operation && self.epoch==anchor.current_epoch,"exact Image/operation/epoch")?;
        need(self.binding.identity==anchor.identity && self.binding.cycle==anchor.cycle+1
            && self.binding.previous_history_sha256==anchor.history_sha256
            && self.binding.body_sha256==anchor.body_sha256,"source anchor")?;
        state.validate_owner(state.job.binding().identity,anchor.current_epoch,anchor.cycle)?;
        let identity=state.job.binding().identity;
        need(anchor.identity==identity.iter().map(|v|format!("{v:02x}")).collect::<String>(),"job identity")?;
        ep.validate(identity,anchor.current_epoch).map_err(|e|format!("endpoint {e:?}"))?;
        ep.check_operation(operation).map_err(|e|format!("operation {e:?}"))?;
        let exact=state.execution(self.execution.proposal.clone(),self.execution.interval.clone())?;
        need(exact==self.execution,"reservation terms")?;
        let next=graph::GraphLife::checkpoint_decode_timed(&self.snapshot,&self.binding,&hash(&self.snapshot),true)?;
        need(next.checkpoint_encode_timed(&self.binding,true)?==self.snapshot,"canonical snapshot")?;
        let event=self.effect(ep,prior.atp(),next.atp())?;
        native_think::validate_graph(prior,&next,anchor,old,&event)?;
        let x=self.execution(ep)?;
        native_think::check_effect(ep,ep,&event,&x,prior.atp(),prior.atp()-1.0,next.atp())?;
        Ok(next)
    }
    fn effect(&self,ep:&port::Endpoint,pre:f64,post:f64)->R<Value> {
        Ok(json!({"identity":self.binding.identity,"cycle":self.binding.cycle,"epoch":self.epoch,
            "operation":self.operation,"previous_sha256":self.binding.previous_history_sha256,
            "action":"Think","dead":false,"atp_before_native":pre,"atp_after_native":pre-1.0,
            "atp_after_effect":post,"base_cost":1.0,"graph_net":post-(pre-1.0),
            "receipt_consumption":self.execution.interval.receipt,"endpoint_after":ep,"execution_v1":self.execution(ep)?}))
    }
    /// Validates saved native effects against the dispatch. Does not trust the event's plan reference alone.
    pub fn check_event(&self,ep:&port::Endpoint,planned:&graph::GraphLife,saved:&graph::GraphLife,event:&Value)->R<()> {
        need(event["think_plan_v1"]==self.reference()? && event["execution_v1"]==val(&self.execution(ep)?)?
            && event["receipt_consumption"]==val(&self.execution.interval.receipt)?,"event plan/execution/receipt")?;
        need(event["identity"]==self.binding.identity && event["cycle"]==self.binding.cycle
            && event["operation"]==self.operation && event["epoch"]==self.epoch
            && event["previous_sha256"]==self.binding.previous_history_sha256
            && event["action"]=="Think","event source")?;
        need(planned.checkpoint_witness()?==saved.checkpoint_witness()?,"saved Graph differs from dispatch")?;
        need(event["deliberation"]==json!([]) && event["active_policy"]==val(&saved.lineage_flags())?
            && event["next_policy"]==val(&saved.lineage_flags())?,"Think applied implicit Self2 policy/work")
    }
}
