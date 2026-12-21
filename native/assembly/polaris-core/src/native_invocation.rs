//! Explicit opt-in invocation binding. An intent is not a completed outcome.
//! Arbitrary callbacks cannot be paired with an unverified recipe string here.
use super::*;
use std::io::{self, Write};
use native_restart_authority_v1::MAX_INVOCATION_BYTES;

const SCHEMA: &str = "polaris.native-invocation.v1";
const USED_HEAD_SCHEMA:&str="polaris.native-invocation.used-head.v1";
const MAX_AMBIENT: usize = 8192;

/// Closed evaluator recipe. Adding any other evaluator requires an explicit
/// implementation and qualification, not a caller-provided generic closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvaluationRecipe { ZeroScoreNset1V1 }

#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub(super) schema: String,
    pub(super) build: Build,
    pub(super) origin_epoch: u64,
    pub(super) operation: u64,
    pub(super) token: records::TokenData,
    pub(super) domain: String,
    pub(super) variant: String,
    pub(super) ambient_bits: Vec<u32>,
    pub(super) evaluator: EvaluationRecipe,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub(super) used_head_binding:Option<[u8;32]>,
}

#[cfg(feature = "native-completion-v1")]
pub(super) fn decode_request_profile(bytes:&[u8],restart_profile:&RestartProfile)->Result<Request,String> {
    if bytes.is_empty() || bytes.len()>MAX_INVOCATION_BYTES {return Err("completion request byte bound".into());}
    wire::bounded_cbor(bytes)?;
    let request:Request=ciborium::from_reader(bytes).map_err(fail)?;
    if request.schema!=request_schema(restart_profile) || request.used_head_binding!=restart_profile.binding_digest() || request.build!=build() || request.origin_epoch==0
        || request.domain!="FullBatch" || !matches!(request.variant.as_str(),"AmbientBaseline"|"CoupledV1"|"ExactCoupledShamV1")
        || request.ambient_bits.is_empty() || request.ambient_bits.len()>MAX_AMBIENT
        || request.ambient_bits.iter().any(|b|!f32::from_bits(*b).is_finite()) || cbor(&request)?!=bytes {
        return Err("completion canonical request/build/ambient/recipe mismatch".into());
    }Ok(request)
}

fn request_schema(restart_profile:&RestartProfile)->&'static str {
    match restart_profile {RestartProfile::Ordinary=>SCHEMA,RestartProfile::UsedHead(_)=>USED_HEAD_SCHEMA}
}
struct Bounded(Vec<u8>);
impl Write for Bounded {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let total = self.0.len().checked_add(bytes.len())
            .filter(|n| *n <= MAX_INVOCATION_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invocation exceeds bound"))?;
        self.0.try_reserve_exact(total - self.0.len())
            .map_err(|_| io::Error::new(io::ErrorKind::OutOfMemory, "invocation allocation"))?;
        self.0.extend_from_slice(bytes); Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

fn request(owner: &FencedOwner<'_>, token: FencedToken, operation: u64,
    ambient: &Array1<f32>, variant: PerceptInputVariant, evaluator: EvaluationRecipe)
    -> Result<Request, String> {
    profile()?;
    owner.operation_preflight(token, operation)?;
    if ambient.is_empty() || ambient.len() > MAX_AMBIENT
        || ambient.len() != owner.inner.session.owner.cell.d_model
        || ambient.iter().any(|x| !x.is_finite()) {
        return Err("native invocation ambient length/finite contract".into());
    }
    Ok(Request { schema: request_schema(&owner.restart_profile).into(), build: build(), origin_epoch: owner.epoch, operation,
        token: records::TokenData::capture(&token.token), domain: "FullBatch".into(),
        variant: match variant {
            PerceptInputVariant::AmbientBaseline => "AmbientBaseline",
            PerceptInputVariant::CoupledV1 => "CoupledV1",
            PerceptInputVariant::ExactCoupledShamV1 => "ExactCoupledShamV1",
        }.into(), ambient_bits: ambient.iter().map(|x| x.to_bits()).collect(), evaluator,
        used_head_binding:owner.restart_profile.binding_digest() })
}

#[cfg(feature="native-invocation-qualification-v1")]
static NATIVE_ENTRIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature="native-invocation-qualification-v1")]
static EVALUATIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn evaluate(recipe: EvaluationRecipe, _: &Array1<f32>) -> EvalResult {
    #[cfg(feature="native-invocation-qualification-v1")]
    EVALUATIONS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    match recipe {
        EvaluationRecipe::ZeroScoreNset1V1 => EvalResult { score: 0.0, event_type: "NSET1".into() },
    }
}

pub(super) fn complete_step<F>(owner: &mut FencedOwner<'_>, token: FencedToken, operation: u64,
    ambient: &Array1<f32>, variant: PerceptInputVariant, evaluator: EvaluationRecipe, cut: F)
    -> Result<native_restart_authority_v1::Invocation, String>
where F: FnOnce(&FencedOwner<'_>, &Value) -> Result<(), String> {
    let requested = request(owner, token, operation, ambient, variant, evaluator)?;
    let mut bytes = Bounded(Vec::new());
    ciborium::into_writer(&requested, &mut bytes).map_err(fail)?;
    let before = owner.lease.head();
    let transaction = before.last_operation.checked_add(1).ok_or("store transaction overflow")?;
    // Poison before durable begin. There is no fallback to legacy begin or
    // generic callback execution if any intent step fails.
    owner.poisoned = true;
    let bound = owner.lease.begin_invocation(before.revision, transaction, operation,
        owner.epoch, &bytes.0).map_err(fail)?;
    if bound.before != before || bound.transaction != transaction
        || bound.native_operation != operation || bound.origin_epoch != owner.epoch
        || bound.request != bytes.0 {
        return Err("native invocation durable binding mismatch".into());
    }
    let observation = json!({"transaction": transaction, "request": requested,
        "request_bytes": bytes.0.len(), "request_sha256": format!("{:x}", Sha256::digest(&bytes.0))});
    cut(owner, &observation)?;
    #[cfg(feature="native-invocation-qualification-v1")]
    NATIVE_ENTRIES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    match owner.inner.step(token.token, operation, ambient, variant,
        |state| evaluate(evaluator, state), NativeDispatchCut::AfterCompletedEffectAndFeedback) {
        Err(NativeRepairError::Interrupted) => {},
        Err(error) => return Err(fail(error)),
        Ok(()) => return Err("invocation completed step lost pending".into()),
    }
    let last = owner.inner.operations.last().ok_or("invocation completed operation missing")?;
    if last.id != operation || last.token != Some(token.token)
        || last.stage != OperationStage::CompletedUndelivered
        || owner.inner.world != bound.before.world || owner.epoch != bound.origin_epoch {
        return Err("native invocation completed operation binding mismatch".into());
    }
    Ok(bound)
}

fn publish_before_native<F>(owner:&mut FencedOwner<'_>,token:FencedToken,operation:u64,
    ambient:&Array1<f32>,variant:PerceptInputVariant,evaluator:EvaluationRecipe,cut:F)
    ->Result<settlement::Published,String>
where F:FnOnce(&FencedOwner<'_>,&Value)->Result<(),String> {
    let bound=complete_step(owner,token,operation,ambient,variant,evaluator,cut)?;
    settlement::publish_pending(owner,operation,bound.transaction)
}

/// Ordinary effect route with a closed evaluator and durable pre-effect intent.
/// Successful publication still requires separate local settlement.
pub fn publish_step(owner: &mut FencedOwner<'_>, token: FencedToken, operation: u64,
    ambient: &Array1<f32>, variant: PerceptInputVariant, evaluator: EvaluationRecipe)
    -> Result<settlement::Published, String> {
    publish_before_native(owner, token, operation, ambient, variant, evaluator, |_, _| Ok(()))
}

#[cfg(feature="native-invocation-qualification-v1")]
pub fn qualify_before_native<F>(owner: &mut FencedOwner<'_>, token: FencedToken, operation: u64,
    ambient: &Array1<f32>, variant: PerceptInputVariant, evaluator: EvaluationRecipe, cut: F)
    -> Result<settlement::Published, String>
where F: FnOnce(&FencedOwner<'_>, &Value) -> Result<(), String> {
    publish_before_native(owner, token, operation, ambient, variant, evaluator, cut)
}

#[cfg(feature="native-invocation-qualification-v1")]
pub fn qualification_counters() -> Value {
    use std::sync::atomic::Ordering::SeqCst;
    json!({"native_step_entries": NATIVE_ENTRIES.load(SeqCst), "evaluations": EVALUATIONS.load(SeqCst)})
}

#[cfg(feature="native-invocation-qualification-v1")]
pub fn qualification_request(owner: &FencedOwner<'_>, token: FencedToken, operation: u64,
    ambient: &Array1<f32>, variant: PerceptInputVariant, evaluator: EvaluationRecipe) -> Result<Value, String> {
    serde_json::to_value(request(owner, token, operation, ambient, variant, evaluator)?).map_err(fail)
}

/// Observe a still-quiescent native body after the outer store became dirty.
/// This creates no ResumePermit and never re-enables an action method.
#[cfg(feature="native-invocation-qualification-v1")]
pub fn qualification_inactive_boundary(owner: &FencedOwner<'_>) -> Result<Value, String> {
    let history = owner.inner.restart_history_data().map_err(fail)?;
    let records = records::Records::capture(&owner.inner)?;
    validation::validate_records(&records, &history, owner.inner.session.owner)?;
    qualification::observe_profile(&owner.inner, &history, &records,&owner.restart_profile)
}
