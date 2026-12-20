//! The real preconstructor/history/prefix path, gated by an external journal.
//!
//! SOURCE PROPOSAL. No process launcher or permission to run C1. The trusted
//! supervisor must use the matching durable Python bridge, verified source and
//! resource admission. A peer's JSON alone is not proof of those prerequisites.
//! The C93 transition retains the same native pair but keeps CAPTURE pending.
//! No full checkpoint, suffix, full-state readback or sham is implemented here.
use super::{C1C93Owner, Organism};
use crate::lifecycle::EvalResult;
use crate::sensory_cortex::SensoryCortex;
use ndarray::Array1;
use std::os::unix::net::UnixStream;

mod journal_port;
use journal_port::{Descriptor, JournalPort};
mod c93_capture;
pub(crate) use c93_capture::{C1C93Grants, C1C93TransitionFault, C1C93TransitionSnapshot, C1HeldCapture};

const WIDTH: usize = 1024;
const HISTORY: usize = 6;
const C93: usize = 93;
const TOKENS: [usize; 6] = [3, 33, 35, 21, 31, 32];
const SYMBOLS: [&str; 6] = ["q", "x", "z", "k", "v", "w"];
const PREFIX: [usize; 87] = [
    0,2,5,0,5,5,1,5,3,4,4,3,3,5,5,4,4,2,3,4,
    3,5,4,3,2,2,0,5,1,1,5,4,1,3,5,5,0,3,1,0,
    1,4,4,0,4,5,5,1,3,5,0,4,0,2,1,3,2,1,1,4,
    0,0,0,4,0,3,4,4,3,1,3,0,0,2,3,3,2,1,1,3,
    3,1,1,4,4,1,0,
];
const DOSE: &str = "POLARIS_FIELD_MIN_SEED_RMS";
const ATTENTION: &str = "POLARIS_ENABLE_TOKEN_ATTN";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1SourceFault {
    Journal, InvalidAcknowledgement, Refused, Context, Environment, Cursor,
    Tokenization, Shape, Nonfinite, FieldInitialization, Interrupted, Closed,
}

/// Observer counters are never restored with the organism.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct C1SourceSnapshot {
    pub(crate) initialized: bool,
    pub(crate) acknowledged_cycles: usize,
    pub(crate) cortex_constructor_calls: usize,
    pub(crate) organism_constructor_calls: usize,
    pub(crate) native_cycle_calls: usize,
    pub(crate) native_cycle_returns: usize,
    pub(crate) in_flight: bool,
    pub(crate) first_fault: Option<C1SourceFault>,
}

impl C1SourceSnapshot {
    fn empty() -> Self {
        Self { initialized: false, acknowledged_cycles: 0,
            cortex_constructor_calls: 0, organism_constructor_calls: 0,
            native_cycle_calls: 0, native_cycle_returns: 0,
            in_flight: false, first_fault: None }
    }
    fn stop(&mut self, fault: C1SourceFault) -> C1SourceFault {
        *self.first_fault.get_or_insert(fault)
    }
}

struct StepGuard<'a> { state: &'a mut C1SourceSnapshot, armed: bool }
impl<'a> StepGuard<'a> {
    fn enter(state: &'a mut C1SourceSnapshot) -> Result<Self, C1SourceFault> {
        if state.in_flight || state.first_fault.is_some() {
            return Err(state.stop(C1SourceFault::Closed));
        }
        state.in_flight = true;
        Ok(Self { state, armed: true })
    }
    fn finish(mut self, result: Result<(), C1SourceFault>) -> Result<(), C1SourceFault> {
        self.armed = false;
        match result {
            Ok(()) => { self.state.in_flight = false; Ok(()) }
            Err(fault) => Err(self.state.stop(fault)),
        }
    }
}
impl Drop for StepGuard<'_> {
    fn drop(&mut self) {
        if self.armed { self.state.stop(C1SourceFault::Interrupted); }
    }
}

fn ordinary_environment() -> Result<(), C1SourceFault> {
    for (key, wanted) in [
        ("POLARIS_RESEARCH_CRN_COMPETENCE", "1"),
        ("POLARIS_RESEARCH_FIELD_STEP_CAP", "0.01"),
        ("POLARIS_RESEARCH_GATE_FROM_START", "1"),
    ] {
        if std::env::var(key).ok().as_deref() != Some(wanted) {
            return Err(C1SourceFault::Environment);
        }
    }
    if std::env::var_os(DOSE).is_some() || std::env::var_os(ATTENTION).is_some() {
        return Err(C1SourceFault::Environment);
    }
    Ok(())
}
struct TaskEnvironment;
impl TaskEnvironment {
    fn enter() -> Result<Self, C1SourceFault> {
        ordinary_environment()?;
        let guard = Self;
        std::env::set_var(DOSE, "1.0");
        std::env::set_var(ATTENTION, "0");
        Ok(guard)
    }
}
impl Drop for TaskEnvironment {
    fn drop(&mut self) { std::env::remove_var(DOSE); std::env::remove_var(ATTENTION); }
}

fn check_cortex(cortex: &SensoryCortex) -> Result<(), C1SourceFault> {
    if cortex.d_model != WIDTH || cortex.embedding.ncols() != WIDTH
        || cortex.embedding.nrows() != cortex.vocab_size() {
        return Err(C1SourceFault::Shape);
    }
    for (symbol, token) in SYMBOLS.iter().zip(TOKENS.iter()) {
        if *token >= cortex.embedding.nrows()
            || cortex.tokenizer.encode(symbol).as_slice() != &[*token] {
            return Err(C1SourceFault::Tokenization);
        }
    }
    if cortex.tokenizer.encode("qxzkvwqxzkvwqxzkvw").as_slice()
        != &[3,33,35,21,31,32,3,33,35,21,31,32,3,33,35,21,31,32] {
        return Err(C1SourceFault::Tokenization);
    }
    Ok(())
}

struct SourceOwner {
    port: JournalPort,
    original: Option<Organism>,
    cortex: Option<SensoryCortex>,
    state: C1SourceSnapshot,
}
impl SourceOwner {
    fn initialize(&mut self) -> Result<(), C1SourceFault> {
        let Self { port, original, cortex, state } = self;
        let mut guard = StepGuard::enter(state)?;
        let result = (|| {
            ordinary_environment()?;
            if original.is_some() || cortex.is_some() || guard.state.initialized
                || guard.state.cortex_constructor_calls != 0
                || guard.state.organism_constructor_calls != 0 {
                return Err(C1SourceFault::Cursor);
            }
            let descriptor = Descriptor::initialize();
            port.begin(&descriptor)?; // Matching Python bridge fsyncs SOURCE_START and BEGIN first.
            guard.state.cortex_constructor_calls += 1;
            *cortex = Some(SensoryCortex::new(1024, 256));
            check_cortex(cortex.as_ref().ok_or(C1SourceFault::Shape)?)?;
            guard.state.organism_constructor_calls += 1;
            *original = Some(Organism::new(1024, 4, 1000.0, 1500.0));
            let live = original.as_mut().ok_or(C1SourceFault::Shape)?;
            if live.cycle != 0 || !live.init_field_heart_if_needed() {
                return Err(C1SourceFault::FieldInitialization);
            }
            if live.cell.d_model != WIDTH || live.cell.h.len() != WIDTH {
                return Err(C1SourceFault::Shape);
            }
            port.end(&descriptor, live.cycle, &[], guard.state)?;
            guard.state.initialized = true;
            Ok(())
        })();
        guard.finish(result)
    }

    fn next_cycle(&mut self) -> Result<(), C1SourceFault> {
        let Self { port, original, cortex, state } = self;
        let mut guard = StepGuard::enter(state)?;
        let result = (|| {
            ordinary_environment()?;
            let before = guard.state.acknowledged_cycles;
            if !guard.state.initialized || before >= C93 {
                return Err(C1SourceFault::Cursor);
            }
            let live = original.as_mut().ok_or(C1SourceFault::Shape)?;
            let sensor = cortex.as_ref().ok_or(C1SourceFault::Shape)?;
            if live.cycle != before || live.cell.d_model != WIDTH || live.cell.h.len() != WIDTH
                || live.field_heart.is_none() {
                return Err(C1SourceFault::Cursor);
            }
            let task_t = if before < HISTORY { None } else { Some(before - HISTORY + 1) };
            let class = task_t.map(|t| PREFIX[t - 1]);
            let input = match class {
                None => Array1::zeros(WIDTH),
                Some(class) => {
                    check_cortex(sensor)?;
                    sensor.get_embedding(TOKENS[class])
                }
            };
            if input.len() != WIDTH { return Err(C1SourceFault::Shape); }
            if input.iter().any(|value| !value.is_finite()) { return Err(C1SourceFault::Nonfinite); }
            let descriptor = Descriptor::cycle(before, task_t, class, &input);
            port.begin(&descriptor)?;
            if task_t == Some(1) { live.force_hap_once = false; }
            if task_t.is_some() && live.force_hap_once { return Err(C1SourceFault::Cursor); }
            if task_t.is_some() {
                let environment = TaskEnvironment::enter()?;
                guard.state.native_cycle_calls += 1;
                let _ = live.run_cycle(&input, |_| EvalResult { score: -0.1, event_type: "learn".to_string() });
                drop(environment);
            } else {
                guard.state.native_cycle_calls += 1;
                let _ = live.run_cycle(&input, |_| EvalResult { score: 0.0, event_type: "learn".to_string() });
            }
            guard.state.native_cycle_returns += 1;
            ordinary_environment()?;
            if live.cycle != before + 1 || live.cell.d_model != WIDTH || live.cell.h.len() != WIDTH {
                return Err(C1SourceFault::Cursor);
            }
            // Raw bits are retained even when a native value is nonfinite; the
            // outer scientific contract must classify that outcome, not erase it.
            let raw_h: Vec<u32> = live.cell.h.iter().map(|value| value.to_bits()).collect();
            port.end(&descriptor, live.cycle, &raw_h, guard.state)?;
            guard.state.acknowledged_cycles += 1;
            Ok(())
        })();
        guard.finish(result)
    }

    fn into_c93(mut self) -> Result<C1StartedC93, C1SourceFault> {
        if self.state.first_fault.is_some() || self.state.in_flight
            || !self.state.initialized || self.state.acknowledged_cycles != C93
            || self.state.native_cycle_calls != C93 || self.state.native_cycle_returns != C93
            || self.original.as_ref().map(|live| live.cycle) != Some(C93) {
            return Err(self.state.stop(C1SourceFault::Cursor));
        }
        let original = self.original.take().ok_or(C1SourceFault::Shape)?;
        let cortex = self.cortex.take().ok_or(C1SourceFault::Shape)?;
        Ok(C1StartedC93 { original: C1C93Owner::from_started_original(original),
            cortex, port: self.port, source: self.state,
            transition: c93_capture::TransitionState::new() })
    }
}

/// Holds the same two native objects and channel after all 93 acknowledgements.
/// No source extraction, replacement, Clone, serde, native getter or replay API.
/// The C93 transition borrows these same objects and keeps CAPTURE pending until
/// a full producer exists. No CHECKPOINT_RECORDED or suffix admission is issued.
pub(crate) struct C1StartedC93 {
    original: C1C93Owner,
    cortex: SensoryCortex,
    port: JournalPort,
    source: C1SourceSnapshot,
    transition: c93_capture::TransitionState,
}
impl C1StartedC93 {
    pub(crate) fn source_snapshot(&self) -> C1SourceSnapshot { self.source }
    pub(crate) fn inline_bytes() -> usize { std::mem::size_of::<Self>() }
}

/// One concrete native route. There is no alternate callback/mock constructor.
/// Ordinary source randomness is retained; no reseed or A/B clone is introduced.
/// The external caller must establish authorized binary/profile/resource identity
/// before connecting this channel. A fresh connection never grants a fresh birth.
pub(crate) fn run_source_prefix(stream: UnixStream, context_sha: &str)
    -> Result<C1StartedC93, C1SourceFault>
{
    let port = JournalPort::new(stream, context_sha)?;
    let mut owner = SourceOwner { port, original: None, cortex: None, state: C1SourceSnapshot::empty() };
    owner.initialize()?;
    for _ in 0..C93 { owner.next_cycle()?; }
    owner.into_c93()
}
