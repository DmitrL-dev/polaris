//! Two paths through the same actual forward, learning helper and ring update.
use super::{Check, must, oracle, panic_text, primary, shape, trace, MAX_EVENTS};
use super::super::*;
use crate::c1_replay_rng::secondary::{C1SecondaryRoute, ProbeRole};
use crate::lifecycle::c1_component_learn_with;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Step {
    pub(super) bytes: Vec<u8>,
    pub(super) before_bits: u32,
    pub(super) after_bits: u32,
    pub(super) applied: bool,
}

fn finite(values: &Array1<f32>) -> Check<()> {
    if values.is_empty() || values.iter().any(|x| !x.is_finite()) {
        return Err("INCONCLUSIVE: empty or nonfinite observed output".into());
    }
    Ok(())
}

struct Observation {
    bytes: Vec<u8>,
    scores: Vec<u32>,
}
impl Observation {
    fn new(field: &FieldCognition, ring: &VecDeque<Array1<f32>>, input: &Array1<f32>, cycle: u64) -> Check<Self> {
        let mut bytes = b"C1STEP01".to_vec();
        bytes.extend_from_slice(&cycle.to_le_bytes());
        oracle::append_bytes(&mut bytes, &oracle::snapshot(field, ring)?);
        oracle::append_bytes(&mut bytes, &oracle::vector(input));
        Ok(Self { bytes, scores: Vec::with_capacity(2) })
    }
    fn forward(&mut self, field: &FieldCognition, actual: &FieldForward) -> Check<()> {
        finite(&actual.state)?; finite(actual.percept.seed())?;
        oracle::append_bytes(&mut self.bytes, &oracle::vector(&actual.state));
        oracle::append_bytes(&mut self.bytes, &oracle::receipt(&actual.percept));
        oracle::append_bytes(&mut self.bytes, &oracle::image(field)?);
        Ok(())
    }
    fn evaluation(&mut self, field: &FieldCognition, probes: &[Array1<f32>],
        candidate: bool, outputs: &[Array1<f32>], score: f32) -> Check<()>
    {
        if self.scores.len() != usize::from(candidate) || probes.len() != 8 || outputs.len() != 8 || !score.is_finite() {
            return Err("INCONCLUSIVE: observed competence sequence".into());
        }
        for output in outputs { finite(output)?; }
        self.bytes.push(candidate as u8);
        oracle::append_bytes(&mut self.bytes, &oracle::image(field)?);
        oracle::append_bytes(&mut self.bytes, &oracle::states(probes));
        oracle::append_bytes(&mut self.bytes, &oracle::states(outputs));
        self.bytes.extend_from_slice(&score.to_bits().to_le_bytes());
        self.scores.push(score.to_bits());
        Ok(())
    }
    fn finish(mut self, field: &FieldCognition, ring: &VecDeque<Array1<f32>>, applied: bool) -> Check<Step> {
        if self.scores.len() != 2 || ring.len() != 8 {
            return Err("INCONCLUSIVE: incomplete learning observation".into());
        }
        self.bytes.push(applied as u8);
        oracle::append_bytes(&mut self.bytes, &oracle::snapshot(field, ring)?);
        Ok(Step { bytes: self.bytes, before_bits: self.scores[0], after_bits: self.scores[1], applied })
    }
}

pub(super) fn native(field: &mut FieldCognition, ring: &mut VecDeque<Array1<f32>>,
    input: &Array1<f32>, cycle: u64) -> Check<Step>
{
    let mut observed = Observation::new(field, ring, input, cycle)?;
    let mut rng = StdRng::seed_from_u64(if cycle == 94 { 0xC1 } else { 0xC2 });
    let forward = field.forward_microcycles_with_receipt(input, 1, FieldPerceptSources::default(), &mut rng);
    observed.forward(field, &forward)?;
    let applied = c1_component_learn_with(field, forward.percept, ring, 0.05, 1.0,
        |field, target, lr, modulation, probes, eps| {
            field.learn_gated_with(target, lr, modulation, probes, eps,
                |evaluated, probes, candidate| {
                    // These are the actual native outputs used by its reduction.
                    // No second battery or observer forward is executed.
                    let outputs = evaluated.battery_probe_states_parallel(probes);
                    // The reduction owns its Vec; borrow the values for evidence
                    // before moving it. Copying arrays here does no forward/RNG.
                    let raw = outputs.clone();
                    let score = evaluated.battery_competence_from_states(outputs);
                    must(observed.evaluation(evaluated, probes, candidate, &raw, score));
                    score
                })
        }).map_err(|e| format!("INCONCLUSIVE: native receipt shape {e:?}"))?;
    observed.finish(field, ring, applied)
}

pub(super) struct Registered {
    pub(super) outcome: Check<Step>,
    pub(super) primary: Vec<u8>,
    pub(super) secondary: Vec<u8>,
    pub(super) context: trace::Context,
    pub(super) terminal_field: Vec<u8>,
}

pub(super) fn registered(field: &mut FieldCognition, ring: &mut VecDeque<Array1<f32>>,
    input: &Array1<f32>, cycle: u64, event_slots: usize) -> Check<Registered>
{
    if !(1..=MAX_EVENTS).contains(&event_slots) { return Err("INCONCLUSIVE: event slots".into()); }
    let storage = C1SecondaryRoute::component_event_storage_bytes();
    let budget = event_slots.checked_mul(storage).ok_or("INCONCLUSIVE: storage overflow")?;
    let route = C1SecondaryRoute::new(cycle, shape(), budget)
        .map_err(|e| format!("INCONCLUSIVE: secondary creation {e:?}"))?;
    let mut primary = primary::Primary::new(&route, if cycle == 94 { 0xC1 } else { 0xC2 })
        .map_err(|e| format!("INCONCLUSIVE: primary creation {e:?}"))?;
    let mut context = trace::Context {
        cycle, gain_bits: field.input_gain.to_bits(), ticks: field.forward_model.ticks as u64,
        shadow_seed: field.forward_model.shadow_seed, before_bits: 0, after_bits: 0,
        applied: false, budget, event_storage_bytes: storage,
    };
    // The route and field remain available for failure readback. A caught fault
    // NEVER permits cycle95; only the predeclared negative control expects one.
    let attempted = catch_unwind(AssertUnwindSafe(|| -> Check<Step> {
        route.admit(cycle, shape()).map_err(|e| format!("INCONCLUSIVE: admission {e:?}"))?;
        let mut observed = Observation::new(field, ring, input, cycle)?;
        let forward = field.forward_with_settler(input, 1, FieldPerceptSources::default(), &mut primary)
            .map_err(|e| format!("INCONCLUSIVE: registered forward {e:?}"))?;
        observed.forward(field, &forward)?;
        route.learning_gate(true, false, ring.len()).map_err(|e| format!("INCONCLUSIVE: gate {e:?}"))?;
        let applied = c1_component_learn_with(field, forward.percept, ring, 0.05, 1.0,
            |field, target, lr, modulation, probes, eps| {
                must(route.learning_begin(probes.len(), field.action_owner.is_bound(), lr, modulation)
                    .map_err(|e| format!("INCONCLUSIVE: learning begin {e:?}")));
                must(route.epsilon(eps).map_err(|e| format!("INCONCLUSIVE: epsilon {e:?}")));
                let applied = field.learn_gated_with(target, lr, modulation, probes, eps,
                    |evaluated, probes, candidate| {
                        let role = if candidate { ProbeRole::Candidate } else { ProbeRole::Incumbent };
                        let mut actual = None;
                        let score = must(evaluated.c1_battery_competence_observed(probes, &route, role,
                            |outputs| { actual = Some(outputs.to_vec()); })
                            .map_err(|e| format!("INCONCLUSIVE: competence {e:?}")));
                        let outputs = actual.unwrap_or_else(|| std::panic::panic_any("INCONCLUSIVE: missing actual outputs"));
                        must(observed.evaluation(evaluated, probes, candidate, &outputs, score));
                        score
                    });
                must(route.learning_finish(applied).map_err(|e| format!("INCONCLUSIVE: learning finish {e:?}")));
                applied
            }).map_err(|e| format!("INCONCLUSIVE: registered receipt shape {e:?}"))?;
        route.finish_cycle(cycle).map_err(|e| format!("INCONCLUSIVE: finish {e:?}"))?;
        route.validate_finished(cycle, primary.words.len()).map_err(|e| format!("INCONCLUSIVE: terminal {e:?}"))?;
        observed.finish(field, ring, applied)
    }));
    let outcome = match attempted { Ok(value) => value, Err(reason) => Err(panic_text(reason)) };
    if let Ok(step) = &outcome {
        context.before_bits = step.before_bits; context.after_bits = step.after_bits; context.applied = step.applied;
    }
    Ok(Registered { outcome, primary: primary.frame(), secondary: oracle::trace(&route)?,
        context, terminal_field: oracle::snapshot(field, ring)? })
}
