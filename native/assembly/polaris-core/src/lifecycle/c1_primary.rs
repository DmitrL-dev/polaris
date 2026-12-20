//! Explicit, borrowed primary RNG at the actual lifecycle boundary.
//! Fixed C1 task evaluation and input validation; no full driver or branch owner.
//! Checkpoint restoration and whole-attempt panic handling remain external.
use super::{
    forward_field_percept_with, timed_forward_field_percept_with, CycleResult, EvalResult, Organism,
};
use super::c1_retained::{C1RetainedError, C1SuffixPermit};
use crate::c1_replay_rng::native::C1PrimaryForward;
use crate::c1_replay_rng::secondary::{C1SecondaryRoute, ProbeRole, SecondaryFault};
use crate::field_cognition::{FieldForward, FieldPerceptSources};
use crate::live_field_provenance::FieldTransitionKind;
use ndarray::Array1;
use crate::sensory_cortex::c1_inputs::C1TaskInput;
use crate::deep_thinking::c1_journal::C1DeepThinkingJournal;
use crate::deep_thinking::c1_history::route::C1HistoryRoute;
use crate::attractor_memory::c1_journal::C1AttractorJournal;
#[cfg(not(feature = "c1-cell-transaction-v1"))]
use crate::cell::c1_accuracy::C1AccuracyRoute;
#[cfg(feature = "c1-cell-transaction-v1")]
use crate::cell::c1_transaction::C1CellCheckpoint;
#[cfg(feature = "c1-astrocyte-checkpoint-v1")]
use crate::astrocyte_gate::c1_checkpoint::C1AstroPairCheckpoint;

const C1_INPUT_WIDTH: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum C1InputFault { ModelWidth, HiddenWidth, InputWidth, NonfiniteInput }

/// Check metadata and values before constructing runtime or entering lifecycle.
/// No padding, truncation, normalization, zero substitution or token fallback.
/// This does not prove that input bytes match the frozen class/token bank.
fn validate_c1_input(
    input: &Array1<f32>, model_width: usize, hidden_width: usize,
) -> Result<(), C1InputFault> {
    if model_width != C1_INPUT_WIDTH { return Err(C1InputFault::ModelWidth); }
    if hidden_width != C1_INPUT_WIDTH { return Err(C1InputFault::HiddenWidth); }
    if input.len() != C1_INPUT_WIDTH { return Err(C1InputFault::InputWidth); }
    if !input.iter().all(|value| value.is_finite()) { return Err(C1InputFault::NonfiniteInput); }
    Ok(())
}

/// Same task reward/event as the v6 driver, with no caller-supplied closure or
/// read of hidden state, class, branch, decoder, time, environment or RNG.
fn c1_task_evaluator(_hidden: &Array1<f32>) -> EvalResult {
    EvalResult { score: -0.1_f32, event_type: "learn".to_string() }
}

/// Borrowed one-use RNG, two observer journals and a history route for the same call. No branch ID,
/// observer callback or new source authority is exposed to the organism.
pub(super) struct C1CycleRuntime<'scope> {
    // Proposed source privacy boundary; not a compiled/typechecked guarantee.
    _entry_checked: (),
    pub(super) primary: &'scope mut C1PrimaryForward,
    pub(super) journal: &'scope mut C1DeepThinkingJournal,
    pub(super) history: &'scope mut C1HistoryRoute,
    pub(super) attractor: &'scope mut C1AttractorJournal,
    #[cfg(not(feature = "c1-cell-transaction-v1"))]
    pub(super) accuracy: &'scope mut C1AccuracyRoute,
    #[cfg(feature = "c1-cell-transaction-v1")]
    pub(super) cell: &'scope mut C1CellCheckpoint,
    #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
    pub(super) astro: &'scope mut C1AstroPairCheckpoint,
}

impl Organism {
    /// Keep the real learning helper, receipt/ring and provenance transition.
    /// Only its competence evaluations receive the explicit registered route.
    pub(super) fn c1_learn_field_heart_percept(
        &mut self,
        percept: crate::field_cognition::EffectivePerceptReceipt,
        lr: f32,
        modulation: f32,
        route: &C1SecondaryRoute,
    ) -> Option<Result<bool, crate::field_cognition::FieldPerceptShapeMismatch>> {
        if !crate::field_cognition::research_gate_from_start_enabled() {
            std::panic::panic_any(route.reject(SecondaryFault::Profile));
        }
        self.learn_field_heart_percept_with(percept, lr, modulation,
            |field, percept, battery, lr, modulation| {
                route.learning_begin(battery.len(), field.action_owner().is_bound(), lr, modulation)
                    .unwrap_or_else(|fault| std::panic::panic_any(fault));
                let result = super::learn_field_percept_with(field, percept, battery, lr, modulation,
                    |field, target, lr, modulation, probes, eps| {
                        route.epsilon(eps).unwrap_or_else(|fault| std::panic::panic_any(fault));
                        field.learn_gated_with(target, lr, modulation, probes, eps,
                            |field, probes, candidate| {
                                let role = if candidate { ProbeRole::Candidate } else { ProbeRole::Incumbent };
                                field.c1_battery_competence(probes, route, role)
                                    .unwrap_or_else(|fault| std::panic::panic_any(route.reject(fault)))
                            })
                    });
                match result {
                    Ok(applied) => {
                        route.learning_finish(applied).unwrap_or_else(|fault| std::panic::panic_any(fault));
                        Ok(applied)
                    }
                    Err(_) => std::panic::panic_any(route.reject(SecondaryFault::Geometry)),
                }
            })
    }

    /// Task suffix only: history cycles use their native zero-score path.
    /// A future attempt controller owns the original organism and these tokens.
    /// Every panic, including failed input validation, invalidates that attempt;
    /// this method does not itself implement a durable fault ledger or retry gate.
    pub(super) fn run_cycle_c1(
        &mut self,
        permit: &mut C1SuffixPermit<'_>,
        task_input: &C1TaskInput<'_, '_>,
        replay: &mut C1PrimaryForward,
        journal: &mut C1DeepThinkingJournal,
        history: &mut C1HistoryRoute,
        attractor: &mut C1AttractorJournal,
        #[cfg(not(feature = "c1-cell-transaction-v1"))]
        accuracy: &mut C1AccuracyRoute,
        #[cfg(feature = "c1-cell-transaction-v1")]
        cell: &mut C1CellCheckpoint,
        #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
        astro: &mut C1AstroPairCheckpoint,
    ) -> Result<CycleResult, C1RetainedError> {
        permit.check_entry(self.cycle)?;
        let input = task_input.checked_before_cycle(self.cycle)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        validate_c1_input(input, self.cell.d_model, self.cell.h.len())
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        let mut runtime = C1CycleRuntime {
            _entry_checked: (),
            primary: replay, journal, history, attractor,
            #[cfg(not(feature = "c1-cell-transaction-v1"))]
            accuracy,
            #[cfg(feature = "c1-cell-transaction-v1")]
            cell,
            #[cfg(feature = "c1-astrocyte-checkpoint-v1")]
            astro,
        };
        Ok(self.run_cycle_impl(
            input,
            c1_task_evaluator,
            Some(&mut runtime),
        ))
    }

    /// Keep the owner's transition and production preparation/timing around C1.
    pub(super) fn c1_forward_field_heart_percept(
        &mut self,
        input: &Array1<f32>,
        text_input: Option<&Array1<f32>>,
        sources: FieldPerceptSources,
        microcycles: usize,
        replay: &mut C1PrimaryForward,
    ) -> FieldForward {
        #[cfg(feature = "c1-side-input-gate-v1")]
        super::c1_side_input::validate_primary_side_input(text_input, sources)
            .unwrap_or_else(|fault| std::panic::panic_any(fault));
        let start = self.begin_owned_field_rule_transition(FieldTransitionKind::NativeForward);
        let field = self.field_heart.as_mut().unwrap_or_else(|| {
            std::panic::panic_any(super::c1_environment::C1EnvironmentFault::MissingPrimaryField)
        });
        let result = timed_forward_field_percept_with(
            &mut self.substrate_sensor,
            self.cell.d_model,
            field,
            input,
            text_input,
            sources,
            microcycles,
            |field, input, text_input, sources, microcycles| {
                forward_field_percept_with(
                    field,
                    input,
                    text_input,
                    sources,
                    microcycles,
                    |field, percept, microcycles, sources| {
                        field
                            .forward_c1_with_receipt(percept, microcycles, sources, replay)
                            .unwrap_or_else(|error| std::panic::panic_any(error))
                    },
                )
            },
        );
        self.finish_owned_field_rule_transition(start);
        result
    }
}

#[cfg(test)]
mod tests;
