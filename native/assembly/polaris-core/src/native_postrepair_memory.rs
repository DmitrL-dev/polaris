//! Explicit first post-repair policy intervention. No learner/state replacement.
use super::*;
use serde::Serialize;
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum NativePolicyView { Acquired, FrozenPrior, ConstantRequest, ConstantIdle }

impl ResourceOwnerSession<'_> {
    // Only the owning repaired wrapper admits this route. The private initial
    // factor is genuine, captured before acquisition; callers cannot import it.
    pub(super) fn step_policy_view<F>(&mut self, ambient: &Array1<f32>,
        variant: PerceptInputVariant, evaluate: F, view: NativePolicyView,
        observer: &mut dyn FnMut(Value) -> Result<(), Error>)
        -> Result<ResourceOwnerStep, ResourceOwnerStepError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        if self.config.mode != EpistemicMode::Eta1 || self.initial_factor.observation_count() != 0 {
            return Err(self.failure(Error::AifUnknown, None, None));
        }
        let (input, metadata) = match self.prepare_input(ambient, variant) {
            Ok(prepared) => prepared,
            Err(error) => return Err(self.failure(error, None, None)),
        };
        self.retired = true;
        let native = self.owner.run_cycle(&input, evaluate);
        let result = (|| {
            validate_native_advance(metadata.next_cycle, self.owner.cycle,
                self.owner.metabolism.cycle, native.cycle)?;
            validate_owner_field(self.owner)?;
            let context = owner_view(self.owner, &self.config)?.stationary_context();
            let (choice, controls) = freeze_owner_choice_selected(&mut self.controller,
                self.owner, context, self.config.mode, &self.initial_factor,
                |acquired, _eta0, prior| {
                    let selected = match view {
                        NativePolicyView::Acquired => Some(acquired),
                        NativePolicyView::FrozenPrior => {
                            if prior.support != Support::PriorOnly { return Err(Error::AifUnknown); }
                            Some(prior)
                        },
                        NativePolicyView::ConstantRequest | NativePolicyView::ConstantIdle => None,
                    };
                    if let Some(d) = selected { return Ok((d.action, d.reason, Some(d.score))); }
                    match view {
                        NativePolicyView::ConstantRequest => Ok((super::super::super::Action::RequestLocalAbsorption,
                            ExperienceChoiceReason::PostRepairConstantRequest, None)),
                        NativePolicyView::ConstantIdle => Ok((super::super::super::Action::Idle,
                            ExperienceChoiceReason::PostRepairConstantIdle, None)),
                        _ => Err(Error::AifUnknown),
                    }
                })?;
            self.frozen_controls = Some(controls.clone());
            let c = &self.controller;
            let pending = c.pending.as_ref().ok_or(Error::NoPending)?;
            let factor = self.owner.active_inference.as_ref().ok_or(Error::AifUnknown)?
                .resource_factor.as_ref().ok_or(Error::AifUnknown)?;
            // This synchronous, read-only observer runs before next_condition
            // and mechanics. Failure retains Pending and retirement; no retry.
            observer(json!({"policy_view":view,"choice":choice,"draws":pending.draws,
                "field_context":pending.context,"pending_observed":pending.observed,
                "live_factor":{"wire":factor,"active":factor.active()},
                "initial_factor":{"wire":self.initial_factor,"active":self.initial_factor.active()},
                "policy_rng":c.rng.recipe(),"provider_rng":self.provider.recipe(),
                "world":c.world.checkpoint(&self.owner.metabolism),
                "owner_key":c.owner_key,"native":native,"input":metadata,
                "capabilities":{"idle":true,"absorption":true},
                "epistemic_config":"Eta1", "baseline_controls": controls_value(&controls),
                "boundary":"after_native_before_provider_draw_effect_and_feedback"}))?;
            self.finish_frozen_resource(&native, metadata.next_cycle, choice, controls)
        })();
        match result {
            Ok((resource, controls, support_after)) => {
                self.retired = false;
                Ok(ResourceOwnerStep {native, input:metadata, resource, controls, support_after})
            },
            Err(error) => {
                self.controller.retired = true;
                Err(self.failure(error, Some(native), Some(metadata.next_cycle)))
            },
        }
    }
}

fn decision_value(d: &ResourceDecisionReadout) -> Value {
    let support = match d.support {
        ResourceSupport::PriorOnly => json!({"kind":"PriorOnly"}),
        ResourceSupport::Observed {successes, failures} =>
            json!({"kind":"Observed","successes":successes,"failures":failures}),
    };
    json!({"action":d.action,"reason":d.reason,"score":d.score,"support":support,
        "predicted_success":d.predicted_success,
        "extrinsic_request_minus_idle":d.extrinsic_request_minus_idle,
        "parameter_information_nats":d.parameter_information_nats,
        "total_request_minus_idle":d.total_request_minus_idle,"eta":d.epistemic_coefficient})
}
fn controls_value(c: &ResourceDecisionControls) -> Value {
    json!({"cycle":c.cycle,"revision_before":c.revision_before,
        "eta1":decision_value(&c.eta1),"eta0":decision_value(&c.eta0),
        "eta1_sham":decision_value(&c.eta1_sham),"frozen_prior":decision_value(&c.frozen_prior)})
}
