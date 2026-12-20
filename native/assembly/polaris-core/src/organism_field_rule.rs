//! Explicit CPU engineering bridge to the actual Organism field owner.
//!
//! No lifecycle caller is installed by this module. Assessment proves only the
//! existing one-step field-rule contract, not task learning, behavioral identity,
//! external-action authority, persistence, or whole-runtime restore. Only a real
//! matrix commit invalidates the derived decoder; this module never refits it.

use crate::field_rule_contract::{
    ApplyMode, ApplyReceipt, ExplicitTrial, FieldRuleCandidate, FieldRuleSession,
    GeneratorIdentity, MatrixBits, RepresentationIdentity, RuleDecision, RuleError, RuleLimits,
};
use crate::lifecycle::Organism;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrganismFieldRuleError {
    MissingFieldHeart,
    ActiveActionSession,
    Rule(RuleError),
}

impl From<RuleError> for OrganismFieldRuleError {
    fn from(error: RuleError) -> Self {
        Self::Rule(error)
    }
}

impl std::fmt::Display for OrganismFieldRuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingFieldHeart => f.write_str("engineering field rule requires field_heart"),
            Self::ActiveActionSession => f.write_str("field action session owns the frozen operator"),
            Self::Rule(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for OrganismFieldRuleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MissingFieldHeart | Self::ActiveActionSession => None,
            Self::Rule(error) => Some(error),
        }
    }
}

impl Organism {
    /// Bind a bounded candidate to this owner's existing field_heart.
    ///
    /// This does not create an absent field, assess a candidate, or admit an
    /// action. It never targets the separate legacy nca_reasoning organ.
    pub fn prepare_engineering_field_rule(
        &self,
        representation: RepresentationIdentity,
        perception: MatrixBits,
        update: MatrixBits,
        generator: GeneratorIdentity,
        limits: RuleLimits,
    ) -> Result<FieldRuleCandidate, OrganismFieldRuleError> {
        let field = self
            .field_heart
            .as_ref()
            .ok_or(OrganismFieldRuleError::MissingFieldHeart)?;
        Ok(FieldRuleCandidate::prepare(
            field,
            representation,
            perception,
            update,
            generator,
            limits,
        )?)
    }

    /// Assess and optionally commit to this owner's actual field under one
    /// exclusive borrow, with exact parent checks at both existing boundaries.
    ///
    /// Only perception_w/update_w can change. The trial does not advance the
    /// owned field or any other organ. A committed operator invalidates the
    /// derived field_decoder; Unchanged, Disabled and errors preserve it.
    pub fn assess_apply_engineering_field_rule(
        &mut self,
        candidate: FieldRuleCandidate,
        representation: RepresentationIdentity,
        trial: ExplicitTrial<'_>,
        mode: ApplyMode,
        limits: RuleLimits,
    ) -> Result<ApplyReceipt, OrganismFieldRuleError> {
        if self.field_action_is_bound() {
            return Err(OrganismFieldRuleError::ActiveActionSession);
        }
        let transition = self.begin_owned_field_rule_transition(
            crate::live_field_provenance::FieldTransitionKind::EngineeringApply,
        );
        let result = (|| -> Result<ApplyReceipt, OrganismFieldRuleError> {
            let field = self
                .field_heart
                .as_mut()
                .ok_or(OrganismFieldRuleError::MissingFieldHeart)?;
            let mut session = FieldRuleSession::new(field, representation, limits)?;
            let checked = session.assess(candidate, trial)?;
            Ok(session.apply(checked, mode)?)
        })();
        self.finish_owned_field_rule_transition(transition);
        let receipt = result?;
        if receipt.decision == RuleDecision::Committed {
            self.field_decoder = None;
        }
        Ok(receipt)
    }
}
