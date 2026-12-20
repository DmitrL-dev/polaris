//! Explicit, off-default original-field action wiring. The sandbox has no
//! external effectors. Source fixtures and runtime admission are separate.
//! Ordinary persistence retains learned data but never execution authority.

use crate::field_action_session::{
    Action, ActionSession, ActionSessionConfig, ActionSessionCounters,
    ActionSessionError, ActionSessionStatus, ImmutableBinding, IdleSessionSnapshot,
    StepReport, FIELD_ACTION_FEATURE_LEN, ActionSessionMode, ActionChoice, ActionOutcome,
    OwnedGoalObservation, PolicyDraws, ExperienceStepReport,
};
use crate::field_cognition::{FieldCognition, FieldForward, FieldPerceptSources};
use crate::field_action_experience::{GoalPosition, ExperienceMemory};
use rand::{RngCore, SeedableRng};
use crate::field_rule_contract::{parent_binding, RepresentationIdentity, RuleError, RuleLimits, StateSpace};
use crate::lifecycle::{timed_forward_field_percept, Organism};
use ndarray::{Array1, Array2};
use sha2::{Digest, Sha256};

const CONTRACT: &[u8] = b"polaris-owned-full-field-forward-action-wiring-v1";
const SELECTORS: &[&str] = &[
    "POLARIS_FIELD_SETTLE_STEPS", "POLARIS_FIELD_INPUT_GAIN",
    "POLARIS_FIELD_FOLD_PERCEPT", "POLARIS_FIELD_MIN_SEED_RMS",
    "POLARIS_FIELD_MEANONLY", "POLARIS_FIELD_DEAD_GUARD",
    "POLARIS_NCA_PARALLEL", "POLARIS_NCA_PAR_MIN_CELLS", "POLARIS_NCA_PAR_READ",
    "POLARIS_FORWARD_MODEL_STEPS",
    "POLARIS_FORWARD_MODEL_INTERVAL", "POLARIS_FORWARD_SHUFFLE_DEPTH",
];

#[derive(Debug)]
pub enum FieldActionWiringError {
    MissingField,
    ExistingSession,
    Disabled,
    Unsupported(&'static str),
    Session(ActionSessionError),
    Rule(RuleError),
}
impl From<ActionSessionError> for FieldActionWiringError {
    fn from(e: ActionSessionError) -> Self { Self::Session(e) }
}
impl From<RuleError> for FieldActionWiringError {
    fn from(e: RuleError) -> Self { Self::Rule(e) }
}
impl std::fmt::Display for FieldActionWiringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for FieldActionWiringError {}

/// The narrow V1 has no runtime env overrides. Effective OnceLock values are
/// nevertheless included below: current strings alone do not describe them.
fn validate_selectors() -> Result<(), FieldActionWiringError> {
    if cfg!(feature = "gpu") || cfg!(feature = "cuda-kernels") || cfg!(feature = "tensor_cores") {
        return Err(FieldActionWiringError::Unsupported("CPU-only build required"));
    }
    if std::env::var_os("POLARIS_FORWARD_MODEL").as_deref() != Some(std::ffi::OsStr::new("0")) {
        return Err(FieldActionWiringError::Unsupported("forward shadow must explicitly be disabled"));
    }
    if SELECTORS.iter().any(|key| std::env::var_os(key).is_some()) {
        return Err(FieldActionWiringError::Unsupported("field forward selector present"));
    }
    Ok(())
}

/// A new actual-forward domain wraps the older explicit-step rule digest.
/// Dynamic state/counters are deliberately excluded from immutable binding;
/// delayed credit belongs to the stored choice features, not today's grid.
pub(crate) fn field_action_binding(field: &FieldCognition) -> Result<ImmutableBinding, FieldActionWiringError> {
    validate_selectors()?;
    let n = &field.nca;
    if (n.height, n.width, n.n_identity_channels, n.n_goal_channels, n.n_state_channels) != (4,4,4,0,32)
        || n.grid.dim() != (4,4,36)
        || !n.grid.is_standard_layout() || !n.perception_w.is_standard_layout()
        || !n.update_w.is_standard_layout() || !n.percept_kernels.is_standard_layout()
        || n.perception_w.dim() != (96,96) || n.update_w.dim() != (96,32)
        || n.percept_kernels.dim() != (0,3,3) || !n.percept_scales.is_empty()
        || n.gate_enabled || !n.gate_logit.is_empty()
        || !(1..=8).contains(&field.settle_steps)
        || !(0.0..=1.0).contains(&field.input_gain)
        || !field.action_telemetry_is_bounded()
    {
        return Err(FieldActionWiringError::Unsupported("bounded 4x4x32 legacy CPU field required"));
    }
    if field.action_forward_model_descriptor()[0] != 0 {
        return Err(FieldActionWiringError::Unsupported("cached forward shadow is enabled"));
    }
    let encoder = Sha256::digest(b"actual-timed-forward/no-text/no-env-overrides/v1").into();
    let readout = Sha256::digest(b"full-row-major-HWC-512/f64-L2max1-bias/recall-off/v1").into();
    let bound = parent_binding(field, RepresentationIdentity {
        space: StateSpace::FullSpatialField, encoder, readout,
    }, RuleLimits {
        max_tensor_elements: 9216, max_working_bytes: 512 * 1024,
        max_checkpoint_bytes: 0,
    })?;
    let mut h = Sha256::new();
    h.update(CONTRACT);
    h.update(bound.rule.0);
    h.update(bound.configuration.0);
    h.update(bound.representation.0);
    h.update(1_u64.to_le_bytes()); // exactly one actual microcycle
    for v in field.action_forward_model_descriptor() { h.update(v.to_le_bytes()); }
    for y in 0..4 { for x in 0..4 { for c in 0..4 {
        h.update(n.grid[[y,x,c]].to_bits().to_le_bytes());
    }}}
    Ok(ImmutableBinding::new(h.finalize().into()))
}

fn preflight_forward(field: &FieldCognition, session: &ActionSession,
                     input: &Array1<f32>, has_text: bool, microcycles: usize)
                     -> Result<(), FieldActionWiringError> {
    if session.mode() != ActionSessionMode::LegacyDisplacementV1 {
        return Err(FieldActionWiringError::Unsupported("Goal mode requires the owned-world sensor API"));
    }
    if has_text || microcycles != 1 || input.is_empty() || input.len() > 512
        || input.iter().any(|v| !v.is_finite()) {
        return Err(FieldActionWiringError::Unsupported("bounded finite non-text input required"));
    }
    let binding = field_action_binding(field)?;
    session.preflight_owned_forward(field.action_owner(), &binding)?;
    Ok(())
}

/// Validate the actual producer's immutable representation/config boundary.
fn validate_actual_forward(field: &FieldCognition, session: &ActionSession,
                           forward: &FieldForward) -> Result<ImmutableBinding, FieldActionWiringError> {
    let binding = field_action_binding(field)?;
    let shape = forward.percept.shape();
    let actual = forward.percept.config();
    if (shape.height, shape.width, shape.state_channels) != (4,4,32)
        || actual.effective_microcycles != 1
        || actual.effective_settle_steps != field.settle_steps
        || actual.effective_input_gain_bits != field.input_gain.to_bits()
        || forward.percept.sources().text_blended {
        return Err(FieldActionWiringError::Unsupported("actual forward receipt mismatch"));
    }
    session.preflight(field.action_owner(), &binding)?;
    Ok(binding)
}

/// Both policies execute exactly this owned dispatch/readback path. No policy
/// receives the world or its action-to-displacement implementation.
fn dispatch_and_observe(field: &FieldCognition, session: &mut ActionSession,
                        binding: &ImmutableBinding, choice: &ActionChoice)
                        -> Result<ActionOutcome, FieldActionWiringError> {
    let acceptance = session.dispatch(field.action_owner(), binding, choice)?;
    Ok(session.observe_outcome(field.action_owner(), binding, &acceptance)?)
}

/// Legacy wrapper used by the existing lifecycle and legacy explicit owner API.
/// An ordinary caller-supplied percept is never promoted to an owned Goal frame.
pub(crate) fn consume_owned_forward(field: &FieldCognition, session: &mut ActionSession,
                                   forward: &FieldForward) -> Result<StepReport, FieldActionWiringError> {
    if session.mode() != ActionSessionMode::LegacyDisplacementV1 {
        return Err(FieldActionWiringError::Unsupported("Goal mode requires an owned observation request"));
    }
    let binding = validate_actual_forward(field, session, forward)?;
    let state = forward.state.as_slice().ok_or(FieldActionWiringError::Unsupported("noncontiguous full readout"))?;
    let frame = session.observe_actual_forward(field.action_owner(), &binding, state)?;
    let choice = session.choose(field.action_owner(), &binding, frame)?;
    let outcome = dispatch_and_observe(field, session, &binding, &choice)?;
    Ok(session.update(field.action_owner(), &binding, &outcome)?)
}

fn consume_owned_goal_forward(field: &FieldCognition, session: &mut ActionSession,
                              forward: &FieldForward, request: OwnedGoalObservation,
                              policy_rng: &mut rand::rngs::StdRng)
                              -> Result<ExperienceStepReport, FieldActionWiringError> {
    let binding = validate_actual_forward(field, session, forward)?;
    let state = forward.state.as_slice().ok_or(FieldActionWiringError::Unsupported("noncontiguous full readout"))?;
    let seed = forward.percept.seed().as_slice().ok_or(FieldActionWiringError::Unsupported("noncontiguous observed seed"))?;
    let frame = session.observe_owned_goal_forward(field.action_owner(), &binding, &request, seed, state)?;
    // Fixed consumption after actual finite-frame admission, independent of the
    // exploration/retrieval/tie branch. Field RNG belongs to the producer only.
    let explore_draw = policy_rng.next_u64();
    let tie_draw = policy_rng.next_u64();
    let babble_draw = policy_rng.next_u64();
    let draws = PolicyDraws::new(explore_draw, tie_draw, babble_draw);
    let choice = session.choose_experience(field.action_owner(), &binding, frame, request, draws)?;
    let outcome = dispatch_and_observe(field, session, &binding, &choice)?;
    Ok(session.commit_experience(field.action_owner(), &binding, &outcome)?)
}

/// Two independent owned streams. The fixed domain salts and rand version are
/// part of this source contract; neither stream aliases thread_rng.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExperienceGoalRngs {
    field: rand::rngs::StdRng,
    policy: rand::rngs::StdRng,
}
impl ExperienceGoalRngs {
    pub fn from_seed(seed: u64) -> Self {
        Self { field: rand::rngs::StdRng::seed_from_u64(seed ^ 0x4558_5046_4945_4c44),
               policy: rand::rngs::StdRng::seed_from_u64(seed ^ 0x4558_5050_4f4c_4943) }
    }
    /// Read-only reproducibility views; no mutable stream or action authority is exported.
    pub fn field_state(&self) -> &rand::rngs::StdRng { &self.field }
    pub fn policy_state(&self) -> &rand::rngs::StdRng { &self.policy }
}

impl Organism {
    /// Explicit opt-in only. Existing retained data, even UNBOUND, cannot be
    /// silently overwritten by start. This does not create an absent field.
    pub fn start_field_action_sandbox(&mut self, config: ActionSessionConfig) -> Result<(), FieldActionWiringError> {
        if self.field_action_session.is_some() { return Err(FieldActionWiringError::ExistingSession); }
        config.validate()?;
        let field = self.field_heart.as_mut().ok_or(FieldActionWiringError::MissingField)?;
        let binding = field_action_binding(field)?;
        field.action_owner_mut().mint()?;
        match ActionSession::new(field.action_owner(), binding, config) {
            Ok(session) => { self.field_action_session = Some(session); Ok(()) }
            Err(error) => { field.action_owner_mut().revoke(); Err(error.into()) }
        }
    }

    /// Explicit first-version Goal owner API. It does not arm ordinary run_cycle
    /// or silently convert an existing legacy/unbound session.
    pub fn start_experience_goal_sandbox(&mut self, config: ActionSessionConfig) -> Result<(), FieldActionWiringError> {
        if self.field_action_session.is_some() { return Err(FieldActionWiringError::ExistingSession); }
        config.validate()?;
        let field = self.field_heart.as_mut().ok_or(FieldActionWiringError::MissingField)?;
        let binding = field_action_binding(field)?;
        field.action_owner_mut().mint()?;
        match ActionSession::new_experience(field.action_owner(), binding, config) {
            Ok(session) => { self.field_action_session = Some(session); Ok(()) }
            Err(error) => { field.action_owner_mut().revoke(); Err(error.into()) }
        }
    }

    pub fn field_action_mode(&self) -> Option<ActionSessionMode> {
        self.field_action_session.as_ref().map(|s| s.mode())
    }
    pub fn field_action_experience_memory(&self) -> Option<&ExperienceMemory> {
        self.field_action_session.as_ref().and_then(|s| s.experience_memory())
    }

    /// Sensor data come from this session's actual world. No caller percept,
    /// action label, external reward or evaluator identifier is accepted.
    pub fn step_experience_goal_sandbox(&mut self, goal: GoalPosition, rngs: &mut ExperienceGoalRngs)
        -> Result<ExperienceStepReport, FieldActionWiringError> {
        let field = self.field_heart.as_mut().ok_or(FieldActionWiringError::MissingField)?;
        let session = self.field_action_session.as_mut().ok_or(FieldActionWiringError::Disabled)?;
        let binding = field_action_binding(field)?;
        let request = session.prepare_owned_goal_observation(field.action_owner(), &binding, goal)?;
        let input = Array1::from_iter(request.seed().iter().copied());
        let sources = FieldPerceptSources { reafferent: true, ..Default::default() };
        let actual = timed_forward_field_percept(&mut self.substrate_sensor, self.cell.d_model,
            field, &input, None, sources, 1, &mut rngs.field);
        match consume_owned_goal_forward(field, session, &actual, request, &mut rngs.policy) {
            Ok(report) => Ok(report),
            Err(error) => { session.revoke(); field.action_owner_mut().revoke(); Err(error) }
        }
    }

    pub fn field_action_status(&self) -> Option<ActionSessionStatus> {
        self.field_action_session.as_ref().map(|session| {
            if self.field_heart.as_ref().and_then(|field| field_action_binding(field).ok()
                .map(|binding| session.preflight(field.action_owner(), &binding).is_ok())).unwrap_or(false) {
                session.status()
            } else { ActionSessionStatus::Unbound }
        })
    }

    pub(crate) fn field_action_is_bound(&self) -> bool {
        match (&self.field_action_session, &self.field_heart) {
            (Some(session), Some(field)) => session.matches_owner(field.action_owner()),
            _ => false,
        }
    }

    pub fn field_action_head(&self, action: Action) -> Option<&[f64; FIELD_ACTION_FEATURE_LEN]> {
        self.field_action_session.as_ref().map(|s| s.head_row(action))
    }
    pub fn field_action_counters(&self) -> Option<ActionSessionCounters> {
        self.field_action_session.as_ref().map(|s| s.counters())
    }
    pub fn field_action_position(&self) -> Option<i8> {
        self.field_action_session.as_ref().map(|s| s.position())
    }

    pub fn revoke_field_action_session(&mut self) {
        if let Some(session) = self.field_action_session.as_mut() { session.revoke(); }
        if let Some(field) = self.field_heart.as_mut() { field.action_owner_mut().revoke(); }
    }

    pub(crate) fn preflight_field_action_forward(&self, input: &Array1<f32>, has_text: bool,
                                                microcycles: usize) -> Result<(), FieldActionWiringError> {
        // None and ordinary restored UNBOUND data leave the legacy path inert.
        let Some(session) = self.field_action_session.as_ref().filter(|s| s.is_bound()) else { return Ok(()); };
        let field = self.field_heart.as_ref().ok_or(FieldActionWiringError::MissingField)?;
        preflight_forward(field, session, input, has_text, microcycles)
    }

    /// No run_cycle, organs, external effectors or hidden RNG are invoked.
    /// The actual field producer and adapter are the same ones wired in run_cycle.
    pub fn step_field_action_sandbox<R: rand::Rng + ?Sized>(&mut self, input: &Array1<f32>, rng: &mut R)
        -> Result<StepReport, FieldActionWiringError> {
        let field = self.field_heart.as_mut().ok_or(FieldActionWiringError::MissingField)?;
        let session = self.field_action_session.as_mut().ok_or(FieldActionWiringError::Disabled)?;
        preflight_forward(field, session, input, false, 1)?;
        let actual = timed_forward_field_percept(&mut self.substrate_sensor, self.cell.d_model,
            field, input, None, FieldPerceptSources::default(), 1, rng);
        match consume_owned_forward(field, session, &actual) {
            Ok(report) => Ok(report),
            Err(error) => { session.revoke(); field.action_owner_mut().revoke(); Err(error) }
        }
    }
}

/// In-memory idle snapshot for this isolated owner API, not whole-organism
/// persistence. Resource telemetry is not rewound: replay costs remain charged.
/// The explicit RNG type is fixed and bounded; arbitrary Clone implementations
/// are not part of the snapshot contract.
pub struct FieldActionIdleSnapshot {
    field: FieldCognition,
    session: IdleSessionSnapshot,
    rng: rand::rngs::StdRng,
    dense_model_dim: usize,
}

fn logical_field_copy(field: &FieldCognition) -> Result<FieldCognition, FieldActionWiringError> {
    field_action_binding(field)?;
    let p = Array2::from_shape_vec((96,96), field.nca.perception_w.iter().copied().collect())
        .map_err(|_| FieldActionWiringError::Unsupported("perception layout"))?;
    let u = Array2::from_shape_vec((96,32), field.nca.update_w.iter().copied().collect())
        .map_err(|_| FieldActionWiringError::Unsupported("update layout"))?;
    let nca = crate::field_rule_contract::logical_trial_copy(&field.nca, p, u)?;
    Ok(FieldCognition::from_parts(nca, field.settle_steps, field.input_gain, field.action_telemetry_copy()))
}

impl Organism {
    pub fn snapshot_field_action_idle(&self, rng: &rand::rngs::StdRng) -> Result<FieldActionIdleSnapshot, FieldActionWiringError> {
        self.snapshot_action_idle_inner(rng, ActionSessionMode::LegacyDisplacementV1)
    }

    fn snapshot_action_idle_inner(&self, rng: &rand::rngs::StdRng, mode: ActionSessionMode)
        -> Result<FieldActionIdleSnapshot, FieldActionWiringError> {
        let field = self.field_heart.as_ref().ok_or(FieldActionWiringError::MissingField)?;
        let session = self.field_action_session.as_ref().ok_or(FieldActionWiringError::Disabled)?;
        if session.mode() != mode { return Err(ActionSessionError::ModeMismatch.into()); }
        session.preflight(field.action_owner(), &field_action_binding(field)?)?;
        let data = session.snapshot_idle_data()?;
        Ok(FieldActionIdleSnapshot { field: logical_field_copy(field)?, session: data,
            rng: rng.clone(), dense_model_dim: self.cell.d_model })
    }

    pub fn restore_field_action_idle(&mut self, saved: FieldActionIdleSnapshot, rng: &mut rand::rngs::StdRng)
        -> Result<(), FieldActionWiringError> {
        self.restore_action_idle_inner(saved, rng, ActionSessionMode::LegacyDisplacementV1)
    }

    fn restore_action_idle_inner(&mut self, saved: FieldActionIdleSnapshot, rng: &mut rand::rngs::StdRng,
                                 mode: ActionSessionMode) -> Result<(), FieldActionWiringError> {
        let field = self.field_heart.as_ref().ok_or(FieldActionWiringError::MissingField)?;
        let session = self.field_action_session.as_ref().ok_or(FieldActionWiringError::Disabled)?;
        if session.mode() != mode { return Err(ActionSessionError::ModeMismatch.into()); }
        session.preflight(field.action_owner(), &field_action_binding(field)?)?;
        let _current_idle = session.snapshot_idle_data()?;
        session.check_snapshot_origin(&saved.session)?;
        if self.cell.d_model != saved.dense_model_dim {
            return Err(FieldActionWiringError::Unsupported("snapshot owner dimension"));
        }
        let mut replacement = saved.field;
        let binding = field_action_binding(&replacement)?;
        replacement.action_owner_mut().mint()?;
        let restored = ActionSession::restore_idle_for_aggregate(replacement.action_owner(), &binding, saved.session)?;
        // Everything fallible is complete. Only this explicit isolated subset swaps.
        // Even equal rule bytes do not make an explicit body restore a new
        // provenance origin. Failed restores above leave this owner unchanged.
        self.invalidate_field_rule_provenance("isolated-idle-field-restore");
        self.field_heart = Some(replacement);
        self.field_action_session = Some(restored);
        *rng = saved.rng;
        Ok(())
    }
}

/// Goal snapshot always carries both streams. Its private inner snapshot cannot
/// be passed to the public single-RNG legacy restore API.
pub struct ExperienceGoalIdleSnapshot {
    inner: FieldActionIdleSnapshot,
    policy_rng: rand::rngs::StdRng,
}
impl Organism {
    pub fn snapshot_experience_goal_idle(&self, rngs: &ExperienceGoalRngs)
        -> Result<ExperienceGoalIdleSnapshot, FieldActionWiringError> {
        let inner = self.snapshot_action_idle_inner(&rngs.field, ActionSessionMode::ExperienceGoalV1)?;
        Ok(ExperienceGoalIdleSnapshot { inner, policy_rng: rngs.policy.clone() })
    }

    pub fn restore_experience_goal_idle(&mut self, saved: ExperienceGoalIdleSnapshot, rngs: &mut ExperienceGoalRngs)
        -> Result<(), FieldActionWiringError> {
        self.restore_action_idle_inner(saved.inner, &mut rngs.field, ActionSessionMode::ExperienceGoalV1)?;
        rngs.policy = saved.policy_rng;
        Ok(())
    }
}
