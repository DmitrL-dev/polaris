//! Opt-in, bounded CPU action-credit wiring and own-experience goal policy.
//! No external effector, I/O, hidden RNG, or evaluator-fed recall.
//!
//! Runtime authority is process-local and is deliberately absent after ordinary
//! Clone/serde. Durable data is bounded. Only trusted crate adapters may pass
//! the state immediately returned by the owned, actual full-field producer.
//! This module does not authenticate an arbitrary public `FieldForward`.
//! Source fixtures below are authored but were NOT executed for this slice.

use crate::field_action_experience::{
    ExperienceContext, ExperienceMemory, ExperienceMemoryError, GoalPosition,
    MemoryStamp, ObservedPosition,
};
use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

pub const FIELD_ACTION_SHAPE: [usize; 3] = [4, 4, 32];
pub const FIELD_ACTION_STATE_LEN: usize = 512;
pub const FIELD_ACTION_FEATURE_LEN: usize = 513;
pub const FIELD_ACTION_MAX_ACTIONS: u64 = 64;
const MAX_FORWARDS: u64 = 256;
/// floor(2^64 / 10); equality deliberately takes the exploitation branch.
pub const EXPERIENCE_EXPLORATION_THRESHOLD: u64 = 1_844_674_407_370_955_161;
const LEARNING_RATE: f64 = 0.05;
const MIN_POSITION: i8 = -8;
const MAX_POSITION: i8 = 8;
static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Action {
    A,
    B,
}

impl Action {
    fn index(self) -> usize {
        match self { Self::A => 0, Self::B => 1 }
    }

    fn displacement(self) -> i8 {
        match self { Self::A => -1, Self::B => 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionSessionStatus { Unbound, Idle, Pending, Accepted }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionSessionError {
    Unbound,
    AlreadyBound,
    WrongOwner,
    BindingMismatch,
    IdentityExhausted,
    InvalidConfig,
    InvalidRetainedData,
    ShapeMismatch,
    NonFinite,
    PendingExists,
    NoPending,
    StaleFrame,
    ForeignReceipt,
    DuplicateDispatch,
    DuplicateOutcome,
    OutcomeBeforeAcceptance,
    OutcomeNotObserved,
    WorldMismatch,
    BoundaryRejected,
    ActionLimit,
    ForwardLimit,
    CounterExhausted,
    SnapshotNotIdle,
    ModeMismatch,
    ObservationMismatch,
    ExperienceMemory(ExperienceMemoryError),
}

impl fmt::Display for ActionSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{self:?}") }
}

impl std::error::Error for ActionSessionError {}

impl From<ExperienceMemoryError> for ActionSessionError {
    fn from(error: ExperienceMemoryError) -> Self { Self::ExperienceMemory(error) }
}

/// Immutable session semantics. Existing data always retains its original mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionSessionMode { LegacyDisplacementV1, ExperienceGoalV1 }

/// Exactly three policy draws, obtained only after admission of the actual frame.
/// This type has no field RNG and cannot obtain world state or correct actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PolicyDraws { explore: u64, tie: u64, babble: u64 }

impl PolicyDraws {
    pub(crate) fn new(explore: u64, tie: u64, babble: u64) -> Self { Self { explore, tie, babble } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExperienceChoiceReason { NoExperience, Exploration, Memory,
    #[cfg(feature="aif-resource-beta-v1")] AifParameterPrior,
    #[cfg(feature="aif-resource-beta-v1")] AifParameterPosterior,
    #[cfg(feature="postrepair-memory-v1")] PostRepairConstantRequest,
    #[cfg(feature="postrepair-memory-v1")] PostRepairConstantIdle,
}

/// Goal reports deliberately contain no signed-displacement prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExperienceStepReport {
    pub action: Action,
    pub goal: GoalPosition,
    pub before_position: i8,
    pub after_position: i8,
    pub memory_revision: u64,
    pub memory_len: usize,
    pub reason: ExperienceChoiceReason,
    pub distance: Option<f64>,
}

/// Bounded world and budget inputs shared by the two separate constructors.
/// Each immutable mode fixes its representation, policy and update semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionSessionConfig {
    pub initial_position: i8,
    pub max_actions: u64,
}

impl Default for ActionSessionConfig {
    fn default() -> Self { Self { initial_position: 0, max_actions: 64 } }
}

impl ActionSessionConfig {
    pub fn validate(self) -> Result<(), ActionSessionError> {
        if !(MIN_POSITION..=MAX_POSITION).contains(&self.initial_position)
            || self.max_actions == 0 || self.max_actions > FIELD_ACTION_MAX_ACTIONS
        {
            return Err(ActionSessionError::InvalidConfig);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity(u64);

fn mint_identity() -> Result<Identity, ActionSessionError> {
    mint_identity_from(&NEXT_IDENTITY)
}

fn mint_identity_from(allocator: &AtomicU64) -> Result<Identity, ActionSessionError> {
    // u64::MAX is an exhaustion sentinel; neither zero nor a wrapped key can
    // ever be issued. Relaxed is sufficient for uniqueness, not data publication.
    allocator.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        if next == 0 { None } else { next.checked_add(1) }
    }).map(Identity).map_err(|_| ActionSessionError::IdentityExhausted)
}

#[derive(Debug, Default)]
pub(crate) struct ActionOwnerSlot(Option<Identity>);

impl Clone for ActionOwnerSlot {
    fn clone(&self) -> Self { Self::default() }
}

impl ActionOwnerSlot {
    pub(crate) fn mint(&mut self) -> Result<(), ActionSessionError> {
        if self.0.is_some() { return Err(ActionSessionError::AlreadyBound); }
        let identity = mint_identity()?;
        self.0 = Some(identity);
        Ok(())
    }

    pub(crate) fn revoke(&mut self) { self.0 = None; }

    pub(crate) fn is_bound(&self) -> bool { self.0.is_some() }

    fn identity(&self) -> Result<Identity, ActionSessionError> {
        self.0.ok_or(ActionSessionError::Unbound)
    }
}

/// Digest data, never runtime authority. The closed producer adapter constructs
/// a domain-separated digest covering the immutable rule and complete effective
/// forward contract. It must not relabel the narrower rule-checkpoint digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ImmutableBinding([u8; 32]);

impl ImmutableBinding {
    pub(crate) fn new(digest: [u8; 32]) -> Self { Self(digest) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RuntimeIdentity { owner: Identity, epoch: Identity }

#[derive(Debug, Default)]
struct RuntimeBindingSlot(Option<RuntimeIdentity>);

impl Clone for RuntimeBindingSlot {
    fn clone(&self) -> Self { Self::default() }
}

/// Fixed stack storage: an attacker-controlled sequence never allocates a Vec.
#[derive(Clone, Debug, PartialEq)]
struct FixedF64<const N: usize>([f64; N]);

impl<const N: usize> Serialize for FixedF64<N> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tuple = serializer.serialize_tuple(N)?;
        for value in &self.0 { tuple.serialize_element(value)?; }
        tuple.end()
    }
}

impl<'de, const N: usize> Deserialize<'de> for FixedF64<N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FixedVisitor<const N: usize>;
        impl<'de, const N: usize> Visitor<'de> for FixedVisitor<N> {
            type Value = FixedF64<N>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "exactly {N} finite f64 values")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if let Some(length) = seq.size_hint() {
                    if length != N { return Err(de::Error::invalid_length(length, &self)); }
                }
                let mut values = [0.0; N];
                for (index, value) in values.iter_mut().enumerate() {
                    *value = seq.next_element::<f64>()?
                        .ok_or_else(|| de::Error::invalid_length(index, &self))?;
                    if !value.is_finite() { return Err(de::Error::custom("non-finite feature/weight")); }
                }
                // Reject the first extra scalar without buffering arbitrary data.
                if seq.next_element::<f64>()?.is_some() {
                    return Err(de::Error::invalid_length(N + 1, &self));
                }
                Ok(FixedF64(values))
            }
        }
        deserializer.deserialize_tuple(N, FixedVisitor::<N>)
    }
}

type Features = FixedF64<FIELD_ACTION_FEATURE_LEN>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum RecallDescriptor { OffWiringV1 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum NormalizationDescriptor { F64OrderedL2FloorOneThenBiasV1 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum LearnerDescriptor { SignedDisplacementSquaredError005V1, ObservedExperienceAppendV1 }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChoiceIdentity {
    logical_action: u64,
    forward_sequence: u64,
    head_revision: u64,
    action: Action,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    experience: Option<ExperienceChoiceIdentity>,
}

/// The shared consumer only needs the selected action and exact receipt identity.
/// Policy, provenance and retained-data validation stay with each owning session.
pub(crate) trait WorldChoice: Copy + Eq {
    fn action(self) -> Action;
}

/// Private owning-route capability; never part of world/session wire data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorldLaw { TerminalV1, BlockedV2 }
impl WorldLaw {
    pub(crate) fn outward(self,before:i8,action:Action)->bool {
        self==Self::BlockedV2 && ((before==MIN_POSITION && action==Action::A)
            || (before==MAX_POSITION && action==Action::B))
    }
}

impl WorldChoice for ChoiceIdentity {
    fn action(self) -> Action { self.action }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperienceChoiceIdentity {
    mode: ActionSessionMode,
    goal: GoalPosition,
    memory_revision: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperienceChoiceData {
    reason: ExperienceChoiceReason,
    distance: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AcceptanceData<I = ChoiceIdentity> { choice: I, before_position: i8, world_revision: u64 }

#[cfg(test)]
impl<I: Copy> AcceptanceData<I> {
    pub(crate) fn choice(self) -> I { self.choice }
    pub(crate) fn before_position(self) -> i8 { self.before_position }
    pub(crate) fn world_revision(self) -> u64 { self.world_revision }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OutcomeData<I = ChoiceIdentity> { acceptance: AcceptanceData<I>, after_position: i8, displacement: i8 }

#[cfg(test)]
impl<I: Copy> OutcomeData<I> {
    pub(crate) fn acceptance(self) -> AcceptanceData<I> { self.acceptance }
    pub(crate) fn after_position(self) -> i8 { self.after_position }
    pub(crate) fn displacement(self) -> i8 { self.displacement }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PendingData {
    identity: ChoiceIdentity,
    features: Features,
    normalization: f64,
    prediction: f64,
    before_position: i8,
    before_world_revision: u64,
    acceptance: Option<AcceptanceData>,
    observed: Option<OutcomeData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    experience: Option<ExperienceChoiceData>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorldApplied<I = ChoiceIdentity> {
    acceptance: AcceptanceData<I>,
    after_position: i8,
}

impl<I: Copy> WorldApplied<I> {
    #[cfg(test)]
    pub(crate) fn acceptance(self) -> AcceptanceData<I> { self.acceptance }
    pub(crate) fn after_position(self) -> i8 { self.after_position }
}

/// This concrete world owns its state and last actual write. Policy features,
/// action receipts and callers cannot inject an observed displacement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BoundedWorld<I = ChoiceIdentity> {
    position: i8,
    revision: u64,
    applied: Option<WorldApplied<I>>,
}

impl BoundedWorld {
    fn prepare(&self, pending: &PendingData) -> Result<WorldApplied, ActionSessionError> {
        self.prepare_choice(pending.identity, pending.before_position, pending.before_world_revision)
    }
}

impl<I: WorldChoice> BoundedWorld<I> {
    #[cfg(test)]
    pub(crate) fn new(initial_position: i8) -> Result<Self, ActionSessionError> {
        if !(MIN_POSITION..=MAX_POSITION).contains(&initial_position) {
            return Err(ActionSessionError::InvalidConfig);
        }
        Ok(Self { position: initial_position, revision: 0, applied: None })
    }

    pub(crate) fn prepare_choice(
        &self, identity: I, before_position: i8, before_revision: u64,
    ) -> Result<WorldApplied<I>, ActionSessionError> {
        self.prepare_for_law(identity,before_position,before_revision,WorldLaw::TerminalV1)
    }

    pub(crate) fn prepare_for_law(&self,identity:I,before_position:i8,before_revision:u64,law:WorldLaw)
        ->Result<WorldApplied<I>,ActionSessionError>
    {
        if self.position != before_position || self.revision != before_revision {
            return Err(ActionSessionError::WorldMismatch);
        }
        let requested = self.position.checked_add(identity.action().displacement())
            .ok_or(ActionSessionError::BoundaryRejected)?;
        let after_position=if law.outward(self.position,identity.action()) {self.position}else{requested};
        if !(MIN_POSITION..=MAX_POSITION).contains(&after_position) {
            return Err(ActionSessionError::BoundaryRejected);
        }
        let world_revision = self.revision.checked_add(1)
            .ok_or(ActionSessionError::CounterExhausted)?;
        Ok(WorldApplied {
            acceptance: AcceptanceData { choice: identity, before_position: self.position, world_revision },
            after_position,
        })
    }

    pub(crate) fn apply(&mut self, prepared: WorldApplied<I>) {
        self.position = prepared.after_position;
        self.revision = prepared.acceptance.world_revision;
        self.applied = Some(prepared);
    }

    pub(crate) fn read_position(&self) -> i8 { self.position }

    #[cfg(test)]
    pub(crate) fn revision(&self) -> u64 { self.revision }

    #[cfg(test)]
    pub(crate) fn applied(&self) -> Option<WorldApplied<I>> { self.applied }

    pub(crate) fn read_outcome(&self, acceptance: AcceptanceData<I>) -> Result<OutcomeData<I>, ActionSessionError> {
        self.read_for_law(acceptance,WorldLaw::TerminalV1)
    }

    pub(crate) fn read_for_law(&self,acceptance:AcceptanceData<I>,law:WorldLaw)->Result<OutcomeData<I>,ActionSessionError> {
        let actual_position = self.read_position();
        let applied = self.applied.ok_or(ActionSessionError::WorldMismatch)?;
        if applied.acceptance != acceptance || self.revision != acceptance.world_revision
            || actual_position != applied.after_position()
        {
            return Err(ActionSessionError::WorldMismatch);
        }
        let measured=i16::from(actual_position)-i16::from(acceptance.before_position);
        let displacement=i8::try_from(measured).map_err(|_|ActionSessionError::WorldMismatch)?;
        if (law==WorldLaw::BlockedV2 && (!(MIN_POSITION..=MAX_POSITION).contains(&actual_position)
            || !(MIN_POSITION..=MAX_POSITION).contains(&acceptance.before_position)))
            || (displacement != acceptance.choice.action().displacement()
                && !(displacement==0 && law.outward(acceptance.before_position,acceptance.choice.action()))) {
            return Err(ActionSessionError::WorldMismatch);
        }
        // Target is this independent state subtraction, never requested delta.
        Ok(OutcomeData { acceptance, after_position: actual_position, displacement })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperienceSessionData {
    mode: ActionSessionMode,
    goal: Option<GoalPosition>,
    memory: ExperienceMemory,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionDataV1 {
    version: u16,
    shape: [usize; 3],
    recall: RecallDescriptor,
    normalization: NormalizationDescriptor,
    learner: LearnerDescriptor,
    config: ActionSessionConfig,
    immutable_binding: ImmutableBinding,
    head: [Features; 2],
    world: BoundedWorld,
    logical_actions: u64,
    forward_sequence: u64,
    last_choice_forward: u64,
    head_revision: u64,
    last_accepted: Option<ChoiceIdentity>,
    last_delivered: Option<ChoiceIdentity>,
    last_updated: Option<ChoiceIdentity>,
    pending: Option<PendingData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    experience: Option<ExperienceSessionData>,
}

impl SessionDataV1 {
    fn validate(&self) -> Result<(), ActionSessionError> {
        self.config.validate()?;
        match (&self.experience, self.version) {
            (None, 1) if self.learner == LearnerDescriptor::SignedDisplacementSquaredError005V1 => {}
            (Some(experience), 2) if experience.mode == ActionSessionMode::ExperienceGoalV1
                && self.learner == LearnerDescriptor::ObservedExperienceAppendV1 => {
                experience.memory.validate()?;
                if experience.memory.len() as u64 + u64::from(self.pending.is_some()) != self.logical_actions
                    || (self.logical_actions == 0) != experience.goal.is_none()
                    || self.head_revision != 0
                    || experience.memory.rows().iter().enumerate().any(|(index, row)|
                        row.stamp().logical_action() != index as u64 + 1
                        || row.stamp().forward_sequence() > self.forward_sequence)
                {
                    return Err(ActionSessionError::InvalidRetainedData);
                }
            }
            _ => return Err(ActionSessionError::InvalidRetainedData),
        }
        if self.shape != FIELD_ACTION_SHAPE
            || self.logical_actions > self.config.max_actions || self.forward_sequence > MAX_FORWARDS
            || self.last_choice_forward > self.forward_sequence
            || self.head_revision > self.logical_actions || self.world.revision > self.logical_actions
            || !(MIN_POSITION..=MAX_POSITION).contains(&self.world.position)
        {
            return Err(ActionSessionError::InvalidRetainedData);
        }
        for choice in [self.last_accepted, self.last_delivered, self.last_updated,
            self.world.applied.map(|applied| applied.acceptance.choice)].into_iter().flatten()
        {
            match (&self.experience, choice.experience) {
                (None, None) => {}
                (Some(experience), Some(identity)) if identity.mode == ActionSessionMode::ExperienceGoalV1
                    && identity.memory_revision <= experience.memory.revision() => {}
                _ => return Err(ActionSessionError::InvalidRetainedData),
            }
        }
        for row in &self.head {
            if row.0.iter().any(|value| !value.is_finite()) { return Err(ActionSessionError::NonFinite); }
        }
        if let Some(pending) = &self.pending {
            match (&self.experience, pending.identity.experience, &pending.experience) {
                (None, None, None) => {}
                (Some(experience), Some(identity), Some(choice)) => {
                    if identity.mode != ActionSessionMode::ExperienceGoalV1
                        || Some(identity.goal) != experience.goal
                        || identity.memory_revision != experience.memory.revision()
                        || choice.distance.map_or(false, |distance| !distance.is_finite() || distance < 0.0)
                        || (choice.reason == ExperienceChoiceReason::Memory) != choice.distance.is_some()
                    {
                        return Err(ActionSessionError::InvalidRetainedData);
                    }
                }
                _ => return Err(ActionSessionError::InvalidRetainedData),
            }
            if pending.identity.logical_action != self.logical_actions
                || pending.identity.forward_sequence != self.last_choice_forward
                || pending.identity.head_revision != self.head_revision
                || !pending.normalization.is_finite() || pending.normalization < 1.0
                || !pending.prediction.is_finite()
                || pending.features.0.iter().any(|value| !value.is_finite())
                || pending.features.0[FIELD_ACTION_STATE_LEN] != 1.0
                || !(MIN_POSITION..=MAX_POSITION).contains(&pending.before_position)
            {
                return Err(ActionSessionError::InvalidRetainedData);
            }
            if let Some(acceptance) = pending.acceptance {
                if acceptance.choice != pending.identity || acceptance.before_position != pending.before_position
                    || Some(acceptance.world_revision) != pending.before_world_revision.checked_add(1)
                {
                    return Err(ActionSessionError::InvalidRetainedData);
                }
            }
            if let Some(observed) = pending.observed {
                if Some(observed.acceptance) != pending.acceptance
                    || observed.after_position.checked_sub(pending.before_position) != Some(observed.displacement)
                    || observed.displacement != pending.identity.action.displacement()
                {
                    return Err(ActionSessionError::InvalidRetainedData);
                }
            }
        }
        Ok(())
    }
}

/// A valid frame can only be created by the private immediate producer adapter.
/// It is deliberately neither public nor Deserialize/Clone.
#[derive(Debug)]
pub(crate) struct FullSpatialFieldFrame {
    runtime: RuntimeIdentity,
    forward_sequence: u64,
    features: Features,
    normalization: f64,
    goal_observation: Option<GoalObservationIdentity>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GoalObservationIdentity {
    runtime: RuntimeIdentity,
    goal: GoalPosition,
    world_revision: u64,
    memory_revision: u64,
    forward_sequence: u64,
}

/// Closed owned-world sensor request. It is neither Clone nor Deserialize.
/// Only the session can encode this seed from its actual bounded world.
#[derive(Debug)]
pub(crate) struct OwnedGoalObservation {
    identity: GoalObservationIdentity,
    seed: [f32; 32],
}

impl OwnedGoalObservation {
    pub(crate) fn seed(&self) -> &[f32; 32] { &self.seed }
}

#[derive(Debug)]
pub(crate) struct ActionChoice { runtime: RuntimeIdentity, identity: ChoiceIdentity }
#[derive(Debug)]
pub(crate) struct ActionAcceptance { runtime: RuntimeIdentity, data: AcceptanceData }
#[derive(Debug)]
pub(crate) struct ActionOutcome { runtime: RuntimeIdentity, data: OutcomeData }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionSessionCounters {
    pub logical_actions: u64,
    pub forwards: u64,
    pub head_revision: u64,
    pub world_revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    pub action: Action,
    pub before_position: i8,
    pub after_position: i8,
    pub prediction: f64,
    pub observed_displacement: i8,
    pub head_revision: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ActionSession {
    data: SessionDataV1,
    #[serde(skip)]
    runtime: RuntimeBindingSlot,
}

impl<'de> Deserialize<'de> for ActionSession {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Retained { data: SessionDataV1 }
        let retained = Retained::deserialize(deserializer)?;
        retained.data.validate().map_err(de::Error::custom)?;
        Ok(Self { data: retained.data, runtime: RuntimeBindingSlot::default() })
    }
}

/// Data only, not a snapshot of the field, its RNG or a whole Organism.
#[derive(Clone, Debug)]
pub(crate) struct IdleSessionSnapshot { data: SessionDataV1, origin: RuntimeIdentity }

impl ActionSession {
    pub(crate) fn new(
        owner: &ActionOwnerSlot, binding: ImmutableBinding, config: ActionSessionConfig,
    ) -> Result<Self, ActionSessionError> {
        config.validate()?;
        let owner = owner.identity()?;
        let epoch = mint_identity()?;
        Ok(Self {
            data: SessionDataV1 {
                version: 1,
                shape: FIELD_ACTION_SHAPE,
                recall: RecallDescriptor::OffWiringV1,
                normalization: NormalizationDescriptor::F64OrderedL2FloorOneThenBiasV1,
                learner: LearnerDescriptor::SignedDisplacementSquaredError005V1,
                config,
                immutable_binding: binding,
                head: [FixedF64([0.0; FIELD_ACTION_FEATURE_LEN]), FixedF64([0.0; FIELD_ACTION_FEATURE_LEN])],
                world: BoundedWorld { position: config.initial_position, revision: 0, applied: None },
                logical_actions: 0,
                forward_sequence: 0,
                last_choice_forward: 0,
                head_revision: 0,
                last_accepted: None,
                last_delivered: None,
                last_updated: None,
                pending: None,
                experience: None,
            },
            runtime: RuntimeBindingSlot(Some(RuntimeIdentity { owner, epoch })),
        })
    }

    /// A separate constructor; never converts, resets, or overwrites a session.
    pub(crate) fn new_experience(
        owner: &ActionOwnerSlot, binding: ImmutableBinding, config: ActionSessionConfig,
    ) -> Result<Self, ActionSessionError> {
        let mut session = Self::new(owner, binding, config)?;
        session.data.version = 2;
        session.data.learner = LearnerDescriptor::ObservedExperienceAppendV1;
        session.data.experience = Some(ExperienceSessionData {
            mode: ActionSessionMode::ExperienceGoalV1,
            goal: None,
            memory: ExperienceMemory::new(),
        });
        Ok(session)
    }

    pub(crate) fn mode(&self) -> ActionSessionMode {
        self.data.experience.as_ref().map(|data| data.mode)
            .unwrap_or(ActionSessionMode::LegacyDisplacementV1)
    }

    pub(crate) fn experience_memory(&self) -> Option<&ExperienceMemory> {
        self.data.experience.as_ref().map(|data| &data.memory)
    }

    pub(crate) fn revoke(&mut self) { self.runtime.0 = None; }
    pub(crate) fn is_bound(&self) -> bool { self.runtime.0.is_some() }
    pub(crate) fn matches_owner(&self, owner: &ActionOwnerSlot) -> bool {
        matches!((self.runtime.0, owner.0), (Some(runtime), Some(identity)) if runtime.owner == identity)
    }

    pub(crate) fn status(&self) -> ActionSessionStatus {
        if !self.is_bound() { ActionSessionStatus::Unbound }
        else if self.data.pending.as_ref().and_then(|pending| pending.acceptance).is_some() { ActionSessionStatus::Accepted }
        else if self.data.pending.is_some() { ActionSessionStatus::Pending }
        else { ActionSessionStatus::Idle }
    }

    pub(crate) fn config(&self) -> ActionSessionConfig { self.data.config }
    pub(crate) fn position(&self) -> i8 { self.data.world.read_position() }
    pub(crate) fn head_row(&self, action: Action) -> &[f64; FIELD_ACTION_FEATURE_LEN] {
        &self.data.head[action.index()].0
    }
    pub(crate) fn counters(&self) -> ActionSessionCounters {
        ActionSessionCounters {
            logical_actions: self.data.logical_actions,
            forwards: self.data.forward_sequence,
            head_revision: self.data.head_revision,
            world_revision: self.data.world.revision,
        }
    }

    pub(crate) fn preflight(
        &self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
    ) -> Result<(), ActionSessionError> {
        let runtime = self.runtime.0.ok_or(ActionSessionError::Unbound)?;
        if owner.identity()? != runtime.owner { return Err(ActionSessionError::WrongOwner); }
        if *binding != self.data.immutable_binding { return Err(ActionSessionError::BindingMismatch); }
        self.data.validate()
    }

    /// Explicit admission for a neutral producer that will not choose an action.
    /// This permits delayed-credit fixtures without replacing pending features.
    pub(crate) fn preflight_neutral_forward(
        &self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
    ) -> Result<(), ActionSessionError> {
        self.preflight(owner, binding)?;
        if self.data.forward_sequence >= MAX_FORWARDS { return Err(ActionSessionError::ForwardLimit); }
        if self.data.logical_actions >= self.config().max_actions && self.data.pending.is_none() {
            return Err(ActionSessionError::ActionLimit);
        }
        Ok(())
    }

    /// Call before an owned producer whose output will immediately choose an
    /// action. Known pending and budget failures precede any producer/RNG work.
    pub(crate) fn preflight_owned_forward(
        &self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
    ) -> Result<(), ActionSessionError> {
        self.preflight_neutral_forward(owner, binding)?;
        if self.data.pending.is_some() { return Err(ActionSessionError::PendingExists); }
        Ok(())
    }

    fn checked_runtime(
        &self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
    ) -> Result<RuntimeIdentity, ActionSessionError> {
        self.preflight(owner, binding)?;
        self.runtime.0.ok_or(ActionSessionError::Unbound)
    }

    /// Called only immediately after the trusted owned full-field producer.
    /// Neutral forwards while pending are allowed; pending features never change.
    pub(crate) fn observe_actual_forward(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, state: &[f32],
    ) -> Result<FullSpatialFieldFrame, ActionSessionError> {
        self.preflight_neutral_forward(owner, binding)?;
        let runtime = self.runtime.0.ok_or(ActionSessionError::Unbound)?;
        if state.len() != FIELD_ACTION_STATE_LEN {
            self.revoke();
            return Err(ActionSessionError::ShapeMismatch);
        }
        let mut sum_squares = 0.0_f64;
        for &raw in state {
            if !raw.is_finite() { self.revoke(); return Err(ActionSessionError::NonFinite); }
            let value = f64::from(raw);
            sum_squares += value * value;
        }
        let normalization = sum_squares.max(1.0).sqrt();
        if !normalization.is_finite() { self.revoke(); return Err(ActionSessionError::NonFinite); }
        let mut features = FixedF64([0.0; FIELD_ACTION_FEATURE_LEN]);
        for (index, &raw) in state.iter().enumerate() { features.0[index] = f64::from(raw) / normalization; }
        features.0[FIELD_ACTION_STATE_LEN] = 1.0;
        let forward_sequence = self.data.forward_sequence.checked_add(1)
            .ok_or(ActionSessionError::CounterExhausted)?;
        self.data.forward_sequence = forward_sequence;
        Ok(FullSpatialFieldFrame { runtime, forward_sequence, features, normalization, goal_observation: None })
    }

    /// Admission and fixed-capacity reservation precede producer or policy RNG.
    /// This is the sole path from the owned world's position to a Goal percept.
    pub(crate) fn prepare_owned_goal_observation(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, goal: GoalPosition,
    ) -> Result<OwnedGoalObservation, ActionSessionError> {
        self.preflight_owned_forward(owner, binding)?;
        if self.mode() != ActionSessionMode::ExperienceGoalV1 { return Err(ActionSessionError::ModeMismatch); }
        let runtime = self.runtime.0.ok_or(ActionSessionError::Unbound)?;
        let forward_sequence = self.data.forward_sequence.checked_add(1)
            .ok_or(ActionSessionError::CounterExhausted)?;
        self.data.logical_actions.checked_add(1).ok_or(ActionSessionError::CounterExhausted)?;
        let experience = self.data.experience.as_mut().ok_or(ActionSessionError::ModeMismatch)?;
        let memory_revision = experience.memory.ensure_capacity()?;
        let mut seed = [0.0; 32];
        seed[0] = f32::from(self.data.world.read_position()) / 8.0;
        Ok(OwnedGoalObservation {
            identity: GoalObservationIdentity {
                runtime, goal, world_revision: self.data.world.revision,
                memory_revision, forward_sequence,
            },
            seed,
        })
    }

    /// Validate the real producer receipt, not an arbitrary caller percept.
    pub(crate) fn validate_owned_goal_observation(
        &self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
        request: &OwnedGoalObservation, actual_seed: &[f32],
    ) -> Result<(), ActionSessionError> {
        self.preflight_owned_forward(owner, binding)?;
        if self.mode() != ActionSessionMode::ExperienceGoalV1 { return Err(ActionSessionError::ModeMismatch); }
        let runtime = self.runtime.0.ok_or(ActionSessionError::Unbound)?;
        if request.identity.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        let experience = self.data.experience.as_ref().ok_or(ActionSessionError::ModeMismatch)?;
        if request.identity.world_revision != self.data.world.revision
            || request.identity.memory_revision != experience.memory.revision()
            || Some(request.identity.forward_sequence) != self.data.forward_sequence.checked_add(1)
            || request.seed[0] != f32::from(self.data.world.read_position()) / 8.0
            || request.seed[1..].iter().any(|value| *value != 0.0)
            || actual_seed.len() != request.seed.len()
            || !actual_seed.iter().zip(request.seed.iter()).all(|(actual, expected)| actual.to_bits() == expected.to_bits())
        {
            return Err(ActionSessionError::ObservationMismatch);
        }
        Ok(())
    }

    /// The closed adapter passes seed and state from one immediate actual
    /// forward. A generic admitted frame has no such request binding and cannot
    /// be used by choose_experience, even if its numerical values happen to match.
    pub(crate) fn observe_owned_goal_forward(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
        request: &OwnedGoalObservation, actual_seed: &[f32], state: &[f32],
    ) -> Result<FullSpatialFieldFrame, ActionSessionError> {
        self.validate_owned_goal_observation(owner, binding, request, actual_seed)?;
        let mut frame = self.observe_actual_forward(owner, binding, state)?;
        frame.goal_observation = Some(request.identity);
        Ok(frame)
    }

    /// Retrieval sees only normalized context, typed goal, memory and tie draw.
    /// It never receives world position, displacement, or a goal-position delta.
    pub(crate) fn choose_experience(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
        frame: FullSpatialFieldFrame, request: OwnedGoalObservation, draws: PolicyDraws,
    ) -> Result<ActionChoice, ActionSessionError> {
        let runtime = self.checked_runtime(owner, binding)?;
        if self.mode() != ActionSessionMode::ExperienceGoalV1 { return Err(ActionSessionError::ModeMismatch); }
        if frame.runtime != runtime || request.identity.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        if self.data.pending.is_some() { return Err(ActionSessionError::PendingExists); }
        if frame.forward_sequence != self.data.forward_sequence || frame.forward_sequence <= self.data.last_choice_forward {
            return Err(ActionSessionError::StaleFrame);
        }
        if self.data.logical_actions >= self.config().max_actions { return Err(ActionSessionError::ActionLimit); }
        let experience = self.data.experience.as_ref().ok_or(ActionSessionError::ModeMismatch)?;
        if frame.goal_observation != Some(request.identity)
            || request.identity.forward_sequence != frame.forward_sequence
            || request.identity.world_revision != self.data.world.revision
            || request.identity.memory_revision != experience.memory.revision()
        {
            return Err(ActionSessionError::ObservationMismatch);
        }
        let context = ExperienceContext::from_features(&frame.features.0[..FIELD_ACTION_STATE_LEN])?;
        let babble = if draws.babble & 1 == 0 { Action::A } else { Action::B };
        let (action, reason, distance) = if experience.memory.is_empty() {
            (babble, ExperienceChoiceReason::NoExperience, None)
        } else if draws.explore < EXPERIENCE_EXPLORATION_THRESHOLD {
            (babble, ExperienceChoiceReason::Exploration, None)
        } else {
            let suggestion = experience.memory.query(&context, request.identity.goal, draws.tie)?
                .ok_or(ActionSessionError::InvalidRetainedData)?;
            (suggestion.action(), ExperienceChoiceReason::Memory, Some(suggestion.distance()))
        };
        let logical_action = self.data.logical_actions.checked_add(1).ok_or(ActionSessionError::CounterExhausted)?;
        let identity = ChoiceIdentity {
            logical_action, forward_sequence: frame.forward_sequence,
            head_revision: self.data.head_revision, action,
            experience: Some(ExperienceChoiceIdentity {
                mode: ActionSessionMode::ExperienceGoalV1,
                goal: request.identity.goal,
                memory_revision: request.identity.memory_revision,
            }),
        };
        let pending = PendingData {
            identity,
            features: frame.features,
            normalization: frame.normalization,
            // Kept solely for the legacy retained schema; it is never exposed as
            // a Goal prediction and Goal never calls the displacement learner.
            prediction: 0.0,
            before_position: self.data.world.read_position(),
            before_world_revision: self.data.world.revision,
            acceptance: None,
            observed: None,
            experience: Some(ExperienceChoiceData { reason, distance }),
        };
        self.data.experience.as_mut().ok_or(ActionSessionError::ModeMismatch)?.goal = Some(request.identity.goal);
        self.data.logical_actions = logical_action;
        self.data.last_choice_forward = frame.forward_sequence;
        self.data.pending = Some(pending);
        Ok(ActionChoice { runtime, identity })
    }

    pub(crate) fn choose(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, frame: FullSpatialFieldFrame,
    ) -> Result<ActionChoice, ActionSessionError> {
        let runtime = self.checked_runtime(owner, binding)?;
        if self.mode() != ActionSessionMode::LegacyDisplacementV1 { return Err(ActionSessionError::ModeMismatch); }
        if frame.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        if self.data.pending.is_some() { return Err(ActionSessionError::PendingExists); }
        if frame.forward_sequence != self.data.forward_sequence || frame.forward_sequence <= self.data.last_choice_forward {
            return Err(ActionSessionError::StaleFrame);
        }
        if self.data.logical_actions >= self.config().max_actions { return Err(ActionSessionError::ActionLimit); }
        let scores = match (score(&self.data.head[0], &frame.features), score(&self.data.head[1], &frame.features)) {
            (Ok(a), Ok(b)) => [a, b],
            _ => { self.revoke(); return Err(ActionSessionError::NonFinite); }
        };
        let action = if scores[0] >= scores[1] { Action::A } else { Action::B };
        let logical_action = self.data.logical_actions.checked_add(1).ok_or(ActionSessionError::CounterExhausted)?;
        let identity = ChoiceIdentity { logical_action, forward_sequence: frame.forward_sequence, head_revision: self.data.head_revision, action, experience: None };
        let pending = PendingData {
            identity,
            features: frame.features,
            normalization: frame.normalization,
            prediction: scores[action.index()],
            before_position: self.data.world.read_position(),
            before_world_revision: self.data.world.revision,
            acceptance: None,
            observed: None,
            experience: None,
        };
        self.data.logical_actions = logical_action;
        self.data.last_choice_forward = frame.forward_sequence;
        self.data.pending = Some(pending);
        Ok(ActionChoice { runtime, identity })
    }

    pub(crate) fn dispatch(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, choice: &ActionChoice,
    ) -> Result<ActionAcceptance, ActionSessionError> {
        let runtime = self.checked_runtime(owner, binding)?;
        if choice.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        let pending = self.data.pending.as_ref().ok_or(ActionSessionError::NoPending)?;
        if pending.identity != choice.identity { return Err(ActionSessionError::ForeignReceipt); }
        if pending.acceptance.is_some() { return Err(ActionSessionError::DuplicateDispatch); }
        let prepared = self.data.world.prepare(pending)?;
        // All checks precede the first world write. No callback or fallible work
        // occurs between world mutation and the matching acceptance commit.
        self.data.world.apply(prepared);
        if let Some(pending) = self.data.pending.as_mut() { pending.acceptance = Some(prepared.acceptance); }
        self.data.last_accepted = Some(choice.identity);
        Ok(ActionAcceptance { runtime, data: prepared.acceptance })
    }

    pub(crate) fn observe_outcome(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, acceptance: &ActionAcceptance,
    ) -> Result<ActionOutcome, ActionSessionError> {
        let runtime = self.checked_runtime(owner, binding)?;
        if acceptance.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        let pending = self.data.pending.as_ref().ok_or(ActionSessionError::NoPending)?;
        let retained_acceptance = pending.acceptance.ok_or(ActionSessionError::OutcomeBeforeAcceptance)?;
        if retained_acceptance != acceptance.data { return Err(ActionSessionError::ForeignReceipt); }
        if pending.observed.is_some() { return Err(ActionSessionError::DuplicateOutcome); }
        let observed = self.data.world.read_outcome(retained_acceptance)?;
        if let Some(pending) = self.data.pending.as_mut() { pending.observed = Some(observed); }
        self.data.last_delivered = Some(retained_acceptance.choice);
        Ok(ActionOutcome { runtime, data: observed })
    }

    pub(crate) fn update(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, outcome: &ActionOutcome,
    ) -> Result<StepReport, ActionSessionError> {
        let runtime = self.checked_runtime(owner, binding)?;
        if self.mode() != ActionSessionMode::LegacyDisplacementV1 { return Err(ActionSessionError::ModeMismatch); }
        if outcome.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        let pending = self.data.pending.as_ref().ok_or(ActionSessionError::NoPending)?;
        if pending.acceptance.is_none() { return Err(ActionSessionError::OutcomeBeforeAcceptance); }
        let observed = pending.observed.ok_or(ActionSessionError::OutcomeNotObserved)?;
        if observed != outcome.data || observed.acceptance.choice != pending.identity {
            return Err(ActionSessionError::ForeignReceipt);
        }
        // Readback must still refer to the same actual committed world write.
        if self.data.world.read_outcome(observed.acceptance)? != observed { return Err(ActionSessionError::WorldMismatch); }
        let next_revision = self.data.head_revision.checked_add(1).ok_or(ActionSessionError::CounterExhausted)?;
        let error_scale = LEARNING_RATE * (f64::from(observed.displacement) - pending.prediction);
        if !error_scale.is_finite() { self.revoke(); return Err(ActionSessionError::NonFinite); }
        let mut candidate = self.data.head.clone();
        for index in 0..FIELD_ACTION_FEATURE_LEN {
            candidate[pending.identity.action.index()].0[index] += error_scale * pending.features.0[index];
        }
        if candidate.iter().any(|row| row.0.iter().any(|value| !value.is_finite())) {
            self.revoke();
            return Err(ActionSessionError::NonFinite);
        }
        let report = StepReport {
            action: pending.identity.action,
            before_position: pending.before_position,
            after_position: observed.after_position,
            prediction: pending.prediction,
            observed_displacement: observed.displacement,
            head_revision: next_revision,
        };
        let updated_identity = pending.identity;
        // Single infallible head/counter/pending commit under exclusive borrow.
        self.data.head = candidate;
        self.data.head_revision = next_revision;
        self.data.last_updated = Some(updated_identity);
        self.data.pending = None;
        Ok(report)
    }

    /// Commit the actual readback before any independent later update. The head
    /// is untouched in this mode. All fallible preparation precedes append;
    /// after append, report/pending/counter publication is infallible.
    pub(crate) fn commit_experience(
        &mut self, owner: &ActionOwnerSlot, binding: &ImmutableBinding, outcome: &ActionOutcome,
    ) -> Result<ExperienceStepReport, ActionSessionError> {
        let runtime = self.checked_runtime(owner, binding)?;
        if self.mode() != ActionSessionMode::ExperienceGoalV1 { return Err(ActionSessionError::ModeMismatch); }
        if outcome.runtime != runtime { return Err(ActionSessionError::ForeignReceipt); }
        let pending = self.data.pending.as_ref().ok_or(ActionSessionError::NoPending)?;
        if pending.acceptance.is_none() { return Err(ActionSessionError::OutcomeBeforeAcceptance); }
        let observed = pending.observed.ok_or(ActionSessionError::OutcomeNotObserved)?;
        if observed != outcome.data || observed.acceptance.choice != pending.identity {
            return Err(ActionSessionError::ForeignReceipt);
        }
        if self.data.world.read_outcome(observed.acceptance)? != observed { return Err(ActionSessionError::WorldMismatch); }
        let identity = pending.identity;
        let choice = identity.experience.ok_or(ActionSessionError::ModeMismatch)?;
        let decision = pending.experience.as_ref().ok_or(ActionSessionError::ModeMismatch)?;
        let context = ExperienceContext::from_features(&pending.features.0[..FIELD_ACTION_STATE_LEN])?;
        let stamp = MemoryStamp::new(identity.logical_action, identity.forward_sequence)?;
        let actual_after = ObservedPosition::from_actual_readback(observed.after_position)?;
        let mut report = ExperienceStepReport {
            action: identity.action, goal: choice.goal,
            before_position: pending.before_position, after_position: observed.after_position,
            memory_revision: 0, memory_len: 0,
            reason: decision.reason, distance: decision.distance,
        };
        let memory = &mut self.data.experience.as_mut().ok_or(ActionSessionError::ModeMismatch)?.memory;
        if let Err(error) = memory.append(choice.memory_revision, stamp, context, identity.action, actual_after) {
            // An actual world effect is never rolled back or relabelled. Keep
            // pending acceptance/readback evidence and retire execution authority.
            self.revoke();
            return Err(error.into());
        }
        report.memory_revision = memory.revision();
        report.memory_len = memory.len();
        self.data.last_updated = Some(identity);
        self.data.pending = None;
        Ok(report)
    }

    pub(crate) fn snapshot_idle_data(&self) -> Result<IdleSessionSnapshot, ActionSessionError> {
        if !self.is_bound() { return Err(ActionSessionError::Unbound); }
        self.data.validate()?;
        if self.data.pending.is_some() { return Err(ActionSessionError::SnapshotNotIdle); }
        let origin = self.runtime.0.ok_or(ActionSessionError::Unbound)?;
        Ok(IdleSessionSnapshot { data: self.data.clone(), origin })
    }

    pub(crate) fn check_snapshot_origin(&self, snapshot: &IdleSessionSnapshot) -> Result<(), ActionSessionError> {
        let current = self.runtime.0.ok_or(ActionSessionError::Unbound)?;
        if self.mode() != snapshot.data.experience.as_ref().map(|data| data.mode)
            .unwrap_or(ActionSessionMode::LegacyDisplacementV1)
        {
            return Err(ActionSessionError::ModeMismatch);
        }
        if current != snapshot.origin { return Err(ActionSessionError::ForeignReceipt); }
        Ok(())
    }

    /// Only the closed aggregate restore adapter may use this. Its field, world
    /// producer state and explicit RNG must be staged together before live swap.
    /// This is deliberately not ordinary disk-resume or arbitrary field rebind.
    pub(crate) fn restore_idle_for_aggregate(
        fresh_owner: &ActionOwnerSlot, binding: &ImmutableBinding, snapshot: IdleSessionSnapshot,
    ) -> Result<Self, ActionSessionError> {
        snapshot.data.validate()?;
        if snapshot.data.pending.is_some() { return Err(ActionSessionError::SnapshotNotIdle); }
        if snapshot.data.immutable_binding != *binding { return Err(ActionSessionError::BindingMismatch); }
        let owner = fresh_owner.identity()?;
        if owner == snapshot.origin.owner { return Err(ActionSessionError::WrongOwner); }
        let epoch = mint_identity()?;
        Ok(Self { data: snapshot.data, runtime: RuntimeBindingSlot(Some(RuntimeIdentity { owner, epoch })) })
    }
}

fn score(row: &Features, features: &Features) -> Result<f64, ActionSessionError> {
    let mut result = 0.0_f64;
    for index in 0..FIELD_ACTION_FEATURE_LEN {
        result += row.0[index] * features.0[index];
        if !result.is_finite() { return Err(ActionSessionError::NonFinite); }
    }
    Ok(result)
}

#[cfg(test)]
mod source_contract_fixtures {
    // SOURCE ONLY: these fixtures do not claim that they have been compiled or
    // run. Real-field/Organism/aggregate fixtures belong to the closed adapter.
    use super::*;

    // NOT_RUN: frozen pre-extraction layouts are an independent serialization
    // oracle for the only retained types changed by the generic extraction.
    #[derive(Serialize)]
    #[serde(rename = "AcceptanceData")]
    struct LegacyAcceptanceData {
        choice: ChoiceIdentity,
        before_position: i8,
        world_revision: u64,
    }

    #[derive(Serialize)]
    #[serde(rename = "OutcomeData")]
    struct LegacyOutcomeData {
        acceptance: LegacyAcceptanceData,
        after_position: i8,
        displacement: i8,
    }

    #[derive(Serialize)]
    #[serde(rename = "WorldApplied")]
    struct LegacyWorldApplied {
        acceptance: LegacyAcceptanceData,
        after_position: i8,
    }

    #[derive(Serialize)]
    #[serde(rename = "BoundedWorld")]
    struct LegacyBoundedWorld {
        position: i8,
        revision: u64,
        applied: Option<LegacyWorldApplied>,
    }

    fn assert_legacy_wire_equal(actual: &impl Serialize, oracle: &impl Serialize) {
        assert_eq!(serde_json::to_vec(actual).unwrap(), serde_json::to_vec(oracle).unwrap());
        let mut actual_cbor = Vec::new();
        let mut oracle_cbor = Vec::new();
        ciborium::ser::into_writer(actual, &mut actual_cbor).unwrap();
        ciborium::ser::into_writer(oracle, &mut oracle_cbor).unwrap();
        assert_eq!(actual_cbor, oracle_cbor);
        // Compare positional writes as well; this does not broaden the existing
        // legacy reader's supported handling of skipped optional fields.
        assert_eq!(bincode::serde::encode_to_vec(actual, bincode::config::standard()).unwrap(),
            bincode::serde::encode_to_vec(oracle, bincode::config::standard()).unwrap());
    }

    #[test]
    fn shared_world_legacy_wire_matches_pre_extraction_layouts() {
        // NOT_RUN. Both old choice modes preserve their nested wire layout.
        for experience in [None, Some(ExperienceChoiceIdentity {
            mode: ActionSessionMode::ExperienceGoalV1,
            goal: GoalPosition::new(8).unwrap(),
            memory_revision: 2,
        })] {
            let choice = ChoiceIdentity {
                logical_action: 3, forward_sequence: 5, head_revision: 0,
                action: Action::B, experience,
            };
            let acceptance = AcceptanceData { choice, before_position: -1, world_revision: 3 };
            let oracle_acceptance = || LegacyAcceptanceData {
                choice, before_position: -1, world_revision: 3,
            };
            assert_legacy_wire_equal(&acceptance, &oracle_acceptance());
            let outcome = OutcomeData { acceptance, after_position: 0, displacement: 1 };
            assert_legacy_wire_equal(&outcome, &LegacyOutcomeData {
                acceptance: oracle_acceptance(), after_position: 0, displacement: 1,
            });
            let applied = WorldApplied { acceptance, after_position: 0 };
            assert_legacy_wire_equal(&applied, &LegacyWorldApplied {
                acceptance: oracle_acceptance(), after_position: 0,
            });
            let world = BoundedWorld { position: 0, revision: 3, applied: Some(applied) };
            assert_legacy_wire_equal(&world, &LegacyBoundedWorld {
                position: 0, revision: 3,
                applied: Some(LegacyWorldApplied { acceptance: oracle_acceptance(), after_position: 0 }),
            });
            let retained: BoundedWorld = serde_json::from_slice(&serde_json::to_vec(&world).unwrap()).unwrap();
            assert_eq!(retained, world);
            assert_eq!(retained.read_outcome(acceptance).unwrap(), outcome);
        }
        let empty: BoundedWorld = BoundedWorld::new(-8).unwrap();
        assert_legacy_wire_equal(&empty, &LegacyBoundedWorld { position: -8, revision: 0, applied: None });
        assert_eq!(serde_json::to_string(&empty).unwrap(),
            r#"{"position":-8,"revision":0,"applied":null}"#);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct KernelChoice { serial: u64, action: Action }

    impl WorldChoice for KernelChoice {
        fn action(self) -> Action { self.action }
    }

    #[test]
    #[ignore = "SOURCE ONLY / NOT_RUN; separate private-fixture admission required"]
    fn blocked_v2_requires_apply_and_rejects_false_zero_or_wrong_revision() {
        for (before,action) in [(-8,Action::A),(8,Action::B)] {
            let mut world=BoundedWorld::new(before).unwrap();
            let prepared=world.prepare_for_law(KernelChoice {serial:1,action},before,0,WorldLaw::BlockedV2).unwrap();
            let a=prepared.acceptance();
            assert!(world.read_for_law(a,WorldLaw::BlockedV2).is_err());
            world.apply(prepared);
            let actual=world.read_for_law(a,WorldLaw::BlockedV2).unwrap();
            assert_eq!((actual.after_position(),actual.displacement(),world.revision()),(before,0,1));
            assert!(world.read_outcome(a).is_err());
            assert!(world.read_for_law(AcceptanceData {world_revision:2,..a},WorldLaw::BlockedV2).is_err());
            world.position=0;world.applied.as_mut().unwrap().after_position=0;
            assert!(world.read_for_law(a,WorldLaw::BlockedV2).is_err());
        }
        for (before,action) in [(0,Action::A),(0,Action::B),(-8,Action::B),(8,Action::A)] {
            let mut world=BoundedWorld::new(before).unwrap();
            let mut prepared=world.prepare_for_law(KernelChoice {serial:1,action},before,0,WorldLaw::BlockedV2).unwrap();
            prepared.after_position=before; // Private corruption, never a public world command.
            world.apply(prepared);
            assert!(world.read_for_law(prepared.acceptance(),WorldLaw::BlockedV2).is_err());
        }
    }

    #[test]
    fn shared_world_golden_moves_require_actual_apply_and_exact_readback() {
        // NOT_RUN. Independent expected positions cover both edges and actions.
        for (before, action, expected_after) in [
            (-8, Action::A, None), (-8, Action::B, Some(-7)),
            (0, Action::A, Some(-1)), (0, Action::B, Some(1)),
            (8, Action::A, Some(7)), (8, Action::B, None),
        ] {
            let identity = KernelChoice { serial: 1, action };
            let mut world = BoundedWorld::new(before).unwrap();
            let unchanged = world.clone();
            let prepared = world.prepare_choice(identity, before, 0);
            assert_eq!(world, unchanged);
            let Some(after) = expected_after else {
                assert_eq!(prepared, Err(ActionSessionError::BoundaryRejected));
                continue;
            };
            let prepared = prepared.unwrap();
            let acceptance = prepared.acceptance();
            assert_eq!(acceptance.choice(), identity);
            assert_eq!(acceptance.before_position(), before);
            assert_eq!(acceptance.world_revision(), 1);
            assert_eq!(world.read_outcome(acceptance), Err(ActionSessionError::WorldMismatch));
            world.apply(prepared);
            assert_eq!(world.read_position(), after);
            assert_eq!(world.revision(), 1);
            assert_eq!(world.applied(), Some(prepared));
            let outcome = world.read_outcome(acceptance).unwrap();
            assert_eq!(outcome.acceptance(), acceptance);
            assert_eq!(outcome.after_position(), after);
            assert_eq!(outcome.displacement(), after - before);
            let foreign = AcceptanceData {
                choice: KernelChoice { serial: 2, action }, ..acceptance
            };
            assert_eq!(world.read_outcome(foreign), Err(ActionSessionError::WorldMismatch));
            // Test-only corruption: readback must inspect the actual owned state.
            world.position = before;
            assert_eq!(world.read_outcome(acceptance), Err(ActionSessionError::WorldMismatch));
        }
    }

    #[test]
    fn shared_world_preserves_error_precedence_and_does_not_mutate_on_prepare() {
        // NOT_RUN. A mismatch precedes bounds; bounds precede counter exhaustion.
        let choice = KernelChoice { serial: 1, action: Action::A };
        let world = BoundedWorld { position: -8, revision: u64::MAX, applied: None };
        let unchanged = world.clone();
        assert_eq!(world.prepare_choice(choice, 0, u64::MAX), Err(ActionSessionError::WorldMismatch));
        assert_eq!(world.prepare_choice(choice, -8, 0), Err(ActionSessionError::WorldMismatch));
        assert_eq!(world.prepare_choice(choice, -8, u64::MAX), Err(ActionSessionError::BoundaryRejected));
        assert_eq!(world.prepare_choice(KernelChoice { action: Action::B, ..choice }, -8, u64::MAX),
            Err(ActionSessionError::CounterExhausted));
        assert_eq!(world, unchanged);
    }

    fn fresh(config: ActionSessionConfig) -> (ActionOwnerSlot, ImmutableBinding, ActionSession) {
        let mut owner = ActionOwnerSlot::default();
        owner.mint().unwrap();
        let binding = ImmutableBinding::new([7; 32]);
        let session = ActionSession::new(&owner, binding, config).unwrap();
        (owner, binding, session)
    }

    fn input() -> [f32; FIELD_ACTION_STATE_LEN] {
        let mut state = [0.0; FIELD_ACTION_STATE_LEN];
        state[0] = 3.0;
        state[1] = 4.0;
        state
    }

    fn choose(session: &mut ActionSession, owner: &ActionOwnerSlot, binding: &ImmutableBinding) -> ActionChoice {
        let frame = session.observe_actual_forward(owner, binding, &input()).unwrap();
        session.choose(owner, binding, frame).unwrap()
    }

    fn complete(session: &mut ActionSession, owner: &ActionOwnerSlot, binding: &ImmutableBinding) -> StepReport {
        let choice = choose(session, owner, binding);
        let accepted = session.dispatch(owner, binding, &choice).unwrap();
        let outcome = session.observe_outcome(owner, binding, &accepted).unwrap();
        session.update(owner, binding, &outcome).unwrap()
    }

    #[test]
    fn exact_normalization_bias_tie_and_causal_next_choice() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let frame = session.observe_actual_forward(&owner, &binding, &input()).unwrap();
        assert_eq!(frame.normalization, 5.0);
        assert_eq!(frame.features.0[0], 0.6);
        assert_eq!(frame.features.0[1], 0.8);
        assert_eq!(frame.features.0[FIELD_ACTION_STATE_LEN], 1.0);
        let choice = session.choose(&owner, &binding, frame).unwrap();
        assert_eq!(choice.identity.action, Action::A);
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        assert_eq!(session.position(), -1);
        let outcome = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        assert_eq!(outcome.data.displacement, -1);
        let report = session.update(&owner, &binding, &outcome).unwrap();
        assert_eq!(report.head_revision, 1);
        assert_eq!(session.head_row(Action::A)[0], -0.05 * 0.6);
        assert_eq!(session.head_row(Action::A)[1], -0.05 * 0.8);
        assert_eq!(session.head_row(Action::A)[FIELD_ACTION_STATE_LEN], -0.05);
        assert_eq!(session.head_row(Action::B), &[0.0; FIELD_ACTION_FEATURE_LEN]);
        assert_eq!(choose(&mut session, &owner, &binding).identity.action, Action::B);
    }

    #[test]
    fn normalization_floor_extreme_f32_and_bad_shape_are_explicit() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let mut small = [0.0; FIELD_ACTION_STATE_LEN];
        small[0] = 0.5;
        let frame = session.observe_actual_forward(&owner, &binding, &small).unwrap();
        assert_eq!(frame.normalization, 1.0);
        assert_eq!(frame.features.0[0], 0.5);
        let large = [f32::MAX; FIELD_ACTION_STATE_LEN];
        let frame = session.observe_actual_forward(&owner, &binding, &large).unwrap();
        assert!(frame.normalization.is_finite());
        assert!(frame.features.0.iter().all(|value| value.is_finite()));
        let before = session.data.clone();
        assert_eq!(session.observe_actual_forward(&owner, &binding, &[0.0; 511]).unwrap_err(), ActionSessionError::ShapeMismatch);
        assert_eq!(session.data, before);
        assert_eq!(session.status(), ActionSessionStatus::Unbound);
    }

    #[test]
    fn same_binding_foreign_owner_and_clone_cannot_act() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let before = session.data.clone();
        let mut foreign = ActionOwnerSlot::default();
        foreign.mint().unwrap();
        assert_eq!(session.dispatch(&foreign, &binding, &choice).unwrap_err(), ActionSessionError::WrongOwner);
        assert_eq!(session.data, before);
        assert_eq!(session.preflight(&owner.clone(), &binding), Err(ActionSessionError::Unbound));
        let mut cloned = session.clone();
        assert_eq!(cloned.data, before);
        assert_eq!(cloned.status(), ActionSessionStatus::Unbound);
        assert_eq!(cloned.dispatch(&owner, &binding, &choice).unwrap_err(), ActionSessionError::Unbound);
        assert!(session.is_bound());
    }

    #[test]
    fn wrong_binding_and_foreign_epoch_are_read_only_failures() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let before = session.data.clone();
        assert_eq!(session.dispatch(&owner, &ImmutableBinding::new([8; 32]), &choice).unwrap_err(), ActionSessionError::BindingMismatch);
        assert_eq!(session.data, before);
        let mut other_session = ActionSession::new(&owner, binding, ActionSessionConfig::default()).unwrap();
        let foreign = choose(&mut other_session, &owner, &binding);
        assert_eq!(session.dispatch(&owner, &binding, &foreign).unwrap_err(), ActionSessionError::ForeignReceipt);
        assert_eq!(session.data, before);
    }

    #[test]
    fn stale_frame_rejected_and_delayed_forward_preserves_original_features() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let stale = session.observe_actual_forward(&owner, &binding, &input()).unwrap();
        let current = session.observe_actual_forward(&owner, &binding, &input()).unwrap();
        let before = session.data.clone();
        assert_eq!(session.choose(&owner, &binding, stale).unwrap_err(), ActionSessionError::StaleFrame);
        assert_eq!(session.data, before);
        let choice = session.choose(&owner, &binding, current).unwrap();
        let saved = session.data.pending.as_ref().unwrap().features.clone();
        let mut different = [0.0; FIELD_ACTION_STATE_LEN];
        different[7] = 1.0;
        let neutral = session.observe_actual_forward(&owner, &binding, &different).unwrap();
        assert_ne!(neutral.features, saved);
        assert_eq!(session.data.pending.as_ref().unwrap().features, saved);
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let observed = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        session.update(&owner, &binding, &observed).unwrap();
        assert_eq!(session.head_row(Action::A)[0], -0.05 * 0.6);
        assert_eq!(session.head_row(Action::A)[7], 0.0);
    }

    #[test]
    fn preacceptance_and_unobserved_targets_are_rejected() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let prepared = session.data.world.prepare(session.data.pending.as_ref().unwrap()).unwrap();
        // Fault fabrication is possible only inside this private test module.
        let premature = ActionAcceptance { runtime: choice.runtime, data: prepared.acceptance };
        let before = session.data.clone();
        assert_eq!(session.observe_outcome(&owner, &binding, &premature).unwrap_err(), ActionSessionError::OutcomeBeforeAcceptance);
        assert_eq!(session.data, before);
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let unobserved = ActionOutcome {
            runtime: accepted.runtime,
            data: session.data.world.read_outcome(accepted.data).unwrap(),
        };
        let before = session.data.clone();
        assert_eq!(session.update(&owner, &binding, &unobserved).unwrap_err(), ActionSessionError::OutcomeNotObserved);
        assert_eq!(session.data, before);
    }

    #[test]
    fn duplicate_and_stale_receipts_do_not_write() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let before = session.data.clone();
        assert_eq!(session.dispatch(&owner, &binding, &choice).unwrap_err(), ActionSessionError::DuplicateDispatch);
        assert_eq!(session.data, before);
        let observed = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        let before = session.data.clone();
        assert_eq!(session.observe_outcome(&owner, &binding, &accepted).unwrap_err(), ActionSessionError::DuplicateOutcome);
        assert_eq!(session.data, before);
        session.update(&owner, &binding, &observed).unwrap();
        let before = session.data.clone();
        assert_eq!(session.update(&owner, &binding, &observed).unwrap_err(), ActionSessionError::NoPending);
        assert_eq!(session.data, before);
        let new_choice = choose(&mut session, &owner, &binding);
        let new_acceptance = session.dispatch(&owner, &binding, &new_choice).unwrap();
        session.observe_outcome(&owner, &binding, &new_acceptance).unwrap();
        let before = session.data.clone();
        assert_eq!(session.update(&owner, &binding, &observed).unwrap_err(), ActionSessionError::ForeignReceipt);
        assert_eq!(session.data, before);
    }

    #[test]
    fn rejected_bound_is_no_update_and_not_zero_reward() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig { initial_position: -8, max_actions: 64 });
        let choice = choose(&mut session, &owner, &binding);
        let before = session.data.clone();
        assert_eq!(session.dispatch(&owner, &binding, &choice).unwrap_err(), ActionSessionError::BoundaryRejected);
        assert_eq!(session.data, before);
        assert_eq!(session.status(), ActionSessionStatus::Pending);
        assert_eq!(session.counters().head_revision, 0);
    }

    #[test]
    fn omitted_apply_fails_independent_readback_even_with_forged_acceptance() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let prepared = session.data.world.prepare(session.data.pending.as_ref().unwrap()).unwrap();
        // Deliberate no-apply ablation: bypass only apply, leaving a forged
        // acceptance in the test's private data. There is no production switch.
        session.data.pending.as_mut().unwrap().acceptance = Some(prepared.acceptance);
        session.data.last_accepted = Some(choice.identity);
        let acceptance = ActionAcceptance { runtime: choice.runtime, data: prepared.acceptance };
        let before = session.data.clone();
        assert_eq!(session.observe_outcome(&owner, &binding, &acceptance).unwrap_err(), ActionSessionError::WorldMismatch);
        assert_eq!(session.data, before);
        assert_eq!(session.position(), 0);
        assert_eq!(session.counters().head_revision, 0);
    }

    #[test]
    fn omitted_update_keeps_head_and_pending_after_real_world_effect() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let before_head = session.data.head.clone();
        assert_eq!(session.preflight_owned_forward(&owner, &binding), Err(ActionSessionError::PendingExists));
        assert!(session.preflight_neutral_forward(&owner, &binding).is_ok());
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let _outcome = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        assert_eq!(session.position(), -1);
        assert_eq!(session.data.head, before_head);
        assert_eq!(session.status(), ActionSessionStatus::Accepted);
        let frame = session.observe_actual_forward(&owner, &binding, &input()).unwrap();
        assert_eq!(session.choose(&owner, &binding, frame).unwrap_err(), ActionSessionError::PendingExists);
    }

    #[test]
    fn nonfinite_actual_state_revokes_authority_without_data_commit() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let before = session.data.clone();
        let mut invalid = input();
        invalid[17] = f32::NAN;
        assert_eq!(session.observe_actual_forward(&owner, &binding, &invalid).unwrap_err(), ActionSessionError::NonFinite);
        assert_eq!(session.data, before);
        assert_eq!(session.status(), ActionSessionStatus::Unbound);
    }

    #[test]
    fn nonfinite_candidate_rejects_whole_head_commit() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut session, &owner, &binding);
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let observed = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        // Private adversarial numerical fixture, not a configurable user head.
        session.data.head[0].0[FIELD_ACTION_STATE_LEN] = f64::MAX;
        session.data.pending.as_mut().unwrap().prediction = -f64::MAX;
        let before = session.data.clone();
        assert_eq!(session.update(&owner, &binding, &observed).unwrap_err(), ActionSessionError::NonFinite);
        assert_eq!(session.data, before);
        assert_eq!(session.status(), ActionSessionStatus::Unbound);
    }

    #[test]
    fn clone_json_and_cbor_retain_learned_data_and_pending_but_not_authority() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        complete(&mut session, &owner, &binding);
        let choice = choose(&mut session, &owner, &binding);
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let outcome = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        let json = serde_json::to_vec(&session).unwrap();
        let mut from_json: ActionSession = serde_json::from_slice(&json).unwrap();
        let mut cbor = Vec::new();
        ciborium::ser::into_writer(&session, &mut cbor).unwrap();
        let from_cbor: ActionSession = ciborium::de::from_reader(cbor.as_slice()).unwrap();
        for retained in [session.clone(), from_cbor] {
            assert_eq!(retained.data, session.data);
            assert_eq!(retained.status(), ActionSessionStatus::Unbound);
        }
        assert_eq!(from_json.data, session.data);
        assert_eq!(from_json.status(), ActionSessionStatus::Unbound);
        assert_eq!(from_json.update(&owner, &binding, &outcome).unwrap_err(), ActionSessionError::Unbound);
        assert!(session.is_bound());
        session.update(&owner, &binding, &outcome).unwrap();
    }

    #[test]
    fn fixed_storage_rejects_extra_missing_and_nonfinite_values() {
        assert!(serde_json::from_str::<FixedF64<2>>("[1]").is_err());
        assert!(serde_json::from_str::<FixedF64<2>>("[1,2,3]").is_err());
        assert!(serde_json::from_str::<FixedF64<2>>("[1,null]").is_err());
        assert_eq!(serde_json::from_str::<FixedF64<2>>("[1,2]").unwrap().0, [1.0, 2.0]);
        let (owner, binding, session) = fresh(ActionSessionConfig::default());
        let mut value = serde_json::to_value(&session).unwrap();
        value["data"]["config"]["max_actions"] = serde_json::json!(65);
        assert!(serde_json::from_value::<ActionSession>(value).is_err());
        assert!(session.preflight(&owner, &binding).is_ok());
    }

    #[test]
    fn limits_are_checked_before_producer_and_do_not_mutate_data() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig { initial_position: 0, max_actions: 1 });
        complete(&mut session, &owner, &binding);
        let before = session.data.clone();
        assert_eq!(session.preflight_owned_forward(&owner, &binding), Err(ActionSessionError::ActionLimit));
        assert_eq!(session.observe_actual_forward(&owner, &binding, &input()).unwrap_err(), ActionSessionError::ActionLimit);
        assert_eq!(session.data, before);
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        session.data.forward_sequence = MAX_FORWARDS;
        let before = session.data.clone();
        assert_eq!(session.preflight_owned_forward(&owner, &binding), Err(ActionSessionError::ForwardLimit));
        assert_eq!(session.data, before);
    }

    #[test]
    fn identity_allocator_never_issues_zero_or_wraps() {
        let exhausted = AtomicU64::new(u64::MAX);
        assert_eq!(mint_identity_from(&exhausted), Err(ActionSessionError::IdentityExhausted));
        assert_eq!(exhausted.load(Ordering::Relaxed), u64::MAX);
        let last = AtomicU64::new(u64::MAX - 1);
        assert_eq!(mint_identity_from(&last), Ok(Identity(u64::MAX - 1)));
        assert_eq!(mint_identity_from(&last), Err(ActionSessionError::IdentityExhausted));
        let zero = AtomicU64::new(0);
        assert_eq!(mint_identity_from(&zero), Err(ActionSessionError::IdentityExhausted));
        assert!(!ActionOwnerSlot::default().is_bound());
    }

    #[test]
    fn idle_snapshot_rebinds_with_fresh_epoch_and_rejects_old_receipts() {
        let (owner, binding, mut session) = fresh(ActionSessionConfig::default());
        complete(&mut session, &owner, &binding);
        let snapshot = session.snapshot_idle_data().unwrap();
        session.check_snapshot_origin(&snapshot).unwrap();
        let (_, _, foreign_session) = fresh(ActionSessionConfig::default());
        assert_eq!(foreign_session.check_snapshot_origin(&snapshot), Err(ActionSessionError::ForeignReceipt));
        let snapshot_data = snapshot.data.clone();
        let old_choice = choose(&mut session, &owner, &binding);
        assert_eq!(session.snapshot_idle_data().unwrap_err(), ActionSessionError::SnapshotNotIdle);
        let mut fresh_owner = owner.clone();
        fresh_owner.mint().unwrap();
        let mut restored = ActionSession::restore_idle_for_aggregate(&fresh_owner, &binding, snapshot).unwrap();
        assert_eq!(restored.data, snapshot_data);
        assert_ne!(restored.runtime.0, session.runtime.0);
        let new_choice = choose(&mut restored, &fresh_owner, &binding);
        assert_eq!(old_choice.identity, new_choice.identity);
        let before = restored.data.clone();
        assert_eq!(restored.dispatch(&fresh_owner, &binding, &old_choice).unwrap_err(), ActionSessionError::ForeignReceipt);
        assert_eq!(restored.data, before);
        let accepted = restored.dispatch(&fresh_owner, &binding, &new_choice).unwrap();
        let outcome = restored.observe_outcome(&fresh_owner, &binding, &accepted).unwrap();
        restored.update(&fresh_owner, &binding, &outcome).unwrap();
    }

    fn fresh_goal() -> (ActionOwnerSlot, ImmutableBinding, ActionSession) {
        let mut owner = ActionOwnerSlot::default();
        owner.mint().unwrap();
        let binding = ImmutableBinding::new([7; 32]);
        let session = ActionSession::new_experience(&owner, binding, ActionSessionConfig::default()).unwrap();
        (owner, binding, session)
    }

    fn choose_goal(
        session: &mut ActionSession, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
        goal: i8, draws: PolicyDraws,
    ) -> ActionChoice {
        let request = session.prepare_owned_goal_observation(owner, binding, GoalPosition::new(goal).unwrap()).unwrap();
        let actual_seed = *request.seed();
        let frame = session.observe_owned_goal_forward(owner, binding, &request, &actual_seed, &input()).unwrap();
        session.choose_experience(owner, binding, frame, request, draws).unwrap()
    }

    fn complete_goal(
        session: &mut ActionSession, owner: &ActionOwnerSlot, binding: &ImmutableBinding,
        goal: i8, draws: PolicyDraws,
    ) -> ExperienceStepReport {
        let choice = choose_goal(session, owner, binding, goal, draws);
        let accepted = session.dispatch(owner, binding, &choice).unwrap();
        let outcome = session.observe_outcome(owner, binding, &accepted).unwrap();
        session.commit_experience(owner, binding, &outcome).unwrap()
    }

    #[test]
    fn goal_real_readback_commits_original_context_without_head_learning() {
        let (owner, binding, mut session) = fresh_goal();
        // A finite preserved head cannot determine the Goal action.
        session.data.head[0].0[FIELD_ACTION_STATE_LEN] = 123.0;
        let head = session.data.head.clone();
        let choice = choose_goal(&mut session, &owner, &binding, -8, PolicyDraws::new(u64::MAX, 0, 1));
        assert_eq!(choice.identity.action, Action::B);
        let saved_context = session.data.pending.as_ref().unwrap().features.0[..FIELD_ACTION_STATE_LEN].to_vec();
        assert_eq!(session.experience_memory().unwrap().len(), 0);
        let acceptance = session.dispatch(&owner, &binding, &choice).unwrap();
        assert_eq!(session.position(), 1);
        assert_eq!(session.experience_memory().unwrap().len(), 0);
        let unobserved = ActionOutcome { runtime: acceptance.runtime, data: session.data.world.read_outcome(acceptance.data).unwrap() };
        assert_eq!(session.commit_experience(&owner, &binding, &unobserved).unwrap_err(), ActionSessionError::OutcomeNotObserved);
        let outcome = session.observe_outcome(&owner, &binding, &acceptance).unwrap();
        // An unrelated admitted forward cannot replace the stored choice features.
        let mut later = [0.0; FIELD_ACTION_STATE_LEN];
        later[11] = 1.0;
        session.observe_actual_forward(&owner, &binding, &later).unwrap();
        assert_eq!(session.update(&owner, &binding, &outcome).unwrap_err(), ActionSessionError::ModeMismatch);
        let report = session.commit_experience(&owner, &binding, &outcome).unwrap();
        assert_eq!(report.reason, ExperienceChoiceReason::NoExperience);
        assert_eq!(report.distance, None);
        assert_eq!(report.goal.get(), -8);
        assert_eq!(report.memory_revision, 1);
        let row = &session.experience_memory().unwrap().rows()[0];
        assert_eq!(row.context().as_slice(), saved_context.as_slice());
        assert_eq!(row.action(), Action::B);
        assert_eq!(row.after_position(), 1);
        assert_eq!(session.data.head, head);
        assert_eq!(session.counters().head_revision, 0);
        let before = session.data.clone();
        assert_eq!(session.commit_experience(&owner, &binding, &outcome).unwrap_err(), ActionSessionError::NoPending);
        assert_eq!(session.data, before);
        let next = session.prepare_owned_goal_observation(&owner, &binding, GoalPosition::new(-8).unwrap()).unwrap();
        assert_eq!(next.seed()[0], 1.0 / 8.0);
        assert!(next.seed()[1..].iter().all(|value| *value == 0.0));
    }

    #[test]
    fn goal_missing_apply_wrong_owner_and_duplicate_readback_do_not_invent_memory() {
        let (owner, binding, mut session) = fresh_goal();
        let choice = choose_goal(&mut session, &owner, &binding, 0, PolicyDraws::new(0, 0, 1));
        let mut foreign = ActionOwnerSlot::default();
        foreign.mint().unwrap();
        let before = session.data.clone();
        assert_eq!(session.dispatch(&foreign, &binding, &choice).unwrap_err(), ActionSessionError::WrongOwner);
        assert_eq!(session.data, before);
        let prepared = session.data.world.prepare(session.data.pending.as_ref().unwrap()).unwrap();
        session.data.pending.as_mut().unwrap().acceptance = Some(prepared.acceptance);
        let forged = ActionAcceptance { runtime: choice.runtime, data: prepared.acceptance };
        assert_eq!(session.observe_outcome(&owner, &binding, &forged).unwrap_err(), ActionSessionError::WorldMismatch);
        assert!(session.experience_memory().unwrap().is_empty());
        session.data.pending.as_mut().unwrap().acceptance = None;
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        assert_eq!(session.dispatch(&owner, &binding, &choice).unwrap_err(), ActionSessionError::DuplicateDispatch);
        let observed = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        assert_eq!(session.observe_outcome(&owner, &binding, &accepted).unwrap_err(), ActionSessionError::DuplicateOutcome);
        session.commit_experience(&owner, &binding, &observed).unwrap();
        assert_eq!(session.experience_memory().unwrap().len(), 1);
    }

    #[test]
    fn goal_seed_and_request_bind_world_owner_forward_and_memory_generation() {
        let (owner, binding, mut session) = fresh_goal();
        let goal = GoalPosition::new(3).unwrap();
        let request = session.prepare_owned_goal_observation(&owner, &binding, goal).unwrap();
        let mut substituted_seed = *request.seed();
        substituted_seed[1] = 1.0;
        let before = session.data.clone();
        assert_eq!(session.observe_owned_goal_forward(&owner, &binding, &request, &substituted_seed, &input()).unwrap_err(), ActionSessionError::ObservationMismatch);
        assert_eq!(session.data, before);
        let other = ActionSession::new_experience(&owner, binding, ActionSessionConfig::default()).unwrap();
        assert_eq!(other.validate_owned_goal_observation(&owner, &binding, &request, request.seed()), Err(ActionSessionError::ForeignReceipt));
        // A generic frame, despite identical data, has no sealed observation link.
        let generic = session.observe_actual_forward(&owner, &binding, &input()).unwrap();
        assert_eq!(session.choose_experience(&owner, &binding, generic, request, PolicyDraws::new(0, 0, 0)).unwrap_err(), ActionSessionError::ObservationMismatch);
        let stale = session.prepare_owned_goal_observation(&owner, &binding, goal).unwrap();
        complete_goal(&mut session, &owner, &binding, 3, PolicyDraws::new(0, 0, 1));
        assert_eq!(session.validate_owned_goal_observation(&owner, &binding, &stale, stale.seed()), Err(ActionSessionError::ObservationMismatch));
        let request = session.prepare_owned_goal_observation(&owner, &binding, goal).unwrap();
        let seed = *request.seed();
        let frame = session.observe_owned_goal_forward(&owner, &binding, &request, &seed, &input()).unwrap();
        let another = session.prepare_owned_goal_observation(&owner, &binding, goal).unwrap();
        assert_eq!(session.choose_experience(&owner, &binding, frame, another, PolicyDraws::new(0, 0, 0)).unwrap_err(), ActionSessionError::ObservationMismatch);
    }

    #[test]
    fn goal_empty_babbling_and_threshold_equality_prevent_first_action_lock() {
        let (owner, binding, mut session) = fresh_goal();
        let empty = complete_goal(&mut session, &owner, &binding, 8, PolicyDraws::new(u64::MAX, 1, 0));
        assert_eq!(empty.action, Action::A);
        assert_eq!(empty.reason, ExperienceChoiceReason::NoExperience);
        let exploit = complete_goal(&mut session, &owner, &binding, 8,
            PolicyDraws::new(EXPERIENCE_EXPLORATION_THRESHOLD, 1, 1));
        assert_eq!(exploit.action, Action::A);
        assert_eq!(exploit.reason, ExperienceChoiceReason::Memory);
        let explore = complete_goal(&mut session, &owner, &binding, 8,
            PolicyDraws::new(EXPERIENCE_EXPLORATION_THRESHOLD - 1, 0, 1));
        assert_eq!(explore.action, Action::B);
        assert_eq!(explore.reason, ExperienceChoiceReason::Exploration);
        assert_eq!(explore.distance, None);
        assert_eq!(session.experience_memory().unwrap().rows()[2].action(), Action::B);
    }

    #[test]
    fn goal_all_sixty_four_outcomes_retained_and_next_preflight_is_read_only() {
        let (owner, binding, mut session) = fresh_goal();
        for index in 0..64 {
            let report = complete_goal(&mut session, &owner, &binding, 0, PolicyDraws::new(0, 0, (index + 1) % 2));
            assert_eq!(report.memory_len, index as usize + 1);
        }
        assert_eq!(session.position(), 0);
        assert_eq!(session.experience_memory().unwrap().len(), 64);
        let before = session.data.clone();
        assert_eq!(session.prepare_owned_goal_observation(&owner, &binding, GoalPosition::new(0).unwrap()).unwrap_err(), ActionSessionError::ActionLimit);
        assert_eq!(session.data, before);
        assert_eq!(session.counters().forwards, 64);
        assert_eq!(session.counters().world_revision, 64);
    }

    #[test]
    fn goal_nonfinite_frame_and_known_pending_failure_do_not_admit_a_choice() {
        let (owner, binding, mut session) = fresh_goal();
        let request = session.prepare_owned_goal_observation(&owner, &binding, GoalPosition::new(0).unwrap()).unwrap();
        let seed = *request.seed();
        let mut invalid = input();
        invalid[9] = f32::INFINITY;
        let before = session.data.clone();
        assert_eq!(session.observe_owned_goal_forward(&owner, &binding, &request, &seed, &invalid).unwrap_err(), ActionSessionError::NonFinite);
        assert_eq!(session.data, before);
        assert_eq!(session.status(), ActionSessionStatus::Unbound);
        let (owner, binding, mut session) = fresh_goal();
        choose_goal(&mut session, &owner, &binding, 0, PolicyDraws::new(0, 0, 1));
        let before = session.data.clone();
        assert_eq!(session.prepare_owned_goal_observation(&owner, &binding, GoalPosition::new(1).unwrap()).unwrap_err(), ActionSessionError::PendingExists);
        assert_eq!(session.data, before);
    }

    #[test]
    fn goal_data_clone_named_serde_and_idle_restore_keep_bank_but_not_authority() {
        let (owner, binding, mut session) = fresh_goal();
        complete_goal(&mut session, &owner, &binding, -1, PolicyDraws::new(0, 0, 0));
        let json = serde_json::to_vec(&session).unwrap();
        let restored_json: ActionSession = serde_json::from_slice(&json).unwrap();
        let mut cbor = Vec::new();
        ciborium::ser::into_writer(&session, &mut cbor).unwrap();
        let restored_cbor: ActionSession = ciborium::de::from_reader(cbor.as_slice()).unwrap();
        for retained in [session.clone(), restored_json, restored_cbor] {
            assert_eq!(retained.data, session.data);
            assert_eq!(retained.experience_memory(), session.experience_memory());
            assert_eq!(retained.status(), ActionSessionStatus::Unbound);
        }
        let snapshot = session.snapshot_idle_data().unwrap();
        let data = snapshot.data.clone();
        let old_choice = choose_goal(&mut session, &owner, &binding, -1, PolicyDraws::new(0, 0, 1));
        let mut replacement_owner = owner.clone();
        replacement_owner.mint().unwrap();
        let mut restored = ActionSession::restore_idle_for_aggregate(&replacement_owner, &binding, snapshot).unwrap();
        assert_eq!(restored.data, data);
        let new_choice = choose_goal(&mut restored, &replacement_owner, &binding, -1, PolicyDraws::new(0, 0, 1));
        assert_eq!(new_choice.identity, old_choice.identity);
        assert_eq!(restored.dispatch(&replacement_owner, &binding, &old_choice).unwrap_err(), ActionSessionError::ForeignReceipt);
        let accepted = restored.dispatch(&replacement_owner, &binding, &new_choice).unwrap();
        let observed = restored.observe_outcome(&replacement_owner, &binding, &accepted).unwrap();
        restored.commit_experience(&replacement_owner, &binding, &observed).unwrap();
        assert_eq!(restored.experience_memory().unwrap().len(), 2);
    }

    #[test]
    fn legacy_named_data_stays_v1_and_goal_version_mode_mismatches_reject() {
        let (owner, binding, mut legacy) = fresh(ActionSessionConfig::default());
        let choice = choose(&mut legacy, &owner, &binding);
        let value = serde_json::to_value(&legacy).unwrap();
        assert_eq!(value["data"]["version"], 1);
        assert!(value["data"].get("experience").is_none());
        assert!(value["data"]["pending"].get("experience").is_none());
        assert!(value["data"]["pending"]["identity"].get("experience").is_none());
        let retained: ActionSession = serde_json::from_value(value).unwrap();
        assert_eq!(retained.mode(), ActionSessionMode::LegacyDisplacementV1);
        assert_eq!(retained.data, legacy.data);
        assert_eq!(legacy.prepare_owned_goal_observation(&owner, &binding, GoalPosition::new(0).unwrap()).unwrap_err(), ActionSessionError::PendingExists);
        let accepted = legacy.dispatch(&owner, &binding, &choice).unwrap();
        let observed = legacy.observe_outcome(&owner, &binding, &accepted).unwrap();
        assert_eq!(legacy.commit_experience(&owner, &binding, &observed).unwrap_err(), ActionSessionError::ModeMismatch);
        legacy.update(&owner, &binding, &observed).unwrap();
        assert_eq!(legacy.prepare_owned_goal_observation(&owner, &binding, GoalPosition::new(0).unwrap()).unwrap_err(), ActionSessionError::ModeMismatch);
        let (_, _, goal) = fresh_goal();
        let mut value = serde_json::to_value(&goal).unwrap();
        value["data"]["version"] = serde_json::json!(1);
        assert!(serde_json::from_value::<ActionSession>(value).is_err());
        let mut value = serde_json::to_value(&goal).unwrap();
        value["data"]["experience"]["mode"] = serde_json::json!("LegacyDisplacementV1");
        assert!(serde_json::from_value::<ActionSession>(value).is_err());
        let snapshot = goal.snapshot_idle_data().unwrap();
        assert_eq!(legacy.check_snapshot_origin(&snapshot), Err(ActionSessionError::ModeMismatch));
    }

    #[test]
    fn goal_reordered_outcome_and_later_failure_preserve_actual_effect_and_bank() {
        let (owner, binding, mut session) = fresh_goal();
        let first = choose_goal(&mut session, &owner, &binding, 1, PolicyDraws::new(0, 0, 1));
        let accepted = session.dispatch(&owner, &binding, &first).unwrap();
        let old = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        session.commit_experience(&owner, &binding, &old).unwrap();
        let second = choose_goal(&mut session, &owner, &binding, 0, PolicyDraws::new(0, 0, 0));
        let accepted = session.dispatch(&owner, &binding, &second).unwrap();
        let current = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        let before = session.data.clone();
        assert_eq!(session.commit_experience(&owner, &binding, &old).unwrap_err(), ActionSessionError::ForeignReceipt);
        assert_eq!(session.data, before);
        session.commit_experience(&owner, &binding, &current).unwrap();
        let committed = session.data.clone();
        // Deliberate late separate-update failure: authentic evidence and memory
        // already exist, and retiring authority cannot erase either world write.
        assert_eq!(session.update(&owner, &binding, &current).unwrap_err(), ActionSessionError::ModeMismatch);
        session.revoke();
        assert_eq!(session.data, committed);
        assert_eq!(session.position(), 0);
        assert_eq!(session.experience_memory().unwrap().len(), 2);
        assert_eq!(session.data.last_accepted, Some(second.identity));
        assert_eq!(session.data.last_delivered, Some(second.identity));
        assert_eq!(session.status(), ActionSessionStatus::Unbound);
    }

    #[test]
    fn goal_boundary_rejection_keeps_pending_evidence_without_fabricated_row() {
        let mut owner = ActionOwnerSlot::default();
        owner.mint().unwrap();
        let binding = ImmutableBinding::new([7; 32]);
        let mut session = ActionSession::new_experience(&owner, binding,
            ActionSessionConfig { initial_position: 8, max_actions: 64 }).unwrap();
        let choice = choose_goal(&mut session, &owner, &binding, -8, PolicyDraws::new(0, 0, 1));
        let before = session.data.clone();
        assert_eq!(session.dispatch(&owner, &binding, &choice).unwrap_err(), ActionSessionError::BoundaryRejected);
        assert_eq!(session.data, before);
        assert_eq!(session.position(), 8);
        assert!(session.experience_memory().unwrap().is_empty());
        assert_eq!(session.status(), ActionSessionStatus::Pending);
    }

    #[test]
    fn goal_unexpected_append_failure_revokes_without_erasing_accepted_action() {
        let (owner, binding, mut session) = fresh_goal();
        let choice = choose_goal(&mut session, &owner, &binding, 1, PolicyDraws::new(0, 0, 1));
        let accepted = session.dispatch(&owner, &binding, &choice).unwrap();
        let observed = session.observe_outcome(&owner, &binding, &accepted).unwrap();
        // Deliberately remove only the empty bank's reserved allocation. This
        // cannot be done through the public immutable data view.
        session.data.experience.as_mut().unwrap().memory = ExperienceMemory::new();
        let before = session.data.clone();
        assert_eq!(session.commit_experience(&owner, &binding, &observed).unwrap_err(),
            ActionSessionError::ExperienceMemory(ExperienceMemoryError::CapacityNotReserved));
        assert_eq!(session.data, before);
        assert_eq!(session.position(), 1);
        assert_eq!(session.data.pending.as_ref().unwrap().observed, Some(observed.data));
        assert_eq!(session.data.last_accepted, Some(choice.identity));
        assert_eq!(session.status(), ActionSessionStatus::Unbound);
    }

}
