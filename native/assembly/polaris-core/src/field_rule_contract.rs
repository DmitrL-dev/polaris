//! Exact, bounded CPU field-rule application for isolated engineering fixtures.
//!
//! This adapter operates on the supplied `FieldCognition::nca`, not an Organism,
//! DGM metadata map, controller, or production persistence path. Its checked
//! capability proves only one declared explicit CPU transition: finite observed
//! updates and states, and bit-preserved identity/goal channels. It does not
//! establish task acquisition, behavioral identity, or deployment authority.
//!
//! All digests use SHA-256, domain-separated versioned preimages, little-endian
//! u64 dimensions, tagged row-major f32 bits, and explicit representation IDs.
//! Signed zero is preserved, never normalized. No capability is deserializable.
//! The standalone checkpoint supplements a matching state snapshot; it is not a
//! full runtime checkpoint or a durable-publication receipt. Admission requires
//! `gpu_disabled=true`; the dispatch pin is part of configuration identity.
//! Transient FieldCognition forward-model history is outside the one-step trial.

use crate::field_cognition::FieldCognition;
use crate::nca_reasoning::{NCAReasoning, CPU_STABILIZER_CONTRACT};
use ndarray::{Array2, Array3};
use sha2::{Digest as _, Sha256};

/// Explicitly versions this new finite-check contract separately from old trials.
pub const FIELD_RULE_CONTRACT: &[u8] = b"polaris-field-rule-cpu-exact-v1";
const CHECKPOINT_MAGIC: &[u8; 8] = b"PFRULE01";
const CHECKPOINT_VERSION: u32 = 1;
// magic + version + reset + space + encoder/readout + config/state/rule + shape
const CHECKPOINT_HEADER_BYTES: usize = 8 + 4 + 4 + 4 + 64 + 96 + 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuleDigest(pub [u8; 32]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateSpace {
    FullSpatialField,
    CentralReadout,
    PooledCompatibility,
    MemoryEmbedding,
}

/// IDs are caller-owned names for the encoder and readout contract. This adapter
/// admits only FullSpatialField and never infers a space from vector length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepresentationIdentity {
    pub space: StateSpace,
    pub encoder: [u8; 32],
    pub readout: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixSpace {
    PerceptionToHidden,
    HiddenToState,
}

#[derive(Clone, Debug)]
pub struct MatrixBits {
    space: MatrixSpace,
    rows: usize,
    cols: usize,
    bits: Vec<u32>,
}

impl MatrixBits {
    pub fn new(
        space: MatrixSpace,
        rows: usize,
        cols: usize,
        bits: Vec<u32>,
        limits: RuleLimits,
    ) -> Result<Self, RuleError> {
        check_matrix(rows, cols, &bits, limits)?;
        Ok(Self {
            space,
            rows,
            cols,
            bits,
        })
    }

    pub fn from_array(
        space: MatrixSpace,
        array: &Array2<f32>,
        limits: RuleLimits,
    ) -> Result<Self, RuleError> {
        limits.elements(array.len())?;
        limits.bytes(mul(array.len(), 4)?)?;
        finite(array.iter().copied())?;
        Self::new(
            space,
            array.nrows(),
            array.ncols(),
            array.iter().map(|v| v.to_bits()).collect(),
            limits,
        )
    }

    pub fn bits(&self) -> &[u32] {
        &self.bits
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
}

/// Bounds are checked before this adapter clones or decodes tensors. They bound
/// its requested tensor storage, not allocator overhead or the whole process.
#[derive(Clone, Copy, Debug)]
pub struct RuleLimits {
    pub max_tensor_elements: usize,
    pub max_working_bytes: usize,
    pub max_checkpoint_bytes: usize,
}

impl Default for RuleLimits {
    fn default() -> Self {
        Self {
            max_tensor_elements: 1_048_576,
            max_working_bytes: 64 * 1024 * 1024,
            max_checkpoint_bytes: 16 * 1024 * 1024,
        }
    }
}

impl RuleLimits {
    fn elements(self, n: usize) -> Result<(), RuleError> {
        if n > self.max_tensor_elements {
            Err(RuleError::AllocationBound)
        } else {
            Ok(())
        }
    }
    fn bytes(self, n: usize) -> Result<(), RuleError> {
        if n > self.max_working_bytes {
            Err(RuleError::AllocationBound)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuleError {
    Shape,
    Overflow,
    AllocationBound,
    NonFinite,
    WrongSpace,
    WrongRepresentation,
    StaleRule,
    StaleState,
    StaleConfiguration,
    CandidateChanged,
    UnsupportedContract(&'static str),
    InvalidFiringPlan,
    InvalidTransition,
    ImmutableChannelsChanged,
    MalformedCheckpoint,
    CheckpointVersion,
    CheckpointIntegrity,
}

impl std::fmt::Display for RuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for RuleError {}

/// Exact parent identity, including full grid, adaptive gate state and counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParentBinding {
    pub rule: RuleDigest,
    pub state: RuleDigest,
    pub configuration: RuleDigest,
    pub representation: RuleDigest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratorIdentity {
    pub kind: [u8; 32],
    pub source: [u8; 32],
    pub configuration: [u8; 32],
}

/// Immutable candidate payload. Constructing this does not admit it for apply.
#[derive(Clone, Debug)]
pub struct FieldRuleCandidate {
    parent: ParentBinding,
    perception: MatrixBits,
    update: MatrixBits,
    generator: GeneratorIdentity,
}

impl FieldRuleCandidate {
    pub fn prepare(
        field: &FieldCognition,
        representation: RepresentationIdentity,
        perception: MatrixBits,
        update: MatrixBits,
        generator: GeneratorIdentity,
        limits: RuleLimits,
    ) -> Result<Self, RuleError> {
        let parent = parent_binding(field, representation, limits)?;
        validate_payload(field, &perception, &update, limits)?;
        Ok(Self {
            parent,
            perception,
            update,
            generator,
        })
    }
    pub fn parent(&self) -> ParentBinding {
        self.parent
    }
    pub fn generator(&self) -> GeneratorIdentity {
        self.generator
    }
}

/// One CPU-serial trial starts at the exact current grid without reseeding/reset.
/// The supplied rolls replace random/frozen firing for this single step only.
#[derive(Clone, Copy, Debug)]
pub struct ExplicitTrial<'a> {
    pub trial_id: [u8; 32],
    pub fire_rolls: &'a [f32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrialReceipt {
    pub trial_id: [u8; 32],
    pub candidate: RuleDigest,
    pub firing_plan: RuleDigest,
    pub parent: ParentBinding,
    pub result_state: RuleDigest,
    /// Exactly one observed CPU step. No lifecycle methods or external effects.
    pub steps: u32,
}

/// Private fields and absence of Deserialize prevent public success flags from
/// minting this capability. Receipt access is read-only and explicitly scoped.
#[derive(Debug)]
pub struct CheckedFieldRule {
    candidate: FieldRuleCandidate,
    receipt: TrialReceipt,
}
impl CheckedFieldRule {
    pub fn receipt(&self) -> &TrialReceipt {
        &self.receipt
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyMode {
    Apply,
    Disabled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleDecision {
    Committed,
    Unchanged,
    Disabled,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApplyReceipt {
    pub decision: RuleDecision,
    pub before: RuleDigest,
    pub after: RuleDigest,
    pub trial: TrialReceipt,
}

/// Holds exclusive access across assessment and apply. Previously prepared
/// candidates still undergo a full parent comparison at both boundaries.
pub struct FieldRuleSession<'a> {
    field: &'a mut FieldCognition,
    representation: RepresentationIdentity,
    limits: RuleLimits,
}

impl<'a> FieldRuleSession<'a> {
    pub fn new(
        field: &'a mut FieldCognition,
        representation: RepresentationIdentity,
        limits: RuleLimits,
    ) -> Result<Self, RuleError> {
        parent_binding(field, representation, limits)?;
        Ok(Self {
            field,
            representation,
            limits,
        })
    }

    pub fn assess(
        &self,
        candidate: FieldRuleCandidate,
        trial: ExplicitTrial<'_>,
    ) -> Result<CheckedFieldRule, RuleError> {
        let actual = parent_binding(self.field, self.representation, self.limits)?;
        compare_parent(candidate.parent, actual)?;
        validate_payload(
            self.field,
            &candidate.perception,
            &candidate.update,
            self.limits,
        )?;
        let cells = mul(self.field.nca.height, self.field.nca.width)?;
        if trial.fire_rolls.len() != cells
            || trial
                .fire_rolls
                .iter()
                .any(|v| !v.is_finite() || !(0.0..1.0).contains(v))
        {
            return Err(RuleError::InvalidFiringPlan);
        }
        let identity_before = immutable_digest(&self.field.nca);
        // Owned ndarray slices can retain much larger backing allocations than
        // their logical lengths. Never Clone their OwnedRepr: materialize only
        // admitted logical elements in row-major order. FieldCognition's
        // transient forward-model history is outside this one-step trial.
        let (perception, update) = decode_payload(&candidate)?;
        let mut shadow = logical_trial_copy(&self.field.nca, perception, update)?;
        let observed = shadow
            .step_with_fire_rolls_observed(trial.fire_rolls)
            .map_err(|_| RuleError::InvalidTransition)?;
        if observed.pre_stabilizer.non_finite != 0
            || observed.post_stabilizer.non_finite != 0
            || observed.applied_update.iter().any(|v| !v.is_finite())
            || shadow.grid.iter().any(|v| !v.is_finite())
            || shadow.gate_logit.iter().any(|v| !v.is_finite())
            || !shadow.last_stabilizer_report.numerically_valid()
        {
            return Err(RuleError::InvalidTransition);
        }
        if immutable_digest(&shadow) != identity_before {
            return Err(RuleError::ImmutableChannelsChanged);
        }
        let receipt = TrialReceipt {
            trial_id: trial.trial_id,
            candidate: candidate_digest(&candidate),
            firing_plan: floats_digest(b"firing-plan", trial.fire_rolls.iter().copied()),
            parent: actual,
            result_state: state_digest(&shadow),
            steps: 1,
        };
        Ok(CheckedFieldRule { candidate, receipt })
    }

    pub fn apply(
        &mut self,
        checked: CheckedFieldRule,
        mode: ApplyMode,
    ) -> Result<ApplyReceipt, RuleError> {
        let actual = parent_binding(self.field, self.representation, self.limits)?;
        compare_parent(checked.candidate.parent, actual)?;
        if candidate_digest(&checked.candidate) != checked.receipt.candidate
            || checked.receipt.parent != checked.candidate.parent
        {
            return Err(RuleError::CandidateChanged);
        }
        validate_payload(
            self.field,
            &checked.candidate.perception,
            &checked.candidate.update,
            self.limits,
        )?;
        // Complete BOTH fallible decodes before the first assignment.
        let (perception, update) = decode_payload(&checked.candidate)?;
        let after = rule_digest_parts(
            self.field,
            &perception,
            &update,
            &self.field.nca.percept_kernels,
            &self.field.nca.percept_scales,
        );
        let decision = if mode == ApplyMode::Disabled {
            RuleDecision::Disabled
        } else if after == actual.rule {
            RuleDecision::Unchanged
        } else {
            self.field.nca.perception_w = perception;
            self.field.nca.update_w = update;
            RuleDecision::Committed
        };
        Ok(ApplyReceipt {
            decision,
            before: actual.rule,
            after: if decision == RuleDecision::Committed {
                after
            } else {
                actual.rule
            },
            trial: checked.receipt,
        })
    }
}

pub fn parent_binding(
    field: &FieldCognition,
    representation: RepresentationIdentity,
    limits: RuleLimits,
) -> Result<ParentBinding, RuleError> {
    check_representation(representation)?;
    validate_field(field, limits)?;
    Ok(ParentBinding {
        rule: rule_digest_parts(
            field,
            &field.nca.perception_w,
            &field.nca.update_w,
            &field.nca.percept_kernels,
            &field.nca.percept_scales,
        ),
        state: state_digest(&field.nca),
        configuration: configuration_digest(field),
        representation: representation_digest(representation),
    })
}

fn compare_parent(expected: ParentBinding, actual: ParentBinding) -> Result<(), RuleError> {
    if expected.representation != actual.representation {
        return Err(RuleError::WrongRepresentation);
    }
    if expected.configuration != actual.configuration {
        return Err(RuleError::StaleConfiguration);
    }
    if expected.rule != actual.rule {
        return Err(RuleError::StaleRule);
    }
    if expected.state != actual.state {
        return Err(RuleError::StaleState);
    }
    Ok(())
}

fn check_representation(value: RepresentationIdentity) -> Result<(), RuleError> {
    if value.space != StateSpace::FullSpatialField {
        return Err(RuleError::WrongSpace);
    }
    Ok(())
}
fn add(a: usize, b: usize) -> Result<usize, RuleError> {
    a.checked_add(b).ok_or(RuleError::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize, RuleError> {
    a.checked_mul(b).ok_or(RuleError::Overflow)
}
fn finite(values: impl Iterator<Item = f32>) -> Result<(), RuleError> {
    if values.into_iter().any(|v| !v.is_finite()) {
        Err(RuleError::NonFinite)
    } else {
        Ok(())
    }
}
fn check_matrix(
    rows: usize,
    cols: usize,
    bits: &[u32],
    limits: RuleLimits,
) -> Result<(), RuleError> {
    let count = mul(rows, cols)?;
    limits.elements(count)?;
    limits.bytes(mul(count, 4)?)?;
    if rows == 0 || cols == 0 || bits.len() != count {
        return Err(RuleError::Shape);
    }
    finite(bits.iter().map(|v| f32::from_bits(*v)))
}

/// Checks the existing state's dimensions/config without relying on possibly
/// missing legacy-skipped kernel data. Used before standalone kernel restore.
fn validate_base(field: &FieldCognition, limits: RuleLimits) -> Result<(), RuleError> {
    let n = &field.nca;
    if n.height == 0
        || n.width == 0
        || n.n_identity_channels == 0
        || n.n_state_channels == 0
        || n.perception_w.ncols() == 0
        || n.perception_w.nrows() == 0
        || n.height > isize::MAX as usize
        || n.width > isize::MAX as usize
    {
        return Err(RuleError::Shape);
    }
    if !n.gpu_disabled {
        return Err(RuleError::UnsupportedContract(
            "CPU dispatch must be pinned",
        ));
    }
    if n.compose.is_some() || n.compose_gain != 0.0 {
        return Err(RuleError::UnsupportedContract("compose"));
    }
    if n.frozen_fire_rolls.is_some() {
        return Err(RuleError::UnsupportedContract("frozen firing mask"));
    }
    if n.gpu_seeds.is_some() {
        return Err(RuleError::UnsupportedContract("GPU random state"));
    }
    let channels = add(
        add(n.n_identity_channels, n.n_goal_channels)?,
        n.n_state_channels,
    )?;
    let cells = mul(n.height, n.width)?;
    let grid = mul(cells, channels)?;
    limits.elements(grid)?;
    if n.grid.shape() != [n.height, n.width, channels]
        || n.update_w.nrows() != n.perception_w.ncols()
        || n.update_w.ncols() != n.n_state_channels
        || (!n.gate_logit.is_empty() && n.gate_logit.len() != n.n_state_channels)
    {
        return Err(RuleError::Shape);
    }
    if !n.firing_rate.is_finite() || !(0.0..=1.0).contains(&n.firing_rate) {
        return Err(RuleError::NonFinite);
    }
    for count in [
        n.perception_w.len(),
        n.update_w.len(),
        n.percept_kernels.len(),
        n.percept_scales.len(),
        n.gate_logit.len(),
    ] {
        limits.elements(count)?;
    }
    // Conservative incremental tensor request for logical copies: candidate,
    // trial, decoded matrices, update buffers/observation and working storage.
    // Existing owner allocations (including retained ndarray backing) predate
    // this adapter and are not copied or admitted as process-wide memory.
    let mut total = grid;
    for count in [
        n.perception_w.len(),
        n.update_w.len(),
        n.percept_kernels.len(),
        n.percept_scales.len(),
        n.gate_logit.len(),
        cells,
    ] {
        total = add(total, count)?;
    }
    limits.bytes(mul(total, 32)?)?;
    if !n.last_stabilizer_report.numerically_valid() {
        return Err(RuleError::InvalidTransition);
    }
    finite(n.grid.iter().copied())?;
    finite(n.perception_w.iter().copied())?;
    finite(n.update_w.iter().copied())?;
    finite(n.gate_logit.iter().copied())?;
    finite(
        [
            n.firing_rate,
            n.leak_rate,
            n.norm_target,
            n.anchor_beta,
            n.soul_seed,
            n.compose_gain,
            field.input_gain,
            n.last_settle_residual,
            n.last_settle_residual_rms,
        ]
        .into_iter(),
    )?;
    Ok(())
}

fn validate_field(field: &FieldCognition, limits: RuleLimits) -> Result<(), RuleError> {
    validate_base(field, limits)?;
    let n = &field.nca;
    let k = n.percept_kernels.shape()[0];
    if n.percept_kernels.shape()[1..] != [3, 3] || n.percept_scales.len() != k {
        return Err(RuleError::Shape);
    }
    let rows = mul(if k == 0 { 3 } else { k }, n.n_state_channels)?;
    if rows != n.perception_w.nrows() {
        return Err(RuleError::Shape);
    }
    finite(n.percept_kernels.iter().copied())?;
    finite(n.percept_scales.iter().copied())
}

fn validate_payload(
    field: &FieldCognition,
    p: &MatrixBits,
    u: &MatrixBits,
    limits: RuleLimits,
) -> Result<(), RuleError> {
    if p.space != MatrixSpace::PerceptionToHidden || u.space != MatrixSpace::HiddenToState {
        return Err(RuleError::WrongSpace);
    }
    check_matrix(p.rows, p.cols, &p.bits, limits)?;
    check_matrix(u.rows, u.cols, &u.bits, limits)?;
    if p.shape() != field.nca.perception_w.dim() || u.shape() != field.nca.update_w.dim() {
        return Err(RuleError::Shape);
    }
    Ok(())
}
/// Called only after validate_field and validate_payload have admitted the
/// logical tensor sizes. ndarray's derived Clone may copy an owned slice's
/// complete retained allocation, so every ndarray is reconstructed from its
/// logical iterator. The only variable-sized non-array state admitted by v1 is
/// gate_logit/percept_scales; their iterators likewise copy length, not capacity.
pub(crate) fn logical_trial_copy(
    n: &NCAReasoning,
    perception_w: Array2<f32>,
    update_w: Array2<f32>,
) -> Result<NCAReasoning, RuleError> {
    let grid = Array3::from_shape_vec(n.grid.dim(), n.grid.iter().copied().collect())
        .map_err(|_| RuleError::Shape)?;
    let percept_kernels = Array3::from_shape_vec(
        n.percept_kernels.dim(),
        n.percept_kernels.iter().copied().collect(),
    )
    .map_err(|_| RuleError::Shape)?;
    Ok(NCAReasoning {
        grid,
        height: n.height,
        width: n.width,
        n_identity_channels: n.n_identity_channels,
        n_state_channels: n.n_state_channels,
        n_goal_channels: n.n_goal_channels,
        perception_w,
        update_w,
        compose_gain: n.compose_gain,
        compose: None,           // admission rejects even inactive skipped operators
        frozen_fire_rolls: None, // explicit one-step plan, admission rejects a mask
        firing_rate: n.firing_rate,
        leak_rate: n.leak_rate,
        tanh_bound: n.tanh_bound,
        gate_enabled: n.gate_enabled,
        gate_logit: n.gate_logit.iter().copied().collect(),
        standardize: n.standardize,
        norm_target: n.norm_target,
        standardize_meanonly: n.standardize_meanonly,
        anchor_beta: n.anchor_beta,
        soul_seed: n.soul_seed,
        total_steps: n.total_steps,
        total_resets: n.total_resets,
        total_convergences: n.total_convergences,
        total_goal_changes: n.total_goal_changes,
        gpu_seeds: None, // GPU random state is rejected at admission
        gpu_disabled: n.gpu_disabled,
        gpu_steps_taken: n.gpu_steps_taken,
        cpu_steps_taken: n.cpu_steps_taken,
        last_settle_residual: n.last_settle_residual,
        last_settle_residual_rms: n.last_settle_residual_rms,
        last_stabilizer_report: n.last_stabilizer_report,
        percept_kernels,
        percept_scales: n.percept_scales.iter().copied().collect(),
    })
}

fn decode_payload(candidate: &FieldRuleCandidate) -> Result<(Array2<f32>, Array2<f32>), RuleError> {
    let decode = |m: &MatrixBits| {
        Array2::from_shape_vec(
            m.shape(),
            m.bits.iter().map(|v| f32::from_bits(*v)).collect(),
        )
        .map_err(|_| RuleError::Shape)
    };
    let p = decode(&candidate.perception)?;
    let u = decode(&candidate.update)?;
    Ok((p, u))
}

struct Hash(Sha256);
impl Hash {
    fn new(domain: &[u8]) -> Self {
        let mut h = Self(Sha256::new());
        h.bytes(FIELD_RULE_CONTRACT);
        h.bytes(domain);
        h
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.u64(bytes.len() as u64);
        self.0.update(bytes);
    }
    fn u64(&mut self, value: u64) {
        self.0.update(value.to_le_bytes());
    }
    fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }
    fn f32(&mut self, value: f32) {
        self.0.update(value.to_bits().to_le_bytes());
    }
    fn floats(&mut self, values: impl ExactSizeIterator<Item = f32>) {
        self.bytes(b"f32-le-row-major-preserve-signed-zero");
        self.usize(values.len());
        for value in values {
            self.f32(value);
        }
    }
    fn finish(self) -> RuleDigest {
        RuleDigest(self.0.finalize().into())
    }
}
fn floats_digest(domain: &[u8], values: impl ExactSizeIterator<Item = f32>) -> RuleDigest {
    let mut h = Hash::new(domain);
    h.floats(values);
    h.finish()
}
fn representation_digest(r: RepresentationIdentity) -> RuleDigest {
    let mut h = Hash::new(b"representation");
    h.u64(match r.space {
        StateSpace::FullSpatialField => 1,
        StateSpace::CentralReadout => 2,
        StateSpace::PooledCompatibility => 3,
        StateSpace::MemoryEmbedding => 4,
    });
    h.bytes(&r.encoder);
    h.bytes(&r.readout);
    h.finish()
}
fn configuration_digest(field: &FieldCognition) -> RuleDigest {
    let n = &field.nca;
    let mut h = Hash::new(b"configuration-explicit-serial-no-reset-v1");
    // The method named here explicitly ignores runtime environment selectors.
    h.bytes(b"NCAReasoning::step_with_fire_rolls_observed/CPU-correctness-v1");
    h.bytes(CPU_STABILIZER_CONTRACT.as_bytes());
    for v in [
        n.height,
        n.width,
        n.n_identity_channels,
        n.n_goal_channels,
        n.n_state_channels,
        n.perception_w.nrows(),
        n.perception_w.ncols(),
        n.update_w.nrows(),
        n.update_w.ncols(),
        field.settle_steps,
    ] {
        h.usize(v);
    }
    for v in [
        n.firing_rate,
        n.leak_rate,
        n.norm_target,
        n.anchor_beta,
        n.soul_seed,
        n.compose_gain,
        field.input_gain,
    ] {
        h.f32(v);
    }
    for v in [
        n.tanh_bound,
        n.gate_enabled,
        n.standardize,
        n.standardize_meanonly,
        n.gpu_disabled,
    ] {
        h.u64(u64::from(v));
    }
    h.bytes(b"compose-absent/frozen-mask-absent/continue-exact-state");
    h.finish()
}
fn state_digest(n: &NCAReasoning) -> RuleDigest {
    let mut h = Hash::new(b"parent-state");
    for v in n.grid.shape() {
        h.usize(*v);
    }
    h.floats(n.grid.iter().copied());
    h.floats(n.gate_logit.iter().copied());
    for v in [
        n.total_steps,
        n.total_resets,
        n.total_convergences,
        n.total_goal_changes,
        n.cpu_steps_taken,
        n.gpu_steps_taken,
    ] {
        h.u64(v);
    }
    h.f32(n.last_settle_residual);
    h.f32(n.last_settle_residual_rms);
    h.usize(n.last_stabilizer_report.nonfinite_input_values);
    h.usize(n.last_stabilizer_report.stable_fallback_channels);
    h.usize(n.last_stabilizer_report.nonfinite_output_values);
    h.u64(u64::from(n.last_stabilizer_report.invalid_norm_target));
    h.finish()
}
fn immutable_digest(n: &NCAReasoning) -> RuleDigest {
    let mut h = Hash::new(b"immutable-identity-goal-channels");
    h.f32(n.soul_seed);
    for y in 0..n.height {
        for x in 0..n.width {
            for c in 0..n.state_offset() {
                h.f32(n.grid[[y, x, c]]);
            }
        }
    }
    h.finish()
}
fn rule_digest_parts(
    field: &FieldCognition,
    p: &Array2<f32>,
    u: &Array2<f32>,
    k: &Array3<f32>,
    scales: &[f32],
) -> RuleDigest {
    let mut h = Hash::new(b"rule");
    h.bytes(&configuration_digest(field).0);
    for (tag, matrix) in [(b"perception".as_slice(), p), (b"update".as_slice(), u)] {
        h.bytes(tag);
        h.usize(matrix.nrows());
        h.usize(matrix.ncols());
        h.floats(matrix.iter().copied());
    }
    h.bytes(b"structural-kernels");
    for v in k.shape() {
        h.usize(*v);
    }
    h.floats(k.iter().copied());
    h.floats(scales.iter().copied());
    h.finish()
}
fn candidate_digest(c: &FieldRuleCandidate) -> RuleDigest {
    let mut h = Hash::new(b"candidate");
    for d in [
        c.parent.rule,
        c.parent.state,
        c.parent.configuration,
        c.parent.representation,
    ] {
        h.bytes(&d.0);
    }
    for m in [&c.perception, &c.update] {
        h.u64(match m.space {
            MatrixSpace::PerceptionToHidden => 1,
            MatrixSpace::HiddenToState => 2,
        });
        h.usize(m.rows);
        h.usize(m.cols);
        h.floats(m.bits.iter().map(|v| f32::from_bits(*v)));
    }
    for id in [
        c.generator.kind,
        c.generator.source,
        c.generator.configuration,
    ] {
        h.bytes(&id);
    }
    h.finish()
}

/// Only exact continuation is supported. Reset is an explicit incompatibility,
/// rather than silent loss of the state on which a rule was evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetContract {
    ContinueExactStateV1,
    ResetToSoulV1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreReceipt {
    pub restored_rule: RuleDigest,
    pub state: RuleDigest,
    /// This reports an in-memory restore, not file publication or fsync.
    pub structural_filters: usize,
}

/// Encode an exact rule supplement without changing NCA's legacy serde layout.
/// Complete programmable filters/scales are included. The caller must separately
/// retain the bound state, effective config, representation and controller/RNG.
pub fn encode_rule_checkpoint(
    field: &FieldCognition,
    representation: RepresentationIdentity,
    reset: ResetContract,
    limits: RuleLimits,
) -> Result<Vec<u8>, RuleError> {
    check_reset(reset)?;
    let binding = parent_binding(field, representation, limits)?;
    let n = &field.nca;
    let k = n.percept_kernels.shape()[0];
    let count = payload_count(
        n.perception_w.nrows(),
        n.perception_w.ncols(),
        n.n_state_channels,
        k,
        limits,
    )?;
    let length = checkpoint_length(count, limits)?;
    let mut bytes = Vec::with_capacity(length);
    bytes.extend_from_slice(CHECKPOINT_MAGIC);
    bytes.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes()); // exact-state reset contract
    bytes.extend_from_slice(&1u32.to_le_bytes()); // full spatial field
    bytes.extend_from_slice(&representation.encoder);
    bytes.extend_from_slice(&representation.readout);
    for digest in [binding.configuration, binding.state, binding.rule] {
        bytes.extend_from_slice(&digest.0);
    }
    for dim in [
        n.height,
        n.width,
        n.n_identity_channels,
        n.n_goal_channels,
        n.n_state_channels,
        n.perception_w.nrows(),
        n.perception_w.ncols(),
        k,
    ] {
        bytes.extend_from_slice(&(dim as u64).to_le_bytes());
    }
    for value in n
        .perception_w
        .iter()
        .chain(n.update_w.iter())
        .chain(n.percept_kernels.iter())
        .chain(n.percept_scales.iter())
    {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let digest = checkpoint_digest(&bytes);
    bytes.extend_from_slice(&digest.0);
    debug_assert_eq!(bytes.len(), length);
    Ok(bytes)
}

/// Restore into matching existing state/config. Both matrices AND all structural
/// filters/scales are decoded and checked before any assignment. An old loader's
/// missing or zero-filled filter genome can be repaired exactly by this record.
pub fn restore_rule_checkpoint(
    field: &mut FieldCognition,
    representation: RepresentationIdentity,
    reset: ResetContract,
    bytes: &[u8],
    limits: RuleLimits,
) -> Result<RestoreReceipt, RuleError> {
    check_reset(reset)?;
    check_representation(representation)?;
    if bytes.len() > limits.max_checkpoint_bytes {
        return Err(RuleError::AllocationBound);
    }
    if bytes.len() < CHECKPOINT_HEADER_BYTES + 32 {
        return Err(RuleError::MalformedCheckpoint);
    }
    let mut reader = Reader { bytes, position: 0 };
    if reader.take(8)? != CHECKPOINT_MAGIC {
        return Err(RuleError::MalformedCheckpoint);
    }
    if reader.u32()? != CHECKPOINT_VERSION {
        return Err(RuleError::CheckpointVersion);
    }
    if reader.u32()? != 1 {
        return Err(RuleError::UnsupportedContract("checkpoint reset"));
    }
    if reader.u32()? != 1 {
        return Err(RuleError::WrongSpace);
    }
    if reader.array32()? != representation.encoder || reader.array32()? != representation.readout {
        return Err(RuleError::WrongRepresentation);
    }
    let config = RuleDigest(reader.array32()?);
    let state = RuleDigest(reader.array32()?);
    let expected_rule = RuleDigest(reader.array32()?);
    let mut dims = [0usize; 8];
    for dim in &mut dims {
        *dim = usize::try_from(reader.u64()?).map_err(|_| RuleError::Overflow)?;
    }
    let [height, width, identity, goals, channels, rows, hidden, kernels] = dims;
    // All declared tensor products are checked before any data-dependent allocation.
    let grid = mul(mul(height, width)?, add(add(identity, goals)?, channels)?)?;
    limits.elements(grid)?;
    let count = payload_count(rows, hidden, channels, kernels, limits)?;
    let length = checkpoint_length(count, limits)?;
    if length != bytes.len() {
        return Err(RuleError::MalformedCheckpoint);
    }
    if height == 0
        || width == 0
        || identity == 0
        || channels == 0
        || rows == 0
        || hidden == 0
        || rows != mul(if kernels == 0 { 3 } else { kernels }, channels)?
    {
        return Err(RuleError::Shape);
    }
    limits.bytes(mul(add(grid, count)?, 32)?)?;
    let suffix = bytes.len() - 32;
    if checkpoint_digest(&bytes[..suffix]).0 != bytes[suffix..] {
        return Err(RuleError::CheckpointIntegrity);
    }
    validate_base(field, limits)?;
    let n = &field.nca;
    if [height, width, identity, goals, channels, rows, hidden]
        != [
            n.height,
            n.width,
            n.n_identity_channels,
            n.n_goal_channels,
            n.n_state_channels,
            n.perception_w.nrows(),
            n.perception_w.ncols(),
        ]
    {
        return Err(RuleError::Shape);
    }
    if configuration_digest(field) != config {
        return Err(RuleError::StaleConfiguration);
    }
    if state_digest(n) != state {
        return Err(RuleError::StaleState);
    }
    // Validate every float before allocating either matrix, including the second
    // matrix and final scale, so malformed input never partially changes parent.
    for chunk in bytes[CHECKPOINT_HEADER_BYTES..suffix].chunks_exact(4) {
        let value = f32::from_bits(u32::from_le_bytes(
            chunk
                .try_into()
                .map_err(|_| RuleError::MalformedCheckpoint)?,
        ));
        if !value.is_finite() {
            return Err(RuleError::NonFinite);
        }
    }
    let p = Array2::from_shape_vec((rows, hidden), reader.floats(mul(rows, hidden)?)?)
        .map_err(|_| RuleError::Shape)?;
    let u = Array2::from_shape_vec((hidden, channels), reader.floats(mul(hidden, channels)?)?)
        .map_err(|_| RuleError::Shape)?;
    let k = Array3::from_shape_vec((kernels, 3, 3), reader.floats(mul(kernels, 9)?)?)
        .map_err(|_| RuleError::Shape)?;
    let scales = reader.floats(kernels)?;
    if rule_digest_parts(field, &p, &u, &k, &scales) != expected_rule {
        return Err(RuleError::CheckpointIntegrity);
    }
    field.nca.perception_w = p;
    field.nca.update_w = u;
    field.nca.percept_kernels = k;
    field.nca.percept_scales = scales;
    Ok(RestoreReceipt {
        restored_rule: expected_rule,
        state,
        structural_filters: kernels,
    })
}

fn check_reset(reset: ResetContract) -> Result<(), RuleError> {
    if reset != ResetContract::ContinueExactStateV1 {
        return Err(RuleError::UnsupportedContract("reset-to-soul"));
    }
    Ok(())
}
fn payload_count(
    rows: usize,
    hidden: usize,
    channels: usize,
    kernels: usize,
    limits: RuleLimits,
) -> Result<usize, RuleError> {
    let sizes = [
        mul(rows, hidden)?,
        mul(hidden, channels)?,
        mul(kernels, 9)?,
        kernels,
    ];
    let mut count = 0;
    for size in sizes {
        limits.elements(size)?;
        count = add(count, size)?;
    }
    Ok(count)
}
fn checkpoint_length(count: usize, limits: RuleLimits) -> Result<usize, RuleError> {
    let length = add(add(CHECKPOINT_HEADER_BYTES, mul(count, 4)?)?, 32)?;
    if length > limits.max_checkpoint_bytes {
        return Err(RuleError::AllocationBound);
    }
    limits.bytes(length)?;
    Ok(length)
}
fn checkpoint_digest(bytes: &[u8]) -> RuleDigest {
    let mut hash = Hash::new(b"checkpoint-v1");
    hash.bytes(bytes);
    hash.finish()
}
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], RuleError> {
        let end = add(self.position, n)?;
        let result = self
            .bytes
            .get(self.position..end)
            .ok_or(RuleError::MalformedCheckpoint)?;
        self.position = end;
        Ok(result)
    }
    fn u32(&mut self) -> Result<u32, RuleError> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| RuleError::MalformedCheckpoint)?,
        ))
    }
    fn u64(&mut self) -> Result<u64, RuleError> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| RuleError::MalformedCheckpoint)?,
        ))
    }
    fn array32(&mut self) -> Result<[u8; 32], RuleError> {
        self.take(32)?
            .try_into()
            .map_err(|_| RuleError::MalformedCheckpoint)
    }
    fn floats(&mut self, n: usize) -> Result<Vec<f32>, RuleError> {
        let bytes = self.take(mul(n, 4)?)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_bits(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use rand::{rngs::StdRng, SeedableRng};

    fn representation() -> RepresentationIdentity {
        RepresentationIdentity {
            space: StateSpace::FullSpatialField,
            encoder: [3; 32],
            readout: [7; 32],
        }
    }
    fn generator() -> GeneratorIdentity {
        GeneratorIdentity {
            kind: [11; 32],
            source: [13; 32],
            configuration: [17; 32],
        }
    }
    fn fixture() -> FieldCognition {
        let mut n = NCAReasoning::new(4, 3, 2, 0.5);
        n.perception_w = Array2::zeros((6, 2));
        n.perception_w[[0, 0]] = 1.0;
        n.perception_w[[1, 1]] = 1.0;
        n.update_w = Array2::zeros((2, 2));
        n.firing_rate = 1.0;
        n.gpu_disabled = true;
        for y in 0..n.height {
            for x in 0..n.width {
                n.grid[[y, x, 4]] = 0.25 + (y * n.width + x) as f32 * 0.01;
                n.grid[[y, x, 5]] = 0.5;
            }
        }
        FieldCognition::from_parts(n, 1, 0.0, Default::default())
    }
    fn candidate(field: &FieldCognition, changed: bool) -> FieldRuleCandidate {
        let limits = RuleLimits::default();
        let p = MatrixBits::from_array(
            MatrixSpace::PerceptionToHidden,
            &field.nca.perception_w,
            limits,
        )
        .unwrap();
        let mut update = field.nca.update_w.clone();
        if changed {
            update[[0, 0]] = 0.25;
            update[[1, 1]] = 0.5;
        }
        let u = MatrixBits::from_array(MatrixSpace::HiddenToState, &update, limits).unwrap();
        FieldRuleCandidate::prepare(field, representation(), p, u, generator(), limits).unwrap()
    }
    fn commit(field: &mut FieldCognition, c: FieldRuleCandidate, mode: ApplyMode) -> ApplyReceipt {
        let rolls = vec![0.0; field.nca.height * field.nca.width];
        let mut session =
            FieldRuleSession::new(field, representation(), RuleLimits::default()).unwrap();
        let checked = session
            .assess(
                c,
                ExplicitTrial {
                    trial_id: [19; 32],
                    fire_rolls: &rolls,
                },
            )
            .unwrap();
        session.apply(checked, mode).unwrap()
    }
    fn snapshot(field: &FieldCognition) -> (Vec<u8>, String) {
        (
            bincode::serde::encode_to_vec(field, bincode::config::standard()).unwrap(),
            format!("{:?}", field.nca),
        )
    }
    fn bits(values: impl Iterator<Item = f32>) -> Vec<u32> {
        values.map(f32::to_bits).collect()
    }
    fn next_forward(field: &mut FieldCognition) -> Vec<u32> {
        // All cells fire, so both runs use exactly the all-zero explicit plan's
        // decisions. This is the real caller-facing forward with equal entropy.
        let mut rng = StdRng::seed_from_u64(0x51ce);
        bits(
            field
                .forward(&Array1::from_vec(vec![0.5, 0.25]), &mut rng)
                .iter()
                .copied(),
        )
    }

    #[test]
    fn actual_field_forward_uses_exact_committed_operator() {
        let mut field = fixture();
        let c = candidate(&field, true);
        let expected_bits = c.update.bits.clone();
        let mut expected = field.clone();
        let (p, u) = decode_payload(&c).unwrap();
        expected.nca.perception_w = p;
        expected.nca.update_w = u;
        let mut unchanged = field.clone();
        let state_before = state_digest(&field.nca);
        let immutable_before = immutable_digest(&field.nca);
        let receipt = commit(&mut field, c, ApplyMode::Apply);
        assert_eq!(receipt.decision, RuleDecision::Committed);
        assert_ne!(receipt.before, receipt.after);
        assert_eq!(bits(field.nca.update_w.iter().copied()), expected_bits);
        assert_eq!(
            state_digest(&field.nca),
            state_before,
            "assessment must not advance parent"
        );
        assert_eq!(immutable_digest(&field.nca), immutable_before);
        let expected_output = next_forward(&mut expected);
        assert_ne!(
            next_forward(&mut unchanged),
            expected_output,
            "fixture must visibly distinguish apply"
        );
        assert_eq!(
            next_forward(&mut field),
            expected_output,
            "next real forward must execute tested weights"
        );
    }

    #[test]
    fn disabled_metadata_only_and_wrong_nca_mutants_fail_actual_forward_claim() {
        let field = fixture();
        let c = candidate(&field, true);
        let mut expected = field.clone();
        let (p, u) = decode_payload(&c).unwrap();
        expected.nca.perception_w = p.clone();
        expected.nca.update_w = u.clone();
        let expected_output = next_forward(&mut expected);

        let mut disabled = field.clone();
        let receipt = commit(&mut disabled, c.clone(), ApplyMode::Disabled);
        assert_eq!(receipt.decision, RuleDecision::Disabled);
        assert_eq!(receipt.before, receipt.after);
        assert_eq!(snapshot(&disabled), snapshot(&field));
        assert_ne!(
            next_forward(&mut disabled),
            expected_output,
            "disabled assignment falsifier"
        );

        let mut metadata_only = field.clone();
        let metadata_map = std::collections::BTreeMap::from([("candidate", candidate_digest(&c))]);
        assert_eq!(metadata_map["candidate"], candidate_digest(&c));
        assert_ne!(
            next_forward(&mut metadata_only),
            expected_output,
            "metadata map is not field application"
        );

        let mut wrong_nca = field.clone();
        let mut separate_nca_reasoning = field.nca.clone();
        separate_nca_reasoning.perception_w = p;
        separate_nca_reasoning.update_w = u;
        assert_ne!(
            bits(separate_nca_reasoning.update_w.iter().copied()),
            bits(wrong_nca.nca.update_w.iter().copied())
        );
        assert_ne!(
            next_forward(&mut wrong_nca),
            expected_output,
            "a different NCA cannot change field_heart"
        );
    }

    #[test]
    fn retained_ndarray_backing_is_not_cloned_under_tight_trial_budget() {
        use ndarray::s;
        let mut retained = fixture();
        retained.nca.init_percept_kernels();
        let tight = RuleLimits {
            max_tensor_elements: 128,
            max_working_bytes: 8192,
            max_checkpoint_bytes: 4096,
        };
        // Each logical view fits the budget; each owned backing independently
        // exceeds the entire budget. slice_move keeps OwnedRepr's allocation.
        let grid_backing = 1024 * 3 * 6;
        retained.nca.grid =
            Array3::from_shape_fn((1024, 3, 6), |(y, x, c)| retained.nca.grid[[y % 4, x, c]])
                .slice_move(s![..4, .., ..]);
        let perception_backing = 4096 * 2;
        retained.nca.perception_w =
            Array2::from_shape_fn((4096, 2), |(r, c)| retained.nca.perception_w[[r % 6, c]])
                .slice_move(s![..6, ..]);
        let update_backing = 4096 * 2;
        retained.nca.update_w =
            Array2::from_shape_fn((4096, 2), |(r, c)| retained.nca.update_w[[r % 2, c]])
                .slice_move(s![..2, ..]);
        let kernel_backing = 1024 * 3 * 3;
        retained.nca.percept_kernels = Array3::from_shape_fn((1024, 3, 3), |(k, y, x)| {
            retained.nca.percept_kernels[[k % 3, y, x]]
        })
        .slice_move(s![..3, .., ..]);
        for backing in [
            grid_backing,
            perception_backing,
            update_backing,
            kernel_backing,
        ] {
            assert!(backing * 4 > tight.max_working_bytes);
        }
        let p = MatrixBits::from_array(
            MatrixSpace::PerceptionToHidden,
            &retained.nca.perception_w,
            tight,
        )
        .unwrap();
        let u = MatrixBits::from_array(MatrixSpace::HiddenToState, &retained.nca.update_w, tight)
            .unwrap();
        let c = FieldRuleCandidate::prepare(&retained, representation(), p, u, generator(), tight)
            .unwrap();
        let before = parent_binding(&retained, representation(), tight).unwrap();
        let (p, u) = decode_payload(&c).unwrap();
        let compact_nca = logical_trial_copy(&retained.nca, p, u).unwrap();
        let mut compact = FieldCognition::from_parts(
            compact_nca, retained.settle_steps, retained.input_gain, Default::default());
        let compact_candidate = candidate(&compact, false);
        let compact_receipt = commit(&mut compact, compact_candidate, ApplyMode::Apply);
        let mut session = FieldRuleSession::new(&mut retained, representation(), tight).unwrap();
        let checked = session
            .assess(
                c,
                ExplicitTrial {
                    trial_id: [19; 32],
                    fire_rolls: &[0.0; 12],
                },
            )
            .unwrap();
        assert_eq!(checked.receipt(), &compact_receipt.trial);
        assert_eq!(
            session.apply(checked, ApplyMode::Apply).unwrap().decision,
            RuleDecision::Unchanged
        );
        assert_eq!(
            parent_binding(&retained, representation(), tight).unwrap(),
            before
        );
        // Move out the independently produced trial, never clone the source.
        for (actual, expected) in [
            (
                compact.nca.grid.into_raw_vec_and_offset().0.len(),
                4 * 3 * 6,
            ),
            (
                compact.nca.perception_w.into_raw_vec_and_offset().0.len(),
                6 * 2,
            ),
            (
                compact.nca.update_w.into_raw_vec_and_offset().0.len(),
                2 * 2,
            ),
            (
                compact
                    .nca
                    .percept_kernels
                    .into_raw_vec_and_offset()
                    .0
                    .len(),
                3 * 3 * 3,
            ),
        ] {
            assert_eq!(
                actual, expected,
                "trial retains only logical row-major storage"
            );
        }
        // Prove this fixture actually retained large backing, using moves only.
        assert_eq!(
            retained.nca.grid.into_raw_vec_and_offset().0.len(),
            grid_backing
        );
        assert_eq!(
            retained.nca.perception_w.into_raw_vec_and_offset().0.len(),
            perception_backing
        );
        assert_eq!(
            retained.nca.update_w.into_raw_vec_and_offset().0.len(),
            update_backing
        );
        assert_eq!(
            retained
                .nca
                .percept_kernels
                .into_raw_vec_and_offset()
                .0
                .len(),
            kernel_backing
        );
    }

    #[test]
    fn cpu_dispatch_pin_is_required_and_bound_before_apply() {
        let mut field = fixture();
        let pinned_config = configuration_digest(&field);
        field.nca.gpu_disabled = false;
        assert_ne!(configuration_digest(&field), pinned_config);
        assert_eq!(
            parent_binding(&field, representation(), RuleLimits::default()).unwrap_err(),
            RuleError::UnsupportedContract("CPU dispatch must be pinned")
        );
        field.nca.gpu_disabled = true;
        let c = candidate(&field, true);
        let mut session =
            FieldRuleSession::new(&mut field, representation(), RuleLimits::default()).unwrap();
        let checked = session
            .assess(
                c,
                ExplicitTrial {
                    trial_id: [0; 32],
                    fire_rolls: &[0.0; 12],
                },
            )
            .unwrap();
        session.field.nca.gpu_disabled = false;
        let before = snapshot(session.field);
        assert_eq!(
            session.apply(checked, ApplyMode::Apply).unwrap_err(),
            RuleError::UnsupportedContract("CPU dispatch must be pinned")
        );
        assert_eq!(snapshot(session.field), before);
    }

    #[test]
    fn no_op_preserves_bytes_metadata_and_next_forward() {
        let mut field = fixture();
        let mut expected = field.clone();
        let before = snapshot(&field);
        let c = candidate(&field, false);
        let receipt = commit(&mut field, c, ApplyMode::Apply);
        assert_eq!(receipt.decision, RuleDecision::Unchanged);
        assert_eq!(receipt.before, receipt.after);
        assert_eq!(snapshot(&field), before);
        assert_eq!(next_forward(&mut field), next_forward(&mut expected));
    }

    #[test]
    fn stale_rule_state_config_and_representation_reject_atomically() {
        for variant in 0..4 {
            let mut field = fixture();
            let c = candidate(&field, true);
            let mut r = representation();
            let expected_error = match variant {
                0 => {
                    field.nca.update_w[[0, 0]] = 0.125;
                    RuleError::StaleRule
                }
                1 => {
                    field.nca.grid[[0, 0, 4]] += 0.1;
                    RuleError::StaleState
                }
                2 => {
                    field.input_gain = 0.25;
                    RuleError::StaleConfiguration
                }
                _ => {
                    r.encoder[0] ^= 1;
                    RuleError::WrongRepresentation
                }
            };
            let before = snapshot(&field);
            let session = FieldRuleSession::new(&mut field, r, RuleLimits::default()).unwrap();
            assert_eq!(
                session
                    .assess(
                        c,
                        ExplicitTrial {
                            trial_id: [0; 32],
                            fire_rolls: &[0.0; 12]
                        }
                    )
                    .unwrap_err(),
                expected_error
            );
            assert_eq!(snapshot(&field), before);
        }
    }

    #[test]
    fn stale_checked_capability_and_tampered_payload_reject_before_assignment() {
        let mut field = fixture();
        let c = candidate(&field, true);
        let mut session =
            FieldRuleSession::new(&mut field, representation(), RuleLimits::default()).unwrap();
        let trial = ExplicitTrial {
            trial_id: [0; 32],
            fire_rolls: &[0.0; 12],
        };
        let first = session.assess(c.clone(), trial).unwrap();
        let stale = session.assess(c, trial).unwrap();
        session.apply(first, ApplyMode::Apply).unwrap();
        let before = snapshot(session.field);
        assert_eq!(
            session.apply(stale, ApplyMode::Apply).unwrap_err(),
            RuleError::StaleRule
        );
        assert_eq!(snapshot(session.field), before);

        let c = candidate(session.field, false);
        let mut tampered = session.assess(c, trial).unwrap();
        // External callers cannot do this: private field access models an
        // internal regression that changes the payload after assessment.
        tampered.candidate.update.bits[0] = 0.75f32.to_bits();
        assert_eq!(
            session.apply(tampered, ApplyMode::Apply).unwrap_err(),
            RuleError::CandidateChanged
        );
        assert_eq!(snapshot(session.field), before);
    }

    #[test]
    fn equal_length_wrong_spaces_and_partial_shapes_reject() {
        let field = fixture();
        let limits = RuleLimits::default();
        let p = MatrixBits::from_array(MatrixSpace::HiddenToState, &field.nca.perception_w, limits)
            .unwrap();
        let u = MatrixBits::from_array(MatrixSpace::HiddenToState, &field.nca.update_w, limits)
            .unwrap();
        assert_eq!(
            FieldRuleCandidate::prepare(&field, representation(), p, u, generator(), limits)
                .unwrap_err(),
            RuleError::WrongSpace
        );
        for space in [
            StateSpace::CentralReadout,
            StateSpace::PooledCompatibility,
            StateSpace::MemoryEmbedding,
        ] {
            let mut r = representation();
            r.space = space;
            assert_eq!(
                parent_binding(&field, r, limits).unwrap_err(),
                RuleError::WrongSpace
            );
        }
        assert_eq!(
            MatrixBits::new(MatrixSpace::HiddenToState, 2, 2, vec![0; 3], limits).unwrap_err(),
            RuleError::Shape
        );
        assert_eq!(
            MatrixBits::new(
                MatrixSpace::HiddenToState,
                2,
                2,
                vec![0, 0, 0, f32::NAN.to_bits()],
                limits
            )
            .unwrap_err(),
            RuleError::NonFinite
        );
    }

    #[test]
    fn finite_inputs_with_invalid_trial_never_mutate_parent() {
        let mut field = fixture();
        let before = snapshot(&field);
        let mut c = candidate(&field, true);
        c.perception.bits[0] = f32::MAX.to_bits();
        c.update.bits[0] = f32::MAX.to_bits();
        let session =
            FieldRuleSession::new(&mut field, representation(), RuleLimits::default()).unwrap();
        assert_eq!(
            session
                .assess(
                    c,
                    ExplicitTrial {
                        trial_id: [0; 32],
                        fire_rolls: &[0.0; 12]
                    }
                )
                .unwrap_err(),
            RuleError::InvalidTransition
        );
        assert_eq!(snapshot(&field), before);
    }

    #[test]
    fn identity_and_goal_state_are_bound_to_actual_field() {
        let mut field = fixture();
        let c = candidate(&field, true);
        field.nca.grid[[0, 0, 0]] = 0.125;
        let before = snapshot(&field);
        let session =
            FieldRuleSession::new(&mut field, representation(), RuleLimits::default()).unwrap();
        assert_eq!(
            session
                .assess(
                    c,
                    ExplicitTrial {
                        trial_id: [0; 32],
                        fire_rolls: &[0.0; 12]
                    }
                )
                .unwrap_err(),
            RuleError::StaleState
        );
        assert_eq!(snapshot(&field), before);
    }

    #[test]
    fn goal_channels_are_preserved_without_claiming_goal_conditioning() {
        let mut field = fixture();
        let original = field.nca.clone();
        field.nca = NCAReasoning::new_with_goals(4, 3, 2, 2, 0.5);
        field.nca.perception_w = original.perception_w;
        field.nca.update_w = original.update_w;
        field.nca.firing_rate = 1.0;
        field.nca.gpu_disabled = true;
        for y in 0..4 {
            for x in 0..3 {
                field.nca.grid[[y, x, 4]] = 0.125;
                field.nca.grid[[y, x, 5]] = -0.25;
                field.nca.grid[[y, x, 6]] = 0.5;
                field.nca.grid[[y, x, 7]] = 0.25;
            }
        }
        let before = immutable_digest(&field.nca);
        let c = candidate(&field, true);
        let receipt = commit(&mut field, c, ApplyMode::Apply);
        assert_eq!(receipt.decision, RuleDecision::Committed);
        assert_eq!(immutable_digest(&field.nca), before);
        field
            .nca
            .step_with_fire_rolls_deterministic(&[0.0; 12])
            .unwrap();
        assert_eq!(immutable_digest(&field.nca), before);
        let stale = candidate(&field, false);
        field.nca.grid[[0, 0, 4]] += 0.125;
        let session =
            FieldRuleSession::new(&mut field, representation(), RuleLimits::default()).unwrap();
        assert_eq!(
            session
                .assess(
                    stale,
                    ExplicitTrial {
                        trial_id: [0; 32],
                        fire_rolls: &[0.0; 12]
                    }
                )
                .unwrap_err(),
            RuleError::StaleState
        );
    }

    #[test]
    fn signed_zero_is_preserved_and_part_of_operator_identity() {
        let mut field = fixture();
        let mut c = candidate(&field, false);
        c.update.bits[1] = (-0.0f32).to_bits();
        let receipt = commit(&mut field, c, ApplyMode::Apply);
        assert_eq!(receipt.decision, RuleDecision::Committed);
        assert_eq!(field.nca.update_w[[0, 1]].to_bits(), (-0.0f32).to_bits());
        let bytes = encode_rule_checkpoint(
            &field,
            representation(),
            ResetContract::ContinueExactStateV1,
            RuleLimits::default(),
        )
        .unwrap();
        let mut restored = field.clone();
        restored.nca.update_w[[0, 1]] = 0.0;
        restore_rule_checkpoint(
            &mut restored,
            representation(),
            ResetContract::ContinueExactStateV1,
            &bytes,
            RuleLimits::default(),
        )
        .unwrap();
        assert_eq!(restored.nca.update_w[[0, 1]].to_bits(), (-0.0f32).to_bits());
    }

    fn structural_fixture() -> FieldCognition {
        let mut field = fixture();
        field.nca.init_percept_kernels();
        field.nca.grow_percept_filter(
            [[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]],
            0.375,
            &Array2::from_shape_vec((2, 2), vec![0.5, -0.125, 0.25, 0.5]).unwrap(),
        );
        field.nca.update_w[[0, 0]] = 0.25;
        field.nca.update_w[[1, 1]] = 0.5;
        field
    }

    #[test]
    fn nonzero_structural_filters_scales_and_next_forward_survive_checkpoint() {
        let mut original = structural_fixture();
        let limits = RuleLimits::default();
        let bytes = encode_rule_checkpoint(
            &original,
            representation(),
            ResetContract::ContinueExactStateV1,
            limits,
        )
        .unwrap();
        // Simulate skipped legacy fields; the saved weight rows still contain the
        // grown filter. The supplement restores actual taps, never zero padding.
        let mut restored = original.clone();
        restored.nca.percept_kernels = Array3::zeros((0, 3, 3));
        restored.nca.percept_scales.clear();
        restored.nca.update_w.fill(0.0);
        let receipt = restore_rule_checkpoint(
            &mut restored,
            representation(),
            ResetContract::ContinueExactStateV1,
            &bytes,
            limits,
        )
        .unwrap();
        assert_eq!(receipt.structural_filters, 4);
        assert_eq!(
            bits(restored.nca.percept_kernels.iter().copied()),
            bits(original.nca.percept_kernels.iter().copied())
        );
        assert_eq!(
            bits(restored.nca.percept_scales.iter().copied()),
            bits(original.nca.percept_scales.iter().copied())
        );
        assert_eq!(
            parent_binding(&restored, representation(), limits).unwrap(),
            parent_binding(&original, representation(), limits).unwrap()
        );
        let mut zero_filter = original.clone();
        for y in 0..3 {
            for x in 0..3 {
                zero_filter.nca.percept_kernels[[3, y, x]] = 0.0;
            }
        }
        let expected = next_forward(&mut original);
        assert_ne!(
            next_forward(&mut zero_filter),
            expected,
            "nonzero structural fixture must carry function"
        );
        assert_eq!(next_forward(&mut restored), expected);
    }

    fn resign(bytes: &mut [u8]) {
        let suffix = bytes.len() - 32;
        let hash = checkpoint_digest(&bytes[..suffix]);
        bytes[suffix..].copy_from_slice(&hash.0);
    }

    #[test]
    fn malformed_second_matrix_final_scale_and_truncation_are_atomic() {
        let mut field = structural_fixture();
        let original = encode_rule_checkpoint(
            &field,
            representation(),
            ResetContract::ContinueExactStateV1,
            RuleLimits::default(),
        )
        .unwrap();
        let second_matrix_offset = CHECKPOINT_HEADER_BYTES + field.nca.perception_w.len() * 4;
        let last_scale_offset = original.len() - 32 - 4;
        for offset in [second_matrix_offset, last_scale_offset] {
            let mut bytes = original.clone();
            bytes[offset..offset + 4].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
            resign(&mut bytes);
            let before = snapshot(&field);
            assert_eq!(
                restore_rule_checkpoint(
                    &mut field,
                    representation(),
                    ResetContract::ContinueExactStateV1,
                    &bytes,
                    RuleLimits::default()
                )
                .unwrap_err(),
                RuleError::NonFinite
            );
            assert_eq!(snapshot(&field), before);
        }
        let before = snapshot(&field);
        assert_eq!(
            restore_rule_checkpoint(
                &mut field,
                representation(),
                ResetContract::ContinueExactStateV1,
                &original[..original.len() - 1],
                RuleLimits::default()
            )
            .unwrap_err(),
            RuleError::MalformedCheckpoint
        );
        assert_eq!(snapshot(&field), before);
    }

    #[test]
    fn huge_declared_shapes_and_tiny_resource_budgets_reject_before_allocation() {
        let mut field = fixture();
        let limits = RuleLimits::default();
        let mut bytes = encode_rule_checkpoint(
            &field,
            representation(),
            ResetContract::ContinueExactStateV1,
            limits,
        )
        .unwrap();
        let dimensions_offset = CHECKPOINT_HEADER_BYTES - 64;
        bytes[dimensions_offset..dimensions_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        let before = snapshot(&field);
        let error = restore_rule_checkpoint(
            &mut field,
            representation(),
            ResetContract::ContinueExactStateV1,
            &bytes,
            limits,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            RuleError::Overflow | RuleError::AllocationBound
        ));
        assert_eq!(snapshot(&field), before);
        let tight = RuleLimits {
            max_working_bytes: 1,
            ..limits
        };
        assert_eq!(
            parent_binding(&field, representation(), tight).unwrap_err(),
            RuleError::AllocationBound
        );
        assert_eq!(
            MatrixBits::new(
                MatrixSpace::PerceptionToHidden,
                usize::MAX,
                2,
                vec![],
                limits
            )
            .unwrap_err(),
            RuleError::Overflow
        );
        let tight_file = RuleLimits {
            max_checkpoint_bytes: 1,
            ..limits
        };
        assert_eq!(
            encode_rule_checkpoint(
                &field,
                representation(),
                ResetContract::ContinueExactStateV1,
                tight_file
            )
            .unwrap_err(),
            RuleError::AllocationBound
        );
    }

    #[test]
    fn checkpoint_rejects_incompatible_reset_compose_mask_state_and_representation() {
        let field = fixture();
        let limits = RuleLimits::default();
        let bytes = encode_rule_checkpoint(
            &field,
            representation(),
            ResetContract::ContinueExactStateV1,
            limits,
        )
        .unwrap();
        for variant in 0..5 {
            let mut target = field.clone();
            let mut r = representation();
            let reset = if variant == 0 {
                ResetContract::ResetToSoulV1
            } else {
                ResetContract::ContinueExactStateV1
            };
            match variant {
                1 => target.nca.compose_gain = 1.0,
                2 => target.nca.frozen_fire_rolls = Some(vec![0.0; 12]),
                3 => target.nca.grid[[0, 0, 4]] += 0.1,
                4 => r.readout[0] ^= 1,
                _ => (),
            }
            let before = snapshot(&target);
            assert!(restore_rule_checkpoint(&mut target, r, reset, &bytes, limits).is_err());
            assert_eq!(snapshot(&target), before);
        }
        let mut composed = field.clone();
        composed.nca.unfold_compose_from_soul(&[1; 32], 2);
        composed.nca.compose_gain = 0.0; // Even inactive skipped structure must not silently disappear.
        assert_eq!(
            encode_rule_checkpoint(
                &composed,
                representation(),
                ResetContract::ContinueExactStateV1,
                limits
            )
            .unwrap_err(),
            RuleError::UnsupportedContract("compose")
        );
    }

    #[test]
    fn malformed_parent_arrays_and_nonfinite_weights_are_rejected_without_mutation() {
        for variant in 0..4 {
            let mut field = fixture();
            match variant {
                0 => field.nca.n_identity_channels = 0,
                1 => field.nca.height = usize::MAX,
                2 => field.nca.update_w[[0, 0]] = f32::NAN,
                _ => field.nca.percept_scales.push(1.0),
            }
            let before = snapshot(&field);
            assert!(parent_binding(&field, representation(), RuleLimits::default()).is_err());
            assert_eq!(snapshot(&field), before);
        }
    }
}
