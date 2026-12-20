//! Current live-rule provenance, independent of the legacy identity tuple.
//!
//! This is a rule/configuration observation, NOT a behavioral-retention test,
//! original-material authentication, or a complete history of public writes.
//! The domain covers the CPU NCA operator, its stored layout/stabilizer/settle
//! settings and the effective runtime selectors below. It excludes grid values,
//! adaptive gate logits, counters, RNG state, per-call percepts/microcycles/text
//! gain, downstream decoder/readout, and acquired skills. Those exclusions must
//! not be inferred to match merely because this binding matches.
//!
//! No grid is cloned or hashed. Existing rule tensors are streamed in logical
//! row-major order with exact f32 bits; signed zero remains distinct. There is
//! no new tensor-size policy: work is proportional to the already-owned rule
//! (including a frozen firing plan), with checked shape arithmetic. This domain
//! deliberately does not reuse the restricted engineering `parent_binding`.

use crate::field_cognition::FieldCognition;
use ndarray::{Array2, Array3};
use sha2::{Digest, Sha256};
use std::sync::Arc;

// In-place rewind retains an already-live marker. It cannot import authority.
#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_replay;

pub const LIVE_RULE_SCOPE: &str = "polaris.live-field-rule.cpu-config.v1";

/// A report value; it is never accepted as a mutation capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeFieldRuleBinding([u8; 32]);

impl RuntimeFieldRuleBinding {
    pub fn digest_hex(&self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

/// Names the actual owner-scoped producer, not the truth of an identity claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldTransitionKind {
    NativeForward,
    NativeWarmup,
    NativeGated,
    MagnitudeRepair,
    RuleProposal,
    EngineeringApply,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionEvidence {
    /// Even a gated producer establishes only current rule provenance here.
    NotAssessed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldProvenanceStatus {
    Missing,
    Unbound,
    Unsupported(&'static str),
    Invalid(&'static str),
    UntrackedChange(&'static str),
    Current,
}

/// Bounded latest changed transition, preserving the immutable local origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldTransitionRecord {
    pub kind: FieldTransitionKind,
    pub before: RuntimeFieldRuleBinding,
    pub after: RuntimeFieldRuleBinding,
    pub retention: RetentionEvidence,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldProvenanceObservation {
    pub scope: &'static str,
    pub status: FieldProvenanceStatus,
    pub origin: Option<RuntimeFieldRuleBinding>,
    pub expected: Option<RuntimeFieldRuleBinding>,
    pub observed: Option<RuntimeFieldRuleBinding>,
    pub latest_transition: Option<FieldTransitionRecord>,
    pub retention: RetentionEvidence,
}

impl FieldProvenanceObservation {
    pub fn is_current(&self) -> bool {
        self.status == FieldProvenanceStatus::Current
    }

    pub fn veto_reason(&self) -> Option<&'static str> {
        match self.status {
            FieldProvenanceStatus::Current => None,
            FieldProvenanceStatus::Missing => Some("identity-field-missing"),
            FieldProvenanceStatus::Unbound => Some("identity-field-unbound"),
            FieldProvenanceStatus::Unsupported(_) => Some("identity-field-unsupported"),
            FieldProvenanceStatus::Invalid(_) => Some("identity-field-invalid"),
            FieldProvenanceStatus::UntrackedChange(_) => Some("identity-field-untracked"),
        }
    }
}

/// Runtime-only owner state. `Organism` must use serde(skip), including for
/// positional checkpoints. Restore and Clone cannot create authority.
#[derive(Debug, Default)]
pub(crate) struct LiveFieldProvenance {
    pending_first_birth: bool,
    owner: Option<Arc<()>>,
    origin: Option<RuntimeFieldRuleBinding>,
    expected: Option<RuntimeFieldRuleBinding>,
    latest: Option<FieldTransitionRecord>,
    fault: Option<FieldProvenanceStatus>,
    sequence: u64,
    in_flight: Option<u64>,
}

impl Clone for LiveFieldProvenance {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Private fields, no Clone/serde/public constructor and no caller-supplied
/// hashes or pass flag. Minted and consumed around the real owner mutation.
pub(crate) struct TransitionStart {
    owner: Option<Arc<()>>,
    sequence: u64,
    before: Option<RuntimeFieldRuleBinding>,
    kind: FieldTransitionKind,
}

impl LiveFieldProvenance {
    /// Used only by Organism::new. This is permission for one genuine factory
    /// birth, not permission to adopt an existing field during a reader call.
    pub(crate) fn fresh_pending() -> Self {
        Self { pending_first_birth: true, ..Self::default() }
    }


    /// Called only at the owner factory's actual first field creation. The
    /// pending opportunity is consumed even when observation is unsupported.
    pub(crate) fn record_genuine_birth(&mut self, field: &FieldCognition) {
        let pending = std::mem::take(&mut self.pending_first_birth);
        if !pending || self.origin.is_some() || self.fault.is_some() {
            return;
        }
        match observe_rule(field) {
            Ok(binding) => {
                self.owner = Some(Arc::new(()));
                self.origin = Some(binding);
                self.expected = Some(binding);
            }
            Err(status) => self.latch(status),
        }
    }

    /// The same reader is used by admission and audit. Reading never advances
    /// expected/origin. An observed gap remains latched after a later writer.
    pub(crate) fn observe(
        &mut self,
        field: Option<&FieldCognition>,
    ) -> FieldProvenanceObservation {
        if self.in_flight.is_some() {
            self.latch(FieldProvenanceStatus::UntrackedChange("unfinished owner transition"));
        }
        let (status, observed) = match field {
            None => {
                if self.origin.is_some() {
                    self.latch(FieldProvenanceStatus::UntrackedChange("live field removed"));
                }
                (FieldProvenanceStatus::Missing, None)
            }
            Some(field) => {
                // Merely encountering a pre-existing field consumes the birth
                // opportunity; removing it later cannot make it a fresh birth.
                self.pending_first_birth = false;
                match observe_rule(field) {
                    Err(status) => {
                        self.latch(status);
                        (self.fault.unwrap_or(status), None)
                    }
                    Ok(binding) => {
                        if let Some(expected) = self.expected {
                            if binding != expected {
                                self.latch(FieldProvenanceStatus::UntrackedChange("current rule differs from expected descendant"));
                            }
                        }
                        let status = self.fault.unwrap_or_else(|| {
                            if self.origin.is_some() && self.expected == Some(binding) && self.owner.is_some() {
                                FieldProvenanceStatus::Current
                            } else {
                                FieldProvenanceStatus::Unbound
                            }
                        });
                        (status, Some(binding))
                    }
                }
            }
        };
        FieldProvenanceObservation {
            scope: LIVE_RULE_SCOPE,
            status,
            origin: self.origin,
            expected: self.expected,
            observed,
            latest_transition: self.latest,
            retention: RetentionEvidence::NotAssessed,
        }
    }

    pub(crate) fn begin_transition(
        &mut self,
        field: &FieldCognition,
        kind: FieldTransitionKind,
    ) -> TransitionStart {
        let observation = self.observe(Some(field));
        let next = self.sequence.checked_add(1);
        if next.is_none() {
            self.latch(FieldProvenanceStatus::Invalid("transition sequence overflow"));
        }
        self.sequence = next.unwrap_or(self.sequence);
        let valid = observation.is_current() && self.fault.is_none();
        if valid {
            self.in_flight = Some(self.sequence);
        }
        TransitionStart {
            owner: if valid { self.owner.clone() } else { None },
            sequence: self.sequence,
            before: if valid { observation.observed } else { None },
            kind,
        }
    }

    pub(crate) fn finish_transition(&mut self, start: TransitionStart, field: &FieldCognition) {
        let same_owner = match (&self.owner, &start.owner) {
            (Some(owner), Some(start_owner)) => Arc::ptr_eq(owner, start_owner),
            _ => false,
        };
        if !same_owner || self.in_flight != Some(start.sequence) || start.before != self.expected {
            if self.origin.is_some() {
                self.latch(FieldProvenanceStatus::UntrackedChange("invalid or stale owner transition"));
            }
            return;
        }
        self.in_flight = None;
        if self.fault.is_some() {
            return;
        }
        match observe_rule(field) {
            Err(status) => self.latch(status),
            Ok(after) => {
                if let Some(before) = start.before {
                    // Rejected candidates and exact no-ops leave all provenance
                    // bindings and the latest changed record untouched.
                    if before != after {
                        self.expected = Some(after);
                        self.latest = Some(FieldTransitionRecord {
                            kind: start.kind, before, after,
                            retention: RetentionEvidence::NotAssessed,
                        });
                    }
                }
            }
        }
    }

    pub(crate) fn invalidate(&mut self, reason: &'static str) {
        self.pending_first_birth = false;
        // A restored/default owner has no authenticated prior rule to lose.
        // Preserve that distinction from a gap in an already-bound owner.
        let status = if self.origin.is_some() {
            FieldProvenanceStatus::UntrackedChange(reason)
        } else {
            FieldProvenanceStatus::Unbound
        };
        self.latch(status);
    }

    fn latch(&mut self, status: FieldProvenanceStatus) {
        self.pending_first_birth = false;
        if self.fault.is_none() {
            self.fault = Some(status);
        }
    }
}

type ObservationResult<T> = Result<T, FieldProvenanceStatus>;

fn observe_rule(field: &FieldCognition) -> ObservationResult<RuntimeFieldRuleBinding> {
    let n = &field.nca;
    n.validate_cpu_layout().map_err(|_| FieldProvenanceStatus::Invalid("NCA rule/layout mismatch"))?;
    if n.percept_kernels.shape()[1..] != [3, 3] {
        return Err(FieldProvenanceStatus::Invalid("perception kernel shape"));
    }
    let cells = n.height.checked_mul(n.width)
        .ok_or(FieldProvenanceStatus::Invalid("field shape overflow"))?;
    // The ordinary CPU-only and mega-kernel builds do not dispatch step_gpu,
    // regardless of the stored sticky fallback flag. In a CUDA-dispatch build,
    // a request is not evidence of which backend successfully executed.
    #[cfg(feature = "cuda-kernels")]
    if !n.gpu_disabled
        && crate::nca_reasoning::cuda_nca_dim_check(n.n_state_channels, n.update_w.nrows()).is_ok()
    {
        return Err(FieldProvenanceStatus::Unsupported("active CUDA dispatch is outside CPU rule scope"));
    }

    let mut hash = RuleHasher::new();
    for value in [n.height, n.width, n.n_identity_channels, n.n_goal_channels, n.n_state_channels] {
        hash.usize(value)?;
    }
    for value in n.grid.shape() { hash.usize(*value)?; }
    hash.matrix(&n.perception_w)?;
    hash.matrix(&n.update_w)?;
    hash.kernels(&n.percept_kernels)?;
    hash.floats(n.percept_scales.iter().copied(), n.percept_scales.len())?;
    hash.flag(n.compose.is_some());
    if let Some(compose) = &n.compose {
        let rows = n.perception_w.nrows();
        if compose.wa.shape() != [rows, compose.rank]
            || compose.wb.shape() != [rows, compose.rank]
            || compose.wout.shape() != [compose.rank, n.n_state_channels]
        {
            return Err(FieldProvenanceStatus::Invalid("compose layout"));
        }
        hash.usize(compose.rank)?;
        hash.matrix(&compose.wa)?;
        hash.matrix(&compose.wb)?;
        hash.matrix(&compose.wout)?;
    }
    hash.flag(n.frozen_fire_rolls.is_some());
    if let Some(rolls) = &n.frozen_fire_rolls {
        if rolls.len() != cells || rolls.iter().any(|v| !v.is_finite() || !(0.0..1.0).contains(v)) {
            return Err(FieldProvenanceStatus::Invalid("frozen firing plan"));
        }
        hash.floats(rolls.iter().copied(), rolls.len())?;
    }
    for value in [n.firing_rate, n.leak_rate, n.norm_target, n.anchor_beta, n.soul_seed, n.compose_gain, field.input_gain] {
        hash.float(value)?;
    }
    for value in [n.tanh_bound, n.gate_enabled, n.standardize, n.standardize_meanonly, n.gpu_disabled] {
        hash.flag(value);
    }
    hash.usize(field.settle_steps)?;
    hash.flag(cfg!(feature = "cuda-kernels"));
    // The former `mega_kernel` flag: that feature is gone and was never on, and the constant stays in the hash so
    // provenance digests recorded before CREF1 still match.
    hash.flag(false);
    hash.bytes(crate::nca_reasoning::CPU_STABILIZER_CONTRACT.as_bytes())?;

    // Match the actual uncached selectors (NCA accepts uppercase YES; field
    // forward does not). Do not substitute a single permissive flag parser.
    let minimum = env_usize("POLARIS_NCA_PAR_MIN_CELLS").unwrap_or(512);
    hash.flag(nca_flag("POLARIS_NCA_PARALLEL") && cells >= minimum);
    // run_until_convergence chooses its snapshots independently of the final
    // FieldCognition read. In particular PAR_READ=YES affects only this NCA
    // branch when PARALLEL is off, so both effective selectors must be bound.
    hash.flag(nca_flag("POLARIS_NCA_PAR_READ")
        || (nca_flag("POLARIS_NCA_PARALLEL") && cells >= minimum));
    hash.flag(field_flag("POLARIS_NCA_PAR_READ")
        || (field_flag("POLARIS_NCA_PARALLEL") && cells >= minimum));
    hash.flag(n.standardize_meanonly
        || std::env::var("POLARIS_FIELD_MEANONLY").ok().as_deref() == Some("1"));
    hash.usize(env_usize("POLARIS_FIELD_SETTLE_STEPS")
        .map(|v| v.clamp(1, 256)).unwrap_or(field.settle_steps))?;
    hash.float(env_f32("POLARIS_FIELD_INPUT_GAIN")
        .map(|v| field.input_gain.max(v.clamp(0.0, 1.0))).unwrap_or(field.input_gain))?;
    hash.flag(field_flag("POLARIS_FIELD_FOLD_PERCEPT"));
    hash.flag(field_flag("POLARIS_FIELD_DEAD_GUARD"));
    let minimum_seed = env_f32("POLARIS_FIELD_MIN_SEED_RMS").map(|v| v.clamp(0.0, 1.0));
    hash.flag(minimum_seed.is_some());
    if let Some(value) = minimum_seed { hash.float(value)?; }
    // This existing accessor returns actual cached OnceLock values and the
    // live explicit-on selector. Re-reading the raw environment is incorrect.
    for value in field.action_forward_model_descriptor() { hash.0.update(value.to_le_bytes()); }
    Ok(RuntimeFieldRuleBinding(hash.0.finalize().into()))
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name).ok()?.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn field_flag(name: &str) -> bool {
    matches!(std::env::var(name).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("ON") | Some("yes"))
}

fn nca_flag(name: &str) -> bool {
    field_flag(name) || std::env::var(name).ok().as_deref() == Some("YES")
}

struct RuleHasher(Sha256);

impl RuleHasher {
    fn new() -> Self {
        let mut hash = Sha256::new();
        hash.update(b"polaris.runtime-live-field-rule-observer.v1\0");
        hash.update(LIVE_RULE_SCOPE.as_bytes());
        Self(hash)
    }
    fn usize(&mut self, value: usize) -> ObservationResult<()> {
        let value = u64::try_from(value).map_err(|_| FieldProvenanceStatus::Invalid("shape cannot be encoded"))?;
        self.0.update(value.to_le_bytes());
        Ok(())
    }
    fn flag(&mut self, value: bool) { self.0.update([u8::from(value)]); }
    fn bytes(&mut self, value: &[u8]) -> ObservationResult<()> {
        self.usize(value.len())?;
        self.0.update(value);
        Ok(())
    }
    fn float(&mut self, value: f32) -> ObservationResult<()> {
        if !value.is_finite() { return Err(FieldProvenanceStatus::Invalid("nonfinite rule/configuration value")); }
        self.0.update(value.to_bits().to_le_bytes());
        Ok(())
    }
    fn floats(&mut self, values: impl Iterator<Item = f32>, count: usize) -> ObservationResult<()> {
        self.usize(count)?;
        for value in values { self.float(value)?; }
        Ok(())
    }
    fn matrix(&mut self, values: &Array2<f32>) -> ObservationResult<()> {
        for value in values.shape() { self.usize(*value)?; }
        self.floats(values.iter().copied(), values.len())
    }
    fn kernels(&mut self, values: &Array3<f32>) -> ObservationResult<()> {
        for value in values.shape() { self.usize(*value)?; }
        self.floats(values.iter().copied(), values.len())
    }
}

// Source-authored guard contracts. NOT_RUN in the source-only LC02 repair.
// These exercise the provenance state machine, not a retention or production
// learning test; the real owner/dispatch regressions remain a separate gate.
#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> FieldCognition {
        let mut field = FieldCognition::new(2, 2, 0.25);
        field.nca.gpu_disabled = true;
        field
    }

    #[test]
    fn missing_before_genuine_birth_and_exact_noop_preserve_authority() {
        let field = field();
        let mut guard = LiveFieldProvenance::fresh_pending();
        assert_eq!(guard.observe(None).status, FieldProvenanceStatus::Missing);
        guard.record_genuine_birth(&field);
        let baseline = guard.observe(Some(&field));
        assert!(baseline.is_current());
        let start = guard.begin_transition(&field, FieldTransitionKind::NativeGated);
        guard.finish_transition(start, &field);
        assert_eq!(guard.observe(Some(&field)), baseline);
        assert_eq!(baseline.retention, RetentionEvidence::NotAssessed);
    }

    #[test]
    fn default_clone_and_observed_existing_field_cannot_mint_birth() {
        let field = field();
        let pending = LiveFieldProvenance::fresh_pending();
        for mut guard in [LiveFieldProvenance::default(), pending.clone()] {
            guard.record_genuine_birth(&field);
            assert_eq!(guard.observe(Some(&field)).status, FieldProvenanceStatus::Unbound);
        }
        let mut guard = LiveFieldProvenance::fresh_pending();
        assert_eq!(guard.observe(Some(&field)).status, FieldProvenanceStatus::Unbound);
        guard.observe(None);
        guard.record_genuine_birth(&field);
        assert_eq!(guard.observe(Some(&field)).status, FieldProvenanceStatus::Unbound);
    }

    #[test]
    fn named_transition_keeps_origin_without_claiming_retention() {
        let mut field = field();
        let mut guard = LiveFieldProvenance::fresh_pending();
        guard.record_genuine_birth(&field);
        let origin = guard.observe(Some(&field)).origin;
        let start = guard.begin_transition(&field, FieldTransitionKind::NativeWarmup);
        field.nca.update_w[[0, 0]] += 1.0;
        guard.finish_transition(start, &field);
        let report = guard.observe(Some(&field));
        assert!(report.is_current());
        assert_eq!(report.origin, origin);
        assert_ne!(report.expected, origin);
        assert_eq!(report.latest_transition.unwrap().kind, FieldTransitionKind::NativeWarmup);
        assert_eq!(report.retention, RetentionEvidence::NotAssessed);
    }

    #[test]
    fn writer_cannot_launder_prior_gap_even_without_intervening_reader() {
        let mut field = field();
        let mut guard = LiveFieldProvenance::fresh_pending();
        guard.record_genuine_birth(&field);
        let baseline = guard.observe(Some(&field));
        field.nca.update_w[[0, 0]] += 1.0;
        let start = guard.begin_transition(&field, FieldTransitionKind::NativeGated);
        field.nca.update_w[[0, 0]] += 1.0;
        guard.finish_transition(start, &field);
        let report = guard.observe(Some(&field));
        assert_eq!(report.veto_reason(), Some("identity-field-untracked"));
        assert_eq!(report.origin, baseline.origin);
        assert_eq!(report.expected, baseline.expected);
        assert_eq!(report.latest_transition, None);
    }

    #[test]
    fn nonfinite_rule_is_latched_and_dynamic_state_is_outside_scope() {
        let mut field = field();
        let mut guard = LiveFieldProvenance::fresh_pending();
        guard.record_genuine_birth(&field);
        let baseline = guard.observe(Some(&field));
        field.nca.grid[[0, 0, 0]] += 1.0;
        field.nca.gate_logit = vec![0.5; field.nca.n_state_channels];
        assert_eq!(guard.observe(Some(&field)), baseline);
        let saved = field.nca.update_w[[0, 0]];
        field.nca.update_w[[0, 0]] = f32::NAN;
        assert_eq!(guard.observe(Some(&field)).veto_reason(), Some("identity-field-invalid"));
        field.nca.update_w[[0, 0]] = saved;
        assert!(!guard.observe(Some(&field)).is_current());
    }

    #[test]
    fn transition_capability_is_bound_to_its_actual_owner() {
        let field = field();
        let mut first = LiveFieldProvenance::fresh_pending();
        let mut second = LiveFieldProvenance::fresh_pending();
        first.record_genuine_birth(&field);
        second.record_genuine_birth(&field);
        let wrong = first.begin_transition(&field, FieldTransitionKind::NativeForward);
        let _right = second.begin_transition(&field, FieldTransitionKind::NativeForward);
        second.finish_transition(wrong, &field);
        assert_eq!(second.observe(Some(&field)).veto_reason(), Some("identity-field-untracked"));
    }
}
