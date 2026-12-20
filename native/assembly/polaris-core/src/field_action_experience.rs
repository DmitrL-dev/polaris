//! Pure, bounded ExperienceGoalV1 data and retrieval.
//!
//! The only query inputs are the previously normalized field context, a desired
//! position, this bank, and a caller-owned random tie draw. This module has no
//! world, before-position, displacement rule, effector, evaluator, or RNG.
//! Durable rows are data, not authority to act or to fabricate new readbacks.
//! Source fixtures are authored only; no compilation or execution is claimed.

use crate::field_action_session::{Action, FIELD_ACTION_STATE_LEN};
use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};
use serde::ser::{SerializeSeq, SerializeTuple};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

pub const EXPERIENCE_CONTEXT_LEN: usize = FIELD_ACTION_STATE_LEN;
pub const EXPERIENCE_CAPACITY: usize = 64;
const MAX_STAMP_FORWARDS: u64 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExperienceMemoryError {
    PositionOutOfBounds,
    ShapeMismatch,
    NonFinite,
    InvalidStamp,
    DuplicateStamp,
    OutOfOrderStamp,
    InvalidRevision,
    RevisionMismatch,
    RevisionExhausted,
    CapacityReached,
    CapacityNotReserved,
    AllocationFailed,
}

impl fmt::Display for ExperienceMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{self:?}") }
}

impl std::error::Error for ExperienceMemoryError {}

/// A requested after-position, never a requested displacement or action label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "i8", into = "i8")]
pub struct GoalPosition(i8);

impl GoalPosition {
    pub fn new(position: i8) -> Result<Self, ExperienceMemoryError> {
        check_position(position)?;
        Ok(Self(position))
    }

    pub fn get(self) -> i8 { self.0 }
}

impl TryFrom<i8> for GoalPosition {
    type Error = ExperienceMemoryError;
    fn try_from(value: i8) -> Result<Self, Self::Error> { Self::new(value) }
}

impl From<GoalPosition> for i8 {
    fn from(value: GoalPosition) -> Self { value.0 }
}

/// Only the trusted crate consumer constructs a new observation after actual
/// apply/readback. Deserialization retains historical data, not runtime proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "i8", into = "i8")]
pub(crate) struct ObservedPosition(i8);

impl ObservedPosition {
    pub(crate) fn from_actual_readback(position: i8) -> Result<Self, ExperienceMemoryError> {
        check_position(position)?;
        Ok(Self(position))
    }
}

impl TryFrom<i8> for ObservedPosition {
    type Error = ExperienceMemoryError;
    fn try_from(value: i8) -> Result<Self, Self::Error> { Self::from_actual_readback(value) }
}

impl From<ObservedPosition> for i8 {
    fn from(value: ObservedPosition) -> Self { value.0 }
}

fn check_position(position: i8) -> Result<(), ExperienceMemoryError> {
    if !(-8..=8).contains(&position) {
        return Err(ExperienceMemoryError::PositionOutOfBounds);
    }
    Ok(())
}

/// Exactly the full-field 512 coordinates after the existing deterministic
/// f64 ordered L2-floor-one normalization. The caller excludes the bias term.
/// Shape/finiteness are checked here; this type never refits or renormalizes.
#[derive(Clone, Debug, PartialEq)]
pub struct ExperienceContext([f64; EXPERIENCE_CONTEXT_LEN]);

impl ExperienceContext {
    pub fn from_features(features: &[f64]) -> Result<Self, ExperienceMemoryError> {
        if features.len() != EXPERIENCE_CONTEXT_LEN {
            return Err(ExperienceMemoryError::ShapeMismatch);
        }
        let mut values = [0.0; EXPERIENCE_CONTEXT_LEN];
        values.copy_from_slice(features);
        let context = Self(values);
        context.validate()?;
        Ok(context)
    }

    pub fn as_slice(&self) -> &[f64] { &self.0 }

    fn validate(&self) -> Result<(), ExperienceMemoryError> {
        if self.0.iter().any(|value| !value.is_finite()) {
            return Err(ExperienceMemoryError::NonFinite);
        }
        Ok(())
    }
}

impl Serialize for ExperienceContext {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tuple = serializer.serialize_tuple(EXPERIENCE_CONTEXT_LEN)?;
        for value in &self.0 { tuple.serialize_element(value)?; }
        tuple.end()
    }
}

impl<'de> Deserialize<'de> for ExperienceContext {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContextVisitor;
        impl<'de> Visitor<'de> for ContextVisitor {
            type Value = ExperienceContext;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "exactly {EXPERIENCE_CONTEXT_LEN} finite f64 coordinates")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if let Some(length) = seq.size_hint() {
                    if length != EXPERIENCE_CONTEXT_LEN {
                        return Err(de::Error::invalid_length(length, &self));
                    }
                }
                let mut coordinates = [0.0; EXPERIENCE_CONTEXT_LEN];
                for (index, coordinate) in coordinates.iter_mut().enumerate() {
                    *coordinate = seq.next_element::<f64>()?
                        .ok_or_else(|| de::Error::invalid_length(index, &self))?;
                    if !coordinate.is_finite() {
                        return Err(de::Error::custom(ExperienceMemoryError::NonFinite));
                    }
                }
                // The rejecting seed does not deserialize an oversized value.
                seq.next_element_seed(RejectExtra("experience context exceeds 512 coordinates"))?;
                Ok(ExperienceContext(coordinates))
            }
        }
        deserializer.deserialize_tuple(EXPERIENCE_CONTEXT_LEN, ContextVisitor)
    }
}

/// Non-feature provenance. Neither counter is consulted by the metric or tie
/// selection. Session/owner/epoch proof remains the caller's responsibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "StampData", into = "StampData")]
pub struct MemoryStamp {
    logical_action: u64,
    forward_sequence: u64,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StampData { logical_action: u64, forward_sequence: u64 }

impl MemoryStamp {
    pub fn new(logical_action: u64, forward_sequence: u64) -> Result<Self, ExperienceMemoryError> {
        let stamp = Self { logical_action, forward_sequence };
        stamp.validate()?;
        Ok(stamp)
    }

    pub fn logical_action(self) -> u64 { self.logical_action }
    pub fn forward_sequence(self) -> u64 { self.forward_sequence }

    fn validate(self) -> Result<(), ExperienceMemoryError> {
        if self.logical_action == 0 || self.logical_action > EXPERIENCE_CAPACITY as u64
            || self.forward_sequence < self.logical_action
            || self.forward_sequence > MAX_STAMP_FORWARDS
        {
            return Err(ExperienceMemoryError::InvalidStamp);
        }
        Ok(())
    }
}

impl TryFrom<StampData> for MemoryStamp {
    type Error = ExperienceMemoryError;
    fn try_from(value: StampData) -> Result<Self, Self::Error> {
        Self::new(value.logical_action, value.forward_sequence)
    }
}

impl From<MemoryStamp> for StampData {
    fn from(value: MemoryStamp) -> Self {
        Self { logical_action: value.logical_action, forward_sequence: value.forward_sequence }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperienceRow {
    stamp: MemoryStamp,
    context: ExperienceContext,
    action: Action,
    after_position: ObservedPosition,
}

impl ExperienceRow {
    pub fn stamp(&self) -> MemoryStamp { self.stamp }
    pub fn context(&self) -> &ExperienceContext { &self.context }
    pub fn action(&self) -> Action { self.action }
    pub fn after_position(&self) -> i8 { self.after_position.0 }
}

/// A seed that fails before visiting any value. Used only to check whether the
/// sequence has an excess element; it never buffers or walks that element.
struct RejectExtra(&'static str);

impl<'de> DeserializeSeed<'de> for RejectExtra {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, _deserializer: D) -> Result<(), D::Error> {
        Err(de::Error::custom(self.0))
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
struct BoundedRows(Vec<ExperienceRow>);

impl Serialize for BoundedRows {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for row in &self.0 { sequence.serialize_element(row)?; }
        sequence.end()
    }
}

impl<'de> Deserialize<'de> for BoundedRows {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RowsVisitor;
        impl<'de> Visitor<'de> for RowsVisitor {
            type Value = BoundedRows;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "at most {EXPERIENCE_CAPACITY} experience rows")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                if let Some(length) = seq.size_hint() {
                    if length > EXPERIENCE_CAPACITY {
                        return Err(de::Error::invalid_length(length, &self));
                    }
                }
                let mut rows = Vec::new();
                // A known bound, never an attacker-controlled capacity hint.
                rows.try_reserve_exact(EXPERIENCE_CAPACITY)
                    .map_err(|_| de::Error::custom(ExperienceMemoryError::AllocationFailed))?;
                while rows.len() < EXPERIENCE_CAPACITY {
                    match seq.next_element::<ExperienceRow>()? {
                        Some(row) => rows.push(row),
                        None => return Ok(BoundedRows(rows)),
                    }
                }
                // Reject the 65th row before deserializing even its context.
                seq.next_element_seed(RejectExtra("experience bank exceeds 64 rows"))?;
                Ok(BoundedRows(rows))
            }
        }
        deserializer.deserialize_seq(RowsVisitor)
    }
}

/// Append-only data. Public APIs expose immutable views and retrieval; only
/// trusted crate code can append a new, actual readback after reservation.
#[derive(Clone, Debug, PartialEq, Serialize, Default)]
pub struct ExperienceMemory {
    revision: u64,
    rows: BoundedRows,
}

impl<'de> Deserialize<'de> for ExperienceMemory {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RetainedMemory { revision: u64, rows: BoundedRows }
        let retained = RetainedMemory::deserialize(deserializer)?;
        let memory = Self { revision: retained.revision, rows: retained.rows };
        memory.validate().map_err(de::Error::custom)?;
        Ok(memory)
    }
}

impl ExperienceMemory {
    pub fn new() -> Self { Self::default() }
    pub fn revision(&self) -> u64 { self.revision }
    pub fn len(&self) -> usize { self.rows.0.len() }
    pub fn is_empty(&self) -> bool { self.rows.0.is_empty() }
    pub fn rows(&self) -> &[ExperienceRow] { &self.rows.0 }

    pub fn validate(&self) -> Result<(), ExperienceMemoryError> {
        if self.len() > EXPERIENCE_CAPACITY { return Err(ExperienceMemoryError::CapacityReached); }
        if self.revision != self.len() as u64 {
            return Err(ExperienceMemoryError::InvalidRevision);
        }
        for (index, row) in self.rows.0.iter().enumerate() {
            row.stamp.validate()?;
            row.context.validate()?;
            check_position(row.after_position.0)?;
            validate_next_stamp(&self.rows.0[..index], row.stamp)?;
        }
        Ok(())
    }

    /// Call before forward/action. Reservation is bounded to 64 rows and the
    /// returned revision must be sealed in the pending choice. No row changes.
    pub fn ensure_capacity(&mut self) -> Result<u64, ExperienceMemoryError> {
        self.validate()?;
        if self.len() == EXPERIENCE_CAPACITY { return Err(ExperienceMemoryError::CapacityReached); }
        self.revision.checked_add(1).ok_or(ExperienceMemoryError::RevisionExhausted)?;
        if self.rows.0.capacity() < EXPERIENCE_CAPACITY {
            self.rows.0.try_reserve_exact(EXPERIENCE_CAPACITY - self.len())
                .map_err(|_| ExperienceMemoryError::AllocationFailed)?;
        }
        Ok(self.revision)
    }

    /// Commit only after the caller verifies the same owner/mode/goal/pending
    /// choice and obtains an actual readback. All fallible checks precede push;
    /// push cannot allocate because preflight has already reserved its slot.
    pub(crate) fn append(
        &mut self,
        expected_revision: u64,
        stamp: MemoryStamp,
        context: ExperienceContext,
        action: Action,
        outcome: ObservedPosition,
    ) -> Result<(), ExperienceMemoryError> {
        self.validate()?;
        if self.revision != expected_revision { return Err(ExperienceMemoryError::RevisionMismatch); }
        if self.len() == EXPERIENCE_CAPACITY { return Err(ExperienceMemoryError::CapacityReached); }
        let revision = self.revision.checked_add(1).ok_or(ExperienceMemoryError::RevisionExhausted)?;
        stamp.validate()?;
        context.validate()?;
        check_position(outcome.0)?;
        validate_next_stamp(&self.rows.0, stamp)?;
        if self.rows.0.capacity() <= self.len() {
            return Err(ExperienceMemoryError::CapacityNotReserved);
        }
        self.rows.0.push(ExperienceRow { stamp, context, action, after_position: outcome });
        self.revision = revision;
        Ok(())
    }

    /// `None` is NoExperience. The caller owns the explicit exploration and
    /// babbling branches, and consumes all three policy draws on every admitted
    /// choice. Only the low bit of `tie_draw` is used, and only when both unique
    /// actions occur among the exact minima. Record multiplicities are ignored.
    pub fn query(
        &self,
        context: &ExperienceContext,
        goal: GoalPosition,
        tie_draw: u64,
    ) -> Result<Option<MemorySuggestion>, ExperienceMemoryError> {
        self.validate()?;
        context.validate()?;
        check_position(goal.0)?;
        query_rows(context.as_slice(), goal, self.rows.0.iter().map(|row| RowView {
            context: row.context.as_slice(), action: row.action, after_position: row.after_position.0,
        }), tie_draw)
    }
}

fn validate_next_stamp(rows: &[ExperienceRow], stamp: MemoryStamp) -> Result<(), ExperienceMemoryError> {
    if rows.iter().any(|row| row.stamp.logical_action == stamp.logical_action
        || row.stamp.forward_sequence == stamp.forward_sequence)
    {
        return Err(ExperienceMemoryError::DuplicateStamp);
    }
    if let Some(last) = rows.last() {
        if stamp.logical_action <= last.stamp.logical_action
            || stamp.forward_sequence <= last.stamp.forward_sequence
        {
            return Err(ExperienceMemoryError::OutOfOrderStamp);
        }
    }
    Ok(())
}

/// Borrowed query data only: no stamp, world state, RNG or action authority.
pub(crate) struct RowView<'a> {
    pub(crate) context: &'a [f64],
    pub(crate) action: Action,
    pub(crate) after_position: i8,
}

/// Shared pure retrieval for already normalized contexts. Old position behavior
/// retains the exact check order, /4 and /16 operations, and distinct-action ties.
pub(crate) fn query_rows<'a>(
    context: &[f64],
    goal: GoalPosition,
    rows: impl ExactSizeIterator<Item = RowView<'a>>,
    tie_draw: u64,
) -> Result<Option<MemorySuggestion>, ExperienceMemoryError> {
    validate_query_context(context)?;
    check_position(goal.0)?;
    query_scaled_rows(context, 4.0, rows.map(|row| ScaledRowView {
        context: row.context, action: row.action,
        validate_outcome: check_position(row.after_position),
        outcome: f64::from(row.after_position), goal: f64::from(goal.0), scale: 16.0,
    }), tie_draw)
}

/// Numeric outcome data only. The owning typed domain supplies physical units,
/// fixed scales and range checks; this interface does not invent an energy label.
pub(crate) struct NumericRowView<'a> {
    pub(crate) context: &'a [f64],
    pub(crate) action: Action,
    pub(crate) outcome: f64,
}

pub(crate) fn query_numeric_rows<'a>(
    context: &[f64], goal: f64, context_divisor: f64, outcome_scale: f64,
    rows: impl ExactSizeIterator<Item = NumericRowView<'a>>, tie_draw: u64,
) -> Result<Option<MemorySuggestion>, ExperienceMemoryError> {
    validate_query_context(context)?;
    if !goal.is_finite() || !context_divisor.is_finite() || context_divisor <= 0.0
        || !outcome_scale.is_finite() || outcome_scale <= 0.0 {
        return Err(ExperienceMemoryError::NonFinite);
    }
    query_scaled_rows(context, context_divisor, rows.map(|row| ScaledRowView {
        context: row.context, action: row.action,
        validate_outcome: if row.outcome.is_finite() { Ok(()) }
            else { Err(ExperienceMemoryError::NonFinite) },
        outcome: row.outcome, goal, scale: outcome_scale,
    }), tie_draw)
}

fn validate_query_context(context: &[f64]) -> Result<(), ExperienceMemoryError> {
    if context.is_empty() { return Err(ExperienceMemoryError::ShapeMismatch); }
    if context.iter().any(|value| !value.is_finite()) {
        return Err(ExperienceMemoryError::NonFinite);
    }
    Ok(())
}

struct ScaledRowView<'a> {
    context: &'a [f64], action: Action,
    validate_outcome: Result<(), ExperienceMemoryError>, outcome: f64, goal: f64, scale: f64,
}

/// One kernel owns the ordered accumulation, exact minima and unique-action tie.
fn query_scaled_rows<'a>(
    context: &[f64], context_divisor: f64,
    rows: impl ExactSizeIterator<Item = ScaledRowView<'a>>, tie_draw: u64,
) -> Result<Option<MemorySuggestion>, ExperienceMemoryError> {
    if rows.len() > EXPERIENCE_CAPACITY { return Err(ExperienceMemoryError::CapacityReached); }
    if rows.len() == 0 { return Ok(None); }

    let mut best_distance = f64::INFINITY;
    let mut tied_rows = [0; EXPERIENCE_CAPACITY];
    let mut tied_count = 0;
    let mut action_mask = 0_u8;
    for (index, row) in rows.enumerate() {
        // Keep the storage bound even if an internal iterator misreports len().
        if index == EXPERIENCE_CAPACITY { return Err(ExperienceMemoryError::CapacityReached); }
        if row.context.len() != context.len() { return Err(ExperienceMemoryError::ShapeMismatch); }
        if row.context.iter().any(|value| !value.is_finite()) {
            return Err(ExperienceMemoryError::NonFinite);
        }
        row.validate_outcome?;
        let mut context_squared = 0.0_f64;
        for index in 0..context.len() {
            let difference = context[index] - row.context[index];
            context_squared += difference * difference;
            if !context_squared.is_finite() { return Err(ExperienceMemoryError::NonFinite); }
        }
        let goal_difference = (row.outcome - row.goal) / row.scale;
        let distance = context_squared / context_divisor + goal_difference * goal_difference;
        if !distance.is_finite() { return Err(ExperienceMemoryError::NonFinite); }
        if distance < best_distance {
            best_distance = distance;
            tied_count = 0;
            action_mask = 0;
        }
        if distance == best_distance {
            tied_rows[tied_count] = index;
            tied_count += 1;
            action_mask |= match row.action { Action::A => 1, Action::B => 2 };
        }
    }
    let action = match action_mask {
        1 => Action::A,
        2 => Action::B,
        // Both unique actions have equal probability with a uniform draw.
        3 => if tie_draw & 1 == 0 { Action::A } else { Action::B },
        // Every finite nonempty bank necessarily produced an exact minimum.
        _ => return Err(ExperienceMemoryError::NonFinite),
    };
    Ok(Some(MemorySuggestion {
        action,
        distance: best_distance,
        tied_rows,
        tied_count,
        unique_action_count: action_mask.count_ones() as usize,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemorySuggestion {
    action: Action,
    distance: f64,
    tied_rows: [usize; EXPERIENCE_CAPACITY],
    tied_count: usize,
    unique_action_count: usize,
}

impl MemorySuggestion {
    pub fn action(&self) -> Action { self.action }
    pub fn distance(&self) -> f64 { self.distance }
    pub fn tied_rows(&self) -> &[usize] { &self.tied_rows[..self.tied_count] }
    pub fn unique_action_count(&self) -> usize { self.unique_action_count }
}

#[cfg(test)]
mod source_contract_fixtures {
    // AUTHORED, UNRUN. Synthetic policy/bounds fixtures, not acquisition efficacy.
    use super::*;

    fn context(first: f64) -> ExperienceContext {
        let mut values = [0.0; EXPERIENCE_CONTEXT_LEN];
        values[0] = first;
        ExperienceContext::from_features(&values).unwrap()
    }

    fn append(memory: &mut ExperienceMemory, first: f64, action: Action, after: i8) {
        let revision = memory.ensure_capacity().unwrap();
        let next = revision + 1;
        memory.append(revision, MemoryStamp::new(next, next).unwrap(), context(first), action,
            ObservedPosition::from_actual_readback(after).unwrap()).unwrap();
    }

    #[cfg_attr(test, test)]
    fn shared_query_8192_last_coordinate_changes_the_selected_row() {
        // NOT_RUN. A prefix-only or pooled replacement fails these goldens.
        let mut observed = vec![0.0; 8192];
        let mut stored_a = vec![0.0; 8192];
        let mut stored_b = vec![0.0; 8192];
        observed[8191] = 1.0;
        stored_a[8191] = -1.0;
        stored_b[8191] = 1.0;
        let goal = GoalPosition::new(0).unwrap();
        let suggestion = query_rows(&observed, goal, [
            RowView { context: &stored_a, action: Action::A, after_position: 0 },
            RowView { context: &stored_b, action: Action::B, after_position: 0 },
        ].into_iter(), 0).unwrap().unwrap();
        assert_eq!(suggestion.action(), Action::B);
        assert_eq!(suggestion.distance(), 0.0);
        assert_eq!(suggestion.tied_rows(), &[1]);
        let scaled = query_rows(&observed, GoalPosition::new(-8).unwrap(), [
            RowView { context: &stored_a, action: Action::A, after_position: 8 },
        ].into_iter(), 0).unwrap().unwrap();
        assert_eq!(scaled.distance(), 2.0); // (1 - -1)^2/4 + (16/16)^2.
    }

    #[cfg_attr(test, test)]
    fn shared_query_keeps_legacy_goldens_and_distinct_action_ties_at_both_widths() {
        // NOT_RUN. Padding the representation cannot change known minima,
        // their index order, or the tie's independence from row multiplicity.
        let mut memory = ExperienceMemory::new();
        append(&mut memory, 1.0, Action::B, 8);
        append(&mut memory, 0.0, Action::A, 0);
        append(&mut memory, 0.0, Action::A, 0);
        append(&mut memory, 0.0, Action::B, 0);
        let wide_rows: Vec<Vec<f64>> = memory.rows().iter().map(|row| {
            let mut wide = vec![0.0; 8192];
            wide[..EXPERIENCE_CONTEXT_LEN].copy_from_slice(row.context().as_slice());
            wide
        }).collect();
        let wide_context = vec![0.0; 8192];
        for tie_draw in [0, 1, 2, 3, u64::MAX - 1, u64::MAX] {
            let legacy = memory.query(&context(0.0), GoalPosition::new(0).unwrap(), tie_draw)
                .unwrap().unwrap();
            let wide = query_rows(&wide_context, GoalPosition::new(0).unwrap(),
                memory.rows().iter().zip(&wide_rows).map(|(row, wide)| RowView {
                    context: wide, action: row.action(), after_position: row.after_position(),
                }), tie_draw).unwrap().unwrap();
            assert_eq!(wide, legacy);
            assert_eq!(wide.distance(), 0.0);
            assert_eq!(wide.tied_rows(), &[1, 2, 3]);
            assert_eq!(wide.unique_action_count(), 2);
            assert_eq!(wide.action(), if tie_draw & 1 == 0 { Action::A } else { Action::B });
        }
    }

    #[cfg_attr(test, test)]
    fn shared_query_preserves_ordered_f64_accumulation() {
        // NOT_RUN. Each 2^-54 addend rounds away after the initial 1.0.
        // Reversing, pooling or reassociating the sum changes the exact result.
        for width in [EXPERIENCE_CONTEXT_LEN, 8192] {
            let observed = vec![0.0; width];
            let mut stored = vec![7.450580596923828e-9; width]; // 2^-27.
            stored[0] = 1.0;
            let suggestion = query_rows(&observed, GoalPosition::new(0).unwrap(), [
                RowView { context: &stored, action: Action::B, after_position: 0 },
            ].into_iter(), 0).unwrap().unwrap();
            assert_eq!(suggestion.distance(), 0.25);
        }
    }

    #[cfg_attr(test, test)]
    fn shared_query_rejects_bad_shapes_nonfinite_and_excess_rows_before_visiting() {
        // NOT_RUN. These checks cover the untyped borrowed boundary; old typed
        // contexts and their 512-coordinate wire validator remain unchanged.
        let goal = GoalPosition::new(0).unwrap();
        assert_eq!(query_rows(&[], goal, std::iter::empty(), 0), Err(ExperienceMemoryError::ShapeMismatch));
        assert_eq!(query_rows(&[f64::NAN], goal, std::iter::empty(), 0), Err(ExperienceMemoryError::NonFinite));
        assert_eq!(query_rows(&[0.0], goal, std::iter::empty(), 0), Ok(None));
        let oversized = (0..65).map(|_| -> RowView<'static> {
            panic!("oversized row iterator must not be visited")
        });
        assert_eq!(query_rows(&[0.0], goal, oversized, 0), Err(ExperienceMemoryError::CapacityReached));
        for (stored, after, error) in [
            (&[0.0, 0.0][..], 0, ExperienceMemoryError::ShapeMismatch),
            (&[f64::INFINITY][..], 0, ExperienceMemoryError::NonFinite),
            (&[f64::MAX][..], 0, ExperienceMemoryError::NonFinite),
            (&[0.0][..], 9, ExperienceMemoryError::PositionOutOfBounds),
        ] {
            assert_eq!(query_rows(&[0.0], goal, [RowView {
                context: stored, action: Action::A, after_position: after,
            }].into_iter(), 0), Err(error));
        }
    }

    #[cfg_attr(test, test)]
    fn exact_metric_uses_all_context_coordinates_and_fixed_scales() {
        let mut memory = ExperienceMemory::new();
        let mut stored = [0.0; EXPERIENCE_CONTEXT_LEN];
        stored[511] = -1.0;
        let mut observed = [0.0; EXPERIENCE_CONTEXT_LEN];
        observed[511] = 1.0;
        let revision = memory.ensure_capacity().unwrap();
        memory.append(revision, MemoryStamp::new(1, 1).unwrap(),
            ExperienceContext::from_features(&stored).unwrap(), Action::B,
            ObservedPosition::from_actual_readback(8).unwrap()).unwrap();
        let suggestion = memory.query(&ExperienceContext::from_features(&observed).unwrap(),
            GoalPosition::new(-8).unwrap(), 0).unwrap().unwrap();
        assert_eq!(suggestion.distance(), 2.0); // 4/4 + (16/16)^2.
        assert_eq!(suggestion.action(), Action::B);
        assert_eq!(suggestion.tied_rows(), &[0]);
        assert_eq!(suggestion.unique_action_count(), 1);
    }

    #[cfg_attr(test, test)]
    fn all_64_exact_minima_survive_and_actions_ignore_record_multiplicity() {
        let mut memory = ExperienceMemory::new();
        for index in 0..EXPERIENCE_CAPACITY {
            append(&mut memory, 0.0, if index == 63 { Action::B } else { Action::A }, 0);
        }
        let expected: Vec<usize> = (0..EXPERIENCE_CAPACITY).collect();
        for draw in [0, 1, 2, 3, u64::MAX - 1, u64::MAX] {
            let suggestion = memory.query(&context(0.0), GoalPosition::new(0).unwrap(), draw)
                .unwrap().unwrap();
            assert_eq!(suggestion.tied_rows(), expected.as_slice());
            assert_eq!(suggestion.unique_action_count(), 2);
            assert_eq!(suggestion.action(), if draw & 1 == 0 { Action::A } else { Action::B });
        }
        let before = memory.clone();
        assert_eq!(memory.ensure_capacity(), Err(ExperienceMemoryError::CapacityReached));
        assert_eq!(memory, before);
        assert_eq!(memory.append(64, MemoryStamp::new(64, 65).unwrap(), context(0.0), Action::A,
            ObservedPosition::from_actual_readback(0).unwrap()), Err(ExperienceMemoryError::CapacityReached));
        assert_eq!(memory, before);
    }

    #[cfg_attr(test, test)]
    fn minima_reset_on_better_distance_and_use_exact_equality() {
        let mut memory = ExperienceMemory::new();
        append(&mut memory, 1.0, Action::B, 0);
        append(&mut memory, 0.0, Action::A, 0);
        append(&mut memory, f64::EPSILON, Action::B, 0);
        let suggestion = memory.query(&context(0.0), GoalPosition::new(0).unwrap(), 1).unwrap().unwrap();
        assert_eq!(suggestion.action(), Action::A);
        assert_eq!(suggestion.tied_rows(), &[1]);
        assert_eq!(suggestion.distance(), 0.0);
    }

    #[cfg_attr(test, test)]
    fn empty_bank_has_no_solver_for_any_goal_or_tie_bit() {
        let memory = ExperienceMemory::new();
        assert!(memory.rows.0.capacity() == 0);
        for position in -8..=8 {
            for draw in [0, 1, u64::MAX] {
                assert_eq!(memory.query(&context(0.0), GoalPosition::new(position).unwrap(), draw), Ok(None));
            }
        }
        assert_eq!(memory.revision(), 0);
    }

    #[cfg_attr(test, test)]
    fn acquired_contexts_and_action_outcome_permutation_change_the_choice() {
        let mut memory = ExperienceMemory::new();
        append(&mut memory, -1.0, Action::A, 0);
        append(&mut memory, 1.0, Action::B, 0);
        let goal = GoalPosition::new(0).unwrap();
        assert_eq!(memory.query(&context(-1.0), goal, 1).unwrap().unwrap().action(), Action::A);
        assert_eq!(memory.query(&context(1.0), goal, 0).unwrap().unwrap().action(), Action::B);
        let mut original = ExperienceMemory::new();
        append(&mut original, 0.0, Action::A, -1);
        append(&mut original, 0.0, Action::B, 1);
        let mut permuted = ExperienceMemory::new();
        append(&mut permuted, 0.0, Action::A, 1);
        append(&mut permuted, 0.0, Action::B, -1);
        let goal = GoalPosition::new(1).unwrap();
        assert_eq!(original.query(&context(0.0), goal, 0).unwrap().unwrap().action(), Action::B);
        assert_eq!(permuted.query(&context(0.0), goal, 0).unwrap().unwrap().action(), Action::A);
    }

    #[cfg_attr(test, test)]
    fn bounded_positions_dimensions_and_nonfinite_values_are_rejected() {
        for position in [-128, -9, 9, 127] {
            assert_eq!(GoalPosition::new(position), Err(ExperienceMemoryError::PositionOutOfBounds));
            assert_eq!(ObservedPosition::from_actual_readback(position), Err(ExperienceMemoryError::PositionOutOfBounds));
        }
        for length in [0, 511, 513] {
            assert_eq!(ExperienceContext::from_features(&vec![0.0; length]), Err(ExperienceMemoryError::ShapeMismatch));
        }
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut values = [0.0; EXPERIENCE_CONTEXT_LEN];
            values[511] = invalid;
            assert_eq!(ExperienceContext::from_features(&values), Err(ExperienceMemoryError::NonFinite));
        }
        let mut memory = ExperienceMemory::new();
        append(&mut memory, 0.0, Action::A, 0);
        assert_eq!(memory.query(&context(f64::MAX), GoalPosition::new(0).unwrap(), 0),
            Err(ExperienceMemoryError::NonFinite));
    }

    #[cfg_attr(test, test)]
    fn append_requires_reserved_space_and_matching_revision_without_partial_commit() {
        let mut memory = ExperienceMemory::new();
        let stamp = MemoryStamp::new(1, 1).unwrap();
        let outcome = ObservedPosition::from_actual_readback(0).unwrap();
        assert_eq!(memory.append(0, stamp, context(0.0), Action::A, outcome),
            Err(ExperienceMemoryError::CapacityNotReserved));
        assert_eq!(memory, ExperienceMemory::new());
        let revision = memory.ensure_capacity().unwrap();
        let before = memory.clone();
        assert_eq!(memory.append(revision + 1, stamp, context(0.0), Action::A, outcome),
            Err(ExperienceMemoryError::RevisionMismatch));
        assert_eq!(memory, before);
        memory.append(revision, stamp, context(0.0), Action::A, outcome).unwrap();
        assert_eq!(memory.len(), 1);
        assert_eq!(memory.revision(), 1);
    }

    #[cfg_attr(test, test)]
    fn duplicate_reordered_and_invalid_stamps_never_change_the_bank() {
        let mut memory = ExperienceMemory::new();
        let revision = memory.ensure_capacity().unwrap();
        let outcome = ObservedPosition::from_actual_readback(0).unwrap();
        memory.append(revision, MemoryStamp::new(2, 4).unwrap(), context(0.0), Action::A, outcome).unwrap();
        let before = memory.clone();
        for stamp in [MemoryStamp::new(2, 5).unwrap(), MemoryStamp::new(3, 4).unwrap()] {
            assert_eq!(memory.append(1, stamp, context(0.0), Action::B, outcome), Err(ExperienceMemoryError::DuplicateStamp));
            assert_eq!(memory, before);
        }
        for stamp in [MemoryStamp::new(1, 5).unwrap(), MemoryStamp::new(3, 3).unwrap()] {
            assert_eq!(memory.append(1, stamp, context(0.0), Action::B, outcome), Err(ExperienceMemoryError::OutOfOrderStamp));
            assert_eq!(memory, before);
        }
        for (action, forward) in [(0, 1), (65, 65), (1, 0), (1, 257), (3, 2)] {
            assert_eq!(MemoryStamp::new(action, forward), Err(ExperienceMemoryError::InvalidStamp));
        }
    }

    #[cfg_attr(test, test)]
    fn stamps_are_not_query_features_or_tiebreakers() {
        let mut first = ExperienceMemory::new();
        append(&mut first, 0.0, Action::A, 0);
        append(&mut first, 0.0, Action::B, 0);
        let mut second = ExperienceMemory::new();
        second.ensure_capacity().unwrap();
        second.append(0, MemoryStamp::new(10, 100).unwrap(), context(0.0), Action::B,
            ObservedPosition::from_actual_readback(0).unwrap()).unwrap();
        second.append(1, MemoryStamp::new(20, 200).unwrap(), context(0.0), Action::A,
            ObservedPosition::from_actual_readback(0).unwrap()).unwrap();
        for draw in [0, 1] {
            assert_eq!(first.query(&context(0.0), GoalPosition::new(0).unwrap(), draw),
                second.query(&context(0.0), GoalPosition::new(0).unwrap(), draw));
        }
    }

    #[cfg_attr(test, test)]
    fn clone_json_and_cbor_preserve_every_row_coordinate_and_revision() {
        let mut memory = ExperienceMemory::new();
        for index in 0..EXPERIENCE_CAPACITY {
            let mut values = [0.0; EXPERIENCE_CONTEXT_LEN];
            values[index * 8] = 1.0;
            let revision = memory.ensure_capacity().unwrap();
            memory.append(revision, MemoryStamp::new(index as u64 + 1, index as u64 + 1).unwrap(),
                ExperienceContext::from_features(&values).unwrap(), if index % 2 == 0 { Action::A } else { Action::B },
                ObservedPosition::from_actual_readback((index % 17) as i8 - 8).unwrap()).unwrap();
        }
        let json = serde_json::to_vec(&memory).unwrap();
        let from_json: ExperienceMemory = serde_json::from_slice(&json).unwrap();
        let mut cbor = Vec::new();
        ciborium::ser::into_writer(&memory, &mut cbor).unwrap();
        let from_cbor: ExperienceMemory = ciborium::de::from_reader(cbor.as_slice()).unwrap();
        for retained in [memory.clone(), from_json, from_cbor] {
            assert_eq!(retained, memory);
            assert_eq!(retained.rows(), memory.rows());
            assert_eq!(retained.revision(), 64);
            assert_eq!(retained.validate(), Ok(()));
        }
    }

    #[cfg_attr(test, test)]
    fn serde_rejects_excess_contexts_rows_revision_duplicates_and_bad_positions() {
        for length in [511, 513] {
            let json = serde_json::to_string(&vec![0.0; length]).unwrap();
            assert!(serde_json::from_str::<ExperienceContext>(&json).is_err());
        }
        assert!(serde_json::from_str::<GoalPosition>("9").is_err());
        let mut memory = ExperienceMemory::new();
        append(&mut memory, 0.0, Action::A, 0);
        let original = serde_json::to_value(&memory).unwrap();
        let mut wrong_revision = original.clone();
        wrong_revision["revision"] = serde_json::json!(2);
        assert!(serde_json::from_value::<ExperienceMemory>(wrong_revision).is_err());
        let mut duplicates = original.clone();
        duplicates["revision"] = serde_json::json!(2);
        duplicates["rows"] = serde_json::json!([original["rows"][0].clone(), original["rows"][0].clone()]);
        assert!(serde_json::from_value::<ExperienceMemory>(duplicates).is_err());
        let mut bad_position = original.clone();
        bad_position["rows"][0]["after_position"] = serde_json::json!(-9);
        assert!(serde_json::from_value::<ExperienceMemory>(bad_position).is_err());
        let mut too_many = original.clone();
        too_many["revision"] = serde_json::json!(65);
        too_many["rows"] = serde_json::Value::Array(vec![original["rows"][0].clone(); 65]);
        assert!(serde_json::from_value::<ExperienceMemory>(too_many).is_err());
        let mut cbor = Vec::new();
        let mut nonfinite = [0.0; EXPERIENCE_CONTEXT_LEN];
        nonfinite[0] = f64::NAN;
        ciborium::ser::into_writer(&nonfinite.as_slice(), &mut cbor).unwrap();
        assert!(ciborium::de::from_reader::<ExperienceContext, _>(cbor.as_slice()).is_err());
    }

    #[cfg_attr(test, test)]
    fn streamed_serde_stops_before_visiting_an_excess_payload() {
        let mut oversized_context = String::from("[");
        for index in 0..EXPERIENCE_CONTEXT_LEN {
            if index != 0 { oversized_context.push(','); }
            oversized_context.push('0');
        }
        // Deliberately not a valid scalar or complete JSON value. Rejection
        // must happen at the bound, without parsing this excess payload.
        oversized_context.push_str(",{");
        let context_error = serde_json::from_str::<ExperienceContext>(&oversized_context).unwrap_err();
        assert!(context_error.to_string().contains("experience context exceeds 512 coordinates"));

        let mut memory = ExperienceMemory::new();
        for _ in 0..EXPERIENCE_CAPACITY { append(&mut memory, 0.0, Action::A, 0); }
        let mut oversized_rows = serde_json::to_string(&memory).unwrap();
        assert!(oversized_rows.ends_with("]}"));
        oversized_rows.truncate(oversized_rows.len() - 2);
        oversized_rows.push_str(",{");
        let rows_error = serde_json::from_str::<ExperienceMemory>(&oversized_rows).unwrap_err();
        assert!(rows_error.to_string().contains("experience bank exceeds 64 rows"));
    }

}

#[cfg(test)]
#[path = "resource_numeric_query_tests.rs"]
mod numeric_compatibility_tests;
