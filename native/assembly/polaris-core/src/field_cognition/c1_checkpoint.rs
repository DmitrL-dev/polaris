//! Raw, bounded C1 value export, with a separate staged restore companion.
//! All fields are traversed explicitly; native serde/Clone paths are not used.
use super::{FieldCognition, ForwardModelTelemetry};
use crate::nca_reasoning::{ComposeOperator, NCAReasoning, StabilizerReport};
use ndarray::{Array, Dimension};

const MAGIC: &[u8; 8] = b"C1FLD001";
const MAX_IMAGE_BYTES: usize = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1FieldExportError {
    Budget,
    Overflow,
    Allocation,
    Layout,
    Rank,
    ActiveOwner,
    LengthMismatch,
    BaselineMismatch,
}

/// Immutable value image; no Clone, Deserialize or authority getter.
pub(crate) struct C1FieldImage {
    bytes: Vec<u8>,
}

trait Sink {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1FieldExportError>;
}

struct Count {
    len: usize,
    limit: usize,
}

impl Sink for Count {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1FieldExportError> {
        let next = self.len.checked_add(bytes.len()).ok_or(C1FieldExportError::Overflow)?;
        if next > self.limit {
            return Err(C1FieldExportError::Budget);
        }
        self.len = next;
        Ok(())
    }
}

struct Buffer {
    bytes: Vec<u8>,
    expected: usize,
}

impl Sink for Buffer {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1FieldExportError> {
        let next = self.bytes.len().checked_add(bytes.len()).ok_or(C1FieldExportError::Overflow)?;
        if next > self.expected || next > self.bytes.capacity() {
            return Err(C1FieldExportError::LengthMismatch);
        }
        // Capacity was reserved and checked once; this append cannot grow it.
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
}

struct BaselineCompare<'a> {
    expected: &'a [u8],
    cursor: usize,
}

impl Sink for BaselineCompare<'_> {
    fn append(&mut self, bytes: &[u8]) -> Result<(), C1FieldExportError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1FieldExportError::Overflow)?;
        if self.expected.get(self.cursor..end) != Some(bytes) {
            return Err(C1FieldExportError::BaselineMismatch);
        }
        self.cursor = end;
        Ok(())
    }
}

struct Slice<'out> { target: &'out mut [u8], cursor: usize }
impl Sink for Slice<'_> {
    fn append(&mut self, bytes: &[u8]) -> std::result::Result<(), C1FieldExportError> {
        let end = self.cursor.checked_add(bytes.len()).ok_or(C1FieldExportError::Overflow)?;
        self.target.get_mut(self.cursor..end).ok_or(C1FieldExportError::LengthMismatch)?.copy_from_slice(bytes);
        self.cursor = end;
        Ok(())
    }
}

impl C1FieldImage {
    /// Raw saved Vec controls only; not image validity or owner authority.
    pub(crate) fn saved_control_parts(&self) -> (&[u8], usize, usize) {
        let Self { bytes } = self;
        (bytes.as_slice(), bytes.capacity(), bytes.as_ptr() as usize)
    }

    /// Current declared bytes only; no capture, allocation or owner authority.
    pub(crate) fn current_image_bytes(value: &FieldCognition) -> std::result::Result<usize, C1FieldExportError> {
        let mut count = Count { len: 0, limit: MAX_IMAGE_BYTES };
        emit_image(&mut count, value)?;
        Ok(count.len)
    }

    pub(crate) fn current_image_into(value: &FieldCognition, output: &mut [u8])
        -> std::result::Result<(), C1FieldExportError>
    {
        let bytes = Self::current_image_bytes(value)?;
        if output.len() != bytes { return Err(C1FieldExportError::LengthMismatch); }
        let mut sink = Slice { target: output, cursor: 0 };
        emit_image(&mut sink, value)?;
        if sink.cursor != sink.target.len() { return Err(C1FieldExportError::LengthMismatch); }
        Ok(())
    }


    /// limit is granted from remaining checkpoint/RSS capacity by the full runner.
    /// This local cap is not an additional 200 MB allowance and cannot admit C1.
    pub(crate) fn capture(field: &FieldCognition, limit: usize) -> Result<Self, C1FieldExportError> {
        if limit > MAX_IMAGE_BYTES {
            return Err(C1FieldExportError::Budget);
        }
        let mut count = Count { len: 0, limit };
        emit_image(&mut count, field)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count.len).map_err(|_| C1FieldExportError::Allocation)?;
        if bytes.capacity() > limit {
            return Err(C1FieldExportError::Budget);
        }
        let mut out = Buffer { bytes, expected: count.len };
        emit_image(&mut out, field)?;
        if out.bytes.len() != count.len {
            return Err(C1FieldExportError::LengthMismatch);
        }
        Ok(Self { bytes: out.bytes })
    }

    /// Compare current declared values with this retained image without copying.
    /// This is not an owner, restore-occurrence, or whole-state verdict.
    pub(crate) fn matches_declared_values(&self, field: &FieldCognition) -> Result<(), C1FieldExportError> {
        let mut compare = BaselineCompare { expected: &self.bytes, cursor: 0 };
        emit_image(&mut compare, field)?;
        if compare.cursor != self.bytes.len() {
            return Err(C1FieldExportError::BaselineMismatch);
        }
        Ok(())
    }

    pub(crate) fn canonical_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

fn emit_image<S: Sink>(out: &mut S, value: &FieldCognition) -> Result<(), C1FieldExportError> {
    out.append(MAGIC)?;
    emit_fieldcognition(out, value)
}

fn label<S: Sink>(out: &mut S, tag: u8, name: &str) -> Result<(), C1FieldExportError> {
    let len = u16::try_from(name.len()).map_err(|_| C1FieldExportError::Overflow)?;
    out.append(&[tag])?;
    out.append(&len.to_le_bytes())?;
    out.append(name.as_bytes())
}

fn raw_len<S: Sink>(out: &mut S, len: usize) -> Result<(), C1FieldExportError> {
    let len = u64::try_from(len).map_err(|_| C1FieldExportError::Overflow)?;
    out.append(&len.to_le_bytes())
}

fn emit_bool<S: Sink>(out: &mut S, value: bool) -> Result<(), C1FieldExportError> {
    out.append(&[1, u8::from(value)])
}

fn emit_usize<S: Sink>(out: &mut S, value: usize) -> Result<(), C1FieldExportError> {
    out.append(&[2])?;
    raw_len(out, value)
}

fn emit_u64<S: Sink>(out: &mut S, value: u64) -> Result<(), C1FieldExportError> {
    out.append(&[3])?;
    out.append(&value.to_le_bytes())
}

fn emit_f32<S: Sink>(out: &mut S, value: f32) -> Result<(), C1FieldExportError> {
    out.append(&[4])?;
    out.append(&value.to_bits().to_le_bytes())
}

fn emit_array<S: Sink, D: Dimension>(out: &mut S, value: &Array<f32, D>) -> Result<(), C1FieldExportError> {
    if !(1..=3).contains(&value.ndim()) {
        return Err(C1FieldExportError::Rank);
    }
    if !value.is_standard_layout() {
        return Err(C1FieldExportError::Layout);
    }
    let values = value.as_slice().ok_or(C1FieldExportError::Layout)?;
    out.append(&[7, value.ndim() as u8, 1, 1])?;
    for &dimension in value.shape() {
        raw_len(out, dimension)?;
    }
    raw_len(out, values.len())?;
    for &value in values {
        out.append(&value.to_bits().to_le_bytes())?;
    }
    Ok(())
}

fn emit_f32_vec<S: Sink>(out: &mut S, values: &[f32]) -> Result<(), C1FieldExportError> {
    out.append(&[6])?;
    raw_len(out, values.len())?;
    for &value in values {
        out.append(&value.to_bits().to_le_bytes())?;
    }
    Ok(())
}

fn emit_u64_vec<S: Sink>(out: &mut S, values: &[u64]) -> Result<(), C1FieldExportError> {
    out.append(&[8])?;
    raw_len(out, values.len())?;
    for value in values {
        out.append(&value.to_le_bytes())?;
    }
    Ok(())
}


fn emit_fieldcognition<S: Sink>(out: &mut S, value: &FieldCognition) -> Result<(), C1FieldExportError> {
    let FieldCognition {
        nca,
        settle_steps,
        input_gain,
        forward_model,
        action_owner,
    } = value;
    if action_owner.is_bound() {
        return Err(C1FieldExportError::ActiveOwner);
    }
    label(out, 112, "FieldCognition")?;
    label(out, 113, "nca")?;
    emit_ncareasoning(out, nca)?;
    label(out, 113, "settle_steps")?;
    emit_usize(out, *settle_steps)?;
    label(out, 113, "input_gain")?;
    emit_f32(out, *input_gain)?;
    label(out, 113, "forward_model")?;
    emit_forwardmodeltelemetry(out, forward_model)?;
    label(out, 113, "action_owner")?;
    out.append(&[10, 0])?; // absence checked before all field traversal
    out.append(&[114])
}

fn emit_ncareasoning<S: Sink>(out: &mut S, value: &NCAReasoning) -> Result<(), C1FieldExportError> {
    let NCAReasoning {
        grid,
        height,
        width,
        n_identity_channels,
        n_state_channels,
        n_goal_channels,
        perception_w,
        update_w,
        compose_gain,
        compose,
        frozen_fire_rolls,
        firing_rate,
        leak_rate,
        tanh_bound,
        gate_enabled,
        gate_logit,
        standardize,
        norm_target,
        standardize_meanonly,
        anchor_beta,
        soul_seed,
        total_steps,
        total_resets,
        total_convergences,
        total_goal_changes,
        gpu_seeds,
        gpu_disabled,
        gpu_steps_taken,
        cpu_steps_taken,
        last_settle_residual,
        last_settle_residual_rms,
        last_stabilizer_report,
        percept_kernels,
        percept_scales,
    } = value;
    label(out, 112, "NCAReasoning")?;
    label(out, 113, "grid")?;
    emit_array(out, grid)?;
    label(out, 113, "height")?;
    emit_usize(out, *height)?;
    label(out, 113, "width")?;
    emit_usize(out, *width)?;
    label(out, 113, "n_identity_channels")?;
    emit_usize(out, *n_identity_channels)?;
    label(out, 113, "n_state_channels")?;
    emit_usize(out, *n_state_channels)?;
    label(out, 113, "n_goal_channels")?;
    emit_usize(out, *n_goal_channels)?;
    label(out, 113, "perception_w")?;
    emit_array(out, perception_w)?;
    label(out, 113, "update_w")?;
    emit_array(out, update_w)?;
    label(out, 113, "compose_gain")?;
    emit_f32(out, *compose_gain)?;
    label(out, 113, "compose")?;
    match compose {
        None => out.append(&[5, 0])?,
        Some(value) => {
            out.append(&[5, 1])?;
            emit_composeoperator(out, value)?;
        }
    }
    label(out, 113, "frozen_fire_rolls")?;
    match frozen_fire_rolls {
        None => out.append(&[5, 0])?,
        Some(value) => {
            out.append(&[5, 1])?;
            emit_f32_vec(out, value)?;
        }
    }
    label(out, 113, "firing_rate")?;
    emit_f32(out, *firing_rate)?;
    label(out, 113, "leak_rate")?;
    emit_f32(out, *leak_rate)?;
    label(out, 113, "tanh_bound")?;
    emit_bool(out, *tanh_bound)?;
    label(out, 113, "gate_enabled")?;
    emit_bool(out, *gate_enabled)?;
    label(out, 113, "gate_logit")?;
    emit_f32_vec(out, gate_logit)?;
    label(out, 113, "standardize")?;
    emit_bool(out, *standardize)?;
    label(out, 113, "norm_target")?;
    emit_f32(out, *norm_target)?;
    label(out, 113, "standardize_meanonly")?;
    emit_bool(out, *standardize_meanonly)?;
    label(out, 113, "anchor_beta")?;
    emit_f32(out, *anchor_beta)?;
    label(out, 113, "soul_seed")?;
    emit_f32(out, *soul_seed)?;
    label(out, 113, "total_steps")?;
    emit_u64(out, *total_steps)?;
    label(out, 113, "total_resets")?;
    emit_u64(out, *total_resets)?;
    label(out, 113, "total_convergences")?;
    emit_u64(out, *total_convergences)?;
    label(out, 113, "total_goal_changes")?;
    emit_u64(out, *total_goal_changes)?;
    label(out, 113, "gpu_seeds")?;
    match gpu_seeds {
        None => out.append(&[5, 0])?,
        Some(value) => {
            out.append(&[5, 1])?;
            emit_u64_vec(out, value)?;
        }
    }
    label(out, 113, "gpu_disabled")?;
    emit_bool(out, *gpu_disabled)?;
    label(out, 113, "gpu_steps_taken")?;
    emit_u64(out, *gpu_steps_taken)?;
    label(out, 113, "cpu_steps_taken")?;
    emit_u64(out, *cpu_steps_taken)?;
    label(out, 113, "last_settle_residual")?;
    emit_f32(out, *last_settle_residual)?;
    label(out, 113, "last_settle_residual_rms")?;
    emit_f32(out, *last_settle_residual_rms)?;
    label(out, 113, "last_stabilizer_report")?;
    emit_stabilizerreport(out, last_stabilizer_report)?;
    label(out, 113, "percept_kernels")?;
    emit_array(out, percept_kernels)?;
    label(out, 113, "percept_scales")?;
    emit_f32_vec(out, percept_scales)?;
    out.append(&[114])
}

fn emit_composeoperator<S: Sink>(out: &mut S, value: &ComposeOperator) -> Result<(), C1FieldExportError> {
    let ComposeOperator {
        wa,
        wb,
        wout,
        rank,
    } = value;
    label(out, 112, "ComposeOperator")?;
    label(out, 113, "wa")?;
    emit_array(out, wa)?;
    label(out, 113, "wb")?;
    emit_array(out, wb)?;
    label(out, 113, "wout")?;
    emit_array(out, wout)?;
    label(out, 113, "rank")?;
    emit_usize(out, *rank)?;
    out.append(&[114])
}

fn emit_forwardmodeltelemetry<S: Sink>(out: &mut S, value: &ForwardModelTelemetry) -> Result<(), C1FieldExportError> {
    let ForwardModelTelemetry {
        next_prediction,
        actual_history,
        connected_err,
        shuffled_err,
        prediction_rms,
        samples,
        shadow_seed,
        ticks,
    } = value;
    label(out, 112, "ForwardModelTelemetry")?;
    label(out, 113, "next_prediction")?;
    match next_prediction {
        None => out.append(&[5, 0])?,
        Some(value) => {
            out.append(&[5, 1])?;
            emit_array(out, value)?;
        }
    }
    label(out, 113, "actual_history")?;
    out.append(&[9])?;
    raw_len(out, actual_history.len())?;
    for value in actual_history {
        emit_array(out, value)?;
    }
    label(out, 113, "connected_err")?;
    match connected_err {
        None => out.append(&[5, 0])?,
        Some(value) => {
            out.append(&[5, 1])?;
            emit_f32(out, *value)?;
        }
    }
    label(out, 113, "shuffled_err")?;
    match shuffled_err {
        None => out.append(&[5, 0])?,
        Some(value) => {
            out.append(&[5, 1])?;
            emit_f32(out, *value)?;
        }
    }
    label(out, 113, "prediction_rms")?;
    emit_f32(out, *prediction_rms)?;
    label(out, 113, "samples")?;
    emit_usize(out, *samples)?;
    label(out, 113, "shadow_seed")?;
    emit_u64(out, *shadow_seed)?;
    label(out, 113, "ticks")?;
    emit_usize(out, *ticks)?;
    out.append(&[114])
}

fn emit_stabilizerreport<S: Sink>(out: &mut S, value: &StabilizerReport) -> Result<(), C1FieldExportError> {
    let StabilizerReport {
        nonfinite_input_values,
        stable_fallback_channels,
        nonfinite_output_values,
        invalid_norm_target,
    } = value;
    label(out, 112, "StabilizerReport")?;
    label(out, 113, "nonfinite_input_values")?;
    emit_usize(out, *nonfinite_input_values)?;
    label(out, 113, "stable_fallback_channels")?;
    emit_usize(out, *stable_fallback_channels)?;
    label(out, 113, "nonfinite_output_values")?;
    emit_usize(out, *nonfinite_output_values)?;
    label(out, 113, "invalid_norm_target")?;
    emit_bool(out, *invalid_norm_target)?;
    out.append(&[114])
}

#[cfg(test)]
mod tests;

/// Staged value restoration; full runner identity/admission remain separate.
pub(crate) mod restore;
