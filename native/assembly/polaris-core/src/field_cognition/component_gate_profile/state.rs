//! Logical, bit-exact field snapshot for a detached component profile.
//! Included as `field_cognition::component_gate_profile::state`.
use super::super::{FieldCognition, ForwardModelTelemetry};
use crate::nca_reasoning::{ComposeOperator, NCAReasoning, StabilizerReport};
use serde::Serialize;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct StateSection {
    pub name: String,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub words: Vec<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct StateSnapshot { pub sections: Vec<StateSection> }

impl StateSnapshot {
    pub fn first_difference(&self, other: &Self) -> Option<String> {
        for (i, (a, b)) in self.sections.iter().zip(other.sections.iter()).enumerate() {
            if a.name != b.name { return Some(format!("section[{i}].name")); }
            if a.shape != b.shape { return Some(format!("{}.shape", a.name)); }
            if a.strides != b.strides { return Some(format!("{}.strides", a.name)); }
            for (j, (x, y)) in a.words.iter().zip(b.words.iter()).enumerate() {
                if x != y { return Some(format!("{}.logical[{j}]", a.name)); }
            }
            if a.words.len() != b.words.len() { return Some(format!("{}.logical_len", a.name)); }
        }
        if self.sections.len() != other.sections.len() { return Some("section_count".into()); }
        None
    }
}

fn section(out: &mut Vec<StateSection>, name: &str, shape: Vec<usize>, strides: Vec<isize>, words: Vec<u64>) {
    out.push(StateSection { name: name.into(), shape, strides, words });
}
fn scalar(out: &mut Vec<StateSection>, name: &str, word: u64) {
    section(out, name, vec![], vec![], vec![word]);
}
fn f32_scalar(out: &mut Vec<StateSection>, name: &str, value: f32) {
    scalar(out, name, u64::from(value.to_bits()));
}
fn f32_vec(out: &mut Vec<StateSection>, name: &str, values: &[f32]) {
    section(out, name, vec![values.len()], vec![1], values.iter().map(|v| u64::from(v.to_bits())).collect());
}
fn u64_vec(out: &mut Vec<StateSection>, name: &str, values: &[u64]) {
    section(out, name, vec![values.len()], vec![1], values.to_vec());
}
fn optional_f32(out: &mut Vec<StateSection>, name: &str, value: &Option<f32>) {
    scalar(out, &format!("{name}.present"), u64::from(value.is_some()));
    if let Some(v) = value { f32_scalar(out, name, *v); }
}
macro_rules! array_f32 {
    ($out:expr, $name:expr, $array:expr) => {{
        let a = $array;
        section($out, $name, a.shape().to_vec(), a.strides().to_vec(),
                a.indexed_iter().map(|(_, v)| u64::from(v.to_bits())).collect());
    }};
}

fn compose_sections(out: &mut Vec<StateSection>, value: &Option<ComposeOperator>) {
    scalar(out, "nca.compose.present", u64::from(value.is_some()));
    if let Some(c) = value {
        let ComposeOperator { wa, wb, wout, rank } = c;
        array_f32!(out, "nca.compose.wa", wa);
        array_f32!(out, "nca.compose.wb", wb);
        array_f32!(out, "nca.compose.wout", wout);
        scalar(out, "nca.compose.rank", *rank as u64);
    }
}
fn stabilizer_sections(out: &mut Vec<StateSection>, value: &StabilizerReport) {
    let StabilizerReport { nonfinite_input_values, stable_fallback_channels,
        nonfinite_output_values, invalid_norm_target } = value;
    scalar(out, "nca.last_stabilizer_report.nonfinite_input_values", *nonfinite_input_values as u64);
    scalar(out, "nca.last_stabilizer_report.stable_fallback_channels", *stable_fallback_channels as u64);
    scalar(out, "nca.last_stabilizer_report.nonfinite_output_values", *nonfinite_output_values as u64);
    scalar(out, "nca.last_stabilizer_report.invalid_norm_target", u64::from(*invalid_norm_target));
}
fn telemetry_sections(out: &mut Vec<StateSection>, value: &ForwardModelTelemetry) {
    let ForwardModelTelemetry { next_prediction, actual_history, connected_err,
        shuffled_err, prediction_rms, samples, shadow_seed, ticks } = value;
    scalar(out, "forward_model.next_prediction.present", u64::from(next_prediction.is_some()));
    if let Some(next) = next_prediction { array_f32!(out, "forward_model.next_prediction", next); }
    scalar(out, "forward_model.actual_history.len", actual_history.len() as u64);
    for (i, state) in actual_history.iter().enumerate() {
        array_f32!(out, &format!("forward_model.actual_history[{i}]"), state);
    }
    optional_f32(out, "forward_model.connected_err", connected_err);
    optional_f32(out, "forward_model.shuffled_err", shuffled_err);
    f32_scalar(out, "forward_model.prediction_rms", *prediction_rms);
    scalar(out, "forward_model.samples", *samples as u64);
    scalar(out, "forward_model.shadow_seed", *shadow_seed);
    scalar(out, "forward_model.ticks", *ticks as u64);
}

fn nca_sections(out: &mut Vec<StateSection>, value: &NCAReasoning) {
    // Exhaustive destructuring, with no `..`: a new field demands an explicit decision.
    let NCAReasoning { grid, height, width, n_identity_channels, n_state_channels,
        n_goal_channels, perception_w, update_w, compose_gain, compose, frozen_fire_rolls,
        firing_rate, leak_rate, tanh_bound, gate_enabled, gate_logit, standardize,
        norm_target, standardize_meanonly, anchor_beta, soul_seed, total_steps,
        total_resets, total_convergences, total_goal_changes, gpu_seeds, gpu_disabled,
        gpu_steps_taken, cpu_steps_taken, last_settle_residual, last_settle_residual_rms,
        last_stabilizer_report, percept_kernels, percept_scales } = value;
    array_f32!(out, "nca.grid", grid);
    scalar(out, "nca.height", *height as u64);
    scalar(out, "nca.width", *width as u64);
    scalar(out, "nca.n_identity_channels", *n_identity_channels as u64);
    scalar(out, "nca.n_state_channels", *n_state_channels as u64);
    scalar(out, "nca.n_goal_channels", *n_goal_channels as u64);
    array_f32!(out, "nca.perception_w", perception_w);
    array_f32!(out, "nca.update_w", update_w);
    f32_scalar(out, "nca.compose_gain", *compose_gain);
    compose_sections(out, compose);
    scalar(out, "nca.frozen_fire_rolls.present", u64::from(frozen_fire_rolls.is_some()));
    if let Some(rolls) = frozen_fire_rolls { f32_vec(out, "nca.frozen_fire_rolls", rolls); }
    f32_scalar(out, "nca.firing_rate", *firing_rate);
    f32_scalar(out, "nca.leak_rate", *leak_rate);
    scalar(out, "nca.tanh_bound", u64::from(*tanh_bound));
    scalar(out, "nca.gate_enabled", u64::from(*gate_enabled));
    f32_vec(out, "nca.gate_logit", gate_logit);
    scalar(out, "nca.standardize", u64::from(*standardize));
    f32_scalar(out, "nca.norm_target", *norm_target);
    scalar(out, "nca.standardize_meanonly", u64::from(*standardize_meanonly));
    f32_scalar(out, "nca.anchor_beta", *anchor_beta);
    f32_scalar(out, "nca.soul_seed", *soul_seed);
    scalar(out, "nca.total_steps", *total_steps);
    scalar(out, "nca.total_resets", *total_resets);
    scalar(out, "nca.total_convergences", *total_convergences);
    scalar(out, "nca.total_goal_changes", *total_goal_changes);
    scalar(out, "nca.gpu_seeds.present", u64::from(gpu_seeds.is_some()));
    if let Some(seeds) = gpu_seeds { u64_vec(out, "nca.gpu_seeds", seeds); }
    scalar(out, "nca.gpu_disabled", u64::from(*gpu_disabled));
    scalar(out, "nca.gpu_steps_taken", *gpu_steps_taken);
    scalar(out, "nca.cpu_steps_taken", *cpu_steps_taken);
    f32_scalar(out, "nca.last_settle_residual", *last_settle_residual);
    f32_scalar(out, "nca.last_settle_residual_rms", *last_settle_residual_rms);
    stabilizer_sections(out, last_stabilizer_report);
    array_f32!(out, "nca.percept_kernels", percept_kernels);
    f32_vec(out, "nca.percept_scales", percept_scales);
}

pub(super) fn capture(field: &FieldCognition) -> StateSnapshot {
    let FieldCognition { nca, settle_steps, input_gain, forward_model, action_owner } = field;
    let mut sections = Vec::new();
    nca_sections(&mut sections, nca);
    scalar(&mut sections, "field.settle_steps", *settle_steps as u64);
    f32_scalar(&mut sections, "field.input_gain", *input_gain);
    telemetry_sections(&mut sections, forward_model);
    scalar(&mut sections, "field.action_owner.bound", u64::from(action_owner.is_bound()));
    StateSnapshot { sections }
}

/// Check the original before clone: the owner slot's Clone implementation resets authority.
pub(super) fn require_unbound(field: &FieldCognition) -> Result<(), String> {
    if field.action_owner.is_bound() { Err("field.action_owner.bound".into()) } else { Ok(()) }
}

