//! Exact skipped runtime state for the bounded ordinary CPU field restart path.
//! The envelope separately carries the ordinary serialized field and authenticates
//! its source/body bindings. This sidecar neither imports an action owner nor
//! initializes or resets a field/operator. All public-to-crate restore operations
//! validate and assemble telemetry before their first target mutation.
use super::{FieldCognition, ForwardModelTelemetry};
use crate::nca_reasoning::StabilizerReport;
#[cfg(test)]
use crate::nca_reasoning::NCAReasoning;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const VERSION: u32 = 1;
const SHAPE: [u16; 5] = [24, 24, 4, 0, 32];
const MAX_HISTORY: usize = 64;

fn require(ok: bool, why: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(why.into()) }
}
fn finite(bits: u32) -> bool { f32::from_bits(bits).is_finite() }

/// Decode history incrementally with a hard cap, even when a wire announces an
/// oversized sequence. Each item is an exact fixed-width 32-element array.
fn history<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<[u32; 32]>, D::Error> {
    struct BoundedHistory;
    impl<'de> serde::de::Visitor<'de> for BoundedHistory {
        type Value = Vec<[u32; 32]>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("at most 64 exact 32-element telemetry arrays")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            use serde::de::Error;
            if seq.size_hint().is_some_and(|n| n > MAX_HISTORY) {
                return Err(A::Error::custom("forward telemetry history exceeds 64"));
            }
            let mut out = Vec::new();
            while let Some(row) = seq.next_element::<[u32; 32]>()? {
                if out.len() == MAX_HISTORY {
                    return Err(A::Error::custom("forward telemetry history exceeds 64"));
                }
                out.push(row);
            }
            Ok(out)
        }
    }
    d.deserialize_seq(BoundedHistory)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ForwardTelemetryV1 {
    version: u32,
    prediction: Option<[u32; 32]>,
    #[serde(deserialize_with = "history")]
    history: Vec<[u32; 32]>,
    connected_error: Option<u32>,
    shuffled_error: Option<u32>,
    prediction_rms: u32,
    samples: u64,
    shadow_seed: u64,
    ticks: u64,
}

impl ForwardTelemetryV1 {
    pub(crate) fn export(t: &ForwardModelTelemetry) -> Result<Self, String> {
        require(t.actual_history.len() <= MAX_HISTORY, "forward telemetry history exceeds 64")?;
        let exact = |row: &Array1<f32>| -> Result<[u32; 32], String> {
            require(row.len() == 32, "forward telemetry width must be exactly 32")?;
            let mut bits = [0; 32];
            for (to, from) in bits.iter_mut().zip(row.iter()) { *to = from.to_bits(); }
            Ok(bits)
        };
        let out = Self {
            version: VERSION,
            prediction: t.next_prediction.as_ref().map(exact).transpose()?,
            history: t.actual_history.iter().map(exact).collect::<Result<_, _>>()?,
            connected_error: t.connected_err.map(f32::to_bits),
            shuffled_error: t.shuffled_err.map(f32::to_bits),
            prediction_rms: t.prediction_rms.to_bits(),
            samples: u64::try_from(t.samples).map_err(|_| "telemetry samples width")?,
            shadow_seed: t.shadow_seed,
            ticks: u64::try_from(t.ticks).map_err(|_| "telemetry ticks width")?,
        };
        out.validate()?;
        Ok(out)
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        require(self.version == VERSION && self.history.len() <= MAX_HISTORY,
            "forward telemetry version/history bound")?;
        require(self.history.iter().flatten().chain(self.prediction.iter().flatten())
            .chain(self.connected_error.iter()).chain(self.shuffled_error.iter())
            .chain(std::iter::once(&self.prediction_rms)).copied().all(finite),
            "nonfinite forward telemetry")?;
        require(self.connected_error.iter().chain(self.shuffled_error.iter())
            .chain(std::iter::once(&self.prediction_rms)).all(|b| f32::from_bits(*b) >= 0.0),
            "negative forward telemetry error/RMS")?;
        usize::try_from(self.samples).map_err(|_| "telemetry samples overflow")?;
        usize::try_from(self.ticks).map_err(|_| "telemetry ticks overflow")?;
        Ok(())
    }
    pub(crate) fn restore(&self) -> Result<ForwardModelTelemetry, String> {
        self.validate()?;
        let array = |bits: &[u32; 32]| Array1::from_iter(bits.iter().copied().map(f32::from_bits));
        Ok(ForwardModelTelemetry {
            next_prediction: self.prediction.as_ref().map(array),
            actual_history: self.history.iter().map(array).collect::<VecDeque<_>>(),
            connected_err: self.connected_error.map(f32::from_bits),
            shuffled_err: self.shuffled_error.map(f32::from_bits),
            prediction_rms: f32::from_bits(self.prediction_rms),
            samples: usize::try_from(self.samples).map_err(|_| "telemetry samples overflow")?,
            shadow_seed: self.shadow_seed,
            ticks: usize::try_from(self.ticks).map_err(|_| "telemetry ticks overflow")?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FieldRuntimeV1 {
    version: u32,
    shape: [u16; 5],
    forward_model_descriptor: [u64; 5],
    telemetry: ForwardTelemetryV1,
    gpu_disabled: bool,
    gpu_steps_taken: u64,
    cpu_steps_taken: u64,
    residual_bits: [u32; 2],
    /// nonfinite inputs, fallback channels, nonfinite outputs (all preserved).
    stabilizer_counts: [u64; 3],
    stabilizer_invalid_norm_target: bool,
}

/// Strict finite, logical-array admission without modifying or reseeding anything.
fn field_domain(f: &FieldCognition) -> Result<(), String> {
    let n = &f.nca;
    require(!cfg!(feature = "cuda-kernels"), "restart field supports CPU builds only")?;
    require(!f.action_owner().is_bound(), "active field action authority cannot be restarted")?;
    require((n.height, n.width, n.n_identity_channels, n.n_goal_channels, n.n_state_channels)
        == (24, 24, 4, 0, 32), "restart field requires exact ordinary 24x24x32 shape")?;
    require(n.grid.dim() == (24, 24, 36) && n.perception_w.dim() == (96, 96)
        && n.update_w.dim() == (96, 32), "restart field array shape")?;
    require(n.grid.is_standard_layout() && n.perception_w.is_standard_layout()
        && n.update_w.is_standard_layout(), "restart field must have ordinary logical layout")?;
    require(f.settle_steps == 24 && f.input_gain.to_bits() == 0,
        "restart field requires ordinary settle24/input_gain0")?;
    require(n.compose.is_none() && n.compose_gain.to_bits() == 0 && n.frozen_fire_rolls.is_none(),
        "compose or frozen firing runtime is not supported")?;
    require(n.percept_kernels.dim() == (0, 3, 3) && n.percept_kernels.is_standard_layout()
        && n.percept_scales.is_empty(), "programmed perception is not supported")?;
    require(n.gpu_seeds.is_none() && n.gpu_steps_taken == 0, "GPU runtime history is not supported")?;
    require(n.gate_logit.is_empty() || n.gate_logit.len() == 32, "bounded gate logit width")?;
    require(n.grid.iter().chain(n.perception_w.iter()).chain(n.update_w.iter())
        .chain(n.gate_logit.iter()).all(|v| v.is_finite()), "nonfinite persisted field arrays")?;
    require([n.compose_gain, n.firing_rate, n.leak_rate, n.norm_target, n.anchor_beta,
        n.soul_seed, f.input_gain].iter().all(|v| v.is_finite()), "nonfinite persisted field scalars")?;
    require((0.0..=1.0).contains(&n.firing_rate), "invalid field firing rate")?;
    require([n.last_settle_residual, n.last_settle_residual_rms].iter()
        .all(|v| v.is_finite() && *v >= 0.0), "invalid target/source settle residual")?;
    Ok(())
}

impl FieldRuntimeV1 {
    pub(crate) fn export(f: &FieldCognition) -> Result<Self, String> {
        field_domain(f)?;
        let n = &f.nca;
        let s = n.last_stabilizer_report;
        let out = Self {
            version: VERSION, shape: SHAPE,
            forward_model_descriptor: f.action_forward_model_descriptor(),
            telemetry: ForwardTelemetryV1::export(&f.forward_model)?,
            gpu_disabled: n.gpu_disabled, gpu_steps_taken: n.gpu_steps_taken,
            cpu_steps_taken: n.cpu_steps_taken,
            residual_bits: [n.last_settle_residual.to_bits(), n.last_settle_residual_rms.to_bits()],
            stabilizer_counts: [s.nonfinite_input_values as u64, s.stable_fallback_channels as u64,
                s.nonfinite_output_values as u64],
            stabilizer_invalid_norm_target: s.invalid_norm_target,
        };
        out.validate()?;
        Ok(out)
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        require(self.version == VERSION && self.shape == SHAPE, "field runtime version/shape")?;
        let d = self.forward_model_descriptor;
        require(d[0] <= 1 && d[1] <= 1 && (1..=16).contains(&d[2])
            && (1..=10_000).contains(&d[3]) && (2..=64).contains(&d[4]),
            "field forward-model descriptor domain")?;
        require(self.gpu_steps_taken == 0, "GPU steps cannot be restored")?;
        require(self.residual_bits.iter().all(|b| finite(*b) && f32::from_bits(*b) >= 0.0),
            "nonfinite or negative settle residual")?;
        for count in self.stabilizer_counts { usize::try_from(count).map_err(|_| "stabilizer count overflow")?; }
        self.telemetry.validate()
    }
    pub(crate) fn validate_for(&self, target: &FieldCognition) -> Result<(), String> {
        self.validate()?;
        field_domain(target)?;
        ForwardTelemetryV1::export(&target.forward_model)?;
        require(target.action_forward_model_descriptor() == self.forward_model_descriptor,
            "effective forward-model selectors changed across restart")
    }
    pub(crate) fn restore_into(&self, target: &mut FieldCognition) -> Result<(), String> {
        self.validate_for(target)?;
        // Complete every fallible validation/allocation before any target write.
        let telemetry = self.telemetry.restore()?;
        let report = StabilizerReport {
            nonfinite_input_values: usize::try_from(self.stabilizer_counts[0]).map_err(|_| "stabilizer count overflow")?,
            stable_fallback_channels: usize::try_from(self.stabilizer_counts[1]).map_err(|_| "stabilizer count overflow")?,
            nonfinite_output_values: usize::try_from(self.stabilizer_counts[2]).map_err(|_| "stabilizer count overflow")?,
            invalid_norm_target: self.stabilizer_invalid_norm_target,
        };
        target.forward_model = telemetry;
        target.nca.gpu_disabled = self.gpu_disabled;
        target.nca.gpu_steps_taken = self.gpu_steps_taken;
        target.nca.cpu_steps_taken = self.cpu_steps_taken;
        target.nca.last_settle_residual = f32::from_bits(self.residual_bits[0]);
        target.nca.last_settle_residual_rms = f32::from_bits(self.residual_bits[1]);
        target.nca.last_stabilizer_report = report;
        Ok(())
    }
    /// Consume already-existing NCA data; no new/reset/unfold/RNG/native work.
    #[cfg(test)]
    pub(crate) fn assemble(&self, nca: NCAReasoning, settle_steps: usize, input_gain: f32)
        -> Result<FieldCognition, String>
    {
        let mut field = FieldCognition::from_parts(nca, settle_steps, input_gain, ForwardModelTelemetry::default());
        self.restore_into(&mut field)?;
        Ok(field)
    }
}

/// Source and synthetic-data fixtures only: no Organism, constructor RNG,
/// forward/settle/native calls, or authority minting.
#[cfg(test)]
pub(crate) fn fixtures() -> Result<serde_json::Value, String> {
    use ndarray::{Array2, Array3};
    use serde_json::json;
    let nca = NCAReasoning {
        grid: Array3::from_shape_fn((24, 24, 36), |(h,w,c)| ((h + w + c) % 17) as f32 * 0.125),
        height: 24, width: 24, n_identity_channels: 4, n_state_channels: 32, n_goal_channels: 0,
        perception_w: Array2::from_shape_fn((96,96), |(i,j)| ((i+j)%7) as f32 * 0.03125),
        update_w: Array2::from_shape_fn((96,32), |(i,j)| ((i+2*j)%11) as f32 * 0.015625),
        compose_gain: 0.0, compose: None, frozen_fire_rolls: None,
        firing_rate: 0.5, leak_rate: 0.0, tanh_bound: false,
        gate_enabled: false, gate_logit: Vec::new(), standardize: true,
        norm_target: 1.0, standardize_meanonly: false, anchor_beta: 0.0, soul_seed: 0.375,
        total_steps: 137, total_resets: 2, total_convergences: 5, total_goal_changes: 3,
        gpu_seeds: None, gpu_disabled: true, gpu_steps_taken: 0, cpu_steps_taken: 137,
        last_settle_residual: 0.125, last_settle_residual_rms: 0.875,
        last_stabilizer_report: StabilizerReport { nonfinite_input_values: 2,
            stable_fallback_channels: 3, nonfinite_output_values: 4, invalid_norm_target: true },
        percept_kernels: Array3::zeros((0,3,3)), percept_scales: Vec::new(),
    };
    let telemetry = ForwardModelTelemetry {
        next_prediction: Some(Array1::from_iter((0..32).map(|i| i as f32 * 0.125))),
        actual_history: (0..3).map(|k| Array1::from_iter((0..32).map(|i|
            if k == 0 && i == 0 { -0.0 } else { (i+k) as f32 * 0.0625 }))).collect(),
        connected_err: Some(0.25), shuffled_err: Some(0.75), prediction_rms: 1.125,
        samples: 17, shadow_seed: 0xfedc_ba98_7654_3210, ticks: 201,
    };
    let original = FieldCognition::from_parts(nca, 24, 0.0, telemetry);
    let image = FieldRuntimeV1::export(&original)?;
    let mut checks = Vec::new();
    let mut check = |name: &str, ok: bool| -> Result<(), String> {
        require(ok, &format!("field restart fixture: {name}"))?;
        checks.push(name.to_owned()); Ok(())
    };
    check("nonzero_history_prediction_errors_seed_and_ticks_exported",
        image.telemetry.history.len()==3 && image.telemetry.prediction.is_some()
        && image.telemetry.connected_error==Some(0.25f32.to_bits())
        && image.telemetry.shuffled_error==Some(0.75f32.to_bits())
        && image.telemetry.samples==17 && image.telemetry.ticks==201
        && image.telemetry.shadow_seed==0xfedc_ba98_7654_3210)?;
    let wire = serde_json::to_vec(&image).map_err(|e| e.to_string())?;
    let decoded: FieldRuntimeV1 = serde_json::from_slice(&wire).map_err(|e| e.to_string())?;
    check("versioned_json_roundtrip_exact_bits", decoded==image)?;
    let legacy = serde_json::to_vec(&original).map_err(|e| e.to_string())?;
    let mut target: FieldCognition = serde_json::from_slice(&legacy).map_err(|e| e.to_string())?;
    check("legacy_serde_omits_runtime_demonstrating_sidecar_need",
        target.nca.cpu_steps_taken==0 && target.forward_model.actual_history.is_empty())?;
    decoded.restore_into(&mut target)?;
    check("sidecar_restores_all_skipped_cpu_runtime", FieldRuntimeV1::export(&target)?==image)?;
    check("persisted_field_operator_and_counters_not_reset",
        serde_json::to_vec(&target).map_err(|e|e.to_string())?==legacy
        && target.nca.total_steps==137 && target.nca.cpu_steps_taken==137)?;
    check("negative_zero_telemetry_bit_preserved", target.forward_model.actual_history[0][0].to_bits()==(-0.0f32).to_bits())?;
    check("stabilizer_report_truth_preserved", target.nca.last_stabilizer_report==original.nca.last_stabilizer_report)?;
    check("restore_never_reissues_action_authority", !target.action_owner().is_bound())?;
    let assembled=image.assemble(target.nca.clone(),24,0.0)?;
    check("pure_assembly_preserves_runtime_and_has_no_authority",
        FieldRuntimeV1::export(&assembled)?==image && !assembled.action_owner().is_bound())?;
    let mut false_gpu=original.clone(); false_gpu.nca.gpu_disabled=false;
    let false_image=FieldRuntimeV1::export(&false_gpu)?;
    false_image.restore_into(&mut target)?;
    check("truthful_false_gpu_disabled_preserved_on_cpu", !target.nca.gpu_disabled)?;
    image.restore_into(&mut target)?;
    let stable=FieldRuntimeV1::export(&target)?;
    let mut bad=image.clone(); bad.telemetry.prediction_rms=f32::NAN.to_bits();
    check("nonfinite_telemetry_rejected_before_mutation",
        bad.restore_into(&mut target).is_err() && FieldRuntimeV1::export(&target)?==stable)?;
    bad=image.clone();bad.residual_bits[1]=f32::INFINITY.to_bits();
    check("nonfinite_residual_rejected_before_mutation",
        bad.restore_into(&mut target).is_err() && FieldRuntimeV1::export(&target)?==stable)?;
    bad=image.clone();bad.forward_model_descriptor[0]^=1;
    check("cached_forward_selector_mismatch_rejected_before_mutation",
        bad.restore_into(&mut target).is_err() && FieldRuntimeV1::export(&target)?==stable)?;
    bad=image.clone();bad.version=2;
    check("unknown_runtime_version_rejected",bad.validate().is_err())?;
    bad=image.clone();bad.telemetry.version=2;
    check("unknown_telemetry_version_rejected",bad.validate().is_err())?;
    bad=image.clone();bad.shape[0]=23;
    check("wrong_runtime_shape_rejected",bad.validate().is_err())?;
    bad=image.clone();bad.gpu_steps_taken=1;
    check("gpu_step_history_rejected",bad.validate().is_err())?;
    bad=image.clone();bad.telemetry.history=vec![[0;32];65];
    check("history_bound_checked_before_restore",bad.restore_into(&mut target).is_err())?;
    let oversized=serde_json::to_vec(&bad).map_err(|e|e.to_string())?;
    check("wire_history_over64_rejected_during_decode",serde_json::from_slice::<FieldRuntimeV1>(&oversized).is_err())?;
    let mut malformed=serde_json::to_value(&image).map_err(|e|e.to_string())?;
    malformed["telemetry"]["history"][0]=json!([0,1]);
    check("wire_history_width_must_be_exact32",serde_json::from_value::<FieldRuntimeV1>(malformed).is_err())?;
    let mut malformed=serde_json::to_value(&image).map_err(|e|e.to_string())?;
    malformed["surplus"]=json!(1);
    check("unknown_sidecar_fields_rejected",serde_json::from_value::<FieldRuntimeV1>(malformed).is_err())?;
    let mut unsupported=original.clone();unsupported.nca.compose_gain=0.125;
    check("compose_rejected_without_operator_reset",FieldRuntimeV1::export(&unsupported).is_err()&&unsupported.nca.compose_gain==0.125)?;
    unsupported=original.clone();unsupported.nca.frozen_fire_rolls=Some(vec![0.5;576]);
    check("frozen_fire_mask_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    unsupported=original.clone();unsupported.nca.percept_kernels=Array3::zeros((1,3,3));
    check("programmed_perception_kernels_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    unsupported=original.clone();unsupported.nca.percept_scales=vec![1.0];
    check("programmed_perception_scales_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    unsupported=original.clone();unsupported.nca.gpu_seeds=Some(vec![1;576]);
    check("gpu_seed_runtime_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    unsupported=original.clone();unsupported.nca.gpu_steps_taken=1;
    check("live_gpu_use_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    unsupported=original.clone();unsupported.nca.height=23;
    check("target_physical_shape_rejected_before_restore",image.restore_into(&mut unsupported).is_err())?;
    unsupported=original.clone();unsupported.nca.perception_w[[0,0]]=f32::NAN;
    check("nonfinite_persisted_operator_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    unsupported=original.clone();unsupported.forward_model.actual_history.push_back(Array1::zeros(31));
    check("live_history_width_rejected",FieldRuntimeV1::export(&unsupported).is_err())?;
    let src=include_str!("field_restart.rs");
    check("inactive_authority_guard_and_no_authority_mint_source",
        src.contains("!f.action_owner().is_bound()") && !src.contains(&[".", "mint", "("].concat()))?;
    Ok(json!({"schema":"FieldRuntimeRestartFixturesV1","passed":checks.len(),"failed":0,
        "checks":checks,"synthetic_only":true,"native_calls":0,"new_owners":0,
        "authority_minted":false,"nonzero_forward_history":true}))
}
