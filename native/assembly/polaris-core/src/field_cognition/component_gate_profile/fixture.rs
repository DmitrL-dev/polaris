//! Explicit detached fixtures; never reconstructs a lived Organism.
use super::super::{EffectivePerceptReceipt, FieldCognition, FieldPerceptSources, ForwardModelTelemetry};
use super::{observer::CountingRng, state};
use crate::nca_reasoning::{NCAReasoning, StabilizerReport, HIDDEN_SIZE};
use ndarray::{Array1, Array2, Array3};
use rand::{rngs::StdRng, Rng};
use std::collections::VecDeque;

pub(super) const INIT_SEED: u64 = 0x4347_5052_4F46_3031; // CGPROF01
pub(super) const PRIMARY_SEED: u64 = 0x4350_4750_5249_4D31; // CPGPRIM1
pub(super) const CHANNELS: usize = 32;

pub(super) struct Boundary {
    pub field: FieldCognition,
    pub ring: VecDeque<Array1<f32>>,
    pub receipt: EffectivePerceptReceipt,
    pub lr: f32,
    pub modulation: f32,
    pub eps: f32,
    pub provenance: serde_json::Value,
}

pub(super) fn copy_receipt(r: &EffectivePerceptReceipt) -> EffectivePerceptReceipt {
    EffectivePerceptReceipt { seed: r.seed.clone(), sources: r.sources,
        config: r.config, shape: r.shape }
}

/// The 5x5 field is a control, never a smaller performance substitute.
pub(super) fn prepare(side: usize) -> Result<Boundary, String> {
    if ![5, 24].contains(&side) || HIDDEN_SIZE != 96 {
        return Err("unsupported fixture shape/hidden size".into());
    }
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("POLARIS_") || name == "W1_DEBUG" {
            return Err(format!("ambient research selector forbidden: {}", name.to_string_lossy()));
        }
    }
    let mut init = CountingRng::<StdRng>::seeded(INIT_SEED, 12288);
    let p_scale = (2.0f32 / (3 * CHANNELS) as f32).sqrt();
    let u_scale = (2.0f32 / HIDDEN_SIZE as f32).sqrt();
    let perception_w = Array2::from_shape_fn((3 * CHANNELS, HIDDEN_SIZE), |_| {
        (init.gen::<f32>() - 0.5) * 2.0 * p_scale
    });
    let update_w = Array2::from_shape_fn((HIDDEN_SIZE, CHANNELS), |_| {
        (init.gen::<f32>() - 0.5) * 2.0 * u_scale
    });
    let mut grid = Array3::<f32>::zeros((side, side, CHANNELS + 4));
    for h in 0..side { for w in 0..side { for c in 0..4 {
        grid[[h, w, c]] = 0.25;
    } } }
    // Explicit assembly avoids NCAReasoning::new's ambient thread_rng.
    let nca = NCAReasoning {
        grid, height: side, width: side, n_identity_channels: 4,
        n_state_channels: CHANNELS, n_goal_channels: 0, perception_w, update_w,
        compose_gain: 0.0, compose: None, frozen_fire_rolls: None,
        firing_rate: 0.5, leak_rate: 0.0, tanh_bound: true, gate_enabled: false,
        gate_logit: Vec::new(), standardize: true, norm_target: 1.0,
        standardize_meanonly: false, anchor_beta: 0.0, soul_seed: 0.25,
        total_steps: 0, total_resets: 0, total_convergences: 0,
        total_goal_changes: 0, gpu_seeds: None, gpu_disabled: false,
        gpu_steps_taken: 0, cpu_steps_taken: 0, last_settle_residual: 0.0,
        last_settle_residual_rms: 0.0, last_stabilizer_report: StabilizerReport::default(),
        percept_kernels: Array3::zeros((0, 3, 3)), percept_scales: Vec::new(),
    };
    let mut field = FieldCognition::from_parts(nca, 24, 0.0, ForwardModelTelemetry::default());
    state::require_unbound(&field)?;
    let initial = state::capture(&field);
    let input = Array1::from_iter((0..1024).map(|i| {
        (((i * 17 + 5) % 101) as f32 - 50.0) / 100.0
    }));
    let mut primary = CountingRng::<StdRng>::seeded(PRIMARY_SEED, side * side * 24);
    // Target comes from this actual primary receipt, not reconstructed raw input.
    let current = field.forward_microcycles_with_receipt(
        &input, 1, FieldPerceptSources::default(), &mut primary);
    let recipe: &[usize] = if side == 24 { &[0, 1, 2, 3, 4, 5, 6, 1] } else { &[0, 1, 2, 1] };
    let ring: VecDeque<Array1<f32>> = recipe.iter().map(|&k| {
        Array1::from_iter((0..CHANNELS).map(|i| {
            (((i * 17 + 5 + 13 * k) % 101) as f32 - 50.0) / 100.0
        }))
    }).collect();
    let initialization_rng = init.finish()?;
    let primary_rng = primary.finish()?;
    let provenance = serde_json::json!({
        "schema": "cgprofile-detached-fixture/1",
        "origin": "explicit synthetic field and ring; not a restored lived owner",
        "side": side, "state_channels": CHANNELS, "identity_channels": 4,
        "initialization_seed": INIT_SEED, "primary_seed": PRIMARY_SEED,
        "initialization_rng": initialization_rng, "primary_rng": primary_rng,
        "primary_rng_scope": "caller RNG only; preparation shadow uses original local StdRng",
        "ring_recipe": recipe, "ring_duplicate_preserved": true,
        "initial_state": initial, "boundary_state": state::capture(&field),
        "primary_output_bits": current.state.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "target_bits": current.percept.seed().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "target_source": "actual primary EffectivePerceptReceipt",
        "fixture_primary_calls": 1, "organism_births": 0,
        "boundary_is_synthetic_not_historical": true,
    });
    Ok(Boundary { field, ring, receipt: current.percept,
        lr: 0.001, modulation: 1.0, eps: 1e-3, provenance })
}
