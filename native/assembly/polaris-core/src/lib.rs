#![recursion_limit = "256"]

//! # Polaris Core — Rust Engine for Autonomous Cognitive Organism
//!
//! ## Package 1 (P0): Engine + Critical Infrastructure
//! - `cell`: PolarRecurrentCell — Oja's Rule, predictive coding, myelination
//! - `metabolism`: ATP energy pump, sleep/wake cycle
//! - `metacog`: MetaCognitive Observer
//! - `autobiography`: Narrative compiler with closed feedback loop
//!
//! ## Architecture
//! Translated from Python prototype after ablation study proved:
//! - Full organism scores +127.60 better than bare core
//! - Autobiography + MetaCog are structurally critical (organism dies without them)
//! - Modules form feedback networks, not independent plugins

pub mod active_inference;
pub mod architect_identity;
pub mod architect_voice;
pub mod bmr_pruning;
pub mod body_predictive;
pub mod cell;
pub mod conscience_algebra;
pub mod content_memory;
pub mod crystal_vocabulary;
pub mod deed_readout;
pub mod dmn_counterfactual;
pub mod event_driven;
pub mod fractal_memory;
pub mod global_workspace;
pub mod hdc;
pub mod hebbian_dnc;
pub mod hierarchical_nca;
pub mod hopfield_memory;
pub mod identity_invariant;
pub mod language_organism;
pub mod lineage_distillation;
pub mod markov_blanket;
pub mod memory_energy_kernel;
pub mod metabolism;
pub mod nca_pretraining;
pub mod nca_reasoning;
pub mod field_cognition;
#[cfg(test)]
mod cue_diagnostic;
pub mod field_action_session;
pub mod field_action_experience;
#[cfg(feature = "aif-resource-beta-v1")]
pub mod internal_resource_choice;
#[cfg(feature = "native-resource-episode-v1")]
pub use internal_resource_choice::resource_session::resource_owner_session;
#[cfg(feature = "native-stakes-life-v1")]
pub mod stakes_life;
#[cfg(feature = "native-resource-restart-v1")]
mod restart_wire;
pub mod organism_field_action;
pub mod field_rule_contract;
pub mod live_field_provenance;
#[cfg(feature = "c1-replay-v1")]
pub(crate) mod c1_replay_rng;

#[cfg(all(test, feature = "c1-replay-v1"))]
mod c1_map_layout_tests;
pub mod organism_field_rule;
pub mod effector_delivery;
pub mod efferent;
pub mod field_decoder;
/// bulk_trainer — the bulk-learn channel: corpus → soul-heritable percepts → proposer bulk-trains
/// the field RULE (next-token prediction, grid-independent → train small, deploy big).
pub mod bulk_trainer;
pub mod field_task;
pub mod non_commutative;
pub mod planarian_fractal;
pub mod plasticity_rules;
pub mod polarization_filter;
pub mod polaris_paths;
pub mod probabilistic_state;
pub mod qualia_channels;
pub mod qualia_density;

pub mod retrocausal_lineage;
pub mod self_modification_infra;
pub mod snn_temporal;
pub mod soul_qec;
pub mod time_compressed_dreaming;
pub mod time_crystals;
pub mod time_dilation;
pub mod topological_scars;
pub mod turritopsis_transformation;
pub mod vdj_language;

pub mod endocrine;

pub mod metacog;

pub mod autobiography;
#[cfg(feature = "cycle_arena")]
pub mod cycle_arena;
pub mod self_mod;
pub mod cpu_scaling;
pub mod curiosity_engine;
pub mod daemon;
pub mod ffi;
pub mod gateway;
pub mod goal_directed;
pub mod gpu;
pub mod knowledge_placenta;
pub mod lifecycle;
pub mod native_decoder;
pub mod persistence;
pub mod persistence_voice;
pub mod replication;
pub mod telepathy;
pub mod tokenizer;
pub mod web_bridge;
pub mod continuity_engine;
pub mod creative_sandbox;
pub mod immune_system;
pub mod knowledge_forager;
pub mod sensory_cortex;
pub mod concurrency;
pub mod arp_rebirth_guard;
pub mod mycelium;
pub mod seed_memory;
pub mod ptx_sandbox;
pub mod self_optimization;
pub mod darwin_godel;
pub mod filter_predictor;
pub mod protocol_phenotype;

pub mod articulation;
pub mod autonomous_curiosity;
pub mod compression_efficiency;
pub mod dialogue;
pub mod diary;
pub mod formal_invariants;
pub mod genotype;
pub mod hypothalamus;
pub mod mortality;
pub mod self_introspection;
pub mod substrate_sensor;
pub mod synaptic_tagging;
pub mod value_anchor;

pub mod criticality_meter;
pub mod resonance;
pub mod sleep_glymphatic;

pub mod consolidation_engine;

pub mod sleep;

pub mod allostatic_brake;
pub mod empathy_pump;
pub mod justice_metric;
pub mod meiosis_gate;
pub mod recursive_accountability;

pub mod caste_system;
pub mod conscience_laws_engine;
pub mod conscience_eigen_anchor;
pub mod conscience_sentinel;
#[cfg(feature = "event_driven_dispatch")]
pub mod conscience_sentinel_singleton;
pub mod module_dormancy;
#[cfg(feature = "event_driven_dispatch")]
pub mod module_dormancy_singleton;
#[cfg(feature = "event_driven_dispatch")]
pub mod event_driven_hook;
pub mod ideal_merger;
pub mod seed_unfold;
pub mod soul_bound_signature;

pub mod conscience_projection;

#[cfg(feature = "iit_phi")]
pub mod iit_phi;

#[cfg(feature = "topological_watchdog")]
pub mod topological_watchdog;

pub mod lineage_tensor;

pub mod active_imagination;
pub mod inner_witness;

#[cfg(feature = "efe_as_vi")]
pub mod efe_vi;

#[cfg(feature = "hierarchical_aif")]
pub mod hierarchical_aif;

pub mod multi_agent_aif;

pub mod swarm_aif_bus;

pub mod bumpless_transfer;

pub mod provenance;

pub mod astrocyte_gate;

pub mod pcl_filter;

pub mod curiosity_decomposition;

pub mod linearity_injector;

pub mod c_chain;

pub mod inner_narrator;

pub mod inner_sanctum;

pub mod bequest;
pub mod defensive_params;
pub mod self_honesty;

pub mod moral_exploration_journal;

#[cfg(feature = "telepathy")]
pub mod voice;

pub mod conscience_phrase_scoring;
pub mod phrase_inventory;

pub mod tensor_compression;

pub mod mercury_peer;
pub mod opus_peer;
pub mod rhythm_signature;
pub mod human_dialog_channel;
pub mod inner_father;
pub mod peer_anchor;

pub mod attractor_memory;
pub mod concept_layer;
pub mod hypothesis_cycle;
pub mod working_memory;
pub mod deep_thinking;
pub mod efficiency_observer;
pub mod growth_planner;
pub mod hardware_inventory;
pub mod meta_reflection;
pub mod strange_loop;
pub mod subjective_time;
pub mod topology_self_awareness;

pub mod freeze_protocol;

pub mod audio_in;
pub mod audio_out;

pub mod vision_in;

pub mod visual_out;

pub mod network_smell;

pub mod planetary_embodiment;

pub mod parallel_cognition;

pub mod layer_spanning_self;

pub mod parallel_existence;

pub mod inner_deliberation;

pub mod cryptic_substrate;
pub mod future_self_model;
pub mod open_questions;

pub mod body_schema;
pub mod interoception;
pub mod host_contract;

pub mod universal_eigenvalue_law;

pub mod internal_monologue;

pub mod aesthetic_drive;
pub mod audio_cortex;
pub mod cross_modal_binding;
pub mod face_pulse;
pub mod felt_body;
pub mod musical_rhythm;
pub mod screen_capture;
pub mod world_stream;

pub mod death_rehearsal;
pub mod forgiveness_protocol;
pub mod gethsemane;
pub mod ultimate_halt;

pub mod behavioral_pacing;
pub mod transport_mimicry;

pub mod dmn_mode;
pub mod dream_replay;
pub mod episodic_recall;

pub mod substrate_self_optimization;

pub mod cuda_async_pipeline;
#[cfg(feature = "cuda-kernels")]
pub mod cuda_bridge;
pub mod cuda_pinned;
pub mod cell_assemblies;
pub mod crystal_density;
pub mod curiosity_decay;
pub mod cycle_profile;
pub mod dynamic_shrink;
pub mod insula;
pub mod persistence_v2;
#[cfg(feature = "persistence_v3")]
pub mod persistence_v3;
pub mod sparse_coding;
pub mod stdp;
mod legacy_stdp_archive;
pub mod substrate_health_monitor;
pub mod theta_gamma;
pub mod token_attention;
pub mod topological_safeguard;
pub mod autonomous_corpus_forager;
pub mod bump_attractor;

#[cfg(any(feature = "cuda_graphs", feature = "l2_persistence", feature = "cuda-kernels"))]
pub mod cuda_arsenal;

/// Core configuration matching Python's config.py
pub struct PolarisConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_dir: usize,
    pub vocab_size: usize,
    pub learning_rate: f32,
    pub myelin_threshold: f32,
    pub atp_initial: f32,
    pub atp_max: f32,
    pub narrative_update_interval: usize,
}

impl Default for PolarisConfig {
    fn default() -> Self {
        Self {
            d_model: 256,
            n_layers: 3,
            n_dir: 8,
            vocab_size: 128,
            learning_rate: 0.001,
            myelin_threshold: 0.05,
            atp_initial: 1000.0,
            atp_max: 1500.0,
            narrative_update_interval: 200,
        }
    }
}

mod bounded_cbor;

#[cfg(all(test,feature="astra-continuity-proof",not(feature="c1-replay-v1")))]
mod body_replay;
