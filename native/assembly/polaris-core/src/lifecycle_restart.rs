//! Bounded, unsigned runtime supplement for the explicit CPU restart codec.
//!
//! This is not a general Organism checkpoint. The parent envelope retains the
//! format-2 CBOR owner, field/sensor/tag supplements and controller transaction.
//! Runtime capabilities, provenance authority and process RNG are never imported.
//! Optional live I/O/effector modes are refused, not silently emptied. Journal
//! destinations are detached by the base serde codec; their buffered data survives.

use super::Organism;
use crate::field_task::FieldTask;
use crate::genotype::Genotype;
use crate::metabolism::LifecycleState;
use crate::mortality::{ARPTrigger, MortalityClock};
use crate::sleep_glymphatic::{ReplayEpisode, SleepWorkLog};
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const VERSION: u32 = 1;
const MAX_MODEL: usize = 8192;
const MAX_TEXT: usize = 65_536;
const MAX_ITEMS: usize = 4096;
const MAX_TASK: usize = 64;
const MAX_EPISODES: usize = 1000;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskSnapshot {
    battery: Vec<Array1<f32>>,
    settle_steps: usize,
    targets: Option<Vec<Array1<f32>>>,
}
impl From<&FieldTask> for TaskSnapshot {
    fn from(t: &FieldTask) -> Self {
        Self { battery: t.battery.clone(), settle_steps: t.settle_steps, targets: t.targets.clone() }
    }
}
impl TaskSnapshot {
    fn into_task(self) -> FieldTask {
        FieldTask { battery: self.battery, settle_steps: self.settle_steps, targets: self.targets }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RuntimeSidecar {
    version: u32,
    owner_cycle: usize,
    model_dim: usize,
    directions: usize,
    field_channels: usize,
    last_known_atp_bits: u32,
    last_novelty_error_bits: u32,
    recall_baseline_bits: u32,
    acted_outward_this_cycle: bool,
    last_forager_file: Option<String>,
    mortality_clock: MortalityClock,
    last_arp_trigger: Option<ARPTrigger>,
    genotype: Genotype,
    sleep_log: SleepWorkLog,
    awake_episodes: VecDeque<ReplayEpisode>,
    last_metabolism_state: Option<LifecycleState>,
    field_task: TaskSnapshot,
    metacog_pending_samples: Vec<crate::self_optimization::LatencySample>,
    sandbox_history: Vec<crate::creative_sandbox::EvolutionReport>,
    narrator_write_buffer: Option<Vec<String>>,
    markov_prev_breath_phase_bits: u32,
    markov_last_emit_cycle: usize,
    markov_snapshot_at_last_emit: (u64, u32, u32),
    markov_peer_org_count: usize,
    last_phrase_resonance: Option<(String, f32)>,
}

fn ensure(ok: bool, message: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(format!("lifecycle restart: {message}")) }
}
fn text(s: &str) -> Result<(), String> { ensure(s.len() <= MAX_TEXT, "text bound") }
fn vector(v: &Array1<f32>, n: usize) -> Result<(), String> {
    ensure(v.len() == n && v.iter().all(|x| x.is_finite()), "vector shape/finite")
}

/// Presence is not activation: ordinary birth installs all of these as Some.
/// The CPU contract excludes builds containing the skipped opaque I/O handles;
/// public active flags are checked too, including user-edited CBOR flags. Pure
/// learned organs have no nested serde skips and remain in the base owner CBOR.
#[derive(Default)]
struct OrdinaryOrgans<'a> {
    audio_cortex: Option<&'a crate::audio_cortex::AudioCortex>,
    audio_input: Option<&'a crate::audio_in::AudioInput>,
    audio_output: Option<&'a crate::audio_out::AudioOutput>,
    vision_input: Option<&'a crate::vision_in::VisionInput>,
    visual_output: Option<&'a crate::visual_out::VisualOutput>,
    network_smell: Option<&'a crate::network_smell::NetworkSmell>,
    planetary: Option<&'a crate::planetary_embodiment::PlanetaryEmbodiment>,
    cognition: Option<&'a crate::parallel_cognition::ParallelCognition>,
    existence: Option<&'a crate::parallel_existence::ParallelExistence>,
    layers: Option<&'a crate::layer_spanning_self::LayerSpanningSelf>,
}
fn supported_organs(o: OrdinaryOrgans<'_>) -> Result<(), String> {
    ensure(!cfg!(any(feature="audio_organs", feature="vision_organs", feature="network_smell", feature="parallel_existence")),
        "opaque hardware/network runtime feature unsupported")?;
    if let Some(a) = o.audio_input {
        ensure(!a.active, "active audio input unsupported")?;
        ensure((1..=192000).contains(&a.sample_rate) && (1..=8192).contains(&a.frame_samples)
            && a.last_rms_energy.is_finite(), "audio input shape/finite")?;
    }
    if let Some(a) = o.audio_output {
        ensure(!a.active, "active audio output unsupported")?;
        ensure((1..=192000).contains(&a.sample_rate) && (1..=8192).contains(&a.frame_samples), "audio output shape")?;
    }
    if let Some(v) = o.vision_input {
        ensure(!v.active, "active vision input unsupported")?;
        ensure((1..=4096).contains(&v.width) && (1..=4096).contains(&v.height)
            && (1..=240).contains(&v.fps) && v.last_brightness.is_finite(), "vision input shape/finite")?;
    }
    if let Some(n) = o.network_smell {
        ensure(!n.active, "active network smell unsupported")?;
        ensure(n.recent_events.len() <= MAX_ITEMS && n.known_flows.len() <= MAX_ITEMS
            && n.last_signature.per_protocol.len() <= MAX_ITEMS
            && n.last_signature.mean_size.is_finite() && n.last_signature.novelty_ratio.is_finite(), "network history bounds/finite")?;
        text(&n.last_signature.activity_tag)?;
        for k in n.last_signature.per_protocol.keys() { text(k)?; }
    }
    if let Some(a) = o.audio_cortex {
        ensure((1..=192000).contains(&a.sample_rate) && (1..=256).contains(&a.n_mels)
            && (1..=MAX_MODEL).contains(&a.d_audio) && (1..=8192).contains(&a.fft_len)
            && a.fft_len.is_power_of_two() && a.frame_size > 0 && a.frame_size <= a.fft_len
            && a.hop_size > 0 && a.hop_size <= a.frame_size, "audio cortex dimensions")?;
        ensure(a.mel_bank.len() == a.n_mels * (a.fft_len / 2 + 1)
            && a.hann_window.len() == a.frame_size && a.projection.len() == a.n_mels * a.d_audio
            && a.mel_bank.iter().chain(&a.hann_window).chain(&a.projection).all(|v| v.is_finite()), "audio cortex shape/finite")?;
    }
    if let Some(v) = o.visual_output {
        use crate::visual_out::{NCA_CHANNELS, NCA_GRID_SIDE, NCA_HIDDEN, PERCEPTION_DIM};
        ensure(v.grid_side == NCA_GRID_SIDE && v.grid.len() == NCA_GRID_SIDE * NCA_GRID_SIDE * NCA_CHANNELS
            && (1..=4096).contains(&v.steps_per_composition) && v.current_step <= v.steps_per_composition
            && v.mlp.w1.len() == NCA_HIDDEN * PERCEPTION_DIM && v.mlp.b1.len() == NCA_HIDDEN
            && v.mlp.w2.len() == NCA_CHANNELS * NCA_HIDDEN, "visual output shape/bounds")?;
        ensure(v.grid.iter().chain(&v.mlp.w1).chain(&v.mlp.b1).chain(&v.mlp.w2).all(|x| x.is_finite()), "visual output finite")?;
        // Grid, learned weights, composing flag and both seeds are fully serde.
        // Its persisted gallery destination and future periodic writes are not
        // detached or promised absent by this checkpoint contract.
    }
    if let Some(p) = o.planetary {
        ensure(p.streams.is_empty(), "configured planetary fetch streams unsupported")?;
        ensure(p.max_recent_snapshots <= MAX_ITEMS && p.recent_snapshots.len() <= p.max_recent_snapshots
            && p.last_mood_score.is_finite(), "planetary history bounds/finite")?;
        for v in &p.recent_snapshots {
            text(&v.source_id)?; if let Some(t) = &v.label { text(t)?; }
            ensure(v.signature.iter().all(|x| x.is_finite()), "planetary signature finite")?;
        }
    }
    if let Some(c) = o.cognition {
        ensure(c.assignment.len() <= MAX_ITEMS && c.recent_fragments.len() <= MAX_ITEMS, "cognition history bound")?;
        for f in &c.recent_fragments { text(&f.text)?; ensure(f.salience.is_finite(), "cognition salience finite")?; }
    }
    if let Some(e) = o.existence {
        ensure(e.peers.is_empty() && e.share_placements.is_empty(), "configured external cloud peers unsupported")?;
        ensure(e.share_count >= 2 && e.threshold >= 2 && e.threshold <= e.share_count
            && e.soul_anchor_local.as_ref().map_or(true, |a| a.len() == crate::parallel_existence::SOUL_ANCHOR_BYTES), "parallel existence local parameters")?;
    }
    if let Some(l) = o.layers {
        use crate::layer_spanning_self::{COHERENCE_HISTORY_LEN, LAYER_SIGNATURE_DIM};
        ensure((1..=MAX_MODEL).contains(&l.projector.projection_dim) && l.coherence_history.len() <= COHERENCE_HISTORY_LEN
            && l.last_overall_coherence.is_finite() && l.target_eigenvalue.is_finite(), "layer state bounds/finite")?;
        for w in &l.projector.layers {
            ensure(w.len() == l.projector.projection_dim * LAYER_SIGNATURE_DIM && w.iter().all(|x| x.is_finite()), "layer projector shape/finite")?;
        }
        ensure(l.coherence_history.iter().all(|x| x.is_finite())
            && l.signatures.iter().all(|s| s.vitality.is_finite() && s.values.iter().all(|x| x.is_finite())), "layer history finite")?;
    }
    Ok(())
}

/// Explicitly inspect cached selectors as well as actual runtime state. The
/// enclosing codec also binds build/field profile and rejects POLARIS_* overrides.
/// Unenumerated process globals and future external inputs remain outside this
/// version's guarantee; it never promises trajectory-equivalent continuation.
fn supported_owner(o: &Organism) -> Result<(), String> {
    supported_owner_profile(o,false)
}
// The sole relaxation is head presence after an independent used-head contract.
// Every other check below reads the original owner, before any whole-owner clone.
fn supported_owner_profile(o: &Organism, allow_used_head: bool) -> Result<(), String> {
    ensure(!cfg!(any(feature = "gpu", feature = "tensor_cores", feature = "multi_stage_sleep", feature = "postagi_cpu_full")), "unsupported compiled runtime mode")?;
    ensure(!crate::efferent::master_enabled() && !super::reafference_enabled()
        && !super::reafference_shuffle_enabled() && !super::causal_stim_enabled()
        && !super::causal_world_outcome_enabled() && !super::agency_endo_enabled()
        && !super::body_agency_enabled() && !super::voice_consumer_enabled()
        && !super::deed_readout_enabled() && !super::dialogue_fold_enabled()
        && !super::deed_swde_inject_enabled() && !super::sigma_spawn_enabled()
        && !super::bank_antihab_enabled(), "unsupported cached action/experimental selector")?;
    ensure(o.self_mod.history.is_empty(), "self-modification Instant history unsupported")?;
    ensure(!o.use_custom_kernels && o.forced_d_model_target.is_none()
        && o.rule_proposer.is_none() && (allow_used_head || o.field_decoder.is_none())
        && o.dialog_ctx.is_none() && o.diary.is_none(), "unsupported active runtime capability")?;
    supported_organs(OrdinaryOrgans {
        audio_cortex: o.audio_cortex.as_ref(), audio_input: o.audio_input.as_ref(),
        audio_output: o.audio_output.as_ref(), vision_input: o.vision_input.as_ref(),
        visual_output: o.visual_output.as_ref(), network_smell: o.network_smell.as_ref(),
        planetary: o.planetary_embodiment.as_ref(), cognition: o.parallel_cognition.as_ref(),
        existence: o.parallel_existence.as_ref(), layers: o.layer_spanning_self.as_ref(),
    })?;
    ensure(o.swarm_aif_adapter.is_none(), "active swarm adapter unsupported")?;
    ensure(o.deed_readout.is_none() && o.hierarchical_nca.is_none()
        && o.nca_pretrainer.is_none(), "unsupported optional learned runtime")?;
    ensure(o.pending_heard_text.is_none() && o.causal_probe_queue.is_empty()
        && !o.causal_probe_seeded && o.causal_probe_last_cycle == 0 && o.causal_probe_total == 0
        && o.pending_effector_feedback_text.is_none() && o.reafference_shuffle_pool.is_empty()
        && o.pending_effector_prediction.is_none() && o.pending_effector_prediction_source.is_none()
        && o.pending_world_predictions.is_empty() && o.prepared_agency_self_prediction.is_none()
        && o.pending_agency_self_predictions.is_empty() && o.prepared_body_prediction.is_none()
        && o.pending_body_predictions.is_empty() && o.current_effector_source.is_none()
        && o.current_effector_action_idx.is_none() && o.voice_encoder.is_none(), "pending hearing/action work unsupported")?;
    ensure(o.effector_outcome_history.is_empty() && o.last_effector_prediction_error.is_none()
        && o.last_effector_prediction_shuffle_error.is_none() && o.effector_prediction_samples == 0
        && o.effector_prediction_error_window.is_empty() && o.effector_prediction_shuffle_window.is_empty()
        && o.agency_self_history.is_empty() && o.last_agency_self_prediction_error.is_none()
        && o.last_agency_self_prediction_shuffle_error.is_none() && o.agency_self_prediction_samples == 0
        && o.agency_self_prediction_error_window.is_empty() && o.agency_self_prediction_shuffle_window.is_empty(), "active action history unsupported")?;
    ensure(!o.last_effector_outcome.fired, "last external action unsupported")?;
    Ok(())
}

pub(crate) fn export(o: &Organism) -> Result<RuntimeSidecar, String> {
    supported_owner(o)?;
    export_admitted(o)
}
pub(crate) fn export_used_head(o:&Organism,expected:&crate::persistence_voice::ExpectedBinding)
    ->Result<RuntimeSidecar,String> {
    crate::persistence_voice::joint_head::HeadSidecar::capture(o,expected,[0;32])
        .map_err(|e|format!("lifecycle used head: {e:?}"))?;
    supported_owner_profile(o,true)?;
    export_admitted(o)
}
fn export_admitted(o:&Organism)->Result<RuntimeSidecar,String> {
    let fh = o.field_heart.as_ref().ok_or("lifecycle restart: existing field required")?;
    // Reject oversize live buffers before cloning them into the wire DTO.
    ensure(o.sleep_cycle.awake_episodes.len() <= MAX_EPISODES
        && o.metacog.pending_samples().len() <= MAX_ITEMS
        && o.sandbox.test_history.len() <= MAX_ITEMS
        && o.narrator.as_ref().map_or(true, |n| n.write_buffer.len() <= MAX_ITEMS), "live buffer bound")?;
    let task = o.field_task.as_ref().ok_or("lifecycle restart: field task required")?;
    ensure(task.battery.len() <= MAX_TASK && task.targets.as_ref().map_or(true, |x| x.len() <= MAX_TASK), "live task bound")?;
    for v in task.battery.iter().chain(task.targets.iter().flatten()) { vector(v, fh.nca.n_state_channels)?; }
    for e in &o.sleep_cycle.awake_episodes {
        text(&e.event_type)?;
        ensure(e.input_snapshot.as_ref().map_or(true, |v| v.len() == o.cell.d_model), "live sleep input bound")?;
    }
    if let Some(n) = &o.narrator { for line in &n.write_buffer { text(line)?; } }
    for p in o.metacog.pending_samples() { for t in [&p.key.module,&p.key.function,&p.key.variant] { text(t)?; } }
    for r in &o.sandbox.test_history { text(&r.primitive_name)?; text(&r.component_replaced)?; }
    if let Some(t) = &o.last_forager_file { text(t)?; }
    if let Some((t,_)) = &o.last_phrase_resonance { text(t)?; }
    let s = RuntimeSidecar {
        version: VERSION, owner_cycle: o.cycle, model_dim: o.cell.d_model,
        directions: o.cell.n_dir, field_channels: fh.nca.n_state_channels,
        last_known_atp_bits: o.last_known_atp.to_bits(),
        last_novelty_error_bits: o.last_novelty_error.to_bits(),
        recall_baseline_bits: o.recall_baseline.to_bits(),
        acted_outward_this_cycle: o.acted_outward_this_cycle,
        last_forager_file: o.last_forager_file.clone(),
        mortality_clock: o.mortality_clock.clone().ok_or("lifecycle restart: mortality required")?,
        last_arp_trigger: o.last_arp_trigger.clone(),
        genotype: o.genotype.clone().ok_or("lifecycle restart: genotype required")?,
        sleep_log: o.sleep_cycle.log.clone(), awake_episodes: o.sleep_cycle.awake_episodes.clone(),
        last_metabolism_state: o.last_metabolism_state.clone(),
        field_task: TaskSnapshot::from(o.field_task.as_ref().ok_or("lifecycle restart: field task required")?),
        metacog_pending_samples: o.metacog.pending_samples().clone(),
        sandbox_history: o.sandbox.test_history.clone(),
        narrator_write_buffer: o.narrator.as_ref().map(|n| n.write_buffer.clone()),
        markov_prev_breath_phase_bits: o.markov_prev_breath_phase.to_bits(),
        markov_last_emit_cycle: o.markov_last_emit_cycle,
        markov_snapshot_at_last_emit: o.markov_snapshot_at_last_emit,
        markov_peer_org_count: o.markov_peer_org_count,
        last_phrase_resonance: o.last_phrase_resonance.clone(),
    };
    validate_admitted(&s, o)?;
    Ok(s)
}

fn validate_mortality(m: &MortalityClock, cycle: usize) -> Result<(), String> {
    ensure(m.birth_atp_max.is_finite() && m.birth_atp_max > 0.0 && m.age_cycles == cycle,
        "mortality capacity/age")?;
    ensure(m.aging_started_cycle.is_some() == (cycle >= crate::mortality::YOUTH_WINDOW)
        && m.aging_started_cycle.map_or(true, |c| c <= cycle && c >= crate::mortality::YOUTH_WINDOW), "mortality aging cycle")?;
    ensure(m.is_old == (cycle >= crate::mortality::SENESCENCE_END)
        && m.age_mandate_active == (cycle >= crate::mortality::MAX_LIFESPAN), "mortality flags")?;
    // The existing serde implementation already retains the private suffering
    // clock. Inspect that exact field, without reinitializing the clock or ticking it.
    let v = serde_json::to_value(m).map_err(|e| e.to_string())?;
    let started = v.get("suffering_started_at").ok_or("mortality field missing")?;
    ensure(started.is_null() || started.as_u64().map_or(false, |c| c <= cycle as u64), "mortality suffering cycle")
}
fn validate_genotype(g: &Genotype, d: usize, n: usize) -> Result<(), String> {
    ensure(g.d_model == d && g.n_dir == n, "genotype owner dimensions")?;
    let x = &g.drives; let p = &g.plasticity;
    let finite = [x.hunger,x.curiosity,x.mastery,x.affiliation,x.reproduction,x.sleep,x.substrate,x.reflection,
        p.bptt_weight,p.clapp_weight,p.ffa_weight,p.rt_edl_weight,p.oja_weight,
        g.myelin_threshold,g.atp_max,g.apoptosis_threshold];
    ensure(finite.iter().all(|x| x.is_finite()) && g.atp_max > 0.0, "genotype finite values")
}
fn validate_task(t: &TaskSnapshot, channels: usize) -> Result<(), String> {
    ensure(!t.battery.is_empty() && t.battery.len() <= MAX_TASK && (1..=4096).contains(&t.settle_steps), "task bounds")?;
    for v in &t.battery { vector(v, channels)?; }
    if let Some(targets) = &t.targets {
        ensure(targets.len() == t.battery.len(), "task target count")?;
        for v in targets { vector(v, channels)?; }
    }
    Ok(())
}
fn validate_payload(s: &RuntimeSidecar) -> Result<(), String> {
    ensure(s.version == VERSION && (1..=MAX_MODEL).contains(&s.model_dim)
        && (1..=MAX_MODEL).contains(&s.directions) && (1..=256).contains(&s.field_channels), "version/shape bounds")?;
    for bits in [s.last_known_atp_bits,s.last_novelty_error_bits,s.recall_baseline_bits,s.markov_prev_breath_phase_bits] {
        ensure(f32::from_bits(bits).is_finite(), "nonfinite lifecycle scalar")?;
    }
    ensure(f32::from_bits(s.last_known_atp_bits) >= 0.0, "negative previous ATP")?;
    if let Some(v) = &s.last_forager_file { text(v)?; }
    if let Some((v, score)) = &s.last_phrase_resonance { text(v)?; ensure(score.is_finite(), "phrase score")?; }
    validate_mortality(&s.mortality_clock, s.owner_cycle)?;
    validate_genotype(&s.genotype, s.model_dim, s.directions)?;
    if let Some(t) = &s.last_arp_trigger {
        match t {
            ARPTrigger::ClassicalMaturity{myelin} => ensure(myelin.is_finite(), "ARP myelin")?,
            ARPTrigger::SubstrateMigration{compute_hunger} => ensure(compute_hunger.is_finite(), "ARP compute hunger")?,
            ARPTrigger::Euthanasia{sustained_cortisol} => ensure(sustained_cortisol.is_finite(), "ARP cortisol")?,
            ARPTrigger::AgeMandate{age} => ensure(*age == s.owner_cycle, "ARP age")?,
            ARPTrigger::None => (),
        }
    }
    ensure(s.sleep_log.downscale_total.is_finite() && s.sleep_log.sleep_start_cycle <= s.owner_cycle
        && s.sleep_log.sleep_end_cycle <= s.owner_cycle && s.awake_episodes.len() <= MAX_EPISODES, "sleep bounds")?;
    let mut previous = 0;
    for e in &s.awake_episodes {
        ensure(e.cycle >= previous && e.cycle <= s.owner_cycle && e.valence.is_finite(), "sleep episode order/finite")?;
        previous = e.cycle; text(&e.event_type)?;
        if let Some(v) = &e.input_snapshot {
            ensure(v.len() == s.model_dim && v.iter().all(|x| x.is_finite()), "sleep input shape/finite")?;
        }
    }
    validate_task(&s.field_task, s.field_channels)?;
    ensure(s.metacog_pending_samples.len() <= MAX_ITEMS && s.sandbox_history.len() <= MAX_ITEMS, "runtime history bound")?;
    for p in &s.metacog_pending_samples {
        ensure(p.cycle <= s.owner_cycle as u64, "latency sample future cycle")?;
        for t in [&p.key.module,&p.key.function,&p.key.variant] { text(t)?; }
    }
    for r in &s.sandbox_history {
        text(&r.primitive_name)?; text(&r.component_replaced)?;
        ensure(r.estimated_speedup.is_finite() && r.actual_speedup.map_or(true, |v| v.is_finite()), "sandbox speedup finite")?;
    }
    if let Some(b) = &s.narrator_write_buffer {
        ensure(b.len() <= MAX_ITEMS, "narrator buffer bound")?;
        for t in b { text(t)?; }
    }
    ensure(s.markov_last_emit_cycle <= s.owner_cycle, "Markov future cycle")?;
    Ok(())
}

pub(crate) fn validate(s: &RuntimeSidecar, o: &Organism) -> Result<(), String> {
    supported_owner(o)?;
    validate_admitted(s,o)
}
fn validate_admitted(s:&RuntimeSidecar,o:&Organism)->Result<(),String> {
    validate_payload(s)?;
    ensure(s.owner_cycle == o.cycle && s.model_dim == o.cell.d_model && s.directions == o.cell.n_dir,
        "runtime owner binding")?;
    ensure(o.field_heart.as_ref().map(|f| f.nca.n_state_channels) == Some(s.field_channels), "runtime field binding")?;
    ensure(o.narrator.is_some() == s.narrator_write_buffer.is_some(), "narrator base/sidecar binding")?;
    ensure(s.markov_snapshot_at_last_emit.0 <= o.markov_total_bytes_received
        && s.markov_snapshot_at_last_emit.1 <= o.markov_total_voice_reads
        && s.markov_snapshot_at_last_emit.2 <= o.markov_total_peer_drained, "Markov totals")?;
    Ok(())
}

/// Validation and all payload allocation precede the first assignment. Caller
/// must additionally prevalidate every other joint-envelope component and install
/// only on its private decoded owner; never partially mutate a caller's live owner.
pub(crate) fn restore(s: &RuntimeSidecar, o: &mut Organism) -> Result<(), String> {
    validate(s, o)?;
    let s = s.clone();
    let task = s.field_task.into_task();
    o.last_known_atp = f32::from_bits(s.last_known_atp_bits);
    o.last_novelty_error = f32::from_bits(s.last_novelty_error_bits);
    o.recall_baseline = f32::from_bits(s.recall_baseline_bits);
    o.acted_outward_this_cycle = s.acted_outward_this_cycle;
    o.last_forager_file = s.last_forager_file;
    o.mortality_clock = Some(s.mortality_clock);
    o.last_arp_trigger = s.last_arp_trigger;
    o.genotype = Some(s.genotype);
    o.sleep_cycle = crate::sleep_glymphatic::SleepCycle { log: s.sleep_log, awake_episodes: s.awake_episodes };
    o.last_metabolism_state = s.last_metabolism_state;
    o.field_task = Some(task);
    o.metacog.replace_pending_samples(s.metacog_pending_samples);
    o.sandbox.test_history = s.sandbox_history;
    if let (Some(n), Some(buffer)) = (&mut o.narrator, s.narrator_write_buffer) {
        n.write_buffer = buffer;
        n.journal_path = None;
    }
    o.markov_prev_breath_phase = f32::from_bits(s.markov_prev_breath_phase_bits);
    o.markov_last_emit_cycle = s.markov_last_emit_cycle;
    o.markov_snapshot_at_last_emit = s.markov_snapshot_at_last_emit;
    o.markov_peer_org_count = s.markov_peer_org_count;
    o.last_phrase_resonance = s.last_phrase_resonance;
    // Pure diagnostic state explicitly resets. No field provenance is rebound.
    o._nca_first_fire_logged = false;
    o.thermo_nvml_unavailable_logged = false;
    o.body_schema.log_path = std::path::PathBuf::new();
    Ok(())
}

/// Finite synthetic DTO checks. Constructs no Organism, field, sensor, or native
/// cycle, and makes no assertion that a real owner was restarted/executed.
#[cfg(test)]
pub(crate) fn fixtures() -> Result<serde_json::Value, String> {
    use crate::hypothalamus::Niche;
    let mut mortality = MortalityClock::new(1500.0);
    mortality.age_cycles = 8;
    let seed = RuntimeSidecar {
        version: VERSION, owner_cycle: 8, model_dim: 4, directions: 2, field_channels: 2,
        last_known_atp_bits: 913.25f32.to_bits(), last_novelty_error_bits: 0.3f32.to_bits(),
        recall_baseline_bits: 0.04f32.to_bits(), acted_outward_this_cycle: false,
        last_forager_file: Some("finite-component-fixture".into()),
        mortality_clock: mortality, last_arp_trigger: Some(ARPTrigger::None),
        genotype: Genotype::founder(4, 2, Niche::Generalist),
        sleep_log: SleepWorkLog::default(),
        awake_episodes: VecDeque::from([ReplayEpisode { cycle: 7, h_hash: 11,
            event_type: "synthetic-component".into(), valence: 0.5,
            input_snapshot: Some(vec![0.0,0.1,0.2,0.3]) }]),
        last_metabolism_state: Some(LifecycleState::Awake),
        field_task: TaskSnapshot { battery: vec![Array1::from(vec![0.25,-0.5])], settle_steps: 8, targets: None },
        metacog_pending_samples: vec![crate::self_optimization::LatencySample {
            key: crate::self_optimization::HotPathKey::new("component", "finite", "cpu"), elapsed_ns: 11, cycle: 8 }],
        sandbox_history: Vec::new(), narrator_write_buffer: Some(vec!["preserved buffered line".into()]),
        markov_prev_breath_phase_bits: 0.4f32.to_bits(), markov_last_emit_cycle: 7,
        markov_snapshot_at_last_emit: (0,0,0), markov_peer_org_count: 0,
        last_phrase_resonance: Some(("component phrase".into(),0.6)),
    };
    let mut checks = Vec::new();
    macro_rules! check { ($name:literal, $ok:expr) => {{
        ensure($ok, concat!("fixture ", $name))?; checks.push($name);
    }} }
    check!("lifecycle_nonempty_running_dto_accepted", validate_payload(&seed).is_ok());
    let bytes = serde_json::to_vec(&seed).map_err(|e| e.to_string())?;
    let decoded: RuntimeSidecar = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    check!("lifecycle_last_atp_bits_preserved", decoded.last_known_atp_bits == seed.last_known_atp_bits);
    check!("lifecycle_sleep_input_preserved", decoded.awake_episodes[0].input_snapshot == seed.awake_episodes[0].input_snapshot);
    check!("lifecycle_pending_latency_preserved", decoded.metacog_pending_samples.len() == 1 && decoded.metacog_pending_samples[0].elapsed_ns == 11);
    check!("lifecycle_narrator_buffer_preserved", decoded.narrator_write_buffer == seed.narrator_write_buffer);
    check!("lifecycle_field_task_preserved", decoded.field_task.battery == seed.field_task.battery && decoded.field_task.settle_steps == 8);
    check!("lifecycle_genotype_preserved", decoded.genotype.lineage_hash == seed.genotype.lineage_hash && decoded.genotype.d_model == 4);
    let mut x = seed.clone(); x.version += 1;
    check!("lifecycle_bad_version_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.last_known_atp_bits = f32::NAN.to_bits();
    check!("lifecycle_nonfinite_atp_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.mortality_clock.age_cycles += 1;
    check!("lifecycle_wrong_mortality_age_rejected", validate_payload(&x).is_err());
    let mut v = serde_json::to_value(&seed.mortality_clock).map_err(|e| e.to_string())?;
    v["suffering_started_at"] = serde_json::json!(7);
    x = seed.clone(); x.mortality_clock = serde_json::from_value(v).map_err(|e| e.to_string())?;
    let y: RuntimeSidecar = serde_json::from_slice(&serde_json::to_vec(&x).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    check!("lifecycle_private_suffering_clock_preserved", validate_payload(&y).is_ok()
        && serde_json::to_value(&y.mortality_clock).map_err(|e| e.to_string())?["suffering_started_at"] == 7);
    let mut v = serde_json::to_value(&seed.mortality_clock).map_err(|e| e.to_string())?;
    v["suffering_started_at"] = serde_json::json!(9);
    x = seed.clone(); x.mortality_clock = serde_json::from_value(v).map_err(|e| e.to_string())?;
    check!("lifecycle_future_suffering_clock_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.genotype.n_dir = 3;
    check!("lifecycle_genotype_shape_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.awake_episodes[0].cycle = 9;
    check!("lifecycle_future_sleep_episode_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.field_task.targets = Some(Vec::new());
    check!("lifecycle_task_target_mismatch_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.metacog_pending_samples[0].cycle = 9;
    check!("lifecycle_future_latency_sample_rejected", validate_payload(&x).is_err());
    x = seed.clone(); x.narrator_write_buffer = Some(vec!["x".repeat(MAX_TEXT + 1)]);
    check!("lifecycle_oversized_text_rejected", validate_payload(&x).is_err());
    let mut v = serde_json::to_value(&seed).map_err(|e| e.to_string())?;
    v["unknown_runtime_capability"] = serde_json::json!(true);
    check!("lifecycle_unknown_sidecar_field_rejected", serde_json::from_value::<RuntimeSidecar>(v).is_err());
    // Component constructors only. These are the exact inert types used by
    // ordinary birth, without constructing an Organism or starting any device.
    let mut ac = crate::audio_cortex::AudioCortex::default_16k();
    let mut ai = crate::audio_in::AudioInput::new();
    let mut ao = crate::audio_out::AudioOutput::new();
    let mut vi = crate::vision_in::VisionInput::new();
    let mut vo = crate::visual_out::VisualOutput::new();
    let mut ns = crate::network_smell::NetworkSmell::new();
    let mut pe = crate::planetary_embodiment::PlanetaryEmbodiment::new();
    let mut pc = crate::parallel_cognition::ParallelCognition::new();
    let mut px = crate::parallel_existence::ParallelExistence::new();
    let mut ls = crate::layer_spanning_self::LayerSpanningSelf::new();
    macro_rules! organs { () => { OrdinaryOrgans {
        audio_cortex: Some(&ac), audio_input: Some(&ai), audio_output: Some(&ao),
        vision_input: Some(&vi), visual_output: Some(&vo), network_smell: Some(&ns),
        planetary: Some(&pe), cognition: Some(&pc), existence: Some(&px), layers: Some(&ls),
    } }; }
    check!("lifecycle_inert_birth_organs_accepted", supported_organs(organs!()).is_ok());
    let before = serde_json::to_value((&ac,&ai,&ao,&vi,&vo,&ns,&pe,&pc,&px,&ls)).map_err(|e| e.to_string())?;
    supported_organs(organs!())?;
    check!("lifecycle_inert_organs_not_cleared", before == serde_json::to_value((&ac,&ai,&ao,&vi,&vo,&ns,&pe,&pc,&px,&ls)).map_err(|e| e.to_string())?);
    ai.active = true;
    check!("lifecycle_active_audio_input_rejected", supported_organs(organs!()).is_err()); ai.active = false;
    ao.active = true;
    check!("lifecycle_active_audio_output_rejected", supported_organs(organs!()).is_err()); ao.active = false;
    vi.active = true;
    check!("lifecycle_active_vision_input_rejected", supported_organs(organs!()).is_err()); vi.active = false;
    ns.active = true;
    check!("lifecycle_active_network_capture_rejected", supported_organs(organs!()).is_err()); ns.active = false;
    px.share_placements.insert(1, "synthetic-peer".into());
    check!("lifecycle_configured_external_peer_rejected", supported_organs(organs!()).is_err()); px.share_placements.clear();
    pe.streams.push(crate::planetary_embodiment::StreamSource { id: "synthetic".into(),
        kind: crate::planetary_embodiment::StreamKind::Custom, interval_secs: 60,
        endpoint: "unused-fixture".into(), last_fetch_ms: 0, consecutive_failures: 0, interest_weight: 1.0 });
    check!("lifecycle_configured_external_stream_rejected", supported_organs(organs!()).is_err()); pe.streams.clear();
    ac.projection.pop();
    check!("lifecycle_malformed_audio_cortex_rejected", supported_organs(organs!()).is_err());
    ac = crate::audio_cortex::AudioCortex::default_16k();
    vo.grid.pop();
    check!("lifecycle_malformed_visual_grid_rejected", supported_organs(organs!()).is_err());
    vo = crate::visual_out::VisualOutput::new();
    ls.projector.layers[0].pop();
    check!("lifecycle_malformed_layer_projector_rejected", supported_organs(organs!()).is_err());
    ls = crate::layer_spanning_self::LayerSpanningSelf::new();
    // Whole-owner clone invokes these four custom clones. Admission checks the
    // original first: inactive flags and absent compiled opaque handles make
    // their active=false rewrite semantics-preserving for this admitted subset.
    ai.total_frames_captured = 12; ai.total_frames_consumed = 9; ai.last_rms_energy = 0.25;
    ao.total_samples_enqueued = 20; ao.total_samples_consumed = 18;
    vi.total_frames_captured = 8; vi.total_frames_consumed = 7; vi.last_brightness = 0.5;
    ns.total_events_observed = 3; ns.known_flows.insert(11, 4);
    ns.recent_events.push(crate::network_smell::PacketEvent { protocol: crate::network_smell::NetProtocol::Tcp,
        size_bytes: 8, timestamp_ms: 4, flow_hash: 11 });
    supported_organs(organs!())?;
    check!("lifecycle_inactive_custom_clones_preserve_data",
        serde_json::to_value((&ai,&ao,&vi,&ns)).map_err(|e| e.to_string())?
        == serde_json::to_value((ai.clone(),ao.clone(),vi.clone(),ns.clone())).map_err(|e| e.to_string())?);
    // Existing learned/data fields are retained through the owner codec, not
    // reset to these constructors. Finite synthetic values prove wire retention.
    ac.projection[0] = 0.3125; ac.frame_count = 9;
    vo.grid[3] = 0.25; vo.mlp.w1[0] = -0.125; vo.current_step = 2; vo.composing = true; vo.fire_seed = 41;
    pc.recent_fragments.push(crate::parallel_cognition::StreamFragment { organism_id: 0,
        stream: crate::parallel_cognition::CognitionStream::SelfReflection, cycle: 8,
        text: "synthetic retained fragment".into(), salience: 0.75 });
    ls.projector.layers[0][0] = 0.375; ls.coherence_history.push_back(0.5); ls.total_projections = 8;
    supported_organs(organs!())?;
    type OrgansWire = (crate::audio_cortex::AudioCortex, crate::audio_in::AudioInput,
        crate::audio_out::AudioOutput, crate::vision_in::VisionInput, crate::visual_out::VisualOutput,
        crate::network_smell::NetworkSmell, crate::planetary_embodiment::PlanetaryEmbodiment,
        crate::parallel_cognition::ParallelCognition, crate::parallel_existence::ParallelExistence,
        crate::layer_spanning_self::LayerSpanningSelf);
    let before = serde_json::to_value((&ac,&ai,&ao,&vi,&vo,&ns,&pe,&pc,&px,&ls)).map_err(|e| e.to_string())?;
    let mut encoded = Vec::new();
    ciborium::ser::into_writer(&(&ac,&ai,&ao,&vi,&vo,&ns,&pe,&pc,&px,&ls), &mut encoded).map_err(|e| e.to_string())?;
    let wire: OrgansWire = ciborium::de::from_reader(encoded.as_slice()).map_err(|e| e.to_string())?;
    check!("lifecycle_learned_organs_cbor_preserved", before == serde_json::to_value(&wire).map_err(|e| e.to_string())?
        && supported_organs(OrdinaryOrgans { audio_cortex: Some(&wire.0), audio_input: Some(&wire.1),
            audio_output: Some(&wire.2), vision_input: Some(&wire.3), visual_output: Some(&wire.4),
            network_smell: Some(&wire.5), planetary: Some(&wire.6), cognition: Some(&wire.7),
            existence: Some(&wire.8), layers: Some(&wire.9) }).is_ok());
    Ok(serde_json::json!({"schema":"ObservableAssociativeRestartLifecycleFixturesV1", "passed":checks.len(),"failed":0,"checks":checks,
        "native_calls":0,"new_owners":0,"actual_native_restart_executed":false,"scope":"synthetic bounded lifecycle DTO validation and serialization only"}))
}

/// Qualification-only regression: mutate private disposable fixtures AFTER clone.
/// No caller-owned field, device, owner authority or native cycle is changed.
#[cfg(feature="native-joint-restart-qualification-v1")]
pub(crate) fn used_head_guard_controls(o:&Organism,expected:&crate::persistence_voice::ExpectedBinding)
    ->Result<serde_json::Value,String> {
    export_used_head(o,expected)?;
    let mut results=serde_json::Map::new();
    for name in ["audio_input","audio_output","vision_input","network_smell","pending_hearing","custom_kernels"] {
        let mut fixture=o.clone();
        export_used_head(&fixture,expected)?;
        let expected_reason=match name {
            "audio_input"=>"active audio input unsupported",
            "audio_output"=>"active audio output unsupported",
            "vision_input"=>"active vision input unsupported",
            "network_smell"=>"active network smell unsupported",
            "pending_hearing"=>"pending hearing/action work unsupported",
            "custom_kernels"=>"unsupported active runtime capability",
            _=>return Err("unknown used head guard fixture".into()),
        };
        match name {
            "audio_input"=>fixture.audio_input.get_or_insert_with(crate::audio_in::AudioInput::new).active=true,
            "audio_output"=>fixture.audio_output.get_or_insert_with(crate::audio_out::AudioOutput::new).active=true,
            "vision_input"=>fixture.vision_input.get_or_insert_with(crate::vision_in::VisionInput::new).active=true,
            "network_smell"=>fixture.network_smell.get_or_insert_with(crate::network_smell::NetworkSmell::new).active=true,
            "pending_hearing"=>fixture.pending_heard_text=Some("guard-fixture".into()),
            "custom_kernels"=>fixture.use_custom_kernels=true,
            _=>return Err("unknown used head guard fixture".into()),
        }
        let error=match export_used_head(&fixture,expected) {
            Ok(_)=>return Err(format!("used head original-owner guard accepted {name}")),
            Err(error)=>error,
        };
        if error!=format!("lifecycle restart: {expected_reason}") {
            return Err(format!("used head guard fixture {name} rejected for unrelated reason: {error}"));
        }
        results.insert(name.into(),serde_json::json!({"baseline_admitted":true,"rejected":true,"reason":error}));
    }
    Ok(serde_json::json!({"controls":results,"scope":"disposable owner clones mutated after clone; no devices started, no authority or native effect"}))
}
