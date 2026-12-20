//! Source-only proposal for `field_cognition::component_gate_profile::observer`.
//! R and P run the same forward/learn/reducer body; P alone reads `Instant`.
use super::state::{self, StateSnapshot};
use super::super::{FieldCognition, FieldForwardConfig, FieldPerceptShape,
    FieldPerceptSources, FieldSettler, forward_model_enabled,
    forward_model_explicit_on, forward_model_interval, forward_model_steps,
    should_refresh_forward_prediction};
use crate::nca_reasoning::NCAReasoning;
use ndarray::Array1;
use rand::{rngs::StdRng, Error as RandError, RngCore, SeedableRng};
use rayon::prelude::*;
use serde::Serialize;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Mode { Reference, Profile }
impl Mode { fn timed(self) -> bool { matches!(self, Self::Profile) } }

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub enum Draw { U32(u32), U64(u64), Fill(Vec<u8>), TryFill(Vec<u8>) }

/// No random call is synthesized: each trait call delegates once, then records its returned bits.
pub(super) struct CountingRng<R: RngCore> {
    inner: R,
    draws: Vec<Draw>,
    max_entries: usize,
    max_bytes: usize,
    bytes: usize,
    overflow: bool,
}
impl<R: RngCore> CountingRng<R> {
    fn new(inner: R, bound: usize) -> Self {
        Self { inner, draws: Vec::with_capacity(bound), max_entries: bound,
            max_bytes: bound.saturating_mul(8), bytes: 0, overflow: false }
    }
    fn record(&mut self, draw: Draw, bytes: usize) {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.draws.len() >= self.max_entries || self.bytes > self.max_bytes {
            self.overflow = true;
        } else { self.draws.push(draw); }
    }
    pub(super) fn finish(self) -> Result<Vec<Draw>, String> {
        if self.overflow { Err("RNG_LOG_BOUND_EXCEEDED".into()) } else { Ok(self.draws) }
    }
}
impl CountingRng<StdRng> {
    pub(super) fn seeded(seed: u64, reserve: usize) -> Self {
        Self::new(StdRng::seed_from_u64(seed), reserve)
    }
}
impl<R: RngCore> RngCore for CountingRng<R> {
    fn next_u32(&mut self) -> u32 {
        let value = self.inner.next_u32();
        self.record(Draw::U32(value), 4);
        value
    }
    fn next_u64(&mut self) -> u64 {
        let value = self.inner.next_u64();
        self.record(Draw::U64(value), 8);
        value
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.inner.fill_bytes(dest);
        self.record(Draw::Fill(dest.to_vec()), dest.len());
    }
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RandError> {
        self.inner.try_fill_bytes(dest)?;
        self.record(Draw::TryFill(dest.to_vec()), dest.len());
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct SettleEvidence {
    pub micro: usize,
    pub segment: usize,
    pub requested_max_steps: usize,
    pub actual_steps: usize,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ShadowEvidence { pub actual_steps: usize, pub draws: Vec<Draw> }
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ProbeEvidence {
    pub index: usize,
    pub seed: u64,
    pub state_bits: Vec<u32>,
    pub draws: Vec<Draw>,
    pub settles: Vec<SettleEvidence>,
    pub shadow: Option<ShadowEvidence>,
    /// Complete field, including transient telemetry, after this one probe forward.
    pub final_probe: StateSnapshot,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct BatteryEvidence { pub score_bits: u32, pub probes: Vec<ProbeEvidence> }
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct WeightDeltaEvidence {
    pub perception_shape: Vec<usize>,
    pub update_shape: Vec<usize>,
    pub perception_delta_bits: Vec<u32>,
    pub update_delta_bits: Vec<u32>,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct NumericEvidence {
    pub initial: StateSnapshot,
    pub candidate: StateSnapshot,
    pub final_state: StateSnapshot,
    pub candidate_weight_delta: WeightDeltaEvidence,
    pub before: BatteryEvidence,
    pub after: BatteryEvidence,
    pub lr_bits: u32,
    pub modulation_bits: u32,
    pub eps_bits: u32,
    pub threshold_bits: u32,
    pub margin_bits: u32,
    pub loss_bits: u32,
    pub applied: bool,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct ProbeTiming {
    pub clone_ns: Option<u128>,
    pub forward_inclusive_ns: Option<u128>,
    pub settle_inclusive_ns: Vec<Option<u128>>,
    pub shadow_inclusive_ns: Option<u128>,
    pub observation_ns: Option<u128>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct BatteryTiming {
    pub inclusive_ns: Option<u128>,
    pub reducer_ns: Option<u128>,
    pub probes: Vec<ProbeTiming>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct TimingEvidence {
    pub gate_inclusive_ns: u128,
    pub candidate_clone_ns: u128,
    pub candidate_learn_ns: u128,
    pub commit_ns: u128,
    /// Known snapshot/tape capture spans; overlaps battery inclusive spans.
    pub observation_ns: u128,
    pub before: BatteryTiming,
    pub after: BatteryTiming,
    /// This includes snapshot/tape/timing overhead; nested spans must not be summed.
    pub observation_overhead_scope: &'static str,
}
#[derive(Clone, Debug, Serialize)]
pub struct GateEvidence { pub numeric: NumericEvidence, pub timing: Option<TimingEvidence> }

fn start(mode: Mode) -> Option<Instant> { if mode.timed() { Some(Instant::now()) } else { None } }
fn elapsed(clock: Option<Instant>) -> Option<u128> { clock.map(|t| t.elapsed().as_nanos()) }

fn draw_bound(field: &FieldCognition, probes: &[Array1<f32>], target: &Array1<f32>,
              lr: f32, modulation: f32, eps: f32) -> Result<usize, String> {
    state::require_unbound(field)?;
    if probes.is_empty() || probes.len() > 8 { return Err("PROBE_COUNT_OUT_OF_BOUND".into()); }
    let n = field.nca.n_state_channels;
    if n == 0 || target.len() != n || probes.iter().any(|p| p.len() != n) {
        return Err("INPUT_SHAPE_MISMATCH".into());
    }
    if !lr.is_finite() || !modulation.is_finite() || !eps.is_finite() {
        return Err("NONFINITE_PARAMETER".into());
    }
    if super::super::research_crn_competence_enabled() {
        return Err("CRN_SELECTOR_MUST_BE_OFF".into());
    }
    if field.settle_steps == 0 || field.settle_steps > 256 {
        return Err("SETTLE_BOUND".into());
    }
    let cells = field.nca.height.checked_mul(field.nca.width).ok_or("CELL_OVERFLOW")?;
    let steps = field.settle_steps.checked_add(forward_model_steps()).ok_or("STEP_OVERFLOW")?;
    let bound = cells.checked_mul(steps + 16).and_then(|x| x.checked_mul(2)).ok_or("DRAW_BOUND_OVERFLOW")?;
    if bound == 0 || bound > 500_000 { return Err("DRAW_BOUND_EXCEEDS_PROFILE".into()); }
    Ok(bound)
}

struct ObservedSettler<'a> {
    rng: &'a mut CountingRng<StdRng>,
    bound: usize,
    mode: Mode,
    settles: Vec<SettleEvidence>,
    settle_ns: Vec<Option<u128>>,
    shadow: Option<ShadowEvidence>,
    shadow_ns: Option<u128>,
}
impl FieldSettler for ObservedSettler<'_> {
    type Error = String;
    fn settle(&mut self, nca: &mut NCAReasoning, micro: usize, segment: usize,
              max_steps: usize) -> Result<(), String> {
        let clock = start(self.mode);
        let actual_steps = nca.run_until_convergence(self.rng, max_steps);
        self.settle_ns.push(elapsed(clock));
        self.settles.push(SettleEvidence { micro, segment, requested_max_steps: max_steps, actual_steps });
        Ok(())
    }
    fn refresh_prediction(&mut self, field: &mut FieldCognition) -> Result<(), String> {
        let clock = start(self.mode);
        // SOURCE_PROJECTION_BEGIN: normalize `field`→`self` and CountingRng wrapper only.
        if !forward_model_enabled() {
            return Ok(());
        }
        field.forward_model.ticks = field.forward_model.ticks.saturating_add(1);
        if !should_refresh_forward_prediction(field.forward_model.ticks, forward_model_interval()) {
            field.forward_model.next_prediction = None;
            return Ok(());
        }
        let field_dim = field.nca.height.saturating_mul(field.nca.width)
            .saturating_mul(field.nca.n_state_channels);
        if field_dim > 262_144 && !forward_model_explicit_on() {
            field.forward_model.next_prediction = None;
            return Ok(());
        }
        let mut shadow = field.nca.clone();
        shadow.gpu_disabled = true;
        let seed = field.forward_model.shadow_seed
            ^ ((shadow.height as u64) << 32)
            ^ ((shadow.width as u64) << 16)
            ^ shadow.n_state_channels as u64;
        field.forward_model.shadow_seed = field.forward_model.shadow_seed
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        let rng = StdRng::seed_from_u64(seed);
        let mut counted = CountingRng::new(rng, self.bound);
        let actual_steps = shadow.run_until_convergence(&mut counted, forward_model_steps());
        let pred = shadow.read_output();
        field.forward_model.prediction_rms = super::super::rms(&pred);
        field.forward_model.next_prediction = Some(pred);
        // SOURCE_PROJECTION_END
        self.shadow = Some(ShadowEvidence { actual_steps, draws: counted.finish()? });
        self.shadow_ns = elapsed(clock);
        Ok(())
    }
}

fn battery(field: &FieldCognition, probes: &[Array1<f32>], mode: Mode, bound: usize)
    -> Result<(BatteryEvidence, BatteryTiming), String> {
    let clock = start(mode);
    // Same production indexed Rayon schedule and Vec collection order.
    let all: Vec<Result<(Array1<f32>, ProbeEvidence, ProbeTiming), String>> = probes.par_iter()
        .enumerate().map(|(i, p)| {
            let clone_clock = start(mode);
            let mut c = field.clone();
            let clone_ns = elapsed(clone_clock);
            let seed = 0xC0DE_0000 + i as u64;
            let mut rng = CountingRng::seeded(seed, bound);
            let forward_clock = start(mode);
            let mut settler = ObservedSettler { rng: &mut rng, bound, mode,
                settles: Vec::with_capacity(5), settle_ns: Vec::with_capacity(5),
                shadow: None, shadow_ns: None };
            let state = c.forward_with_settler(p, 1, FieldPerceptSources::default(), &mut settler)?.state;
            let forward_inclusive_ns = elapsed(forward_clock);
            let observation_clock = start(mode);
            let final_probe = state::capture(&c);
            let ObservedSettler { settles, settle_ns, shadow, shadow_ns, .. } = settler;
            let probe = ProbeEvidence { index: i, seed,
                state_bits: state.iter().map(|v| v.to_bits()).collect(),
                draws: rng.finish()?, settles, shadow, final_probe };
            let timing = ProbeTiming { clone_ns, forward_inclusive_ns,
                settle_inclusive_ns: settle_ns, shadow_inclusive_ns: shadow_ns,
                observation_ns: elapsed(observation_clock) };
            Ok((state, probe, timing))
        }).collect();
    let mut states = Vec::with_capacity(all.len());
    let mut observed = Vec::with_capacity(all.len());
    let mut timings = Vec::with_capacity(all.len());
    for item in all {
        let (state, evidence, timing) = item?;
        states.push(state); observed.push(evidence); timings.push(timing);
    }
    let reduce_clock = start(mode);
    let score = field.battery_competence_from_states(states);
    let reducer_ns = elapsed(reduce_clock);
    Ok((BatteryEvidence { score_bits: score.to_bits(), probes: observed },
        BatteryTiming { inclusive_ns: elapsed(clock), reducer_ns, probes: timings }))
}

/// Observe the actual gate formula on an isolated unbound field. No extra forward or draw.
pub(super) fn observed_gate(field: &mut FieldCognition, target: &Array1<f32>,
    lr: f32, modulation: f32, probes: &[Array1<f32>], eps: f32, timed: bool)
    -> Result<GateEvidence, String> {
    let mode = if timed { Mode::Profile } else { Mode::Reference };
    let bound = draw_bound(field, probes, target, lr, modulation, eps)?;
    let gate_clock = start(mode);
    let initial_capture_clock = start(mode);
    let initial = state::capture(field);
    let initial_capture_ns = elapsed(initial_capture_clock);
    let (before, before_time) = battery(field, probes, mode, bound)?;
    let before_score = f32::from_bits(before.score_bits);
    let clone_clock = start(mode);
    let mut cand = field.clone();
    let clone_ns = elapsed(clone_clock);
    let learn_clock = start(mode);
    let loss = cand.learn(target, lr, modulation);
    let learn_ns = elapsed(learn_clock);
    let candidate_capture_clock = start(mode);
    if field.nca.perception_w.shape() != cand.nca.perception_w.shape()
        || field.nca.update_w.shape() != cand.nca.update_w.shape() {
        return Err("CANDIDATE_WEIGHT_SHAPE_CHANGED".into());
    }
    let candidate_weight_delta = WeightDeltaEvidence {
        perception_shape: cand.nca.perception_w.shape().to_vec(),
        update_shape: cand.nca.update_w.shape().to_vec(),
        perception_delta_bits: field.nca.perception_w.indexed_iter()
            .map(|(index, before)| (cand.nca.perception_w[index] - before).to_bits()).collect(),
        update_delta_bits: field.nca.update_w.indexed_iter()
            .map(|(index, before)| (cand.nca.update_w[index] - before).to_bits()).collect(),
    };
    let candidate = state::capture(&cand);
    let candidate_capture_ns = elapsed(candidate_capture_clock);
    let (after, after_time) = battery(&cand, probes, mode, bound)?;
    let after_score = f32::from_bits(after.score_bits);
    // Keep the production comparison and whole-field commit unchanged.
    let commit_clock = start(mode);
    let applied = if after_score >= before_score - eps { *field = cand; true } else { false };
    let commit_ns = elapsed(commit_clock);
    let final_capture_clock = start(mode);
    let final_state = state::capture(field);
    let final_capture_ns = elapsed(final_capture_clock);
    let observation_ns = initial_capture_ns.unwrap_or_default()
        + candidate_capture_ns.unwrap_or_default() + final_capture_ns.unwrap_or_default()
        + before_time.probes.iter().chain(after_time.probes.iter())
            .map(|p| p.observation_ns.unwrap_or_default()).sum::<u128>();
    let numeric = NumericEvidence { initial, candidate, final_state, candidate_weight_delta, before, after,
        lr_bits: lr.to_bits(), modulation_bits: modulation.to_bits(), eps_bits: eps.to_bits(),
        threshold_bits: (before_score - eps).to_bits(),
        margin_bits: (after_score - (before_score - eps)).to_bits(), loss_bits: loss.to_bits(), applied };
    let timing = if mode.timed() {
        Some(TimingEvidence { gate_inclusive_ns: elapsed(gate_clock).unwrap_or_default(),
            candidate_clone_ns: clone_ns.unwrap_or_default(), candidate_learn_ns: learn_ns.unwrap_or_default(),
            commit_ns: commit_ns.unwrap_or_default(), observation_ns,
            before: before_time, after: after_time,
            observation_overhead_scope: "inclusive wall contains snapshots and raw tape capture; nested spans overlap" })
    } else { None };
    Ok(GateEvidence { numeric, timing })
}
