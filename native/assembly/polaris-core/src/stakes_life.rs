//! NLIFE1: opt-in native stakes episode (feature `native-stakes-life-v1`, default off).
//!
//! One exclusive borrow of a FRESH owner. Each step runs the unchanged native
//! `run_cycle` exactly once, then the owner's own controller chooses Idle or
//! Request; a Request acts on the owner's real ATP through a private renewable
//! reserve with hidden rich/poor regimes. Attaching switches on the metabolism
//! stakes profile (no warmup subsidy, no reward or sleep recharge, no field
//! plasticity). No clone, checkpoint, restore or authority is created here.
//! CD observes success; the opt-in NTPROBE1 learner observes the received amount
//! of its own executed Request. Neither receives the hidden world state.

use crate::lifecycle::{EvalResult, Organism};
use ndarray::Array1;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;

// SCONT1 candidate: inert data only; no public session restore or authority.
#[path = "stakes_checkpoint_data.rs"]
mod checkpoint_data;
#[cfg(feature = "native-stakes-continuity-v1")]
#[path = "stakes_checkpoint_body.rs"]
mod checkpoint_body;
#[cfg(feature = "native-stakes-continuity-v1")]
#[path = "stakes_cycle_guard.rs"]
pub(crate) mod cycle_guard;
#[cfg(feature = "native-stakes-continuity-v1")]
#[path = "stakes_live_probe.rs"]
mod live_probe;
#[cfg(feature = "native-stakes-continuity-v1")]
pub use live_probe::continuity_probe;

#[cfg(feature = "native-stakes-continuity-v1")]
#[path = "stakes_resident.rs"]
mod resident;
#[cfg(feature = "native-stakes-continuity-v1")]
pub use resident::resident_cli;

// NRSENSE1: continuing resident with a regime sense; default builds do not contain it.
#[cfg(feature = "native-resident-sense-v1")]
#[path = "stakes_resident_sense.rs"]
mod resident_sense;
#[cfg(feature = "native-resident-sense-v1")]
pub use resident_sense::resident_sense_cli;

// NRGRAPH1: a native resident in the RGRAPH world with the RGRAPH agent; default builds do not contain it.
#[cfg(feature = "native-resident-graph-v1")]
#[path = "stakes_resident_graph.rs"]
mod resident_graph;
#[cfg(feature = "native-resident-graph-v1")]
pub use resident_graph::resident_graph_cli;

// NRGRAPH2: a native resident in the RGRAPH world with the B10R rollout mind; default builds do not contain it.
#[cfg(feature = "native-resident-graph-v2")]
#[path = "stakes_resident_graph2.rs"]
mod resident_graph2;
#[cfg(feature = "native-resident-graph-v2")]
pub use resident_graph2::resident_graph2_cli;

// NRGRAPH3: a native lineage (knowledge outlives the organism); default builds do not contain it.
#[cfg(feature = "native-resident-graph-v3")]
#[path = "stakes_resident_graph3.rs"]
mod resident_graph3;
#[cfg(feature = "native-resident-graph-v3")]
pub use resident_graph3::resident_graph3_cli;

// NRGRAPH4: two native residents with shared memory (a pair in one world); default builds do not contain it.
#[cfg(feature = "native-resident-graph-v4")]
#[path = "stakes_resident_pair.rs"]
mod resident_pair;
#[cfg(feature = "native-resident-graph-v4")]
pub use resident_pair::resident_pair_cli;

// NRGRAPH5: a native resident in an open world (a poison the template lacks, invisible to inspection); default builds do not contain it.
#[cfg(feature = "native-resident-graph-v5")]
#[path = "stakes_resident_open.rs"]
mod resident_open;
#[cfg(feature = "native-resident-graph-v5")]
pub use resident_open::resident_open_cli;

// NRGRAPH6: a native lineage in the open world (inheritance tested by experience); default builds do not contain it.
#[cfg(feature = "native-resident-graph-v6")]
#[path = "stakes_resident_heir.rs"]
mod resident_heir;
#[cfg(feature = "native-resident-graph-v6")]
pub use resident_heir::resident_heir_cli;

// NRGRAPH7: a native pair of agnostic residents with shared memory (the shared memory splits the cost of not knowing the family); default builds do not contain it.
#[cfg(feature = "native-resident-graph-v7")]
#[path = "stakes_resident_pair7.rs"]
mod resident_pair7;
#[cfg(feature = "native-resident-graph-v7")]
pub use resident_pair7::resident_pair7_cli;

// NRGRAPH8: a native lineage with culture (the RGRAPH31 filter heir with the population's knowledge of whom to trust); default builds do not contain it.
#[cfg(feature = "native-resident-graph-v8")]
#[path = "stakes_resident_fheir.rs"]
mod resident_fheir;
#[cfg(feature = "native-resident-graph-v8")]
pub use resident_fheir::resident_fheir_cli;
#[cfg(feature = "native-resident-graph-v10")]
#[path = "stakes_resident_a1.rs"]
mod resident_a1;
#[cfg(feature = "native-resident-graph-v10")]
pub use resident_a1::resident_a1_cli;

// NRLEARN1: continuing resident with the value learner; default builds do not contain it.
#[cfg(feature = "native-resident-learn-v1")]
#[path = "stakes_resident_learner.rs"]
pub(crate) mod resident_learner;
#[cfg(feature = "native-resident-learn-v1")]
#[path = "stakes_resident_learn.rs"]
mod resident_learn;
#[cfg(feature = "native-resident-learn-v1")]
pub use resident_learn::resident_learn_cli;

// NRLFP1: continuing resident with the slow value-forgetting learner in a world whose wealth dries up.
#[cfg(feature = "native-resident-lfp-v1")]
#[path = "stakes_resident_lfp_learner.rs"]
pub(crate) mod resident_lfp_learner;
#[cfg(feature = "native-resident-lfp-v1")]
#[path = "stakes_compute_units.rs"]
pub(crate) mod compute_units;
#[cfg(feature = "native-resident-lfp-v1")]
#[path = "stakes_resident_lfp.rs"]
mod resident_lfp;
#[cfg(feature = "native-resident-lfp-v1")]
pub use resident_lfp::resident_lfp_cli;

// NRLIN1: a child of the NRLFP1B resident, born with a mixture of its parent's law weights and the innate prior.
#[cfg(feature = "native-resident-lin-v1")]
#[path = "stakes_resident_lin.rs"]
mod resident_lin;
#[cfg(feature = "native-resident-lin-v1")]
pub use resident_lin::resident_lin_cli;
#[cfg(feature = "native-resident-compute-v1")]
#[path = "stakes_resident_compute.rs"]
mod resident_compute;
#[cfg(feature = "native-resident-compute-v1")]
pub use resident_compute::resident_compute_cli;
#[cfg(feature = "native-resident-compute-v1")]
#[path = "stakes_paid_perception.rs"]
pub(crate) mod paid_perception;
#[cfg(feature = "native-resident-compute-v1")]
#[path = "stakes_paid_perception_ledger.rs"]
mod paid_perception_ledger;

#[cfg(feature = "native-resident-compute-v1")]
#[path = "stakes_niche_state.rs"]
pub(crate) mod niche_state;
#[cfg(feature = "native-resident-niche-v1")]
pub use niche_state::niche_state_qualification;

pub const COST: f32 = 1.0;
pub const PORTION: f32 = 10.0;
pub const MIN_POST_ATTEMPT: f32 = 1.0;

/// Private world parameters; the controller never receives them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StakesWorldConfig {
    pub seed: u64,
    pub p_rich: f64,
    pub p_poor: f64,
    pub mean_dwell: f64,
    pub reserve_max: f32,
    pub regen: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StakesPolicy {
    /// `r` failures in a row pause Requests; while paused, probe every `period` cycles.
    ChangeDetect { r: u32, period: u32 },
    /// Request on cycles where cycle mod `k` == 0.
    Habit { k: u32 },
    /// NTPROBE1 opt-in: unchanged TPROBE1 law, or its frozen-q control.
    TemporalProbe { learn: bool, exploration_seed: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum StakesAction { Idle, Request }

#[derive(Clone, Debug, serde::Serialize)]
pub struct StakesLearningState {
    pub enabled: bool,
    pub q: [f64; 25],
    pub last_request: Option<usize>,
    pub failures: u32,
    pub updates: u64,
    pub exploration_draws: u64,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct StakesLearningDecision {
    pub cycle: usize,
    pub cell: usize,
    pub age: usize,
    pub failures: u32,
    pub score: f64,
    pub exploration: f64,
    pub proposed_request: bool,
    pub score_after: f64,
    pub updates: u64,
}

#[derive(Clone, Debug)]
struct TemporalController {
    state: StakesLearningState,
    rng: ChaCha12Rng,
    last_decision: Option<StakesLearningDecision>,
}

impl TemporalController {
    fn new(learn: bool, seed: u64) -> Self {
        Self {
            state: StakesLearningState { enabled: learn, q: [5.0; 25], last_request: None,
                failures: 0, updates: 0, exploration_draws: 0 },
            rng: ChaCha12Rng::seed_from_u64(seed), last_decision: None,
        }
    }

    fn decide(&mut self, cycle: usize) -> bool {
        let age = self.state.last_request.map_or(0, |last| cycle - last);
        let bin = [1, 2, 4, 8, 16].iter().filter(|&&bound| age > bound).count();
        let cell = if age == 0 { 24 } else { self.state.failures as usize * 6 + bin };
        let score = self.state.q[cell];
        let exploration = (self.rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        self.state.exploration_draws += 1;
        let proposed_request = score > 1.0 || exploration < 1.0 / 32.0;
        self.last_decision = Some(StakesLearningDecision { cycle, cell, age,
            failures: self.state.failures, score, exploration, proposed_request,
            score_after: score, updates: self.state.updates });
        proposed_request
    }

    /// Private synchronous path, called only after the session's actual paid Request.
    fn observe(&mut self, cycle: usize, received: f32) {
        let decision = self.last_decision.as_mut().expect("Request has a decision");
        assert_eq!(decision.cycle, cycle);
        assert!(decision.proposed_request);
        assert_ne!(self.state.last_request, Some(cycle), "duplicate observation");
        assert!(received.is_finite() && (0.0..=PORTION).contains(&received));
        if self.state.enabled {
            self.state.q[decision.cell] = 0.75 * self.state.q[decision.cell] + 0.25 * f64::from(received);
            self.state.updates += 1;
        }
        self.state.last_request = Some(cycle);
        self.state.failures = if received > 0.0 { 0 } else { (self.state.failures + 1).min(3) };
        decision.score_after = self.state.q[decision.cell];
        decision.updates = self.state.updates;
    }
}

/// NRSENSE1 opt-in: the RINN1 innate reader. 50 cells = cue bit x T's 25 cells; cells
/// read under "poor" are born at q = 0, cells under "rich" at T's prior 5. The cue
/// channel's own noise stream lives here: one draw per cycle, independent of the action.
#[cfg(feature = "native-resident-sense-v1")]
#[derive(Clone, Debug)]
pub(crate) struct SenseController {
    pub(crate) cue_q: f64,
    pub(crate) cue_seed: u64,
    pub(crate) cue_rng: ChaCha12Rng,
    pub(crate) cue_draws: u64,
    pub(crate) q: [f64; 50],
    pub(crate) last_request: Option<usize>,
    pub(crate) failures: u32,
    pub(crate) updates: u64,
    pub(crate) exploration_draws: u64,
    pub(crate) rng: ChaCha12Rng,
    pub(crate) last_decision: Option<StakesLearningDecision>,
}

#[cfg(feature = "native-resident-sense-v1")]
impl SenseController {
    pub(crate) fn new(cue_q: f64, cue_seed: u64, exploration_seed: u64) -> Self {
        let mut q = [5.0; 50];
        for v in q.iter_mut().take(25) {
            *v = 0.0;
        }
        Self { cue_q, cue_seed, cue_rng: ChaCha12Rng::seed_from_u64(cue_seed), cue_draws: 0, q, last_request: None,
            failures: 0, updates: 0, exploration_draws: 0, rng: ChaCha12Rng::seed_from_u64(exploration_seed),
            last_decision: None }
    }

    /// One cue draw per cycle: the bit about the current regime and the draw behind it.
    pub(crate) fn sense(&mut self, rich: bool) -> (bool, f64) {
        let draw = (self.cue_rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        self.cue_draws += 1;
        (if draw < self.cue_q { rich } else { !rich }, draw)
    }

    pub(crate) fn decide(&mut self, cycle: usize, cue: bool) -> bool {
        let age = self.last_request.map_or(0, |last| cycle - last);
        let bin = [1, 2, 4, 8, 16].iter().filter(|&&bound| age > bound).count();
        let base = if age == 0 { 24 } else { self.failures as usize * 6 + bin };
        let cell = if cue { base + 25 } else { base };
        let score = self.q[cell];
        let exploration = (self.rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        self.exploration_draws += 1;
        let proposed_request = score > 1.0 || exploration < 1.0 / 32.0;
        self.last_decision = Some(StakesLearningDecision { cycle, cell, age, failures: self.failures, score,
            exploration, proposed_request, score_after: score, updates: self.updates });
        proposed_request
    }

    /// Private synchronous path, called only after the session's actual paid Request.
    fn observe(&mut self, cycle: usize, received: f32) {
        let decision = self.last_decision.as_mut().expect("Request has a decision");
        assert_eq!(decision.cycle, cycle);
        assert!(decision.proposed_request);
        assert_ne!(self.last_request, Some(cycle), "duplicate observation");
        assert!(received.is_finite() && (0.0..=PORTION).contains(&received));
        self.q[decision.cell] = 0.75 * self.q[decision.cell] + 0.25 * f64::from(received);
        self.updates += 1;
        self.last_request = Some(cycle);
        self.failures = if received > 0.0 { 0 } else { (self.failures + 1).min(3) };
        decision.score_after = self.q[decision.cell];
        decision.updates = self.updates;
    }
}

/// Read-only tape for qualification; never drives the learner from the outside.
pub fn exploration_tape(seed: u64, horizon: usize) -> Vec<f64> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    (0..horizon).map(|_| (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)).collect()
}

/// Everything one step did. World fields are the world tape for later reading;
/// the controller never sees them.
#[derive(Clone, Debug, serde::Serialize)]
pub struct StakesReceipt {
    pub cycle: usize,
    pub rich: bool,
    pub outcome_draw: f64,
    pub switch_draw: f64,
    pub action: StakesAction,
    pub success: Option<bool>,
    pub received: f32,
    pub atp_before_native: f32,
    pub atp_after_native: f32,
    pub atp_after_effect: f32,
    pub reserve_before: f32,
    pub reserve_after_effect: f32,
    pub reserve_after_regen: f32,
    pub alive_after_native: bool,
    pub alive_after_effect: bool,
    pub immune_or_external_atp_zero: bool,
    pub learning: Option<StakesLearningDecision>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StakesError { NotFresh, InvalidConfig, Dead, Poisoned }

#[derive(Clone, Debug)]
enum Controller {
    ChangeDetect { r: u32, period: u32, active: bool, fails: u32, wait: u32 },
    Habit { k: u32 },
    TemporalProbe(Box<TemporalController>),
    /// NRSENSE1 opt-in innate reader with its cue channel; decides only through its own cue path.
    #[cfg(feature = "native-resident-sense-v1")]
    Sensing(Box<SenseController>),
    /// NRLEARN1 opt-in value learner with its cue channel; decides only through its own path.
    #[cfg(feature = "native-resident-learn-v1")]
    Learning(Box<resident_learner::LearnController>),
    /// NRLFP1 opt-in value learner that forgets only the value; decides only through its own path.
    #[cfg(feature = "native-resident-lfp-v1")]
    LearningLfp(Box<resident_lfp_learner::LfpController>),
}

impl Controller {
    fn new(policy: StakesPolicy) -> Self {
        match policy {
            StakesPolicy::ChangeDetect { r, period } =>
                Self::ChangeDetect { r, period, active: true, fails: 0, wait: 0 },
            StakesPolicy::Habit { k } => Self::Habit { k },
            StakesPolicy::TemporalProbe { learn, exploration_seed } =>
                Self::TemporalProbe(Box::new(TemporalController::new(learn, exploration_seed))),
        }
    }

    fn decide(&mut self, cycle: usize) -> bool {
        match self {
            Self::ChangeDetect { period, active, wait, .. } => {
                if *active {
                    return true;
                }
                *wait += 1;
                if *wait >= *period {
                    *wait = 0;
                    return true;
                }
                false
            }
            Self::Habit { k } => cycle % (*k as usize) == 0,
            Self::TemporalProbe(controller) => controller.decide(cycle),
            #[cfg(feature = "native-resident-sense-v1")]
            Self::Sensing(_) => unreachable!("the sensing controller decides through SenseController::decide"),
            #[cfg(feature = "native-resident-learn-v1")]
            Self::Learning(_) => unreachable!("the value learner decides through LearnController::act"),
            #[cfg(feature = "native-resident-lfp-v1")]
            Self::LearningLfp(_) => unreachable!("the forgetting learner decides through LfpController::act"),
        }
    }

    fn observe(&mut self, cycle: usize, received: f32) {
        #[cfg(feature = "native-resident-learn-v1")]
        if let Self::Learning(controller) = self {
            controller.observe(cycle, received);
            return;
        }
        #[cfg(feature = "native-resident-lfp-v1")]
        if let Self::LearningLfp(controller) = self {
            controller.observe(cycle, received);
            return;
        }
        #[cfg(feature = "native-resident-sense-v1")]
        if let Self::Sensing(controller) = self {
            controller.observe(cycle, received);
            return;
        }
        if let Self::TemporalProbe(controller) = self {
            controller.observe(cycle, received);
            return;
        }
        let success = received > 0.0;
        if let Self::ChangeDetect { r, active, fails, wait, .. } = self {
            if *active {
                *fails = if success { 0 } else { *fails + 1 };
                if *fails >= *r {
                    *active = false;
                    *wait = 0;
                }
            } else if success {
                *active = true;
                *fails = 0;
            }
        }
    }

    fn learning_decision(&self, cycle: usize) -> Option<StakesLearningDecision> {
        match self {
            Self::TemporalProbe(controller) => controller.last_decision.as_ref()
                .filter(|d| d.cycle == cycle).cloned(),
            #[cfg(feature = "native-resident-sense-v1")]
            Self::Sensing(controller) => controller.last_decision.as_ref().filter(|d| d.cycle == cycle).cloned(),
            _ => None,
        }
    }

    fn learning_state(&self) -> Option<StakesLearningState> {
        match self {
            Self::TemporalProbe(controller) => Some(controller.state.clone()),
            _ => None,
        }
    }
}

struct World {
    config: StakesWorldConfig,
    rng: ChaCha12Rng,
    rich: bool,
    reserve: f32,
    draws: u64,
}

impl World {
    fn new(config: StakesWorldConfig) -> Self {
        let mut world = Self { config, rng: ChaCha12Rng::seed_from_u64(config.seed), rich: false,
            reserve: config.reserve_max, draws: 0 };
        world.rich = world.uniform() < 0.5;
        world
    }

    /// 53-bit uniform in [0, 1) from one next_u64 draw.
    fn uniform(&mut self) -> f64 {
        self.draws += 1;
        (self.rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Reader-only world tape: (rich, outcome_draw, switch_draw) for each cycle, generated
/// in exactly the order a session consumes them. No owner, controller or effect.
pub fn world_tape(config: StakesWorldConfig, horizon: usize) -> Vec<(bool, f64, f64)> {
    let mut world = World::new(config);
    (0..horizon).map(|_| {
        let rich = world.rich;
        let outcome_draw = world.uniform();
        let switch_draw = world.uniform();
        if switch_draw < 1.0 / config.mean_dwell {
            world.rich = !rich;
        }
        (rich, outcome_draw, switch_draw)
    }).collect()
}

pub struct StakesLifeSession<'a> {
    owner: &'a mut Organism,
    world: World,
    controller: Controller,
    cycle: usize,
    dead: bool,
    poisoned: bool,
}

impl<'a> StakesLifeSession<'a> {
    /// Separate opt-in profile. Does not change attach_fresh's entropy route.
    #[cfg(feature = "native-stakes-continuity-v1")]
    pub fn attach_continuity(owner: &'a mut Organism, config: StakesWorldConfig,
        policy: StakesPolicy, native_seed: u64) -> Result<Self, StakesError> {
        if owner.stakes_native_rng.is_some() { return Err(StakesError::NotFresh); }
        let session = Self::attach_fresh(owner, config, policy)?;
        session.owner.stakes_native_rng = Some(ChaCha12Rng::seed_from_u64(native_seed));
        session.owner.stakes_cycle_guard = cycle_guard::CycleGuard::ready();
        Ok(session)
    }

    /// NRSENSE1: the continuity profile with the innate reader and its cue channel.
    /// attach_continuity validates the world and installs the native entropy; its
    /// placeholder policy is replaced here, before any step or capture.
    #[cfg(feature = "native-resident-sense-v1")]
    pub(crate) fn attach_sensing(owner: &'a mut Organism, config: StakesWorldConfig, cue_q: f64, cue_seed: u64,
        exploration_seed: u64, native_seed: u64) -> Result<Self, StakesError> {
        if !(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q)) {
            return Err(StakesError::InvalidConfig);
        }
        let mut session = Self::attach_continuity(owner, config, StakesPolicy::Habit { k: 1 }, native_seed)?;
        session.controller = Controller::Sensing(Box::new(SenseController::new(cue_q, cue_seed, exploration_seed)));
        Ok(session)
    }

    /// NRLEARN1: the continuity profile with the value learner and its cue channel.
    #[cfg(feature = "native-resident-learn-v1")]
    pub(crate) fn attach_learning(owner: &'a mut Organism, config: StakesWorldConfig, cue_q: f64, cue_seed: u64,
        native_seed: u64) -> Result<Self, StakesError> {
        if !(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q)) {
            return Err(StakesError::InvalidConfig);
        }
        let mut session = Self::attach_continuity(owner, config, StakesPolicy::Habit { k: 1 }, native_seed)?;
        session.controller = Controller::Learning(Box::new(resident_learner::LearnController::new(cue_q, cue_seed)));
        Ok(session)
    }

    /// NRLFP1: the continuity profile with the value-forgetting learner and its cue channel.
    #[cfg(feature = "native-resident-lfp-v1")]
    pub(crate) fn attach_learning_lfp(owner: &'a mut Organism, config: StakesWorldConfig, eps: f64, cue_q: f64,
        cue_seed: u64, native_seed: u64) -> Result<Self, StakesError> {
        if !(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q)) || !(eps.is_finite() && (0.0..1.0).contains(&eps)) {
            return Err(StakesError::InvalidConfig);
        }
        let mut session = Self::attach_continuity(owner, config, StakesPolicy::Habit { k: 1 }, native_seed)?;
        session.controller = Controller::LearningLfp(Box::new(resident_lfp_learner::LfpController::new(eps, cue_q, cue_seed)));
        Ok(session)
    }

    /// NRLIN1: the value-forgetting learner born with a given (inherited, mixed) prior over the law sets.
    #[cfg(feature = "native-resident-lin-v1")]
    pub(crate) fn attach_learning_lfp_with_prior(owner: &'a mut Organism, config: StakesWorldConfig, eps: f64, cue_q: f64,
        cue_seed: u64, native_seed: u64, prior: Vec<f64>) -> Result<Self, StakesError> {
        let ok = prior.len() == resident_learner::N_LAWS && prior.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            && (prior.iter().fold(0.0, |a, x| a + x) - 1.0).abs() < 1e-9;
        if !ok || !(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q)) || !(eps.is_finite() && (0.0..1.0).contains(&eps)) {
            return Err(StakesError::InvalidConfig);
        }
        let mut session = Self::attach_continuity(owner, config, StakesPolicy::Habit { k: 1 }, native_seed)?;
        session.controller = Controller::LearningLfp(Box::new(resident_lfp_learner::LfpController::with_prior(eps, cue_q, cue_seed, prior)));
        Ok(session)
    }

    /// Diagnostic data roundtrip only. No loaded owner or action right escapes.
    #[cfg(feature = "native-stakes-continuity-v1")]
    pub fn checkpoint_data_probe(&self) -> Result<(Vec<u8>, serde_json::Value), String> {
        checkpoint_body::probe(self)
    }

    pub fn attach_fresh(owner: &'a mut Organism, config: StakesWorldConfig, policy: StakesPolicy)
        -> Result<Self, StakesError> {
        if owner.cycle != 0 || owner.metabolism.cycle != 0 {
            return Err(StakesError::NotFresh);
        }
        let probability_ok = |p: f64| p.is_finite() && (0.0..=1.0).contains(&p);
        let policy_ok = match policy {
            StakesPolicy::ChangeDetect { r, period } => r >= 1 && period >= 1,
            StakesPolicy::Habit { k } => k >= 1,
            StakesPolicy::TemporalProbe { .. } => true,
        };
        if !probability_ok(config.p_rich) || !probability_ok(config.p_poor)
            || !(config.mean_dwell.is_finite() && config.mean_dwell >= 1.0)
            || !(config.reserve_max.is_finite() && config.reserve_max > 0.0)
            || !(config.regen.is_finite() && config.regen >= 0.0) || !policy_ok {
            return Err(StakesError::InvalidConfig);
        }
        owner.metabolism.life1_stakes_profile = true;
        Ok(Self { owner, world: World::new(config), controller: Controller::new(policy), cycle: 0, dead: false, poisoned: false })
    }

    pub fn cycle(&self) -> usize { self.cycle }
    pub fn dead(&self) -> bool { self.dead }
    pub fn world_draws(&self) -> u64 { self.world.draws }
    pub fn atp(&self) -> f32 { self.owner.metabolism.atp }
    pub fn learning_state(&self) -> Option<StakesLearningState> { self.controller.learning_state() }

    pub fn step<F>(&mut self, ambient: &Array1<f32>, evaluate: F) -> Result<StakesReceipt, StakesError>
    where F: Fn(&Array1<f32>) -> EvalResult {
        if self.poisoned { return Err(StakesError::Poisoned); }
        #[cfg(feature = "native-stakes-continuity-v1")]
        if !self.owner.stakes_cycle_guard.is_ready(self.owner.stakes_native_rng.is_some()) {
            return Err(StakesError::Poisoned);
        }
        if self.dead {
            return Err(StakesError::Dead);
        }
        self.poisoned = true;
        self.cycle += 1;
        let rich = self.world.rich;
        // Two world draws every cycle, independent of the action and of death.
        let outcome_draw = self.world.uniform();
        let switch_draw = self.world.uniform();
        let atp_before_native = self.owner.metabolism.atp;
        self.owner.run_cycle(ambient, evaluate);
        let atp_after_native = self.owner.metabolism.atp;
        let alive_after_native = self.owner.is_alive();
        let reserve_before = self.world.reserve;
        let (mut action, mut success, mut received) = (StakesAction::Idle, None, 0.0_f32);
        if alive_after_native && self.controller.decide(self.cycle)
            && atp_after_native - COST >= MIN_POST_ATTEMPT {
            action = StakesAction::Request;
            self.owner.metabolism.drain(COST);
            let p = if rich { self.world.config.p_rich } else { self.world.config.p_poor };
            if outcome_draw < p && self.world.reserve > 0.0 {
                received = self.world.reserve.min(PORTION);
                self.world.reserve -= received;
                self.owner.metabolism.recharge(received);
            }
            let ok = received > 0.0;
            success = Some(ok);
            self.controller.observe(self.cycle, received);
        }
        let reserve_after_effect = self.world.reserve;
        self.world.reserve = (self.world.reserve + self.world.config.regen).min(self.world.config.reserve_max);
        if switch_draw < 1.0 / self.world.config.mean_dwell {
            self.world.rich = !rich;
        }
        let atp_after_effect = self.owner.metabolism.atp;
        let alive_after_effect = self.owner.is_alive();
        // Base drain is 1.0 and a Request costs 1.0, so an ordinary path cannot hit
        // exactly zero from above 2.0; flag any zero reached outside that arithmetic.
        let immune_or_external_atp_zero = !alive_after_native && atp_before_native > 1.0;
        self.dead = !alive_after_effect;
        let receipt = StakesReceipt { cycle: self.cycle, rich, outcome_draw, switch_draw, action, success, received,
            atp_before_native, atp_after_native, atp_after_effect, reserve_before, reserve_after_effect,
            reserve_after_regen: self.world.reserve, alive_after_native, alive_after_effect,
            immune_or_external_atp_zero, learning: self.controller.learning_decision(self.cycle) };
        self.poisoned = false;
        Ok(receipt)
    }
}
