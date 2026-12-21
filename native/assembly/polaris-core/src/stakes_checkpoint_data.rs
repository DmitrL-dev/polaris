//! SCONT1 inert world/controller data. Does not restore an owner or grant rights.
use super::*;
use serde::{Deserialize, Serialize};

fn require(ok: bool, reason: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(reason.into()) }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RngImage {
    key: [u8; 32],
    stream: u64,
    word_position: [u64; 2],
}
impl RngImage {
    fn capture(rng: &ChaCha12Rng) -> Self {
        let p = rng.get_word_pos();
        Self { key: rng.get_seed(), stream: rng.get_stream(), word_position: [p as u64, (p >> 64) as u64] }
    }
    fn restore(&self, draws: u64) -> Result<ChaCha12Rng, String> {
        let p = u128::from(self.word_position[0]) | (u128::from(self.word_position[1]) << 64);
        require(self.stream == 0 && p == u128::from(draws) * 2, "RNG stream/position/draw count")?;
        let mut rng = ChaCha12Rng::from_seed(self.key);
        rng.set_stream(self.stream);
        rng.set_word_pos(p);
        require(Self::capture(&rng) == *self, "RNG restore readback")?;
        Ok(rng)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorldImage {
    seed: u64,
    probabilities: [u64; 2],
    dwell: u64,
    reserve_max: u32,
    regen: u32,
    rich: bool,
    reserve: u32,
    draws: u64,
    rng: RngImage,
}
impl WorldImage {
    fn capture(w: &World) -> Self {
        Self { seed: w.config.seed, probabilities: [w.config.p_rich.to_bits(), w.config.p_poor.to_bits()],
            dwell: w.config.mean_dwell.to_bits(), reserve_max: w.config.reserve_max.to_bits(),
            regen: w.config.regen.to_bits(), rich: w.rich, reserve: w.reserve.to_bits(),
            draws: w.draws, rng: RngImage::capture(&w.rng) }
    }
    fn restore(&self, cycle: u64) -> Result<World, String> {
        let config = StakesWorldConfig { seed: self.seed,
            p_rich: f64::from_bits(self.probabilities[0]), p_poor: f64::from_bits(self.probabilities[1]),
            mean_dwell: f64::from_bits(self.dwell), reserve_max: f32::from_bits(self.reserve_max),
            regen: f32::from_bits(self.regen) };
        let probability = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
        require(probability(config.p_rich) && probability(config.p_poor)
            && config.mean_dwell.is_finite() && config.mean_dwell >= 1.0
            && config.reserve_max.is_finite() && config.reserve_max > 0.0
            && config.regen.is_finite() && config.regen >= 0.0, "world config")?;
        let expected = cycle.checked_mul(2).and_then(|v| v.checked_add(1)).ok_or("world cycle overflow")?;
        require(self.draws == expected, "world draws/cycle")?;
        let reserve = f32::from_bits(self.reserve);
        require(reserve.is_finite() && (0.0..=config.reserve_max).contains(&reserve), "world reserve")?;
        require(self.rng.key == ChaCha12Rng::seed_from_u64(config.seed).get_seed(), "world seed/key")?;
        let rng = self.rng.restore(self.draws)?;
        // No World::new: no replacement reserve or initial hidden-mode draw.
        Ok(World { config, rng, rich: self.rich, reserve, draws: self.draws })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionImage {
    cycle: usize, cell: usize, age: usize, failures: u32,
    score: u64, exploration: u64, proposed_request: bool, score_after: u64, updates: u64,
}
impl DecisionImage {
    fn capture(d: &StakesLearningDecision) -> Self {
        Self { cycle: d.cycle, cell: d.cell, age: d.age, failures: d.failures,
            score: d.score.to_bits(), exploration: d.exploration.to_bits(), proposed_request: d.proposed_request,
            score_after: d.score_after.to_bits(), updates: d.updates }
    }
    fn restore(&self) -> StakesLearningDecision {
        StakesLearningDecision { cycle: self.cycle, cell: self.cell, age: self.age, failures: self.failures,
            score: f64::from_bits(self.score), exploration: f64::from_bits(self.exploration),
            proposed_request: self.proposed_request, score_after: f64::from_bits(self.score_after), updates: self.updates }
    }
}

/// NRLEARN1: the value learner's last decision, as bits.
#[cfg(feature = "native-resident-learn-v1")]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LearnDecisionImage { cycle: usize, belief: u64, reserve: u64, gain: u64 }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum ControllerImage {
    ChangeDetect { r: u32, period: u32, active: bool, fails: u32, wait: u32 },
    Habit { k: u32 },
    TemporalProbe { enabled: bool, q: [u64; 25], last_request: Option<usize>, failures: u32,
        updates: u64, exploration_draws: u64, rng: RngImage, last_decision: Option<DecisionImage> },
    #[cfg(feature = "native-resident-sense-v1")]
    Sensing { cue_q: u64, cue_seed: u64, cue_draws: u64, cue_rng: RngImage, q: Vec<u64>,
        last_request: Option<usize>, failures: u32, updates: u64, exploration_draws: u64, rng: RngImage,
        last_decision: Option<DecisionImage> },
    #[cfg(feature = "native-resident-learn-v1")]
    Learning { cue_q: u64, cue_seed: u64, cue_draws: u64, cue_rng: RngImage, b: Vec<u64>, w: Vec<u64>,
        cur: usize, cued: usize, obs: Option<bool>, reserve: u64, ledger_cur: usize, took: u64, updates: u64,
        last_decision: Option<LearnDecisionImage> },
    #[cfg(feature = "native-resident-lfp-v1")]
    LearningLfp { eps: u64, cue_q: u64, cue_seed: u64, cue_draws: u64, cue_rng: RngImage, b: Vec<u64>, w: Vec<u64>,
        cur: usize, cued: usize, obs: Option<bool>, reserve: u64, ledger_cur: usize, took: u64, updates: u64,
        last_decision: Option<LearnDecisionImage> },
}
impl ControllerImage {
    fn capture(c: &Controller) -> Self {
        match c {
            Controller::ChangeDetect { r, period, active, fails, wait } => Self::ChangeDetect {
                r: *r, period: *period, active: *active, fails: *fails, wait: *wait },
            Controller::Habit { k } => Self::Habit { k: *k },
            Controller::TemporalProbe(c) => Self::TemporalProbe {
                enabled: c.state.enabled, q: c.state.q.map(f64::to_bits), last_request: c.state.last_request,
                failures: c.state.failures, updates: c.state.updates, exploration_draws: c.state.exploration_draws,
                rng: RngImage::capture(&c.rng), last_decision: c.last_decision.as_ref().map(DecisionImage::capture) },
            #[cfg(feature = "native-resident-sense-v1")]
            Controller::Sensing(c) => Self::Sensing {
                cue_q: c.cue_q.to_bits(), cue_seed: c.cue_seed, cue_draws: c.cue_draws, cue_rng: RngImage::capture(&c.cue_rng),
                q: c.q.iter().map(|v| v.to_bits()).collect(), last_request: c.last_request, failures: c.failures,
                updates: c.updates, exploration_draws: c.exploration_draws, rng: RngImage::capture(&c.rng),
                last_decision: c.last_decision.as_ref().map(DecisionImage::capture) },
            #[cfg(feature = "native-resident-learn-v1")]
            Controller::Learning(c) => Self::Learning {
                cue_q: c.cue_q.to_bits(), cue_seed: c.cue_seed, cue_draws: c.cue_draws, cue_rng: RngImage::capture(&c.cue_rng),
                b: c.b.iter().map(|v| v.to_bits()).collect(), w: c.w.iter().map(|v| v.to_bits()).collect(),
                cur: c.cur, cued: c.cued, obs: c.obs, reserve: c.reserve.to_bits(), ledger_cur: c.ledger_cur,
                took: c.took.to_bits(), updates: c.updates,
                last_decision: c.last_decision.as_ref().map(|d| LearnDecisionImage { cycle: d.cycle,
                    belief: d.belief.to_bits(), reserve: d.reserve.to_bits(), gain: d.gain.to_bits() }) },
            #[cfg(feature = "native-resident-lfp-v1")]
            Controller::LearningLfp(c) => Self::LearningLfp {
                eps: c.eps.to_bits(), cue_q: c.cue_q.to_bits(), cue_seed: c.cue_seed, cue_draws: c.cue_draws,
                cue_rng: RngImage::capture(&c.cue_rng),
                b: c.b.iter().map(|v| v.to_bits()).collect(), w: c.w.iter().map(|v| v.to_bits()).collect(),
                cur: c.cur, cued: c.cued, obs: c.obs, reserve: c.reserve.to_bits(), ledger_cur: c.ledger_cur,
                took: c.took.to_bits(), updates: c.updates,
                last_decision: c.last_decision.as_ref().map(|d| LearnDecisionImage { cycle: d.cycle,
                    belief: d.belief.to_bits(), reserve: d.reserve.to_bits(), gain: d.gain.to_bits() }) },
        }
    }
    fn restore(&self, cycle: usize, _expected_lfp_cues: Option<u64>) -> Result<Controller, String> {
        match self {
            Self::ChangeDetect { r, period, active, fails, wait } => {
                require(*r > 0 && *period > 0 && *wait < *period
                    && if *active { *fails < *r && *wait == 0 } else { *fails == *r }, "CD state")?;
                Ok(Controller::ChangeDetect { r: *r, period: *period, active: *active, fails: *fails, wait: *wait })
            }
            Self::Habit { k } => {
                require(*k > 0, "Habit period")?;
                Ok(Controller::Habit { k: *k })
            }
            Self::TemporalProbe { enabled, q, last_request, failures, updates, exploration_draws, rng, last_decision } => {
                let q = q.map(f64::from_bits);
                require(q.iter().all(|v| v.is_finite() && (0.0..=f64::from(PORTION)).contains(v)), "learner Q")?;
                require(*failures <= 3 && *updates <= *exploration_draws && *exploration_draws <= cycle as u64,
                    "learner counters")?;
                require(last_request.map_or(true, |r| r > 0 && r <= cycle)
                    && (last_request.is_some() || (*failures == 0 && *updates == 0)), "learner request history")?;
                require(*enabled || (*updates == 0 && q == [5.0; 25]), "frozen learner changed")?;
                require(last_decision.is_some() == (*exploration_draws > 0), "learner decision presence")?;
                let decision = last_decision.as_ref().map(DecisionImage::restore);
                if let Some(d) = &decision {
                    let bin = [1, 2, 4, 8, 16].iter().filter(|&&bound| d.age > bound).count();
                    let cell = if d.age == 0 { 24 } else { d.failures as usize * 6 + bin };
                    require(d.cycle > 0 && d.cycle <= cycle && d.age <= d.cycle && d.failures <= 3
                        && d.cell == cell && d.cell < 25 && d.updates == *updates
                        && d.score.is_finite() && (0.0..=10.0).contains(&d.score)
                        && d.score_after.to_bits() == q[d.cell].to_bits()
                        && d.exploration.is_finite() && (0.0..1.0).contains(&d.exploration)
                        && d.proposed_request == (d.score > 1.0 || d.exploration < 1.0 / 32.0), "learner decision")?;
                }
                Ok(Controller::TemporalProbe(Box::new(TemporalController {
                    state: StakesLearningState { enabled: *enabled, q, last_request: *last_request,
                        failures: *failures, updates: *updates, exploration_draws: *exploration_draws },
                    rng: rng.restore(*exploration_draws)?, last_decision: decision,
                })))
            }
            #[cfg(feature = "native-resident-sense-v1")]
            Self::Sensing { cue_q, cue_seed, cue_draws, cue_rng, q, last_request, failures, updates,
                exploration_draws, rng, last_decision } => {
                let cue_q = f64::from_bits(*cue_q);
                require(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q), "sense reliability")?;
                require(*cue_draws == cycle as u64, "one cue draw per cycle")?;
                require(cue_rng.key == ChaCha12Rng::seed_from_u64(*cue_seed).get_seed(), "cue seed/key")?;
                require(q.len() == 50, "sense table size")?;
                let mut table = [0.0f64; 50];
                for (t, v) in table.iter_mut().zip(q.iter()) {
                    *t = f64::from_bits(*v);
                }
                require(table.iter().all(|v| v.is_finite() && (0.0..=f64::from(PORTION)).contains(v)), "sense Q")?;
                require(*failures <= 3 && *updates <= *exploration_draws && *exploration_draws <= cycle as u64,
                    "sense counters")?;
                require(last_request.map_or(true, |r| r > 0 && r <= cycle)
                    && (last_request.is_some() || (*failures == 0 && *updates == 0)), "sense request history")?;
                require(last_decision.is_some() == (*exploration_draws > 0), "sense decision presence")?;
                let decision = last_decision.as_ref().map(DecisionImage::restore);
                if let Some(d) = &decision {
                    let bin = [1, 2, 4, 8, 16].iter().filter(|&&bound| d.age > bound).count();
                    let base = if d.age == 0 { 24 } else { d.failures as usize * 6 + bin };
                    require(d.cycle > 0 && d.cycle <= cycle && d.age <= d.cycle && d.failures <= 3
                        && (d.cell == base || d.cell == base + 25) && d.updates == *updates
                        && d.score.is_finite() && (0.0..=10.0).contains(&d.score)
                        && d.score_after.to_bits() == table[d.cell].to_bits()
                        && d.exploration.is_finite() && (0.0..1.0).contains(&d.exploration)
                        && d.proposed_request == (d.score > 1.0 || d.exploration < 1.0 / 32.0), "sense decision")?;
                }
                Ok(Controller::Sensing(Box::new(SenseController { cue_q, cue_seed: *cue_seed,
                    cue_rng: cue_rng.restore(*cue_draws)?, cue_draws: *cue_draws, q: table,
                    last_request: *last_request, failures: *failures, updates: *updates,
                    exploration_draws: *exploration_draws, rng: rng.restore(*exploration_draws)?,
                    last_decision: decision })))
            }
            #[cfg(feature = "native-resident-learn-v1")]
            Self::Learning { cue_q, cue_seed, cue_draws, cue_rng, b, w, cur, cued, obs, reserve, ledger_cur, took,
                updates, last_decision } => {
                use resident_learner::{LearnController, LearnDecision, N_LAWS, RESERVE_MAX_INNATE};
                let cue_q = f64::from_bits(*cue_q);
                require(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q), "learner sense reliability")?;
                require(*cue_draws == cycle as u64, "one cue draw per cycle")?;
                require(cue_rng.key == ChaCha12Rng::seed_from_u64(*cue_seed).get_seed(), "cue seed/key")?;
                require(b.len() == N_LAWS && w.len() == N_LAWS, "learner law sets")?;
                let b: Vec<f64> = b.iter().map(|v| f64::from_bits(*v)).collect();
                let w: Vec<f64> = w.iter().map(|v| f64::from_bits(*v)).collect();
                require(b.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && w.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && (w.iter().fold(0.0, |a, x| a + x) - 1.0).abs() < 1e-9, "learner beliefs/weights")?;
                require(*cued <= cycle && *cur == (*cued).max(1) && *ledger_cur == *cur, "learner clocks")?;
                let reserve = f64::from_bits(*reserve);
                let took = f64::from_bits(*took);
                require(reserve.is_finite() && (0.0..=RESERVE_MAX_INNATE).contains(&reserve)
                    && took.is_finite() && (0.0..=f64::from(PORTION)).contains(&took)
                    && match obs { None => took == 0.0, Some(x) => *x == (took > 0.0) }, "learner ledger")?;
                require(*updates <= *cued as u64 && (obs.is_none() || *updates > 0), "learner observations")?;
                require(last_decision.is_some() == (*cued > 0), "learner decision presence")?;
                let decision = match last_decision {
                    Some(d) => {
                        let d = LearnDecision { cycle: d.cycle, belief: f64::from_bits(d.belief),
                            reserve: f64::from_bits(d.reserve), gain: f64::from_bits(d.gain) };
                        require(d.cycle == *cued && d.reserve.to_bits() == reserve.to_bits()
                            && d.belief.is_finite() && (0.0..=1.0).contains(&d.belief)
                            && d.gain.is_finite() && d.gain >= 0.0, "learner decision")?;
                        Some(d)
                    }
                    None => None,
                };
                Ok(Controller::Learning(Box::new(LearnController { cue_q, cue_seed: *cue_seed,
                    cue_rng: cue_rng.restore(*cue_draws)?, cue_draws: *cue_draws, b, w, cur: *cur, cued: *cued,
                    obs: *obs, reserve, ledger_cur: *ledger_cur, took, updates: *updates, last_decision: decision })))
            }
            #[cfg(feature = "native-resident-lfp-v1")]
            Self::LearningLfp { eps, cue_q, cue_seed, cue_draws, cue_rng, b, w, cur, cued, obs, reserve, ledger_cur, took,
                updates, last_decision } => {
                use resident_learner::{LearnDecision, N_LAWS, RESERVE_MAX_INNATE};
                use resident_lfp_learner::LfpController;
                let eps = f64::from_bits(*eps);
                require(eps.is_finite() && (0.0..1.0).contains(&eps), "forgetting rate")?;
                let cue_q = f64::from_bits(*cue_q);
                require(cue_q.is_finite() && (0.5..=1.0).contains(&cue_q), "learner sense reliability")?;
                require(*cue_draws == _expected_lfp_cues.unwrap_or(cycle as u64) && *cue_draws <= cycle as u64,
                    "cue draws differ from admitted ledger")?;
                require(cue_rng.key == ChaCha12Rng::seed_from_u64(*cue_seed).get_seed(), "cue seed/key")?;
                require(b.len() == N_LAWS && w.len() == N_LAWS, "learner law sets")?;
                let b: Vec<f64> = b.iter().map(|v| f64::from_bits(*v)).collect();
                let w: Vec<f64> = w.iter().map(|v| f64::from_bits(*v)).collect();
                require(b.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && w.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && (w.iter().fold(0.0, |a, x| a + x) - 1.0).abs() < 1e-9, "learner beliefs/weights")?;
                require(*cued <= cycle && *cur == (*cued).max(1) && *ledger_cur == *cur, "learner clocks")?;
                let reserve = f64::from_bits(*reserve);
                let took = f64::from_bits(*took);
                require(reserve.is_finite() && (0.0..=RESERVE_MAX_INNATE).contains(&reserve)
                    && took.is_finite() && (0.0..=f64::from(PORTION)).contains(&took)
                    && match obs { None => took == 0.0, Some(x) => *x == (took > 0.0) }, "learner ledger")?;
                require(*updates <= *cued as u64 && (obs.is_none() || *updates > 0), "learner observations")?;
                require(last_decision.is_some() == (*cued > 0), "learner decision presence")?;
                let decision = match last_decision {
                    Some(d) => {
                        let d = LearnDecision { cycle: d.cycle, belief: f64::from_bits(d.belief),
                            reserve: f64::from_bits(d.reserve), gain: f64::from_bits(d.gain) };
                        require(d.cycle == *cued && d.reserve.to_bits() == reserve.to_bits()
                            && d.belief.is_finite() && (0.0..=1.0).contains(&d.belief)
                            && d.gain.is_finite() && d.gain >= 0.0, "learner decision")?;
                        Some(d)
                    }
                    None => None,
                };
                Ok(Controller::LearningLfp(Box::new(LfpController { eps, cue_q, cue_seed: *cue_seed,
                    cue_rng: cue_rng.restore(*cue_draws)?, cue_draws: *cue_draws, b, w, cur: *cur, cued: *cued,
                    obs: *obs, reserve, ledger_cur: *ledger_cur, took, updates: *updates, last_decision: decision })))
            }
        }
    }
}

/// No owner, resource authority, lease or session constructor is exposed here.
/// Caller must validate owner/profile/ledger/dead consistency before any use.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DataImage {
    schema: String, cycle: usize, dead: bool, world: WorldImage, controller: ControllerImage,
}
impl DataImage {
    #[cfg(test)]
    pub(super) fn capture(world:&World,controller:&Controller,cycle:usize,dead:bool)->Result<Self,String>{
        Self::capture_lfp_cues(world,controller,cycle,dead,None)
    }
    pub(super) fn capture_lfp_cues(world:&World,controller:&Controller,cycle:usize,dead:bool,expected:Option<u64>)->Result<Self,String>{
        let image=Self{schema:"scont1-inert-world-controller-v1".into(),cycle,dead,
            world:WorldImage::capture(world),controller:ControllerImage::capture(controller)};
        image.restore_data_lfp_cues(expected)?;Ok(image)
    }
    pub(super) fn restore_data(&self)->Result<(World,Controller,usize,bool),String>{self.restore_data_lfp_cues(None)}
    pub(super) fn restore_data_lfp_cues(&self,expected:Option<u64>)->Result<(World,Controller,usize,bool),String>{
        require(self.schema=="scont1-inert-world-controller-v1","data schema")?;
        if expected.is_some(){
            require(cfg!(feature="native-resident-paid-look-v1"),"paid perception feature required")?;
            #[cfg(feature="native-resident-lfp-v1")]
            require(matches!(self.controller,ControllerImage::LearningLfp{..}),"LFP cue ledger required")?;
        }
        let world=self.world.restore(self.cycle as u64)?;
        let controller=self.controller.restore(self.cycle,expected)?;
        Ok((world,controller,self.cycle,self.dead))
    }
    #[cfg(feature="native-resident-paid-look-v1")]
    pub(super) fn cue_fixtures(world:&World,controller:&Controller,cycle:usize,dead:bool,expected:u64)->Result<serde_json::Value,String>{
        let image=Self::capture_lfp_cues(world,controller,cycle,dead,Some(expected))?;
        let missing_rejected=image.restore_data().is_err();
        require(missing_rejected==(expected<cycle as u64),"default codec must remain strict")?;
        require(image.restore_data_lfp_cues(Some(expected.checked_add(1).ok_or("overflow")?)).is_err(),"wrong ledger accepted")?;
        let mut bad=image.clone();
        if let ControllerImage::LearningLfp{cue_draws,..}=&mut bad.controller{*cue_draws+=1;}else{return Err("LFP".into());}
        require(bad.restore_data_lfp_cues(Some(expected)).is_err(),"altered count accepted")?;
        let mut rng_bad=image.clone();
        if let ControllerImage::LearningLfp{cue_rng,..}=&mut rng_bad.controller{cue_rng.word_position[0]^=2;}
        require(rng_bad.restore_data_lfp_cues(Some(expected)).is_err(),"RNG/count disagreement accepted")?;
        Ok(serde_json::json!({"status":"LFP_CUE_CODEC_EXACT","cycle":cycle,"expected_cues":expected,
            "default_rejects_sparse":missing_rejected,"wrong_ledger_rejected":true,"wrong_count_rejected":true,"wrong_rng_rejected":true,
            "new_births":0,"native_calls":0}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> StakesWorldConfig {
        StakesWorldConfig { seed: 0x53434f4e54314431, p_rich: 0.65, p_poor: 0.0,
            mean_dwell: 40.0, reserve_max: 100.0, regen: 3.0 }
    }
    // Synthetic mechanical receipts only: no Organism, native step or live ATP.
    fn tick(w: &mut World, c: &mut Controller, t: usize) {
        let draw = w.uniform();
        let switch = w.uniform();
        if c.decide(t) {
            let p = if w.rich { w.config.p_rich } else { w.config.p_poor };
            let amount = if draw < p { w.reserve.min(PORTION) } else { 0.0 };
            w.reserve -= amount;
            c.observe(t, amount);
        }
        w.reserve = (w.reserve + w.config.regen).min(w.config.reserve_max);
        if switch < 1.0 / w.config.mean_dwell { w.rich = !w.rich; }
    }
    fn image() -> DataImage {
        let (mut w, mut c) = (World::new(config()), Controller::new(StakesPolicy::TemporalProbe {
            learn: true, exploration_seed: 0x53434f4e54315231 }));
        for t in 1..=97 { tick(&mut w, &mut c, t); }
        DataImage::capture(&w, &c, 97, false).unwrap()
    }
    #[test]
    fn all_policies_roundtrip_and_exact_future_mechanics() {
        for policy in [StakesPolicy::Habit { k: 3 }, StakesPolicy::ChangeDetect { r: 3, period: 3 },
            StakesPolicy::TemporalProbe { learn: true, exploration_seed: 34 },
            StakesPolicy::TemporalProbe { learn: false, exploration_seed: 34 }] {
            let (mut w, mut c) = (World::new(config()), Controller::new(policy));
            for boundary in [0, 1, 31, 32, 33, 97, 160] {
                let mut previous = 0;
                // Advance the original synthetic fixture to each capture boundary.
                if boundary > 0 { previous = match boundary { 1 => 0, 31 => 1, 32 => 31, 33 => 32, 97 => 33, _ => 97 }; }
                for t in previous+1..=boundary { tick(&mut w, &mut c, t); }
                let a = DataImage::capture(&w, &c, boundary, false).unwrap();
                let wire = serde_json::to_vec(&a).unwrap();
                let b: DataImage = serde_json::from_slice(&wire).unwrap();
                let (mut w2, mut c2, t, dead) = b.restore_data().unwrap();
                assert_eq!(a, DataImage::capture(&w2, &c2, t, dead).unwrap());
                // Data-only branches never own a body or live resource ledger.
                let mut w1 = World { config: w.config, rng: w.rng.clone(), rich: w.rich,
                    reserve: w.reserve, draws: w.draws };
                let mut c1 = c.clone();
                for step in t+1..=t+80 {
                    tick(&mut w1, &mut c1, step); tick(&mut w2, &mut c2, step);
                    assert_eq!(DataImage::capture(&w1, &c1, step, false).unwrap(),
                        DataImage::capture(&w2, &c2, step, false).unwrap());
                }
            }
        }
    }
    #[test]
    fn missing_rng_unknown_fields_and_bad_schema_rejected() {
        let a = image();
        let mut wire = serde_json::to_value(&a).unwrap();
        wire["world"].as_object_mut().unwrap().remove("rng");
        assert!(serde_json::from_value::<DataImage>(wire).is_err());
        let mut wire = serde_json::to_value(&a).unwrap(); wire["extra"] = true.into();
        assert!(serde_json::from_value::<DataImage>(wire).is_err());
        let mut b = a; b.schema.push('x'); assert!(b.restore_data().is_err());
    }
    #[test]
    fn corrupt_positions_counters_and_resources_rejected() {
        let a = image();
        let mut b = a.clone(); b.world.rng.word_position[0] += 1; assert!(b.restore_data().is_err());
        let mut b = a.clone(); b.world.rng.stream = 1; assert!(b.restore_data().is_err());
        let mut b = a.clone(); b.world.rng.key[0] ^= 1; assert!(b.restore_data().is_err());
        let mut b = a.clone(); b.world.draws -= 1; assert!(b.restore_data().is_err());
        let mut b = a.clone(); b.world.reserve = (-1.0f32).to_bits(); assert!(b.restore_data().is_err());
        let mut b = a.clone(); b.cycle += 1; assert!(b.restore_data().is_err());
        let mut b = a.clone();
        if let ControllerImage::TemporalProbe { failures, .. } = &mut b.controller { *failures = 4; }
        assert!(b.restore_data().is_err());
        let mut b = a.clone();
        if let ControllerImage::TemporalProbe { q, .. } = &mut b.controller { q[0] = f64::NAN.to_bits(); }
        assert!(b.restore_data().is_err());
        let mut b = a;
        if let ControllerImage::TemporalProbe { rng, .. } = &mut b.controller { rng.word_position[0] += 2; }
        assert!(b.restore_data().is_err());
    }
    #[test]
    fn comparison_detects_consumed_field_mutation() {
        let a = image();
        let mut b = a.clone(); b.world.rich = !b.world.rich;
        assert_ne!(a, b);
        let (mut wa, _, _, _) = a.restore_data().unwrap();
        let (mut wb, _, _, _) = b.restore_data().unwrap();
        // A forced common paid-probe schedule isolates the consumed hidden regime.
        let mut differentiated = false;
        for _ in 0..256 {
            let draw = wa.uniform(); assert_eq!(draw.to_bits(), wb.uniform().to_bits());
            let pa = if wa.rich { wa.config.p_rich } else { wa.config.p_poor };
            let pb = if wb.rich { wb.config.p_rich } else { wb.config.p_poor };
            differentiated |= (draw < pa) != (draw < pb);
        }
        assert!(differentiated);
    }
}
