//! NRLEARN1: the NLEARN1 value learner (`stakes_learn.rs`, S0.65 of RHARV3) as a resident
//! controller that owns its cue channel, so that its whole state lives in the resident's body.
//! Innate: the form of the world, the meaning of the cue, the reserve's size and regeneration, the
//! RTP1 intent rule and a Gaussian prior on p_rich at 0.65 (sd 0.05). Learned: p_rich, the switch
//! hazard and the cue quality, as exact Bayes over 19 x 7 x 10 law sets. Arithmetic follows the
//! Python twin operation for operation; the law sets are not stored, they are the fixed grids.
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;

pub(crate) const N_LAWS: usize = 19 * 7 * 10;
const THRESHOLD: f64 = 2.0;
const P_POOR_INNATE: f64 = 0.0;
pub(crate) const RESERVE_MAX_INNATE: f64 = 100.0;
const REGEN_INNATE: f64 = 3.0;
const PORTION: f32 = 10.0;
const COST: f32 = 1.0;
const MIN_POST_ATTEMPT: f32 = 1.0;
const REPAIR_REACH: f32 = 2.0 + 1.0 + COST + MIN_POST_ATTEMPT;
pub(crate) const P_GRID: [f64; 19] = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
    0.8, 0.85, 0.9, 0.95];
pub(crate) const H_GRID: [f64; 7] = [1.0 / 5.0, 1.0 / 10.0, 1.0 / 20.0, 1.0 / 40.0, 1.0 / 80.0, 1.0 / 160.0, 1.0 / 320.0];
pub(crate) const Q_GRID: [f64; 10] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
/// exp(-(p - 0.65)^2 / (2 * 0.05^2)) for each p of P_GRID, bit for bit as NLEARN1 and its twin.
pub(crate) const PRIOR_P_BITS: [u64; 19] = [
    0x397175af0cf60f0b, 0x3a7a4c9bf9a78412, 0x3b6d257d547e0879, 0x3c47c432199df589, 0x3d0c8464f7616468,
    0x3db92d07d6f15a44, 0x3e505a628c699fa1, 0x3ecf42ed3f68e6a0, 0x3f35fc21041027ad, 0x3f86c0504695c417,
    0x3fc152aaa3bf81d2, 0x3fe368b2fc6f9606, 0x3ff0000000000000, 0x3fe368b2fc6f9612, 0x3fc152aaa3bf81d2,
    0x3f86c0504695c417, 0x3f35fc21041027ce, 0x3ecf42ed3f68e6a0, 0x3e505a628c699fe2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LearnAct { Idle, Request, Repair }

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub(crate) struct LearnDecision {
    pub(crate) cycle: usize,
    pub(crate) belief: f64,
    pub(crate) reserve: f64,
    pub(crate) gain: f64,
}

/// The fixed law sets in the twin's order: p outer, hazard, q inner.
pub(crate) fn law(i: usize) -> (f64, f64, f64) {
    (P_GRID[i / 70], H_GRID[(i / 10) % 7], Q_GRID[i % 10])
}

/// Left-to-right sum from zero, as Python's sum().
fn total(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |a, x| a + x)
}

#[derive(Clone, Debug)]
pub(crate) struct LearnController {
    pub(crate) cue_q: f64,
    pub(crate) cue_seed: u64,
    pub(crate) cue_rng: ChaCha12Rng,
    pub(crate) cue_draws: u64,
    pub(crate) b: Vec<f64>,
    pub(crate) w: Vec<f64>,
    pub(crate) cur: usize,
    pub(crate) cued: usize,
    pub(crate) obs: Option<bool>,
    pub(crate) reserve: f64,
    pub(crate) ledger_cur: usize,
    pub(crate) took: f64,
    pub(crate) updates: u64,
    pub(crate) last_decision: Option<LearnDecision>,
}

impl LearnController {
    pub(crate) fn new(cue_q: f64, cue_seed: u64) -> Self {
        let raw: Vec<f64> = (0..N_LAWS).map(|i| f64::from_bits(PRIOR_P_BITS[i / 70])).collect();
        let sum = total(&raw);
        Self { cue_q, cue_seed, cue_rng: ChaCha12Rng::seed_from_u64(cue_seed), cue_draws: 0, b: vec![0.5; N_LAWS],
            w: raw.iter().map(|x| x / sum).collect(), cur: 1, cued: 0, obs: None, reserve: RESERVE_MAX_INNATE,
            ledger_cur: 1, took: 0.0, updates: 0, last_decision: None }
    }

    /// One cue draw per cycle: the bit about the current regime and the draw behind it.
    pub(crate) fn sense(&mut self, rich: bool) -> (bool, f64) {
        let draw = (self.cue_rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        self.cue_draws += 1;
        (if draw < self.cue_q { rich } else { !rich }, draw)
    }

    fn weigh(&mut self, pred: &[f64]) {
        let w: Vec<f64> = self.w.iter().zip(pred).map(|(wi, pi)| wi * pi).collect();
        let sum = total(&w);
        self.w = w.iter().map(|wi| wi / sum).collect();
    }

    fn belief(&mut self, t: usize, cue: bool) -> f64 {
        while self.cur < t {
            if let Some(obs) = self.obs.take() {
                let hit_p = if obs { P_POOR_INNATE } else { 1.0 - P_POOR_INNATE };
                let mut pred = Vec::with_capacity(N_LAWS);
                for (i, bi) in self.b.iter_mut().enumerate() {
                    let p = law(i).0;
                    let hit_r = if obs { p } else { 1.0 - p };
                    let den = *bi * hit_r + (1.0 - *bi) * hit_p;
                    *bi = *bi * hit_r / den;
                    pred.push(den);
                }
                self.weigh(&pred);
            }
            for (i, bi) in self.b.iter_mut().enumerate() {
                let h = law(i).1;
                *bi = *bi * (1.0 - h) + (1.0 - *bi) * h;
            }
            self.cur += 1;
        }
        if self.cued < t {
            let mut pred = Vec::with_capacity(N_LAWS);
            for (i, bi) in self.b.iter_mut().enumerate() {
                let q = law(i).2;
                let (lr, lp) = if cue { (q, 1.0 - q) } else { (1.0 - q, q) };
                let den = *bi * lr + (1.0 - *bi) * lp;
                *bi = *bi * lr / den;
                pred.push(den);
            }
            self.weigh(&pred);
            self.cued = t;
        }
        let mix: Vec<f64> = self.w.iter().zip(&self.b).map(|(wi, bi)| wi * bi).collect();
        total(&mix)
    }

    fn ledger_to(&mut self, t: usize) -> f64 {
        while self.ledger_cur < t {
            self.reserve = (self.reserve - self.took + REGEN_INNATE).min(RESERVE_MAX_INNATE);
            self.took = 0.0;
            self.ledger_cur += 1;
        }
        self.reserve
    }

    /// The decision of an alive cycle; called once per alive cycle, after the cue draw.
    pub(crate) fn act(&mut self, t: usize, cue: bool, atp: f32, damaged: bool) -> LearnAct {
        let belief = self.belief(t, cue);
        let reserve = self.ledger_to(t);
        let portion = f64::from(PORTION).min(reserve);
        let parts: Vec<f64> = self.w.iter().zip(&self.b).enumerate()
            .map(|(i, (wi, bi))| wi * (bi * law(i).0 * portion + (1.0 - bi) * P_POOR_INNATE * portion)).collect();
        let gain = total(&parts);
        self.last_decision = Some(LearnDecision { cycle: t, belief, reserve, gain });
        if !(gain > THRESHOLD) {
            LearnAct::Idle
        } else if !damaged {
            if atp - COST >= MIN_POST_ATTEMPT { LearnAct::Request } else { LearnAct::Idle }
        } else if atp >= REPAIR_REACH {
            LearnAct::Repair
        } else {
            LearnAct::Idle
        }
    }

    /// Private synchronous path, called only after the resident's actual paid Request.
    pub(crate) fn observe(&mut self, t: usize, received: f32) {
        assert!(t == self.cur && t == self.ledger_cur && t == self.cued, "observe the current cycle");
        assert!(self.obs.is_none(), "duplicate observation");
        assert!(received.is_finite() && (0.0..=PORTION).contains(&received));
        self.obs = Some(received > 0.0);
        self.took = f64::from(received);
        self.updates += 1;
    }

    /// Posterior means of p_rich and q and the posterior mode of the hazard.
    pub(crate) fn posterior(&self) -> (f64, f64, f64) {
        let p = total(&self.w.iter().enumerate().map(|(i, w)| w * law(i).0).collect::<Vec<_>>());
        let q = total(&self.w.iter().enumerate().map(|(i, w)| w * law(i).2).collect::<Vec<_>>());
        let mut mass = [0.0f64; 7];
        for (i, w) in self.w.iter().enumerate() {
            mass[(i / 10) % 7] += w;
        }
        let best = (0..7).fold(0, |b, k| if mass[k] > mass[b] { k } else { b });
        (p, q, H_GRID[best])
    }
}
