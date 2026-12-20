//! NRLFP1: the resident value learner that forgets only the value (RDRIFT4 LFP, RCOMP2's budget-ready form).
//! Same innate form, cue channel, law grid, decision and ledger as the NRLEARN1 learner
//! (`stakes_resident_learner.rs`, unchanged); after every weight update the weights drift toward a uniform value
//! with the (hazard, q) marginal kept exactly: w(p,h,q) <- (1-eps) w + eps M(h,q) / 19, M the marginal over p.
//! Arithmetic follows the twinned Rust stand (`stand_rs`: CPython 3.12 compensated sums, the libm prior) operation
//! for operation, so that a native life can be twinned cycle by cycle against it.
use super::resident_learner::{law, LearnAct, LearnDecision, H_GRID, N_LAWS, P_GRID, RESERVE_MAX_INNATE};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha12Rng;
use super::compute_units::Work;

const THRESHOLD: f64 = 2.0;
const P_POOR_INNATE: f64 = 0.0;
const REGEN_INNATE: f64 = 3.0;
const PORTION: f32 = 10.0;
const COST: f32 = 1.0;
const MIN_POST_ATTEMPT: f32 = 1.0;
const REPAIR_REACH: f32 = 2.0 + 1.0 + COST + MIN_POST_ATTEMPT;
/// Law sets sharing a (hazard, q) pair: index k, k + 70, ..., k + 18*70.
const GROUP: usize = 70;

/// CPython 3.12 sum() over floats: the first item, then Neumaier-compensated additions, the compensation added
/// at the end when finite and nonzero.
pub(crate) fn total<I: Iterator<Item = f64>>(mut it: I) -> f64 {
    let mut s = match it.next() {
        None => return 0.0,
        Some(x) => x,
    };
    let mut c = 0.0f64;
    for x in it {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    if c != 0.0 && c.is_finite() {
        s += c;
    }
    s
}

/// The innate prior over the law sets: exp(-|p - 0.65|^2 / (2 sd^2)) with libm pow and exp, normalised.
pub(crate) fn prior() -> Vec<f64> {
    let sd = std::hint::black_box(0.05f64);
    let raw: Vec<f64> = (0..N_LAWS).map(|i| {
        let x = (P_GRID[i / 70] - 0.65).abs();
        (-x.powf(std::hint::black_box(2.0)) / (2.0 * sd * sd)).exp()
    }).collect();
    let sum = total(raw.iter().copied());
    raw.iter().map(|x| x / sum).collect()
}

/// NRLIN1: the child's prior, alpha * parent + (1 - alpha) * innate (both distributions), renormalised: the stand's
/// RLINE3B mixture followed by its grid normalisation, operation for operation.
pub(crate) fn inherited_prior(parent: &[f64], alpha: f64) -> Vec<f64> {
    assert!(parent.len() == N_LAWS && alpha.is_finite() && (0.0..=1.0).contains(&alpha));
    let mixed: Vec<f64> = parent.iter().zip(prior()).map(|(a, b)| alpha * a + (1.0 - alpha) * b).collect();
    let s = total(mixed.iter().copied());
    mixed.iter().map(|x| x / s).collect()
}

#[derive(Clone, Debug)]
pub(crate) struct LfpController {
    pub(crate) eps: f64,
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

impl LfpController {
    pub(crate) fn new(eps: f64, cue_q: f64, cue_seed: u64) -> Self {
        Self { eps, cue_q, cue_seed, cue_rng: ChaCha12Rng::seed_from_u64(cue_seed), cue_draws: 0, b: vec![0.5; N_LAWS],
            w: prior(), cur: 1, cued: 0, obs: None, reserve: RESERVE_MAX_INNATE, ledger_cur: 1, took: 0.0, updates: 0,
            last_decision: None }
    }

    /// NRLIN1: born with given law weights (an inherited, mixed prior) instead of the innate one.
    pub(crate) fn with_prior(eps: f64, cue_q: f64, cue_seed: u64, w: Vec<f64>) -> Self {
        assert!(w.len() == N_LAWS, "one weight per law set");
        Self { w, ..Self::new(eps, cue_q, cue_seed) }
    }

    /// One cue draw per cycle: the bit about the current regime and the draw behind it.
    pub(crate) fn sense(&mut self, rich: bool) -> (bool, f64) {
        let draw = (self.cue_rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        self.cue_draws += 1;
        (if draw < self.cue_q { rich } else { !rich }, draw)
    }

    /// Bayes update, then value forgetting (the stand's single-component mixture: renormalise, forget).
    fn weigh(&mut self, pred: &[f64], work: &mut Work) {
        work.weights += 1;
        let v: Vec<f64> = self.w.iter().zip(pred).map(|(a, p)| a * p).collect();
        let m = total(v.iter().copied());
        let w: Vec<f64> = v.iter().map(|x| x / m).collect();
        if self.eps == 0.0 {
            self.w = w;
            return;
        }
        work.forgetting += 1;
        let mut out: Vec<f64> = w.iter().map(|x| (1.0 - self.eps) * x).collect();
        for k in 0..GROUP {
            let share = self.eps * total((0..P_GRID.len()).map(|j| w[k + j * GROUP])) / P_GRID.len() as f64;
            for j in 0..P_GRID.len() {
                out[k + j * GROUP] += share;
            }
        }
        self.w = out;
    }

    fn belief(&mut self, t: usize, cue: bool, work: &mut Work) -> f64 {
        while self.cur < t {
            if let Some(obs) = self.obs.take() {
                work.observation += 1;
                let hit_p = if obs { P_POOR_INNATE } else { 1.0 - P_POOR_INNATE };
                let mut pred = Vec::with_capacity(N_LAWS);
                for (i, bi) in self.b.iter_mut().enumerate() {
                    let p = law(i).0;
                    let hit_r = if obs { p } else { 1.0 - p };
                    let den = *bi * hit_r + (1.0 - *bi) * hit_p;
                    *bi = *bi * hit_r / den;
                    pred.push(den);
                }
                self.weigh(&pred, work);
            }
            work.transition += 1;
            for (i, bi) in self.b.iter_mut().enumerate() {
                let h = law(i).1;
                *bi = *bi * (1.0 - h) + (1.0 - *bi) * h;
            }
            self.cur += 1;
        }
        if self.cued < t {
            work.observation += 1;
            let mut pred = Vec::with_capacity(N_LAWS);
            for (i, bi) in self.b.iter_mut().enumerate() {
                let q = law(i).2;
                let (lr, lp) = if cue { (q, 1.0 - q) } else { (1.0 - q, q) };
                let den = *bi * lr + (1.0 - *bi) * lp;
                *bi = *bi * lr / den;
                pred.push(den);
            }
            self.weigh(&pred, work);
            self.cued = t;
        }
        total(self.w.iter().zip(&self.b).map(|(wi, bi)| wi * bi))
    }

    fn ledger_to(&mut self, t: usize) -> f64 {
        while self.ledger_cur < t {
            let r = self.reserve - self.took + REGEN_INNATE;
            self.reserve = if RESERVE_MAX_INNATE < r { RESERVE_MAX_INNATE } else { r };
            self.took = 0.0;
            self.ledger_cur += 1;
        }
        self.reserve
    }

    /// The decision of an alive cycle; called once per alive cycle, after the cue draw.
    pub(crate) fn act(&mut self, t: usize, cue: bool, atp: f32, damaged: bool) -> LearnAct {
        self.act_metered(t,cue,atp,damaged).0
    }

    /// Read-only admission quote. No observation, RNG, weight or ledger mutation.
    pub(crate) fn planned_work(&self,t:usize)->Work {
        assert!(t>=self.cur,"time cannot reverse");
        let observations=u64::from(t>self.cur && self.obs.is_some())+u64::from(self.cued<t);
        Work {transition:(t-self.cur) as u64,observation:observations,weights:observations,
            forgetting:if self.eps==0.0{0}else{observations},decision:1}
    }

    /// NRLOOK1: advance past outcomes and transitions without acquiring this cycle's cue.
    pub(crate) fn planned_prepare_without_cue(&self, t: usize) -> Work {
        assert!(t >= self.cur && self.cued < t, "fresh perception cycle");
        let observations = u64::from(t > self.cur && self.obs.is_some());
        Work { transition: (t-self.cur) as u64, observation: observations, weights: observations,
            forgetting: if self.eps == 0.0 { 0 } else { observations }, decision: 0 }
    }

    pub(crate) fn prepare_without_cue(&mut self, t: usize) -> Work {
        let planned = self.planned_prepare_without_cue(t);
        let mut work = Work::default();
        let previous = self.cued;
        self.cued = t;
        self.belief(t, false, &mut work);
        self.cued = previous;
        self.ledger_to(t);
        assert_eq!(work, planned);
        work
    }

    /// None is absence of a new observation, never a false observation.
    pub(crate) fn act_optional_metered(&mut self, t: usize, cue: Option<bool>, atp: f32,
        damaged: bool) -> (LearnAct, Work) {
        assert!(self.cur == t && self.cued < t, "prepared fresh perception cycle");
        if cue.is_none() { self.cued = t; }
        self.act_metered(t, cue.unwrap_or(false), atp, damaged)
    }

    pub(crate) fn act_metered(&mut self, t: usize, cue: bool, atp: f32, damaged: bool) -> (LearnAct,Work) {
        let mut work=Work::default();
        let belief = self.belief(t, cue,&mut work);
        let reserve = self.ledger_to(t);
        let portion = if reserve < f64::from(PORTION) { reserve } else { f64::from(PORTION) };
        work.decision += 1;
        let gain = total(self.w.iter().zip(&self.b).enumerate()
            .map(|(i, (wi, bi))| wi * (bi * law(i).0 * portion + (1.0 - bi) * P_POOR_INNATE * portion)));
        self.last_decision = Some(LearnDecision { cycle: t, belief, reserve, gain });
        let action=if !(gain > THRESHOLD) {
            LearnAct::Idle
        } else if !damaged {
            if atp - COST >= MIN_POST_ATTEMPT { LearnAct::Request } else { LearnAct::Idle }
        } else if atp >= REPAIR_REACH {
            LearnAct::Repair
        } else {
            LearnAct::Idle
        };
        (action,work)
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

    /// Posterior means of p_rich and q and the posterior mode of the hazard (the stand's order and sums).
    pub(crate) fn posterior(&self) -> (f64, f64, f64) {
        let p = total(self.w.iter().enumerate().map(|(i, w)| w * law(i).0));
        let q = total(self.w.iter().enumerate().map(|(i, w)| w * law(i).2));
        let mut mass = [0.0f64; 7];
        for (i, w) in self.w.iter().enumerate() {
            mass[(i / 10) % 7] += w;
        }
        let best = (0..7).fold(0, |b, k| if mass[k] > mass[b] { k } else { b });
        (p, q, H_GRID[best])
    }
}
