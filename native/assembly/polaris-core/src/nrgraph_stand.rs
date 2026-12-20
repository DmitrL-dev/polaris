//! The RESIDENT stand core in Rust, a twin of the frozen Python stands (library part of stand_rs).
//!
//! The Python stands (rtp1_stand, rceil1, rperc1, rharv1, rworld1, rdrift2..4, rline1, rlook1..3) stay the
//! reference. This core reproduces their lives float for float: the same ChaCha12 uniforms, the same order of
//! every floating-point operation, CPython 3.12's compensated sum(). It is trusted only after a twin check
//! against the Python stand on seeds outside every evaluation set (tools/stand_rs_twin.py). Experiments include
//! this file by path and must not change it; a change needs a new twin.

#![allow(dead_code)]

// RESIDENT2 contract (rtp1_stand).
pub const A0: f64 = 60.0;
pub const CAP: f64 = 1500.0;
pub const K: f64 = 100.0;
pub const REGEN: f64 = 3.0;
pub const COST: f64 = 1.0;
pub const PORTION: f64 = 10.0;
pub const MIN_POST: f64 = 1.0;
pub const PRICE: f64 = 2.0;
pub const SERVICE: u32 = 4;
pub const REPAIR_REACH: f64 = PRICE + 1.0 + COST + MIN_POST;
pub const H: usize = 400;
// Learner (rharv1, rmem1, rdrift2).
pub const C: f64 = 2.0;
pub const DWELL: f64 = 40.0;
pub const Q: f64 = 0.8;
pub const P_GRID: [f64; 19] = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
pub const H_GRID: [f64; 7] = [1.0 / 5.0, 1.0 / 10.0, 1.0 / 20.0, 1.0 / 40.0, 1.0 / 80.0, 1.0 / 160.0, 1.0 / 320.0];
pub const Q_GRID: [f64; 10] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
pub const MIX: f64 = 0.5;

// ------------------------------------------------------------------ uniforms (rng_reference)

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Uniforms {
    pub key: [u32; 8],
    pub counter: u64,
    pub buf: [f64; 8],
    pub idx: usize,
}

impl Uniforms {
    pub fn new(mut seed: u64) -> Self {
        let mut key = [0u32; 8];
        for k in key.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(11634580027462260723);
            let x = (((seed >> 18) ^ seed) >> 27) as u32;
            let rot = (seed >> 59) as u32;
            *k = x.rotate_right(rot);
        }
        Uniforms { key, counter: 0, buf: [0.0; 8], idx: 8 }
    }

    pub fn block(&mut self) {
        let mut init = [0u32; 16];
        init[..4].copy_from_slice(&[0x61707865, 0x3320646e, 0x79622d32, 0x6b206574]);
        init[4..12].copy_from_slice(&self.key);
        init[12] = self.counter as u32;
        init[13] = (self.counter >> 32) as u32;
        let mut x = init;
        fn quarter(x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
            x[a] = x[a].wrapping_add(x[b]); x[d] = (x[d] ^ x[a]).rotate_left(16);
            x[c] = x[c].wrapping_add(x[d]); x[b] = (x[b] ^ x[c]).rotate_left(12);
            x[a] = x[a].wrapping_add(x[b]); x[d] = (x[d] ^ x[a]).rotate_left(8);
            x[c] = x[c].wrapping_add(x[d]); x[b] = (x[b] ^ x[c]).rotate_left(7);
        }
        for _ in 0..6 {
            for &(a, b, c, d) in &[(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                                   (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)] {
                quarter(&mut x, a, b, c, d);
            }
        }
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = x[i].wrapping_add(init[i]);
        }
        for i in 0..8 {
            let v = ((words[2 * i + 1] as u64) << 32) | words[2 * i] as u64;
            self.buf[i] = (v >> 11) as f64 / (1u64 << 53) as f64;
        }
        self.idx = 0;
        self.counter += 1;
    }

    pub fn next(&mut self) -> f64 {
        if self.idx == 8 {
            self.block();
        }
        let v = self.buf[self.idx];
        self.idx += 1;
        v
    }
}

pub fn world_regimes(ws: u64, dwell: f64) -> Vec<bool> {
    let mut u = Uniforms::new(ws);
    let mut rich = u.next() < 0.5;
    let mut out = Vec::with_capacity(H);
    for _ in 0..H {
        out.push(rich);
        u.next();
        if u.next() < 1.0 / dwell {
            rich = !rich;
        }
    }
    out
}

pub fn cue_tape(regimes: &[bool], cs: u64, q: f64) -> Vec<bool> {
    let mut u = Uniforms::new(cs);
    regimes.iter().map(|&r| if u.next() < q { r } else { !r }).collect()
}

// ------------------------------------------------------------------ laws over time

#[derive(Clone, Copy)]
pub struct Schedule {
    pub p0: f64,
    pub pp0: f64,
    pub t_change: usize,
    pub p1: f64,
    pub pp1: f64,
}

impl Schedule {
    pub fn at(&self, t: usize) -> (f64, f64) {
        if t < self.t_change { (self.p0, self.pp0) } else { (self.p1, self.pp1) }
    }
    pub fn constant(p: f64) -> Self {
        Schedule { p0: p, pp0: 0.0, t_change: usize::MAX, p1: p, pp1: 0.0 }
    }
}

// ------------------------------------------------------------------ the grid learner (rharv1 / rdrift2..4)

#[derive(Clone, Copy)]
pub struct Law {
    pub p: f64,
    pub pp: f64,
    pub h: f64,
    pub q: f64,
}

#[derive(PartialEq, Clone, Copy)]
pub enum Act {
    Idle,
    Request,
    Repair,
}

pub fn intent(proposed: bool, atp: f64, damaged: bool) -> Act {
    if !proposed {
        return Act::Idle;
    }
    if !damaged {
        return if atp - COST >= MIN_POST { Act::Request } else { Act::Idle };
    }
    if atp >= REPAIR_REACH { Act::Repair } else { Act::Idle }
}

pub fn pymin(a: f64, b: f64) -> f64 {
    // Python's min(a, b): a unless b < a.
    if b < a { b } else { a }
}

/// CPython 3.12 sum() over floats (the VPS reference): the int start 0 plus the first item is that item;
/// the rest is Neumaier-compensated, and the compensation is added at the end when it is finite and nonzero.
pub fn pysum<I: Iterator<Item = f64>>(it: I) -> f64 {
    let mut it = it;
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

pub enum Forget {
    None,
    Frozen,
    Uniform(f64),
    Vol(Vec<f64>),
}

pub struct Grid {
    pub cues: Vec<bool>,
    pub now: usize,
    pub laws: Vec<Law>,
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub cur: usize,
    pub cued: usize,
    pub obs: Option<bool>,
    pub res: f64,
    pub lcur: usize,
    pub took: f64,
    pub forget: Forget,
    pub comp: Vec<Vec<f64>>,
    pub pi: Vec<f64>,
    pub groups: Vec<Vec<usize>>,
    pub pi_at_change: Option<Vec<f64>>,
    pub t_change: usize,
    pub track: Option<Schedule>,
}

impl Grid {
    pub fn new(cues: Vec<bool>, laws: Vec<Law>, weights: &[f64], normalize: bool, forget: Forget) -> Self {
        let w: Vec<f64> = if normalize {
            let total = pysum(weights.iter().copied());
            weights.iter().map(|x| x / total).collect()
        } else {
            weights.to_vec()
        };
        let n = laws.len();
        let (comp, pi) = match &forget {
            Forget::Vol(eps) => (vec![w.clone(); eps.len()], vec![1.0 / eps.len() as f64; eps.len()]),
            _ => (vec![], vec![]),
        };
        let mut keys: Vec<(u64, u64)> = vec![];
        let mut groups: Vec<Vec<usize>> = vec![];
        for (i, l) in laws.iter().enumerate() {
            let key = (l.h.to_bits(), l.q.to_bits());
            match keys.iter().position(|k| *k == key) {
                Some(j) => groups[j].push(i),
                None => {
                    keys.push(key);
                    groups.push(vec![i]);
                }
            }
        }
        Grid { cues, now: 0, laws, w, b: vec![0.5; n], cur: 1, cued: 0, obs: None, res: K, lcur: 1, took: 0.0,
               forget, comp, pi, groups, pi_at_change: None, t_change: usize::MAX, track: None }
    }

    pub fn renorm(w: &[f64], pred: &[f64]) -> (Vec<f64>, f64) {
        let v: Vec<f64> = w.iter().zip(pred).map(|(a, p)| a * p).collect();
        let total = pysum(v.iter().copied());
        (v.iter().map(|x| x / total).collect(), total)
    }

    pub fn forget_value(&self, w: Vec<f64>, eps: f64) -> Vec<f64> {
        if eps == 0.0 {
            return w;
        }
        let mut out: Vec<f64> = w.iter().map(|x| (1.0 - eps) * x).collect();
        for g in &self.groups {
            let share = eps * pysum(g.iter().map(|&i| w[i])) / g.len() as f64;
            for &i in g {
                out[i] += share;
            }
        }
        out
    }

    pub fn weigh(&mut self, pred: &[f64]) {
        match &self.forget {
            Forget::Frozen => {}
            Forget::None => self.w = Grid::renorm(&self.w, pred).0,
            Forget::Uniform(eps) => {
                let eps = *eps;
                let w = Grid::renorm(&self.w, pred).0;
                let n = w.len() as f64;
                self.w = w.iter().map(|x| (1.0 - eps) * x + eps / n).collect();
            }
            Forget::Vol(eps) => {
                let eps = eps.clone();
                let mut ms = vec![];
                for k in 0..eps.len() {
                    let (w, total) = Grid::renorm(&self.comp[k], pred);
                    ms.push(total);
                    self.comp[k] = self.forget_value(w, eps[k]);
                }
                let pi: Vec<f64> = self.pi.iter().zip(&ms).map(|(a, m)| a * m).collect();
                let total = pysum(pi.iter().copied());
                self.pi = pi.iter().map(|a| a / total).collect();
                if eps.len() == 1 {
                    self.w = self.comp[0].clone();
                } else {
                    self.w = (0..self.laws.len())
                        .map(|i| pysum(self.pi.iter().zip(&self.comp).map(|(a, w)| a * w[i])))
                        .collect();
                }
            }
        }
    }

    pub fn belief(&mut self, t: usize) -> f64 {
        while self.cur < t {
            if let Some(tr) = self.track {
                let (p, pp) = tr.at(self.cur);
                self.laws[0] = Law { p, pp, h: 1.0 / DWELL, q: Q };
            }
            if let Some(obs) = self.obs.take() {
                let mut pred = Vec::with_capacity(self.b.len());
                for (bi, l) in self.b.iter_mut().zip(&self.laws) {
                    let hit_r = if obs { l.p } else { 1.0 - l.p };
                    let hit_p = if obs { l.pp } else { 1.0 - l.pp };
                    let den = *bi * hit_r + (1.0 - *bi) * hit_p;
                    *bi = *bi * hit_r / den;
                    pred.push(den);
                }
                self.weigh(&pred);
            }
            for (bi, l) in self.b.iter_mut().zip(&self.laws) {
                *bi = *bi * (1.0 - l.h) + (1.0 - *bi) * l.h;
            }
            self.cur += 1;
        }
        if let Some(tr) = self.track {
            let (p, pp) = tr.at(t);
            self.laws[0] = Law { p, pp, h: 1.0 / DWELL, q: Q };
        }
        if self.cued < t {
            assert!(t == self.now, "only the current cycle is sensed");
            let z = self.cues[t - 1];
            let mut pred = Vec::with_capacity(self.b.len());
            for (bi, l) in self.b.iter_mut().zip(&self.laws) {
                let (lr, lp) = if z { (l.q, 1.0 - l.q) } else { (1.0 - l.q, l.q) };
                let den = *bi * lr + (1.0 - *bi) * lp;
                *bi = *bi * lr / den;
                pred.push(den);
            }
            self.weigh(&pred);
            self.cued = t;
        }
        pysum(self.w.iter().zip(&self.b).map(|(w, b)| w * b))
    }

    pub fn ledger_to(&mut self, t: usize) -> f64 {
        while self.lcur < t {
            self.res = pymin(self.res - self.took + REGEN, K);
            self.took = 0.0;
            self.lcur += 1;
        }
        self.res
    }

    pub fn enter(&mut self, t: usize) {
        assert!(t > self.now, "cycles enter in order");
        self.now = t;
    }

    /// The belief step up to cycle t without the cue (rlook1 Looker._advance).
    pub fn advance(&mut self, t: usize) {
        let saved = self.cued;
        self.cued = t;
        self.belief(t);
        self.cued = saved;
    }

    pub fn act(&mut self, t: usize, atp: f64, damaged: bool) -> Act {
        self.enter(t);
        self.decide(t, atp, damaged)
    }

    pub fn decide(&mut self, t: usize, atp: f64, damaged: bool) -> Act {
        if t == self.t_change {
            self.pi_at_change = Some(self.pi.clone());
        }
        self.belief(t);
        let res = self.ledger_to(t);
        let portion = pymin(PORTION, res);
        let gain = pysum(self.w.iter().zip(&self.b).zip(&self.laws)
            .map(|((w, b), l)| w * (b * l.p * portion + (1.0 - b) * l.pp * portion)));
        intent(gain > C, atp, damaged)
    }

    pub fn observe(&mut self, t: usize, got: f64) {
        assert!(t == self.cur && t == self.lcur);
        self.obs = Some(got > 0.0);
        self.took = got;
    }

    /// (p, p_poor, q, h_mode) as the Python posterior() computes them.
    pub fn posterior(&self) -> (f64, f64, f64, f64) {
        let p = pysum(self.w.iter().zip(&self.laws).map(|(w, l)| w * l.p));
        let pp = pysum(self.w.iter().zip(&self.laws).map(|(w, l)| w * l.pp));
        let q = pysum(self.w.iter().zip(&self.laws).map(|(w, l)| w * l.q));
        let mut hs: Vec<(f64, f64)> = vec![];
        for (w, l) in self.w.iter().zip(&self.laws) {
            match hs.iter_mut().find(|(h, _)| h.to_bits() == l.h.to_bits()) {
                Some(e) => e.1 += w,
                None => hs.push((l.h, 0.0 + w)),
            }
        }
        let mut best = hs[0];
        for e in &hs[1..] {
            if e.1 > best.1 {
                best = *e;
            }
        }
        (p, pp, q, best.0)
    }

    pub fn eff_eps(&self) -> f64 {
        match &self.forget {
            Forget::Vol(eps) => pysum(self.pi.iter().zip(eps).map(|(a, e)| a * e)),
            _ => 0.0,
        }
    }
}

// ------------------------------------------------------------------ life (rdrift2.life / rworld1.life)

#[derive(Default)]
pub struct Life {
    pub survival: usize,
    pub income: f64,
    pub request: u32,
    pub repair: u32,
    pub idle: u32,
    pub request_rich: u32,
    pub request_poor: u32,
    pub success: u32,
}

pub fn life(ws: u64, ctrl: &mut Grid, sched: Schedule, dwell: f64) -> Life {
    let mut u = Uniforms::new(ws);
    let mut rich = u.next() < 0.5;
    let mut reserve = K;
    let (mut atp, mut uses, mut damaged) = (A0, 0u32, false);
    let (mut base, mut req_cost, mut rep_cost, mut income) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut n = Life::default();
    let mut death = None;
    for t in 1..=H {
        let (p_rich, p_poor) = sched.at(t);
        let r = rich;
        let out = u.next();
        let sw = u.next();
        let before = atp;
        atp = (atp - 1.0).max(0.0);
        base += before - atp;
        let mut action = Act::Idle;
        let (mut got, mut paid) = (0.0f64, 0.0f64);
        if atp > 0.0 {
            action = ctrl.act(t, atp, damaged);
            if action == Act::Repair {
                assert!(damaged && atp >= PRICE + 1.0);
                atp -= PRICE;
                paid = PRICE;
                uses = 0;
                damaged = false;
            } else if action == Act::Request {
                assert!(!damaged && atp - COST >= MIN_POST);
                atp -= COST;
                let p = if r { p_rich } else { p_poor };
                if out < p && reserve > 0.0 {
                    got = pymin(reserve, PORTION);
                    reserve -= got;
                    atp = pymin(CAP, atp + got);
                }
                ctrl.observe(t, got);
                uses += 1;
                damaged = uses == SERVICE;
                if r { n.request_rich += 1 } else { n.request_poor += 1 }
                if got > 0.0 {
                    n.success += 1;
                }
            }
        }
        match action {
            Act::Idle => n.idle += 1,
            Act::Request => n.request += 1,
            Act::Repair => n.repair += 1,
        }
        req_cost += if action == Act::Request { COST } else { 0.0 };
        rep_cost += paid;
        income += got;
        reserve = pymin(reserve + REGEN, K);
        if sw < 1.0 / dwell {
            rich = !r;
        }
        assert!(atp == A0 - base - req_cost - rep_cost + income, "ledger");
        if atp <= 0.0 {
            death = Some(t);
            break;
        }
    }
    n.survival = match death { None => H, Some(d) => d - 1 };
    n.income = income;
    n
}

// ------------------------------------------------------------------ paid looks (rlook1..3)

pub fn pymax(a: f64, b: f64) -> f64 {
    // Python's max(a, b): a unless b > a.
    if b > a { b } else { a }
}

pub enum LookMode {
    Always,
    Never,
    Voi,
    Evi,
    EviM(f64),
    EviH,
}

pub struct Looker {
    pub g: Grid,
    pub mode: LookMode,
    pub kappa: f64,
    pub looks: u32,
}

impl Looker {
    pub fn gain_after(&self, z: bool, res: f64) -> f64 {
        let g = &self.g;
        let mut b2 = Vec::with_capacity(g.b.len());
        let mut pred = Vec::with_capacity(g.b.len());
        for (bi, l) in g.b.iter().zip(&g.laws) {
            let (lr, lp) = if z { (l.q, 1.0 - l.q) } else { (1.0 - l.q, l.q) };
            let den = bi * lr + (1.0 - bi) * lp;
            b2.push(bi * lr / den);
            pred.push(den);
        }
        let w2 = Grid::renorm(&g.w, &pred).0;
        let portion = pymin(PORTION, res);
        pysum(w2.iter().zip(&b2).zip(&g.laws).map(|((w, b), l)| w * (b * l.p * portion + (1.0 - b) * l.pp * portion)))
    }

    pub fn predict_rich_cue(&self) -> f64 {
        pysum(self.g.w.iter().zip(&self.g.b).zip(&self.g.laws).map(|((w, b), l)| w * (b * l.q + (1.0 - b) * (1.0 - l.q))))
    }

    pub fn evi(&mut self, t: usize) -> f64 {
        let res = self.g.ledger_to(t);
        let p1 = self.predict_rich_cue();
        let (u1, u0) = (self.gain_after(true, res) - C, self.gain_after(false, res) - C);
        p1 * pymax(u1, 0.0) + (1.0 - p1) * pymax(u0, 0.0) - pymax(p1 * u1 + (1.0 - p1) * u0, 0.0)
    }

    pub fn wants_look(&mut self, t: usize) -> bool {
        self.g.enter(t);
        self.g.advance(t);
        let look = match self.mode {
            LookMode::Always => true,
            LookMode::Never => false,
            LookMode::Voi => {
                let res = self.g.ledger_to(t);
                (self.gain_after(true, res) > C) != (self.gain_after(false, res) > C)
            }
            LookMode::Evi => self.evi(t) > self.kappa,
            LookMode::EviM(m) => self.evi(t) * m > self.kappa,
            LookMode::EviH => {
                let e = self.evi(t);
                let eh = pysum(self.g.w.iter().zip(&self.g.laws).map(|(w, l)| w * l.h));
                e * (1.0 / (2.0 * eh)) > self.kappa
            }
        };
        if !look {
            self.g.cued = t;
        }
        self.looks += look as u32;
        look
    }
}

/// rlook1.life: the RTP1 life (RESIDENT2's laws) with a look that costs kappa ATP before the action.
pub fn life_look(ws: u64, ctrl: &mut Looker, kappa: f64) -> (Life, f64, u32) {
    let (p_rich, p_poor) = (0.65, 0.0);
    let mut u = Uniforms::new(ws);
    let mut rich = u.next() < 0.5;
    let mut reserve = K;
    let (mut atp, mut uses, mut damaged) = (A0, 0u32, false);
    let (mut base, mut req_cost, mut rep_cost, mut look_cost, mut income) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut n = Life::default();
    let mut looks = 0u32;
    let mut death = None;
    for t in 1..=H {
        let r = rich;
        let out = u.next();
        let sw = u.next();
        let before = atp;
        atp = pymax(atp - 1.0, 0.0);
        base += before - atp;
        let mut action = Act::Idle;
        let (mut got, mut paid) = (0.0f64, 0.0f64);
        if atp > 0.0 && ctrl.wants_look(t) {
            atp -= kappa;
            look_cost += kappa;
            looks += 1;
        }
        if atp > 0.0 {
            action = ctrl.g.decide(t, atp, damaged);
            if action == Act::Repair {
                assert!(damaged && atp >= PRICE + 1.0);
                atp -= PRICE;
                paid = PRICE;
                uses = 0;
                damaged = false;
            } else if action == Act::Request {
                assert!(!damaged && atp - COST >= MIN_POST);
                atp -= COST;
                let p = if r { p_rich } else { p_poor };
                if out < p && reserve > 0.0 {
                    got = pymin(reserve, PORTION);
                    reserve -= got;
                    atp = pymin(CAP, atp + got);
                }
                ctrl.g.observe(t, got);
                uses += 1;
                damaged = uses == SERVICE;
                if r { n.request_rich += 1 } else { n.request_poor += 1 }
                if got > 0.0 {
                    n.success += 1;
                }
            }
        }
        match action {
            Act::Idle => n.idle += 1,
            Act::Request => n.request += 1,
            Act::Repair => n.repair += 1,
        }
        req_cost += if action == Act::Request { COST } else { 0.0 };
        rep_cost += paid;
        income += got;
        reserve = pymin(reserve + REGEN, K);
        if sw < 1.0 / DWELL {
            rich = !r;
        }
        assert!(atp == A0 - base - look_cost - req_cost - rep_cost + income, "ledger");
        if atp <= 0.0 {
            death = Some(t);
            break;
        }
    }
    n.survival = match death { None => H, Some(d) => d - 1 };
    n.income = income;
    (n, look_cost, looks)
}

// ------------------------------------------------------------------ law sets and priors

pub fn soft_laws(sd: f64) -> (Vec<Law>, Vec<f64>) {
    let mut laws = vec![];
    let mut w = vec![];
    for &p in &P_GRID {
        // CPython: (p - 0.65) ** 2 is libm pow(|x|, 2.0); the exponent is hidden from constant folding so
        // that pow and exp are the libm calls Python makes.
        let x = (p - 0.65).abs();
        let e = (-x.powf(std::hint::black_box(2.0)) / (2.0 * sd * sd)).exp();
        for &h in &H_GRID {
            for &q in &Q_GRID {
                laws.push(Law { p, pp: 0.0, h, q });
                w.push(e);
            }
        }
    }
    (laws, w)
}

pub fn normalized(w: &[f64]) -> Vec<f64> {
    let total = pysum(w.iter().copied());
    w.iter().map(|x| x / total).collect()
}

// ------------------------------------------------------------------ JSON

pub fn f(x: f64) -> String {
    let s = format!("{:?}", x);
    s
}

pub fn fl(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|x| f(*x)).collect::<Vec<_>>().join(", "))
}

pub fn counts(n: &Life, with_counts: bool) -> String {
    let mut s = format!("\"survival\": {}, \"income\": {}", n.survival, f(n.income));
    if with_counts {
        s += &format!(", \"Request\": {}", n.request);
    }
    s += &format!(", \"request_rich\": {}, \"request_poor\": {}", n.request_rich, n.request_poor);
    s
}

// ------------------------------------------------------------------ seeds (SHA-256, as hashlib) and bootstrap

/// SHA-256 of a byte string (FIPS 180-4).
pub fn sha256(msg: &[u8]) -> [u8; 32] {
    const K256: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut data = msg.to_vec();
    let bits = (msg.len() as u64).wrapping_mul(8);
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bits.to_be_bytes());
    for block in data.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{:02x}", b)).collect()
}

/// The stands' seed: the first 8 bytes of SHA-256 of the label, little-endian (Python
/// int.from_bytes(sha256(label).digest()[:8], 'little')).
pub fn seed_of(label: &str) -> u64 {
    let d = sha256(label.as_bytes());
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// Paired difference summary with a percentile bootstrap of the mean: `n` resamples drawn with ChaCha12
/// uniforms seeded by seed_of(label); index = floor(u * m); the interval is the sorted means at
/// floor(0.025 n) and floor(0.975 n) - 1 (the stands' percentile convention).
pub struct Paired {
    pub n: usize,
    pub mean_d: f64,
    pub lo: f64,
    pub hi: f64,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
}

pub fn paired(d: &[f64], label: &str, n: usize) -> Paired {
    let m = d.len();
    let mut u = Uniforms::new(seed_of(label));
    let mut means: Vec<f64> = (0..n)
        .map(|_| (0..m).map(|_| d[(u.next() * m as f64) as usize]).sum::<f64>() / m as f64)
        .collect();
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Paired { n: m, mean_d: d.iter().sum::<f64>() / m as f64, lo: means[(0.025 * n as f64) as usize],
             hi: means[(0.975 * n as f64) as usize - 1], wins: d.iter().filter(|x| **x > 0.0).count(),
             ties: d.iter().filter(|x| **x == 0.0).count(), losses: d.iter().filter(|x| **x < 0.0).count() }
}

impl Paired {
    pub fn json(&self) -> String {
        format!("{{\"n\": {}, \"mean_d\": {}, \"ci95\": [{}, {}], \"wins\": {}, \"ties\": {}, \"losses\": {}}}",
                self.n, f(self.mean_d), f(self.lo), f(self.hi), self.wins, self.ties, self.losses)
    }

    /// USEFUL (lower bound > 0, mean >= bar) / SMALL / NOT_SHOWN / HARMFUL (upper bound < 0).
    pub fn category(&self, bar: f64) -> &'static str {
        if self.lo > 0.0 {
            if self.mean_d >= bar { "USEFUL" } else { "SMALL" }
        } else if self.hi < 0.0 {
            "HARMFUL"
        } else {
            "NOT_SHOWN"
        }
    }
}

/// FIPS 180-4 test vectors and the seed layout; experiments run this in their selftest.
pub fn sha256_selftest() -> bool {
    hex(&sha256(b"abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        && hex(&sha256(b"")) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        && hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"))
            == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        && seed_of("abc") == u64::from_le_bytes([0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea])
}
