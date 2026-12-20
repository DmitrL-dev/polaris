// NRGRAPH8 addon: a byte copy of rgraph_v31/tools/rgraph31.rs lines 43-352 (the RGRAPH28 lineage, the RGRAPH31 filter,
// the transition, the training lineage, the parent and filter lives); include! after rgraph_core_f.rs and
// rgraph_open_f.rs.
const LABEL: &str = "RGRAPH28";
const P_SWITCH: f64 = 0.2;

/// The world of generation g (1 or 2) of lineage k: the same map and laws; the poison switches kind with p 0.2.
fn gen_world(k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(LABEL, k, &format!("{LABEL}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{LABEL}|switch|{k}")));
        if u.next() < P_SWITCH {
            w.toxic = w.toxic.map(|x| 1 - x);
            switched = true;
        }
    }
    (w, switched)
}

/// A B9E life with the inspection blind; `refute`: a harvest at -TOXIC of a kind believed safe, in an heir, resets an
/// inherited "poisonous" of the other kind to the template (safe), once.
fn gen_life(w: &World, label: &str, inherit: Option<Inherit>, refute: bool) -> (Life, Agent, bool) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    let inherited = inherit.is_some();
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    let mut p = [false; 2];
    let mut reset_done = false;
    while step(&mut sim, &mut a, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        if refute && inherited && !reset_done {
            if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
                if got < 0.0 && ag.toxic[kind] == Some(false) {
                    if ag.toxic[1 - kind] == Some(true) {
                        ag.toxic[1 - kind] = Some(false);
                    }
                    reset_done = true;
                }
            }
        }
        let o = experience(&mut p, ag, o);
        ag.act(&o)
    }).is_some() {}
    (sim.out, a, reset_done)
}
// ---------------------------------------------------------------- end of the byte copy

const TRAIN: &str = "RGRAPH31|train";
const NL: usize = 2048;
const NW: usize = 384;
/// The template "no poison" with reliability theta ~ Beta(1, 19): P(X) = E[theta^#poison (1 - theta)^(2 - #poison)],
/// x = X_A + 2 X_B.
const TEMPLATE: [f64; 4] = [380.0 / 420.0, 19.0 / 420.0, 19.0 / 420.0, 2.0 / 420.0];
/// The sensor template "reliable": false alarm and miss ~ Beta(1, 19).
const SENSOR: (f64, f64) = (1.0, 19.0);
const EAT: f64 = 0.625;

/// The training lineage world (label RGRAPH31|train): `gen_world` with its own label.
fn train_world(k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(TRAIN, k, &format!("{TRAIN}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{TRAIN}|switch|{k}")));
        if u.next() < P_SWITCH {
            w.toxic = w.toxic.map(|x| 1 - x);
            switched = true;
        }
    }
    (w, switched)
}

fn bit(x: usize, k: usize) -> usize {
    (x >> k) & 1
}

/// ln B(a + n, b + m) / B(a, b) for integer counts.
fn lbeta_ratio(a: f64, b: f64, n: u32, m: u32) -> f64 {
    let mut s = 0.0;
    for i in 0..n {
        s += (a + i as f64).ln();
    }
    for j in 0..m {
        s += (b + j as f64).ln();
    }
    for l in 0..(n + m) {
        s -= (a + b + l as f64).ln();
    }
    s
}

#[derive(Clone, Copy)]
struct Filter {
    prior: [f64; 4],
    /// Experience: Some(true) = harvested at -TOXIC, Some(false) = at +YIELD.
    exp: [Option<bool>; 2],
    /// Sensor reports per kind: [said safe, said poisonous].
    rep: [[u32; 2]; 2],
    /// False alarm ~ Beta(fa), miss ~ Beta(mi).
    fa: (f64, f64),
    mi: (f64, f64),
    /// Normalisations that came out zero (must stay 0).
    zero: u32,
}

impl Default for Filter {
    fn default() -> Filter {
        Filter { prior: TEMPLATE, exp: [None; 2], rep: [[0; 2]; 2], fa: SENSOR, mi: SENSOR, zero: 0 }
    }
}

impl Filter {
    /// Unnormalised weights of the four X scaled by exp(-m), and ln of the true normalisation (-inf when no X is
    /// possible).
    fn weights(&self, rep: &[[u32; 2]; 2]) -> ([f64; 4], f64) {
        let mut ll = [f64::NEG_INFINITY; 4];
        for x in 0..4 {
            if self.prior[x] <= 0.0 || (0..2).any(|k| self.exp[k].map_or(false, |e| e != (bit(x, k) == 1))) {
                continue;
            }
            let (mut n_fa, mut n_ok0, mut n_mi, mut n_ok1) = (0, 0, 0, 0);
            for k in 0..2 {
                if bit(x, k) == 0 {
                    n_fa += rep[k][1];
                    n_ok0 += rep[k][0];
                } else {
                    n_mi += rep[k][0];
                    n_ok1 += rep[k][1];
                }
            }
            ll[x] = self.prior[x].ln() + lbeta_ratio(self.fa.0, self.fa.1, n_fa, n_ok0) + lbeta_ratio(self.mi.0, self.mi.1, n_mi, n_ok1);
        }
        let m = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if m == f64::NEG_INFINITY {
            return ([0.0; 4], m);
        }
        let w = [(ll[0] - m).exp(), (ll[1] - m).exp(), (ll[2] - m).exp(), (ll[3] - m).exp()];
        let lz = m + w.iter().sum::<f64>().ln();
        (w, lz)
    }

    /// P(X_k = 1) for both kinds and ln of the normalisation.
    fn p(&self, rep: &[[u32; 2]; 2]) -> ([f64; 2], f64) {
        let (w, lz) = self.weights(rep);
        let z: f64 = w.iter().sum();
        if lz == f64::NEG_INFINITY {
            return ([0.5; 2], lz);
        }
        ([(w[1] + w[3]) / z, (w[2] + w[3]) / z], lz)
    }

    /// The posterior over X (normalised), the parent's legacy.
    fn posterior(&self) -> [f64; 4] {
        let (w, lz) = self.weights(&self.rep);
        if lz == f64::NEG_INFINITY {
            return [0.25; 4];
        }
        let z: f64 = w.iter().sum();
        [w[0] / z, w[1] / z, w[2] / z, w[3] / z]
    }

    fn read(&mut self, ag: &Agent, o: &Obs) {
        if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
            self.exp[kind] = Some(got < 0.0);
        }
        if let (Some((_, tox)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
            if let Some(k) = &ag.srcs[pn] {
                self.rep[k.kind][usize::from(tox)] += 1;
            }
        }
    }

    /// A report on kind k can turn the choice "eat / not eat", and comes with probability >= 0.02.
    fn informative(&self, k: usize) -> bool {
        if self.exp[k].is_some() {
            return false;
        }
        let (p, _) = self.p(&self.rep);
        let mut r0 = self.rep;
        r0[k][0] += 1;
        let mut r1 = self.rep;
        r1[k][1] += 1;
        let ((p0, lz0), (p1, lz1)) = (self.p(&r0), self.p(&r1));
        if lz0 == f64::NEG_INFINITY || lz1 == f64::NEG_INFINITY {
            return false;
        }
        // P(report "poisonous") = z1 / (z0 + z1).
        let q1 = 1.0 / (1.0 + (lz0 - lz1).exp());
        if p[k] < EAT { p1[k] >= EAT && q1 >= 0.02 } else { p0[k] < EAT && 1.0 - q1 >= 0.02 }
    }

    /// Hand the beliefs to the agent: known by experience, else unknown with p; inspect only if informative.
    fn apply(&mut self, ag: &mut Agent, here: Option<usize>) {
        let (p, lz) = self.p(&self.rep);
        if lz == f64::NEG_INFINITY {
            self.zero += 1;
        }
        ag.toxic = self.exp;
        ag.ptox = p;
        ag.no_tox_inspect = here.map_or(true, |k| !self.informative(k));
    }

    /// The sensor dossier: reports on the kinds known by experience, as (false alarms, correct safe, misses, correct
    /// poisonous).
    fn dossier(&self) -> [u32; 4] {
        let mut d = [0; 4];
        for k in 0..2 {
            match self.exp[k] {
                Some(false) => {
                    d[0] += self.rep[k][1];
                    d[1] += self.rep[k][0];
                }
                Some(true) => {
                    d[2] += self.rep[k][0];
                    d[3] += self.rep[k][1];
                }
                None => {}
            }
        }
        d
    }
}

/// A transition between generations: no change with 1 - h, else flip A, flip B or both with weights w.
#[derive(Clone, Copy, Default, Debug)]
struct Trans {
    h: f64,
    w: [f64; 3],
}

const COLD: Trans = Trans { h: 0.5, w: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0] };

fn child_prior(par: &[f64; 4], t: Trans) -> [f64; 4] {
    let mut q = [0.0; 4];
    for x in 0..4 {
        q[x] += par[x] * (1.0 - t.h);
        for (j, m) in [1usize, 2, 3].iter().enumerate() {
            q[x ^ m] += par[x] * t.h * t.w[j];
        }
    }
    q
}

/// The child's filter: the parent's posterior through the transition; the sensor template plus the parent's dossier
/// plus a pooled dossier (the meta-learned reliability; zeros for the cold start).
fn child_filter(parent: &Filter, t: Trans, pool: [u32; 4]) -> Filter {
    let d = parent.dossier();
    let c = |i: usize| (d[i] + pool[i]) as f64;
    Filter { prior: child_prior(&parent.posterior(), t), fa: (SENSOR.0 + c(0), SENSOR.1 + c(1)), mi: (SENSOR.0 + c(2), SENSOR.1 + c(3)), ..Default::default() }
}

/// The parent: the B9E life of `gen_life` (no inheritance) with a passive filter reading its raw observations.
fn parent_life(w: &World, label: &str) -> (Life, Agent, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    let mut sim = GraphSim::new(w, &mut a);
    let mut p = [false; 2];
    let mut f = Filter::default();
    while step(&mut sim, &mut a, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        f.read(ag, o);
        let o = experience(&mut p, ag, o);
        ag.act(&o)
    }).is_some() {}
    (sim.out, a, f)
}

/// A filter life: the agent of `fam`, the filter owns the poison beliefs (sensor blind as in the world's RGRAPH24/28
/// runs).
fn filter_life(w: &World, fam: Family, label: &str, inherit: Option<Inherit>, f0: Filter) -> (Life, Filter) {
    let mut a = nrgraph_agent(fam, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    while step(&mut sim, &mut a, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        f.read(ag, o);
        f.apply(ag, o.src.map(|s| s.0));
        ag.act(o)
    }).is_some() {}
    (sim.out, f)
}

/// The likelihood of the children's experience under a transition, given the parents' posteriors.
fn loglik(data: &[([f64; 4], [Option<bool>; 2])], t: Trans) -> f64 {
    data.iter()
        .map(|(par, e)| {
            let q = child_prior(par, t);
            let s: f64 = (0..4).filter(|&x| (0..2).all(|k| e[k].map_or(true, |v| v == (bit(x, k) == 1)))).map(|x| q[x]).sum();
            s.max(1e-300).ln()
        })
        .sum()
}

#[derive(Default, Clone)]
struct Row {
    switched: bool,
    g1: Life,
    /// N, H, HS, HR (the RGRAPH28 twins), FC, FM.
    g2: [Life; 6],
    zero: u32,
}

#[derive(Default, Clone)]
struct Train {
    par: [f64; 4],
    child_exp: [Option<bool>; 2],
    dossier: [u32; 4],
}

fn lj(l: &[f64]) -> f64 {
    l.iter().sum::<f64>() / l.len() as f64
}
