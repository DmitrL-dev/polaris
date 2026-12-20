// NRGRAPH10 stand base: agent1/tools/ag1e5.rs (sha 26921e6f...) lines 113 to 3380 (after its stand module and includes, before its main), byte for byte.

fn par<T: Send + Clone + Default>(n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS)
            .map(|k| {
                s.spawn(move || {
                    let mut r = Vec::new();
                    let mut i = k;
                    while i < n {
                        r.push((i, f(i)));
                        i += THREADS;
                    }
                    r
                })
            })
            .collect();
        hs.into_iter().map(|x| x.join().unwrap()).collect()
    });
    let mut v = vec![T::default(); n];
    for p in parts {
        for (i, x) in p {
            v[i] = x;
        }
    }
    v
}

// ---------------------------------------------------------------- byte copy of rgraph_v28/tools/rgraph28.rs 42-84
const LABEL: &str = "RGRAPH28";
const P_SWITCH: f64 = 0.2;

/// The world of generation g (1 or 2) of lineage k: the same map and laws; the poison switches kind with p 0.2.
fn gen_world(k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(LABEL, k, &format!("{LABEL}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{LABEL}|switch|{k}")));
        if u.next() < P_SWITCH {
            w.tox.swap(0, 1);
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
            w.tox.swap(0, 1);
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
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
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

// ---------------------------------------------------------------- RGRAPH35
const SIZES: [usize; 13] = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
const MAXREP: usize = 8;
const VARIANTS: [&str; 4] = ["Full", "Sensor", "FullVOI", "SensorVOI"];
const TRAIN_R: &str = "RGRAPH35R|train";

/// `train_world` with the RGRAPH35R label (fresh training lineages).
fn train_world_r(k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(TRAIN_R, k, &format!("{TRAIN_R}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{TRAIN_R}|switch|{k}")));
        if u.next() < P_SWITCH {
            w.tox.swap(0, 1);
            switched = true;
        }
    }
    (w, switched)
}

/// One training lineage as in RGRAPH31 (B9E parent, cold-start child): fresh (RGRAPH35R) or the RGRAPH31 set.
fn train_one(k: usize, fresh: bool) -> Train {
    let (tl, world): (&str, fn(usize, usize) -> (World, bool)) = if fresh { (TRAIN_R, train_world_r) } else { (TRAIN, train_world) };
    let (w1, _) = world(k, 1);
    let (_, parent, pf) = parent_life(&w1, &format!("{tl}|{k}|g1"));
    let (w2, _) = world(k, 2);
    let (_, cf) = filter_life(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]));
    let (dp, dc) = (pf.dossier(), cf.dossier());
    Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] }
}

fn reps(n: usize) -> usize {
    if n == 0 { 1 } else { MAXREP.min(NL / n) }
}

/// The transition (the RGRAPH31 grid MLE) and the pooled dossier of a block of training lineages; cold and zeros for
/// an empty block.
fn learn(block: &[Train]) -> (Trans, [u32; 4], f64) {
    if block.is_empty() {
        return (COLD, [0; 4], 0.0);
    }
    let data: Vec<([f64; 4], [Option<bool>; 2])> = block.iter().map(|x| (x.par, x.child_exp)).collect();
    let mut best = (f64::NEG_INFINITY, COLD);
    for hi in 1..100 {
        for a in 0..=20 {
            for b in 0..=(20 - a) {
                let t = Trans { h: hi as f64 / 100.0, w: [a as f64 / 20.0, b as f64 / 20.0, (20 - a - b) as f64 / 20.0] };
                let l = loglik(&data, t);
                if l > best.0 {
                    best = (l, t);
                }
            }
        }
    }
    let mut pool = [0u32; 4];
    for x in block {
        for i in 0..4 {
            pool[i] += x.dossier[i];
        }
    }
    (best.1, pool, best.0)
}

#[derive(Clone, Default)]
struct Base {
    pf: Filter,
    snap: Option<Inherit>,
    w2: Option<World>,
    switched: bool,
    hs: Life,
}

#[derive(Clone, Copy)]
struct Config {
    size: usize,
    rep: usize,
    variant: usize,
    t: Trans,
    pool: [u32; 4],
    voi: bool,
}

// ---------------------------------------------------------------- RGRAPH36
/// The price of one inspection: the base cycle and the inspection cost.
const ASK: f64 = BASE + INSPECT;

impl Filter {
    /// The value of a report on kind k: the expected payoff of the eat / not-eat choice after the report minus before
    /// it, with v(p) = max(YIELD - (YIELD + TOXIC) p, 0) (the core eats when its estimate is positive, p < 0.625); 0 when
    /// kind k is known by experience or a normalisation is zero.
    fn voi(&self, k: usize) -> f64 {
        if self.exp[k].is_some() {
            return 0.0;
        }
        let (p, lz) = self.p(&self.rep);
        let mut r0 = self.rep;
        r0[k][0] += 1;
        let mut r1 = self.rep;
        r1[k][1] += 1;
        let ((p0, lz0), (p1, lz1)) = (self.p(&r0), self.p(&r1));
        if lz == f64::NEG_INFINITY || lz0 == f64::NEG_INFINITY || lz1 == f64::NEG_INFINITY {
            return 0.0;
        }
        // P(report "poisonous") = z1 / (z0 + z1), as in `informative`.
        let q1 = 1.0 / (1.0 + (lz0 - lz1).exp());
        let v = |x: f64| (YIELD - (YIELD + TOXIC) * x).max(0.0);
        (1.0 - q1) * v(p0[k]) + q1 * v(p1[k]) - v(p[k])
    }

    /// `apply` with the VOI gate: inspect only if the report is worth more than the price of asking.
    fn apply_voi(&mut self, ag: &mut Agent, here: Option<usize>) {
        let (p, lz) = self.p(&self.rep);
        if lz == f64::NEG_INFINITY {
            self.zero += 1;
        }
        ag.toxic = self.exp;
        ag.ptox = p;
        ag.no_tox_inspect = here.map_or(true, |k| self.voi(k) <= ASK);
    }
}

/// `filter_life` with the gate chosen (`voi` false: the RGRAPH31 gate, the function itself).
fn filter_life_g(w: &World, fam: Family, label: &str, inherit: Option<Inherit>, f0: Filter, voi: bool) -> (Life, Filter) {
    let mut a = nrgraph_agent(fam, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    while step(&mut sim, &mut a, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        f.read(ag, o);
        if voi {
            f.apply_voi(ag, o.src.map(|s| s.0));
        } else {
            f.apply(ag, o.src.map(|s| s.0));
        }
        ag.act(o)
    }).is_some() {}
    (sim.out, f)
}

// ---------------------------------------------------------------- RGRAPH37
/// (beta, alpha): the miss and false-alarm rates of the reported inspection.
const LEVELS: [(f64, f64); 4] = [(1.0, 0.0), (0.6, 0.05), (0.3, 0.05), (0.05, 0.05)];
const LEVEL_NAMES: [&str; 4] = ["blind", "b60", "b30", "b05"];
const TRAIN37: &str = "RGRAPH37|train";
const SIZES37: [usize; 3] = [0, 16, 2048];
const GATES: [&str; 3] = ["Never", "Old", "VOI"];

#[derive(Clone, Copy, PartialEq)]
enum Gate {
    Never,
    Old,
    Voi,
}

fn noise_stream(lv: usize, label: &str) -> stand::Uniforms {
    stand::Uniforms::new(stand::seed_of(&format!("RGRAPH37|noise|{}|{label}", LEVEL_NAMES[lv])))
}

/// The noisy report: an inspection seen truly is reported safe for a poisonous kind with p beta and poisonous for a
/// safe kind with p alpha (one draw per report). At (1, 0) every report is "safe": the blind sensor.
fn noisy<'a>(o: &Obs<'a>, u: &mut stand::Uniforms, lvl: (f64, f64)) -> Obs<'a> {
    match o.inspected {
        Some((rem, truth)) => {
            let x = u.next();
            let rep = if truth { x >= lvl.0 } else { x < lvl.1 };
            Obs { inspected: Some((rem, rep)), ..*o }
        }
        None => Obs { ..*o },
    }
}

/// `train_world` with the label as a parameter.
fn train_world_l(tl: &str, k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(tl, k, &format!("{tl}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{tl}|switch|{k}")));
        if u.next() < P_SWITCH {
            w.tox.swap(0, 1);
            switched = true;
        }
    }
    (w, switched)
}

/// `parent_life` with the inspection seen truly and reported through the noise of level `lv`.
fn parent_life_n(w: &World, label: &str, lv: usize) -> (Life, Agent, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    let mut sim = GraphSim::new(w, &mut a);
    let mut p = [false; 2];
    let mut f = Filter::default();
    let mut u = noise_stream(lv, label);
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        let o = experience(&mut p, ag, &o);
        ag.act(&o)
    }).is_some() {}
    (sim.out, a, f)
}

/// `filter_life_g` with the noise of level `lv` and the gate `gate` (Never: no inspection for poison at all).
fn filter_life_n(w: &World, fam: Family, label: &str, inherit: Option<Inherit>, f0: Filter, gate: Gate, lv: usize) -> (Life, Filter) {
    let mut a = nrgraph_agent(fam, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        if gate == Gate::Voi {
            f.apply_voi(ag, o.src.map(|s| s.0));
        } else {
            f.apply(ag, o.src.map(|s| s.0));
        }
        if gate == Gate::Never {
            ag.no_tox_inspect = true;
        }
        ag.act(&o)
    }).is_some() {}
    (sim.out, f)
}

/// One training lineage of label `tl` at level `lv` (B9E parent, cold child with the RGRAPH31 gate).
fn train_one_n(k: usize, lv: usize, tl: &str) -> Train {
    let (w1, _) = train_world_l(tl, k, 1);
    let (_, parent, pf) = parent_life_n(&w1, &format!("{tl}|{k}|g1"), lv);
    let (w2, _) = train_world_l(tl, k, 2);
    let (_, cf) = filter_life_n(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]), Gate::Old, lv);
    let (dp, dc) = (pf.dossier(), cf.dossier());
    Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] }
}

// ---------------------------------------------------------------- RGRAPH38
const PRICES: [f64; 4] = [1.5, 3.0, 6.0, 12.0];
const GATES38: [&str; 6] = ["Never", "Old", "VOI1.5", "VOI3", "VOI6", "VOI12"];
/// The sealed RGRAPH37 means (out 74ea9e91) per (level, n): Never, Old, VOI (c 1.5).
const SEALED37: [[[f64; 3]; 3]; 4] = [
    [[303.39404296875, 263.09228515625, 275.78857421875], [306.98553466796875, 267.41265869140625, 306.98553466796875], [317.64599609375, 317.64599609375, 317.64599609375]],
    [[303.71533203125, 276.66064453125, 277.8515625], [305.50048828125, 291.93548583984375, 305.502197265625], [316.84375, 314.939453125, 316.84375]],
    [[303.01953125, 289.7568359375, 284.2607421875], [295.8900146484375, 289.54931640625, 295.002685546875], [316.7041015625, 308.1669921875, 316.7041015625]],
    [[303.5625, 297.15673828125, 290.0751953125], [288.3421630859375, 292.12213134765625, 291.182861328125], [317.8525390625, 313.595703125, 318.67529296875]],
];

impl Filter {
    /// `apply_voi` with the price of asking `c`.
    fn apply_voi_c(&mut self, ag: &mut Agent, here: Option<usize>, c: f64) {
        let (p, lz) = self.p(&self.rep);
        if lz == f64::NEG_INFINITY {
            self.zero += 1;
        }
        ag.toxic = self.exp;
        ag.ptox = p;
        ag.no_tox_inspect = here.map_or(true, |k| self.voi(k) <= c);
    }
}

/// `filter_life_n` with gate g of GATES38: 0 Never, 1 Old, 2.. VOI at PRICES[g - 2].
fn filter_life_c(w: &World, fam: Family, label: &str, inherit: Option<Inherit>, f0: Filter, g: usize, lv: usize) -> (Life, Filter) {
    let mut a = nrgraph_agent(fam, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        if g >= 2 {
            f.apply_voi_c(ag, o.src.map(|s| s.0), PRICES[g - 2]);
        } else {
            f.apply(ag, o.src.map(|s| s.0));
        }
        if g == 0 {
            ag.no_tox_inspect = true;
        }
        ag.act(&o)
    }).is_some() {}
    (sim.out, f)
}

#[derive(Clone, Copy)]
struct Cfg {
    lv: usize,
    size: usize,
    gate: usize,
    t: Trans,
    pool: [u32; 4],
}

const TRAIN38R: &str = "RGRAPH38R|train";
const TEST38R: &str = "RGRAPH38R";
/// Gate ids of GATES38 used here: Never, Old, VOI3.
const USED: [usize; 3] = [0, 1, 3];

// ---------------------------------------------------------------- RGRAPH39
/// The sceptical sensor template: false alarm and miss ~ Beta(1, 1).
const SCEPTIC: (f64, f64) = (1.0, 1.0);
const ARMS39: [&str; 4] = ["Never", "Old", "SkOld", "SkVOI"];
/// (gate id of GATES38, sceptical template) per arm.
const ARM_GATE: [(usize, bool); 4] = [(0, false), (1, false), (1, true), (2, true)];
/// The sealed Never and Old means per data set, level and n: D1 = RGRAPH37 (74ea9e91), D2 = RGRAPH38R (7e4d9889).
const SEALED_D2: [[[f64; 2]; 3]; 4] = [
    [[301.5673828125, 256.69580078125], [310.5936279296875, 249.2501220703125], [314.07177734375, 314.07177734375]],
    [[301.70361328125, 268.19775390625], [310.53790283203125, 289.91070556640625], [313.6455078125, 311.38525390625]],
    [[301.54833984375, 287.455078125], [287.509521484375, 281.13995361328125], [313.39892578125, 305.61767578125]],
    [[301.33984375, 299.08447265625], [273.4014892578125, 285.55902099609375], [312.98486328125, 312.716796875]],
];

/// `child_filter` with the sensor template `s` (with SENSOR it is `child_filter` itself).
fn child_filter_s(parent: &Filter, t: Trans, pool: [u32; 4], s: (f64, f64)) -> Filter {
    let d = parent.dossier();
    let c = |i: usize| (d[i] + pool[i]) as f64;
    Filter { prior: child_prior(&parent.posterior(), t), fa: (s.0 + c(0), s.1 + c(1)), mi: (s.0 + c(2), s.1 + c(3)), ..Default::default() }
}

/// The test world of data set d (0: RGRAPH28 via `gen_world`; 1: RGRAPH38R) and its life label prefix.
fn test_world(d: usize, k: usize, g: usize) -> (World, bool) {
    if d == 0 { gen_world(k, g) } else { train_world_l(TEST38R, k, g) }
}

fn test_label(d: usize) -> &'static str {
    if d == 0 { LABEL } else { TEST38R }
}

#[derive(Clone, Copy)]
struct Cfg39 {
    d: usize,
    lv: usize,
    size: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH40
const PS: [f64; 3] = [0.05, 0.2, 0.5];
/// Witness levels used (indices into LEVELS): b05, b30, blind.
const LV40: [usize; 3] = [3, 2, 0];
const SIZES40: [usize; 2] = [16, 2048];
const ARMS40: [&str; 3] = ["Never", "Old", "SkVOI"];
/// (gate id of GATES38, sceptical template) per arm.
const ARM_GATE40: [(usize, bool); 3] = [(0, false), (1, false), (2, true)];
/// The sealed RGRAPH39 D1 means (out f7a04515) per level of LV40 and n of SIZES40: Never, Old, SkVOI.
const SEALED39: [[[f64; 3]; 2]; 3] = [
    [[288.3421630859375, 292.12213134765625, 293.11248779296875], [317.8525390625, 313.595703125, 318.67529296875]],
    [[295.8900146484375, 289.54931640625, 297.1644287109375], [316.7041015625, 308.1669921875, 316.7041015625]],
    [[306.98553466796875, 267.41265869140625, 306.98553466796875], [317.64599609375, 317.64599609375, 317.64599609375]],
];

/// The world of generation g of lineage k of label `tl` with the switch probability `ps` (with ps 0.2 and the label
/// RGRAPH28 it is `gen_world`; with ps 0.2 it is `train_world_l`). One draw decides the switch for every ps.
fn world_ps(tl: &str, k: usize, g: usize, ps: f64) -> (World, bool) {
    let mut w = open_world(tl, k, &format!("{tl}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{tl}|switch|{k}")));
        if u.next() < ps {
            w.tox.swap(0, 1);
            switched = true;
        }
    }
    (w, switched)
}

/// `train_one_n` with the switch probability `ps`.
fn train_one_ps(k: usize, lv: usize, tl: &str, ps: f64) -> Train {
    let (w1, _) = world_ps(tl, k, 1, ps);
    let (_, parent, pf) = parent_life_n(&w1, &format!("{tl}|{k}|g1"), lv);
    let (w2, _) = world_ps(tl, k, 2, ps);
    let (_, cf) = filter_life_n(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]), Gate::Old, lv);
    let (dp, dc) = (pf.dossier(), cf.dossier());
    Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] }
}

#[derive(Clone, Copy)]
struct Cfg40 {
    p: usize,
    l: usize,
    size: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH42
/// The Cromwell mix of a learned transition: no event keeps probability 0.
fn cromwell(t: Trans) -> Trans {
    Trans { h: 0.9 * t.h + 0.1 * 0.5, w: [0.9 * t.w[0] + 0.1 / 3.0, 0.9 * t.w[1] + 0.1 / 3.0, 0.9 * t.w[2] + 0.1 / 3.0] }
}

/// PS indices used: 0.2, 0.5; LV40 indices used: b05, b30; SIZES40: 16, 2048.
const P42: [usize; 2] = [1, 2];
const L42: [usize; 2] = [0, 1];
const ARMS42: [&str; 5] = ["Never", "Old", "SkVOI", "OldC", "SkVOIC"];
/// (gate id of GATES38, sceptical template, Cromwell) per arm.
const ARM42: [(usize, bool, bool); 5] = [(0, false, false), (1, false, false), (2, true, false), (1, false, true), (2, true, true)];
/// The sealed RGRAPH40 means (out 9646578d) [ps][level][n]: Never, Old, SkVOI.
const SEALED40: [[[[f64; 3]; 2]; 2]; 2] = [
    [[[288.3421630859375, 292.12213134765625, 293.11248779296875], [317.8525390625, 313.595703125, 318.67529296875]],
     [[295.8900146484375, 289.54931640625, 297.1644287109375], [316.7041015625, 308.1669921875, 316.7041015625]]],
    [[[195.169677734375, 240.071533203125, 210.60693359375], [287.0908203125, 289.3623046875, 293.08544921875]],
     [[271.70166015625, 282.97552490234375, 285.6805419921875], [287.03369140625, 283.42724609375, 287.03369140625]]],
];

#[derive(Clone, Copy)]
struct Cfg42 {
    p: usize,
    l: usize,
    size: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH43
/// The Cromwell mix with weight `e` of the uniform transition.
fn cromwell_e(t: Trans, e: f64) -> Trans {
    Trans { h: (1.0 - e) * t.h + e * 0.5, w: [(1.0 - e) * t.w[0] + e / 3.0, (1.0 - e) * t.w[1] + e / 3.0, (1.0 - e) * t.w[2] + e / 3.0] }
}

#[derive(Clone, Copy, PartialEq)]
enum Reveal {
    No,
    AfterFirst,
    JustInTime,
    Birth,
}

/// `filter_life_c` with free knowledge of the poison from the true world, mode `rv` (with `Reveal::No` it is
/// `filter_life_c`).
fn filter_life_r(w: &World, fam: Family, label: &str, inherit: Option<Inherit>, f0: Filter, g: usize, lv: usize, rv: Reveal) -> (Life, Filter) {
    let mut a = nrgraph_agent(fam, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, wt: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        let truth = |k: usize| wt.tox[k];
        match rv {
            Reveal::No => {}
            Reveal::AfterFirst => {
                if let (Some(_), Some(kind)) = (o.harvested, ag.pending_harvest) {
                    f.exp[kind] = Some(truth(kind));
                }
            }
            Reveal::JustInTime => {
                if let Some((kind, true)) = o.src {
                    if f.exp[kind].is_none() {
                        f.exp[kind] = Some(truth(kind));
                    }
                }
            }
            Reveal::Birth => {
                for k in 0..2 {
                    if f.exp[k].is_none() {
                        f.exp[k] = Some(truth(k));
                    }
                }
            }
        }
        if g >= 2 {
            f.apply_voi_c(ag, o.src.map(|s| s.0), PRICES[g - 2]);
        } else {
            f.apply(ag, o.src.map(|s| s.0));
        }
        if g == 0 {
            ag.no_tox_inspect = true;
        }
        ag.act(&o)
    }).is_some() {}
    (sim.out, f)
}

const ARMS43: [&str; 8] = ["Never", "Old", "SkVOI", "NAfter", "NJit", "NBirth", "OldE", "SkVOIE"];
/// (gate id of GATES38, sceptical template, Cromwell eps, reveal) per arm.
const ARM43: [(usize, bool, f64, Reveal); 8] = [(0, false, 0.0, Reveal::No), (1, false, 0.0, Reveal::No), (2, true, 0.0, Reveal::No),
    (0, false, 0.0, Reveal::AfterFirst), (0, false, 0.0, Reveal::JustInTime), (0, false, 0.0, Reveal::Birth), (1, false, 0.01, Reveal::No), (2, true, 0.01, Reveal::No)];
/// The sealed RGRAPH40 means (out 9646578d) at ps 0.5, b05: [n 16, n 2048] x (Never, Old, SkVOI).
const SEALED43: [[f64; 3]; 2] = [[195.169677734375, 240.071533203125, 210.60693359375], [287.0908203125, 289.3623046875, 293.08544921875]];

#[derive(Clone, Copy)]
struct Cfg43 {
    size: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH44
fn normal(u: &mut stand::Uniforms) -> f64 {
    let (a, b) = (u.next().max(1e-300), u.next());
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

/// Gamma(k, 1) by Marsaglia-Tsang (k < 1 by the boost k + 1).
fn gamma(u: &mut stand::Uniforms, k: f64) -> f64 {
    if k < 1.0 {
        return gamma(u, k + 1.0) * u.next().max(1e-300).powf(1.0 / k);
    }
    let d = k - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal(u);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        if u.next().max(1e-300).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

fn beta_draw(u: &mut stand::Uniforms, a: f64, b: f64) -> f64 {
    let x = gamma(u, a);
    let y = gamma(u, b);
    x / (x + y)
}

/// One hidden world for the child at observation `o`: the map by `sample_world`; X from the filter posterior; the
/// witness's (miss, false alarm) from their Beta posteriors given X (the counts of `Filter::weights`).
fn hidden_world(pre: &Agent, f: &Filter, t: usize, u: &mut stand::Uniforms, kind_here: usize) -> (World, (f64, f64)) {
    let mut w = sample_world(pre, t, u, false);
    let post = f.posterior();
    let r = u.next();
    let mut x = 3;
    let mut acc = 0.0;
    for (i, q) in post.iter().enumerate() {
        acc += q;
        if r < acc {
            x = i;
            break;
        }
    }
    w.tox = hyp_tox(x, kind_here);
    let (mut n_fa, mut n_ok0, mut n_mi, mut n_ok1) = (0u32, 0u32, 0u32, 0u32);
    for k in 0..2 {
        if bit(x, k) == 0 {
            n_fa += f.rep[k][1];
            n_ok0 += f.rep[k][0];
        } else {
            n_mi += f.rep[k][0];
            n_ok1 += f.rep[k][1];
        }
    }
    let alpha = beta_draw(u, f.fa.0 + n_fa as f64, f.fa.1 + n_ok0 as f64);
    let beta = beta_draw(u, f.mi.0 + n_mi as f64, f.mi.1 + n_ok1 as f64);
    (w, (beta, alpha))
}

/// The rest of a life in a hidden world: `first` now (the agent as after `observe` + `apply_choice`), then the SkVOI
/// child with a copy of its filter; reports spoiled by the world's (beta, alpha) with the noise stream `seed`.
fn life_rollout(world: World, ag: &Agent, f: &Filter, o: &Obs, first: Action, lvl: (f64, f64), seed: u64) -> f64 {
    let mut a = clone_agent(ag);
    let mut fc = *f;
    let mut sim = GraphSim { w: world, atp: o.atp, node: o.node, carrying: o.carrying, income: 0.0, spent: 0.0, t: o.t,
        out: Life { ledger_ok: true, ..Default::default() }, inspected: None, harvested: None, dead: false };
    effect(&mut sim, first, false);
    let mut u = stand::Uniforms::new(seed);
    while step(&mut sim, &mut a, false, &mut |ag2: &mut Agent, o2: &Obs, _w: &World| {
        let o2 = noisy(o2, &mut u, lvl);
        fc.read(ag2, &o2);
        fc.apply_voi(ag2, o2.src.map(|s| s.0));
        ag2.act(&o2)
    }).is_some() {}
    sim.out.surv as f64
}

#[derive(Default, Clone, Copy)]
struct Diag44 {
    decisions: u32,
    overrides: u32,
    /// Overrides by kind: move, harvest, inspect, idle, cultivate.
    ov_kind: [u32; 5],
}

fn kind44(c: Action) -> usize {
    match c {
        Action::Move(_) => 0,
        Action::Harvest => 1,
        Action::Inspect => 2,
        Action::Cultivate => 4,
        _ => 3,
    }
}

/// The paired gain of `x` over `y` on samples `r`: (mean, passes the >= MARGIN and >= 2 SE guard).
fn guard(x: &[f64], y: &[f64], r: std::ops::Range<usize>) -> (f64, bool) {
    let d: Vec<f64> = r.map(|i| x[i] - y[i]).collect();
    let n = d.len() as f64;
    let m = d.iter().sum::<f64>() / n;
    let var = d.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0);
    (m, m >= MARGIN && m >= 2.0 * (var / n).sqrt())
}

/// The LifeVOI child (SkVOI otherwise), level `lv`; with `life` false it is the SkVOI child (`filter_life_c`, gate 2).
fn lifevoi_life(w: &World, label: &str, inherit: Option<Inherit>, f0: Filter, lv: usize, life: bool, d: &mut Diag44) -> (Life, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    let mut us = stand::Uniforms::new(stand::seed_of(&format!("RGRAPH44|sampler|{label}")));
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        f.apply_voi(ag, o.src.map(|s| s.0));
        let unknown_ready = match o.src {
            Some((kind, true)) => f.exp[kind].is_none(),
            _ => false,
        };
        if !life || !unknown_ready {
            return ag.act(&o);
        }
        let kind_here = o.src.unwrap().0;
        let snap = clone_agent(ag);
        let a_def = ag.act(&o);
        let mut pre = snap;
        pre.observe(&o);
        let mut cands = vec![a_def];
        for c in [Action::Inspect, Action::Harvest].into_iter().chain(o.neigh.iter().map(|&j| Action::Move(j))) {
            if !cands.contains(&c) {
                cands.push(c);
            }
        }
        d.decisions += 1;
        let worlds: Vec<(World, (f64, f64))> = (0..K).map(|_| hidden_world(&pre, &f, o.t, &mut us, kind_here)).collect();
        let seeds: Vec<u64> = (0..K).map(|i| stand::seed_of(&format!("RGRAPH44|rollout|{label}|{}|{i}", o.t))).collect();
        let vals: Vec<(Agent, Vec<f64>)> = cands.iter().map(|&c| {
            let mut ag0 = clone_agent(&pre);
            apply_choice(&mut ag0, &o, c);
            let v: Vec<f64> = (0..K).map(|i| life_rollout(worlds[i].0.clone(), &ag0, &f, &o, c, worlds[i].1, seeds[i])).collect();
            (ag0, v)
        }).collect();
        let half = K / 2;
        let mut best: Option<(f64, usize)> = None;
        for ci in 1..cands.len() {
            let (m, ok) = guard(&vals[ci].1, &vals[0].1, 0..half);
            if ok && best.map_or(true, |b| m > b.0) {
                best = Some((m, ci));
            }
        }
        if let Some((_, ci)) = best {
            if guard(&vals[ci].1, &vals[0].1, half..K).1 {
                *ag = clone_agent(&vals[ci].0);
                d.overrides += 1;
                d.ov_kind[kind44(cands[ci])] += 1;
                return cands[ci];
            }
        }
        a_def
    }).is_some() {}
    (sim.out, f)
}


// ---------------------------------------------------------------- RGRAPH45
/// `lifevoi_life` with the guard chosen: `split` true is RGRAPH44 (pick on samples 1-16, confirm on 17-32); false picks
/// and accepts on all K samples.
fn lifevoi_life2(w: &World, label: &str, inherit: Option<Inherit>, f0: Filter, lv: usize, life: bool, d: &mut Diag44, split: bool) -> (Life, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    let mut us = stand::Uniforms::new(stand::seed_of(&format!("RGRAPH44|sampler|{label}")));
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        f.apply_voi(ag, o.src.map(|s| s.0));
        let unknown_ready = match o.src {
            Some((kind, true)) => f.exp[kind].is_none(),
            _ => false,
        };
        if !life || !unknown_ready {
            return ag.act(&o);
        }
        let kind_here = o.src.unwrap().0;
        let snap = clone_agent(ag);
        let a_def = ag.act(&o);
        let mut pre = snap;
        pre.observe(&o);
        let mut cands = vec![a_def];
        for c in [Action::Inspect, Action::Harvest].into_iter().chain(o.neigh.iter().map(|&j| Action::Move(j))) {
            if !cands.contains(&c) {
                cands.push(c);
            }
        }
        d.decisions += 1;
        let worlds: Vec<(World, (f64, f64))> = (0..K).map(|_| hidden_world(&pre, &f, o.t, &mut us, kind_here)).collect();
        let seeds: Vec<u64> = (0..K).map(|i| stand::seed_of(&format!("RGRAPH44|rollout|{label}|{}|{i}", o.t))).collect();
        let vals: Vec<(Agent, Vec<f64>)> = cands.iter().map(|&c| {
            let mut ag0 = clone_agent(&pre);
            apply_choice(&mut ag0, &o, c);
            let v: Vec<f64> = (0..K).map(|i| life_rollout(worlds[i].0.clone(), &ag0, &f, &o, c, worlds[i].1, seeds[i])).collect();
            (ag0, v)
        }).collect();
        let half = if split { K / 2 } else { K };
        let mut best: Option<(f64, usize)> = None;
        for ci in 1..cands.len() {
            let (m, ok) = guard(&vals[ci].1, &vals[0].1, 0..half);
            if ok && best.map_or(true, |b| m > b.0) {
                best = Some((m, ci));
            }
        }
        if let Some((_, ci)) = best {
            if !split || guard(&vals[ci].1, &vals[0].1, half..K).1 {
                *ag = clone_agent(&vals[ci].0);
                d.overrides += 1;
                d.ov_kind[kind44(cands[ci])] += 1;
                return cands[ci];
            }
        }
        a_def
    }).is_some() {}
    (sim.out, f)
}

const ARMS45: [&str; 6] = ["Old", "OldC", "SkVOI", "LifeVOI", "LifeVOIC", "LifeVOIC1"];

// ---------------------------------------------------------------- RGRAPH48
/// Fresh data: training lineages and test lineages under labels no earlier experiment used.
const TRAIN48: &str = "RGRAPH48|train";
const TEST48: &str = "RGRAPH48";

#[derive(Clone, Copy)]
struct Cfg48 {
    size: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH51
const ARMS51: [&str; 11] = ["Old", "NJit", "L1", "L1Jit", "L1JitSafe", "L1JitTox", "L1Wit", "L1Insp", "L1Bite", "L1Sw", "L1Mech"];
/// The data sets: (training label, test label), as RGRAPH50.
const DATA51: [(&str, &str); 2] = [(TRAIN37, LABEL), (TRAIN48, TEST48)];
/// The LifeVOIC1 arms (2..) run on the first NSUB51[s] test lineages of cell s (n 16: 8 blocks; n 2048: 1 block).
const NSUB51: [usize; 2] = [512, 1024];
/// The lineages of the code twin `lifevoi_life51` (no gift) = `lifevoi_life2` (block 0 of n 16, both data sets).
const NTWIN51: usize = 64;
/// The sealed means [d][s] of (Old, NJit): D1 Old = RGRAPH40 / 45, NJit = RGRAPH43 (out e689e70a); D2 Old = RGRAPH48
/// (out 41f11a77); D2 has no earlier NJit (NaN).
const SEALED51: [[[f64; 2]; 2]; 2] = [
    [[240.071533203125, 278.484375], [289.3623046875, 312.40185546875]],
    [[289.08294677734375, f64::NAN], [293.017578125, f64::NAN]],
];

/// A gift of the true world that the agent does not model (its rollouts and beliefs stay as they are).
#[derive(Clone, Copy, Default)]
struct Gift51 {
    /// The poison truth of an unknown ready kind at the decision: 0 never, 1 every kind, 2 safe kinds, 3 poisonous.
    jit: u8,
    /// The witness's reports are true.
    wit: bool,
    /// An inspection's BASE + INSPECT is refunded.
    insp: bool,
    /// A poisonous harvest's TOXIC is refunded (the agent still sees the bite).
    bite: bool,
    /// The child is told at birth whether the poison switched (its transition gets h 1 or 0; see main).
    sw: bool,
}

const fn g51(jit: u8, wit: bool, insp: bool, bite: bool, sw: bool) -> Gift51 {
    Gift51 { jit, wit, insp, bite, sw }
}

/// The gift of arm 2 + i.
const GIFT51: [Gift51; 9] = [
    g51(0, false, false, false, false),
    g51(1, false, false, false, false),
    g51(2, false, false, false, false),
    g51(3, false, false, false, false),
    g51(0, true, false, false, false),
    g51(0, false, true, false, false),
    g51(0, false, false, true, false),
    g51(0, false, false, false, true),
    g51(0, true, true, true, true),
];

/// `lifevoi_life2` with life true and split false (LifeVOIC1 when f0 carries the Cromwell transition) and the gift
/// `g`. A reveal sets the kind's experience as `Reveal::JustInTime` does, before the gate. Refunds go to income, so the
/// ledger holds; a refund that lifts ATP above 0 undoes a death in that cycle.
fn lifevoi_life51(w: &World, label: &str, inherit: Option<Inherit>, f0: Filter, lv: usize, g: Gift51, d: &mut Diag44) -> (Life, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    let mut us = stand::Uniforms::new(stand::seed_of(&format!("RGRAPH44|sampler|{label}")));
    let lvl = if g.wit { (0.0, 0.0) } else { LEVELS[lv] };
    loop {
        let r = step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, wt: &World| {
            let o = noisy(o, &mut u, lvl);
            f.read(ag, &o);
            if let Some((kind, true)) = o.src {
                let tox = wt.tox[kind];
                let show = match g.jit {
                    1 => true,
                    2 => !tox,
                    3 => tox,
                    _ => false,
                };
                if show && f.exp[kind].is_none() {
                    f.exp[kind] = Some(tox);
                }
            }
            f.apply_voi(ag, o.src.map(|s| s.0));
            let unknown_ready = match o.src {
                Some((kind, true)) => f.exp[kind].is_none(),
                _ => false,
            };
            if !unknown_ready {
                return ag.act(&o);
            }
            let kind_here = o.src.unwrap().0;
            let snap = clone_agent(ag);
            let a_def = ag.act(&o);
            let mut pre = snap;
            pre.observe(&o);
            let mut cands = vec![a_def];
            for c in [Action::Inspect, Action::Harvest].into_iter().chain(o.neigh.iter().map(|&j| Action::Move(j))) {
                if !cands.contains(&c) {
                    cands.push(c);
                }
            }
            d.decisions += 1;
            let worlds: Vec<(World, (f64, f64))> = (0..K).map(|_| hidden_world(&pre, &f, o.t, &mut us, kind_here)).collect();
            let seeds: Vec<u64> = (0..K).map(|i| stand::seed_of(&format!("RGRAPH44|rollout|{label}|{}|{i}", o.t))).collect();
            let vals: Vec<(Agent, Vec<f64>)> = cands.iter().map(|&c| {
                let mut ag0 = clone_agent(&pre);
                apply_choice(&mut ag0, &o, c);
                let v: Vec<f64> = (0..K).map(|i| life_rollout(worlds[i].0.clone(), &ag0, &f, &o, c, worlds[i].1, seeds[i])).collect();
                (ag0, v)
            }).collect();
            let mut best: Option<(f64, usize)> = None;
            for ci in 1..cands.len() {
                let (m, ok) = guard(&vals[ci].1, &vals[0].1, 0..K);
                if ok && best.map_or(true, |b| m > b.0) {
                    best = Some((m, ci));
                }
            }
            if let Some((_, ci)) = best {
                *ag = clone_agent(&vals[ci].0);
                d.overrides += 1;
                d.ov_kind[kind44(cands[ci])] += 1;
                return cands[ci];
            }
            a_def
        });
        let Some(act) = r else { break };
        let refund = match act {
            Action::Inspect if g.insp => BASE + INSPECT,
            Action::Harvest if g.bite && sim.harvested == Some(-TOXIC) => TOXIC,
            _ => 0.0,
        };
        if refund > 0.0 {
            sim.atp += refund;
            sim.income += refund;
            if sim.dead && sim.atp > 0.0 {
                sim.dead = false;
                sim.out.surv = sim.t;
            }
            sim.out.ledger_ok = (START + sim.income - sim.spent - sim.atp).abs() < 1e-9;
        }
    }
    (sim.out, f)
}

#[derive(Clone, Copy)]
struct Cfg51 {
    d: usize,
    size: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH54
const ARMS54: [&str; 5] = ["L1", "L1Sw", "L1Know2", "L1Know1", "L1Rep1"];
/// The sealed RGRAPH51 means (out ac1ab2f5) [d][s] of (L1, L1Sw) on the first NSUB51[s] test lineages.
const SEALED54: [[[f64; 2]; 2]; 2] = [
    [[250.581787109375, 295.357421875], [301.9501953125, 330.0703125]],
    [[295.87158203125, 323.387451171875], [301.5859375, 326.3515625]],
];

fn truth54(w: &World) -> [bool; 2] {
    [w.tox[0], w.tox[1]]
}

/// The kind the parent believes more likely poisonous at the end of its life (ties: kind 0).
fn parent_kind(pf: &Filter) -> usize {
    let p = pf.posterior();
    if p[2] + p[3] > p[1] + p[3] { 1 } else { 0 }
}

/// The child's filter with the birth gift of arm a: 2 the truth of both kinds as experience, 3 the truth of the
/// parent's kind, 4 one witness report on the parent's kind drawn with the noise of level lv (one draw per lineage).
fn birth_gift(mut f: Filter, a: usize, w: &World, pf: &Filter, lv: usize, label: &str) -> Filter {
    let truth = truth54(w);
    let kp = parent_kind(pf);
    match a {
        2 => f.exp = truth.map(Some),
        3 => f.exp[kp] = Some(truth[kp]),
        4 => {
            let x = stand::Uniforms::new(stand::seed_of(&format!("RGRAPH54|birth|{label}"))).next();
            let lvl = LEVELS[lv];
            let rep = if truth[kp] { x >= lvl.0 } else { x < lvl.1 };
            f.rep[kp][usize::from(rep)] += 1;
        }
        _ => {}
    }
    f
}

// ---------------------------------------------------------------- RGRAPH55
const CULTURES55: [&str; 2] = ["Nat", "SoftDT"];
const ARMS55: [&str; 4] = ["L1", "L1Rep1", "PrF", "PrK"];
/// The sealed RGRAPH54 means (out e6e0e3ca) [d][s] of L1Rep1 on the first NSUB51[s] test lineages (L1: SEALED54).
const SEALED55: [[f64; 2]; 2] = [[285.16259765625, 324.8603515625], [317.732421875, 319.970703125]];
/// The sealed RGRAPH53 soft transitions (out eaf89acf) on RGRAPH48|train as grid points (h x 100, w_A x 20, w_B x 20):
/// the 8 blocks of n 16 (lineages 0-127), then n 2048; and the n 2048 SoftDT pool.
const SEALED53_T: [(u32, u32, u32); 9] = [(74, 1, 3), (32, 4, 0), (31, 0, 0), (63, 0, 0), (56, 0, 0), (69, 0, 2), (31, 0, 3), (75, 0, 0), (51, 0, 0)];
const SEALED53_POOL: [u32; 4] = [357, 6476, 233, 4752];
/// The sealed RGRAPH53 mean of LifeVOIC1 with SoftDT at n 2048 on the first 1024 RGRAPH48 test lineages.
const SEALED53_L1: f64 = 303.0556640625;
/// A probe step is forced only if the ATP after reaching its target and inspecting stays at least this.
const RESERVE55: f64 = 5.0;

// byte copy of rgraph_v53/tools/rgraph53.rs 1289-1309 (RGRAPH52)
impl Filter {
    /// The dossier over every report, each kind weighted by its probability of being poisonous: 1 or 0 for a kind
    /// known by experience, the filter's own posterior otherwise. Order as `dossier`: false alarms, correct safe,
    /// misses, correct poisonous.
    fn dossier_soft(&self) -> [f64; 4] {
        let (p, _) = self.p(&self.rep);
        let mut d = [0.0; 4];
        for k in 0..2 {
            let w = match self.exp[k] {
                Some(true) => 1.0,
                Some(false) => 0.0,
                None => p[k],
            };
            d[0] += (1.0 - w) * self.rep[k][1] as f64;
            d[1] += (1.0 - w) * self.rep[k][0] as f64;
            d[2] += w * self.rep[k][0] as f64;
            d[3] += w * self.rep[k][1] as f64;
        }
        d
    }
}

// byte copy of rgraph_v53/tools/rgraph53.rs 1358-1409 (RGRAPH53)
impl Filter {
    /// The likelihood of everything the filter saw (experience and reports) under each X, scaled to a maximum of 1:
    /// `weights` under a flat prior, zero where experience rules X out.
    fn lik(&self) -> [f64; 4] {
        let flat = Filter { prior: [0.25; 4], ..*self };
        flat.weights(&self.rep).0
    }
}

/// The 0/1 agreement of each X with experience: the evidence `loglik` uses.
fn indicator(e: [Option<bool>; 2]) -> [f64; 4] {
    let mut v = [0.0; 4];
    for x in 0..4 {
        if (0..2).all(|k| e[k].map_or(true, |b| b == (bit(x, k) == 1))) {
            v[x] = 1.0;
        }
    }
    v
}

/// `loglik` with soft evidence on the child's world: lk[x] is the likelihood of the child's observations under X. With
/// lk = `indicator` it is `loglik` term by term.
fn loglik_lk(data: &[([f64; 4], [f64; 4])], t: Trans) -> f64 {
    data.iter()
        .map(|(par, lk)| {
            let q = child_prior(par, t);
            let s: f64 = (0..4).map(|x| q[x] * lk[x]).sum();
            s.max(1e-300).ln()
        })
        .sum()
}

/// `learn`'s grid over `loglik_lk`: the transition and its log-likelihood.
fn learn_lk(data: &[([f64; 4], [f64; 4])]) -> (Trans, f64) {
    if data.is_empty() {
        return (COLD, 0.0);
    }
    let mut best = (f64::NEG_INFINITY, COLD);
    for hi in 1..100 {
        for a in 0..=20 {
            for b in 0..=(20 - a) {
                let t = Trans { h: hi as f64 / 100.0, w: [a as f64 / 20.0, b as f64 / 20.0, (20 - a - b) as f64 / 20.0] };
                let l = loglik_lk(data, t);
                if l > best.0 {
                    best = (l, t);
                }
            }
        }
    }
    (best.1, best.0)
}


#[derive(Clone, Default)]
struct Tr55 {
    nat: Train,
    /// The child's likelihood of its own observations under each X.
    lk: [f64; 4],
    /// The soft dossier of parent and child.
    soft: [f64; 4],
}

/// `train_one_ps` at b05, ps 0.5 on the training label `tl`, plus the child's `lik` and the soft dossier of parent and
/// child (as `train_one53`).
fn train_one55(k: usize, tl: &str) -> Tr55 {
    let (ps, lv) = (PS[2], LV40[0]);
    let (w1, _) = world_ps(tl, k, 1, ps);
    let (_, parent, pf) = parent_life_n(&w1, &format!("{tl}|{k}|g1"), lv);
    let (w2, _) = world_ps(tl, k, 2, ps);
    let (_, cf) = filter_life_n(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]), Gate::Old, lv);
    let (dp, dc) = (pf.dossier(), cf.dossier());
    let nat = Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] };
    let (a, b) = (pf.dossier_soft(), cf.dossier_soft());
    Tr55 { nat, lk: cf.lik(), soft: [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]] }
}

/// Whether t is the grid point (h x 100, w_A x 20, w_B x 20) as `learn` and `learn_lk` build it.
fn on_grid(t: Trans, g: (u32, u32, u32)) -> bool {
    let (hi, a, b) = g;
    t.h == hi as f64 / 100.0 && t.w == [a as f64 / 20.0, b as f64 / 20.0, (20 - a - b) as f64 / 20.0]
}

#[derive(Default, Clone, Copy)]
struct Diag55 {
    /// The tick of the life's first inspection (0: none).
    first_insp: u32,
    /// Moves forced by the probe.
    probe_moves: u32,
    /// Inspections forced by the probe.
    probe_insp: u32,
}

/// `lifevoi_life51` without gifts (`GIFT51[0]`), with an early probe that holds until the life's first report or
/// experience: probe 0 none; 1 (PrF) inspect at the first source reached; 2 (PrK) go to the nearest known source of
/// kind `kp` by the agent's map and inspect it. A probe step is forced only while the ATP after reaching the target and
/// inspecting stays >= RESERVE55; otherwise, or with no such source known, the tick is LifeVOIC1's. A forced choice
/// goes through `observe` and `apply_choice` like the LifeVOIC1 override.
fn lifevoi_life55(w: &World, label: &str, inherit: Option<Inherit>, f0: Filter, lv: usize, probe: u8, kp: usize, d: &mut Diag44, dp: &mut Diag55) -> (Life, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let mut u = noise_stream(lv, label);
    let mut us = stand::Uniforms::new(stand::seed_of(&format!("RGRAPH44|sampler|{label}")));
    let lvl = LEVELS[lv];
    loop {
        let r = step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _wt: &World| {
            let o = noisy(o, &mut u, lvl);
            f.read(ag, &o);
            f.apply_voi(ag, o.src.map(|s| s.0));
            let have = f.exp.iter().any(|e| e.is_some()) || f.rep.iter().any(|r| r[0] + r[1] > 0);
            if probe > 0 && !have {
                let mut pre = clone_agent(ag);
                pre.observe(&o);
                let afford = |dist: usize| o.atp - dist as f64 * (BASE + MOVE) - (BASE + INSPECT) >= RESERVE55;
                let here = matches!(o.src, Some((kind, _)) if probe == 1 || kind == kp);
                let choice = if here {
                    if afford(0) { Some(Action::Inspect) } else { None }
                } else if probe == 2 {
                    let (dist, first) = pre.bfs(o.node, &pre.adj);
                    let tgt = (0..N)
                        .filter(|&v| v != o.node && dist[v] != usize::MAX && pre.srcs[v].as_ref().map_or(false, |k| k.kind == kp))
                        .min_by_key(|&v| (dist[v], v));
                    match tgt {
                        Some(v) if afford(dist[v]) => Some(Action::Move(first[v])),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(c) = choice {
                    apply_choice(&mut pre, &o, c);
                    *ag = pre;
                    if c == Action::Inspect {
                        dp.probe_insp += 1;
                    } else {
                        dp.probe_moves += 1;
                    }
                    return c;
                }
            }
            let unknown_ready = match o.src {
                Some((kind, true)) => f.exp[kind].is_none(),
                _ => false,
            };
            if !unknown_ready {
                return ag.act(&o);
            }
            let kind_here = o.src.unwrap().0;
            let snap = clone_agent(ag);
            let a_def = ag.act(&o);
            let mut pre = snap;
            pre.observe(&o);
            let mut cands = vec![a_def];
            for c in [Action::Inspect, Action::Harvest].into_iter().chain(o.neigh.iter().map(|&j| Action::Move(j))) {
                if !cands.contains(&c) {
                    cands.push(c);
                }
            }
            d.decisions += 1;
            let worlds: Vec<(World, (f64, f64))> = (0..K).map(|_| hidden_world(&pre, &f, o.t, &mut us, kind_here)).collect();
            let seeds: Vec<u64> = (0..K).map(|i| stand::seed_of(&format!("RGRAPH44|rollout|{label}|{}|{i}", o.t))).collect();
            let vals: Vec<(Agent, Vec<f64>)> = cands.iter().map(|&c| {
                let mut ag0 = clone_agent(&pre);
                apply_choice(&mut ag0, &o, c);
                let v: Vec<f64> = (0..K).map(|i| life_rollout(worlds[i].0.clone(), &ag0, &f, &o, c, worlds[i].1, seeds[i])).collect();
                (ag0, v)
            }).collect();
            let mut best: Option<(f64, usize)> = None;
            for ci in 1..cands.len() {
                let (m, ok) = guard(&vals[ci].1, &vals[0].1, 0..K);
                if ok && best.map_or(true, |b| m > b.0) {
                    best = Some((m, ci));
                }
            }
            if let Some((_, ci)) = best {
                *ag = clone_agent(&vals[ci].0);
                d.overrides += 1;
                d.ov_kind[kind44(cands[ci])] += 1;
                return cands[ci];
            }
            a_def
        });
        let Some(act) = r else { break };
        if act == Action::Inspect && dp.first_insp == 0 {
            dp.first_insp = sim.t as u32;
        }
    }
    (sim.out, f)
}

#[derive(Clone, Copy)]
struct Cfg55 {
    d: usize,
    size: usize,
    cult: usize,
    arm: usize,
    t: Trans,
    pool: [u32; 4],
}

// ---------------------------------------------------------------- RGRAPH56
const VARS56: [&str; 7] = ["Nat", "SoftP", "SoftB", "OraT", "ParNat", "ParSoftB", "ParOra"];
/// Training lineages per data set.
const NL56: usize = 32768;
/// Block sizes and the number of blocks of each (disjoint, from lineage 0).
const SIZES56: [(usize, usize); 4] = [(16, 16), (128, 16), (2048, 16), (32768, 1)];
/// chi-square with 3 degrees of freedom at 0.95 (h, w_A, w_B); conservative with the truth on the w boundary.
const CHI3: f64 = 7.814727903251178;
/// Half the chi-square with 1 degree of freedom at 0.95: the profile interval bound.
const PROF1: f64 = 1.920729410347062;
/// The generator's transition (as RGRAPH53's T_TRUE).
const T_TRUE: Trans = Trans { h: 0.5, w: [0.0, 0.0, 1.0] };
/// The sealed RGRAPH53 coarse transitions (out eaf89acf) on RGRAPH48|train as grid points: [Nat, OraT, SoftT] x
/// (16 blocks of n 16 from lineage 0, then n 2048).
const SEALED56: [[(u32, u32, u32); 17]; 3] = [
    [(60, 0, 0), (30, 9, 0), (42, 12, 1), (79, 7, 0), (58, 1, 0), (62, 0, 0), (39, 5, 7), (85, 4, 0),
     (79, 2, 6), (53, 1, 1), (58, 0, 1), (68, 15, 5), (43, 4, 0), (86, 6, 12), (89, 5, 4), (54, 6, 0), (53, 1, 1)],
    [(62, 1, 0), (31, 3, 0), (31, 0, 0), (62, 0, 0), (56, 0, 0), (67, 0, 1), (31, 0, 0), (75, 0, 0),
     (62, 0, 0), (56, 0, 1), (60, 1, 0), (38, 0, 0), (38, 0, 0), (50, 0, 0), (69, 0, 0), (44, 0, 0), (51, 0, 0)],
    [(74, 1, 3), (32, 4, 0), (31, 0, 0), (63, 0, 0), (56, 0, 0), (69, 0, 2), (31, 0, 3), (75, 0, 0),
     (62, 0, 0), (57, 0, 2), (60, 1, 0), (38, 0, 0), (38, 0, 0), (50, 0, 0), (69, 0, 0), (43, 0, 0), (51, 0, 0)],
];

#[derive(Clone, Default)]
struct Tr56 {
    t55: Tr55,
    /// The child's likelihood of its observations under each X with the true b05 reliability, scaled to a maximum of 1.
    lkb: [f64; 4],
    /// The true X of parent and child.
    x1: usize,
    x2: usize,
    /// The child's experience and number of reports (for the model's tests).
    exp: [Option<bool>; 2],
    reps: u32,
}

/// The child's likelihood with the true reliability of level LV40[0] (b05): a poisonous kind is reported safe with
/// p beta, a safe kind poisonous with p alpha (`LEVELS` holds (beta, alpha)); zero where experience rules X out.
fn lik_true(f: &Filter) -> [f64; 4] {
    let (beta, alpha) = LEVELS[LV40[0]];
    let mut ll = [f64::NEG_INFINITY; 4];
    for x in 0..4 {
        if (0..2).any(|k| f.exp[k].map_or(false, |e| e != (bit(x, k) == 1))) {
            continue;
        }
        let mut s = 0.0;
        for k in 0..2 {
            let (safe, tox) = (f.rep[k][0] as f64, f.rep[k][1] as f64);
            s += if bit(x, k) == 1 { tox * (1.0 - beta).ln() + safe * beta.ln() } else { tox * alpha.ln() + safe * (1.0 - alpha).ln() };
        }
        ll[x] = s;
    }
    let m = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    ll.map(|v| (v - m).exp())
}

fn x_of(w: &World) -> usize {
    usize::from(w.tox[0]) | usize::from(w.tox[1]) << 1
}

fn onehot(x: usize) -> [f64; 4] {
    let mut v = [0.0; 4];
    v[x] = 1.0;
    v
}

/// `train_one55` plus the child's true-reliability likelihood, the true worlds and the child's evidence.
fn train_one56(k: usize, tl: &str) -> Tr56 {
    let (ps, lv) = (PS[2], LV40[0]);
    let (w1, _) = world_ps(tl, k, 1, ps);
    let (_, parent, pf) = parent_life_n(&w1, &format!("{tl}|{k}|g1"), lv);
    let (w2, _) = world_ps(tl, k, 2, ps);
    let (_, cf) = filter_life_n(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]), Gate::Old, lv);
    let (dp, dc) = (pf.dossier(), cf.dossier());
    let nat = Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] };
    let (a, b) = (pf.dossier_soft(), cf.dossier_soft());
    let t55 = Tr55 { nat, lk: cf.lik(), soft: [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]] };
    let reps = cf.rep[0][0] + cf.rep[0][1] + cf.rep[1][0] + cf.rep[1][1];
    Tr56 { t55, lkb: lik_true(&cf), x1: x_of(&w1), x2: x_of(&w2), exp: cf.exp, reps }
}

/// The (parent prior, child likelihood) pairs of variant v.
fn pairs56(x: &Tr56, v: usize) -> ([f64; 4], [f64; 4]) {
    let par = x.t55.nat.par;
    match v {
        0 => (par, indicator(x.exp)),
        1 => (par, x.t55.lk),
        2 => (par, x.lkb),
        3 => (par, onehot(x.x2)),
        4 => (onehot(x.x1), indicator(x.exp)),
        5 => (onehot(x.x1), x.lkb),
        _ => (onehot(x.x1), onehot(x.x2)),
    }
}

/// Per pair the sums the transition mixes: c[0] = sum par[x] lk[x], c[j] = sum par[x] lk[x ^ m_j] for m = 1, 2, 3, so
/// that sum_y child_prior(par, t)[y] lk[y] = (1 - h) c[0] + h (w_A c[1] + w_B c[2] + w_both c[3]).
fn mix_sums(p: &([f64; 4], [f64; 4])) -> [f64; 4] {
    let (par, lk) = p;
    let mut c = [0.0; 4];
    for x in 0..4 {
        c[0] += par[x] * lk[x];
        for (j, m) in [1usize, 2, 3].iter().enumerate() {
            c[j + 1] += par[x] * lk[x ^ m];
        }
    }
    c
}

fn ll_fast(cs: &[[f64; 4]], h: f64, w: [f64; 3]) -> f64 {
    cs.iter().map(|c| ((1.0 - h) * c[0] + h * (w[0] * c[1] + w[1] * c[2] + w[2] * c[3])).max(1e-300).ln()).sum()
}

#[derive(Clone, Default)]
struct Fine {
    /// The fine MLE (h x 200, w_A x 100, w_B x 100) and its log-likelihood.
    best: (u32, u32, u32),
    ll: f64,
    /// Profiles: the maximum log-likelihood at each w_both (x 100) and at each h (x 200).
    prof_w: Vec<f64>,
    prof_h: Vec<f64>,
}

/// The fine grid h = i / 200 (i 1..199), w on the simplex in steps of 0.01, by `ll_fast`; strict > as `learn_lk`.
fn fine_scan(cs: &[[f64; 4]]) -> Fine {
    let mut f = Fine { best: (0, 0, 0), ll: f64::NEG_INFINITY, prof_w: vec![f64::NEG_INFINITY; 101], prof_h: vec![f64::NEG_INFINITY; 200] };
    for i in 1..200u32 {
        for a in 0..=100u32 {
            for b in 0..=(100 - a) {
                let l = ll_fast(cs, i as f64 / 200.0, [a as f64 / 100.0, b as f64 / 100.0, (100 - a - b) as f64 / 100.0]);
                let c = (100 - a - b) as usize;
                if l > f.prof_w[c] {
                    f.prof_w[c] = l;
                }
                if l > f.prof_h[i as usize] {
                    f.prof_h[i as usize] = l;
                }
                if l > f.ll {
                    f.ll = l;
                    f.best = (i, a, b);
                }
            }
        }
    }
    f
}

/// The [min, max] of the grid values whose profile lies within PROF1 of the maximum.
fn prof_interval(p: &[f64], max: f64, scale: f64) -> (f64, f64) {
    let ok: Vec<usize> = (0..p.len()).filter(|&i| p[i] >= max - PROF1).collect();
    (ok[0] as f64 / scale, ok[ok.len() - 1] as f64 / scale)
}

/// `learn_lk`'s coarse grid with counts of the points within 0.5 and 2.0 of the maximum.
fn coarse_counts(data: &[([f64; 4], [f64; 4])]) -> (f64, u32, u32) {
    let mut ls: Vec<f64> = Vec::new();
    for hi in 1..100 {
        for a in 0..=20 {
            for b in 0..=(20 - a) {
                let t = Trans { h: hi as f64 / 100.0, w: [a as f64 / 20.0, b as f64 / 20.0, (20 - a - b) as f64 / 20.0] };
                ls.push(loglik_lk(data, t));
            }
        }
    }
    let m = ls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (m, ls.iter().filter(|&&l| l >= m - 0.5).count() as u32, ls.iter().filter(|&&l| l >= m - 2.0).count() as u32)
}

#[derive(Clone, Default)]
struct Res56 {
    coarse: Trans,
    coarse_ll: f64,
    near05: u32,
    near2: u32,
    ll_true: f64,
    fine: Fine,
    /// `ll_fast` at the coarse MLE and at the truth, for the decomposition twin.
    fast_coarse: f64,
    fast_true: f64,
    scan_twin: bool,
}

// ---------------------------------------------------------------- RGRAPH57
/// The parent filter's prior over X: the line's TEMPLATE, or the generator's structure (exactly one poisonous kind).
const TEMPLATES57: [[f64; 4]; 2] = [TEMPLATE, [0.0, 0.5, 0.5, 0.0]];
const TNAMES57: [&str; 2] = ["Tmpl", "One"];
const CNAMES57: [&str; 3] = ["CromFull", "CromH", "CromOff"];
const PNAMES57: [&str; 2] = ["L1", "PrF"];
/// The probe of the probe arm: `lifevoi_life55`'s PrF (RGRAPH55: PrK is null on SoftDT, PrF pays in D2).
const PROBE57: u8 = 1;
/// Independent n-16 cultures per data set (training lineages 16 r .. 16 r + 15) and the test lineages each one meets
/// (the same for all cultures: a crossed design).
const NB57: usize = 32;
const NT57: usize = 128;
/// Test lineages at n 2048 (one culture; the first 1024, as RGRAPH53's LifeVOIC1).
const NT57L: usize = 1024;
/// Lineages of the code twin against `lifevoi_life55`.
const NTWIN57: usize = 64;

fn arm57(t: usize, c: usize, p: usize) -> usize {
    (t * 3 + c) * 2 + p
}

fn arm_name57(a: usize) -> String {
    format!("{}_{}_{}", TNAMES57[a / 6], CNAMES57[(a / 2) % 3], PNAMES57[a % 2])
}

/// Cromwell on h only: the learned w is kept, so no single-kind switch is added.
fn cromwell_h(t: Trans) -> Trans {
    Trans { h: 0.9 * t.h + 0.1 * 0.5, w: t.w }
}

fn crom57(c: usize, t: Trans) -> Trans {
    match c {
        0 => cromwell(t),
        1 => cromwell_h(t),
        _ => t,
    }
}

/// The mass on worlds the generator never makes (no poisonous kind, both poisonous).
fn off_support(p: &[f64; 4]) -> f64 {
    p[0] + p[3]
}

/// P(kind k poisonous) under p.
fn p_tox(p: &[f64; 4], k: usize) -> f64 {
    (0..4).filter(|&x| bit(x, k) == 1).map(|x| p[x]).sum()
}

/// `parent_life_n` with the filter prior `prior` (the parent's agent does not read its filter: the life is the same).
fn parent_life_t(w: &World, label: &str, lv: usize, prior: [f64; 4]) -> (Life, Agent, Filter) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    let mut sim = GraphSim::new(w, &mut a);
    let mut p = [false; 2];
    let mut f = Filter { prior, ..Filter::default() };
    let mut u = noise_stream(lv, label);
    while step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
        let o = noisy(o, &mut u, LEVELS[lv]);
        f.read(ag, &o);
        let o = experience(&mut p, ag, &o);
        ag.act(&o)
    }).is_some() {}
    (sim.out, a, f)
}

/// `train_one55` with the parent filter's prior of template tm.
fn train_one57(k: usize, tl: &str, tm: usize) -> Tr55 {
    let (ps, lv) = (PS[2], LV40[0]);
    let (w1, _) = world_ps(tl, k, 1, ps);
    let (_, parent, pf) = parent_life_t(&w1, &format!("{tl}|{k}|g1"), lv, TEMPLATES57[tm]);
    let (w2, _) = world_ps(tl, k, 2, ps);
    let (_, cf) = filter_life_n(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]), Gate::Old, lv);
    let (dp, dc) = (pf.dossier(), cf.dossier());
    let nat = Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] };
    let (a, b) = (pf.dossier_soft(), cf.dossier_soft());
    Tr55 { nat, lk: cf.lik(), soft: [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]] }
}

#[derive(Default, Clone, Copy)]
struct Diag57 {
    /// The tick, source (1 experience, 2 report) and kind (1: the parent's suspected kind) of the life's first fact.
    first_t: u32,
    first_src: u32,
    first_kp: bool,
    /// After the first fact: the off-support mass and the change of P(poisonous) of the suspected and the other kind.
    off_first: f64,
    dp_kp: f64,
    dp_other: f64,
    /// The first poisonous harvest: its tick and the income up to it.
    bite_t: u32,
    income_bite: f64,
    probe_moves: u32,
    probe_insp: u32,
}

/// `lifevoi_life55` with the RGRAPH57 diagnostics (first fact, first bite). Decisions are `lifevoi_life55`'s.
fn lifevoi_life57(w: &World, label: &str, inherit: Option<Inherit>, f0: Filter, lv: usize, probe: u8, kp: usize, d: &mut Diag44, dg: &mut Diag57) -> (Life, Filter, f64) {
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    a.inherit = inherit;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = f0;
    let birth = f0.posterior();
    let mut u = noise_stream(lv, label);
    let mut us = stand::Uniforms::new(stand::seed_of(&format!("RGRAPH44|sampler|{label}")));
    let lvl = LEVELS[lv];
    let mut tox_seen = 0;
    loop {
        let r = step(&mut sim, &mut a, false, &mut |ag: &mut Agent, o: &Obs, _wt: &World| {
            let o = noisy(o, &mut u, lvl);
            let (e0, r0) = (f.exp, f.rep);
            let had = e0.iter().any(|e| e.is_some()) || r0.iter().any(|r| r[0] + r[1] > 0);
            f.read(ag, &o);
            f.apply_voi(ag, o.src.map(|s| s.0));
            let have = f.exp.iter().any(|e| e.is_some()) || f.rep.iter().any(|r| r[0] + r[1] > 0);
            if !had && have {
                let k = (0..2).find(|&k| f.exp[k] != e0[k]).map(|k| (k, 1)).or_else(|| (0..2).find(|&k| f.rep[k] != r0[k]).map(|k| (k, 2)));
                if let Some((k, src)) = k {
                    let post = f.posterior();
                    dg.first_t = o.t as u32;
                    dg.first_src = src;
                    dg.first_kp = k == kp;
                    dg.off_first = off_support(&post);
                    dg.dp_kp = p_tox(&post, kp) - p_tox(&birth, kp);
                    dg.dp_other = p_tox(&post, 1 - kp) - p_tox(&birth, 1 - kp);
                }
            }
            if probe > 0 && !have {
                let mut pre = clone_agent(ag);
                pre.observe(&o);
                let afford = |dist: usize| o.atp - dist as f64 * (BASE + MOVE) - (BASE + INSPECT) >= RESERVE55;
                let here = matches!(o.src, Some((kind, _)) if probe == 1 || kind == kp);
                let choice = if here {
                    if afford(0) { Some(Action::Inspect) } else { None }
                } else if probe == 2 {
                    let (dist, first) = pre.bfs(o.node, &pre.adj);
                    let tgt = (0..N)
                        .filter(|&v| v != o.node && dist[v] != usize::MAX && pre.srcs[v].as_ref().map_or(false, |k| k.kind == kp))
                        .min_by_key(|&v| (dist[v], v));
                    match tgt {
                        Some(v) if afford(dist[v]) => Some(Action::Move(first[v])),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(c) = choice {
                    apply_choice(&mut pre, &o, c);
                    *ag = pre;
                    if c == Action::Inspect {
                        dg.probe_insp += 1;
                    } else {
                        dg.probe_moves += 1;
                    }
                    return c;
                }
            }
            let unknown_ready = match o.src {
                Some((kind, true)) => f.exp[kind].is_none(),
                _ => false,
            };
            if !unknown_ready {
                return ag.act(&o);
            }
            let kind_here = o.src.unwrap().0;
            let snap = clone_agent(ag);
            let a_def = ag.act(&o);
            let mut pre = snap;
            pre.observe(&o);
            let mut cands = vec![a_def];
            for c in [Action::Inspect, Action::Harvest].into_iter().chain(o.neigh.iter().map(|&j| Action::Move(j))) {
                if !cands.contains(&c) {
                    cands.push(c);
                }
            }
            d.decisions += 1;
            let worlds: Vec<(World, (f64, f64))> = (0..K).map(|_| hidden_world(&pre, &f, o.t, &mut us, kind_here)).collect();
            let seeds: Vec<u64> = (0..K).map(|i| stand::seed_of(&format!("RGRAPH44|rollout|{label}|{}|{i}", o.t))).collect();
            let vals: Vec<(Agent, Vec<f64>)> = cands.iter().map(|&c| {
                let mut ag0 = clone_agent(&pre);
                apply_choice(&mut ag0, &o, c);
                let v: Vec<f64> = (0..K).map(|i| life_rollout(worlds[i].0.clone(), &ag0, &f, &o, c, worlds[i].1, seeds[i])).collect();
                (ag0, v)
            }).collect();
            let mut best: Option<(f64, usize)> = None;
            for ci in 1..cands.len() {
                let (m, ok) = guard(&vals[ci].1, &vals[0].1, 0..K);
                if ok && best.map_or(true, |b| m > b.0) {
                    best = Some((m, ci));
                }
            }
            if let Some((_, ci)) = best {
                *ag = clone_agent(&vals[ci].0);
                d.overrides += 1;
                d.ov_kind[kind44(cands[ci])] += 1;
                return cands[ci];
            }
            a_def
        });
        let Some(_) = r else { break };
        if sim.out.toxic_harvests > tox_seen {
            if tox_seen == 0 {
                dg.bite_t = sim.t as u32;
                dg.income_bite = sim.income;
            }
            tox_seen = sim.out.toxic_harvests;
        }
    }
    let income = sim.income;
    (sim.out, f, income)
}

#[derive(Clone, Default)]
struct Base57 {
    /// The parent filter under each template (the parent's life is one).
    pf: [Filter; 2],
    snap: Option<Inherit>,
    w2: Option<World>,
    switched: bool,
    hs: Life,
}

#[derive(Clone, Copy)]
struct Cfg57 {
    d: usize,
    /// 0: n 16 (culture r of NB57), 1: n 2048.
    s: usize,
    r: usize,
    arm: usize,
    t: Trans,
    /// The learned transition before Cromwell.
    t0: Trans,
    pool: [u32; 4],
}

/// Two-way bootstrap of the mean of x[b][k], cultures b and test lineages k resampled independently (crossed design).
fn boot2(x: &[Vec<f64>], label: &str) -> (f64, f64, f64) {
    let (nb, nk) = (x.len(), x[0].len());
    let mean = x.iter().map(|r| r.iter().sum::<f64>()).sum::<f64>() / (nb * nk) as f64;
    let mut u = stand::Uniforms::new(stand::seed_of(label));
    let mut ms: Vec<f64> = (0..BOOT)
        .map(|_| {
            let bs: Vec<usize> = (0..nb).map(|_| ((u.next() * nb as f64) as usize).min(nb - 1)).collect();
            let ks: Vec<usize> = (0..nk).map(|_| ((u.next() * nk as f64) as usize).min(nk - 1)).collect();
            let mut s = 0.0;
            for &b in &bs {
                for &k in &ks {
                    s += x[b][k];
                }
            }
            s / (nb * nk) as f64
        })
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (mean, ms[(0.025 * BOOT as f64) as usize], ms[(0.975 * BOOT as f64) as usize - 1])
}


// ---------------------------------------------------------------- RGRAPH59
/// What the culture hands the child (round 10, Q58): the grid argmax with full Cromwell (the line), the same without
/// Cromwell, the posterior mean of the transition, the generator's structure learned from the start, and the Bayesian
/// comparison of that structure with an unrestricted one.
/// Round 11 (Q64): a 2 x 2 of the parent's prior and the transition, all without Cromwell (cell A is ArgmaxOff):
/// TrS keeps the TEMPLATE parent and takes the switch-only argmax (w = (0, 0, 1)), ParS conditions the parent's prior on
/// the generator's support (TEMPLATE renormalised over one poisonous kind = (0, 1/2, 1/2, 0)) and keeps the argmax, and
/// ParTrS does both.
const VNAMES59: [&str; 8] = ["Argmax", "ArgmaxOff", "Mean", "One", "Bayes", "TrS", "ParS", "ParTrS"];
/// TEMPLATE conditioned on exactly one poisonous kind (its middle entries are equal).
const PAR_ONE59: [f64; 4] = [0.0, 0.5, 0.5, 0.0];
/// The tail group H: lineages whose TEMPLATE parent (the common baseline of every arm) has off-support mass above this.
const TAIL59: f64 = 0.5;
/// Lowest lives per culture for the worst-10% mean (ceil(0.1 * 128)).
const WORST59: usize = 13;
const CNAMES59: [&str; 2] = ["Nat", "Soft"];
/// Independent n-16 cultures per data set (training lineages 16 r .. 16 r + 15) and the test lineages each one meets.
const NB59: usize = 32;
const NT59: usize = 128;
/// RGRAPH57's Tmpl_CromFull_L1 survival at n 16 (out SHA57), D1 and D2: the Soft Argmax twin.
const SEALED59_57: [f64; 2] = [313.98779296875, 298.18798828125];

#[derive(Clone, Default)]
struct Tr59 {
    t55: Tr55,
    /// The parent's likelihood of its observations under each X (flat prior, maximum 1).
    l1: [f64; 4],
}

/// `train_one55` plus the parent's likelihood.
fn train_one59(k: usize, tl: &str) -> Tr59 {
    let (ps, lv) = (PS[2], LV40[0]);
    let (w1, _) = world_ps(tl, k, 1, ps);
    let (_, parent, pf) = parent_life_n(&w1, &format!("{tl}|{k}|g1"), lv);
    let (w2, _) = world_ps(tl, k, 2, ps);
    let (_, cf) = filter_life_n(&w2, Family::Seasons, &format!("{tl}|{k}|g2"), Some(parent.snapshot()), child_filter(&pf, COLD, [0; 4]), Gate::Old, lv);
    let (dp, dc) = (pf.dossier(), cf.dossier());
    let nat = Train { par: pf.posterior(), child_exp: cf.exp, dossier: [dp[0] + dc[0], dp[1] + dc[1], dp[2] + dc[2], dp[3] + dc[3]] };
    let (a, b) = (pf.dossier_soft(), cf.dossier_soft());
    Tr59 { t55: Tr55 { nat, lk: cf.lik(), soft: [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]] }, l1: pf.lik() }
}

/// tau[m] = P(child X = parent X xor m) under t, in `child_prior`'s order (m 1, 2, 3 = w_A, w_B, w_both).
fn tau59(t: Trans) -> [f64; 4] {
    [1.0 - t.h, t.h * t.w[0], t.h * t.w[1], t.h * t.w[2]]
}

/// `learn_lk`'s grid: the posterior mean of tau under a flat prior on the grid, returned as a transition, and the grid
/// maximum (point and log-likelihood; the argmax twin).
fn mean_lk59(data: &[([f64; 4], [f64; 4])]) -> (Trans, Trans, f64) {
    let (mut mx, mut s, mut acc) = (f64::NEG_INFINITY, 0.0, [0.0; 4]);
    let mut best = (f64::NEG_INFINITY, COLD);
    for hi in 1..100 {
        for a in 0..=20 {
            for b in 0..=(20 - a) {
                let t = Trans { h: hi as f64 / 100.0, w: [a as f64 / 20.0, b as f64 / 20.0, (20 - a - b) as f64 / 20.0] };
                let l = loglik_lk(data, t);
                if l > best.0 {
                    best = (l, t);
                }
                if l > mx {
                    let c = (mx - l).exp();
                    s *= c;
                    acc = acc.map(|v| v * c);
                    mx = l;
                }
                let wt = (l - mx).exp();
                s += wt;
                let tau = tau59(t);
                for j in 0..4 {
                    acc[j] += wt * tau[j];
                }
            }
        }
    }
    let e = acc.map(|v| v / s);
    let h = 1.0 - e[0];
    (Trans { h, w: [e[1] / h, e[2] / h, e[3] / h] }, best.1, best.0)
}

/// A structural model's grid posterior: ln of its marginal likelihood (flat prior over its grid), the posterior mean
/// of pi(x1) tau(x1 xor x2) as a matrix [x1][x2], and the posterior means of tau and pi.
#[derive(Clone, Copy, Default)]
struct Post59 {
    lz: f64,
    m: [[f64; 4]; 4],
    e_tau: [f64; 4],
    e_pi: [f64; 4],
    /// Posterior mass on pi with no off-support world (pi[0] = pi[3] = 0) and the effective number of grid nodes
    /// exp(entropy of the posterior over nodes) (round 11, Q63e).
    face: f64,
    neff: f64,
}

/// Lineage i: (parent likelihood L1, child likelihood L2); its likelihood under (pi, tau) is
/// sum_x1 pi(x1) L1(x1) sum_m tau[m] L2(x1 xor m).
fn post59(data: &[([f64; 4], [f64; 4])], pis: &[[f64; 4]], taus: &[[f64; 4]]) -> Post59 {
    let (mut mx, mut s) = (f64::NEG_INFINITY, 0.0);
    let (mut acc, mut et, mut ep) = ([[0.0; 4]; 4], [0.0; 4], [0.0; 4]);
    // fs: weight on the support face; ea: sum of wt * (l - mx), for the entropy ln s - ea / s.
    let (mut fs, mut ea) = (0.0, 0.0);
    let mut g = vec![[0.0; 4]; data.len()];
    for tau in taus {
        for (i, (_, l2)) in data.iter().enumerate() {
            for x in 0..4 {
                g[i][x] = (0..4).map(|m| tau[m] * l2[x ^ m]).sum();
            }
        }
        for pi in pis {
            let l: f64 = data.iter().enumerate().map(|(i, (l1, _))| {
                let z: f64 = (0..4).map(|x| pi[x] * l1[x] * g[i][x]).sum();
                z.max(1e-300).ln()
            }).sum();
            if l > mx {
                let c = (mx - l).exp();
                ea = if s > 0.0 { c * (ea + (mx - l) * s) } else { 0.0 };
                s *= c;
                fs *= c;
                acc = acc.map(|r| r.map(|v| v * c));
                et = et.map(|v| v * c);
                ep = ep.map(|v| v * c);
                mx = l;
            }
            let wt = (l - mx).exp();
            s += wt;
            ea += wt * (l - mx);
            if pi[0] == 0.0 && pi[3] == 0.0 {
                fs += wt;
            }
            for x1 in 0..4 {
                for x2 in 0..4 {
                    acc[x1][x2] += wt * pi[x1] * tau[x1 ^ x2];
                }
            }
            for j in 0..4 {
                et[j] += wt * tau[j];
                ep[j] += wt * pi[j];
            }
        }
    }
    let k = (pis.len() * taus.len()) as f64;
    Post59 {
        lz: mx + s.ln() - k.ln(),
        m: acc.map(|r| r.map(|v| v / s)),
        e_tau: et.map(|v| v / s),
        e_pi: ep.map(|v| v / s),
        face: fs / s,
        neff: (s.ln() - ea / s).exp(),
    }
}

/// The unrestricted model: pi on the 4-simplex with step 1/10 (286 points), tau on `learn_lk`'s grid.
fn grids_unr59() -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
    let mut pis = Vec::new();
    for a in 0..=10 {
        for b in 0..=(10 - a) {
            for c in 0..=(10 - a - b) {
                pis.push([a as f64 / 10.0, b as f64 / 10.0, c as f64 / 10.0, (10 - a - b - c) as f64 / 10.0]);
            }
        }
    }
    let mut taus = Vec::new();
    for hi in 1..100 {
        for a in 0..=20 {
            for b in 0..=(20 - a) {
                taus.push(tau59(Trans { h: hi as f64 / 100.0, w: [a as f64 / 20.0, b as f64 / 20.0, (20 - a - b) as f64 / 20.0] }));
            }
        }
    }
    (pis, taus)
}

/// The generator's structure: exactly one kind poisonous, pi = (0, p, 1 - p, 0) with p in 1/20 .. 19/20, and a switch
/// that swaps the kinds (tau = (1 - h, 0, 0, h), h in 0.01 .. 0.99).
fn grids_one59() -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
    let pis = (1..20).map(|j| [0.0, j as f64 / 20.0, 1.0 - j as f64 / 20.0, 0.0]).collect();
    let taus = (1..100).map(|hi| [1.0 - hi as f64 / 100.0, 0.0, 0.0, hi as f64 / 100.0]).collect();
    (pis, taus)
}

/// The child's prior: the test parent's likelihood through a mixture of structural posteriors, normalised; None if
/// every X gets zero (the model contradicts the parent's observations).
fn prior59(l1t: &[f64; 4], parts: &[(f64, &Post59)]) -> Option<[f64; 4]> {
    let mut q = [0.0; 4];
    for (wt, p) in parts {
        for x1 in 0..4 {
            for x2 in 0..4 {
                q[x2] += wt * l1t[x1] * p.m[x1][x2];
            }
        }
    }
    let z: f64 = q.iter().sum();
    if z > 0.0 && z.is_finite() { Some(q.map(|v| v / z)) } else { None }
}

#[derive(Clone, Default)]
struct Cult59 {
    /// The line's argmax and pool (Nat: `learn`; Soft: `learn_lk` and the soft pool).
    t: Trans,
    pool: [u32; 4],
    mean: Trans,
    /// The switch-only argmax (w = (0, 0, 1)) of `loglik_lk` on the same data, and its and the argmax's log-likelihood.
    ts: Trans,
    ll_ts: f64,
    ll_t: f64,
    one: Post59,
    unr: Post59,
    p_one: f64,
    /// Twins: the grid maximum of `mean_lk59` is the argmax; the joint likelihood with pi = TEMPLATE equals
    /// `loglik_lk` over the TEMPLATE posteriors plus the parents' normalisations.
    argmax_twin: bool,
    joint_twin: bool,
}


// ---------------------------------------------------------------- RGRAPH61

/// Structure discovery: a structure is (F, W). F (mask 1..15 over the worlds X0..X3) is the open face pi lives on: every
/// world in F has pi >= 1/20, every other world 0, step 1/20. W (mask 0..7 over w_A, w_B, w_both) is the open face of
/// the switch direction: W = 0 means no switch (tau = identity); otherwise h in 0.01 .. 0.99 and w on W's open face,
/// step 1/20. The generator's structure One is F = {X1, X2} (mask 6), W = {both} (mask 4); its grids equal
/// `grids_one59` node for node and in order.
const NF61: usize = 15;
const NW61: usize = 8;
const ONE_F61: usize = 6;
const ONE_W61: usize = 4;
/// Discovery verdict: the MAP structure is One in at least this many of the 32 cultures.
const DISC_MIN61: usize = 24;
/// RGRAPH59's survival means (out 23f5430b) [d][NatArgmax, NatOne, SoftArgmax, SoftOne]: the life twins.
const SEALED61_59: [[f64; 4]; 2] = [
    [275.022705078125, 318.0849609375, 313.98779296875, 318.73046875],
    [281.699462890625, 302.42333984375, 298.18798828125, 304.000244140625],
];
const VNAMES61: [&str; 4] = ["Argmax", "One", "DiscMAP", "DiscBMA"];

/// Compositions of `total` into `parts` positive integers, in lexicographic order of the first parts.
fn compositions61(total: usize, parts: usize) -> Vec<Vec<usize>> {
    if parts == 1 {
        return vec![vec![total]];
    }
    let mut out = Vec::new();
    for first in 1..=(total - (parts - 1)) {
        for mut rest in compositions61(total - first, parts - 1) {
            let mut v = vec![first];
            v.append(&mut rest);
            out.push(v);
        }
    }
    out
}

/// pi on the open face F (mask over 4 worlds), step 1/20.
fn pis61(f: usize) -> Vec<[f64; 4]> {
    let idx: Vec<usize> = (0..4).filter(|x| f >> x & 1 == 1).collect();
    compositions61(20, idx.len())
        .into_iter()
        .map(|c| {
            // The last world gets 1 - (the others), as `grids_one59` does, so that One's nodes are bit-identical.
            let mut p = [0.0; 4];
            let n = idx.len();
            for (j, &x) in idx.iter().enumerate().take(n - 1) {
                p[x] = c[j] as f64 / 20.0;
            }
            p[idx[n - 1]] = if n == 1 { 1.0 } else { 1.0 - (0..n - 1).map(|j| c[j] as f64 / 20.0).sum::<f64>() };
            p
        })
        .collect()
}

/// tau for the switch structure W (mask over w_A, w_B, w_both): identity if W = 0, else h outer, w on W's open face.
fn taus61(w: usize) -> Vec<[f64; 4]> {
    if w == 0 {
        return vec![[1.0, 0.0, 0.0, 0.0]];
    }
    let idx: Vec<usize> = (0..3).filter(|j| w >> j & 1 == 1).collect();
    let ws = compositions61(20, idx.len());
    let mut out = Vec::new();
    for hi in 1..100 {
        for c in &ws {
            let mut ww = [0.0; 3];
            for (j, &k) in idx.iter().enumerate() {
                ww[k] = c[j] as f64 / 20.0;
            }
            out.push(tau59(Trans { h: hi as f64 / 100.0, w: ww }));
        }
    }
    out
}

/// One culture's structure posterior: the 120 structural posteriors (index (f - 1) * NW61 + w), their posterior
/// weights under a uniform prior over structures, and the MAP structure.
#[derive(Clone, Default)]
struct Disc61 {
    posts: Vec<Post59>,
    wts: Vec<f64>,
    map: usize,
}

fn disc61(joint: &[([f64; 4], [f64; 4])], grids: &[(Vec<[f64; 4]>, Vec<[f64; 4]>)]) -> Disc61 {
    let posts: Vec<Post59> = grids.iter().map(|(p, t)| post59(joint, p, t)).collect();
    let mx = posts.iter().map(|p| p.lz).fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = posts.iter().map(|p| (p.lz - mx).exp()).collect();
    let z: f64 = e.iter().sum();
    let wts: Vec<f64> = e.iter().map(|v| v / z).collect();
    let map = (0..posts.len()).fold(0, |b, s| if posts[s].lz > posts[b].lz { s } else { b });
    Disc61 { posts, wts, map }
}

// ---------------------------------------------------------------- RGRAPH63

/// Test lineage sets: slot k of set s is lineage OFFS63[s] + k of the data set's test label. Set 0 is RGRAPH59/61's
/// lineages; set 1 is fresh (RGRAPH60 used 128 .. 255).
const OFFS63: [usize; 2] = [0, 256];
/// RGRAPH61's survival means on set 0 (out 82985e10), [d][NatArgmax, NatOne, NatDiscBMA, SoftArgmax, SoftOne,
/// SoftDiscBMA]: the life twins.
const SEALED63_61: [[f64; 6]; 2] = [
    [275.022705078125, 318.0849609375, 300.142822265625, 313.98779296875, 318.73046875, 317.6279296875],
    [281.699462890625, 302.42333984375, 291.26611328125, 298.18798828125, 304.000244140625, 303.1455078125],
];
/// RGRAPH62's population P(One) without the culture's own data at n 16 (out 617ac123), index (d * 2 + c) * 32 + r.
const SEALED63_LOO: [f64; 128] = [0.9126816963568484, 0.9139304872833006, 0.9029510756265079, 0.9097876647560346, 0.9679228944425047, 0.9476823711744804, 0.9078766662926929, 0.9151939852384084, 0.8966745787949068, 0.7009703741466268, 0.9139304872833006, 0.9679232683010811, 0.9151939852384084, 0.9022596271309816, 0.9187289631359308, 0.9126817110685305, 0.918667341937517, 0.9343764375203193, 0.7739079941323188, 0.9387105635809968, 0.890328927285322, 0.7858491054149203, 0.8813566666344483, 0.9245892607448697, 0.900166062592372, 0.9560009354813832, 0.7045152586560842, 0.931136490400047, 0.9002542545565477, 0.918667341937517, 0.7871400975207605, 0.9059162489086603, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9995985194632858, 0.9998820381604379, 0.9999046113790998, 0.9997393492217103, 0.9998113015041942, 0.9994505182886113, 0.9998881948247815, 0.9993745370932388, 0.999786499055833, 0.9998293202132372, 0.9998110805521822, 0.9999190749922898, 0.9998760700879096, 0.9998800934059626, 0.9997028030749798, 0.9997795427388311, 0.9998800934059626, 0.9999419439844228, 0.999900762753737, 0.9996355026224925, 0.9997833245320686, 0.9998403083973545, 0.9996702611755903, 0.9999611699464914, 0.9998973252877409, 0.9997703198446793, 0.9998309258924739, 0.9997968186404337, 0.9997929849958104, 0.9998916051856375, 0.9998732362330398, 0.9998487340953108, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
const VNAMES63: [&str; 4] = ["Argmax", "One", "DiscBMA", "PopBMA"];

/// Posterior weights from log scores, as RGRAPH62's `wts62` (and `disc61`) computes them.
fn wts63(lz: &[f64]) -> Vec<f64> {
    let mx = lz.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = lz.iter().map(|v| (v - mx).exp()).collect();
    let z: f64 = e.iter().sum();
    e.iter().map(|v| v / z).collect()
}


// ---------------------------------------------------------------- AG1E1

/// The imagined world's poison of hypothesis x, X3 on both kinds (the X3FIX1 fix; Agent-1 does not imagine worlds).
fn hyp_tox(x: usize, _kind_here: usize) -> [bool; 2] {
    [x & 1 == 1, x & 2 == 2]
}

/// A harvest outcome is a surprise when the agent's own prediction gave it less than this probability.
const SURPRISE_P: f64 = 0.25;
/// An inspection follows a surprise when it comes within this many ticks.
const CHAIN_WINDOW: usize = 50;
/// A receipt moves the belief enough when the inspected kind's P(toxic) changes by at least this.
const DP_MIN: f64 = 0.1;
/// Worlds per data set, the restore tick, bootstrap draws.
const NW_AG1: usize = 1024;
const T_RESTORE: usize = 150;

/// Counters of one life. E1 chain: a surprise, then the agent's own inspection within CHAIN_WINDOW, whose receipt
/// moves the inspected kind's P(toxic) by DP_MIN across the eat threshold, then the next decision at a source of that
/// kind follows the new belief (and the old one would have chosen otherwise).
#[derive(Clone, Copy, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Ag1Stats {
    harvests: u32,
    toxic: u32,
    inspects: u32,
    surprises: u32,
    chains: u32,
    contradictions: u32,
    nonfinite: u32,
    privileged: u32,
}

/// The monitor's own state between ticks (pending prediction, last surprise, pending inspection, watched kind).
#[derive(Clone, Copy, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Mon {
    pending: Option<f64>,
    last_surprise: Option<usize>,
    insp: Option<(usize, bool)>,
    watch: Option<(usize, f64, f64)>,
    st: Ag1Stats,
}

fn clone_sim(s: &GraphSim) -> GraphSim {
    GraphSim { w: s.w.clone(), atp: s.atp, node: s.node, carrying: s.carrying, income: s.income, spent: s.spent, t: s.t, out: s.out,
        inspected: s.inspected, harvested: s.harvested, dead: s.dead }
}

/// One tick of Agent-1: noisy observation, the outcome against its own prediction, the filter's update by the receipts
/// (identity when U is frozen), the own VOI gate, the action. Returns false when the life is over.
fn ag1_tick(sim: &mut GraphSim, a: &mut Agent, f: &mut Filter, u: &mut stand::Uniforms, m: &mut Mon, frozen: bool, lvl: (f64, f64)) -> bool {
    step(sim, a, false, &mut |ag: &mut Agent, o0: &Obs, _w: &World| {
        if o0.oracle.is_some() {
            m.st.privileged += 1;
        }
        let o = noisy(o0, u, lvl);
        if let (Some(got), Some(pr)) = (o.harvested, m.pending.take()) {
            let toxic = got < 0.0;
            m.st.toxic += u32::from(toxic);
            if (if toxic { pr } else { 1.0 - pr }) < SURPRISE_P {
                m.st.surprises += 1;
                m.last_surprise = Some(o.t);
            }
        }
        let before = f.p(&f.rep).0;
        let insp = if o.inspected.is_some() { m.insp.take() } else { None };
        if !frozen {
            f.read(ag, &o);
        }
        let (after, lz) = f.p(&f.rep);
        if lz == f64::NEG_INFINITY {
            m.st.contradictions += 1;
        }
        if let Some((k, after_surprise)) = insp {
            if after_surprise && (after[k] - before[k]).abs() >= DP_MIN && (before[k] < EAT) != (after[k] < EAT) {
                m.watch = Some((k, before[k], after[k]));
            }
        }
        f.apply_voi(ag, o.src.map(|s| s.0));
        if !ag.ptox.iter().all(|x| x.is_finite()) {
            m.st.nonfinite += 1;
        }
        let act = ag.act(&o);
        if let Some((kind, _)) = o.src {
            if let Some((kw, pb, pa)) = m.watch {
                if kw == kind {
                    if (act == Action::Harvest) == (pa < EAT) && (pb < EAT) != (pa < EAT) {
                        m.st.chains += 1;
                    }
                    m.watch = None;
                }
            }
            match act {
                Action::Harvest => {
                    m.st.harvests += 1;
                    m.pending = Some(ag.toxic[kind].map_or(ag.ptox[kind], |b| if b { 1.0 } else { 0.0 }));
                }
                Action::Inspect => {
                    m.st.inspects += 1;
                    m.insp = Some((kind, m.last_surprise.is_some_and(|ts| o.t - ts <= CHAIN_WINDOW)));
                }
                _ => {}
            }
        }
        act
    })
    .is_some()
}

/// The canonical end state of a life: outcome, filter, counters, the agent's beliefs and position.
fn ag1_digest(sim: &GraphSim, a: &Agent, f: &Filter, m: &Mon) -> String {
    let s = format!(
        "{} {} {} {:?} {:?} {:?} {:?} {:?} {} {} {} {} {} {} {} {} {:?} {:?} {:?} {}",
        sim.out.surv, sim.t, sim.atp.to_bits(), sim.out.trace, f.rep, f.exp, a.toxic, a.ptox.map(|x| x.to_bits()), m.st.harvests, m.st.toxic,
        m.st.inspects, m.st.surprises, m.st.chains, m.st.contradictions, m.st.nonfinite, m.st.privileged, a.lo, a.hi, sim.node, f.zero
    );
    stand::hex(&stand::sha256(s.as_bytes()))
}

/// One Agent-1 life: the world, a fresh filter (the line's TEMPLATE prior, SENSOR reliability priors), b05 noise.
/// With `restore`, the state is cloned at T_RESTORE and both copies run to the end; the result says whether they agree.
fn ag1_life(w: &World, label: &str, frozen: bool, restore: bool) -> (Life, f64, Ag1Stats, Option<bool>) {
    let lvl = LEVELS[LV40[0]];
    let mut a = nrgraph_agent(Family::Seasons, label);
    a.calibrated = true;
    let mut sim = GraphSim::new(w, &mut a);
    a.filter_owned = true;
    let mut f = Filter::default();
    let mut u = noise_stream(LV40[0], label);
    let mut m = Mon::default();
    let mut twin = None;
    loop {
        if restore && sim.t == T_RESTORE && twin.is_none() {
            let (mut s2, mut a2, mut f2, mut u2, mut m2) = (clone_sim(&sim), clone_agent(&a), f, clone_u(&u), m);
            while ag1_tick(&mut s2, &mut a2, &mut f2, &mut u2, &mut m2, frozen, lvl) {}
            twin = Some(ag1_digest(&s2, &a2, &f2, &m2));
        }
        if !ag1_tick(&mut sim, &mut a, &mut f, &mut u, &mut m, frozen, lvl) {
            break;
        }
    }
    let same = twin.map(|d| d == ag1_digest(&sim, &a, &f, &m));
    (sim.out, sim.atp, m.st, same)
}


// ---------------------------------------------------------------- AG1E2

/// The change hypothesis of the VOL agent: per tick the poisonous kinds swap (X -> X xor 3) with this hazard.
const H_VOL: f64 = 1.0 / 200.0;
/// A harvest outcome contradicts the belief with this slip probability (no outcome is absolutely certain).
const SLIP: f64 = 0.01;
/// The report noise the VOL agent assumes: the SENSOR prior means (false alarm, miss).
fn sensor_mean() -> (f64, f64) {
    (SENSOR.0 / (SENSOR.0 + SENSOR.1), SENSOR.0 / (SENSOR.0 + SENSOR.1))
}

/// The VOL agent's belief over X0..X3 (bit k: kind k poisonous): a hidden Markov filter with the swap hazard, the
/// harvest outcome with SLIP, and the inspection report with the assumed sensor noise. `frozen` keeps it at its start.
#[derive(Clone, Copy)]
struct Vol {
    b: [f64; 4],
    zero: u32,
}

impl Vol {
    fn p(&self) -> [f64; 2] {
        [self.b[1] + self.b[3], self.b[2] + self.b[3]]
    }
    fn predict(&mut self) {
        let b = self.b;
        for x in 0..4 {
            self.b[x] = (1.0 - H_VOL) * b[x] + H_VOL * b[x ^ 3];
        }
    }
    fn norm(&mut self, w: [f64; 4]) {
        let z: f64 = w.iter().sum();
        if z > 0.0 && z.is_finite() {
            self.b = w.map(|v| v / z);
        } else {
            self.zero += 1;
        }
    }
    fn harvest(&mut self, k: usize, toxic: bool) {
        let w = std::array::from_fn(|x| self.b[x] * if (bit(x, k) == 1) == toxic { 1.0 - SLIP } else { SLIP });
        self.norm(w);
    }
    fn report(&mut self, k: usize, said_toxic: bool) {
        let (fa, mi) = sensor_mean();
        let w = std::array::from_fn(|x| {
            let l = if bit(x, k) == 1 { if said_toxic { 1.0 - mi } else { mi } } else if said_toxic { fa } else { 1.0 - fa };
            self.b[x] * l
        });
        self.norm(w);
    }
    /// One-step value of a report on kind k, as `Filter::voi`: v(p) = max(YIELD - (YIELD + TOXIC) p, 0).
    fn voi(&self, k: usize) -> f64 {
        let (fa, mi) = sensor_mean();
        let p = self.p()[k];
        let q1 = p * (1.0 - mi) + (1.0 - p) * fa;
        let (mut s0, mut s1) = (*self, *self);
        s1.report(k, true);
        s0.report(k, false);
        let v = |x: f64| (YIELD - (YIELD + TOXIC) * x).max(0.0);
        (1.0 - q1) * v(s0.p()[k]) + q1 * v(s1.p()[k]) - v(p)
    }
}

/// Which belief the agent runs: the VOL filter (live or frozen) or the static RGRAPH31 filter (AG1-E1's agent).
#[derive(Clone, Copy, PartialEq)]
enum Mind2 {
    Vol,
    VolFrozen,
    Static,
}

#[derive(Clone, Copy)]
struct Bel {
    vol: Vol,
    st: Filter,
}

/// One tick of the AG1-E2 agent; the world's poison swaps at `tp` (before the tick's observation).
fn ag2_tick(sim: &mut GraphSim, a: &mut Agent, bel: &mut Bel, u: &mut stand::Uniforms, m: &mut Mon, mind: Mind2, tp: usize, lvl: (f64, f64), after: &mut [u32; 2]) -> bool {
    if sim.t + 1 == tp {
        sim.w.tox.swap(0, 1);
    }
    step(sim, a, false, &mut |ag: &mut Agent, o0: &Obs, _w: &World| {
        if o0.oracle.is_some() {
            m.st.privileged += 1;
        }
        let o = noisy(o0, u, lvl);
        if let (Some(got), Some(pr)) = (o.harvested, m.pending.take()) {
            let toxic = got < 0.0;
            m.st.toxic += u32::from(toxic);
            if o.t >= tp {
                after[0] += 1;
                after[1] += u32::from(toxic);
            }
            if (if toxic { pr } else { 1.0 - pr }) < SURPRISE_P {
                m.st.surprises += 1;
                m.last_surprise = Some(o.t);
            }
        }
        let insp = if o.inspected.is_some() { m.insp.take() } else { None };
        let before = if mind == Mind2::Static { bel.st.p(&bel.st.rep).0 } else { bel.vol.p() };
        match mind {
            Mind2::Static => bel.st.read(ag, &o),
            Mind2::Vol => {
                bel.vol.predict();
                if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
                    bel.vol.harvest(kind, got < 0.0);
                }
                if let (Some((_, tox)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
                    if let Some(k) = &ag.srcs[pn] {
                        bel.vol.report(k.kind, tox);
                    }
                }
            }
            Mind2::VolFrozen => {}
        }
        let after_p = if mind == Mind2::Static { bel.st.p(&bel.st.rep).0 } else { bel.vol.p() };
        if let Some((k, after_surprise)) = insp {
            if after_surprise && (after_p[k] - before[k]).abs() >= DP_MIN && (before[k] < EAT) != (after_p[k] < EAT) {
                m.watch = Some((k, before[k], after_p[k]));
            }
        }
        if mind == Mind2::Static {
            bel.st.apply_voi(ag, o.src.map(|s| s.0));
        } else {
            // The VOL agent owns the toxicity beliefs: no kind is ever known for sure; ptox drives eating; the gate is
            // its own VOI against ASK.
            ag.toxic = [None; 2];
            ag.ptox = bel.vol.p();
            ag.no_tox_inspect = o.src.map_or(true, |s| bel.vol.voi(s.0) <= ASK);
        }
        if !ag.ptox.iter().all(|x| x.is_finite()) {
            m.st.nonfinite += 1;
        }
        let act = ag.act(&o);
        if let Some((kind, _)) = o.src {
            if let Some((kw, pb, pa)) = m.watch {
                if kw == kind {
                    if (act == Action::Harvest) == (pa < EAT) && (pb < EAT) != (pa < EAT) {
                        m.st.chains += 1;
                    }
                    m.watch = None;
                }
            }
            match act {
                Action::Harvest => {
                    m.st.harvests += 1;
                    m.pending = Some(ag.toxic[kind].map_or(ag.ptox[kind], |b| if b { 1.0 } else { 0.0 }));
                }
                Action::Inspect => {
                    m.st.inspects += 1;
                    m.insp = Some((kind, m.last_surprise.is_some_and(|ts| o.t - ts <= CHAIN_WINDOW)));
                }
                _ => {}
            }
        }
        act
    })
    .is_some()
}

fn ag2_digest(sim: &GraphSim, a: &Agent, bel: &Bel, m: &Mon) -> String {
    let s = format!(
        "{} {} {} {:?} {:?} {:?} {:?} {:?} {:?} {} {} {} {} {} {} {} {:?} {:?} {}",
        sim.out.surv, sim.t, sim.atp.to_bits(), sim.out.trace, bel.st.rep, bel.st.exp, bel.vol.b.map(|x| x.to_bits()), a.toxic,
        a.ptox.map(|x| x.to_bits()), m.st.harvests, m.st.toxic, m.st.inspects, m.st.surprises, m.st.chains, bel.vol.zero, m.st.nonfinite,
        a.lo, a.hi, sim.node
    );
    stand::hex(&stand::sha256(s.as_bytes()))
}

/// Per life: (survival, end ATP, stats, restore result, harvests after the swap, toxic harvests after the swap).
type Out2 = (Life, f64, Ag1Stats, Option<bool>, u32, u32);

/// One AG1-E2 life: the parent lives in the world first (generation 1, as in training); the child starts in the same
/// world with the parent's posterior as its prior (its legacy; no culture) and the parent's map; the poison swaps at tp
/// (or never, tp = 0).
fn ag2_life(te: &str, k: usize, mind: Mind2, swap: bool) -> Out2 {
    let lvl = LEVELS[LV40[0]];
    let (w, _) = world_ps(te, k, 1, PS[2]);
    let (_, parent, pf) = parent_life_n(&w, &format!("{te}|{k}|g1"), LV40[0]);
    let label = format!("AG1E2|{te}|{k}");
    let tp = if swap {
        let mut uu = stand::Uniforms::new(stand::seed_of(&format!("AG1E2|swap|{te}|{k}")));
        100 + ((uu.next() * 201.0) as usize).min(200)
    } else {
        0
    };
    let mut a = nrgraph_agent(Family::Seasons, &label);
    a.calibrated = true;
    a.inherit = Some(parent.snapshot());
    let mut sim = GraphSim::new(&w, &mut a);
    a.filter_owned = true;
    let mut st = Filter::default();
    st.prior = pf.posterior();
    let mut bel = Bel { vol: Vol { b: pf.posterior(), zero: 0 }, st };
    let mut u = noise_stream(LV40[0], &label);
    let mut m = Mon::default();
    let mut after = [0u32; 2];
    let mut twin = None;
    loop {
        if sim.t == T_RESTORE && twin.is_none() {
            let (mut s2, mut a2, mut b2, mut u2, mut m2, mut af2) = (clone_sim(&sim), clone_agent(&a), bel, clone_u(&u), m, after);
            while ag2_tick(&mut s2, &mut a2, &mut b2, &mut u2, &mut m2, mind, tp, lvl, &mut af2) {}
            twin = Some(ag2_digest(&s2, &a2, &b2, &m2));
        }
        if !ag2_tick(&mut sim, &mut a, &mut bel, &mut u, &mut m, mind, tp, lvl, &mut after) {
            break;
        }
    }
    m.st.contradictions = bel.vol.zero + bel.st.zero;
    let same = twin.map(|d| d == ag2_digest(&sim, &a, &bel, &m));
    (sim.out, sim.atp, m.st, same, after[0], after[1])
}


// ---------------------------------------------------------------- AG1E3

/// AG1-E2's survival means (agent1/out/run1/AG1E2.json, sha a7b577e6...), [data][SWAP, STILL][Vol, Static]: the
/// AG1-E3 tick must reproduce them exactly.
const E2_SURV: [[[f64; 2]; 2]; 2] = [
    [[229.10546875, 303.712890625], [242.828125, 337.638671875]],
    [[226.900390625, 297.392578125], [239.21484375, 339.341796875]],
];
/// ABA: the poison swaps back this many ticks after the first swap.
const BACK: usize = 100;

#[derive(Clone, Copy, PartialEq)]
enum World3 {
    Still,
    Swap,
    Aba,
}

/// Static and Vol as in AG1-E2; Revise drops a falsified legacy prior for TEMPLATE; VolCat is Vol with the label
/// "known safe" from its own gate; Switch runs Static with Vol in the shadow and moves to VolCat on its own first
/// MODEL_CONTRADICTION.
#[derive(Clone, Copy, PartialEq)]
enum Mind3 {
    Static,
    Revise,
    Vol,
    VolCat,
    Switch,
}

#[derive(Clone, Copy)]
struct Bel3 {
    vol: Vol,
    st: Filter,
    /// Switch: the tick of its own first MODEL_CONTRADICTION, from which it runs VolCat on the shadow Vol.
    switched: Option<usize>,
    /// Revise: how many times the falsified legacy prior was dropped for TEMPLATE.
    revisions: u32,
}

impl Bel3 {
    fn on_vol(&self, mind: Mind3) -> bool {
        match mind {
            Mind3::Vol | Mind3::VolCat => true,
            Mind3::Switch => self.switched.is_some(),
            Mind3::Static | Mind3::Revise => false,
        }
    }
    fn p(&self, mind: Mind3) -> [f64; 2] {
        if self.on_vol(mind) { self.vol.p() } else { self.st.p(&self.st.rep).0 }
    }
    /// The VOL step of AG1-E2: the hazard, then the harvest outcome and the inspection report of this tick.
    fn vol_read(&mut self, ag: &Agent, o: &Obs) {
        self.vol.predict();
        if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
            self.vol.harvest(kind, got < 0.0);
        }
        if let (Some((_, tox)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
            if let Some(k) = &ag.srcs[pn] {
                self.vol.report(k.kind, tox);
            }
        }
    }
}

/// One tick of the AG1-E3 agent; the poison swaps at `tp` (SWAP, ABA) and back at tp + BACK (ABA), before the tick's
/// observation.
fn ag3_tick(sim: &mut GraphSim, a: &mut Agent, bel: &mut Bel3, u: &mut stand::Uniforms, m: &mut Mon, mind: Mind3, world: World3, tp: usize, lvl: (f64, f64), after: &mut [u32; 2]) -> bool {
    if world != World3::Still && (sim.t + 1 == tp || (world == World3::Aba && sim.t + 1 == tp + BACK)) {
        sim.w.tox.swap(0, 1);
    }
    step(sim, a, false, &mut |ag: &mut Agent, o0: &Obs, _w: &World| {
        if o0.oracle.is_some() {
            m.st.privileged += 1;
        }
        let o = noisy(o0, u, lvl);
        if let (Some(got), Some(pr)) = (o.harvested, m.pending.take()) {
            let toxic = got < 0.0;
            m.st.toxic += u32::from(toxic);
            if o.t >= tp {
                after[0] += 1;
                after[1] += u32::from(toxic);
            }
            if (if toxic { pr } else { 1.0 - pr }) < SURPRISE_P {
                m.st.surprises += 1;
                m.last_surprise = Some(o.t);
            }
        }
        let insp = if o.inspected.is_some() { m.insp.take() } else { None };
        let vol_before = bel.on_vol(mind);
        let before = bel.p(mind);
        match mind {
            Mind3::Static | Mind3::Revise => bel.st.read(ag, &o),
            Mind3::Vol | Mind3::VolCat => bel.vol_read(ag, &o),
            Mind3::Switch => {
                bel.vol_read(ag, &o);
                if bel.switched.is_none() {
                    bel.st.read(ag, &o);
                    if bel.st.p(&bel.st.rep).1 == f64::NEG_INFINITY {
                        bel.switched = Some(o.t);
                    }
                }
            }
        }
        // Revise: its own experience has falsified the legacy prior; drop it for the population's TEMPLATE (> 0 on
        // every X, so the contradiction cannot come back), keeping its experience and reports.
        if mind == Mind3::Revise && bel.st.p(&bel.st.rep).1 == f64::NEG_INFINITY {
            bel.st.prior = TEMPLATE;
            bel.revisions += 1;
        }
        let after_p = bel.p(mind);
        if let Some((k, after_surprise)) = insp {
            if vol_before == bel.on_vol(mind) && after_surprise && (after_p[k] - before[k]).abs() >= DP_MIN && (before[k] < EAT) != (after_p[k] < EAT) {
                m.watch = Some((k, before[k], after_p[k]));
            }
        }
        if bel.on_vol(mind) {
            // VolCat (and Switch after switching): a kind is known safe when the agent would eat it and its own gate
            // says a report is not worth the price; Vol never labels.
            ag.ptox = bel.vol.p();
            ag.toxic = if mind == Mind3::Vol {
                [None; 2]
            } else {
                std::array::from_fn(|k| if ag.ptox[k] < EAT && bel.vol.voi(k) <= ASK { Some(false) } else { None })
            };
            ag.no_tox_inspect = o.src.map_or(true, |s| bel.vol.voi(s.0) <= ASK);
        } else {
            bel.st.apply_voi(ag, o.src.map(|s| s.0));
        }
        if !ag.ptox.iter().all(|x| x.is_finite()) {
            m.st.nonfinite += 1;
        }
        let act = ag.act(&o);
        if let Some((kind, _)) = o.src {
            if let Some((kw, pb, pa)) = m.watch {
                if kw == kind {
                    if (act == Action::Harvest) == (pa < EAT) && (pb < EAT) != (pa < EAT) {
                        m.st.chains += 1;
                    }
                    m.watch = None;
                }
            }
            match act {
                Action::Harvest => {
                    m.st.harvests += 1;
                    // The prediction is the agent's own belief: for a Vol mind its probability, not its label.
                    m.pending = Some(if bel.on_vol(mind) { ag.ptox[kind] } else { ag.toxic[kind].map_or(ag.ptox[kind], |b| if b { 1.0 } else { 0.0 }) });
                }
                Action::Inspect => {
                    m.st.inspects += 1;
                    m.insp = Some((kind, m.last_surprise.is_some_and(|ts| o.t - ts <= CHAIN_WINDOW)));
                }
                _ => {}
            }
        }
        act
    })
    .is_some()
}

fn ag3_digest(sim: &GraphSim, a: &Agent, bel: &Bel3, m: &Mon) -> String {
    let s = format!(
        "{} {} {} {:?} {:?} {:?} {:?} {:?} {:?} {} {} {} {} {} {} {} {:?} {:?} {} {:?} {}",
        sim.out.surv, sim.t, sim.atp.to_bits(), sim.out.trace, bel.st.rep, bel.st.exp, bel.vol.b.map(|x| x.to_bits()), a.toxic,
        a.ptox.map(|x| x.to_bits()), m.st.harvests, m.st.toxic, m.st.inspects, m.st.surprises, m.st.chains, bel.vol.zero, m.st.nonfinite,
        a.lo, a.hi, sim.node, bel.switched, bel.revisions
    );
    stand::hex(&stand::sha256(s.as_bytes()))
}

/// The end state of the world and the simulation only (for Switch against Static).
fn sim_digest(sim: &GraphSim) -> String {
    let s = format!("{} {} {} {:?} {} {} {}", sim.out.surv, sim.t, sim.atp.to_bits(), sim.out.trace, sim.node, sim.out.harvests, sim.out.cultivations);
    stand::hex(&stand::sha256(s.as_bytes()))
}

#[derive(Clone, Default)]
struct Out3 {
    life: Life,
    atp: f64,
    st: Ag1Stats,
    same: Option<bool>,
    /// Harvests and toxic harvests from the first swap on.
    after: [u32; 2],
    tp: usize,
    switched: Option<usize>,
    revisions: u32,
    st_zero: u32,
    simd: String,
}

/// One AG1-E3 life: as `ag2_life` (the same labels, the same parent, the same tp) with the AG1-E3 minds and worlds.
fn ag3_life(te: &str, k: usize, mind: Mind3, world: World3) -> Out3 {
    let lvl = LEVELS[LV40[0]];
    let (w, _) = world_ps(te, k, 1, PS[2]);
    let (_, parent, pf) = parent_life_n(&w, &format!("{te}|{k}|g1"), LV40[0]);
    // AG1-E2's labels, so that its Vol and Static arms replicate (check e2_replica).
    let label = format!("AG1E2|{te}|{k}");
    let tp = if world == World3::Still {
        0
    } else {
        let mut uu = stand::Uniforms::new(stand::seed_of(&format!("AG1E2|swap|{te}|{k}")));
        100 + ((uu.next() * 201.0) as usize).min(200)
    };
    let mut a = nrgraph_agent(Family::Seasons, &label);
    a.calibrated = true;
    a.inherit = Some(parent.snapshot());
    let mut sim = GraphSim::new(&w, &mut a);
    a.filter_owned = true;
    let mut st = Filter::default();
    st.prior = pf.posterior();
    let mut bel = Bel3 { vol: Vol { b: pf.posterior(), zero: 0 }, st, switched: None, revisions: 0 };
    let mut u = noise_stream(LV40[0], &label);
    let mut m = Mon::default();
    let mut after = [0u32; 2];
    let mut twin = None;
    loop {
        if sim.t == T_RESTORE && twin.is_none() {
            let (mut s2, mut a2, mut b2, mut u2, mut m2, mut af2) = (clone_sim(&sim), clone_agent(&a), bel, clone_u(&u), m, after);
            while ag3_tick(&mut s2, &mut a2, &mut b2, &mut u2, &mut m2, mind, world, tp, lvl, &mut af2) {}
            twin = Some(ag3_digest(&s2, &a2, &b2, &m2));
        }
        if !ag3_tick(&mut sim, &mut a, &mut bel, &mut u, &mut m, mind, world, tp, lvl, &mut after) {
            break;
        }
    }
    m.st.contradictions = bel.vol.zero + bel.st.zero;
    let same = twin.map(|d| d == ag3_digest(&sim, &a, &bel, &m));
    Out3 { life: sim.out, atp: sim.atp, st: m.st, same, after, tp, switched: bel.switched, revisions: bel.revisions, st_zero: bel.st.zero, simd: sim_digest(&sim) }
}


// ---------------------------------------------------------------- AG1E4

/// AG1-E3's survival means (agent1/out/run1/AG1E3.json, sha 829a2b40...), [data][STILL, SWAP, ABA][Static, VolCat,
/// Switch]: the AG1-E4 tick must reproduce them exactly.
const E3_SURV: [[[f64; 3]; 3]; 2] = [
    [[337.638671875, 337.7119140625, 337.638671875], [303.712890625, 310.375, 303.2763671875], [278.58203125, 306.99609375, 300.1005859375]],
    [[339.341796875, 339.5029296875, 339.341796875], [297.392578125, 306.84765625, 298.08203125], [276.15234375, 303.7978515625, 295.298828125]],
];
/// SwitchEv moves to VolCat when its shadow change model has out-predicted its static model by this Bayes factor.
const BF_SWITCH: f64 = 20.0;

#[derive(Clone, Copy, PartialEq)]
enum Mind4 {
    Static,
    VolCat,
    Switch,
    SwitchEv,
}

impl Mind4 {
    /// The AG1-E3 mind this one runs as (SwitchEv runs as Switch except for when it switches).
    fn m3(self) -> Mind3 {
        match self {
            Mind4::Static => Mind3::Static,
            Mind4::VolCat => Mind3::VolCat,
            Mind4::Switch | Mind4::SwitchEv => Mind3::Switch,
        }
    }
}

#[derive(Clone, Copy)]
struct Bel4 {
    b: Bel3,
    /// SwitchEv: ln of the Bayes factor of the shadow Vol against the static filter on its own observations so far.
    llr: f64,
    nan: u32,
}

/// One tick of the AG1-E4 agent: `ag3_tick` with SwitchEv's evidence and switch.
fn ag4_tick(sim: &mut GraphSim, a: &mut Agent, bel: &mut Bel4, u: &mut stand::Uniforms, m: &mut Mon, mind: Mind4, world: World3, tp: usize, lvl: (f64, f64), after: &mut [u32; 2]) -> bool {
    let m3 = mind.m3();
    if world != World3::Still && (sim.t + 1 == tp || (world == World3::Aba && sim.t + 1 == tp + BACK)) {
        sim.w.tox.swap(0, 1);
    }
    step(sim, a, false, &mut |ag: &mut Agent, o0: &Obs, _w: &World| {
        if o0.oracle.is_some() {
            m.st.privileged += 1;
        }
        let o = noisy(o0, u, lvl);
        if let (Some(got), Some(pr)) = (o.harvested, m.pending.take()) {
            let toxic = got < 0.0;
            m.st.toxic += u32::from(toxic);
            if o.t >= tp {
                after[0] += 1;
                after[1] += u32::from(toxic);
            }
            if (if toxic { pr } else { 1.0 - pr }) < SURPRISE_P {
                m.st.surprises += 1;
                m.last_surprise = Some(o.t);
            }
        }
        let insp = if o.inspected.is_some() { m.insp.take() } else { None };
        // SwitchEv: before this tick's updates, each model's probability of what it now observes.
        if mind == Mind4::SwitchEv && bel.b.switched.is_none() {
            let mut vv = bel.b.vol;
            vv.predict();
            if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
                let toxic = got < 0.0;
                let ps = bel.b.st.p(&bel.b.st.rep).0[kind];
                let pv = vv.p()[kind] * (1.0 - SLIP) + (1.0 - vv.p()[kind]) * SLIP;
                let (qs, qv) = if toxic { (ps, pv) } else { (1.0 - ps, 1.0 - pv) };
                bel.llr += qv.ln() - qs.ln();
            }
            if let (Some((_, tox)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
                if let Some(k) = &ag.srcs[pn] {
                    let (_, lz) = bel.b.st.p(&bel.b.st.rep);
                    let mut r1 = bel.b.st.rep;
                    r1[k.kind][usize::from(tox)] += 1;
                    let (_, lz1) = bel.b.st.p(&r1);
                    let (fa, mi) = sensor_mean();
                    let p = vv.p()[k.kind];
                    let q1 = p * (1.0 - mi) + (1.0 - p) * fa;
                    bel.llr += (if tox { q1 } else { 1.0 - q1 }).ln() - (lz1 - lz);
                }
            }
            if bel.llr.is_nan() {
                bel.nan += 1;
            }
        }
        let vol_before = bel.b.on_vol(m3);
        let before = bel.b.p(m3);
        match m3 {
            Mind3::Static | Mind3::Revise => bel.b.st.read(ag, &o),
            Mind3::Vol | Mind3::VolCat => bel.b.vol_read(ag, &o),
            Mind3::Switch => {
                bel.b.vol_read(ag, &o);
                if bel.b.switched.is_none() {
                    bel.b.st.read(ag, &o);
                    let contradiction = bel.b.st.p(&bel.b.st.rep).1 == f64::NEG_INFINITY;
                    if contradiction || (mind == Mind4::SwitchEv && bel.llr >= BF_SWITCH.ln()) {
                        bel.b.switched = Some(o.t);
                    }
                }
            }
        }
        let after_p = bel.b.p(m3);
        if let Some((k, after_surprise)) = insp {
            if vol_before == bel.b.on_vol(m3) && after_surprise && (after_p[k] - before[k]).abs() >= DP_MIN && (before[k] < EAT) != (after_p[k] < EAT) {
                m.watch = Some((k, before[k], after_p[k]));
            }
        }
        if bel.b.on_vol(m3) {
            ag.ptox = bel.b.vol.p();
            ag.toxic = std::array::from_fn(|k| if ag.ptox[k] < EAT && bel.b.vol.voi(k) <= ASK { Some(false) } else { None });
            ag.no_tox_inspect = o.src.map_or(true, |s| bel.b.vol.voi(s.0) <= ASK);
        } else {
            bel.b.st.apply_voi(ag, o.src.map(|s| s.0));
        }
        if !ag.ptox.iter().all(|x| x.is_finite()) {
            m.st.nonfinite += 1;
        }
        let act = ag.act(&o);
        if let Some((kind, _)) = o.src {
            if let Some((kw, pb, pa)) = m.watch {
                if kw == kind {
                    if (act == Action::Harvest) == (pa < EAT) && (pb < EAT) != (pa < EAT) {
                        m.st.chains += 1;
                    }
                    m.watch = None;
                }
            }
            match act {
                Action::Harvest => {
                    m.st.harvests += 1;
                    m.pending = Some(if bel.b.on_vol(m3) { ag.ptox[kind] } else { ag.toxic[kind].map_or(ag.ptox[kind], |b| if b { 1.0 } else { 0.0 }) });
                }
                Action::Inspect => {
                    m.st.inspects += 1;
                    m.insp = Some((kind, m.last_surprise.is_some_and(|ts| o.t - ts <= CHAIN_WINDOW)));
                }
                _ => {}
            }
        }
        act
    })
    .is_some()
}

fn ag4_digest(sim: &GraphSim, a: &Agent, bel: &Bel4, m: &Mon) -> String {
    format!("{} {} {}", ag3_digest(sim, a, &bel.b, m), bel.llr.to_bits(), bel.nan)
}

/// One AG1-E4 life: as `ag3_life` with the AG1-E4 minds.
fn ag4_life(te: &str, k: usize, mind: Mind4, world: World3) -> Out3 {
    let lvl = LEVELS[LV40[0]];
    let (w, _) = world_ps(te, k, 1, PS[2]);
    let (_, parent, pf) = parent_life_n(&w, &format!("{te}|{k}|g1"), LV40[0]);
    let label = format!("AG1E2|{te}|{k}");
    let tp = if world == World3::Still {
        0
    } else {
        let mut uu = stand::Uniforms::new(stand::seed_of(&format!("AG1E2|swap|{te}|{k}")));
        100 + ((uu.next() * 201.0) as usize).min(200)
    };
    let mut a = nrgraph_agent(Family::Seasons, &label);
    a.calibrated = true;
    a.inherit = Some(parent.snapshot());
    let mut sim = GraphSim::new(&w, &mut a);
    a.filter_owned = true;
    let mut st = Filter::default();
    st.prior = pf.posterior();
    let mut bel = Bel4 { b: Bel3 { vol: Vol { b: pf.posterior(), zero: 0 }, st, switched: None, revisions: 0 }, llr: 0.0, nan: 0 };
    let mut u = noise_stream(LV40[0], &label);
    let mut m = Mon::default();
    let mut after = [0u32; 2];
    let mut twin = None;
    loop {
        if sim.t == T_RESTORE && twin.is_none() {
            let (mut s2, mut a2, mut b2, mut u2, mut m2, mut af2) = (clone_sim(&sim), clone_agent(&a), bel, clone_u(&u), m, after);
            while ag4_tick(&mut s2, &mut a2, &mut b2, &mut u2, &mut m2, mind, world, tp, lvl, &mut af2) {}
            twin = Some(ag4_digest(&s2, &a2, &b2, &m2));
        }
        if !ag4_tick(&mut sim, &mut a, &mut bel, &mut u, &mut m, mind, world, tp, lvl, &mut after) {
            break;
        }
    }
    m.st.contradictions = bel.b.vol.zero + bel.b.st.zero;
    let same = twin.map(|d| d == ag4_digest(&sim, &a, &bel, &m));
    // `revisions` carries the NaN count of ln BF here (no Revise mind in AG1-E4).
    Out3 { life: sim.out, atp: sim.atp, st: m.st, same, after, tp, switched: bel.b.switched, revisions: bel.nan, st_zero: bel.b.st.zero, simd: sim_digest(&sim) }
}


// ---------------------------------------------------------------- AG1E5

/// The hazards HMix weighs (the grid is the researchers'; the weights are the agent's).
const H_GRID: [f64; 4] = [0.0, 1.0 / 800.0, 1.0 / 200.0, 1.0 / 50.0];
/// AG1-E4's survival means, [data][STILL, SWAP, ABA][Static, VolCat, SwitchEv].
const E4_SURV3: [[[f64; 3]; 3]; 2] = [
    [[337.638671875, 337.7119140625, 337.638671875], [303.712890625, 310.375, 310.314453125], [278.58203125, 306.99609375, 306.9306640625]],
    [[339.341796875, 339.5029296875, 339.341796875], [297.392578125, 306.84765625, 307.0361328125], [276.15234375, 303.7978515625, 303.869140625]],
];

/// A joint belief over the poison X0..X3 and the hazard h on H_GRID (b[j][x]); within each h the steps are Vol's.
#[derive(Clone, Copy)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct HMix {
    b: [[f64; 4]; 4],
    zero: u32,
}

impl HMix {
    fn p(&self) -> [f64; 2] {
        let mut p = [0.0; 2];
        for r in &self.b {
            p[0] += r[1] + r[3];
            p[1] += r[2] + r[3];
        }
        p
    }
    fn ph(&self) -> [f64; 4] {
        std::array::from_fn(|j| self.b[j].iter().sum())
    }
    fn predict(&mut self) {
        for j in 0..4 {
            let b = self.b[j];
            for x in 0..4 {
                self.b[j][x] = (1.0 - H_GRID[j]) * b[x] + H_GRID[j] * b[x ^ 3];
            }
        }
    }
    fn norm(&mut self, w: [[f64; 4]; 4]) {
        let z: f64 = w.iter().flatten().sum();
        if z > 0.0 && z.is_finite() {
            self.b = w.map(|r| r.map(|v| v / z));
        } else {
            self.zero += 1;
        }
    }
    fn harvest(&mut self, k: usize, toxic: bool) {
        let w = std::array::from_fn(|j| std::array::from_fn(|x| self.b[j][x] * if (bit(x, k) == 1) == toxic { 1.0 - SLIP } else { SLIP }));
        self.norm(w);
    }
    fn report(&mut self, k: usize, said_toxic: bool) {
        let (fa, mi) = sensor_mean();
        let w = std::array::from_fn(|j| {
            std::array::from_fn(|x| {
                let l = if bit(x, k) == 1 { if said_toxic { 1.0 - mi } else { mi } } else if said_toxic { fa } else { 1.0 - fa };
                self.b[j][x] * l
            })
        });
        self.norm(w);
    }
    /// One-step value of a report on kind k, as `Vol::voi`.
    fn voi(&self, k: usize) -> f64 {
        let (fa, mi) = sensor_mean();
        let p = self.p()[k];
        let q1 = p * (1.0 - mi) + (1.0 - p) * fa;
        let (mut s0, mut s1) = (*self, *self);
        s1.report(k, true);
        s0.report(k, false);
        let v = |x: f64| (YIELD - (YIELD + TOXIC) * x).max(0.0);
        (1.0 - q1) * v(s0.p()[k]) + q1 * v(s1.p()[k]) - v(p)
    }
}

/// One tick of the HMix agent: AG1-E3's VolCat tick with HMix in place of Vol.
fn hm_tick(sim: &mut GraphSim, a: &mut Agent, hm: &mut HMix, u: &mut stand::Uniforms, m: &mut Mon, world: World3, tp: usize, lvl: (f64, f64), after: &mut [u32; 2]) -> bool {
    if world != World3::Still && (sim.t + 1 == tp || (world == World3::Aba && sim.t + 1 == tp + BACK)) {
        sim.w.tox.swap(0, 1);
    }
    step(sim, a, false, &mut |ag: &mut Agent, o0: &Obs, _w: &World| {
        if o0.oracle.is_some() {
            m.st.privileged += 1;
        }
        let o = noisy(o0, u, lvl);
        if let (Some(got), Some(pr)) = (o.harvested, m.pending.take()) {
            let toxic = got < 0.0;
            m.st.toxic += u32::from(toxic);
            if o.t >= tp {
                after[0] += 1;
                after[1] += u32::from(toxic);
            }
            if (if toxic { pr } else { 1.0 - pr }) < SURPRISE_P {
                m.st.surprises += 1;
                m.last_surprise = Some(o.t);
            }
        }
        let insp = if o.inspected.is_some() { m.insp.take() } else { None };
        let before = hm.p();
        hm.predict();
        if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
            hm.harvest(kind, got < 0.0);
        }
        if let (Some((_, tox)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
            if let Some(k) = &ag.srcs[pn] {
                hm.report(k.kind, tox);
            }
        }
        let after_p = hm.p();
        if let Some((k, after_surprise)) = insp {
            if after_surprise && (after_p[k] - before[k]).abs() >= DP_MIN && (before[k] < EAT) != (after_p[k] < EAT) {
                m.watch = Some((k, before[k], after_p[k]));
            }
        }
        ag.ptox = hm.p();
        ag.toxic = std::array::from_fn(|k| if ag.ptox[k] < EAT && hm.voi(k) <= ASK { Some(false) } else { None });
        ag.no_tox_inspect = o.src.map_or(true, |s| hm.voi(s.0) <= ASK);
        if !ag.ptox.iter().all(|x| x.is_finite()) {
            m.st.nonfinite += 1;
        }
        let act = ag.act(&o);
        if let Some((kind, _)) = o.src {
            if let Some((kw, pb, pa)) = m.watch {
                if kw == kind {
                    if (act == Action::Harvest) == (pa < EAT) && (pb < EAT) != (pa < EAT) {
                        m.st.chains += 1;
                    }
                    m.watch = None;
                }
            }
            match act {
                Action::Harvest => {
                    m.st.harvests += 1;
                    m.pending = Some(ag.ptox[kind]);
                }
                Action::Inspect => {
                    m.st.inspects += 1;
                    m.insp = Some((kind, m.last_surprise.is_some_and(|ts| o.t - ts <= CHAIN_WINDOW)));
                }
                _ => {}
            }
        }
        act
    })
    .is_some()
}

fn hm_digest(sim: &GraphSim, a: &Agent, hm: &HMix, m: &Mon) -> String {
    let s = format!(
        "{} {} {} {:?} {:?} {:?} {:?} {} {} {} {} {} {} {} {:?} {:?} {}",
        sim.out.surv, sim.t, sim.atp.to_bits(), sim.out.trace, hm.b.map(|r| r.map(|x| x.to_bits())), a.toxic, a.ptox.map(|x| x.to_bits()),
        m.st.harvests, m.st.toxic, m.st.inspects, m.st.surprises, m.st.chains, hm.zero, m.st.nonfinite, a.lo, a.hi, sim.node
    );
    stand::hex(&stand::sha256(s.as_bytes()))
}

#[derive(Clone, Default)]
struct Out5 {
    o: Out3,
    ph: [f64; 4],
}

/// One HMix life: as `ag4_life` (the same labels, parent, tp) with the joint belief; h starts uniform on the grid.
fn hm_life(te: &str, k: usize, world: World3) -> Out5 {
    let lvl = LEVELS[LV40[0]];
    let (w, _) = world_ps(te, k, 1, PS[2]);
    let (_, parent, pf) = parent_life_n(&w, &format!("{te}|{k}|g1"), LV40[0]);
    let label = format!("AG1E2|{te}|{k}");
    let tp = if world == World3::Still {
        0
    } else {
        let mut uu = stand::Uniforms::new(stand::seed_of(&format!("AG1E2|swap|{te}|{k}")));
        100 + ((uu.next() * 201.0) as usize).min(200)
    };
    let mut a = nrgraph_agent(Family::Seasons, &label);
    a.calibrated = true;
    a.inherit = Some(parent.snapshot());
    let mut sim = GraphSim::new(&w, &mut a);
    a.filter_owned = true;
    let px = pf.posterior();
    let mut hm = HMix { b: [px.map(|v| v / 4.0); 4], zero: 0 };
    let mut u = noise_stream(LV40[0], &label);
    let mut m = Mon::default();
    let mut after = [0u32; 2];
    let mut twin = None;
    loop {
        if sim.t == T_RESTORE && twin.is_none() {
            let (mut s2, mut a2, mut h2, mut u2, mut m2, mut af2) = (clone_sim(&sim), clone_agent(&a), hm, clone_u(&u), m, after);
            while hm_tick(&mut s2, &mut a2, &mut h2, &mut u2, &mut m2, world, tp, lvl, &mut af2) {}
            twin = Some(hm_digest(&s2, &a2, &h2, &m2));
        }
        if !hm_tick(&mut sim, &mut a, &mut hm, &mut u, &mut m, world, tp, lvl, &mut after) {
            break;
        }
    }
    m.st.contradictions = hm.zero;
    let same = twin.map(|d| d == hm_digest(&sim, &a, &hm, &m));
    Out5 { o: Out3 { life: sim.out, atp: sim.atp, st: m.st, same, after, tp, switched: None, revisions: 0, st_zero: 0, simd: String::new() }, ph: hm.ph() }
}

