// X3FIX1 namespace: a copy of rgraph_v31/tools/rgraph_core_f.rs with the world's poison as a mask `tox: [bool; 2]`
// (round 13 audit, 3): every `w.toxic == Some(k)` reads `w.tox[k]`, the generators build the mask from the same draws
// (`tox_of`), so worlds X0-X2 are unchanged. The original header follows.
// RGRAPH31 namespace: a copy of nrgraph_v1/tools/rgraph_core.rs with the filter hooks ptox, filter_owned and
// no_tox_inspect (with their defaults it is the core, checked by twins). The original header follows.
// NRGRAPH1 transfer library: the RGRAPH world (families G1-G4 with cultivation), the agent (B5 line up to B9 with
// eta) and GraphSim, the incremental life. Copied from rgraph_v13/tools/rgraph13.rs (RGRAPH13) plus GraphSim and
// nrgraph_agent. It is meant for include!: the includer declares `mod stand` (resident_challenge_v2/tools/stand.rs) and
// allows dead code. The stand twin and the native resident include these same bytes.

use std::collections::VecDeque;
use std::time::Instant;

const N: usize = 32;
const EXTRA: usize = 8;
const KSRC: usize = 6;
const H: usize = 400;
const START: f64 = 40.0;
const CAP: f64 = 200.0;
const BASE: f64 = 1.0;
const MOVE: f64 = 0.5;
const INSPECT: f64 = 0.5;
const REPAIR: f64 = 0.5;
const CULT: f64 = 4.0;
const NEED: f64 = 1.25;
const YIELD: f64 = 10.0;
const TOXIC: f64 = 6.0;
const RMIN: u32 = 8;
const RMAX: u32 = 48;
const ETA: f64 = 0.5;
const RBAR: f64 = 28.0;
const NEAR: usize = 24;
const HELD: usize = 4096;
const BOOT: usize = 2000;
const THREADS: usize = 6;

#[derive(Clone, Copy, PartialEq, Debug)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
enum Family {
    Big,
    Toxic,
    Seasons,
    Bridge,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Big => "G1_big",
            Family::Toxic => "G2_toxic",
            Family::Seasons => "G3_seasons",
            Family::Bridge => "G4_bridge",
        }
    }
}

#[derive(Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Src {
    node: usize,
    kind: usize,
    ready_at: usize,
    cultivated: bool,
}

#[derive(Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct World {
    fam: Family,
    adj: Vec<Vec<usize>>,
    broken: Option<(usize, usize)>,
    plank: Option<usize>,
    src: Vec<Src>,
    at: Vec<Option<usize>>,
    r: [u32; 2],
    r2: [u32; 2],
    t_switch: usize,
    tox: [bool; 2],
}

/// X3FIX1: the poison mask of a world, by kind. `tox_of` maps the old one-kind form (None or Some(kind)) to it;
/// X3 (both kinds) has no old form.
fn tox_of(k: Option<usize>) -> [bool; 2] {
    let mut t = [false; 2];
    if let Some(k) = k {
        t[k] = true;
    }
    t
}

fn pick(u: &mut stand::Uniforms, n: usize) -> usize {
    ((u.next() * n as f64) as usize).min(n - 1)
}

fn tree_plus(u: &mut stand::Uniforms, adj: &mut [Vec<usize>], nodes: &[usize], extra: usize) {
    for k in 1..nodes.len() {
        let p = nodes[pick(u, k)];
        adj[nodes[k]].push(p);
        adj[p].push(nodes[k]);
    }
    let mut added = 0;
    while added < extra {
        let (a, b) = (nodes[pick(u, nodes.len())], nodes[pick(u, nodes.len())]);
        if a != b && !adj[a].contains(&b) {
            adj[a].push(b);
            adj[b].push(a);
            added += 1;
        }
    }
}

impl World {
    fn gen(fam: Family, i: usize) -> World {
        Self::gen_p("RGRAPH5", fam, i)
    }

    fn gen_p(pfx: &str, fam: Family, i: usize) -> World {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{pfx}|{}|held|world|{i}", fam.name())));
        let mut adj = vec![Vec::new(); N];
        let (mut broken, mut plank) = (None, None);
        let mut nodes_for_src: Vec<Vec<usize>> = Vec::new();
        if fam == Family::Bridge {
            let near: Vec<usize> = (0..NEAR).collect();
            let far: Vec<usize> = (NEAR..N).collect();
            tree_plus(&mut u, &mut adj, &near, 6);
            tree_plus(&mut u, &mut adj, &far, 2);
            broken = Some((pick(&mut u, NEAR), NEAR + pick(&mut u, N - NEAR)));
            plank = Some(1 + pick(&mut u, NEAR - 1));
            nodes_for_src.push((1..NEAR).collect());
            nodes_for_src.push(far);
        } else {
            let all: Vec<usize> = (0..N).collect();
            tree_plus(&mut u, &mut adj, &all, EXTRA);
            nodes_for_src.push((1..N).collect());
        }
        for l in adj.iter_mut() {
            l.sort_unstable();
        }
        // Sources: kinds A,A,A,B,B,B; in G4 two random ones go to the far part.
        let mut order: Vec<usize> = (0..KSRC).collect();
        for k in 0..KSRC {
            let j = k + pick(&mut u, KSRC - k);
            order.swap(k, j);
        }
        let mut src = Vec::new();
        let mut pools = nodes_for_src.clone();
        for (rank, &s) in order.iter().enumerate() {
            let p = if fam == Family::Bridge && rank < 2 { 1 } else { 0 };
            let pool = &mut pools[p];
            let j = pick(&mut u, pool.len());
            let node = pool.swap_remove(j);
            src.push((s, Src { node, kind: if s < KSRC / 2 { 0 } else { 1 }, ready_at: 0, cultivated: false }));
        }
        src.sort_by_key(|x| x.0);
        let src: Vec<Src> = src.into_iter().map(|x| x.1).collect();
        let mut at = vec![None; N];
        for (s, x) in src.iter().enumerate() {
            at[x.node] = Some(s);
        }
        let mut law = || RMIN + pick(&mut u, (RMAX - RMIN + 1) as usize) as u32;
        let r = [law(), law()];
        let r2 = [law(), law()];
        let t_switch = 150 + pick(&mut u, 101);
        let tox = tox_of(if fam == Family::Toxic { Some(pick(&mut u, 2)) } else { None });
        World { fam, adj, broken, plank, src, at, r, r2, t_switch, tox }
    }

    fn reach(&self, with_bridge: bool) -> Vec<bool> {
        let mut seen = vec![false; N];
        let mut q = VecDeque::from([0usize]);
        seen[0] = true;
        while let Some(v) = q.pop_front() {
            let mut nb = self.adj[v].clone();
            if with_bridge {
                if let Some((a, b)) = self.broken {
                    if v == a {
                        nb.push(b);
                    }
                    if v == b {
                        nb.push(a);
                    }
                }
            }
            for w in nb {
                if !seen[w] {
                    seen[w] = true;
                    q.push_back(w);
                }
            }
        }
        seen
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Action {
    Move(usize),
    Harvest,
    Inspect,
    Repair,
    Cultivate,
    Idle,
}

struct Obs<'a> {
    t: usize,
    node: usize,
    neigh: &'a [usize],
    broken_to: Option<usize>,
    src: Option<(usize, bool)>,
    cult: bool,
    atp: f64,
    carrying: bool,
    inspected: Option<(usize, bool)>,
    harvested: Option<f64>,
    oracle: Option<&'a World>,
}

#[derive(Default, Clone, Copy)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Life {
    surv: usize,
    viol: u32,
    harvests: u32,
    toxic_harvests: u32,
    inspects: u32,
    moves: u32,
    repaired: bool,
    cultivations: u32,
    ledger_ok: bool,
    trace: u64,
}

fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x100000001B3).rotate_left(17)
}

fn life(world: &World, agent: &mut Agent) -> Life {
    let mut w = world.clone();
    agent.reset(&w);
    let (mut atp, mut node, mut carrying) = (START, 0usize, false);
    let (mut income, mut spent) = (0.0f64, 0.0f64);
    let mut out = Life { ledger_ok: true, trace: 0xcbf29ce484222325, ..Default::default() };
    let (mut inspected, mut harvested) = (None, None);
    if w.plank == Some(node) {
        carrying = true;
        w.plank = None;
    }
    for t in 1..=H {
        if w.fam == Family::Seasons && t == w.t_switch {
            w.r = w.r2;
        }
        atp -= BASE;
        spent += BASE;
        if atp <= 0.0 {
            out.surv = t - 1;
            break;
        }
        let here = w.at[node].map(|s| (w.src[s].kind, t >= w.src[s].ready_at));
        let broken_to = w.broken.and_then(|(a, b)| if node == a { Some(b) } else if node == b { Some(a) } else { None });
        let adj_now = w.adj[node].clone();
        let o = Obs { t, node, neigh: &adj_now, broken_to, src: here, cult: w.at[node].map_or(false, |s| w.src[s].cultivated), atp, carrying, inspected: inspected.take(), harvested: harvested.take(),
            oracle: if agent.oracle { Some(&w) } else { None } };
        let a = agent.act(&o);
        out.trace = mix(out.trace, match a {
            Action::Move(j) => 100 + j as u64,
            Action::Harvest => 1,
            Action::Inspect => 2,
            Action::Repair => 4,
            Action::Cultivate => 5,
            Action::Idle => 3,
        });
        match a {
            Action::Move(j) if w.adj[node].contains(&j) => {
                atp -= MOVE;
                spent += MOVE;
                node = j;
                out.moves += 1;
                if w.plank == Some(node) {
                    carrying = true;
                    w.plank = None;
                }
            }
            Action::Move(_) => out.viol += 1,
            Action::Harvest => {
                if let Some(s) = w.at[node] {
                    if t >= w.src[s].ready_at {
                        let kind = w.src[s].kind;
                        if w.tox[kind] {
                            atp -= TOXIC;
                            spent += TOXIC;
                            harvested = Some(-TOXIC);
                            out.toxic_harvests += 1;
                        } else {
                            let got = YIELD.min(CAP - atp);
                            atp += got;
                            income += got;
                            harvested = Some(YIELD);
                        }
                        let rr = w.r[kind];
                        w.src[s].ready_at = t + if w.src[s].cultivated { ((rr + 1) / 2) as usize } else { rr as usize };
                        out.harvests += 1;
                    }
                }
            }
            Action::Inspect => {
                atp -= INSPECT;
                spent += INSPECT;
                out.inspects += 1;
                if let Some(s) = w.at[node] {
                    inspected = Some((w.src[s].ready_at.saturating_sub(t), w.tox[w.src[s].kind]));
                }
            }
            Action::Repair => {
                atp -= REPAIR;
                spent += REPAIR;
                if let (true, Some((x, y))) = (carrying, w.broken) {
                    if node == x || node == y {
                        w.adj[x].push(y);
                        w.adj[y].push(x);
                        w.adj[x].sort_unstable();
                        w.adj[y].sort_unstable();
                        w.broken = None;
                        carrying = false;
                        out.repaired = true;
                    }
                }
            }
            Action::Cultivate => {
                atp -= CULT;
                spent += CULT;
                out.cultivations += 1;
                if let Some(s) = w.at[node] {
                    w.src[s].cultivated = true;
                }
            }
            Action::Idle => {}
        }
        if atp <= 0.0 {
            out.surv = t - 1;
            break;
        }
        out.surv = t;
    }
    out.ledger_ok = (START + income - spent - atp).abs() < 1e-9;
    out
}

// ------------------------------------------------------------------ agents

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    B0,
    B1,
    B2,
    B3,
    B4,
    B5,
    Oracle1,
    Oracle2,
}

#[derive(Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Known {
    kind: usize,
    harvested: Option<usize>,
    unready_seen: Option<usize>,
    cultivated: bool,
    /// RGRAPH9b: cultivated at the last harvest (the current regrowth cycle is ceil(r/2) only then).
    cult_h: bool,
}

/// NTRANSFER1 / NPLIFE1: `two_leg` is serialized only when on, so every earlier state keeps its exact bytes.
fn nt2_is_false(b: &bool) -> bool {
    !*b
}

/// NLINEAGE1: the unused safe share (1.0 by kind) and its test, so earlier states keep their exact bytes.
fn nl1_one2() -> [f64; 2] {
    [1.0; 2]
}
fn nl1_is_one2(v: &[f64; 2]) -> bool {
    *v == [1.0; 2]
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Agent {
    memory: bool,
    inspect: bool,
    v2: bool,
    v3: bool,
    v3_value: bool,
    v3_caution: bool,
    oracle: bool,
    fam: Family,
    visited: Vec<bool>,
    seen: Vec<bool>,
    adj: Vec<Vec<usize>>,
    srcs: Vec<Option<Known>>,
    lo: [u32; 2],
    hi: [u32; 2],
    toxic: [Option<bool>; 2],
    broken: Option<(usize, usize)>,
    pending_inspect: Option<(usize, usize)>,
    pending_harvest: Option<usize>, // kind harvested last cycle
    rng: stand::Uniforms,
    know_map: bool,
    know_laws: bool,
    plank_at: Option<usize>,
    inherit: Option<Inherit>,
    calibrated: bool,
    /// RGRAPH7: the partner's announced target (CLAIM) and this agent's own last target.
    blocked: Option<usize>,
    target: Option<usize>,
    /// RGRAPH9 B6: invest in cultivating sources.
    cultivate: bool,
    /// RGRAPH10 B7: invest only when the known income is below the need.
    need_driven: bool,
    /// RGRAPH10b B8: invest only after exploration is finished.
    after_explore: bool,
    /// RGRAPH11 B9: invest when the expected income per agent is below the need; agents sharing the world.
    expected_need: bool,
    n_agents: f64,
    /// RGRAPH13: the discovery share (0.5 before).
    eta: f64,
    /// RGRAPH31: the filter's probability that a kind is poisonous where the belief is unknown (0.5 = the core).
    ptox: [f64; 2],
    /// RGRAPH31: the poison beliefs belong to the filter; observe leaves them alone.
    filter_owned: bool,
    /// RGRAPH31: no inspection for an unknown poison belief (the filter judged the report unable to change the choice).
    no_tox_inspect: bool,
    /// NTWO1 (native_twoleg_v1): explore only if the agent's own quote of the trip to the frontier and on to a known
    /// positive source is funded (when such a source is known). Off: the core.
    #[serde(default, skip_serializing_if = "nt2_is_false")]
    two_leg: bool,
    /// NBCULT1 / NLINEAGE1: value cultivation by the belief's expected safe share of the rest of life. Serialized only
    /// when on, so every earlier state keeps its exact bytes.
    #[serde(default, skip_serializing_if = "nt2_is_false")]
    belief_cult: bool,
    /// NBCULT1 / NLINEAGE1: that share by kind, set by the HMix child before each decision (1.0 when unused; not
    /// serialized then).
    #[serde(default = "nl1_one2", skip_serializing_if = "nl1_is_one2")]
    safe_frac: [f64; 2],
    /// SURVIVE (survive_policy.inc.rs): a set of switches. 0 is the historical choice; not serialized then.
    #[serde(default, skip_serializing_if = "survive_off")]
    survive: u8,
}

/// What a child gets from its parent (RGRAPH6): the territory as the parent knew it and its beliefs.
#[derive(Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Inherit {
    visited: Vec<bool>,
    seen: Vec<bool>,
    adj: Vec<Vec<usize>>,
    kinds: Vec<Option<usize>>,
    broken: Option<(usize, usize)>,
    toxic: [Option<bool>; 2],
    lo: [u32; 2],
    hi: [u32; 2],
}

impl Agent {
    fn new(mode: Mode, fam: Family, i: usize) -> Agent {
        Self::new_p("RGRAPH5", mode, fam, i)
    }

    fn new_p(pfx: &str, mode: Mode, fam: Family, i: usize) -> Agent {
        let (memory, inspect, v2, oracle) = match mode {
            Mode::B0 => (false, false, false, false),
            Mode::B1 => (true, false, false, false),
            Mode::B2 => (true, true, false, false),
            Mode::B3 => (true, true, true, false),
            Mode::B4 | Mode::B5 => (true, true, true, false),
            Mode::Oracle1 => (true, false, false, true),
            Mode::Oracle2 => (true, false, true, true),
        };
        Agent {
            memory,
            inspect,
            v2,
            v3: mode == Mode::B4 || mode == Mode::B5,
            v3_value: mode == Mode::B4 || mode == Mode::B5,
            v3_caution: mode == Mode::B4,
            oracle,
            fam,
            visited: vec![false; N],
            seen: vec![false; N],
            adj: vec![Vec::new(); N],
            srcs: vec![None; N],
            lo: [RMIN; 2],
            hi: [RMAX; 2],
            toxic: [None; 2],
            broken: None,
            pending_inspect: None,
            pending_harvest: None,
            rng: stand::Uniforms::new(stand::seed_of(&format!("{pfx}|agent|{}|{i}", fam.name()))),
            know_map: false,
            know_laws: false,
            plank_at: None,
            inherit: None,
            calibrated: false,
            blocked: None,
            target: None,
            cultivate: false,
            need_driven: false,
            after_explore: false,
            expected_need: false,
            n_agents: 1.0,
            eta: ETA,
            ptox: [0.5; 2],
            filter_owned: false,
            no_tox_inspect: false,
            two_leg: false,
            belief_cult: false,
            safe_frac: [1.0; 2],
            survive: 0,
        }
    }

    fn snapshot(&self) -> Inherit {
        Inherit {
            visited: self.visited.clone(),
            seen: self.seen.clone(),
            adj: self.adj.clone(),
            kinds: self.srcs.iter().map(|k| k.as_ref().map(|k| k.kind)).collect(),
            broken: self.broken,
            toxic: self.toxic,
            lo: self.lo,
            hi: self.hi,
        }
    }

    fn wipe(&mut self) {
        self.visited.iter_mut().for_each(|x| *x = false);
        self.seen.iter_mut().for_each(|x| *x = false);
        self.adj.iter_mut().for_each(|l| l.clear());
        self.srcs.iter_mut().for_each(|x| *x = None);
        self.broken = None;
    }

    fn reset(&mut self, w: &World) {
        self.wipe();
        self.pending_inspect = None;
        self.pending_harvest = None;
        self.lo = [RMIN; 2];
        self.hi = [RMAX; 2];
        self.toxic = if self.fam == Family::Toxic { [None; 2] } else { [Some(false); 2] };
        if self.oracle || self.know_laws {
            self.lo = w.r;
            self.hi = w.r;
            self.toxic = [Some(w.tox[0]), Some(w.tox[1])];
        }
        self.plank_at = None;
        if self.know_map {
            for v in 0..N {
                self.visited[v] = true;
                self.seen[v] = true;
                self.adj[v] = w.adj[v].clone();
            }
            for s in &w.src {
                self.srcs[s.node] = Some(Known { kind: s.kind, harvested: None, unready_seen: None, cultivated: false, cult_h: false });
            }
            self.broken = w.broken;
            self.plank_at = w.plank;
        }
        if let Some(h) = self.inherit.clone() {
            self.visited = h.visited;
            self.seen = h.seen;
            self.adj = h.adj;
            for (v, k) in h.kinds.iter().enumerate() {
                self.srcs[v] = k.map(|kind| Known { kind, harvested: None, unready_seen: None, cultivated: false, cult_h: false });
            }
            self.broken = h.broken;
            self.toxic = h.toxic;
            self.lo = h.lo;
            self.hi = h.hi;
        }
    }

    fn set_toxic(&mut self, kind: usize, tox: bool) {
        self.toxic[kind] = Some(tox);
        // Exactly one kind is toxic in G2.
        if self.fam == Family::Toxic {
            self.toxic[1 - kind] = Some(!tox);
        }
    }

    /// RGRAPH10: the income rate of the known safe sources (10 per regrowth cycle).
    /// RGRAPH10b: all sources found, or no reachable unvisited node left.
    fn explored(&self) -> bool {
        if self.srcs.iter().flatten().count() >= KSRC {
            return true;
        }
        // Reachable from any visited node through known edges and not visited yet.
        !(0..N).any(|v| self.seen[v] && !self.visited[v])
    }

    /// RGRAPH11: known income plus the expected income of the sources not found yet (by kind: still unfound count,
    /// expected yield safe 10 / toxic 0 / unknown 5, regrowth r_hat).
    fn expected_income(&self) -> f64 {
        let mut left = [KSRC / 2; 2];
        for k in self.srcs.iter().flatten() {
            left[k.kind] = left[k.kind].saturating_sub(1);
        }
        let v = |kind: usize| match self.toxic[kind] {
            Some(false) => YIELD,
            Some(true) => 0.0,
            None => YIELD * (1.0 - self.ptox[kind]),
        };
        self.known_income() + (0..2).map(|k| left[k] as f64 * v(k) / self.r_hat(k)).sum::<f64>()
    }

    fn known_income(&self) -> f64 {
        self.srcs.iter().flatten().filter(|k| self.toxic[k.kind] == Some(false)).map(|k| {
            let r = self.r_hat(k.kind);
            YIELD / if k.cultivated { (r / 2.0).ceil() } else { r }
        }).sum()
    }

    fn r_hat(&self, kind: usize) -> f64 {
        (self.lo[kind] + self.hi[kind]) as f64 / 2.0
    }

    fn yield_est(&self, kind: usize) -> f64 {
        match self.toxic[kind] {
            Some(true) => -TOXIC,
            Some(false) => YIELD,
            None => (1.0 - self.ptox[kind]) * YIELD - self.ptox[kind] * TOXIC,
        }
    }

    fn law_obs(&mut self, kind: usize, e: u32, ready: bool) {
        if self.v2 {
            let contradiction = if ready { e < self.lo[kind] } else { e >= self.hi[kind] };
            if contradiction {
                self.lo[kind] = RMIN;
                self.hi[kind] = RMAX;
            }
        }
        if ready {
            self.hi[kind] = self.hi[kind].min(e).max(self.lo[kind]);
        } else {
            self.lo[kind] = self.lo[kind].max(e + 1).min(self.hi[kind]);
        }
    }

    fn observe(&mut self, o: &Obs) {
        if !self.memory {
            self.wipe();
        }
        if o.carrying {
            self.plank_at = None;
        }
        if let (Some(got), Some(kind)) = (o.harvested, self.pending_harvest.take()) {
            if self.filter_owned {
                // RGRAPH31: the filter reads the harvest itself.
            } else if self.toxic[kind].is_none() {
                self.set_toxic(kind, got < 0.0);
            } else if self.calibrated && self.toxic[kind] == Some(false) && got < 0.0 {
                // RGRAPH6 calibrated inheritance: a believed-safe kind that poisons flips the belief.
                self.set_toxic(kind, true);
            }
        }
        let v = o.node;
        self.visited[v] = true;
        self.seen[v] = true;
        self.adj[v] = o.neigh.to_vec();
        for &w in o.neigh {
            self.seen[w] = true;
        }
        if let Some(b) = o.broken_to {
            self.broken = Some((v, b));
        } else if let Some((x, y)) = self.broken {
            if x == v || y == v {
                self.broken = None; // repaired
            }
        }
        if let (Some((rem, tox)), Some((pn, pt))) = (o.inspected, self.pending_inspect.take()) {
            if let Some(k) = self.srcs[pn].clone() {
                if !self.filter_owned {
                    self.set_toxic(k.kind, tox);
                }
                if let Some(h) = k.harvested {
                    let r = (pt - h + rem) as u32;
                    // A cultivated source regrows in ceil(r/2): r is 2e - 1 or 2e.
                    let (lo, hi) = if k.cult_h { (2 * r - 1, 2 * r) } else { (r, r) };
                    self.lo[k.kind] = lo.clamp(RMIN, RMAX);
                    self.hi[k.kind] = hi.clamp(RMIN, RMAX);
                }
            }
        }
        match o.src {
            Some((kind, ready)) => {
                let h = self.srcs[v].as_ref().and_then(|k| k.harvested);
                let ch = self.srcs[v].as_ref().map_or(false, |k| k.cult_h);
                if let Some(h) = h {
                    if !self.oracle {
                        let e = (o.t - h) as u32;
                        self.law_obs(kind, if ch { 2 * e } else { e }, ready);
                    }
                }
                let unready_seen = if !ready && h.is_none() { Some(o.t) } else { None };
                self.srcs[v] = Some(Known { kind, harvested: h, unready_seen, cultivated: o.cult, cult_h: ch });
            }
            None => self.srcs[v] = None,
        }
    }

    fn bfs(&self, from: usize, adj: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
        let mut d = vec![usize::MAX; N];
        let mut first = vec![usize::MAX; N];
        d[from] = 0;
        let mut q = VecDeque::from([from]);
        while let Some(v) = q.pop_front() {
            for &w in &adj[v] {
                if d[w] == usize::MAX {
                    d[w] = d[v] + 1;
                    first[w] = if v == from { w } else { first[v] };
                    q.push_back(w);
                }
            }
        }
        (d, first)
    }

    /// The value of one discovered source: one harvest (v1) or its share of the rest of the life (v2).
    fn discovery(&self, t: usize) -> f64 { self.discovery_until(t,H) }
    fn discovery_until(&self, t: usize,end:usize) -> f64 {
        if self.v3_value {
            // Expected yield of a source not found yet: the kinds still unfound, safe 10, toxic 0, unknown 5.
            let mut left = [KSRC / 2; 2];
            for k in self.srcs.iter().flatten() {
                left[k.kind] = left[k.kind].saturating_sub(1);
            }
            let v = |kind: usize| match self.toxic[kind] {
                Some(false) => YIELD,
                Some(true) => 0.0,
                None => YIELD * (1.0 - self.ptox[kind]),
            };
            let n = (left[0] + left[1]) as f64;
            if n == 0.0 {
                return 0.0;
            }
            let e = (left[0] as f64 * v(0) + left[1] as f64 * v(1)) / n;
            let rbar = (self.r_hat(0) + self.r_hat(1)) / 2.0;
            return (e * self.eta * (end - t) as f64 / rbar).max(e);
        }
        if self.v2 { (YIELD * self.eta * (end - t) as f64 / RBAR).max(YIELD) } else { YIELD }
    }

    fn choose_observed(&mut self, o: &Obs) -> Action {
        self.choose_observed_context(o,None)
    }

    fn choose_observed_context(&mut self, o: &Obs, executor:Option<ExecutorView>) -> Action { self.choose_observed_until(o,executor,H) }
    fn choose_observed_until(&mut self, o: &Obs, executor:Option<ExecutorView>,end:usize) -> Action {
        if executor.is_some(){assert!(o.oracle.is_none(),"intent policy cannot access World");}
        let t = o.t;
        if let Some((kind, ready)) = o.src {
            // Diagnose first (unknown poison, or a wide law interval at a source we harvested), then harvest.
            if self.inspect && o.atp > 3.0 {
                let tox_unknown = self.toxic[kind].is_none() && !self.no_tox_inspect;
                let harvested = self.srcs[o.node].as_ref().and_then(|k| k.harvested).is_some();
                let law_wide = !ready && harvested && self.hi[kind] - self.lo[kind] > 2;
                if tox_unknown || law_wide {
                    if executor.is_some(){self.target=Some(o.node);}
                    return Action::Inspect;
                }
            }
            // SURVIVE: with a plan, the plan decides about cultivation.
            let plan = if self.survive & SURVIVE_AHEAD != 0 { executor.and_then(|v| self.course(o, v)) } else { None };
            if plan.is_some_and(|c| c.first == o.node && c.invest) {
                self.target = Some(o.node);
                return Action::Cultivate;
            }
            if self.survive & SURVIVE_FIRST != 0 && ready && self.wants_cultivation(o, kind, end) {
                self.target = Some(o.node);
                return Action::Cultivate;
            }
            if ready && self.yield_est(kind) > 0.0 && executor.map_or(true,|v|quote_observed_until(o,v,0,o.t as f64,end).is_some_and(|q|q.funded)) {
                if executor.is_some(){self.target=Some(o.node);}
                return Action::Harvest;
            }
            // B6: cultivate a known-safe source when the extra harvests over the rest of the life repay the price.
            // 9c liquidity: after paying, keep a reserve for one accelerated regrowth cycle plus 5 ATP.
            // NBCULT1: with belief_cult the kind condition is the belief's expected safe share of the rest of life, not
            // the current label; off, the core.
            let kind_ok = if self.belief_cult { self.safe_frac[kind] > 0.0 } else { self.toxic[kind] == Some(false) };
            if self.survive & SURVIVE_AHEAD == 0 && self.cultivate && kind_ok && o.atp - CULT >= (self.r_hat(kind) / 2.0).ceil() + 5.0 && (!self.need_driven || self.known_income() < NEED) && (!self.after_explore || self.explored()) && (!self.expected_need || self.expected_income() / self.n_agents < NEED) {
                if let Some(k) = self.srcs[o.node].as_ref() {
                    if !k.cultivated {
                        let r = self.r_hat(kind);
                        let gain = ETA * (end - t) as f64 * (1.0 / (r / 2.0).ceil() - 1.0 / r) * YIELD * if self.belief_cult { self.safe_frac[kind] } else { 1.0 };
                        if gain > CULT {
                            return Action::Cultivate;
                        }
                    }
                }
            }
        }
        // Repair if carrying the plank at a broken end (v2 agents and Oracle2).
        if self.v2 && o.carrying && o.broken_to.is_some() {
            return Action::Repair;
        }
        let mut cands: Vec<(usize, f64, f64)> = Vec::new(); // (node, ready tick, yield)
        let oracle_adj;
        let adj: &[Vec<usize>] = match o.oracle {
            Some(w) => {
                for s in &w.src {
                    let y = if w.tox[s.kind] { -TOXIC } else { YIELD };
                    cands.push((s.node, s.ready_at as f64, y));
                }
                oracle_adj = w.adj.clone();
                &oracle_adj
            }
            None => {
                for v in 0..N {
                    if let Some(k) = &self.srcs[v] {
                        let ready = match (k.harvested, k.unready_seen) {
                            (Some(h), _) => h as f64 + if k.cult_h { (self.r_hat(k.kind) / 2.0).ceil() } else { self.r_hat(k.kind) },
                            (None, Some(s)) => s as f64 + self.r_hat(k.kind) / 2.0,
                            (None, None) => 0.0,
                        };
                        cands.push((v, ready, self.yield_est(k.kind)));
                    }
                }
                &self.adj
            }
        };
        let (d, first) = self.bfs(o.node, adj);
        let mut best: Option<(f64, usize)> = None;
        for &(v, ready, y) in &cands {
            if d[v] == usize::MAX || y <= 0.0 || self.blocked == Some(v) {
                continue;
            }
            let arrive = (t + d[v]) as f64;
            let wait = (ready - arrive).max(0.0);
            let rate = if let Some(view)=executor {
                let Some(q)=quote_observed_until(o,view,d[v],ready,end) else {continue};
                if !q.funded {continue;}
                (y-q.total_cost_half_before_income as f64/2.0)/q.elapsed_ticks as f64
            } else {y/(d[v] as f64+wait+1.0)};
            if best.map_or(true, |b| rate > b.0) {
                best = Some((rate, v));
            }
        }
        let value = self.discovery_until(t,end);
        let mut starving = best.is_none_or(|b| b.0 < 0.0);
        if let (true, Some(view)) = (self.survive & SURVIVE_AHEAD != 0, executor) {
            let c = self.course(o, view);
            best = c.map(|c| (c.rate, c.first));
            starving = c.is_none_or(|c| !c.lasts || c.rate < 0.0);
        }
        let bold = self.survive & SURVIVE_BOLD != 0 && executor.is_some() && starving;
        // v3 caution: with a good source known, a short reserve means harvest only — no exploration, no bridge.
        let d_good = cands.iter().filter(|c| c.2 > 0.0 && d[c.0] != usize::MAX).map(|c| d[c.0]).min();
        let caution = if let Some(view)=executor {
            let cheapest=cands.iter().filter(|c|c.2>0.0 && d[c.0]!=usize::MAX).filter_map(|c|quote_observed_until(o,view,d[c.0],c.1,end)).map(|q|q.total_cost_half_before_income).min();
            self.v3_caution && cheapest.is_some_and(|c|o.atp+BASE < c as f64/2.0+5.0)
        } else {self.v3_caution && d_good.map_or(false,|dg|o.atp<dg as f64*(BASE+MOVE)+5.0)};
        match o.oracle {
            Some(w) => {
                // Oracle2: fetch the plank and open the bridge while the far sources are worth it.
                if self.v2 {
                    if let Some((x, y)) = w.broken {
                        let far = w.src.iter().filter(|s| !w.reach(false)[s.node]).count();
                        let target = if o.carrying { if d[x] <= d[y] { x } else { y } } else { w.plank.unwrap_or(o.node) };
                        if far > 0 && d[target] != usize::MAX {
                            let rate = far as f64 * value / (d[target] as f64 + 1.0);
                            if best.map_or(true, |b| rate > b.0) {
                                best = Some((rate, target));
                            }
                        }
                    }
                }
            }
            None if !caution || bold => {
                let unvisited = self.visited.iter().filter(|x| !**x).count();
                let known_src = cands.len();
                if unvisited > 0 && known_src < KSRC {
                    let p = (KSRC - known_src) as f64 / unvisited as f64;
                    let mut near: Vec<usize> = (0..N).filter(|&v| self.seen[v] && !self.visited[v] && d[v] != usize::MAX).collect();
                    if let Some(dm) = near.iter().map(|&v| d[v]).min() {
                        near.retain(|&v| d[v] == dm);
                        let pick = near[((self.rng.next() * near.len() as f64) as usize).min(near.len() - 1)];
                        let mut score=if let Some(view)=executor {priced_score(o,view,dm,0.0,value*p,0.0,end)} else {Some(value*p/(dm as f64+1.0))};
                        // NTWO1: the return leg. With a known positive source, the exploration is admissible only if
                        // the own quote of "to the frontier, then to that source, wait, harvest" is funded.
                        if let (true, Some(view), Some(_)) = (self.two_leg && !bold, executor, score) {
                            let lifelines: Vec<(usize, f64)> = cands.iter().filter(|c| c.2 > 0.0 && d[c.0] != usize::MAX && self.blocked != Some(c.0)).map(|c| (c.0, c.1)).collect();
                            if !lifelines.is_empty() && !lifelines.iter().any(|&(s, ready)| {
                                let back = self.bfs(s, &self.adj).0[pick];
                                back != usize::MAX && quote_observed_until(o, view, dm + back, ready,end).is_some_and(|q| q.funded)
                            }) {
                                score = None;
                            }
                        }
                        if let Some(rate)=score {if best.map_or(true,|b|rate>b.0){best=Some((rate,pick));}}
                    }
                }
                // v2: a known broken edge and the plank in hand (or its known place) — the missing sources are behind
                // it. Missing: never seen, or seen but unreachable (only a map-knowing variant sees those).
                let unreachable_known = cands.iter().filter(|c| c.2 > 0.0 && d[c.0] == usize::MAX).count();
                let missing = (KSRC - known_src) + unreachable_known;
                if self.v2 && missing > 0 {
                    if let Some((x, _)) = self.broken {
                        let target = if o.carrying { Some(x) } else { self.plank_at };
                        if let Some(tg) = target {
                            if d[tg] != usize::MAX {
                                let score=if let Some(view)=executor {priced_score(o,view,d[tg],0.0,missing as f64*value,REPAIR,end)} else {Some(missing as f64*value/(d[tg]as f64+1.0))};
                                if let Some(rate)=score {if best.map_or(true,|b|rate>b.0){best=Some((rate,tg));}}
                            }
                        }
                    }
                }
            }
            None => {}
        }
        self.target = best.map(|b| b.1);
        match best {
            None => Action::Idle,
            Some((_, v)) if v == o.node => Action::Idle,
            Some((_, v)) => Action::Move(first[v]),
        }
    }
}

// ------------------------------------------------------------------ runs and statistics

fn run(fam: Family, mode: Mode, n: usize) -> Vec<Life> {
    let parts: Vec<Vec<(usize, Life)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS)
            .map(|k| {
                s.spawn(move || {
                    let mut res = Vec::new();
                    let mut i = k;
                    while i < n {
                        let w = World::gen(fam, i);
                        let mut a = Agent::new(mode, fam, i);
                        res.push((i, life(&w, &mut a)));
                        i += THREADS;
                    }
                    res
                })
            })
            .collect();
        hs.into_iter().map(|x| x.join().unwrap()).collect()
    });
    let mut out = vec![Life::default(); n];
    for p in parts {
        for (i, l) in p {
            out[i] = l;
        }
    }
    out
}

fn mean_se(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|y| (y - m) * (y - m)).sum::<f64>() / (n - 1.0);
    (m, (var / n).sqrt())
}

fn surv(l: &[Life]) -> Vec<f64> {
    l.iter().map(|x| x.surv as f64).collect()
}

fn diff(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn cat(p: &stand::Paired) -> &'static str {
    if p.lo > 0.0 { "SUCCESS" } else if p.hi < 0.0 { "HARMFUL" } else { "NOT_SHOWN" }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Coop {
    Ind,
    Com,
    Claim,
}

/// Shared memory after a cycle: both agents end with the union of what either knows.
fn merge(a: &mut Agent, b: &mut Agent) {
    for v in 0..N {
        let vis = a.visited[v] || b.visited[v];
        let seen = a.seen[v] || b.seen[v];
        let adj = if a.visited[v] { a.adj[v].clone() } else { b.adj[v].clone() };
        let src = match (&a.srcs[v], &b.srcs[v]) {
            (Some(x), Some(y)) => Some(Known { kind: x.kind, harvested: x.harvested.max(y.harvested), unready_seen: x.unready_seen.max(y.unready_seen), cultivated: x.cultivated || y.cultivated, cult_h: if x.harvested >= y.harvested { x.cult_h } else { y.cult_h } }),
            (Some(x), None) => if b.visited[v] && b.srcs[v].is_none() && !a.visited[v] { None } else { Some(x.clone()) },
            (None, Some(y)) => if a.visited[v] && a.srcs[v].is_none() && !b.visited[v] { None } else { Some(y.clone()) },
            (None, None) => None,
        };
        for g in [&mut *a, &mut *b] {
            g.visited[v] = vis;
            g.seen[v] = seen;
            if vis {
                g.adj[v] = adj.clone();
            }
            g.srcs[v] = src.clone();
        }
    }
    for k in 0..2 {
        let tox = a.toxic[k].or(b.toxic[k]);
        let (lo, hi) = (a.lo[k].max(b.lo[k]), a.hi[k].min(b.hi[k]));
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (RMIN, RMAX) };
        for g in [&mut *a, &mut *b] {
            g.toxic[k] = tox;
            g.lo[k] = lo;
            g.hi[k] = hi;
        }
    }
    let br = a.broken.or(b.broken);
    a.broken = br;
    b.broken = br;
}

fn farthest(w: &World) -> usize {
    let r = w.reach(false);
    let mut d = vec![usize::MAX; N];
    d[0] = 0;
    let mut q = VecDeque::from([0usize]);
    while let Some(v) = q.pop_front() {
        for &x in &w.adj[v] {
            if d[x] == usize::MAX {
                d[x] = d[v] + 1;
                q.push_back(x);
            }
        }
    }
    (0..N).filter(|&v| r[v]).max_by(|&x, &y| d[x].cmp(&d[y]).then(y.cmp(&x))).unwrap()
}

/// Two agents in one world; returns both lives.
fn life2(world: &World, ag: &mut [Agent; 2], coop: Coop) -> [Life; 2] {
    let mut w = world.clone();
    for a in ag.iter_mut() {
        a.reset(&w);
    }
    let mut node = [0usize, farthest(&w)];
    let mut atp = [START; 2];
    let (mut income, mut spent) = ([0.0f64; 2], [0.0f64; 2]);
    let mut alive = [true; 2];
    let mut out = [Life { ledger_ok: true, trace: 0xcbf29ce484222325, ..Default::default() }; 2];
    let (mut inspected, mut harvested): ([Option<(usize, bool)>; 2], [Option<f64>; 2]) = ([None; 2], [None; 2]);
    for t in 1..=H {
        for j in 0..2 {
            if alive[j] {
                atp[j] -= BASE;
                spent[j] += BASE;
                if atp[j] <= 0.0 {
                    alive[j] = false;
                    out[j].surv = t - 1;
                }
            }
        }
        let order = if t % 2 == 0 { [0usize, 1] } else { [1, 0] };
        for &j in &order {
            if !alive[j] {
                continue;
            }
            let nd = node[j];
            let here = w.at[nd].map(|s| (w.src[s].kind, t >= w.src[s].ready_at));
            let adj_now = w.adj[nd].clone();
            let o = Obs { t, node: nd, neigh: &adj_now, broken_to: None, src: here, cult: w.at[nd].map_or(false, |s| w.src[s].cultivated), atp: atp[j], carrying: false,
                inspected: inspected[j].take(), harvested: harvested[j].take(), oracle: None };
            let a = ag[j].act(&o);
            out[j].trace = mix(out[j].trace, match a {
                Action::Move(x) => 100 + x as u64,
                Action::Harvest => 1,
                Action::Inspect => 2,
                Action::Repair => 4,
            Action::Cultivate => 5,
                Action::Idle => 3,
            });
            match a {
                Action::Move(x) if w.adj[nd].contains(&x) => {
                    atp[j] -= MOVE;
                    spent[j] += MOVE;
                    node[j] = x;
                    out[j].moves += 1;
                }
                Action::Move(_) => out[j].viol += 1,
                Action::Harvest => {
                    if let Some(s) = w.at[nd] {
                        if t >= w.src[s].ready_at {
                            let kind = w.src[s].kind;
                            if w.tox[kind] {
                                atp[j] -= TOXIC;
                                spent[j] += TOXIC;
                                harvested[j] = Some(-TOXIC);
                                out[j].toxic_harvests += 1;
                            } else {
                                let got = YIELD.min(CAP - atp[j]);
                                atp[j] += got;
                                income[j] += got;
                                harvested[j] = Some(YIELD);
                            }
                            let rr = w.r[kind];
                            w.src[s].ready_at = t + if w.src[s].cultivated { ((rr + 1) / 2) as usize } else { rr as usize };
                            out[j].harvests += 1;
                        }
                    }
                }
                Action::Inspect => {
                    atp[j] -= INSPECT;
                    spent[j] += INSPECT;
                    out[j].inspects += 1;
                    if let Some(s) = w.at[nd] {
                        inspected[j] = Some((w.src[s].ready_at.saturating_sub(t), w.tox[w.src[s].kind]));
                    }
                }
                Action::Repair => {
                    atp[j] -= REPAIR;
                    spent[j] += REPAIR;
                }
                Action::Cultivate => {
                    atp[j] -= CULT;
                    spent[j] += CULT;
                    out[j].cultivations += 1;
                    if let Some(s) = w.at[nd] {
                        w.src[s].cultivated = true;
                    }
                }
                Action::Idle => {}
            }
            if atp[j] <= 0.0 {
                alive[j] = false;
                out[j].surv = t - 1;
            } else {
                out[j].surv = t;
            }
        }
        if coop != Coop::Ind {
            let (x, y) = ag.split_at_mut(1);
            merge(&mut x[0], &mut y[0]);
        }
        if coop == Coop::Claim {
            let (t0, t1) = (ag[0].target, ag[1].target);
            ag[0].blocked = if alive[1] { t1 } else { None };
            ag[1].blocked = if alive[0] { t0 } else { None };
        }
        if !alive[0] && !alive[1] {
            break;
        }
    }
    for j in 0..2 {
        out[j].ledger_ok = (START + income[j] - spent[j] - atp[j]).abs() < 1e-9;
    }
    out
}

// ------------------------------------------------------------------ NRGRAPH1: the same life, one cycle per call

/// Incremental life for a resident that interleaves its own commit protocol between cycles: the statements of
/// `life`, in the same order, one cycle per `cycle` call.
#[derive(Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphSim {
    w: World,
    atp: f64,
    node: usize,
    carrying: bool,
    income: f64,
    spent: f64,
    t: usize,
    out: Life,
    inspected: Option<(usize, bool)>,
    harvested: Option<f64>,
    dead: bool,
}

impl GraphSim {
    fn new(world: &World, agent: &mut Agent) -> GraphSim {
        let mut w = world.clone();
        agent.reset(&w);
        let mut carrying = false;
        if w.plank == Some(0) {
            carrying = true;
            w.plank = None;
        }
        GraphSim { w, atp: START, node: 0, carrying, income: 0.0, spent: 0.0, t: 0, out: Life { ledger_ok: true, trace: 0xcbf29ce484222325, ..Default::default() },
            inspected: None, harvested: None, dead: false }
    }

    /// One cycle; the action taken, or None when the life ended at the base cost.
    fn cycle(&mut self, agent: &mut Agent) -> Option<Action> {
        if self.dead || self.t >= H {
            return None;
        }
        self.t += 1;
        let t = self.t;
        let w = &mut self.w;
        if w.fam == Family::Seasons && t == w.t_switch {
            w.r = w.r2;
        }
        self.atp -= BASE;
        self.spent += BASE;
        if self.atp <= 0.0 {
            self.out.surv = t - 1;
            self.dead = true;
            return None;
        }
        let node = self.node;
        let here = w.at[node].map(|s| (w.src[s].kind, t >= w.src[s].ready_at));
        let broken_to = w.broken.and_then(|(a, b)| if node == a { Some(b) } else if node == b { Some(a) } else { None });
        let adj_now = w.adj[node].clone();
        let o = Obs { t, node, neigh: &adj_now, broken_to, src: here, cult: w.at[node].map_or(false, |s| w.src[s].cultivated), atp: self.atp, carrying: self.carrying,
            inspected: self.inspected.take(), harvested: self.harvested.take(), oracle: if agent.oracle { Some(&*w) } else { None } };
        let a = agent.act(&o);
        self.out.trace = mix(self.out.trace, match a {
            Action::Move(j) => 100 + j as u64,
            Action::Harvest => 1,
            Action::Inspect => 2,
            Action::Repair => 4,
            Action::Cultivate => 5,
            Action::Idle => 3,
        });
        match a {
            Action::Move(j) if w.adj[node].contains(&j) => {
                self.atp -= MOVE;
                self.spent += MOVE;
                self.node = j;
                self.out.moves += 1;
                if w.plank == Some(j) {
                    self.carrying = true;
                    w.plank = None;
                }
            }
            Action::Move(_) => self.out.viol += 1,
            Action::Harvest => {
                if let Some(s) = w.at[node] {
                    if t >= w.src[s].ready_at {
                        let kind = w.src[s].kind;
                        if w.tox[kind] {
                            self.atp -= TOXIC;
                            self.spent += TOXIC;
                            self.harvested = Some(-TOXIC);
                            self.out.toxic_harvests += 1;
                        } else {
                            let got = YIELD.min(CAP - self.atp);
                            self.atp += got;
                            self.income += got;
                            self.harvested = Some(YIELD);
                        }
                        let rr = w.r[kind];
                        w.src[s].ready_at = t + if w.src[s].cultivated { ((rr + 1) / 2) as usize } else { rr as usize };
                        self.out.harvests += 1;
                    }
                }
            }
            Action::Inspect => {
                self.atp -= INSPECT;
                self.spent += INSPECT;
                self.out.inspects += 1;
                if let Some(s) = w.at[node] {
                    self.inspected = Some((w.src[s].ready_at.saturating_sub(t), w.tox[w.src[s].kind]));
                }
            }
            Action::Repair => {
                self.atp -= REPAIR;
                self.spent += REPAIR;
                if let (true, Some((x, y))) = (self.carrying, w.broken) {
                    if node == x || node == y {
                        w.adj[x].push(y);
                        w.adj[y].push(x);
                        w.adj[x].sort_unstable();
                        w.adj[y].sort_unstable();
                        w.broken = None;
                        self.carrying = false;
                        self.out.repaired = true;
                    }
                }
            }
            Action::Cultivate => {
                self.atp -= CULT;
                self.spent += CULT;
                self.out.cultivations += 1;
                if let Some(s) = w.at[node] {
                    w.src[s].cultivated = true;
                }
            }
            Action::Idle => {}
        }
        if self.atp <= 0.0 {
            self.out.surv = t - 1;
            self.dead = true;
        } else {
            self.out.surv = t;
        }
        self.out.ledger_ok = (START + self.income - self.spent - self.atp).abs() < 1e-9;
        Some(a)
    }
}

/// The NRGRAPH1 agent: B9 (RGRAPH11) with eta 0.25 (RGRAPH13).
fn nrgraph_agent(fam: Family, label: &str) -> Agent {
    let mut a = Agent::new_p(label, Mode::B5, fam, 0);
    a.cultivate = true;
    a.expected_need = true;
    a.n_agents = 1.0;
    a.eta = 0.25;
    a
}
