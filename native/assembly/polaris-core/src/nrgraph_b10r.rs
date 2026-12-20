// NRGRAPH2 addon to the NRGRAPH1 library (include! after rgraph_core.rs): the B10R mind. Lines from `const K` to the
// end of `act` are a byte copy of rgraph_v21/tools/rgraph21.rs (RGRAPH21, RACING_EFFICIENT): the rollout machinery
// (copied there from RGRAPH16), the map sampler and the racing decision `act(.., racing = true)`. B10Life below is the
// incremental life the native resident replays, one cycle per call.
const K: usize = 32;
const MARGIN: f64 = 1.0;

fn clone_u(u: &stand::Uniforms) -> stand::Uniforms {
    stand::Uniforms { key: u.key, counter: u.counter, buf: u.buf, idx: u.idx }
}

fn clone_agent(a: &Agent) -> Agent {
    Agent { memory: a.memory, inspect: a.inspect, v2: a.v2, v3: a.v3, v3_value: a.v3_value, v3_caution: a.v3_caution,
        oracle: a.oracle, fam: a.fam, visited: a.visited.clone(), seen: a.seen.clone(), adj: a.adj.clone(), srcs: a.srcs.clone(),
        lo: a.lo, hi: a.hi, toxic: a.toxic, broken: a.broken, pending_inspect: a.pending_inspect, pending_harvest: a.pending_harvest,
        rng: clone_u(&a.rng), know_map: a.know_map, know_laws: a.know_laws, plank_at: a.plank_at, inherit: a.inherit.clone(),
        calibrated: a.calibrated, blocked: a.blocked, target: a.target, cultivate: a.cultivate, need_driven: a.need_driven,
        after_explore: a.after_explore, expected_need: a.expected_need, n_agents: a.n_agents, eta: a.eta }
}

/// The effect of action `a` in cycle `sim.t` (the base cost already paid): the action half of `GraphSim::cycle`.
fn effect(sim: &mut GraphSim, a: Action) {
    let (t, node) = (sim.t, sim.node);
    sim.out.trace = mix(sim.out.trace, match a {
        Action::Move(j) => 100 + j as u64,
        Action::Harvest => 1,
        Action::Inspect => 2,
        Action::Repair => 4,
        Action::Cultivate => 5,
        Action::Idle => 3,
    });
    let w = &mut sim.w;
    match a {
        Action::Move(j) if w.adj[node].contains(&j) => {
            sim.atp -= MOVE;
            sim.spent += MOVE;
            sim.node = j;
            sim.out.moves += 1;
            if w.plank == Some(j) {
                sim.carrying = true;
                w.plank = None;
            }
        }
        Action::Move(_) => sim.out.viol += 1,
        Action::Harvest => {
            if let Some(s) = w.at[node] {
                if t >= w.src[s].ready_at {
                    let kind = w.src[s].kind;
                    if w.toxic == Some(kind) {
                        sim.atp -= TOXIC;
                        sim.spent += TOXIC;
                        sim.harvested = Some(-TOXIC);
                        sim.out.toxic_harvests += 1;
                    } else {
                        let got = YIELD.min(CAP - sim.atp);
                        sim.atp += got;
                        sim.income += got;
                        sim.harvested = Some(YIELD);
                    }
                    let rr = w.r[kind];
                    w.src[s].ready_at = t + if w.src[s].cultivated { ((rr + 1) / 2) as usize } else { rr as usize };
                    sim.out.harvests += 1;
                }
            }
        }
        Action::Inspect => {
            sim.atp -= INSPECT;
            sim.spent += INSPECT;
            sim.out.inspects += 1;
            if let Some(s) = w.at[node] {
                sim.inspected = Some((w.src[s].ready_at.saturating_sub(t), w.toxic == Some(w.src[s].kind)));
            }
        }
        Action::Repair => {
            sim.atp -= REPAIR;
            sim.spent += REPAIR;
            if let (true, Some((x, y))) = (sim.carrying, w.broken) {
                if node == x || node == y {
                    w.adj[x].push(y);
                    w.adj[y].push(x);
                    w.adj[x].sort_unstable();
                    w.adj[y].sort_unstable();
                    w.broken = None;
                    sim.carrying = false;
                    sim.out.repaired = true;
                }
            }
        }
        Action::Cultivate => {
            sim.atp -= CULT;
            sim.spent += CULT;
            sim.out.cultivations += 1;
            if let Some(s) = w.at[node] {
                w.src[s].cultivated = true;
            }
        }
        Action::Idle => {}
    }
    if sim.atp <= 0.0 {
        sim.out.surv = t - 1;
        sim.dead = true;
    } else {
        sim.out.surv = t;
    }
    sim.out.ledger_ok = (START + sim.income - sim.spent - sim.atp).abs() < 1e-9;
}

/// One cycle with a policy callback: `GraphSim::cycle` with the decision made by `policy` (checked as a twin).
fn step(sim: &mut GraphSim, agent: &mut Agent, policy: &mut dyn FnMut(&mut Agent, &Obs, &World) -> Action) -> Option<Action> {
    if sim.dead || sim.t >= H {
        return None;
    }
    sim.t += 1;
    let t = sim.t;
    if sim.w.fam == Family::Seasons && t == sim.w.t_switch {
        sim.w.r = sim.w.r2;
    }
    sim.atp -= BASE;
    sim.spent += BASE;
    if sim.atp <= 0.0 {
        sim.out.surv = t - 1;
        sim.dead = true;
        return None;
    }
    let node = sim.node;
    let a = {
        let w = &sim.w;
        let here = w.at[node].map(|s| (w.src[s].kind, t >= w.src[s].ready_at));
        let broken_to = w.broken.and_then(|(a, b)| if node == a { Some(b) } else if node == b { Some(a) } else { None });
        let adj_now = w.adj[node].clone();
        let o = Obs { t, node, neigh: &adj_now, broken_to, src: here, cult: w.at[node].map_or(false, |s| w.src[s].cultivated), atp: sim.atp,
            carrying: sim.carrying, inspected: sim.inspected.take(), harvested: sim.harvested.take(), oracle: if agent.oracle { Some(w) } else { None } };
        policy(agent, &o, w)
    };
    effect(sim, a);
    Some(a)
}

/// A map consistent with what the agent has seen (non-bridge families): visited adjacency kept, unseen nodes attached
/// to a lower-index open node (the recursive tree), the unrevealed extra edges among open nodes, the missing sources
/// on random open nodes, laws uniform in the agent's intervals, unknown poison and season switch drawn.
fn sample_world(ag: &Agent, t: usize, u: &mut stand::Uniforms) -> World {
    let mut adj = vec![Vec::new(); N];
    let mut known = std::collections::BTreeSet::new();
    for v in 0..N {
        if ag.visited[v] {
            for &x in &ag.adj[v] {
                known.insert((v.min(x), v.max(x)));
            }
        }
    }
    for &(a, b) in &known {
        adj[a].push(b);
        adj[b].push(a);
    }
    let open: Vec<usize> = (0..N).filter(|&v| !ag.visited[v]).collect();
    let mut placed: Vec<usize> = (0..N).filter(|&v| ag.seen[v] && !ag.visited[v]).collect();
    for x in (0..N).filter(|&v| !ag.seen[v]) {
        let lower: Vec<usize> = placed.iter().copied().filter(|&p| p < x).collect();
        let pool = if lower.is_empty() { placed.clone() } else { lower };
        if pool.is_empty() {
            continue;
        }
        let p = pool[pick(u, pool.len())];
        adj[x].push(p);
        adj[p].push(x);
        placed.push(x);
    }
    let seen_n = (0..N).filter(|&v| ag.seen[v]).count();
    let mut extra = EXTRA.saturating_sub(known.len().saturating_sub(seen_n.saturating_sub(1)));
    let mut tries = 0;
    while extra > 0 && open.len() > 1 && tries < 10_000 {
        tries += 1;
        let (a, b) = (open[pick(u, open.len())], open[pick(u, open.len())]);
        if a != b && !adj[a].contains(&b) {
            adj[a].push(b);
            adj[b].push(a);
            extra -= 1;
        }
    }
    for l in adj.iter_mut() {
        l.sort_unstable();
    }
    let law = |u: &mut stand::Uniforms, k: usize| ag.lo[k] + pick(u, (ag.hi[k].saturating_sub(ag.lo[k]) + 1) as usize) as u32;
    let r = [law(u, 0), law(u, 1)];
    let mut src = Vec::new();
    let mut left = [KSRC / 2; 2];
    for v in 0..N {
        if let Some(k) = &ag.srcs[v] {
            left[k.kind] = left[k.kind].saturating_sub(1);
            let rr = r[k.kind] as usize;
            let reg = if k.cult_h { (rr + 1) / 2 } else { rr };
            let ready_at = match (k.harvested, k.unready_seen) {
                (Some(h), _) => h + reg,
                (None, Some(s)) => s + 1 + pick(u, reg.max(1)),
                _ => 0,
            };
            src.push(Src { node: v, kind: k.kind, ready_at, cultivated: k.cultivated });
        }
    }
    let mut cand: Vec<usize> = open.iter().copied().filter(|&v| v != 0).collect();
    for kind in 0..2 {
        for _ in 0..left[kind] {
            if cand.is_empty() {
                break;
            }
            let node = cand.swap_remove(pick(u, cand.len()));
            src.push(Src { node, kind, ready_at: 0, cultivated: false });
        }
    }
    let mut at = vec![None; N];
    for (s, x) in src.iter().enumerate() {
        at[x.node] = Some(s);
    }
    let toxic = if ag.fam == Family::Toxic {
        match ag.toxic {
            [Some(true), _] | [_, Some(false)] => Some(0),
            [Some(false), _] | [_, Some(true)] => Some(1),
            _ => Some(pick(u, 2)),
        }
    } else {
        None
    };
    let (mut r2, mut t_switch) = (r, 0);
    if ag.fam == Family::Seasons {
        r2 = [RMIN + pick(u, (RMAX - RMIN + 1) as usize) as u32, RMIN + pick(u, (RMAX - RMIN + 1) as usize) as u32];
        let ts = 150 + pick(u, 101);
        t_switch = if ts > t { ts } else { 0 };
    }
    World { fam: ag.fam, adj, broken: None, plank: None, src, at, r, r2, t_switch, toxic }
}

/// The agent-side effects of choosing `c` in `act` (Harvest marks the source and the pending kind, Inspect the pending
/// diagnosis); the rest change nothing until the next observation.
fn apply_choice(ag: &mut Agent, o: &Obs, c: Action) {
    match c {
        Action::Harvest => {
            if let Some((kind, _)) = o.src {
                if let Some(k) = ag.srcs[o.node].as_mut() {
                    k.harvested = Some(o.t);
                    k.cult_h = k.cultivated;
                }
                ag.pending_harvest = Some(kind);
            }
        }
        Action::Inspect => ag.pending_inspect = Some((o.node, o.t)),
        _ => {}
    }
}

/// The rest of a life in a sampled map: action `first` now, then the base policy B9.
fn rollout(world: World, ag: &Agent, o: &Obs, first: Action) -> f64 {
    let mut a = clone_agent(ag);
    let mut sim = GraphSim { w: world, atp: o.atp, node: o.node, carrying: o.carrying, income: 0.0, spent: 0.0, t: o.t,
        out: Life { ledger_ok: true, ..Default::default() }, inspected: None, harvested: None, dead: false };
    effect(&mut sim, first);
    while sim.cycle(&mut a).is_some() {}
    sim.out.surv as f64
}



const K1: usize = 8;

#[derive(Default, Clone, Copy)]
struct Stats {
    decisions: u32,
    overrides: u32,
    edge_ok: bool,
    /// Rollout cycles simulated (the compute).
    cycles: u64,
}

/// `rollout` with the number of simulated cycles.
fn rollout_n(world: World, ag: &Agent, o: &Obs, first: Action) -> (f64, u64) {
    let mut a = clone_agent(ag);
    let mut sim = GraphSim { w: world, atp: o.atp, node: o.node, carrying: o.carrying, income: 0.0, spent: 0.0, t: o.t,
        out: Life { ledger_ok: true, ..Default::default() }, inspected: None, harvested: None, dead: false };
    effect(&mut sim, first);
    while sim.cycle(&mut a).is_some() {}
    (sim.out.surv as f64, (sim.t - o.t) as u64 + 1)
}

/// B10S (racing = false) or B10R (racing = true) on the same 32 maps per decision.
fn act(base: &mut Agent, o: &Obs, u: &mut stand::Uniforms, st: &mut Stats, racing: bool) -> Action {
    let snap = clone_agent(base);
    let a9 = base.act(o);
    if base.fam == Family::Bridge || base.explored() {
        return a9;
    }
    let mut pre = snap;
    pre.observe(o);
    let mut cands = vec![a9];
    let mut add = |c: Action| {
        if !cands.contains(&c) {
            cands.push(c);
        }
    };
    for &j in o.neigh {
        add(Action::Move(j));
    }
    add(Action::Idle);
    if let Some((kind, ready)) = o.src {
        if ready && pre.toxic[kind] != Some(true) {
            add(Action::Harvest);
        }
        add(Action::Inspect);
        if pre.toxic[kind] == Some(false) && !o.cult && o.atp > CULT {
            add(Action::Cultivate);
        }
    }
    st.decisions += 1;
    let worlds: Vec<World> = (0..K).map(|_| sample_world(&pre, o.t, u)).collect();
    st.edge_ok &= worlds.iter().all(|w| w.adj.iter().map(|l| l.len()).sum::<usize>() == 2 * (N - 1 + EXTRA));
    let agents: Vec<Agent> = cands.iter().enumerate().map(|(ci, &c)| if ci == 0 { clone_agent(base) } else {
        let mut a = clone_agent(&pre);
        apply_choice(&mut a, o, c);
        a
    }).collect();
    let score = |ci: usize, k: usize, st: &mut Stats| {
        let (s, n) = rollout_n(worlds[k].clone(), &agents[ci], o, cands[ci]);
        st.cycles += n;
        s
    };
    // Own action and every candidate on the first K1 (racing) or all K maps.
    let first = if racing { K1 } else { K };
    let mut sc: Vec<Vec<f64>> = (0..cands.len()).map(|ci| (0..first).map(|k| score(ci, k, st)).collect()).collect();
    let mut alive: Vec<bool> = vec![true; cands.len()];
    if racing {
        for ci in 1..cands.len() {
            let m = (0..K1).map(|k| sc[ci][k] - sc[0][k]).sum::<f64>() / K1 as f64;
            alive[ci] = m > 0.0;
        }
        if alive.iter().skip(1).any(|x| *x) {
            for k in K1..K {
                let s0 = score(0, k, st);
                sc[0].push(s0);
            }
            for ci in 1..cands.len() {
                if alive[ci] {
                    for k in K1..K {
                        let s = score(ci, k, st);
                        sc[ci].push(s);
                    }
                }
            }
        }
    }
    let kk = K as f64;
    let mut best: Option<(f64, usize)> = None;
    for ci in 1..cands.len() {
        if !alive[ci] || sc[ci].len() < K {
            continue;
        }
        let d: Vec<f64> = (0..K).map(|k| sc[ci][k] - sc[0][k]).collect();
        let m = d.iter().sum::<f64>() / kk;
        let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (kk - 1.0);
        if m >= MARGIN && m >= 2.0 * (var / kk).sqrt() && best.map_or(true, |b| m > b.0) {
            best = Some((m, ci));
        }
    }
    match best {
        Some((_, ci)) => {
            *base = clone_agent(&agents[ci]);
            st.overrides += 1;
            cands[ci]
        }
        None => a9,
    }
}

/// The B10R life of one territory: world, agent (B9 as base policy), sampler stream and decision counters.
struct B10Life {
    sim: GraphSim,
    agent: Agent,
    u: stand::Uniforms,
    st: Stats,
}

impl B10Life {
    fn new(world: &World, agent_label: &str, sampler_label: &str) -> B10Life {
        let mut agent = nrgraph_agent(Family::Toxic, agent_label);
        let sim = GraphSim::new(world, &mut agent);
        let u = stand::Uniforms::new(stand::seed_of(sampler_label));
        B10Life { sim, agent, u, st: Stats { edge_ok: true, ..Default::default() } }
    }

    /// One cycle; the action, or None when the life ended at the base cost.
    fn cycle(&mut self) -> Option<Action> {
        let (u, st) = (&mut self.u, &mut self.st);
        step(&mut self.sim, &mut self.agent, &mut |ag: &mut Agent, o: &Obs, _w: &World| act(ag, o, u, st, true))
    }
}

/// The whole B10R life (the stand reference).
fn b10r_life(world: &World, agent_label: &str, sampler_label: &str) -> (Life, Stats) {
    let mut l = B10Life::new(world, agent_label, sampler_label);
    while l.cycle().is_some() {}
    (l.sim.out, l.st)
}
