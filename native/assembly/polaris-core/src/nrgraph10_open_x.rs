// X3FIX1 namespace: a copy of rgraph_v31/tools/rgraph_open_f.rs with the world's poison as a mask `tox: [bool; 2]`
// (round 13 audit, 3): every `w.toxic == Some(k)` reads `w.tox[k]`, the generators build the mask from the same draws
// (`tox_of`), so worlds X0-X2 are unchanged. The original header follows.
// RGRAPH31 namespace: a copy of nrgraph_v5/tools/rgraph_open.rs whose clone_agent also copies the filter hooks of
// rgraph_core_f.rs; nothing else changed. The original header follows.
// NRGRAPH5 addon (include! after rgraph_core.rs): the open world of RGRAPH24 block B and its minds. Lines 14-462
// (K and MARGIN through `b10s_act`), `learned_poison` and `experience` are byte copies of
// rgraph_v24/tools/rgraph24.rs (checked by diff); `OpenLife` below runs the RGRAPH24 `life24` loop one cycle per call
// in a world with an inspection blind to the poison.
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
        after_explore: a.after_explore, expected_need: a.expected_need, n_agents: a.n_agents, eta: a.eta,
        ptox: a.ptox, filter_owned: a.filter_owned, no_tox_inspect: a.no_tox_inspect, two_leg: a.two_leg, belief_cult: a.belief_cult, safe_frac: a.safe_frac, survive: a.survive }
}

/// The effect of action `a` in cycle `sim.t` (the base cost already paid): the action half of `GraphSim::cycle`.
fn effect(sim: &mut GraphSim, a: Action, blind: bool) {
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
                    if w.tox[kind] {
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
                sim.inspected = Some((w.src[s].ready_at.saturating_sub(t), !blind && w.tox[w.src[s].kind]));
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
fn step(sim: &mut GraphSim, agent: &mut Agent, blind: bool, policy: &mut dyn FnMut(&mut Agent, &Obs, &World) -> Action) -> Option<Action> {
    step_until(sim,agent,blind,policy,H)
}
fn step_until(sim: &mut GraphSim, agent: &mut Agent, blind: bool, policy: &mut dyn FnMut(&mut Agent, &Obs, &World) -> Action,end:usize) -> Option<Action> {
    step_until_transition(sim,agent,blind,policy,end,&mut |_,_|Ok(())).expect("infallible legacy clock transition")
}
fn step_until_transition(sim: &mut GraphSim, agent: &mut Agent, blind: bool,
    policy: &mut dyn FnMut(&mut Agent, &Obs, &World) -> Action,end:usize,
    transition:&mut dyn FnMut(&mut World,usize)->Result<(),String>) -> Result<Option<Action>,String> {
    if sim.dead || sim.t >= end {
        return Ok(None);
    }
    let next=sim.t.checked_add(1).ok_or("physical clock overflow")?;
    transition(&mut sim.w,next)?;
    sim.t=next;
    let t = sim.t;
    if sim.w.fam == Family::Seasons && t == sim.w.t_switch {
        sim.w.r = sim.w.r2;
    }
    sim.atp -= BASE;
    sim.spent += BASE;
    if sim.atp <= 0.0 {
        sim.out.surv = t - 1;
        sim.dead = true;
        return Ok(None);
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
    effect(sim, a, blind);
    Ok(Some(a))
}

/// A map consistent with what the agent has seen (non-bridge families): visited adjacency kept, unseen nodes attached
/// to a lower-index open node (the recursive tree), the unrevealed extra edges among open nodes, the missing sources
/// on random open nodes, laws uniform in the agent's intervals, unknown poison and season switch drawn; with `belief`
/// a poison the agent learned outside its family template is kept (RGRAPH24).
fn sample_world(ag: &Agent, t: usize, u: &mut stand::Uniforms, belief: bool) -> World {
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
    let tox = tox_of(if ag.fam == Family::Toxic {
        match ag.toxic {
            [Some(true), _] | [_, Some(false)] => Some(0),
            [Some(false), _] | [_, Some(true)] => Some(1),
            _ => Some(pick(u, 2)),
        }
    } else if belief {
        learned_poison(ag)
    } else {
        None
    });
    let (mut r2, mut t_switch) = (r, 0);
    if ag.fam == Family::Seasons {
        r2 = [RMIN + pick(u, (RMAX - RMIN + 1) as usize) as u32, RMIN + pick(u, (RMAX - RMIN + 1) as usize) as u32];
        let ts = 150 + pick(u, 101);
        t_switch = if ts > t { ts } else { 0 };
    }
    World { fam: ag.fam, adj, broken: None, plank: None, src, at, r, r2, t_switch, tox }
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
    effect(&mut sim, first, false);
    while sim.cycle(&mut a).is_some() {}
    sim.out.surv as f64
}



#[derive(Default, Clone, Copy)]
struct Stats {
    decisions: u32,
    overrides: u32,
    edge_ok: bool,
}

/// A G4 map consistent with what the agent has seen: per part (near 0..NEAR with 6 extra edges, far NEAR..N with 2),
/// unseen nodes hang on a lower-index open node of their part (a fresh recursive tree for an unseen far part), the
/// unrevealed extra edges among open nodes of the part; the broken edge as seen (else from an unvisited near node to a
/// random far node); the plank as known, carried, or on an unvisited near node; the missing sources 2 far / 4 near
/// with the kinds still missing, shuffled; laws uniform in the agent's intervals; with `belief` the learned poison.
fn sample_bridge(ag: &Agent, carrying: bool, u: &mut stand::Uniforms, belief: bool) -> World {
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
    let repaired = known.iter().any(|&(a, b)| (a < NEAR) != (b < NEAR));
    for (lo, hi, extra_total) in [(0usize, NEAR, 6usize), (NEAR, N, 2)] {
        let open: Vec<usize> = (lo..hi).filter(|&v| !ag.visited[v]).collect();
        let mut placed: Vec<usize> = (lo..hi).filter(|&v| ag.seen[v] && !ag.visited[v]).collect();
        for x in (lo..hi).filter(|&v| !ag.seen[v]) {
            let lower: Vec<usize> = placed.iter().copied().filter(|&p| p < x).collect();
            let pool = if lower.is_empty() { placed.clone() } else { lower };
            if !pool.is_empty() {
                let p = pool[pick(u, pool.len())];
                adj[x].push(p);
                adj[p].push(x);
            }
            placed.push(x);
        }
        let kn = known.iter().filter(|&&(a, b)| a >= lo && a < hi && b >= lo && b < hi).count();
        let seen_n = (lo..hi).filter(|&v| ag.seen[v]).count();
        let revealed = if seen_n == 0 { 0 } else { kn.saturating_sub(seen_n - 1) };
        let mut extra = extra_total.saturating_sub(revealed);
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
    }
    for l in adj.iter_mut() {
        l.sort_unstable();
    }
    let broken = if repaired {
        None
    } else if let Some(e) = ag.broken {
        Some(e)
    } else {
        let c: Vec<usize> = (0..NEAR).filter(|&v| !ag.visited[v]).collect();
        let a = if c.is_empty() { pick(u, NEAR) } else { c[pick(u, c.len())] };
        Some((a, NEAR + pick(u, N - NEAR)))
    };
    let plank = if repaired || carrying {
        None
    } else if let Some(p) = ag.plank_at {
        Some(p)
    } else {
        let c: Vec<usize> = (1..NEAR).filter(|&v| !ag.visited[v]).collect();
        if c.is_empty() { None } else { Some(c[pick(u, c.len())]) }
    };
    let law = |u: &mut stand::Uniforms, k: usize| ag.lo[k] + pick(u, (ag.hi[k].saturating_sub(ag.lo[k]) + 1) as usize) as u32;
    let r = [law(u, 0), law(u, 1)];
    let mut src = Vec::new();
    let mut left = [KSRC / 2; 2];
    let (mut kn_far, mut kn_near) = (0usize, 0usize);
    for v in 0..N {
        if let Some(k) = &ag.srcs[v] {
            left[k.kind] = left[k.kind].saturating_sub(1);
            if v >= NEAR { kn_far += 1 } else { kn_near += 1 }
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
    let mut kinds: Vec<usize> = std::iter::repeat(0).take(left[0]).chain(std::iter::repeat(1).take(left[1])).collect();
    for i in 0..kinds.len() {
        let j = i + pick(u, kinds.len() - i);
        kinds.swap(i, j);
    }
    let mut far: Vec<usize> = (NEAR..N).filter(|&v| !ag.visited[v]).collect();
    let mut near: Vec<usize> = (1..NEAR).filter(|&v| !ag.visited[v]).collect();
    let slots: Vec<bool> = std::iter::repeat(true).take(2usize.saturating_sub(kn_far)).chain(std::iter::repeat(false).take(4usize.saturating_sub(kn_near))).collect();
    for (i, &is_far) in slots.iter().enumerate() {
        let pool = if is_far { &mut far } else { &mut near };
        if pool.is_empty() || i >= kinds.len() {
            continue;
        }
        let node = pool.swap_remove(pick(u, pool.len()));
        src.push(Src { node, kind: kinds[i], ready_at: 0, cultivated: false });
    }
    let mut at = vec![None; N];
    for (s, x) in src.iter().enumerate() {
        at[x.node] = Some(s);
    }
    World { fam: Family::Bridge, adj, broken, plank, src, at, r, r2: r, t_switch: 0, tox: tox_of(if belief { learned_poison(ag) } else { None }) }
}

/// B10S with the G4 path: on G4 the rollout runs while not all sources are known, over `sample_bridge` maps, with a
/// Repair candidate; on G1–G3 it is the RGRAPH16 decision (checked).
fn b10s_act(base: &mut Agent, o: &Obs, u: &mut stand::Uniforms, st: &mut Stats, belief: bool) -> Action {
    let snap = clone_agent(base);
    let a9 = base.act(o);
    let bridge = base.fam == Family::Bridge;
    let unfinished = if bridge { base.srcs.iter().flatten().count() < KSRC } else { !base.explored() };
    if !unfinished {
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
    if bridge && o.carrying && o.broken_to.is_some() {
        add(Action::Repair);
    }
    st.decisions += 1;
    let worlds: Vec<World> = (0..K).map(|_| if bridge { sample_bridge(&pre, o.carrying, u, belief) } else { sample_world(&pre, o.t, u, belief) }).collect();
    let want = |w: &World| if bridge { 2 * (N - 2 + 6 + 2 + usize::from(w.broken.is_none())) } else { 2 * (N - 1 + EXTRA) };
    st.edge_ok &= worlds.iter().all(|w| w.adj.iter().map(|l| l.len()).sum::<usize>() == want(w));
    let kk = K as f64;
    let mut own: Vec<f64> = vec![];
    let mut best: Option<(f64, Action, Agent)> = None;
    for (ci, &c) in cands.iter().enumerate() {
        let ag0 = if ci == 0 {
            clone_agent(base)
        } else {
            let mut a = clone_agent(&pre);
            apply_choice(&mut a, o, c);
            a
        };
        let sc: Vec<f64> = worlds.iter().map(|w| rollout(w.clone(), &ag0, o, c)).collect();
        if ci == 0 {
            own = sc;
            continue;
        }
        let d: Vec<f64> = sc.iter().zip(&own).map(|(a, b)| a - b).collect();
        let m = d.iter().sum::<f64>() / kk;
        let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (kk - 1.0);
        if m >= MARGIN && m >= 2.0 * (var / kk).sqrt() && best.as_ref().map_or(true, |b| m > b.0) {
            best = Some((m, c, ag0));
        }
    }
    match best {
        Some((_, c, ag)) => {
            *base = ag;
            st.overrides += 1;
            c
        }
        None => a9,
    }
}

/// The kind the agent believes poisonous, if any: the learned exception to a family template without poison.
fn learned_poison(ag: &Agent) -> Option<usize> {
    match ag.toxic {
        [Some(true), _] => Some(0),
        [_, Some(true)] => Some(1),
        _ => None,
    }
}


/// Experience over testimony: a kind once harvested at -TOXIC stays poisonous whatever a later inspection reports.
fn experience<'a>(p: &mut [bool; 2], ag: &Agent, o: &Obs<'a>) -> Obs<'a> {
    if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
        if got < 0.0 {
            p[kind] = true;
        }
    }
    let mut inspected = o.inspected;
    if let (Some((rem, false)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
        if let Some(k) = &ag.srcs[pn] {
            if p[k.kind] {
                inspected = Some((rem, true));
            }
        }
    }
    Obs { inspected, ..*o }
}

/// The mind of an open-world life (RGRAPH24 block B arms).
#[derive(Clone, Copy, PartialEq)]
enum Mind {
    B9,
    B9C,
    B9E,
    B10SBE,
}

/// The believed family G3 (seasons) with a poison the template lacks; the inspection is blind to it (in `OpenLife`).
fn open_world(label: &str, k: usize, poison_seed: &str) -> World {
    let mut w = World::gen_p(label, Family::Seasons, k);
    let mut u = stand::Uniforms::new(stand::seed_of(poison_seed));
    w.tox = tox_of(Some(pick(&mut u, 2)));
    w
}

/// An open-world life, one cycle per call: the RGRAPH24 `life24` decision with the inspection blind (W worlds).
struct OpenLife {
    sim: GraphSim,
    agent: Agent,
    u: stand::Uniforms,
    st: Stats,
    p: [bool; 2],
    exp: bool,
    roll: bool,
}

impl OpenLife {
    fn new(world: &World, agent_label: &str, sampler_label: &str, mind: Mind) -> OpenLife {
        let mut agent = nrgraph_agent(Family::Seasons, agent_label);
        agent.calibrated = matches!(mind, Mind::B9C | Mind::B9E | Mind::B10SBE);
        let sim = GraphSim::new(world, &mut agent);
        OpenLife { sim, agent, u: stand::Uniforms::new(stand::seed_of(sampler_label)), st: Stats { edge_ok: true, ..Default::default() },
            p: [false; 2], exp: matches!(mind, Mind::B9E | Mind::B10SBE), roll: mind == Mind::B10SBE }
    }

    /// One cycle; None when the life is over (or ended at the base cost).
    fn cycle(&mut self) -> Option<Action> {
        let (p, u, st, exp, roll) = (&mut self.p, &mut self.u, &mut self.st, self.exp, self.roll);
        step(&mut self.sim, &mut self.agent, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
            let o = if exp { experience(p, ag, o) } else { Obs { ..*o } };
            if roll { b10s_act(ag, &o, u, st, true) } else { ag.act(&o) }
        })
    }
}

/// The whole stand life of a mind in an open world.
fn open_stand(world: &World, agent_label: &str, sampler_label: &str, mind: Mind) -> Life {
    let mut l = OpenLife::new(world, agent_label, sampler_label, mind);
    while l.cycle().is_some() {}
    l.sim.out
}
