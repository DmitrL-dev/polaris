// NRGRAPH7 addon: a copy of nrgraph_v4/tools/rgraph_pair.rs with agnostic members (internal family G1, unknown poison
// beliefs after the reset, no "exactly one" coupling; calibrated, as RGRAPH33) and `life2_agn` (the core `life2` with
// that reset, RGRAPH33) for the twin; nothing else changed. The NRGRAPH4 header follows.
// NRGRAPH4 addon (include! after rgraph_core.rs): the life of a pair, one half-cycle per call. `life2` charges both
// base costs at the start of cycle t, lets the agents act in the order (0, 1) for even t and (1, 0) for odd t, and
// merges their knowledge after the cycle (Com). A death at the base cost changes nothing the other agent sees in that
// cycle, so each agent's base cost can be charged at its own turn: a half-cycle is "this agent's base, then its
// action", and the merge closes the cycle. `PairLife` runs exactly this; the stand checks it equals `life2` bitwise.

/// The world of the pair on territory k.
fn pair_world(label: &str, k: usize) -> World {
    World::gen_p(label, Family::Toxic, k)
}

/// The two agnostic B9A minds (eta 0.25, expected need per agent of the pair, calibrated).
fn pair_agents(label: &str, k: usize) -> [Agent; 2] {
    let mk = |j: usize| {
        let mut a = nrgraph_agent(Family::Big, &format!("{label}|{k}|agent{j}"));
        a.n_agents = 2.0;
        a.calibrated = true;
        a
    };
    [mk(0), mk(1)]
}

/// The incremental `life2` (Com or Ind): one half-cycle per `half` call.
struct PairLife {
    w: World,
    ag: [Agent; 2],
    coop: Coop,
    node: [usize; 2],
    atp: [f64; 2],
    income: [f64; 2],
    spent: [f64; 2],
    alive: [bool; 2],
    out: [Life; 2],
    inspected: [Option<(usize, bool)>; 2],
    harvested: [Option<f64>; 2],
    /// The cycle and the position in its order of the next half-cycle.
    t: usize,
    slot: usize,
    done: bool,
}

impl PairLife {
    fn birth(world: &World, ag: [Agent; 2], coop: Coop) -> PairLife {
        assert!(coop != Coop::Claim, "PairLife supports Com and Ind");
        let w = world.clone();
        let mut ag = ag;
        for a in ag.iter_mut() {
            a.reset(&w);
            a.toxic = [None; 2];
        }
        let node = [0usize, farthest(&w)];
        let mut p = PairLife { w, ag, coop, node, atp: [START; 2], income: [0.0; 2], spent: [0.0; 2], alive: [true; 2],
            out: [Life { ledger_ok: true, trace: 0xcbf29ce484222325, ..Default::default() }; 2], inspected: [None; 2],
            harvested: [None; 2], t: 1, slot: 0, done: false };
        p.settle();
        p
    }

    fn order(&self) -> [usize; 2] {
        if self.t % 2 == 0 { [0, 1] } else { [1, 0] }
    }

    /// Moves the pointer past the half-cycles of dead agents, closing each cycle it passes with the merge.
    fn settle(&mut self) {
        loop {
            if self.done {
                return;
            }
            if self.slot == 2 {
                if self.coop != Coop::Ind {
                    let (x, y) = self.ag.split_at_mut(1);
                    merge(&mut x[0], &mut y[0]);
                }
                if (!self.alive[0] && !self.alive[1]) || self.t == H {
                    self.done = true;
                    return;
                }
                self.t += 1;
                self.slot = 0;
            }
            if self.alive[self.order()[self.slot]] {
                return;
            }
            self.slot += 1;
        }
    }

    /// The agent whose half-cycle is next, None when the pair's life is over.
    fn next(&self) -> Option<usize> {
        if self.done { None } else { Some(self.order()[self.slot]) }
    }

    /// One half-cycle: the agent's base cost, then (if it lives) its action; the statements of `life2`.
    /// Returns the agent and its action (None: dead at the base cost).
    fn half(&mut self) -> Option<(usize, Option<Action>)> {
        let j = self.next()?;
        let t = self.t;
        self.atp[j] -= BASE;
        self.spent[j] += BASE;
        let act = if self.atp[j] <= 0.0 {
            self.alive[j] = false;
            self.out[j].surv = t - 1;
            None
        } else {
            let w = &mut self.w;
            let nd = self.node[j];
            let here = w.at[nd].map(|s| (w.src[s].kind, t >= w.src[s].ready_at));
            let adj_now = w.adj[nd].clone();
            let o = Obs { t, node: nd, neigh: &adj_now, broken_to: None, src: here, cult: w.at[nd].map_or(false, |s| w.src[s].cultivated),
                atp: self.atp[j], carrying: false, inspected: self.inspected[j].take(), harvested: self.harvested[j].take(), oracle: None };
            let a = self.ag[j].act(&o);
            self.out[j].trace = mix(self.out[j].trace, match a {
                Action::Move(x) => 100 + x as u64,
                Action::Harvest => 1,
                Action::Inspect => 2,
                Action::Repair => 4,
                Action::Cultivate => 5,
                Action::Idle => 3,
            });
            match a {
                Action::Move(x) if w.adj[nd].contains(&x) => {
                    self.atp[j] -= MOVE;
                    self.spent[j] += MOVE;
                    self.node[j] = x;
                    self.out[j].moves += 1;
                }
                Action::Move(_) => self.out[j].viol += 1,
                Action::Harvest => {
                    if let Some(s) = w.at[nd] {
                        if t >= w.src[s].ready_at {
                            let kind = w.src[s].kind;
                            if w.toxic == Some(kind) {
                                self.atp[j] -= TOXIC;
                                self.spent[j] += TOXIC;
                                self.harvested[j] = Some(-TOXIC);
                                self.out[j].toxic_harvests += 1;
                            } else {
                                let got = YIELD.min(CAP - self.atp[j]);
                                self.atp[j] += got;
                                self.income[j] += got;
                                self.harvested[j] = Some(YIELD);
                            }
                            let rr = w.r[kind];
                            w.src[s].ready_at = t + if w.src[s].cultivated { ((rr + 1) / 2) as usize } else { rr as usize };
                            self.out[j].harvests += 1;
                        }
                    }
                }
                Action::Inspect => {
                    self.atp[j] -= INSPECT;
                    self.spent[j] += INSPECT;
                    self.out[j].inspects += 1;
                    if let Some(s) = w.at[nd] {
                        self.inspected[j] = Some((w.src[s].ready_at.saturating_sub(t), w.toxic == Some(w.src[s].kind)));
                    }
                }
                Action::Repair => {
                    self.atp[j] -= REPAIR;
                    self.spent[j] += REPAIR;
                }
                Action::Cultivate => {
                    self.atp[j] -= CULT;
                    self.spent[j] += CULT;
                    self.out[j].cultivations += 1;
                    if let Some(s) = w.at[nd] {
                        w.src[s].cultivated = true;
                    }
                }
                Action::Idle => {}
            }
            if self.atp[j] <= 0.0 {
                self.alive[j] = false;
                self.out[j].surv = t - 1;
            } else {
                self.out[j].surv = t;
            }
            Some(a)
        };
        self.slot += 1;
        self.settle();
        Some((j, act))
    }

    /// Both lives as `life2` returns them (the ledger closed at the end).
    fn lives(&self) -> [Life; 2] {
        let mut out = self.out;
        for j in 0..2 {
            out[j].ledger_ok = (START + self.income[j] - self.spent[j] - self.atp[j]).abs() < 1e-9;
        }
        out
    }
}

/// The stand pair on territory k, lived by half-cycles to the end.
fn stand_pair(label: &str, k: usize, coop: Coop) -> [Life; 2] {
    let mut p = PairLife::birth(&pair_world(label, k), pair_agents(label, k), coop);
    while p.half().is_some() {}
    p.lives()
}

/// RGRAPH33: the core `life2` (byte copy) with `agn`: an agnostic agent gets unknown poison beliefs after its reset.
fn life2_agn(world: &World, ag: &mut [Agent; 2], coop: Coop, agn: bool) -> [Life; 2] {
    let mut w = world.clone();
    for a in ag.iter_mut() {
        a.reset(&w);
        if agn {
            a.toxic = [None; 2];
        }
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
                            if w.toxic == Some(kind) {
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
                        inspected[j] = Some((w.src[s].ready_at.saturating_sub(t), w.toxic == Some(w.src[s].kind)));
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
