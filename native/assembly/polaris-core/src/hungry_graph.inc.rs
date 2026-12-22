// Unit tests only. Births in other graphs with slower food.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part { Full, NoDates, NoMap, NoPoisonMemory, NoMemory, NoHeritage, KnownPoison, InquiryV2, FreeCheck }

pub(super) struct Hungry { world: World, heritage: Heritage, label: String, index: usize }

impl Hungry {
    /// Food of both kinds regrows in at least `floor` ticks. The parent lives in the same world.
    pub(super) fn new(label: &str, index: usize, floor: u32) -> Self {
        let mut world = a1_world(label, index);
        world.r = world.r.map(|r| r.max(floor));
        world.r2 = world.r2.map(|r| r.max(floor));
        let mut parent = ParentLife::new(&world, &format!("{label}|{index}|g1"));
        while parent.cycle().is_some() {}
        Hungry { heritage: Heritage(parent.agent.snapshot(), parent.f), world, label: label.into(), index }
    }
    pub(super) fn birth(&self, part: Part) -> GraphLife {
        let mut child = A1Life::new(&self.world, &self.label, self.index, self.heritage.0.clone(), &self.heritage.1);
        child.tp = usize::MAX / 4; // swaps come from the caller's draws
        if part == Part::NoHeritage {
            child.agent.wipe();
            child.agent.lo = [RMIN; 2];
            child.agent.hi = [RMAX; 2];
            child.hm.b = [TEMPLATE.map(|v| v / 4.0); 4];
        }
        if matches!(part, Part::NoMap | Part::NoMemory) { child.agent.memory = false; }
        let mut g = GraphLife { life: GenMind::Child(child), clock_v1: None, environment_v1: None, forecast_memory: None };
        g.set_lineage_flags([true, false, false]);
        if part == Part::InquiryV2 {
            let mut m = Box::new(motor_inquiry::Memory::forecast());
            m.set_priced();
            g.forecast_memory = Some(m);
        }
        g
    }
}
impl GraphLife {
    /// Applied after the environment draw and before the tick.
    pub(super) fn hungry_before_tick(&mut self, part: Part) {
        let GenMind::Child(c) = &mut self.life else { panic!("child only") };
        if part == Part::NoDates {
            for k in c.agent.srcs.iter_mut().flatten() { k.harvested = None; k.unready_seen = None; }
        }
        if matches!(part, Part::NoPoisonMemory | Part::NoMemory) {
            c.hm.b = [[0.0, 0.125, 0.125, 0.0]; 4];
        }
        // FreeCheck: the truth, but only while standing at a source.
        if part == Part::KnownPoison || part == Part::FreeCheck && c.sim.w.at[c.sim.node].is_some() {
            let x = usize::from(c.sim.w.tox[0]) + 2 * usize::from(c.sim.w.tox[1]);
            c.hm.b = std::array::from_fn(|_| std::array::from_fn(|i| if i == x { 0.25 } else { 0.0 }));
        }
    }
}

/// Exploratory. Can a planner that knows the whole world and all future swaps stay alive?
/// Beam search under the same prices and executor service; a failure is not a proof.
#[derive(Clone)]
struct Plan { atp: f64, node: usize, uses: u32, ready: [usize; KSRC], cult: [bool; KSRC] }
impl Hungry {
    pub(super) fn solvable(&self, draws: &[f64], last: usize) -> usize {
        const PER_NODE: usize = 24;
        let w = &self.world;
        let (mut tox, mut r) = (w.tox, w.r);
        let mut beam = vec![Plan { atp: START, node: 0, uses: 0, ready: [0; KSRC], cult: [false; KSRC] }];
        for t in 1..=last {
            if draws[t - 1] < 1.0 / 200.0 { tox.swap(0, 1); }
            if t == w.t_switch { r = w.r2; }
            let mut next: Vec<Vec<Plan>> = vec![Vec::new(); N];
            for p in &beam {
                let mut p = p.clone();
                p.atp -= BASE;
                if p.atp <= 0.0 { continue; }
                if p.uses == super::port::SERVICE {
                    p.atp -= 2.0;
                    p.uses = 0;
                    if p.atp > 0.0 { next[p.node].push(p); }
                    continue;
                }
                next[p.node].push(p.clone());
                p.uses += 1;
                for &to in &w.adj[p.node] {
                    let mut q = p.clone();
                    q.atp -= MOVE;
                    q.node = to;
                    if q.atp > 0.0 { next[to].push(q); }
                }
                if let Some(s) = w.at[p.node] {
                    let k = w.src[s].kind;
                    if t >= p.ready[s] && !tox[k] {
                        let mut q = p.clone();
                        q.atp = (q.atp + YIELD).min(CAP);
                        q.ready[s] = t + if q.cult[s] { (r[k] as usize + 1) / 2 } else { r[k] as usize };
                        next[q.node].push(q);
                    }
                    if !p.cult[s] && p.atp > CULT {
                        let mut q = p;
                        q.atp -= CULT;
                        q.cult[s] = true;
                        next[q.node].push(q);
                    }
                }
            }
            for list in &mut next {
                let score = |p: &Plan| p.atp + 5.0 * p.cult.iter().filter(|c| **c).count() as f64;
                list.sort_by(|a, b| score(b).total_cmp(&score(a)));
                list.dedup_by(|a, b| a.atp == b.atp && a.uses == b.uses && a.ready == b.ready && a.cult == b.cult);
                list.truncate(PER_NODE);
            }
            beam = next.into_iter().flatten().collect();
            if beam.is_empty() { return t - 1; }
        }
        last
    }
}
impl GraphLife {
    pub(super) fn hungry_survive(&mut self, set: u8) {
        let GenMind::Child(c) = &mut self.life else { panic!("child only") };
        c.agent.survive = set;
    }
    /// target, belief about poison, and for each source: node, kind, poisonous, ticks to ripe, cultivated, known, distance on the known map.
    pub(super) fn autopsy(&self) -> String {
        let GenMind::Child(c) = &self.life else { panic!("child only") };
        let (d, _) = c.agent.bfs(c.sim.node, &c.agent.adj);
        let (dw, _) = c.agent.bfs(c.sim.node, &c.sim.w.adj);
        let s: Vec<String> = c.sim.w.src.iter().map(|s| format!("{}:{}:{}:{}:{}:{}:{}:{}", s.node, s.kind, u8::from(c.sim.w.tox[s.kind]),
            s.ready_at.saturating_sub(c.sim.t), u8::from(s.cultivated), u8::from(c.agent.srcs[s.node].is_some()), d[s.node].min(99), dw[s.node])).collect();
        format!("{:?}\t{:.3},{:.3}\t{}", c.agent.target, c.agent.ptox[0], c.agent.ptox[1], s.join(" "))
    }
}
