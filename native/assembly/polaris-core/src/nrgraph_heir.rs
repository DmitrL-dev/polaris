// NRGRAPH6 addon (include! after rgraph_core.rs and nrgraph_v5/tools/rgraph_open.rs): the lineage of RGRAPH28 in the
// open world, one cycle per call. Generation 1 lives naive; generation 2 is the HR heir (the parent's final snapshot,
// and a refuted inherited "safe" resets an inherited "poisonous" to the template, once). Every mind is B9E with the
// inspection blind. `heir_world` and the `HeirLife` loop are the `gen_world` and `gen_life` of
// rgraph_v28/tools/rgraph28.rs with the label as a parameter (checked against the sealed RGRAPH28 means).

/// The world of generation g (1 or 2) of lineage k: the same map and laws; the poison switches kind with p 0.2.
fn heir_world(label: &str, k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(label, k, &format!("{label}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{label}|switch|{k}")));
        if u.next() < 0.2 {
            w.toxic = w.toxic.map(|x| 1 - x);
            switched = true;
        }
    }
    (w, switched)
}

/// A B9E life with the inspection blind, one cycle per call; `refute` as in RGRAPH28 HR.
struct HeirLife {
    sim: GraphSim,
    agent: Agent,
    p: [bool; 2],
    refute: bool,
    inherited: bool,
    reset_done: bool,
}

impl HeirLife {
    fn new(world: &World, agent_label: &str, inherit: Option<Inherit>, refute: bool) -> HeirLife {
        let mut agent = nrgraph_agent(Family::Seasons, agent_label);
        agent.calibrated = true;
        let inherited = inherit.is_some();
        agent.inherit = inherit;
        let sim = GraphSim::new(world, &mut agent);
        HeirLife { sim, agent, p: [false; 2], refute, inherited, reset_done: false }
    }

    /// One cycle; None when the life is over (or ended at the base cost).
    fn cycle(&mut self) -> Option<Action> {
        let (p, reset_done, refute, inherited) = (&mut self.p, &mut self.reset_done, self.refute, self.inherited);
        step(&mut self.sim, &mut self.agent, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
            if refute && inherited && !*reset_done {
                if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
                    if got < 0.0 && ag.toxic[kind] == Some(false) {
                        if ag.toxic[1 - kind] == Some(true) {
                            ag.toxic[1 - kind] = Some(false);
                        }
                        *reset_done = true;
                    }
                }
            }
            let o = experience(p, ag, o);
            ag.act(&o)
        })
    }
}

/// The agent label of generation g of lineage k.
fn heir_label(label: &str, k: usize, g: usize) -> String {
    format!("{label}|{k}|g{g}")
}

/// The whole life of generation g (1 naive; 2 the heir of generation 1, HR if `refute`, H otherwise), with the
/// snapshot it leaves.
fn heir_stand(label: &str, k: usize, g: usize, refute: bool) -> (Life, Inherit) {
    let (w1, _) = heir_world(label, k, 1);
    let mut l1 = HeirLife::new(&w1, &heir_label(label, k, 1), None, false);
    while l1.cycle().is_some() {}
    if g == 1 {
        return (l1.sim.out, l1.agent.snapshot());
    }
    let (w2, _) = heir_world(label, k, 2);
    let mut l2 = HeirLife::new(&w2, &heir_label(label, k, 2), Some(l1.agent.snapshot()), refute);
    while l2.cycle().is_some() {}
    (l2.sim.out, l2.agent.snapshot())
}

/// Generation 2 with no inheritance (the naive control).
fn heir_naive(label: &str, k: usize) -> Life {
    let (w2, _) = heir_world(label, k, 2);
    let mut l = HeirLife::new(&w2, &heir_label(label, k, 2), None, false);
    while l.cycle().is_some() {}
    l.sim.out
}
