// NRGRAPH8 addon (include! after rgraph_v31/tools/rgraph_core_f.rs, rgraph_v31/tools/rgraph_open_f.rs and
// rgraph_filter.rs): the RGRAPH31 lineage, one cycle per call. Generation 1 is the B9E parent with a passive filter
// reading its raw observations (`parent_life`); generation 2 is the filter heir (`filter_life`): the parent's final
// snapshot and the RGRAPH31 child filter (the parent's posterior through the transition; the sensor template plus
// the parent's dossier plus a pooled dossier). The culture is the population knowledge RGRAPH31 learned on 2048
// training lineages (out ca4165ac); RGRAPH35R: a lineage of two or three generations cannot learn the witness from its
// own dossier. `fheir_world` is `gen_world` with the label as a parameter.

/// The culture: the transition (h 0.2, both kinds flip together) and the pooled sensor dossier (0 false alarms,
/// 6620 correct "safe", 5002 misses, 0 correct "poisonous") learned by RGRAPH31.
const CULTURE: (Trans, [u32; 4]) = (Trans { h: 0.2, w: [0.0, 0.0, 1.0] }, [0, 6620, 5002, 0]);
/// No culture: the cold transition and no pooled dossier (RGRAPH31 FC).
const NO_CULTURE: (Trans, [u32; 4]) = (COLD, [0; 4]);

/// The world of generation g (1 or 2) of lineage k: the same map and laws; the poison switches kind with p 0.2.
fn fheir_world(label: &str, k: usize, g: usize) -> (World, bool) {
    let mut w = open_world(label, k, &format!("{label}|poison|{k}"));
    let mut switched = false;
    if g == 2 {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{label}|switch|{k}")));
        if u.next() < P_SWITCH {
            w.toxic = w.toxic.map(|x| 1 - x);
            switched = true;
        }
    }
    (w, switched)
}

/// A life of the lineage, one cycle per call: the parent (B9E with a passive filter) or the filter heir.
struct FHeirLife {
    sim: GraphSim,
    agent: Agent,
    f: Filter,
    p: [bool; 2],
    heir: bool,
}

impl FHeirLife {
    /// The parent: `parent_life` of RGRAPH31.
    fn parent(world: &World, agent_label: &str) -> FHeirLife {
        let mut agent = nrgraph_agent(Family::Seasons, agent_label);
        agent.calibrated = true;
        let sim = GraphSim::new(world, &mut agent);
        FHeirLife { sim, agent, f: Filter::default(), p: [false; 2], heir: false }
    }

    /// The heir: `filter_life` of RGRAPH31 with the parent's snapshot and the child filter `f0`.
    fn heir(world: &World, agent_label: &str, inherit: Inherit, f0: Filter) -> FHeirLife {
        let mut agent = nrgraph_agent(Family::Seasons, agent_label);
        agent.calibrated = true;
        agent.inherit = Some(inherit);
        let sim = GraphSim::new(world, &mut agent);
        agent.filter_owned = true;
        FHeirLife { sim, agent, f: f0, p: [false; 2], heir: true }
    }

    /// One cycle; None when the life is over (or ended at the base cost).
    fn cycle(&mut self) -> Option<Action> {
        let (f, p, heir) = (&mut self.f, &mut self.p, self.heir);
        step(&mut self.sim, &mut self.agent, true, &mut |ag: &mut Agent, o: &Obs, _w: &World| {
            f.read(ag, o);
            if heir {
                f.apply(ag, o.src.map(|s| s.0));
                ag.act(o)
            } else {
                let o = experience(p, ag, o);
                ag.act(&o)
            }
        })
    }
}

/// The agent label of generation g of lineage k.
fn fheir_label(label: &str, k: usize, g: usize) -> String {
    format!("{label}|{k}|g{g}")
}

/// The whole life of generation g (1 the parent; 2 the filter heir of generation 1 with `culture`), with the
/// snapshot and the filter it leaves.
fn fheir_stand(label: &str, k: usize, g: usize, culture: (Trans, [u32; 4])) -> (Life, Inherit, Filter) {
    let (w1, _) = fheir_world(label, k, 1);
    let mut l1 = FHeirLife::parent(&w1, &fheir_label(label, k, 1));
    while l1.cycle().is_some() {}
    if g == 1 {
        return (l1.sim.out, l1.agent.snapshot(), l1.f);
    }
    let (w2, _) = fheir_world(label, k, 2);
    let mut l2 = FHeirLife::heir(&w2, &fheir_label(label, k, 2), l1.agent.snapshot(), child_filter(&l1.f, culture.0, culture.1));
    while l2.cycle().is_some() {}
    (l2.sim.out, l2.agent.snapshot(), l2.f)
}
