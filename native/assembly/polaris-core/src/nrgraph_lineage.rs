// NRGRAPH3 addon (include! after rgraph_core.rs and rgraph_b10r.rs): the lineage. Generation 1 lives on
// World::gen_p(label, G2, k); each later generation on the same territory where the poison switches kind with
// probability 0.2 and each law is redrawn with probability 0.2 (the RGRAPH6 rule, stream "{label}|change|{k}|{g}").
// A child is a B10R life whose agent inherits the parent's final snapshot, calibrated (a believed-safe kind that
// poisons flips the belief).

const LIN_P_FLIP: f64 = 0.2;
const LIN_P_LAW: f64 = 0.2;

/// The world of generation g (1-based) of the lineage on territory k.
fn lineage_world(label: &str, k: usize, g: usize) -> World {
    let mut w = World::gen_p(label, Family::Toxic, k);
    for gg in 2..=g {
        let mut u = stand::Uniforms::new(stand::seed_of(&format!("{label}|change|{k}|{gg}")));
        if u.next() < LIN_P_FLIP {
            w.toxic = w.toxic.map(|x| 1 - x);
        }
        for kind in 0..2 {
            if u.next() < LIN_P_LAW {
                w.r[kind] = RMIN + pick(&mut u, (RMAX - RMIN + 1) as usize) as u32;
            } else {
                let _ = u.next();
            }
        }
    }
    w
}

/// The agent and sampler labels of generation g.
fn lineage_labels(g: usize) -> (String, String) {
    (format!("NRGRAPH3|lin|g{g}"), format!("NRGRAPH3|lin|g{g}|sampler"))
}

/// A B10R life born with an inheritance (None = a naive birth), calibrated.
fn b10_child(world: &World, agent_label: &str, sampler_label: &str, inherit: Option<Inherit>) -> B10Life {
    let mut agent = nrgraph_agent(Family::Toxic, agent_label);
    agent.calibrated = true;
    agent.inherit = inherit;
    let sim = GraphSim::new(world, &mut agent);
    let u = stand::Uniforms::new(stand::seed_of(sampler_label));
    B10Life { sim, agent, u, st: Stats { edge_ok: true, ..Default::default() } }
}

/// The stand lineage of `gens` generations on territory k: each generation's life and the snapshot it leaves.
fn stand_lineage(label: &str, k: usize, gens: usize) -> Vec<(Life, Inherit)> {
    let mut out: Vec<(Life, Inherit)> = Vec::new();
    for g in 1..=gens {
        let w = lineage_world(label, k, g);
        let (al, sl) = lineage_labels(g);
        let mut l = b10_child(&w, &al, &sl, out.last().map(|x| x.1.clone()));
        while l.cycle().is_some() {}
        out.push((l.sim.out, l.agent.snapshot()));
    }
    out
}

/// Generation g lived naive (no inheritance) on its own world: the control.
fn naive_generation(label: &str, k: usize, g: usize) -> Life {
    let w = lineage_world(label, k, g);
    let (al, sl) = lineage_labels(g);
    let mut l = b10_child(&w, &al, &sl, None);
    while l.cycle().is_some() {}
    l.sim.out
}
