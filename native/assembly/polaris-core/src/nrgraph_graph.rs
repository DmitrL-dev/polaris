//! NRGRAPH1: the stand's graph world, agent and incremental life inside the core. `nrgraph_core.rs` and
//! `nrgraph_stand.rs` are byte-exact copies of `nrgraph_v1/tools/rgraph_core.rs` and
//! `resident_challenge_v2/tools/stand.rs`; the resident sees only the narrow interface below.
#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_assignments, clippy::all)]

#[path = "nrgraph_stand.rs"]
mod stand;

include!("nrgraph_core.rs");

/// One cycle as the resident records it.
pub(super) struct GraphStep {
    pub(super) action: String,
    pub(super) atp: f64,
    pub(super) dead: bool,
    pub(super) trace: u64,
    pub(super) node: usize,
    pub(super) harvests: u32,
    pub(super) toxic_harvests: u32,
    pub(super) inspects: u32,
    pub(super) cultivations: u32,
    pub(super) moves: u32,
}

/// The graph life of one resident: the world of G2 at a fixed index and the NRGRAPH1 agent, one cycle per call.
pub(super) struct GraphLife {
    sim: GraphSim,
    agent: Agent,
}

impl GraphLife {
    pub(super) fn birth(label: &str, index: usize) -> GraphLife {
        let w = World::gen_p(label, Family::Toxic, index);
        let mut agent = nrgraph_agent(Family::Toxic, label);
        let sim = GraphSim::new(&w, &mut agent);
        GraphLife { sim, agent }
    }

    fn view(&self, action: String) -> GraphStep {
        let o = &self.sim.out;
        GraphStep { action, atp: self.sim.atp, dead: self.sim.dead, trace: o.trace, node: self.sim.node, harvests: o.harvests,
            toxic_harvests: o.toxic_harvests, inspects: o.inspects, cultivations: o.cultivations, moves: o.moves }
    }

    /// One cycle; `DeadAtBase` when the life ended at the base cost.
    pub(super) fn cycle(&mut self) -> GraphStep {
        match self.sim.cycle(&mut self.agent) {
            Some(a) => self.view(format!("{a:?}")),
            None => self.view("DeadAtBase".into()),
        }
    }

    pub(super) fn atp(&self) -> f64 {
        self.sim.atp
    }

    pub(super) fn dead(&self) -> bool {
        self.sim.dead
    }

    pub(super) fn t(&self) -> usize {
        self.sim.t
    }

    pub(super) fn surv(&self) -> usize {
        self.sim.out.surv
    }

    pub(super) fn now(&self) -> GraphStep {
        self.view("None".into())
    }
}

/// The stand's own `life` on the same world and agent: (survival, trace).
pub(super) fn stand_life(label: &str, index: usize) -> (usize, u64, u32, u32) {
    let w = World::gen_p(label, Family::Toxic, index);
    let l = life(&w, &mut nrgraph_agent(Family::Toxic, label));
    (l.surv, l.trace, l.harvests, l.cultivations)
}
