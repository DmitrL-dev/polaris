//! NRGRAPH5: the open world (G3 with a poison the template lacks, an inspection blind to it) and the B10SBE mind inside
//! the core. `nrgraph_core.rs`, `nrgraph_stand.rs` and `nrgraph_open.rs` are byte-exact copies of
//! `nrgraph_v1/tools/rgraph_core.rs`, `resident_challenge_v2/tools/stand.rs` and `nrgraph_v5/tools/rgraph_open.rs`; the
//! resident sees only the narrow interface below, the one of NRGRAPH2 (`nrgraph2_graph.rs`).
#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_assignments, clippy::all)]

#[path = "nrgraph_stand.rs"]
mod stand;

include!("nrgraph_core.rs");
include!("nrgraph_open.rs");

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
    pub(super) decisions: u32,
    pub(super) overrides: u32,
}

/// The graph life of one resident: the open world at a fixed index and the B10SBE mind, one cycle per call.
pub(super) struct GraphLife {
    life: OpenLife,
}

impl GraphLife {
    pub(super) fn birth(label: &str, index: usize) -> GraphLife {
        let w = open_world(label, index, &format!("{label}|poison|{index}"));
        GraphLife { life: OpenLife::new(&w, &format!("{label}|{index}"), &format!("{label}|sampler|{index}"), Mind::B10SBE) }
    }

    fn view(&self, action: String) -> GraphStep {
        let s = &self.life.sim;
        let o = &s.out;
        GraphStep { action, atp: s.atp, dead: s.dead, trace: o.trace, node: s.node, harvests: o.harvests,
            toxic_harvests: o.toxic_harvests, inspects: o.inspects, cultivations: o.cultivations, moves: o.moves,
            decisions: self.life.st.decisions, overrides: self.life.st.overrides }
    }

    /// One cycle; `DeadAtBase` when the life ended at the base cost.
    pub(super) fn cycle(&mut self) -> GraphStep {
        match self.life.cycle() {
            Some(a) => self.view(format!("{a:?}")),
            None => self.view("DeadAtBase".into()),
        }
    }

    pub(super) fn atp(&self) -> f64 {
        self.life.sim.atp
    }

    pub(super) fn dead(&self) -> bool {
        self.life.sim.dead
    }

    pub(super) fn t(&self) -> usize {
        self.life.sim.t
    }

    pub(super) fn surv(&self) -> usize {
        self.life.sim.out.surv
    }

    pub(super) fn now(&self) -> GraphStep {
        self.view("None".into())
    }
}

/// The stand's own B10SBE life on the same territory: (survival, trace, harvests, cultivations).
pub(super) fn stand_life(label: &str, index: usize) -> (usize, u64, u32, u32) {
    let w = open_world(label, index, &format!("{label}|poison|{index}"));
    let l = open_stand(&w, &format!("{label}|{index}"), &format!("{label}|sampler|{index}"), Mind::B10SBE);
    (l.surv, l.trace, l.harvests, l.cultivations)
}
