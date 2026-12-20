//! NRGRAPH3: the stand's graph world, the B10R mind and the lineage inside the core. `nrgraph_core.rs`, `nrgraph_stand.rs`,
//! `nrgraph_b10r.rs` and `nrgraph_lineage.rs` are byte-exact copies of `nrgraph_v1/tools/rgraph_core.rs`,
//! `resident_challenge_v2/tools/stand.rs`, `nrgraph_v2/tools/rgraph_b10r.rs` and `nrgraph_v3/tools/rgraph_lineage.rs`; the
//! resident sees only the narrow interface below (as in NRGRAPH1/2).
#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_assignments, clippy::all)]

#[path = "nrgraph_stand.rs"]
mod stand;

include!("nrgraph_core.rs");
include!("nrgraph_b10r.rs");
include!("nrgraph_lineage.rs");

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

/// What a child inherits: the parent's final snapshot (opaque to the resident).
pub(super) struct Heritage(Inherit);

/// The graph life of one generation: its world of the lineage and the B10R mind, one cycle per call.
pub(super) struct GraphLife {
    life: B10Life,
}

impl GraphLife {
    pub(super) fn birth(label: &str, index: usize, generation: usize, heritage: Option<&Heritage>) -> GraphLife {
        let w = lineage_world(label, index, generation);
        let (al, sl) = lineage_labels(generation);
        GraphLife { life: b10_child(&w, &al, &sl, heritage.map(|h| h.0.clone())) }
    }

    /// The snapshot this life leaves to a child.
    pub(super) fn heritage(&self) -> Heritage {
        Heritage(self.life.agent.snapshot())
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

/// The stand heritage of a generation (its parent's final snapshot in the stand lineage), None for generation 1.
pub(super) fn stand_heritage(label: &str, index: usize, generation: usize) -> Option<Heritage> {
    if generation == 1 {
        return None;
    }
    stand_lineage(label, index, generation - 1).pop().map(|x| Heritage(x.1))
}

/// The stand's own life of that generation in the stand lineage: (survival, trace, harvests, cultivations).
pub(super) fn stand_life(label: &str, index: usize, generation: usize) -> (usize, u64, u32, u32) {
    let l = stand_lineage(label, index, generation).pop().expect("generation").0;
    (l.surv, l.trace, l.harvests, l.cultivations)
}
