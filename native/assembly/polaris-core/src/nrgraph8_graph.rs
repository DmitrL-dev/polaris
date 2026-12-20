//! NRGRAPH8: the lineage with culture (the RGRAPH31 filter heir) inside the core. `nrgraph_core_f.rs`,
//! `nrgraph_stand.rs`, `nrgraph_open_f.rs`, `nrgraph_filter.rs` and `nrgraph_fheir.rs` are byte-exact copies of
//! `rgraph_v31/tools/rgraph_core_f.rs`, `resident_challenge_v2/tools/stand.rs`, `rgraph_v31/tools/rgraph_open_f.rs`,
//! `nrgraph_v8/tools/rgraph_filter.rs` and `nrgraph_v8/tools/rgraph_fheir.rs`; the resident sees only the narrow
//! interface below, the one of NRGRAPH6 (`nrgraph6_graph.rs`).
#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_assignments, clippy::all)]

#[path = "nrgraph_stand.rs"]
mod stand;

include!("nrgraph_core_f.rs");
include!("nrgraph_open_f.rs");
include!("nrgraph_filter.rs");
include!("nrgraph_fheir.rs");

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

/// What a child inherits: the parent's final snapshot and its filter (opaque to the resident).
pub(super) struct Heritage(Inherit, Filter);

/// The graph life of one generation: its world of the lineage and its mind (the parent, or the filter heir with the
/// culture).
pub(super) struct GraphLife {
    life: FHeirLife,
}

impl GraphLife {
    pub(super) fn birth(label: &str, index: usize, generation: usize, heritage: Option<&Heritage>) -> GraphLife {
        let (w, _) = fheir_world(label, index, generation);
        let al = fheir_label(label, index, generation);
        let life = match heritage {
            None => FHeirLife::parent(&w, &al),
            Some(h) => FHeirLife::heir(&w, &al, h.0.clone(), child_filter(&h.1, CULTURE.0, CULTURE.1)),
        };
        GraphLife { life }
    }

    /// The snapshot and the filter this life leaves to a child.
    pub(super) fn heritage(&self) -> Heritage {
        Heritage(self.life.agent.snapshot(), self.life.f)
    }

    fn view(&self, action: String) -> GraphStep {
        let s = &self.life.sim;
        let o = &s.out;
        GraphStep { action, atp: s.atp, dead: s.dead, trace: o.trace, node: s.node, harvests: o.harvests,
            toxic_harvests: o.toxic_harvests, inspects: o.inspects, cultivations: o.cultivations, moves: o.moves,
            decisions: s.t as u32, overrides: u32::from(self.life.heir) }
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

/// The stand heritage of a generation (its parent's final snapshot and filter in the stand lineage), None for
/// generation 1.
pub(super) fn stand_heritage(label: &str, index: usize, generation: usize) -> Option<Heritage> {
    if generation == 1 {
        return None;
    }
    let (_, s, f) = fheir_stand(label, index, 1, CULTURE);
    Some(Heritage(s, f))
}

/// The stand's own life of that generation in the stand lineage: (survival, trace, harvests, cultivations).
pub(super) fn stand_life(label: &str, index: usize, generation: usize) -> (usize, u64, u32, u32) {
    let l = fheir_stand(label, index, generation, CULTURE).0;
    (l.surv, l.trace, l.harvests, l.cultivations)
}
