//! NRGRAPH7: the stand's graph world and the pair of agnostic B9A minds with shared memory inside the core (a copy of
//! nrgraph4_graph.rs over the NRGRAPH7 addon). `nrgraph_core.rs`, `nrgraph_stand.rs` and `nrgraph_pair7.rs` are
//! byte-exact copies of `nrgraph_v1/tools/rgraph_core.rs`, `resident_challenge_v2/tools/stand.rs` and
//! `nrgraph_v7/tools/rgraph_pair7.rs`; the resident sees only the narrow
//! interface below (as in NRGRAPH1-3).
#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_assignments, clippy::all)]

#[path = "nrgraph_stand.rs"]
mod stand;

include!("nrgraph_core.rs");
include!("nrgraph_pair7.rs");

/// One half-cycle of one member as the resident records it.
pub(super) struct PairStep {
    pub(super) agent: usize,
    pub(super) t: usize,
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

/// The life of the agnostic pair on the territory (Com: shared memory after every cycle), one half-cycle per call.
pub(super) struct Pair {
    life: PairLife,
}

impl Pair {
    pub(super) fn birth(label: &str, index: usize) -> Pair {
        Pair { life: PairLife::birth(&pair_world(label, index), pair_agents(label, index), Coop::Com) }
    }

    /// The member whose half-cycle is next and the cycle; None when the pair's life is over.
    pub(super) fn next(&self) -> Option<(usize, usize)> {
        self.life.next().map(|j| (j, self.life.t))
    }

    fn view(&self, j: usize, t: usize, action: String) -> PairStep {
        let o = &self.life.out[j];
        PairStep { agent: j, t, action, atp: self.life.atp[j], dead: !self.life.alive[j], trace: o.trace, node: self.life.node[j],
            harvests: o.harvests, toxic_harvests: o.toxic_harvests, inspects: o.inspects, cultivations: o.cultivations, moves: o.moves }
    }

    /// One half-cycle (the caller checked `next`); `DeadAtBase` when the member's life ended at the base cost.
    pub(super) fn half(&mut self) -> PairStep {
        let t = self.life.t;
        let (j, a) = self.life.half().expect("a half-cycle is due");
        self.view(j, t, match a {
            Some(a) => format!("{a:?}"),
            None => "DeadAtBase".into(),
        })
    }

    pub(super) fn atp(&self, j: usize) -> f64 {
        self.life.atp[j]
    }

    pub(super) fn dead(&self, j: usize) -> bool {
        !self.life.alive[j]
    }

    pub(super) fn surv(&self, j: usize) -> usize {
        self.life.out[j].surv
    }

    pub(super) fn done(&self) -> bool {
        self.life.done
    }

    pub(super) fn now(&self, j: usize) -> PairStep {
        self.view(j, self.life.t, "None".into())
    }
}

/// The stand's own Com pair on that territory: per member (survival, trace, harvests, cultivations).
pub(super) fn stand_pair_lives(label: &str, index: usize) -> [(usize, u64, u32, u32); 2] {
    let l = stand_pair(label, index, Coop::Com);
    [(l[0].surv, l[0].trace, l[0].harvests, l[0].cultivations), (l[1].surv, l[1].trace, l[1].harvests, l[1].cultivations)]
}
