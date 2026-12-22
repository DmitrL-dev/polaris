//! NPUB1 overlays the NRGRAPH10 native lineage with a public observation boundary.
//! The two A1 cycle callsites are adapted; original scientific helpers remain unchanged.
//! NRGRAPH10: the native Agent-1 lineage (the AG1-E* parent and AG1-E5's HMix child in the ABA world) inside the
//! core. `nrgraph10_core_x.rs`, `nrgraph10_open_x.rs`, `nrgraph10_a1base.rs` and `nrgraph10_a1life.rs` are byte-exact
//! copies of `rgraph_x3fix1/tools/rgraph_core_x.rs`, `rgraph_x3fix1/tools/rgraph_open_x.rs`, `nrgraph_v10/tools/a1base.rs`
//! and `nrgraph_v10/tools/a1life.rs`; `nrgraph_stand.rs` is the core's copy of `resident_challenge_v2/tools/stand.rs`
//! (sha b314450c...). The resident sees only the narrow interface of NRGRAPH8 below. In a cycle record `overrides` is
//! the child's count of E1 chains so far (0 for the parent).
#![allow(dead_code, unused_imports, unused_variables, unused_mut, unused_assignments, clippy::all)]

#[path = "nrgraph_stand.rs"]
mod stand;

#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
#[path = "motor_inquiry.rs"]
mod motor_inquiry;

// Model-only stream for a dry forecast. No native activation or saved owner.
#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
pub(super) fn forecast_draws(spec: &EnvironmentSpec) -> impl FnMut() -> f64 {
    let mut stream = stand::Uniforms::new(spec.seed().expect("environment context"));
    move || stream.next()
}

#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
pub(super) fn seeded_draws(seed: u64) -> impl FnMut() -> f64 {
    let mut stream = stand::Uniforms::new(seed);
    move || stream.next()
}

include!("nrgraph10_core_x.rs");
include!("survive_policy.inc.rs");
include!("nrgraph10_open_x.rs");
include!("nrgraph10_a1base.rs");
include!("public_observation.inc.rs");
include!("nrgraph10_a1life.rs");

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

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
enum GenMind {
    Parent(ParentLife),
    Child(A1Life),
}

/// The graph life of one generation: the parent (generation 1) or the Agent-1 child, in the territory's world.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GraphLife {
    life: GenMind,
    #[serde(default, skip_serializing_if="Option::is_none")]
    clock_v1: Option<super::temporal::ClockPolicy>,
    #[serde(default, skip_serializing_if="Option::is_none")]
    environment_v1: Option<EnvironmentState>,
    // Forward simulation only. Never read from or written to owner snapshots.
    #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
    #[serde(skip)]
    forecast_memory: Option<Box<motor_inquiry::Memory>>,
}

impl GraphLife {
    #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
    pub(super) fn start_forecast_inquiry(&mut self) {
        assert_eq!(self.t(), 2836);
        assert!(self.forecast_memory.is_none());
        self.forecast_memory = Some(Box::new(motor_inquiry::Memory::forecast()));
    }

    #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
    pub(super) fn forecast_journal(&self) -> serde_json::Value {
        self.forecast_memory.as_ref().map_or(serde_json::Value::Null, |memory| {
            assert!(memory.check(self.t(), self.dead()));
            memory.journal()
        })
    }
    pub(super) fn birth(label: &str, index: usize, generation: usize, heritage: Option<&Heritage>) -> GraphLife {
        let w = a1_world(label, index);
        let life = match heritage {
            None => GenMind::Parent(ParentLife::new(&w, &format!("{label}|{index}|g1"))),
            Some(h) => GenMind::Child(A1Life::new(&w, label, index, h.0.clone(), &h.1)),
        };
        GraphLife { life, clock_v1:None, environment_v1:None,
            #[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
            forecast_memory: None,
        }
    }

    fn sim(&self) -> &GraphSim {
        match &self.life {
            GenMind::Parent(p) => &p.sim,
            GenMind::Child(c) => &c.sim,
        }
    }

    /// The snapshot and the filter this life leaves to a child (a child leaves its snapshot and a blank filter).
    pub(super) fn heritage(&self) -> Heritage {
        match &self.life {
            GenMind::Parent(p) => Heritage(p.agent.snapshot(), p.f),
            GenMind::Child(c) => Heritage(c.agent.snapshot(), Filter::default()),
        }
    }

    fn view(&self, action: String) -> GraphStep {
        let s = self.sim();
        let o = &s.out;
        let chains = match &self.life {
            GenMind::Parent(_) => 0,
            GenMind::Child(c) => c.m.st.chains,
        };
        GraphStep { action, atp: s.atp, dead: s.dead, trace: o.trace, node: s.node, harvests: o.harvests, toxic_harvests: o.toxic_harvests,
            inspects: o.inspects, cultivations: o.cultivations, moves: o.moves, decisions: s.t as u32, overrides: chains }
    }

    /// One cycle; `DeadAtBase` when the life ended at the base cost.
    pub(super) fn cycle(&mut self) -> GraphStep {
        assert!(self.clock_v1.is_none() && self.environment_v1.is_none(), "continued graph requires explicit intent executor");
        let a = match &mut self.life {
            GenMind::Parent(p) => p.cycle(),
            GenMind::Child(c) => c.cycle(),
        };
        match a {
            Some(a) => self.view(format!("{a:?}")),
            None => self.view("DeadAtBase".into()),
        }
    }

    pub(super) fn atp(&self) -> f64 {
        self.sim().atp
    }

    pub(super) fn dead(&self) -> bool {
        self.sim().dead
    }

    pub(super) fn t(&self) -> usize {
        self.sim().t
    }

    pub(super) fn surv(&self) -> usize {
        self.sim().out.surv
    }

    /// Bound for the current Self2 score and capped model. Not a bound on native utility.
    pub(super) fn self2_sample_upper(&self) -> Result<f64, String> {
        self.reject_environment_model()?;
        let end = self.temporal_horizon()?;
        if end > u32::MAX as usize || self.surv() > self.t() || self.t() > end
            || !self.atp().is_finite() || self.atp() > CAP || CAP != 200.0 {
            return Err("Self2 score bound unsupported source/model".into());
        }
        Ok(end as f64 + CAP / 1000.0)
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
    let w = a1_world(label, index);
    let mut p = ParentLife::new(&w, &format!("{label}|{index}|g1"));
    while p.cycle().is_some() {}
    Some(Heritage(p.agent.snapshot(), p.f))
}

/// The stand's own life of that generation in the stand lineage: (survival, trace, harvests, cultivations).
pub(super) fn stand_life(label: &str, index: usize, generation: usize) -> (usize, u64, u32, u32) {
    let s = a1_stand(label, index);
    let l = if generation == 1 { s.parent.sim.out } else { s.child.sim.out };
    (l.surv, l.trace, l.harvests, l.cultivations)
}

include!("graph_checkpoint.inc.rs");

include!("cenv_state.inc.rs");
include!("cenv_state_tests.inc.rs");

include!("receipt_adapter.inc.rs");

include!("decision_dispatch.inc.rs");

include!("paid_execution.inc.rs");

include!("intent_policy.inc.rs");

include!("nt2_policy.inc.rs");

include!("nl1_policy.inc.rs");

include!("continuity_graph.inc.rs");

include!("think_interval.inc.rs");

#[cfg(test)]
include!("node9_graph_test.inc.rs");
#[cfg(test)]
include!("memory_map_graph.inc.rs");
#[cfg(all(test, feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
include!("hungry_graph.inc.rs");
