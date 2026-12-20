// NPUB1: the live policy receives local observation and its own learner, never the real World.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PublicObs<'a> {
    t: usize,
    node: usize,
    neigh: &'a [usize],
    broken_to: Option<usize>,
    src: Option<(usize, bool)>,
    cult: bool,
    atp: f64,
    carrying: bool,
    inspected: Option<(usize, bool)>,
    harvested: Option<f64>,
}
impl<'a> PublicObs<'a> {
    fn from_unprivileged(o: &Obs<'a>) -> Result<Self, &'static str> {
        if o.oracle.is_some() { return Err("NPUB1_ORACLE_OBSERVATION"); }
        Ok(Self { t:o.t, node:o.node, neigh:o.neigh, broken_to:o.broken_to, src:o.src,
            cult:o.cult, atp:o.atp, carrying:o.carrying, inspected:o.inspected, harvested:o.harvested })
    }
    // Compatibility for unchanged observation/learner helpers; there is no hidden reference to restore.
    fn as_legacy(&self) -> Obs<'a> {
        Obs { t:self.t, node:self.node, neigh:self.neigh, broken_to:self.broken_to, src:self.src,
            cult:self.cult, atp:self.atp, carrying:self.carrying, inspected:self.inspected,
            harvested:self.harvested, oracle:None }
    }
}
fn public_step(sim:&mut GraphSim, agent:&mut Agent, blind:bool,
    policy:&mut dyn FnMut(&mut Agent, &PublicObs<'_>)->Action) -> Option<Action> {
    public_step_until(sim,agent,blind,policy,H)
}
fn public_step_until(sim:&mut GraphSim, agent:&mut Agent, blind:bool,
    policy:&mut dyn FnMut(&mut Agent, &PublicObs<'_>)->Action,end:usize) -> Option<Action> {
    // Native checkpoint admission also rejects this profile. Refuse before any clock/cost/pending change.
    assert!(!agent.oracle, "NPUB1_ORACLE_PROFILE");
    step_until(sim,agent,blind,&mut |ag,o,_world| {
        let public=PublicObs::from_unprivileged(o).expect("NPUB1_PUBLIC_CONSTRUCTION");
        policy(ag,&public)
    },end)
}
// The transition has private World access; the policy keeps exactly the old PublicObs boundary.
fn public_step_until_transition(sim:&mut GraphSim,agent:&mut Agent,blind:bool,
    policy:&mut dyn FnMut(&mut Agent,&PublicObs<'_>)->Action,end:usize,
    transition:&mut dyn FnMut(&mut World,usize)->Result<(),String>) -> Result<Option<Action>,String> {
    if agent.oracle {return Err("NPUB1_ORACLE_PROFILE".into());}
    step_until_transition(sim,agent,blind,&mut |ag,o,_world| {
        let public=PublicObs::from_unprivileged(o).expect("NPUB1_PUBLIC_CONSTRUCTION");
        policy(ag,&public)
    },end,transition)
}
