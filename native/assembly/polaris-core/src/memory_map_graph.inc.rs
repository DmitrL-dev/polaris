// Unit tests only. One armed change per thread, consumed by the next choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum MapArm { Sham, Remove, Blocked, Timeless }
std::thread_local! {
    static MEMORY_MAP: std::cell::Cell<Option<(MapArm, usize)>> = const { std::cell::Cell::new(None) };
}
pub(super) fn memory_map_arm(arm: MapArm, node: usize) {
    MEMORY_MAP.with(|s| assert!(s.replace(Some((arm, node))).is_none(), "unused arm"));
}
pub(super) fn memory_map_consumed() -> bool { MEMORY_MAP.with(|s| s.get().is_none()) }
fn memory_map_before_choice(ag: &mut Agent) {
    let Some((arm, v)) = MEMORY_MAP.with(|s| s.take()) else { return };
    assert!(ag.srcs[v].is_some(), "no record at {v}");
    match arm {
        MapArm::Sham => { let old = ag.srcs[v].take(); ag.srcs[v] = old; }
        MapArm::Remove => ag.srcs[v] = None,
        MapArm::Blocked => ag.blocked = Some(v),
        MapArm::Timeless => {
            let k = ag.srcs[v].as_mut().unwrap();
            k.harvested = None;
            k.unready_seen = None;
        }
    }
}
#[cfg(all(feature = "astra-continuity-proof", not(feature = "c1-replay-v1")))]
impl GraphLife {
    fn map_agent(&self) -> &Agent {
        match &self.life { GenMind::Child(c) => &c.agent, GenMind::Parent(_) => panic!("child only") }
    }
    pub(super) fn map_known(&self) -> Vec<usize> {
        (0..N).filter(|&v| self.map_agent().srcs[v].is_some()).collect()
    }
    pub(super) fn map_target(&self) -> Option<usize> { self.map_agent().target }
    pub(super) fn map_visited(&self, v: usize) -> bool { self.map_agent().visited[v] }
    pub(super) fn map_pack(&self) -> Vec<u8> {
        let mut out = Vec::new();
        ciborium::into_writer(&(self, &self.forecast_memory), &mut out).unwrap();
        out
    }
    pub(super) fn map_unpack(bytes: &[u8]) -> Self {
        let (mut g, m): (Self, Option<Box<motor_inquiry::Memory>>) = ciborium::from_reader(bytes).unwrap();
        g.forecast_memory = m;
        g
    }
    pub(super) fn map_price_inquiry(&mut self) { self.forecast_memory.as_mut().unwrap().set_priced(); }
    pub(super) fn map_set_atp(&mut self, atp: f64) {
        let GenMind::Child(c) = &mut self.life else { panic!("child only") };
        c.sim.spent += c.sim.atp - atp; // keep the ledger balanced
        c.sim.atp = atp;
    }
    pub(super) fn map_stop_inquiry(&mut self) { self.forecast_memory = None; }
}
