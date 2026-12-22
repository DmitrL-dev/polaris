// Unit tests only. Births in other graphs with slower food.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part { Full, NoDates, NoMap, NoPoisonMemory, NoMemory, NoHeritage, KnownPoison, InquiryV2 }

pub(super) struct Hungry { world: World, heritage: Heritage, label: String, index: usize }

impl Hungry {
    /// Food of both kinds regrows in at least `floor` ticks. The parent lives in the same world.
    pub(super) fn new(label: &str, index: usize, floor: u32) -> Self {
        let mut world = a1_world(label, index);
        world.r = world.r.map(|r| r.max(floor));
        world.r2 = world.r2.map(|r| r.max(floor));
        let mut parent = ParentLife::new(&world, &format!("{label}|{index}|g1"));
        while parent.cycle().is_some() {}
        Hungry { heritage: Heritage(parent.agent.snapshot(), parent.f), world, label: label.into(), index }
    }
    pub(super) fn birth(&self, part: Part) -> GraphLife {
        let mut child = A1Life::new(&self.world, &self.label, self.index, self.heritage.0.clone(), &self.heritage.1);
        child.tp = usize::MAX / 4; // swaps come from the caller's draws
        if part == Part::NoHeritage {
            child.agent.wipe();
            child.agent.lo = [RMIN; 2];
            child.agent.hi = [RMAX; 2];
            child.hm.b = [TEMPLATE.map(|v| v / 4.0); 4];
        }
        if matches!(part, Part::NoMap | Part::NoMemory) { child.agent.memory = false; }
        let mut g = GraphLife { life: GenMind::Child(child), clock_v1: None, environment_v1: None, forecast_memory: None };
        g.set_lineage_flags([true, false, false]);
        if part == Part::InquiryV2 {
            let mut m = Box::new(motor_inquiry::Memory::forecast());
            m.set_priced();
            g.forecast_memory = Some(m);
        }
        g
    }
}
impl GraphLife {
    /// Applied after the environment draw and before the tick.
    pub(super) fn hungry_before_tick(&mut self, part: Part) {
        let GenMind::Child(c) = &mut self.life else { panic!("child only") };
        if part == Part::NoDates {
            for k in c.agent.srcs.iter_mut().flatten() { k.harvested = None; k.unready_seen = None; }
        }
        if matches!(part, Part::NoPoisonMemory | Part::NoMemory) {
            c.hm.b = [[0.0, 0.125, 0.125, 0.0]; 4];
        }
        if part == Part::KnownPoison {
            let x = usize::from(c.sim.w.tox[0]) + 2 * usize::from(c.sim.w.tox[1]);
            c.hm.b = std::array::from_fn(|_| std::array::from_fn(|i| if i == x { 0.25 } else { 0.0 }));
        }
    }
}
