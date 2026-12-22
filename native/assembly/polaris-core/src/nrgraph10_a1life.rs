// NRGRAPH10 stand lives, one cycle per call: the parent of AG1-E5 (`parent_life_n`) and the Agent-1 child (AG1-E5's
// HMix `hm_life` in the ABA world, without the restore twin). Both cycle bodies are the stand's, returning the action.
// NPUB1 adapts only the policy boundary and diagnostic schedule accounting; reference retains the original file.

/// The territory's world: G3 with one poisonous kind (`world_ps` generation 1), and the child's swap tick (ABA: the
/// poison swaps at tp and back at tp + BACK).
fn a1_world(te: &str, k: usize) -> World {
    world_ps(te, k, 1, PS[2]).0
}

fn a1_tp(te: &str, k: usize) -> usize {
    let mut uu = stand::Uniforms::new(stand::seed_of(&format!("AG1E2|swap|{te}|{k}")));
    100 + ((uu.next() * 201.0) as usize).min(200)
}

/// `parent_life_n` one cycle at a time.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ParentLife {
    sim: GraphSim,
    agent: Agent,
    p: [bool; 2],
    f: Filter,
    u: stand::Uniforms,
    lv: usize,
}

impl ParentLife {
    fn new(w: &World, label: &str) -> ParentLife {
        let lv = LV40[0];
        let mut agent = nrgraph_agent(Family::Seasons, label);
        agent.calibrated = true;
        let sim = GraphSim::new(w, &mut agent);
        ParentLife { sim, agent, p: [false; 2], f: Filter::default(), u: noise_stream(lv, label), lv }
    }

    fn cycle(&mut self) -> Option<Action> {
        self.cycle_admitted(&mut |_| Ok(()))
    }

    fn cycle_admitted(&mut self, admit: &mut dyn FnMut(Action) -> Result<(), String>) -> Option<Action> {
        self.cycle_dispatch(&mut CycleGate::Legacy(admit))
    }

    fn cycle_dispatch(&mut self, admit: &mut CycleGate) -> Option<Action> {
        let ParentLife { sim, agent, p, f, u, lv } = self;
        let lv = *lv;
        let end=admit.valuation_end();
        public_step_until(sim, agent, false, &mut |ag: &mut Agent, o: &PublicObs| {
            let o = noisy(&o.as_legacy(), u, LEVELS[lv]);
            f.read(ag, &o);
            let o = experience(p, ag, &o);
            admit.choose(ag,&o).map(|x|x.action).unwrap_or(Action::Idle)
        },end)
    }
}

/// AG1-E5's HMix child one cycle at a time: the parent's final snapshot and posterior (h uniform on the grid), the
/// ABA world. `chain_at` keeps the tick of every E1 chain.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct A1Life {
    sim: GraphSim,
    agent: Agent,
    hm: HMix,
    u: stand::Uniforms,
    m: Mon,
    after: [u32; 2],
    tp: usize,
    lvl: (f64, f64),
    chain_at: Vec<usize>,
}

impl A1Life {
    fn new(w: &World, te: &str, k: usize, inherit: Inherit, pf: &Filter) -> A1Life {
        let label = format!("AG1E2|{te}|{k}");
        let mut agent = nrgraph_agent(Family::Seasons, &label);
        agent.calibrated = true;
        agent.inherit = Some(inherit);
        let sim = GraphSim::new(w, &mut agent);
        agent.filter_owned = true;
        let px = pf.posterior();
        A1Life { sim, agent, hm: HMix { b: [px.map(|v| v / 4.0); 4], zero: 0 }, u: noise_stream(LV40[0], &label), m: Mon::default(), after: [0; 2],
            tp: a1_tp(te, k), lvl: LEVELS[LV40[0]], chain_at: Vec::new() }
    }

    /// `hm_tick` with world ABA, returning the action.
    fn cycle(&mut self) -> Option<Action> {
        self.cycle_admitted(&mut |_| Ok(()))
    }

    fn cycle_admitted(&mut self, admit: &mut dyn FnMut(Action) -> Result<(), String>) -> Option<Action> {
        self.cycle_dispatch(&mut CycleGate::Legacy(admit))
    }

    fn cycle_dispatch(&mut self, admit: &mut CycleGate) -> Option<Action> {
        self.cycle_dispatch_timed(admit,false)
    }

    fn cycle_dispatch_timed(&mut self, admit: &mut CycleGate, receipt_first:bool) -> Option<Action> {
        self.cycle_dispatch_environment(admit,receipt_first,None).expect("infallible legacy environment")
    }

    fn cycle_dispatch_environment(&mut self, admit: &mut CycleGate, receipt_first:bool,
        mut environment:Option<&mut EnvironmentState>) -> Result<Option<Action>,String> {
        let end=admit.valuation_end();
        let A1Life { sim, agent, hm, u, m, after, tp, lvl, chain_at } = self;
        let (tp, lvl) = (*tp, *lvl);
        if environment.is_none() && (sim.t + 1 == tp || sim.t + 1 == tp + BACK) {
            sim.w.tox.swap(0, 1);
        }
        let chains0 = m.st.chains;
        let mut delivered_harvest = None;
        let mut physical_transition=|world:&mut World,t:usize| {
            if let Some(state)=environment.as_deref_mut() {state.advance(world,t)} else {Ok(())}
        };
        let r = public_step_until_transition(sim, agent, false, &mut |ag: &mut Agent, o0: &PublicObs| {
            let o = noisy(&o0.as_legacy(), u, lvl);
            if let (Some(got), Some(pr)) = (o.harvested, m.pending.take()) {
                let toxic = got < 0.0;
                m.st.toxic += u32::from(toxic);
                delivered_harvest = Some((o.t, toxic));
                if (if toxic { pr } else { 1.0 - pr }) < SURPRISE_P {
                    m.st.surprises += 1;
                    m.last_surprise = Some(o.t);
                }
            }
            let insp = if o.inspected.is_some() { m.insp.take() } else { None };
            let before = hm.p();
            if !receipt_first {hm.predict();}
            if let (Some(got), Some(kind)) = (o.harvested, ag.pending_harvest) {
                hm.harvest(kind, got < 0.0);
            }
            if let (Some((_, tox)), Some((pn, _))) = (o.inspected, ag.pending_inspect) {
                if let Some(k) = &ag.srcs[pn] {
                    hm.report(k.kind, tox);
                }
            }
            if receipt_first {hm.predict();}
            let after_p = hm.p();
            if let Some((k, after_surprise)) = insp {
                if after_surprise && (after_p[k] - before[k]).abs() >= DP_MIN && (before[k] < EAT) != (after_p[k] < EAT) {
                    m.watch = Some((k, before[k], after_p[k]));
                }
            }
            ag.ptox = hm.p();
            ag.toxic = std::array::from_fn(|k| if ag.ptox[k] < EAT && hm.voi(k) <= ASK { Some(false) } else { None });
            ag.no_tox_inspect = o.src.map_or(true, |s| hm.voi(s.0) <= ASK);
            if ag.belief_cult {
                ag.safe_frac = hm.safe_fraction(end.saturating_sub(o.t));
            }
            if !ag.ptox.iter().all(|x| x.is_finite()) {
                m.st.nonfinite += 1;
            }
            #[cfg(test)]
            dot_node9_before_choice(ag,&o);
            #[cfg(test)]
            memory_map_before_choice(ag);
            let choice = match admit.choose(ag,&o) { Ok(a) => a, Err(_) => return Action::Idle };
            if !choice.request {return Action::Idle;}
            let act=choice.action;
            if let Some((kind, _)) = o.src {
                if let Some((kw, pb, pa)) = m.watch {
                    if kw == kind {
                        if (act == Action::Harvest) == (pa < EAT) && (pb < EAT) != (pa < EAT) {
                            m.st.chains += 1;
                        }
                        m.watch = None;
                    }
                }
                match act {
                    Action::Harvest => {
                        m.st.harvests += 1;
                        m.pending = Some(ag.ptox[kind]);
                    }
                    Action::Inspect => {
                        m.st.inspects += 1;
                        m.insp = Some((kind, m.last_surprise.is_some_and(|ts| o.t - ts <= CHAIN_WINDOW)));
                    }
                    _ => {}
                }
            }
            act
        },end,&mut physical_transition)?;
        if let Some((t, toxic)) = delivered_harvest {
            if t >= tp {
                after[0] += 1;
                after[1] += u32::from(toxic);
            }
        }
        if m.st.chains > chains0 {
            chain_at.push(sim.t);
        }
        Ok(r)
    }
}

/// The stand lineage of the territory: the parent's whole life, then the child's.
struct A1Stand {
    parent: ParentLife,
    child: A1Life,
}

fn a1_stand(te: &str, k: usize) -> A1Stand {
    let w = a1_world(te, k);
    let mut parent = ParentLife::new(&w, &format!("{te}|{k}|g1"));
    while parent.cycle().is_some() {}
    let mut child = A1Life::new(&w, te, k, parent.agent.snapshot(), &parent.f);
    while child.cycle().is_some() {}
    A1Stand { parent, child }
}
