// Version 4 of the choice: SURVIVE. Off (0) in every historical state, whose bytes and actions stay unchanged.
// It uses only what the agent already knows: its map, its food records, its belief about poison and its own prices.
const SURVIVE_FIRST: u8 = 1; // cultivate before eating: the faster regrowth then starts with this meal
const SURVIVE_AHEAD: u8 = 2; // plan about 120 ticks of meals and cultivation, not only the next meal
const SURVIVE_BOLD: u8 = 4; // no caution about exploring when the known food cannot sustain life
const PLAN_TICKS: usize = 120;
const PLAN_WIDTH: usize = 32;

fn survive_off(v: &u8) -> bool { *v == 0 }

/// One known source as the agent sees it.
struct Meal { node: usize, food: f64, regrow: [usize; 2], from: Vec<usize> }

/// A partial plan. `ready` and `cult` follow the order of the known sources.
#[derive(Clone, Copy)]
struct Route { t: usize, node: usize, atp: f64, uses: usize, gain: f64, spent: u32, ready: [usize; KSRC], cult: [bool; KSRC],
               first: usize, invest: bool }

/// The plan's first source, whether to cultivate there first, the average energy change and whether it lasts.
#[derive(Clone, Copy)]
struct Course { first: usize, invest: bool, rate: f64, lasts: bool }

impl Agent {
    /// The historical cultivation rule, asked before the meal instead of after it.
    fn wants_cultivation(&self, o: &Obs, kind: usize, end: usize) -> bool {
        let r = self.r_hat(kind);
        let share = if self.belief_cult { self.safe_frac[kind] } else if self.toxic[kind] == Some(false) { 1.0 } else { 0.0 };
        self.cultivate && share > 0.0 && o.atp - CULT >= (r / 2.0).ceil() + 5.0
            && (!self.expected_need || self.expected_income() / self.n_agents < NEED)
            && self.srcs[o.node].as_ref().is_some_and(|k| !k.cultivated)
            && ETA * (end - o.t) as f64 * (1.0 / (r / 2.0).ceil() - 1.0 / r) * YIELD * share > CULT
    }
    fn course(&self, o: &Obs, view: ExecutorView) -> Option<Course> {
        // The base price of tick o.t is already paid; the plan starts before it.
        let start = o.t - 1;
        let mut meals = Vec::new();
        let (mut ready, mut cult) = ([0; KSRC], [false; KSRC]);
        for v in 0..N {
            let Some(k) = &self.srcs[v] else { continue };
            let food = self.yield_est(k.kind);
            if food <= 0.0 || self.blocked == Some(v) || meals.len() == KSRC { continue; }
            let r = self.r_hat(k.kind);
            let when = match (k.harvested, k.unready_seen) {
                (Some(h), _) => h as f64 + if k.cult_h { (r / 2.0).ceil() } else { r },
                (None, Some(s)) => s as f64 + r / 2.0,
                (None, None) => 0.0,
            };
            ready[meals.len()] = when.ceil() as usize;
            if v == o.node && o.src.is_some_and(|s| s.1) { ready[meals.len()] = o.t; }
            cult[meals.len()] = k.cultivated;
            meals.push(Meal { node: v, food, regrow: [r.ceil() as usize, (r / 2.0).ceil() as usize], from: self.bfs(v, &self.adj).0 });
        }
        let mut beam = vec![Route { t: start, node: o.node, atp: o.atp + BASE, uses: view.uses as usize, gain: 0.0, spent: 0, ready, cult,
                                    first: usize::MAX, invest: false }];
        let (mut done, mut last): (Option<Course>, Option<(usize, Course)>) = (None, None);
        let mut pace = 0.0;
        while !beam.is_empty() {
            let mut next: Vec<Route> = Vec::new();
            for p in &beam {
                for (i, m) in meals.iter().enumerate() {
                    let d = m.from[p.node];
                    if d == usize::MAX { continue; }
                    for invest in [false, true] {
                        if invest && (p.cult[i] || !self.cultivate) { continue; }
                        let acts = d + usize::from(invest);
                        let repairs = (p.uses + acts) / 4;
                        let at = (p.t + acts + repairs + 1).max(p.ready[i]);
                        let cost = (at - p.t) as f64 * BASE + d as f64 * MOVE + repairs as f64 * 2.0 + if invest { CULT } else { 0.0 };
                        if p.atp - cost <= 0.0 { continue; }
                        let mut q = *p;
                        q.t = at;
                        q.node = m.node;
                        q.uses = p.uses + acts + 1 - 4 * repairs;
                        q.atp = (p.atp - cost + m.food).min(CAP);
                        q.gain += m.food - cost;
                        q.cult[i] |= invest;
                        q.spent += u32::from(invest);
                        q.ready[i] = at + m.regrow[usize::from(q.cult[i])];
                        if p.first == usize::MAX { q.first = m.node; q.invest = invest; }
                        let rate = q.gain / (q.t - start) as f64;
                        let c = Course { first: q.first, invest: q.invest, rate, lasts: q.t >= start + PLAN_TICKS };
                        if c.lasts {
                            if done.is_none_or(|b| rate > b.rate) { done = Some(c); }
                        } else {
                            if last.is_none_or(|(t, b)| (q.t, rate) > (t, b.rate)) { last = Some((q.t, c)); }
                            next.push(q);
                        }
                    }
                }
            }
            // Plans of the same depth end at different ticks: charge time at the pace of the best one so far.
            pace = next.iter().map(|q| q.gain / (q.t - start) as f64).fold(pace, f64::max);
            let key = |q: &Route| q.gain - pace * (q.t - start) as f64 + CULT * f64::from(q.spent);
            next.sort_by(|a, b| key(b).total_cmp(&key(a)));
            next.dedup_by(|a, b| a.node == b.node && a.t == b.t && a.gain == b.gain && a.ready == b.ready && a.first == b.first && a.invest == b.invest);
            next.truncate(PLAN_WIDTH);
            beam = next;
        }
        done.or(last.map(|l| l.1))
    }
}
