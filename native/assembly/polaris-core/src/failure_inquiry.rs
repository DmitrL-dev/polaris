//! A public measurement can become a question only after a committed prediction
//! failure. Both the measuring channel and the rival models are data in the question.
use super::{
    quote_observed_until, Agent, ExecutorView, IntentProposal, Lens, Motor, Obs, Quote, Scene,
    LENSES, N,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const HISTORY: usize = 64;
const CHANNELS: usize = 11;
type Readings = [Option<i32>; CHANNELS];
type Estimates = [[Option<i32>; 3]; CHANNELS];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Channel {
    Uses,
    Exits,
    UnvisitedExits,
    SourceKind,
    SourceReady,
    Carrying,
    Cultivated,
    BrokenPassage,
    ReportedWait,
    ReportedToxic,
    HarvestHalf,
}
const SENSOR: [Channel; CHANNELS] = [
    Channel::Uses,
    Channel::Exits,
    Channel::UnvisitedExits,
    Channel::SourceKind,
    Channel::SourceReady,
    Channel::Carrying,
    Channel::Cultivated,
    Channel::BrokenPassage,
    Channel::ReportedWait,
    Channel::ReportedToxic,
    Channel::HarvestHalf,
];

pub(super) fn read_public(o: &Obs, view: ExecutorView, ag: &Agent) -> Readings {
    [
        Some(view.uses as i32),
        Some(o.neigh.len() as i32),
        Some(o.neigh.iter().filter(|&&n| !ag.visited[n]).count() as i32),
        o.src.map(|(k, _)| k as i32),
        o.src.map(|(_, r)| i32::from(r)),
        Some(i32::from(o.carrying)),
        Some(i32::from(o.cult)),
        Some(i32::from(o.broken_to.is_some())),
        o.inspected.and_then(|(n, _)| i32::try_from(n).ok()),
        o.inspected.map(|(_, v)| i32::from(v)),
        o.harvested.map(|v| (2.0 * v) as i32),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Question {
    failure_tick: usize,
    channel: Channel,
    primary: Lens,
    rival: Lens,
    predicted: i32,
    received: i32,
    loss_half: i32,
}
impl Question {
    fn signature(self, q: Self) -> bool {
        self.channel == q.channel && self.primary == q.primary && self.rival == q.rival
    }
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Answer {
    probe: usize,
    receipt: usize,
    reading: i32,
    winner: Lens,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Thread {
    q: Question,
    answer: Option<Answer>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Sample {
    tick: usize,
    scene: Scene,
    observation: Readings,
    delta_half: i32,
    two_step_half: Option<i32>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Forecast {
    values: Estimates,
    preferred: [Lens; CHANNELS],
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Probe {
    question: Question,
    predictions: [i32; 2],
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pending {
    tick: usize,
    scene: Scene,
    before_half: i32,
    forecast: Forecast,
    probe: Option<Probe>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Resolution {
    question: Question,
    action_tick: usize,
    reading: Option<i32>,
    winner: Option<Lens>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Plan {
    question: Question,
    answer: Option<Answer>,
    ordinary: Scene,
    alternative: Scene,
    ordinary_predictions: [i32; 2],
    alternative_predictions: [i32; 2],
    ordinary_returns_half: [f64; 2],
    alternative_returns_half: [f64; 2],
    advantages_half: [f64; 2],
    information_value_half: f64,
    extra_cost_half: u64,
    inquiry_price_half: u64,
    via_meal_tick: u64,
    ordinary_meal_tick: u64,
}
impl Plan {
    fn under(&self, lens: Lens) -> Scene {
        let index = usize::from(lens == self.question.rival);
        if self.advantages_half[index] > self.extra_cost_half as f64 {
            self.alternative
        } else {
            self.ordinary
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Decision {
    NoQuestion,
    PriorAction,
    NoContrast,
    TooCostly,
    Tied,
    Bought,
    Applied,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Report {
    receipt_for: Option<usize>,
    observations: Option<Readings>,
    opened: Vec<Question>,
    resolution: Option<Resolution>,
    threads: usize,
    comparisons: usize,
    status: Decision,
    plan: Option<Plan>,
}
impl Report {
    pub(super) fn bought(&self) -> bool {
        self.status == Decision::Bought
    }
    pub(super) fn chosen(&self) -> Option<Scene> {
        let p = self.plan.as_ref()?;
        match self.status {
            Decision::Bought => Some(p.alternative),
            Decision::Applied => Some(p.under(p.answer?.winner)),
            _ => None,
        }
    }
    fn probe(&self) -> Option<Probe> {
        let p = self.plan.as_ref()?;
        (self.status == Decision::Bought).then_some(Probe {
            question: p.question,
            predictions: p.alternative_predictions,
        })
    }
}
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Memory {
    rows: Vec<Sample>,
    threads: Vec<Thread>,
    pending: Option<Pending>,
    // [correct, scored], only for predictions made before observing their outcome.
    scores: [[[u32; 2]; 3]; CHANNELS],
}

fn modal(m: &BTreeMap<i32, usize>) -> Option<i32> {
    let (&value, &n) = m.iter().max_by_key(|v| v.1)?;
    (n >= 2 && m.values().filter(|&&x| x == n).count() == 1).then_some(value)
}

impl Memory {
    pub(super) fn awaits_receipt(&self) -> bool {
        self.pending.is_some()
    }
    fn forecast(&self, scene: Scene) -> Forecast {
        let mut counts: [[BTreeMap<i32, usize>; 3]; CHANNELS] = Default::default();
        for row in &self.rows {
            for (l, lens) in LENSES.iter().enumerate() {
                if scene.group(*lens) != row.scene.group(*lens) {
                    continue;
                }
                for (c, val) in row.observation.iter().enumerate() {
                    if let Some(v) = val {
                        *counts[c][l].entry(*v).or_default() += 1;
                    }
                }
            }
        }
        let values: Estimates =
            std::array::from_fn(|c| std::array::from_fn(|l| modal(&counts[c][l])));
        let preferred = std::array::from_fn(|c| {
            let mut best = None;
            for (l, lens) in LENSES.iter().copied().enumerate() {
                if values[c][l].is_none() {
                    continue;
                }
                let [yes, n] = self.scores[c][l];
                let pair = (u64::from(yes) + 1, u64::from(n) + 2);
                if best.is_none_or(|(_, num, den)| {
                    u128::from(pair.0) * u128::from(den) > u128::from(num) * u128::from(pair.1)
                }) {
                    best = Some((lens, pair.0, pair.1));
                }
            }
            best.map_or(Lens::Motor, |v| v.0)
        });
        Forecast { values, preferred }
    }
    fn open(&mut self, q: Question, report: &mut Report) {
        if let Some(old) = self.threads.iter_mut().find(|s| s.q.signature(q)) {
            if !old.answer.is_some_and(|a| a.winner == q.primary) {
                return;
            }
            *old = Thread { q, answer: None };
        } else {
            self.threads.push(Thread { q, answer: None });
        }
        report.opened.push(q);
    }
    pub(super) fn receive(&mut self, t: usize, before_half: i32, observation: Readings) -> Report {
        let mut report = Report {
            receipt_for: None,
            observations: None,
            opened: Vec::new(),
            resolution: None,
            threads: self.threads.len(),
            comparisons: 0,
            status: Decision::NoQuestion,
            plan: None,
        };
        let Some(p) = self.pending.take() else {
            return report;
        };
        let delta = before_half - p.before_half;
        report.receipt_for = Some(p.tick);
        report.observations = Some(observation);
        if let Some(row) = self
            .rows
            .last_mut()
            .filter(|r| r.tick.checked_add(1) == Some(p.tick))
        {
            row.two_step_half = Some(row.delta_half + delta);
        }
        for (c, got) in observation.iter().enumerate() {
            let Some(got) = *got else {
                continue;
            };
            let forecasts = p.forecast.values[c];
            let primary = p.forecast.preferred[c];
            if let Some(predicted) = forecasts[primary as usize].filter(|&x| x != got && delta < 0)
            {
                for rival in LENSES {
                    if forecasts[rival as usize] == Some(got) {
                        self.open(
                            Question {
                                failure_tick: p.tick,
                                channel: SENSOR[c],
                                primary,
                                rival,
                                predicted,
                                received: got,
                                loss_half: -delta,
                            },
                            &mut report,
                        );
                    }
                }
            }
            for (l, v) in forecasts.iter().enumerate() {
                if let Some(pred) = v {
                    let s = &mut self.scores[c][l];
                    if s[1] < u32::MAX {
                        s[1] += 1;
                        s[0] += u32::from(*pred == got);
                    }
                }
            }
        }
        if let Some(probe) = p.probe {
            let q = probe.question;
            let reading = observation[q.channel as usize];
            let winner = if reading == Some(probe.predictions[0]) {
                Some(q.primary)
            } else if reading == Some(probe.predictions[1]) {
                Some(q.rival)
            } else {
                None
            };
            if let (Some(winner), Some(reading)) = (winner, reading) {
                if let Some(th) = self.threads.iter_mut().find(|s| s.q == q) {
                    th.answer = Some(Answer {
                        probe: p.tick,
                        receipt: t,
                        reading,
                        winner,
                    });
                }
            }
            report.resolution = Some(Resolution {
                question: q,
                action_tick: p.tick,
                reading,
                winner,
            });
        }
        if self.rows.len() == HISTORY {
            self.rows.remove(0);
        }
        self.rows.push(Sample {
            tick: p.tick,
            scene: p.scene,
            observation,
            delta_half: delta,
            two_step_half: None,
        });
        report.threads = self.threads.len();
        report
    }
    fn worth(&self, c: usize, value: i32) -> Option<f64> {
        let mut total = 0;
        let mut n = 0;
        for r in self.rows.iter().filter(|r| r.observation[c] == Some(value)) {
            if let Some(v) = r.two_step_half {
                total += v;
                n += 1;
            }
        }
        (n >= 2).then(|| f64::from(total) / f64::from(n))
    }
    fn comparison(
        &self,
        th: &Thread,
        ordinary: Scene,
        other: Scene,
        a: &Forecast,
        b: &Forecast,
        route: &RouteCost,
    ) -> Option<Plan> {
        let q = th.q;
        let c = q.channel as usize;
        let pair = |p: &Forecast| {
            Some([
                p.values[c][q.primary as usize]?,
                p.values[c][q.rival as usize]?,
            ])
        };
        let av = pair(a)?;
        let bv = pair(b)?;
        if bv[0] == bv[1] && th.answer.is_none() {
            return None;
        }
        let means = |v: [i32; 2]| Some([self.worth(c, v[0])?, self.worth(c, v[1])?]);
        let ax = means(av)?;
        let bx = means(bv)?;
        let margins = [bx[0] - ax[0], bx[1] - ax[1]];
        let extra = route.extra as f64;
        if !(margins[0] > extra && margins[1] < 0. || margins[1] > extra && margins[0] < 0.) {
            return None;
        }
        let information_value_half = margins[0].abs().min(margins[1].abs()) / 2.0;
        Some(Plan {
            question: q,
            answer: th.answer,
            ordinary,
            alternative: other,
            ordinary_predictions: av,
            alternative_predictions: bv,
            ordinary_returns_half: ax,
            alternative_returns_half: bx,
            advantages_half: margins,
            information_value_half,
            inquiry_price_half: route.price,
            extra_cost_half: route.extra,
            via_meal_tick: route.finish,
            ordinary_meal_tick: route.direct,
        })
    }
    pub(super) fn decide(
        &self,
        report: &mut Report,
        ordinary: Scene,
        o: &Obs,
        ag: &Agent,
        view: ExecutorView,
        end: usize,
        intent: &IntentProposal,
        eligible: bool,
    ) {
        if self.threads.is_empty() {
            return;
        }
        report.status = Decision::PriorAction;
        if !eligible {
            return;
        }
        let (Some(anchor), Some(direct)) = (intent.target, intent.quote.as_ref()) else {
            return;
        };
        if !direct.funded || anchor >= N {
            return;
        }
        let (distance, _) = ag.bfs(anchor, &ag.adj);
        let original = self.forecast(ordinary);
        let mut best: Option<(bool, f64, Plan)> = None;
        let mut tied = false;
        report.status = Decision::NoContrast;
        for scene in o
            .neigh
            .iter()
            .copied()
            .map(|n| Scene {
                motor: Motor::Travel,
                wear: view.uses,
                place: n,
            })
            .chain(o.src.map(|_| Scene {
                motor: Motor::Inspect,
                wear: view.uses,
                place: o.node,
            }))
        {
            if scene == ordinary {
                continue;
            }
            let Some(route) = route_cost(o, view, end, scene, direct, &distance) else {
                continue;
            };
            let other = self.forecast(scene);
            for th in &self.threads {
                let Some(p) = self.comparison(th, ordinary, scene, &original, &other, &route)
                else {
                    continue;
                };
                report.comparisons += 1;
                let solved = th.answer.is_some();
                let merit = if solved {
                    p.advantages_half[0].abs().min(p.advantages_half[1].abs())
                } else {
                    p.information_value_half - p.inquiry_price_half as f64
                };
                match &best {
                    Some((s, m, _)) if (*s, *m) > (solved, merit) => {}
                    Some((s, m, _)) if (*s, *m) == (solved, merit) => {
                        tied = true;
                    }
                    _ => {
                        best = Some((solved, merit, p));
                        tied = false;
                    }
                }
            }
        }
        if let Some((solved, merit, p)) = best {
            report.status = if !solved && merit <= 0. {
                Decision::TooCostly
            } else if tied {
                Decision::Tied
            } else if solved {
                Decision::Applied
            } else {
                Decision::Bought
            };
            if !tied {
                report.plan = Some(p);
            }
        }
    }
    pub(super) fn arm(&mut self, t: usize, scene: Scene, before_half: i32, report: &Report) {
        self.pending = Some(Pending {
            tick: t,
            scene,
            before_half,
            forecast: self.forecast(scene),
            probe: report.probe(),
        });
    }
    pub(super) fn valid(&self, t: usize, dead: bool, old: Option<(usize, Scene)>) -> bool {
        let goodq = |q: Question| {
            q.failure_tick > 0
                && q.failure_tick < t
                && q.primary != q.rival
                && q.predicted != q.received
                && q.loss_half > 0
        };
        self.rows.len() <= HISTORY
            && self.threads.len() <= CHANNELS * 6
            && self.rows.iter().all(|r| {
                r.tick > 0
                    && r.tick < t
                    && r.scene.valid()
                    && r.delta_half.abs_diff(0) <= 400
                    && r.two_step_half.is_none_or(|v| v.abs_diff(0) <= 400)
            })
            && self.rows.windows(2).all(|w| w[0].tick < w[1].tick)
            && self.threads.iter().all(|s| {
                goodq(s.q)
                    && s.answer.is_none_or(|a| {
                        s.q.failure_tick < a.probe
                            && a.probe.checked_add(1) == Some(a.receipt)
                            && a.receipt <= t
                            && [s.q.primary, s.q.rival].contains(&a.winner)
                    })
            })
            && self.scores.iter().flatten().all(|v| v[0] <= v[1])
            && self.pending.as_ref().is_none_or(|p| {
                Some((p.tick, p.scene)) == old
                    && (p.tick == t || dead && p.tick.checked_add(1) == Some(t))
                    && (1..=400).contains(&p.before_half)
                    && p.probe.is_none_or(|a| {
                        goodq(a.question)
                            && a.predictions[0] != a.predictions[1]
                            && self.threads.iter().any(|th| th.q == a.question)
                    })
            })
    }
    pub(super) fn binds(&self, cycle: usize, v: &serde_json::Value) -> bool {
        self.pending.as_ref().is_none_or(|p| {
            p.tick == cycle
                && v["atp_before_native"].as_f64() == Some(f64::from(p.before_half) / 2.)
                && (p.probe.is_none()
                    || (v["graph"]["node"].as_u64() == Some(p.scene.place as u64)
                        && v["base_cost"].as_f64() == Some(super::super::BASE)
                        && v["graph_net"].as_f64()
                            == Some(-match p.scene.motor {
                                Motor::Travel => super::super::MOVE,
                                Motor::Inspect => super::super::INSPECT,
                                _ => return false,
                            })))
        })
    }
}

struct RouteCost {
    extra: u64,
    price: u64,
    finish: u64,
    direct: u64,
}
fn route_cost(
    o: &Obs,
    view: ExecutorView,
    end: usize,
    scene: Scene,
    direct: &Quote,
    dist: &[usize],
) -> Option<RouteCost> {
    let ready = direct.harvest_tick;
    let (q, first) = match scene.motor {
        Motor::Travel => (
            quote_observed_until(
                o,
                view,
                dist.get(scene.place)?.checked_add(1)?,
                ready as f64,
                end,
            )?,
            0,
        ),
        Motor::Inspect => {
            let fee = super::super::INSPECT;
            let remain = o.atp - fee;
            if remain <= 0. || view.uses >= super::super::super::port::SERVICE {
                return None;
            }
            let q = super::super::super::budget::route_quote_until(
                end.try_into().ok()?,
                o.t.try_into().ok()?,
                (2. * remain) as u32,
                view.uses + 1,
                (*dist.get(o.node)?).try_into().ok()?,
                ready.try_into().ok()?,
            )
            .ok()?;
            (q, (2. * (super::super::BASE + fee)) as u64)
        }
        _ => return None,
    };
    if !q.funded {
        return None;
    }
    let extra = (first + q.total_cost_half_before_income)
        .saturating_sub(direct.total_cost_half_before_income);
    let fee = if scene.motor == Motor::Inspect {
        super::super::INSPECT
    } else {
        super::super::MOVE
    };
    Some(RouteCost {
        extra,
        price: extra.max((2. * fee) as u64),
        finish: q.harvest_tick,
        direct: ready,
    })
}

#[cfg(test)]
mod tests {
    use super::super::super::{Family, Mode};
    use super::*;

    #[test]
    fn failures_generate_different_questions_and_answers_choose_opposite_motors() {
        for channel in [Channel::Exits, Channel::ReportedWait] {
            let measurement = |v| {
                let mut obs = [None; CHANNELS];
                obs[channel as usize] = Some(v);
                obs
            };
            let scene = |motor, place| Scene {
                motor,
                place,
                wear: 1,
            };
            let wait = scene(Motor::Wait, 2);
            let walk = scene(Motor::Travel, 3);
            let mut memory = Memory::default();
            for (scene, value, ret, count) in [
                (scene(Motor::Wait, 8), 5, -20, 5),
                (scene(Motor::Travel, 2), 9, 20, 8),
                (walk, 5, -20, 2),
            ] {
                for _ in 0..count {
                    memory.rows.push(Sample {
                        tick: memory.rows.len() + 1,
                        scene,
                        observation: measurement(value),
                        delta_half: -2,
                        two_step_half: Some(ret),
                    });
                }
            }
            let empty = memory.receive(30, 199, measurement(5));
            assert!(empty.opened.is_empty());
            memory.arm(30, walk, 199, &empty);
            let r = memory.receive(31, 196, measurement(5));
            assert_eq!(r.opened.len(), 1);
            let q = r.opened[0];
            assert_eq!(
                (q.channel, q.primary, q.rival, q.predicted, q.received),
                (channel, Lens::Motor, Lens::Place, 9, 5)
            );
            let mut a = Agent::new(Mode::B1, Family::Toxic, 0);
            a.adj[2] = vec![3];
            a.adj[3] = vec![2];
            let offer = |m: &Memory, r: &mut Report, t| {
                let o = Obs {
                    t,
                    node: 2,
                    neigh: &a.adj[2],
                    broken_to: None,
                    src: None,
                    cult: false,
                    atp: 97.,
                    carrying: false,
                    inspected: None,
                    harvested: None,
                    oracle: None,
                };
                let view = ExecutorView { uses: 1 };
                let quote = quote_observed_until(&o, view, 0, (t + 4) as f64, t + 399).unwrap();
                let p = IntentProposal {
                    kind: super::super::IntentKind::Request,
                    action: "Idle".into(),
                    target: Some(2),
                    quote: Some(quote),
                    reason: "fixture".into(),
                };
                m.decide(r, wait, &o, &a, view, t + 399, &p, true);
            };
            let mut buy = r.clone();
            offer(&memory, &mut buy, 31);
            assert_eq!(buy.status, Decision::Bought);
            assert_eq!(buy.chosen(), Some(walk));
            // Same dispute, with insufficient realized differences to justify the price.
            let mut cheap: Memory =
                serde_json::from_value(serde_json::to_value(&memory).unwrap()).unwrap();
            for sample in &mut cheap.rows {
                sample.two_step_half = sample.two_step_half.map(|_| {
                    if sample.observation[channel as usize] == Some(9) {
                        3
                    } else {
                        0
                    }
                });
            }
            let mut refused = r.clone();
            offer(&cheap, &mut refused, 31);
            assert_eq!(refused.status, Decision::TooCostly);
            assert_eq!(refused.chosen(), None);
            memory.arm(31, walk, 196, &buy);
            let checkpoint = serde_json::to_vec(&memory).unwrap();
            for (reading, expected) in [(9, Some(walk)), (5, Some(wait)), (77, None)] {
                let mut branch: Memory = serde_json::from_slice(&checkpoint).unwrap();
                let got = branch.receive(32, 193, measurement(reading));
                assert_eq!(got.resolution.unwrap().reading, Some(reading));
                let mut later = got;
                offer(&branch, &mut later, 33);
                if let Some(expected) = expected {
                    assert_eq!(later.status, Decision::Applied);
                    assert_eq!(later.chosen(), Some(expected));
                } else {
                    assert!(branch.threads.iter().all(|s| s.answer.is_none()));
                }
                assert!(branch
                    .receive(33, 193, measurement(reading))
                    .resolution
                    .is_none());
            }
        }
    }
}
