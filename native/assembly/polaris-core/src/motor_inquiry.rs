//! Experiments on the resident's own observable motor and spatial consequences.
//! All measurements come through a validated previous action and current public senses.
use super::{
    quote_observed_until, Action, Agent, Chosen, ExecutorView, IntentKind, IntentProposal, Obs, N,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Questions,
    Retained,
    Unknown,
    Failure,
}
impl Mode {
    pub(crate) fn recalls(self) -> bool {
        matches!(self, Self::Retained | Self::Unknown | Self::Failure)
    }
    fn prices_unknown(self) -> bool {
        matches!(self, Self::Unknown | Self::Failure)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Access {
    pub mode: Mode,
    pub ready: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Sense {
    Ready,
    UnvisitedExit,
}
const SENSES: [Sense; 2] = [Sense::Ready, Sense::UnvisitedExit];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Lens {
    Motor,
    Wear,
    Place,
}
const LENSES: [Lens; 3] = [Lens::Motor, Lens::Wear, Lens::Place];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Motor {
    Wait,
    Travel,
    Harvest,
    Inspect,
    Bridge,
    Cultivate,
    Service,
}
const MOTORS: usize = Motor::Service as usize + 1;
const WEAR: usize = super::super::port::SERVICE as usize + 1;
const WEAR_GROUPS: usize = 3 * WEAR;
const GROUPS: usize = MOTORS + WEAR_GROUPS + N;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scene {
    motor: Motor,
    wear: u32,
    place: usize,
}
impl Scene {
    fn from(kind: IntentKind, action: Action, wear: u32, here: usize) -> Self {
        let motor = match (kind, action) {
            (IntentKind::Maintain, _) => Motor::Service,
            (_, Action::Idle) => Motor::Wait,
            (_, Action::Move(_)) => Motor::Travel,
            (_, Action::Harvest) => Motor::Harvest,
            (_, Action::Inspect) => Motor::Inspect,
            (_, Action::Repair) => Motor::Bridge,
            (_, Action::Cultivate) => Motor::Cultivate,
        };
        Self {
            motor,
            wear,
            place: if let Action::Move(to) = action {
                to
            } else {
                here
            },
        }
    }
    fn group(self, lens: Lens) -> usize {
        let engagement = match self.motor {
            Motor::Wait => 0,
            Motor::Service => 1,
            _ => 2,
        };
        match lens {
            Lens::Motor => self.motor as usize,
            Lens::Wear => MOTORS + engagement * WEAR + self.wear as usize,
            Lens::Place => MOTORS + WEAR_GROUPS + self.place,
        }
    }
    fn action(self) -> Action {
        match self.motor {
            Motor::Travel => Action::Move(self.place),
            Motor::Harvest => Action::Harvest,
            Motor::Inspect => Action::Inspect,
            Motor::Bridge => Action::Repair,
            Motor::Cultivate => Action::Cultivate,
            Motor::Wait | Motor::Service => Action::Idle,
        }
    }
    fn valid(self) -> bool {
        self.place < N && (self.wear as usize) < WEAR
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Vote {
    yes: bool,
    margin: u32,
}
type Forecast = [[Option<Vote>; 3]; 2];
#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize)]
struct Tally {
    yes: u32,
    no: u32,
}
impl Tally {
    fn vote(self) -> Option<Vote> {
        (self.yes != self.no).then_some(Vote {
            yes: self.yes > self.no,
            margin: self.yes.abs_diff(self.no),
        })
    }
    fn learn(&mut self, yes: bool) {
        let n = if yes { &mut self.yes } else { &mut self.no };
        *n = n.saturating_add(1);
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    probe: usize,
    scene: Scene,
    winner: Lens,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Question {
    source: usize,
    left: Lens,
    right: Lens,
    answer: Option<Answer>,
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Purpose {
    Test,
    Use,
    Recall,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Lesson {
    closed: usize,
    question: Question,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Choice {
    sense: Sense,
    source: usize,
    purpose: Purpose,
    alternative: Scene,
    ordinary: Scene,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pending {
    tick: usize,
    scene: Scene,
    forecast: Forecast,
    choice: Option<Choice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unknown: Option<Lens>,
}

include!("unknown_inquiry.inc.rs");
#[path = "failure_inquiry.rs"]
mod failure;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Note {
    Opened {
        sense: Sense,
        source: usize,
        left: Lens,
        right: Lens,
        expected: bool,
        observed: bool,
    },
    Chose {
        sense: Sense,
        source: usize,
        purpose: Purpose,
        selected: Scene,
        alternative: Scene,
        ordinary: Scene,
        forecasts: [Option<bool>; 3],
        alternative_forecasts: [Option<bool>; 3],
    },
    Answered {
        sense: Sense,
        source: usize,
        probe: usize,
        winner: Lens,
        observed: bool,
    },
    Used {
        sense: Sense,
        source: usize,
        probe: usize,
        action_tick: usize,
        expected: bool,
        observed: bool,
    },
    Recalled {
        sense: Sense,
        source: usize,
        probe: usize,
        closed: usize,
        winner: Lens,
        action_tick: usize,
        expected: bool,
        observed: bool,
    },
    UnknownOffer {
        offer: UnknownOffer,
    },
    UnknownAnswered {
        action_tick: usize,
        place: usize,
        lens: Lens,
        observed: bool,
        after: Option<bool>,
    },
    FailureInquiry {
        report: Box<failure::Report>,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Memory {
    groups: Vec<[Tally; 2]>,
    preferred: [Lens; 2],
    questions: [Option<Question>; 2],
    pending: Option<Pending>,
    last: Vec<Note>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retained: Option<[Option<Lesson>; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    failure: Option<failure::Memory>,
    /// Version 2. Off in every historical state, whose bytes stay unchanged.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    priced: bool,
}
// The four consecutive 64-step operator windows change which questions
// may be asked. No observations or actions are specified by this schedule.
impl Access {
    pub(super) fn forecast(tick: usize, ready: bool) -> Self {
        let mode = match tick {
            2837..=2900 => Mode::Questions,
            2901..=2964 => Mode::Retained,
            2965..=3028 => Mode::Unknown,
            3029.. => Mode::Failure,
            _ => panic!("outside the forecast inquiry windows"),
        };
        Self { mode, ready }
    }
}

impl Memory {
    // Maintain closed answers directly while the process is uninterrupted.
    // The Questions mode cannot use them until recall becomes available.
    pub(super) fn forecast() -> Self {
        Self { retained: Some([None; 2]), ..Self::default() }
    }
    /// Version 2 has every kind of question from the start. History keeps its windows.
    pub(super) fn access(&self, tick: usize, ready: bool) -> Access {
        if self.priced && tick < 2837 {
            Access { mode: Mode::Failure, ready }
        } else {
            Access::forecast(tick, ready)
        }
    }
    pub(super) fn set_priced(&mut self) {
        self.priced = true;
    }
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            groups: vec![[Tally::default(); 2]; GROUPS],
            preferred: [Lens::Motor; 2],
            questions: [None; 2],
            pending: None,
            last: Vec::new(),
            retained: None,
            failure: None,
            priced: false,
        }
    }
}
impl Memory {
    pub(super) fn check(&self, t: usize, dead: bool) -> bool {
        self.groups.len() == GROUPS
            && self.last.len() <= 6 + usize::from(self.failure.is_some())
            && self
                .failure
                .as_ref()
                .is_none_or(|d| d.valid(t, dead, self.pending.as_ref().map(|p| (p.tick, p.scene))))
            && self.retained.iter().flatten().flatten().all(|l| {
                let q = l.question;
                q.source > 0
                    && q.left != q.right
                    && l.closed <= t
                    && q.answer.is_some_and(|a| {
                        a.scene.valid()
                            && a.probe > q.source
                            && a.probe < l.closed
                            && [q.left, q.right].contains(&a.winner)
                    })
            })
            && self.questions.iter().flatten().all(|q| {
                q.source > 0
                    && q.source < t
                    && q.left != q.right
                    && q.answer.is_none_or(|a| {
                        a.probe > q.source
                            && a.probe < t
                            && a.scene.valid()
                            && [q.left, q.right].contains(&a.winner)
                    })
            })
            && self.pending.as_ref().is_none_or(|p| {
                p.scene.valid()
                    && (p.tick == t || dead && p.tick.checked_add(1) == Some(t))
                    && p.forecast == self.predict(p.scene)
                    && p.unknown.is_none_or(|lens| {
                        p.scene.motor == Motor::Travel
                            && p.forecast[Sense::UnvisitedExit as usize][lens as usize].is_none()
                            && self.last.iter().any(|n| {
                                matches!(n,
                                Note::UnknownOffer { offer } if offer.bought()
                                    && offer.lens == lens && offer.candidate == p.scene
                                    && offer.tick == p.tick)
                            })
                    })
                    && p.choice.as_ref().is_none_or(|c| {
                        c.ordinary.valid()
                            && c.alternative.valid()
                            && self.question_for(c).is_some_and(|q| {
                                c.source == q.source
                                    && (c.purpose != Purpose::Test) == q.answer.is_some()
                                    && match (
                                        p.forecast[c.sense as usize][q.left as usize],
                                        p.forecast[c.sense as usize][q.right as usize],
                                    ) {
                                        (Some(a), Some(b)) => {
                                            c.purpose != Purpose::Test || a.yes != b.yes
                                        }
                                        _ => false,
                                    }
                            })
                    })
            })
    }
    pub(super) fn binds(&self, cycle: usize, action: &str, event: &[u8]) -> Result<(), String> {
        let Some(p) = &self.pending else {
            return Ok(());
        };
        let v: serde_json::Value = serde_json::from_slice(event).map_err(|e| e.to_string())?;
        let attempt = &v["execution_v1"]["proposal"];
        let kind = if p.scene.motor == Motor::Service {
            "Maintain"
        } else {
            "Request"
        };
        if p.tick != cycle
            || self.failure.as_ref().is_some_and(|d| !d.binds(cycle, &v))
            || format!("{:?}", p.scene.action()) != action
            || attempt["admitted"] != true
            || attempt["proposal"]["kind"] != kind
            || attempt["proposal"]["action"] != action
            || (p.unknown.is_some() && v["graph"]["node"].as_u64() != Some(p.scene.place as u64))
        {
            return Err("inquiry pending does not name the committed physical action".into());
        }
        Ok(())
    }
    pub(super) fn journal(&self) -> serde_json::Value {
        serde_json::json!(&self.last)
    }
    pub(super) fn begin_tick(&mut self) {
        self.last.clear();
    }
    fn predict(&self, scene: Scene) -> Forecast {
        SENSES.map(|s| LENSES.map(|l| self.groups[scene.group(l)][s as usize].vote()))
    }
    fn question_for(&self, choice: &Choice) -> Option<Question> {
        let i = choice.sense as usize;
        if choice.purpose == Purpose::Recall {
            if self.questions[i].is_some() {
                return None;
            }
            self.retained?[i].map(|l| l.question)
        } else {
            self.questions[i]
        }
    }
    fn receive(&mut self, observed: [bool; 2]) {
        self.last.clear();
        let Some(p) = self.pending.take() else { return };
        for sense in SENSES {
            let i = sense as usize;
            let got = observed[i];
            let vs = &p.forecast[i];
            if let Some(c) = p.choice.filter(|c| c.sense == sense) {
                let mut q = self.question_for(&c).expect("bound inquiry choice");
                match c.purpose {
                    Purpose::Test => {
                        let left = vs[q.left as usize].expect("opposing forecast").yes;
                        let winner = if left == got { q.left } else { q.right };
                        self.preferred[i] = winner;
                        q.answer = Some(Answer {
                            probe: p.tick,
                            scene: p.scene,
                            winner,
                        });
                        self.questions[i] = Some(q);
                        self.last.push(Note::Answered {
                            sense,
                            source: q.source,
                            probe: p.tick,
                            winner,
                            observed: got,
                        });
                    }
                    Purpose::Use => {
                        let a = q.answer.expect("tested answer");
                        self.last.push(Note::Used {
                            sense,
                            source: q.source,
                            probe: a.probe,
                            action_tick: p.tick,
                            expected: true,
                            observed: got,
                        });
                        if let Some(retained) = &mut self.retained {
                            retained[i] = Some(Lesson {
                                question: q,
                                closed: p.tick + 1,
                            });
                        }
                        self.questions[i] = None;
                    }
                    Purpose::Recall => {
                        let lesson =
                            self.retained.expect("retained choice")[i].expect("closed question");
                        let a = q.answer.expect("tested lesson");
                        self.last.push(Note::Recalled {
                            sense,
                            source: q.source,
                            probe: a.probe,
                            closed: lesson.closed,
                            winner: a.winner,
                            action_tick: p.tick,
                            expected: true,
                            observed: got,
                        });
                    }
                }
            }
            // An unsuccessful application may immediately become a new question.
            if self.questions[i].is_none() {
                let left = self.preferred[i];
                if let Some(v) = vs[left as usize].filter(|v| v.yes != got) {
                    let mut best = None;
                    for lens in LENSES {
                        if let Some(w) = vs[lens as usize].filter(|w| w.yes == got) {
                            if best.is_none_or(|(_, m)| w.margin > m) {
                                best = Some((lens, w.margin));
                            }
                        }
                    }
                    if let Some((right, _)) = best {
                        self.questions[i] = Some(Question {
                            source: p.tick,
                            left,
                            right,
                            answer: None,
                        });
                        self.last.push(Note::Opened {
                            sense,
                            source: p.tick,
                            left,
                            right,
                            expected: v.yes,
                            observed: got,
                        });
                    }
                }
            }
            for l in LENSES {
                self.groups[p.scene.group(l)][i].learn(got);
            }
            if sense == Sense::UnvisitedExit {
                if let Some(lens) = p.unknown {
                    self.last.push(Note::UnknownAnswered {
                        action_tick: p.tick,
                        place: p.scene.place,
                        lens,
                        observed: got,
                        after: self.groups[p.scene.group(lens)][i].vote().map(|v| v.yes),
                    });
                }
            }
        }
    }

    // Stronger prospective discrimination wins. Equal evidence keeps the first (ordinary) choice.
    fn select(&self, t: usize, menu: &[Scene]) -> Option<(Scene, Choice)> {
        self.select_from(t, menu, false)
    }
    fn select_from(&self, t: usize, menu: &[Scene], recall: bool) -> Option<(Scene, Choice)> {
        let (&ordinary, _) = menu.split_first()?;
        let estimates: Vec<_> = menu.iter().map(|&s| self.predict(s)).collect();
        let mut best = None;
        for sense in SENSES {
            let i = sense as usize;
            let question = if recall {
                if self.questions[i].is_some() {
                    continue;
                }
                self.retained?[i]
                    .filter(|l| l.closed < t)
                    .map(|l| l.question)
            } else {
                self.questions[i]
            };
            let Some(q) = question else { continue };
            let since = q.answer.map_or(q.source, |a| a.probe);
            if t <= since + 1 {
                continue;
            }
            for (k, &scene) in menu.iter().enumerate() {
                // A closed answer teaches nothing, so it cannot displace a plan.
                if self.priced && recall && k != 0 {
                    continue;
                }
                let v = &estimates[k][i];
                let (Some(left), Some(right)) = (v[q.left as usize], v[q.right as usize]) else {
                    continue;
                };
                for (j, &other) in menu.iter().enumerate().filter(|(j, _)| *j != k) {
                    if recall
                        && k != 0
                        && (j != 0 || self.opposes_ordinary(i, &estimates[0], &estimates[k]))
                    {
                        continue;
                    }
                    let alt = &estimates[j][i];
                    let (purpose, strength) = if let Some(a) = q.answer {
                        let loser = if a.winner == q.left { q.right } else { q.left };
                        let (Some(win), Some(altwin), Some(lose), Some(altlose)) = (
                            v[a.winner as usize],
                            alt[a.winner as usize],
                            v[loser as usize],
                            alt[loser as usize],
                        ) else {
                            continue;
                        };
                        if scene == a.scene || !win.yes || altwin.yes || (lose.yes && !altlose.yes)
                        {
                            continue;
                        }
                        (
                            if recall {
                                Purpose::Recall
                            } else {
                                Purpose::Use
                            },
                            win.margin.min(altwin.margin),
                        )
                    } else {
                        if left.yes == right.yes {
                            continue;
                        }
                        // The competing action must give a different expected experiment.
                        if alt[q.left as usize].map(|x| x.yes) == Some(left.yes)
                            && alt[q.right as usize].map(|x| x.yes) == Some(right.yes)
                        {
                            continue;
                        }
                        (Purpose::Test, left.margin.min(right.margin))
                    };
                    let rank = (
                        if recall { 0 } else { usize::MAX - since },
                        strength,
                        scene == ordinary,
                    );
                    if best.as_ref().is_none_or(|(old, _, _)| rank > *old) {
                        best = Some((
                            rank,
                            scene,
                            Choice {
                                sense,
                                source: q.source,
                                purpose,
                                alternative: other,
                                ordinary,
                            },
                        ));
                    }
                }
            }
        }
        best.map(|(_, s, c)| (s, c))
    }
    fn opposes_ordinary(
        &self,
        chosen_sense: usize,
        ordinary: &Forecast,
        proposed: &Forecast,
    ) -> bool {
        SENSES.iter().enumerate().any(|(i, _)| {
            if i == chosen_sense || self.questions[i].is_some() {
                return false;
            }
            let Some(lesson) = self.retained.and_then(|r| r[i]) else {
                return false;
            };
            let Some(a) = lesson.question.answer else {
                return false;
            };
            let lens = a.winner as usize;
            ordinary[i][lens].is_some_and(|v| v.yes) && proposed[i][lens].is_some_and(|v| !v.yes)
        })
    }
    fn arm(&mut self, tick: usize, scene: Scene, choice: Option<Choice>) {
        let forecast = self.predict(scene);
        if let Some(c) = choice {
            let i = c.sense as usize;
            self.last.push(Note::Chose {
                sense: c.sense,
                source: c.source,
                purpose: c.purpose,
                selected: scene,
                alternative: c.alternative,
                ordinary: c.ordinary,
                forecasts: forecast[i].map(|v| v.map(|x| x.yes)),
                alternative_forecasts: self.predict(c.alternative)[i].map(|v| v.map(|x| x.yes)),
            });
        }
        self.pending = Some(Pending {
            tick,
            scene,
            forecast,
            choice,
            unknown: None,
        });
    }
    pub(super) fn choose(
        &mut self,
        ag: &mut Agent,
        o: &Obs,
        view: ExecutorView,
        end: usize,
        access: Access,
        gate: &mut dyn FnMut(&IntentProposal) -> Result<(), String>,
    ) -> Result<Chosen, String> {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.unknown.is_some() && p.scene.place != o.node)
        {
            return Err("unknown inquiry destination differs from current observation".into());
        }
        let frontier = o.neigh.iter().any(|&n| !ag.visited[n]);
        self.receive([access.ready, frontier]);
        let active = access.mode == Mode::Failure;
        if active {
            self.failure.get_or_insert_with(Default::default);
        }
        let before_half = ((o.atp + super::BASE) * 2.) as i32;
        let mut report = self
            .failure
            .as_mut()
            .filter(|d| active || d.awaits_receipt())
            .map(|d| d.receive(o.t, before_half, failure::read_public(o, view, ag)));
        let mut draft = ag.propose_intent(o, view, end);
        let p = draft.intent.as_mut().expect("intent draft");
        let ordinary = Scene::from(p.kind, draft.action, view.uses, o.node);
        let mut selected = ordinary;
        let mut choice = None;
        let allow_recall = access.mode.recalls();
        if access.mode != Mode::Off
            && access.ready
            && (self.questions.iter().any(Option::is_some)
                || allow_recall && self.retained.is_some_and(|r| r.iter().any(Option::is_some))
                || access.mode.prices_unknown())
            && matches!(ordinary.motor, Motor::Wait | Motor::Travel)
            && quote_observed_until(o, view, 2, 0.0, end)
                .is_some_and(|q| q.funded && q.within_horizon)
        {
            let mut menu = vec![ordinary];
            for a in std::iter::once(Action::Idle).chain(o.neigh.iter().copied().map(Action::Move))
            {
                let s = Scene::from(IntentKind::Request, a, view.uses, o.node);
                if s != ordinary {
                    menu.push(s);
                }
            }
            let picked = self.select(o.t, &menu).or_else(|| {
                if allow_recall {
                    self.select_from(o.t, &menu, true)
                } else {
                    None
                }
            });
            let picked = picked.filter(|(s, _)| {
                !self.priced || *s == ordinary || affordable(draft.agent, o, view, end, *s, p)
            });
            if let Some((s, c)) = picked {
                selected = s;
                choice = Some(c);
                if s != ordinary {
                    draft.action = s.action();
                    p.action = format!("{:?}", draft.action);
                    p.target = if s.motor == Motor::Travel {
                        Some(s.place)
                    } else {
                        None
                    };
                    p.quote = None;
                    p.reason = match c.purpose {
                        Purpose::Test => "OWN_INQUIRY_PROBE",
                        Purpose::Use => "OWN_INQUIRY_USE",
                        Purpose::Recall => "OWN_RETAINED_ANSWER",
                    }
                    .into();
                }
            }
        }
        let mut offer = if access.mode.prices_unknown()
            && access.ready
            && matches!(ordinary.motor, Motor::Wait | Motor::Travel)
            && selected == ordinary
            && choice.is_none_or(|c| c.purpose == Purpose::Recall)
        {
            self.unknown_offer(draft.agent, o, view, end, ordinary, p)
        } else {
            None
        };
        let paid = offer.as_ref().filter(|x| x.bought());
        if let Some(q) = paid {
            if q.candidate != ordinary {
                choice = None;
                selected = q.candidate;
                draft.action = selected.action();
                p.action = format!("{:?}", draft.action);
                p.target = Some(selected.place);
                p.quote = None;
                p.reason = "OWN_UNKNOWN_PROBE".into();
            }
        }
        if let (true, Some(d), Some(r)) = (active, self.failure.as_ref(), report.as_mut()) {
            let eligible = access.ready
                && selected == ordinary
                && p.kind == IntentKind::Request
                && matches!(ordinary.motor, Motor::Travel | Motor::Wait)
                && choice.is_none_or(|c| c.purpose == Purpose::Recall)
                && paid.is_none();
            d.decide(r, ordinary, o, draft.agent, view, end, p, eligible);
            if let Some(s) = r.chosen().filter(|s| *s != ordinary) {
                selected = s;
                choice = None;
                offer = None;
                draft.action = s.action();
                p.action = format!("{:?}", draft.action);
                p.target = Some(s.place);
                p.quote = None;
                p.reason = if r.bought() {
                    "OWN_FAILURE_PROBE"
                } else {
                    "OWN_FAILURE_APPLICATION"
                }
                .into();
            }
        }
        let request = p.kind == IntentKind::Request;
        gate(p)?;
        if selected != ordinary {
            draft.agent.target = p.target;
        }
        let action = draft.admit(&mut |_| Ok(()))?;
        if access.mode != Mode::Off {
            self.arm(o.t, selected, choice);
            if let Some(q) = offer {
                self.pending.as_mut().expect("armed inquiry").unknown =
                    q.bought().then_some(q.lens);
                self.last.push(Note::UnknownOffer { offer: q });
            }
        }
        if let Some(r) = report {
            if active {
                self.failure
                    .as_mut()
                    .expect("active inquiry")
                    .arm(o.t, selected, before_half, &r);
            }
            self.last.push(Note::FailureInquiry {
                report: Box::new(r),
            });
        }
        Ok(Chosen { action, request })
    }
}
