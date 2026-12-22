//! Survey of single-record changes along the published trajectory.
//! Protocol: research/MEMORY_MAP_PROTOCOL.md. Tests only, no owner data.
use super::*;
use graph::MapArm;
use std::io::Write;

const TICKS: usize = 3092;
const THINK: [usize; 2] = [433, 435];

struct State { g: graph::GraphLife, ep: port::Endpoint }

fn pack(g: &graph::GraphLife, ep: &port::Endpoint) -> (Vec<u8>, Vec<u8>) {
    let mut e = Vec::new();
    ciborium::into_writer(ep, &mut e).unwrap();
    (g.map_pack(), e)
}
fn unpack(b: &(Vec<u8>, Vec<u8>)) -> State {
    State { g: graph::GraphLife::map_unpack(&b.0), ep: ciborium::from_reader(&b.1[..]).unwrap() }
}

/// The ordinary tick of body_trajectory::birth_forecast, without evaluation.
fn step(s: &mut State, identity: [u8; 32], tick: usize, draw: Option<f64>)
    -> (graph::GraphStep, intent_executor::Execution) {
    assert!(!THINK.contains(&tick) && s.g.t() + 1 == tick);
    if draw.is_some_and(|u| u < 1.0 / 200.0) { s.g.swap_imagined_poison(); }
    let clock = (tick > 400).then_some(temporal::ClockPolicy::Rolling399After400 {});
    let auth = intent_executor::Authority { identity, epoch: 1, operation: tick as u64 };
    let (step, _, execution) = intent_executor::cycle_with_clock(
        &mut s.g, &mut s.ep, auth, None, &mut |_, _, _| Ok(()), true, clock).unwrap();
    (step, execution)
}
#[derive(Clone)]
struct Seen { action: String, target: Option<usize>, atp: f64, node: usize, trace: u64, harvests: u32, toxic: u32 }
fn seen(s: &State, x: &graph::GraphStep) -> Seen {
    Seen { action: x.action.clone(), target: s.g.map_target(), atp: x.atp, node: x.node,
           trace: x.trace, harvests: x.harvests, toxic: x.toxic_harvests }
}
fn show(t: Option<usize>) -> String { t.map_or("-".into(), |v| v.to_string()) }

struct Published { identity: [u8; 32], before: Vec<(Vec<u8>, Vec<u8>)>, base: Vec<Seen>, draws: Vec<Option<f64>> }

fn published(extra: usize) -> Published {
    const GRAPH: &str = "aada871330dc255e0eb4d118188f621a5a7d5f66af7fc29989b797fbf2299ad4";
    let dir = PathBuf::from(std::env::var_os("DOT_BIRTH").expect("birth fixture"));
    let raw = fs::read(std::env::var_os("DOT_NODE9_CONTEXT").unwrap()).unwrap();
    let context: Value = serde_json::from_slice(&raw).unwrap();
    let spec: graph::EnvironmentSpec = serde_json::from_value(context["environment"].clone()).unwrap();
    let identity = unhex(&spec.identity).unwrap();
    let binding = graph::GraphBinding {
        identity: spec.identity.clone(), cycle: 0,
        body_sha256: "ec7a5da59fe061075e06520405ebe7180908821cbea5d2863660318cd55fbd3d".into(),
        previous_history_sha256: "71598ba2740d69ffe76e957a9119e5d5c8c1ef6a274d2db31996eb071948170e".into(),
    };
    let bytes = chunks::load(&dir, unhex(GRAPH).unwrap(), 2505).unwrap();
    let mut st = State { g: graph::GraphLife::checkpoint_decode(&bytes, &binding, GRAPH).unwrap(),
                         ep: port::Endpoint::new(identity) };
    st.ep.enter_epoch(1).unwrap();
    let mut stream = graph::forecast_draws(&spec);
    let draws: Vec<Option<f64>> = (0..=TICKS + extra).map(|t| (t > spec.anchor_cycle).then(&mut stream)).collect();

    // Main pass. Same rows as the public launcher, then the published digest.
    let mut before = vec![(Vec::new(), Vec::new())];
    let mut base = vec![Seen { action: String::new(), target: None, atp: 0.0, node: 0, trace: 0, harvests: 0, toxic: 0 }];
    let (mut sum, mut prior) = (Sha256::new(), Value::Null);
    for tick in 1..=TICKS {
        let atp = st.g.atp() as f32;
        let mut transitions = 0;
        if tick == 1 { nl_evaluate_counted(&mut st.g, &st.ep, identity, 1, 0, LINEAGE_INDEX, tick, true, &mut transitions); }
        if tick == 2837 { st.g.start_forecast_inquiry(); }
        before.push(pack(&st.g, &st.ep));
        let policy = st.g.lineage_flags();
        let (x, fee, repair) = if THINK.contains(&tick) {
            (body_trajectory::model_think(&mut st.g, &spec.identity, &prior), 0.5, false)
        } else {
            let (x, e) = step(&mut st, identity, tick, draws[tick]);
            (x, e.fee, e.repair.is_some())
        };
        base.push(seen(&st, &x));
        if (tick < 400 && tick % 25 == 0) || tick == 425 {
            nl_evaluate_counted(&mut st.g, &st.ep, identity, 1, tick as u64, LINEAGE_INDEX, tick + 1, true, &mut transitions);
        }
        let row = json!({"cycle":tick,"action":x.action,"graph":graph_view(&x),
            "active_policy":policy,"next_policy":st.g.lineage_flags(),"fee":fee,"repair":repair,
            "inquiry":st.g.forecast_journal(),"draw_bits":draws[tick].map(f64::to_bits),"model_transitions":transitions});
        sum.update(format!("{row}\n"));
        prior = row;
        prior["before"] = json!(atp);
    }
    assert_eq!(hex(&sum.finalize()), "d82a6818ff09298b72c93b82bbed6250fd8455ceec3ac76512a8d5fda3aced95");
    println!("main pass matches the published digest");
    Published { identity, before, base, draws }
}

fn save(out: &Path, name: &str, head: &str, mut rows: Vec<String>) {
    rows.sort_by_key(|r| r.split('\t').next().unwrap().parse::<usize>().unwrap());
    let mut f = File::create(out.join(name)).unwrap();
    writeln!(f, "{head}").unwrap();
    for r in rows { writeln!(f, "{r}").unwrap(); }
}

#[test]
#[ignore = "run with the birth fixture and MEMORY_MAP_OUT"]
fn memory_map() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let Published { identity, before, base, draws } = published(0);

    let (before, base, draws) = (&before, &base, &draws);
    let workers = 5;
    let parts: Vec<(Vec<String>, Vec<String>)> = std::thread::scope(|scope| {
        (0..workers).map(|w| std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(scope, move || {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for tick in (1..=TICKS).filter(|t| t % workers == w && !THINK.contains(t)) {
                let known = unpack(&before[tick]).g.map_known();
                let here = base[tick - 1].node;
                for &v in &known {
                    for arm in [MapArm::Sham, MapArm::Remove, MapArm::Blocked, MapArm::Timeless] {
                        let mut s = unpack(&before[tick]);
                        graph::memory_map_arm(arm, v);
                        let (x, _) = step(&mut s, identity, tick, draws[tick]);
                        assert!(graph::memory_map_consumed());
                        let (r, o) = (seen(&s, &x), &base[tick]);
                        if arm == MapArm::Sham {
                            assert!(r.action == o.action && r.target == o.target && r.atp == o.atp
                                && r.node == o.node && r.trace == o.trace, "sham drift at {tick}/{v}");
                        }
                        let fresh = r.target.is_some_and(|n| !unpack(&before[tick]).g.map_visited(n));
                        a.push(format!("{tick}\t{here}\t{}\t{}\t{v}\t{arm:?}\t{}\t{}\t{}\t{}", o.action, show(o.target),
                            r.action, show(r.target), r.atp, u8::from(fresh)));
                        if arm != MapArm::Remove || r.action == o.action || !(437..=2636).contains(&tick) { continue; }
                        // Study B. Same environment stream for 200 ticks.
                        let (mut run, mut rejoin) = (usize::from(r.node == o.node), None);
                        let mut last = r;
                        let mut died = 0;
                        for t in tick + 1..=tick + 200 {
                            if s.g.dead() { died = t; break; }
                            let (x, _) = step(&mut s, identity, t, draws[t]);
                            last = seen(&s, &x);
                            run = if last.node == base[t].node { run + 1 } else { 0 };
                            if run == 20 && rejoin.is_none() { rejoin = Some(t - 19 - tick); }
                        }
                        let e = &base[tick + 200];
                        b.push(format!("{tick}\t{v}\t{}\t{}\t{}\t{}\t{}\t{died}", last.harvests as i64 - e.harvests as i64,
                            last.toxic as i64 - e.toxic as i64, last.atp - e.atp, show(rejoin), last.atp));
                    }
                }
            }
            (a, b)
        }).unwrap()).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (a, b): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
    save(&out, "survey.tsv", "tick\tnode\taction\ttarget\trecord\tarm\tnew_action\tnew_target\tnew_atp\tnew_target_unvisited", a.concat());
    save(&out, "branches.tsv", "tick\trecord\tharvests\ttoxic\tatp\trejoined_after\tfinal_atp\tdied", b.concat());

    // Study C. Remove the inquiry layer at a window boundary.
    let mut c = Vec::new();
    for off in [0, 2837, 2901, 2965, 3029] {
        let mut s = unpack(&before[2837]);
        for t in 2837..=TICKS {
            if t == off { s.g.map_stop_inquiry(); }
            let (x, _) = step(&mut s, identity, t, draws[t]);
            let r = seen(&s, &x);
            if off == 0 { assert_eq!(r.trace, base[t].trace, "inquiry control at {t}"); }
            c.push(format!("{t}\t{off}\t{}\t{}\t{}\t{}\t{}", r.action, r.node, r.atp, r.harvests, r.toxic));
        }
    }
    save(&out, "inquiry.tsv", "tick\tinquiry_off_from\taction\tnode\tatp\tharvests\ttoxic", c);
}

/// Protocol: research/INQUIRY_FIX_PROTOCOL.md.
#[test]
#[ignore = "run with the birth fixture and MEMORY_MAP_OUT"]
fn inquiry_fix() {
    const LAST: usize = 3492;
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let p = published(LAST - TICKS);
    let mut jobs = vec![("published", 0u64)];
    for seed in 1..=64 { jobs.push(("new", seed)); jobs.push(("hungry", seed)); }
    let (p, jobs) = (&p, &jobs);
    let workers = 5;
    let parts: Vec<(Vec<String>, Vec<String>)> = std::thread::scope(|scope| {
        (0..workers).map(|w| std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(scope, move || {
            let (mut rows, mut trace) = (Vec::new(), Vec::new());
            for (n, &(set, seed)) in jobs.iter().enumerate().filter(|(n, _)| n % workers == w) {
                let mut stream = graph::seeded_draws(seed);
                let draws: Vec<f64> = (2837..=LAST).map(|t| if seed == 0 { p.draws[t].unwrap() } else { stream() }).collect();
                for arm in ["history", "v2", "off"] {
                    let mut s = unpack(&p.before[2837]);
                    match arm { "v2" => s.g.map_price_inquiry(), "off" => s.g.map_stop_inquiry(), _ => {} }
                    if set == "hungry" { s.g.map_set_atp(30.0); }
                    let start = s.g.now();
                    let (mut low, mut died) = (s.g.atp(), 0);
                    let mut notes = [0u32; 6];
                    let mut last = seen(&s, &start);
                    for t in 2837..=LAST {
                        let (x, _) = step(&mut s, p.identity, t, Some(draws[t - 2837]));
                        last = seen(&s, &x);
                        low = low.min(last.atp);
                        if set == "published" {
                            if arm == "history" && t <= TICKS { assert_eq!(last.trace, p.base[t].trace, "history at {t}"); }
                            trace.push(format!("{t}\t{arm}\t{}\t{}\t{}\t{}", last.action, last.node, last.atp, last.harvests));
                        }
                        for q in s.g.forecast_journal().as_array().into_iter().flatten() {
                            let i = match q["kind"].as_str().unwrap() {
                                "opened" => 0, "answered" => 1, "used" => 2, "unknown_answered" => 3,
                                "chose" if q["selected"] != q["ordinary"] => {
                                    assert!(arm != "v2" || q["purpose"] != "Recall", "recall displaced a plan");
                                    4
                                }
                                "failure_inquiry" if ["Bought", "Applied"].contains(&q["report"]["status"].as_str().unwrap()) => 5,
                                _ => continue,
                            };
                            notes[i] += 1;
                        }
                        if s.g.dead() { died = t; break; }
                    }
                    rows.push(format!("{n}\t{set}\t{seed}\t{arm}\t{died}\t{}\t{}\t{}\t{low}\t{}",
                        last.harvests - start.harvests, last.toxic - start.toxic_harvests, last.atp,
                        notes.map(|x| x.to_string()).join("\t")));
                }
            }
            (rows, trace)
        }).unwrap()).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (rows, trace): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
    save(&out, "fix_runs.tsv", "job\tset\tseed\tarm\tdied\tharvests\ttoxic\tatp\tlowest_atp\topened\tanswered\tused\tunknown_answered\treplaced\tfailure_acts", rows.concat());
    save(&out, "fix_trace.tsv", "tick\tarm\taction\tnode\tatp\tharvests", trace.concat());
}

/// Protocol: research/SURVIVE_PROTOCOL.md. Version 4 in the life of the published agent.
#[test]
#[ignore = "run with the birth fixture and MEMORY_MAP_OUT"]
fn survive_published() {
    const LAST: usize = 3492;
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let p = published(LAST - TICKS);
    // Set, seed, first tick. Seed 0 keeps the published draws.
    let mut jobs = vec![("published", 0u64, 437usize)];
    for seed in 1..=64 { jobs.push(("new", seed, 2837)); }
    let (p, jobs) = (&p, &jobs);
    let rows: Vec<String> = std::thread::scope(|scope| {
        (0..5).map(|w| std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(scope, move || {
            let mut rows = Vec::new();
            for (n, &(set, seed, first)) in jobs.iter().enumerate().filter(|(n, _)| n % 5 == w) {
                let mut stream = graph::seeded_draws(seed);
                let draws: Vec<f64> = (first..=LAST).map(|t| if seed == 0 { p.draws[t].unwrap() } else { stream() }).collect();
                for (arm, set_v4) in [("base", 0), ("v4", 6)] {
                    let mut s = unpack(&p.before[first]);
                    s.g.map_stop_inquiry();
                    s.g.hungry_survive(set_v4);
                    let start = s.g.now();
                    let (mut low, mut sum) = (s.g.atp(), 0.0);
                    for t in first..=LAST {
                        if s.g.dead() { break; }
                        let (x, _) = step(&mut s, p.identity, t, Some(draws[t - first]));
                        low = low.min(x.atp);
                        sum += x.atp;
                    }
                    let e = s.g.now();
                    rows.push(format!("{n}\t{set}\t{seed}\t{arm}\t{}\t{}\t{}\t{}\t{}\t{low}\t{:.2}", u8::from(!s.g.dead()), s.g.surv(),
                        e.harvests - start.harvests, e.toxic_harvests - start.toxic_harvests, e.moves - start.moves, sum / (LAST - first + 1) as f64));
                }
            }
            rows
        }).unwrap()).collect::<Vec<_>>().into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    save(&out, "survive_published.tsv", "job\tset\tseed\tarm\talive\tlife\tharvests\ttoxic\tmoves\tlowest_atp\tmean_atp", rows);
}
