//! Which parts of the agent help it to survive when food is scarce?
//! Protocol: research/HUNGRY_WORLD_PROTOCOL.md. Tests only, no owner data.
use super::*;
use graph::Part;
use std::io::Write;

const LAST: usize = 1200;
const FLOORS: [u32; 5] = [8, 24, 32, 40, 48];
const PARTS: [Part; 8] = [Part::Full, Part::NoDates, Part::NoMap, Part::NoPoisonMemory, Part::NoMemory,
                          Part::NoHeritage, Part::KnownPoison, Part::InquiryV2];
#[derive(Clone, Copy)]
enum Run { Part(Part), Flags(usize), SelfEvaluation, Base(Part), Survive(u8, Part) }

fn live(w: &graph::Hungry, series: &str, index: usize, run: Run) -> String {
    let part = if let Run::Part(p) | Run::Base(p) | Run::Survive(_, p) = run { p } else { Part::Full };
    let mut g = w.birth(part);
    if let Run::Flags(i) = run { g.set_lineage_flags([i & 1 != 0, i & 2 != 0, i & 4 != 0]); }
    if let Run::Survive(set, _) = run { g.hungry_survive(set); }
    if let Run::Base(_) | Run::Survive(..) = run { g.set_lineage_flags([false, true, false]); }
    let mut ep = port::Endpoint::new([0; 32]);
    let draws = graph::nl1_draws(&format!("HUNGRY1|{series}|swaps|{index}"), LAST);
    let (mut fees, mut notes, mut switched, mut imagined) = (0, [0u32; 3], 0, 0);
    while !g.dead() && g.t() < LAST {
        let t = g.t() + 1;
        if matches!(run, Run::SelfEvaluation) && t <= 400 && (t - 1) % 25 == 0 {
            switched += u32::from(nl_evaluate_counted(&mut g, &ep, [0; 32], 0, t as u64 - 1, index, t, true, &mut imagined).is_some());
        }
        if draws[t - 1] < 1.0 / 200.0 { g.swap_imagined_poison(); }
        g.hungry_before_tick(part);
        let clock = (t > 400).then_some(temporal::ClockPolicy::Rolling399After400 {});
        let auth = intent_executor::Authority { identity: [0; 32], epoch: 0, operation: t as u64 };
        let (_, _, x) = intent_executor::cycle_with_clock(&mut g, &mut ep, auth, None, &mut |_, _, _| Ok(()), true, clock)
            .unwrap_or_else(|e| panic!("{series} {index} tick {t}: {e}"));
        fees += u32::from(x.repair.is_some());
        for q in g.forecast_journal().as_array().into_iter().flatten() {
            match q["kind"].as_str().unwrap() {
                "used" => notes[0] += 1,
                "chose" if q["selected"] != q["ordinary"] => notes[1] += 1,
                "unknown_answered" => notes[2] += 1,
                _ => {}
            }
        }
    }
    let s = g.now();
    let alive = u8::from(!g.dead());
    format!("{alive}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{fees}\t{}\t{}\t{}\t{switched}\t{imagined}", g.surv(), s.harvests, s.toxic_harvests,
        s.moves, s.inspects, s.cultivations, g.atp(), notes[0], notes[1], notes[2])
}

fn sweep(series: &str, jobs: Vec<(usize, u32, Vec<(String, Run)>)>) -> Vec<String> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (jobs, next, label) = (&jobs, &next, &format!("HUNGRY1|{series}|world"));
    let mut rows: Vec<(usize, String)> = std::thread::scope(|scope| {
        (0..5).map(|_| std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(scope, move || {
            let mut rows = Vec::new();
            loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((index, floor, runs)) = jobs.get(n) else { break rows };
                let w = graph::Hungry::new(label, *index, *floor);
                for (name, run) in runs {
                    rows.push((n, format!("{series}\t{index}\t{floor}\t{name}\t{}", live(&w, series, *index, *run))));
                }
            }
        }).unwrap()).collect::<Vec<_>>().into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    rows.sort_by_key(|r| r.0);
    rows.into_iter().map(|r| r.1).collect()
}
fn parts() -> Vec<(String, Run)> { PARTS.iter().map(|p| (format!("{p:?}"), Run::Part(*p))).collect() }
fn flags() -> Vec<(String, Run)> { (0..8).map(|i| (format!("Flags{i}"), Run::Flags(i))).collect() }

#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_smoke() {
    let mut runs = parts();
    runs.extend(flags());
    runs.push(("SelfEvaluation".into(), Run::SelfEvaluation));
    let rows = sweep("smoke", [8, 48].into_iter().flat_map(|f| (0..3).map(move |i| (i, f))).map(|(i, f)| (i, f, runs.clone())).collect());
    assert_eq!(rows.len(), 6 * 17);
    println!("smoke: {} runs completed", rows.len());
}

const HEAD: &str = "series\tworld\tfloor\tarm\talive\tlife\tharvests\ttoxic\tmoves\tinspects\tcultivations\tatp\trepairs\tused\treplaced\tunknown_answered\tswitched\timagined";

#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_world() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let mut all = sweep("pick", FLOORS.iter().flat_map(|&f| (0..128).map(move |i| (i, f, vec![("Full".into(), Run::Part(Part::Full))]))).collect());
    let alive = |f: u32| all.iter().map(|r| r.split('\t').collect::<Vec<_>>())
        .filter(|c| c[2] == f.to_string() && c[4] == "1").count();
    let main = *FLOORS.iter().min_by_key(|&&f| alive(f).abs_diff(64)).unwrap();
    println!("alive of 128 by level: {:?}; main level {main}", FLOORS.map(|f| (f, alive(f))));
    let jobs = FLOORS.iter().flat_map(|&f| (0..256).map(move |i| {
        let mut runs = parts();
        if f == main {
            runs.extend(flags());
            if i < 64 { runs.push(("SelfEvaluation".into(), Run::SelfEvaluation)); }
        }
        (i, f, runs)
    })).collect();
    all.extend(sweep("test", jobs));
    let mut file = File::create(out.join("hungry.tsv")).unwrap();
    writeln!(file, "{HEAD}\n{}", all.join("\n")).unwrap();
}

/// Exploratory, written after the main result. Checks the bench against the historical birth and
/// asks whether these worlds can be survived at all.
#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_check() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next = &next;
    let mut rows: Vec<String> = std::thread::scope(|scope| {
        (0..5).map(|_| std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(scope, move || {
            let mut rows = Vec::new();
            loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 257 {
                    // The historical life in core: its own swaps, self-evaluation, 400 ticks.
                    let k = if n == 256 { TERRITORY_INDEX } else { n };
                    let heritage = graph::stand_heritage(TERRITORY, k, 2);
                    let (s, log, _) = lineage_life_core(k, heritage.as_ref(), false);
                    rows.push(format!("historical\t{k}\t8\t{}\t{}\t{}", s["surv"], s["alive_at_400"], log["switches"].as_array().unwrap().len()));
                } else if n < 257 + 5 * 64 {
                    let (i, f) = ((n - 257) % 64, FLOORS[(n - 257) / 64]);
                    let w = graph::Hungry::new("HUNGRY1|test|world", i, f);
                    let life = w.solvable(&graph::nl1_draws(&format!("HUNGRY1|test|swaps|{i}"), LAST), LAST);
                    rows.push(format!("planner\t{i}\t{f}\t{life}\t{}\t0", life >= 400));
                } else { break rows; }
            }
        }).unwrap()).collect::<Vec<_>>().into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    rows.sort();
    let mut f = File::create(out.join("hungry_check.tsv")).unwrap();
    writeln!(f, "source\tworld\tfloor\tlife\talive_400\tswitches\n{}", rows.join("\n")).unwrap();
}

/// Protocol: research/HUNGRY_WORLD_CONFIRM_PROTOCOL.md.
#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_confirm() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let mut runs: Vec<(String, Run)> = PARTS.iter().map(|p| (format!("{p:?}"), Run::Base(*p))).collect();
    runs.push(("Old".into(), Run::Flags(1)));
    runs.push(("SelfEvaluation".into(), Run::SelfEvaluation));
    let rows = sweep("confirm", (0..256).map(|i| (i, 8, runs.clone())).collect());
    let mut f = File::create(out.join("hungry_confirm.tsv")).unwrap();
    writeln!(f, "{HEAD}\n{}", rows.join("\n")).unwrap();
}

/// Exploratory autopsy on development worlds. One line per tick, with the hidden world.
#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_autopsy() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next = &next;
    let mut rows: Vec<(usize, String)> = std::thread::scope(|scope| {
        (0..5).map(|_| std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(scope, move || {
            let mut rows = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= 64 { break rows; }
                let w = graph::Hungry::new("HUNGRY1|dev|world", i, 8);
                let draws = graph::nl1_draws(&format!("HUNGRY1|dev|swaps|{i}"), LAST);
                let best = w.solvable(&draws, LAST);
                let mut g = w.birth(Part::Full);
                g.set_lineage_flags([false, true, false]);
                g.hungry_survive(std::env::var("SURVIVE").map_or(0, |v| v.parse().unwrap()));
                let mut ep = port::Endpoint::new([0; 32]);
                while !g.dead() && g.t() < LAST {
                    let t = g.t() + 1;
                    if draws[t - 1] < 1.0 / 200.0 { g.swap_imagined_poison(); }
                    let clock = (t > 400).then_some(temporal::ClockPolicy::Rolling399After400 {});
                    let auth = intent_executor::Authority { identity: [0; 32], epoch: 0, operation: t as u64 };
                    let (x, _, e) = intent_executor::cycle_with_clock(&mut g, &mut ep, auth, None, &mut |_, _, _| Ok(()), true, clock).unwrap();
                    rows.push((i, format!("{i}\t{best}\t{t}\t{}\t{}\t{}\t{}\t{}\t{}", x.action, e.repair.is_some(), x.node, x.atp, x.toxic_harvests, g.autopsy())));
                }
            }
        }).unwrap()).collect::<Vec<_>>().into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    rows.sort_by_key(|r| r.0);
    let mut f = File::create(out.join("autopsy.tsv")).unwrap();
    writeln!(f, "world\tplanner\tt\taction\trepair\tnode\tatp\ttoxic\ttarget\tptox\tsources").unwrap();
    for r in rows { writeln!(f, "{}", r.1).unwrap(); }
}

/// Development only: combinations of the switches on worlds that are never used for a claim.
#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_develop() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let sets = std::env::var("SETS").unwrap_or_else(|_| "0,6".into());
    let runs: Vec<(String, Run)> = sets.split(',').map(|s| match s.split_at_checked(1) {
        Some(("K", n)) => (s.into(), Run::Survive(n.parse().unwrap(), Part::KnownPoison)),
        Some(("F", n)) => (s.into(), Run::Survive(n.parse().unwrap(), Part::FreeCheck)),
        _ => (format!("S{s}"), Run::Survive(s.parse().unwrap(), Part::Full)),
    }).collect();
    let rows = sweep("dev", (0..1024).map(|i| (i, 8, runs.clone())).collect());
    let mut f = File::create(out.join("develop.tsv")).unwrap();
    writeln!(f, "{HEAD}\n{}", rows.join("\n")).unwrap();
}

const V4: u8 = 6;

/// Protocol: research/SURVIVE_PROTOCOL.md.
#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_improve() {
    let out = PathBuf::from(std::env::var_os("MEMORY_MAP_OUT").expect("output directory"));
    let jobs = (0..1024).map(|i| {
        let mut runs: Vec<(String, Run)> = vec![("Base".into(), Run::Survive(0, Part::Full)), ("V4".into(), Run::Survive(V4, Part::Full)),
            ("CultivateFirst".into(), Run::Survive(1, Part::Full)), ("PlanOnly".into(), Run::Survive(2, Part::Full))];
        if i < 256 {
            runs.extend([Part::NoDates, Part::NoMap, Part::NoPoisonMemory, Part::NoHeritage, Part::KnownPoison]
                .map(|p| (format!("V4{p:?}"), Run::Survive(V4, p))));
        }
        (i, 8, runs)
    }).collect();
    let rows = sweep("improve", jobs);
    let mut f = File::create(out.join("improve.tsv")).unwrap();
    writeln!(f, "{HEAD}\n{}", rows.join("\n")).unwrap();
}
