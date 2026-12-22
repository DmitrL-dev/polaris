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
enum Run { Part(Part), Flags(usize), SelfEvaluation }

fn live(w: &graph::Hungry, series: &str, index: usize, run: Run) -> String {
    let part = if let Run::Part(p) = run { p } else { Part::Full };
    let mut g = w.birth(part);
    if let Run::Flags(i) = run { g.set_lineage_flags([i & 1 != 0, i & 2 != 0, i & 4 != 0]); }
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

#[test]
#[ignore = "needs MEMORY_MAP_OUT"]
fn hungry_world() {
    const HEAD: &str = "series\tworld\tfloor\tarm\talive\tlife\tharvests\ttoxic\tmoves\tinspects\tcultivations\tatp\trepairs\tused\treplaced\tunknown_answered\tswitched\timagined";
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
