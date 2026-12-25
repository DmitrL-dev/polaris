// In how many of the six-hour steps of every year does a station give a look at all? A look needs all instruments and the rain of the last hours
// (weather.rs), and a body at a station without looks gets no questions and no food. Only counts are printed, nothing of the weather.
// ./looks DIR FROM TO < lines "ID<TAB>LON..." > ID, the least share of a year, shares by years
#[allow(dead_code)]
mod weather;
use std::io::BufRead;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (from, to) = (a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap());
    let all: Vec<(String, f64)> = std::io::stdin().lock().lines().map_while(Result::ok).filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); Some((f[0].to_string(), f.get(1)?.parse().ok()?)) }).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| for _ in 0..4 { s.spawn(|| loop {
        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some((id, lon)) = all.get(k) else { break };
        let looks = weather::moments(&weather::load(&a[1], id, from..=to), *lon);
        let share: Vec<f64> = (from..=to).map(|y| looks.iter().filter(|m| m.year == y && m.hour % 6 == 0).count() as f64 / 4.0 / if y % 4 == 0 { 366.0 } else { 365.0 }).collect();
        println!("{id}\t{:.3}\t{}", share.iter().copied().fold(1.0, f64::min), share.iter().map(|s| format!("{s:.3}")).collect::<Vec<_>>().join(" "));
    }); });
}
