// One mind, many bodies, real weather, no ancestors. Bodies are born empty on the same day in different cities and live as in
// feeds.rs: out for food or in, and the rain is what really fell. What one body meets, the mind of all remembers. How many
// bodies does it take to understand the rain before hunger takes them?
// ./together DIR all|third NIGHTS LIVING
mod weather;
mod ruler;
#[allow(dead_code)]
mod senses;
use senses::*;
use weather::*;

const START: f64 = 15.0;
const FULL: f64 = 30.0;
/// The mind thinks over all it has met every five days, if it has met a tenth more since the last time.
const REST: usize = 20;

struct Life { all: Vec<Moment>, raw: Vec<Numbers>, at: std::collections::HashMap<usize, usize>, often: f64 }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (third, nights, living) = (a[2] == "third", a[3].parse::<usize>().unwrap(), a[4].parse::<f64>().unwrap());
    let cities: Vec<(&str, &str, f64)> = if third { THIRD.to_vec() } else { STATIONS.iter().chain(&FRESH).copied().collect() };
    let lives: Vec<Life> = std::thread::scope(|t| { let h: Vec<_> = cities.iter().map(|&(id, _, lon)| { let a = &a; t.spawn(move || {
        let h = load(&a[1], id, 2016..=2025);
        let all: Vec<Moment> = moments(&h, lon).into_iter().filter(|m| m.hour % 6 == 0 && m.y[0] != 0).collect();
        let known: Vec<&Moment> = all.iter().filter(|m| m.year < 2022).collect();
        let often = known.iter().filter(|m| m.y[0] > 0).count() as f64 / known.len() as f64;
        Life { raw: all.iter().map(|m| numbers(&h, lon, m.hour)).collect(), at: all.iter().enumerate().map(|(i, m)| (m.hour, i)).collect(), all, often }
    }) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect() });
    let n = cities.len();
    let first = lives.iter().flat_map(|l| l.all.iter()).filter(|m| m.year >= 2022).map(|m| m.hour).min().unwrap();
    println!("series\tworld\tarm\ta\tyear\talive\tbodies");
    let next = std::sync::atomic::AtomicUsize::new(0);
    // Every world: a day of birth and an order of cities; the mind of `k` bodies takes the first `k`.
    std::thread::scope(|s| for _ in 0..5 { s.spawn(|| loop {
        let w = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if w >= 36 { break; }
        let mut seed = 991u64 + w as u64 * 7919;
        let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        for _ in 0..8 { draw(); }
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() { let j = (draw() * (i + 1) as f64) as usize; order.swap(i, j); }
        let born = first + w * 30 * 24;
        let sizes: &[usize] = if third { &[1, 3, 6, 12] } else { &[1, 3, 6, 12, 27] };
        // "apart": the same bodies, each with a mind of its own. "muddled": one mind, but it is told another body's rain.
        for (arm, k) in sizes.iter().map(|k| ("one", *k)).chain([("apart", 12), ("muddled", 12)]) {
            let minds = if arm == "apart" { k } else { 1 };
            let mut knows: Vec<Option<Knows>> = (0..minds).map(|_| None).collect();
            let mut met: Vec<Vec<(&Numbers, f64)>> = vec![vec![]; minds];
            let mut thought = vec![0usize; minds];
            let mut bodies: Vec<(usize, f64, Option<usize>)> = order[..k].iter().map(|&c| (c, START, None)).collect();
            for t in 0..365 * 4 {
                let h = born + t * 6;
                let mut now: Vec<(usize, usize)> = vec![];
                for (b, body) in bodies.iter_mut().enumerate() {
                    if body.2.is_some() { continue; }
                    let l = &lives[body.0];
                    let Some(&i) = l.at.get(&h) else { continue };
                    let (x, rains, price) = (&l.raw[i], l.all[i].y[0] > 0, (1.0 - l.often) / l.often);
                    // Before it knows anything the mind sends them out: food comes from nowhere else.
                    let fears = knows[b.min(minds - 1)].as_ref().map_or(0.0, |k| (1.0 + k.says(x)) / 2.0);
                    if (1.0 - fears) - fears * price > 0.0 { body.1 = (body.1 + if rains { -price } else { 1.0 }).min(FULL); }
                    body.1 -= living * (1.0 - l.often);
                    now.push((b, i));
                    if body.1 <= 0.0 { body.2 = Some(t); }
                }
                for (j, &(b, i)) in now.iter().enumerate() {
                    let l = &lives[bodies[b].0];
                    let told = if arm == "muddled" { let (b, i) = now[(j + 1 + (draw() * (now.len().max(2) - 1) as f64) as usize) % now.len()]; lives[bodies[b].0].all[i].y[0] } else { l.all[i].y[0] };
                    met[b.min(minds - 1)].push((&l.raw[i], f64::from(told)));
                }
                if t % REST == REST - 1 { for ((m, k), was) in met.iter().zip(&mut knows).zip(&mut thought) { if m.len() >= 96 && m.len() * 10 >= *was * 11 && m.iter().any(|x| x.1 > 0.0) { *was = m.len(); *k = Some(ponders(m, nights, true, usize::MAX, &mut draw)); } } }
                if bodies.iter().all(|b| b.2.is_some()) { break; }
            }
            let year = bodies.iter().map(|b| b.2.map_or(1.0, |t| t as f64 / 1460.0)).sum::<f64>() / k as f64;
            println!("w\t{w}\t{arm}{k}\t0\t{year:.4}\t{:.4}\t{k}", bodies.iter().filter(|b| b.2.is_none()).count() as f64 / k as f64);
        }
    }); });
}
