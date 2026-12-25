// Real weather feeds her. Every six hours she goes out for food or stays in. If it stays dry she comes back with food, if it rains
// she comes back wet, and that costs the more the rarer rain is here: going always or going by chance brings nothing on the whole,
// living costs something every time. Only one who knows when it will rain can live. The rain is what really fell.
// ./feeds DIR old|third NIGHTS LIVING
//   old: ancestors at the twelve first airports, children at the fifteen fresh ones; third: ancestors at all twenty-seven,
//   children at the twelve third ones. Ancestors live 2016-2019, children are born on the first of every month of 2022-2024 and
//   live a year at most.
mod weather;
mod ruler;
#[allow(dead_code)]
mod senses;
use senses::*;
use weather::*;

const START: f64 = 15.0;
const FULL: f64 = 30.0;
/// After so many meals she thinks over all she has met.
const REST: usize = 120;

struct Life { name: &'static str, all: Vec<Moment>, raw: Vec<Numbers> }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (third, nights, living) = (a[2] == "third", a[3].parse::<usize>().unwrap(), a[4].parse::<f64>().unwrap());
    let old: Vec<(&str, &str, f64)> = if third { STATIONS.iter().chain(&FRESH).copied().collect() } else { STATIONS.to_vec() };
    let new: Vec<(&str, &str, f64)> = if third { THIRD.to_vec() } else { FRESH.to_vec() };
    let read = |s: &[(&'static str, &'static str, f64)], to: usize| -> Vec<Life> { std::thread::scope(|t| { let h: Vec<_> = s.iter().map(|&(id, name, lon)| { let a = &a; t.spawn(move || { let h = load(&a[1], id, 2016..=to); let all = moments(&h, lon); let raw = all.iter().map(|m| numbers(&h, lon, m.hour)).collect(); Life { name, all, raw } }) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect() }) };
    let (old, new) = (read(&old, 2020), read(&new, 2025));
    let mut looks: Vec<(usize, usize, usize)> = old.iter().enumerate().flat_map(|(p, l)| l.all.iter().enumerate().filter(move |(i, m)| (i + p) % 16 == 0 && m.year < 2020 && m.y[0] != 0).map(move |(i, m)| (m.hour, p, i)).collect::<Vec<_>>()).collect();
    looks.sort_unstable();
    let dice = |s: u64| { let mut seed = s; move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 } };
    let past: Vec<(&Numbers, f64)> = looks.iter().map(|l| (&old[l.1].raw[l.2], f64::from(old[l.1].all[l.2].y[0]))).collect();
    let after: Vec<std::collections::HashMap<usize, i8>> = old.iter().map(|l| l.all.iter().map(|m| (m.hour, m.y[0])).collect()).collect();
    let odd: Vec<(&Numbers, f64)> = looks.iter().filter_map(|l| after[l.1].get(&(l.0 + 364 * 24)).filter(|y| **y != 0).map(|y| (&old[l.1].raw[l.2], f64::from(*y)))).collect();
    let (truth, lie) = std::thread::scope(|t| { let (p, o) = (&past, &odd); let x = t.spawn(move || ponders(p, 200, true, usize::MAX, &mut dice(5))); let y = t.spawn(move || ponders(o, 200, true, usize::MAX, &mut dice(6))); (x.join().unwrap(), y.join().unwrap()) });
    println!("series\tworld\tarm\ta\tyear\talive\tfood\tout\twet\tborn");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| for _ in 0..5 { s.spawn(|| loop {
        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(l) = new.get(k) else { break };
        // How often it rains here, from the years before any of the children; the body feels it as the price of getting wet.
        let known: Vec<&Moment> = l.all.iter().filter(|m| m.year < 2022 && m.y[0] != 0).collect();
        let often = known.iter().filter(|m| m.y[0] > 0).count() as f64 / known.len() as f64;
        let price = (1.0 - often) / often;
        let mut cell = vec![(often * 5.0, 5.0); 8 * 13];
        for m in &known { let c = &mut cell[m.month * 8 + m.clock]; c.0 += f64::from(u8::from(m.y[0] > 0)); c.1 += 1.0; }
        let steps: Vec<usize> = (0..l.all.len()).filter(|&i| l.all[i].hour % 6 == 0 && l.all[i].y[0] != 0 && l.all[i].year >= 2022).collect();
        for arm in ["heir", "heir_still", "blank", "false", "usual", "always", "chance", "knows_all"] {
            let root = match arm { "heir" | "heir_still" => Some(&truth), "false" => Some(&lie), _ => None };
            for born in 0..36 {
                let (year, month) = (2022 + born / 12, born % 12 + 1);
                let Some(first) = steps.iter().position(|&i| (l.all[i].year, l.all[i].month) >= (year, month)) else { continue };
                let mut draw = dice(1000 + born as u64 * 77 + k as u64);
                let (mut food, mut lived, mut out, mut wet, mut all_food) = (START, 0usize, 0usize, 0usize, 0.0);
                let mut met: Vec<(&Numbers, f64)> = vec![];
                let mut own: Option<Knows> = None;
                let from = l.all[steps[first]].hour;
                let mut end = 365.0;
                for &i in steps[first..].iter().take_while(|&&i| l.all[i].hour < from + 365 * 24) {
                    let (m, n) = (&l.all[i], &l.raw[i]);
                    lived += 1;
                    let rains = m.y[0] > 0;
                    let fears = match arm {
                        "usual" => { let c = cell[m.month * 8 + m.clock]; c.0 / c.1 }
                        "always" => 0.0,
                        "chance" => if draw() < 0.5 { 0.0 } else { 1.0 },
                        "knows_all" => f64::from(u8::from(rains)),
                        // Before she knows anything she goes out: food comes from nowhere else.
                        "blank" => own.as_ref().map_or(0.0, |o| (1.0 + o.says(n)) / 2.0),
                        _ => (1.0 + (root.unwrap().says(n) + own.as_ref().map_or(0.0, |o| o.says(n))).clamp(-1.0, 1.0)) / 2.0,
                    };
                    // Out for one share of food against the price of getting wet.
                    if (1.0 - fears) - fears * price > 0.0 { out += 1; let got = if rains { wet += 1; -price } else { 1.0 }; food = (food + got).min(FULL); all_food += got; }
                    food -= living * (1.0 - often);
                    met.push((n, f64::from(m.y[0]) - root.map_or(0.0, |r| r.says(n))));
                    if food <= 0.0 { end = (m.hour - from) as f64 / 24.0; break; }
                    if matches!(arm, "heir" | "blank" | "false") && lived % REST == 0 { own = Some(ponders(&met, nights, true, usize::MAX, &mut draw)); }
                }
                println!("w\t{}\t{arm}\t0\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{born}", l.name, end / 365.0, u8::from(food > 0.0), all_food / lived as f64 / (1.0 - often), out as f64 / lived as f64, wet as f64 / out.max(1) as f64);
            }
        }
        eprintln!("{}: rain in {:.0} of 100 steps, getting wet costs {price:.1}", l.name, often * 100.0);
    }); });
}
