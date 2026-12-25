// Does she understand real weather better with senses she has invented herself than with the sixteen signs we gave her?
// ./invent DIR TRAIN_FROM TRAIN_TO TEST_FROM TEST_TO SET(old|fresh|third) LOOK_EVERY NIGHTS
mod weather;
mod ruler;
#[allow(dead_code)]
mod seasoned;
mod senses;
use senses::*;
use weather::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (train, test, every, nights) = (n(2)..=n(3), n(4)..=n(5), n(7), n(8));
    let stations: &[(&str, &str, f64)] = match a[6].as_str() { "old" => &STATIONS, "fresh" => &FRESH, "third" => &THIRD, _ => panic!("which places?") };
    println!("series\tworld\task\tpairs\tline\tgiven\town\trandom\tghost\tsenses\ttried");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| for _ in 0..5 { s.spawn(|| loop {
        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some((id, name, lon)) = stations.get(k) else { break };
        let all = load(&a[1], id, *train.start()..=*test.end());
        let life = moments(&all, *lon);
        let past: Vec<Moment> = life.iter().filter(|m| train.contains(&m.year)).step_by(every).copied().collect();
        let later: Vec<Moment> = life.iter().filter(|m| test.contains(&m.year)).copied().collect();
        let raw = |v: &[Moment]| -> Vec<Numbers> { v.iter().map(|m| numbers(&all, *lon, m.hour)).collect() };
        let (raw_past, raw_later) = (raw(&past), raw(&later));
        let at: std::collections::HashMap<usize, usize> = later.iter().enumerate().map(|(i, m)| (m.hour, i)).collect();
        let mut seed = 21u64 ^ lon.to_bits();
        let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        // The grown organ on the signs we gave.
        let (mut ideas, mut things) = (seasoned::Ideas::new(SIGNS as u32), vec![seasoned::Grasp::default(); ASKS]);
        for m in &past { for q in 0..ASKS { if m.y[q] != 0 { ideas.learns(&mut things[q], m.x, f64::from(m.y[q])); } } for _ in 0..4 { ideas.thinks(&mut draw); } }
        let year: std::collections::HashMap<usize, [i8; ASKS]> = life.iter().map(|m| (m.hour, m.y)).collect();
        // Ordinary regression on the bare numbers and their squares; an empty number counts as its mean.
        let k = NUMBERS;
        let mean: Vec<f64> = (0..k).map(|i| { let v: Vec<f64> = raw_past.iter().map(|r| f64::from(r[i])).filter(|v| !v.is_nan()).collect(); v.iter().sum::<f64>() / v.len().max(1) as f64 }).collect();
        let wide: Vec<f64> = (0..k).map(|i| { let v: Vec<f64> = raw_past.iter().map(|r| f64::from(r[i])).filter(|v| !v.is_nan()).collect(); (v.iter().map(|x| (x - mean[i]).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt().max(1e-6) }).collect();
        let row = |r: &Numbers| -> Vec<f64> { let z: Vec<f64> = (0..k).map(|i| if r[i].is_nan() { 0.0 } else { ((f64::from(r[i]) - mean[i]) / wide[i]).clamp(-4.0, 4.0) }).collect(); std::iter::once(1.0).chain(z.iter().copied()).chain(z.iter().map(|v| v * v - 1.0)).collect() };
        for q in 0..ASKS {
            let r = ruler::measure(&past, &later, q);
            let known: Vec<(&Numbers, f64)> = past.iter().zip(&raw_past).filter(|p| p.0.y[q] != 0).map(|(m, r)| (r, f64::from(m.y[q]))).collect();
            let w = ruler::fit(&known.iter().map(|(r, y)| (row(r), *y)).collect::<Vec<_>>(), 20.0);
            let line = r.skill(&later, q, |m| row(&raw_later[at[&m.hour]]).iter().zip(&w).map(|(a, b)| a * b).sum());
            let given = r.skill(&later, q, |m| things[q].says(m.x));
            let own = ponders(&known, nights, true, usize::MAX, &mut draw);
            let random = ponders(&known, nights, false, own.uses.len(), &mut draw);
            // The ghost learns what followed on that day and hour of the next year.
            let odd: Vec<(&Numbers, f64)> = past.iter().zip(&raw_past).filter_map(|(m, r)| year.get(&(m.hour + 364 * 24)).filter(|y| y[q] != 0 && train.contains(&(m.year + 1))).map(|y| (r, f64::from(y[q])))).collect();
            let ghost = ponders(&odd, nights / 3, true, usize::MAX, &mut draw);
            let judge = |k: &Knows| r.skill(&later, q, |m| k.says(&raw_later[at[&m.hour]]));
            println!("w\t{name}\t{}\t{:.4}\t{line:.4}\t{given:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{:.0}", ASK[q], r.pairs, judge(&own), judge(&random), judge(&ghost), own.uses.len(), own.tried);
            if k == NUMBERS && (*name == "New York" || *name == "Tampa") { let mut u = own.uses.clone(); u.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs())); eprintln!("{name}, {}: {}", ASK[q], u.iter().take(5).map(|(t, w)| format!("{w:+.2} [{}]", t.iter().map(Sense::told).collect::<Vec<_>>().join(" x "))).collect::<Vec<_>>().join("; ")); }
        }
    }); });
}
