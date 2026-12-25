// Senses thought up together. The ancestors lived in many real places and invented their senses in one common mind; the child is
// born where none of them has been, has all of it from birth, and learns only what is different at her home.
// ./kin DIR old|third LOOK_EVERY NIGHTS
//   old: ancestors at the twelve first airports, children at the fifteen fresh ones; answers of 2020-2021, childhood 2018-2019;
//   third: ancestors at all twenty-seven, children at the twelve third ones; answers of 2022-2025, childhood 2020-2021.
mod weather;
mod ruler;
#[allow(dead_code)]
mod senses;
use senses::*;
use weather::*;

struct Life { name: &'static str, all: Vec<Moment>, raw: Vec<Numbers> }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (third, every, nights) = (a[2] == "third", a[3].parse::<usize>().unwrap(), a[4].parse::<usize>().unwrap());
    let old: Vec<(&str, &str, f64)> = if third { STATIONS.iter().chain(&FRESH).copied().collect() } else { STATIONS.to_vec() };
    let new: Vec<(&str, &str, f64)> = if third { THIRD.to_vec() } else { FRESH.to_vec() };
    let (birth, test) = if third { (2020, 2022..=2025) } else { (2018, 2020..=2021) };
    let read = |s: &[(&'static str, &'static str, f64)]| -> Vec<Life> { std::thread::scope(|t| { let h: Vec<_> = s.iter().map(|&(id, name, lon)| { let (a, last) = (&a, *test.end()); t.spawn(move || { let h = load(&a[1], id, 2016..=last); let all = moments(&h, lon); let raw = all.iter().map(|m| numbers(&h, lon, m.hour)).collect(); Life { name, all, raw } }) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect() }) };
    let (old, new) = (read(&old), read(&new));
    // All looks of the ancestors in the order of time.
    let mut looks: Vec<(usize, usize, usize)> = old.iter().enumerate().flat_map(|(p, l)| l.all.iter().enumerate().filter(move |(i, m)| (i + p) % 16 == 0 && m.year < birth).map(move |(i, m)| (m.hour, p, i)).collect::<Vec<_>>()).collect();
    looks.sort_unstable();
    let dice = |s: u64| { let mut seed = s; move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 } };
    println!("series\tworld\task\tbirth\tadult\tblank\tfalse\tfalse_adult\tgiven_birth\tthoughts\tlooks");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| for _ in 0..5 { s.spawn(|| loop {
        let q = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if q >= ASKS { break; }
        let mut draw = dice(77 + q as u64);
        let past: Vec<(&Numbers, f64)> = looks.iter().filter(|l| old[l.1].all[l.2].y[q] != 0).map(|l| (&old[l.1].raw[l.2], f64::from(old[l.1].all[l.2].y[q]))).collect();
        let truth = ponders(&past, nights, true, usize::MAX, &mut draw);
        // "false": the ancestors took what followed on that day and hour of the next year for the answer.
        let after: Vec<std::collections::HashMap<usize, i8>> = old.iter().map(|l| l.all.iter().filter(|m| m.year <= birth).map(|m| (m.hour, m.y[q])).collect()).collect();
        let odd: Vec<(&Numbers, f64)> = looks.iter().filter_map(|l| after[l.1].get(&(l.0 + 364 * 24)).filter(|y| **y != 0).map(|y| (&old[l.1].raw[l.2], f64::from(*y)))).collect();
        let lie = ponders(&odd, nights, true, usize::MAX, &mut draw);
        // The same ancestors with the sixteen signs we gave and all their pairs, by ordinary regression.
        let sets: Vec<u16> = std::iter::once(0).chain((0..SIGNS).map(|i| 1 << i)).chain((0..SIGNS).flat_map(|i| (0..i).map(move |j| 1 << i | 1 << j))).collect();
        let row = |x: u16| sets.iter().map(|f| ruler::sign(x, *f)).collect::<Vec<f64>>();
        let w = ruler::fit(&looks.iter().map(|l| &old[l.1].all[l.2]).filter(|m| m.y[q] != 0).map(|m| (row(m.x), f64::from(m.y[q]))).collect::<Vec<_>>(), 20.0);
        for l in &new {
            let child: Vec<(usize, f64)> = l.all.iter().enumerate().filter(|(_, m)| m.year >= birth && m.year < *test.start()).step_by(every).filter(|(_, m)| m.y[q] != 0).map(|(i, m)| (i, f64::from(m.y[q]))).collect();
            let learns = |root: Option<&Knows>, draw: &mut dyn FnMut() -> f64| { let v: Vec<(&Numbers, f64)> = child.iter().map(|(i, y)| (&l.raw[*i], y - root.map_or(0.0, |r| r.says(&l.raw[*i])))).collect(); ponders(&v, nights, true, usize::MAX, &mut || draw()) };
            let (own, blank, own_lie) = (learns(Some(&truth), &mut draw), learns(None, &mut draw), learns(Some(&lie), &mut draw));
            // The ruler: always saying what was usual here before.
            let known: Vec<f64> = l.all.iter().filter(|m| m.year < *test.start() && m.y[q] != 0).map(|m| f64::from(m.y[q])).collect();
            let mean = known.iter().sum::<f64>() / known.len() as f64;
            let skill = |f: &dyn Fn(usize) -> f64| { let (mut e, mut b) = (0.0, 0.0); for (i, m) in l.all.iter().enumerate().filter(|(_, m)| test.contains(&m.year) && m.y[q] != 0) { let y = f64::from(m.y[q]); e += (y - f(i).clamp(-1.0, 1.0)).powi(2); b += (y - mean).powi(2); } 1.0 - e / b };
            println!("w\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}", l.name, ASK[q], skill(&|i| truth.says(&l.raw[i])), skill(&|i| truth.says(&l.raw[i]) + own.says(&l.raw[i])), skill(&|i| blank.says(&l.raw[i])), skill(&|i| lie.says(&l.raw[i])),
                skill(&|i| lie.says(&l.raw[i]) + own_lie.says(&l.raw[i])), skill(&|i| row(l.all[i].x).iter().zip(&w).map(|(a, b)| a * b).sum()), truth.uses.len(), past.len());
        }
        let mut u = truth.uses.clone();
        u.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        eprintln!("{}: {}", ASK[q], u.iter().take(7).map(|(t, w)| format!("{w:+.2} [{}]", t.iter().map(Sense::told).collect::<Vec<_>>().join(" x "))).collect::<Vec<_>>().join("; "));
    }); });
}
