// Two rulers that we looked at after the exams. What does the usual weather of the month and hour score alone, in the cities of every exam,
// if it is counted from every look of the past, one in three hours, and if it is counted from as few looks as the agent had? And what does
// ordinary regression on our signs and their pairs score in the first exam, with a look every two days, if the amount of shrinking is not
// fixed at 20 but chosen on the last fifth of the past, as in west/far.rs? Everything is measured from one constant, how often a thing happened
// in all looks before the test. In exam.rs that is so for all but pairs_same_looks, whose constant came from its own few looks and was a worse one.
// ./rulers DIR > series, world, arm, which, skill: one row for a city and a ruler
#[allow(dead_code)]
mod ruler;
#[allow(dead_code)]
mod weather;
use ruler::{fit, sign};
use weather::*;

type Row = (Vec<f64>, f64);

/// The squared errors of a forecast and those of a constant answer.
fn errors(later: &[&Moment], q: usize, mean: f64, says: impl Fn(&Moment) -> f64) -> (f64, f64) {
    later.iter().filter(|m| m.y[q] != 0).fold((0.0, 0.0), |s, m| { let y = f64::from(m.y[q]); (s.0 + (y - says(m).clamp(-1.0, 1.0)).powi(2), s.1 + (y - mean).powi(2)) })
}
fn average(past: &[&Moment], q: usize) -> f64 {
    let known: Vec<f64> = past.iter().filter(|m| m.y[q] != 0).map(|m| f64::from(m.y[q])).collect();
    known.iter().sum::<f64>() / known.len() as f64
}
/// How often it happened in this month at this hour. Five looks' worth of the average keep a rare hour from saying too much.
fn calendar(past: &[&Moment], q: usize, mean: f64) -> impl Fn(&Moment) -> f64 {
    let mut cell = vec![(mean * 5.0, 5.0); 13 * 24 / STEP];
    let at = |m: &Moment| m.month * 24 / STEP + m.clock;
    for m in past.iter().filter(|m| m.y[q] != 0) { let c = &mut cell[at(m)]; c.0 += f64::from(m.y[q]); c.1 += 1.0; }
    move |m| { let c = cell[at(m)]; c.0 / c.1 }
}
fn regression(known: &[Row], shrink: f64) -> impl Fn(&[f64]) -> f64 { let w = fit(known, shrink); move |x| x.iter().zip(&w).map(|(a, b)| a * b).sum() }

fn main() {
    let dir = std::env::args().nth(1).expect("./rulers DIR");
    let table = std::fs::read_to_string(format!("{dir}/stations.tsv")).unwrap();
    let cities: Vec<Vec<&str>> = table.lines().map(|l| l.split('\t').collect()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    println!("series\tworld\tarm\ta\tskill");
    std::thread::scope(|s| for _ in 0..4 { s.spawn(|| loop {
        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(c) = cities.get(k) else { break };
        let (name, set) = (c[1], c[4]);
        let first = if matches!(set, "fourth" | "fifth") { 2020 } else { 2016 };
        let all = moments(&load(&dir, c[0], first..=2025), c[3].parse().unwrap());
        // The exams in which thinking costs food ask every six hours and count all questions together, from the mean answer at those hours.
        let paid = set == "fifth";
        let past: Vec<&Moment> = all.iter().filter(|m| m.year <= 2021).collect();
        let later: Vec<&Moment> = all.iter().filter(|m| m.year >= 2022 && (!paid || m.hour % 6 == 0)).collect();
        let base: Vec<&Moment> = past.iter().filter(|m| !paid || m.hour % 6 == 0).copied().collect();
        let means: Vec<f64> = (0..8).map(|q| average(&base, q)).collect();
        // One look in so many: calendar is counted from all, calendar_16 from one in sixteen, and warmer is its last question alone.
        let thin: &[usize] = match set { "first" | "third" => &[1, 4, 16], "home" => &[1, 16, 48], "fourth" => &[1, 2], _ => &[1] };
        for n in thin {
            let some: Vec<&Moment> = past.iter().step_by(*n).copied().collect();
            let e: Vec<(f64, f64)> = (0..8).map(|q| errors(&later, q, means[q], calendar(&some, q, if *n == 1 { means[q] } else { average(&some, q) }))).collect();
            let skill = if paid { 1.0 - e.iter().map(|e| e.0).sum::<f64>() / e.iter().map(|e| e.1).sum::<f64>() } else { e.iter().map(|e| 1.0 - e.0 / e.1).sum::<f64>() / 8.0 };
            let of = if *n == 1 { String::new() } else { format!("_{n}") };
            println!("{set}\t{name}\tcalendar{of}\t0\t{skill:.6}\n{set}\t{name}\twarmer{of}\t0\t{:.6}", 1.0 - e[7].0 / e[7].1);
        }
        if set != "first" { continue; }
        let few: Vec<&Moment> = past.iter().step_by(16).copied().collect();
        let sets: Vec<u16> = std::iter::once(0).chain((0..SIGNS).map(|i| 1 << i)).chain((0..SIGNS).flat_map(|i| (0..i).map(move |j| 1 << i | 1 << j))).collect();
        // The first of a row is the constant. As in west/far.rs, tuned shrinking must leave it alone, and a thousand in place of one sees to it.
        let row = |m: &Moment, one: f64| sets.iter().map(|f| if *f == 0 { one } else { sign(m.x, *f) }).collect::<Vec<f64>>();
        let (mut fixed, mut tuned) = (0.0, 0.0);
        for q in 0..8 {
            let known = |one: f64| -> Vec<Row> { few.iter().filter(|m| m.y[q] != 0).map(|m| (row(m, one), f64::from(m.y[q]))).collect() };
            let (as_was, free) = (known(1.0), known(1000.0));
            let (early, late) = free.split_at(free.len() * 4 / 5);
            let wrong = |shrink: f64| { let says = regression(early, shrink); late.iter().map(|(x, y)| (y - says(x).clamp(-1.0, 1.0)).powi(2)).sum::<f64>() };
            let best = [30.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0].into_iter().min_by(|a, b| wrong(*a).total_cmp(&wrong(*b))).unwrap();
            for (known, one, shrink, sum) in [(&as_was, 1.0, 20.0, &mut fixed), (&free, 1000.0, best, &mut tuned)] {
                let says = regression(known, shrink);
                let e = errors(&later, q, means[q], |m| says(&row(m, one)));
                *sum += (1.0 - e.0 / e.1) / 8.0;
            }
        }
        println!("{set}\t{name}\tshrink_20\t0\t{fixed:.6}\n{set}\t{name}\ttuned\t0\t{tuned:.6}");
    }); });
}
