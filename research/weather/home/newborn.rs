// A child is born in a place where none of her ancestors has ever been. She has their memory from birth and does not learn it
// again; what is different here she learns herself. How soon does she know the real weather of her new home?
// ./newborn DIR old|fresh LOOK_EVERY
//   old: each of the twelve known airports in turn is the new place, the ancestors lived at the other eleven;
//   fresh: ancestors at the twelve, children at the fifteen fresh airports.
// Ancestors live 2016-2019, children are born on 1 January 2020 and look till the end of 2021; the answers are of 2022-2025.
mod weather;
#[allow(dead_code)]
mod rooted;
use rooted::{Grasp, Ideas, Set};
use weather::*;

type Mind = (Ideas, Vec<Grasp>);
const AGES: [usize; 5] = [0, 15, 60, 180, 365];

fn born() -> Mind { (Ideas::new(SIGNS as u32, 0), vec![Grasp::default(); ASKS]) }
fn dice(mut seed: u64) -> impl FnMut() -> f64 { move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 } }
fn look(mind: &mut Mind, m: &Moment, y: &[i8; ASKS], draw: &mut impl FnMut() -> f64) {
    for q in 0..ASKS { if y[q] != 0 { mind.0.learns(&mut mind.1[q], Set::from(m.x), f64::from(y[q])); } }
    for _ in 0..4 { mind.0.thinks(draw); }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (fresh, every) = (a[2] == "fresh", a[3].parse::<usize>().unwrap());
    let read = |s: &'static [(&'static str, &'static str, f64)]| -> Vec<Vec<Moment>> { std::thread::scope(|t| { let h: Vec<_> = s.iter().map(|(id, _, lon)| { let a = &a; t.spawn(move || moments(&load(&a[1], id, 2016..=2025), *lon)) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect() }) };
    let old = read(&STATIONS);
    let new = if fresh { read(&FRESH) } else { vec![] };
    let homes: Vec<(&str, &Vec<Moment>, usize)> = if fresh { FRESH.iter().zip(&new).map(|(s, w)| (s.1, w, usize::MAX)).collect() } else { STATIONS.iter().zip(&old).enumerate().map(|(i, (s, w))| (s.1, w, i)).collect() };
    println!("series\tworld\tarm\ta\tskill\tcoin");
    std::thread::scope(|t| for part in 0..4 { let (homes, old) = (&homes, &old); t.spawn(move || for (name, life, skip) in homes.iter().enumerate().filter(|h| h.0 % 4 == part).map(|h| h.1) {
        // The ancestors' common memory; "false": ancestors who took what followed on that day of the next year for the answer.
        let ancestors = |lie: bool| -> Vec<Grasp> {
            let mut looks: Vec<(usize, usize)> = (0..old.len()).filter(|p| p != skip).flat_map(|p| old[p].iter().enumerate().filter(move |(i, m)| (i + p) % 16 == 0 && m.year <= 2019).map(move |(i, _)| (p, i))).collect();
            looks.sort_by_key(|l| (old[l.0][l.1].hour, l.0));
            let at: Vec<std::collections::HashMap<usize, [i8; ASKS]>> = if lie { old.iter().map(|w| w.iter().map(|m| (m.hour, m.y)).collect()).collect() } else { vec![] };
            let (mut mind, mut draw) = (born(), dice(5));
            for (p, i) in looks { let m = &old[p][i]; let y = if lie { match at[p].get(&(m.hour + 364 * 24)) { Some(y) => *y, None => continue } } else { m.y }; look(&mut mind, m, &y, &mut draw); }
            mind.1
        };
        let (truth, lie) = (ancestors(false), ancestors(true));
        let later: Vec<&Moment> = life.iter().filter(|m| m.year >= 2022).collect();
        let judge = |arm: &str, age: usize, things: &[Grasp]| {
            let skill = |q: usize| {
                // The ruler: always saying what was usual here over the six years before.
                let past: Vec<f64> = life.iter().filter(|m| m.year < 2022 && m.y[q] != 0).map(|m| f64::from(m.y[q])).collect();
                let mean = past.iter().sum::<f64>() / past.len() as f64;
                let (mut e, mut b) = (0.0, 0.0);
                for m in later.iter().filter(|m| m.y[q] != 0) { let y = f64::from(m.y[q]); e += (y - things[q].says(Set::from(m.x))).powi(2); b += (y - mean).powi(2); }
                1.0 - e / b
            };
            println!("w\t{name}\t{arm}\t{age}\t{:.4}\t{:.4}", (0..ASKS - 1).map(skill).sum::<f64>() / (ASKS - 1) as f64, skill(ASKS - 1));
        };
        for (arm, root) in [("heir", Some(&truth)), ("blank", None), ("false", Some(&lie))] {
            let mut child = born();
            if let Some(r) = root { for q in 0..ASKS { child.1[q].root.clone_from(&r[q].uses); } }
            let mut draw = dice(17);
            let mut looks = 0;
            judge(arm, 0, &child.1);
            for m in life.iter().filter(|m| m.year == 2020 || m.year == 2021).step_by(every) {
                look(&mut child, m, &m.y, &mut draw);
                looks += 1;
                if AGES.contains(&looks) { judge(arm, looks, &child.1); }
            }
            // Where some hours are missing there are fewer than 365 looks in two years: the end of childhood is judged too.
            judge(arm, 999, &child.1);
        }
    }); });
}
