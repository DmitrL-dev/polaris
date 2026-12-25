// One mind in many real places. The same questions about weather at twelve airports; the laws are partly shared and partly
// the place's own. Does a mind that remembers all places together know more than a mind for each, and does it help her to
// feel where she is?
// ./places DIR TRAIN_FROM TRAIN_TO TEST_FROM TEST_TO PLACES KNOWN_PLACES LOOK_EVERY
// More than 12 places: the fifteen fresh airports instead.
// The last PLACES - KNOWN_PLACES are newcomers: the shared mind has never looked there.
mod weather;
mod ruler;
#[allow(dead_code)]
mod rooted;
use rooted::{Grasp, Ideas, Set};
use weather::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (train, test, total, known, every) = (n(2)..=n(3), n(4)..=n(5), n(6), n(7), n(8));
    let stations: &[(&str, &str, f64)] = if total > STATIONS.len() { &FRESH } else { &STATIONS[..total] };
    let mut world: Vec<Vec<Moment>> = std::thread::scope(|s| { let h: Vec<_> = stations.iter().map(|(id, _, lon)| { let (a, y) = (&a, *train.start()..=*test.end()); s.spawn(move || moments(&load(&a[1], id, y), *lon)) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect() });
    let later: Vec<Vec<Moment>> = world.iter().map(|w| w.iter().filter(|m| test.contains(&m.year)).copied().collect()).collect();
    for w in &mut world { w.retain(|m| train.contains(&m.year)); }
    // The looks of all places in the order of time.
    let mut looks: Vec<(usize, usize, Moment)> = (0..stations.len()).flat_map(|p| world[p].iter().enumerate().filter(move |(i, _)| (i + p) % every == 0).map(move |(_, m)| (m.hour, p, *m)).collect::<Vec<_>>()).collect();
    looks.sort_by_key(|l| (l.0, l.1));
    let place = |p: usize| 1 << (SIGNS + p) as Set;
    println!("series\tworld\tarm\ta\tskill\tcoin\tnewcomer");
    std::thread::scope(|s| for arm in ["apart", "mind", "placed", "home", "stranger"] { let (looks, later, world) = (&looks, &later, &world); s.spawn(move || {
        let mut seed = 5u64;
        let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        let feels = arm == "placed" || arm == "jumbled";
        let minds = if arm == "apart" { stations.len() } else { 1 };
        let born = |_: usize| (Ideas::new(SIGNS as u32, if feels { stations.len() as u32 } else { 0 }), vec![Grasp::default(); ASKS]);
        let mut all: Vec<(Ideas, Vec<Grasp>)> = (0..minds).map(born).collect();
        // "home": beside the common mind each body keeps its own memory of what is different here; "stranger": of another place.
        // Both grow together, look by look.
        let homes = arm == "home" || arm == "stranger";
        let mut own: Vec<(Ideas, Vec<Grasp>)> = (0..stations.len()).map(born).collect();
        for (_, p, m) in looks.iter().filter(|l| l.1 < known || arm == "apart") {
            let x = Set::from(m.x) | match arm { "placed" => place(*p), "jumbled" => place((draw() * known as f64) as usize), _ => 0 };
            let (ideas, things) = &mut all[if arm == "apart" { *p } else { 0 }];
            for q in 0..ASKS { if m.y[q] != 0 { ideas.learns(&mut things[q], x, f64::from(m.y[q])); } }
            for _ in 0..4 { ideas.thinks(&mut draw); }
            if homes {
                let (ideas, things) = &mut own[if arm == "home" { *p } else { (*p + 1) % known }];
                for q in 0..ASKS { if m.y[q] != 0 { things[q].root.clone_from(&all[0].1[q].uses); ideas.learns(&mut things[q], Set::from(m.x), f64::from(m.y[q])); } }
                for _ in 0..4 { ideas.thinks(&mut draw); }
            }
        }
        // "home": beside the common mind each body keeps its own memory of what is different here; "stranger": of another place.
        let mut out = String::new();
        for (p, later) in later.iter().enumerate() {
            let things = if homes { &own[p].1 } else { &all[if arm == "apart" { p } else { 0 }].1 };
            let skill = |q: usize| {
                let past: Vec<f64> = world[p].iter().filter(|m| m.y[q] != 0).map(|m| f64::from(m.y[q])).collect();
                let mean = past.iter().sum::<f64>() / past.len() as f64;
                let (mut a, mut b) = (0.0, 0.0);
                for m in later.iter().filter(|m| m.y[q] != 0) { let y = f64::from(m.y[q]); a += (y - things[q].says(Set::from(m.x) | if feels && p < known { place(p) } else { 0 })).powi(2); b += (y - mean).powi(2); }
                1.0 - a / b
            };
            out += &format!("w\t{}\t{arm}\t0\t{:.4}\t{:.4}\t{}\n", stations[p].1, (0..ASKS - 1).map(skill).sum::<f64>() / (ASKS - 1) as f64, skill(ASKS - 1), u8::from(p >= known));
        }
        if arm == "placed" { for q in 0..ASKS { eprintln!("{}: {}", ASK[q], all[0].1[q].uses.iter().map(|(f, w)| format!("{w:+.2} {}", (0..SIGNS + stations.len()).filter(|i| f >> i & 1 == 1).map(|i| if i < SIGNS { SIGN[i] } else { stations[i - SIGNS].1 }).collect::<Vec<_>>().join(" x "))).collect::<Vec<_>>().join("; ")); } }
        print!("{out}");
    }); });
}
