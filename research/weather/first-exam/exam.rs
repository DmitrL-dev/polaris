// How much of real weather can her organ of ideas (own_ideas.rs, unchanged) explain? No body, no choice yet: every thing is
// looked at every third hour through the first years, then she forecasts later years with what she has understood.
// rustc -O exam.rs && ./exam DIR TRAIN_FROM TRAIN_TO TEST_FROM TEST_TO STATIONS LOOK_EVERY
mod weather;
#[allow(dead_code)]
mod own_ideas;
mod ruler;
#[allow(dead_code)]
mod seasoned;
use own_ideas::{Grasp, Ideas};
use weather::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (train, test, stations, every) = (n(2)..=n(3), n(4)..=n(5), n(6), n(7));
    println!("station\task\tyes\tusual\tone_sign\tpairs\tpairs_same_looks\tas_is\tgrown\tghost\tlooks\twhy");
    std::thread::scope(|s| for (id, name, lon) in STATIONS.iter().take(stations) { let (a, train, test) = (&a, train.clone(), test.clone()); s.spawn(move || {
        let all = moments(&load(&a[1], id, *train.start()..=*test.end()), *lon);
        let (past, later): (Vec<Moment>, Vec<Moment>) = (all.iter().filter(|m| train.contains(&m.year)).copied().collect(), all.iter().filter(|m| test.contains(&m.year)).copied().collect());
        let mut seed = 7u64 ^ lon.to_bits();
        let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        let mut seed2 = 11u64 ^ lon.to_bits();
        let mut draw2 = move || { seed2 ^= seed2 << 13; seed2 ^= seed2 >> 7; seed2 ^= seed2 << 17; (seed2.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        let (mut ideas, mut things) = (Ideas::new(SIGNS as u32), vec![Grasp::default(); ASKS]);
        let (mut adult, mut grown) = (seasoned::Ideas::new(SIGNS as u32), vec![seasoned::Grasp::default(); ASKS]);
        // The ghost learns the same way from what followed on the same day and hour of the next year.
        let at: std::collections::HashMap<usize, [i8; ASKS]> = past.iter().map(|m| (m.hour, m.y)).collect();
        let (mut odd, mut ghost) = (seasoned::Ideas::new(SIGNS as u32), vec![seasoned::Grasp::default(); ASKS]);
        for m in past.iter().step_by(every) {
            if let Some(y) = at.get(&(m.hour + 364 * 24)) { for q in 0..ASKS { if y[q] != 0 { odd.learns(&mut ghost[q], m.x, f64::from(y[q])); } } }
            for _ in 0..4 { odd.thinks(&mut draw2); }
            for q in 0..ASKS { if m.y[q] != 0 { ideas.learns(&mut things[q], m.x, f64::from(m.y[q])); } }
            for _ in 0..4 { ideas.thinks(&mut things, &mut draw); }
            for q in 0..ASKS { if m.y[q] != 0 { adult.learns(&mut grown[q], m.x, f64::from(m.y[q])); } }
            for _ in 0..4 { adult.thinks(&mut draw); }
        }
        let mut out = String::new();
        for q in 0..ASKS {
            let r = ruler::measure(&past, &later, q);
            let same = ruler::measure(&past.iter().step_by(every).copied().collect::<Vec<_>>(), &later, q);
            let same = same.pairs;
            let mine = r.skill(&later, q, |m| things[q].says(m.x));
            let odd = r.skill(&later, q, |m| ghost[q].says(m.x));
            let old = r.skill(&later, q, |m| grown[q].says(m.x));
            let why: Vec<String> = grown[q].uses.iter().map(|(f, w)| format!("{w:+.2} {}", if *f == 0 { "always".into() } else { (0..SIGNS).filter(|i| f >> i & 1 == 1).map(|i| SIGN[i]).collect::<Vec<_>>().join(" x ") })).collect();
            out += &format!("{name}\t{}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{same:.3}\t{mine:.3}\t{old:.3}\t{odd:.3}\t{}\t{}\n", ASK[q], r.yes, r.usual, r.one, r.pairs, things[q].touches, why.join("; "));
        }
        print!("{out}");
    }); });
}
