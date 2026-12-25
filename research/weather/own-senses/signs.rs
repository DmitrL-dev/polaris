// A check made after the exam `senses`. There our sixteen signs (`given`) were learned by the organ of the first exam, which thinks a little
// after every look, while `own` goes over its whole past two hundred times. So the two differed in more than their senses. What do our signs
// score if they are learned in the way of `own`? The organ (senses.rs), the looks and the nights are those of the exam. In place of the 56
// numbers it gets the 16 signs, over and over, each as 0 or 1.
// ./signs DIR LOOK_EVERY > series, world, ask, signs
#[allow(dead_code)]
mod ruler;
#[allow(dead_code)]
mod senses;
#[allow(dead_code)]
mod weather;
use senses::*;
use weather::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (every, luck) = (a[2].parse::<usize>().unwrap(), a.get(3).map_or(21, |s| s.parse::<u64>().unwrap()));
    println!("series\tworld\task\tsigns");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| for _ in 0..5 { s.spawn(|| loop {
        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some((id, name, lon)) = THIRD.get(k) else { break };
        let life = moments(&load(&a[1], id, 2016..=2025), *lon);
        let past: Vec<Moment> = life.iter().filter(|m| m.year <= 2021).step_by(every).copied().collect();
        let later: Vec<Moment> = life.iter().filter(|m| m.year >= 2022).copied().collect();
        let signs = |m: &Moment| -> Numbers { std::array::from_fn(|i| f32::from(m.x >> (i % SIGNS) & 1)) };
        let felt: Vec<Numbers> = past.iter().map(signs).collect();
        let mut seed = luck ^ lon.to_bits();
        let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        for q in 0..ASKS {
            let known: Vec<(&Numbers, f64)> = past.iter().zip(&felt).filter(|p| p.0.y[q] != 0).map(|(m, n)| (n, f64::from(m.y[q]))).collect();
            let knows = ponders(&known, 200, true, usize::MAX, &mut draw);
            println!("w\t{name}\t{}\t{:.4}", ASK[q], ruler::measure(&past, &later, q).skill(&later, q, |m| knows.says(&signs(m))));
        }
    }); });
}
