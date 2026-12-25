// A check made after the exam `feeds`: how many children would a very simple rule feed? The rule is a table of eight frequencies: how
// often rain followed in the cities of the ancestors, with the sky covered or not, rain in the last three hours or not, visibility
// poor or not. The looks, the food, the prices and the births are those of feeds.rs. `always` goes out at every step, as it does
// there, so that its rows can be compared.
// rustc --edition 2021 -O simple.rs && ./simple DIR
#[allow(dead_code)]
mod weather;
use weather::*;

const START: f64 = 15.0;
const FULL: f64 = 30.0;
const LIVING: f64 = 0.2;
fn signs(m: &Moment) -> usize { usize::from(m.x >> 10 & 7) }

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let mut table = [(0.0f64, 0.0f64); 8];
    for (p, (id, _, lon)) in STATIONS.iter().chain(&FRESH).enumerate() {
        for (i, m) in moments(&load(&dir, id, 2016..=2020), *lon).iter().enumerate() {
            if (i + p) % 16 == 0 && m.year < 2020 && m.y[0] != 0 { let c = &mut table[signs(m)]; c.0 += f64::from(u8::from(m.y[0] > 0)); c.1 += 1.0; }
        }
    }
    println!("series\tworld\tarm\ta\tyear\talive\tborn");
    for (id, name, lon) in &THIRD {
        let all = moments(&load(&dir, id, 2016..=2025), *lon);
        // How often it rains here, from the years before any of the children: the price of getting wet.
        let known: Vec<&Moment> = all.iter().filter(|m| m.year < 2022 && m.y[0] != 0).collect();
        let often = known.iter().filter(|m| m.y[0] > 0).count() as f64 / known.len() as f64;
        let price = (1.0 - often) / often;
        let steps: Vec<&Moment> = all.iter().filter(|m| m.hour % 6 == 0 && m.y[0] != 0 && m.year >= 2022).collect();
        for arm in ["table", "always"] {
            for born in 0..36 {
                let first = steps.iter().position(|m| (m.year, m.month) >= (2022 + born / 12, born % 12 + 1)).unwrap();
                let from = steps[first].hour;
                let (mut food, mut end) = (START, 365.0);
                for m in steps[first..].iter().take_while(|m| m.hour < from + 365 * 24) {
                    let fears = if arm == "table" { table[signs(m)].0 / table[signs(m)].1 } else { 0.0 };
                    if (1.0 - fears) - fears * price > 0.0 { food = (food + if m.y[0] > 0 { -price } else { 1.0 }).min(FULL); }
                    food -= LIVING * (1.0 - often);
                    if food <= 0.0 { end = (m.hour - from) as f64 / 24.0; break; }
                }
                println!("w\t{name}\t{arm}\t0\t{:.3}\t{}\t{born}", end / 365.0, u8::from(food > 0.0));
            }
        }
    }
}
