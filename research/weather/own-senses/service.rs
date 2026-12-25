// A true rival for a ruler: the US weather service. Its station forecast (GFS MOS) knows the whole planet's air, satellites and
// physics; she knows one station's instruments. Rain within six hours, the same airports, the same moments of 2022-2025.
// The service's run is six hours old at the moment of asking: it takes about four hours to come out.
// ./service DIR
mod weather;
#[allow(dead_code)]
mod senses;
use senses::*;
use weather::*;

const CODE: [&str; 12] = ["PAJN", "PHTO", "KELP", "KOKC", "KCLT", "KPDX", "KRNO", "KTPA", "KCLE", "KMCI", "KSAT", "KCAR"];
fn main() {
    let a: Vec<String> = std::env::args().collect();
    println!("series\tworld\tarm\ta\tskill\tmoments\train");
    std::thread::scope(|s| for part in 0..4 { let a = &a; s.spawn(move || for k in (part..12).step_by(4) {
        let (id, name, lon) = THIRD[k];
        let h = load(&a[1], id, 2016..=2025);
        let life = moments(&h, lon);
        let raw: Vec<Numbers> = life.iter().map(|m| numbers(&h, lon, m.hour)).collect();
        let mut seed = 21u64 ^ lon.to_bits();
        let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
        let past: Vec<(&Numbers, f64)> = life.iter().zip(&raw).filter(|m| m.0.year <= 2021).step_by(4).filter(|m| m.0.y[0] != 0).map(|(m, r)| (r, f64::from(m.y[0]))).collect();
        let own = ponders(&past, 200, true, usize::MAX, &mut draw);
        let mut said: std::collections::HashMap<(usize, usize), f64> = Default::default();
        for y in 2022..=2025 {
            let p = format!("{}/mos/{}_{y}.tsv.gz", a[1], CODE[k]);
            let o = std::process::Command::new("gzip").args(["-dc", &p]).output().unwrap();
            for l in String::from_utf8_lossy(&o.stdout).lines() {
                let f: Vec<&str> = l.split('\t').collect();
                let t = |s: &str| hour_of(&s.replace(' ', "T").chars().chain(":00".chars()).collect::<String>()).unwrap();
                if let Ok(p) = f[2].parse::<f64>() { said.insert((t(f[0]), t(f[1])), p / 100.0); }
            }
        }
        let known: Vec<f64> = life.iter().filter(|m| m.year < 2022 && m.y[0] != 0).map(|m| f64::from(m.y[0])).collect();
        let mean = known.iter().sum::<f64>() / known.len() as f64;
        let (mut n, mut b, mut e, mut rain) = (0.0, 0.0, [0.0; 3], 0.0);
        for (m, r) in life.iter().zip(&raw).filter(|m| m.0.year >= 2022 && m.0.y[0] != 0 && m.0.hour % 6 == 0) {
            let Some(p) = said.get(&(m.hour - 6, m.hour + 6)) else { continue };
            let y = f64::from(m.y[0]);
            let (she, service) = (own.says(r), 2.0 * p - 1.0);
            for (e, f) in e.iter_mut().zip([she, service, (she + service) / 2.0]) { *e += (y - f).powi(2); }
            b += (y - mean).powi(2);
            n += 1.0;
            rain += f64::from(u8::from(y > 0.0));
        }
        for (arm, e) in ["she", "service", "both"].iter().zip(e) { println!("w\t{name}\t{arm}\t0\t{:.4}\t{n}\t{:.3}", 1.0 - e / b, rain / n); }
    }); });
}
