// Paired differences with a 95 % interval, 10,000 resamples of the units with replacement.
// ./pairs TABLE COLUMN A B [C D ...] : TABLE has the columns series, world, arm, ...; a unit is a series and world; prints A-B, C-D, ...
use std::collections::BTreeMap;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let column: usize = a[2].parse().unwrap();
    let mut units: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for line in std::fs::read_to_string(&a[1]).unwrap().lines().skip(1) {
        let v: Vec<&str> = line.split('\t').collect();
        units.entry(format!("{}|{}", v[0], v[1])).or_default().insert(v[2].into(), v[column - 1].parse().unwrap());
    }
    let n = units.len();
    for pair in a[3..].chunks(2) {
        let d: Vec<f64> = units.values().map(|u| u[&pair[0]] - u[&pair[1]]).collect();
        let mut z = 0x9e37_79b9_7f4a_7c15u64;
        let mut draw = || { z ^= z << 13; z ^= z >> 7; z ^= z << 17; d[(z % n as u64) as usize] };
        let mut means: Vec<f64> = (0..10_000).map(|_| (0..n).map(|_| draw()).sum::<f64>() / n as f64).collect();
        means.sort_by(f64::total_cmp);
        println!("  {}-{} {:.3} [{:.3}; {:.3}]", pair[0], pair[1], d.iter().sum::<f64>() / n as f64, means[250], means[9750]);
    }
}
