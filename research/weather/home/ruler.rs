// What ordinary means get from the same signs. Skill is the share of the squared error of a constant forecast that is removed.
use crate::weather::*;
pub struct Ruler { pub yes: f64, pub mean: f64, pub usual: f64, pub one: f64, pub pairs: f64 }
fn y(m: &Moment, q: usize) -> f64 { f64::from(m.y[q]) }
impl Ruler { pub fn skill(&self, later: &[Moment], q: usize, says: impl Fn(&Moment) -> f64) -> f64 { skill(later, q, self.mean, says) } }
fn skill(later: &[Moment], q: usize, mean: f64, says: impl Fn(&Moment) -> f64) -> f64 {
    let (mut a, mut b) = (0.0, 0.0);
    for m in later.iter().filter(|m| m.y[q] != 0) { a += (y(m, q) - says(m).clamp(-1.0, 1.0)).powi(2); b += (y(m, q) - mean).powi(2); }
    1.0 - a / b
}
pub fn sign(x: u16, f: u16) -> f64 { if (x & f).count_ones() % 2 == 0 { 1.0 } else { -1.0 } }
/// Least squares with a little shrinking.
pub fn fit(rows: &[(Vec<f64>, f64)], shrink: f64) -> Vec<f64> {
    let k = rows[0].0.len();
    let mut a = vec![vec![0.0; k + 1]; k];
    for (x, y) in rows { for i in 0..k { if x[i] != 0.0 { for j in 0..k { a[i][j] += x[i] * x[j]; } a[i][k] += x[i] * y; } } }
    for i in 0..k { a[i][i] += shrink; }
    for i in 0..k { let p = a[i][i]; for j in i..=k { a[i][j] /= p; } for r in 0..k { if r != i { let z = a[r][i]; if z != 0.0 { for j in i..=k { let v = a[i][j]; a[r][j] -= z * v; } } } } }
    a.iter().map(|r| r[k]).collect()
}
pub fn measure(past: &[Moment], later: &[Moment], q: usize) -> Ruler {
    let known: Vec<&Moment> = past.iter().filter(|m| m.y[q] != 0).collect();
    let mean = known.iter().map(|m| y(m, q)).sum::<f64>() / known.len() as f64;
    // The usual for this time of day and month.
    let mut cell = vec![(mean * 5.0, 5.0); 8 * 13];
    for m in &known { let c = &mut cell[m.month * 8 + m.clock]; c.0 += y(m, q); c.1 += 1.0; }
    let usual = skill(later, q, mean, |m| { let c = cell[m.month * 8 + m.clock]; c.0 / c.1 });
    // The best single sign, chosen on the past.
    let one = (0..SIGNS).map(|i| { let mut c = [(0.0, 1e-9); 2]; for m in &known { let b = &mut c[usize::from(m.x >> i & 1)]; b.0 += y(m, q); b.1 += 1.0; } (i, [c[0].0 / c[0].1, c[1].0 / c[1].1], c[0].1 * (c[0].0 / c[0].1 - mean).powi(2) + c[1].1 * (c[1].0 / c[1].1 - mean).powi(2)) })
        .max_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
    let one = skill(later, q, mean, |m| one.1[usize::from(m.x >> one.0 & 1)]);
    // All signs and all their pairs at once.
    let sets: Vec<u16> = std::iter::once(0).chain((0..SIGNS).map(|i| 1 << i)).chain((0..SIGNS).flat_map(|i| (0..i).map(move |j| 1 << i | 1 << j))).collect();
    let row = |m: &Moment| sets.iter().map(|f| sign(m.x, *f)).collect::<Vec<f64>>();
    let w = fit(&known.iter().map(|m| (row(m), y(m, q))).collect::<Vec<_>>(), 20.0);
    let pairs = skill(later, q, mean, |m| row(m).iter().zip(&w).map(|(a, b)| a * b).sum());
    Ruler { yes: (1.0 + mean) / 2.0, mean, usual, one, pairs }
}
