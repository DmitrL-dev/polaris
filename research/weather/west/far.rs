// One mind that feels through all its bodies at once. Until now her bodies shared only what they remember; here each of them also
// feels, this very minute, what the instruments of the others say. Nobody tells her where the bodies are or whom to listen to.
//   alone: a body has only its own instruments, as in the scored senses.rs.
//   all:   it has those of the other bodies too.
//   false: the same, but the news of the others is four weeks old: as many numbers, the same hours, no news.
//   ruler_alone, ruler_all: ordinary regression on the same instruments, for all with those of the others now.
// ./far DIR SET NIGHTS THOUGHTS_FILE
//   old: a rehearsal at the thirty-nine airports already opened; fourth: at the twenty-four never opened, where the thirty-nine
//   are other bodies only. Learns on 2020-2021, one look in six hours; tried on every look of 2022-2025.
//   The first try (far_try1.rs) learned on 2017-2021, one look in twelve hours, and its false news was a year old.
mod weather;
#[allow(dead_code)]
mod senses;
use senses::{numbers, AGO, KIND, KINDS};
use std::io::Write;
use weather::*;

/// What body `i` feels every three hours, instrument by instrument.
type Felt = Vec<Vec<Vec<f32>>>;
/// Which number: whose body, which instrument, how long ago; or, with body `CLOCK`, the hour of the sun and the day of the year.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Which { body: usize, kind: usize, ago: usize }
const CLOCK: usize = usize::MAX;
#[derive(Clone, Copy, Debug)]
struct Sense { a: Which, b: Option<Which>, cut: f32 }
type Thought = Vec<Sense>;

/// One body in the middle of all: `late` is by how many looks the others' news is old.
struct Place<'a> { felt: &'a Felt, me: usize, lon: f64, late: usize }
impl Place<'_> {
    fn number(&self, w: Which, t: usize) -> f32 {
        if w.body == CLOCK { return if w.kind == 0 { ((t * STEP % 24) as f64 + self.lon / 15.0).rem_euclid(24.0) as f32 } else { let (_, m, d) = date((t * STEP / 24) as i64); ((m - 1) * 30 + d) as f32 }; }
        let back = AGO[w.ago] / STEP + if w.body == self.me { 0 } else { self.late };
        t.checked_sub(back).map_or(f32::NAN, |t| self.felt[w.body][w.kind][t])
    }
    fn differs(&self, s: &Sense, t: usize) -> f32 { self.number(s.a, t) - s.b.map_or(0.0, |b| self.number(b, t)) }
    fn thinks(&self, th: &Thought, t: usize) -> f32 { th.iter().map(|s| if self.differs(s, t) > s.cut { 1.0 } else { -1.0 }).product() }
}

const SPELL: usize = 16;
const CHANCE: f64 = 3.3;
const STRICT: f64 = 1.15;
const TRIES: usize = 60;
struct Knows { uses: Vec<(Thought, Vec<f32>, f64)>, base: f64 }
impl Knows { fn says(&self, p: &Place, t: usize) -> f64 { (self.base + self.uses.iter().map(|(th, _, w)| w * f64::from(p.thinks(th, t))).sum::<f64>()).clamp(-1.0, 1.0) } }

/// The proof of the scored organ, unchanged.
fn witness(left: &[f32], v: &[f32]) -> (f64, f64) {
    let (mut n, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
    for (l, v) in left.chunks_exact(SPELL).zip(v.chunks_exact(SPELL)) { let s = f64::from(l.iter().zip(v).map(|(l, v)| l * v).sum::<f32>()) / SPELL as f64; n += 1.0; a += s; b += s * s; }
    if n < 6.0 { return (0.0, 0.0); }
    let mean = a / n;
    let var = (b / n - mean * mean) * n / (n - 1.0);
    let t2 = mean * mean / (var / n).max(1e-12);
    (mean, ((n - 1.0) * (1.0 + t2 / (n - 1.0)).ln()).sqrt())
}
fn weigh(k: &mut Knows, y: &[f64], left: &mut [f32]) {
    let one = vec![1.0f32; y.len()];
    let col: Vec<&[f32]> = std::iter::once(&one[..]).chain(k.uses.iter().map(|u| &u.1[..])).collect();
    let n = col.len();
    let mut a = vec![vec![0.0f64; n + 1]; n];
    for i in 0..n {
        for j in 0..=i { let s = f64::from(col[i].iter().zip(col[j]).map(|(a, b)| a * b).sum::<f32>()); a[i][j] = s; a[j][i] = s; }
        a[i][n] = col[i].iter().zip(y).map(|(v, y)| f64::from(*v) * y).sum();
        if i > 0 { a[i][i] += SPELL as f64; }
    }
    for i in 0..n {
        let p = a[i][i];
        for v in &mut a[i][i..] { *v /= p; }
        let row = a[i].clone();
        for (r, o) in a.iter_mut().enumerate() { if r != i { let z = o[i]; for (v, w) in o[i..].iter_mut().zip(&row[i..]) { *v -= z * w; } } }
    }
    k.base = a[0][n];
    for (u, r) in k.uses.iter_mut().zip(&a[1..]) { u.2 = r[n]; }
    for (l, y) in left.iter_mut().zip(y) { *l = (y - k.base) as f32; }
    for u in &k.uses { let w = u.2 as f32; for (l, v) in left.iter_mut().zip(&u.1) { *l -= w * v; } }
}

fn ponders(p: &Place, far: bool, past: &[(usize, f64)], nights: usize, draw: &mut impl FnMut() -> f64) -> Knows {
    let y: Vec<f64> = past.iter().map(|p| p.1).collect();
    let mut k = Knows { uses: vec![], base: 0.0 };
    let mut left = vec![0.0f32; y.len()];
    weigh(&mut k, &y, &mut left);
    let mut below = |n: usize| ((draw() * n as f64) as usize).min(n - 1);
    let bodies = p.felt.len();
    let mut tried = 0.0;
    for night in 0..nights {
        let mut best: Option<(Thought, Vec<f32>, (f64, f64))> = None;
        for _ in 0..TRIES {
            let like = if k.uses.is_empty() { None } else { let t = &k.uses[below(k.uses.len())].0; Some(t[below(t.len())]) };
            let (a, b) = match like {
                Some(s) if below(3) == 0 => (s.a, s.b),
                _ => {
                    // Whom to listen to: herself, anybody, or somebody who has already told her something.
                    let body = if !far { p.me } else { match below(4) { 0 | 1 => p.me, 2 => below(bodies), _ => like.map(|s| s.a.body).filter(|b| *b != CLOCK).unwrap_or(below(bodies)) } };
                    let i = below(KINDS * AGO.len() + 2);
                    if i >= KINDS * AGO.len() { (Which { body: CLOCK, kind: i - KINDS * AGO.len(), ago: 0 }, None) } else {
                        let a = Which { body, kind: i % KINDS, ago: i / KINDS };
                        let b = if below(2) == 0 { None } else { match below(4) { 0 => Some(Which { kind: below(KINDS), ..a }), 1 if far => Some(Which { body: if body == p.me { below(bodies) } else { p.me }, ..a }), _ => Some(Which { ago: below(AGO.len()), ..a }) } };
                        (a, b.filter(|b| *b != a))
                    }
                }
            };
            let mut new = Sense { a, b, cut: 0.0 };
            new.cut = p.differs(&new, past[below(past.len())].0);
            if new.cut.is_nan() { continue; }
            let thought: Thought = if k.uses.is_empty() || below(2) == 0 { vec![new] } else { let mut t = k.uses[below(k.uses.len())].0.clone(); if t.len() > 2 { t.remove(below(t.len())); } t.push(new); t };
            let v: Vec<f32> = past.iter().map(|x| p.thinks(&thought, x.0)).collect();
            tried += 0.25;
            let w = witness(&left, &v);
            if best.as_ref().is_none_or(|b| w.1 > b.2 .1) { best = Some((thought, v, w)); }
        }
        let Some((t, v, (c, proof))) = best else { continue };
        if proof >= CHANCE.max(STRICT * (2.0 * (1.0f64 + tried).ln()).sqrt()) && c.abs() >= 0.005 { k.uses.push((t, v, c)); weigh(&mut k, &y, &mut left); }
        if night % 10 == 9 {
            let mut i = 0;
            while i < k.uses.len() {
                let u = k.uses.remove(i);
                let w = u.2 as f32;
                for (l, v) in left.iter_mut().zip(&u.1) { *l += w * v; }
                if witness(&left, &u.1).1 < 2.0 { weigh(&mut k, &y, &mut left); } else { for (l, v) in left.iter_mut().zip(&u.1) { *l -= w * v; } k.uses.insert(i, u); i += 1; }
            }
        }
    }
    k
}

/// Ordinary regression; how much to shrink is chosen on the last fifth of the past.
fn ruler(p: &Place, far: bool, past: &[(usize, f64)]) -> impl Fn(usize) -> f64 {
    let mut which: Vec<Which> = (0..KINDS * AGO.len()).map(|i| Which { body: p.me, kind: i % KINDS, ago: i / KINDS }).collect();
    if far { for body in (0..p.felt.len()).filter(|b| *b != p.me) { for kind in 0..KINDS { which.push(Which { body, kind, ago: 0 }); } } }
    let bare = { let which = which.clone(); let (felt, me, lon, late) = (p.felt.clone(), p.me, p.lon, p.late); move |t: usize| -> Vec<f64> {
        let p = Place { felt: &felt, me, lon, late };
        let (h, d) = (f64::from(p.number(Which { body: CLOCK, kind: 0, ago: 0 }, t)) / 24.0, f64::from(p.number(Which { body: CLOCK, kind: 1, ago: 0 }, t)) / 372.0);
        let turn = std::f64::consts::TAU;
        which.iter().map(|w| f64::from(p.number(*w, t))).chain([(turn * h).sin(), (turn * h).cos(), (turn * d).sin(), (turn * d).cos()]).collect() } };
    let rows: Vec<Vec<f64>> = past.iter().map(|x| bare(x.0)).collect();
    let k = rows[0].len();
    let scale: Vec<(f64, f64)> = (0..k).map(|j| { let v: Vec<f64> = rows.iter().map(|r| r[j]).filter(|v| !v.is_nan()).collect(); let n = v.len().max(1) as f64; let m = v.iter().sum::<f64>() / n; (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-6)) }).collect();
    let ready = move |r: &[f64]| -> Vec<f64> { r.iter().zip(&scale).map(|(v, (m, s))| if v.is_nan() { 0.0 } else { (v - m) / s }).chain([1.0]).collect() };
    let rows: Vec<Vec<f64>> = rows.iter().map(|r| ready(r)).collect();
    let k = k + 1;
    let early = rows.len() * 4 / 5;
    let mut a = vec![vec![0.0f64; k + 1]; k];
    let mut part = vec![];
    for (n, (x, p)) in rows.iter().zip(past).enumerate() {
        if n == early { part = a.clone(); }
        for i in 0..k { let z = x[i]; for (v, w) in a[i][..k].iter_mut().zip(x) { *v += z * w; } a[i][k] += z * p.1; }
    }
    let solve = |a: &[Vec<f64>], shrink: f64| -> Vec<f64> {
        let mut a = a.to_vec();
        for i in 0..k - 1 { a[i][i] += shrink; }
        for i in 0..k { let q = a[i][i]; for v in &mut a[i][i..] { *v /= q; } let row = a[i].clone(); for (r, o) in a.iter_mut().enumerate().skip(i + 1) { let _ = r; let z = o[i]; for (v, w) in o[i..].iter_mut().zip(&row[i..]) { *v -= z * w; } } }
        let mut w = vec![0.0; k];
        for i in (0..k).rev() { w[i] = a[i][k] - (i + 1..k).map(|j| a[i][j] * w[j]).sum::<f64>(); }
        w
    };
    let says = |w: &[f64], x: &[f64]| w.iter().zip(x).map(|(a, b)| a * b).sum::<f64>().clamp(-1.0, 1.0);
    let best = [30.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0].into_iter().map(|s| { let w = solve(&part, s); (rows[early..].iter().zip(&past[early..]).map(|(x, p)| (p.1 - says(&w, x)).powi(2)).sum::<f64>(), s) }).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
    let w = solve(&a, best);
    move |t| { let x = ready(&bare(t)); w.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>().clamp(-1.0, 1.0) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (fourth, nights) = (a[2] == "fourth", a[3].parse::<usize>().unwrap());
    let mut cities: Vec<(&str, &str, f64)> = if fourth { FOURTH.to_vec() } else { vec![] };
    cities.extend(STATIONS.iter().chain(&FRESH).chain(&THIRD));
    let tried = if fourth { FOURTH.len() } else { cities.len() };
    let lives: Vec<(Vec<Moment>, Vec<Vec<f32>>)> = std::thread::scope(|s| {
        let mut out = vec![];
        for some in cities.chunks(8) {
            let h: Vec<_> = some.iter().map(|&(id, _, lon)| { let a = &a; s.spawn(move || {
                let h = load(&a[1], id, 2020..=2025);
                let mut felt = vec![vec![f32::NAN; h.len().div_ceil(STEP)]; KINDS];
                for t in 0..h.len().div_ceil(STEP) { for (k, v) in numbers(&h, lon, t * STEP)[..KINDS].iter().enumerate() { felt[k][t] = *v; } }
                (moments(&h, lon), felt)
            }) }).collect();
            out.extend(h.into_iter().map(|h| h.join().unwrap()));
        }
        out
    });
    let longest = lives.iter().map(|l| l.1[0].len()).max().unwrap();
    let (lives, felt): (Vec<Vec<Moment>>, Felt) = lives.into_iter().map(|(m, mut f)| { for k in &mut f { k.resize(longest, f32::NAN); } (m, f) }).unzip();
    let words = std::sync::Mutex::new(std::fs::File::create(&a[4]).unwrap());
    writeln!(words.lock().unwrap(), "city\task\tarm\tbody\tinstrument\tago\tbody2\tinstrument2\tago2\tweight").unwrap();
    println!("series\tworld\task\tarm\tskill\tthoughts\tothers");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| for _ in 0..2 { s.spawn(|| loop {
        let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // City by city from different ends of the list, so that a part of a run is a fair part.
        let (q, me) = (job % ASKS, job / ASKS * 7 % tried);
        if job / ASKS >= tried { break; }
        let life = &lives[me];
        let past: Vec<(usize, f64)> = life.iter().filter(|m| m.year <= 2021).step_by(2).filter(|m| m.y[q] != 0).map(|m| (m.hour / STEP, f64::from(m.y[q]))).collect();
        let mean = past.iter().map(|p| p.1).sum::<f64>() / past.len() as f64;
        for (arm, far, late) in [("alone", false, 0), ("all", true, 0), ("false", true, 28 * 24 / STEP)] {
            let mut seed = 41u64 ^ ((me as u64) << 20 | (q as u64) << 8) ^ 0x9e37_79b9_7f4a_7c15;
            let mut draw = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 };
            let p = Place { felt: &felt, me, lon: cities[me].2, late };
            let k = ponders(&p, far, &past, nights, &mut draw);
            let skill = |says: &dyn Fn(usize) -> f64| { let (mut e, mut b) = (0.0, 0.0); for m in life.iter().filter(|m| m.year >= 2022 && m.y[q] != 0) { let y = f64::from(m.y[q]); e += (y - says(m.hour / STEP)).powi(2); b += (y - mean).powi(2); } 1.0 - e / b };
            if arm != "false" { println!("w\t{}\t{}\truler_{arm}\t{:.4}\t0\t0", cities[me].1, ASK[q], skill(&ruler(&p, far, &past))); }
            let other = |w: &Which| w.body != me && w.body != CLOCK;
            let others = k.uses.iter().filter(|u| u.0.iter().any(|s| other(&s.a) || s.b.as_ref().is_some_and(other))).count();
            println!("w\t{}\t{}\t{arm}\t{:.4}\t{}\t{others}", cities[me].1, ASK[q], skill(&|t| k.says(&p, t)), k.uses.len());
            let name = |w: &Which| if w.body == CLOCK { "clock\tclock\t0".to_string() } else { format!("{}\t{}\t{}", cities[w.body].1, KIND[w.kind], AGO[w.ago]) };
            let mut f = words.lock().unwrap();
            for u in &k.uses { for s in &u.0 { writeln!(f, "{}\t{}\t{arm}\t{}\t{}\t{:.4}", cities[me].1, ASK[q], name(&s.a), s.b.as_ref().map_or("-\t-\t0".into(), name), u.2).unwrap(); } }
        }
    }); });
}
