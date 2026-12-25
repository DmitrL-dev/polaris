//! She invents her own senses. From the instruments come bare numbers, now and some hours ago; nobody tells her what is much or
//! little. A sense is a yes-or-no question to the numbers: is this more than it was at a moment I remember? Or: is this more
//! than that? She thinks up senses all the time, tries them alone and beside thoughts she already believes, and keeps those that
//! explain what was not explained, again and again at different times. The proof is that of the grown organ (seasoned.rs).
use crate::weather::*;

/// What the instruments say.
pub const KINDS: usize = 9;
pub const KIND: [&str; KINDS] = ["temperature", "dew point", "pressure", "wind from east", "wind from south", "wind", "visibility", "sky", "rain"];
/// Hours ago.
pub const AGO: [usize; 6] = [0, 3, 6, 12, 24, 48];
/// Numbers of one moment: every instrument at every time, the hour of the sun and the day of the year.
pub const NUMBERS: usize = KINDS * AGO.len() + 2;
pub type Numbers = [f32; NUMBERS];

pub fn numbers(all: &[Hour], lon: f64, h: usize) -> Numbers {
    let mut out = [f32::NAN; NUMBERS];
    for (j, ago) in AGO.iter().enumerate() {
        let Some(at) = h.checked_sub(*ago) else { continue };
        let last = |f: &dyn Fn(&Hour) -> Option<f64>| (at.saturating_sub(2)..=at).rev().find_map(|i| all.get(i).and_then(f)).map_or(f32::NAN, |v| v as f32);
        let blows = |turn: f64| move |a: &Hour| match (a.dir, a.speed) { (Some(d), Some(s)) if d > 0.0 && d <= 360.0 => Some(s * (d - turn).to_radians().cos()), (_, Some(s)) if s < 0.5 => Some(0.0), _ => None };
        let rain = (at.saturating_sub(2)..=at).filter_map(|i| all.get(i).and_then(|a| a.rain)).fold(None, |s: Option<f64>, r| Some(s.unwrap_or(0.0) + r));
        let v = [last(&|a| a.temp), last(&|a| a.dew), last(&|a| a.slp), last(&blows(90.0)), last(&blows(180.0)), last(&|a| a.speed), last(&|a| a.vis), last(&|a| a.sky), rain.map_or(f32::NAN, |r| r as f32)];
        out[j * KINDS..(j + 1) * KINDS].copy_from_slice(&v);
    }
    out[NUMBERS - 2] = ((h % 24) as f64 + lon / 15.0).rem_euclid(24.0) as f32;
    let (y, m, d) = date(h as i64 / 24);
    let _ = y;
    out[NUMBERS - 1] = ((m - 1) * 30 + d) as f32;
    out
}

/// Is number `a` (less number `b`, if there is one) more than `cut`?
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Sense { a: u8, b: Option<u8>, cut: f32 }
impl Sense {
    pub fn new(a: usize, b: Option<usize>, cut: f32) -> Option<Self> { if cut.is_nan() { None } else { Some(Sense { a: a as u8, b: b.map(|b| b as u8), cut }) } }
    pub fn feels(&self, n: &Numbers) -> f32 { let v = n[self.a as usize] - self.b.map_or(0.0, |b| n[b as usize]); if v > self.cut { 1.0 } else { -1.0 } }
    pub fn told(&self) -> String {
        let one = |i: u8| { let i = i as usize; if i == NUMBERS - 2 { "hour of the sun".into() } else if i == NUMBERS - 1 { "day of the year".into() } else { format!("{}{}", KIND[i % KINDS], if i < KINDS { String::new() } else { format!(" {}h ago", AGO[i / KINDS]) }) } };
        match self.b { None => format!("{} > {:.1}", one(self.a), self.cut), Some(b) => format!("{} - {} > {:.1}", one(self.a), one(b), self.cut) }
    }
}
/// A question of her own: will this number be more than it was at a moment I remember, or more than now?
pub fn wonders(then: &Numbers, draw: &mut impl FnMut() -> f64) -> Option<(Sense, bool)> {
    let a = (draw() * KINDS as f64) as u8;
    let than_now = draw() < 0.5;
    let cut = then[a as usize];
    if cut.is_nan() { None } else { Some((Sense { a, b: None, cut }, than_now)) }
}
impl Sense {
    /// The answer to her question: what the instruments said later, against the remembered moment or against now.
    pub fn answer(&self, than_now: bool, now: &Numbers, later: &Numbers) -> Option<f64> { let (l, n) = (later[self.a as usize], now[self.a as usize]); let cut = if than_now { n } else { self.cut }; if l.is_nan() || cut.is_nan() || than_now && l == n { None } else { Some(if l > cut { 1.0 } else { -1.0 }) } }
}
/// A thought: one sense, or several taken together.
pub type Thought = Vec<Sense>;
fn thinks(t: &Thought, n: &Numbers) -> f32 { t.iter().map(|s| s.feels(n)).product() }

const SPELL: usize = 16;
const CHANCE: f64 = 3.3;
const STRICT: f64 = 1.15;
/// So many new thoughts are tried at once, so many rounds in a night.
const TRIES: usize = 60;

pub struct Knows { pub uses: Vec<(Thought, f64)>, pub base: f64, pub tried: f64 }
impl Knows {
    pub fn says(&self, n: &Numbers) -> f64 { (self.base + self.uses.iter().map(|(t, w)| w * f64::from(thinks(t, n))).sum::<f64>()).clamp(-1.0, 1.0) }
}

/// Mean over spells of how a thought goes with what is unexplained, and its proof.
fn witness(left: &[f32], v: &[f32]) -> (f64, f64) {
    let (mut n, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
    for (l, v) in left.chunks_exact(SPELL).zip(v.chunks_exact(SPELL)) { let s = f64::from(l.iter().zip(v).map(|(l, v)| l * v).sum::<f32>()) / SPELL as f64; n += 1.0; a += s; b += s * s; }
    if n < 6.0 { return (0.0, 0.0); }
    let mean = a / n;
    let var = (b / n - mean * mean) * n / (n - 1.0);
    let t2 = mean * mean / (var / n).max(1e-12);
    (mean, ((n - 1.0) * (1.0 + t2 / (n - 1.0)).ln()).sqrt())
}

/// Thinks about one question for so many nights over all she remembers of it.
/// `prove`: a thought must hold in different spells; without it the first thoughts that come are taken, as many as `most`.
pub fn ponders(past: &[(&Numbers, f64)], nights: usize, prove: bool, most: usize, draw: &mut impl FnMut() -> f64) -> Knows { ponders_from(&[], past, nights, prove, most, draw) }
/// The same, but four new thoughts of five are made of senses she already has from elsewhere.
pub fn ponders_from(had: &[Sense], past: &[(&Numbers, f64)], nights: usize, prove: bool, most: usize, draw: &mut impl FnMut() -> f64) -> Knows {
    let n = past.len();
    let mut below = |n: usize| (draw() * n as f64) as usize;
    let mut uses: Vec<(Thought, Vec<f32>, f64)> = vec![];
    let mut base = past.iter().map(|p| p.1).sum::<f64>() / n as f64;
    let mut left: Vec<f32> = past.iter().map(|p| (p.1 - base) as f32).collect();
    let mut tried = 0.0;
    let weigh = |uses: &mut Vec<(Thought, Vec<f32>, f64)>, base: &mut f64, left: &mut Vec<f32>| {
        let k = uses.len() + 1;
        let one = vec![1.0f32; n];
        let col = |i: usize, uses: &Vec<(Thought, Vec<f32>, f64)>| -> *const f32 { if i == 0 { one.as_ptr() } else { uses[i - 1].1.as_ptr() } };
        let mut a = vec![vec![0.0f64; k + 1]; k];
        for i in 0..k { let x = unsafe { std::slice::from_raw_parts(col(i, uses), n) };
            for j in 0..=i { let z = unsafe { std::slice::from_raw_parts(col(j, uses), n) }; let s = f64::from(x.iter().zip(z).map(|(a, b)| a * b).sum::<f32>()); a[i][j] = s; a[j][i] = s; }
            a[i][k] = x.iter().zip(past).map(|(a, p)| f64::from(*a) * p.1).sum(); }
        for i in 1..k { a[i][i] += SPELL as f64; }
        for i in 0..k { let p = a[i][i]; for j in i..=k { a[i][j] /= p; } for r in 0..k { if r != i { let z = a[r][i]; for j in i..=k { let v = a[i][j]; a[r][j] -= z * v; } } } }
        *base = a[0][k];
        for (i, u) in uses.iter_mut().enumerate() { u.2 = a[i + 1][k]; }
        for (m, l) in left.iter_mut().enumerate() { *l = (past[m].1 - *base) as f32; }
        for u in uses.iter() { let w = u.2 as f32; for (l, v) in left.iter_mut().zip(&u.1) { *l -= w * v; } }
    };
    for night in 0..nights {
        // New senses: a number against what it was at a remembered moment, against itself at another time, or near a sense she trusts.
        let mut best: Option<(Thought, Vec<f32>, (f64, f64))> = None;
        for _ in 0..TRIES {
            let trusted = if uses.is_empty() { None } else { let t = &uses[below(uses.len())].0; Some(t[below(t.len())]) };
            let (a, b) = match trusted {
                Some(s) if below(3) == 0 => (s.a, s.b),
                _ => {
                    let a = below(NUMBERS);
                    let b = if a >= NUMBERS - 2 || below(2) == 0 { None } else { match below(4) { 0 => Some(a / KINDS * KINDS + below(KINDS)), _ => Some(below(AGO.len()) * KINDS + a % KINDS) } };
                    (a as u8, b.filter(|b| *b != a).map(|b| b as u8))
                }
            };
            let then = past[below(n)].0;
            let cut = then[a as usize] - b.map_or(0.0, |b| then[b as usize]);
            if cut.is_nan() { continue; }
            let new = if !had.is_empty() && below(5) > 0 { had[below(had.len())] } else { Sense { a, b, cut } };
            let thought: Thought = if uses.is_empty() || below(2) == 0 { vec![new] } else { let mut t = uses[below(uses.len())].0.clone(); if t.len() > 2 { t.remove(below(t.len())); } t.push(new); t };
            let v: Vec<f32> = past.iter().map(|p| thinks(&thought, p.0)).collect();
            tried += 0.25;
            let w = if prove { witness(&left, &v) } else { (0.0, draw_like(tried)) };
            if best.as_ref().is_none_or(|b| w.1 > b.2 .1) { best = Some((thought, v, w)); }
        }
        let Some((t, v, (c, proof))) = best else { continue };
        if uses.len() >= most { break; }
        if prove && (proof < CHANCE.max(STRICT * (2.0 * (1.0f64 + tried).ln()).sqrt()) || c.abs() < 0.005) { continue; }
        uses.push((t, v, c));
        weigh(&mut uses, &mut base, &mut left);
        // Now and then what has become needless is let go.
        if prove && night % 10 == 9 {
            let mut i = 0;
            while i < uses.len() {
                let u = uses.remove(i);
                let w = u.2 as f32;
                for (l, v) in left.iter_mut().zip(&u.1) { *l += w * v; }
                if witness(&left, &u.1).1 < 2.0 { weigh(&mut uses, &mut base, &mut left); } else { for (l, v) in left.iter_mut().zip(&u.1) { *l -= w * v; } uses.insert(i, u); i += 1; }
            }
        }
    }
    Knows { uses: uses.into_iter().map(|u| (u.0, u.2)).collect(), base, tried }
}
fn draw_like(t: f64) -> f64 { (t * 12.9898).sin().abs() }

/// To a file and back, and in words.
impl Knows {
    pub fn written(&self, who: &str) -> String {
        let mut out = format!("{who}\tbase\t\t{:.5}\n", self.base);
        for (t, w) in &self.uses { out += &format!("{who}\tthought\t{}\t{w:.5}\n", t.iter().map(|s| format!("{},{},{}", s.a, s.b.map_or(-1, i32::from), s.cut)).collect::<Vec<_>>().join(";")); }
        out
    }
    pub fn read<'a>(lines: impl Iterator<Item = &'a str>) -> Knows {
        let mut k = Knows { uses: vec![], base: 0.0, tried: 0.0 };
        for l in lines {
            let f: Vec<&str> = l.split('\t').collect();
            match f[0] {
                "base" => k.base = f[2].parse().unwrap(),
                "thought" => k.uses.push((f[1].split(';').map(|s| { let v: Vec<&str> = s.split(',').collect(); let b: i32 = v[1].parse().unwrap(); Sense { a: v[0].parse().unwrap(), b: u8::try_from(b).ok(), cut: v[2].parse().unwrap() } }).collect(), f[2].parse().unwrap())),
                _ => {}
            }
        }
        k
    }
    /// The three thoughts that weigh most now.
    pub fn why(&self, n: &Numbers) -> String {
        let mut u: Vec<(f64, String)> = self.uses.iter().map(|(t, w)| (w * f64::from(thinks(t, n)), t.iter().map(|s| format!("{}{}", if s.feels(n) > 0.0 { "" } else { "not " }, s.told())).collect::<Vec<_>>().join(" & "))).collect();
        u.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        u.iter().take(3).map(|(w, t)| format!("{w:+.2} {t}")).collect::<Vec<_>>().join("; ")
    }
}
