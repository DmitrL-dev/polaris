// The life in the present, with ideas that people brought. One mind looks at twenty cities and does not know in which of them it is; what holds in one place
// only is new to it. An idea says: in this city, when this (and that), then this is more likely, or less, than you think. After every look the new ideas are
// judged together on nine years, over all she knows already; the one that feeds her most enters her mind, the others are not kept. From an idea that won
// she thinks on by herself: she changes it, and what stands the same trial stays and may change further. See NATURE_GUESTS_PROTOCOL_RU.md.
// All that is not about ideas is paid.rs, and without ideas `now` is the same to the last digit.
// guests_calm.rs is guests.rs with one change in `now`: a city that cannot feel a look, because it has had no wind for twelve hours, sits that look out
// and the others look without it. Before, one calm city held all twenty.
//   ./guests DIR now SAGE NEWS BORN        the life in the present; IDEAS=FILE are the ideas that live in her
//   ./guests DIR judge SAGE LIVING CAME LOOK   the contest after a look, and what she makes herself of the ideas that live in her
//   ./guests DIR year SAGE OUT             the year 2025 for the page, a file for every city
//   ./guests DIR exam|exam2 SAGE GATHERINGS   the scored runs
#[allow(dead_code)]
mod senses;
mod weather;
use senses::{numbers, Numbers, AGO, KINDS, NUMBERS};
use std::sync::Arc;
use weather::*;

/// The cities of the scored run; no record of theirs is opened before it.
const FIFTH: [(&str, &str, f64); 24] = [("USW00014740", "Hartford", -72.7), ("USW00013739", "Philadelphia", -75.2), ("USW00094823", "Pittsburgh", -80.2), ("USW00014821", "Columbus", -82.9), ("USW00093814", "Cincinnati", -84.7), ("USW00094860", "Grand Rapids", -85.5), ("USW00014837", "Madison", -89.3), ("USW00014914", "Fargo", -96.8), ("USW00024011", "Bismarck", -100.8), ("USW00024090", "Rapid City", -103.1), ("USW00024018", "Cheyenne", -104.8), ("USW00003928", "Wichita", -97.4), ("USW00013968", "Tulsa", -95.9), ("USW00013963", "Little Rock", -92.2), ("USW00013957", "Shreveport", -93.8), ("USW00003940", "Jackson", -90.1), ("USW00013894", "Mobile", -88.2), ("USW00003822", "Savannah", -81.2), ("USW00013737", "Norfolk", -76.2), ("USW00014742", "Burlington", -73.2), ("USW00024221", "Eugene", -123.2), ("USW00024153", "Missoula", -114.1), ("USW00024156", "Pocatello", -112.6), ("USW00023042", "Lubbock", -101.8)];

const START: f64 = 15.0;
const FULL: f64 = 30.0;
const YEAR: usize = 365 * 4;
const Q: usize = ASKS - 1;
/// After so many steps of six hours the answer is there; after the longest of them a look is remembered with all its answers.
const LATE: [usize; Q] = [1, 4, 4, 2, 2, 2, 1, 1];
const SETTLED: usize = 4;
/// Thoughts tried in one portion of thinking, and how many portions fit into six hours: the only bound left, never reached by her.
const TRIES: usize = 20;
const MOST: usize = 120;

fn knob(k: &str, d: f64) -> f64 { std::env::var(k).map_or(d, |v| v.parse().unwrap()) }
struct Rng(u64);
impl Rng {
    fn new(s: &str, k: u64) -> Self { let mut h = 0xcbf2_9ce4_8422_2325u64; for b in s.bytes().chain(k.to_le_bytes()) { h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3); } let mut r = Rng(h | 1); for _ in 0..8 { r.unit(); } r }
    fn unit(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: usize) -> usize { ((self.unit() * n as f64) as usize).min(n - 1) }
}

// ---------------------------------------------------------------- the organ: senses of her own, thoughts, proof (senses.rs)

#[derive(Clone, Copy, Debug, PartialEq)]
struct Sense { a: u8, b: Option<u8>, cut: f32 }
type Thought = Vec<Sense>;
fn thinks(t: &[Sense], x: &[f32]) -> f32 { t.iter().map(|s| if x[usize::from(s.a)] - s.b.map_or(0.0, |b| x[usize::from(b)]) > s.cut { 1.0 } else { -1.0 }).product() }
/// What was understood of one question and can be handed down.
#[derive(Clone, Default)]
struct Lore { base: f32, thoughts: Vec<(Thought, f32)>, /** How many looks have gone into it, over the whole line. */ seen: f64, /** What it brought to eat, a step and a body. */ brings: f32 }
impl Lore { fn says(&self, x: &[f32]) -> f32 { self.base + self.thoughts.iter().map(|(t, w)| w * thinks(t, x)).sum::<f32>() } }

struct Use { thought: Thought, felt: Vec<f32>, w: f32 }
/// One question: the answers she remembers, less what she was born with, and what she has made of them.
#[derive(Default)]
struct Part { y: Vec<f32>, uses: Vec<Use>, base: f32, left: Vec<f32>, tried: f64, nights: usize }
struct Mind { cols: Vec<Vec<f32>>, parts: Vec<Part>, /** Where one witness ends: a step of all bodies for the weather, a life for the habit. */ ends: Vec<usize>, weather: bool, /** What is new becomes nature whole, however old the line is, and at death without any proof: as it was before. */ whole: bool }
const CHANCE: f64 = 3.3;
const STRICT: f64 = 1.15;
/// While a line has let go fewer than about so many memories, it takes what is new at its worth; an old line corrects itself with
/// more and more care, so that its nature becomes the average of all it has seen and not the sum of the errors of every week.
const YOUNG: f64 = 40.0;

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0.0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in x.zip(y) { for i in 0..8 { s[i] += a[i] * b[i]; } }
    f64::from(s.iter().sum::<f32>() + rest)
}
fn feels(cols: &[Vec<f32>], t: &[Sense], from: usize) -> Vec<f32> { let mut out = vec![1.0f32; cols[0].len() - from]; signs(cols, t, from, &mut out); out }
fn signs(cols: &[Vec<f32>], t: &[Sense], from: usize, out: &mut [f32]) {
    for s in t {
        let (a, cut) = (&cols[usize::from(s.a)][from..], s.cut);
        match s.b { None => for (o, v) in out.iter_mut().zip(a) { *o *= if *v > cut { 1.0 } else { -1.0 }; }, Some(b) => for ((o, v), w) in out.iter_mut().zip(a).zip(&cols[usize::from(b)][from..]) { *o *= if v - w > cut { 1.0 } else { -1.0 }; } }
    }
}
fn sum(v: &[f32]) -> f32 { let mut s = [0.0f32; 4]; let c = v.chunks_exact(4); let rest: f32 = c.remainder().iter().sum(); for c in c { for i in 0..4 { s[i] += c[i]; } } s[0] + s[1] + s[2] + s[3] + rest }
/// What a thought explains of what is left, and how sure that is; `told` is what is left times what the thought says.
fn witness(ends: &[usize], told: &[f32]) -> (f64, f64) {
    let (mut n, mut a, mut b, mut from) = (0.0f64, 0.0f64, 0.0f64, 0);
    for &to in ends { let s = f64::from(sum(&told[from..to])); n += 1.0; a += s; b += s * s; from = to; }
    if n < 6.0 { return (0.0, 0.0); }
    let mean = a / n;
    let var = (b / n - mean * mean) * n / (n - 1.0);
    let t2 = mean * mean / (var / n).max(1e-12);
    (a / from as f64, ((n - 1.0) * (1.0 + t2 / (n - 1.0)).ln()).sqrt())
}
impl Part {
    fn says(&self, x: &[f32]) -> f32 { self.base + self.uses.iter().map(|u| u.w * thinks(&u.thought, x)).sum::<f32>() }
    /// All memories weighed together for the thoughts in use and, if it is allowed, for a constant. Gives the work done.
    fn weighs(&mut self, cols: &[Vec<f32>], always: bool) -> usize {
        let (n, k) = (self.y.len(), self.uses.len() + 1);
        for u in &mut self.uses { let from = u.felt.len(); if from < n { u.felt.extend(feels(cols, &u.thought, from)); } }
        let one = vec![if always { 1.0f32 } else { 0.0 }; n];
        let col: Vec<&[f32]> = std::iter::once(&one[..]).chain(self.uses.iter().map(|u| &u.felt[..])).collect();
        let mut a = vec![vec![0.0f64; k + 1]; k];
        for i in 0..k { for j in 0..=i { let s = dot(col[i], col[j]); a[i][j] = s; a[j][i] = s; } a[i][k] = dot(col[i], &self.y); a[i][i] += if i > 0 { 16.0 } else if always { 0.0 } else { 1.0 }; }
        for i in 0..k { let p = a[i][i]; for v in &mut a[i][i..] { *v /= p; } let row = a[i].clone(); for (r, o) in a.iter_mut().enumerate() { if r != i { let z = o[i]; for (v, w) in o[i..].iter_mut().zip(&row[i..]) { *v -= z * w; } } } }
        self.base = a[0][k] as f32;
        for (u, r) in self.uses.iter_mut().zip(&a[1..]) { u.w = r[k] as f32; }
        let base = self.base;
        self.left.clear();
        self.left.extend(self.y.iter().map(|y| y - base));
        for u in &self.uses { for (l, v) in self.left.iter_mut().zip(&u.felt) { *l -= u.w * v; } }
        k * n
    }
}
impl Mind {
    fn new(kinds: usize, parts: usize, weather: bool) -> Self { Mind { cols: vec![vec![]; kinds], parts: (0..parts).map(|_| Part::default()).collect(), ends: vec![], weather, whole: false } }
    fn len(&self) -> usize { self.cols[0].len() }
    fn sees(&mut self, x: &[f32]) { for (c, v) in self.cols.iter_mut().zip(x) { c.push(*v); } }
    fn makes_up(&self, q: usize, r: &mut Rng) -> Option<Thought> {
        let uses = &self.parts[q].uses;
        let like = if uses.is_empty() { None } else { let t = &uses[r.below(uses.len())].thought; Some(t[r.below(t.len())]) };
        let (a, b) = match like {
            Some(s) if r.below(3) == 0 => (s.a, s.b),
            _ if self.weather => {
                let a = r.below(NUMBERS);
                let b = if a >= NUMBERS - 2 || r.below(2) == 0 { None } else { match r.below(4) { 0 => Some(a / KINDS * KINDS + r.below(KINDS)), _ => Some(r.below(AGO.len()) * KINDS + a % KINDS) } };
                (a as u8, b.filter(|b| *b != a).map(|b| b as u8))
            }
            _ => (r.below(self.cols.len()) as u8, None),
        };
        let then = r.below(self.len());
        let cut = self.cols[usize::from(a)][then] - b.map_or(0.0, |b| self.cols[usize::from(b)][then]);
        if cut.is_nan() { return None; }
        let new = Sense { a, b, cut };
        Some(if uses.is_empty() || r.below(2) == 0 { vec![new] } else { let mut t = uses[r.below(uses.len())].thought.clone(); if t.len() > 2 { t.remove(r.below(t.len())); } t.push(new); t })
    }
    /// One portion of thinking about one question. Gives the work done: thoughts tried times memories they were tried on.
    fn thinks(&mut self, q: usize, tries: usize, r: &mut Rng) -> usize {
        let n = self.len();
        if n == 0 { return 0; }
        let mut work = if self.parts[q].left.len() < n { self.parts[q].weighs(&self.cols, !self.weather) } else { 0 };
        let mut best: Option<(Thought, (f64, f64))> = None;
        let mut told = vec![0.0f32; n];
        for _ in 0..tries {
            let Some(t) = self.makes_up(q, r) else { continue };
            told.copy_from_slice(&self.parts[q].left);
            signs(&self.cols, &t, 0, &mut told);
            work += n;
            let w = witness(&self.ends, &told);
            if best.as_ref().is_none_or(|b| w.1 > b.1 .1) { best = Some((t, w)); }
        }
        let p = &mut self.parts[q];
        p.tried += tries as f64 / 4.0;
        if let Some((thought, (c, proof))) = best { if proof >= CHANCE.max(STRICT * (2.0 * (1.0f64 + p.tried).ln()).sqrt()) && c.abs() >= 0.005 { p.uses.push(Use { felt: feels(&self.cols, &thought, 0), thought, w: c as f32 }); work += p.weighs(&self.cols, !self.weather); } }
        p.nights += 1;
        if p.nights % 30 == 0 {
            let mut i = 0;
            while i < p.uses.len() {
                let u = p.uses.remove(i);
                for (l, v) in p.left.iter_mut().zip(&u.felt) { *l += u.w * v; }
                work += n;
                for ((t, l), v) in told.iter_mut().zip(&p.left).zip(&u.felt) { *t = l * v; }
                if witness(&self.ends, &told).1 < 2.0 { work += p.weighs(&self.cols, !self.weather); } else { for (l, v) in p.left.iter_mut().zip(&u.felt) { *l -= u.w * v; } p.uses.insert(i, u); i += 1; }
            }
        }
        work
    }
    /// The older half of what she remembers is let go, or all of it when she dies, and what she has understood becomes her nature, as
    /// it is for a child: each thought by as much as it is proven, and with more care the more the line has seen. The rest of it
    /// stays open and waits for new proof. Tells the work and how many looks are gone.
    fn lets_go(&mut self, nature: &mut [Lore], all: bool) -> (usize, usize) {
        let gone = if all { self.ends.len() } else { self.ends.len() / 2 };
        if gone == 0 { return (0, 0); }
        let (n, from, mut work) = (self.len(), self.ends[gone - 1], 0);
        for (p, l) in self.parts.iter_mut().zip(nature) {
            // What has come since she last thought is explained by what she thinks now.
            let old = p.left.len();
            let mut new: Vec<f32> = p.y[old..].iter().map(|y| y - p.base).collect();
            for u in &p.uses { for (l, v) in new.iter_mut().zip(feels(&self.cols, &u.thought, old)) { *l -= u.w * v; } }
            work += p.uses.len() * (n - old);
            p.left.extend(new);
            for u in &mut p.uses { let from = u.felt.len(); if from < n { u.felt.extend(feels(&self.cols, &u.thought, from)); } }
            l.base += p.base;
            work += p.uses.len() * n;
            let mut told = vec![0.0f32; n];
            let mut back = vec![0.0f32; n];
            let care = if self.whole { 1.0 } else { 1.0 + l.seen / (n as f64 * YOUNG) };
            l.seen += from as f64;
            for u in p.uses.drain(..) {
                for ((t, l), v) in told.iter_mut().zip(&p.left).zip(&u.felt) { *t = l * v + u.w; }
                let share = ((1.0 - (CHANCE / witness(&self.ends, &told).1.max(1e-9)).powi(2)).max(0.0) / care) as f32;
                if share < 1.0 { for (b, v) in back.iter_mut().zip(&u.felt) { *b += (1.0 - share) * u.w * v; } }
                if share > 0.0 { if let Some(o) = l.thoughts.iter_mut().find(|o| o.0 == u.thought) { o.1 += share * u.w; } else { l.thoughts.push((u.thought, share * u.w)); } }
            }
            for (l, b) in p.left.iter_mut().zip(&back) { *l += b; }
            p.base = 0.0;
            p.left.drain(..from);
            p.y.clone_from(&p.left);
        }
        for c in &mut self.cols { c.drain(..from); }
        self.ends.drain(..gone);
        for e in &mut self.ends { *e -= from; }
        (work, from)
    }
}

// ---------------------------------------------------------------- the world

struct City { name: &'static str, mean: [f32; Q], /** By steps of six hours since 2016: what was felt and what came of the eight questions. */ felt: Vec<Option<(Numbers, [i8; Q])>> }
fn cities(dir: &str, which: &[(&'static str, &'static str, f64)], from: usize, to: usize, known: usize) -> Vec<City> {
    let mut out = vec![];
    for some in which.chunks(2) { out.extend(std::thread::scope(|s| { let h: Vec<_> = some.iter().map(|&(id, name, lon)| s.spawn(move || {
        let h = load(dir, id, from..=to);
        let mut felt = vec![None; h.len() / 6 + 1];
        let mut sum = [(0.0f32, 1e-9f32); Q];
        for m in moments(&h, lon).into_iter().filter(|m| m.hour % 6 == 0) {
            let y: [i8; Q] = std::array::from_fn(|q| m.y[q]);
            if m.year < known { for q in 0..Q { if y[q] != 0 { sum[q].0 += f32::from(y[q]); sum[q].1 += 1.0; } } }
            felt[m.hour / 6] = Some((numbers(&h, lon, m.hour), y));
        }
        City { name, mean: sum.map(|s| s.0 / s.1), felt }
    })).collect(); h.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>() })); }
    out
}

/// A way of life: portions of thinking every so many steps.
#[derive(Clone, Copy, Debug)]
struct Plan { every: usize, portions: usize, /** So many memories at most, */ most: usize, /** and after this day of life no more thinking */ until: usize, /** and only so many memories. */ rest: usize, /** The work it took to choose it, paid at birth. */ chosen: usize }
#[derive(Clone, Copy)]
enum Way { Plan(Plan), /** The numbers we had written in before: every five days, if memories have grown by a tenth, forty nights of sixty trials; nothing is forgotten. */ Old, /** Portions a step, how often to forget: at any moment, about anything. */ Random(f64, f64), Never }
struct World { /** By city: the ideas of people about it. */ ideas: Option<Arc<Vec<Vec<Idea>>>>, who: Vec<usize>, born: usize, /** So many steps have passed since birth; a whole year for lives of the past. */ passed: usize, /** Write down every forecast. */ diary: bool, whole: bool, lore: Option<Arc<Vec<Lore>>>, dear: f64, carry: f64, stake: f64, seed: u64 }
#[derive(Default)]
struct Out { /** What every idea has brought to eat: the food with it less the food without it. */ fed: std::collections::BTreeMap<(usize, usize), f64>, lived: f64, alive: f64, /** How much of the uncertainty of the eight questions her forecasts took away in this year; a dead body takes away nothing. */ known: f64, portions: [usize; Q], drops: usize, steps: usize, used: f64, paid: f64, eaten: f64, memory: usize, lore: Vec<Lore>, /** As it is at the end: what is in the stores, how much she remembers. */ stores: Vec<f64>, remembers: usize, /** Step, body, question, what she says of it against the usual, what came against the usual. */ diary: Vec<(usize, usize, usize, f32, Option<f32>)>, /** Step by step: eaten, paid, remembered, thoughts, stores. */ history: Vec<(f64, f64, usize, usize, Vec<f64>)> }

fn live(all: &[City], w: &World, way: Way, free: bool) -> Out {
    let (stake, living) = (w.stake as f32, knob("LIVING", 0.2));
    let (mut r, mut own) = (Rng::new("life", w.seed), Rng::new("own", w.seed));
    let mut m = Mind { whole: w.whole, ..Mind::new(NUMBERS, Q, true) };
    let mut root: Vec<Lore> = w.lore.as_ref().map_or_else(|| vec![Lore::default(); Q], |l| l.to_vec());
    // How unusual the weather was, for all that is remembered.
    let mut unusual: Vec<Vec<f32>> = vec![vec![]; Q];
    let mut store: Vec<f64> = vec![START; w.who.len()];
    let mut ends: Vec<usize> = vec![YEAR; w.who.len()];
    let mut due = vec![vec![0.0f32; w.who.len()]; SETTLED + 1];
    let mut wait: std::collections::VecDeque<Vec<(usize, &Numbers, &[i8; Q])>> = Default::default();
    let mut o = Out::default();
    let unsure: f64 = w.who.iter().map(|&c| all[c].felt.iter().skip(w.born).take(YEAR).flatten().map(|(_, y)| (0..Q).filter(|q| y[*q] != 0).map(|q| f64::from(f32::from(y[q]) - all[c].mean[q]).powi(2)).sum::<f64>()).sum::<f64>()).sum();
    let mut brings: [f32; Q] = std::array::from_fn(|q| root[q].brings);
    let price = if free { 0.0 } else { w.dear / 1e6 };
    let (mut turn, mut thought_at) = (0, 0);
    // What the ideas of people add to her own word, about what is seen in this city at this step.
    let hint = |c: usize, q: usize, x: &Numbers, t: usize| w.ideas.as_ref().map_or(0.0, |i| i[c].iter().filter(|i| i.q == q && i.since <= w.born + t && i.holds(x)).map(|i| i.w).sum::<f32>());
    for t in 0..w.passed {
        let mut now = vec![];
        let mut used = 0;
        for (b, &c) in w.who.iter().enumerate() {
            if store[b] <= 0.0 { continue; }
            let city = &all[c];
            if let Some(Some((x, y))) = city.felt.get(w.born + t) {
                for q in 0..Q {
                    if root[q].thoughts.is_empty() && m.parts[q].uses.is_empty() { continue; }
                    if w.diary { o.diary.push((t, b, q, root[q].says(x) + m.parts[q].says(x) + hint(c, q, x, t), (y[q] != 0).then(|| f32::from(y[q]) - city.mean[q]))); }
                    if y[q] == 0 { continue; }
                    let (more, was) = (root[q].says(x) + m.parts[q].says(x) + hint(c, q, x, t), f32::from(y[q]) - city.mean[q]);
                    if let Some(all) = &w.ideas { for (k, i) in all[c].iter().enumerate() { if i.q == q && i.since <= w.born + t { used += 1; if i.holds(x) { *o.fed.entry((c, k)).or_default() += f64::from(stake * (more.signum() - (more - i.w).signum()) * was); } } } }
                    used += root[q].thoughts.len() + m.parts[q].uses.len();
                    o.known += (f64::from(was).powi(2) - f64::from(f32::from(y[q]) - (city.mean[q] + more).clamp(-1.0, 1.0)).powi(2)) / unsure;
                    due[(t + LATE[q]) % (SETTLED + 1)][b] += stake * more.signum() * was;
                }
                if y.iter().all(|y| *y != 0) { now.push((b, x, y)); }
            }
            let food = std::mem::take(&mut due[t % (SETTLED + 1)][b]);
            o.eaten += f64::from(food);
            store[b] = (store[b] + f64::from(food)).min(FULL) - living;
            if store[b] <= 0.0 { store[b] = 0.0; ends[b] = t; }
        }
        // What was seen a day ago has all its answers now, if the body that saw it still lives.
        wait.push_back(now);
        if wait.len() > SETTLED {
            let mut some = false;
            for (b, x, y) in wait.pop_front().unwrap() { if store[b] <= 0.0 { continue; } some = true; m.sees(x); for q in 0..Q { let was = f32::from(y[q]) - all[w.who[b]].mean[q]; m.parts[q].y.push(was - root[q].says(x) - hint(w.who[b], q, x, t - SETTLED)); unusual[q].push(was); } }
            if some { m.ends.push(m.len()); }
        }
        let pays = |store: &mut Vec<f64>, work: f64, o: &mut Out| { let (sum, c) = (store.iter().sum::<f64>(), work * price); o.paid += c.min(sum); for s in store.iter_mut() { *s = if c >= sum { 0.0 } else { *s * (1.0 - c / sum) }; } };
        if let (0, Way::Plan(p)) = (t, way) { pays(&mut store, p.chosen as f64, &mut o); }
        // To use what is understood is work too: every thought looks at what every body sees now.
        o.used += used as f64 * price;
        pays(&mut store, used as f64, &mut o);
        pays(&mut store, w.carry * m.len() as f64, &mut o);
        let alive = |store: &[f64]| store.iter().filter(|s| **s > 0.0).count();
        if alive(&store) == 0 { for e in &mut ends { *e = (*e).min(t); } break; }
        o.steps += 1;
        let old = t % 20 == 0 && m.len() >= 12 && m.len() as f64 >= 1.1 * thought_at as f64;
        if old { thought_at = m.len(); }
        for k in 0..MOST {
            // Some(None): forget; Some(Some(q)): think about q.
            let deed: Option<Option<usize>> = match way {
                Way::Never => None,
                Way::Old => if old { turn += 1; Some(Some(turn % Q)) } else { None },
                Way::Plan(p) => if m.ends.len() > 1 && m.len() > if t < p.until { p.most } else { p.rest } { Some(None) } else if k < p.portions && t % p.every == 0 && t < p.until { turn += 1; Some(Some(turn % Q)) } else { None },
                Way::Random(think, forget) => if k == 0 && own.unit() < forget { Some(None) } else if own.unit() < think / (1.0 + think) { Some(Some(own.below(Q))) } else { None },
            };
            let Some(deed) = deed else { break };
            let work = if let Some(q) = deed {
                let work = m.thinks(q, TRIES, &mut r);
                o.portions[q] += 1;
                // What her understanding would have brought to eat on all she remembers; of few memories she does not make much.
                let p = &m.parts[q];
                if !p.left.is_empty() && !(p.uses.is_empty() && root[q].thoughts.is_empty()) {
                    let sum: f32 = p.left.iter().zip(&unusual[q]).map(|(l, y)| (y - l).signum() * y).sum();
                    let n = p.left.len() as f32;
                    brings[q] = (stake * sum + 200.0 * root[q].brings) / (n + 200.0);
                }
                work + m.len()
            } else {
                o.drops += 1;
                for q in 0..Q { root[q].brings = brings[q]; }
                let (work, gone) = m.lets_go(&mut root, false);
                for v in &mut unusual { v.drain(..gone); }
                work
            };
            pays(&mut store, work as f64, &mut o);
            if alive(&store) == 0 { for e in &mut ends { *e = (*e).min(t); } break; }
        }
        o.memory = o.memory.max(m.len());
        if w.diary { o.history.push((o.eaten, o.paid, m.len(), root.iter().map(|l| l.thoughts.len()).sum::<usize>() + m.parts.iter().map(|p| p.uses.len()).sum::<usize>(), store.clone())); }
        if alive(&store) == 0 { break; }
    }
    o.stores = store.clone();
    o.remembers = m.len();
    o.lived = ends.iter().map(|e| *e as f64 / YEAR as f64).sum::<f64>() / ends.len() as f64;
    o.alive = ends.iter().filter(|e| **e == YEAR).count() as f64 / ends.len() as f64;
    if w.whole { for (l, p) in root.iter_mut().zip(&mut m.parts) { l.base += p.base; l.thoughts.extend(p.uses.drain(..).map(|u| (u.thought, u.w))); } } else { m.lets_go(&mut root, true); }
    for (l, b) in root.iter_mut().zip(brings) { l.brings = b; }
    o.lore = root;
    o
}
fn many<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| { let h: Vec<_> = (0..threads).map(|_| s.spawn(|| { let mut v = vec![]; loop { let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if k >= n { break v; } v.push((k, f(k))); } })).collect(); h.into_iter().flat_map(|h| h.join().unwrap()).collect() });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}
fn some_cities(all: usize, bodies: usize, r: &mut Rng) -> Vec<usize> { let mut v: Vec<usize> = (0..all).collect(); for i in (1..all).rev() { let j = r.below(i + 1); v.swap(i, j); } v.truncate(bodies); v }

/// Where a line of minds lives: the year the first of them is born in, the prices, and the rest by lot.
#[derive(Clone, Copy)]
struct Field { from: usize, /** Food for a million trials. */ dear: f64, /** To carry a memory for one step costs as much as so many trials. */ carry: f64, /** How much a right answer feeds. */ stake: f64, bodies: usize, seed: u64 }
/// A line of minds: the first is born empty, every next one a year later in other cities with what the one before had understood.
fn line(all: &[City], f: Field, way: &dyn Fn(usize, &[Out]) -> Way, free: bool) -> Vec<Out> {
    let mut r = Rng::new("line", f.seed);
    let day = r.below(330 * 4);
    let mut out: Vec<Out> = vec![];
    for g in 0..LONG {
        let w = World { ideas: None, who: some_cities(all.len(), f.bodies, &mut r), born: (31 + 365 * (f.from - 2016 + g)) * 4 + day, passed: YEAR, diary: false, whole: false, lore: out.last().map(|o| Arc::new(o.lore.clone())), dear: f.dear, carry: f.carry, stake: f.stake, seed: r.0 };
        let o = live(all, &w, way(g, &out), free);
        out.push(o);
    }
    out
}
const LONG: usize = 3;
const DEAR: (f64, f64) = (3.0, 60.0);
const CARRY: (f64, f64) = (10.0, 100.0);
const STAKE: (f64, f64) = (0.09, 0.18);
const BODIES: (f64, f64) = (5.0, 20.0);
fn between(x: (f64, f64), r: &mut Rng) -> f64 { x.0 * (x.1 / x.0).powf(r.unit()) }
/// So many worlds of the past, their prices spread evenly from cheap to dear; the records of the past end with 2021, and the last
/// of a line must live its whole year within them.
fn fields(n: usize, r: &mut Rng) -> Vec<Field> { (0..n).map(|k| { let u = (k as f64 + r.unit()) / n as f64; Field { from: 2016 + r.below(6 - LONG), dear: DEAR.0 * (DEAR.1 / DEAR.0).powf(u), carry: between(CARRY, r), stake: between(STAKE, r), bodies: between(BODIES, r).round() as usize, seed: { r.unit(); r.0 } } }).collect() }

// ---------------------------------------------------------------- the experience of the line: who lived how, and what came of it

/// What she weighs when she chooses how to live: what she was born with, what her body feels, and the way of life itself.
const WEIGHS: [&str; 13] = ["food expected from birth", "size of a meal", "bodies (log2)", "what a trial costs a body (log2)", "what a memory costs a body (log2)", "portions a step (log2)", "memories while learning (log2)", "steps of learning (log2)", "memories afterwards (log2)", "food for all the learning, lived through in her mind (log2)", "food for all the memories afterwards (log2)", "looks seen while learning (log2)", "portions while learning (log2)"];
/// The way of life alone: all that is left to one who does not feel herself.
const ALONE: [usize; 4] = [5, 6, 7, 8];
/// What depends on the way of life; the rest is felt once at birth.
const WAY: std::ops::RangeInclusive<usize> = 5..=12;
/// Any way of life at all.
fn any_plan(r: &mut Rng) -> Plan {
    let two = |a: f64, b: f64, r: &mut Rng| 2f64.powf(a + (b - a) * r.unit());
    let (rate, most) = (two(-3.0, 4.5, r), two(5.5, 13.0, r));
    let until = if r.below(8) == 0 { YEAR as f64 } else { two(2.0, 10.5, r) };
    Plan { every: (1.0 / rate).round().max(1.0) as usize, portions: rate.round().max(1.0) as usize, most: most as usize, until: until as usize, rest: (most * two(-7.0, 0.0, r)) as usize, chosen: 0 }
}
/// A way of life a little different from this one: every number stays as it is or changes, up to twofold.
fn like(p: Plan, r: &mut Rng) -> Plan {
    let mut near = |v: usize| if r.below(2) == 0 { v } else { ((v as f64 * 2f64.powf(2.0 * r.unit() - 1.0)).round() as usize).max(1) };
    let (every, portions) = if p.every > 1 { (near(p.every), 1) } else { (1, near(p.portions)) };
    let (most, until, rest) = (near(p.most), near(p.until), near(p.rest));
    Plan { every, portions, most, until: until.min(YEAR), rest: rest.min(most), chosen: p.chosen }
}
fn weighed(p: &Plan, f: &Field, lore: f32) -> Vec<f32> {
    let (rate, bodies, year) = (p.portions as f64 / p.every as f64, f.bodies as f64, YEAR as f64);
    let l = |v: f64| v.max(1e-9).log2() as f32;
    let (trial, memory) = (f.dear / 1e6 / bodies, f.dear / 1e6 * f.carry / bodies);
    let (most, until, rest) = (p.most as f64, (p.until as f64).min(year), p.rest as f64);
    // She lives the learning through in her mind: memories come with every step until there are too many, then half of them go, and
    // so on: three quarters are there on the average.
    let fills = (most / bodies).min(until);
    let learning = (rate * TRIES as f64 * trial + memory) * (0.5 * bodies * fills * fills + 0.75 * most * (until - fills));
    vec![lore, f.stake as f32, l(bodies), l(trial), l(memory), l(rate), l(most), l(until), l(rest), l(learning), l(memory * rest * (year - until)), l(bodies * until), l(rate * until)]
}
/// The experience of a line, thought over by the same organ that thinks about the weather. Several voices: each has thought over its
/// own half of the lives, and she listens to all of them.
struct Sage { voices: Vec<Lore>, feels: Vec<usize>, /** Such a share of her stores she gives at birth for choosing how to live. */ gives: f64 }
impl Sage {
    fn new(feels: &[usize]) -> Self { Sage { voices: vec![], feels: feels.to_vec(), gives: 0.02 } }
    fn sees(&self, p: &Plan, f: &Field, lore: f32) -> Vec<f32> { let w = weighed(p, f, lore); self.feels.iter().map(|k| w[*k]).collect() }
    /// She feels herself once, and of every thought only what it says about the way of life is left. Then she imagines one way after
    /// another, half of them anything at all and half variations of the best so far, as many as she can pay for with the share she
    /// gives, and takes the one that promises most. Without any experience, the first that comes to mind.
    fn chooses(&self, f: &Field, lore: f32, r: &mut Rng) -> Plan {
        if self.voices.is_empty() { return any_plan(r); }
        let mut now = self.sees(&any_plan(&mut Rng::new("feels", 0)), f, lore);
        let mut left: Vec<(Thought, f32)> = vec![];
        let mut work = 0;
        for (t, w) in self.voices.iter().flat_map(|v| &v.thoughts) {
            let (way, feeling): (Thought, Thought) = t.iter().partition(|s| WAY.contains(&self.feels[usize::from(s.a)]));
            work += 1;
            if way.is_empty() { continue; }
            let w = w * thinks(&feeling, &now);
            if let Some(o) = left.iter_mut().find(|o| o.0 == way) { o.1 += w; } else { left.push((way, w)); }
        }
        let most = (self.gives * START * f.bodies as f64 / (f.dear / 1e6)) as usize;
        let mut best: Option<(f32, Plan)> = None;
        loop {
            let p = match best { Some((_, p)) if r.below(2) == 0 => like(p, r), _ => any_plan(r) };
            now = self.sees(&p, f, lore);
            work += left.len() + 1;
            let hope = left.iter().map(|(t, w)| w * thinks(t, &now)).sum();
            if best.is_none_or(|b| hope > b.0) { best = Some((hope, p)); }
            if work + left.len() > most { break; }
        }
        Plan { chosen: work, ..best.unwrap().1 }
    }
    fn save(&self, path: &str) { std::fs::write(path, format!("feels\t{}\t{}\n", self.feels.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(","), self.gives) + &self.voices.iter().enumerate().map(|(k, l)| format!("{k}\t{}\t\n", l.base) + &l.thoughts.iter().map(|(t, w)| format!("{k}\t{w}\t{}\n", t.iter().map(|s| format!("{},{}", s.a, s.cut)).collect::<Vec<_>>().join(";"))).collect::<String>()).collect::<String>()).unwrap(); }
    fn load(path: &str) -> Sage {
        let mut s = Sage::new(&[]);
        for l in std::fs::read_to_string(path).unwrap().lines() {
            let f: Vec<&str> = l.split('\t').collect();
            if f[0] == "feels" { s.feels = f[1].split(',').map(|v| v.parse().unwrap()).collect(); if !f[2].is_empty() { s.gives = f[2].parse().unwrap(); } continue; }
            let (k, w): (usize, f32) = (f[0].parse().unwrap(), f[1].parse().unwrap());
            if f[2].is_empty() { assert_eq!(k, s.voices.len()); s.voices.push(Lore { base: w, ..Default::default() }); } else { s.voices[k].thoughts.push((f[2].split(';').map(|s| { let (a, c) = s.split_once(',').unwrap(); Sense { a: a.parse().unwrap(), b: None, cut: c.parse().unwrap() } }).collect(), w)); }
        }
        s
    }
}
/// One life of the past: whose it was, where, what it was born with, how it was lived and what came of it.
struct Past { line: usize, field: Field, lore: f32, plan: Plan, /** For the choice, if all voices were heard. */ gave: f64, lived: f32, known: f32, /** The same of the children who lived on what this one had understood. */ after: Vec<(f32, f32)> }
/// What a life was worth: its own year and, by halves, the years of its children.
fn worth(p: &Past) -> f32 { let (mut s, mut n, mut w) = (p.lived + p.known, 1.0, 1.0); for &(l, k) in &p.after { w *= 0.5; s += w * (l + k); n += w; } s / n }
fn born_with(o: &[Out]) -> f32 { o.last().map_or(0.0, |o| o.lore.iter().map(|l| l.brings).sum()) }
/// Shares of the stores tried at birth for choosing how to live; which is best is learned with the rest.
const GIVES: [f64; 6] = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16];
/// Lines live: the first ones anyhow, later ones as the experience tells. Half of the later lines listen to all the voices, as she
/// will; the other half listen to one voice each, so that what only a few believe is tried too. Half of either live a little
/// differently from what they were told.
fn generation(all: &[City], sage: &Sage, n: usize, from: usize, series: &str, threads: usize) -> Vec<Past> {
    let fields = fields(n, &mut Rng::new(series, from as u64));
    many(n, threads, |k| {
        let f = fields[k];
        let (r, plans) = (std::cell::RefCell::new(Rng::new(series, f.seed)), std::cell::RefCell::new(vec![]));
        let mut mine = Sage { voices: sage.voices.clone(), feels: sage.feels.clone(), gives: GIVES[r.borrow_mut().below(GIVES.len())] };
        let one = k % 4 > 1;
        if one && !mine.voices.is_empty() { let v = r.borrow_mut().below(mine.voices.len()); mine.voices = vec![mine.voices.swap_remove(v)]; }
        let lives = line(all, f, &|_, before| { let (mut r, lore) = (r.borrow_mut(), born_with(before)); let mut p = mine.chooses(&f, lore, &mut r); if !mine.voices.is_empty() && k % 2 == 1 { p = like(p, &mut r); } plans.borrow_mut().push((lore, p)); Way::Plan(p) }, false);
        lives.iter().zip(plans.into_inner()).enumerate().map(|(g, (o, (lore, plan)))| Past { line: from + k, field: f, lore, plan, gave: if one { 0.0 } else { mine.gives }, lived: o.lived as f32, known: o.known as f32, after: lives[g + 1..].iter().map(|o| (o.lived as f32, o.known as f32)).collect() }).collect::<Vec<_>>()
    }).into_iter().flatten().collect()
}
fn understands(past: &[&Past], feels: &[usize], threads: usize, seed: u64) -> Sage {
    let mut sage = Sage::new(feels);
    let voices = many(knob("VOICES", 24.0) as usize, threads, |v| {
        let mut r = Rng::new("voice", seed ^ v as u64);
        let mut m = Mind::new(feels.len(), 1, false);
        let (mut last, mut hears) = (usize::MAX, true);
        for p in past {
            if p.line != last { if m.len() > m.ends.last().copied().unwrap_or(0) { m.ends.push(m.len()); } last = p.line; hears = r.below(2) == 0; }
            if hears { m.sees(&sage.sees(&p.plan, &p.field, p.lore)); m.parts[0].y.push(worth(p)); }
        }
        if m.len() > m.ends.last().copied().unwrap_or(0) { m.ends.push(m.len()); }
        for _ in 0..knob("NIGHTS", 500.0) as usize { m.thinks(0, 60, &mut r); }
        let p = &m.parts[0];
        Lore { base: p.base, thoughts: p.uses.iter().map(|u| (u.thought.clone(), u.w)).collect(), ..Default::default() }
    });
    sage.voices = voices;
    // How much to give for the choice: what went best with those who chose at all.
    let went = |g: f64| average(past.iter().filter(|p| p.plan.chosen > 0 && p.gave == g).map(|p| f64::from(worth(p))));
    if past.iter().any(|p| p.plan.chosen > 0) { sage.gives = GIVES.into_iter().max_by(|a, b| went(*a).total_cmp(&went(*b))).unwrap(); }
    sage
}

/// A timetable of ours: every,portions,most,until,rest.
fn plan(t: &str) -> Plan { let v: Vec<f64> = t.split(',').map(|v| if v == "-" { f64::INFINITY } else { v.parse().unwrap() }).collect(); Plan { every: v[0] as usize, portions: v[1] as usize, most: v[2] as usize, until: v[3] as usize, rest: v[4] as usize, chosen: 0 } }
/// Our four plans, each for its quarter of the price.
fn by_price(four: &[Plan], dear: f64) -> Plan { four[((4.0 * (dear / DEAR.0).ln() / (DEAR.1 / DEAR.0).ln()) as usize).min(3)] }
fn average(v: impl Iterator<Item = f64>) -> f64 { let (s, n) = v.fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0)); s / n }

// ---------------------------------------------------------------- the ideas of people

type When = Vec<(Sense, bool)>;
/// `name` is the number of the letter that brought it; what she made of it herself is called 12.1, 12.2 and so on.
#[derive(Clone, Debug)]
struct Idea { name: String, since: usize, city: usize, q: usize, when: When, w: f32, promise: f64, years: Vec<f64> }
/// Compared in whole tenths and strictly, as the page does it: 20.6 less 19.5 is not more than 1.1.
fn holds(when: &When, x: &[f32]) -> bool { let ten = |v: f32| (v * 10.0).round(); when.iter().all(|(s, more)| { let (v, cut) = (ten(x[usize::from(s.a)]) - s.b.map_or(0.0, |b| ten(x[usize::from(b)])), ten(s.cut)); if *more { v > cut } else { v < cut } }) }
impl Idea { fn holds(&self, x: &[f32]) -> bool { holds(&self.when, x) } }
/// `pressure change 12h < -3.5`, `rain 6h ago > 0`, `sky now > 7`, `hour < 6`, `day > 300`
fn told(when: &When) -> String {
    when.iter().map(|(s, more)| {
        let (a, sign) = (usize::from(s.a), if *more { ">" } else { "<" });
        let what = if a == NUMBERS - 2 { "hour".into() } else if a == NUMBERS - 1 { "day".into() } else {
            let kind = senses::KIND[a % KINDS];
            match s.b { Some(b) => format!("{kind} change {}h", AGO[usize::from(b) / KINDS]), None if a < KINDS => format!("{kind} now"), None => format!("{kind} {}h ago", AGO[a / KINDS]) }
        };
        format!("{what} {sign} {:.1}", s.cut)
    }).collect::<Vec<_>>().join(" & ")
}
fn heard(text: &str) -> Option<When> {
    let when: Option<When> = text.split(" & ").map(|c| {
        let w: Vec<&str> = c.split(' ').collect();
        let (n, sign, cut) = (w.len(), *w.get(w.len().checked_sub(2)?)?, w.last()?.parse::<f32>().ok().filter(|v| v.is_finite() && v.abs() < 10_000.0)?);
        let more = match sign { ">" => true, "<" => false, _ => return None };
        let ago = |t: &str| AGO.iter().position(|a| *a > 0 && format!("{a}h") == t);
        let kind = |w: &[&str]| senses::KIND.iter().position(|k| *k == w.join(" "));
        let (a, b) = match &w[..n - 2] {
            ["hour"] => (NUMBERS - 2, None),
            ["day"] => (NUMBERS - 1, None),
            [k @ .., "now"] => (kind(k)?, None),
            [k @ .., h, "ago"] => (ago(h)? * KINDS + kind(k)?, None),
            [k @ .., "change", h] => (kind(k)?, Some(ago(h)? * KINDS + kind(k)?)),
            _ => return None,
        };
        Some((Sense { a: a as u8, b: b.map(|b| b as u8), cut }, more))
    }).collect();
    when.filter(|w| (1..=3).contains(&w.len()))
}
/// One line of the file of ideas that live in her: name, since, city, question, more or less, weight, food a year, the nine years, conditions.
fn living(file: &str, here: &[(&str, &str, f64)]) -> Vec<Idea> {
    std::fs::read_to_string(file).unwrap().lines().map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        Idea { name: f[0].into(), since: hour_of(&format!("{}:00", f[1].trim_end_matches('Z'))).unwrap() / 6, city: here.iter().position(|h| h.1 == f[2]).unwrap(), q: ASK.iter().position(|a| *a == f[3]).unwrap(), w: f[5].parse().unwrap(), promise: f[6].parse().unwrap(), years: f[7].split(',').map(|v| v.parse().unwrap()).collect(), when: heard(f[8]).unwrap() }
    }).collect()
}
fn by_city(ideas: &[Idea], cities: usize) -> Vec<Vec<Idea>> { let mut v = vec![vec![]; cities]; for i in ideas { v[i.city].push(i.clone()); } v }

const SPELL: usize = 16;
/// Nine years of one city, as she sees them: what was felt, what came against the usual, what she would have said.
#[derive(Clone)]
struct Past9 { felt: Arc<Vec<(usize, usize, Numbers)>>, was: Arc<Vec<[f32; Q]>>, says: Vec<[f32; Q]> }
fn past9(c: &City, lore: &[Lore], years: std::ops::Range<usize>) -> Past9 {
    let (mut felt, mut was, mut says) = (vec![], vec![], vec![]);
    for (t, l) in c.felt.iter().enumerate() {
        let (Some((x, y)), year) = (l, date(t as i64 / 4).0) else { continue };
        if !years.contains(&year) { continue; }
        felt.push((t / SPELL, year - years.start, *x));
        was.push(std::array::from_fn(|q| if y[q] == 0 { f32::NAN } else { f32::from(y[q]) - c.mean[q] }));
        says.push(std::array::from_fn(|q| lore[q].says(x)));
    }
    Past9 { felt: Arc::new(felt), was: Arc::new(was), says }
}
struct Trial { held: usize, mean: f64, sure: f64, w: f32, years: Vec<f64>, why: &'static str }
impl Trial { fn a_year(&self) -> f64 { self.years.iter().sum::<f64>() / self.years.len() as f64 } }
const STAKE_NOW: f32 = 0.13;
/// The trial of one idea over all she knows. `claims`: what its author said, more likely or less; her own ideas claim nothing.
fn trial(p: &Past9, q: usize, when: &When, claims: Option<bool>, span: usize) -> Trial {
    let it: Vec<usize> = (0..p.felt.len()).filter(|i| holds(when, &p.felt[*i].2) && !p.was[*i][q].is_nan()).collect();
    let mut t = Trial { held: it.len(), mean: 0.0, sure: 0.0, w: 0.0, years: vec![0.0; span], why: "" };
    if it.len() < 60 { t.why = "rare"; return t; }
    let (mut sum, mut sq, mut n, mut one, mut last) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, usize::MAX);
    for &i in &it {
        if p.felt[i].0 != last { sum += one; sq += one * one; n += 1.0; one = 0.0; last = p.felt[i].0; }
        one += f64::from(p.was[i][q] - p.says[i][q]);
    }
    sum += one; sq += one * one;
    t.mean = sum / it.len() as f64;
    if n < 12.0 { t.why = "rare"; return t; }
    t.sure = sum / (sq - sum * sum / n).max(1e-9).sqrt();
    if claims.is_some_and(|c| c != (t.mean > 0.0)) { t.why = "direction"; return t; }
    if t.sure.abs() < 4.0 { t.why = "unsure"; return t; }
    t.w = (t.mean * (1.0 - (CHANCE / t.sure).powi(2))) as f32;
    for &i in &it { let (s, was) = (p.says[i][q], p.was[i][q]); t.years[p.felt[i].1] += f64::from(STAKE_NOW * ((s + t.w).signum() - s.signum()) * was); }
    if t.years.iter().filter(|y| **y > 0.0).count() < (span * 7).div_ceil(9) { t.why = "years"; }
    t
}
/// From now on it belongs to what she knows.
fn enters(p: &mut [Past9], i: &Idea) { let p = &mut p[i.city]; for (f, s) in p.felt.iter().zip(&mut p.says) { if i.holds(&f.2) { s[i.q] += i.w; } } }
/// A condition by lot, its mark taken from a moment that was.
fn condition(p: &Past9, r: &mut Rng) -> Option<(Sense, bool)> {
    let a = r.below(NUMBERS);
    let (a, b) = if a >= NUMBERS - 2 || r.below(2) == 0 { (a, None) } else { (a % KINDS, Some((1 + r.below(AGO.len() - 1)) * KINDS + a % KINDS)) };
    marked(p, a, b, r).map(|s| (s, r.below(2) == 0))
}
fn marked(p: &Past9, a: usize, b: Option<usize>, r: &mut Rng) -> Option<Sense> {
    let x = &p.felt[r.below(p.felt.len())].2;
    let cut = ((x[a] - b.map_or(0.0, |b| x[b])) * 10.0).round() / 10.0;
    if cut.is_nan() { None } else { Some(Sense { a: a as u8, b: b.map(|b| b as u8), cut }) }
}
fn by_lot(p: &[Past9], r: &mut Rng) -> Option<(usize, usize, When)> {
    let (c, q) = (r.below(p.len()), r.below(Q));
    let mut when = vec![condition(&p[c], r)?];
    if r.below(2) == 0 { when.push(condition(&p[c], r)?); }
    Some((c, q, when))
}
/// What a person sees on the page: what the idea would have been worth in the year shown there.
fn on_page(p: &Past9, q: usize, when: &When) -> Option<(f64, bool)> {
    let it: Vec<usize> = (0..p.felt.len()).filter(|i| holds(when, &p.felt[*i].2) && !p.was[*i][q].is_nan()).collect();
    if it.len() < 20 { return None; }
    let w = it.iter().map(|&i| p.was[i][q] - p.says[i][q]).sum::<f32>() / it.len() as f32;
    Some((it.iter().map(|&i| f64::from(STAKE_NOW * ((p.says[i][q] + w).signum() - p.says[i][q].signum()) * p.was[i][q])).sum(), w > 0.0))
}
/// She thinks an idea on: one thing in it becomes different.
fn changed(p: &[Past9], from: &Idea, r: &mut Rng) -> Option<(usize, usize, When)> {
    let (mut c, mut q, mut when) = (from.city, from.q, from.when.clone());
    let k = r.below(when.len());
    match r.below(6) {
        0 | 1 => { let s = when[k].0; when[k].0 = marked(&p[c], usize::from(s.a), s.b.map(usize::from), r)?; }
        2 => when[k] = condition(&p[c], r)?,
        3 => if when.len() < 3 { when.push(condition(&p[c], r)?) } else { when.remove(k); },
        4 => c = r.below(p.len()),
        _ => q = r.below(Q),
    }
    Some((c, q, when))
}
const TRIED: usize = 60;
/// The best of so many trials, if any stands.
fn born(p: &[Past9], span: usize, mut next: impl FnMut() -> Option<(usize, usize, When)>) -> Option<Idea> {
    let mut best: Option<Idea> = None;
    for _ in 0..TRIED {
        let Some((city, q, when)) = next() else { continue };
        let t = trial(&p[city], q, &when, None, span);
        if t.why.is_empty() && best.as_ref().is_none_or(|b| t.a_year() > b.promise) { best = Some(Idea { name: String::new(), since: 0, city, q, w: t.w, promise: t.a_year(), years: t.years, when }); }
    }
    best
}
/// She grows up in the present twenty cities, a life for a year, every one an heir of the one before.
fn grown(all: &[City], sage: &Sage, lives: usize) -> (Vec<Out>, Rng) {
    let f = present(all.len());
    let (mut r, mut before): (Rng, Vec<Out>) = (Rng::new("now", f.seed), vec![]);
    for g in 0..lives {
        let p = sage.chooses(&f, born_with(&before), &mut r);
        let w = World { ideas: None, who: (0..all.len()).collect(), born: (366 + 365 * g) * 4, passed: YEAR, diary: false, whole: false, lore: before.last().map(|o| Arc::new(o.lore.clone())), dear: f.dear, carry: f.carry, stake: f.stake, seed: f.seed + g as u64 };
        before.push(live(all, &w, Way::Plan(p), false));
    }
    (before, r)
}
fn present(bodies: usize) -> Field { Field { from: 2017, dear: knob("DEAR", 13.0), carry: knob("CARRY", 30.0), stake: knob("STAKE", 0.13), bodies, seed: 20_261_224 } }
fn base64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    b.chunks(3).flat_map(|c| { let n = u32::from(c[0]) << 16 | u32::from(*c.get(1).unwrap_or(&0)) << 8 | u32::from(*c.get(2).unwrap_or(&0)); (0..4).map(move |i| if i <= c.len() { A[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' }) }).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads = knob("THREADS", 2.0) as usize;
    let here: Vec<(&str, &str, f64)> = STATIONS.iter().chain(&FRESH).copied().take(20).collect();
    match a[2].as_str() {
        "judge" => {
            let all = cities(&a[1], &here, 2016, 2025, 2026);
            let (before, _) = grown(&all, &Sage::load(&a[3]), 9);
            let lore = &before.last().unwrap().lore;
            let mut p: Vec<Past9> = all.iter().map(|c| past9(c, lore, 2016..2025)).collect();
            let mut lives = living(&a[4], &here);
            for i in &lives { enters(&mut p, i); }
            let since = hour_of(&format!("{}:00", a[6].trim_end_matches('Z'))).unwrap() / 6;
            let line = |i: &Idea| format!("{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.3}\t{}\t{}", i.name, a[6], here[i.city].1, ASK[i.q], if i.w > 0.0 { "more" } else { "less" }, i.w, i.promise, i.years.iter().map(|y| format!("{y:.2}")).collect::<Vec<_>>().join(","), told(&i.when));
            let mut best: Option<Idea> = None;
            let mut came = vec![];
            for l in std::fs::read_to_string(&a[5]).unwrap().lines() {
                let f: Vec<&str> = l.split('\t').collect();
                let (Some(city), Some(q), Some(when)) = (here.iter().position(|h| h.1 == f[1]), ASK[..Q].iter().position(|k| *k == f[2]), heard(f[4])) else { continue };
                let t = trial(&p[city], q, &when, Some(f[3] == "more"), 9);
                if t.why.is_empty() && best.as_ref().is_none_or(|b| t.a_year() > b.promise) { best = Some(Idea { name: f[0].into(), since, city, q, w: t.w, promise: t.a_year(), years: t.years.clone(), when }); }
                came.push((f[0].to_string(), t));
            }
            for (n, t) in &came { println!("came\t{n}\t{}\t{:.4}\t{:.1}\t{:.3}\t{}", t.held, t.mean, t.sure, t.a_year(), if best.as_ref().is_some_and(|b| b.name == *n) { "won" } else if t.why.is_empty() { "weaker" } else { t.why }); }
            if let Some(i) = best { enters(&mut p, &i); println!("lives\t{}", line(&i)); lives.push(i); }
            // One universe a look, in turn; in it one thought by lot.
            let mut firsts: Vec<String> = lives.iter().map(|i| i.name.split('.').next().unwrap().to_string()).collect();
            firsts.dedup();
            let mut seen = std::collections::BTreeSet::new();
            firsts.retain(|n| seen.insert(n.clone()));
            if !firsts.is_empty() {
                let first = &firsts[since % firsts.len()];
                let kin: Vec<&Idea> = lives.iter().filter(|i| i.name.split('.').next() == Some(first)).collect();
                let mut r = Rng::new("born", since as u64);
                if let Some(mut i) = born(&p, 9, || { let from = kin[r.below(kin.len())]; changed(&p, from, &mut r) }) { i.name = format!("{first}.{}", kin.len()); println!("lives\t{}", line(&i)); }
            }
        }
        "year" => {
            let all = cities(&a[1], &here, 2016, 2025, 2026);
            let (before, _) = grown(&all, &Sage::load(&a[3]), 9);
            let lore = &before.last().unwrap().lore;
            let first = hour_of("2025-01-01T00:00").unwrap();
            for (k, (c, &(id, name, lon))) in all.iter().zip(&here).enumerate() {
                let h = load(&a[1], id, 2016..=2025);
                let mut now: Vec<u8> = vec![];
                for t in (first - 48..first + 365 * 24).step_by(3) { for v in &numbers(&h, lon, t)[..KINDS] { now.extend((if v.is_nan() { i16::MIN } else { (v * 10.0).round() as i16 }).to_le_bytes()); } }
                let (mut says, mut came) = (vec![], vec![]);
                for t in 0..365 * 4 { let l = c.felt.get(first / 6 + t).and_then(|l| l.as_ref()); for q in 0..Q { says.extend(((l.map_or(0.0, |(x, _)| lore[q].says(x)) * 1000.0).round() as i16).to_le_bytes()); came.push(match l.map_or(0, |(_, y)| y[q]) { -1 => 0u8, 1 => 1, _ => 2 }); } }
                std::fs::write(format!("{}/{k}.json", a[4]), format!("{{\"v\":1,\"city\":\"{name}\",\"lon\":{lon},\"start\":\"2024-12-30T00:00:00Z\",\"kinds\":[{}],\"now\":\"{}\",\"first\":\"2025-01-01T00:00:00Z\",\"looks\":1460,\"asks\":[{}],\"mean\":[{}],\"says\":\"{}\",\"came\":\"{}\"}}\n", senses::KIND.map(|k| format!("\"{k}\"")).join(","), base64(&now), (0..Q).map(|q| format!("\"{}\"", ASK[q])).collect::<Vec<_>>().join(","), c.mean.map(|m| format!("{m:.5}")).join(","), base64(&says), base64(&came))).unwrap();
            }
        }
        "exam" => {
            let all = cities(&a[1], &here, 2016, 2025, 2025);
            let sage = Sage::load(&a[3]);
            let (before, mut r) = grown(&all, &sage, 7);
            let lore = Arc::new(before.last().unwrap().lore.clone());
            let f = present(all.len());
            let plan = sage.chooses(&f, born_with(&before), &mut r);
            let nine: Vec<Past9> = all.iter().map(|c| past9(c, &lore, 2016..2025)).collect();
            println!("gathering\tarm\tideas\teaten\tpaid\tlived\tknown\tpromised");
            for s in many(a[4].parse().unwrap(), threads, |g| {
                let mut r = Rng::new("gathering", g as u64);
                let (mut p, mut won, mut lot) = (nine.clone(), vec![], vec![]);
                for _ in 0..40 {
                    let mut came: Vec<Idea> = vec![];
                    let mut best: Option<Idea> = None;
                    while came.len() < 5 {
                        let Some((city, q, when)) = by_lot(&p, &mut r) else { continue };
                        let t = trial(&p[city], q, &when, Some(r.below(2) == 0), 9);
                        let i = Idea { name: String::new(), since: 0, city, q, w: if t.why.is_empty() { t.w } else { t.mean as f32 }, promise: t.a_year(), years: vec![], when };
                        if t.why.is_empty() && best.as_ref().is_none_or(|b| i.promise > b.promise) { best = Some(i.clone()); }
                        came.push(i);
                    }
                    if let Some(i) = best { enters(&mut p, &i); won.push(i); lot.push(came.swap_remove(r.below(5))); }
                }
                let strange: Vec<Idea> = won.iter().map(|i| Idea { city: (i.city + 1 + r.below(all.len() - 1)) % all.len(), ..i.clone() }).collect();
                // The universes: 120 looks more, and as many trials that begin from nothing.
                let (mut grew, mut kin, mut q) = (won.clone(), won.iter().map(|i| vec![i.clone()]).collect::<Vec<_>>(), p.clone());
                let (mut fresh, mut n) = (won.clone(), p);
                for look in 0..120 {
                    if !kin.is_empty() { let k = look % kin.len(); let next = born(&q, 9, || { let from = &kin[k][r.below(kin[k].len())]; changed(&q, from, &mut r) }); if let Some(i) = next { enters(&mut q, &i); kin[k].push(i.clone()); grew.push(i); } }
                    let next = born(&n, 9, || by_lot(&n, &mut r));
                    if let Some(i) = next { enters(&mut n, &i); fresh.push(i); }
                }
                let year = |ideas: &[Idea]| { let w = World { ideas: Some(Arc::new(by_city(ideas, all.len()))), who: (0..all.len()).collect(), born: 3287 * 4, passed: YEAR, diary: false, whole: false, lore: Some(lore.clone()), dear: f.dear, carry: f.carry, stake: f.stake, seed: f.seed + 8 }; live(&all, &w, Way::Plan(plan), false) };
                [("won", &won), ("none", &vec![]), ("lot", &lot), ("strange", &strange), ("grew", &grew), ("fresh", &fresh)].into_iter().map(|(arm, i)| { let o = year(i); format!("{g}\t{arm}\t{}\t{:.2}\t{:.2}\t{:.4}\t{:.4}\t{:.2}\n", i.len(), o.eaten, o.paid, o.lived, o.known, i.iter().map(|i| i.promise).sum::<f64>()) }).collect::<String>()
            }) { print!("{s}"); }
        }
        // The second scored run: people as on the page, and every life lived many times.
        "exam2" => {
            let all = cities(&a[1], &here, 2016, 2025, 2025);
            let sage = Sage::load(&a[3]);
            let (before, mut r) = grown(&all, &sage, 7);
            let lore = Arc::new(before.last().unwrap().lore.clone());
            let f = present(all.len());
            let plan = sage.chooses(&f, born_with(&before), &mut r);
            let nine: Vec<Past9> = all.iter().map(|c| past9(c, &lore, 2016..2024)).collect();
            let page: Vec<Past9> = all.iter().map(|c| past9(c, &lore, 2024..2025)).collect();
            let times = knob("TIMES", 24.0) as usize;
            println!("gathering\tarm\tideas\teaten\tpaid\tlived\tknown\tpromised");
            for s in many(a[4].parse().unwrap(), threads, |g| {
                let mut r = Rng::new("gathering", 100 + g as u64);
                let (mut p, mut won, mut lot) = (nine.clone(), vec![], vec![]);
                for _ in 0..40 {
                    let mut came: Vec<Idea> = vec![];
                    let mut best: Option<Idea> = None;
                    while came.len() < 5 {
                        let (city, q) = (r.below(p.len()), r.below(Q));
                        let mut brings: Option<(f64, bool, When)> = None;
                        for _ in 0..10 {
                            let Some(c) = condition(&p[city], &mut r) else { continue };
                            let mut when = vec![c];
                            if r.below(2) == 0 { let Some(c) = condition(&p[city], &mut r) else { continue }; when.push(c); }
                            if let Some((food, more)) = on_page(&page[city], q, &when) { if brings.as_ref().is_none_or(|b| food > b.0) { brings = Some((food, more, when)); } }
                        }
                        let Some((_, more, when)) = brings else { continue };
                        let t = trial(&p[city], q, &when, Some(more), 8);
                        let i = Idea { name: String::new(), since: 0, city, q, w: if t.why.is_empty() { t.w } else { t.mean as f32 }, promise: t.a_year(), years: vec![], when };
                        if t.why.is_empty() && best.as_ref().is_none_or(|b| i.promise > b.promise) { best = Some(i.clone()); }
                        came.push(i);
                    }
                    if let Some(i) = best { enters(&mut p, &i); won.push(i); lot.push(came.swap_remove(r.below(5))); }
                }
                let strange: Vec<Idea> = won.iter().map(|i| Idea { city: (i.city + 1 + r.below(all.len() - 1)) % all.len(), ..i.clone() }).collect();
                // The universes: 120 looks more, and as many trials that begin from nothing.
                let (mut grew, mut kin, mut q) = (won.clone(), won.iter().map(|i| vec![i.clone()]).collect::<Vec<_>>(), p.clone());
                let (mut fresh, mut n) = (won.clone(), p);
                for look in 0..120 {
                    if !kin.is_empty() { let k = look % kin.len(); let next = born(&q, 8, || { let from = &kin[k][r.below(kin[k].len())]; changed(&q, from, &mut r) }); if let Some(i) = next { enters(&mut q, &i); kin[k].push(i.clone()); grew.push(i); } }
                    let next = born(&n, 8, || by_lot(&n, &mut r));
                    if let Some(i) = next { enters(&mut n, &i); fresh.push(i); }
                }
                let year = |ideas: &[Idea], k: u64| { let w = World { ideas: Some(Arc::new(by_city(ideas, all.len()))), who: (0..all.len()).collect(), born: 3287 * 4, passed: YEAR, diary: false, whole: false, lore: Some(lore.clone()), dear: f.dear, carry: f.carry, stake: f.stake, seed: f.seed + 8 + 1000 * k }; live(&all, &w, Way::Plan(plan), false) };
                [("won", &won), ("none", &vec![]), ("lot", &lot), ("strange", &strange), ("grew", &grew), ("fresh", &fresh)].into_iter().map(|(arm, i)| { let v: Vec<Out> = (0..times).map(|k| year(i, k as u64)).collect(); let of = |f: &dyn Fn(&Out) -> f64| average(v.iter().map(f)); format!("{g}\t{arm}\t{}\t{:.2}\t{:.2}\t{:.4}\t{:.4}\t{:.2}\n", i.len(), of(&|o| o.eaten), of(&|o| o.paid), of(&|o| o.lived), of(&|o| o.known), i.iter().map(|i| i.promise).sum::<f64>()) }).collect::<String>()
            }) { print!("{s}"); }
        }
        "now" => {
            let sage = Sage::load(&a[3]);
            let here: Vec<(&str, &str, f64)> = STATIONS.iter().chain(&FRESH).copied().take(knob("CITIES", 20.0) as usize).collect();
            let news = std::fs::read_to_string(&a[4]).unwrap();
            let mut found = vec![];
            for some in here.chunks(3) { found.extend(std::thread::scope(|s| { let h: Vec<_> = some.iter().map(|&(id, name, lon)| { let (a, news) = (&a, &news); s.spawn(move || {
                let last = if std::path::Path::new(&format!("{}/hourly/{id}_2026.tsv.gz", a[1])).exists() { 2026 } else { 2025 };
                let mut h = load(&a[1], id, 2016..=last);
                for l in news.lines() {
                    let f: Vec<&str> = l.split('\t').collect();
                    if f[0] != id { continue; }
                    let t = hour_of(f[1]).unwrap();
                    if h.len() <= t { h.resize(t + 1, Hour::default()); }
                    let v = |i: usize| f.get(i).and_then(|s| s.parse::<f64>().ok());
                    if h[t].temp.is_none() { h[t] = Hour { temp: v(2), dew: v(3), slp: v(4), dir: v(5), speed: v(6), rain: v(7), vis: v(8), sky: v(9) }; }
                }
                let mut felt = vec![None; h.len() / 6 + 1];
                let mut sum = [(0.0f32, 1e-9f32); Q];
                // The usual answer of this month and this hour, by which others may judge her; she is not told it.
                let mut season = vec![[(0.0f32, 0.0f32); Q]; 13 * 4];
                for m in moments(&h, lon).into_iter().filter(|m| m.hour % 6 == 0) {
                    let y: [i8; Q] = std::array::from_fn(|q| m.y[q]);
                    if m.year < 2026 { for q in 0..Q { if y[q] != 0 { let v = f32::from(y[q]); sum[q].0 += v; sum[q].1 += 1.0; let o = &mut season[m.month * 4 + m.clock / 2][q]; o.0 += v; o.1 += 1.0; } } }
                    felt[m.hour / 6] = Some((numbers(&h, lon, m.hour), y));
                }
                let mean: [f32; Q] = sum.map(|s| s.0 / s.1);
                let season: Vec<[f32; Q]> = season.iter().map(|o| std::array::from_fn(|q| (5.0 * mean[q] + o[q].0) / (5.0 + o[q].1))).collect();
                ((City { name, mean, felt }, (h.len() - 1) / 6 + 1), season)
            }) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>() })); }
            let (all, season): (Vec<(City, usize)>, Vec<Vec<[f32; Q]>>) = found.into_iter().unzip();
            let (all, came): (Vec<City>, Vec<usize>) = all.into_iter().unzip();
            let f = Field { from: 2017, dear: knob("DEAR", 13.0), carry: knob("CARRY", 30.0), stake: knob("STAKE", 0.13), bodies: all.len(), seed: 20_261_224 };
            let born = hour_of(&a[5]).unwrap() / 6;
            // The last look for which reports have come from every city; a late report is waited for, as before. A look that fewer than half of the cities feel does not count.
            let mut now = came.into_iter().min().unwrap();
            while 2 * all.iter().filter(|c| matches!(c.felt.get(now - 1), Some(Some(_)))).count() < all.len() { now -= 1; }
            let mut r = Rng::new("now", f.seed);
            let ideas = std::env::var("IDEAS").ok().map(|f| Arc::new(by_city(&living(&f, &here), all.len()))).filter(|i| i.iter().any(|i| !i.is_empty()));
            let mut twin = None;
            let mut before: Vec<Out> = vec![];
            let mut last_plan = plan("1,1,1,1,1");
            for g in 0..10 {
                let last = g == 9;
                let p = sage.chooses(&f, born_with(&before), &mut r);
                last_plan = p;
                let w = World { ideas: if last { ideas.clone() } else { None }, who: (0..all.len()).collect(), born: if last { born } else { (366 + 365 * g) * 4 }, passed: if last { now - born } else { YEAR }, diary: last, whole: false, lore: before.last().map(|o| Arc::new(o.lore.clone())), dear: f.dear, carry: f.carry, stake: f.stake, seed: f.seed + g as u64 };
                let o = live(&all, &w, Way::Plan(p), false);
                // Her twin lives the same days without any ideas of people.
                if last && ideas.is_some() { twin = Some(live(&all, &World { ideas: None, diary: false, ..w }, Way::Plan(p), false)); }
                eprintln!("{} {}: {} portions every {} steps, {} memories for {} steps, then {}; lived {:.2}, understood {:.3}, thoughts {}, expects {:.2} a step", if last { "now".into() } else { (2017 + g).to_string() }, if g == 0 { "born empty" } else { "heir" }, p.portions, p.every, p.most, p.until, p.rest, if last { o.stores.iter().filter(|s| **s > 0.0).count() as f64 / all.len() as f64 } else { o.lived }, o.known, o.lore.iter().map(|l| l.thoughts.len()).sum::<usize>(), o.lore.iter().map(|l| l.brings).sum::<f32>());
                before.push(o);
            }
            let o = before.last().unwrap();
            let when = |t: usize| { let h = (born + t) * 6; let (y, m, d) = date(h as i64 / 24); format!("{y}-{m:02}-{d:02}T{:02}Z", h % 24) };
            eprintln!("at {} she remembers {} looks, has eaten {:.1} and paid {:.1}", when(now - born - 1), o.remembers, o.eaten, o.paid);
            println!("plan\t{}\t{}\t{}\t{}\t{}", last_plan.every, last_plan.portions, last_plan.most, last_plan.until, last_plan.rest);
            for (g, o) in before.iter().enumerate() { println!("life\t{}\t{:.4}\t{:.4}\t{}", 2017 + g, if g == 9 { 1.0 } else { o.lived }, o.known, o.lore.iter().map(|l| l.thoughts.len()).sum::<usize>()); }
            for (t, h) in o.history.iter().enumerate() { println!("step\t{}\t{:.2}\t{:.2}\t{}\t{}\t{}", when(t), h.0, h.1, h.2, h.3, h.4.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(",")); }
            println!("twin\t{:.2}\t{:.2}", o.eaten, twin.as_ref().map_or(o.eaten, |t| t.eaten));
            if let Some(i) = &ideas { for (c, i) in i.iter().enumerate() { for (k, i) in i.iter().enumerate() { println!("idea\t{}\t{:.3}", i.name, o.fed.get(&(c, k)).copied().unwrap_or(0.0)); } } }
            for (c, s) in all.iter().zip(&o.stores) { println!("store\t{}\t{s:.2}", c.name); }
            // What she understands, as curves: all her thoughts of one sense about the same number or difference add up to one line.
            let looks: Vec<&Numbers> = all.iter().flat_map(|c| c.felt[now - YEAR..now].iter().filter_map(|f| f.as_ref().map(|f| &f.0))).collect();
            let spread = |f: &dyn Fn(&Numbers) -> f32| { let (s, z) = looks.iter().map(|x| f64::from(f(x))).fold((0.0, 0.0), |a, v| (a.0 + v, a.1 + v * v)); let n = looks.len() as f64; z / n - (s / n).powi(2) };
            for (q, l) in o.lore.iter().enumerate() {
                let mut same: Vec<((u8, Option<u8>), Vec<(f32, f32)>)> = vec![];
                for (t, w) in l.thoughts.iter().filter(|t| t.0.len() == 1) {
                    let (key, step) = match t[0] { Sense { a, b: Some(b), cut } if b < a => ((b, Some(a)), (-cut, -w)), Sense { a, b, cut } => ((a, b), (cut, *w)) };
                    if let Some(o) = same.iter_mut().find(|o| o.0 == key) { o.1.push(step); } else { same.push((key, vec![step])); }
                }
                let of = |k: (u8, Option<u8>), x: &Numbers| x[usize::from(k.0)] - k.1.map_or(0.0, |b| x[usize::from(b)]);
                let rises = |steps: &[(f32, f32)], v: f32| steps.iter().map(|(c, w)| if v > *c { *w } else { -w }).sum::<f32>();
                let whole = spread(&|x| l.says(x));
                let more = l.thoughts.iter().filter(|t| t.0.len() > 1).count();
                println!("joint\t{}\t{}\t{more}\t{:.4}\t{:.4}", ASK[q], l.thoughts.len(), spread(&|x| l.thoughts.iter().filter(|t| t.0.len() > 1).map(|(t, w)| w * thinks(t, x)).sum()), whole);
                let mut by: Vec<_> = same.iter().map(|(k, steps)| (spread(&|x| { let v = of(*k, x); if v.is_nan() { 0.0 } else { rises(steps, v) } }), k, steps)).collect();
                by.sort_by(|a, b| b.0.total_cmp(&a.0));
                for (strength, k, steps) in by.iter().take(6) {
                    let mut v: Vec<f32> = looks.iter().map(|x| of(**k, x)).filter(|v| !v.is_nan()).collect();
                    v.sort_by(f32::total_cmp);
                    let (low, high) = (v[v.len() / 100], v[v.len() - 1 - v.len() / 100]);
                    let mut cuts: Vec<f32> = steps.iter().map(|s| s.0).filter(|c| *c >= low && *c < high).collect();
                    cuts.sort_by(f32::total_cmp);
                    cuts.dedup();
                    let line: Vec<String> = std::iter::once(low).chain(cuts).map(|c| format!("{c:.2}:{:.3}", rises(steps, c + 1e-4))).collect();
                    println!("curve\t{}\t{}\t{}\t{strength:.4}\t{}\t{high:.2}\t{}", ASK[q], k.0, k.1.map_or("-".into(), |b| b.to_string()), steps.len(), line.join(" "));
                }
            }
            for &(t, b, q, says, came) in &o.diary { let h = (born + t) * 6; let of = season[b][date(h as i64 / 24).1 * 4 + h % 24 / 6][q] - all[b].mean[q]; println!("says\t{}\t{}\t{}\t{says:.3}\t{:.3}\t{}\t{of:.3}", when(t), all[b].name, ASK[q], all[b].mean[q], came.map_or("-".into(), |c| format!("{c:.3}"))); }
        }
        _ => panic!("what to do?"),
    }
}
