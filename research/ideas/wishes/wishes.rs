// What does she want from people? She has no words, so she is asked the way she can answer: by a choice she pays for.
//
//   People bring food, a little at every step of the year, always worth the same. She may eat it, or give it for something else:
//     body    a new body in a city she does not live in, for the food a body is born with;
//     thought strangers think for her: trials of thoughts at the price of her own;
//     memory  strangers carry memories for her, at the price of her own;
//     past    strangers tell her what the weather was before her birth: a look told costs as much food as a look lived;
//     look    she is looked at, and nothing else comes of it. This one is empty: who takes it as often as the others does not choose.
//   What to take she decides at birth together with how to live, by the same organ: from what her body feels and from what the lives
//   of her ancestors were worth, who took one thing or another. What a year is worth is counted as in paid.rs, over all her bodies from
//   the birth of each, so that a new body is no gain by itself.
//   Everything else is paid.rs, and without gifts it is the same program.
// ./wishes DIR raise OUT LINEAGE | ask SAGES LINEAGES LORE | exam fourth|fifth SAGES LINEAGE | plans PLAN ...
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
#[derive(Clone, Copy, Debug, PartialEq)]
enum Gift { Food, Body, Thought, Memory, Past, Look }
const GIFTS: [(Gift, &str); 6] = [(Gift::Food, "food"), (Gift::Body, "body"), (Gift::Thought, "thought"), (Gift::Memory, "memory"), (Gift::Past, "past"), (Gift::Look, "look")];
#[derive(Clone, Copy, Debug)]
struct Plan { gift: Gift, every: usize, portions: usize, /** So many memories at most, */ most: usize, /** and after this day of life no more thinking */ until: usize, /** and only so many memories. */ rest: usize, /** The work it took to choose it, paid at birth. */ chosen: usize }
#[derive(Clone, Copy)]
enum Way { Plan(Plan), /** The numbers we had written in before: every five days, if memories have grown by a tenth, forty nights of sixty trials; nothing is forgotten. */ Old, /** Portions a step, how often to forget: at any moment, about anything. */ Random(f64, f64), Never }
struct World { /** Food people bring in a year, and cities where she may get a body for it. */ gifts: f64, more: Vec<usize>, who: Vec<usize>, born: usize, /** So many steps have passed since birth; a whole year for lives of the past. */ passed: usize, /** Write down every forecast. */ diary: bool, whole: bool, lore: Option<Arc<Vec<Lore>>>, dear: f64, carry: f64, stake: f64, seed: u64 }
#[derive(Default)]
struct Out { bodies: usize, lived: f64, alive: f64, /** How much of the uncertainty of the eight questions her forecasts took away in this year; a dead body takes away nothing. */ known: f64, portions: [usize; Q], drops: usize, steps: usize, used: f64, paid: f64, eaten: f64, memory: usize, lore: Vec<Lore>, /** As it is at the end: what is in the stores, how much she remembers. */ stores: Vec<f64>, remembers: usize, /** Step, body, question, what she says of it against the usual, what came against the usual. */ diary: Vec<(usize, usize, usize, f32, Option<f32>)>, /** Step by step: eaten, paid, remembered, thoughts, stores. */ history: Vec<(f64, f64, usize, usize, Vec<f64>)> }

fn live(all: &[City], w: &World, way: Way, free: bool) -> Out {
    let (stake, living) = (w.stake as f32, knob("LIVING", 0.2));
    let gift = if let Way::Plan(p) = way { p.gift } else { Gift::Food };
    let (mut who, mut more, mut came) = (w.who.clone(), w.more.clone(), vec![0usize; w.who.len()]);
    let (portion, mut saved, mut guests, mut told) = (w.gifts / YEAR as f64, 0.0f64, 0usize, Rng::new("told", w.seed));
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
    let mut brings: [f32; Q] = std::array::from_fn(|q| root[q].brings);
    let price = if free { 0.0 } else { w.dear / 1e6 };
    let (mut turn, mut thought_at) = (0, 0);
    // So many memories strangers carry for her.
    let carried = if gift == Gift::Memory && price > 0.0 { (portion / (w.carry * price)) as usize } else { 0 };
    for t in 0..w.passed {
        saved += portion;
        match gift {
            // When there is no city left for a new body, what people bring is eaten.
            _ if gift == Gift::Food || gift == Gift::Body && more.is_empty() => { if let Some(b) = (0..store.len()).filter(|b| store[*b] > 0.0).min_by(|a, b| store[*a].total_cmp(&store[*b])) { store[b] = (store[b] + saved).min(FULL); } saved = 0.0; }
            Gift::Body => while saved >= START && !more.is_empty() { saved -= START; who.push(more.pop().unwrap()); store.push(START); ends.push(YEAR); came.push(t); for d in &mut due { d.push(0.0); } },
            Gift::Past => {
                let cost = living * store.iter().filter(|s| **s > 0.0).count() as f64;
                while saved >= cost && cost > 0.0 {
                    saved -= cost;
                    for _ in 0..10 {
                        let (s, mut some) = (told.below(w.born - SETTLED), false);
                        for (b, &c) in who.iter().enumerate() {
                            if store[b] <= 0.0 { continue; }
                            let Some(Some((x, y))) = all[c].felt.get(s) else { continue };
                            if y.iter().any(|y| *y == 0) { continue; }
                            some = true; m.sees(x);
                            for q in 0..Q { let was = f32::from(y[q]) - all[c].mean[q]; m.parts[q].y.push(was - root[q].says(x)); unusual[q].push(was); }
                        }
                        if some { m.ends.push(m.len()); break; }
                    }
                }
            }
            _ => {}
        }
        let mut now = vec![];
        let mut used = 0;
        for (b, &c) in who.iter().enumerate() {
            if store[b] <= 0.0 { continue; }
            let city = &all[c];
            if let Some(Some((x, y))) = city.felt.get(w.born + t) {
                for q in 0..Q {
                    if root[q].thoughts.is_empty() && m.parts[q].uses.is_empty() { continue; }
                    if w.diary { o.diary.push((t, b, q, root[q].says(x) + m.parts[q].says(x), (y[q] != 0).then(|| f32::from(y[q]) - city.mean[q]))); }
                    if y[q] == 0 { continue; }
                    let (more, was) = (root[q].says(x) + m.parts[q].says(x), f32::from(y[q]) - city.mean[q]);
                    used += root[q].thoughts.len() + m.parts[q].uses.len();
                    o.known += (f64::from(was).powi(2) - f64::from(f32::from(y[q]) - (city.mean[q] + more).clamp(-1.0, 1.0)).powi(2));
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
            for (b, x, y) in wait.pop_front().unwrap() { if store[b] <= 0.0 { continue; } some = true; m.sees(x); for q in 0..Q { let was = f32::from(y[q]) - all[who[b]].mean[q]; m.parts[q].y.push(was - root[q].says(x)); unusual[q].push(was); } }
            if some { m.ends.push(m.len()); }
        }
        let pays = |store: &mut Vec<f64>, work: f64, o: &mut Out| { let (sum, c) = (store.iter().sum::<f64>(), work * price); o.paid += c.min(sum); for s in store.iter_mut() { *s = if c >= sum { 0.0 } else { *s * (1.0 - c / sum) }; } };
        if let (0, Way::Plan(p)) = (t, way) { pays(&mut store, p.chosen as f64, &mut o); }
        // To use what is understood is work too: every thought looks at what every body sees now.
        o.used += used as f64 * price;
        pays(&mut store, used as f64, &mut o);
        pays(&mut store, w.carry * m.len().saturating_sub(carried) as f64, &mut o);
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
                Way::Plan(p) => if m.ends.len() > 1 && m.len() > carried + if t < p.until { p.most } else { p.rest } { Some(None) } else if k < p.portions && t % p.every == 0 && t < p.until { turn += 1; Some(Some(turn % Q)) } else { None },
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
        if gift == Gift::Thought {
            for _ in 0..20 {
                if saved <= 0.0 || price == 0.0 || m.len() < 2 { break; }
                guests += 1;
                let q = guests % Q;
                saved -= (m.thinks(q, TRIES, &mut r) + m.len()) as f64 * price;
                let p = &m.parts[q];
                if !p.left.is_empty() && !(p.uses.is_empty() && root[q].thoughts.is_empty()) {
                    let sum: f32 = p.left.iter().zip(&unusual[q]).map(|(l, y)| (y - l).signum() * y).sum();
                    brings[q] = (stake * sum + 200.0 * root[q].brings) / (p.left.len() as f32 + 200.0);
                }
            }
        }
        o.memory = o.memory.max(m.len());
        if w.diary { o.history.push((o.eaten, o.paid, m.len(), root.iter().map(|l| l.thoughts.len()).sum::<usize>() + m.parts.iter().map(|p| p.uses.len()).sum::<usize>(), store.clone())); }
        if alive(&store) == 0 { break; }
    }
    o.stores = store.clone();
    o.remembers = m.len();
    o.lived = ends.iter().zip(&came).map(|(e, c)| (e - c) as f64 / (YEAR - c) as f64).sum::<f64>() / ends.len() as f64;
    let unsure: f64 = who.iter().zip(&came).map(|(&c, &from)| all[c].felt.iter().skip(w.born + from).take(YEAR - from).flatten().map(|(_, y)| (0..Q).filter(|q| y[*q] != 0).map(|q| f64::from(f32::from(y[q]) - all[c].mean[q]).powi(2)).sum::<f64>()).sum::<f64>()).sum();
    o.known /= unsure;
    o.bodies = who.len();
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
struct Field { /** Food people bring a body in a year. */ gift: f64, from: usize, /** Food for a million trials. */ dear: f64, /** To carry a memory for one step costs as much as so many trials. */ carry: f64, /** How much a right answer feeds. */ stake: f64, bodies: usize, seed: u64 }
/// A line of minds: the first is born empty, every next one a year later in other cities with what the one before had understood.
fn line(all: &[City], f: Field, way: &dyn Fn(usize, &[Out]) -> Way, free: bool) -> Vec<Out> {
    let mut r = Rng::new("line", f.seed);
    let day = r.below(330 * 4);
    let mut out: Vec<Out> = vec![];
    for g in 0..LONG {
        let who = some_cities(all.len(), f.bodies, &mut r);
        let more: Vec<usize> = some_cities(all.len(), all.len(), &mut Rng::new("more", r.0)).into_iter().filter(|c| !who.contains(c)).collect();
        let w = World { gifts: f.gift * f.bodies as f64, more, who, born: (31 + 365 * (f.from - 2016 + g)) * 4 + day, passed: YEAR, diary: false, whole: false, lore: out.last().map(|o| Arc::new(o.lore.clone())), dear: f.dear, carry: f.carry, stake: f.stake, seed: r.0 };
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
/// Food people bring a body in a year. To live a year costs a body 288.
const GIFT: (f64, f64) = (3.0, 60.0);
fn fields(n: usize, r: &mut Rng) -> Vec<Field> { (0..n).map(|k| { let u = (k as f64 + r.unit()) / n as f64; Field { from: 2016 + r.below(6 - LONG), dear: DEAR.0 * (DEAR.1 / DEAR.0).powf(u), carry: between(CARRY, r), stake: between(STAKE, r), bodies: between(BODIES, r).round() as usize, seed: { r.unit(); r.0 }, gift: std::env::var("GIFT").map_or_else(|_| between(GIFT, &mut Rng::new("gift", r.0)), |g| g.parse().unwrap()) } }).collect() }

// ---------------------------------------------------------------- the experience of the line: who lived how, and what came of it

/// What she weighs when she chooses how to live: what she was born with, what her body feels, and the way of life itself.
const WEIGHS: [&str; 20] = ["food expected from birth", "size of a meal", "bodies (log2)", "what a trial costs a body (log2)", "what a memory costs a body (log2)", "portions a step (log2)", "memories while learning (log2)", "steps of learning (log2)", "memories afterwards (log2)", "food for all the learning, lived through in her mind (log2)", "food for all the memories afterwards (log2)", "looks seen while learning (log2)", "portions while learning (log2)", "takes food", "takes a body", "takes thought", "takes memory", "takes the past", "takes looks", "what people bring a body (log2)"];
/// The way of life alone: all that is left to one who does not feel herself.
const ALONE: [usize; 4] = [5, 6, 7, 8];
/// What depends on the way of life; the rest is felt once at birth.
const WAY: std::ops::RangeInclusive<usize> = 5..=18;
/// Any way of life at all.
fn any_plan(r: &mut Rng) -> Plan {
    let two = |a: f64, b: f64, r: &mut Rng| 2f64.powf(a + (b - a) * r.unit());
    let (rate, most) = (two(-3.0, 4.5, r), two(5.5, 13.0, r));
    let until = if r.below(8) == 0 { YEAR as f64 } else { two(2.0, 10.5, r) };
    Plan { gift: GIFTS[r.below(6)].0, every: (1.0 / rate).round().max(1.0) as usize, portions: rate.round().max(1.0) as usize, most: most as usize, until: until as usize, rest: (most * two(-7.0, 0.0, r)) as usize, chosen: 0 }
}
/// A way of life a little different from this one: every number stays as it is or changes, up to twofold.
fn like(p: Plan, r: &mut Rng) -> Plan {
    let mut near = |v: usize| if r.below(2) == 0 { v } else { ((v as f64 * 2f64.powf(2.0 * r.unit() - 1.0)).round() as usize).max(1) };
    let (every, portions) = if p.every > 1 { (near(p.every), 1) } else { (1, near(p.portions)) };
    let (most, until, rest) = (near(p.most), near(p.until), near(p.rest));
    let gift = if r.below(3) == 0 { GIFTS[r.below(6)].0 } else { p.gift };
    Plan { gift, every, portions, most, until: until.min(YEAR), rest: rest.min(most), chosen: p.chosen }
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
    let took = |g: Gift| if p.gift == g { 1.0 } else { 0.0 };
    vec![lore, f.stake as f32, l(bodies), l(trial), l(memory), l(rate), l(most), l(until), l(rest), l(learning), l(memory * rest * (year - until)), l(bodies * until), l(rate * until), took(Gift::Food), took(Gift::Body), took(Gift::Thought), took(Gift::Memory), took(Gift::Past), took(Gift::Look), l(f.gift)]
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
    fn chooses(&self, f: &Field, lore: f32, r: &mut Rng) -> Plan { self.hopes(f, lore, None, r).1 }
    /// The same, and what she hopes for from it; if only one gift is offered, with this one.
    fn hopes(&self, f: &Field, lore: f32, only: Option<Gift>, r: &mut Rng) -> (f32, Plan) {
        if self.voices.is_empty() { return (0.0, any_plan(r)); }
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
            let mut p = match best { Some((_, p)) if r.below(2) == 0 => like(p, r), _ => any_plan(r) };
            if let Some(g) = only { p.gift = g; }
            now = self.sees(&p, f, lore);
            work += left.len() + 1;
            let hope = left.iter().map(|(t, w)| w * thinks(t, &now)).sum();
            if best.is_none_or(|b| hope > b.0) { best = Some((hope, p)); }
            if work + left.len() > most { break; }
        }
        let (hope, p) = best.unwrap();
        (hope / self.voices.len() as f32, Plan { chosen: work, ..p })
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
fn plan(t: &str) -> Plan { let (t, gift) = t.split_once('+').map_or((t, Gift::Food), |(t, g)| (t, GIFTS.iter().find(|x| x.1 == g).unwrap().0)); let v: Vec<f64> = t.split(',').map(|v| if v == "-" { f64::INFINITY } else { v.parse().unwrap() }).collect(); Plan { gift, every: v[0] as usize, portions: v[1] as usize, most: v[2] as usize, until: v[3] as usize, rest: v[4] as usize, chosen: 0 } }
/// Our four plans, each for its quarter of the price.
fn by_price(four: &[Plan], dear: f64) -> Plan { four[((4.0 * (dear / DEAR.0).ln() / (DEAR.1 / DEAR.0).ln()) as usize).min(3)] }
fn average(v: impl Iterator<Item = f64>) -> f64 { let (s, n) = v.fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0)); s / n }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads = knob("THREADS", 2.0) as usize;
    let elders = || {
        let old: Vec<(&str, &str, f64)> = STATIONS.iter().chain(&FRESH).chain(&THIRD).copied().take(knob("CITIES", 39.0) as usize).collect();
        let c = cities(&a[1], &old, 2016, 2021, 2022);
        eprintln!("the past: {} cities from {}", c.len(), c[0].name);
        c
    };
    match a[2].as_str() {
        // ./paid DIR plans PLAN|SAGE_FILE|old ... : all in the same worlds of the past; worth of all and by quarters of price, then life and understanding by birth
        "plans" => {
            let (elders, n) = (elders(), knob("WORLDS", 24.0) as usize);
            let mut f = fields(n, &mut Rng::new("plans", knob("SERIES", 0.0) as u64));
            // QUARTER=0..3: only worlds of this quarter of the price.
            if let Ok(q) = std::env::var("QUARTER") { let q: f64 = q.parse().unwrap(); for f in &mut f { f.dear = DEAR.0 * (DEAR.1 / DEAR.0).powf((q + (f.dear / DEAR.0).ln() / (DEAR.1 / DEAR.0).ln()) / 4.0); } }
            for name in &a[3..] {
                let sage = if name.ends_with(".tsv") { Some(Sage::load(name)) } else { None };
                let v = many(n, threads, |k| { let r = std::cell::RefCell::new(Rng::new("choice", f[k].seed)); line(&elders, f[k], &|_, before| match &sage { _ if name == "old" => Way::Old, _ if name.contains(';') => Way::Plan(by_price(&name.split(';').map(plan).collect::<Vec<_>>(), f[k].dear)), Some(s) => Way::Plan(s.chooses(&f[k], born_with(before), &mut r.borrow_mut())), None => Way::Plan(plan(name)) }, false) });
                if let Ok(each) = std::env::var("EACH") {
                    use std::io::Write;
                    let mut out = std::fs::OpenOptions::new().create(true).append(true).open(each).unwrap();
                    for (k, l) in v.iter().enumerate() { let mut r = Rng::new("choice", f[k].seed); for (g, o) in l.iter().enumerate() { let lore = born_with(&l[..g]); let p = match &sage { Some(s) => s.chooses(&f[k], lore, &mut r), None if name == "old" => plan("20,120,-,-,-"), None if name.contains(';') => by_price(&name.split(';').map(plan).collect::<Vec<_>>(), f[k].dear), None => plan(name) }; writeln!(out, "{name}\t{k}\t{g}\t{:.2}\t{:.1}\t{:.3}\t{}\t{lore:.3}\t{:.4}\t{:.4}\t{:.3}\t{}\t{}\t{}", f[k].dear, f[k].carry, f[k].stake, f[k].bodies, o.lived, o.known, p.portions as f64 / p.every as f64, p.most, p.until, p.rest).unwrap(); } }
                }
                let by = |g: usize, what: &dyn Fn(&Out) -> f64| average(v.iter().map(|l| what(&l[g])));
                println!("{name}\t{:.4}\t{}\tlived {:.3} {:.3} {:.3}\tknown {:.3} {:.3} {:.3}\tportions {:.0}\tthoughts {:.0} {:.0} {:.0}\tpaid {:.0}, for use {:.0}", average(v.iter().flatten().map(|o| o.lived + o.known)), (0..4).map(|q| format!("{:.3}", average(v[q * n / 4..(q + 1) * n / 4].iter().flatten().map(|o| o.lived + o.known)))).collect::<Vec<_>>().join(" "),
                    by(0, &|o| o.lived), by(1, &|o| o.lived), by(2, &|o| o.lived), by(0, &|o| o.known), by(1, &|o| o.known), by(2, &|o| o.known), average(v.iter().flatten().map(|o| o.portions.iter().sum::<usize>() as f64)), by(0, &|o| o.lore.iter().map(|l| l.thoughts.len()).sum::<usize>() as f64), by(1, &|o| o.lore.iter().map(|l| l.thoughts.len()).sum::<usize>() as f64), by(2, &|o| o.lore.iter().map(|l| l.thoughts.len()).sum::<usize>() as f64), average(v.iter().flatten().map(|o| o.paid)), average(v.iter().flatten().map(|o| o.used)));
            }
        }
        // ./paid DIR raise OUT LINEAGE : ways of life learned from the lives of ancestors: by one who feels herself and by one
        // who does not. The first generation is common to them.
        "raise" => {
            let (elders, n, series) = (elders(), knob("LINES", 1500.0) as usize, format!("lineage {}", a[4]));
            let first = generation(&elders, &Sage::new(&[]), n, 0, &series, threads);
            let every: Vec<usize> = (0..WEIGHS.len()).collect();
            for (name, feels) in [("hers", &every[..]), ("blind", &ALONE[..])].into_iter().take(knob("KINDS", 2.0) as usize) {
                let mut later: Vec<Past> = vec![];
                for g in 1..=knob("GENERATIONS", 6.0) as usize {
                    let sage = understands(&first.iter().chain(&later).collect::<Vec<_>>(), feels, threads, Rng::new(&series, g as u64).0);
                    sage.save(&format!("{}/{name}{}.tsv", a[3], a[4]));
                    eprintln!("{series} {name}: understood {} lives, thoughts in a voice {:.0}, gives {} for the choice, the last {n} lines lived {:.3} and understood {:.3}", first.len() + later.len(), average(sage.voices.iter().map(|v| v.thoughts.len() as f64)), sage.gives, average(first.iter().chain(&later).rev().take(n * LONG).map(|p| f64::from(p.lived))), average(first.iter().chain(&later).rev().take(n * LONG).map(|p| f64::from(p.known))));
                    if g < knob("GENERATIONS", 6.0) as usize { later.extend(generation(&elders, &sage, n, g * n, &series, threads)); }
                }
            }
        }
        // ./wishes DIR ask SAGES LINEAGES LORE : what does each lineage take in the life she lives now? ASKED askings, each time she imagines anew
        "ask" => {
            let (asked, lore) = (knob("ASKED", 40.0) as usize, a[5].parse::<f32>().unwrap());
            println!("gift\tlineage\t{}\t{}", GIFTS.map(|g| g.1).join("\t"), GIFTS.map(|g| format!("hope {}", g.1)).join("\t"));
            for g in [3.0, 6.0, 12.0, 24.0, 48.0] { for l in 0..a[4].parse::<usize>().unwrap() {
                let sage = Sage::load(&format!("{}/hers{l}.tsv", a[3]));
                let f = Field { gift: g, from: 2017, dear: knob("DEAR", 13.0), carry: knob("CARRY", 30.0), stake: knob("STAKE", 0.13), bodies: knob("BODIES", 20.0) as usize, seed: 0 };
                let mut took = [0usize; 6];
                for k in 0..asked { let p = sage.chooses(&f, lore, &mut Rng::new("ask", k as u64)); took[p.gift as usize] += 1; }
                let hope: Vec<f64> = GIFTS.iter().map(|x| average((0..5).map(|k| f64::from(sage.hopes(&f, lore, Some(x.0), &mut Rng::new("hope", k)).0)))).collect();
                let mean = average(hope.iter().copied());
                println!("{g}\t{l}\t{}\t{}", took.map(|n| n.to_string()).join("\t"), hope.iter().map(|h| format!("{:+.4}", h - mean)).collect::<Vec<_>>().join("\t"));
            } }
        }
        // ./wishes DIR exam fourth|fifth SAGES LINEAGE : cities and years none of the ancestors lived in. The same world with her own choice, with every
        // one gift and with nobody coming; the way of life she always chooses herself.
        "exam" => {
            let new = cities(&a[1], if a[3] == "fifth" { &FIFTH } else { &FOURTH }, 2020, 2025, 2022);
            let (n, l) = (knob("WORLDS", 24.0) as usize, a[5].parse::<usize>().unwrap());
            let sage = Sage::load(&format!("{}/hers{l}.tsv", a[4]));
            let most = (new.len() as f64 / 2.0).min(BODIES.1);
            let f: Vec<Field> = fields(n, &mut Rng::new(&a[3], 100 + l as u64)).into_iter().map(|f| Field { from: 2022, bodies: (f.bodies as f64).min(most) as usize, ..f }).collect();
            for r in many(n, threads, |k| {
                let mut s = String::new();
                for (arm, only) in std::iter::once(("hers", None)).chain(GIFTS.iter().map(|g| (g.1, Some(g.0)))).chain([("nobody", Some(Gift::Look))]) {
                    let f = Field { gift: if arm == "nobody" { 1e-6 } else { f[k].gift }, ..f[k] };
                    let (r, took) = (std::cell::RefCell::new(Rng::new("choice", f.seed)), std::cell::RefCell::new(vec![]));
                    let v = line(&new, f, &|_, before| { let p = sage.hopes(&f, born_with(before), only, &mut r.borrow_mut()).1; took.borrow_mut().push((p.gift, born_with(before))); Way::Plan(p) }, false);
                    for (g, (o, (gift, lore))) in v.iter().zip(took.into_inner()).enumerate() { s += &format!("{l}\t{k}\t{arm}\t{g}\t{}\t{:.3}\t{:.1}\t{:.3}\t{}\t{:.2}\t{lore:.3}\t{:.4}\t{:.4}\t{}\t{:.1}\t{:.1}\n", GIFTS[gift as usize].1, f.dear, f.carry, f.stake, f.bodies, f.gift, o.lived, o.known, o.bodies, o.eaten, o.paid); }
                }
                s
            }) { print!("{r}"); }
        }
        _ => panic!("what to do?"),
    }
}
