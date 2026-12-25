// Her organ of ideas grown up for nature, where a truth holds more often than not instead of always. The way of making up
// thoughts is that of own_ideas.rs: products of yes-or-no sensations, tried when they may explain what is left unexplained.
// New: she remembers her whole life with a thing, weighs all memories together, and believes a thought only when it held
// again and again at different times, so that one long rain does not count as a hundred proofs. Off by default, tests only.
// Differs from seasoned.rs (scored) by the sensation of place and a longer memory.
// Differs from mature.rs (scored): a memory may stand upon another one and learn only what that one leaves unexplained.
pub type Set = u32;
/// Neighbouring looks belong to one spell of weather; a spell is one witness.
const SPELL: usize = 16;
const FEWEST: usize = 6;
const CHANCE: f64 = 3.3;
const STRICT: f64 = 1.15;
const LIFE: usize = 60000;
const ROOM: usize = 60;
const PLAIN: f64 = 0.3;
pub fn sees(f: Set, x: Set) -> f64 { if (f & x).count_ones() % 2 == 0 { 1.0 } else { -1.0 } }

#[derive(Clone, Debug, Default)]
pub struct Grasp { pub uses: Vec<(Set, f64)>, /** What is known to all bodies; this memory adds what is different here. */ pub root: Vec<(Set, f64)>, past: Vec<(Set, f64)>, tried: f64, pub touches: usize, seen: usize }
impl Grasp {
    pub fn says(&self, x: Set) -> f64 { self.root.iter().chain(&self.uses).map(|(f, w)| w * sees(*f, x)).sum::<f64>().clamp(-1.0, 1.0) }
    /// How strongly a thought goes with what is unexplained, and by how much that rises above the change from spell to spell.
    fn witness(&self, left: &[f64], f: Set) -> (f64, f64) {
        let s: Vec<f64> = left.chunks(SPELL).zip(self.past.chunks(SPELL)).filter(|c| c.0.len() == SPELL).map(|(l, p)| l.iter().zip(p).map(|(r, x)| r * sees(f, x.0)).sum::<f64>() / SPELL as f64).collect();
        let n = s.len() as f64;
        if n < 3.0 { return (0.0, 0.0); }
        let mean = s.iter().sum::<f64>() / n;
        let var = s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        // With few witnesses the same rise is worth less: the exact measure for a small number of spells.
        let t2 = mean * mean / (var / n).max(1e-12);
        (mean, ((n - 1.0) * (1.0 + t2 / (n - 1.0)).ln()).sqrt())
    }
    fn left(&self) -> Vec<f64> { self.past.iter().map(|(x, y)| y - self.root.iter().chain(&self.uses).map(|(f, w)| w * sees(*f, *x)).sum::<f64>()).collect() }
    /// All memories weighed together for the thoughts in use.
    fn weighs(&mut self) {
        let k = self.uses.len();
        if k == 0 { return; }
        let mut a = vec![vec![0.0; k + 1]; k];
        for (x, y) in &self.past { let v: Vec<f64> = self.uses.iter().map(|u| sees(u.0, *x)).collect(); for i in 0..k { for j in 0..k { a[i][j] += v[i] * v[j]; } a[i][k] += v[i] * (y - self.root.iter().map(|(f, w)| w * sees(*f, *x)).sum::<f64>()); } }
        for i in 0..k { a[i][i] += SPELL as f64; }
        for i in 0..k { let p = a[i][i]; for j in i..=k { a[i][j] /= p; } for r in 0..k { if r != i { let z = a[r][i]; for j in i..=k { let v = a[i][j]; a[r][j] -= z * v; } } } }
        for (u, r) in self.uses.iter_mut().zip(&a) { u.1 = r[k]; }
    }
    /// Looks among the thoughts for one that explains more; at most a few a time.
    fn ponders(&mut self, thoughts: &[Set]) -> bool {
        if self.past.len() < SPELL * FEWEST { return false; }
        let mut found = false;
        for _ in 0..3 {
            let left = self.left();
            let best = thoughts.iter().filter(|f| !self.uses.iter().any(|u| u.0 == **f)).map(|f| (*f, self.witness(&left, *f))).max_by(|a, b| a.1 .1.total_cmp(&b.1 .1));
            let Some((f, (c, proof))) = best else { break };
            if proof < CHANCE.max(STRICT * (2.0 * (1.0 + self.tried).ln()).sqrt()) || c.abs() < 0.01 { break; }
            self.uses.push((f, c));
            self.weighs();
            found = true;
        }
        if found {
            // What has become needless beside the new thought is let go.
            let mut i = 0;
            while i < self.uses.len() && self.uses.len() > 1 {
                let (f, w) = self.uses.remove(i);
                let left = self.left();
                if self.witness(&left, f).1 < 2.0 { self.weighs(); } else { self.uses.insert(i, (f, w)); i += 1; }
            }
        }
        found
    }
}

#[derive(Clone, Debug)]
struct Thought { set: Set, worth: f64, born: usize }
#[derive(Clone, Debug)]
pub struct Ideas { kept: Vec<Thought>, single: usize, now: usize, places: std::ops::Range<u32> }
impl Ideas {
    /// `places`: so many more sensations that tell her where she is, one for each place.
    pub fn new(sensations: u32, places: u32) -> Self { Ideas { kept: (0..sensations + places).map(|i| 1 << i).chain([0]).map(|set| Thought { set, worth: if set >> sensations == 0 { PLAIN } else { 0.0 }, born: 0 }).collect(),
        single: (sensations + places) as usize + 1, now: 0, places: sensations..sensations + places } }
    fn picks(&self, u: f64) -> Set {
        let mut u = u * self.kept.iter().map(|i| 0.2 + i.worth).sum::<f64>();
        self.kept.iter().find(|i| { u -= 0.2 + i.worth; u <= 0.0 }).unwrap_or(&self.kept[0]).set
    }
    /// A few new thoughts put together from old ones; the oldest that proved nothing makes room.
    pub fn thinks(&mut self, draw: &mut impl FnMut() -> f64) {
        self.now += 1;
        let new = self.picks(draw()) ^ self.picks(draw());
        if self.kept.iter().any(|i| i.set == new) { return; }
        self.kept.push(Thought { set: new, worth: 0.0, born: self.now });
        if self.kept.len() > self.single + ROOM {
            let made = || (0..self.kept.len() - 1).filter(|&i| self.kept[i].set.count_ones() > 1);
            let i = made().filter(|&i| self.kept[i].worth == 0.0).min_by_key(|&i| self.kept[i].born).or_else(|| made().min_by(|&a, &b| self.kept[a].worth.total_cmp(&self.kept[b].worth))).unwrap();
            self.kept.remove(i);
        }
    }
    pub fn learns(&mut self, m: &mut Grasp, x: Set, answer: f64) {
        m.touches += 1;
        m.past.push((x, answer));
        if m.past.len() > LIFE { m.past.drain(..SPELL); }
        // She thinks a thing over after every spell when it is new, and more rarely as her life with it gets longer.
        if m.touches < m.seen + SPELL.max(m.past.len() / 20) { return; }
        m.seen = m.touches;
        m.weighs();
        let mut all: Vec<Set> = self.kept.iter().map(|i| i.set).collect();
        // What she holds true is checked in every place for itself: is it otherwise here?
        for p in self.places.clone() { for u in &m.uses { let f = u.0 ^ 1 << p; if f >> self.places.start != 0 && !all.contains(&f) { all.push(f); } } }
        m.tried += all.len() as f64 / 4.0;
        if m.ponders(&all) { for &(set, w) in &m.uses { if let Some(i) = self.kept.iter_mut().find(|i| i.set == set) { i.worth = i.worth.max((3.0 * w.abs()).min(3.0)); } } }
    }
}
