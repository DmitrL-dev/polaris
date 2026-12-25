//! What to look at, made up by herself. She starts with single sensations and puts two thoughts together into a new one;
//! a thought is taken into use at a thing when it explains what her memories of that thing leave unexplained and chance
//! would hardly explain so much. Off by default; tests only so far. Protocol: research/INVENTS_PROTOCOL_RU.md.
//!
//! Given by us: "together" means the product of two yes-or-no thoughts, the measure of chance, the size of memory, and
//! the same thirst as in `thirst.rs`. Not given: which thoughts are needed.

/// A set of sensations taken together; a moment is the set of sensations that say "no".
pub type Set = u16;
const HOPE: f64 = 0.2;
const WEIGH: f64 = 0.3;
/// Every touch tires a little, so that fruitless ones end.
const TOIL: f64 = 0.1;
/// With fewer memories than this no thought can be told from chance, so she does not leave a thing she has begun.
const BEGUN: usize = 12;
const CHANCE: f64 = 3.3;
/// The more thoughts she has tried on a thing, the more of them would fit by chance, so the proof has to be stricter.
const STRICT: f64 = 1.15;
const REMEMBERS: usize = 48;
const FEWEST: usize = 8;
/// How many thoughts of her own she keeps besides the single sensations.
const THOUGHTS: usize = 23;
/// What a thought weighs for the child when the parent did not need it herself.
const WANE: f64 = 0.7;
/// What a single sensation weighs when thoughts are put together, and what a thought that has explained something weighs.
const PLAIN: f64 = 0.3;
const PRIZE: f64 = 3.0;
const PROVED: f64 = 0.1;
const PER_TICK: usize = 3;

fn sees(f: Set, x: Set) -> f64 { if (f & x).count_ones() % 2 == 0 { 1.0 } else { -1.0 } }

/// What she makes of one thing.
#[derive(Clone, Debug)]
pub struct Grasp { uses: Vec<(Set, f64)>, past: Vec<(Set, f64)>, slow: f64, fast: f64, comes: f64, tried: f64, pub touches: u32 }
impl Default for Grasp { fn default() -> Self { Grasp { uses: vec![], past: vec![], slow: 1.0, fast: 1.0, comes: 0.0, tried: 0.0, touches: 0 } } }

impl Grasp {
    pub fn says(&self, x: Set) -> f64 { self.uses.iter().map(|(f, w)| w * sees(*f, x)).sum::<f64>().clamp(-1.0, 1.0) }
    pub fn clear(&self) -> bool { self.fast < 0.3 }
    pub fn trust(&self) -> f64 { (1.0 - self.fast).clamp(0.0, 1.0) }
    pub fn pull(&self) -> f64 {
        let sure = (HOPE / (1.0 - HOPE)).ln() + WEIGH * self.comes;
        self.fast.clamp(0.0, 1.0) / (1.0 + (-sure).exp())
    }
    fn explains(&self, f: Set) -> f64 { self.past.iter().map(|(x, y)| (y - self.says(*x)) * sees(f, *x)).sum::<f64>() / self.past.len().max(1) as f64 }
    fn corrects(&mut self, x: Set, y: f64, by: f64) {
        let miss = by * (y - self.says(x)) / self.uses.len().max(1) as f64;
        for (f, w) in &mut self.uses { *w += miss * sees(*f, x); }
    }
    fn tries(&mut self, f: Set) -> bool {
        let n = self.past.len();
        if n < FEWEST || self.uses.iter().any(|u| u.0 == f) { return false; }
        self.tried += 1.0;
        let proof = CHANCE.max(STRICT * (2.0 * (1.0 + self.tried).ln()).sqrt());
        let c = self.explains(f);
        if c.abs() < proof / (n as f64).sqrt() * self.fast.clamp(0.2, 1.0).sqrt() { return false; }
        self.uses.push((f, c));
        for _ in 0..3 { for i in 0..n { let (x, y) = self.past[i]; self.corrects(x, y, 0.5); } }
        self.uses.retain(|u| u.1.abs() > 0.15);
        true
    }
}

/// What the family says about things: how much hope is left at each. What is clear needs no second look; where nothing came
/// of much trying, half the hope is left. It may be wrong, and it never says what a thing answers.
#[derive(Clone, Debug, Default)]
pub struct Hearsay(std::collections::BTreeMap<usize, f64>);
impl Hearsay {
    /// The family could make this thing say what it wanted.
    pub fn mastered(&self, thing: usize) -> bool { self.0.get(&thing) == Some(&0.0) }
    pub fn hope(&self, thing: usize) -> f64 { self.0.get(&thing).copied().unwrap_or(1.0) }
    pub fn adds(&mut self, thing: usize, m: &Grasp) {
        if m.past.len() < BEGUN { return; }
        let hope = if m.clear() { 0.0 } else { self.hope(thing) * 0.5 };
        self.0.insert(thing, hope);
    }
}

#[derive(Clone, Debug)]
struct Thought { set: Set, worth: f64, born: usize }

/// Her thoughts, shared by all things.
#[derive(Clone, Debug)]
pub struct Ideas { kept: Vec<Thought>, room: usize, now: usize }

impl Ideas {
    pub fn new(sensations: u32) -> Self {
        Ideas { kept: (0..sensations).map(|i| 1 << i).chain([0]).map(|set| Thought { set, worth: PLAIN, born: 0 }).collect(), room: sensations as usize + 1 + THOUGHTS, now: 0 }
    }
    /// Born with thoughts of the parent: what to look at, never what any thing answers.
    pub fn heir(sensations: u32, will: &[(Set, f64)]) -> Self {
        let mut all = Self::new(sensations);
        all.kept.extend(will.iter().filter(|w| w.0.count_ones() > 1).take(THOUGHTS).map(|&(set, worth)| Thought { set, worth, born: 0 }));
        all
    }
    /// The thoughts that have proved useful to her or to her forebears; those she did not need herself weigh less.
    pub fn will(&self, things: &[Grasp]) -> Vec<(Set, f64)> {
        let needed = |f: Set| things.iter().any(|m| m.clear() && m.uses.iter().any(|u| u.0 == f));
        self.kept.iter().filter(|i| i.set.count_ones() > 1 && i.worth > PROVED).map(|i| (i.set, i.worth * if needed(i.set) { 1.0 } else { WANE })).collect()
    }
    fn picks(&self, u: f64) -> Set {
        let mut u = u * self.kept.iter().map(|i| 0.2 + i.worth).sum::<f64>();
        self.kept.iter().find(|i| { u -= 0.2 + i.worth; u <= 0.0 }).unwrap_or(&self.kept[0]).set
    }
    /// Which of the first `n` thoughts to let go: the oldest of those that have proved nothing, and a useful one only when
    /// there is no other. Single sensations always stay.
    fn least(&self, n: usize) -> usize {
        let made = || (0..n).filter(|&i| self.kept[i].set.count_ones() > 1);
        made().filter(|&i| self.kept[i].worth <= PROVED).min_by_key(|&i| self.kept[i].born)
            .or_else(|| made().min_by(|&a, &b| self.kept[a].worth.total_cmp(&self.kept[b].worth))).unwrap_or(n)
    }
    /// One tick of thinking, with or without a thing in front of her. `draw` gives numbers from 0 to 1.
    pub fn thinks(&mut self, things: &mut [Grasp], draw: &mut impl FnMut() -> f64) {
        self.now += 1;
        for _ in 0..PER_TICK {
            let new = self.picks(draw()) ^ self.picks(draw());
            if !self.kept.iter().any(|i| i.set == new) {
                self.kept.push(Thought { set: new, worth: 0.0, born: self.now });
                if self.kept.len() > self.room { let i = self.least(self.kept.len() - 1); self.kept.remove(i); }
            }
            // It explains an old memory: that is not yet a proof, only a reason to go back and see.
            for m in things.iter_mut().filter(|m| m.fast >= 0.05) { if m.tries(new) { (m.slow, m.fast, m.comes) = (1.0, 1.0, 0.0); } }
        }
    }
    /// She has forecast, touched and heard the answer.
    pub fn learns(&mut self, m: &mut Grasp, x: Set, answer: f64) {
        let loss = (answer - m.says(x)).powi(2);
        m.touches += 1;
        m.comes += 1.0 - loss + if m.past.len() < BEGUN { TOIL } else { -TOIL };
        m.slow += 0.05 * (loss - m.slow);
        m.fast += 0.2 * (loss - m.fast);
        // What she was sure of has broken: she lets the explanation and the memories of the old law go.
        if m.fast > 2.0 * m.slow { (m.slow, m.fast, m.comes, m.tried) = (1.0, 1.0, 0.0, 0.0); m.past.clear(); m.uses.clear(); }
        m.past.push((x, answer));
        if m.past.len() > REMEMBERS { m.past.remove(0); }
        m.corrects(x, answer, 1.0);
        let best = self.kept.iter().map(|i| i.set).filter(|f| !m.uses.iter().any(|u| u.0 == *f)).max_by(|a, b| m.explains(*a).abs().total_cmp(&m.explains(*b).abs()));
        if let Some(f) = best { m.tries(f); }
        // A thought that has made something clear is kept, even if she had already let it go.
        if m.fast < 0.3 { for &(set, w) in &m.uses {
            let worth = PRIZE * w.abs().min(1.0);
            if let Some(i) = self.kept.iter_mut().find(|i| i.set == set) { i.worth = i.worth.max(worth); continue; }
            let thought = Thought { set, worth, born: self.now };
            let i = self.least(self.kept.len());
            if i < self.kept.len() { self.kept[i] = thought; } else { self.kept.push(thought); }
        } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn draws(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64 }
    }
    #[test]
    fn she_makes_up_the_thought_the_law_needs_and_chance_lets_go() {
        let law = 0b10_0110;
        let (mut clear, mut free) = (0, 0);
        for seed in 1..=100 {
            let (mut draw, mut ideas, mut all) = (draws(seed), Ideas::new(6), vec![Grasp::default(); 2]);
            for t in 0..100 {
                if t < 50 { let x = (draw() * 64.0) as Set; ideas.learns(&mut all[0], x, sees(law, x)); }
                let (x, chance) = ((draw() * 64.0) as Set, if draw() < 0.5 { 1.0 } else { -1.0 });
                ideas.learns(&mut all[1], x, chance);
                for _ in 0..4 { ideas.thinks(&mut all, &mut draw); }
            }
            clear += usize::from((0..64).all(|x| all[0].says(x) * sees(law, x) > 0.0));
            free += usize::from(all[1].pull() < 0.03);
        }
        assert!(clear >= 90 && free >= 95, "understood {clear}, let go by chance {free} of 100");
    }
    #[test]
    fn a_useful_thought_is_not_lost_when_her_head_is_full() {
        let law = 0b10_0001_0010;
        let (mut understood, mut kept) = (0, 0);
        for seed in 1..=20 {
            let (mut draw, mut ideas, mut one) = (draws(seed), Ideas::new(12), vec![Grasp::default()]);
            for _ in 0..150 {
                let x = (draw() * 4096.0) as Set;
                ideas.learns(&mut one[0], x, sees(law, x));
                for _ in 0..10 { ideas.thinks(&mut one, &mut draw); }
            }
            for _ in 0..2000 { ideas.thinks(&mut [], &mut draw); }
            assert!(ideas.kept.len() <= ideas.room);
            if one[0].trust() > 0.9 { understood += 1; kept += usize::from(ideas.kept.iter().any(|i| i.set == law && i.worth > 1.0)); }
        }
        assert!(understood >= 15 && kept == understood, "understood {understood}, kept {kept}");
    }
}
