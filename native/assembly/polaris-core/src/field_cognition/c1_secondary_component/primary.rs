//! Component-only observation of the same native primary StdRng.
//! This deliberately does not use addressed C1PrimaryForward randomness.
use super::super::*;
use crate::c1_replay_rng::secondary::{C1SecondaryRoute, Parent, SecondaryFault};
use rand::RngCore;

pub(super) const MAX_WORDS: usize = 64 * 24;
pub(super) type Word = [u64; 6]; // micro, segment, local step, cell, u32, f32 bits

pub(super) struct Primary<'a> {
    route: &'a C1SecondaryRoute,
    rng: StdRng,
    pub(super) seed: u64,
    pub(super) words: Vec<Word>,
    calls: usize,
    next: usize,
    per: usize,
}

impl<'a> Primary<'a> {
    pub(super) fn new(route: &'a C1SecondaryRoute, seed: u64) -> Result<Self, SecondaryFault> {
        let mut words = Vec::new();
        words.try_reserve_exact(MAX_WORDS).map_err(|_| SecondaryFault::Allocation)?;
        if words.capacity() != MAX_WORDS { return Err(SecondaryFault::TraceBudget); }
        Ok(Self { route, rng: StdRng::seed_from_u64(seed), seed, words, calls: 0, next: 0, per: 0 })
    }

    pub(super) fn frame(&self) -> Vec<u8> {
        let mut out = b"C1NPR001".to_vec();
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&(self.words.len() as u64).to_le_bytes());
        for word in &self.words {
            for value in word { out.extend_from_slice(&value.to_le_bytes()); }
        }
        out
    }
}

impl FieldSettler for Primary<'_> {
    type Error = SecondaryFault;

    fn prepare(&mut self, nca: &NCAReasoning, config: FieldForwardConfig,
        shape: FieldPerceptShape, seed: &Array1<f32>) -> Result<(), Self::Error>
    {
        if self.calls != 0 || config.effective_microcycles != 1
            || config.effective_settle_steps != 24 || seed.is_empty()
            || shape != (FieldPerceptShape { height: 8, width: 8, state_channels: 16 }) {
            return Err(self.route.reject(SecondaryFault::Schedule));
        }
        self.route.validate_nca(nca, config.effective_settle_steps)
            .map_err(|fault| self.route.reject(fault))?;
        let gain = f32::from_bits(config.effective_input_gain_bits);
        if gain.to_bits() != 0.0_f32.to_bits() && gain.to_bits() != 0.35_f32.to_bits() {
            return Err(self.route.reject(SecondaryFault::Profile));
        }
        self.calls = if gain > 0.0 { 5 } else { 1 };
        self.per = if gain > 0.0 { (config.effective_settle_steps / 5).max(1) }
            else { config.effective_settle_steps };
        self.route.primary_begin(config)
    }

    fn settle(&mut self, nca: &mut NCAReasoning, micro: usize, segment: usize,
        max_steps: usize) -> Result<(), Self::Error>
    {
        if self.next >= self.calls || micro != 0 || segment != self.next || max_steps != self.per {
            return Err(self.route.reject(SecondaryFault::Schedule));
        }
        let cells = self.route.validate_nca(nca, max_steps)
            .map_err(|fault| self.route.reject(fault))?;
        let before = nca.total_steps;
        let mut rng = ObservePrimary { route: self.route, rng: &mut self.rng,
            words: &mut self.words, micro, segment, cells, used: 0, max: cells * max_steps };
        let steps = nca.run_until_convergence(&mut rng, max_steps);
        let used = rng.used;
        drop(rng);
        if steps == 0 || steps > max_steps || used != cells * steps
            || nca.total_steps != before + steps as u64 {
            return Err(self.route.reject(SecondaryFault::Consumption));
        }
        self.next += 1;
        Ok(())
    }

    fn refresh_prediction(&mut self, field: &mut FieldCognition) -> Result<(), Self::Error> {
        if self.calls == 0 || self.next != self.calls {
            return Err(self.route.reject(SecondaryFault::Consumption));
        }
        self.route.primary_words(self.words.len())?;
        field.c1_refresh_prediction(self.route, Parent::Primary)?;
        self.route.primary_finish()
    }
}

struct ObservePrimary<'a> {
    route: &'a C1SecondaryRoute,
    rng: &'a mut StdRng,
    words: &'a mut Vec<Word>,
    micro: usize, segment: usize, cells: usize, used: usize, max: usize,
}

impl RngCore for ObservePrimary<'_> {
    fn next_u32(&mut self) -> u32 {
        if self.used == self.max || self.words.len() == self.words.capacity() {
            std::panic::panic_any(self.route.reject(SecondaryFault::TraceBudget));
        }
        let word = self.rng.next_u32();
        let bits = ((word >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32)).to_bits();
        self.words.push([self.micro as u64, self.segment as u64,
            (self.used / self.cells) as u64, (self.used % self.cells) as u64,
            word as u64, bits as u64]);
        self.used += 1;
        word
    }
    fn next_u64(&mut self) -> u64 {
        std::panic::panic_any(self.route.reject(SecondaryFault::UnsupportedMethod))
    }
    fn fill_bytes(&mut self, _dest: &mut [u8]) {
        std::panic::panic_any(self.route.reject(SecondaryFault::UnsupportedMethod))
    }
    fn try_fill_bytes(&mut self, _dest: &mut [u8]) -> Result<(), rand::Error> {
        std::panic::panic_any(self.route.reject(SecondaryFault::UnsupportedMethod))
    }
}
