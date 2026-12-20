//! Diagnostic policy with an online supervised readout of the actual field.
//! This is not evidence of learning in the NCA rule or whole-organism agency.
//! The decision API receives no cue label, horizon, trial ID, goal or RNG seed.

use crate::field_action_session::Action;

pub(super) const STATE_LEN: usize = 512;
const FEATURE_LEN: usize = STATE_LEN + 1;
const LEARNING_RATE: f64 = 0.05;
pub(super) const TRAIN_TRIALS: usize = 128;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Error {
    Shape, NonFinite, PendingFeedback, MissingFeedback, Frozen, UpdateLimit,
}

pub(super) struct Decision {
    pub action: Action,
    pub score: f64,
}

pub(super) struct CueReadout {
    weights: [f64; FEATURE_LEN],
    pending: Option<([f64; FEATURE_LEN], f64)>,
    updates: usize,
    frozen: bool,
}

impl CueReadout {
    pub fn new() -> Self {
        Self { weights: [0.0; FEATURE_LEN], pending: None, updates: 0, frozen: false }
    }

    pub fn decide(&mut self, state: &[f32]) -> Result<Decision, Error> {
        if self.pending.is_some() { return Err(Error::PendingFeedback); }
        if state.len() != STATE_LEN { return Err(Error::Shape); }
        if state.iter().any(|x| !x.is_finite()) { return Err(Error::NonFinite); }
        let norm = state.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()
            .sqrt().max(1.0);
        let mut features = [0.0; FEATURE_LEN];
        for (dst, src) in features.iter_mut().zip(state) { *dst = f64::from(*src) / norm; }
        features[STATE_LEN] = 1.0;
        let score = self.weights.iter().zip(&features).map(|(w, x)| w * x).sum::<f64>();
        if !score.is_finite() { return Err(Error::NonFinite); }
        if !self.frozen { self.pending = Some((features, score)); }
        Ok(Decision { action: if score >= 0.0 { Action::A } else { Action::B }, score })
    }

    /// A teaching label is supplied only after the action and environmental score.
    /// This is supervised acquisition in this readout, not reward-only learning.
    pub fn feedback(&mut self, correct: Action) -> Result<(), Error> {
        if self.frozen { return Err(Error::Frozen); }
        if self.updates >= TRAIN_TRIALS { return Err(Error::UpdateLimit); }
        let (features, score) = self.pending.as_ref().ok_or(Error::MissingFeedback)?;
        let target = if correct == Action::A { 1.0 } else { -1.0 };
        let scale = LEARNING_RATE * (target - score);
        let mut next = self.weights;
        for (w, x) in next.iter_mut().zip(features) { *w += scale * x; }
        if next.iter().any(|x| !x.is_finite()) { return Err(Error::NonFinite); }
        self.weights = next;
        self.updates += 1;
        self.pending = None;
        Ok(())
    }

    pub fn freeze(&mut self) -> Result<(), Error> {
        if self.pending.is_some() { return Err(Error::PendingFeedback); }
        self.frozen = true;
        Ok(())
    }

    pub fn updates(&self) -> usize { self.updates }
    pub fn weight_bits(&self) -> Vec<u64> { self.weights.iter().map(|x| x.to_bits()).collect() }
}
