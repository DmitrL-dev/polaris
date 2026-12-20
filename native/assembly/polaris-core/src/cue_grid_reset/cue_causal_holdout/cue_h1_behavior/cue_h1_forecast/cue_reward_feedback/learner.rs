//! One-use reward-only Bernoulli readout. No label, cue or mapping enters this API.
//! Protocol SHA256 cd682056f71a0f3a8f81aba6c1098ccd5f2103a27c63410fadf9d10bac424063.

use super::{Action, STATE_LEN};

pub(super) const REWARD_RATE: f64 = 0.25;
pub(super) const REWARD_BASELINE: f64 = 0.5;
pub(super) const DELTA_FLOOR: f64 = 1e-12;

#[derive(Clone)]
pub(super) struct Features {
    pub(super) values: [f64; STATE_LEN], pub(super) norm: f64,
}

fn normalized(state: &[f32]) -> Features {
    assert_eq!(state.len(), STATE_LEN);
    assert!(state.iter().all(|x| x.is_finite()));
    let norm = state.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>()
        .sqrt().max(1.0);
    assert!(norm.is_finite());
    let mut values = [0.0; STATE_LEN];
    for (out, value) in values.iter_mut().zip(state) {
        *out = f64::from(*value) / norm;
    }
    assert!(values.iter().all(|x| x.is_finite()));
    Features { values, norm }
}

fn sigmoid(z: f64) -> f64 {
    assert!(z.is_finite());
    let p = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    };
    assert!(p.is_finite() && (0.0..=1.0).contains(&p));
    p
}

#[derive(Clone)]
struct Pending { psi: [f64; STATE_LEN], p: f64, a: f64 }

#[derive(Clone)]
pub(super) struct RewardReadout {
    weights: [f64; STATE_LEN],
    forecast: Option<Features>,
    pending: Option<Pending>,
    pub(super) updates: usize,
    pub(super) frozen: bool,
}

pub(super) struct RewardDecision {
    pub(super) forecast: Features,
    pub(super) post: Features,
    pub(super) psi: [f64; STATE_LEN],
    pub(super) d_norm: f64,
    pub(super) exact_zero: bool,
    pub(super) small_nonzero: bool,
    pub(super) weights_before_bits: Vec<u64>,
    pub(super) z: f64,
    pub(super) p: f64,
    pub(super) u: f64,
    pub(super) action: Action,
}

impl RewardReadout {
    pub(super) fn new() -> Self {
        Self { weights: [0.0; STATE_LEN], forecast: None,
               pending: None, updates: 0, frozen: false }
    }

    pub(super) fn begin(&mut self, forecast_state: &[f32]) -> Features {
        assert!(self.forecast.is_none() && self.pending.is_none(),
                "forecast must precede exactly one action and feedback");
        let features = normalized(forecast_state);
        self.forecast = Some(features.clone());
        features
    }

    pub(super) fn act(&mut self, final_state: &[f32], u: f64) -> RewardDecision {
        assert!(u.is_finite() && (0.0..1.0).contains(&u));
        assert!(self.pending.is_none(), "unclosed reward feedback");
        let forecast = self.forecast.take().expect("forecast must precede action");
        let post = normalized(final_state);
        let mut psi = [0.0; STATE_LEN];
        for ((out, after), before) in psi.iter_mut()
            .zip(post.values.iter()).zip(forecast.values.iter()) {
            *out = *after - *before;
        }
        let d_norm = psi.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(d_norm.is_finite());
        let exact_zero = psi.iter().all(|x| *x == 0.0);
        let small_nonzero = !exact_zero && d_norm <= DELTA_FLOOR;
        let divisor = d_norm.max(DELTA_FLOOR);
        for value in &mut psi { *value /= divisor; }
        assert!(psi.iter().all(|x| x.is_finite()));
        let weights_before_bits = self.weight_bits();
        let z = self.weights.iter().zip(psi.iter()).map(|(w, x)| w * x).sum::<f64>();
        let p = sigmoid(z);
        let action = if u < p { Action::A } else { Action::B };
        if !self.frozen {
            self.pending = Some(Pending { psi, p,
                a: if action == Action::A { 1.0 } else { 0.0 } });
        }
        RewardDecision { forecast, post, psi, d_norm, exact_zero,
                         small_nonzero, weights_before_bits, z, p, u, action }
    }

    // The sole feedback argument is the reward of this readout's own chosen action.
    pub(super) fn feedback(&mut self, reward: u8) -> Vec<u64> {
        assert!(!self.frozen && self.updates < 256 && reward <= 1);
        let pending = self.pending.take().expect("feedback needs one preceding action");
        let scale = REWARD_RATE * (f64::from(reward) - REWARD_BASELINE)
            * (pending.a - pending.p);
        for (weight, feature) in self.weights.iter_mut().zip(pending.psi.iter()) {
            *weight += scale * feature;
        }
        assert!(self.weights.iter().all(|x| x.is_finite()));
        self.updates += 1;
        self.weight_bits()
    }

    pub(super) fn freeze(&mut self) {
        assert!(self.forecast.is_none() && self.pending.is_none());
        self.frozen = true;
    }

    pub(super) fn clear(&self) {
        assert!(self.forecast.is_none() && self.pending.is_none());
    }

    pub(super) fn weight_bits(&self) -> Vec<u64> {
        self.weights.iter().map(|x| x.to_bits()).collect()
    }
}
