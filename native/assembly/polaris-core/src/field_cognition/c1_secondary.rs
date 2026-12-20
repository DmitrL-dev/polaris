//! Registration of the native competence and shadow paths; no alternate dynamics.
use super::*;
use crate::c1_replay_rng::secondary::{C1SecondaryRoute, Parent, ProbeRole, SecondaryFault, PROBE_SEED};

impl FieldCognition {
    pub(crate) fn c1_battery_competence(&self, probes: &[Array1<f32>], route: &C1SecondaryRoute,
        role: ProbeRole) -> Result<f32, SecondaryFault>
    {
        self.c1_battery_competence_observed(probes, route, role, |_| {})
    }

    /// Borrow the actual collected outputs once, before their native reduction.
    /// Production passes a no-op; the qualification fixture never reruns probes.
    pub(crate) fn c1_battery_competence_observed<F>(&self, probes: &[Array1<f32>],
        route: &C1SecondaryRoute, role: ProbeRole, observe: F) -> Result<f32, SecondaryFault>
    where F: FnOnce(&[Array1<f32>]),
    {
        use rayon::prelude::*;
        if !research_crn_competence_enabled() { return Err(route.reject(SecondaryFault::Profile)); }
        route.evaluation_begin(role, probes.len())?;
        // Preserve indexed Rayon collection and the original aggregation order.
        let states: Vec<Array1<f32>> = probes.par_iter().enumerate().map(|(i, p)| {
            let mut c = self.clone();
            let mut settler = ProbeSettler { route, role, index: i,
                rng: StdRng::seed_from_u64(PROBE_SEED), calls: 0, next: 0, per: 0, segments: 0, slot: None };
            let result = c.forward_with_settler(p, 1, FieldPerceptSources::default(), &mut settler)
                .unwrap_or_else(|fault| std::panic::panic_any(route.reject(fault)));
            settler.finish().unwrap_or_else(|fault| std::panic::panic_any(route.reject(fault)));
            result.state
        }).collect();
        observe(&states);
        let score = self.battery_competence_from_states(states);
        route.evaluation_finish(role, score)?;
        Ok(score)
    }

    /// Same native operations and lazy selectors as refresh_forward_prediction.
    /// Added events observe the actual branch and values; skips draw nothing.
    pub(crate) fn c1_refresh_prediction(&mut self, route: &C1SecondaryRoute, parent: Parent)
        -> Result<(), SecondaryFault>
    {
        let enabled = forward_model_enabled();
        route.shadow_open(parent, enabled, self.forward_model.ticks)?;
        if !enabled {
            route.shadow_skip(parent, 1)?;
            return Ok(());
        }
        self.forward_model.ticks = self.forward_model.ticks.saturating_add(1);
        let interval = forward_model_interval();
        route.shadow_schedule(parent, self.forward_model.ticks, interval)?;
        if !should_refresh_forward_prediction(self.forward_model.ticks, interval) {
            self.forward_model.next_prediction = None;
            route.shadow_skip(parent, 2)?;
            return Ok(());
        }
        let field_dim = self.nca.height.saturating_mul(self.nca.width).saturating_mul(self.nca.n_state_channels);
        if field_dim > 262_144 {
            let explicit = forward_model_explicit_on();
            route.shadow_geometry(parent, field_dim, Some(explicit))?;
            if !explicit {
                self.forward_model.next_prediction = None;
                route.shadow_skip(parent, 3)?;
                return Ok(());
            }
        } else {
            route.shadow_geometry(parent, field_dim, None)?;
        }
        let mut shadow = self.nca.clone();
        shadow.gpu_disabled = true;
        let seed = self.forward_model.shadow_seed
            ^ ((shadow.height as u64) << 32)
            ^ ((shadow.width as u64) << 16)
            ^ shadow.n_state_channels as u64;
        self.forward_model.shadow_seed = self.forward_model.shadow_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut rng = StdRng::seed_from_u64(seed);
        let steps = forward_model_steps();
        let slot = route.shadow_seed(parent, seed, steps)?;
        route.settle(slot, &mut shadow, &mut rng, 0, 0, steps)?;
        let pred = shadow.read_output();
        self.forward_model.prediction_rms = rms(&pred);
        self.forward_model.next_prediction = Some(pred);
        route.shadow_finish(parent)
    }
}

struct ProbeSettler<'a> {
    route: &'a C1SecondaryRoute,
    role: ProbeRole,
    index: usize,
    rng: StdRng,
    calls: usize,
    next: usize,
    per: usize,
    segments: usize,
    slot: Option<usize>,
}

impl ProbeSettler<'_> {
    fn finish(&self) -> Result<(), SecondaryFault> {
        if self.slot.is_none() || self.calls == 0 || self.next != self.calls { return Err(SecondaryFault::Consumption); }
        self.route.probe_finish(self.role, self.index)
    }
}

impl FieldSettler for ProbeSettler<'_> {
    type Error = SecondaryFault;
    fn prepare(&mut self, nca: &NCAReasoning, config: FieldForwardConfig, shape: FieldPerceptShape,
        seed: &Array1<f32>) -> Result<(), Self::Error>
    {
        if self.slot.is_some() || config.effective_microcycles != 1 { return Err(SecondaryFault::Schedule); }
        if seed.is_empty() { return Err(SecondaryFault::EmptySeed); }
        if shape.height != nca.height || shape.width != nca.width || shape.state_channels != nca.n_state_channels {
            return Err(SecondaryFault::Geometry);
        }
        self.route.validate_nca(nca, config.effective_settle_steps)?;
        let gain = f32::from_bits(config.effective_input_gain_bits);
        if !gain.is_finite() { return Err(SecondaryFault::Schedule); }
        self.segments = if gain > 0.0 { 5 } else { 1 };
        self.per = if gain > 0.0 { (config.effective_settle_steps / 5).max(1) } else { config.effective_settle_steps };
        self.calls = self.segments;
        self.slot = Some(self.route.probe_begin(self.role, self.index, config)?);
        Ok(())
    }
    fn settle(&mut self, nca: &mut NCAReasoning, micro: usize, segment: usize, max_steps: usize) -> Result<(), Self::Error> {
        if self.next >= self.calls || micro != 0 || segment != self.next || max_steps != self.per {
            return Err(SecondaryFault::Schedule);
        }
        let slot = self.slot.ok_or(SecondaryFault::State)?;
        self.route.settle(slot, nca, &mut self.rng, micro, segment, max_steps)?;
        self.next += 1;
        Ok(())
    }
    fn refresh_prediction(&mut self, field: &mut FieldCognition) -> Result<(), Self::Error> {
        if self.next != self.calls || self.calls == 0 { return Err(SecondaryFault::Consumption); }
        field.c1_refresh_prediction(self.route, Parent::Probe(self.role, self.index))
    }
}
